//! Latent attention (DeepSeek V2 and V3) as programs.
//!
//! Each position keeps one row: the key that every head shares, then the
//! latent. Every head attends to that row as its key, and to its latent part
//! as its value, so attention is that of one key/value head as wide as the
//! row, whose values are its keys (`VALUES_ARE_KEYS`). Before it, the part
//! of each head's query that meets the latent is moved into the latent space
//! by a product of the head's own matrix. After it, each head's attended
//! latent is moved to its value by another. `latent.comp` does what is
//! between the products. See `forward/mla.rs` for the math.
//!
//! The projections of many rows are tiles. The steps after them take rows of
//! floats, also for a prompt: the products of each head's own matrix run on
//! the kernel for a few vectors, one pair of a row and a head at a time.

use std::ops::Range;

use super::load::Loaded;
use super::mixers::{MixerOut, Source};
use super::record::{DeviceAttention, DeviceLayer, ExpertMap, FEW, Recorder, Route, Shape, padded};
use crate::gpu::program::{CONSTANTS, Dispatch, Groups, Kernel, Push, Span};
use crate::model::config::Mla;

/// A latent attention block.
pub struct DeviceLatent {
    /// The projection that makes the rows of the cache, whose rows were
    /// loaded so that the key comes first, and the gains of the latent's
    /// norm. `None` in a layer that reads another layer's cache.
    pub kv: Option<(Loaded, Loaded)>,
    /// The gains of the key's norm, in models that normalize it.
    pub key_norm: Option<Loaded>,
    /// The compression of the hidden state that queries are made from, and
    /// the gains of its norm, in models that compress them.
    pub compressed: Option<(Loaded, Loaded)>,
    /// Every head's query: the part that meets the latent, then the part
    /// that rotates.
    pub q: Loaded,
    /// Each head's matrix into the latent space, and out of it to its value.
    pub absorb: ExpertMap,
    pub values: ExpertMap,
    pub out: Loaded,
    /// How attention reads the cache.
    pub attention: DeviceAttention,
    pub shape: Mla,
}

/// The modes of `latent.comp`.
mod mode {
    pub const KEYS: u32 = 0;
    pub const NORM: u32 = 1;
    pub const QUERIES: u32 = 2;
}

/// A step of `latent.comp`: rows of `x`, from row `x_first` on, to rows of
/// `y`. Its fields are the shader's arguments.
struct Step {
    mode: u32,
    flags: u32,
    rows: usize,
    x: Span,
    x_first: usize,
    y: Span,
    rest: Option<Span>,
    gains: [Option<Span>; 2],
    x_quads: usize,
    y_quads: usize,
    first: usize,
    width: usize,
    heads: usize,
    head_quads: usize,
}

impl Step {
    fn new(mode: u32, rows: usize, (x, y): (Span, Span)) -> Step {
        Step {
            mode,
            flags: 0,
            rows,
            x,
            x_first: 0,
            y,
            rest: None,
            gains: [None, None],
            x_quads: 0,
            y_quads: 0,
            first: 0,
            width: 0,
            heads: 0,
            head_quads: 0,
        }
    }
}

impl Recorder<'_> {
    /// A latent attention block on the rows `inputs`, whose normalized input
    /// is `source`. It adds to the rows that `out` names.
    pub(super) fn latent(
        &mut self,
        layer: &DeviceLayer,
        w: &DeviceLatent,
        source: Source,
        (inputs, shape): (&Range<usize>, &Shape),
        out: MixerOut,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let spec = &layer.spec;
        let Mla {
            kv_rank,
            nope_dims,
            shared_dims,
            value_dims,
        } = w.shape;
        let tiles = u32::from(matches!(source, Source::Tiles(_)));
        let (kept, count) = (inputs.len(), out.rows.len());
        let row = padded(spec.head_dim);
        let n_head = spec.n_head;

        // The rows of the cache, of every row the layer keeps.
        let keys = scratch.k.floats(0, kept * row);
        if let Some((kv, latent_norm)) = w.kv {
            let projected = self.projections(0, source, kept, row);
            self.project(kv, source, projected, kept, row);
            let key_norm = w.key_norm.map(|gains| model.weights.span(gains));
            let normalized = if key_norm.is_some() { 4 } else { 0 };
            let mut step = Step::new(mode::KEYS, kept, (projected, keys));
            step.flags = tiles | normalized;
            step.gains = [Some(model.weights.span(latent_norm)), key_norm];
            (step.x_quads, step.y_quads) = (row / 4, row / 4);
            (step.first, step.width) = (shared_dims, kv_rank);
            self.latent_step(step);
        }
        if count == 0 {
            self.latent_attend(layer, (keys, None), (inputs, shape), out.rows);
            return;
        }

        // The queries of the wanted rows. Tiles are projected for every row
        // the layer reads, and the wanted ones taken from them after.
        let (source, rows, skip) = match source {
            Source::Plain(x) => {
                let d = padded(model.config.n_embd);
                let first = (out.rows.start - inputs.start) * d;
                (Source::Plain(x.floats(first, count * d)), count, 0)
            }
            tiled => (tiled, kept, out.rows.start - inputs.start),
        };
        let (source, rows, skip) = match w.compressed {
            Some((map, gains)) => {
                let rank = model.weights.matrix(map).rows;
                let width = padded(rank);
                let compressed = self.projections(1, source, rows, width);
                self.project(map, source, compressed, rows, width);
                let normalized = self.projections(2, source, count, width);
                self.clear_rest(normalized, rank);
                let mut step = Step::new(mode::NORM, count, (compressed, normalized));
                step.flags = tiles | if tiles != 0 { 2 } else { 0 };
                step.x_first = skip;
                step.gains = [Some(model.weights.span(gains)), None];
                (step.x_quads, step.y_quads, step.width) = (width / 4, width / 4, rank);
                self.latent_step(step);
                let source = match source {
                    Source::Plain(_) => Source::Plain(normalized),
                    Source::Tiles(_) => Source::Tiles(normalized),
                    Source::Apart(..) => unreachable!("latent attention keeps its norm whole"),
                };
                (source, count, 0)
            }
            None => (source, rows, skip),
        };
        let width = padded(n_head * (nope_dims + shared_dims));
        let projected = self.projections(3, source, rows, width);
        self.project(w.q, source, projected, rows, width);
        // Each head's rotating part goes to its query, the rest to rows of
        // its own, which move into the latent space after it.
        let q_dim = padded(spec.q_dim());
        let query = scratch.q.floats(0, count * q_dim);
        let rest = scratch.signal.floats(0, count * n_head * nope_dims);
        let mut step = Step::new(mode::QUERIES, count, (projected, query));
        step.flags = tiles;
        step.x_first = skip;
        step.rest = Some(rest);
        (step.x_quads, step.y_quads) = (width / 4, q_dim / 4);
        (step.first, step.width) = (nope_dims, shared_dims);
        (step.heads, step.head_quads) = (n_head, spec.head_dim / 4);
        self.latent_step(step);
        let pairs = count * n_head;
        let latent = query.floats(shared_dims, count * q_dim - shared_dims);
        self.heads_product(
            &w.absorb,
            (rest, nope_dims),
            (latent, spec.head_dim),
            (pairs, n_head),
        );

        let query = (keys, Some(query));
        let attended = self.latent_attend(layer, query, (inputs, shape), out.rows.clone());
        // Each head's attended latent through its own matrix to its value,
        // then the output projection.
        let attended = attended.floats(shared_dims, count * q_dim - shared_dims);
        let values = scratch.scanned.floats(0, pairs * value_dims);
        self.heads_product(
            &w.values,
            (attended, spec.head_dim),
            (values, value_dims),
            (pairs, n_head),
        );
        let out = MixerOut {
            tiles: false,
            ..out
        };
        self.mixer_output(layer, w.out, values, out);
    }

    /// Attention of the wanted rows `active` over the rows of the cache,
    /// which the rows in `keys` join, for the queries of those rows. Returns
    /// where its result is, as wide a row as the queries for each wanted row.
    fn latent_attend(
        &mut self,
        layer: &DeviceLayer,
        (keys, query): (Span, Option<Span>),
        (inputs, shape): (&Range<usize>, &Shape),
        active: Range<usize>,
    ) -> Span {
        let scratch = *self.scratch;
        let spec = &layer.spec;
        let attended = scratch
            .attended
            .floats(0, active.len() * padded(spec.q_dim()));
        let all = spec.owns_kv() && active.len() == shape.rows;
        let route = match shape.rows <= FEW && all {
            true => Route::Fused {
                single: shape.single,
            },
            false => Route::Few { tiled: false },
        };
        let query = query.unwrap_or(scratch.q.floats(0, 0));
        // The keys before their rotation serve as the values.
        let rows = (inputs, &active);
        self.attend(layer, &None, (query, keys, keys), attended, rows, route);
        attended
    }

    /// Multiplies each of `pairs` vectors by the matrix of its head, which
    /// is its place among the pairs of a row: the vectors are `x_stride`
    /// floats apart, and the results `y_stride`.
    fn heads_product(
        &mut self,
        map: &ExpertMap,
        (x, x_stride): (Span, usize),
        (y, y_stride): (Span, usize),
        (pairs, heads): (usize, usize),
    ) {
        let model = self.model;
        let matrix = model.weights.matrix(map.matrix);
        let per_group = self.rows_at_once;

        // Pairs of a vector and an expert, which read inputs of their own,
        // and whose expert is their place among their vector's pairs.
        let output = 16 | 32 | 256;
        let constants: [u32; CONSTANTS] = [
            self.subgroup,
            matrix.format as u32,
            per_group,
            1,
            0,
            output,
            1,
        ];
        let mut push = Push::new().span(&matrix.span);
        for span in [x, x, x, y, x, y, x, x] {
            push = push.span(&span);
        }
        for _ in 0..4 {
            push = push.f32(0.0);
        }
        self.program.dispatch(Dispatch {
            kernel: Kernel::MatVec,
            constants,
            push: push
                .u32(map.rows)
                .u32(matrix.cols.div_ceil(32))
                .u32(matrix.stride())
                .u32(x_stride / 4)
                .u32(y_stride)
                .f32(1.0)
                .f32(0.0)
                .u32(map.stride)
                .u32(map.offset)
                .u32(heads),
            groups: Groups([(map.rows as u32).div_ceil(per_group), pairs as u32, 1]),
            reads: vec![x],
            writes: vec![y],
        });
    }

    /// Records a step of `latent.comp`.
    fn latent_step(&mut self, step: Step) {
        let mut constants = [0; CONSTANTS];
        constants[1] = step.mode;
        constants[2] = step.flags;
        let x = step.x;
        let [gain, key_gain] = step.gains.map(|gain| gain.unwrap_or(x));
        let rest = step.rest.unwrap_or(step.y);
        let mut writes = vec![step.y];
        writes.extend(step.rest);
        self.program.dispatch(Dispatch {
            kernel: Kernel::Latent,
            constants,
            push: Push::new()
                .span(&x)
                .span(&step.y)
                .span(&rest)
                .span(&gain)
                .span(&key_gain)
                .u32(step.x_first)
                .u32(step.x_quads)
                .u32(step.y_quads)
                .u32(step.first)
                .u32(step.width)
                .u32(step.heads)
                .u32(step.head_quads)
                .f32(self.model.config.norm_eps),
            groups: Groups([step.rows as u32, 1, 1]),
            reads: vec![x],
            writes,
        });
    }
}
