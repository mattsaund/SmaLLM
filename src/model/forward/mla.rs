//! Multi-head latent attention, the attention of DeepSeek V2 and V3.
//!
//! Each position contributes one latent vector `c` and one key `k_r` that
//! every head shares, and that rotates in most models. In the model as
//! trained, head `i` rebuilds its key and value from the latent through its
//! own up-projection:
//!
//! ```text
//! c k_r  = norm(h * Wkv_a), h * Wkv_a    the latent, normalized, and the key
//! key_i  = [c * Wk_i, rotate(k_r)]       unrotated part, then rotary part
//! val_i  = c * Wv_i
//! q_i    = [q_n, rotate(q_r)]            from h * Wq, or a compressed query
//! ```
//!
//! Rebuilding keys and values for every position and head would undo the
//! point of the latent. So the engine moves each query into the latent
//! space instead, which gives the same scores:
//!
//! ```text
//! q_n . (c * Wk_i) = (q_n * Wk_i^T) . c
//! score  = [rotate(q_r), q_n * Wk_i^T] . [rotate(k_r), c]
//! a_i    = softmax(score) . [rotate(k_r), c]    the attended latent
//! out_i  = a_i[latent part] * Wv_i
//! ```
//!
//! The cache then holds `shared_dims + kv_rank` floats per position and
//! layer, the shared key first and the latent after it, and the latent
//! serves as the value too. Attention over it is attention with a single
//! key/value head, `head_dim` wide, that all query heads share. The shared
//! key comes first so that shifting the context rotates it where every
//! other layer's rotary part sits.
//!
//! A gate on the values, one per head or one per element, may scale them
//! before the output projection (Ling 3, Hy 4). A layer may read the rows of
//! an earlier one in place of its own, see a window of them, or those that an
//! indexer chooses (`forward/indexer.rs`).
//!
//! This is a part of the forward pass in its own file. As a child module of
//! `forward.rs` it extends [`Pass`] with what that file's attention blocks
//! use.

use super::rows::{Seen, SharedQuery, attend_rows};
use super::{
    AttentionScratch, INLINE_ATTENTION_WORK, LayerRun, Pass, Phase, SharedOutput, Slots, part_of,
    read_row, rms_norm_in_place, rotate,
};
use crate::kernels::exp_approx;
use crate::model::Model;
use crate::model::matmul::Target;
use crate::model::weights::{Absorb, HeadMatrix, Linear, MixerWeights, MlaWeights};

/// Buffers of the latent attention blocks, beyond those every attention
/// block has. Empty for other models.
///
/// The attention buffers serve here too, each sized for a full batch: the
/// key buffer holds each token's latent and shared key, the query buffer
/// the queries in the latent space, the output buffer the attended latents,
/// and the gate buffer the gates. A latent attention layer's `head_dim`
/// makes them wide enough.
#[derive(Default)]
pub(super) struct MlaScratch {
    /// The compressed queries, for models that compress them.
    compressed: Vec<f32>,
    /// Each active token's query heads as projected: the part that meets the
    /// latent, then the part that meets the shared key.
    q: Vec<f32>,
    heads: HeadBuffers,
    /// Each active token's values, all heads side by side.
    values: Vec<f32>,
}

/// Buffers of a multiply that applies each head's own matrix to that head's
/// inputs.
#[derive(Default)]
pub(super) struct HeadBuffers {
    /// The inputs, all of one head's tokens before the next head's, and
    /// the outputs in the same order.
    pub inputs: Vec<f32>,
    pub outputs: Vec<f32>,
    /// One linear map per head.
    linears: Vec<Linear>,
}

impl MlaScratch {
    /// Buffers for batches of up to `batch` tokens of `model`.
    pub(super) fn new(model: &Model, batch: usize) -> MlaScratch {
        // The widest of each, per token.
        let (mut q_rank, mut q, mut heads, mut values) = (0, 0, 0, 0);
        let layers = model.config().layers.iter().zip(&model.weights().layers);
        for (layer, weights) in layers {
            let (Some(shape), MixerWeights::Mla(weights)) = (layer.mla, &weights.mixer) else {
                continue;
            };
            let widest = shape.kv_rank.max(shape.nope_dims).max(shape.value_dims);
            q_rank = q_rank.max(weights.q_a.as_ref().map_or(0, |(q_a, _)| q_a.rows));
            q = q.max(layer.n_head * shape.key_dims());
            heads = heads.max(layer.n_head * widest);
            values = values.max(layer.n_head * shape.value_dims);
        }
        MlaScratch {
            compressed: vec![0.0; batch * q_rank],
            q: vec![0.0; batch * q],
            heads: HeadBuffers {
                inputs: vec![0.0; batch * heads],
                outputs: vec![0.0; batch * heads],
                linears: Vec::new(),
            },
            values: vec![0.0; batch * values],
        }
    }
}

/// The widths of one latent attention layer.
#[derive(Clone, Copy)]
struct Widths {
    n_head: usize,
    /// The part of a query head that meets the latent, and the part that
    /// meets the shared key.
    nope: usize,
    shared: usize,
    /// The latent.
    rank: usize,
    /// A value head.
    value: usize,
    /// A cache row, and a query head in the latent space: `shared + rank`.
    row: usize,
}

impl Widths {
    /// A projected query head.
    fn q_head(&self) -> usize {
        self.nope + self.shared
    }
}

impl Pass<'_, '_> {
    /// A latent attention block. Reads the normalized inputs in `h` and
    /// leaves the block's output for the active rows at the start of `h`.
    pub(super) fn latent_attention(
        &mut self,
        run: &LayerRun,
        w: &MlaWeights,
        h: &mut [f32],
        a: &mut AttentionScratch,
        s: &mut MlaScratch,
    ) {
        let (config, rope, spec) = (self.config, self.rope, run.spec);
        let shape = spec.mla.expect("a latent attention block has its shape");
        let kernels = self.engine.kernels;
        let (d, eps) = (config.n_embd, config.inner_eps.unwrap_or(config.norm_eps));
        let (count, n_active) = (self.count, run.active.len());
        let at = Widths {
            n_head: spec.n_head,
            nope: shape.nope_dims,
            shared: shape.shared_dims,
            rank: shape.kv_rank,
            value: shape.value_dims,
            row: spec.head_dim,
        };
        let q_width = at.n_head * at.q_head();

        // The latent and shared key of every row the cache needs, the
        // queries and gates of the active rows only.
        let projected = &mut a.k[..count * at.row];
        let q = &mut s.q[..n_active * q_width];
        let n_gates = w.gate.as_ref().map_or(0, |gate| gate.rows);
        let gates = &mut a.gates[..n_active * n_gates];
        let mut kept = Vec::with_capacity(2);
        let mut queried = Vec::with_capacity(4);
        if let Some((kv_a, _)) = &w.kv_a {
            kept.push(Target::new(kv_a, &mut *projected));
        }
        if let Some(gate) = &w.gate {
            queried.push(Target::new(gate, &mut *gates));
        }
        let indexer = a.index.of(&w.indexer);
        if let Some(indexer) = indexer {
            let (rows, parts) = ((count, n_active), (Some(&indexer.keys), &indexer.queries));
            a.index.add_targets(parts, rows, &mut kept, &mut queried);
        }
        match &w.q_a {
            None => {
                queried.push(Target::new(&w.q, &mut *q));
                self.project(h, run, kept, queried);
            }
            Some((q_a, norm)) => {
                let compressed = &mut s.compressed[..n_active * q_a.rows];
                queried.push(Target::new(q_a, &mut *compressed));
                self.project(h, run, kept, queried);
                for row in compressed.chunks_exact_mut(q_a.rows) {
                    rms_norm_in_place(kernels, row, norm, eps);
                }
                let mut targets = Vec::with_capacity(2);
                targets.push(Target::new(&w.q, &mut *q));
                if let Some(indexer) = indexer {
                    let queries = &indexer.queries;
                    a.index.add_compressed(queries, n_active, &mut targets);
                }
                self.multiply(compressed, q_a.rows, &mut targets);
            }
        }
        self.lap(Phase::Project);

        // Cache rows: the shared key first, then the normalized latent.
        if let Some((_, norm)) = &w.kv_a {
            for part in self.parts.iter_mut() {
                for token in part.rows.clone() {
                    let row = &mut projected[token * at.row..(token + 1) * at.row];
                    row.rotate_right(at.shared);
                    let (key, latent) = row.split_at_mut(at.shared);
                    if let Some(gain) = &w.k_norm {
                        rms_norm_in_place(kernels, key, gain, eps);
                    }
                    let rotated = &mut key[..spec.rope_dims];
                    rotate(rotated, rope.row(run.index, token), config.rope);
                    rms_norm_in_place(kernels, latent, norm, eps);
                    let position = part.position(token);
                    part.context.kv.write(run.index, position, row, &[]);
                }
            }
        }
        if let Some(indexer) = indexer {
            self.select(run, indexer, h, &mut a.index, &a.slots);
        }
        if n_active == 0 {
            self.lap(Phase::Rotate);
            return;
        }
        // Each query head starts with the part that meets the shared key.
        let queries = &mut a.q[..n_active * at.n_head * at.row];
        let rows = queries
            .chunks_exact_mut(at.n_head * at.row)
            .zip(q.chunks_exact_mut(q_width));
        for ((query_row, q_row), token) in rows.zip(run.active.clone()) {
            let angles = rope.row(run.index, token);
            let heads = query_row
                .chunks_exact_mut(at.row)
                .zip(q_row.chunks_exact_mut(at.q_head()));
            for (query, head) in heads {
                let shared = &mut head[at.nope..];
                rotate(&mut shared[..spec.rope_dims], angles, config.rope);
                query[..at.shared].copy_from_slice(shared);
            }
        }
        self.lap(Phase::Rotate);

        // Then comes the other part, moved into the latent space.
        match &w.absorb {
            Absorb::Rows(matrices) => self.absorb_rows(matrices, at, q, queries, &mut s.heads),
            Absorb::Columns(matrices) => self.absorb_columns(matrices, at, q, queries, &a.slots),
        }
        if let Some(growth) = &w.growth {
            let rows = queries.chunks_exact_mut(at.n_head * at.row);
            for (row, token) in rows.zip(run.active.clone()) {
                let position = part_of(self.parts, token).position(token);
                for (query, factor) in row.chunks_exact_mut(at.row).zip(growth.at(position)) {
                    query.iter_mut().for_each(|value| *value *= factor);
                }
            }
        }
        self.lap(Phase::Project);

        let attended = &mut a.attended[..n_active * at.n_head * at.row];
        let seen = match (a.index.selection_of(spec), spec.window) {
            (Some(selection), _) => Seen::Chosen(selection),
            (None, 0) => Seen::All(1),
            (None, window) => Seen::Window(window),
        };
        // A layer without a cache of its own reads an earlier layer's.
        let source = spec.kv_source.unwrap_or(run.index);
        let query = SharedQuery {
            q: queries,
            first_row: run.active.start,
            n_head: at.n_head,
            width: at.row,
            scale: spec.attention_scale,
            sinks: w.sinks.as_deref(),
            sources: &[(source, seen)],
        };
        attend_rows(
            &self.engine,
            self.parts,
            &query,
            &a.slots,
            &mut a.partials,
            attended,
        );
        self.lap(Phase::Attention);

        // Each head's value is its attended latent through the value half of
        // its up-projection. The latent follows the shared key.
        let heads = &mut s.heads;
        for (token, row) in attended.chunks_exact(at.n_head * at.row).enumerate() {
            for (head, attended) in row.chunks_exact(at.row).enumerate() {
                let place = (head * n_active + token) * at.rank;
                heads.inputs[place..place + at.rank].copy_from_slice(&attended[at.shared..]);
            }
        }
        let outputs = per_head_multiply(self, &w.values, at.n_head, n_active, at.rank, heads);
        let values = &mut s.values[..n_active * at.n_head * at.value];
        gather_by_token(outputs, values, at.n_head, n_active, at.value, at.value, 0);
        // A gate scales one element or all of a head's.
        if n_gates == at.n_head * at.value {
            for (value, &gate) in values.iter_mut().zip(gates.iter()) {
                *value /= 1.0 + exp_approx(-gate);
            }
        } else if n_gates > 0 {
            for (part, &gate) in values.chunks_exact_mut(at.value).zip(gates.iter()) {
                let scale = 1.0 / (1.0 + exp_approx(-gate));
                part.iter_mut().for_each(|value| *value *= scale);
            }
        }
        self.multiply(
            values,
            at.n_head * at.value,
            &mut [Target::new(&w.out, &mut h[..n_active * d])],
        );
        self.lap(Phase::AttentionOut);
    }

    /// Moves the part of every query head that meets the latent into the
    /// latent space with `attn_k_b`, one multiply for all heads. Writes the
    /// results after the shared parts in `queries`.
    fn absorb_rows(
        &mut self,
        matrices: &HeadMatrix,
        at: Widths,
        q: &[f32],
        queries: &mut [f32],
        heads: &mut HeadBuffers,
    ) {
        let n_active = q.len() / (at.n_head * at.q_head());
        for (token, q_row) in q.chunks_exact(at.n_head * at.q_head()).enumerate() {
            for (head, part) in q_row.chunks_exact(at.q_head()).enumerate() {
                let place = (head * n_active + token) * at.nope;
                heads.inputs[place..place + at.nope].copy_from_slice(&part[..at.nope]);
            }
        }
        let outputs = per_head_multiply(self, matrices, at.n_head, n_active, at.nope, heads);
        gather_by_token(
            outputs, queries, at.n_head, n_active, at.rank, at.row, at.shared,
        );
    }

    /// The same with the key half of an older file's `attn_kv_b`. Its rows
    /// are the columns of the map, so each row is decoded and added to the
    /// result, scaled by the query element it stands for. A row is decoded
    /// once for all the batch's tokens. Heads are spread over the threads.
    fn absorb_columns(
        &self,
        matrices: &HeadMatrix,
        at: Widths,
        q: &[f32],
        queries: &mut [f32],
        slots: &Slots,
    ) {
        let engine = &self.engine;
        let kernels = engine.kernels;
        let n_active = q.len() / (at.n_head * at.q_head());
        let output = SharedOutput(queries.as_mut_ptr());
        let head_work = |head: usize, slot: usize| {
            // SAFETY: this thread is the only user of its slot.
            let (_, decoded) = unsafe { &mut *slots.0[slot].get() };
            decoded.resize(at.rank, 0.0);
            // SAFETY: each head writes only its own latent parts, which no
            // other head's slices overlap.
            let latent = |token: usize| unsafe {
                output.slice((token * at.n_head + head) * at.row + at.shared, at.rank)
            };
            (0..n_active).for_each(|token| latent(token).fill(0.0));
            let linear = matrices.head(head);
            for element in 0..at.nope {
                read_row(
                    engine.map,
                    &linear.matrix,
                    linear.first_row + element,
                    decoded,
                );
                for token in 0..n_active {
                    let weight = q[(token * at.n_head + head) * at.q_head() + element];
                    kernels.axpy(weight, decoded, latent(token));
                }
            }
        };
        // Decoding dominates: one row of `rank` per element of each head.
        if at.n_head * at.nope * at.rank * (n_active + 4) <= INLINE_ATTENTION_WORK {
            (0..at.n_head).for_each(|head| head_work(head, 0));
        } else {
            engine.pool.run_slotted(at.n_head, &head_work);
        }
    }
}

/// Applies each head's matrix of `matrices` to that head's inputs, in one
/// multiply for all heads. The inputs are `n_active` vectors of `cols` per
/// head, head after head, at the start of `heads.inputs`. Returns the
/// outputs, in the same order.
pub(super) fn per_head_multiply<'h>(
    pass: &mut Pass<'_, '_>,
    matrices: &HeadMatrix,
    n_head: usize,
    n_active: usize,
    cols: usize,
    heads: &'h mut HeadBuffers,
) -> &'h [f32] {
    let HeadBuffers {
        inputs,
        outputs,
        linears,
    } = heads;
    linears.clear();
    linears.extend((0..n_head).map(|head| matrices.head(head)));
    let outputs = &mut outputs[..n_head * n_active * matrices.rows];
    let mut targets = Vec::with_capacity(n_head);
    let mut rest = &mut *outputs;
    for (head, linear) in linears.iter().enumerate() {
        let (part, tail) = std::mem::take(&mut rest).split_at_mut(n_active * linear.rows);
        rest = tail;
        targets.push(Target {
            linear,
            out: part,
            inputs: Some(head * n_active..(head + 1) * n_active),
        });
    }
    pass.multiply(&inputs[..n_head * n_active * cols], cols, &mut targets);
    drop(targets);
    outputs
}

/// Copies head-major results, `width` floats per head and token, into
/// token-major rows of `n_head` blocks of `stride` floats, `skip` floats
/// into each block.
pub(super) fn gather_by_token(
    head_major: &[f32],
    rows: &mut [f32],
    n_head: usize,
    n_active: usize,
    width: usize,
    stride: usize,
    skip: usize,
) {
    for head in 0..n_head {
        for token in 0..n_active {
            let from = (head * n_active + token) * width;
            let to = (token * n_head + head) * stride + skip;
            rows[to..to + width].copy_from_slice(&head_major[from..from + width]);
        }
    }
}
