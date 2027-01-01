//! Blocks whose mixer is not attention, as programs: short convolutions
//! (LFM), Mamba blocks, delta nets, lightning attention, and blocks without
//! a mixer.
//!
//! A mixer reads the normalized input of every row, since it keeps a state
//! of all of them, and its output projection adds to the rows that are
//! wanted. Its projections are multiplied as attention's are: tiles of half
//! floats for many rows on a device with matrix units, rows of floats
//! otherwise. What comes between them is the block's own shaders, which
//! work in rows of floats, and give its output projection what it reads.
//!
//! Each conversation's state is on the device (`states.rs`). A shader finds
//! it through what the runner writes for each row of a batch: where the
//! conversation's states are, its first row, and how many rows it has. A
//! conversation's rows are scanned one after another, and its channels or
//! heads side by side.

use std::ops::Range;

use super::load::Loaded;
use super::record::{
    DeviceLayer, DeviceMixer, End, FEW, Input, Output, Pending, RANGES, Recorder, Shape, padded,
    tiles,
};
use crate::gpu::program::{CONSTANTS, Dispatch, Groups, Kernel, Push, Span};
use crate::model::config::{Config, DeltaNet, Lightning, Mixer, Ssm};
use crate::model::conv::RECENT;

/// The most positions a convolution sums, which its shader keeps at hand.
pub const MOST_TAPS: usize = 8;

/// The most floats of state per channel of a Mamba 2 block, a few in each
/// invocation of a subgroup.
pub const MOST_STATE: usize = 256;

/// The same where every channel is a head of its own (Mamba 1).
pub const MOST_CHANNEL_STATE: usize = 64;

/// The widest heads of delta nets and lightning attention.
pub const MOST_WIDTH: usize = 256;

/// Rows of a delta net's matrix that a subgroup takes.
const DELTA_ROWS: u32 = 4;

/// The widest row that the buffers of a model's convolutions and recurrent
/// blocks have, for what a batch of them takes.
pub fn mixer_width(config: &Config) -> usize {
    let widths = config.layers.iter().map(|layer| {
        let mamba = |ssm: &Ssm| ssm.inner + ssm.conv_channels() + ssm.heads();
        match (layer.ssm(), layer.mixer) {
            (Some(ssm), _) => mamba(&ssm),
            (_, Mixer::ShortConv) => 3 * config.n_embd,
            (_, Mixer::DeltaNet(shape)) => shape.conv_channels() + shape.value_dim(),
            (_, Mixer::Lightning(shape)) => 3 * shape.heads * shape.width,
            _ => 0,
        }
    });
    widths.max().unwrap_or(0)
}

/// A short convolution block (LFM).
pub struct DeviceConv {
    /// The input gate b, the output gate c and the signal x, one after
    /// another in one matrix.
    pub input: Loaded,
    /// The kernel, tap by tap.
    pub kernel: Loaded,
    pub out: Loaded,
}

/// A Mamba block.
pub struct DeviceMamba {
    pub ssm: Ssm,
    /// The input projection, all of one matrix, which yields the gate z and
    /// the signal x. In Mamba 2 B and C follow the signal, and the time steps
    /// come last.
    pub input: Loaded,
    /// Where the gate and the signal start among its outputs. PLaMo 2's take
    /// turns, head by head, from the first output on.
    pub z_column: usize,
    pub x_column: usize,
    pub conv: Loaded,
    pub conv_bias: Loaded,
    /// The bias of the time steps.
    pub dt_bias: Loaded,
    /// The decay rates: one for each head, or in Mamba 1 one for each element
    /// of each channel's state, element by element.
    pub a: Loaded,
    pub d: Loaded,
    /// The gains of the norm of the gated output (Mamba 2).
    pub norm: Option<Loaded>,
    /// What Mamba 1 and PLaMo 2 make their time steps, B and C with.
    pub low: Option<DeviceLowRank>,
    pub out: Loaded,
}

/// How Mamba 1 and PLaMo 2 make their time steps, B and C: a projection of
/// the convolved signal to the time step in low-rank form, B and C, their
/// norms, and a projection of the time step up to one for each head.
pub struct DeviceLowRank {
    /// The first projection, and its rows of each part. C follows B.
    pub x: Loaded,
    pub steps: Range<usize>,
    pub bc: Range<usize>,
    pub norms: LowNorms,
    /// The projection of the time steps up, without its bias.
    pub dt: Loaded,
}

/// The norms of the time step in low-rank form, B and C.
pub enum LowNorms {
    None,
    /// RMS norms without gains (Falcon Mamba).
    Unit,
    /// With the gains of each (Jamba, PLaMo 2).
    Gains([Loaded; 3]),
}

/// A gated delta net (Qwen3-Next, Qwen3.5).
pub struct DeviceDelta {
    pub shape: DeltaNet,
    /// The map of the queries, keys and values, its kernel, and the bias of
    /// that, which is zeros.
    pub qkv: Loaded,
    pub conv: Loaded,
    pub conv_bias: Loaded,
    /// The output gate.
    pub z: Loaded,
    /// What the betas and the alphas are made of: two maps, or one that
    /// has both, head group by head group (Qwen3-Next).
    pub beta: Loaded,
    pub alpha: Option<Loaded>,
    pub alpha_bias: Loaded,
    pub rates: Loaded,
    pub norm: Loaded,
    pub out: Loaded,
}

/// Lightning attention (MiniMax-01).
pub struct DeviceLightning {
    pub shape: Lightning,
    /// The map of the queries, keys and values, each head's side by side.
    pub qkv: Loaded,
    /// The output gate.
    pub gate: Loaded,
    /// What each head keeps of its matrix from one token to the next.
    pub decays: Loaded,
    /// The gains of the norm of all heads' outputs.
    pub norm: Loaded,
    pub out: Loaded,
}

/// What a mixer reads: the normalized input of every row it keeps a state
/// of.
#[derive(Clone, Copy)]
pub enum Source {
    /// Rows of floats.
    Plain(Span),
    /// Rows of the hidden state times the gains of the norm before the block,
    /// which a few rows take apart, and what that norm scales each row by.
    /// The projections are still to be multiplied by the scales, which the
    /// shaders that read them do before anything else.
    Apart(Span, Span),
    /// Tiles, for many rows on a device with matrix units.
    Tiles(Span),
}

impl Source {
    /// What the projections of each row are still to be multiplied by.
    fn scales(self) -> Option<Span> {
        match self {
            Source::Apart(_, scales) => Some(scales),
            Source::Plain(_) | Source::Tiles(_) => None,
        }
    }
}

/// Where a mixer's output goes.
#[derive(Clone)]
pub struct MixerOut {
    /// The rows that are wanted: the last ones, or none.
    pub rows: Range<usize>,
    /// Through matrix units into what the next norm adds, or through a few
    /// rows' products to the hidden state.
    pub tiles: bool,
    /// The gains of the next norm, where a few rows take it apart.
    pub next: Option<Loaded>,
}

/// A convolution, as `conv.comp` takes it.
struct Convolution {
    /// LFM's gated one, or that of a signal.
    gated: bool,
    taps: usize,
    channels: usize,
    kernel: Loaded,
    bias: Option<Loaded>,
    /// The projections, where its inputs are, and from one row to the next.
    projections: Span,
    tiled: bool,
    first_column: usize,
    /// Channels of a head of PLaMo 2, whose projection has a gate and a
    /// signal for each head in turn. Zero for others.
    takes_turns: usize,
    stride: usize,
    /// What it gives, from row `out_first` of the batch on.
    out: Span,
    out_tiled: bool,
    out_stride: usize,
    out_first: usize,
    /// Where what it gives is copied as tiles as well, for a product of many
    /// rows (Mamba 1).
    copy: Option<Span>,
    /// Where its part of the block's state starts, in floats.
    state: usize,
    /// What its inputs are still to be multiplied by, row by row.
    scales: Option<Span>,
}

/// Where the scan of a Mamba block finds its time steps, B and C.
struct Steps {
    /// The time steps: rows of floats or tiles, `step_stride` wide, the first
    /// head's at `step_column`.
    steps: Span,
    step_stride: usize,
    step_column: usize,
    tiled_steps: bool,
    /// B and C: the first group's B at `b_column`, its C at `c_column`, and
    /// the next group's `group_stride` further on.
    bc: Span,
    bc_stride: usize,
    b_column: usize,
    c_column: usize,
    group_stride: usize,
    tiled_bc: bool,
}

/// How `scan_many.comp` takes the channels of a Mamba block: each row of the
/// state shared by `split` invocations, `own` channels in each invocation,
/// and `rows` rows staged at once.
struct Chunked {
    split: usize,
    own: usize,
    rows: usize,
}

impl Chunked {
    /// Floats of shared memory a workgroup may take.
    const SHARED: usize = 6144;

    /// Floats of each channel's state in an invocation's registers, at
    /// most, channels that it takes, and rows staged at once, at most. These
    /// were the fastest on an RTX 5060 Ti for the shapes of Mamba 2 130M and
    /// Granite 4.0 H 1B: the scans took 155 and 205 microseconds for 512
    /// rows, against 207 and 312 with 8 floats and 16 rows.
    const PER: usize = 16;
    const OWN: usize = 2;
    const ROWS: usize = 8;

    /// The same for Mamba 1, whose elements cost an exponential each. Its
    /// channels are spread over more invocations. On an RTX 3060 its scan
    /// of Mamba 370M took 116 microseconds for 512 rows, against 134 with 8
    /// rows staged at once and 177 with 8 floats in an invocation.
    const PER_ELEMENT: usize = 4;
    const OWN_ELEMENT: usize = 1;
    const ROWS_ELEMENT: usize = 32;

    fn new(ssm: &Ssm) -> Chunked {
        let state = ssm.state;
        let (per, own, most_rows) = match ssm.decays_by_head() {
            true => (Chunked::PER, Chunked::OWN, Chunked::ROWS),
            false => (
                Chunked::PER_ELEMENT,
                Chunked::OWN_ELEMENT,
                Chunked::ROWS_ELEMENT,
            ),
        };
        let mut split = 1;
        while state / split > per && state % (2 * split) == 0 && split < 32 {
            split *= 2;
        }
        let channels = 128 / split * own;
        // B and C in groups of four with their padding, and each channel's
        // rates, signal and parts of its sum.
        let padded = state.next_multiple_of(4 * split);
        let row = 2 * padded + channels * (3 + split);
        Chunked {
            split,
            own,
            rows: (Chunked::SHARED / row).clamp(1, most_rows),
        }
    }

    /// Channels of a workgroup.
    fn channels(&self) -> usize {
        128 / self.split * self.own
    }
}

/// What steps depend on in place of a conversation's states, which are in
/// memory of their own: a part of a layer's.
fn state_part(layer: usize, part: usize) -> Span {
    Span {
        address: (1 << 62) + (1 << 48) + 64 * layer as u64 + 16 * part as u64,
        bytes: 16,
        ..Span::default()
    }
}

impl Recorder<'_> {
    /// A block whose mixer is not attention, and its network if it has one.
    pub(super) fn hybrid(
        &mut self,
        layer: &DeviceLayer,
        inputs: Range<usize>,
        active: Range<usize>,
        shape: &Shape,
    ) {
        let d = padded(self.model.config.n_embd);
        let few = shape.rows <= FEW;
        let many = self.matrices && inputs.len() > FEW;
        if !inputs.is_empty() && !matches!(layer.mixer, DeviceMixer::None) {
            let source = self.mixer_input(layer, &inputs, many, few);
            self.keep_normalized(layer.attn_norm.as_ref(), active.clone());
            let out = MixerOut {
                rows: active.clone(),
                tiles: many && active.len() > FEW,
                next: self.after_mixer(layer).filter(|_| few),
            };
            match &layer.mixer {
                DeviceMixer::ShortConv(w) => self.short_conv(layer, w, source, &inputs, out),
                DeviceMixer::Mamba(w) => self.mamba(layer, w, source, &inputs, out, None),
                DeviceMixer::Delta(w) => self.delta(layer, w, source, &inputs, out),
                DeviceMixer::Lightning(w) => self.lightning(layer, w, source, &inputs, out),
                DeviceMixer::Latent(w) => self.latent(layer, w, source, (&inputs, shape), out),
                DeviceMixer::Attention(_) | DeviceMixer::None => unreachable!("not a mixer here"),
            }
        }
        let Some(ffn) = layer.ffn.as_ref().filter(|_| !active.is_empty()) else {
            return;
        };
        let scratch = *self.scratch;
        if many && active.len() > FEW {
            let input = scratch.h.floats(0, tiles(active.len(), d));
            self.normalize_many(layer.ffn_norm.as_ref(), active.clone(), input);
            self.network_of_many(layer, ffn, input, active);
            return;
        }
        self.add_pending();
        let (input, scales) = match &layer.ffn_norm {
            Some(norm) => {
                let apart = few && layer.ffn_apart.is_some();
                self.normalized(norm, active.clone(), apart, 1)
            }
            None => {
                let x = scratch.x.floats(active.start * d, active.len() * d);
                (Input::Plain(x), None)
            }
        };
        self.network(layer, ffn, input, scales, few, active);
    }

    /// The normalized input of a mixer, for every row it keeps a state of.
    /// A batch of a few rows takes the norm apart where it can.
    fn mixer_input(
        &mut self,
        layer: &DeviceLayer,
        inputs: &Range<usize>,
        many: bool,
        few: bool,
    ) -> Source {
        let scratch = *self.scratch;
        let d = padded(self.model.config.n_embd);
        if many {
            let h = scratch.h.floats(0, tiles(inputs.len(), d));
            self.normalize_many(layer.attn_norm.as_ref(), inputs.clone(), h);
            return Source::Tiles(h);
        }
        self.add_pending();
        let apart = few && layer.attn_apart.is_some();
        match &layer.attn_norm {
            Some(norm) => match self.normalized(norm, inputs.clone(), apart, 0) {
                (Input::Plain(rows), Some(scales)) => Source::Apart(rows, scales),
                (Input::Plain(rows), None) => Source::Plain(rows),
                (Input::Gated { .. }, _) => unreachable!("a norm makes rows"),
            },
            None => Source::Plain(scratch.x.floats(inputs.start * d, inputs.len() * d)),
        }
    }

    /// Multiplies what a mixer reads by one of its maps: into rows that are
    /// `width` floats apart, or into tiles that wide.
    pub(super) fn project(
        &mut self,
        map: Loaded,
        source: Source,
        out: Span,
        count: usize,
        width: usize,
    ) {
        let matrix = self.model.weights.matrix(map);
        match source {
            Source::Plain(x) | Source::Apart(x, _) => {
                self.multiply(matrix, Input::Plain(x), Output::Write(out), count, width)
            }
            Source::Tiles(x) => self.many(matrix, x, out, count, width),
        }
    }

    /// Where the projections of `count` rows of `width` go: buffer `which`.
    pub(super) fn projections(
        &self,
        which: usize,
        source: Source,
        count: usize,
        width: usize,
    ) -> Span {
        let floats = match source {
            Source::Plain(_) | Source::Apart(..) => count * width,
            Source::Tiles(_) => tiles(count, width),
        };
        self.scratch.projections[which].floats(0, floats)
    }

    /// Where the input of an output projection goes, `width` wide.
    fn mixer_result(&self, out: &MixerOut, width: usize) -> Span {
        let floats = match out.tiles {
            true => tiles(out.rows.len(), width),
            false => out.rows.len() * width,
        };
        self.scratch.gated.floats(0, floats)
    }

    /// A mixer's output projection, of what `input` has for the wanted rows,
    /// which adds to them.
    pub(super) fn mixer_output(
        &mut self,
        layer: &DeviceLayer,
        map: Loaded,
        input: Span,
        out: MixerOut,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let matrix = model.weights.matrix(map);
        let count = out.rows.len();
        if out.tiles {
            let parts = self.many_parts(matrix, input, scratch.update, count, d, RANGES);
            self.pending = Some(Pending {
                rows: out.rows,
                after: layer.attn_after,
                parts,
                scale: None,
            });
            return;
        }
        let x = scratch.x.floats(out.rows.start * d, count * d);
        let input = Input::Plain(input);
        let end = End {
            after: layer.attn_after,
            ..End::default()
        };
        self.add_block(matrix, input, end, out.next, x, out.rows);
    }

    /// A short convolution block (LFM): `c * conv(b * x)`, which the output
    /// projection reads.
    fn short_conv(
        &mut self,
        layer: &DeviceLayer,
        w: &DeviceConv,
        source: Source,
        inputs: &Range<usize>,
        out: MixerOut,
    ) {
        let config = &self.model.config;
        let (n_embd, count) = (config.n_embd, inputs.len());
        let width = padded(3 * n_embd);
        let projections = self.projections(0, source, count, width);
        self.project(w.input, source, projections, count, width);
        let result = self.mixer_result(&out, padded(n_embd));
        let convolution = Convolution {
            gated: true,
            taps: config.conv_kernel,
            channels: n_embd,
            kernel: w.kernel,
            bias: None,
            projections,
            tiled: matches!(source, Source::Tiles(_)),
            first_column: 0,
            takes_turns: 0,
            stride: width,
            out: result,
            out_tiled: out.tiles,
            out_stride: padded(n_embd),
            out_first: out.rows.start,
            copy: None,
            state: layer.state,
            scales: source.scales(),
        };
        self.convolve(layer, &convolution, count, false);
        if !out.rows.is_empty() {
            self.mixer_output(layer, w.out, result, out);
        }
    }

    /// A Mamba block: the convolution of its signal, the scan, and its gated
    /// output, which the output projection reads. Mamba 2 normalizes that
    /// output in groups. Mamba 1 and PLaMo 2 make their time steps, B and C
    /// from the convolved signal before the scan (`low_rank`). What
    /// `between` records comes after the convolution and before the scan:
    /// the attention of a block beside it.
    pub(super) fn mamba(
        &mut self,
        layer: &DeviceLayer,
        w: &DeviceMamba,
        source: Source,
        inputs: &Range<usize>,
        out: MixerOut,
        between: Option<&mut dyn FnMut(&mut Self)>,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let weights = &model.weights;
        let ssm = w.ssm;
        let (inner, channels, heads) = (ssm.inner, ssm.conv_channels(), ssm.heads());
        let count = inputs.len();
        let tiled = matches!(source, Source::Tiles(_));
        let width = padded(weights.matrix(w.input).rows);
        let projections = self.projections(0, source, count, width);
        self.project(w.input, source, projections, count, width);
        // A signal that is projected again has rows of whole groups for that,
        // and many rows are copied as tiles.
        let signal_stride = match w.low {
            Some(_) => padded(inner),
            None => channels,
        };
        let signal = scratch.signal.floats(0, count * signal_stride);
        let copy = match (&w.low, tiled) {
            (Some(_), true) => Some(scratch.gated.floats(0, tiles(count, signal_stride))),
            _ => None,
        };
        let takes_turns = match ssm.plamo_heads {
            0 => 0,
            heads => inner / heads,
        };
        let convolution = Convolution {
            gated: false,
            taps: ssm.conv_kernel,
            channels,
            kernel: w.conv,
            bias: Some(w.conv_bias),
            projections,
            tiled,
            first_column: w.x_column,
            takes_turns,
            stride: width,
            out: signal,
            out_tiled: false,
            out_stride: signal_stride,
            out_first: 0,
            copy,
            state: layer.state,
            scales: source.scales(),
        };
        self.convolve(layer, &convolution, count, false);
        if let Some(between) = between {
            between(self);
        }
        let steps = match &w.low {
            Some(low) => {
                let input = match copy {
                    Some(copy) => Source::Tiles(copy),
                    None => Source::Plain(signal),
                };
                self.low_rank(&ssm, low, input, count)
            }
            // Mamba 2's time steps are where the input projection left them,
            // and B and C of each group are in the convolved signal.
            None => Steps {
                steps: projections,
                step_stride: width,
                step_column: inner + channels,
                tiled_steps: tiled,
                bc: signal,
                bc_stride: channels,
                b_column: inner,
                c_column: inner + ssm.groups * ssm.state,
                group_stride: ssm.state,
                tiled_bc: false,
            },
        };

        // The scan. Many rows go through it a chunk at a time. Mamba 2's time
        // steps are projections of the input, which may still need its scales.
        let y = scratch.scanned.floats(0, count * inner);
        let scales = source.scales();
        let step_scales = scales.filter(|_| w.low.is_none());
        let mut constants = [0; CONSTANTS];
        constants[0] = self.subgroup;
        constants[1] = ssm.state as u32;
        constants[2] = (inner / heads) as u32;
        constants[3] = u32::from(steps.tiled_steps)
            | if steps.tiled_bc { 2 } else { 0 }
            | if ssm.decays_by_head() { 0 } else { 4 };
        constants[4] = 1;
        constants[5] = step_scales.is_some().into();
        let per_group = (128 / self.subgroup).max(1) as usize;
        let mut kernel = Kernel::Scan;
        let mut workgroups = inner.div_ceil(per_group);
        if tiled {
            let chunked = Chunked::new(&ssm);
            (constants[5], constants[6]) = (chunked.split as u32, chunked.own as u32);
            constants[0] = chunked.rows as u32;
            kernel = Kernel::ScanMany;
            // Each group of heads takes workgroups of its own.
            workgroups = ssm.groups * (inner / ssm.groups).div_ceil(chunked.channels());
        }
        let scan_part = state_part(layer.index, 1);
        let mut reads = vec![signal, steps.steps, steps.bc, scratch.parts, scan_part];
        reads.extend(step_scales);
        self.program.dispatch(Dispatch {
            kernel,
            constants,
            push: Push::new()
                .span(&signal)
                .span(&steps.steps)
                .span(&weights.span(w.dt_bias))
                .span(&steps.bc)
                .span(&weights.span(w.a))
                .span(&weights.span(w.d))
                .span(&y)
                .span(&scratch.parts)
                .u32(signal_stride)
                .u32(steps.step_stride)
                .u32(steps.step_column)
                .u32(steps.bc_stride)
                .u32(steps.b_column)
                .u32(steps.c_column)
                .u32(steps.group_stride)
                .u32(inner)
                .u32(heads / ssm.groups)
                .u32(layer.state + (ssm.conv_kernel - 1) * channels)
                .span(&step_scales.unwrap_or(y)),
            groups: Groups([workgroups as u32, self.conversations(count) as u32, 1]),
            reads,
            writes: vec![y, scan_part],
        });
        if out.rows.is_empty() {
            return;
        }

        // The gate, and the norm of each group of channels.
        let result = self.mixer_result(&out, padded(inner));
        let mut constants = [0; CONSTANTS];
        constants[1] = 1;
        constants[2] = w.norm.is_some().into();
        constants[4] = u32::from(tiled) | if out.tiles { 2 } else { 0 };
        constants[5] = scales.is_some().into();
        let (by_subgroup, groups) = self.gated_groups(ssm.groups, inner / ssm.groups, &out);
        constants[6] = by_subgroup;
        let gain = w.norm.map_or(y, |gain| weights.span(gain));
        let mut reads = vec![y, projections];
        reads.extend(scales);
        self.program.dispatch(Dispatch {
            kernel: Kernel::Gated,
            constants,
            push: Push::new()
                .span(&y)
                .span(&projections)
                .span(&gain)
                .span(&result)
                .u32(inner)
                .u32(inner / ssm.groups)
                .u32(1)
                .u32(width)
                .u32(w.z_column)
                .u32(takes_turns)
                .u32(padded(inner))
                .u32(out.rows.start - inputs.start)
                .f32(model.config.norm_eps)
                .u32(0)
                .span(&scales.unwrap_or(y)),
            groups,
            reads,
            writes: vec![result],
        });
        self.mixer_output(layer, w.out, result, out);
    }

    /// How `gated.comp` makes `groups` groups of a norm, `group` elements
    /// each, of the wanted rows: whether a subgroup makes each, and the
    /// workgroups. A workgroup of a row makes one group after another, each
    /// waiting for a sum of the workgroup's. Small groups are a subgroup's
    /// each, so that none waits for another: the 16 heads of Qwen3.5 0.8B
    /// took 7 us less a token that way on an RTX 5060 Ti.
    fn gated_groups(&self, groups: usize, group: usize, out: &MixerOut) -> (u32, Groups) {
        let rows = out.rows.len() as u32;
        if !self.fuses_recurrent || groups < 2 || group > 1024 {
            return (0, Groups([rows, 1, 1]));
        }
        let per_workgroup = (128 / self.subgroup).max(1) as usize;
        (1, Groups([groups.div_ceil(per_workgroup) as u32, rows, 1]))
    }

    /// Mamba 1's and PLaMo 2's time steps, B and C, from the convolved
    /// signal of `count` rows: its projection to the time step in low-rank
    /// form, B and C, their norms, and the projection of the time steps up
    /// to one for each head. Returns where the scan finds them.
    fn low_rank(&mut self, ssm: &Ssm, low: &DeviceLowRank, signal: Source, count: usize) -> Steps {
        let (model, scratch) = (self.model, *self.scratch);
        let weights = &model.weights;
        let tiled = matches!(signal, Source::Tiles(_));
        let floats = |width: usize| match tiled {
            true => tiles(count, width),
            false => count * width,
        };
        let rank = low.steps.len();
        let (low_stride, bc_stride) = (padded(rank), padded(2 * ssm.state));
        let low_steps = scratch.projections[3].floats(0, floats(low_stride));
        let bc = scratch.projections[1].floats(0, floats(bc_stride));
        // The two parts of the first projection go where they are read.
        let x = weights.matrix(low.x);
        let parts = [
            (low.steps.clone(), low_steps, low_stride),
            (low.bc.clone(), bc, bc_stride),
        ];
        for (rows, out, stride) in parts {
            let part = x.part(rows);
            match signal {
                Source::Plain(rows) => {
                    self.multiply(&part, Input::Plain(rows), Output::Write(out), count, stride)
                }
                Source::Tiles(tiles) => self.many(&part, tiles, out, count, stride),
                Source::Apart(..) => unreachable!("the convolution applied the scales"),
            }
        }

        // The norms. The next projection reads whole groups of 32 of the time
        // steps, and tiles of values as they are, so those are made ready.
        let (norms, gains) = match low.norms {
            LowNorms::None => (0, None),
            LowNorms::Unit => (1, None),
            LowNorms::Gains(gains) => (2, Some(gains.map(|gain| weights.span(gain)))),
        };
        if norms > 0 || tiled || rank % 32 != 0 {
            let mut constants = [0; CONSTANTS];
            constants[1] = tiled.into();
            constants[2] = norms;
            // Without norms, B and C are as they should be.
            let parts = if norms > 0 { 3 } else { 1 };
            let [step_gain, b_gain, c_gain] = gains.unwrap_or([bc; 3]);
            self.program.dispatch(Dispatch {
                kernel: Kernel::LowRank,
                constants,
                push: Push::new()
                    .span(&low_steps)
                    .span(&bc)
                    .span(&step_gain)
                    .span(&b_gain)
                    .span(&c_gain)
                    .u32(rank)
                    .u32(ssm.state)
                    .u32(low_stride)
                    .u32(bc_stride)
                    .u32(0)
                    .u32(ssm.state)
                    .f32(model.config.norm_eps),
                groups: Groups([count as u32, parts, 1]),
                reads: vec![low_steps, bc],
                writes: vec![low_steps, bc],
            });
        }

        // The time steps of each head, without their bias, which the scan adds.
        let dt = weights.matrix(low.dt);
        let step_stride = padded(dt.rows);
        let steps = scratch.projections[2].floats(0, floats(step_stride));
        match tiled {
            true => self.many(dt, low_steps, steps, count, step_stride),
            false => {
                let input = Input::Plain(low_steps);
                self.multiply(dt, input, Output::Write(steps), count, step_stride)
            }
        }
        Steps {
            steps,
            step_stride,
            step_column: 0,
            tiled_steps: tiled,
            bc,
            bc_stride,
            b_column: 0,
            c_column: ssm.state,
            group_stride: 0,
            tiled_bc: tiled,
        }
    }

    /// A gated delta net: the convolution of its queries, keys and values,
    /// the scan, and its normalized and gated output, which the output
    /// projection reads.
    fn delta(
        &mut self,
        layer: &DeviceLayer,
        w: &DeviceDelta,
        source: Source,
        inputs: &Range<usize>,
        out: MixerOut,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let weights = &model.weights;
        let net = w.shape;
        let (heads, width, channels) = (net.heads, net.width, net.conv_channels());
        let value_dim = net.value_dim();
        let count = inputs.len();
        let tiled = matches!(source, Source::Tiles(_));
        let grouped = w.alpha.is_none();
        // Queries, keys and values; the output gate; betas and alphas.
        let qkv_width = padded(channels);
        let z_width = padded(value_dim);
        let gate_width = padded(if grouped { 2 * heads } else { heads });
        let qkv = self.projections(0, source, count, qkv_width);
        let z = self.projections(1, source, count, z_width);
        let betas = self.projections(2, source, count, gate_width);
        let alphas = self.projections(3, source, count, gate_width);
        self.project(w.qkv, source, qkv, count, qkv_width);
        self.project(w.z, source, z, count, z_width);
        self.project(w.beta, source, betas, count, gate_width);
        if let Some(alpha) = w.alpha {
            self.project(alpha, source, alphas, count, gate_width);
        }
        let alphas = if grouped { betas } else { alphas };
        let signal = scratch.signal.floats(0, count * channels);
        let convolution = Convolution {
            gated: false,
            taps: net.conv_kernel,
            channels,
            kernel: w.conv,
            bias: Some(w.conv_bias),
            projections: qkv,
            tiled,
            first_column: 0,
            takes_turns: 0,
            stride: qkv_width,
            out: signal,
            out_tiled: false,
            out_stride: channels,
            out_first: 0,
            copy: None,
            state: layer.state,
            scales: source.scales(),
        };
        // The scan convolves its own inputs where it can.
        let inside = self.scan_convolves(source);
        if !inside {
            self.convolve(layer, &convolution, count, false);
        }

        // The scan. Many rows go through it a chunk at a time. The betas and
        // alphas may still need the scales of their rows.
        let y = scratch.scanned.floats(0, count * value_dim);
        let scales = source.scales();
        let mut constants = [0; CONSTANTS];
        constants[0] = self.subgroup;
        constants[1] = width as u32;
        constants[2] = DELTA_ROWS;
        constants[3] = u32::from(tiled) | if scales.is_some() { 2 } else { 0 };
        constants[4] = grouped.into();
        constants[6] = if inside { net.conv_kernel as u32 } else { 0 };
        let rows_per_group = (128 / self.subgroup).max(1) * DELTA_ROWS;
        let mut groups_per_head = (width as u32).div_ceil(rows_per_group);
        let mut kernel = Kernel::Delta;
        if tiled {
            groups_per_head = (width as u32).div_ceil(32);
            constants[0] = self.delta_chunk(width, heads * groups_per_head as usize);
            kernel = Kernel::DeltaMany;
        }
        let scan_part = state_part(layer.index, 1);
        let key_dim = net.key_heads * width;
        // Where the scan convolves, it reads the projection, and the state of
        // the convolution.
        let (input, stride) = match inside {
            true => (qkv, qkv_width),
            false => (signal, channels),
        };
        let mut reads = vec![input, betas, alphas, scratch.parts, scan_part];
        reads.extend(scales);
        if inside {
            reads.push(state_part(layer.index, 0));
        }
        self.program.dispatch(Dispatch {
            kernel,
            constants,
            push: Push::new()
                .span(&input)
                .span(&betas)
                .span(&alphas)
                .span(&weights.span(w.rates))
                .span(&weights.span(w.alpha_bias))
                .span(&y)
                .span(&scratch.parts)
                .u32(stride)
                .u32(key_dim)
                .u32(2 * key_dim)
                .u32(gate_width)
                .u32(heads)
                .u32(net.key_heads)
                .u32(layer.state + (net.conv_kernel - 1) * channels)
                .f32(net.unit_eps)
                .span(&scales.unwrap_or(y))
                .span(&weights.span(w.conv))
                .span(&weights.span(w.conv_bias)),
            groups: Groups([
                heads as u32 * groups_per_head,
                self.conversations(count) as u32,
                1,
            ]),
            reads,
            writes: vec![y, scan_part],
        });
        // The new inputs are kept once every workgroup has read the old ones.
        if inside {
            self.convolve(layer, &convolution, count, true);
        }
        if out.rows.is_empty() {
            return;
        }

        // The norm of each head, and the gate.
        let result = self.mixer_result(&out, padded(value_dim));
        let mut constants = [0; CONSTANTS];
        constants[1] = 2;
        constants[2] = 1;
        constants[3] = net.sigmoid.into();
        constants[4] = u32::from(tiled) | if out.tiles { 2 } else { 0 };
        constants[5] = scales.is_some().into();
        let (by_subgroup, groups) = self.gated_groups(heads, width, &out);
        constants[6] = by_subgroup;
        let mut reads = vec![y, z];
        reads.extend(scales);
        self.program.dispatch(Dispatch {
            kernel: Kernel::Gated,
            constants,
            push: Push::new()
                .span(&y)
                .span(&z)
                .span(&weights.span(w.norm))
                .span(&result)
                .u32(value_dim)
                .u32(width)
                .u32(0)
                .u32(z_width)
                .u32(0)
                .u32(0)
                .u32(padded(value_dim))
                .u32(out.rows.start - inputs.start)
                .f32(model.config.norm_eps)
                .u32(0)
                .span(&scales.unwrap_or(y)),
            groups,
            reads,
            writes: vec![result],
        });
        self.mixer_output(layer, w.out, result, out);
    }

    /// Lightning attention: the scan of the queries, keys and values, which
    /// the delta nets' shaders take through a SiLU, and the norm of all
    /// heads' outputs under a sigmoid gate, which the output projection
    /// reads.
    fn lightning(
        &mut self,
        layer: &DeviceLayer,
        w: &DeviceLightning,
        source: Source,
        inputs: &Range<usize>,
        out: MixerOut,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let weights = &model.weights;
        let Lightning { heads, width } = w.shape;
        let dim = heads * width;
        let count = inputs.len();
        let tiled = matches!(source, Source::Tiles(_));
        let (qkv_width, gate_width) = (padded(3 * dim), padded(dim));
        let qkv = self.projections(0, source, count, qkv_width);
        let gate = self.projections(1, source, count, gate_width);
        self.project(w.qkv, source, qkv, count, qkv_width);
        self.project(w.gate, source, gate, count, gate_width);

        // The scan. Many rows go through it a chunk at a time.
        let y = scratch.scanned.floats(0, count * dim);
        let mut constants = [0; CONSTANTS];
        constants[0] = self.subgroup;
        constants[1] = width as u32;
        constants[2] = DELTA_ROWS;
        constants[3] = tiled.into();
        constants[5] = 1;
        let rows_per_group = (128 / self.subgroup).max(1) * DELTA_ROWS;
        let mut groups_per_head = (width as u32).div_ceil(rows_per_group);
        let mut kernel = Kernel::Delta;
        if tiled {
            groups_per_head = (width as u32).div_ceil(32);
            constants[0] = self.delta_chunk(width, heads * groups_per_head as usize);
            kernel = Kernel::DeltaMany;
        }
        let scan_part = state_part(layer.index, 1);
        let decays = weights.span(w.decays);
        self.program.dispatch(Dispatch {
            kernel,
            constants,
            push: Push::new()
                .span(&qkv)
                .span(&qkv)
                .span(&qkv)
                .span(&decays)
                .span(&decays)
                .span(&y)
                .span(&scratch.parts)
                .u32(qkv_width)
                .u32(width)
                .u32(2 * width)
                .u32(0)
                .u32(heads)
                .u32(heads)
                .u32(layer.state)
                .f32(0.0),
            groups: Groups([
                heads as u32 * groups_per_head,
                self.conversations(count) as u32,
                1,
            ]),
            reads: vec![qkv, scratch.parts, scan_part],
            writes: vec![y, scan_part],
        });
        if out.rows.is_empty() {
            return;
        }

        // The norm of all heads together, and the gate.
        let result = self.mixer_result(&out, padded(dim));
        let mut constants = [0; CONSTANTS];
        constants[1] = 2;
        constants[2] = 1;
        constants[3] = 1;
        constants[4] = u32::from(tiled) | if out.tiles { 2 } else { 0 };
        self.program.dispatch(Dispatch {
            kernel: Kernel::Gated,
            constants,
            push: Push::new()
                .span(&y)
                .span(&gate)
                .span(&weights.span(w.norm))
                .span(&result)
                .u32(dim)
                .u32(dim)
                .u32(1)
                .u32(gate_width)
                .u32(0)
                .u32(0)
                .u32(padded(dim))
                .u32(out.rows.start - inputs.start)
                .f32(model.config.norm_eps),
            groups: Groups([out.rows.len() as u32, 1, 1]),
            reads: vec![y, gate],
            writes: vec![result],
        });
        self.mixer_output(layer, w.out, result, out);
    }

    /// Rows that `delta_many.comp` stages at once, for heads `width` wide,
    /// where a conversation takes `workgroups` workgroups. A row is queries
    /// and keys in groups of four with their padding, the values of a
    /// workgroup's 32 rows of the matrix, and three numbers.
    ///
    /// More rows are faster, up to 32, as long as the device holds every
    /// workgroup at once. With 32 rows of heads 128 wide a core holds two
    /// workgroups, with 28 three. For Qwen3.5 0.8B's 64 workgroups an RTX
    /// 3060's 28 cores took 429 microseconds with 28 rows and 570 with 32,
    /// and an RTX 5060 Ti's 36 cores 317 and 269.
    fn delta_chunk(&self, width: usize, workgroups: usize) -> u32 {
        let row = 2 * width.next_multiple_of(16) + 32 + 4;
        let floats = self.shared_memory / 4;
        let most = if workgroups <= 2 * self.cores { 32 } else { 28 };
        (floats / row).clamp(1, most) as u32
    }

    /// Workgroups that a step that takes one for each conversation needs, of
    /// a batch of `count` rows: one where they are all of one conversation,
    /// and one for each row otherwise, of which those of the first rows of
    /// conversations work.
    fn conversations(&self, count: usize) -> usize {
        match self.whole {
            true => 1,
            false => count,
        }
    }

    /// Whether the scan of a delta net convolves its own inputs, which saves a
    /// step that it waits for: where each conversation has one row in the
    /// batch, the projections are rows of floats, and the device's kernels
    /// can. On an RTX 5060 Ti that made Qwen3.5 0.8B generate 3 percent
    /// faster. Mamba 2's scan did the same at first, and was as fast as with
    /// the convolution as a step of its own (Granite 4.0 H) or slower
    /// (Falcon-H1): each of its workgroups convolved all of B and C again.
    fn scan_convolves(&self, source: Source) -> bool {
        self.fuses_recurrent && self.single && !matches!(source, Source::Tiles(_))
    }

    /// Records a convolution of `count` rows. Where each conversation has one
    /// row, a step makes the outputs and keeps the inputs. Otherwise the
    /// inputs are kept by a step of their own once all outputs are made.
    /// That step alone is recorded with `kept_only`, where the scan makes
    /// the outputs.
    fn convolve(&mut self, layer: &DeviceLayer, conv: &Convolution, count: usize, kept_only: bool) {
        let weights = &self.model.weights;
        let scratch = *self.scratch;
        let part = state_part(layer.index, 0);
        let passes: &[u32] = match (kept_only, self.single) {
            (true, _) => &[2],
            (false, true) => &[3],
            (false, false) => &[1, 2],
        };
        for &pass in passes {
            let mut constants = [0; CONSTANTS];
            constants[1] = conv.taps as u32;
            constants[2] = if conv.gated { 1 } else { 2 };
            constants[3] = (conv.taps.saturating_sub(1) + RECENT) as u32;
            constants[4] = pass;
            constants[5] = u32::from(conv.tiled)
                | if conv.out_tiled { 2 } else { 0 }
                | if conv.copy.is_some() { 4 } else { 0 };
            constants[6] = conv.takes_turns as u32;
            let outputs = pass & 1 != 0;
            let widest = match outputs {
                true => conv.channels.max(conv.out_stride),
                false => conv.channels,
            };
            let rows = match pass {
                2 => self.conversations(count),
                _ => count,
            };
            let mut writes = Vec::new();
            if outputs {
                writes.push(conv.out);
                writes.extend(conv.copy);
            }
            if pass & 2 != 0 {
                writes.push(part);
            }
            constants[0] = conv.scales.is_some().into();
            let bias = conv
                .bias
                .map_or(conv.projections, |bias| weights.span(bias));
            let mut reads = vec![conv.projections, scratch.parts, part];
            reads.extend(conv.scales);
            self.program.dispatch(Dispatch {
                kernel: Kernel::Conv,
                constants,
                push: Push::new()
                    .span(&conv.projections)
                    .span(&conv.out)
                    .span(&weights.span(conv.kernel))
                    .span(&bias)
                    .span(&scratch.parts)
                    .span(&conv.copy.unwrap_or(conv.out))
                    .u32(conv.channels)
                    .u32(conv.stride)
                    .u32(conv.first_column)
                    .u32(conv.out_stride)
                    .u32(conv.out_first)
                    .u32(conv.state)
                    .span(&conv.scales.unwrap_or(conv.projections)),
                groups: Groups([widest.div_ceil(4 * 128) as u32, rows as u32, 1]),
                reads,
                writes,
            });
        }
    }
}
