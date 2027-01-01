//! The layers of a model as a program.
//!
//! A batch of a few rows is how tokens are generated, and the time of a
//! token on a small model is mostly that of the steps that wait for each
//! other. So it is recorded with as few of them as there can be, five for a
//! usual layer:
//!
//! 1. The query, key and value projections of the hidden state. The norm
//!    before them is taken apart: the gains were applied by what wrote the
//!    hidden state, and what the norm scales by is computed at the same time
//!    as the projections, and applied by whatever reads those.
//! 2. Attention, with the rotation, the norms and the cache.
//! 3. The output projection, which adds to the hidden state.
//! 4. The gate and up projections, with their norm as in 1.
//! 5. The down projection, which applies the activation to its inputs and
//!    adds to the hidden state.
//!
//! A larger batch is how prompts are read. There the arithmetic decides, and
//! the parts are steps of their own. On a device with matrix units, all that
//! those read and write is tiles of half floats (`tiles.glsl`). Of the last
//! layer, only the rows that are wanted are computed, as a few rows are.
//!
//! Blocks whose mixer is not attention are recorded in `mixers.rs`.

use std::ops::Range;

use super::adapters::Adding;
use super::conformer::{DeviceConformer, Sines};
use super::ends::DeviceEnd;
use super::front::DeviceFront;
pub use super::latent::DeviceLatent;
use super::load::{DeviceMatrix, Loaded, Weights};
use super::mixers::{DeviceConv, DeviceDelta, DeviceLightning, DeviceMamba, MixerOut, Source};
pub use super::streams::{DeviceAltup, DeviceAltupLayer};
use crate::gpu::program::{CONSTANTS, Dispatch, Groups, Kernel, Program, Push, Span};
use crate::model::config::{Activation, Config, Gating, LayerSpec, Rope, Temperature};
use crate::model::kv::CacheType;

/// The most rows that the kernel for few vectors takes.
pub const FEW: usize = 8;

/// Ranges of columns that a matrix is split into at most.
pub const RANGES: usize = 4;

/// The most likely tokens of a row that `top.comp` finds, and the logits
/// that a workgroup of it sorts. They are the shader's `TOP` and `PART`.
pub const TOP: usize = crate::model::forward::TOP_TOKENS;
const TOP_PART: usize = 2048;

/// Pairs of a token and its logit that a row's lists take after the first
/// pass of `top.comp` and after the second, of a vocabulary of `n_vocab`.
pub fn top_pairs(n_vocab: usize) -> (usize, usize) {
    let first = n_vocab.div_ceil(TOP_PART) * TOP;
    (first, first.div_ceil(TOP_PART) * TOP)
}

/// A norm in device memory.
#[derive(Clone, Copy)]
pub struct DeviceNorm {
    pub gain: Option<Loaded>,
    pub bias: Option<Loaded>,
}

/// What a norm of queries or keys is of.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    /// Each head, with the same gains.
    Head,
    /// Each head, with gains of its own.
    OwnGains,
    /// All heads together.
    Row,
}

/// An attention block.
pub struct DeviceAttention {
    pub q: Loaded,
    /// Keys and values. A layer that reads another layer's cache has none.
    pub kv: Option<(Loaded, Option<Loaded>)>,
    pub q_norm: Option<(Loaded, NormKind)>,
    pub k_norm: Option<(Loaded, NormKind)>,
    pub gate: Option<Loaded>,
    pub sinks: Option<Loaded>,
    pub out: Loaded,
}

/// A feed-forward network.
pub struct DeviceDense {
    pub gate: Option<Loaded>,
    pub up: Loaded,
    pub down: Loaded,
}

/// The same projection of every expert, in one matrix.
#[derive(Clone, Copy)]
pub struct ExpertMap {
    pub matrix: Loaded,
    /// Rows of one expert's projection, rows from one expert's to the next,
    /// and the row where expert zero's starts.
    pub rows: usize,
    pub stride: usize,
    pub offset: usize,
}

/// A mixture of experts.
pub struct DeviceExperts {
    /// Scores every expert for a row.
    pub router: Loaded,
    /// Added to the scores when experts are chosen, but not to the weights.
    pub choice_bias: Option<Loaded>,
    pub gate: Option<ExpertMap>,
    pub up: ExpertMap,
    pub down: ExpertMap,
    /// The biases of each expert's gate, up and down projections, a row for
    /// each expert (gpt-oss).
    pub biases: Option<[Loaded; 3]>,
    /// A network that every row goes through as well, and its gate.
    pub shared: Option<(DeviceDense, Option<Loaded>)>,
    /// Experts there are, and experts that each row goes through.
    pub count: usize,
    pub used: usize,
}

/// A block's feed-forward network.
pub enum DeviceFfn {
    Dense(DeviceDense),
    Experts(Box<DeviceExperts>),
}

impl DeviceFfn {
    /// Floats of the widest row that the network's projections make.
    pub fn width(&self, weights: &Weights) -> usize {
        let rows = |map: Loaded| padded(weights.matrix(map).rows);
        match self {
            DeviceFfn::Dense(dense) => rows(dense.up),
            DeviceFfn::Experts(experts) => {
                let shared = experts.shared.as_ref();
                let shared = shared.map_or(0, |(dense, _)| rows(dense.up));
                padded(experts.up.rows).max(shared)
            }
        }
    }
}

/// How a block takes the input it has of its own, after its network (Gemma
/// 4): a gate made of the hidden state, through a GELU and times the input,
/// is projected back up and joins the hidden state behind a norm.
pub struct DevicePerLayer {
    pub gate: Loaded,
    pub proj: Loaded,
    pub post_norm: Loaded,
}

/// How the inputs that each layer has of its own are made.
pub struct DeviceInputs {
    /// Elements of each layer's input.
    pub width: usize,
    /// The projection of the embeddings, and the gains of the norm of each
    /// layer's part of it, where the device makes the inputs. `None` where
    /// the CPU makes them whole, because it runs the first layers.
    pub projection: Option<(Loaded, Loaded)>,
    /// Whether the CPU gives each row's own embeddings for the inputs. Not
    /// in a model without them (EmbeddingGemma 2).
    pub embedded: bool,
}

/// What a block mixes positions with.
pub enum DeviceMixer {
    Attention(DeviceAttention),
    ShortConv(DeviceConv),
    Mamba(DeviceMamba),
    Delta(DeviceDelta),
    Lightning(DeviceLightning),
    /// Latent attention (DeepSeek V2 and V3).
    Latent(Box<DeviceLatent>),
    /// Nothing: the block is its network alone (Nemotron-H).
    None,
}

/// What a half of a block puts out goes through before it joins the hidden
/// state.
#[derive(Clone, Copy)]
pub enum After {
    /// An RMS norm with these gains.
    Norm(Loaded),
    /// These gains alone, which some encoders of images have (LayerScale).
    Gains(Loaded),
}

impl After {
    fn gains(self) -> Loaded {
        match self {
            After::Norm(gains) | After::Gains(gains) => gains,
        }
    }

    /// The part of the norm's shader that does it.
    fn part(self) -> u32 {
        match self {
            After::Norm(_) => 2,
            After::Gains(_) => 1024,
        }
    }
}

/// The least and the most that the numbers of a row may be.
pub type Limit = (f32, f32);

/// What the rows that a block's maps read and make are kept between, where it
/// has such limits (Gemma 4's encoder of images). Maps that read the same rows
/// have the same limits for them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    /// What the query, key and value maps read, and what each of them makes.
    pub heads: Limit,
    pub q: Limit,
    pub k: Limit,
    pub v: Limit,
    /// What the output map of attention reads and makes.
    pub attended: Limit,
    pub out: Limit,
    /// What the up and gate maps read, and what each of them makes.
    pub network: Limit,
    pub up: Limit,
    pub gate: Limit,
    /// What the down map reads and makes.
    pub act: Limit,
    pub down: Limit,
}

impl Limits {
    /// Those of a network alone: for what its first map reads and makes, and for what the
    /// one that takes it back does.
    pub fn of_network([network, up]: [Limit; 2], [act, down]: [Limit; 2]) -> Limits {
        let none = (f32::MIN, f32::MAX);
        Limits {
            heads: none,
            q: none,
            k: none,
            v: none,
            attended: none,
            out: none,
            network,
            up,
            gate: none,
            act,
            down,
        }
    }
}

/// How rows are stored.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Stored {
    Floats,
    /// Tiles of half floats, which a product with many rows reads.
    Tiles,
    /// The tiles that it makes, whose numbers are 16 times smaller than they
    /// should be.
    Products,
}

/// What the output of a half of a block goes through on its way to the hidden
/// state.
#[derive(Clone, Copy, Default)]
pub(super) struct End {
    /// It is kept between these first.
    pub limit: Option<Limit>,
    pub after: Option<After>,
    /// What the hidden state is multiplied by once the output has joined it,
    /// at the end of a block of Gemma 4.
    pub scale: Option<f32>,
}

/// A block.
pub struct DeviceLayer {
    /// Its number in the model.
    pub index: usize,
    pub spec: LayerSpec,
    /// Which of the batch's rotary tables it reads.
    pub rope_kind: usize,
    pub attn_norm: Option<DeviceNorm>,
    pub mixer: DeviceMixer,
    /// A Mamba block beside attention, which reads the same (Falcon-H1).
    pub beside: Option<DeviceMamba>,
    pub attn_after: Option<After>,
    pub ffn_norm: Option<DeviceNorm>,
    /// `None` for blocks that are their mixer alone (Mamba).
    pub ffn: Option<DeviceFfn>,
    pub ffn_after: Option<After>,
    /// The gains of the two norms, where a few rows take them apart.
    pub attn_apart: Option<Loaded>,
    pub ffn_apart: Option<Loaded>,
    /// Where its state starts among a conversation's, in floats.
    pub state: usize,
    /// What it does with the input it has of its own (Gemma 4).
    pub per_layer: Option<DevicePerLayer>,
    /// What the hidden state is multiplied by at its end (Gemma 4).
    pub output_scale: Option<f32>,
    /// What it has for the residual streams of Gemma 3n.
    pub altup: Option<DeviceAltupLayer>,
    /// What a control vector adds to its output.
    pub direction: Option<Loaded>,
    /// Whether each row sees only the part of the others that the CPU says
    /// for it, as in the windows of an encoder of images.
    pub windowed: bool,
    /// What its rows are kept between.
    pub limits: Option<Box<Limits>>,
    /// What it has besides where it is a block of a Conformer.
    pub conformer: Option<Box<DeviceConformer>>,
}

impl DeviceLayer {
    /// Its attention, in a block that has it. That of latent attention reads
    /// the cache as attention of one wide head does.
    pub fn attention(&self) -> &DeviceAttention {
        match &self.mixer {
            DeviceMixer::Attention(w) => w,
            DeviceMixer::Latent(w) => &w.attention,
            _ => unreachable!("only attention blocks attend"),
        }
    }

    /// Whether it keeps something of every row for the rows that follow:
    /// keys and values, or a state.
    pub fn keeps(&self) -> bool {
        let recurrent = !matches!(self.mixer, DeviceMixer::Attention(_) | DeviceMixer::None);
        self.spec.owns_kv() || recurrent || self.beside.is_some()
    }

    /// The gains of its first norm, where a few rows take it apart. That of
    /// its network in a block without a mixer.
    pub fn first_apart(&self) -> Option<Loaded> {
        match self.mixer {
            DeviceMixer::None => self.ffn_apart,
            _ => self.attn_apart,
        }
    }
}

/// The end of the model.
pub struct DeviceOutput {
    pub norm: DeviceNorm,
    pub matrix: Loaded,
}

/// What makes embeddings: the rows of a matrix, times a factor.
pub struct DeviceEmbedding {
    pub matrix: Loaded,
    pub scale: f32,
}

/// The part of a model that a device runs.
pub struct DeviceModel {
    pub config: Config,
    pub layers: Vec<DeviceLayer>,
    /// `None` when the first layer reads what the CPU writes.
    pub embedding: Option<DeviceEmbedding>,
    /// `None` when other layers follow elsewhere.
    pub output: Option<DeviceOutput>,
    pub weights: Weights,
    /// One past the last block that keeps something for later tokens.
    pub state_end: usize,
    /// What the cache keeps keys and values as.
    pub cache: CacheType,
    /// How the inputs of each layer are made, in a model whose layers have
    /// inputs of their own.
    pub inputs: Option<DeviceInputs>,
    /// The residual streams of Gemma 3n, whose layers all run on one device.
    pub altup: Option<DeviceAltup>,
    /// Whether products with many rows are added up in whole floats rather than
    /// in halves. That is slower, and what an encoder of images needs.
    pub precise: bool,
    /// What the rows of an encoder go through after some of its blocks.
    pub ends: Vec<DeviceEnd>,
    /// The sines that maps of a Conformer make the rows for its distances of.
    pub sines: Option<Sines>,
    /// The convolutions that make the rows of a spectrogram.
    pub front: Option<DeviceFront>,
}

/// Buffers for a batch, in device memory. Rows are padded to whole groups.
#[derive(Clone, Copy, Default)]
pub struct Scratch {
    pub x: Span,
    /// A few rows of the hidden state times the gains of the next norm.
    pub gained: Span,
    pub h: Span,
    /// The normalized hidden state of a few rows out of many.
    pub last: Span,
    pub update: Span,
    /// The input of a network beside attention that has a norm of its own.
    pub beside: Span,
    /// What adapters have between their two products.
    pub between: Span,
    /// What norms scale rows by: before attention, before the feed-forward
    /// network, and of queries and keys.
    pub scales: [Span; 4],
    pub q: Span,
    pub k: Span,
    pub v: Span,
    pub gates: Span,
    /// The queries of many rows, as attention takes them.
    pub query: Span,
    pub attended: Span,
    /// What workgroups that share a context leave for each other, and how many of
    /// them are done, for each head of a few rows. Empty where none share one.
    pub kept: Span,
    pub counts: Span,
    pub gate: Span,
    pub up: Span,
    pub act: Span,
    /// The projections of the convolutions and recurrent blocks, what the
    /// convolutions give, what the scans give, and what their output
    /// projections read.
    pub projections: [Span; 4],
    pub signal: Span,
    pub scanned: Span,
    pub gated: Span,
    /// What the CPU writes for a batch: where rows stand, their tokens, and
    /// the rotary tables, one after another. Then where each row's
    /// conversation keeps its states.
    pub rows: Span,
    /// The rows again for the blocks that are `windowed`.
    pub windows: Span,
    pub tokens: Span,
    pub rope: Span,
    pub parts: Span,
    /// What comes out, and where it is copied for the CPU to read.
    pub output: Span,
    pub seen: Span,
    /// The lists of the most likely tokens of a few rows of logits, as two
    /// spans that the passes of `top.comp` take turns writing.
    pub top: [Span; 2],
    /// The router's scores of a batch's rows, the experts that each row
    /// chose, and their weights.
    pub scores: Span,
    pub chosen: Span,
    pub chosen_weights: Span,
    /// The pairs of a row and an expert sorted by expert: the pair in each
    /// slot, the slot of each pair, and the expert of each tile of slots.
    pub order: Span,
    pub slot_of: Span,
    pub tile_expert: Span,
    /// What the routers of many rows read, as rows of floats.
    pub routed: Span,
    /// The rows of pairs in their slots, and what the experts put out.
    pub sorted: Span,
    pub expert_out: Span,
    /// What a network that every row goes through puts out beside the
    /// experts, and the logits of its gate.
    pub shared_out: Span,
    pub shared_gates: Span,
    /// The inputs that layers have of their own, the rows of one layer after
    /// those of the layer before it, and what the CPU gives for them: each
    /// row's own embeddings for every layer, or the inputs whole, row after
    /// row.
    pub per_layer: Span,
    pub embedded: Span,
    /// What rows of media bring to the output of deepstack blocks, for one such
    /// block after the other. The CPU writes it.
    pub deepstack: Span,
    /// Rows of each layer's part in those: those of a whole batch.
    pub layer_rows: usize,
    /// Gemma 3n's residual streams other than the active one, the
    /// predictions of all of them, LAuReL's output and its low-rank form.
    pub streams: Span,
    pub predicted: Span,
    pub laurel: Span,
    pub low: Span,
    /// What the ends of an encoder make, one after the other.
    pub ends: Span,
    /// The sines of the distances between as many rows as a batch has, as tiles.
    pub sines: Span,
    /// The spectrogram that the CPU wrote, and where the convolutions over it work.
    pub lines: Span,
    pub front: Span,
}

/// Width of a row of `width` floats with its padding.
pub fn padded(width: usize) -> usize {
    width.next_multiple_of(32)
}

/// Width of the queries of a layer whose heads are padded to whole tiles, as
/// the matrix units take them.
pub fn tiled_heads(spec: &LayerSpec) -> usize {
    spec.n_head * spec.head_dim.next_multiple_of(16)
}

/// What a subgroup of matrix units may add up in whole floats at once: matrices
/// of 16 rows, and of 16 vectors. With each comes the time of a round, in which
/// every core of an RTX 4070 runs four workgroups of two subgroups: microseconds
/// for 2,048 columns in Q8_0. Larger parts have more sums than the registers
/// hold, and smaller ones read the weights and the vectors more often.
const PARTS: [(usize, usize, usize); 4] = [(4, 3, 90), (3, 5, 103), (4, 4, 113), (3, 4, 93)];

/// The same in half floats, which need half of the registers.
const HALVES: (usize, usize) = (4, 8);

/// What a product with matrix units asks of a device.
#[derive(Clone, Copy, Debug)]
pub(super) struct Units {
    /// Invocations of a subgroup, workgroups that run at once, and vectors that
    /// one of them takes at most.
    pub subgroup: u32,
    pub at_once: usize,
    pub most_across: usize,
    pub cores: usize,
    /// Whether products are added up in whole floats, for encoders.
    pub precise: bool,
}

impl Units {
    /// The part of a product with `count` vectors that takes the least time in
    /// whole floats. Nothing starts before a round is over, so one that is nearly
    /// empty takes as long as a full one. `beside` products of this size run at the
    /// same time.
    fn part(&self, rows: usize, count: usize, beside: usize) -> (usize, usize) {
        let at_once = (4 * self.cores).max(1);
        let time = |(down, across, round): &(usize, usize, usize)| {
            let groups = rows.div_ceil(16 * down) * count.div_ceil(2 * 16 * across);
            (beside * groups).div_ceil(at_once) * round
        };
        let best = PARTS.into_iter().min_by_key(time);
        best.map_or(HALVES, |(down, across, _)| (down, across))
    }

    /// Multiplies `count` vectors, which are tiles, by a matrix. The results in
    /// `y` are tiles too, whose rows are `stride` wide, and 16 times smaller. The
    /// columns are split into up to `most` ranges where that keeps the device
    /// busier. What reads the results adds those up. `beside` such products run at
    /// the same time.
    pub(super) fn multiply(
        &self,
        program: &mut Program,
        matrix: &DeviceMatrix,
        spans: (Span, Span),
        sizes: (usize, usize),
        how: (usize, usize),
    ) -> Parts {
        self.product(program, matrix, spans, sizes, how, None)
    }

    /// Adds the product with `count` vectors, times `factor`, to the results of another
    /// product in `y`. The vectors are results themselves, so 16 times smaller. This is
    /// for products whose sums are half floats.
    pub(super) fn add(
        &self,
        program: &mut Program,
        matrix: &DeviceMatrix,
        spans: (Span, Span),
        sizes: (usize, usize),
        factor: f32,
    ) {
        debug_assert!(!self.precise && matrix.bias.is_none());
        // The shader makes results 16 times smaller once more.
        let factor = Some(16.0 * factor);
        self.product(program, matrix, spans, sizes, (1, 1), factor);
    }

    /// Either of them: `adds` is what the product is multiplied by before it is added to
    /// what is in `y`.
    fn product(
        &self,
        program: &mut Program,
        matrix: &DeviceMatrix,
        (x, y): (Span, Span),
        (count, stride): (usize, usize),
        (most, beside): (usize, usize),
        adds: Option<f32>,
    ) -> Parts {
        let (width, precise) = (padded(matrix.cols), self.precise);
        let most = if precise { 1 } else { most };
        // Two subgroups share the rows that they unpack, where there are vectors
        // for both.
        let ((part_rows, part_vectors), subgroups) = if precise {
            (self.part(matrix.rows, count, beside), 2)
        } else {
            let across = across(count).min(self.most_across);
            let (down, most) = HALVES;
            let subgroups = across.div_ceil(16 * most);
            ((down, across / subgroups / 16), subgroups)
        };
        let across = subgroups * 16 * part_vectors;
        debug_assert!(
            stride >= padded(matrix.rows),
            "room for whole groups of rows"
        );
        let groups = matrix.cols.div_ceil(32);
        let down = padded(matrix.rows).div_ceil(16 * part_rows);
        let over = count.div_ceil(across);
        let mut ranges = 1;
        while 2 * ranges <= most && down * over * ranges < self.at_once && groups >= 16 * ranges {
            ranges *= 2;
        }
        let region = tiles(count, stride) / 2;
        let constants = [
            self.subgroup * subgroups as u32,
            matrix.format as u32,
            16 * part_rows as u32,
            across as u32,
            match adds {
                Some(_) => 3,
                None if precise => 2,
                None => 0,
            },
            part_rows as u32,
            part_vectors as u32,
        ];
        let bias = matrix.bias.filter(|_| precise);
        let x = x.floats(0, tiles(count, width));
        let y = y.floats(0, 2 * region * ranges);
        program.dispatch(Dispatch {
            kernel: Kernel::MatMul,
            constants,
            push: Push::new()
                .span(&matrix.span)
                .span(&x)
                .span(&y)
                .u32(matrix.rows)
                .u32(groups)
                .u32(matrix.stride())
                .u32(count)
                .u32(width)
                .u32(stride)
                .u32(groups.div_ceil(ranges))
                .u32(region)
                .span(&bias.unwrap_or(x))
                .u32(usize::from(bias.is_some()))
                .f32(adds.unwrap_or(0.0)),
            groups: Groups([down as u32, over as u32, ranges as u32]),
            reads: vec![x],
            writes: vec![y],
        });
        if let Some(bias) = matrix.bias.filter(|_| !precise) {
            program.dispatch(Dispatch {
                kernel: Kernel::Bias,
                constants: [0; CONSTANTS],
                push: Push::new()
                    .span(&y)
                    .span(&bias)
                    .u32(matrix.rows.div_ceil(4))
                    .u32(stride / 4)
                    .span(&y)
                    .u32(1),
                groups: Groups([(matrix.rows as u32).div_ceil(4 * 128), count as u32, 1]),
                reads: vec![],
                writes: vec![y.floats(0, 2 * region)],
            });
        }
        Parts { ranges, region }
    }
}

/// How many vectors a workgroup with matrix units takes, of `count` ones.
pub(super) fn across(count: usize) -> usize {
    match count {
        ..=64 => 64,
        65..=128 => 128,
        _ => 256,
    }
}

/// Floats that tiles of `count` rows take, with room for the rows of whole
/// workgroups.
pub(super) fn tiles(count: usize, width: usize) -> usize {
    count.next_multiple_of(across(count)) * width / 2
}

/// The most vectors that a tile of one expert's rows takes on any device.
pub const MOST_EXPERT_TILE: usize = 64;

/// Vectors in a tile of the rows of one expert, for `pairs` pairs of a row
/// and one of `count` experts, on a device whose tiles take `most` at most.
/// Each expert's rows are padded to whole tiles, so small tiles waste less
/// when experts have few rows, and large ones unpack each weight for more of
/// them.
pub fn expert_tile(pairs: usize, count: usize, most: usize) -> usize {
    pairs
        .div_ceil(count.max(1))
        .next_power_of_two()
        .clamp(16, most)
}

/// Slots that the pairs take when they are sorted by expert, with each
/// expert's padded to whole tiles: at most one partial tile per expert.
pub fn expert_slots(pairs: usize, count: usize, tile: usize) -> usize {
    (pairs.div_ceil(tile) + count.min(pairs)) * tile
}

/// What a program gives.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Wanted {
    /// Nothing but what later tokens need.
    State,
    /// Logits of some rows, up to [`FEW`].
    Logits(Range<usize>),
    /// The [`TOP`] most likely tokens of some rows and their logits, up to
    /// [`FEW`] rows, for a slow bus.
    Top(Range<usize>),
    /// The final hidden state of every row, normalized.
    Hidden,
    /// The hidden state of every row for layers elsewhere, or for later.
    Through,
    Kept,
}

impl Wanted {
    /// The rows that are wanted, of `count` ones.
    pub fn rows(&self, count: usize) -> Range<usize> {
        match self {
            Wanted::State => 0..0,
            Wanted::Logits(rows) | Wanted::Top(rows) => rows.clone(),
            Wanted::Hidden | Wanted::Through | Wanted::Kept => 0..count,
        }
    }
}

/// What a program is for.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    pub rows: usize,
    /// No two rows are of the same conversation.
    pub single: bool,
    /// All rows are of the same conversation.
    pub whole: bool,
    /// Whether the layers run. Otherwise what an earlier program left goes
    /// through the output.
    pub layers: bool,
    /// Which of the layers here run, by their place among them: all in a
    /// language model, and some of the blocks at a time in an encoder.
    pub part: Range<usize>,
    /// Whether their rows are those that an earlier program left.
    pub goes_on: bool,
    /// Whether the CPU gives the first layer's input where the device makes
    /// embeddings otherwise: rows of floats take the place of some.
    pub given: bool,
    /// Whether rows of media bring something to deepstack blocks.
    pub deepstack: bool,
    /// The first rows that the ends of an encoder read. None have run with zero.
    pub joined: usize,
    /// The lines of the spectrogram that the first rows are made of. The CPU gives the rows
    /// with zero.
    pub lines: usize,
    /// The bits of the scales that the model's adapters have.
    pub scales: Vec<u32>,
    pub wanted: Wanted,
}

/// Bytes of the arguments of an attention dispatch that few models need.
const RARE: usize = 64;

/// How many workgroups share out a long context for each head of a row. Models have
/// fewer heads than cards have cores, and a workgroup waits for the memory most of
/// the time. On an RTX 4070 with its 46 cores, about three workgroups for each core
/// were best for models of 8, 16 and 32 heads. Powers of two divide full contexts
/// evenly.
///
/// The number must not depend on how many rows a batch has: a token would get other
/// digits in company. Layers without attention have no heads.
pub fn context_parts(cores: usize, heads: usize) -> usize {
    let wanted = (3 * cores / heads.max(1)).clamp(1, 16);
    1 << wanted.ilog2()
}

/// Floats that each of those workgroups leaves for the last one: its largest score,
/// the sum of its weights, and the sums of its values.
pub fn kept_floats(head_dim: usize) -> usize {
    2 + head_dim.next_multiple_of(16)
}

/// Records programs.
pub struct Recorder<'a> {
    pub model: &'a DeviceModel,
    pub scratch: &'a Scratch,
    /// Invocations of a subgroup, whether the device has matrix units, and
    /// how many workgroups it runs at once.
    pub subgroup: u32,
    pub matrices: bool,
    pub at_once: usize,
    pub most_across: usize,
    pub most_expert_tile: usize,
    /// Rows that a workgroup of the kernel for few vectors computes, for up
    /// to four vectors and for one, and the most subgroups it may have.
    pub rows_at_once: u32,
    pub rows_alone: u32,
    pub matvec_subgroups: u32,
    /// Whether the kernels of recurrent blocks save the steps of a few rows,
    /// and whether the last projection of experts adds up what they put
    /// out, as the backend's `fuses_recurrent` and `mixes_experts` say.
    pub fuses_recurrent: bool,
    pub mixes_experts: bool,
    /// Whether one dispatch of MatVec takes several chunks of a few vectors,
    /// as the backend's `batches_vectors` says.
    pub batches_vectors: bool,
    /// Whether Gate and Mix add the biases of experts, as the backend's
    /// `adds_expert_biases` says.
    pub adds_expert_biases: bool,
    /// Whether attention of many rows keeps their queries in shared memory,
    /// as the backend's `shares_queries` says.
    pub shares_queries: bool,
    /// Bytes of shared memory that a workgroup may have, and the device's
    /// cores.
    pub shared_memory: usize,
    pub cores: usize,
    pub fused_activation: usize,
    /// Whether the CPU reads results where the shaders write them.
    pub unified: bool,
    /// Pieces that the logits of one row are computed and copied in.
    pub pieces: usize,
    /// Where each rotary table starts in the scratch buffer, in floats.
    pub rope_starts: &'a [usize],
    /// Memory for arguments, and what is in it so far.
    pub arguments: Span,
    pub argument_bytes: Vec<u8>,
    pub program: Program,
    /// What the hidden state still has to be added.
    pub pending: Option<Pending>,
    /// What adapters add to products.
    pub adding: Adding<'a>,
    /// Whether no two rows of the batch are of one conversation, and
    /// whether all are, as the shape of the program says.
    pub single: bool,
    pub whole: bool,
}

/// A block's output that has not joined the hidden state. The next norm adds
/// it on the way.
pub struct Pending {
    pub(super) rows: Range<usize>,
    pub(super) after: Option<After>,
    pub(super) parts: Parts,
    /// What the hidden state is multiplied by once the output joins it, at
    /// the end of a block of Gemma 4.
    pub(super) scale: Option<f32>,
}

/// The results of a matrix whose columns were split into ranges.
#[derive(Clone, Copy)]
pub(super) struct Parts {
    pub(super) ranges: usize,
    /// Groups of four elements from one range's results to the next one's.
    pub(super) region: usize,
}

/// Where a norm of the hidden state goes.
enum Normed {
    /// There is none.
    Nowhere,
    Tiles(Span),
    /// The hidden state is normalized itself.
    InPlace,
}

/// What a matrix is multiplied by.
#[derive(Clone, Copy)]
pub(super) enum Input {
    Plain(Span),
    /// The activation of gates and up projections, both scaled by what is in
    /// the last span, if there is one.
    Gated {
        gate: Span,
        up: Option<Span>,
        scales: Option<Span>,
        activation: Activation,
    },
}

/// The biases of experts' gate and up projections, which the activation of
/// tiles of sorted pairs adds, with the expert of each tile and the pairs in
/// a tile.
#[derive(Clone, Copy)]
struct ExpertBiases {
    gate: Span,
    up: Span,
    tile_expert: Span,
    tile: usize,
}

/// Where the last projection of experts adds what they put out: rows of the
/// hidden state, the weights of the pairs, and the gains of the next norm
/// where a few rows take it apart.
#[derive(Clone, Copy)]
struct Mixed {
    x: Span,
    weights: Span,
    next: Option<Loaded>,
}

impl Input {
    /// The part of the rows that `rows` are, of rows that are `d` wide.
    fn rows(self, rows: Range<usize>, d: usize) -> Input {
        let cut = |span: Span| span.floats(rows.start * d, rows.len() * d);
        match self {
            Input::Plain(span) => Input::Plain(cut(span)),
            Input::Gated { .. } => unreachable!("only hidden states are cut"),
        }
    }
}

/// Where a product goes.
#[derive(Clone, Copy)]
pub(super) enum Output {
    Write(Span),
    /// Added to what is there, times a factor. The result is stored again
    /// times the gains of the next norm, where that norm is taken apart.
    Add(Span, f32, Option<Span>),
    /// Multiplied by a factor and softly capped.
    Logits(Span, f32, f32),
}

/// The number of a gating in the shaders that choose experts.
fn gating_code(gating: Gating) -> u32 {
    match gating {
        Gating::Softmax => 0,
        Gating::Sigmoid => 1,
        Gating::SoftmaxChosen => 2,
        Gating::SqrtSoftplus => 3,
    }
}

/// The number of an activation in the shaders, and its parameters.
pub(super) fn activation_code(activation: Activation) -> (u32, [f32; 4]) {
    match activation {
        Activation::Silu => (0, [0.0; 4]),
        Activation::Gelu => (1, [0.0; 4]),
        Activation::GeluExact => (2, [0.0; 4]),
        Activation::SwigluOai => (3, [0.0; 4]),
        Activation::Situ { beta, linear } => (4, [beta, linear, 0.0, 0.0]),
        // Only models that stay on the CPU have the cap.
        Activation::ReluSquared | Activation::ReluSquaredCapped(_) => (5, [0.0; 4]),
        Activation::SiluClamped { gate, up } => (7, [gate, up, 0.0, 0.0]),
        Activation::Relu => (8, [0.0; 4]),
        Activation::GeluQuick => (9, [0.0; 4]),
        Activation::Xielu {
            alpha_n,
            alpha_p,
            beta,
            eps,
        } => (6, [alpha_n, alpha_p, beta, eps]),
    }
}

/// How attention is computed.
#[derive(Clone, Copy)]
pub(super) enum Route {
    /// A few rows, whose own keys and values come straight from their
    /// projections. No two of them may be of the same conversation.
    Fused { single: bool },
    /// A few rows. The keys and values may be those of many, as tiles.
    Few { tiled: bool },
    /// Many rows, whether of one conversation or not. Everything is tiles.
    Many { whole: bool },
}

/// Flags of the attention shaders, as `heads.glsl` numbers them.
mod flag {
    pub const PAIRS: u32 = 1;
    pub const FUSED: u32 = 2;
    pub const HEAD_NORM: u32 = 4;
    pub const ROW_NORM: u32 = 8;
    pub const NORM_AFTER: u32 = 16;
    pub const VALUE_NORM: u32 = 32;
    pub const SCALED: u32 = 64;
    pub const CLAMP: u32 = 128;
    pub const SOFTCAP: u32 = 256;
    pub const SINKS: u32 = 512;
    pub const HEAD_GATES: u32 = 1024;
    pub const GATES: u32 = 2048;
    pub const BOTH_WAYS: u32 = 4096;
    pub const CHUNKED: u32 = 8192;
    pub const TEMPERATURE: u32 = 16384;
    pub const HALVES: u32 = 32768;
    pub const TILED: u32 = 65536;
    pub const OWN_GAINS: u32 = 131072;
    pub const VALUES_ARE_KEYS: u32 = 262144;
    pub const ALIBI: u32 = 524288;
    pub const SMALL: u32 = 1048576;
    pub const PACKS: u32 = 2097152;
}

/// The rows of a head that a workgroup of `turn.comp` does: as many as fit into 1024 floats.
fn turned_rows(head_dim: usize) -> usize {
    (1024 / head_dim).clamp(1, 16)
}

/// The rows of a head that a workgroup of `attend_many.comp` does, and the tiles of a key that it
/// unpacks at a time where the cache keeps 8-bit integers (`unpacks`). Both are as many as
/// `shared_memory` bytes have room for, the rows first. `None` if they have room for none.
fn rows_of_attention(head_dim: usize, unpacks: bool, shared_memory: usize) -> Option<(u32, u32)> {
    let tiles = head_dim.div_ceil(16);
    // What the shader keeps there: the scores, the factors and the query of each row, a slab of 64
    // positions, and a number.
    let bytes = |rows: usize, slab: usize| {
        let slab = if unpacks {
            64 * 8 * (4 * slab + 2) - 16
        } else {
            16
        };
        rows * (2 * (64 + 8) + 4 * (16 + 4) + 8 * (4 * tiles + 2)) + slab + 16
    };
    // The sums of wide heads take many registers.
    let most = if tiles > 8 { 32 } else { 64 };
    // A slab of eight tiles pays off where it is all of a key.
    let widest = if unpacks && matches!(tiles, 5..=8) {
        8
    } else {
        4
    };
    [64, 32, 16]
        .into_iter()
        .filter(|&rows| rows <= most)
        .flat_map(|rows| [(rows, 8), (rows, 4)])
        .filter(|&(_, slab)| slab <= widest)
        .find(|&(rows, slab)| bytes(rows, slab) <= shared_memory)
        .map(|(rows, slab)| (rows as u32, slab as u32))
}

impl Recorder<'_> {
    /// Records a whole pass.
    pub fn pass(&mut self, shape: &Shape) {
        (self.single, self.whole) = (shape.single, shape.whole);
        let model = self.model;
        if let Some(front) = model.front.as_ref().filter(|_| shape.lines > 0) {
            self.front(front, shape.lines);
        }
        if shape.layers {
            self.layers(shape);
        }
        let model = self.model;
        let rows = shape.wanted.rows(shape.rows);
        if rows.is_empty() {
            return;
        }
        let d = padded(model.config.n_embd);
        let count = rows.len();
        match (&shape.wanted, &model.output) {
            (Wanted::State | Wanted::Kept, _) => {}
            (Wanted::Through, _) => {
                let x = self.scratch.x.floats(0, count * d);
                if !self.unified {
                    self.program.copy_out(x, self.scratch.seen);
                }
            }
            (Wanted::Hidden, Some(output)) => {
                let out = self.scratch.output.floats(0, count * d);
                self.norm(&output.norm, rows, out, d);
                self.program.copy_out(out, self.scratch.seen);
            }
            (Wanted::Logits(_), Some(output)) => {
                let h = match self.matrices {
                    true => self.scratch.last,
                    false => self.scratch.h,
                };
                self.norm(&output.norm, rows, h, d);
                self.logits(output, h, count);
            }
            (Wanted::Top(_), Some(output)) => {
                let h = match self.matrices {
                    true => self.scratch.last,
                    false => self.scratch.h,
                };
                self.norm(&output.norm, rows, h, d);
                self.top(output, h, count);
            }
            (Wanted::Hidden | Wanted::Logits(_) | Wanted::Top(_), None) => {
                unreachable!("the output is elsewhere")
            }
        }
    }

    /// The embeddings, when the device makes them, and the layers.
    fn layers(&mut self, shape: &Shape) {
        if let Some(embedding) = self.model.embedding.as_ref().filter(|_| !shape.given) {
            self.embed(embedding, shape.rows);
        }
        if let Some(inputs) = &self.model.inputs {
            self.layer_inputs_of(inputs, shape.rows);
        }
        if let Some(altup) = &self.model.altup {
            self.streams_start(altup, shape.rows);
        }
        let many = shape.rows > FEW && self.matrices;
        let config = &self.model.config;
        // Deepstack blocks so far.
        let mut deepstack = 0;
        for block in shape.part.clone() {
            let layer = &self.model.layers[block];
            let (inputs, active) = self.rows_of(layer, shape);
            let steered = active.clone();
            if !matches!(layer.mixer, DeviceMixer::Attention(_)) {
                self.hybrid(layer, inputs, active, shape);
            } else {
                // The wanted rows are all of them, or a few.
                match many && inputs.len() > FEW && (active.is_empty() || active.len() > FEW) {
                    true if active.is_empty() => self.layer_of_many(layer, inputs, active, shape),
                    true => self.layer_of_many(layer, 0..shape.rows, 0..shape.rows, shape),
                    false => self.layer(layer, inputs, active, shape),
                }
            }
            if let Some(direction) = layer.direction {
                self.steer(direction, steered.clone());
            }
            if shape.deepstack && config.deepstack_at(layer.index) > 0 {
                self.deepstack(layer, deepstack, steered, shape.rows <= FEW);
                deepstack += 1;
            }
            if shape.joined > 0 {
                self.ends(block, shape.joined);
            }
        }
        self.add_pending();
        if let Some(altup) = &self.model.altup {
            self.streams_end(altup, shape.wanted.rows(shape.rows));
        }
    }

    /// Adds what rows of media bring to the output of a deepstack block, which is
    /// the `number`th on this device, in rows `rows` of the hidden state. Those of
    /// tokens bring zeros.
    fn deepstack(&mut self, layer: &DeviceLayer, number: usize, rows: Range<usize>, few: bool) {
        if rows.is_empty() {
            return;
        }
        self.add_pending();
        let d = padded(self.model.config.n_embd);
        let first = number * self.scratch.layer_rows + rows.start;
        let brought = self.scratch.deepstack.floats(first * d, rows.len() * d);
        let x = self.scratch.x.floats(rows.start * d, rows.len() * d);
        // The next norm was applied to a few rows before this joined them.
        let next = self.next_gains(layer, few);
        self.add_update(brought, 1.0, (None, None), next, x, rows);
    }

    /// Adds what a control vector has for a block to its output, in rows
    /// `rows` of the hidden state: the same vector to each row, as an update
    /// one row long that the norm's kernel adds.
    fn steer(&mut self, direction: Loaded, rows: Range<usize>) {
        if rows.is_empty() {
            return;
        }
        self.add_pending();
        let (model, config) = (self.model, &self.model.config);
        let d = padded(config.n_embd);
        let x = self.scratch.x.floats(rows.start * d, rows.len() * d);
        let update = model.weights.span(direction);
        let mut constants = [0; CONSTANTS];
        constants[1] = 1;
        self.program.dispatch(Dispatch {
            kernel: Kernel::Norm,
            constants,
            push: Push::new()
                .span(&x)
                .span(&update)
                .span(&update)
                .span(&x)
                .span(&update)
                .span(&update)
                .u32(config.n_embd)
                .u32(d / 4)
                .u32(0)
                .u32(d / 4)
                .u32(0)
                .f32(1.0)
                .f32(config.norm_eps)
                .f32(config.norm_eps)
                .f32(1.0),
            groups: Groups([rows.len() as u32, 1, 1]),
            reads: vec![update],
            writes: vec![x],
        });
    }

    /// The hidden state of `count` rows, from their tokens.
    fn embed(&mut self, embedding: &DeviceEmbedding, count: usize) {
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let matrix = model.weights.matrix(embedding.matrix);
        let x = scratch.x.floats(0, count * d);
        let mut writes = vec![x];
        let gain = model.first_gain().filter(|_| count <= FEW);
        if gain.is_some() {
            writes.push(scratch.gained.floats(0, count * d));
        }
        let mut constants = [0; CONSTANTS];
        constants[1] = matrix.format as u32;
        constants[2] = gain.is_some().into();
        self.program.dispatch(Dispatch {
            kernel: Kernel::Embed,
            constants,
            push: Push::new()
                .span(&matrix.span)
                .span(&scratch.tokens)
                .span(&x)
                .span(&scratch.gained)
                .span(&gain.map_or(x, |gain| model.weights.span(gain)))
                .u32(model.config.n_embd)
                .u32(matrix.cols.div_ceil(32))
                .u32(matrix.stride())
                .u32(d)
                .f32(embedding.scale),
            groups: Groups([model.config.n_embd.div_ceil(128) as u32, count as u32, 1]),
            reads: vec![],
            writes,
        });
    }

    /// Logits of the rows that `h` has.
    ///
    /// Shaders write to the system's memory a few bytes at a time, which the
    /// bus does not carry well. So they write to the device's, and that is
    /// copied. On a slow bus, a piece is copied while the next one is
    /// computed.
    fn logits(&mut self, output: &DeviceOutput, h: Span, count: usize) {
        let (model, config) = (self.model, &self.model.config);
        let matrix = model.weights.matrix(output.matrix);
        let (factor, cap) = (1.0 / config.logit_scale, config.logit_softcap);
        let goes = |out: Span| match factor == 1.0 && cap == 0.0 {
            true => Output::Write(out),
            false => Output::Logits(out, factor, cap),
        };
        let out = self.scratch.output.floats(0, count * config.n_vocab);
        let pieces = if count > 1 { 1 } else { self.pieces };
        if pieces == 1 {
            self.multiply(matrix, Input::Plain(h), goes(out), count, config.n_vocab);
            self.program.copy_out(out, self.scratch.seen);
            return;
        }
        let share = matrix.rows.div_ceil(pieces).next_multiple_of(32);
        for first in (0..matrix.rows).step_by(share) {
            let piece = matrix.part(first..(first + share).min(matrix.rows));
            let place = out.floats(first, piece.rows);
            self.multiply(&piece, Input::Plain(h), goes(place), 1, piece.rows);
            let seen = self.scratch.seen.floats(first, piece.rows);
            self.program.copy_out(place, seen);
        }
    }

    /// The [`TOP`] most likely tokens of the rows that `h` has, and their
    /// logits, for the CPU to read.
    ///
    /// On a slow bus, the logits of a whole vocabulary take longer to cross
    /// it than a small model takes for the rest of a token: 0.7 ms for
    /// Qwen3's 151,936 on a PCIe 3.0 x1 link. Sampling that only looks at
    /// the most likely tokens needs no more than these 1 KB of them. Passes
    /// of `top.comp` sort parts of each row and keep their best, until one
    /// list is left.
    fn top(&mut self, output: &DeviceOutput, h: Span, count: usize) {
        let (model, config) = (self.model, &self.model.config);
        let matrix = model.weights.matrix(output.matrix);
        let (factor, cap) = (1.0 / config.logit_scale, config.logit_softcap);
        let n_vocab = config.n_vocab;
        let logits = self.scratch.output.floats(0, count * n_vocab);
        let goes = match factor == 1.0 && cap == 0.0 {
            true => Output::Write(logits),
            false => Output::Logits(logits, factor, cap),
        };
        self.multiply(matrix, Input::Plain(h), goes, count, n_vocab);
        let masked = &config.masked_tokens;
        let (mut from, mut values, mut pass) = (logits, n_vocab, 0);
        loop {
            let parts = values.div_ceil(TOP_PART);
            let kept = parts * TOP;
            let to = self.scratch.top[pass % 2].floats(0, 2 * count * kept);
            let mut constants = [0; CONSTANTS];
            constants[1] = u32::from(pass > 0);
            self.program.dispatch(Dispatch {
                kernel: Kernel::Top,
                constants,
                push: Push::new()
                    .span(&from)
                    .span(&from)
                    .span(&to)
                    .u32(values)
                    .u32(values)
                    .u32(kept)
                    .u32(masked.start.min(n_vocab))
                    .u32(masked.end.min(n_vocab)),
                groups: Groups([parts as u32, count as u32, 1]),
                reads: vec![from],
                writes: vec![to],
            });
            (from, values, pass) = (to, kept, pass + 1);
            if parts == 1 {
                break;
            }
        }
        let seen = self.scratch.seen.floats(0, 2 * count * TOP);
        self.program.copy_out(from, seen);
    }

    /// The rows that a block reads, and those of them that it computes to its
    /// end.
    ///
    /// Before the last block that keeps state, every row matters. From it on,
    /// only the rows that are wanted do, though that block still keeps state
    /// for every row.
    fn rows_of(&self, layer: &DeviceLayer, shape: &Shape) -> (Range<usize>, Range<usize>) {
        let active = match layer.index + 1 < self.model.state_end {
            true => 0..shape.rows,
            false => shape.wanted.rows(shape.rows),
        };
        match layer.keeps() {
            true => (0..shape.rows, active),
            false => (active.clone(), active),
        }
    }

    /// A layer whose rows are computed a few at a time. On a device with
    /// matrix units, those make the keys and values all the same when there
    /// are many.
    fn layer(
        &mut self,
        layer: &DeviceLayer,
        inputs: Range<usize>,
        active: Range<usize>,
        shape: &Shape,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let d = padded(config.n_embd);
        if inputs.is_empty() {
            return;
        }
        if let Some(w) = &layer.altup {
            self.add_pending();
            self.predict(w, inputs.clone());
        }
        let few = shape.rows <= FEW;
        let all = layer.spec.owns_kv() && active.len() == shape.rows;
        let route = match self.matrices && inputs.len() > FEW {
            true => Route::Few { tiled: true },
            false if few && all => Route::Fused {
                single: shape.single,
            },
            false => Route::Few { tiled: false },
        };
        match route {
            Route::Few { tiled: true } => {
                let h = scratch.h.floats(0, tiles(inputs.len(), d));
                self.normalize_many(layer.attn_norm.as_ref(), inputs.clone(), h);
            }
            _ => self.add_pending(),
        }
        let count = active.len();
        // A network beside attention reads the hidden state as it was.
        let beside = match (&layer.ffn_norm, config.parallel && count > 0) {
            (Some(norm), true) => {
                let out = scratch.beside.floats(0, count * d);
                self.norm(norm, active.clone(), out, d);
                Some(Input::Plain(out))
            }
            _ => None,
        };
        let read = self.attention(layer, &inputs, &active, few, route);
        if let (Some(w), Input::Plain(h)) = (&layer.altup, read) {
            if !active.is_empty() {
                self.laurel_few(w, h, active.clone());
            }
        }
        let Some(ffn) = layer.ffn.as_ref().filter(|_| !active.is_empty()) else {
            return;
        };

        // The feed-forward network.
        let (input, scales) = match (&layer.ffn_norm, beside) {
            (_, Some(beside)) => (beside, None),
            (Some(norm), None) => {
                let apart = few && layer.ffn_apart.is_some();
                let (input, scales) = self.normalized(norm, active.clone(), apart, 1);
                if let (Input::Plain(h), Some(limits)) = (input, &layer.limits) {
                    self.limit(limits.network, h, (count, d, Stored::Floats));
                }
                (input, scales)
            }
            // It reads what attention read, or the hidden state as it is.
            (None, None) if config.parallel => (read, None),
            (None, None) => {
                let x = scratch.x.floats(active.start * d, count * d);
                (Input::Plain(x), None)
            }
        };
        self.network(layer, ffn, input, scales, few, active.clone());
        match (&layer.altup, &layer.per_layer) {
            (Some(w), Some(per_layer)) => self.correct_few(layer, w, per_layer, active),
            (None, Some(w)) => self.per_layer_few(layer, w, active, few),
            _ => {}
        }
    }

    /// The input of a projection behind a norm. Where the norm is taken apart,
    /// what it scales by is the second result.
    pub(super) fn normalized(
        &mut self,
        norm: &DeviceNorm,
        rows: Range<usize>,
        apart: bool,
        which: usize,
    ) -> (Input, Option<Span>) {
        let config = &self.model.config;
        let d = padded(config.n_embd);
        if !apart {
            // A few rows out of many have a place of their own.
            let h = match rows.len() <= FEW && self.matrices {
                true => self.scratch.last.floats(0, rows.len() * d),
                false => self.scratch.h.floats(rows.start * d, rows.len() * d),
            };
            self.norm(norm, rows, h, d);
            return (Input::Plain(h), None);
        }
        let x = self.scratch.x.floats(rows.start * d, rows.len() * d);
        let scales = self.scratch.scales[which].floats(rows.start, rows.len());
        self.reduce(x, scales, config.n_embd, d, rows.len(), false);
        let gained = self.scratch.gained.floats(rows.start * d, rows.len() * d);
        (Input::Plain(gained), Some(scales))
    }

    /// An attention block. Returns what the active rows' projections read.
    fn attention(
        &mut self,
        layer: &DeviceLayer,
        inputs: &Range<usize>,
        active: &Range<usize>,
        few: bool,
        route: Route,
    ) -> Input {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let d = padded(config.n_embd);
        let w = layer.attention();
        let spec = &layer.spec;
        let (q_dim, kv_dim) = (padded(spec.q_dim()), padded(spec.kv_dim()));
        let tiled = matches!(route, Route::Few { tiled: true });
        // The rows whose projections are computed a few at a time.
        let own = match tiled {
            true => active,
            false => inputs,
        };
        let apart = few && layer.attn_apart.is_some();
        let limits = layer.limits.as_deref();
        let (input, scales) = match &layer.attn_norm {
            Some(norm) => {
                let (input, scales) = self.normalized(norm, own.clone(), apart, 0);
                if let (Input::Plain(h), Some(limits)) = (input, limits) {
                    self.limit(limits.heads, h, (own.len(), d, Stored::Floats));
                }
                (input, scales)
            }
            None => {
                let x = scratch.x.floats(own.start * d, own.len() * d);
                (Input::Plain(x), None)
            }
        };
        self.keep_normalized(layer.attn_norm.as_ref(), active.clone());
        let q = scratch.q.floats(0, active.len() * q_dim);
        let (k, v) = self.keys_and_values(inputs.len(), kv_dim, tiled);
        let mut values = v;
        self.hold();
        if let Some((wk, wv)) = &w.kv {
            let count = inputs.len();
            let project = |recorder: &mut Self, map: Loaded, out: Span| {
                let matrix = model.weights.matrix(map);
                match tiled {
                    true => {
                        let h = scratch.h.floats(0, tiles(count, d));
                        recorder.many(matrix, h, out, count, kv_dim);
                    }
                    false => recorder.multiply(matrix, input, Output::Write(out), count, kv_dim),
                }
            };
            project(self, *wk, k);
            match wv {
                Some(wv) => project(self, *wv, v),
                // The keys, before their norm and rotation, serve as values.
                None => values = k,
            }
        }
        let count = active.len();
        let rows = input.rows(active.start - own.start..active.end - own.start, d);
        // The queries, and the gates of attention's output.
        let queries = |recorder: &mut Self| {
            if count == 0 {
                return;
            }
            let matrix = model.weights.matrix(w.q);
            recorder.multiply(matrix, rows, Output::Write(q), count, q_dim);
            if let Some(gate) = w.gate {
                let matrix = model.weights.matrix(gate);
                let width = padded(matrix.rows);
                let out = scratch.gates.floats(0, count * width);
                recorder.multiply(matrix, rows, Output::Write(out), count, width);
            }
        };
        let attended = scratch.attended.floats(0, count * q_dim);
        let next = self.after_mixer(layer).filter(|_| few);
        // The shaders find a row's scale by its place in the batch, which is
        // not its place among `own` in a layer that reads another's cache.
        let batch_scales = scales.map(|_| scratch.scales[0]);
        // Attention, and its output projection, which adds to the active rows
        // and applies the gains of the next norm if it is given them.
        let attention = |recorder: &mut Self, next: Option<Loaded>| {
            recorder.attend(
                layer,
                &batch_scales,
                (q, k, values),
                attended,
                (inputs, active),
                route,
            );
            if count > 0 {
                if let Some(limits) = limits {
                    recorder.limit(limits.attended, attended, (count, q_dim, Stored::Floats));
                }
                let x = scratch.x.floats(active.start * d, count * d);
                let matrix = model.weights.matrix(w.out);
                let output = Input::Plain(attended);
                let end = End {
                    limit: limits.map(|limits| limits.out),
                    after: layer.attn_after,
                    scale: None,
                };
                recorder.add_block(matrix, output, end, next, x, active.clone());
            }
        };
        let Some(mamba) = &layer.beside else {
            queries(self);
            self.release();
            if let Some(limits) = limits {
                self.limit(limits.q, q, (count, q_dim, Stored::Floats));
                self.limit(limits.k, k, (inputs.len(), kv_dim, Stored::Floats));
                self.limit(limits.v, values, (inputs.len(), kv_dim, Stored::Floats));
            }
            attention(self, next);
            return rows;
        };
        // A Mamba block beside attention reads what its projections read, and
        // applies the same scales. Attention is recorded between its
        // convolution and its scan, so that it runs beside them, and adds to
        // the rows first. The block's output follows with the next gains.
        // That made Falcon-H1 0.5B generate 12 percent faster on an RTX 5060
        // Ti. Metal, which is not measured yet, records the block first.
        let source = match (tiled, input, scales) {
            (true, ..) => Source::Tiles(scratch.h.floats(0, tiles(inputs.len(), d))),
            (false, Input::Plain(rows), Some(scales)) => Source::Apart(rows, scales),
            (false, Input::Plain(rows), None) => Source::Plain(rows),
            (false, Input::Gated { .. }, _) => unreachable!("a norm makes the input"),
        };
        let mut out = MixerOut {
            rows: active.clone(),
            tiles: false,
            next,
        };
        if !self.fuses_recurrent {
            self.release();
            out.next = None;
            self.mamba(layer, mamba, source, inputs, out, None);
            queries(self);
            attention(self, next);
            return rows;
        }
        queries(self);
        self.release();
        let mut between = |recorder: &mut Self| attention(recorder, None);
        self.mamba(layer, mamba, source, inputs, out, Some(&mut between));
        rows
    }

    /// Where the keys and values of `count` rows go. Tiles take half as much.
    fn keys_and_values(&self, count: usize, kv_dim: usize, tiled: bool) -> (Span, Span) {
        let floats = match tiled {
            true => tiles(count, kv_dim),
            false => count * kv_dim,
        };
        (
            self.scratch.k.floats(0, floats),
            self.scratch.v.floats(0, floats),
        )
    }

    /// The steps from projections to what attention puts out: norms over all
    /// heads, the cache, and attention.
    pub(super) fn attend(
        &mut self,
        layer: &DeviceLayer,
        scales: &Option<Span>,
        (q, k, v): (Span, Span, Span),
        attended: Span,
        (inputs, active): (&Range<usize>, &Range<usize>),
        route: Route,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let spec = &layer.spec;
        let w = layer.attention();
        let (q_dim, kv_dim) = (padded(spec.q_dim()), padded(spec.kv_dim()));
        self.clear_rest(attended, model.weights.matrix(w.out).cols);
        let fused = matches!(route, Route::Fused { .. });
        let tiled = matches!(route, Route::Many { .. } | Route::Few { tiled: true });
        let many = matches!(route, Route::Many { .. });

        // Norms over all heads.
        let [_, _, q_scales, k_scales] = scratch.scales;
        if let Some((_, NormKind::Row)) = w.q_norm.filter(|_| !active.is_empty()) {
            self.reduce(q, q_scales, spec.q_dim(), q_dim, active.len(), many);
        }
        if let (Some((_, NormKind::Row)), Some(_)) = (w.k_norm, &w.kv) {
            self.reduce(k, k_scales, spec.kv_dim(), kv_dim, inputs.len(), tiled);
        }

        let mut flags = 0;
        let mut set = |on: bool, flag: u32| flags |= if on { flag } else { 0 };
        set(config.rope == Rope::Pairs, flag::PAIRS);
        set(scales.is_some(), flag::SCALED);
        set(config.clamp_qkv > 0.0, flag::CLAMP);
        set(config.value_norm, flag::VALUE_NORM);
        set(config.norm_after_rotation, flag::NORM_AFTER);
        // The cache of latent attention keeps keys only, which are the values.
        let latent = matches!(layer.mixer, DeviceMixer::Latent(_));
        set(latent, flag::VALUES_ARE_KEYS);
        let small = matches!(model.cache, CacheType::Q8 | CacheType::Q4);
        set(small, flag::SMALL);
        set(model.cache == CacheType::Q4, flag::PACKS);
        let norm_flag = |norm: &Option<(Loaded, NormKind)>| match norm {
            Some((_, NormKind::Head)) => flag::HEAD_NORM,
            Some((_, NormKind::OwnGains)) => flag::HEAD_NORM | flag::OWN_GAINS,
            Some((_, NormKind::Row)) => flag::ROW_NORM,
            None => 0,
        };
        let source = spec.kv_source.unwrap_or(layer.index);
        // The cache of a layer stands for itself in what steps depend on.
        let cache = |layer: usize| Span {
            address: (1 << 62) + 16 * layer as u64,
            bytes: 16,
            ..Span::default()
        };
        let constants = |flags: u32| {
            let mut constants = [0; CONSTANTS];
            constants[1] = spec.head_dim as u32;
            constants[2] = spec.rope_dims as u32;
            constants[3] = flags;
            constants
        };
        let mut reads = vec![q, k, v];
        reads.extend(*scales);
        reads.extend([q_scales, k_scales]);
        if w.kv.is_some() && !fused {
            let push = self.attention_push(layer, scales, (q, k, v), q, inputs);
            let kind = if tiled { flag::TILED } else { 0 };
            self.program.dispatch(Dispatch {
                kernel: Kernel::Cache,
                constants: constants(flags | kind | norm_flag(&w.k_norm)),
                push,
                groups: Groups([spec.n_head_kv as u32, inputs.len() as u32, 1]),
                reads: reads.clone(),
                writes: vec![cache(layer.index)],
            });
        }
        if active.is_empty() {
            return;
        }
        let mut set = |on: bool, flag: u32| flags |= if on { flag } else { 0 };
        set(fused, flag::FUSED);
        set(many, flag::TILED | flag::HALVES);
        set(config.attention_softcap > 0.0, flag::SOFTCAP);
        set(config.alibi > 0.0, flag::ALIBI);
        set(w.sinks.is_some(), flag::SINKS);
        set(!config.causal, flag::BOTH_WAYS);
        set(config.chunked, flag::CHUNKED);
        let grows = |temperature: &Temperature| !temperature.unrotated || spec.rope_dims == 0;
        let temperature = config.temperature.filter(grows);
        set(temperature.is_some(), flag::TEMPERATURE);
        if let Some(gate) = w.gate {
            let per_head = model.weights.matrix(gate).rows == spec.n_head;
            set(per_head, flag::HEAD_GATES);
            set(!per_head, flag::GATES);
            reads.push(scratch.gates);
        }
        let flags = flags | norm_flag(&w.q_norm);
        reads.push(cache(source));
        // The matrix units take heads as whole tiles, and give pairs of numbers.
        let whole = matches!(route, Route::Many { whole: true })
            && spec.head_dim % 2 == 0
            && matches!(self.subgroup, 32 | 64);
        let room = match (self.shares_queries, spec.head_dim) {
            (true, head_dim) => rows_of_attention(head_dim, small, self.shared_memory),
            (false, ..=64) => Some((64, 4)),
            (false, 65..=128) => Some((32, 4)),
            (false, _) => Some((16, 4)),
        };
        if let Some((rows, slab)) = room.filter(|_| whole) {
            let mut constants = constants(flags);
            (constants[4], constants[6]) = (rows, slab);
            return self.attend_many(layer, constants, (q, k, v), attended, active, reads);
        }
        // Many rows keep all cores busy.
        let parts = match scratch.kept.bytes > 0 && active.len() <= FEW {
            true => context_parts(self.cores, spec.n_head),
            false => 1,
        };
        let push = self.attention_push(layer, scales, (q, k, v), attended, active);
        let mut step = Dispatch {
            kernel: Kernel::Attend,
            constants: constants(flags),
            push: push.u32(parts),
            groups: Groups([spec.n_head as u32, active.len() as u32, parts as u32]),
            reads,
            writes: vec![attended],
        };
        if parts > 1 {
            step.writes.extend([scratch.kept, scratch.counts]);
        }
        if let Route::Fused { single } = route {
            step.writes.push(cache(layer.index));
            if !single {
                // The keys of all rows come first.
                let none = active.start..active.start;
                let push = self.attention_push(layer, scales, (q, k, v), attended, &none);
                self.program.dispatch(Dispatch {
                    push: push.u32(1),
                    groups: Groups([spec.n_head as u32, active.len() as u32, 1]),
                    reads: vec![q, k, v, q_scales, k_scales],
                    writes: vec![cache(layer.index)],
                    ..step.clone()
                });
            }
        }
        self.program.dispatch(step);
    }

    /// Attention of many rows of one conversation, with matrix units. The
    /// constants say how many of them a workgroup does.
    fn attend_many(
        &mut self,
        layer: &DeviceLayer,
        mut constants: [u32; CONSTANTS],
        (q, k, v): (Span, Span, Span),
        attended: Span,
        active: &Range<usize>,
        mut reads: Vec<Span>,
    ) {
        let spec = &layer.spec;
        let queries = active.len().next_multiple_of(64) * tiled_heads(spec) / 2;
        let query = self.scratch.query.floats(0, queries);
        let push = self.attention_push(layer, &None, (q, k, v), query, active);
        self.program.dispatch(Dispatch {
            kernel: Kernel::Query,
            constants,
            push,
            groups: Groups([spec.n_head as u32, active.len() as u32, 1]),
            reads: vec![q, self.scratch.scales[2]],
            writes: vec![query],
        });
        constants[5] = 128 / self.subgroup;
        reads[0] = query;
        let push = self.attention_push(layer, &None, (query, k, v), attended, active);
        self.program.dispatch(Dispatch {
            kernel: Kernel::AttendMany,
            constants,
            push,
            groups: Groups([
                spec.n_head as u32,
                (active.len() as u32).div_ceil(constants[4]),
                1,
            ]),
            reads,
            writes: vec![attended],
        });
        if constants[3] & flag::PACKS == 0 {
            return;
        }
        // The values are rotated there, and so are the sums of them.
        let rows = turned_rows(spec.head_dim);
        constants[4] = rows as u32;
        let push = self.attention_push(layer, &None, (query, k, v), attended, active);
        self.program.dispatch(Dispatch {
            kernel: Kernel::Turn,
            constants,
            push,
            groups: Groups([spec.n_head as u32, active.len().div_ceil(rows) as u32, 1]),
            reads: vec![attended, self.scratch.gates],
            writes: vec![attended],
        });
    }

    /// A feed-forward network on some rows. It adds to those rows of the
    /// hidden state, or writes what it puts out to `to`, as rows of floats.
    #[allow(clippy::too_many_arguments)]
    fn dense(
        &mut self,
        layer: &DeviceLayer,
        w: &DeviceDense,
        input: Input,
        scales: Option<Span>,
        few: bool,
        rows: Range<usize>,
        to: Option<Span>,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let d = padded(config.n_embd);
        let n_ff = padded(model.weights.matrix(w.up).rows);
        let count = rows.len();
        let x = scratch.x.floats(rows.start * d, count * d);
        let activation = layer.spec.activation.unwrap_or(config.activation);
        let (gate, up) = (
            scratch.gate.floats(0, count * n_ff),
            scratch.up.floats(0, count * n_ff),
        );
        for rows in [Some(gate), w.gate.map(|_| up)].into_iter().flatten() {
            self.clear_rest(rows, model.weights.matrix(w.up).rows);
        }
        self.hold();
        let up = match w.gate {
            Some(wg) => {
                let matrix = model.weights.matrix(wg);
                self.multiply(matrix, input, Output::Write(gate), count, n_ff);
                let matrix = model.weights.matrix(w.up);
                self.multiply(matrix, input, Output::Write(up), count, n_ff);
                Some(up)
            }
            None => {
                let matrix = model.weights.matrix(w.up);
                self.multiply(matrix, input, Output::Write(gate), count, n_ff);
                None
            }
        };
        self.release();
        let limits = layer.limits.as_deref();
        if let Some(limits) = limits {
            self.limit_network(limits, (gate, up), (count, n_ff, Stored::Floats));
        }
        if layer.spec.sparsity != 0.0 {
            let width = model.weights.matrix(w.up).rows;
            self.sparsify(gate, (count, width, n_ff), layer.spec.sparsity, false);
        }
        let down = model.weights.matrix(w.down);
        // Applied on the way, the activation is computed for every few rows
        // of the matrix. That is cheaper than a step of its own up to a size.
        let small = count <= FEW && down.rows * down.cols <= self.fused_activation;
        let input = match small && limits.is_none() {
            true => Input::Gated {
                gate,
                up,
                scales,
                activation,
            },
            false => {
                let act = scratch.act.floats(0, count * n_ff);
                self.gate(gate, up, scales, act, activation, (count, n_ff, false));
                if let Some(limits) = limits {
                    self.limit(limits.act, act, (count, n_ff, Stored::Floats));
                }
                Input::Plain(act)
            }
        };
        if let Some(to) = to {
            return self.multiply(down, input, Output::Write(to), count, d);
        }
        let (next, scale) = self.network_end(layer, few);
        let end = End {
            limit: limits.map(|limits| limits.down),
            after: layer.ffn_after,
            scale,
        };
        self.add_block(down, input, end, next, x, rows);
    }

    /// What the add of a block's network leads to: the gains of the next
    /// norm, where a few rows take it apart, and what the hidden state is
    /// then multiplied by. Neither where the block's own input follows.
    fn network_end(&self, layer: &DeviceLayer, few: bool) -> (Option<Loaded>, Option<f32>) {
        match layer.per_layer {
            Some(_) => (None, None),
            None => (self.next_gains(layer, few), layer.output_scale),
        }
    }

    /// A block's network on a few rows, or on rows that are not tiles. It adds
    /// to those rows of the hidden state.
    pub(super) fn network(
        &mut self,
        layer: &DeviceLayer,
        ffn: &DeviceFfn,
        input: Input,
        scales: Option<Span>,
        few: bool,
        rows: Range<usize>,
    ) {
        self.keep_normalized(layer.ffn_norm.as_ref(), rows.clone());
        match ffn {
            DeviceFfn::Dense(dense) => self.dense(layer, dense, input, scales, few, rows, None),
            DeviceFfn::Experts(experts) => {
                self.experts_few(layer, experts, (input, scales), rows, few)
            }
        }
    }

    /// The gains of the norm that comes after the block, where a few rows
    /// take it apart. None after the last block.
    fn next_gains(&self, layer: &DeviceLayer, few: bool) -> Option<Loaded> {
        self.after_layer(layer).filter(|_| few)
    }

    /// The gains of the norm after a block's mixer, where a few rows take
    /// it apart: of its network, or of the next block.
    pub(super) fn after_mixer(&self, layer: &DeviceLayer) -> Option<Loaded> {
        match &layer.ffn {
            Some(_) => layer.ffn_apart,
            None => self.after_layer(layer),
        }
    }

    /// The same after the whole block: the first norm of the next one.
    pub(super) fn after_layer(&self, layer: &DeviceLayer) -> Option<Loaded> {
        let layers = &self.model.layers;
        let following = layers.iter().find(|next| next.index == layer.index + 1);
        following.and_then(DeviceLayer::first_apart)
    }

    /// Multiplies the last matrix of a half of a block by its input, and adds
    /// the result to the rows of the hidden state at `x`, by way of what the
    /// model has at its `end`. That takes a step of the norm's kernel, even
    /// without a norm.
    pub(super) fn add_block(
        &mut self,
        matrix: &DeviceMatrix,
        input: Input,
        end: End,
        next: Option<Loaded>,
        x: Span,
        rows: Range<usize>,
    ) {
        let (model, config) = (self.model, &self.model.config);
        let d = padded(config.n_embd);
        let count = rows.len();
        let factor = config.residual_scale;
        let End {
            limit,
            after,
            scale,
        } = end;
        if after.is_none() && scale.is_none() && limit.is_none() {
            let next = next.map(|gain| model.weights.span(gain));
            return self.multiply(matrix, input, Output::Add(x, factor, next), count, d);
        }
        let update = self.scratch.update.floats(0, count * d);
        self.multiply(matrix, input, Output::Write(update), count, d);
        if let Some(limit) = limit {
            self.limit(limit, update, (count, d, Stored::Floats));
        }
        self.add_update(update, factor, (after, scale), next, x, rows);
    }

    /// Keeps the numbers of `count` rows of `width` between two limits.
    pub(super) fn limit(
        &mut self,
        (low, high): Limit,
        rows: Span,
        (count, width, stored): (usize, usize, Stored),
    ) {
        if (low, high) == (f32::MIN, f32::MAX) {
            return;
        }
        let mut constants = [0; CONSTANTS];
        constants[2] = if stored == Stored::Floats { 2 } else { 1 };
        let scale = if stored == Stored::Products {
            16.0
        } else {
            1.0
        };
        self.program.dispatch(Dispatch {
            kernel: Kernel::Bias,
            constants,
            push: Push::new()
                .span(&rows)
                .span(&rows)
                .u32(width / 4)
                .u32(width / 4)
                .span(&rows)
                .u32(1)
                .f32(low / scale)
                .f32(high / scale),
            groups: Groups([(width as u32).div_ceil(4 * 128), count as u32, 1]),
            reads: vec![],
            writes: vec![rows],
        });
    }

    /// The same for what the first maps of a network make. Without a gate, the
    /// up map's rows are where those of the gate would be.
    fn limit_network(
        &mut self,
        limits: &Limits,
        (gate, up): (Span, Option<Span>),
        shape: (usize, usize, Stored),
    ) {
        match up {
            Some(up) => {
                self.limit(limits.gate, gate, shape);
                self.limit(limits.up, up, shape);
            }
            None => self.limit(limits.up, gate, shape),
        }
    }

    /// Adds `update` times `factor` to `x`, which `rows` of the hidden state are
    /// at, behind a norm if there is one, and multiplies them by `scale` then.
    /// `next` are the gains of the norm that comes after, where a few rows take
    /// it apart.
    fn add_update(
        &mut self,
        update: Span,
        factor: f32,
        (after, scale): (Option<After>, Option<f32>),
        next: Option<Loaded>,
        x: Span,
        rows: Range<usize>,
    ) {
        let (model, config) = (self.model, &self.model.config);
        let d = padded(config.n_embd);
        let count = rows.len();
        let next = next.map(|gain| model.weights.span(gain));
        let gain = after.map(|after| model.weights.span(after.gains()));
        let mut constants = [0; CONSTANTS];
        constants[1] = 1
            | after.map_or(0, After::part)
            | if next.is_some() { 4 | 32 | 64 } else { 0 }
            | if scale.is_some() { 512 } else { 0 };
        let gained = match next {
            Some(_) => self.scratch.gained.floats(rows.start * d, count * d),
            None => x,
        };
        let gain = gain.unwrap_or(update);
        self.program.dispatch(Dispatch {
            kernel: Kernel::Norm,
            constants,
            push: Push::new()
                .span(&x)
                .span(&update)
                .span(&gain)
                .span(&gained)
                .span(&next.unwrap_or(gain))
                .span(&gain)
                .u32(config.n_embd)
                .u32(d / 4)
                .u32(d / 4)
                .u32(d / 4)
                .u32(0)
                .f32(factor)
                .f32(config.norm_eps)
                .f32(config.post_eps())
                .f32(scale.unwrap_or(1.0)),
            groups: Groups([count as u32, 1, 1]),
            reads: vec![update],
            writes: vec![x, gained],
        });
    }

    /// Normalizes rows of the hidden state into `out`.
    pub(super) fn norm(&mut self, norm: &DeviceNorm, rows: Range<usize>, out: Span, stride: usize) {
        let (model, config) = (self.model, &self.model.config);
        let d = padded(config.n_embd);
        let x = self.scratch.x.floats(rows.start * d, rows.len() * d);
        let out = out.floats(0, rows.len() * stride);
        self.clear_rest(out, config.n_embd);
        let weights = &model.weights;
        let (gain, bias) = (
            norm.gain.map(|gain| weights.span(gain)),
            norm.bias.map(|bias| weights.span(bias)),
        );
        let mut constants = [0; CONSTANTS];
        constants[1] = 4
            | if config.layer_norm { 8 } else { 0 }
            | if bias.is_some() { 16 } else { 0 }
            | if gain.is_some() { 32 } else { 0 };
        self.program.dispatch(Dispatch {
            kernel: Kernel::Norm,
            constants,
            push: Push::new()
                .span(&x)
                .span(&x)
                .span(&x)
                .span(&out)
                .span(&gain.unwrap_or(x))
                .span(&bias.unwrap_or(x))
                .u32(config.n_embd)
                .u32(d / 4)
                .u32(d / 4)
                .u32(stride / 4)
                .u32(0)
                .f32(1.0)
                .f32(config.norm_eps)
                .f32(config.norm_eps),
            groups: Groups([rows.len() as u32, 1, 1]),
            reads: vec![x],
            writes: vec![out],
        });
    }

    /// Makes rows of the hidden state what the output of a block's half joins
    /// in MiniMax-01: the half's normalized input, times a factor, in place.
    /// It comes after every step that reads the rows as they were, and before
    /// the half adds to them. Nothing where the model has no such factor.
    pub(super) fn keep_normalized(&mut self, norm: Option<&DeviceNorm>, rows: Range<usize>) {
        let (model, config) = (self.model, &self.model.config);
        let Some(factor) = config.norm_residual.filter(|_| !rows.is_empty()) else {
            return;
        };
        let d = padded(config.n_embd);
        let x = self.scratch.x.floats(rows.start * d, rows.len() * d);
        let weights = &model.weights;
        let gain = norm
            .and_then(|norm| norm.gain)
            .map(|gain| weights.span(gain));
        let bias = norm
            .and_then(|norm| norm.bias)
            .map(|bias| weights.span(bias));
        let mut constants = [0; CONSTANTS];
        constants[1] = 4
            | 256
            | match norm {
                None => 64,
                Some(_) if config.layer_norm => 8,
                Some(_) => 0,
            }
            | if bias.is_some() { 16 } else { 0 }
            | if gain.is_some() { 32 } else { 0 };
        self.program.dispatch(Dispatch {
            kernel: Kernel::Norm,
            constants,
            push: Push::new()
                .span(&x)
                .span(&x)
                .span(&x)
                .span(&x)
                .span(&gain.unwrap_or(x))
                .span(&bias.unwrap_or(x))
                .u32(config.n_embd)
                .u32(d / 4)
                .u32(d / 4)
                .u32(d / 4)
                .u32(0)
                .f32(factor)
                .f32(config.norm_eps)
                .f32(config.norm_eps),
            groups: Groups([rows.len() as u32, 1, 1]),
            reads: vec![x],
            writes: vec![x],
        });
    }

    /// Makes `count` rows of gates sparse, in place: only what stands more
    /// than `spread` standard deviations above a row's mean passes, less
    /// that bar (Gemma 3n). The rows are `width` wide and `stride` apart, or
    /// tiles that wide.
    fn sparsify(
        &mut self,
        gates: Span,
        (count, width, stride): (usize, usize, usize),
        spread: f32,
        tiled: bool,
    ) {
        let mut constants = [0; CONSTANTS];
        constants[1] = tiled.into();
        self.program.dispatch(Dispatch {
            kernel: Kernel::Sparse,
            constants,
            push: Push::new()
                .span(&gates)
                .u32(width)
                .u32(stride / 4)
                .f32(spread),
            groups: Groups([count as u32, 1, 1]),
            reads: vec![gates],
            writes: vec![gates],
        });
    }

    /// What an RMS norm scales `count` rows of `x` by. They may be tiles.
    fn reduce(
        &mut self,
        x: Span,
        scales: Span,
        width: usize,
        stride: usize,
        count: usize,
        tiled: bool,
    ) {
        let mut constants = [0; CONSTANTS];
        constants[1] = tiled.into();
        self.program.dispatch(Dispatch {
            kernel: Kernel::Reduce,
            constants,
            push: Push::new()
                .span(&x)
                .span(&scales)
                .u32(width)
                .u32(stride / 4)
                .f32(self.model.config.norm_eps),
            groups: Groups([count as u32, 1, 1]),
            reads: vec![x],
            writes: vec![scales.floats(0, count)],
        });
    }

    /// The activation as a step of its own, on `count` rows of `width`.
    /// Everything may be tiles.
    pub(super) fn gate(
        &mut self,
        gate: Span,
        up: Option<Span>,
        scales: Option<Span>,
        out: Span,
        activation: Activation,
        (count, width, tiled): (usize, usize, bool),
    ) {
        let (shape, code) = ((count, width, tiled, 1), activation_code(activation));
        self.gate_shared(gate, up, scales, out, code, shape, None);
    }

    /// The same, where `per_scale` rows in a row share a scale: the pairs of
    /// a row and its experts. For tiles of sorted pairs, `biases` are those
    /// of the experts' gate and up projections, which are added first.
    #[allow(clippy::too_many_arguments)]
    fn gate_shared(
        &mut self,
        gate: Span,
        up: Option<Span>,
        scales: Option<Span>,
        out: Span,
        (kind, parameters): (u32, [f32; 4]),
        (count, width, tiled, per_scale): (usize, usize, bool, usize),
        biases: Option<ExpertBiases>,
    ) {
        let mut constants = [0; CONSTANTS];
        constants[1] = kind;
        constants[2] = up.is_some().into();
        constants[3] = scales.is_some().into();
        constants[4] = tiled.into();
        constants[6] = biases.is_some().into();
        let mut push = Push::new()
            .span(&gate)
            .span(&up.unwrap_or(gate))
            .span(&out)
            .span(&scales.unwrap_or(gate));
        for parameter in parameters {
            push = push.f32(parameter);
        }
        let mut reads = vec![gate];
        reads.extend(up);
        reads.extend(scales);
        reads.extend(biases.map(|biases| biases.tile_expert));
        let biases = biases.unwrap_or(ExpertBiases {
            gate,
            up: gate,
            tile_expert: gate,
            tile: 1,
        });
        self.program.dispatch(Dispatch {
            kernel: Kernel::Gate,
            constants,
            push: push
                .u32(width / 4)
                .u32(per_scale)
                .span(&biases.gate)
                .span(&biases.up)
                .span(&biases.tile_expert)
                .u32(biases.tile),
            groups: Groups([(width / 4).div_ceil(128) as u32, count as u32, 1]),
            reads,
            writes: vec![out],
        });
    }

    /// The activation of `count` rows of products as tiles. Without one they only
    /// become tiles that another product can read.
    pub(super) fn activate_tiles(
        &mut self,
        x: Span,
        out: Span,
        activation: Option<Activation>,
        (count, width): (usize, usize),
    ) {
        /// The shader leaves numbers as they are if it does not know the kind.
        const NONE: u32 = u32::MAX;
        let code = activation.map_or((NONE, [0.0; 4]), activation_code);
        self.gate_shared(x, None, None, out, code, (count, width, true, 1), None);
    }

    /// Multiplies a matrix by the rows of `input`, without what adapters add to it.
    /// Rows of the result are `stride` floats apart.
    pub(super) fn product(
        &mut self,
        matrix: &DeviceMatrix,
        input: Input,
        output: Output,
        count: usize,
        stride: usize,
    ) {
        let width = padded(matrix.cols);
        // Whole chunks of a few vectors are one step where the device can.
        let chunks = match self.batches_vectors {
            true => count / FEW,
            false => 0,
        };
        if chunks > 1 {
            let rows = 0..chunks * FEW;
            self.few(matrix, input, output, rows, (width, stride, chunks));
        }
        let done = if chunks > 1 { chunks * FEW } else { 0 };
        for first in (done..count).step_by(FEW) {
            let vectors = (count - first).min(FEW);
            let rows = first..first + vectors;
            self.few(matrix, input, output, rows, (width, stride, 1));
        }
    }

    /// The product with many rows, which are tiles. So is the result, whose
    /// rows are `stride` wide.
    pub(super) fn many(
        &mut self,
        matrix: &DeviceMatrix,
        x: Span,
        y: Span,
        count: usize,
        stride: usize,
    ) {
        self.many_beside(1, matrix, (x, y), (count, stride), 1);
    }

    /// The same, where the columns may be split into ranges if that keeps the
    /// device busier. What reads the results adds them up.
    pub(super) fn many_parts(
        &mut self,
        matrix: &DeviceMatrix,
        x: Span,
        y: Span,
        count: usize,
        stride: usize,
        most: usize,
    ) -> Parts {
        self.many_beside(1, matrix, (x, y), (count, stride), most)
    }

    /// What products with matrix units ask of this device.
    pub(super) fn units(&self) -> Units {
        Units {
            subgroup: self.subgroup,
            at_once: self.at_once,
            most_across: self.most_across,
            cores: self.cores,
            precise: self.model.precise,
        }
    }

    /// A layer for a batch of many rows, with matrix units.
    fn layer_of_many(
        &mut self,
        layer: &DeviceLayer,
        inputs: Range<usize>,
        active: Range<usize>,
        shape: &Shape,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let spec = &layer.spec;
        let w = layer.attention();
        let d = padded(config.n_embd);
        let (q_dim, kv_dim) = (padded(spec.q_dim()), padded(spec.kv_dim()));
        let (count, kept) = (active.len(), inputs.len());
        if let Some(w) = &layer.altup {
            self.add_pending();
            self.predict(w, inputs.clone());
        }
        if let Some(w) = &layer.conformer {
            self.first_half(w, &active);
        }
        // The projections.
        let limits = layer.limits.as_deref();
        let h = scratch.h.floats(0, tiles(kept, d));
        self.normalize_many(layer.attn_norm.as_ref(), inputs.clone(), h);
        if let Some(limits) = limits {
            self.limit(limits.heads, h, (kept, d, Stored::Tiles));
        }
        let q = scratch.q.floats(0, tiles(count, q_dim));
        let (k, v) = self.keys_and_values(kept, kv_dim, true);
        let mut values = v;
        self.hold();
        if let Some((wk, wv)) = &w.kv {
            let sizes = (kept, kv_dim);
            self.many_beside(3, model.weights.matrix(*wk), (h, k), sizes, 1);
            match wv {
                Some(wv) => {
                    self.many_beside(3, model.weights.matrix(*wv), (h, v), sizes, 1);
                }
                None => values = k,
            }
        }
        if count > 0 {
            let sizes = (count, q_dim);
            self.many_beside(3, model.weights.matrix(w.q), (h, q), sizes, 1);
            if let Some(gate) = w.gate {
                let matrix = model.weights.matrix(gate);
                let width = padded(matrix.rows);
                let out = scratch.gates.floats(0, tiles(count, width));
                self.many(matrix, h, out, count, width);
            }
        }
        self.release();
        if let Some(limits) = limits {
            self.limit(limits.q, q, (count, q_dim, Stored::Products));
            self.limit(limits.k, k, (kept, kv_dim, Stored::Products));
            self.limit(limits.v, values, (kept, kv_dim, Stored::Products));
        }
        // LAuReL reads what attention does.
        let laurel = match &layer.altup {
            Some(w) if count > 0 => Some(self.laurel_many(w, h, count)),
            _ => None,
        };
        // A network beside attention reads the hidden state as it was.
        let beside = scratch.beside.floats(
            0,
            match config.parallel {
                true => tiles(count, d),
                false => 0,
            },
        );
        if config.parallel && layer.ffn_norm.is_some() && count > 0 {
            self.normalize_many(layer.ffn_norm.as_ref(), active.clone(), beside);
        }
        self.keep_normalized(layer.attn_norm.as_ref(), active.clone());
        // A Mamba block beside attention reads what its projections read. Its
        // output joins the hidden state before that of attention is made.
        if let Some(mamba) = &layer.beside {
            let out = MixerOut {
                rows: active.clone(),
                tiles: count > FEW,
                next: None,
            };
            self.mamba(layer, mamba, Source::Tiles(h), &inputs, out, None);
            self.add_pending();
        }
        let attended = scratch.attended.floats(0, tiles(count, q_dim));
        let route = Route::Many { whole: shape.whole };
        let conformer = layer.conformer.as_deref();
        match conformer.and_then(|w| w.distances.as_ref()) {
            Some(w) => self.attend_by_distance(layer, w, (q, k, values), attended, count),
            None => self.attend(
                layer,
                &None,
                (q, k, values),
                attended,
                (&inputs, &active),
                route,
            ),
        }
        if count == 0 {
            return;
        }
        let matrix = model.weights.matrix(w.out);
        let ends = limits.map(|limits| (limits.attended, limits.out));
        let parts = self.last_of_many(matrix, attended, count, ends);
        self.pending = Some(Pending {
            rows: active.clone(),
            after: layer.attn_after,
            parts,
            scale: None,
        });
        if let (Some(w), Some(laurel)) = (&layer.altup, laurel) {
            self.add_pending();
            self.join_laurel(w, (laurel, true), (h, true), active.clone());
        }
        if let Some(w) = conformer {
            self.convolve_gated(w, &active);
        }
        let Some(ffn) = &layer.ffn else {
            return;
        };

        // The feed-forward network.
        let input = match (&layer.ffn_norm, config.parallel) {
            (None, true) => h,
            (Some(_), true) => beside,
            (norm, false) => {
                let out = scratch.h.floats(0, tiles(count, d));
                self.normalize_many(norm.as_ref(), active.clone(), out);
                out
            }
        };
        self.add_pending();
        if let Some(limits) = limits {
            self.limit(limits.network, input, (count, d, Stored::Tiles));
        }
        self.network_of_many(layer, ffn, input, active.clone());
        match (&layer.altup, &layer.per_layer) {
            (Some(w), Some(per_layer)) => self.correct_many(layer, w, per_layer, active.clone()),
            (None, Some(w)) => self.per_layer_many(layer, w, active.clone()),
            _ => {}
        }
        if let Some(w) = conformer {
            self.last_norm(w, active);
        }
    }

    /// A block's network on many rows, whose normalized input is `input` as
    /// tiles. What it puts out is pending, or added to the hidden state.
    pub(super) fn network_of_many(
        &mut self,
        layer: &DeviceLayer,
        ffn: &DeviceFfn,
        input: Span,
        rows: Range<usize>,
    ) {
        let config = &self.model.config;
        let activation = layer.spec.activation.unwrap_or(config.activation);
        match ffn {
            DeviceFfn::Dense(w) => {
                self.keep_normalized(layer.ffn_norm.as_ref(), rows.clone());
                let how = (activation, layer.spec.sparsity, layer.limits.as_deref());
                let parts = self.dense_many(w, how, input, rows.len(), None);
                let (_, scale) = self.network_end(layer, false);
                self.pending = Some(Pending {
                    rows,
                    after: layer.ffn_after,
                    parts,
                    scale,
                });
            }
            DeviceFfn::Experts(w) => self.experts_many(layer, w, input, rows),
        }
    }

    /// What a block does with the input it has of its own, after its
    /// network, on a few rows or on rows that are not tiles. It adds to
    /// those rows of the hidden state.
    fn per_layer_few(
        &mut self,
        layer: &DeviceLayer,
        w: &DevicePerLayer,
        rows: Range<usize>,
        few: bool,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let count = rows.len();
        let x = scratch.x.floats(rows.start * d, count * d);
        let gate = model.weights.matrix(w.gate);
        let width = padded(gate.rows);
        let gates = scratch.gate.floats(0, count * width);
        self.multiply(gate, Input::Plain(x), Output::Write(gates), count, width);
        let inputs = self.layer_inputs(layer.index, rows.clone());
        let proj = model.weights.matrix(w.proj);
        // The activation on the way, as in a network.
        let input = match count <= FEW && proj.rows * proj.cols <= self.fused_activation {
            true => Input::Gated {
                gate: gates,
                up: Some(inputs),
                scales: None,
                activation: Activation::Gelu,
            },
            false => {
                let act = scratch.act.floats(0, count * width);
                let shape = (count, width, false);
                self.gate(gates, Some(inputs), None, act, Activation::Gelu, shape);
                Input::Plain(act)
            }
        };
        let next = self.next_gains(layer, few);
        let end = End {
            limit: None,
            after: Some(After::Norm(w.post_norm)),
            scale: layer.output_scale,
        };
        self.add_block(proj, input, end, next, x, rows);
    }

    /// The same on many rows of tiles. The network's output joins the hidden
    /// state first, and what this puts out is pending.
    fn per_layer_many(&mut self, layer: &DeviceLayer, w: &DevicePerLayer, rows: Range<usize>) {
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let count = rows.len();
        let h = scratch.h.floats(0, tiles(count, d));
        self.normalize_many(None, rows.clone(), h);
        let gate = model.weights.matrix(w.gate);
        let width = padded(gate.rows);
        let gates = scratch.gate.floats(0, tiles(count, width));
        self.many(gate, h, gates, count, width);
        let act = scratch.act.floats(0, tiles(count, width));
        let inputs = self.layer_inputs(layer.index, rows.clone());
        self.gate_inputs(gates, inputs, act, (count, width));
        let proj = model.weights.matrix(w.proj);
        let parts = self.many_parts(proj, act, scratch.update, count, d, RANGES);
        self.pending = Some(Pending {
            rows,
            after: Some(After::Norm(w.post_norm)),
            parts,
            scale: layer.output_scale,
        });
    }

    /// The GELU of `count` rows of gates as tiles, `width` wide, times the
    /// inputs of a layer, which are rows of floats, into `act` as tiles.
    pub(super) fn gate_inputs(
        &mut self,
        gates: Span,
        inputs: Span,
        act: Span,
        (count, width): (usize, usize),
    ) {
        let (kind, parameters) = activation_code(Activation::Gelu);
        let mut constants = [0; CONSTANTS];
        constants[1] = kind;
        constants[2] = 1;
        constants[4] = 1;
        constants[5] = 1;
        let mut push = Push::new()
            .span(&gates)
            .span(&inputs)
            .span(&act)
            .span(&gates);
        for parameter in parameters {
            push = push.f32(parameter);
        }
        self.program.dispatch(Dispatch {
            kernel: Kernel::Gate,
            constants,
            push: push.u32(width / 4).u32(1),
            groups: Groups([(width / 4).div_ceil(128) as u32, count as u32, 1]),
            reads: vec![gates, inputs],
            writes: vec![act],
        });
    }

    /// Where the inputs of layer `index` for `rows` of the batch are, as
    /// rows of floats.
    pub(super) fn layer_inputs(&self, index: usize, rows: Range<usize>) -> Span {
        let inputs = self
            .model
            .inputs
            .as_ref()
            .expect("a model with inputs per layer");
        let width = padded(inputs.width);
        let first = index * self.scratch.layer_rows + rows.start;
        self.scratch
            .per_layer
            .floats(first * width, rows.len() * width)
    }

    /// The inputs that layers have of their own, of `count` rows: made of
    /// the embeddings in the hidden state and of what the CPU looked up, or
    /// copied from what the CPU made whole.
    fn layer_inputs_of(&mut self, inputs: &DeviceInputs, count: usize) {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let d = padded(config.n_embd);
        let all = padded(config.n_layer * inputs.width);
        let layers = &model.layers;
        let first = layers.first().map_or(0, |layer| layer.index);
        // What the CPU looked up. Gemma Embedding 2 has the projection alone.
        let given = inputs.embedded || inputs.projection.is_none();
        let embedded = scratch
            .embedded
            .floats(0, if given { count * all } else { 0 });
        let mut parts = 0;
        let mut reads = Vec::new();
        let (mut projected, mut gain) = (embedded, embedded);
        if let Some((proj, norm)) = inputs.projection {
            // The projection of the embeddings, before a layer adds to them.
            let matrix = model.weights.matrix(proj);
            let tiled = self.matrices && count > FEW;
            projected = match tiled {
                true => {
                    let h = scratch.h.floats(0, tiles(count, d));
                    self.normalize_many(None, 0..count, h);
                    let out = scratch.up.floats(0, tiles(count, all));
                    self.many(matrix, h, out, count, all);
                    out
                }
                false => {
                    let x = scratch.x.floats(0, count * d);
                    let out = scratch.up.floats(0, count * all);
                    self.multiply(matrix, Input::Plain(x), Output::Write(out), count, all);
                    out
                }
            };
            gain = model.weights.span(norm);
            reads.push(projected);
            parts |= 1 | if tiled { 2 } else { 0 };
        }
        if given {
            reads.push(embedded);
            parts |= 4;
        }
        // The CPU divides the projection by the square root of the width of
        // the embeddings before its norm, which comes to a larger epsilon.
        let (eps, scale, factor) = match inputs.projection {
            Some(_) => {
                let width = config.n_embd as f32;
                let joined = inputs.embedded;
                let factor = if joined {
                    std::f32::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                let scale = (inputs.width as f32).sqrt();
                (config.norm_eps * width, scale, factor)
            }
            None => (config.norm_eps, 1.0, 1.0),
        };
        let width = padded(inputs.width);
        let out = scratch.per_layer;
        let mut constants = [0; CONSTANTS];
        constants[1] = parts;
        self.program.dispatch(Dispatch {
            kernel: Kernel::Inputs,
            constants,
            push: Push::new()
                .span(&projected)
                .span(&embedded)
                .span(&gain)
                .span(&out)
                .u32(inputs.width)
                .u32(all / 4)
                .u32(scratch.layer_rows * width / 4)
                .u32(first)
                .f32(eps)
                .f32(scale)
                .f32(factor),
            groups: Groups([count as u32, layers.len() as u32, 1]),
            reads,
            writes: vec![out],
        });
    }

    /// A feed-forward network on `count` rows of tiles. What it puts out
    /// goes to the hidden state's update, in ranges for what adds it, or as
    /// tiles to `to`. Its gates are sparse when `sparsity` is not zero.
    pub(super) fn dense_many(
        &mut self,
        w: &DeviceDense,
        (activation, sparsity, limits): (Activation, f32, Option<&Limits>),
        input: Span,
        count: usize,
        to: Option<Span>,
    ) -> Parts {
        let (model, scratch) = (self.model, *self.scratch);
        let d = padded(model.config.n_embd);
        let n_ff = padded(model.weights.matrix(w.up).rows);
        let gate = scratch.gate.floats(0, tiles(count, n_ff));
        let up = scratch.up.floats(0, tiles(count, n_ff));
        self.hold();
        let up = match w.gate {
            Some(wg) => {
                let (wg, wu) = (model.weights.matrix(wg), model.weights.matrix(w.up));
                self.many_beside(2, wg, (input, gate), (count, n_ff), 1);
                self.many_beside(2, wu, (input, up), (count, n_ff), 1);
                Some(up)
            }
            None => {
                self.many(model.weights.matrix(w.up), input, gate, count, n_ff);
                None
            }
        };
        self.release();
        if let Some(limits) = limits {
            self.limit_network(limits, (gate, up), (count, n_ff, Stored::Products));
        }
        if sparsity != 0.0 {
            let width = model.weights.matrix(w.up).rows;
            self.sparsify(gate, (count, width, n_ff), sparsity, true);
        }
        let act = scratch.act.floats(0, tiles(count, n_ff));
        self.gate(gate, up, None, act, activation, (count, n_ff, true));
        let matrix = model.weights.matrix(w.down);
        let ends = limits.map(|limits| (limits.act, limits.down));
        match to {
            Some(to) => self.many_parts(matrix, act, to, count, d, 1),
            None => self.last_of_many(matrix, act, count, ends),
        }
    }

    /// The product of the last matrix of a half of a block with many rows, into
    /// the hidden state's update. `limits` are for what it reads and for what
    /// it makes. That is not split into parts then, whose sum they are for.
    pub(super) fn last_of_many(
        &mut self,
        matrix: &DeviceMatrix,
        x: Span,
        count: usize,
        limits: Option<(Limit, Limit)>,
    ) -> Parts {
        let d = padded(self.model.config.n_embd);
        let update = self.scratch.update;
        let Some((read, made)) = limits else {
            return self.many_parts(matrix, x, update, count, d, RANGES);
        };
        self.limit(read, x, (count, padded(matrix.cols), Stored::Tiles));
        let parts = self.many_parts(matrix, x, update, count, d, 1);
        let update = update.floats(0, tiles(count, d));
        self.limit(made, update, (count, d, Stored::Products));
        parts
    }

    /// Normalizes rows of the hidden state into tiles. What the hidden state
    /// still has to be added joins it on the way.
    pub(super) fn normalize_many(
        &mut self,
        norm: Option<&DeviceNorm>,
        rows: Range<usize>,
        out: Span,
    ) {
        let pending = match &self.pending {
            Some(pending) if pending.rows == rows => self.pending.take(),
            Some(_) => {
                self.add_pending();
                None
            }
            None => None,
        };
        let norm = norm.map_or((None, None, false), |norm| (norm.gain, norm.bias, true));
        self.combine(pending, norm, rows, Normed::Tiles(out));
    }

    /// Normalizes rows of the hidden state where they are. What they still have to be added
    /// joins them first.
    pub(super) fn normalize_in_place(&mut self, norm: &DeviceNorm, rows: Range<usize>) {
        let pending = self.pending.take();
        let norm = (norm.gain, norm.bias, true);
        self.combine(pending, norm, rows, Normed::InPlace);
    }

    /// Clears rows before something else than a product with matrix units writes them, if
    /// a product reads them then and `width` is not whole groups of 32. Products read whole
    /// groups. The weights past the end are zeros, but zeros times what was left in memory
    /// may be no numbers. Nearly all models have whole groups.
    pub(super) fn clear_rest(&mut self, rows: Span, width: usize) {
        if width % 32 != 0 {
            self.program.clear(rows);
        }
    }

    /// Adds what is pending to the hidden state.
    pub(super) fn add_pending(&mut self) {
        if let Some(pending) = self.pending.take() {
            let rows = pending.rows.clone();
            self.combine(Some(pending), (None, None, false), rows, Normed::Nowhere);
        }
    }

    /// Adds an update to rows of the hidden state, and normalizes them to where `out`
    /// says. The norm is its gains, its bias, and whether there is one.
    fn combine(
        &mut self,
        pending: Option<Pending>,
        (gain, bias, norm): (Option<Loaded>, Option<Loaded>, bool),
        rows: Range<usize>,
        out: Normed,
    ) {
        let (model, config) = (self.model, &self.model.config);
        let d = padded(config.n_embd);
        let count = rows.len();
        let x = self.scratch.x.floats(rows.start * d, count * d);
        let span = |loaded: Option<Loaded>| loaded.map_or(x, |loaded| model.weights.span(loaded));
        let tiled = matches!(out, Normed::Tiles(_));
        if let Normed::Tiles(out) = out {
            self.clear_rest(out, config.n_embd);
        }
        let out = match out {
            Normed::Nowhere => None,
            Normed::Tiles(out) => Some(out),
            Normed::InPlace => Some(x),
        };
        let mut parts = 0;
        let mut set = |on: bool, part: u32| parts |= if on { part } else { 0 };
        set(pending.is_some(), 1);
        set(out.is_some(), 4);
        set(tiled, 128);
        set(out.is_some() && norm && config.layer_norm, 8);
        set(bias.is_some(), 16);
        set(gain.is_some(), 32);
        set(!norm, 64);
        let scale = pending.as_ref().and_then(|pending| pending.scale);
        set(scale.is_some(), 512);
        let after = pending.as_ref().and_then(|pending| pending.after);
        let mut constants = [0; CONSTANTS];
        constants[1] = parts | after.map_or(0, After::part);
        let mut reads = vec![x];
        let mut writes = Vec::new();
        let mut region = 0;
        if let Some(pending) = &pending {
            let Parts {
                ranges,
                region: size,
            } = pending.parts;
            constants[2] = ranges as u32;
            region = size;
            reads.push(self.scratch.update.floats(0, 2 * ranges * size));
            writes.push(x);
        }
        writes.extend(out);
        let post = after.map(After::gains);
        self.program.dispatch(Dispatch {
            kernel: Kernel::Norm,
            constants,
            push: Push::new()
                .span(&x)
                .span(&self.scratch.update)
                .span(&span(post))
                .span(&out.unwrap_or(x))
                .span(&span(gain))
                .span(&span(bias))
                .u32(config.n_embd)
                .u32(d / 4)
                .u32(d / 4)
                .u32(d / 4)
                .u32(region)
                .f32(config.residual_scale)
                .f32(config.norm_eps)
                .f32(config.post_eps())
                .f32(scale.unwrap_or(1.0)),
            groups: Groups([count as u32, 1, 1]),
            reads,
            writes,
        });
    }

    /// The product with a few rows of the input, or with `chunks` chunks of
    /// a few rows, one for each workgroup row of the grid.
    fn few(
        &mut self,
        matrix: &DeviceMatrix,
        input: Input,
        output: Output,
        rows: Range<usize>,
        (width, stride, chunks): (usize, usize, usize),
    ) {
        let vectors = rows.len() / chunks;
        let cut = |span: Span| span.floats(rows.start * width, rows.len() * width);
        let mut reads = Vec::with_capacity(3);
        let mut parameters = [0.0; 4];
        let (x, second, scales, code) = match input {
            Input::Plain(x) => (cut(x), None, None, 0),
            Input::Gated {
                gate,
                up,
                scales,
                activation,
            } => {
                let (kind, values) = activation_code(activation);
                parameters = values;
                let scales = scales.map(|scales| scales.floats(rows.start, rows.len()));
                let up = up.map(cut);
                reads.extend(up);
                reads.extend(scales);
                let gated = if up.is_some() { 4 } else { 0 };
                let scaled = if scales.is_some() { 8 } else { 0 };
                (cut(gate), up, scales, 2 | gated | scaled | kind << 4)
            }
        };
        reads.push(x);
        let place = |span: Span| span.floats(rows.start * stride, rows.len() * stride);
        let (y, factor, cap, mut parts) = match output {
            Output::Write(y) => (place(y), 1.0, 0.0, 0),
            Output::Add(y, factor, _) => (place(y), factor, 0.0, 2),
            Output::Logits(y, factor, cap) => (place(y), factor, cap, 4),
        };
        parts |= u32::from(matrix.bias.is_some());
        // Only a grid of several rows finds its vectors at run time, which
        // makes the product with one vector slower.
        if chunks > 1 {
            parts |= 512;
        }
        // What is stored again times the gains of the next norm is where the
        // rows of the hidden state are, in a buffer of its own.
        let mut writes = vec![y];
        let mut gained = (y, y);
        if let Output::Add(_, _, Some(next)) = output {
            parts |= 8;
            let offset = y.address - self.scratch.x.address;
            let copy = self.scratch.gained.slice(offset, y.bytes);
            gained = (copy, next);
            writes.push(copy);
        }
        // The rows of a prompt need not have the digits of single ones.
        let gated = matches!(input, Input::Gated { .. }) && chunks == 1;
        let (per_group, subgroups) = self.matvec_shape(vectors, matrix.cols.div_ceil(32), gated);
        let constants = [
            self.subgroup * subgroups,
            matrix.format as u32,
            per_group,
            vectors as u32,
            code,
            parts,
            subgroups,
        ];
        let mut push = Push::new()
            .span(&matrix.span)
            .span(&x)
            .span(&second.unwrap_or(x))
            .span(&scales.unwrap_or(x))
            .span(&y)
            .span(&matrix.bias.unwrap_or(x))
            .span(&gained.0)
            .span(&gained.1)
            .span(&x);
        for parameter in parameters {
            push = push.f32(parameter);
        }
        self.program.dispatch(Dispatch {
            kernel: Kernel::MatVec,
            constants,
            push: push
                .u32(matrix.rows)
                .u32(matrix.cols.div_ceil(32))
                .u32(matrix.stride())
                .u32(width / 4)
                .u32(stride)
                .f32(factor)
                .f32(cap)
                .u32(0)
                .u32(0)
                .u32(0),
            groups: Groups([(matrix.rows as u32).div_ceil(per_group), chunks as u32, 1]),
            reads,
            writes,
        });
    }

    /// Rows that a workgroup of the kernel for few vectors computes, and the
    /// subgroups that it has, for `vectors` vectors and rows of `groups`
    /// groups of 32 columns.
    ///
    /// The product with one vector waits for memory more than it computes,
    /// so it is spread over as many workgroups as do not wait for each other:
    /// on an RTX 5060 Ti, workgroups of two rows made a product that a step
    /// waits for 10 to 30 percent faster than workgroups of four. Where the
    /// activation of a network is computed on the way, each workgroup computes
    /// it for all of its columns again, so each takes more rows, and the
    /// columns of wide rows are split between subgroups. That made the down
    /// projections of Qwen3.5 0.8B and LFM2.5 350M a third faster.
    ///
    /// Subgroups add up in another order than one alone, which changes the last
    /// digit. So several vectors are split as one is, and a row has the same
    /// digits whatever comes with it. With twice the rows that is as fast as one
    /// subgroup was.
    fn matvec_shape(&self, vectors: usize, groups: usize, gated: bool) -> (u32, u32) {
        let split = match gated && groups >= 64 {
            true => (groups.div_ceil(32) as u32).next_power_of_two(),
            false => 1,
        };
        let split = split.min(self.matvec_subgroups);
        let rows = match vectors {
            1 if split > 1 => self.rows_at_once,
            1 => self.rows_alone,
            ..=4 if split > 1 => 2 * self.rows_at_once,
            ..=4 => self.rows_at_once,
            _ if split > 1 => self.rows_at_once,
            _ => self.rows_at_once / 2,
        };
        (rows, split)
    }

    /// Scores every expert for `count` rows of `input`, which are rows of
    /// floats, and chooses each row's experts. Returns where the chosen
    /// experts and their weights are, `used` of each for each row. `norms`,
    /// if any, are what each row's norm scales it by, which the scores are
    /// still to be multiplied by.
    fn route(
        &mut self,
        w: &DeviceExperts,
        input: Span,
        count: usize,
        norms: Option<Span>,
    ) -> (Span, Span) {
        let scores = self.scores(w, input, count);
        self.choose(w, scores, count, norms)
    }

    /// The router's scores of `count` rows of `input`. They are a step of
    /// their own: the router is small, but one workgroup per row does not
    /// keep enough loads going to read it fast.
    fn scores(&mut self, w: &DeviceExperts, input: Span, count: usize) -> Span {
        let (model, scratch) = (self.model, *self.scratch);
        let stride = padded(w.count);
        let scores = scratch.scores.floats(0, count * stride);
        let router = model.weights.matrix(w.router);
        self.multiply(
            router,
            Input::Plain(input),
            Output::Write(scores),
            count,
            stride,
        );
        scores
    }

    /// Chooses each row's experts from the router's scores, in one subgroup
    /// per row. Returns where the chosen experts and their weights are.
    fn choose(
        &mut self,
        w: &DeviceExperts,
        scores: Span,
        count: usize,
        norms: Option<Span>,
    ) -> (Span, Span) {
        let (model, scratch) = (self.model, *self.scratch);
        let routing = model
            .config
            .routing
            .expect("a model with experts has routing");
        let stride = padded(w.count);
        let pairs = count * w.used;
        let ids = scratch.chosen.floats(0, pairs);
        let weights = scratch.chosen_weights.floats(0, pairs);
        let bias = w.choice_bias.map(|bias| model.weights.span(bias));
        let mut constants = [0; CONSTANTS];
        constants[0] = self.subgroup;
        constants[1] = gating_code(routing.gating);
        let grouped = routing.groups > 1;
        constants[2] = u32::from(routing.normalize)
            | if bias.is_some() { 2 } else { 0 }
            | if norms.is_some() { 4 } else { 0 }
            | if grouped { 8 } else { 0 }
            | if routing.by_scores { 16 } else { 0 };
        self.program.dispatch(Dispatch {
            kernel: Kernel::Choose,
            constants,
            push: Push::new()
                .span(&scores)
                .span(&bias.unwrap_or(scores))
                .span(&ids)
                .span(&weights)
                .span(&norms.unwrap_or(scores))
                .u32(w.count)
                .u32(w.used)
                .u32(stride)
                .f32(routing.sum_eps)
                .f32(routing.scale)
                .u32(routing.groups)
                .u32(routing.groups_used),
            groups: Groups([count as u32, 1, 1]),
            reads: [Some(scores), norms].into_iter().flatten().collect(),
            writes: vec![ids, weights],
        });
        (ids, weights)
    }

    /// A mixture of experts on a few rows, or on rows that are not tiles. It
    /// adds to those rows of the hidden state. Each pair of a row and an
    /// expert it chose is a row of the products.
    ///
    /// Where a few rows take the norm before it apart, `scales` are what the
    /// norm scales each row by: the router's scores and the activation apply
    /// them, so that the norm is no step of its own.
    fn experts_few(
        &mut self,
        layer: &DeviceLayer,
        w: &DeviceExperts,
        (input, scales): (Input, Option<Span>),
        rows: Range<usize>,
        few: bool,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let routing = config.routing.expect("a model with experts has routing");
        let d = padded(config.n_embd);
        let count = rows.len();
        let Input::Plain(h) = input else {
            unreachable!("experts read rows of floats");
        };
        // A network that every row goes through comes first, since the
        // experts use the same buffers after it.
        let mut shared = None;
        if let Some((dense, gate)) = &w.shared {
            let out = scratch.shared_out.floats(0, count * d);
            self.dense(layer, dense, input, scales, few, rows.clone(), Some(out));
            let gates = gate.map(|gate| {
                let gates = scratch.shared_gates.floats(0, count);
                let matrix = model.weights.matrix(gate);
                self.multiply(matrix, input, Output::Write(gates), count, 1);
                gates
            });
            shared = Some((out, false, gates));
        }
        let (ids, weights) = self.route(w, h, count, scales);
        let pairs = count * w.used;
        let n_ff = padded(w.up.rows);
        let (gate, up) = (
            scratch.gate.floats(0, pairs * n_ff),
            scratch.up.floats(0, pairs * n_ff),
        );
        for rows in [Some(gate), w.gate.map(|_| up)].into_iter().flatten() {
            self.clear_rest(rows, w.up.rows);
        }
        // Llama 4's weights multiply what the experts read.
        let weigh = routing.weigh_inputs.then_some(weights);
        let bias = |which: usize| w.biases.map(|biases| biases[which]);
        let input = (Input::Plain(h), false, weigh);
        let chosen = (ids, w.used, pairs);
        let up = match w.gate {
            Some(map) => {
                self.expert_vectors(&map, bias(0), input, chosen, gate);
                self.expert_vectors(&w.up, bias(1), input, chosen, up);
                Some(up)
            }
            None => {
                self.expert_vectors(&w.up, bias(1), input, chosen, gate);
                None
            }
        };
        let activation = layer.spec.expert_activation.unwrap_or(config.activation);
        let down = model.weights.matrix(w.down.matrix);
        // Applied on the way, as in a plain network.
        let input = match count <= FEW && w.down.rows * down.cols <= self.fused_activation {
            true => Input::Gated {
                gate,
                up,
                scales,
                activation,
            },
            false => {
                let act = scratch.act.floats(0, pairs * n_ff);
                let shape = (pairs, n_ff, false, w.used);
                let code = activation_code(activation);
                self.gate_shared(gate, up, scales, act, code, shape, None);
                Input::Plain(act)
            }
        };
        // The down projection adds what each row's experts put out to the
        // hidden state where nothing else joins it, so that Mix is no step of
        // its own.
        let alone = shared.is_none() && layer.ffn_after.is_none() && !routing.weigh_inputs;
        if alone && self.mixes_experts {
            let x = scratch.x.floats(rows.start * d, count * d);
            let next = self.next_gains(layer, few);
            let mixed = Mixed { x, weights, next };
            return self.expert_vectors_mixed(&w.down, bias(2), input, chosen, mixed);
        }
        let out = scratch.expert_out.floats(0, pairs * d);
        self.expert_vectors(&w.down, bias(2), (input, true, None), chosen, out);
        let slot_of = scratch.slot_of;
        let rows = (rows, few);
        self.mix(
            layer,
            w,
            (out, false),
            (slot_of, weights, None),
            shared,
            rows,
        );
    }

    /// One projection of each pair's expert: a row of the input times the
    /// expert's matrix, into a row of results for each of the `pairs` pairs
    /// of a row and an expert. The input is that of each row, or with
    /// `of_pairs`, that of each pair. `scales`, if any, multiply a plain
    /// input first, one for each pair.
    fn expert_vectors(
        &mut self,
        map: &ExpertMap,
        bias: Option<Loaded>,
        (input, of_pairs, scales): (Input, bool, Option<Span>),
        (ids, used, pairs): (Span, usize, usize),
        out: Span,
    ) {
        let model = self.model;
        let matrix = model.weights.matrix(map.matrix);
        let width = padded(matrix.cols);
        let stride = padded(map.rows);
        let mut parameters = [0.0; 4];
        // The scales of a plain input are each pair's, those of a gated one
        // are the norm's of each row, which its pairs share.
        let (x, second, scales, code, per_row) = match input {
            Input::Plain(x) => (x, None, scales, if scales.is_some() { 8 } else { 0 }, false),
            Input::Gated {
                gate,
                up,
                scales,
                activation,
            } => {
                let (kind, values) = activation_code(activation);
                parameters = values;
                let gated = if up.is_some() { 4 } else { 0 };
                let scaled = if scales.is_some() { 8 } else { 0 };
                (gate, up, scales, 2 | gated | scaled | kind << 4, true)
            }
        };
        let mut reads = vec![ids, x];
        reads.extend(second);
        reads.extend(scales);
        let bias = bias.map(|bias| model.weights.span(bias));
        let output = 16
            | if of_pairs { 32 } else { 0 }
            | if per_row { 64 } else { 0 }
            | u32::from(bias.is_some());
        let per_group = self.rows_at_once;
        let constants = [
            self.subgroup,
            matrix.format as u32,
            per_group,
            1,
            code,
            output,
            1,
        ];
        let mut push = Push::new()
            .span(&matrix.span)
            .span(&x)
            .span(&second.unwrap_or(x))
            .span(&scales.unwrap_or(x))
            .span(&out)
            .span(&bias.unwrap_or(x))
            .span(&out)
            .span(&x)
            .span(&ids);
        for parameter in parameters {
            push = push.f32(parameter);
        }
        self.program.dispatch(Dispatch {
            kernel: Kernel::MatVec,
            constants,
            push: push
                .u32(map.rows)
                .u32(matrix.cols.div_ceil(32))
                .u32(matrix.stride())
                .u32(width / 4)
                .u32(stride)
                .f32(1.0)
                .f32(0.0)
                .u32(map.stride)
                .u32(map.offset)
                .u32(used),
            groups: Groups([(map.rows as u32).div_ceil(per_group), pairs as u32, 1]),
            reads,
            writes: vec![out.floats(0, pairs * stride)],
        });
    }

    /// The last projection of each row's experts, `chosen`, which adds what
    /// they put out, each times its weight, to the rows of the hidden state
    /// in `mixed`, as Mix would. A workgroup takes some rows of the result
    /// for one row of the batch, and its invocations the columns of all of
    /// that row's pairs.
    fn expert_vectors_mixed(
        &mut self,
        map: &ExpertMap,
        bias: Option<Loaded>,
        input: Input,
        (ids, used, pairs): (Span, usize, usize),
        mixed: Mixed,
    ) {
        let model = self.model;
        let config = &model.config;
        let matrix = model.weights.matrix(map.matrix);
        let width = padded(matrix.cols);
        let d = padded(config.n_embd);
        let count = pairs / used;
        let mut parameters = [0.0; 4];
        let (x, second, scales, code, per_row) = match input {
            Input::Plain(x) => (x, None, None, 0, false),
            Input::Gated {
                gate,
                up,
                scales,
                activation,
            } => {
                let (kind, values) = activation_code(activation);
                parameters = values;
                let gated = if up.is_some() { 4 } else { 0 };
                let scaled = if scales.is_some() { 8 } else { 0 };
                (gate, up, scales, 2 | gated | scaled | kind << 4, true)
            }
        };
        // The weights follow the ids in memory, as the scratch buffers are
        // laid out, so that the push has room for them.
        let offset = (mixed.weights.address - ids.address) / 4;
        let next = mixed.next.map(|gain| model.weights.span(gain));
        let mut reads = vec![ids, x, mixed.weights, mixed.x];
        reads.extend(second);
        reads.extend(scales);
        let output = 2
            | 16
            | 32
            | 128
            | if per_row { 64 } else { 0 }
            | if next.is_some() { 8 } else { 0 }
            | u32::from(bias.is_some());
        let mut writes = vec![mixed.x];
        let gained = match next {
            Some(_) => {
                let offset = mixed.x.address - self.scratch.x.address;
                let gained = self.scratch.gained.slice(offset, mixed.x.bytes);
                writes.push(gained);
                gained
            }
            None => mixed.x,
        };
        // A workgroup has as many subgroups as there are groups of columns
        // of all pairs for each invocation to take one, up to the most: on an
        // RTX 5060 Ti, one subgroup made Granite 3.1 1B A400M generate 4
        // percent slower than with Mix as a step of its own, four made LFM2 8B
        // A1B 2 percent faster.
        let items = used * matrix.cols.div_ceil(32);
        let subgroups = (items as u32)
            .div_ceil(self.subgroup)
            .clamp(1, self.matvec_subgroups);
        let per_group = self.rows_at_once;
        let constants = [
            self.subgroup * subgroups,
            matrix.format as u32,
            per_group,
            1,
            code,
            output,
            subgroups,
        ];
        let bias = bias.map(|bias| model.weights.span(bias));
        let mut push = Push::new()
            .span(&matrix.span)
            .span(&x)
            .span(&second.unwrap_or(x))
            .span(&scales.unwrap_or(x))
            .span(&mixed.x)
            .span(&bias.unwrap_or(x))
            .span(&gained)
            .span(&next.unwrap_or(x))
            .span(&ids);
        for parameter in parameters {
            push = push.f32(parameter);
        }
        self.program.dispatch(Dispatch {
            kernel: Kernel::MatVec,
            constants,
            push: push
                .u32(map.rows)
                .u32(matrix.cols.div_ceil(32))
                .u32(matrix.stride())
                .u32(width / 4)
                .u32(d)
                .f32(config.residual_scale)
                .f32(f32::from_bits(
                    u32::try_from(offset).expect("weights after the ids"),
                ))
                .u32(map.stride)
                .u32(map.offset)
                .u32(used),
            groups: Groups([(map.rows as u32).div_ceil(per_group), count as u32, 1]),
            reads,
            writes,
        });
    }

    /// A mixture of experts on many rows of tiles, with matrix units. The
    /// pairs of a row and an expert are sorted by expert, so that each
    /// expert's weights are unpacked once for all of its rows. It adds to the
    /// rows of the hidden state.
    fn experts_many(
        &mut self,
        layer: &DeviceLayer,
        w: &DeviceExperts,
        input: Span,
        rows: Range<usize>,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let routing = config.routing.expect("a model with experts has routing");
        let d = padded(config.n_embd);
        let count = rows.len();
        // The router reads the rows as floats, which choose the experts as
        // the CPU's do.
        let routed = match &layer.ffn_norm {
            Some(norm) => {
                let routed = scratch.routed.floats(0, count * d);
                self.norm(norm, rows.clone(), routed, d);
                routed
            }
            None => scratch.x.floats(rows.start * d, count * d),
        };
        // A network that every row goes through comes first, since the
        // experts use the same buffers after it.
        let mut shared = None;
        if let Some((dense, gate)) = &w.shared {
            let out = scratch.shared_out.floats(0, tiles(count, d));
            let activation = layer.spec.activation.unwrap_or(config.activation);
            self.dense_many(dense, (activation, 0.0, None), input, count, Some(out));
            let gates = gate.map(|gate| {
                let gates = scratch.shared_gates.floats(0, count);
                let matrix = model.weights.matrix(gate);
                self.multiply(matrix, Input::Plain(routed), Output::Write(gates), count, 1);
                gates
            });
            shared = Some((out, true, gates));
        }
        let (ids, weights) = self.route(w, routed, count, None);
        // Nothing reads the rows as they were after the router.
        self.keep_normalized(layer.ffn_norm.as_ref(), rows.clone());

        // The pairs, sorted by expert, and their rows in that order.
        let pairs = count * w.used;
        let tile = expert_tile(pairs, w.count, self.most_expert_tile);
        let slots = expert_slots(pairs, w.count, tile);
        let order = scratch.order.floats(0, slots);
        let slot_of = scratch.slot_of.floats(0, pairs);
        let tile_expert = scratch.tile_expert.floats(0, slots / tile);
        self.program.dispatch(Dispatch {
            kernel: Kernel::Sort,
            constants: [0; CONSTANTS],
            push: Push::new()
                .span(&ids)
                .span(&order)
                .span(&slot_of)
                .span(&tile_expert)
                .u32(pairs)
                .u32(w.count)
                .u32(tile)
                .u32(slots / tile),
            groups: Groups([1, 1, 1]),
            reads: vec![ids],
            writes: vec![order, slot_of, tile_expert],
        });
        let sorted = scratch.sorted.floats(0, slots * d / 2);
        let mut constants = [0; CONSTANTS];
        constants[1] = routing.weigh_inputs.into();
        self.program.dispatch(Dispatch {
            kernel: Kernel::Gather,
            constants,
            push: Push::new()
                .span(&input)
                .span(&sorted)
                .span(&order)
                .span(&weights)
                .u32(d / 4)
                .u32(d)
                .u32(w.used),
            groups: Groups([(d as u32 / 4).div_ceil(128), slots as u32, 1]),
            reads: vec![input, order, weights],
            writes: vec![sorted],
        });

        // The experts.
        let n_ff = padded(w.up.rows);
        let (gate, up) = (
            scratch.gate.floats(0, slots * n_ff / 2),
            scratch.up.floats(0, slots * n_ff / 2),
        );
        // The experts' biases join the activation and the sum of what they
        // put out where the device can, so that no product is followed by a
        // step of its own.
        let later = w.biases.filter(|_| self.adds_expert_biases);
        let bias = |which: usize| w.biases.filter(|_| later.is_none()).map(|b| b[which]);
        let sorting = (slots, tile);
        let up = match w.gate {
            Some(map) => {
                self.expert_tiles(&map, bias(0), (sorted, gate), sorting, n_ff);
                self.expert_tiles(&w.up, bias(1), (sorted, up), sorting, n_ff);
                Some(up)
            }
            None => {
                self.expert_tiles(&w.up, bias(1), (sorted, gate), sorting, n_ff);
                None
            }
        };
        let activation = layer.spec.expert_activation.unwrap_or(config.activation);
        let act = scratch.act.floats(0, slots * n_ff / 2);
        let weights_of = |loaded: Loaded| model.weights.span(loaded);
        let biases = later.map(|[gate_bias, up_bias, _]| ExpertBiases {
            gate: weights_of(if w.gate.is_some() { gate_bias } else { up_bias }),
            up: weights_of(up_bias),
            tile_expert: scratch.tile_expert.floats(0, slots / tile),
            tile,
        });
        let shape = (slots, n_ff, true, 1);
        let code = activation_code(activation);
        self.gate_shared(gate, up, None, act, code, shape, biases);
        let out = scratch.expert_out.floats(0, slots * d / 2);
        self.expert_tiles(&w.down, bias(2), (act, out), sorting, d);
        let down_bias = later.map(|[_, _, down]| (ids, weights_of(down)));
        self.mix(
            layer,
            w,
            (out, true),
            (slot_of, weights, down_bias),
            shared,
            (rows, false),
        );
    }

    /// One projection of the expert of each slot, for `slots` slots of
    /// sorted pairs as tiles, `tile` to a tile, with matrix units. The
    /// results are tiles of rows `width` wide.
    fn expert_tiles(
        &mut self,
        map: &ExpertMap,
        bias: Option<Loaded>,
        (x, y): (Span, Span),
        (slots, tile): (usize, usize),
        width: usize,
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let matrix = model.weights.matrix(map.matrix);
        let x_width = padded(matrix.cols);
        let groups = matrix.cols.div_ceil(32);
        let tile_expert = scratch.tile_expert.floats(0, slots / tile);
        // One subgroup takes all of a tile's 64 rows, for all of its vectors.
        let constants = [
            self.subgroup,
            matrix.format as u32,
            64,
            tile as u32,
            1,
            4,
            (tile / 16) as u32,
        ];
        let y = y.floats(0, slots * width / 2);
        self.program.dispatch(Dispatch {
            kernel: Kernel::MatMul,
            constants,
            push: Push::new()
                .span(&matrix.span)
                .span(&x)
                .span(&y)
                .u32(map.rows)
                .u32(groups)
                .u32(matrix.stride())
                .u32(slots)
                .u32(x_width)
                .u32(width)
                .u32(groups)
                .u32(0)
                .span(&tile_expert)
                .u32(map.stride)
                .u32(map.offset),
            groups: Groups([map.rows.div_ceil(64) as u32, (slots / tile) as u32, 1]),
            reads: vec![x.floats(0, slots * x_width / 2), tile_expert],
            writes: vec![y],
        });
        if let Some(bias) = bias {
            let bias = model.weights.span(bias);
            let mut constants = [0; CONSTANTS];
            constants[1] = 1;
            self.program.dispatch(Dispatch {
                kernel: Kernel::Bias,
                constants,
                push: Push::new()
                    .span(&y)
                    .span(&bias)
                    .u32(map.rows.div_ceil(4))
                    .u32(width / 4)
                    .span(&tile_expert)
                    .u32(tile),
                groups: Groups([(map.rows as u32).div_ceil(4 * 128), slots as u32, 1]),
                reads: vec![tile_expert],
                writes: vec![y],
            });
        }
    }

    /// Adds what the experts of each row put out to the rows of the hidden
    /// state, with what a network that every row goes through puts out.
    /// The experts' outputs are rows of floats for each pair, or tiles in the
    /// pairs' slots, which `slot_of` finds. The shared network's are rows or
    /// tiles as well, with the logits of its gate if it has one. Where
    /// `down_bias` has the experts of the pairs and the biases of their last
    /// projections, those are added to what they put out.
    fn mix(
        &mut self,
        layer: &DeviceLayer,
        w: &DeviceExperts,
        (outputs, tiled): (Span, bool),
        (slot_of, weights, down_bias): (Span, Span, Option<(Span, Span)>),
        shared: Option<(Span, bool, Option<Span>)>,
        (rows, few): (Range<usize>, bool),
    ) {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let routing = config.routing.expect("a model with experts has routing");
        let d = padded(config.n_embd);
        let count = rows.len();
        let x = scratch.x.floats(rows.start * d, count * d);
        let next = self
            .next_gains(layer, few)
            .map(|gain| model.weights.span(gain));
        // Only a few rows have a place for that.
        let gained = match next {
            Some(_) => scratch.gained.floats(rows.start * d, count * d),
            None => x,
        };
        // Blocks with experts have a norm there, if anything.
        let post = layer
            .ffn_after
            .map(|after| model.weights.span(after.gains()));
        let mut parts = 0;
        let mut set = |on: bool, part: u32| parts |= if on { part } else { 0 };
        set(tiled, 1);
        set(shared.is_some(), 2);
        set(shared.is_some_and(|(_, _, gates)| gates.is_some()), 4);
        set(shared.is_some_and(|(_, tiles, _)| tiles), 8);
        set(post.is_some(), 16);
        set(next.is_some(), 32);
        set(routing.weigh_inputs, 64);
        set(down_bias.is_some(), 128);
        let mut constants = [0; CONSTANTS];
        constants[1] = parts;
        let (shared_out, shared_gates) = match shared {
            Some((out, _, gates)) => (out, gates.unwrap_or(out)),
            None => (x, x),
        };
        let mut reads = vec![x, outputs, weights];
        if tiled {
            reads.push(slot_of);
        }
        if shared.is_some() {
            reads.extend([shared_out, shared_gates]);
        }
        reads.extend(down_bias.map(|(ids, _)| ids));
        let (ids, bias) = down_bias.unwrap_or((x, x));
        let mut writes = vec![x];
        if next.is_some() {
            writes.push(gained);
        }
        self.program.dispatch(Dispatch {
            kernel: Kernel::Mix,
            constants,
            push: Push::new()
                .span(&x)
                .span(&outputs)
                .span(&slot_of)
                .span(&weights)
                .span(&shared_out)
                .span(&shared_gates)
                .span(&post.unwrap_or(x))
                .span(&gained)
                .span(&next.unwrap_or(x))
                .u32(config.n_embd)
                .u32(d / 4)
                .u32(w.used)
                .f32(config.residual_scale)
                .f32(routing.shared_scale)
                .f32(config.post_eps())
                .span(&ids)
                .span(&bias),
            groups: Groups([count as u32, 1, 1]),
            reads,
            writes,
        });
    }

    /// The parameters of an attention dispatch. Those that few models need
    /// are written to memory.
    fn attention_push(
        &mut self,
        layer: &DeviceLayer,
        scales: &Option<Span>,
        (q, k, v): (Span, Span, Span),
        result: Span,
        rows: &Range<usize>,
    ) -> Push {
        let (model, scratch) = (self.model, *self.scratch);
        let config = &model.config;
        let spec = &layer.spec;
        let w = layer.attention();
        let weights = &model.weights;
        let gain =
            |norm: &Option<(Loaded, NormKind)>| norm.map_or(q, |(gain, _)| weights.span(gain));
        let [_, _, q_scales, k_scales] = scratch.scales;
        let places = match layer.windowed {
            true => scratch.windows,
            false => scratch.rows,
        };
        let start = self.rope_starts.get(layer.rope_kind).copied().unwrap_or(0);

        let mut bytes = Vec::with_capacity(RARE);
        let sinks = w.sinks.map_or(q, |sinks| weights.span(sinks));
        for span in [q_scales, k_scales, sinks, scratch.gates] {
            bytes.extend_from_slice(&span.address.to_le_bytes());
        }
        for value in [
            config.clamp_qkv,
            config.attention_softcap,
            config.alibi,
            0.0,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for span in [scratch.kept, scratch.counts] {
            bytes.extend_from_slice(&span.address.to_le_bytes());
        }
        debug_assert_eq!(bytes.len(), RARE);
        let at = self.argument_bytes.len();
        self.argument_bytes.extend_from_slice(&bytes);
        let rare = self.arguments.slice(at as u64, RARE as u64);

        Push::new()
            .span(&q)
            .span(&k)
            .span(&v)
            .span(&result)
            .span(&places)
            .span(&scratch.rope.floats(start, 0))
            .span(&scales.unwrap_or(q))
            .span(&gain(&w.q_norm))
            .span(&gain(&w.k_norm))
            .span(&rare)
            .u32(padded(spec.q_dim()))
            .u32(padded(spec.kv_dim()))
            .u32(padded(spec.q_dim()))
            .u32(spec.n_head)
            .u32(spec.n_head_kv)
            .u32(spec.kv_source.unwrap_or(layer.index))
            .u32(spec.window)
            .u32(rows.start)
            .f32(spec.attention_scale)
            .f32(config.norm_eps)
            .u32(rows.len())
    }
}

impl DeviceModel {
    /// Finds the norms that a few rows take apart: RMS norms whose readers
    /// have no biases, since those join a projection after its scale, and no
    /// norms over all heads, which read projections that are scaled.
    ///
    /// Convolutions and recurrent blocks take theirs apart too where their
    /// kernels can (`recurrent`): those apply the scales to every projection
    /// of the input before anything else, as `mixers.rs` says.
    pub fn take_norms_apart(&mut self, recurrent: bool) {
        let DeviceModel {
            config,
            layers,
            weights,
            ..
        } = self;
        // The residuals of MiniMax-01 join the normalized rows, which are
        // computed whole for that. The blocks of Gemma 3n read predictions,
        // which are made in a step of their own. A control vector joins the
        // output of blocks after what would apply the next gains.
        let steered = layers.iter().any(|layer| layer.direction.is_some());
        if config.norm_residual.is_some() || self.altup.is_some() || steered {
            return;
        }
        let biased = |map: &Loaded| weights.matrix(*map).bias.is_some();
        for layer in layers {
            // Limits are for the normalized rows.
            if layer.limits.is_some() {
                continue;
            }
            let apart = |norm: &Option<DeviceNorm>| match norm {
                Some(DeviceNorm { gain, bias: None }) if !config.layer_norm => *gain,
                _ => None,
            };
            // The projections of the block's input.
            let mut maps = Vec::new();
            let fits = match &layer.mixer {
                DeviceMixer::Attention(w) => {
                    maps.push(w.q);
                    maps.extend(w.gate);
                    if let Some((k, v)) = w.kv {
                        maps.push(k);
                        maps.extend(v);
                    }
                    let norms = [w.q_norm, w.k_norm];
                    let wide = norms
                        .iter()
                        .flatten()
                        .any(|(_, kind)| *kind == NormKind::Row);
                    // A network beside attention may read what attention does.
                    let shared = config.parallel && layer.ffn_norm.is_none();
                    !wide && !shared
                }
                DeviceMixer::ShortConv(w) => {
                    maps.push(w.input);
                    recurrent
                }
                DeviceMixer::Mamba(w) => {
                    maps.push(w.input);
                    recurrent
                }
                DeviceMixer::Delta(w) => {
                    maps.extend([w.qkv, w.z, w.beta]);
                    maps.extend(w.alpha);
                    recurrent
                }
                // Only MiniMax-01 has it, whose norms stay whole.
                DeviceMixer::Lightning(_) => false,
                // Latent attention's shaders read their input normalized.
                DeviceMixer::Latent(_) => false,
                // The first norm is that of the network.
                DeviceMixer::None => false,
            };
            // A Mamba block beside attention reads the same input, and applies
            // the same scales.
            maps.extend(layer.beside.as_ref().map(|mamba| mamba.input));
            let beside = layer.beside.is_none() || recurrent;
            if fits && beside && !maps.iter().any(biased) {
                layer.attn_apart = apart(&layer.attn_norm);
            }
            let Some(ffn) = &layer.ffn else {
                continue;
            };
            let mut maps = Vec::new();
            let plain = |dense: &DeviceDense| [Some(dense.up), dense.gate];
            let fits = match ffn {
                DeviceFfn::Dense(dense) => {
                    maps.extend(plain(dense).into_iter().flatten());
                    true
                }
                // The scales go to the router's scores and to the activation
                // of each expert, and of a shared network. Biases, weights
                // that multiply what the experts read, and a shared gate would
                // need them elsewhere.
                DeviceFfn::Experts(w) => {
                    maps.push(w.router);
                    if let Some((dense, _)) = &w.shared {
                        maps.extend(plain(dense).into_iter().flatten());
                    }
                    let routing = config.routing.is_some_and(|routing| !routing.weigh_inputs);
                    let gated = w.shared.as_ref().is_some_and(|(_, gate)| gate.is_some());
                    routing && w.biases.is_none() && !gated
                }
            };
            if fits && !config.parallel && !maps.iter().any(biased) {
                layer.ffn_apart = apart(&layer.ffn_norm);
            }
        }
    }

    /// The gains that the hidden state of a few rows is multiplied by before
    /// the first layer.
    pub fn first_gain(&self) -> Option<Loaded> {
        self.layers.first()?.first_apart()
    }
}

/// Bytes of arguments that a program of `layers` layers has at most.
pub fn argument_bytes(layers: usize) -> u64 {
    4 * (layers * RARE) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_product_has_the_shape_that_needs_the_fewest_rounds() {
        // An RTX 4070, which runs 184 workgroups at once.
        let units = Units {
            subgroup: 32,
            at_once: 103,
            most_across: 256,
            cores: 46,
            precise: true,
        };
        // 1,025 rows of InternVL are 176 of the usual workgroups.
        assert_eq!(units.part(1024, 1025, 1), (4, 3));
        assert_eq!(units.part(1024, 1025, 3), (4, 3));
        assert_eq!(units.part(4096, 1025, 1), (4, 3));
        // 1,200 of Qwen3-VL would be 208, and 176 with fewer rows and more vectors.
        assert_eq!(units.part(1024, 1200, 1), (3, 5));
        assert_eq!(units.part(1024, 1200, 3), (3, 5));
        // 1,656 of LightOnOCR: three products in four rounds rather than five.
        assert_eq!(units.part(1024, 1656, 1), (4, 3));
        assert_eq!(units.part(1024, 1656, 3), (3, 5));
        // A few rows are one round in any shape.
        assert_eq!(units.part(64, 20, 1), (4, 3));
    }

    /// An RTX 4070 has 48 KB of shared memory, many devices have 32, and 16 are the least that
    /// Vulkan allows.
    #[test]
    fn a_workgroup_of_attention_has_room_for_its_rows() {
        for (head_dim, unpacks, kilobytes, room) in [
            (64, false, 48, Some((64, 4))),
            (64, false, 32, Some((64, 4))),
            (64, false, 16, Some((32, 4))),
            (128, false, 48, Some((64, 4))),
            (128, false, 32, Some((64, 4))),
            (256, false, 48, Some((32, 4))),
            (64, true, 48, Some((64, 4))),
            (64, true, 32, Some((64, 4))),
            (128, true, 48, Some((64, 8))),
            (128, true, 32, Some((32, 4))),
            (256, true, 48, Some((32, 4))),
            (256, true, 32, Some((16, 4))),
            (256, true, 16, None),
        ] {
            let got = rows_of_attention(head_dim, unpacks, kilobytes << 10);
            assert_eq!(got, room, "{head_dim} {unpacks} {kilobytes}");
        }
    }
}
