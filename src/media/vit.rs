//! The blocks of a vision transformer, which the image encoders share.
//!
//! An image is cut into patches, and each patch becomes a row. The blocks
//! are those of a text model without a cache: a norm, attention of every
//! row to every other (or to those of its window), a norm, and a network.
//! llama.cpp's `mtmd` builds them in `build_vit`, and the names of the
//! tensors here are its names.
//!
//! The multiplies are the matrix multiply of `gemm.rs`, which is as good as
//! with floats whatever the weights are stored as ([`multiply`]).
//! Attention splits into units of a head and a few queries, one unit per
//! thread at a time.
//!
//! The blocks may also run on a graphics card (`vit/card.rs`), but for those
//! that have parts which are only here. The maps that follow them in most encoders
//! are in `vit/ends.rs`.

pub(super) mod card;
mod ends;

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use self::card::Card;
pub(crate) use self::ends::{End, squares};
use super::{Projector, gemm};
use crate::error::{Error, Result};
use crate::gguf::Mapping;
use crate::kernels::{GEMM_COLS, GEMM_ROWS, Kernels, exp_approx};
use crate::model::{Linear, Norm};

/// Queries that a unit of attention scores together: whole groups of the
/// rows that the matrix multiply's step takes at once.
const QUERIES: usize = 8 * GEMM_ROWS;

/// Rows that a block's network takes at once. Its middle, 1152 rows of a
/// few thousand floats, is about twenty megabytes, a small part of what an
/// image of thousands of patches takes. Fewer rows pack the network's
/// matrices more often for less work, and leave the threads less of it to
/// share.
const NETWORK_ROWS: usize = 1152;

/// Rows that it takes whole, as a few left over would be such little work. The
/// 30 seconds of Whisper's encoder are 1500.
const WHOLE_ROWS: usize = 1536;

/// Rows from which a matrix of floats takes the matrix multiply of
/// `gemm.rs`. Fewer meet it row by row in the engine, which keeps them as
/// floats for such a matrix.
const GEMM_FROM: usize = 16;

/// The activation of the networks of the blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Activation {
    /// GELU, with tanh.
    Gelu,
    /// GELU's quick form, `x * sigmoid(1.702 x)`.
    GeluQuick,
    /// SiLU, `x * sigmoid(x)`.
    Silu,
    /// GELU with the error function (`gelu_erf`).
    GeluErf,
    /// ReLU, `max(x, 0)`.
    Relu,
    /// The square of that.
    ReluSquared,
}

impl Activation {
    /// The activation of every value of `row`.
    pub fn apply(self, kernels: &Kernels, row: &mut [f32]) {
        static ONES: [f32; 1024] = [1.0; 1024];
        match self {
            Activation::GeluErf => kernels.gelu_exact(row),
            _ => {
                for piece in row.chunks_mut(ONES.len()) {
                    let ones = &ONES[..piece.len()];
                    self.gate(kernels, piece, ones);
                }
            }
        }
    }

    /// The activation of every value of `row`, times that of `by`.
    fn gate(self, kernels: &Kernels, row: &mut [f32], by: &[f32]) {
        let times = |row: &mut [f32], factor: f32| row.iter_mut().for_each(|v| *v *= factor);
        match self {
            Activation::Gelu => kernels.gelu_mul(row, by),
            Activation::Silu => kernels.silu_mul(row, by),
            Activation::GeluQuick => {
                // The SiLU of a multiple, over that multiple.
                times(row, 1.702);
                kernels.silu_mul(row, by);
                times(row, 1.0 / 1.702);
            }
            Activation::GeluErf => {
                kernels.gelu_exact(row);
                row.iter_mut().zip(by).for_each(|(value, by)| *value *= by);
            }
            Activation::Relu => row
                .iter_mut()
                .zip(by)
                .for_each(|(value, by)| *value = value.max(0.0) * by),
            Activation::ReluSquared => row.iter_mut().zip(by).for_each(|(value, by)| {
                let positive = value.max(0.0);
                *value = positive * positive * by;
            }),
        }
    }
}

/// The SiLU of `row` capped at `limit`, times `by` within `limit` of zero.
fn silu_within(kernels: &Kernels, row: &mut [f32], by: &[f32], limit: f32) {
    let mut within = [0.0f32; 256];
    for (row, by) in row.chunks_mut(256).zip(by.chunks(256)) {
        let within = &mut within[..row.len()];
        row.iter_mut().for_each(|value| *value = value.min(limit));
        for (within, by) in within.iter_mut().zip(by) {
            *within = by.clamp(-limit, limit);
        }
        kernels.silu_mul(row, within);
    }
}

/// The limits of a clamped linear map (Gemma 4's `Gemma4ClippableLinear`):
/// its input is clamped to the first before the product, and its output to
/// the second after.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Clamp {
    input: (f32, f32),
    output: (f32, f32),
}

impl Clamp {
    /// One that changes nothing.
    const NONE: Clamp = Clamp {
        input: (f32::MIN, f32::MAX),
        output: (f32::MIN, f32::MAX),
    };

    /// The limits of the input and those of the output, where there are any.
    pub fn limits(clamp: Option<Clamp>) -> [(f32, f32); 2] {
        let clamp = clamp.unwrap_or(Clamp::NONE);
        [clamp.input, clamp.output]
    }

    /// `x` clamped to the limits of the input: `x` itself where all of it is
    /// within them, and a copy otherwise.
    pub fn input<'a>(self, projector: &Projector, x: &'a [f32]) -> Cow<'a, [f32]> {
        let (low, high) = self.input;
        let outside = AtomicBool::new(false);
        projector.pool().ranges(x.len(), PIECE, &|range| {
            // Every value is looked at, which takes less than a branch each.
            let any = x[range]
                .iter()
                .fold(false, |any, &v| any | (v < low) | (v > high));
            if any {
                outside.store(true, Ordering::Relaxed);
            }
        });
        if !outside.into_inner() {
            return Cow::Borrowed(x);
        }
        let mut copy = vec![0.0f32; x.len()];
        in_pieces(projector, &mut copy, PIECE, &|index, piece| {
            for (out, &v) in piece.iter_mut().zip(&x[index * PIECE..]) {
                *out = v.clamp(low, high);
            }
        });
        Cow::Owned(copy)
    }

    /// `x` clamped to the limits of the output, in place.
    pub fn output(self, projector: &Projector, x: &mut [f32]) {
        let (low, high) = self.output;
        in_pieces(projector, x, PIECE, &|_, piece| {
            piece.iter_mut().for_each(|v| *v = v.clamp(low, high));
        });
    }
}

/// The parts of a block that some encoders have: llama.cpp's `build_vit`
/// applies each where the file has it.
#[derive(Default)]
pub(crate) struct Extras {
    /// Norms of each head's query and key, or of the whole rows.
    q_norm: Option<Norm>,
    k_norm: Option<Norm>,
    /// Norms of what attention and the network put out (Gemma 4).
    attn_post_norm: Option<Norm>,
    ffn_post_norm: Option<Norm>,
    /// Scales of what attention and the network put out, and of the block's
    /// output.
    ls1: Option<Vec<f32>>,
    ls2: Option<Vec<f32>>,
    ls_out: Option<Vec<f32>>,
    /// The clamps of the query, key, value, output, up, gate and down maps.
    clamps: [Option<Clamp>; 7],
    /// A bias for each head on the score of the first row, which MiMo-V2.5
    /// calls its sinks (`attn_sinks`): its code adds it to the first key's
    /// column of the mask, where a query's band reaches that far.
    first_bias: Option<Vec<f32>>,
}

/// One block's weights.
pub(crate) struct Block {
    norm1: Norm,
    norm2: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    network: Network,
    extras: Extras,
}

/// The network of a block. There is one a block, so the dense one, the
/// common one, stays inline however large it is next to the boxed experts.
#[allow(clippy::large_enum_variant)]
enum Network {
    /// The same network for every row: the up map, and a gate where it has
    /// one.
    Dense {
        up: Linear,
        gate: Option<Linear>,
        down: Linear,
    },
    /// Experts that each row picks among (dots3-note's later blocks).
    Experts(Box<Experts>),
}

/// Experts a row picks among, as dots3-note's later blocks have them: a
/// router whose scores are sigmoids, a bias that only steers the choice,
/// and gated SiLU networks. Each row runs the `used` experts whose scores
/// and bias are highest, weighted by their scores over the sum of the
/// chosen ones'.
struct Experts {
    router: Linear,
    bias: Option<Vec<f32>>,
    /// Each expert's maps, one after another in a tall matrix.
    gate: Linear,
    up: Linear,
    down: Linear,
    count: usize,
    used: usize,
    n_ff: usize,
}

/// Where the clamps of a block's maps are in [`Extras::clamps`].
const Q: usize = 0;
const K: usize = 1;
const V: usize = 2;
const OUT: usize = 3;
const UP: usize = 4;
const GATE: usize = 5;
const DOWN: usize = 6;

/// The middle of a block's network, kept from one block to the next: up to
/// [`WHOLE_ROWS`] rows of its up projection, and of its gate.
#[derive(Default)]
struct Wide {
    up: Vec<f32>,
    gate: Vec<f32>,
}

/// The blocks of an encoder, and how they run.
pub(crate) struct Vit {
    pub width: usize,
    pub heads: usize,
    /// The width of a head, the width over the heads unless the file says
    /// (Kimi K3.1's heads are wider), and the heads of keys and values,
    /// fewer than those of queries in some files (EXAONE 4.5).
    pub head_dim: usize,
    pub kv_heads: usize,
    pub eps: f32,
    pub blocks: Vec<Block>,
    /// The norms before the first block and after the last, where there
    /// are ones (`pre_ln`, `post_ln`).
    pub pre_norm: Option<Norm>,
    pub post_norm: Option<Norm>,
    pub activation: Activation,
    /// Whether the norms are RMS norms rather than LayerNorm.
    pub rms: bool,
    /// The multiplier on the scores, where it is not one over the root of a
    /// head's width (Gemma 4's is one).
    pub score_scale: Option<f32>,
    /// Whether each head's values are RMS-normalized, without gains, before
    /// attention (Gemma 4).
    pub value_norm: bool,
    /// The limit of a gated SiLU network's gate, from above, and of what it
    /// multiplies, either way, where there is one (GLM-5.3-Flash's
    /// `swiglu_limit`, ggml's `swiglu_clamp`).
    pub swiglu_clamp: Option<f32>,
    /// Where a block's two norms are.
    pub norms: Norms,
    /// The blocks on a graphics card.
    card: Mutex<Card>,
}

/// What the two norms of a block are of: one for attention, and one for the
/// network.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Norms {
    /// What they read.
    Inputs,
    /// What they put out, before it is added to the rows (CogVLM's EVA2-CLIP).
    Outputs,
    /// The rows with what they put out added (HuBERT), as the first
    /// transformers had them.
    Sums,
}

/// What a forward pass is given besides the rows.
#[derive(Clone, Default)]
pub(crate) struct Pass<'a> {
    /// Rotary positions of the rows, and the angle of each pair for each
    /// position: rows of `(cos, sin)` pairs, `head_dim` floats a row, which
    /// queries and keys are turned by before attention (Qwen's 2D rope).
    pub rope: Option<&'a [f32]>,
    /// The windows that rows attend within, in blocks that do not see the
    /// whole image (Qwen2.5-VL), and which blocks see it whole.
    pub windows: Option<(&'a [Range<usize>], &'a [bool])>,
    /// Called with the rows after the blocks whose outputs are wanted
    /// (Qwen3-VL's deepstack), by the block's number.
    pub taps: &'a [usize],
    /// The parts of a head that rotate apart, each in NEOX's layout: one
    /// for the whole head (Qwen), two for its halves (Gemma 4, where the
    /// first turns by the column and the second by the line). Zero is one.
    pub rope_parts: usize,
    /// The dimensions of each head that turn, where not all of them: the
    /// rope then gives the angles of the span's pairs, its width a row, and
    /// the span splits into the parts. MiniMax-M3 turns the line's and the
    /// column's, after time's.
    pub rope_span: Option<Range<usize>>,
    /// Whether the two numbers that turn together are next to each other,
    /// in GPT-J's layout, rather than half a part apart (Pixtral). The rope
    /// then gives the angles of a head's pairs in turn, and the parts do not
    /// matter.
    pub rope_pairs: bool,
    /// What to add to each query's scores before the softmax, where it is
    /// given ([`attend_biased`]): DeepSeek-OCR 2's mask, which lets its
    /// queries see only the queries before them.
    pub bias: Option<Bias<'a>>,
    /// The blocks to run, where not all of them: MiniCPM-V 4.6 merges its
    /// rows between two runs. The norm before the blocks comes with the
    /// first, and the norm after them with the last.
    pub blocks: Option<Range<usize>>,
    /// Whether the two numbers of a pair turn by angles of their own
    /// (Mage-VL): the first half of a head pairs with the second, and the
    /// rope gives the cos and sin of the first's angle and then of the
    /// second's for each pair, twice a head's width a row.
    pub rope_split: bool,
    /// How far each row sees in the blocks marked, which attend within a
    /// band of rows rather than the whole image (MiMo-V2.5's windowed
    /// blocks): no more than this many rows before it and after it. Fish
    /// Realtime's rows see none after them.
    pub band: Option<((usize, usize), &'a [bool])>,
}

impl Vit {
    /// Binds the blocks under `v.blk.` of a file with `layers` blocks of
    /// `width`, `n_ff` wide networks and `heads` heads.
    pub fn bind(
        projector: &Projector,
        layers: usize,
        width: usize,
        n_ff: usize,
        heads: usize,
        eps: f32,
        activation: Activation,
    ) -> Result<Vit> {
        Vit::bind_in(projector, "v", layers, width, n_ff, heads, eps, activation)
    }

    /// [`bind`](Self::bind) for the blocks under `{prefix}.blk.`: `a` for
    /// the encoders of sounds that are built the same way.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_in(
        projector: &Projector,
        prefix: &str,
        layers: usize,
        width: usize,
        n_ff: usize,
        heads: usize,
        eps: f32,
        activation: Activation,
    ) -> Result<Vit> {
        let file = projector.gguf();
        // Sound encoders' blocks are under `a`, some under more (`a.spk`).
        let kind = match prefix == "a" || prefix.starts_with("a.") {
            true => "audio",
            false => "vision",
        };
        let kv_heads = file
            .get_usize(&format!("clip.{kind}.attention.head_count_kv"))
            .filter(|&count| count > 0)
            .unwrap_or(heads);
        // Without the key, the width of a head is the width over the heads,
        // or where the fused map of the first block says otherwise, what it
        // says, as llama.cpp reads MiMo-V2.5's heads of 64 in rows of 1,280.
        let fused = file
            .tensor(&format!("{prefix}.blk.0.attn_qkv.weight"))
            .map(|tensor| tensor.rows());
        let head_dim = match file.get_usize(&format!("clip.{kind}.attention.head_dim")) {
            Some(dim) if dim > 0 => dim,
            _ => match fused {
                Some(rows) if heads > 0 && rows % (heads + 2 * kv_heads) == 0 => {
                    rows / (heads + 2 * kv_heads)
                }
                _ if heads == 0 || width % heads != 0 => {
                    return Err(Error::format("the encoder's heads do not divide its width"));
                }
                _ => width / heads,
            },
        };
        if heads == 0 || heads % kv_heads != 0 {
            return Err(Error::format(
                "the heads of keys do not divide those of queries",
            ));
        }
        // The widths of the queries, and of the keys and the values.
        let (inner, kv_inner) = (heads * head_dim, kv_heads * head_dim);
        let mut blocks = Vec::with_capacity(layers);
        for index in 0..layers {
            let name = |part: &str| format!("{prefix}.blk.{index}.{part}");
            // The width of the block's network, from its tensors, as
            // llama.cpp takes them: Qwen2.5-Omni's files say 1280 for 3420.
            let up = file.tensor(&name("ffn_up.weight"));
            let n_ff = match (file.tensor(&name("ffn_gate.weight")), up) {
                (Some(gate), _) => gate.rows(),
                (None, Some(up)) if up.cols() == width => up.rows(),
                (None, Some(up)) if up.rows() == width => up.cols(),
                _ => n_ff,
            };
            let (q, k, v) = match file.tensor(&name("attn_qkv.weight")) {
                Some(_) => {
                    let qkv = projector.linear(&name("attn_qkv"), inner + 2 * kv_inner, width)?;
                    (
                        qkv.part(0, inner),
                        qkv.part(inner, kv_inner),
                        qkv.part(inner + kv_inner, kv_inner),
                    )
                }
                None => (
                    projector.linear(&name("attn_q"), inner, width)?,
                    projector.linear(&name("attn_k"), kv_inner, width)?,
                    projector.linear(&name("attn_v"), kv_inner, width)?,
                ),
            };
            // Some files name the two maps of the network the wrong way
            // round, as llama.cpp notes. The first one reads the width.
            let (mut up_name, mut down_name) = (name("ffn_up"), name("ffn_down"));
            let down = file.tensor(&format!("{down_name}.weight"));
            if down.is_some_and(|tensor| tensor.cols() == width && tensor.rows() == n_ff) {
                std::mem::swap(&mut up_name, &mut down_name);
            }
            let network = match file.tensor(&name("ffn_gate_exps.weight")) {
                Some(tensor) => {
                    let Some([_, n_ff, count]) = tensor.shape() else {
                        return Err(Error::format("the experts are not a stack of maps"));
                    };
                    let used = file
                        .get_usize(&format!("clip.{kind}.expert_used_count"))
                        .filter(|&used| (1..=count).contains(&used))
                        .ok_or_else(|| Error::format("the experts used are out of range"))?;
                    let stack = |part: &str, rows: usize, cols: usize| -> Result<Linear> {
                        let matrix = crate::model::stacked(file, &name(part), count, rows, cols)?;
                        Ok(Linear {
                            matrix,
                            first_row: 0,
                            rows: rows * count,
                            bias: None,
                        })
                    };
                    let bias = match file.tensor(&name("exp_probs_b.weight")) {
                        Some(_) => Some(projector.vector(&name("exp_probs_b.weight"), count)?),
                        None => None,
                    };
                    Network::Experts(Box::new(Experts {
                        router: projector.linear(&name("ffn_gate_inp"), count, width)?,
                        bias,
                        gate: stack("ffn_gate_exps.weight", n_ff, width)?,
                        up: stack("ffn_up_exps.weight", n_ff, width)?,
                        down: stack("ffn_down_exps.weight", width, n_ff)?,
                        count,
                        used,
                        n_ff,
                    }))
                }
                None => Network::Dense {
                    up: projector.linear(&up_name, n_ff, width)?,
                    gate: match file.tensor(&name("ffn_gate.weight")) {
                        Some(_) => Some(projector.linear(&name("ffn_gate"), n_ff, width)?),
                        None => None,
                    },
                    down: projector.linear(&down_name, width, n_ff)?,
                },
            };
            let optional_norm = |part: &str| -> Result<Option<Norm>> {
                match file.tensor(&name(&format!("{part}.weight"))) {
                    Some(tensor) => Ok(Some(projector.norm(&name(part), tensor.cols())?)),
                    None => Ok(None),
                }
            };
            let optional_vector = |part: &str| -> Result<Option<Vec<f32>>> {
                let part = name(part);
                match file.tensor(&part) {
                    Some(_) => Ok(Some(projector.vector(&part, width)?)),
                    None => Ok(None),
                }
            };
            let maps = [
                name("attn_q"),
                name("attn_k"),
                name("attn_v"),
                name("attn_out"),
                up_name.clone(),
                name("ffn_gate"),
                down_name.clone(),
            ];
            let extras = Extras {
                q_norm: optional_norm("attn_q_norm")?,
                k_norm: optional_norm("attn_k_norm")?,
                attn_post_norm: optional_norm("attn_post_norm")?,
                ffn_post_norm: optional_norm("ffn_post_norm")?,
                ls1: optional_vector("ls1.weight")?,
                ls2: optional_vector("ls2.weight")?,
                ls_out: optional_vector("out_scale.weight")?,
                clamps: maps.map(|map| clamp_of(projector, &map)),
                first_bias: match file.tensor(&name("attn_sinks")) {
                    Some(_) => Some(projector.vector(&name("attn_sinks"), heads)?),
                    None => None,
                },
            };
            blocks.push(Block {
                norm1: projector.norm(&name("ln1"), width)?,
                norm2: projector.norm(&name("ln2"), width)?,
                q,
                k,
                v,
                out: projector.linear(&name("attn_out"), width, inner)?,
                network,
                extras,
            });
        }
        let optional_norm = |name: &str| -> Result<Option<Norm>> {
            match file.tensor(&format!("{prefix}.{name}.weight")) {
                Some(_) => Ok(Some(projector.norm(&format!("{prefix}.{name}"), width)?)),
                None => Ok(None),
            }
        };
        Ok(Vit {
            width,
            heads,
            head_dim,
            kv_heads,
            eps,
            blocks,
            pre_norm: optional_norm("pre_ln")?,
            post_norm: optional_norm("post_ln")?,
            activation,
            rms: false,
            score_scale: None,
            value_norm: false,
            swiglu_clamp: None,
            norms: Norms::Inputs,
            card: Mutex::default(),
        })
    }

    /// Runs the blocks over `x`, rows of `width`, in place, and the norm
    /// after them where there is one. `tap` is called with the rows after
    /// each block that `pass.taps` names.
    pub fn run(
        &self,
        projector: &Projector,
        x: &mut [f32],
        pass: &Pass<'_>,
        mut tap: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        let range = pass.blocks.clone().unwrap_or(0..self.blocks.len());
        if range.start == 0 {
            self.normalize_first(projector, x);
        }
        self.run_rest(projector, x, pass, range, &mut tap)
    }

    /// The norm before the first block, where there is one.
    fn normalize_first(&self, projector: &Projector, x: &mut [f32]) {
        if let Some(norm) = &self.pre_norm {
            let input = x.to_vec();
            self.norm(projector, &input, norm, x);
        }
    }

    /// Runs blocks `range`, and what follows the last one.
    fn run_rest(
        &self,
        projector: &Projector,
        x: &mut [f32],
        pass: &Pass<'_>,
        range: Range<usize>,
        tap: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        // The CPU goes on where a card did not do all of them.
        let next = self.run_on_card(projector, x, pass, range.clone(), tap)?;
        if next < range.end {
            self.run_blocks(projector, x, pass, next..range.end, tap)?;
        }
        if let Some(norm) = self
            .post_norm
            .as_ref()
            .filter(|_| range.end == self.blocks.len())
        {
            let input = x.to_vec();
            self.norm(projector, &input, norm, x);
        }
        Ok(())
    }

    /// What the scores of attention are multiplied by.
    fn score_scale(&self) -> f32 {
        let usual = 1.0 / (self.head_dim as f32).sqrt();
        self.score_scale.unwrap_or(usual)
    }

    /// Runs blocks `range` on the CPU.
    fn run_blocks(
        &self,
        projector: &Projector,
        x: &mut [f32],
        pass: &Pass<'_>,
        range: Range<usize>,
        tap: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        let d = self.width;
        let n = x.len() / d;
        let head_dim = self.head_dim;
        let (inner, kv_inner) = (self.heads * head_dim, self.kv_heads * head_dim);
        let mut h = vec![0.0f32; x.len()];
        let (mut q, mut k, mut v) = (
            vec![0.0; n * inner],
            vec![0.0; n * kv_inner],
            vec![0.0; n * kv_inner],
        );
        let mut attended = vec![0.0f32; n * inner];
        let mut wide = Wide::default();
        // The window of blocks that see the whole image.
        let whole_image = 0..n;
        let scale = self.score_scale();
        for (index, block) in self
            .blocks
            .iter()
            .enumerate()
            .skip(range.start)
            .take(range.len())
        {
            let extras = &block.extras;
            match self.norms {
                Norms::Inputs => self.norm(projector, x, &block.norm1, &mut h),
                _ => h.copy_from_slice(x),
            }
            if [Q, K, V].iter().all(|&at| extras.clamps[at].is_none()) {
                multiply(
                    projector,
                    &h,
                    d,
                    &mut [(&block.q, &mut q), (&block.k, &mut k), (&block.v, &mut v)],
                );
            } else {
                let maps = [
                    (&block.q, Q, &mut q),
                    (&block.k, K, &mut k),
                    (&block.v, V, &mut v),
                ];
                for (map, at, out) in maps {
                    clamped(projector, &h, d, map, extras.clamps[at], out);
                }
            }
            for (rows, norm) in [(&mut q, &extras.q_norm), (&mut k, &extras.k_norm)] {
                if let Some(norm) = norm {
                    let input = rows.clone();
                    self.norm(projector, &input, norm, rows);
                }
            }
            if let Some(rope) = pass.rope {
                let turning = rope.len() / n;
                for rows in [&mut q, &mut k] {
                    let width = rows.len() / n;
                    in_pieces(projector, rows, TURNED * width, &|index, rows| {
                        let count = rows.len() / width;
                        let rope = &rope[index * TURNED * turning..][..count * turning];
                        if pass.rope_split {
                            rotate_split(rows, rope, head_dim);
                        } else if pass.rope_pairs {
                            rotate_pairs(rows, rope, head_dim);
                        } else {
                            let span = pass.rope_span.clone().unwrap_or(0..head_dim);
                            rotate_rows(rows, rope, head_dim, span, pass.rope_parts.max(1));
                        }
                    });
                }
            }
            if self.value_norm {
                rms_norm_rows(projector, &mut v, head_dim, None, self.eps);
            }
            let all = std::slice::from_ref(&whole_image);
            let windows: &[Range<usize>] = match pass.windows {
                Some((windows, whole)) if !whole[index] => windows,
                _ => all,
            };
            let first_bias = extras.first_bias.as_deref();
            match pass.band.filter(|(_, banded)| banded[index]) {
                Some((reach, _)) => {
                    // The first row's bias, where a query sees that row.
                    let near = |head: usize, _: usize, key: usize, scores: &mut [f32]| {
                        if let (Some(first), 0) = (first_bias, key) {
                            scores[0] += first[head];
                        }
                    };
                    attend_band(
                        projector,
                        &q,
                        &k,
                        &v,
                        (self.heads, n),
                        reach,
                        scale,
                        Some(&near),
                        &mut attended,
                    );
                }
                None => {
                    // The first row's bias, where there is one, joins any
                    // other.
                    let both = |head: usize, window: usize, row: usize, scores: &mut [f32]| {
                        if let Some(bias) = pass.bias {
                            bias(head, window, row, scores);
                        }
                        if let (Some(first), 0) = (first_bias, window) {
                            scores[0] += first[head];
                        }
                    };
                    let bias: Option<Bias<'_>> = match first_bias {
                        Some(_) => Some(&both),
                        None => pass.bias,
                    };
                    attend_biased(
                        projector,
                        &q,
                        &k,
                        &v,
                        self.heads,
                        windows,
                        scale,
                        bias,
                        &mut attended,
                    );
                }
            }
            clamped(
                projector,
                &attended,
                inner,
                &block.out,
                extras.clamps[OUT],
                &mut h,
            );
            if let Some(scales) = &extras.ls1 {
                scale_rows(projector, &mut h, scales);
            }
            if let Some(norm) = &extras.attn_post_norm {
                let input = h.clone();
                self.norm(projector, &input, norm, &mut h);
            }
            if self.norms == Norms::Outputs {
                let input = h.clone();
                self.norm(projector, &input, &block.norm1, &mut h);
            }
            add_all(projector, x, &h);
            if self.norms == Norms::Sums {
                h.copy_from_slice(x);
                self.norm(projector, &h, &block.norm1, x);
            }
            match self.norms {
                Norms::Inputs => self.norm(projector, x, &block.norm2, &mut h),
                _ => h.copy_from_slice(x),
            }
            self.network(projector, block, &mut h, &mut wide);
            if self.norms == Norms::Outputs {
                let input = h.clone();
                self.norm(projector, &input, &block.norm2, &mut h);
            }
            if let Some(norm) = &extras.ffn_post_norm {
                let input = h.clone();
                self.norm(projector, &input, norm, &mut h);
            }
            if let Some(scales) = &extras.ls2 {
                scale_rows(projector, &mut h, scales);
            }
            add_all(projector, x, &h);
            if self.norms == Norms::Sums {
                h.copy_from_slice(x);
                self.norm(projector, &h, &block.norm2, x);
            }
            if let Some(scales) = &extras.ls_out {
                scale_rows(projector, x, scales);
            }
            if pass.taps.contains(&index) {
                tap(index, x)?;
            }
        }
        Ok(())
    }

    /// The norm of the blocks, of each row of `x` into `out`.
    fn norm(&self, projector: &Projector, x: &[f32], norm: &Norm, out: &mut [f32]) {
        match self.rms {
            true => {
                let d = norm.gain.len();
                let len = whole_rows(d);
                in_pieces(projector, out, len, &|index, rows| {
                    rows.copy_from_slice(&x[index * len..][..rows.len()]);
                    for row in rows.chunks_mut(d) {
                        rms_norm(row, &norm.gain, self.eps);
                        if !norm.bias.is_empty() {
                            add(row, &norm.bias);
                        }
                    }
                });
            }
            false => layer_norm_rows(projector, x, norm, self.eps, out),
        }
    }

    /// The network of a block on the normalized rows `h`, in place, of many
    /// [`NETWORK_ROWS`] at a time so that its wide middle stays small. With a
    /// gate, the activation of the gate times the up projection, as
    /// llama.cpp's `build_ffn` does. Without, the activation of the up
    /// projection alone. `wide` keeps that middle for the next block.
    fn network(&self, projector: &Projector, block: &Block, h: &mut [f32], wide: &mut Wide) {
        let (up_map, gate_map, down_map) = match &block.network {
            Network::Dense { up, gate, down } => (up, gate, down),
            Network::Experts(experts) => return self.experts(projector, experts, h),
        };
        let (d, n_ff) = (self.width, up_map.rows);
        let rows = match h.len() / d {
            few if few <= WHOLE_ROWS => few,
            _ => NETWORK_ROWS,
        };
        let kernels = projector.kernels();
        let Wide { up, gate } = wide;
        up.resize(rows * n_ff, 0.0);
        gate.resize(if gate_map.is_some() { rows * n_ff } else { 0 }, 0.0);
        for chunk in h.chunks_mut(rows * d) {
            let count = chunk.len() / d;
            let up = &mut up[..count * n_ff];
            // What the activation is taken of, and what it is multiplied by.
            let clamps = &block.extras.clamps;
            let (active, by): (&mut [f32], Option<&[f32]>) = match gate_map {
                Some(gate_map) if clamps[UP].is_none() && clamps[GATE].is_none() => {
                    let gate = &mut gate[..count * n_ff];
                    multiply(
                        projector,
                        chunk,
                        d,
                        &mut [(gate_map, &mut *gate), (up_map, &mut *up)],
                    );
                    (gate, Some(up))
                }
                Some(gate_map) => {
                    let gate = &mut gate[..count * n_ff];
                    clamped(projector, chunk, d, gate_map, clamps[GATE], gate);
                    clamped(projector, chunk, d, up_map, clamps[UP], up);
                    (gate, Some(up))
                }
                None => {
                    clamped(projector, chunk, d, up_map, clamps[UP], up);
                    (up, None)
                }
            };
            let (activation, limit) = (self.activation, self.swiglu_clamp);
            in_pieces(projector, active, PIECE, &|index, piece| {
                let by = by.map(|by| &by[index * PIECE..][..piece.len()]);
                match (by, activation, limit) {
                    (Some(by), Activation::Silu, Some(limit)) => {
                        silu_within(kernels, piece, by, limit);
                    }
                    (Some(by), ..) => activation.gate(kernels, piece, by),
                    (None, ..) => activation.apply(kernels, piece),
                }
            });
            let out = match gate_map {
                Some(_) => &gate[..count * n_ff],
                None => &up[..count * n_ff],
            };
            clamped(projector, out, n_ff, down_map, clamps[DOWN], chunk);
        }
    }

    /// The experts of a block on the normalized rows `h`, in place. Each
    /// expert takes the rows that chose it together, so that its maps meet
    /// many rows at once, and adds its weighted output to theirs.
    fn experts(&self, projector: &Projector, experts: &Experts, h: &mut [f32]) {
        let (d, count, n_ff) = (self.width, experts.count, experts.n_ff);
        let n = h.len() / d;
        let mut scores = vec![0.0f32; n * count];
        multiply(projector, h, d, &mut [(&experts.router, &mut scores)]);
        scores
            .iter_mut()
            .for_each(|score| *score = 1.0 / (1.0 + (-*score).exp()));
        // The rows each expert takes, and the weight of its output in each.
        let mut chosen: Vec<Vec<(usize, f32)>> = vec![Vec::new(); count];
        let mut order: Vec<usize> = Vec::with_capacity(count);
        for (row, scores) in scores.chunks(count).enumerate() {
            let steer = |e: usize| scores[e] + experts.bias.as_ref().map_or(0.0, |bias| bias[e]);
            order.clear();
            order.extend(0..count);
            order.sort_by(|&a, &b| steer(b).total_cmp(&steer(a)));
            let picked = &order[..experts.used];
            let total: f32 = picked.iter().map(|&e| scores[e]).sum();
            for &e in picked {
                chosen[e].push((row, scores[e] / total));
            }
        }
        let kernels = projector.kernels();
        let mut out = vec![0.0f32; n * d];
        for (e, rows) in chosen.iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let m = rows.len();
            let mut x = Vec::with_capacity(m * d);
            for &(row, _) in rows {
                x.extend_from_slice(&h[row * d..(row + 1) * d]);
            }
            let (gate_map, up_map) = (
                experts.gate.part(e * n_ff, n_ff),
                experts.up.part(e * n_ff, n_ff),
            );
            let mut gate = vec![0.0f32; m * n_ff];
            let mut up = vec![0.0f32; m * n_ff];
            multiply(
                projector,
                &x,
                d,
                &mut [(&gate_map, &mut gate), (&up_map, &mut up)],
            );
            for (gate, up) in gate.chunks_mut(n_ff).zip(up.chunks(n_ff)) {
                kernels.silu_mul(gate, up);
            }
            drop(up);
            let mut y = vec![0.0f32; m * d];
            multiply(
                projector,
                &gate,
                n_ff,
                &mut [(&experts.down.part(e * d, d), &mut y)],
            );
            for (&(row, weight), y) in rows.iter().zip(y.chunks(d)) {
                let out = &mut out[row * d..(row + 1) * d];
                out.iter_mut()
                    .zip(y)
                    .for_each(|(out, &y)| *out += weight * y);
            }
        }
        h.copy_from_slice(&out);
    }
}

/// The product of the rows of `x` with `map`, clamped where the map has
/// limits.
fn clamped(
    projector: &Projector,
    x: &[f32],
    cols: usize,
    map: &Linear,
    clamp: Option<Clamp>,
    out: &mut [f32],
) {
    match clamp {
        None => multiply(projector, x, cols, &mut [(map, out)]),
        Some(clamp) => {
            let input = clamp.input(projector, x);
            multiply(projector, &input, cols, &mut [(map, &mut *out)]);
            clamp.output(projector, out);
        }
    }
}

/// Multiplies the rows of `x`, `cols` wide, by each map of `targets`, with
/// the matrix multiply of `gemm.rs`. It turns quantized weights into floats
/// as it packs them, so the rows meet every map as floats, or as numbers of
/// 16 bits where those are faster. The engine's multiply would round the
/// rows to 8 bits for quantized weights, as llama.cpp does, which leaves
/// rows of most encoders far from what floats give
/// ([`Projector::multiply_in`]). A few rows of a matrix of floats go to the
/// engine, which keeps them as floats and needs no packing. Large products go to
/// the graphics card of the encoder, if it has one.
pub(crate) fn multiply(
    projector: &Projector,
    x: &[f32],
    cols: usize,
    targets: &mut [(&Linear, &mut [f32])],
) {
    let n = x.len() / cols;
    let floats = targets
        .iter()
        .all(|(linear, _)| gemm::takes(linear.matrix.ty));
    if n < GEMM_FROM && floats {
        return projector.multiply(x, cols, targets);
    }
    multiply_in(projector, projector.gguf().mapping(), x, cols, targets);
}

/// The same for any number of rows, and by maps whose rows are in `map`.
pub(crate) fn multiply_in(
    projector: &Projector,
    map: &Mapping,
    x: &[f32],
    cols: usize,
    targets: &mut [(&Linear, &mut [f32])],
) {
    if projector.multiply_on_card(map, (x, cols), targets) {
        return;
    }
    for (linear, out) in targets.iter_mut() {
        gemm::multiply(projector, map, x, cols, linear, out);
    }
}

/// Floats a thread takes at a time where each is changed by itself. Fewer
/// are not worth waking a thread for.
const PIECE: usize = 16 * 1024;

/// Rows whose heads a thread turns at a time.
const TURNED: usize = 32;

/// As many whole rows of `width` as make a [`PIECE`], in floats.
fn whole_rows(width: usize) -> usize {
    (PIECE / width.max(1)).max(1) * width.max(1)
}

/// Calls `each` with the pieces of `x`, `len` floats long but for the last,
/// and the number of each, on the projector's threads.
pub(crate) fn in_pieces(
    projector: &Projector,
    x: &mut [f32],
    len: usize,
    each: &(dyn Fn(usize, &mut [f32]) + Sync),
) {
    let (total, len) = (x.len(), len.max(1));
    let at = super::SharedOut(x.as_mut_ptr());
    projector.pool().ranges(total, len, &|range: Range<usize>| {
        // SAFETY: the ranges are disjoint and lie inside `x`.
        let piece = unsafe { at.slice(range.start, range.len()) };
        each(range.start / len, piece);
    });
}

/// The activation of every value of `x`, on the projector's threads.
pub(crate) fn activate(projector: &Projector, activation: Activation, x: &mut [f32]) {
    let kernels = projector.kernels();
    in_pieces(projector, x, PIECE, &|_, piece| {
        activation.apply(kernels, piece)
    });
}

/// The activation of every value of `x`, times that of `by`, on the
/// projector's threads: the middle of a gated network.
pub(crate) fn gate(projector: &Projector, activation: Activation, x: &mut [f32], by: &[f32]) {
    let kernels = projector.kernels();
    in_pieces(projector, x, PIECE, &|index, piece| {
        let by = &by[index * PIECE..][..piece.len()];
        activation.gate(kernels, piece, by);
    });
}

/// [`gate`] with SiLU, both sides kept within `limit` where there is one.
pub(crate) fn gate_within(projector: &Projector, limit: Option<f32>, x: &mut [f32], by: &[f32]) {
    let Some(limit) = limit else {
        return gate(projector, Activation::Silu, x, by);
    };
    in_pieces(projector, x, PIECE, &|index, piece| {
        let by = &by[index * PIECE..][..piece.len()];
        silu_within(projector.kernels(), piece, by, limit);
    });
}

/// The gated linear unit of rows of `2 * width`: the first half of each
/// times the sigmoid of the second.
pub(crate) fn glu(projector: &Projector, x: &[f32], width: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len() / 2];
    let len = whole_rows(width);
    in_pieces(projector, &mut out, len, &|index, rows| {
        let x = &x[2 * index * len..];
        for (out, row) in rows.chunks_mut(width).zip(x.chunks(2 * width)) {
            let (values, gates) = row.split_at(width);
            for ((out, value), gate) in out.iter_mut().zip(values).zip(gates) {
                *out = value / (1.0 + exp_approx(-gate));
            }
        }
    });
    out
}

/// `x += y`.
pub(crate) fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

/// `x += y` for many rows, on the projector's threads.
pub(crate) fn add_all(projector: &Projector, x: &mut [f32], y: &[f32]) {
    in_pieces(projector, x, PIECE, &|index, piece| {
        add(piece, &y[index * PIECE..]);
    });
}

/// `x += by * y` for many rows, on the projector's threads.
pub(crate) fn add_scaled(projector: &Projector, x: &mut [f32], y: &[f32], by: f32) {
    in_pieces(projector, x, PIECE, &|index, piece| {
        let y = &y[index * PIECE..];
        piece.iter_mut().zip(y).for_each(|(x, y)| *x += by * y);
    });
}

/// The sum of `f` of every value of `x` in double precision, eight sums
/// side by side, which the compiler turns into vectors.
#[inline(always)]
fn sum_of(x: &[f32], f: impl Fn(f64) -> f64) -> f64 {
    let mut sums = [0.0f64; 8];
    let mut eights = x.chunks_exact(8);
    for eight in &mut eights {
        for (sum, &value) in sums.iter_mut().zip(eight) {
            *sum += f(f64::from(value));
        }
    }
    let rest = eights.remainder().iter().map(|&value| f(f64::from(value)));
    sums.iter().sum::<f64>() + rest.sum::<f64>()
}

/// LayerNorm of each row of `x` into `out`, with what was learned. The sums
/// are in double precision.
pub(crate) fn layer_norm_rows(
    projector: &Projector,
    x: &[f32],
    norm: &Norm,
    eps: f32,
    out: &mut [f32],
) {
    let d = norm.gain.len();
    if d == 0 {
        // No gains, no norm.
        out.copy_from_slice(x);
        return;
    }
    let rows = x.len() / d;
    let out_at = super::SharedOut(out.as_mut_ptr());
    projector.pool().ranges(rows, 64, &|range: Range<usize>| {
        for row in range {
            let input = &x[row * d..(row + 1) * d];
            // SAFETY: each row is written by one thread, inside `out`.
            let output = unsafe { out_at.slice(row * d, d) };
            layer_norm(input, norm, eps, output);
        }
    });
}

/// LayerNorm of one row: `(x - mean) / sqrt(variance + eps)`, times the
/// gains, plus the biases.
pub(crate) fn layer_norm(x: &[f32], norm: &Norm, eps: f32, out: &mut [f32]) {
    let n = x.len() as f64;
    let mean = sum_of(x, |value| value) / n;
    let variance = sum_of(x, |value| (value - mean) * (value - mean)) / n;
    let scale = 1.0 / (variance + f64::from(eps)).sqrt();
    for (out, &value) in out.iter_mut().zip(x) {
        *out = ((f64::from(value) - mean) * scale) as f32;
    }
    out.iter_mut()
        .zip(&norm.gain)
        .for_each(|(v, gain)| *v *= gain);
    add(out, &norm.bias);
}

/// RMS norm of one row, times the gains.
pub(crate) fn rms_norm(x: &mut [f32], gain: &[f32], eps: f32) {
    let scale = rms_scale(x, eps);
    for (value, gain) in x.iter_mut().zip(gain) {
        *value *= scale * gain;
    }
}

/// What brings a row to a mean square of one.
fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let mean = sum_of(x, |value| value * value) / x.len() as f64;
    (1.0 / (mean + f64::from(eps)).sqrt()) as f32
}

/// RMS norm of each row of `x`, `width` wide, in place and times the gains
/// where there are some, on the projector's threads.
pub(crate) fn rms_norm_rows(
    projector: &Projector,
    x: &mut [f32],
    width: usize,
    gains: Option<&[f32]>,
    eps: f32,
) {
    in_pieces(projector, x, whole_rows(width), &|_, rows| {
        for row in rows.chunks_mut(width) {
            match gains {
                Some(gains) => rms_norm(row, gains, eps),
                None => rms_norm_plain(row, eps),
            }
        }
    });
}

/// Turns the dimensions `span` of each head of each row of `rows` by its
/// row's angles, `span`'s width of them: NEOX's layout, the first half of
/// each of the span's `parts` paired with its second.
fn rotate_rows(rows: &mut [f32], rope: &[f32], head_dim: usize, span: Range<usize>, parts: usize) {
    let turning = span.len();
    let n = rope.len() / turning;
    let width = rows.len() / n;
    let part = turning / parts;
    let half = part / 2;
    for (row, angles) in rows.chunks_mut(width).zip(rope.chunks(turning)) {
        for head in row.chunks_mut(head_dim) {
            // Each part's first half pairs with its second, by the angles of
            // the part's pairs in turn.
            let head = &mut head[span.clone()];
            for (piece, angles) in head.chunks_mut(part).zip(angles.chunks(part)) {
                let (low, high) = piece.split_at_mut(half);
                for ((a, b), angle) in low.iter_mut().zip(high).zip(angles.chunks(2)) {
                    let (x0, x1) = (*a, *b);
                    *a = x0 * angle[0] - x1 * angle[1];
                    *b = x0 * angle[1] + x1 * angle[0];
                }
            }
        }
    }
}

/// The `(cos, sin)` of each pair of a head of `head_dim` for places `0..n`
/// of a line, rows of `head_dim` floats, at `base`: pair `i` turns by the
/// place times `base^(-2i / head_dim)`. In double precision, then rounded.
pub(crate) fn line_angles(n: usize, head_dim: usize, base: f64) -> Vec<f32> {
    let pairs = head_dim / 2;
    let mut out = Vec::with_capacity(n * head_dim);
    for place in 0..n {
        for pair in 0..pairs {
            let angle = place as f64 * base.powf(-2.0 * pair as f64 / head_dim as f64);
            let (sin, cos) = angle.sin_cos();
            out.push(cos as f32);
            out.push(sin as f32);
        }
    }
    out
}

/// Turns every head of the rows of `rows`, `width` wide, by the angles of
/// their row in `rope`, a cosine and a sine for each pair, in NEOX's layout:
/// the first half of a head pairs with its second. Where the rope has fewer
/// rows it starts over. On the projector's threads.
pub(crate) fn rotate(
    projector: &Projector,
    rows: &mut [f32],
    width: usize,
    rope: &[f32],
    head_dim: usize,
) {
    let places = rope.len() / head_dim;
    in_pieces(projector, rows, TURNED * width, &|index, rows| {
        for (row, values) in rows.chunks_mut(width).enumerate() {
            let place = (index * TURNED + row) % places;
            let angles = &rope[place * head_dim..][..head_dim];
            rotate_rows(values, angles, head_dim, 0..head_dim, 1);
        }
    });
}

/// Turns each head of each row with two angles a pair: the first half of a
/// head pairs with the second, and each of the two numbers takes the turn
/// of its own angle. Mage-VL's rope does this, as its interleaved rotation
/// meets a table of angles laid out for halves.
fn rotate_split(rows: &mut [f32], rope: &[f32], head_dim: usize) {
    let n = rope.len() / (2 * head_dim);
    let width = rows.len() / n;
    let half = head_dim / 2;
    for (row, angles) in rows.chunks_mut(width).zip(rope.chunks(2 * head_dim)) {
        for head in row.chunks_mut(head_dim) {
            let (low, high) = head.split_at_mut(half);
            for ((a, b), angle) in low.iter_mut().zip(high).zip(angles.chunks(4)) {
                let (x0, x1) = (*a, *b);
                *a = x0 * angle[0] - x1 * angle[1];
                *b = x0 * angle[3] + x1 * angle[2];
            }
        }
    }
}

/// [`rotate_rows`] for heads whose pairs are next to each other: the angles
/// of each row are those of a head's pairs in turn.
fn rotate_pairs(rows: &mut [f32], rope: &[f32], head_dim: usize) {
    let n = rope.len() / head_dim;
    let width = rows.len() / n;
    for (row, angles) in rows.chunks_mut(width).zip(rope.chunks(head_dim)) {
        for head in row.chunks_mut(head_dim) {
            for (pair, angle) in head.chunks_exact_mut(2).zip(angles.chunks(2)) {
                let (x0, x1) = (pair[0], pair[1]);
                pair[0] = x0 * angle[0] - x1 * angle[1];
                pair[1] = x0 * angle[1] + x1 * angle[0];
            }
        }
    }
}

/// RMS norm of one row without gains.
fn rms_norm_plain(x: &mut [f32], eps: f32) {
    let scale = rms_scale(x, eps);
    x.iter_mut().for_each(|value| *value *= scale);
}

/// Each row of `x` times `scales`, element by element.
pub(crate) fn scale_rows(projector: &Projector, x: &mut [f32], scales: &[f32]) {
    in_pieces(projector, x, whole_rows(scales.len()), &|_, rows| {
        for row in rows.chunks_mut(scales.len()) {
            row.iter_mut()
                .zip(scales)
                .for_each(|(value, scale)| *value *= scale);
        }
    });
}

/// The clamps of the map `{name}.weight`, from the scalars beside it where
/// the file has them, the missing ones as wide as floats go.
pub(crate) fn clamp_of(projector: &Projector, name: &str) -> Option<Clamp> {
    let file = projector.gguf();
    let scalar = |part: &str, default: f32| {
        let key = format!("{name}.{part}");
        match file.tensor(&key) {
            Some(_) => projector
                .vector(&key, 1)
                .map_or(default, |values| values[0]),
            None => default,
        }
    };
    let any = ["input_min", "input_max", "output_min", "output_max"]
        .iter()
        .any(|part| file.tensor(&format!("{name}.{part}")).is_some());
    any.then(|| Clamp {
        input: (scalar("input_min", f32::MIN), scalar("input_max", f32::MAX)),
        output: (
            scalar("output_min", f32::MIN),
            scalar("output_max", f32::MAX),
        ),
    })
}

/// What a thread of [`attend`] keeps between its units: the scores of its
/// queries, and what they mix of the values.
type Buffers = (Vec<f32>, Vec<f32>);

/// Keys or values met in a step of the depth of [`attend`]'s mix.
const KEYS_AT_ONCE: usize = 256;

/// The least weight of a key that attention still counts where a bias may
/// hide some.
const LEAST_WEIGHT: f32 = 1e-30;

/// Attention of each row of `q` to the rows of `k` and `v` in its window,
/// every head apart, into `out`. Windows cover the rows in order.
///
/// Both products are the steps of a matrix multiply ([`Kernels::gemm`]).
/// The keys of each head and window are packed in panels of 16 keys, so
/// that a step of the head's width holds a float of each key, and the
/// values in panels of 16 of the head's floats, a step for each key. The
/// queries meet the key panels, and the scores, after a softmax, meet the
/// value panels.
///
/// [`Kernels::gemm`]: crate::kernels::Kernels::gemm
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend(
    projector: &Projector,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    windows: &[Range<usize>],
    scale: f32,
    out: &mut [f32],
) {
    attend_biased(projector, q, k, v, heads, windows, scale, None, out);
}

/// What [`attend_biased`] calls to add to the scores of a query: with the
/// head, the window's number, the query's row and its scaled scores, one
/// for each row of the window.
pub(crate) type Bias<'a> = &'a (dyn Fn(usize, usize, usize, &mut [f32]) + Sync);

/// [`attend`] with `bias` added to each query's scores after they are
/// scaled and before the softmax, where it is given: SAM's positions
/// relative to the query.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_biased(
    projector: &Projector,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    windows: &[Range<usize>],
    scale: f32,
    bias: Option<Bias<'_>>,
    out: &mut [f32],
) {
    attend_after(projector, q, k, v, heads, windows, 0, scale, bias, out);
}

/// [`attend_biased`] for the queries of each window after its first `skip`
/// rows alone, whose keys and values are there to be read. ZONOS3's codec
/// makes the next stretch of a sound so, after what it keeps of the one before.
/// The outputs of the rows skipped are left as they are, and their queries are
/// not read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_after(
    projector: &Projector,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    windows: &[Range<usize>],
    skip: usize,
    scale: f32,
    bias: Option<Bias<'_>>,
    out: &mut [f32],
) {
    let n = windows.last().map_or(0, |window| window.end).max(1);
    let heads = Heads::of(q.len() / n, k.len() / n, heads);
    let sights: Vec<Sight> = windows
        .iter()
        .map(|window| Sight {
            queries: window.start + skip.min(window.len())..window.end,
            keys: window.clone(),
        })
        .collect();
    attend_sights(projector, q, k, v, heads, &sights, scale, bias, out);
}

/// Queries that see the same keys: rows of the one, and rows of the other.
#[derive(Clone, Debug)]
pub(crate) struct Sight {
    pub queries: Range<usize>,
    pub keys: Range<usize>,
}

/// The heads of an attention.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Heads {
    /// Heads of the queries, `dim` wide each.
    count: usize,
    /// Heads of the keys and the values, each read by as many of the
    /// queries' in turn.
    shared: usize,
    dim: usize,
}

impl Heads {
    /// `count` heads of queries in rows of `width`, with keys and values in
    /// rows of `kv_width`, which is less where heads share them.
    pub fn of(width: usize, kv_width: usize, count: usize) -> Heads {
        let dim = width / count;
        Heads {
            count,
            shared: (kv_width / dim.max(1)).max(1),
            dim,
        }
    }
}

/// What says which rows of its sight's keys a query sees, where it does not
/// see them all. A later query sees no earlier ones than those before it.
type Seen<'a> = &'a (dyn Fn(usize) -> Range<usize> + Sync);

/// Attention of the queries of each of `sights` to its keys, with `bias` on
/// their scores where it is given. The rows of `out` that no sight has as
/// queries are left as they are.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_sights(
    projector: &Projector,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: Heads,
    sights: &[Sight],
    scale: f32,
    bias: Option<Bias<'_>>,
    out: &mut [f32],
) {
    attend_seen(projector, q, k, v, heads, sights, None, scale, bias, out);
}

/// The attention that the others are cases of: [`attend_sights`], where
/// each query sees the part of its sight's keys that `seen` says. The
/// scores that `bias` gets are those of that part.
#[allow(clippy::too_many_arguments)]
fn attend_seen(
    projector: &Projector,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: Heads,
    sights: &[Sight],
    seen: Option<Seen<'_>>,
    scale: f32,
    bias: Option<Bias<'_>>,
    out: &mut [f32],
) {
    let head_dim = heads.dim;
    let (width, kv_width) = (heads.count * head_dim, heads.shared * head_dim);
    let dim_panels = head_dim.div_ceil(GEMM_COLS);
    // Where the panels of each sight start, for one head.
    let (mut key_at, mut value_at) = (Vec::new(), Vec::new());
    let (mut keys_size, mut values_size) = (0, 0);
    for sight in sights {
        key_at.push(keys_size);
        value_at.push(values_size);
        keys_size += sight.keys.len().div_ceil(GEMM_COLS) * GEMM_COLS * head_dim;
        values_size += dim_panels * sight.keys.len() * GEMM_COLS;
    }
    let mut keys = vec![0.0f32; heads.shared * keys_size];
    let mut values = vec![0.0f32; heads.shared * values_size];
    let (pool, kernels) = (projector.pool(), projector.kernels());
    let (keys_at, values_at) = (
        super::SharedOut(keys.as_mut_ptr()),
        super::SharedOut(values.as_mut_ptr()),
    );
    pool.run(heads.shared * sights.len(), &|unit| {
        let (head, index) = (unit / sights.len(), unit % sights.len());
        let seen = &sights[index].keys;
        let len = seen.len();
        // SAFETY: each unit packs the panels of its own head and sight.
        let (keys, values) = unsafe {
            let keys_len = len.div_ceil(GEMM_COLS) * GEMM_COLS * head_dim;
            let keys = keys_at.slice(head * keys_size + key_at[index], keys_len);
            let values = values_at.slice(
                head * values_size + value_at[index],
                dim_panels * len * GEMM_COLS,
            );
            (keys, values)
        };
        // The keys of sixteen rows side by side in a panel, for a query to
        // score them at once.
        let row_at = |t: usize| (seen.start + t) * kv_width + head * head_dim;
        for (index, panel) in keys.chunks_exact_mut(head_dim * GEMM_COLS).enumerate() {
            let first = index * GEMM_COLS;
            if first + GEMM_COLS <= len {
                kernels.to_panel(&k[row_at(first)..], kv_width, panel);
                continue;
            }
            for (lane, t) in (first..len).enumerate() {
                let row = &k[row_at(t)..][..head_dim];
                let places = panel[lane..].iter_mut().step_by(GEMM_COLS);
                places.zip(row).for_each(|(to, &value)| *to = value);
            }
        }
        // The values as they are, sixteen of each row after sixteen.
        for (index, panel) in values.chunks_exact_mut(len.max(1) * GEMM_COLS).enumerate() {
            let dims = index * GEMM_COLS..((index + 1) * GEMM_COLS).min(head_dim);
            for (t, to) in panel.chunks_exact_mut(GEMM_COLS).enumerate() {
                let row = &v[row_at(t)..][..head_dim];
                to[..dims.len()].copy_from_slice(&row[dims.clone()]);
            }
        }
    });
    // Units: a head and up to `QUERIES` queries of one sight.
    let mut units = Vec::new();
    for (index, sight) in sights.iter().enumerate() {
        for start in sight.queries.clone().step_by(QUERIES) {
            let queries = start..(start + QUERIES).min(sight.queries.end);
            for head in 0..heads.count {
                units.push((head, queries.clone(), index));
            }
        }
    }
    let out_at = super::SharedOut(out.as_mut_ptr());
    let slots: Vec<std::sync::Mutex<Buffers>> = (0..pool.threads())
        .map(|_| std::sync::Mutex::default())
        .collect();
    let mixed_width = dim_panels * GEMM_COLS;
    // The queries' heads that read one head of keys and values.
    let group = heads.count / heads.shared;
    pool.run_slotted(units.len(), &|unit, slot| {
        let (head, queries, index) = &units[unit];
        let (head, index) = (*head, *index);
        let kv_head = head / group;
        let mut buffers = slots[slot].lock().unwrap_or_else(|p| p.into_inner());
        let (scores, mixed) = &mut *buffers;
        let all = &sights[index].keys;
        let (count, len) = (queries.len(), all.len());
        let padded = len.div_ceil(GEMM_COLS) * GEMM_COLS;
        // The keys that the queries from one of the unit's to another see.
        let reach = |from: usize, to: usize| match seen {
            Some(seen) => {
                let (first, last) = (seen(queries.start + from), seen(queries.start + to));
                first.start - all.start..last.end - all.start
            }
            None => 0..len,
        };
        scores.clear();
        scores.resize(count * padded, 0.0);
        let keys = &keys[kv_head * keys_size + key_at[index]..];
        for panel in 0..len.div_ceil(GEMM_COLS) {
            let steps = &keys[panel * head_dim * GEMM_COLS..(panel + 1) * head_dim * GEMM_COLS];
            let cols = GEMM_COLS.min(len - panel * GEMM_COLS);
            for group in (0..count).step_by(GEMM_ROWS) {
                let size = GEMM_ROWS.min(count - group);
                let reached = reach(group, group + size - 1);
                if (panel + 1) * GEMM_COLS <= reached.start || panel * GEMM_COLS >= reached.end {
                    continue;
                }
                let first = (queries.start + group) * width + head * head_dim;
                let a = &q[first..first + (size - 1) * width + head_dim];
                let at = group * padded + panel * GEMM_COLS;
                let c = &mut scores[at..at + (size - 1) * padded + cols];
                kernels.gemm(a, width, size, steps, c, padded, cols);
            }
        }
        for (at, row) in scores.chunks_mut(padded.max(1)).enumerate() {
            let reached = reach(at, at);
            row[..reached.start].fill(0.0);
            row[reached.end..].fill(0.0);
            let row = &mut row[reached];
            row.iter_mut().for_each(|score| *score *= scale);
            if let Some(bias) = bias {
                bias(head, index, queries.start + at, row);
            }
            kernels.softmax(row);
            // A bias that hides a key leaves it a weight so small that its
            // products have no full precision, which processors are slow at.
            if bias.is_some() {
                for weight in row.iter_mut() {
                    *weight = if *weight < LEAST_WEIGHT { 0.0 } else { *weight };
                }
            }
        }
        mixed.clear();
        mixed.resize(count * mixed_width, 0.0);
        let values = &values[kv_head * values_size + value_at[index]..];
        for panel in 0..dim_panels {
            let cols = GEMM_COLS.min(head_dim - panel * GEMM_COLS);
            for from in (0..len).step_by(KEYS_AT_ONCE) {
                for group in (0..count).step_by(GEMM_ROWS) {
                    let size = GEMM_ROWS.min(count - group);
                    // The keys of this stretch that the group sees.
                    let reached = reach(group, group + size - 1);
                    let from_key = from.max(reached.start);
                    let to_key = (from + KEYS_AT_ONCE).min(reached.end);
                    if from_key >= to_key {
                        continue;
                    }
                    let depth = to_key - from_key;
                    let at = (panel * len + from_key) * GEMM_COLS;
                    let steps = &values[at..at + depth * GEMM_COLS];
                    let first = group * padded + from_key;
                    let a = &scores[first..first + (size - 1) * padded + depth];
                    let at = group * mixed_width + panel * GEMM_COLS;
                    let c = &mut mixed[at..at + (size - 1) * mixed_width + cols];
                    kernels.gemm(a, padded, size, steps, c, mixed_width, cols);
                }
            }
        }
        for (index, row) in queries.clone().enumerate() {
            // SAFETY: each unit writes its own head of its own rows.
            let target = unsafe { out_at.slice(row * width + head * head_dim, head_dim) };
            target.copy_from_slice(&mixed[index * mixed_width..index * mixed_width + head_dim]);
        }
    });
}

/// The rows of queries [`attend_band`] reads at a time, with the keys
/// their bands reach.
const BAND_ROWS: usize = 128;

/// What [`attend_band`] calls to change the scores of a query: with the
/// head, the query's row, the first key it sees and its scaled scores, one
/// for each key it sees.
pub(crate) type Near<'a> = &'a (dyn Fn(usize, usize, usize, &mut [f32]) + Sync);

/// Attention within a band: each of the `n` rows sees the rows no more than
/// `reach` places before and after it, as MiMo-V2.5's windowed blocks and
/// the encoders of sounds attend. The queries go in stretches of
/// [`BAND_ROWS`], each with the keys its bands reach. `near` changes a
/// query's scores where it is given.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_band(
    projector: &Projector,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    (heads, n): (usize, usize),
    reach: (usize, usize),
    scale: f32,
    near: Option<Near<'_>>,
    out: &mut [f32],
) {
    attend_band_after(projector, q, k, v, (heads, n), 0, reach, scale, near, out);
}

/// [`attend_band`] for the rows after the first `skip` alone, of which the
/// keys and values are there to be read. The encoders that go on where a
/// stretch of sound ended read the next one so. The outputs of the rows
/// skipped are left as they are, and their queries are not read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_band_after(
    projector: &Projector,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    (heads, n): (usize, usize),
    skip: usize,
    reach: (usize, usize),
    scale: f32,
    near: Option<Near<'_>>,
    out: &mut [f32],
) {
    let rows = n.max(1);
    let heads = Heads::of(q.len() / rows, k.len() / rows, heads);
    let seen = |query: usize| {
        let end = query.saturating_add(reach.1).saturating_add(1);
        query.saturating_sub(reach.0)..end.min(n)
    };
    // Where every row sees every row, all queries are one stretch.
    let stretch = match reach.0.min(reach.1).saturating_add(1) >= n {
        true => rows,
        false => BAND_ROWS,
    };
    let sights: Vec<Sight> = (skip.min(n)..n)
        .step_by(stretch)
        .map(|start| {
            let end = (start + stretch).min(n);
            Sight {
                queries: start..end,
                keys: seen(start).start..seen(end - 1).end,
            }
        })
        .collect();
    let biased = |head: usize, _: usize, query: usize, scores: &mut [f32]| {
        if let Some(near) = near {
            near(head, query, seen(query).start, scores);
        }
    };
    let bias: Option<Bias<'_>> = match near {
        Some(_) => Some(&biased),
        None => None,
    };
    attend_seen(
        projector,
        q,
        k,
        v,
        heads,
        &sights,
        Some(&seen),
        scale,
        bias,
        out,
    );
}

/// A matrix of the file whose stored shape is not the one the multiply
/// reads: a convolution's kernel, `rows` of everything else. A quantized
/// one must have rows of whole blocks, as Yi-VL's positions have.
pub(crate) fn matrix_of(projector: &Projector, name: &str, rows: usize) -> Result<Linear> {
    let file = projector.gguf();
    let tensor = file
        .tensor(name)
        .ok_or_else(|| Error::format(format!("the encoder has no {name}")))?;
    let ty = tensor.ty.ok_or_else(|| {
        Error::unsupported(format!(
            "tensor {name} uses the {} format",
            tensor.type_name()
        ))
    })?;
    let elements = tensor.n_elements();
    if rows == 0 || elements % rows != 0 {
        return Err(Error::format(format!(
            "tensor {name} has shape {:?}",
            tensor.dims
        )));
    }
    let cols = elements / rows;
    let row_bytes = ty
        .row_bytes(cols)
        .ok_or_else(|| Error::format(format!("tensor {name} has a bad row size")))?;
    Ok(Linear {
        matrix: crate::model::Matrix {
            ty,
            rows,
            cols,
            offset: tensor.offset,
            row_bytes,
            scales: None,
            fold: None,
        },
        first_row: 0,
        rows,
        bias: None,
    })
}

#[cfg(test)]
mod tests {
    use super::super::projector::tests::tiny_on;
    use super::*;
    use crate::testing::Rng;

    #[test]
    fn a_turn_by_place_zero_keeps_a_head() {
        let angles = line_angles(3, 4, 10_000.0);
        let projector = tiny_on(1);
        let mut head = [1.0f32, 2.0, 3.0, 4.0];
        rotate(&projector, &mut head, 4, &angles[..4], 4);
        assert_eq!(head, [1.0, 2.0, 3.0, 4.0]);
        // Place 1: the first pair turns by one radian.
        let mut head = [1.0f32, 0.0, 0.0, 0.0];
        rotate(&projector, &mut head, 4, &angles[4..8], 4);
        assert!((head[0] - 1f32.cos()).abs() < 1e-6 && (head[2] - 1f32.sin()).abs() < 1e-6);
    }

    /// Attention a number at a time, in double precision: of `rows` queries,
    /// each to the keys that `seen` gives it, with `more` added to the
    /// scores. `heads` of queries read `shared` of keys and values in turn.
    #[allow(clippy::too_many_arguments)]
    fn plain(
        [q, k, v]: [&[f32]; 3],
        rows: usize,
        (heads, shared, dim): (usize, usize, usize),
        scale: f32,
        seen: impl Fn(usize) -> Range<usize>,
        more: impl Fn(usize, usize, usize) -> f32,
    ) -> Vec<f64> {
        let mut out = vec![0.0f64; rows * heads * dim];
        for query in 0..rows {
            for head in 0..heads {
                let kv_head = head * shared / heads;
                let part = |rows: &[f32], row: usize, heads: usize, head: usize| -> Vec<f64> {
                    let at = (row * heads + head) * dim;
                    rows[at..at + dim].iter().map(|&v| f64::from(v)).collect()
                };
                let own = part(q, query, heads, head);
                let scores: Vec<f64> = seen(query)
                    .map(|key| {
                        let key_part = part(k, key, shared, kv_head);
                        let dot: f64 = own.iter().zip(&key_part).map(|(a, b)| a * b).sum();
                        dot * f64::from(scale) + f64::from(more(head, query, key))
                    })
                    .collect();
                let top = scores.iter().copied().fold(f64::MIN, f64::max);
                let total: f64 = scores.iter().map(|score| (score - top).exp()).sum();
                let target = &mut out[(query * heads + head) * dim..][..dim];
                for (key, score) in seen(query).zip(&scores) {
                    let weight = (score - top).exp() / total;
                    for (out, value) in target.iter_mut().zip(part(v, key, shared, kv_head)) {
                        *out += weight * value;
                    }
                }
            }
        }
        out
    }

    fn close(got: &[f32], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (index, (&got, want)) in got.iter().zip(want).enumerate() {
            let off = (f64::from(got) - want).abs();
            assert!(off < 1e-5, "{what} at {index}: {got} for {want}");
        }
    }

    #[test]
    fn attention_matches_a_plain_one() {
        let projector = tiny_on(3);
        let mut rng = Rng(21);
        let n = 150;
        let nothing = |_: usize, _: usize, _: usize| 0.0f32;
        // Heads of a whole panel and of a part of one, each with its own
        // keys and with keys that two share.
        for (heads, shared, dim) in [(3, 3, 16), (4, 2, 20), (4, 1, 5)] {
            let q = rng.floats(n * heads * dim, -1.0, 1.0);
            let k = rng.floats(n * shared * dim, -1.0, 1.0);
            let v = rng.floats(n * shared * dim, -1.0, 1.0);
            let (rows, shape) = ([&q[..], &k[..], &v[..]], (heads, shared, dim));
            let what = |form: &str| format!("{form}, heads {shape:?}");
            // Windows, and the queries of each after its first ten rows.
            let windows = [0..70, 70..n];
            let window_of = |query: usize| windows[usize::from(query >= 70)].clone();
            let mut got = vec![0.0f32; q.len()];
            attend(&projector, &q, &k, &v, heads, &windows, 0.5, &mut got);
            let want = plain(rows, n, shape, 0.5, window_of, nothing);
            close(&got, &want, &what("windows"));
            let mut after = vec![7.0f32; q.len()];
            attend_after(
                &projector, &q, &k, &v, heads, &windows, 10, 0.5, None, &mut after,
            );
            let width = heads * dim;
            assert!(after[..10 * width].iter().all(|&value| value == 7.0));
            assert_eq!(after[10 * width..70 * width], got[10 * width..70 * width]);
            assert!(after[70 * width..80 * width].iter().all(|&v| v == 7.0));
            // A band, with something added for the head and the distance.
            let bias = |head: usize, far: usize| (head as f32 - far as f32) * 0.1;
            for (before, ahead) in [(5, 2), (12, 0), (n, 3), (n, n)] {
                let seen = |query: usize| query.saturating_sub(before)..(query + ahead + 1).min(n);
                let near = |head: usize, query: usize, key: usize, scores: &mut [f32]| {
                    assert_eq!(scores.len(), seen(query).len());
                    for (slot, score) in scores.iter_mut().enumerate() {
                        *score += bias(head, query.abs_diff(key + slot));
                    }
                };
                attend_band(
                    &projector,
                    &q,
                    &k,
                    &v,
                    (heads, n),
                    (before, ahead),
                    0.5,
                    Some(&near),
                    &mut got,
                );
                let more = |head: usize, query: usize, key: usize| bias(head, query.abs_diff(key));
                let want = plain(rows, n, shape, 0.5, seen, more);
                close(&got, &want, &what("a band"));
            }
            // Three queries for every fifty keys.
            let sights: Vec<Sight> = (0..3)
                .map(|at| Sight {
                    queries: 3 * at..3 * at + 3,
                    keys: 50 * at..50 * at + 50,
                })
                .collect();
            let few = &q[..9 * width];
            let mut got = vec![0.0f32; few.len()];
            attend_sights(
                &projector,
                few,
                &k,
                &v,
                Heads::of(width, shared * dim, heads),
                &sights,
                0.5,
                None,
                &mut got,
            );
            let keys = |query: usize| query / 3 * 50..query / 3 * 50 + 50;
            let want = plain([few, &k, &v], 9, shape, 0.5, keys, nothing);
            close(&got, &want, &what("sights"));
        }
    }

    #[test]
    fn a_hidden_key_has_no_weight_at_all() {
        let projector = tiny_on(2);
        // The first of two keys is hidden, and its value is large.
        let (q, k, v) = ([1.0f32, 1.0], [1.0f32, 1.0], [1e30f32, 2.0]);
        let hide = |_: usize, _: usize, _: usize, scores: &mut [f32]| {
            scores[0] = f32::NEG_INFINITY;
        };
        let mut out = [0.0f32; 2];
        attend_biased(
            &projector,
            &q,
            &k,
            &v,
            1,
            std::slice::from_ref(&(0..2)),
            1.0,
            Some(&hide),
            &mut out,
        );
        assert_eq!(out, [2.0, 2.0]);
    }

    #[test]
    fn steps_on_threads_match_plain_ones() {
        let projector = tiny_on(3);
        let mut rng = Rng(22);
        // More floats than a thread takes at a time, in rows that do not
        // divide it.
        let width = 37;
        let rows = 3 * PIECE / width;
        let x = rng.floats(rows * width, -4.0, 4.0);
        let by = rng.floats(rows * width, -1.0, 1.0);
        let near = |got: &[f32], want: &dyn Fn(usize) -> f64, what: &str| {
            for (index, &got) in got.iter().enumerate() {
                let want = want(index);
                let off = (f64::from(got) - want).abs();
                assert!(
                    off < 2e-6 * (1.0 + want.abs()),
                    "{what} {index}: {got} {want}"
                );
            }
        };
        let value = |index: usize| f64::from(x[index]);
        let gelu = |x: f64| {
            let slope = (2.0 / std::f64::consts::PI).sqrt();
            0.5 * x * (1.0 + (slope * (x + 0.044715 * x * x * x)).tanh())
        };
        let forms: [(Activation, &dyn Fn(f64) -> f64); 4] = [
            (Activation::Gelu, &gelu),
            (Activation::GeluQuick, &|x| x / (1.0 + (-1.702 * x).exp())),
            (Activation::Silu, &|x| x / (1.0 + (-x).exp())),
            (Activation::Relu, &|x| x.max(0.0)),
        ];
        for (activation, form) in forms {
            let mut got = x.clone();
            activate(&projector, activation, &mut got);
            near(&got, &|i| form(value(i)), &format!("{activation:?}"));
            let mut got = x.clone();
            gate(&projector, activation, &mut got, &by);
            let gated = |i: usize| form(value(i)) * f64::from(by[i]);
            near(&got, &gated, &format!("{activation:?} gate"));
        }
        let mut got = x.clone();
        activate(&projector, Activation::GeluErf, &mut got);
        near(&got, &|i| crate::testing::gelu_exact(value(i)), "exact");
        let mut got = x.clone();
        add_scaled(&projector, &mut got, &by, 0.5);
        near(&got, &|i| value(i) + 0.5 * f64::from(by[i]), "a scaled sum");
        // The gated linear unit: rows of twice the width.
        let half = width / 2;
        let pairs = &x[..rows * 2 * half];
        let got = glu(&projector, pairs, half);
        let want = |i: usize| {
            let (row, at) = (i / half, i % half);
            let from = 2 * row * half + at;
            value(from) / (1.0 + (-value(from + half)).exp())
        };
        near(&got, &want, "glu");
        // The norms of rows.
        let gains = rng.floats(width, 0.5, 1.5);
        let mut got = x.clone();
        rms_norm_rows(&projector, &mut got, width, Some(&gains), 1e-6);
        let mean = |row: usize| {
            let row = &x[row * width..][..width];
            row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / width as f64
        };
        let normed = |i: usize| value(i) / (mean(i / width) + 1e-6).sqrt();
        let want = |i: usize| normed(i) * f64::from(gains[i % width]);
        near(&got, &want, "rms");
        let mut got = x.clone();
        rms_norm_rows(&projector, &mut got, width, None, 1e-6);
        near(&got, &normed, "rms without gains");
        // A rope of two places starts over at the third row.
        let rope: Vec<f32> = [0.3f32, 0.7]
            .iter()
            .flat_map(|angle| [angle.cos(), angle.sin()])
            .collect();
        let pairs = &x[..rows * 2];
        let mut got = pairs.to_vec();
        rotate(&projector, &mut got, 2, &rope, 2);
        let want = |i: usize| {
            let (row, angle) = (i / 2, if i / 2 % 2 == 0 { 0.3f64 } else { 0.7 });
            let (a, b) = (value(2 * row), value(2 * row + 1));
            match i % 2 {
                0 => a * angle.cos() - b * angle.sin(),
                _ => a * angle.sin() + b * angle.cos(),
            }
        };
        near(&got, &want, "a rope");
    }

    #[test]
    fn a_clamp_copies_only_what_it_changes() {
        let projector = tiny_on(2);
        let clamp = Clamp {
            input: (-1.0, 1.0),
            output: (-0.5, 0.25),
        };
        let within = vec![0.5f32; 40_000];
        assert!(matches!(clamp.input(&projector, &within), Cow::Borrowed(_)));
        let mut past = within.clone();
        past[33_000] = 3.0;
        past[7] = -2.0;
        let clamped = clamp.input(&projector, &past);
        assert_eq!((clamped[33_000], clamped[7], clamped[8]), (1.0, -1.0, 0.5));
        clamp.output(&projector, &mut past);
        assert_eq!((past[33_000], past[7], past[8]), (0.25, -0.5, 0.25));
    }

    #[test]
    fn a_split_pair_takes_two_angles() {
        // One head of four: pairs (0, 2) and (1, 3). The first pair's first
        // number turns by a quarter turn and its second by none; the second
        // pair's first by none and its second by a quarter turn.
        let mut rows = vec![1.0f32, 2.0, 3.0, 4.0];
        let rope = [0.0f32, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        rotate_split(&mut rows, &rope, 4);
        // a' = x0 cos a - x1 sin a, b' = x0 sin b + x1 cos b.
        assert_eq!(rows, [-3.0, 2.0, 3.0, 2.0]);
    }
}
