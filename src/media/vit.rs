//! The blocks of a vision transformer, which the image encoders share.
//!
//! An image is cut into patches, and each patch becomes a row. The blocks
//! are those of a text model without a cache: a norm, attention of every
//! row to every other (or to those of its window), a norm, and a network.
//! llama.cpp's `mtmd` builds them in `build_vit`, and the names of the
//! tensors here are its names.
//!
//! The multiplies are the matrix multiply of `gemm.rs`, which keeps the
//! rows as floats whatever the weights are stored as ([`multiply`]).
//! Attention splits into units of a head and a few queries, one unit per
//! thread at a time.

use std::ops::Range;

use super::{Projector, gemm};
use crate::error::{Error, Result};
use crate::kernels::{GEMM_COLS, GEMM_ROWS};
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
    /// `x` clamped to the limits of the input.
    pub fn input(self, x: &[f32]) -> Vec<f32> {
        x.iter()
            .map(|v| v.clamp(self.input.0, self.input.1))
            .collect()
    }

    /// `x` clamped to the limits of the output, in place.
    pub fn output(self, x: &mut [f32]) {
        x.iter_mut()
            .for_each(|v| *v = v.clamp(self.output.0, self.output.1));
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
    /// Whether a block's two norms are of what attention and the network
    /// put out, rather than of what they read (CogVLM's EVA2-CLIP).
    pub norm_after: bool,
}

/// What a forward pass is given besides the rows.
#[derive(Default)]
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
    /// blocks): no more than this many rows before it or after it.
    pub band: Option<(usize, &'a [bool])>,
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
                    let Some(&[_, n_ff, count]) = tensor.dims.get(..3) else {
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
            norm_after: false,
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
        // Keys and values repeated for each query head that shares them,
        // where there are fewer of them.
        let grouped = self.kv_heads < self.heads;
        let (mut wide_k, mut wide_v) = match grouped {
            true => (vec![0.0f32; n * inner], vec![0.0f32; n * inner]),
            false => (Vec::new(), Vec::new()),
        };
        // The window of blocks that see the whole image.
        let whole_image = 0..n;
        let scale = self.score_scale.unwrap_or(1.0 / (head_dim as f32).sqrt());
        let range = pass.blocks.clone().unwrap_or(0..self.blocks.len());
        if let Some(norm) = self.pre_norm.as_ref().filter(|_| range.start == 0) {
            let input = x.to_vec();
            self.norm(projector, &input, norm, x);
        }
        for (index, block) in self
            .blocks
            .iter()
            .enumerate()
            .skip(range.start)
            .take(range.len())
        {
            let extras = &block.extras;
            match self.norm_after {
                false => self.norm(projector, x, &block.norm1, &mut h),
                true => h.copy_from_slice(x),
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
                if pass.rope_split {
                    rotate_split(&mut q, rope, head_dim);
                    rotate_split(&mut k, rope, head_dim);
                } else if pass.rope_pairs {
                    rotate_pairs(&mut q, rope, head_dim);
                    rotate_pairs(&mut k, rope, head_dim);
                } else {
                    let span = pass.rope_span.clone().unwrap_or(0..head_dim);
                    let parts = pass.rope_parts.max(1);
                    rotate_rows(&mut q, rope, head_dim, span.clone(), parts);
                    rotate_rows(&mut k, rope, head_dim, span, parts);
                }
            }
            if self.value_norm {
                for head in v.chunks_mut(head_dim) {
                    rms_norm_plain(head, self.eps);
                }
            }
            let all = std::slice::from_ref(&whole_image);
            let windows: &[Range<usize>] = match pass.windows {
                Some((windows, whole)) if !whole[index] => windows,
                _ => all,
            };
            let (keys, values) = match grouped {
                true => {
                    let group = self.heads / self.kv_heads;
                    widen(&k, &mut wide_k, head_dim, self.kv_heads, group);
                    widen(&v, &mut wide_v, head_dim, self.kv_heads, group);
                    (&wide_k[..], &wide_v[..])
                }
                false => (&k[..], &v[..]),
            };
            let first_bias = extras.first_bias.as_deref();
            match pass.band.filter(|(_, banded)| banded[index]) {
                Some((radius, _)) => attend_band(
                    projector,
                    &q,
                    keys,
                    values,
                    (self.heads, n),
                    radius,
                    scale,
                    first_bias,
                    &mut attended,
                ),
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
                        keys,
                        values,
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
                scale_rows(&mut h, scales);
            }
            if let Some(norm) = &extras.attn_post_norm {
                let input = h.clone();
                self.norm(projector, &input, norm, &mut h);
            }
            if self.norm_after {
                let input = h.clone();
                self.norm(projector, &input, &block.norm1, &mut h);
            }
            add(x, &h);
            match self.norm_after {
                false => self.norm(projector, x, &block.norm2, &mut h),
                true => h.copy_from_slice(x),
            }
            self.network(projector, block, &mut h);
            if self.norm_after {
                let input = h.clone();
                self.norm(projector, &input, &block.norm2, &mut h);
            }
            if let Some(norm) = &extras.ffn_post_norm {
                let input = h.clone();
                self.norm(projector, &input, norm, &mut h);
            }
            if let Some(scales) = &extras.ls2 {
                scale_rows(&mut h, scales);
            }
            add(x, &h);
            if let Some(scales) = &extras.ls_out {
                scale_rows(x, scales);
            }
            if pass.taps.contains(&index) {
                tap(index, x)?;
            }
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

    /// The norm of the blocks, of each row of `x` into `out`.
    fn norm(&self, projector: &Projector, x: &[f32], norm: &Norm, out: &mut [f32]) {
        match self.rms {
            true => {
                out.copy_from_slice(x);
                for row in out.chunks_mut(norm.gain.len()) {
                    rms_norm(row, &norm.gain, self.eps);
                    if !norm.bias.is_empty() {
                        add(row, &norm.bias);
                    }
                }
            }
            false => layer_norm_rows(projector, x, norm, self.eps, out),
        }
    }

    /// The network of a block on the normalized rows `h`, in place,
    /// [`NETWORK_ROWS`] at a time so that its wide middle stays small. With a
    /// gate, the activation of the gate times the up projection, as
    /// llama.cpp's `build_ffn` does. Without, the activation of the up
    /// projection alone.
    fn network(&self, projector: &Projector, block: &Block, h: &mut [f32]) {
        let (up_map, gate_map, down_map) = match &block.network {
            Network::Dense { up, gate, down } => (up, gate, down),
            Network::Experts(experts) => return self.experts(projector, experts, h),
        };
        let (d, n_ff) = (self.width, up_map.rows);
        let rows = NETWORK_ROWS;
        let kernels = projector.kernels();
        let mut up = vec![0.0f32; rows * n_ff];
        let mut gate = vec![0.0f32; if gate_map.is_some() { rows * n_ff } else { 0 }];
        let ones = vec![1.0f32; n_ff];
        for chunk in h.chunks_mut(rows * d) {
            let count = chunk.len() / d;
            let up = &mut up[..count * n_ff];
            // What the activation is taken of, and what it is multiplied by.
            let clamps = &block.extras.clamps;
            let (active, by): (&mut [f32], &[f32]) = match gate_map {
                Some(gate_map) if clamps[UP].is_none() && clamps[GATE].is_none() => {
                    let gate = &mut gate[..count * n_ff];
                    multiply(
                        projector,
                        chunk,
                        d,
                        &mut [(gate_map, &mut *gate), (up_map, &mut *up)],
                    );
                    (gate, up)
                }
                Some(gate_map) => {
                    let gate = &mut gate[..count * n_ff];
                    clamped(projector, chunk, d, gate_map, clamps[GATE], gate);
                    clamped(projector, chunk, d, up_map, clamps[UP], up);
                    (gate, up)
                }
                None => {
                    clamped(projector, chunk, d, up_map, clamps[UP], up);
                    (up, &ones)
                }
            };
            // The activation, a few rows on each thread.
            let gated = gate_map.is_some();
            let clamp = self.swiglu_clamp.filter(|_| gated);
            let (activation, active_at) = (self.activation, super::SharedOut(active.as_mut_ptr()));
            projector.pool().ranges(count, 16, &|rows: Range<usize>| {
                for index in rows {
                    // SAFETY: each row is taken by one thread, inside `active`.
                    let row = unsafe { active_at.slice(index * n_ff, n_ff) };
                    let by = match gated {
                        true => &by[index * n_ff..(index + 1) * n_ff],
                        false => by,
                    };
                    match activation {
                        Activation::Gelu => kernels.gelu_mul(row, by),
                        Activation::Silu => match clamp {
                            Some(limit) => {
                                for (value, &by) in row.iter_mut().zip(by) {
                                    let gate = value.min(limit);
                                    *value = gate / (1.0 + (-gate).exp()) * by.clamp(-limit, limit);
                                }
                            }
                            None => kernels.silu_mul(row, by),
                        },
                        Activation::GeluQuick => {
                            for (value, by) in row.iter_mut().zip(by) {
                                *value = *value / (1.0 + (-1.702 * *value).exp()) * by;
                            }
                        }
                        Activation::GeluErf => {
                            for (value, by) in row.iter_mut().zip(by) {
                                *value = super::whisper::gelu_exact(*value) * by;
                            }
                        }
                    }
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
            let input = clamp.input(x);
            multiply(projector, &input, cols, &mut [(map, &mut *out)]);
            clamp.output(out);
        }
    }
}

/// Multiplies the rows of `x`, `cols` wide, by each map of `targets`, with
/// the matrix multiply of `gemm.rs`. It turns quantized weights into floats
/// as it packs them, so the rows meet every map as floats. The engine's
/// multiply would round the rows to 8 bits for quantized weights, as
/// llama.cpp does, which leaves rows of most encoders far from what floats
/// give ([`Projector::multiply_in`]). A few rows of a matrix of floats go
/// to the engine, which keeps them as floats and needs no packing.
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
    let map = projector.gguf().mapping();
    for (linear, out) in targets.iter_mut() {
        gemm::multiply(projector, map, x, cols, linear, out);
    }
}

/// `x += y`.
pub(crate) fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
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
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let variance = x
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    let scale = 1.0 / (variance + f64::from(eps)).sqrt();
    for (i, (out, &v)) in out.iter_mut().zip(x).enumerate() {
        let mut value = ((f64::from(v) - mean) * scale) as f32;
        if let Some(gain) = norm.gain.get(i) {
            value *= gain;
        }
        if let Some(bias) = norm.bias.get(i) {
            value += bias;
        }
        *out = value;
    }
}

/// RMS norm of one row, times the gains.
pub(crate) fn rms_norm(x: &mut [f32], gain: &[f32], eps: f32) {
    let mean = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let scale = (1.0 / (mean + f64::from(eps)).sqrt()) as f32;
    for (value, gain) in x.iter_mut().zip(gain) {
        *value *= scale * gain;
    }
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
    let mean = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let scale = (1.0 / (mean + f64::from(eps)).sqrt()) as f32;
    x.iter_mut().for_each(|value| *value *= scale);
}

/// Each row of `x` times `scales`, element by element.
fn scale_rows(x: &mut [f32], scales: &[f32]) {
    for row in x.chunks_mut(scales.len()) {
        row.iter_mut()
            .zip(scales)
            .for_each(|(value, scale)| *value *= scale);
    }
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
/// rows alone, whose keys and values are there to be read. Voxtral
/// Realtime's encoder reads the rows of a stretch of sound so, after those
/// of the stretch before. The outputs of the rows skipped are left as they
/// are, and their queries are not read.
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
    let n = windows.last().map_or(0, |window| window.end);
    let width = q.len() / n.max(1);
    let head_dim = width / heads;
    let dim_panels = head_dim.div_ceil(GEMM_COLS);
    // Where the panels of each window start, for one head.
    let (mut key_at, mut value_at) = (Vec::new(), Vec::new());
    let (mut keys_size, mut values_size) = (0, 0);
    for window in windows {
        key_at.push(keys_size);
        value_at.push(values_size);
        keys_size += window.len().div_ceil(GEMM_COLS) * GEMM_COLS * head_dim;
        values_size += dim_panels * window.len() * GEMM_COLS;
    }
    let mut keys = vec![0.0f32; heads * keys_size];
    let mut values = vec![0.0f32; heads * values_size];
    let pool = projector.pool();
    let (keys_at, values_at) = (
        super::SharedOut(keys.as_mut_ptr()),
        super::SharedOut(values.as_mut_ptr()),
    );
    pool.run(heads * windows.len(), &|unit| {
        let (head, index) = (unit / windows.len(), unit % windows.len());
        let window = &windows[index];
        let len = window.len();
        // SAFETY: each unit packs the panels of its own head and window.
        let (keys, values) = unsafe {
            let keys_len = len.div_ceil(GEMM_COLS) * GEMM_COLS * head_dim;
            let keys = keys_at.slice(head * keys_size + key_at[index], keys_len);
            let values = values_at.slice(
                head * values_size + value_at[index],
                dim_panels * len * GEMM_COLS,
            );
            (keys, values)
        };
        for (t, row) in window.clone().enumerate() {
            let from = row * width + head * head_dim;
            let (panel, lane) = (t / GEMM_COLS, t % GEMM_COLS);
            let panel = &mut keys[panel * head_dim * GEMM_COLS..];
            for (d, &value) in k[from..from + head_dim].iter().enumerate() {
                panel[d * GEMM_COLS + lane] = value;
            }
            for (d, &value) in v[from..from + head_dim].iter().enumerate() {
                let (panel, lane) = (d / GEMM_COLS, d % GEMM_COLS);
                values[(panel * len + t) * GEMM_COLS + lane] = value;
            }
        }
    });
    // Units: a head and up to `QUERIES` queries of one window.
    let mut units = Vec::new();
    for (index, window) in windows.iter().enumerate() {
        let first = window.start + skip.min(window.len());
        for start in (first..window.end).step_by(QUERIES) {
            let queries = start..(start + QUERIES).min(window.end);
            for head in 0..heads {
                units.push((head, queries.clone(), index));
            }
        }
    }
    let kernels = projector.kernels();
    let out_at = super::SharedOut(out.as_mut_ptr());
    let slots: Vec<std::sync::Mutex<Buffers>> = (0..pool.threads())
        .map(|_| std::sync::Mutex::default())
        .collect();
    let mixed_width = dim_panels * GEMM_COLS;
    pool.run_slotted(units.len(), &|unit, slot| {
        let (head, queries, index) = &units[unit];
        let (head, index) = (*head, *index);
        let window = &windows[index];
        let mut buffers = slots[slot].lock().unwrap_or_else(|p| p.into_inner());
        let (scores, mixed) = &mut *buffers;
        let (count, len) = (queries.len(), window.len());
        let padded = len.div_ceil(GEMM_COLS) * GEMM_COLS;
        scores.clear();
        scores.resize(count * padded, 0.0);
        let keys = &keys[head * keys_size + key_at[index]..];
        for panel in 0..len.div_ceil(GEMM_COLS) {
            let steps = &keys[panel * head_dim * GEMM_COLS..(panel + 1) * head_dim * GEMM_COLS];
            let cols = GEMM_COLS.min(len - panel * GEMM_COLS);
            for group in (0..count).step_by(GEMM_ROWS) {
                let size = GEMM_ROWS.min(count - group);
                let first = (queries.start + group) * width + head * head_dim;
                let a = &q[first..first + (size - 1) * width + head_dim];
                let at = group * padded + panel * GEMM_COLS;
                let c = &mut scores[at..at + (size - 1) * padded + cols];
                kernels.gemm(a, width, size, steps, c, padded, cols);
            }
        }
        for (at, row) in scores.chunks_mut(padded).enumerate() {
            let row = &mut row[..len];
            row.iter_mut().for_each(|score| *score *= scale);
            if let Some(bias) = bias {
                bias(head, index, queries.start + at, row);
            }
            kernels.softmax(row);
        }
        mixed.clear();
        mixed.resize(count * mixed_width, 0.0);
        let values = &values[head * values_size + value_at[index]..];
        for panel in 0..dim_panels {
            let cols = GEMM_COLS.min(head_dim - panel * GEMM_COLS);
            for from in (0..len).step_by(KEYS_AT_ONCE) {
                let depth = KEYS_AT_ONCE.min(len - from);
                let at = (panel * len + from) * GEMM_COLS;
                let steps = &values[at..at + depth * GEMM_COLS];
                for group in (0..count).step_by(GEMM_ROWS) {
                    let size = GEMM_ROWS.min(count - group);
                    let first = group * padded + from;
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

/// Attention within a band, as MiMo-V2.5's windowed blocks attend: each of
/// the `n` rows sees the rows no more than `radius` places before or after
/// it. The rows go in stretches of [`BAND_ROWS`], each with the keys its
/// band reaches, through [`attend_after`], whose queries past the stretch
/// are left out of `out`. `first` adds each head's bias to the score of the
/// first row, where a query's band reaches it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_band(
    projector: &Projector,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    (heads, n): (usize, usize),
    radius: usize,
    scale: f32,
    first: Option<&[f32]>,
    out: &mut [f32],
) {
    let width = q.len() / n.max(1);
    let mut part = Vec::new();
    for start in (0..n).step_by(BAND_ROWS) {
        let end = (start + BAND_ROWS).min(n);
        let (from, to) = (start.saturating_sub(radius), (end + radius).min(n));
        let len = to - from;
        part.clear();
        part.resize(len * width, 0.0);
        let band = |head: usize, _: usize, row: usize, scores: &mut [f32]| {
            let at = from + row;
            for (key, score) in scores.iter_mut().enumerate() {
                if (from + key).abs_diff(at) > radius {
                    *score = f32::NEG_INFINITY;
                }
            }
            if let Some(first) = first.filter(|_| from == 0 && at <= radius) {
                scores[0] += first[head];
            }
        };
        let rows = from * width..to * width;
        let window = 0..len;
        attend_after(
            projector,
            &q[rows.clone()],
            &k[rows.clone()],
            &v[rows],
            heads,
            std::slice::from_ref(&window),
            start - from,
            scale,
            Some(&band),
            &mut part,
        );
        out[start * width..end * width]
            .copy_from_slice(&part[(start - from) * width..(end - from) * width]);
    }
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
        },
        first_row: 0,
        rows,
        bias: None,
    })
}

/// Rows of `kv_heads` heads of `head_dim` in `rows`, each head repeated
/// `group` times into `out`, for the query heads that share it.
fn widen(rows: &[f32], out: &mut [f32], head_dim: usize, kv_heads: usize, group: usize) {
    let width = kv_heads * head_dim;
    for (row, wide) in rows.chunks(width).zip(out.chunks_mut(width * group)) {
        for (head, values) in row.chunks(head_dim).enumerate() {
            for copy in 0..group {
                let at = (head * group + copy) * head_dim;
                wide[at..at + head_dim].copy_from_slice(values);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
