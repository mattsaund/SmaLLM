//! LFM3's speech (`lfm3a_gen` in llama.cpp's `mtmd`): the depth decoder that
//! chooses the codes of each frame of speech, and the layers it shares with
//! the codec that makes them sound (`lfm3codec.rs`).
//!
//! After each step of the language model, its hidden state (after the final
//! norm) is mapped to a row for each of the 12 codebooks of a frame. Each
//! row adds the embedding of its codebook's code where that is known, and a
//! learned mask embedding where it is not. A few LFM3 layers mix the 12
//! rows, each row seeing all of them. Each row is then normed twice, the
//! second time with its codebook's own gains, and its codebook's embeddings
//! give its logits: the head is tied to them.
//!
//! The codes are revealed in three passes of four (MaskGIT), in a random
//! order: each pass samples the next four codebooks of the order from
//! logits that see the codes revealed before. The last code of every
//! codebook ends the speech. The sum of the frame's codes in another table,
//! as wide as the language model, is what the model reads next.
//!
//! The layers are LFM3's: an RMS norm, then attention or a short
//! convolution, then an RMS norm and a SwiGLU network, both halves added to
//! the rows. Attention has grouped keys and values, an RMS norm of each
//! head's queries and keys, NEOX's rope, and a sigmoid gate on each head's
//! output. The codec's layers also norm what each half puts out, before it
//! is added (LFM3's sandwich norms).
//!
//! llama.cpp follows LFM3-Omni's own code here (`modeling_lfm3_omni.py`),
//! but for two corners of sampling, which [`penalize`] and [`choose`] note.
//!
//! The rows are multiplied as floats by the quantized weights, as the
//! encoders' are, but a few at a time: [`multiply`] says how.

use std::ops::Range;

use super::vision::read_row;
use super::{Projector, SharedOut, gemm, vit};
use crate::error::{Error, Result};
use crate::gguf::Mapping;
use crate::model::{Linear, Matrix};
use crate::tensor::TensorType;
use crate::tensor::f16::f16_to_f32;

/// The rotary base of the layers of the depth decoder and of the codec. Both
/// models' configurations fix it, and llama.cpp's converter checks it.
pub(super) const ROPE_BASE: f32 = 1_000_000.0;

/// The passes that reveal a frame's codes, each a third of the codebooks:
/// LFM3-Omni's `maskgit_schedule` of 4, 4 and 4, which llama.cpp's converter
/// checks and its loop has built in.
const PASSES: usize = 3;

/// The rows of `x` up to which [`multiply`] takes each row of a quantized
/// matrix as floats once, for all of them.
const FEW: usize = 16;

/// The outputs of a unit of the work of [`multiply`] for a few rows: enough
/// that waking the threads pays.
const OUTPUTS_PER_UNIT: usize = 64;

/// The rows of `x`, `cols` wide, times each map of `targets`, the rows kept
/// as floats. A few rows, as the depth decoder's 12 and the codec's 6 a
/// frame, meet each row of a quantized matrix turned into floats once, in
/// dot products of floats. The matrix multiply of `gemm.rs` packs panels
/// for the thousands of rows of an image, which costs many times the
/// products when there are a few: a pass of LFM3-Omni's depth decoder took
/// 26 ms that way on six small cores of an i7-14700K, and 7 ms this way.
/// Matrices of floats go to the engine, which keeps rows as floats for
/// them, and many rows to the matrix multiply.
pub(super) fn multiply(
    projector: &Projector,
    x: &[f32],
    cols: usize,
    targets: &mut [(&Linear, &mut [f32])],
) {
    let n = x.len() / cols;
    let floats = targets
        .iter()
        .all(|(linear, _)| gemm::takes(linear.matrix.ty));
    if n > FEW || floats {
        return vit::multiply(projector, x, cols, targets);
    }
    // The units of every map share one run of the threads: waking them
    // costs more than the work of a small map, on a busy machine most.
    let mut units = Vec::new();
    for (index, (linear, out)) in targets.iter().enumerate() {
        assert!(linear.matrix.cols == cols && out.len() == n * linear.rows);
        for start in (0..linear.rows).step_by(OUTPUTS_PER_UNIT) {
            units.push((index, start..linear.rows.min(start + OUTPUTS_PER_UNIT)));
        }
    }
    let maps: Vec<(&Linear, SharedOut)> = targets
        .iter_mut()
        .map(|(linear, out)| (&**linear, SharedOut(out.as_mut_ptr())))
        .collect();
    projector.pool().run(units.len(), &|unit| {
        let (index, range) = &units[unit];
        let (linear, out) = &maps[*index];
        multiply_few(projector, x, cols, linear, out, range.clone());
    });
}

/// The rows of a matrix that [`multiply`] turns into floats together, for
/// one call of the kernel: a block that stays in the first-level cache.
const BLOCK: usize = 4;

/// Row `row` of a matrix of the file, as floats. Q8_0, the format of most
/// `mmproj` files, is turned into floats here in a loop the compiler
/// vectorizes, the same floats as ggml's: each byte times its block's
/// scale. The general decoder goes through a group of scales and offsets
/// for every block, which made a pass of the depth decoder a sixth slower
/// and a frame of the codec a quarter slower.
fn row_of(map: &Mapping, matrix: &Matrix, row: usize, out: &mut [f32]) {
    if matrix.ty != TensorType::Q8_0 {
        return read_row(map, matrix, row, out);
    }
    let start = matrix.offset + row * matrix.row_bytes;
    let bytes = &map.as_slice()[start..start + matrix.row_bytes];
    for (block, values) in bytes.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for (value, &byte) in values.iter_mut().zip(&block[2..]) {
            *value = f32::from(byte as i8) * scale;
        }
    }
}

/// A unit of [`multiply`] for a few rows: the outputs `range` of `linear`
/// for every row of `x`, into `out`, a row of `linear.rows` for each. The
/// matrix's rows are turned into floats a block at a time, and the kernel
/// of attention's scores takes the dot products: the rows of `x` are its
/// queries and the block its rows, so each float of the block is loaded
/// once for four rows of `x`.
fn multiply_few(
    projector: &Projector,
    x: &[f32],
    cols: usize,
    linear: &Linear,
    out: &SharedOut,
    range: Range<usize>,
) {
    let (n, outputs) = (x.len() / cols, linear.rows);
    let map = projector.gguf().mapping();
    let kernels = projector.kernels();
    let mut weights = vec![0.0f32; BLOCK * cols];
    let mut scores = vec![0.0f32; n * BLOCK];
    let mut sums = vec![0.0f32; n * range.len()];
    for first in range.clone().step_by(BLOCK) {
        let count = BLOCK.min(range.end - first);
        for (index, row) in weights.chunks_exact_mut(cols).take(count).enumerate() {
            row_of(map, &linear.matrix, linear.first_row + first + index, row);
        }
        kernels.dot_rows(x, &weights[..count * cols], cols, &mut scores, BLOCK);
        for (row, scores) in scores.chunks_exact(BLOCK).enumerate() {
            for (index, score) in scores[..count].iter().enumerate() {
                let output = first + index;
                let bias = linear.bias.as_ref().map_or(0.0, |bias| bias[output]);
                sums[row * range.len() + output - range.start] = score + bias;
            }
        }
    }
    for (row, sums) in sums.chunks_exact(range.len()).enumerate() {
        // SAFETY: the caller checked that `out` holds a row of `outputs`
        // for each row of `x`, and each unit writes the outputs of its own
        // range of its own map, which no other unit writes.
        let target = unsafe { out.slice(row * outputs + range.start, range.len()) };
        target.copy_from_slice(sums);
    }
}

/// How a mixer's rows are normed and how its output joins the rows, and the
/// network that follows: everything of an LFM3 layer but its mixer.
pub(super) struct Layer {
    /// The RMS norm of the rows the mixer reads.
    norm: Vec<f32>,
    /// The RMS norm of what the mixer puts out, where the layer has one.
    mixed_norm: Option<Vec<f32>>,
    /// The RMS norm of the rows the network reads.
    network_norm: Vec<f32>,
    /// SwiGLU: `down(silu(gate(x)) * up(x))`.
    gate: Linear,
    up: Linear,
    down: Linear,
    /// The RMS norm of what the network puts out, where the layer has one.
    network_out_norm: Option<Vec<f32>>,
}

/// What mixes the rows of a layer.
pub(super) enum Mixer {
    /// Boxed, as it is the larger by far.
    Attention(Box<Attention>),
    Conv(ShortConv),
}

/// The attention of an LFM3 layer.
pub(super) struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    /// One gate for each head of each row, through a sigmoid.
    gate: Linear,
    out: Linear,
    /// The RMS norms of each head's queries and keys.
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

/// LFM2's short convolution: a map to `b`, `c` and `x`, a causal depthwise
/// convolution of `b * x`, `c` times that, and a map back.
pub(super) struct ShortConv {
    into: Linear,
    /// The weights of each channel, the oldest row's first and the row's own
    /// last.
    kernel: Vec<f32>,
    taps: usize,
    out: Linear,
}

/// The queries, keys and values of some rows, and the gates of their heads.
pub(super) struct Projected {
    pub queries: Vec<f32>,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    /// A gate for each head of each row, through the sigmoid already.
    gates: Vec<f32>,
}

/// The name of a tensor of layer `index` under `prefix`.
fn layer_name(prefix: &str, index: usize, part: &str) -> String {
    format!("{prefix}.blk.{index}.{part}")
}

/// The number of rows of the matrix `name`, an error where it is missing.
fn rows_of(projector: &Projector, name: &str) -> Result<usize> {
    projector
        .gguf()
        .tensor(name)
        .map(|tensor| tensor.rows())
        .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
}

/// The gains `name`, `width` of them, where the file has them.
fn optional_gains(projector: &Projector, name: &str, width: usize) -> Result<Option<Vec<f32>>> {
    match projector.gguf().tensor(name) {
        Some(_) => projector.vector(name, width).map(Some),
        None => Ok(None),
    }
}

/// RMS norm of each row of `x`, `gains.len()` wide, with those gains.
fn norm_rows(x: &mut [f32], gains: &[f32], eps: f32) {
    for row in x.chunks_mut(gains.len()) {
        vit::rms_norm(row, gains, eps);
    }
}

impl Layer {
    /// Binds the norms and the network of layer `index` under `prefix`, rows
    /// `width` wide.
    pub(super) fn bind(
        projector: &Projector,
        prefix: &str,
        index: usize,
        width: usize,
    ) -> Result<Layer> {
        let name = |part: &str| layer_name(prefix, index, part);
        let n_ff = rows_of(projector, &name("ffn_up.weight"))?;
        Ok(Layer {
            norm: projector.vector(&name("ln1.weight"), width)?,
            mixed_norm: optional_gains(projector, &name("attn_post_norm.weight"), width)?,
            network_norm: projector.vector(&name("ln2.weight"), width)?,
            gate: projector.linear(&name("ffn_gate"), n_ff, width)?,
            up: projector.linear(&name("ffn_up"), n_ff, width)?,
            down: projector.linear(&name("ffn_down"), width, n_ff)?,
            network_out_norm: optional_gains(projector, &name("ffn_post_norm.weight"), width)?,
        })
    }

    /// The rows of `x` as the mixer reads them: normed.
    pub(super) fn mixer_input(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let mut normed = x.to_vec();
        norm_rows(&mut normed, &self.norm, eps);
        normed
    }

    /// Adds what the mixer made of the rows of `x` to them, normed first
    /// where the layer says so, and then the network's half of the layer.
    pub(super) fn finish(
        &self,
        projector: &Projector,
        x: &mut [f32],
        mut mixed: Vec<f32>,
        eps: f32,
    ) {
        let width = self.norm.len();
        let n = x.len() / width;
        if let Some(gains) = &self.mixed_norm {
            norm_rows(&mut mixed, gains, eps);
        }
        vit::add(x, &mixed);
        let mut normed = x.to_vec();
        norm_rows(&mut normed, &self.network_norm, eps);
        let n_ff = self.up.rows;
        let (mut gates, mut ups) = (vec![0.0f32; n * n_ff], vec![0.0f32; n * n_ff]);
        multiply(
            projector,
            &normed,
            width,
            &mut [(&self.gate, &mut gates), (&self.up, &mut ups)],
        );
        for (row, by) in gates.chunks_mut(n_ff).zip(ups.chunks(n_ff)) {
            projector.kernels().silu_mul(row, by);
        }
        let mut out = vec![0.0f32; n * width];
        multiply(projector, &gates, n_ff, &mut [(&self.down, &mut out)]);
        if let Some(gains) = &self.network_out_norm {
            norm_rows(&mut out, gains, eps);
        }
        vit::add(x, &out);
    }
}

impl Mixer {
    /// Binds the mixer of layer `index` under `prefix`: a short convolution
    /// where the file has its three tensors, attention where it has its
    /// seven. A layer with parts of both, or of neither, is refused, as
    /// llama.cpp refuses it.
    pub(super) fn bind(
        projector: &Projector,
        prefix: &str,
        index: usize,
        width: usize,
    ) -> Result<Mixer> {
        let has = |part: &str| {
            projector
                .gguf()
                .tensor(&layer_name(prefix, index, part))
                .is_some()
        };
        let conv = ["conv_pw1.weight", "conv_dw.weight", "conv_pw2.weight"].map(has);
        let attention = [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_out.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "attn_gate.weight",
        ]
        .map(has);
        let whole_conv = conv.iter().all(|&has| has);
        let any_conv = conv.iter().any(|&has| has);
        let whole_attention = attention.iter().all(|&has| has);
        let any_attention = attention.iter().any(|&has| has);
        match (whole_conv, whole_attention) {
            (true, false) if !any_attention => Ok(Mixer::Conv(ShortConv::bind(
                projector, prefix, index, width,
            )?)),
            (false, true) if !any_conv => Ok(Mixer::Attention(Box::new(Attention::bind(
                projector, prefix, index, width,
            )?))),
            _ => Err(Error::format(format!(
                "{prefix} layer {index} is neither a whole convolution nor a whole attention"
            ))),
        }
    }
}

impl Attention {
    /// Binds the attention of layer `index` under `prefix`. The width of a
    /// head is that of its norms, and the numbers of heads follow from the
    /// maps, as llama.cpp takes them.
    pub(super) fn bind(
        projector: &Projector,
        prefix: &str,
        index: usize,
        width: usize,
    ) -> Result<Attention> {
        let name = |part: &str| layer_name(prefix, index, part);
        let file = projector.gguf();
        let head_dim = file
            .tensor(&name("attn_q_norm.weight"))
            .map(|tensor| tensor.n_elements())
            .unwrap_or(0);
        let (q_rows, k_rows) = (
            rows_of(projector, &name("attn_q.weight"))?,
            rows_of(projector, &name("attn_k.weight"))?,
        );
        // NEOX's rope pairs the halves of a head, so a head is even.
        let shaped = head_dim > 0
            && head_dim % 2 == 0
            && q_rows % head_dim == 0
            && k_rows % head_dim == 0
            && k_rows > 0
            && (q_rows / head_dim) % (k_rows / head_dim) == 0;
        if !shaped {
            return Err(Error::format(format!(
                "{prefix} layer {index}: the heads do not divide the maps"
            )));
        }
        let (heads, kv_heads) = (q_rows / head_dim, k_rows / head_dim);
        Ok(Attention {
            q: projector.linear(&name("attn_q"), q_rows, width)?,
            k: projector.linear(&name("attn_k"), k_rows, width)?,
            v: projector.linear(&name("attn_v"), k_rows, width)?,
            gate: projector.linear(&name("attn_gate"), heads, width)?,
            out: projector.linear(&name("attn_out"), width, q_rows)?,
            q_norm: projector.vector(&name("attn_q_norm.weight"), head_dim)?,
            k_norm: projector.vector(&name("attn_k_norm.weight"), head_dim)?,
            heads,
            kv_heads,
            head_dim,
        })
    }

    /// The width of the rows of keys and of values.
    pub(super) fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// The queries, keys and values of the rows of `x`, which are `width`
    /// wide and in the places from `first` on. Each head's queries and keys
    /// are normed and turned by NEOX's rope, as ggml computes its angles.
    pub(super) fn project(
        &self,
        projector: &Projector,
        x: &[f32],
        width: usize,
        eps: f32,
        first: usize,
    ) -> Projected {
        let n = x.len() / width;
        let (q_width, kv_width) = (self.heads * self.head_dim, self.kv_width());
        let mut queries = vec![0.0f32; n * q_width];
        let mut keys = vec![0.0f32; n * kv_width];
        let mut values = vec![0.0f32; n * kv_width];
        let mut gates = vec![0.0f32; n * self.heads];
        multiply(
            projector,
            x,
            width,
            &mut [
                (&self.q, &mut queries),
                (&self.k, &mut keys),
                (&self.v, &mut values),
                (&self.gate, &mut gates),
            ],
        );
        for (rows, gains, row_width) in [
            (&mut queries, &self.q_norm, q_width),
            (&mut keys, &self.k_norm, kv_width),
        ] {
            norm_rows(rows, gains, eps);
            rope(rows, row_width, self.head_dim, first);
        }
        gates
            .iter_mut()
            .for_each(|gate| *gate = 1.0 / (1.0 + (-*gate).exp()));
        Projected {
            queries,
            keys,
            values,
            gates,
        }
    }

    /// The attention of each of the projected rows to the rows of `keys` and
    /// `values` that `visible` gives it, each head's output times its gate.
    /// Heads share keys and values in groups.
    pub(super) fn attend(
        &self,
        projected: &Projected,
        keys: &[f32],
        values: &[f32],
        visible: impl Fn(usize) -> Range<usize>,
    ) -> Vec<f32> {
        let (heads, head_dim) = (self.heads, self.head_dim);
        let (q_width, kv_width) = (heads * head_dim, self.kv_width());
        let n = projected.queries.len() / q_width;
        let group = heads / self.kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; n * q_width];
        let mut weights = Vec::new();
        for query in 0..n {
            let range = visible(query);
            for head in 0..heads {
                let kv_head = head / group;
                let q = &projected.queries[query * q_width + head * head_dim..][..head_dim];
                weights.clear();
                let mut top = f32::NEG_INFINITY;
                for key in range.clone() {
                    let k = &keys[key * kv_width + kv_head * head_dim..][..head_dim];
                    let score = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                    top = top.max(score);
                    weights.push(score);
                }
                // The sum in double precision, as ggml's softmax keeps it.
                let mut sum = 0.0f64;
                for weight in &mut weights {
                    *weight = (*weight - top).exp();
                    sum += f64::from(*weight);
                }
                let factor = (1.0 / sum) as f32;
                let row = &mut out[query * q_width + head * head_dim..][..head_dim];
                for (key, weight) in range.clone().zip(&weights) {
                    let v = &values[key * kv_width + kv_head * head_dim..][..head_dim];
                    let weight = weight * factor;
                    row.iter_mut()
                        .zip(v)
                        .for_each(|(out, v)| *out += weight * v);
                }
                let gate = projected.gates[query * heads + head];
                row.iter_mut().for_each(|value| *value *= gate);
            }
        }
        out
    }

    /// The map of the attended rows back to the layer's width.
    pub(super) fn output(&self, projector: &Projector, attended: &[f32]) -> Vec<f32> {
        let q_width = self.heads * self.head_dim;
        let mut out = vec![0.0f32; attended.len() / q_width * self.out.rows];
        multiply(projector, attended, q_width, &mut [(&self.out, &mut out)]);
        out
    }
}

impl ShortConv {
    /// Binds the short convolution of layer `index` under `prefix`. Its
    /// kernel is stored as `taps` weights for each channel.
    fn bind(projector: &Projector, prefix: &str, index: usize, width: usize) -> Result<ShortConv> {
        let name = |part: &str| layer_name(prefix, index, part);
        let kernel_name = name("conv_dw.weight");
        let taps = match projector.gguf().tensor(&kernel_name) {
            Some(tensor) if tensor.dims.len() == 2 && tensor.dims[1] == width => tensor.dims[0],
            _ => 0,
        };
        if taps == 0 {
            return Err(Error::format(format!(
                "{kernel_name} is not a kernel of {width} channels"
            )));
        }
        Ok(ShortConv {
            into: projector.linear(&name("conv_pw1"), 3 * width, width)?,
            kernel: projector.vector(&kernel_name, taps * width)?,
            taps,
            out: projector.linear(&name("conv_pw2"), width, width)?,
        })
    }

    /// How many rows before the first one the convolution reads.
    pub(super) fn history(&self) -> usize {
        self.taps - 1
    }

    /// The convolution of the rows of `x`, `width` wide, which follow the
    /// rows of `tail`: the last [`history`](Self::history) products `b * x`
    /// before them, zeros before the first row of a stream. `tail` becomes
    /// the last of them, for the rows that follow.
    pub(super) fn run(
        &self,
        projector: &Projector,
        x: &[f32],
        width: usize,
        tail: &mut [f32],
    ) -> Vec<f32> {
        let n = x.len() / width;
        let mut bcx = vec![0.0f32; n * 3 * width];
        multiply(projector, x, width, &mut [(&self.into, &mut bcx)]);
        // The products `b * x`, after the tail.
        let history = self.history();
        let mut bx = tail.to_vec();
        bx.reserve(n * width);
        for parts in bcx.chunks(3 * width) {
            let (b, rest) = parts.split_at(width);
            bx.extend(b.iter().zip(&rest[width..]).map(|(b, x)| b * x));
        }
        let mut mixed = vec![0.0f32; n * width];
        for (t, row) in mixed.chunks_mut(width).enumerate() {
            let c = &bcx[t * 3 * width + width..][..width];
            for (channel, out) in row.iter_mut().enumerate() {
                let weights = &self.kernel[channel * self.taps..][..self.taps];
                let mut sum = 0.0f32;
                // Row `t` of `x` is row `t + history` of `bx`, and the
                // kernel's first weight reads `history` rows before it.
                for (tap, weight) in weights.iter().enumerate() {
                    sum += weight * bx[(t + tap) * width + channel];
                }
                *out = c[channel] * sum;
            }
        }
        tail.copy_from_slice(&bx[(bx.len() / width - history) * width..]);
        let mut out = vec![0.0f32; n * width];
        multiply(projector, &mixed, width, &mut [(&self.out, &mut out)]);
        out
    }
}

/// NEOX's rope on each head of the rows of `rows`, `width` wide, the first
/// in place `first`: the first half of a head pairs with the second, and
/// pair `i` turns by `place * ROPE_BASE^(-2i / head_dim)`. The angles are
/// computed as ggml computes them, each from the one before.
fn rope(rows: &mut [f32], width: usize, head_dim: usize, first: usize) {
    let half = head_dim / 2;
    let step = ROPE_BASE.powf(-2.0 / head_dim as f32);
    let mut angles = Vec::with_capacity(half);
    for (index, row) in rows.chunks_mut(width).enumerate() {
        angles.clear();
        let mut theta = (first + index) as f32;
        for _ in 0..half {
            angles.push((theta.cos(), theta.sin()));
            theta *= step;
        }
        for head in row.chunks_mut(head_dim) {
            let (low, high) = head.split_at_mut(half);
            for ((a, b), &(cos, sin)) in low.iter_mut().zip(high).zip(&angles) {
                let (x0, x1) = (*a, *b);
                *a = x0 * cos - x1 * sin;
                *b = x0 * sin + x1 * cos;
            }
        }
    }
}

/// How the codes of a frame are drawn from their logits: LFM3-Omni's
/// `audio_*` settings, which llama.cpp's converter writes into the file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Sampling {
    /// Zero or less picks the most likely code.
    pub temperature: f32,
    /// Only the codes that score at least the `top_k`-th best, for more
    /// than zero.
    pub top_k: usize,
    /// The penalty on the codes a codebook took in the last `window` frames.
    pub penalty: f32,
    pub window: usize,
}

/// What the depth decoder makes of one step of the language model.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Frame {
    /// The code of each codebook.
    Codes(Vec<u32>),
    /// The end of the speech: some codebook drew its last code.
    End,
}

/// LFM3's depth decoder.
pub(crate) struct DepthDecoder {
    /// The language model's hidden state to a row of each codebook.
    project: Linear,
    /// What a row adds for a code that is not known yet.
    mask: Vec<f32>,
    /// Every codebook's embeddings, `vocab` rows each: what a known code
    /// adds to its row, and the head of its logits.
    embeddings: Linear,
    layers: Vec<(Layer, Attention)>,
    /// The final norm, and each codebook's norm before its head.
    norm: Vec<f32>,
    head_norms: Vec<f32>,
    /// Every codebook's codes in the language model's width, `vocab` rows
    /// each: their sum is what the model reads after the frame.
    feedback: Linear,
    codebooks: usize,
    /// The codes of each codebook, the end of the speech the last.
    vocab: usize,
    width: usize,
    /// The width of the language model's hidden state.
    input: usize,
    eps: f32,
    sampling: Sampling,
}

impl DepthDecoder {
    /// Binds the depth decoder of a file whose generator of sounds is
    /// `lfm3a_gen`. Its settings are under `clip.gen.audio.`, its tensors
    /// under `a.gen.code.`.
    pub(crate) fn bind(projector: &Projector) -> Result<DepthDecoder> {
        let file = projector.gguf();
        let key = |name: &str| format!("clip.gen.audio.{name}");
        let number = |name: &str| match file.get_usize(&key(name)) {
            Some(value) if value > 0 && value <= 1 << 20 => Ok(value),
            _ => Err(Error::format(format!(
                "{} is missing or out of range",
                key(name)
            ))),
        };
        let (width, input, layers) = (
            number("embedding_length")?,
            number("projection_dim")?,
            number("block_count")?,
        );
        let eps = file
            .get_f32(&key("attention.layer_norm_epsilon"))
            .filter(|eps| eps.is_finite() && *eps >= 0.0)
            .unwrap_or(1e-5);
        // The embeddings are a table of each codebook's codes, codebook
        // after codebook.
        let name = "a.gen.code.embd.weight";
        let (vocab, codebooks) = match file.tensor(name) {
            Some(tensor) if tensor.dims.len() == 3 && tensor.dims[0] == width => {
                (tensor.dims[1], tensor.dims[2])
            }
            _ => {
                return Err(Error::format(format!(
                    "{name} is not a table of codes {width} wide"
                )));
            }
        };
        if vocab < 2 || codebooks == 0 || codebooks % PASSES != 0 || codebooks > 1 << 10 {
            return Err(Error::unsupported(format!(
                "a depth decoder of {codebooks} codebooks of {vocab} codes"
            )));
        }
        let rows = codebooks * vocab;
        let mut bound = Vec::with_capacity(layers);
        for index in 0..layers {
            let layer = Layer::bind(projector, "a.gen.code", index, width)?;
            let attention = match Mixer::bind(projector, "a.gen.code", index, width)? {
                Mixer::Attention(attention) => *attention,
                Mixer::Conv(_) => {
                    return Err(Error::unsupported(
                        "a depth decoder with convolutions: its rows see each other",
                    ));
                }
            };
            bound.push((layer, attention));
        }
        // The heads that llama.cpp reads from the settings must be the
        // file's.
        let heads = file.get_usize(&key("attention.head_count"));
        if bound
            .iter()
            .any(|(_, attention)| Some(attention.heads) != heads)
        {
            return Err(Error::format(
                "the depth decoder's heads differ from its maps",
            ));
        }
        Ok(DepthDecoder {
            project: projector.linear("a.gen.code.proj_in", codebooks * width, input)?,
            mask: projector.vector("a.gen.code.mask_embd", width)?,
            embeddings: vit::matrix_of(projector, name, rows)?,
            layers: bound,
            norm: projector.vector("a.gen.code.output_norm.weight", width)?,
            head_norms: projector.vector("a.gen.code.head_norm.weight", codebooks * width)?,
            feedback: projector.linear("a.gen.code.out_embd", rows, input)?,
            codebooks,
            vocab,
            width,
            input,
            eps,
            sampling: sampling_of(projector),
        })
    }

    /// The number of codebooks of a frame.
    pub(crate) fn codebooks(&self) -> usize {
        self.codebooks
    }

    /// The number of codes of each codebook, the end of the speech counted.
    pub(crate) fn vocab(&self) -> usize {
        self.vocab
    }

    /// The code that ends the speech, the last of every codebook.
    pub(crate) fn end_code(&self) -> u32 {
        (self.vocab - 1) as u32
    }

    /// The width of the language model's hidden state, and of what it reads
    /// after a frame.
    pub(crate) fn input_width(&self) -> usize {
        self.input
    }

    /// How the file says to draw the codes.
    pub(crate) fn sampling(&self) -> Sampling {
        self.sampling
    }

    /// The row of each codebook that the language model's hidden state
    /// makes, which every pass of a frame starts from: the map runs once a
    /// frame, not once a pass.
    pub(crate) fn slots(&self, projector: &Projector, hidden: &[f32]) -> Result<Vec<f32>> {
        if hidden.len() != self.input {
            return Err(Error::invalid(format!(
                "the hidden state has {} numbers, the depth decoder reads {}",
                hidden.len(),
                self.input
            )));
        }
        let mut slots = vec![0.0f32; self.codebooks * self.width];
        multiply(
            projector,
            hidden,
            self.input,
            &mut [(&self.project, &mut slots)],
        );
        Ok(slots)
    }

    /// One pass: the logits of the codebooks in `wanted`, one row of
    /// [`vocab`](Self::vocab) for each in that order, from the rows of
    /// [`slots`](Self::slots) and the codes `known` so far (`None` where a
    /// codebook's is not).
    pub(crate) fn logits(
        &self,
        projector: &Projector,
        slots: &[f32],
        known: &[Option<u32>],
        wanted: &[usize],
    ) -> Result<Vec<f32>> {
        let (d, eps) = (self.width, self.eps);
        let fits = slots.len() == self.codebooks * d
            && known.len() == self.codebooks
            && known
                .iter()
                .flatten()
                .all(|&code| (code as usize) < self.vocab)
            && wanted.iter().all(|&book| book < self.codebooks);
        if !fits {
            return Err(Error::invalid(
                "the rows or codes do not fit the depth decoder",
            ));
        }
        let map = projector.gguf().mapping();
        let mut x = slots.to_vec();
        let mut embedding = vec![0.0f32; d];
        for (book, (row, code)) in x.chunks_mut(d).zip(known).enumerate() {
            let adds = match code {
                Some(code) => {
                    let at = book * self.vocab + *code as usize;
                    read_row(map, &self.embeddings.matrix, at, &mut embedding);
                    &embedding
                }
                None => &self.mask,
            };
            vit::add(row, adds);
        }
        // Every row sees every other: the codes of a frame are predicted
        // together.
        let n = self.codebooks;
        for (layer, attention) in &self.layers {
            let normed = layer.mixer_input(&x, eps);
            let projected = attention.project(projector, &normed, d, eps, 0);
            let attended =
                attention.attend(&projected, &projected.keys, &projected.values, |_| 0..n);
            let mixed = attention.output(projector, &attended);
            layer.finish(projector, &mut x, mixed, eps);
        }
        let mut logits = vec![0.0f32; wanted.len() * self.vocab];
        for (&book, out) in wanted.iter().zip(logits.chunks_mut(self.vocab)) {
            let mut row = x[book * d..(book + 1) * d].to_vec();
            vit::rms_norm(&mut row, &self.norm, eps);
            vit::rms_norm(&mut row, &self.head_norms[book * d..(book + 1) * d], eps);
            let head = self.embeddings.part(book * self.vocab, self.vocab);
            multiply(projector, &row, d, &mut [(&head, out)]);
        }
        Ok(logits)
    }

    /// What the language model reads after a frame of `codes`: the sum of
    /// each codebook's row for its code.
    pub(crate) fn feedback(&self, projector: &Projector, codes: &[u32]) -> Result<Vec<f32>> {
        if codes.len() != self.codebooks || codes.iter().any(|&code| code as usize >= self.vocab) {
            return Err(Error::invalid("the codes do not fit the depth decoder"));
        }
        let map = projector.gguf().mapping();
        let mut sum = vec![0.0f32; self.input];
        let mut row = vec![0.0f32; self.input];
        for (book, &code) in codes.iter().enumerate() {
            read_row(
                map,
                &self.feedback.matrix,
                book * self.vocab + code as usize,
                &mut row,
            );
            vit::add(&mut sum, &row);
        }
        Ok(sum)
    }

    /// The codes of one frame, drawn as LFM3-Omni's `generate` draws them.
    /// The codebooks are revealed in passes of a third of them, in `order`
    /// (a random order of all of them, which the caller draws: llama.cpp
    /// shuffles with its random generator before the frame). Each pass's
    /// logits see the codes before it, and the codebooks of the pass are
    /// drawn from them in turn, after the penalty on what each took in the
    /// frames of `history` (frame after frame, the end left out).
    /// `uniform` gives a number in `[0, 1)` for each code drawn at a
    /// temperature, as llama.cpp's `std::uniform_real_distribution` does.
    pub(crate) fn frame(
        &self,
        projector: &Projector,
        hidden: &[f32],
        order: &[usize],
        history: &[u32],
        sampling: &Sampling,
        uniform: &mut dyn FnMut() -> f64,
    ) -> Result<Frame> {
        let n = self.codebooks;
        let mut seen = vec![false; n];
        let permutation = order.len() == n
            && order
                .iter()
                .all(|&book| book < n && !std::mem::replace(&mut seen[book], true));
        if !permutation || history.len() % n != 0 {
            return Err(Error::invalid(
                "the order or the history does not fit the codebooks",
            ));
        }
        let slots = self.slots(projector, hidden)?;
        let mut known: Vec<Option<u32>> = vec![None; n];
        for picks in order.chunks(n / PASSES) {
            let mut logits = self.logits(projector, &slots, &known, picks)?;
            for (&book, row) in picks.iter().zip(logits.chunks_mut(self.vocab)) {
                penalize(row, history, book, n, sampling);
                known[book] = Some(choose(row, sampling, uniform));
            }
        }
        let codes: Vec<u32> = known.into_iter().flatten().collect();
        match codes.contains(&self.end_code()) {
            true => Ok(Frame::End),
            false => Ok(Frame::Codes(codes)),
        }
    }
}

/// The sampling settings of the file, with LFM3-Omni's where it has none, as
/// llama.cpp reads them.
fn sampling_of(projector: &Projector) -> Sampling {
    let file = projector.gguf();
    let key = |name: &str| format!("clip.gen.audio.sampling.{name}");
    let float = |name: &str, default: f32| {
        file.get_f32(&key(name))
            .filter(|value| value.is_finite())
            .unwrap_or(default)
    };
    Sampling {
        temperature: float("temp", 0.4),
        top_k: file.get_usize(&key("top_k")).unwrap_or(0),
        penalty: float("penalty_repeat", 1.2),
        window: file.get_usize(&key("penalty_last_n")).unwrap_or(64),
    }
}

/// The penalty on the codes codebook `book` took in the last frames of
/// `history`, each code once: a positive logit is divided by it and a
/// negative one multiplied, as CTRL's penalty does.
///
/// llama.cpp applies it only for a penalty above one. LFM3-Omni's code
/// applies any positive one but one (`RepetitionPenaltyLogitsProcessor`),
/// and so this does. It refuses the others, which this leaves out.
fn penalize(
    logits: &mut [f32],
    history: &[u32],
    book: usize,
    codebooks: usize,
    sampling: &Sampling,
) {
    let penalty = sampling.penalty;
    if penalty == 1.0 || penalty <= 0.0 || sampling.window == 0 {
        return;
    }
    let frames = history.len() / codebooks;
    let first = frames - frames.min(sampling.window);
    let mut seen = vec![false; logits.len()];
    for frame in first..frames {
        let code = history[frame * codebooks + book] as usize;
        if code < logits.len() && !std::mem::replace(&mut seen[code], true) {
            let logit = &mut logits[code];
            *logit = match *logit > 0.0 {
                true => *logit / penalty,
                false => *logit * penalty,
            };
        }
    }
}

/// A code drawn from `logits`: the first of the best at no temperature;
/// otherwise from the softmax of the logits over the temperature, among the
/// codes that score at least the `top_k`-th best (ties kept). The draw walks
/// the weights in double precision with one number from `uniform`, as
/// llama.cpp's loop does, so that the same random numbers give its codes.
///
/// A code of no weight is never drawn, as with LFM3-Omni's `multinomial`.
/// llama.cpp's walk stops at the first code when the number is exactly
/// zero, whatever that code's weight, and takes the end of the speech when
/// rounding leaves some of the number after the last code.
fn choose(logits: &[f32], sampling: &Sampling, uniform: &mut dyn FnMut() -> f64) -> u32 {
    let best = || {
        let mut best = 0;
        for (code, &logit) in logits.iter().enumerate() {
            if logit > logits[best] {
                best = code;
            }
        }
        best as u32
    };
    if sampling.temperature <= 0.0 || logits.is_empty() {
        return best();
    }
    let floor = match sampling.top_k {
        k if k > 0 && k < logits.len() => {
            let mut sorted = logits.to_vec();
            sorted.sort_unstable_by(|a, b| b.total_cmp(a));
            sorted[k - 1]
        }
        _ => f32::NEG_INFINITY,
    };
    let top = logits
        .iter()
        .fold(f32::NEG_INFINITY, |top, &logit| top.max(logit));
    let temperature = f64::from(sampling.temperature);
    let weights: Vec<f64> = logits
        .iter()
        .map(|&logit| match logit < floor {
            true => 0.0,
            false => (f64::from(logit - top) / temperature).exp(),
        })
        .collect();
    let mut left = uniform() * weights.iter().sum::<f64>();
    let mut last = 0;
    for (code, &weight) in weights.iter().enumerate() {
        if weight > 0.0 {
            left -= weight;
            last = code;
            if left <= 0.0 {
                return code as u32;
            }
        }
    }
    // Rounding can leave a little: the last code that could be drawn.
    // llama.cpp takes the last code of all there, which ends the speech.
    last as u32
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;

    /// Numbers that look random and are the same on every run, in a range
    /// of about `scale` around zero.
    pub(crate) struct Numbers(u32);

    impl Numbers {
        pub(crate) fn new(seed: u32) -> Numbers {
            Numbers(seed)
        }

        pub(crate) fn take(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((self.0 >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0 * scale
                })
                .collect()
        }
    }

    /// A file of a generator of sounds, opened as a projector. Until files
    /// that only speak are opened, it claims an encoder of sounds too,
    /// whose settings are all that is read of it.
    pub(crate) fn projector(build: impl FnOnce(&mut Builder)) -> Projector {
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        builder.bool("clip.has_audio_encoder", true);
        builder.string("clip.audio.projector_type", "lfm3a");
        for key in [
            "embedding_length",
            "feed_forward_length",
            "block_count",
            "attention.head_count",
        ] {
            builder.u32(&format!("clip.audio.{key}"), 4);
        }
        builder.bool("clip.has_gen_audio_encoder", true);
        builder.string("clip.gen.audio.projector_type", "lfm3a_gen");
        build(&mut builder);
        Projector::from_gguf(Gguf::from_bytes(builder.build()).unwrap(), 2).unwrap()
    }

    /// The tensors of an LFM3 layer under `prefix`, `width` wide: attention
    /// with `heads` heads of `head_dim` and `kv_heads` for keys and values,
    /// or a short convolution of `taps`, and the norms after each half
    /// where `sandwich`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn layer(
        builder: &mut Builder,
        numbers: &mut Numbers,
        prefix: &str,
        index: usize,
        width: usize,
        attention: Option<(usize, usize, usize)>,
        taps: usize,
        sandwich: bool,
    ) {
        let n_ff = 2 * width;
        let mut tensor = |part: &str, dims: &[usize], around: f32, scale: f32| {
            let values: Vec<f32> = numbers
                .take(dims.iter().product(), scale)
                .into_iter()
                .map(|value| value + around)
                .collect();
            let dims: Vec<u64> = dims.iter().map(|&dim| dim as u64).collect();
            builder.tensor_f32(&format!("{prefix}.blk.{index}.{part}"), &dims, &values);
        };
        tensor("ln1.weight", &[width], 1.0, 0.2);
        tensor("ln2.weight", &[width], 1.0, 0.2);
        if sandwich {
            tensor("attn_post_norm.weight", &[width], 1.0, 0.2);
            tensor("ffn_post_norm.weight", &[width], 1.0, 0.2);
        }
        let scale = 1.0 / (width as f32).sqrt();
        match attention {
            Some((heads, kv_heads, head_dim)) => {
                tensor("attn_q.weight", &[width, heads * head_dim], 0.0, scale);
                tensor("attn_k.weight", &[width, kv_heads * head_dim], 0.0, scale);
                tensor("attn_v.weight", &[width, kv_heads * head_dim], 0.0, scale);
                tensor("attn_gate.weight", &[width, heads], 0.0, scale);
                tensor("attn_out.weight", &[heads * head_dim, width], 0.0, scale);
                tensor("attn_q_norm.weight", &[head_dim], 1.0, 0.2);
                tensor("attn_k_norm.weight", &[head_dim], 1.0, 0.2);
            }
            None => {
                tensor("conv_pw1.weight", &[width, 3 * width], 0.0, scale);
                tensor("conv_dw.weight", &[taps, width], 0.0, 0.5);
                tensor("conv_pw2.weight", &[width, width], 0.0, scale);
            }
        }
        tensor("ffn_gate.weight", &[width, n_ff], 0.0, scale);
        tensor("ffn_up.weight", &[width, n_ff], 0.0, scale);
        tensor("ffn_down.weight", &[n_ff, width], 0.0, scale);
    }

    /// The plain math of an LFM3 layer, in double precision: an oracle for
    /// the depth decoder's and the codec's.
    pub(crate) mod plain {
        use crate::gguf::Gguf;

        /// Rows of numbers, `width` wide.
        pub(crate) type Rows = Vec<Vec<f64>>;

        /// The tensor `name` of `file` as numbers.
        pub(crate) fn values(file: &Gguf, name: &str) -> Vec<f64> {
            let tensor = file.tensor(name).unwrap_or_else(|| panic!("{name}"));
            let mut out = vec![0.0f32; tensor.n_elements()];
            crate::tensor::quant::dequantize_row(
                tensor.ty.unwrap(),
                file.tensor_data(tensor),
                &mut out,
            );
            out.into_iter().map(f64::from).collect()
        }

        /// `x` times the matrix `name`, stored a row of inputs for each
        /// output, plus its bias where it has one.
        pub(crate) fn map(file: &Gguf, name: &str, x: &[f64]) -> Vec<f64> {
            let weights = values(file, &format!("{name}.weight"));
            let outputs = weights.len() / x.len();
            let bias = file
                .tensor(&format!("{name}.bias"))
                .map(|_| values(file, &format!("{name}.bias")));
            (0..outputs)
                .map(|o| {
                    let sum: f64 = x
                        .iter()
                        .zip(&weights[o * x.len()..])
                        .map(|(a, b)| a * b)
                        .sum();
                    sum + bias.as_ref().map_or(0.0, |bias| bias[o])
                })
                .collect()
        }

        pub(crate) fn rms(x: &[f64], gains: &[f64], eps: f64) -> Vec<f64> {
            let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
            let scale = 1.0 / (mean + eps).sqrt();
            x.iter().zip(gains).map(|(v, g)| v * scale * g).collect()
        }

        /// NEOX's rope of a head at `place`, angles by the definition.
        fn rope(head: &mut [f64], place: usize) {
            let half = head.len() / 2;
            let base = f64::from(super::super::ROPE_BASE);
            for i in 0..half {
                let angle = place as f64 * base.powf(-2.0 * i as f64 / head.len() as f64);
                let (x0, x1) = (head[i], head[i + half]);
                head[i] = x0 * angle.cos() - x1 * angle.sin();
                head[i + half] = x0 * angle.sin() + x1 * angle.cos();
            }
        }

        /// The keys, values, queries and gates of a row at `place`.
        pub(crate) struct Row {
            pub keys: Vec<f64>,
            pub values: Vec<f64>,
            queries: Vec<f64>,
            gates: Vec<f64>,
        }

        /// The projections of a normed row of layer `index` under `prefix`.
        pub(crate) fn project(
            file: &Gguf,
            prefix: &str,
            index: usize,
            x: &[f64],
            place: usize,
            eps: f64,
        ) -> Row {
            let name = |part: &str| format!("{prefix}.blk.{index}.{part}");
            let q_norm = values(file, &name("attn_q_norm.weight"));
            let k_norm = values(file, &name("attn_k_norm.weight"));
            let head_dim = q_norm.len();
            let heads = |rows: Vec<f64>, gains: &[f64]| -> Vec<f64> {
                rows.chunks(head_dim)
                    .flat_map(|head| {
                        let mut head = rms(head, gains, eps);
                        rope(&mut head, place);
                        head
                    })
                    .collect()
            };
            let queries = heads(map(file, &name("attn_q"), x), &q_norm);
            let keys = heads(map(file, &name("attn_k"), x), &k_norm);
            let gates = map(file, &name("attn_gate"), x)
                .into_iter()
                .map(|g| 1.0 / (1.0 + (-g).exp()))
                .collect();
            Row {
                keys,
                values: map(file, &name("attn_v"), x),
                queries,
                gates,
            }
        }

        /// The attention of `row` to `others` (itself among them where it
        /// sees itself), mapped back to the layer's width.
        pub(crate) fn attend(
            file: &Gguf,
            prefix: &str,
            index: usize,
            row: &Row,
            others: &[&Row],
        ) -> Vec<f64> {
            let name = |part: &str| format!("{prefix}.blk.{index}.{part}");
            let head_dim = values(file, &name("attn_q_norm.weight")).len();
            let heads = row.queries.len() / head_dim;
            let kv_heads = row.keys.len() / head_dim;
            let mut out = vec![0.0; heads * head_dim];
            for head in 0..heads {
                let kv = head / (heads / kv_heads);
                let q = &row.queries[head * head_dim..][..head_dim];
                let scores: Vec<f64> = others
                    .iter()
                    .map(|other| {
                        let k = &other.keys[kv * head_dim..][..head_dim];
                        q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (head_dim as f64).sqrt()
                    })
                    .collect();
                let top = scores.iter().fold(f64::MIN, |a, &b| a.max(b));
                let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let sum: f64 = weights.iter().sum();
                for (other, weight) in others.iter().zip(&weights) {
                    for i in 0..head_dim {
                        out[head * head_dim + i] +=
                            weight / sum * other.values[kv * head_dim + i] * row.gates[head];
                    }
                }
            }
            map(file, &name("attn_out"), &out)
        }

        /// The products `b * x` of a convolution's map of a normed row,
        /// and its `c`.
        pub(crate) fn conv_inputs(
            file: &Gguf,
            prefix: &str,
            index: usize,
            x: &[f64],
        ) -> (Vec<f64>, Vec<f64>) {
            let bcx = map(file, &format!("{prefix}.blk.{index}.conv_pw1"), x);
            let width = x.len();
            let bx = (0..width).map(|i| bcx[i] * bcx[2 * width + i]).collect();
            (bx, bcx[width..2 * width].to_vec())
        }

        /// The convolution of the products `bx` of a row and the rows
        /// before it (`before[0]` the oldest, zeros for none), times the
        /// row's `c`, mapped back.
        pub(crate) fn conv(
            file: &Gguf,
            prefix: &str,
            index: usize,
            bx: &[&[f64]],
            c: &[f64],
        ) -> Vec<f64> {
            let name = |part: &str| format!("{prefix}.blk.{index}.{part}");
            let kernel = values(file, &name("conv_dw.weight"));
            let width = c.len();
            let taps = kernel.len() / width;
            let mut mixed = vec![0.0; width];
            for (channel, out) in mixed.iter_mut().enumerate() {
                // `bx` ends with the row's own; the last tap reads it.
                for tap in 0..taps {
                    let back = taps - 1 - tap;
                    if back < bx.len() {
                        *out += kernel[channel * taps + tap] * bx[bx.len() - 1 - back][channel];
                    }
                }
                *out *= c[channel];
            }
            map(file, &name("conv_pw2"), &mixed)
        }

        /// The network of layer `index`, on a row already normed.
        pub(crate) fn network(file: &Gguf, prefix: &str, index: usize, x: &[f64]) -> Vec<f64> {
            let name = |part: &str| format!("{prefix}.blk.{index}.{part}");
            let gate = map(file, &name("ffn_gate"), x);
            let up = map(file, &name("ffn_up"), x);
            let hidden: Vec<f64> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            map(file, &name("ffn_down"), &hidden)
        }

        /// The gains of the norm `part` of layer `index`, where it has one.
        pub(crate) fn gains(
            file: &Gguf,
            prefix: &str,
            index: usize,
            part: &str,
        ) -> Option<Vec<f64>> {
            let name = format!("{prefix}.blk.{index}.{part}.weight");
            file.tensor(&name).map(|_| values(file, &name))
        }

        /// A layer over `rows`, given how its mixer turns the normed rows
        /// into its output.
        pub(crate) fn layer(
            file: &Gguf,
            prefix: &str,
            index: usize,
            rows: &mut Rows,
            eps: f64,
            mix: impl FnOnce(&Rows) -> Rows,
        ) {
            let norm = gains(file, prefix, index, "ln1").unwrap();
            let normed: Rows = rows.iter().map(|row| rms(row, &norm, eps)).collect();
            let mixed = mix(&normed);
            let after = gains(file, prefix, index, "attn_post_norm");
            for (row, mixed) in rows.iter_mut().zip(mixed) {
                let mixed = match &after {
                    Some(gains) => rms(&mixed, gains, eps),
                    None => mixed,
                };
                row.iter_mut().zip(mixed).for_each(|(a, b)| *a += b);
            }
            let norm = gains(file, prefix, index, "ln2").unwrap();
            let after = gains(file, prefix, index, "ffn_post_norm");
            for row in rows.iter_mut() {
                let out = network(file, prefix, index, &rms(row, &norm, eps));
                let out = match &after {
                    Some(gains) => rms(&out, gains, eps),
                    None => out,
                };
                row.iter_mut().zip(out).for_each(|(a, b)| *a += b);
            }
        }
    }

    /// The shape of the tiny depth decoder of the tests.
    const WIDTH: usize = 8;
    const INPUT: usize = 6;
    const CODEBOOKS: usize = 6;
    const VOCAB: usize = 5;

    /// A tiny depth decoder: rows of 8, two layers with four heads of 4
    /// over two of keys and values, 6 codebooks of 5 codes, a language
    /// model 6 wide.
    fn decoder_file(builder: &mut Builder) {
        let mut numbers = Numbers::new(11);
        for (key, value) in [
            ("embedding_length", WIDTH),
            ("projection_dim", INPUT),
            ("block_count", 2),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("feed_forward_length", 2 * WIDTH),
        ] {
            builder.u32(&format!("clip.gen.audio.{key}"), value as u32);
        }
        builder.f32("clip.gen.audio.attention.layer_norm_epsilon", 1e-5);
        for index in 0..2 {
            layer(
                builder,
                &mut numbers,
                "a.gen.code",
                index,
                WIDTH,
                Some((4, 2, 4)),
                0,
                false,
            );
        }
        let mut tensor = |name: &str, dims: &[usize], around: f32, scale: f32| {
            let values: Vec<f32> = numbers
                .take(dims.iter().product(), scale)
                .into_iter()
                .map(|value| value + around)
                .collect();
            let dims: Vec<u64> = dims.iter().map(|&dim| dim as u64).collect();
            builder.tensor_f32(name, &dims, &values);
        };
        tensor(
            "a.gen.code.proj_in.weight",
            &[INPUT, CODEBOOKS * WIDTH],
            0.0,
            0.5,
        );
        tensor("a.gen.code.proj_in.bias", &[CODEBOOKS * WIDTH], 0.0, 0.1);
        tensor("a.gen.code.mask_embd", &[WIDTH], 0.0, 0.5);
        tensor(
            "a.gen.code.embd.weight",
            &[WIDTH, VOCAB, CODEBOOKS],
            0.0,
            1.0,
        );
        tensor("a.gen.code.output_norm.weight", &[WIDTH], 1.0, 0.2);
        tensor("a.gen.code.head_norm.weight", &[WIDTH, CODEBOOKS], 1.0, 0.2);
        tensor(
            "a.gen.code.out_embd.weight",
            &[INPUT, CODEBOOKS * VOCAB],
            0.0,
            1.0,
        );
    }

    /// The logits of every codebook by the plain math.
    fn plain_logits(file: &Gguf, hidden: &[f64], known: &[Option<u32>]) -> Vec<Vec<f64>> {
        use plain::*;
        let eps = 1e-5;
        let slots = map(file, "a.gen.code.proj_in", hidden);
        let table = values(file, "a.gen.code.embd.weight");
        let mask = values(file, "a.gen.code.mask_embd");
        let mut rows: Rows = (0..CODEBOOKS)
            .map(|book| {
                let adds = match known[book] {
                    Some(code) => table[(book * VOCAB + code as usize) * WIDTH..][..WIDTH].to_vec(),
                    None => mask.clone(),
                };
                (0..WIDTH)
                    .map(|i| slots[book * WIDTH + i] + adds[i])
                    .collect()
            })
            .collect();
        for index in 0..2 {
            layer(file, "a.gen.code", index, &mut rows, eps, |normed| {
                let projected: Vec<Row> = normed
                    .iter()
                    .enumerate()
                    .map(|(place, row)| project(file, "a.gen.code", index, row, place, eps))
                    .collect();
                let all: Vec<&Row> = projected.iter().collect();
                projected
                    .iter()
                    .map(|row| attend(file, "a.gen.code", index, row, &all))
                    .collect()
            });
        }
        let norm = values(file, "a.gen.code.output_norm.weight");
        let heads = values(file, "a.gen.code.head_norm.weight");
        (0..CODEBOOKS)
            .map(|book| {
                let row = rms(
                    &rms(&rows[book], &norm, eps),
                    &heads[book * WIDTH..][..WIDTH],
                    eps,
                );
                (0..VOCAB)
                    .map(|code| {
                        let embedding = &table[(book * VOCAB + code) * WIDTH..][..WIDTH];
                        row.iter().zip(embedding).map(|(a, b)| a * b).sum()
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn a_pass_gives_the_logits_of_the_plain_math() {
        let projector = projector(decoder_file);
        let decoder = DepthDecoder::bind(&projector).unwrap();
        assert_eq!(
            (decoder.codebooks(), decoder.vocab(), decoder.end_code()),
            (6, 5, 4)
        );
        let hidden = Numbers::new(5).take(INPUT, 1.0);
        let slots = decoder.slots(&projector, &hidden).unwrap();
        let hidden: Vec<f64> = hidden.iter().map(|&v| f64::from(v)).collect();
        // No code known, some known, and all but one.
        for known in [
            vec![None; CODEBOOKS],
            vec![Some(3), None, Some(0), None, Some(4), None],
            vec![Some(1), Some(2), Some(3), Some(4), None, Some(0)],
        ] {
            let expected = plain_logits(projector.gguf(), &hidden, &known);
            let wanted: Vec<usize> = (0..CODEBOOKS).rev().collect();
            let got = decoder.logits(&projector, &slots, &known, &wanted).unwrap();
            for (&book, row) in wanted.iter().zip(got.chunks(VOCAB)) {
                for (code, &logit) in row.iter().enumerate() {
                    let want = expected[book][code];
                    assert!(
                        (f64::from(logit) - want).abs() < 1e-4 * (1.0 + want.abs()),
                        "{known:?} codebook {book} code {code}: {logit} for {want}"
                    );
                }
            }
        }
        // What does not fit is refused.
        assert!(decoder.slots(&projector, &[0.0; INPUT + 1]).is_err());
        assert!(
            decoder
                .logits(&projector, &slots, &[Some(5); CODEBOOKS], &[0])
                .is_err()
        );
        assert!(
            decoder
                .logits(&projector, &slots, &[None; CODEBOOKS], &[6])
                .is_err()
        );
    }

    #[test]
    fn the_feedback_is_the_sum_of_the_codes_rows() {
        let projector = projector(decoder_file);
        let decoder = DepthDecoder::bind(&projector).unwrap();
        let codes = [0, 4, 2, 2, 1, 3];
        let got = decoder.feedback(&projector, &codes).unwrap();
        let table = plain::values(projector.gguf(), "a.gen.code.out_embd.weight");
        for (i, &value) in got.iter().enumerate() {
            let want: f64 = codes
                .iter()
                .enumerate()
                .map(|(book, &code)| table[(book * VOCAB + code as usize) * INPUT + i])
                .sum();
            assert!((f64::from(value) - want).abs() < 1e-5, "{value} for {want}");
        }
        assert!(decoder.feedback(&projector, &[0; CODEBOOKS - 1]).is_err());
        assert!(decoder.feedback(&projector, &[5; CODEBOOKS]).is_err());
    }

    #[test]
    fn a_frame_reveals_its_codes_in_passes() {
        let projector = projector(decoder_file);
        let decoder = DepthDecoder::bind(&projector).unwrap();
        // The settings llama.cpp would take from the file.
        assert_eq!(
            decoder.sampling(),
            Sampling {
                temperature: 0.4,
                top_k: 0,
                penalty: 1.2,
                window: 64
            }
        );
        let hidden = Numbers::new(9).take(INPUT, 1.0);
        let greedy = Sampling {
            temperature: 0.0,
            top_k: 0,
            penalty: 1.0,
            window: 0,
        };
        let order = [4, 1, 5, 0, 3, 2];
        let mut never = || -> f64 { panic!("greedy draws no numbers") };
        let frame = decoder
            .frame(&projector, &hidden, &order, &[], &greedy, &mut never)
            .unwrap();
        // The same by hand: each pass of two picks the best of its logits.
        let slots = decoder.slots(&projector, &hidden).unwrap();
        let mut known = vec![None; CODEBOOKS];
        for picks in order.chunks(2) {
            let logits = decoder.logits(&projector, &slots, &known, picks).unwrap();
            for (&book, row) in picks.iter().zip(logits.chunks(VOCAB)) {
                known[book] = Some(choose(row, &greedy, &mut || 0.0));
            }
        }
        let codes: Vec<u32> = known.into_iter().flatten().collect();
        match codes.contains(&decoder.end_code()) {
            true => assert_eq!(frame, Frame::End),
            false => assert_eq!(frame, Frame::Codes(codes)),
        }
        // An order that is not one of all the codebooks is refused.
        for bad in [
            &[0, 1, 2, 3, 4][..],
            &[0, 1, 2, 3, 4, 4],
            &[0, 1, 2, 3, 4, 6],
        ] {
            assert!(
                decoder
                    .frame(&projector, &hidden, bad, &[], &greedy, &mut || 0.0)
                    .is_err()
            );
        }
        assert!(
            decoder
                .frame(&projector, &hidden, &order, &[1; 5], &greedy, &mut || 0.0)
                .is_err()
        );
    }

    /// A few rows meet quantized maps as the matrix multiply of `gemm.rs`
    /// makes them meet: Q8_0, which is turned into floats here, and Q4_0,
    /// which the general decoder turns. Q8_0's rows are ggml's floats.
    #[test]
    fn a_few_rows_meet_quantized_maps_as_the_matrix_multiply_does() {
        use crate::tensor::f16::f32_to_f16;
        let (cols, outputs) = (96, 70);
        let mut numbers = Numbers::new(17);
        let mut bytes = |block_bytes: usize, quant_bytes: usize| -> Vec<u8> {
            let mut out = Vec::new();
            for _ in 0..outputs * cols / 32 {
                let scale = numbers.take(1, 0.05)[0];
                out.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
                let values = numbers.take(quant_bytes, 128.0);
                out.extend(values.iter().map(|&v| (v.clamp(-127.0, 127.0) as i8) as u8));
                assert_eq!(2 + quant_bytes, block_bytes);
            }
            out
        };
        let (q8, q4) = (bytes(34, 32), bytes(18, 16));
        let bias = numbers.take(outputs, 1.0);
        let projector = projector(|builder| {
            let dims = [cols as u64, outputs as u64];
            builder.tensor("q8.weight", &dims, 8, q8);
            builder.tensor_f32("q8.bias", &[outputs as u64], &bias);
            builder.tensor("q4.weight", &dims, 2, q4);
        });
        let map = projector.gguf().mapping();
        let q8 = projector.linear("q8", outputs, cols).unwrap();
        let (mut ours, mut general) = (vec![0.0f32; cols], vec![0.0f32; cols]);
        for row in 0..outputs {
            row_of(map, &q8.matrix, row, &mut ours);
            read_row(map, &q8.matrix, row, &mut general);
            assert_eq!(ours, general, "row {row}");
        }
        for name in ["q8", "q4"] {
            let linear = projector.linear(name, outputs, cols).unwrap();
            for n in [1, 5, 12, FEW] {
                let x = numbers.take(n * cols, 1.0);
                let (mut few, mut packed) = (vec![0.0f32; n * outputs], vec![0.0f32; n * outputs]);
                multiply(&projector, &x, cols, &mut [(&linear, &mut few)]);
                gemm::multiply(&projector, map, &x, cols, &linear, &mut packed);
                for (a, b) in few.iter().zip(&packed) {
                    assert!(
                        (a - b).abs() < 1e-4 * (1.0 + b.abs()),
                        "{name} of {n} rows: {a} for {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn codes_are_drawn_as_llama_cpp_draws_them() {
        let logits = [1.0f32, 3.0, 3.0, -2.0, 0.5];
        let at = |temperature: f32, top_k: usize, u: f64| {
            let sampling = Sampling {
                temperature,
                top_k,
                penalty: 1.0,
                window: 0,
            };
            choose(&logits, &sampling, &mut || u)
        };
        // The first of the best, at no temperature.
        assert_eq!(at(0.0, 0, 0.5), 1);
        // The weights in turn: e^-2, 1, 1, e^-5, e^-2.5 at a temperature of
        // one, about 0.135, 1, 1, 0.007 and 0.082 of 2.224.
        assert_eq!(at(1.0, 0, 0.0), 0);
        assert_eq!(at(1.0, 0, 0.05), 0);
        assert_eq!(at(1.0, 0, 0.1), 1);
        assert_eq!(at(1.0, 0, 0.6), 2);
        assert_eq!(at(1.0, 0, 0.97), 4);
        // The best two are tied, so the top one keeps both.
        assert_eq!(at(1.0, 1, 0.0), 1);
        assert_eq!(at(1.0, 1, 0.9), 2);
        // A cold draw all but picks the best.
        assert_eq!(at(0.01, 0, 0.3), 1);
    }

    #[test]
    fn the_penalty_falls_on_the_recent_codes_of_a_codebook() {
        let sampling = Sampling {
            temperature: 1.0,
            top_k: 0,
            penalty: 2.0,
            window: 2,
        };
        // Three frames of two codebooks. Codebook 1 took 3, then 0 twice;
        // the window sees the last two frames.
        let history = [9, 3, 9, 0, 9, 0];
        let mut logits = vec![4.0f32, -1.0, 2.0, 6.0];
        penalize(&mut logits, &history, 1, 2, &sampling);
        assert_eq!(logits, [2.0, -1.0, 2.0, 6.0]);
        let mut logits = vec![-4.0f32, 1.0, 2.0, 6.0];
        penalize(&mut logits, &history, 1, 2, &sampling);
        assert_eq!(logits, [-8.0, 1.0, 2.0, 6.0]);
        // A code past the logits is left alone; no penalty, no change.
        let mut logits = vec![4.0f32, 1.0];
        penalize(&mut logits, &history, 0, 2, &sampling);
        assert_eq!(logits, [4.0, 1.0]);
        for penalty in [1.0, 0.0, -2.0] {
            let off = Sampling {
                penalty,
                ..sampling
            };
            let mut logits = vec![4.0f32, -1.0];
            penalize(&mut logits, &history, 1, 2, &off);
            assert_eq!(logits, [4.0, -1.0]);
        }
        // One below one favors the codes, as LFM3-Omni's code has it.
        let favor = Sampling {
            penalty: 0.5,
            ..sampling
        };
        let mut logits = vec![4.0f32, -1.0];
        penalize(&mut logits, &history, 1, 2, &favor);
        assert_eq!(logits, [8.0, -1.0]);
    }

    /// A depth decoder of one layer and `codebooks` codebooks of 5 codes,
    /// its layer attention or a convolution, and its heads as `heads` says.
    fn odd_decoder(codebooks: usize, attention: bool, heads: u32) -> Projector {
        let mut numbers = Numbers::new(3);
        projector(|builder| {
            builder.u32("clip.gen.audio.embedding_length", 8);
            builder.u32("clip.gen.audio.projection_dim", 6);
            builder.u32("clip.gen.audio.block_count", 1);
            builder.u32("clip.gen.audio.attention.head_count", heads);
            let mixer = attention.then_some((4, 2, 4));
            layer(builder, &mut numbers, "a.gen.code", 0, 8, mixer, 3, false);
            let table = vec![0.0; 8 * 5 * codebooks];
            builder.tensor_f32("a.gen.code.embd.weight", &[8, 5, codebooks as u64], &table);
            builder.tensor_f32(
                "a.gen.code.proj_in.weight",
                &[6, 8 * codebooks as u64],
                &vec![0.0; 48 * codebooks],
            );
            builder.tensor_f32("a.gen.code.mask_embd", &[8], &[0.0; 8]);
            builder.tensor_f32("a.gen.code.output_norm.weight", &[8], &[1.0; 8]);
            builder.tensor_f32(
                "a.gen.code.head_norm.weight",
                &[8, codebooks as u64],
                &vec![1.0; 8 * codebooks],
            );
            builder.tensor_f32(
                "a.gen.code.out_embd.weight",
                &[6, 5 * codebooks as u64],
                &vec![0.0; 30 * codebooks],
            );
        })
    }

    #[test]
    fn broken_depth_decoders_are_refused() {
        assert!(DepthDecoder::bind(&odd_decoder(3, true, 4)).is_ok());
        // Codebooks that the passes do not divide.
        assert!(DepthDecoder::bind(&odd_decoder(4, true, 4)).is_err());
        // A convolution, where every row must see every other.
        assert!(DepthDecoder::bind(&odd_decoder(3, false, 4)).is_err());
        // Settings that contradict the maps.
        assert!(DepthDecoder::bind(&odd_decoder(3, true, 2)).is_err());
        // No table of codes at all.
        let empty = projector(|builder| {
            builder.u32("clip.gen.audio.embedding_length", 8);
            builder.u32("clip.gen.audio.projection_dim", 6);
            builder.u32("clip.gen.audio.block_count", 1);
        });
        assert!(DepthDecoder::bind(&empty).is_err());
    }
}
