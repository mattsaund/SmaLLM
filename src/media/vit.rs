//! The blocks of a vision transformer, which the image encoders share.
//!
//! An image is cut into patches, and each patch becomes a row. The blocks
//! are those of a text model without a cache: a norm, attention of every
//! row to every other (or to those of its window), a norm, and a network.
//! llama.cpp's `mtmd` builds them in `build_vit`, and the names of the
//! tensors here are its names.
//!
//! The multiplies are the engine's, in batches of [`CHUNK`] rows, which
//! keeps the rows a weight meets in the nearest caches. Attention splits
//! into units of a head and a few queries, one unit per thread at a time.

use std::ops::Range;

use super::Projector;
use crate::error::{Error, Result};
use crate::model::{Linear, Norm};
use crate::tensor::TensorType;

/// Rows multiplied together. A batch of an image has thousands, which
/// would not stay in a cache.
const CHUNK: usize = 64;

/// Queries that a unit of attention scores together.
const QUERIES: usize = 32;

/// The activation of the networks of the blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Activation {
    /// GELU, with tanh.
    Gelu,
    /// GELU's quick form, `x * sigmoid(1.702 x)`.
    GeluQuick,
    /// SiLU, `x * sigmoid(x)`.
    Silu,
}

/// One block's weights.
pub(crate) struct Block {
    norm1: Norm,
    norm2: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    up: Linear,
    gate: Option<Linear>,
    down: Linear,
}

/// The blocks of an encoder, and how they run.
pub(crate) struct Vit {
    pub width: usize,
    pub heads: usize,
    pub eps: f32,
    pub blocks: Vec<Block>,
    /// The norm after the last block, where there is one.
    pub post_norm: Option<Norm>,
    pub activation: Activation,
    /// Whether the norms are RMS norms rather than LayerNorm.
    pub rms: bool,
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
        if heads == 0 || width % heads != 0 {
            return Err(Error::format("the encoder's heads do not divide its width"));
        }
        let file = projector.gguf();
        let mut blocks = Vec::with_capacity(layers);
        for index in 0..layers {
            let name = |part: &str| format!("v.blk.{index}.{part}");
            let (q, k, v) = match file.tensor(&name("attn_qkv.weight")) {
                Some(_) => {
                    let qkv = projector.linear(&name("attn_qkv"), 3 * width, width)?;
                    (
                        qkv.part(0, width),
                        qkv.part(width, width),
                        qkv.part(2 * width, width),
                    )
                }
                None => (
                    projector.linear(&name("attn_q"), width, width)?,
                    projector.linear(&name("attn_k"), width, width)?,
                    projector.linear(&name("attn_v"), width, width)?,
                ),
            };
            // Some files name the two maps of the network the wrong way
            // round, as llama.cpp notes. The first one reads the width.
            let (mut up_name, mut down_name) = (name("ffn_up"), name("ffn_down"));
            let down = file.tensor(&format!("{down_name}.weight"));
            if down.is_some_and(|tensor| tensor.cols() == width && tensor.rows() == n_ff) {
                std::mem::swap(&mut up_name, &mut down_name);
            }
            let gate = match file.tensor(&name("ffn_gate.weight")) {
                Some(_) => Some(projector.linear(&name("ffn_gate"), n_ff, width)?),
                None => None,
            };
            blocks.push(Block {
                norm1: projector.norm(&name("ln1"), width)?,
                norm2: projector.norm(&name("ln2"), width)?,
                q,
                k,
                v,
                out: projector.linear(&name("attn_out"), width, width)?,
                up: projector.linear(&up_name, n_ff, width)?,
                gate,
                down: projector.linear(&down_name, width, n_ff)?,
            });
        }
        let post_norm = match file.tensor("v.post_ln.weight") {
            Some(_) => Some(projector.norm("v.post_ln", width)?),
            None => None,
        };
        Ok(Vit {
            width,
            heads,
            eps,
            blocks,
            post_norm,
            activation,
            rms: false,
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
        let mut h = vec![0.0f32; x.len()];
        let (mut q, mut k, mut v) = (vec![0.0; x.len()], vec![0.0; x.len()], vec![0.0; x.len()]);
        let mut attended = vec![0.0f32; x.len()];
        // The window of blocks that see the whole image.
        let whole_image = 0..n;
        for (index, block) in self.blocks.iter().enumerate() {
            self.norm(projector, x, &block.norm1, &mut h);
            multiply(
                projector,
                &h,
                d,
                &mut [(&block.q, &mut q), (&block.k, &mut k), (&block.v, &mut v)],
            );
            if let Some(rope) = pass.rope {
                let head_dim = d / self.heads;
                rotate_rows(&mut q, rope, head_dim);
                rotate_rows(&mut k, rope, head_dim);
            }
            let all = std::slice::from_ref(&whole_image);
            let windows: &[Range<usize>] = match pass.windows {
                Some((windows, whole)) if !whole[index] => windows,
                _ => all,
            };
            attend(projector, &q, &k, &v, self.heads, windows, &mut attended);
            multiply(projector, &attended, d, &mut [(&block.out, &mut h)]);
            add(x, &h);
            self.norm(projector, x, &block.norm2, &mut h);
            self.network(projector, block, &mut h);
            add(x, &h);
            if pass.taps.contains(&index) {
                tap(index, x)?;
            }
        }
        if let Some(norm) = &self.post_norm {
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

    /// The network of a block on the normalized rows `h`, in place, a few
    /// hundred rows at a time so that its wide middle stays small. With a
    /// gate, the activation of the gate times the up projection, as
    /// llama.cpp's `build_ffn` does. Without, the activation of the up
    /// projection alone.
    fn network(&self, projector: &Projector, block: &Block, h: &mut [f32]) {
        let (d, n_ff) = (self.width, block.up.rows);
        let rows = 256;
        let kernels = projector.kernels();
        let mut up = vec![0.0f32; rows * n_ff];
        let mut gate = vec![0.0f32; if block.gate.is_some() { rows * n_ff } else { 0 }];
        let ones = vec![1.0f32; n_ff];
        for chunk in h.chunks_mut(rows * d) {
            let count = chunk.len() / d;
            let up = &mut up[..count * n_ff];
            // What the activation is taken of, and what it is multiplied by.
            let (active, by): (&mut [f32], &[f32]) = match &block.gate {
                Some(gate_map) => {
                    let gate = &mut gate[..count * n_ff];
                    multiply(
                        projector,
                        chunk,
                        d,
                        &mut [(gate_map, &mut *gate), (&block.up, &mut *up)],
                    );
                    (gate, up)
                }
                None => {
                    multiply(projector, chunk, d, &mut [(&block.up, &mut *up)]);
                    (up, &ones)
                }
            };
            let gated = block.gate.is_some();
            for (index, row) in active.chunks_mut(n_ff).enumerate() {
                let by = match gated {
                    true => &by[index * n_ff..(index + 1) * n_ff],
                    false => by,
                };
                match self.activation {
                    Activation::Gelu => kernels.gelu_mul(row, by),
                    Activation::Silu => kernels.silu_mul(row, by),
                    Activation::GeluQuick => {
                        for (value, by) in row.iter_mut().zip(by) {
                            *value = *value / (1.0 + (-1.702 * *value).exp()) * by;
                        }
                    }
                }
            }
            let out = match &block.gate {
                Some(_) => &gate[..count * n_ff],
                None => &up[..count * n_ff],
            };
            multiply(projector, out, n_ff, &mut [(&block.down, chunk)]);
        }
    }
}

/// Multiplies the rows of `x`, `cols` wide, by each map of `targets`, in
/// chunks of [`CHUNK`] rows.
pub(crate) fn multiply(
    projector: &Projector,
    x: &[f32],
    cols: usize,
    targets: &mut [(&Linear, &mut [f32])],
) {
    let n = x.len() / cols;
    // Maps of floats meet many rows better in blocks of their own.
    let floats = |linear: &Linear| matches!(linear.matrix.ty, TensorType::F32 | TensorType::F16);
    if n >= CHUNK && targets.iter().all(|(linear, _)| floats(linear)) {
        for (linear, out) in targets.iter_mut() {
            multiply_floats(projector, x, cols, linear, out);
        }
        return;
    }
    for start in (0..n).step_by(CHUNK) {
        let end = (start + CHUNK).min(n);
        let mut parts: Vec<(&Linear, &mut [f32])> = targets
            .iter_mut()
            .map(|(linear, out)| {
                let rows = linear.rows;
                (*linear, &mut out[start * rows..end * rows])
            })
            .collect();
        projector.multiply(&x[start * cols..end * cols], cols, &mut parts);
    }
}

/// Weight rows that a unit of [`multiply_floats`] widens and meets rows
/// with, and the rows of `x` it meets them with.
const FLOAT_ROWS: usize = 16;
const FLOAT_VECTORS: usize = 256;

/// Multiplies the rows of `x` by a map of 16 or 32-bit floats. Each unit of
/// work widens a few rows of the map to 32 bits once, and meets a few
/// hundred rows of `x` with them, four at a time, which the engine's row by
/// row kernels do not share between rows of `x`.
fn multiply_floats(
    projector: &Projector,
    x: &[f32],
    cols: usize,
    linear: &Linear,
    out: &mut [f32],
) {
    let n = x.len() / cols;
    let rows = linear.rows;
    let matrix = &linear.matrix;
    let map = projector.gguf().mapping();
    let kernels = projector.kernels();
    let blocks = rows.div_ceil(FLOAT_ROWS);
    let chunks = n.div_ceil(FLOAT_VECTORS);
    let out_at = super::SharedOut(out.as_mut_ptr());
    let total = out.len();
    let slots: Vec<std::sync::Mutex<Vec<f32>>> = (0..projector.pool().threads())
        .map(|_| std::sync::Mutex::new(Vec::new()))
        .collect();
    projector
        .pool()
        .run_slotted(blocks * chunks, &|unit, slot| {
            let (block, chunk) = (unit % blocks, unit / blocks);
            let first = block * FLOAT_ROWS;
            let count = FLOAT_ROWS.min(rows - first);
            let vectors = chunk * FLOAT_VECTORS..((chunk + 1) * FLOAT_VECTORS).min(n);
            let mut widened = slots[slot]
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            widened.resize(count * cols, 0.0);
            for (index, row) in widened.chunks_mut(cols).enumerate() {
                let start = matrix.offset + (linear.first_row + first + index) * matrix.row_bytes;
                let bytes = &map.as_slice()[start..start + matrix.row_bytes];
                crate::tensor::quant::dequantize_row(matrix.ty, bytes, row);
            }
            let place = vectors.start * rows + first;
            let len = ((vectors.len() - 1) * rows + count).min(total - place);
            // SAFETY: each unit writes its own rows of its own vectors, `rows`
            // apart, and no other unit writes those.
            let scores = unsafe { out_at.slice(place, len) };
            let queries = &x[vectors.start * cols..vectors.end * cols];
            kernels.dot_rows(queries, &widened, cols, scores, rows);
        });
    if let Some(bias) = &linear.bias {
        for row in out.chunks_mut(rows) {
            add(row, bias);
        }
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

/// Turns each head of each row of `rows` by its row's angles: NEOX's
/// layout, the first half of a head paired with the second.
fn rotate_rows(rows: &mut [f32], rope: &[f32], head_dim: usize) {
    let n = rope.len() / head_dim;
    let width = rows.len() / n;
    let half = head_dim / 2;
    for (row, angles) in rows.chunks_mut(width).zip(rope.chunks(head_dim)) {
        for head in row.chunks_mut(head_dim) {
            let (low, high) = head.split_at_mut(half);
            for ((a, b), angle) in low.iter_mut().zip(high).zip(angles.chunks(2)) {
                let (x0, x1) = (*a, *b);
                *a = x0 * angle[0] - x1 * angle[1];
                *b = x0 * angle[1] + x1 * angle[0];
            }
        }
    }
}

/// What a thread of [`attend`] keeps between its units: the scaled
/// queries, their scores and what they mix.
type Buffers = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Attention of each row of `q` to the rows of `k` and `v` in its window,
/// every head apart, into `out`. Windows cover the rows in order.
fn attend(
    projector: &Projector,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    windows: &[Range<usize>],
    out: &mut [f32],
) {
    let n = windows.last().map_or(0, |window| window.end);
    let width = q.len() / n.max(1);
    let head_dim = width / heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    // Each head's keys and values together, row after row.
    let by_head = |x: &[f32]| {
        let mut out = vec![0.0f32; x.len()];
        for (row, values) in x.chunks(width).enumerate() {
            for (head, values) in values.chunks(head_dim).enumerate() {
                let at = (head * n + row) * head_dim;
                out[at..at + head_dim].copy_from_slice(values);
            }
        }
        out
    };
    let (keys, values) = (by_head(k), by_head(v));
    // Units: a head and up to `QUERIES` queries of one window.
    let mut units = Vec::new();
    for window in windows {
        for start in window.clone().step_by(QUERIES) {
            let queries = start..(start + QUERIES).min(window.end);
            for head in 0..heads {
                units.push((head, queries.clone(), window.clone()));
            }
        }
    }
    let kernels = projector.kernels();
    let out_at = super::SharedOut(out.as_mut_ptr());
    let slots: Vec<std::sync::Mutex<Buffers>> = (0..projector.pool().threads())
        .map(|_| std::sync::Mutex::default())
        .collect();
    projector.pool().run_slotted(units.len(), &|unit, slot| {
        let (head, queries, window) = &units[unit];
        let mut buffers = slots[slot].lock().unwrap_or_else(|p| p.into_inner());
        let (scaled, scores, mixed) = &mut *buffers;
        let (count, seen) = (queries.len(), window.len());
        scaled.clear();
        for row in queries.clone() {
            let query = &q[row * width + head * head_dim..row * width + (head + 1) * head_dim];
            scaled.extend(query.iter().map(|value| value * scale));
        }
        scores.clear();
        scores.resize(count * seen, 0.0);
        let keys = &keys[(head * n + window.start) * head_dim..(head * n + window.end) * head_dim];
        kernels.dot_rows(scaled, keys, head_dim, scores, seen);
        for row in scores.chunks_mut(seen) {
            kernels.softmax(row);
        }
        mixed.clear();
        mixed.resize(count * head_dim, 0.0);
        let values =
            &values[(head * n + window.start) * head_dim..(head * n + window.end) * head_dim];
        kernels.mix_rows(scores, values, head_dim, mixed, seen);
        for (index, row) in queries.clone().enumerate() {
            // SAFETY: each unit writes its own head of its own rows.
            let target = unsafe { out_at.slice(row * width + head * head_dim, head_dim) };
            target.copy_from_slice(&mixed[index * head_dim..(index + 1) * head_dim]);
        }
    });
}

/// A matrix of the file whose stored shape is not the one the multiply
/// reads: a convolution's kernel, `rows` of everything else.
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
    if rows == 0 || elements % rows != 0 || !matches!(ty, TensorType::F32 | TensorType::F16) {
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
