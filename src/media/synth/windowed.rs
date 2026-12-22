//! The transformer inside the codecs of Qwen3-TTS and Fish Audio, decoders
//! and encoders alike: each row attends to the last rows of a window, its
//! own among them.
//!
//! ```text
//! x += s1 * out(attention(rope(q), rope(k), v))   of the RMS norm of x
//! x += s2 * down(silu(gate) * up)                 of the RMS norm of x
//! y  = rms_norm(x)                                after the last block
//! ```
//!
//! Places count every row since the first, and a row never looks ahead. So
//! rows may come a few at a time, with the keys and values of the last
//! window kept between ([`WindowState`]), and the result is that of a single
//! pass.

use super::super::{Projector, SharedOut, vit};
use super::dac::{map, multiply, scale_rows, vector_of};
use crate::error::{Error, Result};
use crate::model::Linear;

/// What a file does not say about its transformer: llama.cpp's constants
/// for the family, from `mtmd-model.cpp`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    /// Heads of attention, for queries and for keys.
    pub heads: usize,
    /// Rows a row attends to, its own among them (`sliding_window`).
    pub window: usize,
    /// The base of the rotary positions, and the epsilon of the RMS norms.
    pub rope_base: f64,
    pub eps: f32,
}

/// A block: attention and a SwiGLU network, each behind an RMS norm and
/// scaled before it is added.
struct Block {
    norm1: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    scale1: Vec<f32>,
    norm2: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
    scale2: Vec<f32>,
}

/// The transformer, bound to the tensors of a file.
pub(crate) struct Transformer {
    shape: Shape,
    blocks: Vec<Block>,
    output_norm: Vec<f32>,
    head_dim: usize,
}

/// What a transformer keeps between rows that come a few at a time: the
/// place of the next one, and the keys and values of the last rows of each
/// block.
#[derive(Clone)]
pub(crate) struct WindowState {
    position: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl Transformer {
    /// Binds the blocks `{prefix}.{i}` for each `i` of `layers`, and the
    /// norm `output_norm` after the last.
    pub(crate) fn bind(
        projector: &Projector,
        prefix: &str,
        layers: std::ops::Range<usize>,
        output_norm: &str,
        shape: Shape,
    ) -> Result<Transformer> {
        let blocks: Vec<Block> = layers
            .map(|i| Block::bind(projector, &format!("{prefix}.{i}")))
            .collect::<Result<_>>()?;
        let Some(first) = blocks.first() else {
            return Err(Error::format(format!("{prefix} has no blocks")));
        };
        let width = first.norm1.len();
        let head_dim = first.q.rows / shape.heads.max(1);
        let consistent = blocks.iter().all(|block| {
            block.q.rows == head_dim * shape.heads
                && block.k.rows == block.q.rows
                && block.v.rows == block.q.rows
                && block.q.matrix.cols == width
                && block.k.matrix.cols == width
                && block.v.matrix.cols == width
                && block.out.matrix.cols == block.q.rows
                && block.out.rows == width
        });
        if head_dim == 0 || head_dim % 2 != 0 || !consistent {
            return Err(Error::format(format!(
                "{prefix}'s blocks do not have the shape of their heads"
            )));
        }
        Ok(Transformer {
            shape,
            output_norm: projector.vector(output_norm, width)?,
            blocks,
            head_dim,
        })
    }

    /// The width of its rows.
    pub(crate) fn width(&self) -> usize {
        self.output_norm.len()
    }

    /// The state before any rows.
    pub(crate) fn state(&self) -> WindowState {
        WindowState {
            position: 0,
            keys: vec![Vec::new(); self.blocks.len()],
            values: vec![Vec::new(); self.blocks.len()],
        }
    }

    /// The transformer over the rows of `x`, after those `state` has seen,
    /// with its last norm. The state then holds these too.
    pub(crate) fn run(
        &self,
        projector: &Projector,
        state: &mut WindowState,
        mut x: Vec<f32>,
    ) -> Vec<f32> {
        let width = self.width();
        let n = x.len() / width;
        let (heads, head_dim, eps) = (self.shape.heads, self.head_dim, self.shape.eps);
        let qkv = heads * head_dim;
        let angles = rope_angles(state.position, n, head_dim, self.shape.rope_base);
        let keep = self.shape.window.saturating_sub(1);
        let caches = state.keys.iter_mut().zip(&mut state.values);
        for (block, (past_keys, past_values)) in self.blocks.iter().zip(caches) {
            let mut h = x.clone();
            h.chunks_mut(width)
                .for_each(|row| vit::rms_norm(row, &block.norm1, eps));
            let (mut q, mut k, mut v) =
                (vec![0.0; n * qkv], vec![0.0; n * qkv], vec![0.0; n * qkv]);
            vit::multiply(
                projector,
                &h,
                width,
                &mut [(&block.q, &mut q), (&block.k, &mut k), (&block.v, &mut v)],
            );
            rotate_halves(&mut q, &angles, head_dim);
            rotate_halves(&mut k, &angles, head_dim);
            // The keys and values of the rows before, then these.
            let past = past_keys.len() / qkv;
            past_keys.extend_from_slice(&k);
            past_values.extend_from_slice(&v);
            let mixed = self.attend(projector, &q, past_keys, past_values, past);
            let mut o = multiply(projector, &mixed, &block.out);
            scale_rows(&mut o, &block.scale1);
            vit::add(&mut x, &o);
            // Only the last rows of a window are attended to again.
            let total = past + n;
            if total > keep {
                past_keys.drain(..(total - keep) * qkv);
                past_values.drain(..(total - keep) * qkv);
            }
            h.copy_from_slice(&x);
            h.chunks_mut(width)
                .for_each(|row| vit::rms_norm(row, &block.norm2, eps));
            let n_ff = block.gate.rows;
            let (mut gate, mut up) = (vec![0.0; n * n_ff], vec![0.0; n * n_ff]);
            vit::multiply(
                projector,
                &h,
                width,
                &mut [(&block.gate, &mut gate), (&block.up, &mut up)],
            );
            for (gate, &up) in gate.iter_mut().zip(&up) {
                *gate = *gate / (1.0 + (-*gate).exp()) * up;
            }
            let mut down = multiply(projector, &gate, &block.down);
            scale_rows(&mut down, &block.scale2);
            vit::add(&mut x, &down);
        }
        state.position += n;
        x.chunks_mut(width)
            .for_each(|row| vit::rms_norm(row, &self.output_norm, eps));
        x
    }

    /// Attention of each new row's queries to the keys of the window that
    /// ends at it: the rows before, of which there are `past`, and then the
    /// new ones, every head apart.
    fn attend<'a>(
        &self,
        projector: &Projector,
        q: &'a [f32],
        keys: &'a [f32],
        values: &'a [f32],
        past: usize,
    ) -> Vec<f32> {
        let (heads, head_dim, window) = (self.shape.heads, self.head_dim, self.shape.window);
        let width = heads * head_dim;
        let n = q.len() / width;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; q.len()];
        let out_at = SharedOut(out.as_mut_ptr());
        projector.pool().run(n * heads, &|unit| {
            let (row, head) = (unit / heads, unit % heads);
            let at = past + row;
            let first = (at + 1).saturating_sub(window);
            // The head's floats in row `at` of `data`.
            let part =
                |data: &'a [f32], at: usize| &data[at * width + head * head_dim..][..head_dim];
            let query = part(q, row);
            let mut scores: Vec<f32> = (first..=at)
                .map(|key| {
                    let key = part(keys, key);
                    query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let top = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut sum = 0.0f32;
            for score in scores.iter_mut() {
                *score = (*score - top).exp();
                sum += *score;
            }
            let mut mixed = vec![0.0f32; head_dim];
            for (key, weight) in (first..=at).zip(&scores) {
                for (m, v) in mixed.iter_mut().zip(part(values, key)) {
                    *m += weight / sum * v;
                }
            }
            // SAFETY: each unit writes its own head of its own row.
            let target = unsafe { out_at.slice(row * width + head * head_dim, head_dim) };
            target.copy_from_slice(&mixed);
        });
        out
    }
}

impl Block {
    /// Binds the block whose tensors are under `name`.
    fn bind(projector: &Projector, name: &str) -> Result<Block> {
        let part = |what: &str| format!("{name}.{what}");
        let norm1 = vector_of(projector, &part("ln1.weight"))?;
        let width = norm1.len();
        Ok(Block {
            q: map(projector, &part("attn_q"))?,
            k: map(projector, &part("attn_k"))?,
            v: map(projector, &part("attn_v"))?,
            out: map(projector, &part("attn_out"))?,
            scale1: projector.vector(&part("ls1.weight"), width)?,
            norm2: projector.vector(&part("ln2.weight"), width)?,
            gate: map(projector, &part("ffn_gate"))?,
            up: map(projector, &part("ffn_up"))?,
            down: map(projector, &part("ffn_down"))?,
            scale2: projector.vector(&part("ls2.weight"), width)?,
            norm1,
        })
        .and_then(|block| {
            let fits = block.gate.matrix.cols == width
                && block.up.rows == block.gate.rows
                && block.up.matrix.cols == width
                && block.down.matrix.cols == block.gate.rows
                && block.down.rows == width;
            match fits {
                true => Ok(block),
                false => Err(Error::format(format!("{name}'s network does not fit it"))),
            }
        })
    }
}

/// The `(cos, sin)` of each pair of a head of `head_dim` for the places
/// `first..first + n`: pair `i` turns by the place times
/// `base^(-2i / head_dim)`.
fn rope_angles(first: usize, n: usize, head_dim: usize, base: f64) -> Vec<f32> {
    let pairs = head_dim / 2;
    let mut out = Vec::with_capacity(n * head_dim);
    for place in first..first + n {
        for pair in 0..pairs {
            let angle = place as f64 * base.powf(-2.0 * pair as f64 / head_dim as f64);
            let (sin, cos) = angle.sin_cos();
            out.push(cos as f32);
            out.push(sin as f32);
        }
    }
    out
}

/// Turns every head of every row by its row's angles, the first half of a
/// head paired with its second, as `rotate_half` does.
fn rotate_halves(rows: &mut [f32], angles: &[f32], head_dim: usize) {
    let n = angles.len() / head_dim;
    if n == 0 {
        return;
    }
    let width = rows.len() / n;
    let half = head_dim / 2;
    for (row, angles) in rows.chunks_mut(width).zip(angles.chunks(head_dim)) {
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
