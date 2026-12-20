//! The small transformers inside synthesizers: blocks of an RMS norm,
//! attention with grouped keys and values, an RMS norm and a gated SiLU
//! network, as MiniCPM has them. VoxCPM2's local encoder and local DiT
//! attend both ways within short runs of rows, and its residual LM attends
//! to the rows before, whose keys and values it keeps.
//!
//! The rows are multiplied by the maps as floats, whatever the weights are
//! stored as ([`vit::multiply`]). Attention is computed in floats too, where
//! llama.cpp rounds the keys and values to 16 bits for flash attention and
//! for the caches of the models it builds of an mmproj file's tensors.

use std::ops::Range;

use super::super::vit;
use super::super::{Projector, SharedOut};
use crate::error::{Error, Result};
use crate::model::Linear;

/// How the tensors of a block are named under its prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Naming {
    /// mtmd's: `ln1`, `attn_q`, `attn_k`, `attn_v`, `attn_out`, `ln2`.
    Mtmd,
    /// libllama's, for the stacks that llama.cpp loads as text models:
    /// `attn_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_norm`.
    Llama,
}

/// The widths of a stack.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shape {
    /// The width of the rows.
    pub width: usize,
    /// The heads of the queries, and those of the keys and values, which
    /// groups of query heads share.
    pub heads: usize,
    pub kv_heads: usize,
    /// The width of a head, which need not be the width over the heads.
    pub head_dim: usize,
    /// The epsilon of the RMS norms.
    pub eps: f32,
}

impl Shape {
    /// The width of the queries, and of the keys and values.
    fn inner(&self) -> (usize, usize) {
        (self.heads * self.head_dim, self.kv_heads * self.head_dim)
    }
}

/// One block's weights.
struct Block {
    attn_norm: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    ffn_norm: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// A stack of blocks and the norm after them.
pub(super) struct Stack {
    blocks: Vec<Block>,
    norm: Vec<f32>,
    shape: Shape,
}

/// The keys and values of the rows that a stack read with
/// [`Stack::causal`], for each block, a row after another.
#[derive(Default)]
pub(super) struct Cache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    rows: usize,
}

impl Cache {
    /// The rows it holds.
    pub fn rows(&self) -> usize {
        self.rows
    }
}

/// How the rows of a pass attend.
enum Attention<'a> {
    /// Each row to every row of its window, both ways.
    Windows(&'a [Range<usize>]),
    /// Each row to the rows of the cache and to itself and those before it.
    Causal(&'a mut Cache),
}

impl Stack {
    /// Binds the blocks under `{prefix}.blk.` and the norm `{norm}.weight`,
    /// as many blocks as the file has, of the widths of `shape`. The widths
    /// of the networks come from their tensors.
    pub fn bind(
        projector: &Projector,
        prefix: &str,
        naming: Naming,
        norm: &str,
        shape: Shape,
    ) -> Result<Stack> {
        let (inner, kv_inner) = shape.inner();
        let width = shape.width;
        if shape.heads == 0 || shape.kv_heads == 0 || shape.heads % shape.kv_heads != 0 {
            return Err(Error::format(format!(
                "the heads of {prefix} do not group: {} for {} keys",
                shape.heads, shape.kv_heads
            )));
        }
        let names = match naming {
            Naming::Mtmd => ["ln1", "attn_out", "ln2"],
            Naming::Llama => ["attn_norm", "attn_output", "ffn_norm"],
        };
        let file = projector.gguf();
        let mut blocks = Vec::new();
        loop {
            let name = |part: &str| format!("{prefix}.blk.{}.{part}", blocks.len());
            if file.tensor(&name("attn_q.weight")).is_none() {
                break;
            }
            let n_ff = file
                .tensor(&name("ffn_gate.weight"))
                .map_or(0, |tensor| tensor.rows());
            blocks.push(Block {
                attn_norm: projector.vector(&name(&format!("{}.weight", names[0])), width)?,
                q: projector.linear(&name("attn_q"), inner, width)?,
                k: projector.linear(&name("attn_k"), kv_inner, width)?,
                v: projector.linear(&name("attn_v"), kv_inner, width)?,
                out: projector.linear(&name(names[1]), width, inner)?,
                ffn_norm: projector.vector(&name(&format!("{}.weight", names[2])), width)?,
                gate: projector.linear(&name("ffn_gate"), n_ff, width)?,
                up: projector.linear(&name("ffn_up"), n_ff, width)?,
                down: projector.linear(&name("ffn_down"), width, n_ff)?,
            });
        }
        if blocks.is_empty() {
            return Err(Error::format(format!(
                "missing tensor: {prefix}.blk.0.attn_q.weight"
            )));
        }
        Ok(Stack {
            blocks,
            norm: projector.vector(&format!("{norm}.weight"), width)?,
            shape,
        })
    }

    /// Its widths.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// A cache of no rows for [`causal`](Self::causal).
    pub fn cache(&self) -> Cache {
        Cache {
            keys: vec![Vec::new(); self.blocks.len()],
            values: vec![Vec::new(); self.blocks.len()],
            rows: 0,
        }
    }

    /// Runs the blocks over the rows of `x` in place, each row attending to
    /// every row of its window both ways, and the norm after them. `rope`,
    /// where given, turns each row's queries and keys by its angles
    /// ([`rope_table`]).
    pub fn windows(
        &self,
        projector: &Projector,
        x: &mut [f32],
        windows: &[Range<usize>],
        rope: Option<&[f32]>,
    ) {
        self.run(projector, x, Attention::Windows(windows), rope);
    }

    /// Runs the blocks over the rows of `x` in place, each row attending to
    /// those of `cache` and to the rows of `x` up to itself, and the norm
    /// after them. The rows' keys and values join the cache.
    pub fn causal(&self, projector: &Projector, x: &mut [f32], cache: &mut Cache) {
        if cache.keys.len() != self.blocks.len() {
            *cache = self.cache();
        }
        self.run(projector, x, Attention::Causal(cache), None);
    }

    /// The pass of [`windows`](Self::windows) and [`causal`](Self::causal).
    fn run(
        &self,
        projector: &Projector,
        x: &mut [f32],
        mut attention: Attention<'_>,
        rope: Option<&[f32]>,
    ) {
        let shape = self.shape;
        let (d, eps) = (shape.width, shape.eps);
        let (inner, kv_inner) = shape.inner();
        let n = x.len() / d;
        let mut h = vec![0.0f32; n * d];
        let (mut q, mut k, mut v) = (
            vec![0.0; n * inner],
            vec![0.0; n * kv_inner],
            vec![0.0; n * kv_inner],
        );
        let mut attended = vec![0.0f32; n * inner];
        let kernels = projector.kernels();
        for (index, block) in self.blocks.iter().enumerate() {
            norm_rows(x, &block.attn_norm, eps, &mut h);
            multiply(
                projector,
                &h,
                d,
                &mut [(&block.q, &mut q), (&block.k, &mut k), (&block.v, &mut v)],
            );
            if let Some(rope) = rope {
                rotate(&mut q, rope, shape.head_dim);
                rotate(&mut k, rope, shape.head_dim);
            }
            match &mut attention {
                Attention::Windows(windows) => attend(
                    projector,
                    &shape,
                    &q,
                    &k,
                    &v,
                    &Span::Windows(windows),
                    &mut attended,
                ),
                Attention::Causal(cache) => {
                    let first = cache.rows;
                    cache.keys[index].extend_from_slice(&k);
                    cache.values[index].extend_from_slice(&v);
                    let span = Span::Causal { first };
                    attend(
                        projector,
                        &shape,
                        &q,
                        &cache.keys[index],
                        &cache.values[index],
                        &span,
                        &mut attended,
                    );
                }
            }
            multiply(projector, &attended, inner, &mut [(&block.out, &mut h)]);
            vit::add(x, &h);
            norm_rows(x, &block.ffn_norm, eps, &mut h);
            let n_ff = block.gate.rows;
            let (mut gate, mut up) = (vec![0.0f32; n * n_ff], vec![0.0f32; n * n_ff]);
            multiply(
                projector,
                &h,
                d,
                &mut [(&block.gate, &mut gate), (&block.up, &mut up)],
            );
            for (gate, up) in gate.chunks_mut(n_ff).zip(up.chunks(n_ff)) {
                kernels.silu_mul(gate, up);
            }
            multiply(projector, &gate, n_ff, &mut [(&block.down, &mut h)]);
            vit::add(x, &h);
        }
        if let Attention::Causal(cache) = attention {
            cache.rows += n;
        }
        let input = x.to_vec();
        norm_rows(&input, &self.norm, eps, x);
    }
}

/// The RMS norm of each row of `x` into `out`, times the gains.
fn norm_rows(x: &[f32], gain: &[f32], eps: f32, out: &mut [f32]) {
    out.copy_from_slice(x);
    for row in out.chunks_mut(gain.len()) {
        vit::rms_norm(row, gain, eps);
    }
}

/// Which keys each row's query meets.
enum Span<'a> {
    /// Those of its window.
    Windows(&'a [Range<usize>]),
    /// Those of the cache before the rows, `first` of them, and those of
    /// the rows up to its own.
    Causal { first: usize },
}

/// Attention of the queries `q` to `keys` and `values`, one head at a time:
/// the softmax of the scaled scores, then the sum of the values they weigh,
/// into `out`, a row of the queries' width for each query. Each head of keys
/// serves a group of query heads. A unit of work is a head of a window, or
/// a head of a row for causal attention.
fn attend(
    projector: &Projector,
    shape: &Shape,
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    span: &Span<'_>,
    out: &mut [f32],
) {
    let (inner, kv_inner) = shape.inner();
    let (heads, head_dim) = (shape.heads, shape.head_dim);
    let group = heads / shape.kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let n = q.len() / inner;
    // The queries of a unit, and the keys they meet.
    let units: Vec<(Range<usize>, Range<usize>)> = match span {
        Span::Windows(windows) => windows.iter().map(|w| (w.clone(), w.clone())).collect(),
        Span::Causal { first } => (0..n)
            .map(|row| (row..row + 1, 0..first + row + 1))
            .collect(),
    };
    let shared = SharedOut(out.as_mut_ptr());
    projector.pool().ranges(units.len() * heads, 1, &|range| {
        let mut scores = Vec::new();
        for unit in range {
            let (head, (queries, seen)) = (unit % heads, &units[unit / heads]);
            let kv_head = head / group;
            for query in queries.clone() {
                let q = &q[query * inner + head * head_dim..][..head_dim];
                scores.clear();
                scores.extend(seen.clone().map(|key| {
                    let k = &keys[key * kv_inner + kv_head * head_dim..][..head_dim];
                    q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale
                }));
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0.0f64;
                for score in scores.iter_mut() {
                    *score = (*score - max).exp();
                    total += f64::from(*score);
                }
                let inverse = (1.0 / total) as f32;
                // SAFETY: each unit writes its own head of its own rows.
                let out = unsafe { shared.slice(query * inner + head * head_dim, head_dim) };
                out.fill(0.0);
                for (key, weight) in seen.clone().zip(&scores) {
                    let v = &values[key * kv_inner + kv_head * head_dim..][..head_dim];
                    let weight = weight * inverse;
                    out.iter_mut()
                        .zip(v)
                        .for_each(|(out, v)| *out += weight * v);
                }
            }
        }
    });
}

/// The angles of rotary positions for `positions`, as ggml computes them in
/// floats: pair `i` of a head turns by `position * theta^(-2i/head_dim)`
/// over its factor, where there are factors (MiniCPM's LongRoPE). A row of
/// the table is the cosine and the sine of each pair in turn.
pub(super) fn rope_table(
    positions: &[usize],
    head_dim: usize,
    theta: f32,
    factors: Option<&[f32]>,
) -> Vec<f32> {
    let step = theta.powf(-2.0 / head_dim as f32);
    let mut table = Vec::with_capacity(positions.len() * head_dim);
    for &position in positions {
        let mut angle = position as f32;
        for pair in 0..head_dim / 2 {
            let factor = factors.map_or(1.0, |factors| factors[pair]);
            let turned = angle / factor;
            table.extend([turned.cos(), turned.sin()]);
            angle *= step;
        }
    }
    table
}

/// Turns each head of each row of `rows` by its row's angles, NEOX's way:
/// the first half of a head pairs with its second.
fn rotate(rows: &mut [f32], rope: &[f32], head_dim: usize) {
    let n = rope.len() / head_dim;
    let width = rows.len() / n.max(1);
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

/// The most rows that [`multiply`] gives to the engine.
const FEW_ROWS: usize = 64;

/// Multiplies the rows of `x`, `cols` wide, by each map of `targets`, as
/// floats. A step of a flow reads about a dozen rows, too few to pay for the
/// packing of `gemm.rs`: the engine's own multiply takes 12 percent less time
/// for a patch of VoxCPM2's. A longer input, such as a prompt, is packed.
fn multiply(projector: &Projector, x: &[f32], cols: usize, targets: &mut [(&Linear, &mut [f32])]) {
    match x.len() / cols <= FEW_ROWS {
        true => projector.multiply(x, cols, targets),
        false => vit::multiply(projector, x, cols, targets),
    }
}
