//! The small transformers that pick the rest of a frame's codes after the
//! language model picked its first: Qwen3-TTS's code predictor and Fish
//! S2's fast AR, llama.cpp's `code_gen` (`tools/mtmd/models/qwen3tts-gen.cpp`).
//!
//! A frame is a short sequence of its own. Its first row is the language
//! model's hidden state, and each row after it is the table row of the code
//! picked last. Each row goes through the blocks with the keys and values of
//! the rows before it, and its last norm's output, through the head of its
//! place, scores the next code. The blocks are those of a Qwen3:
//!
//! ```text
//! x += out(attention(rope(norm(q)), rope(norm(k)), v))    of rms(x)
//! x += down(silu(gate(rms(x))) * up(rms(x)))
//! ```
//!
//! Fish S2's fast AR has no norms of queries and keys.
//!
//! It is a language model of 16 rows, so it multiplies as the language
//! models do: one row at a time through the engine's kernels, rounding the
//! row to 8 bits for quantized weights, as llama.cpp does too.

use std::sync::Mutex;

use super::super::Projector;
use crate::error::{Error, Result};
use crate::model::{ActScratch, Adapters, Engine, Linear, Target};

/// How a code is picked from its scores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CodeSampling {
    /// The scores are divided by it. Zero or less picks the best.
    pub temperature: f32,
    /// Only the best this many are drawn from. Zero for all of them, one
    /// for the best alone.
    pub top_k: usize,
    /// Only the best whose probabilities add up to this are drawn from.
    pub top_p: f32,
    /// Which probabilities top-p reads, and where it cuts.
    pub nucleus: Nucleus,
}

/// Where top-p reads the probabilities, and where it cuts, as each model's
/// code samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nucleus {
    /// As transformers samples (Qwen3-TTS): at the temperature, among the
    /// best `top_k`, the code that crosses `top_p` kept.
    Tempered,
    /// As Fish Audio's code samples for S2 Pro: before the temperature,
    /// among all codes, the code that crosses `top_p` left out unless it is
    /// the best. The temperature then weighs those kept.
    Untempered,
    /// As Fish Audio's code samples for Drama 3: the same at the
    /// temperature.
    Within,
}

impl CodeSampling {
    /// Picks the best code every time.
    pub const GREEDY: CodeSampling = CodeSampling {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        nucleus: Nucleus::Tempered,
    };
}

/// What a synthesizer's step makes of a frame: its codes, the first among
/// them, and the row the language model reads next.
#[derive(Clone, Debug, PartialEq)]
pub struct CodeFrame {
    pub codes: Vec<u32>,
    pub row: Vec<f32>,
}

/// A block of the transformer.
struct Layer {
    norm1: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    /// The gains of the RMS norms of each head of the queries and keys, which
    /// Fish S2's fast AR has none of.
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    norm2: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// The blocks of a predictor and its last norm, under `a.gen.code`.
pub(crate) struct Stack {
    layers: Vec<Layer>,
    norm: Vec<f32>,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_base: f64,
    eps: f32,
    rows: Rows,
}

/// What multiplies a few rows through the engine's kernels, as language
/// models multiply: no adapters, and the scratch of the rounded rows.
#[derive(Default)]
pub(crate) struct Rows {
    adapters: Adapters,
    acts: Mutex<ActScratch>,
}

impl Rows {
    /// The rows of `x` times `linear`.
    pub fn multiply(&self, projector: &Projector, x: &[f32], linear: &Linear) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len() / linear.matrix.cols * linear.rows];
        self.multiply_into(projector, x, &mut [(linear, &mut out)]);
        out
    }

    /// The rows of `x` times each map of `targets`, into its output. The
    /// maps share the rounding of `x` and one waking of the threads.
    pub fn multiply_into(
        &self,
        projector: &Projector,
        x: &[f32],
        targets: &mut [(&Linear, &mut [f32])],
    ) {
        let Some((first, _)) = targets.first() else {
            return;
        };
        let cols = first.matrix.cols;
        let engine = Engine {
            kernels: projector.kernels(),
            pool: projector.pool(),
            map: projector.gguf().mapping(),
            adapters: &self.adapters,
            scales: &[],
            tiles: true,
        };
        let mut targets: Vec<Target<'_>> = targets
            .iter_mut()
            .map(|(linear, out)| Target::new(linear, out))
            .collect();
        let mut acts = self.acts.lock().unwrap_or_else(|p| p.into_inner());
        engine.multiply(&mut acts, x, cols, &mut targets);
    }
}

/// The keys and values of the rows of one frame so far, a list for each
/// block.
pub(crate) struct Cache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl Stack {
    /// Binds the blocks of the file's predictor. The numbers of heads and
    /// the epsilon are the file's (`clip.gen.audio.`), the rotary base is
    /// `rope_base`: llama.cpp's constant, which the files do not hold.
    pub fn bind(projector: &Projector, rope_base: f64) -> Result<Stack> {
        let file = projector.gguf();
        let number = |key: &str| {
            let key = format!("clip.gen.audio.{key}");
            file.get_usize(&key)
                .filter(|&value| (1..=4096).contains(&value))
                .ok_or_else(|| Error::format(format!("{key} is missing or out of range")))
        };
        let heads = number("attention.head_count")?;
        let kv_heads = match file.get_usize("clip.gen.audio.attention.head_count_kv") {
            Some(_) => number("attention.head_count_kv")?,
            None => heads,
        };
        let eps = file
            .get_f32("clip.gen.audio.attention.layer_norm_epsilon")
            .filter(|eps| eps.is_finite() && *eps >= 0.0)
            .unwrap_or(1e-6);
        let count = (0..)
            .take_while(|i| {
                file.tensor(&format!("a.gen.code.blk.{i}.ln1.weight"))
                    .is_some()
            })
            .count();
        let layers = (0..count)
            .map(|i| Layer::bind(projector, &format!("a.gen.code.blk.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let Some(first) = layers.first() else {
            return Err(Error::format("the predictor has no blocks"));
        };
        let width = first.norm1.len();
        let head_dim = first.q.rows / heads;
        let fits = |layer: &Layer| {
            let norms = |norm: &Option<Vec<f32>>| norm.as_ref().is_none_or(|n| n.len() == head_dim);
            layer.norm1.len() == width
                && layer.q.rows == heads * head_dim
                && layer.k.rows == kv_heads * head_dim
                && layer.v.rows == kv_heads * head_dim
                && [&layer.q, &layer.k, &layer.v]
                    .iter()
                    .all(|m| m.matrix.cols == width)
                && layer.out.matrix.cols == heads * head_dim
                && layer.out.rows == width
                && norms(&layer.q_norm)
                && norms(&layer.k_norm)
                && layer.gate.matrix.cols == width
                && layer.up.rows == layer.gate.rows
                && layer.up.matrix.cols == width
                && layer.down.matrix.cols == layer.gate.rows
                && layer.down.rows == width
        };
        if head_dim == 0 || head_dim % 2 != 0 || heads % kv_heads != 0 || !layers.iter().all(fits) {
            return Err(Error::format("the predictor's blocks do not fit its heads"));
        }
        Ok(Stack {
            norm: projector.vector("a.gen.code.output_norm.weight", width)?,
            layers,
            heads,
            kv_heads,
            head_dim,
            rope_base,
            eps,
            rows: Rows::default(),
        })
    }

    /// The width of its rows.
    pub fn width(&self) -> usize {
        self.norm.len()
    }

    /// A cache with no rows.
    pub fn cache(&self) -> Cache {
        Cache {
            keys: vec![Vec::new(); self.layers.len()],
            values: vec![Vec::new(); self.layers.len()],
        }
    }

    /// The rows of `x` times `linear`, through the engine's kernels.
    pub fn multiply(&self, projector: &Projector, x: &[f32], linear: &Linear) -> Vec<f32> {
        self.rows.multiply(projector, x, linear)
    }

    /// The rows of `x` times each map of `targets`, into its output.
    fn multiply_into(
        &self,
        projector: &Projector,
        x: &[f32],
        targets: &mut [(&Linear, &mut [f32])],
    ) {
        self.rows.multiply_into(projector, x, targets);
    }

    /// Runs the row `x` through the blocks at the next place of `cache`,
    /// whose keys and values it adds to, and returns what its last norm
    /// makes of it.
    pub fn step(&self, projector: &Projector, cache: &mut Cache, mut x: Vec<f32>) -> Vec<f32> {
        let (heads, kv_heads, head_dim) = (self.heads, self.kv_heads, self.head_dim);
        let place = cache
            .keys
            .first()
            .map_or(0, |keys| keys.len() / (kv_heads * head_dim));
        let angles = angles(place, head_dim, self.rope_base);
        for ((layer, keys), values) in self
            .layers
            .iter()
            .zip(&mut cache.keys)
            .zip(&mut cache.values)
        {
            let mut h = x.clone();
            rms_norm(&mut h, &layer.norm1, self.eps);
            let (mut q, mut k) = (vec![0.0f32; layer.q.rows], vec![0.0f32; layer.k.rows]);
            let mut v = vec![0.0f32; layer.v.rows];
            let mut maps = [
                (&layer.q, &mut q[..]),
                (&layer.k, &mut k[..]),
                (&layer.v, &mut v[..]),
            ];
            self.multiply_into(projector, &h, &mut maps);
            for (row, norm) in [(&mut q, &layer.q_norm), (&mut k, &layer.k_norm)] {
                for head in row.chunks_mut(head_dim) {
                    if let Some(gain) = norm {
                        rms_norm(head, gain, self.eps);
                    }
                    turn_halves(head, &angles);
                }
            }
            keys.extend_from_slice(&k);
            values.extend_from_slice(&v);
            // Every head attends to all the rows so far, its own too, a
            // pair of keys and values serving `heads / kv_heads` of them.
            let rows = place + 1;
            let group = heads / kv_heads;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mut mixed = vec![0.0f32; heads * head_dim];
            for (head, out) in mixed.chunks_mut(head_dim).enumerate() {
                let query = &q[head * head_dim..][..head_dim];
                let shared = head / group;
                // Where the shared head of `row` is in the keys and values.
                let part = |row: usize| {
                    let at = (row * kv_heads + shared) * head_dim;
                    at..at + head_dim
                };
                let scores: Vec<f32> = (0..rows)
                    .map(|row| {
                        let key = &keys[part(row)];
                        query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let top = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let weights: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f32 = weights.iter().sum();
                for (row, weight) in weights.iter().enumerate() {
                    for (o, v) in out.iter_mut().zip(&values[part(row)]) {
                        *o += weight / total * v;
                    }
                }
            }
            add(&mut x, &self.multiply(projector, &mixed, &layer.out));
            let mut h = x.clone();
            rms_norm(&mut h, &layer.norm2, self.eps);
            let (mut gate, mut up) = (vec![0.0f32; layer.gate.rows], vec![0.0f32; layer.up.rows]);
            let mut maps = [(&layer.gate, &mut gate[..]), (&layer.up, &mut up[..])];
            self.multiply_into(projector, &h, &mut maps);
            for (gate, up) in gate.iter_mut().zip(&up) {
                *gate = *gate / (1.0 + (-*gate).exp()) * up;
            }
            add(&mut x, &self.multiply(projector, &gate, &layer.down));
        }
        rms_norm(&mut x, &self.norm, self.eps);
        x
    }
}

impl Layer {
    /// Binds the block whose tensors are under `name`.
    fn bind(projector: &Projector, name: &str) -> Result<Layer> {
        let part = |what: &str| format!("{name}.{what}");
        let file = projector.gguf();
        let gains = |what: &str| -> Result<Option<Vec<f32>>> {
            let full = part(what);
            match file.tensor(&full) {
                Some(tensor) => projector.vector(&full, tensor.n_elements()).map(Some),
                None => Ok(None),
            }
        };
        let norm1 =
            gains("ln1.weight")?.ok_or_else(|| Error::format(format!("{name} has no norm")))?;
        let width = norm1.len();
        Ok(Layer {
            q: map(projector, &part("attn_q"))?,
            k: map(projector, &part("attn_k"))?,
            v: map(projector, &part("attn_v"))?,
            out: map(projector, &part("attn_out"))?,
            q_norm: gains("attn_q_norm.weight")?,
            k_norm: gains("attn_k_norm.weight")?,
            norm2: projector.vector(&part("ln2.weight"), width)?,
            gate: map(projector, &part("ffn_gate"))?,
            up: map(projector, &part("ffn_up"))?,
            down: map(projector, &part("ffn_down"))?,
            norm1,
        })
    }
}

/// The map `{name}.weight`, of the shape the file gives it, with its bias
/// where it has one.
pub(crate) fn map(projector: &Projector, name: &str) -> Result<Linear> {
    let weight = format!("{name}.weight");
    let tensor = projector
        .gguf()
        .tensor(&weight)
        .ok_or_else(|| Error::format(format!("missing tensor: {weight}")))?;
    let [cols, rows] = tensor.dims[..] else {
        return Err(Error::format(format!("{weight} is not a matrix")));
    };
    projector.linear(name, rows, cols)
}

/// The tables or heads of a stack, `[width, entries, count]` in the file,
/// as one matrix of `count * entries` rows. Their width and entries too.
pub(crate) fn stacked(projector: &Projector, name: &str) -> Result<(Linear, usize, usize)> {
    let tensor = projector
        .gguf()
        .tensor(name)
        .ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
    let (width, entries, count) = match tensor.dims[..] {
        [width, entries] => (width, entries, 1),
        [width, entries, count] => (width, entries, count),
        _ => return Err(Error::format(format!("{name} is not a stack of tables"))),
    };
    if width == 0 || entries == 0 || count == 0 {
        return Err(Error::format(format!("{name} is empty")));
    }
    let linear = super::super::vit::matrix_of(projector, name, entries * count)?;
    Ok((linear, width, entries))
}

/// Picks a code from `scores` as the model's code samples, with `draw`, a
/// number in `[0, 1)`: the codes best first, the lower code first where
/// they tie, cut by `top_k` and `top_p` as `sampling.nucleus` says, and the
/// first code at which the probabilities so far pass `draw`, as llama.cpp
/// draws in its graph.
///
/// The order the codes are passed in says which of them a number draws, and
/// not how likely each is. Without a cut by `top_p`, it is that of llama.cpp's
/// graph on a CPU, so that the same numbers draw the same codes: ggml gives
/// the best of a top-k with the first two changed over, and without a top-k
/// the codes are in the order they have.
pub(crate) fn sample(scores: &[f32], sampling: &CodeSampling, draw: f32) -> u32 {
    if scores.is_empty() {
        return 0;
    }
    if sampling.temperature <= 0.0 || sampling.top_k == 1 {
        let mut best = 0;
        for (index, &score) in scores.iter().enumerate() {
            if score > scores[best] {
                best = index;
            }
        }
        return best as u32;
    }
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    order.sort_by(|&a, &b| {
        let (a_score, b_score) = (scores[a as usize], scores[b as usize]);
        b_score.total_cmp(&a_score).then(a.cmp(&b))
    });
    let best = scores[order[0] as usize];
    // The probabilities of `order`'s codes among themselves, at `temperature`.
    let probabilities = |order: &[u32], temperature: f32| -> Vec<f64> {
        let scaled = |code: u32| f64::from(scores[code as usize]) / f64::from(temperature);
        let top = f64::from(best) / f64::from(temperature);
        let powers: Vec<f64> = order
            .iter()
            .map(|&code| (scaled(code) - top).exp())
            .collect();
        let sum: f64 = powers.iter().sum();
        powers.iter().map(|power| power / sum).collect()
    };
    let top_k = match sampling.top_k {
        0 => order.len(),
        k => k.min(order.len()),
    };
    let top_p = f64::from(sampling.top_p);
    match sampling.nucleus {
        Nucleus::Tempered => {
            order.truncate(top_k);
            if top_p < 1.0 {
                // The fewest codes whose probabilities reach top_p.
                let mut sum = 0.0;
                let kept = probabilities(&order, sampling.temperature)
                    .iter()
                    .take_while(|&&p| {
                        let before = sum;
                        sum += p;
                        before < top_p
                    })
                    .count();
                order.truncate(kept.max(1));
            } else if order.len() < scores.len() {
                order.swap(0, 1);
            } else {
                order.sort_unstable();
            }
        }
        Nucleus::Untempered | Nucleus::Within => {
            // The codes whose probabilities, theirs and the better ones',
            // stay within top_p, the best at least.
            let temperature = match sampling.nucleus {
                Nucleus::Within => sampling.temperature,
                _ => 1.0,
            };
            let mut sum = 0.0;
            let kept = probabilities(&order, temperature)
                .iter()
                .take_while(|&&p| {
                    sum += p;
                    sum <= top_p
                })
                .count();
            order.truncate(kept.clamp(1, top_k));
        }
    }
    let mut sum = 0.0;
    for (index, p) in probabilities(&order, sampling.temperature)
        .iter()
        .enumerate()
    {
        sum += p;
        if sum > f64::from(draw) {
            return order[index];
        }
    }
    order[order.len() - 1]
}

/// RMS norm of `x`, times `gain`.
pub(super) fn rms_norm(x: &mut [f32], gain: &[f32], eps: f32) {
    let mean = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let scale = (1.0 / (mean + f64::from(eps)).sqrt()) as f32;
    x.iter_mut().zip(gain).for_each(|(v, g)| *v *= scale * g);
}

/// `x += y`.
pub(super) fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

/// The `(cos, sin)` of each pair of a head of `head_dim` at `place`: pair
/// `i` turns by `place * base^(-2i / head_dim)`.
fn angles(place: usize, head_dim: usize, base: f64) -> Vec<f32> {
    (0..head_dim / 2)
        .flat_map(|pair| {
            let angle = place as f64 * base.powf(-2.0 * pair as f64 / head_dim as f64);
            let (sin, cos) = angle.sin_cos();
            [cos as f32, sin as f32]
        })
        .collect()
}

/// Turns a head by `angles`, its first half paired with its second.
fn turn_halves(head: &mut [f32], angles: &[f32]) {
    let half = head.len() / 2;
    let (low, high) = head.split_at_mut(half);
    for ((a, b), angle) in low.iter_mut().zip(high).zip(angles.chunks(2)) {
        let (x0, x1) = (*a, *b);
        *a = x0 * angle[0] - x1 * angle[1];
        *b = x0 * angle[1] + x1 * angle[0];
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::media::synth::dac::tests::{apply, rms};
    use crate::testing::Rng;

    /// The predictor's width, its heads' and its network's.
    pub(crate) const WIDTH: usize = 8;
    const HEAD_DIM: usize = 4;
    const N_FF: usize = 12;

    /// Writes the settings and blocks of a tiny predictor: two blocks of two
    /// heads of queries and one of keys, with norms of both.
    pub(crate) fn tiny_stack(file: &mut Builder, rng: &mut Rng) {
        file.u32("clip.gen.audio.attention.head_count", 2);
        file.u32("clip.gen.audio.attention.head_count_kv", 1);
        file.f32("clip.gen.audio.attention.layer_norm_epsilon", 1e-6);
        let mut put = |name: &str, dims: &[u64], low: f32, high: f32| {
            let n = dims.iter().product::<u64>() as usize;
            file.tensor_f32(name, dims, &rng.floats(n, low, high));
        };
        let (w, hd, ff) = (WIDTH as u64, HEAD_DIM as u64, N_FF as u64);
        for i in 0..2 {
            let name = |part: &str| format!("a.gen.code.blk.{i}.{part}.weight");
            put(&name("ln1"), &[w], 0.7, 1.3);
            put(&name("attn_q"), &[w, 2 * hd], -0.6, 0.6);
            put(&name("attn_k"), &[w, hd], -0.6, 0.6);
            put(&name("attn_v"), &[w, hd], -0.6, 0.6);
            put(&name("attn_out"), &[2 * hd, w], -0.6, 0.6);
            put(&name("attn_q_norm"), &[hd], 0.7, 1.3);
            put(&name("attn_k_norm"), &[hd], 0.7, 1.3);
            put(&name("ln2"), &[w], 0.7, 1.3);
            put(&name("ffn_gate"), &[w, ff], -0.6, 0.6);
            put(&name("ffn_up"), &[w, ff], -0.6, 0.6);
            put(&name("ffn_down"), &[ff, w], -0.6, 0.6);
        }
        put("a.gen.code.output_norm.weight", &[w], 0.7, 1.3);
    }

    /// What the blocks and the last norm make of each of `rows`, each
    /// attending to those before it, in double precision.
    pub(crate) fn stack_oracle(file: &Gguf, rows: &[Vec<f64>], base: f64) -> Vec<Vec<f64>> {
        let eps = 1e-6;
        let mut x = rows.to_vec();
        for i in 0..2 {
            let name = |part: &str| format!("a.gen.code.blk.{i}.{part}");
            let h: Vec<Vec<f64>> = x
                .iter()
                .map(|r| rms(file, &name("ln1.weight"), r, eps))
                .collect();
            let heads = |rows: Vec<Vec<f64>>, norm: &str| -> Vec<Vec<f64>> {
                rows.into_iter()
                    .enumerate()
                    .map(|(place, row)| {
                        let mut out = Vec::new();
                        for head in row.chunks(HEAD_DIM) {
                            let mut head = rms(file, &name(norm), head, eps);
                            for p in 0..HEAD_DIM / 2 {
                                let angle =
                                    place as f64 * base.powf(-2.0 * p as f64 / HEAD_DIM as f64);
                                let (a, b) = (head[p], head[p + HEAD_DIM / 2]);
                                head[p] = a * angle.cos() - b * angle.sin();
                                head[p + HEAD_DIM / 2] = a * angle.sin() + b * angle.cos();
                            }
                            out.extend(head);
                        }
                        out
                    })
                    .collect()
            };
            let q = heads(apply(file, &name("attn_q"), &h), "attn_q_norm.weight");
            let k = heads(apply(file, &name("attn_k"), &h), "attn_k_norm.weight");
            let v = apply(file, &name("attn_v"), &h);
            let mixed: Vec<Vec<f64>> = (0..x.len())
                .map(|t| {
                    let mut out = Vec::new();
                    for head in 0..2 {
                        let query = &q[t][head * HEAD_DIM..(head + 1) * HEAD_DIM];
                        let scores: Vec<f64> = (0..=t)
                            .map(|j| {
                                let dot: f64 = query.iter().zip(&k[j]).map(|(a, b)| a * b).sum();
                                dot / (HEAD_DIM as f64).sqrt()
                            })
                            .collect();
                        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                        let total: f64 = weights.iter().sum();
                        out.extend(
                            (0..HEAD_DIM).map(|d| {
                                (0..=t).map(|j| weights[j] / total * v[j][d]).sum::<f64>()
                            }),
                        );
                    }
                    out
                })
                .collect();
            let o = apply(file, &name("attn_out"), &mixed);
            x.iter_mut()
                .zip(&o)
                .for_each(|(r, o)| r.iter_mut().zip(o).for_each(|(a, b)| *a += b));
            let h: Vec<Vec<f64>> = x
                .iter()
                .map(|r| rms(file, &name("ln2.weight"), r, eps))
                .collect();
            let gate = apply(file, &name("ffn_gate"), &h);
            let up = apply(file, &name("ffn_up"), &h);
            let product: Vec<Vec<f64>> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| {
                    g.iter()
                        .zip(u)
                        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                        .collect()
                })
                .collect();
            let down = apply(file, &name("ffn_down"), &product);
            x.iter_mut()
                .zip(&down)
                .for_each(|(r, d)| r.iter_mut().zip(d).for_each(|(a, b)| *a += b));
        }
        x.iter()
            .map(|r| rms(file, "a.gen.code.output_norm.weight", r, eps))
            .collect()
    }

    #[test]
    fn the_blocks_see_the_rows_before() {
        let mut rng = Rng(5);
        let projector = crate::media::synth::dac::tests::tiny_with(
            crate::media::synth::DacFamily::Qwen3Tts,
            1,
            |file| tiny_stack(file, &mut rng),
        );
        let base = 100.0;
        let stack = Stack::bind(&projector, base).unwrap();
        assert_eq!(stack.width(), WIDTH);
        let mut rng = Rng(9);
        let rows: Vec<Vec<f32>> = (0..4).map(|_| rng.floats(WIDTH, -1.0, 1.0)).collect();
        let mut cache = stack.cache();
        let outs: Vec<Vec<f32>> = rows
            .iter()
            .map(|row| stack.step(&projector, &mut cache, row.clone()))
            .collect();
        let wide: Vec<Vec<f64>> = rows
            .iter()
            .map(|r| r.iter().map(|&v| f64::from(v)).collect())
            .collect();
        let expected = stack_oracle(projector.gguf(), &wide, base);
        for (got, want) in outs.iter().zip(&expected) {
            for (g, w) in got.iter().zip(want) {
                assert!((f64::from(*g) - w).abs() < 1e-4, "{g} {w}");
            }
        }
    }

    #[test]
    fn codes_are_drawn_as_the_model_draws_them() {
        let scores = [1.0f32, 3.0, 2.0, 3.0, -1.0];
        // The best, the lower code of a tie.
        assert_eq!(sample(&scores, &CodeSampling::GREEDY, 0.9), 1);
        let warm = CodeSampling {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            nucleus: Nucleus::Tempered,
        };
        // All of them, in their own order. A small draw is the first of
        // them, a large one the last.
        assert_eq!(sample(&scores, &warm, 0.0), 0);
        assert_eq!(sample(&scores, &warm, 0.999_999), 4);
        // Code 0 holds e / (2 e^3 + e^2 + e + e^-1), and code 1 comes next.
        let total = 2.0 * 3f64.exp() + 2f64.exp() + 1f64.exp() + (-1f64).exp();
        let first = 1f64.exp() / total;
        assert_eq!(sample(&scores, &warm, (first - 0.01) as f32), 0);
        assert_eq!(sample(&scores, &warm, (first + 0.01) as f32), 1);
        // The best two alone, and the best three, the second one first.
        let two = CodeSampling { top_k: 2, ..warm };
        assert_eq!(sample(&scores, &two, 0.49), 3);
        assert_eq!(sample(&scores, &two, 0.51), 1);
        let three = CodeSampling { top_k: 3, ..warm };
        assert_eq!(sample(&scores, &three, 0.0), 3);
        assert_eq!(sample(&scores, &three, 0.999), 2);
        // A low temperature makes the best one all but certain.
        let cold = CodeSampling {
            temperature: 0.01,
            ..warm
        };
        assert_eq!(sample(&scores, &cold, 0.49), 1);
        assert_eq!(sample(&scores, &cold, 0.51), 3);
        assert_eq!(sample(&scores, &cold, 0.999), 3);
        // Top-p keeps the fewest whose probabilities reach it, the one that
        // crosses it too: 1 and 3 here.
        let nucleus = CodeSampling { top_p: 0.6, ..warm };
        assert_eq!(sample(&scores, &nucleus, 0.999), 3);
        assert_eq!(sample(&[], &warm, 0.5), 0);
        // Fish's top-p leaves out the code that crosses it. Codes 1 and 3
        // hold 0.79 of the whole between them, so at 0.6 code 3 crosses it
        // and code 1 is left. The temperature then weighs what is left.
        let fish = CodeSampling {
            nucleus: Nucleus::Untempered,
            ..nucleus
        };
        assert_eq!(sample(&scores, &fish, 0.999), 1);
        let wider = CodeSampling { top_p: 0.8, ..fish };
        assert_eq!(sample(&scores, &wider, 0.999), 3);
        // Top-k cuts what top-p keeps: codes 1, 3 and 2 are within 0.95.
        let widest = CodeSampling {
            top_p: 0.95,
            ..fish
        };
        assert_eq!(sample(&scores, &widest, 0.999), 2);
        let two = CodeSampling { top_k: 2, ..widest };
        assert_eq!(sample(&scores, &two, 0.999), 3);
        // Drama 3's cut reads the probabilities at the temperature. At 0.5,
        // codes 1 and 3 hold 0.93 between them and code 2 the next 0.06, so
        // a top-p of 0.9 keeps code 1 alone. Before the temperature they
        // hold 0.79, and S2 Pro's cut keeps both.
        let within = CodeSampling {
            temperature: 0.5,
            top_p: 0.9,
            nucleus: Nucleus::Within,
            ..widest
        };
        assert_eq!(sample(&scores, &within, 0.999), 1);
        let untempered = CodeSampling {
            nucleus: Nucleus::Untempered,
            ..within
        };
        assert_eq!(sample(&scores, &untempered, 0.999), 3);
        let wider_within = CodeSampling {
            top_p: 0.95,
            ..within
        };
        assert_eq!(sample(&scores, &wider_within, 0.999), 3);
        // The best code is kept whatever top-p is.
        let none = CodeSampling {
            top_p: 0.0,
            ..wider
        };
        assert_eq!(sample(&scores, &none, 0.999), 1);
    }
}
