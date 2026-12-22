//! Fish Audio Drama 3's synthesizer (`drama3_gen`): its codebook tower,
//! which picks the residual codes of each frame, and the Fish DAC, which
//! makes 2,048 samples at 44.1 kHz of each frame ([`Dac`]). llama.cpp runs
//! it in `tools/mtmd/models/drama3-gen.cpp`, and Fish Audio's own code is
//! `FishOmniAudioDecoder` (`fish_omni/tower.py` of fish-speech).
//!
//! The backbone, a Qwen3.5 with experts, picks the main code of each frame,
//! and the tower the other nine. Unlike Fish S2's fast AR, it looks at more
//! than its own frame: it runs once on every row the backbone reads, the
//! prompt's too, and its layers attend to all the rows before
//! ([`Drama3State`]). Each layer mixes the row of a code into the hidden
//! state from below, then runs a block:
//!
//! ```text
//! mixed  = eh_proj([norm(e); norm(x)])
//! mixed += out(attention(...) * sigmoid(gate))     of norm(mixed)
//! mixed += down(silu(gate(norm(mixed))) * up(norm(mixed)))
//! x      = norm(mixed)
//! ```
//!
//! The first `x` is the backbone's hidden state after the row, and what the
//! layers learn of is the frame that comes next. `e` is the layer's own row
//! of one of its codes: the main code in the four shared layers and the
//! first after them, and then the code that the layer before picked. Each
//! layer after the shared ones has a head that picks a residual code. Where
//! a token of text comes next, `e` is zero.
//!
//! The backbone reads a frame as its rows of the main code and of code 1,
//! over the root of 2. It never sees codes 2 to 9, so the first layer adds
//! their rows of the frame just read to its `e`.
//!
//! Queries and keys are normalized by head, and the first quarter of each
//! head turns with the place of its row, its pairs side by side.
//!
//! The tower draws as Fish Audio's code does, with its SDK's settings
//! ([`Drama3::SAMPLING`]). llama.cpp draws at a temperature of 1.0 from the
//! best 30 within a top-p of 0.9, as sglang-omni does. The heads score
//! 4,096 codes, as many as there are main codes, and the DAC knows 1,024 of
//! each residual codebook, so only those are scored here.

use super::super::Projector;
use super::super::SharedOut;
use super::super::vision::read_row;
use super::dac::{Dac, DacFamily};
use super::predictor::{self, CodeFrame, CodeSampling, Nucleus, Rows, add, rms_norm};
use crate::error::{Error, Result};
use crate::model::Linear;

/// The part of each head that turns, and the base it turns by, from Drama
/// 3's `audio_decoder_config` (`rotary_percent`, `rope_base`), which the
/// mmproj files do not hold.
const TURNING: usize = 4;
const ROPE_BASE: f64 = 10_000_000.0;

/// A layer of the tower.
struct TowerLayer {
    /// The layer's row of each code.
    embd: Linear,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: Linear,
    norm1: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    gate: Linear,
    out: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    norm2: Vec<f32>,
    ffn_gate: Linear,
    ffn_up: Linear,
    ffn_down: Linear,
    out_norm: Vec<f32>,
}

/// The keys and values of a layer, a list for each head of them, so that
/// those a query is held against lie side by side.
#[derive(Clone)]
struct LayerCache {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

/// What the tower keeps of the rows it ran on.
#[derive(Clone)]
pub struct Drama3State {
    rows: usize,
    layers: Vec<LayerCache>,
}

impl Drama3State {
    /// The rows the tower ran on.
    pub fn rows(&self) -> usize {
        self.rows
    }
}

/// Drama 3's synthesizer, bound to the tensors of a file.
pub struct Drama3 {
    layers: Vec<TowerLayer>,
    /// The layers before the first head.
    shared: usize,
    /// The heads of the residual codes, `scored` rows each, stacked.
    heads: Linear,
    scored: usize,
    /// The backbone's rows of each codebook's codes, `entries` each,
    /// stacked, and its rows of the main codes.
    tables: Linear,
    entries: usize,
    first: Linear,
    head_count: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    rows: Rows,
    codec: Dac,
}

/// Which code of each row of a pass a layer reads the row of, given the
/// layer's index and what the layer before put out. `None` for a row that a
/// token of text follows.
type CodeOf<'a> = &'a mut dyn FnMut(usize, &[f32]) -> Vec<Option<u32>>;

impl Drama3 {
    /// How Fish Audio's code draws the tower's codes and the main code: its
    /// SDK's defaults (`fish_speech/models/text2semantic/sampling.py`),
    /// top-p at the temperature, the code that crosses it left out.
    pub const SAMPLING: CodeSampling = CodeSampling {
        temperature: 0.7,
        top_k: 30,
        top_p: 0.7,
        nucleus: Nucleus::Within,
    };

    /// Binds the synthesizer of a file whose kind is `drama3_gen`.
    pub fn bind(projector: &Projector) -> Result<Drama3> {
        Drama3::bind_with(projector, Dac::bind(projector, DacFamily::Fish)?)
    }

    /// [`bind`](Self::bind) with a decoder bound already, which tests make
    /// small.
    pub(crate) fn bind_with(projector: &Projector, codec: Dac) -> Result<Drama3> {
        let file = projector.gguf();
        let number = |key: &str| {
            let key = format!("clip.gen.audio.{key}");
            file.get_usize(&key)
                .filter(|&value| (1..=4096).contains(&value))
                .ok_or_else(|| Error::format(format!("{key} is missing or out of range")))
        };
        let head_count = number("attention.head_count")?;
        let kv_heads = number("attention.head_count_kv")?;
        let eps = file
            .get_f32("clip.gen.audio.attention.layer_norm_epsilon")
            .filter(|eps| eps.is_finite() && *eps >= 0.0)
            .unwrap_or(1e-6);
        let count = (0..)
            .take_while(|i| {
                file.tensor(&format!("a.gen.code.blk.{i}.enorm.weight"))
                    .is_some()
            })
            .count();
        let layers = (0..count)
            .map(|i| TowerLayer::bind(projector, &format!("a.gen.code.blk.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let (heads, head_width, scored) = predictor::stacked(projector, "a.gen.code.head.weight")?;
        let (tables, table_width, entries) =
            predictor::stacked(projector, "a.gen.code.embd.weight")?;
        let (first, first_width, _) = predictor::stacked(projector, "a.gen.code.out_embd.weight")?;
        let Some(layer) = layers.first() else {
            return Err(Error::format("the codebook tower has no layers"));
        };
        let width = layer.enorm.len();
        let head_dim = layer.q.rows / head_count;
        let picked = heads.rows / scored;
        let fits = layers
            .iter()
            .all(|layer| layer.fits(width, head_count, kv_heads, head_dim))
            && head_dim >= 2 * TURNING
            && head_dim % (2 * TURNING) == 0
            && head_count % kv_heads == 0
            && picked < layers.len()
            && picked + 1 == codec.groups()
            && tables.rows / entries == codec.groups()
            && [head_width, table_width, first_width]
                .iter()
                .all(|&w| w == width)
            && codec.entries().1 <= scored
            && codec.entries().1 <= entries;
        if !fits {
            return Err(Error::format("the codebook tower does not fit together"));
        }
        Ok(Drama3 {
            shared: layers.len() - picked,
            layers,
            heads,
            scored,
            tables,
            entries,
            first,
            head_count,
            kv_heads,
            head_dim,
            eps,
            rows: Rows::default(),
            codec,
        })
    }

    /// The width of the backbone's rows, which [`frame`](Self::frame) reads
    /// and makes.
    pub fn width(&self) -> usize {
        self.layers[0].enorm.len()
    }

    /// The decoder of its codes.
    pub fn codec(&self) -> &Dac {
        &self.codec
    }

    /// The main codes: those that the backbone has rows of.
    pub fn main_codes(&self) -> usize {
        self.first.rows.min(self.entries)
    }

    /// A tower that has run on no rows.
    pub fn state(&self) -> Drama3State {
        let cache = LayerCache {
            keys: vec![Vec::new(); self.kv_heads],
            values: vec![Vec::new(); self.kv_heads],
        };
        Drama3State {
            rows: 0,
            layers: vec![cache; self.layers.len()],
        }
    }

    /// The row the backbone reads for a frame of `codes`: its row of the
    /// main code, and that of code 1 in its codebook's table, over the root
    /// of 2.
    pub fn row(&self, projector: &Projector, codes: &[u32]) -> Vec<f32> {
        let map = projector.gguf().mapping();
        let (mut sum, mut row) = (vec![0.0f32; self.width()], vec![0.0f32; self.width()]);
        read_row(map, &self.first.matrix, codes[0] as usize, &mut sum);
        read_row(map, &self.tables.matrix, self.place(1, codes[1]), &mut row);
        add(&mut sum, &row);
        let scale = 1.0 / 2f32.sqrt();
        sum.iter_mut().for_each(|v| *v *= scale);
        sum
    }

    /// Runs the tower on rows of a prompt, after those `state` holds:
    /// `hidden`, the backbone's hidden states after them. `frames` has the
    /// codes of each row that is a frame, and `None` for each that is a
    /// token of text. It is one longer than there are rows: the last is what
    /// comes after them.
    pub fn read(
        &self,
        projector: &Projector,
        state: &mut Drama3State,
        hidden: &[f32],
        frames: &[Option<&[u32]>],
    ) -> Result<()> {
        let rows = hidden.len() / self.width();
        if hidden.len() % self.width() != 0 || frames.len() != rows + 1 {
            return Err(Error::invalid("the rows of the tower do not fit together"));
        }
        for codes in frames.iter().flatten() {
            self.check(codes)?;
        }
        if rows == 0 {
            return Ok(());
        }
        let mut code_of = |layer: usize, _: &[f32]| {
            let group = layer.saturating_sub(self.shared);
            let codes = frames[1..].iter();
            codes.map(|codes| codes.map(|codes| codes[group])).collect()
        };
        self.pass(
            projector,
            state,
            hidden.to_vec(),
            &frames[..rows],
            &mut code_of,
        );
        Ok(())
    }

    /// The codes of the frame that comes after a row, and the row the
    /// backbone reads for it: `hidden` is the backbone's hidden state after
    /// the row, `last` the codes of that row if it was a frame itself, and
    /// `code0` the main code that the backbone picked. The tower has to have
    /// run on every row before. Each residual code is drawn by a number from
    /// `draw`, in `[0, 1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn frame(
        &self,
        projector: &Projector,
        state: &mut Drama3State,
        hidden: &[f32],
        last: Option<&[u32]>,
        code0: u32,
        sampling: &CodeSampling,
        draw: &mut dyn FnMut() -> f32,
    ) -> Result<CodeFrame> {
        if hidden.len() != self.width() {
            return Err(Error::invalid(format!(
                "a hidden state of {} values for a backbone of {}",
                hidden.len(),
                self.width()
            )));
        }
        if code0 as usize >= self.main_codes() {
            return Err(Error::invalid(format!(
                "code {code0} is not one of the {} main codes",
                self.main_codes()
            )));
        }
        if let Some(codes) = last {
            self.check(codes)?;
        }
        let mut codes = vec![code0];
        let mut pick = |place: usize, x: &[f32]| {
            let head = self.heads.part(place * self.scored, self.codec.entries().1);
            let scores = self.rows.multiply(projector, x, &head);
            predictor::sample(&scores, sampling, draw())
        };
        let mut code_of = |layer: usize, x: &[f32]| {
            if layer > self.shared {
                codes.push(pick(layer - self.shared - 1, x));
            }
            vec![codes.last().copied()]
        };
        let x = self.pass(projector, state, hidden.to_vec(), &[last], &mut code_of);
        let place = codes.len() - 1;
        codes.push(pick(place, &x));
        let row = self.row(projector, &codes);
        Ok(CodeFrame { codes, row })
    }

    /// An error unless `codes` are a frame of codes that have rows.
    fn check(&self, codes: &[u32]) -> Result<()> {
        let known = |(group, &code): (usize, &u32)| match group {
            0 => (code as usize) < self.main_codes(),
            _ => (code as usize) < self.entries,
        };
        match codes.len() == self.codec.groups() && codes.iter().enumerate().all(known) {
            true => Ok(()),
            false => Err(Error::invalid(format!(
                "{codes:?} are not a frame of {} codes",
                self.codec.groups()
            ))),
        }
    }

    /// Where the row of `code` of codebook `group` is among the stacked
    /// tables.
    fn place(&self, group: usize, code: u32) -> usize {
        group * self.entries + code as usize
    }

    /// Runs the tower on the rows of `x`, the backbone's hidden states, after
    /// those `state` holds. `read` has the codes of the frames that the rows
    /// were. Returns what the last layer makes of them.
    fn pass(
        &self,
        projector: &Projector,
        state: &mut Drama3State,
        mut x: Vec<f32>,
        read: &[Option<&[u32]>],
        code_of: CodeOf<'_>,
    ) -> Vec<f32> {
        let width = self.width();
        let map = projector.gguf().mapping();
        let turns = turns(state.rows, read.len(), self.head_dim / TURNING);
        let mut row = vec![0.0f32; width];
        for (index, (layer, cache)) in self.layers.iter().zip(&mut state.layers).enumerate() {
            let mut e = vec![0.0f32; x.len()];
            let codes = code_of(index, &x);
            for (e, code) in e.chunks_exact_mut(width).zip(codes) {
                if let Some(code) = code {
                    let code = (code as usize).min(layer.embd.rows - 1);
                    read_row(map, &layer.embd.matrix, code, e);
                }
            }
            if index == 0 {
                // What the backbone did not see of the frames it read.
                for (e, codes) in e.chunks_exact_mut(width).zip(read) {
                    for (group, &code) in codes.iter().copied().flatten().enumerate().skip(2) {
                        read_row(map, &self.tables.matrix, self.place(group, code), &mut row);
                        add(e, &row);
                    }
                }
            }
            x = self.layer(projector, layer, x, e, cache, &turns);
        }
        state.rows += read.len();
        x
    }

    /// A layer of the tower on the rows of `x`, with the rows `e` of their
    /// codes. Their keys and values join those of the rows before in
    /// `cache`, and they turn by `turns`.
    fn layer(
        &self,
        projector: &Projector,
        layer: &TowerLayer,
        mut x: Vec<f32>,
        mut e: Vec<f32>,
        cache: &mut LayerCache,
        turns: &[f32],
    ) -> Vec<f32> {
        let (width, eps) = (self.width(), self.eps);
        let norm = |rows: &mut [f32], gain: &[f32]| {
            rows.chunks_exact_mut(gain.len())
                .for_each(|row| rms_norm(row, gain, eps));
        };
        norm(&mut e, &layer.enorm);
        norm(&mut x, &layer.hnorm);
        let mut both = Vec::with_capacity(2 * x.len());
        for (e, x) in e.chunks_exact(width).zip(x.chunks_exact(width)) {
            both.extend_from_slice(e);
            both.extend_from_slice(x);
        }
        let mut cur = self.rows.multiply(projector, &both, &layer.eh_proj);
        let mut h = cur.clone();
        norm(&mut h, &layer.norm1);
        let mixed = self.attend(projector, layer, &h, cache, turns);
        add(&mut cur, &self.rows.multiply(projector, &mixed, &layer.out));
        h.copy_from_slice(&cur);
        norm(&mut h, &layer.norm2);
        let rows = h.len() / width;
        let mut gate = vec![0.0f32; rows * layer.ffn_gate.rows];
        let mut up = vec![0.0f32; rows * layer.ffn_up.rows];
        let mut maps = [
            (&layer.ffn_gate, &mut gate[..]),
            (&layer.ffn_up, &mut up[..]),
        ];
        self.rows.multiply_into(projector, &h, &mut maps);
        projector.kernels().silu_mul(&mut gate, &up);
        add(
            &mut cur,
            &self.rows.multiply(projector, &gate, &layer.ffn_down),
        );
        norm(&mut cur, &layer.out_norm);
        cur
    }

    /// Attention of each of the rows `h` to those before it and itself,
    /// gated: what a layer's `out` maps back.
    fn attend(
        &self,
        projector: &Projector,
        layer: &TowerLayer,
        h: &[f32],
        cache: &mut LayerCache,
        turns: &[f32],
    ) -> Vec<f32> {
        let (heads, head_dim) = (self.head_count, self.head_dim);
        let rows = h.len() / self.width();
        let mut q = vec![0.0f32; rows * layer.q.rows];
        let mut k = vec![0.0f32; rows * layer.k.rows];
        let mut v = vec![0.0f32; rows * layer.v.rows];
        let mut gate = vec![0.0f32; rows * layer.gate.rows];
        let mut maps = [
            (&layer.q, &mut q[..]),
            (&layer.k, &mut k[..]),
            (&layer.v, &mut v[..]),
            (&layer.gate, &mut gate[..]),
        ];
        self.rows.multiply_into(projector, h, &mut maps);
        let turning = head_dim / TURNING;
        for (part, gain) in [(&mut q, &layer.q_norm), (&mut k, &layer.k_norm)] {
            let width = part.len() / rows;
            for (row, turns) in part
                .chunks_exact_mut(width)
                .zip(turns.chunks_exact(turning))
            {
                for head in row.chunks_exact_mut(head_dim) {
                    rms_norm(head, gain, self.eps);
                    turn_pairs(&mut head[..turning], turns);
                }
            }
        }
        let past = cache.keys[0].len() / head_dim;
        for (row, (k, v)) in k
            .chunks_exact(head_dim)
            .zip(v.chunks_exact(head_dim))
            .enumerate()
        {
            cache.keys[row % self.kv_heads].extend_from_slice(k);
            cache.values[row % self.kv_heads].extend_from_slice(v);
        }
        let kernels = projector.kernels();
        let scale = 1.0 / (head_dim as f32).sqrt();
        let group = heads / self.kv_heads;
        let mut out = vec![0.0f32; q.len()];
        let out_at = SharedOut(out.as_mut_ptr());
        let (keys, values) = (&cache.keys, &cache.values);
        projector.pool().ranges(rows * heads, 1, &|range| {
            let mut scores = Vec::new();
            for unit in range {
                let (row, head) = (unit / heads, unit % heads);
                let seen = (past + row + 1) * head_dim;
                let at = unit * head_dim;
                scores.clear();
                scores.resize(past + row + 1, 0.0f32);
                let stride = scores.len();
                let keys = &keys[head / group][..seen];
                kernels.dot_rows(&q[at..][..head_dim], keys, head_dim, &mut scores, stride);
                scores.iter_mut().for_each(|score| *score *= scale);
                kernels.softmax(&mut scores);
                // SAFETY: each unit writes its own head of its own row.
                let target = unsafe { out_at.slice(at, head_dim) };
                let values = &values[head / group][..seen];
                kernels.mix_rows(&scores, values, head_dim, target, stride);
                for (value, gate) in target.iter_mut().zip(&gate[at..]) {
                    *value /= 1.0 + (-gate).exp();
                }
            }
        });
        out
    }
}

impl TowerLayer {
    /// Binds the layer whose tensors are under `name`.
    fn bind(projector: &Projector, name: &str) -> Result<TowerLayer> {
        let part = |what: &str| format!("{name}.{what}");
        let vector = |what: &str| super::dac::vector_of(projector, &part(what));
        let map = |what: &str| predictor::map(projector, &part(what));
        let (embd, _, _) = predictor::stacked(projector, &part("embd.weight"))?;
        Ok(TowerLayer {
            embd,
            enorm: vector("enorm.weight")?,
            hnorm: vector("hnorm.weight")?,
            eh_proj: map("eh_proj")?,
            norm1: vector("ln1.weight")?,
            q: map("attn_q")?,
            k: map("attn_k")?,
            v: map("attn_v")?,
            gate: map("attn_gate")?,
            out: map("attn_out")?,
            q_norm: vector("attn_q_norm.weight")?,
            k_norm: vector("attn_k_norm.weight")?,
            norm2: vector("ln2.weight")?,
            ffn_gate: map("ffn_gate")?,
            ffn_up: map("ffn_up")?,
            ffn_down: map("ffn_down")?,
            out_norm: vector("out_norm.weight")?,
        })
    }

    /// Whether its tensors fit rows of `width`, `heads` heads of queries and
    /// `kv_heads` of keys, each `head_dim` wide.
    fn fits(&self, width: usize, heads: usize, kv_heads: usize, head_dim: usize) -> bool {
        let mut reads = [
            &self.q,
            &self.k,
            &self.v,
            &self.gate,
            &self.ffn_gate,
            &self.ffn_up,
            &self.embd,
        ]
        .into_iter();
        let mut norms = [
            &self.enorm,
            &self.hnorm,
            &self.norm1,
            &self.norm2,
            &self.out_norm,
        ]
        .into_iter();
        norms.all(|norm| norm.len() == width)
            && reads.all(|map| map.matrix.cols == width)
            && self.eh_proj.matrix.cols == 2 * width
            && self.eh_proj.rows == width
            && self.q.rows == heads * head_dim
            && self.gate.rows == self.q.rows
            && self.k.rows == kv_heads * head_dim
            && self.v.rows == self.k.rows
            && self.out.matrix.cols == self.q.rows
            && self.out.rows == width
            && self.q_norm.len() == head_dim
            && self.k_norm.len() == head_dim
            && self.ffn_up.rows == self.ffn_gate.rows
            && self.ffn_down.matrix.cols == self.ffn_gate.rows
            && self.ffn_down.rows == width
    }
}

/// The `(cos, sin)` of each pair of the `turning` floats of a head that
/// turn, for each of the `count` rows from place `first` on.
fn turns(first: usize, count: usize, turning: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count * turning);
    for place in first..first + count {
        for pair in 0..turning / 2 {
            let angle = place as f64 * ROPE_BASE.powf(-2.0 * pair as f64 / turning as f64);
            let (sin, cos) = angle.sin_cos();
            out.extend([cos as f32, sin as f32]);
        }
    }
    out
}

/// Turns the pairs of `head`, each two floats side by side.
fn turn_pairs(head: &mut [f32], turns: &[f32]) {
    for (pair, turn) in head.chunks_exact_mut(2).zip(turns.chunks_exact(2)) {
        let (a, b) = (pair[0], pair[1]);
        pair[0] = a * turn[0] - b * turn[1];
        pair[1] = b * turn[0] + a * turn[1];
    }
}

#[cfg(test)]
mod tests {
    use super::super::dac::tests::{REST, SHAPE, apply, rms, tensor, tiny_with};
    use super::*;
    use crate::gguf::testing::Builder;
    use crate::testing::Rng;

    const WIDTH: usize = 6;
    const HEAD_DIM: usize = 8;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const N_FF: usize = 10;
    /// Rows of each codebook's table, more than the codec has codes.
    const ENTRIES: usize = 8;
    /// Codes a frame, and the tower's layers: two shared, and one for each
    /// residual code.
    const GROUPS: usize = 3;
    const LAYERS: usize = 4;

    /// A tiny tower with a tiny decoder.
    fn tiny(seed: u64) -> (Projector, Drama3) {
        let mut rng = Rng(seed);
        let projector = tiny_with(DacFamily::Fish, seed, |file: &mut Builder| {
            file.u32("clip.gen.audio.attention.head_count", HEADS as u32);
            file.u32("clip.gen.audio.attention.head_count_kv", KV_HEADS as u32);
            file.f32("clip.gen.audio.attention.layer_norm_epsilon", 1e-6);
            let mut put = |name: &str, dims: &[usize], low: f32| {
                let n = dims.iter().product();
                let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
                file.tensor_f32(name, &dims, &rng.floats(n, low, 1.0));
            };
            let (w, q, k) = (WIDTH, HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
            for i in 0..LAYERS {
                let name = |part: &str| format!("a.gen.code.blk.{i}.{part}.weight");
                put(&name("embd"), &[w, ENTRIES], -1.0);
                for norm in ["enorm", "hnorm", "ln1", "ln2", "out_norm"] {
                    put(&name(norm), &[w], 0.5);
                }
                put(&name("eh_proj"), &[2 * w, w], -1.0);
                put(&name("attn_q"), &[w, q], -1.0);
                put(&name("attn_k"), &[w, k], -1.0);
                put(&name("attn_v"), &[w, k], -1.0);
                put(&name("attn_gate"), &[w, q], -1.0);
                put(&name("attn_out"), &[q, w], -1.0);
                put(&name("attn_q_norm"), &[HEAD_DIM], 0.5);
                put(&name("attn_k_norm"), &[HEAD_DIM], 0.5);
                put(&name("ffn_gate"), &[w, N_FF], -1.0);
                put(&name("ffn_up"), &[w, N_FF], -1.0);
                put(&name("ffn_down"), &[N_FF, w], -1.0);
            }
            put("a.gen.code.head.weight", &[w, ENTRIES, GROUPS - 1], -1.0);
            put("a.gen.code.embd.weight", &[w, ENTRIES, GROUPS], -1.0);
            put("a.gen.code.out_embd.weight", &[w, ENTRIES], -1.0);
        });
        let codec = Dac::bind_shaped(&projector, DacFamily::Fish, SHAPE).unwrap();
        let synth = Drama3::bind_with(&projector, codec).unwrap();
        (projector, synth)
    }

    /// Row `index` of a tensor of rows of the tower's width.
    fn row_of(projector: &Projector, name: &str, index: usize) -> Vec<f64> {
        tensor(projector.gguf(), name)[index * WIDTH..][..WIDTH].to_vec()
    }

    /// What the tower makes of every row, layer by layer, in double
    /// precision: from the hidden states, the frames that the rows were, and
    /// the frames that come after them. The last frame's codes are the best
    /// ones where they are missing.
    fn oracle(
        projector: &Projector,
        hidden: &[f32],
        read: &[Option<Vec<u32>>],
        next: &mut [Option<Vec<u32>>],
    ) {
        let file = projector.gguf();
        let mut x: Vec<Vec<f64>> = hidden
            .chunks(WIDTH)
            .map(|row| row.iter().map(|&v| f64::from(v)).collect())
            .collect();
        for i in 0..LAYERS {
            let name = |part: &str| format!("a.gen.code.blk.{i}.{part}");
            let weight = |part: &str| format!("a.gen.code.blk.{i}.{part}.weight");
            let group = i.saturating_sub(LAYERS + 1 - GROUPS);
            let both: Vec<Vec<f64>> = (0..x.len())
                .map(|t| {
                    let mut e = match &next[t] {
                        Some(codes) => row_of(projector, &weight("embd"), codes[group] as usize),
                        None => vec![0.0; WIDTH],
                    };
                    if let (0, Some(codes)) = (i, &read[t]) {
                        let at = 2 * ENTRIES + codes[2] as usize;
                        let row = row_of(projector, "a.gen.code.embd.weight", at);
                        e.iter_mut().zip(row).for_each(|(e, r)| *e += r);
                    }
                    let mut both = rms(file, &weight("enorm"), &e, 1e-6);
                    both.extend(rms(file, &weight("hnorm"), &x[t], 1e-6));
                    both
                })
                .collect();
            let mut mixed = apply(file, &name("eh_proj"), &both);
            let normed: Vec<Vec<f64>> = mixed
                .iter()
                .map(|row| rms(file, &weight("ln1"), row, 1e-6))
                .collect();
            let turned = |rows: Vec<Vec<f64>>, norm: &str| -> Vec<Vec<f64>> {
                let turn = |(place, row): (usize, Vec<f64>)| {
                    let mut out = Vec::new();
                    for head in row.chunks(HEAD_DIM) {
                        let mut head = rms(file, &weight(norm), head, 1e-6);
                        // Two floats of eight turn: one pair, by its place.
                        let (sin, cos) = (place as f64).sin_cos();
                        let (a, b) = (head[0], head[1]);
                        head[0] = a * cos - b * sin;
                        head[1] = a * sin + b * cos;
                        out.extend(head);
                    }
                    out
                };
                rows.into_iter().enumerate().map(turn).collect()
            };
            let q = turned(apply(file, &name("attn_q"), &normed), "attn_q_norm");
            let k = turned(apply(file, &name("attn_k"), &normed), "attn_k_norm");
            let v = apply(file, &name("attn_v"), &normed);
            let gate = apply(file, &name("attn_gate"), &normed);
            let heads: Vec<Vec<f64>> = (0..x.len())
                .map(|t| {
                    let mut out = Vec::new();
                    for head in 0..HEADS {
                        let query = &q[t][head * HEAD_DIM..][..HEAD_DIM];
                        let at = head / (HEADS / KV_HEADS) * HEAD_DIM;
                        let scores: Vec<f64> = (0..=t)
                            .map(|j| {
                                let key = &k[j][at..][..HEAD_DIM];
                                let dot: f64 = query.iter().zip(key).map(|(a, b)| a * b).sum();
                                (dot / (HEAD_DIM as f64).sqrt()).exp()
                            })
                            .collect();
                        let total: f64 = scores.iter().sum();
                        for d in 0..HEAD_DIM {
                            let sum: f64 = (0..=t).map(|j| scores[j] / total * v[j][at + d]).sum();
                            let gate = gate[t][head * HEAD_DIM + d];
                            out.push(sum / (1.0 + (-gate).exp()));
                        }
                    }
                    out
                })
                .collect();
            let add = |rows: &mut Vec<Vec<f64>>, more: Vec<Vec<f64>>| {
                for (row, more) in rows.iter_mut().zip(more) {
                    row.iter_mut().zip(more).for_each(|(a, b)| *a += b);
                }
            };
            add(&mut mixed, apply(file, &name("attn_out"), &heads));
            let normed: Vec<Vec<f64>> = mixed
                .iter()
                .map(|row| rms(file, &weight("ln2"), row, 1e-6))
                .collect();
            let gate = apply(file, &name("ffn_gate"), &normed);
            let up = apply(file, &name("ffn_up"), &normed);
            let gated: Vec<Vec<f64>> = gate
                .iter()
                .zip(&up)
                .map(|(gate, up)| {
                    let silu = gate.iter().map(|g| g / (1.0 + (-g).exp()));
                    silu.zip(up).map(|(g, u)| g * u).collect()
                })
                .collect();
            add(&mut mixed, apply(file, &name("ffn_down"), &gated));
            x = mixed
                .iter()
                .map(|row| rms(file, &weight("out_norm"), row, 1e-6))
                .collect();
            // The best code of the layer's head, for the row after the last.
            if i + 1 >= LAYERS + 2 - GROUPS {
                let place = i + GROUPS - LAYERS - 1;
                if let Some(codes) = next.last_mut().unwrap() {
                    if codes.len() == place + 1 {
                        let score = |code: usize| -> f64 {
                            let head =
                                row_of(projector, "a.gen.code.head.weight", place * ENTRIES + code);
                            head.iter().zip(x.last().unwrap()).map(|(a, b)| a * b).sum()
                        };
                        let best =
                            (0..REST).fold(0, |b, c| if score(c) > score(b) { c } else { b });
                        codes.push(best as u32);
                    }
                }
            }
        }
    }

    #[test]
    fn frames_follow_from_every_row_before_them() {
        for seed in 1..=6 {
            let (projector, synth) = tiny(seed);
            // Three tokens of text, two frames, and a token, after which the
            // backbone picks code 4.
            let known = [vec![1u32, 2, 3], vec![4, 0, 5]];
            let read = [
                None,
                None,
                None,
                Some(known[0].clone()),
                Some(known[1].clone()),
                None,
            ];
            let mut next: Vec<Option<Vec<u32>>> = read[1..].to_vec();
            next.push(Some(vec![4]));
            let hidden = Rng(seed + 100).floats(WIDTH * read.len(), -1.0, 1.0);
            oracle(&projector, &hidden, &read, &mut next);
            let want = next.pop().unwrap().unwrap();
            assert_eq!(want.len(), GROUPS);

            let frames: Vec<Option<&[u32]>> = read.iter().map(|codes| codes.as_deref()).collect();
            let (prompt, last) = hidden.split_at(5 * WIDTH);
            let frame_after = |state: &mut Drama3State| {
                synth
                    .frame(
                        &projector,
                        state,
                        last,
                        None,
                        4,
                        &CodeSampling::GREEDY,
                        &mut || 0.5,
                    )
                    .unwrap()
            };
            // The prompt's rows at once, one at a time, and in two parts.
            let mut results = Vec::new();
            for parts in [vec![5], vec![1; 5], vec![2, 3]] {
                let mut state = synth.state();
                let mut at = 0;
                for part in parts {
                    let rows = &prompt[at * WIDTH..(at + part) * WIDTH];
                    synth
                        .read(&projector, &mut state, rows, &frames[at..=at + part])
                        .unwrap();
                    at += part;
                }
                assert_eq!(state.rows(), 5);
                results.push(frame_after(&mut state));
                assert_eq!(state.rows(), 6);
            }
            assert!(results.windows(2).all(|pair| pair[0] == pair[1]), "{seed}");
            assert_eq!(results[0].codes, want, "seed {seed}");
            // The backbone reads the main code and code 1.
            let main = row_of(&projector, "a.gen.code.out_embd.weight", 4);
            let at = ENTRIES + want[1] as usize;
            let second = row_of(&projector, "a.gen.code.embd.weight", at);
            for ((ours, a), b) in results[0].row.iter().zip(main).zip(second) {
                assert!((f64::from(*ours) - (a + b) / 2f64.sqrt()).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn rows_and_codes_that_do_not_fit_are_refused() {
        let (projector, synth) = tiny(3);
        let mut state = synth.state();
        let hidden = vec![0.1f32; WIDTH];
        let mut frame = |hidden: &[f32], last: Option<&[u32]>, code0: u32| {
            let sampling = CodeSampling::GREEDY;
            synth.frame(
                &projector,
                &mut state,
                hidden,
                last,
                code0,
                &sampling,
                &mut || 0.0,
            )
        };
        assert!(frame(&hidden[1..], None, 1).is_err());
        assert!(frame(&hidden, None, ENTRIES as u32).is_err());
        assert!(frame(&hidden, Some(&[1, 2]), 1).is_err());
        assert!(frame(&hidden, Some(&[1, 2, ENTRIES as u32]), 1).is_err());
        assert!(frame(&hidden, Some(&[1, 2, 3]), 1).is_ok());
        assert!(
            synth
                .read(&projector, &mut synth.state(), &hidden, &[None])
                .is_err()
        );
        assert_eq!(synth.main_codes(), ENTRIES);
    }

    #[test]
    fn a_pair_turns_by_its_place() {
        let at = turns(3, 2, 4);
        let mut head = [1.0f32, 0.0, 0.0, 1.0];
        turn_pairs(&mut head, &at[4..]);
        let slow = 4.0 * ROPE_BASE.powf(-0.5);
        let want = [4f64.cos(), 4f64.sin(), -slow.sin(), slow.cos()];
        for (ours, want) in head.iter().zip(want) {
            assert!((f64::from(*ours) - want).abs() < 1e-6);
        }
    }
}
