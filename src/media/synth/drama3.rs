//! Drama 3's synthesizer (`drama3_gen`): its codebook tower, which picks
//! the residual codes of each frame, and the Fish DAC, which makes 2,048
//! samples at 44.1 kHz of each frame ([`Dac`]). llama.cpp runs it in
//! `tools/mtmd/models/drama3-gen.cpp`, and Fish Audio's code is
//! `FishOmniAudioDecoder` (`fish_omni/tower.py`).
//!
//! The backbone, a Qwen3.5 with experts, picks the main code of each frame.
//! The tower runs on every row the backbone reads, the prompt's too, and
//! keeps the keys and values of all of them ([`TowerState`]): its layers
//! attend over the whole sequence, not over one frame. Each layer mixes the
//! row of a code into the hidden state, then runs a block:
//!
//! ```text
//! mixed = eh_proj([norm(e * speech + unseen); norm(x)])
//! mixed += out(attention(...) * sigmoid(gate))     of norm(mixed)
//! mixed += down(silu(gate(norm(mixed))) * up(norm(mixed)))
//! x = norm(mixed)
//! ```
//!
//! `e` is the layer's row of a code: the main code in the four shared
//! layers, and in each layer after them the code the layer before picked.
//! It is zero where the next row is text (`speech`). `unseen` is the sum of
//! the codebook rows of codes 2 to 9 of the frame the row read, added in
//! the first layer alone: the backbone saw only codes 0 and 1 of it. Each
//! layer after the shared ones has a head that picks a residual code.
//! Queries and keys are normalized by head and turned on their first 64 of
//! 256 dimensions, pairs side by side, at a base of 10^7. The backbone then
//! reads the main code's row and code 1's, over the root of 2.
//!
//! The tower draws as Fish Audio's code does: at its SDK's temperature of
//! 0.7, from the best 30, and of those within a top-p of 0.7 at that
//! temperature, the code that crosses it left out. llama.cpp draws at 1.0
//! from the best 30 within 0.9, the crossing code kept, as sglang-omni
//! does. This follows the model's code.

use super::super::Projector;
use super::super::vision::read_row;
use super::dac::{Dac, DacFamily};
use super::predictor::{self, CodeFrame, Nucleus, Rows, CodeSampling};
use crate::error::{Error, Result};
use crate::model::Linear;

/// The rows the tower attends over at most: llama.cpp's capacity
/// (`n_pos_max`), the prompt and the frames.
pub const MOST_ROWS: usize = 4096;

/// The dimensions of a head that turn, and the base they turn by, from
/// Drama 3's `audio_decoder_config` (`rotary_percent`, `rope_base`), which
/// the mmproj files do not hold.
const ROTARY: usize = 64;
const ROPE_BASE: f64 = 10_000_000.0;

/// What the backbone reads after the row the tower runs on.
#[derive(Clone, Copy, Debug)]
pub enum Next<'a> {
    /// A token of text: the tower only keeps the row.
    Text,
    /// A frame whose main code the backbone picked: the tower picks the
    /// others.
    Speech(u32),
    /// A frame whose codes are known, all of them: the tower reads them
    /// and picks none, as for the frames of a reference.
    Forced(&'a [u32]),
}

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

/// What the tower keeps of the rows it ran on: their place, and each
/// layer's keys and values of all of them.
pub struct TowerState {
    position: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl TowerState {
    /// The rows the tower ran on.
    pub fn rows(&self) -> usize {
        self.position
    }
}

/// Drama 3's synthesizer, bound to the tensors of a file.
pub struct Drama3 {
    layers: Vec<TowerLayer>,
    /// The layers before the first head.
    shared: usize,
    /// The heads of the residual codes, `codes` rows each, stacked.
    heads: Linear,
    codes: usize,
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

impl Drama3 {
    /// How Fish Audio's code draws the tower's codes: its SDK's defaults,
    /// top-k and top-p at the temperature, the code that crosses top-p left
    /// out.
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
        let (heads, head_width, codes) = predictor::stacked(projector, "a.gen.code.head.weight")?;
        let (tables, table_width, entries) =
            predictor::stacked(projector, "a.gen.code.embd.weight")?;
        let (first, first_width, _) = predictor::stacked(projector, "a.gen.code.out_embd.weight")?;
        let Some(layer) = layers.first() else {
            return Err(Error::format("the tower has no layers"));
        };
        let width = layer.enorm.len();
        let head_dim = layer.q.rows / head_count;
        let n_heads = heads.rows / codes;
        let fits = |layer: &TowerLayer| {
            let wide = |linear: &Linear| linear.matrix.cols == width;
            layer.enorm.len() == width
                && layer.hnorm.len() == width
                && layer.embd.matrix.cols == width
                && layer.eh_proj.matrix.cols == 2 * width
                && layer.eh_proj.rows == width
                && [&layer.q, &layer.k, &layer.v, &layer.gate]
                    .iter()
                    .all(|m| wide(m))
                && layer.q.rows == head_count * head_dim
                && layer.gate.rows == layer.q.rows
                && layer.k.rows == kv_heads * head_dim
                && layer.v.rows == layer.k.rows
                && layer.out.matrix.cols == layer.q.rows
                && layer.out.rows == width
                && layer.q_norm.len() == head_dim
                && layer.k_norm.len() == head_dim
                && wide(&layer.ffn_gate)
                && wide(&layer.ffn_up)
                && layer.ffn_up.rows == layer.ffn_gate.rows
                && layer.ffn_down.matrix.cols == layer.ffn_gate.rows
                && layer.ffn_down.rows == width
                && layer.out_norm.len() == width
        };
        let fits = layers.iter().all(fits)
            && head_dim >= ROTARY
            && head_count % kv_heads == 0
            && n_heads > 0
            && n_heads < layers.len()
            && n_heads + 1 == codec.groups()
            && tables.rows / entries == codec.groups()
            && [head_width, table_width, first_width]
                .iter()
                .all(|&w| w == width)
            && codes <= entries;
        if !fits {
            return Err(Error::format("the codebook tower does not fit together"));
        }
        Ok(Drama3 {
            shared: layers.len() - n_heads,
            layers,
            heads,
            codes,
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

    /// The width of the backbone's rows, which [`row`](Self::row) reads and
    /// makes.
    pub fn width(&self) -> usize {
        self.layers[0].enorm.len()
    }

    /// The decoder of its codes.
    pub fn codec(&self) -> &Dac {
        &self.codec
    }

    /// A tower that has run on no rows.
    pub fn state(&self) -> TowerState {
        TowerState {
            position: 0,
            keys: vec![Vec::new(); self.layers.len()],
            values: vec![Vec::new(); self.layers.len()],
        }
    }

    /// Runs the tower on a row the backbone read, after the rows `state`
    /// holds: `hidden`, the backbone's hidden state there, and `read`, the
    /// codes of the frame the row was, if it was one. `next` says what the
    /// backbone reads after it. For a frame, the result is its codes and
    /// the row the backbone reads for it. Each code the tower picks is
    /// drawn by a number from `draw`, in `[0, 1)`.
    pub fn row(
        &self,
        projector: &Projector,
        state: &mut TowerState,
        hidden: &[f32],
        read: Option<&[u32]>,
        next: Next<'_>,
        sampling: &CodeSampling,
        draw: &mut dyn FnMut() -> f32,
    ) -> Result<Option<CodeFrame>> {
        let width = self.width();
        let groups = self.codec.groups();
        if hidden.len() != width {
            return Err(Error::invalid(format!(
                "a hidden state of {} values for a backbone of {width}",
                hidden.len()
            )));
        }
        if state.position >= MOST_ROWS {
            return Err(Error::invalid(format!(
                "the codebook tower holds at most {MOST_ROWS} rows"
            )));
        }
        let code0 = match next {
            Next::Text => None,
            Next::Speech(code) => Some(code),
            Next::Forced(codes) if codes.len() == groups => Some(codes[0]),
            Next::Forced(codes) => {
                return Err(Error::invalid(format!(
                    "{} codes are not a frame of {groups}",
                    codes.len()
                )));
            }
        };
        if code0.is_some_and(|code| code as usize >= self.entries.min(self.first.rows)) {
            return Err(Error::invalid("the main code is not one of the tower's"));
        }
        if read.is_some_and(|codes| codes.len() != groups) {
            return Err(Error::invalid(format!(
                "a frame read is not {groups} codes"
            )));
        }
        let map = projector.gguf().mapping();
        let mut row = vec![0.0f32; width];
        // What the backbone did not see of the frame the row was.
        let mut unseen = vec![0.0f32; width];
        if let Some(codes) = read {
            for (group, &code) in codes.iter().enumerate().skip(2) {
                let code = (code as usize).min(self.entries - 1);
                read_row(
                    map,
                    &self.tables.matrix,
                    group * self.entries + code,
                    &mut row,
                );
                unseen.iter_mut().zip(&row).for_each(|(u, r)| *u += r);
            }
        }
        let position = state.position;
        let mut x = hidden.to_vec();
        let mut codes = vec![code0.unwrap_or(0)];
        let mut code = codes[0];
        for (index, ((layer, keys), values)) in self
            .layers
            .iter()
            .zip(&mut state.keys)
            .zip(&mut state.values)
            .enumerate()
        {
            // The layer's row of the code, nothing where the next row is
            // text, and what the backbone did not see in the first layer.
            let mut e = vec![0.0f32; width];
            if code0.is_some() {
                let code = (code as usize).min(layer.embd.rows - 1);
                read_row(map, &layer.embd.matrix, code, &mut e);
            }
            if index == 0 {
                e.iter_mut().zip(&unseen).for_each(|(e, u)| *e += u);
            }
            x = self.layer(projector, layer, &x, e, keys, values, position);
            if index < self.shared || code0.is_none() {
                continue;
            }
            let place = index - self.shared;
            code = match next {
                Next::Forced(given) => given[place + 1],
                _ => {
                    let head = self.heads.part(place * self.codes, self.codes);
                    let scores = self.rows.multiply(projector, &x, &head);
                    predictor::sample(&scores, sampling, draw())
                }
            };
            codes.push(code);
        }
        state.position += 1;
        let Some(code0) = code0 else {
            return Ok(None);
        };
        // The backbone's rows of the main code and of code 1.
        let mut sum = vec![0.0f32; width];
        read_row(map, &self.first.matrix, code0 as usize, &mut sum);
        let code1 = (codes[1] as usize).min(self.entries - 1);
        read_row(map, &self.tables.matrix, self.entries + code1, &mut row);
        let scale = 1.0 / 2f32.sqrt();
        sum.iter_mut()
            .zip(&row)
            .for_each(|(s, r)| *s = (*s + r) * scale);
        Ok(Some(CodeFrame { codes, row: sum }))
    }

    /// A layer of the tower on the row `x`, with the code's row `e`, at
    /// `position`: its keys and values join those of the rows before.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        projector: &Projector,
        layer: &TowerLayer,
        x: &[f32],
        mut e: Vec<f32>,
        keys: &mut Vec<f32>,
        values: &mut Vec<f32>,
        position: usize,
    ) -> Vec<f32> {
        let (heads, kv_heads, head_dim, eps) =
            (self.head_count, self.kv_heads, self.head_dim, self.eps);
        let mut h = x.to_vec();
        rms_norm(&mut e, &layer.enorm, eps);
        rms_norm(&mut h, &layer.hnorm, eps);
        e.extend_from_slice(&h);
        let mixed = self.rows.multiply(projector, &e, &layer.eh_proj);
        let mut cur = mixed.clone();
        rms_norm(&mut cur, &layer.norm1, eps);
        let (mut q, mut k) = (vec![0.0f32; layer.q.rows], vec![0.0f32; layer.k.rows]);
        let (mut v, mut gate) = (vec![0.0f32; layer.v.rows], vec![0.0f32; layer.gate.rows]);
        let mut maps = [
            (&layer.q, &mut q[..]),
            (&layer.k, &mut k[..]),
            (&layer.v, &mut v[..]),
            (&layer.gate, &mut gate[..]),
        ];
        self.rows.multiply_into(projector, &cur, &mut maps);
        // Each head normalized, then its first dimensions turned, the
        // pairs side by side.
        for (row, norm) in [(&mut q, &layer.q_norm), (&mut k, &layer.k_norm)] {
            for head in row.chunks_mut(head_dim) {
                rms_norm(head, norm, eps);
                for (pair, values) in head[..ROTARY].chunks_exact_mut(2).enumerate() {
                    let angle =
                        position as f64 * ROPE_BASE.powf(-2.0 * pair as f64 / ROTARY as f64);
                    let (sin, cos) = angle.sin_cos();
                    let (sin, cos) = (sin as f32, cos as f32);
                    let (a, b) = (values[0], values[1]);
                    values[0] = a * cos - b * sin;
                    values[1] = b * cos + a * sin;
                }
            }
        }
        keys.extend_from_slice(&k);
        values.extend_from_slice(&v);
        // Every head attends to every row so far, a pair of keys and values
        // serving `heads / kv_heads` heads, gated after.
        let rows = position + 1;
        let group = heads / kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut mixed_heads = vec![0.0f32; heads * head_dim];
        let pool = projector.pool();
        let out_at = super::super::SharedOut(mixed_heads.as_mut_ptr());
        let (keys, values) = (&keys[..], &values[..]);
        pool.run(heads, &|head| {
            let query = &q[head * head_dim..][..head_dim];
            let shared = head / group;
            let part = |row: usize| (row * kv_heads + shared) * head_dim;
            let mut scores: Vec<f32> = (0..rows)
                .map(|row| {
                    let key = &keys[part(row)..][..head_dim];
                    query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let top = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut total = 0.0f32;
            for score in scores.iter_mut() {
                *score = (*score - top).exp();
                total += *score;
            }
            // SAFETY: each head writes its own part of the row.
            let out = unsafe { out_at.slice(head * head_dim, head_dim) };
            out.fill(0.0);
            for (row, weight) in scores.iter().enumerate() {
                for (o, v) in out.iter_mut().zip(&values[part(row)..][..head_dim]) {
                    *o += weight / total * v;
                }
            }
        });
        for (value, g) in mixed_heads.iter_mut().zip(&gate) {
            *value *= 1.0 / (1.0 + (-g).exp());
        }
        let mut cur = mixed;
        add(
            &mut cur,
            &self.rows.multiply(projector, &mixed_heads, &layer.out),
        );
        let mut h = cur.clone();
        rms_norm(&mut h, &layer.norm2, eps);
        let (mut up_gate, mut up) = (
            vec![0.0f32; layer.ffn_gate.rows],
            vec![0.0f32; layer.ffn_up.rows],
        );
        let mut maps = [
            (&layer.ffn_gate, &mut up_gate[..]),
            (&layer.ffn_up, &mut up[..]),
        ];
        self.rows.multiply_into(projector, &h, &mut maps);
        for (g, u) in up_gate.iter_mut().zip(&up) {
            *g = *g / (1.0 + (-*g).exp()) * u;
        }
        add(
            &mut cur,
            &self.rows.multiply(projector, &up_gate, &layer.ffn_down),
        );
        rms_norm(&mut cur, &layer.out_norm, eps);
        cur
    }
}

impl TowerLayer {
    /// Binds the layer whose tensors are under `name`.
    fn bind(projector: &Projector, name: &str) -> Result<TowerLayer> {
        let part = |what: &str| format!("{name}.{what}");
        let file = projector.gguf();
        let vector = |what: &str| -> Result<Vec<f32>> {
            let full = part(what);
            let tensor = file
                .tensor(&full)
                .ok_or_else(|| Error::format(format!("missing tensor: {full}")))?;
            projector.vector(&full, tensor.n_elements())
        };
        let (embd, _, _) = predictor::stacked(projector, &part("embd.weight"))?;
        Ok(TowerLayer {
            embd,
            enorm: vector("enorm.weight")?,
            hnorm: vector("hnorm.weight")?,
            eh_proj: predictor::map(projector, &part("eh_proj"))?,
            norm1: vector("ln1.weight")?,
            q: predictor::map(projector, &part("attn_q"))?,
            k: predictor::map(projector, &part("attn_k"))?,
            v: predictor::map(projector, &part("attn_v"))?,
            gate: predictor::map(projector, &part("attn_gate"))?,
            out: predictor::map(projector, &part("attn_out"))?,
            q_norm: vector("attn_q_norm.weight")?,
            k_norm: vector("attn_k_norm.weight")?,
            norm2: vector("ln2.weight")?,
            ffn_gate: predictor::map(projector, &part("ffn_gate"))?,
            ffn_up: predictor::map(projector, &part("ffn_up"))?,
            ffn_down: predictor::map(projector, &part("ffn_down"))?,
            out_norm: vector("out_norm.weight")?,
        })
    }
}

/// RMS norm of `x`, times `gain`.
fn rms_norm(x: &mut [f32], gain: &[f32], eps: f32) {
    let mean = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64;
    let scale = (1.0 / (mean + f64::from(eps)).sqrt()) as f32;
    x.iter_mut().zip(gain).for_each(|(v, g)| *v *= scale * g);
}

/// `x += y`.
fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}
