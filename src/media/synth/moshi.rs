//! Moshi's ear (`moshi`) and voice (`moshi_gen`), as Kyutai's code runs
//! them for Hibiki and llama.cpp's `mtmd` ports them (`moshi.cpp`).
//!
//! Moshi listens and speaks at once, a frame every 80 ms. Each frame of
//! what it hears goes through Mimi's encoder as a stream (`mimi.rs`), and
//! Mimi's split quantizer gives it a code from each of its codebooks: one
//! of meaning, then those of sound. The language model reads the sum of a
//! table's row for each code, of the text token it wrote last and of the
//! codes it spoke last. Its tables have an extra row after the codebook's,
//! the initial code, which a stream reads before there is a code to read.
//!
//! To speak a frame, the language model's hidden state and the text token
//! sampled from it go to a small transformer over the codebooks, the
//! depformer. Its first step reads the hidden state, mapped to its width,
//! and the text token's row; each later step reads the hidden state again,
//! through a map of its own, and the row of the code the step before chose.
//! Its blocks have weights of their own for each step (the last set serving
//! the steps past it), RMS norms, attention to the steps before within the
//! frame without positions, and gated SiLU networks. Each step's head scores
//! the codes of its codebook, and a code is drawn: the most likely one at
//! a temperature of zero, otherwise one of the most likely `top_k`. The rows
//! of the codes drawn are summed into what the language model reads of them
//! next. llama.cpp calls this `GEN_CODE`.
//!
//! The codes of a frame turn into sound through the quantizer's decoding and
//! Mimi's decoder, which streams (`GEN_WAV`).
//!
//! Moshi's Mimi computes the exact GELU, with the error function. llama.cpp
//! computes the tanh form for it, as for Pocket TTS's Mimi. This follows the
//! model. The draw of a code takes the random number of each step from the
//! caller and follows llama.cpp's: the candidates in its order, which is the
//! most likely first but for the first two, swapped, and the first whose
//! running sum of probabilities passes the number. Moshi's own code draws
//! with PyTorch's multinomial, which nothing but PyTorch reproduces.

use super::super::{Kind, Projector, vit};
use super::mimi::{self, Gelu, SplitRvq};
use crate::error::{Error, Result};
use crate::model::Linear;

/// The heads of the transformers of Moshi's Mimi (`_transformer_kwargs` of
/// Moshi's code), where the file does not say. Its settings of the ear say,
/// and the transformers are the same both ways.
const MIMI_HEADS: usize = 8;

/// Moshi's ear: Mimi's encoder, its quantizer, and the language model's
/// tables of the codes it hears.
pub struct MoshiEar {
    encoder: mimi::Encoder,
    quantizer: SplitRvq,
    /// The tables, one after another: `entries` rows of `width` each.
    tables: Linear,
    entries: usize,
    width: usize,
}

/// What the ear keeps between the calls of a stream.
#[derive(Clone)]
pub struct MoshiEarState {
    encoder: mimi::EncoderState,
}

impl MoshiEar {
    /// Binds the ear of `projector`'s file.
    pub fn bind(projector: &Projector) -> Result<MoshiEar> {
        let settings = projector
            .settings(Kind::Sound)
            .ok_or_else(|| Error::invalid("this file has no encoder of sounds"))?;
        let encoder = mimi::Encoder::bind(projector, settings.heads, Gelu::Erf)?;
        let quantizer = SplitRvq::bind(projector, "a.codec.vq", encoder.width())?;
        let (width, entries, tables) = table_shape(projector, "mm.a.code_embd.weight")?;
        if tables != quantizer.count() || entries <= quantizer.bins() {
            return Err(Error::format(
                "the tables of codes do not match the codebooks",
            ));
        }
        Ok(MoshiEar {
            tables: vit::matrix_of(projector, "mm.a.code_embd.weight", entries * tables)?,
            encoder,
            quantizer,
            entries,
            width,
        })
    }

    /// A state of nothing heard.
    pub fn start(&self) -> MoshiEarState {
        MoshiEarState {
            encoder: self.encoder.start(),
        }
    }

    /// The samples of a frame, 80 ms at 24 kHz.
    pub fn frame_samples(&self) -> usize {
        self.encoder.frame_samples()
    }

    /// The codes of a frame: one for each codebook.
    pub fn codebooks(&self) -> usize {
        self.quantizer.count()
    }

    /// The width of the rows, the language model's.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The codes of `samples`, at 24 kHz, a whole number of frames of them,
    /// after what `state` has heard: a frame's codes after another's.
    pub fn codes(
        &self,
        projector: &Projector,
        state: &mut MoshiEarState,
        samples: &[f32],
    ) -> Result<Vec<u32>> {
        if samples.len() % self.frame_samples() != 0 {
            return Err(Error::invalid(format!(
                "the ear hears whole frames of {} samples",
                self.frame_samples()
            )));
        }
        let latents = self.encoder.encode(projector, &mut state.encoder, samples);
        self.quantizer.encode(projector, &latents)
    }

    /// The rows of `codes`, a frame's after another's: a row of the table
    /// of each code's codebook, for each code. A code may be the initial
    /// one, and none past it.
    pub fn rows(&self, projector: &Projector, codes: &[u32]) -> Result<Vec<f32>> {
        if codes.iter().any(|&code| code as usize >= self.entries) {
            return Err(Error::invalid("a code is past the tables of codes"));
        }
        let count = self.codebooks();
        let map = projector.gguf().mapping();
        let mut rows = vec![0.0f32; codes.len() * self.width];
        for (at, (row, &code)) in rows.chunks_exact_mut(self.width).zip(codes).enumerate() {
            let entry = (at % count) * self.entries + code as usize;
            super::super::vision::read_row(map, &self.tables.matrix, entry, row);
        }
        Ok(rows)
    }

    /// The initial code, which the tables have after the codebook's codes.
    pub fn initial_code(&self) -> u32 {
        (self.entries - 1) as u32
    }

    /// The rows of the initial codes, one for each codebook: the last row
    /// of each table.
    pub fn initial_rows(&self, projector: &Projector) -> Vec<f32> {
        let initial = vec![self.initial_code(); self.codebooks()];
        self.rows(projector, &initial)
            .expect("the initial codes have rows")
    }
}

/// A block of the depformer, whose maps hold a set of weights for each
/// step, one after another.
struct Block {
    norm1: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    norm2: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// Moshi's voice: the depformer, and the codes' way to sound.
pub struct Moshi {
    /// The maps of the hidden state, one for each set of weights.
    proj_in: Linear,
    /// The rows of the text tokens, and of each codebook's codes but the
    /// last's, which the next step reads.
    text: Linear,
    codes: Linear,
    /// The heads, one for each codebook.
    heads: Linear,
    blocks: Vec<Block>,
    /// The language model's tables of the codes spoken.
    feedback: Linear,
    quantizer: SplitRvq,
    decoder: mimi::Decoder,
    /// Widths: the language model's, the depformer's, its network's.
    hidden: usize,
    width: usize,
    n_ff: usize,
    attention_heads: usize,
    eps: f32,
    /// The codebooks, the sets of weights, the codes of a codebook, the
    /// rows of a table of the language model, and the text tokens.
    count: usize,
    sets: usize,
    bins: usize,
    entries: usize,
    tokens: usize,
}

/// What the voice keeps between the calls of a stream: the decoder's state.
#[derive(Clone)]
pub struct MoshiState {
    decoder: mimi::DecoderState,
}

/// What the depformer makes of a frame: its codes, one for each codebook,
/// and the row the language model reads of them.
#[derive(Clone, Debug)]
pub struct MoshiFrame {
    pub codes: Vec<u32>,
    pub row: Vec<f32>,
}

impl Moshi {
    /// The temperature and the number of candidates of Hibiki's draws of
    /// codes, its `lm_gen_config`.
    pub const TEMPERATURE: f32 = 0.8;
    pub const TOP_K: usize = 250;

    /// Binds the voice of `projector`'s file.
    pub fn bind(projector: &Projector) -> Result<Moshi> {
        let file = projector.gguf();
        let read = |key: &str| {
            file.get_usize(&format!("clip.gen.audio.{key}"))
                .filter(|&value| value > 0)
                .ok_or_else(|| Error::format(format!("clip.gen.audio.{key} is missing")))
        };
        let attention_heads = read("attention.head_count")?;
        let eps = file
            .get_f32("clip.gen.audio.attention.layer_norm_epsilon")
            .filter(|eps| eps.is_finite() && *eps >= 0.0)
            .unwrap_or(1e-8);
        let (hidden, width, sets) = table_shape(projector, "a.gen.code.proj_in.weight")?;
        let (_, bins, count) = table_shape(projector, "a.gen.code.head.weight")?;
        let (feedback_width, entries, feedback_count) =
            table_shape(projector, "a.gen.code.out_embd.weight")?;
        let (code_width, code_entries, code_count) =
            table_shape(projector, "a.gen.code.embd.weight")?;
        let tokens = file
            .tensor("a.gen.code.tok_embd.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: a.gen.code.tok_embd.weight"))?;
        let fits = sets <= count
            && feedback_width == hidden
            && feedback_count == count
            && entries > bins
            && code_width == width
            && code_count + 1 == count
            && code_entries >= bins;
        if !fits || width % attention_heads != 0 {
            return Err(Error::format("the depformer's tensors do not fit together"));
        }
        let n_ff = file
            .tensor("a.gen.code.blk.0.ffn_up.weight")
            .and_then(|tensor| tensor.dims.get(1).copied())
            .ok_or_else(|| Error::format("missing tensor: a.gen.code.blk.0.ffn_up.weight"))?;
        let count_blocks = (0..)
            .take_while(|block| {
                file.tensor(&format!("a.gen.code.blk.{block}.attn_q.weight"))
                    .is_some()
            })
            .count();
        let mut blocks = Vec::with_capacity(count_blocks);
        for index in 0..count_blocks {
            let name = |part: &str| format!("a.gen.code.blk.{index}.{part}");
            let stack = |part: &str, rows: usize, cols: usize| -> Result<Linear> {
                let weight = name(&format!("{part}.weight"));
                let tensor = file
                    .tensor(&weight)
                    .ok_or_else(|| Error::format(format!("missing tensor: {weight}")))?;
                if tensor.dims != [cols, rows, sets] {
                    return Err(Error::format(format!(
                        "{weight} has shape {:?}",
                        tensor.dims
                    )));
                }
                vit::matrix_of(projector, &weight, rows * sets)
            };
            blocks.push(Block {
                norm1: projector.vector(&name("ln1.weight"), width)?,
                q: stack("attn_q", width, width)?,
                k: stack("attn_k", width, width)?,
                v: stack("attn_v", width, width)?,
                out: stack("attn_out", width, width)?,
                norm2: projector.vector(&name("ln2.weight"), width)?,
                gate: stack("ffn_gate", n_ff, width)?,
                up: stack("ffn_up", n_ff, width)?,
                down: stack("ffn_down", width, n_ff)?,
            });
        }
        let mimi_heads = projector
            .settings(Kind::Sound)
            .map_or(MIMI_HEADS, |settings| settings.heads);
        let decoder = mimi::Decoder::bind(projector, mimi_heads, Gelu::Erf)?;
        let quantizer = SplitRvq::bind(projector, "a.gen.wav.quant", decoder.width())?;
        if quantizer.count() != count || quantizer.bins() != bins {
            return Err(Error::format("the codebooks do not match the depformer"));
        }
        Ok(Moshi {
            proj_in: vit::matrix_of(projector, "a.gen.code.proj_in.weight", width * sets)?,
            text: vit::matrix_of(projector, "a.gen.code.tok_embd.weight", tokens)?,
            codes: vit::matrix_of(
                projector,
                "a.gen.code.embd.weight",
                code_entries * code_count,
            )?,
            heads: vit::matrix_of(projector, "a.gen.code.head.weight", bins * count)?,
            blocks,
            feedback: vit::matrix_of(projector, "a.gen.code.out_embd.weight", entries * count)?,
            quantizer,
            decoder,
            hidden,
            width,
            n_ff,
            attention_heads,
            eps,
            count,
            sets,
            bins,
            entries,
            tokens,
        })
    }

    /// The codes of a frame: one for each codebook.
    pub fn codebooks(&self) -> usize {
        self.count
    }

    /// The width of the language model's hidden states and rows.
    pub fn hidden_width(&self) -> usize {
        self.hidden
    }

    /// The initial code, which the tables have after the codebook's codes.
    pub fn initial_code(&self) -> u32 {
        (self.entries - 1) as u32
    }

    /// The samples of sound a frame makes, at 24 kHz.
    pub fn frame_samples(&self) -> usize {
        self.decoder.frame_samples()
    }

    /// The codes of a frame from `hidden`, the language model's hidden state,
    /// and `token`, the text token sampled from it, and the row the language
    /// model reads of them. A code is the most likely one at a `temperature`
    /// of zero. Otherwise it is drawn among the `top_k` most likely (all of
    /// them for zero) with the random number of its codebook in `random`,
    /// one in 0 to 1 for each, as llama.cpp draws it.
    pub fn frame(
        &self,
        projector: &Projector,
        hidden: &[f32],
        token: u32,
        (temperature, top_k): (f32, usize),
        random: &[f32],
    ) -> Result<MoshiFrame> {
        if hidden.len() != self.hidden {
            return Err(Error::invalid(format!(
                "the depformer reads hidden states of {}",
                self.hidden
            )));
        }
        if token as usize >= self.tokens {
            return Err(Error::invalid(
                "the text token is past the depformer's table",
            ));
        }
        let drawn = temperature > 0.0;
        if drawn && random.len() != self.count {
            return Err(Error::invalid(format!(
                "the depformer draws with a random number for each of its {} codebooks",
                self.count
            )));
        }
        let (width, map) = (self.width, projector.gguf().mapping());
        // The keys and values of the steps so far, for each block.
        let mut keys = vec![Vec::with_capacity(self.count * width); self.blocks.len()];
        let mut values = keys.clone();
        let mut codes = Vec::with_capacity(self.count);
        let mut x = vec![0.0f32; width];
        let mut previous = vec![0.0f32; width];
        let mut logits = vec![0.0f32; self.bins];
        for step in 0..self.count {
            let set = step.min(self.sets - 1);
            match step {
                0 => super::super::vision::read_row(
                    map,
                    &self.text.matrix,
                    token as usize,
                    &mut previous,
                ),
                _ => {
                    let row = (step - 1) * self.entries_of_codes() + codes[step - 1] as usize;
                    super::super::vision::read_row(map, &self.codes.matrix, row, &mut previous);
                }
            }
            let proj_in = self.proj_in.part(set * width, width);
            vit::multiply(projector, hidden, self.hidden, &mut [(&proj_in, &mut x)]);
            vit::add(&mut x, &previous);
            for (block, (keys, values)) in self.blocks.iter().zip(keys.iter_mut().zip(&mut values))
            {
                self.block(projector, block, set, &mut x, keys, values);
            }
            let head = self.heads.part(step * self.bins, self.bins);
            vit::multiply(projector, &x, width, &mut [(&head, &mut logits)]);
            let code = match drawn {
                true => draw(&mut logits, temperature, top_k, random[step]),
                false => most_likely(&logits),
            };
            codes.push(code);
        }
        let row = self.row_of(projector, &codes)?;
        Ok(MoshiFrame { codes, row })
    }

    /// The rows of each codebook's table of the depformer, where a code's
    /// row is.
    fn entries_of_codes(&self) -> usize {
        self.codes.rows / (self.count - 1)
    }

    /// One block of the depformer for the step whose weights are `set`, on
    /// `x`, in place, with the keys and values of the steps before.
    fn block(
        &self,
        projector: &Projector,
        block: &Block,
        set: usize,
        x: &mut [f32],
        keys: &mut Vec<f32>,
        values: &mut Vec<f32>,
    ) {
        let (width, n_ff) = (self.width, self.n_ff);
        let part = |map: &Linear, rows: usize| map.part(set * rows, rows);
        let mut h = x.to_vec();
        vit::rms_norm(&mut h, &block.norm1, self.eps);
        let (mut q, mut k, mut v) = (
            vec![0.0f32; width],
            vec![0.0f32; width],
            vec![0.0f32; width],
        );
        let (qm, km, vm) = (
            part(&block.q, width),
            part(&block.k, width),
            part(&block.v, width),
        );
        vit::multiply(
            projector,
            &h,
            width,
            &mut [(&qm, &mut q), (&km, &mut k), (&vm, &mut v)],
        );
        keys.extend_from_slice(&k);
        values.extend_from_slice(&v);
        // Each head attends to the steps so far, its own included.
        let head_dim = width / self.attention_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let steps = keys.len() / width;
        let mut mixed = vec![0.0f32; width];
        let mut scores = vec![0.0f32; steps];
        for head in 0..self.attention_heads {
            let dims = head * head_dim..(head + 1) * head_dim;
            for (score, key) in scores.iter_mut().zip(keys.chunks_exact(width)) {
                let dot: f32 = q[dims.clone()]
                    .iter()
                    .zip(&key[dims.clone()])
                    .map(|(a, b)| a * b)
                    .sum();
                *score = dot * scale;
            }
            projector.kernels().softmax(&mut scores);
            for (&weight, value) in scores.iter().zip(values.chunks_exact(width)) {
                for (out, &v) in mixed[dims.clone()].iter_mut().zip(&value[dims.clone()]) {
                    *out += weight * v;
                }
            }
        }
        let out = part(&block.out, width);
        let mut added = vec![0.0f32; width];
        vit::multiply(projector, &mixed, width, &mut [(&out, &mut added)]);
        vit::add(x, &added);
        let mut h = x.to_vec();
        vit::rms_norm(&mut h, &block.norm2, self.eps);
        let (gate_map, up_map) = (part(&block.gate, n_ff), part(&block.up, n_ff));
        let (mut gate, mut up) = (vec![0.0f32; n_ff], vec![0.0f32; n_ff]);
        vit::multiply(
            projector,
            &h,
            width,
            &mut [(&gate_map, &mut gate), (&up_map, &mut up)],
        );
        projector.kernels().silu_mul(&mut gate, &up);
        let down = part(&block.down, width);
        vit::multiply(projector, &gate, n_ff, &mut [(&down, &mut added)]);
        vit::add(x, &added);
    }

    /// The row the language model reads of `codes`, a frame's: the sum of a
    /// row of each codebook's table. A code may be the initial one.
    pub fn row_of(&self, projector: &Projector, codes: &[u32]) -> Result<Vec<f32>> {
        if codes.len() != self.count || codes.iter().any(|&code| code as usize >= self.entries) {
            return Err(Error::invalid(format!(
                "a frame is {} codes, each below {}",
                self.count, self.entries
            )));
        }
        let map = projector.gguf().mapping();
        let mut row = vec![0.0f32; self.hidden];
        let mut entry = vec![0.0f32; self.hidden];
        for (book, &code) in codes.iter().enumerate() {
            let index = book * self.entries + code as usize;
            super::super::vision::read_row(map, &self.feedback.matrix, index, &mut entry);
            vit::add(&mut row, &entry);
        }
        Ok(row)
    }

    /// A state of nothing said.
    pub fn start(&self) -> MoshiState {
        MoshiState {
            decoder: self.decoder.start(),
        }
    }

    /// The sound of `codes`, a frame's after another's, each code of the
    /// codebooks (the initial code is not one), after what `state` has said.
    pub fn wave(
        &self,
        projector: &Projector,
        state: &mut MoshiState,
        codes: &[u32],
    ) -> Result<Vec<f32>> {
        if codes.is_empty() || codes.len() % self.count != 0 {
            return Err(Error::invalid(format!(
                "the decoder reads whole frames of {} codes",
                self.count
            )));
        }
        let rows = self.quantizer.decode(projector, codes)?;
        Ok(self.decoder.decode(projector, &mut state.decoder, &rows))
    }
}

/// The shape `[width, entries, count]` of a stack of tables (or of maps).
fn table_shape(projector: &Projector, name: &str) -> Result<(usize, usize, usize)> {
    let tensor = projector
        .gguf()
        .tensor(name)
        .ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
    match tensor.dims[..] {
        [width, entries, count] if width > 0 && entries > 0 && count > 0 => {
            Ok((width, entries, count))
        }
        _ => Err(Error::format(format!("{name} is not a stack of tables"))),
    }
}

/// The most likely code: the first of the highest logits.
fn most_likely(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (code, &logit) in logits.iter().enumerate() {
        if logit > logits[best] {
            best = code;
        }
    }
    best as u32
}

/// A code drawn from `logits` at `temperature`, among the `top_k` most
/// likely (all for zero), with `random`, a number in 0 to 1, as llama.cpp's
/// graph draws it: the candidates from the most likely down, the first two
/// swapped as ggml's `top_k` leaves them, their probabilities summed in that
/// order, and the first candidate whose sum passes the number.
fn draw(logits: &mut [f32], temperature: f32, top_k: usize, random: f32) -> u32 {
    let inverse = 1.0 / temperature;
    logits.iter_mut().for_each(|logit| *logit *= inverse);
    let mut candidates: Vec<usize> = (0..logits.len()).collect();
    if top_k > 0 && top_k < logits.len() {
        candidates.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        candidates.truncate(top_k);
        if top_k > 1 {
            candidates.swap(0, 1);
        }
    }
    let max = candidates
        .iter()
        .fold(f32::NEG_INFINITY, |max, &c| max.max(logits[c]));
    let weights: Vec<f32> = candidates
        .iter()
        .map(|&c| (logits[c] - max).exp())
        .collect();
    let total: f64 = weights.iter().map(|&w| f64::from(w)).sum();
    let scale = (1.0 / total) as f32;
    let mut sum = 0.0f32;
    for (&candidate, &weight) in candidates.iter().zip(&weights) {
        sum += weight * scale;
        if sum > random {
            return candidate as u32;
        }
    }
    // Rounding left the last sum short of the number.
    candidates.last().map_or(0, |&c| c as u32)
}

#[cfg(test)]
mod tests {
    use super::super::mimi::tests::{
        Rows, Tensors, Values, WIDTH, apply, codec, decode_plain, encode_plain, error, quantizer,
        tensor,
    };
    use super::*;
    use crate::testing::Rng;

    /// The widths of the tiny Moshi: the language model's rows, the
    /// depformer's and its network's; the sets of weights, the text tokens.
    const HIDDEN: usize = 6;
    const DEP: usize = 8;
    const DEP_FF: usize = 12;
    const SETS: usize = 2;
    const TOKENS: usize = 7;

    /// The tiny quantizer's codebooks, their entries, and the rows of a
    /// table: the entries and the initial code.
    const BOOKS: usize = 3;
    const BINS: usize = 5;
    const ENTRIES: usize = 6;

    /// A tiny Moshi: the tiny Mimi and quantizer of `mimi.rs`, the tables of
    /// the codes, and a depformer of two blocks with two sets of weights
    /// for three codebooks, so that the last step reuses the last set.
    fn tiny(seed: u64) -> Tensors {
        let mut tensors = Tensors::new(seed);
        tensors
            .builder
            .u32("clip.gen.audio.attention.head_count", 2);
        tensors
            .builder
            .f32("clip.gen.audio.attention.layer_norm_epsilon", 1e-8);
        codec(&mut tensors, WIDTH);
        quantizer(&mut tensors);
        let w = (-0.6, 0.6);
        tensors.add(
            "mm.a.code_embd.weight",
            &[HIDDEN, ENTRIES, BOOKS],
            (-1.0, 1.0),
            true,
        );
        tensors.add(
            "a.gen.code.out_embd.weight",
            &[HIDDEN, ENTRIES, BOOKS],
            (-1.0, 1.0),
            true,
        );
        tensors.add("a.gen.code.proj_in.weight", &[HIDDEN, DEP, SETS], w, true);
        tensors.add(
            "a.gen.code.tok_embd.weight",
            &[DEP, TOKENS],
            (-1.0, 1.0),
            false,
        );
        tensors.add(
            "a.gen.code.embd.weight",
            &[DEP, ENTRIES, BOOKS - 1],
            (-1.0, 1.0),
            true,
        );
        // Heads that score the codes far apart, so the most likely one is
        // clear.
        tensors.add(
            "a.gen.code.head.weight",
            &[DEP, BINS, BOOKS],
            (-2.0, 2.0),
            false,
        );
        for block in 0..2 {
            let name = |part: &str| format!("a.gen.code.blk.{block}.{part}");
            tensors.add(&name("ln1.weight"), &[DEP], (0.5, 1.5), false);
            tensors.add(&name("ln2.weight"), &[DEP], (0.5, 1.5), false);
            for map in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                tensors.add(&name(&format!("{map}.weight")), &[DEP, DEP, SETS], w, true);
            }
            tensors.add(&name("ffn_gate.weight"), &[DEP, DEP_FF, SETS], w, true);
            tensors.add(&name("ffn_up.weight"), &[DEP, DEP_FF, SETS], w, true);
            tensors.add(&name("ffn_down.weight"), &[DEP_FF, DEP, SETS], w, true);
        }
        tensors
    }

    /// Row `index` of the tables `name`, rows of `width`.
    fn row(values: &Values, name: &str, index: usize, width: usize) -> Vec<f64> {
        tensor(values, name)[index * width..][..width].to_vec()
    }

    /// The map `set` of the stack `name`, `rows` outputs of `cols` inputs,
    /// on `x`.
    fn stacked(
        values: &Values,
        name: &str,
        set: usize,
        (rows, cols): (usize, usize),
        x: &[f64],
    ) -> Vec<f64> {
        let w = &tensor(values, name)[set * rows * cols..][..rows * cols];
        (0..rows)
            .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
            .collect()
    }

    fn rms(x: &[f64], gain: &[f64]) -> Vec<f64> {
        let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        x.iter()
            .zip(gain)
            .map(|(v, g)| v / (mean + 1e-8).sqrt() * g)
            .collect()
    }

    /// The depformer's logits of each step, as Moshi's code computes them,
    /// with `pick` choosing each step's code from its logits.
    fn depformer_plain(
        values: &Values,
        hidden: &[f64],
        token: usize,
        mut pick: impl FnMut(usize, &[f64]) -> usize,
    ) -> Vec<u32> {
        let mut caches: Vec<(Rows, Rows)> = vec![(Vec::new(), Vec::new()); 2];
        let mut codes: Vec<usize> = Vec::new();
        for step in 0..BOOKS {
            let set = step.min(SETS - 1);
            let previous = match step {
                0 => row(values, "a.gen.code.tok_embd.weight", token, DEP),
                _ => row(
                    values,
                    "a.gen.code.embd.weight",
                    (step - 1) * ENTRIES + codes[step - 1],
                    DEP,
                ),
            };
            let mut x = stacked(
                values,
                "a.gen.code.proj_in.weight",
                set,
                (DEP, HIDDEN),
                hidden,
            );
            x.iter_mut().zip(&previous).for_each(|(x, p)| *x += p);
            for (block, (keys, vals)) in caches.iter_mut().enumerate() {
                let name = |part: &str| format!("a.gen.code.blk.{block}.{part}");
                let h = rms(&x, tensor(values, &name("ln1.weight")));
                let q = stacked(values, &name("attn_q.weight"), set, (DEP, DEP), &h);
                keys.push(stacked(values, &name("attn_k.weight"), set, (DEP, DEP), &h));
                vals.push(stacked(values, &name("attn_v.weight"), set, (DEP, DEP), &h));
                let mut mixed = vec![0.0; DEP];
                for head in 0..2 {
                    let dims = head * 4..head * 4 + 4;
                    let scores: Vec<f64> = keys
                        .iter()
                        .map(|k| dims.clone().map(|d| q[d] * k[d]).sum::<f64>() / 2.0)
                        .collect();
                    let max = scores.iter().cloned().fold(f64::MIN, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                    let total: f64 = weights.iter().sum();
                    for (weight, v) in weights.iter().zip(vals.iter()) {
                        for d in dims.clone() {
                            mixed[d] += weight / total * v[d];
                        }
                    }
                }
                let out = stacked(values, &name("attn_out.weight"), set, (DEP, DEP), &mixed);
                x.iter_mut().zip(&out).for_each(|(x, o)| *x += o);
                let h = rms(&x, tensor(values, &name("ln2.weight")));
                let gate = stacked(values, &name("ffn_gate.weight"), set, (DEP_FF, DEP), &h);
                let up = stacked(values, &name("ffn_up.weight"), set, (DEP_FF, DEP), &h);
                let inner: Vec<f64> = gate
                    .iter()
                    .zip(&up)
                    .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                let down = stacked(values, &name("ffn_down.weight"), set, (DEP, DEP_FF), &inner);
                x.iter_mut().zip(&down).for_each(|(x, d)| *x += d);
            }
            let logits = stacked(values, "a.gen.code.head.weight", step, (BINS, DEP), &x);
            codes.push(pick(step, &logits));
        }
        codes.into_iter().map(|code| code as u32).collect()
    }

    #[test]
    fn the_depformer_makes_the_codes_of_a_frame() {
        let tensors = tiny(31);
        let projector = tensors.open();
        let values = &tensors.values;
        let voice = Moshi::bind(&projector).unwrap();
        assert_eq!(
            (
                voice.codebooks(),
                voice.hidden_width(),
                voice.initial_code()
            ),
            (BOOKS, HIDDEN, 5)
        );
        let mut rng = Rng(32);
        for case in 0..8 {
            let hidden = rng.floats(HIDDEN, -2.0, 2.0);
            let h: Vec<f64> = hidden.iter().map(|&v| f64::from(v)).collect();
            let token = case % TOKENS;
            // The most likely codes.
            let frame = voice
                .frame(&projector, &hidden, token as u32, (0.0, 0), &[])
                .unwrap();
            let greedy = depformer_plain(values, &h, token, |_, logits| {
                (0..BINS)
                    .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                    .unwrap()
            });
            assert_eq!(frame.codes, greedy, "{case}");
            // Codes drawn with the same numbers, by the same rule.
            let random = rng.floats(BOOKS, 0.0, 1.0);
            let top_k = case % 4;
            let drawn = voice
                .frame(&projector, &hidden, token as u32, (0.7, top_k), &random)
                .unwrap();
            let plain = depformer_plain(values, &h, token, |step, logits| {
                let mut logits: Vec<f32> = logits.iter().map(|&l| l as f32).collect();
                draw(&mut logits, 0.7, top_k, random[step]) as usize
            });
            assert_eq!(drawn.codes, plain, "{case} drawn");
            // The row the language model reads of them.
            let mut expected = vec![0.0f64; HIDDEN];
            for (book, &code) in drawn.codes.iter().enumerate() {
                let entry = row(
                    values,
                    "a.gen.code.out_embd.weight",
                    book * ENTRIES + code as usize,
                    HIDDEN,
                );
                expected.iter_mut().zip(entry).for_each(|(e, v)| *e += v);
            }
            assert!(error(&drawn.row, &expected) < 1e-6);
        }
        // The initial codes have rows too, and nothing past them.
        assert!(voice.row_of(&projector, &[5, 5, 5]).is_ok());
        assert!(voice.row_of(&projector, &[6, 0, 0]).is_err());
        assert!(voice.row_of(&projector, &[0, 0]).is_err());
        let hidden = [0.0; HIDDEN];
        assert!(
            voice
                .frame(&projector, &hidden, TOKENS as u32, (0.0, 0), &[])
                .is_err()
        );
        assert!(
            voice
                .frame(&projector, &hidden[1..], 0, (0.0, 0), &[])
                .is_err()
        );
        assert!(
            voice
                .frame(&projector, &hidden, 0, (0.7, 0), &[0.5])
                .is_err(),
            "too few numbers"
        );
    }

    #[test]
    fn a_draw_follows_llama_cpps_order() {
        // Of the three most likely, the order is 3, 4, 2: the first two
        // swapped. Their probabilities are 0.245, 0.665 and 0.090.
        let draw_of =
            |random: f32, top_k: usize| draw(&mut [0.0, 1.0, 2.0, 3.0, 4.0], 1.0, top_k, random);
        assert_eq!(
            [draw_of(0.1, 3), draw_of(0.5, 3), draw_of(0.95, 3)],
            [3, 4, 2]
        );
        // Without a cut, in the order of the codes: 0.012, 0.032, 0.086,
        // 0.234 and 0.636, summed.
        assert_eq!(
            [draw_of(0.01, 0), draw_of(0.2, 0), draw_of(0.5, 0)],
            [0, 3, 4]
        );
        // A temperature sharpens the draw, and a number the sums fall
        // short of by rounding takes the last candidate.
        assert_eq!(draw(&mut [0.0, 1.0], 0.01, 0, 0.5), 1);
        assert_eq!(draw(&mut [0.0, 1.0], 1.0, 0, 1.0), 1);
        assert_eq!(most_likely(&[0.5, 2.0, 2.0, -1.0]), 1);
    }

    #[test]
    fn codes_become_sound() {
        let tensors = tiny(33);
        let projector = tensors.open();
        let values = &tensors.values;
        let voice = Moshi::bind(&projector).unwrap();
        let mut rng = Rng(34);
        let frames = 6;
        let codes: Vec<u32> = (0..frames * BOOKS)
            .map(|_| (rng.next() % BINS as u64) as u32)
            .collect();
        let rows: Rows = codes
            .chunks(BOOKS)
            .map(|frame| {
                let first = row(
                    values,
                    "a.gen.wav.quant.first.codebook.weight",
                    frame[0] as usize,
                    4,
                );
                let rest: Vec<f64> = (0..4)
                    .map(|d| {
                        (1..BOOKS)
                            .map(|b| {
                                row(
                                    values,
                                    "a.gen.wav.quant.rest.codebook.weight",
                                    (b - 1) * BINS + frame[b] as usize,
                                    4,
                                )[d]
                            })
                            .sum()
                    })
                    .collect();
                let a = &apply(values, "a.gen.wav.quant.first.out_proj", &[first])[0];
                let b = &apply(values, "a.gen.wav.quant.rest.out_proj", &[rest])[0];
                a.iter().zip(b).map(|(a, b)| a + b).collect()
            })
            .collect();
        let expected = decode_plain(values, &rows, 250, Gelu::Erf);
        for per_call in [frames, 1] {
            let mut state = voice.start();
            let mut got = Vec::new();
            for call in codes.chunks(per_call * BOOKS) {
                got.extend(voice.wave(&projector, &mut state, call).unwrap());
            }
            assert!(error(&got, &expected) < 1e-4, "{per_call} a call");
        }
        assert!(voice.wave(&projector, &mut voice.start(), &[0, 0]).is_err());
        assert!(
            voice
                .wave(&projector, &mut voice.start(), &[0, 5, 0])
                .is_err(),
            "the initial code"
        );
    }

    #[test]
    fn the_ear_hears_codes_and_reads_their_rows() {
        let tensors = tiny(35);
        let projector = tensors.open();
        let values = &tensors.values;
        let ear = MoshiEar::bind(&projector).unwrap();
        assert_eq!(
            (ear.codebooks(), ear.width(), ear.frame_samples()),
            (BOOKS, HIDDEN, 12)
        );
        let mut rng = Rng(36);
        let frames = 5;
        let samples = rng.floats(frames * 12, -0.8, 0.8);
        // The codes of Mimi's rows, nearest entry by nearest entry.
        let latents = encode_plain(values, &samples, 250, Gelu::Erf);
        let nearest = |name: &str, base: usize, x: &[f64]| -> usize {
            let distance = |bin: usize| -> f64 {
                row(values, name, base + bin, 4)
                    .iter()
                    .zip(x)
                    .map(|(e, x)| (e - x).powi(2))
                    .sum()
            };
            (0..BINS)
                .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
                .unwrap()
        };
        let mut expected = Vec::new();
        for latent in &latents {
            let first = &apply(
                values,
                "a.codec.vq.first.in_proj",
                std::slice::from_ref(latent),
            )[0];
            expected.push(nearest("a.codec.vq.first.codebook.weight", 0, first) as u32);
            let mut residual = apply(
                values,
                "a.codec.vq.rest.in_proj",
                std::slice::from_ref(latent),
            )[0]
            .clone();
            for book in 0..BOOKS - 1 {
                let name = "a.codec.vq.rest.codebook.weight";
                let code = nearest(name, book * BINS, &residual);
                expected.push(code as u32);
                residual
                    .iter_mut()
                    .zip(row(values, name, book * BINS + code, 4))
                    .for_each(|(r, e)| *r -= e);
            }
        }
        for per_call in [frames, 2] {
            let mut state = ear.start();
            let mut got = Vec::new();
            for call in samples.chunks(per_call * 12) {
                match call.len() % 12 {
                    0 => got.extend(ear.codes(&projector, &mut state, call).unwrap()),
                    _ => assert!(ear.codes(&projector, &mut state, call).is_err()),
                }
            }
            assert_eq!(got, expected, "{per_call} a call");
        }
        // Each code's row of its codebook's table, and the initial rows.
        let rows = ear.rows(&projector, &expected[..BOOKS]).unwrap();
        assert!(
            ear.rows(&projector, &[ENTRIES as u32]).is_err(),
            "a code past the tables"
        );
        let initial = ear.initial_rows(&projector);
        for book in 0..BOOKS {
            let name = "mm.a.code_embd.weight";
            let row_of = row(
                values,
                name,
                book * ENTRIES + expected[book] as usize,
                HIDDEN,
            );
            assert!(error(&rows[book * HIDDEN..][..HIDDEN], &row_of) < 1e-6);
            let first = row(values, name, book * ENTRIES + ENTRIES - 1, HIDDEN);
            assert!(error(&initial[book * HIDDEN..][..HIDDEN], &first) < 1e-6);
        }
    }

    /// Reads a file of raw little-endian words.
    fn words(path: &str) -> Vec<[u8; 4]> {
        let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("{path}: {error}"));
        bytes
            .chunks_exact(4)
            .map(|w| [w[0], w[1], w[2], w[3]])
            .collect()
    }

    /// Writes raw little-endian floats.
    fn write(path: &str, values: &[f32]) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes).unwrap_or_else(|error| panic!("{path}: {error}"));
    }

    /// Runs the voice or the ear of a real file on what the reference
    /// harness was given, and writes what they make in its layout, to
    /// compare by hand:
    ///
    /// ```sh
    /// gen codes MODEL MMPROJ codes.i32 reference.f32 1 8
    /// SMALLM_MOSHI="codes MMPROJ codes.i32 ours.f32 1" \
    ///     cargo test --release --lib moshi::tests::by_hand -- --ignored
    /// ```
    ///
    /// `codes` turns codes into sound, that many frames a call; `depth`
    /// turns hidden states, each followed by a text token, into codes and
    /// the next row, at the temperature given, with the random numbers of a
    /// file; `ear` turns samples at 24 kHz into the rows of the codes heard,
    /// summed as llama.cpp's stream sums them, the text token's row left
    /// out.
    #[test]
    #[ignore = "compares with llama.cpp by hand"]
    fn by_hand() {
        let Ok(spec) = std::env::var("SMALLM_MOSHI") else {
            return;
        };
        let words_of: Vec<&str> = spec.split_whitespace().collect();
        let [mode, mmproj, input, output, rest @ ..] = &words_of[..] else {
            panic!("SMALLM_MOSHI is: mode mmproj input output [arguments]");
        };
        let projector = Projector::open(mmproj).unwrap();
        let start = std::time::Instant::now();
        let made = match *mode {
            "codes" => {
                let voice = Moshi::bind(&projector).unwrap();
                let codes: Vec<u32> = words(input)
                    .iter()
                    .map(|w| u32::from_le_bytes(*w))
                    .collect();
                let per_call: usize = rest.first().map_or(codes.len(), |n| n.parse().unwrap());
                let mut state = voice.start();
                let mut samples = Vec::new();
                for call in codes.chunks(per_call * voice.codebooks()) {
                    samples.extend(voice.wave(&projector, &mut state, call).unwrap());
                }
                samples
            }
            "depth" => {
                let voice = Moshi::bind(&projector).unwrap();
                let temperature: f32 = rest.first().map_or(0.0, |t| t.parse().unwrap());
                let random: Vec<f32> = match rest.get(1) {
                    Some(path) => words(path).iter().map(|w| f32::from_le_bytes(*w)).collect(),
                    None => Vec::new(),
                };
                let values: Vec<f32> = words(input)
                    .iter()
                    .map(|w| f32::from_le_bytes(*w))
                    .collect();
                let (width, count) = (voice.hidden_width(), voice.codebooks());
                let mut made = Vec::new();
                for (step, row) in values.chunks_exact(width + 1).enumerate() {
                    let numbers = random.get(step * count..(step + 1) * count).unwrap_or(&[]);
                    let frame = voice
                        .frame(
                            &projector,
                            &row[..width],
                            row[width] as u32,
                            (temperature, Moshi::TOP_K),
                            numbers,
                        )
                        .unwrap();
                    made.extend(frame.codes.iter().map(|&code| code as f32));
                    made.extend(frame.row);
                    made.push(0.0);
                }
                made
            }
            "ear" => {
                let ear = MoshiEar::bind(&projector).unwrap();
                let mut samples: Vec<f32> = words(input)
                    .iter()
                    .map(|w| f32::from_le_bytes(*w))
                    .collect();
                let frame = ear.frame_samples();
                samples.resize(samples.len().div_ceil(frame) * frame, 0.0);
                let codes = ear.codes(&projector, &mut ear.start(), &samples).unwrap();
                let (count, width) = (ear.codebooks(), ear.width());
                let rows = ear.rows(&projector, &codes).unwrap();
                let initial = ear.initial_rows(&projector);
                // Row p reads the code of meaning of frame p and those of
                // sound of frame p - 2, the initial codes before them, and
                // never frame 0's, as llama.cpp's stream and Moshi's code do.
                let frames = codes.len() / count;
                let mut made = vec![0.0f32; frames * width];
                for (p, out) in made.chunks_exact_mut(width).enumerate() {
                    for book in 0..count {
                        let delay = if book == 0 { 0 } else { 2 };
                        let row = match p <= delay {
                            true => &initial[book * width..][..width],
                            false => &rows[((p - delay) * count + book) * width..][..width],
                        };
                        vit::add(out, row);
                    }
                }
                made
            }
            other => panic!("no mode {other}"),
        };
        eprintln!(
            "{mode}: {} floats in {:.3} s",
            made.len(),
            start.elapsed().as_secs_f64()
        );
        write(output, &made);
    }
}
