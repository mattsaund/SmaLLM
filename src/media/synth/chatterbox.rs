//! Chatterbox's synthesizer, S3Gen: the speech tokens of its talker to a
//! wave at 24 kHz, in the voice of a reference. Resemble AI's
//! `s3gen/s3gen.py`, as llama.cpp's `chatterbox` graph runs it.
//!
//! ```text
//! tokens = reference tokens, then the talker's          25 a second
//! x      = layer_norm(linear(embedding(tokens))) * sqrt(512)
//! x      = x + conv(lrelu(conv(x)))                     looks 3 tokens ahead
//! x      = 6 conformer blocks                           relative positions
//! x      = conv(repeat each row twice)                  50 a second
//! x      = 4 conformer blocks of layer_norm(linear(x)) * sqrt(512)
//! mu     = linear(layer_norm(x))                        80 mel bands
//! mel    = flow(noise, mu, speaker, reference mels)     cfm.rs
//! wave   = hift(mel after the reference's frames)       hift.rs
//! ```
//!
//! The conformer blocks are ESPnet's, without convolutions: attention with
//! positions relative to each other (Transformer-XL's), then a network of
//! SiLU, each after a layer norm. The reference is what a speaker clip
//! gives (`chattervoice.rs`), or a voice the file keeps, such as the `default` of
//! Resemble AI's `conds.pt`: tokens of what the speaker said, their mel
//! frames, and an x-vector of the speaker's voice.
//!
//! The noise of the flow and of the vocoder's source comes from llama.cpp's
//! generator (`random.rs`), drawn in llama.cpp's order, so that a seed makes
//! llama.cpp's sound. The end is faded in as Resemble AI's code does, over
//! 20 ms after 20 ms of silence, to hide what is left of the reference.

use super::super::{Projector, vit};
use super::cfm::{Cfm, silu};
use super::conv::{Conv, Walk};
use super::hift::{self, Hift};
use super::random::{Mt19937, Normal};
use crate::error::{Error, Result};
use crate::gguf::TensorInfo;
use crate::model::{Linear, Matrix, Norm};
use crate::tensor::TensorType;

/// The tensors of the flow, under `a.gen.`.
const PREFIX: &str = "a.gen";

/// The channels of the mel frames.
const MELS: usize = 80;

/// The width of the conformer's rows, and its heads.
const WIDTH: usize = 512;
const HEADS: usize = 8;

/// The epsilon of every layer norm.
const EPS: f32 = 1e-5;

/// The tokens the flow's encoder looks ahead (`pre_lookahead_len`).
const LOOKAHEAD: usize = 3;

/// The mel frames of each token.
const FRAMES_PER_TOKEN: usize = 2;

/// The width of a speaker's x-vector.
pub const XVECTOR: usize = 192;

/// The token of silence that Chatterbox Turbo puts after what its talker
/// says, three times (`S3GEN_SIL`).
pub const SILENCE: u32 = 4299;

/// What the flow continues from, which gives the speech its voice.
#[derive(Clone, Debug)]
pub struct Reference {
    /// The speech tokens of what the speaker said, 25 a second.
    pub tokens: Vec<u32>,
    /// Its mel frames, two for each token, 80 bands each. A recording that
    /// ends inside of a token may have one more, as in Resemble AI's code.
    pub mels: Vec<f32>,
    /// The speaker's x-vector, from CAM++.
    pub xvector: Vec<f32>,
}

impl Reference {
    /// Whether it has the frames its tokens need, and an x-vector.
    fn is_whole(&self) -> bool {
        self.mels.len() % MELS == 0
            && self.mels.len() / MELS / FRAMES_PER_TOKEN == self.tokens.len()
            && self.xvector.len() == XVECTOR
    }
}

/// A voice that the file keeps: the rows of the talker's conditioning, and
/// the reference of the flow.
#[derive(Clone, Debug)]
pub struct StoredVoice {
    pub name: String,
    pub rows: Vec<f32>,
    pub reference: Reference,
}

/// A conformer block of the flow's encoder.
struct Conformer {
    norm_mha: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    /// The map of the relative positions, without a bias.
    pos: Linear,
    out: Linear,
    /// The biases added to the queries before they meet the keys, and the
    /// positions (`pos_bias_u` and `pos_bias_v`).
    bias_u: Vec<f32>,
    bias_v: Vec<f32>,
    norm_ff: Norm,
    up: Linear,
    down: Linear,
}

/// Chatterbox's synthesizer, bound to the weights of its file.
pub struct Chatterbox {
    /// The table of the tokens' embeddings.
    embedding: Matrix,
    codes: usize,
    embed: Linear,
    embed_norm: Norm,
    lookahead1: Conv,
    lookahead2: Conv,
    encoders: Vec<Conformer>,
    up: Conv,
    up_embed: Linear,
    up_embed_norm: Norm,
    up_encoders: Vec<Conformer>,
    after_norm: Norm,
    projection: Linear,
    /// The x-vector, made a unit, to a row of 80.
    speaker: Linear,
    cfm: Cfm,
    hift: Hift,
    voices: Vec<StoredVoice>,
    /// The width of the talker's rows.
    talker_width: usize,
}

impl Chatterbox {
    /// Binds the synthesizer of `projector`, a file whose synthesizer is
    /// `chatterbox`, and reads the voices it keeps.
    pub fn bind(projector: &Projector) -> Result<Chatterbox> {
        let file = projector.gguf();
        let name = |part: &str| format!("{PREFIX}.{part}");
        let tensor = |full: &str| {
            file.tensor(full)
                .ok_or_else(|| Error::format(format!("missing tensor: {full}")))
        };
        let table = tensor(&name("flow.input_embedding.weight"))?;
        let codes = match table.dims[..] {
            [WIDTH, codes] if codes > 0 => codes,
            _ => {
                return Err(Error::format(format!(
                    "Chatterbox's table of tokens has shape {:?}, not rows of {WIDTH}",
                    table.dims
                )));
            }
        };
        let embedding = vit::matrix_of(projector, &table.name, codes)?.matrix;
        let conformer = |prefix: &str| -> Result<Conformer> {
            let part = |what: &str| name(&format!("{prefix}.{what}"));
            let up = file
                .tensor(&part("feed_forward.w_1.weight"))
                .and_then(|t| t.dims.get(1).copied())
                .unwrap_or(0);
            Ok(Conformer {
                norm_mha: projector.norm(&part("norm_mha"), WIDTH)?,
                q: projector.linear(&part("self_attn.linear_q"), WIDTH, WIDTH)?,
                k: projector.linear(&part("self_attn.linear_k"), WIDTH, WIDTH)?,
                v: projector.linear(&part("self_attn.linear_v"), WIDTH, WIDTH)?,
                pos: projector.linear(&part("self_attn.linear_pos"), WIDTH, WIDTH)?,
                out: projector.linear(&part("self_attn.linear_out"), WIDTH, WIDTH)?,
                bias_u: projector.vector(&part("self_attn.pos_bias_u"), WIDTH)?,
                bias_v: projector.vector(&part("self_attn.pos_bias_v"), WIDTH)?,
                norm_ff: projector.norm(&part("norm_ff"), WIDTH)?,
                up: projector.linear(&part("feed_forward.w_1"), up, WIDTH)?,
                down: projector.linear(&part("feed_forward.w_2"), WIDTH, up)?,
            })
        };
        let stack = |prefix: &str| -> Result<Vec<Conformer>> {
            let count = (0..)
                .take_while(|i| {
                    file.tensor(&name(&format!("{prefix}.{i}.norm_mha.weight")))
                        .is_some()
                })
                .count();
            (0..count)
                .map(|i| conformer(&format!("{prefix}.{i}")))
                .collect()
        };
        let talker = tensor(&name("code.out_embd.weight"))?;
        let talker_width = talker.dims.first().copied().unwrap_or(0);
        let synth = Chatterbox {
            embedding,
            codes,
            embed: projector.linear(&name("fenc.embed.out.0"), WIDTH, WIDTH)?,
            embed_norm: projector.norm(&name("fenc.embed.out.1"), WIDTH)?,
            lookahead1: Conv::bind(
                projector,
                &name("fenc.pre_lookahead_layer.conv1"),
                WIDTH,
                WIDTH,
            )?,
            lookahead2: Conv::bind(
                projector,
                &name("fenc.pre_lookahead_layer.conv2"),
                WIDTH,
                WIDTH,
            )?,
            encoders: stack("fenc.encoders")?,
            up: Conv::bind(projector, &name("fenc.up_layer.conv"), WIDTH, WIDTH)?,
            up_embed: projector.linear(&name("fenc.up_embed.out.0"), WIDTH, WIDTH)?,
            up_embed_norm: projector.norm(&name("fenc.up_embed.out.1"), WIDTH)?,
            up_encoders: stack("fenc.up_encoders")?,
            after_norm: projector.norm(&name("fenc.after_norm"), WIDTH)?,
            projection: projector.linear(&name("flow.encoder_proj"), MELS, WIDTH)?,
            speaker: projector.linear(&name("flow.spk_embed_affine_layer"), MELS, XVECTOR)?,
            cfm: Cfm::bind(projector)?,
            hift: Hift::bind(projector, MELS)?,
            voices: voices(projector, talker_width)?,
            talker_width,
        };
        if synth.encoders.is_empty() || synth.up_encoders.is_empty() {
            return Err(Error::format("Chatterbox's flow has no conformer blocks"));
        }
        Ok(synth)
    }

    /// The samples a second of the wave.
    pub fn rate(&self) -> u32 {
        hift::RATE
    }

    /// The samples of the wave for each token: two mel frames of 480.
    pub fn samples_per_token(&self) -> usize {
        FRAMES_PER_TOKEN * self.hift.samples_per_frame()
    }

    /// The speech tokens it reads, from zero.
    pub fn codes(&self) -> usize {
        self.codes
    }

    /// The width of the rows of the talker it was made for.
    pub fn talker_width(&self) -> usize {
        self.talker_width
    }

    /// The voices the file keeps, the first its default.
    pub fn voices(&self) -> &[StoredVoice] {
        &self.voices
    }

    /// The wave of `codes`, speech tokens, in the voice of `reference`, with
    /// noise from `rng`: 960 samples a token at 24 kHz.
    pub fn wave(
        &self,
        projector: &Projector,
        codes: &[u32],
        reference: &Reference,
        rng: &mut Mt19937,
    ) -> Result<Vec<f32>> {
        let mel = self.mel(projector, codes, reference, rng)?;
        Ok(self.vocode(projector, &mel, rng))
    }

    /// The wave of `mel`, frames of 80 bands, with the noise of the
    /// vocoder's source from `rng`, its start faded in: HiFT alone.
    pub fn vocode(&self, projector: &Projector, mel: &[f32], rng: &mut Mt19937) -> Vec<f32> {
        let mut wave = self.hift.wave(projector, mel, rng);
        fade_in(&mut wave, self.rate());
        wave
    }

    /// The mel frames of `codes` after those of the reference: the encoder
    /// and the flow, whose noise comes from `rng`.
    pub fn mel(
        &self,
        projector: &Projector,
        codes: &[u32],
        reference: &Reference,
        rng: &mut Mt19937,
    ) -> Result<Vec<f32>> {
        if codes.is_empty() {
            return Err(Error::invalid(
                "there are no speech tokens to make a wave of",
            ));
        }
        if !reference.is_whole() {
            return Err(Error::invalid(
                "the reference has no mel frames for each of its tokens, or no x-vector",
            ));
        }
        let tokens: Vec<u32> = reference.tokens.iter().chain(codes).copied().collect();
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.codes) {
            return Err(Error::invalid(format!(
                "speech token {bad} is not one of the {} the synthesizer reads",
                self.codes
            )));
        }
        let mu = self.encode(projector, &tokens);
        let frames = mu.len() / MELS;
        let speaker = self.speaker_row(projector, &reference.xvector);
        let mut cond = reference.mels.clone();
        cond.resize(frames * MELS, 0.0);
        // llama.cpp draws the noise of all the frames, those of the
        // reference first, from a distribution of its own.
        let mut normal = Normal::new(0.0, 1.0);
        let noise: Vec<f32> = (0..frames * MELS).map(|_| normal.sample(rng)).collect();
        let mel = self.cfm.solve(projector, &noise, &mu, &speaker, &cond);
        Ok(mel[reference.mels.len()..].to_vec())
    }

    /// The speaker's row: the x-vector made a unit, and mapped to 80
    /// (`F.normalize` and `spk_embed_affine_layer`).
    fn speaker_row(&self, projector: &Projector, xvector: &[f32]) -> Vec<f32> {
        let norm = xvector
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        let unit: Vec<f32> = xvector
            .iter()
            .map(|&v| (f64::from(v) / norm.max(1e-12)) as f32)
            .collect();
        let mut row = vec![0.0; MELS];
        projector.multiply(&unit, XVECTOR, &mut [(&self.speaker, &mut row)]);
        row
    }

    /// The encoder of the flow: the tokens to `mu`, rows of 80 bands, two
    /// for each token.
    pub fn encode(&self, projector: &Projector, tokens: &[u32]) -> Vec<f32> {
        let map = projector.gguf().mapping();
        let rows = tokens.len();
        let mut x = vec![0.0f32; rows * WIDTH];
        for (row, &token) in x.chunks_exact_mut(WIDTH).zip(tokens) {
            super::super::vision::read_row(map, &self.embedding, token as usize, row);
        }
        let mut x = self.embed(projector, &x, &self.embed, &self.embed_norm);
        let mut ahead = self
            .lookahead1
            .apply(projector, &x, Walk::padded(0, LOOKAHEAD));
        ahead
            .iter_mut()
            .for_each(|v| *v = if *v > 0.0 { *v } else { 0.01 * *v });
        let ahead = self
            .lookahead2
            .apply(projector, &ahead, Walk::causal(self.lookahead2.taps()));
        vit::add(&mut x, &ahead);
        let positions = relative_positions(rows);
        for block in &self.encoders {
            conformer(projector, block, &mut x, &positions);
        }
        // Each row twice (nearest), then a convolution that reads the rows
        // before.
        let mut doubled = Vec::with_capacity(2 * x.len());
        for row in x.chunks_exact(WIDTH) {
            doubled.extend_from_slice(row);
            doubled.extend_from_slice(row);
        }
        let up = self
            .up
            .apply(projector, &doubled, Walk::causal(self.up.taps()));
        let mut x = self.embed(projector, &up, &self.up_embed, &self.up_embed_norm);
        let positions = relative_positions(2 * rows);
        for block in &self.up_encoders {
            conformer(projector, block, &mut x, &positions);
        }
        let mut normed = vec![0.0; x.len()];
        vit::layer_norm_rows(projector, &x, &self.after_norm, EPS, &mut normed);
        let mut mu = vec![0.0; 2 * rows * MELS];
        vit::multiply(
            projector,
            &normed,
            WIDTH,
            &mut [(&self.projection, &mut mu)],
        );
        mu
    }

    /// `LinearNoSubsampling` and the scale of ESPnet's positions: a linear
    /// map, a layer norm, and the rows times `sqrt(512)`.
    fn embed(&self, projector: &Projector, x: &[f32], linear: &Linear, norm: &Norm) -> Vec<f32> {
        let mut mapped = vec![0.0; x.len() / linear.matrix.cols * linear.rows];
        vit::multiply(
            projector,
            x,
            linear.matrix.cols,
            &mut [(linear, &mut mapped)],
        );
        let mut normed = vec![0.0; mapped.len()];
        vit::layer_norm_rows(projector, &mapped, norm, EPS, &mut normed);
        let scale = (WIDTH as f32).sqrt();
        normed.iter_mut().for_each(|v| *v *= scale);
        normed
    }
}

/// ESPnet's relative positions for `rows` rows: row `k` of `2 rows - 1` is
/// the sinusoid of the distance `rows - 1 - k`, sines and cosines taking
/// turns, as llama.cpp fills them in double precision.
fn relative_positions(rows: usize) -> Vec<f32> {
    let count = 2 * rows - 1;
    let mut out = vec![0.0f32; count * WIDTH];
    for (k, row) in out.chunks_exact_mut(WIDTH).enumerate() {
        let distance = rows as f64 - 1.0 - k as f64;
        for i in 0..WIDTH / 2 {
            let frequency = (-((2 * i) as f64) * 10_000f64.ln() / WIDTH as f64).exp();
            row[2 * i] = (distance * frequency).sin() as f32;
            row[2 * i + 1] = (distance * frequency).cos() as f32;
        }
    }
    out
}

/// A conformer block on the rows of `x`, in place: attention with relative
/// positions after a layer norm, then the SiLU network after another, each
/// added to the rows.
///
/// A query `i` scores key `j` as `(q_i + u) . k_j + (q_i + v) . p(i - j)`,
/// over the square root of a head's width, where `p(d)` is the map of the
/// sinusoid of the distance `d` (ESPnet's `rel_shift` picks those).
fn conformer(projector: &Projector, block: &Conformer, x: &mut [f32], positions: &[f32]) {
    let rows = x.len() / WIDTH;
    let head = WIDTH / HEADS;
    let mut normed = vec![0.0; x.len()];
    vit::layer_norm_rows(projector, x, &block.norm_mha, EPS, &mut normed);
    let (mut q, mut k, mut v) = (vec![0.0; x.len()], vec![0.0; x.len()], vec![0.0; x.len()]);
    vit::multiply(
        projector,
        &normed,
        WIDTH,
        &mut [(&block.q, &mut q), (&block.k, &mut k), (&block.v, &mut v)],
    );
    let mut p = vec![0.0; positions.len()];
    vit::multiply(projector, positions, WIDTH, &mut [(&block.pos, &mut p)]);
    let mut with_v = q.clone();
    for row in q.chunks_exact_mut(WIDTH) {
        row.iter_mut().zip(&block.bias_u).for_each(|(q, u)| *q += u);
    }
    for row in with_v.chunks_exact_mut(WIDTH) {
        row.iter_mut().zip(&block.bias_v).for_each(|(q, b)| *q += b);
    }
    let scale = 1.0 / (head as f32).sqrt();
    let positional = |h: usize, _window: usize, i: usize, scores: &mut [f32]| {
        let query = &with_v[i * WIDTH + h * head..i * WIDTH + (h + 1) * head];
        // Key `j` is `i - j` before the query: position row `rows - 1 - i + j`.
        let first = rows - 1 - i;
        for (j, score) in scores.iter_mut().enumerate() {
            let at = (first + j) * WIDTH + h * head;
            *score += scale * dot(query, &p[at..at + head]);
        }
    };
    let mut attended = vec![0.0; x.len()];
    vit::attend_biased(
        projector,
        &q,
        &k,
        &v,
        HEADS,
        std::slice::from_ref(&(0..rows)),
        scale,
        Some(&positional),
        &mut attended,
    );
    let mut out = vec![0.0; x.len()];
    vit::multiply(projector, &attended, WIDTH, &mut [(&block.out, &mut out)]);
    vit::add(x, &out);
    vit::layer_norm_rows(projector, x, &block.norm_ff, EPS, &mut normed);
    let mut up = vec![0.0; rows * block.up.rows];
    vit::multiply(projector, &normed, WIDTH, &mut [(&block.up, &mut up)]);
    up.iter_mut().for_each(|v| *v = silu(*v));
    vit::multiply(
        projector,
        &up,
        block.up.rows,
        &mut [(&block.down, &mut out)],
    );
    vit::add(x, &out);
}

/// The dot product of two rows of floats, in eight lanes.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let (chunks_a, chunks_b) = (a.chunks_exact(8), b.chunks_exact(8));
    let (rest_a, rest_b) = (chunks_a.remainder(), chunks_b.remainder());
    for (a, b) in chunks_a.zip(chunks_b) {
        for i in 0..8 {
            lanes[i] += a[i] * b[i];
        }
    }
    let mut sum: f32 = lanes.iter().sum();
    for (a, b) in rest_a.iter().zip(rest_b) {
        sum += a * b;
    }
    sum
}

/// Resemble AI's `trim_fade`: the first 20 ms silent, and the next 20 ms
/// faded in along half a cosine, from `linspace(pi, 0)` as PyTorch makes it.
/// llama.cpp's steps are a sample shorter, and never quite reach one.
fn fade_in(wave: &mut [f32], rate: u32) {
    let n = (rate / 50) as usize;
    for (i, sample) in wave.iter_mut().take(2 * n).enumerate() {
        let gain = match i.checked_sub(n) {
            None => 0.0,
            Some(k) => {
                let angle = std::f64::consts::PI * (1.0 - k as f64 / (n - 1) as f64);
                (angle.cos() + 1.0) / 2.0
            }
        };
        *sample = (f64::from(*sample) * gain) as f32;
    }
}

/// The voices the file keeps: `voice.<name>` holds the rows of the talker's
/// conditioning, and `voice.<name>.ref_tokens`, `.ref_feat` and `.ref_spk`
/// the reference of the flow, all in floats. The default comes first.
fn voices(projector: &Projector, talker_width: usize) -> Result<Vec<StoredVoice>> {
    let file = projector.gguf();
    let floats = |tensor: &TensorInfo| -> Result<Vec<f32>> {
        if tensor.ty != Some(TensorType::F32) {
            return Err(Error::format(format!(
                "voice tensor {} is not in floats",
                tensor.name
            )));
        }
        projector.vector(&tensor.name, tensor.n_elements())
    };
    let mut voices: Vec<StoredVoice> = Vec::new();
    for tensor in file.tensors() {
        let Some(name) = tensor.name.strip_prefix("voice.") else {
            continue;
        };
        if [".ref_tokens", ".ref_feat", ".ref_spk"]
            .iter()
            .any(|end| name.ends_with(end))
        {
            continue;
        }
        let rows = floats(tensor)?;
        if talker_width == 0 || tensor.dims.first() != Some(&talker_width) {
            return Err(Error::format(format!(
                "voice {name} is not rows of {talker_width}"
            )));
        }
        let part = |end: &str| {
            let full = format!("voice.{name}.{end}");
            file.tensor(&full)
                .ok_or_else(|| Error::format(format!("voice {name} has no {end}")))
                .and_then(floats)
        };
        let tokens: Vec<u32> = part("ref_tokens")?
            .into_iter()
            .map(|t| {
                if t >= 0.0 && t.fract() == 0.0 {
                    Ok(t as u32)
                } else {
                    Err(Error::format("a token of a voice is no whole number"))
                }
            })
            .collect::<Result<_>>()?;
        let reference = Reference {
            mels: part("ref_feat")?,
            xvector: part("ref_spk")?,
            tokens,
        };
        if !reference.is_whole() {
            return Err(Error::format(format!("voice {name} is incomplete")));
        }
        voices.push(StoredVoice {
            name: name.to_string(),
            rows,
            reference,
        });
    }
    // The default first, as llama.cpp names it.
    voices.sort_by_key(|voice| voice.name != "default");
    Ok(voices)
}
