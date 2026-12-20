//! VoxCPM2's synthesizer. Its language model, a MiniCPM4, writes no tokens of
//! sound: each of its hidden states becomes a patch of four latents of the
//! AudioVAE, 0.16 seconds of 48 kHz sound, and the patch becomes the next
//! row the language model reads.
//!
//! ```text
//! h      = fsq(hidden)                     but for the row of the text's end
//! r      = residual(fusion(h, row in))     a causal stack of 8 blocks
//! patch  = flow(lm_to_dit(h), res_to_dit(r), patch before)
//! row in = enc_to_lm(locenc(patch))        the language model's next row
//! stop   = stop_head(silu(stop_proj(h)))   stop or go on
//! ```
//!
//! `fsq` rounds a projection of the row to steps of 1/9 after a tanh and
//! projects it back. The residual LM reads every row of the prompt too.
//! `flow` solves an ODE from noise to the patch in ten Euler steps of a
//! local DiT, which reads the two rows, the time, the patch before and the
//! patch so far, with classifier-free guidance of 2 whose unconditional
//! branch has no rows (CFG-Zero*). The local encoder reads a learned row and
//! the four latents and gives back its first row. The AudioVAE makes the
//! sound of the latents (`audiovae.rs`), and its encoder makes latents of a
//! voice to clone.
//!
//! This follows VoxCPM2's own code (`voxcpm/model/voxcpm2.py` of the VoxCPM
//! package), as llama.cpp's graphs do (`voxcpm2-gen.cpp`). Where it departs
//! from llama.cpp, it says so.

use std::ops::Range;

use super::super::Projector;
use super::audiovae::{Decoder, Encoder};
use super::random::{Mt19937, Normal};
use super::stack::{Cache, Naming, Shape, Stack, rope_table};
use crate::error::{Error, Result};
use crate::model::Linear;

pub use super::audiovae::DecoderCarry;

/// The latents of a patch, which a row of the language model makes.
pub const PATCH: usize = 4;

/// The steps of 1/9 that FSQ rounds to.
const FSQ_SCALE: f32 = 9.0;

/// The width of a head in every stack, `kv_channels`, and the base of the
/// rotary positions of the local encoder and the local DiT.
const HEAD_DIM: usize = 128;
const ROPE_THETA: f32 = 10_000.0;

/// The Euler steps of the flow and the scale of its guidance, as VoxCPM2's
/// `generate` has them, and the most steps llama.cpp allows.
pub const STEPS: usize = 10;
pub const GUIDANCE: f32 = 2.0;
const MOST_STEPS: usize = 32;

/// The latents decoded at once: 16 patches, 2.56 seconds of sound.
const DECODED: usize = 16 * PATCH;

/// The longest voice to clone, in samples at 16 kHz: 30 seconds, as
/// llama.cpp's `voxcpm2_max_spk_seconds` cuts it.
const LONGEST_VOICE: usize = 30 * 16_000;

/// VoxCPM2's synthesizer, bound to the weights of its file.
pub struct VoxCpm2 {
    /// The width of the language model's rows, and of a latent.
    text: usize,
    latent: usize,
    fsq_in: Linear,
    fsq_out: Linear,
    fusion: Linear,
    stop_proj: Linear,
    stop_head: Linear,
    residual: Stack,
    lm_to_dit: Linear,
    res_to_dit: Linear,
    dit: Stack,
    dit_in: Linear,
    dit_cond: Linear,
    dit_out: Linear,
    time_in: Linear,
    time_out: Linear,
    locenc: Stack,
    enc_in: Linear,
    special: Vec<f32>,
    enc_to_lm: Linear,
    /// LongRoPE's factors of the local encoder's and DiT's rotary positions.
    rope_factors: Vec<f32>,
    decoder: Decoder,
    /// The AudioVAE's encoder, where the file has it, to clone a voice.
    encoder: Option<Encoder>,
}

/// Rows of the language model as the rest of the synthesizer reads them.
struct Rows {
    /// The hidden states, rounded by FSQ for the rows of sound.
    hidden: Vec<f32>,
    /// What the residual LM reads for them.
    residual_in: Vec<f32>,
}

/// How the flow makes a patch.
#[derive(Clone, Copy, Debug)]
pub struct Flow {
    /// The deviation of the noise it starts from: VoxCPM2's temperature, 1
    /// by default. Zero starts from zeros.
    pub temperature: f32,
    /// Its Euler steps, from 2 to 32.
    pub steps: usize,
    /// The scale of its classifier-free guidance.
    pub guidance: f32,
}

impl Default for Flow {
    fn default() -> Flow {
        Flow {
            temperature: 1.0,
            steps: STEPS,
            guidance: GUIDANCE,
        }
    }
}

/// What the synthesizer keeps while it makes one sound: the rows the
/// residual LM read, the patch it made last, and the generator of its noise.
pub struct Generation {
    residual: Cache,
    before: Vec<f32>,
    rng: Mt19937,
}

impl Generation {
    /// The rows the residual LM read.
    pub fn rows(&self) -> usize {
        self.residual.rows()
    }
}

/// What a row of the language model makes.
pub struct Frame {
    /// The patch of latents.
    pub patch: Vec<f32>,
    /// The row the language model reads next.
    pub next: Vec<f32>,
    /// Whether the stop head says to stop after this patch.
    pub stop: bool,
}

impl VoxCpm2 {
    /// Binds the synthesizer of `projector`, a file whose kind is
    /// `voxcpm2_gen`. The widths come from its settings and tensors.
    pub fn bind(projector: &Projector) -> Result<VoxCpm2> {
        let settings = projector
            .synth()
            .ok_or_else(|| Error::invalid("this file has no synthesizer"))?;
        let (text, width, eps) = (settings.output, settings.width, settings.eps);
        let file = projector.gguf();
        let kv_heads = file
            .get_usize("clip.gen.audio.attention.head_count_kv")
            .filter(|&heads| heads > 0)
            .unwrap_or(settings.heads);
        if text == 0 || width == 0 || settings.heads == 0 {
            return Err(Error::format(
                "VoxCPM2's synthesizer lacks the width of the language model or of its own rows",
            ));
        }
        let latent = file
            .tensor("a.gen.dit.in_proj.weight")
            .map_or(0, |tensor| tensor.cols());
        let local = Shape {
            width,
            heads: settings.heads,
            kv_heads,
            head_dim: HEAD_DIM,
            eps,
        };
        // The residual LM's heads come from its maps, as llama.cpp's
        // `mtmd_voxcpm2_res_load` takes them.
        let rows_of = |name: &str| file.tensor(name).map_or(0, |tensor| tensor.rows());
        let residual = Shape {
            width: text,
            heads: rows_of("a.gen.res.blk.0.attn_q.weight") / HEAD_DIM,
            kv_heads: rows_of("a.gen.res.blk.0.attn_k.weight") / HEAD_DIM,
            head_dim: HEAD_DIM,
            eps,
        };
        let fsq = file
            .tensor("a.gen.fsq.in.weight")
            .map_or(0, |tensor| tensor.rows());
        let linear = |name: &str, rows: usize, cols: usize| projector.linear(name, rows, cols);
        Ok(VoxCpm2 {
            text,
            latent,
            fsq_in: linear("a.gen.fsq.in", fsq, text)?,
            fsq_out: linear("a.gen.fsq.out", text, fsq)?,
            fusion: linear("a.gen.fusion", text, 2 * text)?,
            stop_proj: linear("a.gen.stop_proj", text, text)?,
            stop_head: linear("a.gen.stop_head", 2, text)?,
            residual: Stack::bind(
                projector,
                "a.gen.res",
                Naming::Llama,
                "a.gen.res.output_norm",
                residual,
            )?,
            lm_to_dit: linear("a.gen.lm_to_dit", width, text)?,
            res_to_dit: linear("a.gen.res_to_dit", width, text)?,
            dit: Stack::bind(
                projector,
                "a.gen.code",
                Naming::Mtmd,
                "a.gen.code.post_ln",
                local,
            )?,
            dit_in: linear("a.gen.dit.in_proj", width, latent)?,
            dit_cond: linear("a.gen.dit.cond_proj", width, latent)?,
            dit_out: linear("a.gen.dit.out_proj", latent, width)?,
            time_in: linear("a.gen.dit.time_mlp.0", width, width)?,
            time_out: linear("a.gen.dit.time_mlp.1", width, width)?,
            locenc: Stack::bind(
                projector,
                "a.gen.enc",
                Naming::Mtmd,
                "a.gen.enc.post_ln",
                local,
            )?,
            enc_in: linear("a.gen.enc.in_proj", width, latent)?,
            special: projector.vector("a.gen.enc.special_token", width)?,
            enc_to_lm: linear("a.gen.enc_to_lm", text, width)?,
            rope_factors: projector.vector("a.gen.rope_factors", HEAD_DIM / 2)?,
            decoder: Decoder::bind(projector)?,
            encoder: match file.tensor("a.vae.enc.conv_in.weight") {
                Some(_) => Some(Encoder::bind(projector)?),
                None => None,
            },
        })
    }

    /// The width of the language model's rows it reads and gives back.
    pub fn text_width(&self) -> usize {
        self.text
    }

    /// The floats of a patch: [`PATCH`] latents.
    pub fn patch_len(&self) -> usize {
        PATCH * self.latent
    }

    /// The samples a second of the sound it makes.
    pub fn rate(&self) -> u32 {
        48_000
    }

    /// The samples of sound of a patch.
    pub fn samples_per_patch(&self) -> usize {
        PATCH * self.decoder.samples_per_latent()
    }

    /// The state of a new sound, whose noise `seed` starts, as llama.cpp's
    /// generator of a state of generation is seeded.
    pub fn start(&self, seed: u32) -> Generation {
        Generation {
            residual: self.residual.cache(),
            before: vec![0.0; self.patch_len()],
            rng: Mt19937::new(seed),
        }
    }

    /// Reads rows of the prompt: `hidden`, the language model's states of
    /// them, and for rows of sound, such as those of a voice to clone,
    /// `inputs`, the rows it read. The residual LM reads them, as it reads
    /// every row but the prompt's last, which makes the first patch.
    pub fn read(
        &self,
        projector: &Projector,
        generation: &mut Generation,
        hidden: &[f32],
        inputs: Option<&[f32]>,
    ) -> Result<()> {
        self.check(hidden, inputs)?;
        let rows = self.rows(projector, hidden, inputs);
        self.residual(projector, &mut generation.residual, &rows.residual_in);
        Ok(())
    }

    /// Makes the patch of a row of the language model: `hidden`, its state,
    /// and `input`, the row it read, a patch's row, but for the first patch,
    /// which comes of the last row of the prompt. llama.cpp's `GEN_CODE`
    /// step. The noise is drawn from the generator of `generation`, a new
    /// `std::normal_distribution` for each patch, as llama.cpp draws it.
    pub fn frame(
        &self,
        projector: &Projector,
        generation: &mut Generation,
        hidden: &[f32],
        input: Option<&[f32]>,
        flow: &Flow,
    ) -> Result<Frame> {
        if hidden.len() != self.text {
            return Err(Error::invalid("VoxCPM2 makes a patch of one row at a time"));
        }
        self.check(hidden, input)?;
        let rows = self.rows(projector, hidden, input);
        let stop = self.stops(projector, &rows.hidden);
        let residual = self.residual(projector, &mut generation.residual, &rows.residual_in);
        let mut noise = vec![0.0f32; self.patch_len()];
        if flow.temperature > 0.0 {
            let mut normal = Normal::new(0.0, flow.temperature);
            noise
                .iter_mut()
                .for_each(|value| *value = normal.sample(&mut generation.rng));
        }
        let patch = self.flow(
            projector,
            (&rows.hidden, &residual),
            &generation.before,
            &noise,
            (flow.steps, flow.guidance),
        )?;
        let next = self.read_patches(projector, &patch);
        generation.before.copy_from_slice(&patch);
        Ok(Frame { patch, next, stop })
    }

    /// Checks that `hidden` is whole rows, and `inputs` as many.
    fn check(&self, hidden: &[f32], inputs: Option<&[f32]>) -> Result<()> {
        let whole = !hidden.is_empty() && hidden.len() % self.text == 0;
        if !whole || inputs.is_some_and(|inputs| inputs.len() != hidden.len()) {
            return Err(Error::invalid(format!(
                "VoxCPM2 reads rows of {} floats, and as many input rows",
                self.text
            )));
        }
        Ok(())
    }

    /// The rows of the language model `hidden`, as the residual LM and the
    /// DiT read them. Rows of sound, whose input rows `inputs` are, are
    /// rounded by FSQ, and the residual LM reads each with its input row.
    /// Rows of text are kept as they are, and read with zeros.
    fn rows(&self, projector: &Projector, hidden: &[f32], inputs: Option<&[f32]>) -> Rows {
        let n = hidden.len() / self.text;
        let hidden = match inputs {
            Some(_) => self.fsq(projector, hidden),
            None => hidden.to_vec(),
        };
        let mut joined = vec![0.0f32; n * 2 * self.text];
        for (row, joined) in joined.chunks_exact_mut(2 * self.text).enumerate() {
            let (left, right) = joined.split_at_mut(self.text);
            left.copy_from_slice(&hidden[row * self.text..(row + 1) * self.text]);
            if let Some(inputs) = inputs {
                right.copy_from_slice(&inputs[row * self.text..(row + 1) * self.text]);
            }
        }
        let mut residual_in = vec![0.0f32; n * self.text];
        super::super::vit::multiply(
            projector,
            &joined,
            2 * self.text,
            &mut [(&self.fusion, &mut residual_in)],
        );
        Rows {
            hidden,
            residual_in,
        }
    }

    /// Whether a row of [`rows`](Self::rows) says to stop: the stop head's
    /// logit of stopping over that of going on.
    fn stops(&self, projector: &Projector, hidden: &[f32]) -> bool {
        let mut h = vec![0.0f32; self.text];
        projector.multiply(hidden, self.text, &mut [(&self.stop_proj, &mut h)]);
        h.iter_mut()
            .for_each(|value| *value /= 1.0 + (-*value).exp());
        let mut logits = [0.0f32; 2];
        projector.multiply(&h, self.text, &mut [(&self.stop_head, &mut logits)]);
        // The first of equal logits wins, as `argmax` picks it.
        logits[1] > logits[0]
    }

    /// FSQ of the rows `hidden`: a tanh of their projection rounded to steps
    /// of 1/9, projected back. VoxCPM2 rounds with `torch.round`, which
    /// rounds halves to even, and divides by 9. llama.cpp rounds them away
    /// from zero and multiplies by 1/9, a difference of a last bit at most.
    fn fsq(&self, projector: &Projector, hidden: &[f32]) -> Vec<f32> {
        let n = hidden.len() / self.text;
        let steps = self.fsq_in.rows;
        let mut q = vec![0.0f32; n * steps];
        super::super::vit::multiply(projector, hidden, self.text, &mut [(&self.fsq_in, &mut q)]);
        for value in q.iter_mut() {
            *value = (value.tanh() * FSQ_SCALE).round_ties_even() / FSQ_SCALE;
        }
        let mut out = vec![0.0f32; n * self.text];
        super::super::vit::multiply(projector, &q, steps, &mut [(&self.fsq_out, &mut out)]);
        out
    }

    /// The residual LM over `rows`, which goes on from the rows of `cache`
    /// and joins them: its output for each row.
    fn residual(&self, projector: &Projector, cache: &mut Cache, rows: &[f32]) -> Vec<f32> {
        let mut x = rows.to_vec();
        self.residual.causal(projector, &mut x, cache);
        x
    }

    /// The patch that the flow makes of a row of the language model, `hidden`
    /// as [`rows`](Self::rows) gave it, and the residual LM's output for it:
    /// `noise` taken from time 1 to 0 in `steps` Euler steps of the DiT,
    /// which also reads `before`, the patch before, zeros for the first.
    /// `guidance` scales the difference that the two rows make.
    fn flow(
        &self,
        projector: &Projector,
        (hidden, residual): (&[f32], &[f32]),
        before: &[f32],
        noise: &[f32],
        (steps, guidance): (usize, f32),
    ) -> Result<Vec<f32>> {
        if !(2..=MOST_STEPS).contains(&steps) {
            return Err(Error::invalid(format!(
                "VoxCPM2's flow takes 2 to {MOST_STEPS} steps"
            )));
        }
        let (d, patch) = (self.dit.shape().width, self.patch_len());
        if hidden.len() != self.text
            || residual.len() != self.text
            || before.len() != patch
            || noise.len() != patch
        {
            return Err(Error::invalid(
                "VoxCPM2's flow reads a row of each and patches",
            ));
        }
        let mut mu = vec![0.0f32; 2 * d];
        {
            let (lm, res) = mu.split_at_mut(d);
            projector.multiply(hidden, self.text, &mut [(&self.lm_to_dit, lm)]);
            projector.multiply(residual, self.text, &mut [(&self.res_to_dit, res)]);
        }
        let times = time_span(steps);
        let mut time_rows = time_embedding(&times[..steps], d);
        let mut h = vec![0.0f32; steps * d];
        super::super::vit::multiply(projector, &time_rows, d, &mut [(&self.time_in, &mut h)]);
        h.iter_mut()
            .for_each(|value| *value /= 1.0 + (-*value).exp());
        super::super::vit::multiply(projector, &h, d, &mut [(&self.time_out, &mut time_rows)]);
        let mut cond = vec![0.0f32; PATCH * d];
        projector.multiply(before, self.latent, &mut [(&self.dit_cond, &mut cond)]);
        // The rows of a pass: the two rows, the time, the patch before and
        // the patch so far, for the guided branch and then the other, whose
        // two rows are zeros.
        let rows = 3 + 2 * PATCH;
        let windows: [Range<usize>; 2] = [0..rows, rows..2 * rows];
        let positions: Vec<usize> = (0..2 * rows).map(|row| row % rows).collect();
        let rope = rope_table(&positions, HEAD_DIM, ROPE_THETA, Some(&self.rope_factors));
        let mut x = noise.to_vec();
        let mut current = vec![0.0f32; PATCH * d];
        let mut seq = vec![0.0f32; 2 * rows * d];
        let mut velocity = vec![0.0f32; 2 * PATCH * self.latent];
        // CFG-Zero*: the first steps leave the noise as it is.
        let still = ((steps + 1) as f64 * 0.04) as usize;
        for step in still.max(1)..steps {
            projector.multiply(&x, self.latent, &mut [(&self.dit_in, &mut current)]);
            for (branch, seq) in seq.chunks_exact_mut(rows * d).enumerate() {
                match branch {
                    0 => seq[..2 * d].copy_from_slice(&mu),
                    _ => seq[..2 * d].fill(0.0),
                }
                seq[2 * d..3 * d].copy_from_slice(&time_rows[step * d..(step + 1) * d]);
                seq[3 * d..(3 + PATCH) * d].copy_from_slice(&cond);
                seq[(3 + PATCH) * d..].copy_from_slice(&current);
            }
            let mut passed = seq.clone();
            self.dit
                .windows(projector, &mut passed, &windows, Some(&rope));
            let mut last = Vec::with_capacity(2 * PATCH * d);
            for branch in passed.chunks_exact(rows * d) {
                last.extend_from_slice(&branch[(3 + PATCH) * d..]);
            }
            super::super::vit::multiply(projector, &last, d, &mut [(&self.dit_out, &mut velocity)]);
            let (guided, plain) = velocity.split_at(PATCH * self.latent);
            // The unguided velocity, scaled by its projection on the guided.
            let dot: f32 = guided.iter().zip(plain).map(|(a, b)| a * b).sum();
            let norm: f32 = plain.iter().map(|b| b * b).sum();
            let scale = dot / (norm + 1e-8);
            let dt = times[step + 1] - times[step];
            for ((x, guided), plain) in x.iter_mut().zip(guided).zip(plain) {
                let scaled = plain * scale;
                *x += (scaled + guidance * (guided - scaled)) * dt;
            }
        }
        Ok(x)
    }

    /// The rows the language model reads for `patches`: each patch through
    /// the local encoder, after a learned row, whose output for that row is
    /// mapped to the language model's width.
    pub fn read_patches(&self, projector: &Projector, patches: &[f32]) -> Vec<f32> {
        let d = self.locenc.shape().width;
        let n = patches.len() / self.patch_len();
        let mut latents = vec![0.0f32; n * PATCH * d];
        super::super::vit::multiply(
            projector,
            patches,
            self.latent,
            &mut [(&self.enc_in, &mut latents)],
        );
        let rows = PATCH + 1;
        let mut x = vec![0.0f32; n * rows * d];
        for (seq, latents) in x
            .chunks_exact_mut(rows * d)
            .zip(latents.chunks_exact(PATCH * d))
        {
            seq[..d].copy_from_slice(&self.special);
            seq[d..].copy_from_slice(latents);
        }
        let windows: Vec<Range<usize>> = (0..n)
            .map(|index| index * rows..(index + 1) * rows)
            .collect();
        let positions: Vec<usize> = (0..n * rows).map(|row| row % rows).collect();
        let rope = rope_table(&positions, HEAD_DIM, ROPE_THETA, Some(&self.rope_factors));
        self.locenc
            .windows(projector, &mut x, &windows, Some(&rope));
        let firsts: Vec<f32> = x
            .chunks_exact(rows * d)
            .flat_map(|seq| seq[..d].to_vec())
            .collect();
        let mut out = vec![0.0f32; n * self.text];
        super::super::vit::multiply(projector, &firsts, d, &mut [(&self.enc_to_lm, &mut out)]);
        out
    }

    /// A carry of the decoder for a new sound.
    pub fn decoder_carry(&self) -> DecoderCarry {
        self.decoder.carry()
    }

    /// The sound of `patches`, which go on from those `carry` was left by,
    /// at 48 kHz.
    pub fn decode(
        &self,
        projector: &Projector,
        carry: &mut DecoderCarry,
        patches: &[f32],
    ) -> Result<Vec<f32>> {
        let mut wave =
            Vec::with_capacity(patches.len() / self.latent * self.decoder.samples_per_latent());
        for piece in patches.chunks(DECODED * self.latent) {
            wave.extend(self.decoder.decode(projector, carry, piece)?);
        }
        Ok(wave)
    }

    /// The sound of `patches` alone, as llama.cpp's `GEN_WAV` step makes it.
    pub fn wave(&self, projector: &Projector, patches: &[f32]) -> Result<Vec<f32>> {
        if patches.is_empty() || patches.len() % self.patch_len() != 0 {
            return Err(Error::invalid(format!(
                "VoxCPM2's decoder reads whole patches of {} latents",
                self.patch_len()
            )));
        }
        self.decode(projector, &mut self.decoder.carry(), patches)
    }

    /// Whether it can clone a voice: whether the file has the AudioVAE's
    /// encoder.
    pub fn clones(&self) -> bool {
        self.encoder.is_some()
    }

    /// The rows the language model reads for a voice to clone: `samples` of
    /// it at 16 kHz, its first 30 seconds, padded with silence to whole
    /// patches, encoded by the AudioVAE and read by the local encoder.
    pub fn voice(&self, projector: &Projector, samples: &[f32]) -> Result<Vec<f32>> {
        let encoder = self.encoder.as_ref().ok_or_else(|| {
            Error::unsupported("this VoxCPM2 file has no encoder of voices to clone")
        })?;
        let per_patch = PATCH * encoder.samples_per_latent();
        let samples = &samples[..samples.len().min(LONGEST_VOICE)];
        if samples.is_empty() {
            return Err(Error::invalid("the voice to clone has no sound"));
        }
        let mut padded = samples.to_vec();
        padded.resize(samples.len().div_ceil(per_patch) * per_patch, 0.0);
        let mut carry = encoder.carry();
        let mut latents = Vec::new();
        for piece in padded.chunks(32 * per_patch) {
            latents.extend(encoder.encode(projector, &mut carry, piece)?);
        }
        if encoder.latent() != self.latent {
            return Err(Error::format(
                "the AudioVAE's encoder and decoder differ in their latents",
            ));
        }
        Ok(self.read_patches(projector, &latents))
    }
}

/// The times of the Euler steps, from 1 to 0, with VoxCPM2's sway sampling
/// of coefficient 1: `t + cos(pi t / 2) - 1 + t` of evenly spaced `t`,
/// computed in doubles as llama.cpp does.
fn time_span(steps: usize) -> Vec<f32> {
    (0..=steps)
        .map(|index| {
            let t = 1.0 - index as f64 / steps as f64;
            (t + (std::f64::consts::FRAC_PI_2 * t).cos() - 1.0 + t) as f32
        })
        .collect()
}

/// The sinusoidal embeddings of `times`, `width` floats each: the sines,
/// then the cosines, of `1000 t` times frequencies from 1 down to 1/10000,
/// whose step divides by half the width less one (`SinusoidalPosEmb`).
fn time_embedding(times: &[f32], width: usize) -> Vec<f32> {
    let half = width / 2;
    let mut out = vec![0.0f32; times.len() * width];
    for (row, &t) in out.chunks_exact_mut(width).zip(times) {
        for j in 0..half {
            let frequency = (-(10_000f64.ln()) * j as f64 / (half - 1) as f64).exp();
            let angle = 1000.0 * f64::from(t) * frequency;
            row[j] = angle.sin() as f32;
            row[half + j] = angle.cos() as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_times_sway_toward_the_noise() {
        let times = time_span(10);
        assert_eq!(times.len(), 11);
        assert_eq!((times[0], times[10]), (1.0, 0.0));
        // Sway sampling makes the steps near the noise, at time 1, the
        // shortest, and each longer than the one before.
        let steps: Vec<f32> = times.windows(2).map(|pair| pair[0] - pair[1]).collect();
        assert!(steps.windows(2).all(|pair| pair[1] > pair[0]), "{steps:?}");
        // t = 0.9: 0.9 + cos(0.45 pi) - 1 + 0.9.
        let want = 0.9 + (0.45 * std::f64::consts::PI).cos() - 1.0 + 0.9;
        assert!((f64::from(times[1]) - want).abs() < 1e-7);
    }

    #[test]
    fn the_time_embedding_is_sines_then_cosines() {
        let rows = time_embedding(&[0.0, 0.5], 8);
        assert_eq!(&rows[..8], &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
        // The first frequency is one, the last 1/10000.
        assert!((rows[8] - 500f64.sin() as f32).abs() < 1e-6);
        assert!((rows[11] - (0.05f64).sin() as f32).abs() < 1e-6);
        assert!((rows[15] - (0.05f64).cos() as f32).abs() < 1e-6);
    }
}
