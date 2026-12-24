//! Pocket TTS's synthesizer (`pockettts_gen`) and its encoder of voices
//! (`pockettts_spkenc`), as Kyutai's code runs them and llama.cpp's `mtmd`
//! ports them (`pockettts-gen.cpp` and `pockettts-spkenc.cpp`).
//!
//! Pocket TTS has no codebooks. Its language model reads text and then
//! writes one row a frame, at 12.5 frames a second, and its synthesizer
//! turns each hidden state into a latent of 32 floats with a flow: a small
//! network whose blocks are modulated by the hidden state and two times (an
//! AdaLN MLP), integrated from noise in one step by default. A head on the
//! hidden state scores the end of the speech. The latent goes back to the
//! language model through a map, as the next row it reads. llama.cpp calls
//! this `GEN_CODE`.
//!
//! The latents of a stretch of frames become sound through Mimi's decoder
//! (`mimi.rs`), after the model's statistics turn them back to its scale
//! and a map widens them to the decoder's rows. llama.cpp calls this
//! `GEN_WAV`. The decoder streams: a state carries what one call leaves to
//! the next.
//!
//! The encoder of voices is Mimi's encoder, whose rows are latents too, and
//! a map to the language model's width: a row a frame of a clip of the
//! voice, which the language model reads before the text.
//!
//! The noise is the caller's: zeros at a temperature of zero, otherwise
//! normal with a deviation of the root of the temperature, as the model's
//! code and llama.cpp draw it.
//!
//! Gradium's Phonon is built on Pocket TTS and has the same files. Three
//! things differ in its synthesizer. The norm of a time's embedding is a
//! plain one, the score that ends the speech is its own, and the decoder's
//! transformer was trained with the exact GELU, where llama.cpp computes
//! Pocket TTS's. A bias on the map to the next row holds what Phonon knows of
//! its speakers. It has no encoder of voices.

use super::super::{Kind, Projector, vit};
use super::mimi::{self, Gelu};
use crate::error::{Error, Result};
use crate::model::{Linear, Norm};

/// The epsilon of the flow's layer norms.
const FLOW_EPS: f32 = 1e-6;

/// The epsilon of the norms of its time embeddings.
const TIME_EPS: f64 = 1e-5;

/// An embedder of a time: the cosines and sines of the time times its
/// frequencies, through a network and a norm.
struct Time {
    freqs: Vec<f32>,
    up: Linear,
    down: Linear,
    /// The gains of the norm.
    alpha: Vec<f32>,
    /// Whether the norm divides by the root mean square of the values, as
    /// Phonon's does. Pocket TTS's, of the same name, divides by the root of
    /// their unbiased variance.
    plain: bool,
}

/// A block of the flow: a layer norm whose output is shifted and scaled by
/// the condition, a SiLU network, and a residual path gated by the
/// condition.
struct Block {
    norm: Norm,
    up: Linear,
    down: Linear,
    /// The condition's shift, scale and gate, one after another.
    ada: Linear,
}

/// The flow: a network that makes a velocity of a latent, a hidden state
/// and two times.
struct Flow {
    input: Linear,
    cond: Linear,
    times: Vec<Time>,
    blocks: Vec<Block>,
    /// The last layer: the condition's shift and scale of a plain layer
    /// norm, and a map to the latent.
    last_ada: Linear,
    last: Linear,
    width: usize,
}

/// Pocket TTS's synthesizer, bound to its file.
pub struct PocketTts {
    flow: Flow,
    /// The end-of-speech head, and the score above which the speech ends.
    end: Linear,
    threshold: f32,
    /// The map of a latent to the next row the language model reads.
    input: Linear,
    /// The model's statistics of its latents.
    mean: Vec<f32>,
    std: Vec<f32>,
    /// The map of a latent to the decoder's rows (Mimi's `quantizer`).
    widen: Linear,
    decoder: mimi::Decoder,
    latent: usize,
    hidden: usize,
}

/// What the synthesizer keeps between the calls of a stream of speech: the
/// decoder's state.
#[derive(Clone)]
pub struct PocketState {
    decoder: mimi::DecoderState,
}

/// What the synthesizer makes of a hidden state.
#[derive(Clone, Debug)]
pub struct PocketStep {
    /// The frame's latent.
    pub latent: Vec<f32>,
    /// The row the language model reads next.
    pub row: Vec<f32>,
    /// The end-of-speech head's score, and whether it ends the speech.
    pub score: f32,
    pub end: bool,
}

impl PocketTts {
    /// The score of the end-of-speech head above which the speech ends, the
    /// model's `eos_threshold`, where the file has none of its own
    /// (`clip.gen.audio.eos_threshold`).
    pub const END_THRESHOLD: f32 = -4.0;

    /// The temperature of the noise the flow starts from, by default.
    pub const TEMPERATURE: f32 = 0.3;

    /// The steps of the flow, by default (`lsd_decode_steps`).
    pub const STEPS: usize = 1;

    /// Binds the synthesizer of `projector`'s file.
    pub fn bind(projector: &Projector) -> Result<PocketTts> {
        let file = projector.gguf();
        let heads = file
            .get_usize("clip.gen.audio.attention.head_count")
            .filter(|&heads| heads > 0)
            .ok_or_else(|| Error::format("the synthesizer's heads are missing"))?;
        let [latent, hidden] = projector.shape("a.gen.input_linear.weight")?;
        let gelu = match file.get_str("clip.gen.audio.model_variant") {
            Some("phonon") => Gelu::Erf,
            _ => Gelu::Tanh,
        };
        let decoder = mimi::Decoder::bind(projector, heads, gelu)?;
        let threshold = file.get_f32("clip.gen.audio.eos_threshold");
        Ok(PocketTts {
            flow: Flow::bind(projector, latent, hidden)?,
            end: projector.linear("a.gen.out_eos", 1, hidden)?,
            threshold: threshold.unwrap_or(Self::END_THRESHOLD),
            input: projector.linear("a.gen.input_linear", hidden, latent)?,
            mean: projector.vector("a.gen.emb_mean", latent)?,
            std: projector.vector("a.gen.emb_std", latent)?,
            widen: projector.linear("a.gen.wav.quant_out", decoder.width(), latent)?,
            decoder,
            latent,
            hidden,
        })
    }

    /// The floats of a latent.
    pub fn latent_width(&self) -> usize {
        self.latent
    }

    /// The width of the language model's hidden states and rows.
    pub fn hidden_width(&self) -> usize {
        self.hidden
    }

    /// The samples of sound a latent makes, at 24 kHz.
    pub fn frame_samples(&self) -> usize {
        self.decoder.frame_samples()
    }

    /// The latent of `hidden`, a hidden state of the language model, from
    /// `noise`, a latent's worth, by `steps` steps of the flow (Lagrangian
    /// self distillation's `lsd_decode`); the row the language model reads
    /// next; and the end-of-speech head's verdict.
    pub fn step(
        &self,
        projector: &Projector,
        hidden: &[f32],
        noise: &[f32],
        steps: usize,
    ) -> Result<PocketStep> {
        if hidden.len() != self.hidden || noise.len() != self.latent {
            return Err(Error::invalid(format!(
                "the synthesizer reads a hidden state of {} and noise of {}",
                self.hidden, self.latent
            )));
        }
        let mut score = [0.0f32];
        vit::multiply(
            projector,
            hidden,
            self.hidden,
            &mut [(&self.end, &mut score)],
        );
        let steps = steps.max(1);
        let mut latent = noise.to_vec();
        for step in 0..steps {
            let s = step as f32 / steps as f32;
            let t = (step + 1) as f32 / steps as f32;
            let velocity = self.flow.velocity(projector, hidden, &latent, [s, t]);
            for (value, velocity) in latent.iter_mut().zip(velocity) {
                *value += velocity / steps as f32;
            }
        }
        let mut row = vec![0.0f32; self.hidden];
        vit::multiply(
            projector,
            &latent,
            self.latent,
            &mut [(&self.input, &mut row)],
        );
        Ok(PocketStep {
            latent,
            row,
            score: score[0],
            end: score[0] > self.threshold,
        })
    }

    /// A state of no speech yet.
    pub fn start(&self) -> PocketState {
        PocketState {
            decoder: self.decoder.start(),
        }
    }

    /// The sound of `latents`, a latent of [`latent_width`](Self::latent_width)
    /// after another, after what `state` has said: [`frame_samples`](Self::frame_samples)
    /// samples a latent, within -1 and 1, as the model's code writes them.
    pub fn wave(
        &self,
        projector: &Projector,
        state: &mut PocketState,
        latents: &[f32],
    ) -> Result<Vec<f32>> {
        if latents.is_empty() || latents.len() % self.latent != 0 {
            return Err(Error::invalid(format!(
                "the synthesizer reads whole latents of {}",
                self.latent
            )));
        }
        let mut scaled = latents.to_vec();
        for latent in scaled.chunks_exact_mut(self.latent) {
            for ((value, &std), &mean) in latent.iter_mut().zip(&self.std).zip(&self.mean) {
                *value = *value * std + mean;
            }
        }
        let width = self.decoder.width();
        let mut rows = vec![0.0f32; latents.len() / self.latent * width];
        vit::multiply(
            projector,
            &scaled,
            self.latent,
            &mut [(&self.widen, &mut rows)],
        );
        let mut samples = self.decoder.decode(projector, &mut state.decoder, &rows);
        samples
            .iter_mut()
            .for_each(|sample| *sample = sample.clamp(-1.0, 1.0));
        Ok(samples)
    }
}

impl Flow {
    /// The flow's tensors under `a.gen.flow`, its latents of `latent` and
    /// hidden states of `hidden`. Its blocks are as many as the file has.
    fn bind(projector: &Projector, latent: usize, hidden: usize) -> Result<Flow> {
        let file = projector.gguf();
        let width = file
            .tensor("a.gen.flow.input_proj.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: a.gen.flow.input_proj.weight"))?;
        let plain = file.get_bool("clip.gen.audio.flow.time_rms_norm");
        let mut times = Vec::new();
        for index in 0..2 {
            let name = |part: &str| format!("a.gen.flow.time.{index}.{part}");
            let freqs = file
                .tensor(&name("freqs"))
                .map(|tensor| tensor.n_elements())
                .ok_or_else(|| Error::format("missing tensor: a time's frequencies"))?;
            times.push(Time {
                freqs: projector.vector(&name("freqs"), freqs)?,
                up: projector.linear(&name("up"), width, 2 * freqs)?,
                down: projector.linear(&name("down"), width, width)?,
                alpha: projector.vector(&name("norm"), width)?,
                plain: plain.unwrap_or(false),
            });
        }
        let count = (0..)
            .take_while(|block| {
                file.tensor(&format!("a.gen.flow.blk.{block}.norm.weight"))
                    .is_some()
            })
            .count();
        let mut blocks = Vec::with_capacity(count);
        for index in 0..count {
            let name = |part: &str| format!("a.gen.flow.blk.{index}.{part}");
            blocks.push(Block {
                norm: projector.norm(&name("norm"), width)?,
                up: projector.linear(&name("up"), width, width)?,
                down: projector.linear(&name("down"), width, width)?,
                ada: projector.linear(&name("ada"), 3 * width, width)?,
            });
        }
        Ok(Flow {
            input: projector.linear("a.gen.flow.input_proj", width, latent)?,
            cond: projector.linear("a.gen.flow.cond_embd", width, hidden)?,
            times,
            blocks,
            last_ada: projector.linear("a.gen.flow.final.ada", 2 * width, width)?,
            last: projector.linear("a.gen.flow.final.proj", latent, width)?,
            width,
        })
    }

    /// The velocity of the latent `x` with the condition `hidden`, from the
    /// time `times[0]` to `times[1]` (`SimpleMLPAdaLN`).
    fn velocity(
        &self,
        projector: &Projector,
        hidden: &[f32],
        x: &[f32],
        times: [f32; 2],
    ) -> Vec<f32> {
        let width = self.width;
        let mut h = vec![0.0f32; width];
        vit::multiply(projector, x, x.len(), &mut [(&self.input, &mut h)]);
        // The condition: the hidden state's map, and the mean of the times'
        // embeddings.
        let mut condition = vec![0.0f32; width];
        vit::multiply(
            projector,
            hidden,
            hidden.len(),
            &mut [(&self.cond, &mut condition)],
        );
        let count = self.times.len() as f32;
        for (time, &at) in self.times.iter().zip(&times) {
            let embedded = time.embed(projector, at);
            for (value, add) in condition.iter_mut().zip(embedded) {
                *value += add / count;
            }
        }
        let activated: Vec<f32> = condition.iter().map(|&value| silu(value)).collect();
        let mut modulation = vec![0.0f32; 3 * width];
        let mut normed = vec![0.0f32; width];
        let mut middle = vec![0.0f32; width];
        let mut out = vec![0.0f32; width];
        for block in &self.blocks {
            vit::multiply(
                projector,
                &activated,
                width,
                &mut [(&block.ada, &mut modulation)],
            );
            let (shift, rest) = modulation.split_at(width);
            let (scale, gate) = rest.split_at(width);
            vit::layer_norm(&h, &block.norm, FLOW_EPS, &mut normed);
            modulate(&mut normed, shift, scale);
            vit::multiply(projector, &normed, width, &mut [(&block.up, &mut middle)]);
            middle.iter_mut().for_each(|value| *value = silu(*value));
            vit::multiply(projector, &middle, width, &mut [(&block.down, &mut out)]);
            for ((value, &gate), &out) in h.iter_mut().zip(gate).zip(&out) {
                *value += gate * out;
            }
        }
        vit::multiply(
            projector,
            &activated,
            width,
            &mut [(&self.last_ada, &mut modulation[..2 * width])],
        );
        let (shift, scale) = modulation[..2 * width].split_at(width);
        let plain = Norm {
            gain: Vec::new(),
            bias: Vec::new(),
        };
        vit::layer_norm(&h, &plain, FLOW_EPS, &mut normed);
        modulate(&mut normed, shift, scale);
        let mut velocity = vec![0.0f32; self.last.rows];
        vit::multiply(
            projector,
            &normed,
            width,
            &mut [(&self.last, &mut velocity)],
        );
        velocity
    }
}

impl Time {
    /// The embedding of the time `t` (`TimestepEmbedder`).
    fn embed(&self, projector: &Projector, t: f32) -> Vec<f32> {
        let mut waves = Vec::with_capacity(2 * self.freqs.len());
        waves.extend(self.freqs.iter().map(|&f| f64::from(t * f).cos() as f32));
        waves.extend(self.freqs.iter().map(|&f| f64::from(t * f).sin() as f32));
        let width = self.down.rows;
        let mut middle = vec![0.0f32; width];
        vit::multiply(
            projector,
            &waves,
            waves.len(),
            &mut [(&self.up, &mut middle)],
        );
        middle.iter_mut().for_each(|value| *value = silu(*value));
        let mut out = vec![0.0f32; width];
        vit::multiply(projector, &middle, width, &mut [(&self.down, &mut out)]);
        // The values over the root of their mean square or of their unbiased
        // variance, times the gains.
        let n = out.len() as f64;
        let sum = out.iter().map(|&v| f64::from(v)).sum::<f64>();
        let (mean, count) = if self.plain {
            (0.0, n)
        } else {
            (sum / n, n - 1.0)
        };
        let squares = out.iter().map(|&v| (f64::from(v) - mean).powi(2));
        let scale = 1.0 / (squares.sum::<f64>() / count + TIME_EPS).sqrt();
        for (value, &alpha) in out.iter_mut().zip(&self.alpha) {
            *value = (f64::from(*value) * scale) as f32 * alpha;
        }
        out
    }
}

/// `x * (1 + scale) + shift`, AdaLN's modulation.
fn modulate(x: &mut [f32], shift: &[f32], scale: &[f32]) {
    for ((value, &shift), &scale) in x.iter_mut().zip(shift).zip(scale) {
        *value = *value * (1.0 + scale) + shift;
    }
}

/// SiLU, `x * sigmoid(x)`.
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Pocket TTS's encoder of voices: Mimi's encoder, whose rows are latents,
/// and the map of a latent to the language model's width.
pub(crate) struct PocketVoice {
    encoder: mimi::Encoder,
    speaker: Linear,
}

impl PocketVoice {
    /// Binds the encoder of voices of `projector`'s file.
    pub fn bind(projector: &Projector) -> Result<PocketVoice> {
        let settings = projector
            .settings(Kind::Sound)
            .ok_or_else(|| Error::invalid("this file has no encoder of voices"))?;
        let encoder = mimi::Encoder::bind(projector, settings.heads, Gelu::Tanh)?;
        let width = projector
            .gguf()
            .tensor("a.speaker_proj.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: a.speaker_proj.weight"))?;
        Ok(PocketVoice {
            speaker: projector.linear("a.speaker_proj", width, encoder.width())?,
            encoder,
        })
    }

    /// The samples of a row: a frame, 80 ms at 24 kHz.
    pub fn samples_per_row(&self) -> usize {
        self.encoder.frame_samples()
    }

    /// The width of its rows, the language model's.
    pub fn width(&self) -> usize {
        self.speaker.rows
    }

    /// The rows of `samples`, a clip of the voice at 24 kHz: one a frame,
    /// the last frame filled with silence, as the model's code pads it.
    pub fn rows(&self, projector: &Projector, samples: &[f32]) -> Vec<f32> {
        let frame = self.samples_per_row();
        let mut padded = samples.to_vec();
        padded.resize(samples.len().div_ceil(frame) * frame, 0.0);
        let latents = self
            .encoder
            .encode(projector, &mut self.encoder.start(), &padded);
        let mut rows = vec![0.0f32; latents.len() / self.encoder.width() * self.width()];
        vit::multiply(
            projector,
            &latents,
            self.encoder.width(),
            &mut [(&self.speaker, &mut rows)],
        );
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::super::mimi::tests::{
        Rows, Tensors, Values, apply, codec, decode_plain, encode_plain, error, norm, tensor,
    };
    use super::*;
    use crate::testing::Rng;

    /// The widths of the tiny synthesizer: its latents, the language
    /// model's rows, and its flow.
    const LATENT: usize = 4;
    const HIDDEN: usize = 6;
    const FLOW: usize = 8;

    /// A tiny Pocket TTS: the tiny Mimi of `mimi.rs`, its flow of two
    /// blocks, its heads and maps.
    fn tiny(seed: u64) -> Tensors {
        tiny_of(seed, false)
    }

    /// A tiny Pocket TTS, or a tiny Phonon.
    fn tiny_of(seed: u64, phonon: bool) -> Tensors {
        let mut tensors = Tensors::new(seed);
        tensors
            .builder
            .u32("clip.gen.audio.attention.head_count", 2);
        if phonon {
            tensors
                .builder
                .string("clip.gen.audio.model_variant", "phonon")
                .f32("clip.gen.audio.eos_threshold", 4.0)
                .bool("clip.gen.audio.flow.time_rms_norm", true);
        }
        codec(&mut tensors, LATENT);
        let w = (-0.6, 0.6);
        let b = (-0.2, 0.2);
        let map = |tensors: &mut Tensors, name: &str, cols: usize, rows: usize, bias: bool| {
            tensors.add(&format!("{name}.weight"), &[cols, rows], w, true);
            if bias {
                tensors.add(&format!("{name}.bias"), &[rows], b, false);
            }
        };
        map(&mut tensors, "a.gen.flow.input_proj", LATENT, FLOW, true);
        map(&mut tensors, "a.gen.flow.cond_embd", HIDDEN, FLOW, true);
        for time in 0..2 {
            let name = |part: &str| format!("a.gen.flow.time.{time}.{part}");
            tensors.add(&name("freqs"), &[3], (0.1, 2.0), false);
            map(&mut tensors, &name("up"), 6, FLOW, true);
            map(&mut tensors, &name("down"), FLOW, FLOW, true);
            tensors.add(&name("norm"), &[FLOW], (0.5, 1.5), false);
        }
        for block in 0..2 {
            let name = |part: &str| format!("a.gen.flow.blk.{block}.{part}");
            tensors.add(&name("norm.weight"), &[FLOW], (0.5, 1.5), false);
            tensors.add(&name("norm.bias"), &[FLOW], b, false);
            map(&mut tensors, &name("up"), FLOW, FLOW, true);
            map(&mut tensors, &name("down"), FLOW, FLOW, true);
            map(&mut tensors, &name("ada"), FLOW, 3 * FLOW, true);
        }
        map(&mut tensors, "a.gen.flow.final.ada", FLOW, 2 * FLOW, true);
        map(&mut tensors, "a.gen.flow.final.proj", FLOW, LATENT, true);
        // A bias near the threshold, so that some hidden states end the
        // speech and some do not.
        map(&mut tensors, "a.gen.out_eos", HIDDEN, 1, false);
        let threshold = if phonon { 4.0 } else { -4.0 };
        let near = (threshold - 0.1, threshold + 0.1);
        tensors.add("a.gen.out_eos.bias", &[1], near, false);
        map(&mut tensors, "a.gen.input_linear", LATENT, HIDDEN, phonon);
        tensors.add("a.gen.emb_mean", &[LATENT], (-0.5, 0.5), false);
        // Wide enough that some samples pass one, and are clamped.
        tensors.add("a.gen.emb_std", &[LATENT], (3.0, 6.0), false);
        map(
            &mut tensors,
            "a.gen.wav.quant_out",
            LATENT,
            super::super::mimi::tests::WIDTH,
            false,
        );
        map(&mut tensors, "a.speaker_proj", LATENT, HIDDEN, false);
        tensors
    }

    fn silu(x: f64) -> f64 {
        x / (1.0 + (-x).exp())
    }

    /// The flow's velocity, as the model's `SimpleMLPAdaLN` makes it, with
    /// Phonon's norm of the times where it is `plain`.
    fn velocity(
        values: &Values,
        hidden: &[f64],
        x: &[f64],
        times: [f64; 2],
        plain: bool,
    ) -> Vec<f64> {
        let mut h = apply(values, "a.gen.flow.input_proj", &[x.to_vec()]).remove(0);
        let mut y = apply(values, "a.gen.flow.cond_embd", &[hidden.to_vec()]).remove(0);
        for (index, t) in times.into_iter().enumerate() {
            let name = |part: &str| format!("a.gen.flow.time.{index}.{part}");
            let freqs = tensor(values, &name("freqs"));
            let waves: Vec<f64> = freqs
                .iter()
                .map(|f| (t * f).cos())
                .chain(freqs.iter().map(|f| (t * f).sin()))
                .collect();
            let mut up = apply(values, &name("up"), &[waves]).remove(0);
            up.iter_mut().for_each(|v| *v = silu(*v));
            let down = apply(values, &name("down"), &[up]).remove(0);
            let mean = down.iter().sum::<f64>() / FLOW as f64;
            let var = match plain {
                true => down.iter().map(|v| v * v).sum::<f64>() / FLOW as f64,
                false => down.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (FLOW - 1) as f64,
            };
            let alpha = tensor(values, &name("norm"));
            for (i, v) in down.iter().enumerate() {
                y[i] += v * alpha[i] / (var + 1e-5).sqrt() / 2.0;
            }
        }
        let active: Vec<f64> = y.iter().map(|&v| silu(v)).collect();
        for block in 0..2 {
            let name = |part: &str| format!("a.gen.flow.blk.{block}.{part}");
            let m = apply(values, &name("ada"), std::slice::from_ref(&active)).remove(0);
            let normed = norm(values, Some(&name("norm")), &h, 1e-6);
            let modulated: Vec<f64> = (0..FLOW)
                .map(|i| normed[i] * (1.0 + m[FLOW + i]) + m[i])
                .collect();
            let mut up = apply(values, &name("up"), &[modulated]).remove(0);
            up.iter_mut().for_each(|v| *v = silu(*v));
            let down = apply(values, &name("down"), &[up]).remove(0);
            for i in 0..FLOW {
                h[i] += m[2 * FLOW + i] * down[i];
            }
        }
        let m = apply(values, "a.gen.flow.final.ada", &[active]).remove(0);
        let normed = norm(values, None, &h, 1e-6);
        let modulated: Vec<f64> = (0..FLOW)
            .map(|i| normed[i] * (1.0 + m[FLOW + i]) + m[i])
            .collect();
        apply(values, "a.gen.flow.final.proj", &[modulated]).remove(0)
    }

    #[test]
    fn a_hidden_state_becomes_a_latent_and_a_row() {
        [false, true].into_iter().for_each(steps_as_the_model);
    }

    /// Compares steps of a tiny Pocket TTS, or of a tiny Phonon, with the
    /// model's math.
    fn steps_as_the_model(phonon: bool) {
        let tensors = tiny_of(21, phonon);
        let projector = tensors.open();
        let values = &tensors.values;
        let synth = PocketTts::bind(&projector).unwrap();
        assert_eq!(
            (synth.latent_width(), synth.hidden_width()),
            (LATENT, HIDDEN)
        );
        let mut rng = Rng(22);
        let mut ends = [false, false];
        for case in 0..6 {
            let hidden = rng.floats(HIDDEN, -2.0, 2.0);
            let noise = match case % 2 {
                0 => vec![0.0; LATENT],
                _ => rng.floats(LATENT, -1.0, 1.0),
            };
            let steps = 1 + case / 2;
            let step = synth.step(&projector, &hidden, &noise, steps).unwrap();
            let h: Vec<f64> = hidden.iter().map(|&v| f64::from(v)).collect();
            let mut x: Vec<f64> = noise.iter().map(|&v| f64::from(v)).collect();
            for i in 0..steps {
                let times = [i as f64 / steps as f64, (i + 1) as f64 / steps as f64];
                let v = velocity(values, &h, &x, times, phonon);
                x.iter_mut()
                    .zip(v)
                    .for_each(|(x, v)| *x += v / steps as f64);
            }
            assert!(
                error(&step.latent, &x) < 1e-4,
                "{case}: {:?} {x:?}",
                step.latent
            );
            let row = apply(values, "a.gen.input_linear", &[x]).remove(0);
            assert!(error(&step.row, &row) < 1e-4);
            let score = apply(values, "a.gen.out_eos", &[h]).remove(0)[0];
            assert!((f64::from(step.score) - score).abs() < 1e-4);
            let threshold = match phonon {
                true => 4.0,
                false => f64::from(PocketTts::END_THRESHOLD),
            };
            assert_eq!(step.end, score > threshold);
            ends[usize::from(step.end)] = true;
        }
        assert_eq!(
            ends,
            [true, true],
            "states that end the speech and that do not"
        );
        assert!(
            synth
                .step(&projector, &[0.0; 5], &[0.0; LATENT], 1)
                .is_err()
        );
        assert!(
            synth
                .step(&projector, &[0.0; HIDDEN], &[0.0; 3], 1)
                .is_err()
        );
    }

    #[test]
    fn latents_become_sound_within_one() {
        speaks_as_the_model(false, Gelu::Tanh);
        speaks_as_the_model(true, Gelu::Erf);
    }

    /// Compares the sound of a tiny Pocket TTS, or of a tiny Phonon, with
    /// the model's math, whose transformer has the activation `gelu`.
    fn speaks_as_the_model(phonon: bool, gelu: Gelu) {
        let tensors = tiny_of(23, phonon);
        let projector = tensors.open();
        let values = &tensors.values;
        let synth = PocketTts::bind(&projector).unwrap();
        let mut rng = Rng(24);
        let frames = 7;
        let latents = rng.floats(frames * LATENT, -1.5, 1.5);
        let (mean, std) = (
            tensor(values, "a.gen.emb_mean"),
            tensor(values, "a.gen.emb_std"),
        );
        let scaled: Rows = latents
            .chunks(LATENT)
            .map(|l| {
                (0..LATENT)
                    .map(|i| f64::from(l[i]) * std[i] + mean[i])
                    .collect()
            })
            .collect();
        let rows = apply(values, "a.gen.wav.quant_out", &scaled);
        let plain = decode_plain(values, &rows, 250, gelu);
        assert!(plain.iter().any(|v| v.abs() > 1.0), "a sample to clamp");
        let expected: Vec<f64> = plain.iter().map(|v| v.clamp(-1.0, 1.0)).collect();
        assert_eq!(synth.frame_samples() * frames, expected.len());
        for per_call in [frames, 2] {
            let mut state = synth.start();
            let mut got = Vec::new();
            for call in latents.chunks(per_call * LATENT) {
                got.extend(synth.wave(&projector, &mut state, call).unwrap());
            }
            assert!(error(&got, &expected) < 1e-4, "{per_call} a call");
        }
        assert!(
            synth
                .wave(&projector, &mut synth.start(), &[0.0; 3])
                .is_err()
        );
        assert!(synth.wave(&projector, &mut synth.start(), &[]).is_err());
    }

    #[test]
    fn a_clip_of_a_voice_becomes_a_row_a_frame() {
        let tensors = tiny(25);
        let projector = tensors.open();
        let voice = PocketVoice::bind(&projector).unwrap();
        assert_eq!((voice.samples_per_row(), voice.width()), (12, HIDDEN));
        let mut rng = Rng(26);
        // Five frames and a part of one, filled with silence.
        let samples = rng.floats(5 * 12 + 7, -0.9, 0.9);
        let mut padded = samples.clone();
        padded.resize(6 * 12, 0.0);
        let latents = encode_plain(&tensors.values, &padded, 250, Gelu::Tanh);
        let expected: Vec<f64> = apply(&tensors.values, "a.speaker_proj", &latents)
            .into_iter()
            .flatten()
            .collect();
        let got = voice.rows(&projector, &samples);
        assert_eq!(got.len(), 6 * HIDDEN);
        assert!(error(&got, &expected) < 1e-4);
    }

    /// Reads a file of raw little-endian floats.
    fn floats(path: &str) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("{path}: {error}"));
        let words = bytes.chunks_exact(4);
        words
            .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect()
    }

    /// Writes raw little-endian floats.
    fn write(path: &str, values: &[f32]) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes).unwrap_or_else(|error| panic!("{path}: {error}"));
    }

    /// Runs the synthesizer or the encoder of voices of a real file on the
    /// inputs that the reference harness was given, and writes what they
    /// make in the harness's layout, to compare by hand:
    ///
    /// ```sh
    /// gen wav MODEL MMPROJ latents.f32 reference.f32 8
    /// SMALLM_SYNTH="wav MMPROJ latents.f32 ours.f32 8" \
    ///     cargo test --release --lib pocket::tests::by_hand -- --ignored
    /// ```
    ///
    /// `wav` turns latents into sound, that many a call; `flow` turns
    /// hidden states into a latent, the next row and the end flag each,
    /// with no noise; `rows` turns samples at 24 kHz into a voice's rows.
    #[test]
    #[ignore = "compares with llama.cpp by hand"]
    fn by_hand() {
        let Ok(spec) = std::env::var("SMALLM_SYNTH") else {
            return;
        };
        let words: Vec<&str> = spec.split_whitespace().collect();
        let [mode, mmproj, input, output, rest @ ..] = &words[..] else {
            panic!("SMALLM_SYNTH is: mode mmproj input output [argument]");
        };
        let projector = Projector::open(mmproj).unwrap();
        let start = std::time::Instant::now();
        let made = match *mode {
            "wav" => {
                let synth = PocketTts::bind(&projector).unwrap();
                let latents = floats(input);
                let width = synth.latent_width();
                let per_call = rest
                    .first()
                    .map_or(latents.len() / width, |n| n.parse().unwrap());
                let mut state = synth.start();
                let mut samples = Vec::new();
                for call in latents.chunks(per_call * width) {
                    samples.extend(synth.wave(&projector, &mut state, call).unwrap());
                }
                samples
            }
            "flow" => {
                let synth = PocketTts::bind(&projector).unwrap();
                let noise = vec![0.0f32; synth.latent_width()];
                let mut made = Vec::new();
                for hidden in floats(input).chunks_exact(synth.hidden_width()) {
                    let step = synth
                        .step(&projector, hidden, &noise, PocketTts::STEPS)
                        .unwrap();
                    made.extend(step.latent);
                    made.extend(step.row);
                    made.push(if step.end { 1.0 } else { 0.0 });
                }
                made
            }
            "rows" => {
                let voice = PocketVoice::bind(&projector).unwrap();
                voice.rows(&projector, &floats(input))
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
