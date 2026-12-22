//! tiny-voca's synthesizer: phonemes and what its text model made of them,
//! to 24 kHz speech, with 4.5 million parameters for all of it.
//!
//! ```text
//! frames = duration predictor (states)         how long each phoneme lasts
//! x      = each state, repeated for its frames, + place inside it + voice
//! h      = 2 blocks over x                      pitch, voicing and energy
//! y      = 5 blocks over h + those three        two filters, a frame
//! wave   = pulses at the pitch through one filter + noise through the other
//! ```
//!
//! There is no neural vocoder. A train of pulses with every harmonic of the
//! pitch, as the voice's cords make, and noise, as breath makes, are each
//! shaped by a filter that changes 2 and 4 times a frame of 256 samples.
//! The network writes the filters as cepstra: the spectrum of a cepstrum is
//! the logarithm of the filter's. The first 80 coefficients of the pulses'
//! make a filter whose sound follows a pulse, the 16 after them one whose
//! sound comes before it.
//!
//! The model's own code is `model.py` of n4ze3m/tiny-voca. llama.cpp's is
//! `tools/mtmd/models/tiny-voca.cpp` and `mtmd_gen_wav_tiny_voca` in
//! `tools/mtmd/mtmd.cpp`, whose noise this draws (`random.rs`). The blocks
//! are those of the text model, which `model/encoder/stack.rs` runs.

use std::f64::consts::TAU;

use super::super::vision::read_row;
use super::super::whisper::gelu_exact;
use super::super::{Projector, SharedOut, vit};
use super::conv::{Conv, Walk};
use super::kokoro::voices;
use super::lettersound::LetterSounds;
use super::random::{Mt19937, Normal};
use crate::audio::fft::{Complex, RealFft};
use crate::error::{Error, Result};
use crate::model::{Linear, Matrix, Norm, Stack, StackShape};

/// The samples of a frame, and a second.
const HOP: usize = 256;
const RATE: f64 = 24_000.0;

/// The most frames it speaks at once, 32 seconds.
pub const MAX_FRAMES: usize = 3000;

/// The blocks of the two stacks.
const PROSODY_BLOCKS: usize = 2;
const ACOUSTIC_BLOCKS: usize = 5;
const ROPE_BASE: f32 = 10_000.0;

/// The epsilon of the predictor's norms, PyTorch's default.
const EPS: f32 = 1e-5;

/// The channels of the duration predictor, and the most frames of a phoneme
/// before the speed.
const PREDICTOR: usize = 128;
const LONGEST: f32 = 400.0;

/// The pitch that the network's is relative to, and its range, in Hz.
const PITCH: f32 = 200.0;
const PITCH_RANGE: (f32, f32) = (50.0, 600.0);

/// The highest harmonic, as a part of the sample rate.
const HIGHEST: f64 = 0.47;

/// The pulses' filter: the samples of its window and between windows, and
/// the coefficients after a pulse and before it. A row of the network has
/// them and a gain for each window of the frame.
const PULSE_WINDOW: usize = 512;
const PULSE_STEP: usize = 128;
const AFTER: usize = 80;
const BEFORE: usize = 16;
const PULSE_ROW: usize = AFTER + BEFORE + HOP / PULSE_STEP;

/// The same for the noise's filter, whose sound only follows.
const NOISE_WINDOW: usize = 256;
const NOISE_STEP: usize = 64;
const NOISE_AFTER: usize = 32;
const NOISE_ROW: usize = NOISE_AFTER + HOP / NOISE_STEP;

/// The windows of a filter that are computed at once.
const WINDOWS: usize = 128;

/// What a token is, as the file has it: a sound, a vowel among them, or a
/// pause or a mark, which may last no time at all.
const SOUND: f32 = 0.0;
const VOWEL: f32 = 2.0;

/// The predictor of durations: two convolutions over three phonemes with an
/// activation and a norm each, and a map to two numbers for each token.
struct Durations {
    convs: [(Conv, Norm); 2],
    out: Linear,
}

/// tiny-voca's synthesizer, bound to the weights of its file.
pub struct TinyVoca {
    /// The names of its voices, the default one first.
    voices: Vec<String>,
    width: usize,
    /// What the text model reads: the rows of the tokens and of the
    /// stresses: none, primary and secondary.
    tokens: Matrix,
    stresses: Matrix,
    /// What each token is, compared with [`SOUND`] and [`VOWEL`].
    classes: Vec<f32>,
    durations: Durations,
    /// The map of a frame's place inside its phoneme.
    place: Linear,
    prosody: Stack,
    /// The maps to pitch, voicing and energy, and from them.
    prosody_out: Linear,
    prosody_in: Linear,
    acoustic: Stack,
    pulse_filter: Linear,
    noise_filter: Linear,
    letters: Option<LetterSounds>,
}

impl TinyVoca {
    /// Binds the synthesizer of `projector`.
    pub fn bind(projector: &Projector) -> Result<TinyVoca> {
        let file = projector.gguf();
        let wrong = |what: &str| Error::format(format!("tiny-voca's synthesizer has {what}"));
        let table = |name: &str| -> Result<Linear> {
            let name = format!("a.gen.{name}.weight");
            let rows = file.tensor(&name).map_or(0, |tensor| tensor.rows());
            vit::matrix_of(projector, &name, rows)
        };
        let tokens = table("tok_embd")?.matrix;
        let width = tokens.cols;
        let stresses = table("stress_embd")?.matrix;
        if stresses.cols != width || stresses.rows != 3 {
            return Err(wrong("no rows for the three stresses"));
        }
        let voices = voices(projector);
        for name in &voices {
            // The rows of the text model, then those of the frames.
            projector.vector(&format!("voice.{name}"), 2 * width)?;
        }
        if voices.is_empty() {
            return Err(wrong("no voice"));
        }
        let number = |key: &str| {
            let value = file.get_usize(&format!("clip.gen.audio.{key}"));
            value.filter(|&value| value > 0 && value < 1 << 20)
        };
        let (Some(n_ff), Some(heads)) = (
            number("feed_forward_length"),
            number("attention.head_count"),
        ) else {
            return Err(wrong("no sizes for its blocks"));
        };
        let stack = |prefix: &str, layers: usize| {
            let shape = StackShape {
                layers,
                width,
                n_ff,
                heads,
                eps: file
                    .get_f32("clip.gen.audio.attention.layer_norm_epsilon")
                    .unwrap_or(EPS),
                rope_base: ROPE_BASE,
            };
            Stack::tiny_voca(file, prefix, shape)
        };
        let conv = |index: usize, inputs: usize| -> Result<(Conv, Norm)> {
            let name = |part: &str| format!("a.gen.dur.{part}{index}");
            Ok((
                Conv::bind(projector, &name("conv"), inputs, PREDICTOR)?,
                projector.norm(&name("norm"), PREDICTOR)?,
            ))
        };
        let map = |name: &str, rows: usize, cols: usize| {
            projector.linear(&format!("a.gen.{name}"), rows, cols)
        };
        Ok(TinyVoca {
            voices,
            width,
            classes: projector.vector("a.gen.token_class", tokens.rows)?,
            tokens,
            stresses,
            durations: Durations {
                convs: [conv(1, width)?, conv(2, PREDICTOR)?],
                out: map("dur.out", 2, PREDICTOR)?,
            },
            place: map("frame_pos", width, 3)?,
            prosody: stack("a.gen.prosody.", PROSODY_BLOCKS)?,
            prosody_out: map("prosody_head", 3, width)?,
            prosody_in: map("prosody_proj", width, 3)?,
            acoustic: stack("a.gen.acoustic.", ACOUSTIC_BLOCKS)?,
            pulse_filter: map("voc.harmonic", PULSE_ROW, width)?,
            noise_filter: map("voc.noise", NOISE_ROW, width)?,
            letters: LetterSounds::bind(projector)?,
        })
    }

    /// The width of the text model's states.
    pub fn inputs(&self) -> usize {
        self.width
    }

    /// The samples a second.
    pub fn rate(&self) -> u32 {
        RATE as u32
    }

    /// The samples of a frame.
    pub fn samples_per_frame(&self) -> usize {
        HOP
    }

    /// The names of its voices, the default one first.
    pub fn voices(&self) -> &[String] {
        &self.voices
    }

    /// The tokens it knows.
    pub fn vocab(&self) -> usize {
        self.classes.len()
    }

    /// Whether `token` is a sound, and not a pause or a mark.
    pub fn is_sound(&self, token: u32) -> bool {
        let class = self.classes.get(token as usize);
        class.is_some_and(|&class| class > SOUND)
    }

    /// The sounds of a word that no dictionary has, in the CMU dictionary's
    /// notation. `None` where the file has no network for that, or the word
    /// no letters.
    pub fn sounds(&self, word: &str) -> Option<String> {
        self.letters.as_ref()?.sounds(word)
    }

    /// The row of the voice `name`: what the text model reads, then what is
    /// added to every frame.
    pub fn voice(&self, projector: &Projector, name: &str) -> Result<Vec<f32>> {
        projector.vector(&format!("voice.{name}"), 2 * self.width)
    }

    /// What the text model reads for `tokens`, each with its stress (1 for
    /// primary, 2 for secondary), in `voice`: a row for each.
    pub fn rows(&self, projector: &Projector, tokens: &[(u32, u8)], voice: &[f32]) -> Vec<f32> {
        let map = projector.gguf().mapping();
        let mut rows = vec![0.0; tokens.len() * self.width];
        let mut stressed = vec![0.0; self.width];
        for (row, &(token, stress)) in rows.chunks_exact_mut(self.width).zip(tokens) {
            read_row(map, &self.tokens, token as usize, row);
            read_row(map, &self.stresses, usize::from(stress), &mut stressed);
            vit::add(row, &stressed);
            vit::add(row, &voice[..self.width]);
        }
        rows
    }

    /// How many frames each of `tokens` lasts, whose states the text model
    /// made, at `speed` times the pace of the voice. A sound lasts one at
    /// least. A pause has none unless the network says that there is one.
    pub fn frames(
        &self,
        projector: &Projector,
        tokens: &[(u32, u8)],
        states: &[f32],
        speed: f32,
    ) -> Vec<usize> {
        let mut x = states.to_vec();
        for (conv, norm) in &self.durations.convs {
            x = conv.apply(projector, &x, Walk::same(conv.taps(), 1));
            x.iter_mut().for_each(|value| *value = gelu_exact(*value));
            let mut normalized = vec![0.0; x.len()];
            vit::layer_norm_rows(projector, &x, norm, EPS, &mut normalized);
            x = normalized;
        }
        let mut out = vec![0.0; tokens.len() * 2];
        let targets = &mut [(&self.durations.out, &mut out[..])];
        vit::multiply(projector, &x, PREDICTOR, targets);
        let lasting = tokens.iter().zip(out.chunks_exact(2));
        lasting
            .map(|(&(token, _), out)| {
                let long = out[0].clamp(0.0, LONGEST.ln_1p()).exp_m1();
                let frames = (f64::from(long) / f64::from(speed)).round_ties_even();
                match self.is_sound(token) || out[1] > 0.0 {
                    true => frames.max(1.0) as usize,
                    false => 0,
                }
            })
            .collect()
    }

    /// The wave of `tokens`, whose states the text model made and which last
    /// `frames` each, in `voice`: 256 samples a frame, for
    /// [`MAX_FRAMES`] at most. `rng` draws the noise.
    pub fn wave(
        &self,
        projector: &Projector,
        tokens: &[(u32, u8)],
        states: &[f32],
        frames: &[usize],
        voice: &[f32],
        rng: &mut Mt19937,
    ) -> Result<Vec<f32>> {
        let count: usize = frames.iter().sum();
        if count == 0 || count > MAX_FRAMES {
            return Err(Error::invalid(format!(
                "tiny-voca speaks 1 to {MAX_FRAMES} frames at once, not {count}"
            )));
        }
        let width = self.width;
        // Where each frame is in its phoneme, from its start and its end,
        // and how long that is.
        let mut places = Vec::with_capacity(count * 3);
        for &frames in frames {
            let long = frames as f32;
            for frame in 0..frames {
                let place = (frame as f32 + 0.5) / long;
                places.extend([place, 1.0 - place, long.ln_1p() / 4.0]);
            }
        }
        let mut x = vec![0.0; count * width];
        vit::multiply(projector, &places, 3, &mut [(&self.place, &mut x)]);
        let mut rows = x.chunks_exact_mut(width);
        for (state, &frames) in states.chunks_exact(width).zip(frames) {
            for row in rows.by_ref().take(frames) {
                vit::add(row, state);
                vit::add(row, &voice[width..]);
            }
        }
        let mut hidden = self.stack(projector, &self.prosody, &x);
        let mut prosody = vec![0.0; count * 3];
        let targets = &mut [(&self.prosody_out, &mut prosody[..])];
        vit::multiply(projector, &hidden, width, targets);
        let mut pitch = Vec::with_capacity(count);
        let owners = tokens
            .iter()
            .zip(frames)
            .flat_map(|(&(token, _), &frames)| std::iter::repeat_n(token, frames));
        for (row, token) in prosody.chunks_exact_mut(3).zip(owners) {
            pitch.push((PITCH * row[0].exp()).clamp(PITCH_RANGE.0, PITCH_RANGE.1));
            // A vowel is voiced whatever the network says: its recordings
            // had creaky ones that it learned to whisper.
            let voiced = row[1] > 0.0 || self.classes[token as usize] == VOWEL;
            row[0] = row[0].clamp(-2.0, 1.5);
            row[1] = f32::from(u8::from(voiced));
            row[2] = row[2].clamp(-4.5, 3.0);
        }
        vit::multiply(projector, &prosody, 3, &mut [(&self.prosody_in, &mut x)]);
        vit::add(&mut hidden, &x);
        let hidden = self.stack(projector, &self.acoustic, &hidden);
        let mut pulse = vec![0.0; count * PULSE_ROW];
        let mut noise = vec![0.0; count * NOISE_ROW];
        let targets = &mut [
            (&self.pulse_filter, &mut pulse[..]),
            (&self.noise_filter, &mut noise[..]),
        ];
        vit::multiply(projector, &hidden, width, targets);

        let mut normal = Normal::new(0.0, 1.0);
        let breath: Vec<f32> = (0..count * HOP).map(|_| normal.sample(rng)).collect();
        let mut wave = filtered(
            projector,
            &pulses(&pitch),
            (PULSE_WINDOW, PULSE_STEP),
            &|window, out| pulse_cepstrum(&pulse, window, out),
        );
        let breath = filtered(
            projector,
            &breath,
            (NOISE_WINDOW, NOISE_STEP),
            &|window, out| noise_cepstrum(&noise, window, out),
        );
        vit::add(&mut wave, &breath);
        Ok(wave)
    }

    /// What `stack` makes of `rows`.
    fn stack(&self, projector: &Projector, stack: &Stack, rows: &[f32]) -> Vec<f32> {
        let map = projector.gguf().mapping();
        stack.read(projector.kernels(), projector.pool(), map, rows)
    }
}

/// How much of coefficient `index` of a cepstrum the network's number is:
/// the first is the gain, which needs range, and later ones fade.
fn lifter(index: usize) -> f32 {
    match index {
        0 => 2.0,
        _ => 1.0 / (1.0 + index as f32 / 4.0),
    }
}

/// The cepstrum of the pulses' filter in window `at`, from the rows of the
/// frames. The second window of a frame is halfway to the next frame. The
/// windows past the end are the last one again.
fn pulse_cepstrum(rows: &[f32], at: usize, out: &mut [f32]) {
    const WINDOWS: usize = HOP / PULSE_STEP;
    let frames = rows.len() / PULSE_ROW;
    let at = at.min(WINDOWS * frames - 1);
    let row = |frame: usize| &rows[frame * PULSE_ROW..][..PULSE_ROW];
    let here = row(at / WINDOWS);
    let next = row(((at + 1) / WINDOWS).min(frames - 1));
    let mean = |index: usize| 0.5 * (here[index] + next[index]);
    for (index, out) in out[..AFTER].iter_mut().enumerate() {
        *out = mean(index) * lifter(index);
    }
    out[0] += here[AFTER + BEFORE + at % WINDOWS];
    // What comes before a pulse is at the end, the nearest last.
    for (index, out) in out.iter_mut().rev().take(BEFORE).enumerate() {
        *out = mean(AFTER + index) * lifter(index + 1);
    }
}

/// The cepstrum of the noise's filter in window `at`: one shape a frame,
/// with a gain for each window, which keeps consonants sharp.
fn noise_cepstrum(rows: &[f32], at: usize, out: &mut [f32]) {
    const WINDOWS: usize = HOP / NOISE_STEP;
    let frames = rows.len() / NOISE_ROW;
    let at = at.min(WINDOWS * frames - 1);
    let row = &rows[at / WINDOWS * NOISE_ROW..][..NOISE_ROW];
    for (index, (out, value)) in out.iter_mut().zip(&row[..NOISE_AFTER]).enumerate() {
        *out = value * lifter(index);
    }
    out[0] += row[NOISE_AFTER + at % WINDOWS];
}

/// A train of pulses at `pitch`, a value in Hz for each frame that holds at
/// its start: the sum of the cosines of every harmonic below the highest,
/// with a power of one. The pitch glides from frame to frame on a scale of
/// logarithms, and the last harmonic fades in and out as it moves.
fn pulses(pitch: &[f32]) -> Vec<f32> {
    let logs: Vec<f64> = pitch
        .iter()
        .map(|&hz| f64::from(hz).max(1.0).ln())
        .collect();
    let mut out = Vec::with_capacity(pitch.len() * HOP);
    // The turns of the first harmonic so far.
    let mut turns = 0.0f64;
    for (frame, &from) in logs.iter().enumerate() {
        let to = logs.get(frame + 1).copied().unwrap_or(from);
        for sample in 0..HOP {
            let at = sample as f64 / HOP as f64;
            let hz = (from * (1.0 - at) + to * at).exp();
            turns += hz / RATE;
            let theta = (TAU * turns) % TAU;
            let harmonics = (HIGHEST * RATE / hz).max(1.0);
            let whole = harmonics.floor();
            // The sum of cos(k theta) for k up to `whole` has this form.
            let below = 2.0 * (theta / 2.0).sin();
            let sum = match below.abs() < 1e-7 {
                true => whole,
                false => ((whole + 0.5) * theta).sin() / below - 0.5,
            };
            let value = sum + (harmonics - whole) * ((whole + 1.0) * theta).cos();
            out.push((value * (2.0 / harmonics).sqrt()) as f32);
        }
    }
    out
}

/// `source` through a filter that changes from window to window, each `size`
/// samples and `step` after the one before: the spectrum of the window under
/// a Hann window, times the filter's, and back, where the windows are added
/// up (`torch.stft` and `torch.istft`, centered, with zeros around).
/// `cepstrum` writes the cepstrum of each window's filter over zeros. The
/// windows are computed in parallel, some at a time.
fn filtered(
    projector: &Projector,
    source: &[f32],
    (size, step): (usize, usize),
    cepstrum: &(dyn Fn(usize, &mut [f32]) + Sync),
) -> Vec<f32> {
    let half = size / 2;
    let hann: Vec<f32> = (0..size)
        .map(|i| (0.5 - 0.5 * (TAU * i as f64 / size as f64).cos()) as f32)
        .collect();
    // The model's code puts half a window of zeros after the source, and
    // the transform another half at both ends.
    let mut padded = vec![0.0f32; source.len() + 3 * half];
    padded[half..half + source.len()].copy_from_slice(source);
    let windows = 1 + (source.len() + half) / step;
    let fft = RealFft::new(size);
    let (mut sum, mut weight) = (vec![0.0f32; padded.len()], vec![0.0f32; padded.len()]);
    let mut shaped = vec![0.0f32; WINDOWS.min(windows) * size];
    for first in (0..windows).step_by(WINDOWS) {
        let count = WINDOWS.min(windows - first);
        let out = SharedOut(shaped.as_mut_ptr());
        projector.pool().ranges(count, 8, &|range| {
            let mut samples = vec![0.0f32; size];
            let mut spectrum = vec![Complex::default(); half + 1];
            let mut filter = vec![Complex::default(); half + 1];
            for index in range {
                let window = first + index;
                samples.fill(0.0);
                cepstrum(window, &mut samples);
                fft.forward(&samples, &mut filter);
                let part = &padded[window * step..][..size];
                for ((sample, part), weight) in samples.iter_mut().zip(part).zip(&hann) {
                    *sample = part * weight;
                }
                fft.forward(&samples, &mut spectrum);
                for (value, filter) in spectrum.iter_mut().zip(&filter) {
                    let gain = filter.re.clamp(-14.0, 6.0).exp();
                    let (sin, cos) = filter.im.sin_cos();
                    *value = value.times(Complex::new(gain * cos, gain * sin));
                }
                // SAFETY: each window is written by one thread, inside
                // `shaped`.
                fft.inverse(&spectrum, unsafe { out.slice(index * size, size) });
            }
        });
        for (index, shaped) in shaped.chunks_exact(size).take(count).enumerate() {
            let at = (first + index) * step;
            let place = sum[at..].iter_mut().zip(&mut weight[at..]);
            for ((value, hann), (sum, weight)) in shaped.iter().zip(&hann).zip(place) {
                *sum += value * hann;
                *weight += hann * hann;
            }
        }
    }
    let parts = sum[half..].iter().zip(&weight[half..]);
    parts
        .take(source.len())
        .map(|(sum, weight)| sum / weight)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::testing::Rng;

    #[test]
    fn pulses_are_the_sum_of_their_harmonics() {
        // 4 frames whose pitch moves, so that harmonics come and go.
        let pitch = [310.0f32, 290.0, 450.0, 80.0];
        let got = pulses(&pitch);
        assert_eq!(got.len(), 4 * HOP);
        let mut phase = 0.0f64;
        for (sample, &got) in got.iter().enumerate() {
            let at = sample as f64 / HOP as f64;
            let frame = at as usize;
            let next = (frame + 1).min(3);
            let part = at - frame as f64;
            let hz = f64::from(pitch[frame]).powf(1.0 - part) * f64::from(pitch[next]).powf(part);
            phase += hz / RATE;
            let count = HIGHEST * RATE / hz;
            let mut sum = 0.0;
            for harmonic in 1..=count as usize + 1 {
                let part = (count - (harmonic - 1) as f64).min(1.0);
                sum += part * (TAU * harmonic as f64 * phase).cos();
            }
            let want = sum * (2.0 / count).sqrt();
            assert!(
                (f64::from(got) - want).abs() < 1e-5,
                "{sample}: {got}, not {want}"
            );
        }
    }

    #[test]
    fn a_cepstrum_makes_the_filter_of_its_exponential() {
        // The filter of the cepstrum 0, c at 1 and d at -1 is
        // exp(c z^-1) exp(d z), whose taps are c^k / k! after and d^k / k!
        // before, one through the other. A window shifted by a tap covers
        // less of itself, and Hann windows a quarter apart weigh the tap by
        // (2 + cos(2 pi tap / size)) / 3.
        let mut file = Builder::new();
        file.string("general.architecture", "clip");
        file.bool("clip.has_gen_audio_encoder", true);
        file.string("clip.gen.audio.projector_type", "tiny_voca");
        let file = Gguf::from_bytes(file.build()).unwrap();
        let projector = Projector::from_gguf(file, 2).unwrap();
        let (c, d, gain) = (0.7f32, -0.4f32, 0.3f32);
        let mut source = vec![0.0f32; 900];
        source[400] = 1.0;
        source[100] = -2.0;
        let got = filtered(&projector, &source, (64, 16), &|_, out| {
            out[0] = gain;
            out[1] = c;
            out[63] = d;
        });
        let power = |base: f32, k: usize| -> f64 {
            (1..=k).fold(1.0, |value, i| value * f64::from(base) / i as f64)
        };
        let tap = |offset: isize| -> f64 {
            let taps = (0..20usize).filter_map(|before| {
                let after = usize::try_from(offset + before as isize).ok()?;
                Some(power(c, after) * power(d, before))
            });
            let covered = (2.0 + (TAU * offset as f64 / 64.0).cos()) / 3.0;
            taps.sum::<f64>() * f64::from(gain).exp() * covered
        };
        assert_eq!(got.len(), source.len());
        for (sample, &got) in got.iter().enumerate() {
            let want = tap(sample as isize - 400) - 2.0 * tap(sample as isize - 100);
            assert!(
                (f64::from(got) - want).abs() < 1e-5,
                "{sample}: {got}, not {want}"
            );
        }
    }

    #[test]
    fn windows_take_the_filters_of_their_frames() {
        let frames = 3;
        let rows = Rng(4).floats(frames * PULSE_ROW, -1.0, 1.0);
        let at = |frame: usize, index: usize| rows[frame * PULSE_ROW + index];
        let mut out = vec![0.0f32; PULSE_WINDOW];
        // A frame's second window is halfway to the next, the last frame's
        // and those past the end are its own.
        for (window, here, next, gain) in [(2, 1, 1, 0), (3, 1, 2, 1), (5, 2, 2, 1), (8, 2, 2, 1)] {
            out.fill(0.0);
            pulse_cepstrum(&rows, window, &mut out);
            let mean = |index: usize| (at(here, index) + at(next, index)) / 2.0;
            let gain = at(here, AFTER + BEFORE + gain);
            assert!((out[0] - (2.0 * mean(0) + gain)).abs() < 1e-6);
            assert!((out[4] - mean(4) / 2.0).abs() < 1e-6);
            assert!((out[PULSE_WINDOW - 4] - mean(AFTER + 3) / 2.0).abs() < 1e-6);
            assert!(out[AFTER..PULSE_WINDOW - BEFORE].iter().all(|&v| v == 0.0));
        }
        let rows = Rng(5).floats(2 * NOISE_ROW, -1.0, 1.0);
        let mut out = vec![0.0f32; NOISE_WINDOW];
        noise_cepstrum(&rows, 6, &mut out);
        let row = &rows[NOISE_ROW..];
        assert!((out[0] - (2.0 * row[0] + row[NOISE_AFTER + 2])).abs() < 1e-6);
        assert!((out[8] - row[8] / 3.0).abs() < 1e-6);
        assert!(out[NOISE_AFTER..].iter().all(|&v| v == 0.0));
    }
}
