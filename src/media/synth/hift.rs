//! HiFT, the vocoder of Chatterbox's synthesizer: mel frames to a wave at
//! 24 kHz, 480 samples a frame. It is HiFi-GAN with a source of sines
//! (HiFTNet: Neural Source Filter and ISTFTNet), as CosyVoice and Resemble
//! AI's `s3gen/hifigan.py` have it.
//!
//! ```text
//! f0     = |linear(elu(conv(... elu(conv(mel)))))|       5 convolutions, Hz
//! source = tanh(linear(sines of f0 and 8 overtones + noise))   per sample
//! s      = stft(source)                                   16 points, 4 apart
//! x      = conv(mel)
//! x      = mean(resblocks(up(lrelu(x)) + resblock(conv(s))))   3 times: x8 x5 x3
//! spec   = conv(lrelu(x))                                 9 bins: log magnitudes, phases
//! wave   = clamp(istft(min(exp(mag), 100), sin(phase)))
//! ```
//!
//! Its resblocks are those of BigVGAN, with Snake: `x + sin^2(a x) / a`.
//! The source draws noise, which comes from llama.cpp's generator
//! (`random.rs`) in llama.cpp's order, so that a seed makes the sound it
//! makes. The arithmetic of the source and of its transform follows
//! llama.cpp's too, in double precision where it is.
//!
//! Two small things follow Resemble AI's code where llama.cpp departs from
//! it: Snake divides by `a + 1e-9`, which llama.cpp leaves out, and the wave
//! keeps all `480 * frames` samples, where llama.cpp cuts the last 8.

use super::super::{Projector, SharedOut};
use super::conv::{Conv, ConvTranspose, Walk};
use super::random::{Mt19937, Normal, uniform_f64};
use crate::audio::fft::Complex;
use crate::audio::istft::{Istft, Padding};
use crate::error::{Error, Result};
use crate::model::Linear;

/// The tensors of the vocoder, under `a.gen.hift.`.
const PREFIX: &str = "a.gen.hift";

/// The samples a second of the wave.
pub(crate) const RATE: u32 = 24_000;

/// The points of the transforms of the source and of the wave, and the
/// samples between them: `istft_params` of HiFTGenerator.
const N_FFT: usize = 16;
const HOP: usize = 4;
const BINS: usize = N_FFT / 2 + 1;

/// The sines of the source: the pitch and its overtones, as many as the
/// source's linear map reads (`nb_harmonics + 1`).
const HARMONICS: usize = 9;

/// The source's settings: the amplitude of its sines, the deviation of the
/// noise of voiced samples, and the pitch above which a sample is voiced
/// (`nsf_alpha`, `nsf_sigma` and `nsf_voiced_threshold`).
const SINE_AMP: f32 = 0.1;
const NOISE_STD: f32 = 0.003;
const VOICED: f32 = 10.0;

/// The dilations of the units of every resblock.
const DILATIONS: [usize; 3] = [1, 3, 5];

/// The highest the wave goes, either way (`audio_limit`).
const LIMIT: f32 = 0.99;

/// A unit of a resblock: Snake, a dilated convolution, Snake, and a plain
/// one, added to what it read.
struct Unit {
    alpha1: Vec<f32>,
    conv1: Conv,
    dilation: usize,
    alpha2: Vec<f32>,
    conv2: Conv,
}

/// A stage of the network: it makes more rows of fewer channels, and adds
/// the source's transform, read at its rate.
struct Stage {
    up: ConvTranspose,
    source: Conv,
    source_walk: Walk,
    source_units: Vec<Unit>,
    /// Three resblocks of kernels of different sizes, whose outputs are
    /// averaged.
    resblocks: Vec<Vec<Unit>>,
}

/// Chatterbox's vocoder, bound to the weights of its file.
pub(crate) struct Hift {
    /// The predictor of pitch: its convolutions and its last map.
    f0: Vec<Conv>,
    f0_classifier: Linear,
    /// The source's linear map from its sines to one value, and its bias.
    source_weights: Vec<f32>,
    source_bias: f32,
    pre: Conv,
    stages: Vec<Stage>,
    post: Conv,
    /// The samples of the wave for each mel frame: the stages' strides
    /// times the hop of the transform.
    upsample: usize,
    istft: Istft,
}

impl Hift {
    /// Binds the vocoder of `projector`, whose mel frames have `mels` bands.
    /// The shape of each part comes from its tensors.
    pub(crate) fn bind(projector: &Projector, mels: usize) -> Result<Hift> {
        let file = projector.gguf();
        let name = |part: &str| format!("{PREFIX}.{part}");
        let has = |part: &str| file.tensor(&name(part)).is_some();
        let dims = |part: &str| -> Result<Vec<usize>> {
            let full = name(part);
            let tensor = file
                .tensor(&full)
                .ok_or_else(|| Error::format(format!("missing tensor: {full}")))?;
            Ok(tensor.dims.clone())
        };
        let pre_dims = dims("conv_pre.weight")?;
        let base = pre_dims.get(2).copied().unwrap_or(0);
        let mut f0 = Vec::new();
        let mut channels = mels;
        for index in (0..).step_by(2) {
            let part = format!("f0_predictor.condnet.{index}");
            if !has(&format!("{part}.weight")) {
                break;
            }
            let outputs = dims(&format!("{part}.weight"))?
                .get(2)
                .copied()
                .unwrap_or(0);
            f0.push(Conv::bind(projector, &name(&part), channels, outputs)?);
            channels = outputs;
        }
        if f0.is_empty() {
            return Err(Error::format(
                "Chatterbox's vocoder has no predictor of pitch",
            ));
        }
        let f0_classifier = projector.linear(&name("f0_predictor.classifier"), 1, channels)?;
        let source_weights = projector.vector(&name("m_source.l_linear.weight"), HARMONICS)?;
        let source_bias = projector.vector(&name("m_source.l_linear.bias"), 1)?[0];
        let unit = |prefix: &str, index: usize, channels: usize| -> Result<Unit> {
            let part = |what: &str| name(&format!("{prefix}.{what}"));
            Ok(Unit {
                alpha1: projector
                    .vector(&part(&format!("activations1.{index}.alpha")), channels)?,
                conv1: Conv::bind(
                    projector,
                    &part(&format!("convs1.{index}")),
                    channels,
                    channels,
                )?,
                dilation: DILATIONS[index % DILATIONS.len()],
                alpha2: projector
                    .vector(&part(&format!("activations2.{index}.alpha")), channels)?,
                conv2: Conv::bind(
                    projector,
                    &part(&format!("convs2.{index}")),
                    channels,
                    channels,
                )?,
            })
        };
        let resblock = |prefix: &str, channels: usize| -> Result<Vec<Unit>> {
            let count = (0..)
                .take_while(|i| has(&format!("{prefix}.convs1.{i}.weight")))
                .count();
            if count == 0 {
                return Err(Error::format(format!(
                    "missing tensor: {}",
                    name(&format!("{prefix}.convs1.0.weight"))
                )));
            }
            (0..count).map(|i| unit(prefix, i, channels)).collect()
        };
        let post_dims = dims("conv_post.weight")?;
        if post_dims.get(2) != Some(&(N_FFT + 2)) {
            return Err(Error::format(format!(
                "Chatterbox's vocoder ends in {post_dims:?}, not {} values a frame",
                N_FFT + 2
            )));
        }
        let mut stages = Vec::new();
        let mut channels = base;
        let mut upsample = HOP;
        for index in 0.. {
            let up_name = format!("ups.{index}");
            if !has(&format!("{up_name}.weight")) {
                break;
            }
            let up_dims = dims(&format!("{up_name}.weight"))?;
            let (taps, outputs) = (up_dims[0], up_dims.get(1).copied().unwrap_or(0));
            // HiFTGenerator's ConvTranspose1d(k, u, padding=(k - u) // 2),
            // with kernels twice its strides.
            let stride = taps / 2;
            let up = ConvTranspose::bind(
                projector,
                &name(&up_name),
                channels,
                outputs,
                stride,
                (taps - stride) / 2,
            )?;
            let source_name = format!("source_downs.{index}");
            let source_taps = dims(&format!("{source_name}.weight"))?[0];
            // Conv1d(n_fft + 2, ch, u * 2, u, padding=u // 2), or one tap.
            let source_stride = if source_taps > 1 { source_taps / 2 } else { 1 };
            let source_pad = if source_taps > 1 {
                source_stride / 2
            } else {
                0
            };
            let source = Conv::bind(projector, &name(&source_name), N_FFT + 2, outputs)?;
            let resblocks = (0..3)
                .map(|j| resblock(&format!("resblocks.{}", 3 * index + j), outputs))
                .collect::<Result<_>>()?;
            stages.push(Stage {
                up,
                source,
                source_walk: Walk {
                    stride: source_stride,
                    dilation: 1,
                    left: source_pad,
                    right: source_pad,
                },
                source_units: resblock(&format!("source_resblocks.{index}"), outputs)?,
                resblocks,
            });
            upsample *= stride;
            channels = outputs;
        }
        if stages.is_empty() {
            return Err(Error::format("Chatterbox's vocoder has no stages"));
        }
        Ok(Hift {
            f0,
            f0_classifier,
            source_weights,
            source_bias,
            pre: Conv::bind(projector, &name("conv_pre"), mels, base)?,
            stages,
            post: Conv::bind(projector, &name("conv_post"), channels, N_FFT + 2)?,
            upsample,
            istft: Istft::new(N_FFT, HOP),
        })
    }

    /// The samples of the wave for each mel frame: 480.
    pub(crate) fn samples_per_frame(&self) -> usize {
        self.upsample
    }

    /// The wave of `mel`, frames of the bands it was bound for, with the
    /// noise of its source drawn from `rng`: 480 samples a frame, between
    /// -0.99 and 0.99.
    pub(crate) fn wave(&self, projector: &Projector, mel: &[f32], rng: &mut Mt19937) -> Vec<f32> {
        let f0 = self.pitch(projector, mel);
        let source = self.source(&f0, rng);
        let spectra = self.spectra(projector, mel, &stft(&source));
        let mut wave = self.istft.wave(&spectra, Padding::Center);
        wave.iter_mut().for_each(|v| *v = v.clamp(-LIMIT, LIMIT));
        wave
    }

    /// The pitch of each frame, in Hz: `ConvRNNF0Predictor`, convolutions of
    /// three taps with ELU, and the absolute value of a linear map.
    pub(crate) fn pitch(&self, projector: &Projector, mel: &[f32]) -> Vec<f32> {
        let mut x = mel.to_vec();
        for conv in &self.f0 {
            x = conv.apply(projector, &x, Walk::same(conv.taps(), 1));
            map(projector, &mut x, |v| if v > 0.0 { v } else { v.exp_m1() });
        }
        let rows = x.len() / self.f0_classifier.matrix.cols;
        let mut f0 = vec![0.0; rows];
        super::super::vit::multiply(
            projector,
            &x,
            self.f0_classifier.matrix.cols,
            &mut [(&self.f0_classifier, &mut f0)],
        );
        f0.iter_mut().for_each(|v| *v = v.abs());
        f0
    }

    /// The source, a sample for each of the wave, from the pitch of each
    /// frame (`SourceModuleHnNSF`): sines of the pitch and its overtones,
    /// each from a phase of its own, zero where unvoiced, with noise added,
    /// mixed by a linear map and `tanh`.
    ///
    /// It draws as llama.cpp does: the phases of the overtones from a
    /// uniform distribution of doubles, then a normal value for each sine of
    /// each sample, from one distribution. The phases add up in double
    /// precision, kept below one.
    pub(crate) fn source(&self, f0: &[f32], rng: &mut Mt19937) -> Vec<f32> {
        let per_frame = self.upsample;
        let rate = f64::from(RATE);
        let mut phase = [0.0f64; HARMONICS];
        for phase in phase.iter_mut().skip(1) {
            *phase = uniform_f64(rng, -std::f64::consts::PI, std::f64::consts::PI);
        }
        let mut normal = Normal::new(0.0, 1.0);
        let mut cycles = [0.0f64; HARMONICS];
        let mut source = Vec::with_capacity(f0.len() * per_frame);
        for &f in f0 {
            let voiced: f32 = if f > VOICED { 1.0 } else { 0.0 };
            let noise = voiced * NOISE_STD + (1.0 - voiced) * SINE_AMP / 3.0;
            for _ in 0..per_frame {
                let mut merged = self.source_bias;
                for (h, cycle) in cycles.iter_mut().enumerate() {
                    *cycle += f64::from(f) * (h + 1) as f64 / rate;
                    *cycle -= cycle.floor();
                    let angle = 2.0 * std::f64::consts::PI * *cycle + phase[h];
                    let sine = SINE_AMP * angle.sin() as f32;
                    let sine = sine * voiced + noise * normal.sample(rng);
                    merged += self.source_weights[h] * sine;
                }
                source.push(merged.tanh());
            }
        }
        source
    }

    /// The network: the mel frames and the transform of the source to a
    /// spectrum of each frame of the wave.
    fn spectra(&self, projector: &Projector, mel: &[f32], stft: &[f32]) -> Vec<Complex> {
        let mut x = self
            .pre
            .apply(projector, mel, Walk::same(self.pre.taps(), 1));
        for (index, stage) in self.stages.iter().enumerate() {
            map(projector, &mut x, |v| if v > 0.0 { v } else { 0.1 * v });
            x = stage.up.apply(projector, &x);
            let channels = stage.up.outputs();
            if index + 1 == self.stages.len() {
                // ReflectionPad1d((1, 0)): the second row again, before the
                // first.
                let second = x[channels..2 * channels].to_vec();
                x.splice(0..0, second);
            }
            let mut s = stage.source.apply(projector, stft, stage.source_walk);
            s = resblock(projector, &stage.source_units, s);
            // The lengths agree for frames of any number. If they did not,
            // the shorter would be kept, as llama.cpp does.
            let rows = (x.len() / channels).min(s.len() / channels);
            x.truncate(rows * channels);
            x.iter_mut().zip(&s).for_each(|(x, s)| *x += s);
            let mut sum = resblock(projector, &stage.resblocks[0], x.clone());
            for units in &stage.resblocks[1..] {
                let more = resblock(projector, units, x.clone());
                sum.iter_mut().zip(&more).for_each(|(a, b)| *a += b);
            }
            let count = stage.resblocks.len() as f32;
            map(projector, &mut sum, |v| v / count);
            x = sum;
        }
        map(projector, &mut x, |v| if v > 0.0 { v } else { 0.01 * v });
        let frames = self
            .post
            .apply(projector, &x, Walk::same(self.post.taps(), 1));
        frames
            .chunks_exact(N_FFT + 2)
            .flat_map(|frame| {
                let (logs, phases) = frame.split_at(BINS);
                logs.iter().zip(phases).map(|(&log, &phase)| {
                    // At most 100, as HiFTGenerator clips it. The phase is
                    // the sine of what the network made.
                    let magnitude = log.exp().min(100.0);
                    let phase = phase.sin();
                    Complex::new(magnitude * phase.cos(), magnitude * phase.sin())
                })
            })
            .collect()
    }
}

/// A resblock: its units one after another, each added to what it read.
fn resblock(projector: &Projector, units: &[Unit], mut x: Vec<f32>) -> Vec<f32> {
    for unit in units {
        let mut t = x.clone();
        snake(projector, &mut t, &unit.alpha1);
        t = unit
            .conv1
            .apply(projector, &t, Walk::same(unit.conv1.taps(), unit.dilation));
        snake(projector, &mut t, &unit.alpha2);
        t = unit
            .conv2
            .apply(projector, &t, Walk::same(unit.conv2.taps(), 1));
        x.iter_mut().zip(&t).for_each(|(x, t)| *x += t);
    }
    x
}

/// Snake on rows of `alpha.len()` channels: `x + sin^2(a x) / (a + 1e-9)`,
/// as `Snake` computes it in floats.
fn snake(projector: &Projector, x: &mut [f32], alpha: &[f32]) {
    let channels = alpha.len();
    let inverse: Vec<f32> = alpha.iter().map(|&a| 1.0 / (a + 1e-9)).collect();
    let len = x.len();
    let shared = SharedOut(x.as_mut_ptr());
    let rows = len / channels;
    projector.pool().ranges(rows, 256, &|range| {
        // SAFETY: the ranges of rows are disjoint and lie inside `x`.
        let values = unsafe { shared.slice(range.start * channels, range.len() * channels) };
        for row in values.chunks_exact_mut(channels) {
            for ((v, &a), &inverse) in row.iter_mut().zip(alpha).zip(&inverse) {
                let s = (*v * a).sin();
                *v += inverse * (s * s);
            }
        }
    });
}

/// `f` on every value of `x`, on the projector's threads.
fn map(projector: &Projector, x: &mut [f32], f: impl Fn(f32) -> f32 + Sync) {
    let len = x.len();
    let shared = SharedOut(x.as_mut_ptr());
    projector.pool().ranges(len, 64 * 1024, &|range| {
        // SAFETY: the ranges are disjoint and lie inside `x`.
        let values = unsafe { shared.slice(range.start, range.len()) };
        values.iter_mut().for_each(|v| *v = f(*v));
    });
}

/// The short-time transform of the source, as `torch.stft(center=True)`
/// makes it: frames of 16 samples, 4 apart, the source mirrored at both
/// ends, under a periodic Hann window. A row of 18 for each frame: the
/// real parts of its 9 bins, then their imaginary parts. llama.cpp's sums,
/// in double precision over a window of floats.
fn stft(source: &[f32]) -> Vec<f32> {
    let n = source.len() as isize;
    let window: Vec<f32> = (0..N_FFT)
        .map(|i| 0.5 - 0.5 * (2.0f32 * std::f32::consts::PI * i as f32 / N_FFT as f32).cos())
        .collect();
    let mut angles = [[(0.0f64, 0.0f64); N_FFT]; BINS];
    for (k, row) in angles.iter_mut().enumerate() {
        for (i, angle) in row.iter_mut().enumerate() {
            let a = 2.0 * std::f64::consts::PI * (k * i) as f64 / N_FFT as f64;
            *angle = (a.cos(), a.sin());
        }
    }
    let frames = source.len() / HOP + 1;
    let mut out = vec![0.0f32; frames * 2 * BINS];
    for (frame, row) in out.chunks_exact_mut(2 * BINS).enumerate() {
        let start = (frame * HOP) as isize - (N_FFT / 2) as isize;
        let mut values = [0.0f64; N_FFT];
        for (i, value) in values.iter_mut().enumerate() {
            let mut at = start + i as isize;
            if at < 0 {
                at = -at;
            }
            if at >= n {
                at = 2 * (n - 1) - at;
            }
            let at = at.clamp(0, (n - 1).max(0)) as usize;
            *value = f64::from(source[at]) * f64::from(window[i]);
        }
        for k in 0..BINS {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (value, (cos, sin)) in values.iter().zip(&angles[k]) {
                re += value * cos;
                im -= value * sin;
            }
            row[k] = re as f32;
            row[BINS + k] = im as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The transform against the definition, from one end to the other:
    /// what the mirrored ends hold, and a sine's energy in its bin.
    #[test]
    fn the_transform_is_torchs() {
        let source: Vec<f32> = (0..40)
            .map(|i| (i as f32 * 0.7).sin() * 0.5 + 0.1)
            .collect();
        let got = stft(&source);
        assert_eq!(got.len(), (40 / HOP + 1) * 2 * BINS);
        for frame in 0..40 / HOP + 1 {
            for k in 0..BINS {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for i in 0..N_FFT {
                    let at = (frame * HOP + i) as isize - 8;
                    let at = if at < 0 {
                        -at
                    } else if at >= 40 {
                        78 - at
                    } else {
                        at
                    };
                    let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / 16.0).cos();
                    let a = 2.0 * std::f64::consts::PI * (k * i) as f64 / 16.0;
                    re += f64::from(source[at as usize]) * w * a.cos();
                    im -= f64::from(source[at as usize]) * w * a.sin();
                }
                let row = &got[frame * 2 * BINS..];
                assert!((f64::from(row[k]) - re).abs() < 1e-5, "{frame} {k}");
                assert!((f64::from(row[BINS + k]) - im).abs() < 1e-5, "{frame} {k}");
            }
        }
    }
}
