//! Qwen3-TTS's encoder of speakers (`qwen3tts_spkenc`): an ECAPA-TDNN that
//! makes one row of a voice, which Qwen3-TTS's talker reads to speak in it.
//! llama.cpp ports it in `tools/mtmd/models/qwen3tts-spkenc.cpp`.
//!
//! The sound, at 24 kHz, becomes a log-mel spectrogram as the model's
//! `mel_spectrogram` makes it: padded by reflection, 384 samples each side,
//! frames of 1,024 samples 256 apart under a periodic Hann window, the
//! magnitudes summed into 128 bands of Slaney's scale, natural logs of them
//! floored at 1e-5. Then, every convolution padded by reflection to keep the
//! frames:
//!
//! ```text
//! x = relu(conv5(mel))                               512 channels
//! x += se(relu(tdnn2(res2net(relu(tdnn1(x))))))      three blocks, the taps
//!                                                    2, 3 and 4 apart
//! x = relu(conv1(the three blocks' outputs))         1,536 channels
//! a = softmax over time(conv1(tanh(relu(conv1([x, mean, std])))))
//! y = fc([sum of a x, the deviation under a])        2,048 values
//! ```
//!
//! Res2Net cuts its channels into eight groups: the first passes, and each
//! other goes through a dilated convolution of three with what the group
//! before it made added. The squeeze and excitation (`se`) scales each
//! channel by a gate made of its mean over time.
//!
//! The model adds 1e-9 to the squared magnitudes before the root, which
//! llama.cpp leaves out and so does this: a band whose sum is so small is
//! below the floor anyway. Its standard deviations are floored at 1e-12
//! before the root, as here, where llama.cpp adds 1e-12.

use super::super::Projector;
use super::super::vit;
use crate::audio::mel::{MagnitudeMel, Scale, mel_filters};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::model::Linear;

/// The rate it hears at.
pub const SAMPLE_RATE: u32 = 24_000;

/// The frames of the spectrogram: samples, and the step between them.
const FFT: usize = 1024;
const HOP: usize = 256;

/// The least magnitude of a band whose log is taken.
const FLOOR: f32 = 1e-5;

/// The groups of a Res2Net block, and how far apart the taps of the
/// blocks' dilated convolutions are (`enc_res2net_scale`, `enc_dilations`).
const SCALE: usize = 8;
const DILATIONS: [usize; 3] = [2, 3, 4];

/// The floor of a variance before its root.
const EPS: f64 = 1e-12;

/// A convolution over time whose output has as many frames as its input:
/// `taps` frames, `dilation` apart, around each, the frames past the ends
/// read by reflection. The kernel is a matrix of an output channel's row
/// for each input channel's taps.
struct Conv {
    map: Linear,
    taps: usize,
    dilation: usize,
    inputs: usize,
}

/// A block: a map, Res2Net's groups, a map, and the gate.
struct Block {
    tdnn1: Conv,
    groups: Vec<Conv>,
    tdnn2: Conv,
    se1: Conv,
    se2: Conv,
}

/// Qwen3-TTS's encoder of speakers, bound to the tensors of a file.
pub struct Ecapa {
    mel: MagnitudeMel,
    bands: usize,
    front: Conv,
    blocks: Vec<Block>,
    mfa: Conv,
    attention_tdnn: Conv,
    attention: Conv,
    fc: Conv,
}

impl Ecapa {
    /// Binds the encoder of a file whose encoder of sounds is
    /// `qwen3tts_spkenc`.
    pub fn bind(projector: &Projector) -> Result<Ecapa> {
        let file = projector.gguf();
        let bands = file
            .get_usize("clip.audio.num_mel_bins")
            .filter(|&bands| (1..=1024).contains(&bands))
            .ok_or_else(|| Error::format("clip.audio.num_mel_bins is missing or out of range"))?;
        let blocks = DILATIONS
            .iter()
            .enumerate()
            .map(|(i, &dilation)| {
                // The blocks are 1, 2 and 3: the front is block 0.
                let name = |part: &str| format!("a.blk.{}.{part}", i + 1);
                let groups = (0..SCALE - 1)
                    .map(|g| Conv::bind(projector, &name(&format!("res2.{g}")), dilation))
                    .collect::<Result<Vec<_>>>()?;
                Ok(Block {
                    tdnn1: Conv::bind(projector, &name("conv_pw1"), 1)?,
                    groups,
                    tdnn2: Conv::bind(projector, &name("conv_pw2"), 1)?,
                    se1: Conv::bind(projector, &name("se_conv1"), 1)?,
                    se2: Conv::bind(projector, &name("se_conv2"), 1)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let filters = mel_filters(bands, FFT, SAMPLE_RATE, Scale::Slaney, true);
        let ecapa = Ecapa {
            mel: MagnitudeMel::new(FFT, FFT, HOP, filters, FLOOR),
            bands,
            front: Conv::bind(projector, "a.conv1d.0", 1)?,
            blocks,
            mfa: Conv::bind(projector, "a.conv_out", 1)?,
            attention_tdnn: Conv::bind(projector, "a.asp_tdnn", 1)?,
            attention: Conv::bind(projector, "a.asp_attn", 1)?,
            fc: Conv::bind(projector, "mm.a.fc", 1)?,
        };
        ecapa.check()?;
        Ok(ecapa)
    }

    /// Checks that each step reads what the one before makes, so that a
    /// broken file is an error and not a wrong index.
    fn check(&self) -> Result<()> {
        let width = self.front.map.rows;
        let mut fits = self.front.inputs == self.bands && width % SCALE == 0;
        let group = width / SCALE;
        for block in &self.blocks {
            fits &= block.tdnn1.inputs == width
                && block.tdnn1.map.rows == width
                && block
                    .groups
                    .iter()
                    .all(|g| g.inputs == group && g.map.rows == group)
                && block.tdnn2.inputs == width
                && block.tdnn2.map.rows == width
                && block.se1.inputs == width
                && block.se2.inputs == block.se1.map.rows
                && block.se2.map.rows == width;
        }
        let wide = self.mfa.map.rows;
        fits &= self.mfa.inputs == width * self.blocks.len()
            && self.attention_tdnn.inputs == 3 * wide
            && self.attention.inputs == self.attention_tdnn.map.rows
            && self.attention.map.rows == wide
            && self.fc.inputs == 2 * wide;
        match fits {
            true => Ok(()),
            false => Err(Error::format(
                "the encoder of speakers does not fit together",
            )),
        }
    }

    /// The width of the row it makes, the talker's.
    pub fn width(&self) -> usize {
        self.fc.map.rows
    }

    /// The row of the voice of `sound`, which is resampled to 24 kHz first.
    pub fn embed(&self, projector: &Projector, sound: &Sound) -> Result<Vec<f32>> {
        if sound.rate == 0 {
            return Err(Error::invalid("the sound has no rate"));
        }
        let resampled;
        let samples = match sound.rate == SAMPLE_RATE {
            true => &sound.samples,
            false => {
                resampled = sound.at_rate(SAMPLE_RATE);
                &resampled.samples
            }
        };
        self.embed_samples(projector, samples)
    }

    /// The row of the voice of `samples`, at 24 kHz.
    pub fn embed_samples(&self, projector: &Projector, samples: &[f32]) -> Result<Vec<f32>> {
        let mel = self.spectrogram(samples)?;
        let frames = mel.len() / self.bands;
        // The blocks pad by reflection, which needs more frames than their
        // reach on each side.
        let reach = DILATIONS.iter().max().copied().unwrap_or(1).max(2);
        if frames <= reach {
            return Err(Error::invalid("the sound is too short to hear a voice in"));
        }
        let mut x = self.front.run(projector, &mel);
        relu(&mut x);
        let width = self.front.map.rows;
        let mut outputs = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            x = block.run(projector, &x, width);
            outputs.push(x.clone());
        }
        // The blocks' outputs side by side.
        let mut joined = vec![0.0f32; frames * width * outputs.len()];
        for (t, row) in joined.chunks_mut(width * outputs.len()).enumerate() {
            for (part, output) in row.chunks_mut(width).zip(&outputs) {
                part.copy_from_slice(&output[t * width..(t + 1) * width]);
            }
        }
        drop(outputs);
        let mut x = self.mfa.run(projector, &joined);
        relu(&mut x);
        drop(joined);
        let pooled = self.pool(projector, &x);
        let row = self.fc.run(projector, &pooled);
        Ok(row)
    }

    /// The log-mel spectrogram of `samples` as the model's `mel_spectrogram`
    /// makes it: a row of bands for each frame.
    fn spectrogram(&self, samples: &[f32]) -> Result<Vec<f32>> {
        let pad = (FFT - HOP) / 2;
        let n = samples.len();
        if n <= pad {
            return Err(Error::invalid("the sound is too short to hear a voice in"));
        }
        // Reflected at both ends, the edge itself not repeated.
        let mut padded = Vec::with_capacity(n + 2 * pad);
        padded.extend((1..=pad).rev().map(|i| samples[i]));
        padded.extend_from_slice(samples);
        padded.extend((0..pad).map(|i| samples[n - 2 - i]));
        let frames = 1 + (padded.len() - FFT) / HOP;
        let by_band = self.mel.frames(&padded, frames);
        let mut mel = vec![0.0f32; frames * self.bands];
        for (band, values) in by_band.chunks(frames).enumerate() {
            for (frame, &value) in values.iter().enumerate() {
                mel[frame * self.bands + band] = value;
            }
        }
        Ok(mel)
    }

    /// Attentive statistics pooling of the frames of `x`: each channel's
    /// mean and deviation, weighed by a softmax over time of a score that
    /// sees the frame and the channels' plain mean and deviation. The
    /// means, then the deviations.
    fn pool(&self, projector: &Projector, x: &[f32]) -> Vec<f32> {
        let c = self.mfa.map.rows;
        let frames = x.len() / c;
        let (mean, deviation) = statistics(x, c, None);
        let mut context = vec![0.0f32; frames * 3 * c];
        for (t, row) in context.chunks_mut(3 * c).enumerate() {
            row[..c].copy_from_slice(&x[t * c..(t + 1) * c]);
            row[c..2 * c].copy_from_slice(&mean);
            row[2 * c..].copy_from_slice(&deviation);
        }
        let mut scores = self.attention_tdnn.run(projector, &context);
        drop(context);
        scores.iter_mut().for_each(|v| *v = v.max(0.0).tanh());
        let mut scores = self.attention.run(projector, &scores);
        // A softmax over time for each channel.
        for channel in 0..c {
            let column = || (0..frames).map(|t| t * c + channel);
            let top = column().fold(f32::NEG_INFINITY, |m, at| m.max(scores[at]));
            let mut sum = 0.0f64;
            for at in column() {
                scores[at] = (scores[at] - top).exp();
                sum += f64::from(scores[at]);
            }
            for at in column() {
                scores[at] = (f64::from(scores[at]) / sum) as f32;
            }
        }
        let (mean, deviation) = statistics(x, c, Some(&scores));
        let mut pooled = mean;
        pooled.extend(deviation);
        pooled
    }
}

impl Block {
    /// The block over the frames of `x`, `width` channels each, with the
    /// residual added.
    fn run(&self, projector: &Projector, x: &[f32], width: usize) -> Vec<f32> {
        let frames = x.len() / width;
        let mut h = self.tdnn1.run(projector, x);
        relu(&mut h);
        // Res2Net's groups: the first passes, each other through its
        // convolution with the one before's output added.
        let group = width / SCALE;
        let mut out = vec![0.0f32; h.len()];
        let mut before: Vec<f32> = Vec::new();
        for g in 0..SCALE {
            let mut part = vec![0.0f32; frames * group];
            for (t, row) in part.chunks_mut(group).enumerate() {
                row.copy_from_slice(&h[t * width + g * group..t * width + (g + 1) * group]);
            }
            if g > 0 {
                if g > 1 {
                    vit::add(&mut part, &before);
                }
                part = self.groups[g - 1].run(projector, &part);
                relu(&mut part);
            }
            for (t, row) in part.chunks(group).enumerate() {
                out[t * width + g * group..t * width + (g + 1) * group].copy_from_slice(row);
            }
            before = part;
        }
        drop(h);
        let mut h = self.tdnn2.run(projector, &out);
        relu(&mut h);
        // The gate of each channel, of its mean over time.
        let (mean, _) = statistics(&h, width, None);
        let mut gate = self.se1.run(projector, &mean);
        relu(&mut gate);
        let mut gate = self.se2.run(projector, &gate);
        gate.iter_mut().for_each(|v| *v = 1.0 / (1.0 + (-*v).exp()));
        for (row, residual) in h.chunks_mut(width).zip(x.chunks(width)) {
            for ((value, g), r) in row.iter_mut().zip(&gate).zip(residual) {
                *value = *value * g + r;
            }
        }
        h
    }
}

impl Conv {
    /// Binds the convolution `{name}.weight`, of `[taps, inputs, outputs]`,
    /// and its bias, its taps `dilation` apart.
    fn bind(projector: &Projector, name: &str, dilation: usize) -> Result<Conv> {
        let weight = format!("{name}.weight");
        let tensor = projector
            .gguf()
            .tensor(&weight)
            .ok_or_else(|| Error::format(format!("missing tensor: {weight}")))?;
        let dim = |i: usize| tensor.dims.get(i).copied().unwrap_or(1);
        let (taps, inputs, outputs) = (dim(0), dim(1), dim(2));
        if tensor.dims.len() > 3 || taps == 0 || inputs == 0 || outputs == 0 || taps % 2 == 0 {
            return Err(Error::format(format!(
                "{weight} is not a kernel of an odd length"
            )));
        }
        let mut map = vit::matrix_of(projector, &weight, outputs)?;
        map.bias = Some(projector.vector(&format!("{name}.bias"), outputs)?);
        Ok(Conv {
            map,
            taps,
            dilation,
            inputs,
        })
    }

    /// The convolution of the frames of `x`, the frames past each end read
    /// by reflection, as PyTorch's `padding="same", padding_mode="reflect"`
    /// reads them.
    fn run(&self, projector: &Projector, x: &[f32]) -> Vec<f32> {
        let (taps, c) = (self.taps, self.inputs);
        let frames = x.len() / c;
        let mut out = vec![0.0f32; frames * self.map.rows];
        if taps == 1 {
            vit::multiply(projector, x, c, &mut [(&self.map, &mut out)]);
            return out;
        }
        let reach = (taps - 1) * self.dilation / 2;
        let cols = c * taps;
        let mut gathered = vec![0.0f32; frames * cols];
        for (t, patch) in gathered.chunks_mut(cols).enumerate() {
            for tap in 0..taps {
                let at = (t + tap * self.dilation) as isize - reach as isize;
                let at = reflect(at, frames);
                let row = &x[at * c..(at + 1) * c];
                for (place, &value) in patch[tap..].iter_mut().step_by(taps).zip(row) {
                    *place = value;
                }
            }
        }
        vit::multiply(projector, &gathered, cols, &mut [(&self.map, &mut out)]);
        out
    }
}

/// The frame that `at` reads in a line of `frames` reflected at its ends,
/// the end itself not repeated. The caller keeps `at` within one length.
fn reflect(at: isize, frames: usize) -> usize {
    let last = frames as isize - 1;
    let at = if at < 0 { -at } else { at };
    let at = if at > last { 2 * last - at } else { at };
    at.clamp(0, last.max(0)) as usize
}

/// Each channel's mean and deviation over the frames of `x`, `c` channels
/// each, weighed by `weights` where given and evenly otherwise. A variance
/// is floored at 1e-12 before its root.
fn statistics(x: &[f32], c: usize, weights: Option<&[f32]>) -> (Vec<f32>, Vec<f32>) {
    let frames = x.len() / c;
    let weight = |at: usize| match weights {
        Some(w) => f64::from(w[at]),
        None => 1.0 / frames as f64,
    };
    let mut mean = vec![0.0f64; c];
    for (t, row) in x.chunks(c).enumerate() {
        for (channel, &value) in row.iter().enumerate() {
            mean[channel] += weight(t * c + channel) * f64::from(value);
        }
    }
    let mut variance = vec![0.0f64; c];
    for (t, row) in x.chunks(c).enumerate() {
        for (channel, &value) in row.iter().enumerate() {
            let d = f64::from(value) - mean[channel];
            variance[channel] += weight(t * c + channel) * d * d;
        }
    }
    let deviation = variance.iter().map(|&v| v.max(EPS).sqrt() as f32).collect();
    (mean.iter().map(|&m| m as f32).collect(), deviation)
}

/// ReLU on every value.
fn relu(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v = v.max(0.0));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::media::synth::codec::tests::tensor;
    use crate::testing::Rng;

    /// The tiny encoder's bands, channels, wide channels and row.
    const BANDS: usize = 8;
    const WIDTH: usize = 16;
    const WIDE: usize = 24;
    const ROW: usize = 10;

    /// A tiny encoder of speakers: 8 bands, 16 channels in groups of two,
    /// 24 after the blocks, and a row of 10.
    fn tiny(seed: u64) -> Projector {
        let mut file = Builder::new();
        file.string("general.architecture", "clip");
        file.bool("clip.has_audio_encoder", true);
        file.string("clip.audio.projector_type", "qwen3tts_spkenc");
        for (key, value) in [
            ("embedding_length", 1536),
            ("feed_forward_length", 1536),
            ("block_count", 3),
            ("attention.head_count", 1),
            ("num_mel_bins", BANDS as u32),
        ] {
            file.u32(&format!("clip.audio.{key}"), value);
        }
        let mut rng = Rng(seed);
        let mut conv = |name: &str, taps: u64, inputs: u64, outputs: u64| {
            let n = (taps * inputs * outputs) as usize;
            let scale = 1.5 / ((taps * inputs) as f32).sqrt();
            file.tensor_f32(
                &format!("{name}.weight"),
                &[taps, inputs, outputs],
                &rng.floats(n, -scale, scale),
            );
            file.tensor_f32(
                &format!("{name}.bias"),
                &[outputs],
                &rng.floats(outputs as usize, -0.1, 0.1),
            );
        };
        let (w, g) = (WIDTH as u64, (WIDTH / SCALE) as u64);
        conv("a.conv1d.0", 5, BANDS as u64, w);
        for b in 1..=3 {
            conv(&format!("a.blk.{b}.conv_pw1"), 1, w, w);
            for r in 0..SCALE - 1 {
                conv(&format!("a.blk.{b}.res2.{r}"), 3, g, g);
            }
            conv(&format!("a.blk.{b}.conv_pw2"), 1, w, w);
            conv(&format!("a.blk.{b}.se_conv1"), 1, w, 4);
            conv(&format!("a.blk.{b}.se_conv2"), 1, 4, w);
        }
        conv("a.conv_out", 1, 3 * w, WIDE as u64);
        conv("a.asp_tdnn", 1, 3 * WIDE as u64, 6);
        conv("a.asp_attn", 1, 6, WIDE as u64);
        conv("mm.a.fc", 1, 2 * WIDE as u64, ROW as u64);
        Projector::from_gguf(Gguf::from_bytes(file.build()).unwrap(), 2).unwrap()
    }

    /// A convolution that keeps the frames, the ends reflected, in double
    /// precision, as PyTorch's `padding="same", padding_mode="reflect"`.
    fn conv(file: &Gguf, name: &str, x: &[Vec<f64>], dilation: usize) -> Vec<Vec<f64>> {
        let w = tensor(file, &format!("{name}.weight"));
        let b = tensor(file, &format!("{name}.bias"));
        let (inputs, outputs) = (x[0].len(), b.len());
        let taps = w.len() / inputs / outputs;
        let reach = (taps - 1) * dilation / 2;
        let n = x.len() as isize;
        (0..x.len())
            .map(|t| {
                (0..outputs)
                    .map(|o| {
                        let mut sum = b[o];
                        for k in 0..taps {
                            let mut at = t as isize + (k * dilation) as isize - reach as isize;
                            if at < 0 {
                                at = -at;
                            }
                            if at >= n {
                                at = 2 * (n - 1) - at;
                            }
                            for i in 0..inputs {
                                sum += w[k + taps * (i + inputs * o)] * x[at as usize][i];
                            }
                        }
                        sum
                    })
                    .collect()
            })
            .collect()
    }

    fn relu(x: &mut [Vec<f64>]) {
        x.iter_mut()
            .for_each(|r| r.iter_mut().for_each(|v| *v = v.max(0.0)));
    }

    /// Each channel's mean and deviation, by `weights` or evenly.
    fn stats(x: &[Vec<f64>], weights: Option<&[Vec<f64>]>) -> (Vec<f64>, Vec<f64>) {
        let (n, c) = (x.len(), x[0].len());
        let w = |t: usize, ch: usize| weights.map_or(1.0 / n as f64, |w| w[t][ch]);
        let mean: Vec<f64> = (0..c)
            .map(|ch| (0..n).map(|t| w(t, ch) * x[t][ch]).sum())
            .collect();
        let dev = (0..c)
            .map(|ch| {
                let v: f64 = (0..n)
                    .map(|t| w(t, ch) * (x[t][ch] - mean[ch]).powi(2))
                    .sum();
                v.max(EPS).sqrt()
            })
            .collect();
        (mean, dev)
    }

    /// The model's `Qwen3TTSSpeakerEncoder.forward` over the frames `mel`.
    fn oracle(file: &Gguf, mel: &[Vec<f64>]) -> Vec<f64> {
        let mut x = conv(file, "a.conv1d.0", mel, 1);
        relu(&mut x);
        let mut outputs = Vec::new();
        for (b, &dilation) in DILATIONS.iter().enumerate() {
            let name = |part: &str| format!("a.blk.{}.{part}", b + 1);
            let mut h = conv(file, &name("conv_pw1"), &x, 1);
            relu(&mut h);
            let group = WIDTH / SCALE;
            let mut out: Vec<Vec<f64>> = vec![Vec::new(); h.len()];
            let mut before: Vec<Vec<f64>> = Vec::new();
            for g in 0..SCALE {
                let mut part: Vec<Vec<f64>> = h
                    .iter()
                    .map(|r| r[g * group..(g + 1) * group].to_vec())
                    .collect();
                if g > 0 {
                    if g > 1 {
                        for (p, b) in part.iter_mut().zip(&before) {
                            p.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                        }
                    }
                    part = conv(file, &name(&format!("res2.{}", g - 1)), &part, dilation);
                    relu(&mut part);
                }
                for (o, p) in out.iter_mut().zip(&part) {
                    o.extend_from_slice(p);
                }
                before = part;
            }
            let mut h = conv(file, &name("conv_pw2"), &out, 1);
            relu(&mut h);
            let (mean, _) = stats(&h, None);
            let mut gate = conv(file, &name("se_conv1"), &[mean], 1);
            relu(&mut gate);
            let gate = conv(file, &name("se_conv2"), &gate, 1).remove(0);
            for (row, residual) in h.iter_mut().zip(&x) {
                for ((v, g), r) in row.iter_mut().zip(&gate).zip(residual) {
                    *v = *v / (1.0 + (-g).exp()) + r;
                }
            }
            x = h;
            outputs.push(x.clone());
        }
        let joined: Vec<Vec<f64>> = (0..x.len())
            .map(|t| outputs.iter().flat_map(|o| o[t].clone()).collect())
            .collect();
        let mut x = conv(file, "a.conv_out", &joined, 1);
        relu(&mut x);
        let (mean, dev) = stats(&x, None);
        let context: Vec<Vec<f64>> = x
            .iter()
            .map(|r| r.iter().chain(&mean).chain(&dev).copied().collect())
            .collect();
        let mut a = conv(file, "a.asp_tdnn", &context, 1);
        a.iter_mut()
            .for_each(|r| r.iter_mut().for_each(|v| *v = v.max(0.0).tanh()));
        let mut a = conv(file, "a.asp_attn", &a, 1);
        for ch in 0..WIDE {
            let top = a.iter().map(|r| r[ch]).fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = a.iter().map(|r| (r[ch] - top).exp()).sum();
            a.iter_mut().for_each(|r| r[ch] = (r[ch] - top).exp() / sum);
        }
        let (mean, dev) = stats(&x, Some(&a));
        let pooled: Vec<f64> = mean.into_iter().chain(dev).collect();
        conv(file, "mm.a.fc", &[pooled], 1).remove(0)
    }

    /// A sound with some notes in it, the same on every run.
    fn sound(samples: usize) -> Vec<f32> {
        (0..samples)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                0.3 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.2 * (2.0 * std::f32::consts::PI * 1300.0 * t * (1.0 + t)).sin()
            })
            .collect()
    }

    #[test]
    fn a_voice_is_the_models_row_of_its_spectrogram() {
        let projector = tiny(3);
        let ecapa = Ecapa::bind(&projector).unwrap();
        assert_eq!(ecapa.width(), ROW);
        let samples = sound(6000);
        let mel = ecapa.spectrogram(&samples).unwrap();
        // Frames of 1,024 samples, 256 apart, over 384 more at each end.
        let frames = 1 + (6000 + 768 - FFT) / HOP;
        assert_eq!(mel.len(), frames * BANDS);
        let rows: Vec<Vec<f64>> = mel
            .chunks(BANDS)
            .map(|r| r.iter().map(|&v| f64::from(v)).collect())
            .collect();
        let expected = oracle(projector.gguf(), &rows);
        let got = ecapa.embed_samples(&projector, &samples).unwrap();
        for (g, e) in got.iter().zip(&expected) {
            assert!(
                (f64::from(*g) - e).abs() < 1e-4 * (1.0 + e.abs()),
                "{g} {e}"
            );
        }
        // A sound at the encoder's rate is read as it is, and one at
        // another rate is resampled first.
        let sound = Sound {
            samples: samples.clone(),
            rate: SAMPLE_RATE,
        };
        assert_eq!(ecapa.embed(&projector, &sound).unwrap(), got);
        let doubled = Sound {
            samples: samples.iter().flat_map(|&v| [v, v]).collect(),
            rate: 2 * SAMPLE_RATE,
        };
        let heard = ecapa.embed(&projector, &doubled).unwrap();
        assert_eq!(heard.len(), ROW);
    }

    #[test]
    fn the_spectrogram_is_the_models() {
        let projector = tiny(5);
        let ecapa = Ecapa::bind(&projector).unwrap();
        let samples = sound(2000);
        let mel = ecapa.spectrogram(&samples).unwrap();
        // Reflected by 384, frames of a periodic Hann window, magnitudes
        // through the filters, logs floored at 1e-5.
        let pad = (FFT - HOP) / 2;
        let n = samples.len();
        let at = |i: isize| -> f64 {
            let i = i - pad as isize;
            let i = if i < 0 { -i } else { i };
            let i = if i >= n as isize {
                2 * (n as isize - 1) - i
            } else {
                i
            };
            f64::from(samples[i as usize])
        };
        let filters = mel_filters(BANDS, FFT, SAMPLE_RATE, Scale::Slaney, true);
        let frames = mel.len() / BANDS;
        for frame in [0, frames / 2, frames - 1] {
            let start = (frame * HOP) as isize;
            let window =
                |j: usize| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * j as f64 / FFT as f64).cos();
            for (band, (first, weights)) in filters.iter().enumerate() {
                let mut sum = 0.0;
                for (offset, &w) in weights.iter().enumerate() {
                    let k = first + offset;
                    let (mut re, mut im) = (0.0, 0.0);
                    for j in 0..FFT {
                        let angle =
                            2.0 * std::f64::consts::PI * ((j * k) % FFT) as f64 / FFT as f64;
                        let x = at(start + j as isize) * window(j);
                        re += x * angle.cos();
                        im -= x * angle.sin();
                    }
                    sum += (re * re + im * im).sqrt() * f64::from(w);
                }
                let expected = sum.max(f64::from(FLOOR)).ln();
                let got = f64::from(mel[frame * BANDS + band]);
                assert!(
                    (got - expected).abs() < 1e-3,
                    "frame {frame} band {band}: {got} {expected}"
                );
            }
        }
    }

    #[test]
    fn sounds_too_short_and_broken_files_are_refused() {
        let projector = tiny(7);
        let ecapa = Ecapa::bind(&projector).unwrap();
        assert!(ecapa.embed_samples(&projector, &sound(300)).is_err());
        assert!(ecapa.embed_samples(&projector, &sound(1000)).is_err());
        let silent = Sound {
            samples: vec![0.0; 100],
            rate: 0,
        };
        assert!(ecapa.embed(&projector, &silent).is_err());
        let other = crate::media::projector::tests::tiny();
        assert!(Ecapa::bind(&other).is_err());
    }
}
