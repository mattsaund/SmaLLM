//! The wave of ZONOS3's codec: the spectra of its decoder's head
//! (`zac.rs`) to sound at 44,100 Hz, as Zyphra's `MultiResISTFTHead` and
//! the codec's `to_external` make it, a piece at a time.
//!
//! Each row of the head holds two spectra, of 736 and of 2,208 points, 184
//! samples apart at 44,160 Hz. Each is made a wave by its own inverse
//! short-time Fourier transform: the magnitudes, at most 100, and the
//! phases make the bins, each frame's inverse transform is weighed by a
//! periodic Hann window, the frames are added where they overlap and
//! divided by the sum of the squared windows. As `torch.istft(center=True,
//! length=frames * 184)` cuts it, half a frame is dropped at the start, and
//! `frames * 184` samples are kept. A learned filter of 127 taps over both
//! waves, with 63 zeros around them, mixes them into one, and the codec's
//! sinc filter, held in the file, takes 736 samples at 44,160 Hz to 735 at
//! 44,100 Hz.
//!
//! A [`WaveStream`] puts out the samples that no later frame changes, and
//! the rest when it is finished, so pieces give the wave that all frames at
//! once give. llama.cpp's `mtmd_audio_zonos3_synth` works the same way.

use std::f64::consts::PI;

use super::super::Projector;
use super::zac::N_FFTS;
use crate::audio::fft::{Complex, RealFft};
use crate::error::{Error, Result};

/// The samples between the frames of both transforms, at 44,160 Hz.
pub(crate) const HOP: usize = 184;

/// The resampler's ratio: 736 samples at 44,160 Hz make 735 at 44,100 Hz.
const RATE_IN: usize = 736;
const RATE_OUT: usize = 735;

/// The rate of the sound it makes.
pub(crate) const SAMPLE_RATE: u32 = 44_100;

/// The largest magnitude of a bin, as Vocos clips it.
const MOST: f32 = 100.0;

/// The tensors of the decoder, under `a.gen.wav.`.
const PREFIX: &str = "a.gen.wav";

/// The weights of the wave: the mixer and the resampler.
pub(crate) struct ZacWave {
    /// The mixer's taps, those of the first wave and then the second's.
    mixer: Vec<f32>,
    taps: usize,
    /// The resampler's kernel: for each of its 735 outputs, the weights of
    /// `kernel_len` inputs, from `reach` before the block's first.
    kernel: Vec<f32>,
    kernel_len: usize,
    reach: usize,
}

/// One of the two transforms, a frame at a time.
struct Branch {
    n: usize,
    fft: RealFft,
    window: Vec<f32>,
    spectrum: Vec<Complex>,
    signal: Vec<f32>,
    /// The windowed frames summed, and their squared windows, for the
    /// places from `base` on.
    sum: Vec<f32>,
    envelope: Vec<f32>,
    base: usize,
    /// The samples put out, after half a frame was dropped, that the mixer
    /// has not read yet: from its place `mixed` on, less the mixer's
    /// zeros at the start.
    out: Vec<f32>,
}

/// What a wave keeps between calls: see the module's notes.
pub(crate) struct WaveStream {
    branches: [Branch; 2],
    /// The frames added.
    frames: usize,
    /// The mixer's next output, and the place of its first input: the
    /// `taps / 2` zeros before the waves come first.
    mixed: usize,
    /// The resampler's inputs from place `resample_base` on, how many came,
    /// and its next block.
    resample_in: Vec<f32>,
    resample_base: usize,
    inputs: usize,
    blocks: usize,
}

impl ZacWave {
    /// Binds the mixer and the resampler of `projector`'s codec. The mixer
    /// mixes two waves with an odd number of taps, and the resampler makes
    /// 735 samples of each 736 and the samples around them.
    pub(crate) fn bind(projector: &Projector) -> Result<ZacWave> {
        let file = projector.gguf();
        let dims = |name: &str| -> Result<Vec<usize>> {
            file.tensor(name)
                .map(|tensor| tensor.dims.clone())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let mixer_name = format!("{PREFIX}.mixer.weight");
        let taps = match dims(&mixer_name)?[..] {
            [taps, 2] if taps % 2 == 1 => taps,
            _ => {
                return Err(Error::format(
                    "ZONOS3's codec has no mixer of two waves with an odd number of taps",
                ));
            }
        };
        let kernel_name = format!("{PREFIX}.resample.weight");
        let kernel_len = match dims(&kernel_name)?[..] {
            [len, outputs] if outputs == RATE_OUT && len >= RATE_IN && (len - RATE_IN) % 2 == 0 => {
                len
            }
            _ => {
                return Err(Error::format(
                    "ZONOS3's codec has no resampler of 736 samples to 735",
                ));
            }
        };
        Ok(ZacWave {
            mixer: projector.vector(&mixer_name, 2 * taps)?,
            taps,
            kernel: projector.vector(&kernel_name, RATE_OUT * kernel_len)?,
            kernel_len,
            reach: (kernel_len - RATE_IN) / 2,
        })
    }

    /// A wave that starts at the first frame.
    pub(crate) fn stream(&self) -> WaveStream {
        WaveStream {
            branches: N_FFTS.map(Branch::new),
            frames: 0,
            mixed: 0,
            resample_in: Vec::new(),
            resample_base: 0,
            inputs: 0,
            blocks: 0,
        }
    }

    /// Adds the frames of `spectra`, rows of the decoder's head, to
    /// `stream`, and puts the samples that are done into `out`.
    pub(crate) fn push(&self, stream: &mut WaveStream, spectra: &[f32], out: &mut Vec<f32>) {
        let width: usize = N_FFTS.iter().map(|n| n + 2).sum();
        for row in spectra.chunks_exact(width) {
            let (first, second) = row.split_at(N_FFTS[0] + 2);
            stream.branches[0].push(first, stream.frames * HOP);
            stream.branches[1].push(second, stream.frames * HOP);
            stream.frames += 1;
        }
        let done = stream.frames * HOP;
        for branch in &mut stream.branches {
            branch.put_out(done);
        }
        self.mix(stream, false, out);
    }

    /// Puts the rest of `stream`'s wave into `out`, and starts it again.
    /// The wave is as long as the frames make: `frames * 184` samples at
    /// 44,160 Hz, `frames * 735 / 4` at 44,100 Hz, rounded up.
    pub(crate) fn finish(&self, stream: &mut WaveStream, out: &mut Vec<f32>) {
        if stream.frames > 0 {
            for branch in &mut stream.branches {
                let end = branch.n / 2 + stream.frames * HOP;
                branch.put_out(end);
            }
            self.mix(stream, true, out);
        }
        *stream = self.stream();
    }

    /// Mixes what both waves have put out into the resampler's inputs, as
    /// far as both reach, and resamples what it can. At the end, the waves
    /// are followed by the mixer's zeros, and the resampler's inputs by
    /// zeros.
    fn mix(&self, stream: &mut WaveStream, last: bool, out: &mut Vec<f32>) {
        let half = self.taps / 2;
        let length = stream.frames * HOP;
        // The waves' places, the zeros at the start counted, that the mixer
        // has in hand: its output `i` reads places `i` to `i + taps - 1`.
        let have = |branch: &Branch| match last {
            true => length + 2 * half,
            false => half.max(stream.mixed) + branch.out.len(),
        };
        let reach = have(&stream.branches[0]).min(have(&stream.branches[1]));
        let end = match last {
            true => length,
            false => (reach + 1).saturating_sub(self.taps),
        };
        let next = end.max(stream.mixed);
        let count = next - stream.mixed;
        // The places the outputs read, `mixed` and after, as one row of each
        // wave with its zeros. Place `half + j` is the wave's sample `j`,
        // which `out` holds from sample `mixed - half` on.
        let first = stream.mixed.saturating_sub(half);
        let mut places = vec![0.0f32; count + self.taps - 1];
        let mut sums = vec![0.0f32; count];
        for (branch, taps) in stream
            .branches
            .iter()
            .zip(self.mixer.chunks_exact(self.taps))
        {
            for (k, place) in places.iter_mut().enumerate() {
                let sample = (stream.mixed + k).checked_sub(half).filter(|&j| j < length);
                *place = sample.map_or(0.0, |j| branch.out.get(j - first).copied().unwrap_or(0.0));
            }
            for (i, sum) in sums.iter_mut().enumerate() {
                let read = &places[i..i + self.taps];
                *sum += taps.iter().zip(read).map(|(w, x)| w * x).sum::<f32>();
            }
        }
        stream.resample_in.extend_from_slice(&sums);
        // What the next outputs still read stays.
        let drop = next.saturating_sub(half) - stream.mixed.saturating_sub(half);
        for branch in &mut stream.branches {
            let drop = drop.min(branch.out.len());
            branch.out.drain(..drop);
        }
        stream.inputs += next - stream.mixed;
        stream.mixed = next;
        self.resample(stream, last, out);
    }

    /// Runs the resampler over its inputs: each block of 735 outputs reads
    /// the block's 736 inputs and `reach` on each side, zeros before the
    /// first. Before the end, a block waits for all of them. At the end,
    /// the inputs are followed by zeros and the outputs cut at
    /// `735 / 736` of the inputs, rounded up.
    fn resample(&self, stream: &mut WaveStream, last: bool, out: &mut Vec<f32>) {
        let total = (RATE_OUT * stream.inputs).div_ceil(RATE_IN);
        let mut window = vec![0.0f32; self.kernel_len];
        loop {
            let block = stream.blocks;
            let start = (block * RATE_IN) as isize - self.reach as isize;
            let ready = match last {
                true => block * RATE_OUT < total,
                false => start + self.kernel_len as isize <= stream.inputs as isize,
            };
            if !ready {
                break;
            }
            for (k, value) in window.iter_mut().enumerate() {
                let at = start + k as isize;
                *value = match at >= 0 && (at as usize) < stream.inputs {
                    true => stream.resample_in[at as usize - stream.resample_base],
                    false => 0.0,
                };
            }
            let count = match last {
                true => RATE_OUT.min(total - block * RATE_OUT),
                false => RATE_OUT,
            };
            for weights in self.kernel.chunks_exact(self.kernel_len).take(count) {
                let sum = weights.iter().zip(&window).map(|(w, x)| w * x).sum::<f32>();
                out.push(sum);
            }
            stream.blocks += 1;
        }
        // The next block reads from its start less the reach on.
        let keep = (stream.blocks * RATE_IN)
            .saturating_sub(self.reach)
            .min(stream.inputs);
        if keep > stream.resample_base {
            stream.resample_in.drain(..keep - stream.resample_base);
            stream.resample_base = keep;
        }
    }
}

/// A periodic Hann window of `n` points, computed as llama.cpp computes it.
fn hann(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let angle = (2.0 * PI * i as f64 / n as f64) as f32;
            (0.5 * (1.0 - f64::from(angle.cos()))) as f32
        })
        .collect()
}

impl Branch {
    /// The transform of `n` points.
    fn new(n: usize) -> Branch {
        Branch {
            n,
            fft: RealFft::new(n),
            window: hann(n),
            spectrum: vec![Complex::default(); n / 2 + 1],
            signal: vec![0.0; n],
            sum: Vec::new(),
            envelope: Vec::new(),
            base: 0,
            out: Vec::new(),
        }
    }

    /// Adds the frame of `row`, the logs of the magnitudes and then the
    /// phases, at place `at`.
    fn push(&mut self, row: &[f32], at: usize) {
        let bins = self.n / 2 + 1;
        let (logs, phases) = row.split_at(bins);
        for (bin, (log, phase)) in self.spectrum.iter_mut().zip(logs.iter().zip(phases)) {
            // `exp(min(log, ln 100))`: a NaN stays one.
            let magnitude = log.exp();
            let magnitude = if magnitude > MOST { MOST } else { magnitude };
            *bin = Complex::new(magnitude * phase.cos(), magnitude * phase.sin());
        }
        self.fft.inverse(&self.spectrum, &mut self.signal);
        let need = at + self.n - self.base;
        if self.sum.len() < need {
            self.sum.resize(need, 0.0);
            self.envelope.resize(need, 0.0);
        }
        let from = at - self.base;
        let places = self.sum[from..from + self.n]
            .iter_mut()
            .zip(&mut self.envelope[from..from + self.n]);
        for ((sum, envelope), (value, w)) in places.zip(self.signal.iter().zip(&self.window)) {
            *sum += value * w;
            *envelope += w * w;
        }
    }

    /// Puts out the places before `end`, all of whose frames were added,
    /// divided by their windows' sum, but the first half frame.
    fn put_out(&mut self, end: usize) {
        let count = end.saturating_sub(self.base).min(self.sum.len());
        let skip = self.n / 2;
        for (index, (sum, envelope)) in self.sum[..count].iter().zip(&self.envelope).enumerate() {
            if self.base + index < skip {
                continue;
            }
            // The windows' sum is never small where samples are kept.
            self.out.push(match *envelope > 1e-11 {
                true => sum / envelope,
                false => 0.0,
            });
        }
        self.sum.drain(..count);
        self.envelope.drain(..count);
        self.base += count;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::synth::zac::tests::{projector, values};
    use crate::testing::Rng;

    /// The values of a row of the head.
    const WIDTH: usize = N_FFTS[0] + 2 + N_FFTS[1] + 2;

    /// `torch.istft(center=True, length=frames * HOP)` in doubles, of the
    /// branch whose spectra start at value `first` of each row: each
    /// frame's inverse transform as a sum over its bins.
    fn plain_istft(rows: &[f32], first: usize, n: usize) -> Vec<f64> {
        let bins = n / 2 + 1;
        let frames = rows.len() / WIDTH;
        let (cos, sin): (Vec<f64>, Vec<f64>) = (0..n)
            .map(|i| {
                let angle = 2.0 * PI * i as f64 / n as f64;
                (angle.cos(), angle.sin())
            })
            .unzip();
        let window: Vec<f64> = hann(n).into_iter().map(f64::from).collect();
        let mut sum = vec![0.0; (frames - 1) * HOP + n];
        let mut envelope = vec![0.0; sum.len()];
        for (t, row) in rows.chunks_exact(WIDTH).enumerate() {
            let (logs, phases) = row[first..first + 2 * bins].split_at(bins);
            let spectrum: Vec<(f64, f64)> = logs
                .iter()
                .zip(phases)
                .map(|(&log, &phase)| {
                    let magnitude = f64::from(log).exp().min(100.0);
                    let phase = f64::from(phase);
                    (magnitude * phase.cos(), magnitude * phase.sin())
                })
                .collect();
            for k in 0..n {
                let mut value =
                    spectrum[0].0 + spectrum[bins - 1].0 * if k % 2 == 0 { 1.0 } else { -1.0 };
                for (m, &(re, im)) in spectrum.iter().enumerate().take(bins - 1).skip(1) {
                    let at = k * m % n;
                    value += 2.0 * (re * cos[at] - im * sin[at]);
                }
                sum[t * HOP + k] += value / n as f64 * window[k];
                envelope[t * HOP + k] += window[k] * window[k];
            }
        }
        (n / 2..n / 2 + frames * HOP)
            .map(|i| sum[i] / envelope[i])
            .collect()
    }

    /// The wave of the rows in doubles: both transforms, the mixer as a
    /// convolution with zeros around the waves, and the resampler as
    /// torchaudio's, with zeros around its inputs and its outputs cut.
    fn plain(file: &crate::gguf::Gguf, rows: &[f32]) -> Vec<f64> {
        let waves = [
            plain_istft(rows, 0, N_FFTS[0]),
            plain_istft(rows, N_FFTS[0] + 2, N_FFTS[1]),
        ];
        let mixer = values(file, "mixer.weight");
        let taps = mixer.len() / 2;
        let length = waves[0].len();
        let mixed: Vec<f64> = (0..length)
            .map(|i| {
                let mut sum = 0.0;
                for (wave, weights) in waves.iter().zip(mixer.chunks_exact(taps)) {
                    for (k, weight) in weights.iter().enumerate() {
                        let at = (i + k).checked_sub(taps / 2).filter(|&at| at < length);
                        sum += weight * at.map_or(0.0, |at| wave[at]);
                    }
                }
                sum
            })
            .collect();
        let kernel = values(file, "resample.weight");
        let len = kernel.len() / RATE_OUT;
        let reach = (len - RATE_IN) / 2;
        let total = (RATE_OUT * length).div_ceil(RATE_IN);
        (0..total)
            .map(|o| {
                let (block, i) = (o / RATE_OUT, o % RATE_OUT);
                let weights = &kernel[i * len..(i + 1) * len];
                let mut sum = 0.0;
                for (k, weight) in weights.iter().enumerate() {
                    let at = (block * RATE_IN + k).checked_sub(reach);
                    sum += weight * at.and_then(|at| mixed.get(at)).copied().unwrap_or(0.0);
                }
                sum
            })
            .collect()
    }

    /// Rows of the head: small logs, a few large enough to be clipped, and
    /// phases all around.
    fn rows(rng: &mut Rng, count: usize) -> Vec<f32> {
        let mut rows = Vec::with_capacity(count * WIDTH);
        for _ in 0..count {
            for (first, n) in [(0, N_FFTS[0]), (N_FFTS[0] + 2, N_FFTS[1])] {
                let bins = n / 2 + 1;
                debug_assert_eq!(rows.len() % WIDTH, first);
                let mut logs = rng.floats(bins, -3.0, 0.5);
                logs[bins / 3] = 5.0;
                rows.extend(logs);
                rows.extend(rng.floats(bins, -3.2, 3.2));
            }
        }
        rows
    }

    #[test]
    fn waves_follow_the_definition_in_pieces_or_whole() {
        let projector = projector(41);
        let wave = ZacWave::bind(&projector).unwrap();
        let mut rng = Rng(12);
        let frames = 18;
        let rows = rows(&mut rng, frames);
        let want = plain(projector.gguf(), &rows);
        assert_eq!(want.len(), (frames * HOP * RATE_OUT).div_ceil(RATE_IN));
        let scale = want.iter().fold(1e-9f64, |max, v| max.max(v.abs()));
        for pieces in [vec![frames], vec![1; frames], vec![5, 2, 7, 4]] {
            let mut stream = wave.stream();
            let mut got = Vec::new();
            let mut at = 0;
            for count in pieces.iter().copied() {
                wave.push(
                    &mut stream,
                    &rows[at * WIDTH..(at + count) * WIDTH],
                    &mut got,
                );
                at += count;
            }
            wave.finish(&mut stream, &mut got);
            assert_eq!(got.len(), want.len(), "{pieces:?}");
            for (index, (a, b)) in got.iter().zip(&want).enumerate() {
                let error = (f64::from(*a) - b).abs() / scale;
                assert!(error < 1e-5, "{pieces:?}, sample {index}: {a} for {b}");
            }
            // The stream starts again after its end.
            let mut again = Vec::new();
            wave.push(&mut stream, &rows, &mut again);
            wave.finish(&mut stream, &mut again);
            assert_eq!(again, got);
        }
        let mut stream = wave.stream();
        let mut nothing = Vec::new();
        wave.finish(&mut stream, &mut nothing);
        assert!(nothing.is_empty());
    }
}
