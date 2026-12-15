//! The inverse of a short-time Fourier transform: frames of a spectrum back
//! into a wave, as vocoders end.
//!
//! Each frame's spectrum, `n / 2 + 1` bins, is turned into `n` samples by an
//! inverse real transform, which divides by `n` as PyTorch's does. The
//! samples are weighed by a periodic Hann window, and frame `t` is added
//! from sample `t * hop` on. Dividing the sum by that of the squared
//! windows undoes the windows where they overlap. Both ends are then cut,
//! as the [`Padding`] says, where too few windows overlap.
//!
//! PyTorch's `torch.istft` and Vocos's `ISTFT` module do this, and so do
//! llama.cpp's `mtmd_audio_streaming_istft` and its former `tts` tool. They
//! differ in what they cut, and in what they make of the imaginary parts
//! of the first and the last bin, which a real signal does not have: here,
//! as in PyTorch, those are not counted.
//!
//! [`Streaming`] does the same a frame at a time, for a codec that makes
//! its frames one after another, as llama.cpp's streaming transform does.
//! Each frame puts out the samples that no later frame adds to.

use std::f64::consts::PI;

use super::fft::{Complex, RealFft};

/// What is cut from the ends of the sum of the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Padding {
    /// `torch.istft(center=True)`: half a frame from each end, which leaves
    /// `(frames - 1) * hop` samples.
    Center,
    /// Vocos's padding "same": `(n - hop) / 2` from each end, which leaves
    /// `frames * hop` samples.
    Same,
}

/// A plan for the waves of frames `n` long, `hop` apart.
pub struct Istft {
    n: usize,
    hop: usize,
    window: Vec<f32>,
    fft: RealFft,
}

impl Istft {
    /// A plan for frames of `n` samples, an even number, `hop` apart. The
    /// window is a periodic Hann window, computed as llama.cpp computes it.
    pub fn new(n: usize, hop: usize) -> Istft {
        let window = (0..n)
            .map(|i| {
                let angle = (2.0 * PI * i as f64 / n as f64) as f32;
                (0.5 * (1.0 - f64::from(angle.cos()))) as f32
            })
            .collect();
        Istft {
            n,
            hop: hop.clamp(1, n.max(1)),
            window,
            fft: RealFft::new(n),
        }
    }

    /// The bins of a frame's spectrum.
    pub fn bins(&self) -> usize {
        self.n / 2 + 1
    }

    /// The samples between frames.
    pub fn hop(&self) -> usize {
        self.hop
    }

    /// The wave of `spectra`, frames of [`bins`](Self::bins) values each,
    /// one after another, cut as `padding` says.
    pub fn wave(&self, spectra: &[Complex], padding: Padding) -> Vec<f32> {
        let (n, hop, bins) = (self.n, self.hop, self.bins());
        let count = spectra.len() / bins;
        if count == 0 {
            return Vec::new();
        }
        let mut sum = vec![0.0f32; (count - 1) * hop + n];
        let mut envelope = vec![0.0f32; sum.len()];
        let mut signal = vec![0.0f32; n];
        for (index, spectrum) in spectra.chunks_exact(bins).enumerate() {
            self.fft.inverse(spectrum, &mut signal);
            let at = index * hop;
            let place = sum[at..at + n].iter_mut().zip(&mut envelope[at..at + n]);
            for ((value, w), (out, envelope)) in signal.iter().zip(&self.window).zip(place) {
                *out += value * w;
                *envelope += w * w;
            }
        }
        let (start, len) = match padding {
            Padding::Center => (n / 2, (count - 1) * hop),
            Padding::Same => {
                let pad = (n - hop) / 2;
                (pad, sum.len().saturating_sub(2 * pad))
            }
        };
        // Where no window reaches, the sum is kept as it is, as llama.cpp
        // keeps it. Those samples are cut in both paddings.
        sum[start..start + len]
            .iter()
            .zip(&envelope[start..start + len])
            .map(|(&value, &envelope)| match envelope > 1e-8 {
                true => value / envelope,
                false => value,
            })
            .collect()
    }
}

/// [`Istft`] a frame at a time, cut as [`Padding::Same`] cuts the whole
/// wave: each frame puts out the `hop` samples that no later frame adds to,
/// but for those dropped at the start, and [`finish`](Self::finish) the
/// rest, but for those dropped at the end. The samples are those of
/// [`Istft::wave`], computed in the same order.
pub struct Streaming {
    plan: Istft,
    /// The windowed frames summed, and their squared windows, from the
    /// first sample not yet put out on.
    sum: Vec<f32>,
    envelope: Vec<f32>,
    /// The samples still to drop at the start.
    skip: usize,
    /// Whether a frame came since the start: the end is only put out after
    /// one.
    started: bool,
    signal: Vec<f32>,
}

impl Streaming {
    /// A stream of frames of `n` samples, an even number, `hop` apart.
    pub fn new(n: usize, hop: usize) -> Streaming {
        let plan = Istft::new(n, hop);
        Streaming {
            sum: vec![0.0; n],
            envelope: vec![0.0; n],
            skip: (n - plan.hop) / 2,
            started: false,
            signal: vec![0.0; n],
            plan,
        }
    }

    /// The bins of a frame's spectrum.
    pub fn bins(&self) -> usize {
        self.plan.bins()
    }

    /// Adds the frame of `spectrum`, [`bins`](Self::bins) values, and puts
    /// out the samples no later frame adds to.
    pub fn push(&mut self, spectrum: &[Complex], out: &mut Vec<f32>) {
        let plan = &self.plan;
        plan.fft.inverse(spectrum, &mut self.signal);
        let windowed = self.signal.iter().zip(&plan.window);
        let sums = self.sum.iter_mut().zip(&mut self.envelope);
        for ((sum, envelope), (value, w)) in sums.zip(windowed) {
            *sum += value * w;
            *envelope += w * w;
        }
        self.started = true;
        self.put_out(self.plan.hop, out);
    }

    /// The samples the last frames hold, but for those dropped at the end,
    /// and a new start. Nothing for a stream that had no frames.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        let (n, hop) = (self.plan.n, self.plan.hop);
        if self.started {
            self.put_out(n - hop - (n - hop) / 2, out);
        }
        self.sum.fill(0.0);
        self.envelope.fill(0.0);
        self.skip = (n - hop) / 2;
        self.started = false;
    }

    /// Puts out `count` samples, less those still to drop at the start, and
    /// moves the sums on. Where no window reaches, the sum is kept as it
    /// is, as in [`Istft::wave`].
    fn put_out(&mut self, count: usize, out: &mut Vec<f32>) {
        for (sum, envelope) in self.sum[..count].iter().zip(&self.envelope[..count]) {
            if self.skip > 0 {
                self.skip -= 1;
                continue;
            }
            out.push(match *envelope > 1e-8 {
                true => sum / envelope,
                false => *sum,
            });
        }
        let n = self.plan.n;
        for buffer in [&mut self.sum, &mut self.envelope] {
            buffer.copy_within(count.., 0);
            buffer[n - count..].fill(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `torch.istft` in double precision: every frame's inverse transform as
    /// a sum over its bins, the real parts of the first and last bin alone,
    /// windowed, added, divided by the envelope and cut.
    fn plain(spectra: &[Complex], n: usize, hop: usize, padding: Padding) -> Vec<f64> {
        let bins = n / 2 + 1;
        let count = spectra.len() / bins;
        let hann = |i: usize| 0.5 * (1.0 - (2.0 * PI * i as f64 / n as f64).cos());
        let mut sum = vec![0.0; (count - 1) * hop + n];
        let mut envelope = vec![0.0; sum.len()];
        for (index, frame) in spectra.chunks_exact(bins).enumerate() {
            for k in 0..n {
                let mut value = 0.0;
                for (m, bin) in frame.iter().enumerate() {
                    let angle = 2.0 * PI * (k * m) as f64 / n as f64;
                    // Each bin but the first and the last stands for its
                    // mirror too.
                    let twice = if m == 0 || m == bins - 1 { 1.0 } else { 2.0 };
                    let (re, im) = (f64::from(bin.re), f64::from(bin.im));
                    let im = if twice == 1.0 { 0.0 } else { im };
                    value += twice * (re * angle.cos() - im * angle.sin());
                }
                sum[index * hop + k] += value / n as f64 * hann(k);
                envelope[index * hop + k] += hann(k) * hann(k);
            }
        }
        let (start, len) = match padding {
            Padding::Center => (n / 2, (count - 1) * hop),
            Padding::Same => ((n - hop) / 2, count * hop),
        };
        (start..start + len).map(|i| sum[i] / envelope[i]).collect()
    }

    #[test]
    fn waves_are_pytorchs() {
        let mut seed = 11u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        for (n, hop, count) in [(16, 4, 1), (16, 4, 9), (2048, 512, 3), (40, 10, 6)] {
            let bins = n / 2 + 1;
            let spectra: Vec<Complex> = (0..bins * count)
                .map(|_| Complex::new(next(), next()))
                .collect();
            let istft = Istft::new(n, hop);
            for padding in [Padding::Center, Padding::Same] {
                let got = istft.wave(&spectra, padding);
                let want = plain(&spectra, n, hop, padding);
                assert_eq!(got.len(), want.len(), "{n} {count} {padding:?}");
                let scale = want.iter().fold(1e-9f64, |max, v| max.max(v.abs()));
                for (a, b) in got.iter().zip(&want) {
                    let error = (f64::from(*a) - b).abs() / scale;
                    assert!(error < 1e-5, "{n} {count} {padding:?}: {a} for {b}");
                }
            }
        }
        assert!(Istft::new(16, 4).wave(&[], Padding::Center).is_empty());
    }

    /// Frames pushed one at a time make the samples of the whole wave cut
    /// as Vocos's padding "same" cuts it, twice over from one stream.
    #[test]
    fn a_stream_makes_the_whole_wave() {
        let mut seed = 5u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        for (n, hop, count) in [(16, 4, 1), (16, 4, 9), (40, 10, 6), (1280, 320, 12)] {
            let bins = n / 2 + 1;
            let mut stream = Streaming::new(n, hop);
            assert_eq!(stream.bins(), bins);
            for _ in 0..2 {
                let spectra: Vec<Complex> = (0..bins * count)
                    .map(|_| Complex::new(next(), next()))
                    .collect();
                let mut got = Vec::new();
                for spectrum in spectra.chunks_exact(bins) {
                    stream.push(spectrum, &mut got);
                }
                stream.finish(&mut got);
                assert_eq!(
                    got,
                    Istft::new(n, hop).wave(&spectra, Padding::Same),
                    "{n} {count}"
                );
            }
        }
        // A stream without frames ends with nothing.
        let mut nothing = Vec::new();
        Streaming::new(16, 4).finish(&mut nothing);
        assert!(nothing.is_empty());
    }
}
