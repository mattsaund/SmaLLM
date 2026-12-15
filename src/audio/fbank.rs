//! Kaldi's filter banks (fbank), as torchaudio's `compliance.kaldi.fbank`
//! computes them for speaker encoders: ZONOS3's MECT, and CAM++.
//!
//! Sound at 16 kHz is cut into frames of 400 samples, 160 apart, the last
//! frame where it fits whole (Kaldi's `snip_edges`). From each frame its
//! mean is taken away, each sample less 0.97 of the one before is kept (the
//! first less 0.97 of itself), and the frame is weighed by a window and
//! padded with zeros to 512 samples. The power of each bin of its spectrum
//! is summed into bands that are as wide as the ear hears them, on Kaldi's
//! mel scale, `1127 ln(1 + f / 700)`: triangles from 20 Hz to 8 kHz, each
//! reaching the centers of its neighbors. The last bin, at 8 kHz, is in no
//! band. The log of each sum is taken, at least that of the smallest float
//! step above one (`f32::EPSILON`). There is no dither.
//!
//! llama.cpp computes the same (`mtmd_audio_kaldi_fbank` in
//! `tools/mtmd/mtmd-audio.cpp`), and the models' own code calls torchaudio.

use std::f64::consts::PI;

use super::fft::{Complex, RealFft};

/// Samples a second that the banks are made of.
pub const SAMPLE_RATE: u32 = 16_000;

/// Samples of a frame, between two frames, and of the transform.
const FRAME: usize = 400;
const HOP: usize = 160;
const POINTS: usize = 512;

/// What a frame is weighed by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    /// `0.54 - 0.46 cos(2 pi i / 399)`, ZONOS3's.
    Hamming,
    /// Kaldi's own: a Hann window to the power 0.85, CAM++'s.
    Povey,
}

/// The filter banks of one number of bands and one window.
pub struct Fbank {
    bands: usize,
    window: Vec<f64>,
    /// The weights of each band, and the first bin they weigh.
    filters: Vec<(usize, Vec<f64>)>,
    fft: RealFft,
}

impl Fbank {
    /// Banks of `bands` bands over frames weighed by `window`.
    pub fn new(bands: usize, window: Window) -> Fbank {
        let window = (0..FRAME)
            .map(|i| {
                let c = (2.0 * PI * i as f64 / (FRAME - 1) as f64).cos();
                match window {
                    Window::Hamming => 0.54 - 0.46 * c,
                    Window::Povey => (0.5 - 0.5 * c).powf(0.85),
                }
            })
            .collect();
        let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
        let (low, high) = (mel(20.0), mel(f64::from(SAMPLE_RATE) / 2.0));
        let delta = (high - low) / (bands + 1) as f64;
        let width = f64::from(SAMPLE_RATE) / POINTS as f64;
        let filters = (0..bands)
            .map(|band| {
                let left = low + band as f64 * delta;
                let (center, right) = (left + delta, left + 2.0 * delta);
                let weights: Vec<(usize, f64)> = (0..POINTS / 2)
                    .filter_map(|bin| {
                        let f = mel(width * bin as f64);
                        let up = (f - left) / (center - left);
                        let down = (right - f) / (right - center);
                        let weight = up.min(down);
                        (weight > 0.0).then_some((bin, weight))
                    })
                    .collect();
                let first = weights.first().map_or(0, |&(bin, _)| bin);
                (
                    first,
                    weights.into_iter().map(|(_, weight)| weight).collect(),
                )
            })
            .collect();
        Fbank {
            bands,
            window,
            filters,
            fft: RealFft::new(POINTS),
        }
    }

    /// The bands of each frame.
    pub fn bands(&self) -> usize {
        self.bands
    }

    /// The frames that `samples` samples make.
    pub fn frames(samples: usize) -> usize {
        match samples >= FRAME {
            true => 1 + (samples - FRAME) / HOP,
            false => 0,
        }
    }

    /// The log energies of the bands of each frame of `samples`, at 16 kHz,
    /// each first times `scale` (ZONOS3's encoder reads samples on the scale
    /// of 16-bit integers): [`bands`](Self::bands) values a frame, frame
    /// after frame.
    pub fn compute(&self, samples: &[f32], scale: f32) -> Vec<f32> {
        let frames = Fbank::frames(samples.len());
        let mut out = Vec::with_capacity(frames * self.bands);
        let mut frame = vec![0.0f32; POINTS];
        let mut spectrum = vec![Complex::default(); POINTS / 2 + 1];
        let mut power = vec![0.0f64; POINTS / 2 + 1];
        for index in 0..frames {
            let x: Vec<f64> = samples[index * HOP..index * HOP + FRAME]
                .iter()
                .map(|&value| f64::from(value * scale))
                .collect();
            let mean = x.iter().sum::<f64>() / FRAME as f64;
            for (i, out) in frame[..FRAME].iter_mut().enumerate() {
                let before = if i == 0 { x[0] } else { x[i - 1] };
                *out = ((x[i] - mean - 0.97 * (before - mean)) * self.window[i]) as f32;
            }
            self.fft.forward(&frame, &mut spectrum);
            for (power, bin) in power.iter_mut().zip(&spectrum) {
                *power = f64::from(bin.re).powi(2) + f64::from(bin.im).powi(2);
            }
            for (first, weights) in &self.filters {
                let energy: f64 = weights
                    .iter()
                    .zip(&power[*first..])
                    .map(|(w, p)| w * p)
                    .sum();
                out.push(energy.max(f64::from(f32::EPSILON)).ln() as f32);
            }
        }
        out
    }
}

/// Takes from each band its mean over the frames of `values`, `bands` a
/// frame: the mean normalization of the cepstra (CMN) that speaker
/// encoders apply to their banks.
pub fn subtract_mean(values: &mut [f32], bands: usize) {
    let frames = values.len() / bands.max(1);
    if frames == 0 {
        return;
    }
    for band in 0..bands {
        let mean = values[band..]
            .iter()
            .step_by(bands)
            .map(|&v| f64::from(v))
            .sum::<f64>()
            / frames as f64;
        for value in values[band..].iter_mut().step_by(bands) {
            *value = (f64::from(*value) - mean) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The banks of one frame in doubles, from torchaudio's definition: a
    /// transform as a sum over the samples, and each band's triangle.
    fn plain(samples: &[f32], scale: f64, bands: usize) -> Vec<f64> {
        let x: Vec<f64> = samples[..FRAME]
            .iter()
            .map(|&v| f64::from(v) * scale)
            .collect();
        let mean = x.iter().sum::<f64>() / FRAME as f64;
        let x: Vec<f64> = x.iter().map(|v| v - mean).collect();
        let windowed: Vec<f64> = (0..FRAME)
            .map(|i| {
                let before = if i == 0 { x[0] } else { x[i - 1] };
                let w = 0.54 - 0.46 * (2.0 * PI * i as f64 / 399.0).cos();
                (x[i] - 0.97 * before) * w
            })
            .collect();
        let power: Vec<f64> = (0..POINTS / 2)
            .map(|k| {
                let (mut re, mut im) = (0.0, 0.0);
                for (n, v) in windowed.iter().enumerate() {
                    let angle = 2.0 * PI * (k * n) as f64 / POINTS as f64;
                    re += v * angle.cos();
                    im -= v * angle.sin();
                }
                re * re + im * im
            })
            .collect();
        let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
        let (low, high) = (mel(20.0), mel(8000.0));
        let delta = (high - low) / (bands + 1) as f64;
        (0..bands)
            .map(|band| {
                let left = low + band as f64 * delta;
                let energy: f64 = (0..POINTS / 2)
                    .map(|k| {
                        let m = mel(31.25 * k as f64);
                        let up = (m - left) / delta;
                        let down = (left + 2.0 * delta - m) / delta;
                        up.min(down).max(0.0) * power[k]
                    })
                    .sum();
                energy.max(f64::from(f32::EPSILON)).ln()
            })
            .collect()
    }

    #[test]
    fn banks_follow_torchaudios_definition() {
        let mut seed = 5u32;
        let samples: Vec<f32> = (0..1000)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                0.3 * (i as f32 * 0.21).sin() + 0.05 * noise
            })
            .collect();
        let fbank = Fbank::new(80, Window::Hamming);
        assert_eq!(Fbank::frames(samples.len()), 4);
        assert_eq!(Fbank::frames(399), 0);
        let got = fbank.compute(&samples, 32768.0);
        assert_eq!(got.len(), 4 * 80);
        for frame in 0..4 {
            let want = plain(&samples[frame * HOP..], 32768.0, 80);
            for (band, (&a, b)) in got[frame * 80..].iter().zip(&want).enumerate() {
                assert!(
                    (f64::from(a) - b).abs() < 1e-3,
                    "frame {frame}, band {band}: {a} for {b}"
                );
            }
        }
        // Silence is the floor in every band.
        let quiet = fbank.compute(&[0.0; FRAME], 32768.0);
        assert!(quiet.iter().all(|&v| (v - f32::EPSILON.ln()).abs() < 1e-6));
        // Each band less its mean.
        let mut values = got.clone();
        subtract_mean(&mut values, 80);
        for band in 0..80 {
            let sum: f32 = values[band..].iter().step_by(80).sum();
            assert!(sum.abs() < 1e-3);
            assert!((values[band] - got[band] - (values[80 + band] - got[80 + band])).abs() < 1e-4);
        }
    }
}
