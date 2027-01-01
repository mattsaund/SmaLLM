//! The log-mel spectrogram that Whisper's encoder reads, as llama.cpp's
//! `mtmd` computes it.
//!
//! Sound at 16 kHz is cut into frames of 400 samples, 160 apart, each
//! weighed by a Hann window. The power of each frame's spectrum is summed
//! into 80 or 128 bands that are as wide as the ear hears them (the mel
//! scale, by Slaney's formula, as librosa has it), and the log of each sum
//! is taken. Values more than 8 below the largest are raised to that, and
//! all are scaled to about -1 to 1.
//!
//! The sound is padded as Whisper pads it: the first 200 samples mirrored
//! before it, and 30 seconds of silence after it. The encoder reads 30
//! seconds at a time, 3,000 frames, so a sound of up to 30 seconds makes one
//! chunk, of up to a minute two, and so on.
//!
//! Like llama.cpp, the smallest power that is taken the log of is `2^-24`,
//! where Whisper's Python code has `1e-10`. That changes quiet frames in
//! sounds whose loudest band is quiet too.
//!
//! No frame depends on another one, so the threads of a pool share them out.

use std::f64::consts::PI;

use super::fft::{Complex, RealFft};
use crate::threads::{SharedOut, ThreadPool};

/// Samples a second that the spectrogram is made of.
pub const SAMPLE_RATE: u32 = 16_000;

/// Samples of a frame, and between two frames.
const FRAME: usize = 400;
const HOP: usize = 160;

/// Frames in a chunk: 30 seconds.
pub const CHUNK_FRAMES: usize = 3000;

/// The silence after the sound: 30 seconds.
const SILENCE: usize = 30 * SAMPLE_RATE as usize;

/// The smallest power whose log is taken, as llama.cpp has it.
const FLOOR: f32 = 5.960_464_5e-8;

/// Frames that a thread makes at a time, a tenth of a millisecond of work.
const FRAMES_AT_ONCE: usize = 32;

/// What makes the spectrograms of one number of bands.
pub struct LogMel {
    bands: usize,
    /// Each band: the first bin it weighs, and its weights from there on.
    filters: Vec<(usize, Vec<f32>)>,
    window: Vec<f32>,
    fft: RealFft,
}

impl LogMel {
    /// The samples of a frame, and those between the starts of two.
    pub const FRAME: usize = FRAME;
    pub const HOP: usize = HOP;

    /// Spectrograms of `bands` bands, 80 or 128 for Whisper's encoders.
    pub fn new(bands: usize) -> LogMel {
        let bands = bands.clamp(1, 1024);
        // A periodic Hann window, as llama.cpp computes it.
        let window = (0..FRAME)
            .map(|i| {
                let angle = (2.0 * PI * i as f64 / FRAME as f64) as f32;
                (0.5 * (1.0 - angle.cos() as f64)) as f32
            })
            .collect();
        LogMel {
            bands,
            filters: filters(bands),
            window,
            fft: RealFft::new(FRAME),
        }
    }

    /// The number of bands.
    pub fn bands(&self) -> usize {
        self.bands
    }

    /// How many chunks of 30 seconds [`chunks`](Self::chunks) makes of a
    /// sound of `samples` samples: as many as its frames fill, and one at
    /// least.
    pub fn chunk_count(samples: usize) -> usize {
        (samples.max(FRAME / 2 + 1) - 1) / HOP / CHUNK_FRAMES + 1
    }

    /// The spectrogram of `samples`, at 16 kHz, in chunks of 30 seconds. A
    /// chunk holds a row of 3,000 frames for each band, band after band,
    /// as the encoder's first convolution reads them.
    pub fn chunks(&self, samples: &[f32], pool: &ThreadPool) -> Vec<Vec<f32>> {
        // A sound shorter than the mirrored start is padded with silence.
        let mut short = Vec::new();
        let samples = if samples.len() <= FRAME / 2 {
            short.extend_from_slice(samples);
            short.resize(FRAME / 2 + 1, 0.0);
            &short[..]
        } else {
            samples
        };
        let n = samples.len();
        // The padded sound: 200 samples mirrored, the sound, then silence.
        let at = |index: usize| -> f32 {
            match index {
                0..200 => samples[FRAME / 2 - index],
                _ => samples.get(index - FRAME / 2).copied().unwrap_or(0.0),
            }
        };
        let frames = (n + SILENCE) / HOP + 1;
        // Frames past this one read only silence.
        let sounding = ((n + FRAME / 2) / HOP + 1).min(frames);
        let chunks = LogMel::chunk_count(n);
        let needed = (chunks * CHUNK_FRAMES).max(sounding);

        let silence = log10(0.0);
        let mut logs = vec![silence; needed * self.bands];
        self.by_band(pool, &mut logs, sounding, &|index, j| at(index * HOP + j));
        // Whisper's scaling, with the largest value of every frame.
        let mut top = logs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if frames > needed {
            top = top.max(silence);
        }
        let low = top - 8.0;
        for value in &mut logs {
            *value = (value.max(low) + 4.0) / 4.0;
        }
        (0..chunks)
            .map(|chunk| {
                let start = chunk * CHUNK_FRAMES;
                let rows = logs.chunks_exact(needed);
                let rows = rows.flat_map(|row| &row[start..start + CHUNK_FRAMES]);
                rows.copied().collect()
            })
            .collect()
    }
}

impl LogMel {
    /// The spectrograms of pieces of `seconds` of `samples`, as
    /// `Dots3NoteFeatureExtractor` makes them for Higgs Audio and llama.cpp
    /// follows: each piece mirrored by 200 samples before it, and after it
    /// too where it is whole, its own frames (one every 160 samples of it),
    /// and Whisper's scaling over them. Each is band after band, a row of
    /// its frames each, with the count of frames. Pieces shorter than a
    /// frame are left out.
    pub fn pieces(
        &self,
        samples: &[f32],
        seconds: usize,
        pool: &ThreadPool,
    ) -> Vec<(Vec<f32>, usize)> {
        let size = (seconds * SAMPLE_RATE as usize).max(HOP);
        let pad = FRAME / 2;
        let mut out = Vec::new();
        for piece in samples.chunks(size) {
            let n = piece.len();
            let frames = n / HOP;
            if frames == 0 {
                continue;
            }
            let mut padded = vec![0.0f32; n + 2 * pad];
            for (i, value) in padded.iter_mut().take(pad).enumerate() {
                *value = piece.get(pad - i).copied().unwrap_or(0.0);
            }
            padded[pad..pad + n].copy_from_slice(piece);
            if n == size {
                for i in 0..pad {
                    padded[n + pad + i] = n.checked_sub(2 + i).map_or(0.0, |at| piece[at]);
                }
            }
            let mut logs = vec![0.0f32; frames * self.bands];
            self.by_band(pool, &mut logs, frames, &|index, j| {
                padded.get(index * HOP + j).copied().unwrap_or(0.0)
            });
            let top = logs.iter().fold(-1e20f64, |top, &v| top.max(f64::from(v))) - 8.0;
            for value in &mut logs {
                *value = ((f64::from(*value).max(top) + 4.0) / 4.0) as f32;
            }
            out.push((logs, frames));
        }
        out
    }

    /// The spectrogram that Qwen3-ASR reads, as `WhisperFeatureExtractor`
    /// makes it without truncation and llama.cpp follows: 200 samples
    /// mirrored before the sound and after it, a frame every 160 samples
    /// with the last one left out, and Whisper's scaling over the frames
    /// kept, in double precision. Band after band, a row of `frames` each.
    pub fn centered(&self, samples: &[f32], pool: &ThreadPool) -> (Vec<f32>, usize) {
        self.centered_under(samples, None, pool)
    }

    /// [`centered`](Self::centered) scaled as if its largest log were
    /// `peak`, as Voxtral Realtime's feature extractor scales every sound
    /// (its `global_log_mel_max`), whatever its own loudest band.
    pub fn centered_peak(
        &self,
        samples: &[f32],
        peak: f64,
        pool: &ThreadPool,
    ) -> (Vec<f32>, usize) {
        self.centered_under(samples, Some(peak), pool)
    }

    /// The centered spectrogram, scaled under `peak`, or under its own
    /// largest log where it is not given.
    fn centered_under(
        &self,
        samples: &[f32],
        peak: Option<f64>,
        pool: &ThreadPool,
    ) -> (Vec<f32>, usize) {
        let n = samples.len();
        let pad = FRAME / 2;
        // The padded sound: the start and the end mirrored, without their
        // first and last samples, and silence where a short sound has none.
        let at = |index: usize| -> f32 {
            if index < pad {
                samples.get(pad - index).copied().unwrap_or(0.0)
            } else if index < pad + n {
                samples[index - pad]
            } else {
                let back = index - pad - n + 2;
                n.checked_sub(back)
                    .and_then(|i| samples.get(i))
                    .copied()
                    .unwrap_or(0.0)
            }
        };
        let total = n + 2 * pad;
        let all = if total >= FRAME {
            (total - FRAME) / HOP + 1
        } else {
            0
        };
        let frames = (n / HOP).min(all.saturating_sub(1)).max(1);
        let mut logs = vec![log10(0.0); frames * self.bands];
        self.by_band(pool, &mut logs, frames.min(all), &|index, j| {
            at(index * HOP + j)
        });
        let peak = peak.unwrap_or_else(|| {
            logs.iter()
                .fold(f64::MIN, |top, &value| top.max(f64::from(value)))
        });
        scale_under(peak, &mut logs);
        (logs, frames)
    }

    /// The spectrogram of a sound that comes in pieces: `frames` frames, the
    /// first of which begins with the first of `samples` and each one
    /// [`HOP`](Self::HOP) samples after the one before it. Silence follows the
    /// samples. A frame's bands lie side by side, frame after frame, scaled as
    /// [`centered_peak`](Self::centered_peak) scales them.
    pub fn following(
        &self,
        samples: &[f32],
        frames: usize,
        peak: f64,
        pool: &ThreadPool,
    ) -> Vec<f32> {
        let mut logs = vec![0.0f32; frames * self.bands];
        pool.fill(&mut logs, FRAMES_AT_ONCE * self.bands, &|piece, logs| {
            let mut scratch = Scratch::new(FRAME);
            for (index, out) in logs.chunks_exact_mut(self.bands).enumerate() {
                let start = (piece * FRAMES_AT_ONCE + index) * HOP;
                let sample = |j: usize| samples.get(start + j).copied().unwrap_or(0.0);
                self.frame(&mut scratch, sample, out);
            }
        });
        scale_under(peak, &mut logs);
        logs
    }

    /// Computes the first `frames` frames of `logs`, which has a row for each band.
    /// `sample` gives the samples of a frame, by its number.
    fn by_band(
        &self,
        pool: &ThreadPool,
        logs: &mut [f32],
        frames: usize,
        sample: &(dyn Fn(usize, usize) -> f32 + Sync),
    ) {
        by_band(
            pool,
            logs,
            (self.bands, frames),
            FRAME,
            &|scratch, index, out| {
                self.frame(scratch, |j| sample(index, j), out);
            },
        );
    }

    /// The log of each band of one frame, whose samples `sample` gives.
    fn frame(&self, scratch: &mut Scratch, sample: impl Fn(usize) -> f32, out: &mut [f32]) {
        for (j, value) in scratch.frame.iter_mut().enumerate() {
            *value = sample(j) * self.window[j];
        }
        self.fft.forward(&scratch.frame, &mut scratch.spectrum);
        for (power, bin) in scratch.power.iter_mut().zip(&scratch.spectrum) {
            *power = bin.norm();
        }
        for (out, (first, weights)) in out.iter_mut().zip(&self.filters) {
            let bins = &scratch.power[*first..*first + weights.len()];
            let sum: f32 = bins.iter().zip(weights).map(|(p, w)| p * w).sum();
            *out = log10(sum);
        }
    }
}

/// What a frame's spectrum is computed in.
struct Scratch {
    frame: Vec<f32>,
    spectrum: Vec<Complex>,
    power: Vec<f32>,
}

impl Scratch {
    /// For frames of `size` samples.
    fn new(size: usize) -> Scratch {
        Scratch {
            frame: vec![0.0; size],
            spectrum: vec![Complex::default(); size / 2 + 1],
            power: vec![0.0; size / 2 + 1],
        }
    }
}

/// Makes the first `frames` frames of a spectrogram on the threads of `pool`. `out` has a
/// row for each of the `bands`, and `each` gives the values of a frame by its number, one
/// for each band. It works in what the spectrum of `size` samples takes.
fn by_band(
    pool: &ThreadPool,
    out: &mut [f32],
    (bands, frames): (usize, usize),
    size: usize,
    each: &(dyn Fn(&mut Scratch, usize, &mut [f32]) + Sync),
) {
    if bands == 0 {
        return;
    }
    let width = out.len() / bands;
    assert!(frames <= width, "a row has a place for every frame");
    let at = SharedOut(out.as_mut_ptr());
    pool.ranges(frames, FRAMES_AT_ONCE, &|range| {
        let mut scratch = Scratch::new(size);
        let mut values = vec![0.0f32; range.len() * bands];
        for (index, values) in range.clone().zip(values.chunks_exact_mut(bands)) {
            each(&mut scratch, index, values);
        }
        for band in 0..bands {
            // SAFETY: the places lie in the row of this band, and the ranges of frames are
            // disjoint.
            let row = unsafe { at.slice(band * width + range.start, range.len()) };
            let values = values[band..].iter().step_by(bands);
            row.iter_mut()
                .zip(values)
                .for_each(|(to, &value)| *to = value);
        }
    });
}

/// The log of ten of a power, floored: the natural log times the log of e in single
/// precision, as llama.cpp has it.
fn log10(power: f32) -> f32 {
    power.max(FLOOR).ln() * std::f32::consts::LOG10_E
}

/// Whisper's scaling of logs whose largest is `peak`, in double precision.
fn scale_under(peak: f64, logs: &mut [f32]) {
    let top = peak - 8.0;
    for value in logs {
        *value = ((f64::from(*value).max(top) + 4.0) / 4.0) as f32;
    }
}

/// The mel filters of `bands` bands over the 201 bins of a frame of 400
/// samples at 16 kHz: triangles from one band's center to the next one's,
/// on Slaney's mel scale, each scaled so that its area is the same.
fn filters(bands: usize) -> Vec<(usize, Vec<f32>)> {
    mel_filters(bands, FRAME, SAMPLE_RATE, Scale::Slaney, true)
}

/// A Hann window of `length` samples as llama.cpp's `fill_hann_window`
/// makes it: periodic, or symmetric as NeMo's.
pub fn hann(length: usize, periodic: bool) -> Vec<f32> {
    let span = match periodic {
        true => length,
        false => length.saturating_sub(1).max(1),
    };
    (0..length)
        .map(|i| {
            let angle = (2.0 * PI * i as f64 / span as f64) as f32;
            (0.5 * (1.0 - f64::from(angle.cos()))) as f32
        })
        .collect()
}

/// How a mel scale measures a frequency.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Scale {
    /// Slaney's, as librosa has it: linear below 1 kHz, logarithmic above.
    Slaney,
    /// HTK's: `2595 log10(1 + hz / 700)`.
    Htk,
}

/// The mel filters of `bands` bands over the `fft / 2 + 1` bins of a frame
/// of `fft` samples at `rate`, from nothing to half the rate, as llama.cpp's
/// `fill_mel_filterbank_matrix` makes them in double precision: triangles
/// from one band's center to the next one's, scaled so that their areas
/// are the same where `equal_area` is set. Each band is the first bin it
/// weighs and its weights from there on.
pub fn mel_filters(
    bands: usize,
    fft: usize,
    rate: u32,
    scale: Scale,
    equal_area: bool,
) -> Vec<(usize, Vec<f32>)> {
    mel_filters_to(bands, fft, rate, f64::from(rate) / 2.0, scale, equal_area)
}

/// [`mel_filters`] from nothing to `high` Hz, as librosa's `fmax` sets the
/// top of the highest band.
pub fn mel_filters_to(
    bands: usize,
    fft: usize,
    rate: u32,
    high: f64,
    scale: Scale,
    equal_area: bool,
) -> Vec<(usize, Vec<f32>)> {
    const MIN_LOG_HZ: f64 = 1000.0;
    const LINEAR: f64 = 3.0 / 200.0;
    let min_log_mel = MIN_LOG_HZ * LINEAR;
    let log_step = 6.4f64.ln() / 27.0;
    let to_mel = |hz: f64| match (scale, hz < MIN_LOG_HZ) {
        (Scale::Htk, _) => 2595.0 * (1.0 + hz / 700.0).log10(),
        (Scale::Slaney, true) => hz * LINEAR,
        (Scale::Slaney, false) => min_log_mel + (hz / MIN_LOG_HZ).ln() / log_step,
    };
    let to_hz = |mel: f64| match (scale, mel < min_log_mel) {
        (Scale::Htk, _) => 700.0 * (10f64.powf(mel / 2595.0) - 1.0),
        (Scale::Slaney, true) => mel / LINEAR,
        (Scale::Slaney, false) => MIN_LOG_HZ * ((mel - min_log_mel) * log_step).exp(),
    };
    let top = to_mel(high);
    let edges: Vec<f64> = (0..bands + 2)
        .map(|i| to_hz(top * i as f64 / (bands + 1) as f64))
        .collect();
    let step = rate as f64 / fft as f64;
    (0..bands)
        .map(|band| {
            let (left, center, right) = (edges[band], edges[band + 1], edges[band + 2]);
            let area = match equal_area {
                true => 2.0 / (right - left).max(1e-30),
                false => 1.0,
            };
            let weight = |bin: usize| {
                let hz = bin as f64 * step;
                let rise = (hz - left) / (center - left).max(1e-30);
                let fall = (right - hz) / (right - center).max(1e-30);
                let w = match hz {
                    hz if hz >= left && hz <= center => rise,
                    hz if hz > center && hz <= right => fall,
                    _ => 0.0,
                };
                (w * area) as f32
            };
            let bins = 0..=fft / 2;
            let first = bins.clone().find(|&bin| weight(bin) != 0.0).unwrap_or(0);
            let last = bins.rev().find(|&bin| weight(bin) != 0.0).unwrap_or(first);
            (first, (first..=last).map(weight).collect())
        })
        .collect()
}

/// A spectrogram on a mel scale, its natural log taken, as llama.cpp's
/// `log_mel_spectrogram` makes it with `use_natural_log`: frames of `fft`
/// samples, `hop` apart, weighed by a window as long, of powers or of
/// magnitudes, floored before the log.
pub struct MagnitudeMel {
    fft: RealFft,
    window: Vec<f32>,
    hop: usize,
    filters: Vec<(usize, Vec<f32>)>,
    /// Whether the magnitudes are summed into the bands, rather than the
    /// powers (`use_magnitude`).
    magnitude: bool,
    /// The floor of the values whose log is taken: the least of them, or
    /// added to each where `add_floor` is set (`mel_floor_add`).
    floor: f32,
    add_floor: bool,
    /// Whether the logs are natural ones, or of ten.
    natural: bool,
}

impl MagnitudeMel {
    /// Frames of `fft` samples with a periodic Hann window of `window`
    /// samples at their start, as llama.cpp computes it for Gemma 4 in
    /// single precision, of magnitudes floored at `floor`.
    pub fn new(
        fft: usize,
        window: usize,
        hop: usize,
        filters: Vec<(usize, Vec<f32>)>,
        floor: f32,
    ) -> MagnitudeMel {
        let mut weights = vec![0.0f32; fft];
        for (i, weight) in weights.iter_mut().take(window).enumerate() {
            let angle = (2.0 * std::f32::consts::PI * i as f32) / window as f32;
            *weight = 0.5 - 0.5 * angle.cos();
        }
        MagnitudeMel {
            fft: RealFft::new(fft),
            window: weights,
            hop: hop.max(1),
            filters,
            magnitude: true,
            floor,
            add_floor: false,
            natural: true,
        }
    }

    /// Frames of `fft` samples of powers, weighed by `window` in their
    /// middle, with `floor` added before the log: NeMo's spectrogram, as
    /// llama.cpp's Conformer reads it.
    pub fn of_power(
        fft: usize,
        window: &[f32],
        hop: usize,
        filters: Vec<(usize, Vec<f32>)>,
        floor: f32,
    ) -> MagnitudeMel {
        let mut weights = vec![0.0f32; fft];
        let start = fft.saturating_sub(window.len()) / 2;
        for (weight, &value) in weights[start..].iter_mut().zip(window) {
            *weight = value;
        }
        MagnitudeMel {
            fft: RealFft::new(fft),
            window: weights,
            hop: hop.max(1),
            filters,
            magnitude: false,
            floor,
            add_floor: true,
            natural: true,
        }
    }

    /// The same, with the floor the least of the values rather than added
    /// to them.
    pub fn clamped(mut self) -> MagnitudeMel {
        self.add_floor = false;
        self
    }

    /// The same, with logs of ten, as llama.cpp takes them: the natural
    /// log times one over the natural log of ten, in single precision.
    pub fn log10(mut self) -> MagnitudeMel {
        self.natural = false;
        self
    }

    /// The log-mel values of the first `frames` frames of `samples`, band
    /// after band, a row of `frames` each. Frames past the samples read
    /// zeros.
    pub fn frames(&self, samples: &[f32], frames: usize, pool: &ThreadPool) -> Vec<f32> {
        let n = self.fft.size();
        let bands = self.filters.len();
        let mut out = vec![0.0f32; bands * frames];
        by_band(
            pool,
            &mut out,
            (bands, frames),
            n,
            &|scratch, index, out| {
                self.frame(scratch, samples.get(index * self.hop..).unwrap_or(&[]), out);
            },
        );
        out
    }

    /// The values of the bands of one frame, whose samples are the first of `samples`.
    fn frame(&self, scratch: &mut Scratch, samples: &[f32], out: &mut [f32]) {
        for (j, value) in scratch.frame.iter_mut().enumerate() {
            *value = samples.get(j).copied().unwrap_or(0.0) * self.window[j];
        }
        self.fft.forward(&scratch.frame, &mut scratch.spectrum);
        for (value, bin) in scratch.power.iter_mut().zip(&scratch.spectrum) {
            *value = match self.magnitude {
                true => bin.norm().sqrt(),
                false => bin.norm(),
            };
        }
        for (out, (first, weights)) in out.iter_mut().zip(&self.filters) {
            let bins = &scratch.power[*first..*first + weights.len()];
            let sum: f32 = bins.iter().zip(weights).map(|(m, w)| m * w).sum();
            let floored = match self.add_floor {
                true => sum + self.floor,
                false => sum.max(self.floor),
            };
            *out = match self.natural {
                true => floored.ln(),
                false => floored.ln() * (1.0 / 10f32.ln()),
            };
        }
    }
}

/// The energies of a sound in mel bands, its ends mirrored, in double
/// precision and without a log: what PyTorch's `stft` with
/// `pad_mode="reflect"` and a mel basis give, and librosa's. The encoders
/// that read them take logs of their own.
pub struct MirroredMel {
    fft: RealFft,
    window: Vec<f32>,
    hop: usize,
    /// The samples before the first that the first frame starts at.
    lead: usize,
    filters: Vec<(usize, Vec<f32>)>,
}

impl MirroredMel {
    /// Frames of `fft` samples under a periodic Hann window, `hop` apart, the
    /// first `lead` samples before the sound starts.
    pub fn new(
        fft: usize,
        hop: usize,
        lead: usize,
        filters: Vec<(usize, Vec<f32>)>,
    ) -> MirroredMel {
        MirroredMel {
            fft: RealFft::new(fft),
            window: hann(fft, true),
            hop,
            lead,
            filters,
        }
    }

    /// The energies of the first `frames` frames of `samples`, a row of bands
    /// for each. `of` makes of the power of a bin what the bands add up: the
    /// power itself, or its root.
    pub fn frames(&self, samples: &[f32], frames: usize, of: impl Fn(f32) -> f32) -> Vec<f64> {
        let size = self.fft.size();
        let bands = self.filters.len();
        let mut out = vec![0.0f64; frames * bands];
        if samples.is_empty() {
            return out;
        }
        let mut frame = vec![0.0f32; size];
        let mut spectrum = vec![Complex::default(); size / 2 + 1];
        for (index, row) in out.chunks_exact_mut(bands).enumerate() {
            let start = (index * self.hop) as isize - self.lead as isize;
            for (i, value) in frame.iter_mut().enumerate() {
                *value = samples[mirrored(start + i as isize, samples.len())] * self.window[i];
            }
            self.fft.forward(&frame, &mut spectrum);
            for (value, (first, weights)) in row.iter_mut().zip(&self.filters) {
                let bins = weights.iter().zip(&spectrum[*first..]);
                *value = bins
                    .map(|(&weight, bin)| f64::from(weight * of(bin.norm())))
                    .sum();
            }
        }
        out
    }
}

/// The place of sample `at` in `n` samples that are mirrored at both ends,
/// as PyTorch's reflection padding has it: the last sample is not repeated.
fn mirrored(at: isize, n: usize) -> usize {
    let last = n as isize - 1;
    let mut at = at.abs();
    if at > last {
        at = 2 * last - at;
    }
    at.clamp(0, last.max(0)) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The spectrogram by its definition, without its chunks and scaling:
    /// each frame's power through a plain transform, and full filters.
    fn plain(samples: &[f32], bands: usize, frames: usize) -> Vec<f64> {
        let mel = LogMel::new(bands);
        let mut padded: Vec<f64> = (1..=200).rev().map(|i| samples[i] as f64).collect();
        padded.extend(samples.iter().map(|&s| s as f64));
        padded.resize(padded.len() + SILENCE + 200, 0.0);
        let mut logs = vec![0.0; bands * frames];
        for index in 0..frames {
            let frame = &padded[index * HOP..index * HOP + FRAME];
            for (band, (first, weights)) in mel.filters.iter().enumerate() {
                let mut sum = 0.0;
                for (offset, &w) in weights.iter().enumerate() {
                    let k = first + offset;
                    let (mut re, mut im) = (0.0, 0.0);
                    for (j, x) in frame.iter().enumerate() {
                        let angle = 2.0 * PI * ((j * k) % FRAME) as f64 / FRAME as f64;
                        let x = x * mel.window[j] as f64;
                        re += x * angle.cos();
                        im -= x * angle.sin();
                    }
                    sum += (re * re + im * im) * w as f64;
                }
                logs[band * frames + index] = sum.max(FLOOR as f64).log10();
            }
        }
        logs
    }

    #[test]
    fn filters_are_slaneys() {
        let filters = filters(80);
        assert_eq!(filters.len(), 80);
        // The first band rises from 0 to 37 Hz and falls to 74 Hz, so it
        // weighs one bin, that of 40 Hz, by its fall times two over 74 Hz.
        assert_eq!(filters[0].0, 1);
        assert_eq!(filters[0].1.len(), 1);
        assert!(
            (filters[0].1[0] - 0.024_86).abs() < 1e-5,
            "{:?}",
            filters[0]
        );
        // The bands climb, and their weights are positive.
        assert!(filters.windows(2).all(|pair| pair[0].0 <= pair[1].0));
        assert!(
            filters
                .iter()
                .all(|(_, weights)| weights.iter().all(|&w| w > 0.0))
        );
        assert_eq!(LogMel::new(128).bands(), 128);
    }

    #[test]
    fn spectrograms_follow_their_definition() {
        // A tone and some noise, so that every band has some power.
        let mut seed = 7u32;
        let samples: Vec<f32> = (0..20_000)
            .map(|i| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let noise = (seed >> 16) as f32 / 65_536.0 - 0.5;
                let t = i as f32 / SAMPLE_RATE as f32;
                0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin() + 0.1 * noise
            })
            .collect();
        let mel = LogMel::new(80);
        let chunks = mel.chunks(&samples, &ThreadPool::new(2));
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), 80 * CHUNK_FRAMES);
        let frames = 140;
        let want = plain(&samples, 80, frames);
        let top = want.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for band in 0..80 {
            for index in 0..frames {
                let want = (want[band * frames + index].max(top - 8.0) + 4.0) / 4.0;
                let got = chunks[0][band * CHUNK_FRAMES + index] as f64;
                assert!((got - want).abs() < 1e-4, "{band} {index}: {got} {want}");
            }
        }
        // The silence after the sound is at the bottom of the range.
        let quiet = (top - 8.0 + 4.0) / 4.0;
        assert!((chunks[0][CHUNK_FRAMES - 1] as f64 - quiet).abs() < 1e-5);
    }

    #[test]
    fn long_and_short_sounds_make_whole_chunks() {
        let mel = LogMel::new(80);
        for (samples, chunks) in [
            (0, 1),
            (1, 1),
            (200, 1),
            (480_000, 1),
            (480_160, 2),
            (1_000_000, 3),
        ] {
            let sound = vec![0.25; samples];
            let made = mel.chunks(&sound, &ThreadPool::new(1));
            assert_eq!(made.len(), chunks, "{samples}");
            assert_eq!(LogMel::chunk_count(samples), chunks, "{samples}");
            assert!(made.iter().all(|chunk| chunk.len() == 80 * CHUNK_FRAMES));
            assert!(made.iter().flatten().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn a_sound_that_follows_has_the_frames_of_the_whole() {
        let mel = LogMel::new(80);
        let samples = crate::testing::Rng(3).floats(8000, -0.5, 0.5);
        let pool = ThreadPool::new(2);
        let (whole, frames) = mel.centered_peak(&samples, 1.5, &pool);
        // A frame is centered on its place, and the third is the first that
        // begins after the sound does.
        let first = 2;
        let after = &samples[first * HOP - FRAME / 2..];
        let count = frames - 2 * first;
        let following = mel.following(after, count, 1.5, &pool);
        for index in 0..count {
            for band in 0..80 {
                let want = whole[band * frames + first + index];
                let got = following[index * 80 + band];
                assert!(got == want, "frame {index}, band {band}: {got} {want}");
            }
        }
        // Silence follows the last sample.
        let quiet = mel.following(&samples[..100], 3, 1.5, &pool);
        let floor = ((1.5f64 - 8.0 + 4.0) / 4.0) as f32;
        assert!(quiet[..80].iter().any(|&value| value > floor));
        assert!(quiet[80..].iter().all(|&value| value == floor));
    }

    #[test]
    fn threads_make_what_one_makes() {
        // 101 frames, which are no whole number of pieces.
        let samples = crate::testing::Rng(4).floats(101 * HOP, -0.5, 0.5);
        let (one, four) = (ThreadPool::new(1), ThreadPool::new(4));
        let mel = LogMel::new(80);
        assert!(mel.chunks(&samples, &one) == mel.chunks(&samples, &four));
        assert!(mel.pieces(&samples, 1, &one) == mel.pieces(&samples, 1, &four));
        assert!(mel.centered(&samples, &one) == mel.centered(&samples, &four));
        let following = |pool: &ThreadPool| mel.following(&samples, 103, 1.5, pool);
        assert!(following(&one) == following(&four));
        let filters = || mel_filters(40, 512, SAMPLE_RATE, Scale::Htk, false);
        for mel in [
            MagnitudeMel::new(512, 320, HOP, filters(), 1e-3),
            MagnitudeMel::of_power(512, &hann(400, false), HOP, filters(), 1e-6).log10(),
        ] {
            // The last frames begin after the sound.
            let frames = |pool: &ThreadPool| mel.frames(&samples, 105, pool);
            let made = frames(&four);
            assert!(frames(&one) == made);
            assert!(made.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn ends_are_mirrored_as_pytorch_does() {
        assert_eq!(mirrored(-3, 10), 3);
        assert_eq!(mirrored(0, 10), 0);
        assert_eq!(mirrored(9, 10), 9);
        assert_eq!(mirrored(10, 10), 8);
        assert_eq!(mirrored(12, 10), 6);
        assert_eq!(mirrored(-5, 1), 0);
    }

    #[test]
    fn bands_end_where_they_are_told_to() {
        let last = |filters: &[(usize, Vec<f32>)]| {
            let (first, weights) = filters.last().unwrap();
            (first + weights.len() - 1) as f64 * 24_000.0 / 1920.0
        };
        let low = mel_filters_to(80, 1920, 24_000, 8_000.0, Scale::Slaney, true);
        assert!(last(&low) <= 8_000.0 && last(&low) > 7_900.0);
        let whole = mel_filters(80, 1920, 24_000, Scale::Slaney, true);
        assert!(last(&whole) > 11_900.0);
    }

    #[test]
    fn a_tone_is_in_the_band_it_belongs_to() {
        // 1 kHz is mel 15 of Slaney's scale. Every frame has it, those at
        // the ends as well, where a sound that is mirrored goes on.
        let tone: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * PI * 1000.0 * i as f64 / 16_000.0).cos() as f32)
            .collect();
        let filters = mel_filters(40, 400, 16_000, Scale::Slaney, true);
        let mel = MirroredMel::new(400, 160, 200, filters);
        let rows = mel.frames(&tone, 101, |power| power);
        let loudest = |row: &[f64]| (0..40).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
        let band = loudest(&rows[50 * 40..51 * 40]);
        for row in rows.chunks_exact(40) {
            assert_eq!(loudest(row), band);
        }
    }
}
