//! Sound at another rate: each new sample is read off the old ones through
//! a low-pass filter, a sinc under a window.
//!
//! The filter lets through what both rates can hold, and cuts what lies
//! above the lower rate's highest frequency, which would otherwise come back
//! as noise. Rates in a simple ratio, as 48 or 44.1 kHz to 16 kHz are, need
//! the filter at a few offsets only, which are computed once. Other ratios
//! take the nearest of 4,096 offsets, a 4,096th of a sample from the exact
//! one at most, so that no rate makes the work grow.
//!
//! [`torchaudio`] is the shorter filter that PyTorch's own library uses, and
//! [`kaiser_best`] a long one of librosa's, for the encoders whose own code
//! hears sound through them.

use std::f64::consts::PI;

use crate::pulse;

/// How the old samples around a new one are weighed: by a sinc under a window.
struct Filter {
    /// The cutoff, as a share of the lower of the two highest frequencies.
    /// The rest of the way is where the filter falls.
    cutoff: f64,
    /// Zero crossings of the sinc on each side of its center, up to where the
    /// window ends.
    crossings: f64,
    /// The window at a share of the way from the center, 0, to its end, 1.
    window: fn(f64) -> f64,
    /// Whether the window ends at a whole number of old samples and the
    /// weights are made to add up to one. PyTorch's do neither.
    even: bool,
}

/// The filter of [`resample`].
const OWN: Filter = Filter {
    cutoff: 0.94,
    crossings: 16.0,
    window: hann,
    even: true,
};

/// The filter of torchaudio's `Resample` as it is by default.
const TORCHAUDIO: Filter = Filter {
    cutoff: 0.99,
    crossings: 6.0,
    window: hann,
    even: false,
};

/// The filter that librosa calls `kaiser_best`, as torchaudio computes it.
const KAISER_BEST: Filter = Filter {
    cutoff: 0.9475937167399596,
    crossings: 64.0,
    window: kaiser,
    even: false,
};

/// The most offsets for which the filter is kept in a table.
const TABLED: u64 = 4096;

/// `samples` at `from` samples a second, as `to` samples a second.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    through(&OWN, samples, from, to)
}

/// `samples` at `from` samples a second, as `to`, as torchaudio's `Resample`
/// makes them by default. Its filter falls slowly: more of the highest
/// frequencies goes than with [`resample`], and a little of what is too high
/// comes back. An encoder whose top bands lie there tells the two apart.
pub fn torchaudio(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    through(&TORCHAUDIO, samples, from, to)
}

/// `samples` at `from` samples a second, as `to`, through librosa's filter
/// `kaiser_best`, which keeps nearly all that both rates can hold and lets
/// nothing back in. The recordings that Reverb was trained on went through it.
pub fn kaiser_best(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    through(&KAISER_BEST, samples, from, to)
}

/// `samples` at `from` samples a second, as `to`, through `filter`.
fn through(filter: &Filter, samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || from == 0 || to == 0 || samples.is_empty() {
        return samples.to_vec();
    }
    let mut resampler = Resampler::with(filter, from, to);
    let mut out = resampler.push(samples);
    out.extend(resampler.finish());
    out
}

/// A sound that comes in piece by piece at one rate, made into one at another.
/// The new samples are those that [`resample`] makes of the whole, however the
/// old ones are cut. Each comes once the filter has all the old samples around
/// it, a few hundredths of a second late.
pub struct Resampler {
    /// Places are counted in parts of an old sample, `up` parts to each. A
    /// new sample is `down` parts from the one before it.
    up: u64,
    down: u64,
    /// Old samples on each side of a new one that the filter weighs.
    half: usize,
    /// The filter at each offset in the table, one row of weights for each.
    /// Empty where the rates are the same.
    table: Vec<f32>,
    phases: u64,
    /// The old samples that are still needed, and how many came before them.
    kept: Vec<f32>,
    gone: usize,
    /// How many new samples were made.
    made: u64,
}

impl Resampler {
    /// Makes `to` samples a second of `from`.
    pub fn new(from: u32, to: u32) -> Resampler {
        Resampler::with(&OWN, from, to)
    }

    /// Makes `to` samples a second of `from`, through `filter`.
    fn with(filter: &Filter, from: u32, to: u32) -> Resampler {
        let same = from == to || from == 0 || to == 0;
        let common = gcd(from, to).max(1);
        let (up, down) = match same {
            true => (1, 1),
            false => ((to / common) as u64, (from / common) as u64),
        };
        // In cycles per old sample, where half a cycle is the highest there is.
        let cutoff = filter.cutoff * (up as f64 / down as f64).min(1.0);
        let reach = filter.crossings / cutoff;
        let half = reach.ceil() as usize;
        let reach = if filter.even { half as f64 } else { reach };
        // The weights of the old samples around a new one, at `offset` of the
        // way from one old sample to the next.
        let weights = |offset: f64, out: &mut [f32]| {
            let mut sum = 0.0;
            for (tap, weight) in out.iter_mut().enumerate() {
                let distance = tap as f64 + 1.0 - half as f64 - offset;
                let x = cutoff * distance;
                let sinc = if x.abs() < 1e-12 {
                    1.0
                } else {
                    (PI * x).sin() / (PI * x)
                };
                let window = (filter.window)((distance / reach).clamp(-1.0, 1.0));
                let value = cutoff * sinc * window;
                *weight = value as f32;
                sum += value;
            }
            if filter.even {
                out.iter_mut()
                    .for_each(|weight| *weight = (*weight as f64 / sum) as f32);
            }
        };
        let phases = up.min(TABLED);
        let mut table = Vec::new();
        if !same {
            table.resize(phases as usize * 2 * half, 0.0);
            for (phase, row) in table.chunks_exact_mut(2 * half).enumerate() {
                weights(phase as f64 / phases as f64, row);
            }
        }
        Resampler {
            up,
            down,
            half,
            table,
            phases,
            kept: Vec::new(),
            gone: 0,
            made: 0,
        }
    }

    /// Takes `samples` more, and gives the new ones that can be made now.
    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if self.table.is_empty() {
            return samples.to_vec();
        }
        self.kept.extend_from_slice(samples);
        let old = self.gone + self.kept.len();
        // The last new sample whose old ones are all here.
        let mut out = Vec::new();
        while self.place(self.made).0 + 1 + self.half <= old {
            pulse::beat_at(out.len(), 4096);
            out.push(self.sample(self.made));
            self.made += 1;
        }
        // The old samples before the next one's go.
        let first = (self.place(self.made).0 + 1).saturating_sub(self.half);
        let over = first.min(old).saturating_sub(self.gone);
        self.kept.drain(..over);
        self.gone += over;
        out
    }

    /// The new samples that are left at the end of the sound, after which
    /// there is silence. Then another may start.
    pub fn finish(&mut self) -> Vec<f32> {
        let old = (self.gone + self.kept.len()) as u64;
        let count = (old * self.up).div_ceil(self.down);
        let out = match self.table.is_empty() {
            true => Vec::new(),
            false => (self.made..count).map(|index| self.sample(index)).collect(),
        };
        self.kept.clear();
        (self.gone, self.made) = (0, 0);
        out
    }

    /// Where the new sample `index` is: the old sample at it or before it,
    /// and the row of the table nearest to the way from there to the next.
    fn place(&self, index: u64) -> (usize, usize) {
        let place = index * self.down;
        let whole = (place / self.up) as usize;
        let phase = ((place % self.up) * self.phases + self.up / 2) / self.up;
        // It may be nearest to the next old sample itself.
        match phase == self.phases {
            true => (whole + 1, 0),
            false => (whole, phase as usize),
        }
    }

    /// The new sample `index`, from the old ones around it as far as there
    /// are.
    fn sample(&self, index: u64) -> f32 {
        let (whole, phase) = self.place(index);
        let taps = 2 * self.half;
        let row = &self.table[phase * taps..][..taps];
        // The old samples from `whole + 1 - half` on.
        let first = (whole + 1).saturating_sub(self.half);
        let skip = first + self.half - (whole + 1);
        let end = (whole + 1 + self.half).min(self.gone + self.kept.len());
        let near = first - self.gone..end.max(first) - self.gone;
        let near = self.kept.get(near).unwrap_or_default();
        near.iter().zip(&row[skip..]).map(|(s, w)| s * w).sum()
    }
}

/// The Hann window.
fn hann(way: f64) -> f64 {
    0.5 * (1.0 + (PI * way).cos())
}

/// The Kaiser window of [`KAISER_BEST`].
fn kaiser(way: f64) -> f64 {
    const BETA: f64 = 14.769656459379392;
    bessel_i0(BETA * (1.0 - way * way).sqrt()) / bessel_i0(BETA)
}

/// The modified Bessel function of the first kind and order zero, by its
/// series: the arguments of a window need a few dozen terms.
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..60 {
        term *= (x / 2.0 / f64::from(k)).powi(2);
        sum += term;
    }
    sum
}

/// The greatest common divisor.
fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, hz: f64, seconds: f64) -> Vec<f32> {
        let n = (rate as f64 * seconds) as usize;
        let step = 2.0 * PI * hz / rate as f64;
        (0..n)
            .map(|i| (0.5 * (step * i as f64).sin()) as f32)
            .collect()
    }

    /// The largest difference from `want`, away from both ends.
    fn error(got: &[f32], want: &[f32]) -> f32 {
        let inner = 200..got.len().min(want.len()) - 200;
        let pairs = got[inner.clone()].iter().zip(&want[inner]);
        pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn tones_keep_their_pitch_and_loudness() {
        for (from, to) in [
            (48_000, 16_000),
            (44_100, 16_000),
            (8_000, 16_000),
            (22_050, 16_000),
        ] {
            let got = resample(&tone(from, 440.0, 0.5), from, to);
            assert_eq!(
                got.len(),
                (from as usize / 2 * to as usize).div_ceil(from as usize)
            );
            let e = error(&got, &tone(to, 440.0, 0.5));
            assert!(e < 2e-3, "{from} to {to}: {e}");
        }
        // Rates in no simple ratio take the nearest offsets of the table.
        for from in [44_099, 767_999] {
            let got = resample(&tone(from, 440.0, 0.2), from, 16_000);
            assert!(error(&got, &tone(16_000, 440.0, 0.2)) < 2e-3, "{from}");
        }
    }

    #[test]
    fn a_stream_is_the_same_however_it_is_cut() {
        let old: Vec<f32> = (0..3000)
            .map(|i| ((i * i) as f32 * 0.37).sin() * 0.7)
            .collect();
        for (from, to) in [
            (48_000, 24_000),
            (16_000, 24_000),
            (44_100, 16_000),
            (44_099, 24_000),
            (24_000, 24_000),
        ] {
            let whole = resample(&old, from, to);
            let mut resampler = Resampler::new(from, to);
            // A second sound after the first starts anew.
            for lengths in [[1, 700, 3, 160], [480, 480, 1, 2]] {
                let (mut got, mut rest, mut turn) = (Vec::new(), &old[..], 0);
                while !rest.is_empty() {
                    let (piece, after) = rest.split_at(rest.len().min(lengths[turn % 4]));
                    got.extend(resampler.push(piece));
                    (rest, turn) = (after, turn + 1);
                }
                // Most of it came while the sound did.
                assert!(got.len() + 60 > whole.len(), "{from} to {to}");
                got.extend(resampler.finish());
                assert_eq!(got, whole, "{from} to {to}");
            }
            assert!(Resampler::new(from, to).finish().is_empty());
        }
    }

    #[test]
    fn what_is_too_high_for_the_new_rate_goes() {
        // 6 kHz fits 16 kHz, and 9 kHz, which would come back at 7 kHz,
        // does not.
        let high = resample(&tone(48_000, 9_000.0, 0.5), 48_000, 16_000);
        let loudest = high[200..high.len() - 200]
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(loudest < 0.01, "{loudest}");
        let kept = resample(&tone(48_000, 6_000.0, 0.5), 48_000, 16_000);
        let loudest = kept[200..kept.len() - 200]
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(loudest > 0.45, "{loudest}");
    }

    /// A filter by its name, for the tests' messages.
    type Named = (&'static str, fn(&[f32], u32, u32) -> Vec<f32>);
    /// A window by its definition.
    type Window<'a> = &'a dyn Fn(f64) -> f64;

    #[test]
    fn torchaudios_filters_keep_tones_and_lengths() {
        // The window of each by its definition, over the crossings.
        let hann = |t: f64| (PI * t / 6.0 / 2.0).cos().powi(2);
        // I0(z) is the mean of e^(z cos a) over a turn.
        let i0 = |z: f64| {
            let steps = 1000;
            let at = |i: i32| (z * (PI * (f64::from(i) + 0.5) / f64::from(steps)).cos()).exp();
            (0..steps).map(at).sum::<f64>() / f64::from(steps)
        };
        let beta = 14.769656459379392;
        let kaiser = |t: f64| i0(beta * (1.0 - (t / 64.0).powi(2)).sqrt()) / i0(beta);
        let filters: [(Named, f64, f64, Window); 2] = [
            (("torchaudio", torchaudio), 6.0, 0.99, &hann),
            (
                ("kaiser_best", kaiser_best),
                64.0,
                0.9475937167399596,
                &kaiser,
            ),
        ];
        let old: Vec<f32> = (0..50).map(|i| ((i * i) as f32 * 0.7).sin()).collect();
        for ((name, filter), crossings, rolloff, window) in filters {
            // 44,099 and 24,000 have no common divisor: such rates must not
            // make a table of every place that a new sample can have.
            for (from, to) in [
                (24_000, 16_000),
                (16_000, 24_000),
                (44_100, 16_000),
                (44_099, 24_000),
            ] {
                let got = filter(&tone(from, 440.0, 0.5), from, to);
                let count = (from as usize / 2 * to as usize).div_ceil(from as usize);
                assert_eq!(got.len(), count, "{name}");
                let e = error(&got, &tone(to, 440.0, 0.5));
                assert!(e < 2e-3, "{name}, {from} to {to}: {e}");
            }
            // Every new sample by the definition, from all the old ones.
            for (from, to, down, up) in [(24_000, 16_000, 3.0, 2.0), (16_000, 24_000, 2.0, 3.0)] {
                let cutoff = f64::min(up, down) * rolloff;
                for (i, got) in filter(&old, from, to).into_iter().enumerate() {
                    let weigh = |(k, &value): (usize, &f32)| {
                        let t = (k as f64 / down - i as f64 / up) * cutoff;
                        let sinc = if t == 0.0 {
                            1.0
                        } else {
                            (PI * t).sin() / (PI * t)
                        };
                        let window = if t.abs() < crossings { window(t) } else { 0.0 };
                        f64::from(value) * sinc * window * cutoff / down
                    };
                    let want: f64 = old.iter().enumerate().map(weigh).sum();
                    assert!(
                        (f64::from(got) - want).abs() < 1e-5,
                        "{name}, {i}: {got}, not {want}"
                    );
                }
            }
            assert_eq!(filter(&[0.5], 16_000, 16_000), [0.5]);
            assert!(filter(&[], 24_000, 16_000).is_empty());
        }
    }

    #[test]
    fn the_same_rate_and_no_sound_are_kept() {
        assert_eq!(resample(&[0.5, -0.5], 16_000, 16_000), [0.5, -0.5]);
        assert!(resample(&[], 48_000, 16_000).is_empty());
        assert_eq!(resample(&[1.0], 48_000, 16_000).len(), 1);
    }
}
