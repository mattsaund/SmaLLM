//! Sound at another rate: each new sample is read off the old ones through
//! a low-pass filter, a sinc under a Hann window.
//!
//! The filter lets through what both rates can hold, and cuts what lies
//! above the lower rate's highest frequency, which would otherwise come back
//! as noise. Rates in a simple ratio, as 48 or 44.1 kHz to 16 kHz are, need
//! the filter at a few offsets only, which are computed once. Other ratios
//! take the nearest of 4,096 offsets, a 4,096th of a sample from the exact
//! one at most, so that no rate makes the work grow.
//!
//! [`torchaudio`] is the shorter filter that PyTorch's own library uses, for
//! the encoders whose own code hears sound through it.

use std::f64::consts::PI;

/// The cutoff, as a share of the lower of the two highest frequencies. The
/// rest of the way is where the filter falls.
const CUTOFF: f64 = 0.94;

/// Zero crossings of the sinc on each side of its center.
const CROSSINGS: f64 = 16.0;

/// The most offsets for which the filter is kept in a table.
const TABLED: u64 = 4096;

/// `samples` at `from` samples a second, as `to` samples a second.
pub fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || from == 0 || to == 0 || samples.is_empty() {
        return samples.to_vec();
    }
    let common = gcd(from, to);
    let (up, down) = ((to / common) as u64, (from / common) as u64);
    // In cycles per old sample, where half a cycle is the highest there is.
    let cutoff = CUTOFF * (up as f64 / down as f64).min(1.0);
    let half = (CROSSINGS / cutoff).ceil() as usize;
    // The weights of the old samples around a new one, at `offset` of the
    // way from one old sample to the next, made to add up to one.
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
            let window = 0.5 * (1.0 + (PI * distance / half as f64).cos());
            let value = cutoff * sinc * window;
            *weight = value as f32;
            sum += value;
        }
        out.iter_mut()
            .for_each(|weight| *weight = (*weight as f64 / sum) as f32);
    };
    let taps = 2 * half;
    // The filter at each offset in the table, one row of taps for each.
    let phases = up.min(TABLED);
    let mut table = vec![0.0; phases as usize * taps];
    for (phase, row) in table.chunks_exact_mut(taps).enumerate() {
        weights(phase as f64 / phases as f64, row);
    }
    // Places are counted in parts of an old sample, `up` parts to each.
    let count = (samples.len() as u64 * up).div_ceil(down);
    let mut out = Vec::with_capacity(count as usize);
    for index in 0..count {
        let place = index * down;
        let mut whole = (place / up) as usize;
        // The offset in the table nearest the place, which may be the next
        // old sample itself.
        let mut phase = ((place % up) * phases + up / 2) / up;
        if phase == phases {
            (whole, phase) = (whole + 1, 0);
        }
        let row = &table[phase as usize * taps..(phase as usize + 1) * taps];
        // The old samples from `whole + 1 - half` on, as far as there are.
        let first = (whole + 1).saturating_sub(half);
        let skip = first + half - (whole + 1);
        let end = (whole + 1 + half).min(samples.len());
        let near = samples.get(first..end).unwrap_or_default();
        let sum: f32 = near.iter().zip(&row[skip..]).map(|(s, w)| s * w).sum();
        out.push(sum);
    }
    out
}

/// `samples` at `from` samples a second, as `to`, as torchaudio's `Resample`
/// makes them by default: a sinc of six zero crossings a side under a Hann
/// window, cut at 0.99 of what both rates can hold. It falls slowly there:
/// more of the highest frequencies goes than with [`resample`], and a little
/// of what is too high comes back. An encoder whose top bands lie there
/// tells the two apart.
pub fn torchaudio(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    const CROSSINGS: f64 = 6.0;
    const ROLLOFF: f64 = 0.99;
    if from == to || from == 0 || to == 0 || samples.is_empty() {
        return samples.to_vec();
    }
    let common = gcd(from, to);
    let (up, down) = ((to / common) as usize, (from / common) as usize);
    let cutoff = up.min(down) as f64 * ROLLOFF;
    let width = (CROSSINGS * down as f64 / cutoff).ceil() as usize;
    let taps = 2 * width + down;
    // The weights of the old samples around each of the `up` new ones that
    // `down` old ones make, the first `width` before them.
    let mut table = vec![0.0f32; up * taps];
    for (phase, row) in table.chunks_exact_mut(taps).enumerate() {
        for (tap, weight) in row.iter_mut().enumerate() {
            let old = (tap as f64 - width as f64) / down as f64;
            let t = (old - phase as f64 / up as f64) * cutoff;
            let t = t.clamp(-CROSSINGS, CROSSINGS);
            let window = (t * PI / CROSSINGS / 2.0).cos().powi(2);
            let sinc = if t == 0.0 {
                1.0
            } else {
                (t * PI).sin() / (t * PI)
            };
            *weight = (sinc * window * cutoff / down as f64) as f32;
        }
    }
    let count = (samples.len() * up).div_ceil(down);
    (0..count)
        .map(|index| {
            let first = index / up * down;
            let row = &table[index % up * taps..][..taps];
            // The old samples from `first - width` on, as far as there are.
            let skip = width.saturating_sub(first);
            let start = first + skip - width;
            let near = samples.get(start..).unwrap_or_default();
            near.iter().zip(&row[skip..]).map(|(s, w)| s * w).sum()
        })
        .collect()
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

    #[test]
    fn torchaudios_filter_keeps_tones_and_lengths() {
        for (from, to) in [(24_000, 16_000), (16_000, 24_000), (44_100, 16_000)] {
            let got = torchaudio(&tone(from, 440.0, 0.5), from, to);
            assert_eq!(
                got.len(),
                (from as usize / 2 * to as usize).div_ceil(from as usize)
            );
            let e = error(&got, &tone(to, 440.0, 0.5));
            assert!(e < 2e-3, "{from} to {to}: {e}");
        }
        // Every new sample by the definition, from all the old ones.
        let old: Vec<f32> = (0..50).map(|i| ((i * i) as f32 * 0.7).sin()).collect();
        for (from, to, down, up) in [(24_000, 16_000, 3.0, 2.0), (16_000, 24_000, 2.0, 3.0)] {
            let cutoff = f64::min(up, down) * 0.99;
            for (i, got) in torchaudio(&old, from, to).into_iter().enumerate() {
                let weigh = |(k, &value): (usize, &f32)| {
                    let t = (k as f64 / down - i as f64 / up) * cutoff;
                    let sinc = if t == 0.0 {
                        1.0
                    } else {
                        (PI * t).sin() / (PI * t)
                    };
                    let window = if t.abs() < 6.0 {
                        (PI * t / 12.0).cos().powi(2)
                    } else {
                        0.0
                    };
                    f64::from(value) * sinc * window * cutoff / down
                };
                let want: f64 = old.iter().enumerate().map(weigh).sum();
                assert!(
                    (f64::from(got) - want).abs() < 1e-5,
                    "{i}: {got}, not {want}"
                );
            }
        }
        assert_eq!(torchaudio(&[0.5], 16_000, 16_000), [0.5]);
        assert!(torchaudio(&[], 24_000, 16_000).is_empty());
    }

    #[test]
    fn the_same_rate_and_no_sound_are_kept() {
        assert_eq!(resample(&[0.5, -0.5], 16_000, 16_000), [0.5, -0.5]);
        assert!(resample(&[], 48_000, 16_000).is_empty());
        assert_eq!(resample(&[1.0], 48_000, 16_000).len(), 1);
    }
}
