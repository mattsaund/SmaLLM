//! Sound at another rate: each new sample is read off the old ones through
//! a low-pass filter, a sinc under a Hann window.
//!
//! The filter lets through what both rates can hold, and cuts what lies
//! above the lower rate's highest frequency, which would otherwise come back
//! as noise. Rates in a simple ratio, as 48 or 44.1 kHz to 16 kHz are, need
//! the filter at a few offsets only, which are computed once. Other ratios
//! take the nearest of 4,096 offsets, a 4,096th of a sample from the exact
//! one at most, so that no rate makes the work grow.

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
    fn the_same_rate_and_no_sound_are_kept() {
        assert_eq!(resample(&[0.5, -0.5], 16_000, 16_000), [0.5, -0.5]);
        assert!(resample(&[], 48_000, 16_000).is_empty());
        assert_eq!(resample(&[1.0], 48_000, 16_000).len(), 1);
    }
}
