//! How loud a recording is, and where it is silent.
//!
//! [`integrated`] measures loudness as broadcasters do (ITU-R BS.1770): the
//! sound goes through two filters that stand for the head and the ear, its
//! power is taken over blocks of 400 ms, 100 ms apart, and the blocks that
//! are silent, or far quieter than the rest, are left out of the mean. The
//! filters are those that `pyloudnorm` uses unless told otherwise, since the
//! models that are given a voice at a set loudness were trained on what it
//! measured: a shelf of 4 dB above 1.5 kHz and a high pass at 38 Hz.
//!
//! [`speech`] finds where the first and the last sound are, as librosa's
//! `effects.trim` does.

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::ops::Range;

/// The seconds of a block, and the blocks that start within one.
const BLOCK: f64 = 0.4;
const OVERLAP: f64 = 4.0;

/// The loudness of power one, in the scale's units (LKFS), and the loudness
/// below which a block counts as silence.
const OFFSET: f64 = -0.691;
const SILENCE: f64 = -70.0;

/// The samples of a frame that [`speech`] weighs, and between two of them.
const FRAME: usize = 2048;
const HOP: usize = 512;

/// A filter of two poles and two zeros, its first pole coefficient made one.
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
}

impl Biquad {
    /// A shelf that lifts what lies above `hz` by `gain` decibels, from
    /// Robert Bristow-Johnson's cookbook, as the high pass below.
    fn high_shelf(gain: f64, q: f64, hz: f64, rate: f64) -> Biquad {
        let a = 10f64.powf(gain / 40.0);
        let w = 2.0 * PI * hz / rate;
        let (cos, slope) = (w.cos(), 2.0 * a.sqrt() * w.sin() / (2.0 * q));
        Biquad::new(
            [
                a * ((a + 1.0) + (a - 1.0) * cos + slope),
                -2.0 * a * ((a - 1.0) + (a + 1.0) * cos),
                a * ((a + 1.0) + (a - 1.0) * cos - slope),
            ],
            [
                (a + 1.0) - (a - 1.0) * cos + slope,
                2.0 * ((a - 1.0) - (a + 1.0) * cos),
                (a + 1.0) - (a - 1.0) * cos - slope,
            ],
        )
    }

    /// A filter that takes away what lies below `hz`.
    fn high_pass(q: f64, hz: f64, rate: f64) -> Biquad {
        let w = 2.0 * PI * hz / rate;
        let (cos, alpha) = (w.cos(), w.sin() / (2.0 * q));
        Biquad::new(
            [(1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0],
            [1.0 + alpha, -2.0 * cos, 1.0 - alpha],
        )
    }

    fn new(b: [f64; 3], a: [f64; 3]) -> Biquad {
        Biquad {
            b: b.map(|value| value / a[0]),
            a: [a[1] / a[0], a[2] / a[0]],
        }
    }

    /// Filters `x` in place, from silence.
    fn run(&self, x: &mut [f64]) {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
        for value in x {
            let x0 = *value;
            let y0 =
                self.b[0] * x0 + self.b[1] * x1 + self.b[2] * x2 - self.a[0] * y1 - self.a[1] * y2;
            (x2, x1, y2, y1) = (x1, x0, y1, y0);
            *value = y0;
        }
    }
}

/// The loudness of `samples`, one channel at `rate` samples a second, in
/// LKFS (LUFS is the same). `None` for less than a block of sound, and for
/// silence.
pub fn integrated(samples: &[f32], rate: u32) -> Option<f64> {
    let rate = f64::from(rate);
    let length = samples.len() as f64 / rate;
    if length < BLOCK {
        return None;
    }
    let mut x: Vec<f64> = samples.iter().map(|&value| f64::from(value)).collect();
    Biquad::high_shelf(4.0, FRAC_1_SQRT_2, 1500.0, rate).run(&mut x);
    Biquad::high_pass(0.5, 38.0, rate).run(&mut x);
    // The last block may reach past the end, and then has less in it.
    let blocks = ((length - BLOCK) / (BLOCK / OVERLAP)).round_ties_even() as usize + 1;
    let powers: Vec<f64> = (0..blocks)
        .map(|block| {
            let at = |blocks: f64| ((BLOCK * blocks * rate) as usize).min(x.len());
            let start = block as f64 / OVERLAP;
            let sum: f64 = x[at(start)..at(start + 1.0)].iter().map(|v| v * v).sum();
            sum / (BLOCK * rate)
        })
        .collect();
    let loudness = |power: f64| OFFSET + 10.0 * power.log10();
    let mean = |loud: &dyn Fn(f64) -> bool| {
        let kept = powers.iter().filter(|&&power| loud(loudness(power)));
        let (sum, count) = kept.fold((0.0, 0usize), |(sum, count), v| (sum + v, count + 1));
        (count > 0).then_some(sum / count as f64)
    };
    let gate = loudness(mean(&|block| block >= SILENCE)?) - 10.0;
    let kept = mean(&|block| block > gate && block > SILENCE)?;
    Some(loudness(kept)).filter(|loudness| loudness.is_finite())
}

/// Where the sound in `samples` is: from the first frame that is within
/// `below` decibels of the loudest one to the last. Empty for silence.
pub fn speech(samples: &[f32], below: f64) -> Range<usize> {
    let n = samples.len();
    // The mean power of the frame around each place, zeros past the ends.
    let power = |frame: usize| {
        let start = (frame * HOP).saturating_sub(FRAME / 2);
        let end = (frame * HOP + FRAME / 2).min(n);
        let frame = &samples[start.min(end)..end];
        let sum: f64 = frame.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        sum / FRAME as f64
    };
    let powers: Vec<f64> = (0..=n / HOP).map(power).collect();
    let loudest = powers.iter().fold(0.0f64, |most, &power| most.max(power));
    let least = loudest * 10f64.powf(-below / 10.0);
    let first = powers.iter().position(|&power| power > least);
    let last = powers.iter().rposition(|&power| power > least);
    match (first, last) {
        (Some(first), Some(last)) => first * HOP..((last + 1) * HOP).min(n),
        _ => 0..0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tone of `hz` at `level`, `seconds` long.
    fn tone(hz: f64, level: f64, seconds: f64, rate: u32) -> Vec<f32> {
        (0..(seconds * f64::from(rate)) as usize)
            .map(|i| (level * (2.0 * PI * hz * i as f64 / f64::from(rate)).sin()) as f32)
            .collect()
    }

    #[test]
    fn a_full_tone_has_the_loudness_the_standard_gives_it() {
        // BS.1770: a sine of 997 Hz at full scale on one channel reads
        // -3.01 LKFS. These filters are close to the standard's, not equal.
        let loud = integrated(&tone(997.0, 1.0, 3.0, 48_000), 48_000).unwrap();
        assert!((loud + 3.01).abs() < 0.15, "{loud}");
        // A tenth of the level is 20 dB less, and silence around it counts
        // for nothing. The three blocks at each end that are part silence do
        // count, and take 10 log(30 / 33) from it.
        let mut quiet = vec![0.0; 48_000];
        quiet.extend(tone(997.0, 0.1, 3.0, 48_000));
        quiet.extend(vec![0.0; 96_000]);
        let less = integrated(&quiet, 48_000).unwrap();
        assert!((less - (loud - 20.41)).abs() < 0.05, "{less}");
        // The ear hears little of 20 Hz.
        assert!(integrated(&tone(20.0, 1.0, 3.0, 48_000), 48_000).unwrap() < loud - 6.0);
    }

    #[test]
    fn silence_has_no_loudness() {
        assert_eq!(integrated(&[0.0; 16_000], 16_000), None);
        assert_eq!(integrated(&tone(440.0, 0.5, 0.3, 16_000), 16_000), None);
        assert_eq!(integrated(&[], 16_000), None);
    }

    #[test]
    fn speech_is_found_between_silences() {
        let mut x = vec![0.0f32; 16_000];
        x.extend(tone(300.0, 0.5, 1.0, 16_000));
        x.extend(vec![0.001f32; 20_000]);
        let found = speech(&x, 20.0);
        // Frames are 512 samples apart and reach 1,024 each way.
        assert!(
            found.start > 16_000 - 1536 && found.start <= 16_000,
            "{found:?}"
        );
        assert!(
            found.end >= 32_000 && found.end < 32_000 + 1536,
            "{found:?}"
        );
        assert_eq!(speech(&[0.0; 4000], 20.0), 0..0);
        assert_eq!(speech(&[], 20.0), 0..0);
        assert_eq!(speech(&[0.3; 100], 20.0), 0..100);
    }
}
