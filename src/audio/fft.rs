//! Fast Fourier transforms of any length, and of real signals.
//!
//! The lengths that sound needs are not powers of two: WavTokenizer's
//! frames have 1,280 points and Whisper's 400. So this is a mixed-radix
//! transform, in the manner of KissFFT: the length is split into factors,
//! fours first, then twos, then odd numbers, and each stage joins the
//! transforms of the one below it. Fours and twos have butterflies of their
//! own. Other factors (three, five, and primes) use the general one, which
//! costs a little more per point and is never where the time goes.
//!
//! A real signal of even length `n` is transformed as a complex one of
//! length `n / 2`, its even samples the real parts and its odd ones the
//! imaginary parts, and the two halves are told apart afterwards.

use std::f64::consts::PI;

/// A complex number in single precision.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    pub re: f32,
    pub im: f32,
}

impl Complex {
    pub const fn new(re: f32, im: f32) -> Complex {
        Complex { re, im }
    }

    /// `e^(i angle)`, computed in double precision.
    fn turn(angle: f64) -> Complex {
        Complex::new(angle.cos() as f32, angle.sin() as f32)
    }

    /// The product of the two.
    #[inline(always)]
    pub fn times(self, other: Complex) -> Complex {
        Complex::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }

    #[inline(always)]
    fn add(self, other: Complex) -> Complex {
        Complex::new(self.re + other.re, self.im + other.im)
    }

    #[inline(always)]
    fn sub(self, other: Complex) -> Complex {
        Complex::new(self.re - other.re, self.im - other.im)
    }

    #[inline(always)]
    pub fn conj(self) -> Complex {
        Complex::new(self.re, -self.im)
    }

    #[inline(always)]
    fn scale(self, by: f32) -> Complex {
        Complex::new(self.re * by, self.im * by)
    }

    /// The square of the magnitude.
    #[inline(always)]
    pub fn norm(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
}

/// A plan for complex transforms of one length.
pub struct Fft {
    n: usize,
    /// Each stage's radix, and the length of the transforms it joins.
    stages: Vec<(usize, usize)>,
    /// `e^(-2 pi i k / n)` for every `k` below `n`.
    twiddles: Vec<Complex>,
}

impl Fft {
    /// A plan for length `n`, which is at least one.
    pub fn new(n: usize) -> Fft {
        let n = n.max(1);
        let mut stages = Vec::new();
        let (mut left, mut radix) = (n, 4);
        let root = (n as f64).sqrt() as usize;
        while left > 1 {
            while left % radix != 0 {
                radix = match radix {
                    4 => 2,
                    2 => 3,
                    _ => radix + 2,
                };
                // What is left is prime.
                if radix > root {
                    radix = left;
                }
            }
            left /= radix;
            stages.push((radix, left));
        }
        let step = -2.0 * PI / n as f64;
        let twiddles = (0..n).map(|k| Complex::turn(step * k as f64)).collect();
        Fft {
            n,
            stages,
            twiddles,
        }
    }

    /// The length transformed.
    pub fn size(&self) -> usize {
        self.n
    }

    /// The forward transform of `input` into `output`: `X[k]` is the sum of
    /// `x[j] e^(-2 pi i j k / n)`. Both have the plan's length.
    pub fn forward(&self, input: &[Complex], output: &mut [Complex]) {
        assert!(input.len() == self.n && output.len() == self.n);
        if self.stages.is_empty() {
            output.copy_from_slice(input);
            return;
        }
        self.work(output, input, 1, 0);
    }

    /// The inverse transform, without dividing by the length: the sum of
    /// `X[k] e^(2 pi i j k / n)`. Conjugating before and after turns it
    /// into the forward one.
    pub fn inverse(&self, input: &[Complex], output: &mut [Complex]) {
        let conjugated: Vec<Complex> = input.iter().map(|value| value.conj()).collect();
        self.forward(&conjugated, output);
        output.iter_mut().for_each(|value| *value = value.conj());
    }

    /// One stage: the transforms of the `radix` interleaved parts of the
    /// input, each `m` long, into consecutive parts of `out`, and then the
    /// butterflies that join them. `stride` is how far apart this stage's
    /// inputs are, which is also its step through the twiddles.
    fn work(&self, out: &mut [Complex], input: &[Complex], stride: usize, stage: usize) {
        let (radix, m) = self.stages[stage];
        if m == 1 {
            for (index, place) in out.iter_mut().enumerate() {
                *place = input[index * stride];
            }
        } else {
            for (part, out) in out.chunks_exact_mut(m).enumerate() {
                self.work(out, &input[part * stride..], stride * radix, stage + 1);
            }
        }
        match radix {
            2 => self.butterfly2(out, stride, m),
            4 => self.butterfly4(out, stride, m),
            _ => self.butterfly(out, stride, m, radix),
        }
    }

    fn butterfly2(&self, out: &mut [Complex], stride: usize, m: usize) {
        let (low, high) = out.split_at_mut(m);
        for (index, (a, b)) in low.iter_mut().zip(high).enumerate() {
            let t = b.times(self.twiddles[index * stride]);
            *b = a.sub(t);
            *a = a.add(t);
        }
    }

    fn butterfly4(&self, out: &mut [Complex], stride: usize, m: usize) {
        for index in 0..m {
            let twiddle = |times: usize| self.twiddles[times * index * stride];
            let s0 = out[index + m].times(twiddle(1));
            let s1 = out[index + 2 * m].times(twiddle(2));
            let s2 = out[index + 3 * m].times(twiddle(3));
            let s5 = out[index].sub(s1);
            let first = out[index].add(s1);
            let s3 = s0.add(s2);
            let s4 = s0.sub(s2);
            out[index + 2 * m] = first.sub(s3);
            out[index] = first.add(s3);
            out[index + m] = Complex::new(s5.re + s4.im, s5.im - s4.re);
            out[index + 3 * m] = Complex::new(s5.re - s4.im, s5.im + s4.re);
        }
    }

    /// The butterfly of any radix: each output is a sum over the radix.
    fn butterfly(&self, out: &mut [Complex], stride: usize, m: usize, radix: usize) {
        let mut scratch = vec![Complex::default(); radix];
        for index in 0..m {
            for (q, value) in scratch.iter_mut().enumerate() {
                *value = out[index + q * m];
            }
            for q1 in 0..radix {
                let k = index + q1 * m;
                let mut sum = scratch[0];
                let mut turn = 0;
                for value in &scratch[1..] {
                    turn = (turn + stride * k) % self.n;
                    sum = sum.add(value.times(self.twiddles[turn]));
                }
                out[k] = sum;
            }
        }
    }
}

/// A plan for transforms of real signals of one even length `n`, between
/// `n` samples and the `n / 2 + 1` bins of their spectrum. The other bins
/// mirror these.
pub struct RealFft {
    n: usize,
    half: Fft,
    /// `e^(-2 pi i k / n)` for `k` up to `n / 2`.
    twiddles: Vec<Complex>,
}

impl RealFft {
    /// A plan for length `n`, an even number of at least two.
    pub fn new(n: usize) -> RealFft {
        let n = (n.max(2) + 1) & !1;
        let step = -2.0 * PI / n as f64;
        RealFft {
            n,
            half: Fft::new(n / 2),
            twiddles: (0..=n / 2)
                .map(|k| Complex::turn(step * k as f64))
                .collect(),
        }
    }

    /// The length transformed.
    pub fn size(&self) -> usize {
        self.n
    }

    /// The spectrum of `signal`, `n / 2 + 1` bins.
    pub fn forward(&self, signal: &[f32], spectrum: &mut [Complex]) {
        let half = self.n / 2;
        assert!(signal.len() == self.n && spectrum.len() == half + 1);
        let packed: Vec<Complex> = signal
            .chunks_exact(2)
            .map(|pair| Complex::new(pair[0], pair[1]))
            .collect();
        let mut z = vec![Complex::default(); half];
        self.half.forward(&packed, &mut z);
        for (k, bin) in spectrum.iter_mut().enumerate() {
            // The spectra of the even and of the odd samples.
            let (a, b) = (z[k % half], z[(half - k) % half].conj());
            let even = a.add(b).scale(0.5);
            let odd = a.sub(b).scale(0.5);
            let odd = Complex::new(odd.im, -odd.re);
            *bin = even.add(self.twiddles[k].times(odd));
        }
    }

    /// The signal of a spectrum of `n / 2 + 1` bins, divided by `n` as
    /// NumPy's and PyTorch's `irfft` do. The imaginary parts of the first and
    /// the last bin do not count.
    pub fn inverse(&self, spectrum: &[Complex], signal: &mut [f32]) {
        let half = self.n / 2;
        assert!(signal.len() == self.n && spectrum.len() == half + 1);
        let mut bins = spectrum.to_vec();
        bins[0].im = 0.0;
        bins[half].im = 0.0;
        let packed: Vec<Complex> = (0..half)
            .map(|k| {
                let (a, b) = (bins[k], bins[half - k].conj());
                let even = a.add(b);
                // The odd samples' spectrum, turned back by the twiddle.
                let odd = a.sub(b).times(self.twiddles[k].conj());
                Complex::new(even.re - odd.im, even.im + odd.re)
            })
            .collect();
        let mut z = vec![Complex::default(); half];
        self.half.inverse(&packed, &mut z);
        let scale = 1.0 / self.n as f32;
        for (pair, value) in signal.chunks_exact_mut(2).zip(&z) {
            pair[0] = value.re * scale;
            pair[1] = value.im * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The transform by its definition, in double precision.
    fn slow(input: &[Complex], sign: f64) -> Vec<(f64, f64)> {
        let n = input.len();
        (0..n)
            .map(|k| {
                let mut sum = (0.0, 0.0);
                for (j, x) in input.iter().enumerate() {
                    let angle = sign * 2.0 * PI * ((j * k) % n) as f64 / n as f64;
                    let (c, s) = (angle.cos(), angle.sin());
                    sum.0 += x.re as f64 * c - x.im as f64 * s;
                    sum.1 += x.re as f64 * s + x.im as f64 * c;
                }
                sum
            })
            .collect()
    }

    fn signal(n: usize) -> Vec<Complex> {
        (0..n)
            .map(|i| {
                let x = i as f32;
                Complex::new((x * 0.37).sin() + 0.1 * x % 3.0, (x * 1.3).cos() - 0.5)
            })
            .collect()
    }

    /// The largest difference from the slow transform, relative to its
    /// largest value.
    fn error(got: &[Complex], want: &[(f64, f64)]) -> f64 {
        let top = want
            .iter()
            .map(|v| v.0.abs().max(v.1.abs()))
            .fold(1e-9, f64::max);
        let diff = got
            .iter()
            .zip(want)
            .map(|(g, w)| (g.re as f64 - w.0).abs().max((g.im as f64 - w.1).abs()));
        diff.fold(0.0, f64::max) / top
    }

    #[test]
    fn every_length_agrees_with_the_definition() {
        // Powers of two and four, odd primes, and the lengths sound uses.
        for n in [
            1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 25, 30, 49, 64, 97, 200, 400, 640, 1280,
        ] {
            let plan = Fft::new(n);
            assert_eq!(plan.size(), n);
            let input = signal(n);
            let mut output = vec![Complex::default(); n];
            plan.forward(&input, &mut output);
            let e = error(&output, &slow(&input, -1.0));
            assert!(e < 2e-6, "forward {n}: {e}");
            plan.inverse(&input, &mut output);
            let e = error(&output, &slow(&input, 1.0));
            assert!(e < 2e-6, "inverse {n}: {e}");
        }
    }

    #[test]
    fn real_signals_go_there_and_back() {
        for n in [2, 4, 6, 10, 400, 1280, 2400] {
            let plan = RealFft::new(n);
            assert_eq!(plan.size(), n);
            let real: Vec<f32> = signal(n).iter().map(|c| c.re).collect();
            let mut spectrum = vec![Complex::default(); n / 2 + 1];
            plan.forward(&real, &mut spectrum);
            let as_complex: Vec<Complex> = real.iter().map(|&x| Complex::new(x, 0.0)).collect();
            let want = slow(&as_complex, -1.0);
            let e = error(&spectrum, &want[..n / 2 + 1]);
            assert!(e < 2e-6, "forward {n}: {e}");
            let mut back = vec![0.0; n];
            plan.inverse(&spectrum, &mut back);
            for (a, b) in back.iter().zip(&real) {
                assert!((a - b).abs() < 2e-5, "inverse {n}: {a} against {b}");
            }
        }
        // The imaginary parts of the first and the last bin are left out.
        let plan = RealFft::new(8);
        let mut spectrum = vec![Complex::new(1.0, 0.0); 5];
        let mut plain = vec![0.0; 8];
        plan.inverse(&spectrum, &mut plain);
        spectrum[0].im = 3.0;
        spectrum[4].im = -2.0;
        let mut other = vec![0.0; 8];
        plan.inverse(&spectrum, &mut other);
        assert_eq!(plain, other);
    }
}
