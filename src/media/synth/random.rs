//! The noise of llama.cpp's synthesizers: C++'s `std::mt19937`, and the
//! distributions of GCC's standard library (libstdc++) over it.
//!
//! Some synthesizers draw noise: flows start from it, and vocoders add it to
//! their sources. llama.cpp seeds one `std::mt19937` for each state of a
//! synthesizer (`gen_state_init` in `tools/mtmd/mtmd-subcontext.cpp`), and
//! its graphs draw from `std::uniform_real_distribution` and
//! `std::normal_distribution`. To make the same noise from the same seed,
//! this file follows those to the bit, as GCC 16's headers have them, built
//! without fused multiply-adds as llama.cpp's `mtmd` is.
//!
//! What C++ leaves to the library is how a distribution turns the bits of
//! the generator into a float. libstdc++ does it in `generate_canonical`:
//! as many 32-bit draws as fill the float's mantissa (one for a float, two
//! for a double), as one integer, made a float by rounding to the nearest,
//! times two to the minus the bits drawn. A result that rounds up to one is
//! drawn again. GCC before 16 gave the float below one instead. That is one
//! draw in 30 million for floats, and their noise is otherwise the same.
//!
//! Some loops draw orders as well: LFM3's reveals the codebooks of a frame
//! in the order of `std::shuffle`. Whole numbers come from Lemire's method,
//! as libstdc++ has used it since GCC 11.

/// The Mersenne Twister of 32 bits, MT19937, as C++'s `std::mt19937`.
#[derive(Clone)]
pub struct Mt19937 {
    state: [u32; N],
    /// The next word of `state` to temper and give out. `N` when the state
    /// must be twisted first.
    index: usize,
}

/// The words of the state.
const N: usize = 624;
/// The word that each one is mixed with in a twist.
const M: usize = 397;
/// The default seed of `std::mt19937`.
pub const DEFAULT_SEED: u32 = 5489;

impl Mt19937 {
    /// The generator that `std::mt19937 rng(seed)` makes: each word of the
    /// state from the one before it, by Knuth's multiplier.
    pub fn new(seed: u32) -> Mt19937 {
        let mut state = [0u32; N];
        state[0] = seed;
        for i in 1..N {
            let previous = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(i as u32);
        }
        Mt19937 { state, index: N }
    }

    /// The next 32 bits: a word of the state, tempered. The whole state is
    /// twisted once for every 624 of them.
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            self.twist();
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// Makes the next 624 words of the state, each from the top bit of one
    /// word, the other bits of the next, and the word 397 further on.
    fn twist(&mut self) {
        for i in 0..N {
            let joined = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % N] & 0x7fff_ffff);
            let mut next = self.state[(i + M) % N] ^ (joined >> 1);
            if joined & 1 != 0 {
                next ^= 0x9908_b0df;
            }
            self.state[i] = next;
        }
        self.index = 0;
    }

    /// A float in `[0, 1)`, as libstdc++'s `generate_canonical<float, 24>`
    /// makes it: one draw, rounded to a float, over 2^32. A draw within 128
    /// of 2^32 rounds to one, and is drawn again.
    pub fn canonical_f32(&mut self) -> f32 {
        loop {
            // Rust rounds an integer to the nearest float, ties to even, as
            // C++ does.
            let value = self.next_u32() as f32 * (1.0 / 4_294_967_296.0);
            if value < 1.0 {
                return value;
            }
        }
    }

    /// A double in `[0, 1)`, as libstdc++'s `generate_canonical<double,
    /// 53>` makes it: two draws, the first the low bits of a 64-bit integer
    /// and the second the high ones, rounded to a double, over 2^64.
    pub fn canonical_f64(&mut self) -> f64 {
        loop {
            let low = u64::from(self.next_u32());
            let high = u64::from(self.next_u32());
            let value = ((high << 32) | low) as f64 * (1.0 / 18_446_744_073_709_551_616.0);
            if value < 1.0 {
                return value;
            }
        }
    }
}

impl Default for Mt19937 {
    /// The generator of `std::mt19937 rng;`.
    fn default() -> Mt19937 {
        Mt19937::new(DEFAULT_SEED)
    }
}

/// `std::uniform_real_distribution<float>(low, high)(rng)`: a canonical
/// float, times the width, plus the low end, each step rounded to a float.
pub fn uniform_f32(rng: &mut Mt19937, low: f32, high: f32) -> f32 {
    rng.canonical_f32() * (high - low) + low
}

/// `std::uniform_real_distribution<double>(low, high)(rng)`.
pub fn uniform_f64(rng: &mut Mt19937, low: f64, high: f64) -> f64 {
    rng.canonical_f64() * (high - low) + low
}

/// `std::shuffle(items, rng)`, as libstdc++ does it. Where the square of
/// the length fits in the generator's range, as for up to 65,535 items, one
/// draw places two items: the place of the next and of the one after it,
/// both from one number below the product of their ranges. An even count
/// first places its second item alone. A longer slice takes a draw for each
/// item. Each draw is a number below a range by Lemire's method, as
/// libstdc++'s `uniform_int_distribution` draws it. LFM3's loop orders its
/// codebooks so.
pub fn shuffle<T>(rng: &mut Mt19937, items: &mut [T]) {
    let n = items.len() as u64;
    if n == 0 {
        return;
    }
    assert!(n <= u64::from(u32::MAX), "too many items to shuffle");
    let range = u64::from(u32::MAX);
    if range / n < n {
        for i in 1..items.len() {
            let place = below(rng, (i + 1) as u32);
            items.swap(i, place as usize);
        }
        return;
    }
    let mut i = 1;
    if n % 2 == 0 {
        items.swap(i, below(rng, 2) as usize);
        i += 1;
    }
    while i < items.len() {
        let (first, second) = (i as u32 + 1, i as u32 + 2);
        let both = below(rng, first * second);
        items.swap(i, (both / second) as usize);
        items.swap(i + 1, (both % second) as usize);
        i += 2;
    }
}

/// A number below `range`, at least one, as libstdc++'s
/// `uniform_int_distribution` draws one from a generator of 32 bits:
/// Lemire's method. A draw times the range, in 64 bits, has the number in
/// its high half. Where its low half is below `2^32 mod range`, some
/// numbers would come up more often than others, and it is drawn again.
pub fn below(rng: &mut Mt19937, range: u32) -> u32 {
    let mut product = u64::from(rng.next_u32()) * u64::from(range);
    let mut low = product as u32;
    if low < range {
        let threshold = range.wrapping_neg() % range;
        while low < threshold {
            product = u64::from(rng.next_u32()) * u64::from(range);
            low = product as u32;
        }
    }
    (product >> 32) as u32
}

/// `std::normal_distribution<float>`: Marsaglia's polar method, as
/// libstdc++ has it. Each draw of two uniform floats in the unit disc makes
/// two normal values. The distribution gives the second and keeps the first
/// for the next call. A new distribution forgets it, so one made for each
/// draw in C++ must be one made for each draw here too.
#[derive(Clone, Debug)]
pub struct Normal {
    mean: f32,
    deviation: f32,
    /// The value that the last pair left, not yet given.
    saved: Option<f32>,
}

impl Normal {
    /// The distribution of `std::normal_distribution<float>(mean,
    /// deviation)`.
    pub fn new(mean: f32, deviation: f32) -> Normal {
        Normal {
            mean,
            deviation,
            saved: None,
        }
    }

    /// The next value. In libstdc++'s steps, all in floats: points of the
    /// square are drawn until one falls inside the unit circle and away
    /// from its center. Its distance `r2` makes `mult = sqrt(-2 log(r2) /
    /// r2)`, and `y * mult` is given while `x * mult` is kept.
    ///
    /// `2 * u - 1` is computed in double precision in libstdc++, but it is
    /// exact there, so rounding it to a float once is what floats give.
    /// The logarithm is the C library's `logf`, which Rust calls too. glibc
    /// and musl share one on Linux. musl's for 32-bit x86 runs on the x87
    /// unit, and other systems have their own, so there a value may differ
    /// in its last bit.
    pub fn sample(&mut self, rng: &mut Mt19937) -> f32 {
        let value = match self.saved.take() {
            Some(saved) => saved,
            None => {
                let (x, y, r2) = loop {
                    let x = 2.0 * rng.canonical_f32() - 1.0;
                    let y = 2.0 * rng.canonical_f32() - 1.0;
                    let r2 = x * x + y * y;
                    if r2 <= 1.0 && r2 != 0.0 {
                        break (x, y, r2);
                    }
                };
                let mult = (-2.0 * r2.ln() / r2).sqrt();
                self.saved = Some(x * mult);
                y * mult
            }
        };
        value * self.deviation + self.mean
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values below are what GCC 16's libstdc++ gives, printed as bits
    /// by a program built with `-O3` and no other flags, as llama.cpp's
    /// `mtmd` is built.
    #[test]
    fn mt19937_is_cpps() {
        let mut rng = Mt19937::default();
        let mut value = 0;
        for _ in 0..10_000 {
            value = rng.next_u32();
        }
        // The value that the C++ standard gives for the 10,000th draw.
        assert_eq!(value, 4_123_659_995);
        let mut rng = Mt19937::new(42);
        let first: Vec<u32> = (0..5).map(|_| rng.next_u32()).collect();
        assert_eq!(
            first,
            [
                1_608_637_542,
                3_421_126_067,
                4_083_286_876,
                787_846_414,
                3_143_890_026
            ]
        );
    }

    #[test]
    fn uniform_values_are_libstdcpps() {
        let mut rng = Mt19937::new(1234);
        let unit: Vec<u32> = (0..6)
            .map(|_| uniform_f32(&mut rng, 0.0, 1.0).to_bits())
            .collect();
        assert_eq!(
            unit,
            [
                0x3e441dad, 0x3efecdc6, 0x3f1f4285, 0x3f515ddc, 0x3ee01dda, 0x3f1cb35d
            ]
        );
        let wide: Vec<u32> = (0..4)
            .map(|_| uniform_f32(&mut rng, -2.5, 3.0).to_bits())
            .collect();
        assert_eq!(wide, [0x3fe8e478, 0x3fdf0990, 0x3fe51a5c, 0x400ef4ae]);
        let mut rng = Mt19937::new(99);
        let pi = std::f64::consts::PI;
        let doubles: Vec<u64> = (0..4)
            .map(|_| uniform_f64(&mut rng, -pi, pi).to_bits())
            .collect();
        assert_eq!(
            doubles,
            [
                0x3ff65f43c67da3ec,
                0x4000af7eec6d595c,
                0x3ff787d1731ca84c,
                0x3ff435277ded8384
            ]
        );
    }

    #[test]
    fn normal_values_are_libstdcpps() {
        let mut rng = Mt19937::new(7);
        let mut normal = Normal::new(0.0, 1.0);
        let values: Vec<u32> = (0..9).map(|_| normal.sample(&mut rng).to_bits()).collect();
        assert_eq!(
            values,
            [
                0xbf310801, 0x3f88de9b, 0x3ec183d8, 0xbd476240, 0xbeb0f9c0, 0x3fde9a99, 0xbfd8ecfb,
                0x3e8d75f1, 0xbf5f7d41
            ]
        );
        // Scaled and moved, from the same draws.
        let mut rng = Mt19937::new(7);
        let mut normal = Normal::new(0.5, 0.3);
        let values: Vec<u32> = (0..5).map(|_| normal.sample(&mut rng).to_bits()).collect();
        assert_eq!(
            values,
            [0x3e95c7ff, 0x3f521f2a, 0x3f1d06fa, 0x3ef885ea, 0x3ecae846]
        );
        // A new distribution for each value loses the kept one.
        let mut rng = Mt19937::new(7);
        let values: Vec<u32> = (0..3)
            .map(|_| Normal::new(0.0, 1.0).sample(&mut rng).to_bits())
            .collect();
        assert_eq!(values, [0xbf310801, 0x3ec183d8, 0xbeb0f9c0]);
    }

    /// What libstdc++'s `std::shuffle` makes of the numbers below `n` from
    /// the seed `seed`, and the generator's next draw after it.
    fn shuffled(seed: u32, n: usize) -> (Vec<usize>, u32) {
        let mut rng = Mt19937::new(seed);
        let mut items: Vec<usize> = (0..n).collect();
        shuffle(&mut rng, &mut items);
        (items, rng.next_u32())
    }

    /// The orders below are what GCC 16's libstdc++ gives, from a program
    /// built as the other values' were.
    #[test]
    fn shuffles_are_libstdcpps() {
        let cases: [(u32, &[usize], u32); 6] = [
            (42, &[1, 6, 7, 0, 5, 9, 11, 2, 10, 4, 3, 8], 2_571_218_620),
            (
                42,
                &[4, 7, 2, 10, 12, 5, 1, 9, 6, 11, 3, 0, 8],
                2_571_218_620,
            ),
            (1234, &[5, 3, 0, 8, 2, 7, 10, 6, 11, 9, 1, 4], 3_373_089_432),
            (1234, &[1, 3, 0, 2, 4], 2_671_936_806),
            (7, &[2, 7, 6, 8, 1, 5, 3, 0, 4, 11, 10, 9], 3_107_259_287),
            (7, &[1, 0], 976_413_892),
        ];
        for (seed, order, next) in cases {
            assert_eq!(
                shuffled(seed, order.len()),
                (order.to_vec(), next),
                "seed {seed}"
            );
        }
        // One item takes no draw, and none takes none either.
        assert_eq!(shuffled(42, 1), (vec![0], 1_608_637_542));
        assert_eq!(shuffled(42, 0), (vec![], 1_608_637_542));
        // A thousand orders of twelve from one generator, as LFM3's loop
        // draws them, folded as the C++ program folded them.
        let mut rng = Mt19937::new(42);
        let mut sum = 0u64;
        for _ in 0..1000 {
            let mut order: Vec<u64> = (0..12).collect();
            shuffle(&mut rng, &mut order);
            for place in order {
                sum = sum.wrapping_mul(31).wrapping_add(place);
            }
        }
        assert_eq!(sum, 1_798_701_038_061_048_822);
        // A slice too long for two places a draw.
        let mut rng = Mt19937::new(5);
        let mut many: Vec<u64> = (0..70_000).collect();
        shuffle(&mut rng, &mut many);
        assert_eq!(&many[..3], [8986, 12_675, 36_710]);
        let check = many.iter().fold(0u64, |check, &v| {
            check.wrapping_mul(1_000_003).wrapping_add(v)
        });
        assert_eq!(check, 2_140_687_458_352_361_270);
    }

    /// A range that makes about one draw in three be drawn again.
    #[test]
    fn draws_below_a_range_are_libstdcpps() {
        let mut rng = Mt19937::new(99);
        let values: Vec<u32> = (0..8).map(|_| below(&mut rng, 3_000_000_000)).collect();
        assert_eq!(
            values,
            [
                2_016_835_660,
                2_167_619_014,
                1_464_235_196,
                2_476_485_511,
                2_202_187_819,
                94_339_159,
                2_103_027_152,
                579_939_312
            ]
        );
    }

    /// A million values, for the rare paths: points outside the circle,
    /// and logarithms near their roundings. The sum of their bits is
    /// libstdc++'s. It runs where the C library's `logf` is the one glibc
    /// and musl share, since another one moves a value by its last bit.
    #[test]
    #[cfg_attr(
        any(not(target_os = "linux"), target_arch = "x86"),
        ignore = "this C library's logf differs from glibc's in the last bit"
    )]
    fn a_million_normal_values_are_libstdcpps() {
        let mut rng = Mt19937::new(2024);
        let mut normal = Normal::new(0.0, 1.0);
        let sum: u64 = (0..1_000_000)
            .map(|_| u64::from(normal.sample(&mut rng).to_bits()))
            .sum();
        assert_eq!(sum, 2_130_281_141_137_600);
    }
}
