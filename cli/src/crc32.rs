//! CRC-32, to tell a damaged result from the one that was made.
//!
//! This is the CRC of zlib, PNG and Ethernet, which `cksum -a crc32b` prints. A
//! flipped bit always changes it, and so does any damage within 32 bits in a
//! row. Of other damage it misses one in four billion.
//!
//! The checksum of a file comes from those of its lines ([`Sum::then`]). So it
//! says what the file has to be, and not what is read back from it.

use std::sync::LazyLock;

/// The polynomial of the CRC, with its highest powers in the lowest bits.
const POLYNOMIAL: u32 = 0xedb8_8320;

/// The powers 0 and 1 of x, written like that.
const ONE: u32 = 1 << 31;
const X: u32 = 1 << 30;

/// Bytes that are taken in at once. A processor looks them up side by side, which
/// is five times as fast as one after the other.
const STEP: usize = 16;

/// What each value of a byte does to the checksum, for the last byte of a step,
/// the one before it and so on.
static TABLES: LazyLock<[[u32; 256]; STEP]> = LazyLock::new(|| {
    let mut tables = [[0; 256]; STEP];
    for byte in 0..=255u8 {
        let mut value = u32::from(byte);
        for table in &mut tables {
            value = (0..8).fold(value, |value, _| times_x(value));
            table[usize::from(byte)] = value;
        }
    }
    tables
});

/// The checksum of some bytes, and how many they are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sum {
    pub crc: u32,
    pub bytes: u64,
}

impl Sum {
    pub fn of(bytes: &[u8]) -> Sum {
        let tables = &*TABLES;
        let mut crc = !0u32;
        let mut steps = bytes.chunks_exact(STEP);
        for step in &mut steps {
            // The checksum so far goes into the first four bytes.
            let mut step: [u8; STEP] = step.try_into().expect("as many as asked for");
            for (byte, held) in step.iter_mut().zip(crc.to_le_bytes()) {
                *byte ^= held;
            }
            let looked_up = step.iter().zip(tables.iter().rev());
            crc = looked_up.fold(0, |crc, (&byte, table)| crc ^ table[usize::from(byte)]);
        }
        for &byte in steps.remainder() {
            crc = (crc >> 8) ^ tables[0][usize::from(crc as u8 ^ byte)];
        }
        Sum {
            crc: !crc,
            bytes: bytes.len() as u64,
        }
    }

    /// A line for the file called `name`, as `cksum -a crc32b` prints it.
    pub fn line(self, name: &str) -> String {
        format!("{} {} {name}\n", self.crc, self.bytes)
    }

    /// What such a line says, with the name.
    pub fn read(line: &str) -> Option<(Sum, &str)> {
        let mut parts = line.trim_end_matches(['\n', '\r']).splitn(3, ' ');
        let crc = parts.next()?.parse().ok()?;
        let bytes = parts.next()?.parse().ok()?;
        Some((Sum { crc, bytes }, parts.next()?))
    }

    /// The checksum of these bytes with those of `next` after them. A CRC is
    /// what is left of a division, and each bit that follows multiplies what it
    /// divides by x.
    pub fn then(self, next: Sum) -> Sum {
        Sum {
            crc: times(self.crc, power(8 * next.bytes)) ^ next.crc,
            bytes: self.bytes + next.bytes,
        }
    }
}

/// `a` times x, modulo the polynomial.
fn times_x(a: u32) -> u32 {
    match a & 1 {
        0 => a >> 1,
        _ => (a >> 1) ^ POLYNOMIAL,
    }
}

/// `a` times `b`, modulo the polynomial.
fn times(a: u32, mut b: u32) -> u32 {
    let mut product = 0;
    for bit in (0..32).rev() {
        if a >> bit & 1 == 1 {
            product ^= b;
        }
        b = times_x(b);
    }
    product
}

/// x to the power `exponent`, modulo the polynomial.
fn power(mut exponent: u64) -> u32 {
    let (mut result, mut square) = (ONE, X);
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = times(result, square);
        }
        square = times(square, square);
        exponent >>= 1;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_the_crc_that_others_compute() {
        // What `cksum -a crc32b` and zlib say.
        let known = [
            ("", 0),
            ("123456789", 0xcbf4_3926),
            ("abc\n", 1_200_128_334),
        ];
        for (text, crc) in known {
            let bytes = text.len() as u64;
            assert_eq!(Sum::of(text.as_bytes()), Sum { crc, bytes }, "{text}");
        }
    }

    #[test]
    fn parts_give_the_checksum_of_the_whole() {
        let whole: Vec<u8> = (0..5000u32).map(|i| ((i * i) >> 3) as u8).collect();
        for cuts in [&[0][..], &[1], &[5000], &[7, 7, 4096], &[1000, 1001, 4999]] {
            let mut sum = Sum::default();
            let mut from = 0;
            for &to in cuts.iter().chain(&[whole.len()]) {
                sum = sum.then(Sum::of(&whole[from..to]));
                from = to;
            }
            assert_eq!(sum, Sum::of(&whole), "{cuts:?}");
        }
        // Each bit counts.
        for at in [0, 2500, 4999] {
            let mut flipped = whole.clone();
            flipped[at] ^= 16;
            assert_ne!(Sum::of(&flipped), Sum::of(&whole));
        }
    }
}
