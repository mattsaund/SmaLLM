//! CRC-32, to tell a damaged result from the one that was made.
//!
//! This is the CRC of zlib, PNG and Ethernet, which `cksum -a crc32b` prints. A
//! flipped bit always changes it, and so does any damage within 32 bits in a
//! row. Of other damage it misses one in four billion.
//!
//! The checksum of a file comes from those of its lines ([`Sum::then`]). So it
//! says what the file has to be, and not what is read back from it.

/// The polynomial of the CRC, with its highest powers in the lowest bits.
const POLYNOMIAL: u32 = 0xedb8_8320;

/// The powers 0 and 1 of x, written like that.
const ONE: u32 = 1 << 31;
const X: u32 = 1 << 30;

/// What each value of a byte does to the checksum.
const TABLE: [u32; 256] = table();

const fn table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut value = byte as u32;
        let mut bit = 0;
        while bit < 8 {
            value = times_x(value);
            bit += 1;
        }
        table[byte] = value;
        byte += 1;
    }
    table
}

/// The checksum of some bytes, and how many they are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sum {
    pub crc: u32,
    pub bytes: u64,
}

impl Sum {
    pub fn of(bytes: &[u8]) -> Sum {
        let crc = bytes.iter().fold(!0u32, |crc, &byte| {
            (crc >> 8) ^ TABLE[usize::from(crc as u8 ^ byte)]
        });
        Sum {
            crc: !crc,
            bytes: bytes.len() as u64,
        }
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
const fn times_x(a: u32) -> u32 {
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
