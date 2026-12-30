//! A checksum for files, which tells one that was damaged on the drive.
//!
//! This is XXH64, which reads many gigabytes a second. That matters for saved
//! contexts, which are as large as the memory they come from. It is no defense
//! against someone who changes a file on purpose.

use std::io::{Read, Result, Write};

const PRIMES: [u64; 5] = [
    0x9E37_79B1_85EB_CA87,
    0xC2B2_AE3D_27D4_EB4F,
    0x1656_67B1_9E37_79F9,
    0x85EB_CA77_C2B2_AE63,
    0x27D4_EB2F_1656_67C5,
];

/// Bytes that are taken in at a time.
const STRIPE: usize = 32;

/// The checksum of the bytes so far.
#[derive(Clone)]
pub struct Checksum {
    /// Four sums that are independent of each other, each of every fourth word.
    lanes: [u64; 4],
    /// Bytes that do not fill a stripe yet.
    rest: [u8; STRIPE],
    held: usize,
    len: u64,
}

impl Default for Checksum {
    fn default() -> Checksum {
        let [first, second, ..] = PRIMES;
        Checksum {
            lanes: [
                first.wrapping_add(second),
                second,
                0,
                0u64.wrapping_sub(first),
            ],
            rest: [0; STRIPE],
            held: 0,
            len: 0,
        }
    }
}

fn round(lane: u64, word: u64) -> u64 {
    let sum = lane.wrapping_add(word.wrapping_mul(PRIMES[1]));
    sum.rotate_left(31).wrapping_mul(PRIMES[0])
}

fn word(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().expect("eight bytes"))
}

impl Checksum {
    /// Adds bytes. It makes no difference in how many parts they come.
    pub fn add(&mut self, mut bytes: &[u8]) {
        self.len += bytes.len() as u64;
        if self.held > 0 {
            let fits = bytes.len().min(STRIPE - self.held);
            let (now, later) = bytes.split_at(fits);
            self.rest[self.held..self.held + fits].copy_from_slice(now);
            self.held += fits;
            bytes = later;
            if self.held < STRIPE {
                return;
            }
            let rest = self.rest;
            self.stripes(&rest);
            self.held = 0;
        }
        let whole = bytes.len() / STRIPE * STRIPE;
        self.stripes(&bytes[..whole]);
        let rest = &bytes[whole..];
        self.rest[..rest.len()].copy_from_slice(rest);
        self.held = rest.len();
    }

    fn stripes(&mut self, bytes: &[u8]) {
        let mut lanes = self.lanes;
        for stripe in bytes.chunks_exact(STRIPE) {
            for (lane, bytes) in lanes.iter_mut().zip(stripe.chunks_exact(8)) {
                *lane = round(*lane, word(bytes));
            }
        }
        self.lanes = lanes;
    }

    /// The checksum of all that was added.
    pub fn value(&self) -> u64 {
        let [first, second, third, fourth, fifth] = PRIMES;
        let mut hash = fifth;
        if self.len >= STRIPE as u64 {
            let turns = [1, 7, 12, 18];
            let turned = self.lanes.iter().zip(turns);
            hash = turned.fold(0u64, |sum, (lane, turn)| {
                sum.wrapping_add(lane.rotate_left(turn))
            });
            for lane in self.lanes {
                hash = (hash ^ round(0, lane))
                    .wrapping_mul(first)
                    .wrapping_add(fourth);
            }
        }
        hash = hash.wrapping_add(self.len);
        let mut words = self.rest[..self.held].chunks_exact(8);
        for bytes in &mut words {
            hash = (hash ^ round(0, word(bytes)))
                .rotate_left(27)
                .wrapping_mul(first)
                .wrapping_add(fourth);
        }
        let mut rest = words.remainder();
        if let Some((half, bytes)) = rest.split_first_chunk::<4>() {
            let half = u64::from(u32::from_le_bytes(*half));
            hash = (hash ^ half.wrapping_mul(first))
                .rotate_left(23)
                .wrapping_mul(second)
                .wrapping_add(third);
            rest = bytes;
        }
        for &byte in rest {
            hash = (hash ^ u64::from(byte).wrapping_mul(fifth))
                .rotate_left(11)
                .wrapping_mul(first);
        }
        hash = (hash ^ (hash >> 33)).wrapping_mul(second);
        hash = (hash ^ (hash >> 29)).wrapping_mul(third);
        hash ^ (hash >> 32)
    }
}

/// Writes to or reads from what it is around, and keeps the checksum of all
/// that went through.
pub struct Summed<S> {
    pub around: S,
    pub sum: Checksum,
}

impl<S> Summed<S> {
    pub fn new(around: S) -> Summed<S> {
        Summed {
            around,
            sum: Checksum::default(),
        }
    }
}

impl<S: Write> Write for Summed<S> {
    fn write(&mut self, bytes: &[u8]) -> Result<usize> {
        let count = self.around.write(bytes)?;
        self.sum.add(&bytes[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> Result<()> {
        self.around.flush()
    }
}

impl<S: Read> Read for Summed<S> {
    fn read(&mut self, bytes: &mut [u8]) -> Result<usize> {
        let count = self.around.read(bytes)?;
        self.sum.add(&bytes[..count]);
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(bytes: &[u8]) -> u64 {
        let mut sum = Checksum::default();
        sum.add(bytes);
        sum.value()
    }

    #[test]
    fn known_texts_have_the_known_sums() {
        for (text, sum) in [
            ("", 0xEF46_DB37_51D8_E999),
            ("a", 0xD24E_C4F1_A98C_6E5B),
            ("abc", 0x44BC_2CF5_AD77_0999),
            (
                "Nobody inspects the spammish repetition",
                0xFBCE_A83C_8A37_8BF1,
            ),
        ] {
            assert_eq!(of(text.as_bytes()), sum, "{text}");
        }
    }

    #[test]
    fn parts_have_the_sum_of_the_whole() {
        let bytes: Vec<u8> = (0..500u32).map(|n| (n * 7 % 251) as u8).collect();
        for len in 0..bytes.len() {
            let whole = of(&bytes[..len]);
            let mut sum = Checksum::default();
            for part in bytes[..len].chunks(1 + len % 45) {
                sum.add(part);
            }
            assert_eq!(sum.value(), whole, "{len}");
        }
        // Any bit that changes shows.
        let mut other = bytes.clone();
        for at in (0..bytes.len()).step_by(13) {
            other[at] ^= 1 << (at % 8);
            assert_ne!(of(&other), of(&bytes));
            other[at] = bytes[at];
        }
    }
}
