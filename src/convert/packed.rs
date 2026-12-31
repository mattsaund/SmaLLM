//! The experts of gpt-oss, whose weights have 4 bits already.
//!
//! In MXFP4, 32 neighbors share a scale. The files of Hugging Face have the weights in one
//! tensor and the scales in another one, and the matrices `gate` and `up` in turns. A
//! GGUF file has each scale before its weights, and a tensor for each matrix. So nothing
//! has to be computed, and nothing is lost. The bits only change places.

use super::weights::{Number, Weights};
use crate::error::{Error, Result};

/// How many weights share a scale, and how many bytes they have.
const BLOCK: usize = 32;
const BYTES: usize = BLOCK / 2;

/// A matrix of every expert, in this form.
pub struct Packed {
    /// The tensors with the weights and with the scales.
    weights: usize,
    scales: usize,
    /// The first row, and how far a row is from the one before it.
    first: usize,
    step: usize,
    /// How many blocks a row has.
    blocks: usize,
}

impl Packed {
    /// The matrices of all experts in the tensors `weights` and `scales`, which have
    /// `count` of them in turns. Their shapes come with them, as GGUF files have them.
    pub fn of(
        all: &Weights,
        [weights, scales]: [usize; 2],
        count: usize,
    ) -> Result<Vec<(Packed, Vec<usize>)>> {
        let [packed, scale] = [weights, scales].map(|index| &all.list[index]);
        let wrong = || {
            Error::format(format!(
                "tensors {} and {} are no weights in 4 bits with their scales",
                packed.name, scale.name
            ))
        };
        let &[experts, rows, blocks, BYTES] = &packed.shape[..] else {
            return Err(wrong());
        };
        let has_bytes = packed.number == Number::U8 && scale.number == Number::U8;
        if !has_bytes || scale.shape != [experts, rows, blocks] || rows % count != 0 {
            return Err(wrong());
        }
        let matrix = |first| {
            let matrix = Packed {
                weights,
                scales,
                first,
                step: count,
                blocks,
            };
            (matrix, vec![blocks * BLOCK, rows / count, experts])
        };
        Ok((0..count).map(matrix).collect())
    }

    /// Reads the row `row` into `out`, as a GGUF file has it.
    pub fn read(&self, all: &Weights, row: usize, out: &mut [u8]) {
        let first = (self.first + row * self.step) * self.blocks;
        let scales = &all.bytes(self.scales)[first..][..self.blocks];
        let weights = &all.bytes(self.weights)[first * BYTES..][..self.blocks * BYTES];
        let blocks = out.chunks_exact_mut(1 + BYTES);
        for ((block, scale), weights) in blocks.zip(scales).zip(weights.chunks_exact(BYTES)) {
            block[0] = *scale;
            put_apart(weights, &mut block[1..]);
        }
    }
}

/// Neighbors share a byte in the old files. In a block, a weight shares its byte with the
/// one 16 places after it.
fn put_apart(weights: &[u8], block: &mut [u8]) {
    let weight = |place: usize| weights[place / 2] >> (place % 2 * 4) & 15;
    for (place, byte) in block.iter_mut().enumerate() {
        *byte = weight(place) | weight(place + BYTES) << 4;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbors_are_put_apart() {
        // The weights 0, 1, 2 and so on, twice.
        let pair = |first: u8| first | (first + 1) << 4;
        let old: Vec<u8> = (0..16).map(|byte| pair(byte * 2 % 16)).collect();
        let mut new = [0; 16];
        put_apart(&old, &mut new);
        let twice: Vec<u8> = (0..16).map(|weight| weight | weight << 4).collect();
        assert_eq!(new[..], twice[..]);

        let mut old = [0; 16];
        old[8] = 0x70;
        put_apart(&old, &mut new);
        assert_eq!(new[1], 0x70);
        assert_eq!(new.iter().filter(|byte| **byte != 0).count(), 1);
    }
}
