//! Attention scores that change with the distance between two tokens.
//!
//! Models without positions of any other kind tell near tokens from far ones
//! this way. ALiBi (BLOOM, jina-bert-v2) lowers a score by a slope of its
//! head for every position in between. Steep heads look at what is near, flat
//! ones also at what is far:
//!
//! ```text
//! score  = q . k * scale - slope * |position of q - position of k|
//! ```
//!
//! T5 adds a number that was learned for the head and for the distance, with
//! one number for all distances of a range once they get long.
//!
//! Either depends on distances alone. So a cache of keys and values holds
//! nothing of it, and what is in the cache can be moved to other positions as
//! it is.

use crate::error::{Error, Result};
use crate::gguf::Gguf;

use super::weights::vector;

/// The distance past which T5 tells no more apart. It is the same in every
/// T5 there is, and no file gives it.
const FARTHEST: usize = 128;

/// Distances a table holds: those to both sides, and zero.
const OFFSETS: usize = 2 * FARTHEST + 1;

/// What T5 adds to the scores of one block.
pub struct Distances {
    /// For each head, the bias of a key that is from [`FARTHEST`] positions
    /// before the query to as many after it.
    table: Vec<f32>,
}

impl Distances {
    /// Reads the tensor `name`, which holds the biases of `n_head` heads for
    /// each of `buckets` ranges of distances. In a model that looks both
    /// ways, half of them are for the keys after the query.
    pub(super) fn bind(
        file: &Gguf,
        name: &str,
        n_head: usize,
        buckets: usize,
        both_ways: bool,
    ) -> Result<Distances> {
        check_buckets(buckets)?;
        let stored = vector(file, name, n_head * buckets)?;
        let mut table = vec![0.0; n_head * OFFSETS];
        for (head, row) in table.chunks_exact_mut(OFFSETS).enumerate() {
            for (index, bias) in row.iter_mut().enumerate() {
                let offset = index as isize - FARTHEST as isize;
                *bias = stored[bucket(offset, buckets, both_ways) * n_head + head];
            }
        }
        Ok(Distances { table })
    }

    /// Biases for `n_head` heads that `bias` makes of a head and an offset.
    #[cfg(test)]
    pub(super) fn of(n_head: usize, bias: impl Fn(usize, isize) -> f32) -> Distances {
        let table = (0..n_head * OFFSETS)
            .map(|at| bias(at / OFFSETS, (at % OFFSETS) as isize - FARTHEST as isize))
            .collect();
        Distances { table }
    }

    /// Adds the biases of head `head` to the scores that a query at
    /// `position` gives the keys from position `first` on.
    pub(super) fn add(&self, head: usize, position: usize, first: usize, scores: &mut [f32]) {
        let table = &self.table[head * OFFSETS..(head + 1) * OFFSETS];
        let end = first + scores.len();
        // The keys that the table tells apart, and the ends it has for the
        // others.
        let near = position.saturating_sub(FARTHEST).clamp(first, end);
        let far = (position + FARTHEST + 1).clamp(near, end);
        let (before, rest) = scores.split_at_mut(near - first);
        let (close, after) = rest.split_at_mut(far - near);
        before.iter_mut().for_each(|score| *score += table[0]);
        // `near` is at most that far before the query, or no key is close.
        if !close.is_empty() {
            let from = near + FARTHEST - position;
            for (score, bias) in close.iter_mut().zip(&table[from..]) {
                *score += bias;
            }
        }
        after
            .iter_mut()
            .for_each(|score| *score += table[OFFSETS - 1]);
    }
}

/// Checks a number of buckets from a file. Every range of distances needs
/// one, and the exact ones have to end before [`FARTHEST`].
pub(super) fn check_buckets(buckets: usize) -> Result<()> {
    match buckets {
        4..=128 => Ok(()),
        _ => Err(Error::unsupported(format!(
            "relative positions in {buckets} buckets"
        ))),
    }
}

/// The bucket of a key that is `offset` positions after the query, as
/// llama.cpp computes it: short distances have one each, and longer ones
/// share them, as many as the distance is long.
fn bucket(offset: isize, buckets: usize, both_ways: bool) -> usize {
    let (buckets, side, distance) = match both_ways {
        true => {
            let half = buckets / 2;
            let side = if offset > 0 { half } else { 0 };
            (half, side, offset.unsigned_abs())
        }
        false => (buckets, 0, offset.min(0).unsigned_abs()),
    };
    let exact = buckets / 2;
    if distance < exact {
        return side + distance;
    }
    // The mix of precisions is llama.cpp's. Some distances are at the edge
    // between two buckets.
    let ratio = (distance as f64 / exact as f64) as f32;
    let along = (ratio.ln() * (buckets - exact) as f32) as f64;
    let range = (FARTHEST as f64 / exact as f64).ln();
    let shared = (exact as f64 + along / range) as f32;
    side + (shared.floor() as usize).min(buckets - 1)
}

/// ALiBi's slope of each of `n_head` heads, as llama.cpp computes them: the first
/// `n` heads, the largest power of two there are, take the powers of
/// `2^(-steepest / n)`. Those after them take the odd powers of its root, so
/// that their slopes lie between the first ones.
pub(super) fn slopes(n_head: usize, steepest: f32) -> Vec<f32> {
    let Some(log) = n_head.checked_ilog2() else {
        return Vec::new();
    };
    let n = 1usize << log;
    let base = 2f32.powf(-steepest / n as f32);
    let root = 2f32.powf(-steepest / 2.0 / n as f32);
    (0..n_head)
        .map(|head| match head.checked_sub(n) {
            None => base.powf((head + 1) as f32),
            Some(after) => root.powf((2 * after + 1) as f32),
        })
        .collect()
}

/// Takes the bias off one head's scores, which a query at `position` gives
/// the positions from `first` on. They may lie on both sides of it.
pub(super) fn take_slope(scores: &mut [f32], first: usize, position: usize, slope: f32) {
    // The scores of the positions up to the query's own, and of those after
    // it. Both are walked away from the query, counting distances in 32 bits,
    // which the compiler turns into vectors of floats.
    let behind = scores.len().min((position + 1).saturating_sub(first));
    let (before, after) = scores.split_at_mut(behind);
    let middle = first + behind;
    let nearest = (position + 1).saturating_sub(middle) as i32;
    for (distance, score) in (nearest..).zip(before.iter_mut().rev()) {
        *score -= slope * distance as f32;
    }
    let nearest = middle.saturating_sub(position) as i32;
    for (distance, score) in (nearest..).zip(after) {
        *score -= slope * distance as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_distances_have_a_bucket_each() {
        // A decoder only looks back.
        for distance in 0..16 {
            assert_eq!(bucket(-distance, 32, false), distance as usize);
        }
        assert_eq!(bucket(5, 32, false), 0);
        // An encoder has half of the buckets for each side.
        for distance in 0..8 {
            assert_eq!(bucket(-distance, 32, true), distance as usize);
        }
        for distance in 1..8 {
            assert_eq!(bucket(distance, 32, true), 16 + distance as usize);
        }
    }

    #[test]
    fn longer_distances_share_buckets_as_in_the_paper() {
        // From 16 + 16 * ln(d / 16) / ln(128 / 16), rounded down.
        for (distance, expected) in [(16, 16), (17, 16), (20, 17), (32, 21), (64, 26), (100, 30)] {
            assert_eq!(bucket(-distance, 32, false), expected, "{distance}");
        }
        for distance in [128, 129, 1000, 100_000] {
            assert_eq!(bucket(-distance, 32, false), 31);
            assert_eq!(bucket(distance, 32, true), 31);
            assert_eq!(bucket(-distance, 32, true), 15);
        }
        // Every bucket is in range, whatever the number of them.
        for buckets in 4..=128 {
            for offset in -200..=200 {
                assert!(bucket(offset, buckets, false) < buckets);
                assert!(bucket(offset, buckets, true) < buckets);
            }
        }
        assert!(check_buckets(3).is_err() && check_buckets(129).is_err());
    }

    #[test]
    fn biases_are_added_by_distance() {
        let heads = 2;
        let table: Vec<f32> = (0..heads * OFFSETS).map(|index| index as f32).collect();
        let distances = Distances { table };
        let plain = |head: usize, position: usize, key: usize| {
            let offset = key as isize - position as isize;
            let offset = offset.clamp(-(FARTHEST as isize), FARTHEST as isize);
            (head * OFFSETS) as f32 + (offset + FARTHEST as isize) as f32
        };
        for (position, first, len) in [
            (0, 0, 1),
            (5, 0, 6),
            (300, 0, 301),
            (300, 250, 51),
            (300, 100, 20),
            (10, 0, 500),
            (200, 0, 900),
            (0, 0, 129),
            (0, 0, 130),
            (128, 0, 129),
            (129, 0, 130),
        ] {
            for head in 0..heads {
                let mut scores = vec![0.5; len];
                distances.add(head, position, first, &mut scores);
                for (index, score) in scores.iter().enumerate() {
                    let expected = 0.5 + plain(head, position, first + index);
                    assert_eq!(*score, expected, "{position} {first} {index}");
                }
            }
        }
    }

    #[test]
    fn slopes_are_powers_of_two_and_lie_between() {
        // Eight heads of the paper: a half, a quarter, and so on.
        let eight = slopes(8, 8.0);
        for (head, slope) in eight.iter().enumerate() {
            assert!((slope - 0.5f32.powi(head as i32 + 1)).abs() < 1e-6);
        }
        // Past a power of two, the rest are the first heads of twice as many,
        // every other one.
        let twelve = slopes(12, 8.0);
        assert_eq!(twelve[..8], eight);
        let sixteen = slopes(16, 8.0);
        for (index, slope) in twelve[8..].iter().enumerate() {
            assert!((slope - sixteen[2 * index]).abs() < 1e-6, "{index}");
        }
        assert_eq!(slopes(1, 8.0), [2f32.powi(-8)]);
        assert!(slopes(0, 8.0).is_empty());
    }

    #[test]
    fn the_bias_grows_with_the_distance_on_both_sides() {
        for (first, len, position) in [(0, 9, 8), (3, 4, 9), (0, 9, 3), (5, 4, 2), (4, 0, 4)] {
            let mut scores: Vec<f32> = (0..len).map(|index| index as f32 * 0.5).collect();
            take_slope(&mut scores, first, position, 0.25);
            for (index, score) in scores.iter().enumerate() {
                let distance = (first + index).abs_diff(position) as f32;
                let expected = index as f32 * 0.5 - 0.25 * distance;
                assert_eq!(*score, expected, "{first} {len} {position} at {index}");
            }
        }
    }
}
