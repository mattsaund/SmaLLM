//! The tokens of an answer, for whoever keeps them while it is written.
//!
//! A program that ends in the middle of a long answer, since someone stopped
//! it or the power went, need not lose it. What was written is a list of
//! tokens. Another run of the same request takes them as guesses
//! (`guess.rs`), up to 15 at a time, which is several times as fast as writing
//! them was. Guesses are checked, and every token is still picked by the
//! sampler. So the answer is the one that a run without a break would have
//! written, and nothing of the sampler has to be kept.
//!
//! One that goes on in another way, such as on a GPU instead of the CPU, may
//! pick another token at some place. The answer goes on from that one then.

use std::sync::{Arc, Mutex, MutexGuard};

/// An answer as far as it is written.
///
/// The thread that writes the answer puts the tokens in. Any other may take
/// them out at any time, to keep them.
#[derive(Debug, Default)]
pub struct Record(Mutex<Kept>);

#[derive(Debug, Default)]
struct Kept {
    tokens: Vec<u32>,
    /// How many of them were taken out.
    taken: usize,
}

impl Record {
    /// The record of an answer of which `tokens` were written before.
    pub fn new(tokens: Vec<u32>) -> Arc<Record> {
        let taken = tokens.len();
        Arc::new(Record(Mutex::new(Kept { tokens, taken })))
    }

    fn kept(&self) -> MutexGuard<'_, Kept> {
        let kept = self.0.lock();
        kept.unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// How many tokens there are.
    pub fn len(&self) -> usize {
        self.kept().tokens.len()
    }

    /// Whether nothing is written yet.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The tokens since the last call, and the place of the first of them in
    /// the answer. They take the place of any that were there before. `None`
    /// when there is nothing new.
    pub fn take(&self) -> Option<(usize, Vec<u32>)> {
        let mut kept = self.kept();
        let first = kept.taken;
        kept.taken = kept.tokens.len();
        (first < kept.taken).then(|| (first, kept.tokens[first..].to_vec()))
    }

    /// Whether there are tokens that [`take`](Self::take) has not given out.
    pub fn has_news(&self) -> bool {
        let kept = self.kept();
        kept.taken < kept.tokens.len()
    }

    /// All of the tokens.
    pub fn tokens(&self) -> Vec<u32> {
        self.kept().tokens.clone()
    }

    /// Up to `most` tokens from `place` on, which were written before.
    pub fn after(&self, place: usize, most: usize) -> Vec<u32> {
        let kept = self.kept();
        let left = kept.tokens.get(place..).unwrap_or_default();
        left[..left.len().min(most)].to_vec()
    }

    /// Takes note of the token at `place`. If another was there before, those
    /// after it are of no use any more.
    pub fn wrote(&self, place: usize, token: u32) {
        let mut kept = self.kept();
        if kept.tokens.get(place) != Some(&token) {
            kept.tokens.truncate(place);
            kept.tokens.push(token);
            kept.taken = kept.taken.min(place);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_gives_out_each_token_once() {
        let record = Record::new(vec![5, 6, 7]);
        assert_eq!(record.take(), None);
        assert_eq!(record.after(1, 9), [6, 7]);
        assert_eq!(record.after(0, 2), [5, 6]);
        assert_eq!(record.after(3, 2), []);
        // The same again is nothing new.
        for (place, token) in [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)] {
            record.wrote(place, token);
        }
        assert_eq!(record.take(), Some((3, vec![8, 9])));
        assert_eq!(record.take(), None);
        assert_eq!(record.len(), 5);
    }

    #[test]
    fn another_token_ends_what_was_there() {
        let record = Record::new(vec![5, 6, 7]);
        record.wrote(0, 5);
        record.wrote(1, 4);
        assert_eq!(record.after(2, 9), []);
        record.wrote(2, 3);
        assert_eq!(record.take(), Some((1, vec![4, 3])));
    }
}
