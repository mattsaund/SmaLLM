//! Which tokens a draft model scores.
//!
//! The output matrix has a row for each token, and in a small model that is
//! most of the weights: Qwen3.5 0.8B reads 208 of its 500 MB to score 248,320
//! tokens. A draft model that scores tokens with it pays for that with each
//! guess, though any one text uses few of them. So it scores the runs of 256
//! tokens that the text is likely to use, and guesses among those. On English
//! and on code that is an eighth of the matrix, with 95 of 100 tokens in it.
//!
//! How likely a run is used is reckoned from three things:
//!
//! - How often the text used it so far.
//! - How often it used one of the 8,192 tokens around it of late. In most
//!   vocabularies the words of a script are close together.
//! - Its number. A vocabulary is made by joining the pair that is most
//!   frequent, again and again, so the common tokens come first.
//!
//! A token that is not scored is never guessed. The target finds it anyway, so
//! that costs time and never changes an answer.

use std::ops::Range;

/// Tokens that are scored together or not at all.
pub(super) const RUN: usize = 256;

/// Runs that share what is known of the part of the vocabulary they are in.
const REGION: usize = 32;

/// What the use of a run, the use of its region and its number count for.
const PARTS: [f32; 3] = [0.6, 0.3, 0.1];

/// What is left of a token's weight after each one that follows it, among the
/// runs and among the regions. A name in a prompt is worth remembering for
/// long, and a change of the language should be noticed soon.
const KEPT: [f32; 2] = [0.999, 0.98];

/// Tokens that must be seen until their shares count for half.
const FEW: f32 = 4.0;

/// Tokens after which the choice is made again.
const RENEWED: usize = 8;

/// The number from which on tokens get rarer in proportion to their numbers.
const COMMON: f32 = 1000.0;

/// How often tokens were seen, by equal parts of a vocabulary.
struct Seen {
    /// Tokens of one part.
    size: usize,
    kept: f32,
    /// Tokens seen in each part, and in all. Older ones count less.
    parts: Vec<f32>,
    all: f32,
}

impl Seen {
    fn new(n_vocab: usize, size: usize, kept: f32) -> Seen {
        Seen {
            size,
            kept,
            parts: vec![0.0; n_vocab.div_ceil(size)],
            all: 0.0,
        }
    }

    fn see(&mut self, tokens: &[u32]) {
        let mut weight = self.kept.powi(tokens.len() as i32);
        self.parts.iter_mut().for_each(|part| *part *= weight);
        self.all *= weight;
        for &token in tokens {
            weight /= self.kept;
            // The numbers of media are far above those of tokens.
            if let Some(part) = self.parts.get_mut(token as usize / self.size) {
                *part += weight;
                self.all += weight;
            }
        }
    }

    /// The share of a part, and what it counts for: less while little was
    /// seen.
    fn share(&self, part: usize) -> f32 {
        self.parts[part] / (self.all + FEW)
    }

    fn weight(&self) -> f32 {
        self.all / (self.all + FEW)
    }
}

/// The tokens that a draft model scores with the target's output matrix.
pub(super) struct Listed {
    n_vocab: usize,
    /// Tokens of a run.
    run: usize,
    /// The least share of a text that makes a run worth its time.
    least: f32,
    runs: Seen,
    regions: Seen,
    /// The share of each run by its number alone.
    usual: Vec<f32>,
    /// Tokens seen since the choice was made.
    fresh: usize,
    ranges: Vec<Range<usize>>,
    tokens: Vec<u32>,
}

impl Listed {
    /// For a vocabulary of `n_vocab` tokens in runs of `run`. To score all of
    /// them takes `cost` times as long as the target takes for a token.
    pub fn new(n_vocab: usize, cost: f32, run: usize) -> Listed {
        // The share of the tokens below a number in English and in code, about.
        let below = |token: usize| {
            let share = |token: usize| (token as f32 / COMMON).ln_1p();
            share(token.min(n_vocab)) / share(n_vocab)
        };
        let usual = |at: usize| below((at + 1) * run) - below(at * run);
        let mut listed = Listed {
            n_vocab,
            run,
            least: cost * run as f32 / n_vocab as f32,
            runs: Seen::new(n_vocab, run, KEPT[0]),
            regions: Seen::new(n_vocab, REGION * run, KEPT[1]),
            usual: (0..n_vocab.div_ceil(run)).map(usual).collect(),
            fresh: 0,
            ranges: Vec::new(),
            tokens: Vec::new(),
        };
        listed.choose();
        listed
    }

    /// Takes note of the next tokens of the text.
    pub fn see(&mut self, tokens: &[u32]) {
        self.runs.see(tokens);
        self.regions.see(tokens);
        self.fresh += tokens.len();
        if self.fresh >= RENEWED {
            self.choose();
        }
    }

    /// Chooses the runs that are worth scoring.
    fn choose(&mut self) {
        self.fresh = 0;
        self.ranges.clear();
        self.tokens.clear();
        let [own, around, _] = PARTS;
        let rest = 1.0 - own * self.runs.weight() - around * self.regions.weight();
        for (at, usual) in self.usual.iter().enumerate() {
            let around = around * self.regions.share(at / REGION) / REGION as f32;
            let share = own * self.runs.share(at) + around + rest * usual;
            if share < self.least {
                continue;
            }
            let range = at * self.run..((at + 1) * self.run).min(self.n_vocab);
            match self.ranges.last_mut() {
                Some(last) if last.end == range.start => last.end = range.end,
                _ => self.ranges.push(range),
            }
        }
        if self.ranges.is_empty() {
            self.ranges.push(0..self.n_vocab);
        }
        // All of them in order need no list.
        if self.ranges[0] != (0..self.n_vocab) {
            let tokens = self.ranges.iter().cloned().flatten();
            self.tokens.extend(tokens.map(|token| token as u32));
        }
    }

    /// The tokens to score, by their numbers.
    pub fn ranges(&self) -> &[Range<usize>] {
        &self.ranges
    }

    /// The same one after another. Empty when they are all there are.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCAB: usize = 248_320;

    fn scored(listed: &Listed) -> usize {
        listed.ranges().iter().map(ExactSizeIterator::len).sum()
    }

    fn has(listed: &Listed, token: u32) -> bool {
        let token = token as usize;
        listed.ranges().iter().any(|range| range.contains(&token))
    }

    #[test]
    fn the_first_tokens_are_scored_and_those_that_the_text_uses() {
        let mut listed = Listed::new(VOCAB, 0.35, RUN);
        // Before anything is known, the common ones.
        assert!(has(&listed, 0) && has(&listed, 9_000));
        assert!(!has(&listed, 200_000));
        // A name that came up once is worth a look for a long time.
        listed.see(&[200_000; 1]);
        listed.see(&[300; 400]);
        assert!(has(&listed, 200_000) && has(&listed, 200_000 / 256 * 256));
        assert!(!has(&listed, 200_000 + 256));
        listed.see(&[300; 8000]);
        assert!(!has(&listed, 200_000));
        // The list has the same tokens as the ranges, in order.
        assert_eq!(listed.tokens().len(), scored(&listed));
        assert!(listed.tokens().is_sorted());
        assert!(listed.tokens().iter().all(|&token| has(&listed, token)));
        assert!(scored(&listed) < VOCAB / 4, "{}", scored(&listed));
    }

    #[test]
    fn a_change_of_the_language_is_noticed_soon() {
        let mut listed = Listed::new(VOCAB, 0.35, RUN);
        listed.see(&(0..2000).map(|i| i * 7 % 20_000).collect::<Vec<u32>>());
        assert!(!has(&listed, 105_000));
        // Thirty tokens from all over a region say that others of it will come.
        listed.see(&(0..30).map(|i| 98_304 + i * 271).collect::<Vec<u32>>());
        assert!(has(&listed, 105_000));
        assert!(!has(&listed, 190_000));
    }

    #[test]
    fn everything_is_scored_where_that_costs_nothing() {
        let mut listed = Listed::new(VOCAB, 0.0, RUN);
        assert_eq!(listed.ranges(), std::slice::from_ref(&(0..VOCAB)));
        assert!(listed.tokens().is_empty());
        // Media among the tokens are in no part.
        listed.see(&[u32::MAX; 20]);
        assert_eq!(scored(&listed), VOCAB);
        // A small vocabulary is one run, however dear it is.
        let small = Listed::new(100, 1.0, RUN);
        assert_eq!(small.ranges(), std::slice::from_ref(&(0..100)));
        assert!(small.tokens().is_empty());
    }
}
