//! DRY: a penalty on tokens that would go on repeating a sequence.
//!
//! The repetition penalty looks at single tokens, and so it also punishes
//! words that a text cannot do without. DRY looks for the longest stretch
//! at the end of the context that was there before. Each token that followed
//! it then is a token that would make the repetition one longer, and pays
//! `multiplier * base ^ (length - allowed length)`.
//!
//! Breakers, such as line ends, end a repetition: what comes before one does
//! not count. The steps and the numbers follow llama.cpp's sampler.

use std::collections::HashMap;

use super::{Candidate, SamplerConfig};
use crate::tokenizer::Tokenizer;

/// Breakers longer than this many bytes are cut.
const MAX_BREAKER_BYTES: usize = 40;

/// A breaker's tokens after the first, at most this many.
const MAX_BREAKER_TOKENS: usize = 20;

/// The text that breaks repetitions, as tokens.
#[derive(Default)]
pub(super) struct Breakers {
    /// For the first token of a breaker, the tokens that must follow it.
    /// None, for a token that holds a whole breaker.
    tails: HashMap<u32, Vec<Vec<u32>>>,
}

impl Breakers {
    /// Finds the tokens that hold a breaker, or the beginning of one. Each
    /// way a token can begin a breaker has the rest of it as its tail.
    pub(super) fn new(tokenizer: &Tokenizer, breakers: &[String]) -> Breakers {
        let mut tails: HashMap<u32, Vec<Vec<u32>>> = HashMap::new();
        let mut word = Vec::new();
        for text in breakers.iter().filter(|text| !text.is_empty()) {
            let mut end = text.len().min(MAX_BREAKER_BYTES);
            while !text.is_char_boundary(end) {
                end -= 1;
            }
            let text = &text[..end];
            let bytes = text.as_bytes();
            for token in 0..tokenizer.n_tokens() as u32 {
                word.clear();
                tokenizer.append_piece(token, true, &mut word);
                if word.windows(bytes.len()).any(|window| window == bytes) {
                    tails.entry(token).or_default().push(Vec::new());
                    continue;
                }
                // The token may end in the first bytes of the breaker.
                for length in (1..bytes.len().min(word.len() + 1)).rev() {
                    if !word.ends_with(&bytes[..length]) || !text.is_char_boundary(length) {
                        continue;
                    }
                    let mut tail = tokenizer.encode(&text[length..], false, false);
                    tail.truncate(MAX_BREAKER_TOKENS);
                    let known = tails.entry(token).or_default();
                    if !known.contains(&tail) {
                        known.push(tail);
                    }
                }
            }
        }
        Breakers { tails }
    }

    /// Whether `token` alone is a breaker.
    fn is_one(&self, token: u32) -> bool {
        self.tails
            .get(&token)
            .is_some_and(|tails| tails.iter().any(Vec::is_empty))
    }
}

/// Lowers the logits of the tokens that would lengthen a repetition at the
/// end of `history`. The candidates are in order of their tokens.
pub(super) fn apply(
    config: &SamplerConfig,
    breakers: &Breakers,
    history: &[u32],
    candidates: &mut [Candidate],
) {
    let allowed = config.dry_allowed_length;
    let recent = &history[history.len().saturating_sub(config.dry_penalty_last_n)..];
    let n = recent.len();
    if n <= allowed {
        return;
    }
    // Positions are counted back from the end, as the repetitions are.
    let back = |i: usize| recent[n - 1 - i];

    // The last breaker limits how long a repetition can be.
    let mut limit = n;
    for i in 0..n {
        let Some(tails) = breakers.tails.get(&back(i)) else {
            continue;
        };
        let longest = tails
            .iter()
            .filter(|tail| {
                tail.len() <= i
                    && tail
                        .iter()
                        .enumerate()
                        .all(|(offset, &token)| token == back(i - offset - 1))
            })
            .map(Vec::len)
            .max();
        if let Some(longest) = longest {
            limit = i - longest;
            break;
        }
    }
    if limit < allowed {
        return;
    }

    // How much of the end of the context also ends at each position, by the
    // Z-algorithm on the reversed context. `z[k]` is for the position `k`
    // back from the end.
    let mut z = vec![0usize; n];
    let (mut left, mut right) = (0, 0);
    for k in 1..n {
        let known = if k <= right {
            z[k - left].min(right - k + 1)
        } else {
            0
        };
        let mut length = known;
        // A match that reaches the edge of what is known may go on.
        if k + length > right {
            while k + length < n && back(length) == back(k + length) {
                length += 1;
            }
            if length > 0 {
                (left, right) = (k, k + length - 1);
            }
        }
        z[k] = length;
    }

    // The token after each repeated stretch would repeat it once more.
    let mut longest: HashMap<u32, usize> = HashMap::new();
    for (k, &length) in z.iter().enumerate().skip(1) {
        let length = length.min(limit);
        if length >= allowed {
            let known = longest.entry(back(k - 1)).or_default();
            *known = length.max(*known);
        }
    }

    // The penalty, with the exponent kept below what a float can hold.
    let most = if config.dry_base > 1.000001 {
        (f64::from(f32::MAX).ln() / f64::from(config.dry_base).ln()) as usize
    } else {
        0
    };
    for (token, length) in longest {
        let Some(candidate) = candidates.get_mut(token as usize) else {
            continue;
        };
        if breakers.is_one(token) {
            continue;
        }
        let mut exponent = length - allowed;
        if most > 0 {
            exponent = exponent.min(most);
        }
        candidate.logit -= config.dry_multiplier * config.dry_base.powi(exponent as i32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The logits after the penalty, from all zeros.
    fn penalized(history: &[u32], breakers: &Breakers, config: &SamplerConfig) -> Vec<f32> {
        let mut candidates: Vec<Candidate> = (0..10)
            .map(|token| Candidate { token, logit: 0.0 })
            .collect();
        apply(config, breakers, history, &mut candidates);
        candidates.iter().map(|c| c.logit).collect()
    }

    fn config() -> SamplerConfig {
        SamplerConfig {
            dry_multiplier: 1.0,
            dry_base: 2.0,
            dry_allowed_length: 2,
            ..SamplerConfig::default()
        }
    }

    #[test]
    fn breakers_are_found_in_the_vocabulary() {
        use crate::testing::TinyModel;
        // The tokens are "w3", "w4" and so on.
        let bytes = TinyModel::new("llama", crate::tensor::TensorType::F32).build();
        let model = crate::Model::from_bytes(bytes).unwrap();
        let texts = ["w1".to_string(), "0w2".to_string(), String::new()];
        let breakers = Breakers::new(model.tokenizer(), &texts);
        assert!(breakers.is_one(10) && breakers.is_one(19));
        assert!(!breakers.is_one(5) && !breakers.is_one(21));
        // A token that ends like the beginning of one needs its rest.
        let rest = model.tokenizer().encode("w2", false, false);
        assert_eq!(breakers.tails[&20], [rest]);
        assert!(!breakers.tails.contains_key(&21));
    }

    /// The same, the slow way: every earlier position, compared token by
    /// token with the end.
    fn slow(history: &[u32], breaker: Option<u32>, config: &SamplerConfig) -> Vec<f32> {
        let n = history.len();
        let mut logits = vec![0.0; 10];
        let limit = match breaker {
            Some(b) => history.iter().rev().take_while(|&&t| t != b).count(),
            None => n,
        };
        for end in 1..n {
            let mut length = 0;
            while length < end && history[end - 1 - length] == history[n - 1 - length] {
                length += 1;
            }
            let length = length.min(limit);
            let token = history[end];
            if length >= config.dry_allowed_length && Some(token) != breaker {
                let penalty = config.dry_multiplier
                    * config
                        .dry_base
                        .powi((length - config.dry_allowed_length) as i32);
                let logit: &mut f32 = &mut logits[token as usize];
                *logit = logit.min(-penalty);
            }
        }
        logits
    }

    #[test]
    fn a_token_that_goes_on_repeating_pays_for_the_length() {
        let none = Breakers::default();
        // The example in llama.cpp's source: a b c c b c y a b c. Three
        // tokens repeat before c, two before y and one before b.
        let history = [0, 1, 2, 2, 1, 2, 7, 0, 1, 2];
        let logits = penalized(&history, &none, &config());
        assert_eq!(logits[2], -2.0);
        assert_eq!(logits[7], -1.0);
        assert_eq!(logits[1], 0.0);
        // Too short to repeat anything.
        assert_eq!(penalized(&[1, 1], &none, &config()), [0.0; 10]);
        assert_eq!(penalized(&[], &none, &config()), [0.0; 10]);
        // Only so far back.
        let near = SamplerConfig {
            dry_penalty_last_n: 5,
            ..config()
        };
        assert_eq!(penalized(&history, &none, &near), [0.0; 10]);
        // A penalty too large for a float is held to what one can hold.
        let long: Vec<u32> = vec![3; 500];
        assert!(penalized(&long, &none, &config())[3].is_finite());
    }

    #[test]
    fn breakers_end_a_repetition() {
        let breakers = Breakers {
            tails: HashMap::from([(2, vec![Vec::new()]), (5, vec![vec![6]])]),
        };
        let history = [0, 1, 2, 3, 4, 9, 0, 1, 2, 3, 4];
        // Two tokens since the breaker, so the repetition counts as two.
        assert_eq!(penalized(&history, &breakers, &config())[9], -1.0);
        assert_eq!(
            penalized(&history, &Breakers::default(), &config())[9],
            -8.0
        );
        // A breaker is never penalized itself.
        let history = [0, 1, 2, 0, 1];
        assert_eq!(penalized(&history, &breakers, &config())[2], 0.0);
        assert_eq!(
            penalized(&history, &Breakers::default(), &config())[2],
            -1.0
        );
        // One of two tokens, at the very end.
        let history = [0, 1, 5, 6, 9, 0, 1, 5, 6];
        assert_eq!(penalized(&history, &breakers, &config()), [0.0; 10]);
    }

    #[test]
    fn the_penalty_matches_a_slow_search() {
        let mut seed = 5u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..3000 {
            let length = next() as usize % 40;
            let letters = 2 + round % 3;
            let history: Vec<u32> = (0..length).map(|_| (next() % letters) as u32).collect();
            let config = SamplerConfig {
                dry_allowed_length: (round % 4) as usize,
                ..config()
            };
            if config.dry_allowed_length == 0 {
                // Every token that follows any position would be penalized.
                continue;
            }
            assert_eq!(
                penalized(&history, &Breakers::default(), &config),
                slow(&history, None, &config),
                "{history:?}"
            );
            let breakers = Breakers {
                tails: HashMap::from([(0, vec![Vec::new()])]),
            };
            let mut got = penalized(&history, &breakers, &config);
            let want = slow(&history, Some(0), &config);
            // Below the allowed length nothing is penalized.
            got[0] = want[0];
            assert_eq!(got, want, "{history:?}");
        }
    }
}
