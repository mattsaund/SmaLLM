//! Guesses the tokens that come next, so that several are evaluated at once.
//!
//! Generating a token reads every weight from memory, and on most machines
//! that is what takes the time. A batch of a few tokens reads the weights
//! once for all of them. So where the next tokens can be guessed, the guess
//! is evaluated along with the token before it. Each guessed token is then
//! held to the one the sampler picks in its place. The first that differs
//! ends the batch, and the context is cut back to there.
//!
//! Every token is still picked by the sampler, from the logits it would have
//! had anyway: batches this small are computed exactly as single tokens are.
//! So a guess changes when a token is ready, and never which one it is.
//!
//! Guesses come from three places:
//!
//! - **The grammar.** Where it leaves one way to go on, such as the name of
//!   a JSON member, that is the guess.
//! - **The context.** What the last few tokens were followed by earlier is
//!   the guess ("prompt lookup"). It works for answers that repeat their
//!   prompt, as in summaries, edits of code and lists of like things.
//! - **A draft model**, small and of the same vocabulary, that writes the
//!   next tokens first.
//!
//! A guess that is wrong costs the arithmetic of its tokens. What that is
//! depends on the machine and the model, and how often guesses are right on
//! the text. Both are measured along the way, and a token is guessed when it
//! is likely enough to be right for what it costs.

use std::time::Duration;

use crate::model::Session;
use crate::sampler::argmax;

/// Tokens at the end of the context that must have occurred before, in the
/// same order, for what followed them to be the guess.
const MIN_MATCH: usize = 3;

/// Longer matches than this are not told apart.
const MAX_MATCH: usize = 16;

/// A draft model's token is guessed when it is at least this likely.
const MIN_DRAFT_PROBABILITY: f32 = 0.6;

/// Where a guess comes from. Each kind is right about as often as it was
/// before, and the surer ones are worth guessing further with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Source {
    /// What followed the last tokens earlier: matches of three tokens, of
    /// four or five, up to nine, and longer ones.
    Match3,
    Match4,
    Match6,
    Match10,
    /// The only way a grammar leaves.
    Forced,
    /// A draft model.
    Draft,
}

impl Source {
    /// The source of a guess from a match of `length` tokens.
    fn of_match(length: usize) -> Source {
        match length {
            0..=3 => Source::Match3,
            4..=5 => Source::Match4,
            6..=9 => Source::Match6,
            _ => Source::Match10,
        }
    }

    /// How often it is taken to be right before it was tried.
    fn expected(self) -> f64 {
        match self {
            Source::Match3 => 0.35,
            Source::Match4 => 0.5,
            Source::Match6 => 0.65,
            Source::Match10 => 0.85,
            Source::Forced => 0.8,
            Source::Draft => 0.8,
        }
    }
}

/// How often a source was right of late.
#[derive(Clone, Copy, Default)]
struct Record {
    right: f64,
    tried: f64,
}

/// What the expectation counts for, in tries.
const EXPECTATION_WEIGHT: f64 = 4.0;

/// What is left of a record after each guess, and after each time none was
/// made because of it. A source that was wrong gets another chance in time.
const RECORD_KEPT: f64 = 0.92;
const RECORD_KEPT_UNUSED: f64 = 0.985;

/// Decides how far to guess.
pub(super) struct Guesser {
    /// The most tokens to guess at a time. Zero makes no guesses.
    limit: usize,
    /// Seconds that one token takes to evaluate, as a running average.
    single: Option<f64>,
    /// What each guessed token adds to that, as a share of it. The second is
    /// for a draft model, whose own time counts too.
    cost: [f64; 2],
    records: [Record; 6],
}

impl Guesser {
    pub fn new(limit: usize) -> Guesser {
        Guesser {
            limit,
            single: None,
            cost: [0.15, 0.4],
            records: [Record::default(); 6],
        }
    }

    /// The most tokens there can be guesses for, with room for `room`. None
    /// before it is known what a single token takes.
    pub fn room(&self, room: usize) -> usize {
        match self.single {
            Some(_) => self.limit.min(room),
            None => 0,
        }
    }

    /// How many of `count` guesses from `source` to evaluate. The chance
    /// that a token is reached and right must be worth its cost.
    pub fn worth(&mut self, source: Source, count: usize) -> usize {
        let record = &mut self.records[source as usize];
        let chance = (record.right + EXPECTATION_WEIGHT * source.expected())
            / (record.tried + EXPECTATION_WEIGHT);
        let cost = self.cost[usize::from(source == Source::Draft)];
        let mut reached = 1.0;
        for index in 0..count {
            reached *= chance;
            if reached <= cost {
                if index == 0 {
                    record.right *= RECORD_KEPT_UNUSED;
                    record.tried *= RECORD_KEPT_UNUSED;
                }
                return index;
            }
        }
        count
    }

    /// Takes note that one token without a guess took `time`.
    pub fn evaluated_one(&mut self, time: Duration) {
        let time = time.as_secs_f64();
        self.single = Some(match self.single {
            // A slow token among fast ones is most likely the system's doing.
            Some(average) => average + 0.2 * (time.min(2.0 * average) - average),
            None => time,
        });
    }

    /// Takes note that of `count` guesses from `source`, the first `right`
    /// were, and that making and evaluating them took `time`.
    pub fn evaluated_guess(&mut self, source: Source, count: usize, right: usize, time: Duration) {
        // What comes after a wrong token says nothing.
        let tried = right + usize::from(right < count);
        let record = &mut self.records[source as usize];
        record.right = record.right * RECORD_KEPT + right as f64;
        record.tried = record.tried * RECORD_KEPT + tried as f64;
        if let Some(single) = self.single.filter(|&single| single > 0.0) {
            let added = (time.as_secs_f64() / single - 1.0) / count.max(1) as f64;
            let cost = &mut self.cost[usize::from(source == Source::Draft)];
            *cost += 0.1 * (added.clamp(0.0, 2.0) - *cost);
        }
    }
}

/// Guesses up to `limit` tokens after `context` and `next`, from what
/// followed the same tokens before. Returns what kind of match it was.
pub(super) fn look_up(
    context: &[u32],
    next: u32,
    limit: usize,
    out: &mut Vec<u32>,
) -> Option<Source> {
    let n = context.len();
    let at = |i: usize| if i < n { context[i] } else { next };
    // The longest match, and of equally long ones the latest. A match ends
    // at `end`, where `next` was before.
    let mut best = (MIN_MATCH - 1, 0);
    for end in (MIN_MATCH - 1..n).rev() {
        if at(end) != next {
            continue;
        }
        let mut length = 1;
        while length < MAX_MATCH && length <= end && at(end - length) == at(n - length) {
            length += 1;
        }
        if length > best.0 {
            best = (length, end);
            if length == MAX_MATCH {
                break;
            }
        }
    }
    if best.0 < MIN_MATCH {
        return None;
    }
    // A match that reaches into the end goes on with what it guessed.
    let first = out.len();
    for index in 0..limit {
        let position = best.1 + 1 + index;
        let token = match position.checked_sub(n + 1) {
            Some(guessed) => out[first + guessed],
            None => at(position),
        };
        out.push(token);
    }
    Some(Source::of_match(best.0))
}

/// Guesses up to `limit` tokens after `context` and `next` with a draft
/// model, as long as it finds them likely.
pub(super) fn draft(
    drafter: &mut Session,
    context: &[u32],
    next: u32,
    limit: usize,
    out: &mut Vec<u32>,
) {
    // Bring the draft model's context in line.
    let shared = drafter
        .tokens()
        .iter()
        .zip(context)
        .take_while(|(a, b)| a == b)
        .count();
    drafter.truncate(shared);
    let mut missing = context[shared..].to_vec();
    missing.push(next);
    if drafter.tokens().len() + missing.len() + limit > drafter.n_ctx() {
        return;
    }
    for index in 0..limit {
        if drafter.eval(&missing).is_err() {
            return;
        }
        let token = argmax(drafter.logits());
        let likely = crate::generate::Choice::new(drafter.logits(), token, 0);
        if likely.log_probability < MIN_DRAFT_PROBABILITY.ln() {
            return;
        }
        out.push(token);
        missing.clear();
        missing.push(token);
        // The last guess is not evaluated by the draft model.
        if index + 1 == limit {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn guess(context: &[u32], next: u32, limit: usize) -> Vec<u32> {
        let mut out = Vec::new();
        look_up(context, next, limit, &mut out);
        out
    }

    #[test]
    fn what_followed_the_same_tokens_is_the_guess() {
        assert_eq!(guess(&[1, 2, 3, 4, 5, 9, 1, 2], 3, 3), [4, 5, 9]);
        // Two tokens are too few to go by.
        assert_eq!(guess(&[7, 2, 3, 4, 5, 9, 1, 2], 3, 3), []);
        assert_eq!(guess(&[], 3, 3), []);
        assert_eq!(guess(&[1, 2], 3, 3), []);
        // The longer match wins over the later one.
        let context = [8, 1, 2, 3, 6, 1, 2, 3, 7, 8, 1, 2];
        assert_eq!(guess(&context, 3, 1), [6]);
        // Of equal ones, the later wins.
        let context = [1, 2, 3, 6, 5, 1, 2, 3, 7, 5, 4, 1, 2];
        assert_eq!(guess(&context, 3, 1), [7]);
        // A pattern that repeats itself goes on.
        assert_eq!(guess(&[4, 1, 2, 1, 2, 1], 2, 5), [1, 2, 1, 2, 1]);
        assert_eq!(guess(&[5, 5, 5], 5, 4), [5, 5, 5, 5]);
        // How long the match is says how sure it is.
        let mut out = Vec::new();
        let kind = look_up(&[1, 2, 3, 9, 1, 2], 3, 1, &mut out);
        assert_eq!(kind, Some(Source::Match3));
        let long = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        assert_eq!(look_up(&long, 10, 1, &mut out), Some(Source::Match10));
        assert_eq!(look_up(&long[..4], 10, 1, &mut out), None);
    }

    #[test]
    fn lookups_match_a_slow_search() {
        let mut seed = 3u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..4000 {
            let length = next() as usize % 40;
            let letters = 2 + next() % 4;
            let mut all: Vec<u32> = (0..=length).map(|_| (next() % letters) as u32).collect();
            // The longest suffix that also ends earlier, the slow way.
            let n = all.len();
            let mut best = (0, 0);
            for end in (0..n - 1).rev() {
                let mut matched = 0;
                while matched <= end && all[end - matched] == all[n - 1 - matched] {
                    matched += 1;
                }
                if matched.min(MAX_MATCH) > best.0 {
                    best = (matched.min(MAX_MATCH), end);
                }
            }
            let got = guess(&all[..n - 1], all[n - 1], 6);
            if best.0 < MIN_MATCH {
                assert!(got.is_empty(), "{all:?}");
                continue;
            }
            let mut want = Vec::new();
            for index in 0..6 {
                let token = all[best.1 + 1 + index];
                want.push(token);
                all.push(token);
            }
            assert_eq!(got, want, "{:?}", &all[..n]);
        }
    }

    #[test]
    fn guesses_are_made_when_they_pay() {
        let ms = Duration::from_millis;
        let mut guesser = Guesser::new(6);
        // Nothing is guessed before a single token's time is known.
        assert_eq!(guesser.room(100), 0);
        guesser.evaluated_one(ms(20));
        assert_eq!((guesser.room(100), guesser.room(2)), (6, 2));
        // Long matches are guessed further from than short ones.
        let short = guesser.worth(Source::Match3, 6);
        let long = guesser.worth(Source::Match10, 6);
        assert!(short < long, "{short} {long}");
        // Right guesses make more of them, and wrong ones none, for a while.
        for _ in 0..20 {
            guesser.evaluated_guess(Source::Match3, 6, 6, ms(20 + 6 * 4));
        }
        assert_eq!(guesser.worth(Source::Match3, 6), 6);
        for _ in 0..60 {
            guesser.evaluated_guess(Source::Match3, 6, 0, ms(20 + 6 * 4));
        }
        assert_eq!(guesser.worth(Source::Match3, 6), 0);
        let unused = (1..)
            .find(|_| guesser.worth(Source::Match3, 6) > 0)
            .unwrap();
        assert!((10..1000).contains(&unused), "{unused}");
        // The kinds are judged apart.
        assert!(guesser.worth(Source::Forced, 6) > 2);
        // Where a guess costs as much as a token, only sure ones are made.
        for _ in 0..50 {
            guesser.evaluated_guess(Source::Match10, 6, 6, ms(20 + 6 * 18));
        }
        assert_eq!(guesser.worth(Source::Match4, 6), 0);
        assert!(guesser.worth(Source::Match10, 6) > 0);
        // A draft model's own cost is another one.
        assert!(guesser.worth(Source::Draft, 6) > 0);
        // A limit of zero never guesses.
        let mut off = Guesser::new(0);
        off.evaluated_one(ms(20));
        assert_eq!(off.room(100), 0);
    }
}
