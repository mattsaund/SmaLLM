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
//! Guesses come from four places:
//!
//! - **The grammar.** Where it leaves one way to go on, such as the name of
//!   a JSON member, that is the guess.
//! - **The context.** What the last few tokens were followed by earlier is
//!   the guess ("prompt lookup"). It works for answers that repeat their
//!   prompt, as in summaries, edits of code and lists of like things.
//! - **A draft model**, small and of the same vocabulary, that writes the
//!   next tokens first.
//! - **A rest.** A model that writes while it listens chooses a token for each
//!   row of sound, and most say that there is nothing to write yet. That is
//!   the guess for the rows that wait (`media/voxtralrt.rs`).
//!
//! A guess that is wrong costs the arithmetic of its tokens, and those of a
//! draft model cost its own work as well. What that is depends on the machine
//! and the models, and how often guesses are right on the text. All of it is
//! measured along the way, in the time that a single token takes:
//!
//! - A token is guessed when the chance that it is reached and right is worth
//!   more than what it adds to the batch.
//! - A draft model is asked when it wins more than the context would. When it
//!   has cost more than it won, it rests for a few tokens.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::model::{Next, Session, is_media};
use crate::sampler::argmax;

/// Tokens at the end of the context that must have occurred before, in the
/// same order, for what followed them to be the guess.
const MIN_MATCH: usize = 3;

/// Longer matches than this are not told apart.
const MAX_MATCH: usize = 16;

/// Where a guess comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    /// What followed the last tokens earlier, this many of them.
    Match(usize),
    /// The only way a grammar leaves.
    Forced,
    /// A draft model.
    Draft,
    /// Nothing to write yet.
    Rest,
}

/// How often guesses are taken to be right before any was tried, by their
/// [record](Source::record).
const EXPECTED: [f64; 7] = [0.35, 0.5, 0.65, 0.85, 0.8, 0.8, 0.6];

impl Source {
    /// Where it is kept how often guess number `place` of a batch is right.
    /// Matches have four records: of three tokens, of four or five, up to
    /// nine, and longer ones. With each guess that is right, the match is a
    /// token longer.
    fn record(self, place: usize) -> usize {
        match self {
            Source::Match(length) => match length + place {
                0..=3 => 0,
                4..=5 => 1,
                6..=9 => 2,
                _ => 3,
            },
            Source::Forced => 4,
            Source::Draft => 5,
            Source::Rest => 6,
        }
    }
}

/// How often guesses were right of late.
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

/// What a draft model costs and wins, in the time of single tokens.
struct Drafts {
    /// What a run of it takes, as a running average. That is one guess, or a
    /// whole block of them.
    run: f64,
    /// What a try wins, as a running average.
    gain: f64,
    /// What the last tries won together. It counts up to a limit, so that what
    /// was won long ago does not make up for losses now ([`PATIENCE`]).
    balance: f64,
    /// Tokens to go on without it, and how many those are the next time.
    rest: usize,
    next_rest: usize,
    /// The most guesses that were right in a row. An older run counts less.
    longest: f64,
    /// How sure it was of the guesses of this step, one after another.
    sure: Vec<f64>,
    /// How many of its guesses it took to be right of late, and how many
    /// were.
    said: f64,
    right: f64,
    /// It was asked in this step.
    asked: bool,
}

/// What a draft model may lose before it rests, in the time of single tokens,
/// and what it may after a rest. Good tries and bad ones come by turns, so one
/// alone says little.
const PATIENCE: [f64; 2] = [3.0, 1.0];

/// Tokens of its first rest. Each one without a gain in between is twice as
/// long as the one before, up to the second number.
const RESTS: [usize; 2] = [4, 64];

/// How likely a token is right after one that is, about. Whether a draft model
/// is run again must be known before the next guess is.
const NEXT_CHANCE: f64 = 0.8;

/// How many guesses in a row a draft model is taken to get right at first.
const LONGEST_RUN: f64 = 16.0;

/// What is left of the longest run with each shorter one, and the places of a
/// block that are computed beyond it. More places take more time, and with
/// some models they make the first ones worse, since the places of a block
/// see each other.
const RUN_KEPT: f64 = 0.96;
const MORE_PLACES: usize = 3;

impl Drafts {
    fn new() -> Drafts {
        Drafts {
            run: 0.3,
            gain: 1.5,
            balance: PATIENCE[0],
            rest: 0,
            next_rest: RESTS[0],
            longest: LONGEST_RUN,
            sure: Vec::new(),
            said: 0.0,
            right: 0.0,
            asked: false,
        }
    }

    /// What is left of a chance that it tells. Some models are surer of
    /// themselves than they should be.
    fn trust(&self) -> f64 {
        let trust = (self.right + EXPECTATION_WEIGHT) / (self.said + EXPECTATION_WEIGHT);
        trust.clamp(0.25, 1.25)
    }

    /// Takes note that the first `right` of its guesses were, and that they
    /// won `gain`.
    fn settle(&mut self, right: usize, gain: f64) {
        // What comes after a wrong token says nothing.
        let tried = &self.sure[..self.sure.len().min(right + 1)];
        self.longest = (self.longest * RUN_KEPT).max(right as f64);
        self.said = self.said * RECORD_KEPT + tried.iter().sum::<f64>();
        self.right = self.right * RECORD_KEPT + right as f64;
        self.gain += 0.2 * (gain - self.gain);
        self.balance = (self.balance + gain).min(PATIENCE[0]);
        if gain > 0.0 {
            self.next_rest = RESTS[0];
        }
        if self.balance < 0.0 {
            self.balance = PATIENCE[1];
            self.rest = self.next_rest;
            self.next_rest = (2 * self.next_rest).min(RESTS[1]);
        }
    }
}

/// Decides how far to guess.
///
/// Each step evaluates a token and the guesses after it. It is told what the
/// step took ([`drafted`](Self::drafted), [`evaluated`](Self::evaluated)) and
/// what became of the guesses ([`turned_out`](Self::turned_out)).
pub(crate) struct Guesser {
    /// The most tokens to guess at a time. Zero makes no guesses.
    limit: usize,
    /// Seconds that one token takes to evaluate, as a running average.
    single: Option<f64>,
    /// What each guessed token adds to that, as a share of it. A token waits
    /// for memory, and the arithmetic of a few more fits into that time. So
    /// the first [`FEW`] of a batch have a cost, and those after them another.
    cost: [f64; 2],
    records: [Record; 7],
    drafts: Drafts,
    /// Tokens of the last steps, and what they took in single ones.
    won: f64,
    took: f64,
    /// Seconds that this step has taken so far.
    step: f64,
}

/// Guesses that fit into the time that a token waits for memory, about.
const FEW: usize = 7;

impl Guesser {
    pub fn new(limit: usize) -> Guesser {
        Guesser {
            limit,
            single: None,
            cost: [0.15; 2],
            records: [Record::default(); 7],
            drafts: Drafts::new(),
            won: EXPECTATION_WEIGHT,
            took: EXPECTATION_WEIGHT,
            step: 0.0,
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

    /// How many tokens come in the time of a single one. Never less than one,
    /// since tokens can always be evaluated one by one.
    fn pace(&self) -> f64 {
        (self.won / self.took).max(1.0)
    }

    /// What guess number `place` of a batch adds to it.
    fn added(&self, place: usize) -> f64 {
        let [few, more] = self.cost;
        if place < FEW { few } else { more.max(few) }
    }

    /// How likely guess number `place` must be reached and right to be worth
    /// its cost. The time that it adds could be spent on other tokens, at the
    /// pace that they come at, so guesses must be surer where many are right.
    fn least(&self, place: usize) -> f64 {
        self.added(place) * self.pace()
    }

    /// How often guess number `place` from `source` is right, when those
    /// before it are.
    fn chance(&self, source: Source, place: usize) -> f64 {
        let index = source.record(place);
        let record = &self.records[index];
        (record.right + EXPECTATION_WEIGHT * EXPECTED[index]) / (record.tried + EXPECTATION_WEIGHT)
    }

    /// How many of `count` guesses from `source` to evaluate. The chance
    /// that a token is reached and right must be worth its cost.
    pub fn worth(&mut self, source: Source, count: usize) -> usize {
        let mut reached = 1.0;
        for place in 0..count {
            reached *= self.chance(source, place);
            if reached <= self.least(place) {
                if place == 0 {
                    let record = &mut self.records[source.record(0)];
                    record.right *= RECORD_KEPT_UNUSED;
                    record.tried *= RECORD_KEPT_UNUSED;
                }
                return place;
            }
        }
        count
    }

    /// Whether to ask the draft model, where `count` guesses from `source`
    /// are the other way.
    fn asks(&mut self, source: Source, count: usize) -> bool {
        if self.drafts.rest > 0 {
            self.drafts.rest -= 1;
            return false;
        }
        let mut reached = 1.0;
        let gain: f64 = (0..count)
            .map(|place| {
                reached *= self.chance(source, place);
                reached - self.added(place)
            })
            .sum();
        count == 0 || self.drafts.gain > gain
    }

    /// Takes note that the draft model ran `runs` times in this step, which
    /// took `time`.
    fn drafted(&mut self, runs: usize, time: Duration) {
        let time = time.as_secs_f64();
        self.step += time;
        self.drafts.asked = true;
        if let Some(single) = self.single.filter(|&single| single > 0.0) {
            // It may have read a part of the prompt first.
            let run = time / single / runs.max(1) as f64;
            let run = run.min(4.0 * self.drafts.run);
            self.drafts.run += 0.2 * (run - self.drafts.run);
        }
    }

    /// Takes note that a token and `count` guesses after it took `time` to
    /// evaluate.
    pub fn evaluated(&mut self, count: usize, time: Duration) {
        let time = time.as_secs_f64();
        self.step += time;
        let single = match (self.single, count) {
            (None, _) => time,
            // A slow token among fast ones is most likely the system's doing.
            (Some(average), 0) => average + 0.2 * (time.min(2.0 * average) - average),
            // One token takes no longer than several do.
            (Some(average), _) => average.min(time),
        };
        self.single = Some(single);
        if count > 0 && single > 0.0 {
            let added = time / single - 1.0;
            let [few, more] = &mut self.cost;
            let (cost, each) = match count.checked_sub(FEW) {
                None | Some(0) => (few, added / count as f64),
                Some(rest) => (more, (added - *few * FEW as f64) / rest as f64),
            };
            *cost += 0.1 * (each.clamp(0.0, 2.0) - *cost);
        }
    }

    /// Takes note that of this step's `count` guesses from `source`, the first
    /// `right` were. That ends the step.
    pub fn turned_out(&mut self, source: Source, count: usize, right: usize) {
        if self.step == 0.0 {
            // Nothing was evaluated, as for the first token after a prompt.
            return;
        }
        // What comes after a wrong token says nothing.
        let mut last = None;
        for place in 0..count.min(right + 1) {
            let index = source.record(place);
            let record = &mut self.records[index];
            if last.replace(index) != Some(index) {
                record.right *= RECORD_KEPT;
                record.tried *= RECORD_KEPT;
            }
            record.right += f64::from(u8::from(place < right));
            record.tried += 1.0;
        }
        let single = self.single.filter(|&single| single > 0.0);
        let took = single.map_or(1.0, |single| self.step / single);
        self.step = 0.0;
        self.won = self.won * RECORD_KEPT + 1.0 + right as f64;
        self.took = self.took * RECORD_KEPT + took;
        if std::mem::take(&mut self.drafts.asked) {
            // One token would have taken the time of one.
            self.drafts.settle(right, 1.0 + right as f64 - took);
        }
    }
}

/// Guesses up to `limit` tokens after the context of `session` and `next`,
/// from what followed them before or with its draft model.
pub(super) fn find(
    session: &mut Session,
    next: u32,
    limit: usize,
    guesser: &mut Guesser,
    out: &mut Vec<u32>,
) -> Source {
    let found = look_up(session.tokens(), next, limit, out).unwrap_or(Source::Match(0));
    // An answer ends before its end token is evaluated.
    let tokenizer = session.model().tokenizer();
    let end = out.iter().position(|&token| tokenizer.is_end(token));
    out.truncate(guesser.worth(found, end.unwrap_or(out.len())));
    if session.has_drafter() && guesser.asks(found, out.len()) {
        out.clear();
        draft(session, next, limit, guesser, out);
        return Source::Draft;
    }
    found
}

/// Guesses up to `limit` tokens after the context of `session` and `next`
/// with its draft model, as long as they are worth it.
fn draft(
    session: &mut Session,
    next: u32,
    limit: usize,
    guesser: &mut Guesser,
    out: &mut Vec<u32>,
) {
    let begun = Instant::now();
    let model = Arc::clone(session.model());
    let (at_once, trust) = (session.drafts_at_once(), guesser.drafts.trust());
    // One more guess takes another run of most draft models. The others make a
    // block of them.
    let (run, limit) = match at_once {
        true => (
            0.0,
            limit.min(guesser.drafts.longest as usize + MORE_PLACES),
        ),
        false => (guesser.drafts.run * guesser.pace(), limit),
    };
    let mut sure = std::mem::take(&mut guesser.drafts.sure);
    sure.clear();
    let mut reached = 1.0;
    let mut runs = 0;
    session.draft(next, limit, out, &mut |place| {
        let least = guesser.least(runs);
        runs += 1;
        let best = argmax(place.scores);
        let chance = place.sure.unwrap_or_else(|| {
            let likely = crate::generate::Choice::new(place.scores, best, 0);
            likely.log_probability.exp()
        });
        reached *= (f64::from(chance) * trust).min(1.0);
        if reached <= least || model.tokenizer().is_end(best) {
            return Next::Nothing;
        }
        sure.push(f64::from(chance));
        match !at_once && reached * NEXT_CHANCE <= guesser.least(runs) + run {
            true => Next::Last(best as usize),
            false => Next::Token(best as usize),
        }
    });
    guesser.drafts.sure = sure;
    guesser.drafted(if at_once { 1 } else { runs }, begun.elapsed());
}

/// Guesses up to `limit` tokens after `context` and `next`, from what
/// followed the same tokens before. Returns what kind of match it was.
fn look_up(context: &[u32], next: u32, limit: usize, out: &mut Vec<u32>) -> Option<Source> {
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
        // What is no token cannot be evaluated again.
        if is_media(token) {
            break;
        }
        out.push(token);
    }
    Some(Source::Match(best.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Model, SessionConfig};
    use crate::tensor::TensorType;
    use crate::testing::TinyModel;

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
        assert_eq!(kind, Some(Source::Match(3)));
        let long = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        assert_eq!(look_up(&long, 10, 1, &mut out), Some(Source::Match(10)));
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

    const MS: Duration = Duration::from_millis(1);

    /// A step of a token and `count` guesses, of which `right` are. Each token
    /// takes 20 ms alone, and each guess adds `added`.
    fn step(guesser: &mut Guesser, source: Source, (count, right): (usize, usize), added: u32) {
        guesser.evaluated(count, MS * (20 + count as u32 * added));
        guesser.turned_out(source, count, right);
    }

    #[test]
    fn guesses_are_made_when_they_pay() {
        let mut guesser = Guesser::new(6);
        // Nothing is guessed before a single token's time is known.
        assert_eq!(guesser.room(100), 0);
        step(&mut guesser, Source::Match(3), (0, 0), 0);
        assert_eq!((guesser.room(100), guesser.room(2)), (6, 2));
        // Long matches are guessed further from than short ones.
        let short = guesser.worth(Source::Match(3), 6);
        let long = guesser.worth(Source::Match(10), 6);
        assert!(short < long, "{short} {long}");
        // Right guesses make more of them, and wrong ones none, for a while.
        for _ in 0..20 {
            step(&mut guesser, Source::Match(3), (6, 6), 4);
        }
        assert_eq!(guesser.worth(Source::Match(3), 6), 6);
        for _ in 0..60 {
            step(&mut guesser, Source::Match(3), (6, 0), 4);
        }
        assert_eq!(guesser.worth(Source::Match(3), 6), 0);
        let unused = (1..)
            .find(|_| guesser.worth(Source::Match(3), 6) > 0)
            .unwrap();
        assert!((10..1000).contains(&unused), "{unused}");
        // The kinds are judged apart.
        assert!(guesser.worth(Source::Forced, 6) > 2);
        // So are matches of other lengths. The third guess after a match of
        // three tokens is as good as the first after five.
        assert!(guesser.chance(Source::Match(4), 0) > 0.8);
        assert_eq!(
            guesser.chance(Source::Match(3), 2),
            guesser.chance(Source::Match(5), 0)
        );
        // Where a guess costs as much as a token, only sure ones are made.
        for _ in 0..50 {
            step(&mut guesser, Source::Match(10), (6, 6), 16);
        }
        assert_eq!(guesser.worth(Source::Match(4), 6), 0);
        assert!(guesser.worth(Source::Match(10), 6) > 0);
        // A limit of zero never guesses.
        let mut off = Guesser::new(0);
        step(&mut off, Source::Match(3), (0, 0), 0);
        assert_eq!(off.room(100), 0);
    }

    /// The first guesses fit in the time that a token waits for memory, and
    /// more of them do not.
    #[test]
    fn guesses_after_the_first_few_have_a_cost_of_their_own() {
        let mut guesser = Guesser::new(15);
        step(&mut guesser, Source::Forced, (0, 0), 0);
        assert_eq!(guesser.worth(Source::Match(16), 15), 11);
        for _ in 0..100 {
            // 1 ms each, and 6 ms for each after the seventh.
            for (count, took) in [(4, 24), (FEW, 27), (15, 75)] {
                guesser.evaluated(count, MS * took);
                guesser.turned_out(Source::Match(16), count, count / 2);
            }
        }
        let [few, more] = guesser.cost;
        assert!((few - 0.05).abs() < 0.001, "{few}");
        assert!((more - 0.3).abs() < 0.001, "{more}");
        // Where all cost the same, as on a slow processor, a batch that never
        // had more than a few says enough.
        for _ in 0..100 {
            guesser.evaluated(4, MS * 60);
        }
        assert_eq!(guesser.added(0), guesser.added(14));
    }

    /// A draft model that makes a block of guesses is asked for as many as are
    /// right in a row at times, and a few more.
    #[test]
    fn a_block_has_as_many_places_as_are_of_use() {
        let mut drafts = Drafts::new();
        let places = |drafts: &Drafts| drafts.longest as usize + MORE_PLACES;
        assert!(places(&drafts) > 15);
        for _ in 0..100 {
            drafts.settle(1, 0.5);
        }
        assert_eq!(places(&drafts), 1 + MORE_PLACES);
        drafts.settle(8, 5.0);
        assert_eq!(places(&drafts), 8 + MORE_PLACES);
        drafts.settle(1, 0.5);
        assert_eq!(places(&drafts), 7 + MORE_PLACES);
    }

    /// A step with a draft model that takes 10 ms and is `sure` of each of six
    /// guesses. Returns whether it was asked.
    fn drafted(guesser: &mut Guesser, sure: f64, right: usize) -> bool {
        let asked = guesser.asks(Source::Match(3), 0);
        let count = if asked { 6 } else { 0 };
        if asked {
            guesser.drafts.sure = vec![sure; count];
            guesser.drafted(1, 10 * MS);
        }
        step(guesser, Source::Draft, (count, right.min(count)), 1);
        asked
    }

    /// Nothing is read after an end token, so nothing is guessed from one on.
    #[test]
    fn guesses_end_where_the_answer_does() {
        let session = || {
            let model = TinyModel::new("llama", TensorType::F32).build();
            let config = SessionConfig {
                threads: 1,
                ..Default::default()
            };
            Session::new(Arc::new(Model::from_bytes(model).unwrap()), config).unwrap()
        };
        let mut target = session();
        let end = target.model().tokenizer().end_tokens()[0];
        // Every guess is worth its cost here.
        let mut guesser = Guesser::new(6);
        guesser.cost = [1e-9; 2];
        guesser.drafts.run = 0.0;
        // What stood before goes on past the end of an answer.
        let mut out = Vec::new();
        target.eval(&[1, 5, 9, 12, 8, end, 7, 1, 5, 9]).unwrap();
        find(&mut target, 12, 6, &mut guesser, &mut out);
        assert_eq!(out, [8]);
        // So would a draft model, here the same model as its target.
        let prompt = [1, 5, 9, 12, 5, 9, 12, 5];
        target.clear();
        target.eval(&prompt).unwrap();
        let mut answer = vec![argmax(target.logits())];
        while !target.model().tokenizer().is_end(answer[answer.len() - 1]) {
            target.eval(&answer[answer.len() - 1..]).unwrap();
            answer.push(argmax(target.logits()));
        }
        let from = answer.len() - 4;
        target.truncate(prompt.len() + from);
        target.set_drafter(session()).unwrap();
        out.clear();
        draft(&mut target, answer[from], 6, &mut guesser, &mut out);
        assert_eq!(out, answer[from + 1..from + 3]);
    }

    #[test]
    fn a_draft_model_rests_when_it_does_not_pay() {
        let mut guesser = Guesser::new(6);
        step(&mut guesser, Source::Draft, (0, 0), 0);
        // It costs 0.8 of a token, so one that is right is a gain.
        assert!((0..200).all(|_| drafted(&mut guesser, 0.8, 1)));
        // None are right. After a few tries it is asked less and less.
        let asked: Vec<usize> = (0..400).filter(|_| drafted(&mut guesser, 0.8, 0)).collect();
        let rests = asked.windows(2).map(|pair| pair[1] - pair[0] - 1);
        let rests: Vec<usize> = rests.filter(|&rest| rest > 0).collect();
        assert!((5..30).contains(&asked.len()), "{asked:?}");
        assert_eq!(rests.last(), Some(&RESTS[1]), "{rests:?}");
        assert!(rests.is_sorted(), "{rests:?}");
        // One good try after a rest, and it is asked again.
        while !drafted(&mut guesser, 0.8, 6) {}
        assert!((0..20).all(|_| drafted(&mut guesser, 0.8, 1)));
    }

    #[test]
    fn a_draft_model_is_believed_as_far_as_it_is_right() {
        let mut guesser = Guesser::new(6);
        step(&mut guesser, Source::Draft, (0, 0), 0);
        assert_eq!(guesser.drafts.trust(), 1.0);
        // It says 0.9 and is right on 1 of 2.
        for _ in 0..60 {
            drafted(&mut guesser, 0.9, 1);
        }
        let trust = guesser.drafts.trust();
        assert!((0.5..0.65).contains(&trust), "{trust}");
        // What was tried before the first wrong one is all right.
        for _ in 0..60 {
            drafted(&mut guesser, 0.9, 6);
        }
        let trust = guesser.drafts.trust();
        assert!((1.05..1.12).contains(&trust), "{trust}");
    }

    #[test]
    fn the_context_is_asked_first_where_it_wins_more() {
        let mut guesser = Guesser::new(6);
        step(&mut guesser, Source::Draft, (0, 0), 0);
        // Tries of the draft model win about two tokens.
        for _ in 0..60 {
            drafted(&mut guesser, 0.8, 3);
        }
        assert!(guesser.asks(Source::Match(3), 1));
        assert!(guesser.asks(Source::Match(10), 1));
        assert!(!guesser.asks(Source::Match(10), 6));
        // Guesses from there turn out wrong.
        for _ in 0..30 {
            step(&mut guesser, Source::Match(10), (6, 0), 1);
        }
        assert!(guesser.asks(Source::Match(10), 6));
    }
}
