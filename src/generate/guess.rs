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
//! Guesses come from five places:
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
//! - **An earlier run** that broke off in the middle of the answer
//!   (`record.rs`).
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
//!
//! A batch may have the tokens of several sessions, which get theirs from it at
//! little cost. Then a guess has to win more, since it takes time from all of
//! them. The sessions are taken to be alike.

use std::sync::Arc;
use std::time::Duration;

use crate::model::{Batch, Cost, Next, Session, is_media};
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
    /// What an earlier run wrote.
    Record,
}

/// How often guesses are taken to be right before any was tried, by their
/// [record](Source::record).
const EXPECTED: [f64; 8] = [0.35, 0.5, 0.65, 0.85, 0.8, 0.8, 0.6, 1.0];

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
            Source::Record => 7,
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

/// What a draft model wins, in the time of single tokens.
struct Drafts {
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

/// Tokens of its first rest. Each one is twice as long as the one before, up
/// to the second number, unless it has won back what it may lose.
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
        // One good try among bad ones is not enough.
        if self.balance == PATIENCE[0] {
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
    /// What one token takes to evaluate, what each guessed one adds, and what
    /// the draft model takes.
    cost: Cost,
    records: [Record; 8],
    drafts: Drafts,
    /// Tokens of the last steps, of all sessions, and what they took in single
    /// ones.
    won: f64,
    took: f64,
    /// Seconds that the draft model has taken in this step, and those of the
    /// batch. Zero before there is one.
    drafting: f64,
    step: f64,
    /// Sessions that the last batch had tokens of, and the rows in it that
    /// were not this one's.
    sessions: usize,
    others: usize,
}

impl Guesser {
    /// For at most `limit` guesses at a time. `cost` is what is known already
    /// of the time that generating takes.
    pub fn new(limit: usize, cost: Cost) -> Guesser {
        Guesser {
            limit,
            cost,
            records: [Record::default(); 8],
            drafts: Drafts::new(),
            won: EXPECTATION_WEIGHT,
            took: EXPECTATION_WEIGHT,
            drafting: 0.0,
            step: 0.0,
            sessions: 1,
            others: 0,
        }
    }

    /// The most tokens there can be guesses for, with room for `room`. None
    /// before it is known what a single token takes.
    pub fn room(&self, room: usize) -> usize {
        match self.cost.single() {
            Some(_) => self.limit.min(room),
            None => 0,
        }
    }

    /// How many tokens all sessions get in the time of a single one. Never
    /// less than they get without guesses.
    fn pace(&self) -> f64 {
        (self.won / self.took).max(self.plain_pace())
    }

    /// The same without guesses. One for a session alone.
    fn plain_pace(&self) -> f64 {
        self.sessions as f64 / (1.0 + self.cost.rows(self.sessions - 1))
    }

    /// What guess number `place` of a step adds to its batch, which may have
    /// rows of other sessions. Where that is not well known, the least that it
    /// may be.
    fn added(&self, place: usize) -> f64 {
        self.cost.row_at_best(self.others + place)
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
                    self.fade(source);
                }
                return place;
            }
        }
        count
    }

    /// Lets go of a little of what is known of first guesses from `source`,
    /// since none was made because of it.
    fn fade(&mut self, source: Source) {
        let record = &mut self.records[source.record(0)];
        record.right *= RECORD_KEPT_UNUSED;
        record.tried *= RECORD_KEPT_UNUSED;
    }

    /// Whether guesses of the draft model can be worth its time, when they are
    /// right as often as those of late.
    fn may_win(&self, at_once: bool) -> bool {
        let (run, pace) = (self.cost.run(), self.pace());
        // Either each guess takes a run, or all of them do.
        let (each, all) = if at_once { (0.0, run) } else { (run, 0.0) };
        let mut reached = 1.0;
        let mut gain = -all * pace;
        for place in 0..self.limit {
            reached *= self.chance(Source::Draft, place);
            let win = reached - (self.added(place) + each) * pace;
            if win <= 0.0 {
                break;
            }
            gain += win;
        }
        gain > 0.0
    }

    /// Whether to ask the draft model, where `count` guesses from `source`
    /// are the other way. It makes one guess in a run, or all `at_once`.
    fn asks(&mut self, source: Source, count: usize, at_once: bool) -> bool {
        if self.drafts.rest > 0 {
            self.drafts.rest -= 1;
            return false;
        }
        if !self.may_win(at_once) {
            // It is asked again when this has faded.
            self.fade(Source::Draft);
            return false;
        }
        let (mut reached, pace) = (1.0, self.plain_pace());
        let gain: f64 = (0..count)
            .map(|place| {
                reached *= self.chance(source, place);
                reached - self.added(place) * pace
            })
            .sum();
        count == 0 || self.drafts.gain > gain
    }

    /// Takes note that the draft model took `time` in this step.
    fn drafted(&mut self, time: Duration) {
        self.drafting += time.as_secs_f64();
        self.drafts.asked = true;
    }

    /// Takes note of the `batch` that a token and `count` guesses after it were
    /// evaluated in.
    pub fn evaluated(&mut self, count: usize, batch: Batch) {
        self.step = batch.time.as_secs_f64();
        self.sessions = batch.sessions.max(1);
        self.others = batch.rows.saturating_sub(1 + count);
        self.cost = batch.cost;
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
        let (mut batch, mut drafting) = (1.0, 0.0);
        if let Some(single) = self.cost.single() {
            batch = self.step / single;
            drafting = self.drafting / single;
        }
        (self.step, self.drafting) = (0.0, 0.0);
        let sessions = self.sessions as f64;
        self.won = self.won * RECORD_KEPT + sessions * (1.0 + right as f64);
        self.took = self.took * RECORD_KEPT + sessions * drafting + batch;
        if std::mem::take(&mut self.drafts.asked) {
            // Without the draft model and its guesses, their time would have
            // been one for tokens as they come anyway.
            let share = count as f64 / (count + self.others).max(1) as f64;
            let spent = drafting + (batch - 1.0) * share;
            let gain = right as f64 - spent * self.plain_pace();
            self.drafts.settle(right, gain);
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
    if session.has_drafter() && guesser.asks(found, out.len(), session.drafts_at_once()) {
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
    let model = Arc::clone(session.model());
    let (at_once, trust) = (session.drafts_at_once(), guesser.drafts.trust());
    // One more guess takes another run of most draft models. The others make a
    // block of them.
    let (run, limit) = match at_once {
        true => (
            0.0,
            limit.min(guesser.drafts.longest as usize + MORE_PLACES),
        ),
        false => (guesser.cost.run() * guesser.pace(), limit),
    };
    let mut sure = std::mem::take(&mut guesser.drafts.sure);
    sure.clear();
    let mut reached = 1.0;
    let mut runs = 0;
    let took = session.draft(next, limit, out, &mut |place| {
        let least = guesser.least(runs);
        runs += 1;
        let best = argmax(place.scores);
        let chance = place.sure.unwrap_or_else(|| {
            let likely = crate::generate::Choice::new(place.scores, best, 0);
            likely.log_probability.exp()
        });
        reached *= (f64::from(chance) * trust).min(1.0);
        let token = place.tokens.get(best as usize).copied().unwrap_or(best);
        if reached <= least || model.tokenizer().is_end(token) {
            return Next::Nothing;
        }
        sure.push(f64::from(chance));
        match !at_once && reached * NEXT_CHANCE <= guesser.least(runs) + run {
            true => Next::Last(best as usize),
            false => Next::Token(best as usize),
        }
    });
    guesser.drafts.sure = sure;
    guesser.drafted(took);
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

    /// The guesser evaluates `count` guesses in a batch of `rows` rows of
    /// `sessions` sessions, which takes so many milliseconds.
    fn batch(guesser: &mut Guesser, count: usize, (rows, sessions): (usize, usize), took: u32) {
        let time = MS * took;
        let mut cost = guesser.cost;
        cost.see(rows, time);
        let batch = Batch {
            rows,
            sessions,
            time,
            cost,
        };
        guesser.evaluated(count, batch);
    }

    /// A step of a token and `count` guesses, of which `right` are. Each token
    /// takes 20 ms alone, and each guess adds `added`.
    fn step(guesser: &mut Guesser, source: Source, (count, right): (usize, usize), added: u32) {
        batch(guesser, count, (1 + count, 1), 20 + count as u32 * added);
        guesser.turned_out(source, count, right);
    }

    /// The draft model is `sure` of each of `count` guesses, and took so many
    /// milliseconds in one run.
    fn made(guesser: &mut Guesser, sure: f64, count: usize, took: u32) {
        guesser.drafts.sure = vec![sure; count];
        guesser.cost.drafted(1, MS * took);
        guesser.drafted(MS * took);
    }

    #[test]
    fn guesses_are_made_when_they_pay() {
        let mut guesser = Guesser::new(6, Cost::new());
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
        for _ in 0..100 {
            step(&mut guesser, Source::Match(10), (6, 6), 18);
            step(&mut guesser, Source::Match(10), (0, 0), 0);
        }
        assert_eq!(guesser.worth(Source::Match(4), 6), 0);
        assert!(guesser.worth(Source::Match(10), 6) > 0);
        // A limit of zero never guesses.
        let mut off = Guesser::new(0, Cost::new());
        step(&mut off, Source::Match(3), (0, 0), 0);
        assert_eq!(off.room(100), 0);
    }

    /// The first guesses fit in the time that a token waits for memory, and
    /// more of them do not.
    #[test]
    fn guesses_after_the_first_few_have_a_cost_of_their_own() {
        let mut guesser = Guesser::new(15, Cost::new());
        step(&mut guesser, Source::Forced, (0, 0), 0);
        assert!(guesser.worth(Source::Match(16), 15) > 10);
        for _ in 0..40 {
            // 1 ms each, and 14 ms for each after the seventh.
            for (count, took) in [(4, 24), (7, 27), (9, 55)] {
                batch(&mut guesser, count, (1 + count, 1), took);
                guesser.turned_out(Source::Match(16), count, count);
            }
        }
        assert_eq!(guesser.worth(Source::Match(16), 15), 7);
    }

    /// What a guess takes is time of all sessions that share a batch, so it has
    /// to win more.
    #[test]
    fn guesses_must_be_surer_with_several_sessions() {
        // How often a draft model is asked that takes 2 ms and is right half of
        // the time. A batch takes 20 ms, and 2 more for each row after the
        // first. The other sessions guess as much.
        let asked = |sessions: usize| {
            let mut guesser = Guesser::new(6, Cost::new());
            let shared = |guesser: &mut Guesser, count: usize| {
                let rows = sessions * (1 + count);
                batch(guesser, count, (rows, sessions), 18 + 2 * rows as u32);
            };
            shared(&mut guesser, 0);
            guesser.turned_out(Source::Draft, 0, 0);
            let mut asked = 0;
            for turn in 0..200 {
                let count = usize::from(guesser.asks(Source::Match(3), 0, false));
                if count > 0 {
                    made(&mut guesser, 0.5, 1, 2);
                }
                shared(&mut guesser, count);
                guesser.turned_out(Source::Draft, count, count * (turn % 2));
                asked += count;
            }
            (asked, guesser)
        };
        let ((alone, one), (among, five)) = (asked(1), asked(5));
        assert!(alone == 200 && among < 60, "{alone} {among}");
        // Five tokens without guesses take 28 ms, which is their pace.
        assert_eq!(one.plain_pace(), 1.0);
        let pace = five.plain_pace();
        assert!((pace - 5.0 / 1.4).abs() < 0.2, "{pace}");
        assert!(five.least(0) > 2.0 * one.least(0));
        // Rows of others come before its own.
        assert_eq!((one.others, five.others), (0, 4));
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
        let asked = guesser.asks(Source::Match(3), 0, true);
        let count = if asked { 6 } else { 0 };
        if asked {
            made(guesser, sure, count, 10);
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
        let mut guesser = Guesser::new(6, Cost::new());
        guesser.cost = Cost::free();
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
    fn a_guess_takes_time_from_all_sessions() {
        // A token takes 20 ms, and each one that is evaluated with it 2 more.
        let mut guesser = Guesser::new(6, Cost::fixed(0.02, 0.002));
        guesser.drafts.sure = vec![0.5];
        guesser.drafted(MS * 2);
        // Four sessions have a guess each, and this one's is right.
        batch(&mut guesser, 1, (8, 4), 34);
        guesser.turned_out(Source::Draft, 1, 1);
        // The draft model took a tenth of a token's time, and the guess did.
        // Without guesses the four get their tokens in 1.3 times that.
        let gain = 1.0 - 0.2 * 4.0 / 1.3;
        let average = 1.5 + 0.2 * (gain - 1.5);
        assert!((guesser.drafts.gain - average).abs() < 1e-9);
        // Four tokens and four guesses, if the others were as lucky.
        let kept = EXPECTATION_WEIGHT * RECORD_KEPT;
        assert!((guesser.won - (kept + 8.0)).abs() < 1e-9);
        assert!((guesser.took - (kept + 4.0 * 0.1 + 1.7)).abs() < 1e-9);
    }

    #[test]
    fn a_draft_model_rests_when_it_does_not_pay() {
        let mut guesser = Guesser::new(6, Cost::new());
        step(&mut guesser, Source::Draft, (0, 0), 0);
        // It costs 0.8 of a token, so one that is right is a gain.
        assert!((0..200).all(|_| drafted(&mut guesser, 0.8, 1)));
        // None are right. After a few tries it is asked less and less.
        let asked: Vec<usize> = (0..400).filter(|_| drafted(&mut guesser, 0.8, 0)).collect();
        assert!((5..30).contains(&asked.len()), "{asked:?}");
        let late = asked.iter().filter(|&&at| at >= 200).count();
        assert!((1..10).contains(&late), "{asked:?}");
        assert_eq!(guesser.drafts.next_rest, RESTS[1]);
        // One good try after a rest, and it is asked again.
        while !drafted(&mut guesser, 0.8, 6) {}
        assert!((0..20).all(|_| drafted(&mut guesser, 0.8, 1)));
    }

    #[test]
    fn a_draft_model_is_believed_as_far_as_it_is_right() {
        let mut guesser = Guesser::new(6, Cost::new());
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
        let mut guesser = Guesser::new(6, Cost::new());
        step(&mut guesser, Source::Draft, (0, 0), 0);
        // Tries of the draft model win about two tokens.
        for _ in 0..60 {
            drafted(&mut guesser, 0.8, 3);
        }
        assert!(guesser.asks(Source::Match(3), 1, true));
        assert!(guesser.asks(Source::Match(10), 1, true));
        assert!(!guesser.asks(Source::Match(10), 6, true));
        // Guesses from there turn out wrong.
        for _ in 0..30 {
            step(&mut guesser, Source::Match(10), (6, 0), 1);
        }
        assert!(guesser.asks(Source::Match(10), 6, true));
    }
}
