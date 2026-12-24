//! What generating takes: a batch of a few tokens, by how many there are, and a
//! run of the draft model. It decides how far to guess ahead.
//!
//! A token waits for memory, and the arithmetic of a few more fits into that
//! time. So each of the first few rows after one adds little, and those after
//! them have a cost of their own:
//!
//! ```text
//! time = single + few * (rows up to the seventh) + more * (rows after it)
//! ```
//!
//! All three depend on the machine, the model and how long the context is, and
//! on what else runs, so they are learned from the batches themselves. One
//! batch gives a single number for all three. What it changes in each depends
//! on how well that is known (a Kalman filter): a batch of one row says what a
//! token takes, and larger ones then say what a row adds. What no batch tells
//! apart, such as when all have the same size, stays as it was known.

use std::time::Duration;

/// Rows after the first that fit into the time that a token waits for memory,
/// about.
const FEW: usize = 7;

/// What a row is taken to add before batches of different sizes were seen, as a
/// share of the first one, and the least that it can. It never adds more than
/// it takes alone.
const EXPECTED: f64 = 0.1;
const LEAST: f64 = 0.02;

/// How far the three may be off at first, as shares of the first row, and how
/// much of what is off is so in both costs of a row.
const DOUBT: [f64; 3] = [0.5, 0.1, 0.1];
const COMMON: f64 = 0.8;

/// How far they move from one batch to the next, as the context grows and
/// other programs come and go.
const DRIFT: [f64; 3] = [0.01, 0.005, 0.005];

/// How far the time of a batch is off by chance, as a share of it.
const CHANCE: f64 = 0.2;

/// A batch that takes so many times what it should was held up by the system.
const LONGEST: f64 = 2.0;

/// What a run of a draft model is taken to need before there was one, as a
/// share of a token.
const EXPECTED_RUN: f64 = 0.3;

/// What the last run of it counts for in the average, and how many times that
/// average it may take. The first one may read a part of the prompt.
const LAST_RUN: f64 = 0.2;
const LONGEST_RUN: f64 = 4.0;

/// The times of batches and of draft models, as far as they are known.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cost {
    /// Seconds of a batch of one row, and of each row after it.
    fit: Option<[f64; 3]>,
    /// The squares of how far each is off, and the products of two of them.
    doubt: [[f64; 3]; 3],
    /// Seconds of a run of the draft model, and the tries with it so far.
    run: f64,
    tries: usize,
    /// Tests may have them stay as they are.
    #[cfg(test)]
    still: bool,
}

impl Cost {
    pub fn new() -> Cost {
        Cost {
            fit: None,
            doubt: [[0.0; 3]; 3],
            run: 0.0,
            tries: 0,
            #[cfg(test)]
            still: false,
        }
    }

    /// Where only the first row takes time, whatever is measured. For tests
    /// that need guesses, since what they cost a tiny model is up to chance.
    #[cfg(test)]
    pub fn free() -> Cost {
        Cost::fixed(1.0, 1e-9)
    }

    /// Where a row alone takes `single` seconds and each one after it `added`,
    /// whatever is measured.
    #[cfg(test)]
    pub fn fixed(single: f64, added: f64) -> Cost {
        Cost {
            fit: Some([single, added, added]),
            tries: 1,
            still: true,
            ..Cost::new()
        }
    }

    /// Seconds that one row alone takes. None before there was a batch.
    pub fn single(&self) -> Option<f64> {
        self.fit.map(|[single, ..]| single)
    }

    /// What one more row adds to a batch that has `after` beside the first,
    /// as a share of the first.
    pub fn row(&self, after: usize) -> f64 {
        let Some([single, few, more]) = self.fit else {
            return EXPECTED;
        };
        let added = if after < FEW { few } else { more.max(few) };
        added / single
    }

    /// What `count` rows add to the first one.
    pub fn rows(&self, count: usize) -> f64 {
        (0..count).map(|after| self.row(after)).sum()
    }

    /// What a run of the draft model takes, as a share of a row alone.
    pub fn run(&self) -> f64 {
        match (self.tries, self.single()) {
            (1.., Some(single)) => self.run / single,
            _ => EXPECTED_RUN,
        }
    }

    /// Takes note that the draft model took `time` to run so many times.
    pub fn drafted(&mut self, runs: usize, time: Duration) {
        #[cfg(test)]
        if self.still {
            return;
        }
        let Some(single) = self.single().filter(|_| runs > 0) else {
            return;
        };
        let known = self.run() * single;
        let run = (time.as_secs_f64() / runs as f64).min(LONGEST_RUN * known);
        self.tries += 1;
        let rate = (1.0 / self.tries as f64).max(LAST_RUN);
        self.run = known + rate * (run - known);
    }

    /// Takes note of a batch of `rows` rows that took `time`.
    pub fn see(&mut self, rows: usize, time: Duration) {
        #[cfg(test)]
        if self.still {
            return;
        }
        let after = rows.saturating_sub(1);
        let parts = [1, after.min(FEW), after.saturating_sub(FEW)].map(|part| part as f64);
        let time = time.as_secs_f64().max(1e-9);
        let mut fit = self.fit.unwrap_or_else(|| {
            let single = time / (1.0 + EXPECTED * after as f64);
            let [first, few, more] = DOUBT.map(|share| share * single);
            let both = COMMON * few * more;
            self.doubt = [
                [first * first, 0.0, 0.0],
                [0.0, few * few, both],
                [0.0, both, more * more],
            ];
            [single, EXPECTED * single, EXPECTED * single]
        });
        for (at, drift) in DRIFT.iter().enumerate() {
            self.doubt[at][at] += (drift * fit[0]).powi(2);
        }
        let dot = |a: &[f64; 3], b: &[f64; 3]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let expected = dot(&fit, &parts);
        let off = time.min(LONGEST * expected) - expected;
        // What of that is due to each of the three, by how far it may be off.
        let due = self.doubt.map(|row| dot(&row, &parts));
        let all = dot(&due, &parts) + (CHANCE * expected).powi(2);
        for (value, due) in fit.iter_mut().zip(due) {
            *value += due / all * off;
        }
        for (row, own) in self.doubt.iter_mut().zip(due) {
            for (value, other) in row.iter_mut().zip(due) {
                *value -= own * other / all;
            }
        }
        let single = fit[0].max(expected * LEAST);
        let [few, more] = [fit[1], fit[2]].map(|row| row.clamp(LEAST * single, single));
        self.fit = Some([single, few, more]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Milliseconds of a batch, for rows that add 1 and 3 to a first of 20.
    fn time(rows: usize) -> f64 {
        let after = rows - 1;
        20.0 + after.min(FEW) as f64 + 3.0 * after.saturating_sub(FEW) as f64
    }

    /// What is learned of batches of so many rows that took so many
    /// milliseconds.
    fn learn(batches: impl Iterator<Item = (usize, f64)>) -> Cost {
        let mut cost = Cost::new();
        batches.for_each(|(rows, ms)| cost.see(rows, Duration::from_secs_f64(ms / 1000.0)));
        cost
    }

    fn near(value: f64, expected: f64, within: f64) {
        assert!((value - expected).abs() < within, "{value}, not {expected}");
    }

    #[test]
    fn the_cost_of_a_row_is_found() {
        assert_eq!(Cost::new().single(), None);
        // One batch gives the time of a token, and rows cost what is expected.
        for rows in [1, 5] {
            let cost = learn([(rows, 30.0)].into_iter());
            near(cost.row(3), EXPECTED, 1e-9);
            near(
                cost.single().unwrap() * (1.0 + cost.rows(rows - 1)),
                0.03,
                1e-9,
            );
        }
        // With all sizes, with sizes that leave one row out as those of
        // several sessions do, and with one size after a single row.
        let sizes: [&[usize]; 3] = [&[1, 4, 8, 12, 16], &[4, 6, 8, 11], &[6]];
        for sizes in sizes {
            let first = (sizes.len() == 1).then_some(1);
            let rows = first.into_iter().chain(sizes.iter().copied().cycle());
            let cost = learn(rows.take(200).map(|rows| (rows, time(rows))));
            near(cost.single().unwrap(), 0.02, 0.0015);
            near(cost.row(0), 0.05, 0.02);
            if sizes.contains(&11) || sizes.contains(&16) {
                near(cost.row(FEW), 0.15, 0.02);
            }
        }
    }

    #[test]
    fn slow_batches_among_fast_ones_say_little() {
        // Every tenth is held up, and others are a little slow.
        let slow = [1.0, 1.1, 1.0, 1.2, 1.05, 1.0, 1.3, 1.0, 1.1, 9.0];
        let rows = |turn: usize| 1 + turn % 7;
        let batches = |turn: usize| (rows(turn), slow[(turn * 7) % 10] * time(rows(turn)));
        let cost = learn((0..400).map(batches));
        near(cost.single().unwrap(), 0.0235, 0.004);
        near(cost.row(0), 0.05, 0.05);
        // A first batch that waits for the drive is forgotten soon.
        let first = [(1, 500.0)].into_iter();
        let cost = learn(first.chain((0..40).map(|turn| (rows(turn), time(rows(turn))))));
        near(cost.single().unwrap(), 0.02, 0.003);
        // Where larger batches seem to be faster, rows still cost something.
        let cost = learn((0..50).map(|turn| [(1, 30.0), (6, 20.0)][turn % 2]));
        assert!(cost.row(0) >= LEAST && cost.single().unwrap() > 0.02);
    }

    #[test]
    fn a_run_of_the_draft_model_is_known_after_the_first() {
        let ms = |ms: f64| Duration::from_secs_f64(ms / 1000.0);
        // It means nothing before it is known what a token takes.
        let mut cost = Cost::new();
        cost.drafted(2, ms(8.0));
        assert_eq!(cost.run(), EXPECTED_RUN);
        cost.see(1, ms(20.0));
        cost.drafted(4, ms(8.0));
        near(cost.run(), 0.1, 1e-9);
        // One that reads the prompt first is not taken for what each costs.
        let mut cost = learn([(1, 20.0)].into_iter());
        cost.drafted(1, ms(900.0));
        near(cost.run(), LONGEST_RUN * EXPECTED_RUN, 1e-9);
        (0..20).for_each(|_| cost.drafted(1, ms(2.0)));
        near(cost.run(), 0.1, 0.02);
    }

    /// A context that grows makes a token slower, and other programs come and
    /// go.
    #[test]
    fn changes_are_followed() {
        let batches = |turn: usize| {
            let (rows, slow) = (1 + turn % 5, if turn < 100 { 1.0 } else { 2.0 });
            (rows, slow * time(rows))
        };
        near(learn((0..100).map(batches)).single().unwrap(), 0.02, 0.001);
        near(learn((0..200).map(batches)).single().unwrap(), 0.04, 0.003);
    }
}
