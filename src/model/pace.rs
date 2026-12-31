//! How many threads generate the fastest, and how they share the weights.
//!
//! A generated token reads every weight once, so it waits for memory. Two
//! cores can ask for all that a board's memory gives. Each further one only
//! has it switch between more places, which costs time. On a Raspberry Pi 5,
//! two threads make Falcon-H1 0.5B generate 12 percent faster than four, while
//! SmolLM2 135M, which has more to compute for each byte, is 17 percent slower
//! with two. Small pieces of the weights for each thread help there too, since
//! the threads then read next to each other: SmolLM2 gains 5 percent with
//! them on four threads. On two threads they lose.
//!
//! No rule says this for every machine and model. So steps of one token are
//! timed in other ways now and then, a few steps of each in turns, and the
//! fastest way stays. Where fewer threads are as fast they stay, since they
//! take less power.
//!
//! What is computed depends neither on the number of threads nor on the pieces
//! (`src/threads.rs`), so no answer changes with it.

use std::time::Duration;

/// Steps of a turn, and the turns of a comparison, of which each way has every
/// second one. The fastest step of a turn counts, so one that something held up
/// does no harm, nor does the first, which wakes threads.
const STEPS: u32 = 2;
const TURNS: usize = 4;

/// Steps from one search to the next. As long as nothing changes there are
/// twice as many each time, up to the second number.
const REST: u32 = 256;
const LONG_REST: u32 = 4096;

/// Fewer threads stay if a step takes at most so many times as long as with the
/// fastest way of the search. Anything else stays if it takes less than so many
/// times as long as what there is.
const AS_FAST: f64 = 1.01;
const FASTER: f64 = 0.98;

/// A way that is far slower is given up early: after its first turn if its
/// steps take so many times as long, and after its first step if that takes
/// longer still. One core in place of two takes up to twice as long, which
/// short answers would notice.
const SLOW_TURN: f64 = 1.25;
const SLOW_STEP: f64 = 1.55;

/// Threads that keep one stream of weights each without loss. More of them may
/// be faster with small pieces.
const STREAMS: usize = 2;

/// A way to share the work of a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Way {
    /// Threads that take part.
    pub threads: usize,
    /// Whether each takes the weights in small pieces.
    pub pieces: bool,
}

/// What a comparison changes.
#[derive(Clone, Copy, PartialEq)]
enum Change {
    Pieces,
    Fewer,
    More,
}

/// Finds the way in which steps of one token are the fastest.
pub struct Pace {
    /// The numbers of threads that can be chosen, the largest first.
    counts: Vec<usize>,
    /// The chosen way: the place of its number among them, and whether there
    /// are small pieces where the threads are enough for them.
    chosen: (usize, bool),
    /// The comparison that is going on.
    trial: Option<Trial>,
    /// Steps until the next search, and how many there were before this one.
    rest: u32,
    rested: u32,
    /// Whether the next search tries more threads.
    more: bool,
    /// How many times as long a step takes the chosen way as the fastest one of
    /// this search. It is made of what each comparison gave, since a memory
    /// that gets warm slows down in the middle of a search.
    behind: f64,
}

/// A comparison of the chosen way with another one.
struct Trial {
    change: Change,
    /// The other way.
    other: (usize, bool),
    /// Steps so far.
    steps: u32,
    /// The fastest step of each turn, in seconds. The chosen way has the first
    /// turn and the third.
    best: [f64; TURNS],
}

impl Trial {
    fn turn(&self) -> usize {
        (self.steps / STEPS) as usize
    }

    /// Takes note of a step. Returns how many times as long the other way takes
    /// as the chosen one, once that is known.
    fn took(&mut self, time: Duration) -> Option<f64> {
        let turn = self.turn();
        self.best[turn] = self.best[turn].min(time.as_secs_f64());
        self.steps += 1;
        let [own, other, own_again, other_again] = self.best;
        if self.turn() == TURNS {
            // The middle one of what turns next to each other say. So it does
            // not matter if everything gets slower at one point.
            let mut ratios = [other / own, other / own_again, other_again / own_again];
            ratios.sort_by(f64::total_cmp);
            return Some(ratios[1]);
        }
        let slow = if self.turn() == 2 {
            SLOW_TURN
        } else {
            SLOW_STEP
        };
        (turn == 1 && other > slow * own).then_some(other / own)
    }
}

impl Pace {
    /// Begins with `most` threads and large pieces. Fewer threads are tried if
    /// they are `free`, and small pieces in any case.
    pub fn new(most: usize, free: bool) -> Pace {
        let mut counts = vec![most.max(1)];
        let mut last = counts[0];
        while free && last > 1 {
            // A fourth less each time, or one.
            last -= (last / 4).max(1);
            counts.push(last);
        }
        let mut pace = Pace {
            counts,
            chosen: (0, false),
            trial: None,
            rest: 0,
            rested: 0,
            more: false,
            behind: 1.0,
        };
        pace.search();
        pace
    }

    fn way(&self, (place, pieces): (usize, bool)) -> Way {
        let threads = self.counts[place];
        Way {
            threads,
            pieces: pieces && threads > STREAMS,
        }
    }

    /// How the next step of one token is to be shared.
    pub fn next(&self) -> Way {
        let other = self.trial.as_ref().filter(|trial| trial.turn() % 2 == 1);
        self.way(other.map_or(self.chosen, |trial| trial.other))
    }

    /// The fastest way as far as is known.
    pub fn chosen(&self) -> Way {
        self.way(self.chosen)
    }

    /// Takes note of how long that step took.
    pub fn took(&mut self, time: Duration) {
        let Some(trial) = &mut self.trial else {
            self.rest = self.rest.saturating_sub(1);
            if self.rest == 0 {
                self.search();
            }
            return;
        };
        let Some(ratio) = trial.took(time) else {
            return;
        };
        let (change, way) = (trial.change, trial.other);
        let behind = self.behind * ratio;
        let better = match change {
            Change::Fewer => behind <= AS_FAST,
            Change::Pieces | Change::More => ratio < FASTER,
        };
        if better {
            self.chosen = way;
            self.behind = behind.max(1.0);
            self.rested = 0;
        }
        match (change, better) {
            (Change::Pieces, _) => self.compare(&self.directions()),
            // It may go on in the same direction.
            (_, true) => self.compare(&[change]),
            (_, false) => self.compare(&[]),
        }
    }

    /// Begins to compare again.
    fn search(&mut self) {
        self.behind = 1.0;
        let [one, two] = self.directions();
        self.compare(&[Change::Pieces, one, two]);
    }

    /// More threads or fewer, the one whose turn it is first. The other is for
    /// where there are no more or no fewer.
    fn directions(&self) -> [Change; 2] {
        match self.more {
            true => [Change::More, Change::Fewer],
            false => [Change::Fewer, Change::More],
        }
    }

    /// Compares the chosen way with what the first of these changes makes of
    /// it that is possible. If none is, the search is over.
    fn compare(&mut self, changes: &[Change]) {
        let (place, pieces) = self.chosen;
        let other = |change| match change {
            Change::Pieces if self.counts[place] > STREAMS => Some((place, !pieces)),
            Change::Fewer if place + 1 < self.counts.len() => Some((place + 1, pieces)),
            Change::More if place > 0 => Some((place - 1, pieces)),
            _ => None,
        };
        let found = changes
            .iter()
            .find_map(|&change| Some((change, other(change)?)));
        self.trial = found.map(|(change, other)| Trial {
            change,
            other,
            steps: 0,
            best: [f64::MAX; TURNS],
        });
        if self.trial.is_none() {
            self.rested = (2 * self.rested).clamp(REST, LONG_REST);
            self.rest = self.rested;
            self.more = !self.more;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Rng;

    /// Runs `steps` steps on a machine where a step takes `time`, and a few of
    /// them longer. Returns how long all of them took.
    fn run(pace: &mut Pace, steps: usize, time: &dyn Fn(Way) -> f64) -> f64 {
        let mut rng = Rng(7);
        let mut total = 0.0;
        for step in 0..steps {
            let noise = rng.floats(1, 0.0, 0.004)[0] as f64;
            let held_up = if step % 7 == 3 { 1.5 } else { 1.0 };
            let took = time(pace.next()) * (1.0 + noise) * held_up;
            pace.took(Duration::from_secs_f64(took));
            total += took;
        }
        total
    }

    /// What [`run`] takes at least, when every step takes `time`.
    fn least(steps: usize, time: f64) -> f64 {
        time * steps as f64 * (1.0 + 0.002) * (1.0 + 0.5 / 7.0)
    }

    /// Seconds of a step of `work` milliseconds for one core, on a memory that
    /// is busy with as many threads as `full`, and slower with each further
    /// one. Small pieces make no difference.
    fn board(work: f64, memory: f64, full: usize) -> Box<dyn Fn(Way) -> f64> {
        Box::new(move |way| {
            let switches = 1.0 + 0.05 * way.threads.saturating_sub(full) as f64;
            (work / way.threads as f64).max(memory * switches) / 1000.0
        })
    }

    /// Seconds of a step at these tokens a second: with 1 to 4 threads that
    /// take large pieces, and with 3 and 4 that take small ones.
    fn measured(large: [f64; 4], small: [f64; 2]) -> Box<dyn Fn(Way) -> f64> {
        Box::new(move |way| match way.pieces {
            true => 1.0 / small[way.threads - 3],
            false => 1.0 / large[way.threads - 1],
        })
    }

    fn way(threads: usize, pieces: bool) -> Way {
        Way { threads, pieces }
    }

    #[test]
    fn the_fastest_way_stays() {
        for (most, time, best) in [
            // Memory that two cores keep busy, a model that every core speeds
            // up, and one that is as fast on three.
            (4, board(40.0, 20.0, 2), way(2, false)),
            (4, board(40.0, 1.0, 4), way(4, false)),
            (4, board(60.0, 20.0, 4), way(3, false)),
            (8, board(100.0, 1.0, 8), way(8, false)),
            (8, board(100.0, 20.0, 5), way(5, false)),
            (64, board(100.0, 10.0, 9), way(9, false)),
            (2, board(40.0, 20.0, 2), way(2, false)),
            (2, board(20.0, 20.0, 1), way(1, false)),
            (1, board(20.0, 20.0, 1), way(1, false)),
            // A Raspberry Pi 5 with Llama 3.2 1B, Gemma 3 270M and SmolLM2.
            (
                4,
                measured([9.6, 15.7, 15.1, 14.3], [15.6, 15.6]),
                way(2, false),
            ),
            (
                4,
                measured([34.5, 43.7, 45.9, 44.6], [47.0, 47.1]),
                way(3, true),
            ),
            (
                4,
                measured([52.1, 82.7, 99.2, 99.2], [98.7, 104.0]),
                way(4, true),
            ),
        ] {
            let mut pace = Pace::new(most, true);
            assert_eq!(pace.next(), way(most, false));
            run(&mut pace, 120, &time);
            assert_eq!(pace.chosen(), best, "of {most}");
            // It stays, and looking again costs little.
            let steps = 20_000;
            let total = run(&mut pace, steps, &time);
            assert_eq!(pace.chosen(), best, "of {most}");
            let least = least(steps, time(best));
            assert!(total < 1.01 * least, "of {most}: {total} s, not {least}");
        }
    }

    /// A memory that gets slower in the middle of a search makes every way
    /// slower, and changes nothing about which is the fastest.
    #[test]
    fn a_memory_that_gets_warm_misleads_no_search() {
        let time = measured([9.6, 15.7, 15.1, 14.3], [15.6, 15.6]);
        for warm in 0..40 {
            let mut pace = Pace::new(4, true);
            for step in 0..60 {
                let slower = if step < warm { 1.0 } else { 1.04 };
                run(&mut pace, 1, &|way| slower * time(way));
            }
            assert_eq!(pace.chosen(), way(2, false), "warm after {warm} steps");
        }
    }

    /// Where the number was asked for, only the pieces change.
    #[test]
    fn a_number_that_was_asked_for_stays() {
        let time = measured([52.1, 82.7, 99.2, 99.2], [98.7, 104.0]);
        for (threads, best) in [(4, true), (3, false), (2, false), (1, false)] {
            let mut pace = Pace::new(threads, false);
            for _ in 0..2000 {
                assert_eq!(pace.next().threads, threads);
                run(&mut pace, 1, &time);
            }
            assert_eq!(pace.chosen(), way(threads, best));
        }
    }

    /// On two cores, one takes twice as long.
    #[test]
    fn what_is_far_slower_gets_one_step() {
        let mut pace = Pace::new(2, true);
        let time = board(40.0, 1.0, 2);
        let mut steps = [0; 3];
        for _ in 0..64 {
            let way = pace.next();
            steps[way.threads] += 1;
            pace.took(Duration::from_secs_f64(time(way)));
        }
        assert_eq!(steps, [0, 1, 63]);
    }

    /// Other work that comes and goes changes what is fastest.
    #[test]
    fn it_follows_what_changes() {
        let mut pace = Pace::new(8, true);
        let alone = board(80.0, 10.0, 8);
        // Four cores are taken, so threads wait for each other.
        let crowded = |way: Way| match way.threads {
            0..=4 => 0.08 / way.threads as f64,
            _ => 0.05 * way.threads as f64,
        };
        run(&mut pace, 200, &alone);
        assert_eq!(pace.chosen().threads, 8);
        run(&mut pace, 3000, &crowded);
        assert_eq!(pace.chosen().threads, 4);
        run(&mut pace, 9000, &alone);
        assert_eq!(pace.chosen().threads, 8);
    }

    #[test]
    fn numbers_get_smaller_by_a_fourth() {
        let counts = |most| Pace::new(most, true).counts;
        assert_eq!(counts(8), [8, 6, 5, 4, 3, 2, 1]);
        assert_eq!(counts(4), [4, 3, 2, 1]);
        assert_eq!(counts(0), [1]);
        assert_eq!(counts(64)[..5], [64, 48, 36, 27, 21]);
        assert_eq!(counts(64).last(), Some(&1));
        assert_eq!(Pace::new(4, false).counts, [4]);
    }
}
