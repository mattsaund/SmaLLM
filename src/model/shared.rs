//! Sessions that share what runs a model, and run together.
//!
//! Generating waits on memory: each token streams the weights past the
//! cores, whatever is computed with them. Tokens of several conversations
//! that run as one batch share that stream, so four of them take hardly
//! longer than one.
//!
//! Each session is used by a thread of its own, which knows nothing of the
//! others. What it evaluates comes here in one of two forms. A step is what
//! generating needs, one token or a few guesses. Steps that wait at the same
//! time run as one batch, led by one of the waiting threads. Everything else,
//! such as a part of a prompt, runs alone. The two take turns, so a long
//! prompt does not hold up the others for longer than one batch of it.
//!
//! Sessions that generate come back for their next step as soon as their
//! token is sampled, all at nearly the same time. So the first one waits a
//! little for those that were there the last time. One that stays away
//! longer, because its answer is over or its reader is slow, is not waited
//! for again until it comes back.
//!
//! A session with a draft model runs it before each step, on the same threads.
//! That takes longer than sampling, and the steps would never meet again. So
//! draft models take turns like everything else, and a step waits for those
//! that run or are about to.
//!
//! A batch of steps has at most as many rows as compute, to the last bit,
//! what single tokens do. So an answer does not depend on what else runs.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::context::Context;
use super::cost::Cost;
use super::device::{Devices, Ready};
use super::forward::{Part, Want, Worker};
use crate::pulse;

/// The shortest and the longest wait for sessions that are expected.
const SHORTEST_WAIT: Duration = Duration::from_micros(200);
const LONGEST_WAIT: Duration = Duration::from_millis(4);

/// The longest that a larger batch of a prompt may take. Another session may come while
/// it runs, and waits for its end.
const LONGEST_BATCH: Duration = Duration::from_millis(250);

/// Batches that a session may miss and still count as one that generates.
const LONGEST_ABSENCE: u64 = 3;

/// One session's next tokens, on their way through a batch.
pub(super) struct Step {
    pub context: Box<Context>,
    pub tokens: Vec<u32>,
    /// Rows that take the place of their embeddings. Empty for tokens that
    /// have some.
    pub embeddings: Vec<f32>,
    /// The logits after each of the tokens, row after row, once it is done.
    pub out: Vec<f32>,
    /// Whether only the most likely tokens need theirs, as
    /// [`Want::Top`] has it.
    pub top: bool,
    /// The batch that it ran in, once it is done.
    pub batch: Option<Batch>,
}

/// A batch of steps that ran.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Batch {
    /// Its rows, and the sessions that they are of.
    pub rows: usize,
    pub sessions: usize,
    /// What it took, without the wait for it.
    pub time: Duration,
    /// What is known since about the time of batches.
    pub cost: Cost,
}

impl Step {
    /// The scales of the model's adapters for its tokens.
    fn scales(&self) -> &[f32] {
        self.context.applied.at(self.context.tokens.len())
    }

    /// Its part of a batch.
    fn part(&mut self) -> Part<'_> {
        Part::new(&mut self.context, &self.tokens).with(&self.embeddings)
    }
}

/// What runs in a turn.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ran {
    Steps,
    Alone,
    /// The draft model of a session whose step comes next.
    Draft,
}

/// Who runs, who waits, and who is expected.
struct Queue {
    /// Someone runs a batch.
    busy: bool,
    /// Someone did and panicked, so steps may be lost.
    failed: bool,
    /// What ran last, steps or something alone.
    last: Ran,
    /// Evaluations that run alone and wait to.
    alone: usize,
    /// Steps that wait, with the sessions they are of, and those done.
    waiting: Vec<(u64, Step)>,
    done: Vec<(u64, Step)>,
    /// Sessions that took part in the last steps.
    expected: Vec<u64>,
    /// Batches of steps so far, and for each session that generates the last
    /// one that it was in.
    batches: u64,
    latest: Vec<(u64, u64)>,
    /// When waiting for them ends.
    until: Instant,
    /// Sessions whose draft model runs or waits to, and when waiting for the
    /// step after the last one ends.
    guessing: usize,
    guessed: Instant,
    /// Sessions there are, and the number of the next one.
    sessions: usize,
    next: u64,
}

impl Queue {
    /// A session generates nothing for now.
    fn forget(&mut self, session: u64) {
        self.expected.retain(|&other| other != session);
        self.latest.retain(|&(other, _)| other != session);
    }

    /// Whether no session but this one runs, waits or generates.
    fn is_free_for(&self, session: u64) -> bool {
        let mut others = (self.latest.iter().map(|(other, _)| other)).chain(&self.expected);
        let waits = self.alone > 0 || self.guessing > 0 || !self.waiting.is_empty();
        !self.busy && !waits && others.all(|&other| other == session)
    }

    /// Sessions that generate, at least one. Some of them may be late for a
    /// batch.
    fn generating(&self) -> usize {
        self.latest.len().max(self.expected.len()).max(1)
    }
}

/// A worker, and the sessions that take turns with it.
pub(super) struct Shared {
    worker: Mutex<Worker>,
    queue: Mutex<Queue>,
    changed: Condvar,
    /// What steps and draft models took so far, whichever session they were of.
    cost: Mutex<Cost>,
    /// Tokens of prompts a second in the last large batch. Zero before there was one.
    speed: AtomicU32,
    /// How many rows a batch may have before a GPU has to make shaders for it.
    ready: Option<Arc<Ready>>,
    /// Rows of a batch of steps at most.
    rows: usize,
    /// Whether it may have those of several conversations.
    together: bool,
    n_vocab: usize,
}

impl Shared {
    pub fn new(worker: Worker, n_vocab: usize) -> Shared {
        let (rows, together) = (worker.step_rows(), worker.batches_parts());
        let ready = worker.devices().map(Devices::ready);
        Shared {
            worker: Mutex::new(worker),
            queue: Mutex::new(Queue {
                busy: false,
                failed: false,
                last: Ran::Alone,
                alone: 0,
                waiting: Vec::new(),
                done: Vec::new(),
                expected: Vec::new(),
                batches: 0,
                latest: Vec::new(),
                until: Instant::now(),
                guessing: 0,
                guessed: Instant::now(),
                sessions: 0,
                next: 0,
            }),
            changed: Condvar::new(),
            cost: Mutex::new(Cost::new()),
            speed: AtomicU32::new(0),
            ready,
            rows,
            together,
            n_vocab,
        }
    }

    /// The worker, for what runs nothing. A thread that panicked with it
    /// does no harm: it keeps nothing from one batch to the next.
    pub fn worker(&self) -> MutexGuard<'_, Worker> {
        self.worker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn queue(&self) -> MutexGuard<'_, Queue> {
        self.queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Adds a session, and returns its number.
    pub fn enter(&self) -> u64 {
        let mut queue = self.queue();
        queue.sessions += 1;
        queue.next += 1;
        queue.next
    }

    /// Takes a session away.
    pub fn leave(&self, session: u64) {
        let mut queue = self.queue();
        queue.sessions -= 1;
        queue.forget(session);
        self.changed.notify_all();
    }

    /// Says that a session is not coming back for another step soon.
    pub fn rest(&self, session: u64) {
        self.queue().forget(session);
        self.changed.notify_all();
    }

    /// Rows of a batch of steps at most.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// How many of `rows` rows with guesses can run without a wait for shaders. At
    /// least one, and all on the CPU.
    pub fn ready_rows(&self, rows: usize) -> usize {
        self.ready.as_ref().map_or(rows, |ready| ready.most(rows))
    }

    /// The rows of a batch that each of the sessions that generate may use.
    /// All of them where they take turns.
    pub fn free_rows(&self) -> usize {
        match self.together {
            true => (self.rows / self.queue().generating()).max(1),
            false => self.rows,
        }
    }

    /// How many tokens of a prompt a session should read next. That is a `batch`, which
    /// the others wait for. While there are no others, it is as many of those as take no
    /// longer than [`LONGEST_BATCH`], up to `most` tokens.
    pub fn rows_to_read(&self, session: u64, batch: usize, most: usize) -> usize {
        if most <= batch || !self.queue().is_free_for(session) {
            return batch;
        }
        let speed = self.speed.load(Ordering::Relaxed) as f32;
        let in_time = (speed * LONGEST_BATCH.as_secs_f32()) as usize;
        (in_time / batch * batch).clamp(batch, most)
    }

    /// Takes note of how long `rows` tokens of a prompt took, which were a batch or more.
    pub fn has_read(&self, rows: usize, took: Duration) {
        let speed = rows as f32 / took.as_secs_f32().max(1e-6);
        self.speed.store(speed as u32, Ordering::Relaxed);
    }

    /// Runs `work` while nothing else runs.
    pub fn alone<R>(&self, session: u64, work: impl FnOnce(&mut Worker) -> R) -> R {
        let mut queue = self.queue();
        queue.forget(session);
        queue.alone += 1;
        loop {
            // After one such evaluation, steps that wait go first, and those
            // of draft models that run.
            let steps = !queue.waiting.is_empty() || queue.guessing > 0;
            let left = queue.guessed.saturating_duration_since(Instant::now());
            let after = queue.last == Ran::Alone;
            queue = match queue.busy || (after && steps) {
                true => self.wait(queue, None),
                false if after && !left.is_zero() => self.wait(queue, Some(left)),
                false => break,
            };
        }
        queue.alone -= 1;
        let turn = Turn::take(self, queue, Ran::Alone);
        let result = work(&mut self.worker());
        drop(turn.end(Vec::new()));
        result
    }

    /// What generating takes, as far as it is known.
    pub fn cost(&self) -> MutexGuard<'_, Cost> {
        self.cost
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Runs the draft model of a session, whose step comes next, while nothing
    /// else runs. `work` returns how often it ran and what that took.
    pub fn draft(&self, session: u64, work: impl FnOnce() -> (usize, Duration)) -> Duration {
        let mut queue = self.queue();
        if !queue.expected.contains(&session) {
            queue.expected.push(session);
        }
        queue.guessing += 1;
        while queue.busy {
            queue = self.wait(queue, None);
        }
        let turn = Turn::take(self, queue, Ran::Draft);
        let (runs, took) = work();
        drop(turn.end(Vec::new()));
        self.cost().drafted(runs, took);
        took
    }

    /// Waits for a change of the queue, no longer than `most`. Something else
    /// runs meanwhile.
    fn wait<'a>(
        &self,
        queue: MutexGuard<'a, Queue>,
        most: Option<Duration>,
    ) -> MutexGuard<'a, Queue> {
        let _waits = pulse::wait();
        match most {
            None => (self.changed.wait(queue)).unwrap_or_else(|poisoned| poisoned.into_inner()),
            Some(most) => {
                let waited = self.changed.wait_timeout(queue, most);
                waited.unwrap_or_else(|poisoned| poisoned.into_inner()).0
            }
        }
    }

    /// Runs a step, together with those of other sessions that wait.
    pub fn step(&self, session: u64, mut step: Step) -> Step {
        let len = step.tokens.len() * self.n_vocab;
        if step.out.len() < len {
            step.out.resize(len, 0.0);
        }
        let mut queue = self.queue();
        queue.waiting.push((session, step));
        if !queue.expected.contains(&session) {
            queue.expected.push(session);
        }
        self.changed.notify_all();
        loop {
            if let Some(at) = queue.done.iter().position(|(of, _)| *of == session) {
                return queue.done.swap_remove(at).1;
            }
            assert!(!queue.failed, "a batch of another session panicked");
            // After a batch of steps, an evaluation that runs alone goes
            // first.
            let turn = !queue.busy && !(queue.last == Ran::Steps && queue.alone > 0);
            let all_here = queue.waiting.len() >= queue.expected.len();
            // A draft model needs the threads as well, so it is no loss to
            // wait for it.
            let left = match queue.guessing {
                0 => Some(queue.until.saturating_duration_since(Instant::now())),
                _ => None,
            };
            if turn && (all_here || left.is_some_and(|left| left.is_zero())) {
                let batch = self.take_batch(&mut queue);
                let turn = Turn::take(self, queue, Ran::Steps);
                queue = turn.end(self.run(batch));
                continue;
            }
            queue = self.wait(queue, left.filter(|_| turn));
        }
    }

    /// Takes the steps that fit in one batch, those that wait longest first.
    /// Those whose adapters have other scales than the first one's wait on.
    /// Who was expected and is not there is not expected any more.
    fn take_batch(&self, queue: &mut Queue) -> Vec<(u64, Step)> {
        let here: Vec<u64> = queue.waiting.iter().map(|(session, _)| *session).collect();
        queue.expected.retain(|session| here.contains(session));
        queue.batches += 1;
        let (now, longest) = (queue.batches, LONGEST_ABSENCE);
        queue
            .latest
            .retain(|(session, last)| !here.contains(session) && last + longest >= now);
        queue
            .latest
            .extend(here.iter().map(|&session| (session, now)));
        let mut rows = 0;
        let mut full = false;
        let mut batch: Vec<(u64, Step)> = Vec::new();
        for (session, step) in std::mem::take(&mut queue.waiting) {
            let first = batch.first().map(|(_, first)| first);
            let alike = first.is_none_or(|first| first.scales() == step.scales());
            let fits = self.together && rows + step.tokens.len() <= self.rows;
            full |= alike && first.is_some() && !fits;
            if alike && !full {
                rows += step.tokens.len();
                batch.push((session, step));
            } else {
                queue.waiting.push((session, step));
            }
        }
        batch
    }

    /// Runs steps as one batch.
    fn run(&self, mut batch: Vec<(u64, Step)>) -> Vec<(u64, Step)> {
        let mut worker = self.worker();
        let top = batch.iter().all(|(_, step)| step.top);
        let sessions = batch.len();
        let rows = batch.iter().map(|(_, step)| step.tokens.len()).sum();
        let begun = Instant::now();
        let ran = || {
            let time = begun.elapsed();
            let mut cost = self.cost();
            cost.see(rows, time);
            Some(Batch {
                rows,
                sessions,
                time,
                cost: *cost,
            })
        };
        if let [(_, step)] = &mut batch[..] {
            let mut out = std::mem::take(&mut step.out);
            worker.forward(&mut [step.part()], logits(&mut out, top));
            step.out = out;
            step.batch = ran();
            return batch;
        }
        let mut scores = std::mem::take(worker.rows());
        if scores.len() < rows * self.n_vocab {
            scores.resize(rows * self.n_vocab, 0.0);
        }
        let mut parts: Vec<Part<'_>> = batch.iter_mut().map(|(_, step)| step.part()).collect();
        worker.forward(&mut parts, logits(&mut scores, top));
        drop(parts);
        let ran = ran();
        let mut from = 0;
        for (_, step) in &mut batch {
            step.batch = ran;
            let len = step.tokens.len() * self.n_vocab;
            step.out[..len].copy_from_slice(&scores[from..from + len]);
            from += len;
        }
        *worker.rows() = scores;
        batch
    }
}

/// The turn to run something.
struct Turn<'a> {
    shared: &'a Shared,
    ran: Ran,
    since: Instant,
}

impl<'a> Turn<'a> {
    fn take(shared: &'a Shared, mut queue: MutexGuard<'a, Queue>, ran: Ran) -> Turn<'a> {
        debug_assert!(!queue.busy, "two turns at once");
        queue.busy = true;
        Turn {
            shared,
            ran,
            since: Instant::now(),
        }
    }

    /// Ends the turn and hands out what was done in it.
    fn end(self, done: Vec<(u64, Step)>) -> MutexGuard<'a, Queue> {
        let mut queue = self.shared.queue();
        let now = Instant::now();
        queue.busy = false;
        queue.done.extend(done);
        if self.ran == Ran::Draft {
            // The step follows at once.
            queue.guessing -= 1;
            queue.guessed = now + SHORTEST_WAIT;
            queue.until = queue.until.max(queue.guessed);
        } else {
            queue.last = self.ran;
            // Sampling a token takes a small part of computing one.
            let wait = (now - self.since) / 8;
            queue.until = now + wait.clamp(SHORTEST_WAIT, LONGEST_WAIT);
        }
        self.shared.changed.notify_all();
        std::mem::forget(self);
        queue
    }
}

impl Drop for Turn<'_> {
    /// Only comes here when what ran panicked. The others must not wait for
    /// it.
    fn drop(&mut self) {
        let mut queue = self.shared.queue();
        queue.busy = false;
        queue.guessing -= usize::from(self.ran == Ran::Draft);
        queue.failed |= self.ran == Ran::Steps;
        self.shared.changed.notify_all();
    }
}

/// The logits of every row of a batch of steps, or only those of the most
/// likely tokens where every step needs no more.
fn logits(out: &mut [f32], top: bool) -> Want<'_> {
    match top {
        true => Want::Top(out),
        false => Want::Rows(out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Model, SessionConfig};
    use crate::tensor::TensorType;
    use crate::testing::TinyModel;

    #[test]
    fn a_prompt_reads_more_at_once_while_nobody_waits() {
        let bytes = TinyModel::new("llama", TensorType::F32).build();
        let model = Arc::new(Model::from_bytes(bytes).unwrap());
        let worker = Worker::new(model, &SessionConfig::default(), 64).unwrap();
        let shared = Shared::new(worker, 40);
        let (own, other) = (shared.enter(), shared.enter());
        let rows = || shared.rows_to_read(own, 512, 2048);
        assert_eq!(rows(), 512, "nothing is known of the speed");
        // As many as take a quarter of a second, in whole batches.
        for (millis, expected) in [(20, 2048), (70, 1536), (100, 1024), (200, 512), (900, 512)] {
            shared.has_read(512, Duration::from_millis(millis));
            assert_eq!(rows(), expected, "{millis} ms for a batch");
        }
        shared.has_read(2048, Duration::from_millis(80));
        assert_eq!(rows(), 2048);
        assert_eq!(shared.rows_to_read(own, 512, 512), 512, "no room for more");
        // Another one generates.
        shared.queue().latest.push((other, 1));
        assert_eq!(rows(), 512);
        shared.rest(other);
        assert_eq!(rows(), 2048);
        // One waits to read a prompt.
        shared.queue().alone = 1;
        assert_eq!(rows(), 512);
        shared.queue().alone = 0;
        // One reads.
        shared.alone(other, |_| assert_eq!(rows(), 512));
        assert_eq!(rows(), 2048);
    }
}
