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
//! A batch of steps has at most as many rows as compute, to the last bit,
//! what single tokens do. So an answer does not depend on what else runs.

use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::context::Context;
use super::forward::{Part, Want, Worker};

/// The shortest and the longest wait for sessions that are expected.
const SHORTEST_WAIT: Duration = Duration::from_micros(200);
const LONGEST_WAIT: Duration = Duration::from_millis(4);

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

/// What ran last.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ran {
    Steps,
    Alone,
}

/// Who runs, who waits, and who is expected.
struct Queue {
    /// Someone runs a batch.
    busy: bool,
    /// Someone did and panicked, so steps may be lost.
    failed: bool,
    last: Ran,
    /// Evaluations that run alone and wait to.
    alone: usize,
    /// Steps that wait, with the sessions they are of, and those done.
    waiting: Vec<(u64, Step)>,
    done: Vec<(u64, Step)>,
    /// Sessions that took part in the last steps.
    expected: Vec<u64>,
    /// When waiting for them ends.
    until: Instant,
    /// Sessions there are, and the number of the next one.
    sessions: usize,
    next: u64,
}

/// A worker, and the sessions that take turns with it.
pub(super) struct Shared {
    worker: Mutex<Worker>,
    queue: Mutex<Queue>,
    changed: Condvar,
    /// Rows of a batch of steps at most.
    rows: usize,
    /// Whether it may have those of several conversations.
    together: bool,
    n_vocab: usize,
}

impl Shared {
    pub fn new(worker: Worker, n_vocab: usize) -> Shared {
        let (rows, together) = (worker.step_rows(), worker.batches_parts());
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
                until: Instant::now(),
                sessions: 0,
                next: 0,
            }),
            changed: Condvar::new(),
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
        queue.expected.retain(|&other| other != session);
        self.changed.notify_all();
    }

    /// Says that a session is not coming back for another step soon.
    pub fn rest(&self, session: u64) {
        let mut queue = self.queue();
        queue.expected.retain(|&other| other != session);
        self.changed.notify_all();
    }

    /// Rows of a batch of steps at most.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The rows of a batch that each of the sessions that generate may use.
    /// All of them where they take turns.
    pub fn free_rows(&self) -> usize {
        match self.together {
            true => (self.rows / self.queue().expected.len().max(1)).max(1),
            false => self.rows,
        }
    }

    /// Runs `work` while nothing else runs.
    pub fn alone<R>(&self, session: u64, work: impl FnOnce(&mut Worker) -> R) -> R {
        let mut queue = self.queue();
        queue.expected.retain(|&other| other != session);
        queue.alone += 1;
        // After one such evaluation, steps that wait go first.
        while queue.busy || (queue.last == Ran::Alone && !queue.waiting.is_empty()) {
            queue = self
                .changed
                .wait(queue)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        queue.alone -= 1;
        let turn = Turn::take(self, queue, Ran::Alone);
        let result = work(&mut self.worker());
        drop(turn.end(Vec::new()));
        result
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
            let now = Instant::now();
            let all_here = queue.waiting.len() >= queue.expected.len();
            if turn && (all_here || now >= queue.until) {
                let batch = self.take_batch(&mut queue);
                let turn = Turn::take(self, queue, Ran::Steps);
                queue = turn.end(self.run(batch));
                continue;
            }
            queue = match turn {
                // Only the wait for the others is in the way.
                true => {
                    let wait = queue.until - now;
                    let waited = self.changed.wait_timeout(queue, wait);
                    waited.unwrap_or_else(|poisoned| poisoned.into_inner()).0
                }
                false => self
                    .changed
                    .wait(queue)
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            };
        }
    }

    /// Takes the steps that fit in one batch, those that wait longest first.
    /// Those whose adapters have other scales than the first one's wait on.
    /// Who was expected and is not there is not expected any more.
    fn take_batch(&self, queue: &mut Queue) -> Vec<(u64, Step)> {
        let here: Vec<u64> = queue.waiting.iter().map(|(session, _)| *session).collect();
        queue.expected.retain(|session| here.contains(session));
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
        if let [(_, step)] = &mut batch[..] {
            let mut out = std::mem::take(&mut step.out);
            worker.forward(&mut [step.part()], logits(&mut out, top));
            step.out = out;
            return batch;
        }
        let rows = batch
            .iter()
            .map(|(_, step)| step.tokens.len())
            .sum::<usize>();
        let mut scores = std::mem::take(worker.rows());
        if scores.len() < rows * self.n_vocab {
            scores.resize(rows * self.n_vocab, 0.0);
        }
        let mut parts: Vec<Part<'_>> = batch.iter_mut().map(|(_, step)| step.part()).collect();
        worker.forward(&mut parts, logits(&mut scores, top));
        drop(parts);
        let mut from = 0;
        for (_, step) in &mut batch {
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
        queue.busy = false;
        queue.last = self.ran;
        queue.done.extend(done);
        // Sampling a token takes a small part of computing one.
        let wait = (self.since.elapsed() / 8).clamp(SHORTEST_WAIT, LONGEST_WAIT);
        queue.until = Instant::now() + wait;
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
