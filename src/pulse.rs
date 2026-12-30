//! A sign of progress, for whoever watches from outside.
//!
//! A long computation and one that hangs look the same from outside: the
//! program is there, and no answer comes. So every parallel loop counts, and
//! so does everything that waits for a GPU. A token takes a few hundred such
//! loops, on the CPU. A loop over the rows of a long prompt can take a second on
//! a slow board, so the thread that began it also counts each share of it that
//! it takes. A count that stands still while there is work to do is a sign that
//! something is stuck.
//!
//! There is one count for the process ([`beats`]) and one for each piece of
//! work that was given a [`Pulse`], such as a request to the server. The
//! thread that does the work carries it, and other threads look at it.
//!
//! Work that waits for its turn makes no progress of its own, and is not stuck
//! as long as something else goes on. A pulse says so while that is the case
//! ([`Pulse::is_waiting`]). Nor is work that waits for someone outside of the
//! program, such as a client that reads slowly ([`Pulse::is_outside`]).
//!
//! Some faults are for good: a thread of a pool that panicked, or a GPU that
//! was lost. Everything fails after that, and quickly, so the counts look fine.
//! [`is_broken`] tells.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};

/// Loops of the whole process.
static BEATS: AtomicU64 = AtomicU64::new(0);

/// Whether something is lost that the work needs.
static BROKEN: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The pulse of the work that this thread does.
    static CURRENT: RefCell<Option<Arc<Pulse>>> = const { RefCell::new(None) };
}

/// How far a piece of work is.
#[derive(Debug, Default)]
pub struct Pulse {
    beats: AtomicU64,
    /// Threads of this work that wait for others, and for someone outside.
    waiting: AtomicUsize,
    outside: AtomicUsize,
    /// See [`Tokens`].
    prompt: AtomicUsize,
    held: AtomicUsize,
    read: AtomicUsize,
    written: AtomicUsize,
}

/// The tokens that a piece of work has dealt with. They only ever grow, so work
/// that has several parts is seen by what was added since one began
/// ([`since`](Self::since)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tokens {
    /// Tokens of the prompts.
    pub prompt: usize,
    /// How many of them the contexts had from before.
    pub held: usize,
    /// How many of them were read for it.
    pub read: usize,
    /// Tokens of the answers.
    pub written: usize,
}

impl Tokens {
    /// What was added after `before`.
    pub fn since(self, before: Tokens) -> Tokens {
        Tokens {
            prompt: self.prompt - before.prompt,
            held: self.held - before.held,
            read: self.read - before.read,
            written: self.written - before.written,
        }
    }

    /// Whether a prompt is there of which some is left to read.
    pub fn is_reading(&self) -> bool {
        self.held + self.read < self.prompt
    }
}

impl Pulse {
    /// The pulse of new work, which has done nothing yet.
    pub fn new() -> Arc<Pulse> {
        Arc::new(Pulse::default())
    }

    /// Loops that ran for this work. It only ever grows.
    pub fn beats(&self) -> u64 {
        self.beats.load(Ordering::Relaxed)
    }

    /// Whether it waits for its turn, or for a context, at the moment. Whoever
    /// looks at its count after this sees the sign that the end of a wait gives.
    pub fn is_waiting(&self) -> bool {
        self.waiting.load(Ordering::Acquire) > 0
    }

    /// Whether it waits for someone outside of the program at the moment.
    pub fn is_outside(&self) -> bool {
        self.outside.load(Ordering::Acquire) > 0
    }

    /// The tokens it has dealt with so far.
    pub fn tokens(&self) -> Tokens {
        // What was read is looked at first, so that it is never more than the
        // prompt, which was there before.
        let load = |count: &AtomicUsize| count.load(Ordering::Acquire);
        let (written, read) = (load(&self.written), load(&self.read));
        let held = load(&self.held);
        Tokens {
            prompt: load(&self.prompt),
            held,
            read,
            written,
        }
    }

    /// Makes this the pulse of what the thread does, until the guard is
    /// dropped. `None` for work that nobody watches.
    pub fn carry(pulse: Option<Arc<Pulse>>) -> Carried {
        Carried {
            before: CURRENT.with_borrow_mut(|current| std::mem::replace(current, pulse)),
            thread: PhantomData,
        }
    }

    /// The pulse that this thread carries, for threads it starts to help with
    /// the same work.
    pub fn current() -> Option<Arc<Pulse>> {
        CURRENT.with_borrow(Option::clone)
    }
}

/// A thread carries a pulse for as long as this lives. Then it carries the one
/// from before.
pub struct Carried {
    before: Option<Arc<Pulse>>,
    /// It belongs to its thread.
    thread: PhantomData<*const ()>,
}

impl Drop for Carried {
    fn drop(&mut self) {
        let before = self.before.take();
        CURRENT.with_borrow_mut(|current| *current = before);
    }
}

/// Loops that ran in this process, whatever for. It only ever grows, until it
/// starts again from zero after 2^64.
pub fn beats() -> u64 {
    BEATS.load(Ordering::Relaxed)
}

/// Counts a loop. Everything that computes for long comes by here. A program
/// calls it for what it does for long by itself.
pub fn beat() {
    BEATS.fetch_add(1, Ordering::Relaxed);
    beat_within();
}

/// Counts a share of a loop, for the pulse alone. Nothing happens where nobody
/// watches.
pub(crate) fn beat_within() {
    note(|pulse| {
        pulse.beats.fetch_add(1, Ordering::Relaxed);
    });
}

/// The same for a loop of many small steps, of which this is number `index`. It
/// counts one of `every`.
pub(crate) fn beat_at(index: usize, every: usize) {
    if index % every == 0 {
        beat_within();
    }
}

/// Whether something was lost that the work needs, which stays so until the
/// program ends.
pub fn is_broken() -> bool {
    BROKEN.load(Ordering::Relaxed)
}

/// Says that this is so.
pub(crate) fn breaks() {
    BROKEN.store(true, Ordering::Relaxed);
}

/// Has `look` see the pulse that the thread carries, if it does.
fn note(look: impl FnOnce(&Pulse)) {
    CURRENT.with_borrow(|current| {
        if let Some(pulse) = current {
            look(pulse);
        }
    });
}

/// Says that a prompt of `len` tokens is read, of which `held` were read
/// before.
pub(crate) fn reads(len: usize, held: usize) {
    note(|pulse| {
        pulse.prompt.fetch_add(len, Ordering::Release);
        pulse.held.fetch_add(held, Ordering::Release);
    });
}

/// Says that `count` more tokens of a prompt were read. More than the prompt
/// has are tokens of the answer, which go the same way.
pub(crate) fn has_read(count: usize) {
    note(|pulse| {
        let tokens = pulse.tokens();
        let left = tokens.prompt.saturating_sub(tokens.held + tokens.read);
        pulse.read.fetch_add(count.min(left), Ordering::Release);
    });
}

/// Says that `count` more tokens were written, or that much more of whatever
/// the answer is made of.
pub fn has_written(count: usize) {
    note(|pulse| {
        pulse.written.fetch_add(count, Ordering::Release);
    });
}

/// Says that this thread waits for others until the guard is dropped.
pub fn wait() -> Waiting {
    Waiting::begin(|pulse| &pulse.waiting)
}

/// Says that this thread waits for someone outside of the program, such as a
/// client, until the guard is dropped.
pub fn outside() -> Waiting {
    Waiting::begin(|pulse| &pulse.outside)
}

/// Locks `mutex`, and says that this thread waits for others if it has to.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(TryLockError::WouldBlock) => {
            let _waits = wait();
            mutex
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        }
    }
}

/// A thread that waits, for as long as this lives.
pub struct Waiting {
    pulse: Option<Arc<Pulse>>,
    /// Where the pulse counts those that wait for the same.
    count: fn(&Pulse) -> &AtomicUsize,
}

impl Waiting {
    fn begin(count: fn(&Pulse) -> &AtomicUsize) -> Waiting {
        let pulse = Pulse::current();
        if let Some(pulse) = &pulse {
            count(pulse).fetch_add(1, Ordering::Relaxed);
        }
        Waiting { pulse, count }
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        if let Some(pulse) = &self.pulse {
            // Its turn has come, which is progress. This goes first, so that
            // nobody sees work that neither waits nor went on.
            pulse.beats.fetch_add(1, Ordering::Relaxed);
            (self.count)(pulse).fetch_sub(1, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::threads::ThreadPool;

    #[test]
    fn a_pulse_counts_what_its_thread_does() {
        let (first, second) = (Pulse::new(), Pulse::new());
        let pool = ThreadPool::new(2);
        let before = beats();
        // Nobody watches this one.
        pool.run(8, &|_| {});
        {
            let _first = Pulse::carry(Some(Arc::clone(&first)));
            pool.run(8, &|_| {});
            {
                let _second = Pulse::carry(Some(Arc::clone(&second)));
                pool.run(8, &|_| {});
                pool.run(1, &|_| {});
            }
            pool.run(0, &|_| {});
            // Threads that help carry it as well.
            let helps = Pulse::current();
            std::thread::spawn(move || {
                let _carried = Pulse::carry(helps);
                beat();
            })
            .join()
            .unwrap();
        }
        pool.run(8, &|_| {});
        // Each loop counts, and so does each share of it that this thread took.
        // The other one of the pool may have taken all of them.
        assert!((3..=11).contains(&first.beats()), "{}", first.beats());
        assert!((3..=11).contains(&second.beats()), "{}", second.beats());
        // Other tests count in the same process.
        assert!(beats() >= before + 7);
        assert!(Pulse::current().is_none());
    }

    #[test]
    fn waiting_is_told_from_standing_still() {
        let pulse = Pulse::new();
        let _carried = Pulse::carry(Some(Arc::clone(&pulse)));
        assert!(!pulse.is_waiting());
        let waits = wait();
        assert!(pulse.is_waiting());
        assert_eq!(pulse.beats(), 0);
        drop(waits);
        assert!(!pulse.is_waiting());
        assert_eq!(pulse.beats(), 1);
        // For someone outside is another matter.
        let waits = outside();
        assert!(pulse.is_outside() && !pulse.is_waiting());
        drop(waits);
        assert!(!pulse.is_outside());
        assert_eq!(pulse.beats(), 2);
    }

    #[test]
    fn a_lock_that_others_hold_is_waited_for() {
        let pulse = Pulse::new();
        let mutex = Mutex::new(1);
        let _carried = Pulse::carry(Some(Arc::clone(&pulse)));
        // One that is free is no reason to wait.
        *lock(&mutex) += 1;
        assert_eq!(pulse.beats(), 0);
        let held = lock(&mutex);
        std::thread::scope(|scope| {
            let same = Some(Arc::clone(&pulse));
            let waits = scope.spawn(|| {
                let _carried = Pulse::carry(same);
                *lock(&mutex)
            });
            while !pulse.is_waiting() {
                std::thread::yield_now();
            }
            drop(held);
            assert_eq!(waits.join().unwrap(), 2);
        });
        assert!(!pulse.is_waiting());
        assert_eq!(pulse.beats(), 1);
    }

    #[test]
    fn tokens_are_counted_apart() {
        let pulse = Pulse::new();
        let _carried = Pulse::carry(Some(Arc::clone(&pulse)));
        assert!(!pulse.tokens().is_reading());
        reads(100, 30);
        has_read(64);
        let tokens = |prompt, held, read, written| Tokens {
            prompt,
            held,
            read,
            written,
        };
        assert_eq!(pulse.tokens(), tokens(100, 30, 64, 0));
        assert!(pulse.tokens().is_reading());
        has_read(6);
        // The answer's own tokens are read as well, and are no prompt.
        has_read(1);
        has_written(1);
        let first = pulse.tokens();
        assert_eq!(first, tokens(100, 30, 70, 1));
        assert!(!first.is_reading());
        // The next prompt of the same work.
        reads(10, 0);
        has_read(4);
        assert_eq!(pulse.tokens().since(first), tokens(10, 0, 4, 0));
    }
}
