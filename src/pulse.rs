//! A sign of progress, for whoever watches from outside.
//!
//! A long computation and one that hangs look the same from outside: the
//! program is there, and no answer comes. So every parallel loop counts, and
//! so does everything that waits for a GPU. A token takes a few hundred such
//! loops, on the CPU, which makes the count move many times a second even on a
//! slow board. One that stands still while there is work to do is a sign that
//! something is stuck.
//!
//! There is one count for the process ([`beats`]) and one for each piece of
//! work that was given a [`Pulse`], such as a request to the server. The
//! thread that does the work carries it, and other threads look at it.
//!
//! Work that waits for its turn makes no progress of its own, and is not stuck
//! as long as something else goes on. A pulse says so while that is the case
//! ([`Pulse::is_waiting`]).

use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Loops of the whole process.
static BEATS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The pulse of the work that this thread does.
    static CURRENT: RefCell<Option<Arc<Pulse>>> = const { RefCell::new(None) };
}

/// How far a piece of work is.
#[derive(Debug, Default)]
pub struct Pulse {
    beats: AtomicU64,
    /// Threads of this work that wait for others.
    waiting: AtomicUsize,
    /// Tokens of the prompt, and how many of them the context has.
    prompt: AtomicUsize,
    read: AtomicUsize,
    /// Tokens written.
    wrote: AtomicUsize,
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

    /// Whether it waits for its turn, or for a context, at the moment.
    pub fn is_waiting(&self) -> bool {
        self.waiting.load(Ordering::Relaxed) > 0
    }

    /// Tokens of the prompts that are read, and how many of them are there
    /// already.
    pub fn prompt(&self) -> (usize, usize) {
        let load = |count: &AtomicUsize| count.load(Ordering::Relaxed);
        (load(&self.prompt), load(&self.read))
    }

    /// Tokens written so far.
    pub fn wrote(&self) -> usize {
        self.wrote.load(Ordering::Relaxed)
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

/// Counts a loop. Everything that computes for long comes by here.
pub(crate) fn beat() {
    BEATS.fetch_add(1, Ordering::Relaxed);
    note(|pulse| {
        pulse.beats.fetch_add(1, Ordering::Relaxed);
    });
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
        pulse.prompt.fetch_add(len, Ordering::Relaxed);
        pulse.read.fetch_add(held, Ordering::Relaxed);
    });
}

/// Says that `count` more tokens of a prompt were read. More than the prompt
/// has are tokens of the answer, which go the same way.
pub(crate) fn has_read(count: usize) {
    note(|pulse| {
        let left = pulse.prompt().0.saturating_sub(pulse.prompt().1);
        pulse.read.fetch_add(count.min(left), Ordering::Relaxed);
    });
}

/// Says that `count` more tokens were written.
pub(crate) fn has_written(count: usize) {
    note(|pulse| {
        pulse.wrote.fetch_add(count, Ordering::Relaxed);
    });
}

/// Says that this thread waits for others until the guard is dropped.
pub fn wait() -> Waiting {
    let pulse = Pulse::current();
    if let Some(pulse) = &pulse {
        pulse.waiting.fetch_add(1, Ordering::Relaxed);
    }
    Waiting(pulse)
}

/// A thread that waits for others, for as long as this lives.
pub struct Waiting(Option<Arc<Pulse>>);

impl Drop for Waiting {
    fn drop(&mut self) {
        if let Some(pulse) = &self.0 {
            // Its turn has come, which is progress. This goes first, so that
            // nobody sees work that neither waits nor went on.
            pulse.beats.fetch_add(1, Ordering::Relaxed);
            pulse.waiting.fetch_sub(1, Ordering::Release);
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
        assert_eq!((first.beats(), second.beats()), (3, 2));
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
    }

    #[test]
    fn tokens_are_counted_apart() {
        let pulse = Pulse::new();
        let _carried = Pulse::carry(Some(Arc::clone(&pulse)));
        reads(100, 30);
        has_read(64);
        assert_eq!(pulse.prompt(), (100, 94));
        has_read(6);
        // The answer's own tokens are read as well, and are no prompt.
        has_read(1);
        has_written(1);
        assert_eq!((pulse.prompt(), pulse.wrote()), ((100, 100), 1));
    }
}
