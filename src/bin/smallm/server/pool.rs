//! The contexts a server keeps, called slots, and who uses them.
//!
//! Requests that run at the same time need a context each. One that comes
//! back, such as a chat that grows by a message, should get the context that
//! has read most of it already. And contexts cost memory, so an empty one is
//! only filled when it has to be.

use std::ops::{Deref, DerefMut};
use std::sync::{Condvar, Mutex, MutexGuard};

use smallm::Session;

/// One context.
struct Slot {
    /// Away while a request uses it.
    session: Option<Session>,
    /// When it was used last, counted in requests.
    used: u64,
}

/// The contexts of a server.
pub struct Pool {
    slots: Mutex<Vec<Slot>>,
    freed: Condvar,
    n_ctx: usize,
    /// Conversations each keep a context of their own as long as there are
    /// empty ones. Otherwise a new one takes the context of the one that
    /// rested longest, so that memory grows only with requests at once.
    spread: bool,
}

impl Pool {
    /// Keeps `count` contexts like `session`, which is the first.
    pub fn new(session: Session, count: usize, spread: bool) -> Pool {
        let n_ctx = session.n_ctx();
        let mut sessions: Vec<Session> = (1..count).map(|_| session.sibling()).collect();
        sessions.insert(0, session);
        let slots = sessions.into_iter().map(|session| Slot {
            session: Some(session),
            used: 0,
        });
        Pool {
            slots: Mutex::new(slots.collect()),
            freed: Condvar::new(),
            n_ctx,
            spread,
        }
    }

    /// The size of every context in tokens.
    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    /// How many contexts there are.
    pub fn len(&self) -> usize {
        self.slots().len()
    }

    fn slots(&self) -> MutexGuard<'_, Vec<Slot>> {
        self.slots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Waits for a context to read `prompt` with, and takes it.
    pub fn take(&self, prompt: &[u32]) -> Taken<'_> {
        let mut slots = self.slots();
        loop {
            let free: Vec<(usize, &Session, u64)> = slots
                .iter()
                .enumerate()
                .filter_map(|(index, slot)| Some((index, slot.session.as_ref()?, slot.used)))
                .collect();
            let contexts = free
                .iter()
                .map(|&(index, session, used)| (index, session.tokens(), used));
            if let Some(index) = choose(contexts, prompt, self.spread) {
                return self.give(&mut slots, index);
            }
            slots = self.wait(slots);
        }
    }

    /// Waits for context `index`, and takes it. `None` when there is no such
    /// context.
    pub fn take_slot(&self, index: usize) -> Option<Taken<'_>> {
        let mut slots = self.slots();
        loop {
            if slots.get(index)?.session.is_some() {
                return Some(self.give(&mut slots, index));
            }
            slots = self.wait(slots);
        }
    }

    /// What `look` sees in each context, `None` for one that is in use.
    pub fn each<T>(&self, look: impl Fn(Option<&Session>) -> T) -> Vec<T> {
        self.slots()
            .iter()
            .map(|slot| look(slot.session.as_ref()))
            .collect()
    }

    fn wait<'a>(&self, slots: MutexGuard<'a, Vec<Slot>>) -> MutexGuard<'a, Vec<Slot>> {
        self.freed
            .wait(slots)
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn give(&self, slots: &mut [Slot], index: usize) -> Taken<'_> {
        let newest = slots.iter().map(|slot| slot.used).max().unwrap_or(0);
        slots[index].used = newest + 1;
        Taken {
            pool: self,
            index,
            session: slots[index].session.take(),
        }
    }
}

/// Chooses a context for `prompt` among those that are free: the index, the
/// tokens it holds and when it was used last.
fn choose<'a>(
    free: impl Iterator<Item = (usize, &'a [u32], u64)> + Clone,
    prompt: &[u32],
    spread: bool,
) -> Option<usize> {
    let shared = |held: &[u32]| {
        let same = held.iter().zip(prompt).take_while(|(a, b)| a == b);
        same.count()
    };
    // One whose conversation the prompt goes on with. That two begin with
    // the same instructions does not make them one.
    let goes_on = free
        .clone()
        .filter(|(_, held, _)| shared(held) * 2 > held.len().min(prompt.len()) && !held.is_empty())
        .max_by_key(|(_, held, used)| (shared(held), *used));
    if let Some((index, held, _)) = goes_on {
        if shared(held) * 2 > held.len() || !spread {
            return Some(index);
        }
    }
    // Otherwise the one that rested longest, of the empty ones first or of
    // those that hold something first.
    free.min_by_key(|(_, held, used)| (held.is_empty() != spread, *used))
        .map(|(index, ..)| index)
}

/// A context in use. It goes back when this is dropped.
pub struct Taken<'a> {
    pool: &'a Pool,
    pub index: usize,
    session: Option<Session>,
}

impl Deref for Taken<'_> {
    type Target = Session;

    fn deref(&self) -> &Session {
        self.session.as_ref().expect("only away once dropped")
    }
}

impl DerefMut for Taken<'_> {
    fn deref_mut(&mut self) -> &mut Session {
        self.session.as_mut().expect("only away once dropped")
    }
}

impl Drop for Taken<'_> {
    fn drop(&mut self) {
        self.pool.slots()[self.index].session = self.session.take();
        self.pool.freed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chooses among contexts given as their tokens and their last use.
    fn chosen(contexts: &[(&[u32], u64)], prompt: &[u32], spread: bool) -> usize {
        let free = contexts
            .iter()
            .enumerate()
            .map(|(index, (held, used))| (index, *held, *used));
        choose(free, prompt, spread).unwrap()
    }

    #[test]
    fn a_conversation_gets_its_own_context_back() {
        let contexts: [(&[u32], u64); 3] = [(&[1, 2, 3, 4], 5), (&[1, 2, 9, 9, 9], 6), (&[], 0)];
        for spread in [false, true] {
            assert_eq!(chosen(&contexts, &[1, 2, 3, 4, 5, 6], spread), 0);
            assert_eq!(chosen(&contexts, &[1, 2, 9, 9, 9, 7], spread), 1);
            // Asked again from an earlier point.
            assert_eq!(chosen(&contexts, &[1, 2, 9, 9], spread), 1);
        }
    }

    #[test]
    fn a_new_conversation_fills_an_empty_context_only_when_they_are_spread() {
        let contexts: [(&[u32], u64); 3] = [(&[1, 2, 3, 4], 5), (&[6, 7], 3), (&[], 0)];
        assert_eq!(chosen(&contexts, &[20, 21, 22], true), 2);
        assert_eq!(chosen(&contexts, &[20, 21, 22], false), 1);
        // Without any other, the empty one it is.
        assert_eq!(chosen(&[(&[], 0), (&[], 0)], &[20], false), 0);
        assert_eq!(chosen(&[(&[1], 4), (&[2], 3)], &[20], true), 1);
    }

    #[test]
    fn the_same_instructions_do_not_make_one_conversation() {
        // Half of the context would be lost, and an empty one is free.
        let held: Vec<u32> = (0..10).collect();
        let contexts: [(&[u32], u64); 2] = [(&held, 1), (&[], 0)];
        let prompt = [0, 1, 2, 3, 50, 51];
        assert_eq!(chosen(&contexts, &prompt, true), 1);
        assert_eq!(chosen(&contexts, &prompt, false), 0);
    }
}
