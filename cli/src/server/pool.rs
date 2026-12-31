//! The contexts a server keeps, called slots, and who uses them.
//!
//! Requests that run at the same time need a context each. One that comes
//! back, such as a chat that grows by a message, should get the context that
//! has read most of it already. And contexts cost memory, so an empty one is
//! only filled when it has to be.
//!
//! Conversations that begin with the same tokens, such as the instructions of
//! an app, share them: a new one goes on from the start of another, even of
//! one that is in use, and the two share its memory.
//!
//! What was read with LoRA adapters of other scales is as good as other
//! tokens.

use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use smallm::model::{Applied, Scales, Start};
use smallm::pulse::{self, Pulse, Tokens};
use smallm::{Model, Session};

/// A new conversation goes on from the start of another for at least this
/// many tokens. Fewer are read as fast as they are found.
const SHARED: usize = 64;

/// The longest answer to a request that sets no limit, in contexts.
const LONGEST: usize = 10;

/// One context.
struct Slot {
    /// Away while a request uses it.
    session: Option<Session>,
    /// The start of what it holds, for the others.
    start: Option<Start>,
    /// When it was used last, counted in requests.
    used: u64,
    /// The work that uses it, and the tokens that work had dealt with before.
    work: Option<(Arc<Pulse>, Tokens)>,
}

/// The contexts of a server.
pub struct Pool {
    slots: Mutex<Vec<Slot>>,
    freed: Condvar,
    n_ctx: usize,
    model: Arc<Model>,
    /// The share of the model's layers that run on GPUs.
    on_gpus: f64,
    /// How much of each of the model's LoRA adapters is added for requests
    /// that do not say.
    scales: Mutex<Scales>,
    /// Conversations each keep a context of their own as long as there are
    /// empty ones. Otherwise a new one takes the context of the one that
    /// rested longest, so that memory grows only with requests at once.
    spread: bool,
}

impl Pool {
    /// Keeps `count` contexts like `session`, which is the first.
    pub fn new(session: Session, count: usize, spread: bool) -> Pool {
        let n_ctx = session.n_ctx();
        let model = Arc::clone(session.model());
        let placed: usize = session
            .places()
            .iter()
            .map(|(_, layers)| layers.len())
            .sum();
        let layers = model.config().n_layer.max(1);
        let mut sessions: Vec<Session> = (1..count).map(|_| session.sibling()).collect();
        sessions.insert(0, session);
        let slots = sessions.into_iter().map(|session| Slot {
            session: Some(session),
            start: None,
            used: 0,
            work: None,
        });
        Pool {
            slots: Mutex::new(slots.collect()),
            freed: Condvar::new(),
            n_ctx,
            on_gpus: placed as f64 / layers as f64,
            scales: Mutex::new(Arc::clone(model.adapters().scales())),
            model,
            spread,
        }
    }

    /// The size of every context in tokens.
    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    /// The share of the model's layers that run on GPUs.
    pub fn on_gpus(&self) -> f64 {
        self.on_gpus
    }

    /// The tokens of the longest answer to a request that sets no limit.
    pub fn longest(&self) -> usize {
        LONGEST * self.n_ctx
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

    /// The model the contexts are for.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// How much of each of the model's LoRA adapters is added for requests
    /// that do not say.
    pub fn scales(&self) -> Scales {
        let scales = self.scales.lock();
        Arc::clone(&scales.unwrap_or_else(|poisoned| poisoned.into_inner()))
    }

    /// Sets that. There is a scale for every adapter.
    pub fn set_scales(&self, scales: Scales) {
        let held = self.scales.lock();
        *held.unwrap_or_else(|poisoned| poisoned.into_inner()) = scales;
    }

    /// Waits for a context to read `prompt` with, and takes it. The model's
    /// adapters have `scales` in it, one for each, or those of the pool.
    pub fn take(&self, prompt: &[u32], scales: Option<&Scales>) -> Taken<'_> {
        let scales = scales.cloned().unwrap_or_else(|| self.scales());
        let applied = self.model.adapters().over(prompt, &scales);
        let mut slots = self.slots();
        loop {
            let free: Vec<Held> = slots
                .iter()
                .enumerate()
                .filter_map(|(index, slot)| {
                    let session = slot.session.as_ref()?;
                    Some(Held {
                        index,
                        len: read(session).len(),
                        shared: session.held(prompt, &applied),
                        used: slot.used,
                    })
                })
                .collect();
            if let Some(index) = choose(&free, prompt.len(), self.spread) {
                let mut taken = self.give(&mut slots, index, &scales);
                go_on(&mut slots, index, &mut taken, prompt, &applied);
                return taken;
            }
            slots = self.wait(slots);
        }
    }

    /// Takes a context that is free now, an empty one rather than another.
    pub fn take_free(&self, scales: &Scales) -> Option<Taken<'_>> {
        let mut slots = self.slots();
        let free: Vec<Held> = slots
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| {
                Some(Held {
                    index,
                    len: slot.session.as_ref()?.tokens().len(),
                    shared: 0,
                    used: slot.used,
                })
            })
            .collect();
        let index = choose(&free, 0, true)?;
        slots[index].start = None;
        Some(self.give(&mut slots, index, scales))
    }

    /// Waits for context `index`, and takes it, with `scales` as
    /// [`take`](Self::take) has them. `None` when there is no such context.
    pub fn take_slot(&self, index: usize, scales: Option<&Scales>) -> Option<Taken<'_>> {
        let scales = scales.cloned().unwrap_or_else(|| self.scales());
        let mut slots = self.slots();
        loop {
            if slots.get(index)?.session.is_some() {
                return Some(self.give(&mut slots, index, &scales));
            }
            slots = self.wait(slots);
        }
    }

    /// What `look` sees in each context. One that is in use shows the tokens
    /// that its request has dealt with instead.
    pub fn each<T>(&self, look: impl Fn(Result<&Session, Tokens>) -> T) -> Vec<T> {
        let slots = self.slots();
        let each = slots.iter().map(|slot| {
            look(slot.session.as_ref().ok_or_else(|| {
                let work = slot.work.as_ref();
                work.map_or(Tokens::default(), |(pulse, before)| {
                    pulse.tokens().since(*before)
                })
            }))
        });
        each.collect()
    }

    fn wait<'a>(&self, slots: MutexGuard<'a, Vec<Slot>>) -> MutexGuard<'a, Vec<Slot>> {
        let _waits = pulse::wait();
        self.freed
            .wait(slots)
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Keeps the start of a context for the others, once a request is done
    /// with it.
    fn put_back(&self, index: usize, session: Option<Session>) {
        let start = session.as_ref().and_then(Session::start);
        let mut slots = self.slots();
        slots[index].session = session;
        slots[index].start = start;
        slots[index].work = None;
        drop(slots);
        self.freed.notify_all();
    }

    fn give(&self, slots: &mut [Slot], index: usize, scales: &Scales) -> Taken<'_> {
        let newest = slots.iter().map(|slot| slot.used).max().unwrap_or(0);
        slots[index].used = newest + 1;
        slots[index].work = work();
        let mut session = slots[index].session.take();
        if let Some(session) = &mut session {
            let set = session.set_adapters(scales);
            debug_assert!(set.is_ok(), "there is a scale for every adapter");
        }
        Taken {
            pool: self,
            index,
            session,
        }
    }
}

/// The work of this thread, and how far it is.
fn work() -> Option<(Arc<Pulse>, Tokens)> {
    let pulse = Pulse::current()?;
    let tokens = pulse.tokens();
    Some((pulse, tokens))
}

/// Lets the context at `index`, which was taken, go on from the start of
/// another when that has more of `prompt` than it has itself.
fn go_on(
    slots: &mut [Slot],
    index: usize,
    taken: &mut Taken<'_>,
    prompt: &[u32],
    applied: &Applied,
) {
    let starts = slots.iter().filter_map(|slot| slot.start.as_ref());
    let best = starts
        .map(|start| (start.held(prompt, applied), start))
        .max_by_key(|(shared, _)| *shared);
    if let Some((shared, start)) = best {
        if shared >= taken.held(prompt, applied) + SHARED {
            taken.go_on_from(start, shared);
        }
    }
    // What it will hold instead is not in its own start any more, which
    // would keep the memory.
    let own = &mut slots[index].start;
    let kept = own.as_ref().map(|start| start.held(prompt, applied));
    match kept {
        Some(kept) if kept >= SHARED => own.iter_mut().for_each(|start| start.truncate(kept)),
        _ => *own = None,
    }
}

/// What a context has read of prompts: what it holds, or what an encoder
/// read for it.
fn read(session: &Session) -> &[u32] {
    match session.encoded() {
        [] => session.tokens(),
        encoded => encoded,
    }
}

/// A context that is free, for a prompt.
struct Held {
    index: usize,
    /// The tokens it holds, and how many of them the prompt begins with too.
    len: usize,
    shared: usize,
    /// When it was used last.
    used: u64,
}

/// Chooses a context for a prompt of `len` tokens among those that are free.
fn choose(free: &[Held], len: usize, spread: bool) -> Option<usize> {
    // One whose conversation the prompt goes on with. That two begin with
    // the same instructions does not make them one.
    let goes_on = free
        .iter()
        .filter(|held| held.shared * 2 > held.len.min(len) && held.len > 0)
        .max_by_key(|held| (held.shared, held.used));
    if let Some(held) = goes_on {
        if held.shared * 2 > held.len || !spread {
            return Some(held.index);
        }
    }
    // Otherwise the one that rested longest, of the empty ones first or of
    // those that hold something first.
    free.iter()
        .min_by_key(|held| ((held.len == 0) != spread, held.used))
        .map(|held| held.index)
}

/// A context in use. It goes back when this is dropped.
pub struct Taken<'a> {
    pool: &'a Pool,
    pub index: usize,
    session: Option<Session>,
}

impl Taken<'_> {
    /// Says that this thread uses the context, which another one took.
    pub fn hand_over(&self) {
        self.pool.slots()[self.index].work = work();
    }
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
        self.pool.put_back(self.index, self.session.take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chooses among contexts given as their tokens and their last use.
    fn chosen(contexts: &[(&[u32], u64)], prompt: &[u32], spread: bool) -> usize {
        let common = |tokens: &[u32]| {
            let same = tokens.iter().zip(prompt).take_while(|(a, b)| a == b);
            same.count()
        };
        let free: Vec<Held> = contexts
            .iter()
            .enumerate()
            .map(|(index, &(tokens, used))| Held {
                index,
                len: tokens.len(),
                shared: common(tokens),
                used,
            })
            .collect();
        choose(&free, prompt.len(), spread).unwrap()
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
