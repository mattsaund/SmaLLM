//! The state of recurrent blocks, and how to go back in it.
//!
//! A recurrent block (Mamba, RWKV) folds each token into a state of fixed
//! size, so it needs no cache that grows with the context. But a state
//! cannot be taken apart again. To cut the context back, as when a new
//! prompt shares only part of the old one, the session restores a saved
//! state and reads the tokens after it again.
//!
//! These states are large next to a short convolution's: a block keeps a
//! matrix per head, tens of megabytes for a whole model. So one copy is
//! kept, saved just before the last token of each prompt. That covers a
//! chat. The next prompt repeats the conversation up to the end of the
//! reply, so the saved state comes back and the reply is read again as one
//! batch, which is quick. A prompt asked again, to regenerate an answer,
//! reads its last token again for fresh logits, so it goes back to exactly
//! the saved position.
//!
//! Guesses are cut back all the time, a few tokens at every step, and get by
//! without a copy. A block leaves them out of its state, and reads them with a
//! copy of one head at a time. It keeps what each of them would put into the
//! state ([`Kept`]), a few kilobytes. The next batch takes in those that
//! turned out right, before its own tokens. The states a batch gives are the
//! same to the last bit as those that single tokens give.
//!
//! The blocks that run on GPUs keep their states there (`device/cache.rs`).
//! This still follows their positions, and the context tells the GPUs what
//! it did, so that the states there are saved and restored with these.

use super::config::{Config, Mixer};
use super::forward::STEP_ROWS;
use super::rwkv;
use super::state::{Reader, Writer, damaged};
use crate::error::Result;

/// Saved states kept. Older ones are dropped first. Each costs as much
/// memory as the state itself.
pub const CHECKPOINTS: usize = 1;

/// The floats of state each block keeps, zero for blocks that are not
/// recurrent. Each recurrent mixer adds its arm here.
pub fn state_sizes(config: &Config) -> Vec<usize> {
    config
        .layers
        .iter()
        .map(|layer| match (layer.ssm(), layer.mixer) {
            (Some(ssm), _) => ssm.state_floats(),
            (_, Mixer::DeltaNet(shape)) => shape.state_floats() + layer.pool_floats,
            (_, Mixer::Lightning(shape)) => shape.state_floats(),
            (_, Mixer::Rwkv6 | Mixer::Rwkv7) => rwkv::state_size(config),
            _ => layer.pool_floats,
        })
        .collect()
}

/// Whether every block can leave the last tokens out of its state. What some
/// keep of a few rows that become one is not made for it.
pub fn waits(config: &Config) -> bool {
    config.layers.iter().all(|layer| layer.pool_floats == 0)
}

/// Rows of floats that a block keeps of some tokens: arrays one after another,
/// each with a row for every token.
#[derive(Default)]
pub struct Rows {
    count: usize,
    floats: Vec<f32>,
}

impl Rows {
    /// Makes room for arrays with rows of `width` floats together, for `count`
    /// tokens.
    pub fn room(&mut self, count: usize, width: usize) -> &mut [f32] {
        self.count = count;
        self.floats.resize(count * width, 0.0);
        &mut self.floats
    }

    /// The tokens there is room for.
    pub fn count(&self) -> usize {
        self.count
    }

    /// The first `count` rows of an array of `width` floats a row. The arrays
    /// before it have `before` floats a row together.
    pub fn array(&self, before: usize, width: usize, count: usize) -> &[f32] {
        &self.floats[before * self.count..][..count * width]
    }
}

/// What a block keeps of tokens that are not in its state.
#[derive(Default)]
pub struct Kept {
    /// What its convolution, or RWKV's token shift, sees of them.
    pub inputs: Rows,
    /// What each puts into the matrices of the heads.
    pub scan: Rows,
    /// What the token shift of the second half of an RWKV block sees.
    pub second: Rows,
}

/// What a block works on in a batch.
pub struct Block<'s> {
    /// Its state. It has to take in the first `certain` tokens of `kept`
    /// before those of the batch.
    pub state: &'s mut [f32],
    pub kept: &'s mut Kept,
    pub certain: usize,
    /// Whether the tokens of the batch may be cut off again. The state then
    /// stays without them, and `kept` takes what they would put into it.
    pub guesses: bool,
}

/// Takes the first `len` floats off `rest`.
pub fn take<'a>(rest: &mut &'a mut [f32], len: usize) -> &'a mut [f32] {
    let (part, tail) = std::mem::take(rest).split_at_mut(len);
    *rest = tail;
    part
}

/// Moves the last inputs of a convolution, which `state` has, on by those of
/// a few more tokens.
pub fn move_on(state: &mut [f32], inputs: &[f32]) {
    match state.len().checked_sub(inputs.len()) {
        Some(stay) => {
            state.copy_within(inputs.len().., 0);
            state[stay..].copy_from_slice(inputs);
        }
        None => state.copy_from_slice(&inputs[inputs.len() - state.len()..]),
    }
}

/// What writes or reads the part of the states that GPUs keep: the current
/// states for `None`, and saved copy `i` for `Some(i)`. That part follows
/// the one here, since the GPUs run the last blocks.
pub type Elsewhere<'a, T> = &'a mut dyn FnMut(Option<usize>, &mut T) -> Result<()>;

/// The states of a session's recurrent blocks.
pub struct RecurrentState {
    /// For each block, where its state starts in `state` and how many
    /// floats it has. Zero floats for other blocks, and for those whose
    /// states are on a GPU.
    slots: Vec<(usize, usize)>,
    /// Every block's state after `folded` positions, block after block.
    state: Vec<f32>,
    /// What each block keeps of the last tokens, which are not in its state.
    kept: Vec<Kept>,
    /// How many of those tokens there are. Later ones are gone.
    open: usize,
    /// How many of the batch that runs may be cut off again.
    guessed: usize,
    /// Whether some block keeps a state, here or on a GPU.
    keeps: bool,
    /// Positions read so far, and how many of them no cut can take out of the
    /// state again.
    len: usize,
    folded: usize,
    /// Saved states: a position and the whole state there, oldest first.
    checkpoints: Vec<(usize, Vec<f32>)>,
}

impl RecurrentState {
    /// Zero states for blocks of `sizes[i]` floats each. The blocks from
    /// `here` on keep theirs on GPUs, so only their positions are followed.
    pub fn new(sizes: &[usize], here: usize) -> RecurrentState {
        let mut slots = Vec::with_capacity(sizes.len());
        let mut total = 0;
        for (index, &size) in sizes.iter().enumerate() {
            let size = if index < here { size } else { 0 };
            slots.push((total, size));
            total += size;
        }
        RecurrentState {
            slots,
            state: vec![0.0; total],
            kept: sizes.iter().map(|_| Kept::default()).collect(),
            open: 0,
            guessed: 0,
            keeps: sizes.iter().any(|&size| size > 0),
            len: 0,
            folded: 0,
            checkpoints: Vec::new(),
        }
    }

    /// Whether no block keeps one, here or on a GPU.
    pub fn is_empty(&self) -> bool {
        !self.keeps
    }

    /// Positions read so far.
    pub fn len(&self) -> usize {
        self.len
    }

    /// How many saved states there are.
    pub fn saved_count(&self) -> usize {
        self.checkpoints.len()
    }

    /// The positions of the saved states, oldest first.
    #[cfg(test)]
    pub fn saved(&self) -> Vec<usize> {
        self.checkpoints.iter().map(|(at, _)| *at).collect()
    }

    /// Starts a batch, the last `guessed` tokens of which may be cut off
    /// again. That is all of them or none.
    pub fn begin(&mut self, guessed: usize) {
        self.guessed = if self.keeps { guessed } else { 0 };
    }

    /// What block `layer` works on in the batch.
    pub fn block(&mut self, layer: usize) -> Block<'_> {
        let (start, size) = self.slots[layer];
        Block {
            state: &mut self.state[start..start + size],
            kept: &mut self.kept[layer],
            certain: self.open,
            guesses: self.guessed > 0,
        }
    }

    /// Marks the positions before `end` as read, once every block has taken
    /// its part of a batch.
    pub fn advance(&mut self, end: usize) {
        self.len = end;
        self.open = std::mem::take(&mut self.guessed);
        self.folded = end - self.open;
    }

    /// Keeps a copy of the current state, for a later cut back to here.
    /// The session calls this before the last token of each prompt. Returns
    /// whether it did, which the GPUs then do as well: a copy that would be
    /// the oldest goes first.
    pub fn save(&mut self) -> bool {
        debug_assert_eq!(self.open, 0, "a prompt has no guesses");
        if !self.keeps
            || self
                .checkpoints
                .last()
                .is_some_and(|(at, _)| *at == self.len)
        {
            return false;
        }
        let copy = if self.checkpoints.len() >= CHECKPOINTS {
            // Reuse the oldest copy's memory.
            let (_, mut oldest) = self.checkpoints.remove(0);
            oldest.copy_from_slice(&self.state);
            oldest
        } else {
            self.state.clone()
        };
        self.checkpoints.push((self.len, copy));
        true
    }

    /// Cuts back to `len` positions, and returns the position the state
    /// now stands at. That is `len` when it is the current position, one among
    /// the last guesses or a saved one. Otherwise it is the last saved position before `len`, or
    /// zero, and the tokens from there to `len` must be read again.
    ///
    /// The saved states after `len` are dropped, and the last one left is
    /// restored, or the state is emptied when none is. The GPUs do the same
    /// with theirs when the position changes.
    pub fn rewind(&mut self, len: usize) -> usize {
        if !self.keeps {
            (self.len, self.folded) = (len, len);
            return len;
        }
        if len >= self.len {
            return self.len;
        }
        if len >= self.folded {
            self.open -= self.len - len;
            self.len = len;
            return len;
        }
        self.open = 0;
        self.checkpoints.retain(|(at, _)| *at <= len);
        match self.checkpoints.last() {
            Some((at, saved)) => {
                self.state.copy_from_slice(saved);
                self.len = *at;
            }
            None => {
                self.state.fill(0.0);
                self.len = 0;
            }
        }
        self.folded = self.len;
        self.len
    }

    /// Removes positions `keep..keep + discard`, as the session does when
    /// its context slides. A state does not depend on positions, so it
    /// stays as it is, and still holds what it took from the removed
    /// tokens, as attention caches do after a shift. Saved states are
    /// dropped: their positions are gone.
    pub fn shift(&mut self, keep: usize, discard: usize) {
        let discard = discard.min(self.len.saturating_sub(keep));
        self.checkpoints.clear();
        self.len -= discard;
        // Guesses that go stay for the state to take in as well, and cannot
        // be cut off any more.
        self.folded = self.folded.max(keep + discard) - discard;
    }

    /// Writes the states, and the saved copies if they are wanted. Guesses are
    /// not in the states, and are read again from the file's tokens. `elsewhere`
    /// writes the part that GPUs keep after each, so that the file is the one a
    /// session without GPUs writes.
    pub fn save_to<'w>(
        &self,
        copies: bool,
        out: &mut Writer<'w>,
        elsewhere: Elsewhere<'_, Writer<'w>>,
    ) -> Result<()> {
        out.u64(self.folded as u64)?;
        out.f32s(&self.state)?;
        elsewhere(None, out)?;
        let copies = if copies { &self.checkpoints[..] } else { &[] };
        out.u64(copies.len() as u64)?;
        for (index, (position, copy)) in copies.iter().enumerate() {
            out.u64(*position as u64)?;
            out.f32s(copy)?;
            elsewhere(Some(index), out)?;
        }
        Ok(())
    }

    /// Reads what [`save_to`](Self::save_to) wrote. It must come out at `len`
    /// positions, or fewer by the guesses of a step. The tokens after that are
    /// to be read again. `elsewhere` reads the part that GPUs keep.
    pub fn restore_from<'r>(
        &mut self,
        len: usize,
        input: &mut Reader<'r>,
        elsewhere: Elsewhere<'_, Reader<'r>>,
    ) -> Result<()> {
        self.len = input.count(len)?;
        self.folded = self.len;
        self.open = 0;
        if len - self.len > STEP_ROWS {
            return Err(damaged());
        }
        input.f32s(&mut self.state)?;
        elsewhere(None, input)?;
        self.checkpoints.clear();
        for index in 0..input.count(CHECKPOINTS)? {
            let position = input.count(len)?;
            let mut copy = vec![0.0; self.state.len()];
            input.f32s(&mut copy)?;
            elsewhere(Some(index), input)?;
            self.checkpoints.push((position, copy));
        }
        Ok(())
    }

    /// Bytes of memory the states and saved copies take.
    pub fn bytes(&self) -> usize {
        let saved: usize = self.checkpoints.iter().map(|(_, copy)| copy.len()).sum();
        let kept = |kept: &Kept| {
            let rows = [&kept.inputs, &kept.scan, &kept.second];
            rows.map(|rows| rows.floats.capacity())
                .iter()
                .sum::<usize>()
        };
        let kept: usize = self.kept.iter().map(kept).sum();
        (self.state.len() + saved + kept) * size_of::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes `value` into every block's state.
    fn fill(state: &mut RecurrentState, value: f32) {
        for layer in 0..3 {
            state.block(layer).state.fill(value);
        }
    }

    #[test]
    fn blocks_get_their_own_states() {
        let mut state = RecurrentState::new(&[2, 0, 3], usize::MAX);
        state.block(0).state.fill(1.0);
        state.block(2).state.fill(2.0);
        assert_eq!(state.block(0).state, [1.0, 1.0]);
        assert!(state.block(1).state.is_empty());
        assert_eq!(state.block(2).state, [2.0, 2.0, 2.0]);
        assert_eq!(state.bytes(), 5 * 4);
        assert_eq!(RecurrentState::new(&[0, 0], usize::MAX).bytes(), 0);
    }

    #[test]
    fn rewinding_restores_the_last_saved_state_before() {
        let mut state = RecurrentState::new(&[2, 0, 1], usize::MAX);
        // A prompt of 10 tokens, then 5 generated one at a time.
        fill(&mut state, 10.0);
        state.advance(10);
        state.save();
        fill(&mut state, 15.0);
        state.advance(15);
        assert_eq!(state.bytes(), 2 * 3 * 4);
        // Going back into the reply restores the state after the prompt.
        assert_eq!(state.rewind(13), 10);
        assert_eq!(state.block(0).state, [10.0, 10.0]);
        // Back to a saved position exactly needs nothing read again.
        assert_eq!(state.rewind(10), 10);
        // Before every saved state, everything is read again.
        assert_eq!(state.rewind(4), 0);
        assert_eq!(state.block(2).state, [0.0]);
        assert_eq!(state.bytes(), 3 * 4);
    }

    #[test]
    fn guesses_wait_until_it_is_known_whether_they_stay() {
        let mut state = RecurrentState::new(&[2, 0, 1], usize::MAX);
        fill(&mut state, 10.0);
        state.advance(10);
        state.save();
        // A token and three guesses, the last of which is wrong.
        state.begin(4);
        assert!(state.block(0).guesses);
        let rows = state.block(0).kept.inputs.room(4, 3);
        for (index, value) in rows.iter_mut().enumerate() {
            *value = index as f32;
        }
        state.advance(14);
        assert_eq!(state.rewind(13), 13);
        assert_eq!(state.rewind(13), 13);
        // The next batch takes in the three that are left. The second array
        // has two floats a row, after four of one.
        state.begin(0);
        let block = state.block(0);
        assert_eq!((block.certain, block.guesses), (3, false));
        assert_eq!(block.kept.inputs.array(0, 1, 3), [0.0, 1.0, 2.0]);
        assert_eq!(block.kept.inputs.array(1, 2, 2), [4.0, 5.0, 6.0, 7.0]);
        state.advance(15);
        assert_eq!(state.block(0).certain, 0);
        // They are in the state now, which can only go back to the copy.
        assert_eq!(state.rewind(14), 10);
        // Guesses that are all wrong go as if they had never been there.
        state.begin(2);
        state.advance(12);
        assert_eq!(state.rewind(10), 10);
        assert_eq!(state.block(0).certain, 0);
        // A cut further back than the guesses restores the copy too.
        state.begin(2);
        state.advance(12);
        assert_eq!(state.rewind(9), 0);
        assert_eq!(state.block(0).certain, 0);
    }

    #[test]
    fn a_shift_keeps_what_guesses_put_into_the_state() {
        // Ten tokens and six guesses. The gap is before them, ends among them
        // or lies among them.
        for (keep, discard, lowest) in [(2, 5, 5), (2, 10, 2), (11, 2, 11)] {
            let mut state = RecurrentState::new(&[1, 0, 0], usize::MAX);
            state.advance(10);
            state.begin(6);
            state.advance(16);
            state.shift(keep, discard);
            let len = 16 - discard;
            assert_eq!((state.len(), state.block(0).certain), (len, 6));
            // Those after the gap can still go, and no others.
            assert_eq!(state.rewind(lowest), lowest);
            assert_eq!(state.block(0).certain, 6 - (len - lowest));
            assert_eq!(state.rewind(lowest - 1), 0);
        }
    }

    #[test]
    fn only_the_last_states_are_kept() {
        let mut state = RecurrentState::new(&[1, 0, 0], usize::MAX);
        for turn in 1..=CHECKPOINTS + 2 {
            fill(&mut state, turn as f32);
            state.advance(turn * 10);
            state.save();
            // Saving twice at one position keeps one copy.
            state.save();
        }
        assert_eq!(state.bytes(), (1 + CHECKPOINTS) * 4);
        // The two oldest are gone.
        assert_eq!(state.rewind(25), 0);
        let mut state = RecurrentState::new(&[1, 0, 0], usize::MAX);
        for turn in 1..=CHECKPOINTS + 2 {
            fill(&mut state, turn as f32);
            state.advance(turn * 10);
            state.save();
        }
        assert_eq!(state.rewind(35), 30);
        assert_eq!(state.block(0).state, [3.0]);
    }

    #[test]
    fn shifting_keeps_the_state_and_drops_saved_ones() {
        let mut state = RecurrentState::new(&[1, 0, 0], usize::MAX);
        fill(&mut state, 7.0);
        state.advance(20);
        state.save();
        state.shift(4, 6);
        assert_eq!(state.block(0).state, [7.0]);
        assert_eq!(state.bytes(), 4);
        // Now at 14 positions, with nothing saved to go back to.
        assert_eq!(state.rewind(14), 14);
        assert_eq!(state.rewind(13), 0);
    }

    #[test]
    fn models_without_recurrent_blocks_follow_any_rewind() {
        let mut state = RecurrentState::new(&[0, 0], usize::MAX);
        state.begin(3);
        state.advance(9);
        state.save();
        assert_eq!(state.bytes(), 0);
        assert_eq!(state.rewind(5), 5);
        assert_eq!((state.len, state.folded), (5, 5));
    }
}
