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
//! The blocks that run on GPUs keep their states there (`device/cache.rs`).
//! This still follows their positions, and the context tells the GPUs what
//! it did, so that the states there are saved and restored with these.

use super::config::{Config, Mixer};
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
        .map(|layer| match (layer.mixer, layer.beside) {
            (Mixer::Mamba(ssm), _) | (_, Some(ssm)) => ssm.state_floats(),
            (Mixer::DeltaNet(shape), _) => shape.state_floats() + layer.pool_floats,
            (Mixer::Lightning(shape), _) => shape.state_floats(),
            (Mixer::Rwkv6 | Mixer::Rwkv7, _) => rwkv::state_size(config),
            _ => layer.pool_floats,
        })
        .collect()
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
    /// Every block's state after `len` positions, block after block.
    state: Vec<f32>,
    /// Whether some block keeps a state, here or on a GPU.
    keeps: bool,
    /// Positions folded in so far.
    len: usize,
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
            keeps: sizes.iter().any(|&size| size > 0),
            len: 0,
            checkpoints: Vec::new(),
        }
    }

    /// Whether no block keeps one, here or on a GPU.
    pub fn is_empty(&self) -> bool {
        !self.keeps
    }

    /// Positions folded in so far.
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

    /// Block `layer`'s state, to read and update in place.
    pub fn block(&mut self, layer: usize) -> &mut [f32] {
        let (start, size) = self.slots[layer];
        &mut self.state[start..start + size]
    }

    /// Marks the positions before `end` as folded in, once every block has
    /// taken its part of a batch.
    pub fn advance(&mut self, end: usize) {
        self.len = end;
    }

    /// Keeps a copy of the current state, for a later cut back to here.
    /// The session calls this before the last token of each prompt. Returns
    /// whether it did, which the GPUs then do as well: a copy that would be
    /// the oldest goes first.
    pub fn save(&mut self) -> bool {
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
    /// now stands at. That is `len` when it is the current position or a
    /// saved one. Otherwise it is the last saved position before `len`, or
    /// zero, and the tokens from there to `len` must be read again.
    ///
    /// The saved states after `len` are dropped, and the last one left is
    /// restored, or the state is emptied when none is. The GPUs do the same
    /// with theirs when the position changes.
    pub fn rewind(&mut self, len: usize) -> usize {
        if !self.keeps {
            self.len = len;
            return len;
        }
        if len >= self.len {
            return self.len;
        }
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
    }

    /// Writes the states and the saved copies. `elsewhere` writes the part
    /// that GPUs keep after each, so that the file is the one a session
    /// without GPUs writes.
    pub fn save_to<'w>(
        &self,
        out: &mut Writer<'w>,
        elsewhere: Elsewhere<'_, Writer<'w>>,
    ) -> Result<()> {
        out.u64(self.len as u64)?;
        out.f32s(&self.state)?;
        elsewhere(None, out)?;
        out.u64(self.checkpoints.len() as u64)?;
        for (index, (position, copy)) in self.checkpoints.iter().enumerate() {
            out.u64(*position as u64)?;
            out.f32s(copy)?;
            elsewhere(Some(index), out)?;
        }
        Ok(())
    }

    /// Reads what [`save_to`](Self::save_to) wrote. It must come out at
    /// `len` positions. `elsewhere` reads the part that GPUs keep.
    pub fn restore_from<'r>(
        &mut self,
        len: usize,
        input: &mut Reader<'r>,
        elsewhere: Elsewhere<'_, Reader<'r>>,
    ) -> Result<()> {
        if input.count(len)? != len {
            return Err(damaged());
        }
        self.len = len;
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
        (self.state.len() + saved) * size_of::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes `value` into every block's state.
    fn fill(state: &mut RecurrentState, value: f32) {
        for layer in 0..3 {
            state.block(layer).fill(value);
        }
    }

    #[test]
    fn blocks_get_their_own_states() {
        let mut state = RecurrentState::new(&[2, 0, 3], usize::MAX);
        state.block(0).fill(1.0);
        state.block(2).fill(2.0);
        assert_eq!(state.block(0), [1.0, 1.0]);
        assert!(state.block(1).is_empty());
        assert_eq!(state.block(2), [2.0, 2.0, 2.0]);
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
        assert_eq!(state.block(0), [10.0, 10.0]);
        // Back to a saved position exactly needs nothing read again.
        assert_eq!(state.rewind(10), 10);
        // Before every saved state, everything is read again.
        assert_eq!(state.rewind(4), 0);
        assert_eq!(state.block(2), [0.0]);
        assert_eq!(state.bytes(), 3 * 4);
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
        assert_eq!(state.block(0), [3.0]);
    }

    #[test]
    fn shifting_keeps_the_state_and_drops_saved_ones() {
        let mut state = RecurrentState::new(&[1, 0, 0], usize::MAX);
        fill(&mut state, 7.0);
        state.advance(20);
        state.save();
        state.shift(4, 6);
        assert_eq!(state.block(0), [7.0]);
        assert_eq!(state.bytes(), 4);
        // Now at 14 positions, with nothing saved to go back to.
        assert_eq!(state.rewind(14), 14);
        assert_eq!(state.rewind(13), 0);
    }

    #[test]
    fn models_without_recurrent_blocks_follow_any_rewind() {
        let mut state = RecurrentState::new(&[0, 0], usize::MAX);
        state.advance(9);
        state.save();
        assert_eq!(state.bytes(), 0);
        assert_eq!(state.rewind(5), 5);
    }
}
