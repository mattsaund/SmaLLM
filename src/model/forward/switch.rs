//! Adapters that are part of the model, switched on by control tokens
//! (Granite Switch).
//!
//! The file holds a LoRA adapter after another for every weight matrix. A
//! token of the text is computed with the adapter that a router picks for
//! it. The router is an attention head without weights. A control token's key
//! is `gain` and any other's is `-gain`, the query is one, and the value is
//! the number of the control token's adapter, zero for other tokens. So a
//! token gets the average of the adapters that were switched on before it,
//! rounded, which is the only one there is in practice.
//!
//! That head needs no cache, since the context's tokens say it all. Control
//! tokens are embedded as other tokens, which the file names.

use super::{Pass, Target};
use crate::model::config::Switch;
use crate::model::weights::SwitchedMap;

/// Buffers of the adapters. Empty for models without them.
#[derive(Default)]
pub(super) struct SwitchScratch {
    /// The adapter of each row of the batch. Zero for none.
    slots: Vec<usize>,
    /// The narrow side of an adapter, and what it adds.
    low: Vec<f32>,
    delta: Vec<f32>,
}

impl SwitchScratch {
    /// Buffers for batches of `batch` tokens and matrices of up to `widest`
    /// outputs.
    pub fn new(switch: Option<&Switch>, batch: usize, widest: usize) -> SwitchScratch {
        match switch {
            Some(switch) => SwitchScratch {
                slots: vec![0; batch],
                low: vec![0.0; batch * switch.rank],
                delta: vec![0.0; batch * widest],
            },
            None => SwitchScratch::default(),
        }
    }
}

/// What the router has seen of a context.
#[derive(Clone, Copy, Default)]
struct Seen {
    /// Control tokens, and the sum of their adapters' numbers.
    switches: usize,
    sum: f64,
    /// All other tokens.
    others: usize,
}

impl Seen {
    fn add(&mut self, switch: &Switch, token: u32) {
        match switch.find(token) {
            Some((slot, _)) => {
                self.switches += 1;
                self.sum += slot as f64;
            }
            None => self.others += 1,
        }
    }

    /// The adapter that the router picks, as llama.cpp's attention and its
    /// rounding give it.
    fn slot(&self, switch: &Switch) -> usize {
        if self.switches == 0 {
            return 0;
        }
        let top = match self.others {
            0 => switch.gain,
            _ => switch.gain.max(-switch.gain),
        };
        let (on, off) = ((switch.gain - top).exp(), (-switch.gain - top).exp());
        let total = self.switches as f64 * on as f64 + self.others as f64 * off as f64;
        let weight = on * (1.0 / total) as f32;
        let picked = (self.sum * weight as f64) as f32;
        picked.clamp(0.0, switch.adapters as f32).round() as usize
    }
}

impl Pass<'_, '_> {
    /// Picks the adapter of every token of the batch.
    pub(super) fn start_switch(&mut self) {
        let (Some(switch), Some(s)) = (&self.config.switch, self.switch.as_deref_mut()) else {
            return;
        };
        for part in self.parts.iter() {
            let mut seen = Seen::default();
            for &token in &part.context.tokens {
                seen.add(switch, token);
            }
            for (slot, &token) in s.slots[part.rows.clone()].iter_mut().zip(part.tokens) {
                seen.add(switch, token);
                *slot = seen.slot(switch);
            }
        }
    }

    /// Adds what the rows' adapters make of `x`, the input of a matrix, to
    /// its output. The first row of both is row `first` of the batch.
    pub(super) fn add_switched(
        &mut self,
        w: &SwitchedMap,
        x: &[f32],
        first: usize,
        out: &mut [f32],
    ) {
        // Taken for as long as the multiplies need the rest of `self`.
        let Some(s) = self.switch.take() else { return };
        let (cols, rank, width) = (w.a.matrix.cols, w.a.rows, w.b.rows);
        let slots = &s.slots[first..first + x.len() / cols];
        let mut start = 0;
        // Rows that follow each other have the same adapter, mostly.
        for run in slots.chunk_by(|a, b| a == b) {
            let rows = start..start + run.len();
            start = rows.end;
            if run[0] == 0 {
                continue;
            }
            let (a, b) = (w.a.expert(run[0]), w.b.expert(run[0]));
            let low = &mut s.low[..run.len() * rank];
            let x = &x[rows.start * cols..rows.end * cols];
            self.multiply(x, cols, &mut [Target::new(&a, &mut *low)]);
            let delta = &mut s.delta[..run.len() * width];
            self.multiply(low, rank, &mut [Target::new(&b, &mut *delta)]);
            let out = &mut out[rows.start * width..rows.end * width];
            self.engine.kernels.axpy(1.0, delta, out);
        }
        self.switch = Some(s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn switch(gain: f32) -> Switch {
        Switch {
            tokens: vec![(10, 1, 3), (20, 2, 4), (30, 3, 4)],
            adapters: 3,
            rank: 8,
            gain,
        }
    }

    fn slot(switch: &Switch, tokens: &[u32]) -> usize {
        let mut seen = Seen::default();
        tokens.iter().for_each(|&token| seen.add(switch, token));
        seen.slot(switch)
    }

    #[test]
    fn a_control_token_switches_its_adapter_on() {
        let switch = switch(15.0);
        assert_eq!(slot(&switch, &[]), 0);
        assert_eq!(slot(&switch, &[1, 2, 5, 11]), 0);
        assert_eq!(slot(&switch, &[10]), 1);
        assert_eq!(slot(&switch, &[1, 2, 30, 5]), 3);
        // Others do not wash it out, however many.
        let mut long = vec![20];
        long.resize(100_000, 7);
        assert_eq!(slot(&switch, &long), 2);
        // Of several, the average, halves up.
        assert_eq!(slot(&switch, &[10, 30, 5]), 2);
        assert_eq!(slot(&switch, &[10, 20, 5]), 2);
        assert_eq!(slot(&switch, &[10, 10, 20]), 1);
    }

    #[test]
    fn a_small_gain_averages_over_all_tokens() {
        assert_eq!(slot(&switch(0.0), &[30, 5]), 2);
        assert_eq!(slot(&switch(0.0), &[30, 5, 5]), 1);
        assert_eq!(slot(&switch(0.0), &[30, 5, 5, 5, 5, 5, 5]), 0);
        assert_eq!(slot(&switch(-15.0), &[30, 5]), 0);
        assert_eq!(slot(&switch(-15.0), &[30]), 3);
        assert_eq!(slot(&switch(f32::NAN), &[30, 5]), 0);
    }
}
