//! The blocks of a Conformer on a graphics card.
//!
//! Each encoder of sounds that is a Conformer has code of its own for the CPU. What a card
//! has to know of their blocks is alike, and `model/device/conformer.rs` runs them there.
//! This is what loads them when the first sound comes, as `vit/card.rs` does for the
//! other encoders. Where there is no card, or none with room, the CPU runs them.

use std::ops::Range;
use std::sync::{Mutex, MutexGuard};

use super::Projector;
use super::vit::card::{CARD_FROM, Card};
use crate::error::Result;
use crate::gpu::DeviceChoice;
use crate::model::{BlockWeights, BlocksPass, BlocksShape, DeviceBlocks, EndWeights, Turns};

/// The blocks of a Conformer as a card takes them, and what follows the last one.
pub(super) struct Described<'a> {
    pub shape: BlocksShape,
    /// How the numbers of a head turn by the angles of their row.
    pub turns: Turns,
    pub blocks: Vec<BlockWeights<'a>>,
    pub ends: Vec<EndWeights<'a>>,
}

/// The blocks of a Conformer on a graphics card, once a sound came and if one runs them.
#[derive(Default)]
pub(super) struct OnCard(Mutex<Card>);

impl OnCard {
    /// Runs all blocks over `x`, and then the ends. Returns what each of those makes, or
    /// `None` where the CPU has to do it all. `angles` are those of the rows' rope, if the
    /// heads turn by one, and `sees` has the rows that a row attends to. `describe` is asked
    /// for the blocks when the first sound comes.
    pub fn run_to_ends<'a>(
        &self,
        projector: &Projector,
        x: &[f32],
        angles: &[f32],
        sees: &dyn Fn(usize) -> Range<usize>,
        describe: &dyn Fn() -> Option<Described<'a>>,
    ) -> Option<Vec<Vec<f32>>> {
        let made = self.with(projector, x.len(), describe, |blocks, count| {
            let pass = BlocksPass {
                blocks: 0..blocks.count(),
                angles,
                sees,
                taps: &[],
            };
            let with = (projector.pool(), projector.kernels());
            blocks.run_to_ends(x, &pass, (None, count), with)
        })?;
        if made.is_none() {
            // What the ends made did not fit into half floats, or there was no room for so
            // many rows. Blocks that have lost their ends are of no use here.
            let mut card = self.lock();
            if matches!(&*card, Card::Runs(blocks) if blocks.has_ends(0)) {
                *card = Card::None;
            }
        }
        made
    }

    /// Runs some of the blocks over `x` in place. `false` where the CPU has to do it. `x` is
    /// what it was then.
    pub fn run<'a>(
        &self,
        projector: &Projector,
        x: &mut [f32],
        blocks: Range<usize>,
        sees: &dyn Fn(usize) -> Range<usize>,
        describe: &dyn Fn() -> Option<Described<'a>>,
    ) -> bool {
        let (len, end) = (x.len(), blocks.end);
        let ran = self.with(projector, len, describe, |card, _| {
            let pass = BlocksPass {
                blocks,
                angles: &[],
                sees,
                taps: &[],
            };
            card.run(x, &pass, &mut |_, _| Ok(()))
        });
        ran.is_some_and(|next| next.is_ok_and(|next| next == end))
    }

    /// Has `run` run the blocks, for `len` numbers of rows, if a card does. It is given how
    /// many rows those are.
    fn with<'a, T>(
        &self,
        projector: &Projector,
        len: usize,
        describe: &dyn Fn() -> Option<Described<'a>>,
        run: impl FnOnce(&mut DeviceBlocks, usize) -> T,
    ) -> Option<T> {
        if matches!(projector.device().0, DeviceChoice::Cpu) {
            return None;
        }
        let mut card = self.lock();
        if matches!(*card, Card::Untried) {
            let described = describe();
            let rows = |described: &Described<'_>| len / described.shape.width;
            if described.as_ref().is_some_and(|it| rows(it) < CARD_FROM) {
                return None;
            }
            let opened = described.map(|it| load(projector, &it, rows(&it)));
            *card = match opened {
                Some(Ok(Some(blocks))) => {
                    projector.runs_on(&blocks.info().name);
                    Card::Runs(Box::new(blocks))
                }
                // The CPU can always run them.
                _ => Card::None,
            };
        }
        let Card::Runs(blocks) = &mut *card else {
            return None;
        };
        let count = len / blocks.width();
        if count < CARD_FROM {
            return None;
        }
        let made = run(blocks, count);
        if blocks.has_failed() {
            *card = Card::None;
        }
        Some(made)
    }

    fn lock(&self) -> MutexGuard<'_, Card> {
        // After a panic elsewhere the blocks are still the same ones.
        self.0.lock().unwrap_or_else(|card| card.into_inner())
    }

    /// Whether a card runs the blocks.
    #[cfg(test)]
    pub fn runs(&self) -> bool {
        matches!(*self.0.lock().unwrap(), Card::Runs(_))
    }
}

/// Loads the blocks onto a graphics card that has room for them and for `count` rows.
fn load(projector: &Projector, it: &Described<'_>, count: usize) -> Result<Option<DeviceBlocks>> {
    let (blocks, head_dim) = (it.blocks.len(), it.shape.head_dim);
    let mut conformers = it
        .blocks
        .iter()
        .filter_map(|block| block.conformer.as_ref());
    if !conformers.all(|block| block.runs(head_dim))
        || !it.ends.iter().all(|end| end.runs(it.shape.width, blocks))
    {
        return Ok(None);
    }
    // Every row says which others it attends to.
    let how = (it.turns.clone(), vec![true; blocks]);
    let (file, device) = (projector.gguf(), projector.device());
    let opened = &mut projector.opened();
    let weights = (&it.blocks[..], &it.ends[..]);
    DeviceBlocks::open(file, opened, device, &it.shape, weights, how, count)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::gpu;
    use crate::tensor::TensorType;
    use crate::testing::{Rng, random_weights};

    /// Writes the file of a tiny encoder of sounds with random weights.
    pub struct Writer {
        rng: Rng,
        builder: Builder,
    }

    impl Writer {
        /// One for the projector `kind` with these settings of its encoder.
        pub fn new(kind: &str, settings: &[(&str, usize)]) -> Writer {
            let mut builder = Builder::new();
            builder.string("general.architecture", "clip");
            builder.bool("clip.has_audio_encoder", true);
            builder.string("clip.projector_type", kind);
            for (key, value) in settings {
                builder.u32(&format!("clip.audio.{key}"), *value as u32);
            }
            let rng = Rng(23);
            Writer { rng, builder }
        }

        /// A tensor of floats in a range.
        pub fn floats(&mut self, name: &str, dims: &[usize], (low, high): (f32, f32)) {
            let values = self.rng.floats(dims.iter().product(), low, high);
            let dims: Vec<u64> = dims.iter().map(|&len| len as u64).collect();
            self.builder.tensor_f32(name, &dims, &values);
        }

        /// A map with a bias.
        pub fn map(&mut self, name: &str, (cols, rows): (usize, usize), ty: TensorType) {
            self.plain_map(name, (cols, rows), ty);
            self.floats(&format!("{name}.bias"), &[rows], (-0.3, 0.3));
        }

        /// A map without one.
        pub fn plain_map(&mut self, name: &str, (cols, rows): (usize, usize), ty: TensorType) {
            // Random weights of Q4_K are 5 times as large as those of Q8_0, since their
            // scales are random as well.
            let factor = if ty == TensorType::Q4K { 0.125 } else { 1.0 };
            let magnitude = factor * 2.0 / (cols as f32).sqrt();
            let data = random_weights(&mut self.rng, ty, rows * cols, magnitude);
            let (name, dims) = (format!("{name}.weight"), [cols as u64, rows as u64]);
            self.builder.weights(&name, &dims, ty, data);
        }

        /// Clamps of the map `name`: what it reads stays within `input` of zero, and what it
        /// makes within `output`, a little less above it.
        pub fn clamps(&mut self, name: &str, (input, output): (f32, f32)) {
            for (part, limit) in [
                ("input_min", -input),
                ("input_max", input),
                ("output_min", -output),
                ("output_max", 0.75 * output),
            ] {
                self.builder
                    .tensor_f32(&format!("{name}.{part}"), &[1], &[limit]);
            }
        }

        pub fn norm(&mut self, name: &str, width: usize) {
            self.floats(&format!("{name}.weight"), &[width], (0.5, 1.5));
            self.floats(&format!("{name}.bias"), &[width], (-0.3, 0.3));
        }

        pub fn projector(self) -> Projector {
            let file = Gguf::from_bytes(self.builder.build()).unwrap();
            Projector::from_gguf(file, 2).unwrap()
        }
    }

    /// The greatest difference, by the greatest number.
    fn difference(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let most = |values: &mut dyn Iterator<Item = f32>| {
            values.fold(0.0f32, |most, value| match value.is_nan() {
                true => f32::INFINITY,
                false => most.max(value.abs()),
            })
        };
        let off = most(&mut a.iter().zip(b).map(|(a, b)| a - b));
        off / most(&mut a.iter().copied())
    }

    /// Checks that the encoder `what` makes the same of sounds on a graphics card and on the
    /// CPU. `encode` runs it for so many rows with a projector, which `open` makes anew.
    pub fn same_on_card(
        what: &str,
        open: &dyn Fn() -> Projector,
        card: &OnCard,
        encode: &dyn Fn(&Projector, usize) -> Vec<f32>,
    ) {
        let Some(info) = gpu::test_device_with_units(0) else {
            return;
        };
        let (cpu, there) = (open(), open());
        let there = there.run_on(DeviceChoice::Devices(vec![info]), 0);
        // A longer sound than the first one needs more room, and a short one takes a part
        // of it.
        for count in [70, 300, 16] {
            let (expected, made) = (encode(&cpu, count), encode(&there, count));
            assert!(card.runs(), "{what}: not on the card");
            let off = difference(&expected, &made);
            println!("{what}, {count} rows: {off:.6}");
            assert!(off < 0.01, "{what}, {count} rows: {off}");
        }
    }
}
