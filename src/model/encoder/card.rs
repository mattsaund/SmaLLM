//! The blocks of a text encoder on a graphics card.
//!
//! `device/blocks.rs` runs them there, as it runs those of encoders of images.
//! BERT normalizes what each half of a block adds up to. That is the same as a
//! norm before the next half whose result takes the place of the rows, so the
//! norms move on by one: the first half has none, and the CPU does the last one.
//!
//! Several texts are read at once, one after the other, and each row sees those of
//! its own text alone. So many short texts take little longer than a long one.

use std::ops::Range;

use super::pass::rotary_angles;
use super::{Encoder, EncoderLayer, Network, Places};
use crate::error::Result;
use crate::gpu::{DeviceChoice, DeviceInfo};
use crate::model::config::Rope;
use crate::model::device::{
    BlockWeights, BlocksPass, BlocksShape, DeviceBlocks, Opened, Scaled, Stages, Turns,
};
use crate::model::weights::Norm;
use crate::model::{Config, Model};

/// Rows that are read at once at most, unless a single text has more.
const ROWS: usize = 2048;

/// The device gets a multiple of so many rows. It has a program for each number of
/// rows, and its shaders take so many rows at a time in any case.
const STEP: usize = 64;

/// The blocks of a text encoder on a graphics card.
pub(crate) struct Card {
    blocks: DeviceBlocks,
}

/// The blocks of a text encoder as a graphics card takes them.
struct Parts<'a> {
    shape: BlocksShape,
    blocks: Vec<BlockWeights<'a>>,
    turns: Turns,
    /// Every row sees its own text alone.
    windowed: Vec<bool>,
}

impl<'a> Parts<'a> {
    /// Those of `model`. `None` if it has some that only the CPU knows.
    fn of(model: &'a Model) -> Option<Parts<'a>> {
        let encoder = model.encoder().filter(|encoder| encoder.runs_on_card())?;
        // What an adapter adds is only added on the CPU.
        if !model.adapters().is_empty() {
            return None;
        }
        let config = model.config();
        let shape = BlocksShape {
            width: config.n_embd,
            heads: encoder.n_head,
            kv_heads: encoder.n_head,
            head_dim: encoder.head_dim,
            layer_norm: config.layer_norm,
            eps: config.norm_eps,
            value_norm: false,
            score_scale: encoder.scale,
            alibi: match encoder.places {
                Places::Sloped { steepest, .. } => steepest,
                _ => 0.0,
            },
            norms_stay: !encoder.pre_norms,
            activation: encoder.activation,
            sines: None,
        };
        let blocks: Vec<BlockWeights<'_>> = encoder.block_weights().collect();
        Some(Parts {
            shape,
            turns: encoder.turns(),
            windowed: vec![true; blocks.len()],
            blocks,
        })
    }
}

impl Card {
    /// Loads the blocks of `model` onto a graphics card of `choice`. `None` if they
    /// have parts that only the CPU knows, or no card has room for them.
    pub fn open(model: &Model, choice: &DeviceChoice) -> Result<Option<Card>> {
        let Some(parts) = Parts::of(model) else {
            return Ok(None);
        };
        let blocks = DeviceBlocks::open(
            model.gguf(),
            &mut Opened::default(),
            &(choice.clone(), 0),
            &parts.shape,
            Stages::blocks(&parts.blocks),
            (parts.turns, parts.windowed),
            1,
        )?;
        Ok(blocks.map(|blocks| Card { blocks }))
    }

    /// Whether a graphics card of `choice` has room for the blocks of `model` and a full
    /// batch, with `margin` bytes more. `None` if the CPU runs them, whatever room there
    /// is.
    pub fn has_room(model: &Model, choice: &DeviceChoice, margin: u64) -> Option<bool> {
        let parts = Parts::of(model)?;
        DeviceBlocks::have_room(
            model.gguf(),
            (choice, margin),
            &parts.shape,
            &parts.blocks,
            (&parts.turns, &parts.windowed),
            ROWS,
        )
    }

    /// The device that runs them.
    pub fn info(&self) -> &DeviceInfo {
        self.blocks.info()
    }

    /// Whether it has failed, so that it is not to be asked again.
    pub fn has_failed(&self) -> bool {
        self.blocks.has_failed()
    }

    /// How many of the next texts are read at once, which are `lens` tokens long.
    pub fn at_once(lens: impl Iterator<Item = usize>) -> usize {
        let ends = lens.scan(0, |end, len| {
            *end += len;
            Some(*end)
        });
        ends.take_while(|end| *end <= ROWS).count().max(1)
    }

    /// Runs the blocks over `x`, what texts of `lens` tokens begin with, one after
    /// the other. Returns what comes out, without the norm after the last block.
    /// `None` where the device failed or has no room for so many rows.
    pub fn run(
        &mut self,
        (config, encoder): (&Config, &Encoder),
        mut x: Vec<f32>,
        lens: &[usize],
    ) -> Option<Vec<f32>> {
        let d = config.n_embd;
        let count = x.len() / d;
        let padded = count.next_multiple_of(STEP);
        x.resize(padded * d, 0.0);
        // What each row sees: its own text. A row that only fills up sees itself.
        let mut seen: Vec<Range<usize>> = Vec::with_capacity(padded);
        for &len in lens {
            let text = seen.len()..seen.len() + len;
            seen.extend(std::iter::repeat_n(text, len));
        }
        seen.extend((count..padded).map(|row| row..row + 1));
        let mut angles = Vec::new();
        if let Places::Rotated {
            dims, base, scale, ..
        } = encoder.places
        {
            let longest = lens.iter().copied().max().unwrap_or(0);
            let table = rotary_angles(dims, base, scale, longest);
            angles.reserve(padded * dims);
            for &len in lens {
                angles.extend_from_slice(&table[..len * dims]);
            }
            angles.resize(padded * dims, 0.0);
        }
        let blocks = encoder.layers.len();
        let pass = BlocksPass {
            blocks: 0..blocks,
            angles: &angles,
            sees: &|row| seen[row].clone(),
            taps: &[],
        };
        let next = self.blocks.run(&mut x, &pass, &mut |_, _| Ok(()));
        x.truncate(count * d);
        next.is_ok_and(|next| next == blocks).then_some(x)
    }
}

impl Encoder {
    /// Whether a graphics card can run the blocks. It knows no experts, no biases
    /// that were learned for distances, no convolutions, and no norms but those of
    /// BERT. Kokoro's one block, which runs several times, reads too little to gain.
    fn runs_on_card(&self) -> bool {
        let plain = |layer: &EncoderLayer| {
            matches!(layer.network, Network::Dense(_))
                && layer.q_norm.is_none()
                && layer.k_norm.is_none()
                && layer.attn_norm_2.is_none()
                && layer.conv.is_none()
        };
        let places = match self.places {
            Places::Rotated { dims, rope, .. } => dims % 2 == 0 && rope == Rope::Halves,
            Places::Learned(_) | Places::Sloped { .. } => true,
            Places::Distances | Places::Unknown => false,
        };
        places
            && !self.pre_norms
            && self.runs == self.layers.len()
            && self.head_dim % 2 == 0
            && self.layers.iter().all(plain)
    }

    /// How the numbers of a head turn.
    fn turns(&self) -> Turns {
        match self.places {
            Places::Rotated { dims, .. } => Turns::Halves {
                span: 0..dims,
                parts: 1,
            },
            _ => Turns::None,
        }
    }

    /// The weights of the blocks, each with the norm that the block before it ends
    /// with in the place of its first.
    fn block_weights(&self) -> impl Iterator<Item = BlockWeights<'_>> {
        let before = self.layers.iter().map(|layer| Some(&layer.ffn_norm));
        let before = std::iter::once(None).chain(before);
        self.layers
            .iter()
            .zip(before)
            .filter_map(|(layer, before)| {
                let Network::Dense(dense) = &layer.network else {
                    return None;
                };
                const NOTHING: Option<Scaled<'static>> = None;
                let norms: [Option<&Norm>; 2] = [before, Some(&layer.attn_norm)];
                Some(BlockWeights {
                    norms,
                    q: &layer.q,
                    k: &layer.k,
                    v: &layer.v,
                    out: &layer.out,
                    qk_gains: [None, None],
                    up: &dense.up,
                    gate: dense.gate.as_ref(),
                    down: &dense.down,
                    after: [NOTHING, NOTHING],
                    limits: None,
                    conformer: None,
                })
            })
    }
}
