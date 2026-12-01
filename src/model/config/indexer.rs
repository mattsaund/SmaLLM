//! The settings of indexers: learned scores that choose what a token attends
//! to (DeepSeek's sparse attention). `forward/indexer.rs` has the math.

use std::ops::Range;

use super::meta::Meta;
use super::{Config, LayerSpec, Mixer, POOL_FLOATS, Rope, RowSlot};
use crate::error::{Error, Result};

/// What the indexers of a model have in common.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Indexer {
    /// Heads of the queries that a token makes. A key has one, which all of
    /// them meet.
    pub heads: usize,
    /// Width of a query head and of a key.
    pub width: usize,
    /// How the elements that rotate pair up. They are as many as in the
    /// layer's attention, and turn by the same angles.
    pub rope: Rope,
    /// They are the last ones of a head (DeepSeek V4, Hy 4), not the first.
    pub rotates_end: bool,
    /// Epsilon of the LayerNorm of keys. They have an RMS norm, with the
    /// model's epsilon, where there is none.
    pub norm_eps: Option<f32>,
    /// Keys in a block, the unit of the choice. One in most models.
    pub block: usize,
    /// Blocks a token attends to at most.
    pub top: usize,
    /// How many of them are the last ones, whatever their scores.
    pub local: usize,
    /// Each head chooses for the key/value head of its number, by the best
    /// score in a block (MiniMax M3). Otherwise the heads choose together, by
    /// a sum of their scores, and for all heads of the attention.
    pub per_head: bool,
    /// That sum has weights, which the token makes. Where it has none, query
    /// heads have a norm, and keys are normalized after they are pooled (Qwen
    /// 4 Exp).
    pub weighted: bool,
    /// A token sees the key of what ends with it. Where a key stands for a
    /// block of positions, it may then choose its own (not in Hy 4 Flash).
    pub own: bool,
    /// A token also attends to the positions after the last key it can see,
    /// its own the last of them (Hy 4 Flash, GLM 5 Next, Qwen 4 Exp).
    pub tail: bool,
}

impl Indexer {
    /// The longest context all of which is always chosen, where every
    /// position has a key.
    pub fn reach(&self) -> usize {
        self.top.saturating_mul(self.block)
    }

    /// How many keys that stand for `ratio` positions the token at `position`
    /// sees.
    pub fn seen(&self, position: usize, ratio: usize) -> usize {
        (position + usize::from(self.own)) / ratio
    }

    /// The elements of a query head or a key of `layer` that rotate.
    pub fn rotary(&self, layer: &LayerSpec) -> Range<usize> {
        let first = match self.rotates_end {
            true => self.width - layer.rope_dims,
            false => 0,
        };
        first..first + layer.rope_dims
    }
}

/// The indexer that a layer has or uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Index {
    /// Positions that a key stands for.
    pub ratio: usize,
    /// The cache slot of its keys.
    pub slot: usize,
    /// The layer whose choice is used: this one, or an earlier one.
    pub source: usize,
}

impl Config {
    /// The indexers that run in a context of `n_ctx` tokens. None do in one
    /// that gets no longer than what they always choose, which keeps no keys
    /// either.
    pub fn indexer_for(&self, n_ctx: usize) -> Option<Indexer> {
        // Where a key stands for a block of positions, choosing all blocks is
        // not the same as seeing all positions.
        let mut indexes = self.layers.iter().filter_map(|layer| layer.index);
        let plain = self.compress.is_none() && indexes.all(|index| index.ratio == 1);
        self.indexer
            .filter(|indexer| !plain || n_ctx > indexer.reach())
    }

    /// Gives layer `layer` an indexer of its own, whose keys stand for
    /// `ratio` positions. The model's settings of them are there already.
    pub(super) fn add_index(&mut self, layer: usize, ratio: usize) -> Index {
        let width = self.indexer.map_or(0, |indexer| indexer.width);
        let index = Index {
            ratio,
            slot: self.add_slot(RowSlot {
                width,
                ratio,
                index_of: Some(layer),
            }),
            source: layer,
        };
        let spec = &mut self.layers[layer];
        spec.index = Some(index);
        if ratio > 1 && self.compress.is_none() {
            spec.pool_floats = POOL_FLOATS * width;
        }
        index
    }

    /// Gives every attention layer an indexer, whose keys stand for `ratio`
    /// positions. Those that `own` marks have their own, and the others use
    /// the choice of the one before them.
    pub(super) fn index_layers(
        &mut self,
        indexer: Indexer,
        ratio: usize,
        own: &[bool],
    ) -> Result<()> {
        self.indexer = Some(indexer);
        let mut last = None;
        for (layer, &own) in own.iter().enumerate() {
            if self.layers[layer].mixer != Mixer::Attention {
                continue;
            }
            if own {
                last = Some(self.add_index(layer, ratio));
            }
            if last.is_none() {
                return Err(Error::format("the first layer has no indexer"));
            }
            self.layers[layer].index = last;
        }
        Ok(())
    }
}

impl Meta<'_> {
    /// Positions in a block that an indexer chooses.
    pub(super) fn indexer_pool(&self) -> Result<usize> {
        self.required("attention.indexer.kpool")
    }

    /// An indexer that chooses blocks of `ratio` positions.
    pub(super) fn block_indexer(&self, indexer: Indexer, ratio: usize) -> Result<Indexer> {
        let tail = self.bool("attention.indexer.kpool_select_tail") != Some(false);
        // Where a token cannot choose the block it is in, that takes the place
        // of one that it chooses.
        let taken = usize::from(tail && !indexer.own);
        let top = (indexer.top / ratio).saturating_sub(taken);
        match (2..=1 << 12).contains(&ratio) && top > 0 {
            true => Ok(Indexer {
                top,
                tail,
                ..indexer
            }),
            false => Err(Error::format(format!(
                "an indexer that chooses {top} blocks of {ratio}"
            ))),
        }
    }

    /// The indexers of DeepSeek's sparse attention, whose heads rotate as
    /// `rope` says. The epsilon is that of the LayerNorm of keys, if they
    /// have one.
    pub(super) fn indexer(&self, rope: Rope, norm_eps: Option<f32>) -> Result<Indexer> {
        let indexer = Indexer {
            heads: self.required("attention.indexer.head_count")?,
            width: self.required("attention.indexer.key_length")?,
            rope,
            rotates_end: false,
            norm_eps,
            block: 1,
            top: self.required("attention.indexer.top_k")?,
            local: 0,
            per_head: false,
            weighted: true,
            own: true,
            tail: false,
        };
        match indexer.heads <= 1 << 12 && indexer.width <= 1 << 14 {
            true => Ok(indexer),
            false => Err(Error::format(format!(
                "an indexer of {} heads of {}",
                indexer.heads, indexer.width
            ))),
        }
    }
}
