//! Cached rows beyond those of every position: rows that stand for blocks
//! of positions (DeepSeek V4, Hy 4 Flash), and the keys of indexers.

use super::meta::Meta;
use super::{Config, Index, Indexer, LayerSpec, Rope};
use crate::error::{Error, Result};

/// Floats that are kept of every channel of a row while its block is pooled
/// (`forward/pool.rs`).
pub const POOL_FLOATS: usize = 3;

/// A cache slot that follows those of the layers. Its rows have one head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowSlot {
    /// Width of a row.
    pub width: usize,
    /// Positions that a row stands for. It is stored once the last of them
    /// was read.
    pub ratio: usize,
    /// The layer whose indexer's keys they are. `None` for rows that are keys
    /// and values in one.
    pub index_of: Option<usize>,
}

/// The attention of DeepSeek V4 and V4.1 (`forward/compress.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Compress {
    /// Query heads are normalized, without gains. V4.1's are not.
    pub query_norm: bool,
    /// Index keys are made of the rows of blocks (V4.1), and not of blocks of
    /// positions as these are.
    pub mapped_keys: bool,
    /// Groups of heads. What each puts out is narrowed to `output_rank`
    /// floats by a map of its own.
    pub groups: usize,
    pub output_rank: usize,
    /// What limits the later choices of rows, where something does.
    pub candidates: Option<Candidates>,
}

/// Stretches of rows that later choices are limited to: those that hold the
/// best rows by one layer's scores (DeepSeek V4.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidates {
    /// The layer that names them. The limit is on the choices after it.
    pub source: usize,
    /// Rows in a stretch.
    pub size: usize,
    /// The most stretches.
    pub most: usize,
}

/// Rows that stand for blocks of positions, which a layer attends to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockRows {
    /// Positions in a block.
    pub ratio: usize,
    /// A row is made of its block and the one before it.
    pub overlap: bool,
    /// The cache slot of the rows.
    pub slot: usize,
    /// The layer that makes them: this one, or an earlier one.
    pub source: usize,
}

impl Config {
    /// Adds a cache slot after those there are, and returns its number.
    pub(super) fn add_slot(&mut self, slot: RowSlot) -> usize {
        self.slots.push(slot);
        self.n_layer + self.slots.len() - 1
    }

    /// Gives latent attention layers indexers whose keys stand for blocks of
    /// positions (Hy 4 Flash). Every layer without a window has its own.
    pub(super) fn index_blocks(&mut self, meta: &Meta) -> Result<()> {
        let indexer = Indexer {
            rotates_end: true,
            own: false,
            ..meta.indexer(self.rope, None)?
        };
        let ratio = meta.indexer_pool()?;
        self.indexer = Some(meta.block_indexer(indexer, ratio)?);
        let own = meta.marks("attention.indexer.types", self.n_layer);
        for (layer, own) in own.into_iter().enumerate() {
            if own != (self.layers[layer].window == 0) {
                return Err(Error::format(format!(
                    "layer {layer}: an indexer beside a window, or neither"
                )));
            }
            if own {
                self.add_index(layer, ratio);
            }
        }
        Ok(())
    }
}

impl Config {
    /// Makes every layer one of DeepSeek V4's attention, with rows that stand
    /// for the blocks that the file names for it. Those layers rotate by a
    /// base of their own, and only they stretch positions, by angles alone.
    ///
    /// `apart` says that each layer makes its own rows (V4). In V4.1 it may
    /// use those of one before it.
    pub(super) fn compress_layers(
        &mut self,
        meta: &Meta,
        window: usize,
        rope_scale: f32,
        apart: bool,
    ) -> Result<()> {
        let bad = |what: &str| Error::format(format!("compressed attention: invalid {what}"));
        let ratios = meta
            .usize_array("attention.compress_ratios")
            .filter(|ratios| ratios.len() >= self.n_layer)
            .ok_or_else(|| bad("ratios"))?;
        let base = meta
            .f32("attention.compress_rope_freq_base")
            .filter(|base| base.is_finite() && *base > 0.0)
            .ok_or_else(|| bad("rotary base"))?;
        let groups = meta.required("attention.output_group_count")?;
        let output_rank = meta.required("attention.output_lora_rank")?;
        let fit = |spec: &LayerSpec| spec.n_head % groups == 0;
        if window == 0 || output_rank > 1 << 14 || !self.layers.iter().all(fit) {
            return Err(bad("sizes"));
        }
        self.rope = Rope::Pairs;
        self.rope_attn_factor = 1.0;
        if let Some(yarn) = &mut self.yarn {
            // What cancels the factor that YaRN has for rotated values.
            yarn.attn_factor = 1.0 / (1.0 - 0.1 * rope_scale.ln());
        }
        for (spec, &ratio) in self.layers.iter_mut().zip(&ratios) {
            spec.n_head_kv = 1;
            spec.window = window;
            spec.rope_factors = false;
            match ratio {
                0 => {
                    spec.rope_scale = 1.0;
                    spec.stretched = false;
                }
                _ => spec.rope_base = base,
            }
        }
        self.compress = Some(Compress {
            query_norm: apart,
            mapped_keys: !apart,
            groups,
            output_rank,
            candidates: None,
        });
        match apart {
            true => self.own_blocks(meta, &ratios),
            false => self.shared_blocks(meta, &ratios),
        }
    }

    /// Rows that every layer makes for itself (DeepSeek V4): for blocks of 4
    /// positions, of which an indexer chooses, or of 128.
    fn own_blocks(&mut self, meta: &Meta, ratios: &[usize]) -> Result<()> {
        for (layer, &ratio) in ratios.iter().enumerate().take(self.n_layer) {
            let overlap = match ratio {
                0 => continue,
                4 => true,
                128 => false,
                _ => return Err(Error::unsupported(format!("rows for blocks of {ratio}"))),
            };
            let mut width = self.layers[layer].head_dim;
            let slot = self.add_slot(RowSlot {
                width,
                ratio,
                index_of: None,
            });
            if ratio == 4 {
                width += self.block_indexer(meta)?.width;
                self.add_index(layer, ratio);
            }
            let spec = &mut self.layers[layer];
            spec.block_rows = Some(BlockRows {
                ratio,
                overlap,
                slot,
                source: layer,
            });
            spec.pool_floats = POOL_FLOATS * width * if overlap { 2 } else { 1 };
        }
        Ok(())
    }

    /// Reads the settings of the indexers for rows of blocks, which a model
    /// may have none of.
    fn block_indexer(&mut self, meta: &Meta) -> Result<Indexer> {
        let indexer = Indexer {
            rotates_end: true,
            ..meta.indexer(self.rope, None)?
        };
        self.indexer = Some(indexer);
        Ok(indexer)
    }

    /// Rows that some layers make for themselves and those after them, and
    /// choices that some make the same way (DeepSeek V4.1).
    fn shared_blocks(&mut self, meta: &Meta, ratios: &[usize]) -> Result<()> {
        let sources = |suffix: &str| {
            meta.usize_array(suffix)
                .filter(|layers| layers.iter().all(|&layer| layer < self.n_layer))
                .ok_or_else(|| Error::format(format!("missing or invalid {suffix}")))
        };
        let makers = sources("attention.kv_source_layers")?;
        let choosers = sources("attention.indexer.source_layers")?;
        let (mut rows, mut index): (Option<BlockRows>, Option<Index>) = (None, None);
        for (layer, &ratio) in ratios.iter().enumerate().take(self.n_layer) {
            if makers.contains(&layer) && matches!(ratio, 1 | 2) {
                let width = self.layers[layer].head_dim;
                rows = Some(BlockRows {
                    ratio,
                    overlap: false,
                    slot: self.add_slot(RowSlot {
                        width,
                        ratio,
                        index_of: None,
                    }),
                    source: layer,
                });
                self.block_indexer(meta)?;
                index = Some(self.add_index(layer, ratio));
                if ratio > 1 {
                    self.layers[layer].pool_floats = POOL_FLOATS * width;
                }
            }
            if let (true, Some(index)) = (choosers.contains(&layer), &mut index) {
                index.source = layer;
            }
            // The rows and the choice have to be there, and of these blocks.
            // A layer that makes rows also chooses of them.
            let wrong = match (&rows, &index) {
                _ if ratio == 0 => makers.contains(&layer) || choosers.contains(&layer),
                (Some(rows), Some(index)) => {
                    rows.ratio != ratio || !choosers.contains(&index.source)
                }
                _ => true,
            };
            if wrong {
                return Err(Error::format(format!(
                    "layer {layer}: no rows or no choice for blocks of {ratio}"
                )));
            }
            if ratio > 0 {
                let spec = &mut self.layers[layer];
                (spec.block_rows, spec.index) = (rows, index);
            }
        }
        self.candidates(meta)
    }

    /// Reads what limits the later choices of rows.
    fn candidates(&mut self, meta: &Meta) -> Result<()> {
        let Some(source) = meta.usize("attention.indexer.candidate_source_layer") else {
            return Ok(());
        };
        let limits = Candidates {
            source,
            size: meta.required("attention.indexer.candidate_block_size")?,
            most: meta.required("attention.indexer.candidate_top_k_blocks")?,
        };
        let chooses = |layer: usize| {
            let spec = self.layers.get(layer)?;
            spec.index.filter(|index| index.source == layer)
        };
        let own = chooses(source).map(|index| index.ratio);
        let later = source.saturating_add(1)..self.n_layer;
        let same = later.filter_map(chooses);
        let fits = same
            .map(|index| Some(index.ratio))
            .all(|ratio| ratio == own);
        if own.is_none() || !fits || limits.size > 1 << 24 {
            return Err(Error::format("compressed attention: invalid candidates"));
        }
        if let Some(shape) = &mut self.compress {
            shape.candidates = Some(limits);
        }
        Ok(())
    }
}
