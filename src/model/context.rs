//! What a model keeps of one conversation.
//!
//! The tokens, the key/value cache, and the states of convolutions and
//! recurrent blocks. They belong together: each stands at the same position,
//! and cutting back or shifting one means doing it to all.

use super::Model;
use super::config::{Config, LayerSpec, Mixer};
use super::conv::ConvState;
use super::kv::{CacheType, KvCache};
use super::recurrent::{self, RecurrentState};
use super::rope::{RopeTables, rotate};
use super::state::{Reader, Writer};
use super::weights::MixerWeights;
use crate::error::Result;
use crate::kernels::Kernels;

/// One conversation's state.
pub(super) struct Context {
    pub kv: KvCache,
    pub conv: ConvState,
    /// The states of recurrent blocks (Mamba, RWKV).
    pub recurrent: RecurrentState,
    /// The tokens in the context, in order.
    pub tokens: Vec<u32>,
    /// Where the context may be cut back to without reading tokens again,
    /// for models that free parts of their cache: positions from here on.
    /// Absent until an answer is started, and then nothing is freed.
    anchor: Option<usize>,
    /// Set while a prompt is read, when its positions are not yet an anchor.
    prompting: bool,
}

/// How far back each layer of the key/value cache reaches, one entry per
/// cached layer: zero for all of the context, otherwise the widest window of
/// the layers that read it. A cache read by a layer without a window is kept
/// in full. Inkling has a cache slot for each pass of its loop.
fn cache_windows(config: &Config) -> Vec<usize> {
    if let Some(inkling) = &config.inkling {
        return (0..inkling.slots(config.n_layer))
            .map(|slot| config.layers[inkling.layer_of_slot(config.n_layer, slot)].window)
            .collect();
    }
    (0..config.n_layer)
        .map(|owner| {
            let readers = config.layers.iter().enumerate().filter(|(index, layer)| {
                layer.kv_source == Some(owner) || (*index == owner && layer.owns_kv())
            });
            let widths: Vec<usize> = readers.map(|(_, layer)| layer.window).collect();
            match widths.contains(&0) {
                true => 0,
                false => widths.into_iter().max().unwrap_or(0),
            }
        })
        .collect()
}

/// Key/value heads, key width and value width of each cached layer. Layers
/// that read another layer's cache have none of their own. Latent attention
/// keeps keys only, and reads values out of them.
fn cache_shapes(config: &Config) -> Vec<(usize, usize, usize)> {
    match &config.inkling {
        // Each pass of Inkling's loop has cache slots of its own.
        Some(inkling) => (0..inkling.slots(config.n_layer))
            .map(|slot| {
                let layer = &config.layers[inkling.layer_of_slot(config.n_layer, slot)];
                (layer.n_head_kv, layer.head_dim, layer.head_dim)
            })
            .collect(),
        None => config
            .layers
            .iter()
            .map(|layer| {
                if layer.owns_kv() {
                    let values = if config.mla.is_some() {
                        0
                    } else {
                        layer.head_dim
                    };
                    (layer.n_head_kv, layer.head_dim, values)
                } else {
                    (0, 0, 0)
                }
            })
            .collect(),
    }
}

impl Context {
    /// An empty conversation.
    pub fn new(config: &Config, cache: CacheType, kernels: &'static Kernels) -> Context {
        let conv = match &config.inkling {
            // Inkling keeps the inputs of four convolutions in every slot.
            Some(inkling) => ConvState::new(
                &vec![true; inkling.slots(config.n_layer)],
                inkling.conv_taps,
                inkling.conv_channels(config.n_embd, config.max_kv_dim()),
            ),
            None => {
                let blocks: Vec<bool> = config
                    .layers
                    .iter()
                    .map(|layer| layer.mixer == Mixer::ShortConv)
                    .collect();
                ConvState::new(&blocks, config.conv_kernel, config.n_embd)
            }
        };
        Context {
            kv: KvCache::new(&cache_shapes(config), cache, kernels)
                .with_windows(cache_windows(config)),
            conv,
            recurrent: RecurrentState::new(&recurrent::state_sizes(config)),
            tokens: Vec::new(),
            anchor: None,
            prompting: false,
        }
    }

    /// Whether block `index` keeps something for later tokens.
    pub fn keeps(config: &Config, index: usize) -> bool {
        let layer = &config.layers[index];
        match layer.mixer {
            Mixer::Attention => layer.owns_kv() || layer.beside.is_some(),
            Mixer::None => false,
            Mixer::ShortConv | Mixer::Mamba(_) | Mixer::DeltaNet(_) => true,
            Mixer::Rwkv6 | Mixer::Rwkv7 => true,
        }
    }

    /// Counts `tokens` in, once every block has kept its part of them.
    pub fn advance(&mut self, tokens: &[u32]) {
        self.tokens.extend_from_slice(tokens);
        let end = self.tokens.len();
        self.kv.set_len(end);
        self.conv.advance(end);
        self.recurrent.advance(end);
    }

    /// Bytes of memory held.
    pub fn bytes(&self) -> usize {
        self.kv.allocated_bytes() + self.conv.bytes() + self.recurrent.bytes()
    }

    /// The first `len` tokens' part of the key/value cache, sharing memory
    /// with it. `None` for models that keep anything else.
    pub fn start(&self, config: &Config, len: usize) -> Option<KvCache> {
        let attends = |layer: &LayerSpec| {
            matches!(layer.mixer, Mixer::Attention | Mixer::None) && layer.beside.is_none()
        };
        if config.inkling.is_some() || !config.layers.iter().all(attends) {
            return None;
        }
        self.kv.start(len)
    }

    /// Goes on from `tokens`, which a cache holds.
    pub fn go_on(&mut self, tokens: &[u32], kv: KvCache) {
        self.reset();
        self.kv = kv;
        self.tokens = tokens.to_vec();
        self.conv.advance(tokens.len());
        self.recurrent.advance(tokens.len());
    }

    /// Says that a prompt is read next.
    pub fn start_prompt(&mut self) {
        self.prompting = true;
    }

    /// Says that an answer starts here.
    pub fn start_answer(&mut self) {
        self.prompting = false;
        self.anchor = Some(self.tokens.len());
        self.release();
    }

    /// Frees what the cache no longer needs for cut-backs.
    pub fn release(&mut self) {
        // While a prompt is read, the anchor is wherever it has got to.
        match (self.prompting, self.anchor) {
            (true, _) => self.kv.release(self.kv.len()),
            (false, Some(anchor)) => self.kv.release(anchor),
            (false, None) => {}
        }
    }

    /// Cuts the context back to `len` tokens or, where a state cannot go
    /// there, to fewer. Returns the tokens up to `len` that must be read
    /// again.
    pub fn truncate(&mut self, len: usize) -> Vec<u32> {
        // Both kinds of state must stand at the same position. Each one
        // stays where it is when asked for its own position, so this ends.
        let mut resume = len;
        loop {
            let held = self.kv.rewind(resume);
            let next = self.recurrent.rewind(self.conv.rewind(held));
            if next == resume {
                break;
            }
            resume = next;
        }
        self.kv.truncate(resume);
        if self.anchor.is_some_and(|anchor| resume < anchor) {
            self.anchor = None;
        }
        let again = self.tokens[resume..len].to_vec();
        self.tokens.truncate(resume);
        again
    }

    /// Removes tokens `keep..keep + discard` and moves the later ones down,
    /// rotating their keys back. Returns the tokens to read from the start
    /// instead, when the state cannot be moved.
    pub fn shift(
        &mut self,
        model: &Model,
        rope: &RopeTables,
        keep: usize,
        discard: usize,
    ) -> Option<Vec<u32>> {
        let len = self.tokens.len();
        let keep = keep.min(len);
        let discard = discard.min(len.saturating_sub(keep + self.conv.rows()));
        if discard == 0 {
            return None;
        }
        let config = model.config();
        let back = rope.back(discard);
        // Learned positions are part of what the cache holds, and cannot be
        // moved.
        let movable = !config.learned_positions;
        let moved = movable
            && self.kv.shift(keep, discard, |layer, key| {
                // Inkling's loop has more cache slots than layers, and none
                // of them rotates.
                let dims = config.layers.get(layer).map_or(0, |spec| spec.rope_dims);
                if dims == 0 {
                    return;
                }
                // A norm after rotation has gains of its own, which come off
                // for the rotation.
                let gains = match &model.weights().layers[layer].mixer {
                    MixerWeights::Attention(w) if config.norm_after_rotation => w.k_norm.as_deref(),
                    _ => None,
                };
                for (value, gain) in key.iter_mut().zip(gains.unwrap_or_default()) {
                    *value /= gain;
                }
                rotate(&mut key[..dims], &back[rope.kind(layer)], config.rope);
                for (value, gain) in key.iter_mut().zip(gains.unwrap_or_default()) {
                    *value *= gain;
                }
            });
        if !moved {
            // A layer that attends over a window no longer holds what it
            // would need.
            let mut rest = self.tokens[..keep].to_vec();
            rest.extend_from_slice(&self.tokens[keep + discard..]);
            return Some(rest);
        }
        // The anchor moves down with the tokens that follow the gap.
        self.anchor = self.anchor.map(|anchor| match anchor {
            anchor if anchor >= keep + discard => anchor - discard,
            anchor => anchor.min(keep),
        });
        self.conv.shift(keep, discard);
        self.recurrent.shift(keep, discard);
        self.tokens.drain(keep..keep + discard);
        None
    }

    /// Empties the context without reading anything again, whatever state it
    /// is in.
    pub fn reset(&mut self) {
        self.kv.clear();
        self.conv.rewind(0);
        self.recurrent.rewind(0);
        self.tokens.clear();
        self.anchor = None;
        self.prompting = false;
    }

    /// Writes the states.
    pub fn save_states(&self, out: &mut Writer<'_>) -> Result<()> {
        self.kv.save_to(out)?;
        self.conv.save_to(out)?;
        self.recurrent.save_to(out)
    }

    /// Reads what [`save_states`](Self::save_states) wrote for `tokens` into
    /// an empty context.
    pub fn restore_states(&mut self, tokens: Vec<u32>, input: &mut Reader<'_>) -> Result<()> {
        self.kv.restore_from(tokens.len(), input)?;
        self.conv.restore_from(tokens.len(), input)?;
        self.recurrent.restore_from(tokens.len(), input)?;
        self.tokens = tokens;
        Ok(())
    }
}
