//! What a model keeps of one conversation.
//!
//! The tokens, the key/value cache, and the states of convolutions and
//! recurrent blocks. They belong together: each stands at the same position,
//! and cutting back or shifting one means doing it to all.

use super::Model;
use super::adapter::Applied;
use super::config::{Config, LayerSpec, Mixer};
use super::conv::ConvState;
use super::cross::Encoded;
use super::device::Devices;
use super::forward::{CCA_ROWS, cca_kept};
use super::given::Given;
use super::kv::{CacheType, KvCache};
use super::media::{Placed, Prompt, Span, axes};
use super::recurrent::{self, RecurrentState};
use super::rope::{RopeTables, rotate};
use super::state::{Reader, Writer};
use super::weights::MixerWeights;
use crate::error::Result;
use crate::kernels::Kernels;

use std::ops::Range;
use std::sync::Arc;

/// One conversation's state.
pub(super) struct Context {
    pub kv: KvCache,
    pub conv: ConvState,
    /// The states of recurrent blocks (Mamba, RWKV).
    pub recurrent: RecurrentState,
    /// What the encoder made, in a model whose decoder attends to that (T5).
    pub encoded: Option<Box<Encoded>>,
    /// What it gives to a draft model that reads hidden states.
    pub given: Option<Box<Given>>,
    /// The tokens in the context, in order. Rows of media have the numbers
    /// that stand for them (`media.rs`).
    pub tokens: Vec<u32>,
    /// The media in the context, in order. Their rows are kept, so that
    /// they can be read again where a state has to be rebuilt.
    pub media: Vec<Span>,
    /// The scales that the model's adapters have at each place, those in the
    /// context and those to come.
    pub applied: Applied,
    /// Positions that get more attention than the model gives them by itself.
    pub lean: Option<Lean>,
    /// Where the context may be cut back to without reading tokens again,
    /// for models that free parts of their cache: positions from here on.
    /// Absent until an answer is started, and then nothing is freed.
    anchor: Option<usize>,
    /// Set while a prompt is read, when its positions are not yet an anchor.
    prompting: bool,
    /// The start that was read in whole batches.
    pub whole: Whole,
}

/// The start of a context that was read in whole batches of tokens, one after
/// the other from the first.
///
/// The last digits of what a token leaves depend on the size of the batch it
/// was in. Every prompt that begins with these tokens is read in the same
/// batches. So they are what it would have made of them, to the last bit.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Whole {
    pub tokens: usize,
    /// The size of the batches. Zero before there was one.
    pub batch: usize,
}

impl Whole {
    /// How many of the first `len` tokens are in whole batches.
    pub fn within(self, len: usize) -> usize {
        match self.batch {
            0 => 0,
            batch => self.tokens.min(len) / batch * batch,
        }
    }

    /// Takes note that the `batch` tokens from `from` on were read together, as
    /// many as go into a batch.
    pub fn read(&mut self, from: usize, batch: usize) {
        if from == 0 || (from == self.tokens && batch == self.batch) {
            *self = Whole {
                tokens: from + batch,
                batch,
            };
        }
    }

    /// Forgets what was after the first `len` tokens.
    pub fn truncate(&mut self, len: usize) {
        self.tokens = self.within(len);
    }
}

/// Positions of a context, and what is added to each score that attention
/// gives one of them, once it is scaled. Reverb leans on the voice it speaks
/// in this way.
#[derive(Clone, Debug)]
pub(super) struct Lean {
    pub positions: Range<usize>,
    pub bias: f32,
}

impl Lean {
    /// Adds to `scores`, which are those of the positions from `first` on.
    pub fn add(&self, first: usize, scores: &mut [f32]) {
        let at = |position: usize| position.clamp(first, first + scores.len()) - first;
        let (start, end) = (at(self.positions.start), at(self.positions.end));
        let leaned = scores.get_mut(start..end).into_iter().flatten();
        leaned.for_each(|score| *score += self.bias);
    }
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
    let layers = (0..config.n_layer).map(|owner| {
        let readers = config.layers.iter().enumerate().filter(|(index, layer)| {
            layer.kv_source == Some(owner) || (*index == owner && layer.owns_kv())
        });
        let widths: Vec<usize> = readers.map(|(_, layer)| layer.window).collect();
        match widths.contains(&0) {
            true => 0,
            false => widths.into_iter().max().unwrap_or(0),
        }
    });
    layers.chain(config.slots.iter().map(|_| 0)).collect()
}

/// Key/value heads, key width and value width of each cached layer, in a
/// context of `n_ctx` tokens. Layers that read another layer's cache have none
/// of their own. Latent attention and DeepSeek V4's keep keys only, and read
/// values out of them. Indexers that have nothing to do keep nothing.
fn cache_shapes(config: &Config, n_ctx: usize) -> Vec<(usize, usize, usize)> {
    let indexes = config.indexer_for(n_ctx).is_some();
    match &config.inkling {
        // Each pass of Inkling's loop has cache slots of its own.
        Some(inkling) => (0..inkling.slots(config.n_layer))
            .map(|slot| {
                let layer = &config.layers[inkling.layer_of_slot(config.n_layer, slot)];
                (layer.n_head_kv, layer.head_dim, layer.value_width())
            })
            .collect(),
        None => config
            .layers
            .iter()
            .map(|layer| {
                if layer.owns_kv() {
                    let shared = layer.mla.is_some() || config.compress.is_some();
                    let values = if shared { 0 } else { layer.value_width() };
                    (layer.n_head_kv, layer.head_dim, values)
                } else {
                    (0, 0, 0)
                }
            })
            .chain(config.slots.iter().map(|slot| match slot.index_of {
                Some(_) if !indexes => (0, 0, 0),
                _ => (1, slot.width, 0),
            }))
            .collect(),
    }
}

/// The positions that a row of each cached layer stands for.
fn cache_ratios(config: &Config) -> impl Iterator<Item = usize> {
    let layers = std::iter::repeat_n(1, config.n_layer);
    layers.chain(config.slots.iter().map(|slot| slot.ratio))
}

impl Context {
    /// An empty conversation of up to `n_ctx` tokens with `model`.
    pub fn new(
        model: &Model,
        cache: CacheType,
        n_ctx: usize,
        kernels: &'static Kernels,
        devices: Option<&Devices>,
    ) -> Context {
        let config = model.config();
        // Adapters that tokens turn on wait for those of a prompt.
        let adapters = model.adapters();
        let applied = adapters.over(&[], adapters.scales());
        let slots = config.slots.iter().zip(config.n_layer..);
        let index_slots = slots.filter(|(slot, _)| slot.index_of.is_some());
        let index_slots = index_slots.map(|(_, number)| number);
        // Layers that run on a GPU keep what they keep there.
        let here = devices.map_or(config.n_layer, Devices::first_layer);
        let conv = match &config.inkling {
            // Inkling keeps the inputs of four convolutions in every slot.
            Some(inkling) => ConvState::new(
                &vec![true; inkling.slots(config.n_layer)],
                inkling.conv_taps,
                inkling.conv_channels(config.n_embd, config.max_kv_dim()),
            ),
            // ZAYA1 keeps the projections of two positions. All of its layers
            // have the same shape.
            None if config.cca => ConvState::new(
                &vec![true; config.n_layer],
                CCA_ROWS + 1,
                cca_kept(&config.layers[0]),
            ),
            None => {
                let blocks: Vec<bool> = config.layers.iter().map(LayerSpec::convolves).collect();
                ConvState::split(&blocks, config.conv_kernel, config.n_embd, here)
            }
        };
        let mut shapes = cache_shapes(config, n_ctx);
        if devices.is_some() {
            shapes[here..].fill((0, 0, 0));
        }
        // A layer that reads another one's keys needs them to stay.
        let shared = config.layers.iter().any(|layer| layer.kv_source.is_some());
        let kv = match config.causal || shared || config.draft.is_some() {
            true => KvCache::new(&shapes, cache, kernels),
            false => KvCache::for_one_batch(&shapes, cache, kernels),
        };
        let mut kv = kv
            .with_windows(cache_windows(config))
            .with_ratios(cache_ratios(config))
            .with_indexers(index_slots);
        kv.devices = devices.map_or(Vec::new(), Devices::new_caches);
        Context {
            kv,
            conv,
            recurrent: RecurrentState::new(&recurrent::state_sizes(config), here),
            encoded: model.weights().extras.cross.as_ref().map(|cross| {
                Box::new(Encoded {
                    tokens: Vec::new(),
                    kv: KvCache::new(&cross.shapes(), cache, kernels),
                    scales: Arc::clone(applied.at(0)),
                })
            }),
            given: None,
            tokens: Vec::new(),
            media: Vec::new(),
            applied,
            lean: None,
            anchor: None,
            prompting: false,
            whole: Whole::default(),
        }
    }

    /// How many fewer rotary positions the context takes than places:
    /// images take fewer in models that place their rows on a grid.
    pub fn lag(&self) -> usize {
        self.media.iter().map(Span::lag).sum()
    }

    /// How many of the first `len` tokens are what every prompt that begins
    /// with them would leave, to the last bit, if the next batch goes on up to
    /// `end` at most: those that were read in whole batches from the start,
    /// unless what followed has changed how they are kept.
    pub fn whole(&self, len: usize, end: usize) -> usize {
        let mut whole = self.whole.within(len);
        while !self.kv.is_as_left(whole, end.min(whole + self.whole.batch)) {
            whole = self.whole.within(whole - 1);
        }
        whole
    }

    /// The rotary position of place `index` as M-RoPE's four numbers.
    pub fn axes_of(&self, index: usize) -> [u32; 4] {
        axes(&self.media, index..index + 1)[0]
    }

    /// `len`, or the start of the media whose rows it falls among. A context
    /// is never cut inside media.
    pub fn floor(&self, len: usize) -> usize {
        let inside = self
            .media
            .iter()
            .find(|span| span.start < len && len < span.end());
        inside.map_or(len, |span| span.start)
    }

    /// Places `range` of the context as a prompt, to be read again: the
    /// tokens and the media among them, which `range` must not cut.
    pub fn prompt_of(&self, range: Range<usize>) -> Prompt {
        let mut prompt = Prompt::default();
        let mut at = range.start;
        for span in &self.media {
            if span.start >= range.start && span.end() <= range.end {
                prompt.push_tokens(&self.tokens[at..span.start]);
                prompt.push_media(std::sync::Arc::clone(&span.media));
                at = span.end();
            }
        }
        prompt.push_tokens(&self.tokens[at..range.end]);
        prompt
    }

    /// Whether block `index` keeps something for later tokens.
    pub fn keeps(config: &Config, index: usize) -> bool {
        let layer = &config.layers[index];
        match layer.mixer {
            Mixer::Attention => {
                layer.owns_kv() || layer.beside.is_some() || layer.own_index(index).is_some()
            }
            Mixer::Linear | Mixer::None => false,
            Mixer::ShortConv | Mixer::Mamba(_) | Mixer::DeltaNet(_) => true,
            Mixer::Lightning(_) => true,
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
        let encoded = self.encoded.as_ref();
        let encoded = encoded.map_or(0, |encoded| encoded.kv.allocated_bytes());
        self.kv.allocated_bytes() + self.conv.bytes() + self.recurrent.bytes() + encoded
    }

    /// The first `len` tokens' part of the key/value cache, sharing memory
    /// with it. `None` for models that keep anything else.
    pub fn start(&self, config: &Config, len: usize) -> Option<KvCache> {
        let attends = |layer: &LayerSpec| {
            matches!(layer.mixer, Mixer::Attention | Mixer::Linear | Mixer::None)
                && layer.beside.is_none()
        };
        if config.inkling.is_some()
            || config.cross.is_some()
            || config.cca
            || !config.layers.iter().all(attends)
            || !self.recurrent.is_empty()
        {
            return None;
        }
        self.kv.start(len)
    }

    /// Goes on from `tokens`, which a cache holds, with the media among them.
    pub fn go_on(&mut self, tokens: &[u32], kv: KvCache, media: &[Span]) {
        self.reset();
        self.kv = kv;
        self.tokens = tokens.to_vec();
        let within = media.iter().filter(|span| span.end() <= tokens.len());
        self.media = within.cloned().collect();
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
    /// there, to fewer. Returns what up to `len` must be read again: tokens,
    /// and media among them. `len` must not cut media. Adapters go on from
    /// there with the scales they had at the end.
    pub fn truncate(&mut self, len: usize) -> Prompt {
        self.applied.cut(len);
        // Both kinds of state must stand at the same position. Each one
        // stays where it is when asked for its own position, so this ends.
        // Nor do they stop inside media, which is read again whole.
        let mut resume = len;
        loop {
            let held = self.kv.rewind(resume);
            let held = self.conv.rewind(held);
            let next = self.rewind_recurrent(held);
            let next = self.floor(next);
            if next == resume {
                break;
            }
            resume = next;
        }
        self.kv.truncate(resume);
        if let Some(given) = &mut self.given {
            given.truncate(resume);
        }
        if self.anchor.is_some_and(|anchor| resume < anchor) {
            self.anchor = None;
        }
        let again = self.prompt_of(resume..len);
        self.tokens.truncate(resume);
        // What is read next may be written into a packed chunk.
        self.whole.truncate(self.whole(resume, usize::MAX));
        self.media.retain(|span| span.end() <= resume);
        again
    }

    /// Cuts the recurrent states back to `len` positions, or fewer, here and
    /// on the GPUs alike. Returns where they stand now.
    fn rewind_recurrent(&mut self, len: usize) -> usize {
        let before = self.recurrent.len();
        let at = self.recurrent.rewind(len);
        if at != before && !self.recurrent.is_empty() {
            // The saved states that are left are those the GPUs keep, and
            // the last one is the state now, or there is none and it is
            // empty.
            let kept = self.recurrent.saved_count();
            for device in &mut self.kv.devices {
                // A GPU that stopped working fails the next pass as well.
                if let Err(error) = device.rewind_states(kept) {
                    panic!("{error}");
                }
            }
        }
        at
    }

    /// Keeps a copy of the recurrent states, for a later cut back to here.
    /// The session calls this before the last token of each prompt.
    pub fn save_recurrent(&mut self) {
        if self.recurrent.save() {
            for device in &mut self.kv.devices {
                if let Err(error) = device.save_states() {
                    panic!("{error}");
                }
            }
        }
    }

    /// Removes tokens `keep..keep + discard` and moves the later ones down,
    /// rotating their keys back. Media that the cut goes through goes with
    /// it. Returns what to read from the start instead, when the state
    /// cannot be moved.
    pub fn shift(
        &mut self,
        model: &Model,
        rope: &RopeTables,
        keep: usize,
        discard: usize,
    ) -> Option<Prompt> {
        let len = self.tokens.len();
        let keep = self.floor(keep.min(len));
        let end = keep + discard.min(len.saturating_sub(keep + self.conv.rows()));
        let end = match self
            .media
            .iter()
            .find(|span| span.start < end && end < span.end())
        {
            Some(span) if span.end() + self.conv.rows() <= len => span.end(),
            Some(span) => span.start.max(keep),
            None => end,
        };
        let discard = end - keep;
        if discard == 0 {
            return None;
        }
        self.applied.shift(keep, discard);
        self.whole.truncate(keep);
        // The rows after the gap move back by as many rotary positions as the
        // gap takes, which is fewer than its places where it holds images.
        let gone = self
            .media
            .iter()
            .filter(|span| span.start >= keep && span.end() <= end);
        let delta = discard - gone.map(Span::lag).sum::<usize>();
        let config = model.config();
        let back = rope.back(delta);
        // Learned positions are part of what the cache holds, and cannot be
        // moved. DeepSeek V4's rows hold values that are rotated, beside
        // ones that are made of them.
        let movable = !config.learned_positions && config.compress.is_none();
        let moved = movable
            && self.kv.shift(keep, discard, |layer, key| {
                // The keys of indexers come after the layers'. Inkling's loop
                // has more cache slots than layers as well, and none of them
                // rotates.
                let extra = layer.checked_sub(config.n_layer);
                let extra = extra.and_then(|extra| config.slots.get(extra));
                if let (Some(slot), Some(indexer)) = (extra, &config.indexer) {
                    if let Some(layer) = slot.index_of {
                        let rotary = indexer.rotary(&config.layers[layer]);
                        rotate(&mut key[rotary], &back[rope.kind(layer)], indexer.rope);
                    }
                    return;
                }
                let dims = config.layers.get(layer).map_or(0, |spec| spec.rope_dims);
                if dims == 0 {
                    return;
                }
                // A norm after rotation has gains of its own, which come off
                // for the rotation.
                let norm = match &model.weights().layers[layer].mixer {
                    MixerWeights::Attention(w) if config.norm_after_rotation => w.k_norm.as_ref(),
                    _ => None,
                };
                let gains = norm.map_or(&[][..], |norm| &norm.gain);
                for (value, gain) in key.iter_mut().zip(gains) {
                    *value /= gain;
                }
                rotate(&mut key[..dims], &back[rope.kind(layer)], config.rope);
                for (value, gain) in key.iter_mut().zip(gains) {
                    *value *= gain;
                }
            });
        if !moved {
            // A layer that attends over a window no longer holds what it
            // would need.
            let mut rest = self.prompt_of(0..keep);
            rest.append(&self.prompt_of(keep + discard..len));
            return Some(rest);
        }
        // The anchor moves down with the tokens that follow the gap.
        self.anchor = self.anchor.map(|anchor| match anchor {
            anchor if anchor >= keep + discard => anchor - discard,
            anchor => anchor.min(keep),
        });
        self.conv.shift(keep, discard);
        self.recurrent.shift(keep, discard);
        if let Some(given) = &mut self.given {
            given.shift(keep + discard, discard);
        }
        self.tokens.drain(keep..keep + discard);
        self.media
            .retain(|span| span.end() <= keep || span.start >= keep + discard);
        for span in &mut self.media {
            if span.start >= keep + discard {
                span.start -= discard;
            }
        }
        None
    }

    /// Keeps the media of `prompt` in the place of its own where that is the same.
    /// One that came from a file is another copy, and whoever made the prompt's
    /// finds it for as long as somebody has it.
    pub fn share_media(&mut self, prompt: &Prompt) {
        for span in &mut self.media {
            let is_same = |placed: &&Placed| {
                placed.start == span.start && placed.media.id() == span.media.id()
            };
            if let Some(placed) = prompt.media().iter().find(is_same) {
                span.media = Arc::clone(&placed.media);
            }
        }
    }

    /// Empties the context without reading anything again, whatever state it
    /// is in.
    pub fn reset(&mut self) {
        self.applied.cut(0);
        self.kv.clear();
        self.conv.rewind(0);
        self.rewind_recurrent(0);
        if let Some(encoded) = &mut self.encoded {
            encoded.clear();
        }
        if let Some(given) = &mut self.given {
            given.truncate(0);
        }
        self.tokens.clear();
        self.media.clear();
        self.anchor = None;
        self.prompting = false;
        self.whole = Whole::default();
    }

    /// Writes the states. Those of the layers on GPUs come from there, in
    /// the places a session without GPUs writes them.
    ///
    /// With `since`, what whoever has the first `since` positions lacks: the
    /// keys and values of the others, and the states of blocks that have one,
    /// without the copies for going back.
    pub fn save_states(&self, since: Option<usize>, out: &mut Writer<'_>) -> Result<()> {
        self.kv.save_to(since.unwrap_or(0), out)?;
        let devices = &self.kv.devices;
        let copies = since.is_none();
        self.conv.save_to(copies, out, &mut |_, out| {
            devices.iter().try_for_each(|device| device.save_rings(out))
        })?;
        self.recurrent.save_to(copies, out, &mut |copy, out| {
            let mut devices = devices.iter();
            devices.try_for_each(|device| device.save_recurrent(copy, out))
        })?;
        match &self.encoded {
            Some(encoded) => encoded.save_to(out),
            None => Ok(()),
        }
    }

    /// Reads what [`save_states`](Self::save_states) wrote for `tokens` into a
    /// context of `n_ctx` tokens of a vocabulary of `n_vocab`. It is empty, or
    /// has the tokens that the part was written for.
    pub fn restore_states(
        &mut self,
        tokens: Vec<u32>,
        (n_ctx, n_vocab): (usize, usize),
        input: &mut Reader<'_>,
    ) -> Result<()> {
        let len = tokens.len();
        let Context {
            kv,
            conv,
            recurrent,
            ..
        } = self;
        kv.restore_from(len, input)?;
        conv.restore_from(len, input, &mut |_, input| {
            let mut devices = kv.devices.iter_mut();
            devices.try_for_each(|device| device.restore_rings(input))
        })?;
        recurrent.restore_from(len, input, &mut |copy, input| {
            let mut devices = kv.devices.iter_mut();
            devices.try_for_each(|device| device.restore_recurrent(copy, input))
        })?;
        if let Some(encoded) = &mut self.encoded {
            encoded.restore_from(n_ctx, n_vocab, input)?;
        }
        self.tokens = tokens;
        Ok(())
    }
}
