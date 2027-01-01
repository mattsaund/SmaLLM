//! The layers of a model that run on GPUs.
//!
//! | File                 | Role                                           |
//! |----------------------|------------------------------------------------|
//! | `device/support.rs`  | What of a model runs on a GPU at all.          |
//! | `device/plan.rs`     | Which layers go to which GPU.                  |
//! | `device/load.rs`     | Weights in device memory.                      |
//! | `device/bind.rs`     | The weights of layers, by what they are for.   |
//! | `device/cache.rs`    | The key/value cache there.                     |
//! | `device/states.rs`   | The states of recurrent blocks there.          |
//! | `device/record.rs`   | The layers as programs.                        |
//! | `device/adapters.rs` | What LoRA adapters add to products there.      |
//! | `device/mixers.rs`   | Convolutions and recurrent blocks as programs. |
//! | `device/latent.rs`   | Latent attention as programs.                  |
//! | `device/streams.rs`  | Gemma 3n's residual streams as programs.       |
//! | `device/runner.rs`   | Some layers on one GPU, and how they are run.  |
//! | `device/blocks.rs`   | The blocks of an encoder of images or sounds.  |
//! | `device/conformer.rs` | What blocks of a Conformer have besides.      |
//! | `device/front.rs`    | The convolutions before those of sounds there. |
//! | `device/ends.rs`     | What follows some blocks of an encoder there.  |
//! | `device/maps.rs`     | Single maps of an encoder, for large products. |
//!
//! The last layers of a model can run on one GPU or on several, one after
//! another, and the CPU runs those before them. What a layer reads goes
//! through the system's memory when it comes from elsewhere.

mod adapters;
mod bind;
mod blocks;
mod cache;
mod conformer;
mod ends;
mod front;
mod latent;
mod load;
mod maps;
mod mixers;
mod plan;
mod record;
mod runner;
mod states;
mod streams;
mod support;

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use super::Model;
use super::config::Config;
use super::forward::{DEFAULT_BATCH_DEVICES, Part, Want};
use super::kv::CacheType;
use super::rope::RopeTables;
use super::session::SessionConfig;
use crate::error::{Error, Result};
use crate::gpu::{self, DeviceChoice, DeviceInfo, Feature};
pub(crate) use blocks::{
    BlockWeights, BlocksPass, BlocksShape, DeviceBlocks, Given, Scaled, Stages, Turns,
};
pub use cache::DeviceCache;
pub(crate) use conformer::{
    ConformerWeights, ConvolutionWeights, DistanceRows, Distances, HalfWeights, Sines,
};
pub(crate) use ends::{EndWeights, RowNorm};
pub(crate) use front::{FrontWeights, Halving};
pub(crate) use maps::{DeviceMaps, Opened};
pub use plan::Share;
use plan::Wanted;
use record::FEW;
pub(crate) use record::Limits;
use runner::{Goal, Input, Rows, Runner};

/// How many rows a batch of guesses may have without waiting for shaders.
///
/// A GPU has other shaders for each number of rows up to [`FEW`]. A driver takes up
/// to a second to compile a set of them the first time, and a guess wins a few
/// milliseconds. So an answer goes on with fewer guesses, or without, until they
/// are there.
pub struct Ready {
    /// Bit `n` stands for batches of `n` rows. One row can always run.
    there: AtomicU32,
    /// Rows that a batch would have had. Zero for none.
    wanted: AtomicUsize,
    /// The most rows that there can be shaders for.
    limit: AtomicUsize,
}

impl Ready {
    fn new() -> Ready {
        Ready {
            there: AtomicU32::new(1 << 1),
            wanted: AtomicUsize::new(0),
            limit: AtomicUsize::new(FEW),
        }
    }

    /// The most rows that a batch can have now, up to `rows`. What is missing for
    /// `rows` is made from the next batch on.
    pub fn most(&self, rows: usize) -> usize {
        let rows = rows.min(self.limit.load(Ordering::Relaxed));
        let there = self.there.load(Ordering::Relaxed);
        if there >> rows & 1 == 1 {
            return rows;
        }
        self.wanted.store(rows, Ordering::Relaxed);
        (there & ((1 << rows) - 1)).ilog2() as usize
    }

    /// The rows that something is missing for.
    fn wanted(&self) -> Option<usize> {
        let rows = self.wanted.load(Ordering::Relaxed);
        (rows > 0).then_some(rows)
    }

    /// Takes note of whether batches of `rows` rows can run now. After an error
    /// there are none of so many any more.
    fn settle(&self, rows: usize, ready: Result<bool>) {
        match ready {
            Ok(false) => return,
            Ok(true) => _ = self.there.fetch_or(1 << rows, Ordering::Relaxed),
            Err(_) => _ = self.limit.fetch_min(rows - 1, Ordering::Relaxed),
        }
        // Another number may be wanted by now.
        let relaxed = Ordering::Relaxed;
        let _ = self.wanted.compare_exchange(rows, 0, relaxed, relaxed);
    }
}

/// Devices that were chosen, with what is free of them now.
fn fresh(chosen: &[DeviceInfo]) -> Vec<DeviceInfo> {
    let mut now = gpu::devices();
    now.retain(|info| {
        let mut chosen = chosen.iter();
        chosen.any(|own| (own.backend, own.index) == (info.backend, info.index))
    });
    now
}

/// What a session with a context of `n_ctx` tokens asks of its GPUs.
fn wanted(config: &SessionConfig, n_ctx: usize) -> Wanted {
    Wanted {
        layers: config.gpu_layers,
        n_ctx,
        batch: match config.batch {
            0 => DEFAULT_BATCH_DEVICES,
            chosen => chosen,
        },
        cache: config.cache,
    }
}

/// The GPUs that run the last layers of a model and its output, in the order
/// of their layers.
pub struct Devices {
    runners: Vec<Runner>,
    first_layer: usize,
    ready: Arc<Ready>,
    /// The rows that shaders are being made for.
    making: Option<usize>,
}

impl Devices {
    /// Which layers the GPUs that a session asks for would run. None when it
    /// asks for none, and when none would fit.
    pub fn plan(
        model: &Model,
        config: &SessionConfig,
        n_ctx: usize,
        rope: &RopeTables,
    ) -> Result<Vec<Share>> {
        let devices = match &config.device {
            _ if config.gpu_layers == Some(0) => return Ok(Vec::new()),
            DeviceChoice::Cpu => return Ok(Vec::new()),
            DeviceChoice::Auto if !gpu::SUPPORTED => return Ok(Vec::new()),
            DeviceChoice::Devices(_) if !gpu::SUPPORTED => {
                return Err(Error::unsupported("a GPU, in a build without them"));
            }
            DeviceChoice::Auto => gpu::cards(),
            DeviceChoice::Devices(devices) => devices.clone(),
        };
        let planned = match devices.is_empty() {
            true => Ok(Vec::new()),
            false => plan::plan(model, &devices, wanted(config, n_ctx), rope),
        };
        match (&config.device, planned) {
            // What cannot run there runs on the CPU, unless it was asked for.
            (DeviceChoice::Auto, planned) => Ok(planned.unwrap_or_default()),
            (_, Ok(shares)) if shares.is_empty() => Err(Error::invalid(
                "no layer of the model fits into the GPU's free memory",
            )),
            (_, planned) => planned,
        }
    }

    /// Whether the GPUs that a session asks for have room for as many layers as they could
    /// run, with `margin` bytes more. `None` when they run none, whatever room there is.
    pub fn have_room(
        model: &Model,
        config: &SessionConfig,
        n_ctx: usize,
        rope: &RopeTables,
        margin: u64,
    ) -> Option<bool> {
        let devices = match &config.device {
            _ if config.gpu_layers == Some(0) || !gpu::SUPPORTED => return None,
            DeviceChoice::Cpu => return None,
            DeviceChoice::Auto => gpu::cards(),
            DeviceChoice::Devices(devices) => fresh(devices),
        };
        match devices.is_empty() {
            true => None,
            false => plan::has_room(model, &devices, wanted(config, n_ctx), rope, margin).ok(),
        }
    }

    /// Rows that the buffers of planned layers should have room for. A `batch` of the
    /// usual size has fewer, unless a size was asked for.
    pub fn most_rows(
        model: &Model,
        config: &SessionConfig,
        shares: &[Share],
        (n_ctx, batch): (usize, usize),
        rope: &RopeTables,
    ) -> usize {
        match config.batch == 0 && !config.steady {
            true => {
                let wanted = Wanted {
                    batch,
                    ..wanted(config, n_ctx)
                };
                plan::most_rows(model, shares, wanted, rope)
            }
            false => batch,
        }
    }

    /// Loads layers as planned, for batches of up to `most` rows where the devices have
    /// matrix units, and of up to `batch` elsewhere. Layers from `state_end` on keep
    /// nothing for later tokens, and the others keep keys and values as `cache` says.
    /// `None` for no layers.
    pub fn open(
        model: &Model,
        shares: &[Share],
        (batch, most): (usize, usize),
        rope: &RopeTables,
        state_end: usize,
        cache: CacheType,
    ) -> Result<Option<Devices>> {
        let first_layer = shares.first().map(|share| share.layers.start);
        let Some(first_layer) = first_layer.filter(|_| gpu::SUPPORTED) else {
            return Ok(None);
        };
        let mut runners = Vec::with_capacity(shares.len());
        for share in shares {
            let layers = share.layers.clone();
            let rows = (batch, most);
            let keeps = (state_end, cache);
            let runner = Runner::new(model, &share.info, layers, rows, rope, keeps)?;
            runners.push(runner);
        }
        // What was read of the file to copy it is not needed here any more.
        model.gguf().mapping().forget();
        Ok(Some(Devices {
            runners,
            first_layer,
            ready: Arc::new(Ready::new()),
            making: None,
        }))
    }

    /// What says how many rows a batch of guesses may have.
    pub fn ready(&self) -> Arc<Ready> {
        Arc::clone(&self.ready)
    }

    /// Has the shaders made that a batch of guesses would have needed, and says so
    /// once they are there.
    fn make_ready(&mut self) {
        // What was begun comes first, whatever is wanted by now.
        let Some(rows) = self.making.or_else(|| self.ready.wanted()) else {
            return;
        };
        let last = self.runners.len() - 1;
        // All of them are asked, so that each one begins.
        let each = self.runners.iter().enumerate();
        let ready = each.map(|(at, runner)| runner.is_ready(rows, at == last));
        let ready = ready.reduce(|one, other| Ok(one? & other?));
        let ready = ready.unwrap_or(Ok(true));
        self.making = matches!(ready, Ok(false)).then_some(rows);
        self.ready.settle(rows, ready);
    }

    /// The first layer that runs on a GPU. All that follow do.
    pub fn first_layer(&self) -> usize {
        self.first_layer
    }

    /// Whether the GPUs make the embeddings of tokens.
    pub fn embeds(&self) -> bool {
        self.runners[0].embeds()
    }

    /// Whether rows of floats may take the place of the embeddings of some
    /// tokens, as those of media do.
    pub fn takes_rows(&self) -> bool {
        let has = |runner: &Runner| gpu::has(runner.info(), Feature::Embeddings);
        self.runners.iter().all(has)
    }

    /// Whether they run the layers of `model` on the rows of media.
    pub fn read_media(&self, model: &Model) -> bool {
        let reads = |runner: &Runner| model.reads_media_on(runner.info());
        self.runners.iter().all(reads)
    }

    /// The most rows of a batch.
    pub fn rows(&self) -> usize {
        let rows = self.runners.iter().map(Runner::batch).min();
        rows.expect("layers that run there")
    }

    /// Bytes of device memory that the layers and their buffers take.
    pub fn bytes(&self) -> u64 {
        self.runners.iter().map(Runner::bytes).sum()
    }

    /// Where the layers run: the name of each GPU, and its layers.
    pub fn places(&self) -> Vec<(String, Range<usize>)> {
        let place = |runner: &Runner| (runner.info().name.clone(), runner.layers());
        self.runners.iter().map(place).collect()
    }

    /// Empty caches for a conversation, one for each GPU.
    pub fn new_caches(&self) -> Vec<DeviceCache> {
        self.runners.iter().map(Runner::new_cache).collect()
    }

    /// Runs the layers on a batch. `x` has what the first of them reads,
    /// unless the GPUs make the embeddings, which they do not when `given`:
    /// then rows of floats took the place of some, and the CPU made them
    /// all. In a model whose layers have inputs of their own, `per_layer` has
    /// what the CPU made of them: the inputs whole, or each row's own
    /// embeddings for them where the GPUs run the first layer.
    pub fn forward(
        &mut self,
        parts: &mut [Part<'_>],
        (x, given, per_layer): (&mut [f32], bool, &[f32]),
        rope: &RopeTables,
        want: Want<'_>,
    ) -> Result<()> {
        let last = self.runners.len() - 1;
        // All rows of a batch have adapters of the same scales.
        let scales = Arc::clone(parts[0].context.applied.at(parts[0].first_position));
        for (at, runner) in self.runners[..last].iter_mut().enumerate() {
            let mut rows = rows_of(parts, at);
            let input = match runner.embeds() && !given {
                true => Input::Tokens,
                false => Input::Rows(x),
            };
            let given = (input, per_layer, &*scales);
            runner.forward(&mut rows, given, rope, Goal::Through)?;
            runner.take_rows(x);
        }
        let runner = &mut self.runners[last];
        let embeds = runner.embeds() && !given;
        let count: usize = parts.iter().map(|part| part.tokens.len()).sum();
        let mut rows = rows_of(parts, last);
        let input = if embeds {
            Input::Tokens
        } else {
            Input::Rows(x)
        };
        let goal = match want {
            Want::State => Goal::State,
            Want::Last(out) => Goal::Logits(1, out),
            Want::Rows(out) => Goal::Logits(count, out),
            Want::Top(out) if runner.picks_top() => Goal::Top(count, out),
            Want::Top(out) => Goal::Logits(count, out),
            Want::Hidden(each) => Goal::Hidden(each),
            Want::Logits(each) => Goal::Each(None, each),
            Want::Some(rows, each) => Goal::Each(Some(rows), each),
        };
        runner.forward(&mut rows, (input, per_layer, &*scales), rope, goal)?;
        self.make_ready();
        Ok(())
    }
}

/// The rows of a batch, with the caches that conversations have on GPU `at`.
fn rows_of<'a>(parts: &'a mut [Part<'_>], at: usize) -> Vec<Rows<'a>> {
    let rows = parts.iter_mut().map(|part| Rows {
        cache: &mut part.context.kv.devices[at],
        first_position: part.first_position,
        tokens: part.tokens,
        embeddings: part.embeddings,
        together: part.together,
        texts: part.texts,
    });
    rows.collect()
}

/// What the CPU does to logits that a GPU has computed.
fn finish_logits(config: &Config, logits: &mut [f32]) {
    if let Some([scale, shift, temperature]) = config.logit_sigmoid {
        for logit in logits.iter_mut() {
            *logit = scale / (1.0 + (-(*logit + shift) / temperature).exp());
        }
    }
    if !config.masked_tokens.is_empty() {
        for row in logits.chunks_exact_mut(config.n_vocab) {
            row[config.masked_tokens.clone()].fill(f32::NEG_INFINITY);
        }
    }
}

#[cfg(test)]
mod tests;
