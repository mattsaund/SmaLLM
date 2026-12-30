//! The layers of a model that run on GPUs.
//!
//! | File                | Role                                            |
//! |---------------------|-------------------------------------------------|
//! | `device/support.rs` | What of a model runs on a GPU at all.           |
//! | `device/plan.rs`    | Which layers go to which GPU.                   |
//! | `device/load.rs`    | Weights in device memory.                       |
//! | `device/bind.rs`    | The weights of layers, by what they are for.    |
//! | `device/cache.rs`   | The key/value cache there.                      |
//! | `device/states.rs`  | The states of recurrent blocks there.           |
//! | `device/record.rs`  | The layers as programs.                         |
//! | `device/mixers.rs`  | Convolutions and recurrent blocks as programs.  |
//! | `device/latent.rs`  | Latent attention as programs.                   |
//! | `device/streams.rs` | Gemma 3n's residual streams as programs.        |
//! | `device/runner.rs`  | Some layers on one GPU, and how they are run.   |
//!
//! The last layers of a model can run on one GPU or on several, one after
//! another, and the CPU runs those before them. What a layer reads goes
//! through the system's memory when it comes from elsewhere.

mod bind;
mod cache;
mod latent;
mod load;
mod mixers;
mod plan;
mod record;
mod runner;
mod states;
mod streams;
mod support;

use std::ops::Range;

use super::Model;
use super::config::Config;
use super::forward::{DEFAULT_BATCH_DEVICES, Part, Want};
use super::kv::CacheType;
use super::rope::RopeTables;
use super::session::SessionConfig;
use crate::error::{Error, Result};
use crate::gpu::{self, DeviceChoice, Feature};
pub use cache::DeviceCache;
pub use plan::Share;
use runner::{Goal, Input, Rows, Runner};

/// The GPUs that run the last layers of a model and its output, in the order
/// of their layers.
pub struct Devices {
    runners: Vec<Runner>,
    first_layer: usize,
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
        let batch = match config.batch {
            0 => DEFAULT_BATCH_DEVICES,
            chosen => chosen,
        };
        let planned = match config.cache {
            _ if devices.is_empty() => Ok(Vec::new()),
            CacheType::F16 if gpu::SUPPORTED => {
                plan::plan(model, &devices, config.gpu_layers, n_ctx, batch, rope)
            }
            _ => Err(Error::unsupported(
                "a cache of anything but 16-bit floats, on a GPU",
            )),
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

    /// Loads layers as planned, for batches of up to `batch` rows. Layers from
    /// `state_end` on keep nothing for later tokens. `None` for no layers.
    pub fn open(
        model: &Model,
        shares: &[Share],
        batch: usize,
        rope: &RopeTables,
        state_end: usize,
    ) -> Result<Option<Devices>> {
        let first_layer = shares.first().map(|share| share.layers.start);
        let Some(first_layer) = first_layer.filter(|_| gpu::SUPPORTED) else {
            return Ok(None);
        };
        let mut runners = Vec::with_capacity(shares.len());
        for share in shares {
            let layers = share.layers.clone();
            let runner = Runner::new(model, &share.info, layers, batch, rope, state_end)?;
            runners.push(runner);
        }
        // What was read of the file to copy it is not needed here any more.
        model.gguf().mapping().forget();
        Ok(Some(Devices {
            runners,
            first_layer,
        }))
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
        for (at, runner) in self.runners[..last].iter_mut().enumerate() {
            let mut rows = rows_of(parts, at);
            let input = match runner.embeds() && !given {
                true => Input::Tokens,
                false => Input::Rows(x),
            };
            runner.forward(&mut rows, (input, per_layer), rope, Goal::Through)?;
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
        runner.forward(&mut rows, (input, per_layer), rope, goal)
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
