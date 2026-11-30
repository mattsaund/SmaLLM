//! A loaded model and the sessions that run it.
//!
//! | File               | Role                                                     |
//! |--------------------|----------------------------------------------------------|
//! | `config.rs`        | Hyperparameters, and the switches between architectures. |
//! | `weights.rs`       | Finds each tensor in the file and checks its shape.      |
//! | `adapter.rs`       | LoRA adapters and control vectors.                       |
//! | `session.rs`       | A conversation: what it reads, and what comes out.       |
//! | `shared.rs`        | What several conversations share, and whose turn it is.  |
//! | `context.rs`       | What a conversation's earlier tokens left behind.        |
//! | `kv.rs`            | The key/value cache, grown in chunks.                    |
//! | `conv.rs`          | The state of short convolution blocks, with rollback.    |
//! | `recurrent.rs`     | The state of recurrent blocks, with a saved copy.        |
//! | `state.rs`         | Contexts saved to files and read back.                   |
//! | `forward.rs`       | The forward pass. `forward/` has its less usual parts.   |
//! | `matmul.rs`        | The parallel matrix multiply.                            |
//! | `rwkv.rs`          | RWKV blocks: time and channel mixing with a state.       |
//! | `inkling.rs`       | What only the Inkling models have.                       |
//! | `encoder.rs`       | Encoder models, for embeddings and reranking.            |
//! | `embed.rs`         | Embeddings, from encoders and decoders.                  |
//! | `rope.rs`          | The tables of rotary positions.                          |
//! | `profile.rs`       | Where the time goes.                                     |

mod adapter;
mod config;
mod context;
mod conv;
mod embed;
mod encoder;
mod forward;
mod inkling;
mod kv;
mod matmul;
mod profile;
mod recurrent;
mod rope;
mod rwkv;
mod session;
mod shared;
mod state;
mod weights;

#[cfg(test)]
mod tests;

use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use crate::chat::Format;
use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::grammar::TokenBytes;
use crate::tokenizer::Tokenizer;

pub use adapter::Adapters;
pub use config::{
    ARCHITECTURES, Activation, Config, DeltaNet, Gating, Inkling, LayerSpec, Loop, Mixer, Mla,
    Rope, Routing, Rwkv, Ssm, Temperature, Yarn,
};
pub use embed::{Embedder, Pooling, normalize};
pub use encoder::ENCODERS;
pub use kv::CacheType;
pub use profile::{Phase, Profile};
pub use session::{Session, SessionConfig, Start};
pub use weights::{
    Absorb, Altup, AltupLayer, AttentionWeights, ChannelMix, ConvWeights, DeltaGates, DeltaWeights,
    Dense, ExpertMatrix, Experts, FeedForward, Head, HeadMatrix, Layer, Linear, LowRank,
    MambaWeights, Matrix, MixerWeights, MlaWeights, Norm, PerLayerInputs, PerLayerWeights, TimeMix,
    TimeMix6, TimeMix7, TimeMixVersion, Weights,
};

/// A model file, opened and ready to run.
///
/// Loading reads only the metadata. The weights stay in the file mapping and
/// are paged in by the operating system as they are used, so a model can be
/// shared between sessions and processes at no extra memory cost.
pub struct Model {
    file: Gguf,
    config: Config,
    weights: Weights,
    /// The weights of an encoder model, which [`Embedder`] runs. `None`
    /// for the decoders that [`Session`] runs.
    encoder: Option<encoder::Encoder>,
    tokenizer: Tokenizer,
    /// The vocabulary as grammars follow it, once one was asked for.
    token_bytes: OnceLock<Arc<TokenBytes>>,
    /// What LoRA adapters and control vectors add.
    adapters: Adapters,
}

impl Model {
    /// Opens the model file at `path`.
    pub fn load(path: impl AsRef<Path>) -> Result<Model> {
        Model::from_gguf(Gguf::open(path)?)
    }

    /// Opens a model file that is already in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Model> {
        Model::from_gguf(Gguf::from_bytes(bytes)?)
    }

    /// Builds a model from a parsed file.
    pub fn from_gguf(file: Gguf) -> Result<Model> {
        let tokenizer = Tokenizer::from_gguf(&file)?;
        let arch = file.get_str("general.architecture").unwrap_or("");
        if ENCODERS.contains(&arch) {
            let (config, encoder) = encoder::Encoder::bind(&file, arch, tokenizer.n_tokens())?;
            let weights = Weights::for_encoder(encoder.token_embd());
            return Ok(Model {
                file,
                config,
                weights,
                encoder: Some(encoder),
                tokenizer,
                token_bytes: OnceLock::new(),
                adapters: Adapters::default(),
            });
        }
        let mut config = Config::from_gguf(&file, tokenizer.n_tokens())?;
        let weights = Weights::bind(&file, &mut config)?;
        Ok(Model {
            file,
            config,
            weights,
            encoder: None,
            tokenizer,
            token_bytes: OnceLock::new(),
            adapters: Adapters::default(),
        })
    }

    /// Adds a LoRA adapter, a GGUF file made for this model, to what the
    /// weights do. `scale` is how much of it, 1 being as it was trained.
    /// Several adapters add up.
    pub fn load_adapter(&mut self, path: impl AsRef<Path>, scale: f32) -> Result<()> {
        self.adapters.load(&self.file, path.as_ref(), scale)
    }

    /// [`load_adapter`](Self::load_adapter) with a file that was parsed.
    pub fn adapt_from(&mut self, adapter: Gguf, scale: f32) -> Result<()> {
        self.adapters.add(&self.file, adapter, scale)
    }

    /// Adds a control vector, a GGUF file with a direction for each block, to
    /// what the blocks put out. `scale` is how much of it. Several add up.
    pub fn load_control_vector(&mut self, path: impl AsRef<Path>, scale: f32) -> Result<()> {
        self.steer_with(&Gguf::open(path)?, scale)
    }

    /// [`load_control_vector`](Self::load_control_vector) with a file that
    /// was parsed.
    pub fn steer_with(&mut self, file: &Gguf, scale: f32) -> Result<()> {
        // These models' blocks have other outputs than one row per token, or
        // run more than once.
        if self.is_encoder() || self.weights.altup.is_some() || self.weights.inkling.is_some() {
            return Err(Error::unsupported("control vectors for this model"));
        }
        let shape = (self.config.n_layer, self.config.n_embd);
        self.adapters.steer(shape, file, scale)
    }

    /// The LoRA adapters and control vectors in use.
    pub fn adapters(&self) -> &Adapters {
        &self.adapters
    }

    /// The model's shape and switches.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The model's weights, bound to their roles.
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// The encoder weights of an embedding or reranking model.
    pub fn encoder(&self) -> Option<&encoder::Encoder> {
        self.encoder.as_ref()
    }

    /// True for embedding and reranking models, which [`Embedder`] runs
    /// in the place of a [`Session`].
    pub fn is_encoder(&self) -> bool {
        self.encoder.is_some()
    }

    /// How an embedding or reranking model pools its output. `None` for a
    /// model that generates text.
    pub fn pooling(&self) -> Option<Pooling> {
        match &self.encoder {
            Some(encoder) => Some(encoder.pooling()),
            None => self.config.pooling,
        }
    }

    /// The model's tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// How a conversation with this model is written: with its own chat
    /// template, or the built-in format that is recognized as. `None` for a
    /// model without a chat template, or with one that is neither.
    pub fn chat_format(&self) -> Option<Format> {
        Format::of_template(self.chat_template()?, &self.tokenizer)
    }

    /// The vocabulary as grammars follow it. Made the first time, since it
    /// takes a few megabytes that most uses never need.
    pub fn token_bytes(&self) -> Arc<TokenBytes> {
        let made = || {
            let tokenizer = &self.tokenizer;
            let tokens = 0..tokenizer.n_tokens() as u32;
            let ends = tokens.clone();
            let ends = ends.filter(|&token| tokenizer.is_end(token)).collect();
            // A control token writes nothing.
            Arc::new(TokenBytes::collect(tokens, ends, |token, out| {
                tokenizer.append_piece(token, false, out);
            }))
        };
        Arc::clone(self.token_bytes.get_or_init(made))
    }

    /// The underlying file: metadata and the tensor table.
    pub fn gguf(&self) -> &Gguf {
        &self.file
    }

    /// Reads all the weights into memory and keeps them there, rather than
    /// reading them as they are first used. For machines whose storage is
    /// too slow to read them again after the system drops them. Fails when
    /// the file is larger than the process may lock (`ulimit -l`).
    pub fn lock_in_memory(&self) -> std::io::Result<()> {
        self.file.lock_in_memory()
    }

    /// The chat template stored in the file, in Jinja syntax.
    pub fn chat_template(&self) -> Option<&str> {
        self.file.get_str("tokenizer.chat_template")
    }

    /// Total number of weights in the file.
    pub fn n_params(&self) -> u64 {
        self.file
            .tensors()
            .iter()
            .map(|tensor| tensor.n_elements() as u64)
            .sum()
    }

    /// Size of the model in bytes, all its files together.
    pub fn file_size(&self) -> usize {
        self.file.mapping().files().iter().map(Range::len).sum()
    }
}
