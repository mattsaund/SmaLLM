//! A loaded model and the sessions that run it.
//!
//! | File               | Role                                                     |
//! |--------------------|----------------------------------------------------------|
//! | `config.rs`        | Hyperparameters, and the switches between architectures. |
//! | `weights.rs`       | Finds each tensor in the file and checks its shape.      |
//! | `head_norm.rs`     | The norms of queries and keys.                           |
//! | `adapter.rs`       | LoRA adapters and control vectors.                       |
//! | `session.rs`       | A conversation: what it reads, and what comes out.       |
//! | `shared.rs`        | What several conversations share, and whose turn it is.  |
//! | `context.rs`       | What a conversation's earlier tokens left behind.        |
//! | `device.rs`        | The layers that run on a GPU. `device/` has its parts.   |
//! | `kv.rs`            | The key/value cache, grown in chunks.                    |
//! | `media.rs`         | Rows of images and sounds in the places of tokens.       |
//! | `conv.rs`          | The state of short convolution blocks, with rollback.    |
//! | `recurrent.rs`     | The state of recurrent blocks, with a saved copy.        |
//! | `state.rs`         | Contexts saved to files and read back.                   |
//! | `forward.rs`       | The forward pass. `forward/` has its less usual parts.   |
//! | `matmul.rs`        | The parallel matrix multiply.                            |
//! | `inputs.rs`        | What goes into each matrix, added up when asked for.     |
//! | `rwkv.rs`          | RWKV blocks: time and channel mixing with a state.       |
//! | `inkling.rs`       | What only the Inkling models have.                       |
//! | `hyper.rs`         | The weights of hyper-connections.                        |
//! | `blocks.rs`        | Those of indexers, and of rows for blocks of positions.  |
//! | `engram.rs`        | Those of Engram, a table of n-grams.                     |
//! | `metis.rs`         | What only Metis 16 has.                                  |
//! | `encoder.rs`       | Encoder models, for embeddings and reranking.            |
//! | `distance.rs`      | Attention scores that change with the distance.          |
//! | `cross.rs`         | Decoders that attend to an encoder: T5, Cohere's speech. |
//! | `embed.rs`         | Embeddings, from encoders and decoders.                  |
//! | `decide.rs`        | The heads of decision models.                            |
//! | `vocoder.rs`       | A vocoder: spectrogram frames from codes of sound.       |
//! | `draft.rs`         | Draft models, which guess for another model.             |
//! | `given.rs`         | The hidden states that one gives to its draft model.     |
//! | `rope.rs`          | The tables of rotary positions.                          |
//! | `pace.rs`          | How many threads generate the fastest, in which pieces.  |
//! | `profile.rs`       | Where the time goes.                                     |

mod adapter;
mod blocks;
mod config;
mod context;
mod conv;
mod cost;
mod cross;
mod decide;
mod device;
mod distance;
mod draft;
mod embed;
mod encoder;
mod engram;
mod forward;
mod given;
mod head_norm;
mod hyper;
mod inkling;
mod inputs;
mod kept;
mod kv;
mod matmul;
mod media;
mod metis;
mod pace;
mod profile;
mod recurrent;
mod rope;
mod rwkv;
mod session;
mod shared;
mod state;
mod vocoder;
mod weights;

#[cfg(test)]
pub(crate) mod plain;
#[cfg(test)]
mod tests;

use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use crate::chat::Format;
use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::gpu::{self, DeviceInfo, Feature};
use crate::grammar::{Grammar, TokenBytes};
use crate::tokenizer::Tokenizer;

pub use adapter::{Adapter, Adapters, Applied, Scales};
pub use config::{
    ARCHITECTURES, Activation, BlockRows, Candidates, Chunks, Compress, Config, Cross, CrossSource,
    Decay, Decision, DecisionFamily, DeltaKind, DeltaNet, Diffusion, Draft, DraftKind, Engram,
    EngramLayer, Gating, Hyper, Index, Indexer, Inkling, LayerSpec, Lightning, Loop, Merge, Mixer,
    Mixing, Mla, Passes, QkNorms, Rope, Routing, RowSlot, Rwkv, Scored, Ssm, Switch, Temperature,
    Yarn,
};
pub(crate) use cost::Cost;
pub use cross::{CrossStack, CrossWeights};
pub use decide::{Asked, DecisionHead, Labeled, Marked, Packed, QuestionKind};
pub(crate) use device::{
    BlockWeights, BlocksPass, BlocksShape, ConformerWeights, ConvolutionWeights, DeviceBlocks,
    DeviceMaps, DistanceRows, Distances, EndWeights, FrontWeights, Given, HalfWeights, Halving,
    Limits, Opened, RowNorm, Scaled, Sines, Stages, Turns,
};
pub use draft::{DraftWeights, Next, Pick, Place};
pub use embed::{Embedder, Pooling, normalize};
pub use encoder::ENCODERS;
pub(crate) use encoder::{Stack, StackShape};
pub use head_norm::HeadNorm;
pub(crate) use inputs::Sums;
pub use kept::{IsWhole, Keeping, Kept};
pub use kv::CacheType;
pub(crate) use matmul::{ActScratch, Engine, Target};
pub use media::{
    Canvas, Layout, Lead, MEDIA_BIT, Media, Placed, Prompt, hash_bytes, is_media, media_token,
};
pub use profile::{Phase, Profile};
pub use session::{Input, NO_TOKEN, Session, SessionConfig, Start, WHOLE_CONTEXT};
pub(crate) use shared::Batch;
pub use vocoder::Vocoder;
pub use weights::{
    Absorb, Altup, AltupLayer, AttentionWeights, CcaWeights, ChannelMix, ConvWeights, DeltaGates,
    DeltaInput, DeltaWeights, Dense, DepthRouter, ExpertMatrix, ExpertTable, Experts, Extras,
    Factor, Factored, FeedForward, Growth, Head, HeadMatrix, Join, Joins, Latent, Layer,
    LightningWeights, Linear, LowRank, MambaWeights, Matrix, MixerWeights, MlaWeights, Norm,
    PerLayerInputs, PerLayerWeights, SwitchedMap, Taps, TimeMix, TimeMix6, TimeMix7,
    TimeMixVersion, ValueExperts, Values, Weights,
};
pub(crate) use weights::{matrix, norm, optional_vector, stacked, vector};

/// The text sides of speech models, as named in `general.architecture`. What
/// they read or put out is made by an audio side, in a file of its own.
pub const SPEECH: [&str; 6] = [
    "qwen3tts",
    "moshi",
    "pockettts",
    "zonos3",
    "kokoro",
    "tiny-voca",
];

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
    pub fn from_gguf(mut file: Gguf) -> Result<Model> {
        config::own_names(&mut file);
        if file.get_str("general.architecture") == Some("clip") {
            return Err(Error::invalid(
                "this file holds the encoders of images or sounds of a model (an mmproj file). \
                 Give it with --mmproj beside the model it was made for",
            ));
        }
        if Vocoder::is_in(&file) {
            return Err(Error::invalid(
                "this is a vocoder, which makes spectrogram frames of codes. A Vocoder runs it, \
                 and so does smallm embed",
            ));
        }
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
        if Config::is_predictor(&file) {
            let refused = format!("the prediction block of '{arch}' models");
            let block = Model::of_predictor(&file, tokenizer.n_tokens(), tokenizer)?;
            return block.ok_or_else(|| Error::unsupported(refused));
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

    /// The blocks of `file` alone, shaped as `config` says: a model that
    /// reads rows and writes rows, without a vocabulary. A synthesizer may
    /// keep such blocks beside its language model, whose cache they read (see
    /// [`Session::beside`]). `file` has them under the names of a language
    /// model.
    pub(crate) fn of_blocks(file: Gguf, mut config: Config) -> Result<Model> {
        config.n_vocab = 0;
        let weights = Weights::bind(&file, &mut config)?;
        Ok(Model {
            file,
            config,
            weights,
            encoder: None,
            tokenizer: Tokenizer::none()?,
            token_bytes: OnceLock::new(),
            adapters: Adapters::default(),
        })
    }

    /// The block that this model's file may have for multi-token prediction,
    /// as a draft model for it.
    pub(crate) fn predictor(&self) -> Result<Option<Model>> {
        Model::of_predictor(&self.file, self.config.n_vocab, Tokenizer::none()?)
    }

    /// The block of `file` for multi-token prediction, as a draft model. It
    /// shares the file. The matrices of tokens are its target's unless it has
    /// its own, also where a file with the block alone has copies of them. An
    /// output matrix for a list of tokens is no copy. `None` without a block
    /// that this engine runs.
    fn of_predictor(file: &Gguf, n_vocab: usize, tokenizer: Tokenizer) -> Result<Option<Model>> {
        let Some((block, mut config)) = Config::of_predictor(file, n_vocab)? else {
            return Ok(None);
        };
        let block = format!("blk.{block}.");
        let has = |name: &str| file.tensor(name).is_some();
        let own_norm = has(&format!("{block}nextn.shared_head_norm.weight"));
        let own_scores = has(&format!("{block}nextn.shared_head_head.weight"));
        let listed = has("d2t") && !own_scores;
        let file = file.renamed(|name| {
            let own = match name.strip_prefix(&block) {
                Some("nextn.shared_head_norm.weight") => "output_norm.weight",
                Some("nextn.shared_head_head.weight") => "output.weight",
                Some("nextn.embed_tokens.weight") => "token_embd.weight",
                Some(part) => return Some(format!("blk.0.{part}")),
                None if name.starts_with("blk.") => return None,
                None => match name {
                    "output.weight" if listed => name,
                    "token_embd.weight" | "output.weight" => return None,
                    "output_norm.weight" if own_norm => return None,
                    shared => shared,
                },
            };
            Some(own.to_string())
        });
        let weights = Weights::bind(&file, &mut config)?;
        Ok(Some(Model {
            file,
            config,
            weights,
            encoder: None,
            tokenizer,
            token_bytes: OnceLock::new(),
            adapters: Adapters::default(),
        }))
    }

    /// Adds a LoRA adapter for this model to what the weights do: a GGUF file,
    /// or a folder with the two files that Hugging Face's PEFT makes of one.
    /// `scale` is how much of it, 1 being as it was trained.
    /// Several adapters add up. A conversation may have scales of its own
    /// ([`Session::set_adapters`]).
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
        // These models' blocks have other outputs than one row per token,
        // run more than once, or are in two stacks.
        let weights = &self.weights;
        if self.is_encoder()
            || weights.altup.is_some()
            || weights.inkling.is_some()
            || weights.extras.metis.is_some()
            || weights.extras.cross.is_some()
        {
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

    /// Whether several texts can be read in one batch without knowing of each
    /// other. Plain attention has to be all that tokens learn of others by. States
    /// and convolutions go on from one row of a batch to the next.
    pub(super) fn reads_texts_together(&self) -> bool {
        let (config, weights) = (&self.config, &self.weights);
        let plain = |layer: &LayerSpec| {
            matches!(layer.mixer, Mixer::Attention | Mixer::Linear | Mixer::None)
                && layer.beside.is_none()
                && layer.mla.is_none()
                && layer.index.is_none()
                && layer.block_rows.is_none()
                && layer.pool_floats == 0
                && layer.taps.is_empty()
        };
        let extras = &weights.extras;
        config.layers.iter().all(plain)
            && config.slots.is_empty()
            && config.passes.is_none()
            && config.switch.is_none()
            && config.cross.is_none()
            && config.rwkv.is_none()
            && !config.cca
            && weights.inkling.is_none()
            && weights.altup.is_none()
            && extras.metis.is_none()
            && extras.hyper.is_none()
            && extras.engram.is_none()
            && extras.residuals.is_none()
            && extras.draft.is_none()
    }

    /// The token that writing starts from in a model whose decoder attends to
    /// what an encoder made (T5, Cohere Transcribe). `None` for the others,
    /// which go on from the prompt.
    pub fn decoder_start(&self) -> Option<u32> {
        self.config.cross.map(|cross| cross.start)
    }

    /// True for models whose decoder attends to a sound, rather than reading it
    /// in the prompt (Cohere Transcribe). [`Session::encode_media`] gives them
    /// one, and what is evaluated then is written about it.
    pub fn attends_to_media(&self) -> bool {
        let source = self.config.cross.map(|cross| cross.source);
        source == Some(CrossSource::Media)
    }

    /// True for diffusion models, which fill in a whole answer at once. A
    /// [`Diffuser`](crate::diffuse::Diffuser) runs them.
    pub fn is_diffusion(&self) -> bool {
        self.config.diffusion.is_some()
    }

    /// True for decision models, which score the options of questions and
    /// write nothing. A [`Decider`](crate::decide::Decider) runs them.
    pub fn is_decision(&self) -> bool {
        let decision = self.config.decision;
        decision.is_some_and(|decision| !decision.family.writes())
    }

    /// True for models that a [`Decider`](crate::decide::Decider) runs:
    /// decision models, and those that write text as well (Granite Switch).
    pub fn decides(&self) -> bool {
        self.config.decision.is_some()
    }

    /// True for the text side of a speech model. It runs like any other,
    /// though what comes out is not text.
    pub fn is_speech(&self) -> bool {
        // Reverb's is a Qwen3 that reads both ways, as some models of
        // embeddings are. The token that its prompts begin with tells it apart.
        let reverb = || !self.config.causal && self.tokenizer.find(b"<|denoise|>").is_some();
        SPEECH.contains(&self.config.arch.as_str()) || reverb()
    }

    /// Whether rows of floats can take the place of token embeddings (see
    /// [`Input`]). Not so in models that read their tokens in other places
    /// too.
    pub fn takes_embeddings(&self) -> bool {
        let (config, weights) = (&self.config, &self.weights);
        // CogVLM reads images with its blocks' visual experts.
        let experts = weights.layers.iter().all(|layer| layer.visual.is_some());
        // DeepSeek V4's layers that route a token by its id route a row of
        // media by its scores, with a bias of their own for such rows.
        let routed = weights
            .layers
            .iter()
            .filter_map(|layer| layer.experts())
            .all(|experts| experts.by_token.is_none() || experts.media_bias.is_some());
        // DeepSeek V4.1's code hashes no n-grams across a row of media. Hy 4
        // Flash's and Qwen 4 Exp's hash it as its placeholder.
        let engram = config
            .engram
            .as_ref()
            .is_none_or(|engram| config.arch == "deepseek41" || engram.media_token.is_some());
        (!config.visual_experts || experts)
            && engram
            && config.switch.is_none()
            && routed
            && weights.extras.value_embd.is_none()
            && weights.inkling.is_none()
    }

    /// Whether the graphics cards that [`DeviceChoice::Auto`] picks run the model
    /// on the rows of images and sounds too. What some models do with such rows
    /// alone has no shaders yet, and Metal's take none so far. A session that is
    /// to read them runs on the CPU then.
    ///
    /// [`DeviceChoice::Auto`]: crate::gpu::DeviceChoice::Auto
    pub fn reads_media_on_cards(&self) -> bool {
        let cards = gpu::cards();
        cards.iter().all(|card| self.reads_media_on(card))
    }

    /// The same for one device.
    pub(crate) fn reads_media_on(&self, device: &DeviceInfo) -> bool {
        // CogVLM's blocks have experts for them, and DeepSeek V4's experts are
        // chosen with a bias for them.
        let apart = |layer: &Layer| {
            let experts = layer.experts();
            layer.visual.is_some() || experts.is_some_and(|experts| experts.media_bias.is_some())
        };
        let layers = &self.weights.layers;
        gpu::has(device, Feature::Embeddings) && !layers.iter().any(|layer| apart(layer))
    }

    /// The embedding of `token`, the row of the model's table, before any
    /// scale the model gives it. A model that transcribes as it hears
    /// (Voxtral Realtime) reads it added to a row of sound.
    pub fn token_row(&self, token: u32) -> Result<Vec<f32>> {
        if token as usize >= self.config.n_vocab {
            return Err(Error::invalid(format!(
                "token id {token} is outside the vocabulary of {}",
                self.config.n_vocab
            )));
        }
        let mut row = vec![0.0f32; self.config.n_embd];
        let (map, table) = (self.gguf().mapping(), &self.weights.token_embd);
        forward::read_row(map, table, token as usize, &mut row);
        let scales = self.adapters.over(&[], self.adapters.scales());
        let kernels = crate::kernels::best();
        self.adapters
            .embed(kernels, scales.at(0), token as usize, &mut row);
        Ok(row)
    }

    /// True for draft models that only guess the next tokens of another
    /// model. See [`Session::set_drafter`].
    pub fn is_draft(&self) -> bool {
        self.config.draft.is_some()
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

    /// `grammar` with the numbers that the tokens it asks for by name, such as
    /// `<think>`, have in this vocabulary. Fails where one is not a single
    /// token here.
    pub fn with_tokens(&self, grammar: &Arc<Grammar>) -> Result<Arc<Grammar>> {
        let mut grammar = Arc::clone(grammar);
        if grammar.needs_tokens() {
            let find = |text: &str| match self.tokenizer.encode(text, false, true)[..] {
                [token] => Some(token),
                _ => None,
            };
            Arc::make_mut(&mut grammar).find_tokens(find)?;
        }
        Ok(grammar)
    }

    /// The vocabulary as grammars follow it. Made the first time, since it
    /// takes a few megabytes that most uses never need.
    pub fn token_bytes(&self) -> Arc<TokenBytes> {
        let made = || {
            let tokenizer = &self.tokenizer;
            let tokens = 0..tokenizer.n_tokens() as u32;
            let ends = tokens.clone();
            let ends = ends.filter(|&token| tokenizer.is_end(token)).collect();
            // A control token writes nothing, but a grammar may name it.
            let control = tokens
                .clone()
                .filter(|&token| tokenizer.is_control(token))
                .map(|token| (token, tokenizer.token_text(token).to_vec()));
            let bytes = TokenBytes::collect(tokens.clone(), ends, |token, out| {
                tokenizer.append_piece(token, false, out);
            });
            Arc::new(bytes.with_control(control))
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
