//! SmaLLM is a small, fast inference engine for GGUF language models.
//!
//! It targets low-power hardware: single-board computers, mini PCs and
//! laptops. The engine has no dependencies outside the Rust standard library.
//!
//! # Layers
//!
//! Each module depends only on the ones listed before it.
//!
//! | Module        | Role                                                     |
//! |---------------|----------------------------------------------------------|
//! | [`error`]     | The error type.                                          |
//! | [`json`]      | Reads and writes JSON.                                   |
//! | [`files`]     | Files that a power cut leaves whole.                     |
//! | [`gguf`]      | Reads the model file: metadata and the tensor table.     |
//! | [`tensor`]    | Tensor types and the bit layout of quantized blocks.     |
//! | [`image`]     | PNG and JPEG files decoded to pixels.                    |
//! | [`kernels`]   | Dot products, scalar and SIMD, picked at startup.        |
//! | [`pulse`]     | Counts the work done, for whoever watches.               |
//! | [`threads`]   | The thread pool that runs the kernels in parallel.       |
//! | `walk`        | How the kernels of convolutions go over pictures.        |
//! | [`memory`]    | How much memory is free for another model.               |
//! | [`quantize`]  | Writes models with fewer bits for each weight.           |
//! | [`audio`]     | Fourier transforms, and WAV files.                       |
//! | [`tokenizer`] | Text to token ids and back.                              |
//! | [`grammar`]   | Output that follows a grammar or a JSON schema.          |
//! | [`model`]     | Weights, the forward pass, and the key/value cache.      |
//! | [`media`]     | Images and sounds in prompts, and their encoders.        |
//! | [`sampler`]   | Picks the next token from the logits.                    |
//! | [`jinja`]     | Runs the chat templates that model files carry.          |
//! | [`chat`]      | Formats a conversation the way a model was trained on.   |
//! | [`generate`]  | The generation loop: prompt in, text out.                |
//! | [`diffuse`]   | Diffusion models: a whole answer at once.                |
//! | [`decide`]    | Decision models: questions answered without text.        |
//! | [`evaluate`]  | Perplexity, KL divergence, and tests with questions.     |
//! | [`speech`]    | Text to speech: OuteTTS, and models with synthesizers.   |
//! | [`request`]   | Requests as JSON, in the form of OpenAI's API.           |
//! | [`sha256`]    | The checksum that downloads and vocabularies have.       |
//! | [`convert`]   | Makes GGUF files of the models of Hugging Face.          |
//!
//! # Example
//!
//! ```no_run
//! use std::sync::Arc;
//! use smallm::{generate, Model, Session, SessionConfig};
//!
//! let model = Arc::new(Model::load("model.gguf")?);
//! let mut session = Session::new(model, SessionConfig::default())?;
//! let options = generate::Options { max_tokens: 64, ..Default::default() };
//! generate::run(&mut session, "Once upon a time", &options, |piece| {
//!     print!("{piece}");
//!     true
//! })?;
//! # Ok::<(), smallm::Error>(())
//! ```

// Weights are read in place from files whose numbers have their low byte
// first. A machine of the other kind would compute nonsense.
#[cfg(target_endian = "big")]
compile_error!("SmaLLM runs on little-endian machines only, like the GGUF files it reads");

pub mod audio;
pub(crate) mod checksum;
pub mod convert;
pub mod decide;
pub mod diffuse;
pub mod evaluate;
pub mod files;
pub mod generate;
pub mod gguf;
pub mod gpu;
pub mod image;
pub mod kernels;
pub mod media;
pub mod memory;
pub mod model;
pub mod pulse;
pub mod quantize;
pub mod request;
pub mod sampler;
pub mod sha256;
pub mod speech;
pub mod tensor;
pub mod threads;
pub mod tokenizer;
pub(crate) mod walk;

#[cfg(test)]
mod testing;

pub use smallm_text::{chat, error, grammar, jinja, json};

pub use chat::{Format, Thinking};
pub use error::{Error, Result};
pub use grammar::Grammar;
pub use model::{Model, Session, SessionConfig, WHOLE_CONTEXT};
pub use sampler::{Sampler, SamplerConfig};
pub use tokenizer::Tokenizer;

/// The version of the engine, from Cargo.toml.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
