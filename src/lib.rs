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
//! | [`gguf`]      | Reads the model file: metadata and the tensor table.     |
//! | [`tensor`]    | Tensor types and the bit layout of quantized blocks.     |
//! | [`image`]     | PNG and JPEG files decoded to pixels.                    |
//! | [`kernels`]   | Dot products, scalar and SIMD, picked at startup.        |
//! | [`threads`]   | The thread pool that runs the kernels in parallel.       |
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
//! | [`speech`]    | Text to speech: the codes of OuteTTS, and their wave.    |
//! | [`request`]   | Requests as JSON, in the form of OpenAI's API.           |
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

pub mod audio;
pub mod decide;
pub mod diffuse;
pub mod generate;
pub mod gguf;
pub mod gpu;
pub mod image;
pub mod kernels;
pub mod media;
pub mod model;
pub mod request;
pub mod sampler;
pub mod speech;
pub mod tensor;
pub mod threads;
pub mod tokenizer;

#[cfg(test)]
mod testing;

pub use smallm_text::{chat, error, grammar, jinja, json};

pub use chat::{Format, Thinking};
pub use error::{Error, Result};
pub use grammar::Grammar;
pub use model::{Model, Session, SessionConfig};
pub use sampler::{Sampler, SamplerConfig};
pub use tokenizer::Tokenizer;

/// The version of the engine, from Cargo.toml.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
