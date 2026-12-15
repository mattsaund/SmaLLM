//! Sound that models make: the synthesizers of llama.cpp's `mmproj` files.
//!
//! A text-to-speech model is a language model and a synthesizer. The
//! language model writes tokens, and the synthesizer turns what it writes
//! into a wave. llama.cpp runs it in two steps of `mtmd_gen_audio_process`:
//! `GEN_CODE` makes the rest of a frame from a hidden state of the language
//! model, such as the codes of the other codebooks, and `GEN_WAV` makes a
//! wave of codes.
//!
//! | File       | Role                                                       |
//! |------------|------------------------------------------------------------|
//! | `codec.rs` | The decoder of codes that Qwen3-TTS, Fish S2 and Drama 3 share. |

pub mod codec;

pub use codec::{Codec, CodecState, Family};
