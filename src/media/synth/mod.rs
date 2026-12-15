//! Sound that models make: the synthesizers of llama.cpp's `mmproj` files.
//!
//! A text-to-speech model is a language model and a synthesizer. The
//! language model writes tokens, and the synthesizer turns what it writes
//! into a wave. llama.cpp runs it in two steps of `mtmd_gen_audio_process`:
//! `GEN_CODE` makes the rest of a frame from a hidden state of the language
//! model, such as the codes of the other codebooks, and `GEN_WAV` makes a
//! wave of codes.
//!
//! | File           | Role                                                   |
//! |----------------|--------------------------------------------------------|
//! | `codec.rs`     | The decoder of codes that Qwen3-TTS, Fish S2 and Drama 3 share. |
//! | `predictor.rs` | The small transformer that picks the rest of a frame's codes. |
//! | `qwen3tts.rs`  | Qwen3-TTS: its code predictor and decoder.             |
//! | `ecapa.rs`     | Qwen3-TTS's encoder of speakers, an ECAPA-TDNN.        |
//! | `fish.rs`      | Fish Audio S2 Pro: its fast AR and the Fish DAC.       |

pub mod codec;
pub mod ecapa;
pub mod fish;
pub mod predictor;
pub mod qwen3tts;

pub use codec::{Codec, CodecState, Family};
pub use ecapa::Ecapa;
pub use fish::FishS2;
pub use predictor::{Frame, Nucleus, Sampling};
pub use qwen3tts::Qwen3Tts;
