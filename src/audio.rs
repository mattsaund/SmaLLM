//! Sound: Fourier transforms, and the files sound comes in and goes out as.
//!
//! | File          | Role                                                 |
//! |---------------|------------------------------------------------------|
//! | `fft.rs`      | Fast Fourier transforms, of any length and of reals. |
//! | `istft.rs`    | Frames of a spectrum back into a wave.               |
//! | `wav.rs`      | WAV files and raw samples, read and written.         |
//! | `resample.rs` | Sound at another rate.                               |
//! | `mel.rs`      | The log-mel spectrograms of Whisper's encoders.      |
//! | `fbank.rs`    | Kaldi's filter banks, which speaker encoders read.   |
//! | `loudness.rs` | How loud a recording is, and where it is silent.     |
//! | `vad.rs`      | When someone begins to speak, and when they stop.    |
//!
//! Samples are 32-bit floats between -1 and 1, one channel. Sound that
//! models make may have two, whose samples alternate.

pub mod fbank;
pub mod fft;
pub mod istft;
pub mod loudness;
pub mod mel;
pub mod resample;
pub mod vad;
pub mod wav;
