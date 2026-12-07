//! Sound: Fourier transforms, and the files sound comes in and goes out as.
//!
//! | File        | Role                                                  |
//! |-------------|-------------------------------------------------------|
//! | `fft.rs`    | Fast Fourier transforms, of any length and of reals.  |
//! | `wav.rs`    | WAV files and raw samples, read and written.          |
//!
//! Samples are 32-bit floats between -1 and 1, one channel.

pub mod fft;
pub mod wav;
