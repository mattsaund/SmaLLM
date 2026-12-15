//! ZONOS3's synthesizer, `zonos3_gen`: the heads that read the codes of a
//! frame of speech off the language model's hidden state, the rows that
//! the model reads of a frame, the voices of the file, and the codec that
//! makes sound of the codes (`zac.rs`, `zacwave.rs`).
//!
//! A frame holds a code of each of ten codebooks, 15 frames a second. Ten
//! heads, one map of 10 x 4,098 rows, score every code of each codebook,
//! the end of the speech (4,096) and the padding (4,097) among them, and
//! the scores are bounded by `15 tanh(x / 15)`, as the model was trained.
//! The language model reads a frame as the sum of a row of each codebook's
//! table, which holds the text's padding in the first codebook's rows.
//!
//! A voice of the file is the start of a prompt: the rows of the codes of a
//! speaker's clip, each codebook a frame later than the one before, as the
//! model reads its own frames.
//!
//! The loop that writes the frames is in `speech/zonos3.rs`. This follows
//! llama.cpp's `zonos3-gen.cpp` and ZONOS3's own code (`reference/lm.py`).

use super::super::Projector;
use super::super::vision::read_row;
use super::zac::{self, CODEBOOKS, CODES, ROWS_PER_FRAME, Zac};
use super::zacwave::{self, ZacWave};
use crate::error::{Error, Result};
use crate::model::{Linear, Matrix};

/// The scores of each codebook: its codes, the end of the speech and the
/// padding.
pub const VOCAB: usize = CODES + 2;

/// The code that ends the speech, in any codebook.
pub const END: u32 = CODES as u32;

/// The code of a codebook that has nothing in a row: those whose delayed
/// stream has not started or has ended.
pub const PAD: u32 = CODES as u32 + 1;

/// The bound of the scores: `15 tanh(x / 15)`, the model's `loss_softcap`.
const SOFTCAP: f32 = 15.0;

/// The frames the codec decodes at a time: what a piece of it holds stays
/// small, whatever the length of the speech.
const PIECE: usize = 64;

/// The samples of each frame at 44,100 Hz.
pub const SAMPLES_PER_FRAME: usize = 2940;

/// ZONOS3's synthesizer, bound to the weights of its file.
pub struct Zonos3 {
    /// The heads: [`VOCAB`] rows for each codebook.
    heads: Linear,
    /// The rows of the codes, [`VOCAB`] for each codebook, as wide as the
    /// language model.
    rows: Matrix,
    width: usize,
    /// The codec's decoder, boxed so that the variants of a synthesizer
    /// stay alike in size.
    zac: Box<Zac>,
    wave: ZacWave,
    /// The voices, by name, in the order of the file, and the default one.
    voices: Vec<String>,
    default_voice: Option<String>,
}

impl Zonos3 {
    /// Binds the synthesizer of `projector`, a file whose synthesizer is
    /// `zonos3_gen`. The width of the states comes from the heads.
    pub fn bind(projector: &Projector) -> Result<Zonos3> {
        let file = projector.gguf();
        let shape = |name: &str| file.tensor(name).map(|tensor| tensor.dims.clone());
        let width = match shape("a.gen.code.head.weight").as_deref() {
            Some(&[width, rows]) if rows == CODEBOOKS * VOCAB && width > 0 => width,
            _ => {
                return Err(Error::format(format!(
                    "ZONOS3's synthesizer has no heads of {CODEBOOKS} codebooks of {VOCAB} codes"
                )));
            }
        };
        if shape("a.gen.code.out_embd.weight").as_deref() != Some(&[width, CODEBOOKS * VOCAB]) {
            return Err(Error::format(
                "ZONOS3's synthesizer has no rows of codes as wide as its heads",
            ));
        }
        let mut voices = Vec::new();
        for tensor in file.tensors() {
            let Some(name) = tensor.name.strip_prefix("voice.") else {
                continue;
            };
            if tensor.dims.first() != Some(&width) || tensor.dims.len() > 2 {
                return Err(Error::format(format!("{} is no voice", tensor.name)));
            }
            voices.push(name.to_string());
        }
        let default_voice = file
            .get_str("clip.gen.audio.default_voice")
            .filter(|name| voices.iter().any(|voice| voice == name))
            .map(str::to_string);
        Ok(Zonos3 {
            heads: projector.linear("a.gen.code.head", CODEBOOKS * VOCAB, width)?,
            rows: projector
                .linear("a.gen.code.out_embd", CODEBOOKS * VOCAB, width)?
                .matrix,
            width,
            zac: Box::new(Zac::bind(projector)?),
            wave: ZacWave::bind(projector)?,
            voices,
            default_voice,
        })
    }

    /// The width of the states it reads and of the rows it makes: the
    /// language model's.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The scores of each codebook's codes after `hidden`, the language
    /// model's hidden state after its last norm: [`VOCAB`] for each of the
    /// ten codebooks, bounded by `15 tanh(x / 15)`.
    pub fn logits(&self, projector: &Projector, hidden: &[f32]) -> Result<Vec<f32>> {
        if hidden.len() != self.width {
            return Err(Error::invalid(format!(
                "ZONOS3's heads read a state of {} values",
                self.width
            )));
        }
        let mut logits = vec![0.0; CODEBOOKS * VOCAB];
        projector.multiply(hidden, self.width, &mut [(&self.heads, &mut logits)]);
        for value in &mut logits {
            *value = SOFTCAP * (*value / SOFTCAP).tanh();
        }
        Ok(logits)
    }

    /// The row the language model reads of a frame: the sum of the rows of
    /// its codes, one of each codebook, each below [`VOCAB`].
    pub fn row(&self, projector: &Projector, frame: &[u32]) -> Result<Vec<f32>> {
        if frame.len() != CODEBOOKS || frame.iter().any(|&code| code as usize >= VOCAB) {
            return Err(Error::invalid(format!(
                "a frame of ZONOS3 holds {CODEBOOKS} codes below {VOCAB}"
            )));
        }
        let map = projector.gguf().mapping();
        let mut sum = vec![0.0; self.width];
        let mut row = vec![0.0; self.width];
        for (book, &code) in frame.iter().enumerate() {
            read_row(map, &self.rows, book * VOCAB + code as usize, &mut row);
            sum.iter_mut()
                .zip(&row)
                .for_each(|(sum, value)| *sum += value);
        }
        Ok(sum)
    }

    /// The names of the voices of the file: the default one first, then
    /// the others in the order of the file.
    pub fn voices(&self) -> Vec<&str> {
        let default = self.default_voice.as_deref();
        let others = self.voices.iter().map(String::as_str);
        default
            .into_iter()
            .chain(others.filter(|name| Some(*name) != default))
            .collect()
    }

    /// The rows of the voice `name`, whose case does not matter, as llama.cpp
    /// finds it. `None` where the file has no such voice.
    pub fn voice(&self, projector: &Projector, name: &str) -> Result<Option<Vec<f32>>> {
        let found = self
            .voices
            .iter()
            .find(|voice| voice.eq_ignore_ascii_case(name));
        let Some(found) = found else {
            return Ok(None);
        };
        let tensor_name = format!("voice.{found}");
        let len = projector
            .gguf()
            .tensor(&tensor_name)
            .map_or(0, |tensor| tensor.n_elements());
        projector.vector(&tensor_name, len).map(Some)
    }

    /// The samples a second of the sound it makes.
    pub fn rate(&self) -> u32 {
        zacwave::SAMPLE_RATE
    }

    /// The wave of the frames of `codes`, ten codes a frame in the order of
    /// the codebooks, every code of the codec's: [`SAMPLES_PER_FRAME`]
    /// samples a frame at 44,100 Hz. The frames are decoded 64 at a
    /// time, as a stream, so that what is kept stays small.
    pub fn wave(&self, projector: &Projector, codes: &[u32]) -> Result<Vec<f32>> {
        let mut decoder = self.decoder();
        let mut out = Vec::with_capacity(codes.len() / CODEBOOKS * SAMPLES_PER_FRAME);
        for piece in codes.chunks(PIECE * CODEBOOKS) {
            decoder.push(self, projector, piece, &mut out)?;
        }
        decoder.finish(self, &mut out);
        Ok(out)
    }

    /// A decoder of frames as they come, from the first.
    pub fn decoder(&self) -> Decoder {
        Decoder {
            zac: self.zac.stream(),
            wave: self.wave.stream(),
        }
    }
}

/// The codec of a [`Zonos3`] as a stream: frames in, the samples that no
/// later frame changes out, and the rest at the end.
pub struct Decoder {
    zac: zac::ZacStream,
    wave: zacwave::WaveStream,
}

impl Decoder {
    /// Decodes the frames of `codes`, which follow those before, and puts
    /// the samples that are done into `out`.
    pub fn push(
        &mut self,
        synth: &Zonos3,
        projector: &Projector,
        codes: &[u32],
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let spectra = synth.zac.spectra(projector, &mut self.zac, codes)?;
        debug_assert_eq!(
            spectra.len(),
            codes.len() / CODEBOOKS * ROWS_PER_FRAME * synth.zac.row_width()
        );
        synth.wave.push(&mut self.wave, &spectra, out);
        Ok(())
    }

    /// Puts the rest of the wave into `out`, and starts again.
    pub fn finish(&mut self, synth: &Zonos3, out: &mut Vec<f32>) {
        synth.wave.finish(&mut self.wave, out);
        self.zac = synth.zac.stream();
    }
}
