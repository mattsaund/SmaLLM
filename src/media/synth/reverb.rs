//! Reverb's synthesizer: the codes of its sound, which its language model
//! reads and decides, and the decoder that makes sound of them.
//!
//! A frame of the codec, 40 ms of sound, is eight codes, one from each of its
//! codebooks, from coarse to fine. The language model reads a frame as the
//! sum of the rows of its codes, and its hidden state after a frame scores
//! the codes of every codebook. Each codebook has one code more than the
//! codec, the last, for what is still to be decided.
//!
//! ```text
//! row    = sum of rows[c][codes[c]]           over the codebooks c
//! scores = state . heads[c]                   for each codebook asked for
//! sound  = oobleck(sum of latents[c][codes[c]] + bias)
//! ```
//!
//! The codec is Higgs Audio V2's. Its decoder is an Oobleck (`oobleck.rs`)
//! that makes 960 samples of a frame, at 24 kHz. The file has voices as well:
//! the rows of a recording's frames, the tokens of what it says, and how many
//! of the frames are spoken.
//!
//! This follows `model.py` of Reverb's own code and the codec
//! `HiggsAudioV2TokenizerModel` of Hugging Face's transformers, as llama.cpp's
//! `reverb.cpp` does. The loop that decides the codes is in
//! `speech/reverb.rs`.

use std::ops::Range;

use super::super::{Projector, vit};
use super::kokoro;
use super::oobleck::{Oobleck, OobleckState};
use super::predictor::stacked;
use crate::error::{Error, Result};
use crate::model::Linear;
use crate::tensor::quant::dequantize_row;

/// The samples a second of the sound.
const RATE: u32 = 24_000;

/// The codebooks of a frame.
pub const CODEBOOKS: usize = 8;

/// The frames that are decoded at once: enough rows for the matrix multiply
/// of many rows in the first layers, and little memory in the last.
const PIECE: usize = 16;

/// A voice to speak in: what the language model reads of a recording.
#[derive(Clone, Debug, Default)]
pub struct ReverbVoice {
    /// A row for each frame of the recording.
    pub rows: Vec<f32>,
    /// The tokens of what it says.
    pub text: Vec<u32>,
    /// The frames that are spoken, without long pauses: what the pace of the
    /// voice is measured by.
    pub spoken: usize,
}

/// Reverb's synthesizer.
pub struct Reverb {
    /// The rows of the codes and the heads that score them, `entries` for
    /// each codebook, one codebook after another.
    codes: Linear,
    heads: Linear,
    entries: usize,
    width: usize,
    /// The decoder's rows of the codes that are decided, one fewer for each
    /// codebook, and what is added to the sum of a frame's.
    latents: Linear,
    bias: Vec<f32>,
    decoder: Oobleck,
    /// The names of the file's voices, the default one first.
    voices: Vec<String>,
}

impl Reverb {
    /// Binds the synthesizer of a file whose kind is `reverb_gen`.
    pub fn bind(projector: &Projector) -> Result<Reverb> {
        let (codes, width, entries) = stacked(projector, "a.gen.code.embd.weight")?;
        let (heads, head_width, scored) = stacked(projector, "a.gen.code.head.weight")?;
        let decoder = Oobleck::bind(projector)?.whole();
        let decided = CODEBOOKS * entries.saturating_sub(1);
        let latents = vit::matrix_of(projector, "a.gen.rvq.weight", decided)?;
        let fits = codes.rows == CODEBOOKS * entries
            && heads.rows == codes.rows
            && (head_width, scored) == (width, entries)
            && entries >= 2
            && latents.matrix.cols == decoder.latent()
            && decoder.channels() == 1;
        if !fits {
            return Err(Error::format("the tables of Reverb's codes do not fit"));
        }
        // A voice is three tensors. The names of two of them go on after a dot.
        let mut voices = kokoro::voices(projector);
        voices.retain(|name| !name.contains('.'));
        Ok(Reverb {
            bias: projector.vector("a.gen.rvq.bias", decoder.latent())?,
            codes,
            heads,
            entries,
            width,
            latents,
            decoder,
            voices,
        })
    }

    /// The width of the rows that the language model reads, and of its hidden
    /// states.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The code that stands for one that is not decided, in every codebook.
    /// The codes before it are the codec's.
    pub fn open(&self) -> u32 {
        self.entries as u32 - 1
    }

    /// The samples a second of the sound.
    pub fn rate(&self) -> u32 {
        RATE
    }

    /// The samples of a frame.
    pub fn samples_per_frame(&self) -> usize {
        self.decoder.samples_per_latent()
    }

    /// The names of the voices that the file has, the default one first.
    pub fn voices(&self) -> &[String] {
        &self.voices
    }

    /// The voice `name` of the file.
    pub fn voice(&self, projector: &Projector, name: &str) -> Result<ReverbVoice> {
        let wrong = || Error::format(format!("the voice {name} of this file is not whole"));
        let floats = |part: &str| {
            let name = format!("voice.{name}{part}");
            let tensor = projector.gguf().tensor(&name).ok_or_else(wrong)?;
            projector.vector(&name, tensor.n_elements())
        };
        let (rows, text) = (floats("")?, floats(".text")?);
        let spoken = floats(".speech")?;
        let whole = |value: &f32| *value >= 0.0 && value.fract() == 0.0 && *value < 1e9;
        let fits = !rows.is_empty()
            && rows.len() % self.width == 0
            && !text.is_empty()
            && text.iter().all(whole);
        match spoken.first() {
            Some(spoken) if fits => Ok(ReverbVoice {
                rows,
                text: text.iter().map(|&token| token as u32).collect(),
                spoken: spoken.max(0.0) as usize,
            }),
            _ => Err(wrong()),
        }
    }

    /// The rows that the language model reads of frames of `codes`, eight for
    /// each: the sum of the rows of a frame's codes.
    pub fn rows(&self, projector: &Projector, codes: &[u32]) -> Vec<f32> {
        self.sums(projector, &self.codes, self.entries, codes)
    }

    /// The scores that `states`, the language model's hidden states after some
    /// frames, give the codes of `codebooks`: for each state those of each
    /// codebook, the open one last.
    pub fn scores(
        &self,
        projector: &Projector,
        states: &[f32],
        codebooks: Range<usize>,
    ) -> Vec<f32> {
        let count = codebooks.len() * self.entries;
        let heads = self.heads.part(codebooks.start * self.entries, count);
        let mut scores = vec![0.0; states.len() / self.width * count];
        vit::multiply(
            projector,
            states,
            self.width,
            &mut [(&heads, &mut scores[..])],
        );
        scores
    }

    /// The codes of each codebook with the one for what is open.
    pub fn entries(&self) -> usize {
        self.entries
    }

    /// The sound of frames of `codes`, eight for each, all of them decided.
    pub fn wave(&self, projector: &Projector, codes: &[u32]) -> Result<Vec<f32>> {
        let decided = |code: &u32| *code < self.open();
        if codes.len() % CODEBOOKS != 0 || !codes.iter().all(decided) {
            return Err(Error::invalid("codes that make no whole frames of sound"));
        }
        let mut sound = Vec::with_capacity(codes.len() / CODEBOOKS * self.samples_per_frame());
        let mut state = OobleckState::default();
        let pieces = codes.chunks(PIECE * CODEBOOKS);
        let count = pieces.len();
        for (index, piece) in pieces.enumerate() {
            let mut latents = self.sums(projector, &self.latents, self.entries - 1, piece);
            for latents in latents.chunks_exact_mut(self.bias.len()) {
                latents
                    .iter_mut()
                    .zip(&self.bias)
                    .for_each(|(x, b)| *x += b);
            }
            let last = index + 1 == count;
            sound.extend(self.decoder.decode(projector, &latents, &mut state, last)?);
        }
        Ok(sound)
    }

    /// For each frame of `codes` the sum of its codes' rows in `table`, which
    /// has `entries` for each codebook.
    fn sums(
        &self,
        projector: &Projector,
        table: &Linear,
        entries: usize,
        codes: &[u32],
    ) -> Vec<f32> {
        let matrix = &table.matrix;
        let bytes = projector.gguf().mapping().as_slice();
        let mut row = vec![0.0f32; matrix.cols];
        let mut sums = vec![0.0f32; codes.len() / CODEBOOKS * matrix.cols];
        for (codes, sum) in codes
            .chunks_exact(CODEBOOKS)
            .zip(sums.chunks_exact_mut(matrix.cols))
        {
            for (codebook, &code) in codes.iter().enumerate() {
                let code = (code as usize).min(entries - 1);
                let at = matrix.offset + (codebook * entries + code) * matrix.row_bytes;
                dequantize_row(matrix.ty, &bytes[at..at + matrix.row_bytes], &mut row);
                sum.iter_mut().zip(&row).for_each(|(sum, x)| *sum += x);
            }
        }
        sums
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::higgs::tests::tiny_encoder;
    use super::super::oobleck::tests::tensors_of;
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::testing::Rng;

    /// The codes of each codebook of the tests' codec, and one for the open.
    const ENTRIES: usize = 7;
    /// The width of its latents.
    const LATENT: usize = 4;

    /// A small codec, encoder and decoder, with the tables of a language model
    /// whose rows are `width` wide, and two voices: `en_zoe`, the default, with
    /// nine frames, eight of them spoken, and `de_ben` with five.
    pub(crate) fn tiny_file(width: usize) -> Projector {
        let mut rng = Rng(2024);
        let mut file = Builder::new();
        file.string("general.architecture", "clip");
        file.bool("clip.has_gen_audio_encoder", true);
        file.string("clip.gen.audio.projector_type", "reverb_gen");
        file.string("clip.gen.audio.default_voice", "en_zoe");
        tiny_encoder(&mut file, &mut rng, ENTRIES - 1);
        // 960 samples of a frame, as many as the encoder reads.
        let layers = ([3, 3, 2], [32, 30]);
        tensors_of(&mut file, &mut rng, (LATENT, 1), false, layers);
        let mut floats = |name: &str, dims: &[usize], most: f32| {
            let count = dims.iter().product();
            let dims: Vec<u64> = dims.iter().map(|&dim| dim as u64).collect();
            file.tensor_f32(name, &dims, &rng.floats(count, -most, most));
        };
        let table = [width, ENTRIES, CODEBOOKS];
        floats("a.gen.code.embd.weight", &table, 1.0);
        floats("a.gen.code.head.weight", &table, 1.0);
        let decided = CODEBOOKS * (ENTRIES - 1);
        floats("a.gen.rvq.weight", &[LATENT, decided], 0.5);
        floats("a.gen.rvq.bias", &[LATENT], 0.2);
        floats("voice.en_zoe", &[width, 9], 3.0);
        floats("voice.de_ben", &[width, 5], 3.0);
        for (name, words, spoken) in [
            ("en_zoe", &[20.0, 21.0, 22.0][..], 8.0),
            ("de_ben", &[30.0, 31.0], 5.0),
        ] {
            let count = [words.len() as u64];
            file.tensor_f32(&format!("voice.{name}.text"), &count, words);
            file.tensor_f32(&format!("voice.{name}.speech"), &[1], &[spoken]);
        }
        Projector::from_gguf(Gguf::from_bytes(file.build()).unwrap(), 2).unwrap()
    }

    #[test]
    fn frames_are_sums_of_their_codes() {
        let width = 16;
        let projector = tiny_file(width);
        let reverb = Reverb::bind(&projector).unwrap();
        assert_eq!(
            (reverb.width(), reverb.entries(), reverb.open()),
            (width, 7, 6)
        );
        assert_eq!((reverb.rate(), reverb.samples_per_frame()), (24_000, 960));
        let table = |name: &str| {
            let count = projector.gguf().tensor(name).unwrap().n_elements();
            projector.vector(name, count).unwrap()
        };
        let near = |ours: &[f32], expected: &[f64]| {
            assert_eq!(ours.len(), expected.len());
            for (x, y) in ours.iter().zip(expected) {
                assert!((f64::from(*x) - y).abs() < 1e-5, "{x} for {y}");
            }
        };

        // Open codes have rows, and take scores, like any others.
        let codes: Vec<u32> = (0..40 * 8).map(|i| (i * 5 + i / 8) % 7).collect();
        let (embd, head) = (
            table("a.gen.code.embd.weight"),
            table("a.gen.code.head.weight"),
        );
        let entry = |book: usize, code: usize| (book * 7 + code) * width;
        let rows = codes.chunks(8).flat_map(|codes| {
            let value = |i: usize| {
                let books = codes.iter().enumerate();
                books
                    .map(|(book, &code)| f64::from(embd[entry(book, code as usize) + i]))
                    .sum()
            };
            (0..width).map(value).collect::<Vec<f64>>()
        });
        near(
            &reverb.rows(&projector, &codes),
            &rows.collect::<Vec<f64>>(),
        );
        let states = Rng(9).floats(3 * width, -1.0, 1.0);
        let scores = states.chunks(width).flat_map(|state| {
            let score = |at: usize| {
                let head = &head[entry(2, 0) + at * width..][..width];
                let both = state.iter().zip(head);
                both.map(|(x, w)| f64::from(*x) * f64::from(*w)).sum()
            };
            // Those of the third codebook to the fifth.
            (0..3 * 7).map(score).collect::<Vec<f64>>()
        });
        let scores: Vec<f64> = scores.collect();
        near(&reverb.scores(&projector, &states, 2..5), &scores);

        // The sound of all frames is the decoder's of their latents at once.
        let codes: Vec<u32> = codes.iter().map(|code| code % 6).collect();
        let (rvq, bias) = (table("a.gen.rvq.weight"), table("a.gen.rvq.bias"));
        let latents = codes.chunks(8).flat_map(|codes| {
            let value = |i: usize| {
                let of =
                    |(book, &code): (usize, &u32)| rvq[(book * 6 + code as usize) * LATENT + i];
                bias[i] + codes.iter().enumerate().map(of).sum::<f32>()
            };
            (0..LATENT).map(value).collect::<Vec<f32>>()
        });
        let latents: Vec<f32> = latents.collect();
        let mut state = OobleckState::default();
        let decoder = &reverb.decoder;
        let whole = decoder
            .decode(&projector, &latents, &mut state, true)
            .unwrap();
        let whole: Vec<f64> = whole.into_iter().map(f64::from).collect();
        assert_eq!(whole.len(), 40 * 960);
        near(&reverb.wave(&projector, &codes).unwrap(), &whole);

        // Sound needs whole frames, and all of their codes.
        assert!(reverb.wave(&projector, &codes[1..]).is_err());
        assert!(reverb.wave(&projector, &[6; 8]).is_err());
    }

    #[test]
    fn voices_of_the_file_are_whole() {
        let projector = tiny_file(16);
        let reverb = Reverb::bind(&projector).unwrap();
        assert_eq!(reverb.voices(), ["en_zoe", "de_ben"]);
        let voice = reverb.voice(&projector, "de_ben").unwrap();
        assert_eq!((voice.rows.len(), voice.spoken), (5 * 16, 5));
        assert_eq!(voice.text, [30, 31]);
        assert!(reverb.voice(&projector, "nobody").is_err());
        // Rows of another width than the tables'.
        let other = Reverb {
            width: 15,
            ..reverb
        };
        assert!(other.voice(&projector, "de_ben").is_err());
    }
}
