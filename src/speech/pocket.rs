//! Pocket TTS: a transformer reads a voice and a text, then writes speech
//! as rows of floats, a frame every 80 ms, and its synthesizer turns each
//! hidden state into a latent and the latents into sound
//! (`media/synth/pocket.rs`).
//!
//! The prompt is the voice, the text's tokens and `<|audio_bos|>`. The voice
//! is rows, after `<|bos_before_voice|>` where the model has it: those that
//! the encoder of voices beside the synthesizer makes of a recording, or
//! those of a voice of the file's own (`voice.<name>`), its default one
//! unless another is chosen, as llama.cpp's `llama-tts` picks them. The
//! model always speaks in a voice, so without either it does not speak. Each
//! step, the hidden state goes through the flow, which makes the frame's
//! latent from noise, the next row the model reads, and a score of the end
//! of the speech. The speech goes on a few frames past the end, as many as
//! the model's code guesses from the words, or until a budget of frames
//! that grows with the tokens. The frame of the step that stops is left
//! out. A long text goes in chunks of up to 50 tokens, cut after the
//! punctuation that ends a sentence, then after other punctuation, and each
//! chunk starts again from the voice, with a decoder of its own.
//!
//! This is llama.cpp's loop (`pockettts_gen_audio_pipeline` in
//! `tools/mtmd/mtmd-helper-gen.cpp`), which follows the model's own
//! (`pocket_tts/models/tts_model.py`). It departs from the model in a few
//! places, and this follows the model: the frames after the end come from
//! the number of words, as the model's `prepare_text_prompt` counts them,
//! where llama.cpp counts tokens; the full stop goes after a text whose last
//! character is a letter or a digit of any script, and a first letter of any
//! script is made a capital, where llama.cpp looks only at ASCII; and the
//! text loses all white space around it and its first double space, where
//! llama.cpp trims spaces alone. The model's code has since learned more
//! about quotes and numbers, which neither engine does yet.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{Codes, Options, Reporter, Spoken};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::synth::{MIMI_RATE, Mt19937, Normal, PocketTts, PocketVoice};
use crate::media::{Kind, Projector};
use crate::model::{Input, Model, Session};
use crate::sampler::SamplerConfig;
use crate::tokenizer::{is_letter, is_number};

/// The most tokens of a chunk, the model's `MAX_TOKEN_PER_CHUNK`.
const CHUNK_TOKENS: usize = 50;

/// The frames a second.
const FRAME_RATE: f64 = 12.5;

/// The frames that are made into sound at a time where it is heard as it
/// comes, a third of a second.
const STREAM_FRAMES: usize = 4;

/// Settings that the packs of the model's weights keep in their own files,
/// by the name of the weights (`clip.gen.audio.model_variant`), as
/// llama.cpp's `pockettts_pack` lists them: the frames after the end, where
/// a pack pins them, and whether a short text is padded with spaces.
const PACKS: [(&str, usize, bool); 5] = [
    ("english", 0, false),
    ("english_2026-01", 0, true),
    ("english_2026-04", 0, false),
    ("french_24l", 8, false),
    ("italian", 0, false),
];

/// Pocket TTS's language model and its synthesizer.
#[derive(Clone)]
pub(super) struct Pocket {
    synth: Arc<PocketTts>,
    /// The encoder of voices beside the synthesizer, where the file has one,
    /// the file's own voices by name, and the rows of the voice to speak in.
    encoder: Option<Arc<PocketVoice>>,
    named: Arc<Vec<(String, Vec<f32>)>>,
    reference: Option<Vec<f32>>,
    audio_bos: u32,
    before_voice: Option<u32>,
    /// The tokens that end a sentence, and those that end part of one.
    ends: Vec<u32>,
    pauses: Vec<u32>,
    /// The pack's frames after the end (zero for the model's guess), and
    /// whether it pads a short text.
    frames_after_end: usize,
    pad_short: bool,
}

impl Pocket {
    /// Pocket TTS's loop for `model`, which must be the language model of
    /// the synthesizer `synth` of `projector`: its vocabulary has
    /// `<|audio_bos|>`, and its states are as wide as the flow reads them.
    pub(super) fn new(
        model: &Model,
        projector: &Projector,
        synth: Box<PocketTts>,
    ) -> Result<Pocket> {
        let width = model.config().n_embd;
        if synth.hidden_width() != width {
            return Err(Error::invalid(format!(
                "this synthesizer reads states {} wide, and the model's are {width}: they are \
                 not made for each other",
                synth.hidden_width()
            )));
        }
        let tokenizer = model.tokenizer();
        let audio_bos = tokenizer.find(b"<|audio_bos|>").ok_or_else(|| {
            Error::invalid(
                "this model has no <|audio_bos|> token: Pocket TTS's synthesizer needs its model",
            )
        })?;
        let encoder = match projector.settings(Kind::Sound) {
            Some(settings) if settings.projector == "pockettts_spkenc" => {
                Some(PocketVoice::bind(projector)?)
            }
            _ => None,
        };
        let named = named_voices(projector, width)?;
        // The default voice, or the first by name, as llama.cpp lists them.
        let default = projector.gguf().get_str("clip.gen.audio.default_voice");
        let first = named
            .iter()
            .find(|(name, _)| Some(name.as_str()) == default);
        let reference = first.or(named.first()).map(|(_, rows)| rows.clone());
        // The tokens of punctuation, without the first, which is the
        // tokenizer's space before a word.
        let marks = |text: &str| -> Vec<u32> {
            tokenizer
                .encode(text, false, false)
                .into_iter()
                .skip(1)
                .collect()
        };
        let variant = projector
            .gguf()
            .get_str("clip.gen.audio.model_variant")
            .unwrap_or_default();
        let (_, frames_after_end, pad_short) = PACKS
            .iter()
            .find(|(name, ..)| *name == variant)
            .copied()
            .unwrap_or(("", 0, false));
        Ok(Pocket {
            synth: synth.into(),
            encoder: encoder.map(Arc::new),
            named: Arc::new(named),
            reference,
            audio_bos,
            before_voice: tokenizer.find(b"<|bos_before_voice|>"),
            ends: marks(".!...?"),
            pauses: marks(",;:"),
            frames_after_end,
            pad_short,
        })
    }

    /// The model's defaults: noise of a temperature of 0.3, and frames up
    /// to the budget of each chunk.
    pub(super) fn options() -> Options {
        Options {
            sampler: SamplerConfig {
                temperature: PocketTts::TEMPERATURE,
                ..SamplerConfig::default()
            },
            max_tokens: 0,
            ..Options::default()
        }
    }

    /// The samples of speech for each frame.
    pub(super) fn samples_per_token(&self) -> usize {
        self.synth.frame_samples()
    }

    /// The names of the file's own voices.
    pub(super) fn voices(&self) -> Vec<String> {
        self.named.iter().map(|(name, _)| name.clone()).collect()
    }

    /// Speaks from now on in the file's own voice `name`, its letters of
    /// either case, as llama.cpp matches it.
    pub(super) fn set_voice(&mut self, name: &str) -> Result<()> {
        let found = self
            .named
            .iter()
            .find(|(own, _)| own.eq_ignore_ascii_case(name));
        let Some((_, rows)) = found else {
            let names = self.voices().join(", ");
            return Err(Error::invalid(match names.is_empty() {
                true => format!("no voice '{name}': this file has no voices of its own"),
                false => format!("no voice '{name}': this file has {names}"),
            }));
        };
        self.reference = Some(rows.clone());
        Ok(())
    }

    /// Speaks from now on in the voice of `sound`, a recording of it, which
    /// the encoder of voices of `projector` reads at 24 kHz.
    pub(super) fn clone_voice(&mut self, projector: &Projector, sound: &Sound) -> Result<()> {
        let Some(voices) = &self.encoder else {
            return Err(Error::invalid(
                "this synthesizer's file has no encoder of voices to read a recording with",
            ));
        };
        if sound.rate == 0 || sound.samples.is_empty() {
            return Err(Error::invalid("the recording of the voice has no sound"));
        }
        let at_rate = sound.at_rate(MIMI_RATE);
        self.reference = Some(voices.rows(projector, &at_rate.samples));
        Ok(())
    }

    /// The chunks of `ids`: the whole when it is short, otherwise cut after
    /// each run of the tokens that end a sentence, a piece too long cut
    /// again after the other punctuation, and the pieces joined back while
    /// they fit in a chunk (llama.cpp's `split_chunks`).
    fn chunks(&self, ids: &[u32]) -> Vec<Vec<u32>> {
        if ids.len() <= CHUNK_TOKENS {
            return vec![ids.to_vec()];
        }
        let mut pieces = Vec::new();
        for piece in split_after(ids, &self.ends) {
            match piece.len() > CHUNK_TOKENS {
                true => pieces.extend(split_after(&piece, &self.pauses)),
                false => pieces.push(piece),
            }
        }
        let mut chunks: Vec<Vec<u32>> = Vec::new();
        for piece in pieces.into_iter().filter(|piece| !piece.is_empty()) {
            match chunks.last_mut() {
                Some(last) if last.len() + piece.len() <= CHUNK_TOKENS => last.extend(piece),
                _ => chunks.push(piece),
            }
        }
        if chunks.is_empty() {
            chunks.push(ids.to_vec());
        }
        chunks
    }

    /// Speaks `text` in `session`, which starts empty for it. `report` is
    /// told how many frames of speech there are after each, and says when to
    /// stop.
    pub(super) fn speak(
        &self,
        session: &mut Session,
        projector: &Projector,
        text: &str,
        options: &Options,
        report: &mut Reporter<'_>,
    ) -> Result<Spoken> {
        let model = Arc::clone(session.model());
        let Some(rows) = &self.reference else {
            return Err(Error::invalid(
                "Pocket TTS speaks in a voice, and this file has none of its own: give it a \
                 recording of one",
            ));
        };
        let Some(text) = prepare(text, self.pad_short) else {
            return Err(Error::invalid("there is nothing to say"));
        };
        let words = text.split_whitespace().count();
        let ids = model.tokenizer().encode(&text, false, false);
        if ids.is_empty() {
            return Err(Error::invalid("there is nothing to say"));
        }
        let synth = &self.synth;
        let width = synth.hidden_width();
        let start = Instant::now();
        // The voice, which every chunk starts from.
        session.truncate(0);
        session.start_prompt();
        if let Some(token) = self.before_voice {
            session.eval_hidden(Input::Tokens(&[token]), |_, _| {})?;
        }
        session.eval_hidden(Input::Embeddings(rows), |_, _| {})?;
        let voice_end = session.tokens().len();
        let mut prompt_tokens = voice_end;
        let mut prompt_time = start.elapsed();
        let mut generate_time = Duration::ZERO;
        let mut wave_time = Duration::ZERO;

        // The noise of the flow, from llama.cpp's generator: a normal
        // distribution of a deviation of the root of the temperature, made
        // anew for each frame as llama.cpp makes it.
        let temperature = options.sampler.temperature.max(0.0);
        let mut generator = Mt19937::new(options.sampler.seed as u32);
        let mut noise = vec![0.0f32; synth.latent_width()];
        let n_ctx = session.n_ctx();
        let (mut samples, mut frames) = (Vec::new(), 0usize);
        let mut finish = Finish::End;
        let mut hidden = vec![0.0f32; width];
        'chunks: for (index, chunk) in self.chunks(&ids).into_iter().enumerate() {
            let begun = Instant::now();
            if index > 0 {
                session.truncate(voice_end);
            }
            let mut prompt = chunk.clone();
            prompt.push(self.audio_bos);
            if session.tokens().len() + prompt.len() >= n_ctx {
                return Err(Error::ContextFull {
                    n_ctx,
                    needed: session.tokens().len() + prompt.len() + 1,
                });
            }
            let last = prompt.len() - 1;
            session.eval_hidden(Input::Tokens(&prompt), |at, row| {
                if at == last {
                    hidden.copy_from_slice(row);
                }
            })?;
            session.start_answer();
            prompt_tokens += prompt.len();
            prompt_time += begun.elapsed();

            let begun = Instant::now();
            // The budget of frames, and those after the end: the pack's, or
            // the model's guess from the words of the whole text.
            let budget = ((chunk.len() as f64 / 3.0 + 2.0) * FRAME_RATE).ceil() as usize;
            let after = match self.frames_after_end {
                0 if words <= 4 => 5,
                0 => 3,
                pinned => pinned,
            };
            // Each chunk's latents go through a decoder of their own, as the
            // model's code and llama.cpp start one for each chunk.
            let (mut decoder, mut heard) = (synth.start(), 0);
            let (mut latents, mut ended) = (Vec::new(), None);
            let mut waited = Duration::ZERO;
            for step in 0.. {
                if temperature > 0.0 {
                    let mut normal = Normal::new(0.0, temperature.sqrt());
                    noise
                        .iter_mut()
                        .for_each(|value| *value = normal.sample(&mut generator));
                }
                let made = synth.step(projector, &hidden, &noise, PocketTts::STEPS)?;
                if made.end && ended.is_none() {
                    ended = Some(step);
                }
                if ended.is_some_and(|end| step >= end + after) || step >= budget {
                    break;
                }
                latents.extend_from_slice(&made.latent);
                frames += 1;
                if options.stream && latents.len() - heard >= STREAM_FRAMES * synth.latent_width() {
                    let begun = Instant::now();
                    samples.extend(synth.wave(projector, &mut decoder, &latents[heard..])?);
                    heard = latents.len();
                    waited += begun.elapsed();
                }
                if !report.tell(frames, &samples) {
                    finish = Finish::Canceled;
                }
                if options.max_tokens > 0 && frames >= options.max_tokens {
                    finish = Finish::Length;
                }
                if session.tokens().len() >= n_ctx {
                    finish = Finish::Context;
                }
                if finish != Finish::End {
                    break;
                }
                session.eval_hidden(Input::Embeddings(&made.row), |_, row| {
                    hidden.copy_from_slice(row)
                })?;
            }
            generate_time += begun.elapsed().saturating_sub(waited);
            let begun = Instant::now();
            if latents.len() > heard {
                samples.extend(synth.wave(projector, &mut decoder, &latents[heard..])?);
            }
            wave_time += waited + begun.elapsed();
            if finish != Finish::End {
                break 'chunks;
            }
        }
        session.rest();
        if samples.is_empty() {
            return Err(Error::invalid("the model said nothing"));
        }
        Ok(Spoken {
            samples,
            rate: MIMI_RATE,
            channels: 1,
            score: None,
            written: Codes {
                codes: Vec::new(),
                prompt_tokens,
                reused_tokens: 0,
                generated_tokens: frames,
                prompt_time,
                generate_time,
                finish,
            },
            wave_time,
        })
    }
}

/// The text as the model's code prepares it: no white space around, no line
/// breaks, each double space single (once, as Python's `replace` makes
/// them), commas for semicolons, a capital first and a full stop after a
/// last letter or digit; with eight spaces before a short text where the
/// pack pads one (`pad_short`). `None` for a text with nothing to say.
fn prepare(text: &str, pad_short: bool) -> Option<String> {
    let text = text.trim().replace(['\n', '\r'], " ").replace("  ", " ");
    let mut text = text.replace(';', ",");
    let first = text.chars().next()?;
    if first.is_lowercase() {
        let capital: String = first.to_uppercase().collect();
        text.replace_range(..first.len_utf8(), &capital);
    }
    // A letter or a number of Unicode's, as Python's `isalnum` sees them: a
    // vowel sign last, a mark, gets no full stop.
    if text
        .chars()
        .last()
        .is_some_and(|c| is_letter(c) || is_number(c))
    {
        text.push('.');
    }
    if pad_short && text.split_whitespace().count() < 5 {
        text.insert_str(0, "        ");
    }
    Some(text)
}

/// The file's own voices, `voice.<name>` tensors of rows of `width`, in
/// the order of their names.
fn named_voices(projector: &Projector, width: usize) -> Result<Vec<(String, Vec<f32>)>> {
    let mut named = Vec::new();
    for tensor in projector.gguf().tensors() {
        let Some(name) = tensor.name.strip_prefix("voice.") else {
            continue;
        };
        if tensor.cols() != width || tensor.n_elements() == 0 {
            return Err(Error::format(format!(
                "the voice '{name}' is not rows of {width}"
            )));
        }
        let rows = projector.vector(&tensor.name, tensor.n_elements())?;
        named.push((name.to_string(), rows));
    }
    named.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(named)
}

/// `ids` cut after each run of the tokens of `marks`, so that punctuation
/// stays with what it ends.
fn split_after(ids: &[u32], marks: &[u32]) -> Vec<Vec<u32>> {
    let mut pieces = Vec::new();
    let (mut start, mut after_mark) = (0, false);
    for (at, id) in ids.iter().enumerate() {
        let is_mark = marks.contains(id);
        if !is_mark && after_mark {
            pieces.push(ids[start..at].to_vec());
            start = at;
        }
        after_mark = is_mark;
    }
    pieces.push(ids[start..].to_vec());
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;

    #[test]
    fn a_text_is_prepared_as_the_model_prepares_it() {
        let cases = [
            ("  hello world\n", "Hello world."),
            ("one;  two", "One, two."),
            ("Already done!", "Already done!"),
            ("école ouverte", "École ouverte."),
            // A last letter of another script ends the text as well.
            ("नमस्ते दोस्त", "नमस्ते दोस्त."),
            ("a\r\nb", "A b."),
            // A vowel sign last is a mark, as Python sees it.
            ("नमस्ते दुनिया", "नमस्ते दुनिया"),
        ];
        for (text, prepared) in cases {
            assert_eq!(prepare(text, false).as_deref(), Some(prepared), "{text:?}");
        }
        assert_eq!(
            prepare("hi there", true).as_deref(),
            Some("        Hi there.")
        );
        assert_eq!(
            prepare("one two three four five", true).as_deref(),
            Some("One two three four five.")
        );
        assert_eq!(prepare(" \n ", false), None);
    }

    #[test]
    fn the_files_own_voices_go_by_name() {
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        builder.bool("clip.has_gen_audio_encoder", true);
        builder.string("clip.gen.audio.projector_type", "pockettts_gen");
        builder.tensor_f32("voice.zoe", &[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        builder.tensor_f32("voice.alba", &[2, 1], &[5.0, 6.0]);
        let projector =
            Projector::from_gguf(Gguf::from_bytes(builder.build()).unwrap(), 1).unwrap();
        let named = named_voices(&projector, 2).unwrap();
        let names: Vec<&str> = named.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["alba", "zoe"]);
        assert_eq!(named[1].1, [1.0, 2.0, 3.0, 4.0]);
        assert!(
            named_voices(&projector, 3).is_err(),
            "rows of another width"
        );
    }

    #[test]
    fn a_text_is_cut_after_its_punctuation() {
        // Marks 9 and 8 end sentences: a run of them stays with what it ends.
        let cut = split_after(&[1, 2, 9, 3, 9, 8, 4, 5], &[9, 8]);
        assert_eq!(cut, [vec![1, 2, 9], vec![3, 9, 8], vec![4, 5]]);
        assert_eq!(split_after(&[1, 2], &[9]), [vec![1, 2]]);
        assert_eq!(split_after(&[9, 1], &[9]), [vec![9], vec![1]]);
    }
}
