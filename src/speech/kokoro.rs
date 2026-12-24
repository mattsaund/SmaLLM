//! Kokoro: StyleTTS 2 with 82 million parameters. It writes nothing token
//! by token. Its "tts" template turns English into phonemes, an ALBERT
//! reads them at once, and the synthesizer of its mmproj file turns the
//! ALBERT's states and the style of a voice into the whole wave
//! (`media/synth/kokoro.rs`).
//!
//! The template is a port of misaki, Kokoro's own reader of English
//! (`speech/prompt.rs` renders it). A voice whose name starts with `b`, or
//! the language `en-gb`, reads British English. Voices of other languages
//! take phonemes, which pass through.
//!
//! Each character of the phonemes is a token. A long text is cut where a
//! sentence ends, or failing that at weaker breaks, so that a piece and its
//! two padding tokens fit the ALBERT's 512 places, and the pieces are
//! spoken one after another. A voice is a table of styles, one for each
//! length of a piece. This is llama.cpp's loop
//! (`kokoro_gen_audio_pipeline` in `tools/mtmd/mtmd-helper-gen.cpp`).

use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::{Codes, Options, Reporter, Spoken, TtsTemplate};
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::Projector;
use crate::media::synth::{Kokoro as Synth, Mt19937};
use crate::model::{Embedder, Model, Pooling};

/// Where a long text is cut, the strongest breaks first: the ends of
/// sentences, then colons, commas and long dashes (written as their code
/// point), then spaces.
const BREAKS: [&str; 4] = ["!.?…", ":;", ",\u{2014}", " "];

/// Kokoro's text model and its synthesizer.
#[derive(Clone)]
pub(super) struct Kokoro {
    synth: Arc<Synth>,
    template: Arc<TtsTemplate>,
    /// The ALBERT, which reads the tokens of a piece at once.
    reader: Arc<Mutex<Embedder>>,
    /// The token of each phoneme, by its character, sorted by character.
    phonemes: Arc<Vec<(char, u32)>>,
    /// The token that pads a piece on both sides.
    pad: u32,
    /// The most phonemes in a piece.
    longest: usize,
    /// The voice it speaks in, by its name, the language its template reads
    /// the text in, empty for the voice's own, and its pace.
    voice: String,
    language: String,
    speed: f32,
}

impl Kokoro {
    /// Kokoro's loop for `model`, which must be Kokoro's text model: an
    /// encoder whose states are as wide as the synthesizer reads, with a
    /// "tts" template.
    pub(super) fn new(model: &Arc<Model>, synth: Synth) -> Result<Kokoro> {
        if model.config().arch != "kokoro" || model.config().n_embd != synth.inputs() {
            return Err(Error::invalid(
                "Kokoro's synthesizer needs Kokoro's text model, whose states it reads",
            ));
        }
        let tokenizer = model.tokenizer();
        let text_of = |token: Option<u32>| {
            let text = token.map(|token| tokenizer.token_text(token));
            String::from_utf8_lossy(text.unwrap_or_default()).into_owned()
        };
        let (bos, eos) = (text_of(tokenizer.bos()), text_of(tokenizer.eos()));
        let template = TtsTemplate::of(model.gguf(), &bos, &eos)?
            .ok_or_else(|| Error::invalid("this model has no tts template to read text with"))?;
        let mut phonemes = Vec::new();
        for token in 0..tokenizer.n_tokens() as u32 {
            let text = std::str::from_utf8(tokenizer.token_text(token)).unwrap_or_default();
            let mut chars = text.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                if tokenizer.is_normal(token) {
                    phonemes.push((c, token));
                }
            }
        }
        // As llama.cpp's map, the last token of a character wins.
        phonemes.sort_by_key(|&(c, _)| c);
        phonemes.reverse();
        phonemes.dedup_by_key(|&mut (c, _)| c);
        phonemes.reverse();
        let reader = Embedder::with_pooling(Arc::clone(model), 0, Pooling::Each)?;
        let places = model.config().n_ctx_train.min(512);
        let voice = synth.voices().first().cloned();
        let voice = voice.ok_or_else(|| Error::invalid("this file has no voice to speak in"))?;
        Ok(Kokoro {
            synth: synth.into(),
            template: Arc::new(template),
            reader: Arc::new(Mutex::new(reader)),
            phonemes: Arc::new(phonemes),
            pad: tokenizer.bos().unwrap_or(0),
            longest: places.saturating_sub(2).max(1),
            voice,
            language: String::new(),
            speed: 1.0,
        })
    }

    /// The samples of speech for each frame of the predictor.
    pub(super) fn samples_per_token(&self) -> usize {
        self.synth.samples_per_frame()
    }

    /// The voices of the file, the default one first.
    pub(super) fn voices(&self) -> Vec<String> {
        self.synth.voices().to_vec()
    }

    /// Speaks from now on in the file's voice `name`, in any case.
    pub(super) fn set_voice(&mut self, name: &str) -> Result<()> {
        let voices = self.synth.voices();
        let found = voices.iter().find(|voice| voice.eq_ignore_ascii_case(name));
        self.voice = found.cloned().ok_or_else(|| {
            Error::invalid(format!(
                "this model has no voice '{name}': it has {}",
                voices.join(", ")
            ))
        })?;
        Ok(())
    }

    /// Reads the text in `language` from now on, such as `en` or `en-gb`.
    pub(super) fn set_language(&mut self, language: &str) {
        self.language = language.to_string();
    }

    /// Speaks at `speed` from now on, 1 for the voice's own pace.
    pub(super) fn set_speed(&mut self, speed: f32) {
        self.speed = speed;
    }

    /// The phonemes of `text`, as the template writes them for `voice`.
    pub(super) fn phonemes(&self, text: &str, language: &str, voice: &str) -> Result<String> {
        let prompt = self.template.render(text, language, voice, None)?;
        Ok(prompt.as_str().to_string())
    }

    /// The tokens of the phonemes. Characters the model has no token for
    /// are left out, as Kokoro's code leaves them out.
    pub(super) fn tokens(&self, phonemes: &str) -> Vec<u32> {
        phonemes
            .chars()
            .filter_map(|c| {
                let at = self.phonemes.binary_search_by_key(&c, |&(c, _)| c).ok()?;
                Some(self.phonemes[at].1)
            })
            .collect()
    }

    /// Whether `token` is one of the characters in `chars`.
    fn is_any(&self, token: u32, chars: &str) -> bool {
        self.phonemes
            .iter()
            .any(|&(c, known)| known == token && chars.contains(c))
    }

    /// The length of the piece that starts at `from`: all that is left if
    /// it fits, else up to the last of the strongest break that fits.
    fn piece(&self, tokens: &[u32], from: usize) -> usize {
        let left = tokens.len() - from;
        if left <= self.longest {
            return left;
        }
        for breaks in BREAKS {
            for length in (2..=self.longest).rev() {
                if self.is_any(tokens[from + length - 1], breaks) {
                    return length;
                }
            }
        }
        self.longest
    }

    /// Speaks `text` in its voice. The seed of `options` draws the noise of
    /// the source. `report` is told how many pieces are spoken after each,
    /// and says when to stop.
    pub(super) fn say(
        &self,
        projector: &Projector,
        text: &str,
        options: &Options,
        report: &mut Reporter<'_>,
    ) -> Result<Spoken> {
        let start = Instant::now();
        let phonemes = match options.raw {
            true => text.to_string(),
            false => self.phonemes(text, &self.language, &self.voice)?,
        };
        let tokens = self.tokens(&phonemes);
        if tokens.is_empty() {
            return Err(Error::invalid(
                "there is nothing to say: no phoneme the model knows",
            ));
        }
        let mut pieces = Vec::new();
        let mut at = 0;
        while at < tokens.len() {
            let length = self.piece(&tokens, at);
            pieces.push(&tokens[at..at + length]);
            at += length;
            // A piece does not start with a space.
            while at < tokens.len() && self.is_any(tokens[at], " ") {
                at += 1;
            }
        }
        let prompt_time = start.elapsed();
        let start = Instant::now();
        let mut rng = Mt19937::new(options.sampler.seed as u32);
        let (mut samples, mut finish) = (Vec::new(), Finish::End);
        let mut reader = self.reader.lock().unwrap_or_else(|p| p.into_inner());
        for (index, piece) in pieces.iter().enumerate() {
            let mut padded = Vec::with_capacity(piece.len() + 2);
            padded.push(self.pad);
            padded.extend_from_slice(piece);
            padded.push(self.pad);
            let states = reader.embed(&padded)?;
            let style = self.synth.style(projector, &self.voice, piece.len())?;
            let wave = self
                .synth
                .wave(projector, &padded, &style, &states, self.speed, &mut rng)?;
            samples.extend_from_slice(&wave);
            if !report.tell(index + 1, &samples) {
                finish = Finish::Canceled;
                break;
            }
        }
        Ok(Spoken {
            samples,
            rate: self.synth.rate(),
            channels: 1,
            score: None,
            written: Codes {
                codes: tokens,
                prompt_tokens: phonemes.chars().count(),
                reused_tokens: 0,
                generated_tokens: 0,
                prompt_time,
                generate_time: std::time::Duration::ZERO,
                finish,
            },
            wave_time: start.elapsed(),
        })
    }
}
