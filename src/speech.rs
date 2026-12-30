//! Text to speech with OuteTTS 0.2 and 0.3, as llama.cpp's `tts` tool did it
//! until August 2026, when the tool moved to other models.
//!
//! A text model of OuteTTS writes the sound of words as the tokens `<|0|>`,
//! `<|1|>` and so on, the codes that WavTokenizer's
//! [vocoder](crate::model::Vocoder) reads. Its prompt shows it how a
//! [`Speaker`] said other words:
//!
//! ```text
//! <|im_start|>
//! <|text_start|>the<|text_sep|>overall<|text_sep|>...lovely<|text_sep|>hello<|text_sep|>world<|text_end|>
//! <|audio_start|>
//! the<|t_0.08|><|code_start|><|257|><|740|><|636|><|913|><|788|><|1703|><|code_end|>
//! ...
//! lovely<|t_0.56|><|code_start|><|634|>...<|1677|><|code_end|>
//! ```
//!
//! The model goes on with a line like these for each word after the
//! speaker's, here "hello" and "world", and then `<|audio_end|>`. The codes
//! of those lines go to the vocoder, and its wave is the speech. OuteTTS 0.3
//! puts `<|space|>` between words and after the codes of each, and has no
//! `<|code_start|>`. Its file names `outetts-0.3` as its chat template.
//!
//! The pieces of the prompt are tokenized one by one, as llama.cpp did, and
//! its text is cleaned up the same way (`text.rs`).
//!
//! Other models speak through the synthesizer of their mmproj file, as
//! llama.cpp's `llama-tts` runs them: [`Voice`] (`voice.rs`), with a loop
//! for each family in a file of its name: Soprano's is in `soprano.rs`,
//! Kokoro's in `kokoro.rs`, and so on. LFM3-Omni also answers a conversation,
//! in text and speech by turns ([`Voice::reply`], `reply.rs`). Moshi listens
//! as it speaks, and its loop is a [`Listener`] (`moshi.rs`).

mod chatterbox;
mod clean;
mod drama3;
mod fish;
mod kokoro;
mod lfm3;
mod moshi;
mod music3;
mod pocket;
mod prompt;
mod qwen3tts;
mod reply;
mod reverb;
mod reverbtext;
mod soprano;
mod speaker;
mod text;
mod tinyvoca;
mod turns;
mod voice;
mod voxcpm2;
mod yue2;
mod zonos3;

pub use moshi::{Answer, Exchange, Listener, Said};
pub use prompt::{Sounds, TtsTemplate};
pub use reply::{Form, Reply};
pub use speaker::Speaker;
pub use voice::Voice;

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::model::{Model, Session, Vocoder};
use crate::pulse;
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::Tokenizer;

/// The two prompts of OuteTTS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    V02,
    V03,
}

impl Version {
    /// What comes between the words of the text.
    fn separator(self) -> &'static str {
        match self {
            Version::V02 => "<|text_sep|>",
            Version::V03 => "<|space|>",
        }
    }
}

/// How speech is written.
#[derive(Clone, Debug)]
pub struct Options {
    /// How each token is picked. By default, as llama.cpp's tool did: one of
    /// the four most likely, as likely as the model says.
    pub sampler: SamplerConfig,
    /// The most tokens to write, zero for as many as the context holds.
    pub max_tokens: usize,
    /// Start each word with the first token of the word it should be, so
    /// that none is left out or made up. llama.cpp's guide tokens.
    pub guide: bool,
    /// The steps in which a synthesizer turns noise into sound, or the main
    /// passes in which Reverb decides its codes, zero for as many as the
    /// model's own code takes. Fewer are faster, and the sound is less
    /// accurate. YuE2, MiniMax Music 3, VoxCPM2 and Reverb have a choice.
    pub steps: usize,
    /// How far the first three of those are steered away from what they make
    /// of a text that says nothing: 1 for not at all, and zero for as far as
    /// their own code has it.
    pub guidance: f32,
    /// Make the sound while the rest is still written, so that it can be
    /// heard early ([`Progress`]). That takes a little more work than making
    /// it all at the end. A voice whose synthesizer needs the whole speech at
    /// once makes it at the end even so.
    pub stream: bool,
    /// Take the text for what the model's own template would have written of
    /// it, and give it to the model as it is. For Kokoro and tiny-voca those
    /// are phonemes, and for a song the whole prompt. It changes nothing for
    /// a model without a template.
    pub raw: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            sampler: SamplerConfig {
                temperature: 1.0,
                top_k: 4,
                top_p: 1.0,
                min_p: 0.0,
                ..SamplerConfig::default()
            },
            max_tokens: 4096,
            guide: false,
            steps: 0,
            guidance: 0.0,
            stream: false,
            raw: false,
        }
    }
}

/// How far some speech is, which a [`Voice`] tells after each token.
#[derive(Clone, Copy, Debug)]
pub struct Progress<'a> {
    /// The tokens of speech there are, or the pieces of the text that are
    /// spoken.
    pub tokens: usize,
    /// The sound that came since the last call. All of it comes this way, the
    /// last when the speech is over.
    pub samples: &'a [f32],
}

/// Who listens to a voice, and what they heard of it. The loops of the
/// families report to it.
struct Reporter<'a> {
    listen: &'a mut dyn FnMut(Progress<'_>) -> bool,
    tokens: usize,
    /// How many samples were heard.
    heard: usize,
}

impl<'a> Reporter<'a> {
    fn new(listen: &'a mut dyn FnMut(Progress<'_>) -> bool) -> Reporter<'a> {
        Reporter {
            listen,
            tokens: 0,
            heard: 0,
        }
    }

    /// Tells that there are `tokens`, and of the sound in `samples`, all there
    /// is so far, what is new. Empty where none is made yet. False means to
    /// stop.
    fn tell(&mut self, tokens: usize, samples: &[f32]) -> bool {
        let new = samples.get(self.heard..).unwrap_or_default();
        self.heard = self.heard.max(samples.len());
        pulse::has_written(tokens.saturating_sub(self.tokens));
        self.tokens = tokens;
        (self.listen)(Progress {
            tokens,
            samples: new,
        })
    }

    /// Tells the rest of the sound, now that all of it is in `samples`.
    fn end(&mut self, samples: &[f32]) {
        if samples.len() > self.heard {
            self.tell(self.tokens, samples);
        }
    }
}

/// The codes of some speech, and how they were written.
#[derive(Clone, Debug)]
pub struct Codes {
    /// Each a frame of sound for the vocoder.
    pub codes: Vec<u32>,
    pub prompt_tokens: usize,
    /// Tokens of the prompt that the session had read already.
    pub reused_tokens: usize,
    pub generated_tokens: usize,
    pub prompt_time: Duration,
    pub generate_time: Duration,
    pub finish: Finish,
}

/// Speech, and how it was made.
#[derive(Clone, Debug)]
pub struct Spoken {
    /// The wave, between -1 and 1. Where it has several channels, their
    /// samples alternate.
    pub samples: Vec<f32>,
    /// Samples a second, of each channel.
    pub rate: u32,
    /// The channels: one, or two for stereo.
    pub channels: u16,
    /// The score of a song, in ABC notation, which YuE2 writes first.
    pub score: Option<String>,
    /// What the model wrote.
    pub written: Codes,
    /// The vocoder's time, and that of the wave.
    pub wave_time: Duration,
}

impl Spoken {
    /// How long the speech lasts, in seconds.
    pub fn seconds(&self) -> f64 {
        let frames = self.samples.len() / usize::from(self.channels.max(1));
        frames as f64 / self.rate.max(1) as f64
    }
}

/// What a model of OuteTTS needs to speak.
pub struct Speech {
    model: Arc<Model>,
    version: Version,
    speaker: Speaker,
    /// The token of code 0. The others follow it in order.
    first_code: u32,
    /// How many codes both the model and the vocoder know.
    codes: u32,
    /// The tokens of a line end and of the end of the sound.
    line: u32,
    audio_end: u32,
}

impl Speech {
    /// Whether `model` is one of OuteTTS's: its vocabulary has the tokens of
    /// the prompt above.
    pub fn is_in(model: &Model) -> bool {
        let tokenizer = model.tokenizer();
        let names = [
            "<|text_start|>",
            "<|text_end|>",
            "<|audio_start|>",
            "<|audio_end|>",
        ];
        names
            .iter()
            .chain(&["<|0|>"])
            .all(|name| tokenizer.find(name.as_bytes()).is_some())
    }

    /// What `model` needs to speak through `vocoder`, as `speaker` does, or
    /// as OuteTTS's default speaker does.
    pub fn new(model: Arc<Model>, vocoder: &Vocoder, speaker: Option<Speaker>) -> Result<Speech> {
        if !Speech::is_in(&model) {
            return Err(Error::invalid(
                "this model does not speak: it is not one of OuteTTS's, which write codes of sound",
            ));
        }
        let tokenizer = model.tokenizer();
        let find = |name: &str| tokenizer.find(name.as_bytes()).unwrap_or_default();
        let first_code = find("<|0|>");
        let mut codes = 0;
        while (codes as usize) < vocoder.codes()
            && tokenizer.token_text(first_code + codes) == format!("<|{codes}|>").as_bytes()
        {
            codes += 1;
        }
        let version = match model.chat_template() {
            Some("outetts-0.3") => Version::V03,
            _ => Version::V02,
        };
        let needed = match version {
            Version::V02 => ["<|code_start|>", "<|code_end|>", "<|text_sep|>"],
            Version::V03 => ["<|space|>"; 3],
        };
        if needed
            .iter()
            .any(|name| tokenizer.find(name.as_bytes()).is_none())
        {
            return Err(Error::unsupported(
                "this version of OuteTTS: its vocabulary lacks tokens of the prompt",
            ));
        }
        let speaker = speaker.unwrap_or_default();
        if speaker.largest_code().is_some_and(|code| code >= codes) {
            return Err(Error::invalid(format!(
                "the speaker has codes that the model and the vocoder do not both know: there are {codes}"
            )));
        }
        let line = tokenizer.encode("\n", false, true);
        Ok(Speech {
            version,
            speaker,
            first_code,
            codes,
            line: line.first().copied().unwrap_or_default(),
            audio_end: find("<|audio_end|>"),
            model,
        })
    }

    /// Which prompt the model takes.
    pub fn version(&self) -> Version {
        self.version
    }

    /// The prompt that has the model speak `text`. An error if no word of it
    /// is left once it is cleaned up: only English letters and numbers are.
    pub fn prompt(&self, text: &str) -> Result<Vec<u32>> {
        let words = text::words(text);
        if words.is_empty() {
            return Err(Error::invalid(
                "there is nothing to say: OuteTTS reads English letters and numbers",
            ));
        }
        let tokenizer = self.model.tokenizer();
        let mut tokens = tokenizer.encode("<|im_start|>\n", true, true);
        for piece in [
            self.speaker.text(self.version),
            words.join(self.version.separator()),
            "<|text_end|>\n".to_string(),
            self.speaker.sound(self.version),
        ] {
            tokens.extend(tokenizer.encode(&piece, false, true));
        }
        Ok(tokens)
    }

    /// The first token of each word of `text`, after that of a line end:
    /// what the guide tokens of [`Options::guide`] are.
    fn guides(&self, tokenizer: &Tokenizer, text: &str) -> VecDeque<u32> {
        let words = text::words(text);
        let first = |word: &String| tokenizer.encode(word, false, true).first().copied();
        let words = words.iter().filter_map(first);
        std::iter::once(self.line).chain(words).collect()
    }

    /// The code that `token` stands for, if it is one.
    fn code(&self, token: u32) -> Option<u32> {
        let code = token.checked_sub(self.first_code)?;
        (code < self.codes).then_some(code)
    }

    /// Speaks `text`: [`codes`](Self::codes) and then [`wave`](Self::wave).
    pub fn speak(
        &self,
        session: &mut Session,
        vocoder: &mut Vocoder,
        text: &str,
        options: &Options,
        on_code: impl FnMut(usize) -> bool,
    ) -> Result<Spoken> {
        let written = self.codes(session, text, options, on_code)?;
        self.wave(vocoder, written)
    }

    /// The codes of `text`, which the model writes in `session`. That goes on
    /// from what it holds of the prompt. `on_code` is told how many codes
    /// there are after each one, and returning false stops there.
    pub fn codes(
        &self,
        session: &mut Session,
        text: &str,
        options: &Options,
        mut on_code: impl FnMut(usize) -> bool,
    ) -> Result<Codes> {
        if !Arc::ptr_eq(session.model(), &self.model) {
            return Err(Error::invalid("the session runs another model"));
        }
        let prompt = self.prompt(text)?;
        let n_ctx = session.n_ctx();
        if prompt.len() >= n_ctx {
            return Err(Error::ContextFull {
                n_ctx,
                needed: prompt.len() + 1,
            });
        }
        let start = Instant::now();
        let shared = session.tokens().iter().zip(&prompt);
        let shared = shared.take_while(|(have, want)| have == want).count();
        session.truncate(shared.min(prompt.len() - 1));
        let reused = session.tokens().len();
        pulse::reads(prompt.len(), reused);
        session.start_prompt();
        session.eval(&prompt[reused..])?;
        session.start_answer();
        let prompt_time = start.elapsed();

        let start = Instant::now();
        let tokenizer = self.model.tokenizer();
        let mut sampler = Sampler::for_tokenizer(options.sampler.clone(), tokenizer);
        let mut guides = match options.guide {
            true => self.guides(tokenizer, text),
            false => VecDeque::new(),
        };
        let mut after_line = true;
        let (mut codes, mut generated) = (Vec::new(), 0);
        let finish = loop {
            if options.max_tokens > 0 && generated >= options.max_tokens {
                break Finish::Length;
            }
            let mut token = sampler.sample(session.logits(), session.tokens());
            sampler.accept();
            // A word starts after a line end, and its first token is known.
            let ends = tokenizer.is_end(token) || token == self.audio_end;
            if after_line && !ends && !tokenizer.is_control(token) {
                token = guides.pop_front().unwrap_or(token);
            }
            after_line = token == self.line;
            generated += 1;
            pulse::has_written(1);
            if ends {
                break Finish::End;
            }
            if let Some(code) = self.code(token) {
                codes.push(code);
                if !on_code(codes.len()) {
                    break Finish::Canceled;
                }
            }
            if session.tokens().len() >= n_ctx {
                break Finish::Context;
            }
            session.eval(&[token])?;
        };
        session.rest();
        if codes.is_empty() {
            return Err(Error::invalid("the model wrote no codes of sound"));
        }
        Ok(Codes {
            codes,
            prompt_tokens: prompt.len(),
            reused_tokens: reused,
            generated_tokens: generated,
            prompt_time,
            generate_time: start.elapsed(),
            finish,
        })
    }

    /// The wave of what the model wrote, which `vocoder` makes. The first
    /// quarter second is quiet, as llama.cpp's tool made it.
    pub fn wave(&self, vocoder: &mut Vocoder, written: Codes) -> Result<Spoken> {
        let start = Instant::now();
        let mut samples = vocoder.wave(&written.codes)?;
        let rate = vocoder.sample_rate();
        let quiet = (rate as usize / 4).min(samples.len());
        samples[..quiet].fill(0.0);
        Ok(Spoken {
            samples,
            rate,
            channels: 1,
            score: None,
            written,
            wave_time: start.elapsed(),
        })
    }
}
