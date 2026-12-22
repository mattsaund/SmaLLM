//! Qwen3-TTS: its talker, a language model that SmaLLM runs as `qwen3tts`,
//! picks the first code of each frame, and the code predictor of its
//! synthesizer picks the other 15 (`media/synth/qwen3tts.rs`). The decoder
//! there makes 1,920 samples at 24 kHz of each frame.
//!
//! The talker reads rows, not tokens: each row the sum of a row of its text
//! table and one of its codes, as `Model::token_row` gives them. The
//! prompt, as llama.cpp's loop builds it (`qwen3tts_gen_audio_pipeline` in
//! `tools/mtmd/mtmd-helper-gen.cpp`), and the model's code where its
//! `non_streaming_mode` is on:
//!
//! ```text
//! <|im_start|> assistant \n               a row of the text table each
//! <tts_pad> + <|codec_think|>
//! <tts_pad> + <|codec_think_bos|>
//! <tts_pad> + <|codec_language_english|>
//! <tts_pad> + <|codec_think_eos|>
//! <tts_pad> + the row of the voice         where there is a voice to clone
//! <tts_text_bos> + <|codec_pad|>
//! each token of the recording's words + <|codec_pad|>   where they are known
//! each token of the text + <|codec_pad|>
//! <tts_text_eod> + <|codec_pad|>
//! <tts_pad> + <|codec_bos|>
//! <tts_pad> + the row of each frame of the recording    where they are known
//! ```
//!
//! The talker then picks a code, the code predictor makes the rest of the
//! frame and the row the talker reads next, to which `<tts_pad>` is added,
//! until the talker picks `<|codec_eos_token|>`.
//!
//! The talker draws as the model's `generate` does: at a temperature of
//! 0.9 from the best 50, a repetition penalty of 1.05 on the codes it wrote,
//! never one of the last 1,024 codes of its table but the end, and the end
//! not before its third code. The model's code for this Base model feeds
//! the text a token a frame by default instead (`non_streaming_mode` off),
//! as it clones voices. This puts the whole text in the prompt, as its
//! other modes and llama.cpp do.
//!
//! The row of a voice comes from the encoder of speakers beside the
//! synthesizer (`media/synth/ecapa.rs`), the model's `x_vector_only_mode`.
//! Its other mode, which its code calls ICL, also reads the words of the
//! recording and its frames, as if the talker had just spoken them. It goes
//! on in that voice, and so does the decoder, whose first samples follow the
//! recording's last. That takes a file with the codec's encoder. Without a
//! voice the Base model makes one up, another one for each seed.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{Codes, Options, Reporter, Spoken};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::synth::{self, CodeSampling, DacState, MIMI_RATE, Mt19937, uniform_f32};
use crate::media::{Kind, Projector};
use crate::model::{Input, Model, Session};
use crate::sampler::{Sampler, SamplerConfig};

/// The most frames the talker writes, as the model's generation config
/// allows: 11 minutes of speech.
const MOST_FRAMES: usize = 8192;

/// The frames that are made into sound at a time where it is heard as it
/// comes, two thirds of a second.
const STREAM_FRAMES: usize = 8;

/// The codes of the first codebook, which the talker's table starts with.
/// Its last 1,024 codes are its control tokens.
const CODES: u32 = 2048;
const CONTROLS: u32 = 1024;

/// Qwen3-TTS's talker and its synthesizer.
#[derive(Clone)]
pub(super) struct Qwen3Tts {
    synth: Arc<synth::Qwen3Tts>,
    /// The talker's token of code 0, and of its control tokens.
    codec_0: u32,
    codec_eos: u32,
    codec_pad: u32,
    codec_bos: u32,
    think: u32,
    think_bos: u32,
    think_eos: u32,
    /// The token of the language it speaks.
    language: u32,
    /// The text tokens around the text.
    tts_pad: u32,
    tts_bos: u32,
    tts_eos: u32,
    /// The row of the voice to speak in, empty where the model makes it up.
    voice: Vec<f32>,
    /// The recording that the talker goes on from, where its words are known.
    recording: Option<Arc<Recording>>,
}

/// A recording and its words, as the talker reads them.
struct Recording {
    /// The tokens of the words.
    words: Vec<u32>,
    /// The row of each frame.
    rows: Vec<f32>,
    /// The codec's decoder after the frames.
    decoder: DacState,
}

/// The languages Qwen3-TTS speaks: their codes, and their names in its
/// tokens.
const LANGUAGES: [(&str, &str); 10] = [
    ("en", "english"),
    ("zh", "chinese"),
    ("ja", "japanese"),
    ("ko", "korean"),
    ("de", "german"),
    ("fr", "french"),
    ("ru", "russian"),
    ("pt", "portuguese"),
    ("es", "spanish"),
    ("it", "italian"),
];

impl Qwen3Tts {
    /// Qwen3-TTS's loop for `model`, which must be its talker: its
    /// vocabulary has the control tokens of the prompt, and its rows are as
    /// wide as the synthesizer reads them.
    pub(super) fn new(model: &Model, synth: Box<synth::Qwen3Tts>) -> Result<Qwen3Tts> {
        let width = model.config().n_embd;
        if synth.width() != width {
            return Err(Error::invalid(format!(
                "this synthesizer reads rows {} wide, and the model's are {width}: they are not \
                 made for each other",
                synth.width()
            )));
        }
        let tokenizer = model.tokenizer();
        let find = |name: &str| {
            tokenizer.find(name.as_bytes()).ok_or_else(|| {
                Error::invalid(format!(
                    "this model has no {name} token: Qwen3-TTS's synthesizer needs its talker"
                ))
            })
        };
        let codec_0 = find("<|codec_0|>")?;
        if codec_0 as usize + (CODES + CONTROLS) as usize > model.config().n_vocab {
            return Err(Error::invalid(
                "the talker's codes do not fit its vocabulary",
            ));
        }
        Ok(Qwen3Tts {
            codec_0,
            codec_eos: find("<|codec_eos_token|>")?,
            codec_pad: find("<|codec_pad|>")?,
            codec_bos: find("<|codec_bos|>")?,
            think: find("<|codec_think|>")?,
            think_bos: find("<|codec_think_bos|>")?,
            think_eos: find("<|codec_think_eos|>")?,
            language: find("<|codec_language_english|>")?,
            tts_pad: find("<tts_pad>")?,
            tts_bos: find("<tts_text_bos>")?,
            tts_eos: find("<tts_text_eod>")?,
            synth: synth.into(),
            voice: Vec::new(),
            recording: None,
        })
    }

    /// Speaks from now on in the voice of `sound`, a recording of it, which
    /// the encoder of speakers beside the synthesizer makes a row of. Where
    /// the words `said` in it are given, the talker goes on from them, which
    /// takes a file that reads the recording's codes.
    pub(super) fn clone_voice(
        &mut self,
        model: &Model,
        projector: &Projector,
        sound: &Sound,
        said: &str,
    ) -> Result<()> {
        let encoder = projector.settings(Kind::Sound);
        if encoder.map(|settings| settings.projector.as_str()) != Some("qwen3tts_spkenc") {
            return Err(Error::invalid(
                "this file has no encoder of speakers to clone a voice with",
            ));
        }
        let ecapa = synth::Ecapa::bind(projector)?;
        if ecapa.width() != self.synth.width() {
            return Err(Error::format(
                "the speaker encoder's row is not as wide as the model's",
            ));
        }
        let recording = match said.trim() {
            "" => None,
            said => Some(Arc::new(self.recording(model, projector, sound, said)?)),
        };
        self.voice = ecapa.embed(projector, sound)?;
        self.recording = recording;
        Ok(())
    }

    /// What the talker and the decoder take of `sound`, someone who says
    /// `said`.
    fn recording(
        &self,
        model: &Model,
        projector: &Projector,
        sound: &Sound,
        said: &str,
    ) -> Result<Recording> {
        if !synth::Qwen3Tts::reads_sound(projector) {
            return Err(Error::unsupported(
                "the words of a recording, with a synthesizer file that has no encoder for the \
                 recording's codes (files made by a recent converter have it)",
            ));
        }
        let words = model.tokenizer().encode_parts(
            &[
                ("<|im_start|>assistant\n", true),
                (said, false),
                ("<|im_end|>\n", true),
            ],
            false,
        );
        if words.len() < 6 {
            return Err(Error::invalid(
                "the words of the recording make too few tokens",
            ));
        }
        let sound = sound.at_rate(MIMI_RATE);
        let codes = self.synth.codes_of(projector, &sound.samples)?;
        let codec = self.synth.codec();
        let frames = codes.chunks_exact(codec.groups());
        let rows = frames.flat_map(|codes| self.synth.row(projector, codes));
        let rows = rows.collect();
        let mut decoder = codec.state();
        codec.decode(projector, &mut decoder, &codes)?;
        Ok(Recording {
            words: words[3..words.len() - 2].to_vec(),
            rows,
            decoder,
        })
    }

    /// Speaks `language` from now on, by its code or its English name.
    pub(super) fn set_language(&mut self, model: &Model, language: &str) -> Result<()> {
        let asked = language.to_ascii_lowercase();
        let named = LANGUAGES
            .iter()
            .find(|(code, name)| asked == *code || asked == *name);
        let token = named.and_then(|(_, name)| {
            let token = format!("<|codec_language_{name}|>");
            model.tokenizer().find(token.as_bytes())
        });
        self.language = token.ok_or_else(|| {
            let codes: Vec<&str> = LANGUAGES.iter().map(|(code, _)| *code).collect();
            Error::invalid(format!(
                "Qwen3-TTS does not speak '{language}': it speaks {}",
                codes.join(", ")
            ))
        })?;
        Ok(())
    }

    /// How the model's `generate` has the talker pick its codes: at a
    /// temperature of 0.9 from the best 50, with a repetition penalty of
    /// 1.05 on every code it wrote.
    pub(super) fn options() -> Options {
        Options {
            sampler: SamplerConfig {
                temperature: 0.9,
                top_k: 50,
                top_p: 1.0,
                min_p: 0.0,
                repeat_penalty: 1.05,
                repeat_last_n: usize::MAX,
                ..SamplerConfig::default()
            },
            max_tokens: 0,
            ..Options::default()
        }
    }

    /// The samples of speech for each code the talker writes.
    pub(super) fn samples_per_token(&self) -> usize {
        self.synth.codec().samples_per_frame()
    }

    /// The rows of the prompt that has the talker speak `text`.
    fn prompt(&self, model: &Model, text: &str) -> Result<Vec<f32>> {
        let text = text.trim();
        if text.is_empty() {
            return Err(Error::invalid("there is nothing to say"));
        }
        let ids = model.tokenizer().encode_parts(
            &[
                ("<|im_start|>assistant\n", true),
                (text, false),
                ("<|im_end|>\n<|im_start|>assistant\n", true),
            ],
            false,
        );
        if ids.len() < 9 {
            return Err(Error::invalid("the text makes too few tokens"));
        }
        let width = model.config().n_embd;
        let recorded = self.recording.as_deref();
        let words = recorded.map_or(&[][..], |recording| &recording.words);
        let frames = recorded.map_or(&[][..], |recording| &recording.rows);
        let mut rows = Vec::with_capacity((ids.len() + 7 + words.len()) * width + frames.len());
        // A row of the text table, with one of a code or of the voice added.
        let mut push = |token: u32, added: &[f32]| -> Result<()> {
            let row = model.token_row(token)?;
            rows.extend(row.iter().zip(added).map(|(x, y)| x + y));
            Ok(())
        };
        let nothing = vec![0.0; width];
        for &id in &ids[..3] {
            push(id, &nothing)?;
        }
        for code in [self.think, self.think_bos, self.language, self.think_eos] {
            push(self.tts_pad, &model.token_row(code)?)?;
        }
        if !self.voice.is_empty() {
            push(self.tts_pad, &self.voice)?;
        }
        let silent = model.token_row(self.codec_pad)?;
        push(self.tts_bos, &silent)?;
        for &id in words.iter().chain(&ids[3..ids.len() - 5]) {
            push(id, &silent)?;
        }
        push(self.tts_eos, &silent)?;
        push(self.tts_pad, &model.token_row(self.codec_bos)?)?;
        for frame in frames.chunks_exact(width) {
            push(self.tts_pad, frame)?;
        }
        Ok(rows)
    }

    /// Speaks `text` in `session`. `report` is told how many frames there are
    /// after each, and says when to stop. A temperature of zero picks the
    /// best code everywhere, the code predictor's too.
    pub(super) fn speak(
        &self,
        session: &mut Session,
        projector: &Projector,
        text: &str,
        options: &Options,
        report: &mut Reporter<'_>,
    ) -> Result<Spoken> {
        let model = Arc::clone(session.model());
        let width = model.config().n_embd;
        let rows = self.prompt(&model, text)?;
        let n_prompt = rows.len() / width;
        let n_ctx = session.n_ctx();
        if n_prompt >= n_ctx {
            return Err(Error::ContextFull {
                n_ctx,
                needed: n_prompt + 1,
            });
        }
        let start = Instant::now();
        // Rows of sums are no tokens to share with what the session holds.
        session.truncate(0);
        let mut state = vec![0.0f32; width];
        session.start_prompt();
        session.eval_hidden(Input::Embeddings(&rows), |index, row| {
            if index == n_prompt - 1 {
                state.copy_from_slice(row);
            }
        })?;
        session.start_answer();
        let prompt_time = start.elapsed();

        let start = Instant::now();
        let mut sampler = Sampler::for_tokenizer(options.sampler.clone(), model.tokenizer());
        let greedy = options.sampler.temperature <= 0.0;
        let frame_sampling = match greedy {
            true => CodeSampling::GREEDY,
            false => synth::Qwen3Tts::SAMPLING,
        };
        // The code predictor's numbers, as llama.cpp draws them for it.
        let mut rng = Mt19937::new(options.sampler.seed as u32);
        let mut draw = || uniform_f32(&mut rng, 0.0, 1.0);
        let overlay = model.token_row(self.tts_pad)?;
        let most = match options.max_tokens {
            0 => MOST_FRAMES,
            most => most.min(MOST_FRAMES),
        };
        let (mut written, mut codes) = (Vec::new(), Vec::new());
        let codec = self.synth.codec();
        let recorded = self.recording.as_deref();
        let decoder = recorded.map(|recording| recording.decoder.clone());
        let (mut decoder, mut heard) = (decoder.unwrap_or_else(|| codec.state()), 0);
        let (mut samples, mut wave_time) = (Vec::new(), Duration::ZERO);
        let finish = loop {
            if written.len() >= most {
                break Finish::Length;
            }
            let mut logits = session.logits_of(&state)?;
            // The talker's control codes but the end are never picked, nor
            // the end before a third code.
            let controls =
                (self.codec_0 + CODES) as usize..(self.codec_0 + CODES + CONTROLS) as usize;
            for (token, logit) in logits[controls].iter_mut().enumerate() {
                let token = self.codec_0 + CODES + token as u32;
                if token != self.codec_eos || written.len() < 2 {
                    *logit = f32::NEG_INFINITY;
                }
            }
            let token = sampler.sample(&logits, &written);
            sampler.accept();
            if token == self.codec_eos || model.tokenizer().is_end(token) {
                break Finish::End;
            }
            let Some(code0) = token.checked_sub(self.codec_0).filter(|&c| c < CODES) else {
                return Err(Error::invalid(format!(
                    "the talker wrote token {token}, which is no code of speech"
                )));
            };
            written.push(token);
            let frame = self
                .synth
                .frame(projector, &state, code0, &frame_sampling, &mut draw)?;
            codes.extend_from_slice(&frame.codes);
            if options.stream && codes.len() - heard >= STREAM_FRAMES * codec.groups() {
                let start = Instant::now();
                samples.extend(codec.decode(projector, &mut decoder, &codes[heard..])?);
                heard = codes.len();
                wave_time += start.elapsed();
            }
            if !report.tell(written.len(), &samples) {
                break Finish::Canceled;
            }
            if session.tokens().len() >= n_ctx {
                break Finish::Context;
            }
            let mut row = frame.row;
            row.iter_mut().zip(&overlay).for_each(|(x, y)| *x += y);
            session.eval_hidden(Input::Embeddings(&row), |_, hidden| {
                state.copy_from_slice(hidden)
            })?;
        };
        session.rest();
        let generate_time = start.elapsed().saturating_sub(wave_time);
        if written.is_empty() {
            return Err(Error::invalid("the talker wrote no speech"));
        }
        let start = Instant::now();
        if codes.len() > heard {
            samples.extend(codec.decode(projector, &mut decoder, &codes[heard..])?);
        }
        wave_time += start.elapsed();
        let generated = written.len() + usize::from(matches!(finish, Finish::End));
        Ok(Spoken {
            samples,
            rate: synth::format_of("qwen3tts_gen").map_or(24_000, |(rate, _)| rate),
            channels: 1,
            score: None,
            written: Codes {
                codes: written,
                prompt_tokens: n_prompt,
                reused_tokens: 0,
                generated_tokens: generated,
                prompt_time,
                generate_time,
                finish,
            },
            wave_time,
        })
    }
}
