//! Moshi's loop: a model that listens and speaks at once, a frame every
//! 80 ms. Hibiki, made like Moshi, says in English what it hears in French.
//!
//! Each frame, the language model reads one row: the row of the text token
//! it wrote last, the rows of the codes it heard (`media/synth/moshi.rs`),
//! and those of the codes it spoke last. The first frame reads
//! `<|text_start|>`, into whose row llama.cpp's converter folded the initial
//! codes of what the model says. The code of meaning of what it hears is
//! read in its own frame, and those of sound two frames later, the initial
//! codes until then, as Moshi's delays have them, so the first frame's code
//! of meaning is never read. The model then writes a text token, and its
//! depformer draws the frame's codes of what it says. Those have the same
//! delays: a frame's code of meaning comes two frames before its codes of
//! sound, so each frame is said once its codes of sound are drawn, and the
//! rows of the first two frames' codes of sound are those of the initial
//! codes.
//!
//! This is llama.cpp's loop (`mtmd_audio_stream_moshi` in
//! `tools/mtmd/mtmd.cpp`, `moshi_gen_audio_pipeline` in
//! `tools/mtmd/mtmd-helper-gen.cpp` and the duplex frames of
//! `tools/server/server-realtime.cpp`), run on a recording. The text tokens
//! are drawn as the file's own settings say, and the codes as the model's
//! code draws them, with llama.cpp's random numbers. At a temperature of
//! zero, both are the most likely ones.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

use super::{Codes, Options, Spoken};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::Projector;
use crate::media::synth::{MIMI_RATE, Moshi, MoshiEar, Mt19937, Synth, uniform_f32};
use crate::model::{Input, Model, Session};
use crate::sampler::{Sampler, SamplerConfig};

/// Frames that the codes of sound come after the code of meaning, for what
/// the model hears and what it says (Hibiki's `delays`).
const DELAY: usize = 2;

/// A model that answers what it hears as it hears it, and the ear and voice
/// of its mmproj file.
pub struct Listener {
    model: Arc<Model>,
    projector: Arc<Projector>,
    ear: MoshiEar,
    voice: Box<Moshi>,
    start: u32,
}

/// What a listener said: its speech, and the text tokens it wrote, a frame
/// each, most of them padding.
pub struct Answer {
    pub spoken: Spoken,
    pub text: Vec<u32>,
}

impl Listener {
    /// The listener of `model` with the ear and voice of `projector`. An
    /// error if the file has no ear or no voice of Moshi's, or if it was made
    /// for another model.
    pub fn new(model: Arc<Model>, projector: Arc<Projector>) -> Result<Listener> {
        let voice = match Synth::bind(&projector)? {
            Synth::Moshi(voice) => voice,
            _ => return Err(Error::invalid("this file's synthesizer is not Moshi's")),
        };
        let ear = MoshiEar::bind(&projector)?;
        let width = model.config().n_embd;
        if voice.hidden_width() != width || ear.width() != width {
            return Err(Error::invalid(format!(
                "this file reads and makes rows of {}, and the model's are {width}: they are not \
                 made for each other",
                voice.hidden_width()
            )));
        }
        if ear.codebooks() != voice.codebooks() {
            return Err(Error::invalid(
                "the ear and the voice of this file have other codebooks",
            ));
        }
        let start = model.tokenizer().find(b"<|text_start|>").ok_or_else(|| {
            Error::invalid("this model has no <|text_start|> token: it is not Moshi's")
        })?;
        Ok(Listener {
            model,
            projector,
            ear,
            voice,
            start,
        })
    }

    /// How the file says to draw the text tokens: Hibiki's are drawn at a
    /// temperature of 0.8 among the 50 most likely.
    pub fn options(&self) -> Options {
        Options {
            sampler: SamplerConfig::from_model_file(self.model.gguf()),
            max_tokens: 0,
            ..Options::default()
        }
    }

    /// Answers `sound` as the model hears it, in `session`, which starts
    /// empty for it: a frame of speech for each 80 ms heard. The text tokens
    /// are drawn as `options` say. The codes are drawn as the model's code
    /// draws them, at a temperature of 0.8 among the 250 most likely, or the
    /// most likely ones where the text's temperature is zero. `on_frame` is
    /// told how many frames there are after each, and returning false stops
    /// there.
    pub fn answer(
        &self,
        session: &mut Session,
        sound: &Sound,
        options: &Options,
        mut on_frame: impl FnMut(usize) -> bool,
    ) -> Result<Answer> {
        if !Arc::ptr_eq(session.model(), &self.model) {
            return Err(Error::invalid("the session runs another model"));
        }
        if sound.rate == 0 || sound.samples.is_empty() {
            return Err(Error::invalid("there is nothing to hear"));
        }
        let (ear, voice, projector) = (&self.ear, &self.voice, &*self.projector);
        let start = Instant::now();
        let mut samples = sound.at_rate(MIMI_RATE).samples;
        let frame = ear.frame_samples();
        samples.resize(samples.len().div_ceil(frame) * frame, 0.0);
        let heard = ear.codes(projector, &mut ear.start(), &samples)?;
        let count = ear.codebooks();
        let heard_rows = ear.rows(projector, &heard)?;
        let initial_rows = ear.initial_rows(projector);
        let prompt_time = start.elapsed();

        let start = Instant::now();
        let greedy = options.sampler.temperature <= 0.0;
        let mut sampler = Sampler::for_tokenizer(options.sampler.clone(), self.model.tokenizer());
        let mut generator = Mt19937::new(options.sampler.seed as u32);
        let width = self.model.config().n_embd;
        let n_ctx = session.n_ctx();
        let frames = heard.len() / count;
        session.truncate(0);
        session.start_prompt();
        session.start_answer();
        let mut token = self.start;
        let mut text = Vec::with_capacity(frames);
        let mut spoken_back = vec![0.0f32; width];
        let mut hidden = vec![0.0f32; width];
        let mut waiting = VecDeque::new();
        let mut state = voice.start();
        let mut wave = Vec::new();
        let mut wave_time = std::time::Duration::ZERO;
        let mut finish = Finish::End;
        for at in 0..frames {
            if session.tokens().len() >= n_ctx {
                finish = Finish::Context;
                break;
            }
            // The row of this frame: the text token, what is heard, and what
            // was said.
            let mut row = self.model.token_row(token)?;
            for book in 0..count {
                let delay = if book == 0 { 0 } else { DELAY };
                let heard = match at <= delay {
                    true => &initial_rows[book * width..][..width],
                    false => &heard_rows[((at - delay) * count + book) * width..][..width],
                };
                row.iter_mut()
                    .zip(heard)
                    .for_each(|(value, add)| *value += add);
            }
            row.iter_mut()
                .zip(&spoken_back)
                .for_each(|(value, add)| *value += add);
            session.eval_hidden(Input::Embeddings(&row), |_, row| {
                hidden.copy_from_slice(row)
            })?;
            let logits = session.logits_of(&hidden)?;
            token = sampler.sample(&logits, &text);
            sampler.accept();
            text.push(token);
            // The codes of what it says, drawn with llama.cpp's numbers.
            let (temperature, top_k) = match greedy {
                true => (0.0, 0),
                false => (Moshi::TEMPERATURE, Moshi::TOP_K),
            };
            let random: Vec<f32> = match greedy {
                true => Vec::new(),
                false => (0..count)
                    .map(|_| uniform_f32(&mut generator, 0.0, 1.0))
                    .collect(),
            };
            let said = voice.frame(projector, &hidden, token, (temperature, top_k), &random)?;
            // The next row reads the initial codes of sound until there are
            // codes of sound to read.
            spoken_back = match at < DELAY {
                true => {
                    let mut codes = said.codes.clone();
                    codes[1..].fill(voice.initial_code());
                    voice.row_of(projector, &codes)?
                }
                false => said.row,
            };
            // A frame is said once its codes of sound are drawn.
            waiting.push_back(said.codes[0]);
            if waiting.len() > DELAY {
                let mut codes = said.codes;
                codes[0] = waiting.pop_front().unwrap_or(0);
                let begun = Instant::now();
                wave.extend(voice.wave(projector, &mut state, &codes)?);
                wave_time += begun.elapsed();
            }
            if !on_frame(at + 1) {
                finish = Finish::Canceled;
                break;
            }
        }
        session.rest();
        let generate_time = start.elapsed() - wave_time;
        let generated = text.len();
        Ok(Answer {
            spoken: Spoken {
                samples: wave,
                rate: MIMI_RATE,
                channels: 1,
                score: None,
                written: Codes {
                    codes: Vec::new(),
                    prompt_tokens: 0,
                    reused_tokens: 0,
                    generated_tokens: generated,
                    prompt_time,
                    generate_time,
                    finish,
                },
                wave_time,
            },
            text,
        })
    }
}
