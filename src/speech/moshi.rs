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
//! A stream may go on for as long as it likes. The model was trained on
//! streams no longer than its window, two minutes for Hibiki, so once that is
//! full the first rows stay in the context, and the oldest after them go, a
//! sixth of the window at a time.
//!
//! This is llama.cpp's loop (`mtmd_audio_stream_moshi` in
//! `tools/mtmd/mtmd.cpp`, `moshi_gen_audio_pipeline` in
//! `tools/mtmd/mtmd-helper-gen.cpp` and the duplex frames of
//! `tools/server/server-realtime.cpp`). The text tokens are drawn as the
//! file's own settings say, and the codes as the model's code draws them, with
//! llama.cpp's random numbers. At a temperature of zero, both are the most
//! likely ones. A recording is heard as Kyutai's own code hears one
//! (`run_inference.py`): its first frame twice, so that the model reads all of
//! it, and after the last the codes that stand for the end.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{Codes, Options, Spoken};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::Projector;
use crate::media::synth::{
    MIMI_RATE, Moshi, MoshiEar, MoshiEarState, MoshiState, Mt19937, Synth, uniform_f32,
};
use crate::model::{Input, Model, Session};
use crate::sampler::{Sampler, SamplerConfig};

/// Frames that the codes of sound come after the code of meaning, for what
/// the model hears and what it says (Hibiki's `delays`).
const DELAY: usize = 2;

/// The rows that stay in the context when it is full (`duplex_n_keep`), and
/// the share of it that then goes (`duplex_discard_div`).
const KEPT: usize = 3;
const SHARE: usize = 6;

/// The frames of a recording that are heard at a time, about five seconds.
const STRETCH: usize = 64;

/// The most frames that a model goes on for once a recording is over, 20
/// seconds. Hibiki ends its text long before. Moshi never does, and answers a
/// question in that time.
const LAST_WORDS: usize = 250;

/// How many of the text tokens a sampler may look back on.
const HISTORY: usize = 4096;

/// A model that answers what it hears as it hears it, and the ear and voice
/// of its mmproj file.
pub struct Listener {
    model: Arc<Model>,
    projector: Arc<Projector>,
    ear: MoshiEar,
    voice: Box<Moshi>,
    start: u32,
}

/// What a listener heard and said so far.
pub struct Exchange {
    ear: MoshiEarState,
    voice: MoshiState,
    /// Samples that are no whole frame yet.
    rest: Vec<f32>,
    /// The rows of the codes of the last frames heard, the latest one last.
    heard: VecDeque<Vec<f32>>,
    /// The text token of the last frame, those before it, and how many frames
    /// there were.
    token: u32,
    text: Vec<u32>,
    /// The bytes of a character that is not whole yet, and whether there was
    /// any text before.
    bytes: Vec<u8>,
    begun: bool,
    frames: usize,
    /// The sum of the rows of what was said last.
    said: Vec<f32>,
    /// The codes of meaning of frames whose codes of sound are to come.
    waiting: VecDeque<u32>,
    sampler: Sampler,
    generator: Mt19937,
    greedy: bool,
    wave_time: Duration,
}

/// A frame of an answer, 80 ms of it.
pub struct Said<'a> {
    /// How many frames there are with this one.
    pub frames: usize,
    /// The text token the model wrote, most often padding.
    pub token: u32,
    /// The text that it brings, in whole characters. A frame has none most
    /// often.
    pub text: &'a str,
    /// What it says, at [`Listener::RATE`]. It comes two frames after its
    /// text, so the first two have none.
    pub samples: &'a [f32],
}

/// What a listener said: its speech, and the text tokens it wrote, a frame
/// each, most of them padding.
pub struct Answer {
    pub spoken: Spoken,
    pub text: Vec<u32>,
}

impl Exchange {
    /// The text that `token` completes. The bytes of a character may come in
    /// several tokens, and the first word comes with a space before it.
    fn text_of(&mut self, model: &Model, token: u32) -> String {
        model
            .tokenizer()
            .append_piece(token, false, &mut self.bytes);
        let whole = match std::str::from_utf8(&self.bytes) {
            Ok(_) => self.bytes.len(),
            Err(error) => error.valid_up_to(),
        };
        let bytes: Vec<u8> = self.bytes.drain(..whole).collect();
        let text = String::from_utf8_lossy(&bytes);
        let text = if self.begun { &text } else { text.trim_start() };
        self.begun |= !text.is_empty();
        text.to_string()
    }
}

impl Listener {
    /// The samples a second of what it hears and what it says.
    pub const RATE: u32 = MIMI_RATE;

    /// Whether `projector`'s file has the ear and the voice of such a model.
    pub fn is_in(projector: &Projector) -> bool {
        matches!(Synth::bind(projector), Ok(Synth::Moshi(_)))
    }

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

    /// The rows a session needs to hold all that the model looks back on: a
    /// frame each, two minutes of them for Hibiki.
    pub fn context(&self) -> usize {
        let layers = self.model.config().layers.iter();
        let window = layers.map(|layer| layer.window).max().unwrap_or(0);
        match window {
            0 => self.model.config().n_ctx_train,
            window => window,
        }
    }

    /// The seconds of a frame.
    pub fn seconds_per_frame(&self) -> f64 {
        self.ear.frame_samples() as f64 / f64::from(Self::RATE)
    }

    /// Starts to listen in `session`, which is emptied for it. The text tokens
    /// are drawn as `options` say. The codes are drawn as the model's code
    /// draws them, at a temperature of 0.8 among the 250 most likely, or the
    /// most likely ones where the text's temperature is zero.
    pub fn listen(&self, session: &mut Session, options: &Options) -> Result<Exchange> {
        if !Arc::ptr_eq(session.model(), &self.model) {
            return Err(Error::invalid("the session runs another model"));
        }
        session.truncate(0);
        session.start_prompt();
        session.start_answer();
        Ok(Exchange {
            ear: self.ear.start(),
            voice: self.voice.start(),
            rest: Vec::new(),
            heard: VecDeque::new(),
            token: self.start,
            text: Vec::new(),
            bytes: Vec::new(),
            begun: false,
            frames: 0,
            said: vec![0.0; self.model.config().n_embd],
            waiting: VecDeque::new(),
            sampler: Sampler::for_tokenizer(options.sampler.clone(), self.model.tokenizer()),
            generator: Mt19937::new(options.sampler.seed as u32),
            greedy: options.sampler.temperature <= 0.0,
            wave_time: Duration::ZERO,
        })
    }

    /// Hears `samples` more, at [`RATE`](Self::RATE), and answers each whole
    /// frame. What is left waits for the samples after it. `each` is told of
    /// every frame, and false from it stops there, which this returns.
    pub fn hear(
        &self,
        session: &mut Session,
        exchange: &mut Exchange,
        samples: &[f32],
        mut each: impl FnMut(Said<'_>) -> bool,
    ) -> Result<bool> {
        exchange.rest.extend_from_slice(samples);
        let frame = self.ear.frame_samples();
        let whole = exchange.rest.len() / frame * frame;
        let now: Vec<f32> = exchange.rest.drain(..whole).collect();
        for stretch in now.chunks(STRETCH * frame) {
            let codes = self
                .ear
                .codes(&self.projector, &mut exchange.ear, stretch)?;
            for codes in codes.chunks_exact(self.ear.codebooks()) {
                let rows = self.ear.rows(&self.projector, codes)?;
                if !self.answer_frame(session, exchange, rows, &mut each)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Tells the model that the sound is over, and lets it say what is left to
    /// say, over silence. Hibiki then ends its text. A model that does not has
    /// 20 seconds. False where `each` said to stop.
    pub fn finish(
        &self,
        session: &mut Session,
        exchange: &mut Exchange,
        mut each: impl FnMut(Said<'_>) -> bool,
    ) -> Result<bool> {
        let frame = self.ear.frame_samples();
        let left = exchange.rest.len();
        if left > 0 {
            let silence = vec![0.0; frame - left];
            if !self.hear(session, exchange, &silence, &mut each)? {
                return Ok(false);
            }
        }
        // The codes past the last of each codebook stand for the end.
        let rows = self.ear.initial_rows(&self.projector);
        if !self.answer_frame(session, exchange, rows, &mut each)? {
            return Ok(false);
        }
        let end = self.model.tokenizer().eos();
        // The sound of the last text comes later.
        let mut left = None;
        for _ in 0..LAST_WORDS {
            if left.is_none() && Some(exchange.token) == end {
                left = Some(DELAY);
            }
            if left == Some(0) {
                break;
            }
            left = left.map(|left| left - 1);
            if !self.hear(session, exchange, &vec![0.0; frame], &mut each)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// One frame: the model reads `heard`, a row for each code of what it
    /// hears, with what it wrote and said last. It writes a text token, and
    /// its voice the codes of a frame.
    fn answer_frame(
        &self,
        session: &mut Session,
        exchange: &mut Exchange,
        heard: Vec<f32>,
        each: &mut impl FnMut(Said<'_>) -> bool,
    ) -> Result<bool> {
        let (voice, projector) = (&self.voice, &*self.projector);
        let width = self.model.config().n_embd;
        let count = self.ear.codebooks();
        // The oldest rows make room.
        let room = session.n_ctx().min(self.context());
        if session.tokens().len() >= room {
            session.shift(KEPT.min(room / 2), (room / SHARE).max(1));
        }
        let at = exchange.frames;
        exchange.heard.push_back(heard);
        if exchange.heard.len() > DELAY + 1 {
            exchange.heard.pop_front();
        }
        // The row of this frame: the text token, what is heard, and what was
        // said.
        let initial = match at <= DELAY {
            true => self.ear.initial_rows(projector),
            false => Vec::new(),
        };
        let mut row = self.model.token_row(exchange.token)?;
        let mut add = |values: &[f32]| {
            let pairs = row.iter_mut().zip(values);
            pairs.for_each(|(value, add)| *value += add);
        };
        for book in 0..count {
            let delay = if book == 0 { 0 } else { DELAY };
            let rows = match at <= delay {
                true => &initial,
                false => &exchange.heard[exchange.heard.len() - 1 - delay],
            };
            add(&rows[book * width..][..width]);
        }
        add(&exchange.said);
        let mut hidden = vec![0.0f32; width];
        session.eval_hidden(Input::Embeddings(&row), |_, row| {
            hidden.copy_from_slice(row)
        })?;
        let logits = session.logits_of(&hidden)?;
        let token = exchange.sampler.sample(&logits, &exchange.text);
        exchange.sampler.accept();
        exchange.token = token;
        exchange.text.push(token);
        if exchange.text.len() > 2 * HISTORY {
            exchange.text.drain(..HISTORY);
        }
        // The codes of what it says, drawn with llama.cpp's numbers.
        let (settings, random) = match exchange.greedy {
            true => ((0.0, 0), Vec::new()),
            false => {
                let draws = (0..count).map(|_| uniform_f32(&mut exchange.generator, 0.0, 1.0));
                ((Moshi::TEMPERATURE, Moshi::TOP_K), draws.collect())
            }
        };
        let said = voice.frame(projector, &hidden, token, settings, &random)?;
        // The next row reads the initial codes of sound until there are codes
        // of sound to read.
        exchange.said = match at < DELAY {
            true => {
                let mut codes = said.codes.clone();
                codes[1..].fill(voice.initial_code());
                voice.row_of(projector, &codes)?
            }
            false => said.row,
        };
        // A frame is said once its codes of sound are drawn.
        let mut samples = Vec::new();
        exchange.waiting.push_back(said.codes[0]);
        if exchange.waiting.len() > DELAY {
            let mut codes = said.codes;
            codes[0] = exchange.waiting.pop_front().unwrap_or(0);
            let begun = Instant::now();
            samples = voice.wave(projector, &mut exchange.voice, &codes)?;
            exchange.wave_time += begun.elapsed();
        }
        exchange.frames += 1;
        let text = exchange.text_of(&self.model, token);
        Ok(each(Said {
            frames: exchange.frames,
            token,
            text: &text,
            samples: &samples,
        }))
    }

    /// Answers `sound`, a whole recording, as the model hears it, in
    /// `session`: a frame of speech for each 80 ms heard, as
    /// [`hear`](Self::hear) does, and then what is left to say, as
    /// [`finish`](Self::finish) does. `each` is told of every frame, and false
    /// from it stops there.
    pub fn answer(
        &self,
        session: &mut Session,
        sound: &Sound,
        options: &Options,
        mut each: impl FnMut(Said<'_>) -> bool,
    ) -> Result<Answer> {
        if sound.rate == 0 || sound.samples.is_empty() {
            return Err(Error::invalid("there is nothing to hear"));
        }
        let start = Instant::now();
        let mut samples = sound.at_rate(Self::RATE).samples;
        let frame = self.ear.frame_samples();
        samples.resize(samples.len().div_ceil(frame) * frame, 0.0);
        let mut exchange = self.listen(session, options)?;
        let (mut wave, mut text) = (Vec::new(), Vec::new());
        let mut keep = |said: Said<'_>| {
            wave.extend_from_slice(said.samples);
            text.push(said.token);
            each(said)
        };
        // The first frame's code of meaning is never read, so that frame comes
        // twice.
        let codes = self
            .ear
            .codes(&self.projector, &mut self.ear.start(), &samples[..frame])?;
        let first = self.ear.rows(&self.projector, &codes)?;
        let goes_on = self.answer_frame(session, &mut exchange, first, &mut keep)?
            && self.hear(session, &mut exchange, &samples, &mut keep)?
            && self.finish(session, &mut exchange, &mut keep)?;
        session.rest();
        let wave_time = exchange.wave_time;
        Ok(Answer {
            spoken: Spoken {
                samples: wave,
                rate: Self::RATE,
                channels: 1,
                score: None,
                written: Codes {
                    codes: Vec::new(),
                    prompt_tokens: 0,
                    reused_tokens: 0,
                    generated_tokens: text.len(),
                    prompt_time: Duration::ZERO,
                    generate_time: start.elapsed().saturating_sub(wave_time),
                    finish: match goes_on {
                        true => Finish::End,
                        false => Finish::Canceled,
                    },
                },
                wave_time,
            },
            text,
        })
    }
}
