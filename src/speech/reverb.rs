//! Reverb-TTS: masked diffusion over the codes of a speech. The language model
//! writes nothing token by token. It reads a prompt, then the frames of the
//! speech with every code still open, and decides more of them in each pass.
//!
//! ```text
//! <|denoise|><|lang_start|>en<|lang_end|><|instruct_start|>None<|instruct_end|>
//! <|text_start|>words of the voice, words to say<|text_end|>
//! frames of the voice
//! frames of the speech
//! ```
//!
//! The model reads both ways. The rows of the prompt see each other, but not
//! the speech, so they are read once and kept, and each pass reads the frames
//! of the speech after them. That takes [`STEPS`] main passes, which decide
//! the first two codebooks, what is said and when, and two more for the other
//! six, how it sounds:
//!
//! - A main pass takes the best code of each open slot, a frame's place in a
//!   codebook, and commits those with the highest score: the code's log
//!   probability with noise on it, and less for the second codebook. Few are
//!   committed early and most in the last passes. For every four new codes,
//!   the one of the older codes that the model now finds least likely is
//!   opened again.
//! - The next pass takes the best codes of codebooks 2 and 3, and the last
//!   those of 4 to 7, whose scores it moves by half of what they changed since
//!   the pass before. In these two passes the speech pays more attention to
//!   the frames of the voice.
//!
//! How long a speech is, is not decided but estimated from its letters and the
//! pace of the voice (`reverbtext.rs`). A long text is cut where sentences
//! end, and its parts are spoken one after another.
//!
//! This follows `sampler.py` and `tts.py` of Reverb's own code. llama.cpp's
//! loop (`reverb_gen_audio_pipeline` in `tools/mtmd/mtmd-helper-gen.cpp`)
//! leaves out the attention to the voice, and SmaLLM draws the noise as that
//! loop does. The synthesizer is in `media/synth/reverb.rs`.

use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::reverbtext::{Pace, prepare};
use super::{Codes, Options, Reporter, Spoken};
use crate::audio::resample::kaiser_best;
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::Projector;
use crate::media::synth::{
    HIGGS_RATE, HiggsEncoder, Mt19937, REVERB_CODEBOOKS, Reverb as Synth, ReverbVoice, uniform_f32,
};
use crate::model::{Model, Session, SessionConfig};
use crate::sampler::SamplerConfig;

/// The languages it speaks.
const LANGUAGES: [(&str, &str); 7] = [
    ("de", "German"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("it", "Italian"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
];

/// The main passes, and the codebooks that they decide.
const STEPS: usize = 8;
const FIRST: usize = 2;

/// How few codes the early passes commit: 1 is as many in each.
const SHIFT: f64 = 0.1f32 as f64;
/// The codes that a pass opens again for each that it commits.
const REOPENED: f64 = 0.25;
/// What the score of a code loses for each codebook before its own, and what
/// its log probability is divided by before the noise is added.
const PENALTY: f32 = 5.0;
const SOFTNESS: f32 = 5.0;

/// What the last two passes add to the attention to the voice, and how much of
/// their difference the last one adds to its scores.
const LEAN: f32 = 1.0;
const GUIDANCE: f32 = 0.5;

/// The frames whose hidden states are scored at once.
const SCORED: usize = 16;

/// What is cut from the end of each part, where the codec can leave a burst of
/// noise, in seconds.
const END_CUT: f64 = 0.2;

/// The context of a session grows by this many places.
const PLACES: usize = 512;

/// The longest recording of a voice, in seconds. 3 to 10 are best, and Reverb's
/// own code warns of more than 15. The words of a recording go with all of it,
/// so a longer one cannot be cut.
const LONGEST_VOICE: f64 = 60.0;

/// Reverb's synthesizer, its voice and the prompt of its language model.
#[derive(Clone)]
pub(super) struct Reverb {
    model: Arc<Model>,
    synth: Arc<Synth>,
    /// The session of the last speech, whose memory the next one uses. It
    /// holds a prompt and the frames of one pass.
    session: Arc<Mutex<Option<Session>>>,
    voice: Arc<ReverbVoice>,
    /// The code of the language, and whether it was chosen or is that of the
    /// voice.
    language: &'static str,
    chosen: bool,
    speed: f32,
}

impl Reverb {
    /// Reverb's loop for `model`, whose states must be as wide as those that
    /// `synth` reads.
    pub(super) fn new(model: &Arc<Model>, projector: &Projector, synth: Synth) -> Result<Reverb> {
        let config = model.config();
        let has = |token: &str| model.tokenizer().find(token.as_bytes()).is_some();
        let tokens = [
            "<|denoise|>",
            "<|lang_start|>",
            "<|text_start|>",
            "<|text_end|>",
        ];
        if config.causal || config.n_embd != synth.width() || !tokens.into_iter().all(has) {
            return Err(Error::invalid(
                "Reverb's synthesizer needs the language model that it was made with",
            ));
        }
        let mut reverb = Reverb {
            model: Arc::clone(model),
            session: Arc::default(),
            voice: Arc::default(),
            language: "en",
            chosen: false,
            speed: 1.0,
            synth: Arc::new(synth),
        };
        if let Some(first) = reverb.synth.voices().first().cloned() {
            reverb.set_voice(projector, &first)?;
        }
        Ok(reverb)
    }

    /// The samples of a frame, which is what the model writes in place of
    /// tokens.
    pub(super) fn samples_per_token(&self) -> usize {
        self.synth.samples_per_frame()
    }

    /// The temperature scales the noise that is added to the scores. The
    /// noise is part of how the model was made to speak.
    pub(super) fn options() -> Options {
        Options {
            sampler: SamplerConfig {
                temperature: 1.0,
                top_k: 0,
                ..SamplerConfig::default()
            },
            ..Options::default()
        }
    }

    /// The voices of the file, the default one first.
    pub(super) fn voices(&self) -> Vec<String> {
        self.synth.voices().to_vec()
    }

    /// Speaks from now on in the file's voice `name`, in any case, and in the
    /// language that its name begins with unless one was chosen.
    pub(super) fn set_voice(&mut self, projector: &Projector, name: &str) -> Result<()> {
        let voices = self.synth.voices();
        let found = voices.iter().find(|voice| voice.eq_ignore_ascii_case(name));
        let found = found.ok_or_else(|| {
            Error::invalid(format!(
                "this model has no voice '{name}': it has {}",
                voices.join(", ")
            ))
        })?;
        let voice = self.synth.voice(projector, found)?;
        let vocabulary = self.model.config().n_vocab as u32;
        if voice.text.iter().any(|&token| token >= vocabulary) {
            return Err(Error::format(format!(
                "the voice {found} has words that the language model does not know"
            )));
        }
        if !self.chosen {
            self.language = found.split('_').next().and_then(code_of).unwrap_or("en");
        }
        self.voice = Arc::new(voice);
        Ok(())
    }

    /// Speaks from now on in the voice of the recording `sound`, in which
    /// someone says `said`. The language is the one chosen, or English.
    pub(super) fn clone_voice(
        &mut self,
        projector: &Projector,
        sound: &Sound,
        said: &str,
    ) -> Result<()> {
        let said = prepare(said);
        if said.is_empty() {
            return Err(Error::invalid(
                "Reverb needs the words of the recording to speak in its voice",
            ));
        }
        if sound.seconds() > LONGEST_VOICE {
            return Err(Error::invalid(format!(
                "Reverb reads a voice from at most {LONGEST_VOICE} seconds of sound, and 3 to 10 \
                 are best"
            )));
        }
        let encoder = HiggsEncoder::bind(projector)?;
        if encoder.groups() != REVERB_CODEBOOKS || encoder.entries() != self.synth.open() as usize {
            return Err(Error::format("the codec's encoder is not the decoder's"));
        }
        let mut samples = kaiser_best(&sound.samples, sound.rate, HIGGS_RATE);
        raise_quiet(&mut samples);
        // The encoder fills the last frame up with silence, and the pauses at
        // the end count.
        samples.resize(
            samples
                .len()
                .next_multiple_of(self.synth.samples_per_frame()),
            0.0,
        );
        let codes = encoder.encode(projector, &samples)?;
        let seconds = speaking_seconds(&samples, HIGGS_RATE as usize);
        let rate = f64::from(HIGGS_RATE) / self.synth.samples_per_frame() as f64;
        self.voice = Arc::new(ReverbVoice {
            rows: self.synth.rows(projector, &codes),
            text: self.model.tokenizer().encode(&said, false, false),
            spoken: ((seconds * rate).round_ties_even() as usize).max(1),
        });
        if !self.chosen {
            self.language = "en";
        }
        Ok(())
    }

    /// Reads texts in `language` from now on, a code or a name in any case.
    pub(super) fn set_language(&mut self, language: &str) -> Result<()> {
        let code = language.split(['-', '_']).next().and_then(code_of);
        self.language = code.ok_or_else(|| {
            let codes: Vec<&str> = LANGUAGES.iter().map(|&(code, _)| code).collect();
            Error::invalid(format!(
                "Reverb does not speak '{language}': it speaks {}",
                codes.join(", ")
            ))
        })?;
        self.chosen = true;
        Ok(())
    }

    /// Speaks at `speed` from now on, 1 for the pace of the voice.
    pub(super) fn set_speed(&mut self, speed: f32) {
        self.speed = speed;
    }

    /// Speaks `text`. `report` is told how many frames are as good as made
    /// after each pass, hears each part of the text when it is spoken, and
    /// says when to stop.
    pub(super) fn say(
        &self,
        projector: &Projector,
        text: &str,
        options: &Options,
        report: &mut Reporter<'_>,
    ) -> Result<Spoken> {
        let text = match options.raw {
            true => text.trim().to_string(),
            false => prepare(text),
        };
        if text.is_empty() {
            return Err(Error::invalid("there is nothing to say"));
        }
        if self.voice.rows.is_empty() {
            return Err(Error::invalid("this file has no voice to speak in"));
        }
        let voiced = self.voice.rows.len() / self.synth.width();
        let spoken = match self.voice.spoken {
            0 => voiced,
            frames => frames.min(voiced),
        };
        let words = self.model.tokenizer().decode(&self.voice.text, true);
        let pace = Pace::of(&words, spoken);
        let parts: Vec<Part> = pace
            .parts(&text)
            .into_iter()
            .map(|words| {
                let frames = pace.frames(words) as f64 / f64::from(self.speed);
                Part {
                    prompt: self.prompt(words),
                    frames: (frames.round_ties_even() as usize).max(1),
                }
            })
            .collect();
        let places = |part: &Part| part.prompt.len() + voiced + part.frames;
        let places = parts.iter().map(places).max().unwrap_or(0);
        let mut session = self.session.lock().unwrap_or_else(|p| p.into_inner());
        let session = self.session_of(projector, places, &mut session)?;

        let steps = match options.steps {
            0 => STEPS,
            steps => steps,
        };
        let temperature = f64::from(options.sampler.temperature.max(0.0));
        let mut written = Codes {
            codes: Vec::new(),
            prompt_tokens: 0,
            reused_tokens: 0,
            generated_tokens: 0,
            prompt_time: Duration::ZERO,
            generate_time: Duration::ZERO,
            finish: Finish::End,
        };
        let (mut samples, mut wave_time) = (Vec::new(), Duration::ZERO);
        for (index, part) in parts.iter().enumerate() {
            let start = Instant::now();
            session.clear();
            session.lean_on(0..0, 0.0);
            let prompt = self.rows(&part.prompt)?;
            session.read_together(&prompt)?;
            written.prompt_tokens += prompt.len() / self.synth.width();
            written.prompt_time += start.elapsed();

            let start = Instant::now();
            let before = written.generated_tokens;
            let mut take = Take {
                synth: &self.synth,
                projector,
                session: &mut *session,
                voice: part.prompt.len()..part.prompt.len() + voiced,
                codes: vec![self.synth.open(); part.frames * REVERB_CODEBOOKS],
                frames: part.frames,
            };
            let seed = (options.sampler.seed as u32).wrapping_add(index as u32);
            let done = take.decide(steps, temperature, seed, &mut |pass| {
                // The main passes and the two after them.
                let made = part.frames * pass / (steps + 2);
                report.tell(before + made, &samples)
            })?;
            let codes = take.codes;
            written.generate_time += start.elapsed();
            if !done {
                written.finish = Finish::Canceled;
                break;
            }

            let start = Instant::now();
            samples.extend(self.wave(projector, &codes)?);
            wave_time += start.elapsed();
            written.generated_tokens += part.frames;
            written.codes.extend(codes);
            if !report.tell(written.generated_tokens, &samples) {
                written.finish = Finish::Canceled;
                break;
            }
        }
        Ok(Spoken {
            samples,
            rate: self.synth.rate(),
            channels: 1,
            score: None,
            written,
            wave_time,
        })
    }

    /// The tokens of the prompt for `words`, whose words must be in the form
    /// that [`prepare`] gives them. The frames of the voice come after them.
    fn prompt(&self, words: &str) -> Vec<u32> {
        let tokenizer = self.model.tokenizer();
        let head = format!(
            "<|denoise|><|lang_start|>{}<|lang_end|><|instruct_start|>None<|instruct_end|>\
             <|text_start|>",
            self.language
        );
        let mut prompt = tokenizer.encode(&head, false, true);
        prompt.extend(&self.voice.text);
        prompt.extend(tokenizer.encode(&format!(" {words}"), false, false));
        prompt.extend(tokenizer.encode("<|text_end|>", false, true));
        prompt
    }

    /// The rows of `prompt`, and those of the voice after them.
    fn rows(&self, prompt: &[u32]) -> Result<Vec<f32>> {
        let voice = &self.voice.rows;
        let mut rows = Vec::with_capacity(prompt.len() * self.synth.width() + voice.len());
        for &token in prompt {
            rows.extend(self.model.token_row(token)?);
        }
        rows.extend_from_slice(voice);
        Ok(rows)
    }

    /// A session of the model with at least so many `places`: the one of the
    /// last speech, `kept`, if it has as many.
    fn session_of<'s>(
        &self,
        projector: &Projector,
        places: usize,
        kept: &'s mut Option<Session>,
    ) -> Result<&'s mut Session> {
        let most = self.model.config().n_ctx_train;
        if places > most {
            return Err(Error::ContextFull {
                n_ctx: most,
                needed: places,
            });
        }
        let old = kept.take().filter(|session| session.n_ctx() >= places);
        let session = match old {
            Some(session) => session,
            None => {
                let threads = projector.pool().threads();
                let config = SessionConfig {
                    n_ctx: places.next_multiple_of(PLACES).min(most),
                    threads,
                    batch_threads: threads,
                    ..SessionConfig::default()
                };
                Session::that_keeps(Arc::clone(&self.model), config)?
            }
        };
        Ok(kept.insert(session))
    }

    /// The sound of a part, without what the codec leaves at its end and
    /// without the silence around it.
    fn wave(&self, projector: &Projector, codes: &[u32]) -> Result<Vec<f32>> {
        let mut samples = self.synth.wave(projector, codes)?;
        let cut = (END_CUT * f64::from(self.synth.rate())) as usize;
        samples.truncate(samples.len().saturating_sub(cut));
        let window = self.synth.rate() as usize / 100;
        Ok(samples[without_silence(&samples, window)].to_vec())
    }
}

/// The code in [`LANGUAGES`] of `language`, a code or a name in any case.
fn code_of(language: &str) -> Option<&'static str> {
    let found = LANGUAGES.iter().find(|(code, name)| {
        code.eq_ignore_ascii_case(language) || name.eq_ignore_ascii_case(language)
    });
    found.map(|&(code, _)| code)
}

/// A part of a text: the tokens of its prompt and how many frames it lasts.
struct Part {
    prompt: Vec<u32>,
    frames: usize,
}

/// A part that is being made. Its codes are those of each frame in turn.
struct Take<'a> {
    synth: &'a Synth,
    projector: &'a Projector,
    /// It holds the prompt, with the frames of the voice at `voice`.
    session: &'a mut Session,
    voice: Range<usize>,
    codes: Vec<u32>,
    frames: usize,
}

impl Take<'_> {
    /// Decides all the codes in `steps` main passes and two more. The noise
    /// comes from `seed`, `temperature` times as strong as the model was made
    /// for. `after` is told how many passes there were after each, and says
    /// whether to go on. False where it did not.
    fn decide(
        &mut self,
        steps: usize,
        temperature: f64,
        seed: u32,
        after: &mut dyn FnMut(usize) -> bool,
    ) -> Result<bool> {
        let mut rng = Mt19937::new(seed);
        for step in 0..steps {
            self.main_pass(step, steps, temperature, &mut rng)?;
            if !after(step + 1) {
                return Ok(false);
            }
        }
        self.session.lean_on(self.voice.clone(), LEAN);
        // Codebooks 2 and 3. The states are kept for the scores of the others.
        let mut first = Vec::with_capacity(self.frames * self.synth.width());
        let mut best = Vec::with_capacity(self.frames * 2);
        self.pass(FIRST..4, |states, scores, _| {
            first.extend_from_slice(states);
            best.push(highest(scores).0);
        })?;
        self.put(FIRST..4, &best);
        if !after(steps + 1) {
            return Ok(false);
        }
        // Codebooks 4 to 7. What the logarithms of the probabilities take from
        // the scores of a slot is the same for all of its codes, and changes
        // nothing here.
        let last = 4..REVERB_CODEBOOKS;
        let (synth, projector) = (self.synth, self.projector);
        let entries = synth.entries();
        let mut earlier = Vec::new();
        best.clear();
        self.pass(last.clone(), |_, scores, slot| {
            let count = last.len() * SCORED;
            if slot % count == 0 {
                let from = slot / last.len() * synth.width();
                let to = first.len().min(from + SCORED * synth.width());
                earlier = synth.scores(projector, &first[from..to], last.clone());
            }
            let earlier = &earlier[slot % count * entries..][..entries];
            for (score, earlier) in scores.iter_mut().zip(earlier) {
                *score += GUIDANCE * (*score - earlier);
            }
            best.push(highest(scores).0);
        })?;
        self.put(last, &best);
        Ok(after(steps + 2))
    }

    /// One of the main passes, `step` of `steps`.
    fn main_pass(
        &mut self,
        step: usize,
        steps: usize,
        temperature: f64,
        rng: &mut Mt19937,
    ) -> Result<()> {
        let (frames, open) = (self.frames, self.synth.open());
        // The slots of the first codebook come before those of the second, as
        // the noise is drawn.
        let place = |slot: usize| slot % frames * REVERB_CODEBOOKS + slot / frames;
        let held: Vec<u32> = (0..FIRST * frames)
            .map(|slot| self.codes[place(slot)])
            .collect();
        // The best code of each slot, its log probability, and that of the
        // code that the slot holds.
        let mut best = vec![(0u32, 0.0f32); held.len()];
        let mut likely = vec![0.0f32; held.len()];
        self.pass(0..FIRST, |_, scores, at| {
            let slot = at % FIRST * frames + at / FIRST;
            let norm = log_sum(scores);
            let (code, score) = highest(scores);
            best[slot] = (code, score - norm);
            likely[slot] = scores[held[slot].min(open - 1) as usize] - norm;
        })?;

        let mut open_slots: Vec<usize> = Vec::new();
        let mut held_slots: Vec<usize> = Vec::new();
        for (slot, &code) in held.iter().enumerate() {
            match code == open {
                true => open_slots.push(slot),
                false => held_slots.push(slot),
            }
        }
        let scores: Vec<f32> = best
            .iter()
            .enumerate()
            .map(|(slot, &(_, confidence))| {
                let draw = f64::from(uniform_f32(rng, 0.0, 1.0));
                let noise = -(-(draw + 1e-10).ln() + 1e-10).ln();
                let score = (confidence - PENALTY * (slot / frames) as f32) / SOFTNESS;
                (f64::from(score) + temperature * noise) as f32
            })
            .collect();
        let last = step + 1 == steps;
        let count = match last {
            true => open_slots.len(),
            false => share(step, steps, held.len()).min(open_slots.len()),
        };
        open_slots.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        for &slot in &open_slots[..count] {
            self.codes[place(slot)] = best[slot].0;
        }
        if !last {
            let reopened = (REOPENED * count as f64).round_ties_even() as usize;
            held_slots.sort_by(|&a, &b| likely[a].total_cmp(&likely[b]));
            for &slot in held_slots.iter().take(reopened) {
                self.codes[place(slot)] = open;
            }
        }
        Ok(())
    }

    /// One pass over the frames as they are. For each slot of `codebooks`, a
    /// frame's one after another, `each` gets the scores of the codes that a
    /// slot may hold and one more for the open one, and the number of the
    /// slot. With the first of some frames it gets their hidden states too.
    fn pass(
        &mut self,
        codebooks: Range<usize>,
        mut each: impl FnMut(&[f32], &mut [f32], usize),
    ) -> Result<()> {
        let (synth, projector, frames) = (self.synth, self.projector, self.frames);
        let rows = synth.rows(projector, &self.codes);
        let mut states = Vec::with_capacity(SCORED * synth.width());
        let mut slot = 0;
        self.session.eval_together(&rows, |index, state| {
            states.extend_from_slice(state);
            if states.len() < SCORED * synth.width() && index + 1 < frames {
                return;
            }
            let mut scores = synth.scores(projector, &states, codebooks.clone());
            let mut with = &states[..];
            for scores in scores.chunks_exact_mut(synth.entries()) {
                each(with, scores, slot);
                with = &[];
                slot += 1;
            }
            states.clear();
        })
    }

    /// Puts the codes of `best`, those of each frame one after another, in
    /// `codebooks`.
    fn put(&mut self, codebooks: Range<usize>, best: &[u32]) {
        let frames = self.codes.chunks_exact_mut(REVERB_CODEBOOKS);
        for (frame, best) in frames.zip(best.chunks_exact(codebooks.len())) {
            frame[codebooks.clone()].copy_from_slice(best);
        }
    }
}

/// How many of `slots` the main pass `step` of `steps` commits, by a schedule
/// that begins slowly.
fn share(step: usize, steps: usize, slots: usize) -> usize {
    let done = |step: usize| {
        let time = step as f64 / steps as f64;
        SHIFT * time / (1.0 - (1.0 - SHIFT) * time)
    };
    (slots as f64 * (done(step + 1) - done(step))).ceil() as usize
}

/// The code with the highest score, the first of several, and its score. The
/// last of `scores`, the open code's, does not count.
fn highest(scores: &[f32]) -> (u32, f32) {
    let codes = &scores[..scores.len() - 1];
    let mut best = (0, f32::NEG_INFINITY);
    for (code, &score) in codes.iter().enumerate() {
        if score > best.1 {
            best = (code as u32, score);
        }
    }
    best
}

/// The logarithm of the sum of the exponentials of `scores`, which is what
/// their log probabilities are less than them.
fn log_sum(scores: &[f32]) -> f32 {
    let most = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = scores
        .iter()
        .map(|&score| f64::from(score - most).exp())
        .sum();
    most + sum.ln() as f32
}

/// Windows of 10 ms below this level, in decibels below full scale, are
/// silence.
const SILENCE: f64 = -50.0;
/// Silent windows that part two sounds if there are more.
const PAUSE: usize = 20;
/// A sound with so few loud windows at an end is noise of the codec's.
const BURST: usize = 12;
/// The silent windows that are kept at both ends.
const KEPT: usize = 10;

/// Where the sound of `samples` is, without the silence at its ends, but for a
/// little. All of it where everything is silent. A `window` is 10 ms.
fn without_silence(samples: &[f32], window: usize) -> Range<usize> {
    let windows = samples.chunks_exact(window);
    let loud: Vec<bool> = windows.map(|window| is_loud(window, 1.0)).collect();
    // The first and the last loud window of each sound, and how many it has.
    let mut sounds: Vec<(usize, usize, usize)> = Vec::new();
    for (at, _) in loud.iter().enumerate().filter(|(_, loud)| **loud) {
        match sounds.last_mut() {
            Some((_, last, count)) if at - *last <= PAUSE => (*last, *count) = (at, *count + 1),
            _ => sounds.push((at, at, 1)),
        }
    }
    let mut sounds = &sounds[..];
    if let [(.., count), rest @ ..] = sounds {
        if !rest.is_empty() && *count <= BURST {
            sounds = rest;
        }
    }
    if let [rest @ .., (.., count)] = sounds {
        if !rest.is_empty() && *count <= BURST {
            sounds = rest;
        }
    }
    match (sounds.first(), sounds.last()) {
        (Some(&(first, ..)), Some(&(_, last, _))) => {
            let end = (last + 1 + KEPT).min(loud.len());
            first.saturating_sub(KEPT) * window..end * window
        }
        _ => 0..samples.len(),
    }
}

/// Whether the samples of a window are louder than silence, `gain` times as
/// loud as they are.
fn is_loud(window: &[f32], gain: f64) -> bool {
    20.0 * (level(window) * gain + 1e-10).log10() >= SILENCE
}

/// How loud `samples` are: the root of the mean of their squares.
fn level(samples: &[f32]) -> f64 {
    let sum: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    (sum / samples.len().max(1) as f64).sqrt()
}

/// The level that a quiet recording is raised to: 20 decibels below full
/// scale.
const LEVEL: f64 = 0.1;

/// Raises a recording of a voice that is quieter than 40 decibels below full
/// scale to [`LEVEL`], but no sample beyond 0.99. A voice speaks as loud as
/// its recording is, and soft speech would be taken for silence.
fn raise_quiet(samples: &mut [f32]) {
    let level = level(samples);
    if level == 0.0 || 20.0 * level.log10() >= -40.0 {
        return;
    }
    let peak = samples.iter().fold(0.0f32, |most, x| most.max(x.abs()));
    let gain = (LEVEL / level).min(0.99 / f64::from(peak)) as f32;
    samples.iter_mut().for_each(|sample| *sample *= gain);
}

/// The longest pause within a recording that counts as speaking, and the
/// silence that counts before the first word and after the last, in windows of
/// 10 ms.
const LONGEST_PAUSE: usize = 50;
const LEAD: usize = 10;
const TRAIL: usize = 20;

/// The seconds of a recording at `rate` in which someone speaks, by which the
/// pace of the voice is measured: without the silence at its ends, but for a
/// little, and with long pauses cut short.
fn speaking_seconds(samples: &[f32], rate: usize) -> f64 {
    let window = rate / 100;
    let count = samples.len() / window;
    let all = samples.len() as f64 / rate as f64;
    // The windows are judged as if the recording were as loud as LEVEL.
    let gain = LEVEL / level(&samples[..count * window]).max(1e-8);
    let windows = samples.chunks_exact(window).enumerate();
    let mut loud = windows.filter(|(_, window)| is_loud(window, gain));
    let Some((first, _)) = loud.next() else {
        return all;
    };
    let (mut last, mut kept) = (first, 1);
    for (at, _) in loud {
        kept += 1 + (at - last - 1).min(LONGEST_PAUSE);
        last = at;
    }
    let ends = first.min(LEAD) + (count - 1 - last).min(TRAIL);
    (kept + ends) as f64 / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::media::synth::reverb::tests::tiny_file;
    use crate::speech::Progress;
    use crate::tensor::TensorType;
    use crate::testing::{Rng, TinyModel};

    /// A small random language model that reads both ways, and the file of a
    /// codec and two voices for it.
    fn tiny() -> (Arc<Model>, Arc<Projector>) {
        let mut spec = TinyModel::new("qwen3", TensorType::F32);
        spec.flags.push(("qwen3.attention.causal", false));
        let marks = [
            "<|denoise|>",
            "<|lang_start|>",
            "<|lang_end|>",
            "<|instruct_start|>",
            "<|instruct_end|>",
            "<|text_start|>",
            "<|text_end|>",
        ];
        spec.controls = marks.into_iter().zip(3..).map(|(m, id)| (id, m)).collect();
        let model = Gguf::from_bytes(spec.build()).and_then(Model::from_gguf);
        let model = Arc::new(model.unwrap());
        (model, Arc::new(tiny_file(spec.n_embd)))
    }

    fn reverb(model: &Arc<Model>, projector: &Projector) -> Reverb {
        Reverb::new(model, projector, Synth::bind(projector).unwrap()).unwrap()
    }

    /// The best of `scores`, the first of several, and its score.
    fn best(scores: &[f64]) -> (u32, f64) {
        let better = |best: (usize, f64), next: (usize, &f64)| match *next.1 > best.1 {
            true => (next.0, *next.1),
            false => best,
        };
        let all = scores.iter().enumerate();
        let (code, score) = all.fold((0, f64::NEG_INFINITY), better);
        (code as u32, score)
    }

    /// The codes of `part` as `sampler.py` of Reverb's code decides them in
    /// `steps` main passes: each pass in a session of its own, and from tables
    /// of all log probabilities.
    fn by_definition(
        reverb: &Reverb,
        projector: &Projector,
        part: &Part,
        steps: usize,
        seed: u32,
    ) -> Vec<u32> {
        let (synth, frames) = (&reverb.synth, part.frames);
        let (open, entries) = (synth.open(), synth.entries());
        let prefix = reverb.rows(&part.prompt).unwrap();
        let voice = part.prompt.len()..prefix.len() / synth.width();
        let by_frame = |tokens: &[Vec<u32>]| -> Vec<u32> {
            let frame = |t: usize| tokens.iter().map(move |codes| codes[t]);
            (0..frames).flat_map(frame).collect()
        };
        // By codebook, frame and code.
        let log_probs = |tokens: &[Vec<u32>], polish: bool| -> Vec<Vec<Vec<f64>>> {
            let config = SessionConfig {
                n_ctx: voice.end + frames,
                threads: 1,
                ..SessionConfig::default()
            };
            let mut session = Session::that_keeps(Arc::clone(&reverb.model), config).unwrap();
            session.read_together(&prefix).unwrap();
            if polish {
                session.lean_on(voice.clone(), 1.0);
            }
            let mut hidden = Vec::new();
            let rows = synth.rows(projector, &by_frame(tokens));
            let keep = |_: usize, state: &[f32]| hidden.extend_from_slice(state);
            session.eval_together(&rows, keep).unwrap();
            let logits = synth.scores(projector, &hidden, 0..8);
            let of = |codebook: usize, t: usize| {
                let logits = &logits[(t * 8 + codebook) * entries..][..entries];
                let sum: f64 = logits.iter().map(|&x| f64::from(x).exp()).sum();
                let codes = logits[..open as usize].iter();
                codes.map(|&x| f64::from(x) - sum.ln()).collect()
            };
            (0..8)
                .map(|codebook| (0..frames).map(|t| of(codebook, t)).collect())
                .collect()
        };

        let mut rng = Mt19937::new(seed);
        let mut tokens = vec![vec![open; frames]; 8];
        let warped = |step: usize| {
            let t = step as f64 / steps as f64;
            0.1 * t / (1.0 - 0.9 * t)
        };
        for step in 0..steps {
            let lp = log_probs(&tokens, false);
            let last = step + 1 == steps;
            let (mut masked, mut revealed) = (Vec::new(), Vec::new());
            for codebook in 0..2 {
                for t in 0..frames {
                    let noise = f64::from(uniform_f32(&mut rng, 0.0, 1.0));
                    let gumbel = -(-(noise + 1e-10).ln() + 1e-10).ln();
                    let held = tokens[codebook][t];
                    if held == open {
                        let (code, confidence) = best(&lp[codebook][t]);
                        let score = (confidence - 5.0 * codebook as f64) / 5.0 + gumbel;
                        masked.push((score, codebook, t, code));
                    } else {
                        revealed.push((lp[codebook][t][held as usize], codebook, t));
                    }
                }
            }
            let quota = 2.0 * frames as f64 * (warped(step + 1) - warped(step));
            let count = match last {
                true => masked.len(),
                false => masked.len().min(quota.ceil() as usize),
            };
            masked.sort_by(|a, b| b.0.total_cmp(&a.0));
            revealed.sort_by(|a, b| a.0.total_cmp(&b.0));
            for &(_, codebook, t, code) in &masked[..count] {
                tokens[codebook][t] = code;
            }
            let doubted = (0.25 * count as f64).round_ties_even() as usize;
            for &(_, codebook, t) in revealed.iter().take(if last { 0 } else { doubted }) {
                tokens[codebook][t] = open;
            }
        }
        let first = log_probs(&tokens, true);
        for codebook in 2..4 {
            tokens[codebook] = first[codebook].iter().map(|lp| best(lp).0).collect();
        }
        let second = log_probs(&tokens, true);
        for codebook in 4..8 {
            let guided = |(first, second): (&Vec<f64>, &Vec<f64>)| {
                let both = first.iter().zip(second);
                let lp: Vec<f64> = both.map(|(a, b)| b + 0.5 * (b - a)).collect();
                best(&lp).0
            };
            let both = first[codebook].iter().zip(&second[codebook]);
            tokens[codebook] = both.map(guided).collect();
        }
        by_frame(&tokens)
    }

    #[test]
    fn codes_are_decided_as_defined() {
        let (model, projector) = tiny();
        let mut reverb = reverb(&model, &projector);
        assert_eq!(reverb.voices(), ["en_zoe", "de_ben"]);
        // More frames than are scored at once, and fewer.
        for (text, seed, steps) in [
            ("one two three four five six seven", 1, 0),
            ("one two", 2, 0),
            ("a much longer text with many more words in it", 3, 5),
            ("a", 4, 1),
        ] {
            let mut options = Reverb::options();
            (options.sampler.seed, options.steps) = (seed, steps);
            let spoken = reverb.say(
                &projector,
                text,
                &options,
                &mut Reporter::new(&mut |_| true),
            );
            let spoken = spoken.unwrap();
            let frames = Pace::of("w20w21w22", 8).frames(text);
            assert_eq!(spoken.written.generated_tokens, frames, "{text}");
            let part = Part {
                prompt: reverb.prompt(text),
                frames,
            };
            let steps = if steps == 0 { 8 } else { steps };
            let expected = by_definition(&reverb, &projector, &part, steps, seed as u32);
            assert_eq!(spoken.written.codes, expected, "{text}");
            assert!(expected.iter().all(|&code| code < reverb.synth.open()));
            assert_eq!(spoken.written.prompt_tokens, part.prompt.len() + 9);
        }
        // Another voice, which speaks another language.
        reverb.set_voice(&projector, "DE_Ben").unwrap();
        assert_eq!(reverb.language, "de");
        reverb.set_language("fr-CA").unwrap();
        reverb.set_voice(&projector, "en_zoe").unwrap();
        assert_eq!(reverb.language, "fr", "a language that was chosen stays");
    }

    #[test]
    fn long_texts_are_spoken_part_by_part() {
        let (model, projector) = tiny();
        let mut reverb = reverb(&model, &projector);
        // A voice so slow that a few numbers take 30 seconds, and a high speed
        // so that the parts fit in the small model's context.
        reverb.voice = Arc::new(ReverbVoice {
            rows: Rng(5).floats(60 * reverb.synth.width(), -3.0, 3.0),
            text: vec![20, 21, 22],
            spoken: 60,
        });
        reverb.set_speed(4.0);
        let text = ["1234."; 25].join(" ");
        let pace = Pace::of("w20w21w22", 60);
        let words = pace.parts(&text);
        assert!(words.len() > 1);

        let mut options = Reverb::options();
        options.sampler.seed = 7;
        let (mut told, mut heard) = (vec![0], Vec::new());
        let mut listen = |progress: Progress<'_>| {
            told.push(progress.tokens);
            heard.extend_from_slice(progress.samples);
            true
        };
        let mut reporter = Reporter::new(&mut listen);
        let spoken = reverb.say(&projector, &text, &options, &mut reporter);
        let spoken = spoken.unwrap();
        // Each part has the noise of the seed after that of the one before.
        let (mut codes, mut samples) = (Vec::new(), Vec::new());
        for (words, seed) in words.into_iter().zip(7..) {
            let part = Part {
                prompt: reverb.prompt(words),
                frames: (pace.frames(words) as f64 / 4.0).round_ties_even() as usize,
            };
            let of_part = by_definition(&reverb, &projector, &part, 8, seed);
            samples.extend(reverb.wave(&projector, &of_part).unwrap());
            codes.extend(of_part);
        }
        assert_eq!(spoken.written.codes, codes);
        assert_eq!(spoken.samples, samples);
        assert_eq!(heard, samples, "all of it was heard, once");
        assert!(told.windows(2).all(|pair| pair[0] <= pair[1]), "{told:?}");
        assert_eq!(told.last(), Some(&(codes.len() / 8)));

        // Three passes, and then no more.
        let mut passes = 0;
        let mut stop = |_: Progress<'_>| {
            passes += 1;
            passes < 3
        };
        let mut reporter = Reporter::new(&mut stop);
        let spoken = reverb.say(&projector, &text, &options, &mut reporter);
        let spoken = spoken.unwrap();
        assert_eq!((spoken.written.finish, passes), (Finish::Canceled, 3));
        assert!(spoken.samples.is_empty() && spoken.written.codes.is_empty());

        // At half its own pace a part does not fit in the context of 512.
        reverb.set_speed(0.5);
        let all = &mut |_: Progress<'_>| true;
        let refused = reverb.say(&projector, &text, &options, &mut Reporter::new(all));
        assert!(matches!(
            refused,
            Err(Error::ContextFull { n_ctx: 512, .. })
        ));
        let refused = reverb.say(&projector, " () ", &options, &mut Reporter::new(all));
        assert!(refused.is_err(), "nothing to say");
    }

    #[test]
    fn a_voice_is_cloned_from_a_recording_and_its_words() {
        let (model, projector) = tiny();
        let mut reverb = reverb(&model, &projector);
        reverb.set_voice(&projector, "de_ben").unwrap();
        // A tenth of a second of silence, half a second of noise and silence
        // again, quieter than a voice should be.
        let mut samples = vec![0.0; 1600];
        samples.extend(Rng(3).floats(8000, -0.002, 0.002));
        samples.extend([0.0; 1700]);
        let mut sound = Sound {
            samples,
            rate: 16_000,
        };
        let refused = reverb.clone_voice(&projector, &sound, " \n");
        assert!(refused.is_err(), "nobody said what it says");
        let before = Arc::clone(&reverb.voice);
        reverb
            .clone_voice(&projector, &sound, "It\u{2019}s  me")
            .unwrap();
        assert!(!Arc::ptr_eq(&before, &reverb.voice));
        assert_eq!(reverb.language, "en", "no longer the other voice's");

        // 11,300 samples are 17.7 frames, and the speaking 0.7 seconds of them.
        let voice = &reverb.voice;
        assert_eq!(voice.rows.len(), 18 * reverb.synth.width());
        assert_eq!(voice.spoken, 18);
        let words = model.tokenizer().encode("It's me", false, false);
        assert_eq!(voice.text, words);
        // The rows are those of the codes of the raised recording.
        let mut raised = kaiser_best(&sound.samples, sound.rate, HIGGS_RATE);
        raise_quiet(&mut raised);
        assert!((level(&raised) - 0.1).abs() < 1e-3);
        raised.resize(18 * 960, 0.0);
        let encoder = HiggsEncoder::bind(&projector).unwrap();
        let codes = encoder.encode(&projector, &raised).unwrap();
        assert_eq!(voice.rows, reverb.synth.rows(&projector, &codes));

        // It speaks in it, and a recording of over a minute is too long.
        let all = &mut |_: Progress<'_>| true;
        let options = Reverb::options();
        let spoken = reverb.say(&projector, "yes", &options, &mut Reporter::new(all));
        assert!(!spoken.unwrap().written.codes.is_empty());
        sound.rate = 187;
        assert!(reverb.clone_voice(&projector, &sound, "It's me").is_err());
    }

    #[test]
    fn few_codes_are_committed_early() {
        // `ceil(200 * (t[i + 1] - t[i]))` for t = i / (80 - 9i).
        let shares: Vec<usize> = (0..8).map(|step| share(step, 8, 200)).collect();
        assert_eq!(shares, [3, 4, 5, 7, 11, 18, 37, 118]);
        assert_eq!(share(0, 1, 200), 200);
        assert!(shares.iter().sum::<usize>() >= 200);
    }

    #[test]
    fn the_open_code_is_never_the_best() {
        assert_eq!(highest(&[0.5, 2.0, 2.0, 9.0]), (1, 2.0));
        let scores = [1.0f32, 2.0, 3.0];
        let sum: f64 = scores.iter().map(|&x| f64::from(x).exp()).sum();
        assert!((f64::from(log_sum(&scores)) - sum.ln()).abs() < 1e-6);
        // Large scores do not overflow.
        assert!((log_sum(&[1000.0, 1000.0]) - 1000.693).abs() < 1e-3);
    }

    /// Sound of so many windows of 10 samples, each loud or silent.
    fn windows(parts: &[(usize, f32)]) -> Vec<f32> {
        let of = |&(count, level): &(usize, f32)| vec![level; count * 10];
        parts.iter().flat_map(of).collect()
    }

    #[test]
    fn silence_at_the_ends_is_cut() {
        let cut = |parts: &[(usize, f32)]| {
            let range = without_silence(&windows(parts), 10);
            (range.start / 10, range.end / 10)
        };
        // -50 dB are 0.00316.
        let (loud, quiet) = (0.1, 0.003);
        assert_eq!(cut(&[(50, quiet), (30, loud), (40, 0.0)]), (40, 90));
        // Fewer silent windows than are kept.
        assert_eq!(cut(&[(4, 0.0), (30, loud), (6, 0.0)]), (0, 40));
        // A burst after a pause goes, and one within a pause stays.
        let burst = |pause: usize| [(30, loud), (pause, 0.0), (12, loud), (30, 0.0)];
        assert_eq!(cut(&burst(21)), (0, 40));
        assert_eq!(cut(&burst(19)), (0, 71));
        // One at the start goes too, but not the only sound there is.
        assert_eq!(
            cut(&[(2, loud), (25, 0.0), (13, loud), (25, 0.0), (3, loud)]),
            (17, 50)
        );
        assert_eq!(cut(&[(30, 0.0), (5, loud), (30, 0.0)]), (20, 45));
        assert_eq!(cut(&[(30, quiet)]), (0, 30));
        assert_eq!(without_silence(&[0.5; 7], 10), 0..7);
    }

    #[test]
    fn long_pauses_are_not_speaking() {
        let seconds = |parts: &[(usize, f32)]| {
            let samples = windows(parts);
            (speaking_seconds(&samples, 1000) * 100.0).round() as usize
        };
        // A tenth of a second counts before the first word, a fifth after the
        // last, and half a second between two.
        assert_eq!(seconds(&[(30, 0.0), (40, 0.1), (30, 0.0)]), 10 + 40 + 20);
        assert_eq!(seconds(&[(3, 0.0), (40, 0.1), (7, 0.0)]), 3 + 40 + 7);
        assert_eq!(seconds(&[(5, 0.1), (70, 0.0), (5, 0.1)]), 5 + 50 + 5);
        assert_eq!(seconds(&[(5, 0.1), (49, 0.0), (5, 0.1)]), 5 + 49 + 5);
        // What is silent depends on how loud the recording is as a whole.
        assert_eq!(seconds(&[(20, 1e-4), (20, 1e-7), (20, 1e-4)]), 60);
        assert_eq!(
            seconds(&[(60, 1e-4), (200, 1e-7), (60, 1e-4)]),
            60 + 50 + 60
        );
        // Nothing but silence is as long as it is, and so is less than a window.
        assert_eq!(seconds(&[(30, 0.0)]), 30);
        assert_eq!(speaking_seconds(&[0.5; 5], 1000), 0.005);
    }

    #[test]
    fn quiet_recordings_are_raised() {
        let raised = |samples: &[f32]| {
            let mut samples = samples.to_vec();
            raise_quiet(&mut samples);
            samples
        };
        // -40 dB are 0.01.
        assert_eq!(raised(&[0.02, -0.02]), [0.02, -0.02]);
        assert_eq!(raised(&[0.0, 0.0]), [0.0, 0.0]);
        let got = raised(&[0.005, -0.005]);
        assert!((got[0] - 0.1).abs() < 1e-6 && got[1] == -got[0], "{got:?}");
        // A click keeps the rest from it.
        let mut click = vec![0.001f32; 10_000];
        click[7] = 0.5;
        let got = raised(&click);
        assert!((got[7] - 0.99).abs() < 1e-6 && (got[0] - 0.00198).abs() < 1e-6);
    }

    #[test]
    fn languages_have_codes_and_names() {
        assert_eq!(code_of("PL"), Some("pl"));
        assert_eq!(code_of("polish"), Some("pl"));
        assert_eq!(code_of("ja"), None);
    }
}
