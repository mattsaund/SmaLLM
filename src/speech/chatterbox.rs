//! Chatterbox Turbo: a GPT-2 of 24 layers, the talker (T3), writes speech
//! tokens of a text, and S3Gen makes them a wave in the voice of a reference
//! (`media/synth/chatterbox.rs`).
//!
//! The talker reads rows, not tokens: those of the voice first (the
//! speaker's row and the rows of the speech tokens of what the speaker
//! said, 376 in the voice the file keeps), then the text's tokens and the
//! speech start token. It writes speech tokens until the speech stop token.
//! Its vocabulary holds GPT-2's text tokens and, after them, the 6,563
//! speech tokens, of which it only ever writes the latter.
//!
//! This is llama.cpp's loop (`chatterbox_gen_audio_pipeline` in
//! `tools/mtmd/mtmd-helper-gen.cpp`) and Resemble AI's (`tts_turbo.py` and
//! `T3.inference_turbo`). Where they differ, it follows Resemble AI's:
//!
//! - The text is cleaned up first, as `punc_norm` does: a capital first
//!   letter, single spaces, plain punctuation, and a full stop at the end.
//! - Tokens are picked as `inference_turbo` picks them: the logits divided
//!   by the temperature, the 1,000 most likely kept, then the most likely
//!   that make up 95 percent, and only then the penalty of 1.2 on the tokens
//!   written so far (the speech start token, before the first). llama.cpp's
//!   sampler weighs the penalty in first.
//! - It writes up to 1,001 tokens, 40 seconds, as Resemble AI's code
//!   allows, where llama.cpp stops at 512.
//! - A text that may take longer is said in parts, each from the voice on,
//!   where both cut it off. They end where sentences do. Where the sound is
//!   wanted as it is made, each sentence is a part, since S3Gen's flow works
//!   on the whole of one.
//!
//! Resemble AI's code also marks its waves with an inaudible watermark
//! (Perth), which neither llama.cpp nor this engine does.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::text::sentences;
use super::turns::{PART_BYTES, cut};
use super::{Codes, Options, Reporter, Spoken};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::Projector;
use crate::media::synth::{ChatterVoice, Chatterbox as S3Gen, Mt19937, Reference, SILENCE};
use crate::model::{Input, Model, Session};
use crate::sampler::SamplerConfig;

/// The most tokens the talker writes for a text: the first, and a thousand
/// more (`max_gen_len`).
const MOST_TOKENS: usize = 1001;

/// The longest text in bytes that is said in one part. English takes 30 to 35
/// seconds for as much.
const WHOLE_BYTES: usize = 500;

/// How long a part is at least where each sentence is one. Shorter ones go
/// with the next, since the talker says a word or two alone less well.
const SHORTEST_PART: usize = 40;

/// The speech tokens that S3Gen reads. The talker's two after them start
/// and stop its speech.
const SPEECH_CODES: u32 = 6561;

/// Chatterbox's talker and its synthesizer.
#[derive(Clone)]
pub(super) struct Chatterbox {
    synth: Arc<S3Gen>,
    /// The first speech token, and the tokens that start and stop speech.
    speech: u32,
    start: u32,
    stop: u32,
    /// The voice it speaks in: the talker's rows of it, and the reference
    /// of the flow.
    rows: Vec<f32>,
    reference: Reference,
}

impl Chatterbox {
    /// Chatterbox's loop for `model`, which must be its talker: its
    /// vocabulary has the speech tokens, and its rows are as wide as the
    /// synthesizer's voices. It speaks in the file's first voice until it
    /// is given another.
    pub(super) fn new(model: &Model, synth: Box<S3Gen>) -> Result<Chatterbox> {
        let width = model.config().n_embd;
        if synth.talker_width() != width {
            return Err(Error::invalid(format!(
                "this synthesizer's voices are rows {} wide, and the model's are {width}: they are \
                 not made for each other",
                synth.talker_width()
            )));
        }
        let tokenizer = model.tokenizer();
        let speech = tokenizer.find(b"<|speech_0|>").ok_or_else(|| {
            Error::invalid(
                "this model has no speech tokens: Chatterbox's synthesizer needs its talker",
            )
        })?;
        let (start, stop) = (speech + SPEECH_CODES, speech + SPEECH_CODES + 1);
        if stop as usize >= model.config().n_vocab {
            return Err(Error::invalid(
                "this model has too few speech tokens for Chatterbox",
            ));
        }
        let Some(voice) = synth.voices().first() else {
            return Err(Error::invalid(
                "this synthesizer keeps no voice: give it one to speak in",
            ));
        };
        let (rows, reference) = (voice.rows.clone(), voice.reference.clone());
        Ok(Chatterbox {
            synth: synth.into(),
            speech,
            start,
            stop,
            rows,
            reference,
        })
    }

    /// The voices of the file, the default one first.
    pub(super) fn voices(&self) -> Vec<String> {
        let voices = self.synth.voices().iter();
        voices.map(|voice| voice.name.clone()).collect()
    }

    /// Speaks from now on in the file's voice `name`, in any case.
    pub(super) fn set_voice(&mut self, name: &str) -> Result<()> {
        let mut voices = self.synth.voices().iter();
        let Some(voice) = voices.find(|voice| voice.name.eq_ignore_ascii_case(name)) else {
            return Err(Error::invalid(format!(
                "this model has no voice '{name}': it has {}",
                self.voices().join(", ")
            )));
        };
        (self.rows, self.reference) = (voice.rows.clone(), voice.reference.clone());
        Ok(())
    }

    /// Speaks from now on in the voice of `sound`, more than five seconds of
    /// someone speaking.
    pub(super) fn clone_voice(&mut self, projector: &Projector, sound: &Sound) -> Result<()> {
        let (rows, reference) = ChatterVoice::bind(projector)?.read(projector, sound)?;
        if rows.len() % self.synth.talker_width() != 0 {
            return Err(Error::format(
                "the speaker encoder's rows are not as wide as the talker's",
            ));
        }
        (self.rows, self.reference) = (rows, reference);
        Ok(())
    }

    /// How Resemble AI's code picks the talker's tokens.
    pub(super) fn options() -> Options {
        Options {
            sampler: SamplerConfig {
                temperature: 0.8,
                top_k: 1000,
                top_p: 0.95,
                min_p: 0.0,
                repeat_penalty: 1.2,
                repeat_last_n: usize::MAX,
                ..SamplerConfig::default()
            },
            max_tokens: 0,
            ..Options::default()
        }
    }

    /// The samples of speech for each token: 960 at 24 kHz.
    pub(super) fn samples_per_token(&self) -> usize {
        self.synth.samples_per_token()
    }

    /// Speaks `text` in `session`, which is cleared first: the talker's
    /// tokens of each of its [`parts`], then S3Gen's wave of them. `report` is
    /// told how many tokens of speech there are after each, and of the wave
    /// after each part, and says when to stop.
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
        let mut picker = Picker::new(&options.sampler, self.start - self.speech);
        let mut rng = Mt19937::new(options.sampler.seed as u32);
        let mut spoken = Spoken {
            samples: Vec::new(),
            rate: self.synth.rate(),
            channels: 1,
            score: None,
            written: Codes {
                codes: Vec::new(),
                prompt_tokens: 0,
                reused_tokens: 0,
                generated_tokens: 0,
                prompt_time: Duration::ZERO,
                generate_time: Duration::ZERO,
                finish: Finish::End,
            },
            wave_time: Duration::ZERO,
        };
        let written = &mut spoken.written;
        // The rows of the voice are not tokens, which the session cannot
        // match with what it holds: they are read again for each text. Its
        // parts all go on from them.
        session.truncate(0);
        let voice = self.rows.len() / width;
        // The options limit the tokens of all the parts.
        let limit = match options.max_tokens {
            0 => usize::MAX,
            most => most,
        };
        for part in parts(text, options.stream) {
            if written.generated_tokens >= limit {
                written.finish = Finish::Length;
                break;
            }
            let start = Instant::now();
            let part = clean(&part);
            let mut words = model.tokenizer().encode_parts(&[(&part, false)], false);
            words.push(self.start);
            let n_ctx = session.n_ctx();
            if voice + words.len() >= n_ctx {
                return Err(Error::ContextFull {
                    n_ctx,
                    needed: voice + words.len() + 1,
                });
            }
            session.start_prompt();
            if session.tokens().is_empty() {
                session.eval_hidden(Input::Embeddings(&self.rows), |_, _| {})?;
                written.prompt_tokens += voice;
            }
            session.truncate(voice);
            let mut state = vec![0.0; width];
            let last = words.len() - 1;
            session.eval_hidden(Input::Tokens(&words), |index, row| {
                if index == last {
                    state.copy_from_slice(row);
                }
            })?;
            written.prompt_tokens += words.len();
            session.start_answer();
            written.prompt_time += start.elapsed();

            let start = Instant::now();
            let from = written.codes.len();
            let most = limit.min(written.generated_tokens + MOST_TOKENS);
            picker.start_over();
            let ended = loop {
                if written.generated_tokens >= most {
                    break Finish::Length;
                }
                let logits = session.logits_of(&state)?;
                let speech = &logits[self.speech as usize..=self.stop as usize];
                let token = self.speech + picker.pick(speech);
                written.generated_tokens += 1;
                if token == self.stop {
                    break Finish::End;
                }
                written.codes.push(token);
                if !report.tell(written.codes.len(), &[]) {
                    break Finish::Canceled;
                }
                if session.tokens().len() >= n_ctx {
                    break Finish::Context;
                }
                session.eval_hidden(Input::Tokens(&[token]), |_, row| {
                    state.copy_from_slice(row);
                })?;
            };
            session.rest();
            written.generate_time += start.elapsed();
            // The flow reads the codes it knows, and a little silence after.
            let tokens = written.codes[from..].iter();
            let mut codes: Vec<u32> = tokens
                .map(|&token| token - self.speech)
                .filter(|&code| code < SPEECH_CODES)
                .collect();
            if !codes.is_empty() {
                codes.extend([SILENCE; 3]);
                let start = Instant::now();
                let wave = self
                    .synth
                    .wave(projector, &codes, &self.reference, &mut rng)?;
                spoken.samples.extend(wave);
                spoken.wave_time += start.elapsed();
            }
            if ended != Finish::End {
                written.finish = ended;
            }
            // A part that was cut at its own limit does not end the text.
            let stopped = matches!(ended, Finish::Canceled | Finish::Context);
            if stopped || !report.tell(written.codes.len(), &spoken.samples) {
                if !stopped {
                    written.finish = Finish::Canceled;
                }
                break;
            }
        }
        if spoken.samples.is_empty() {
            return Err(Error::invalid("the talker wrote no speech"));
        }
        Ok(spoken)
    }
}

/// The parts that `text` is said in, one after another. All of it where that
/// is short enough for the talker, or else as many sentences at a time as
/// [`PART_BYTES`] hold. With `stream` each sentence is a part, so that its
/// sound comes before the next is written.
fn parts(text: &str, stream: bool) -> Vec<String> {
    if !stream && text.len() <= WHOLE_BYTES {
        return vec![text.to_string()];
    }
    let least = match stream {
        true => SHORTEST_PART,
        false => PART_BYTES,
    };
    let mut parts: Vec<String> = Vec::new();
    let mut add = |piece: &str, least: usize| match parts.last_mut() {
        Some(last) if last.len() < least && last.len() + piece.len() < PART_BYTES => {
            last.push(' ');
            last.push_str(piece);
        }
        _ => parts.push(piece.to_string()),
    };
    for sentence in sentences(text) {
        for piece in cut(sentence, PART_BYTES) {
            // A short piece is no part of its own at the end either.
            match piece.len() < SHORTEST_PART {
                true => add(&piece, PART_BYTES),
                false => add(&piece, least),
            }
        }
    }
    match parts.is_empty() {
        true => vec![text.to_string()],
        false => parts,
    }
}

/// How the talker's tokens are picked, as `T3.inference_turbo` does: the
/// temperature, top-k and top-p of the sampler's settings, then its
/// repetition penalty on the tokens picked so far, then a draw. A
/// temperature of zero picks the most likely token after the penalty.
struct Picker {
    config: SamplerConfig,
    /// The tokens the penalty weighs down, by their place among the speech
    /// tokens.
    picked: Vec<bool>,
    /// The speech start token, which the penalty weighs down before the
    /// first pick, as Resemble AI's code does.
    start: u32,
    first: bool,
    rng: Mt19937,
}

impl Picker {
    /// A picker with the sampler's settings, `start` the place of the
    /// speech start token among the speech tokens.
    fn new(config: &SamplerConfig, start: u32) -> Picker {
        Picker {
            config: config.clone(),
            picked: Vec::new(),
            start,
            first: true,
            rng: Mt19937::new(config.seed as u32),
        }
    }

    /// Forgets what was picked, for a text of its own. The draws go on.
    fn start_over(&mut self) {
        self.picked.clear();
        self.first = true;
    }

    /// Picks one of the speech tokens whose logits are `logits`, by its
    /// place among them, and remembers it for the penalty.
    fn pick(&mut self, logits: &[f32]) -> u32 {
        let config = &self.config;
        if self.picked.len() < logits.len() {
            self.picked.resize(logits.len(), false);
        }
        let penalized = |index: usize| match self.first {
            true => index == self.start as usize,
            false => self.picked[index],
        };
        let penalty = config.repeat_penalty;
        let weigh = |index: usize, score: f32| match penalty != 1.0 && penalized(index) {
            true if score < 0.0 => score * penalty,
            true => score / penalty,
            false => score,
        };
        let chosen = if config.temperature <= 0.0 {
            // The first of equals wins.
            let mut best = 0;
            let mut best_score = f32::NEG_INFINITY;
            for (index, &logit) in logits.iter().enumerate() {
                let score = weigh(index, logit);
                if score > best_score {
                    best = index;
                    best_score = score;
                }
            }
            best
        } else {
            let mut scores: Vec<f32> = logits.iter().map(|&l| l / config.temperature).collect();
            keep_top_k(&mut scores, config.top_k);
            keep_top_p(&mut scores, config.top_p);
            if config.min_p > 0.0 {
                keep_min_p(&mut scores, config.min_p);
            }
            for (index, score) in scores.iter_mut().enumerate() {
                *score = weigh(index, *score);
            }
            draw(&scores, &mut self.rng)
        };
        self.first = false;
        self.picked[chosen] = true;
        chosen as u32
    }
}

/// `TopKLogitsWarper`: the scores below the `k`th largest become minus
/// infinity. Zero keeps all.
fn keep_top_k(scores: &mut [f32], k: usize) {
    if k == 0 || k >= scores.len() {
        return;
    }
    let mut sorted: Vec<f32> = scores.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let threshold = sorted[k - 1];
    scores
        .iter_mut()
        .filter(|score| **score < threshold)
        .for_each(|score| *score = f32::NEG_INFINITY);
}

/// `TopPLogitsWarper`: the least likely tokens whose probabilities add up
/// to at most `1 - p` become minus infinity, keeping at least one. One
/// keeps all.
fn keep_top_p(scores: &mut [f32], p: f32) {
    if p >= 1.0 {
        return;
    }
    let probabilities = softmax(scores);
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let mut sum = 0.0f64;
    for (rank, &index) in order.iter().enumerate() {
        sum += probabilities[index];
        if sum > 1.0 - f64::from(p) || rank + 1 == order.len() {
            break;
        }
        scores[index] = f32::NEG_INFINITY;
    }
}

/// `MinPLogitsWarper`: tokens less likely than `min_p` times the most
/// likely become minus infinity.
fn keep_min_p(scores: &mut [f32], min_p: f32) {
    let probabilities = softmax(scores);
    let best = probabilities.iter().fold(0.0f64, |m, &p| m.max(p));
    for (score, p) in scores.iter_mut().zip(probabilities) {
        if p < f64::from(min_p) * best {
            *score = f32::NEG_INFINITY;
        }
    }
}

/// The probabilities of `scores`, in double precision.
fn softmax(scores: &[f32]) -> Vec<f64> {
    let max = scores.iter().fold(f32::NEG_INFINITY, |m, &s| m.max(s));
    let exp: Vec<f64> = scores.iter().map(|&s| f64::from(s - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    exp.into_iter().map(|e| e / sum).collect()
}

/// A token drawn with the probabilities of `scores`.
fn draw(scores: &[f32], rng: &mut Mt19937) -> usize {
    let probabilities = softmax(scores);
    let target = rng.canonical_f64();
    let mut sum = 0.0;
    let mut last = 0;
    for (index, p) in probabilities.iter().enumerate() {
        if *p <= 0.0 {
            continue;
        }
        sum += p;
        last = index;
        if target < sum {
            return index;
        }
    }
    last
}

/// The text as Resemble AI's `punc_norm` cleans it up for the talker: an
/// empty text asks for one, the first letter is made a capital, runs of
/// white space one space, uncommon punctuation plain, and a text that does
/// not end in punctuation gets a full stop.
pub(super) fn clean(text: &str) -> String {
    if text.is_empty() {
        return "You need to add some text for me to talk.".to_string();
    }
    let mut chars = text.chars();
    let first = chars.next().map(|c| match c.is_lowercase() {
        true => c.to_uppercase().collect::<String>(),
        false => c.to_string(),
    });
    let text = format!("{}{}", first.unwrap_or_default(), chars.as_str());
    let mut text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    for (from, to) in [
        ("\u{2026}", ", "),
        (":", ","),
        ("\u{2014}", "-"),
        ("\u{2013}", "-"),
        (" ,", ","),
        ("\u{201c}", "\""),
        ("\u{201d}", "\""),
        ("\u{2018}", "'"),
        ("\u{2019}", "'"),
    ] {
        text = text.replace(from, to);
    }
    let mut text = text.trim_end_matches(' ').to_string();
    if ![".", "!", "?", "-", ","]
        .iter()
        .any(|end| text.ends_with(end))
    {
        text.push('.');
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_and_streamed_texts_are_said_in_parts() {
        let text = "Yes. We left for the coast at seven in the morning. \
                    The road was empty. It had snowed all night, and nobody else was up.";
        assert_eq!(parts(text, false), [text]);
        // A sentence at a time, but for the short ones.
        assert_eq!(
            parts(text, true),
            [
                "Yes. We left for the coast at seven in the morning. The road was empty.",
                "It had snowed all night, and nobody else was up.",
            ]
        );
        assert_eq!(parts("No.", true), ["No."]);
        assert_eq!(parts("", true), [""]);
        // As many sentences as a part holds, and none is lost.
        let long = [text; 9].join(" ");
        for stream in [false, true] {
            let parts = parts(&long, stream);
            assert!(parts.len() > 3);
            assert!(parts.iter().all(|part| part.len() <= PART_BYTES));
            assert_eq!(parts.join(" "), long);
        }
    }

    #[test]
    fn texts_are_cleaned_as_punc_norm_does() {
        assert_eq!(clean(""), "You need to add some text for me to talk.");
        assert_eq!(clean("hello   world"), "Hello world.");
        assert_eq!(clean("Wait: what\u{2026}"), "Wait, what,");
        assert_eq!(
            clean("\u{201c}Yes\u{201d} \u{2014} she said"),
            "\"Yes\" - she said."
        );
        assert_eq!(clean("Done!"), "Done!");
        assert_eq!(clean("it\u{2019}s fine , ok"), "It's fine, ok.");
    }

    #[test]
    fn tokens_are_picked_as_inference_turbo_picks_them() {
        let greedy = SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 2.0,
            ..SamplerConfig::default()
        };
        // The start token is weighed down before the first pick only.
        let mut picker = Picker::new(&greedy, 2);
        assert_eq!(picker.pick(&[1.0, 0.5, 1.5]), 0);
        // Token 0 is weighed down now: 1.0 / 2 is below 0.6.
        assert_eq!(picker.pick(&[1.0, 0.6, 0.1]), 1);
        // A negative score grows more negative.
        assert_eq!(picker.pick(&[-1.0, -1.0, -1.5]), 2);
        // Top-k and top-p keep the best.
        let mut scores = vec![1.0, 3.0, 2.0, 0.0];
        keep_top_k(&mut scores, 2);
        assert_eq!(scores[0], f32::NEG_INFINITY);
        assert_eq!(scores[3], f32::NEG_INFINITY);
        let mut scores = vec![10.0, 0.0, 0.0];
        keep_top_p(&mut scores, 0.9);
        assert_eq!(scores, [10.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
        // Draws follow the probabilities.
        let mut rng = Mt19937::new(1);
        let counts = (0..1000).fold([0; 2], |mut counts, _| {
            counts[draw(&[0.0, 2.0f32.ln() + 0.0], &mut rng)] += 1;
            counts
        });
        assert!(counts[1] > 600 && counts[1] < 730, "{counts:?}");
    }
}
