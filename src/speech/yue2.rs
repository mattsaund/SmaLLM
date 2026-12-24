//! YuE2 writes songs. Its language model writes the score in ABC notation,
//! then a code for each 40 ms of the song, and its synthesizer makes stereo
//! sound at 48 kHz of the codes (`media/synth/yue2.rs`).
//!
//! The text says how the song sounds and what is sung in it, on lines of
//! their own under two headings:
//!
//! ```text
//! [Tags]
//! English, warm piano pop, expressive female voice, 88 BPM
//! [Lyrics]
//! [Verse]
//! Neon fades along the lane
//! ```
//!
//! A score may follow under `[ABC]`, and the song is then that one. The
//! voice says what the model writes first: a score with chords (`full`), one
//! of the melody alone (`melody`), or none (`off`). The "tts" template of the
//! model's file makes the prompt of these, as `protocol.py` of YuE's code
//! has it.
//!
//! The tokens of the score and those of the song are drawn with settings of
//! their own, from the score's text and from the codes alone
//! (`sampling.py`). A token that was one of the last few loses likelihood for
//! every time it was there. A song without a score is drawn with a little
//! guidance: a second session reads the bare instruction and the codes, and
//! the scores move away from what it says.
//!
//! The second transformer of the synthesizer reads the keys and values of
//! all of it. A song of up to about seven minutes is made in one go, from
//! the cache of the session that wrote it. A longer one is made in parts,
//! each from the prompt, the score and its own codes, read anew
//! (`song_chunks` in `nar.py`).
//!
//! llama.cpp's loop (`yue2_gen_audio_pipeline`) does the same. Its draws are
//! those of this one for the same seed.

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use super::prompt::{TtsTemplate, song_parts};
use super::{Codes, Options, Reporter, Spoken};
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::Projector;
use crate::media::synth::yue2::STEPS;
use crate::media::synth::{self, Mt19937, OobleckState, uniform_f64};
use crate::model::{Input, Model, Session};
use crate::sampler::SamplerConfig;

/// The codes that a frame of a song may be.
const CODES: u32 = 32_768;

/// The voices, by what the model writes before the codes.
const MODES: [&str; 3] = ["full", "melody", "off"];

/// How far a song without a score is steered away from what the bare
/// instruction makes (`guidance` in `protocol.py`). One with a score is not,
/// unless the options say so.
const GUIDANCE: f32 = 1.01;

/// The heading of a score in the text.
const SCORE: &str = "\n[ABC]\n";

/// How the tokens of a stage are drawn (`Sampling` in `protocol.py`).
#[derive(Clone, Copy, Debug)]
struct Stage {
    temperature: f32,
    top_k: usize,
    top_p: f32,
    /// What the score of a token is divided by for each time it is among
    /// the last `window` of the stage, or multiplied by if it is below zero.
    penalty: f32,
    window: usize,
    /// The fewest tokens before the end of the stage, and the most.
    least: usize,
    most: usize,
    /// How many of the best tokens top-p leaves at least.
    kept: usize,
}

/// The stage of the score, and that of the song.
const SCORE_STAGE: Stage = Stage {
    temperature: 0.7,
    top_k: 30,
    top_p: 0.9,
    penalty: 1.005,
    window: 100,
    least: 32,
    most: 4096,
    kept: 1,
};
const SONG_STAGE: Stage = Stage {
    temperature: 1.0,
    top_k: 100,
    top_p: 0.95,
    penalty: 1.2,
    window: 50,
    least: 200,
    most: 9000,
    kept: 1,
};

impl Stage {
    /// Draws the next token, a place in `scores`, one of which is the end of
    /// the stage. `history` has the places of the stage's tokens so far. This
    /// is `distribution` of `sampling.py`, with the draw of llama.cpp's loop.
    fn draw(&self, scores: &mut [f32], end: usize, history: &[u32], rng: &mut Mt19937) -> u32 {
        let recent = &history[history.len().saturating_sub(self.window)..];
        for (at, &token) in recent.iter().enumerate() {
            if recent[..at].contains(&token) {
                continue;
            }
            let times = recent.iter().filter(|&&other| other == token).count();
            let by = self.penalty.powf(times as f32);
            let score = &mut scores[token as usize];
            *score = match *score < 0.0 {
                true => *score * by,
                false => *score / by,
            };
        }
        if history.len() < self.least {
            scores[end] = f32::NEG_INFINITY;
        }
        // The best first, and the later one of two that tie.
        let better = |a: &u32, b: &u32| {
            let (a_score, b_score) = (scores[*a as usize], scores[*b as usize]);
            b_score.total_cmp(&a_score).then(b.cmp(a))
        };
        let mut order: Vec<u32> = (0..scores.len() as u32).collect();
        let greedy = self.temperature <= 0.0;
        let best = if greedy { 1 } else { self.top_k.max(1) };
        if best < order.len() {
            order.select_nth_unstable_by(best - 1, better);
            order.truncate(best);
        }
        order.sort_unstable_by(better);
        if greedy {
            return order[0];
        }
        let top = scores[order[0] as usize];
        let mut weights: Vec<f64> = order
            .iter()
            .map(|&token| f64::from((scores[token as usize] - top) / self.temperature).exp())
            .collect();
        // Those whose better ones have more than top_p of all likelihood go.
        let enough = f64::from(self.top_p) * weights.iter().sum::<f64>();
        let mut before = 0.0;
        for (at, weight) in weights.iter_mut().enumerate() {
            let own = *weight;
            if at >= self.kept && before > enough {
                *weight = 0.0;
            }
            before += own;
        }
        let mut left = uniform_f64(rng, 0.0, weights.iter().sum());
        for (&token, &weight) in order.iter().zip(&weights) {
            left -= weight;
            if left <= 0.0 && weight > 0.0 {
                return token;
            }
        }
        order[0]
    }
}

/// The session that writes a song, the one that guides it where there is
/// one, and the final hidden state of each after the last token.
struct Writer<'a> {
    session: &'a mut Session,
    guide: Option<Session>,
    /// How far the guide steers, 1 for not at all.
    guidance: f32,
    states: Vec<f32>,
}

impl Writer<'_> {
    /// Reads `tokens` after what each session holds.
    fn read(&mut self, tokens: &[u32]) -> Result<()> {
        let (last, d) = (tokens.len() - 1, self.session.model().config().n_embd);
        let states = &mut self.states;
        let input = Input::Tokens(tokens);
        let mut keep = |which: usize, index: usize, state: &[f32]| {
            if index == last {
                states[which * d..(which + 1) * d].copy_from_slice(state);
            }
        };
        match &mut self.guide {
            None => self
                .session
                .eval_hidden(input, |i, state| keep(0, i, state)),
            Some(guide) => self.session.eval_hidden_pair(guide, input, keep),
        }
    }

    /// Starts to guide what the session writes by what comes after `prompt`.
    fn guide(&mut self, prompt: &[u32]) -> Result<()> {
        let mut guide = self.session.sibling();
        let (last, states) = (prompt.len() - 1, &mut self.states);
        guide.eval_hidden(Input::Tokens(prompt), |index, state| {
            if index == last {
                states.extend_from_slice(state);
            }
        })?;
        self.guide = Some(guide);
        Ok(())
    }

    /// The scores of the next token, those of `ranges`: of the session, moved
    /// away from those of its guide.
    fn scores(&self, ranges: &[Range<u32>]) -> Result<Vec<f32>> {
        let mut scores = self.session.logits_among(&self.states, ranges)?;
        if self.guide.is_some() {
            let plain = scores.split_off(scores.len() / 2);
            for (score, plain) in scores.iter_mut().zip(plain) {
                *score = plain + self.guidance * (*score - plain);
            }
        }
        Ok(scores)
    }
}

/// YuE2's language model and its synthesizer.
#[derive(Clone)]
pub(super) struct Yue2 {
    synth: Arc<synth::Yue2>,
    /// The blocks of the synthesizer's transformer.
    blocks: Arc<Model>,
    template: Arc<TtsTemplate>,
    /// What to write before the codes, one of [`MODES`].
    mode: usize,
    /// The marks around a score and around a song, and the token of the
    /// first code.
    score: (u32, u32),
    song: (u32, u32),
    code: u32,
}

impl Yue2 {
    /// YuE2's loop for `model`, which must be its language model: its
    /// vocabulary has the codes and the marks of the prompt, and its blocks
    /// are shaped as those of the synthesizer in `projector`.
    pub(super) fn new(
        model: &Model,
        projector: &Projector,
        synth: Box<synth::Yue2>,
    ) -> Result<Yue2> {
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
                    "this model has no {name} token: YuE2's synthesizer needs YuE2's model"
                ))
            })
        };
        let code = find("<|codec_0|>")?;
        if find(&format!("<|codec_{}|>", CODES - 1))? != code + CODES - 1 {
            return Err(Error::format("the tokens of the codes are not in order"));
        }
        let text = |token: Option<u32>| {
            let text = token.map(|token| tokenizer.token_text(token));
            String::from_utf8_lossy(text.unwrap_or_default()).into_owned()
        };
        let (bos, eos) = (text(tokenizer.bos()), text(tokenizer.eos()));
        let template = TtsTemplate::of(model.gguf(), &bos, &eos)?
            .ok_or_else(|| Error::invalid("this model has no \"tts\" template for its prompt"))?;
        Ok(Yue2 {
            blocks: Arc::new(synth.blocks(projector, model)?),
            template: Arc::new(template),
            mode: 0,
            score: (find("<abc>")?, find("</abc>")?),
            song: (find("<|music_start|>")?, find("<|music_end|>")?),
            code,
            synth: synth.into(),
        })
    }

    /// How the codes are drawn, and the most of them, as YuE's code has it:
    /// six minutes of song. The score's tokens are always drawn its way.
    pub(super) fn options() -> Options {
        Options {
            sampler: SamplerConfig {
                temperature: SONG_STAGE.temperature,
                top_k: SONG_STAGE.top_k,
                top_p: SONG_STAGE.top_p,
                ..SamplerConfig::default()
            },
            max_tokens: 0,
            ..Options::default()
        }
    }

    /// The samples of each code, in each channel.
    pub(super) fn samples_per_token(&self) -> usize {
        self.synth.samples_per_code()
    }

    /// What may be written before the codes.
    pub(super) fn voices(&self) -> Vec<String> {
        MODES.map(str::to_string).to_vec()
    }

    /// Writes from now on what the voice `name` says before the codes.
    pub(super) fn set_voice(&mut self, name: &str) -> Result<()> {
        let found = MODES
            .iter()
            .position(|mode| mode.eq_ignore_ascii_case(name));
        self.mode = found.ok_or_else(|| {
            Error::invalid(format!(
                "YuE2 writes a score with chords (full), one of the melody (melody) or none \
                 (off), not '{name}'"
            ))
        })?;
        Ok(())
    }

    /// The tokens of the prompt for `text`: up to `<abc>`, or up to the start
    /// of the song where the text has the score or none is wanted. Those of
    /// the instruction alone too, the start of what guides a song without a
    /// score. A `raw` text is that prompt itself.
    fn prompt(&self, model: &Model, text: &str, raw: bool) -> Result<(Vec<u32>, Vec<u32>)> {
        let text = text.replace("\r\n", "\n");
        let rendered = match raw {
            true => None,
            false => {
                let mode = MODES[self.mode];
                Some(
                    self.template
                        .render(checked(&text, mode)?, "", mode, None)?,
                )
            }
        };
        let parts: Vec<(&str, bool)> = match &rendered {
            Some(rendered) => {
                let pieces = rendered.pieces().into_iter();
                pieces.map(|(piece, outside)| (piece, !outside)).collect()
            }
            None => vec![(&text, true)],
        };
        let tokenizer = model.tokenizer();
        let prompt = tokenizer.encode_parts(&parts, false);
        let ends = prompt.last();
        if ends != Some(&self.score.0) && ends != Some(&self.song.0) {
            return Err(Error::format(
                "the model's \"tts\" template makes no prompt for a song",
            ));
        }
        // The instruction is the first line. YuE's code cuts it into tokens
        // without the end of the line.
        let instruction = parts.first().map_or("", |(own, _)| own);
        let instruction = instruction.lines().next().unwrap_or_default();
        let bare = tokenizer.encode_parts(&[(instruction, true)], false);
        Ok((prompt, bare))
    }

    /// Writes and sings `text` in `session`, which goes on from what it holds
    /// of the prompt. `report` is told how many codes there are after each
    /// token and each step of the synthesizer, and says when to stop.
    /// `options.max_tokens` is the most codes, 9,000 for zero.
    pub(super) fn speak(
        &self,
        session: &mut Session,
        projector: &Projector,
        text: &str,
        options: &Options,
        report: &mut Reporter<'_>,
    ) -> Result<Spoken> {
        let model = Arc::clone(session.model());
        let (mut prefix, bare) = self.prompt(&model, text, options.raw)?;
        let n_ctx = session.n_ctx();
        // A song needs its marks and a code at least.
        if prefix.len() + 4 > n_ctx {
            return Err(Error::ContextFull {
                n_ctx,
                needed: prefix.len() + 4,
            });
        }
        let start = Instant::now();
        let same = session.tokens().iter().zip(&prefix);
        let same = same.take_while(|(held, token)| held == token).count();
        session.truncate(same.min(prefix.len() - 1));
        let reused = session.tokens().len();
        session.start_prompt();
        let mut writer = Writer {
            session,
            guide: None,
            guidance: match options.guidance {
                0.0 if MODES[self.mode] == "off" => GUIDANCE,
                0.0 => 1.0,
                guidance => guidance,
            },
            states: vec![0.0; model.config().n_embd],
        };
        writer.read(&prefix[reused..])?;
        writer.session.start_answer();
        let prompt_time = start.elapsed();
        let prompt_tokens = prefix.len();

        let start = Instant::now();
        let mut rng = Mt19937::new(options.sampler.seed as u32);
        let mut finish = Finish::End;
        let given = prefix.last() == Some(&self.song.0);
        if !given {
            // The score is ordinary text, which ends before the first token
            // of the vocabulary that is none.
            let first = model.tokenizer().find(b"<|endoftext|>");
            let words = first.unwrap_or(self.score.0);
            let ranges = [0..words, self.score.1..self.score.1 + 1];
            let room = n_ctx - prefix.len() - 4;
            let mut history = Vec::new();
            while history.len() < SCORE_STAGE.most.min(room) {
                let mut scores = writer.scores(&ranges)?;
                let token = SCORE_STAGE.draw(&mut scores, words as usize, &history, &mut rng);
                if token == words {
                    break;
                }
                history.push(token);
                writer.read(&[token])?;
                if !report.tell(0, &[]) {
                    finish = Finish::Canceled;
                    break;
                }
            }
            prefix.extend_from_slice(&history);
            let marks = [self.score.1, self.song.0];
            writer.read(&marks)?;
            prefix.extend_from_slice(&marks);
        }
        let written = prefix.len() - prompt_tokens;

        // The codes, drawn as the options say.
        let off = MODES[self.mode] == "off";
        let stage = Stage {
            temperature: options.sampler.temperature,
            top_k: options.sampler.top_k,
            top_p: options.sampler.top_p,
            most: match options.max_tokens {
                0 => SONG_STAGE.most,
                most => most,
            },
            kept: if off { 3 } else { 1 },
            ..SONG_STAGE
        };
        if writer.guidance != 1.0 {
            // The guide knows the score, but not the style and the words.
            let score = prefix.iter().position(|&token| token == self.score.0);
            let known = match score {
                Some(at) if !off => &prefix[at..],
                _ => &[self.song.0][..],
            };
            writer.guide(&[&bare[..], known].concat())?;
        }
        // The end of the song comes just before the first code, and so do
        // their scores.
        let ranges = [self.song.1..self.song.1 + 1, self.code..self.code + CODES];
        let mut places: Vec<u32> = Vec::new();
        while finish == Finish::End {
            if places.len() >= stage.most {
                finish = Finish::Length;
                break;
            }
            // The end of the song needs a place too.
            if writer.session.tokens().len() + 1 >= n_ctx {
                finish = Finish::Context;
                break;
            }
            let mut scores = writer.scores(&ranges)?;
            let place = stage.draw(&mut scores, 0, &places, &mut rng);
            if place == 0 {
                break;
            }
            places.push(place);
            writer.read(&[self.code + place - 1])?;
            if !report.tell(places.len(), &[]) {
                finish = Finish::Canceled;
            }
        }
        let codes: Vec<u32> = places.iter().map(|place| place - 1).collect();
        let session = writer.session;
        let generate_time = start.elapsed();

        let start = Instant::now();
        let mut samples = Vec::new();
        if finish != Finish::Canceled && !codes.is_empty() {
            session.eval_hidden(Input::Tokens(&[self.song.1]), |_, _| {})?;
            let seed = options.sampler.seed as u32;
            let steps = match options.steps {
                0 => STEPS,
                steps => steps,
            };
            let song = (&prefix[..], &codes[..]);
            let sung = self.sing(session, projector, song, seed, steps, report)?;
            match sung {
                Some(sung) => samples = sung,
                None => finish = Finish::Canceled,
            }
        }
        session.rest();
        let wave_time = start.elapsed();
        // The score stands between its marks, at the end of the prompt.
        let score = prefix.iter().position(|&token| token == self.score.0);
        let score = score.map_or(&[][..], |at| &prefix[at + 1..prefix.len() - 2]);
        Ok(Spoken {
            samples,
            rate: self.synth.rate(),
            channels: self.synth.channels(),
            score: match score.is_empty() {
                true => None,
                false => Some(model.tokenizer().decode(score, false)),
            },
            written: Codes {
                generated_tokens: written + codes.len(),
                codes,
                prompt_tokens,
                reused_tokens: reused,
                prompt_time,
                generate_time,
                finish,
            },
            wave_time,
        })
    }

    /// The sound of `codes`, which `session` read after `prefix` and before
    /// the end of the song. Their latents come first, in `steps` steps from
    /// noise: from the session's own cache where that is on this machine and
    /// the synthesizer's blocks have room for the whole song, or a part at a
    /// time. `report` is told of each step and of each piece of the sound.
    /// `None` where it said to stop.
    fn sing(
        &self,
        session: &Session,
        projector: &Projector,
        (prefix, codes): (&[u32], &[u32]),
        seed: u32,
        steps: usize,
        report: &mut Reporter<'_>,
    ) -> Result<Option<Vec<f32>>> {
        // A part takes a place for each code as the language model reads it
        // and one for its latents, with the end of the song and the rows at
        // both ends.
        let room = self.blocks.config().n_ctx_train;
        let most = (room.saturating_sub(prefix.len() + 3) / 2).max(1);
        let shares = codes.len() <= most && session.is_on_cpu();
        let mut rng = Mt19937::new(seed);
        let (mut samples, mut state) = (Vec::new(), OobleckState::default());
        let mut reader = None;
        let mut parts = codes.chunks(most).peekable();
        while let Some(part) = parts.next() {
            let mut blocks = match shares {
                true => session.beside(&self.blocks)?,
                false => {
                    let reader = match &mut reader {
                        Some(reader) => reader,
                        none => none.insert(session.on_cpu()?),
                    };
                    // The prompt and the score stay from part to part.
                    reader.truncate(prefix.len());
                    let mut tokens = prefix[reader.tokens().len()..].to_vec();
                    tokens.extend(part.iter().map(|code| self.code + code));
                    tokens.push(self.song.1);
                    reader.eval_hidden(Input::Tokens(&tokens), |_, _| {})?;
                    reader.beside(&self.blocks)?
                }
            };
            let noise = self.synth.noise(part.len(), &mut rng);
            let mut pass = |rows: &[f32], each: &mut dyn FnMut(usize, &[f32])| {
                blocks.eval_together(rows, |index, state| each(index, state))
            };
            let mut on_step = |_| report.tell(codes.len(), &[]);
            let latents = self
                .synth
                .latents(projector, noise, steps, &mut pass, &mut on_step)?;
            let Some(latents) = latents else {
                return Ok(None);
            };
            let mut heard = |made: &[f32]| {
                samples.extend_from_slice(made);
                report.tell(codes.len(), &samples)
            };
            let last = parts.peek().is_none();
            let synth = &self.synth;
            if !synth.sound(projector, &latents, &mut state, last, &mut heard)? {
                return Ok(None);
            }
        }
        Ok(Some(samples))
    }
}

/// `text` from its first heading on, or what it lacks: the style and the
/// words under their headings, and a score after them only where the `mode`
/// has one.
fn checked<'a>(text: &'a str, mode: &str) -> Result<&'a str> {
    let text = text.trim_start();
    let (song, score) = match text.split_once(SCORE) {
        Some((song, score)) => (song, Some(score)),
        None => (text, None),
    };
    song_parts(song)?;
    match score {
        Some(_) if mode == "off" => Err(Error::invalid(
            "a song without a score (off) cannot be given one under [ABC]",
        )),
        Some(score) if score.trim().is_empty() => {
            Err(Error::invalid("there is no score under [ABC]"))
        }
        _ => Ok(text),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Stage::draw` from the definition, without a shortcut: how likely each
    /// token is.
    fn likely(stage: &Stage, scores: &[f32], history: &[u32]) -> Vec<f64> {
        let n = scores.len();
        let recent = &history[history.len().saturating_sub(stage.window)..];
        let scores: Vec<f64> = (0..n)
            .map(|token| {
                let times = recent.iter().filter(|&&t| t as usize == token).count();
                let by = f64::from(stage.penalty).powi(times as i32);
                let score = f64::from(scores[token]);
                match (token == n - 1 && history.len() < stage.least, score < 0.0) {
                    (true, _) => f64::NEG_INFINITY,
                    (_, true) => score * by,
                    (_, false) => score / by,
                }
            })
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        order.truncate(stage.top_k);
        let weights = order
            .iter()
            .map(|&token| (scores[token] / f64::from(stage.temperature)).exp());
        let weights: Vec<f64> = weights.collect();
        let sum: f64 = weights.iter().sum();
        let mut out = vec![0.0; n];
        let mut before = 0.0;
        for (at, (&token, weight)) in order.iter().zip(&weights).enumerate() {
            if at < stage.kept || before / sum <= f64::from(stage.top_p) {
                out[token] = *weight;
            }
            before += weight;
        }
        let kept: f64 = out.iter().sum();
        out.iter().map(|weight| weight / kept).collect()
    }

    #[test]
    fn tokens_are_drawn_as_likely_as_yue_has_them() {
        let scores = [2.0, -1.0, 1.5, 0.3, 1.9, -0.2, 1.2, 1.0];
        let stage = Stage {
            temperature: 0.8,
            top_k: 5,
            top_p: 0.8,
            penalty: 1.3,
            window: 4,
            least: 3,
            most: 10,
            kept: 1,
        };
        let histories: [&[u32]; 4] = [&[], &[0, 0, 4], &[0, 1, 2, 3, 0, 0, 0], &[4, 4, 1]];
        for history in histories {
            for kept in [1, 3] {
                let stage = Stage { kept, ..stage };
                let want = likely(&stage, &scores, history);
                let mut rng = Mt19937::new(7);
                let draws = 20_000;
                let mut counts = [0usize; 8];
                for _ in 0..draws {
                    let token = stage.draw(&mut scores.clone(), 7, history, &mut rng);
                    counts[token as usize] += 1;
                }
                for (count, want) in counts.iter().zip(&want) {
                    let got = *count as f64 / f64::from(draws);
                    assert!((got - want).abs() < 0.015, "{history:?}: {got} for {want}");
                    assert!(*want > 0.0 || *count == 0);
                }
            }
        }
        // At zero it is the best, after the penalty.
        let greedy = Stage {
            temperature: 0.0,
            ..stage
        };
        let mut rng = Mt19937::new(1);
        assert_eq!(greedy.draw(&mut scores.clone(), 7, &[], &mut rng), 0);
        assert_eq!(greedy.draw(&mut scores.clone(), 7, &[0], &mut rng), 4);
        // The end cannot come before its time, however likely it is.
        let mut ending = [0.0, 1.0, 9.0];
        assert_eq!(greedy.draw(&mut ending.clone(), 2, &[0, 0], &mut rng), 1);
        assert_eq!(greedy.draw(&mut ending, 2, &[0, 0, 0], &mut rng), 2);
    }

    #[test]
    fn texts_have_their_headings() {
        let song = "[Tags]\npop, 90 BPM\n[Lyrics]\n[Verse]\nLa la";
        assert_eq!(checked(song, "full").unwrap(), song);
        assert_eq!(checked(&format!("\n {song}"), "off").unwrap(), song);
        // A song may have no words.
        assert!(checked("[Tags]\npiano\n[Lyrics]", "melody").is_ok());
        let scored = format!("{song}\n[ABC]\nX:1\nK:C\nCDEF");
        assert_eq!(checked(&scored, "full").unwrap(), scored);
        assert!(checked(&scored, "off").is_err());
        assert!(checked(&format!("{song}\n[ABC]\n \n"), "full").is_err());
        for wrong in ["Hello there.", "[Tags]\npop", "[Lyrics]\nLa\n[Tags]\npop"] {
            assert!(checked(wrong, "full").is_err(), "{wrong}");
        }
    }
}
