//! MiniMax Music 3 writes songs. Its language model writes a frame for each
//! 40 ms, and its synthesizer makes stereo sound at 44.1 kHz of the frames
//! (`media/synth/music3.rs`).
//!
//! The text has the two headings of YuE2's songs:
//!
//! ```text
//! [Tags]
//! A slow acoustic ballad with a warm male voice, fingerpicked guitar, 72 BPM
//! [Lyrics]
//! [verse]
//! Morning light on the kitchen floor
//! ```
//!
//! The style may be long and detailed. Marks such as `[chorus]` and
//! `[instrumental]` stand on lines of their own among the words. The "tts"
//! template of the model's file cleans both up as MiniMax's code does, and
//! writes the prompt.
//!
//! Two sessions write the song. One reads the prompt, and the other the same
//! one with each token between its marks replaced by one that says nothing.
//! From then on they read the same frames. The scores of the first code of a
//! frame move away from what the second session says, and the synthesizer's
//! decoder picks the frame's other codes in the same way.
//!
//! The song is made window by window while it is written, as soon as a window
//! has all of its frames. So the frames of a long song need not be kept, and
//! the random numbers are used in the order of llama.cpp's loop
//! (`music3_gen_audio_pipeline`). The model ends the song by itself. MiniMax's
//! code stops it after a minute unless it is told otherwise, and after six at
//! the latest. This stops it there alone, as llama.cpp does.

use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::prompt::{TtsTemplate, song_parts};
use super::{Codes, Options, Reporter, Spoken};
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::Projector;
use crate::media::synth::music3::{GUIDANCE, HOP, Music3Song, STEPS, WINDOW};
use crate::media::synth::{self, CodeSampling, Mt19937, Nucleus, uniform_f64};
use crate::model::{Input, Model, Session};
use crate::sampler::SamplerConfig;

/// The most tokens of a prompt and the most frames of a song, six minutes
/// (`_MAX_PROMPT_TOKENS` and `_MAX_AUDIO_FRAMES` in `encoders.py`).
const MOST_PROMPT: usize = 5000;
const MOST_FRAMES: usize = 9000;

/// The best codes that the next one is drawn from.
const BEST: usize = 50;

/// MiniMax Music 3's language model and its synthesizer.
#[derive(Clone)]
pub(super) struct Music3 {
    synth: Arc<synth::Music3>,
    template: Arc<TtsTemplate>,
    /// The first token of the prompt and its last, and the one that says
    /// nothing.
    start: u32,
    audio: u32,
    nothing: u32,
    /// The end of the song, and the token of the first code.
    end: u32,
    code: u32,
}

/// The session that writes a song, the one that guides it unless it is not
/// guided, and the final hidden state of each after the last row.
struct Writer<'a> {
    session: &'a mut Session,
    guide: Option<Session>,
    states: Vec<f32>,
}

impl Writer<'_> {
    /// Reads the row of a frame.
    fn read(&mut self, row: &[f32]) -> Result<()> {
        let width = row.len();
        let states = &mut self.states;
        let input = Input::Embeddings(row);
        let mut keep = |which: usize, state: &[f32]| {
            states[which * width..(which + 1) * width].copy_from_slice(state);
        };
        match &mut self.guide {
            None => self.session.eval_hidden(input, |_, state| keep(0, state)),
            Some(guide) => self
                .session
                .eval_hidden_pair(guide, input, |which, _, state| keep(which, state)),
        }
    }
}

impl Music3 {
    /// The loop for `model`, which must be the language model that `synth`
    /// was made for: its vocabulary has the codes and the marks of the
    /// prompt.
    pub(super) fn new(model: &Model, synth: Box<synth::Music3>) -> Result<Music3> {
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
                    "this model has no {name} token: MiniMax Music 3's synthesizer needs its model"
                ))
            })
        };
        let code = find("<|audio_code_0|>")?;
        let codes = synth.first_codes() as u32;
        if find(&format!("<|audio_code_{}|>", codes - 1))? != code + codes - 1 {
            return Err(Error::format("the tokens of the codes are not in order"));
        }
        let text = |token: Option<u32>| {
            let text = token.map(|token| tokenizer.token_text(token));
            String::from_utf8_lossy(text.unwrap_or_default()).into_owned()
        };
        let (bos, eos) = (text(tokenizer.bos()), text(tokenizer.eos()));
        let template = TtsTemplate::of(model.gguf(), &bos, &eos)?
            .ok_or_else(|| Error::invalid("this model has no \"tts\" template for its prompt"))?;
        Ok(Music3 {
            template: Arc::new(template),
            start: find("<|im_start|>")?,
            audio: find("<|audio_start|>")?,
            nothing: find("<|audio_cfg|>")?,
            end: find("<|audio_end|>")?,
            code,
            synth: synth.into(),
        })
    }

    /// How the codes are drawn, as MiniMax's code has it, and the most
    /// frames.
    pub(super) fn options() -> Options {
        Options {
            sampler: SamplerConfig {
                temperature: 1.0,
                top_k: BEST,
                top_p: 1.0,
                ..SamplerConfig::default()
            },
            max_tokens: 0,
            ..Options::default()
        }
    }

    /// The samples of each frame, in each channel.
    pub(super) fn samples_per_token(&self) -> usize {
        self.synth.samples_per_frame()
    }

    /// The tokens of the prompt for `text`, or of the prompt it is when it is
    /// `raw`.
    fn prompt(&self, model: &Model, text: &str, raw: bool) -> Result<Vec<u32>> {
        if raw {
            return self.checked(model.tokenizer().encode(text, false, true));
        }
        let text = text.replace("\r\n", "\n");
        let text = text.trim_start();
        let (style, words) = song_parts(text)?;
        // MiniMax's code refuses these too, since the model was never made
        // for them.
        if style.trim().is_empty() || words.trim().is_empty() {
            return Err(Error::invalid(
                "a song for MiniMax Music 3 has a style and words: one without a voice has the \
                 line [instrumental] for its words",
            ));
        }
        let rendered = self.template.render(text, "", "", None)?;
        // MiniMax's code reads every mark in the prompt as one, those in the
        // text too. Here the marks are the template's alone.
        let parts: Vec<(&str, bool)> = rendered
            .pieces()
            .into_iter()
            .map(|(piece, outside)| (piece, !outside))
            .collect();
        self.checked(model.tokenizer().encode_parts(&parts, false))
    }

    /// `prompt`, which must have the form of a song's.
    fn checked(&self, prompt: Vec<u32>) -> Result<Vec<u32>> {
        if prompt.len() < 3 || prompt[0] != self.start || prompt.last() != Some(&self.audio) {
            return Err(Error::format(
                "the model's \"tts\" template makes no prompt for a song",
            ));
        }
        if prompt.len() > MOST_PROMPT {
            return Err(Error::invalid(format!(
                "the style and the words of the song are {} tokens, and the model reads up to \
                 {MOST_PROMPT}",
                prompt.len()
            )));
        }
        Ok(prompt)
    }

    /// Writes and sings `text` in `session`, which goes on from what it holds
    /// of the prompt. `report` is told how many frames there are after each
    /// one and each step of the synthesizer, and says when to stop. It hears
    /// the song a window at a time.
    /// `options.max_tokens` is the most frames, 9,000 for zero.
    pub(super) fn speak(
        &self,
        session: &mut Session,
        projector: &Projector,
        text: &str,
        options: &Options,
        report: &mut Reporter<'_>,
    ) -> Result<Spoken> {
        let model = Arc::clone(session.model());
        let prompt = self.prompt(&model, text, options.raw)?;
        let n_ctx = session.n_ctx();
        // A song has two frames at least, the first of which is not sung.
        if prompt.len() + 2 > n_ctx {
            return Err(Error::ContextFull {
                n_ctx,
                needed: prompt.len() + 2,
            });
        }
        let start = Instant::now();
        let same = session.tokens().iter().zip(&prompt);
        let same = same.take_while(|(held, token)| held == token).count();
        session.truncate(same.min(prompt.len() - 1));
        let reused = session.tokens().len();
        session.start_prompt();
        let mut states = Vec::new();
        let mut read = |session: &mut Session, tokens: &[u32]| {
            session.eval_hidden(Input::Tokens(tokens), |index, state| {
                if index + 1 == tokens.len() {
                    states.extend_from_slice(state);
                }
            })
        };
        read(session, &prompt[reused..])?;
        let guidance = match options.guidance {
            0.0 => GUIDANCE,
            guidance => guidance,
        };
        let mut guide = None;
        if guidance != 1.0 {
            // The prompt that says nothing keeps the marks at its ends.
            let mut bare = vec![self.nothing; prompt.len()];
            bare[0] = prompt[0];
            bare[prompt.len() - 2..].copy_from_slice(&prompt[prompt.len() - 2..]);
            read(guide.insert(session.sibling()), &bare)?;
        }
        session.start_answer();
        let prompt_time = start.elapsed();

        let start = Instant::now();
        let mut wave_time = Duration::ZERO;
        let mut writer = Writer {
            session,
            guide,
            states,
        };
        let seed = options.sampler.seed as u32;
        let mut rng = Mt19937::new(seed);
        let mut song = Music3Song::new(seed);
        let sampling = CodeSampling {
            temperature: options.sampler.temperature,
            top_k: options.sampler.top_k,
            top_p: options.sampler.top_p,
            nucleus: Nucleus::Tempered,
        };
        let most = match options.max_tokens {
            0 => MOST_FRAMES,
            most => most,
        };
        let steps = match options.steps {
            0 => STEPS,
            steps => steps,
        };
        // The end of the song and the codes, whose scores follow it.
        let codes = self.synth.first_codes() as u32;
        let ranges: [Range<u32>; 2] = [self.end..self.end + 1, self.code..self.code + codes];
        // The conditions of the frames that the next windows read, from the
        // first of the next one on.
        let mut waiting: Vec<f32> = Vec::new();
        let width = model.config().n_embd;
        let (mut written, mut frames) = (Vec::new(), 0);
        let mut samples = Vec::new();
        let mut opening = true;
        let mut finish = loop {
            let mut scores = writer.session.logits_among(&writer.states, &ranges)?;
            let mut guided = None;
            if writer.guide.is_some() {
                guided = Some((scores.split_off(scores.len() / 2), guidance));
            }
            let guided = guided.as_ref().map(|(plain, by)| (&plain[..], *by));
            let place = draw(&scores, guided, &sampling, &mut rng);
            if place == 0 {
                break Finish::End;
            }
            let code = place as u32 - 1;
            let how = (&sampling, guidance);
            let frame = self
                .synth
                .frame(projector, &writer.states, code, how, &mut song)?;
            // The first frame only leads the models past the mark before it.
            if !std::mem::take(&mut opening) {
                written.extend_from_slice(&frame.codes);
                waiting.extend_from_slice(&frame.condition);
                frames += 1;
                if frames >= most {
                    break Finish::Length;
                }
            }
            if writer.session.tokens().len() >= n_ctx {
                break Finish::Context;
            }
            writer.read(&frame.row)?;
            if !report.tell(frames, &samples) {
                break Finish::Canceled;
            }
            // A window has its sound once there is a frame after it.
            if frames > song.next() + WINDOW {
                let start = Instant::now();
                let rows = &waiting[..WINDOW * width];
                let mut on_step = |_| report.tell(frames, &samples);
                let made =
                    self.synth
                        .window(projector, rows, &mut song, steps, false, &mut on_step)?;
                wave_time += start.elapsed();
                match made {
                    Some(made) => samples.extend(made),
                    None => break Finish::Canceled,
                }
                waiting.drain(..HOP * width);
            }
        };
        let generate_time = start.elapsed().saturating_sub(wave_time);

        let start = Instant::now();
        // The windows of the frames that are left. The last one ends with
        // the song, and leaves no more than the start of another.
        let mut last = frames == 0;
        while finish != Finish::Canceled && !last {
            last = song.next() + 2 * HOP >= frames;
            let rows = &waiting[..waiting.len().min(WINDOW * width)];
            let mut on_step = |_| report.tell(frames, &samples);
            let made = self
                .synth
                .window(projector, rows, &mut song, steps, last, &mut on_step)?;
            match made {
                Some(made) => samples.extend(made),
                None => finish = Finish::Canceled,
            }
            waiting.drain(..waiting.len().min(HOP * width));
        }
        if finish == Finish::Canceled {
            samples.clear();
        }
        writer.session.rest();
        wave_time += start.elapsed();
        Ok(Spoken {
            samples,
            rate: self.synth.rate(),
            channels: self.synth.channels(),
            score: None,
            written: Codes {
                codes: written,
                prompt_tokens: prompt.len(),
                reused_tokens: reused,
                generated_tokens: frames,
                prompt_time,
                generate_time,
                finish,
            },
            wave_time,
        })
    }
}

/// Draws the end of the song, 0, or the next first code and one more, by
/// their `scores` after the prompt. `guided` has the scores after the prompt
/// that says nothing, and how far to move away from them. Only the best of
/// the first scores count, and what is drawn among them is by the moved ones
/// (`encoders.py`). Those that tie with the last of the best stay.
fn draw(
    scores: &[f32],
    guided: Option<(&[f32], f32)>,
    sampling: &CodeSampling,
    rng: &mut Mt19937,
) -> usize {
    let best = match sampling.top_k {
        0 => scores.len(),
        best => best.min(scores.len()),
    };
    let mut order = scores.to_vec();
    let (_, least, _) = order.select_nth_unstable_by(best - 1, |a, b| b.total_cmp(a));
    let least = *least;
    let moved = |place: usize, score: f32| match guided {
        Some((plain, by)) => plain[place] + (score - plain[place]) * by,
        None => score,
    };
    let mut kept: Vec<(f32, usize)> = scores
        .iter()
        .enumerate()
        .filter(|(_, score)| **score >= least)
        .map(|(place, &score)| (moved(place, score), place))
        .collect();
    // The best first, and the later one of two that tie.
    kept.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
    let (top, first) = kept[0];
    if sampling.temperature <= 0.0 {
        return first;
    }
    let least = kept[best.min(kept.len()) - 1].0;
    kept.retain(|(score, _)| *score >= least);
    let mut weights: Vec<f64> = kept
        .iter()
        .map(|(score, _)| (f64::from(score - top) / f64::from(sampling.temperature)).exp())
        .collect();
    if sampling.top_p < 1.0 {
        // The fewest that are as likely together as top-p asks.
        let enough = f64::from(sampling.top_p) * weights.iter().sum::<f64>();
        let mut before = 0.0;
        weights.retain(|weight| {
            let stays = before < enough;
            before += weight;
            stays
        });
    }
    let mut left = uniform_f64(rng, 0.0, weights.iter().sum());
    for (&(_, place), &weight) in kept.iter().zip(&weights) {
        left -= weight;
        if left <= 0.0 {
            return place;
        }
    }
    kept[weights.len().max(1) - 1].1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How likely each place is, from MiniMax's code (`encoders.py`): the
    /// scores below the best `top_k` are left out before the guidance, and
    /// once more after it, and those as good as the last of the best stay.
    /// `top_p` is llama.cpp's addition.
    fn likely(scores: &[f32], guided: Option<(&[f32], f32)>, sampling: &CodeSampling) -> Vec<f64> {
        let cut = |scores: &mut [f64]| {
            let mut order = scores.to_vec();
            order.sort_by(|a, b| b.total_cmp(a));
            let least = order[sampling.top_k.min(order.len()) - 1];
            for score in scores.iter_mut().filter(|score| **score < least) {
                *score = f64::NEG_INFINITY;
            }
        };
        let mut moved: Vec<f64> = scores.iter().map(|&score| f64::from(score)).collect();
        cut(&mut moved);
        if let Some((plain, by)) = guided {
            for (score, &plain) in moved.iter_mut().zip(plain) {
                let plain = f64::from(plain);
                *score = plain + (*score - plain) * f64::from(by);
            }
        }
        cut(&mut moved);
        let temperature = f64::from(sampling.temperature);
        let weights = moved.iter().map(|score| (score / temperature).exp());
        let mut weights: Vec<f64> = weights.collect();
        let mut order: Vec<usize> = (0..weights.len()).collect();
        order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]));
        let enough = f64::from(sampling.top_p) * weights.iter().sum::<f64>();
        let mut before = 0.0;
        for place in order {
            if before >= enough {
                weights[place] = 0.0;
            }
            before += weights[place];
        }
        let sum: f64 = weights.iter().sum();
        weights.iter().map(|weight| weight / sum).collect()
    }

    fn sampling(temperature: f32, top_k: usize, top_p: f32) -> CodeSampling {
        CodeSampling {
            temperature,
            top_k,
            top_p,
            nucleus: Nucleus::Tempered,
        }
    }

    #[test]
    fn codes_are_drawn_as_likely_as_minimax_has_them() {
        // Two of them tie for the fourth best place.
        let scores = [1.0, 2.0, -1.0, 1.5, 0.5, 1.0, 1.8, -3.0];
        let plain = [0.5, 2.1, -2.0, 0.2, 0.5, 1.2, 1.7, 3.0];
        for guided in [None, Some((&plain[..], 1.5)), Some((&plain[..], 0.5))] {
            for sampling in [
                sampling(1.0, 4, 1.0),
                sampling(0.7, 3, 1.0),
                sampling(1.3, 8, 0.8),
            ] {
                let want = likely(&scores, guided, &sampling);
                let mut rng = Mt19937::new(11);
                let draws = 20_000;
                let mut counts = [0usize; 8];
                for _ in 0..draws {
                    counts[draw(&scores, guided, &sampling, &mut rng)] += 1;
                }
                for (count, want) in counts.iter().zip(&want) {
                    let got = *count as f64 / f64::from(draws);
                    assert!((got - want).abs() < 0.015, "{got} for {want}");
                    assert!(*want > 0.0 || *count == 0);
                }
            }
        }
    }

    #[test]
    fn the_best_code_needs_no_draw() {
        let scores = [1.0, 2.0, 1.5, 1.9];
        let plain = [0.0, 2.0, -3.0, 1.8];
        let untouched = Mt19937::new(1);
        let mut rng = untouched.clone();
        let greedy = sampling(0.0, 50, 1.0);
        assert_eq!(draw(&scores, None, &greedy, &mut rng), 1);
        // Moved away from the plain ones, the third is the best, unless it is
        // not among the best before.
        let guided = Some((&plain[..], 1.5));
        assert_eq!(draw(&scores, guided, &greedy, &mut rng), 2);
        assert_eq!(draw(&scores, guided, &sampling(0.0, 2, 1.0), &mut rng), 1);
        // No random number was taken.
        let (mut rng, mut untouched) = (rng, untouched);
        let next = |rng: &mut Mt19937| uniform_f64(rng, 0.0, 1.0);
        assert_eq!(next(&mut rng), next(&mut untouched));
        // Zero best ones stand for all of them.
        let all = sampling(1.0, 0, 1.0);
        let mut seen = [false; 4];
        (0..200).for_each(|_| seen[draw(&scores, None, &all, &mut rng)] = true);
        assert_eq!(seen, [true; 4]);
    }
}
