//! ZONOS3: a language model of gated delta nets, attention and experts
//! writes speech a frame at a time, ten codes a frame, 15 frames a second,
//! and its synthesizer makes a wave of them (`media/synth/zonos3.rs`).
//!
//! The prompt is the rows of a voice, the three condition tokens (loudness,
//! the highest frequency and the speaking rate, each left unknown), the
//! text between the start and end tokens, and three rows of the codec's
//! silence. After each row, ten heads read the codes of a frame off the
//! language model's hidden state, and the model reads the frame's row next.
//!
//! The codebooks are delayed: row `r` holds codebook `c` of frame `r - c`.
//! So a row holds the first codebook of a new frame and the later ones of
//! the frames before, and a frame is known whole nine rows after its first.
//! Codebooks whose stream has not started yet, in the first rows, are
//! padding. When a row holds the end of the speech in any codebook, ten
//! more rows finish the frames before it, and the frames whose codes are
//! all known, before the end, are the speech. The codec decodes them after
//! the silence's, whose sound it needs as context and which is dropped.
//!
//! Each code is drawn as ZONOS3's own sampler draws it: the padding is
//! never drawn, the codes of the first six codebooks seen in the last 96
//! rows are penalized by 2.4, and one is drawn at a temperature of 0.75 from
//! the 80 most likely whose probabilities before them add up to no more
//! than 0.69. The wave is made 3 dB quieter, and samples above -1 dBFS
//! bend smoothly toward full scale, as ZONOS3's servers put it out.
//!
//! The text goes through the model's "tts" template first, as llama-tts
//! renders it, which writes numbers, money, times and dates as words in
//! the language it is told (English when it is told none) of English,
//! French, German, Spanish, Italian, Portuguese, Japanese and Chinese.
//! ZONOS3's own code normalizes text with NeMo, which also covers units,
//! abbreviations and Korean: give those as words.
//!
//! This is llama.cpp's loop (`zonos3_gen_audio_pipeline` in
//! `tools/mtmd/mtmd-helper-gen.cpp`), which draws from a `std::mt19937`
//! seeded by the request, and ZONOS3's own (Zyphra/ZONOS3-Mini).

use std::time::Instant;

use super::{Codes, Options, Spoken};
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::synth::Mect;
use crate::media::synth::zonos3::{self as synth, Draw, PREFILL, Rows, SAMPLES_PER_FRAME};
use crate::media::{Kind, Projector};
use crate::model::{Input, Model, Session};
use crate::sampler::SamplerConfig;
use crate::speech::TtsTemplate;

/// The most frames of one speech, as ZONOS3's servers allow: 133 seconds.
const MOST_FRAMES: usize = 2000;

/// The wave's gain, 3 dB of headroom (the float of llama.cpp's
/// `0.70794578f`), and the knee of its limiter, -1 dBFS.
const GAIN: f32 = 0.707_945_76;
const KNEE_DB: f32 = -1.0;

/// The condition tokens of the prompt, each bucket left unknown.
const CONDITIONS: [&str; 3] = ["<|loudness_unk|>", "<|fmax_unk|>", "<|speaking_rate_unk|>"];

/// Who speaks.
pub(super) enum Speaker {
    /// No one: the model picks a voice.
    Anyone,
    /// A voice of the file.
    Voice(String),
    /// The speaker of a clip: the row its encoder made of it.
    Row(Vec<f32>),
}

/// ZONOS3's language model and its synthesizer.
pub(super) struct Zonos3 {
    synth: synth::Zonos3,
    conditions: [u32; 3],
    speaker: Speaker,
    /// The language model's "tts" template, where its file has one.
    template: Option<TtsTemplate>,
    /// The language the template reads the text in: empty for English.
    language: String,
}

impl Zonos3 {
    /// ZONOS3's loop for `model`, which must be ZONOS3's language model: its
    /// states are as wide as the heads read, and its vocabulary has the
    /// condition tokens. It speaks with the file's default voice, if it has
    /// voices.
    pub(super) fn new(model: &Model, synth: synth::Zonos3) -> Result<Zonos3> {
        let width = model.config().n_embd;
        if synth.width() != width {
            return Err(Error::invalid(format!(
                "this synthesizer reads states {} wide, and the model's are {width}: they are \
                 not made for each other",
                synth.width()
            )));
        }
        let tokenizer = model.tokenizer();
        let mut conditions = [0; 3];
        for (token, name) in conditions.iter_mut().zip(CONDITIONS) {
            *token = tokenizer.find(name.as_bytes()).ok_or_else(|| {
                Error::invalid(format!(
                    "this model has no {name} token: ZONOS3's synthesizer needs ZONOS3's model"
                ))
            })?;
        }
        let speaker = match synth.voices().first() {
            Some(name) => Speaker::Voice(name.to_string()),
            None => Speaker::Anyone,
        };
        let text_of = |token: Option<u32>| {
            let text = token.map(|token| tokenizer.token_text(token));
            String::from_utf8_lossy(text.unwrap_or_default()).into_owned()
        };
        let (bos, eos) = (text_of(tokenizer.bos()), text_of(tokenizer.eos()));
        Ok(Zonos3 {
            synth,
            conditions,
            speaker,
            template: TtsTemplate::of(model.gguf(), &bos, &eos)?,
            language: String::new(),
        })
    }

    /// Reads the text in `language` from now on, a code such as `en`, `fr`
    /// or `pt_br` (the region does not matter), as the template takes it.
    pub(super) fn set_language(&mut self, language: &str) {
        self.language = language.to_string();
    }

    /// How ZONOS3's own code draws the codes, as its registry of settings
    /// has them, and the most frames it writes.
    pub(super) fn options() -> Options {
        Options {
            sampler: SamplerConfig {
                temperature: 0.75,
                top_k: 80,
                top_p: 0.69,
                min_p: 0.0,
                repeat_penalty: 2.4,
                repeat_last_n: 96,
                ..SamplerConfig::default()
            },
            max_tokens: MOST_FRAMES,
            guide: false,
        }
    }

    /// The samples of speech for each frame.
    pub(super) fn samples_per_token(&self) -> usize {
        SAMPLES_PER_FRAME
    }

    /// The voices of the file, the default one first.
    pub(super) fn voices(&self) -> Vec<&str> {
        self.synth.voices()
    }

    /// Speaks as `speaker` from now on. A voice must be the file's.
    pub(super) fn set_speaker(&mut self, speaker: Speaker) -> Result<()> {
        if let Speaker::Voice(name) = &speaker {
            let found = self
                .voices()
                .into_iter()
                .find(|voice| voice.eq_ignore_ascii_case(name));
            let Some(found) = found else {
                return Err(Error::invalid(format!(
                    "this file has no voice {name}, only {}",
                    self.voices().join(", ")
                )));
            };
            self.speaker = Speaker::Voice(found.to_string());
            return Ok(());
        }
        self.speaker = speaker;
        Ok(())
    }

    /// Speaks from now on with the voice of `samples`, a clip of one
    /// channel at `rate` samples a second, which the speaker encoder of the
    /// file makes a row of: the model's "embedding" mode of speakers.
    pub(super) fn clone_voice(
        &mut self,
        projector: &Projector,
        samples: &[f32],
        rate: u32,
    ) -> Result<()> {
        let encoder = projector.settings(Kind::Sound);
        if encoder.map(|settings| settings.projector.as_str()) != Some("zonos3_spkenc") {
            return Err(Error::invalid(
                "this file has no encoder of speakers to clone a voice with",
            ));
        }
        let mect = Mect::bind(projector)?;
        if mect.width() != self.synth.width() {
            return Err(Error::format(
                "the speaker encoder's rows are not as wide as the model's",
            ));
        }
        self.speaker = Speaker::Row(mect.speaker(projector, samples, rate)?);
        Ok(())
    }

    /// The rows of the prompt that come before its tokens: the voice's, or
    /// the speaker's row.
    fn speaker_rows(&self, projector: &Projector) -> Result<Vec<f32>> {
        match &self.speaker {
            Speaker::Anyone => Ok(Vec::new()),
            Speaker::Voice(name) => {
                let rows = self.synth.voice(projector, name)?;
                rows.ok_or_else(|| Error::invalid(format!("this file has no voice {name}")))
            }
            Speaker::Row(row) => Ok(row.clone()),
        }
    }

    /// The tokens of the prompt: the conditions, and between the start and
    /// end tokens what the "tts" template writes of the text, as llama.cpp
    /// reads it, its control tokens read as text.
    fn prompt(&self, model: &Model, text: &str) -> Result<Vec<u32>> {
        let text = text.trim();
        if text.is_empty() {
            return Err(Error::invalid("there is nothing to say"));
        }
        let voice = match &self.speaker {
            Speaker::Voice(name) => name.as_str(),
            Speaker::Anyone | Speaker::Row(_) => "",
        };
        let written = match &self.template {
            Some(template) => {
                let rendered = template.render(text, &self.language, voice, None)?;
                rendered.as_str().to_string()
            }
            None => text.to_string(),
        };
        let mut prompt = self.conditions.to_vec();
        prompt.extend(model.tokenizer().encode(&written, true, false));
        Ok(prompt)
    }

    /// Speaks `text` in `session`, which it clears first: the prompt starts
    /// with rows of floats, which a session cannot tell apart to keep.
    /// `on_token` is told how many frames there are after each, and
    /// returning false stops there.
    pub(super) fn speak(
        &self,
        session: &mut Session,
        projector: &Projector,
        text: &str,
        options: &Options,
        mut on_token: impl FnMut(usize) -> bool,
    ) -> Result<Spoken> {
        let model = std::sync::Arc::clone(session.model());
        let tokens = self.prompt(&model, text)?;
        let speaker = self.speaker_rows(projector)?;
        let width = self.synth.width();
        let sampler = &options.sampler;
        let mut rows = Rows::new(Draw::new(
            sampler.temperature,
            sampler.top_k,
            sampler.top_p,
            sampler.repeat_penalty,
            sampler.repeat_last_n,
            // The low 32 bits, as llama.cpp seeds its generator.
            sampler.seed as u32,
        ));
        let silence: Vec<f32> = rows
            .silence()
            .iter()
            .map(|row| self.synth.row(projector, row))
            .collect::<Result<Vec<_>>>()?
            .concat();
        let prompt_len = speaker.len() / width + tokens.len() + PREFILL;
        let n_ctx = session.n_ctx();
        if prompt_len >= n_ctx {
            return Err(Error::ContextFull {
                n_ctx,
                needed: prompt_len + 1,
            });
        }
        let start = Instant::now();
        session.clear();
        session.start_prompt();
        if !speaker.is_empty() {
            session.eval_hidden(Input::Embeddings(&speaker), |_, _| {})?;
        }
        session.eval_hidden(Input::Tokens(&tokens), |_, _| {})?;
        let mut state = vec![0.0; width];
        session.eval_hidden(Input::Embeddings(&silence), |index, row| {
            if index == PREFILL - 1 {
                state.copy_from_slice(row);
            }
        })?;
        session.start_answer();
        let prompt_time = start.elapsed();

        let start = Instant::now();
        let most = match options.max_tokens {
            0 => MOST_FRAMES,
            most => most,
        };
        let finish = loop {
            let logits = self.synth.logits(projector, &state)?;
            let (row, done) = rows.next(&logits);
            let frames = rows.written().len();
            if done {
                break Finish::End;
            }
            if frames >= most {
                break Finish::Length;
            }
            if !on_token(frames) {
                break Finish::Canceled;
            }
            if session.tokens().len() >= n_ctx {
                break Finish::Context;
            }
            let next = self.synth.row(projector, &row)?;
            session.eval_hidden(Input::Embeddings(&next), |_, row| {
                state.copy_from_slice(row)
            })?;
        };
        session.rest();
        let generate_time = start.elapsed();

        let start = Instant::now();
        let mut samples = self.synth.wave(projector, &rows.frames())?;
        // The silence was context: its sound goes.
        samples.drain(..(PREFILL * SAMPLES_PER_FRAME).min(samples.len()));
        put_out(&mut samples);
        Ok(Spoken {
            samples,
            rate: self.synth.rate(),
            channels: 1,
            written: Codes {
                codes: rows.written().iter().flatten().copied().collect(),
                prompt_tokens: prompt_len,
                reused_tokens: 0,
                generated_tokens: rows.written().len(),
                prompt_time,
                generate_time,
                finish,
            },
            wave_time: start.elapsed(),
        })
    }
}

/// The wave as ZONOS3's servers put it out: 3 dB quieter, and each sample
/// above the knee bent toward full scale, `k + (1 - k) tanh((|x| - k) / (1 -
/// k))`, which leaves the slope 1 at the knee.
fn put_out(samples: &mut [f32]) {
    let knee = 10f32.powf(KNEE_DB / 20.0);
    for sample in samples {
        let x = *sample * GAIN;
        let a = x.abs();
        *sample = match a <= knee {
            true => x,
            false => (knee + (1.0 - knee) * ((a - knee) / (1.0 - knee)).tanh()).copysign(x),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wave_goes_out_quieter_and_bent_under_full_scale() {
        let knee = 10f32.powf(KNEE_DB / 20.0);
        let mut samples = vec![0.5, -0.5, knee / GAIN, 1.5, -1.5, 3.0, f32::MAX];
        put_out(&mut samples);
        // Quiet samples are only made quieter, the knee stays where it is.
        assert_eq!(samples[0], 0.5 * GAIN);
        assert_eq!(samples[1], -0.5 * GAIN);
        assert!((samples[2] - knee).abs() < 1e-6);
        // Loud ones bend toward full scale, keeping their sign and order.
        assert!(samples[3] > knee && samples[3] < 1.0);
        assert_eq!(samples[4], -samples[3]);
        assert!(samples[5] > samples[3] && samples[5] <= 1.0);
        assert!(samples[6] <= 1.0);
        // The slope is 1 at the knee: just above it, a step stays a step.
        let mut near = [(knee + 1e-3) / GAIN, (knee + 2e-3) / GAIN];
        put_out(&mut near);
        assert!(((near[1] - near[0]) - 1e-3).abs() < 1e-5);
    }
}
