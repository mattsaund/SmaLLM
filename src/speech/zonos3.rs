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

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{Codes, Options, Reporter, Spoken};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::synth::Mect;
use crate::media::synth::zonos3::{self as synth, Decoder, Draw, PREFILL, Rows, SAMPLES_PER_FRAME};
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

/// Where the buckets of loudness end, in LUFS, and those of the speaking
/// rate, in bytes of text a second, as the model's `params.json` has them. A
/// value's bucket is the number of these that are not above it.
const LOUDNESS: [f32; 9] = [
    -29.778, -26.947, -25.047, -23.3, -21.743, -20.386, -19.186, -17.851, -15.967,
];
const RATES: [f32; 29] = [
    6.546, 8.182, 9.273, 10.31, 11.054, 11.667, 12.193, 12.656, 13.083, 13.476, 13.846, 14.196,
    14.53, 14.887, 15.193, 15.517, 15.865, 16.208, 16.579, 16.972, 17.411, 17.898, 18.434, 19.069,
    19.818, 20.816, 22.286, 24.722, 29.25,
];

/// The speaking rate that counts as a speed of 1, the middle of the buckets.
const TYPICAL_RATE: f32 = 15.0;

/// The frames that are made into sound at a time where it is heard as it
/// comes, half a second.
const STREAM_FRAMES: usize = 8;

/// Who speaks.
#[derive(Clone)]
enum Speaker {
    /// No one: the model picks a voice.
    Anyone,
    /// A voice of the file.
    Voice(String),
    /// The speaker of a clip: the row its encoder made of it.
    Row(Vec<f32>),
}

/// ZONOS3's language model and its synthesizer.
#[derive(Clone)]
pub(super) struct Zonos3 {
    synth: Arc<synth::Zonos3>,
    conditions: [u32; 3],
    speaker: Speaker,
    /// The language model's "tts" template, where its file has one.
    template: Option<Arc<TtsTemplate>>,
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
            *token = condition(model, name)?;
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
            synth: Arc::new(synth),
            conditions,
            speaker,
            template: TtsTemplate::of(model.gguf(), &bos, &eos)?.map(Arc::new),
            language: String::new(),
        })
    }

    /// Reads the text in `language` from now on, a code such as `en`, `fr`
    /// or `pt_br` (the region does not matter), as the template takes it.
    pub(super) fn set_language(&mut self, language: &str) {
        self.language = language.to_string();
    }

    /// Speaks from now on at `speed` times a typical pace, or as fast as the
    /// model likes for 1. The model was trained with the pace of each text in
    /// 30 buckets, and is told the one that is meant.
    pub(super) fn set_speed(&mut self, model: &Model, speed: f32) -> Result<()> {
        let name = match speed == 1.0 {
            true => CONDITIONS[2].to_string(),
            false => format!("<|speaking_rate_{}|>", bucket(&RATES, speed * TYPICAL_RATE)),
        };
        self.conditions[2] = condition(model, &name)?;
        Ok(())
    }

    /// Speaks from now on `loudness` LUFS loud, or as loud as the model likes
    /// for 0.
    pub(super) fn set_loudness(&mut self, model: &Model, loudness: f32) -> Result<()> {
        let name = match loudness == 0.0 {
            true => CONDITIONS[0].to_string(),
            false => format!("<|loudness_{}|>", bucket(&LOUDNESS, loudness)),
        };
        self.conditions[0] = condition(model, &name)?;
        Ok(())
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
            ..Options::default()
        }
    }

    /// The samples of speech for each frame.
    pub(super) fn samples_per_token(&self) -> usize {
        SAMPLES_PER_FRAME
    }

    /// The voices of the file, the default one first.
    pub(super) fn voices(&self) -> Vec<String> {
        self.synth
            .voices()
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    /// Speaks from now on in the file's voice `name`, in any case.
    pub(super) fn set_voice(&mut self, name: &str) -> Result<()> {
        let voices = self.voices();
        let found = voices.iter().find(|voice| voice.eq_ignore_ascii_case(name));
        let Some(found) = found else {
            return Err(Error::invalid(format!(
                "this model has no voice '{name}': it has {}",
                voices.join(", ")
            )));
        };
        self.speaker = Speaker::Voice(found.clone());
        Ok(())
    }

    /// Speaks from now on in the voice of `sound`, a recording of it, of
    /// whose first minute the speaker encoder of the file makes a row: the
    /// model's "embedding" mode of speakers.
    pub(super) fn clone_voice(&mut self, projector: &Projector, sound: &Sound) -> Result<()> {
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
        self.speaker = Speaker::Row(mect.speaker(projector, &sound.samples, sound.rate)?);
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
    /// reads it, its control tokens read as text. A `raw` text goes there as
    /// it is.
    fn prompt(&self, model: &Model, text: &str, raw: bool) -> Result<Vec<u32>> {
        let text = text.trim();
        if text.is_empty() {
            return Err(Error::invalid("there is nothing to say"));
        }
        let voice = match &self.speaker {
            Speaker::Voice(name) => name.as_str(),
            Speaker::Anyone | Speaker::Row(_) => "",
        };
        let written = match &self.template {
            Some(template) if !raw => {
                let rendered = template.render(text, &self.language, voice, None)?;
                rendered.as_str().to_string()
            }
            _ => text.to_string(),
        };
        let mut prompt = self.conditions.to_vec();
        prompt.extend(model.tokenizer().encode(&written, true, false));
        Ok(prompt)
    }

    /// Speaks `text` in `session`, which it clears first: the prompt starts
    /// with rows of floats, which a session cannot tell apart to keep.
    /// `report` is told how many frames there are after each, and says when
    /// to stop.
    pub(super) fn speak(
        &self,
        session: &mut Session,
        projector: &Projector,
        text: &str,
        options: &Options,
        report: &mut Reporter<'_>,
    ) -> Result<Spoken> {
        let model = std::sync::Arc::clone(session.model());
        let tokens = self.prompt(&model, text, options.raw)?;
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
        let mut sound = Sounding::new(&self.synth);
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
            if options.stream && rows.known() >= sound.frames + STREAM_FRAMES {
                sound.add(&self.synth, projector, &rows)?;
            }
            if !report.tell(frames, &sound.samples) {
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
        let generate_time = start.elapsed().saturating_sub(sound.time);

        sound.add(&self.synth, projector, &rows)?;
        sound.end(&self.synth);
        Ok(Spoken {
            samples: sound.samples,
            rate: self.synth.rate(),
            channels: 1,
            score: None,
            written: Codes {
                codes: rows.written().iter().flatten().copied().collect(),
                prompt_tokens: prompt_len,
                reused_tokens: 0,
                generated_tokens: rows.written().len(),
                prompt_time,
                generate_time,
                finish,
            },
            wave_time: sound.time,
        })
    }
}

/// The token `name` of `model`, one of the conditions.
fn condition(model: &Model, name: &str) -> Result<u32> {
    let found = model.tokenizer().find(name.as_bytes());
    found.ok_or_else(|| {
        Error::invalid(format!(
            "this model has no {name} token: ZONOS3's synthesizer needs ZONOS3's model"
        ))
    })
}

/// The bucket of `value`: how many of `edges`, which rise, are not above it.
fn bucket(edges: &[f32], value: f32) -> usize {
    edges.partition_point(|&edge| edge <= value)
}

/// The sound of a speech as it grows.
struct Sounding {
    decoder: Decoder,
    /// The frames that are decoded, the silence's with them.
    frames: usize,
    /// The samples of the silence that are still to come. It was context, and
    /// its sound goes.
    silent: usize,
    samples: Vec<f32>,
    /// What it took.
    time: Duration,
}

impl Sounding {
    fn new(synth: &synth::Zonos3) -> Sounding {
        Sounding {
            decoder: synth.decoder(),
            frames: 0,
            silent: PREFILL * SAMPLES_PER_FRAME,
            samples: Vec::new(),
            time: Duration::ZERO,
        }
    }

    /// Decodes the frames of `rows` that are known whole and were not yet.
    fn add(&mut self, synth: &synth::Zonos3, projector: &Projector, rows: &Rows) -> Result<()> {
        let start = Instant::now();
        let codes = rows.frames_from(self.frames);
        let mut made = Vec::new();
        self.decoder.push(synth, projector, &codes, &mut made)?;
        self.frames = rows.known().max(self.frames);
        self.keep(made);
        self.time += start.elapsed();
        Ok(())
    }

    /// Takes the rest of the sound out of the decoder.
    fn end(&mut self, synth: &synth::Zonos3) {
        let start = Instant::now();
        let mut made = Vec::new();
        self.decoder.finish(synth, &mut made);
        self.keep(made);
        self.time += start.elapsed();
    }

    /// Adds the samples of `made` that are not the silence's.
    fn keep(&mut self, mut made: Vec<f32>) {
        let silent = self.silent.min(made.len());
        self.silent -= silent;
        made.drain(..silent);
        put_out(&mut made);
        self.samples.extend(made);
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
    fn paces_and_loudness_have_buckets() {
        // An edge is in the bucket above it, as `std::upper_bound` has it.
        for (value, expected) in [
            (-40.0, 0),
            (-29.778, 1),
            (-23.0, 4),
            (-15.967, 9),
            (-3.0, 9),
        ] {
            assert_eq!(bucket(&LOUDNESS, value), expected, "{value} LUFS");
        }
        for (speed, expected) in [(0.1, 0), (0.75, 5), (1.25, 23), (3.0, 29)] {
            assert_eq!(bucket(&RATES, speed * TYPICAL_RATE), expected, "{speed}");
        }
        assert!(LOUDNESS.is_sorted() && RATES.is_sorted());
    }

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
