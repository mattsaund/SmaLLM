//! VoxCPM2: a MiniCPM4 of 1.5 billion parameters reads a text, and each of
//! its hidden states after it becomes a patch of the AudioVAE's latents,
//! 0.16 seconds of 48 kHz sound, through the synthesizer of its mmproj file
//! (`media/synth/voxcpm2.rs`). The patch, read by the synthesizer's local
//! encoder, is the next row the model reads. It writes no tokens.
//!
//! The prompt is the text and `<|audio_start|>`, after the rows of a voice
//! to clone between `<|audio_prompt_start|>` and `<|audio_prompt_end|>`
//! where there is one. A description of a voice in parentheses at the start
//! of the text, such as `(A calm male narrator)`, designs one. The model
//! stops when the synthesizer's stop head says so, after at least four
//! patches, or after six patches for each token of the text and ten more.
//!
//! This is VoxCPM2's own loop (`_generate` and `_inference` in
//! `voxcpm/model/voxcpm2.py`, and `VoxCPM.generate` in `voxcpm/core.py`),
//! as llama.cpp's `voxcpm2_gen_audio_pipeline` in
//! `tools/mtmd/mtmd-helper-gen.cpp` runs it. Neither runs its retry of bad
//! cases, which draws new noise when the sound runs as long as the limit.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{Codes, Options, Reporter, Spoken};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::Projector;
use crate::media::synth::VoxCpm2 as Synthesizer;
use crate::media::synth::voxcpm2::Flow;
use crate::model::{Input, Model, Session};
use crate::sampler::SamplerConfig;

/// The patches the stop head is not heeded for, as VoxCPM2's `min_len` of
/// 2 has it: it stops after the fourth patch at the earliest.
const LEAST_PATCHES: usize = 2;

/// The most patches for each token of the text, the ones after them, and
/// the most of all: VoxCPM2's `retry_badcase_ratio_threshold`, its ten more,
/// and `max_len` of `VoxCPM.generate`.
const PATCHES_PER_TOKEN: usize = 6;
const MORE_PATCHES: usize = 10;
const MOST_PATCHES: usize = 4096;

/// The patches that are made into sound at a time where it is heard as it
/// comes, a third of a second, as in llama.cpp.
const STREAM_PATCHES: usize = 2;

/// The rows its residual LM reads at most, VoxCPM2's `max_length`.
const RESIDUAL_ROWS: usize = 8192;

/// The rows of the prompt read at once.
const BATCH: usize = 64;

/// The rate of the sound of a voice to clone, which its encoder reads.
const VOICE_RATE: u32 = 16_000;

/// A part of the prompt: tokens, or rows of the voice to clone.
enum Part<'a> {
    Tokens(&'a [u32]),
    Rows(&'a [f32]),
}

impl Part<'_> {
    /// The rows it takes in the context, rows `width` wide.
    fn len(&self, width: usize) -> usize {
        match self {
            Part::Tokens(ids) => ids.len(),
            Part::Rows(rows) => rows.len() / width,
        }
    }
}

/// VoxCPM2's language model and its synthesizer.
#[derive(Clone)]
pub(super) struct VoxCpm2 {
    synth: Arc<Synthesizer>,
    /// The tokens of the prompt.
    audio_start: u32,
    voice_start: u32,
    voice_end: u32,
    /// Tokens of several CJK characters, and the tokens of each character.
    split: Arc<HashMap<u32, Vec<u32>>>,
    /// The rows of the voice to speak in, empty for a voice that the text
    /// describes or the model makes up.
    voice: Vec<f32>,
}

impl VoxCpm2 {
    /// VoxCPM2's loop for `model`, which must be its language model: its
    /// vocabulary has the tokens of the prompt, and its rows are as wide as
    /// the synthesizer's.
    pub(super) fn new(model: &Model, synth: Box<Synthesizer>) -> Result<VoxCpm2> {
        let width = model.config().n_embd;
        if synth.text_width() != width {
            return Err(Error::invalid(format!(
                "this synthesizer reads rows {} wide, and the model's are {width}: they are not \
                 made for each other",
                synth.text_width()
            )));
        }
        let tokenizer = model.tokenizer();
        let find = |name: &str| {
            tokenizer.find(name.as_bytes()).ok_or_else(|| {
                Error::invalid(format!(
                    "this model has no {name} token: VoxCPM2's synthesizer needs VoxCPM2's model"
                ))
            })
        };
        Ok(VoxCpm2 {
            audio_start: find("<|audio_start|>")?,
            voice_start: find("<|audio_prompt_start|>")?,
            voice_end: find("<|audio_prompt_end|>")?,
            split: Arc::new(cjk_splits(model)),
            synth: synth.into(),
            voice: Vec::new(),
        })
    }

    /// How VoxCPM2's code makes its sound: noise of a deviation of 1, which
    /// the temperature sets. It samples no tokens.
    pub(super) fn options() -> Options {
        Options {
            sampler: SamplerConfig {
                temperature: 1.0,
                ..SamplerConfig::default()
            },
            max_tokens: 0,
            ..Options::default()
        }
    }

    /// Speaks from now on in the voice of `sound`, a recording of it, which
    /// the synthesizer's encoder reads: its first 30 seconds.
    pub(super) fn clone_voice(&mut self, projector: &Projector, sound: &Sound) -> Result<()> {
        let samples = sound.at_rate(VOICE_RATE).samples;
        self.voice = self.synth.voice(projector, &samples)?;
        Ok(())
    }

    /// The samples of sound of each row the model writes, a patch.
    pub(super) fn samples_per_token(&self) -> usize {
        self.synth.samples_per_patch()
    }

    /// The text's tokens as VoxCPM2 reads them: without special tokens, and
    /// with each token of several CJK characters split into the tokens of
    /// its characters (`mask_multichar_chinese_tokens`).
    fn tokens(&self, model: &Model, text: &str) -> Vec<u32> {
        let ids = model.tokenizer().encode_parts(&[(text, false)], false);
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            match self.split.get(&id) {
                Some(characters) => out.extend_from_slice(characters),
                None => out.push(id),
            }
        }
        out
    }

    /// Speaks `text` in `session`, in the voice it was given, if any. The
    /// context is read anew, since the residual LM reads the language model's
    /// states of the whole prompt. `report` is told how many patches there
    /// are after each, and says when to stop. `options.max_tokens` is the
    /// most patches, zero for VoxCPM2's own limit.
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
        // Runs of white space are one space, as `VoxCPM.generate` makes
        // them, the ends kept.
        let mut spaced = String::with_capacity(text.len());
        for c in text.chars() {
            match c.is_whitespace() {
                true if spaced.ends_with(' ') => {}
                true => spaced.push(' '),
                false => spaced.push(c),
            }
        }
        let mut ids = self.tokens(&model, &spaced);
        if ids.is_empty() {
            return Err(Error::invalid("there is nothing to say"));
        }
        let mut most = ids.len() * PATCHES_PER_TOKEN + MORE_PATCHES;
        ids.push(self.audio_start);
        // The rows of the voice to clone, between their marks, go first.
        let start = Instant::now();
        let voice = &self.voice;
        let marks = [self.voice_start, self.voice_end];
        let parts: Vec<Part<'_>> = match voice.is_empty() {
            true => vec![Part::Tokens(&ids)],
            false => vec![
                Part::Tokens(&marks[..1]),
                Part::Rows(voice),
                Part::Tokens(&marks[1..]),
                Part::Tokens(&ids),
            ],
        };
        let rows: usize = parts.iter().map(|part| part.len(width)).sum();
        most = most
            .min(MOST_PATCHES)
            .min((RESIDUAL_ROWS + 1).saturating_sub(rows));
        if options.max_tokens > 0 {
            most = most.min(options.max_tokens);
        }
        if most == 0 || rows >= session.n_ctx() {
            return Err(Error::ContextFull {
                n_ctx: session.n_ctx(),
                needed: rows + 1,
            });
        }
        let own = Flow::default();
        let flow = Flow {
            temperature: options.sampler.temperature.max(0.0),
            steps: match options.steps {
                0 => own.steps,
                steps => steps,
            },
            guidance: match options.guidance {
                0.0 => own.guidance,
                guidance => guidance,
            },
        };
        let mut generation = self.synth.start(options.sampler.seed as u32);

        // The prompt: the language model reads every row, and the residual
        // LM every row but the last, whose state makes the first patch. Rows
        // of the voice are read with their rows, a batch of text or of the
        // voice at a time.
        session.truncate(0);
        session.start_prompt();
        let mut state = vec![0.0f32; width];
        let mut read = 0;
        for part in &parts {
            let count = part.len(width);
            for first in (0..count).step_by(BATCH) {
                let n = BATCH.min(count - first);
                let mut hidden = Vec::with_capacity(n * width);
                let (input, inputs) = match part {
                    Part::Tokens(ids) => (Input::Tokens(&ids[first..first + n]), None),
                    Part::Rows(all) => {
                        let these = &all[first * width..(first + n) * width];
                        (Input::Embeddings(these), Some(these))
                    }
                };
                session.eval_hidden(input, |_, row| hidden.extend_from_slice(row))?;
                read += n;
                let mut inputs = inputs.map(<[f32]>::to_vec);
                if read == rows {
                    state.copy_from_slice(&hidden[hidden.len() - width..]);
                    hidden.truncate(hidden.len() - width);
                    if let Some(inputs) = &mut inputs {
                        inputs.truncate(hidden.len());
                    }
                }
                if !hidden.is_empty() {
                    self.synth
                        .read(projector, &mut generation, &hidden, inputs.as_deref())?;
                }
            }
        }
        session.start_answer();
        let prompt_time = start.elapsed();

        let start = Instant::now();
        let mut patches = Vec::new();
        let mut input: Option<Vec<f32>> = None;
        let mut generated = 0;
        let (mut decoder, mut heard) = (self.synth.decoder_carry(), 0);
        let (mut samples, mut wave_time) = (Vec::new(), Duration::ZERO);
        let finish = loop {
            let frame =
                self.synth
                    .frame(projector, &mut generation, &state, input.as_deref(), &flow)?;
            patches.extend_from_slice(&frame.patch);
            generated += 1;
            if options.stream && patches.len() - heard >= STREAM_PATCHES * self.synth.patch_len() {
                let start = Instant::now();
                let new = &patches[heard..];
                samples.extend(self.synth.decode(projector, &mut decoder, new)?);
                heard = patches.len();
                wave_time += start.elapsed();
            }
            if !report.tell(generated, &samples) {
                break Finish::Canceled;
            }
            // The patch of the step that stops is kept.
            if frame.stop && generated > LEAST_PATCHES + 1 {
                break Finish::End;
            }
            if generated >= most {
                break Finish::Length;
            }
            if session.tokens().len() >= session.n_ctx() {
                break Finish::Context;
            }
            session.eval_hidden(Input::Embeddings(&frame.next), |_, row| {
                state.copy_from_slice(row)
            })?;
            input = Some(frame.next);
        };
        session.rest();
        let generate_time = start.elapsed().saturating_sub(wave_time);

        let start = Instant::now();
        let rest = &patches[heard..];
        samples.extend(self.synth.decode(projector, &mut decoder, rest)?);
        wave_time += start.elapsed();
        Ok(Spoken {
            samples,
            rate: self.synth.rate(),
            channels: 1,
            score: None,
            written: Codes {
                codes: Vec::new(),
                prompt_tokens: rows,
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

/// The tokens of `model` whose text is two CJK characters or more, U+4E00 to
/// U+9FFF, once SentencePiece's mark of a space is taken out, mapped to the
/// tokens of the characters, where each character is a token. VoxCPM2's
/// `mask_multichar_chinese_tokens` reads its text one character at a time.
fn cjk_splits(model: &Model) -> HashMap<u32, Vec<u32>> {
    let tokenizer = model.tokenizer();
    let mut splits = HashMap::new();
    for id in 0..tokenizer.n_tokens() as u32 {
        let Ok(text) = std::str::from_utf8(tokenizer.token_text(id)) else {
            continue;
        };
        let clean = text.replace('\u{2581}', "");
        let cjk = |c: char| ('\u{4e00}'..='\u{9fff}').contains(&c);
        if clean.chars().count() < 2
            || !clean.chars().all(cjk)
            || tokenizer.find(clean.as_bytes()).is_none()
        {
            continue;
        }
        let mut buffer = [0u8; 4];
        let characters: Option<Vec<u32>> = clean
            .chars()
            .map(|c| tokenizer.find(c.encode_utf8(&mut buffer).as_bytes()))
            .collect();
        if let Some(characters) = characters {
            splits.insert(id, characters);
        }
    }
    splits
}
