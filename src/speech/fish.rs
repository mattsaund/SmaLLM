//! Fish Audio S2 Pro: its backbone, a Qwen3 that SmaLLM runs as `qwen3`,
//! picks the semantic code of each frame as a token of its own,
//! `<|semantic:0|>` to `<|semantic:4095|>`, and the fast AR of its
//! synthesizer picks the other nine (`media/synth/fish.rs`). The Fish DAC
//! there makes 2,048 samples at 44.1 kHz of each frame.
//!
//! The prompt, as llama.cpp's loop writes it (`fish_s2_gen_audio_pipeline`
//! in `tools/mtmd/mtmd-helper-gen.cpp`), after sglang-omni's:
//!
//! ```text
//! <|im_start|>user\n<|speaker:0|>the text<|im_end|>\n<|im_start|>assistant\n<|voice|>
//! ```
//!
//! After that the backbone reads, for each frame, the row the fast AR made
//! of it, and stops at `<|im_end|>`.
//!
//! To speak in the voice of a recording, a system message goes first, as
//! Fish Audio's code writes it (`generate_long`): what the recording says,
//! where that is known, and a row for each of its frames, made of the codes
//! that the codec's encoder gives (`media/synth/dacencoder.rs`):
//!
//! ```text
//! <|im_start|>system\nconvert the provided text to speech reference to the
//! following:\n\nText:\n<|speaker:0|>its words\n\nSpeech:\nits rows<|im_end|>\n
//! ```
//!
//! The backbone draws as Fish Audio's code does (`decode_one_token_ar`):
//! among the semantic codes and the end alone, at its SDK's temperature,
//! top-p and top-k, its top-p before the temperature, and drawn again at a
//! temperature of 1.0 and a top-p of 0.9 where the code is one of the last
//! ten it wrote. The fast AR draws the same way, without the second draw.

use std::sync::Arc;
use std::time::Instant;

use super::{Codes, Options, Spoken};
use crate::audio::resample::torchaudio;
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::Projector;
use crate::media::synth::{self, CodeSampling, DacEncoder, Mt19937, Nucleus, uniform_f32};
use crate::model::{Input, Model, Session};
use crate::sampler::SamplerConfig;

/// The most frames the backbone writes, Fish's default for a part of a
/// text: 48 seconds of speech.
const MOST_FRAMES: usize = 1024;

/// The semantic codes, which the backbone's tokens of speech are.
const SEMANTIC: u32 = 4096;

/// The codes a draw looks back over, and the second draw's settings
/// (`RAS_WIN_SIZE`, `RAS_HIGH_TEMP`, `RAS_HIGH_TOP_P`).
const RECENT: usize = 10;
const AGAIN_TEMPERATURE: f32 = 1.0;
const AGAIN_TOP_P: f32 = 0.9;

/// Fish S2 Pro's backbone and its synthesizer.
pub(super) struct Fish {
    synth: Box<synth::FishS2>,
    /// The backbone's token of semantic code 0, and the end of its turn.
    semantic: u32,
    end: u32,
    /// The voice of a recording to speak in, where one was given.
    voice: Option<Recording>,
}

/// The system message with a recording: the tokens before its rows, the
/// rows, and the tokens that close the message.
struct Recording {
    before: Vec<u32>,
    rows: Vec<f32>,
    after: Vec<u32>,
}

/// The codes of the frames of `sound`, a recording whose voice to clone, by
/// the encoder of `codec`, the decoder in the same file.
pub(super) fn codes_of(
    projector: &Projector,
    codec: &synth::Dac,
    sound: &Sound,
) -> Result<Vec<u32>> {
    let encoder = DacEncoder::bind(projector)?;
    if encoder.groups() != codec.groups()
        || encoder.samples_per_frame() != codec.samples_per_frame()
    {
        return Err(Error::format("the codec's encoder is not the decoder's"));
    }
    // Fish Audio's code brings it to the codec's rate with torchaudio.
    let samples = torchaudio(&sound.samples, sound.rate, synth::DAC_RATE);
    Ok(encoder.encode(projector, &samples))
}

impl Fish {
    /// Fish S2 Pro's loop for `model`, which must be its backbone: its
    /// vocabulary has the semantic tokens, and its rows are as wide as the
    /// synthesizer reads them.
    pub(super) fn new(model: &Model, synth: Box<synth::FishS2>) -> Result<Fish> {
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
                    "this model has no {name} token: Fish S2's synthesizer needs its backbone"
                ))
            })
        };
        let semantic = find("<|semantic:0|>")?;
        if semantic as usize + SEMANTIC as usize > model.config().n_vocab {
            return Err(Error::invalid(
                "the semantic codes do not fit the vocabulary",
            ));
        }
        Ok(Fish {
            semantic,
            end: find("<|im_end|>")?,
            synth,
            voice: None,
        })
    }

    /// Speaks from now on in the voice of `sound`, someone speaking the words
    /// `said`, which may be empty where they are not known.
    pub(super) fn clone_voice(
        &mut self,
        model: &Model,
        projector: &Projector,
        sound: &Sound,
        said: &str,
    ) -> Result<()> {
        let codec = self.synth.codec();
        let codes = codes_of(projector, codec, sound)?;
        let frames = codes.chunks_exact(codec.groups());
        let rows = frames.flat_map(|codes| self.synth.row(projector, codes));
        let tokenizer = model.tokenizer();
        let said = said.trim();
        let speaker = if said.is_empty() { "" } else { "<|speaker:0|>" };
        // Each part of the message is cut into tokens by itself, as Fish
        // Audio's code does.
        let parts = [
            ("<|im_start|>system\n", true),
            (
                "convert the provided text to speech reference to the following:\n\nText:\n",
                false,
            ),
            (speaker, true),
            (said, false),
            ("\n\nSpeech:\n", false),
        ];
        let mut before = Vec::new();
        for (text, special) in parts {
            before.extend(tokenizer.encode_parts(&[(text, special)], false));
        }
        self.voice = Some(Recording {
            before,
            rows: rows.collect(),
            after: tokenizer.encode_parts(&[("<|im_end|>\n", true)], false),
        });
        Ok(())
    }

    /// How Fish Audio's code draws: its SDK's temperature, top-p and top-k.
    pub(super) fn options() -> Options {
        let fish = synth::FishS2::SAMPLING;
        Options {
            sampler: SamplerConfig {
                temperature: fish.temperature,
                top_k: fish.top_k,
                top_p: fish.top_p,
                ..SamplerConfig::default()
            },
            max_tokens: 0,
            ..Options::default()
        }
    }

    /// The samples of speech for each code the backbone writes.
    pub(super) fn samples_per_token(&self) -> usize {
        self.synth.codec().samples_per_frame()
    }

    /// The tokens of the prompt that has the backbone speak `text`.
    fn prompt(&self, model: &Model, text: &str) -> Result<Vec<u32>> {
        let text = text.trim();
        if text.is_empty() {
            return Err(Error::invalid("there is nothing to say"));
        }
        Ok(model.tokenizer().encode_parts(
            &[
                ("<|im_start|>user\n<|speaker:0|>", true),
                (text, false),
                ("<|im_end|>\n<|im_start|>assistant\n<|voice|>", true),
            ],
            false,
        ))
    }

    /// Speaks `text` in `session`, which goes on from what it holds of the
    /// prompt. `on_token` is told how many frames there are after each, and
    /// returning false stops there. A temperature of zero picks the best
    /// code everywhere, the fast AR's too.
    pub(super) fn speak(
        &self,
        session: &mut Session,
        projector: &Projector,
        text: &str,
        options: &Options,
        mut on_token: impl FnMut(usize) -> bool,
    ) -> Result<Spoken> {
        let model = Arc::clone(session.model());
        let width = model.config().n_embd;
        let mut prompt = self.prompt(&model, text)?;
        // The positions before the tokens of the prompt: a recording's.
        let mut before = 0;
        if let Some(voice) = &self.voice {
            before = voice.before.len() + voice.rows.len() / width;
            prompt.splice(0..0, voice.after.iter().copied());
        }
        let n_ctx = session.n_ctx();
        let prompt_tokens = before + prompt.len();
        if prompt_tokens >= n_ctx {
            return Err(Error::ContextFull {
                n_ctx,
                needed: prompt_tokens + 1,
            });
        }
        let start = Instant::now();
        let mut reused = 0;
        match &self.voice {
            Some(voice) => {
                // A recording's rows are not tokens, which the session cannot
                // match with what it holds: the whole prompt is read again.
                session.truncate(0);
                session.start_prompt();
                session.eval_hidden(Input::Tokens(&voice.before), |_, _| {})?;
                session.eval_hidden(Input::Embeddings(&voice.rows), |_, _| {})?;
            }
            None => {
                // The state after the prompt is needed, so its last token is
                // read again even when the session holds it.
                let shared = session.tokens().iter().zip(&prompt);
                let shared = shared.take_while(|(have, want)| have == want).count();
                session.truncate(shared.min(prompt.len() - 1));
                reused = session.tokens().len();
                session.start_prompt();
            }
        }
        let mut state = vec![0.0f32; width];
        let last = prompt.len() - reused - 1;
        session.eval_hidden(Input::Tokens(&prompt[reused..]), |index, row| {
            if index == last {
                state.copy_from_slice(row);
            }
        })?;
        session.start_answer();
        let prompt_time = start.elapsed();

        let start = Instant::now();
        let sampler = &options.sampler;
        let sampling = match sampler.temperature <= 0.0 {
            true => CodeSampling::GREEDY,
            false => CodeSampling {
                temperature: sampler.temperature,
                top_k: sampler.top_k,
                top_p: sampler.top_p,
                nucleus: Nucleus::Untempered,
            },
        };
        let again = CodeSampling {
            temperature: AGAIN_TEMPERATURE,
            top_p: AGAIN_TOP_P,
            ..sampling
        };
        let mut rng = Mt19937::new(sampler.seed as u32);
        let mut draw = || uniform_f32(&mut rng, 0.0, 1.0);
        let most = match options.max_tokens {
            0 => MOST_FRAMES,
            most => most.min(MOST_FRAMES),
        };
        let (mut written, mut codes) = (Vec::new(), Vec::new());
        let finish = loop {
            if written.len() >= most {
                break Finish::Length;
            }
            // The end, then the semantic codes: all the backbone may write.
            let semantic = self.semantic..self.semantic + SEMANTIC;
            let scores = session.logits_among(&state, &[self.end..self.end + 1, semantic])?;
            let picked = synth::sample(&scores, &sampling, draw());
            let fallback = synth::sample(&scores, &again, draw());
            let recent = &written[written.len().saturating_sub(RECENT)..];
            let picked = match picked > 0 && recent.contains(&(self.semantic + picked - 1)) {
                true if sampling != CodeSampling::GREEDY => fallback,
                _ => picked,
            };
            if picked == 0 {
                break Finish::End;
            }
            let code0 = picked - 1;
            written.push(self.semantic + code0);
            let frame = self
                .synth
                .frame(projector, &state, code0, &sampling, &mut draw)?;
            codes.extend_from_slice(&frame.codes);
            if !on_token(written.len()) {
                break Finish::Canceled;
            }
            if session.tokens().len() >= n_ctx {
                break Finish::Context;
            }
            session.eval_hidden(Input::Embeddings(&frame.row), |_, hidden| {
                state.copy_from_slice(hidden)
            })?;
        };
        session.rest();
        let generate_time = start.elapsed();
        if written.is_empty() {
            return Err(Error::invalid("the backbone wrote no speech"));
        }
        let start = Instant::now();
        let codec = self.synth.codec();
        let samples = codec.decode(projector, &mut codec.state(), &codes)?;
        let wave_time = start.elapsed();
        let generated = written.len() + usize::from(matches!(finish, Finish::End));
        Ok(Spoken {
            samples,
            rate: synth::format_of("fish_s2_gen").map_or(44_100, |(rate, _)| rate),
            channels: 1,
            score: None,
            written: Codes {
                codes: written,
                prompt_tokens,
                reused_tokens: reused,
                generated_tokens: generated,
                prompt_time,
                generate_time,
                finish,
            },
            wave_time,
        })
    }
}
