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
//! Several people may speak in a text, each after a tag of their own,
//! `<|speaker:1|>` and so on, which is ordinary text to this model. A text
//! that is too long for one answer is spoken in parts (`turns.rs`), as turns
//! of one conversation (`generate_long` in Fish Audio's code): the next part
//! follows what the session holds of the others. Where the context has no
//! room for another, only the first part and the latest stay in it. llama.cpp
//! speaks a text in one go.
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
use std::time::{Duration, Instant};

use super::turns::Style;
use super::{Codes, Options, Reporter, Spoken};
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

/// The frames that are made into sound at a time where it is heard as it
/// comes, a third of a second, as in llama.cpp.
pub(super) const STREAM_FRAMES: usize = 7;

/// How a text is cut into parts: with up to five turns in each, as
/// `generate_long` groups them. That leaves a turn whole however long it is.
/// Here one stays whole if an answer surely has room for it. The tags are
/// text to this model, so there is no last speaker but one of two digits.
pub(super) const STYLE: Style = Style {
    last: 99,
    gap: "",
    turns: 5,
    speakers: usize::MAX,
    whole: 600,
    trims: true,
};

/// The semantic codes, which the backbone's tokens of speech are.
const SEMANTIC: u32 = 4096;

/// The codes a draw looks back over, and the second draw's settings
/// (`RAS_WIN_SIZE`, `RAS_HIGH_TEMP`, `RAS_HIGH_TOP_P`).
const RECENT: usize = 10;
const AGAIN_TEMPERATURE: f32 = 1.0;
const AGAIN_TOP_P: f32 = 0.9;

/// Fish S2 Pro's backbone and its synthesizer.
#[derive(Clone)]
pub(super) struct Fish {
    synth: Arc<synth::FishS2>,
    /// The backbone's token of semantic code 0, and the end of its turn.
    semantic: u32,
    end: u32,
    /// The voice of a recording to speak in, where one was given.
    voice: Option<Recording>,
}

/// The system message with a recording: the tokens before its rows, the
/// rows, and the tokens that close the message.
#[derive(Clone)]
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
            synth: synth.into(),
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
        let tagged = said.is_empty() || STYLE.tag_at(said).is_some();
        let speaker = if tagged { "" } else { "<|speaker:0|>" };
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

    /// The tokens that have the backbone speak `part`. They end the part
    /// before it where the session holds one (`goes_on`).
    fn prompt(&self, model: &Model, part: &str, goes_on: bool) -> Vec<u32> {
        let ends = if goes_on { "<|im_end|>\n" } else { "" };
        let tagged = STYLE.tag_at(part).is_some();
        let speaker = if tagged { "" } else { "<|speaker:0|>" };
        model.tokenizer().encode_parts(
            &[
                (ends, true),
                ("<|im_start|>user\n", true),
                (speaker, true),
                (part, false),
                ("<|im_end|>\n<|im_start|>assistant\n<|voice|>", true),
            ],
            false,
        )
    }

    /// Speaks `text` in `session`, which goes on from what it holds of the
    /// prompt, a part after another. `report` is told how many frames there are
    /// after each, and says when to stop. A temperature of zero picks the best
    /// code everywhere, the fast AR's too.
    pub(super) fn speak(
        &self,
        session: &mut Session,
        projector: &Projector,
        text: &str,
        options: &Options,
        report: &mut Reporter<'_>,
    ) -> Result<Spoken> {
        let model = Arc::clone(session.model());
        STYLE.check_tags(text)?;
        let parts = STYLE.parts(text.trim());
        if parts.is_empty() {
            return Err(Error::invalid("there is nothing to say"));
        }
        // Every part has room for itself and a frame, whatever is dropped.
        let needed = parts.iter().map(|part| self.needed(&model, part)).max();
        let (n_ctx, needed) = (session.n_ctx(), needed.unwrap_or(0));
        if needed > n_ctx {
            return Err(Error::ContextFull { n_ctx, needed });
        }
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
        let mut rng = Mt19937::new(sampler.seed as u32);
        let mut draw = || uniform_f32(&mut rng, 0.0, 1.0);
        let most = match options.max_tokens {
            0 => usize::MAX,
            most => most,
        };
        let codec = self.synth.codec();
        let groups = codec.groups();
        // The codec goes on from one part to the next, as in Fish Audio's
        // code, which decodes the codes of all parts as one.
        let mut wave = codec.state();
        let (mut samples, mut wave_time) = (Vec::new(), Duration::ZERO);
        let mut spoken = Spoken {
            samples: Vec::new(),
            rate: synth::format_of("fish_s2_gen").map_or(44_100, |(rate, _)| rate),
            channels: 1,
            score: None,
            written: Codes {
                codes: Vec::new(),
                prompt_tokens: 0,
                reused_tokens: 0,
                generated_tokens: 0,
                prompt_time: Default::default(),
                generate_time: Default::default(),
                finish: Finish::End,
            },
            wave_time: Default::default(),
        };
        let mut talk = Talk::default();
        for part in &parts {
            let start = Instant::now();
            let count = &mut spoken.written;
            let state = self.read(session, projector, &mut talk, part, count)?;
            count.prompt_time += start.elapsed();

            let start = Instant::now();
            let said = spoken.written.codes.len();
            let (mut heard, mut waited) = (0, Duration::ZERO);
            let (codes, finish) = self.answer(
                session,
                projector,
                state,
                (&sampling, most.saturating_sub(said).min(MOST_FRAMES)),
                &mut draw,
                &mut |codes| {
                    if options.stream && codes.len() - heard >= STREAM_FRAMES * groups {
                        let start = Instant::now();
                        samples.extend(codec.decode(projector, &mut wave, &codes[heard..])?);
                        heard = codes.len();
                        waited += start.elapsed();
                    }
                    Ok(report.tell(said + codes.len() / groups, &samples))
                },
            )?;
            spoken.written.generate_time += start.elapsed().saturating_sub(waited);
            let main = codes.chunks_exact(groups).map(|codes| codes[0]);
            let main = main.map(|code| self.semantic + code);
            spoken.written.codes.extend(main);
            spoken.written.generated_tokens += usize::from(matches!(finish, Finish::End));
            let start = Instant::now();
            if codes.len() > heard {
                samples.extend(codec.decode(projector, &mut wave, &codes[heard..])?);
            }
            wave_time += waited + start.elapsed();
            talk.said(session, part, codes);

            // The first part that was cut off is the one to tell of.
            if spoken.written.finish == Finish::End {
                spoken.written.finish = finish;
            }
            let full = spoken.written.codes.len() >= most;
            if full || matches!(finish, Finish::Canceled) {
                break;
            }
        }
        session.rest();
        if spoken.written.codes.is_empty() {
            return Err(Error::invalid("the backbone wrote no speech"));
        }
        spoken.written.generated_tokens += spoken.written.codes.len();
        (spoken.samples, spoken.wave_time) = (samples, wave_time);
        Ok(spoken)
    }

    /// The positions that `part` takes alone, with one for a frame.
    fn needed(&self, model: &Model, part: &str) -> usize {
        let voice = self.voice.as_ref().map_or(0, |voice| {
            let frames = voice.rows.len() / model.config().n_embd;
            voice.before.len() + frames + voice.after.len()
        });
        voice + self.prompt(model, part, false).len() + 1
    }

    /// Reads the prompt of `part` after what `session` holds of `talk`, and
    /// gives the hidden state after it. `count` counts its tokens.
    fn read(
        &self,
        session: &mut Session,
        projector: &Projector,
        talk: &mut Talk,
        part: &str,
        count: &mut Codes,
    ) -> Result<Vec<f32>> {
        let model = Arc::clone(session.model());
        let width = model.config().n_embd;
        if talk.turns > 0 {
            self.make_room(session, projector, talk, part, count)?;
        }
        let mut prompt = self.prompt(&model, part, talk.turns > 0);
        let mut from = 0;
        match &self.voice {
            _ if talk.turns > 0 => session.start_prompt(),
            Some(voice) => {
                // A recording's rows are not tokens, which the session cannot
                // match with what it holds: the whole prompt is read again.
                session.truncate(0);
                session.start_prompt();
                session.eval_hidden(Input::Tokens(&voice.before), |_, _| {})?;
                session.eval_hidden(Input::Embeddings(&voice.rows), |_, _| {})?;
                count.prompt_tokens += voice.before.len() + voice.rows.len() / width;
                prompt.splice(0..0, voice.after.iter().copied());
            }
            None => {
                // The state after the prompt is needed, so its last token is
                // read again even when the session holds it.
                let shared = session.tokens().iter().zip(&prompt);
                let shared = shared.take_while(|(have, want)| have == want).count();
                from = shared.min(prompt.len() - 1);
                session.truncate(from);
                count.reused_tokens += from;
                session.start_prompt();
            }
        }
        talk.before = session.tokens().len();
        let mut state = vec![0.0f32; width];
        let last = prompt.len() - from - 1;
        session.eval_hidden(Input::Tokens(&prompt[from..]), |index, row| {
            if index == last {
                state.copy_from_slice(row);
            }
        })?;
        session.start_answer();
        count.prompt_tokens += prompt.len();
        Ok(state)
    }

    /// Takes from `session` what leaves no room for `part` and its answer:
    /// the parts between the first and the latest, then the latest too, and
    /// then the first.
    fn make_room(
        &self,
        session: &mut Session,
        projector: &Projector,
        talk: &mut Talk,
        part: &str,
        count: &mut Codes,
    ) -> Result<()> {
        let model = Arc::clone(session.model());
        let next = self.prompt(&model, part, true).len() + MOST_FRAMES;
        let room = |held: usize| held + next <= session.n_ctx();
        if room(session.tokens().len()) {
            return Ok(());
        }
        let (text, codes) = &talk.latest;
        let again = self.prompt(&model, text, true);
        let frames = codes.chunks_exact(self.synth.codec().groups());
        let latest = again.len() + frames.len();
        let keeps = [
            talk.turns > 1 && room(talk.first + latest),
            room(talk.first),
        ];
        session.truncate(talk.first);
        talk.turns = match keeps {
            [true, _] => 2,
            [_, true] => 1,
            _ => 0,
        };
        if talk.turns == 2 {
            let rows: Vec<f32> = frames
                .flat_map(|codes| self.synth.row(projector, codes))
                .collect();
            session.start_prompt();
            session.eval_hidden(Input::Tokens(&again), |_, _| {})?;
            session.eval_hidden(Input::Embeddings(&rows), |_, _| {})?;
            count.prompt_tokens += latest;
        }
        Ok(())
    }

    /// Writes the frames of an answer from the hidden `state` after its
    /// prompt, until the backbone ends it: their codes, up to `most` frames
    /// of them, and why there are no more. `on_frame` is given the codes so far
    /// after each.
    fn answer(
        &self,
        session: &mut Session,
        projector: &Projector,
        mut state: Vec<f32>,
        (sampling, most): (&CodeSampling, usize),
        draw: &mut dyn FnMut() -> f32,
        on_frame: &mut dyn FnMut(&[u32]) -> Result<bool>,
    ) -> Result<(Vec<u32>, Finish)> {
        let again = CodeSampling {
            temperature: AGAIN_TEMPERATURE,
            top_p: AGAIN_TOP_P,
            ..*sampling
        };
        // The end, then the semantic codes: all the backbone may write.
        let semantic = self.semantic..self.semantic + SEMANTIC;
        let ranges = [self.end..self.end + 1, semantic];
        let (mut written, mut codes) = (Vec::new(), Vec::new());
        let finish = loop {
            if written.len() >= most {
                break Finish::Length;
            }
            let scores = session.logits_among(&state, &ranges)?;
            let picked = synth::sample(&scores, sampling, draw());
            let fallback = synth::sample(&scores, &again, draw());
            let recent = &written[written.len().saturating_sub(RECENT)..];
            let picked = match recent.contains(&picked) {
                true if *sampling != CodeSampling::GREEDY => fallback,
                _ => picked,
            };
            if picked == 0 {
                break Finish::End;
            }
            written.push(picked);
            let frame = self
                .synth
                .frame(projector, &state, picked - 1, sampling, &mut *draw)?;
            codes.extend_from_slice(&frame.codes);
            if !on_frame(&codes)? {
                break Finish::Canceled;
            }
            if session.tokens().len() >= session.n_ctx() {
                break Finish::Context;
            }
            session.eval_hidden(Input::Embeddings(&frame.row), |_, hidden| {
                state.copy_from_slice(hidden)
            })?;
        };
        Ok((codes, finish))
    }
}

/// What a session holds of a text spoken in parts.
#[derive(Default)]
struct Talk {
    /// The parts it holds. The first one ends at position `first`.
    turns: usize,
    first: usize,
    /// Where the prompt of the part being spoken starts.
    before: usize,
    /// The latest part: its text, and the codes of its frames.
    latest: (String, Vec<u32>),
}

impl Talk {
    /// Notes that `session` ends with the answer to `part`, whose frames have
    /// `codes`. A part without an answer is as if it had not been asked for.
    fn said(&mut self, session: &mut Session, part: &str, codes: Vec<u32>) {
        if codes.is_empty() {
            session.truncate(self.before);
            return;
        }
        self.turns += 1;
        if self.turns == 1 {
            self.first = session.tokens().len();
        }
        self.latest = (part.to_string(), codes);
    }
}
