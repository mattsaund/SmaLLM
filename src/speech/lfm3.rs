//! LFM3 speaks: after each step of its language model, the depth decoder of
//! its mmproj file picks the codes of a frame of speech from the model's
//! hidden state, and the model reads the frame's row of feedback next
//! (`media/synth/lfm3speech.rs`). The liquid codec makes the frames sound,
//! 80 ms each (`media/synth/lfm3codec.rs`).
//!
//! The prompt is the text model's "tts" chat template, which asks for the
//! text in a language and a voice, English and female unless it is told
//! otherwise, and ends with `<|audio_start|>`. Every step after it is a
//! frame, until some codebook draws its last code, the end of the speech.
//!
//! This is llama.cpp's loop (`lfm3a_gen_audio_pipeline` in
//! `tools/mtmd/mtmd-helper-gen.cpp`), and LFM3-Omni's own `generate` in its
//! mode of speech. Both reveal the codebooks of a frame in a random order:
//! llama.cpp draws it with `std::shuffle` from a `std::mt19937`, and so
//! does this, so that the same seed gives the same orders. The codes are
//! drawn as the file says, at its temperature and after its penalty on what
//! each codebook took in recent frames, as LFM3-Omni's own settings have
//! it. Only the temperature can be changed, as in llama.cpp. At zero, each
//! code is the most likely one. The other modes of the model, text that
//! turns into speech in a conversation, are not run here.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{Codes, Options, Reporter, Spoken};
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::jinja::{Template, Value};
use crate::media::Projector;
use crate::media::synth::{Codec, DepthDecoder, Frame, Mt19937, Sampling, shuffle, uniform_f64};
use crate::model::{Input, Model, Session};
use crate::sampler::SamplerConfig;

/// The most frames a text is spoken with unless the options say, as
/// llama.cpp's loop allows: 41 seconds.
const MOST_FRAMES: usize = 512;

/// The frames the codec decodes at a time: rows enough for the matrix
/// multiply of many rows, and few enough that its buffers stay small.
const CHUNK: usize = 8;

/// LFM3's synthesizer and the prompt of its language model.
#[derive(Clone)]
pub(super) struct Lfm3 {
    depth: Arc<DepthDecoder>,
    codec: Arc<Codec>,
    /// The text model's "tts" template.
    template: Arc<Template>,
}

impl Lfm3 {
    /// LFM3's loop for `model`, which must be the language model of the
    /// synthesizer: its states are as wide as the depth decoder reads, it
    /// takes rows in the place of tokens, and it has the "tts" template.
    pub(super) fn new(model: &Model, depth: DepthDecoder, codec: Codec) -> Result<Lfm3> {
        let width = model.config().n_embd;
        if depth.input_width() != width {
            return Err(Error::invalid(format!(
                "this synthesizer reads states {} wide, and the model's are {width}: they are \
                 not made for each other",
                depth.input_width()
            )));
        }
        let source = model.gguf().get_str("tokenizer.chat_template.tts");
        let source = source.filter(|_| model.takes_embeddings()).ok_or_else(|| {
            Error::invalid(
                "this model has no \"tts\" template: LFM3's synthesizer needs LFM3-Audio's or \
                 LFM3-Omni's model",
            )
        })?;
        Ok(Lfm3 {
            depth: Arc::new(depth),
            codec: Arc::new(codec),
            template: Arc::new(Template::parse(source)?),
        })
    }

    /// How the codes are drawn when the options do not say: at the
    /// temperature of the file, 0.4 for LFM3-Omni. The rest is the file's.
    pub(super) fn options(&self) -> Options {
        Options {
            sampler: SamplerConfig {
                temperature: self.depth.sampling().temperature,
                ..SamplerConfig::default()
            },
            max_tokens: 0,
            ..Options::default()
        }
    }

    /// The samples of speech for each frame.
    pub(super) fn samples_per_token(&self) -> usize {
        self.codec.samples_per_frame()
    }

    /// The prompt that has the model speak `text`: what the "tts" template
    /// makes of it, in its own language and voice. The text is read without
    /// control tokens, and the template's own parts with them. A `raw` text
    /// is the whole prompt.
    fn prompt(&self, model: &Model, text: &str, raw: bool) -> Result<Vec<u32>> {
        if text.trim().is_empty() {
            return Err(Error::invalid("there is nothing to say"));
        }
        let tokenizer = model.tokenizer();
        if raw {
            return Ok(tokenizer.encode(text, false, true));
        }
        let bos = tokenizer.bos().map(|token| tokenizer.token_text(token));
        let bos = String::from_utf8_lossy(bos.unwrap_or_default()).into_owned();
        let message = Value::dict(vec![
            ("role", Value::own("user")),
            ("content", Value::outside(text)),
        ]);
        let rendered = self.template.render(vec![
            ("messages", Value::list(vec![message])),
            ("bos_token", Value::own(bos)),
        ])?;
        let parts: Vec<(&str, bool)> = rendered
            .pieces()
            .into_iter()
            .map(|(piece, outside)| (piece, !outside))
            .collect();
        Ok(tokenizer.encode_parts(&parts, false))
    }

    /// Speaks `text` in `session`, which goes on from what it holds of the
    /// prompt. `report` is told how many frames there are after each, and
    /// says when to stop. `options.max_tokens` is the most
    /// frames, 512 for zero. The order of the codebooks is drawn from
    /// `options.sampler.seed`, as llama.cpp draws it from its seed.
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
        if prompt.len() >= n_ctx {
            return Err(Error::ContextFull {
                n_ctx,
                needed: prompt.len() + 1,
            });
        }
        let start = Instant::now();
        // The state after the prompt starts the speech, so its last token
        // is read again even when the session holds it.
        let shared = session.tokens().iter().zip(&prompt);
        let shared = shared.take_while(|(have, want)| have == want).count();
        session.truncate(shared.min(prompt.len() - 1));
        let reused = session.tokens().len();
        let mut hidden = vec![0.0; model.config().n_embd];
        let last = prompt.len() - reused - 1;
        session.start_prompt();
        session.eval_hidden(Input::Tokens(&prompt[reused..]), |index, row| {
            if index == last {
                hidden.copy_from_slice(row);
            }
        })?;
        session.start_answer();
        let prompt_time = start.elapsed();

        let start = Instant::now();
        let most = match options.max_tokens {
            0 => MOST_FRAMES,
            most => most,
        };
        let sampling = Sampling {
            temperature: options.sampler.temperature,
            ..self.depth.sampling()
        };
        // llama.cpp's seed is 32 bits.
        let mut rng = Mt19937::new(options.sampler.seed as u32);
        let books = self.depth.codebooks();
        let (mut codes, mut generated) = (Vec::new(), 0);
        let (mut stream, mut samples) = (self.codec.stream(), Vec::new());
        let (mut pending, mut wave_time) = (0, Duration::ZERO);
        let finish = loop {
            if codes.len() / books >= most {
                break Finish::Length;
            }
            let mut order: Vec<usize> = (0..books).collect();
            shuffle(&mut rng, &mut order);
            let mut uniform = || uniform_f64(&mut rng, 0.0, 1.0);
            let frame =
                self.depth
                    .frame(projector, &hidden, &order, &codes, &sampling, &mut uniform)?;
            generated += 1;
            let Frame::Codes(frame) = frame else {
                break Finish::End;
            };
            codes.extend_from_slice(&frame);
            pending += 1;
            if pending == CHUNK {
                let at = Instant::now();
                let chunk = &codes[codes.len() - pending * books..];
                samples.extend(self.codec.decode(projector, &mut stream, chunk)?);
                wave_time += at.elapsed();
                pending = 0;
            }
            if !report.tell(codes.len() / books, &samples) {
                break Finish::Canceled;
            }
            if session.tokens().len() >= n_ctx {
                break Finish::Context;
            }
            let feedback = self.depth.feedback(projector, &frame)?;
            session.eval_hidden(Input::Embeddings(&feedback), |_, row| {
                hidden.copy_from_slice(row)
            })?;
        };
        session.rest();
        // The codec's time is the wave's, not the writing's.
        let generate_time = start.elapsed().saturating_sub(wave_time);
        let at = Instant::now();
        if pending > 0 {
            let chunk = &codes[codes.len() - pending * books..];
            samples.extend(self.codec.decode(projector, &mut stream, chunk)?);
        }
        samples.extend(self.codec.finish(&mut stream));
        wave_time += at.elapsed();
        if samples.is_empty() {
            return Err(Error::invalid(
                "the model ended its speech before its first frame",
            ));
        }
        Ok(Spoken {
            samples,
            rate: self.codec.rate(),
            channels: 1,
            score: None,
            written: Codes {
                codes,
                prompt_tokens: prompt.len(),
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
