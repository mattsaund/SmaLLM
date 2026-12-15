//! Soprano: a Qwen3 of 80 million parameters writes speech tokens, and the
//! hidden state that chose each one goes to its synthesizer, a Vocos
//! decoder in the mmproj file (`media/synth/soprano.rs`).
//!
//! Its prompt is `[STOP][TEXT]`, the text, and `[START]`, the text read
//! without control tokens. The model then writes tokens `[0]` to `[7999]`
//! until `[STOP]`. The tokens matter only as what the model reads next.
//! What is spoken is the hidden states: the one after the prompt, and the
//! one after each token but the last, which chose `[STOP]`. They are
//! decoded together, since the decoder looks at the states around each.
//!
//! This is llama.cpp's loop (`soprano_gen_audio_pipeline` in
//! `tools/mtmd/mtmd-helper-gen.cpp`), and Soprano's own (`soprano/tts.py`
//! in ekwek1/soprano). Soprano's code also writes numbers and
//! abbreviations as words, and speaks a long text a sentence at a time.
//! Neither engine does that yet: the text is spoken as it is given.

use std::sync::Arc;
use std::time::Instant;

use super::{Codes, Options, Spoken};
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::Projector;
use crate::media::synth::Vocos;
use crate::model::{Input, Model, Session};
use crate::sampler::{Sampler, SamplerConfig};

/// The most tokens Soprano writes for one text, as its own code allows and
/// llama.cpp's loop too: 33 seconds of speech.
const MOST_TOKENS: usize = 512;

/// Soprano's language model and its decoder.
pub(super) struct Soprano {
    vocos: Vocos,
    /// The control tokens of the prompt.
    text: u32,
    start: u32,
    stop: u32,
}

impl Soprano {
    /// Soprano's loop for `model`, which must be Soprano's language model:
    /// its vocabulary has the tokens of the prompt, and its states are as
    /// wide as the decoder reads them.
    pub(super) fn new(model: &Model, vocos: Vocos) -> Result<Soprano> {
        let width = model.config().n_embd;
        if vocos.inputs() != width {
            return Err(Error::invalid(format!(
                "this synthesizer reads states {} wide, and the model's are {width}: they are \
                 not made for each other",
                vocos.inputs()
            )));
        }
        let tokenizer = model.tokenizer();
        let find = |name: &str| {
            tokenizer.find(name.as_bytes()).ok_or_else(|| {
                Error::invalid(format!(
                    "this model has no {name} token: Soprano's synthesizer needs Soprano's model"
                ))
            })
        };
        Ok(Soprano {
            text: find("[TEXT]")?,
            start: find("[START]")?,
            stop: find("[STOP]")?,
            vocos,
        })
    }

    /// How Soprano's own code chooses tokens: the most likely one, after
    /// the logits of every token of the prompt and the answer so far are
    /// divided by 1.2 (multiplied, where below zero). Its sampling at a
    /// temperature of 0.001 picks the most likely token but for near ties.
    pub(super) fn options() -> Options {
        Options {
            sampler: SamplerConfig {
                temperature: 0.0,
                repeat_penalty: 1.2,
                // Transformers' penalty reads the whole sequence.
                repeat_last_n: usize::MAX,
                ..SamplerConfig::default()
            },
            max_tokens: MOST_TOKENS,
            guide: false,
        }
    }

    /// The samples of speech for each token.
    pub(super) fn samples_per_token(&self) -> usize {
        self.vocos.samples_per_state()
    }

    /// The prompt that has the model speak `text`, without the white space
    /// around it, as Soprano strips it.
    pub(super) fn prompt(&self, model: &Model, text: &str) -> Result<Vec<u32>> {
        let text = text.trim();
        if text.is_empty() {
            return Err(Error::invalid("there is nothing to say"));
        }
        let words = model.tokenizer().encode_parts(&[(text, false)], false);
        let mut prompt = vec![self.stop, self.text];
        prompt.extend(words);
        prompt.push(self.start);
        Ok(prompt)
    }

    /// Speaks `text` in `session`, which goes on from what it holds of the
    /// prompt. `on_token` is told how many tokens of speech there are after
    /// each, and returning false stops there.
    pub(super) fn speak(
        &self,
        session: &mut Session,
        projector: &Projector,
        text: &str,
        options: &Options,
        mut on_token: impl FnMut(usize) -> bool,
    ) -> Result<Spoken> {
        let model = Arc::clone(session.model());
        let prompt = self.prompt(&model, text)?;
        let n_ctx = session.n_ctx();
        if prompt.len() >= n_ctx {
            return Err(Error::ContextFull {
                n_ctx,
                needed: prompt.len() + 1,
            });
        }
        let width = model.config().n_embd;
        let start = Instant::now();
        // The state after the prompt is needed, so its last token is read
        // again even when the session holds it.
        let shared = session.tokens().iter().zip(&prompt);
        let shared = shared.take_while(|(have, want)| have == want).count();
        session.truncate(shared.min(prompt.len() - 1));
        let reused = session.tokens().len();
        let mut state = vec![0.0; width];
        let last = prompt.len() - reused - 1;
        session.start_prompt();
        session.eval_hidden(Input::Tokens(&prompt[reused..]), |index, row| {
            if index == last {
                state.copy_from_slice(row);
            }
        })?;
        session.start_answer();
        let prompt_time = start.elapsed();

        let start = Instant::now();
        let tokenizer = model.tokenizer();
        let mut sampler = Sampler::for_tokenizer(options.sampler.clone(), tokenizer);
        let (mut states, mut codes, mut generated) = (Vec::new(), Vec::new(), 0);
        let finish = loop {
            if options.max_tokens > 0 && generated >= options.max_tokens {
                break Finish::Length;
            }
            let logits = session.logits_of(&state)?;
            let token = sampler.sample(&logits, session.tokens());
            sampler.accept();
            generated += 1;
            if token == self.stop || tokenizer.is_end(token) {
                break Finish::End;
            }
            states.extend_from_slice(&state);
            codes.push(token);
            if !on_token(codes.len()) {
                break Finish::Canceled;
            }
            if session.tokens().len() >= n_ctx {
                break Finish::Context;
            }
            session.eval_hidden(Input::Tokens(&[token]), |_, row| state.copy_from_slice(row))?;
        };
        session.rest();
        let generate_time = start.elapsed();
        if codes.len() < 2 {
            return Err(Error::invalid(
                "the model wrote fewer than two tokens of speech, too few to make a wave of",
            ));
        }
        let start = Instant::now();
        let samples = self.vocos.wave(projector, &states)?;
        Ok(Spoken {
            samples,
            rate: self.vocos.rate(),
            channels: 1,
            written: Codes {
                codes,
                prompt_tokens: prompt.len(),
                reused_tokens: reused,
                generated_tokens: generated,
                prompt_time,
                generate_time,
                finish,
            },
            wave_time: start.elapsed(),
        })
    }
}
