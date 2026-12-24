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
//! in ekwek1/soprano). Soprano's code also cuts a text into sentences and
//! speaks each on its own, up to 512 tokens, which llama.cpp does not: a
//! long text would be cut off there. The engine does it as Soprano does.
//! Soprano's code also writes numbers and abbreviations as words, which
//! neither engine does yet: give it words.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::clean::clean;
use super::{Codes, Options, Reporter, Spoken};
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::Projector;
use crate::media::synth::Vocos;
use crate::model::{Input, Model, Session};
use crate::sampler::{Sampler, SamplerConfig};

/// The most tokens Soprano writes for one part of a text, as its own code
/// allows and llama.cpp's loop too: 33 seconds of speech.
const MOST_TOKENS: usize = 512;

/// The parts of a text: at most this many characters, and joined to a
/// neighbor when shorter than the least. Soprano's own settings.
const LONGEST_PART: usize = 300;
const SHORTEST_PART: usize = 30;

/// Soprano's language model and its decoder.
#[derive(Clone)]
pub(super) struct Soprano {
    vocos: Arc<Vocos>,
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
            vocos: Arc::new(vocos),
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
            max_tokens: 0,
            ..Options::default()
        }
    }

    /// The samples of speech for each token.
    pub(super) fn samples_per_token(&self) -> usize {
        self.vocos.samples_per_state()
    }

    /// The prompt that has the model speak `text`, one part of a text,
    /// without the white space around it, as Soprano strips it.
    fn prompt(&self, model: &Model, text: &str) -> Result<Vec<u32>> {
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

    /// Speaks `text` in `session`, a part after another, and puts their
    /// waves one after another. `report` is told how many tokens of speech
    /// there are after each, and says when to stop. It hears a part at a time.
    /// `options.max_tokens` is the most for the whole text, zero for no
    /// limit, and each part takes at most 512.
    pub(super) fn speak(
        &self,
        session: &mut Session,
        projector: &Projector,
        text: &str,
        options: &Options,
        report: &mut Reporter<'_>,
    ) -> Result<Spoken> {
        let parts = parts(&clean(text));
        if parts.is_empty() {
            return Err(Error::invalid("there is nothing to say"));
        }
        let mut written = Codes {
            codes: Vec::new(),
            prompt_tokens: 0,
            reused_tokens: 0,
            generated_tokens: 0,
            prompt_time: Duration::ZERO,
            generate_time: Duration::ZERO,
            finish: Finish::End,
        };
        let (mut samples, mut wave_time) = (Vec::new(), Duration::ZERO);
        for part in &parts {
            let left = match options.max_tokens {
                0 => MOST_TOKENS,
                most => most
                    .saturating_sub(written.generated_tokens)
                    .min(MOST_TOKENS),
            };
            if left == 0 {
                written.finish = Finish::Length;
                break;
            }
            let done = written.codes.len();
            let (states, codes) = self.states(session, part, options, left, &mut |n| {
                report.tell(done + n, &samples)
            })?;
            written.codes.extend_from_slice(&codes.codes);
            written.prompt_tokens += codes.prompt_tokens;
            written.reused_tokens += codes.reused_tokens;
            written.generated_tokens += codes.generated_tokens;
            written.prompt_time += codes.prompt_time;
            written.generate_time += codes.generate_time;
            written.finish = codes.finish;
            // A part of one token is no wave, as in Soprano's code.
            if codes.codes.len() >= 2 {
                let start = Instant::now();
                samples.extend(self.vocos.wave(projector, &states)?);
                wave_time += start.elapsed();
            }
            if !matches!(codes.finish, Finish::End | Finish::Length) {
                break;
            }
        }
        if samples.is_empty() {
            return Err(Error::invalid(
                "the model wrote fewer than two tokens of speech, too few to make a wave of",
            ));
        }
        Ok(Spoken {
            samples,
            rate: self.vocos.rate(),
            channels: 1,
            score: None,
            written,
            wave_time,
        })
    }

    /// The hidden states that the model gives the decoder for `text`, one
    /// part of a text, in `session`, which goes on from what it holds of
    /// the prompt, and the tokens it wrote. It writes at most `most`.
    fn states(
        &self,
        session: &mut Session,
        text: &str,
        options: &Options,
        most: usize,
        on_token: &mut dyn FnMut(usize) -> bool,
    ) -> Result<(Vec<f32>, Codes)> {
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
            if generated >= most {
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
        let written = Codes {
            codes,
            prompt_tokens: prompt.len(),
            reused_tokens: reused,
            generated_tokens: generated,
            prompt_time,
            generate_time: start.elapsed(),
            finish,
        };
        Ok((states, written))
    }
}

/// The parts of `text` that Soprano speaks one after another, as its own
/// code cuts a text (`_preprocess_text` in `soprano/tts.py`): at the end of
/// each sentence, as [`sentences`] finds them, and then a part shorter than
/// 30 characters joined to the one before it, or to the next for the first.
fn parts(text: &str) -> Vec<String> {
    let found = sentences(text.trim());
    if found.len() < 2 {
        return found;
    }
    let mut parts: Vec<String> = Vec::new();
    let mut pending: Option<String> = None;
    for sentence in found.iter() {
        // A first part that was short went to the front of this one.
        let sentence = match pending.take() {
            Some(short) => format!("{short} {sentence}").trim().to_string(),
            None => sentence.clone(),
        };
        let short = sentence.chars().count() < SHORTEST_PART;
        match parts.last_mut() {
            Some(last) if short => *last = format!("{last} {sentence}").trim().to_string(),
            None if short => pending = Some(sentence),
            _ => parts.push(sentence),
        }
    }
    parts.extend(pending);
    parts
}

/// The sentences of `text`, as Tortoise TTS's `split_and_recombine_text`
/// finds them, which Soprano calls with a desired length of one character
/// and a longest of 300. Its steps are kept, odd ones too: runs of white
/// space become one space, curly double quotes straight ones, and a
/// sentence ends at `!`, `?` or a `.` before a space, with the marks right
/// after it, except inside quotes. A part that grows to 300 characters goes
/// back to its last end of a sentence, or to its last space or mark. Parts
/// of nothing but marks and spaces are dropped.
fn sentences(text: &str) -> Vec<String> {
    let mut chars = Vec::with_capacity(text.len());
    let mut space = false;
    for c in text.chars() {
        if c.is_whitespace() {
            if !space {
                chars.push(' ');
            }
            space = true;
            continue;
        }
        space = false;
        chars.push(match c {
            '\u{201c}' | '\u{201d}' => '"',
            other => other,
        });
    }
    let mut cut = Cutter {
        end: chars.len() as isize - 1,
        chars,
        at: -1,
        quoted: false,
        current: Vec::new(),
        ends: Vec::new(),
        parts: Vec::new(),
    };
    while cut.at < cut.end {
        let mut c = cut.seek(1);
        if cut.current.len() >= LONGEST_PART {
            match cut.ends.last() {
                // Back to the last end of a sentence. The desired length of
                // one is always reached.
                Some(&end) => {
                    cut.seek(end - cut.at);
                }
                // Back to a space or a mark.
                None => {
                    while !"!?.\n ".contains(c) && cut.at > 0 && cut.current.len() > 1 {
                        c = cut.seek(-1);
                    }
                }
            }
            cut.commit();
        } else if !cut.quoted && ("!?\n".contains(c) || (c == '.' && cut.peek_in(1, "\n "))) {
            while cut.at < cut.chars.len() as isize - 1
                && cut.current.len() < LONGEST_PART
                && cut.peek_in(1, "!?.")
            {
                cut.seek(1);
            }
            cut.ends.push(cut.at);
            cut.commit();
        } else if cut.quoted && cut.peek(1) == Some('"') && cut.peek_in(2, "\n ") {
            cut.seek(2);
            cut.ends.push(cut.at);
        }
    }
    cut.parts.push(std::mem::take(&mut cut.current));
    let marks_only = |part: &str| {
        part.chars()
            .all(|c| c.is_whitespace() || ".,;:!?".contains(c))
    };
    cut.parts
        .into_iter()
        .map(|part| part.into_iter().collect::<String>().trim().to_string())
        .filter(|part| !part.is_empty() && !marks_only(part))
        .collect()
}

/// The state of [`sentences`], as Tortoise's function keeps it.
struct Cutter {
    chars: Vec<char>,
    /// The index of the last character, which `peek` never shows.
    end: isize,
    /// The character last read, -1 before the first.
    at: isize,
    /// Whether that is inside double quotes.
    quoted: bool,
    /// The part so far, the places where its sentences end, and the parts.
    current: Vec<char>,
    ends: Vec<isize>,
    parts: Vec<Vec<char>>,
}

impl Cutter {
    /// Moves `delta` characters on, taking them into the part, or back,
    /// giving them up. Passing onto a double quote turns quoting on or off.
    /// The character reached.
    fn seek(&mut self, delta: isize) -> char {
        for _ in 0..delta.unsigned_abs() {
            if delta < 0 {
                self.at -= 1;
                self.current.pop();
            } else {
                self.at += 1;
                self.current.push(self.chars[self.at as usize]);
            }
            if self.chars[self.at as usize] == '"' {
                self.quoted = !self.quoted;
            }
        }
        self.chars[self.at as usize]
    }

    /// The character `delta` after the last one read, if it is before the
    /// last character of the text.
    fn peek(&self, delta: isize) -> Option<char> {
        let at = self.at + delta;
        (at >= 0 && at < self.end).then(|| self.chars[at as usize])
    }

    /// Whether [`peek`](Self::peek) is one of `set`. Nothing is, as Python
    /// finds the empty string in every string.
    fn peek_in(&self, delta: isize, set: &str) -> bool {
        self.peek(delta).is_none_or(|c| set.contains(c))
    }

    /// Ends the part.
    fn commit(&mut self) {
        self.parts.push(std::mem::take(&mut self.current));
        self.ends.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Texts and the parts that Soprano's own code cuts them into, from
    /// Python.
    #[test]
    fn texts_are_cut_as_soprano_cuts_them() {
        let cases: [(&str, &[&str]); 8] = [
            (
                "Hello world, this is a test of speech.",
                &["Hello world, this is a test of speech."][..],
            ),
            (
                "Hi. This sentence is long enough to stand on its own. Ok!",
                &["Hi. This sentence is long enough to stand on its own. Ok!"][..],
            ),
            (
                "The quick brown fox jumps over the lazy dog. Small models can speak clearly when they run on a tiny computer, far from any data center.",
                &[
                    "The quick brown fox jumps over the lazy dog.",
                    "Small models can speak clearly when they run on a tiny computer, far from any data center.",
                ][..],
            ),
            (
                "Wait... what?! He said “no way. Really.” Then he left the room without a word.",
                &[
                    "Wait... what?! He said \"no way. Really.\" Then he left the room without a word.",
                ][..],
            ),
            (
                "Line one is here and it is long enough.\n\nLine two follows after a blank line, also long.",
                &[
                    "Line one is here and it is long enough.",
                    "Line two follows after a blank line, also long.",
                ][..],
            ),
            (
                "No end mark at all but quite a few words in this one",
                &["No end mark at all but quite a few words in this one"][..],
            ),
            ("   ...   ", &[][..]),
            (
                "Dr. Smith went to Washington. He met Mr. Jones at 5 p.m. sharp, then went home.",
                &[
                    "Dr. Smith went to Washington. He met Mr. Jones at 5 p.m. sharp, then went home.",
                ][..],
            ),
        ];
        for (text, want) in cases {
            assert_eq!(parts(text), want, "{text:?}");
        }
        // A part that grows too long goes back to its last space.
        let long = format!("{} {}end.", "A".repeat(20), "word ".repeat(80));
        let cut = parts(&long);
        let lengths: Vec<usize> = cut.iter().map(|part| part.chars().count()).collect();
        assert_eq!(lengths, [295, 129]);
        assert!(
            cut[0].ends_with(" word") && cut[1].starts_with("word "),
            "{cut:?}"
        );
        assert_eq!(cut[1].matches("word").count(), 25);
    }
}
