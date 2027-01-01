//! LFM3-Omni answers a conversation: in text, or in speech and its text by
//! turns.
//!
//! The model says which by the token it writes. `<|mixed_start|>` starts six
//! tokens of text and twelve frames of speech by turns, about a second of it,
//! until `<|text_end|>` ends the text and the speech goes on alone to its end,
//! where some codebook draws its last code. `<|audio_start|>` starts speech
//! alone, to its end. After its speech the model writes text again, most often
//! only the `<|im_end|>` that ends its answer. A caller who wants speech has
//! the answer open with `<|mixed_start|>`, and one who wants text alone bars
//! both ([`Form`]).
//!
//! llama.cpp also has answers open with `<|audio_start|>`, for speech without
//! its text. The model learned that for reading a text aloud, and what it says
//! to a question that way is no language, here and in llama.cpp. So there is
//! no such form here. Nor is there a choice of voice: the sentence that
//! llama.cpp puts before the system prompt for one ("Speak in German using a
//! male voice.") has the model answer with nonsense, in text as well. It does
//! answer in the language that it is told to ([`system_prompt`]).
//!
//! A frame of speech takes the place of a token in the context: the model
//! reads the row that the depth decoder makes of its codes. The context keeps
//! those rows as media, so that a conversation can be read again when another
//! one took its place.
//!
//! The text is the loop's of `generate.rs`, with its tools, stop strings and
//! sampling. Where a frame is next, it hands over to [`Orator`]. This is
//! `lfm3a_gen_audio_pipeline` in llama.cpp's `tools/mtmd/mtmd-helper-gen.cpp`
//! for a prompt that goes on, and `generate` of LFM3-Omni's own code.
//! `tests/compare.rs` holds it to the first.

use std::sync::Arc;

use crate::error::Result;
use crate::generate::{self, Aside, Finish, Options, Stats};
use crate::media::synth::{
    Codec, CodecStream, DepthDecoder, Frame, Mt19937, Sampling, shuffle, uniform_f64,
};
use crate::media::{Attachment, Piece, Projector};
use crate::model::{Input, Layout, Media, Prompt, Session, hash_bytes};
use crate::tokenizer::Tokenizer;

/// The tokens of text and the frames of speech that take turns
/// (`interleaved_n_text` and `interleaved_n_audio` of the model's settings).
const TEXT: usize = 6;
const SPEECH: usize = 12;

/// The frames whose sound is made at a time. The first one is heard at once,
/// and then twice as many each time, up to this.
const CHUNK: usize = 8;

/// What the system prompt has to end with for spoken answers. The model learned
/// them with this sentence, which LFM3-Omni's card recommends. With it the
/// answers are short and made to be heard. Without it the model reads out the
/// lists and the bold print of written ones.
const SPOKEN: &str = "Respond with interleaved text and audio.";

/// What a model that speaks answers in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Form {
    /// What the model picks, which goes by the system prompt.
    #[default]
    Any,
    /// Text alone.
    Text,
    /// Speech with its text, a second of it at a time by turns.
    Speech,
}

/// The system prompt for answers in the form of `form`, in the language named
/// `language` where one was chosen: `system`, and the sentences that LFM3-Omni
/// knows for those.
pub(super) fn system_prompt(system: &str, language: Option<&str>, form: Form) -> String {
    let language = language.map(|name| format!("Always answer in {name}."));
    let spoken = (form == Form::Speech && !system.contains("interleaved text and audio"))
        .then(|| SPOKEN.to_string());
    let parts = [language, Some(system.trim().to_string()), spoken];
    let parts: Vec<String> = parts
        .into_iter()
        .flatten()
        .filter(|p| !p.is_empty())
        .collect();
    parts.join(" ")
}

/// An answer in text and speech.
#[derive(Clone, Debug)]
pub struct Reply {
    pub stats: Stats,
    /// What the model said, as its context holds it: its tokens, and a row for
    /// each frame of speech. The marker of it is the content of the answer in
    /// the conversation's next prompt.
    pub said: Attachment,
}

/// What an answer has up to its first `frames` frames of speech, or all of it
/// if that is all of them. The text of a turn comes before its speech, so the
/// last words may be a second ahead. `None` if there are not as many frames.
pub(super) fn first_frames(said: &Attachment, frames: usize) -> Option<Attachment> {
    let all = said.media().count();
    if frames >= all {
        return (frames == all).then(|| said.clone());
    }
    let mut left = frames;
    let heard = said.pieces().iter().take_while(|piece| {
        let more = left > 0;
        left -= usize::from(more && matches!(piece, Piece::Media(_)));
        more
    });
    Some(Attachment::new(heard.cloned().collect()))
}

/// The tokens that switch between text and speech.
#[derive(Clone, Copy, Debug)]
pub(super) struct Switches {
    speech: u32,
    both: u32,
    text_end: u32,
}

impl Switches {
    /// Those of `tokenizer`, or `None` for a model without them.
    pub fn of(tokenizer: &Tokenizer) -> Option<Switches> {
        Some(Switches {
            speech: tokenizer.find(b"<|audio_start|>")?,
            both: tokenizer.find(b"<|mixed_start|>")?,
            text_end: tokenizer.find(b"<|text_end|>")?,
        })
    }

    /// The tokens that an answer in text alone may not have.
    fn barred(&self) -> [(u32, f32); 2] {
        [self.speech, self.both].map(|token| (token, f32::NEG_INFINITY))
    }
}

/// What the model is making.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Text,
    Speech,
    /// Both by turns, with the tokens or frames that are left of this turn.
    Both {
        speaks: bool,
        left: usize,
    },
}

impl Mode {
    /// The mode after `token`.
    fn after(self, token: u32, switches: &Switches) -> Mode {
        match self {
            Mode::Text if token == switches.speech => Mode::Speech,
            Mode::Text if token == switches.both => Mode::Both {
                speaks: false,
                left: TEXT,
            },
            // Its text is over, and it says what is left to say.
            Mode::Both { .. } if token == switches.text_end => Mode::Speech,
            Mode::Both { .. } => self.next(),
            _ => self,
        }
    }

    /// The mode after one more token or frame of its turn.
    fn next(self) -> Mode {
        match self {
            Mode::Both { speaks, left: 1 } => Mode::Both {
                speaks: !speaks,
                left: if speaks { TEXT } else { SPEECH },
            },
            Mode::Both { speaks, left } => Mode::Both {
                speaks,
                left: left - 1,
            },
            _ => self,
        }
    }

    /// Whether a frame is next.
    fn speaks(self) -> bool {
        matches!(self, Mode::Speech | Mode::Both { speaks: true, .. })
    }
}

/// What makes the frames of speech between the tokens of an answer.
pub(super) struct Orator<'a> {
    projector: &'a Projector,
    depth: &'a DepthDecoder,
    codec: &'a Codec,
    switches: Switches,
    form: Form,
    mode: Mode,
    sampling: Sampling,
    rng: Mt19937,
    /// The codes of the frames so far, which the penalty looks at.
    codes: Vec<u32>,
    stream: CodecStream,
    /// The frames at the end of `codes` whose sound is not made yet, and how
    /// many it is made of next.
    waiting: usize,
    chunk: usize,
    /// The answer so far, tokens and rows.
    said: Vec<Piece>,
}

impl<'a> Orator<'a> {
    pub fn new(
        projector: &'a Projector,
        (depth, codec): (&'a DepthDecoder, &'a Codec),
        switches: Switches,
        form: Form,
        seed: u64,
    ) -> Orator<'a> {
        Orator {
            projector,
            depth,
            codec,
            switches,
            form,
            mode: Mode::Text,
            sampling: depth.sampling(),
            // llama.cpp's seed is 32 bits.
            rng: Mt19937::new(seed as u32),
            codes: Vec::new(),
            stream: codec.stream(),
            waiting: 0,
            chunk: 1,
            said: Vec::new(),
        }
    }

    /// Answers `prompt` in `session` ([`Voice::reply`](super::Voice::reply)).
    pub fn answer(
        mut self,
        session: &mut Session,
        prompt: &Prompt,
        options: &Options,
        on_piece: &mut dyn FnMut(generate::Piece<'_>) -> bool,
    ) -> Result<Reply> {
        let mut options = options.clone();
        if self.form == Form::Text {
            options.sampler.logit_bias.extend(self.switches.barred());
        }
        let stats = generate::run_prompt_beside(session, prompt, &options, &mut self, on_piece)?;
        Ok(Reply {
            stats,
            said: Attachment::new(self.said),
        })
    }

    /// The sound of the frames that wait for it, and with `ends` what the
    /// codec holds back until a speech is over.
    fn sound(&mut self, ends: bool) -> Result<Vec<f32>> {
        let mut samples = Vec::new();
        if self.waiting > 0 {
            let from = self.codes.len() - self.waiting * self.depth.codebooks();
            let codes = &self.codes[from..];
            samples = self.codec.decode(self.projector, &mut self.stream, codes)?;
            self.waiting = 0;
        }
        if ends {
            samples.extend(self.codec.finish(&mut self.stream));
            self.chunk = 1;
        }
        Ok(samples)
    }

    /// The row that the model reads after a frame of `codes`. Its number
    /// comes of the codes, as those of an image come of the image.
    fn row(&self, codes: &[u32]) -> Result<Arc<Media>> {
        let row = self.depth.feedback(self.projector, codes)?;
        let bytes: Vec<u8> = codes.iter().flat_map(|code| code.to_le_bytes()).collect();
        let (width, id) = (row.len(), hash_bytes(&bytes));
        Ok(Arc::new(Media::new(row, width, Layout::Line, id)?))
    }
}

impl Aside for Orator<'_> {
    fn opening(&self) -> Option<u32> {
        (self.form == Form::Speech).then_some(self.switches.both)
    }

    fn ends(&self, token: u32) -> Option<bool> {
        // In a block of both, the end of the text is not that of the answer.
        (token == self.switches.text_end).then_some(self.mode == Mode::Text)
    }

    fn wrote(&mut self, token: u32) {
        self.mode = self.mode.after(token, &self.switches);
        self.said.push(Piece::Token(token));
    }

    fn is_next(&self) -> bool {
        self.mode.speaks()
    }

    fn run(
        &mut self,
        session: &mut Session,
        token: u32,
        most: usize,
        hear: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<(usize, Option<Finish>)> {
        let books = self.depth.codebooks();
        let mut hidden = vec![0.0; self.depth.input_width()];
        session.eval_hidden(Input::Tokens(&[token]), |_, row| {
            hidden.copy_from_slice(row)
        })?;
        let mut made = 0;
        while made < most {
            if session.tokens().len() >= session.n_ctx() {
                return Ok((made, Some(Finish::Context)));
            }
            let mut order: Vec<usize> = (0..books).collect();
            shuffle(&mut self.rng, &mut order);
            let rng = &mut self.rng;
            let frame = self.depth.frame(
                self.projector,
                &hidden,
                &order,
                &self.codes,
                &self.sampling,
                &mut || uniform_f64(rng, 0.0, 1.0),
            )?;
            made += 1;
            let (row, samples) = match frame {
                Frame::Codes(codes) => {
                    self.codes.extend_from_slice(&codes);
                    self.waiting += 1;
                    self.mode = self.mode.next();
                    // The sound of a turn does not wait for the next one.
                    let mut samples = Vec::new();
                    if self.waiting == self.chunk || !self.is_next() {
                        samples = self.sound(false)?;
                        self.chunk = (2 * self.chunk).min(CHUNK);
                    }
                    (self.row(&codes)?, samples)
                }
                // The model reads a frame of ends, and goes on in text.
                Frame::End => {
                    self.mode = Mode::Text;
                    let ends = vec![self.depth.end_code(); books];
                    (self.row(&ends)?, self.sound(true)?)
                }
            };
            self.said.push(Piece::Media(Arc::clone(&row)));
            if !samples.is_empty() && !hear(&samples) {
                return Ok((made, Some(Finish::Canceled)));
            }
            if !self.is_next() {
                session.eval_media(&row)?;
                return Ok((made, None));
            }
            session.eval_media_hidden(&row, |_, row| hidden.copy_from_slice(row))?;
        }
        Ok((made, Some(Finish::Length)))
    }

    fn rest(&mut self) -> Result<Vec<f32>> {
        self.sound(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SWITCHES: Switches = Switches {
        speech: 100,
        both: 101,
        text_end: 102,
    };

    /// What the model makes at each step, `t` for a token and `s` for a frame,
    /// where the tokens it writes are `tokens` and then zeros, and its speech
    /// ends after `frames` frames.
    fn made(tokens: &[u32], frames: usize, steps: usize) -> String {
        let (mut mode, mut said) = (Mode::Text, 0);
        let mut tokens = tokens.iter().copied().chain(std::iter::repeat(0));
        let mut out = String::new();
        for _ in 0..steps {
            if !mode.speaks() {
                out.push('t');
                mode = mode.after(tokens.next().unwrap(), &SWITCHES);
                continue;
            }
            out.push('s');
            said += 1;
            mode = if said == frames {
                Mode::Text
            } else {
                mode.next()
            };
        }
        out
    }

    #[test]
    fn a_system_prompt_asks_for_the_form_and_the_language() {
        let spoken = "Respond with interleaved text and audio.";
        assert_eq!(system_prompt("", None, Form::Text), "");
        assert_eq!(system_prompt("Be brief.", None, Form::Any), "Be brief.");
        assert_eq!(system_prompt("", None, Form::Speech), spoken);
        assert_eq!(
            system_prompt("Be brief.\n", Some("German"), Form::Speech),
            format!("Always answer in German. Be brief. {spoken}")
        );
        // One that says it already, in either of the card's ways.
        let own = "Respond in interleaved text and audio.";
        assert_eq!(system_prompt(own, None, Form::Speech), own);
    }

    #[test]
    fn an_answer_is_cut_after_a_frame() {
        let frame = |id| {
            let row = Media::new(vec![0.0], 1, Layout::Line, id).unwrap();
            Piece::Media(Arc::new(row))
        };
        let said = [Piece::Token(1), frame(1), frame(2), Piece::Token(2)];
        let said = Attachment::new([&said[..], &[frame(3), Piece::Token(3)]].concat());
        let count = |frames| first_frames(&said, frames).map(|cut| cut.pieces().len());
        let counts = [0, 1, 2, 3, 4].map(count);
        assert_eq!(counts, [Some(0), Some(2), Some(3), Some(6), None]);
        // A part is an attachment of its own.
        let is_same = |frames| first_frames(&said, frames).unwrap().marker() == said.marker();
        assert!(is_same(3) && !is_same(2));
    }

    #[test]
    fn text_and_speech_take_turns_as_the_model_says() {
        assert_eq!(made(&[], 0, 8), "tttttttt");
        // Speech after a word, to its end, and then text.
        assert_eq!(made(&[7, 100], 5, 10), "ttsssssttt");
        // Six tokens after the one that starts it, then twelve frames.
        let turns = made(&[101], usize::MAX, 1 + 2 * 18 + 3);
        let turn = "ttttttssssssssssss";
        assert_eq!(turns, format!("t{turn}{turn}ttt"));
        // The end of the text in the fourth place, and speech from there on.
        assert_eq!(
            made(&[101, 1, 2, 3, 102], 20, 28),
            "tttttssssssssssssssssssssttt"
        );
        // An end of the speech within a turn ends the turns.
        assert_eq!(made(&[101], 4, 16), "tttttttsssstttttt"[..16].to_string());
        // Switches within speech or a block are text like any other.
        assert_eq!(
            made(&[101, 100, 101, 1, 1, 1, 1], 3, 12),
            "tttttttsssttt"[..12]
        );
    }
}
