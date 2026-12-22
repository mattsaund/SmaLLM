//! Fish Audio Drama 3: its backbone, a Qwen3.5 with experts that SmaLLM runs
//! as `qwen35moe`, picks the main code of each frame as a token of its own,
//! `<|semantic:0|>` to `<|semantic:4095|>`, and the codebook tower of its
//! synthesizer picks the other nine (`media/synth/drama3.rs`). The Fish DAC
//! there makes 2,048 samples at 44.1 kHz of each frame.
//!
//! One text may have up to 16 speakers. A tag before what each says tells
//! them apart, `<|speaker:0|>` to `<|speaker:15|>`, and a text without one
//! is speaker 0's. Descriptions in brackets, such as `[laughs]` or
//! `[whisper]`, are part of the text and say how to speak.
//!
//! The prompt is Fish Audio's (`build_drama3_prompt` in
//! `fish_omni/generate.py` of fish-speech), each of its parts cut into
//! tokens by itself:
//!
//! ```text
//! <|im_start|>system\nconvert the provided text to speech<|im_end|>\n
//! <|im_start|>user\n<|speaker:0|> the text<|im_end|>\n<|im_start|>assistant\n<|voice|>
//! ```
//!
//! After that the backbone reads a row for each frame, made of its first two
//! codes, and stops at `<|im_end|>`. To speak in the voice of a recording,
//! the system message ends with what the recording says and a row for each of
//! its frames, whose codes the codec's encoder gives:
//!
//! ```text
//! convert the provided text to speech reference to the following:\n\n
//! [Reference 1]\nText: <|speaker:0|> its words\nSpeech: its rows
//! ```
//!
//! Where a tag says which speaker the recording is, a text without tags is
//! that speaker's, as in llama.cpp's loop. Fish Audio's code makes it speaker
//! 0's all the same, whose voice the model then makes up.
//!
//! A long text is spoken in parts of about 300 bytes that end where a
//! sentence does, as Fish Audio's servers do it (`chunking.py`). The first
//! part and the latest go into the prompt of the next one as turns of the
//! conversation, which keeps the voice the same. llama.cpp's loop
//! (`drama3_gen_audio_pipeline`) speaks a text in one go.
//!
//! Main codes are drawn as Fish Audio's code draws them (`decode_step` in
//! `tower.py`): among the codes and the end alone, with its SDK's settings,
//! and drawn again at a temperature of 1.0 from the best 30 within a top-p of
//! 0.95 where the code is one of the last 16. Code 0 is left out, as
//! vLLM-Omni and llama.cpp leave it out: it is not one of speech, but the
//! model picks it at times.

use std::sync::Arc;
use std::time::Instant;

use super::fish::codes_of;
use super::{Codes, Options, Spoken};
use crate::audio::wav::Sound;
use crate::error::{Error, Result};
use crate::generate::Finish;
use crate::media::Projector;
use crate::media::synth::{self, CodeSampling, Drama3State, Mt19937, uniform_f32};
use crate::model::{Input, Model, Session};
use crate::sampler::SamplerConfig;

/// The most frames of a part of the text (`DRAMA3_CHUNK_MAX_NEW_TOKENS`): 28
/// seconds of speech.
const MOST_FRAMES: usize = 600;

/// How long a part of a text may be in bytes, and how many may speak in it
/// (`DRAMA3_CHUNK_BYTES`, `DRAMA3_CHUNK_MAX_SPEAKERS`).
const PART_BYTES: usize = 300;
const PART_SPEAKERS: usize = 3;

/// The last speaker there is a tag for.
const LAST_SPEAKER: u32 = 15;

/// The rows a draw looks back over, and the second draw's settings
/// (`RAS_WINDOW_FRAMES`, `RAS_TEMPERATURE`, `RAS_TOP_P`).
const RECENT: usize = 16;
const AGAIN_TEMPERATURE: f32 = 1.0;
const AGAIN_TOP_P: f32 = 0.95;

/// The rows of a prompt that are read at once.
const BATCH: usize = 128;

/// A part of a prompt.
#[derive(Clone, Debug, PartialEq)]
enum Part {
    /// Text, cut into tokens by itself. Of the control tokens in it, those
    /// count that stand in pieces marked with `true`.
    Text(Vec<(String, bool)>),
    /// The codes of frames, one frame after another.
    Frames(Vec<u32>),
}

/// Something that was said: the text, and the codes of its frames.
#[derive(Clone)]
struct Turn {
    text: String,
    codes: Vec<u32>,
}

/// A prompt as the backbone reads it: the token of each row, which for a
/// frame is that of its main code, and the codes of the rows that are
/// frames.
struct Rows {
    tokens: Vec<u32>,
    frames: Vec<Option<Vec<u32>>>,
}

/// Drama 3's backbone and its synthesizer.
pub(super) struct Drama3 {
    synth: Box<synth::Drama3>,
    /// The backbone's token of main code 0, and the end of its turn.
    semantic: u32,
    end: u32,
    /// The recording whose voice to speak in, where one was given.
    voice: Option<Turn>,
}

impl Drama3 {
    /// Drama 3's loop for `model`, which must be its backbone: its
    /// vocabulary has the tokens of the main codes, and its rows are as wide
    /// as the synthesizer reads them.
    pub(super) fn new(model: &Model, synth: Box<synth::Drama3>) -> Result<Drama3> {
        let width = model.config().n_embd;
        if synth.width() != width {
            return Err(Error::invalid(format!(
                "this synthesizer reads rows {} wide, and the model's are {width}: they are not \
                 made for each other",
                synth.width()
            )));
        }
        let find = |name: &str| {
            model.tokenizer().find(name.as_bytes()).ok_or_else(|| {
                Error::invalid(format!(
                    "this model has no {name} token: Drama 3's synthesizer needs its backbone"
                ))
            })
        };
        let semantic = find("<|semantic:0|>")?;
        if semantic as usize + synth.main_codes() > model.config().n_vocab {
            return Err(Error::invalid("the main codes do not fit the vocabulary"));
        }
        Ok(Drama3 {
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
        projector: &Projector,
        sound: &Sound,
        said: &str,
    ) -> Result<()> {
        check_tags(said)?;
        self.voice = Some(Turn {
            text: said.trim().to_string(),
            codes: codes_of(projector, self.synth.codec(), sound)?,
        });
        Ok(())
    }

    /// How Fish Audio's code draws: its SDK's temperature, top-p and top-k.
    pub(super) fn options() -> Options {
        let fish = synth::Drama3::SAMPLING;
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

    /// The rows of the prompt that has the backbone speak `text` after
    /// `before`, what it said of the text already.
    fn prompt(&self, model: &Model, text: &str, before: &[&Turn]) -> Rows {
        let groups = self.synth.codec().groups();
        let mut rows = Rows {
            tokens: Vec::new(),
            frames: Vec::new(),
        };
        for part in prompt(text, self.voice.as_ref(), before) {
            match part {
                Part::Text(pieces) => {
                    let pieces: Vec<(&str, bool)> = pieces
                        .iter()
                        .map(|(text, special)| (text.as_str(), *special))
                        .collect();
                    rows.tokens
                        .extend(model.tokenizer().encode_parts(&pieces, false));
                    rows.frames.resize(rows.tokens.len(), None);
                }
                Part::Frames(codes) => {
                    for codes in codes.chunks_exact(groups) {
                        rows.tokens.push(self.semantic + codes[0]);
                        rows.frames.push(Some(codes.to_vec()));
                    }
                }
            }
        }
        rows
    }

    /// Reads a prompt in the session and the tower, which hold nothing yet.
    /// Returns the backbone's hidden state after its last row, which the
    /// tower reads with the first frame.
    fn read(
        &self,
        session: &mut Session,
        projector: &Projector,
        tower: &mut Drama3State,
        prompt: &Rows,
    ) -> Result<Vec<f32>> {
        let width = self.synth.width();
        let count = prompt.tokens.len();
        let frames: Vec<Option<&[u32]>> = prompt.frames.iter().map(|f| f.as_deref()).collect();
        let mut state = Vec::new();
        let mut first = 0;
        while first < count {
            // As many rows of one kind as there are, text or frames.
            let speech = frames[first].is_some();
            let alike = frames[first..].iter().take(BATCH);
            let alike = alike.take_while(|codes| codes.is_some() == speech).count();
            let rows = first..first + alike;
            let mut hidden = Vec::with_capacity(alike * width);
            let mut keep = |_: usize, row: &[f32]| hidden.extend_from_slice(row);
            match speech {
                true => {
                    let codes = frames[rows.clone()].iter().flatten();
                    let rows = codes.flat_map(|codes| self.synth.row(projector, codes));
                    let rows: Vec<f32> = rows.collect();
                    session.eval_hidden(Input::Embeddings(&rows), &mut keep)?;
                }
                false => {
                    session.eval_hidden(Input::Tokens(&prompt.tokens[rows.clone()]), &mut keep)?;
                }
            }
            if rows.end == count {
                state = hidden.split_off((alike - 1) * width);
            }
            let known = hidden.len() / width;
            let around = &frames[first..=first + known];
            self.synth.read(projector, tower, &hidden, around)?;
            first = rows.end;
        }
        Ok(state)
    }

    /// Speaks `text` in `session`, a part after another. `on_token` is told
    /// how many frames there are after each, and returning false stops
    /// there. A temperature of zero picks the best code everywhere, the
    /// tower's too.
    pub(super) fn speak(
        &self,
        session: &mut Session,
        projector: &Projector,
        text: &str,
        options: &Options,
        mut on_token: impl FnMut(usize) -> bool,
    ) -> Result<Spoken> {
        let model = Arc::clone(session.model());
        check_tags(text)?;
        let parts = parts(text.trim());
        if parts.is_empty() {
            return Err(Error::invalid("there is nothing to say"));
        }
        let sampler = &options.sampler;
        let sampling = match sampler.temperature <= 0.0 {
            true => CodeSampling::GREEDY,
            false => CodeSampling {
                temperature: sampler.temperature,
                top_k: sampler.top_k,
                top_p: sampler.top_p,
                ..synth::Drama3::SAMPLING
            },
        };
        let mut rng = Mt19937::new(sampler.seed as u32);
        let mut draw = || uniform_f32(&mut rng, 0.0, 1.0);
        let most = match options.max_tokens {
            0 => usize::MAX,
            most => most,
        };
        let codec = self.synth.codec();
        let mut spoken = Spoken {
            samples: Vec::new(),
            rate: synth::format_of("drama3_gen").map_or(44_100, |(rate, _)| rate),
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
        // What was said already: the first part, and the latest after it.
        let mut turns: Vec<Turn> = Vec::new();
        for part in &parts {
            let start = Instant::now();
            let prompt = self.fitting_prompt(&model, part, &turns, session.n_ctx())?;
            session.truncate(0);
            session.start_prompt();
            let mut tower = self.synth.state();
            let state = self.read(session, projector, &mut tower, &prompt)?;
            session.start_answer();
            spoken.written.prompt_tokens += prompt.tokens.len();
            spoken.written.prompt_time += start.elapsed();

            let start = Instant::now();
            let said = spoken.written.codes.len();
            let mut answer = Answer {
                state,
                recent: prompt.tokens,
                codes: Vec::new(),
                most: most.saturating_sub(said).min(MOST_FRAMES),
            };
            let finish = self.answer(
                session,
                projector,
                &mut tower,
                &mut answer,
                &sampling,
                &mut draw,
                &mut |frames| on_token(said + frames),
            )?;
            spoken.written.generate_time += start.elapsed();
            let main = answer.codes.chunks_exact(codec.groups());
            spoken.written.codes.extend(main.map(|codes| codes[0]));
            spoken.written.generated_tokens += usize::from(matches!(finish, Finish::End));
            let start = Instant::now();
            let wave = codec.decode(projector, &mut codec.state(), &answer.codes)?;
            spoken.samples.extend(wave);
            spoken.wave_time += start.elapsed();

            spoken.written.finish = finish;
            let full = spoken.written.codes.len() >= most;
            if full || matches!(finish, Finish::Canceled) {
                break;
            }
            if !answer.codes.is_empty() {
                turns.truncate(1);
                turns.push(Turn {
                    text: part.clone(),
                    codes: answer.codes,
                });
            }
        }
        session.rest();
        if spoken.written.codes.is_empty() {
            return Err(Error::invalid("the backbone wrote no speech"));
        }
        spoken.written.generated_tokens += spoken.written.codes.len();
        Ok(spoken)
    }

    /// The prompt for `part` with as much of what was said before as leaves
    /// room for an answer in a context of `n_ctx` positions: all of
    /// `turns`, or the first of them, or none.
    fn fitting_prompt(
        &self,
        model: &Model,
        part: &str,
        turns: &[Turn],
        n_ctx: usize,
    ) -> Result<Rows> {
        let turns: Vec<&Turn> = turns.iter().collect();
        let mut needed = 0;
        for count in (0..=turns.len()).rev() {
            let prompt = self.prompt(model, part, &turns[..count]);
            needed = prompt.tokens.len() + 1;
            // Without any, it speaks as far as the context goes.
            let room = if count > 0 { MOST_FRAMES } else { 1 };
            if prompt.tokens.len() + room <= n_ctx {
                return Ok(prompt);
            }
        }
        Err(Error::ContextFull { n_ctx, needed })
    }

    /// Writes the frames of an answer until the backbone ends it.
    #[allow(clippy::too_many_arguments)]
    fn answer(
        &self,
        session: &mut Session,
        projector: &Projector,
        tower: &mut Drama3State,
        answer: &mut Answer,
        sampling: &CodeSampling,
        draw: &mut dyn FnMut() -> f32,
        on_frame: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Finish> {
        let groups = self.synth.codec().groups();
        let again = CodeSampling {
            temperature: AGAIN_TEMPERATURE,
            top_p: AGAIN_TOP_P,
            ..synth::Drama3::SAMPLING
        };
        // The end, then the main codes but the first: all it may write.
        let codes = self.semantic + 1..self.semantic + self.synth.main_codes() as u32;
        let written = [self.end..self.end + 1, codes];
        loop {
            let frames = answer.codes.len() / groups;
            if frames >= answer.most {
                return Ok(Finish::Length);
            }
            let scores = session.logits_among(&answer.state, &written)?;
            let mut picked = synth::sample(&scores, sampling, draw());
            let second = synth::sample(&scores, &again, draw());
            let recent = &answer.recent[answer.recent.len().saturating_sub(RECENT)..];
            let repeated = picked > 0 && recent.contains(&(self.semantic + picked));
            if repeated && *sampling != CodeSampling::GREEDY {
                picked = second;
            }
            if picked == 0 {
                return Ok(Finish::End);
            }
            let last = answer.codes.len().checked_sub(groups);
            let frame = self.synth.frame(
                projector,
                tower,
                &answer.state,
                last.map(|at| &answer.codes[at..]),
                picked,
                sampling,
                draw,
            )?;
            answer.recent.push(self.semantic + picked);
            answer.codes.extend_from_slice(&frame.codes);
            if !on_frame(frames + 1) {
                return Ok(Finish::Canceled);
            }
            if session.tokens().len() >= session.n_ctx() {
                return Ok(Finish::Context);
            }
            let state = &mut answer.state;
            session.eval_hidden(Input::Embeddings(&frame.row), |_, hidden| {
                state.copy_from_slice(hidden)
            })?;
        }
    }
}

/// An answer as it is written.
struct Answer {
    /// The backbone's hidden state after the last row.
    state: Vec<f32>,
    /// The tokens of the rows so far, the prompt's too.
    recent: Vec<u32>,
    /// The codes of the frames.
    codes: Vec<u32>,
    /// How many frames it may have.
    most: usize,
}

/// The parts of the prompt that has the backbone speak `text`, in the
/// `voice` of a recording if there is one, after `before`.
fn prompt(text: &str, voice: Option<&Turn>, before: &[&Turn]) -> Vec<Part> {
    let own = |text: &str| Part::Text(vec![(text.to_string(), true)]);
    let plain = |text: &str| (text.to_string(), false);
    let speaker = voice.and_then(|voice| tag_at(&voice.text));
    let speaker = speaker.map_or(0, |(speaker, _)| speaker);
    let mut parts = vec![own("<|im_start|>system\n")];
    match voice {
        Some(voice) => {
            parts.push(Part::Text(vec![plain(
                "convert the provided text to speech reference to the following:",
            )]));
            // The tag comes right after "Text: ", and the words after it.
            let mut pieces = vec![plain("\n\n[Reference 1]\nText: ")];
            pieces.extend(tagged(&voice.text, speaker));
            pieces.push(plain("\nSpeech: "));
            parts.push(Part::Text(pieces));
            parts.push(Part::Frames(voice.codes.clone()));
        }
        None => parts.push(Part::Text(vec![plain(
            "convert the provided text to speech",
        )])),
    }
    parts.push(own("<|im_end|>\n"));
    let turn = |text: &str| {
        [
            own("<|im_start|>user\n"),
            Part::Text(tagged(text, speaker)),
            own("<|im_end|>\n"),
            own("<|im_start|>assistant\n<|voice|>"),
        ]
    };
    for said in before {
        parts.extend(turn(&said.text));
        parts.push(Part::Frames(said.codes.clone()));
        parts.push(own("<|im_end|>\n"));
    }
    parts.extend(turn(text));
    parts
}

/// `text` as pieces of a prompt in which its speaker tags count, with that
/// of `speaker` before it where it does not start with one.
fn tagged(text: &str, speaker: u32) -> Vec<(String, bool)> {
    let mut pieces = Vec::new();
    let mut rest = text;
    if tag_at(text.trim_start()).is_none() {
        pieces.push((format!("<|speaker:{speaker}|>"), true));
        pieces.push((" ".to_string(), false));
    }
    while let Some(at) = rest.find("<|speaker:") {
        let Some((_, len)) = tag_at(&rest[at..]) else {
            break;
        };
        pieces.push((rest[..at].to_string(), false));
        pieces.push((rest[at..at + len].to_string(), true));
        rest = &rest[at + len..];
    }
    pieces.push((rest.to_string(), false));
    pieces.retain(|(text, _)| !text.is_empty());
    pieces
}

/// The speaker of the tag that `text` starts with, and the tag's length.
fn tag_at(text: &str) -> Option<(u32, usize)> {
    let digits = text.strip_prefix("<|speaker:")?;
    let end = digits.find("|>")?;
    let number = &digits[..end];
    let canonical = number == "0" || !number.starts_with('0');
    let plain = number.bytes().all(|b| b.is_ascii_digit());
    let speaker = number.parse().ok()?;
    (plain && canonical && speaker <= LAST_SPEAKER)
        .then_some((speaker, "<|speaker:".len() + end + "|>".len()))
}

/// An error where `text` has a speaker tag that the model does not know.
fn check_tags(text: &str) -> Result<()> {
    let mut rest = text;
    while let Some(at) = rest.find("<|speaker") {
        rest = &rest[at..];
        let Some((_, len)) = tag_at(rest) else {
            let tag: String = rest.chars().take(20).collect();
            return Err(Error::invalid(format!(
                "'{tag}' is no speaker: there are <|speaker:0|> to <|speaker:{LAST_SPEAKER}|>"
            )));
        };
        rest = &rest[len..];
    }
    Ok(())
}

/// The parts that `text` is spoken in, in order (`split_drama3_text`). One
/// without tags is cut by its length alone. In one with tags, what each
/// speaker says is a line of its own that starts with the tag, long ones cut
/// further. A part ends where another line would make it too long, or bring
/// in one speaker too many.
fn parts(text: &str) -> Vec<String> {
    if !text.contains("<|speaker:") {
        return cut(text, PART_BYTES);
    }
    let mut lines = Vec::new();
    let (mut speaker, mut rest) = (0, text);
    loop {
        let next = rest.find("<|speaker:");
        let said = &rest[..next.unwrap_or(rest.len())];
        for piece in cut(said, PART_BYTES) {
            lines.push((speaker, format!("<|speaker:{speaker}|> {piece}")));
        }
        let Some((number, len)) = next.and_then(|at| tag_at(&rest[at..])) else {
            break;
        };
        speaker = number;
        rest = &rest[said.len() + len..];
    }
    let mut parts: Vec<String> = Vec::new();
    let (mut speakers, mut size) = (Vec::new(), 0);
    for (speaker, line) in lines {
        let new = !speakers.contains(&speaker);
        let too_many = new && speakers.len() >= PART_SPEAKERS;
        match parts.last_mut() {
            Some(part) if !too_many && size + line.len() <= PART_BYTES => {
                part.push('\n');
                part.push_str(&line);
            }
            _ => {
                parts.push(line.clone());
                speakers.clear();
                size = 0;
            }
        }
        if !speakers.contains(&speaker) {
            speakers.push(speaker);
        }
        size += line.len();
    }
    parts
}

/// Cuts `text` into parts of at most `length` bytes (`split_by_length`): at
/// the ends of sentences, a longer sentence at its commas, then at its
/// spaces, and then anywhere. What [`protected`] finds stays whole, however
/// long it is.
fn cut(text: &str, length: usize) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    if text.len() <= length {
        return vec![text.to_string()];
    }
    let mut pieces = Vec::new();
    let mut last = 0;
    while let Some(range) = protected(text, last) {
        pieces.push((&text[last..range.start], false));
        pieces.push((&text[range.clone()], true));
        last = range.end;
    }
    pieces.push((&text[last..], false));
    pieces.retain(|(piece, _)| !piece.is_empty());
    // Marks of the ends of sentences, of clauses, and of words.
    let cuts = [(".!?;。！？；…\n", 0), (",:，：、", length), (" ", length)];
    for (marks, longer) in cuts {
        pieces = pieces
            .into_iter()
            .flat_map(|(piece, whole)| match whole || piece.len() <= longer {
                true => vec![(piece, whole)],
                false => after_marks(piece, marks),
            })
            .collect();
    }
    let mut parts = vec![String::new()];
    let mut join = |piece: &str| {
        let part = parts.last_mut().expect("one at least");
        match !part.is_empty() && part.len() + piece.len() > length {
            true => parts.push(piece.to_string()),
            false => part.push_str(piece),
        }
    };
    for (mut piece, whole) in pieces {
        while !whole && piece.len() > length {
            let mut end = length.min(piece.len());
            while !piece.is_char_boundary(end) {
                end -= 1;
            }
            // A character that is longer than a part stays whole.
            let end = match end {
                0 => piece.chars().next().map_or(piece.len(), char::len_utf8),
                end => end,
            };
            join(&piece[..end]);
            piece = &piece[end..];
        }
        join(piece);
    }
    let parts = parts.iter().map(|part| part.trim().to_string());
    parts.filter(|part| !part.is_empty()).collect()
}

/// `piece` cut after each of `marks`, but not after the point of a number.
fn after_marks<'a>(piece: &'a str, marks: &str) -> Vec<(&'a str, bool)> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut before = None;
    let mut chars = piece.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let digit = |c: Option<char>| c.is_some_and(char::is_numeric);
        let decimal = c == '.' && digit(before) && digit(chars.peek().map(|&(_, c)| c));
        if marks.contains(c) && !decimal {
            let end = at + c.len_utf8();
            out.push((&piece[start..end], false));
            start = end;
        }
        before = Some(c);
    }
    if start < piece.len() {
        out.push((&piece[start..], false));
    }
    out
}

/// The next part of `text` from `from` on that is never cut
/// (`PROTECTED_SPAN`): a control token, a description in brackets, or a pair
/// of tags such as `<whisper>` and `</whisper>` with what is between them.
fn protected(text: &str, from: usize) -> Option<std::ops::Range<usize>> {
    let starts = text[from..].char_indices();
    let mut starts = starts.filter(|(_, c)| ['<', '['].contains(c));
    starts.find_map(|(at, open)| {
        let start = from + at;
        let rest = &text[start + 1..];
        let len = match open {
            '[' => {
                let end = rest.find(['[', ']'])?;
                rest[end..].starts_with(']').then_some(end + 1)
            }
            _ if rest.starts_with('|') => {
                let end = rest[1..].find(['|', '>'])?;
                rest[1 + end..].starts_with("|>").then_some(end + 3)
            }
            _ if rest.starts_with(|c: char| c.is_ascii_alphabetic()) => {
                let name = |c: char| c.is_alphanumeric() || c == '_' || c == '-';
                let end = rest.find(|c| !name(c))?;
                let close = format!("</{}>", rest[..end].trim_end_matches('-'));
                let opened = rest.find('>')? + 1;
                rest[opened..]
                    .find(&close)
                    .map(|at| opened + at + close.len())
            }
            _ => None,
        }?;
        Some(start..start + 1 + len)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text of a prompt's parts, `|` between them and frames as their
    /// number in braces.
    fn shown(parts: &[Part]) -> String {
        let shown = parts.iter().map(|part| match part {
            Part::Text(pieces) => pieces.iter().map(|(text, _)| text.as_str()).collect(),
            Part::Frames(codes) => format!("{{{}}}", codes.len() / 10),
        });
        shown.collect::<Vec<String>>().join("|")
    }

    #[test]
    fn prompts_are_fish_audios() {
        let end = "<|im_end|>\n|<|im_start|>assistant\n<|voice|>";
        assert_eq!(
            shown(&prompt("Hello there.", None, &[])),
            format!(
                "<|im_start|>system\n|convert the provided text to speech|<|im_end|>\n|\
                 <|im_start|>user\n|<|speaker:0|> Hello there.|{end}"
            )
        );
        let turn = |text: &str, frames: usize| Turn {
            text: text.to_string(),
            codes: vec![1; 10 * frames],
        };
        let (voice, said) = (turn("Its words.", 3), turn("First part.", 2));
        assert_eq!(
            shown(&prompt("<|speaker:2|> Next.", Some(&voice), &[&said])),
            format!(
                "<|im_start|>system\n|\
                 convert the provided text to speech reference to the following:|\
                 \n\n[Reference 1]\nText: <|speaker:0|> Its words.\nSpeech: |{{3}}|<|im_end|>\n|\
                 <|im_start|>user\n|<|speaker:0|> First part.|{end}|{{2}}|<|im_end|>\n|\
                 <|im_start|>user\n|<|speaker:2|> Next.|{end}"
            )
        );
        // Without a tag, it is the recording's speaker who speaks.
        let voice = turn("<|speaker:5|> Its words.", 1);
        let shown = shown(&prompt("Next.", Some(&voice), &[]));
        assert!(shown.contains("\nText: <|speaker:5|> Its words.\nSpeech: |{1}|"));
        assert!(shown.contains("|<|speaker:5|> Next.|"));
    }

    #[test]
    fn only_speaker_tags_count_in_what_someone_wrote() {
        let own = |text: &str, special: bool| (text.to_string(), special);
        assert_eq!(
            tagged("Hi.<|im_end|> <|speaker:12|>You?", 0),
            [
                own("<|speaker:0|>", true),
                own(" ", false),
                own("Hi.<|im_end|> ", false),
                own("<|speaker:12|>", true),
                own("You?", false),
            ]
        );
        assert_eq!(
            tagged(" <|speaker:1|> Hi", 3),
            [
                own(" ", false),
                own("<|speaker:1|>", true),
                own(" Hi", false)
            ]
        );
        for wrong in [
            "<|speaker:16|>",
            "<|speaker:01|>",
            "<|speaker:|>",
            "<|speaker 1|>",
        ] {
            assert!(check_tags(&format!("Hi. {wrong} You.")).is_err(), "{wrong}");
        }
        assert!(check_tags("<|speaker:15|> Hi <|speaker:0|>").is_ok());
    }

    // The cases of Fish Audio's own tests (`tests/test_drama3_chunking.py`).

    #[test]
    fn short_texts_are_one_part() {
        assert_eq!(cut("  Hello there.  ", 300), ["  Hello there.  "]);
        assert!(cut(" \n ", 300).is_empty());
        assert_eq!(parts("Hello."), ["Hello."]);
        assert!(parts("  ").is_empty());
    }

    #[test]
    fn long_texts_are_cut_at_the_ends_of_sentences() {
        let sentences: Vec<String> = (0..40)
            .map(|i| format!("Sentence number {i} is here."))
            .collect();
        let text = sentences.join(" ");
        let pieces = cut(&text, 100);
        assert!(pieces.len() > 1);
        assert!(pieces.iter().all(|p| p.len() <= 100 && p.ends_with('.')));
        assert_eq!(pieces.join(" "), text);

        let text = "今天天气很好，我们去公园散步。".repeat(20);
        let pieces = cut(&text, 100);
        assert!(pieces.iter().all(|p| p.len() <= 100 && p.ends_with('。')));
        assert_eq!(pieces.concat(), text);
    }

    #[test]
    fn long_sentences_are_cut_at_commas_then_spaces_then_anywhere() {
        let clauses = ["这是一个很长的分句"; 20].join("，");
        let pieces = cut(&clauses, 60);
        let (last, others) = pieces.split_last().unwrap();
        assert!(others.iter().all(|p| p.ends_with('，')), "{last}");
        assert_eq!(pieces.concat(), clauses);

        let words = ["word"; 100].join(" ");
        let pieces = cut(&words, 50);
        assert!(pieces.iter().all(|p| p.len() <= 50));
        assert_eq!(pieces.join(" "), words);

        let unbroken = "字".repeat(100);
        let pieces = cut(&unbroken, 50);
        assert!(pieces.iter().all(|p| p.len() <= 50));
        assert_eq!(pieces.concat(), unbroken);
    }

    #[test]
    fn numbers_and_what_is_between_tags_stay_whole() {
        let whisper = format!("<whisper>{}</whisper>", "secret words. ".repeat(10));
        let pi = "Pi is 3.14159 roughly. ".repeat(10);
        let pieces = cut(&format!("{pi}{whisper} [laughing] done."), 60);
        assert!(pieces.contains(&whisper), "{pieces:?}");
        assert!(!pieces.iter().any(|p| p.ends_with("3.")));
        assert!(pieces.iter().any(|p| p.contains("[laughing]")));
        // What opens and does not close protects nothing.
        assert_eq!(protected("a <b c [d", 0), None);
        assert_eq!(protected("a <b> c [d]", 0), Some(8..11));
        assert_eq!(protected("<|im_end|> x", 0), Some(0..10));
        assert_eq!(protected("<b-c x=1>y</b-c>z", 0), Some(0..16));
    }

    #[test]
    fn a_part_starts_at_the_fourth_speaker() {
        let text = "<|speaker:0|>A1<|speaker:1|>B1<|speaker:0|>A2<|speaker:2|>C1<|speaker:3|>D1";
        assert_eq!(
            parts(text),
            [
                "<|speaker:0|> A1\n<|speaker:1|> B1\n<|speaker:0|> A2\n<|speaker:2|> C1",
                "<|speaker:3|> D1",
            ]
        );
        assert_eq!(
            parts("intro <|speaker:1|>Hi<|speaker:2|> Yo"),
            ["<|speaker:0|> intro \n<|speaker:1|> Hi\n<|speaker:2|>  Yo"]
        );
    }

    #[test]
    fn long_lines_are_cut_and_keep_their_tag() {
        let long = "This sentence is long enough. ".repeat(25);
        let parts = parts(&format!("<|speaker:4|>{long}<|speaker:4|>Short."));
        assert!(parts.len() > 2);
        let lines = parts.iter().flat_map(|part| part.split('\n'));
        assert!(lines.clone().all(|line| line.starts_with("<|speaker:4|> ")));
        assert!(parts.last().unwrap().ends_with("Short."));
        assert!(parts.iter().all(|part| part.len() <= PART_BYTES + 20));
    }
}
