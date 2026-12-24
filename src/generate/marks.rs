//! Tells reasoning from the answer by marks that are more than a token each.
//!
//! Where `<think>` is one token, the token says it all (`channels.rs`). In
//! other vocabularies a model spells it, a few letters at a time. And some
//! models put a word between two marks, as in Kimi K3's
//! `<|open|>think<|sep|>`. Such marks are followed as text, which is held back
//! while it may be the beginning of one.

use crate::chat::Marks;
use crate::chat::thoughts::{is_mark, pieces};
use crate::tokenizer::Tokenizer;

/// How much of a prompt's end is looked at for what it began.
const PROMPT_TAIL: usize = 64;

/// Follows the marks of a model through what it writes.
pub(super) struct Spelled {
    marks: Marks,
    /// What is left out after the answer, if anything goes on there.
    end: String,
    state: State,
    /// What was written and not sorted yet, the text of control tokens too. Each
    /// byte says whether it may be shown.
    held: Vec<(u8, bool)>,
    /// Where in that the tokens begin that may be shown.
    starts: Vec<usize>,
    /// Where the last token begins.
    last: usize,
    /// How many tokens before the last one were held back when that came, and how
    /// many of them, from the first on, it showed to be no part of the answer.
    before: usize,
    dropped: usize,
    /// The texts of the control tokens that begin a mark before the answer.
    openers: Vec<String>,
    /// All control tokens in the marks around the reasoning.
    around: Vec<u32>,
}

/// Which part comes next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Reasoning or the answer. Nothing was written yet.
    Start,
    Reasoning,
    /// What stands between the reasoning and the answer.
    Between,
    Answer,
    /// What stands after the answer.
    After,
}

/// How far a text follows a mark.
#[derive(Debug, PartialEq, Eq)]
enum Follow {
    /// All of the mark, in so many bytes.
    Whole(usize),
    /// The beginning of it, so many bytes.
    Part(usize),
    /// No further than here, where another mark begins.
    Not(usize),
}

impl Spelled {
    /// Follows `marks` through the answer to `prompt`.
    pub fn new(marks: &Marks, tokenizer: &Tokenizer, prompt: &[u32]) -> Spelled {
        let control = |(_, piece): (usize, &str)| {
            let token = tokenizer.find(piece.as_bytes())?;
            let is_control = tokenizer.is_control(token);
            is_control.then(|| (token, piece.to_string()))
        };
        let begins = [&marks.open, &marks.then, &marks.answer];
        let first = |text: &&String| pieces(text).first().copied().and_then(control);
        let openers = begins.iter().filter_map(first);
        let around = [&marks.open, &marks.close, &marks.then];
        let all = around.into_iter().flat_map(|text| pieces(text));
        let mut spelled = Spelled {
            end: ending(marks, tokenizer).to_string(),
            openers: openers.map(|(_, text)| text).collect(),
            around: all.filter_map(control).map(|(token, _)| token).collect(),
            ..Spelled::plain(marks)
        };
        let mut tail = Vec::new();
        for &token in &prompt[prompt.len().saturating_sub(PROMPT_TAIL)..] {
            tokenizer.append_piece(token, true, &mut tail);
        }
        spelled.look_at(&tail);
        spelled
    }

    /// Follows `marks`, of which none is a token.
    fn plain(marks: &Marks) -> Spelled {
        Spelled {
            marks: marks.clone(),
            end: marks.end.clone(),
            state: State::Start,
            held: Vec::new(),
            starts: Vec::new(),
            last: 0,
            before: 0,
            dropped: 0,
            openers: Vec::new(),
            around: Vec::new(),
        }
    }

    /// Goes on from what a prompt ends with, `tail`. It may have begun the
    /// reasoning, or ended it for a model that is not to think.
    fn look_at(&mut self, tail: &[u8]) {
        let Marks {
            open, close, then, ..
        } = &self.marks;
        let mark = |mark: &str, text: &[u8]| -> Option<usize> {
            let mut places = text.windows(mark.len().max(1));
            places.position(|text| text == mark.as_bytes())
        };
        // After the last mark that opens the reasoning.
        let mut thought = open.is_empty().then_some(tail);
        let mut rest = tail;
        while let Some(at) = mark(open, rest) {
            rest = &rest[at + open.len()..];
            thought = Some(rest);
        }
        if thought.is_some_and(|thought| open.is_empty() || thought.trim_ascii().is_empty()) {
            self.state = State::Reasoning;
            return;
        }
        // An empty thought, and what begins the answer after it, or a part of
        // that.
        let closed =
            thought.and_then(|thought| Some(&thought[mark(close, thought)? + close.len()..]));
        if let Some(rest) = closed {
            let rest: Vec<(u8, bool)> = rest
                .trim_ascii()
                .iter()
                .map(|&byte| (byte, false))
                .collect();
            match follow(then, &rest) {
                Follow::Whole(end) if end == rest.len() => self.state = State::Answer,
                Follow::Part(_) => {
                    self.state = State::Between;
                    self.held = rest;
                }
                _ => {}
            }
        }
        // A prompt may begin the answer without any thought.
        let answer = self.marks.answer.as_bytes();
        if !answer.is_empty() && tail.trim_ascii_end().ends_with(answer) {
            self.state = State::Answer;
            self.held.clear();
        }
    }

    /// Whether the model is thinking.
    pub fn reasoning(&self) -> bool {
        self.state == State::Reasoning
    }

    /// Whether the reasoning is over, or left out.
    pub fn is_closed(&self) -> bool {
        !matches!(self.state, State::Start | State::Reasoning)
    }

    /// Whether a mark before the answer is begun, or comes next for certain as it is
    /// a word after one.
    pub fn is_begun(&self) -> bool {
        let is_begun = self
            .held
            .iter()
            .any(|(byte, _)| !byte.is_ascii_whitespace());
        match self.state {
            State::Start => is_begun,
            State::Between => is_begun || begins_with_word(&self.marks.then),
            State::Reasoning | State::Answer | State::After => false,
        }
    }

    /// Whether such a mark can be nothing else, while the beginning of another may
    /// be that of the answer.
    pub fn within(&self) -> bool {
        let held: Vec<u8> = self.held.iter().map(|&(byte, _)| byte).collect();
        let held = held.trim_ascii_start();
        let mut openers = self.openers.iter();
        let is_control = openers.any(|text| held.starts_with(text.as_bytes()));
        let is_word = self.state == State::Between && begins_with_word(&self.marks.then);
        self.is_begun() && (is_control || is_word)
    }

    /// The tokens that a mark before the answer may begin with now, or that the one
    /// which is begun goes on with.
    pub fn next_tokens(&self, tokenizer: &Tokenizer) -> Vec<u32> {
        let marks = match self.state {
            State::Start => [&self.marks.open[..], &self.marks.answer],
            State::Between => [&self.marks.then, ""],
            State::Reasoning | State::Answer | State::After => return Vec::new(),
        };
        let token = |mark: &str| match follow(mark, &self.held) {
            Follow::Part(at) => first_token(mark[at..].trim_start(), tokenizer),
            Follow::Whole(_) | Follow::Not(_) => None,
        };
        marks.into_iter().filter_map(token).collect()
    }

    /// The control tokens in the marks around the reasoning.
    pub fn around(&self) -> &[u32] {
        &self.around
    }

    /// The marks before and after the reasoning.
    pub fn marks(&self) -> [&str; 2] {
        [&self.marks.open, &self.marks.close]
    }

    /// What the template writes between the reasoning and the answer.
    pub fn between(&self) -> &str {
        &self.marks.between
    }

    /// Adds the text of a token, `whole`, which is `shown` unless the token is a
    /// control token.
    pub fn push(&mut self, whole: &[u8], shown: bool) {
        self.last = self.held.len();
        self.before = self.starts.len();
        self.dropped = 0;
        self.starts.extend(shown.then_some(self.last));
        self.held.extend(whole.iter().map(|&byte| (byte, shown)));
    }

    /// Whether the last token is held back whole, as it may be part of a mark.
    pub fn is_unsure(&self) -> bool {
        self.last < self.held.len() && self.starts.last() == Some(&self.last)
    }

    /// Takes out of `waiting` what belongs to tokens that were held back, and that
    /// the last one showed to be no part of the answer.
    pub fn forget<T>(&self, waiting: &mut Vec<T>) {
        let from = waiting.len().saturating_sub(self.before);
        let to = waiting.len().min(from + self.dropped);
        waiting.drain(from..to);
    }

    /// The next text that is certain, and whether it is reasoning. Nothing when
    /// more has to be written first. Empty text says that a part has begun.
    pub fn next(&mut self) -> Option<(Vec<u8>, bool)> {
        loop {
            match self.state {
                State::Start => match follow(&self.marks.open, &self.held) {
                    Follow::Whole(end) => return Some(self.begin(State::Reasoning, end)),
                    Follow::Part(_) => return None,
                    Follow::Not(_) if self.marks.answer.is_empty() => self.state = State::Answer,
                    Follow::Not(_) => match follow(&self.marks.answer, &self.held) {
                        Follow::Whole(end) => return Some(self.begin(State::Answer, end)),
                        Follow::Part(_) => return None,
                        Follow::Not(_) => self.state = State::Answer,
                    },
                },
                State::Reasoning => match find(&self.marks.close, &self.held) {
                    // The text before the mark goes out first.
                    Ok(0) => {
                        let state = match self.marks.then.is_empty() {
                            true => State::Answer,
                            false => State::Between,
                        };
                        return Some(self.begin(state, self.marks.close.len()));
                    }
                    Err(0) => return None,
                    Ok(at) | Err(at) => {
                        if let Some(text) = self.take(at, true) {
                            return Some(text);
                        }
                    }
                },
                State::Between => match follow(&self.marks.then, &self.held) {
                    Follow::Whole(end) => return Some(self.begin(State::Answer, end)),
                    Follow::Part(_) => return None,
                    Follow::Not(from) => return Some(self.begin(State::Answer, from)),
                },
                State::Answer if self.end.is_empty() => {
                    return self.take(self.held.len(), false);
                }
                State::Answer => {
                    let marks = pieces(&self.end);
                    let found = find(marks.first().map_or("", |&(_, first)| first), &self.held);
                    // White space before the mark goes with it.
                    let (Ok(at) | Err(at)) = found;
                    let mut before = self.held[..at].iter();
                    let text = before.rposition(|(byte, _)| !byte.is_ascii_whitespace());
                    match text.map(|last| last + 1) {
                        Some(end) => {
                            if let Some(text) = self.take(end, false) {
                                return Some(text);
                            }
                        }
                        None if found.is_ok() => self.state = State::After,
                        None => return None,
                    }
                }
                State::After => match follow(&self.end, &self.held) {
                    // What comes now begins like the answer did, a call.
                    Follow::Whole(end) => {
                        self.skip(end);
                        self.state = State::Between;
                    }
                    Follow::Part(_) => return None,
                    Follow::Not(0) => {
                        self.state = State::Answer;
                        return self.take(self.held.len(), false);
                    }
                    Follow::Not(from) => return Some(self.begin(State::Answer, from)),
                },
            }
        }
    }

    /// What is left when the model writes no more.
    pub fn rest(&mut self) -> Option<(Vec<u8>, bool)> {
        // A mark that broke off is still none of the text.
        if self.within() || self.state == State::After {
            self.skip(self.held.len());
        }
        self.take(self.held.len(), self.reasoning())
    }

    /// Goes on with the part `state`, leaving out the first `end` bytes held.
    fn begin(&mut self, state: State, end: usize) -> (Vec<u8>, bool) {
        self.skip(end);
        self.state = state;
        (Vec::new(), state == State::Reasoning)
    }

    /// Leaves out the first `end` bytes held.
    fn skip(&mut self, end: usize) {
        self.held.drain(..end);
        let gone = |start: &&usize| **start < end.min(self.last);
        self.dropped += self.starts.iter().filter(gone).count();
        self.starts.retain(|&start| start >= end);
        self.starts.iter_mut().for_each(|start| *start -= end);
        self.last = self.last.saturating_sub(end);
    }

    /// Takes out the first `end` bytes held, as text of the part it is. Nothing
    /// if they show nothing.
    fn take(&mut self, end: usize, reasoning: bool) -> Option<(Vec<u8>, bool)> {
        let shown = self.held[..end].iter().filter(|(_, shown)| *shown);
        let text: Vec<u8> = shown.map(|&(byte, _)| byte).collect();
        let dropped = self.dropped;
        self.skip(end);
        if text.is_empty() {
            return None;
        }
        if !reasoning {
            self.dropped = dropped;
        }
        // The last token goes with this text, though some of it may be held.
        self.starts.clear();
        Some((text, reasoning))
    }
}

/// What a model writes after the answer before it ends, if that is a mark.
pub(super) fn ending<'m>(marks: &'m Marks, tokenizer: &Tokenizer) -> &'m str {
    let ends = |(_, piece): &&(usize, &str)| {
        let token = tokenizer.find(piece.as_bytes());
        token.is_some_and(|token| tokenizer.is_end(token))
    };
    let pieces = pieces(&marks.end);
    let end = pieces.iter().find(ends);
    let is_marked = pieces.first().is_some_and(|(_, piece)| is_mark(piece));
    let end = end.map_or(marks.end.len(), |&(end, _)| end);
    &marks.end[..if is_marked { end } else { 0 }]
}

/// Whether a mark's `text` begins with a word that belongs to the one before it.
fn begins_with_word(text: &str) -> bool {
    let first = pieces(text).first().map(|&(_, piece)| piece);
    first.is_some_and(|piece| !is_mark(piece))
}

/// The token that a model begins `text` with.
fn first_token(text: &str, tokenizer: &Tokenizer) -> Option<u32> {
    let fits = |token: &u32| {
        let mut piece = Vec::new();
        tokenizer.append_piece(*token, true, &mut piece);
        !piece.is_empty() && text.as_bytes().starts_with(&piece)
    };
    let token = tokenizer.encode(text, false, true).first().copied();
    // Some vocabularies put a space before every text.
    let longest = || {
        let mut ends = (1..=text.len())
            .rev()
            .filter(|&end| text.is_char_boundary(end));
        ends.find_map(|end| tokenizer.find(&text.as_bytes()[..end]))
    };
    token.filter(fits).or_else(longest)
}

/// Compares `text` with a mark. White space is passed over in both, since models
/// put marks on lines of their own.
fn follow(mark: &str, text: &[(u8, bool)]) -> Follow {
    let is_blank = |byte: &u8| byte.is_ascii_whitespace();
    let mut bytes = text
        .iter()
        .enumerate()
        .filter(|(_, (byte, _))| !is_blank(byte));
    let (mut from, mut end) = (0, 0);
    for (start, piece) in pieces(mark) {
        let wanted = piece.bytes().enumerate();
        for (count, (index, wanted)) in wanted.filter(|(_, byte)| !is_blank(byte)).enumerate() {
            let Some((at, &(byte, _))) = bytes.next() else {
                return Follow::Part(start + index);
            };
            // A word belongs to the mark before it.
            if count == 0 && is_mark(piece) {
                from = at;
            }
            if byte != wanted {
                return Follow::Not(from);
            }
            end = at + 1;
        }
    }
    Follow::Whole(end)
}

/// Where `mark` begins in `text`, or else how much of `text` is certain to be
/// before it.
fn find(mark: &str, text: &[(u8, bool)]) -> Result<usize, usize> {
    let fits = |at: &usize| {
        let mut both = text[*at..].iter().zip(mark.as_bytes());
        both.all(|((byte, _), wanted)| byte == wanted)
    };
    match (0..text.len()).find(fits) {
        Some(at) if text.len() - at >= mark.len() => Ok(at),
        Some(at) => Err(at),
        None => Err(text.len()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marks(open: &str, close: &str, then: &str, answer: &str, end: &str) -> Marks {
        Marks {
            open: open.to_string(),
            close: close.to_string(),
            then: then.to_string(),
            answer: answer.to_string(),
            end: end.to_string(),
            between: format!("{close}{then}"),
            call: String::new(),
        }
    }

    fn think() -> Marks {
        marks("<think>", "</think>", "", "", "")
    }

    fn granite() -> Marks {
        marks(
            "<think>",
            "</think>",
            "<response>",
            "<response>",
            "</response>",
        )
    }

    fn kimi() -> Marks {
        marks(
            "<|open|>think<|sep|>",
            "<|close|>",
            "think<|sep|><|open|>response<|sep|>",
            "<|open|>response<|sep|>",
            "<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>",
        )
    }

    fn solar() -> Marks {
        marks(
            "<|think|>",
            "<|end|>",
            "<|begin|>assistant<|content|>",
            "<|content|>",
            "<|end|>",
        )
    }

    /// One that follows `marks` after a prompt that ends with `tail`. Marks with bars
    /// are control tokens.
    fn after(marks: &Marks, tail: &str) -> Spelled {
        let mut spelled = Spelled::plain(marks);
        let first = |text: &String| {
            let first = pieces(text).first().map(|&(_, piece)| piece.to_string());
            first.filter(|piece| piece.starts_with("<|"))
        };
        let begins = [&marks.open, &marks.then, &marks.answer];
        spelled.openers = begins.into_iter().filter_map(first).collect();
        spelled.look_at(tail.as_bytes());
        spelled
    }

    /// What is shown as reasoning and as the answer when `text` is written so many
    /// letters at a time.
    fn sorted(mut spelled: Spelled, text: &str, size: usize) -> [String; 2] {
        let mut shown = [Vec::new(), Vec::new()];
        let mut add = |spelled: &mut Spelled, whole: &str, is_shown: bool| {
            spelled.push(whole.as_bytes(), is_shown);
            while let Some((text, reasoning)) = spelled.next() {
                shown[usize::from(!reasoning)].extend(text);
            }
        };
        for (_, piece) in pieces(text) {
            if piece.starts_with("<|") {
                add(&mut spelled, piece, false);
                continue;
            }
            let letters: Vec<char> = piece.chars().collect();
            for part in letters.chunks(size) {
                add(&mut spelled, &part.iter().collect::<String>(), true);
            }
        }
        if let Some((text, reasoning)) = spelled.rest() {
            shown[usize::from(!reasoning)].extend(text);
        }
        // The router leaves out what is blank at the start of a part.
        let [reasoning, answer] = shown.map(|text| String::from_utf8(text).unwrap());
        [
            reasoning.trim().to_string(),
            answer.trim_start().to_string(),
        ]
    }

    #[test]
    fn spelled_marks_tell_reasoning_from_the_answer() {
        for (marks, tail, text, reasoning, answer) in [
            (think(), "", "<think>\nHm.\n</think>\n\nYes.", "Hm.", "Yes."),
            // The prompt opened it, or has it closed already.
            (think(), "<think>\n", "Hm.</think>Yes.", "Hm.", "Yes."),
            (
                think(),
                "<think>\n\n</think>\n\n",
                "<think> is a tag.",
                "",
                "<think> is a tag.",
            ),
            // An answer without reasoning, one that begins like a mark, and one
            // that has a mark in it.
            (think(), "", "Yes.", "", "Yes."),
            (think(), "", "<table>1 < 2", "", "<table>1 < 2"),
            (think(), "", "Use <think>.", "", "Use <think>."),
            (
                think(),
                "",
                "\n <think>a <b </i></think>c",
                "a <b </i>",
                "c",
            ),
            // One that was cut.
            (think(), "", "<thin", "", "<thin"),
            (think(), "", "<think>Hm.</thi", "Hm.</thi", ""),
            (kimi(), "", "<|open|>think<|sep|>Hm.<|close|>thi", "Hm.", ""),
            (
                granite(),
                "",
                "<think>Hm.</think>\n<response>Yes, <b>.</response>",
                "Hm.",
                "Yes, <b>.",
            ),
            (granite(), "", "<think>Hm.</think>Yes.", "Hm.", "Yes."),
            (granite(), "", "<response>Yes.</response>", "", "Yes."),
            (
                kimi(),
                "<|open|>message role=\"assistant\"<|sep|>",
                "<|open|>think<|sep|>Hm.<|close|>think<|sep|><|open|>response<|sep|>Yes.\
                 <|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>",
                "Hm.",
                "Yes.",
            ),
            (
                kimi(),
                "",
                "<|open|>response<|sep|>Yes.<|close|>response<|sep|>",
                "",
                "Yes.",
            ),
            // The prompt may have begun the answer, all of it or a part.
            (
                kimi(),
                "<|open|>think<|sep|><|close|>think<|sep|><|open|>response<|sep|>",
                "Yes.",
                "",
                "Yes.",
            ),
            (
                kimi(),
                "<|open|>think<|sep|><|close|>think<|sep|>",
                "<|open|>response<|sep|>Yes.",
                "",
                "Yes.",
            ),
            (kimi(), "<|open|>response<|sep|>", "Yes.", "", "Yes."),
            (
                solar(),
                "<|begin|>assistant",
                "<|think|>Hm.<|end|><|begin|>assistant<|content|>Yes.<|end|>",
                "Hm.",
                "Yes.",
            ),
            (solar(), "", "<|content|>Yes.<|end|>", "", "Yes."),
            // Lines of its own for each mark, and white space that is the answer's.
            (
                granite(),
                "",
                "<think>\nHm.\n</think>\n<response>\nYes,\n\n yes.\n</response>",
                "Hm.",
                "Yes,\n\n yes.",
            ),
            // Thoughts of an earlier turn are over.
            (
                solar(),
                "<|think|>Hm.<|end|><|begin|>assistant<|content|>No.<|end|><|begin|>assistant",
                "<|think|>So.<|end|><|begin|>assistant<|content|>Yes.",
                "So.",
                "Yes.",
            ),
            (
                solar(),
                "<|think|><|end|><|begin|>assistant",
                "<|content|>Yes.<|end|>",
                "",
                "Yes.",
            ),
            // One that thinks from the start.
            (
                marks("", "[BEGIN FINAL RESPONSE]", "", "", "[END FINAL RESPONSE]"),
                "<|assistant|>\n",
                "Hm.\n[BEGIN FINAL RESPONSE]\nYes.\n[END FINAL RESPONSE]",
                "Hm.",
                "Yes.",
            ),
        ] {
            for size in [1, 2, 3, 100] {
                let got = sorted(after(&marks, tail), text, size);
                assert_eq!(got, [reasoning, answer], "{text} after {tail:?}, {size}");
            }
        }
    }

    /// A call that follows keeps its own marks. Control tokens are shown here, as
    /// they are where a call has them.
    #[test]
    fn what_is_no_answer_begins_with_its_own_mark() {
        let calls = |marks: &Marks, text: &str| {
            let mut spelled = after(marks, "");
            let mut answer = Vec::new();
            for (_, piece) in pieces(text) {
                let is_shown = piece.contains("tool") || piece.contains("open");
                spelled.push(piece.as_bytes(), is_shown || !piece.starts_with("<|"));
                while let Some((text, reasoning)) = spelled.next() {
                    if !reasoning {
                        answer.extend(text);
                    }
                }
            }
            String::from_utf8(answer).unwrap()
        };
        // Right after the reasoning, or after what was said.
        let thought = "<|open|>think<|sep|>Hm.<|close|>think<|sep|>";
        let call = "<|open|>tools<|sep|>";
        assert_eq!(
            calls(&kimi(), &format!("{thought}{call}{{}}")),
            "<|open|>tools{}"
        );
        let said = format!("{thought}<|open|>response<|sep|>Look.<|close|>response<|sep|>{call}");
        assert_eq!(calls(&kimi(), &said), "Look.<|open|>tools");
        let thought = "<|think|>Hm.<|end|><|begin|>assistant";
        let call = "<|tool_calls|>{}";
        assert_eq!(calls(&solar(), &format!("{thought}{call}")), call);
        let said = format!("{thought}<|content|>Look.<|end|><|begin|>assistant{call}");
        assert_eq!(calls(&solar(), &said), format!("Look.{call}"));
    }

    #[test]
    fn a_grammar_waits_for_the_marks() {
        let push = |spelled: &mut Spelled, text: &str, shown: bool| {
            spelled.push(text.as_bytes(), shown);
            while spelled.next().is_some() {}
        };
        let mut spelled = after(&kimi(), "");
        assert!(!spelled.within() && !spelled.is_begun());
        for (text, shown, within, reasoning) in [
            ("<|open|>", false, true, false),
            ("think", true, true, false),
            ("<|sep|>", false, false, true),
            ("Hm.", true, false, true),
            // Its name has to follow, and the answer's own mark may.
            ("<|close|>", false, true, false),
            ("think", true, true, false),
            ("<|sep|>", false, true, false),
            ("<|open|>", false, true, false),
            ("response", true, true, false),
            ("<|sep|>", false, false, false),
        ] {
            push(&mut spelled, text, shown);
            let now = (spelled.within(), spelled.reasoning());
            assert_eq!(now, (within, reasoning), "{text}");
            assert_eq!(spelled.is_begun(), within, "{text}");
        }
        // Letters of a mark may be the grammar's.
        let mut spelled = after(&think(), "");
        push(&mut spelled, "<th", true);
        assert!(!spelled.within() && spelled.is_begun());
    }

    /// The tokens of `tokens` that came out with the answer, and those that still
    /// wait for it.
    fn waiting<'t>(marks: &Marks, tokens: &[&'t str]) -> [Vec<&'t str>; 2] {
        let mut spelled = after(marks, "");
        let (mut shown, mut waiting) = (Vec::new(), Vec::new());
        for &token in tokens {
            spelled.push(token.as_bytes(), true);
            let mut is_answer = false;
            while let Some((text, reasoning)) = spelled.next() {
                is_answer |= !text.is_empty() && !reasoning;
            }
            spelled.forget(&mut waiting);
            if spelled.is_unsure() || is_answer {
                waiting.push(token);
            }
            if is_answer {
                shown.append(&mut waiting);
            }
        }
        [shown, waiting]
    }

    #[test]
    fn tokens_of_marks_are_told_from_those_of_the_answer() {
        let thought = ["<", "think", ">", "a", "<", "b", " </", "think", ">"];
        for (marks, tokens, shown) in [
            (
                think(),
                &["\n\n", "Yes", " <", "b"][..],
                &["\n\n", "Yes", " <", "b"][..],
            ),
            (granite(), &["\n", "<", "b", ">"], &["<", "b", ">"]),
            (
                granite(),
                &[
                    "<",
                    "response",
                    ">",
                    "Yes",
                    ".</",
                    "b",
                    "<",
                    "/response",
                    ">",
                ],
                &["Yes", ".</", "b"],
            ),
        ] {
            let all = [&thought, tokens].concat();
            assert_eq!(
                waiting(&marks, &all),
                [shown.to_vec(), Vec::new()],
                "{tokens:?}"
            );
            // The same without a thought, but for blanks before the answer's mark.
            let [alone, rest] = waiting(&marks, tokens);
            assert!(alone.ends_with(shown) && rest.is_empty(), "{alone:?}");
        }
        // One that broke off waits for the end.
        assert_eq!(waiting(&think(), &["<", "th"])[1], ["<", "th"]);
    }
}
