//! The parts that Fish Audio's models say a text in. Such a text may be long,
//! and several people may speak in it, each after a tag of their own:
//! `<|speaker:0|> Did you hear? <|speaker:1|> [laughs] No.`
//!
//! A part is what the model says at once, about 20 seconds of speech. It ends
//! where a sentence does, and the parts before it go into its prompt, which
//! keeps the voices the same. Fish S2 Pro and Drama 3 differ in how many may
//! speak in one ([`Style`]).

use std::ops::Range;

use crate::error::{Error, Result};

/// How long a part of a text may be in bytes (`DRAMA3_CHUNK_BYTES` in Fish
/// Audio's `chunking.py`, `max_bytes` in its `group_turns_into_batches`).
pub(super) const PART_BYTES: usize = 300;

/// How a model takes the turns of a text.
#[derive(Clone, Copy, Debug)]
pub(super) struct Style {
    /// The last speaker there is a tag for.
    pub last: u32,
    /// What stands between a tag and the words after it.
    pub gap: &'static str,
    /// How many turns a part may have, and how many different speakers.
    pub turns: usize,
    pub speakers: usize,
    /// The longest turn in bytes that stays in one part.
    pub whole: usize,
    /// Whether the space after a turn goes.
    pub trims: bool,
}

impl Style {
    /// The speaker of the tag that `text` starts with, and the tag's length.
    pub fn tag_at(&self, text: &str) -> Option<(u32, usize)> {
        let digits = text.strip_prefix("<|speaker:")?;
        let end = digits.find("|>")?;
        let number = &digits[..end];
        let canonical = number == "0" || !number.starts_with('0');
        let plain = number.bytes().all(|b| b.is_ascii_digit());
        let speaker = number.parse().ok()?;
        (plain && canonical && speaker <= self.last)
            .then_some((speaker, "<|speaker:".len() + end + "|>".len()))
    }

    /// An error where `text` has a speaker tag that the model does not know.
    pub fn check_tags(&self, text: &str) -> Result<()> {
        let mut rest = text;
        while let Some(at) = rest.find("<|speaker") {
            rest = &rest[at..];
            let Some((_, len)) = self.tag_at(rest) else {
                let tag: String = rest.chars().take(20).collect();
                return Err(Error::invalid(format!(
                    "'{tag}' is no speaker: there are <|speaker:0|> to <|speaker:{}|>",
                    self.last
                )));
            };
            rest = &rest[len..];
        }
        Ok(())
    }

    /// The parts that `text` is spoken in, in order (`split_drama3_text`, and
    /// `group_turns_into_batches` for Fish S2 Pro). One without tags is cut by
    /// its length alone. In one with tags, what each speaker says is a line
    /// of its own that starts with the tag, long ones cut further. What comes
    /// before the first tag is speaker 0's. A part ends where another line
    /// would make it too long, or bring in one turn or speaker too many.
    pub fn parts(&self, text: &str) -> Vec<String> {
        if !text.contains("<|speaker:") {
            return self.pieces(text);
        }
        let mut lines = Vec::new();
        let (mut speaker, mut rest) = (0, text);
        loop {
            let next = rest.find("<|speaker:");
            let said = &rest[..next.unwrap_or(rest.len())];
            for piece in self.pieces(said) {
                let piece = if self.trims { piece.trim_end() } else { &piece };
                lines.push((speaker, format!("<|speaker:{speaker}|>{}{piece}", self.gap)));
            }
            let Some((number, len)) = next.and_then(|at| self.tag_at(&rest[at..])) else {
                break;
            };
            speaker = number;
            rest = &rest[said.len() + len..];
        }
        let mut parts: Vec<String> = Vec::new();
        let (mut speakers, mut turns, mut size) = (Vec::new(), 0, 0);
        for (speaker, line) in lines {
            let new = !speakers.contains(&speaker);
            let too_many = turns >= self.turns || (new && speakers.len() >= self.speakers);
            match parts.last_mut() {
                Some(part) if !too_many && size + line.len() <= PART_BYTES => {
                    part.push('\n');
                    part.push_str(&line);
                }
                _ => {
                    parts.push(line.clone());
                    speakers.clear();
                    (turns, size) = (0, 0);
                }
            }
            if !speakers.contains(&speaker) {
                speakers.push(speaker);
            }
            turns += 1;
            size += line.len();
        }
        parts
    }

    /// What someone says, whole where it is short enough.
    fn pieces(&self, said: &str) -> Vec<String> {
        match said.len() <= self.whole && !said.trim().is_empty() {
            true => vec![said.to_string()],
            false => cut(said, PART_BYTES),
        }
    }
}

/// Cuts `text` into parts of at most `length` bytes (`split_by_length`): at
/// the ends of sentences, a longer sentence at its commas, then at its
/// spaces, and then anywhere. What [`protected`] finds stays whole, however
/// long it is.
pub(super) fn cut(text: &str, length: usize) -> Vec<String> {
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
fn protected(text: &str, from: usize) -> Option<Range<usize>> {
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
    use super::super::{drama3, fish};
    use super::*;

    const DRAMA3: Style = drama3::STYLE;
    const FISH: Style = fish::STYLE;

    // The cases of Fish Audio's own tests (`tests/test_drama3_chunking.py`).

    #[test]
    fn short_texts_are_one_part() {
        assert_eq!(cut("  Hello there.  ", 300), ["  Hello there.  "]);
        assert!(cut(" \n ", 300).is_empty());
        assert_eq!(DRAMA3.parts("Hello."), ["Hello."]);
        assert!(DRAMA3.parts("  ").is_empty());
        assert!(FISH.parts("  ").is_empty());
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
            DRAMA3.parts(text),
            [
                "<|speaker:0|> A1\n<|speaker:1|> B1\n<|speaker:0|> A2\n<|speaker:2|> C1",
                "<|speaker:3|> D1",
            ]
        );
        assert_eq!(
            DRAMA3.parts("intro <|speaker:1|>Hi<|speaker:2|> Yo"),
            ["<|speaker:0|> intro \n<|speaker:1|> Hi\n<|speaker:2|>  Yo"]
        );
    }

    #[test]
    fn long_lines_are_cut_and_keep_their_tag() {
        let long = "This sentence is long enough. ".repeat(25);
        let parts = DRAMA3.parts(&format!("<|speaker:4|>{long}<|speaker:4|>Short."));
        assert!(parts.len() > 2);
        let lines = parts.iter().flat_map(|part| part.split('\n'));
        assert!(lines.clone().all(|line| line.starts_with("<|speaker:4|> ")));
        assert!(parts.last().unwrap().ends_with("Short."));
        assert!(parts.iter().all(|part| part.len() <= PART_BYTES + 20));
    }

    #[test]
    fn fish_groups_five_turns() {
        // Six turns of two speakers, the tags right before the words.
        let text = "<|speaker:0|>A1\n<|speaker:1|>B1 <|speaker:0|>A2<|speaker:1|>B2\
                    <|speaker:0|>A3<|speaker:1|>B3";
        assert_eq!(
            FISH.parts(text),
            [
                "<|speaker:0|>A1\n<|speaker:1|>B1\n<|speaker:0|>A2\n<|speaker:1|>B2\n\
                 <|speaker:0|>A3",
                "<|speaker:1|>B3",
            ]
        );
        // A turn that an answer has room for stays whole, but goes alone. A
        // longer one is cut.
        let sentence = "This sentence is long enough. ";
        let whole = sentence.repeat(18);
        let parts = FISH.parts(&format!("<|speaker:7|>Hi.<|speaker:8|>{whole}"));
        assert_eq!(
            parts,
            [
                "<|speaker:7|>Hi.".to_string(),
                format!("<|speaker:8|>{}", whole.trim())
            ]
        );
        assert_eq!(FISH.parts(whole.trim()), [whole.trim()]);
        let parts = FISH.parts(&sentence.repeat(50));
        assert_eq!(parts.len(), 5);
        assert!(
            parts
                .iter()
                .all(|part| part.len() <= PART_BYTES && part.ends_with('.'))
        );
    }
}
