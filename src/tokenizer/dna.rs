//! The tokenizer of the Carbon models, Hugging Face's `HybridDNATokenizer`:
//! DNA between `<dna>` and `</dna>` is cut into pieces of six bases, each a
//! token of its own, and everything else is byte-level BPE.
//!
//! The pieces have a mark at the end of their text in the vocabulary, which
//! tells `CCCCCC` the piece from `CCCCCC` the word. It is no part of what they
//! write. Everything here follows llama.cpp, which follows the original.

use std::borrow::Cow;

use super::{Tokenizer, unicode};

/// What ends the text of a piece of DNA in a vocabulary.
const MARK: &str = "\u{E000}";

/// What stands around DNA in a text.
const OPEN: &str = "<dna>";
const CLOSE: &str = "</dna>";

/// Bases in a piece.
const PIECE: usize = 6;

/// The letters for one of several bases, and the four bases themselves.
const CODES: &[u8] = b"ACGTRYSWKMBDHVN";

/// The tokens of a vocabulary with pieces of DNA.
pub(super) struct Dna {
    begin: u32,
    end: u32,
    /// What stands for a piece with a letter that is no base.
    unknown: u32,
    /// What fills up the last piece: `A`, or `N` in vocabularies that have
    /// tokens for that.
    fill: char,
    /// Whether DNA is found in plain text too, and gets its tags.
    finds: bool,
}

impl Dna {
    /// The tokens of `tokenizer`, or none where a tag is missing. The text is
    /// all BPE then.
    pub fn new(tokenizer: &Tokenizer, finds: bool) -> Option<Dna> {
        let find = |text: &str| tokenizer.find(text.as_bytes());
        let filled = find(&format!("ANNNNN{MARK}")).is_some();
        Some(Dna {
            begin: find(OPEN)?,
            end: find(CLOSE)?,
            unknown: find("<oov>")?,
            fill: if filled { 'N' } else { 'A' },
            finds,
        })
    }
}

/// What a piece of DNA writes: its bases, without the mark and without what
/// filled it up. `None` for the text of any other token.
pub(super) fn bases(text: &[u8]) -> Option<&[u8]> {
    let piece = text.strip_suffix(MARK.as_bytes())?;
    if piece.is_empty() {
        return None;
    }
    let last = piece.iter().rposition(|&letter| letter != b'N');
    Some(last.map_or(piece, |last| &piece[..=last]))
}

impl Tokenizer {
    /// Tokenizes text that may have DNA in it.
    pub(super) fn encode_with_dna(&self, dna: &Dna, text: &str, out: &mut Vec<u32>) {
        let mut rest = text;
        while !rest.is_empty() {
            let (start, end) = (rest.find(OPEN), rest.find(CLOSE));
            match (start, end) {
                // What comes before an end that has no beginning is DNA.
                (_, Some(end)) if start.is_none_or(|start| end < start) => {
                    self.encode_bases(dna, &rest[..end], (false, true), out);
                    rest = &rest[end + CLOSE.len()..];
                }
                (Some(start), _) => {
                    self.encode_plain(dna, &rest[..start], out);
                    let inside = start + OPEN.len();
                    // Without an end, the rest of the text is DNA.
                    let stop = end.unwrap_or(rest.len());
                    self.encode_bases(dna, &rest[inside..stop], (true, end.is_some()), out);
                    rest = end.map_or("", |end| &rest[end + CLOSE.len()..]);
                }
                (None, _) => return self.encode_plain(dna, rest, out),
            }
        }
    }

    /// Tokenizes text without tags. Where the model wants it, DNA in it is
    /// read as if it had them: six bases or more in a row, or twelve letters
    /// of which at most a fifth stand for one of several bases.
    fn encode_plain(&self, dna: &Dna, text: &str, out: &mut Vec<u32>) {
        if !dna.finds {
            return self.encode_bpe(text, out);
        }
        let text = join_groups(text);
        let letters = text.as_bytes();
        let is_code = |letter: &u8| CODES.contains(&letter.to_ascii_uppercase());
        let (mut done, mut at) = (0, 0);
        while at < letters.len() {
            let len = letters[at..].iter().take_while(|&c| is_code(c)).count();
            let run = &letters[at..at + len];
            let unsure = run.iter().filter(|c| !is_base(c.to_ascii_uppercase()));
            let wanted = match unsure.count() {
                0 => len >= 6,
                unsure => len >= 12 && 5 * unsure <= len,
            };
            if wanted {
                self.encode_bpe(&text[done..at], out);
                self.encode_bases(dna, &text[at..at + len], (true, true), out);
                done = at + len;
            }
            at += len.max(1);
        }
        self.encode_bpe(&text[done..], out);
    }

    /// Tokenizes DNA: a token for each six letters, of either case, between
    /// the tags that `tags` asks for.
    fn encode_bases(&self, dna: &Dna, text: &str, tags: (bool, bool), out: &mut Vec<u32>) {
        if tags.0 {
            out.push(dna.begin);
        }
        let letters: Vec<char> = text.trim_matches(unicode::is_whitespace).chars().collect();
        for piece in letters.chunks(PIECE) {
            let mut text: String = piece.iter().map(char::to_ascii_uppercase).collect();
            let known = text.bytes().all(is_base);
            for _ in piece.len()..PIECE {
                text.push(dna.fill);
            }
            text.push_str(MARK);
            let token = self.find(text.as_bytes()).filter(|_| known);
            out.push(token.unwrap_or(dna.unknown));
        }
        if tags.1 {
            out.push(dna.end);
        }
    }
}

/// Whether a letter is one of the four bases.
fn is_base(letter: u8) -> bool {
    matches!(letter, b'A' | b'C' | b'G' | b'T')
}

/// `text` with DNA that is written in groups put together: at least six
/// groups of one to five capital letters, with spaces or tabs between them,
/// that hold twelve bases and touch no other letter.
fn join_groups(text: &str) -> Cow<'_, str> {
    let letters = text.as_bytes();
    let is_blank = |letter: &u8| matches!(letter, b' ' | b'\t');
    let touches = |at: usize| letters.get(at).is_some_and(u8::is_ascii_alphabetic);
    let count = |from: usize, most: usize, is: &dyn Fn(&u8) -> bool| {
        letters[from..]
            .iter()
            .take(most)
            .take_while(|c| is(c))
            .count()
    };
    let (mut out, mut done, mut at) = (String::new(), 0, 0);
    while at < letters.len() {
        if !is_base(letters[at]) || at > 0 && touches(at - 1) {
            at += 1;
            continue;
        }
        // The end of the last group that may be one, after six of them.
        let (mut end, mut group, mut groups) = (None, at, 1);
        loop {
            let after = group + count(group, 5, &|&letter| is_base(letter));
            if after == group {
                break;
            }
            if groups >= 6 && !touches(after) {
                end = Some(after);
            }
            let next = after + count(after, usize::MAX, &is_blank);
            if next == after {
                break;
            }
            (group, groups) = (next, groups + 1);
        }
        let Some(end) = end else {
            at += 1;
            continue;
        };
        let bases = text[at..end].split([' ', '\t']).collect::<String>();
        if bases.len() >= 12 {
            out.push_str(&text[done..at]);
            out.push_str(&bases);
            done = end;
        }
        at = end;
    }
    if done == 0 {
        return Cow::Borrowed(text);
    }
    out.push_str(&text[done..]);
    Cow::Owned(out)
}
