//! The tokenizer of PLaMo 2 and 3: of all the ways to cover the text with
//! tokens, the one whose token scores add up highest.
//!
//! The best way to cover what is left of the text is found for every
//! character, from the end. Scores are integers, ten thousandths, and of two
//! ways that score the same the one with the longer first token wins. A
//! character that no token covers is spelled in bytes, at a score below any
//! token's.
//!
//! PLaMo 3 cuts the text into segments first: at markup of its own, around
//! runs of the same character, and at a character kept for that.
//!
//! llama.cpp finds the tokens that start at a character with an automaton
//! over every suffix of every token. Here they are looked up, longest last,
//! which takes no memory of its own. The results are the same, down to what
//! a token does whose score is that of an unknown character: it hides
//! shorter tokens at its place, and what comes before it is tokenized as if
//! the text ended there.

use super::vocab::{HASH_SEED, hash_more};
use super::{Tokenizer, attr, parse_byte_token, unicode};

/// The score of a character spelled in bytes, and the one that a token must
/// be above to be used.
const UNKNOWN_SCORE: i32 = -10_000_000;
const INVALID_SCORE: i32 = -20_000_000;

/// What a text is cut at, and never part of a token (PLaMo 3).
const BOUNDARY: char = '\u{EE00}';

/// What the tokenizer needs beside the vocabulary.
pub(super) struct Plamo {
    /// The token of every byte.
    bytes: [u32; 256],
    /// For each byte, the length of the longest token that starts with it.
    longest: [u32; 256],
    /// Texts are cut into segments first (PLaMo 3).
    segments: bool,
}

impl Plamo {
    /// Gathers what the tokenizer needs from the vocabulary: every token's
    /// text and attributes, in order. `None` when a byte has no token.
    pub fn new<'a>(tokens: impl Iterator<Item = (&'a [u8], u8)>, segments: bool) -> Option<Plamo> {
        let mut bytes = [None; 256];
        let mut longest = [0; 256];
        for (id, (text, flags)) in tokens.enumerate() {
            if flags & attr::BYTE != 0 {
                if let Some(byte) = parse_byte_token(text) {
                    bytes[byte as usize] = Some(id as u32);
                }
            } else if let Some(&first) = text.first() {
                let longest = &mut longest[first as usize];
                *longest = (*longest).max(text.len() as u32);
            }
        }
        Some(Plamo {
            bytes: bytes
                .into_iter()
                .collect::<Option<Vec<u32>>>()?
                .try_into()
                .ok()?,
            longest,
            segments,
        })
    }
}

/// The best way found to cover the text from a character on.
#[derive(Clone, Copy)]
struct Best {
    /// Minus the sum of its scores.
    cost: i64,
    /// The token it starts with, and the characters that covers. `None` for
    /// one character in bytes.
    token: Option<u32>,
    chars: usize,
}

impl Tokenizer {
    /// Appends the tokens of `text` to `out`.
    pub(super) fn encode_plamo(&self, plamo: &Plamo, text: &str, out: &mut Vec<u32>) {
        if plamo.segments {
            for segment in segments(text) {
                self.encode_plamo_segment(plamo, segment, out);
            }
        } else {
            let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);
            self.encode_plamo_segment(plamo, text, out);
        }
    }

    /// The score of a token in ten thousandths. `None` for one that text is
    /// never made of.
    fn plamo_score(&self, id: u32) -> Option<i32> {
        if self.attrs[id as usize] & attr::BYTE != 0 {
            return None;
        }
        let score = self.scores[id as usize];
        let rounded = (score as f64 * 1e4).round() as i32;
        (score.is_finite() && rounded > INVALID_SCORE).then_some(rounded)
    }

    /// Appends the tokens of one segment to `out`.
    fn encode_plamo_segment(&self, plamo: &Plamo, text: &str, out: &mut Vec<u32>) {
        let bytes = text.as_bytes();
        // Where each character starts, and the end.
        let mut starts: Vec<usize> = text.char_indices().map(|(at, _)| at).collect();
        let n = starts.len();
        starts.push(bytes.len());

        let nothing = Best {
            cost: 1 << 60,
            token: None,
            chars: 1,
        };
        let mut best = vec![nothing; n + 1];
        best[n].cost = 0;
        // The tokens that start at a character, shortest first, and the
        // character they must end before.
        let mut found: Vec<(usize, u32, i32)> = Vec::new();
        let mut limit = n;
        for at in (0..n).rev() {
            let start = starts[at];
            let longest = plamo.longest[bytes[start] as usize] as usize;
            found.clear();
            let mut hash = HASH_SEED;
            for end in at + 1..=limit {
                if starts[end] - start > longest {
                    break;
                }
                hash = hash_more(hash, &bytes[starts[end - 1]..starts[end]]);
                let piece = &bytes[start..starts[end]];
                let id = self
                    .token_index
                    .find(&self.tokens, hash, |candidate| candidate == piece);
                if let Some((id, score)) = id.and_then(|id| Some((id, self.plamo_score(id)?))) {
                    found.push((end - at, id, score));
                }
            }
            let mut hidden = false;
            for &(chars, id, score) in found.iter().rev() {
                let cost = best[at + chars].cost - score as i64;
                if cost < best[at].cost {
                    best[at] = Best {
                        cost,
                        token: Some(id),
                        chars,
                    };
                }
                if score == UNKNOWN_SCORE {
                    hidden = true;
                    break;
                }
            }
            if hidden {
                // Nothing goes on from here, and the character before it has
                // no token at all.
                limit = at.saturating_sub(1);
                continue;
            }
            let cost = best[at + 1].cost - UNKNOWN_SCORE as i64;
            if cost < best[at].cost {
                best[at] = Best { cost, ..nothing };
            }
        }

        let mut at = 0;
        while at < n {
            match best[at].token {
                Some(id) => out.push(id),
                None => {
                    let character = &bytes[starts[at]..starts[at + 1]];
                    out.extend(character.iter().map(|&byte| plamo.bytes[byte as usize]));
                }
            }
            at += best[at].chars;
        }
    }
}

/// Cuts a text into what PLaMo 3 tokenizes on its own.
fn segments(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let is = |at: usize, c: char| chars.get(at).is_some_and(|&(_, other)| other == c);
    let mut cut = vec![false; n + 1];

    // Markup: `<|plamo:...|>`.
    let prefix: Vec<char> = "<|plamo:".chars().collect();
    let mut at = 0;
    while at + prefix.len() <= n {
        if !prefix.iter().enumerate().all(|(i, &c)| is(at + i, c)) {
            at += 1;
            continue;
        }
        let body = at + prefix.len();
        let mut end = body;
        while end < n && end - body < 64 {
            let c = chars[end].1;
            if c == '|' || ('\u{1C}'..='\u{1F}').contains(&c) || unicode::is_whitespace(c) {
                break;
            }
            end += 1;
        }
        if is(end, '|') && is(end + 1, '>') {
            cut[at] = true;
            cut[end + 2] = true;
            at = end + 2;
        } else {
            at += 1;
        }
    }

    // Four or more of the same character, or two spaces. A run ends where
    // markup begins.
    let mut at = 0;
    while at < n {
        let c = chars[at].1;
        let mut end = at + 1;
        while is(end, c) && !cut[end] {
            end += 1;
        }
        let run = end - at;
        if (c != '\n' && run >= 4) || (c == ' ' && run >= 2) {
            cut[at] = true;
            cut[end] = true;
        }
        at = end;
    }

    let byte = |at: usize| chars.get(at).map_or(text.len(), |&(byte, _)| byte);
    let mut parts = Vec::new();
    let mut start = 0;
    for end in 0..=n {
        let boundary = is(end, BOUNDARY);
        if end == n || cut[end] || boundary {
            if start < end {
                parts.push(&text[byte(start)..byte(end)]);
            }
            start = end + usize::from(boundary);
        }
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texts_are_cut_at_markup_and_around_runs() {
        assert_eq!(segments(""), [""; 0]);
        assert_eq!(segments("a b"), ["a b"]);
        assert_eq!(segments("a  b"), ["a", "  ", "b"]);
        assert_eq!(segments("aaab"), ["aaab"]);
        assert_eq!(segments("xaaaab"), ["x", "aaaa", "b"]);
        // Line feeds do not count as a run.
        assert_eq!(segments("a\n\n\n\n\nb"), ["a\n\n\n\n\nb"]);
        assert_eq!(
            segments("hi<|plamo:op|>there<|plamo:|>"),
            ["hi", "<|plamo:op|>", "there", "<|plamo:|>"]
        );
        // Not markup: a space inside, or no end.
        assert_eq!(segments("<|plamo:o p|>"), ["<|plamo:o p|>"]);
        assert_eq!(segments("<|plamo:op|"), ["<|plamo:op|"]);
        assert_eq!(segments("a\u{EE00}b\u{EE00}"), ["a", "b"]);
        // Markup splits a run.
        assert_eq!(
            segments("<|plamo:a|><<<<"),
            ["<|plamo:a|>", "<<<<"],
            "a run after markup"
        );
    }
}
