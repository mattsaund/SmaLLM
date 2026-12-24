//! Texts for Reverb: in the letters it learned to read, how long they take to
//! say, and where a long one is cut.
//!
//! Reverb's own code has a library, Verbalis, that makes a text look like the
//! transcripts the model learned from. It writes numbers, dates and units as
//! words, and quotes, dashes and dots in one form each. [`prepare`] does the
//! second. Numbers stay digits, which the model reads less surely.
//!
//! The model does not say how long a speech is. It is told: Reverb's code
//! weighs the letters of a text, and gives it as many frames for each as the
//! voice took in its recording ([`Pace`], after `estimate_frames` and
//! `split_text` in `reverb_tts/text.py`).

use crate::tokenizer::major_class;

/// The frames of a text that is spoken at once, 30 seconds. A longer one is
/// cut into parts of about [`PART`].
const LONGEST: usize = 750;
const PART: usize = 375;

/// The frames below which a text gets more time than its letters ask for.
const SHORT: f64 = 50.0;

/// The dashes besides the hyphen: em, en and figure dashes and the bar.
const DASHES: [char; 4] = ['\u{2014}', '\u{2013}', '\u{2012}', '\u{2015}'];

/// `text` in the characters of the transcripts that Reverb learned from: one
/// form of quotes, of apostrophes, of dashes and of three dots, no brackets,
/// and one space at most, none of them before a comma or a full stop.
pub(super) fn prepare(text: &str) -> String {
    let mut plain = Vec::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\u{2026}' => plain.extend(['.'; 3]),
            '\u{ab}' | '\u{bb}' | '\u{201c}'..='\u{201f}' | '\u{2dd}' => plain.push('"'),
            '\u{2018}'..='\u{201b}' | '\u{b4}' | '`' | '\u{2bc}' => plain.push('\''),
            // They take no room, and say nothing.
            '\u{200b}'..='\u{200d}' | '\u{feff}' => {}
            _ => plain.push(c),
        }
    }
    let mut text = without_spaces_before_marks(&with_plain_dashes(&plain));
    text.retain(|c| !"()[]{}".contains(c));
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `text` with a hyphen for each dash: alone inside a word or between two
/// numbers, and with a space on each side elsewhere, where a run of dashes is
/// one. Two hyphens and more are a dash, and one is only a hyphen.
fn with_plain_dashes(text: &[char]) -> Vec<char> {
    let is_word = |c: &char| c.is_alphanumeric() || *c == '_';
    let is_digit = |c: Option<&char>| c.is_some_and(char::is_ascii_digit);
    let is_dash = |c: &&char| **c == '-' || DASHES.contains(c);
    let spaces = |from: usize| {
        text[from..]
            .iter()
            .take_while(|c| c.is_whitespace())
            .count()
    };
    let mut out: Vec<char> = Vec::with_capacity(text.len());
    let mut at = 0;
    while let Some(c) = text.get(at) {
        let hyphens = text[at..].iter().take_while(|&&c| c == '-').count();
        let long = DASHES.contains(c);
        if !long && hyphens < 2 {
            out.push(*c);
            at += 1;
            continue;
        }
        let mut end = at + if long { 1 } else { hyphens };
        let (before, after) = (out.last(), text.get(end));
        let numbers = is_digit(before) && is_digit(after);
        // An em dash or two hyphens before a whole word are a pause, and
        // before a shorter part they belong to the word.
        let letters = text[end..].iter().take_while(|c| c.is_alphabetic()).count();
        let pause = match c {
            '\u{2014}' => is_digit(after) || letters >= 3,
            _ => end - at >= 2 && letters >= 4,
        };
        let inside = before.is_some_and(is_word) && after.is_some_and(is_word);
        if inside && (numbers || !pause) {
            out.push('-');
            at = end;
            continue;
        }
        while out.last().is_some_and(|c| c.is_whitespace()) {
            out.pop();
        }
        loop {
            let next = end + spaces(end);
            match text[next..].iter().take_while(is_dash).count() {
                0 => break end = next,
                more => end = next + more,
            }
        }
        match is_digit(out.last()) && is_digit(text.get(end)) {
            true => out.push('-'),
            false => out.extend([' ', '-', ' ']),
        }
        at = end;
    }
    out
}

/// `text` without the spaces before a mark that belongs to the word before
/// them. Three dots may stand by themselves, and a point may begin a number.
fn without_spaces_before_marks(text: &[char]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    while let Some(&c) = text.get(at) {
        if !c.is_whitespace() {
            out.push(c);
            at += 1;
            continue;
        }
        let run = text[at..].iter().take_while(|c| c.is_whitespace());
        let line_ends = run.clone().any(|&c| c == '\n');
        at += run.count();
        let closes = match text[at..] {
            [',' | '!' | '?' | ';' | ':', ..] => true,
            ['.', '.', '.', ..] => false,
            ['.', next, ..] => !next.is_ascii_digit(),
            ['.'] => true,
            _ => false,
        };
        if line_ends || !closes {
            out.push(' ');
        }
    }
    out
}

/// How long `text` takes to say, counted in tenths of a letter: a digit takes
/// as long as a short word, and spaces and marks take less than a letter.
/// Whole numbers add up without rounding, and a frame more or less would
/// change all of a speech.
fn weight(text: &str) -> u64 {
    text.chars().map(weight_of).sum()
}

fn weight_of(c: char) -> u64 {
    match major_class(c) {
        'Z' => 2,
        'M' => 0,
        'P' | 'S' => 5,
        'N' => 35,
        _ => 10,
    }
}

/// How fast a voice speaks: the letters that it says in a frame, by their
/// weight.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pace(f64);

impl Pace {
    /// The pace of a voice that says `text` in `frames` frames.
    pub fn of(text: &str, frames: usize) -> Pace {
        Pace(weight(text).max(2) as f64 / 10.0 / frames.max(1) as f64)
    }

    /// The frames that `text` takes, one at least.
    pub fn frames(self, text: &str) -> usize {
        self.frames_of(weight(text))
    }

    /// The frames of a text of this weight.
    fn frames_of(self, weight: u64) -> usize {
        let frames = weight as f64 / 10.0 / self.0;
        let frames = match frames < SHORT {
            true => SHORT * (frames / SHORT).cbrt(),
            false => frames,
        };
        (frames as usize).max(1)
    }

    /// `text` in the parts that are spoken one after another: all of it if it
    /// is no longer than [`LONGEST`], and sentences together up to a [`PART`]
    /// otherwise. A sentence that is longer than all of a text may be is cut
    /// too, which Reverb's code does not do.
    pub fn parts(self, text: &str) -> Vec<&str> {
        if self.frames(text) <= LONGEST {
            return vec![text];
        }
        // Where the part that is gathered begins and ends, and its weight.
        let (mut start, mut end, mut gathered) = (0, 0, 0);
        let mut parts = Vec::new();
        let mut from = 0;
        while from < text.len() {
            let rest = &text[from..];
            let length = [". ", "! ", "? "].iter().filter_map(|end| rest.find(end));
            let length = length.min().map_or(rest.len(), |at| at + 1);
            let sentence = weight(&rest[..length]);
            let joined = gathered + weight_of(' ') + sentence;
            if end > start && self.frames_of(joined) <= PART {
                gathered = joined;
            } else {
                if end > start {
                    self.cut(&text[start..end], &mut parts);
                }
                (start, gathered) = (from, sentence);
            }
            end = from + length;
            from = end + 1;
        }
        self.cut(&text[start..end], &mut parts);
        parts
    }

    /// Adds `part` to `parts`, in pieces of a [`PART`] where it is longer than
    /// [`LONGEST`]: up to a comma, semicolon or colon if there is one in the
    /// second half of a piece, or else up to the last word that fits.
    fn cut<'t>(self, part: &'t str, parts: &mut Vec<&'t str>) {
        let mut rest = part;
        while self.frames(rest) > LONGEST {
            let (mut word, mut mark) = (None, None);
            let mut sum = 0;
            for (at, c) in rest.char_indices() {
                if c == ' ' {
                    let frames = self.frames_of(sum);
                    if frames > PART {
                        break;
                    }
                    word = Some(at);
                    if rest[..at].ends_with([',', ';', ':']) && 2 * frames >= PART {
                        mark = word;
                    }
                }
                sum += weight_of(c);
            }
            // A word that is longer than a part stays whole.
            let Some(at) = mark.or(word) else { break };
            parts.push(&rest[..at]);
            rest = &rest[at + 1..];
        }
        parts.push(rest);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texts_are_written_as_the_transcripts_are() {
        for (text, expected) in [
            // From Verbalis's own tests and Reverb's.
            (
                "\u{201e}Hello\u{201c}, \u{2018}quoted\u{2019} \u{ab}text\u{bb} and \u{201c}more\u{201d}",
                "\"Hello\", 'quoted' \"text\" and \"more\"",
            ),
            ("It\u{2019}s the \u{2019}90s\u{2026}", "It's the '90s..."),
            ("word\u{200b}word\u{feff}", "wordword"),
            (
                "Szczurek\u{2013}\u{17b}elazko, 1990\u{2014}2000, a--b",
                "Szczurek-\u{17b}elazko, 1990-2000, a-b",
            ),
            (
                "Warszawa \u{2013} Krak\u{f3}w  \u{2013}  \u{2014} Gda\u{144}sk",
                "Warszawa - Krak\u{f3}w - Gda\u{144}sk",
            ),
            ("a ---- b", "a - b"),
            ("2020 \u{2013} 2022, but 5 - 3", "2020-2022, but 5 - 3"),
            (
                "I paid \u{2013} \u{201c}now\u{201d}\u{2026}",
                "I paid - \"now\"...",
            ),
            ("Prix trois euros (environ).", "Prix trois euros environ."),
            // Pauses without spaces, and what belongs to a word.
            ("briefs\u{2014}styles, I--test", "briefs - styles, I - test"),
            (
                "limitou--se, drizzle\u{2014}0.2 mm",
                "limitou-se, drizzle - 0.2 mm",
            ),
            // French sets some marks apart.
            ("Bonjour ! \u{c7}a va ?", "Bonjour! \u{c7}a va?"),
            ("about .5 kg . And ... then", "about .5 kg. And ... then"),
            ("  one\n\ntwo\n, three\t", "one two , three"),
            ("[a] {b}", "a b"),
            (" ( ) ", ""),
        ] {
            assert_eq!(prepare(text), expected, "{text}");
        }
    }

    #[test]
    fn letters_weigh_what_reverbs_code_gives_them() {
        // Six letters, a space, two digits, a mark, a sign and an accent.
        assert_eq!(weight("abcdef 12.$e\u{301}"), 60 + 2 + 70 + 5 + 5 + 10);
        let voice = "A reference transcript of moderate length.";
        // 36 letters, 5 spaces and a full stop: 37.5 letters.
        assert_eq!(weight(voice), 375);
        let pace = Pace::of(voice, 100);
        let long = "word ".repeat(40);
        // 40 words of 4.2 are 168: 448 frames.
        assert_eq!(pace.frames(&long), 448);
        assert_eq!(Pace::of(voice, 50).frames(&long), 224);
        // "Hi." is 2.5, 6.67 frames, and gets 50 times the cube root of 0.133.
        assert_eq!(pace.frames("Hi."), 25);
        assert_eq!(pace.frames(""), 1);
    }

    #[test]
    fn long_texts_are_cut_where_sentences_end() {
        let pace = Pace::of(
            "Ten words of reference text spoken at a steady pace here.",
            250,
        );
        assert_eq!(pace.parts("One short sentence."), ["One short sentence."]);
        let sentences: Vec<String> = (0..30)
            .map(|i| format!("This is sentence number {i} of a long text."))
            .collect();
        let text = sentences.join(" ");
        let parts = pace.parts(&text);
        assert!(parts.len() > 1);
        assert_eq!(parts.join(" "), text);
        for part in &parts {
            assert!(pace.frames(part) <= PART && part.ends_with('.'), "{part}");
        }
        // As many sentences as fit are in each but the last.
        for pair in parts.windows(2) {
            let next = pair[1].split_inclusive(". ").next().unwrap();
            let joined = format!("{} {}", pair[0], next.trim_end());
            assert!(pace.frames(&joined) > PART);
        }
    }

    #[test]
    fn sentences_without_an_end_are_cut_too() {
        let pace = Pace::of(
            "Ten words of reference text spoken at a steady pace here.",
            250,
        );
        let words = "and on it goes ".repeat(60);
        let commas = "and on it goes, for a while still, ".repeat(30);
        for (text, ends) in [(words.trim(), false), (commas.trim(), true)] {
            let parts = pace.parts(text);
            assert!(parts.len() > 1);
            assert_eq!(parts.join(" "), text);
            let (last, others) = parts.split_last().unwrap();
            assert!(pace.frames(last) <= LONGEST);
            for part in others {
                assert!(pace.frames(part) <= PART, "{part}");
                assert!(!ends || part.ends_with(','), "{part}");
            }
        }
        // One word is one part, however long.
        let word = "a".repeat(2000);
        assert_eq!(pace.parts(&word), [&word[..]]);
    }
}
