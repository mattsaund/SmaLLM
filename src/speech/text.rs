//! The words of a text as OuteTTS reads them, numbers written out and nothing
//! but lowercase English letters, and the sentences of a text.
//!
//! The words are what llama.cpp's `tts` tool did, with regular expressions, after
//! OuteTTS's own `prompt_processor.py`. Numbers become words. Then the text
//! is lowercased, dashes, underscores, slashes, commas, dots and backslashes
//! become spaces, and whatever is not a letter from a to z or a space goes.
//! Letters of other alphabets go too: there is no romanization.

/// Numbers up to nineteen.
const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

/// Tens from twenty.
const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

/// The words of `text`, in order.
pub fn words(text: &str) -> Vec<String> {
    let mut clean = String::with_capacity(text.len());
    for c in spell_numbers(text).chars() {
        match c.to_ascii_lowercase() {
            '-' | '_' | '/' | ',' | '.' | '\\' => clean.push(' '),
            c @ 'a'..='z' => clean.push(c),
            // The spaces of C's `isspace`.
            ' ' | '\t' | '\n' | '\x0B' | '\x0C' | '\r' => clean.push(' '),
            _ => {}
        }
    }
    clean.split_whitespace().map(str::to_string).collect()
}

/// Words that end in a dot in the middle of a sentence.
const SHORT_WORDS: [&str; 28] = [
    "mr", "mrs", "ms", "dr", "prof", "st", "sr", "jr", "gen", "col", "maj", "capt", "lt", "sgt",
    "rev", "hon", "gov", "sen", "rep", "mt", "ft", "vs", "no", "nos", "fig", "vol", "approx",
    "dept",
];

/// The sentences of `text`, without the white space around them. One ends at
/// `.`, `!`, `?` or an ellipsis and the marks right after it, where white
/// space follows and then no small letter, and at an empty line. Chinese and
/// Japanese marks need no space after them. The dot of a title, an initial or
/// letters such as "e.g." ends none. Where that is wrong two sentences stay
/// together, which a voice says as well.
pub(super) fn sentences(text: &str) -> Vec<&str> {
    let mut found = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let mut end = at + c.len_utf8();
        let over = match c {
            '\n' => {
                let line = text[end..].split('\n').next().unwrap_or_default();
                line.trim().is_empty()
            }
            '.' | '!' | '?' | '\u{2026}' | '\u{3002}' | '\u{FF01}' | '\u{FF1F}' => {
                let closes = |c: char| ".!?\"')]}\u{2026}\u{201D}\u{2019}\u{BB}".contains(c);
                while let Some((_, mark)) = chars.next_if(|&(_, next)| closes(next)) {
                    end += mark.len_utf8();
                }
                let after = text[end..].chars();
                let apart = text[end..].is_empty() || text[end..].starts_with(char::is_whitespace);
                let next = after.clone().find(|c| !c.is_whitespace());
                let goes_on = next.is_some_and(char::is_lowercase);
                match c {
                    '.' => apart && !goes_on && !is_short(&text[start..at]),
                    '!' | '?' | '\u{2026}' => apart && !goes_on,
                    _ => true,
                }
            }
            _ => false,
        };
        if over {
            found.push(text[start..end].trim());
            start = end;
        }
    }
    found.push(text[start..].trim());
    found.retain(|sentence| !sentence.is_empty());
    found
}

/// Whether the dot after `before` belongs to its last word: a title, a
/// single letter, or letters with dots between them.
fn is_short(before: &str) -> bool {
    let word = before.rsplit(|c: char| c.is_whitespace() || "([\"'\u{201C}\u{2018}".contains(c));
    let word = word.into_iter().next().unwrap_or_default();
    let letters = word.chars().filter(|c| c.is_alphabetic()).count();
    let lower = word.to_lowercase();
    let dotted = word.contains('.') && letters < 5 && !word.contains(|c: char| c.is_numeric());
    (letters == 1 && word.chars().count() == 1) || dotted || SHORT_WORDS.contains(&lower.as_str())
}

/// `text` with each number, digits and maybe a dot and more digits, in
/// words.
fn spell_numbers(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let (mut at, mut copied) = (0, 0);
    while at < bytes.len() {
        if !bytes[at].is_ascii_digit() {
            at += 1;
            continue;
        }
        let start = at;
        let digits = |at: &mut usize| {
            while bytes.get(*at).is_some_and(u8::is_ascii_digit) {
                *at += 1;
            }
        };
        digits(&mut at);
        if bytes.get(at) == Some(&b'.') && bytes.get(at + 1).is_some_and(u8::is_ascii_digit) {
            at += 1;
            digits(&mut at);
        }
        out.push_str(&text[copied..start]);
        out.push_str(&number(&text[start..at]));
        copied = at;
    }
    out.push_str(&text[copied..]);
    out
}

/// A number of digits, maybe with a dot and more digits, in words. Its
/// whole part is read as C's `stoi` does, so one past 2,147,483,647 is left
/// out, as llama.cpp leaves it.
fn number(digits: &str) -> String {
    let (whole, fraction) = match digits.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (digits, None),
    };
    let Some(mut left) = whole.parse::<u32>().ok().filter(|&n| n <= i32::MAX as u32) else {
        return " ".to_string();
    };
    let mut out = String::new();
    if left == 0 {
        out.push_str("zero");
    }
    for (size, name) in [
        (1_000_000_000, " billion "),
        (1_000_000, " million "),
        (1_000, " thousand "),
    ] {
        if left >= size {
            out.push_str(&below_thousand(left / size));
            out.push_str(name);
            left %= size;
        }
    }
    if left > 0 {
        out.push_str(&below_thousand(left));
    }
    if let Some(fraction) = fraction {
        out.push_str(" point");
        for digit in fraction.bytes() {
            out.push(' ');
            out.push_str(ONES[(digit - b'0') as usize]);
        }
    }
    out
}

/// A number below a thousand in words. Hundreds leave a space after them.
pub(super) fn below_thousand(mut n: u32) -> String {
    let mut out = String::new();
    if n >= 100 {
        out.push_str(ONES[(n / 100) as usize]);
        out.push_str(" hundred ");
        n %= 100;
    }
    if n >= 20 {
        out.push_str(TENS[(n / 10) as usize]);
        if n % 10 > 0 {
            out.push('-');
            out.push_str(ONES[(n % 10) as usize]);
        }
    } else if n > 0 {
        out.push_str(ONES[n as usize]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_end_where_they_are_read_to() {
        assert_eq!(
            sentences("It rained. Did it? Yes! We went home"),
            ["It rained.", "Did it?", "Yes!", "We went home"]
        );
        // Titles, initials, dotted letters, numbers and names of files.
        for whole in [
            "On that day Dr. Smith met Mrs. Jones in St. Louis.",
            "The book by J. R. R. Tolkien sold well.",
            "Bring fruit, e.g. Apples or pears, at 5 p.m. Monday.",
            "It costs 3.50 at shop.com today.",
            "Wait... what did you say?",
            "\"Stop!\" he said.",
        ] {
            assert_eq!(sentences(whole), [whole]);
        }
        // Quotes and brackets stay with the sentence that they close.
        assert_eq!(
            sentences("\"Is it?\" She left. (He stayed.) So it goes."),
            ["\"Is it?\"", "She left.", "(He stayed.)", "So it goes."]
        );
        // An empty line ends a sentence, the end of a line does not.
        assert_eq!(
            sentences("A heading\n\nThe text goes\non here. \n \n"),
            ["A heading", "The text goes\non here."]
        );
        assert_eq!(
            sentences("\u{4ECA}\u{3002}\u{660E}\u{3002}"),
            ["\u{4ECA}\u{3002}", "\u{660E}\u{3002}"]
        );
        assert!(sentences(" \n\n ").is_empty());
    }

    #[test]
    fn numbers_are_written_out() {
        for (digits, words) in [
            ("0", "zero"),
            ("7", "seven"),
            ("42", "forty-two"),
            ("100", "one hundred "),
            ("2026", "two thousand twenty-six"),
            ("1000000", "one million "),
            (
                "2147483647",
                "two billion one hundred forty-seven million four hundred \
              eighty-three thousand six hundred forty-seven",
            ),
            ("2147483648", " "),
            ("99999999999999999999", " "),
            ("3.14", "three point one four"),
            ("007", "seven"),
        ] {
            assert_eq!(number(digits), words, "{digits}");
        }
        assert_eq!(spell_numbers("a1.5.3b"), "aone point five.threeb");
        assert_eq!(spell_numbers("v2."), "vtwo.");
    }

    #[test]
    fn only_lowercase_letters_are_left() {
        let words = |text: &str| words(text).join(" ");
        assert_eq!(words("Hello, World!"), "hello world");
        // A colon goes without leaving a space.
        assert_eq!(words("  It's 3:15 p.m.\n"), "its threefifteen p m");
        assert_eq!(
            words("state-of-the-art_AI/ML\\x"),
            "state of the art ai ml x"
        );
        assert_eq!(words("Ünïcödé naïve café"), "ncd nave caf");
        assert_eq!(words("tab\there"), "tab here");
        assert!(words("!?").is_empty());
    }
}
