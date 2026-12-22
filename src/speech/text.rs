//! The words of a text as OuteTTS reads them: numbers written out, and
//! nothing but lowercase English letters.
//!
//! This is what llama.cpp's `tts` tool did, with regular expressions, after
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
