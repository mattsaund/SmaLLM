//! Texts as Soprano learned to read them: in lowercase, with numbers,
//! abbreviations and symbols as words, and only a few marks.
//!
//! Soprano's own code rewrites a text with a list of regular expressions
//! before the model sees it (`clean_text` in `utils/text_normalizer.py`,
//! after Tortoise TTS), and the model learned to speak from texts that had
//! been through them. So the rules are the same here and come in the same
//! order, odd ones too. They make "main saint" of "Main St.", for which the
//! model says "main street", and "nineteen ninety s" of "1990s".
//!
//! Some rules differ, where the model was heard to say something else than
//! the text does:
//!
//! - A hyphen before a number is not always a minus. "10-20" is "ten to
//!   twenty", and "covid-19" is "covid nineteen".
//! - A date has pauses between its numbers, and initials are letters. The
//!   original says "dash" and "dot" there.
//! - Money may be pounds, euros or yen, and "$2.5 million" is not two
//!   dollars and five cents.
//! - "1,234" is no year.
//! - Signs that the original writes as letters, or not at all, have words:
//!   degrees, times, squared.
//! - "www" keeps its three letters, and the letter after a closing
//!   parenthesis is not lost.

use super::text::below_thousand;
use crate::tokenizer::{Regex, without_accent};

/// What takes the place of a match.
enum With {
    /// These characters.
    Text(&'static str),
    /// What this makes of the match.
    Made(fn(&str) -> String),
}

use With::{Made, Text};

/// The rules for numbers and what stands around them, in order.
const NUMBERS: [(&str, With); 27] = [
    // A heart, which would be "less than three" once numbers are words.
    (r"(^| )<3", Text(" heart ")),
    (r"\s?°\s?C\b", Text(" degrees celsius")),
    (r"\s?°\s?F\b", Text(" degrees fahrenheit")),
    (r"\s?°", Text(" degrees")),
    (r"#\d", Made(|m| m.replace('#', "number "))),
    (r"\b\d+[KMBTkmbt]\b", Made(size)),
    (
        r"[$£€¥][\d.,]*\d+( (thousand|million|billion|trillion)\b)?",
        Made(money),
    ),
    (
        r"\b\d,\d\d\d\b(?![.,]\d)",
        Made(|m| cardinal(&m.replace(',', ""))),
    ),
    (r"\d[\d,]+\d", Made(|m| m.replace(',', ""))),
    // A number of so many digits has no name.
    (r"\d{37,}", Made(apart)),
    (r"(^|[^/])\d\d?[/-]\d\d?[/-]\d\d(\d\d)?($|[^/])", Made(date)),
    (r"\(?\d{3}\)?[-.\s]\d{3}[-.\s]?\d{4}", Made(phone)),
    (r"\d\d?:\d\d(:\d\d)?", Made(time)),
    (r"\d+(\.\d+)+", Made(decimal)),
    (r"\d\s?\*\s?\d", Made(|m| m.replace('*', " times "))),
    (r"\d\s?/\s?\d", Made(|m| m.replace('/', " over "))),
    (r"\d\s?\+\s?\d", Made(|m| m.replace('+', " plus "))),
    (r"\d-(?=\d+\s?=)", Made(|m| m.replace('-', " minus "))),
    (r"\d-(?=\d)", Made(|m| m.replace('-', " to "))),
    (r"[A-Za-z]-(?=\d)", Made(|m| m.replace('-', " "))),
    (r"\d\s?-\s?\d|-\d", Made(|m| m.replace('-', " minus "))),
    (r"\d+(/\d+)+", Made(fraction)),
    (r"\d+(st|nd|rd|th)", Made(ordinal)),
    // Twice, since a match takes the letter or digit that the next needs.
    (r"\d[A-Za-z]|[A-Za-z]\d", Made(apart)),
    (r"\d[A-Za-z]|[A-Za-z]\d", Made(apart)),
    (r"\d+", Made(number)),
    (r"\b(?i:www)\.", Text("w w w.")),
];

/// The rules for initials, addresses and dashes.
const MARKS: [(&str, With); 7] = [
    (r"\b(?i:e\.g)\.,?", Text("for example,")),
    (r"\b(?i:i\.e)\.,?", Text("that is,")),
    // The last dot of initials ends a sentence at the end of the text, and
    // after "p.m." before a capital letter.
    (r"\b[A-Z](\.[A-Z])+\b(\.(?=.))?", Made(initials)),
    (
        r"\b[a-z](\.[a-z])+\b(\.(?= [a-z0-9]|[^ .]))?",
        Made(initials),
    ),
    (r"https?://", Text("h t t p s colon slash slash ")),
    (r". - .", Made(|m| m.replace(" - ", ", "))),
    (r"[A-Za-z]\.[A-Za-z]", Made(|m| m.replace('.', " dot "))),
];

/// Abbreviations that end with a dot, in any case.
const SHORT: [(&str, &str); 19] = [
    ("mrs", "misess"),
    ("ms", "miss"),
    ("mr", "mister"),
    ("dr", "doctor"),
    ("st", "saint"),
    ("co", "company"),
    ("jr", "junior"),
    ("maj", "major"),
    ("gen", "general"),
    ("drs", "doctors"),
    ("rev", "reverend"),
    ("lt", "lieutenant"),
    ("hon", "honorable"),
    ("sgt", "sergeant"),
    ("capt", "captain"),
    ("esq", "esquire"),
    ("ltd", "limited"),
    ("col", "colonel"),
    ("ft", "fort"),
];

/// Abbreviations that are whole words, in this case only.
const CASED: [(&str, &str); 36] = [
    ("Hz", "hertz"),
    ("kHz", "kilohertz"),
    ("KBs", "kilobytes"),
    ("KB", "kilobyte"),
    ("MBs", "megabytes"),
    ("MB", "megabyte"),
    ("GBs", "gigabytes"),
    ("GB", "gigabyte"),
    ("TBs", "terabytes"),
    ("TB", "terabyte"),
    ("APIs", "a p i's"),
    ("API", "a p i"),
    ("CLIs", "c l i's"),
    ("CLI", "c l i"),
    ("CPUs", "c p u's"),
    ("CPU", "c p u"),
    ("GPUs", "g p u's"),
    ("GPU", "g p u"),
    ("Ave", "avenue"),
    ("etc", "et cetera"),
    ("Mon", "monday"),
    ("Tues", "tuesday"),
    ("Wed", "wednesday"),
    ("Thurs", "thursday"),
    ("Fri", "friday"),
    ("Sat", "saturday"),
    ("Jan", "january"),
    ("Feb", "february"),
    ("Mar", "march"),
    ("Apr", "april"),
    ("Aug", "august"),
    ("Sept", "september"),
    ("Oct", "october"),
    ("Nov", "november"),
    ("Dec", "december"),
    ("and/or", "and or"),
];

/// Symbols and their words, in order.
const SYMBOLS: [(&str, &str); 16] = [
    ("@", " at "),
    ("&", " and "),
    ("%", " percent "),
    (":", "."),
    (";", ","),
    ("+", " plus "),
    ("\\", " backslash "),
    ("~", " about "),
    ("<=", " less than or equal to "),
    (">=", " greater than or equal to "),
    ("<", " less than "),
    (">", " greater than "),
    ("=", " equals "),
    ("/", " slash "),
    ("_", " "),
    ("*", " "),
];

/// Letters without a likeness in Latin that taking an accent away gives,
/// each before what is written for it.
const LETTERS: &str = "\
    ß ss æ ae œ oe ø o đ d ð d þ th ł l ħ h ı i ŋ ng ﬀ ff ﬁ fi ﬂ fl ﬃ ffi ﬄ ffl \
    α a β b γ g δ d ε e ζ z η e θ th ι i κ k λ l μ m ν n ξ x ο o π p ρ r σ s ς s \
    τ t υ u φ ph χ kh ψ ps ω o \
    а a б b в v г g д d е e ж zh з z и i к k л l м m н n о o п p р r с s т t у u \
    ф f х kh ц ts ч ch ш sh щ shch ы y э e ю iu я ia і i є ie";

/// `text` in the words that Soprano reads.
pub(super) fn clean(text: &str) -> String {
    let mut text = lines(&ascii(text));
    for (pattern, with) in &NUMBERS {
        text = replace(&text, pattern, with);
    }
    for (pattern, with) in &MARKS {
        text = replace(&text, pattern, with);
    }
    text = parentheses(&text);
    text = replace(&text, &any_of(r"\b(?i:", &SHORT, r")\."), &Made(short));
    text = replace(&text, &any_of(r"\b(?:", &CASED, r")\b"), &Made(cased));
    text = replace(&text, r"\b([A-Z][a-z]*)+\b", &Made(joined_words));
    for (symbol, words) in SYMBOLS {
        text = text.replace(symbol, words);
    }
    tidy(&text)
}

/// `text` with every match of `pattern` replaced.
fn replace(text: &str, pattern: &str, with: &With) -> String {
    let regex = Regex::new(pattern).expect("the rules are written here");
    regex.replace(text, &mut |found| match with {
        Text(words) => (*words).to_string(),
        Made(make) => make(found),
    })
}

/// The pattern of any of `words` between two others.
fn any_of(before: &str, words: &[(&str, &str)], after: &str) -> String {
    let words: Vec<&str> = words.iter().map(|&(word, _)| word).collect();
    format!("{before}{}{after}", words.join("|"))
}

/// `text` in ASCII, as far as what is in it has a likeness there, and the
/// signs of money and of degrees, which have rules. The rest goes.
fn ascii(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let c = without_accent(c);
        out.push_str(match c {
            '\0'..='\x7F' | '£' | '€' | '¥' | '°' => {
                out.push(c);
                continue;
            }
            '‘' | '’' | '‚' | '′' | '´' | 'ʼ' => "'",
            '“' | '”' | '„' | '″' | '«' | '»' => "\"",
            // Hyphens and the dash between numbers, and the minus sign.
            '\u{2010}'..='\u{2013}' | '\u{2212}' => "-",
            // Longer dashes.
            '\u{2014}' | '\u{2015}' => " - ",
            '…' => "...",
            '×' | '\u{2022}' | '\u{B7}' | '\u{22C5}' => "*",
            '÷' | '\u{2044}' | '\u{2215}' => "/",
            '℃' => "°C",
            '℉' => "°F",
            '²' => " squared",
            '³' => " cubed",
            '¼' => " 1/4",
            '½' => " 1/2",
            '¾' => " 3/4",
            '±' => " plus or minus ",
            '≈' => "~",
            '≤' => "<=",
            '≥' => ">=",
            '≠' => " does not equal ",
            '\u{2028}' | '\u{2029}' => "\n",
            c if c.is_whitespace() => " ",
            c => latin(c),
        });
    }
    out
}

/// What [`LETTERS`] writes for `c`, in lowercase.
fn latin(c: char) -> &'static str {
    let mut words = LETTERS.split_whitespace();
    while let (Some(letter), Some(written)) = (words.next(), words.next()) {
        if letter.chars().eq(c.to_lowercase()) {
            return written;
        }
    }
    ""
}

/// The lines of `text` as one, each with a mark at its end.
fn lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.split('\n').map(str::trim).filter(|l| !l.is_empty()) {
        out.push_str(line);
        if !line.ends_with(['.', '!', '?']) {
            out.push('.');
        }
        out.push(' ');
    }
    out.truncate(out.trim_end().len());
    out
}

/// "100K" is "100 thousand".
fn size(found: &str) -> String {
    let (digits, letter) = found.split_at(found.len() - 1);
    let name = match letter {
        "K" | "k" => "thousand",
        "M" | "m" => "million",
        "B" | "b" => "billion",
        _ => "trillion",
    };
    format!("{digits} {name}")
}

/// The characters with a space between two of them.
fn apart(found: &str) -> String {
    let chars: Vec<String> = found.chars().map(String::from).collect();
    chars.join(" ")
}

/// The numbers of a date with pauses between them. The characters before
/// and after it, where the match has them, stay as they are.
fn date(found: &str) -> String {
    let start = usize::from(!found.starts_with(|c: char| c.is_ascii_digit()));
    // What is before the date may be more than one byte.
    let start = found.char_indices().nth(start).map_or(0, |(at, _)| at);
    let end = match found.char_indices().next_back() {
        Some((at, c)) if !c.is_ascii_digit() => at,
        _ => found.len(),
    };
    let numbers = found[start..end].replace(['/', '-'], ", ");
    format!("{}{numbers}{}", &found[..start], &found[end..])
}

/// A telephone number of ten digits, one by one with two pauses.
fn phone(found: &str) -> String {
    let digits: String = found.chars().filter(char::is_ascii_digit).collect();
    let (area, rest) = digits.split_at(3);
    let (middle, last) = rest.split_at(3);
    format!("{}, {}, {}", apart(area), apart(middle), apart(last))
}

/// A time of day, or one that a clock counts.
fn time(found: &str) -> String {
    let zero = |digits: &str| digits.bytes().all(|b| b == b'0');
    let after = |digits: &str| match digits.strip_prefix('0') {
        Some("0") => "oh oh".to_string(),
        Some(ones) => format!("oh {ones}"),
        None => digits.to_string(),
    };
    let parts: Vec<&str> = found.split(':').collect();
    match parts[..] {
        [hours, "00"] if zero(hours) => "0".to_string(),
        [hours, "00"] if hours.parse::<u32>().is_ok_and(|hours| hours > 12) => {
            format!("{hours} minutes")
        }
        [hours, "00"] => format!("{hours} o'clock"),
        [hours, minutes] => format!("{hours} {}", after(minutes)),
        [hours, minutes, seconds] if !zero(hours) => {
            let seconds = match seconds {
                "00" => String::new(),
                _ => after(seconds),
            };
            format!("{hours} {} {seconds}", after(minutes))
        }
        [_, minutes, seconds] if !zero(minutes) => format!("{minutes} {}", after(seconds)),
        [.., seconds] => seconds.to_string(),
        [] => String::new(),
    }
}

/// An amount of money: "$2.47" is "2 dollars, 47 cents".
fn money(found: &str) -> String {
    let mut chars = found.chars();
    let [one, many, small, smalls] = match chars.next() {
        Some('£') => ["pound", "pounds", "penny", "pence"],
        Some('€') => ["euro", "euros", "cent", "cents"],
        Some('¥') => ["yen", "yen", "sen", "sen"],
        _ => ["dollar", "dollars", "cent", "cents"],
    };
    let amount = chars.as_str().replace(',', "");
    if let Some((amount, size)) = amount.split_once(' ') {
        return format!("{amount} {size} {many}");
    }
    let (whole, part) = amount.split_once('.').unwrap_or((&amount, ""));
    let whole = whole.trim_start_matches('0');
    // One digit after the dot is tens of cents.
    let part = match part.len() {
        1 => format!("{part}0"),
        _ => part.to_string(),
    };
    let part = match part.as_str() {
        "" | "00" => "",
        part if part.len() == 2 && !part.contains('.') => part.trim_start_matches('0'),
        // More digits than cents have, or more dots than a number.
        _ => return format!("{amount} {many}"),
    };
    let name = |count: &str, one: &str, many: &str| match count {
        "1" => format!("1 {one}"),
        _ => format!("{count} {many}"),
    };
    match (whole, part) {
        ("", "") => format!("zero {many}"),
        ("", part) => name(part, small, smalls),
        (whole, "") => name(whole, one, many),
        (whole, part) => format!("{}, {}", name(whole, one, many), name(part, small, smalls)),
    }
}

/// "2.47" is "two point 4 7". Before one dot is no year.
fn decimal(found: &str) -> String {
    let mut parts = found.split('.');
    let whole = parts.next().unwrap_or("");
    let mut out = match found.matches('.').count() {
        1 => cardinal(whole),
        _ => whole.to_string(),
    };
    for digits in parts {
        out.push_str(" point ");
        out.push_str(&apart(digits));
    }
    out
}

/// "U.S." is "U S".
fn initials(found: &str) -> String {
    found.trim_end_matches('.').replace('.', " ")
}

/// Two numbers with a slash between them are a fraction, and more are not.
fn fraction(found: &str) -> String {
    match found.matches('/').count() {
        1 => found.replace('/', " over "),
        _ => found.replace('/', " slash "),
    }
}

/// "21st" is "twenty-first".
fn ordinal(found: &str) -> String {
    const LAST: [(&str, &str); 8] = [
        ("ty", "tieth"),
        ("one", "first"),
        ("two", "second"),
        ("three", "third"),
        ("five", "fifth"),
        ("eight", "eighth"),
        ("nine", "ninth"),
        ("twelve", "twelfth"),
    ];
    let words = cardinal(&found[..found.len() - 2]);
    for (end, place) in LAST {
        if let Some(start) = words.strip_suffix(end) {
            return format!("{start}{place}");
        }
    }
    format!("{words}th")
}

/// A number in words. One from 1001 to 2999 is read as a year: "nineteen
/// eighty-four", "two thousand five", "nineteen hundred".
fn number(found: &str) -> String {
    let digits = found.trim_start_matches('0');
    let year = match digits.len() {
        4 => digits.parse().unwrap_or(0),
        _ => 0,
    };
    match year {
        1001..=1999 | 2010..=2999 => {
            let (century, rest) = digits.split_at(2);
            let rest = match rest {
                "00" => "hundred".to_string(),
                rest => match rest.strip_prefix('0') {
                    Some(ones) => format!("oh {}", cardinal(ones)),
                    None => cardinal(rest),
                },
            };
            format!("{} {rest}", cardinal(century))
        }
        _ => cardinal(digits),
    }
}

/// At most 36 digits in words, as Python's `inflect` writes them without
/// "and": a name for every three digits, and a comma after each, but for one
/// before a last word that stands alone.
fn cardinal(digits: &str) -> String {
    const NAMES: [&str; 12] = [
        "",
        " thousand",
        " million",
        " billion",
        " trillion",
        " quadrillion",
        " quintillion",
        " sextillion",
        " septillion",
        " octillion",
        " nonillion",
        " decillion",
    ];
    let mut rest = digits.trim_start_matches('0');
    if rest.is_empty() {
        return "zero".to_string();
    }
    let mut out = String::new();
    for (group, name) in NAMES.iter().enumerate().rev() {
        let Some((three, after)) = rest
            .len()
            .checked_sub(3 * group)
            .map(|at| rest.split_at(at))
        else {
            continue;
        };
        rest = after;
        let words = below_thousand(three.parse().unwrap_or(0));
        let words = words.trim_end();
        if words.is_empty() {
            continue;
        }
        if !out.is_empty() {
            let alone = group == 0 && !words.contains(' ');
            out.push_str(if alone { " " } else { ", " });
        }
        out.push_str(words);
        out.push_str(name);
    }
    out
}

/// What is between the first opening parenthesis and the last closing one,
/// with pauses in their places. Brackets and braces are parentheses too.
fn parentheses(text: &str) -> String {
    let first = text.find(['(', '[', '{']);
    let last = text.rfind([')', ']', '}']);
    let (Some(first), Some(last)) = (first, last) else {
        return text.to_string();
    };
    if last < first {
        return text.to_string();
    }
    let mut out = text[..first].to_string();
    let mut chars = text[first..].char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        match c {
            '(' | '[' | '{' if at < last - first => out.push_str(", "),
            ')' | ']' | '}' => match chars.peek() {
                // A mark is pause enough.
                Some((_, '$' | '.' | '!' | '?' | ',')) | None => {}
                Some((_, ' ')) => {
                    chars.next();
                    out.push_str(", ");
                }
                Some(_) => out.push_str(", "),
            },
            c => out.push(c),
        }
    }
    out
}

/// The word that `found`, one of [`SHORT`] and a dot, stands for.
fn short(found: &str) -> String {
    let word = found.trim_end_matches('.');
    let known = SHORT.iter().find(|(s, _)| s.eq_ignore_ascii_case(word));
    known.map_or(found, |&(_, words)| words).to_string()
}

/// The words that `found`, one of [`CASED`], stands for.
fn cased(found: &str) -> String {
    let known = CASED.iter().find(|&&(word, _)| word == found);
    known.map_or(found, |&(_, words)| words).to_string()
}

/// "OpenAPI" is "Open A P I". A word with one capital letter stays, and so
/// does one of capitals alone, whose plural gets an apostrophe.
fn joined_words(found: &str) -> String {
    let capitals = found.bytes().filter(u8::is_ascii_uppercase).count();
    if capitals == 1 || capitals == found.len() {
        return found.to_string();
    }
    if let Some(word) = found.strip_suffix('s').filter(|w| w.len() == capitals) {
        return format!("{word}'s");
    }
    let mut out = String::with_capacity(found.len() + capitals);
    for c in found.chars() {
        if c.is_ascii_uppercase() && !out.is_empty() {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

/// `text` in lowercase, with the characters that Soprano knows, one space
/// between words and none before a mark. Of a run of marks the strongest
/// stays, or an ellipsis, and of a run of one letter two.
fn tidy(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars().map(|c| c.to_ascii_lowercase()) {
        match c {
            c if c.is_whitespace() => {
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
            }
            '.' | ',' | '!' | '?' => {
                if out.ends_with(' ') {
                    out.pop();
                }
                out.push(c);
            }
            'a'..='z' | '0'..='9' | '$' | '%' | '&' | '\'' | '*' | '-' => out.push(c),
            _ => {}
        }
    }
    let text = out.trim_end();
    let mut out = String::with_capacity(text.len());
    let strength = |c: char| ",.!?".find(c);
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if let Some(mut strongest) = strength(c) {
            let dots = rest.len() - rest.trim_start_matches('.').len();
            if dots >= 3 {
                out.push_str("...");
                rest = &rest[dots..];
                continue;
            }
            // Up to an ellipsis or the end of the run.
            while let Some(level) = rest.chars().next().and_then(strength) {
                if rest.starts_with("...") {
                    break;
                }
                strongest = strongest.max(level);
                rest = &rest[1..];
            }
            out.push_str(&",.!?"[strongest..=strongest]);
            continue;
        }
        let twice = out.len() >= 2 && out[out.len() - 2..].chars().all(|before| before == c);
        if !(twice && c.is_ascii_alphanumeric()) {
            out.push(c);
        }
        rest = &rest[c.len_utf8()..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Rng;

    fn check(cases: &[(&str, &str)]) {
        for (text, want) in cases {
            assert_eq!(clean(text), *want, "{text:?}");
        }
    }

    /// The examples at the end of Soprano's own file, and what its rules
    /// make of them, worked out by hand.
    #[test]
    fn numbers_are_said_as_soprano_says_them() {
        check(&[
            (
                "1,2,3,456,176",
                "one hundred twenty-three million, four hundred fifty-six thousand, \
                 one hundred seventy-six.",
            ),
            (
                "123,456,789th",
                "one hundred twenty-three million, four hundred fifty-six thousand, \
                 seven hundred eighty-ninth.",
            ),
            (
                "123-456-7890",
                "one two three, four five six, seven eight nine zero.",
            ),
            (
                "A(111) 111-1111",
                "a one one one, one one one, one one one one.",
            ),
            ("111.111.1111", "one one one, one one one, one one one one."),
            ("$2.47", "two dollars, forty-seven cents."),
            ("$247", "two hundred forty-seven dollars."),
            ("$0.27", "twenty-seven cents."),
            ("$1.00", "one dollar."),
            ("1990", "nineteen ninety."),
            ("2000", "two thousand."),
            ("2001", "two thousand one."),
            ("2010", "twenty ten."),
            ("2025", "twenty twenty-five."),
            ("2656", "twenty-six fifty-six."),
            ("1024", "ten twenty-four."),
            ("1905 1900", "nineteen oh five nineteen hundred."),
            ("2.47023", "two point four seven zero two three."),
            ("1.17.1.1", "one point one seven point one point one."),
            ("A 1/1 A", "a one over one a."),
            ("1/10", "one over ten."),
            ("11/1/1/10", "eleven over one over one over ten."),
            ("0:00", "zero."),
            ("12:00", "twelve o'clock."),
            ("13:00", "thirteen minutes."),
            ("8:05", "eight oh five."),
            ("8:15", "eight fifteen."),
            ("0:00:00", "zero."),
            ("00:01:10", "one ten."),
            ("00:10:01", "ten oh one."),
            ("01:01:01", "one oh one oh one."),
            ("00:01:00", "one oh oh."),
            ("01:00:00", "one oh oh."),
            (
                "-1 + 2 * 3 - 4 / 5",
                "minus one plus two times three minus four over five.",
            ),
            ("100x1", "one hundred x one."),
            ("100k", "one hundred thousand."),
            ("100t", "one hundred trillion."),
            ("#1", "number one."),
            ("0100", "one hundred."),
            ("1st 2nd 3rd 4th", "first second third fourth."),
            (
                "12th 20th 21st 100th 0th",
                "twelfth twentieth twenty-first one hundredth zeroth.",
            ),
            (
                "1K 1M 1K1M1B1T",
                "one thousand one million one k one m one b one t.",
            ),
        ]);
    }

    #[test]
    fn large_numbers_have_names_up_to_36_digits() {
        for (digits, words) in [
            ("1005", "one thousand five"),
            ("1021", "one thousand twenty-one"),
            ("1234", "one thousand, two hundred thirty-four"),
            ("1000000", "one million"),
            ("1005000", "one million, five thousand"),
            ("2000500", "two million, five hundred"),
            ("007", "seven"),
            ("000", "zero"),
        ] {
            assert_eq!(cardinal(digits), words, "{digits}");
        }
        let most = "9".repeat(36);
        assert!(cardinal(&most).starts_with("nine hundred ninety-nine decillion, "));
        // One digit more, and they are said one by one.
        let more = format!("1{}", "0".repeat(36));
        assert_eq!(clean(&more), format!("one{}.", " zero".repeat(36)));
    }

    #[test]
    fn words_and_symbols_are_said_as_soprano_says_them() {
        check(&[
            (
                "Dr. Smith and Mrs. Jones went to St. Louis.",
                "doctor smith and misess jones went to saint louis.",
            ),
            ("and/or", "and or."),
            ("LMDeployDecoderModel", "l m deploy decoder model."),
            ("Test UPPERCASE TPUs", "test uppercase tpu's."),
            (
                "The GPUs have 24 GB.",
                "the g p u's have twenty-four gigabyte.",
            ),
            ("16kHz", "sixteen kilohertz."),
            ("me@example.com", "me at example dot com."),
            (
                "https://example.com/a",
                "h t t p s colon slash slash example dot com slash a.",
            ),
            ("one - two", "one, two."),
            ("a (b) c", "a, b, c."),
            ("a (b).", "a, b."),
            ("a) b (c", "a b c."),
            ("50% & ~10 = x_y", "fifty percent and about ten equals x y."),
            ("a <= b > c", "a less than or equal to b greater than c."),
            ("so: yes; no", "so. yes, no."),
            ("What?! Wait.... No,, Yes!!", "what? wait... no, yes!"),
            ("Hmmmm, aaah", "hmm, aah."),
            (
                "Line one\n\n  line two!\nthree,",
                "line one. line two! three.",
            ),
            ("\"Quoted\" and it's", "quoted and it's."),
            ("", ""),
            (" \n ", ""),
        ]);
    }

    /// Where the words are others than Soprano's own code would write,
    /// because the model would say what the text does not.
    #[test]
    fn what_soprano_would_say_wrong_has_other_words() {
        check(&[
            ("pages 10-20", "pages ten to twenty."),
            ("1/1/2025", "one, one, twenty twenty-five."),
            ("A 1-1-11 A", "a one, one, eleven a."),
            ("111/1/11.", "one hundred eleven, one, eleven."),
            ("At 5 p.m. in the U.S.", "at five p m in the u s."),
            ("At 5 p.m. The U.S. Army", "at five p m. the u s army."),
            (
                "J.K. Rowling, e.g., or i.e. her",
                "j k rowling, for example, or that is, her.",
            ),
            (
                "1,234 of 1234",
                "one thousand, two hundred thirty-four of twelve thirty-four.",
            ),
            (
                "1234.5",
                "one thousand, two hundred thirty-four point five.",
            ),
            ("5-3 = 2", "five minus three equals two."),
            ("COVID-19 and F-16", "covid nineteen and f sixteen."),
            ("it is -5 outside", "it is minus five outside."),
            ("one wish - 5 more", "one wish, five more."),
            ("£20", "twenty pounds."),
            ("£1.01", "one pound, one penny."),
            (
                "€2.50 or ¥1,000",
                "two euros, fifty cents or one thousand yen.",
            ),
            ("$2.5", "two dollars, fifty cents."),
            ("$2.5 million", "two point five million dollars."),
            ("$3M", "three million dollars."),
            ("$2.475", "two point four seven five dollars."),
            ("$0.00", "zero dollars."),
            (
                "20°C or 68 °F at 45°",
                "twenty degrees celsius or sixty-eight degrees fahrenheit at forty-five degrees.",
            ),
            ("3 × 4 ÷ 2", "three times four over two."),
            ("5 m²", "five m squared."),
            ("www.example.com", "w w w dot example dot com."),
            ("I <3 you", "i heart you."),
            ("f(x)dx", "f, x, dx."),
        ]);
    }

    #[test]
    fn other_alphabets_are_written_in_latin_letters() {
        check(&[
            (
                "“Crème brûlée” \u{2014} it’s naïve…",
                "creme brulee, it's naive...",
            ),
            ("Straße, Ærø and Łódź", "strasse, aero and lodz."),
            ("Москва и Щёлково", "moskva i shchelkovo."),
            ("Αθήνα", "athena."),
            // Nothing is left of what has no likeness.
            ("北京", ""),
            ("🙂 ok", "ok."),
        ]);
    }

    /// Any text comes out in the characters that the model knows, and none
    /// makes a rule fail.
    #[test]
    fn any_text_comes_out_clean() {
        let mut rng = Rng(77);
        let pieces: Vec<char> =
            "0123456789.,:;/-+*$£€¥°#%()[]{}<>=~'\"?!@& \nabzKMBTstndrhCF\u{e9}\u{2014}ßЖ北"
                .chars()
                .collect();
        for _ in 0..4000 {
            let length = rng.next() % 40;
            let text: String = (0..length)
                .map(|_| pieces[rng.next() as usize % pieces.len()])
                .collect();
            let cleaned = clean(&text);
            assert!(
                cleaned
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b" .,!?'$%&*-".contains(&b)),
                "{text:?} became {cleaned:?}"
            );
            assert!(
                !cleaned.contains("  ") && cleaned.trim() == cleaned,
                "{text:?}"
            );
        }
        // A long text of the kinds that make expressions slow.
        for part in ["1", "1,", "1.", "(", "Aa", "a.", "-", "$"] {
            let long = part.repeat(20_000);
            let start = std::time::Instant::now();
            clean(&long);
            println!("{part:?}: {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
        }
    }
}
