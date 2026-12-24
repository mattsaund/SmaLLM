//! The texts of Pocket TTS and of Phonon, which is built on it: what changes
//! in a text before the model reads it, and where a long one is cut.
//!
//! Both learned from single sentences that start with a capital and end with
//! a full stop, a question mark or an exclamation mark. Without one, the last
//! word is often said wrong or twice, and of a text of much more than 50
//! tokens some words are left out. So a text is tidied up and cut after its
//! sentences, after its clauses where a sentence is too long, and each piece
//! is tidied up again.
//!
//! The rules are those of the models' own code. Pocket TTS's are in
//! `models/text_chunking.py`, with settings for each language in
//! `config/*.yaml`. Phonon's are the normalizer of its tokenizer
//! (`tokenizer.5.0.0.json`), and its texts are cut in the same places.
//! llama.cpp has the first and shorter version of Pocket TTS's rules and
//! uses it for both. Phonon's runtime also writes numbers, amounts and dates
//! as words, which neither engine does: the model reads the digits.

use crate::tokenizer::{Tokenizer, is_letter, is_number, without_accent};

/// The most tokens of a piece, `MAX_TOKEN_PER_CHUNK` in Pocket TTS's code.
const PIECE_TOKENS: usize = 50;

/// The signs that end a sentence, and those after which a sentence that is
/// too long is cut.
const ENDS: [&str; 4] = [".", "!", "...", "?"];
const PAUSES: [&str; 3] = [",", ";", ":"];

/// Quotes and brackets that open before a word, and those that close after
/// the sign that ends a sentence.
const OPENERS: &str = "\"'\u{201c}\u{2018}([\u{ab}";
const CLOSERS: &str = "\"'\u{201d}\u{2019})]\u{bb}";

/// The signs a text may end with, and those that a full stop replaces.
const LAST: &str = ".!?\u{2026}";
const WEAK: &str = ",;:-\u{2013}\u{2014}";

/// Short words whose full stop never ends a sentence, since a name or an
/// example follows.
const TITLES: [&str; 9] = [
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Rev.", "vs.", "e.g.", "i.e.",
];

/// The tokens that are looked at for a closing quote, which may take several.
const CLOSER_TOKENS: usize = 8;

/// Characters, each of which becomes the text beside them.
type Replaced = &'static [(&'static str, &'static str)];

/// Signs that the weights of most languages never met: quotes and brackets
/// are left out, and a dash is read as a comma.
const PLAIN: Replaced = &[
    ("\"\u{201c}\u{201d}\u{201e}\u{ab}\u{bb}()[]", ""),
    ("\u{2018}\u{2019}", "'"),
    ("\u{2013}", ","),
];
const FRENCH: Replaced = &[
    ("\"\u{201c}\u{201d}\u{201e}\u{ab}\u{bb}()[]", ""),
    ("\u{2018}\u{2019}", "'"),
    (":\u{2013}", ","),
];
const GERMAN: Replaced = &[
    ("\"\u{201c}\u{201d}\u{201e}\u{ab}\u{bb}()[]", ""),
    ("\u{2018}\u{2019}", "'"),
    ("\u{2013}\u{2014}", ","),
];
const SPANISH: Replaced = &[
    ("\"\u{201c}\u{201d}\u{201e}\u{ab}\u{bb}()[]\u{a1}\u{bf}", ""),
    ("\u{2018}\u{2019}", "'"),
    ("\u{2013}", ","),
];

/// The English weights know quotes, but not all their shapes.
const ENGLISH: Replaced = &[("\u{2018}\u{2019}", "'"), ("\u{201c}\u{201d}", "\"")];
const ENGLISH_2026: Replaced = &[("\u{2018}\u{2019}", "'")];
const ENGLISH_SMALL: Replaced = &[("\u{2018}\u{2019}", "'"), ("\u{2013}\u{2014}", ",")];

/// Letters that keep their marks in Phonon's texts. All others lose them.
const KEPT: &str = "ÀÁÂÃÄÅÇÈÉÊËÍÎÏÑÓÔÕÖÙÚÛÜàáâãäåçèéêëíîïñóôõöùúûü";

/// The first letters that Phonon's texts get as capitals, besides a to z.
/// Those of its rules that keep their marks, and no others.
const CAPITALS: &str = "àáâãäåçèéêíñóôöøúüđıłάέίαγδεηικλμνοπρςστυόабвгдежзийклмнопрстухчшыьюяі";

/// What is done with the texts of one set of weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rules {
    /// Pocket TTS's: characters that are replaced, whether semicolons become
    /// commas, whether a short text gets spaces before it, and the frames
    /// after the end, where they do not depend on the words (0 where they do).
    Pocket {
        replace: Replaced,
        semicolons: bool,
        pad: bool,
        after: usize,
    },
    Phonon,
}

/// A piece of a text, ready to be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Piece {
    pub text: String,
    /// How many words it has.
    pub words: usize,
}

impl Rules {
    /// The rules of the weights that a file calls `variant`
    /// (`clip.gen.audio.model_variant`), which for Pocket TTS is the name of
    /// their settings.
    pub(super) fn of(variant: &str) -> Rules {
        let (replace, semicolons) = match variant.split('_').next().unwrap_or_default() {
            "phonon" => return Rules::Phonon,
            "english" if matches!(variant, "english" | "english_2026-10") => (ENGLISH, false),
            "english" if ["_18m", "_7m", "_2m"].iter().any(|m| variant.contains(m)) => {
                (ENGLISH_SMALL, false)
            }
            "english" => (ENGLISH_2026, false),
            "french" => (FRENCH, true),
            "german" => (GERMAN, true),
            "spanish" => (SPANISH, false),
            "dutch" | "italian" | "portuguese" => (PLAIN, false),
            _ => (&[][..], false),
        };
        Rules::Pocket {
            replace,
            semicolons,
            pad: variant == "english_2026-01",
            // The first weights of this name asked for them.
            after: if variant == "french_24l" { 8 } else { 0 },
        }
    }

    /// The frames that are kept from the one that ends the speech on, after a
    /// piece of `words` words. A short one is given more time to fade.
    pub(super) fn frames_after_end(&self, words: usize) -> usize {
        match *self {
            Rules::Pocket { after: 0, .. } if words <= 4 => 5,
            Rules::Pocket { after: 0, .. } => 3,
            Rules::Pocket { after, .. } => after,
            Rules::Phonon if words <= 4 => 4,
            Rules::Phonon => 2,
        }
    }

    /// `text` in the pieces that are spoken one after another. None for a
    /// text with nothing to say.
    pub(super) fn pieces(&self, tokenizer: &Tokenizer, text: &str) -> Vec<Piece> {
        let Some(whole) = self.prepare(text) else {
            return Vec::new();
        };
        let whole = whole.text.trim();
        let ids = tokenizer.encode(whole, false, false);
        let parts = match ids.len() <= PIECE_TOKENS {
            true => vec![whole.to_string()],
            false => split(tokenizer, &ids),
        };
        parts.iter().filter_map(|part| self.prepare(part)).collect()
    }

    /// `text` as the model reads it. `None` where nothing is left of it.
    fn prepare(&self, text: &str) -> Option<Piece> {
        match *self {
            Rules::Pocket {
                replace,
                semicolons,
                pad,
                ..
            } => pocket(text, replace, semicolons, pad),
            Rules::Phonon => phonon(text),
        }
    }
}

/// `prepare_text_prompt` of Pocket TTS's code.
fn pocket(text: &str, replace: Replaced, semicolons: bool, pad: bool) -> Option<Piece> {
    let mut text = text.trim().to_string();
    if !replace.is_empty() {
        let mut clean = String::with_capacity(text.len());
        for c in text.chars() {
            match replace.iter().find(|(from, _)| from.contains(c)) {
                Some((_, to)) => clean.push_str(to),
                None => clean.push(c),
            }
        }
        text = without_stray_commas(&words_apart(&clean));
    }
    if text.is_empty() {
        return None;
    }
    // Double spaces become single once, as Python's `replace` makes them.
    text = text.replace(['\n', '\r'], " ").replace("  ", " ");
    if semicolons {
        text = text.replace(';', ",");
    }
    let words = text.split_whitespace().count();
    let opening = text.len() - text.trim_start_matches(|c| OPENERS.contains(c)).len();
    capitalize(&mut text, opening);
    end(&mut text);
    if pad && text.split_whitespace().count() < 5 {
        text.insert_str(0, "        ");
    }
    Some(Piece { text, words })
}

/// The normalizer of Phonon's tokenizer, rule by rule.
fn phonon(text: &str) -> Option<Piece> {
    // Dashes, brackets, bullets, arrows, pictures and controls part words.
    // Heavy quotes are among the pictures, so all quotes are made plain first.
    let part = |c| match fold(c) {
        c if parts_words(c) => ' ',
        c => c,
    };
    let text = words_apart(&text.chars().map(part).collect::<String>());
    // A semicolon and a bracket are a pause, and so is a colon beside a space.
    let mut paused = String::with_capacity(text.len() + 8);
    let mut before = ' ';
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        let next = *chars.peek().unwrap_or(&' ');
        match c {
            ';' | '(' | ')' => paused.push_str(", "),
            ':' if before == ' ' || next == ' ' => paused.push_str(", "),
            c => paused.push(c),
        }
        before = c;
    }
    // Of several signs in a row, the last full stop or comma stays.
    let mut text = words_apart(&without_runs(&paused));
    text.truncate(text.trim_end_matches('"').len());
    if [".'", "!'", "?'", ",'", ";'"]
        .iter()
        .any(|end| text.ends_with(end))
    {
        text.pop();
    }
    let mut text = text.trim().to_string();
    if text.is_empty() {
        return None;
    }
    if text.starts_with(|c: char| c.is_ascii() || CAPITALS.contains(c)) {
        capitalize(&mut text, 0);
    }
    if text.chars().last().is_some_and(is_word) {
        text.push('.');
    }
    let words = text.split_whitespace().count();
    Some(Piece { text, words })
}

/// What Phonon's tokenizer reads for `c`: plain quotes and hyphens, plain
/// letters for those whose marks its languages do not write, and digits and
/// letters on the line for those below it.
fn fold(c: char) -> char {
    match c {
        ' '..='~' if c != '`' => c,
        '\u{ab}'
        | '\u{bb}'
        | '\u{2039}'
        | '\u{203a}'
        | '\u{201c}'..='\u{201f}'
        | '\u{2033}'
        | '\u{2036}'
        | '\u{2e42}'
        | '\u{275d}'
        | '\u{275e}'
        | '\u{2760}'
        | '\u{301d}'..='\u{301f}'
        | '\u{ff02}' => '"',
        '`'
        | '\u{b4}'
        | '\u{2b9}'
        | '\u{2bb}'
        | '\u{2bc}'
        | '\u{2018}'..='\u{201b}'
        | '\u{2032}'
        | '\u{2035}'
        | '\u{275b}'
        | '\u{275c}'
        | '\u{275f}'
        | '\u{ff07}' => '\'',
        '\u{2010}'..='\u{2012}' | '\u{2015}' => '-',
        '\u{2026}' => '.',
        '\u{2080}'..='\u{2089}' => char::from(b'0' + (c as u32 - 0x2080) as u8),
        '\u{208a}' => '+',
        '\u{208b}' => '-',
        '\u{2090}' => 'a',
        '\u{2091}' => 'e',
        '\u{2092}' => 'o',
        '\u{2093}' => 'x',
        '\u{2095}'..='\u{209c}' => char::from(b"hklmnpst"[(c as u32 - 0x2095) as usize]),
        '\u{1d62}' => 'i',
        '\u{2c7c}' => 'j',
        // The signs for Kelvin and Angstrom stay, whatever Unicode makes of them.
        '\u{212a}' | '\u{212b}' => c,
        c if KEPT.contains(c) => c,
        c => match without_accent(c) {
            plain if plain.is_ascii_alphabetic() => plain,
            _ => c,
        },
    }
}

/// Whether Phonon's tokenizer reads a space for `c`.
fn parts_words(c: char) -> bool {
    c.is_control()
        || c.is_whitespace()
        || matches!(
            c,
            '*' | '[' | ']' | '{' | '}'
                | '\u{b7}' | '\u{200d}' | '\u{2013}' | '\u{2014}' | '\u{2022}' | '\u{2023}'
                | '\u{2190}'..='\u{2193}' | '\u{25e6}' | '\u{2600}'..='\u{27bf}'
                | '\u{2b00}'..='\u{2bff}' | '\u{fe0f}' | '\u{1f000}'..='\u{1faff}'
        )
}

/// `text` without what stands before the last full stop or comma of each run
/// of signs and spaces: `"wait ... , what?!."` becomes `"wait, what."`. A
/// dollar sign after a digit is no part of a run.
fn without_runs(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let in_run = |at: usize| match chars[at] {
        '$' => at == 0 || !chars[at - 1].is_ascii_digit(),
        c => c.is_whitespace() || "!()*,-./:;<=>?[\\]^_`{|}~".contains(c),
    };
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    while at < chars.len() {
        let end = (at..chars.len())
            .find(|&i| !in_run(i))
            .unwrap_or(chars.len());
        let last = (at..end).rev().find(|&i| matches!(chars[i], '.' | ','));
        out.extend(&chars[last.unwrap_or(at)..end]);
        if let Some(&c) = chars.get(end) {
            out.push(c);
        }
        at = end + 1;
    }
    out
}

/// The words of `text` with one space between them.
fn words_apart(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    words.join(" ")
}

/// Whether `c` is a letter or a number, as Python's `isalnum` sees it.
fn is_word(c: char) -> bool {
    is_letter(c) || is_number(c)
}

/// Leaves out a comma, a semicolon or a colon right after the end of a
/// sentence. Quotes that were left out bring it there: `"Hi?", she said`.
fn without_stray_commas(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        out.push(c);
        rest = &rest[c.len_utf8()..];
        let stray = rest.trim_start().strip_prefix([',', ';', ':']);
        if let (Some(after), true) = (stray, LAST.contains(c)) {
            rest = after;
        }
    }
    out
}

/// Makes the letter at the byte `at` of `text` a capital, of any script that
/// has them.
fn capitalize(text: &mut String, at: usize) {
    let Some(first) = text[at..].chars().next() else {
        return;
    };
    if !first.is_uppercase() {
        let capital: String = first.to_uppercase().collect();
        text.replace_range(at..at + first.len_utf8(), &capital);
    }
}

/// Makes `text` end as a sentence does. Closing quotes and brackets may
/// follow the sign. A comma, a colon or a dash becomes a full stop, and
/// anything else gets one.
fn end(text: &mut String) {
    let core = text.trim_end_matches(|c| c == ' ' || CLOSERS.contains(c));
    let Some(last) = core.chars().last().filter(|&c| !LAST.contains(c)) else {
        return;
    };
    if WEAK.contains(last) {
        let closers = text[core.len()..].trim().to_string();
        let words = core.trim_end_matches(|c| c == ' ' || WEAK.contains(c));
        text.truncate(words.len());
        text.push('.');
        text.push_str(&closers);
    } else {
        text.push('.');
    }
}

/// The text of `ids` in parts of up to [`PIECE_TOKENS`] tokens
/// (`split_into_best_sentences`): sentences, a sentence that is too long in
/// clauses, and as many of these together as fit.
fn split(tokenizer: &Tokenizer, ids: &[u32]) -> Vec<String> {
    let pauses = marks(tokenizer, &PAUSES);
    let mut parts: Vec<(usize, String)> = Vec::new();
    // A part that ends with a decimal number stays with the next one: with
    // its last comma made a full stop, "a fee of $822.95," would be heard as
    // the end of the sentence before the decimals.
    let mut add = |count: usize, part: String| match parts.last_mut() {
        Some((total, last)) if ends_with_decimals(last) => {
            *total += count;
            last.truncate(last.trim_end().len());
            last.push(' ');
            last.push_str(part.trim());
        }
        _ => parts.push((count, part)),
    };
    for (count, sentence) in cut(tokenizer, ids, &marks(tokenizer, &ENDS)) {
        if count <= PIECE_TOKENS {
            add(count, sentence);
            continue;
        }
        let ids = tokenizer.encode(sentence.trim(), false, false);
        let clauses = cut(tokenizer, &ids, &pauses);
        clauses
            .into_iter()
            .for_each(|(count, clause)| add(count, clause));
    }
    let mut together: Vec<(usize, String)> = Vec::new();
    for (count, part) in parts {
        match together.last_mut() {
            Some((total, last)) if *total + count <= PIECE_TOKENS => {
                *total += count;
                last.push(' ');
                last.push_str(&part);
            }
            _ => together.push((count, part)),
        }
    }
    together.into_iter().map(|(_, part)| part).collect()
}

/// The tokens of `signs`, alone or in one token with a closing quote or
/// bracket.
fn marks(tokenizer: &Tokenizer, signs: &[&str]) -> Vec<u32> {
    let mut found = Vec::new();
    for sign in signs {
        let closed = CLOSERS.chars().map(|closer| format!("{sign}{closer}"));
        for text in std::iter::once(sign.to_string()).chain(closed) {
            let ids = tokenizer.encode(&text, false, false);
            found.extend(
                ids.into_iter()
                    .filter(|&id| decode(tokenizer, &[id]) == text),
            );
        }
    }
    found.sort_unstable();
    found.dedup();
    found
}

/// The text of `ids` without the space before its first word, as
/// SentencePiece writes it.
fn decode(tokenizer: &Tokenizer, ids: &[u32]) -> String {
    let text = tokenizer.decode(ids, false);
    match text.strip_prefix(' ') {
        Some(rest) => rest.to_string(),
        None => text,
    }
}

/// `ids` cut after each run of the tokens of `marks` that ends a sentence or
/// a clause, as the number of tokens and the text of each part.
fn cut(tokenizer: &Tokenizer, ids: &[u32], marks: &[u32]) -> Vec<(usize, String)> {
    let (mut parts, mut start, mut after_mark) = (Vec::new(), 0, false);
    for (at, id) in ids.iter().enumerate() {
        if marks.contains(id) {
            after_mark = true;
        } else if std::mem::take(&mut after_mark) && !is_inner(tokenizer, ids, at) {
            let next = after_closers(tokenizer, ids, at);
            if next < ids.len() {
                parts.push((next - start, decode(tokenizer, &ids[start..next])));
                start = next;
            }
        }
    }
    parts.push((ids.len() - start, decode(tokenizer, &ids[start..])));
    parts
}

/// Whether the sign before the token `at` ends nothing: a letter or a digit
/// follows without a space ("3.14", "4 p.m.", "www.kyutai.org"), or it
/// belongs to a title or to "e.g.".
fn is_inner(tokenizer: &Tokenizer, ids: &[u32], at: usize) -> bool {
    let sign = decode(tokenizer, &ids[at - 1..=at]);
    if sign.chars().nth(1).is_some_and(is_word) {
        return true;
    }
    let from = at.saturating_sub(6);
    let before = decode(tokenizer, &ids[from..at]);
    let mut words = before.split_whitespace();
    let last = words.next_back().is_some_and(|word| TITLES.contains(&word));
    // The first word may have begun before the tokens that are looked at.
    last && (from == 0 || words.next().is_some())
}

/// Where the part from the token `at` on starts, after the quotes and
/// brackets that close right after the sign before it. One token may hold
/// only some bytes of a quote, so they are read together. A quote after a
/// space opens the next sentence.
fn after_closers(tokenizer: &Tokenizer, ids: &[u32], at: usize) -> usize {
    let sign = decode(tokenizer, &ids[at - 1..at]).len();
    let mut start = at;
    for end in at + 1..=ids.len().min(at + CLOSER_TOKENS) {
        let text = decode(tokenizer, &ids[at - 1..end]);
        let after = text.get(sign..).unwrap_or_default();
        let part = |c: char| c == char::REPLACEMENT_CHARACTER;
        if after.is_empty() || !after.chars().all(|c| part(c) || CLOSERS.contains(c)) {
            break;
        }
        if !after.contains(part) {
            start = end;
        }
    }
    start
}

/// Whether `text` ends with a number that has decimals, signs after it aside.
fn ends_with_decimals(text: &str) -> bool {
    let core = text.trim_end_matches(|c: char| !is_word(c) && c != '_');
    let whole = core.trim_end_matches(char::is_numeric);
    let before = whole.strip_suffix(['.', ',']);
    whole.len() < core.len() && before.is_some_and(|before| before.ends_with(char::is_numeric))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;

    /// A vocabulary of single characters, all bytes, three full stops in one
    /// token, and a full stop with a quote in one.
    fn letters() -> Tokenizer {
        let mut tokens = vec![b"<unk>".to_vec(), b"<s>".to_vec(), b"</s>".to_vec()];
        tokens.extend((0..=255u8).map(|byte| format!("<0x{byte:02X}>").into_bytes()));
        let mut kinds = vec![2, 3, 3];
        kinds.resize(tokens.len(), 6);
        let mut scores = vec![0.0f32; tokens.len()];
        let single = ('a'..='z').chain('A'..='Z').chain('0'..='9');
        for c in single.chain("\u{2581}.,;:!?'\"()$-".chars()) {
            tokens.push(c.to_string().into_bytes());
        }
        tokens.extend([b"...".to_vec(), b".\"".to_vec()]);
        kinds.resize(tokens.len(), 1);
        scores.resize(tokens.len(), -5.0);
        let tokens: Vec<&[u8]> = tokens.iter().map(Vec::as_slice).collect();
        let mut builder = Builder::new();
        builder
            .string("tokenizer.ggml.model", "t5")
            .strings("tokenizer.ggml.tokens", &tokens)
            .f32s("tokenizer.ggml.scores", &scores)
            .i32s("tokenizer.ggml.token_type", &kinds)
            .bool("tokenizer.ggml.add_space_prefix", true)
            .bool("tokenizer.ggml.remove_extra_whitespaces", false);
        Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).unwrap()
    }

    fn check(variant: &str, cases: &[(&str, &str)]) {
        for &(text, expected) in cases {
            let piece = Rules::of(variant).prepare(text).unwrap();
            assert_eq!(piece.text, expected, "{variant}: {text:?}");
        }
    }

    #[test]
    fn a_text_becomes_a_sentence() {
        let english = [
            ("  hello world\n", "Hello world."),
            ("Already done!", "Already done!"),
            ("\"hello,\" she said", "\"Hello,\" she said."),
            // What is weaker than a full stop makes way for one.
            ("one, two \u{2014}", "One, two."),
            ("(one, two:)", "(One, two.)"),
            ("Really?)", "Really?)"),
            ("a rise of 5 %", "A rise of 5 %."),
            ("don\u{2019}t say \u{201c}no\u{201d}", "Don't say \"no\"."),
            // Letters of any script.
            ("école ouverte", "École ouverte."),
            ("नमस्ते दुनिया", "नमस्ते दुनिया."),
        ];
        check("english", &english);
        check("", &[("a\r\nb", "A b."), ("a;    b", "A;  b.")]);
        // Quotes that go may leave a comma behind.
        check("italian", &[("\"Vai?\", disse [lui]", "Vai? disse lui.")]);
        check(
            "german_24l",
            &[("Ja; gut \u{2014} nein", "Ja, gut , nein.")],
        );
        check(
            "french",
            &[("\u{ab} Oui \u{bb}: dit-il; non", "Oui , dit-il, non.")],
        );
        check("spanish", &[("\u{bf}Qué tal?", "Qué tal?")]);
        check("english_7m_2026-10", &[("so \u{2013} yes", "So , yes.")]);
        // One set of weights wants a short text further on.
        let padded = [
            ("hi there", "        Hi there."),
            ("one two three four five", "One two three four five."),
        ];
        check("english_2026-01", &padded);
        for (variant, text) in [("", " \n "), ("italian", "\"\""), ("phonon", "\u{2022} ")] {
            assert_eq!(Rules::of(variant).prepare(text), None, "{variant}");
        }
    }

    #[test]
    fn phonon_reads_plain_signs_and_letters() {
        let cases = [
            ("hello world", "Hello world."),
            // Marks that its languages do not write go, and the others stay.
            (
                "\u{201c}Café\u{201d} \u{2013} naïve, Ľuboš",
                "\"Café\" naïve, Lubos.",
            ),
            ("H\u{2082}O \u{2192} water", "H2O water."),
            ("\u{1f600} it\u{2019}s fine", "It's fine."),
            ("wait\u{2026}", "Wait."),
            // Of signs in a row, the last full stop or comma stays.
            ("wait ... , what?!.", "Wait, what."),
            ("what?!", "What?!"),
            ("5$, or $5", "5$, or $5."),
            ("note: 10:30 (or later)", "Note, 10:30, or later,"),
            // Nothing closes a quote at the end.
            ("he said \"stop.\"", "He said \"stop."),
            ("it's 'fine.'", "It's 'fine."),
            ("the '90s'", "The '90s'"),
            ("\u{275d}well\u{275e} \u{2764} so", "\"well\" so."),
            // Not every letter has its capital in the rules.
            ("élan", "Élan."),
            ("æther", "æther."),
            ("łódź", "Łódz."),
            ("5 \u{212b}", "5 \u{212b}."),
        ];
        check("phonon", &cases);
    }

    #[test]
    fn a_long_text_is_cut_after_its_sentences() {
        let tokenizer = letters();
        let pieces = |text: &str| -> Vec<(String, usize)> {
            let pieces = Rules::of("english").pieces(&tokenizer, text);
            let pieces = pieces.into_iter();
            pieces.map(|piece| (piece.text, piece.words)).collect()
        };
        let own = |text: &str, words: usize| (text.to_string(), words);
        // Neither a title, nor decimals, nor "e.g." ends a sentence, and what
        // closes one stays with it, also where it is a token with the full
        // stop, as `."` is here.
        assert_eq!(
            pieces("Dr. Miller paid $3.14 for it. He said \"Stop.\" Then he left, e.g. by car."),
            [
                own("Dr. Miller paid $3.14 for it. He said \"Stop.\"", 9),
                own("Then he left, e.g. by car.", 6),
            ]
        );
        assert_eq!(
            pieces("(They came one after the other and they sat.) then it all began again... so"),
            [
                own("(They came one after the other and they sat.)", 9),
                own("Then it all began again... so.", 6),
            ]
        );
        // A sentence that is too long is cut after its commas, but not after
        // one that follows decimals.
        assert_eq!(
            pieces(
                "the whole of the work came to a fee of $822.95, which nobody wanted to pay, \
                 so it was left"
            ),
            [
                own(
                    "The whole of the work came to a fee of $822.95, which nobody wanted to pay.",
                    16
                ),
                own("So it was left.", 4),
            ]
        );
        assert_eq!(pieces("short; text"), [own("Short; text.", 2)]);
        assert_eq!(pieces(" "), []);
    }

    #[test]
    fn a_quote_of_several_tokens_stays_whole() {
        // The curly quotes are three tokens of a byte each.
        let tokenizer = letters();
        let ids = tokenizer.encode("a.\u{201d} b. \u{201c}c", false, false);
        let ends = marks(&tokenizer, &ENDS);
        let parts: Vec<(usize, String)> = cut(&tokenizer, &ids, &ends);
        let own = |count: usize, text: &str| (count, text.to_string());
        assert_eq!(
            parts,
            [own(6, "a.\u{201d}"), own(3, "b."), own(5, "\u{201c}c")]
        );
    }

    #[test]
    fn the_end_fades_as_long_as_the_weights_need() {
        let frames = |variant: &str| [4, 5].map(|words| Rules::of(variant).frames_after_end(words));
        assert_eq!(frames("english"), [5, 3]);
        assert_eq!(frames("french_24l"), [8, 8]);
        assert_eq!(frames("phonon"), [4, 2]);
    }
}
