//! Composes the characters of a text, into Unicode's normal form C (UAX #15).
//! An `e` with an accent after it becomes `é`, and the letters of Hangul
//! become syllables. Nearly all text is written that way already, but the
//! names of files on a Mac and what some keyboards give are not.
//!
//! The tokenizers of many models do this before anything else, so the models
//! never saw the parts apart. [`composes`] names them.

use std::borrow::Cow;

use super::unicode_maps::{CHANGES, CLASSES, COMPOSITIONS, DECOMPOSITIONS};

/// The families of BPE vocabularies whose own tokenizers compose text, by
/// their names in `tokenizer.ggml.pre`: those whose `tokenizer.json` has the
/// normalizer NFC. Files made since late 2026 say so themselves, in
/// `tokenizer.ggml.normalizer.nfc`. llama.cpp composes for `raon` alone, and
/// follows the key for Unigram vocabularies only.
const FAMILIES: [&str; 18] = [
    "bailingmoe",
    "bailingmoe2",
    "command-r",
    "deepseek-r1-qwen",
    "exaone-moe",
    "f2llmv2",
    "jina-v1-en",
    "k2-horizon",
    "kormo",
    "megrez",
    "minimax-m2",
    "modern-bert",
    "mpt",
    "olmo",
    "qwen2",
    "qwen35",
    "raon",
    "seed-coder",
];

/// Whether a file with this name of a family and this architecture has a
/// vocabulary of composed text, where the file itself does not say.
pub(super) fn composes(family: &str, architecture: &str) -> bool {
    // Kolibri has a vocabulary of its own that is split into words as Qwen's.
    // Bienenelfe is its newer name.
    FAMILIES.contains(&family) && !matches!(architecture, "kolibri1" | "bienenelfe1")
}

/// The bits of a character in `DECOMPOSITIONS`, and of two of them.
const CODE: u64 = (1 << 21) - 1;
const PAIR: u64 = (1 << 42) - 1;

/// Hangul syllables, which are composed by arithmetic: 19 leading consonants
/// with 21 vowels, and one of 27 trailing consonants or none.
const SYLLABLE: u32 = 0xAC00;
const SYLLABLES: u32 = 19 * BLOCK;
const BLOCK: u32 = 21 * TAILS;
const LEAD: u32 = 0x1100;
const VOWEL: u32 = 0x1161;
const TAIL: u32 = 0x11A7;
const TAILS: u32 = 28;

/// `text` with its characters composed. Text that is composed already comes
/// back as it is.
pub(super) fn compose(text: &str) -> Cow<'_, str> {
    let mut out = String::new();
    // What is before `copied` is in `out`. At `base` is the last character
    // that nothing before it can change.
    let (mut copied, mut base) = (0, 0);
    let mut cluster = Vec::new();
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        if !may_change(c) {
            base = at;
            continue;
        }
        let mut end = at + c.len_utf8();
        while let Some((at, c)) = chars.next_if(|&(_, c)| may_change(c)) {
            end = at + c.len_utf8();
        }
        out.push_str(&text[copied..base]);
        cluster.clear();
        for c in text[base..end].chars() {
            decompose(c as u32, &mut cluster);
        }
        compose_cluster(&mut cluster);
        out.extend(cluster.iter().filter_map(|&(code, _)| char::from_u32(code)));
        (copied, base) = (end, end);
    }
    if copied == 0 {
        return Cow::Borrowed(text);
    }
    out.push_str(&text[copied..]);
    Cow::Owned(out)
}

/// The first code point of the full decomposition of `c`, which for an
/// accented letter is the letter without its accent.
pub(crate) fn decompose_first(c: char) -> char {
    let mut code = c as u32;
    if let Some([lead, ..]) = syllable(code) {
        code = lead;
    }
    while let Some((first, _)) = parts(code) {
        code = first;
    }
    char::from_u32(code).unwrap_or(c)
}

/// Whether `c` may join the character before it, change places with it, or
/// become others by itself. Some for which it is false can still take in the
/// one after them.
fn may_change(c: char) -> bool {
    let code = c as u32;
    // Ordinary text of most scripts ends here.
    if code < 0x300 || matches!(code, 0x3400..=0xA66E | 0xAC00..=0xF8FF) {
        return false;
    }
    let index = CHANGES.partition_point(|&(_, last)| last < code);
    CHANGES.get(index).is_some_and(|&(first, _)| first <= code)
}

/// The class of a mark, which says where on its letter it stands. Marks of
/// different classes may trade places. Letters have class 0.
fn class(code: u32) -> u8 {
    let index = CLASSES.partition_point(|&start| start >> 8 <= code);
    index.checked_sub(1).map_or(0, |i| CLASSES[i] as u8)
}

/// The one or two characters that `code` stands for, the second 0 where
/// there is only one. They may stand for others in turn.
fn parts(code: u32) -> Option<(u32, u32)> {
    let index = DECOMPOSITIONS
        .binary_search_by_key(&(code as u64), |entry| entry >> 43)
        .ok()?;
    let entry = DECOMPOSITIONS[index];
    Some(((entry >> 21 & CODE) as u32, (entry & CODE) as u32))
}

/// The letters of a Hangul syllable, the last one 0 where it has only two.
fn syllable(code: u32) -> Option<[u32; 3]> {
    let index = code.checked_sub(SYLLABLE).filter(|&i| i < SYLLABLES)?;
    let tail = index % TAILS;
    Some([
        LEAD + index / BLOCK,
        VOWEL + index % BLOCK / TAILS,
        if tail == 0 { 0 } else { TAIL + tail },
    ])
}

/// Adds what `code` stands for in full to `out`, each with its class.
fn decompose(code: u32, out: &mut Vec<(u32, u8)>) {
    if let Some(letters) = syllable(code) {
        let letters = letters.into_iter().filter(|&letter| letter != 0);
        out.extend(letters.map(|letter| (letter, 0)));
    } else if let Some((first, second)) = parts(code) {
        decompose(first, out);
        if second != 0 {
            decompose(second, out);
        }
    } else {
        out.push((code, class(code)));
    }
}

/// The character that two compose into, if there is one.
fn join(first: u32, second: u32) -> Option<u32> {
    if let (Some(lead), Some(vowel)) = (first.checked_sub(LEAD), second.checked_sub(VOWEL)) {
        if lead < 19 && vowel < 21 {
            return Some(SYLLABLE + lead * BLOCK + vowel * TAILS);
        }
    }
    if let (Some(index), Some(tail)) = (first.checked_sub(SYLLABLE), second.checked_sub(TAIL)) {
        if index < SYLLABLES && index % TAILS == 0 && (1..TAILS).contains(&tail) {
            return Some(first + tail);
        }
    }
    let pair = (first as u64) << 21 | second as u64;
    let entry = |&place: &u16| DECOMPOSITIONS[place as usize];
    let index = COMPOSITIONS
        .binary_search_by_key(&pair, |place| entry(place) & PAIR)
        .ok()?;
    Some((entry(&COMPOSITIONS[index]) >> 43) as u32)
}

/// Composes decomposed characters, each with its class. The marks of a letter
/// go into the order of their classes first. Then each joins the letter if
/// that makes a character, and if no other of its class stands between them.
fn compose_cluster(cluster: &mut Vec<(u32, u8)>) {
    for marks in cluster.chunk_by_mut(|before, after| before.1 != 0 && after.1 != 0) {
        marks.sort_by_key(|&(_, class)| class);
    }
    // The first `len` are done, and the letter that marks may join is one of
    // them.
    let (mut len, mut letter) = (0, None::<usize>);
    for at in 0..cluster.len() {
        let (code, class) = cluster[at];
        if let Some(letter) = letter {
            let next_to_it = len == letter + 1;
            let joined = match next_to_it || cluster[len - 1].1 < class {
                true => join(cluster[letter].0, code),
                false => None,
            };
            if let Some(joined) = joined {
                cluster[letter].0 = joined;
                continue;
            }
        }
        if class == 0 {
            letter = Some(len);
        }
        cluster[len] = (code, class);
        len += 1;
    }
    cluster.truncate(len);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_and_marks_compose() {
        for (text, composed) in [
            ("cafe\u{301} cre\u{300}me", "caf\u{E9} cr\u{E8}me"),
            // Two marks, in either order.
            ("Vie\u{323}\u{302}t", "Vi\u{1EC7}t"),
            ("Vie\u{302}\u{323}t", "Vi\u{1EC7}t"),
            ("\u{EA}\u{323}", "\u{1EC7}"),
            // A mark that joins past one below it, and one that cannot join
            // past another above.
            ("a\u{301}\u{327}", "\u{E1}\u{327}"),
            ("a\u{305}\u{301}", "a\u{305}\u{301}"),
            // Unicode's own example (UAX #15, figure 4).
            ("\u{1E9B}\u{323}", "\u{1E9B}\u{323}"),
            // Signs that are written as letters always.
            ("5 \u{212B}, 3 \u{2126}", "5 \u{C5}, 3 \u{3A9}"),
            ("\u{F900}", "\u{8C48}"),
            // Pairs that stay apart.
            ("\u{958}", "\u{915}\u{93C}"),
            ("\u{344}", "\u{308}\u{301}"),
            // Letters that join letters.
            ("\u{1112}\u{1161}\u{11AB}\u{1100}\u{1173}\u{11AF}", "한글"),
            ("\u{AC00}\u{11A8}\u{11A8}", "\u{AC01}\u{11A8}"),
            ("\u{9C7}\u{9BE}", "\u{9CB}"),
            ("\u{16D63}\u{16D68}", "\u{16D6A}"),
            // A mark without a letter.
            ("\u{301}a", "\u{301}a"),
            ("\u{301}\u{323}a", "\u{323}\u{301}a"),
        ] {
            assert_eq!(compose(text), composed, "{text:?}");
            assert_eq!(compose(composed), composed, "{composed:?}");
        }
    }

    #[test]
    fn composed_text_is_not_copied() {
        for text in ["", "plain", "Köln, Việt Nam, 한글, 東京, Москва, ไทย"] {
            assert!(matches!(compose(text), Cow::Borrowed(_)), "{text}");
        }
        // The tones of Thai are marks, which are looked at.
        assert_eq!(compose("น้ำ"), "น้ำ");
    }

    #[test]
    fn accents_come_off() {
        for (c, first) in [
            ('é', 'e'),
            ('ệ', 'e'),
            ('한', '\u{1112}'),
            ('e', 'e'),
            ('東', '東'),
        ] {
            assert_eq!(decompose_first(c), first, "{c}");
        }
    }

    #[test]
    fn families_that_compose() {
        assert!(composes("qwen2", "qwen3"));
        assert!(!composes("qwen2", "kolibri1"));
        assert!(!composes("qwen2", "bienenelfe1"));
        assert!(!composes("llama-bpe", "llama"));
        assert!(FAMILIES.is_sorted());
    }

    /// Unicode's own cases, in `NormalizationTest.txt` of the version the
    /// tables are of. `SMALLM_NORMALIZATION` names the file.
    #[test]
    #[ignore = "needs a file of the Unicode Character Database"]
    fn unicodes_own_cases() {
        let path = std::env::var("SMALLM_NORMALIZATION").expect("the file's path");
        let file = std::fs::read_to_string(path).unwrap();
        let mut count = 0;
        for line in file.lines().filter(|line| !line.starts_with(['#', '@'])) {
            let columns: Vec<String> = line
                .split(';')
                .take(5)
                .map(|codes| {
                    let codes = codes.split_whitespace();
                    let codes = codes.map(|code| u32::from_str_radix(code, 16).unwrap());
                    codes.map(|code| char::from_u32(code).unwrap()).collect()
                })
                .collect();
            let [source, nfc, nfd, nfkc, nfkd] = &columns[..] else {
                continue;
            };
            for text in [source, nfc, nfd] {
                assert_eq!(compose(text), *nfc, "{line}");
            }
            for text in [nfkc, nfkd] {
                assert_eq!(compose(text), *nfkc, "{line}");
            }
            count += 1;
        }
        assert!(count > 15_000, "{count} cases");
    }
}
