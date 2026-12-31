//! Vocabularies that llama.cpp splits in another way than the models' own tokenizers.
//!
//! A model reads best what it was trained on, so these rules are those of the models'
//! `tokenizer.json`, and go before the ones in `pretok_table.rs`.

use super::pretok::Family;

/// Runs of punctuation, with the symbols of ASCII that count as such.
const PUNCTUATION: &str = r"[\p{P}$+<=>^`|~]+";

/// Names that mean the rules of another family.
///
/// GigaChat's vocabulary keeps the ending of "don't" and the bracket of "(a" with the
/// word, as GPT-4o's does. llama.cpp takes it for one like GPT-2's.
pub(super) const SAME_AS: [(&str, &str); 1] = [("gigachat", "gpt-4o")];

pub(super) static OWN: [Family; 5] = [
    // Punctuation is parted from what is around it first, so the spaces before it stay
    // together. That matters in code, where many lines begin with spaces and a bracket: the
    // logarithm of how probable four short programs are to Falcon3 1B is -342 with this
    // rule and -564 without.
    Family {
        names: &["falcon3"],
        patterns: &[
            PUNCTUATION,
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
            r"[0-9]",
        ],
        ignore_merges: false,
        add_bos: true,
        escape_spaces: false,
        raw_bytes: false,
    },
    Family {
        names: &["falcon-h1"],
        patterns: &[
            PUNCTUATION,
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ],
        ignore_merges: false,
        add_bos: true,
        escape_spaces: false,
        raw_bytes: false,
    },
    // The end of a line may have two characters, as on Windows.
    Family {
        names: &["laguna"],
        patterns: &[
            r"(?:\r?\n)+|(?:(?!\r?\n)[^\n])+",
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ],
        ignore_merges: false,
        add_bos: false,
        escape_spaces: false,
        raw_bytes: false,
    },
    // The digits of a number come in groups of three, counted from its end, but only where
    // no letter follows it. "2026" is "2" and "026", and in "2026年" it is "202" and "6".
    Family {
        names: &["tiny_aya", "cohere2moe"],
        patterns: &[
            r"\d{1,3}(?=(?:\d{3})*\b)",
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ],
        ignore_merges: false,
        add_bos: false,
        escape_spaces: false,
        raw_bytes: false,
    },
    // As in `pretok_table.rs`, but a word that is a token goes through the merges like any
    // other. They never lead to the token of a single " é".
    Family {
        names: &["youtu"],
        patterns: &[
            r"[\uAC00-\uD7A3\u3131-\u318E]+|[\uFF01\u2026\u201C\u201D\u2018\u2019\u2014\uFF1A\uFF1B\uFF0C\u3001-\u303F\uFE30-\uFE4F]+|[\u3105-\u312F]+|[\u4E00-\u9FA5\u3040-\u309F\u30A0-\u30FF]+",
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ],
        ignore_merges: false,
        add_bos: false,
        escape_spaces: false,
        raw_bytes: false,
    },
];
