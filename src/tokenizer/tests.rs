//! Tokenizer tests on small hand-made vocabularies.
//!
//! Agreement with the reference tokenizer on real models is checked by the
//! golden tests in `tests/`.

use super::*;
use crate::gguf::testing::Builder;
use crate::sampler::{Sampler, SamplerConfig};

/// Builds a SentencePiece tokenizer from `(text, score, type)` entries.
fn sentencepiece(entries: &[(&str, f32, i32)], configure: impl Fn(&mut Builder)) -> Tokenizer {
    let texts: Vec<&[u8]> = entries.iter().map(|entry| entry.0.as_bytes()).collect();
    let scores: Vec<f32> = entries.iter().map(|entry| entry.1).collect();
    let types: Vec<i32> = entries.iter().map(|entry| entry.2).collect();
    let mut builder = Builder::new();
    builder
        .string("tokenizer.ggml.model", "llama")
        .strings("tokenizer.ggml.tokens", &texts)
        .f32s("tokenizer.ggml.scores", &scores)
        .i32s("tokenizer.ggml.token_type", &types);
    configure(&mut builder);
    Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).unwrap()
}

/// A small SentencePiece vocabulary. Ids 0 to 2 are the usual specials.
fn small_sentencepiece() -> Tokenizer {
    sentencepiece(
        &[
            ("<unk>", 0.0, 2),
            ("<s>", 0.0, 3),
            ("</s>", 0.0, 3),
            ("\u{2581}", -2.0, 1),
            ("a", -3.0, 1),
            ("b", -3.0, 1),
            ("c", -3.0, 1),
            ("ab", -1.0, 1),
            ("\u{2581}ab", -0.5, 1),
            ("bc", -1.5, 1),
            ("<0xC3>", 0.0, 6),
            ("<0xA9>", 0.0, 6),
            ("<|tool|>", 0.0, 4),
        ],
        |_| {},
    )
}

/// Builds a byte-level BPE tokenizer.
fn bpe(tokens: &[&str], merges: &[&str], pre: &str, configure: impl Fn(&mut Builder)) -> Tokenizer {
    let texts: Vec<&[u8]> = tokens.iter().map(|t| t.as_bytes()).collect();
    let rules: Vec<&[u8]> = merges.iter().map(|m| m.as_bytes()).collect();
    let mut builder = Builder::new();
    builder
        .string("tokenizer.ggml.model", "gpt2")
        .string("tokenizer.ggml.pre", pre)
        .strings("tokenizer.ggml.tokens", &texts)
        .strings("tokenizer.ggml.merges", &rules);
    configure(&mut builder);
    Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).unwrap()
}

/// A small BPE vocabulary. `\u{120}` is how the vocabulary spells a space.
fn small_bpe() -> Tokenizer {
    bpe(
        &[
            "h", "e", "l", "o", "\u{120}", "w", "r", "d", "he", "ll", "hell", "hello", "\u{120}w",
            "!", "<|end|>", "\u{10a}",
        ],
        &["h e", "l l", "he ll", "hell o", "\u{120} w"],
        "gpt-2",
        |builder| {
            builder.i32s(
                "tokenizer.ggml.token_type",
                &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1],
            );
        },
    )
}

/// Qwen's vocabularies have `</s>` as a piece of text that no merge leads to.
#[test]
fn an_end_mark_that_is_plain_text_stays_in_pieces() {
    let encode = |kind: i32, end: u32| {
        let tokens = ["<", "/", "s", ">", "</", "</s>", "<|im_end|>"];
        let tokenizer = bpe(&tokens, &["< /"], "qwen2", |builder| {
            builder
                .i32s("tokenizer.ggml.token_type", &[1, 1, 1, 1, 1, kind, 3])
                .u32("tokenizer.ggml.eos_token_id", end);
        });
        (tokenizer.encode("s</s>", false, true), tokenizer.is_end(5))
    };
    assert_eq!(encode(1, 6), (vec![2, 4, 2, 3], false));
    // It ends an answer where the file has it as such a mark.
    assert_eq!(encode(3, 6), (vec![2, 5], true));
    assert_eq!(encode(1, 5), (vec![2, 5], true));
}

/// The chat format of Phi-3 has a line end after each mark, which its own tokenizer takes
/// away. A GGUF file cannot say that.
#[test]
fn the_marks_of_phi3_take_the_white_space_after_them_away() {
    let tokenizer = sentencepiece(
        &[
            ("<unk>", 0.0, 2),
            ("<s>", 0.0, 3),
            ("a", -1.0, 1),
            ("\n", -1.0, 1),
            ("<|user|>", 0.0, 3),
            ("<|end|>", 0.0, 3),
            ("<|placeholder6|>", 0.0, 3),
            ("<|endoftext|>", 0.0, 3),
        ],
        |builder| {
            builder.bool("tokenizer.ggml.add_space_prefix", false);
        },
    );
    let read = |text: &str| tokenizer.encode(text, false, true);
    assert_eq!(read("<|user|>\na\n<|end|>\n<|user|> \n\n"), [4, 2, 3, 5, 4]);
    // Not all of them do.
    assert_eq!(read("<|endoftext|>\na"), [7, 3, 2]);
    // White space that a user wrote goes with it, but a mark that they wrote is text.
    let parts = [("<|user|>\n", true), ("\na<|end|>\n", false)];
    let tokens = tokenizer.encode_parts(&parts, false);
    assert_eq!(tokens[..2], [4, 2]);
    assert_eq!(tokens.last(), Some(&3));
    assert!(!tokens.contains(&5));
}

/// Those of Phi-4 do it on both sides.
#[test]
fn the_marks_of_phi4_take_the_white_space_around_them_away() {
    let tokens = ["a", "\u{10a}", "<|im_start|>", "<|im_sep|>", "<|dummy_85|>"];
    let tokenizer = bpe(&tokens, &[], "gpt-2", |builder| {
        builder.i32s("tokenizer.ggml.token_type", &[1, 1, 3, 3, 3]);
    });
    let read = |text: &str| tokenizer.encode(text, false, true);
    assert_eq!(read("a\n<|im_start|>\na\n<|im_sep|>\n\n"), [0, 2, 0, 3]);
    assert_eq!(read("a\na"), [0, 1, 0]);
}

/// Granite's chat models split text like GPT-2, and the first base model does not.
#[test]
fn granites_chat_models_keep_the_line_ends_before_a_number_apart() {
    let tokens = ["1", "\u{10a}", "\u{10a}\u{10a}", "<|start_of_role|>"];
    let read = |n: usize| {
        let tokenizer = bpe(&tokens[..n], &["\u{10a} \u{10a}"], "refact", |_| {});
        tokenizer.encode("\n\n1", false, false)
    };
    assert_eq!(read(3), [2, 0]);
    assert_eq!(read(4), [1, 1, 0]);
}

/// Hugging Face's library leaves bytes that have no token out before it joins the others.
#[test]
fn a_byte_without_a_token_keeps_nothing_apart() {
    let tokens = ["a", "\u{10a}", "\u{10a}\u{10a}"];
    let read = |more: &[&str]| {
        let tokens: Vec<&str> = tokens.iter().chain(more).copied().collect();
        let tokenizer = bpe(&tokens, &["\u{10a} \u{10a}"], "llama-bpe", |builder| {
            builder.u32("tokenizer.ggml.unknown_token_id", 0);
        });
        tokenizer.encode("a\r\n\r\na", false, false)
    };
    assert_eq!(read(&[]), [0, 2, 0]);
    // The token of the byte 0x0D.
    assert_eq!(read(&["\u{10d}"]), [0, 3, 1, 3, 1, 0]);
}

#[test]
fn sentencepiece_merges_by_score() {
    let tokenizer = small_sentencepiece();
    assert_eq!(tokenizer.kind(), Kind::SentencePiece);
    // " ab" forms one token because that merge has the best score.
    assert_eq!(tokenizer.encode("ab", false, false), [8]);
    // "abc": "ab" (-1.0) outranks "bc" (-1.5), leaving "c" on its own.
    assert_eq!(tokenizer.encode("abc", false, false), [8, 6]);
    assert_eq!(tokenizer.encode("c ab", false, false), [3, 6, 8]);
}

#[test]
fn sentencepiece_adds_bos_and_a_leading_space() {
    let tokenizer = small_sentencepiece();
    assert_eq!(tokenizer.encode("a", true, false), [1, 3, 4]);
    assert_eq!(tokenizer.encode("", true, false), [1]);
    assert!(tokenizer.encode("", false, false).is_empty());

    let no_prefix = sentencepiece(
        &[
            ("<unk>", 0.0, 2),
            ("<s>", 0.0, 3),
            ("</s>", 0.0, 3),
            ("a", 0.0, 1),
        ],
        |builder| {
            builder
                .bool("tokenizer.ggml.add_space_prefix", false)
                .bool("tokenizer.ggml.add_bos_token", false);
        },
    );
    assert_eq!(no_prefix.encode("a", true, false), [3]);
}

#[test]
fn a_file_says_where_spaces_go() {
    // SentencePiece: before text that starts a prompt or follows a special
    // token, or only before what starts the prompt, unless it has one.
    let entries = [
        ("<unk>", 0.0, 2),
        ("<s>", 0.0, 3),
        ("</s>", 0.0, 3),
        ("\u{2581}", -2.0, 1),
        ("a", -3.0, 1),
        ("\u{2581}a", -0.5, 1),
        ("<|x|>", 0.0, 4),
    ];
    let scheme = |name: &'static str| {
        sentencepiece(&entries, move |builder| {
            if !name.is_empty() {
                builder.string("tokenizer.ggml.metaspace.prepend_scheme", name);
            }
        })
    };
    for name in ["", "never", "always"] {
        let usual = scheme(name);
        assert_eq!(usual.encode("a<|x|>a", false, true), [5, 6, 5], "{name}");
        assert_eq!(usual.encode(" a<|x|> a", false, true), [3, 5, 6, 3, 5]);
    }
    let first = scheme("first");
    assert_eq!(first.encode("a<|x|>a", false, true), [5, 6, 4]);
    assert_eq!(first.encode(" a<|x|> a", false, true), [5, 6, 5]);
    assert_eq!(first.encode("<|x|>a a", true, true), [1, 6, 4, 5]);

    // BPE: none, one before the prompt, or one before each word, where every
    // space begins a word.
    let scheme = |pre: &'static str, name: &'static str| {
        bpe(
            &[
                "\u{2581}",
                "a",
                "b",
                "\u{2581}a",
                "ab",
                "\u{2581}ab",
                "\n",
                "\n\n",
                "<|x|>",
            ],
            &["\u{2581} a", "a b", "\u{2581}a b"],
            pre,
            move |builder| {
                builder.i32s("tokenizer.ggml.token_type", &[1, 1, 1, 1, 1, 1, 1, 1, 3]);
                if !name.is_empty() {
                    builder.string("tokenizer.ggml.metaspace.prepend_scheme", name);
                }
            },
        )
    };
    let text = "ab  ab\n\nab<|x|>b a";
    let usual = [4, 0, 5, 7, 4, 8, 2, 3];
    let always = [5, 0, 5, 7, 5, 8, 0, 2, 3];
    for (pre, name, expected) in [
        ("gemma4", "", &usual[..]),
        ("gemma4", "never", &usual[..]),
        ("gemma4", "first", &[5, 0, 5, 7, 4, 8, 2, 3]),
        ("gemma4", "always", &always),
        ("mmbert", "", &always),
        ("mmbert", "never", &usual),
    ] {
        let tokenizer = scheme(pre, name);
        assert_eq!(
            tokenizer.encode(text, false, true),
            expected,
            "{pre} {name}"
        );
    }
    let first = scheme("gemma4", "first");
    assert_eq!(first.encode(" ab", false, true), [5]);
    assert_eq!(first.encode("<|x|>ab", false, true), [8, 4]);

    let mut builder = Builder::new();
    builder
        .string("tokenizer.ggml.model", "llama")
        .strings("tokenizer.ggml.tokens", &[b"a"])
        .f32s("tokenizer.ggml.scores", &[0.0])
        .string("tokenizer.ggml.metaspace.prepend_scheme", "last");
    let file = Gguf::from_bytes(builder.build()).unwrap();
    assert!(Tokenizer::from_gguf(&file).is_err());
}

#[test]
fn sentencepiece_spells_unknown_characters_in_bytes() {
    let tokenizer = small_sentencepiece();
    // U+00E9 is the bytes C3 A9, both of which have byte tokens.
    assert_eq!(tokenizer.encode("\u{e9}", false, false), [3, 10, 11]);
    assert_eq!(tokenizer.decode(&[3, 10, 11], false), " \u{e9}");
    // A character with no byte tokens is dropped, not turned into garbage.
    assert_eq!(tokenizer.encode("z", false, false), [3]);
}

#[test]
fn sentencepiece_decodes_marks_back_to_spaces() {
    let tokenizer = small_sentencepiece();
    assert_eq!(tokenizer.decode(&[8, 3, 6], false), " ab c");
    // Control tokens are hidden unless asked for.
    assert_eq!(tokenizer.decode(&[1, 8, 2], false), " ab");
    assert_eq!(tokenizer.decode(&[1, 8, 2], true), "<s> ab</s>");
    assert_eq!(tokenizer.decode(&[9999], true), "");
}

#[test]
fn special_tokens_are_found_in_text() {
    let tokenizer = small_sentencepiece();
    // A user-defined token is always matched.
    assert_eq!(tokenizer.encode("ab<|tool|>ab", false, false), [8, 12, 8]);
    // A control token is matched only when special tokens are parsed.
    assert_eq!(tokenizer.encode("ab</s>", false, true), [8, 2]);
    assert_ne!(tokenizer.encode("ab</s>", false, false), [8, 2]);
    // Text right after a special token gets the leading space again.
    assert_eq!(tokenizer.encode("<s>a", false, true), [1, 3, 4]);
}

#[test]
fn control_tokens_are_parsed_only_in_trusted_parts() {
    let tokenizer = small_sentencepiece();
    // The same bytes: a control token in the markup, plain text in the
    // user's part.
    let ids = tokenizer.encode_parts(&[("</s>", true), ("ab</s>", false), ("</s>", true)], false);
    assert_eq!(ids.first(), Some(&2));
    assert_eq!(ids.last(), Some(&2));
    assert_eq!(ids.iter().filter(|&&id| id == 2).count(), 2);
    // A control token that straddles a part boundary is not trusted.
    let ids = tokenizer.encode_parts(&[("</", true), ("s>", false)], false);
    assert!(!ids.contains(&2));
    // Parts are tokenized as one string, so words may span them.
    assert_eq!(
        tokenizer.encode_parts(&[("a", false), ("b", false)], false),
        tokenizer.encode("ab", false, false)
    );
    // User-defined tokens are matched everywhere.
    assert_eq!(tokenizer.encode_parts(&[("<|tool|>", false)], false), [12]);
}

#[test]
fn bpe_merges_in_rank_order() {
    let tokenizer = small_bpe();
    assert_eq!(tokenizer.kind(), Kind::Bpe);
    assert_eq!(tokenizer.encode("hello", false, false), [11]);
    assert_eq!(tokenizer.encode("hell", false, false), [10]);
    assert_eq!(
        tokenizer.encode("hello world!", false, false),
        [11, 12, 3, 6, 2, 7, 13]
    );
    assert_eq!(
        tokenizer.decode(&[11, 12, 3, 6, 2, 7, 13], false),
        "hello world!"
    );
}

#[test]
fn bpe_has_no_implicit_bos_or_space() {
    let tokenizer = small_bpe();
    assert!(!tokenizer.adds_bos());
    assert_eq!(tokenizer.encode("he", true, false), [8]);
    assert_eq!(tokenizer.encode("\n", false, false), [15]);
    assert_eq!(tokenizer.decode(&[15], false), "\n");
}

#[test]
fn bpe_end_tokens_are_detected_by_text() {
    let tokenizer = small_bpe();
    assert!(tokenizer.is_end(14));
    assert!(tokenizer.is_control(14));
    assert!(!tokenizer.is_end(11));
    assert_eq!(tokenizer.eot(), Some(14));
    assert_eq!(tokenizer.encode("he<|end|>", false, true), [8, 14]);
    // Unparsed, the marker is ordinary text, and its unknown bytes vanish.
    assert_eq!(tokenizer.encode("he<|end|>", false, false), [8, 1, 7]);
    assert_eq!(tokenizer.decode(&[8, 14], false), "he");
    assert_eq!(tokenizer.decode(&[8, 14], true), "he<|end|>");
}

#[test]
fn bpe_whole_word_tokens_skip_merging_when_the_family_says_so() {
    let tokens = ["a", "b", "ab", "abab"];
    // No rule builds "abab" from two "ab", so merging stops at ["ab", "ab"].
    let merging = bpe(&tokens, &["a b"], "gpt-2", |_| {});
    assert_eq!(merging.encode("abab", false, false), [2, 2]);
    // Llama 3 style vocabularies take the whole word when it is a token.
    let whole = bpe(&tokens, &["a b"], "llama-bpe", |_| {});
    assert_eq!(whole.encode("abab", false, false), [3]);
}

/// A small RWKV World vocabulary, spelled as the converter writes it:
/// control token `<s>` first, then tokens with escapes and without.
fn small_rwkv() -> Tokenizer {
    let spellings: [&[u8]; 14] = [
        b"<s>",
        b"\\n",
        b"\\n\\n",
        b"a",
        b"b",
        b"ab",
        b"abc",
        b" ",
        b" a",
        b"\\xc3\\xa9",
        b"\\\\",
        b"\\'",
        b"<",
        b"s",
    ];
    let mut types = vec![1; spellings.len()];
    types[0] = 3;
    let mut builder = Builder::new();
    builder
        .string("tokenizer.ggml.model", "rwkv")
        .strings("tokenizer.ggml.tokens", &spellings)
        .i32s("tokenizer.ggml.token_type", &types)
        .u32("tokenizer.ggml.bos_token_id", 0)
        .u32("tokenizer.ggml.eos_token_id", 0)
        .u32("tokenizer.ggml.eot_token_id", 2);
    Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).unwrap()
}

#[test]
fn rwkv_takes_the_longest_token_from_the_left() {
    let tokenizer = small_rwkv();
    assert_eq!(tokenizer.kind(), Kind::Rwkv);
    // "abc" is a token, so it beats "ab" then "c". Without "c" the rest
    // falls back to the longest tokens that do exist.
    assert_eq!(tokenizer.encode("abcab a", false, false), [6, 5, 8]);
    assert_eq!(tokenizer.encode("aab", false, false), [3, 5]);
    // Escaped spellings stand for their bytes.
    assert_eq!(tokenizer.encode("a\n\n\n", false, false), [3, 2, 1]);
    assert_eq!(tokenizer.encode("\u{e9}\\'", false, false), [9, 10, 11]);
    // A byte no token starts with is skipped, as the model has no unknown
    // token.
    assert_eq!(tokenizer.encode("azb", false, false), [3, 4]);
    // No start token is added.
    assert!(!tokenizer.adds_bos());
    assert_eq!(tokenizer.encode("b", true, false), [4]);
}

#[test]
fn rwkv_matches_control_tokens_as_text_too() {
    let tokenizer = small_rwkv();
    // The longest match finds the control token even when special tokens
    // are not parsed, as llama.cpp's trie does.
    assert_eq!(tokenizer.encode("a<s>", false, false), [3, 0]);
    assert_eq!(tokenizer.encode("a<s>", false, true), [3, 0]);
    assert_eq!(tokenizer.encode("<sa", false, false), [12, 13, 3]);
    assert_eq!(tokenizer.decode(&[0, 3], false), "a");
    assert_eq!(tokenizer.decode(&[0, 3], true), "<s>a");
}

#[test]
fn rwkv_ends_turns_with_a_paragraph_break_that_stays_text() {
    let tokenizer = small_rwkv();
    assert!(tokenizer.is_end(2) && tokenizer.is_end(0));
    assert!(!tokenizer.is_control(2));
    assert_eq!(tokenizer.eot(), Some(2));
    // The break is text when parsed as markup, and decodes to itself.
    assert_eq!(tokenizer.encode("a\n\nb", false, true), [3, 2, 4]);
    assert_eq!(tokenizer.decode(&[3, 2, 4, 9, 10], false), "a\n\nb\u{e9}\\");
}

/// A small PLaMo vocabulary: four control tokens, the bytes from id 4 on,
/// and a few words from 260 on. One of them scores as low as an unknown
/// character.
fn small_plamo(model: &str) -> Result<Tokenizer> {
    let mut entries: Vec<(String, f32, i32)> = ["unk", "bos", "eos", "pad"]
        .iter()
        .map(|name| (format!("<|plamo:{name}|>"), 0.0, 3))
        .collect();
    entries.extend((0..256).map(|byte| (format!("<0x{byte:02X}>"), 0.0, 6)));
    let words = [
        ("a", -3.0, 1),
        ("b", -3.0, 1),
        ("ab", -5.0, 1),
        ("ba", -6.0, 1),
        ("aba", -8.0, 1),
        ("\u{3042}", -4.0, 1),
        ("\u{3044}", -4.0, 1),
        ("\u{3042}\u{3044}", -8.0, 1),
        (" ", -2.0, 1),
        ("[PAD1]", -1000.0, 5),
        ("[", -2.0, 1),
        ("<|plamo:op|>", -1.0, 4),
    ];
    entries.extend(words.map(|(text, score, kind)| (text.to_string(), score, kind)));
    let texts: Vec<&[u8]> = entries.iter().map(|entry| entry.0.as_bytes()).collect();
    let scores: Vec<f32> = entries.iter().map(|entry| entry.1).collect();
    let types: Vec<i32> = entries.iter().map(|entry| entry.2).collect();
    let mut builder = Builder::new();
    builder
        .string("tokenizer.ggml.model", model)
        .strings("tokenizer.ggml.tokens", &texts)
        .f32s("tokenizer.ggml.scores", &scores)
        .i32s("tokenizer.ggml.token_type", &types);
    Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap())
}

/// Texts and the tokens llama.cpp gives them.
#[test]
fn plamo_takes_the_tokens_that_score_highest() {
    let cases: [(&str, &[u32]); 9] = [
        ("ab", &[262]),
        // Two ways that score the same: the longer token first.
        ("aba", &[264]),
        ("abab", &[262, 262]),
        ("bab", &[261, 262]),
        ("\u{3042}\u{3044}", &[267]),
        ("\u{3044}\u{3042}\u{3044}", &[266, 267]),
        // A character without a token is spelled in bytes.
        ("a \u{e9} b", &[260, 268, 199, 173, 268, 261]),
        // What comes before a token that scores like an unknown character
        // is tokenized as if the text ended there.
        ("a[PAD1]b", &[101, 269, 261]),
        ("[PAD2]", &[270, 84, 69, 72, 54, 97]),
    ];
    for model in ["plamo2", "plamo3"] {
        let tokenizer = small_plamo(model).unwrap();
        for (text, expected) in cases {
            assert_eq!(tokenizer.encode(text, false, false), expected, "{text:?}");
            assert_eq!(tokenizer.decode(expected, false), text);
        }
    }
    let plamo2 = small_plamo("plamo2").unwrap();
    let plamo3 = small_plamo("plamo3").unwrap();
    // PLaMo 2 drops a byte order mark, and PLaMo 3 cuts texts into segments.
    let texts: [(&str, &[u32], &[u32]); 4] = [
        ("\u{feff}ab", &[262], &[243, 191, 195, 262]),
        ("ab\u{ee00}b", &[262, 242, 188, 132, 261], &[262, 261]),
        ("aaaab", &[260, 260, 260, 262], &[260, 260, 260, 260, 261]),
        ("<|plamo:op|>a", &[271, 260], &[271, 260]),
    ];
    for (text, second, third) in texts {
        assert_eq!(plamo2.encode(text, false, false), second, "{text:?}");
        assert_eq!(plamo3.encode(text, false, false), third, "{text:?}");
    }
    assert_eq!((plamo2.bos(), plamo2.eos()), (Some(1), Some(2)));
    assert!(!plamo2.adds_bos());
}

#[test]
fn unknown_pre_tokenizers_are_reported() {
    assert_eq!(small_bpe().pre_tokenizer(), ("gpt-2", true));
    let odd = bpe(&["a"], &[], "brand-new", |_| {});
    assert_eq!(odd.pre_tokenizer(), ("brand-new", false));
    assert!(small_sentencepiece().pre_tokenizer().1);
}

#[test]
fn special_ids_come_from_the_file_when_valid() {
    let tokenizer = bpe(&["a", "b", "c"], &[], "gpt-2", |builder| {
        builder
            .u32("tokenizer.ggml.bos_token_id", 1)
            .u32("tokenizer.ggml.eos_token_id", 2)
            .bool("tokenizer.ggml.add_bos_token", true)
            .bool("tokenizer.ggml.add_eos_token", true);
    });
    assert_eq!((tokenizer.bos(), tokenizer.eos()), (Some(1), Some(2)));
    assert_eq!(tokenizer.encode("a", true, false), [1, 0, 2]);
    assert!(tokenizer.is_end(2));

    // Inkling 2 has no such token, and Muse Glimmer, whose words split the
    // same way, has one.
    let inkling = bpe(&["a", "b"], &[], "inkling2", |_| {});
    assert_eq!((inkling.bos(), inkling.adds_bos()), (None, false));
    let muse = bpe(&["a", "b"], &[], "inkling2", |builder| {
        builder
            .u32("tokenizer.ggml.bos_token_id", 1)
            .bool("tokenizer.ggml.add_bos_token", true);
    });
    assert_eq!(muse.encode("a", true, false), [1, 0]);

    // Ids outside the vocabulary are ignored instead of trusted.
    let broken = bpe(&["a", "b", "c"], &[], "gpt-2", |builder| {
        builder
            .u32("tokenizer.ggml.bos_token_id", 99)
            .bool("tokenizer.ggml.add_bos_token", true);
    });
    assert_eq!(broken.bos(), None);
    assert_eq!(broken.encode("a", true, false), [0]);
}

#[test]
fn tokens_that_are_never_written_come_from_the_file() {
    let tokenizer = bpe(&["a", "b", "c", "d"], &[], "gpt-2", |builder| {
        // Ids outside the vocabulary are left out.
        builder.i32s("tokenizer.ggml.suppress_tokens", &[3, 1, 99, -1, 3, 4]);
    });
    assert_eq!(tokenizer.suppressed(), [1, 3]);
    assert_eq!(small_bpe().suppressed(), []);
    // A sampler for the tokenizer picks none of them.
    let greedy = SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    };
    let mut sampler = Sampler::for_tokenizer(greedy, &tokenizer);
    assert_eq!(sampler.sample(&[0.0, 3.0, 1.0, 2.0], &[]), 2);
}

#[test]
fn dna_is_cut_into_pieces_of_six_bases() {
    let vocabulary = |more: &[&'static str], finds: bool| {
        let mut tokens = vec![
            "A",
            "C",
            "G",
            "T",
            "a",
            "t",
            "x",
            "\u{120}",
            "CC",
            "CCCC",
            "CCCCCC",
            "\u{120}x",
            "<dna>",
            "</dna>",
            "<oov>",
            "ACGTAC\u{E000}",
            "CCCCCC\u{E000}",
            "GTAAAA\u{E000}",
            "TTTTTT\u{E000}",
        ];
        tokens.extend(more);
        let texts: Vec<&[u8]> = tokens.iter().map(|token| token.as_bytes()).collect();
        let rules: [&[u8]; 4] = [b"C C", b"CC CC", b"CCCC CC", "\u{120} x".as_bytes()];
        let mut builder = Builder::new();
        builder
            .string("tokenizer.ggml.model", "hybriddna")
            .string("tokenizer.ggml.pre", "gpt-2")
            .strings("tokenizer.ggml.tokens", &texts)
            .strings("tokenizer.ggml.merges", &rules)
            .bool("tokenizer.ggml.dna_auto_tags", finds);
        Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).unwrap()
    };
    let plain = vocabulary(&[], false);
    let read = |text: &str| plain.encode(text, false, true);
    // The word and the piece are two tokens.
    assert_eq!(read("CCCCCC<dna>CCCCCC</dna>"), [10, 12, 16, 13]);
    // Either case, with space around it, and a last piece filled up with A.
    assert_eq!(read("x<dna> acgtacGT\n</dna> x"), [6, 12, 15, 17, 13, 11]);
    // A letter that is no base, and a piece that has no token.
    assert_eq!(read("<dna>ACGTANCCCCCCGGGGGG</dna>"), [12, 14, 16, 14, 13]);
    assert_eq!(read("<dna>ACG\u{e9}ACTTTTTT</dna>"), [12, 14, 18, 13]);
    // A tag may stand alone, and there may be nothing between two.
    assert_eq!(read("CCCCCC</dna>x"), [16, 13, 6]);
    assert_eq!(read("x<dna>CCCCCC"), [6, 12, 16]);
    assert_eq!(read("<dna></dna>"), [12, 13]);
    // Without tags it is text.
    assert_eq!(read("CCCCCCCCCCCC"), [9, 9, 9]);
    let written = plain.decode(&[10, 12, 15, 16, 17, 13, 11], false);
    assert_eq!(written, "CCCCCC<dna>ACGTACCCCCCCGTAAAA</dna> x");

    // A vocabulary with tokens for what is left at the end does not write
    // what fills them up.
    let filled = vocabulary(&["ANNNNN\u{E000}", "GTNNNN\u{E000}"], true);
    let read = |text: &str| filled.encode(text, false, true);
    assert_eq!(read("<dna>ACGTACGT</dna>"), [12, 15, 20, 13]);
    assert_eq!(
        filled.decode(&[12, 15, 20, 13], false),
        "<dna>ACGTACGT</dna>"
    );
    // It finds DNA in text: six bases in a row.
    assert_eq!(read("x CCCCCCGT x"), [6, 7, 12, 16, 20, 13, 11]);
    assert_eq!(read("CCCCC"), [9, 1]);
    // Twelve letters, of which a fifth may stand for one of several bases.
    assert_eq!(read("CCCCCCACGTAN"), [12, 16, 14, 13]);
    // This vocabulary has no N, so what stands around it is joined.
    assert_eq!(read("ACNCCCCCCCC"), [0, 9, 9, 1]);
    // Groups are put together where they hold twelve bases.
    let groups = "CCC CCC\tACG TAC C CCCCC x";
    assert_eq!(read(groups), [12, 16, 15, 16, 13, 11]);
    assert_eq!(
        read("x C C C C C C"),
        [6, 7, 1, 7, 1, 7, 1, 7, 1, 7, 1, 7, 1]
    );
}

#[test]
fn a_plamo_vocabulary_has_every_byte() {
    let mut builder = Builder::new();
    let texts: Vec<String> = (0..255).map(|byte| format!("<0x{byte:02X}>")).collect();
    let texts: Vec<&[u8]> = texts.iter().map(|text| text.as_bytes()).collect();
    builder
        .string("tokenizer.ggml.model", "plamo2")
        .strings("tokenizer.ggml.tokens", &texts)
        .f32s("tokenizer.ggml.scores", &[0.0; 255])
        .i32s("tokenizer.ggml.token_type", &[6; 255]);
    let file = Gguf::from_bytes(builder.build()).unwrap();
    assert!(Tokenizer::from_gguf(&file).is_err());
}

#[test]
fn malformed_tokenizers_are_rejected() {
    let mut builder = Builder::new();
    builder.string("tokenizer.ggml.model", "llama");
    assert!(Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).is_err());

    let mut builder = Builder::new();
    builder
        .string("tokenizer.ggml.model", "gpt2")
        .strings("tokenizer.ggml.tokens", &[b"a"]);
    assert!(Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).is_err());

    // A tokenizer type this engine does not know.
    let mut builder = Builder::new();
    builder
        .string("tokenizer.ggml.model", "plamo2")
        .strings("tokenizer.ggml.tokens", &[b"a"]);
    assert!(Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).is_err());

    let mut builder = Builder::new();
    builder
        .string("tokenizer.ggml.model", "llama")
        .strings("tokenizer.ggml.tokens", &[b"a", b"b"])
        .f32s("tokenizer.ggml.scores", &[0.0]);
    assert!(Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).is_err());
}

#[test]
fn byte_search_finds_first_matches() {
    assert_eq!(find_bytes(b"hello", b"ll"), Some(2));
    assert_eq!(find_bytes(b"hello", b"lo"), Some(3));
    assert_eq!(find_bytes(b"aab", b"ab"), Some(1));
    assert_eq!(find_bytes(b"hello", b"x"), None);
    assert_eq!(find_bytes(b"hi", b"hello"), None);
    assert_eq!(find_bytes(b"hi", b""), None);
}

#[test]
fn score_keys_sort_like_scores() {
    let scores = [-1000.0f32, -2.5, -0.0, 0.0, 1e-9, 3.0, 1e9];
    for pair in scores.windows(2) {
        assert!(
            score_key(pair[0]) <= score_key(pair[1]),
            "{} vs {}",
            pair[0],
            pair[1]
        );
    }
    assert!(score_key(-1.0) < score_key(-0.5));
}

#[test]
fn text_is_composed_where_the_model_does() {
    // An e, the two bytes of an accent and those of é, spelled as the
    // byte-level alphabet spells them.
    let tokens = ["e", "\u{CC}", "\u{123}", "\u{C3}", "\u{A9}"];
    let (apart, whole) = ([0, 1, 2], [3, 4]);
    let encode = |family: &str, says: Option<bool>| {
        let tokenizer = bpe(&tokens, &[], family, |builder| {
            if let Some(says) = says {
                builder.bool("tokenizer.ggml.normalizer.nfc", says);
            }
        });
        tokenizer.encode("e\u{301}", false, false)
    };
    // By the family, and by what the file says where it does.
    assert_eq!(encode("qwen2", None), whole);
    assert_eq!(encode("llama-bpe", None), apart);
    assert_eq!(encode("qwen2", Some(false)), apart);
    assert_eq!(encode("llama-bpe", Some(true)), whole);

    let unigram = |says: bool| {
        let mut builder = Builder::new();
        builder
            .string("tokenizer.ggml.model", "t5")
            .strings(
                "tokenizer.ggml.tokens",
                &[b"<pad>", b"</s>", b"<unk>", "\u{E9}".as_bytes(), b"e"],
            )
            .f32s("tokenizer.ggml.scores", &[0.0, 0.0, 0.0, -1.0, -1.0])
            .bool("tokenizer.ggml.add_space_prefix", false)
            .bool("tokenizer.ggml.normalizer.nfc", says);
        let file = Gguf::from_bytes(builder.build()).unwrap();
        let tokenizer = Tokenizer::from_gguf(&file).unwrap();
        tokenizer.encode("e\u{301}", false, false)
    };
    assert_eq!(unigram(true), [3]);
    assert_eq!(unigram(false), [4, 2]);
}

/// The search stops early where no token goes on. It still has to find the tokens whose scores
/// add up highest, which a plain search over all tokens at all places finds here as well.
#[test]
fn unigrams_are_the_best_of_all_covers() {
    let mut state = 7u64;
    let mut next = |below: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % below
    };
    // Every letter is a token, and so are some of the longer texts. One in ten of those may not
    // be chosen.
    let mut tokens: Vec<Vec<u8>> = ["a", "b", "\u{E9}", "c"]
        .map(|t| t.as_bytes().to_vec())
        .into();
    let mut kinds = vec![1; tokens.len()];
    while tokens.len() < 120 {
        let count = 2 + next(7);
        let text: Vec<u8> = (0..count).flat_map(|_| tokens[next(4)].clone()).collect();
        if !tokens.contains(&text) {
            tokens.push(text);
            kinds.push([1, 1, 1, 1, 1, 1, 1, 1, 5, 3][next(10)]);
        }
    }
    let scores: Vec<f32> = tokens
        .iter()
        .map(|_| -1.0 - next(10_000) as f32 * 1e-3)
        .collect();
    let mut builder = Builder::new();
    let texts: Vec<&[u8]> = tokens.iter().map(|text| &text[..]).collect();
    builder
        .string("tokenizer.ggml.model", "t5")
        .strings("tokenizer.ggml.tokens", &texts)
        .f32s("tokenizer.ggml.scores", &scores)
        .i32s("tokenizer.ggml.token_type", &kinds)
        .bool("tokenizer.ggml.add_space_prefix", false);
    let tokenizer = Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).unwrap();
    let score = |id: usize| f64::from(scores[id]);
    for _ in 0..300 {
        let text: Vec<u8> = (0..1 + next(40))
            .flat_map(|_| tokens[next(4)].clone())
            .collect();
        let mut best = vec![f64::MIN; text.len() + 1];
        best[0] = 0.0;
        for start in 0..text.len() {
            for id in (0..tokens.len()).filter(|&id| kinds[id] != 3) {
                if text[start..].starts_with(&tokens[id]) {
                    let end = start + tokens[id].len();
                    best[end] = best[end].max(best[start] + score(id));
                }
            }
        }
        let text = String::from_utf8(text).unwrap();
        let ids = tokenizer.encode(&text, false, false);
        let total = ids.iter().fold(0.0, |sum, &id| sum + score(id as usize));
        assert_eq!(total, best[text.len()], "{text}");
        let spelled: Vec<u8> = ids
            .iter()
            .flat_map(|&id| tokens[id as usize].clone())
            .collect();
        assert_eq!(spelled, text.as_bytes());
    }
}

#[test]
fn unigrams_spell_what_they_lack_in_bytes() {
    // The unknown token, the end, a letter, and the bytes up to `last`.
    let encode = |last: u8| {
        let bytes: Vec<String> = (0..=last).map(|byte| format!("<0x{byte:02X}>")).collect();
        let mut tokens: Vec<&[u8]> = vec![b"<unk>", b"</s>", b"a"];
        tokens.extend(bytes.iter().map(|text| text.as_bytes()));
        let mut kinds = vec![2, 3, 1];
        kinds.resize(tokens.len(), 6);
        let mut builder = Builder::new();
        builder
            .string("tokenizer.ggml.model", "t5")
            .strings("tokenizer.ggml.tokens", &tokens)
            .f32s("tokenizer.ggml.scores", &vec![0.0; tokens.len()])
            .i32s("tokenizer.ggml.token_type", &kinds)
            .u32("tokenizer.ggml.unknown_token_id", 0);
        let file = Gguf::from_bytes(builder.build()).unwrap();
        let tokenizer = Tokenizer::from_gguf(&file).unwrap();
        let ids = tokenizer.encode("a\u{E9}ba", false, false);
        let text = tokenizer.decode(&ids, false);
        (ids, text)
    };
    // An accented letter has two bytes, and that of the byte 0 is token 3.
    let byte = |b: u32| 3 + b;
    let spelled = vec![2, byte(0xC3), byte(0xA9), byte(0x62), 2];
    assert_eq!(encode(0xFF), (spelled, "a\u{E9}ba".to_string()));
    // With one byte missing, a run of such letters is one unknown token.
    assert_eq!(encode(0xFE).0, [2, 0, 2]);
}

#[test]
fn nemotrons_brackets_lose_their_joiner() {
    let encode = |family: &str, text: &str| {
        let tokens = ["<", "[", "a", "\u{E2}", "\u{122}", "\u{12E}"];
        bpe(&tokens, &[], family, |_| {}).encode(text, false, false)
    };
    let text = "<\u{200C}a[\u{200C}a\u{200C}";
    assert_eq!(encode("nemotron-3.5-embed", text), [0, 2, 1, 2, 3, 4, 5]);
    let apart = [0, 3, 4, 5, 2, 1, 3, 4, 5, 2, 3, 4, 5];
    assert_eq!(encode("llama-bpe", text), apart);
}

#[test]
fn whitespace_vocabularies_have_no_spaces() {
    let tokens = [
        "h", "e", "l", "o", "he", "ll", "hell", "hello", "H", "<0xC3>",
    ];
    let merges = ["h e", "l l", "he ll", "hell o"];
    let texts: Vec<&[u8]> = tokens.iter().map(|t| t.as_bytes()).collect();
    let rules: Vec<&[u8]> = merges.iter().map(|m| m.as_bytes()).collect();
    let whitespace = |lowercase: Option<bool>| {
        let mut builder = Builder::new();
        builder
            .string("tokenizer.ggml.model", "whitespace")
            .string("tokenizer.ggml.pre", "whitespace")
            .strings("tokenizer.ggml.tokens", &texts)
            .strings("tokenizer.ggml.merges", &rules);
        if let Some(lowercase) = lowercase {
            builder.bool("tokenizer.ggml.normalizer.lowercase", lowercase);
        }
        Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).unwrap()
    };
    let text = " hello\u{3000}Hello\n\thel lo \u{c9}";
    // An unknown character is spelled by its bytes, as far as there are
    // tokens for them.
    for lowercase in [None, Some(false)] {
        let ids = whitespace(lowercase).encode(text, true, true);
        assert_eq!(ids, [7, 8, 1, 5, 3, 4, 2, 2, 3, 9]);
    }
    let ids = whitespace(Some(true)).encode(text, true, true);
    assert_eq!(ids, [7, 7, 4, 2, 2, 3, 9]);
}

#[test]
fn soprano_reads_lowercase_text_with_single_spaces() {
    // Soprano's vocabulary: control tokens, then characters and merges. It
    // has no tokens for bytes.
    let tokens = [
        "[UNK]", "[TEXT]", "[START]", "[STOP]", " ", "h", "e", "l", "o", "he", "ll", "hello", ",",
        "i", "\u{307}",
    ];
    let soprano = bpe(
        &tokens,
        &["h e", "l l", "he ll", "hell o"],
        "soprano",
        |builder| {
            let types = [3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
            builder
                .i32s("tokenizer.ggml.token_type", &types)
                .u32("tokenizer.ggml.unknown_token_id", 0);
        },
    );
    // Runs of white space are one space, letters lowercase, and what has no
    // token is one unknown token for each piece. The capital I with a dot
    // is an i and a dot, which is a word of its own.
    let ids = soprano.encode("HeLLo \t\n hello,x\u{130}", false, false);
    assert_eq!(ids, [11, 4, 11, 12, 0, 13, 14]);
    // Control tokens are read only where the text is trusted.
    let ids = soprano.encode("[TEXT]Hello", false, true);
    assert_eq!(ids, [1, 11]);
    assert_eq!(soprano.decode(&[11, 4, 11], false), "hello hello");
}

/// A BPE tokenizer whose tokens are the letters a to h, a space, a line's end
/// and `marks`, and whose file has `keys` for some of them.
fn infilling(marks: &[&str], keys: &[(&str, u32)]) -> Tokenizer {
    let mut tokens = vec!["a", "b", "c", "d", "e", "f", "g", "h", "\u{120}", "\u{10a}"];
    tokens.extend_from_slice(marks);
    bpe(&tokens, &[], "gpt-2", |builder| {
        for (key, id) in keys {
            builder.u32(&format!("tokenizer.ggml.{key}"), *id);
        }
    })
}

#[test]
fn tokens_of_a_gap_are_found_by_key_or_text() {
    let marks = [
        "<|fim_prefix|>",
        "<fim_suffix>",
        "<MID>",
        "<|fim_pad|>",
        "<|file_sep|>",
    ];
    let tokenizer = infilling(&marks, &[]);
    let found = tokenizer.infill();
    assert_eq!(
        (found.prefix, found.suffix, found.middle),
        (Some(10), Some(11), Some(12))
    );
    assert_eq!(
        (found.pad, found.repository, found.file),
        (Some(13), None, Some(14))
    );
    assert!(found.fill_gaps());
    // They are control tokens, and what stands for other files ends an answer.
    assert!((10..15).all(|id| tokenizer.is_control(id)));
    assert!(tokenizer.is_end(13) && tokenizer.is_end(14));
    assert!((10..13).all(|id| !tokenizer.is_end(id)));

    // A key goes first, the newer one before the older. One that names a
    // token that is not there does not count.
    let keys = [
        ("fim_pre_token_id", 0),
        ("prefix_token_id", 1),
        ("suffix_token_id", 2),
        ("fim_mid_token_id", 99),
    ];
    let found = infilling(&marks, &keys).infill();
    assert_eq!(
        (found.prefix, found.suffix, found.middle),
        (Some(0), Some(2), Some(12))
    );

    // Most models have none, or not all of them.
    assert!(!infilling(&marks[..2], &[]).infill().fill_gaps());
    let gap = Gap::default();
    assert!(gap.prompt(&infilling(&marks[..2], &[]), 100).is_err());
}

#[test]
fn a_gap_becomes_a_prompt() {
    let marks = ["<PRE>", "<SUF>", "<MID>"];
    let tokenizer = infilling(&marks, &[]);
    let (pre, suf, mid) = (10, 11, 12);
    let mut gap = Gap {
        before: "abc".to_string(),
        after: "de".to_string(),
        begun: "f".to_string(),
        ..Gap::default()
    };
    assert_eq!(
        gap.prompt(&tokenizer, 100).unwrap(),
        [pre, 0, 1, 2, 5, suf, 3, 4, mid]
    );
    gap.suffix_first = true;
    assert_eq!(
        gap.prompt(&tokenizer, 100).unwrap(),
        [suf, 3, 4, pre, 0, 1, 2, 5, mid]
    );

    // Of a context of 32 tokens, 16 are for what is around the gap. The 12
    // that end at it stay, and the 4 after it with two marks and what fills
    // the gap already.
    gap = Gap {
        before: "h".repeat(20) + "a",
        after: "b".repeat(20),
        begun: "c".to_string(),
        ..Gap::default()
    };
    let mut expected = vec![pre];
    expected.extend([7; 11]);
    expected.extend([0, 2, suf, 1, mid]);
    assert_eq!(gap.prompt(&tokenizer, 32).unwrap(), expected);
}

#[test]
fn other_files_come_before_a_gap() {
    let marks = ["<PRE>", "<SUF>", "<MID>", "<REPO>", "<|file_sep|>"];
    let tokenizer = infilling(&marks, &[]);
    let (pre, suf, mid, repo, file) = (10, 11, 12, 13, 14);
    let line = 9;
    let encode = |text: &str| tokenizer.encode(text, false, false);
    let gap = Gap {
        before: "a".to_string(),
        after: "b".to_string(),
        others: vec![("ab".to_string(), "cd".to_string())],
        ..Gap::default()
    };
    let mut expected = vec![repo];
    expected.extend(encode("myproject"));
    expected.extend([line, file, 0, 1, line, 2, 3, file]);
    expected.extend(encode("filename"));
    expected.extend([line, pre, 0, suf, 1, mid]);
    assert_eq!(gap.prompt(&tokenizer, 200).unwrap(), expected);
    // The end of them stays when they do not fit: a quarter of the context.
    let cut = gap.prompt(&tokenizer, 32).unwrap();
    assert_eq!(cut, expected[expected.len() - (8 + 5)..]);

    // A model without a token for files reads snippets.
    let tokenizer = infilling(&marks[..3], &[]);
    let mut expected = tokenizer.encode("\n\n--- snippet ---\n\n", false, false);
    expected.extend([2, 3, pre, 0, suf, 1, mid]);
    assert_eq!(gap.prompt(&tokenizer, 200).unwrap(), expected);
}
