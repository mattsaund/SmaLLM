//! Text to token ids and back.
//!
//! Two tokenizer kinds cover the models this engine runs:
//!
//! | Kind           | GGUF name | Used by                                     |
//! |----------------|-----------|---------------------------------------------|
//! | SentencePiece  | `llama`   | Llama 2, TinyLlama, Mistral, Gemma 1 to 3   |
//! | BPE            | `gpt2`    | Llama 3, Qwen, SmolLM, LFM and most others  |
//! | BPE, raw UTF-8 | `gemma4`, `whitespace` | Gemma 4, jina-embeddings-v2-base-zh |
//!
//! Soprano's BPE family (`soprano`) reads text with its spaces run together
//! and its letters lowercase, and a piece it has no token for is `[UNK]`.
//!
//! Both start from characters and merge adjacent pairs (see `merge.rs`). They
//! differ in how text is prepared and how a pair is ranked. BPE models also
//! split text into words first, each family in its own way (see
//! `pretok.rs`), many of them after composing its characters (`compose.rs`).
//!
//! RWKV World vocabularies (`rwkv`, used by RWKV-6 and RWKV-7) merge
//! nothing. They take the longest token that matches (see `rwkv.rs`). PLaMo's
//! (`plamo2` and `plamo3`) take the tokens that score highest together (see
//! `plamo.rs`).
//!
//! The vocabulary is never copied out of the model file. See `vocab.rs`.

mod amend;
mod compose;
mod dna;
mod infill;
mod merge;
mod plamo;
mod pretok;
mod pretok_own;
mod pretok_table;
mod regex;
mod rwkv;
mod unicode;
mod unicode_maps;
mod unicode_tables;
mod unigram;
mod vocab;
mod wordpiece;

/// The letters and numbers of Unicode, for code that reads text as Python
/// does (`str.isalnum`).
pub(crate) use compose::decompose_first as without_accent;
pub(crate) use pretok::{families, family_that_splits, is_family};
pub(crate) use regex::Regex;
pub(crate) use unicode::{is_letter, is_number, major_class};

use std::borrow::Cow;
use std::ops::Range;

use crate::error::{Error, Result};
use crate::gguf::Gguf;
pub use infill::{Gap, InfillTokens};
use pretok::PreTokenizer;
use vocab::{HASH_SEED, Index, StringTable, hash_more};

/// The algorithm a tokenizer uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Pairs merge by the score of the token they form.
    SentencePiece,
    /// Pairs merge in the order of the model's merge list.
    Bpe,
    /// The longest tokens cover each word from the left (BERT).
    WordPiece,
    /// The tokens whose scores add up highest cover the text (T5 and
    /// XLM-RoBERTa).
    Unigram,
    /// The longest token that matches, from the left, over arbitrary
    /// bytes (RWKV World).
    Rwkv,
    /// The tokens whose scores add up highest cover the text, found from its
    /// end (PLaMo 2 and 3).
    Plamo,
}

/// What a token is for, as bit flags.
mod attr {
    pub const NORMAL: u8 = 1;
    pub const UNKNOWN: u8 = 2;
    pub const CONTROL: u8 = 4;
    pub const USER_DEFINED: u8 = 8;
    pub const UNUSED: u8 = 16;
    pub const BYTE: u8 = 32;
    /// The white space before the token belongs to it.
    pub const TAKES_BEFORE: u8 = 64;
    /// The white space after the token belongs to it.
    pub const TAKES_AFTER: u8 = 128;
    /// Tokens matched as whole strings before any other tokenization.
    pub const SPECIAL: u8 = CONTROL | USER_DEFINED | UNKNOWN;
}

/// Token texts that end a turn or a document in the models in circulation,
/// as llama.cpp lists them. A model's own end tokens are added to these.
const END_TOKENS: [&str; 24] = [
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
    "[e~[",
    "<|ifm|im_end|>",
];

/// SentencePiece writes a space as this character.
const SPACE_MARK: &str = "\u{2581}";

/// A stretch of input: plain text, or a special token found in it.
enum Fragment {
    Text(Range<usize>),
    Token(u32),
}

/// The zero width character that keeps two others from joining.
const JOINER: char = '\u{200C}';

/// Where a text gets a space that it does not have, by the scheme that a file
/// names (`tokenizer.ggml.metaspace.prepend_scheme`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Lead {
    /// As the kind of the vocabulary has it: a SentencePiece model with
    /// `add_space_prefix` puts one before text that starts a prompt or
    /// follows a special token, and a BPE model none.
    Usual,
    /// Only before text that starts a prompt, unless it begins with one.
    First,
    /// Before every word of a BPE model: each line begins with a space, and
    /// each space begins a word (mmBERT).
    Always,
}

/// A model's tokenizer.
pub struct Tokenizer {
    kind: Kind,
    tokens: StringTable,
    token_index: Index,
    /// Attribute flags of each token. See [`attr`].
    attrs: Vec<u8>,
    /// SentencePiece scores. Empty for BPE.
    scores: Vec<f32>,
    /// BPE merge rules and their index. The position of a rule is its rank.
    merges: Option<(StringTable, Index)>,
    pre: PreTokenizer,
    pre_name: String,
    /// Special tokens, longest text first: the order they are searched in.
    special: Vec<u32>,
    /// SentencePiece fallback token for each byte value. Empty for a Unigram
    /// vocabulary that does not have them all.
    byte_tokens: Vec<Option<u32>>,
    bos: Option<u32>,
    eos: Option<u32>,
    eot: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    add_space_prefix: bool,
    lead: Lead,
    /// Tokens that end generation.
    end_tokens: Vec<u32>,
    /// Tokens that are never to be written, sorted.
    suppressed: Vec<u32>,
    infill: InfillTokens,
    /// The unknown token, and the separator that ends a WordPiece input.
    unk: Option<u32>,
    sep: Option<u32>,
    /// Whether a pair of texts is joined with the separator.
    add_sep: bool,
    /// Bytes in the longest token, which bounds the search for one.
    max_token_len: usize,
    /// How WordPiece cleans text.
    normalizer: wordpiece::Normalizer,
    /// Whether the characters of a text are composed first (NFC).
    composes: bool,
    /// Whitespace only parts words, and has no tokens (the Chinese
    /// jina-embeddings-v2).
    drops_whitespace: bool,
    /// Soprano's family: white space is one space and letters are
    /// lowercase, and a piece that is no token is the unknown token.
    soprano: bool,
    /// The bytes that a BPE vocabulary has no token for, if there are any. What stands
    /// around one is joined as if it was not there, as Hugging Face's library does it.
    absent: Option<Box<[bool; 256]>>,
    /// The normalization map and settings of a Unigram tokenizer.
    unigram: Option<unigram::Unigram>,
    /// The tokens an RWKV World vocabulary spells with escapes.
    rwkv: Option<rwkv::Escaped>,
    /// The settings of a PLaMo tokenizer.
    plamo: Option<plamo::Plamo>,
    /// The tokens for DNA in the vocabularies of the Carbon models.
    dna: Option<dna::Dna>,
}

impl crate::chat::Vocabulary for Tokenizer {
    fn bos_text(&self) -> String {
        self.text_of(self.bos)
    }

    fn eos_text(&self) -> String {
        self.text_of(self.eos)
    }

    fn adds_bos(&self) -> bool {
        self.add_bos
    }

    fn has(&self, text: &str) -> bool {
        self.find(text.as_bytes()).is_some()
    }
}

impl Tokenizer {
    /// The tokenizer of a model without a vocabulary, whose blocks read and
    /// write rows alone. It has no tokens.
    pub(crate) fn none() -> Result<Tokenizer> {
        let tokens = StringTable::empty();
        let token_index = Index::build(&tokens, false);
        Ok(Tokenizer {
            kind: Kind::Rwkv,
            tokens,
            token_index,
            attrs: Vec::new(),
            scores: Vec::new(),
            merges: None,
            pre: PreTokenizer::for_name("default")?,
            pre_name: String::new(),
            special: Vec::new(),
            byte_tokens: Vec::new(),
            bos: None,
            eos: None,
            eot: None,
            add_bos: false,
            add_eos: false,
            add_space_prefix: false,
            lead: Lead::Usual,
            end_tokens: Vec::new(),
            suppressed: Vec::new(),
            infill: InfillTokens::default(),
            unk: None,
            sep: None,
            add_sep: false,
            max_token_len: 0,
            normalizer: wordpiece::Normalizer {
                lowercase: false,
                strip_accents: false,
            },
            composes: false,
            drops_whitespace: false,
            soprano: false,
            absent: None,
            unigram: None,
            rwkv: None,
            plamo: None,
            dna: None,
        })
    }

    /// Builds the tokenizer described by a model file's metadata.
    pub fn from_gguf(file: &Gguf) -> Result<Tokenizer> {
        let model = file.get_str("tokenizer.ggml.model").unwrap_or("llama");
        let kind = match model {
            "llama" => Kind::SentencePiece,
            "gpt2" | "gemma4" | "whitespace" | "hybriddna" => Kind::Bpe,
            "bert" => Kind::WordPiece,
            "t5" => Kind::Unigram,
            "rwkv" => Kind::Rwkv,
            "plamo2" | "plamo3" => Kind::Plamo,
            other => return Err(Error::unsupported(format!("tokenizer type '{other}'"))),
        };
        let token_array = file
            .get_array("tokenizer.ggml.tokens")
            .ok_or_else(|| Error::format("the model has no vocabulary (tokenizer.ggml.tokens)"))?;
        let tokens = StringTable::new(file.mapping(), &token_array, "tokenizer.ggml.tokens")?;
        let n_tokens = tokens.len();
        if n_tokens == 0 {
            return Err(Error::format("the vocabulary is empty"));
        }
        let token_index = Index::build(&tokens, false);

        // Token types become attribute flags. A missing table means every
        // token is ordinary text.
        let mut attrs = vec![attr::NORMAL; n_tokens];
        if let Some(types) = file.get_array("tokenizer.ggml.token_type") {
            if types.len() < n_tokens {
                return Err(Error::format(
                    "tokenizer.ggml.token_type is shorter than the vocabulary",
                ));
            }
            for (id, flags) in attrs.iter_mut().enumerate() {
                *flags = match types.number(id).unwrap_or(0.0) as i64 {
                    1 => attr::NORMAL,
                    2 => attr::UNKNOWN,
                    3 => attr::CONTROL,
                    4 => attr::USER_DEFINED,
                    5 => attr::UNUSED,
                    6 => attr::BYTE,
                    _ => 0,
                };
            }
        }

        let mut scores = Vec::new();
        let mut merges = None;
        // A Gemma 4 vocabulary names its family by its type.
        let pre_name = match model {
            "gemma4" => "gemma4".to_string(),
            _ => file.get_str("tokenizer.ggml.pre").unwrap_or("").to_string(),
        };
        let mut pre = PreTokenizer::for_name("default")?;
        match kind {
            Kind::SentencePiece | Kind::Unigram | Kind::Plamo => {
                if let Some(array) = file.get_array("tokenizer.ggml.scores") {
                    if array.len() < n_tokens {
                        return Err(Error::format(
                            "tokenizer.ggml.scores is shorter than the vocabulary",
                        ));
                    }
                    scores = (0..n_tokens)
                        .map(|id| array.number(id).unwrap_or(0.0) as f32)
                        .collect();
                } else {
                    scores = vec![0.0; n_tokens];
                }
            }
            Kind::Bpe => {
                let array = file.get_array("tokenizer.ggml.merges").ok_or_else(|| {
                    Error::format("the BPE tokenizer has no merge list (tokenizer.ggml.merges)")
                })?;
                let table = StringTable::new(file.mapping(), &array, "tokenizer.ggml.merges")?;
                let index = Index::build(&table, true);
                merges = Some((table, index));
                pre = PreTokenizer::for_name(&pre_name)?;
            }
            Kind::WordPiece | Kind::Rwkv => {}
        }

        // Special token ids: defaults by kind, then the file's own values.
        let in_range = |id: Option<u32>| id.filter(|&id| (id as usize) < n_tokens);
        let read_id = |key: &str, default: Option<u32>| {
            let from_file = file.get_u64(key).and_then(|id| u32::try_from(id).ok());
            in_range(from_file).or(in_range(default))
        };
        // SentencePiece models reserve ids 1 and 2 by convention. BPE
        // models have no convention, so a missing key means no such token.
        let (default_bos, default_eos) = match kind {
            Kind::SentencePiece | Kind::Plamo => (Some(1), Some(2)),
            Kind::Bpe => (None, None),
            Kind::WordPiece => (Some(101), None),
            Kind::Unigram => (None, Some(1)),
            Kind::Rwkv => (None, None),
        };
        let bos = read_id("tokenizer.ggml.bos_token_id", default_bos);
        let eos = read_id("tokenizer.ggml.eos_token_id", default_eos);
        let mut eot = read_id("tokenizer.ggml.eot_token_id", None);
        let eom = read_id("tokenizer.ggml.eom_token_id", None);

        // GPT-J was trained without one, also where its vocabulary has one
        // (the Japanese novel model's AlbertTokenizer leaves out [CLS]).
        let gptj = file.get_str("general.architecture") == Some("gptj");
        let default_add_bos =
            (matches!(kind, Kind::SentencePiece | Kind::WordPiece) || pre.add_bos) && !gptj;
        // Gemma 4 files can say not to add BOS, but the model needs it, so
        // llama.cpp adds it anyway.
        let add_bos = (file
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(default_add_bos)
            || model == "gemma4")
            && bos.is_some();
        let add_eos = file
            .get_bool("tokenizer.ggml.add_eos_token")
            .unwrap_or(kind == Kind::Unigram)
            && eos.is_some();
        let default_unk = match kind {
            Kind::WordPiece => Some(100),
            Kind::Unigram => Some(2),
            Kind::Plamo => Some(0),
            _ => None,
        };
        let unk = read_id("tokenizer.ggml.unknown_token_id", default_unk);
        let sep = read_id(
            "tokenizer.ggml.seperator_token_id",
            (kind == Kind::WordPiece).then_some(102),
        );
        let drops_whitespace = model == "whitespace";
        let lowercase = file
            .get_bool("tokenizer.ggml.normalizer.lowercase")
            .unwrap_or(!drops_whitespace);
        let normalizer = wordpiece::Normalizer {
            lowercase,
            strip_accents: file
                .get_bool("tokenizer.ggml.normalizer.strip_accents")
                .unwrap_or(lowercase),
        };
        let architecture = file.get_str("general.architecture").unwrap_or("");
        let composes = file
            .get_bool("tokenizer.ggml.normalizer.nfc")
            .unwrap_or(kind == Kind::Bpe && compose::composes(&pre_name, architecture));
        let add_space_prefix = file
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(kind == Kind::SentencePiece);
        let lead = match file.get_str("tokenizer.ggml.metaspace.prepend_scheme") {
            Some("first") => Lead::First,
            Some("always") => Lead::Always,
            Some("never") => Lead::Usual,
            Some(other) => {
                return Err(Error::unsupported(format!(
                    "spaces before words by the scheme {other:?}"
                )));
            }
            None if pre_name == "mmbert" => Lead::Always,
            None => Lead::Usual,
        };
        // RoBERTa's vocabularies part a pair of texts.
        let separates = matches!(&pre_name[..], "jina-v1-en" | "jina-v2-code" | "roberta-bpe");
        let soprano = pre_name == "soprano";

        let mut tokenizer = Tokenizer {
            kind,
            tokens,
            token_index,
            attrs,
            scores,
            merges,
            pre,
            pre_name,
            special: Vec::new(),
            byte_tokens: Vec::new(),
            bos,
            eos,
            eot,
            add_bos,
            add_eos,
            add_space_prefix,
            lead,
            end_tokens: Vec::new(),
            suppressed: Vec::new(),
            infill: InfillTokens::default(),
            unk,
            sep,
            add_sep: file
                .get_bool("tokenizer.ggml.add_sep_token")
                .unwrap_or(kind == Kind::WordPiece || separates),
            max_token_len: 0,
            normalizer,
            composes,
            drops_whitespace,
            soprano,
            absent: None,
            unigram: None,
            rwkv: None,
            plamo: None,
            dna: None,
        };
        if model == "hybriddna" {
            let finds = file.get_bool("tokenizer.ggml.dna_auto_tags");
            tokenizer.dna = dna::Dna::new(&tokenizer, finds.unwrap_or(false));
        }
        if matches!(kind, Kind::WordPiece | Kind::Unigram) {
            tokenizer.max_token_len = (0..n_tokens)
                .map(|id| tokenizer.tokens.get(id).len())
                .max()
                .unwrap_or(0);
        }
        if kind == Kind::Unigram {
            let charsmap = file
                .get_array("tokenizer.ggml.precompiled_charsmap")
                .filter(|array| !array.is_empty())
                .map(|array| {
                    unigram::Charsmap::new(file.mapping(), array.file_offset(), array.raw().len())
                });
            let texts = (0..n_tokens).map(|id| tokenizer.tokens.get(id).to_vec());
            let mut settings =
                unigram::Unigram::new(texts, &tokenizer.attrs, &tokenizer.scores, charsmap);
            let flag = |key: &str, default: bool| file.get_bool(key).unwrap_or(default);
            settings.add_space_prefix = flag("tokenizer.ggml.add_space_prefix", false);
            settings.remove_extra_whitespaces =
                flag("tokenizer.ggml.remove_extra_whitespaces", false);
            settings.treat_whitespace_as_suffix =
                flag("tokenizer.ggml.treat_whitespace_as_suffix", false);
            tokenizer.unigram = Some(settings);
        }
        if kind == Kind::Rwkv {
            let spellings = (0..n_tokens).map(|id| tokenizer.tokens.get(id));
            tokenizer.rwkv = Some(rwkv::Escaped::new(spellings));
        }
        if kind == Kind::Plamo {
            let tokens = (0..n_tokens).map(|id| (tokenizer.tokens.get(id), tokenizer.attrs[id]));
            let settings = plamo::Plamo::new(tokens, model == "plamo3");
            let settings = settings.ok_or_else(|| Error::format("a byte has no token"))?;
            tokenizer.plamo = Some(settings);
        }

        // Generation stops at the model's own end tokens and at any token
        // whose text is a known end marker. Those are control tokens even
        // when the file does not say so.
        let infill = InfillTokens::find(file, &mut tokenizer);
        tokenizer.infill = infill;
        let mut end_tokens: Vec<u32> = [eos, eot, eom].into_iter().flatten().collect();
        let own = end_tokens.clone();
        end_tokens.extend(infill.ends());
        let marked: Vec<u32> = END_TOKENS
            .iter()
            .filter_map(|text| tokenizer.find(text.as_bytes()))
            .collect();
        end_tokens.extend(&marked);
        let has_end = |text: &str, ends: &[u32]| {
            tokenizer
                .find(text.as_bytes())
                .is_some_and(|id| ends.contains(&id))
        };
        // Two exceptions, as in llama.cpp. Formats that end a reply with
        // `<|return|>` or `<|flush|>` use `<|end|>` inside a reply.
        let mut ordinary = Vec::new();
        if (has_end("<|return|>", &end_tokens) && has_end("<|call|>", &end_tokens))
            || (has_end("<|calls|>", &end_tokens) && has_end("<|flush|>", &end_tokens))
        {
            ordinary.extend(
                tokenizer
                    .find(b"<|end|>")
                    .map(|id| (id, attr::USER_DEFINED)),
            );
        }
        // And in Gemma 4 and a few other vocabularies, `</s>` is plain text.
        // So it is in Qwen's, whose files say so. No text of theirs was ever
        // made of that token, and llama.cpp puts it in for the end of a line
        // that is struck out in HTML.
        let has_types = file.get_array("tokenizer.ggml.token_type").is_some();
        let is_plain = |id: u32| {
            (kind == Kind::Bpe
                && has_types
                && tokenizer.attrs[id as usize] == attr::NORMAL
                && !own.contains(&id))
                || has_end("<|tool_response>", &end_tokens)
                || has_end("<|plamo:eos|>", &end_tokens)
                || tokenizer.find(b"<rfl:parameter name=\"").is_some()
        };
        let plain = tokenizer.find(b"</s>").filter(|&id| is_plain(id));
        ordinary.extend(plain.map(|id| (id, attr::NORMAL)));
        end_tokens.retain(|id| !ordinary.iter().any(|(other, _)| other == id));
        for &id in &end_tokens {
            // An RWKV World model ends a turn with a paragraph break, which
            // stays ordinary text, as in llama.cpp.
            if kind == Kind::Rwkv && !marked.contains(&id) {
                continue;
            }
            tokenizer.attrs[id as usize] |= attr::CONTROL;
        }
        for &(id, flags) in &ordinary {
            tokenizer.attrs[id as usize] = flags;
        }
        amend::amend(&mut tokenizer)?;
        eot = eot.or_else(|| marked.into_iter().find(|id| end_tokens.contains(id)));
        end_tokens.sort_unstable();
        end_tokens.dedup();
        tokenizer.end_tokens = end_tokens;
        tokenizer.eot = eot;
        if let Some(array) = file.get_array("tokenizer.ggml.suppress_tokens") {
            let ids = (0..array.len()).filter_map(|index| array.unsigned(index));
            let known = ids.filter(|&id| id < n_tokens as u64);
            tokenizer.suppressed = known.map(|id| id as u32).collect();
            tokenizer.suppressed.sort_unstable();
            tokenizer.suppressed.dedup();
        }

        let mut special: Vec<u32> = (0..n_tokens as u32)
            .filter(|&id| tokenizer.attrs[id as usize] & attr::SPECIAL != 0)
            .collect();
        special.retain(|&id| !tokenizer.tokens.get(id as usize).is_empty());
        special.sort_by_key(|&id| std::cmp::Reverse(tokenizer.tokens.get(id as usize).len()));
        tokenizer.special = special;

        if kind == Kind::Bpe && !tokenizer.pre.raw_bytes && !soprano {
            let absent: [bool; 256] = std::array::from_fn(|byte| {
                let letter = unicode::byte_to_char(byte as u8);
                let letter = tokenizer.find(letter.encode_utf8(&mut [0; 4]).as_bytes());
                letter.is_none()
            });
            tokenizer.absent = absent.contains(&true).then(|| Box::new(absent));
        }
        if kind == Kind::SentencePiece || tokenizer.pre.raw_bytes {
            tokenizer.byte_tokens = (0..=255u8)
                .map(|byte| {
                    let escaped = format!("<0x{byte:02X}>");
                    tokenizer
                        .find(escaped.as_bytes())
                        .or_else(|| tokenizer.find(&[byte]))
                })
                .collect();
        }
        if kind == Kind::Unigram {
            let is_byte = |&id: &u32| tokenizer.attrs[id as usize] & attr::BYTE != 0;
            let spelled = |byte: u8| tokenizer.find(format!("<0x{byte:02X}>").as_bytes());
            let bytes: Option<Vec<u32>> = (0..=255u8).map(|b| spelled(b).filter(is_byte)).collect();
            tokenizer.byte_tokens = bytes.into_iter().flatten().map(Some).collect();
        }
        Ok(tokenizer)
    }

    /// The algorithm this tokenizer uses.
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// Number of tokens in the vocabulary.
    pub fn n_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// The beginning-of-text token.
    pub fn bos(&self) -> Option<u32> {
        self.bos
    }

    /// The end-of-text token.
    pub fn eos(&self) -> Option<u32> {
        self.eos
    }

    /// The end-of-turn token.
    pub fn eot(&self) -> Option<u32> {
        self.eot
    }

    /// True when prompts start with the beginning-of-text token.
    pub fn adds_bos(&self) -> bool {
        self.add_bos
    }

    /// Whether this vocabulary means the same as `other`. One may be padded
    /// with a few more tokens.
    pub fn same_vocabulary(&self, other: &Tokenizer) -> bool {
        let shared = self.n_tokens().min(other.n_tokens()) as u32;
        self.n_tokens().abs_diff(other.n_tokens()) <= 128
            && (0..shared).all(|token| self.token_text(token) == other.token_text(token))
    }

    /// True when `token` ends generation.
    pub fn is_end(&self, token: u32) -> bool {
        self.end_tokens.contains(&token)
    }

    /// The tokens that end generation.
    pub fn end_tokens(&self) -> &[u32] {
        &self.end_tokens
    }

    /// The tokens that the file says are never to be written, sorted: they
    /// stand for an image or a sound (Gemma 4), or were never trained
    /// (MiniMax). A sampler [for this tokenizer] never picks one.
    ///
    /// [for this tokenizer]: crate::sampler::Sampler::for_tokenizer
    pub fn suppressed(&self) -> &[u32] {
        &self.suppressed
    }

    /// The tokens that mark a gap for the model to fill.
    pub fn infill(&self) -> InfillTokens {
        self.infill
    }

    /// True when `token` is an ordinary token of text, not a control,
    /// unused, unknown or byte token.
    pub fn is_normal(&self, token: u32) -> bool {
        self.attrs
            .get(token as usize)
            .is_some_and(|flags| flags & attr::NORMAL != 0)
    }

    /// True when `token` is a control token, which is not shown as text.
    pub fn is_control(&self, token: u32) -> bool {
        self.attrs
            .get(token as usize)
            .is_some_and(|flags| flags & attr::CONTROL != 0)
    }

    /// True when `token` was added to the vocabulary for a use of its own. Its
    /// text becomes this token wherever it stands, also in what a user says.
    pub fn is_user_defined(&self, token: u32) -> bool {
        self.attrs
            .get(token as usize)
            .is_some_and(|flags| flags & attr::USER_DEFINED != 0)
    }

    /// True when `token` stands for text that the vocabulary has no token for.
    pub fn is_unknown(&self, token: u32) -> bool {
        self.attrs
            .get(token as usize)
            .is_some_and(|flags| flags & attr::UNKNOWN != 0)
    }

    /// The pre-tokenizer name from the file, and whether it was recognized.
    /// An unrecognized name falls back to a default that may split text
    /// differently from the model's training.
    pub fn pre_tokenizer(&self) -> (&str, bool) {
        (
            &self.pre_name,
            self.kind == Kind::SentencePiece || self.pre.known,
        )
    }

    /// The text of a token that a model may not have.
    fn text_of(&self, token: Option<u32>) -> String {
        let text = token.map(|token| self.token_text(token));
        String::from_utf8_lossy(text.unwrap_or_default()).into_owned()
    }

    /// The vocabulary text of `token`, exactly as stored in the file.
    pub fn token_text(&self, token: u32) -> &[u8] {
        self.tokens.get(token as usize)
    }

    /// Looks up a token by its vocabulary text.
    pub fn find(&self, text: &[u8]) -> Option<u32> {
        self.token_index
            .find(&self.tokens, hash_more(HASH_SEED, text), |candidate| {
                candidate == text
            })
    }

    /// Splits text into words as the BPE vocabularies of `family` do from now on, for
    /// those who look for the right one.
    pub(crate) fn split_like(&mut self, family: &str) -> Result<()> {
        self.pre = PreTokenizer::for_name(family)?;
        self.pre_name = family.to_string();
        Ok(())
    }

    /// Splits text into words by `expressions`, one after the other, from now on, and takes
    /// whole words from the vocabulary only if `ignores_merges`.
    pub(crate) fn split_by(&mut self, expressions: &[String], ignores_merges: bool) -> Result<()> {
        self.pre = PreTokenizer::of(expressions, ignores_merges)?;
        Ok(())
    }

    /// Converts text to token ids.
    ///
    /// `add_special` adds the beginning and end tokens the model expects.
    /// `parse_special` turns control token text such as `<|im_end|>` into
    /// the control token. Leave it off for text that comes from a user.
    pub fn encode(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<u32> {
        self.encode_parts(&[(text, parse_special)], add_special)
    }

    /// Converts a text made of several parts to token ids.
    ///
    /// The parts are tokenized as one string, exactly as if they had been
    /// joined. The flag of each part says whether control token text inside
    /// it becomes a control token. A chat prompt uses this to trust its own
    /// markup and nothing a user typed.
    pub fn encode_parts(&self, parts: &[(&str, bool)], add_special: bool) -> Vec<u32> {
        let mut joined = String::with_capacity(parts.iter().map(|(text, _)| text.len()).sum());
        // Byte ranges in which control tokens may be matched.
        let mut trusted = Vec::new();
        for &(text, parse_special) in parts {
            if parse_special && !text.is_empty() {
                trusted.push(joined.len()..joined.len() + text.len());
            }
            joined.push_str(text);
        }
        let bytes = joined.as_bytes();
        let mut out = Vec::with_capacity(bytes.len() / 3 + 2);
        if add_special && self.add_bos {
            out.extend(self.bos);
        }
        // A space is put before text that starts the prompt or follows a
        // special token, when the model wants one, or only before what starts
        // the prompt.
        let mut after_special = true;
        for (index, fragment) in self.partition(bytes, &trusted).into_iter().enumerate() {
            match fragment {
                Fragment::Token(id) => {
                    out.push(id);
                    after_special = true;
                }
                Fragment::Text(range) => {
                    let text = self.normalized(&bytes[range]);
                    let spaced = text.starts_with(b" ") || text.starts_with(SPACE_MARK.as_bytes());
                    let starts = self.lead == Lead::First && index == 0 && !spaced;
                    match self.kind {
                        Kind::SentencePiece => {
                            let lead = match self.lead {
                                Lead::First => starts,
                                _ => after_special,
                            };
                            let lead = lead && self.add_space_prefix;
                            self.encode_sentencepiece(&text, lead, &mut out);
                        }
                        Kind::Bpe if starts => {
                            let text = String::from_utf8_lossy(&text);
                            self.encode_bpe(&format!("{SPACE_MARK}{text}"), &mut out);
                        }
                        Kind::Bpe if self.drops_whitespace => {
                            let text = String::from_utf8_lossy(&text);
                            for word in text.split(unicode::is_whitespace) {
                                match self.normalizer.lowercase {
                                    true => {
                                        let word: String =
                                            word.chars().map(unicode::to_lower).collect();
                                        self.encode_bpe(&word, &mut out);
                                    }
                                    false => self.encode_bpe(word, &mut out),
                                }
                            }
                        }
                        Kind::Bpe if self.soprano => {
                            let text = String::from_utf8_lossy(&text);
                            self.encode_bpe(&soprano_text(&text), &mut out)
                        }
                        Kind::Bpe => {
                            let text = String::from_utf8_lossy(&text);
                            match &self.dna {
                                Some(dna) => self.encode_with_dna(dna, &text, &mut out),
                                None => self.encode_bpe(&text, &mut out),
                            }
                        }
                        Kind::WordPiece => self.encode_wordpiece(
                            &String::from_utf8_lossy(&text),
                            self.normalizer,
                            &mut out,
                        ),
                        Kind::Unigram => {
                            if let Some(unigram) = &self.unigram {
                                self.encode_unigram(unigram, &text, &mut out);
                            }
                        }
                        Kind::Rwkv => {
                            if let Some(escaped) = &self.rwkv {
                                self.encode_rwkv(escaped, &text, &mut out);
                            }
                        }
                        Kind::Plamo => {
                            if let Some(plamo) = &self.plamo {
                                let text = String::from_utf8_lossy(&text);
                                self.encode_plamo(plamo, &text, &mut out);
                            }
                        }
                    }
                    after_special = false;
                }
            }
        }
        if add_special && self.add_eos {
            out.extend(self.eos);
        }
        // WordPiece inputs always end with the separator.
        if add_special && self.kind == Kind::WordPiece {
            out.extend(self.sep);
        }
        out
    }

    /// `text` as the vocabulary has it: its characters composed, where the
    /// model's own tokenizer composes them.
    fn normalized<'a>(&self, text: &'a [u8]) -> Cow<'a, [u8]> {
        match std::str::from_utf8(text) {
            Ok(text) if self.composes => match compose::compose(text) {
                Cow::Borrowed(text) => Cow::Borrowed(text.as_bytes()),
                Cow::Owned(text) => Cow::Owned(text.into_bytes()),
            },
            // Nemotron's embedding model takes out the joiners that part a
            // bracket from what follows it.
            Ok(text) if self.pre_name == "nemotron-3.5-embed" && text.contains(JOINER) => {
                let text = text.replace(&format!("[{JOINER}"), "[");
                Cow::Owned(text.replace(&format!("<{JOINER}"), "<").into_bytes())
            }
            _ => Cow::Borrowed(text),
        }
    }

    /// The tokens of a pair of texts, such as a query and a document for a
    /// reranker, laid out as llama.cpp's server lays them out: the start
    /// token, the first text, the end token, the separator, the second
    /// text and the end token, each token where the model asks for it.
    pub fn encode_pair(&self, first: &str, second: &str) -> Vec<u32> {
        let end = self.eos.or(self.sep);
        let mut out = Vec::new();
        if self.add_bos {
            out.extend(self.bos);
        }
        out.extend(self.encode(first, false, false));
        if self.add_eos {
            out.extend(end);
        }
        if self.add_sep {
            out.extend(self.sep);
        }
        out.extend(self.encode(second, false, false));
        if self.add_eos {
            out.extend(end);
        }
        out
    }

    /// Appends the bytes `token` stands for to `out`.
    ///
    /// Control tokens produce nothing unless `special` is set. The bytes of
    /// one token are not always whole UTF-8 characters.
    pub fn append_piece(&self, token: u32, special: bool, out: &mut Vec<u8>) {
        let Some(&flags) = self.attrs.get(token as usize) else {
            return;
        };
        if !special && flags & (attr::CONTROL | attr::UNKNOWN) != 0 {
            return;
        }
        let text = self.tokens.get(token as usize);
        // Every RWKV World token stands for the bytes it spells, whatever
        // its type.
        if self.kind == Kind::Rwkv {
            rwkv::unescape(text, out);
        } else if flags & attr::SPECIAL != 0 {
            out.extend_from_slice(text);
        } else if self.kind == Kind::Plamo {
            match parse_byte_token(text).filter(|_| flags & attr::BYTE != 0) {
                Some(byte) => out.push(byte),
                None => out.extend_from_slice(text),
            }
        } else if flags & attr::NORMAL != 0 {
            if matches!(
                self.kind,
                Kind::SentencePiece | Kind::WordPiece | Kind::Unigram
            ) || self.pre.escape_spaces
            {
                append_unmarked(text, out);
            } else if self.pre.raw_bytes {
                out.extend_from_slice(text);
            } else if let Some(bases) = self.dna.as_ref().and_then(|_| dna::bases(text)) {
                out.extend_from_slice(bases);
            } else {
                append_byte_level(text, out);
            }
        } else if flags & attr::BYTE != 0 {
            out.extend(parse_byte_token(text));
        }
    }

    /// Converts token ids back to text. Bytes that do not form valid UTF-8
    /// become replacement characters.
    pub fn decode(&self, tokens: &[u32], special: bool) -> String {
        let mut bytes = Vec::new();
        for &token in tokens {
            self.append_piece(token, special, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Splits `text` at special tokens.
    ///
    /// Tokens are tried longest first, and each one splits every remaining
    /// stretch of text at each place it occurs. Control tokens are matched
    /// only where they lie entirely inside one of the `trusted` ranges.
    fn partition(&self, text: &[u8], trusted: &[Range<usize>]) -> Vec<Fragment> {
        if text.is_empty() {
            return Vec::new();
        }
        let is_trusted = |start: usize, end: usize| {
            trusted
                .iter()
                .any(|range| range.start <= start && end <= range.end)
        };
        let mut fragments = vec![Fragment::Text(0..text.len())];
        // Most special tokens start with a byte the text does not contain.
        let mut present = [false; 256];
        for &byte in text {
            present[byte as usize] = true;
        }
        for &id in &self.special {
            let flags = self.attrs[id as usize];
            let needs_trust = flags & (attr::CONTROL | attr::UNKNOWN) != 0;
            if needs_trust && trusted.is_empty() {
                continue;
            }
            let needle = self.tokens.get(id as usize);
            if !present[needle[0] as usize] || find_bytes(text, needle).is_none() {
                continue;
            }
            let mut split = Vec::with_capacity(fragments.len() + 2);
            for fragment in fragments {
                let Fragment::Text(range) = fragment else {
                    split.push(fragment);
                    continue;
                };
                // `pos` is where the pending text starts, and `search` where
                // the next match may start. They differ after a match that
                // was skipped for lying in untrusted text.
                let (mut pos, mut search) = (range.start, range.start);
                while let Some(found) = find_bytes(&text[search..range.end], needle) {
                    let at = search + found;
                    if needs_trust && !is_trusted(at, at + needle.len()) {
                        search = at + 1;
                        continue;
                    }
                    let before = match flags & attr::TAKES_BEFORE != 0 {
                        true => pos + without_space(&text[pos..at], str::trim_end),
                        false => at,
                    };
                    if before > pos {
                        split.push(Fragment::Text(pos..before));
                    }
                    split.push(Fragment::Token(id));
                    pos = at + needle.len();
                    if flags & attr::TAKES_AFTER != 0 {
                        let rest = &text[pos..range.end];
                        pos += rest.len() - without_space(rest, str::trim_start);
                    }
                    search = pos;
                }
                if pos < range.end {
                    split.push(Fragment::Text(pos..range.end));
                }
            }
            fragments = split;
        }
        fragments
    }

    /// Tokenizes plain text the SentencePiece way, as if a space came before
    /// it where `lead` is set.
    fn encode_sentencepiece(&self, text: &[u8], lead: bool, out: &mut Vec<u32>) {
        // Spaces become the visible space mark, which is how the vocabulary
        // spells them.
        let mut marked = Vec::with_capacity(text.len() + text.len() / 2 + 4);
        if lead {
            marked.extend_from_slice(SPACE_MARK.as_bytes());
        }
        for &byte in text {
            if byte == b' ' {
                marked.extend_from_slice(SPACE_MARK.as_bytes());
            } else {
                marked.push(byte);
            }
        }

        // Merge the pair that forms the highest scoring token first.
        let score_of = |pair: &[u8], _split: usize| {
            self.find(pair)
                .map(|id| score_key(self.scores[id as usize]))
        };
        let mut pieces = Vec::new();
        merge::merge(&marked, merge::char_lengths(&marked), score_of, &mut pieces);

        for (start, len) in pieces {
            let piece = &marked[start..start + len];
            match self.find(piece) {
                Some(id) => out.push(id),
                // A character outside the vocabulary is spelled in bytes.
                None => out.extend(
                    piece
                        .iter()
                        .filter_map(|&byte| self.byte_tokens[byte as usize]),
                ),
            }
        }
    }

    /// Tokenizes plain text the BPE way.
    fn encode_bpe(&self, text: &str, out: &mut Vec<u32>) {
        let Some((merges, merge_index)) = &self.merges else {
            return;
        };
        // Some families spell spaces the SentencePiece way.
        let escaped;
        let text = if self.pre.escape_spaces {
            escaped = text.replace(' ', SPACE_MARK);
            escaped.as_str()
        } else {
            text
        };
        // The rank of a merge rule is its position in the list. Lower ranks
        // merge first.
        let rank_of = |pair: &[u8], split: usize| {
            let (left, right) = pair.split_at(split);
            let hash = hash_more(hash_more(hash_more(HASH_SEED, left), b" "), right);
            let rank = merge_index.find(merges, hash, |rule| {
                rule.len() == pair.len() + 1
                    && rule[..split] == *left
                    && rule[split] == b' '
                    && rule[split + 1..] == *right
            })?;
            Some(u32::MAX - rank)
        };

        let mut word = Vec::new();
        let mut pieces = Vec::new();
        let mut add = |raw: &[u8], out: &mut Vec<u32>| {
            word.clear();
            if self.pre.raw_bytes {
                word.extend_from_slice(raw);
            } else {
                // The vocabulary spells every byte as a printable character.
                let mut utf8 = [0u8; 4];
                let absent = self.absent.as_deref();
                let is_there = |byte: &&u8| absent.is_none_or(|absent| !absent[**byte as usize]);
                for &byte in raw.iter().filter(is_there) {
                    word.extend_from_slice(
                        unicode::byte_to_char(byte)
                            .encode_utf8(&mut utf8)
                            .as_bytes(),
                    );
                }
            }

            // A word that is itself a token skips merging, in families that
            // say so. Runs of line feeds always do in raw families, where
            // the merges never join them.
            let whole = self.pre.ignore_merges
                || (self.pre.raw_bytes && raw.iter().all(|&byte| byte == b'\n'));
            if whole {
                if let Some(id) = self.find(&word) {
                    out.push(id);
                    return;
                }
            }
            merge::merge(&word, merge::char_lengths(&word), rank_of, &mut pieces);
            for &(piece_start, len) in &pieces {
                let piece = &word[piece_start..piece_start + len];
                match self.find(piece) {
                    Some(id) => out.push(id),
                    // Soprano's vocabulary has no bytes: a piece it does not
                    // know is one unknown token, as llama.cpp reads it.
                    None if self.soprano => out.extend(self.unk),
                    // Raw families spell unknown bytes as `<0xNN>` tokens,
                    // byte-level ones as their one-character tokens.
                    None if self.pre.raw_bytes => out.extend(
                        piece
                            .iter()
                            .filter_map(|&byte| self.byte_tokens[byte as usize]),
                    ),
                    None => out.extend(piece.iter().filter_map(|&byte| self.find(&[byte]))),
                }
            }
        };
        let mut start = 0;
        for end in self.pre.split(text) {
            let raw = &text[start..end];
            start = end;
            if self.lead != Lead::Always || raw.bytes().all(|byte| byte == b'\n') {
                add(raw.as_bytes(), out);
                continue;
            }
            // Every word begins with a space, also the first of a line that
            // has none.
            for word in raw
                .strip_prefix(SPACE_MARK)
                .unwrap_or(raw)
                .split(SPACE_MARK)
            {
                add(format!("{SPACE_MARK}{word}").as_bytes(), out);
            }
        }
    }
}

/// Soprano's text as its tokenizer reads it, as llama.cpp prepares it: each
/// run of white space is one space, and every other character is lowercase
/// by llama.cpp's table, one for one. Only the capital I with a dot above
/// becomes two, an i and a combining dot, as Unicode's full lowercase has
/// it.
fn soprano_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut space = false;
    for c in text.chars() {
        if unicode::is_whitespace(c) {
            if !space {
                out.push(' ');
            }
            space = true;
        } else {
            match c {
                '\u{130}' => out.push_str("i\u{307}"),
                other => out.push(unicode::to_lower(other)),
            }
            space = false;
        }
    }
    out
}

/// Maps a score to an integer that sorts the same way, so the merge queue
/// can compare priorities exactly.
fn score_key(score: f32) -> u32 {
    let bits = score.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

/// How long `text` is once `trim` took white space away.
fn without_space(text: &[u8], trim: fn(&str) -> &str) -> usize {
    std::str::from_utf8(text).map_or(text.len(), |text| trim(text).len())
}

/// Position of the first occurrence of `needle` in `haystack`.
fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    let first = needle[0];
    let last_start = haystack.len() - needle.len();
    let mut pos = 0;
    while pos <= last_start {
        pos += haystack[pos..=last_start]
            .iter()
            .position(|&byte| byte == first)?;
        if &haystack[pos..pos + needle.len()] == needle {
            return Some(pos);
        }
        pos += 1;
    }
    None
}

/// Appends SentencePiece token text with space marks turned back to spaces.
fn append_unmarked(text: &[u8], out: &mut Vec<u8>) {
    let mark = SPACE_MARK.as_bytes();
    let mut rest = text;
    while let Some(at) = find_bytes(rest, mark) {
        out.extend_from_slice(&rest[..at]);
        out.push(b' ');
        rest = &rest[at + mark.len()..];
    }
    out.extend_from_slice(rest);
}

/// Appends byte-level BPE token text as the bytes its characters stand for.
fn append_byte_level(text: &[u8], out: &mut Vec<u8>) {
    match std::str::from_utf8(text) {
        Ok(text) => {
            let mut utf8 = [0u8; 4];
            for c in text.chars() {
                match unicode::char_to_byte(c) {
                    Some(byte) => out.push(byte),
                    None => out.extend_from_slice(c.encode_utf8(&mut utf8).as_bytes()),
                }
            }
        }
        Err(_) => out.extend_from_slice(text),
    }
}

/// The byte a token spelled `<0xNN>` stands for.
fn parse_byte_token(text: &[u8]) -> Option<u8> {
    let hex = text.strip_prefix(b"<0x")?.strip_suffix(b">")?;
    u8::from_str_radix(std::str::from_utf8(hex).ok()?, 16).ok()
}

#[cfg(test)]
mod tests;
