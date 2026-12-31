//! The vocabulary of a model: its tokens, and how text becomes tokens.
//!
//! There are two kinds. SentencePiece vocabularies are in `tokenizer.model`, and join
//! the pair of tokens with the highest score first. BPE vocabularies are in
//! `tokenizer.json`, with a list of pairs in the order in which they are joined. They
//! also split text into words first, each in a way of its own. A GGUF file names that
//! way, and `family_of` finds out which one it is.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

use super::checks;
use super::facts::{Fact, Facts};
use super::family::Kind;
use super::pieces;
use super::settings::Settings;
use super::special::{Special, USUAL, tell_spoken};
use super::{read_json, read_text};
use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::json::Json;
use crate::sha256::Sha256;
use crate::tokenizer::{Tokenizer, families, family_that_splits, is_family};

/// What a token is for, as GGUF files number it.
const TEXT: i32 = 1;
const UNKNOWN: i32 = 2;
const CONTROL: i32 = 3;
const ADDED: i32 = 4;
const UNUSED: i32 = 5;
const BYTE: i32 = 6;

/// The score of a token that is not in `tokenizer.model`.
const ADDED_SCORE: f32 = -1000.0;

/// A text with what [`checks::TEXT`] has not, and in which ways of splitting text differ.
const MORE: &str = "HTTPServer camelCase snake_case __init__ x1y22z333 1234567 12,345.678 \
    \u{661}\u{662}\u{663}\u{664} \u{967}\u{968}\u{969}\u{96a} e\u{301}te\u{301} l'\u{e9}t\u{e9} \
    \u{4f60}\u{597d}\u{ff0c}\u{4e16}\u{754c}\u{3002}\u{304b}\u{306a}\u{30ab}\u{30ca} \u{d55c}\u{ad6d} \
    \u{e20}\u{e32}\u{e29}\u{e32}\r\n\r\n  };\n\n\t#include <a>\n\u{a0}\u{3000}IT'S it's we'LL \
    \u{2019}s \u{2014}\u{2014} \u{20ac}5 \u{bd} \u{2160}\u{2161} a\u{200b}b";

/// The tokens of a Gemma 4 that are shown, though they have a purpose. Whoever reads its
/// answers has to see where a thought or a call begins.
const SHOWN: [&str; 7] = [
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    "<|\"|>",
];

/// What SentencePiece writes in place of a space.
const SPACE: &str = "\u{2581}";

/// The tokens of a model.
#[derive(Default)]
struct Vocabulary {
    texts: Vec<String>,
    kinds: Vec<i32>,
    /// Empty for BPE.
    scores: Vec<f32>,
}

/// Writes down the vocabulary of the model in `folder`. `family` is the way in which it
/// splits text, if the user has said it. The weights have `rows` rows for its tokens.
pub fn tell(
    settings: &Settings,
    folder: &Path,
    family: Option<&str>,
    rows: usize,
    facts: &mut Facts,
) -> Result<()> {
    let has = |name: &str| folder.join(name).is_file();
    let has_pieces = has("tokenizer.model");
    let tokenizer = match has("tokenizer.json") {
        true => Some(read_json(&folder.join("tokenizer.json"))?),
        false => None,
    };
    let config = match has("tokenizer_config.json") {
        true => read_json(&folder.join("tokenizer_config.json"))?,
        false => Json::Null,
    };
    let source = Source {
        settings,
        folder,
        family,
        rows,
        tokenizer: tokenizer.as_ref(),
        config: &config,
    };
    match settings.family.kind {
        Kind::Llama | Kind::Ministral3 | Kind::Apertus | Kind::Granite => {
            let prefix = config.get("add_prefix_space").and_then(Json::as_bool);
            if let Some(prefix) = prefix {
                facts.set("tokenizer.ggml.add_space_prefix", prefix);
            }
            source.tell_either(facts)?;
            // SmolLM and small Granites start no text with a token.
            if settings.config.whole("vocab_size") == Some(49152) {
                facts.set("tokenizer.ggml.add_bos_token", false);
            }
            // Code Llama ends its turns with a token that its files do not name.
            if settings.config.whole("vocab_size") == Some(32016) {
                facts.set("tokenizer.ggml.eot_token_id", 32010u32);
            }
        }
        Kind::Gemma => {
            source.tell_pieces(facts)?;
            facts.set("tokenizer.ggml.eot_token_id", 107u32);
            facts.set("tokenizer.ggml.add_space_prefix", false);
        }
        Kind::Gemma2 => {
            source.tell_pieces(facts)?;
            facts.set("tokenizer.ggml.add_space_prefix", false);
        }
        Kind::Gemma3 | Kind::Gemma3n if has_pieces => {
            source.tell_pieces(facts)?;
            facts.set("tokenizer.ggml.add_space_prefix", false);
        }
        Kind::Gemma4 => {
            source.tell_paired_pieces(facts)?;
            facts.set("tokenizer.ggml.add_space_prefix", false);
            facts.set("tokenizer.ggml.add_bos_token", true);
        }
        Kind::DeepSeek if has_pieces => source.tell_pieces(facts)?,
        Kind::Nemotron if has_pieces => {
            source.tell_pieces(facts)?;
            facts.set("tokenizer.ggml.padding_token_id", 0u32);
            facts.set("tokenizer.ggml.unknown_token_id", 1u32);
        }
        Kind::Phi3 | Kind::PhiExperts
            if config.get("tokenizer_class").and_then(Json::as_str) != Some("GPT2Tokenizer") =>
        {
            source.tell_pieces(facts)?;
        }
        Kind::Qwen | Kind::Mamba2 | Kind::GraniteHybrid if has_pieces => {
            source.tell_pieces(facts)?;
        }
        Kind::Mamba if has_pieces && tokenizer.is_none() => source.tell_pieces(facts)?,
        Kind::MiniCpm => source.tell_either(facts)?,
        Kind::Ernie | Kind::ErnieExperts => {
            source.tell_either(facts)?;
            let prefix = config.get("add_prefix_space").and_then(Json::as_bool);
            if let Some(prefix) = prefix {
                facts.set("tokenizer.ggml.add_space_prefix", prefix);
            }
        }
        Kind::Hunyuan => {
            source.tell_words(facts)?;
            if let Some(end) = first_of_ends(folder)? {
                facts.set("tokenizer.ggml.eot_token_id", end);
            }
        }
        Kind::Lfm3 => {
            source.tell_words(facts)?;
            tell_spoken(folder, facts)?;
        }
        _ => source.tell_words(facts)?,
    }
    match facts.get("tokenizer.ggml.tokens") {
        Some(Fact::List(_, tokens, _)) if *tokens != rows => Err(does_not_fit(*tokens, rows)),
        _ => Ok(()),
    }
}

/// Nothing can run a model that has more tokens than rows for them, or fewer.
fn does_not_fit(tokens: usize, rows: usize) -> Error {
    Error::format(format!(
        "the vocabulary has {tokens} tokens, and the weights have {rows} rows for them"
    ))
}

/// The first of the tokens that end an answer, if `generation_config.json` has several.
fn first_of_ends(folder: &Path) -> Result<Option<u32>> {
    let path = folder.join("generation_config.json");
    if !path.is_file() {
        return Ok(None);
    }
    let config = read_json(&path)?;
    let ends = config.get("eos_token_id").and_then(Json::as_array);
    let first = ends.filter(|ends| ends.len() > 1).and_then(<[Json]>::first);
    Ok(first.and_then(Json::as_usize).map(|end| end as u32))
}

/// How many rows the table of tokens needs for the vocabulary of a Gemma 3. The table
/// may have more.
pub fn rows_of_gemma3(settings: &Settings, folder: &Path) -> Result<usize> {
    if folder.join("tokenizer.model").is_file() {
        return settings.config.needed(&["vocab_size"]);
    }
    let tokenizer = read_json(&folder.join("tokenizer.json"))?;
    let words = tokenizer.get("model").and_then(|model| model.get("vocab"));
    let words = match words {
        Some(Json::Object(words)) => words.len(),
        _ => 0,
    };
    let added = tokenizer.get("added_tokens").and_then(Json::as_array);
    Ok(words + added.map_or(0, <[Json]>::len))
}

/// The numbers of two tokens in the `tokenizer.json` of the model in `folder`.
pub fn ids_of(folder: &Path, texts: [&str; 2]) -> Result<[usize; 2]> {
    ids_in(&read_json(&folder.join("tokenizer.json"))?, texts)
}

/// The numbers of these tokens in a `tokenizer.json`.
fn ids_in<const N: usize>(tokenizer: &Json, texts: [&str; N]) -> Result<[usize; N]> {
    let (_, mut words) = words_in(tokenizer)?;
    let added = added_in(tokenizer);
    words.extend(added.iter().map(|added| (&added.text[..], added.id)));
    let missing = texts.iter().find(|text| !words.contains_key(**text));
    match missing {
        None => Ok(texts.map(|text| words[text])),
        Some(missing) => Err(Error::format(format!(
            "tokenizer.json does not have the token {missing}"
        ))),
    }
}

/// Whether the text of a token stands for a single byte.
fn is_byte(text: &str) -> bool {
    let digits = text
        .strip_prefix("<0x")
        .and_then(|rest| rest.strip_suffix('>'));
    digits.is_some_and(|digits| {
        digits.len() == 2 && digits.bytes().all(|digit| digit.is_ascii_hexdigit())
    })
}

/// Whether a `tokenizer.json` was made of a `tokenizer.model` like that of Llama 2.
fn is_like_llama2(tokenizer: &Json) -> bool {
    let model = tokenizer.get("model");
    let model = |key: &str| model.and_then(|model| model.get(key));
    let decoder = tokenizer
        .get("decoder")
        .and_then(|decoder| decoder.get("type"));
    model("type").and_then(Json::as_str) == Some("BPE")
        && model("byte_fallback").and_then(Json::as_bool) == Some(true)
        && decoder.and_then(Json::as_str) == Some("Sequence")
}

/// A token that was added to a vocabulary after its training.
struct Added {
    id: usize,
    text: String,
    /// Whether it stands for something, and is never part of a text.
    is_special: bool,
    /// Whether it is looked for as it is, before the text is changed in any way.
    is_raw: bool,
}

/// What a vocabulary is made of.
struct Source<'a> {
    settings: &'a Settings,
    folder: &'a Path,
    family: Option<&'a str>,
    /// How many tokens the weights have rows for.
    rows: usize,
    /// `tokenizer.json`
    tokenizer: Option<&'a Json>,
    /// `tokenizer_config.json`
    config: &'a Json,
}

impl Source<'_> {
    /// A vocabulary with `size` tokens that stand for nothing yet. That may be a wrong
    /// number, so it is compared with the weights before there is anything for each token.
    fn unused(&self, size: usize) -> Result<Vocabulary> {
        match size > self.rows {
            true => Err(does_not_fit(size, self.rows)),
            false => Ok(Vocabulary::unused(size)),
        }
    }

    /// Writes down the vocabulary, whichever of the two kinds it is.
    fn tell_either(&self, facts: &mut Facts) -> Result<()> {
        match self.tokenizer {
            _ if self.folder.join("tokenizer.model").is_file() => self.tell_pieces(facts),
            Some(json) if is_like_llama2(json) => self.tell_joined_pieces(json, facts),
            _ => self.tell_words(facts),
        }
    }

    /// Writes down the vocabulary in `tokenizer.model`.
    fn tell_pieces(&self, facts: &mut Facts) -> Result<()> {
        let path = self.folder.join("tokenizer.model");
        if !path.is_file() {
            return Err(Error::invalid(format!(
                "{} is missing, which has the vocabulary",
                path.display()
            )));
        }
        let pieces = pieces::read(&std::fs::read(&path)?)?;
        let size = self.settings.config.whole("vocab_size");
        let size = size.filter(|size| *size > 0).unwrap_or(pieces.len());
        let mut words = self.unused(size)?;
        for (id, piece) in pieces.into_iter().enumerate().take(size) {
            // The library knows no difference between a word and an added one here.
            let kind = if piece.kind == ADDED {
                TEXT
            } else {
                piece.kind
            };
            words.put(id, piece.text, kind, piece.score);
        }
        let more = self.folder.join("added_tokens.json");
        if more.is_file() {
            if let Json::Object(added) = read_json(&more)? {
                for (text, id) in added {
                    let id = id.as_usize().unwrap_or(size);
                    words.put(id, text, ADDED, ADDED_SCORE);
                }
            }
        }
        let is_phi = matches!(self.settings.family.kind, Kind::Phi3 | Kind::PhiExperts);
        for added in self.added_in_config() {
            words.add(added, !is_phi);
        }
        if let (Some(tokenizer), true) = (self.tokenizer, is_phi) {
            for added in added_in(tokenizer) {
                words.add(added, false);
            }
        }
        words.tell("llama", "default", facts);
        self.tell_special(Some(words.texts.len()), facts)
    }

    /// Writes down a vocabulary of SentencePiece that only is in `tokenizer.json`. That
    /// has the pairs of tokens in the order in which they are joined, and no scores. The
    /// place of a token's first pair is as good as a score.
    ///
    /// llama.cpp gives all tokens the same score, and joins pairs from the left then.
    fn tell_joined_pieces(&self, tokenizer: &Json, facts: &mut Facts) -> Result<()> {
        let (count, base) = words_in(tokenizer)?;
        let added = self.added(tokenizer, &base);
        let last = added
            .iter()
            .map(|added| added.id.saturating_add(1))
            .max()
            .unwrap_or(0);
        let size = self.settings.config.whole("vocab_size").unwrap_or(0);
        let mut words = self.unused(size.max(count).max(last))?;
        for (text, id) in &base {
            let kind = if is_byte(text) { BYTE } else { TEXT };
            words.put(*id, text.to_string(), kind, 0.0);
        }
        for (rank, [left, right]) in merges_in(tokenizer)?.into_iter().enumerate().rev() {
            if let Some(id) = base.get(&format!("{left}{right}")[..]) {
                words.scores[*id] = -(rank as f32);
            }
        }
        let unknown = tokenizer
            .get("model")
            .and_then(|model| model.get("unk_token"));
        let unknown = unknown.and_then(Json::as_str);
        for added in added {
            let id = added.id;
            let is_unknown = Some(&added.text[..]) == unknown;
            words.add(added, true);
            if is_unknown {
                words.kinds[id] = UNKNOWN;
            }
        }
        words.tell("llama", "default", facts);
        self.tell_special(Some(words.texts.len()), facts)
    }

    /// Writes down the vocabulary of a Gemma 4. It has the tokens of SentencePiece, and
    /// joins pairs of them in the order of a list. GGUF files have that list as well, and
    /// the scores mean nothing.
    fn tell_paired_pieces(&self, facts: &mut Facts) -> Result<()> {
        let tokenizer = self.tokenizer()?;
        let (count, base) = words_in(tokenizer)?;
        let added = added_in(tokenizer);
        let last = added
            .iter()
            .map(|added| added.id.saturating_add(1))
            .max()
            .unwrap_or(0);
        let mut words = self.unused(count.max(last))?;
        for (text, id) in &base {
            let kind = if is_byte(text) { BYTE } else { TEXT };
            words.put(*id, text.to_string(), kind, ADDED_SCORE);
        }
        for added in added {
            let kind = match &added.text[..] {
                text if SHOWN.contains(&text) => ADDED,
                _ if added.is_special => CONTROL,
                _ if added.id < count => TEXT,
                _ => ADDED,
            };
            words.put(added.id, added.text, kind, ADDED_SCORE);
        }
        words.tell("gemma4", "", facts);
        facts.set("tokenizer.ggml.merges", &pairs_in(tokenizer)?[..]);
        self.tell_special(None, facts)
    }

    /// `tokenizer.json`, for a vocabulary that is nowhere else.
    fn tokenizer(&self) -> Result<&Json> {
        self.tokenizer.ok_or_else(|| {
            Error::invalid(format!(
                "{} has no tokenizer.json, which has the vocabulary",
                self.folder.display()
            ))
        })
    }

    /// Writes down the BPE vocabulary in `tokenizer.json`.
    fn tell_words(&self, facts: &mut Facts) -> Result<()> {
        let tokenizer = self.tokenizer()?;
        let kind = tokenizer.get("model").and_then(|model| model.get("type"));
        if kind.is_some_and(|kind| kind.as_str() != Some("BPE")) {
            return Err(Error::unsupported(format!(
                "converting a vocabulary of the kind {}",
                kind.and_then(Json::as_str).unwrap_or("")
            )));
        }
        let (count, base) = words_in(tokenizer)?;
        let added = self.added(tokenizer, &base);
        let size = self.settings.config.whole("vocab_size").unwrap_or(count);
        let last = added
            .iter()
            .map(|added| added.id.saturating_add(1))
            .max()
            .unwrap_or(0);
        if count.max(last) > size {
            return Err(Error::format(format!(
                "the vocabulary has {} tokens, and config.json has room for {size}",
                count.max(last)
            )));
        }
        let mut words = self.unused(size)?;
        let has_bytes = self.settings.family.kind == Kind::Nemotron;
        for (text, id) in &base {
            let kind = if has_bytes && is_byte(text) {
                BYTE
            } else {
                TEXT
            };
            words.put(*id, text.to_string(), kind, 0.0);
        }
        for mut added in added {
            // It is written as it comes out again, which may be another text.
            if added.is_raw {
                added.text = decoded(tokenizer.get("decoder"), added.text);
            }
            words.add(added, true);
        }
        words.scores = Vec::new();
        let mut merges = pairs_in(tokenizer)?;
        if merges.is_empty() {
            merges = self.merges_in_text()?;
        }
        let special = self.special(None)?;

        // How it splits text is found out with the rest of the vocabulary.
        let (family, is_guess) = match self.family {
            Some(family) if is_family(family) => (family.to_string(), false),
            Some(family) => {
                return Err(Error::invalid(format!(
                    "no vocabulary is called {family}, so nobody knows how it would split text"
                )));
            }
            None => {
                let mut rest = Facts::default();
                words.tell("gpt2", "", &mut rest);
                rest.set("tokenizer.ggml.merges", &merges[..]);
                special.tell(&mut rest);
                family_of(&rest, tokenizer, special.around)?
            }
        };
        words.tell("gpt2", &family, facts);
        facts.set("tokenizer.ggml.merges", &merges[..]);
        special.tell(facts);
        // The vocabularies of a family may begin each text with a token. That another one
        // splits text in the same way says nothing about that.
        if is_guess && facts.get("tokenizer.ggml.add_bos_token").is_none() {
            facts.set("tokenizer.ggml.add_bos_token", false);
        }
        Ok(())
    }

    /// The pairs in `merges.txt`, a pair in each line after the first.
    fn merges_in_text(&self) -> Result<Vec<String>> {
        let path = self.folder.join("merges.txt");
        if !path.is_file() {
            return Err(Error::format("the vocabulary has no pairs to join"));
        }
        let text = read_text(&path)?;
        let lines = text
            .lines()
            .enumerate()
            .filter(|(index, line)| *index > 0 || !line.starts_with('#'));
        let pair = |(_, line): (usize, &str)| -> Option<String> {
            let mut parts = line.split_whitespace();
            let (left, right) = (parts.next()?, parts.next()?);
            parts.next().is_none().then(|| format!("{left} {right}"))
        };
        Ok(lines.filter_map(pair).collect())
    }

    fn special(&self, count: Option<usize>) -> Result<Special> {
        let mut purposes = USUAL.to_vec();
        let padding = self.settings.config.number("pad_token_id");
        // Some Hunyuans have the number -1 for a token that they do not have.
        if self.settings.family.kind == Kind::Hunyuan && padding.is_some_and(|id| id < 0.0) {
            purposes.retain(|purpose| *purpose != "pad");
        }
        let mut special = Special::read(self.folder, self.tokenizer, &purposes, count)?;
        // The files of GLMs do not say what these are for.
        let class = self.settings.config.class();
        let named = match (self.settings.family.kind, class) {
            (Kind::Glm4, _) => [
                ("eos", "<|endoftext|>"),
                ("eot", "<|user|>"),
                ("unk", "<|endoftext|>"),
                ("bos", "<|endoftext|>"),
            ],
            (_, Some("SolarOpenForCausalLM")) => [
                ("eos", "<|endoftext|>"),
                ("eot", "<|endoftext|>"),
                ("unk", "<unk>"),
                ("bos", "<|startoftext|>"),
            ],
            (Kind::GlmExperts, _) | (_, Some("Glm4MoeLiteForCausalLM")) => [
                ("bos", "[gMASK]"),
                ("eot", "<|user|>"),
                ("unk", "<|endoftext|>"),
                ("eom", "<|observation|>"),
            ],
            _ => return Ok(special),
        };
        let ids = ids_in(self.tokenizer()?, named.map(|(_, text)| text))?;
        for ((purpose, _), id) in named.into_iter().zip(ids) {
            special.set(purpose, Some(id), count);
        }
        Ok(special)
    }

    fn tell_special(&self, count: Option<usize>, facts: &mut Facts) -> Result<()> {
        self.special(count)?.tell(facts);
        Ok(())
    }

    /// The added tokens in `tokenizer_config.json`.
    fn added_in_config(&self) -> Vec<Added> {
        let Some(Json::Object(list)) = self.config.get("added_tokens_decoder") else {
            return Vec::new();
        };
        let read = |(id, token): &(String, Json)| Added::read(id.parse().ok()?, token);
        list.iter().filter_map(read).collect()
    }

    /// All added tokens. `tokenizer.json` has them, and `tokenizer_config.json` has the
    /// last word on what they are for.
    fn added(&self, tokenizer: &Json, base: &HashMap<&str, usize>) -> Vec<Added> {
        let mut all = added_in(tokenizer);
        for token in self.added_in_config() {
            let known = all.iter().position(|added| added.text == token.text);
            match (known, base.get(&token.text[..])) {
                (Some(at), _) => {
                    let id = all[at].id;
                    all[at] = Added { id, ..token };
                }
                (None, Some(id)) => all.push(Added { id: *id, ..token }),
                (None, None) => all.push(token),
            }
        }
        // What has a purpose is never part of a text, whatever the lists say.
        let named = self.named();
        for text in &named {
            let known = all.iter_mut().find(|added| added.text == *text);
            match (known, base.get(&text[..])) {
                (Some(added), _) => added.is_special = true,
                (None, Some(id)) => all.push(Added {
                    id: *id,
                    text: text.clone(),
                    is_special: true,
                    is_raw: false,
                }),
                (None, None) => {}
            }
        }
        all
    }

    /// The texts of the tokens that have a purpose.
    fn named(&self) -> Vec<String> {
        let text = |token: &Json| -> Option<String> {
            let text = token.as_str().or_else(|| token.get("content")?.as_str());
            text.map(str::to_string)
        };
        let keys = USUAL.map(|purpose| format!("{purpose}_token"));
        let own = keys.iter().filter_map(|key| self.config.get(key));
        let more = self.config.get("additional_special_tokens");
        let more = more.and_then(Json::as_array).unwrap_or_default();
        own.chain(more).filter_map(text).collect()
    }
}

impl Added {
    fn read(id: usize, token: &Json) -> Option<Added> {
        let says = |key: &str| token.get(key).and_then(Json::as_bool);
        let is_special = says("special").unwrap_or(false);
        Some(Added {
            id,
            text: token.get("content")?.as_str()?.to_string(),
            is_special,
            is_raw: !says("normalized").unwrap_or(!is_special),
        })
    }

    /// Whether it stands for something. Some files forget to say so.
    fn is_control(&self) -> bool {
        let text = &self.text[..];
        let between = |start, end| text.starts_with(start) && text.ends_with(end);
        self.is_special
            || matches!(text, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
            || between("<|", "|>")
            || between("<\u{ff5c}", "\u{ff5c}>")
            || between("<unused", ">")
    }
}

impl Vocabulary {
    /// One with `size` tokens that stand for nothing yet.
    fn unused(size: usize) -> Vocabulary {
        Vocabulary {
            texts: (0..size).map(|id| format!("[PAD{id}]")).collect(),
            kinds: vec![UNUSED; size],
            scores: vec![-10000.0; size],
        }
    }

    /// Makes the token `id` what it is, if there is room for it.
    fn put(&mut self, id: usize, text: String, kind: i32, score: f32) {
        if id < self.texts.len() {
            self.texts[id] = text;
            self.kinds[id] = kind;
            self.scores[id] = score;
        }
    }

    /// Puts an added token in its place. With `careful` it is one for control if it
    /// looks like it, and otherwise has its spaces written as such.
    fn add(&mut self, added: Added, careful: bool) {
        let is_control = match careful {
            true => added.is_control(),
            false => added.is_special,
        };
        let text = match careful && !is_control {
            true => added.text.replace(SPACE, " "),
            false => added.text,
        };
        let kind = if is_control { CONTROL } else { ADDED };
        self.put(added.id, text, kind, ADDED_SCORE);
    }

    fn tell(&self, model: &str, family: &str, facts: &mut Facts) {
        facts.set("tokenizer.ggml.model", model);
        facts.set("tokenizer.ggml.pre", family);
        facts.set("tokenizer.ggml.tokens", &self.texts[..]);
        facts.set("tokenizer.ggml.scores", &self.scores[..]);
        facts.set("tokenizer.ggml.token_type", &self.kinds[..]);
    }
}

/// The added tokens in a `tokenizer.json`.
fn added_in(tokenizer: &Json) -> Vec<Added> {
    let list = tokenizer.get("added_tokens").and_then(Json::as_array);
    let read = |token: &Json| Added::read(token.get("id")?.as_usize()?, token);
    list.unwrap_or_default().iter().filter_map(read).collect()
}

/// The words of a `tokenizer.json` with their numbers, and one more than the highest of
/// those.
fn words_in(tokenizer: &Json) -> Result<(usize, HashMap<&str, usize>)> {
    let words = tokenizer.get("model").and_then(|model| model.get("vocab"));
    let Some(Json::Object(words)) = words else {
        return Err(Error::format("tokenizer.json has no vocabulary"));
    };
    let mut all = HashMap::with_capacity(words.len());
    let mut count = 0;
    for (text, id) in words {
        let id = id.as_usize().filter(|id| *id < 1 << 24);
        let id = id.ok_or_else(|| Error::format("tokenizer.json has a word without a number"))?;
        count = count.max(id + 1);
        all.insert(&text[..], id);
    }
    Ok((count, all))
}

/// The pairs that a `tokenizer.json` joins, in their order. Older ones have a space
/// between the two.
fn merges_in(tokenizer: &Json) -> Result<Vec<[&str; 2]>> {
    let merges = tokenizer.get("model").and_then(|model| model.get("merges"));
    let merges = merges.and_then(Json::as_array).unwrap_or_default();
    fn pair(pair: &Json) -> Option<[&str; 2]> {
        match pair {
            Json::String(text) => text.split_once(' ').map(|(left, right)| [left, right]),
            Json::Array(parts) => match &parts[..] {
                [left, right] => Some([left.as_str()?, right.as_str()?]),
                _ => None,
            },
            _ => None,
        }
    }
    let pairs: Option<Vec<[&str; 2]>> = merges.iter().map(pair).collect();
    pairs.ok_or_else(|| Error::format("tokenizer.json has a pair that is none"))
}

/// The same as GGUF files have them: in one text, with a space between the two. A space
/// in one of them is written as another letter.
fn pairs_in(tokenizer: &Json) -> Result<Vec<String>> {
    let merges = merges_in(tokenizer)?.into_iter();
    let merges = merges.map(|pair| pair.map(|part| part.replace(' ', "\u{120}")).join(" "));
    Ok(merges.collect())
}

/// What a single token becomes when its text is written out.
fn decoded(decoder: Option<&Json>, text: String) -> String {
    let Some(decoder) = decoder else {
        return text;
    };
    match decoder.get("type").and_then(Json::as_str) {
        // Letters that stand for bytes, unless one of them does not.
        Some("ByteLevel") => match text.chars().map(byte_of).collect::<Option<Vec<u8>>>() {
            Some(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            None => text,
        },
        Some("Replace") => {
            let pattern = decoder
                .get("pattern")
                .and_then(|by| by.get("String")?.as_str());
            let with = decoder.get("content").and_then(Json::as_str);
            match (pattern, with) {
                (Some(pattern), Some(with)) => text.replace(pattern, with),
                _ => text,
            }
        }
        Some("Sequence") => {
            let steps = decoder.get("decoders").and_then(Json::as_array);
            let steps = steps.unwrap_or_default().iter();
            steps.fold(text, |text, step| decoded(Some(step), text))
        }
        _ => text,
    }
}

/// The byte that a letter of a BPE vocabulary stands for. Those that can be seen stand
/// for themselves, and the others follow after them.
fn byte_of(letter: char) -> Option<u8> {
    let is_seen = |byte: &u8| matches!(byte, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff);
    let code = u32::from(letter);
    match u8::try_from(code) {
        Ok(byte) => Some(byte).filter(is_seen),
        Err(_) => (0..=0xff)
            .filter(|byte| !is_seen(byte))
            .nth(code.checked_sub(256)? as usize),
    }
}

/// How a `tokenizer.json` splits text into words.
struct Splitter {
    /// Its expressions, one after the other. `None` if it does it with something else.
    expressions: Option<Vec<String>>,
    /// Whether letters that are only written differently become the usual ones before.
    is_plain: bool,
    /// Whether a word that is a token is not looked at any further.
    ignores_merges: bool,
}

impl Splitter {
    fn of(tokenizer: &Json) -> Splitter {
        let model = tokenizer.get("model");
        let ignores = model.and_then(|model| model.get("ignore_merges"));
        Splitter {
            expressions: expressions_in(tokenizer.get("pre_tokenizer")),
            is_plain: is_plain(tokenizer.get("normalizer")),
            ignores_merges: ignores.and_then(Json::as_bool).unwrap_or(false),
        }
    }

    /// The tokens of `text`, which are those of `words`, split in this way.
    ///
    /// Vocabularies with the same tokens may split text in different ways. So the ways that
    /// have a name are only tried where the file does it with something else than
    /// expressions, and then it is one list of tokens for each.
    fn readings(&self, words: &mut Tokenizer, text: &str) -> Result<Vec<Vec<u32>>> {
        let text = &self.normal(text)[..];
        if let Some(expressions) = &self.expressions {
            if words.split_by(expressions, self.ignores_merges).is_ok() {
                return Ok(vec![words.encode(text, false, true)]);
            }
        }
        let families = families().map(|family| {
            words.split_like(family)?;
            Ok(words.encode(text, false, true))
        });
        families.collect()
    }

    /// [`checks::TEXT`] as the file changes it before it looks for words. Only a wide
    /// tilde is not in Unicode's plainest form (NFKC) there. EXAONE 3.5 and 4 differ in
    /// nothing else.
    fn normal<'a>(&self, text: &'a str) -> Cow<'a, str> {
        match self.is_plain {
            true => Cow::Owned(text.replace('\u{ff5e}', "~")),
            false => Cow::Borrowed(text),
        }
    }

    /// The way with a name that splits a few difficult texts as this one does.
    fn known(&self) -> Option<&'static str> {
        let expressions = self.expressions.as_ref()?;
        family_that_splits(expressions, self.ignores_merges, &[checks::TEXT, MORE])
    }
}

/// Whether the steps of a `tokenizer.json` before all others make text plain, which is
/// Unicode's normal form KC or KD.
fn is_plain(normalizer: Option<&Json>) -> bool {
    let kind = normalizer.and_then(|step| step.get("type")?.as_str());
    match kind {
        Some("NFKC" | "NFKD") => true,
        Some("Sequence") => {
            let steps = normalizer.and_then(|step| step.get("normalizers")?.as_array());
            steps
                .unwrap_or_default()
                .iter()
                .any(|step| is_plain(Some(step)))
        }
        _ => false,
    }
}

/// The name of the way in which a BPE vocabulary splits text into words, and whether it
/// is a guess. `facts` has the rest of the vocabulary.
fn family_of(facts: &Facts, tokenizer: &Json, around: Option<[bool; 2]>) -> Result<(String, bool)> {
    // llama.cpp's converter knows many vocabularies by the tokens of one text.
    let file = Gguf::from_bytes(facts.header().bytes())?;
    let mut words = Tokenizer::from_gguf(&file)?;
    let splitter = Splitter::of(tokenizer);
    let readings = splitter.readings(&mut words, checks::TEXT)?;
    // The test has the tokens around the text in it. Some vocabularies differ in nothing
    // else, so those that Hugging Face's library puts there are tried first.
    let ends = [words.bos(), words.eos()].map(|id| id.into_iter().collect::<Vec<u32>>());
    let none = Vec::new();
    let (before, after) = match around {
        Some([starts, ends_too]) => (
            if starts { ends[0].clone() } else { Vec::new() },
            if ends_too {
                ends[1].clone()
            } else {
                Vec::new()
            },
        ),
        None => tokens_around(tokenizer),
    };
    for (before, after) in [
        (&before, &after),
        (&none, &none),
        (&ends[0], &none),
        (&none, &ends[1]),
        (&ends[0], &ends[1]),
    ] {
        for tokens in &readings {
            let mut hash = Sha256::new();
            hash.update(format!("{:?}", [&before[..], tokens, after].concat()).as_bytes());
            let hash = hash.finish();
            let mut known = checks::NAMES.iter().rev();
            if let Some((_, name)) = known.find(|(check, _)| hash.starts_with(check)) {
                return Ok((name.to_string(), false));
            }
        }
    }
    // It is a new vocabulary, but the expressions may be those of a known one.
    let known = splitter.known().map(|name| (name.to_string(), true));
    known.ok_or_else(|| {
        Error::unsupported(
            "a vocabulary that splits text into words in a way of its own. If it is one of those \
             that llama.cpp has a name for, --pre NAME says which one",
        )
    })
}

/// The tokens that a `tokenizer.json` puts before and after each text.
fn tokens_around(tokenizer: &Json) -> (Vec<u32>, Vec<u32>) {
    let (mut before, mut after) = (Vec::new(), Vec::new());
    let Some(processor) = tokenizer.get("post_processor") else {
        return (before, after);
    };
    let steps = processor.get("processors").and_then(Json::as_array);
    for step in steps.unwrap_or(std::slice::from_ref(processor)) {
        let mut has_text = false;
        for part in step
            .get("single")
            .and_then(Json::as_array)
            .unwrap_or_default()
        {
            let Some(token) = part.get("SpecialToken").and_then(|token| token.get("id")) else {
                has_text = true;
                continue;
            };
            let ids = token.as_str().and_then(|token| {
                let ids = step.get("special_tokens")?.get(token)?.get("ids")?;
                ids.as_array()
            });
            let ids = ids.unwrap_or_default().iter().filter_map(Json::as_usize);
            let ids = ids.map(|id| id as u32);
            match has_text {
                false => before.extend(ids),
                true => after.extend(ids),
            }
        }
    }
    (before, after)
}

/// The expressions with which a `tokenizer.json` splits text, one after the other.
/// `None` if it does that in another way.
fn expressions_in(splitter: Option<&Json>) -> Option<Vec<String>> {
    // Those of Unicode, and the symbols of ASCII.
    const PUNCTUATION: &str = r"[\p{P}$+<=>^`|~]";
    const OF_GPT2: &str =
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
    let splitter = splitter?;
    let says = |key: &str| splitter.get(key).and_then(Json::as_bool);
    match splitter.get("type")?.as_str()? {
        "Sequence" => {
            let steps = splitter.get("pretokenizers")?.as_array()?;
            let steps: Option<Vec<Vec<String>>> = steps
                .iter()
                .map(|step| expressions_in(Some(step)))
                .collect();
            Some(steps?.concat())
        }
        "Split" => {
            // What does not match is a word as well, or there is none.
            let behavior = splitter.get("behavior")?.as_str()?;
            let is_usual = match says("invert").unwrap_or(false) {
                false => behavior == "Isolated",
                true => behavior == "Removed",
            };
            let pattern = splitter.get("pattern")?.get("Regex")?.as_str()?;
            is_usual.then(|| vec![pattern.to_string()])
        }
        "ByteLevel" => match says("use_regex").unwrap_or(true) {
            true => Some(vec![OF_GPT2.to_string()]),
            false => Some(Vec::new()),
        },
        "Digits" => match says("individual_digits").unwrap_or(false) {
            true => Some(vec![r"\p{N}".to_string()]),
            false => Some(vec![r"\p{N}+".to_string()]),
        },
        "Punctuation" => match splitter.get("behavior").and_then(Json::as_str) {
            Some("Contiguous") => Some(vec![format!("{PUNCTUATION}+")]),
            Some("Isolated") | None => Some(vec![PUNCTUATION.to_string()]),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::testing::Builder;

    /// StableLM 2 has the tokens of DBRX, which splits numbers into three digits at a time.
    /// It splits them into single ones, and its file says so.
    #[test]
    fn the_expressions_of_the_file_go_before_the_known_ones() {
        let mut builder = Builder::new();
        builder
            .string("tokenizer.ggml.model", "gpt2")
            .strings("tokenizer.ggml.tokens", &[b"3", b"33", b"333"])
            .strings("tokenizer.ggml.merges", &[b"3 3", b"33 3"]);
        let file = Gguf::from_bytes(builder.build()).unwrap();
        let mut words = Tokenizer::from_gguf(&file).unwrap();
        let mut read = |splitter: &str| {
            let text = format!(r#"{{"pre_tokenizer": {splitter}}}"#);
            let splitter = Splitter::of(&Json::parse(&text).unwrap());
            splitter.readings(&mut words, "333333").unwrap()
        };
        let by = |expression: &str| {
            format!(
                r#"{{"type": "Split", "pattern": {{"Regex": "{expression}"}}, "behavior": "Isolated"}}"#
            )
        };
        assert_eq!(read(&by(r"\\p{N}{1,3}")), [vec![2, 2]]);
        assert_eq!(read(&by(r"\\p{N}")), [vec![0; 6]]);
        // This one may be any of the known ones.
        let all = read(r#"{"type": "UnicodeScripts"}"#);
        assert!(all.contains(&vec![2, 2]) && all.contains(&vec![0; 6]));
    }
}
