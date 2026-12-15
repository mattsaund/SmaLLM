//! The functions of the templates that prepare a text to speak.
//!
//! A speech model's file may carry a "tts" template beside its chat
//! template, which llama.cpp renders before the model speaks
//! (`common_chat_get_tts_prompt` in `common/chat.cpp`). It spells out
//! numbers, finds the sounds of words and writes the prompt. llama.cpp
//! gives those templates four functions, and chat templates none of them
//! (`common/chat-tts-norm.cpp`):
//!
//! | Function                          | What it gives                       |
//! |-----------------------------------|-------------------------------------|
//! | `tts_norm_scan(text, rules)`      | the pieces of the text, and the rule that matched each |
//! | `tts_norm_sub(text, pattern, to)` | the text with every match replaced   |
//! | `tts_dict(name, key)`             | an entry of a dictionary in the model, or none |
//! | `tts_g2p(word)`                   | the sounds of a word, from a letter-to-sound model, or none |
//!
//! The patterns are those of `pattern.rs`. The dictionaries and the
//! letter-to-sound model belong to the model, which gives them through a
//! [`Lexicon`].

use std::cell::RefCell;
use std::rc::Rc;

use super::eval::Outcome;
use super::filters::Args;
use super::pattern::{self, Pattern};
use super::text::Text;
use super::value::Value;
use crate::json::Json;

/// What a template that prepares a text to speak may ask of its model.
pub trait Lexicon {
    /// The JSON document of `key` in the dictionary `name`, or `None` when
    /// the key is not there. An error for a dictionary the model does not
    /// have.
    fn entry(&self, name: &str, key: &str) -> Result<Option<&str>, String>;

    /// The sounds of `word` by the model's letter-to-sound model, phonemes
    /// with spaces between, or `None` without one.
    fn sounds(&self, word: &str) -> Option<String>;
}

/// A lexicon with no dictionaries and no letter-to-sound model.
pub struct NoLexicon;

impl Lexicon for NoLexicon {
    fn entry(&self, name: &str, _key: &str) -> Result<Option<&str>, String> {
        Err(format!("tts_dict: unknown dictionary '{name}'"))
    }

    fn sounds(&self, _word: &str) -> Option<String> {
        None
    }
}

/// The names of the functions.
pub const FUNCTIONS: [&str; 4] = ["tts_norm_scan", "tts_norm_sub", "tts_dict", "tts_g2p"];

/// The most patterns kept compiled. Templates use a few dozen, made anew on
/// every call.
const MOST_PATTERNS: usize = 512;

/// The functions, for one rendering.
pub struct Speech<'a> {
    lexicon: &'a dyn Lexicon,
    /// Patterns compiled already, by their source.
    patterns: RefCell<Vec<(String, Rc<Pattern>)>>,
}

impl<'a> Speech<'a> {
    pub fn new(lexicon: &'a dyn Lexicon) -> Speech<'a> {
        Speech {
            lexicon,
            patterns: RefCell::new(Vec::new()),
        }
    }

    /// Calls the function `name`, one of [`FUNCTIONS`].
    pub fn call(&self, name: &str, args: &Args) -> Outcome<Value> {
        match name {
            "tts_norm_scan" => {
                let [text, rules] = positional(name, args)?;
                let text = string(name, text)?;
                self.scan(text, &rules_of(rules)?)
            }
            "tts_norm_sub" => {
                let [text, pattern, replace] = positional(name, args)?;
                let text = string(name, text)?;
                let pattern = self.pattern(string(name, pattern)?.as_str())?;
                let replace = string(name, replace)?;
                let out = pattern::substitute(text.as_str(), &pattern, replace.as_str())?;
                Ok(Value::Str(Text::like(out, text.has_outside())))
            }
            "tts_dict" => {
                let [dictionary, key] = positional(name, args)?;
                let (dictionary, key) = (string(name, dictionary)?, string(name, key)?);
                match self.lexicon.entry(dictionary.as_str(), key.as_str())? {
                    Some(document) => value_of_json(document),
                    None => Ok(Value::None),
                }
            }
            "tts_g2p" => {
                let [word] = positional(name, args)?;
                let word = string(name, word)?;
                let sounds = self.lexicon.sounds(word.as_str());
                Ok(sounds
                    .filter(|sounds| !sounds.is_empty())
                    .map_or(Value::None, Value::own))
            }
            _ => Err(format!("unknown function '{name}'")),
        }
    }

    /// The pattern of `source`, compiled once.
    fn pattern(&self, source: &str) -> Outcome<Rc<Pattern>> {
        let mut patterns = self.patterns.borrow_mut();
        if let Some((_, pattern)) = patterns.iter().find(|(known, _)| known == source) {
            return Ok(Rc::clone(pattern));
        }
        let pattern = Rc::new(Pattern::new(source)?);
        if patterns.len() >= MOST_PATTERNS {
            patterns.clear();
        }
        patterns.push((source.to_string(), Rc::clone(&pattern)));
        Ok(pattern)
    }

    /// `tts_norm_scan`: a dictionary for each piece of `text`, with the name
    /// of the rule that matched it or none, its text, and the text of each
    /// capture, empty for one that took no part.
    fn scan(&self, text: &Text, rules: &[(String, String)]) -> Outcome<Value> {
        let patterns = rules
            .iter()
            .map(|(_, source)| self.pattern(source))
            .collect::<Outcome<Vec<_>>>()?;
        let patterns: Vec<&Pattern> = patterns.iter().map(|pattern| &**pattern).collect();
        let piece = |start: usize, end: usize| Value::Str(text.slice(start..end));
        let segments = pattern::scan(text.as_str(), &patterns);
        let mut out = Vec::with_capacity(segments.len());
        for segment in segments {
            let rule = match segment.rule {
                Some(rule) => Value::own(rules[rule].0.as_str()),
                None => Value::None,
            };
            let groups = segment.groups.iter().map(|range| match range {
                Some((start, end)) => piece(*start, *end),
                None => Value::own(""),
            });
            out.push(Value::dict(vec![
                ("rule", rule),
                ("text", piece(segment.start, segment.end)),
                ("groups", Value::list(groups.collect())),
            ]));
        }
        Ok(Value::list(out))
    }
}

/// The positional arguments of a call to `name`, which takes exactly `N`.
fn positional<'a, const N: usize>(name: &str, args: &'a Args) -> Outcome<[&'a Value; N]> {
    let given = args.positional.len() + args.named.len();
    match args.positional.iter().collect::<Vec<_>>().try_into() {
        Ok(values) if args.named.is_empty() => Ok(values),
        _ => Err(format!(
            "{name}: expected between {N} and {N} arguments, got {given}"
        )),
    }
}

/// An argument that must be text.
fn string<'a>(name: &str, value: &'a Value) -> Outcome<&'a Text> {
    match value {
        Value::Str(text) => Ok(text),
        other => Err(format!(
            "{name}: expected value of type string, got {}",
            other.kind()
        )),
    }
}

/// The rules of `tts_norm_scan`: one pattern, which is called "match", a
/// dictionary of names and patterns in their order, or a list of pairs.
fn rules_of(rules: &Value) -> Outcome<Vec<(String, String)>> {
    match rules {
        Value::Str(pattern) => Ok(vec![("match".to_string(), pattern.as_str().to_string())]),
        Value::Dict(pairs) => {
            let mut out = Vec::new();
            for (name, pattern) in pairs.borrow().iter() {
                let Value::Str(pattern) = pattern else {
                    return Err("tts_norm_scan: rule pattern must be a string".to_string());
                };
                let name = name.print().as_str().to_string();
                out.push((name, pattern.as_str().to_string()));
            }
            Ok(out)
        }
        Value::List(_) | Value::Tuple(_) => {
            let mut out = Vec::new();
            for rule in rules.items().unwrap_or_default() {
                let pair = match &rule {
                    Value::List(_) | Value::Tuple(_) => rule.items().unwrap_or_default(),
                    _ => Vec::new(),
                };
                let [Value::Str(name), Value::Str(pattern)] = &pair[..] else {
                    return Err(
                        "tts_norm_scan: each rule must be a [name, pattern] pair of strings"
                            .to_string(),
                    );
                };
                out.push((name.as_str().to_string(), pattern.as_str().to_string()));
            }
            Ok(out)
        }
        other => Err(format!(
            "tts_norm_scan: rules must be a string, a dict or a list of [name, pattern] pairs, \
             got {}",
            other.kind()
        )),
    }
}

/// How deep the value of an entry may nest, as llama.cpp's limit.
const MOST_DEPTH: usize = 128;

/// The value of a dictionary's entry, a JSON document. Unlike
/// [`Value::from_json`], a number keeps the kind it was written as: `1.0`
/// is a float and `1` a whole number, as llama.cpp reads them. Its texts are
/// the model's own.
pub fn value_of_json(document: &str) -> Outcome<Value> {
    let mut reader = JsonReader {
        text: document,
        at: 0,
    };
    let value = reader.value(0)?;
    reader.skip_space();
    match reader.at == document.len() {
        true => Ok(value),
        false => Err(reader.error("unexpected data after the document")),
    }
}

/// Reads a JSON document into values. Strings, with their escapes, are
/// read by [`Json`].
struct JsonReader<'a> {
    text: &'a str,
    at: usize,
}

impl JsonReader<'_> {
    fn error(&self, message: &str) -> String {
        format!("tts_dict: parse error at byte {}: {message}", self.at)
    }

    fn skip_space(&mut self) {
        let rest = &self.text[self.at..];
        self.at += rest.len() - rest.trim_start_matches([' ', '\t', '\n', '\r']).len();
    }

    fn eat(&mut self, literal: &str) -> bool {
        let found = self.text[self.at..].starts_with(literal);
        if found {
            self.at += literal.len();
        }
        found
    }

    fn string(&mut self) -> Outcome<String> {
        match Json::parse_prefix(&self.text[self.at..]) {
            Ok((Json::String(text), length)) => {
                self.at += length;
                Ok(text)
            }
            _ => Err(self.error("expected a string")),
        }
    }

    fn value(&mut self, depth: usize) -> Outcome<Value> {
        self.skip_space();
        let first = self.text.as_bytes().get(self.at).copied();
        if matches!(first, Some(b'[' | b'{')) && depth >= MOST_DEPTH {
            return Err(format!(
                "tts_dict: JSON is nested more than {MOST_DEPTH} levels deep"
            ));
        }
        match first {
            Some(b'{') => {
                self.at += 1;
                let mut pairs = Vec::new();
                self.skip_space();
                if self.eat("}") {
                    return Ok(Value::from_dict(pairs));
                }
                loop {
                    self.skip_space();
                    let key = Value::own(self.string()?);
                    self.skip_space();
                    if !self.eat(":") {
                        return Err(self.error("expected ':'"));
                    }
                    let value = self.value(depth + 1)?;
                    super::eval::insert(&mut pairs, key, value);
                    self.skip_space();
                    if self.eat("}") {
                        return Ok(Value::from_dict(pairs));
                    }
                    if !self.eat(",") {
                        return Err(self.error("expected ',' or '}'"));
                    }
                }
            }
            Some(b'[') => {
                self.at += 1;
                let mut items = Vec::new();
                self.skip_space();
                if self.eat("]") {
                    return Ok(Value::list(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    self.skip_space();
                    if self.eat("]") {
                        return Ok(Value::list(items));
                    }
                    if !self.eat(",") {
                        return Err(self.error("expected ',' or ']'"));
                    }
                }
            }
            Some(b'"') => Ok(Value::own(self.string()?)),
            Some(b't') if self.eat("true") => Ok(Value::Bool(true)),
            Some(b'f') if self.eat("false") => Ok(Value::Bool(false)),
            Some(b'n') if self.eat("null") => Ok(Value::None),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(self.error("expected a value")),
        }
    }

    /// A number: whole when it has no fraction and no exponent and fits,
    /// as nlohmann's JSON reads it, a float otherwise.
    fn number(&mut self) -> Outcome<Value> {
        let rest = &self.text[self.at..];
        let length = rest
            .find(|c: char| !matches!(c, '-' | '+' | '.' | 'e' | 'E' | '0'..='9'))
            .unwrap_or(rest.len());
        let digits = &rest[..length];
        self.at += length;
        if !digits.contains(['.', 'e', 'E']) {
            if let Ok(whole) = digits.parse::<i64>() {
                return Ok(Value::Int(whole));
            }
            // Above the signed range, nlohmann keeps it unsigned, and
            // llama.cpp takes its bits as signed.
            if let Ok(whole) = digits.parse::<u64>() {
                return Ok(Value::Int(whole as i64));
            }
        }
        match digits.parse::<f64>() {
            Ok(number) => Ok(Value::Float(number)),
            Err(_) => Err(self.error("malformed number")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_keep_their_kind() {
        let printed = |document: &str| {
            value_of_json(document)
                .unwrap()
                .print()
                .as_str()
                .to_string()
        };
        assert_eq!(printed("1"), "1");
        assert_eq!(printed("1.0"), "1.0");
        assert_eq!(printed("-2.5e3"), "-2500.0");
        assert_eq!(printed("{\"a\":1.5,\"b\":-2}"), "{'a': 1.5, 'b': -2}");
        assert_eq!(printed("[1,2,null]"), "[1, 2, None]");
        assert_eq!(printed("\"h\\u00e9\""), "hé");
        assert!(matches!(
            value_of_json("123456789012345678901234567890").unwrap(),
            Value::Float(_)
        ));
        let deep = "[".repeat(200) + &"]".repeat(200);
        assert!(value_of_json(&deep).unwrap_err().contains("levels deep"));
        assert!(value_of_json("{not json").is_err());
        assert!(value_of_json("1 2").is_err());
    }
}
