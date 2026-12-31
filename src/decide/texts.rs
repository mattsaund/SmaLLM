//! The texts of a request as the models were trained to read them. Most
//! templates take JSON and write it themselves. Some families were trained on
//! texts that a Python program made, which are made the same way here.

use crate::error::{Error, Result};
use crate::jinja::{Dump, Value};
use crate::json::Json;
use crate::tokenizer::Tokenizer;

/// Changes every text in `value`, the keys of objects too if `keys` is true.
pub fn change(value: &mut Json, keys: bool, with: &impl Fn(&str) -> Option<String>) {
    let changed = |text: &mut String| {
        if let Some(new) = with(text) {
            *text = new;
        }
    };
    match value {
        Json::String(text) => changed(text),
        Json::Array(items) => items.iter_mut().for_each(|item| change(item, keys, with)),
        Json::Object(members) => {
            for (key, value) in members {
                if keys {
                    changed(key);
                }
                change(value, keys, with);
            }
        }
        _ => {}
    }
}

/// `text` with every `from` in it replaced, or `None` if it has none.
pub fn replaced(text: &str, from: &str, to: &str) -> Option<String> {
    text.contains(from).then(|| text.replace(from, to))
}

/// A value with the members of its objects in the order of their keys.
pub fn sorted(value: &Json) -> Json {
    match value {
        Json::Array(items) => Json::Array(items.iter().map(sorted).collect()),
        Json::Object(members) => {
            let mut members: Vec<(String, Json)> = members
                .iter()
                .map(|(key, value)| (key.clone(), sorted(value)))
                .collect();
            members.sort_by(|a, b| a.0.cmp(&b.0));
            Json::Object(members)
        }
        other => other.clone(),
    }
}

/// Text as it is, and any other value as Python's `json.dumps` writes it: with
/// `indent` spaces for each level if there is an indentation, `between` items
/// and `after_key`. `ascii` says whether other letters are escaped.
pub fn dumped(
    value: &Json,
    indent: Option<usize>,
    [between, after_key]: [&str; 2],
    ascii: bool,
) -> Result<String> {
    if let Json::String(text) = value {
        return Ok(text.clone());
    }
    let dump = Dump {
        indent,
        between: between.to_string(),
        after_key: after_key.to_string(),
        sort: false,
        ascii,
    };
    let text = Value::from_json(value).dump(&dump);
    let text = text.map_err(Error::invalid)?;
    Ok(text.as_str().to_string())
}

/// What Python's `str.strip` takes for a space.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// The names of special tokens that a request must not have as they are.
pub struct Spellings {
    /// The longest first, which is the one that counts where several fit.
    texts: Vec<String>,
    /// The bytes they begin with.
    first: [bool; 256],
}

impl Spellings {
    /// Those of the tokens that `counts` is true for.
    pub fn of(tokenizer: &Tokenizer, counts: impl Fn(u32, &str) -> bool) -> Spellings {
        let tokens = 0..tokenizer.n_tokens() as u32;
        let texts = tokens.filter_map(|token| {
            let text = std::str::from_utf8(tokenizer.token_text(token)).ok()?;
            (!text.is_empty() && counts(token, text)).then(|| text.to_string())
        });
        let mut texts: Vec<String> = texts.collect();
        texts.sort_by_key(|text| std::cmp::Reverse(text.len()));
        let mut first = [false; 256];
        for text in &texts {
            first[usize::from(text.as_bytes()[0])] = true;
        }
        Spellings { texts, first }
    }

    /// `text` with each of them written as `write` writes it, or `None` if it
    /// has none.
    fn rewritten(&self, text: &str, write: impl Fn(&str, &mut String)) -> Option<String> {
        let mut out = String::new();
        // What was copied so far, and the place that is looked at.
        let (mut copied, mut at) = (0, 0);
        while at < text.len() {
            let here = match self.first[usize::from(text.as_bytes()[at])] {
                true => self.texts.iter().find(|name| {
                    let bytes = text.as_bytes();
                    bytes[at..].starts_with(name.as_bytes())
                }),
                false => None,
            };
            let Some(name) = here else {
                at += 1;
                continue;
            };
            out.push_str(&text[copied..at]);
            write(name, &mut out);
            at += name.len();
            copied = at;
        }
        (copied > 0).then(|| out + &text[copied..])
    }

    /// `text` with the angle brackets of these names as JSON escapes, which is
    /// how H2O Lightning reads them.
    pub fn escaped(&self, text: &str) -> Option<String> {
        self.rewritten(text, |name, out| {
            out.push_str(&name.replace('<', "\\u003c").replace('>', "\\u003e"));
        })
    }
}
