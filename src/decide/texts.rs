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

/// A value as Kev reads it: lines of text, with the keys of objects as labels
/// and a dash before the items of lists.
pub fn outline(value: &Json) -> String {
    fn at(value: &Json, indent: usize) -> String {
        let pad = " ".repeat(2 * indent);
        match value {
            Json::Null => String::new(),
            Json::String(text) => text.clone(),
            Json::Array(items) => {
                let items = items.iter().map(|item| {
                    let text = at(item, indent + 1);
                    format!(
                        "{pad}- {}",
                        text.trim_start_matches([' ', '\t', '\n', '\r'])
                    )
                });
                items.collect::<Vec<_>>().join("\n")
            }
            Json::Object(members) => {
                let members = members.iter().map(|(key, item)| match item {
                    Json::Array(_) | Json::Object(_) => {
                        format!("{pad}{key}:\n{}", at(item, indent + 1))
                    }
                    _ => format!("{pad}{key}: {}", at(item, 0)),
                });
                members.collect::<Vec<_>>().join("\n")
            }
            other => Value::from_json(other).print().as_str().to_string(),
        }
    }
    at(value, 0)
}

/// `text` with the bars of what looks like a special token, as in `<|end|>`,
/// broken in two. Models were trained with these in the place of the names of
/// their tokens. `None` if there are none.
pub fn broken_bars(text: &str) -> Option<String> {
    let mut out = String::new();
    let mut found = false;
    let mut rest = text;
    while let Some(at) = rest.find("<|") {
        let name = &rest[at + 2..];
        let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        let length = name.find(|c| !word(c)).unwrap_or(name.len());
        if length > 0 && name[length..].starts_with("|>") {
            out.push_str(&rest[..at]);
            out.push_str(&format!("<\u{a6}{}\u{a6}>", &name[..length]));
            rest = &name[length + 2..];
            found = true;
        } else {
            out.push_str(&rest[..at + 1]);
            rest = &rest[at + 1..];
        }
    }
    found.then(|| out + rest)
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

    /// `text` with a space of no width after the first letter of these names,
    /// which is how D1 on LFM3 reads them. A name that this makes is broken as
    /// well.
    pub fn broken(&self, text: &str) -> Option<String> {
        let mut now = None;
        loop {
            let text = now.as_deref().unwrap_or(text);
            let next = self.rewritten(text, |name, out| {
                let first = name.chars().next().map_or(0, char::len_utf8);
                out.push_str(&name[..first]);
                out.push('\u{200b}');
                out.push_str(&name[first..]);
            });
            match next {
                Some(next) => now = Some(next),
                None => return now,
            }
        }
    }
}
