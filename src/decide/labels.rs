//! The codes that stand for the options of a question, and their tokens. The
//! model answers with one of them, so its options are scored by the logits of
//! these tokens after the prompt.

use crate::error::{Error, Result};
use crate::model::QuestionKind;
use crate::tokenizer::Tokenizer;

use super::Question;
use super::family::MOST_OPTIONS;

/// A code, and the tokens that say it. The likeliest of them counts.
#[derive(Clone, Debug, PartialEq)]
pub struct Label {
    pub text: String,
    pub tokens: Vec<u32>,
}

impl Label {
    fn new(text: impl Into<String>, token: u32) -> Label {
        Label {
            text: text.into(),
            tokens: vec![token],
        }
    }
}

/// The token of a text that is a single one.
fn single(tokenizer: &Tokenizer, text: &str) -> Option<u32> {
    match tokenizer.encode(text, false, false)[..] {
        [token] => Some(token),
        _ => None,
    }
}

/// The capital letters, and the pairs of them.
fn capitals() -> impl Iterator<Item = char> + Clone {
    'A'..='Z'
}

fn pairs() -> impl Iterator<Item = String> {
    capitals().flat_map(|first| capitals().map(move |second| format!("{first}{second}")))
}

/// The codes `A` to `Z` and `AA` to `ZZ`, of which those count that are a
/// single token.
pub fn codes(tokenizer: &Tokenizer) -> Vec<Label> {
    let texts = capitals().map(String::from).chain(pairs());
    let known = texts.filter_map(|text| {
        let token = single(tokenizer, &text)?;
        Some(Label::new(text, token))
    });
    known.take(MOST_OPTIONS).collect()
}

/// The letters that OpenJev's options have, each of which must be a token.
pub fn letters(tokenizer: &Tokenizer) -> Result<Vec<Label>> {
    let texts = capitals().chain('a'..='z').map(String::from);
    texts.map(|text| required(tokenizer, text)).collect()
}

/// The labels that a file of H2O Lightning or Nemotron Decision lists.
pub fn listed(tokenizer: &Tokenizer, texts: Vec<String>) -> Result<Vec<Label>> {
    let labels: Vec<Label> = texts
        .into_iter()
        .map(|text| required(tokenizer, text))
        .collect::<Result<_>>()?;
    let twice = |at: usize| {
        labels[..at]
            .iter()
            .any(|other| other.tokens == labels[at].tokens)
    };
    if labels.is_empty() || (0..labels.len()).any(twice) {
        return Err(Error::format(
            "a decision model without a label for each option",
        ));
    }
    Ok(labels)
}

fn required(tokenizer: &Tokenizer, text: String) -> Result<Label> {
    let missing = || Error::format(format!("the decision label {text:?} is not a single token"));
    let token = single(tokenizer, &text).ok_or_else(missing)?;
    Ok(Label::new(text, token))
}

/// The tokens that say each of `values` as a number, with a space before it
/// too. `None` unless all of them are whole and a single token.
pub fn numbers(tokenizer: &Tokenizer, values: impl Iterator<Item = f64>) -> Option<Vec<Vec<u32>>> {
    let tokens = |value: f64| {
        let whole = value.round_ties_even();
        let close = (1e-9 * whole.abs().max(value.abs())).max(1e-6);
        if !((whole - value).abs() <= close && whole.abs() <= 1e15) {
            return None;
        }
        let text = (whole as i64).to_string();
        let token = single(tokenizer, &text)?;
        let spaced = single(tokenizer, &format!(" {text}"));
        let spaced = spaced.filter(|&spaced| spaced != token);
        Some([token].into_iter().chain(spaced).collect())
    };
    values.map(tokens).collect()
}

/// What D1 answers `question` with: yes or no in any spelling, the digit of a
/// level, or the code of an option, which counts with a space before it too.
/// `wide` codes go on with `AA` after `Z`, as they do on LFM3.
pub fn d1(tokenizer: &Tokenizer, question: &Question, wide: bool) -> Result<Vec<Label>> {
    if question.kind != QuestionKind::Choice {
        let labels = question.options.iter().map(|(key, _)| {
            let level = [key.as_str()];
            let texts: &[&str] = match (question.kind, key.as_str()) {
                (QuestionKind::Score, _) => &level,
                (_, "true") => &["yes", "Yes", "YES"],
                _ => &["no", "No", "NO"],
            };
            let mut tokens = Vec::new();
            for token in texts.iter().filter_map(|text| single(tokenizer, text)) {
                if !tokens.contains(&token) {
                    tokens.push(token);
                }
            }
            match tokens.is_empty() {
                true => Err(Error::format(format!("no token says {key}"))),
                false => Ok(Label {
                    text: key.clone(),
                    tokens,
                }),
            }
        });
        return labels.collect();
    }

    let count = question.options.len();
    let is_letter = |key: &str| matches!(key.as_bytes(), [letter] if letter.is_ascii_alphabetic());
    let own = question.options.iter().all(|(key, _)| is_letter(key));
    let letter = |at: usize| char::from(b'A' + at as u8);
    let code = |at: usize| match at {
        // Keys that are letters are their own codes.
        _ if own => question.options[at].0.clone(),
        _ if count <= 26 || wide && at < 26 => letter(at).to_string(),
        _ if wide => format!("{}{}", letter((at - 26) / 26), letter((at - 26) % 26)),
        _ => format!("{at:02}"),
    };
    // A code that is not a token, or that was taken, is replaced by the first
    // of these that is left.
    let others = || {
        let digits = (0..100).map(|number| format!("{number:02}"));
        let numbers = (0..200).map(|number| format!("#{number}"));
        let small = ('a'..='z').map(String::from);
        let single = capitals().map(String::from).chain(digits).chain(small);
        single.chain(numbers).chain(pairs())
    };
    let mut labels: Vec<Label> = Vec::with_capacity(count);
    for at in 0..count {
        let free = |text: String| {
            let token = single(tokenizer, &text)?;
            let taken = labels.iter().any(|label| label.tokens[0] == token);
            (!taken).then(|| Label::new(text, token))
        };
        let label = free(code(at)).or_else(|| others().find_map(free));
        let mut label = label.ok_or_else(|| {
            Error::invalid(format!("there are not enough codes for {count} options"))
        })?;
        let spaced = single(tokenizer, &format!(" {}", label.text));
        label
            .tokens
            .extend(spaced.filter(|spaced| *spaced != label.tokens[0]));
        labels.push(label);
    }
    Ok(labels)
}
