//! Nemotron Decision's prompts. The state and the question are one JSON
//! object, cut in two after the state, and the answer is read at the mask
//! token that ends the prompt.

use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::jinja::Value;
use crate::json::Json;
use crate::model::Prompt;

use super::labels::Label;
use super::marks::mask_token;
use super::request::Question;
use super::{Decider, texts};

/// Characters for private use that the model's own program marks texts with.
/// It takes them out of what a request says.
const MARKS: [char; 2] = ['\u{f0000}', '\u{f0001}'];

/// The tokens that a prompt has once each.
#[derive(Clone, Copy)]
pub struct Ends {
    /// The last one, where the answer is read.
    mask: u32,
    /// The one after the state, if the model has one.
    state: Option<u32>,
}

impl Ends {
    /// Those that `file`, a model of the architecture `arch`, names.
    pub fn of(file: &Gguf, arch: &str) -> Result<Ends> {
        let mask = mask_token(file)?;
        let state = file.get_usize(&format!("{arch}.decision.state_end_token_id"));
        let state = state.map(|token| token as u32);
        if state == Some(mask) {
            return Err(Error::format(
                "one token that ends the state and the prompt",
            ));
        }
        Ok(Ends { mask, state })
    }
}

impl Decider {
    /// The prompt for a question.
    pub(super) fn nemotron_prompt(
        &self,
        ends: Ends,
        state: &Json,
        question: &Question,
        labels: &[Label],
    ) -> Result<Prompt> {
        let options = question.options.iter().zip(labels);
        let options = options.map(|((key, about), label)| {
            Json::object([
                ("code", Json::string(&label.text)),
                ("label", Json::string(key)),
                ("meaning", about.clone()),
            ])
        });
        let asked = Json::object([
            ("question", question.instructions.clone()),
            ("options", Json::Array(options.collect())),
        ]);
        let written = |value: &Json| texts::dumped(value, None, [", ", ": "], false);
        let state = written(&Json::object([("state", state.clone())]))?;
        let asked = written(&asked)?;
        // The object goes on from one to the other.
        let state = &state[..state.len() - 1];
        let asked = format!(", {}", &asked[1..]);
        let mut tokens = Vec::new();
        match ends.state {
            None => self.nemotron_part("full", &format!("{state}{asked}"), &mut tokens)?,
            Some(end) => {
                self.nemotron_part("state", state, &mut tokens)?;
                tokens.push(end);
                self.nemotron_part("question", &asked, &mut tokens)?;
            }
        }
        let count = |token: u32| tokens.iter().filter(|&&other| other == token).count();
        let single = ends.state.is_none_or(|end| count(end) == 1);
        if !single || count(ends.mask) != 1 || tokens.last() != Some(&ends.mask) {
            return Err(Error::format(
                "a decision template whose prompt does not end in one mask token",
            ));
        }
        let most = self.model().config().n_ctx_train;
        if tokens.len() > most {
            return Err(Error::invalid(format!(
                "a prompt of {} tokens for a model that reads {most}",
                tokens.len()
            )));
        }
        Ok(Prompt::from_tokens(tokens))
    }

    /// Adds the tokens of a part of the prompt, which has `content` in it.
    ///
    /// What a request says is split at the names of special tokens as if they
    /// were those, and each name is then text. So the text on both sides has
    /// the tokens that it had in training.
    fn nemotron_part(&self, part: &str, content: &str, tokens: &mut Vec<u32>) -> Result<()> {
        let tokenizer = self.model().tokenizer();
        let text = self.template.render(vec![
            ("decision_part", Value::own(part)),
            (
                "decision_content",
                Value::outside(content.replace(MARKS, "")),
            ),
        ])?;
        for (text, outside) in text.pieces() {
            for token in tokenizer.encode(text, false, true) {
                match outside && (tokenizer.is_control(token) || tokenizer.is_unknown(token)) {
                    true => {
                        let name = String::from_utf8_lossy(tokenizer.token_text(token));
                        tokens.extend(tokenizer.encode(&name, false, false));
                    }
                    false => tokens.push(token),
                }
            }
        }
        Ok(())
    }
}
