//! H2O Lightning's inputs. Its template takes texts alone, which are made the
//! way the program that it was published with makes them.

use crate::error::Result;
use crate::json::Json;
use crate::model::QuestionKind;

use super::labels::Label;
use super::request::Question;
use super::{Decider, answer, texts};

/// Tokens of a state that are read. A longer one loses its middle.
const STATE: usize = 32_000;

impl Decider {
    /// The state of a request as the template is given it.
    pub(super) fn h2o_state(&self, state: &Json) -> Result<Json> {
        let mut text = texts::dumped(state, None, [",", ":"], false)?;
        // No text has more tokens than bytes.
        if text.len() > STATE {
            let tokenizer = self.model().tokenizer();
            let tokens = tokenizer.encode(&text, false, true);
            if tokens.len() > STATE {
                let half = STATE / 2;
                let start = tokenizer.decode(&tokens[..half], true);
                let end = tokenizer.decode(&tokens[tokens.len() - half..], true);
                text = format!("{start}\n...\n{end}");
            }
        }
        Ok(Json::String(self.spelled(text)))
    }

    /// `text` with the names of special tokens in the spelling that the model
    /// reads.
    fn spelled(&self, text: String) -> String {
        let spellings = self.spellings.as_ref();
        let other = spellings.and_then(|spellings| spellings.escaped(&text));
        other.unwrap_or(text)
    }

    /// What the template is told of a question.
    pub(super) fn h2o_inputs(
        &self,
        state: &Json,
        question: &Question,
        labels: &[Label],
    ) -> Result<Vec<(String, Json)>> {
        let instructions = texts::dumped(&question.instructions, Some(1), [",", ": "], true)?;
        let instructions = instructions.trim_start_matches(texts::is_space).to_string();
        let mut options = Vec::with_capacity(labels.len());
        for (place, (key, about)) in question.options.iter().enumerate() {
            let key = self.spelled(key.clone());
            let mut about = match about {
                Json::Null if question.kind == QuestionKind::Score => Some("null".to_string()),
                Json::Null => None,
                about => Some(self.spelled(texts::dumped(about, None, [", ", ": "], false)?)),
            };
            // The text that ends the prompt loses the spaces at its end. A
            // space stays of one that is nothing else.
            if place + 1 == question.options.len() {
                let last = match (&about, question.kind) {
                    (None, QuestionKind::Choice) => Some(&key),
                    (about, _) => about.as_ref(),
                };
                let short = last.map(|text| (text.trim_end_matches(texts::is_space), text));
                about = match short {
                    Some((short, text)) if short.len() < text.len() => Some(match short {
                        "" => " ".to_string(),
                        short => short.to_string(),
                    }),
                    _ => about,
                };
            }
            options.push(Json::object([
                ("label", Json::string(&labels[place].text)),
                ("key", Json::String(key)),
                ("description", about.map_or(Json::Null, Json::String)),
            ]));
        }
        let own = [
            ("type", Json::string(answer::name(question.kind))),
            ("state", state.clone()),
            ("instructions", Json::String(self.spelled(instructions))),
            ("options", Json::Array(options)),
        ];
        Ok(own.map(|(name, value)| (name.to_string(), value)).to_vec())
    }
}
