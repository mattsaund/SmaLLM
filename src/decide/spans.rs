//! The prompts of Clef and Decision 2, whose heads read the texts of the
//! questions and of their options. The template puts marks between the pieces
//! of the prompt, which say what a piece is.

use crate::error::{Error, Result};
use crate::jinja::{Text, Value};
use crate::json::Json;
use crate::media::Attachment;
use crate::model::{Asked, Prompt};

use super::request::Question;
use super::texts::{change, replaced, sorted};
use super::{Decider, answer, check_media};

/// What separates the pieces of a prompt, and what marks one as the text of a
/// question or of an option. The input has none of these.
const MARKER: &str = "<<clef:";
const SEPARATOR: &str = "<<clef:sep>>";
const MARK_QUESTION: &str = "<<clef:question>>";
const MARK_OPTION: &str = "<<clef:option>>";

/// A value as the template is given it: its members in order, and without
/// anything that looks like a mark.
pub fn prepared(value: &Json) -> Json {
    let mut value = sorted(value);
    change(&mut value, false, &|text| replaced(text, MARKER, "<<clef "));
    value
}

/// The pieces of what a template wrote, between its `separator`s.
pub fn pieces(written: &Text, separator: &str) -> Vec<Text> {
    let mut start = 0;
    let pieces = written.as_str().split(separator).map(|piece| {
        let own = start..start + piece.len();
        start = own.end + separator.len();
        written.slice(own)
    });
    pieces.collect()
}

impl Decider {
    /// The prompt with these questions, and where they are in it.
    pub(super) fn prompt(
        &self,
        state: &Json,
        questions: &[Question],
        attachments: &[Attachment],
    ) -> Result<(Prompt, Vec<Asked>)> {
        let joint = self.family.is_joint();
        let list = questions.iter().map(|question| {
            let options = question.options.iter().map(|(key, about)| {
                Json::object([
                    ("description", prepared(about)),
                    ("key", prepared(&Json::string(key))),
                ])
            });
            Value::from_json(&Json::object([
                ("id", prepared(&Json::string(&question.id))),
                ("instructions", prepared(&question.instructions)),
                ("options", Json::Array(options.collect())),
                ("type", Json::string(answer::name(question.kind))),
            ]))
        });
        // The template puts the marker of every file where its rows go.
        let markers = attachments.iter().map(|own| Value::own(own.marker()));
        let written = self.template.render(vec![
            ("state", Value::from_json(state)),
            ("questions", Value::list(list.collect())),
            ("images", Value::list(markers.collect())),
            ("sep", Value::own(SEPARATOR)),
            ("mark_question", Value::own(MARK_QUESTION)),
            ("mark_option", Value::own(MARK_OPTION)),
        ])?;

        // The models were trained on pieces that were tokenized one by one.
        let layout = || Error::format("the decision template does not write every question");
        let mut prompt = Prompt::default();
        let ask = |question: &Question, text| Asked {
            kind: question.kind,
            text,
            options: Vec::new(),
        };
        // Options come before their question in Decision 2's prompts, which
        // have one.
        let mut asked: Vec<Asked> = Vec::new();
        if !joint {
            asked.extend(questions.first().map(|question| ask(question, 0..0)));
        }
        for piece in pieces(&written, SEPARATOR) {
            let text = piece.as_str();
            let mark = [MARK_QUESTION, MARK_OPTION]
                .into_iter()
                .find(|mark| text.starts_with(mark));
            let piece = piece.slice(mark.map_or(0, str::len)..text.len());
            let first = prompt.len();
            prompt.append(&self.encode(&piece, attachments));
            let span = first..prompt.len();
            match mark {
                Some(MARK_QUESTION) if joint => {
                    let question = questions.get(asked.len()).ok_or_else(layout)?;
                    asked.push(ask(question, span));
                }
                Some(MARK_QUESTION) => asked.last_mut().ok_or_else(layout)?.text = span,
                Some(_) => asked.last_mut().ok_or_else(layout)?.options.push(span),
                None => {}
            }
        }
        let counts = asked.iter().map(|asked| asked.options.len());
        if !counts.eq(questions.iter().map(|question| question.options.len())) {
            return Err(layout());
        }
        check_media(&prompt, attachments)?;
        Ok((prompt, asked))
    }
}
