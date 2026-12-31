//! Runs the chat templates that model files carry.
//!
//! A chat template is a Jinja program that writes a conversation the way its
//! model was trained to read it. This is an interpreter for the part of
//! Jinja that such templates use, with the settings Hugging Face runs them
//! with: `trim_blocks` and `lstrip_blocks` on, loop controls, and the
//! functions `raise_exception` and `strftime_now`.
//!
//! | File        | Role                                                     |
//! |-------------|----------------------------------------------------------|
//! | `lexer.rs`  | Splits the source into text, tags and what is in them.   |
//! | `parser.rs` | Turns the tokens into a tree.                            |
//! | `value.rs`  | Values, and how Python would print and compare them.     |
//! | `text.rs`   | Strings that remember which part came from outside.      |
//! | `eval.rs`   | Walks the tree and writes the output.                    |
//! | `filters.rs`| Filters, tests, methods and functions.                   |
//! | `speech.rs` | The functions of templates that prepare a text to speak. |
//! | `pattern.rs`| The matching language those functions have.              |
//! | `clock.rs`  | The date and time.                                       |
//!
//! A template is untrusted input, like the rest of a model file. It can do
//! nothing but compute a text, and how much it may compute is limited.

mod clock;
mod eval;
mod filters;
mod lexer;
mod parser;
mod pattern;
mod speech;
#[cfg(test)]
mod tests;
mod text;
mod value;

pub use clock::stop_at as stop_clock_at;
pub use speech::{Lexicon, NoLexicon};
pub use text::Text;
pub use value::{Dump, Value};

use crate::error::{Error, Result};
use parser::{Macro, Node};

/// A parsed template.
#[derive(Debug)]
pub struct Template {
    body: Vec<Node>,
    /// The macros of the template. A definition names one by its number.
    macros: Vec<Macro>,
}

impl Template {
    /// Parses a template.
    pub fn parse(source: &str) -> Result<Template> {
        let wrapped = |message| Error::format(format!("chat template: {message}"));
        let tokens = lexer::lex(source).map_err(wrapped)?;
        let (body, macros) = parser::parse(tokens).map_err(wrapped)?;
        Ok(Template { body, macros })
    }

    /// Runs the template with the given variables.
    pub fn render(&self, variables: Vec<(&str, Value)>) -> Result<Text> {
        eval::render(self, variables, None)
            .map_err(|message| Error::invalid(format!("chat template: {message}")))
    }

    /// Runs a template that prepares a text to speak, a "tts" template of
    /// llama.cpp, with the functions such templates have: patterns, and
    /// the dictionaries and letter-to-sound model of `lexicon`.
    pub fn render_speech(
        &self,
        variables: Vec<(&str, Value)>,
        lexicon: &dyn Lexicon,
    ) -> Result<Text> {
        eval::render(self, variables, Some(lexicon))
            .map_err(|message| Error::invalid(format!("tts template: {message}")))
    }
}

/// Today's date, as `YYYY-MM-DD`.
pub fn today() -> String {
    clock::now("%F")
}
