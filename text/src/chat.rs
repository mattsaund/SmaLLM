//! Formats a conversation the way a model was trained to read it.
//!
//! Model files describe their chat format as a Jinja program. A [`Format`]
//! runs the model's own program, or one of the formats built in, which are
//! written out by hand for models without one that works.
//!
//! Rendering keeps the markup apart from what people, tools and documents
//! said, so that control tokens are only ever read from the markup. See
//! [`Part`].
//!
//! | File         | Role                                                |
//! |--------------|-----------------------------------------------------|
//! | `builtin.rs` | The formats built in.                               |
//! | `own.rs`     | The template of the model file.                     |
//! | `tools.rs`   | Tool calls: how a model writes them, and reads them.|

mod builtin;
mod own;
pub mod thoughts;
pub mod tools;

use std::sync::Arc;

pub use builtin::Template;
use own::OwnTemplate;
pub use thoughts::Marks;

use crate::error::Result;
use crate::json::Json;

/// What a format has to know of a model's vocabulary.
pub trait Vocabulary {
    /// The texts of the tokens that begin and end a text.
    fn bos_text(&self) -> String;
    fn eos_text(&self) -> String;

    /// Whether the tokenizer starts a prompt with the first by itself.
    fn adds_bos(&self) -> bool;

    /// Whether there is a token with exactly this text.
    fn has(&self, text: &str) -> bool;
}

/// Who wrote a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    /// The result of a tool the assistant called.
    Tool,
}

impl Role {
    /// Parses the role names used by chat APIs.
    pub fn from_name(name: &str) -> Option<Role> {
        match name {
            "system" | "developer" => Some(Role::System),
            "user" => Some(Role::User),
            "assistant" => Some(Role::Assistant),
            "tool" | "function" => Some(Role::Tool),
            _ => None,
        }
    }

    /// The lowercase name of the role.
    pub fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// One turn of a conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// What the assistant thought before its answer, for templates that
    /// show it to the model again.
    pub reasoning: String,
    /// The tools that the assistant called.
    pub tool_calls: Vec<ToolCall>,
    /// For the result of a tool: the call it answers, and the tool's name.
    pub tool_call_id: String,
    pub name: String,
}

/// A call of a tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// The arguments, as the text of a JSON object.
    pub arguments: String,
}

impl Message {
    /// A message with the given role and text.
    pub fn new(role: Role, content: impl Into<String>) -> Message {
        Message {
            role,
            content: content.into(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            tool_call_id: String::new(),
            name: String::new(),
        }
    }
}

/// A piece of a rendered prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub text: String,
    /// True for the format's own markup, false for message content.
    pub markup: bool,
}

/// Whether a reasoning model thinks before it answers, for the models whose
/// prompt can choose. The default leaves it to the model's own template:
/// Qwen3 and LFM3 think unless told not to, Gemma 4 does not unless told
/// to, and Inkling 2 thinks at its high effort.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Thinking {
    /// As the model's template does when nothing is chosen.
    #[default]
    Default,
    /// Think before answering.
    On,
    /// Answer without thinking. gpt-oss cannot, and thinks at its low
    /// level instead.
    Off,
    /// Levels of reasoning, for the models that have some, such as gpt-oss,
    /// Inkling 2 and Muse. The last is the most that a model knows. Other
    /// models take each as [`On`](Thinking::On).
    Low,
    Medium,
    High,
    Max,
}

impl Thinking {
    /// Every choice, for listings.
    pub const ALL: [Thinking; 7] = [
        Thinking::Default,
        Thinking::On,
        Thinking::Off,
        Thinking::Low,
        Thinking::Medium,
        Thinking::High,
        Thinking::Max,
    ];

    /// The name of the choice, as the command line and settings write it.
    pub fn name(self) -> &'static str {
        match self {
            Thinking::Default => "auto",
            Thinking::On => "on",
            Thinking::Off => "off",
            Thinking::Low => "low",
            Thinking::Medium => "medium",
            Thinking::High => "high",
            Thinking::Max => "max",
        }
    }

    /// Looks up a choice by [`name`](Self::name).
    pub fn from_name(name: &str) -> Option<Thinking> {
        Thinking::ALL
            .into_iter()
            .find(|thinking| thinking.name() == name)
    }

    /// True for the choices that ask for reasoning.
    fn asks_for_it(self) -> bool {
        !matches!(self, Thinking::Default | Thinking::Off)
    }

    /// gpt-oss's level for this choice. It always reasons, so off is low.
    fn harmony_level(self) -> &'static str {
        match self {
            Thinking::Off | Thinking::Low => "low",
            Thinking::High | Thinking::Max => "high",
            Thinking::Default | Thinking::On | Thinking::Medium => "medium",
        }
    }

    /// Inkling 2's thinking effort for this choice, from 0 to 0.99, as its
    /// template prints it. The levels are the template's own. Its default is
    /// high, so on is high too.
    fn inkling_effort(self) -> &'static str {
        match self {
            Thinking::Off => "0",
            Thinking::Low => "0.2",
            Thinking::Medium => "0.7",
            Thinking::Default | Thinking::On | Thinking::High => "0.9",
            Thinking::Max => "0.99",
        }
    }
}

/// How a conversation is written for a model, with the choices that go with
/// it: whether to think, which tools there are, and variables for the
/// model's own template.
///
/// A [`Template`] converts into a format that uses it and leaves the rest
/// to the model.
#[derive(Clone, Debug)]
pub struct Format {
    kind: Kind,
    pub thinking: Thinking,
    /// The tools the model may call, as OpenAI's API describes them.
    pub tools: Arc<Vec<Json>>,
    /// Further variables for the model's own template.
    pub variables: Vec<(String, Json)>,
}

#[derive(Clone, Debug)]
enum Kind {
    BuiltIn {
        template: Template,
        /// What the model's own template writes after the assistant's
        /// opening when thinking is off. `None` when it has no such switch.
        no_thinking: Option<&'static str>,
    },
    Own(Arc<OwnTemplate>),
}

impl From<Template> for Format {
    fn from(template: Template) -> Format {
        Format::built_in(template, None)
    }
}

impl Format {
    /// The format of a model whose chat template is `source`: that template
    /// if it runs, or else the built-in format it is recognized as. `None` if
    /// there is none.
    pub fn of_template(source: &str, vocabulary: &dyn Vocabulary) -> Option<Format> {
        match Format::own(source, vocabulary) {
            Ok(format) => Some(format),
            Err(_) => Some(Format::built_in(Template::detect(source)?, Some(source))),
        }
    }

    /// The format that the Jinja template `source` describes. A template
    /// that does not parse, or cannot write a plain question, is an error.
    pub fn own(source: &str, vocabulary: &dyn Vocabulary) -> Result<Format> {
        let template = OwnTemplate::new(source, vocabulary)?;
        Ok(Format::of(Kind::Own(Arc::new(template))))
    }

    /// A built-in format. `source` is the model's own template, if it has
    /// one, which tells how the model turns its thinking off.
    pub fn built_in(template: Template, source: Option<&str>) -> Format {
        Format::of(Kind::BuiltIn {
            template,
            no_thinking: source.and_then(builtin::empty_thought),
        })
    }

    fn of(kind: Kind) -> Format {
        Format {
            kind,
            thinking: Thinking::Default,
            tools: Arc::default(),
            variables: Vec::new(),
        }
    }

    /// The same format, with a choice about thinking.
    pub fn with_thinking(mut self, thinking: Thinking) -> Format {
        self.thinking = thinking;
        self
    }

    /// The name of the format, for people.
    pub fn name(&self) -> &'static str {
        match &self.kind {
            Kind::BuiltIn { template, .. } => template.name(),
            Kind::Own(_) => "the model's own",
        }
    }

    /// True when the choice about thinking can change this model's prompt.
    pub fn can_switch_thinking(&self) -> bool {
        match &self.kind {
            Kind::BuiltIn {
                template,
                no_thinking,
            } => {
                no_thinking.is_some()
                    || matches!(
                        template,
                        Template::Harmony | Template::Gemma4 | Template::Inkling
                    )
            }
            Kind::Own(own) => own.can_switch_thinking(),
        }
    }

    /// The marks around what the model thinks, as its own template writes them.
    pub fn marks(&self) -> Option<Arc<Marks>> {
        match &self.kind {
            Kind::BuiltIn { .. } => None,
            Kind::Own(own) => own.marks(),
        }
    }

    /// How the model writes tool calls.
    pub fn tool_syntax(&self) -> tools::Syntax {
        match &self.kind {
            Kind::BuiltIn { .. } => tools::Syntax::generic(),
            Kind::Own(own) => own.tool_syntax(),
        }
    }

    /// Writes a conversation. `add_assistant` ends it with the opening of an
    /// assistant turn, which is what makes the model answer. `eos` is the
    /// text of the model's end-of-text token, used by built-in formats that
    /// close turns with it.
    ///
    /// The result alternates markup and content. Pass it to the engine's
    /// `Tokenizer::encode_parts` with the `markup` flag, so control tokens
    /// are read from markup only.
    pub fn render(
        &self,
        messages: &[Message],
        add_assistant: bool,
        eos: &str,
    ) -> Result<Vec<Part>> {
        match &self.kind {
            Kind::BuiltIn {
                template,
                no_thinking,
            } => {
                let messages = tools::in_plain_words(messages, &self.tools);
                let mut parts = template.render_with(&messages, add_assistant, eos, self.thinking);
                let block = no_thinking
                    .filter(|_| add_assistant && self.thinking == Thinking::Off)
                    .unwrap_or_default();
                match parts.last_mut() {
                    Some(last) if last.markup => last.text.push_str(block),
                    _ if block.is_empty() => {}
                    _ => parts.push(Part {
                        text: block.to_string(),
                        markup: true,
                    }),
                }
                Ok(parts)
            }
            Kind::Own(own) => own.render(
                messages,
                add_assistant,
                self.thinking,
                &self.tools,
                &self.variables,
            ),
        }
    }
}
