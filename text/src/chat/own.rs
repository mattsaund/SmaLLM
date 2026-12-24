//! The chat template of a model file.
//!
//! Templates differ in what they can write. Some know no system messages,
//! some no tools, and some want the arguments of a tool call as an object
//! and others as text. What a template can do is found out when it is
//! loaded, by having it write a few short conversations and looking for the
//! texts in them. What it cannot do is put another way.

use super::tools::{self, Syntax};
use super::{Message, Part, Role, Thinking, ToolCall, Vocabulary};
use crate::error::{Error, Result};
use crate::jinja::{self, Value};
use crate::json::Json;

/// A model's template, and what it can do.
#[derive(Debug)]
pub struct OwnTemplate {
    template: jinja::Template,
    bos: String,
    eos: String,
    /// The tokenizer starts prompts with the beginning-of-text token.
    adds_bos: bool,
    abilities: Abilities,
    syntax: Syntax,
    /// How the template's source says it switches thinking.
    switches: Switches,
}

/// What a template can write.
#[derive(Clone, Copy, Debug)]
struct Abilities {
    /// System messages: one at the start, several there, and others later.
    system: bool,
    systems: bool,
    later_system: bool,
    /// Two messages of the user in a row.
    repeats: bool,
    /// Answers only with what was thought before them, even if it was nothing.
    needs_reasoning: bool,
    /// The tools there are.
    tools: bool,
    /// Tool calls.
    calls: bool,
    /// The results of tool calls.
    results: bool,
    /// The arguments of a call as an object, rather than as text.
    object_arguments: bool,
    /// An object without a value too. Where it is not, it goes as text.
    empty_arguments: bool,
    /// Content as a list of parts, rather than as text.
    parts: bool,
    /// System messages made of the model's own marks, which say how to write a
    /// sound down: `<|clean|><|de|>` (Cohere Transcribe).
    marks: bool,
}

/// The variables a template reads to decide how much to think.
#[derive(Clone, Copy, Debug)]
struct Switches {
    on_off: bool,
    effort: bool,
    /// The word for the most effort.
    most: &'static str,
    /// Reasoning before a tool call is in a field of its own (gpt-oss).
    thinking_field: bool,
    /// The model always thinks, and less at a low effort (gpt-oss, K2 Horizon,
    /// Muse Glimmer).
    always: bool,
    /// The markers of Inkling.
    inkling: bool,
}

/// What to render besides the messages.
struct Choices<'a> {
    add_assistant: bool,
    thinking: Thinking,
    tools: &'a [Json],
    variables: &'a [(String, Json)],
}

impl OwnTemplate {
    /// Parses a template, and finds out what it can do.
    pub fn new(source: &str, vocabulary: &dyn Vocabulary) -> Result<OwnTemplate> {
        let has = |text: &str| source.contains(text);
        let quotes = |word: &str| has(&format!("'{word}'")) || has(&format!("\"{word}\""));
        let mut own = OwnTemplate {
            template: jinja::Template::parse(source)?,
            bos: vocabulary.bos_text(),
            eos: vocabulary.eos_text(),
            adds_bos: vocabulary.adds_bos(),
            abilities: Abilities {
                system: true,
                systems: true,
                later_system: true,
                repeats: true,
                needs_reasoning: false,
                tools: true,
                calls: true,
                results: true,
                object_arguments: true,
                empty_arguments: true,
                parts: false,
                marks: has("<|startofcontext|><|startoftranscript|>"),
            },
            syntax: Syntax::generic(),
            switches: Switches {
                on_off: ["enable_thinking", "thinking", "disable_reasoning"]
                    .into_iter()
                    .any(has),
                effort: has("reasoning_effort") || has("reasoning_strength"),
                most: match (quotes("max"), quotes("xhigh")) {
                    (true, _) => "max",
                    (false, true) => "xhigh",
                    _ => "high",
                },
                thinking_field: has("message.thinking") || has("message['thinking']"),
                always: has("<|channel|>")
                    || (has("ifm|think_faster") && !has("enable_thinking"))
                    || (has("to=self") && !has("disable_reasoning")),
                inkling: has("<|content_thinking|>"),
            },
        };
        own.explore(vocabulary)?;
        Ok(own)
    }

    /// Finds out what the template can write.
    fn explore(&mut self, vocabulary: &dyn Vocabulary) -> Result<()> {
        // A plain question has to come out, one way or the other.
        let question = [Message::new(Role::User, "probe question")];
        let shows = |text: Result<String>, needle: &str| {
            text.as_ref().is_ok_and(|text| text.contains(needle))
        };
        let mut plain = self.probe(&question, &[]);
        if !shows_ref(&plain, "probe question") {
            self.abilities.parts = true;
            plain = self.probe(&question, &[]);
            if !shows_ref(&plain, "probe question") {
                return Err(plain.err().unwrap_or_else(|| {
                    Error::format("chat template: it does not write what the user says")
                }));
            }
        }
        let [asked] = &question;
        let system = Message::new(Role::System, "probe system");
        let shows_all = |own: &OwnTemplate, talk: &[&Message]| {
            let talk: Vec<Message> = talk.iter().map(|&message| message.clone()).collect();
            let text = own.probe(&talk, &[]);
            talk.iter().all(|said| shows_ref(&text, &said.content))
        };
        self.abilities.system = shows_all(self, &[&system, asked]);
        let answer = Message::new(Role::Assistant, "probe answer");
        if !shows_all(self, &[asked, &answer]) {
            self.abilities.needs_reasoning = true;
            self.abilities.needs_reasoning = shows_all(self, &[asked, &answer]);
        }
        // More of them, which templates may refuse or leave out. Where turns
        // have to alternate, one may pass in the place of an answer alone.
        let other = Message::new(Role::System, "probe other");
        let more = Message::new(Role::User, "probe more");
        self.abilities.systems = shows_all(self, &[&system, &other, asked]);
        self.abilities.later_system = shows_all(self, &[&system, asked, &other])
            && shows_all(self, &[&system, asked, &answer, &other, &more]);
        self.abilities.repeats = shows_all(self, &[asked, &more]);

        let tool = tools::probe_tool();
        let tools = std::slice::from_ref(&tool);
        self.abilities.tools = shows(self.probe(&question, tools), tools::PROBE_NAME);
        // A call with its result, with arguments as an object or as text.
        let talk = |calls: usize| {
            let mut answer = Message::new(Role::Assistant, "");
            answer.tool_calls = (0..calls).map(tools::probe_call).collect();
            let mut talk = vec![question[0].clone(), answer];
            for call in &talk[1].tool_calls.clone() {
                let mut result = Message::new(Role::Tool, "probe result");
                result.tool_call_id = call.id.clone();
                result.name = call.name.clone();
                talk.push(result);
            }
            talk
        };
        let good = |text: &Result<String>| {
            text.as_ref().is_ok_and(|text| {
                // Escaped text means an object that was written as a text.
                text.contains(tools::PROBE_NAME)
                    && text.contains(tools::PROBE_TEXT)
                    && text.contains("probe result")
                    && !text.contains("\\\"")
                    && !text.contains(&format!("'{}': '", tools::PROBE_KEYS[0]))
            })
        };
        let mut written = self.probe(&talk(1), tools);
        if !good(&written) {
            self.abilities.object_arguments = false;
            written = self.probe(&talk(1), tools);
        }
        self.abilities.calls = good(&written);
        if self.abilities.calls && self.abilities.object_arguments {
            // A tool without parameters is called with `{}`, which counts as
            // nothing in a condition. A template that asks for arguments that
            // way refuses such a call or leaves it out (Apertus 1.5).
            let mut bare = talk(1);
            bare[1].tool_calls[0].arguments = "{}".to_string();
            let names = |text: Result<String>| {
                text.map_or(0, |text| text.matches(tools::PROBE_NAME).count())
            };
            let all = names(written);
            if names(self.probe(&bare, tools)) < all {
                self.abilities.empty_arguments = false;
                self.abilities.empty_arguments = names(self.probe(&bare, tools)) < all;
            }
        }
        if !self.abilities.calls {
            // Calls can still be written as what the model said.
            self.syntax = Syntax::of_vocabulary(vocabulary);
            let written = self.probe(&talk(1), tools);
            self.abilities.results = shows(written, "probe result");
        }
        if self.abilities.tools && self.abilities.calls {
            // How calls are written shows next to a plain answer.
            let plain = [
                question[0].clone(),
                Message::new(Role::Assistant, "probe answer"),
            ];
            let one = self.probe(&talk(1)[..2], tools);
            let two = self.probe(&talk(2)[..3], tools);
            let plain = self.probe(&plain, tools);
            if let (Ok(one), Ok(plain)) = (one, plain) {
                let two = two.unwrap_or_default();
                match Syntax::learn(&one, &two, &plain) {
                    Some(syntax) => {
                        self.syntax = syntax;
                        let mut values = talk(1)[..2].to_vec();
                        values[1].tool_calls = vec![tools::probe_values()];
                        let written = self.probe(&values, tools);
                        self.syntax.learn_values(&written.unwrap_or_default());
                    }
                    // Calls that cannot be read back are no use.
                    None => self.abilities.tools = false,
                }
            }
        }
        Ok(())
    }

    /// What the template writes for a conversation, as one text.
    fn probe(&self, messages: &[Message], tools: &[Json]) -> Result<String> {
        let choices = Choices {
            add_assistant: false,
            thinking: Thinking::Default,
            tools,
            variables: &[],
        };
        let text = self.run(messages, &choices)?;
        Ok(text.as_str().to_string())
    }

    pub fn can_switch_thinking(&self) -> bool {
        self.switches.on_off || self.switches.effort
    }

    pub fn tool_syntax(&self) -> Syntax {
        self.syntax.clone()
    }

    /// Writes a conversation.
    pub fn render(
        &self,
        messages: &[Message],
        add_assistant: bool,
        thinking: Thinking,
        tools: &[Json],
        variables: &[(String, Json)],
    ) -> Result<Vec<Part>> {
        let has_calls = messages
            .iter()
            .any(|message| message.role == Role::Tool || !message.tool_calls.is_empty());
        let mut messages = messages.to_vec();
        let mut tools = tools;
        if !tools.is_empty() && !self.abilities.tools {
            messages = tools::in_plain_words(&messages, tools);
            tools = &[];
        } else if has_calls && !self.abilities.results {
            messages = tools::in_plain_words(&messages, &[]);
        }
        let messages = self.arrange(messages);
        let choices = Choices {
            add_assistant,
            thinking,
            tools,
            variables,
        };
        let text = self.run(&messages, &choices)?;
        let mut parts: Vec<Part> = text
            .pieces()
            .into_iter()
            .map(|(text, outside)| Part {
                text: text.to_string(),
                markup: !outside,
            })
            .collect();
        // The tokenizer starts the prompt with this token by itself.
        if let (true, Some(first)) = (self.adds_bos, parts.first_mut()) {
            if first.markup && !self.bos.is_empty() && first.text.starts_with(&self.bos) {
                first.text.drain(..self.bos.len());
            }
        }
        Ok(parts)
    }

    /// Puts messages where the template writes them. Most templates have one
    /// system message at the start in mind. They refuse others or leave them out
    /// without a word, and some refuse two messages of the user in a row. The
    /// conversations of programs that use tools have both. System messages at
    /// the start become one there. Later ones, and all where a template knows
    /// none, are said by the user, together with what the user says next to
    /// them.
    fn arrange(&self, messages: Vec<Message>) -> Vec<Message> {
        let can = &self.abilities;
        let mut arranged: Vec<Message> = Vec::with_capacity(messages.len());
        // Whether the last message was one of the system's.
        let mut moved = false;
        for mut message in messages {
            let before = arranged.last().map(|last| last.role);
            let mut moves = false;
            let joins = match (before, message.role) {
                (None, Role::System) if can.system => false,
                (Some(Role::System), Role::System) => !can.systems,
                (Some(_), Role::System) if can.system && can.later_system => false,
                (_, Role::System) => {
                    if message.content.trim().is_empty() {
                        continue;
                    }
                    message.role = Role::User;
                    moves = true;
                    before == Some(Role::User)
                }
                (Some(Role::User), Role::User) => moved || !can.repeats,
                _ => false,
            };
            moved = moves;
            match arranged.last_mut() {
                Some(last) if joins => {
                    let text = last.content.trim_end().len();
                    last.content.truncate(text);
                    last.content.push_str("\n\n");
                    last.content.push_str(message.content.trim_start());
                }
                _ => arranged.push(message),
            }
        }
        arranged
    }

    /// Runs the template.
    fn run(&self, messages: &[Message], choices: &Choices<'_>) -> Result<jinja::Text> {
        let messages = messages.iter().map(|message| self.message(message));
        let tools = match choices.tools {
            [] => Value::None,
            tools => Value::list(tools.iter().map(Value::from_json).collect()),
        };
        let mut variables = vec![
            ("messages", Value::list(messages.collect())),
            ("tools", tools),
            ("documents", Value::None),
            ("add_generation_prompt", Value::Bool(choices.add_assistant)),
            ("bos_token", Value::own(self.bos.as_str())),
            ("eos_token", Value::own(self.eos.as_str())),
        ];
        match choices.thinking {
            Thinking::Default => {}
            chosen => {
                let on = Value::Bool(chosen != Thinking::Off);
                variables.push(("enable_thinking", on.clone()));
                // Some templates write the reasoning of a message with a
                // variable of this name.
                variables.push(("thinking", on));
                let off = Value::Bool(chosen == Thinking::Off);
                variables.push(("disable_reasoning", off));
            }
        }
        let effort = match choices.thinking {
            Thinking::Low => Some(Value::own("low")),
            Thinking::Medium => Some(Value::own("medium")),
            Thinking::High => Some(Value::own("high")),
            Thinking::Max => Some(Value::own(self.switches.most)),
            Thinking::Off if self.switches.always => Some(Value::own("low")),
            Thinking::Off if self.switches.inkling => Some(Value::Float(0.0)),
            _ => None,
        };
        // The first Muse Glimmer has another name for it.
        variables.extend(effort.clone().map(|effort| ("reasoning_strength", effort)));
        variables.extend(effort.map(|effort| ("reasoning_effort", effort)));
        // Where a template lets one choose, what the model thought in earlier
        // turns stays. So does its context then, which would be read again
        // from there on. Each family has a name of its own for the choice, and
        // `preserve_reasoning` is llama.cpp's for all of them.
        let mut given = choices.variables.iter().rev();
        let keep = given.find(|(name, _)| name == "preserve_reasoning");
        let keep = keep.and_then(|(_, keep)| keep.as_bool()).unwrap_or(true);
        variables.extend([
            ("preserve_thinking", Value::Bool(keep)),
            ("clear_thinking", Value::Bool(!keep)),
            ("truncate_history_thinking", Value::Bool(!keep)),
            ("drop_thinking", Value::Bool(!keep)),
        ]);
        for (name, value) in choices.variables {
            let value = Value::from_json(value);
            match variables.iter_mut().find(|(known, _)| known == name) {
                Some((_, known)) => *known = value,
                None => variables.push((name, value)),
            }
        }
        self.template.render(variables)
    }

    /// A message, as templates read it.
    fn message(&self, message: &Message) -> Value {
        let content = match self.abilities.parts {
            true => Value::list(vec![Value::dict(vec![
                ("type", Value::own("text")),
                ("text", Value::outside(message.content.as_str())),
            ])]),
            // A template that cannot write calls gets them as content.
            false if !message.tool_calls.is_empty() && !self.abilities.calls => {
                let mut text = jinja::Text::outside(message.content.as_str());
                if !message.content.is_empty() && self.syntax == Syntax::generic() {
                    text = text.and(&jinja::Text::own("\n"));
                }
                for (piece, markup) in self.syntax.write(&message.tool_calls) {
                    text = text.and(&jinja::Text::like(piece, !markup));
                }
                Value::Str(text)
            }
            false if self.abilities.marks && message.role == Role::System => {
                Value::own(message.content.as_str())
            }
            false => Value::outside(message.content.as_str()),
        };
        let mut fields = vec![
            ("role", Value::own(message.role.name())),
            ("content", content),
        ];
        let needed = self.abilities.needs_reasoning && message.role == Role::Assistant;
        if needed || !message.reasoning.is_empty() {
            let reasoning = || Value::outside(message.reasoning.as_str());
            fields.push(("reasoning_content", reasoning()));
            if self.switches.thinking_field {
                fields.push(("thinking", reasoning()));
            }
        }
        if !message.tool_calls.is_empty() && self.abilities.calls {
            let calls = message.tool_calls.iter().map(|call| self.call(call));
            fields.push(("tool_calls", Value::list(calls.collect())));
        }
        if !message.tool_call_id.is_empty() {
            fields.push((
                "tool_call_id",
                Value::outside(message.tool_call_id.as_str()),
            ));
        }
        if !message.name.is_empty() {
            fields.push(("name", Value::outside(message.name.as_str())));
        }
        Value::dict(fields)
    }

    /// A tool call, as templates read it.
    fn call(&self, call: &ToolCall) -> Value {
        let as_object = |object: &Json| {
            let empty = matches!(object, Json::Object(fields) if fields.is_empty());
            self.abilities.object_arguments && (self.abilities.empty_arguments || !empty)
        };
        let arguments = match Json::parse(&call.arguments) {
            Ok(object) if as_object(&object) => Value::from_json(&object),
            _ => Value::outside(call.arguments.as_str()),
        };
        Value::dict(vec![
            ("id", Value::outside(call.id.as_str())),
            ("type", Value::own("function")),
            (
                "function",
                Value::dict(vec![
                    ("name", Value::outside(call.name.as_str())),
                    ("arguments", arguments),
                ]),
            ),
        ])
    }
}

fn shows_ref(text: &Result<String>, needle: &str) -> bool {
    text.as_ref().is_ok_and(|text| text.contains(needle))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vocabulary that starts prompts with `<s>`.
    struct Words;

    impl Vocabulary for Words {
        fn bos_text(&self) -> String {
            "<s>".to_string()
        }

        fn eos_text(&self) -> String {
            "</s>".to_string()
        }

        fn adds_bos(&self) -> bool {
            true
        }

        fn has(&self, _: &str) -> bool {
            false
        }
    }

    /// A template whose turns are plain, with the given text for a call.
    fn template(call: &str, between: &str, wrap: [&str; 2]) -> String {
        format!(
            "{{{{ bos_token }}}}{{% if tools %}}TOOLS{{{{ tools | tojson }}}}\n{{% endif %}}\
             {{%- for m in messages %}}<|{{{{ m.role }}}}|>{{% if m.tool_calls %}}{}\
             {{%- for c in m.tool_calls %}}{{%- set f = c.function %}}{call}\
             {{%- if not loop.last %}}{between}{{% endif %}}{{% endfor %}}{}\
             {{%- else %}}{{{{ m.content }}}}{{% endif %}}<|end|>{{% endfor %}}\
             {{%- if add_generation_prompt %}}<|assistant|>{{% endif %}}",
            wrap[0], wrap[1]
        )
    }

    fn own(source: &str) -> OwnTemplate {
        OwnTemplate::new(source, &Words).unwrap()
    }

    fn written(own: &OwnTemplate, messages: &[Message], tools: &[Json]) -> String {
        let parts = own.render(messages, true, Thinking::Default, tools, &[]);
        parts.unwrap().into_iter().map(|part| part.text).collect()
    }

    /// Two calls, with arguments that are not easy to write.
    fn calls() -> Vec<ToolCall> {
        [("Oslo \"é\" <x>", 3), ("a, b", -12)]
            .into_iter()
            .map(|(text, number)| ToolCall {
                id: "abcdefghi".to_string(),
                name: tools::PROBE_NAME.to_string(),
                arguments: Json::object([
                    (tools::PROBE_KEYS[0], Json::string(text)),
                    (tools::PROBE_KEYS[1], Json::Number(f64::from(number))),
                ])
                .to_text(),
            })
            .collect()
    }

    /// A template that writes arguments as elements, with `mark` before every
    /// tag.
    fn elements(mark: &str) -> String {
        let marked = |text: &str| text.replace('<', &format!("{mark}<"));
        let call = "<invoke name=\"{{ f.name }}\">{% for k, v in f.arguments.items() %}\
                    <{{ k }}>{{ v }}</{{ k }}>{% endfor %}</invoke>";
        let wrap = [marked("<tool_call>\n"), marked("\n</tool_call>")];
        template(&marked(call), "\n", [&wrap[0], &wrap[1]])
    }

    #[test]
    fn syntaxes_are_learned_and_read_back() {
        let json = "{\"name\": \"{{ f.name }}\", \"arguments\": {{ f.arguments | tojson }}}";
        let args = "{{ f.arguments | tojson }}";
        let pairs = |key: &str, after: &str, end: &str| {
            format!(
                "{{% for k, v in f.arguments.items() %}}{key}{{{{ k }}}}{after}\
                 {{{{ v if v is string else v | tojson }}}}{end}{{% endfor %}}"
            )
        };
        let cases = [
            // Qwen, with a marker around each call.
            (
                template(
                    &format!("<tool_call>\n{json}\n</tool_call>"),
                    "\n",
                    ["", ""],
                ),
                "<tool_call>",
            ),
            // Nemotron, a list between markers.
            (
                template(json, ", ", ["<TOOLCALL>[", "]</TOOLCALL>"]),
                "<TOOLCALL>",
            ),
            // MiniMax, objects one after another.
            (template(json, "\n", ["<calls>\n", "\n</calls>"]), "<calls>"),
            // DeepSeek.
            (
                template(
                    &format!("<|call|>{{{{ f.name }}}}<|sep|>{args}<|call_end|>"),
                    "",
                    ["<|calls|>", "<|calls_end|>"],
                ),
                "<|calls|><|call|>",
            ),
            // Mistral, with an id in between, and Kimi, with a number.
            (
                template(
                    &format!("[TOOL_CALLS]{{{{ f.name }}}}[ID]{{{{ c.id }}}}[ARGS]{args}"),
                    "",
                    ["", ""],
                ),
                "[TOOL_CALLS]",
            ),
            (
                template(
                    &format!(
                        "<|b|>functions.{{{{ f.name }}}}:{{{{ loop.index0 }}}}<|a|>{args}<|e|>"
                    ),
                    "",
                    ["<|s|>", "<|/s|>"],
                ),
                "<|s|><|b|>functions.",
            ),
            // Qwen3-Coder, LFM3.
            (
                template(
                    &format!(
                        "<tool_call>\n<function={{{{ f.name }}}}>\n{}</function>\n</tool_call>",
                        pairs("<parameter=", ">\n", "\n</parameter>\n")
                    ),
                    "\n",
                    ["", ""],
                ),
                "<tool_call>\n<function=",
            ),
            // GLM.
            (
                template(
                    &format!(
                        "<tool_call>{{{{ f.name }}}}\n{}</tool_call>",
                        pairs("<arg_key>", "</arg_key>\n<arg_value>", "</arg_value>\n")
                    ),
                    "",
                    ["", ""],
                ),
                "<tool_call>",
            ),
            // MiniMax M2, several calls between one pair of markers.
            (
                template(
                    &format!(
                        "<invoke name=\"{{{{ f.name }}}}\">\n{}</invoke>",
                        pairs("<param name=\"", "\">", "</param>\n")
                    ),
                    "\n",
                    ["<calls>\n", "\n</calls>"],
                ),
                "<calls><invoke name=\"",
            ),
            // MiniMax M3, where a tag has the name of the argument. Its mark
            // before each tag looks like the ends of others. One without it.
            (
                elements("]<]minimax[>["),
                "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"",
            ),
            (elements(""), "<tool_call><invoke name=\""),
            // LFM2.
            (
                template(
                    "{{ f.name }}({% for k, v in f.arguments.items() %}{{ k }}={{ v | tojson }}\
                     {% if not loop.last %}, {% endif %}{% endfor %})",
                    ", ",
                    ["<|start|>[", "]<|stop|>"],
                ),
                "<|start|>",
            ),
        ];
        let tool = tools::probe_tool();
        let tools = std::slice::from_ref(&tool);
        for (source, open) in cases {
            let own = own(&source);
            assert!(own.abilities.tools && own.abilities.calls, "{source}");
            let syntax = own.tool_syntax();
            assert_eq!(syntax.open(), open, "{source}");
            for count in [1, 2] {
                let mut answer = Message::new(Role::Assistant, "");
                answer.tool_calls = calls()[..count].to_vec();
                let question = Message::new(Role::User, "question");
                let text = written(&own, &[question, answer], tools);
                let turn = &text[text.find("question").unwrap() + 8..];
                let turn = &turn[turn.find(open.split('\n').next().unwrap()).unwrap()..];
                let read = syntax.read(turn, tools);
                let read = read.unwrap_or_else(|| panic!("{syntax:?} in {turn}"));
                let read: Vec<Json> = read
                    .iter()
                    .map(|call| Json::parse(&call.arguments).unwrap())
                    .collect();
                let expected: Vec<Json> = calls()[..count]
                    .iter()
                    .map(|call| Json::parse(&call.arguments).unwrap())
                    .collect();
                assert_eq!(read, expected, "{syntax:?} in {turn}");
                // The same while it is written.
                let mut live = tools::Live::new(syntax.clone(), tools.to_vec().into());
                let mut grown = String::new();
                for (at, c) in turn.char_indices() {
                    live.follow(&turn[..at + c.len_utf8()]);
                    let last = live.calls().last().map(|call| call.arguments.clone());
                    let last = last.unwrap_or_default();
                    assert!(
                        last.starts_with(&grown) || last == "{",
                        "{syntax:?}: {last}"
                    );
                    grown = last;
                }
                let live = live.calls().iter();
                let live = live.map(|call| Json::parse(&call.arguments).unwrap());
                assert_eq!(live.collect::<Vec<_>>(), expected, "{syntax:?} in {turn}");
            }
        }
        // Muse has each call in a message of its own.
        let muse = template(
            &format!(
                "<|start|>to={{{{ f.name }}}}<|message|><atem:function_calls>\n\
                 <atem:invoke name=\"{{{{ f.name }}}}\">\n{}</atem:invoke>\n\
                 </atem:function_calls>",
                pairs("<atem:parameter name=\"", "\">", "</atem:parameter>\n")
            ),
            "<|eom|>",
            ["", ""],
        );
        assert_eq!(own(&muse).tool_syntax(), tools::Syntax::Muse);
        // Llama's call is the whole answer, one at a time.
        let bare = template(&json.replace("arguments\"", "parameters\""), "", ["", ""]);
        let bare = own(&bare);
        assert_eq!(bare.tool_syntax().open(), "");
        // A template that gives no calls back is told about tools in words.
        let silent = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}";
        let silent = own(silent);
        assert!(!silent.abilities.tools && !silent.abilities.calls);
        assert_eq!(silent.tool_syntax(), Syntax::generic());
    }

    #[test]
    fn templates_get_what_they_can_write() {
        let question = Message::new(Role::User, "question");
        let system = Message::new(Role::System, "system text");
        let talk = [system, question.clone()];
        let tool = tools::probe_tool();
        let tools = std::slice::from_ref(&tool);

        // No system messages.
        let strict = own("{% for m in messages %}{% if m.role == 'system' %}\
                          {{ raise_exception('no system') }}{% endif %}\
                          <|{{ m.role }}|>{{ m.content }}{% endfor %}");
        assert!(!strict.abilities.system);
        assert_eq!(
            written(&strict, &talk, &[]),
            "<|user|>system text\n\nquestion"
        );
        // Several, for templates that take one at the start: written, lost
        // or refused.
        let turns = "<|{{ m.role }}|>{{ m.content }}";
        let of = |role: Role, text: &str| Message::new(role, text);
        let (sys, user, model) = (Role::System, Role::User, Role::Assistant);
        let agent = [
            of(sys, "a\n"),
            of(sys, "b"),
            of(user, "c"),
            of(user, "d"),
            of(model, "e"),
            of(sys, "f"),
            of(user, "g"),
            of(user, "h"),
        ];
        let any = own(&format!("{{% for m in messages %}}{turns}{{% endfor %}}"));
        let as_it_is = "<|system|>a\n<|system|>b<|user|>c<|user|>d<|assistant|>e<|system|>f\
                        <|user|>g<|user|>h";
        assert_eq!(written(&any, &agent, &[]), as_it_is);
        let lost = "{% for m in messages %}{% if m.role != 'system' or loop.first %}";
        let refused = "{% for m in messages %}{% if m.role == 'system' and not loop.first %}\
                       {{ raise_exception('first only') }}{% else %}";
        for one in [lost, refused] {
            let one = own(&format!("{one}{turns}{{% endif %}}{{% endfor %}}"));
            assert!(one.abilities.system && one.abilities.repeats);
            assert_eq!(
                written(&one, &agent, &[]),
                "<|system|>a\n\nb<|user|>c<|user|>d<|assistant|>e<|user|>f\n\ng<|user|>h"
            );
        }
        let alternate = own(&format!(
            "{{% if messages[0].role == 'system' %}}[{{{{ messages[0].content }}}}]\
             {{% set messages = messages[1:] %}}{{% endif %}}{{% for m in messages %}}\
             {{% if (m.role == 'user') != (loop.index0 % 2 == 0) %}}\
             {{{{ raise_exception('by turns') }}}}{{% endif %}}{turns}{{% endfor %}}"
        ));
        assert!(alternate.abilities.system && !alternate.abilities.repeats);
        assert_eq!(
            written(&alternate, &agent, &[]),
            "[a\n\nb]<|user|>c\n\nd<|assistant|>e<|user|>f\n\ng\n\nh"
        );
        // One that wants to know what was thought before every answer.
        let thoughts = own(&format!(
            "{{% for m in messages %}}{{% if m.role == 'assistant' and \
             m.reasoning_content is not string %}}{{{{ raise_exception('no thoughts') }}}}\
             {{% endif %}}{turns}{{% endfor %}}"
        ));
        assert!(thoughts.abilities.needs_reasoning && thoughts.abilities.later_system);
        assert_eq!(written(&thoughts, &agent, &[]), as_it_is);
        assert!(!any.abilities.needs_reasoning);
        // An empty one leaves no trace where the user would have to say it.
        assert_eq!(
            written(&strict, &[of(sys, " "), question.clone()], &[]),
            "<|user|>question"
        );
        // No tools: they are described, and results come from the user.
        let text = written(&strict, &talk, tools);
        assert!(
            text.starts_with("<|user|>system text\n\nYou can call"),
            "{text}"
        );
        assert!(
            text.contains(tools::PROBE_NAME) && text.ends_with("question"),
            "{text}"
        );
        let mut answer = Message::new(Role::Assistant, "Well.");
        answer.tool_calls = calls()[1..].to_vec();
        let mut result = Message::new(Role::Tool, "21 degrees");
        result.tool_call_id = "abcdefghi".to_string();
        let text = written(
            &strict,
            &[question.clone(), answer.clone(), result.clone()],
            &[],
        );
        assert_eq!(
            text,
            "<|user|>question<|assistant|>Well.\n<tool_call>\n{\"name\": \"probe_function\", \
             \"arguments\": {\"probe_first\":\"a, b\",\"probe_second\":-12}}\n</tool_call>\
             <|tool|>21 degrees"
        );

        // Content in parts, and arguments as text.
        let parts = own(
            "{% for m in messages %}<|{{ m.role }}|>{% for p in m.content %}\
                         {{ p['text'] }}{% endfor %}{% endfor %}",
        );
        assert!(parts.abilities.parts);
        assert!(written(&parts, std::slice::from_ref(&question), &[]).contains("<|user|>question"));
        let text = "{% if tools %}{{ tools | tojson }}{% endif %}{% for m in messages %}\
                    <|{{ m.role }}|>{{ m.content }}{% for c in m.tool_calls or [] %}<call>\
                    {{ c.function.name + '<args>' + c.function.arguments }}{% endfor %}{% endfor %}";
        let text = own(text);
        assert!(text.abilities.calls && !text.abilities.object_arguments);

        // Arguments as an object, unless there are none: a template that asks
        // for them would refuse the call, or leave it out.
        for otherwise in ["{{ raise_exception('Invalid tool call') }}", ""] {
            let picky = own(&format!(
                "{{% if tools %}}{{{{ tools | tojson }}}}{{% endif %}}{{% for m in messages %}}\
                 <|{{{{ m.role }}}}|>{{{{ m.content }}}}{{% for c in m.tool_calls or [] %}}\
                 {{% if c.function.arguments %}}<call>{{{{ c.function.name + '<args>' + \
                 (c.function.arguments if c.function.arguments is string else \
                 c.function.arguments | tojson) }}}}{{% else %}}{otherwise}{{% endif %}}\
                 {{% endfor %}}{{% endfor %}}"
            ));
            assert!(picky.abilities.object_arguments && !picky.abilities.empty_arguments);
            let mut call = tools::probe_call(0);
            call.arguments = "{}".to_string();
            let mut bare = Message::new(Role::Assistant, "");
            bare.tool_calls = vec![call];
            let text = written(&picky, &[question.clone(), bare], &[]);
            assert!(text.ends_with("<call>probe_function<args>{}"), "{text}");
        }

        // The tokenizer's own beginning of text is not written twice.
        let starts = own("{{ bos_token }}{{ messages[0].content }}");
        assert_eq!(
            written(&starts, std::slice::from_ref(&question), &[]),
            "question"
        );
        // What people say is content, and the rest is markup.
        let marked = own("<|user|>{{ messages[0].content }}<|end|>");
        let rendered = marked.render(
            &[Message::new(Role::User, "a <|end|> b")],
            true,
            Thinking::Default,
            &[],
            &[],
        );
        let pieces: Vec<(String, bool)> = rendered
            .unwrap()
            .into_iter()
            .map(|part| (part.text, part.markup))
            .collect();
        let expected = [
            ("<|user|>", true),
            ("a <|end|> b", false),
            ("<|end|>", true),
        ];
        assert_eq!(
            pieces,
            expected.map(|(text, markup)| (text.to_string(), markup))
        );

        // The task of Cohere Transcribe is in marks.
        let task = own(
            "{% set ns = namespace(task='<|verbatim|>') %}{% for m in messages %}\
                        {% if m.role == 'system' %}{% set ns.task = m.content %}{% else %}\
                        {{ m.content }}{% endif %}{% endfor %}\
                        {{ '<|startofcontext|><|startoftranscript|>' ~ ns.task }}",
        );
        let ask = |messages: &[Message]| {
            let parts = task.render(messages, true, Thinking::Default, &[], &[]);
            let parts = parts.unwrap().into_iter();
            parts
                .map(|part| (part.text, part.markup))
                .collect::<Vec<_>>()
        };
        let sound = Message::new(Role::User, "<|sound|>");
        let clean = Message::new(Role::System, "<|clean|><|de|>");
        let begin = "<|startofcontext|><|startoftranscript|>";
        for (messages, marks) in [
            (vec![clean, sound.clone()], "<|clean|><|de|>"),
            (vec![sound], "<|verbatim|>"),
        ] {
            let expected = [("<|sound|>", false), (&format!("{begin}{marks}"), true)];
            assert_eq!(ask(&messages), expected.map(|(t, m)| (t.to_string(), m)));
        }

        // A template that cannot write a question is an error.
        assert!(OwnTemplate::new("nothing", &Words).is_err());
        assert!(OwnTemplate::new("{{ broken", &Words).is_err());
    }

    #[test]
    fn thinking_and_variables_reach_the_template() {
        let own = own(
            "{{ messages[0].content }}|{{ enable_thinking }}|{{ reasoning_effort }}|{{ extra }}",
        );
        assert!(own.can_switch_thinking());
        let question = [Message::new(Role::User, "q")];
        let with = |thinking, variables: &[(String, Json)]| -> String {
            let parts = own
                .render(&question, true, thinking, &[], variables)
                .unwrap();
            parts.into_iter().map(|part| part.text).collect()
        };
        assert_eq!(with(Thinking::Default, &[]), "q|||");
        assert_eq!(with(Thinking::Off, &[]), "q|False||");
        for most in [Thinking::High, Thinking::Max] {
            assert_eq!(with(most, &[]), "q|True|high|");
        }
        let variables = [
            ("extra".to_string(), Json::Number(3.0)),
            ("enable_thinking".to_string(), Json::Bool(true)),
        ];
        assert_eq!(with(Thinking::Off, &variables), "q|True||3");
    }

    /// Templates have words of their own for the most effort, and for none.
    #[test]
    fn efforts_have_the_template_s_words() {
        let question = [Message::new(Role::User, "q")];
        let written = |source: &str, thinking: Thinking| -> String {
            let source = format!("{{{{ messages[0].content }}}}{source}");
            let parts = own(&source).render(&question, true, thinking, &[], &[]);
            parts.unwrap().into_iter().map(|part| part.text).collect()
        };
        let known =
            "{% if reasoning_effort in ['low', 'xhigh'] %}{{ reasoning_effort }}{% endif %}";
        assert_eq!(written(known, Thinking::Max), "qxhigh");
        let known = known.replace("'low'", "'low', 'max'");
        assert_eq!(written(&known, Thinking::Max), "qmax");
        // The first Muse Glimmer always thinks, and Muse Spark can be told not
        // to.
        let glimmer = "{{ reasoning_strength }}{# to=self #}";
        assert_eq!(written(glimmer, Thinking::Off), "qlow");
        assert_eq!(written(glimmer, Thinking::Default), "q");
        let spark = "{{ disable_reasoning }}{{ reasoning_effort }}{# to=self #}";
        assert_eq!(written(spark, Thinking::Off), "qTrue");
        assert_eq!(written(spark, Thinking::Medium), "qFalsemedium");
    }

    /// What was thought in earlier turns stays where a template lets one
    /// choose, whatever that calls the choice.
    #[test]
    fn earlier_reasoning_stays_unless_told_otherwise() {
        let own = own("{% for m in messages %}{{ m.content }}\
             {% if preserve_thinking and clear_thinking is false %}({{ m.reasoning_content }})\
             {% endif %}{% endfor %}");
        let mut answer = Message::new(Role::Assistant, "b");
        answer.reasoning = "hm".to_string();
        let talk = [Message::new(Role::User, "a"), answer];
        let with = |variables: &[(&str, bool)]| -> String {
            let variables = variables.iter();
            let variables = variables.map(|&(name, on)| (name.to_string(), Json::Bool(on)));
            let variables: Vec<_> = variables.collect();
            let parts = own.render(&talk, true, Thinking::Default, &[], &variables);
            parts.unwrap().into_iter().map(|part| part.text).collect()
        };
        assert_eq!(with(&[]), "a()b(hm)");
        assert_eq!(with(&[("preserve_reasoning", false)]), "ab");
        // The template's own name has the last word.
        assert_eq!(with(&[("clear_thinking", true)]), "ab");
        let own_name = [("preserve_reasoning", false), ("preserve_thinking", true)];
        assert_eq!(with(&own_name), "ab");
    }

    /// Prints what is learned from real templates, the `.jinja` files in the
    /// folder `SMALLM_TEST_TEMPLATES`:
    /// `cargo test --release -p smallm-text real_templates -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs a folder of templates"]
    fn real_templates() {
        let Some(folder) = std::env::var_os("SMALLM_TEST_TEMPLATES") else {
            return;
        };
        let mut files: Vec<_> = std::fs::read_dir(folder)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        files.sort();
        for path in files {
            let source = std::fs::read_to_string(&path).unwrap();
            let name = path.file_name().unwrap().to_string_lossy();
            let own = match OwnTemplate::new(&source, &Words) {
                Ok(own) => own,
                Err(error) => {
                    println!("{name}: {error}");
                    continue;
                }
            };
            println!("{name}: {:?} {:?}", own.abilities, own.syntax);
            // Nothing that is said may get lost, whoever says it when.
            let roles = [
                "system",
                "system",
                "user",
                "user",
                "assistant",
                "system",
                "user",
                "assistant",
                "user",
                "system",
            ];
            let talk = roles.iter().enumerate().map(|(index, role)| {
                Message::new(Role::from_name(role).unwrap(), format!("said {index}"))
            });
            let talk: Vec<Message> = talk.collect();
            match own.render(&talk, true, Thinking::Default, &[], &[]) {
                Ok(parts) => {
                    let text: String = parts.into_iter().map(|part| part.text).collect();
                    let lost = talk.iter().filter(|said| !text.contains(&said.content));
                    let lost: Vec<_> = lost.map(|said| (said.role, &said.content)).collect();
                    assert!(lost.is_empty(), "{name} loses {lost:?}: {text}");
                }
                Err(error) => panic!("{name}: {error}"),
            }
        }
    }

    /// Calls with every kind of value, as real templates write them, fit the
    /// grammars that hold a model's own, and are read as they were:
    /// `cargo test --release -p smallm-text real_calls -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs a folder of templates"]
    fn real_calls() {
        let Some(folder) = std::env::var_os("SMALLM_TEST_TEMPLATES") else {
            return;
        };
        let tool = |name: &str, parameters: &str| {
            let text = format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":\"{name}\",\"description\":\"d\",\"parameters\":{parameters}}}}}"
            );
            // Command R's template fails without a word on each parameter.
            let text = ["type", "anyOf"].into_iter().fold(text, |text, key| {
                let described = format!("{{\"description\":\"d\",\"{key}\":");
                text.replace(&format!("{{\"{key}\":"), &described)
            });
            Json::parse(&text).unwrap()
        };
        let tools = [
            tool(
                "write_file",
                r#"{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"append":{"type":"boolean"},"mode":{"type":"integer"}},"required":["path","content"]}"#,
            ),
            tool(
                "run",
                r#"{"type":"object","properties":{"command":{"type":"array","items":{"type":"string"}},"env":{"type":"object","additionalProperties":{"type":"string"}},"seconds":{"type":"number"},"folder":{"anyOf":[{"type":"string"},{"type":"null"}]}},"required":["command"]}"#,
            ),
            tool("now", r#"{"type":"object","properties":{}}"#),
            tool(
                "edit",
                r#"{"type":"object","properties":{"edits":{"type":"array","items":{"type":"object","properties":{"old":{"type":"string"},"new":{"type":"string"},"lines":{"type":"array","items":{"type":"integer"}}},"required":["old","new"]}}},"required":["edits"]}"#,
            ),
        ];
        let call = |index: usize, name: &str, arguments: &str| ToolCall {
            id: format!("call0000{index}"),
            name: name.to_string(),
            arguments: arguments.to_string(),
        };
        let write = r#"{"path":"a b.txt","content":"fn main() {\n    say(\"it's\", <b>);\n}","append":true,"mode":-3}"#;
        let command = r#"{"command":["ls","-la"],"env":{"A":"b"},"seconds":2.5,"folder":null}"#;
        let edits = r#"{"edits":[{"old":"1","new":"","lines":[1,2]},{"old":"a\nb","new":"c < d","lines":[]}]}"#;
        let talks = [
            vec![call(0, "write_file", write)],
            vec![call(0, "run", command), call(1, "write_file", write)],
            vec![call(0, "now", "{}")],
            vec![call(0, "now", "{}"), call(1, "run", r#"{"command":[]}"#)],
            vec![call(0, "edit", edits)],
        ];
        let mut files: Vec<_> = std::fs::read_dir(folder)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        files.sort();
        let (mut good, mut bad) = (0, 0);
        for path in files {
            let source = std::fs::read_to_string(&path).unwrap();
            let name = path.file_name().unwrap().to_string_lossy();
            let Ok(own) = OwnTemplate::new(&source, &Words) else {
                continue;
            };
            let syntax = &own.syntax;
            if !own.abilities.calls {
                println!("{name}: no calls");
                continue;
            }
            for calls in &talks {
                let mut calls = calls.clone();
                if matches!(syntax, tools::Syntax::Python { .. }) {
                    // Quotes around a text as it is: one before a comma ends it.
                    for call in &mut calls {
                        call.arguments = call.arguments.replace("s\\\", <b>", "s\\\" <b>");
                    }
                }
                let mut answer = Message::new(Role::Assistant, String::new());
                answer.tool_calls.clone_from(&calls);
                let talk = [Message::new(Role::User, "Do it."), answer];
                let parts = own.render(&talk, false, Thinking::Default, &tools, &[]);
                let text = match parts {
                    Ok(parts) => parts.into_iter().map(|part| part.text).collect::<String>(),
                    Err(error) => {
                        println!("{name}: {} calls: {error}", calls.len());
                        continue;
                    }
                };
                let text = &text[text.rfind("Do it.").unwrap()..];
                // Some templates write the first or the last call alone.
                let written = |call: &&ToolCall| text.contains(&call.name);
                let calls: Vec<ToolCall> = calls.iter().filter(written).cloned().collect();
                match tools::followed(syntax, text, &tools) {
                    Ok(read) if same(&read, &calls) => good += 1,
                    Ok(read) => {
                        bad += 1;
                        println!("{name}: read {read:?} in {text}");
                    }
                    Err(error) => {
                        bad += 1;
                        println!("{name}: {error} in {text}");
                    }
                }
            }
        }
        println!("{good} good, {bad} bad");
        assert_eq!(bad, 0);
    }

    /// Whether the calls that were `read` say what the `written` ones do.
    fn same(read: &[ToolCall], written: &[ToolCall]) -> bool {
        // Some templates sort the members of objects.
        fn sort(value: &mut Json) {
            match value {
                Json::Array(items) => items.iter_mut().for_each(sort),
                Json::Object(members) => {
                    members.sort_by(|(a, _), (b, _)| a.cmp(b));
                    members.iter_mut().for_each(|(_, value)| sort(value));
                }
                _ => {}
            }
        }
        let sorted = |call: &ToolCall| {
            let mut arguments = Json::parse(&call.arguments).unwrap();
            sort(&mut arguments);
            arguments
        };
        let says = |(read, written): (&ToolCall, &ToolCall)| {
            let (given, mut wanted) = (sorted(read), sorted(written));
            if let Json::Object(members) = &mut wanted {
                // MiniMax M3's template leaves out arguments that are null.
                let there = |name: &str| given.get(name).is_some();
                members.retain(|(name, value)| *value != Json::Null || there(name));
            }
            read.name == written.name && given == wanted
        };
        read.len() == written.len() && read.iter().zip(written).all(says)
    }
}
