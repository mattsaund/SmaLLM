//! Holds calls to the tools there are, and to what those take.
//!
//! A call goes to a program, which trips over a name that it does not have, an
//! argument that is missing or a text where it wants a list. So the text of a
//! call follows a grammar from its marker on, whatever notation the model has.
//! What stands around the names and values is spelled the way the model's
//! template spells it, but for the white space between tags.

use super::{ATEM, INKLING, MUSE, Syntax, name_of, split};
use crate::grammar::{
    ANY_WORD, Builder, Grammar, Node, Notation, literal, marker, optional, repeat, rule, word,
};
use crate::json::Json;

/// A call that a model has begun.
pub struct Begun {
    /// The grammar of the rest of it, if there is one.
    pub grammar: Option<Grammar>,
    /// Where in the text that rest starts.
    pub at: usize,
}

impl Syntax {
    /// Finds the beginning of a call in `text`: all that was written since
    /// the calls of an answer began, or since the last of them ended. With
    /// `one` it is the only call there may be.
    pub fn begun(&self, text: &str, tools: &[Json], first: bool, one: bool) -> Option<Begun> {
        let (marker, more) = match self {
            Syntax::Json { open, .. } | Syntax::Python { open, .. } => (open.as_str(), ""),
            // The marker of a later call may be another one.
            Syntax::Named { open, again, .. } | Syntax::Tagged { open, again, .. } => {
                let marker = if first || again.is_empty() {
                    open
                } else {
                    again
                };
                // The first of several tags says it all, and the others follow.
                // So does what comes before an id.
                let tags = matches!(self, Syntax::Tagged { .. });
                let line = marker.find('\n').filter(|_| tags);
                let end = line.or(marker.find(ANY_WORD));
                marker.split_at(end.unwrap_or(marker.len()))
            }
            Syntax::Gemma => ("<|tool_call>", ""),
            Syntax::Harmony | Syntax::Inkling | Syntax::Muse => return None,
        };
        let rest = match marker.is_empty() {
            // Llama's bare objects, which it marks as code at times. There is
            // no telling where another one would start.
            true if first => {
                let rest = text.trim_start();
                rest.strip_prefix("<|python_tag|>").unwrap_or(rest)
            }
            true => return None,
            false => match (split(text, marker), self) {
                (Some((_, rest)), _) => rest,
                // Several objects can stand between one pair of markers.
                (None, Syntax::Json { list: false, .. }) if !first => {
                    let rest = text.trim_start().trim_start_matches([',', ';']);
                    Some(rest.trim_start()).filter(|rest| rest.starts_with('{'))?
                }
                (None, _) => return None,
            },
        };
        Some(Begun {
            grammar: self.whole(tools, [marker, more], one),
            at: text.len() - rest.len(),
        })
    }

    /// The grammar of a call that a header announces, from the name on. That of
    /// gpt-oss has the dot before the name, which can be one token with it.
    pub fn announced(&self, tools: &[Json]) -> Option<Grammar> {
        self.whole(tools, ["", ""], true)
    }

    /// The grammar of a call of any of `tools`, after the first part of its
    /// marker. The second is still to come.
    fn whole(&self, tools: &[Json], marker: [&str; 2], one: bool) -> Option<Grammar> {
        // Tools with more to say than a grammar can hold are called by their
        // names at least.
        let held = self.held(tools, marker, one, false);
        held.or_else(|| self.held(tools, marker, one, true))
    }

    fn held(
        &self,
        tools: &[Json],
        [begun, more]: [&str; 2],
        one: bool,
        loose: bool,
    ) -> Option<Grammar> {
        let mut build = self.builder()?;
        if let Syntax::Json {
            name, arguments, ..
        } = self
        {
            let other = build.other_member(&[name, arguments]);
            build.add("other", other);
        }
        let mut calls = Vec::new();
        for tool in tools {
            let Some(name) = name_of(tool) else {
                continue;
            };
            let arguments = build.arguments(&takes(tool, loose)).ok()?;
            calls.push(self.call(name, arguments));
        }
        if calls.is_empty() {
            return None;
        }
        build.add("call", Node::Choice(calls));
        let gap = |tag: bool| if tag { rule("gap") } else { literal("") };
        let parts = match self {
            Syntax::Json { list: true, .. } => vec![rule("gap"), list_of_calls(one)],
            Syntax::Python { close, .. } => vec![rule("gap"), list_of_calls(one), marker(close)],
            Syntax::Gemma => vec![literal("call:"), rule("call"), literal("<tool_call|>")],
            Syntax::Tagged { tags, .. } => {
                let last = if more.is_empty() { begun } else { more };
                vec![
                    gap(!more.is_empty()),
                    marker(more.trim()),
                    gap(last.ends_with('>')),
                    rule("call"),
                    marker(&tags.close),
                ]
            }
            Syntax::Harmony => vec![literal("."), rule("call")],
            Syntax::Inkling | Syntax::Muse => vec![rule("call")],
            Syntax::Json { .. } | Syntax::Named { .. } => {
                vec![marker(more), rule("gap"), rule("call")]
            }
        };
        build.grammar(Node::Sequence(parts)).ok()
    }

    /// What makes a grammar in the notation that the arguments have.
    fn builder(&self) -> Option<Builder> {
        let (notation, tags) = match self {
            Syntax::Json { .. } | Syntax::Named { .. } => (Notation::Json, None),
            Syntax::Harmony | Syntax::Inkling => (Notation::Json, None),
            Syntax::Tagged { tags, .. } => (Notation::Tags, Some(tags.clone())),
            Syntax::Muse => return ATEM.builder(),
            Syntax::Python { .. } => (Notation::Keywords, None),
            Syntax::Gemma => (Notation::Gemma, None),
        };
        Builder::calls(notation, tags).ok()
    }

    /// A call of the tool `name`, with its `arguments`.
    fn call(&self, name: &str, arguments: Node) -> Node {
        let parts = match self {
            Syntax::Json {
                name: name_key,
                arguments: arguments_key,
                more,
                ..
            } => {
                // Command R has more to say of a call than that.
                let most = if *more { 4 } else { 0 };
                let others = |parts: Vec<Node>| repeat(Node::Sequence(parts), 0, Some(most));
                let before = || others(vec![rule("other"), literal(","), rule("ws")]);
                let after = others(vec![literal(","), rule("ws"), rule("other")]);
                vec![
                    literal("{"),
                    rule("ws"),
                    before(),
                    literal(&format!("{}:", quoted(name_key))),
                    rule("ws"),
                    literal(&format!("{},", quoted(name))),
                    rule("ws"),
                    before(),
                    literal(&format!("{}:", quoted(arguments_key))),
                    rule("ws"),
                    arguments,
                    after,
                    rule("ws"),
                    literal("}"),
                ]
            }
            Syntax::Named { between, .. } => {
                // Kimi K2 numbers its calls, and Mistral's models may give each
                // an id.
                let digits = || Node::Class(vec![(0x30, 0x39)]);
                let id = match between.chars().next() {
                    Some('<') => vec![literal(":"), repeat(digits(), 1, Some(4))],
                    Some('[') => vec![literal("[CALL_ID]"), word(64)],
                    _ => Vec::new(),
                };
                let gap = between.starts_with(['<', '[', '`']);
                vec![
                    literal(name),
                    optional(Node::Sequence(id)),
                    if gap { rule("gap") } else { literal("") },
                    marker(between),
                    rule("gap"),
                    arguments,
                ]
            }
            Syntax::Tagged { named, .. } => {
                let gap = named.starts_with('<');
                vec![
                    literal(name),
                    if gap { rule("gap") } else { literal("") },
                    marker(named),
                    rule("gap"),
                    arguments,
                ]
            }
            Syntax::Harmony => {
                // The channel can stand after the name, and what follows may be
                // called JSON or not.
                let word = |most: u32| {
                    repeat(Node::Class(vec![(0x20, 0x20), (0x61, 0x7a)]), 0, Some(most))
                };
                let part = |tag: &str| optional(Node::Sequence(vec![literal(tag), word(16)]));
                vec![
                    literal(name),
                    optional(Node::Sequence(vec![literal(" "), word(16)])),
                    part("<|channel|>"),
                    part("<|constrain|>"),
                    literal("<|message|>"),
                    rule("gap"),
                    arguments,
                ]
            }
            Syntax::Inkling => vec![
                literal(name),
                literal(INKLING[1]),
                rule("gap"),
                inkling(name, arguments),
            ],
            Syntax::Muse => vec![literal(name), literal(MUSE[1]), atem(name, arguments)],
            Syntax::Python { .. } | Syntax::Gemma => vec![literal(name), arguments],
        };
        Node::Sequence(parts)
    }

    /// The grammar of what a call of the tool `name` holds, once a header has
    /// announced it.
    pub fn arguments(&self, tools: &[Json], name: &str) -> Option<Grammar> {
        let tool = tools.iter().find(|tool| name_of(tool) == Some(name))?;
        let mut build = self.builder()?;
        let arguments = build.arguments(&takes(tool, false)).ok()?;
        let arguments = match self {
            Syntax::Inkling => inkling(name, arguments),
            Syntax::Muse => atem(name, arguments),
            _ => arguments,
        };
        let parts = vec![rule("gap"), arguments];
        build.grammar(Node::Sequence(parts)).ok()
    }
}

/// `text` as JSON has it.
fn quoted(text: &str) -> String {
    Json::string(text).to_text()
}

/// Inkling writes the name once more, next to the arguments.
fn inkling(name: &str, arguments: Node) -> Node {
    Node::Sequence(vec![
        literal("{\"name\":"),
        rule("ws"),
        literal(&format!("{},", quoted(name))),
        rule("ws"),
        literal("\"args\":"),
        rule("ws"),
        arguments,
        rule("ws"),
        literal("}"),
    ])
}

/// Muse writes the name once more as well, in the first of the tags around the
/// arguments.
fn atem(name: &str, arguments: Node) -> Node {
    let (open, close) = match &*ATEM {
        Syntax::Tagged { open, tags, .. } => (marker(open), marker(&tags.close)),
        _ => unreachable!("Muse's calls stand between tags"),
    };
    Node::Sequence(vec![rule("gap"), open, ATEM.call(name, arguments), close])
}

/// What a tool takes. One without parameters takes nothing.
fn takes(tool: &Json, loose: bool) -> Json {
    let tool = tool.get("function").unwrap_or(tool);
    match tool.get("parameters") {
        Some(_) if loose => Json::object([("type", Json::string("object"))]),
        Some(parameters) => parameters.clone(),
        None => Json::object([("additionalProperties", Json::Bool(false))]),
    }
}

/// A list of one call, or of more of them.
fn list_of_calls(one: bool) -> Node {
    let next = Node::Sequence(vec![literal(","), rule("ws"), rule("call")]);
    Node::Sequence(vec![
        literal("["),
        rule("ws"),
        rule("call"),
        repeat(next, 0, if one { Some(0) } else { None }),
        rule("ws"),
        literal("]"),
    ])
}

#[cfg(test)]
pub(super) mod tests {
    use std::sync::Arc;

    use super::super::live::tests::follow_with;
    use super::*;
    use crate::chat::ToolCall;
    use crate::grammar::Tags;
    use crate::grammar::tests::{describes, matches, numbers, random_text};

    fn tools() -> Vec<Json> {
        let tool = |name: &str, parameters: &str| {
            let text = format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":\"{name}\"{parameters}}}}}"
            );
            Json::parse(&text).unwrap()
        };
        vec![
            tool(
                "write",
                r#","parameters":{"type":"object","properties":{"append":{"type":"boolean"},
                "path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}"#,
            ),
            tool(
                "run",
                r#","parameters":{"type":"object","properties":{"command":{"type":"array","items":
                {"type":"string"},"minItems":1},"timeout":{"type":"integer","minimum":1,"maximum":600},
                "env":{"type":"object","additionalProperties":{"type":"string"}}},"required":["command"]}"#,
            ),
            tool(
                "run_unit",
                r#","parameters":{"type":"object","properties":{"unit":{"enum":["celsius","fahrenheit",null]},
                "value":{"type":"number"},"note":{"anyOf":[{"type":"string"},{"type":"null"}]},
                "many":{"anyOf":[{"type":"integer"},{"type":"array","items":{"type":"integer"}}]}},
                "required":["unit"]}"#,
            ),
            tool("now", ""),
            tool("any", r#","parameters":{"type":"object"}"#),
        ]
    }

    fn tagged(open: &str, named: &str, key: &str, keyed: [&str; 2], ends: [&str; 3]) -> Syntax {
        let [value, close, again] = ends.map(str::to_string);
        Syntax::Tagged {
            open: open.to_string(),
            named: named.to_string(),
            tags: Tags {
                key: key.to_string(),
                keyed: keyed.map(str::to_string),
                value,
                close,
                python: false,
                cdata: false,
                lines: named == ">",
                elements: false,
            },
            again,
        }
    }

    fn qwen_coder() -> Syntax {
        tagged(
            "<tool_call>\n<function=",
            ">",
            "<parameter=",
            [">", ">"],
            [
                "</parameter>",
                "</function>\n</tool_call>",
                "<tool_call>\n<function=",
            ],
        )
    }

    /// MiniMax M3's, where every tag has a `mark` before it.
    pub(in crate::chat::tools) fn elements(mark: &str) -> Syntax {
        let mut syntax = tagged(
            &format!("{mark}<tool_call>\n{mark}<invoke name=\""),
            "\">",
            &format!("{mark}<"),
            [">", ">"],
            [
                &format!("{mark}</"),
                &format!("{mark}</invoke>"),
                &format!("{mark}<invoke name=\""),
            ],
        );
        if let Syntax::Tagged { tags, .. } = &mut syntax {
            tags.elements = true;
        }
        syntax
    }

    /// The notations there are, each with the marker of a first call and that
    /// of a second one after it.
    fn notations() -> Vec<(Syntax, &'static str, &'static str)> {
        let json = |open: &str, list: bool| Syntax::Json {
            open: open.to_string(),
            name: "name".to_string(),
            arguments: "arguments".to_string(),
            list,
            more: false,
        };
        let named = |open: &str, between: &str, again: &str| Syntax::Named {
            open: open.to_string(),
            between: between.to_string(),
            again: again.to_string(),
        };
        vec![
            (
                json("<tool_call>", false),
                "<tool_call>",
                "\n</tool_call>\n<tool_call>",
            ),
            (json("[TOOL_CALLS]", true), "[TOOL_CALLS]", ""),
            (json("", false), "", ""),
            (
                Syntax::Json {
                    open: "<|START_ACTION|>".to_string(),
                    name: "tool_name".to_string(),
                    arguments: "parameters".to_string(),
                    list: true,
                    more: true,
                },
                "<|START_ACTION|>",
                "",
            ),
            (
                named("[TOOL_CALLS]", "[ARGS]", "[TOOL_CALLS]"),
                "[TOOL_CALLS]",
                "[TOOL_CALLS]",
            ),
            (
                named(
                    "<|section|><|call|>functions.",
                    "<|args|>",
                    "<|end|><|call|>functions.",
                ),
                "<|section|><|call|>functions.",
                "<|end|><|call|>functions.",
            ),
            (
                named(
                    "<begin>\u{fffc}<name>",
                    "<args>",
                    "<end><begin>\u{fffc}<name>",
                ),
                "<begin>call_9-a<name>",
                "<end><begin>0<name>",
            ),
            (
                named(
                    "<begin>function<sep>",
                    "```json",
                    "```<end>\n<begin>function<sep>",
                ),
                "<begin>function<sep>",
                "\n```<end>\n<begin>function<sep>",
            ),
            (qwen_coder(), "<tool_call>", "\n<tool_call>"),
            (
                tagged(
                    "<tool_call>",
                    "",
                    "<arg_key>",
                    ["</arg_key>\n<arg_value>"; 2],
                    ["</arg_value>", "</tool_call>", "<tool_call>"],
                ),
                "<tool_call>",
                "\n<tool_call>",
            ),
            (
                // Two markers before a value, and several calls between one pair.
                tagged(
                    "<calls>\n<invoke name=\"",
                    "\">",
                    "<parameter name=\"",
                    ["\" string=\"true\">", "\" string=\"false\">"],
                    ["</parameter>", "</invoke>", "<invoke name=\""],
                ),
                "<calls>",
                "\n<invoke name=\"",
            ),
            (
                tagged(
                    "<|open|>call tool=\"",
                    "\" index=\"\u{fffc}\"<|sep|>",
                    "<|open|>argument key=\"",
                    ["\" type=\"string\"<|sep|>", "\" type=\"\u{fffc}\"<|sep|>"],
                    [
                        "<|close|>argument<|sep|>",
                        "<|close|>call<|sep|>",
                        "<|open|>call tool=\"",
                    ],
                ),
                "<|open|>call tool=\"",
                "<|open|>call tool=\"",
            ),
            (
                Syntax::Python {
                    open: "<|tool_call_start|>".to_string(),
                    close: "<|tool_call_end|>".to_string(),
                },
                "<|tool_call_start|>",
                "<|tool_call_start|>",
            ),
            (Syntax::Gemma, "<|tool_call>", "<|tool_call>"),
            (
                // M3's mark is longer, which random texts would hardly ever write.
                elements("~"),
                "~<tool_call>",
                "\n~<invoke name=\"",
            ),
        ]
    }

    /// Whether `calls` are of tools that there are, with what those take.
    fn fit(calls: &[ToolCall], tools: &[Json]) -> bool {
        calls.iter().all(|call| {
            let arguments = Json::parse(&call.arguments).unwrap();
            let known = |tool: &&Json| {
                let name = tool.get("function").and_then(|tool| tool.get("name"));
                name.and_then(Json::as_str) == Some(call.name.as_str())
            };
            let tool = tools
                .iter()
                .find(known)
                .and_then(|tool| tool.get("function"));
            tool.is_some_and(|tool| match tool.get("parameters") {
                Some(parameters) => describes(parameters, &arguments),
                None => arguments == Json::Object(Vec::new()),
            })
        })
    }

    /// Whether a number with three digits in its exponent is in `text`.
    fn huge(text: &str) -> bool {
        let digits = |text: &str| text.chars().take_while(char::is_ascii_digit).count();
        let after = text
            .match_indices(['e', 'E'])
            .map(|(at, _)| &text[at + 1..]);
        after
            .map(|rest| rest.strip_prefix(['+', '-']).unwrap_or(rest))
            .any(|rest| digits(rest) == 3)
    }

    #[test]
    fn what_the_grammar_lets_through_is_read_as_calls_that_fit() {
        let tools = Arc::new(tools());
        let mut next = numbers(77);
        for (syntax, open, again) in notations() {
            // What the marker has after an id is up to the grammar.
            let held = |open: &'static str, first: bool| {
                let begun = syntax.begun(open, &tools, first, false).unwrap();
                let whole = begun.at == open.len() || open[begun.at..].contains("<name>");
                assert!(whole, "{syntax:?}: {} of {open}", begun.at);
                (&open[..begun.at], begun.grammar.unwrap())
            };
            let (open, first_grammar) = held(open, true);
            let later = Some(again).filter(|again| !again.is_empty());
            let later = later.map(|again| held(again, false));
            let (mut read, mut followed) = (0, 0);
            for _ in 0..400 {
                let written = |grammar: &Grammar, next: &mut dyn FnMut() -> u64| {
                    let text = random_text(grammar, "", &mut || next())?;
                    Some(String::from_utf8(text).unwrap())
                };
                let Some(first) = written(&first_grammar, &mut next) else {
                    continue;
                };
                let mut text = format!("{open}{first}");
                let mut least = 1;
                if let Some((again, later)) = &later {
                    let Some(second) = written(later, &mut next) else {
                        continue;
                    };
                    text.push_str(&format!("{again}{second}"));
                    least = 2;
                }
                // Half a character in an escape is no JSON.
                if text.contains("\\u") {
                    continue;
                }
                let calls = syntax.read(&text, &tools);
                let calls = calls.unwrap_or_else(|| panic!("{syntax:?} cannot read {text}"));
                // Neither is a number past what a double holds.
                if calls.iter().any(|call| call.arguments.contains("null")) && huge(&text) {
                    continue;
                }
                assert!(calls.len() >= least, "{calls:?} in {text}");
                assert!(fit(&calls, &tools), "{calls:?} in {text}");
                // Read while it is written, it is the same.
                if text.len() < 500 {
                    follow_with(&syntax, &text, &tools);
                    followed += 1;
                }
                read += 1;
            }
            assert!(read > 50 && followed > 20, "{syntax:?}: {read} {followed}");
        }
    }

    /// What a prompt ends with, for a model that has to make a call, begins one
    /// that fits.
    #[test]
    fn calls_that_a_prompt_begins_can_be_finished() {
        let tools = tools();
        let mut next = numbers(3);
        for (syntax, ..) in notations() {
            for (name, tools) in [
                (None, &tools[..]),
                (Some("run"), &tools[1..2]),
                (Some("run_unit"), &tools[2..3]),
            ] {
                let start = syntax.prefill(name);
                let begun = syntax.begun(&start, tools, true, true);
                let begun = begun.unwrap_or_else(|| panic!("{syntax:?} lost {start:?}"));
                let grammar = begun.grammar.unwrap();
                let mut read = 0;
                for _ in 0..400 {
                    if read > 20 {
                        break;
                    }
                    let rest = random_text(&grammar, &start[begun.at..], &mut next);
                    let Some(rest) = rest.map(|rest| String::from_utf8(rest).unwrap()) else {
                        continue;
                    };
                    let text = format!("{start}{rest}");
                    if text.contains("\\u") || huge(&text) {
                        continue;
                    }
                    let calls = syntax.read(&text, tools);
                    let calls = calls.unwrap_or_else(|| panic!("{syntax:?} cannot read {text}"));
                    assert!(fit(&calls, tools), "{calls:?} in {text}");
                    let named = name.is_none_or(|name| calls[0].name == name);
                    assert!(named && calls.len() == 1, "{calls:?} in {text}");
                    read += 1;
                }
                assert!(read > 10, "{syntax:?}: {read} after {start:?}");
            }
        }
        // Those of a header hold the arguments, once the name is known.
        let start = |syntax: Syntax| [None, Some("run")].map(|name| syntax.prefill(name));
        assert_eq!(
            start(Syntax::Harmony),
            [
                "<|channel|>commentary to=functions",
                "<|channel|>commentary to=functions.run <|constrain|>json<|message|>",
            ]
        );
        assert_eq!(
            start(Syntax::Inkling),
            [
                "<|message_model|>",
                "<|message_model|>run<|content_invoke_tool_json|>",
            ]
        );
        assert_eq!(start(Syntax::Muse), [" to=", " to=run<|message|>"]);
    }

    #[test]
    fn calls_are_told_by_what_they_begin_with() {
        let tools = &tools()[3..];
        let marks = |syntax: &Syntax| -> Vec<String> {
            let marks = syntax.marks(tools).into_iter();
            marks
                .map(|(mark, missing)| format!("{missing}|{mark}"))
                .collect()
        };
        let of = |open: &str| tagged(open, ">", "<p=", [">", ">"], ["</p>", "</f>", open]);
        // The first line says enough, and so does a tool's name after the last.
        let expected = [
            "|<tool_call>",
            "<tool_call>\n|<function=now",
            "<tool_call>\n|<function=any",
        ];
        assert_eq!(marks(&qwen_coder()), expected);
        let expected = [
            "|~<tool_call>",
            "~<tool_call>\n|~<invoke name=\"now",
            "~<tool_call>\n|~<invoke name=\"any",
        ];
        assert_eq!(marks(&elements("~")), expected);
        assert_eq!(marks(&of("<call name=")), ["|<call name="]);
        // Where the next line is no tag, the whole marker is needed.
        assert_eq!(marks(&of("Action:\nname=")), ["|Action:\nname="]);
        // What varies in a marker tells nothing.
        let solar = Syntax::Named {
            open: "<begin>\u{fffc}<name>".to_string(),
            between: "<args>".to_string(),
            again: "<end><begin>\u{fffc}<name>".to_string(),
        };
        assert_eq!(marks(&solar), ["|<begin>"]);
        assert_eq!(marks(&Syntax::Gemma), ["|<|tool_call>"]);
        for announced in [Syntax::Harmony, Syntax::Inkling, Syntax::Muse] {
            assert!(marks(&announced).is_empty());
        }
    }

    /// Reads the calls in `text`, an answer that a template wrote, once each of
    /// them has followed the grammar that a model's would.
    pub(in crate::chat) fn followed(
        syntax: &Syntax,
        text: &str,
        tools: &[Json],
    ) -> Result<Vec<ToolCall>, String> {
        // Follows `grammar` to its end, and returns what is after that.
        let follow = |grammar: Option<Grammar>, text: &str| -> Result<usize, String> {
            let grammar = grammar.ok_or("there is no grammar")?;
            let mut state = grammar.start();
            let mut whole = None;
            for (at, byte) in text.bytes().enumerate() {
                state = grammar.advance(&state, byte);
                if state.dead() {
                    let text = String::from_utf8_lossy(&text.as_bytes()[at..]).into_owned();
                    return whole.ok_or(format!("the grammar stops before {text:?}"));
                }
                if state.complete() {
                    whole = Some(at + 1);
                }
            }
            whole.ok_or("the text ends early".to_string())
        };
        if syntax.is_announced() {
            let (before, marker) = match syntax {
                Syntax::Harmony => ("to=functions", "<|message|>"),
                Syntax::Muse => MUSE.into(),
                _ => INKLING.into(),
            };
            let others = ["<|content_", "self<", "user<", "commentary<"];
            let mut calls = Vec::new();
            for rest in text.split(before).skip(1) {
                if others.iter().any(|other| rest.starts_with(other)) {
                    continue;
                }
                let end = follow(syntax.announced(tools), rest)?;
                let (head, held) = rest[..end].split_once(marker).ok_or("no marker")?;
                let name = head.trim_start_matches('.').split([' ', '<']).next();
                let name = name.unwrap_or_default();
                follow(syntax.arguments(tools, name), held)?;
                let call = syntax.read_announced(name, held, tools);
                calls.push(call.ok_or("it cannot be read")?);
            }
            return Ok(calls);
        }
        let marks = syntax.marks(tools);
        let places = marks
            .iter()
            .filter_map(|(mark, _)| text.find(mark.as_str()));
        let at = match syntax.open().is_empty() {
            true => text.find('{'),
            false => places.min(),
        };
        let written = &text[at.ok_or("no call begins")?..];
        let mut at = 0;
        let mut count = 0;
        while let Some(begun) = syntax.begun(&written[at..], tools, count == 0, false) {
            at += begun.at;
            at += follow(begun.grammar, &written[at..])?;
            count += 1;
        }
        let calls = syntax.read(written, tools).ok_or("it cannot be read")?;
        let lists = matches!(
            syntax,
            Syntax::Json { list: true, .. } | Syntax::Python { .. }
        );
        if count != if lists { 1 } else { calls.len() } {
            return Err(format!("{count} calls were held, and {} read", calls.len()));
        }
        // What the template says after them is not of the model.
        follow_with(syntax, &written[..at], &Arc::new(tools.to_vec()));
        Ok(calls)
    }

    /// Whether a call of `syntax` may go on with `rest` after `open`.
    fn takes_call(syntax: &Syntax, open: &str, rest: &str) -> bool {
        let begun = syntax.begun(open, &tools(), true, false).unwrap();
        matches(&begun.grammar.unwrap(), rest)
    }

    #[test]
    fn calls_that_do_not_fit_are_kept_out() {
        let qwen = qwen_coder();
        let argument =
            |name: &str, value: &str| format!("<parameter={name}>\n{value}\n</parameter>\n");
        let call = |name: &str, arguments: &[(&str, &str)]| {
            let arguments = arguments.iter().map(|(name, value)| argument(name, value));
            let arguments: String = arguments.collect();
            format!("\n<function={name}>\n{arguments}</function>\n</tool_call>")
        };
        let list = "[\"ls\", \"-la\"]";
        for (name, arguments, good) in [
            ("run", &[("command", list)][..], true),
            ("run", &[("timeout", "5"), ("command", list)], true),
            ("run", &[("command", list), ("env", "{\"A\": \"b\"}")], true),
            // A list is wanted, and none that is empty.
            ("run", &[("command", "ls -la")], false),
            ("run", &[("command", "[]")], false),
            ("run", &[("command", list), ("timeout", "601")], false),
            ("run", &[("command", list), ("command", list)], false),
            ("run", &[("command", list), ("folder", "x")], false),
            ("run", &[("timeout", "5")], false),
            ("run", &[], false),
            ("runs", &[("command", list)], false),
            ("now", &[], true),
            ("now", &[("zone", "x")], false),
            ("any", &[("whatever", "it is")], true),
            // A text may hold anything but the end of the call, and not even
            // that while something is missing.
            (
                "write",
                &[("path", "a"), ("content", "<b>\n</parameter> 1 < 2")],
                true,
            ),
            (
                "write",
                &[("path", "a</parameter>\n</function>"), ("content", "")],
                false,
            ),
            ("write", &[("path", "a")], false),
            (
                "write",
                &[("path", "a"), ("content", ""), ("append", "True")],
                true,
            ),
            (
                "write",
                &[("path", "a"), ("content", ""), ("append", "yes")],
                false,
            ),
            ("run_unit", &[("unit", "celsius"), ("note", "null")], true),
            ("run_unit", &[("unit", "kelvin")], false),
            ("run_unit", &[("unit", "null"), ("many", "[1, 2]")], true),
            ("run_unit", &[("unit", "null"), ("many", "1.5")], false),
        ] {
            let text = call(name, arguments);
            assert_eq!(takes_call(&qwen, "<tool_call>", &text), good, "{text}");
        }

        let minimax = elements("~");
        for (call, good) in [
            (
                "run\">~<command>~<item>ls~</item>~<item>-la~</item>~</command>",
                true,
            ),
            (
                "run\">~<command>~<item>ls~</item>~</command>~<env>~<A>b~</A>~</env>",
                true,
            ),
            // A list is made of items, and this one has one at least.
            ("run\">~<command>ls -la~</command>", false),
            ("run\">~<command>~</command>", false),
            ("run\">~<command>~<item>ls~</command>", false),
            ("run\">~<command>~<arg>ls~</arg>~</command>", false),
            ("run\">~<timeout>5~</timeout>", false),
            ("run\">", false),
            ("now\">", true),
            ("now\">~<zone>x~</zone>", false),
            ("any\">~<whatever>it is~</whatever>", true),
            // A text ends with its own tag, and may have others in it.
            (
                "write\">~<path>a~</path>~<content><b>~</path> 1 < 2~</content>",
                true,
            ),
            ("write\">~<path>a~</path>~<content>b~</path>", false),
            ("write\">~<path>a~</path>", false),
            ("run_unit\">~<unit>celsius~</unit>", true),
            ("run_unit\">~<unit>kelvin~</unit>", false),
        ] {
            let text = format!("\n~<invoke name=\"{call}~</invoke>");
            assert_eq!(takes_call(&minimax, "~<tool_call>", &text), good, "{text}");
        }

        let python = Syntax::Python {
            open: "<|tool_call_start|>".to_string(),
            close: "<|tool_call_end|>".to_string(),
        };
        for (call, good) in [
            ("run(command=[\"ls\", '-la'])", true),
            ("run(timeout=5, command=['ls'])", true),
            ("run(command=\"ls -la\")", false),
            ("run({\"command\": [\"ls\"]})", false),
            ("run([\"ls\"])", false),
            (
                "write(path=\"a\", content=\"say \"hi\" to\nit\", append=True)",
                true,
            ),
            ("write(path=\"a\", content=\"C:\\dir\", append=False)", true),
            ("write(path=a, content=b)", false),
            ("write(path=\"a\")", false),
            ("now(), run_unit(unit=None)", true),
            ("now(), then()", false),
        ] {
            let text = format!("[{call}]<|tool_call_end|>");
            assert_eq!(
                takes_call(&python, "<|tool_call_start|>", &text),
                good,
                "{text}"
            );
        }

        for (call, good) in [
            ("run{command:[<|\"|>ls<|\"|>,<|\"|>-la<|\"|>]}", true),
            ("run{timeout:5,command:[<|\"|>ls<|\"|>]}", true),
            ("run{command:<|\"|>ls -la<|\"|>}", false),
            ("run{command:[ls]}", false),
            ("run{}", false),
            (
                "run{command:[<|\"|>ls<|\"|>],env:{PATH:<|\"|>/bin<|\"|>}}",
                true,
            ),
            (
                "write{content:<|\"|>a \"b\" {c}<|\"|>,path:<|\"|><|\"|>}",
                true,
            ),
            ("now{}", true),
            ("later{}", false),
        ] {
            let text = format!("call:{call}<tool_call|>");
            assert_eq!(
                takes_call(&Syntax::Gemma, "<|tool_call>", &text),
                good,
                "{text}"
            );
        }

        let mistral = &notations()[4].0;
        for (rest, good) in [
            ("run[ARGS]{\"command\": [\"ls\"]}", true),
            ("run[CALL_ID]aB3[ARGS]{\"command\": [\"ls\"]}", true),
            ("run {\"command\": [\"ls\"]}", false),
            ("run[ARGS]{\"command\": \"ls\"}", false),
            (
                "run_unit[ARGS]{\"unit\": \"celsius\", \"value\": 2.5}",
                true,
            ),
            ("run_units[ARGS]{\"unit\": \"celsius\"}", false),
        ] {
            assert_eq!(takes_call(mistral, "[TOOL_CALLS]", rest), good, "{rest}");
        }
    }

    #[test]
    fn announced_calls_are_held_from_their_name_on() {
        let tools = tools();
        let harmony = Syntax::Harmony.announced(&tools).unwrap();
        let inkling = Syntax::Inkling.announced(&tools).unwrap();
        let command = "{\"command\": [\"ls\"]}";
        for (text, good) in [
            (" <|constrain|>json<|message|>", true),
            (" json<|message|>", true),
            ("<|channel|>commentary <|constrain|>json<|message|>", true),
            ("<|channel|>commentary<|message|>", true),
            ("<|message|>", true),
            ("ner<|message|>", false),
            ("<|end|>", false),
        ] {
            let text = format!(".run{text}{command}");
            assert_eq!(matches(&harmony, &text), good, "{text}");
            assert!(!matches(&harmony, &text.replace("[\"ls\"]", "\"ls\"")));
            assert!(!matches(&harmony, &text.replacen("run", "walk", 1)));
        }
        let text =
            format!("run<|content_invoke_tool_json|>{{\"name\":\"run\",\"args\":{command}}}");
        assert!(matches(&inkling, &text));
        assert!(!matches(&inkling, &text.replacen("run", "now", 1)));
        assert!(!matches(&inkling, &text.replace("[\"ls\"]", "\"ls\"")));
        // With the name known, the arguments alone.
        let arguments = Syntax::Harmony.arguments(&tools, "run").unwrap();
        assert!(matches(&arguments, command) && !matches(&arguments, "{}"));
        assert!(Syntax::Harmony.arguments(&tools, "walk").is_none());
        // In Muse's, both have the call between its tags.
        let muse = Syntax::Muse.announced(&tools).unwrap();
        let arguments = Syntax::Muse.arguments(&tools, "run").unwrap();
        let tags = |name: &str, value: &str| {
            format!(
                "<atem:function_calls>\n<atem:invoke name=\"{name}\">\n\
                 <atem:parameter name=\"command\">{value}</atem:parameter>\n\
                 </atem:invoke>\n</atem:function_calls>"
            )
        };
        for (to, name, value, good) in [
            ("run", "run", "[\"ls\"]", true),
            ("run", "run", "ls", false),
            ("run", "now", "[\"ls\"]", false),
            ("walk", "walk", "[\"ls\"]", false),
        ] {
            let text = tags(name, value);
            let whole = format!("{to}<|message|>{text}");
            assert_eq!(matches(&muse, &whole), good, "{whole}");
            assert_eq!(matches(&arguments, &text), good, "{text}");
        }
        let arguments = Syntax::Inkling.arguments(&tools, "run").unwrap();
        assert!(matches(&arguments, &text[text.find('{').unwrap()..]));
    }
}
