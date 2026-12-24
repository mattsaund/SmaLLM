//! Tool calls: how a model writes them, and reading them back.
//!
//! Every family of models writes a call in its own way. How a model does is
//! learned from its template, by having it write a call with a name and
//! arguments known beforehand. What is around them is the syntax. Most are
//! one of a few kinds:
//!
//! - A JSON object with the name and the arguments, between two markers, or
//!   a list of them (Qwen, Llama, Granite, Nemotron).
//! - The name, a marker and the arguments as JSON (DeepSeek, Mistral, Kimi).
//! - A marker before the name and each argument (LFM3, Qwen3-Coder, GLM), or
//!   a tag with the name of the argument (MiniMax M3), see `elements.rs`.
//! - A list of calls as Python writes them (LFM2).
//! - A notation of its own (Gemma 4).
//!
//! gpt-oss, Inkling and Muse name the tool in the header of a message, which
//! `generate/channels.rs` reads.
//!
//! A model whose template knows no tools is told about them in plain words,
//! and asked to write calls as Qwen does.
//!
//! From its marker on, a call is held to the tools there are and to what they
//! take, see `held.rs`. `live.rs` reads calls while they are written.

mod elements;
mod held;
mod live;

pub use held::Begun;
#[cfg(test)]
pub(super) use held::tests::followed;
pub use live::Live;

use std::sync::LazyLock;

use super::{Message, Role, ToolCall, Vocabulary};
use crate::grammar::{ANY_WORD, NO_TEXTS, Tags, is_word, kind_of, takes};
use crate::json::Json;

/// What the calls that syntax is learned from hold.
pub(super) const PROBE_NAME: &str = "probe_function";
pub(super) const PROBE_KEYS: [&str; 2] = ["probe_first", "probe_second"];
pub(super) const PROBE_TEXT: &str = "probe text";
const PROBE_NUMBER: &str = "70421";

/// Markers of a call in the generic syntax.
const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

/// How a model writes tool calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Syntax {
    /// A JSON object that holds the name and the arguments, or a list of
    /// such objects, after a marker. Llama's marker is empty.
    Json {
        open: String,
        name: String,
        arguments: String,
        list: bool,
        /// The objects say more of a call than that, such as its id.
        more: bool,
    },
    /// The name and the arguments as JSON, with a marker between them.
    Named {
        open: String,
        between: String,
        /// What comes between two calls.
        again: String,
    },
    /// Markers before the name and each argument.
    Tagged {
        open: String,
        /// After the name.
        named: String,
        tags: Tags,
        /// Between the end of a call and the name of the next one.
        again: String,
    },
    /// Calls as Python writes them, in a list between two markers.
    Python { open: String, close: String },
    /// Gemma 4's `call:name{key:value}`.
    Gemma,
    /// In the header of a message, as in `to=functions.name` (gpt-oss).
    Harmony,
    /// In the header as well, the name alone (Inkling).
    Inkling,
    /// In a message to the tool, as in `to=name`, which holds the call between
    /// tags of its own (Muse).
    Muse,
}

/// What a message of gpt-oss that calls a tool says before its name, as the
/// model writes it by itself.
const HARMONY: &str = "<|channel|>commentary to=functions";
/// What it has between the name and the arguments.
const HARMONY_NAMED: &str = " <|constrain|>json<|message|>";
/// The markers around a name in Inkling's.
const INKLING: [&str; 2] = ["<|message_model|>", "<|content_invoke_tool_json|>"];
/// The markers around a name in the header of Muse's.
const MUSE: [&str; 2] = [" to=", "<|message|>"];

/// How a message of Muse to a tool has the call. Meta calls the tags ATEM.
static ATEM: LazyLock<Syntax> = LazyLock::new(|| Syntax::Tagged {
    open: "<atem:function_calls>\n<atem:invoke name=\"".to_string(),
    named: "\">".to_string(),
    tags: Tags {
        key: "<atem:parameter name=\"".to_string(),
        keyed: ["\">".to_string(), "\">".to_string()],
        value: "</atem:parameter>".to_string(),
        close: "</atem:invoke>\n</atem:function_calls>".to_string(),
        python: false,
        cdata: false,
        lines: false,
        elements: false,
    },
    again: String::new(),
});

/// The tool that syntax is learned with.
pub(super) fn probe_tool() -> Json {
    let parameters = Json::object([
        ("type", Json::string("object")),
        (
            "properties",
            Json::object([
                (PROBE_KEYS[0], property("string")),
                (PROBE_KEYS[1], property("integer")),
            ]),
        ),
        ("required", Json::Array(vec![Json::string(PROBE_KEYS[0])])),
    ]);
    Json::object([
        ("type", Json::string("function")),
        (
            "function",
            Json::object([
                ("name", Json::string(PROBE_NAME)),
                ("description", Json::string("probe description")),
                ("parameters", parameters),
            ]),
        ),
    ])
}

fn property(kind: &str) -> Json {
    Json::object([
        ("type", Json::string(kind)),
        ("description", Json::string("probe property")),
    ])
}

/// A call with a list, and with a text that has characters of XML in it.
pub(super) fn probe_values() -> ToolCall {
    let mut call = probe_call(0);
    let key = PROBE_KEYS[0];
    call.arguments = format!("{{\"probe_list\": [\"probe\"], \"{key}\": \"<probe>\"}}");
    call
}

/// A call of that tool.
pub(super) fn probe_call(index: usize) -> ToolCall {
    ToolCall {
        id: format!("probe000{index}"),
        name: PROBE_NAME.to_string(),
        arguments: format!(
            "{{\"{}\": \"{PROBE_TEXT}\", \"{}\": {PROBE_NUMBER}}}",
            PROBE_KEYS[0], PROBE_KEYS[1]
        ),
    }
}

impl Syntax {
    /// Learns from `text`, what a template writes for [`probe_values`].
    pub(super) fn learn_values(&mut self, text: &str) {
        if let Syntax::Tagged { tags, .. } = self {
            tags.python = text.contains("['probe']");
            tags.cdata = text.contains(&format!("{}<probe>{}", CDATA[0], CDATA[1]));
        }
    }

    /// The syntax that a model without one is asked to use.
    pub fn generic() -> Syntax {
        Syntax::Json {
            open: OPEN.to_string(),
            name: "name".to_string(),
            arguments: "arguments".to_string(),
            list: false,
            more: false,
        }
    }

    /// Learns the syntax from what a template writes: a conversation that
    /// ends in one call, one that ends in two, and one that ends in a plain
    /// answer.
    pub(super) fn learn(one: &str, two: &str, plain: &str) -> Option<Syntax> {
        // The answer starts where the conversations part. If that is inside
        // a tag, it is where the tag starts.
        let same = one.bytes().zip(plain.bytes());
        let mut start = same.take_while(|(a, b)| a == b).count();
        while !one.is_char_boundary(start) {
            start -= 1;
        }
        for (open, close) in [('<', '>'), ('[', ']')] {
            if let Some(tag) = one[..start].rfind(open) {
                if !one[tag..start].contains(close) {
                    start = tag;
                }
            }
        }
        let mut tail = one
            .bytes()
            .rev()
            .zip(plain.bytes().rev())
            .take_while(|(a, b)| a == b)
            .count();
        while !one.is_char_boundary(one.len() - tail) {
            tail -= 1;
        }
        let turn = &one[start..one.len().saturating_sub(tail).max(start)];
        let name_at = turn.find(PROBE_NAME)?;
        // Reasoning that the template writes by itself is no marker.
        let marker = |text: &str| {
            let text = text.rsplit("</think>").next().unwrap_or(text);
            let text = text.rsplit("END_THINKING|>").next().unwrap_or(text);
            text.trim().to_string()
        };
        // Where the names are in the conversation with two calls.
        let after_calls = two.get(start..).unwrap_or_default();
        let names = after_calls.match_indices(PROBE_NAME);
        let names: Vec<usize> = names.map(|(at, _)| at).collect();
        // What comes after `length` bytes of the first call there, up to the
        // name of the second.
        let up_to_second = |length: usize| match names[..] {
            [first, second, ..] => {
                let text = after_calls.get(first + length..second);
                text.map(marker).unwrap_or_default()
            }
            _ => String::new(),
        };
        if turn.contains(&format!("to=functions.{PROBE_NAME}")) {
            return Some(Syntax::Harmony);
        }
        if turn.contains(INKLING[1]) {
            return Some(Syntax::Inkling);
        }
        if turn.contains(&format!("{}<atem:function_calls>", MUSE[1])) {
            return Some(Syntax::Muse);
        }
        if turn.contains(&format!("call:{PROBE_NAME}{{")) {
            return Some(Syntax::Gemma);
        }
        let name_end = name_at + PROBE_NAME.len();
        // JSON that holds the name and the arguments, or the arguments alone.
        let is_arguments = |value: &Json| {
            value.get(PROBE_KEYS[0]).and_then(Json::as_str) == Some(PROBE_TEXT)
                && value.get(PROBE_KEYS[1]).is_some()
        };
        for (at, _) in turn.match_indices(['{', '[']) {
            let Ok((value, length)) = Json::parse_prefix(&turn[at..]) else {
                continue;
            };
            let call = match &value {
                Json::Array(items) => items.first(),
                other => Some(other),
            };
            if let Some(Json::Object(members)) = call {
                let key = |test: &dyn Fn(&Json) -> bool| {
                    let found = members.iter().find(|(_, value)| test(value));
                    found.map(|(key, _)| key.clone())
                };
                let name = key(&|value| value.as_str() == Some(PROBE_NAME));
                let arguments = key(&is_arguments);
                if let (Some(name), Some(arguments)) = (name, arguments) {
                    return Some(Syntax::Json {
                        open: marker(&turn[..at]),
                        list: matches!(value, Json::Array(_)),
                        more: members.len() > 2,
                        name,
                        arguments,
                    });
                }
            }
            if is_arguments(&value) && at >= name_end {
                // The marker may have the call's id or number in front.
                let between = marker(&turn[name_end..at]);
                let between = match between.rfind("probe0000") {
                    Some(id) => between[id + "probe0000".len()..].to_string(),
                    None => between,
                };
                let numbered = between.trim_start_matches(|c: char| c == ':' || c.is_ascii_digit());
                let between = match numbered.starts_with('<') {
                    true => numbered.to_string(),
                    false => between,
                };
                // Solar has the call's id before the name.
                let varying = |marker: String| {
                    let id = |text: String, id: &str| text.replace(id, &ANY_WORD.to_string());
                    ["probe0000", "probe0001"].into_iter().fold(marker, id)
                };
                let open = varying(marker(&turn[..name_at]));
                // Without markers there is nothing to find a call by.
                return (!open.is_empty() && !between.is_empty()).then_some(Syntax::Named {
                    open,
                    between,
                    again: varying(up_to_second(at + length - name_at)),
                });
            }
        }
        // Keys and values that are not JSON.
        let after = &turn[name_end..];
        let key = |index: usize| after.find(PROBE_KEYS[index]);
        let (first, second) = (key(0)?, key(1)?);
        let (text, number) = (after.find(PROBE_TEXT)?, after.find(PROBE_NUMBER)?);
        let first_end = first + PROBE_KEYS[0].len();
        let second_end = second + PROBE_KEYS[1].len();
        let text_end = text + PROBE_TEXT.len();
        if !(first_end <= text && text_end <= second && second_end <= number) {
            return None;
        }
        if after.starts_with('(') && after[first_end..].starts_with('=') {
            let open = marker(turn[..name_at].trim_end().trim_end_matches('['));
            let end = &after[number + PROBE_NUMBER.len()..];
            let close = marker(end.trim_start().trim_start_matches([')', ']']));
            return (!open.is_empty()).then_some(Syntax::Python { open, close });
        }
        // Tags that have the names of the arguments.
        if let Some(mark) = element_mark(after) {
            return Some(Syntax::of_elements(
                marker(&turn[..name_at]),
                after,
                &up_to_second(name_end - name_at),
                &mark,
            ));
        }
        // From the end of the name to that of the next marker.
        let before_key = marker(&after[..first]);
        let mut keyed = [
            marker(&after[first_end..text]),
            marker(&after[second_end..number]),
        ];
        if keyed[0].contains("\"string\"") {
            // Kimi K3 names the type of each value.
            keyed[1] = keyed[1].replace("\"number\"", &format!("\"{ANY_WORD}\""));
        }
        let number_end = number + PROBE_NUMBER.len();
        let to_next_key = marker(&after[text_end..second]);
        let to_next_call = up_to_second(name_end - name_at + number_end);
        let to_end = marker(&after[number_end..]);
        // A value ends with what the marker before the next key and the one
        // after the last value have in common, and a call with what the ways
        // to go on after it have.
        let value = same_tags(&to_next_key, &to_end).to_string();
        let key = to_next_key[value.len()..].trim().to_string();
        let end = match to_next_call.is_empty() {
            true => to_end.as_str(),
            false => same_tags(&to_next_call, &to_end),
        };
        let close = end.get(value.len()..)?.trim().to_string();
        let again = to_next_call.get(end.len()..).unwrap_or_default();
        let lines = after[..text].ends_with('\n') && after[text_end..].starts_with('\n');
        // The next call may have another number in its marker.
        let named = before_key.strip_suffix(&key)?.trim();
        let second_named = names.get(1).and_then(|at| {
            let next = &after_calls[at + PROBE_NAME.len()..];
            marker(&next[..next.find(PROBE_KEYS[0])?])
                .strip_suffix(&key)
                .map(|named| named.trim().to_string())
        });
        let syntax = Syntax::Tagged {
            open: marker(&turn[..name_at]),
            named: varying(named, second_named.as_deref().unwrap_or(named)),
            tags: Tags {
                key,
                keyed,
                value,
                close,
                python: false,
                cdata: false,
                lines,
                elements: false,
            },
            again: again.trim().to_string(),
        };
        // Without markers there is nothing to find a call by, and a marker
        // that has a key in it is different for each call.
        let Syntax::Tagged { open, tags, .. } = &syntax else {
            return None;
        };
        let usable = |marker: &String| {
            !marker.is_empty() && !PROBE_KEYS.iter().any(|key| marker.contains(key))
        };
        let markers = [open, &tags.key, &tags.keyed[0], &tags.value];
        let good = markers.into_iter().all(usable);
        good.then_some(syntax)
    }

    /// The syntax of calls whose arguments are elements, with `mark` before
    /// every tag. `open` is what comes before the name of the first, `one` what
    /// follows it to the end of the answer, and `two` that up to the name of
    /// another.
    fn of_elements(open: String, one: &str, two: &str, mark: &str) -> Syntax {
        // The mark may look like the end of a tag. One character does not.
        const MARK: &str = "\u{e000}";
        let swap = |text: &str, from: &str, to: &str| match mark.is_empty() {
            true => text.trim().to_string(),
            false => text.trim().replace(from, to),
        };
        let after = |text: &str| {
            let last = format!("{mark}</{}>", PROBE_KEYS[1]);
            let after = text.split_once(last.as_str()).map(|(_, after)| after);
            swap(after.unwrap_or_default(), mark, MARK)
        };
        let (to_end, to_next_call) = (after(one), after(two));
        let close = match to_next_call.is_empty() {
            true => to_end.as_str(),
            false => same_tags(&to_next_call, &to_end),
        };
        let again = to_next_call.get(close.len()..).unwrap_or_default();
        let named = one.split(&format!("{mark}<{}>", PROBE_KEYS[0])).next();
        Syntax::Tagged {
            open,
            named: named.unwrap_or_default().trim().to_string(),
            tags: Tags {
                key: format!("{mark}<"),
                keyed: [">", ">"].map(str::to_string),
                value: format!("{mark}</"),
                close: swap(close, MARK, mark),
                python: false,
                cdata: false,
                lines: false,
                elements: true,
            },
            again: swap(again, MARK, mark),
        }
    }

    /// The syntax of a model whose template shows the tools there are, but
    /// cannot write calls. Its vocabulary gives it away.
    pub(super) fn of_vocabulary(vocabulary: &dyn Vocabulary) -> Syntax {
        if vocabulary.has("<|tool_call_start|>") {
            return Syntax::Python {
                open: "<|tool_call_start|>".to_string(),
                close: "<|tool_call_end|>".to_string(),
            };
        }
        if vocabulary.has("<|tool_call|>") {
            return Syntax::Json {
                open: "<|tool_call|>".to_string(),
                name: "name".to_string(),
                arguments: "arguments".to_string(),
                list: true,
                more: false,
            };
        }
        Syntax::generic()
    }

    /// Writes calls, for a template that cannot: pieces of text, and whether
    /// each is markup.
    pub(super) fn write(&self, calls: &[ToolCall]) -> Vec<(String, bool)> {
        let mut pieces = Vec::new();
        match self {
            Syntax::Python { open, close } => {
                pieces.push((format!("{open}["), true));
                let calls: Vec<String> = calls.iter().map(python_call).collect();
                pieces.push((calls.join(", "), false));
                pieces.push((format!("]{close}"), true));
            }
            Syntax::Json {
                open, list: true, ..
            } => {
                pieces.push((open.clone(), true));
                let calls: Vec<String> = calls.iter().map(json_call).collect();
                pieces.push((format!("[{}]", calls.join(", ")), false));
            }
            _ => {
                for (index, call) in calls.iter().enumerate() {
                    let line = if index > 0 { "\n" } else { "" };
                    pieces.push((format!("{line}{OPEN}\n"), true));
                    pieces.push((json_call(call), false));
                    pieces.push((format!("\n{CLOSE}"), true));
                }
            }
        }
        pieces
    }

    /// What a call starts with. Empty for Llama's bare objects, and for
    /// calls that a header announces.
    pub fn open(&self) -> &str {
        match self {
            Syntax::Json { open, .. }
            | Syntax::Named { open, .. }
            | Syntax::Tagged { open, .. }
            | Syntax::Python { open, .. } => open,
            Syntax::Gemma => "<|tool_call>",
            Syntax::Harmony | Syntax::Inkling | Syntax::Muse => "",
        }
    }

    /// What tells that a call begins, each with what is missing before it.
    /// The first of several tags says enough. Where the line before a name
    /// says so as well, a model may leave out the first one.
    pub fn marks(&self, tools: &[Json]) -> Vec<(String, String)> {
        let open = self.open();
        let is_tag = |line: &str| match self {
            Syntax::Tagged { tags, .. } if tags.elements => line.starts_with(&tags.key),
            _ => line.starts_with('<'),
        };
        let line = open.find('\n').filter(|at| is_tag(&open[at + 1..]));
        let end = line.or(open.find(ANY_WORD)).unwrap_or(open.len());
        let mut marks = vec![(open[..end].to_string(), String::new())];
        if let (Syntax::Tagged { .. }, Some(line)) = (self, open.rfind('\n')) {
            let (missing, line) = open.split_at(line + 1);
            let names = tools.iter().filter_map(name_of);
            let marks_of = names.map(|name| (format!("{line}{name}"), missing.to_string()));
            marks.extend(marks_of.filter(|_| is_tag(line)));
        }
        marks.retain(|(mark, _)| !mark.is_empty());
        marks
    }

    /// Whether calls are announced by the header of a message.
    pub fn is_announced(&self) -> bool {
        matches!(self, Syntax::Harmony | Syntax::Inkling | Syntax::Muse)
    }

    /// Whether `text`, the text of a control token, is part of how calls are
    /// written.
    pub fn uses(&self, text: &str) -> bool {
        let within = |marker: &str| marker.contains(text);
        match self {
            Syntax::Json { open, .. } => within(open),
            Syntax::Python { open, close } => within(open) || within(close),
            Syntax::Named {
                open,
                between,
                again,
            } => within(open) || within(between) || within(again),
            Syntax::Tagged {
                open,
                named,
                tags,
                again,
            } => {
                let [text, other] = &tags.keyed;
                let mut markers = [
                    open,
                    named,
                    &tags.key,
                    text,
                    other,
                    &tags.value,
                    &tags.close,
                    again,
                ]
                .into_iter();
                markers.any(|marker| within(marker))
            }
            Syntax::Gemma => ["<|tool_call>", "<tool_call|>", "<|\"|>"].contains(&text),
            Syntax::Harmony | Syntax::Inkling => false,
            Syntax::Muse => ATEM.uses(text),
        }
    }

    /// The beginning of a call, for a model that has to make one: of the
    /// tool `name`, or of any.
    pub fn prefill(&self, name: Option<&str>) -> String {
        let name = name.unwrap_or_default();
        match self {
            Syntax::Json {
                open,
                name: key,
                arguments,
                list,
                ..
            } => {
                let list = if *list { "[" } else { "" };
                let line = if open.ends_with('>') { "\n" } else { "" };
                let line = if list.is_empty() { line } else { "" };
                let start = format!("{open}{line}{list}{{\"{key}\": \"");
                match name.is_empty() {
                    true => start,
                    false => format!("{start}{name}\", \"{arguments}\": "),
                }
            }
            Syntax::Named { open, between, .. } => {
                // The model gives a call its id. One that is made here can be
                // any.
                let begun = open.split(ANY_WORD).next().unwrap_or_default();
                match name.is_empty() {
                    true => begun.to_string(),
                    false => format!("{open}{name}{between}").replace(ANY_WORD, &new_id()),
                }
            }
            Syntax::Tagged { open, named, .. } => match name.is_empty() {
                true => open.clone(),
                // Up to the first argument, which the model chooses.
                false => format!("{open}{name}{named}").replace(ANY_WORD, "1"),
            },
            Syntax::Python { open, .. } => match name.is_empty() {
                true => format!("{open}["),
                false => format!("{open}[{name}("),
            },
            Syntax::Gemma => match name.is_empty() {
                true => "<|tool_call>call:".to_string(),
                false => format!("<|tool_call>call:{name}{{"),
            },
            Syntax::Harmony if name.is_empty() => HARMONY.to_string(),
            Syntax::Harmony => format!("{HARMONY}.{name}{HARMONY_NAMED}"),
            Syntax::Inkling if name.is_empty() => INKLING[0].to_string(),
            Syntax::Inkling => format!("{}{name}{}", INKLING[0], INKLING[1]),
            Syntax::Muse if name.is_empty() => MUSE[0].to_string(),
            Syntax::Muse => format!("{}{name}{}", MUSE[0], MUSE[1]),
        }
    }

    /// Reads the calls in `text`, which starts with the first one. Nothing
    /// if it holds none, or what it holds cannot be read.
    pub fn read(&self, text: &str, tools: &[Json]) -> Option<Vec<ToolCall>> {
        let mut calls = Vec::new();
        match self {
            Syntax::Json {
                open,
                name,
                arguments,
                ..
            } => {
                let mut rest = skip(text, open).unwrap_or(text).trim_start();
                // Llama marks code, and the calls it makes by itself.
                rest = rest.strip_prefix("<|python_tag|>").unwrap_or(rest);
                loop {
                    rest = rest.trim_start_matches(['\n', ' ', ',', ';']);
                    let Ok((value, length)) = Json::parse_prefix(rest) else {
                        break;
                    };
                    let found = match value {
                        Json::Array(items) => items,
                        other => vec![other],
                    };
                    for call in found {
                        let called = call.get(name).and_then(Json::as_str)?;
                        let given = call.get(arguments);
                        // Models mix up the two common names.
                        let given = given
                            .or(call.get("arguments"))
                            .or(call.get("parameters"))
                            .cloned();
                        let given = match given {
                            Some(Json::String(text)) => Json::parse(&text).ok()?,
                            Some(other) => other,
                            None => Json::Object(Vec::new()),
                        };
                        calls.push(new_call(called, &given));
                    }
                    // Another call may follow, with its own marker or as the
                    // next of several objects.
                    rest = rest[length..].trim_start();
                    match skip_anywhere(rest, open) {
                        Some(after) => rest = after,
                        None if rest.starts_with(['{', ',', ';']) => {}
                        None => break,
                    }
                }
            }
            Syntax::Named {
                open,
                between,
                again,
            } => {
                let mut rest = skip(text, open)?;
                loop {
                    let (name, after) = split(rest, between)?;
                    let after = after.trim_start();
                    let (value, length) = Json::parse_prefix(after).ok()?;
                    calls.push(new_call(called(name, tools), &value));
                    rest = after[length..].trim_start();
                    match skip(rest, again) {
                        Some(after) if !again.is_empty() => rest = after,
                        _ => break,
                    }
                }
            }
            Syntax::Tagged {
                open,
                named,
                tags,
                again,
            } => {
                let mut rest = skip(text, open)?;
                loop {
                    let after = if tags.elements {
                        let (name, after) = name_before(rest, named)?;
                        let takes = parameters(tools, name);
                        let (arguments, after) = elements::read(after, tags, takes, false)?;
                        calls.push(new_call(name, &Json::parse(&arguments).ok()?));
                        after
                    } else {
                        let call = Tagged::read(rest, named, tags)?;
                        let members = call.arguments.iter().map(|&(key, value, _)| {
                            let value = value_of(tools, call.name, key, plain(value, tags));
                            (key.to_string(), value)
                        });
                        calls.push(new_call(call.name, &Json::Object(members.collect())));
                        call.rest
                    };
                    // The name of the next one follows its marker, or one that
                    // opens the calls anew.
                    let after = after.unwrap_or_default();
                    let next = Some(again).filter(|again| !again.is_empty());
                    let next = next.and_then(|again| skip(after, again));
                    match next.or_else(|| skip_anywhere(after, open)) {
                        Some(next) => rest = next,
                        None => break,
                    }
                }
            }
            Syntax::Python { open, .. } => {
                let mut rest = skip(text, open).unwrap_or(text).trim_start();
                rest = rest.strip_prefix('[').unwrap_or(rest);
                loop {
                    let mut reader = Literals::new(rest, Style::Python);
                    let call = reader.call()?;
                    calls.push(call);
                    rest = rest[reader.pos..].trim_start();
                    // Another one, or another list of them.
                    let next = rest.strip_prefix(',');
                    match next.or_else(|| skip_anywhere(rest, &format!("{open}["))) {
                        Some(after) => rest = after.trim_start(),
                        None => break,
                    }
                }
            }
            Syntax::Gemma => {
                let mut rest = text;
                while let Some((_, after)) = split(rest, "call:") {
                    let mut reader = Literals::new(after, Style::Gemma);
                    reader.pos = after.find('{')?;
                    let name = after[..reader.pos].trim();
                    let arguments = reader.value(0)?;
                    calls.push(new_call(name, &arguments));
                    rest = &after[reader.pos..];
                }
            }
            Syntax::Harmony | Syntax::Inkling | Syntax::Muse => return None,
        }
        (!calls.is_empty()).then_some(calls)
    }

    /// Reads a call that a header announced: `text` for the tool `name`.
    pub fn read_announced(&self, name: &str, text: &str, tools: &[Json]) -> Option<ToolCall> {
        if *self == Syntax::Muse {
            // The message holds one call, with the name in it.
            return ATEM.read(text, tools)?.into_iter().next();
        }
        let value = Json::parse(text.trim()).ok()?;
        // Inkling writes the name once more, next to the arguments.
        let arguments = match (value.get("name"), value.get("args")) {
            (Some(_), Some(arguments)) => arguments,
            _ => &value,
        };
        Some(new_call(name, arguments))
    }
}

/// A call with an id of its own.
pub fn new_call(name: &str, arguments: &Json) -> ToolCall {
    ToolCall {
        id: new_id(),
        name: name.to_string(),
        arguments: arguments.to_text(),
    }
}

/// An id that no other call has. Nine letters and digits are what the
/// strictest template asks for.
fn new_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let time = SystemTime::now().duration_since(UNIX_EPOCH);
    let mut seed = time.map_or(0, |time| time.as_nanos() as u64);
    seed ^= NEXT
        .fetch_add(1, Ordering::Relaxed)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut id = String::new();
    for _ in 0..9 {
        seed = (seed ^ (seed >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let letters = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
        id.push(char::from(letters[(seed >> 40) as usize % letters.len()]));
    }
    id
}

/// The name of a tool.
fn name_of(tool: &Json) -> Option<&str> {
    let tool = tool.get("function").unwrap_or(tool);
    tool.get("name").and_then(Json::as_str)
}

/// The name in `text`, which may have an id or a number after it.
fn called<'t>(text: &'t str, tools: &[Json]) -> &'t str {
    let text = text.trim();
    let known = |name: &&str| text.starts_with(name);
    let longest = tools.iter().filter_map(name_of).filter(known);
    let ends = |name: &str| !text[name.len()..].starts_with(is_word);
    let known = longest.filter(|name| ends(name)).map(str::len).max();
    let end = known.or_else(|| text.find(['[', '<', ':', '\n']));
    &text[..end.unwrap_or(text.len())]
}

/// A call as a JSON object.
fn json_call(call: &ToolCall) -> String {
    let name = Json::string(call.name.as_str()).to_text();
    format!("{{\"name\": {name}, \"arguments\": {}}}", call.arguments)
}

/// A call as Python writes it.
fn python_call(call: &ToolCall) -> String {
    fn value(json: &Json) -> String {
        match json {
            Json::Null => "None".to_string(),
            Json::Bool(true) => "True".to_string(),
            Json::Bool(false) => "False".to_string(),
            Json::Array(items) => {
                let items: Vec<String> = items.iter().map(value).collect();
                format!("[{}]", items.join(", "))
            }
            Json::Object(members) => {
                let members = members.iter().map(|(name, json)| {
                    let name = Json::string(name.as_str()).to_text();
                    format!("{name}: {}", value(json))
                });
                format!("{{{}}}", members.collect::<Vec<_>>().join(", "))
            }
            other => other.to_text(),
        }
    }
    let arguments = match Json::parse(&call.arguments) {
        Ok(Json::Object(members)) => members,
        _ => Vec::new(),
    };
    let arguments = arguments.iter();
    let arguments = arguments.map(|(name, json)| format!("{name}={}", value(json)));
    let arguments: Vec<String> = arguments.collect();
    format!("{}({})", call.name, arguments.join(", "))
}

/// A tool's parameters, by its name.
pub fn parameters<'t>(tools: &'t [Json], name: &str) -> Option<&'t Json> {
    tools
        .iter()
        .filter_map(|tool| tool.get("function"))
        .find(|function| function.get("name").and_then(Json::as_str) == Some(name))
        .and_then(|function| function.get("parameters"))
}

/// A call between markers, as far as it is written.
struct Tagged<'t> {
    name: &'t str,
    /// The arguments: keys, values, and whether each value is whole. Only the
    /// last may not be.
    arguments: Vec<(&'t str, &'t str, bool)>,
    /// What follows the call, once that has ended.
    rest: Option<&'t str>,
}

impl<'t> Tagged<'t> {
    /// Reads `text`, which starts with the name. Nothing while that is not
    /// whole.
    fn read(text: &'t str, named: &str, tags: &Tags) -> Option<Tagged<'t>> {
        let text = text.trim_start();
        let end = text.find(['>', '"', '\n', '<', '('])?;
        let mut call = Tagged {
            name: text[..end].trim(),
            arguments: Vec::new(),
            rest: None,
        };
        let mut after = skip(&text[end..], named).unwrap_or(&text[end..]);
        // A value ends where another argument begins, or the call ends. It may
        // hold the marker of its end otherwise.
        let next = format!("{}{}", tags.value, tags.key);
        let close = format!("{}{}", tags.value, tags.close);
        while let Some(argument) = skip(after, &tags.key) {
            let ways = tags.keyed.iter().filter_map(|keyed| split(argument, keyed));
            let Some((key, value)) = ways.min_by_key(|(key, _)| key.len()) else {
                return Some(call);
            };
            let ends = [&next, &close].into_iter();
            let ends = ends.filter_map(|marker| split(value, marker));
            let Some(given) = ends.map(|(given, _)| given).min_by_key(|given| given.len()) else {
                // What may be a marker is no value.
                let clear = [&next, &close].map(|marker| clear_of(value, marker));
                let clear = clear.into_iter().min().unwrap_or(value.len());
                call.arguments.push((key.trim(), &value[..clear], false));
                return Some(call);
            };
            call.arguments.push((key.trim(), given, true));
            after = skip(&value[given.len()..], &tags.value)?;
        }
        call.rest = skip(after, &tags.close);
        Some(call)
    }
}

/// The name that `text` starts with, and what follows it after the marker
/// `named`. Nothing while that is not whole.
fn name_before<'t>(text: &'t str, named: &str) -> Option<(&'t str, &'t str)> {
    let (name, after) = split(text, named)?;
    Some((name.trim(), after))
}

/// What stands before every tag of a call, if its arguments are tags with their
/// names. `call` is what a template writes after the name of [`probe_call`].
fn element_mark(call: &str) -> Option<String> {
    let key = PROBE_KEYS[0];
    let (before, _) = call.split_once(&format!("<{key}>"))?;
    let (value, _) = call.split_once(&format!("</{key}>"))?;
    let same = before.chars().rev().zip(value.chars().rev());
    let mark: Vec<char> = same.take_while(|(a, b)| a == b).map(|(a, _)| a).collect();
    let mark: String = mark.into_iter().rev().collect();
    let other = format!("{mark}</{}>", PROBE_KEYS[1]);
    call.contains(&other).then(|| mark.trim().to_string())
}

/// What stands around a text with characters that XML has a use for.
const CDATA: [&str; 2] = ["<![CDATA[", "]]>"];

/// A value without what stands around it: the line ends where values have lines
/// of their own, and XML's marks for a text that is no XML.
fn plain<'t>(value: &'t str, tags: &Tags) -> &'t str {
    let marked = value.trim().strip_prefix(CDATA[0]).filter(|_| tags.cdata);
    if let Some(text) = marked.and_then(|text| text.strip_suffix(CDATA[1])) {
        return text;
    }
    if !tags.lines {
        return value;
    }
    let value = value.strip_prefix('\n').unwrap_or(value);
    value.strip_suffix('\n').unwrap_or(value)
}

/// What two markers begin with alike, up to the end of a tag.
fn same_tags<'m>(a: &'m str, b: &str) -> &'m str {
    let same = a.char_indices().zip(b.chars());
    let same = same.take_while(|&((_, a), b)| a == b);
    let end = same.last().map_or(0, |((at, c), _)| at + c.len_utf8());
    if end == a.len() || end == b.len() {
        return &a[..end];
    }
    &a[..a[..end].rfind('>').map_or(0, |at| at + 1)]
}

/// The marker that both of two are, with a word that can vary in the place of
/// the one that differs. The first, if they differ in more.
fn varying(a: &str, b: &str) -> String {
    let same = |a: &mut dyn Iterator<Item = char>, b: &mut dyn Iterator<Item = char>| {
        a.zip(b).take_while(|(a, b)| a == b).count()
    };
    let (long_a, long_b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let first = same(&mut a.chars(), &mut b.chars());
    let last = same(&mut a.chars().rev(), &mut b.chars().rev());
    let least = long_a.len().min(long_b.len());
    let last = last.min(least - first);
    let word = |text: &[char]| {
        let text = &text[first..text.len() - last];
        !text.is_empty() && text.iter().all(|&c| is_word(c))
    };
    if a == b || !word(&long_a) || !word(&long_b) {
        return a.to_string();
    }
    let ends = [&long_a[..first], &long_a[long_a.len() - last..]];
    let [before, after] = ends.map(|part| part.iter().collect::<String>());
    format!("{before}{ANY_WORD}{after}")
}

/// A value written as plain text, as what the tool wants there.
fn value_of(tools: &[Json], name: &str, key: &str, text: &str) -> Json {
    let schemas = parameters(tools, name);
    let schema = schemas.and_then(|schemas| Some((schemas, schemas.get("properties")?.get(key)?)));
    scalar(schema, text)
}

/// A value written as plain text, as what `schema` describes: a part of a
/// document, which comes first.
fn scalar(schema: Option<(&Json, &Json)>, text: &str) -> Json {
    let fits = |kind: &str| schema.is_none_or(|(document, schema)| takes(document, schema, kind));
    if fits("string") && !NO_TEXTS.into_iter().any(fits) {
        return Json::string(text);
    }
    // Python's spellings come up as well.
    let value = match text.trim() {
        "True" => Some(Json::Bool(true)),
        "False" => Some(Json::Bool(false)),
        "None" => Some(Json::Null),
        trimmed => Json::parse(trimmed).ok().or_else(|| {
            let mut reader = Literals::new(trimmed, Style::Python);
            let value = reader.value(0).filter(|_| trimmed.starts_with(['[', '{']));
            value.filter(|_| reader.rest().is_empty())
        }),
    };
    match value {
        // Quotes around a text belong to it.
        Some(Json::String(_)) if schema.is_some() && fits("string") => Json::string(text),
        Some(value) if fits(kind_of(&value)) || !fits("string") => value,
        _ => Json::string(text),
    }
}

/// Whether `text` could still become `marker`, white space aside.
fn begins(text: &str, marker: &str) -> bool {
    let mut marker = marker.chars().filter(|c| !c.is_whitespace());
    let mut text = text.chars().filter(|c| !c.is_whitespace()).peekable();
    loop {
        match (text.next(), marker.next()) {
            (None, Some(_)) => return true,
            (Some(c), Some(ANY_WORD)) if is_word(c) => {
                while text.next_if(|&c| is_word(c)).is_some() {}
            }
            (Some(a), Some(b)) if a == b => {}
            _ => return false,
        }
    }
}

/// How much of `text` is no beginning of `marker`.
fn clear_of(text: &str, marker: &str) -> usize {
    let Some(first) = marker.chars().find(|c| !c.is_whitespace()) else {
        return text.len();
    };
    let mut places = text.match_indices(first).map(|(at, _)| at);
    places
        .find(|&at| begins(&text[at..], marker))
        .unwrap_or(text.len())
}

/// Where `marker` is in `text`, white space aside: what is before it and
/// what is after it.
fn split<'t>(text: &'t str, marker: &str) -> Option<(&'t str, &'t str)> {
    let first = marker.chars().find(|c| !c.is_whitespace())?;
    for (at, _) in text.match_indices(first) {
        if let Some(after) = skip(&text[at..], marker) {
            return Some((&text[..at], after));
        }
    }
    None
}

/// What follows `marker` at the start of `text`, white space aside.
fn skip<'t>(text: &'t str, marker: &str) -> Option<&'t str> {
    let mut rest = text;
    for c in marker.chars().filter(|c| !c.is_whitespace()) {
        rest = rest.trim_start();
        rest = match c {
            ANY_WORD => {
                let after = rest.trim_start_matches(is_word);
                Some(after).filter(|after| after.len() < rest.len())?
            }
            c => rest.strip_prefix(c)?,
        };
    }
    Some(rest)
}

/// What follows the first `marker` in `text`.
fn skip_anywhere<'t>(text: &'t str, marker: &str) -> Option<&'t str> {
    split(text, marker).map(|(_, after)| after)
}

/// Whose notation literals are in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Style {
    Python,
    Gemma,
}

/// Reads values that are not quite JSON.
struct Literals<'t> {
    text: &'t str,
    pos: usize,
    style: Style,
}

impl<'t> Literals<'t> {
    fn new(text: &'t str, style: Style) -> Literals<'t> {
        Literals {
            text,
            pos: 0,
            style,
        }
    }

    fn rest(&self) -> &'t str {
        &self.text[self.pos..]
    }

    fn space(&mut self) {
        self.pos = self.text.len() - self.rest().trim_start().len();
    }

    /// Takes `text` if it is next, white space aside.
    fn take(&mut self, text: &str) -> bool {
        self.space();
        let found = self.rest().starts_with(text);
        self.pos += if found { text.len() } else { 0 };
        found
    }

    /// A name, or a word such as a number.
    fn word(&mut self) -> String {
        self.space();
        let rest = self.rest();
        let end = rest
            .find(|c: char| !c.is_alphanumeric() && !matches!(c, '_' | '-' | '.' | '+'))
            .unwrap_or(rest.len());
        self.pos += end;
        rest[..end].to_string()
    }

    /// The name before `mark`, and past that.
    fn name(&mut self, mark: char) -> Option<&'t str> {
        let rest = self.rest();
        let end = rest.find(mark)?;
        self.pos += end + mark.len_utf8();
        Some(rest[..end].trim())
    }

    /// `name(key=value, ...)`
    fn call(&mut self) -> Option<ToolCall> {
        let name = self.name('(')?;
        let mut members = Vec::new();
        while !self.take(")") {
            let key = self.name('=')?;
            members.push((key.to_string(), self.value(0)?));
            if !self.take(",") && !self.rest().trim_start().starts_with(')') {
                return None;
            }
        }
        Some(new_call(name, &Json::Object(members)))
    }

    /// The name of a member, and past its colon. Gemma writes it bare.
    fn key(&mut self) -> Option<String> {
        self.space();
        if self.style == Style::Gemma && !self.rest().starts_with(['<', '"', '\'']) {
            return self.name(':').map(str::to_string);
        }
        let key = match self.value(0)? {
            Json::String(text) => text,
            other => other.to_text(),
        };
        self.take(":").then_some(key)
    }

    fn value(&mut self, depth: usize) -> Option<Json> {
        if depth > 32 {
            return None;
        }
        self.space();
        if self.style == Style::Gemma && self.take("<|\"|>") {
            let rest = self.rest();
            let end = rest.find("<|\"|>")?;
            self.pos += end + 5;
            return Some(Json::string(&rest[..end]));
        }
        if self.take("[") {
            let mut items = Vec::new();
            while !self.take("]") {
                items.push(self.value(depth + 1)?);
                if !self.take(",") && !self.rest().trim_start().starts_with(']') {
                    return None;
                }
            }
            return Some(Json::Array(items));
        }
        if self.take("{") {
            let mut members = Vec::new();
            while !self.take("}") {
                let key = self.key()?;
                members.push((key, self.value(depth + 1)?));
                if !self.take(",") && !self.rest().trim_start().starts_with('}') {
                    return None;
                }
            }
            return Some(Json::Object(members));
        }
        if self.rest().starts_with(['"', '\'']) {
            let (text, end) = quoted(self.rest(), self.style);
            self.pos += end?;
            return Some(Json::String(text));
        }
        match self.word().as_str() {
            "True" | "true" => Some(Json::Bool(true)),
            "False" | "false" => Some(Json::Bool(false)),
            "None" | "null" | "none" => Some(Json::Null),
            "" => None,
            word => match word.parse::<f64>() {
                Ok(number) => Some(Json::Number(number)),
                Err(_) => Some(Json::string(word)),
            },
        }
    }
}

/// What the text in quotes says that `text` starts with, as far as that is
/// certain, and its length with both quotes, once it is whole.
fn quoted(text: &str, style: Style) -> (String, Option<usize>) {
    let mut said = String::new();
    let quote = text.chars().next();
    let mut at = quote.map_or(0, char::len_utf8);
    while let Some(c) = text[at..].chars().next() {
        at += c.len_utf8();
        let rest = &text[at..];
        if Some(c) == quote {
            // LFM2's templates put quotes around a text as it is, with the
            // quotes there are in it. One that ends the text has a comma or a
            // bracket after it.
            let next = rest.trim_start_matches([' ', '\t', '\n']).chars().next();
            let next = next.filter(|_| style == Style::Python);
            if next.is_none_or(|next| ",:)]}\"'\\".contains(next)) {
                return (said, Some(at));
            }
        }
        if c != '\\' {
            said.push(c);
            continue;
        }
        let Some((c, length)) = escaped(rest) else {
            break;
        };
        said.push(c);
        at += length;
    }
    (said, None)
}

/// The character that an escape stands for, `text` being what follows its
/// backslash, and its length. One that means nothing is a backslash, which
/// models forget to escape. Nothing while it is not whole.
fn escaped(text: &str) -> Option<(char, usize)> {
    let code = |text: &str, digits: usize| -> Option<Result<u32, ()>> {
        let short = text.len() < digits && text.chars().all(|c| c.is_ascii_hexdigit());
        let code = text.get(..digits).filter(|code| !code.starts_with('+'));
        let code = code.and_then(|code| u32::from_str_radix(code, 16).ok());
        (!short).then_some(code.ok_or(()))
    };
    let itself = ('\\', 0);
    Some(match text.chars().next()? {
        'n' => ('\n', 1),
        't' => ('\t', 1),
        'r' => ('\r', 1),
        'b' => ('\u{8}', 1),
        'f' => ('\u{c}', 1),
        c @ ('"' | '\'' | '\\' | '/') => (c, 1),
        'x' => match code(&text[1..], 2)?.map(char::from_u32) {
            Ok(Some(c)) => (c, 3),
            _ => itself,
        },
        'u' => match code(&text[1..], 4)? {
            // Two of them make one character past the first 65,536.
            Ok(high @ 0xd800..=0xdbff) => {
                let after = &text[5..];
                if "\\u".starts_with(after) {
                    return None;
                }
                let low = after.strip_prefix("\\u").map(|low| code(low, 4));
                match low {
                    Some(None) => return None,
                    Some(Some(Ok(low @ 0xdc00..=0xdfff))) => {
                        let code = 0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00);
                        (char::from_u32(code)?, 11)
                    }
                    _ => (char::REPLACEMENT_CHARACTER, 5),
                }
            }
            Ok(code) => (
                char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER),
                5,
            ),
            Err(()) => itself,
        },
        _ => itself,
    })
}

/// A conversation for a model whose template knows no tools. The tools are
/// described in the system message, calls are part of the answers, and
/// results come from the user. Without tools or calls nothing changes.
pub(super) fn in_plain_words(messages: &[Message], tools: &[Json]) -> Vec<Message> {
    let mut plain: Vec<Message> = Vec::with_capacity(messages.len() + 1);
    for message in messages {
        match message.role {
            Role::Tool => {
                let result = format!("<tool_response>\n{}\n</tool_response>", message.content);
                match plain.last_mut() {
                    // Results of one answer's calls are one message.
                    Some(last) if last.role == Role::User && last.name == "tool" => {
                        last.content.push('\n');
                        last.content.push_str(&result);
                    }
                    _ => {
                        let mut message = Message::new(Role::User, result);
                        message.name = "tool".to_string();
                        plain.push(message);
                    }
                }
            }
            _ if message.tool_calls.is_empty() => plain.push(message.clone()),
            _ => {
                let mut answer = message.clone();
                for call in std::mem::take(&mut answer.tool_calls) {
                    if !answer.content.is_empty() {
                        answer.content.push('\n');
                    }
                    let call = json_call(&call);
                    answer.content.push_str(&format!("{OPEN}\n{call}\n{CLOSE}"));
                }
                plain.push(answer);
            }
        }
    }
    for message in &mut plain {
        message.name.clear();
        message.tool_call_id.clear();
    }
    if tools.is_empty() {
        return plain;
    }
    let mut words = format!(
        "You can call the tools listed below. To call one, write a JSON object with its name \
         and arguments between {OPEN} and {CLOSE}, like this:\n{OPEN}\n{{\"name\": \
         \"tool_name\", \"arguments\": {{\"key\": \"value\"}}}}\n{CLOSE}\nIts result comes back \
         between <tool_response> and </tool_response>. Answer in plain text when no tool is \
         needed.\n\nTools:"
    );
    for tool in tools {
        words.push('\n');
        words.push_str(&tool.get("function").unwrap_or(tool).to_text());
    }
    match plain.first_mut() {
        Some(first) if first.role == Role::System => {
            first.content.push_str("\n\n");
            first.content.push_str(&words);
        }
        _ => plain.insert(0, Message::new(Role::System, words)),
    }
    plain
}
