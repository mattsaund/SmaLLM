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
//! - A marker before the name and each argument (LFM3, Qwen3-Coder, GLM).
//! - A list of calls as Python writes them (LFM2).
//! - A notation of its own (Gemma 4).
//!
//! gpt-oss and Inkling name the tool in the header of a message, which
//! `generate/channels.rs` reads.
//!
//! A model whose template knows no tools is told about them in plain words,
//! and asked to write calls as Qwen does.

mod live;

pub use live::Live;

use super::{Message, Role, ToolCall, Vocabulary};
use crate::grammar::Grammar;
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
        /// The objects hold the name and the arguments, in this order, and
        /// nothing before them.
        exact: bool,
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
        after_name: String,
        /// After a key: before a text, and before anything else.
        after_key: [String; 2],
        between: String,
        /// What comes between the last value of a call and the name of the
        /// next one.
        again: String,
        close: String,
    },
    /// Calls as Python writes them, in a list between two markers.
    Python { open: String, close: String },
    /// Gemma 4's `call:name{key:value}`.
    Gemma,
    /// In the header of a message (gpt-oss, Inkling).
    Header,
}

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
    /// The syntax that a model without one is asked to use.
    pub fn generic() -> Syntax {
        Syntax::Json {
            open: OPEN.to_string(),
            name: "name".to_string(),
            arguments: "arguments".to_string(),
            list: false,
            exact: true,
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
        let after = two.get(start..).unwrap_or_default();
        let names: Vec<usize> = after.match_indices(PROBE_NAME).map(|(at, _)| at).collect();
        // What comes after `length` bytes of the first call there, up to the
        // name of the second.
        let up_to_second = |length: usize| match names[..] {
            [first, second, ..] => {
                let text = after.get(first + length..second);
                text.map(marker).unwrap_or_default()
            }
            _ => String::new(),
        };
        if turn.contains(&format!("to=functions.{PROBE_NAME}"))
            || turn.contains("<|content_invoke_tool_json|>")
        {
            return Some(Syntax::Header);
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
                    let first = |index: usize| members.get(index).map(|(key, _)| key);
                    return Some(Syntax::Json {
                        open: marker(&turn[..at]),
                        list: matches!(value, Json::Array(_)),
                        exact: first(0) == Some(&name) && first(1) == Some(&arguments),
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
                let open = marker(&turn[..name_at]);
                // Without markers there is nothing to find a call by.
                return (!open.is_empty() && !between.is_empty()).then_some(Syntax::Named {
                    open,
                    between,
                    again: up_to_second(at + length - name_at),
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
        let syntax = Syntax::Tagged {
            open: marker(&turn[..name_at]),
            after_name: marker(&after[..first]),
            after_key: [
                marker(&after[first_end..text]),
                marker(&after[second_end..number]),
            ],
            between: marker(&after[text_end..second]),
            again: up_to_second(name_end - name_at + number + PROBE_NUMBER.len()),
            close: marker(&after[number + PROBE_NUMBER.len()..]),
        };
        // Without markers there is nothing to find a call by, and a marker
        // that has a key in it is different for each call.
        let Syntax::Tagged {
            open,
            after_key,
            between,
            close,
            ..
        } = &syntax
        else {
            return None;
        };
        let usable = |marker: &String| {
            !marker.is_empty() && !PROBE_KEYS.iter().any(|key| marker.contains(key))
        };
        let markers = [open, &after_key[0], between, close];
        let good = markers.into_iter().all(usable);
        good.then_some(syntax)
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
                exact: true,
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
            Syntax::Header => "",
        }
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
                after_name,
                after_key,
                between,
                again,
                close,
            } => {
                within(open)
                    || within(after_name)
                    || within(&after_key[0])
                    || within(&after_key[1])
                    || within(between)
                    || within(again)
                    || within(close)
            }
            Syntax::Gemma => ["<|tool_call>", "<tool_call|>", "<|\"|>"].contains(&text),
            Syntax::Header => false,
        }
    }

    /// The beginning of a call, for a model that has to make one: of the
    /// tool `name`, or of any. Nothing where a call has no such beginning.
    pub fn prefill(&self, name: Option<&str>) -> Option<String> {
        let name = name.unwrap_or_default();
        Some(match self {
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
            Syntax::Named { open, between, .. } => match name.is_empty() {
                true => open.clone(),
                false => format!("{open}{name}{between}"),
            },
            Syntax::Tagged {
                open, after_name, ..
            } => match name.is_empty() {
                true => open.clone(),
                false => {
                    // Up to the first argument, which the model chooses.
                    let end = after_name.find('<').unwrap_or(after_name.len());
                    format!("{open}{name}{}", after_name[..end].trim_end())
                }
            },
            Syntax::Python { open, .. } => match name.is_empty() {
                true => format!("{open}["),
                false => format!("{open}[{name}("),
            },
            Syntax::Gemma => format!("<|tool_call>call:{name}"),
            Syntax::Header => return None,
        })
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
                    // An id or a number may follow the name.
                    let name = name.trim().split(['[', '<', ':', '\n']).next()?;
                    calls.push(new_call(name, &value));
                    rest = after[length..].trim_start();
                    match skip(rest, again) {
                        Some(after) if !again.is_empty() => rest = after,
                        _ => break,
                    }
                }
            }
            Syntax::Tagged {
                open,
                after_name,
                after_key,
                between,
                again,
                close,
            } => {
                // The name of the next call follows `again`, or a marker that
                // opens another one.
                let next_call = |after| skip_anywhere(after, open);
                let mut rest = skip(text, open)?;
                'calls: loop {
                    // The first key follows the name. A call without
                    // arguments ends there.
                    let bare = rest.split(['>', '"', '\n', '<', '(']).next()?.trim();
                    let named = split(rest, after_name);
                    let Some((name, mut after)) = named.filter(|(name, _)| name.trim() == bare)
                    else {
                        calls.push(new_call(bare, &Json::Object(Vec::new())));
                        match next_call(rest) {
                            Some(next) => rest = next,
                            None => break,
                        }
                        continue;
                    };
                    let name = name.trim();
                    let mut members = Vec::new();
                    loop {
                        // The key, and what kind of value the marker says.
                        let as_text = split(after, &after_key[0]);
                        let as_other = split(after, &after_key[1]);
                        let is_text = match (&as_text, &as_other) {
                            (Some((a, _)), Some((b, _))) => a.len() <= b.len(),
                            (text, _) => text.is_some(),
                        };
                        let (key, value) = if is_text { as_text? } else { as_other? };
                        let key = key.trim();
                        // The value ends at the first of three markers: the
                        // one before the next key, the one before the next
                        // call, and the one that ends the calls. Of two at
                        // the same place it is the longer.
                        let ends = [between, again, close];
                        let first = ends
                            .into_iter()
                            .enumerate()
                            .filter(|(_, marker)| !marker.is_empty())
                            .filter_map(|(kind, marker)| {
                                let (given, after) = split(value, marker)?;
                                Some((given, after, kind))
                            })
                            .min_by_key(|(given, after, _)| (given.len(), after.len()));
                        // The answer may end before the call is closed.
                        let (given, rest_of_it, kind) = first.unwrap_or((value, "", 2));
                        let given = given.strip_prefix('\n').unwrap_or(given);
                        let given = given.strip_suffix('\n').unwrap_or(given);
                        members.push((key.to_string(), value_of(tools, name, key, given)));
                        after = rest_of_it;
                        if kind == 0 {
                            continue;
                        }
                        calls.push(new_call(name, &Json::Object(members)));
                        match (kind, next_call(after)) {
                            (1, _) => rest = after,
                            (_, Some(next)) => rest = next,
                            _ => break 'calls,
                        }
                        break;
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
                    match rest.strip_prefix(',') {
                        Some(after) => rest = after.trim_start(),
                        None => break,
                    }
                }
            }
            Syntax::Gemma => {
                let mut rest = text;
                while let Some((_, after)) = split(rest, "call:") {
                    let mut reader = Literals::new(after, Style::Gemma);
                    let name = reader.word();
                    let arguments = reader.value(0)?;
                    calls.push(new_call(&name, &arguments));
                    rest = &after[reader.pos..];
                }
            }
            Syntax::Header => return None,
        }
        (!calls.is_empty()).then_some(calls)
    }
}

/// A call with an id of its own. Nine letters and digits are what the
/// strictest template asks for.
pub fn new_call(name: &str, arguments: &Json) -> ToolCall {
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
    ToolCall {
        id,
        name: name.to_string(),
        arguments: arguments.to_text(),
    }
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

/// The grammar of the arguments of the tool `name`.
pub fn arguments_grammar(tools: &[Json], name: &str) -> Option<Grammar> {
    Grammar::from_schema_after_space(parameters(tools, name)?).ok()
}

/// The grammar of whole calls, where they are JSON: any of the tools, with
/// the arguments it takes.
pub fn calls_grammar(syntax: &Syntax, tools: &[Json]) -> Option<Grammar> {
    let Syntax::Json {
        name,
        arguments,
        list,
        exact: true,
        ..
    } = syntax
    else {
        return None;
    };
    let calls = tools.iter().filter_map(|tool| {
        let tool = tool.get("function")?;
        let known = tool.get("name")?;
        // A tool without parameters takes an empty object.
        let none = || {
            Json::object([
                ("type", Json::string("object")),
                ("additionalProperties", Json::Bool(false)),
            ])
        };
        let given = tool.get("parameters").cloned().unwrap_or_else(none);
        let properties = Json::object([
            (name, Json::object([("const", known.clone())])),
            (arguments, given),
        ]);
        let required = [name, arguments].map(|key| Json::string(key.as_str()));
        Some(Json::object([
            ("type", Json::string("object")),
            ("properties", properties),
            ("required", Json::Array(required.to_vec())),
        ]))
    });
    let any = Json::object([("anyOf", Json::Array(calls.collect()))]);
    let schema = match list {
        true => Json::object([
            ("type", Json::string("array")),
            ("items", any),
            ("minItems", Json::Number(1.0)),
        ]),
        false => any,
    };
    Grammar::from_schema(&schema).ok()
}

/// A value written as plain text, as what the tool wants there.
fn value_of(tools: &[Json], name: &str, key: &str, text: &str) -> Json {
    let schema = parameters(tools, name)
        .and_then(|parameters| parameters.get("properties"))
        .and_then(|properties| properties.get(key));
    let kind = schema.and_then(|schema| schema.get("type"));
    if kind.and_then(Json::as_str) == Some("string") {
        return Json::string(text);
    }
    // Python's spellings come up as well.
    match text.trim() {
        "True" => Json::Bool(true),
        "False" => Json::Bool(false),
        "None" => Json::Null,
        trimmed => Json::parse(trimmed).unwrap_or_else(|_| Json::string(text)),
    }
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
        rest = rest.trim_start().strip_prefix(c)?;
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

    /// `name(key=value, ...)`
    fn call(&mut self) -> Option<ToolCall> {
        let name = self.word();
        if name.is_empty() || !self.take("(") {
            return None;
        }
        let mut members = Vec::new();
        while !self.take(")") {
            let key = self.word();
            if key.is_empty() || !self.take("=") {
                return None;
            }
            members.push((key, self.value(0)?));
            if !self.take(",") && !self.rest().trim_start().starts_with(')') {
                return None;
            }
        }
        Some(new_call(&name, &Json::Object(members)))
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
                let key = match self.style {
                    Style::Gemma if !self.rest().trim_start().starts_with('<') => {
                        Json::string(self.word())
                    }
                    _ => self.value(depth + 1)?,
                };
                if !self.take(":") {
                    return None;
                }
                let key = match key {
                    Json::String(text) => text,
                    other => other.to_text(),
                };
                members.push((key, self.value(depth + 1)?));
                if !self.take(",") && !self.rest().trim_start().starts_with('}') {
                    return None;
                }
            }
            return Some(Json::Object(members));
        }
        if let Some(quote) = self
            .rest()
            .chars()
            .next()
            .filter(|c| matches!(c, '"' | '\''))
        {
            return self.string(quote);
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

    fn string(&mut self, quote: char) -> Option<Json> {
        let mut text = String::new();
        let mut chars = self.rest().char_indices().skip(1);
        while let Some((at, c)) = chars.next() {
            if c == quote {
                self.pos += at + 1;
                return Some(Json::String(text));
            }
            if c != '\\' {
                text.push(c);
                continue;
            }
            match chars.next()?.1 {
                'n' => text.push('\n'),
                't' => text.push('\t'),
                'r' => text.push('\r'),
                other => text.push(other),
            }
        }
        None
    }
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
