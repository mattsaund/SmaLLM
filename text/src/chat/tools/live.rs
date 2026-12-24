//! Reads tool calls while a model writes them.
//!
//! [`Syntax::read`] wants calls that are whole. A long one, such as a file
//! that the model writes, can take minutes. Here a call is known from its
//! name on, and its arguments are JSON text that only grows, whatever notation
//! the model has. What is not certain yet is left out: a number that may have
//! more digits, or text that may be the beginning of a marker.

use std::sync::Arc;

use super::{
    ATEM, CDATA, Literals, Style, Syntax, Tagged, begins, called, clear_of, elements, name_before,
    new_call, parameters, plain, quoted, skip, skip_anywhere, split, value_of,
};
use crate::chat::ToolCall;
use crate::grammar::Tags;
use crate::json::Json;

/// The calls of an answer, as far as they are written.
#[derive(Debug)]
pub struct Live {
    syntax: Syntax,
    tools: Arc<Vec<Json>>,
    calls: Vec<ToolCall>,
    /// How many of them are whole, and where the text after those starts.
    whole: usize,
    at: usize,
    /// Whether something came that is not read here. The calls after it are
    /// known once the answer has ended.
    lost: bool,
}

/// What a text that starts with a call says so far.
enum Found {
    /// Nothing that is certain.
    Nothing,
    /// Not a call, or none that can be reported before it is whole.
    Strange,
    /// A name, what there is of the arguments, and where the call ends.
    Call(String, String, Option<usize>),
}

impl Live {
    pub fn new(syntax: Syntax, tools: Arc<Vec<Json>>) -> Live {
        Live {
            syntax,
            tools,
            calls: Vec::new(),
            whole: 0,
            at: 0,
            lost: false,
        }
    }

    /// The calls so far. The arguments of the last may not be whole.
    pub fn calls(&self) -> &[ToolCall] {
        &self.calls
    }

    /// Reads `text`, all that was written since the first call began. Returns
    /// whether there is news.
    pub fn follow(&mut self, text: &str) -> bool {
        let mut news = false;
        while !self.lost {
            let Some(rest) = text.get(self.at..) else {
                break;
            };
            let found = match &self.syntax {
                Syntax::Json { .. } => self.json(rest),
                Syntax::Named { .. } => self.named(rest),
                Syntax::Tagged { .. } => self.tagged(&self.syntax, rest),
                Syntax::Python { .. } | Syntax::Gemma => self.literals(rest),
                Syntax::Harmony | Syntax::Inkling | Syntax::Muse => Found::Nothing,
            };
            let Some((fresh, end)) = self.take(found) else {
                break;
            };
            news |= fresh;
            match end {
                Some(end) => {
                    self.at += end;
                    self.whole += 1;
                }
                None => break,
            }
        }
        news
    }

    /// Reads `text`, all that was written of the `number`th call that a header
    /// announced, the tool `name`.
    pub fn follow_announced(&mut self, number: usize, name: &str, text: &str) -> bool {
        if self.lost || number == 0 {
            return false;
        }
        self.whole = number - 1;
        let start = text.trim_start();
        let found = match start.starts_with('{') {
            true => match inner(start, name) {
                Some(arguments) => Found::Call(name.to_string(), compact(arguments).0, None),
                None => Found::Nothing,
            },
            false if self.syntax == Syntax::Muse => self.tagged(&ATEM, text),
            false if start.is_empty() => Found::Nothing,
            false => Found::Strange,
        };
        self.take(found).is_some_and(|(news, _)| news)
    }

    /// Takes over what was found of the call after the whole ones. Returns
    /// whether it is news, and where the call ends.
    fn take(&mut self, found: Found) -> Option<(bool, Option<usize>)> {
        let (name, arguments, end) = match found {
            Found::Nothing => return None,
            Found::Strange => {
                self.lost = true;
                return None;
            }
            Found::Call(name, arguments, end) => (name, arguments, end),
        };
        let known = self.calls.get(self.whole);
        let grows = known
            .is_none_or(|call| call.name == name && arguments.starts_with(call.arguments.as_str()));
        // Calls are reported in order, and only of tools that there are.
        let there = |tool: &Json| {
            let function = tool.get("function").and_then(|tool| tool.get("name"));
            function.and_then(Json::as_str) == Some(name.as_str())
        };
        if !grows || self.calls.len() < self.whole || !self.tools.iter().any(there) {
            self.lost = true;
            return None;
        }
        let news = match self.calls.get_mut(self.whole) {
            Some(call) => {
                let news = call.arguments.len() < arguments.len();
                call.arguments = arguments;
                news
            }
            None => {
                let mut call = new_call(&name, &Json::Null);
                call.arguments = arguments;
                self.calls.push(call);
                true
            }
        };
        Some((news, end))
    }

    /// What becomes of `read`, the calls of the whole text, after some were
    /// reported: those stay as they were. The second value tells whether every
    /// call is whole. A text that was `cut` may have ended in one.
    pub fn settle(&self, mut read: Vec<ToolCall>, cut: bool) -> (Vec<ToolCall>, bool) {
        let mut whole = true;
        for (index, known) in self.calls.iter().enumerate() {
            match read.get_mut(index) {
                Some(call) if call.name == known.name => {
                    call.id.clone_from(&known.id);
                    // White space and the spelling of numbers may differ. Tags
                    // around the arguments do not tell that one is missing.
                    let is_whole = Json::parse(&known.arguments).is_ok();
                    let ends = is_whole || !cut;
                    if !ends || !call.arguments.starts_with(&known.arguments) {
                        whole &= is_whole;
                        call.arguments.clone_from(&known.arguments);
                    }
                }
                _ => {
                    read.truncate(index);
                    whole &= Json::parse(&known.arguments).is_ok();
                    read.push(known.clone());
                }
            }
        }
        (read, whole)
    }

    /// An object with the name and the arguments.
    fn json(&self, text: &str) -> Found {
        let Syntax::Json {
            open,
            name,
            arguments,
            ..
        } = &self.syntax
        else {
            return Found::Strange;
        };
        let Some(start) = text.find('{') else {
            return Found::Nothing;
        };
        // Between two calls are markers, or what separates objects.
        let mut before = text[..start].trim();
        if self.whole > 0 {
            let marked = Some(open).filter(|open| !open.is_empty());
            before = marked
                .and_then(|open| skip_anywhere(before, open))
                .unwrap_or(before);
            if !before
                .chars()
                .all(|c| "[,;".contains(c) || c.is_whitespace())
            {
                return Found::Strange;
            }
        }
        let (mut called, mut given) = (None, None);
        let mut rest = text[start + 1..].trim_start();
        // What is known when the text ends here.
        let known = |called: Option<String>, given: Option<String>| match (called, given) {
            (Some(name), Some(arguments)) => Found::Call(name, arguments, None),
            _ => Found::Nothing,
        };
        loop {
            rest = rest.trim_start_matches(',').trim_start();
            if let Some(after) = rest.strip_prefix('}') {
                let end = text.len() - after.len();
                let given = given.unwrap_or_else(|| "{}".to_string());
                return called.map_or(Found::Strange, |name| Found::Call(name, given, Some(end)));
            }
            let Ok((Json::String(key), length)) = Json::parse_prefix(rest) else {
                return known(called, given);
            };
            let Some(value) = rest[length..].trim_start().strip_prefix(':') else {
                return known(called, given);
            };
            let value = value.trim_start();
            let is_arguments = [arguments, "arguments", "parameters"].contains(&key.as_str());
            if is_arguments && value.starts_with('{') {
                let (text, length) = compact(value);
                given = Some(text);
                match length {
                    Some(length) => rest = value[length..].trim_start(),
                    None => return known(called, given),
                }
                continue;
            }
            // Only the end of a word or number tells that it is whole.
            let whole = |&(_, length): &(Json, usize)| !value[length..].trim_start().is_empty();
            let Some((read, length)) = Json::parse_prefix(value).ok().filter(whole) else {
                return known(called, given);
            };
            match read {
                Json::String(text) if key == *name => called = Some(text),
                // Arguments as a text, or none.
                Json::String(text) if is_arguments => given = Some(compact(text.trim()).0),
                _ => {}
            }
            rest = value[length..].trim_start();
        }
    }

    /// The name, a marker, and the arguments as an object.
    fn named(&self, text: &str) -> Found {
        let Syntax::Named {
            open,
            between,
            again,
        } = &self.syntax
        else {
            return Found::Strange;
        };
        let marker = if self.whole == 0 { open } else { again };
        let after = match self.whole > 0 && again.is_empty() {
            true => None,
            false => skip(text, marker),
        };
        let Some((name, value)) = after.and_then(|after| split(after, between)) else {
            return Found::Nothing;
        };
        let value = value.trim_start();
        if value.is_empty() {
            return Found::Nothing;
        }
        if !value.starts_with('{') {
            return Found::Strange;
        }
        let (arguments, length) = compact(value);
        let end = length.map(|length| text.len() - value.len() + length);
        Found::Call(called(name, &self.tools).to_string(), arguments, end)
    }

    /// Markers before the name and each argument, as `syntax` has them.
    fn tagged(&self, syntax: &Syntax, text: &str) -> Found {
        let Syntax::Tagged {
            open,
            named,
            tags,
            again,
        } = syntax
        else {
            return Found::Strange;
        };
        // `text` starts where the call before has ended.
        let next = Some(again).filter(|again| self.whole > 0 && !again.is_empty());
        let next = next.and_then(|again| skip(text, again));
        let Some(rest) = next.or_else(|| skip_anywhere(text, open)) else {
            return Found::Nothing;
        };
        if tags.elements {
            let Some((name, after)) = name_before(rest, named) else {
                return Found::Nothing;
            };
            let takes = parameters(&self.tools, name);
            let Some((given, rest)) = elements::read(after, tags, takes, true) else {
                return Found::Strange;
            };
            let end = rest.map(|rest| text.len() - rest.len());
            return Found::Call(name.to_string(), given, end);
        }
        let Some(call) = Tagged::read(rest, named, tags) else {
            return Found::Nothing;
        };
        let name = call.name.to_string();
        let mut given = "{".to_string();
        for &(key, value, whole) in &call.arguments {
            if given.len() > 1 {
                given.push(',');
            }
            given.push_str(&format!("{}:", Json::string(key).to_text()));
            if whole {
                let value = value_of(&self.tools, &name, key, plain(value, tags));
                given.push_str(&value.to_text());
                continue;
            }
            // A text is sent as it comes, but for the line end that may be one
            // before a marker.
            let schema = parameters(&self.tools, &name);
            let schema = schema.and_then(|schema| schema.get("properties")?.get(key));
            let kind = schema.and_then(|schema| schema.get("type"));
            if kind.and_then(Json::as_str) == Some("string") {
                given.push_str(&unfinished(so_far(value, tags)));
            }
        }
        // Without a marker for the end of a call, another argument may come.
        let more = |rest: &&str| tags.close.is_empty() && begins(rest, &tags.key);
        match call.rest.filter(|rest| !more(rest)) {
            Some(rest) => {
                given.push('}');
                Found::Call(name, given, Some(text.len() - rest.len()))
            }
            None => Found::Call(name, given, None),
        }
    }

    /// Python's `name(key=value)`, or Gemma's `call:name{key:value}`.
    fn literals(&self, text: &str) -> Found {
        let (rest, style, open, equals, close) = match &self.syntax {
            Syntax::Python { open, .. } => {
                let next = text.trim_start().strip_prefix(',');
                let next = next.filter(|_| self.whole > 0);
                let rest = next.or_else(|| skip_anywhere(text, &format!("{open}[")));
                (rest, Style::Python, '(', '=', ")")
            }
            _ => (skip_anywhere(text, "call:"), Style::Gemma, '{', ':', "}"),
        };
        let Some(rest) = rest else {
            return Found::Nothing;
        };
        let mut reader = Literals::new(rest, style);
        let Some(name) = reader.name(open) else {
            return Found::Nothing;
        };
        let name = name.to_string();
        let mut given = "{".to_string();
        loop {
            if reader.take(close) {
                given.push('}');
                let end = text.len() - reader.rest().len();
                return Found::Call(name, given, Some(end));
            }
            let key = match equals {
                ':' => reader.key(),
                equals => reader.name(equals).map(str::to_string),
            };
            let Some(key) = key else {
                return Found::Call(name, given, None);
            };
            if given.len() > 1 {
                given.push(',');
            }
            given.push_str(&format!("{}:", Json::string(key).to_text()));
            reader.space();
            let written = reader.rest();
            let value = reader.value(0);
            // Only what follows a word, a number or a quote tells that it is
            // whole.
            let ends = written.starts_with(['[', '{', '<']);
            match value.filter(|_| ends || !reader.rest().trim_start().is_empty()) {
                Some(value) => given.push_str(&value.to_text()),
                None => {
                    given.push_str(&begun_text(written, style));
                    return Found::Call(name, given, None);
                }
            }
            let after = reader.rest().trim_start();
            if !reader.take(",") && !after.starts_with(close) {
                return match after.is_empty() {
                    true => Found::Call(name, given, None),
                    false => Found::Strange,
                };
            }
        }
    }
}

/// The JSON object that `text` starts with, without the white space between
/// its parts, and its length if it is whole.
fn compact(text: &str) -> (String, Option<usize>) {
    let mut out = String::with_capacity(text.len());
    let (mut depth, mut quoted, mut escaped) = (0usize, false, false);
    for (at, c) in text.char_indices() {
        if quoted {
            quoted = c != '"' || escaped;
            escaped = c == '\\' && !escaped;
            match c {
                // Models write line ends as they are at times.
                '\0'..='\x1f' => out.push_str(escape(c).trim_matches('"')),
                _ => out.push(c),
            }
            continue;
        }
        match c {
            _ if c.is_whitespace() => continue,
            '"' => quoted = true,
            '{' | '[' => depth += 1,
            '}' | ']' => depth = depth.saturating_sub(1),
            _ => {}
        }
        out.push(c);
        if depth == 0 {
            return (out, Some(at + c.len_utf8()));
        }
    }
    (out, None)
}

fn escape(c: char) -> String {
    Json::string(c.to_string()).to_text()
}

/// The arguments in `text`, a call that a header announced. Inkling writes
/// the name once more, next to them. Nothing while that is not clear.
fn inner<'t>(text: &'t str, name: &str) -> Option<&'t str> {
    let first = text[1..].trim_start();
    if first.is_empty() || (first.starts_with('"') && "\"name\"".starts_with(first)) {
        return None;
    }
    let Some(after) = first.strip_prefix("\"name\"") else {
        return Some(text);
    };
    // Another tool may have an argument of that name.
    let name = Json::string(name).to_text();
    let marker = format!(":{name},\"args\":");
    match skip(after, &marker) {
        Some(arguments) => Some(arguments.trim_start()).filter(|text| !text.is_empty()),
        None if begins(after, &marker) => None,
        None => Some(text),
    }
}

/// A value that may go on, without what stands around it or may be the
/// beginning of that.
fn so_far<'t>(value: &'t str, tags: &Tags) -> &'t str {
    let start = value.trim_start();
    if tags.cdata && begins(start, CDATA[0]) {
        return "";
    }
    let Some(text) = start.strip_prefix(CDATA[0]).filter(|_| tags.cdata) else {
        return plain(value, tags);
    };
    // Its end has no white space in it, unlike `a[b[i]] > 0`.
    let end = CDATA[1];
    let tail = (1..end.len()).rev();
    let mut tail = tail.filter(|&length| text.ends_with(&end[..length]));
    let clear = text.find(end);
    &text[..clear.unwrap_or_else(|| text.len() - tail.next().unwrap_or(0))]
}

/// A JSON text without its end.
fn unfinished(text: &str) -> String {
    let mut json = Json::string(text).to_text();
    json.pop();
    json
}

/// What there is of a text that a model has begun, or nothing for a value of
/// another kind.
fn begun_text(written: &str, style: Style) -> String {
    const MARK: &str = "<|\"|>";
    if let Some(text) = written.strip_prefix(MARK).filter(|_| style == Style::Gemma) {
        return unfinished(&text[..clear_of(text, MARK)]);
    }
    match written.starts_with(['"', '\'']) {
        true => unfinished(&quoted(written, style).0),
        false => String::new(),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    fn tools() -> Arc<Vec<Json>> {
        let tool = |name: &str| {
            let text = format!(
                r#"{{"type":"function","function":{{"name":"{name}","parameters":{{"type":"object",
                "properties":{{"city":{{"type":"string"}},"days":{{"type":"integer"}},
                "name":{{"type":"string"}},"list":{{"type":"array"}}}}}}}}}}"#
            );
            Json::parse(&text).unwrap()
        };
        Arc::new(vec![tool("weather"), tool("now")])
    }

    /// Follows `text` byte by byte. What is known of the calls may only grow,
    /// and in the end it is what reading the whole text gives. Returns each
    /// state there was of the last call's arguments.
    fn follow(syntax: &Syntax, text: &str) -> Vec<String> {
        follow_with(syntax, text, &tools())
    }

    pub(in crate::chat::tools) fn follow_with(
        syntax: &Syntax,
        text: &str,
        tools: &Arc<Vec<Json>>,
    ) -> Vec<String> {
        let mut live = Live::new(syntax.clone(), Arc::clone(tools));
        let mut before: Vec<ToolCall> = Vec::new();
        let mut states = Vec::new();
        let ends = text.char_indices().map(|(at, c)| at + c.len_utf8());
        for end in ends {
            let news = live.follow(&text[..end]);
            assert!(!live.lost, "{}", &text[..end]);
            let calls = live.calls();
            assert!(calls.len() >= before.len(), "{text}");
            for (old, new) in before.iter().zip(calls) {
                assert_eq!((&old.id, &old.name), (&new.id, &new.name));
                assert!(new.arguments.starts_with(&old.arguments), "{old:?} {new:?}");
            }
            assert_eq!(news, before != calls, "{}", &text[..end]);
            before = calls.to_vec();
            states.extend(calls.last().map(|call| call.arguments.clone()));
        }
        let read = syntax.read(text, tools).unwrap();
        let (settled, whole) = live.settle(read.clone(), false);
        assert!(whole, "{text}");
        assert_eq!(settled.len(), read.len());
        for (index, (settled, read)) in settled.iter().zip(&read).enumerate() {
            assert_eq!(settled.name, read.name);
            let parse = |text: &str| Json::parse(text).unwrap_or_else(|_| panic!("{text}"));
            assert_eq!(parse(&settled.arguments), parse(&read.arguments), "{text}");
            assert_eq!(before[index].id, settled.id);
        }
        states.dedup();
        states
    }

    fn json(open: &str, arguments: &str, list: bool) -> Syntax {
        Syntax::Json {
            open: open.to_string(),
            name: "name".to_string(),
            arguments: arguments.to_string(),
            list,
            more: false,
        }
    }

    #[test]
    fn texts_in_cdata_sections_grow() {
        let syntax = Syntax::Tagged {
            open: "<function name=\"".to_string(),
            named: "\">".to_string(),
            tags: Tags {
                key: "<param name=\"".to_string(),
                keyed: ["\">".to_string(), "\">".to_string()],
                value: "</param>".to_string(),
                close: "</function>".to_string(),
                python: true,
                cdata: true,
                lines: true,
                elements: false,
            },
            again: "<function name=\"".to_string(),
        };
        let text = "a[b[i]] > 0 && c < 1\n";
        let states = follow(
            &syntax,
            &format!(
                "<function name=\"weather\"><param name=\"city\"><![CDATA[{text}]]></param>\
                 <param name=\"list\">['a', \"b\"]</param></function>"
            ),
        );
        // The marks around the text are never part of it.
        assert!(states.iter().all(|state| !state.contains("CDATA")));
        let city = Json::string(text).to_text();
        assert_eq!(
            *states.last().unwrap(),
            format!("{{\"city\":{city},\"list\":[\"a\",\"b\"]}}")
        );
        assert!(
            states.contains(&"{\"city\":\"a[b[i".to_string()),
            "{states:?}"
        );
    }

    #[test]
    fn calls_in_json_grow() {
        let states = follow(
            &Syntax::generic(),
            "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"New \\\"Y\\\"\", \"days\": 12}}\n</tool_call>",
        );
        assert_eq!(states[..3], ["{", "{\"", "{\"c"]);
        assert!(
            states.contains(&"{\"city\":\"New".to_string()),
            "{states:?}"
        );
        assert_eq!(
            states.last().unwrap(),
            "{\"city\":\"New \\\"Y\\\"\",\"days\":12}"
        );
        for (syntax, text) in [
            (
                Syntax::generic(),
                "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"a\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>",
            ),
            // Any order, more members, arguments as a text, or none.
            (
                Syntax::generic(),
                "<tool_call>{\"arguments\": {\"list\": [1, {\"a\": [2]}, 3.5]}, \"id\": 7, \"name\": \"now\"}</tool_call>",
            ),
            (
                Syntax::generic(),
                "<tool_call>{\"name\": \"now\", \"arguments\": \"{\\\"days\\\": 3}\"}</tool_call>",
            ),
            (
                Syntax::generic(),
                "<tool_call>{\"name\": \"now\"}</tool_call>",
            ),
            (
                json("[TOOL_CALLS]", "arguments", true),
                "[TOOL_CALLS][{\"name\": \"weather\", \"arguments\": {\"city\": \"a{b\"}}, {\"name\": \"now\", \"arguments\": {\"days\": 1}}]",
            ),
            (
                json("", "parameters", false),
                "{\"name\": \"weather\", \"parameters\": {\"city\": \"Osl\u{f8}\"}}; {\"name\": \"now\", \"parameters\": {}}",
            ),
            (
                json("", "parameters", false),
                "<|python_tag|>{\"name\": \"weather\", \"parameters\": {\"days\": -1.5e3}}",
            ),
        ] {
            follow(&syntax, text);
        }
    }

    #[test]
    fn calls_after_their_names_grow() {
        let mistral = Syntax::Named {
            open: "[TOOL_CALLS]".to_string(),
            between: "[ARGS]".to_string(),
            again: "[TOOL_CALLS]".to_string(),
        };
        let text = "[TOOL_CALLS]weather[ARGS]{\"city\": \"Rome\"}[TOOL_CALLS]now[ARGS]{}";
        let states = follow(&mistral, text);
        assert!(states.contains(&"{\"city\":\"Ro".to_string()));
        let deepseek = Syntax::Named {
            open: "<calls><call>".to_string(),
            between: "<sep>".to_string(),
            again: "<end><call>".to_string(),
        };
        follow(
            &deepseek,
            "<calls><call>weather<sep>{\"city\": \"Rome\"}<end><call>now<sep>{\"days\": 2}<end></calls>",
        );
    }

    #[test]
    fn calls_in_tags_grow() {
        let qwen = Syntax::Tagged {
            open: "<tool_call>\n<function=".to_string(),
            named: ">".to_string(),
            tags: Tags {
                key: "<parameter=".to_string(),
                keyed: [">".to_string(), ">".to_string()],
                value: "</parameter>".to_string(),
                close: "</function>\n</tool_call>".to_string(),
                python: false,
                cdata: false,
                lines: true,
                elements: false,
            },
            again: "<tool_call>\n<function=".to_string(),
        };
        let states = follow(
            &qwen,
            "<tool_call>\n<function=weather>\n<parameter=city>\na < b\n\n\"c\"\n</parameter>\n<parameter=days>\n12\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=now>\n<parameter=name>\nx</p\n</parameter>\n</function>\n</tool_call>",
        );
        assert_eq!(
            states[..4],
            ["{", "{\"city\":\"", "{\"city\":\"a", "{\"city\":\"a "]
        );
        assert!(
            states.contains(&"{\"city\":\"a < b\\n".to_string()),
            "{states:?}"
        );
        // Numbers come when they are whole.
        assert!(!states.contains(&"{\"city\":\"a < b\\n\\n\\\"c\\\"\",\"days\":1".to_string()));
        // Without arguments, and with the end of a value as that of the call.
        follow(
            &qwen,
            "<tool_call>\n<function=now>\n</function>\n</tool_call>\n<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>",
        );
        // Without a marker of its own for the end of a call.
        let glm = Syntax::Tagged {
            open: "<tool_call>".to_string(),
            named: String::new(),
            tags: Tags {
                key: "<arg_key>".to_string(),
                keyed: ["</arg_key><arg_value>", "</arg_key><arg_value>"].map(str::to_string),
                value: "</arg_value>".to_string(),
                close: String::new(),
                python: false,
                cdata: false,
                lines: true,
                elements: false,
            },
            again: "</tool_call><tool_call>".to_string(),
        };
        follow(
            &glm,
            "<tool_call>weather<arg_key>city</arg_key><arg_value>Oslo</arg_value><arg_key>list</arg_key><arg_value>[1, 2]</arg_value></tool_call>",
        );
    }

    #[test]
    fn calls_in_other_notations_grow() {
        let python = Syntax::Python {
            open: "<|tool_call_start|>".to_string(),
            close: "<|tool_call_end|>".to_string(),
        };
        let states = follow(
            &python,
            "<|tool_call_start|>[weather(city='It\\'s \"x\"\\n', days=12, list=[1, 'a']), now()]<|tool_call_end|>",
        );
        assert!(
            states.contains(&"{\"city\":\"It's \\\"x".to_string()),
            "{states:?}"
        );
        assert!(!states.contains(&"{\"city\":\"It's \\\"x\\\"\\n\",\"days\":1".to_string()));
        let states = follow(
            &Syntax::Gemma,
            "<|tool_call>call:weather{city:<|\"|>New \"Y\"<|\"|>,days:12}<tool_call|><|tool_call>call:now{}<tool_call|>",
        );
        assert!(
            states.contains(&"{\"city\":\"New \\\"Y".to_string()),
            "{states:?}"
        );
    }

    /// Calls in the headers of messages, and what Inkling writes in them.
    #[test]
    fn announced_calls_grow() {
        let mut live = Live::new(Syntax::Harmony, tools());
        for (number, name, text, wanted) in [
            (
                1,
                "weather",
                "{\"city\": \"Rome\", \"days\": 3}",
                "{\"city\":\"Rome\",\"days\":3}",
            ),
            (
                2,
                "now",
                "{\"name\": \"now\", \"args\": {\"days\": 1}}",
                "{\"days\":1}",
            ),
            (
                3,
                "now",
                "{\"name\": \"nowhere\"}",
                "{\"name\":\"nowhere\"}",
            ),
            (4, "now", "{\"name\": \"now\"}", "{\"name\":\"now\"}"),
        ] {
            let mut grown = String::new();
            for end in 1..=text.len() {
                live.follow_announced(number, name, &text[..end]);
                if let Some(call) = live.calls().get(number - 1) {
                    assert!(
                        call.arguments.starts_with(&grown),
                        "{} {grown}",
                        call.arguments
                    );
                    grown.clone_from(&call.arguments);
                }
            }
            assert_eq!(grown, wanted);
        }
        assert_eq!(live.calls().len(), 4);

        // Muse writes texts as they are, white space and all.
        let mut live = Live::new(Syntax::Muse, tools());
        let text = "<atem:function_calls>\n<atem:invoke name=\"weather\">\n\
                    <atem:parameter name=\"city\"> Rome <b>\"\n</atem:parameter>\n\
                    <atem:parameter name=\"days\">3</atem:parameter>\n\
                    </atem:invoke>\n</atem:function_calls>";
        let mut states = Vec::new();
        for end in 1..=text.len() {
            if live.follow_announced(1, "weather", &text[..end]) {
                states.push(live.calls()[0].arguments.clone());
            }
        }
        assert!(states.windows(2).all(|two| two[1].starts_with(&two[0])));
        assert!(states.len() > 8, "{states:?}");
        let whole = "{\"city\":\" Rome <b>\\\"\\n\",\"days\":3}";
        assert_eq!(states.last().unwrap(), whole);
        let read = Syntax::Muse.read_announced("weather", text, &tools());
        assert_eq!(read.unwrap().arguments, whole);
    }

    /// Tools that there are not, and text that is no call, are left to the end.
    #[test]
    fn what_is_strange_is_not_reported() {
        for (syntax, text) in [
            (
                Syntax::generic(),
                "<tool_call>{\"name\": \"other\", \"arguments\": {\"a\": 1}}",
            ),
            (Syntax::generic(), "<tool_call>{\"kind\": 1}"),
            (json("", "parameters", false), "{\"answer\": 1}"),
        ] {
            let mut live = Live::new(syntax, tools());
            assert!(!live.follow(text) && live.calls().is_empty(), "{text}");
        }
        // One that the answer breaks off in stays as far as it was reported.
        let mut live = Live::new(Syntax::generic(), tools());
        assert!(live.follow("<tool_call>{\"name\": \"now\", \"arguments\": {\"city\": \"O"));
        let (calls, whole) = live.settle(Vec::new(), true);
        assert!(!whole);
        assert_eq!(calls[0].arguments, "{\"city\":\"O");
    }
}
