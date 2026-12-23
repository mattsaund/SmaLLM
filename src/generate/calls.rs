//! Tells tool calls from the answer while it is written.
//!
//! What a call starts with is known from the model's template. Text that
//! could be the beginning of that is held back until it is clear. From a
//! call on, nothing is answer any more, and the whole text is read when the
//! answer ends. If it cannot be read as calls, it was answer after all.
//!
//! A tool's arguments have a schema. Once the model writes them, they are
//! kept to it, as an answer is kept to a grammar.

use std::sync::Arc;

use crate::chat::ToolCall;
use crate::chat::tools::{self, Live, Syntax};
use crate::grammar::Grammar;
use crate::json::Json;

/// The tools a generation may call, and how the model writes calls.
#[derive(Clone, Debug)]
pub struct ToolUse {
    pub syntax: Syntax,
    /// The tools, as OpenAI's API describes them.
    pub tools: Arc<Vec<Json>>,
    /// The beginning of a call that the prompt ends with, for a model that
    /// has to make one.
    pub begun: String,
    /// Report calls while they are written, see
    /// [`Piece::begun`](super::Piece::begun).
    pub live: bool,
}

/// Follows one answer.
pub(super) struct Watcher {
    tools: Arc<ToolUse>,
    /// Text that could be the beginning of a call.
    held: Vec<u8>,
    /// The text of the calls, once there is one.
    written: Option<Vec<u8>>,
    /// The answer began with something else than a bare call.
    plain: bool,
    /// How much of the calls' text was looked at for arguments.
    seen: usize,
    /// Calls that a header announced: their names, and their texts.
    announced: Vec<(String, Vec<u8>)>,
    /// The calls as far as they are written, for who wants to know.
    live: Option<Live>,
}

impl Watcher {
    pub fn new(tools: Arc<ToolUse>) -> Watcher {
        let begun = tools.begun.as_bytes().to_vec();
        Watcher {
            held: Vec::new(),
            written: (!begun.is_empty()).then_some(begun),
            plain: false,
            seen: 0,
            announced: Vec::new(),
            live: tools
                .live
                .then(|| Live::new(tools.syntax.clone(), Arc::clone(&tools.tools))),
            tools,
        }
    }

    /// Whether the text of this control token is part of how calls are
    /// written, and has to be seen.
    pub fn needs(&self, text: &[u8]) -> bool {
        std::str::from_utf8(text).is_ok_and(|text| self.tools.syntax.uses(text))
    }

    /// Takes a piece of the answer. Returns what is clear of calls.
    pub fn push(&mut self, piece: &[u8]) -> Vec<u8> {
        if let Some(written) = &mut self.written {
            written.extend_from_slice(piece);
            return Vec::new();
        }
        if self.plain {
            return piece.to_vec();
        }
        self.held.extend_from_slice(piece);
        let open = self.tools.syntax.open().as_bytes();
        if open.is_empty() {
            return self.push_bare();
        }
        // A marker may have a line end in it where the model writes none.
        let first = open.split(|&byte| byte == b'\n').next().unwrap_or(open);
        let found = self.held.windows(first.len()).position(|w| w == first);
        if let Some(at) = found {
            self.written = Some(self.held.split_off(at));
            return std::mem::take(&mut self.held);
        }
        // The longest tail that could still become the marker stays.
        let longest = (1..first.len().min(self.held.len() + 1))
            .rev()
            .find(|&length| self.held.ends_with(&first[..length]));
        let keep = longest.unwrap_or(0);
        let clear = self.held.len() - keep;
        self.held.drain(..clear).collect()
    }

    /// A call without a marker is the whole answer, and starts like JSON.
    fn push_bare(&mut self) -> Vec<u8> {
        if self.tools.syntax == Syntax::Header {
            return std::mem::take(&mut self.held);
        }
        const CODE: &[u8] = b"<|python_tag|>";
        let start = self.held.trim_ascii_start();
        if start.is_empty() || CODE.starts_with(start) {
            return Vec::new();
        }
        if start.starts_with(b"{") || start.starts_with(CODE) {
            self.written = Some(std::mem::take(&mut self.held));
            return Vec::new();
        }
        self.plain = true;
        std::mem::take(&mut self.held)
    }

    /// Takes a piece of a call that a header announced, the `number`th.
    pub fn push_announced(&mut self, number: usize, name: &str, piece: &[u8]) {
        if self.announced.len() < number {
            self.announced.push((name.to_string(), Vec::new()));
        }
        if let Some((_, text)) = self.announced.last_mut() {
            text.extend_from_slice(piece);
        }
    }

    /// The grammar of what the model began to write, a call or the arguments
    /// of one, and what it wrote of it. Once for each call.
    pub fn guide(&mut self) -> Option<(Grammar, String)> {
        let written = self.written.as_ref()?;
        let text = std::str::from_utf8(written).ok()?;
        let text = text.get(self.seen..)?;
        let (name, at) = match &self.tools.syntax {
            Syntax::Json {
                open,
                list,
                exact: true,
                ..
            } => {
                // A whole call, from its first bracket on.
                let after = match text.find(open.as_str()) {
                    Some(at) => &text[at + open.len()..],
                    None if self.seen == 0 && !self.tools.begun.is_empty() => text,
                    None => return None,
                };
                let call = after.trim_start();
                if !call.starts_with(if *list { '[' } else { '{' }) {
                    return None;
                }
                let call = call.to_string();
                self.seen += text.len() - call.len() + 1;
                if open.is_empty() {
                    // A bare call is the only one.
                    self.seen = usize::MAX;
                }
                let grammar = tools::calls_grammar(&self.tools.syntax, &self.tools.tools)?;
                return Some((grammar, call));
            }
            Syntax::Json {
                name, arguments, ..
            } => {
                // The key, its colon, and the brace that opens the object.
                let quoted = format!("\"{arguments}\"");
                let key = text.find(&quoted)?;
                let after = text[key + quoted.len()..].trim_start();
                let value = after.strip_prefix(':')?;
                let quoted = format!("\"{name}\"");
                let named = &text[..key];
                let named = &named[named.rfind(&quoted)? + quoted.len()..];
                let named = named.trim_start().strip_prefix(':')?.trim_start();
                let named = named.strip_prefix('"')?;
                (&named[..named.find('"')?], text.len() - value.len())
            }
            Syntax::Named { open, between, .. } => {
                let key = text.find(between.as_str())?;
                let value = &text[key + between.len()..];
                let named = text[..key].rsplit(['>', ']', '\n']);
                // Without its own brackets, the marker before it remains.
                let named = named.map(str::trim).find(|part| !part.is_empty())?;
                let named = named.strip_prefix(open.as_str()).unwrap_or(named);
                (
                    named.split(['[', '<', ':']).next()?.rsplit('.').next()?,
                    text.len() - value.len(),
                )
            }
            _ => return None,
        };
        let begun = &text[at..];
        self.seen += at;
        let grammar = tools::arguments_grammar(&self.tools.tools, name)?;
        Some((grammar, begun.to_string()))
    }

    /// The calls as far as they are written, if there is more of them than
    /// the last time.
    pub fn news(&mut self) -> Option<&[ToolCall]> {
        let live = self.live.as_mut()?;
        let mut news = false;
        if let Some(text) = &self.written {
            news = live.follow(whole_characters(text));
        }
        // The last that is known, and those after it.
        let known = live.calls().len().saturating_sub(1);
        for (index, (name, text)) in self.announced.iter().enumerate().skip(known) {
            news |= live.follow_announced(index + 1, name, whole_characters(text));
        }
        news.then(|| live.calls())
    }

    /// Whether the answer is a bare call, and whole.
    pub fn complete(&self) -> bool {
        let bare = matches!(&self.tools.syntax, Syntax::Json { open, .. } if open.is_empty());
        match &self.written {
            Some(written) if bare => {
                let text = String::from_utf8_lossy(written);
                let text = text.trim_start();
                let text = text.strip_prefix("<|python_tag|>").unwrap_or(text);
                Json::parse_prefix(text).is_ok()
            }
            _ => false,
        }
    }

    /// Ends the answer. Returns the rest of its text, the calls, and whether
    /// those are whole.
    pub fn finish(mut self) -> (Vec<u8>, Vec<ToolCall>, bool) {
        let live = self.live.take().filter(|live| !live.calls().is_empty());
        let mut calls = Vec::new();
        for (name, text) in std::mem::take(&mut self.announced) {
            let text = String::from_utf8_lossy(&text).into_owned();
            let Ok(value) = Json::parse(text.trim()) else {
                continue;
            };
            // Inkling writes the name once more, next to the arguments.
            let arguments = match (value.get("name"), value.get("args")) {
                (Some(_), Some(arguments)) => arguments.clone(),
                _ => value,
            };
            calls.push(tools::new_call(&name, &arguments));
        }
        let mut rest = std::mem::take(&mut self.held);
        if let Some(written) = self.written.take() {
            let text = String::from_utf8_lossy(&written);
            match self.tools.syntax.read(&text, &self.tools.tools) {
                Some(read) => calls.extend(read),
                // What was reported as a call is no answer.
                None if live.is_some() => {}
                None => rest.extend_from_slice(&written),
            }
        }
        let (calls, whole) = match live {
            Some(live) => live.settle(calls),
            None => (calls, true),
        };
        (rest, calls, whole)
    }
}

/// The text of `bytes`, up to a character that is not whole.
fn whole_characters(bytes: &[u8]) -> &str {
    let valid = match std::str::from_utf8(bytes) {
        Ok(text) => return text,
        Err(error) => &bytes[..error.valid_up_to()],
    };
    std::str::from_utf8(valid).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Arc<Vec<Json>> {
        let tool = r#"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}"#;
        Arc::new(vec![Json::parse(tool).unwrap()])
    }

    fn watcher(syntax: Syntax, begun: &str) -> Watcher {
        Watcher::new(Arc::new(ToolUse {
            syntax,
            tools: tools(),
            begun: begun.to_string(),
            live: false,
        }))
    }

    /// The answer and the calls of a text, pushed `size` bytes at a time.
    fn follow(syntax: Syntax, text: &str, size: usize) -> (String, Vec<(String, String)>) {
        let mut watcher = watcher(syntax, "");
        let mut answer = Vec::new();
        for piece in text.as_bytes().chunks(size) {
            answer.extend(watcher.push(piece));
        }
        let (rest, calls, _) = watcher.finish();
        answer.extend(rest);
        let calls = calls.into_iter().map(|call| (call.name, call.arguments));
        (String::from_utf8(answer).unwrap(), calls.collect())
    }

    #[test]
    fn calls_are_told_from_the_answer() {
        let call = |arguments: &str| ("get_weather".to_string(), arguments.to_string());
        let named = Syntax::Named {
            open: "[TOOL_CALLS]".to_string(),
            between: "[ARGS]".to_string(),
            again: "[TOOL_CALLS]".to_string(),
        };
        let bare = Syntax::Json {
            open: String::new(),
            name: "name".to_string(),
            arguments: "parameters".to_string(),
            list: false,
            exact: true,
        };
        let python = Syntax::Python {
            open: "<|tool_call_start|>".to_string(),
            close: "<|tool_call_end|>".to_string(),
        };
        for size in [1, 3, 1000] {
            for (syntax, text, answer, calls) in [
                (
                    Syntax::generic(),
                    "Let me look.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>",
                    "Let me look.\n",
                    vec![call("{\"city\":\"Oslo\"}")],
                ),
                (
                    Syntax::generic(),
                    "Just <tool text.",
                    "Just <tool text.",
                    vec![],
                ),
                // What cannot be read as a call is the answer.
                (
                    Syntax::generic(),
                    "See <tool_call> there.",
                    "See <tool_call> there.",
                    vec![],
                ),
                (
                    named.clone(),
                    "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Oslo\"}[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\"}",
                    "",
                    vec![call("{\"city\":\"Oslo\"}"), call("{\"city\":\"Rome\"}")],
                ),
                (
                    bare.clone(),
                    " {\"name\": \"get_weather\", \"parameters\": {\"city\": \"Oslo\"}}",
                    "",
                    vec![call("{\"city\":\"Oslo\"}")],
                ),
                (bare.clone(), "It is {cold}.", "It is {cold}.", vec![]),
                (bare.clone(), "{\"answer\": 1}", "{\"answer\": 1}", vec![]),
                (
                    bare.clone(),
                    "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {}}",
                    "",
                    vec![call("{}")],
                ),
                (
                    python.clone(),
                    "Sure.<|tool_call_start|>[get_weather(city='Oslo', days=2)]<|tool_call_end|>",
                    "Sure.",
                    vec![call("{\"city\":\"Oslo\",\"days\":2}")],
                ),
            ] {
                let got = follow(syntax, text, size);
                assert_eq!(got, (answer.to_string(), calls), "{text}");
            }
        }
    }

    /// Whether a grammar takes `text` after what is begun.
    fn takes(grammar: &Grammar, begun: &str, text: &str) -> bool {
        let mut state = grammar.start();
        for byte in begun.bytes().chain(text.bytes()) {
            state = grammar.advance(&state, byte);
        }
        state.complete()
    }

    #[test]
    fn calls_are_guided_as_they_begin() {
        // A whole call, where that is JSON.
        let mut whole = watcher(Syntax::generic(), "");
        for piece in ["Well. <tool", "_call>", "\n"] {
            whole.push(piece.as_bytes());
            assert!(whole.guide().is_none(), "{piece}");
        }
        whole.push(b"{\"na");
        let (grammar, begun) = whole.guide().unwrap();
        assert_eq!(begun, "{\"na");
        let good = "me\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": 3}}";
        assert!(takes(&grammar, &begun, good));
        assert!(!takes(
            &grammar,
            &begun,
            &good.replace("get_weather", "other")
        ));
        assert!(!takes(&grammar, &begun, &good.replace("days", "weeks")));
        // Once for each call.
        whole.push(b"me\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}\n");
        assert!(whole.guide().is_none());
        whole.push(b"</tool_call>\n<tool_call>\n{");
        assert!(whole.guide().is_some());

        // The arguments, where the name comes before them.
        let named = Syntax::Named {
            open: "[TOOL_CALLS]".to_string(),
            between: "[ARGS]".to_string(),
            again: "[TOOL_CALLS]".to_string(),
        };
        let mut arguments = watcher(named.clone(), "");
        arguments.push(b"[TOOL_CALLS]get_weather");
        assert!(arguments.guide().is_none());
        arguments.push(b"[ARGS]");
        let (grammar, begun) = arguments.guide().unwrap();
        assert!(takes(&grammar, &begun, " {\"city\": \"Oslo\"}"));
        assert!(!takes(&grammar, &begun, "{\"days\": 3}"));
        assert!(arguments.guide().is_none());
        // A tool that is not there has no schema.
        let mut other = watcher(named, "");
        other.push(b"[TOOL_CALLS]other[ARGS]{");
        assert!(other.guide().is_none());
    }

    #[test]
    fn a_bare_call_ends_with_its_object() {
        let bare = Syntax::Json {
            open: String::new(),
            name: "name".to_string(),
            arguments: "parameters".to_string(),
            list: false,
            exact: true,
        };
        let mut watcher = watcher(bare, "");
        watcher.push(b"{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Oslo\"}");
        assert!(watcher.guide().is_some());
        assert!(watcher.guide().is_none());
        assert!(!watcher.complete());
        watcher.push(b"}");
        assert!(watcher.complete());
    }

    #[test]
    fn a_call_the_prompt_began_goes_on() {
        let begun = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ";
        let mut watcher = watcher(Syntax::generic(), begun);
        // What is begun is guided from the start.
        assert_eq!(watcher.guide().unwrap().1, &begun[12..]);
        assert!(watcher.push(b"{\"city\": \"Oslo\"}}").is_empty());
        assert!(watcher.guide().is_none());
        let (rest, calls, _) = watcher.finish();
        assert!(rest.is_empty());
        assert_eq!(calls[0].arguments, "{\"city\":\"Oslo\"}");
        assert_eq!(calls[0].id.len(), 9);
    }

    /// What is known of a call grows with it, and stays when it is whole.
    #[test]
    fn calls_are_reported_while_they_are_written() {
        let live = |syntax: Syntax| {
            Watcher::new(Arc::new(ToolUse {
                syntax,
                tools: tools(),
                begun: String::new(),
                live: true,
            }))
        };
        let mut watcher = live(Syntax::generic());
        assert_eq!(watcher.push(b"Yes. <tool"), b"Yes. ");
        assert!(watcher.news().is_none());
        watcher.push(b"_call>{\"name\": \"get_weather\", \"arguments\": ");
        assert!(watcher.news().is_none());
        // Half of a character waits for the rest.
        watcher.push(b"{\"city\": \"Troms\xc3");
        let id = watcher.news().unwrap()[0].id.clone();
        assert!(watcher.news().is_none());
        watcher.push(b"\xb8\"");
        let begun = watcher.news().unwrap();
        assert_eq!(begun[0].arguments, "{\"city\":\"Troms\u{f8}\"");
        watcher.push(b"}}</tool_call>");
        let (rest, calls, whole) = watcher.finish();
        assert!(rest.is_empty() && whole);
        assert_eq!(calls[0].arguments, "{\"city\":\"Troms\u{f8}\"}");
        assert_eq!((calls.len(), &calls[0].id), (1, &id));

        // One that is not whole at the end is no text either.
        let mut watcher = live(Syntax::generic());
        watcher.push(b"<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"ci");
        assert!(watcher.news().is_some());
        let (rest, calls, whole) = watcher.finish();
        assert!(rest.is_empty() && !whole);
        assert_eq!(calls[0].arguments, "{\"ci");

        let mut watcher = live(Syntax::Header);
        watcher.push_announced(1, "get_weather", b"{\"city\": ");
        assert_eq!(watcher.news().unwrap()[0].arguments, "{\"city\":");
        watcher.push_announced(1, "get_weather", b"\"Oslo\"}");
        watcher.push_announced(2, "get_weather", b"{}");
        assert_eq!(watcher.news().unwrap().len(), 2);
        assert!(watcher.finish().2);
    }

    #[test]
    fn announced_calls_are_read() {
        let mut watcher = watcher(Syntax::Header, "");
        assert_eq!(watcher.push(b"Hm."), b"Hm.");
        watcher.push_announced(1, "get_weather", b"{\"city\": ");
        watcher.push_announced(1, "get_weather", b"\"Oslo\"}");
        watcher.push_announced(2, "get_weather", b"{\"name\":\"get_weather\",\"args\":{}}");
        let (rest, calls, _) = watcher.finish();
        assert!(rest.is_empty());
        let calls: Vec<&str> = calls.iter().map(|call| call.arguments.as_str()).collect();
        assert_eq!(calls, ["{\"city\":\"Oslo\"}", "{}"]);
    }
}
