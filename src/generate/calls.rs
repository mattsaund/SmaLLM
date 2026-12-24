//! Tells tool calls from the answer while it is written.
//!
//! What a call starts with is known from the model's template. Text that
//! could be the beginning of that is held back until it is clear. From a
//! call on, nothing is answer any more, and the whole text is read when the
//! answer ends. If it cannot be read as calls, it was answer after all.
//!
//! Once a call begins, it is kept to the tools there are and to what those
//! take, as an answer is kept to a grammar.

use std::sync::Arc;

use super::channels::Channels;
use crate::chat::ToolCall;
use crate::chat::tools::{Live, Syntax};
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
    /// End the answer after the first call.
    pub one: bool,
}

/// Follows one answer.
pub(super) struct Watcher {
    tools: Arc<ToolUse>,
    /// Text that could be the beginning of a call.
    held: Vec<u8>,
    /// The text of the calls, once there is one.
    written: Option<Vec<u8>>,
    /// What a call begins with, and what is missing before that.
    marks: Vec<(String, String)>,
    /// The answer began with something else than a bare call.
    plain: bool,
    /// Whether a call is held to its grammar now.
    guided: bool,
    /// How many calls were found in the text, and where the next one is looked
    /// for.
    begun: usize,
    seen: usize,
    /// The calls in headers that were looked at, by their names and by their
    /// arguments.
    named: usize,
    opened: usize,
    /// Calls that a header announced: their names, and their texts.
    announced: Vec<(String, Vec<u8>)>,
    /// The calls as far as they are written, for who wants to know.
    live: Option<Live>,
}

impl Watcher {
    pub fn new(tools: Arc<ToolUse>) -> Watcher {
        // What a header announces is not in the text.
        let begun = Some(tools.begun.as_bytes().to_vec());
        let begun = begun.filter(|begun| !begun.is_empty() && !tools.syntax.is_announced());
        Watcher {
            held: Vec::new(),
            written: begun,
            marks: tools.syntax.marks(&tools.tools),
            plain: false,
            guided: false,
            begun: 0,
            seen: 0,
            named: 0,
            opened: 0,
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
        if self.marks.is_empty() {
            return self.push_bare();
        }
        let held = &self.held;
        let found = self.marks.iter().filter_map(|(mark, missing)| {
            let mut places = held.windows(mark.len());
            let at = places.position(|text| text == mark.as_bytes())?;
            Some((at, missing))
        });
        if let Some((at, missing)) = found.min_by_key(|&(at, _)| at) {
            let mut written = missing.clone().into_bytes();
            written.extend(self.held.split_off(at));
            self.written = Some(written);
            return std::mem::take(&mut self.held);
        }
        // The longest tail that could still become a marker stays.
        let tail = |mark: &str| {
            let lengths = 1..mark.len().min(held.len() + 1);
            let is_tail = |&length: &usize| held.ends_with(&mark.as_bytes()[..length]);
            lengths.rev().find(is_tail).unwrap_or(0)
        };
        let keep = self.marks.iter().map(|(mark, _)| tail(mark)).max();
        let clear = held.len() - keep.unwrap_or(0);
        self.held.drain(..clear).collect()
    }

    /// A call without a marker is the whole answer, and starts like JSON.
    fn push_bare(&mut self) -> Vec<u8> {
        if self.tools.syntax.is_announced() {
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

    /// The grammar of a call that the model has begun, and what it wrote of
    /// it. Once for each call. `channels` knows what headers announce.
    pub fn guide(&mut self, channels: &Channels) -> Option<(Grammar, String)> {
        if self.guided {
            return None;
        }
        let ToolUse {
            syntax,
            tools,
            begun,
            one,
            ..
        } = &*self.tools;
        let found = if !syntax.is_announced() {
            let text = std::str::from_utf8(self.written.as_ref()?).ok()?;
            let text = text.get(self.seen..)?;
            let begun = syntax.begun(text, tools, self.begun == 0, *one)?;
            self.begun += 1;
            self.seen += begun.at;
            (begun.grammar?, text[begun.at..].to_string())
        } else if let Some(name) = channels.calling(channels.calls == 0 && !begun.is_empty()) {
            // The rest of a header follows the name, and then the arguments.
            let number = channels.calls + 1;
            if self.named == number {
                return None;
            }
            self.named = number;
            (syntax.announced(tools)?, name.to_string())
        } else {
            // One whose header is behind it, and was not held.
            if self.opened == channels.calls {
                return None;
            }
            self.opened = channels.calls;
            (syntax.arguments(tools, &channels.called)?, String::new())
        };
        self.guided = true;
        Some(found)
    }

    /// Lets go of a call that was held to a grammar. Either it is whole, or
    /// what there is of it does not fit.
    pub fn release(&mut self, channels: &Channels, whole: bool) {
        self.guided = false;
        self.seen = self.written.as_ref().map_or(0, Vec::len);
        if whole {
            self.opened = channels.calls;
        }
    }

    /// Whether the answer ends with the first call.
    pub fn wants_one(&self) -> bool {
        self.tools.one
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

    /// Ends the answer, which was `cut` if it reached a limit. Returns the
    /// rest of its text, the calls, and whether those are whole.
    pub fn finish(mut self, cut: bool) -> (Vec<u8>, Vec<ToolCall>, bool) {
        if cut && self.live.is_none() {
            // The call it broke off in is told as far as it goes.
            let ToolUse { syntax, tools, .. } = &*self.tools;
            self.live = Some(Live::new(syntax.clone(), Arc::clone(tools)));
            self.news();
        }
        let live = self.live.take().filter(|live| !live.calls().is_empty());
        let mut calls = Vec::new();
        for (name, text) in std::mem::take(&mut self.announced) {
            let ToolUse { syntax, tools, .. } = &*self.tools;
            let text = String::from_utf8_lossy(&text);
            calls.extend(syntax.read_announced(&name, &text, tools));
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
            Some(live) => live.settle(calls, cut),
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
    use super::super::channels::tests::channels;
    use super::*;
    use crate::grammar::Tags;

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
            one: false,
        }))
    }

    /// The answer and the calls of a text, pushed `size` bytes at a time.
    fn follow(syntax: Syntax, text: &str, size: usize) -> (String, Vec<(String, String)>) {
        let mut watcher = watcher(syntax, "");
        let mut answer = Vec::new();
        for piece in text.as_bytes().chunks(size) {
            answer.extend(watcher.push(piece));
        }
        let (rest, calls, _) = watcher.finish(false);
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
            more: false,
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

    fn mistral() -> Syntax {
        Syntax::Named {
            open: "[TOOL_CALLS]".to_string(),
            between: "[ARGS]".to_string(),
            again: "[TOOL_CALLS]".to_string(),
        }
    }

    #[test]
    fn calls_are_held_from_their_marker_on() {
        let plain = channels(None, None);
        let mut whole = watcher(Syntax::generic(), "");
        for piece in ["Well. <tool", "_call"] {
            whole.push(piece.as_bytes());
            assert!(whole.guide(&plain).is_none(), "{piece}");
        }
        whole.push(b">\n{\"na");
        let (grammar, begun) = whole.guide(&plain).unwrap();
        assert_eq!(begun, "\n{\"na");
        let good = "me\": \"get_weather\", \"arguments\": {\"days\": 3, \"city\": \"Oslo\"}}";
        assert!(takes(&grammar, &begun, good));
        for (part, other) in [("get_weather", "other"), ("days", "weeks"), ("3", "\"3\"")] {
            assert!(
                !takes(&grammar, &begun, &good.replace(part, other)),
                "{other}"
            );
        }
        // A marker in an argument begins nothing.
        whole.push(b"me\": \"get_weather\", \"arguments\": {\"city\": \"<tool_call>{\"}}");
        assert!(whole.guide(&plain).is_none());
        whole.release(&plain, true);
        assert!(whole.guide(&plain).is_none());
        whole.push(b"\n</tool_call>\n<tool_call>");
        assert!(whole.guide(&plain).is_some());

        // The name is held as well.
        let mut named = watcher(mistral(), "");
        named.push(b"[TOOL_CALLS]");
        let (grammar, begun) = named.guide(&plain).unwrap();
        assert!(takes(
            &grammar,
            &begun,
            "get_weather[ARGS]{\"city\": \"Oslo\"}"
        ));
        assert!(!takes(&grammar, &begun, "get_weather[ARGS]{\"days\": 3}"));
        assert!(!takes(&grammar, &begun, "other[ARGS]{\"city\": \"Oslo\"}"));
        // What does not fit is let go, and the next call is held again.
        named.release(&plain, false);
        named.push(b"other[ARGS]{}");
        assert!(named.guide(&plain).is_none());
        named.push(b"[TOOL_CALLS]");
        assert!(named.guide(&plain).is_some());
    }

    #[test]
    fn a_call_may_begin_without_its_first_line() {
        let marks = |text: &str| text.to_string();
        let tags = Tags {
            key: marks("<parameter="),
            keyed: [marks(">"), marks(">")],
            value: marks("</parameter>"),
            close: marks("</function>\n</tool_call>"),
            python: false,
            cdata: false,
            lines: true,
            elements: false,
        };
        let syntax = Syntax::Tagged {
            open: marks("<tool_call>\n<function="),
            named: marks(">"),
            tags,
            again: marks("<tool_call>\n<function="),
        };
        let call = "<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
        let read = vec![("get_weather".to_string(), "{\"city\":\"Oslo\"}".to_string())];
        for size in [1, 5, 1000] {
            for begun in ["", "<tool_call>\n", "<tool_call>"] {
                let text = format!("Sure.\n{begun}{call}");
                let got = follow(syntax.clone(), &text, size);
                assert_eq!(got, ("Sure.\n".to_string(), read.clone()), "{text}");
            }
            // With a tool that there is.
            let text = call.replace("get_weather", "get_time");
            assert_eq!(follow(syntax.clone(), &text, size), (text, Vec::new()));
        }
        let plain = channels(None, None);
        let mut watcher = watcher(syntax, "");
        watcher.push(b"<function=get_weather");
        let (grammar, begun) = watcher.guide(&plain).unwrap();
        assert!(takes(
            &grammar,
            &begun,
            &call["<function=get_weather".len()..]
        ));
    }

    #[test]
    fn calls_in_headers_are_held_from_their_name_on() {
        let (channel, message) = (2, 3);
        let mut router = channels(None, Some([1, channel, message, 4]));
        let mut watcher = watcher(Syntax::Harmony, "");
        let mut route = |watcher: &mut Watcher, tokens: &[(u32, &str)]| {
            for &(token, text) in tokens {
                assert!(watcher.guide(&router).is_none(), "{text}");
                router.route(token, text.as_bytes());
            }
            watcher.guide(&router)
        };
        let header = [
            (1, ""),
            (20, "assistant"),
            (channel, ""),
            (21, "commentary to"),
        ];
        assert!(route(&mut watcher, &header).is_none());
        let (grammar, begun) = route(&mut watcher, &[(22, "=functions")]).unwrap();
        assert_eq!(begun, "");
        let rest = " <|constrain|>json<|message|>{\"city\": \"Oslo\"}";
        assert!(takes(&grammar, ".get_weather", rest));
        assert!(!takes(&grammar, ".get_time", rest));
        // Where that did not work out, the arguments are held alone.
        let plain = channels(None, None);
        watcher.release(&plain, false);
        assert!(route(&mut watcher, &[(23, ".get_weather now")]).is_none());
        let (grammar, begun) = route(&mut watcher, &[(message, "")]).unwrap();
        assert!(takes(&grammar, &begun, "{\"city\": \"Oslo\"}"));
        assert!(!takes(&grammar, &begun, "{}"));
    }

    #[test]
    fn a_bare_call_ends_with_its_object() {
        let bare = Syntax::Json {
            open: String::new(),
            name: "name".to_string(),
            arguments: "parameters".to_string(),
            list: false,
            more: false,
        };
        let plain = channels(None, None);
        let mut watcher = watcher(bare, "");
        watcher.push(b"{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Oslo\"}");
        assert!(watcher.guide(&plain).is_some());
        assert!(watcher.guide(&plain).is_none());
        assert!(!watcher.complete());
        watcher.push(b"}");
        assert!(watcher.complete());
        watcher.release(&plain, true);
        assert!(watcher.guide(&plain).is_none());
    }

    #[test]
    fn a_call_the_prompt_began_goes_on() {
        let begun = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ";
        let plain = channels(None, None);
        let mut watcher = watcher(Syntax::generic(), begun);
        // What is begun is held from the start.
        assert_eq!(watcher.guide(&plain).unwrap().1, &begun[11..]);
        assert!(watcher.push(b"{\"city\": \"Oslo\"}}").is_empty());
        assert!(watcher.guide(&plain).is_none());
        let (rest, calls, _) = watcher.finish(false);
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
                one: false,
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
        let (rest, calls, whole) = watcher.finish(false);
        assert!(rest.is_empty() && whole);
        assert_eq!(calls[0].arguments, "{\"city\":\"Troms\u{f8}\"}");
        assert_eq!((calls.len(), &calls[0].id), (1, &id));

        // One that is not whole at the end is no text either.
        let mut watcher = live(Syntax::generic());
        watcher.push(b"<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"ci");
        assert!(watcher.news().is_some());
        let (rest, calls, whole) = watcher.finish(true);
        assert!(rest.is_empty() && !whole);
        assert_eq!(calls[0].arguments, "{\"ci");

        let mut watcher = live(Syntax::Harmony);
        watcher.push_announced(1, "get_weather", b"{\"city\": ");
        assert_eq!(watcher.news().unwrap()[0].arguments, "{\"city\":");
        watcher.push_announced(1, "get_weather", b"\"Oslo\"}");
        watcher.push_announced(2, "get_weather", b"{}");
        assert_eq!(watcher.news().unwrap().len(), 2);
        assert!(watcher.finish(false).2);
    }

    /// A limit can end an answer in the middle of a call.
    #[test]
    fn a_call_that_was_cut_is_told_as_far_as_it_goes() {
        let cut = |syntax: Syntax, text: &str| {
            let mut watcher = watcher(syntax, "");
            let answer = watcher.push(text.as_bytes());
            assert!(answer.is_empty());
            let (rest, calls, whole) = watcher.finish(true);
            let calls = calls.into_iter().map(|call| call.arguments);
            (
                String::from_utf8(rest).unwrap(),
                calls.collect::<Vec<_>>(),
                whole,
            )
        };
        let begun = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Os";
        let (rest, calls, whole) = cut(Syntax::generic(), begun);
        assert_eq!(
            (&rest[..], &calls[..], whole),
            ("", &["{\"city\":\"Os".to_string()][..], false)
        );
        // At its last character it is a call like any other.
        let (rest, calls, whole) = cut(Syntax::generic(), &format!("{begun}lo\"}}}}"));
        assert_eq!(rest, "");
        assert_eq!((&calls[0][..], whole), ("{\"city\":\"Oslo\"}", true));
        // Without a name there is no telling what it was.
        let (rest, calls, _) = cut(Syntax::generic(), "<tool_call> and");
        assert_eq!((&rest[..], calls.len()), ("<tool_call> and", 0));

        let mut announced = watcher(Syntax::Harmony, "");
        announced.push_announced(1, "get_weather", b"{\"city\": \"Os");
        let (_, calls, whole) = announced.finish(true);
        assert_eq!((&calls[0].arguments[..], whole), ("{\"city\":\"Os", false));
    }

    #[test]
    fn announced_calls_are_read() {
        let mut watcher = watcher(Syntax::Harmony, "");
        assert_eq!(watcher.push(b"Hm."), b"Hm.");
        watcher.push_announced(1, "get_weather", b"{\"city\": ");
        watcher.push_announced(1, "get_weather", b"\"Oslo\"}");
        watcher.push_announced(2, "get_weather", b"{\"name\":\"get_weather\",\"args\":{}}");
        let (rest, calls, _) = watcher.finish(false);
        assert!(rest.is_empty());
        let calls: Vec<&str> = calls.iter().map(|call| call.arguments.as_str()).collect();
        assert_eq!(calls, ["{\"city\":\"Oslo\"}", "{}"]);

        // Muse's messages to a tool, the second of which was cut.
        let mut watcher = self::watcher(Syntax::Muse, "");
        let begun = b"<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                      <atem:parameter name=\"city\">Os";
        let end = b"lo</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        watcher.push_announced(1, "get_weather", begun);
        watcher.push_announced(1, "get_weather", end);
        watcher.push_announced(2, "get_weather", begun);
        let (_, calls, whole) = watcher.finish(true);
        let calls: Vec<&str> = calls.iter().map(|call| call.arguments.as_str()).collect();
        assert_eq!(calls, ["{\"city\":\"Oslo\"}", "{\"city\":\"Os"]);
        assert!(!whole);
    }
}
