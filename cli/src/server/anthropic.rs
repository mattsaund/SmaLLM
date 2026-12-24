//! Anthropic's Messages API.
//!
//! | Method | Path                        | Purpose                     |
//! |--------|-----------------------------|-----------------------------|
//! | POST   | `/v1/messages`              | Answers a conversation.     |
//! | POST   | `/v1/messages/count_tokens` | Counts the prompt's tokens. |
//!
//! A request is rewritten in the form of OpenAI's API, which is read like any
//! other. The answer goes out in blocks of reasoning, text and tool calls.

use std::io::Write;

use smallm::chat::ToolCall;
use smallm::generate::{Finish, Stats};
use smallm::json::Json;
use smallm::request::{CallNews, Job, Kind, SentCalls};

use super::api::{Server, context, parse_body, run, send_json};
use super::http::{self, Client, Request};

impl Server {
    /// Handles `/v1/messages`.
    pub(super) fn messages(&self, request: &Request, out: &mut impl Client) -> std::io::Result<()> {
        let prepared = self
            .read_messages(request)
            .and_then(|mut job| Ok((self.prepare(&mut job)?, job)));
        let ((pool, tokens), job) = match prepared {
            Ok(prepared) => prepared,
            Err(message) => return refuse(out, &message),
        };
        let mut session = context(pool, &job, &tokens);
        let id = format!("msg_{}", self.unique_id());
        let message = |content: Vec<Json>, stop: Json, usage: Json| {
            Json::object([
                ("id", Json::string(&id)),
                ("type", Json::string("message")),
                ("role", Json::string("assistant")),
                ("model", Json::string(&self.model_id)),
                ("content", Json::Array(content)),
                ("stop_reason", stop),
                ("stop_sequence", Json::Null),
                ("usage", usage),
            ])
        };
        if job.stream {
            http::start_events(out)?;
            let usage = usage(tokens.len(), 0, 0);
            let start = message(Vec::new(), Json::Null, usage);
            let mut blocks = Blocks {
                out,
                index: 0,
                open: None,
            };
            blocks.event("message_start", [("message", start)])?;
            let mut sent_calls = SentCalls::default();
            let result = run(&mut session, &tokens, &job, &job.options, |piece| {
                let calls = [piece.begun, piece.calls].concat();
                let sent = match calls.is_empty() {
                    true => blocks.piece(piece.reasoning, piece.text),
                    false => blocks.calls(&sent_calls.news(job.allowed_calls(&calls))),
                };
                sent.is_ok()
            });
            match result {
                Ok(stats) => {
                    self.log(&id, &stats);
                    blocks.close()?;
                    let delta = Json::object([
                        ("stop_reason", stop_reason(&stats)),
                        ("stop_sequence", stop_sequence(&job, &stats)),
                    ]);
                    let usage = used(&stats);
                    blocks.event("message_delta", [("delta", delta), ("usage", usage)])?;
                    blocks.event("message_stop", [])
                }
                Err(error) => {
                    let error = error_body(&error.to_string());
                    http::send_named_event(blocks.out, "error", &error.to_text())
                }
            }
        } else {
            let (mut reasoning, mut text) = (String::new(), String::new());
            let mut calls = Vec::new();
            let result = run(&mut session, &tokens, &job, &job.options, |piece| {
                let kind = if piece.reasoning {
                    &mut reasoning
                } else {
                    &mut text
                };
                kind.push_str(piece.text);
                calls.extend_from_slice(job.allowed_calls(piece.calls));
                !out.gone()
            });
            let stats = match result {
                Ok(stats) => stats,
                Err(error) => return refuse(out, &error.to_string()),
            };
            self.log(&id, &stats);
            let mut content = Vec::new();
            if !reasoning.is_empty() {
                content.push(block(true, &reasoning));
            }
            if !text.is_empty() {
                content.push(block(false, &text));
            }
            // One that the answer broke off in cannot be said as an object.
            content.extend(calls.iter().filter_map(|call| {
                let input = Json::parse(&call.arguments).ok()?;
                Some(call_block(call, input))
            }));
            let mut answer = message(content, stop_reason(&stats), used(&stats));
            if let Json::Object(members) = &mut answer {
                for (name, value) in members {
                    if name == "stop_sequence" {
                        *value = stop_sequence(&job, &stats);
                    }
                }
            }
            send_json(out, 200, &answer)
        }
    }

    /// Handles `/v1/messages/count_tokens`.
    pub(super) fn count_tokens(
        &self,
        request: &Request,
        out: &mut impl Client,
    ) -> std::io::Result<()> {
        let counted = self
            .read_messages(request)
            .and_then(|mut job| Ok(self.prepare(&mut job)?.1.len()));
        match counted {
            Ok(count) => {
                let body = Json::object([("input_tokens", Json::Number(count as f64))]);
                send_json(out, 200, &body)
            }
            Err(message) => refuse(out, &message),
        }
    }

    fn read_messages(&self, request: &Request) -> Result<Job, String> {
        let body = translate(&parse_body(request)?)?;
        let mut job = Job::from_json(&body, Kind::Chat, &self.sampler, self.seed)?;
        job.live_calls = job.stream;
        Ok(job)
    }
}

/// Sends an error in Anthropic's shape.
fn refuse(out: &mut impl Client, message: &str) -> std::io::Result<()> {
    send_json(out, 400, &error_body(message))
}

fn error_body(message: &str) -> Json {
    let error = Json::object([
        ("type", Json::string("invalid_request_error")),
        ("message", Json::string(message)),
    ]);
    Json::object([("type", Json::string("error")), ("error", error)])
}

fn usage(fresh: usize, reused: usize, output: usize) -> Json {
    let number = |count: usize| Json::Number(count as f64);
    Json::object([
        ("input_tokens", number(fresh)),
        ("cache_creation_input_tokens", number(0)),
        ("cache_read_input_tokens", number(reused)),
        ("output_tokens", number(output)),
    ])
}

/// What an answer used. Tokens that were in the context already count as
/// read from a cache.
fn used(stats: &Stats) -> Json {
    let fresh = stats.prompt_tokens - stats.reused_tokens;
    usage(fresh, stats.reused_tokens, stats.generated_tokens)
}

fn stop_reason(stats: &Stats) -> Json {
    Json::string(match stats.finish {
        Finish::End | Finish::Canceled => "end_turn",
        Finish::Length => "max_tokens",
        Finish::Stop => "stop_sequence",
        Finish::Calls => "tool_use",
        Finish::Context => "model_context_window_exceeded",
    })
}

/// The stop string that ended an answer, which is known when there is one.
fn stop_sequence(job: &Job, stats: &Stats) -> Json {
    match (stats.finish, &job.options.stop[..]) {
        (Finish::Stop, [only]) => Json::string(only),
        _ => Json::Null,
    }
}

/// A block of reasoning or of text.
fn block(reasoning: bool, text: &str) -> Json {
    match reasoning {
        true => Json::object([
            ("type", Json::string("thinking")),
            ("thinking", Json::string(text)),
            ("signature", Json::string("")),
        ]),
        false => Json::object([("type", Json::string("text")), ("text", Json::string(text))]),
    }
}

fn call_block(call: &ToolCall, input: Json) -> Json {
    Json::object([
        ("type", Json::string("tool_use")),
        ("id", Json::string(&call.id)),
        ("name", Json::string(&call.name)),
        ("input", input),
    ])
}

/// The blocks of an answer as they are written.
struct Blocks<'a, W: Write> {
    out: &'a mut W,
    /// The number of the block that is open, or of the next.
    index: usize,
    /// What the open block holds.
    open: Option<Open>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Open {
    Text,
    Reasoning,
    /// The call of this number.
    Call(usize),
}

impl<W: Write> Blocks<'_, W> {
    /// Sends an event. Its name is also its type.
    fn event<const N: usize>(
        &mut self,
        name: &str,
        members: [(&str, Json); N],
    ) -> std::io::Result<()> {
        let mut body = vec![("type".to_string(), Json::string(name))];
        let members = members.into_iter();
        body.extend(members.map(|(key, value)| (key.to_string(), value)));
        http::send_named_event(self.out, name, &Json::Object(body).to_text())
    }

    /// Sends an event about the block that is open.
    fn about_block(&mut self, name: &str, key: &str, value: Json) -> std::io::Result<()> {
        let index = Json::Number(self.index as f64);
        self.event(name, [("index", index), (key, value)])
    }

    fn close(&mut self) -> std::io::Result<()> {
        if self.open.take().is_some() {
            let index = Json::Number(self.index as f64);
            self.event("content_block_stop", [("index", index)])?;
            self.index += 1;
        }
        Ok(())
    }

    /// Sends a piece of reasoning or of text.
    fn piece(&mut self, reasoning: bool, text: &str) -> std::io::Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let open = Some(if reasoning {
            Open::Reasoning
        } else {
            Open::Text
        });
        if self.open != open {
            self.close()?;
            self.open = open;
            self.about_block("content_block_start", "content_block", block(reasoning, ""))?;
        }
        let (kind, field) = match reasoning {
            true => ("thinking_delta", "thinking"),
            false => ("text_delta", "text"),
        };
        let delta = Json::object([("type", Json::string(kind)), (field, Json::string(text))]);
        self.about_block("content_block_delta", "delta", delta)
    }

    /// Sends what is new of tool calls, each a block of its own. A block stays
    /// open for more until the next one, or the end.
    fn calls(&mut self, calls: &[CallNews<'_>]) -> std::io::Result<()> {
        for news in calls {
            let open = Some(Open::Call(news.index));
            if self.open != open {
                self.close()?;
                self.open = open;
                let begun = call_block(news.call, Json::Object(Vec::new()));
                self.about_block("content_block_start", "content_block", begun)?;
            }
            let delta = Json::object([
                ("type", Json::string("input_json_delta")),
                ("partial_json", Json::string(news.arguments)),
            ]);
            self.about_block("content_block_delta", "delta", delta)?;
        }
        Ok(())
    }
}

/// A list of members under construction.
type Members = Vec<(String, Json)>;

/// A message in OpenAI's form.
fn plain(role: &str, content: String) -> Members {
    vec![
        ("role".to_string(), Json::string(role)),
        ("content".to_string(), Json::String(content)),
    ]
}

/// The text of content, which is a string or a list of text blocks.
fn text_of(content: &Json) -> Result<String, String> {
    match content {
        Json::String(text) => Ok(text.clone()),
        Json::Null => Ok(String::new()),
        Json::Array(blocks) => {
            let mut text = String::new();
            for block in blocks {
                match block.get("type").and_then(Json::as_str) {
                    Some("text") => {
                        let part = block.get("text").and_then(Json::as_str);
                        text.push_str(part.unwrap_or_default());
                    }
                    other => return Err(unsupported(other)),
                }
            }
            Ok(text)
        }
        _ => Err("content must be a string or a list of blocks".to_string()),
    }
}

fn unsupported(kind: Option<&str>) -> String {
    format!("unsupported content block '{}'", kind.unwrap_or("?"))
}

/// Adds a message of Anthropic's form to `messages` in OpenAI's. Results of
/// tools become messages of their own.
fn translate_message(message: &Json, messages: &mut Vec<Json>) -> Result<(), String> {
    let role = message.get("role").and_then(Json::as_str);
    let role = role.ok_or("a message has no 'role'")?;
    let content = message.get("content").unwrap_or(&Json::Null);
    let Json::Array(blocks) = content else {
        messages.push(Json::Object(plain(role, text_of(content)?)));
        return Ok(());
    };
    let (mut text, mut reasoning) = (String::new(), String::new());
    let mut calls = Vec::new();
    let mut results = 0;
    for block in blocks {
        let field = |name: &str| block.get(name).unwrap_or(&Json::Null);
        let string = |name: &str| field(name).as_str().unwrap_or_default();
        match (string("type"), role) {
            ("text", _) => text.push_str(string("text")),
            ("thinking", "assistant") => reasoning.push_str(string("thinking")),
            ("redacted_thinking", "assistant") => {}
            ("tool_use", "assistant") => {
                let function = Json::object([
                    ("name", field("name").clone()),
                    ("arguments", field("input").clone()),
                ]);
                calls.push(Json::object([
                    ("id", field("id").clone()),
                    ("type", Json::string("function")),
                    ("function", function),
                ]));
            }
            ("tool_result", "user") => {
                let mut result = plain("tool", text_of(field("content"))?);
                result.push(("tool_call_id".to_string(), field("tool_use_id").clone()));
                messages.push(Json::Object(result));
                results += 1;
            }
            (other, _) => return Err(unsupported(Some(other))),
        }
    }
    // Results alone need no message after them.
    if role == "user" && results > 0 && text.is_empty() {
        return Ok(());
    }
    let mut members = plain(role, text);
    if !reasoning.is_empty() {
        members.push(("reasoning_content".to_string(), Json::String(reasoning)));
    }
    if !calls.is_empty() {
        members.push(("tool_calls".to_string(), Json::Array(calls)));
    }
    messages.push(Json::Object(members));
    Ok(())
}

/// A request for `/v1/messages` in the form of OpenAI's API.
fn translate(body: &Json) -> Result<Json, String> {
    let mut messages = Vec::new();
    let system = text_of(body.get("system").unwrap_or(&Json::Null))?;
    if !system.is_empty() {
        messages.push(Json::Object(plain("system", system)));
    }
    let given = body.get("messages").and_then(Json::as_array);
    for message in given.ok_or("'messages' must be an array")? {
        translate_message(message, &mut messages)?;
    }
    let mut members: Members = vec![("messages".to_string(), Json::Array(messages))];
    for (name, theirs) in [
        ("max_tokens", "max_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("stop_sequences", "stop"),
        ("stream", "stream"),
    ] {
        if let Some(value) = body.get(name) {
            members.push((theirs.to_string(), value.clone()));
        }
    }
    let mut set = |name: &str, value: Json| members.push((name.to_string(), value));

    // Tools that run on Anthropic's servers have no schema, and are left out.
    let tools = body
        .get("tools")
        .and_then(Json::as_array)
        .unwrap_or_default();
    let tools = tools.iter().filter_map(|tool| {
        let schema = tool.get("input_schema")?.clone();
        let mut function = vec![
            ("name".to_string(), tool.get("name")?.clone()),
            ("parameters".to_string(), schema),
        ];
        if let Some(text) = tool.get("description") {
            function.insert(1, ("description".to_string(), text.clone()));
        }
        Some(Json::object([
            ("type", Json::string("function")),
            ("function", Json::Object(function)),
        ]))
    });
    let tools: Vec<Json> = tools.collect();
    if !tools.is_empty() {
        set("tools", Json::Array(tools));
    }
    if let Some(choice) = body.get("tool_choice") {
        match choice.get("type").and_then(Json::as_str) {
            Some("any") => set("tool_choice", Json::string("required")),
            Some("none") => set("tool_choice", Json::string("none")),
            Some("tool") => set("tool_choice", choice.clone()),
            _ => {}
        }
        if choice.get("disable_parallel_tool_use") == Some(&Json::Bool(true)) {
            set("parallel_tool_calls", Json::Bool(false));
        }
    }

    if let Some(thinking) = body.get("thinking") {
        let switch = match thinking.get("type").and_then(Json::as_str) {
            Some("enabled") => Some(true),
            Some("disabled") => Some(false),
            _ => None,
        };
        if let Some(on) = switch {
            let arguments = Json::object([("enable_thinking", Json::Bool(on))]);
            set("chat_template_kwargs", arguments);
        }
        if let Some(budget) = thinking.get("budget_tokens") {
            set("reasoning_budget", budget.clone());
        }
    }
    if let Some(config) = body.get("output_config") {
        match config.get("effort").and_then(Json::as_str) {
            Some(effort @ ("low" | "medium" | "xhigh" | "max")) => {
                set("reasoning_effort", Json::string(effort));
            }
            Some(_) => set("reasoning_effort", Json::string("high")),
            None => {}
        }
        if let Some(schema) = config.get("format").and_then(|format| format.get("schema")) {
            set("json_schema", schema.clone());
        }
    }
    Ok(Json::Object(members))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn translated(body: &str) -> Json {
        translate(&Json::parse(body).unwrap()).unwrap()
    }

    #[test]
    fn conversations_are_rewritten() {
        let body = translated(
            r#"{"model": "m", "max_tokens": 50, "stop_sequences": ["X"], "stream": true,
                "system": [{"type": "text", "text": "Be ", "cache_control": {}},
                           {"type": "text", "text": "brief."}],
                "messages": [
                  {"role": "user", "content": "Weather?"},
                  {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Hm.", "signature": "s"},
                    {"type": "text", "text": "I look."},
                    {"type": "tool_use", "id": "a", "name": "weather", "input": {"city": "Oslo"}}]},
                  {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a",
                     "content": [{"type": "text", "text": "Rain"}]}]}],
                "tools": [{"name": "weather", "description": "d", "input_schema": {"type": "object"}},
                          {"type": "web_search_20250305", "name": "web_search"}],
                "tool_choice": {"type": "tool", "name": "weather",
                                "disable_parallel_tool_use": true},
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "output_config": {"effort": "max", "format": {"type": "json_schema",
                                  "schema": {"type": "array"}}}}"#,
        );
        let expected = r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Weather?"},{"role":"assistant","content":"I look.","reasoning_content":"Hm.","tool_calls":[{"id":"a","type":"function","function":{"name":"weather","arguments":{"city":"Oslo"}}}]},{"role":"tool","content":"Rain","tool_call_id":"a"}],"max_tokens":50,"stop":["X"],"stream":true,"tools":[{"type":"function","function":{"name":"weather","description":"d","parameters":{"type":"object"}}}],"tool_choice":{"type":"tool","name":"weather","disable_parallel_tool_use":true},"parallel_tool_calls":false,"chat_template_kwargs":{"enable_thinking":true},"reasoning_budget":1024,"reasoning_effort":"max","json_schema":{"type":"array"}}"#;
        assert_eq!(body.to_text(), expected);
        // And the engine reads it.
        let defaults = smallm::SamplerConfig::default();
        let job = Job::from_json(&body, Kind::Chat, &defaults, None).unwrap();
        assert!(job.stream && !job.parallel_calls);
        assert_eq!(job.options.reasoning_budget, Some(1024));
    }

    #[test]
    fn what_cannot_be_answered_is_refused() {
        let refused = |content: &str| {
            let body = format!(r#"{{"messages": [{{"role": "user", "content": {content}}}]}}"#);
            translate(&Json::parse(&body).unwrap()).unwrap_err()
        };
        assert!(refused(r#"[{"type": "image", "source": {}}]"#).contains("'image'"));
        assert!(refused("3").contains("string"));
        assert!(translate(&Json::parse("{}").unwrap()).is_err());
    }

    #[test]
    fn answers_are_streamed_in_blocks() {
        let mut out = Vec::new();
        let mut blocks = Blocks {
            out: &mut out,
            index: 0,
            open: None,
        };
        blocks.piece(true, "Hm").unwrap();
        blocks.piece(true, ".").unwrap();
        blocks.piece(false, "").unwrap();
        blocks.piece(false, "Yes").unwrap();
        let call = ToolCall {
            id: "a".to_string(),
            name: "f".to_string(),
            arguments: "{\"x\":1}".to_string(),
        };
        let mut sent = SentCalls::default();
        let mut begun = call.clone();
        begun.arguments.truncate(4);
        blocks.calls(&sent.news(&[begun])).unwrap();
        let calls = [call.clone(), call];
        blocks.calls(&sent.news(&calls)).unwrap();
        assert!(sent.news(&calls).is_empty());
        blocks.close().unwrap();
        let text = String::from_utf8(out).unwrap();
        let events: Vec<&str> = text
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .collect();
        let delta = |index: usize, delta: &str| {
            format!(r#"{{"type":"content_block_delta","index":{index},"delta":{delta}}}"#)
        };
        let stop = |index: usize| format!(r#"{{"type":"content_block_stop","index":{index}}}"#);
        assert_eq!(events.len(), 14, "{text}");
        assert_eq!(
            events[0],
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#
        );
        assert_eq!(
            events[2],
            delta(0, r#"{"type":"thinking_delta","thinking":"."}"#)
        );
        assert_eq!(events[3], stop(0));
        assert_eq!(events[5], delta(1, r#"{"type":"text_delta","text":"Yes"}"#));
        assert_eq!(
            events[7],
            r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"a","name":"f","input":{}}}"#
        );
        assert_eq!(
            events[8],
            delta(2, r#"{"type":"input_json_delta","partial_json":"{\"x\""}"#)
        );
        assert_eq!(
            events[9],
            delta(2, r#"{"type":"input_json_delta","partial_json":":1}"}"#)
        );
        assert_eq!(events[10], stop(2));
        assert_eq!(events[13], stop(3));
    }
}
