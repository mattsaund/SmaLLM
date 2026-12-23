//! OpenAI's Responses API.
//!
//! | Method | Path                         | Purpose                     |
//! |--------|------------------------------|-----------------------------|
//! | POST   | `/v1/responses`              | Answers a conversation.     |
//! | POST   | `/v1/responses/input_tokens` | Counts the prompt's tokens. |
//!
//! A conversation is a list of items here: messages, reasoning, calls of
//! tools and what the tools gave. A request is rewritten as one for a chat,
//! which is read like any other. The answer is a list of items too, and the
//! events of a stream build that list up.
//!
//! No response is stored, so each request has to bring the whole conversation.
//! The context still holds what it read of it the last time.

use std::io;

use smallm::Tokenizer;
use smallm::chat::ToolCall;
use smallm::generate::{Finish, Piece, Stats};
use smallm::json::Json;
use smallm::request::{CallNews, Job, Kind, SentCalls, function_tool};

use super::api::{Server, context, parse_body, run, send_error, send_json, unix_time};
use super::http::{self, Client, Request};
use super::response::{Scored, object, probabilities, timings};

impl Server {
    /// Handles `/v1/responses`.
    pub(super) fn responses(&self, request: &Request, out: &mut impl Client) -> io::Result<()> {
        let read = self.read_response(request).and_then(|(body, mut job)| {
            let (pool, tokens) = self.prepare(&mut job)?;
            Ok((body, job, pool, tokens))
        });
        let (body, job, pool, tokens) = match read {
            Ok(read) => read,
            Err(message) => return send_error(out, 400, &message),
        };
        let mut session = context(pool, &job, &tokens);
        let next_id = || self.unique_id();
        let mut answer = Answer {
            out,
            body: &body,
            job: &job,
            tokenizer: self.model.tokenizer(),
            model: &self.model_id,
            id: format!("resp_{}", self.unique_id()),
            next_id: &next_id,
            created: unix_time(),
            sent: 0,
            output: Vec::new(),
            open: None,
            calls: SentCalls::default(),
        };
        answer.begin()?;
        let result = run(&mut session, &tokens, &job, &job.options, |piece| {
            answer.add(&piece).is_ok() && (job.stream || !answer.out.gone())
        });
        // The context is free for others while the client reads the rest.
        drop(session);
        match result {
            Ok(stats) => {
                self.log(&answer.id, &stats);
                answer.end(&stats)
            }
            Err(error) => answer.fail(&error.to_string()),
        }
    }

    /// Handles `/v1/responses/input_tokens`.
    pub(super) fn response_tokens(
        &self,
        request: &Request,
        out: &mut impl Client,
    ) -> io::Result<()> {
        let read = self.read_response(request);
        match read.and_then(|(_, mut job)| Ok(self.prepare(&mut job)?.1.len())) {
            Ok(tokens) => {
                let body = Json::object([
                    ("object", Json::string("response.input_tokens")),
                    ("input_tokens", number(tokens)),
                ]);
                send_json(out, 200, &body)
            }
            Err(message) => send_error(out, 400, &message),
        }
    }

    /// The body of a request, and what it asks for.
    fn read_response(&self, request: &Request) -> Result<(Json, Job), String> {
        let body = parse_body(request)?;
        let chat = translate(&body)?;
        let mut job = Job::from_json(&chat, Kind::Chat, &self.sampler, self.seed)?;
        job.live_calls = true;
        Ok((body, job))
    }
}

fn number(count: usize) -> Json {
    Json::Number(count as f64)
}

/// A setting as someone would write it, such as 0.7 for the float next to it.
fn setting(value: f32) -> Json {
    Json::Number(value.to_string().parse().unwrap_or(f64::from(value)))
}

/// An item of a response.
#[derive(Debug)]
enum Item {
    Reasoning(String),
    /// A message, and how likely its tokens were, if the request asks.
    Message(String, Vec<Json>),
    /// The call of this number.
    Call(usize, ToolCall),
}

impl Item {
    /// The item as the API shows it.
    fn to_json(&self, id: &str, status: &str) -> Json {
        // One that has just begun has no content.
        let content = self.part().filter(|_| status != "in_progress");
        let content = ("content", Json::Array(content.into_iter().collect()));
        let (kind, members) = match self {
            Item::Reasoning(_) => (
                "reasoning",
                vec![("summary", Json::Array(Vec::new())), content],
            ),
            Item::Message(..) => (
                "message",
                vec![("role", Json::string("assistant")), content],
            ),
            Item::Call(_, call) => (
                "function_call",
                vec![
                    ("call_id", Json::string(&call.id)),
                    ("name", Json::string(&call.name)),
                    ("arguments", Json::string(&call.arguments)),
                ],
            ),
        };
        let head = [
            ("id", Json::string(id)),
            ("type", Json::string(kind)),
            ("status", Json::string(status)),
        ];
        object(head.into_iter().chain(members))
    }

    /// What its content holds. A call has none.
    fn part(&self) -> Option<Json> {
        match self {
            Item::Reasoning(text) => Some(Json::object([
                ("type", Json::string("reasoning_text")),
                ("text", Json::string(text)),
            ])),
            Item::Message(text, likely) => Some(Json::object([
                ("type", Json::string("output_text")),
                ("text", Json::string(text)),
                ("annotations", Json::Array(Vec::new())),
                ("logprobs", Json::Array(likely.clone())),
            ])),
            Item::Call(..) => None,
        }
    }

    /// How the names of such items begin.
    fn prefix(&self) -> &'static str {
        match self {
            Item::Reasoning(_) => "rs",
            Item::Message(..) => "msg",
            Item::Call(..) => "fc",
        }
    }
}

/// A response in progress. A stream sends an event for each step, and a whole
/// response is sent at the end. Both are built the same way.
struct Answer<'a, C> {
    out: &'a mut C,
    /// The request, whose settings the response repeats.
    body: &'a Json,
    job: &'a Job,
    tokenizer: &'a Tokenizer,
    /// The name that clients know the model by.
    model: &'a str,
    id: String,
    /// Makes a part of a name that no other item has.
    next_id: &'a dyn Fn() -> String,
    created: u64,
    /// How many events were sent.
    sent: usize,
    /// The items that are finished.
    output: Vec<Json>,
    /// The one that is written now, and its name.
    open: Option<(String, Item)>,
    /// What was seen of the calls of tools.
    calls: SentCalls,
}

impl<C: Client> Answer<'_, C> {
    /// Sends the first events.
    fn begin(&mut self) -> io::Result<()> {
        if !self.job.stream {
            return Ok(());
        }
        http::start_events(self.out)?;
        for kind in ["response.created", "response.in_progress"] {
            let response = self.response("in_progress", None, []);
            self.event(kind, [("response", response)])?;
        }
        Ok(())
    }

    /// Sends an event, if the response is a stream. Its name is its type too.
    fn event<'n>(
        &mut self,
        kind: &str,
        members: impl IntoIterator<Item = (&'n str, Json)>,
    ) -> io::Result<()> {
        if !self.job.stream {
            return Ok(());
        }
        let head = [
            ("type", Json::string(kind)),
            ("sequence_number", number(self.sent)),
        ];
        self.sent += 1;
        let body = object(head.into_iter().chain(members));
        http::send_named_event(self.out, kind, &body.to_text())
    }

    /// Sends an event about the item that is written now. One with content
    /// has a single part.
    fn about<const N: usize>(
        &mut self,
        kind: &str,
        id: &str,
        content: bool,
        members: [(&str, Json); N],
    ) -> io::Result<()> {
        let place = [
            ("item_id", Json::string(id)),
            ("output_index", number(self.output.len())),
        ];
        let content = content.then(|| ("content_index", number(0)));
        self.event(kind, place.into_iter().chain(content).chain(members))
    }

    /// Adds what the model wrote.
    fn add(&mut self, piece: &Piece<'_>) -> io::Result<()> {
        let calls = [piece.begun, piece.calls].concat();
        if !calls.is_empty() {
            let news = self.calls.news(self.job.allowed_calls(&calls));
            return news.iter().try_for_each(|news| self.add_call(news));
        }
        let scored: Vec<Scored> = piece.tokens.iter().map(Scored::from).collect();
        let likely = match probabilities(self.tokenizer, &scored, self.job.options.drawn) {
            Json::Array(likely) => likely,
            _ => Vec::new(),
        };
        if piece.text.is_empty() && likely.is_empty() {
            return Ok(());
        }
        let goes_on = match &self.open {
            Some((_, Item::Reasoning(_))) => piece.reasoning,
            Some((_, Item::Message(..))) => !piece.reasoning,
            _ => false,
        };
        if !goes_on {
            self.start(match piece.reasoning {
                true => Item::Reasoning(String::new()),
                false => Item::Message(String::new(), Vec::new()),
            })?;
        }
        let Some((id, item)) = &mut self.open else {
            return Ok(());
        };
        let id = id.clone();
        let delta = ("delta", Json::string(piece.text));
        match item {
            Item::Message(text, all) => {
                text.push_str(piece.text);
                all.extend_from_slice(&likely);
                let members = [delta, ("logprobs", Json::Array(likely))];
                self.about("response.output_text.delta", &id, true, members)
            }
            Item::Reasoning(text) => {
                text.push_str(piece.text);
                self.about("response.reasoning_text.delta", &id, true, [delta])
            }
            Item::Call(..) => Ok(()),
        }
    }

    /// Adds what is new of a call.
    fn add_call(&mut self, news: &CallNews<'_>) -> io::Result<()> {
        if news.first {
            let mut call = news.call.clone();
            call.arguments.clear();
            self.start(Item::Call(news.index, call))?;
        }
        match &mut self.open {
            Some((id, Item::Call(index, call))) if *index == news.index => {
                call.arguments.push_str(news.arguments);
                let id = id.clone();
                let delta = [("delta", Json::string(news.arguments))];
                self.about("response.function_call_arguments.delta", &id, false, delta)
            }
            _ => Ok(()),
        }
    }

    /// Begins an item. The one before it is finished.
    fn start(&mut self, item: Item) -> io::Result<()> {
        self.finish("completed")?;
        let id = format!("{}_{}", item.prefix(), (self.next_id)());
        let index = ("output_index", number(self.output.len()));
        let begun = ("item", item.to_json(&id, "in_progress"));
        let part = item.part();
        self.open = Some((id.clone(), item));
        self.event("response.output_item.added", [index, begun])?;
        match part {
            Some(part) => {
                let part = [("part", part)];
                self.about("response.content_part.added", &id, true, part)
            }
            None => Ok(()),
        }
    }

    /// Finishes the item that is written now, if there is one.
    fn finish(&mut self, status: &str) -> io::Result<()> {
        let Some((id, item)) = self.open.take() else {
            return Ok(());
        };
        match &item {
            Item::Reasoning(text) => {
                let text = [("text", Json::string(text))];
                self.about("response.reasoning_text.done", &id, true, text)?;
            }
            Item::Message(text, likely) => {
                let likely = ("logprobs", Json::Array(likely.clone()));
                let text = [("text", Json::string(text)), likely];
                self.about("response.output_text.done", &id, true, text)?;
            }
            Item::Call(_, call) => {
                let whole = [
                    ("name", Json::string(&call.name)),
                    ("arguments", Json::string(&call.arguments)),
                ];
                let kind = "response.function_call_arguments.done";
                self.about(kind, &id, false, whole)?;
            }
        }
        if let Some(part) = item.part() {
            self.about("response.content_part.done", &id, true, [("part", part)])?;
        }
        let done = item.to_json(&id, status);
        let index = ("output_index", number(self.output.len()));
        self.output.push(done.clone());
        self.event("response.output_item.done", [index, ("item", done)])
    }

    /// Ends the response.
    fn end(mut self, stats: &Stats) -> io::Result<()> {
        // What the limit cut off is not whole. OpenAI has no name for a full
        // context.
        let (status, reason) = match stats.finish {
            Finish::Length | Finish::Context => ("incomplete", Some("max_output_tokens")),
            _ => ("completed", None),
        };
        let silent = |item: &Json| item.get("type").and_then(Json::as_str) == Some("reasoning");
        if status == "completed"
            && self
                .open
                .as_ref()
                .is_none_or(|(_, item)| matches!(item, Item::Reasoning(_)))
            && self.output.iter().all(silent)
        {
            // An answer without a word is a message all the same.
            self.start(Item::Message(String::new(), Vec::new()))?;
        }
        self.finish(status)?;
        let details = reason.map(|reason| Json::object([("reason", Json::string(reason))]));
        let done = [
            ("completed_at", Json::Number(unix_time() as f64)),
            ("incomplete_details", details.unwrap_or(Json::Null)),
        ];
        let response = self.response(status, Some(stats), done);
        let timings = ("timings", timings(stats));
        if self.job.stream {
            let kind = format!("response.{status}");
            return self.event(&kind, [("response", response), timings]);
        }
        let mut response = response;
        if let Json::Object(members) = &mut response {
            members.push((timings.0.to_string(), timings.1));
        }
        send_json(self.out, 200, &response)
    }

    /// Ends a response that broke off.
    fn fail(mut self, message: &str) -> io::Result<()> {
        if !self.job.stream {
            return send_error(self.out, 500, message);
        }
        self.finish("incomplete")?;
        let error = Json::object([
            ("code", Json::string("server_error")),
            ("message", Json::string(message)),
        ]);
        let response = self.response("failed", None, [("error", error)]);
        self.event("response.failed", [("response", response)])
    }

    /// The response as it is now. `known` are the members that only its end
    /// brings.
    fn response<const N: usize>(
        &self,
        status: &str,
        stats: Option<&Stats>,
        known: [(&str, Json); N],
    ) -> Json {
        let given = |name: &str| self.body.get(name).cloned().unwrap_or(Json::Null);
        let or = |name: &str, default: Json| match given(name) {
            Json::Null => default,
            given => given,
        };
        let sampler = &self.job.options.sampler;
        let plain = Json::object([("type", Json::string("text"))]);
        let members = [
            ("id", Json::string(&self.id)),
            ("object", Json::string("response")),
            ("created_at", Json::Number(self.created as f64)),
            ("completed_at", Json::Null),
            ("status", Json::string(status)),
            ("error", Json::Null),
            ("incomplete_details", Json::Null),
            ("model", Json::string(self.model)),
            ("output", Json::Array(self.output.clone())),
            ("usage", stats.map_or(Json::Null, usage)),
            ("instructions", given("instructions")),
            ("tools", or("tools", Json::Array(Vec::new()))),
            ("tool_choice", or("tool_choice", Json::string("auto"))),
            ("parallel_tool_calls", Json::Bool(self.job.parallel_calls)),
            ("max_tool_calls", given("max_tool_calls")),
            ("max_output_tokens", given("max_output_tokens")),
            ("text", or("text", Json::object([("format", plain)]))),
            (
                "reasoning",
                or("reasoning", Json::object([("effort", Json::Null)])),
            ),
            ("temperature", setting(sampler.temperature)),
            ("top_p", setting(sampler.top_p)),
            ("presence_penalty", setting(sampler.presence_penalty)),
            ("frequency_penalty", setting(sampler.frequency_penalty)),
            ("top_logprobs", or("top_logprobs", number(0))),
            ("truncation", or("truncation", Json::string("disabled"))),
            ("previous_response_id", Json::Null),
            ("background", Json::Bool(false)),
            ("store", Json::Bool(false)),
            ("service_tier", Json::string("default")),
            ("metadata", or("metadata", Json::Object(Vec::new()))),
            ("user", given("user")),
            ("safety_identifier", given("safety_identifier")),
            ("prompt_cache_key", given("prompt_cache_key")),
        ];
        let mut known = known.into_iter().collect::<Vec<_>>();
        object(members.into_iter().map(|(name, value)| {
            match known.iter().position(|(other, _)| *other == name) {
                Some(place) => known.swap_remove(place),
                None => (name, value),
            }
        }))
    }
}

/// The tokens that a response took. Those that were in the context already
/// count as read from a cache.
fn usage(stats: &Stats) -> Json {
    let read = [
        ("cached_tokens", number(stats.reused_tokens)),
        ("cache_write_tokens", number(0)),
    ];
    let thought = [("reasoning_tokens", number(stats.reasoning_tokens))];
    let all = stats.prompt_tokens + stats.generated_tokens;
    Json::object([
        ("input_tokens", number(stats.prompt_tokens)),
        ("input_tokens_details", Json::object(read)),
        ("output_tokens", number(stats.generated_tokens)),
        ("output_tokens_details", Json::object(thought)),
        ("total_tokens", number(all)),
    ])
}

/// A message of a chat that items make up.
struct Message {
    role: &'static str,
    content: Vec<Json>,
    reasoning: String,
    calls: Vec<Json>,
    /// The call that it has the result of.
    answers: Option<Json>,
}

impl Message {
    fn new(role: &'static str, content: Vec<Json>) -> Message {
        Message {
            role,
            content,
            reasoning: String::new(),
            calls: Vec::new(),
            answers: None,
        }
    }

    /// The message as a chat has it.
    fn into_json(self) -> Json {
        let thought = Some(self.reasoning).filter(|text| !text.is_empty());
        let calls = Some(self.calls).filter(|calls| !calls.is_empty());
        let members = [
            Some(("role", Json::string(self.role))),
            Some(("content", Json::Array(self.content))),
            thought.map(|text| ("reasoning_content", Json::String(text))),
            calls.map(|calls| ("tool_calls", Json::Array(calls))),
            self.answers.map(|id| ("tool_call_id", id)),
        ];
        object(members.into_iter().flatten())
    }
}

/// A part of a message with this text.
fn text_part(text: &str) -> Json {
    Json::object([("type", Json::string("text")), ("text", Json::string(text))])
}

/// The content of an item as a chat has it. It is a text or a list of parts.
fn parts(content: &Json) -> Result<Vec<Json>, String> {
    let list = match content {
        Json::Null => return Ok(Vec::new()),
        Json::String(text) => return Ok(vec![text_part(text)]),
        Json::Array(list) => list,
        _ => return Err("the content of an item must be a string or a list".to_string()),
    };
    let parts = list.iter().map(|part| {
        let text = |name: &str| part.get(name).and_then(Json::as_str);
        let kind = text("type").unwrap_or_default();
        let member = match kind {
            "input_text" | "output_text" | "text" => "text",
            "refusal" => "refusal",
            "input_image" => "image_url",
            // Such a part is the same in a chat.
            "input_audio" => return Ok(part.clone()),
            other => return Err(format!("unsupported content part '{other}'")),
        };
        match text(member) {
            Some(url) if member == "image_url" => Ok(Json::object([
                ("type", Json::string("image_url")),
                ("image_url", Json::string(url)),
            ])),
            Some(text) => Ok(text_part(text)),
            // OpenAI's API has images by the names of stored files as well.
            None => Err(format!("a part of the type '{kind}' needs '{member}'")),
        }
    });
    parts.collect()
}

/// Adds an item to the messages of a chat. What the model thought, said and
/// called in a row is one message there.
fn add_item(item: &Json, messages: &mut Vec<Message>) -> Result<(), String> {
    let field = |name: &str| item.get(name).unwrap_or(&Json::Null);
    let text = |name: &str| field(name).as_str().unwrap_or_default();
    // A message may leave out that it is one.
    let kind = match text("type") {
        "" if !text("role").is_empty() => "message",
        kind => kind,
    };
    let role = match (kind, text("role")) {
        ("message", "user") => "user",
        ("message", "system" | "developer") => "system",
        ("message", "assistant") | ("reasoning" | "function_call", _) => "assistant",
        ("function_call_output", _) => "tool",
        ("message", role) => return Err(format!("unsupported message role '{role}'")),
        ("item_reference", _) => {
            return Err("items are not stored here, so 'input' needs all of them".to_string());
        }
        (kind, _) => return Err(format!("unsupported input item '{kind}'")),
    };
    if role != "assistant" {
        let mut message = Message::new(role, Vec::new());
        message.content = parts(field(match role {
            "tool" => "output",
            _ => "content",
        }))?;
        message.answers = (role == "tool").then(|| field("call_id").clone());
        messages.push(message);
        return Ok(());
    }
    if messages.last().is_none_or(|last| last.role != role) {
        messages.push(Message::new(role, Vec::new()));
    }
    let Some(message) = messages.last_mut() else {
        return Ok(());
    };
    match kind {
        "message" => {
            let content = parts(field("content"))?;
            if !message.content.is_empty() {
                message.content.push(text_part("\n\n"));
            }
            message.content.extend(content);
        }
        "function_call" => {
            let function = [
                ("name", field("name").clone()),
                ("arguments", field("arguments").clone()),
            ];
            message.calls.push(Json::object([
                ("id", field("call_id").clone()),
                ("type", Json::string("function")),
                ("function", Json::object(function)),
            ]));
        }
        _ => {
            // What the model thought, or else the summary of it. OpenAI's own
            // models only give a text that nobody else can read.
            let texts = |name: &str| {
                let list = field(name).as_array().unwrap_or_default().iter();
                let texts = list.filter_map(|part| part.get("text")?.as_str());
                texts.collect::<Vec<_>>().join("\n\n")
            };
            let mut thought = texts("content");
            if thought.is_empty() {
                thought = texts("summary");
            }
            if !message.reasoning.is_empty() && !thought.is_empty() {
                message.reasoning.push_str("\n\n");
            }
            message.reasoning.push_str(&thought);
        }
    }
    Ok(())
}

/// The members of a request that a chat has in another form, or that mean
/// something else there.
const TRANSLATED: [&str; 13] = [
    "extra_params",
    "include",
    "input",
    "instructions",
    "max_output_tokens",
    "messages",
    "n",
    "prompt",
    "reasoning",
    "text",
    "tool_choice",
    "tools",
    "top_logprobs",
];

/// A request for `/v1/responses` as one for a chat. Members that only
/// llama.cpp's server or this one knows stay as they are, and so do those in
/// `extra_params`, where some clients put them.
fn translate(body: &Json) -> Result<Json, String> {
    fn given<'a>(object: &'a Json, name: &str) -> Option<&'a Json> {
        object.get(name).filter(|value| **value != Json::Null)
    }
    for name in ["previous_response_id", "conversation"] {
        if given(body, name).is_some() {
            return Err(format!(
                "'{name}' is not supported, since responses are not stored here: 'input' needs \
                 the whole conversation"
            ));
        }
    }
    if given(body, "prompt").is_some() {
        return Err("stored prompts ('prompt') are not supported".to_string());
    }
    if given(body, "background").and_then(Json::as_bool) == Some(true) {
        return Err("'background' is not supported".to_string());
    }

    let mut messages = Vec::new();
    if let Some(instructions) = given(body, "instructions") {
        messages.push(Message::new("system", parts(instructions)?));
    }
    match given(body, "input") {
        Some(Json::Array(items)) => {
            for item in items {
                add_item(item, &mut messages)?;
            }
        }
        Some(text @ Json::String(_)) => messages.push(Message::new("user", parts(text)?)),
        _ => return Err("'input' must be a string or a list of items".to_string()),
    }
    if messages.is_empty() {
        return Err("'input' is empty".to_string());
    }
    let messages = messages.into_iter().map(Message::into_json).collect();
    let mut chat = vec![("messages".to_string(), Json::Array(messages))];
    let mut set = |name: &str, value: Json| chat.push((name.to_string(), value));

    // Only functions run where the client is. The others are OpenAI's.
    let tools = given(body, "tools").map(|tools| tools.as_array().ok_or("'tools' must be a list"));
    let is_function = |tool: &&Json| tool.get("type").and_then(Json::as_str) == Some("function");
    let tools = tools.transpose()?.unwrap_or_default().iter();
    let mut tools: Vec<Json> = tools.filter(is_function).map(function_tool).collect();
    if let Some(choice) = given(body, "tool_choice") {
        match choice.get("type").and_then(Json::as_str) {
            // Some of the tools, of which it may or has to call one.
            Some("allowed_tools") => {
                let allowed = choice.get("tools").and_then(Json::as_array);
                let allowed = allowed.unwrap_or_default();
                tools.retain(|tool| {
                    let name = tool
                        .get("function")
                        .and_then(|function| function.get("name"));
                    allowed.iter().any(|other| other.get("name") == name)
                });
                let mode = choice.get("mode").cloned();
                set("tool_choice", mode.unwrap_or(Json::string("auto")));
            }
            None | Some("function") => set("tool_choice", choice.clone()),
            Some(other) => return Err(format!("unsupported 'tool_choice' '{other}'")),
        }
    }
    if !tools.is_empty() {
        set("tools", Json::Array(tools));
    }

    if let Some(most) = given(body, "max_output_tokens") {
        set("max_tokens", most.clone());
    }
    let effort = given(body, "reasoning").and_then(|reasoning| given(reasoning, "effort"));
    if let Some(effort) = effort {
        set("reasoning_effort", effort.clone());
    }
    if let Some(format) = given(body, "text").and_then(|text| given(text, "format")) {
        // A schema is next to the format's type here.
        set(
            "response_format",
            match format.get("type").and_then(Json::as_str) {
                Some("json_schema") => Json::object([
                    ("type", Json::string("json_schema")),
                    ("json_schema", format.clone()),
                ]),
                _ => format.clone(),
            },
        );
    }
    let include = given(body, "include").and_then(Json::as_array);
    let include = include.unwrap_or_default().iter();
    let mut include = include.filter_map(Json::as_str);
    let top = given(body, "top_logprobs");
    let likely = include.any(|name| name == "message.output_text.logprobs");
    if likely || top.and_then(Json::as_usize).is_some_and(|top| top > 0) {
        set("logprobs", Json::Bool(true));
        set("top_logprobs", top.cloned().unwrap_or(number(0)));
    }

    // The first member of a name counts.
    let others = [given(body, "extra_params"), Some(body)];
    for others in others.into_iter().flatten() {
        if let Json::Object(members) = others {
            let own = members.iter();
            let own = own.filter(|(name, _)| !TRANSLATED.contains(&&name[..]));
            chat.extend(own.cloned());
        }
    }
    Ok(Json::Object(chat))
}

#[cfg(test)]
mod tests {
    use super::super::response::tests::tokenizer;
    use super::super::testing::{ask, server, test_model};
    use super::*;

    use std::cell::Cell;
    use std::time::Duration;

    use smallm::SamplerConfig;

    fn chat(body: &str) -> Result<Json, String> {
        translate(&Json::parse(body).unwrap())
    }

    #[test]
    fn a_request_becomes_one_for_a_chat() {
        let body = r#"{"model": "m", "instructions": "Be brief.", "stream": true, "min_p": 0.1,
            "input": [
                {"role": "developer", "content": "Today is Monday."},
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "Look: "},
                    {"type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "auto"}]},
                {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "short"}],
                 "content": [{"type": "reasoning_text", "text": "long"}]},
                {"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                 "content": [{"type": "output_text", "text": "I ask.", "annotations": []}]},
                {"type": "function_call", "id": "fc_1", "call_id": "a", "name": "f", "arguments": "{\"x\":1}"},
                {"type": "function_call", "call_id": "b", "name": "g", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "a", "output": "one"},
                {"type": "function_call_output", "call_id": "b",
                 "output": [{"type": "input_text", "text": "two"}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "short"}],
                 "encrypted_content": "?"},
                {"role": "assistant", "content": "Done."}],
            "tools": [
                {"type": "function", "name": "f", "description": "d", "parameters": {"type": "object"}, "strict": true},
                {"type": "function", "name": "g", "parameters": {"type": "object"}},
                {"type": "web_search"}],
            "tool_choice": {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "f"}]},
            "max_output_tokens": 9, "reasoning": {"effort": "xhigh", "summary": "auto"},
            "text": {"format": {"type": "json_schema", "name": "n", "strict": true, "schema": {"type": "object"}}},
            "include": ["message.output_text.logprobs"], "n": 3, "extra_params": {"seed": 4}}"#;
        let chat = chat(body).unwrap();
        let text = |name: &str| chat.get(name).map(Json::to_text).unwrap_or_default();
        let messages: Vec<String> = chat
            .get("messages")
            .and_then(Json::as_array)
            .unwrap()
            .iter()
            .map(Json::to_text)
            .collect();
        let expected = [
            r#"{"role":"system","content":[{"type":"text","text":"Be brief."}]}"#,
            r#"{"role":"system","content":[{"type":"text","text":"Today is Monday."}]}"#,
            r#"{"role":"user","content":[{"type":"text","text":"Look: "},{"type":"image_url","image_url":"data:image/png;base64,AA=="}]}"#,
            r#"{"role":"assistant","content":[{"type":"text","text":"I ask."}],"reasoning_content":"long","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}},{"id":"b","type":"function","function":{"name":"g","arguments":"{}"}}]}"#,
            r#"{"role":"tool","content":[{"type":"text","text":"one"}],"tool_call_id":"a"}"#,
            r#"{"role":"tool","content":[{"type":"text","text":"two"}],"tool_call_id":"b"}"#,
            r#"{"role":"assistant","content":[{"type":"text","text":"Done."}],"reasoning_content":"short"}"#,
        ];
        assert_eq!(messages, expected);
        for (name, value) in [
            (
                "tools",
                r#"[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object"},"strict":true}}]"#,
            ),
            ("tool_choice", r#""required""#),
            ("max_tokens", "9"),
            ("reasoning_effort", r#""xhigh""#),
            (
                "response_format",
                r#"{"type":"json_schema","json_schema":{"type":"json_schema","name":"n","strict":true,"schema":{"type":"object"}}}"#,
            ),
            ("logprobs", "true"),
            ("top_logprobs", "0"),
            ("stream", "true"),
            ("min_p", "0.1"),
            ("seed", "4"),
            ("n", ""),
        ] {
            assert_eq!(text(name), value, "{name}");
        }
        // It is one that chats understand, with the tools named in results.
        let job = Job::from_json(&chat, Kind::Chat, &SamplerConfig::default(), None).unwrap();
        assert_eq!((job.options.max_tokens, job.tools.len()), (9, 1));
        assert_eq!(job.images.len(), 1);
        let smallm::request::Input::Chat(messages) = &job.input else {
            panic!("a chat");
        };
        assert_eq!((&messages[4].name[..], &messages[5].name[..]), ("f", "g"));
    }

    #[test]
    fn what_is_not_there_is_refused() {
        for (body, words) in [
            (r#"{}"#, "'input' must be"),
            (r#"{"input": []}"#, "is empty"),
            (
                r#"{"input": "a", "previous_response_id": "resp_1"}"#,
                "whole conversation",
            ),
            (
                r#"{"input": "a", "conversation": "c"}"#,
                "whole conversation",
            ),
            (r#"{"input": "a", "prompt": {"id": "p"}}"#, "stored prompts"),
            (r#"{"input": "a", "background": true}"#, "'background'"),
            (
                r#"{"input": [{"type": "item_reference", "id": "m"}]}"#,
                "needs all of them",
            ),
            (
                r#"{"input": [{"type": "computer_call"}]}"#,
                "'computer_call'",
            ),
            (r#"{"input": [{"role": "cook", "content": "a"}]}"#, "'cook'"),
            (
                r#"{"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "f"}]}]}"#,
                "needs 'image_url'",
            ),
            (
                r#"{"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]}"#,
                "'input_file'",
            ),
            (r#"{"input": "a", "tools": {}}"#, "'tools' must be"),
            (r#"{"input": "a", "tool_choice": {"type": "mcp"}}"#, "'mcp'"),
        ] {
            let error = chat(body).unwrap_err();
            assert!(error.contains(words), "{body}: {error}");
        }
        // Members that are null are not there.
        let empty = r#"{"input": "a", "previous_response_id": null, "conversation": null,
            "prompt": null, "background": false, "instructions": null, "tools": null,
            "tool_choice": null, "reasoning": null, "text": null, "include": null,
            "max_output_tokens": null, "top_logprobs": null}"#;
        let empty = chat(empty).unwrap();
        let expected = r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"}]}]"#;
        assert!(empty.to_text().starts_with(expected), "{}", empty.to_text());
        assert!(empty.get("tools").is_none() && empty.get("logprobs").is_none());
    }

    /// The numbers of an answer that ended for `finish`.
    fn stats(finish: Finish) -> Stats {
        Stats {
            prompt_tokens: 7,
            reused_tokens: 2,
            prompt_time: Duration::ZERO,
            generated_tokens: 5,
            reasoning_tokens: 3,
            generate_time: Duration::ZERO,
            guessed_tokens: 0,
            accepted_tokens: 0,
            finish,
            stop: None,
            context_tokens: 12,
            context_size: 64,
            dropped_tokens: 0,
            context_bytes: 0,
        }
    }

    /// What a client gets for `pieces`: the body of a response, and the events
    /// of a stream.
    fn sent(pieces: &[Piece<'_>], finish: Finish) -> (Json, Vec<Json>) {
        let tokenizer = tokenizer();
        let get = |stream: bool| {
            let body = format!(r#"{{"input": "a", "stream": {stream}, "temperature": 0.7}}"#);
            let body = Json::parse(&body).unwrap();
            let chat = translate(&body).unwrap();
            let job = Job::from_json(&chat, Kind::Chat, &SamplerConfig::default(), None).unwrap();
            let count = Cell::new(0);
            let next_id = || {
                count.set(count.get() + 1);
                count.get().to_string()
            };
            let mut out = Vec::new();
            let mut answer = Answer {
                out: &mut out,
                body: &body,
                job: &job,
                tokenizer: &tokenizer,
                model: "m",
                id: "resp_1".to_string(),
                next_id: &next_id,
                created: 10,
                sent: 0,
                output: Vec::new(),
                open: None,
                calls: SentCalls::default(),
            };
            answer.begin().unwrap();
            for piece in pieces {
                answer.add(piece).unwrap();
            }
            answer.end(&stats(finish)).unwrap();
            String::from_utf8(out).unwrap()
        };
        let whole = get(false);
        let (_, whole) = whole.split_once("\r\n\r\n").unwrap();
        (Json::parse(whole).unwrap(), events(&get(true)))
    }

    /// The events of a stream, each with its own name and number.
    fn events(stream: &str) -> Vec<Json> {
        let (_, stream) = stream.split_once("\r\n\r\n").unwrap_or(("", stream));
        let events = stream
            .split("\n\n")
            .filter(|event| !event.trim().is_empty());
        let events = events.enumerate().map(|(index, event)| {
            let (name, data) = event.split_once("\ndata: ").unwrap();
            let data = Json::parse(data).unwrap();
            assert_eq!(name.trim(), format!("event: {}", text(&data, "type")));
            let number = data.get("sequence_number").and_then(Json::as_usize);
            assert_eq!(number, Some(index));
            data
        });
        events.collect()
    }

    /// The text at a path of members and places, such as `item.content.0.text`.
    fn text(value: &Json, path: &str) -> String {
        let found = path
            .split('.')
            .try_fold(value, |value, step| match step.parse::<usize>() {
                Ok(index) => value.as_array()?.get(index),
                Err(_) => value.get(step),
            });
        match found {
            Some(Json::String(text)) => text.clone(),
            Some(other) => other.to_text(),
            None => String::new(),
        }
    }

    fn piece(text: &str, reasoning: bool) -> Piece<'_> {
        Piece {
            text,
            reasoning,
            tokens: &[],
            calls: &[],
            begun: &[],
            ids: &[],
            samples: &[],
        }
    }

    #[test]
    fn a_response_is_built_from_its_events() {
        let call = |arguments: &str| {
            vec![ToolCall {
                id: "c".to_string(),
                name: "f".to_string(),
                arguments: arguments.to_string(),
            }]
        };
        let (begun, all) = (call("{\"x\""), call("{\"x\":1}"));
        let pieces = [
            piece("Hm", true),
            piece(".", true),
            piece("Yes", false),
            piece("!", false),
            Piece {
                begun: &begun,
                ..piece("", false)
            },
            Piece {
                calls: &all,
                ..piece("", false)
            },
        ];
        let (whole, events) = sent(&pieces, Finish::Calls);
        let kinds: Vec<String> = events.iter().map(|event| text(event, "type")).collect();
        let expected = [
            "created",
            "in_progress",
            "output_item.added",
            "content_part.added",
            "reasoning_text.delta",
            "reasoning_text.delta",
            "reasoning_text.done",
            "content_part.done",
            "output_item.done",
            "output_item.added",
            "content_part.added",
            "output_text.delta",
            "output_text.delta",
            "output_text.done",
            "content_part.done",
            "output_item.done",
            "output_item.added",
            "function_call_arguments.delta",
            "function_call_arguments.delta",
            "function_call_arguments.done",
            "output_item.done",
            "completed",
        ];
        assert_eq!(kinds, expected.map(|kind| format!("response.{kind}")));
        let shown = |index: usize, paths: &[&str]| -> Vec<String> {
            paths
                .iter()
                .map(|path| text(&events[index], path))
                .collect()
        };
        assert_eq!(
            shown(0, &["response.id", "response.status", "response.output"]),
            ["resp_1", "in_progress", "[]"]
        );
        let place = ["output_index", "content_index", "item_id"];
        assert_eq!(
            shown(2, &["item.type", "item.content"]),
            ["reasoning", "[]"]
        );
        assert_eq!(shown(5, &place), ["0", "0", "rs_1"]);
        assert_eq!(shown(6, &["text"]), ["Hm."]);
        assert_eq!(shown(11, &place), ["1", "0", "msg_2"]);
        assert_eq!(shown(12, &["delta", "logprobs"]), ["!", "[]"]);
        assert_eq!(
            shown(15, &["item.content.0.text", "item.status"]),
            ["Yes!", "completed"]
        );
        assert_eq!(
            shown(16, &["item.call_id", "item.name", "item.arguments"]),
            ["c", "f", ""]
        );
        assert_eq!(shown(17, &["delta", "item_id"]), ["{\"x\"", "fc_3"]);
        assert_eq!(shown(18, &["delta", "content_index"]), [":1}", ""]);
        assert_eq!(shown(19, &["arguments"]), ["{\"x\":1}"]);
        // What was finished on the way is what the response has at the end, and
        // the whole response is no other.
        let items: Vec<String> = [8, 15, 20].map(|index| text(&events[index], "item")).into();
        let output = format!("[{}]", items.join(","));
        assert_eq!(text(&events[21], "response.output"), output);
        assert_eq!(text(&whole, "output"), output);
        assert_eq!(text(&whole, "status"), "completed");
        assert_eq!(text(&whole, "temperature"), "0.7");
        assert_eq!(
            text(&whole, "usage"),
            r#"{"input_tokens":7,"input_tokens_details":{"cached_tokens":2,"cache_write_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":3},"total_tokens":12}"#
        );
    }

    #[test]
    fn an_answer_can_be_cut_or_empty() {
        let (whole, events) = sent(&[piece("One, t", false)], Finish::Length);
        for response in [&whole, events.last().unwrap().get("response").unwrap()] {
            assert_eq!(text(response, "status"), "incomplete");
            assert_eq!(
                text(response, "incomplete_details.reason"),
                "max_output_tokens"
            );
            assert_eq!(text(response, "output.0.status"), "incomplete");
        }
        assert_eq!(text(events.last().unwrap(), "type"), "response.incomplete");
        // A model that says nothing gives an empty message, after what it
        // thought.
        for (pieces, items) in [(vec![], 1), (vec![piece("Hm", true)], 2)] {
            let (whole, _) = sent(&pieces, Finish::End);
            let output = whole.get("output").and_then(Json::as_array).unwrap();
            assert_eq!(output.len(), items);
            assert_eq!(text(&output[items - 1], "content.0.text"), "");
            assert_eq!(text(&output[items - 1], "type"), "message");
        }
        // One that was cut while it still thought has none.
        let (whole, _) = sent(&[piece("Hm", true)], Finish::Length);
        assert_eq!(text(&whole, "output.0.type"), "reasoning");
        assert_eq!(text(&whole, "output.1"), "");
    }

    #[test]
    fn a_model_answers_in_items() {
        let Some(model) = test_model("Qwen3-0.6B-Q4_K_M.gguf") else {
            return;
        };
        let server = server(&model, 2048);
        let send = |path: &str, body: &str| {
            let (status, _, body) = ask(&server, path, "application/json", body.as_bytes());
            let body = String::from_utf8(body).unwrap();
            assert_eq!(status, 200, "{body}");
            body
        };
        let tools = r#"[{"type": "function", "name": "get_weather", "description": "The weather of a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]"#;
        let rest = format!(
            r#""tools": {tools}, "temperature": 0, "cache_prompt": false, "max_output_tokens": 300"#
        );
        let question = r#"{"role": "user", "content": "What is the weather in Oslo?"}"#;
        let request = format!(r#"{{"input": [{question}], {rest}"#);
        let whole = Json::parse(&send("/v1/responses", &format!("{request}}}"))).unwrap();
        let stream = send("/v1/responses", &format!(r#"{request}, "stream": true}}"#));
        let events = events(&stream);
        let streamed = events.last().unwrap().get("response").unwrap();
        for path in [
            "output.0.type",
            "output.0.content",
            "output.1.arguments",
            "usage",
        ] {
            assert_eq!(text(&whole, path), text(streamed, path), "{path}");
        }
        assert_eq!(text(&whole, "output.0.type"), "reasoning");
        assert_eq!(text(&whole, "output.1.name"), "get_weather");
        assert_eq!(text(&whole, "output.1.arguments"), r#"{"city":"Oslo"}"#);
        let counted = send("/v1/responses/input_tokens", &format!("{request}}}"));
        let counted = Json::parse(&counted).unwrap();
        assert_eq!(
            text(&counted, "input_tokens"),
            text(&whole, "usage.input_tokens")
        );

        // The items go back as they came, with what the tool gave.
        let items = whole.get("output").and_then(Json::as_array).unwrap();
        let items: Vec<String> = items.iter().map(Json::to_text).collect();
        let result = format!(
            r#"{{"type": "function_call_output", "call_id": "{}", "output": "Snow, -4 degrees"}}"#,
            text(&whole, "output.1.call_id")
        );
        let request = format!(
            r#"{{"input": [{question}, {}, {result}], {rest}}}"#,
            items.join(",")
        );
        let answer = Json::parse(&send("/responses", &request)).unwrap();
        let said = text(&answer, "output.1.content.0.text");
        assert!(said.contains("snow") || said.contains("Snow"), "{said}");
    }
}
