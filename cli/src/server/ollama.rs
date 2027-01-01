//! Ollama's API.
//!
//! | Method | Path              | Purpose                                  |
//! |--------|-------------------|------------------------------------------|
//! | POST   | `/api/chat`       | Answers a conversation.                  |
//! | POST   | `/api/generate`   | Answers a prompt, or completes a text.   |
//! | POST   | `/api/embed`      | Embeds texts. `/api/embeddings` for one. |
//! | POST   | `/api/show`       | What a model is.                         |
//! | GET    | `/api/tags`       | The models. `hub.rs` has these three.    |
//! | GET    | `/api/ps`         | The models that are loaded.              |
//! | GET    | `/api/version`    | The version of the program.              |
//! | POST   | `/api/pull`       | Downloads a model. `library.rs` has this one, `/api/copy` and `/api/delete`. |
//!
//! A request may say how long its model stays loaded (`keep_alive`). One that asks
//! nothing only has the model loaded, or unloaded with a `keep_alive` of 0, and gets
//! an answer without a word.
//!
//! Requests are rewritten in the form of OpenAI's API. Answers are lines of
//! JSON, one for each piece, unless the request asks for a single one.
//! Images, which Ollama sends as base64 beside a message's text, become
//! `image_url` parts before the text.
//!
//! An answer to `/api/generate` ends with the tokens of the conversation so far as its
//! `context`. The next request may have them, and then goes on from there. Ollama writes
//! them down as text and reads that again, and leaves out what ends an answer. Here they
//! are the tokens that the model read and wrote, and its format ends each turn.

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use smallm::chat::ToolCall;
use smallm::generate::{Finish, Overflow, Stats};
use smallm::json::Json;
use smallm::media::Kind as MediaKind;
use smallm::model::{Pooling, normalize};
use smallm::request::{Job, Kind};

use super::about::{About, details, metadata, tensors};
use super::api::{Server, context, parse_body, run, send_json};
use super::http::{self, Client, Request};
use super::idle::Stay;
use super::response::{Scored, probabilities};
use crate::modelfile::{self, Modelfile};

/// A list of members under construction.
type Members = Vec<(String, Json)>;

/// What a line of an answer has.
#[derive(Default)]
struct Said {
    text: String,
    reasoning: String,
    calls: Vec<ToolCall>,
    /// The tokens, for a request that asks how likely they were.
    tokens: Vec<Scored>,
}

impl Server {
    /// Handles `/api/chat`, and `/api/generate` with a prompt instead of
    /// messages.
    pub(super) fn ollama_answer(
        &self,
        request: &Request,
        out: &mut impl Client,
        kind: Kind,
    ) -> std::io::Result<()> {
        let start = Instant::now();
        let read = parse_body(request).and_then(|body| {
            let raw = kind == Kind::Text && self.completes(&body);
            let mut job = self.ollama_job(&body, kind, raw)?;
            Ok((self.prepare(&mut job)?, job))
        });
        let ((pool, tokens), job) = match read {
            Ok(read) => read,
            Err(message) => return refuse(out, 400, &message),
        };
        let mut session = context(pool, &job, &tokens);
        if job.stream {
            http::start_stream(out, "application/x-ndjson")?;
        }
        let mut said = Said::default();
        // The tokens of the answer, and those after them that made no text so far.
        let (mut written, mut silent) = (Vec::new(), Vec::new());
        let result = run(&mut session, &tokens, &job, &job.options, |piece| {
            silent.extend_from_slice(piece.ids);
            if !piece.text.is_empty() {
                written.append(&mut silent);
            }
            match piece.reasoning {
                true => said.reasoning.push_str(piece.text),
                false => said.text.push_str(piece.text),
            }
            said.calls.extend_from_slice(job.allowed_calls(piece.calls));
            if job.options.probabilities.is_some() {
                said.tokens.extend(piece.tokens.iter().map(Scored::from));
            }
            // The last piece may only have what the client does not see.
            let is_empty = piece.text.is_empty() && said.calls.is_empty() && said.tokens.is_empty();
            if !job.stream || is_empty {
                return !out.gone();
            }
            let line = self.ollama_line(kind, &std::mem::take(&mut said), Vec::new());
            http::send_line(out, &line.to_text()).is_ok()
        });
        let stats = match result {
            Ok(stats) => stats,
            Err(error) if job.stream => {
                let error = Json::object([("error", Json::string(error.to_string()))]);
                return http::send_line(out, &error.to_text());
            }
            Err(error) => return refuse(out, 400, &error.to_string()),
        };
        self.log(&self.unique_id(), &stats);
        let mut end = ending(&stats, request, start.elapsed());
        if job.options.ids {
            // A text that ends an answer is no part of it.
            if stats.finish != Finish::Stop {
                written.append(&mut silent);
            }
            // What stands for a part of an image cannot be read again.
            let known = |token: &&u32| (**token as usize) < self.model.tokenizer().n_tokens();
            let all = tokens.iter().filter(known).chain(&written);
            let all = all.map(|&token| Json::Number(token.into()));
            end.push(("context".to_string(), Json::Array(all.collect())));
        }
        let last = self.ollama_line(kind, &said, end);
        match job.stream {
            true => http::send_line(out, &last.to_text()),
            false => send_json(out, 200, &last),
        }
    }

    /// Reads a request for an answer, whose prompt is completed as it is if it is `raw`.
    fn ollama_job(&self, body: &Json, kind: Kind, raw: bool) -> Result<Job, String> {
        let is_off = |name: &str| body.get(name) == Some(&Json::Bool(false));
        let translated = translate(body, kind, raw)?;
        let in_form = if raw { Kind::Text } else { Kind::Chat };
        let mut job = Job::from_json(&translated, in_form, &self.sampler, self.seed)?;
        // One that is completed as it is has nothing before it, and nothing after it.
        if kind == Kind::Text && body.get("raw") != Some(&Json::Bool(true)) {
            job.before = tokens_before(body)?;
            job.options.ids = suffix(body).is_none();
        }
        self.begin(&mut job);
        // These are on unless they are turned off.
        job.stream = !is_off("stream");
        job.whole = is_off("truncate");
        job.overflow = is_off("shift").then_some(Overflow::Stop);
        Ok(job)
    }

    /// Whether a prompt is completed as it is: when the request says so, when
    /// it has what comes after the answer, or when the model has no chat
    /// format to answer it with.
    fn completes(&self, body: &Json) -> bool {
        body.get("raw") == Some(&Json::Bool(true))
            || suffix(body).is_some()
            || self.template.is_none()
    }

    /// One line of an answer. The last one has `end`.
    fn ollama_line(&self, kind: Kind, said: &Said, end: Members) -> Json {
        let mut members = vec![
            ("model".to_string(), Json::string(&self.model_id)),
            ("created_at".to_string(), Json::String(now())),
        ];
        let mut thoughts = Vec::new();
        if !said.reasoning.is_empty() {
            thoughts.push(("thinking".to_string(), Json::string(&said.reasoning)));
        }
        match kind {
            Kind::Chat => {
                let mut message = vec![
                    ("role".to_string(), Json::string("assistant")),
                    ("content".to_string(), Json::string(&said.text)),
                ];
                message.extend(thoughts);
                // One that the answer broke off in cannot be said as an object.
                let calls = said.calls.iter().enumerate().filter_map(|(index, call)| {
                    let function = Json::object([
                        ("index", Json::Number(index as f64)),
                        ("name", Json::string(&call.name)),
                        ("arguments", Json::parse(&call.arguments).ok()?),
                    ]);
                    let id = ("id", Json::string(&call.id));
                    Some(Json::object([id, ("function", function)]))
                });
                let calls: Vec<Json> = calls.collect();
                if !calls.is_empty() {
                    message.push(("tool_calls".to_string(), Json::Array(calls)));
                }
                members.push(("message".to_string(), Json::Object(message)));
            }
            Kind::Text => {
                members.push(("response".to_string(), Json::string(&said.text)));
                members.extend(thoughts);
            }
        }
        if !said.tokens.is_empty() {
            let likely = probabilities(self.model.tokenizer(), &said.tokens, false);
            members.push(("logprobs".to_string(), likely));
        }
        members.push(("done".to_string(), Json::Bool(!end.is_empty())));
        members.extend(end);
        Json::Object(members)
    }

    /// Handles `/api/embed`, and the older `/api/embeddings` for one text.
    pub(super) fn ollama_embed(
        &self,
        request: &Request,
        out: &mut impl Client,
        one: bool,
    ) -> std::io::Result<()> {
        let start = Instant::now();
        let body = match parse_body(request) {
            Ok(body) => body,
            Err(message) => return refuse(out, 400, &message),
        };
        let texts = match texts_of(&body, if one { "prompt" } else { "input" }) {
            Ok(texts) => texts,
            Err(message) => return refuse(out, 400, &message),
        };
        let cuts = body.get("truncate") != Some(&Json::Bool(false));
        let dimensions = body.get("dimensions").and_then(Json::as_usize);
        let Some(mut embedder) = self.embedder(out)? else {
            return Ok(());
        };
        if embedder.pooling() == Pooling::Rank {
            return refuse(out, 400, "this is a reranking model");
        }
        let mut read: Vec<Vec<u32>> = texts.iter().map(|text| embedder.tokens(text)).collect();
        for tokens in &mut read {
            if cuts {
                embedder.cut(tokens);
            } else if tokens.len() > embedder.max_tokens() {
                return refuse(out, 400, "the input length exceeds the context length");
            }
        }
        let used: usize = read.iter().map(Vec::len).sum();
        let made = match embedder.embed_all(&read) {
            Ok(made) => made,
            Err(error) => return refuse(out, 400, &error.to_string()),
        };
        let mut vectors = Vec::with_capacity(made.len());
        for mut vector in made {
            match dimensions.unwrap_or(0) {
                0 => {}
                kept if kept <= vector.len() => vector.truncate(kept),
                kept => {
                    let has = vector.len();
                    let message = format!("dimensions {kept} exceeds embedding length {has}");
                    return refuse(out, 400, &message);
                }
            }
            normalize(&mut vector);
            let numbers = vector.iter().map(|&value| Json::Number(value as f64));
            vectors.push(Json::Array(numbers.collect()));
        }
        let answer = match one {
            true => {
                let vector = vectors.pop().unwrap_or(Json::Array(Vec::new()));
                Json::object([("embedding", vector)])
            }
            false => Json::object([
                ("model", Json::string(&self.model_id)),
                ("embeddings", Json::Array(vectors)),
                (
                    "total_duration",
                    nanoseconds(waited(request) + start.elapsed()),
                ),
                ("load_duration", nanoseconds(waited(request))),
                ("prompt_eval_count", Json::Number(used as f64)),
            ]),
        };
        send_json(out, 200, &answer)
    }

    /// Handles `/api/show`. The long lists of the model's file, and what tensors it has, are
    /// there when the request wants it to be verbose.
    pub(super) fn ollama_show(
        &self,
        request: &Request,
        out: &mut impl Client,
    ) -> std::io::Result<()> {
        let body = parse_body(request).unwrap_or(Json::Null);
        let whole = body.get("verbose") == Some(&Json::Bool(true));
        let model = &self.model;
        let made = self.made.clone().unwrap_or_else(|| Modelfile {
            from: vec![self.model_id.clone()],
            ..Modelfile::default()
        });
        let file = model.gguf();
        let mut capabilities = vec![Json::string("completion")];
        match &self.template {
            Some(format) => {
                if format.can_switch_thinking() || format.marks().is_some() {
                    capabilities.push(Json::string("thinking"));
                }
                capabilities.push(Json::string("tools"));
            }
            None if self.embedder.is_some() => capabilities = vec![Json::string("embedding")],
            None => {}
        }
        if self.pool.is_some() && model.tokenizer().infill().fill_gaps() {
            capabilities.push(Json::string("insert"));
        }
        if self.reads(MediaKind::Image) {
            capabilities.push(Json::string("vision"));
        }
        let mut info = metadata(file, whole);
        // The template has a member of its own, and the name is in the request.
        info.retain(|(name, _)| name != "general.name" && name != "tokenizer.chat_template");
        let license = match made.licenses.is_empty() {
            true => file.get_str("general.license").unwrap_or("").to_string(),
            false => made.licenses.join("\n"),
        };
        let template = made.template.as_deref().or(model.chat_template());
        let parent = self.made.as_ref().and_then(|made| made.from.first());
        let modelfile = format!(
            "# A model of SmaLLM. Make another one of it with:\n# FROM {}\n\n{}",
            self.model_id,
            made.to_lines()
        );
        let mut answer = vec![
            ("license", Json::String(license)),
            ("modelfile", Json::String(modelfile)),
            ("parameters", Json::String(settings(&made))),
            ("template", Json::string(template.unwrap_or_default())),
            ("system", Json::string(self.system().unwrap_or_default())),
        ];
        // What there is nothing to say of is left out, as Ollama does it.
        answer.retain(|(_, value)| value.as_str() != Some(""));
        if !made.messages.is_empty() {
            answer.push(("messages", modelfile::messages(&made.messages)));
        }
        let parent = parent.map(String::as_str).unwrap_or_default();
        answer.extend([
            ("details", details(Some(file), parent)),
            ("model_info", Json::Object(info)),
            ("capabilities", Json::Array(capabilities)),
        ]);
        if let Some(encoders) = &self.encoders {
            let info = metadata(encoders.gguf(), whole);
            answer.push(("projector_info", Json::Object(info)));
        }
        if whole {
            answer.push(("tensors", tensors(file)));
        }
        let answer = answer.into_iter();
        let answer = answer.map(|(name, value)| (name.to_string(), value));
        send_json(out, 200, &Json::Object(answer.collect()))
    }
}

/// The settings of a Modelfile as Ollama lists them, each on a line of its own.
fn settings(made: &Modelfile) -> String {
    let lines = made.parameters.iter().map(|(name, value)| {
        let value = match name == "stop" {
            true => Json::string(value).to_text(),
            false => value.clone(),
        };
        format!("{name:<30} {value}")
    });
    lines.collect::<Vec<String>>().join("\n")
}

/// A model of `/api/tags`, and with what is told of its `loaded` state one of
/// `/api/ps`.
pub(super) fn entry(id: &str, about: &About, loaded: Option<Loaded>) -> Json {
    let changed = about.changed;
    let changed = changed.and_then(|time| time.duration_since(UNIX_EPOCH).ok());
    let bytes = about.bytes as f64;
    let mut members = vec![
        ("name".to_string(), Json::string(id)),
        ("model".to_string(), Json::string(id)),
        (
            "modified_at".to_string(),
            Json::String(timestamp(changed.unwrap_or_default())),
        ),
        ("size".to_string(), Json::Number(bytes)),
        ("digest".to_string(), Json::string(&about.digest)),
        ("details".to_string(), about.details.clone()),
    ];
    if let Some(loaded) = loaded {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let end = now.unwrap_or_default() + loaded.stays.min(LONG);
        members.extend([
            ("expires_at".to_string(), Json::String(timestamp(end))),
            (
                "size_vram".to_string(),
                Json::Number((bytes * loaded.on_gpus).round()),
            ),
            (
                "context_length".to_string(),
                Json::Number(loaded.context as f64),
            ),
        ]);
    }
    Json::Object(members)
}

/// What there is to tell of a model that is loaded.
pub(super) struct Loaded {
    /// How long it stays loaded if nobody uses it.
    pub stays: Duration,
    /// The share of it that is on GPUs.
    pub on_gpus: f64,
    /// The tokens that a context holds.
    pub context: usize,
}

/// The time that stands for good. Ollama's program says "Forever" to more than 20 years.
const LONG: Duration = Duration::from_secs(100 * 365 * 86_400);

/// What a request says of its model: how long that stays loaded, and whether nothing is
/// asked of it. An error is about a time that cannot be read.
pub(super) fn wishes(path: &str, body: &Json) -> Result<(Option<Stay>, bool), String> {
    let stay = match body.get("keep_alive") {
        None | Some(Json::Null) => None,
        Some(time) => {
            let time_of = || format!("'keep_alive' is a time such as 10m, not {}", time.to_text());
            Some(Stay::read(time).ok_or_else(time_of)?)
        }
    };
    let is_none = |member: &&str| match body.get(member) {
        None | Some(Json::Null) => true,
        Some(Json::String(text)) => text.is_empty(),
        Some(Json::Array(list)) => list.is_empty(),
        Some(_) => false,
    };
    let is_empty = match path {
        "/api/chat" => is_none(&"messages"),
        "/api/generate" => ["prompt", "suffix", "images"].iter().all(is_none),
        _ => false,
    };
    Ok((stay, is_empty))
}

/// Answers a request that asked nothing of `model`, which was loaded or unloaded for it.
pub(super) fn answer_nothing(
    out: &mut impl Client,
    path: &str,
    model: &str,
    reason: &str,
) -> std::io::Result<()> {
    let nothing = Json::string("");
    let said = match path {
        "/api/chat" => {
            let message = [("role", Json::string("assistant")), ("content", nothing)];
            ("message", Json::object(message))
        }
        _ => ("response", nothing),
    };
    let answer = Json::object([
        ("model", Json::string(model)),
        ("created_at", Json::String(now())),
        said,
        ("done", Json::Bool(true)),
        ("done_reason", Json::string(reason)),
    ]);
    send_json(out, 200, &answer)
}

/// Sends an error in Ollama's shape.
pub(super) fn refuse(out: &mut impl Client, status: u16, message: &str) -> std::io::Result<()> {
    let error = Json::object([("error", Json::string(message))]);
    send_json(out, status, &error)
}

fn nanoseconds(time: Duration) -> Json {
    Json::Number(time.as_nanos() as f64)
}

/// How long a request waited for its model.
fn waited(request: &Request) -> Duration {
    request.waited.get().copied().unwrap_or_default()
}

/// What the last line of the answer to `request` adds, which took `time` once the model
/// was there.
fn ending(stats: &Stats, request: &Request, time: Duration) -> Members {
    let reason = match stats.finish {
        Finish::Length | Finish::Context => "length",
        _ => "stop",
    };
    let number = |count: usize| Json::Number(count as f64);
    [
        ("done_reason", Json::string(reason)),
        ("total_duration", nanoseconds(waited(request) + time)),
        ("load_duration", nanoseconds(waited(request))),
        ("prompt_eval_count", number(stats.prompt_tokens)),
        ("prompt_eval_cached_count", number(stats.reused_tokens)),
        ("prompt_eval_duration", nanoseconds(stats.prompt_time)),
        ("eval_count", number(stats.generated_tokens)),
        ("eval_duration", nanoseconds(stats.generate_time)),
    ]
    .map(|(name, value)| (name.to_string(), value))
    .to_vec()
}

/// The time, as RFC 3339 writes it.
pub(super) fn now() -> String {
    timestamp(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default(),
    )
}

/// A time since 1970 as RFC 3339 writes it.
fn timestamp(time: Duration) -> String {
    let seconds = time.as_secs();
    let (days, second) = (seconds / 86_400, seconds % 86_400);
    // Days are counted from March 1st of the year 0, so that the day a leap
    // year has more is the last of a year, and in eras of 400 years, which
    // are all of one length.
    let days = days + 719_468;
    let (era, day) = (days / 146_097, days % 146_097);
    let year = (day - day / 1_460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let (day, month) = (
        day - (153 * month + 2) / 5 + 1,
        if month < 10 { month + 3 } else { month - 9 },
    );
    let year = era * 400 + year + u64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        second / 3600,
        second / 60 % 60,
        second % 60,
        time.subsec_millis()
    )
}

/// The texts that a request has under `name` to be embedded. An empty one is none.
fn texts_of<'b>(body: &'b Json, name: &str) -> Result<Vec<&'b str>, String> {
    let wrong = || format!("'{name}' must be a text, or a list of texts");
    match body.get(name) {
        None | Some(Json::Null) => Ok(Vec::new()),
        Some(Json::String(text)) if text.is_empty() => Ok(Vec::new()),
        Some(Json::String(text)) => Ok(vec![text]),
        Some(Json::Array(texts)) => {
            let texts = texts.iter().map(|text| text.as_str().ok_or_else(wrong));
            texts.collect()
        }
        Some(_) => Err(wrong()),
    }
}

/// The tokens of the conversation that a request goes on with, if it does.
fn tokens_before(body: &Json) -> Result<Vec<u32>, String> {
    let wrong = || "'context' is what an earlier answer had there, a list of tokens".to_string();
    match body.get("context") {
        None | Some(Json::Null) => Ok(Vec::new()),
        Some(Json::Array(tokens)) => {
            let token = |token: &Json| u32::try_from(token.as_usize()?).ok();
            let tokens = tokens.iter().map(|number| token(number).ok_or_else(wrong));
            tokens.collect()
        }
        Some(_) => Err(wrong()),
    }
}

/// A request of Ollama's form in that of OpenAI's API. One with a prompt
/// becomes a chat, unless it is completed as it is.
fn translate(body: &Json, kind: Kind, raw: bool) -> Result<Json, String> {
    let mut members: Members = Vec::new();
    let mut set = |name: &str, value: Json| members.push((name.to_string(), value));
    let message = |role: &str, content: &Json| {
        Json::object([("role", Json::string(role)), ("content", content.clone())])
    };
    let images = body.get("images").and_then(Json::as_array).unwrap_or(&[]);
    if body.get("raw") == Some(&Json::Bool(true)) {
        let is_there = |name: &&str| match body.get(name) {
            None | Some(Json::Null) => false,
            Some(Json::String(text)) => !text.is_empty(),
            Some(Json::Array(items)) => !items.is_empty(),
            Some(_) => true,
        };
        if ["template", "system", "context"].iter().any(is_there) {
            return Err("raw mode does not support template, system, or context".to_string());
        }
    }
    match (kind, body.get("prompt")) {
        (Kind::Chat, _) => {
            let given = body.get("messages").and_then(Json::as_array);
            let given = given.ok_or("'messages' must be an array")?;
            let messages = given.iter().map(translate_message);
            set("messages", Json::Array(messages.collect::<Result<_, _>>()?));
        }
        (Kind::Text, Some(_)) if raw && !images.is_empty() => {
            return Err("images go with a question, not a raw prompt".to_string());
        }
        (Kind::Text, Some(prompt @ Json::String(_))) if raw => {
            set("prompt", prompt.clone());
            if let Some(suffix) = suffix(body) {
                set("suffix", Json::string(suffix));
            }
        }
        (Kind::Text, Some(prompt @ Json::String(_))) => {
            // Ollama's program sends an empty one for none.
            let system = body.get("system").filter(|text| text.as_str() != Some(""));
            let system = system.map(|system| message("system", system));
            let content = with_images(prompt, images)?;
            let messages = system.into_iter().chain([message("user", &content)]);
            set("messages", Json::Array(messages.collect()));
        }
        _ => return Err("'prompt' must be a string".to_string()),
    }
    for name in ["tools", "stream"] {
        if let Some(value) = body.get(name) {
            set(name, value.clone());
        }
    }
    if body.get("logprobs") == Some(&Json::Bool(true)) {
        let top = body.get("top_logprobs").cloned();
        let top = top.unwrap_or(Json::Number(0.0));
        match raw {
            // The form of OpenAI's older requests has only the number.
            true => set("logprobs", top),
            false => {
                set("logprobs", Json::Bool(true));
                set("top_logprobs", top);
            }
        }
    }
    match body.get("format") {
        Some(Json::String(name)) if name == "json" => {
            let format = Json::object([("type", Json::string("json_object"))]);
            set("response_format", format);
        }
        Some(schema @ Json::Object(_)) => set("json_schema", schema.clone()),
        _ => {}
    }
    match body.get("think") {
        Some(on @ Json::Bool(_)) => {
            let arguments = Json::object([("enable_thinking", on.clone())]);
            set("chat_template_kwargs", arguments);
        }
        Some(level @ Json::String(_)) => set("reasoning_effort", level.clone()),
        _ => {}
    }
    if let Some(Json::Object(options)) = body.get("options") {
        for (name, value) in options {
            let theirs = match name.as_str() {
                // Below zero stands for no limit.
                "num_predict" if value.as_usize().is_none() => continue,
                "num_predict" => "max_tokens",
                same => same,
            };
            set(theirs, value.clone());
        }
    }
    Ok(Json::Object(members))
}

/// What comes after the answer to a prompt, which then is a gap to fill.
fn suffix(body: &Json) -> Option<&str> {
    let suffix = body.get("suffix").and_then(Json::as_str);
    suffix.filter(|suffix| !suffix.is_empty())
}

/// A message of Ollama's form in OpenAI's. They differ in the calls' shape,
/// a few names, and where images are.
fn translate_message(message: &Json) -> Result<Json, String> {
    let Json::Object(given) = message else {
        return Err("a message is an object".to_string());
    };
    let images = message
        .get("images")
        .and_then(Json::as_array)
        .unwrap_or(&[]);
    let mut members: Members = Vec::new();
    for (name, value) in given {
        let (name, value) = match name.as_str() {
            "thinking" => ("reasoning_content", value.clone()),
            "tool_name" => ("name", value.clone()),
            "content" => ("content", with_images(value, images)?),
            "images" => continue,
            same => (same, value.clone()),
        };
        members.push((name.to_string(), value));
    }
    Ok(Json::Object(members))
}

/// The content of a message with `images`, Ollama's base64 strings, as
/// OpenAI's parts: the images first, then the text. The text alone when
/// there are none.
fn with_images(text: &Json, images: &[Json]) -> Result<Json, String> {
    if images.is_empty() {
        return Ok(text.clone());
    }
    let mut parts = Vec::with_capacity(images.len() + 1);
    for image in images {
        let data = image.as_str().ok_or("'images' must be base64 strings")?;
        let url = Json::object([("url", Json::string(data))]);
        let part = [("type", Json::string("image_url")), ("image_url", url)];
        parts.push(Json::object(part));
    }
    let text = text.as_str().unwrap_or_default();
    parts.push(Json::object([
        ("type", Json::string("text")),
        ("text", Json::string(text)),
    ]));
    Ok(Json::Array(parts))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use smallm::model::Embedder;
    use smallm::{Format, Model, Session, SessionConfig};

    use super::super::pool::Pool;
    use super::super::testing::{ask, small_model, test_model};
    use super::*;

    #[test]
    fn times_are_written_as_rfc_3339_does() {
        for (seconds, expected) in [
            (0, "1970-01-01T00:00:00.000Z"),
            (951_782_400, "2000-02-29T00:00:00.000Z"),
            (951_868_800, "2000-03-01T00:00:00.000Z"),
            (1_735_689_599, "2024-12-31T23:59:59.000Z"),
            (1_796_021_961, "2026-11-30T06:59:21.000Z"),
            (4_107_542_400, "2100-03-01T00:00:00.000Z"),
        ] {
            assert_eq!(timestamp(Duration::from_secs(seconds)), expected);
        }
        assert!(timestamp(Duration::from_millis(1_005)).ends_with("01.005Z"));
    }

    #[test]
    fn a_request_may_ask_nothing_of_its_model() {
        let hour = Some(Stay::For(Duration::from_secs(3600)));
        for (path, body, expected) in [
            ("/api/generate", "{}", (None, true)),
            (
                "/api/generate",
                r#"{"prompt": null, "keep_alive": null}"#,
                (None, true),
            ),
            (
                "/api/generate",
                r#"{"prompt": "", "images": [], "keep_alive": 0}"#,
                (Some(Stay::NOT), true),
            ),
            (
                "/api/generate",
                r#"{"prompt": "Hi", "keep_alive": "1h"}"#,
                (hour, false),
            ),
            (
                "/api/generate",
                r#"{"prompt": "", "images": ["AAEC"]}"#,
                (None, false),
            ),
            (
                "/api/generate",
                r#"{"prompt": "", "suffix": "end"}"#,
                (None, false),
            ),
            (
                "/api/chat",
                r#"{"messages": [], "keep_alive": -1}"#,
                (Some(Stay::ForGood), true),
            ),
            (
                "/api/chat",
                r#"{"messages": [{"role": "user"}]}"#,
                (None, false),
            ),
            ("/api/embed", r#"{"keep_alive": 3600}"#, (hour, false)),
        ] {
            let body = Json::parse(body).unwrap();
            assert_eq!(
                wishes(path, &body),
                Ok(expected),
                "{path} {}",
                body.to_text()
            );
        }
        let odd = Json::parse(r#"{"keep_alive": "soon"}"#).unwrap();
        assert!(wishes("/api/chat", &odd).unwrap_err().contains("\"soon\""));
    }

    fn translated(body: &str, kind: Kind, raw: bool) -> Result<String, String> {
        translate(&Json::parse(body).unwrap(), kind, raw).map(|body| body.to_text())
    }

    #[test]
    fn requests_are_rewritten() {
        let chat = r#"{"model": "m", "messages": [
              {"role": "user", "content": "Weather?"},
              {"role": "assistant", "content": "", "thinking": "Hm.",
               "tool_calls": [{"function": {"name": "f", "arguments": {"x": 1}}}]},
              {"role": "tool", "content": "Rain", "tool_name": "f"}],
            "stream": false, "format": {"type": "array"}, "think": false,
            "options": {"num_predict": 50, "temperature": 0, "stop": ["X"], "num_ctx": 4096}}"#;
        let expected = r#"{"messages":[{"role":"user","content":"Weather?"},{"role":"assistant","content":"","reasoning_content":"Hm.","tool_calls":[{"function":{"name":"f","arguments":{"x":1}}}]},{"role":"tool","content":"Rain","name":"f"}],"stream":false,"json_schema":{"type":"array"},"chat_template_kwargs":{"enable_thinking":false},"max_tokens":50,"temperature":0,"stop":["X"],"num_ctx":4096}"#;
        assert_eq!(translated(chat, Kind::Chat, false).unwrap(), expected);
        let body = Json::parse(expected).unwrap();
        let defaults = smallm::SamplerConfig::default();
        let job = Job::from_json(&body, Kind::Chat, &defaults, None).unwrap();
        assert_eq!(job.options.max_tokens, 50);
        assert_eq!(job.options.stop, ["X"]);

        let prompt = r#"{"prompt": "Hi", "system": "Be brief.", "format": "json",
                         "options": {"num_predict": -1}}"#;
        assert_eq!(
            translated(prompt, Kind::Text, false).unwrap(),
            r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}],"response_format":{"type":"json_object"}}"#
        );
        assert_eq!(
            translated(r#"{"prompt": "Once"}"#, Kind::Text, true).unwrap(),
            r#"{"prompt":"Once"}"#
        );
        // An empty system message or suffix is none.
        assert_eq!(
            translated(r#"{"prompt": "Hi", "system": ""}"#, Kind::Text, false).unwrap(),
            r#"{"messages":[{"role":"user","content":"Hi"}]}"#
        );
        assert_eq!(
            translated(r#"{"prompt": "Once", "suffix": ""}"#, Kind::Text, true).unwrap(),
            r#"{"prompt":"Once"}"#
        );
        assert_eq!(
            translated(r#"{"prompt": "Once", "suffix": "end"}"#, Kind::Text, true).unwrap(),
            r#"{"prompt":"Once","suffix":"end"}"#
        );
        for bad in [r#"{"prompt": "x", "images": [7]}"#, r#"{"system": "x"}"#] {
            assert!(translated(bad, Kind::Text, false).is_err(), "{bad}");
        }
        assert!(translated(r#"{"prompt": "x"}"#, Kind::Chat, false).is_err());
        let raw = r#"{"prompt": "x", "images": ["AAEC"]}"#;
        assert!(translated(raw, Kind::Text, true).is_err());
    }

    #[test]
    fn requests_may_say_what_is_left_out_and_how_likely_the_rest_is() {
        let odds = r#"{"messages": [], "logprobs": true, "top_logprobs": 3}"#;
        assert_eq!(
            translated(odds, Kind::Chat, false).unwrap(),
            r#"{"messages":[],"logprobs":true,"top_logprobs":3}"#
        );
        for (more, expected) in [
            (r#""logprobs": true"#, r#","logprobs":0"#),
            (r#""logprobs": true, "top_logprobs": 2"#, r#","logprobs":2"#),
            (r#""logprobs": false, "top_logprobs": 2"#, ""),
        ] {
            let body = format!(r#"{{"prompt": "Once", {more}}}"#);
            let expected = format!(r#"{{"prompt":"Once"{expected}}}"#);
            assert_eq!(translated(&body, Kind::Text, true).unwrap(), expected);
        }
        for (more, is_fine) in [
            (r#""system": "", "context": [], "template": null"#, true),
            (r#""system": "Hi""#, false),
            (r#""context": [1]"#, false),
            (r#""template": "{{ .Prompt }}""#, false),
        ] {
            let body = format!(r#"{{"prompt": "Once", "raw": true, {more}}}"#);
            assert_eq!(
                translated(&body, Kind::Text, true).is_ok(),
                is_fine,
                "{body}"
            );
        }

        let before = |list: &str| tokens_before(&Json::parse(list).unwrap());
        assert_eq!(
            before(r#"{"context": [1, 0, 70000]}"#),
            Ok(vec![1, 0, 70000])
        );
        assert_eq!(before(r#"{"context": null}"#), Ok(Vec::new()));
        for bad in ["[1, -1]", "[1.5]", "[5000000000]", "[\"a\"]", "7"] {
            let body = format!(r#"{{"context": {bad}}}"#);
            assert!(before(&body).unwrap_err().contains("'context'"), "{bad}");
        }
    }

    const JSON: &str = "application/json";

    /// Sends a request: the status and the answer.
    fn send(server: &Server, path: &str, body: &str) -> (u16, Json) {
        let (status, _, answer) = ask(server, path, JSON, body.as_bytes());
        let answer = String::from_utf8(answer).unwrap();
        (status, Json::parse(&answer).unwrap())
    }

    /// The same for one that works.
    fn answer(server: &Server, path: &str, body: &str) -> Json {
        let (status, answer) = send(server, path, body);
        assert_eq!(status, 200, "{}", answer.to_text());
        answer
    }

    fn number(json: &Json, name: &str) -> usize {
        let number = json.get(name).and_then(Json::as_usize);
        number.unwrap_or_else(|| panic!("no {name} in {}", json.to_text()))
    }

    fn context_of(answer: &Json) -> Vec<u32> {
        tokens_before(answer).unwrap()
    }

    /// What the model that knows nothing read after `before`, as text. It has three tokens
    /// without a text, and one for each byte.
    fn read_after(before: &[u32], answer: &Json) -> String {
        let new = &context_of(answer)[before.len()..number(answer, "prompt_eval_count")];
        let bytes = new.iter().filter_map(|token| token.checked_sub(3));
        let bytes: Vec<u8> = bytes.map(|byte| byte as u8).collect();
        let text = String::from_utf8(bytes).unwrap();
        // Its vocabulary has another sign for a blank, and puts one before a text.
        text.replace('\u{2581}', " ").trim_start().to_string()
    }

    /// A server of the model that knows nothing. It chats as ChatML has it, if it `chats`.
    fn small(n_ctx: usize, chats: bool) -> Server {
        const TEMPLATE: &str = "{% for message in messages %}{{ '<|im_start|>' + message.role + \
                                '\\n' + message.content + '<|im_end|>\\n' }}{% endfor %}\
                                {{ '<|im_start|>assistant\\n' }}";
        let model = Arc::new(Model::from_bytes(small_model()).unwrap());
        let config = SessionConfig {
            n_ctx,
            threads: 1,
            ..Default::default()
        };
        let session = Session::new(model.clone(), config).unwrap();
        let format = Format::of_template(TEMPLATE, model.tokenizer()).filter(|_| chats);
        assert_eq!(format.is_some(), chats);
        Server::new(model, Pool::new(session, 1, false), format)
    }

    #[test]
    fn a_conversation_goes_on_from_its_tokens() {
        let options = r#""stream": false, "options": {"num_predict": 4, "temperature": 0}"#;
        let server = small(512, true);
        let first = answer(
            &server,
            "/api/generate",
            &format!(r#"{{"prompt": "Hi", "system": "Talk", {options}}}"#),
        );
        let tokens = context_of(&first);
        let read = number(&first, "prompt_eval_count");
        assert_eq!(tokens.len(), read + number(&first, "eval_count"));

        // The end of the answer comes after it, and what the user says. Nothing is said twice.
        let on = |server: &Server, tokens: &[u32], more: &str| {
            let body = format!(r#"{{"context": {tokens:?}, "prompt": "So?", {more}{options}}}"#);
            send(server, "/api/generate", &body)
        };
        let (status, second) = on(&server, &tokens, "");
        assert_eq!(status, 200, "{}", second.to_text());
        assert_eq!(context_of(&second)[..tokens.len()], tokens);
        let turn = "<|im_end|>\n<|im_start|>user\nSo?<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(read_after(&tokens, &second), turn);
        // It read only those, as the cache has the others.
        assert_eq!(
            number(&second, "prompt_eval_cached_count"),
            tokens.len() - 1
        );
        // Instructions come before what the user says.
        let (_, told) = on(&server, &tokens, r#""system": "Shout.", "#);
        let turns = turn.replace("user\n", "system\nShout.<|im_end|>\n<|im_start|>user\n");
        assert_eq!(read_after(&tokens, &told), turns);

        // A text goes on as it is, without another first token.
        let plain = small(64, false);
        let first = answer(
            &plain,
            "/api/generate",
            &format!(r#"{{"prompt": "Once", {options}}}"#),
        );
        let tokens = context_of(&first);
        let (_, second) = on(&plain, &tokens, "");
        assert_eq!(read_after(&tokens, &second), "So?");

        for (server, tokens, more, says) in [
            (&server, &[1, 900][..], "", "does not know"),
            (&plain, &[1, 900], "", "does not know"),
            (&server, &[1], r#""raw": true, "#, "raw mode"),
            (&server, &[1], r#""suffix": "end", "#, "gap"),
        ] {
            let (status, answer) = on(server, tokens, more);
            assert_eq!(status, 400);
            assert!(answer.to_text().contains(says), "{}", answer.to_text());
        }
    }

    #[test]
    fn a_request_may_want_nothing_left_out() {
        let server = small(200, true);
        let turn = |role: &str, text: &str| format!(r#"{{"role": "{role}", "content": "{text}"}}"#);
        let long = [
            turn("user", &"a".repeat(80)),
            turn("assistant", "Yes."),
            turn("user", "So?"),
        ];
        let ask = |more: &str, most: usize| {
            let body = format!(
                r#"{{"messages": [{}], "stream": false, {more}
                     "options": {{"temperature": 0, "num_predict": {most}}}}}"#,
                long.join(", ")
            );
            send(&server, "/api/chat", &body)
        };
        // The oldest message goes, unless that is refused.
        let (status, short) = ask("", 1);
        assert_eq!(status, 200, "{}", short.to_text());
        assert!(number(&short, "prompt_eval_count") < 100);
        let (status, refused) = ask(r#""truncate": false,"#, 1);
        assert_eq!(status, 400);
        assert!(refused.to_text().contains("does not fit"));

        // An answer goes on when the context is full, unless it has to end there.
        let (_, on) = ask("", 300);
        let (_, ended) = ask(r#""shift": false,"#, 300);
        let read = number(&ended, "prompt_eval_count");
        assert!(number(&ended, "eval_count") <= 200 - read + 1);
        assert_eq!(number(&on, "eval_count"), 300);
        assert_eq!(
            ended.get("done_reason").and_then(Json::as_str),
            Some("length")
        );
    }

    #[test]
    fn answers_say_how_likely_their_tokens_were() {
        let server = small(128, true);
        let odds = |path: &str, asked: &str, top: usize| {
            let body = format!(
                r#"{{{asked}, "logprobs": true, "top_logprobs": {top}, "stream": false,
                     "options": {{"num_predict": 5, "temperature": 0}}}}"#
            );
            let answer = answer(&server, path, &body);
            let tokens = answer.get("logprobs").and_then(Json::as_array).unwrap();
            assert_eq!(tokens.len(), number(&answer, "eval_count"));
            for token in tokens {
                assert!(token.get("logprob").and_then(Json::as_f64).unwrap() <= 0.0);
                let others = token.get("top_logprobs").and_then(Json::as_array);
                assert_eq!(others.map_or(0, <[Json]>::len), top);
            }
        };
        let chat = r#""messages": [{"role": "user", "content": "Hi"}]"#;
        odds("/api/chat", chat, 2);
        odds("/api/chat", chat, 0);
        odds("/api/generate", r#""prompt": "Hi""#, 3);
        odds("/api/generate", r#""prompt": "Hi", "raw": true"#, 3);
        odds("/api/generate", r#""prompt": "Hi", "raw": true"#, 0);
    }

    #[test]
    fn long_texts_are_cut_before_they_are_embedded() {
        let model = Arc::new(Model::from_bytes(small_model()).unwrap());
        let embedder = Embedder::with_pooling(model, 1, Pooling::Mean).unwrap();
        let server = Server::for_embedder(embedder);
        let long = "a".repeat(100);
        let vectors = |answer: &Json| -> Vec<usize> {
            let vectors = answer.get("embeddings").and_then(Json::as_array).unwrap();
            let length = |vector: &Json| vector.as_array().unwrap().len();
            vectors.iter().map(length).collect()
        };
        let cut = answer(
            &server,
            "/api/embed",
            &format!(r#"{{"input": ["{long}", "Hi"], "dimensions": 8}}"#),
        );
        assert_eq!(vectors(&cut), [8, 8]);
        // The model was trained with 64 tokens.
        let short = answer(&server, "/api/embed", r#"{"input": "Hi"}"#);
        assert_eq!(vectors(&short), [32]);
        let read = number(&cut, "prompt_eval_count");
        assert_eq!(read, 64 + number(&short, "prompt_eval_count"));
        let older = format!(r#"{{"prompt": "{long}"}}"#);
        let older = answer(&server, "/api/embeddings", &older);
        assert_eq!(
            older
                .get("embedding")
                .and_then(Json::as_array)
                .unwrap()
                .len(),
            32
        );
        for nothing in [
            "{}",
            r#"{"input": []}"#,
            r#"{"input": ""}"#,
            r#"{"input": null}"#,
        ] {
            assert_eq!(
                vectors(&answer(&server, "/api/embed", nothing)),
                [0usize; 0]
            );
        }
        for (bad, says) in [
            (
                format!(r#"{{"input": "{long}", "truncate": false}}"#),
                "exceeds the context",
            ),
            (
                r#"{"input": "Hi", "dimensions": 33}"#.to_string(),
                "embedding length 32",
            ),
            (r#"{"input": 7}"#.to_string(), "a list of texts"),
            (r#"{"input": ["Hi", 7]}"#.to_string(), "a list of texts"),
        ] {
            let (status, answer) = send(&server, "/api/embed", &bad);
            assert_eq!(status, 400, "{bad}");
            assert!(answer.to_text().contains(says), "{}", answer.to_text());
        }
    }

    /// The tokens of a conversation are those that the model's format makes of all of it.
    #[test]
    fn a_real_conversation_goes_on_as_a_chat_does() {
        let Some(path) = test_model("SmolLM2-135M-Instruct-Q4_K_M.gguf") else {
            return;
        };
        let mut server = super::super::testing::server(&path, 1024);
        server.repeatable = true;
        let options = r#""stream": false, "options": {"num_predict": 60, "temperature": 0}"#;
        let text =
            |answer: &Json, name: &str| Json::string(answer.get(name).unwrap().as_str().unwrap());
        let (question, more) = (
            "What is the capital of France?",
            "How many people live there?",
        );
        let first = answer(
            &server,
            "/api/generate",
            &format!(r#"{{"prompt": "{question}", {options}}}"#),
        );
        let context = context_of(&first);
        let second = answer(
            &server,
            "/api/generate",
            &format!(r#"{{"prompt": "{more}", "context": {context:?}, {options}}}"#),
        );
        let chat = format!(
            r#"{{"messages": [{{"role": "user", "content": "{question}"}},
                 {{"role": "assistant", "content": {}}},
                 {{"role": "user", "content": "{more}"}}], {options}}}"#,
            text(&first, "response").to_text()
        );
        let chat = answer(&server, "/api/chat", &chat);
        let said = chat.get("message").unwrap();
        assert_eq!(text(&second, "response"), text(said, "content"));
        for count in ["prompt_eval_count", "eval_count"] {
            assert_eq!(number(&second, count), number(&chat, count), "{count}");
        }
    }

    #[test]
    fn images_become_parts_before_the_text() {
        let image = r#"{"type":"image_url","image_url":{"url":"AAEC"}}"#;
        let chat = r#"{"messages": [{"role": "user", "content": "What?", "images": ["AAEC"]}]}"#;
        let expected = format!(
            r#"{{"messages":[{{"role":"user","content":[{image},{{"type":"text","text":"What?"}}]}}]}}"#
        );
        assert_eq!(translated(chat, Kind::Chat, false).unwrap(), expected);
        let prompt = r#"{"prompt": "What?", "images": ["AAEC"]}"#;
        assert_eq!(translated(prompt, Kind::Text, false).unwrap(), expected);
        // The request that comes of it has the image's file in it.
        let body = Json::parse(&expected).unwrap();
        let defaults = smallm::SamplerConfig::default();
        let job = Job::from_json(&body, Kind::Chat, &defaults, None).unwrap();
        let image = smallm::media::File::Image(vec![0, 1, 2]);
        assert_eq!(job.files, [image]);
    }
}
