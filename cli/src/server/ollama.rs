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

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use smallm::chat::ToolCall;
use smallm::generate::{Finish, Stats};
use smallm::json::Json;
use smallm::media::Kind as MediaKind;
use smallm::model::{Pooling, normalize};
use smallm::request::Kind;

use super::about::{About, details};
use super::api::{Server, context, parse_body, run, send_json};
use super::http::{self, Client, Request};
use super::idle::Stay;
use crate::modelfile::{self, Modelfile};

/// A list of members under construction.
type Members = Vec<(String, Json)>;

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
            let body = translate(&body, kind, raw)?;
            let kind = if raw { Kind::Text } else { Kind::Chat };
            let mut job = self.job(&body, kind, self.seed)?;
            // Its streams are on unless they are turned off.
            job.stream = body.get("stream") != Some(&Json::Bool(false));
            Ok((self.prepare(&mut job)?, job))
        });
        let ((pool, tokens), job) = match read {
            Ok(read) => read,
            Err(message) => return refuse(out, 400, &message),
        };
        let mut session = context(pool, &job, &tokens);
        let line = |text: &str, reasoning: &str, calls: &[ToolCall], end: Members| {
            self.ollama_line(kind, (text, reasoning), calls, end)
        };
        if job.stream {
            http::start_stream(out, "application/x-ndjson")?;
        }
        let (mut text, mut reasoning) = (String::new(), String::new());
        let mut calls: Vec<ToolCall> = Vec::new();
        let result = run(&mut session, &tokens, &job, &job.options, |piece| {
            let allowed = job.allowed_calls(piece.calls);
            if job.stream {
                let (text, thoughts) = match piece.reasoning {
                    true => ("", piece.text),
                    false => (piece.text, ""),
                };
                let line = line(text, thoughts, allowed, Vec::new());
                return http::send_line(out, &line.to_text()).is_ok();
            }
            match piece.reasoning {
                true => reasoning.push_str(piece.text),
                false => text.push_str(piece.text),
            }
            calls.extend_from_slice(allowed);
            !out.gone()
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
        let last = line(
            &text,
            &reasoning,
            &calls,
            ending(&stats, request, start.elapsed()),
        );
        match job.stream {
            true => http::send_line(out, &last.to_text()),
            false => send_json(out, 200, &last),
        }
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
    fn ollama_line(
        &self,
        kind: Kind,
        (text, reasoning): (&str, &str),
        calls: &[ToolCall],
        end: Members,
    ) -> Json {
        let mut members = vec![
            ("model".to_string(), Json::string(&self.model_id)),
            ("created_at".to_string(), Json::String(now())),
        ];
        let mut thoughts = Vec::new();
        if !reasoning.is_empty() {
            thoughts.push(("thinking".to_string(), Json::string(reasoning)));
        }
        match kind {
            Kind::Chat => {
                let mut message = vec![
                    ("role".to_string(), Json::string("assistant")),
                    ("content".to_string(), Json::string(text)),
                ];
                message.extend(thoughts);
                // One that the answer broke off in cannot be said as an object.
                let calls = calls.iter().filter_map(|call| {
                    let function = Json::object([
                        ("name", Json::string(&call.name)),
                        ("arguments", Json::parse(&call.arguments).ok()?),
                    ]);
                    Some(Json::object([("function", function)]))
                });
                let calls: Vec<Json> = calls.collect();
                if !calls.is_empty() {
                    message.push(("tool_calls".to_string(), Json::Array(calls)));
                }
                members.push(("message".to_string(), Json::Object(message)));
            }
            Kind::Text => {
                members.push(("response".to_string(), Json::string(text)));
                members.extend(thoughts);
            }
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
        let input = body.get(if one { "prompt" } else { "input" });
        let texts: Vec<&str> = match input {
            Some(Json::String(text)) => vec![text],
            Some(Json::Array(items)) => items.iter().filter_map(Json::as_str).collect(),
            _ => return refuse(out, 400, "there is no text to embed"),
        };
        let Some(mut embedder) = self.embedder(out)? else {
            return Ok(());
        };
        if embedder.pooling() == Pooling::Rank {
            return refuse(out, 400, "this is a reranking model");
        }
        let mut vectors = Vec::with_capacity(texts.len());
        let mut used = 0;
        for text in texts {
            let tokens = embedder.tokens(text);
            used += tokens.len();
            let mut vector = match embedder.embed(&tokens) {
                Ok(vector) => vector,
                Err(error) => return refuse(out, 400, &error.to_string()),
            };
            if let Some(kept) = body.get("dimensions").and_then(Json::as_usize) {
                vector.truncate(kept.max(1));
            }
            normalize(&mut vector);
            let numbers = vector.iter().map(|&value| Json::Number(value as f64));
            vectors.push(Json::Array(numbers.collect()));
        }
        let answer = match one {
            true => Json::object([("embedding", vectors.pop().unwrap_or(Json::Null))]),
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

    /// Handles `/api/show`.
    pub(super) fn ollama_show(&self, out: &mut impl Client) -> std::io::Result<()> {
        let model = &self.model;
        let made = self.made.clone().unwrap_or_else(|| Modelfile {
            from: vec![self.model_id.clone()],
            ..Modelfile::default()
        });
        let file = model.gguf();
        let arch = file.get_str("general.architecture").unwrap_or("");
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
        let number = |count: usize| Json::Number(count as f64);
        let info = Json::Object(vec![
            ("general.architecture".to_string(), Json::string(arch)),
            (
                "general.parameter_count".to_string(),
                number(model.n_params() as usize),
            ),
            (
                format!("{arch}.context_length"),
                number(model.config().n_ctx_train),
            ),
            (
                format!("{arch}.embedding_length"),
                number(model.config().n_embd),
            ),
        ]);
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
            ("model_info", info),
            ("capabilities", Json::Array(capabilities)),
        ]);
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

/// A request of Ollama's form in that of OpenAI's API. One with a prompt
/// becomes a chat, unless it is completed as it is.
fn translate(body: &Json, kind: Kind, raw: bool) -> Result<Json, String> {
    let mut members: Members = Vec::new();
    let mut set = |name: &str, value: Json| members.push((name.to_string(), value));
    let message = |role: &str, content: &Json| {
        Json::object([("role", Json::string(role)), ("content", content.clone())])
    };
    let images = body.get("images").and_then(Json::as_array).unwrap_or(&[]);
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
    use smallm::request::Job;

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
