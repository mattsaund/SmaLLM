//! The OpenAI-compatible API.
//!
//! | Method | Path                   | Purpose                           |
//! |--------|------------------------|-----------------------------------|
//! | GET    | `/health`              | Liveness check.                   |
//! | GET    | `/v1/models`           | Names the loaded model.           |
//! | POST   | `/v1/chat/completions` | Answers a conversation.           |
//! | POST   | `/v1/completions`      | Completes a plain text prompt.    |
//! | POST   | `/tokenize`            | Text to token ids.                |
//! | POST   | `/detokenize`          | Token ids to text.                |
//! | POST   | `/apply-template`      | A conversation as the model's prompt. |
//! | POST   | `/v1/embeddings`       | Embeds texts.                     |
//! | POST   | `/v1/rerank`           | Scores documents.                 |
//! | GET    | `/slots`               | What the context holds.           |
//! | POST   | `/slots/0?action=`     | Saves, restores or erases it.     |
//!
//! One model is loaded and requests take turns with it. The session keeps
//! its context between requests, so a chat that grows by one message only
//! pays for the new message.

use std::io::{BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use smallm::chat::Format;
use smallm::generate::{self, Choice, Finish, Overflow, Piece, Stats, ToolUse};
use smallm::json::Json;
use smallm::model::{Embedder, Pooling, normalize};
use smallm::{Model, SamplerConfig, Session};

use super::http::{self, Request};
use super::request::{Input, Job, Kind, ToolChoice};
use super::response::{Answer, Envelope, Scored, error_json, finish_reason, timings, to_base64};

/// Connections served at once. More than this are turned away, which keeps
/// a flood of requests from exhausting threads.
const MAX_CONNECTIONS: usize = 32;

/// How long a client may take to send its request.
const READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Tokens kept free for the answer when a long chat is trimmed to fit.
const ANSWER_RESERVE: usize = 256;

/// Everything the request handlers share.
pub struct Server {
    /// The session of a model that generates text. `None` for an encoder.
    pub session: Option<Mutex<Session>>,
    /// The embedder of an embedding or reranking model.
    pub embedder: Option<Mutex<Embedder>>,
    /// The model either of them runs.
    model: Arc<Model>,
    /// The chat format, with the server's choice about thinking, which a
    /// request can change.
    pub template: Option<Format>,
    /// The name clients see for the loaded model.
    pub model_id: String,
    /// When set, requests must carry it as a bearer token.
    pub api_key: Option<String>,
    /// What to do when a request fills the context, and the tokens at the
    /// start to keep. A chat keeps its opening, the system prompt and the first
    /// question, when `keep` is unset.
    pub overflow: Overflow,
    pub keep: Option<usize>,
    /// Sampling settings for requests that do not give their own: the
    /// server's options, over the model file's, over the built-in ones.
    pub sampler: SamplerConfig,
    /// A seed for every request that gives none. Without it, each request
    /// draws its own.
    pub seed: Option<u64>,
    /// Tokens to guess ahead, from `--draft-max`.
    pub guess: Option<usize>,
    /// Where clients may save the context, from `--slot-save-path`.
    pub slot_folder: Option<PathBuf>,
    connections: AtomicUsize,
    next_id: AtomicU64,
}

impl Server {
    pub fn new(
        session: Session,
        template: Option<Format>,
        model_id: String,
        api_key: Option<String>,
    ) -> Server {
        Server {
            model: Arc::clone(session.model()),
            sampler: SamplerConfig::from_model_file(session.model().gguf()),
            seed: None,
            guess: None,
            slot_folder: None,
            session: Some(Mutex::new(session)),
            embedder: None,
            template,
            model_id,
            api_key,
            overflow: Overflow::default(),
            keep: None,
            connections: AtomicUsize::new(0),
            next_id: AtomicU64::new(1),
        }
    }

    /// Accepts connections until the process ends.
    pub fn run(self: Arc<Server>, listener: TcpListener) {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue };
            let server = Arc::clone(&self);
            if server.connections.fetch_add(1, Ordering::Relaxed) >= MAX_CONNECTIONS {
                server.connections.fetch_sub(1, Ordering::Relaxed);
                let mut stream = stream;
                let _ = send_error(&mut stream, 503, "the server is busy");
                continue;
            }
            let spawned = std::thread::Builder::new()
                .name("smallm-http".to_string())
                .spawn(move || {
                    server.connection(stream);
                    server.connections.fetch_sub(1, Ordering::Relaxed);
                });
            if spawned.is_err() {
                self.connections.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    /// Serves the one request of a connection.
    fn connection(&self, stream: TcpStream) {
        let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
        let _ = stream.set_nodelay(true);
        let Ok(mut writer) = stream.try_clone() else {
            return;
        };
        let mut reader = BufReader::new(stream);
        let outcome = match Request::read(&mut reader) {
            Ok(Some(request)) => self.route(&request, &mut writer),
            Ok(None) => Ok(()),
            Err(rejection) => send_error(&mut writer, rejection.status, rejection.message),
        };
        // A failed write means the client left. There is nobody to tell.
        let _ = outcome;
    }

    /// Sends a request to its handler.
    fn route(&self, request: &Request, out: &mut impl Write) -> std::io::Result<()> {
        if let Some(key) = &self.api_key {
            let sent = request
                .header("authorization")
                .and_then(|value| value.strip_prefix("Bearer "));
            if sent != Some(key.as_str()) {
                return send_error(out, 401, "missing or wrong API key");
            }
        }
        match (request.method.as_str(), request.path.as_str()) {
            ("GET", "/health" | "/v1/health") => {
                send_json(out, 200, &Json::object([("status", Json::string("ok"))]))
            }
            ("GET", "/v1/models") => {
                let model = Json::object([
                    ("id", Json::string(&self.model_id)),
                    ("object", Json::string("model")),
                    ("owned_by", Json::string("smallm")),
                ]);
                let list = Json::object([
                    ("object", Json::string("list")),
                    ("data", Json::Array(vec![model])),
                ]);
                send_json(out, 200, &list)
            }
            ("POST", "/v1/chat/completions") => self.generate(request, out, Kind::Chat),
            ("POST", "/v1/completions") => self.generate(request, out, Kind::Text),
            ("POST", "/tokenize") => self.tokens(request, out, true),
            ("POST", "/detokenize") => self.tokens(request, out, false),
            ("POST", "/apply-template") => self.apply_template(request, out),
            ("GET", "/slots") => self.slots(out),
            ("POST", path) if path.starts_with("/slots/") => self.slot(request, out),
            ("POST", "/v1/embeddings" | "/embeddings") => self.embeddings(request, out),
            ("POST", "/v1/rerank" | "/rerank" | "/v1/reranking") => self.rerank(request, out),
            (
                _,
                "/health"
                | "/v1/health"
                | "/v1/models"
                | "/v1/chat/completions"
                | "/v1/completions"
                | "/tokenize"
                | "/detokenize"
                | "/apply-template"
                | "/slots"
                | "/v1/embeddings"
                | "/embeddings"
                | "/v1/rerank"
                | "/rerank"
                | "/v1/reranking",
            ) => send_error(out, 405, "method not allowed"),
            _ => send_error(out, 404, "no such endpoint"),
        }
    }

    /// A server for an embedding or reranking model.
    pub fn for_embedder(embedder: Embedder, model_id: String, api_key: Option<String>) -> Server {
        Server {
            model: Arc::clone(embedder.model()),
            session: None,
            embedder: Some(Mutex::new(embedder)),
            template: None,
            model_id,
            api_key,
            overflow: Overflow::default(),
            keep: None,
            sampler: SamplerConfig::default(),
            seed: None,
            guess: None,
            slot_folder: None,
            connections: AtomicUsize::new(0),
            next_id: AtomicU64::new(1),
        }
    }

    /// The embedder, or the error a request for one gets.
    fn embedder(
        &self,
        out: &mut impl Write,
    ) -> std::io::Result<Option<std::sync::MutexGuard<'_, Embedder>>> {
        match &self.embedder {
            Some(embedder) => Ok(Some(
                embedder.lock().unwrap_or_else(|poison| poison.into_inner()),
            )),
            None => {
                send_error(
                    out,
                    400,
                    "this model generates text: serve an embedding or reranking model",
                )?;
                Ok(None)
            }
        }
    }

    /// Handles `/v1/embeddings` in OpenAI's shape: `{"input": text}` or a
    /// list of texts, to one embedding of length one per text. `dimensions`
    /// keeps that many of its first floats, which models made for it allow,
    /// and `encoding_format` can ask for them as base64.
    fn embeddings(&self, request: &Request, out: &mut impl Write) -> std::io::Result<()> {
        let body = match std::str::from_utf8(&request.body)
            .map_err(|_| "the body is not UTF-8".to_string())
            .and_then(Json::parse)
        {
            Ok(body) => body,
            Err(message) => return send_error(out, 400, &message),
        };
        let texts: Vec<String> = match body.get("input") {
            Some(Json::String(text)) => vec![text.clone()],
            Some(Json::Array(items)) if items.iter().all(|item| item.as_str().is_some()) => items
                .iter()
                .filter_map(Json::as_str)
                .map(str::to_string)
                .collect(),
            _ => return send_error(out, 400, "'input' must be a string or a list of strings"),
        };
        let Some(mut embedder) = self.embedder(out)? else {
            return Ok(());
        };
        if embedder.pooling() == Pooling::Rank {
            return send_error(out, 400, "this is a reranking model: use /v1/rerank");
        }
        let dimensions = body.get("dimensions").and_then(Json::as_usize);
        let base64 = body.get("encoding_format").and_then(Json::as_str) == Some("base64");
        let mut data = Vec::with_capacity(texts.len());
        let mut used = 0;
        for (index, text) in texts.iter().enumerate() {
            let tokens = embedder.tokens(text);
            used += tokens.len();
            let mut vector = match embedder.embed(&tokens) {
                Ok(vector) => vector,
                Err(error) => return send_error(out, 400, &error.to_string()),
            };
            match dimensions {
                Some(kept) if kept == 0 || kept > vector.len() => {
                    let message = format!("'dimensions' must be 1 to {}", vector.len());
                    return send_error(out, 400, &message);
                }
                Some(kept) => vector.truncate(kept),
                None => {}
            }
            normalize(&mut vector);
            let embedding = match base64 {
                true => {
                    let bytes: Vec<u8> = vector.iter().flat_map(|v| v.to_le_bytes()).collect();
                    Json::string(to_base64(&bytes))
                }
                false => Json::Array(vector.iter().map(|&v| Json::Number(v as f64)).collect()),
            };
            data.push(Json::object([
                ("object", Json::string("embedding")),
                ("index", Json::Number(index as f64)),
                ("embedding", embedding),
            ]));
        }
        let usage = Json::object([
            ("prompt_tokens", Json::Number(used as f64)),
            ("total_tokens", Json::Number(used as f64)),
        ]);
        send_json(
            out,
            200,
            &Json::object([
                ("object", Json::string("list")),
                ("data", Json::Array(data)),
                ("model", Json::string(&self.model_id)),
                ("usage", usage),
            ]),
        )
    }

    /// Handles `/v1/rerank` in the shape llama.cpp's server and Jina use:
    /// `{"query": text, "documents": [texts], "top_n": n}` to the
    /// documents' indexes and scores, best first.
    fn rerank(&self, request: &Request, out: &mut impl Write) -> std::io::Result<()> {
        let body = match std::str::from_utf8(&request.body)
            .map_err(|_| "the body is not UTF-8".to_string())
            .and_then(Json::parse)
        {
            Ok(body) => body,
            Err(message) => return send_error(out, 400, &message),
        };
        let Some(query) = body.get("query").and_then(Json::as_str) else {
            return send_error(out, 400, "'query' must be a string");
        };
        let documents: Vec<&str> = match body.get("documents").and_then(Json::as_array) {
            Some(items) if items.iter().all(|item| item.as_str().is_some()) => {
                items.iter().filter_map(Json::as_str).collect()
            }
            _ => return send_error(out, 400, "'documents' must be a list of strings"),
        };
        let Some(mut embedder) = self.embedder(out)? else {
            return Ok(());
        };
        if embedder.pooling() != Pooling::Rank {
            return send_error(out, 400, "this model makes embeddings: use /v1/embeddings");
        }
        let mut scored = Vec::with_capacity(documents.len());
        let mut used = 0;
        for (index, document) in documents.iter().enumerate() {
            let tokens = embedder.pair(query, document);
            used += tokens.len();
            match embedder.embed(&tokens) {
                Ok(scores) => scored.push((index, scores.first().copied().unwrap_or(0.0))),
                Err(error) => return send_error(out, 400, &error.to_string()),
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top = body
            .get("top_n")
            .and_then(Json::as_usize)
            .unwrap_or(scored.len());
        let results = scored
            .into_iter()
            .take(top)
            .map(|(index, score)| {
                Json::object([
                    ("index", Json::Number(index as f64)),
                    ("relevance_score", Json::Number(score as f64)),
                ])
            })
            .collect();
        let usage = Json::object([
            ("prompt_tokens", Json::Number(used as f64)),
            ("total_tokens", Json::Number(used as f64)),
        ]);
        send_json(
            out,
            200,
            &Json::object([
                ("model", Json::string(&self.model_id)),
                ("object", Json::string("list")),
                ("usage", usage),
                ("results", Json::Array(results)),
            ]),
        )
    }

    /// Handles `/tokenize` and `/detokenize`, in the shape llama.cpp's
    /// server gave them.
    ///
    /// - Tokenize: `{"content": text}` to `{"tokens": [ids]}`. `add_special`
    ///   adds the tokens the model starts with, and `parse_special` reads
    ///   control tokens in the text. Both are off unless asked for.
    /// - Detokenize: `{"tokens": [ids]}` to `{"content": text}`.
    fn tokens(&self, request: &Request, out: &mut impl Write, encode: bool) -> std::io::Result<()> {
        let body = match std::str::from_utf8(&request.body)
            .map_err(|_| "the body is not UTF-8".to_string())
            .and_then(Json::parse)
        {
            Ok(body) => body,
            Err(message) => return send_error(out, 400, &message),
        };
        // The model is shared, so this does not wait for a generation.
        let tokenizer = self.model.tokenizer();
        if encode {
            let Some(text) = body.get("content").and_then(Json::as_str) else {
                return send_error(out, 400, "'content' must be a string");
            };
            let flag = |name: &str| body.get(name).and_then(Json::as_bool).unwrap_or(false);
            let ids = tokenizer.encode(text, flag("add_special"), flag("parse_special"));
            let ids = ids.into_iter().map(|id| Json::Number(id as f64)).collect();
            send_json(out, 200, &Json::object([("tokens", Json::Array(ids))]))
        } else {
            let Some(ids) = body.get("tokens").and_then(Json::as_array) else {
                return send_error(out, 400, "'tokens' must be an array of token ids");
            };
            let mut bytes = Vec::new();
            for id in ids {
                let known = id.as_usize().filter(|id| *id < tokenizer.n_tokens());
                let Some(id) = known else {
                    return send_error(out, 400, "'tokens' holds something that is not a token id");
                };
                tokenizer.append_piece(id as u32, true, &mut bytes);
            }
            let text = String::from_utf8_lossy(&bytes).into_owned();
            send_json(out, 200, &Json::object([("content", Json::string(text))]))
        }
    }

    /// The chat format for a request, with the request's choices. Its tools
    /// become part of the job.
    fn format(&self, job: &mut Job) -> Option<Format> {
        let mut template = self.template.clone()?;
        if let Some(thinking) = job.thinking {
            template.thinking = thinking;
        }
        template.variables.extend(job.variables.iter().cloned());
        if !job.tools.is_empty() && job.tool_choice != ToolChoice::None {
            template.tools = Arc::clone(&job.tools);
            let syntax = template.tool_syntax();
            // A model that has to call a tool finds its call begun.
            let begun = match &job.tool_choice {
                ToolChoice::Required => syntax.prefill(None),
                ToolChoice::Named(name) => syntax.prefill(Some(name)),
                ToolChoice::Auto | ToolChoice::None => None,
            };
            job.options.tools = Some(Arc::new(ToolUse {
                syntax,
                tools: Arc::clone(&job.tools),
                begun: begun.unwrap_or_default(),
            }));
        }
        Some(template)
    }

    /// Handles `/apply-template`, as llama.cpp's server does: `{"messages":
    /// [...]}` to `{"prompt": text}`.
    fn apply_template(&self, request: &Request, out: &mut impl Write) -> std::io::Result<()> {
        let parsed = std::str::from_utf8(&request.body)
            .map_err(|_| "the body is not UTF-8".to_string())
            .and_then(Json::parse)
            .and_then(|body| Job::from_json(&body, Kind::Chat, &self.sampler, self.seed));
        let mut job = match parsed {
            Ok(job) => job,
            Err(message) => return send_error(out, 400, &message),
        };
        let format = self.format(&mut job);
        let (Some(format), Input::Chat(messages)) = (format, &job.input) else {
            return send_error(out, 400, "this model has no chat format");
        };
        let tokenizer = self.model.tokenizer();
        let eos = tokenizer.eos().map(|token| tokenizer.token_text(token));
        let eos = String::from_utf8_lossy(eos.unwrap_or_default());
        match format.render(messages, true, &eos) {
            Ok(parts) => {
                let mut prompt: String = parts.into_iter().map(|part| part.text).collect();
                if let Some(tools) = &job.options.tools {
                    prompt.push_str(&tools.begun);
                }
                send_json(out, 200, &Json::object([("prompt", Json::string(prompt))]))
            }
            Err(error) => send_error(out, 400, &error.to_string()),
        }
    }

    /// Handles both completion endpoints.
    fn generate(&self, request: &Request, out: &mut impl Write, kind: Kind) -> std::io::Result<()> {
        let parsed = std::str::from_utf8(&request.body)
            .map_err(|_| "the body is not UTF-8".to_string())
            .and_then(Json::parse)
            .and_then(|body| Job::from_json(&body, kind, &self.sampler, self.seed));
        let mut job = match parsed {
            Ok(job) => job,
            Err(message) => return send_error(out, 400, &message),
        };

        let Some(session) = &self.session else {
            return send_error(
                out,
                400,
                "this model makes embeddings or scores: use /v1/embeddings or /v1/rerank",
            );
        };
        // Requests take turns with the one session.
        let mut session = session.lock().unwrap_or_else(|poison| poison.into_inner());
        let format = match &job.input {
            Input::Chat(_) => self.format(&mut job),
            Input::Text(_) => None,
        };
        let (tokens, system) = match &job.input {
            Input::Text(prompt) => (session.model().tokenizer().encode(prompt, true, true), None),
            Input::Chat(messages) => {
                let Some(template) = format else {
                    return send_error(
                        out,
                        400,
                        "this model has no chat format. Use /v1/completions.",
                    );
                };
                let tokenizer = session.model().tokenizer();
                let fitting = generate::chat_tokens_fitting(
                    tokenizer,
                    &template,
                    messages,
                    session.n_ctx(),
                    ANSWER_RESERVE,
                    self.overflow,
                );
                let mut tokens = match fitting {
                    Ok((tokens, _)) => tokens,
                    Err(error) => return send_error(out, 400, &error.to_string()),
                };
                let system = generate::opening_tokens(tokenizer, &template, messages, &tokens);
                if let Some(tools) = job.options.tools.as_ref().filter(|t| !t.begun.is_empty()) {
                    tokens.extend(tokenizer.encode_parts(&[(&tools.begun, true)], false));
                }
                (tokens, Some(system))
            }
        };
        job.options.overflow = self.overflow;
        job.options.keep = self.keep.or(system);
        job.options.guess = self.guess;
        if tokens.is_empty() {
            return send_error(out, 400, "the prompt is empty");
        }
        if tokens.len() >= session.n_ctx() && self.overflow == Overflow::Stop {
            return send_error(out, 400, "the prompt does not fit in the context window");
        }

        let id = format!(
            "{}-{:x}",
            kind.id_prefix(),
            self.next_id.fetch_add(1, Ordering::Relaxed)
        );
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |time| time.as_secs());
        let envelope = Envelope {
            id: &id,
            created,
            model: &self.model_id,
            kind,
            tokenizer: self.model.tokenizer(),
        };

        // The prompt comes back first when the request asks for it, and its
        // tokens with how likely each one was.
        let mut answer = Answer::default();
        if let (true, Input::Text(prompt)) = (job.echo, &job.input) {
            answer.text.push_str(prompt);
        }
        if job.options.probabilities.is_some() {
            answer.tokens = Some(Vec::new());
        }
        if let (true, Some(top)) = (job.echo, job.options.probabilities) {
            match score_prompt(&mut session, &tokens, top) {
                Ok(scored) => answer.tokens = Some(scored),
                Err(error) => return send_error(out, 400, &error.to_string()),
            }
        }

        if job.stream {
            http::start_events(out)?;
            if kind == Kind::Chat {
                let first = envelope.chunk(Some("assistant"), Some(""), None, None);
                http::send_event(out, &first.to_text())?;
            }
            if job.echo {
                let logprobs = answer.tokens.as_ref();
                let logprobs = logprobs.map(|tokens| envelope.logprobs(tokens, 0));
                let first = envelope.chunk(None, Some(&answer.text), logprobs, None);
                http::send_event(out, &first.to_text())?;
            }
            let mut sent = answer.text.chars().count();
            let result = run(&mut session, &tokens, &job, |piece| {
                let chunk = if piece.reasoning {
                    envelope.reasoning_chunk(piece.text)
                } else if !piece.calls.is_empty() {
                    envelope.calls_chunk(job.allowed_calls(piece.calls))
                } else {
                    let scored: Vec<Scored> = piece.tokens.iter().map(Scored::from).collect();
                    let logprobs = job.options.probabilities;
                    let logprobs = logprobs.map(|_| envelope.logprobs(&scored, sent));
                    sent += piece.text.chars().count();
                    envelope.chunk(None, Some(piece.text), logprobs, None)
                };
                http::send_event(out, &chunk.to_text()).is_ok()
            });
            match result {
                Ok(stats) => {
                    log_request(&id, &stats);
                    let finish = Some(finish_reason(stats.finish));
                    let mut last = envelope.chunk(None, None, None, finish);
                    if let Json::Object(members) = &mut last {
                        members.push(("timings".to_string(), timings(&stats)));
                    }
                    http::send_event(out, &last.to_text())?;
                    if job.include_usage {
                        http::send_event(out, &envelope.usage_chunk(&stats).to_text())?;
                    }
                    http::send_event(out, "[DONE]")
                }
                Err(error) => http::send_event(out, &error_json(&error.to_string()).to_text()),
            }
        } else {
            let result = run(&mut session, &tokens, &job, |piece| {
                if piece.reasoning {
                    answer.reasoning.push_str(piece.text);
                } else {
                    answer.text.push_str(piece.text);
                }
                answer
                    .calls
                    .extend_from_slice(job.allowed_calls(piece.calls));
                if let Some(tokens) = &mut answer.tokens {
                    tokens.extend(piece.tokens.iter().map(Scored::from));
                }
                true
            });
            match result {
                Ok(stats) => {
                    log_request(&id, &stats);
                    send_json(out, 200, &envelope.complete(&answer, &stats))
                }
                Err(error) => send_error(out, 500, &error.to_string()),
            }
        }
    }
}

/// Generates for a request. One that asks for no tokens only has its prompt
/// read.
fn run(
    session: &mut Session,
    tokens: &[u32],
    job: &Job,
    on_piece: impl FnMut(Piece<'_>) -> bool,
) -> smallm::Result<Stats> {
    if !job.prompt_only {
        return generate::run_tokens_with(session, tokens, &job.options, on_piece);
    }
    Ok(Stats {
        prompt_tokens: tokens.len(),
        reused_tokens: 0,
        prompt_time: Duration::ZERO,
        generated_tokens: 0,
        generate_time: Duration::ZERO,
        guessed_tokens: 0,
        accepted_tokens: 0,
        finish: Finish::Length,
        context_tokens: session.tokens().len(),
        context_size: session.n_ctx(),
        dropped_tokens: 0,
        context_bytes: session.cache_bytes(),
    })
}

/// Reads a prompt, and finds how likely each of its tokens was after the
/// ones before it, with the `top` most likely ones in its place.
fn score_prompt(session: &mut Session, tokens: &[u32], top: usize) -> smallm::Result<Vec<Scored>> {
    let mut scored = vec![Scored {
        token: tokens[0],
        choice: None,
    }];
    session.clear();
    session.start_prompt();
    session.eval_each(tokens, |index, logits| {
        if let Some(&token) = tokens.get(index + 1) {
            scored.push(Scored {
                token,
                choice: Some(Choice::new(logits, token, top)),
            });
        }
    })?;
    Ok(scored)
}

/// Prints one line per answered request on the server's console: its speed
/// and how full the context is.
fn log_request(id: &str, stats: &Stats) {
    eprintln!("{id}: {}", crate::commands::stats_line(stats));
}

pub(super) fn send_json(out: &mut impl Write, status: u16, body: &Json) -> std::io::Result<()> {
    http::respond(out, status, "application/json", body.to_text().as_bytes())
}

pub(super) fn send_error(out: &mut impl Write, status: u16, message: &str) -> std::io::Result<()> {
    send_json(out, status, &error_json(message))
}
