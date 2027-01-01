//! The OpenAI-compatible API of one model.
//!
//! | Method | Path                   | Purpose                           |
//! |--------|------------------------|-----------------------------------|
//! | POST   | `/v1/chat/completions` | Answers a conversation.           |
//! | POST   | `/v1/completions`      | Completes plain text prompts.     |
//! | POST   | `/v1/responses`        | Does so in items, see `responses.rs`. |
//! | POST   | `/completion`, `/infill` ... | llama.cpp's own API, see `native.rs`. |
//! | POST   | `/v1/messages`         | Anthropic's API, see `anthropic.rs`. |
//! | POST   | `/api/...`             | Ollama's API, see `ollama.rs`.    |
//! | POST   | `/tokenize`            | Text to token ids.                |
//! | POST   | `/detokenize`          | Token ids to text.                |
//! | POST   | `/apply-template`      | A conversation as the model's prompt. |
//! | POST   | `/v1/embeddings`       | Embeds texts.                     |
//! | POST   | `/v1/rerank`           | Scores documents.                 |
//! | POST   | `/v1/systemone`        | Answers questions about a state.  |
//! | POST   | `/v1/audio/speech`     | Says a text, see `speech.rs`.     |
//! | POST   | `/tts`                 | The same in llama.cpp's shape.    |
//! | POST   | `/v1/audio/transcriptions` | Writes down a sound, see `audio.rs`. |
//! | GET    | `/slots`               | What the contexts hold.           |
//! | POST   | `/slots/N?action=`     | Saves, restores or erases one.    |
//!
//! Requests that come at the same time run together, as many as there are
//! contexts, and the others wait. Contexts are kept between
//! requests, so a chat that grows by one message only pays for the new
//! message. See `pool.rs`.
//!
//! A chat's messages may hold images, as `image_url` parts with data URLs,
//! when the model has an encoder of images (`--mmproj`). Their rows are
//! made before the prompt is read, and stand in it as tokens do, so a chat
//! about an image does not read the image again.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use smallm::chat::{Format, Message, Role};
use smallm::decide::Decider;
use smallm::generate::{self, Choice, Options, Overflow, Piece, Stats};
use smallm::json::Json;
use smallm::media::{Attachment, File, Kind as MediaKind, Projector};
use smallm::model::{Embedder, Pooling, Prompt, normalize};
use smallm::pulse;
use smallm::request::{self, Input, Job, Kind, SentCalls};
use smallm::{Model, SamplerConfig, Session};

use super::http::{self, Client, Request};
use super::pool::{Pool, Taken};
use super::realtime::Listening;
use super::response::{Answer, Envelope, Scored, error_json, finish_reason, timings, to_base64};
use super::speech::{Format as SpeechFormat, Speaking};
use crate::commands::packing;
use crate::modelfile::Modelfile;
use crate::watch::WATCH;

/// What the answers of a model took together.
#[derive(Default)]
struct Totals {
    requests: f64,
    prompt_tokens: f64,
    prompt_seconds: f64,
    tokens: f64,
    seconds: f64,
}

/// Everything the request handlers share.
pub struct Server {
    /// The contexts of a model that generates text. `None` for an embedding
    /// model.
    pub pool: Option<Pool>,
    /// The embedder of an embedding or reranking model.
    pub embedder: Option<Mutex<Embedder>>,
    /// The share of the embedder's layers that run on GPUs.
    embedder_on_gpus: f64,
    /// What runs a decision model.
    decider: Option<Mutex<Decider>>,
    /// What a speech model speaks with, if it does.
    pub speaking: Option<Speaking>,
    /// A model that speaks while it listens.
    pub listening: Option<Listening>,
    /// The encoders that a model sees images and hears sounds through, from
    /// its mmproj file.
    pub encoders: Option<Arc<Projector>>,
    /// The model any of them runs.
    pub(super) model: Arc<Model>,
    /// The chat format, with the server's choice about thinking, which a
    /// request can change.
    pub template: Option<Format>,
    /// The name clients see for the loaded model.
    pub model_id: String,
    /// What makes this model of another one, if something does.
    pub made: Option<Modelfile>,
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
    /// The most tokens of an answer where the request does not say, from
    /// `--max-tokens`.
    pub max_tokens: Option<usize>,
    /// Whether answers go on where the model would end them, from `--ignore-eos`.
    pub ignore_end: bool,
    /// Whether the same request gets the same answer every time, from `--repeatable`.
    pub repeatable: bool,
    /// Tokens to guess ahead, from `--draft-max`.
    pub guess: Option<usize>,
    /// Whether the model reads what is after a gap in code before what is
    /// ahead of it, from `--spm-infill`.
    pub suffix_first: bool,
    /// Tokens a model may reason for, unless a request says otherwise.
    pub reasoning_budget: Option<usize>,
    /// Where clients may save the context, from `--slot-save-path`.
    pub slot_folder: Option<PathBuf>,
    next_id: AtomicU64,
    totals: Mutex<Totals>,
}

impl Server {
    pub fn new(model: Arc<Model>, pool: Pool, template: Option<Format>) -> Server {
        Server {
            sampler: SamplerConfig::from_model_file(model.gguf()),
            model,
            seed: None,
            max_tokens: None,
            ignore_end: false,
            repeatable: false,
            guess: None,
            suffix_first: false,
            reasoning_budget: None,
            slot_folder: None,
            pool: Some(pool),
            embedder: None,
            embedder_on_gpus: 0.0,
            decider: None,
            speaking: None,
            listening: None,
            encoders: None,
            template,
            model_id: String::new(),
            made: None,
            overflow: Overflow::default(),
            keep: None,
            next_id: AtomicU64::new(1),
            totals: Mutex::default(),
        }
    }

    /// Sends a request to its handler.
    pub fn route(&self, request: &Request, out: &mut impl Client) -> std::io::Result<()> {
        match (request.method.as_str(), request.path.as_str()) {
            (
                "POST",
                "/v1/chat/completions"
                | "/chat/completions"
                | "/v1/completions"
                | "/completion"
                | "/completions"
                | "/infill"
                | "/v1/responses"
                | "/responses"
                | "/v1/messages"
                | "/api/chat"
                | "/api/generate"
                | "/v1/audio/transcriptions"
                | "/audio/transcriptions",
            ) if self.model.is_speech() || self.listening.is_some() => {
                send_error(out, 501, self.other_use())
            }
            ("POST", "/v1/chat/completions" | "/chat/completions") => {
                self.generate(request, out, Kind::Chat)
            }
            ("POST", "/v1/completions") => self.generate(request, out, Kind::Text),
            ("POST", "/completion" | "/completions") => self.completion(request, out, false),
            ("POST", "/infill") => self.completion(request, out, true),
            ("POST", "/v1/chat/completions/input_tokens" | "/chat/completions/input_tokens") => {
                self.chat_tokens(request, out)
            }
            ("POST", "/v1/responses" | "/responses") => self.responses(request, out),
            ("POST", "/v1/responses/input_tokens" | "/responses/input_tokens") => {
                self.response_tokens(request, out)
            }
            ("POST", "/v1/messages") => self.messages(request, out),
            ("POST", "/v1/messages/count_tokens") => self.count_tokens(request, out),
            ("POST", "/api/chat") => self.ollama_answer(request, out, Kind::Chat),
            ("POST", "/api/generate") => self.ollama_answer(request, out, Kind::Text),
            ("POST", "/api/embed") => self.ollama_embed(request, out, false),
            ("POST", "/api/embeddings") => self.ollama_embed(request, out, true),
            ("POST", "/api/show") => self.ollama_show(request, out),
            ("POST", "/tokenize") => self.tokens(request, out, true),
            ("POST", "/detokenize") => self.tokens(request, out, false),
            ("POST", "/apply-template") => self.apply_template(request, out),
            ("GET", "/slots") => self.slots(out),
            ("GET", "/lora-adapters") => self.lora_adapters(out),
            ("POST", "/lora-adapters") => self.set_lora_adapters(request, out),
            ("POST", path) if path.starts_with("/slots/") => self.slot(request, out),
            ("POST", "/v1/embeddings") => self.embeddings(request, out),
            ("POST", "/embedding" | "/embeddings") => self.own_embeddings(request, out),
            ("POST", "/v1/rerank" | "/rerank" | "/v1/reranking" | "/reranking") => {
                self.rerank(request, out)
            }
            ("POST", "/v1/systemone") => self.decide(request, out),
            ("POST", "/v1/audio/speech" | "/audio/speech") => {
                self.speech(request, out, SpeechFormat::Pcm16)
            }
            ("POST", "/tts") => self.speech(request, out, SpeechFormat::Floats),
            ("GET", "/props") => send_json(out, 200, &self.props(false)),
            ("POST", "/v1/audio/transcriptions" | "/audio/transcriptions") => {
                self.transcription(request, out)
            }
            (
                _,
                "/v1/chat/completions"
                | "/chat/completions"
                | "/v1/chat/completions/input_tokens"
                | "/chat/completions/input_tokens"
                | "/v1/completions"
                | "/completion"
                | "/completions"
                | "/infill"
                | "/v1/responses"
                | "/responses"
                | "/v1/responses/input_tokens"
                | "/responses/input_tokens"
                | "/v1/messages"
                | "/v1/messages/count_tokens"
                | "/api/chat"
                | "/api/generate"
                | "/api/embed"
                | "/api/embeddings"
                | "/api/show"
                | "/tokenize"
                | "/detokenize"
                | "/apply-template"
                | "/slots"
                | "/lora-adapters"
                | "/v1/embeddings"
                | "/embedding"
                | "/embeddings"
                | "/v1/rerank"
                | "/rerank"
                | "/v1/reranking"
                | "/reranking"
                | "/v1/systemone"
                | "/v1/audio/speech"
                | "/audio/speech"
                | "/tts"
                | "/props"
                | "/v1/audio/transcriptions"
                | "/audio/transcriptions",
            ) => send_error(out, 405, "method not allowed"),
            _ => send_error(out, 404, "no such endpoint"),
        }
    }

    /// A server for an embedding or reranking model.
    pub fn for_embedder(embedder: Embedder) -> Server {
        let model = Arc::clone(embedder.model());
        Server {
            embedder_on_gpus: embedder.on_gpus(),
            embedder: Some(Mutex::new(embedder)),
            ..Server::without_text(model)
        }
    }

    /// A server for a model that speaks without a context, whose text side is
    /// an encoder.
    pub fn for_speech(model: Arc<Model>, speaking: Speaking) -> Server {
        Server {
            speaking: Some(speaking),
            ..Server::without_text(model)
        }
    }

    /// A server for a model that speaks while it listens.
    pub fn for_listening(model: Arc<Model>, listening: Listening) -> Server {
        Server {
            listening: Some(listening),
            ..Server::without_text(model)
        }
    }

    /// A server for a decision model.
    pub fn for_decider(decider: Decider) -> Server {
        let model = Arc::clone(decider.model());
        let mut server = Server::without_text(model);
        server.set_decider(decider);
        server
    }

    /// Lets the server answer questions with decisions, beside what else it
    /// does.
    pub fn set_decider(&mut self, decider: Decider) {
        self.decider = Some(Mutex::new(decider));
    }

    /// A server for a model that does not generate text.
    fn without_text(model: Arc<Model>) -> Server {
        Server {
            model,
            pool: None,
            embedder: None,
            embedder_on_gpus: 0.0,
            decider: None,
            speaking: None,
            listening: None,
            encoders: None,
            template: None,
            model_id: String::new(),
            made: None,
            overflow: Overflow::default(),
            keep: None,
            sampler: SamplerConfig::default(),
            seed: None,
            max_tokens: None,
            ignore_end: false,
            repeatable: false,
            guess: None,
            suffix_first: false,
            reasoning_budget: None,
            slot_folder: None,
            next_id: AtomicU64::new(1),
            totals: Mutex::default(),
        }
    }

    /// The share of the model's layers that run on GPUs.
    pub(super) fn on_gpus(&self) -> f64 {
        match &self.pool {
            Some(pool) => pool.on_gpus(),
            None => self.embedder_on_gpus,
        }
    }

    /// The embedder, or the error a request for one gets.
    pub(super) fn embedder(
        &self,
        out: &mut impl Client,
    ) -> std::io::Result<Option<MutexGuard<'_, Embedder>>> {
        let embedder = self.held_embedder();
        if embedder.is_none() {
            let message = "this model generates text: serve an embedding or reranking model";
            send_error(out, 400, message)?;
        }
        Ok(embedder)
    }

    /// The embedder of an embedding or reranking model, once no other request
    /// has it.
    pub(super) fn held_embedder(&self) -> Option<MutexGuard<'_, Embedder>> {
        Some(pulse::lock(self.embedder.as_ref()?))
    }

    /// The tokens of a text to embed, with those that the model wants around
    /// it. A list of tokens is read as it is.
    pub(super) fn embedded_tokens(
        &self,
        embedder: &Embedder,
        input: &Input,
    ) -> smallm::Result<Vec<u32>> {
        match input {
            Input::Text(text) => Ok(embedder.tokens(text)),
            Input::Mixed(parts) => request::mixed_tokens(self.model.tokenizer(), parts),
            _ => Err(smallm::Error::unsupported("anything but texts here")),
        }
    }

    /// The embeddings of the `inputs` of a request, and how many tokens they have.
    pub(super) fn embed_inputs(
        &self,
        embedder: &mut Embedder,
        inputs: &[Input],
    ) -> smallm::Result<(Vec<Vec<f32>>, usize)> {
        let tokens = inputs
            .iter()
            .map(|input| self.embedded_tokens(embedder, input));
        let tokens = tokens.collect::<smallm::Result<Vec<Vec<u32>>>>()?;
        let used = tokens.iter().map(Vec::len).sum();
        Ok((embedder.embed_all(&tokens)?, used))
    }

    /// Handles `/v1/embeddings` in OpenAI's shape: `{"input": text}` or a
    /// list of texts, to one embedding of length one per text. `dimensions`
    /// keeps that many of its first floats, which models made for it allow,
    /// and `encoding_format` can ask for them as base64.
    fn embeddings(&self, request: &Request, out: &mut impl Client) -> std::io::Result<()> {
        let body = match parse_body(request) {
            Ok(body) => body,
            Err(message) => return send_error(out, 400, &message),
        };
        let inputs = match request::inputs(&body, "input") {
            Ok(inputs) => inputs,
            Err(message) => return send_error(out, 400, &message),
        };
        let Some(mut embedder) = self.embedder(out)? else {
            return Ok(());
        };
        if embedder.pooling() == Pooling::Rank {
            return send_error(out, 400, "this is a reranking model: use /v1/rerank");
        }
        let dimensions = body.get("dimensions").and_then(Json::as_usize);
        let base64 = body.get("encoding_format").and_then(Json::as_str) == Some("base64");
        let (vectors, used) = match self.embed_inputs(&mut embedder, &inputs) {
            Ok(made) => made,
            Err(error) => return send_error(out, 400, &error.to_string()),
        };
        let mut data = Vec::with_capacity(vectors.len());
        for (index, mut vector) in vectors.into_iter().enumerate() {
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

    /// Handles `/v1/systemone`, as llama.cpp's server does: questions about a
    /// state, answered by a decision model. See [`smallm::decide`].
    fn decide(&self, request: &Request, out: &mut impl Client) -> std::io::Result<()> {
        let Some(decider) = &self.decider else {
            return send_error(out, 501, "this is not a decision model");
        };
        let body = match parse_body(request) {
            Ok(body) => body,
            Err(message) => return send_error(out, 400, &message),
        };
        let mut decider = pulse::lock(decider);
        let decisions = match decider.answer(&body) {
            Ok(decisions) => decisions,
            Err(error) => {
                let status = match error {
                    smallm::Error::Unsupported(_) => 501,
                    smallm::Error::Format(_) => 500,
                    _ => 400,
                };
                return send_error(out, status, &error.to_string());
            }
        };
        let usage = Json::object([
            ("input_tokens", Json::Number(decisions.input_tokens as f64)),
            ("output_tokens", Json::Number(0.0)),
        ]);
        send_json(
            out,
            200,
            &Json::object([
                ("model", Json::string(&self.model_id)),
                ("answers", decisions.answers),
                ("usage", usage),
            ]),
        )
    }

    /// Handles `/v1/rerank` in the shape llama.cpp's server and Jina use:
    /// `{"query": text, "documents": [texts], "top_n": n}` to the
    /// documents' indexes and scores, best first.
    fn rerank(&self, request: &Request, out: &mut impl Client) -> std::io::Result<()> {
        let body = match parse_body(request) {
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
        let pairs = documents.iter().map(|text| embedder.pair(query, text));
        let pairs: Vec<Vec<u32>> = pairs.collect();
        let used: usize = pairs.iter().map(Vec::len).sum();
        let scores = match embedder.embed_all(&pairs) {
            Ok(scores) => scores,
            Err(error) => return send_error(out, 400, &error.to_string()),
        };
        let scores = scores.iter().map(|scores| scores.first().copied());
        let mut scored: Vec<(usize, f32)> =
            scores.map(Option::unwrap_or_default).enumerate().collect();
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
    fn tokens(
        &self,
        request: &Request,
        out: &mut impl Client,
        encode: bool,
    ) -> std::io::Result<()> {
        let body = match parse_body(request) {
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

    /// Handles `/apply-template`, as llama.cpp's server does: `{"messages":
    /// [...]}` to `{"prompt": text}`.
    fn apply_template(&self, request: &Request, out: &mut impl Client) -> std::io::Result<()> {
        let parsed = parse_body(request).and_then(|body| self.job(&body, Kind::Chat, self.seed));
        let mut job = match parsed {
            Ok(job) => job,
            Err(message) => return send_error(out, 400, &message),
        };
        let Some(format) = &self.template else {
            return send_error(out, 400, "this model has no chat format");
        };
        match job.prompt_text(&self.model, format) {
            Ok(prompt) => send_json(out, 200, &Json::object([("prompt", Json::string(prompt))])),
            Err(error) => send_error(out, 400, &error.to_string()),
        }
    }

    /// Reads a request for an answer. What it does not say is as the server has it.
    pub(super) fn job(&self, body: &Json, kind: Kind, seed: Option<u64>) -> Result<Job, String> {
        let mut job = Job::from_json(body, kind, &self.sampler, seed)?;
        self.begin(&mut job);
        Ok(job)
    }

    /// The same for one that may have several prompts.
    pub(super) fn jobs(
        &self,
        body: &Json,
        kind: Kind,
        seed: Option<u64>,
    ) -> Result<Vec<Job>, String> {
        let mut jobs = Job::each_from_json(body, kind, &self.sampler, seed)?;
        jobs.iter_mut().for_each(|job| self.begin(job));
        Ok(jobs)
    }

    /// Has a request begin and end as the model's Modelfile says: with the system message,
    /// if it has none, the example of a conversation, and the texts to stop at. A
    /// conversation that goes on began with them.
    pub(super) fn begin(&self, job: &mut Job) {
        let Some(made) = &self.made else {
            return;
        };
        if job.options.stop.is_empty() {
            job.options.stop = made.stop();
        }
        let messages = match &mut job.input {
            Input::Chat(messages) if job.before.is_empty() => messages,
            _ => return,
        };
        let is_system = |message: &Message| message.role == Role::System;
        if let (false, Some(system)) = (messages.first().is_some_and(is_system), self.system()) {
            messages.insert(0, Message::new(Role::System, system));
        }
        let at = usize::from(messages.first().is_some_and(is_system));
        messages.splice(at..at, made.example());
    }

    /// The system message of a conversation without one.
    pub(super) fn system(&self) -> Option<&str> {
        let system = self.made.as_ref()?.system.as_deref();
        system.filter(|text| !text.is_empty())
    }

    /// Every prompt of a request as tokens, and the contexts to read them
    /// with.
    pub(super) fn prepare_each(&self, jobs: Vec<Job>) -> Result<(&Pool, Vec<Asked>), String> {
        let mut asked = Vec::with_capacity(jobs.len());
        let mut contexts = None;
        for mut job in jobs {
            let (pool, tokens) = self.prepare(&mut job)?;
            contexts = Some(pool);
            asked.push(Asked { job, tokens });
        }
        Ok((contexts.ok_or("there is no prompt")?, asked))
    }

    /// The prompt of a request as tokens, and the contexts to read it with.
    /// The request takes the server's choices where it has none of its own.
    pub(super) fn prepare(&self, job: &mut Job) -> Result<(&Pool, Vec<u32>), String> {
        // Cohere Transcribe takes a sound in a chat too, whose system message
        // says how to write it down.
        let sounds = job.files.iter().any(|file| file.kind() == MediaKind::Sound);
        let hears = self.model.attends_to_media() && sounds;
        let writes = self
            .pool
            .as_ref()
            .filter(|_| hears || !self.only_writes_down());
        let pool = writes.ok_or_else(|| self.other_use())?;
        let format = self.template.as_ref();
        if job.is_chat() && format.is_none() {
            return Err("this model has no chat format. Use /v1/completions.".to_string());
        }
        if let Some(slot) = job.slot.filter(|&slot| slot >= pool.len()) {
            return Err(format!("there is no slot {slot}"));
        }
        job.scales(&self.model)?;
        if let Input::Gap(gap) = &mut job.input {
            gap.suffix_first = self.suffix_first;
        }
        let tokens = match job.files.is_empty() {
            true => job
                .prompt(&self.model, format, pool.n_ctx(), self.overflow, self.keep)
                .map_err(|error| error.to_string())?,
            // The rows of sounds and images come from the model's encoders.
            false => {
                let prompt = self.prompt_with_media(job, format, pool.n_ctx())?;
                if hears && prompt.media().len() > 1 {
                    return Err(
                        "this model hears up to 35 seconds of one sound in a chat. Use \
                                /v1/audio/transcriptions for longer ones"
                            .to_string(),
                    );
                }
                let tokens = prompt.tokens().to_vec();
                job.media = Some(prompt);
                tokens
            }
        };
        self.settle(job, pool, tokens.len())?;
        Ok((pool, tokens))
    }

    /// What to do with a model that does not write text.
    fn other_use(&self) -> &'static str {
        if self.listening.is_some() {
            "this model speaks while it listens: connect a WebSocket to /v1/realtime"
        } else if self.model.is_speech() || self.speaking.is_some() {
            "this model speaks, and answers nothing in words: use /v1/audio/speech"
        } else if self.only_writes_down() {
            "this model only writes down what it hears: use /v1/audio/transcriptions, or connect \
             a WebSocket to /v1/realtime"
        } else if self.decider.is_some() {
            "this model makes decisions: use /v1/systemone"
        } else {
            "this model makes embeddings or scores: use /v1/embeddings or /v1/rerank"
        }
    }

    /// Gives a request the server's choices where it has none of its own, once
    /// its prompt is known, which has `len` tokens.
    pub(super) fn settle(&self, job: &mut Job, pool: &Pool, len: usize) -> Result<(), String> {
        let ignores_end = *job.ignore_end.get_or_insert(self.ignore_end);
        if ignores_end {
            let ends = self.model.tokenizer().end_tokens();
            job.options.sampler.ban(ends);
        }
        if job.repeatable.unwrap_or(self.repeatable) {
            job.options.exact = true;
        }
        // A model that never ends its answer would keep a context for good.
        if job.options.max_tokens == 0 {
            let longest = pool.longest();
            job.options.max_tokens = self.max_tokens.map_or(longest, |most| most.min(longest));
        }
        job.options.guess = self.guess;
        if job.options.reasoning_budget.is_none() {
            job.options.reasoning_budget = self.reasoning_budget;
        }
        if len == 0 {
            return Err("the prompt is empty".to_string());
        }
        let overflow = job.overflow.unwrap_or(self.overflow);
        let n_ctx = pool.n_ctx();
        if len >= n_ctx && (job.whole || overflow == Overflow::Stop) {
            return Err("the prompt does not fit in the context window".to_string());
        }
        // A prompt that takes more would lose its start to make room for the answer. This
        // answer ends where the context is full instead.
        if job.whole && len > n_ctx - generate::room_for_answer(n_ctx) {
            job.options.overflow = Overflow::Stop;
        }
        Ok(())
    }

    /// The prompt of a chat whose messages hold sounds or images, with the
    /// rows that the model's encoders make of them in it.
    fn prompt_with_media(
        &self,
        job: &mut Job,
        format: Option<&Format>,
        n_ctx: usize,
    ) -> Result<Prompt, String> {
        let attachments = self.attachments(&job.files, n_ctx)?;
        let (overflow, keep) = (self.overflow, self.keep);
        job.prompt_with(&self.model, format, n_ctx, overflow, keep, &attachments)
            .map_err(|error| error.to_string())
    }

    /// What the model's encoders make of the images and sounds of a request, in
    /// order. Sounds that would not fit in a context of `n_ctx` are refused.
    pub(super) fn attachments(
        &self,
        files: &[File],
        n_ctx: usize,
    ) -> Result<Vec<Attachment>, String> {
        let encoders = self.encoders.as_ref();
        let reads = |file: &&File| encoders.is_some_and(|own| own.reads(file.kind()));
        if let Some(file) = files.iter().find(|file| !reads(file)) {
            let does_not = match file.kind() {
                MediaKind::Image => "see images",
                MediaKind::Sound => "hear sounds",
            };
            return Err(format!(
                "this model does not {does_not}. Serve it with its encoders, an mmproj file \
                 (--mmproj)"
            ));
        }
        let attach = |own: &Arc<Projector>| own.attach(files, &self.model, n_ctx);
        let attached = encoders.map_or(Ok(Vec::new()), attach);
        attached.map_err(|error| error.to_string())
    }

    /// The seed of the answers to a request that has none: that of its job, or
    /// the server's if it has one.
    pub(super) fn seed_for(&self, request: &Request) -> Option<u64> {
        let job = request.job.as_ref().map(|job| job.seed);
        job.or(self.seed)
    }

    /// The seed of an answer that asks for none: the server's, or a new one.
    pub(super) fn any_seed(&self) -> u64 {
        let clock = SystemTime::now().duration_since(UNIX_EPOCH);
        let clock = clock.map_or(0, |time| time.as_nanos() as u64);
        self.seed.unwrap_or(clock)
    }

    /// A name for an answer that no other has had.
    pub(super) fn unique_id(&self) -> String {
        format!("{:x}", self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    /// Notes what an answer took, on the terminal and for `/metrics`.
    pub(super) fn log(&self, id: &str, stats: &Stats) {
        eprintln!("{id}: {}", crate::commands::stats_line(stats));
        self.count(
            stats.prompt_tokens - stats.reused_tokens,
            stats.prompt_time,
            stats.generated_tokens,
            stats.generate_time,
        );
    }

    /// Adds a request to the counts of `/metrics`: the tokens it read and
    /// wrote, and how long each took.
    pub(super) fn count(&self, read: usize, reading: Duration, wrote: usize, writing: Duration) {
        let mut totals = self
            .totals
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        totals.requests += 1.0;
        totals.prompt_tokens += read as f64;
        totals.prompt_seconds += reading.as_secs_f64();
        totals.tokens += wrote as f64;
        totals.seconds += writing.as_secs_f64();
    }

    /// Whether requests may hold images or sounds. A speech model's encoder of
    /// sounds is for the voices it clones.
    pub(super) fn reads(&self, kind: MediaKind) -> bool {
        let encoders = self.encoders.as_ref();
        encoders.is_some_and(|encoders| encoders.reads(kind))
    }

    /// Whether answers come in speech.
    fn speaks(&self) -> bool {
        self.speaking.is_some() || self.listening.is_some()
    }

    /// What requests may hold and what answers do, for the list of models:
    /// llama.cpp's `architecture`.
    pub fn modalities(&self) -> Json {
        let names = |list: Vec<(bool, &str)>| {
            let have = list.into_iter().filter(|(has, _)| *has);
            Json::Array(have.map(|(_, name)| Json::string(name)).collect())
        };
        // Models of embeddings count as text there.
        let writes = !self.model.is_decision() && !self.model.is_speech();
        let output = vec![
            (writes, "text"),
            (self.decider.is_some(), "decisions"),
            (self.listening.is_some(), "text"),
            (self.speaks(), "audio"),
        ];
        let hears = self.reads(MediaKind::Sound) || self.listening.is_some();
        let input = vec![
            (self.listening.is_none() && !self.only_writes_down(), "text"),
            (self.reads(MediaKind::Image), "image"),
            (hears, "audio"),
        ];
        Json::object([
            ("input_modalities", names(input)),
            ("output_modalities", names(output)),
        ])
    }

    /// How large the model is and what it was trained for, for the same list: llama.cpp's
    /// `meta`.
    pub fn measures(&self) -> Json {
        let config = self.model.config();
        let number = |count: usize| Json::Number(count as f64);
        let context = self
            .pool
            .as_ref()
            .map(|pool| ("n_ctx", number(pool.n_ctx())));
        let tensors = self.model.gguf().tensors().iter();
        let measures = [
            ("n_vocab", number(config.n_vocab)),
            ("n_ctx_train", number(config.n_ctx_train)),
            ("n_embd", number(config.n_embd)),
            ("n_params", Json::Number(self.model.n_params() as f64)),
            ("size", number(tensors.map(|tensor| tensor.size).sum())),
            ("ftype", Json::string(packing(self.model.gguf()))),
        ];
        Json::object(measures.into_iter().chain(context))
    }

    /// What `/metrics` says of this model, as Prometheus reads it.
    pub fn metrics(&self, out: &mut String) {
        let totals = self
            .totals
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let model = self.model_id.replace('"', "");
        for (name, value) in [
            ("requests", totals.requests),
            ("prompt_tokens", totals.prompt_tokens),
            ("prompt_seconds", totals.prompt_seconds),
            ("generated_tokens", totals.tokens),
            ("generated_seconds", totals.seconds),
        ] {
            let line = format!("smallm_{name}_total{{model=\"{model}\"}} {value}\n");
            out.push_str(&line);
        }
    }

    /// Handles both completion endpoints.
    fn generate(
        &self,
        request: &Request,
        out: &mut impl Client,
        kind: Kind,
    ) -> std::io::Result<()> {
        let read = parse_body(request)
            .and_then(|body| self.jobs(&body, kind, self.seed_for(request)))
            .and_then(|mut jobs| {
                let one = jobs.len() == 1 && jobs[0].count == 1;
                for job in &mut jobs {
                    // A stream sends calls of tools while they are written.
                    job.live_calls = job.stream;
                    if let Some(of_job) = &request.job {
                        job.options.exact = true;
                        job.options.kept = of_job.context.clone().filter(|_| one);
                    }
                }
                self.prepare_each(jobs)
            });
        let (pool, asked) = match read {
            Ok(read) => read,
            Err(message) => return send_error(out, 400, &message),
        };
        let job = &asked[0].job;
        let encodes = self.model.decoder_start().is_some();
        if job.echo && job.options.probabilities.is_some() && encodes {
            let message = "the probabilities of a prompt that an encoder reads";
            return send_error(out, 400, &smallm::Error::unsupported(message).to_string());
        }

        let prefix = match kind {
            Kind::Chat => "chatcmpl",
            Kind::Text => "cmpl",
        };
        let id = format!("{prefix}-{}", self.unique_id());
        let envelope = Envelope {
            id: &id,
            created: unix_time(),
            model: &self.model_id,
            kind,
            tokenizer: self.model.tokenizer(),
            drawn: job.options.drawn,
            job: request.job.as_deref(),
        };
        if job.stream {
            http::start_events(out)?;
        }

        // The answers to all prompts, those to the first one first.
        let writer = Mutex::new(&mut *out);
        let done = together(&asked, pool.len(), |number, asked| {
            let first = number * asked.job.count;
            self.answers(pool, asked, first, &envelope, &writer)
        });
        let mut answers = Vec::new();
        for result in done.into_iter().flatten() {
            match result {
                Ok(answer) => answers.push(answer),
                Err(error) if job.stream => {
                    return http::send_event(out, &error_json(&error.to_string()).to_text());
                }
                Err(error) => return send_error(out, 500, &error.to_string()),
            }
        }
        if !job.stream {
            return send_json(out, 200, &envelope.complete(&answers, job.count));
        }
        if job.include_usage {
            let stats: Vec<&Stats> = answers.iter().map(|(_, stats)| stats).collect();
            http::send_event(out, &envelope.usage_chunk(&stats, job.count).to_text())?;
        }
        http::send_event(out, "[DONE]")
    }

    /// The answers to one prompt, as many as its job says. They count from
    /// `first` in the response.
    fn answers(
        &self,
        pool: &Pool,
        asked: &Asked,
        first: usize,
        envelope: &Envelope<'_>,
        out: &Mutex<&mut impl Client>,
    ) -> Vec<smallm::Result<(Answer, Stats)>> {
        let Asked { job, tokens } = asked;
        let mut session = asked.context(pool);

        // The prompt comes back first when the request asks for it, and its
        // tokens with how likely each one was.
        let mut begun = Answer::default();
        if job.echo {
            begun.text = match &job.input {
                Input::Text(prompt) => prompt.clone(),
                _ => self.model.tokenizer().decode(tokens, false),
            };
        }
        if job.options.probabilities.is_some() {
            begun.tokens = Some(Vec::new());
        }
        if let (true, Some(top)) = (job.echo, job.options.probabilities) {
            match score_prompt(&mut session, tokens, top) {
                Ok(scored) => begun.tokens = Some(scored),
                Err(error) => return vec![Err(error)],
            }
        }
        if job.stream {
            if let Err(error) = begin(job, first, &begun, envelope, out) {
                return vec![Err(error.into())];
            }
        }
        self.answer_each(pool, session, asked, |session, index| {
            self.answer(session, asked, first + index, &begun, envelope, out)
        })
    }

    /// Has `answer` answer a prompt as many times as its job says, in
    /// `session`, which a context of `pool` was chosen for, and in others that
    /// are free. The answers come in order.
    pub(super) fn answer_each<T: Send>(
        &self,
        pool: &Pool,
        mut session: Taken<'_>,
        asked: &Asked,
        answer: impl Fn(&mut Taken<'_>, usize) -> smallm::Result<T> + Sync,
    ) -> Vec<smallm::Result<T>> {
        // Answers beyond the first go on from what it has read of the
        // prompt, in contexts that are free, and at the same time. Those
        // to a prompt with images follow each other in one context, which
        // reads the images once.
        let Asked { job, tokens } = asked;
        let count = if job.media.is_some() { 1 } else { job.count };
        let others = match others(pool, &mut session, tokens, count) {
            Ok(others) => others,
            Err(error) => return vec![Err(error)],
        };
        let (next, done) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
        let work = |session: &mut Taken<'_>| loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            if index >= job.count {
                break;
            }
            let result = answer(session, index);
            done.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push((index, result));
        };
        let (work, helper) = (&work, &WATCH.helper());
        std::thread::scope(|scope| {
            let others: Vec<_> = others
                .into_iter()
                .map(|mut other| {
                    scope.spawn(move || {
                        let _helps = helper.begin();
                        other.hand_over();
                        work(&mut other);
                    })
                })
                .collect();
            work(&mut session);
            let _waits = pulse::wait();
            for other in others {
                if let Err(panic) = other.join() {
                    std::panic::resume_unwind(panic);
                }
            }
        });
        drop(session);
        let mut done = done
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        done.sort_by_key(|(index, _)| *index);
        done.into_iter().map(|(_, result)| result).collect()
    }

    /// Writes answer `index` to a request, or collects it. `begun` is what
    /// each one starts with.
    fn answer(
        &self,
        session: &mut Session,
        asked: &Asked,
        index: usize,
        begun: &Answer,
        envelope: &Envelope<'_>,
        out: &Mutex<&mut impl Client>,
    ) -> smallm::Result<(Answer, Stats)> {
        let Asked { job, tokens } = asked;
        let out = || pulse::lock(out);
        let mut options = asked.options(index % job.count);
        options.record = envelope.job.map(|job| job.record(index));
        let mut answer = begun.clone();
        let mut sent = answer.text.chars().count();
        let mut sent_calls = SentCalls::default();
        let stats = run(session, tokens, job, &options, |piece| {
            if job.stream {
                let calls = [piece.begun, piece.calls].concat();
                let chunk = if piece.reasoning {
                    envelope.reasoning_chunk(index, piece.text)
                } else if !calls.is_empty() {
                    match &sent_calls.news(job.allowed_calls(&calls))[..] {
                        [] => return !out().gone(),
                        news => envelope.calls_chunk(index, news),
                    }
                } else {
                    let scored: Vec<Scored> = piece.tokens.iter().map(Scored::from).collect();
                    let logprobs = job.options.probabilities;
                    let logprobs = logprobs.map(|_| envelope.logprobs(&scored, sent));
                    sent += piece.text.chars().count();
                    envelope.chunk(index, None, Some(piece.text), logprobs, None)
                };
                return http::send_event(&mut **out(), &chunk.to_text()).is_ok();
            }
            match piece.reasoning {
                true => answer.reasoning.push_str(piece.text),
                false => answer.text.push_str(piece.text),
            }
            let calls = job.allowed_calls(piece.calls);
            answer.calls.extend_from_slice(calls);
            if let Some(tokens) = &mut answer.tokens {
                tokens.extend(piece.tokens.iter().map(Scored::from));
            }
            !out().gone()
        })?;
        self.log(envelope.job.map_or(envelope.id, |job| &job.label), &stats);
        if job.stream {
            let finish = Some(finish_reason(stats.finish));
            let mut last = envelope.chunk(index, None, None, None, finish);
            if let Json::Object(members) = &mut last {
                members.push(("timings".to_string(), timings(&stats)));
            }
            http::send_event(&mut **out(), &last.to_text())?;
        }
        Ok((answer, stats))
    }
}

/// One prompt of a request, and its tokens.
pub(super) struct Asked {
    pub job: Job,
    pub tokens: Vec<u32>,
}

/// Waits for a context to answer `job` in, whose prompt is `tokens`: the one
/// that the request names, or the one that holds most of the prompt.
pub(super) fn context<'p>(pool: &'p Pool, job: &Job, tokens: &[u32]) -> Taken<'p> {
    // Those that the model does not have were refused when the request came.
    let scales = job.scales(pool.model()).unwrap_or_default();
    let scales = scales.as_ref();
    let named = job.slot.and_then(|slot| pool.take_slot(slot, scales));
    named.unwrap_or_else(|| match job.options.fresh {
        // What others have read may stay when all of this is read anyway.
        true => pool.take(&[], scales),
        false => pool.take(tokens, scales),
    })
}

impl Asked {
    /// Waits for a context to answer in.
    pub fn context<'p>(&self, pool: &'p Pool) -> Taken<'p> {
        context(pool, &self.job, &self.tokens)
    }

    /// The options of answer `index` to the prompt, which has a seed of its
    /// own.
    pub fn options(&self, index: usize) -> Options {
        let mut options = self.job.options.clone();
        options.sampler.seed = options.sampler.seed.wrapping_add(index as u64);
        options
    }
}

/// What `work` makes of each of `items`, in their order. Up to `at_once` are
/// worked on at the same time.
pub(super) fn together<T: Sync, R: Send>(
    items: &[T],
    at_once: usize,
    work: impl Fn(usize, &T) -> R + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let turns = || {
        let mut done = Vec::new();
        loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            match items.get(index) {
                Some(item) => done.push((index, work(index, item))),
                None => break done,
            }
        }
    };
    let (turns, helper) = (&turns, WATCH.helper());
    let mut done = std::thread::scope(|scope| {
        let others: Vec<_> = (1..items.len().min(at_once))
            .map(|_| {
                scope.spawn(|| {
                    let _helps = helper.begin();
                    turns()
                })
            })
            .collect();
        let mut done = turns();
        let _waits = pulse::wait();
        for other in others {
            match other.join() {
                Ok(more) => done.extend(more),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        done
    });
    done.sort_by_key(|(index, _)| *index);
    done.into_iter().map(|(_, made)| made).collect()
}

/// Begins the stream of the answers to a prompt, which count from `first`:
/// with the role of who answers a chat, and with the prompt itself when the
/// request asks for it.
fn begin(
    job: &Job,
    first: usize,
    begun: &Answer,
    envelope: &Envelope<'_>,
    out: &Mutex<&mut impl Client>,
) -> std::io::Result<()> {
    let mut out = pulse::lock(out);
    for index in first..first + job.count {
        if job.is_chat() {
            let role = envelope.chunk(index, Some("assistant"), Some(""), None, None);
            http::send_event(&mut **out, &role.to_text())?;
        }
        if job.echo {
            let logprobs = begun.tokens.as_ref();
            let logprobs = logprobs.map(|tokens| envelope.logprobs(tokens, 0));
            let echo = envelope.chunk(index, None, Some(&begun.text), logprobs, None);
            http::send_event(&mut **out, &echo.to_text())?;
        }
    }
    Ok(())
}

/// Contexts for more answers to one request than one, as far as there are
/// free ones. They go on from what `session` reads of the prompt: all but its
/// last token, which every answer evaluates anew.
fn others<'p>(
    pool: &'p Pool,
    session: &mut Session,
    tokens: &[u32],
    count: usize,
) -> smallm::Result<Vec<Taken<'p>>> {
    let mut others = Vec::new();
    let encodes = session.model().decoder_start().is_some();
    if count > 1 && !encodes {
        let adapters = session.model().adapters();
        let applied = adapters.over(tokens, session.adapters());
        let last = tokens.len() - 1;
        let held = session.held(tokens, &applied).min(last);
        session.truncate(held);
        session.adapt(applied);
        session.start_prompt();
        session.eval(&tokens[held..last])?;
        let start = session.start();
        while others.len() + 1 < count {
            let Some(mut other) = pool.take_free(session.adapters()) else {
                break;
            };
            if let Some(start) = &start {
                other.go_on_from(start, start.tokens().len());
            }
            others.push(other);
        }
    }
    Ok(others)
}

/// The time in seconds since 1970, as OpenAI's APIs give it.
pub(super) fn unix_time() -> u64 {
    let time = SystemTime::now().duration_since(UNIX_EPOCH);
    time.map_or(0, |time| time.as_secs())
}

/// The body of a request as JSON.
pub(super) fn parse_body(request: &Request) -> Result<Json, String> {
    std::str::from_utf8(&request.body)
        .map_err(|_| "the body is not UTF-8".to_string())
        .and_then(Json::parse)
}

/// Generates for a request.
pub(super) fn run(
    session: &mut Session,
    tokens: &[u32],
    job: &Job,
    options: &Options,
    on_piece: impl FnMut(Piece<'_>) -> bool,
) -> smallm::Result<Stats> {
    match &job.media {
        Some(prompt) => generate::run_prompt_with(session, prompt, options, on_piece),
        None => generate::run_tokens_with(session, tokens, options, on_piece),
    }
}

/// Reads a prompt, and finds how likely each of its tokens was after the
/// ones before it, with the `top` most likely ones in its place.
fn score_prompt(session: &mut Session, tokens: &[u32], top: usize) -> smallm::Result<Vec<Scored>> {
    if session.model().decoder_start().is_some() {
        return Err(smallm::Error::unsupported(
            "the probabilities of a prompt that an encoder reads",
        ));
    }
    let mut scored = vec![Scored {
        token: tokens[0],
        choice: None,
    }];
    session.clear();
    let adapters = session.model().adapters();
    session.adapt(adapters.over(tokens, session.adapters()));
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

pub(super) fn send_json(out: &mut impl Client, status: u16, body: &Json) -> std::io::Result<()> {
    http::respond(out, status, "application/json", body.to_text().as_bytes())
}

pub(super) fn send_error(out: &mut impl Client, status: u16, message: &str) -> std::io::Result<()> {
    send_json(out, status, &error_json(message))
}

#[cfg(test)]
mod tests {
    //! These run real models from the folder in `SMALLM_TEST_MODELS`, and are
    //! skipped without them.

    use smallm::{Session, SessionConfig};

    use super::super::testing::{ask, server, small_model, test_model};
    use super::*;

    #[test]
    fn a_conversation_begins_as_the_modelfile_says() {
        let name = format!("smallm-begins-{}.gguf", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, small_model()).unwrap();
        let mut server = server(&path, 64);
        let made = "FROM a\nSYSTEM Be brief.\nMESSAGE user Hi\nMESSAGE assistant Ho\n\
                    PARAMETER stop X\nPARAMETER stop Y";
        server.made = Some(Modelfile::parse(made).unwrap());
        let begins = |body: &str| {
            let body = Json::parse(body).unwrap();
            let job = server.job(&body, Kind::Chat, None).unwrap();
            let Input::Chat(messages) = job.input else {
                panic!("a chat was read");
            };
            let said = |message: &Message| format!("{}: {}", message.role.name(), message.content);
            let messages: Vec<String> = messages.iter().map(said).collect();
            (messages.join(" | "), job.options.stop.join(" "))
        };
        let question = r#"{"role": "user", "content": "So?"}"#;
        assert_eq!(
            begins(&format!("{{\"messages\": [{question}]}}")),
            (
                "system: Be brief. | user: Hi | assistant: Ho | user: So?".to_string(),
                "X Y".to_string()
            )
        );
        // What the request says itself goes first.
        let own = r#"{"role": "system", "content": "Talk."}"#;
        assert_eq!(
            begins(&format!(
                "{{\"stop\": \"Z\", \"messages\": [{own}, {question}]}}"
            )),
            (
                "system: Talk. | user: Hi | assistant: Ho | user: So?".to_string(),
                "Z".to_string()
            )
        );
        std::fs::remove_file(&path).unwrap();
    }

    /// The calls in a chat's answer, each with its name and arguments, and
    /// whether the answer ended with them.
    fn calls(server: &Server, body: &str) -> (Vec<(String, String)>, bool) {
        let (status, _, answer) = ask(
            server,
            "/v1/chat/completions",
            "application/json",
            body.as_bytes(),
        );
        let answer = String::from_utf8(answer).unwrap();
        assert_eq!(status, 200, "{answer}");
        // A stream sends the name of a call first, and then its arguments in
        // pieces.
        let lines = answer
            .lines()
            .filter_map(|line| line.strip_prefix("data: "));
        let mut parts: Vec<Json> = lines.filter_map(|line| Json::parse(line).ok()).collect();
        if parts.is_empty() {
            parts.push(Json::parse(&answer).unwrap());
        }
        let mut calls: Vec<(String, String)> = Vec::new();
        let mut ended = false;
        for part in &parts {
            let Some([choice, ..]) = part.get("choices").and_then(Json::as_array) else {
                continue;
            };
            let reason = choice.get("finish_reason").and_then(Json::as_str);
            ended |= reason == Some("tool_calls");
            let message = choice.get("message").or(choice.get("delta"));
            let news = message.and_then(|message| message.get("tool_calls"));
            for (at, call) in news
                .and_then(Json::as_array)
                .unwrap_or_default()
                .iter()
                .enumerate()
            {
                let index = call.get("index").and_then(Json::as_usize).unwrap_or(at);
                calls.resize(calls.len().max(index + 1), Default::default());
                let function = call.get("function").unwrap();
                let text = |key: &str| function.get(key).and_then(Json::as_str).unwrap_or("");
                calls[index].0.push_str(text("name"));
                calls[index].1.push_str(text("arguments"));
            }
        }
        (calls, ended)
    }

    /// Granite Switch writes text and makes decisions, in contexts of their
    /// own. What a question leaves behind does not change an answer.
    #[test]
    fn one_model_writes_and_decides() {
        let file = "decide/tiny-granite-switch-4.1-8b-for-testing-Q4_0.gguf";
        let Some(path) = test_model(file) else {
            return;
        };
        let model = Arc::new(Model::load(path).unwrap());
        let config = SessionConfig {
            n_ctx: 512,
            threads: 2,
            ..Default::default()
        };
        let session = Session::new(model.clone(), config).unwrap();
        let decider = Decider::over(session.sibling()).unwrap();
        let template = model.chat_format();
        let mut server = Server::new(model, Pool::new(session, 1, false), template);
        let say = r#"{"messages": [{"role": "user", "content": "Hi"}], "temperature": 0,
            "max_tokens": 8, "cache_prompt": true}"#;
        let question = r#"{"state": "It rains.", "questions": {"wet": {"type": "noul",
            "instructions": "Is the street wet?"}}}"#;
        let post = |server: &Server, path: &str, body: &str| {
            let (status, _, answer) = ask(server, path, "application/json", body.as_bytes());
            (
                status,
                Json::parse(&String::from_utf8(answer).unwrap()).unwrap(),
            )
        };
        let text = |server: &Server| {
            let (status, answer) = post(server, "/v1/chat/completions", say);
            assert_eq!(status, 200, "{answer:?}");
            let choices = answer.get("choices").and_then(Json::as_array).unwrap();
            choices[0].get("message").unwrap().clone()
        };
        let before = text(&server);
        assert_eq!(post(&server, "/v1/systemone", question).0, 501);
        server.set_decider(decider);
        let sure = |server: &Server| {
            let (status, answer) = post(server, "/v1/systemone", question);
            assert_eq!(status, 200, "{answer:?}");
            let answer = answer.get("answers").and_then(|all| all.get("wet"));
            answer.unwrap().get("noul").and_then(Json::as_f64).unwrap()
        };
        let first = sure(&server);
        assert!(first > 0.0 && first < 1.0, "{first}");
        assert_eq!(text(&server), before);
        assert_eq!(sure(&server), first);
        let does = server.modalities();
        let output = does.get("output_modalities").unwrap().to_text();
        assert_eq!(output, r#"["text","decisions"]"#);
    }

    /// Whatever notation a model has, its calls are of the tools there are, with
    /// what those take.
    #[test]
    fn calls_fit_their_tools_in_every_notation() {
        let tools = r#"[
            {"type": "function", "function": {"name": "run", "description": "Runs a command",
             "parameters": {"type": "object", "properties": {
                "command": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "seconds": {"type": "integer", "minimum": 1, "maximum": 60}},
                "required": ["command", "seconds"]}}},
            {"type": "function", "function": {"name": "run_later", "description": "Runs a command at a time",
             "parameters": {"type": "object", "properties": {"command": {"type": "string"},
                "at": {"enum": ["noon", "midnight"]}}, "required": ["at", "command"]}}}]"#;
        // Calls in JSON, between tags, as Python writes them, and Gemma's own.
        for file in [
            "Qwen3-0.6B-Q4_K_M.gguf",
            "Qwen3.5-0.8B-Q4_K_M.gguf",
            "LFM2.5-350M-Q4_K_M.gguf",
            "gemma-4-E2B-it-Q4_0.gguf",
        ] {
            let Some(model) = test_model(file) else {
                continue;
            };
            let server = server(&model, 2048);
            let ask = |choice: &str, more: &str| {
                let body = format!(
                    r#"{{"messages": [{{"role": "user", "content": "Run the command ls -la now. Stop it after 10 seconds."}}],
                        "tools": {tools}, "tool_choice": {choice}, "temperature": 0,
                        "cache_prompt": false, "max_tokens": 400,
                        "chat_template_kwargs": {{"enable_thinking": false}}{more}}}"#
                );
                calls(&server, &body)
            };
            let named =
                |name: &str| format!(r#"{{"type": "function", "function": {{"name": "{name}"}}}}"#);
            for (choice, name) in [
                ("\"required\"".to_string(), None),
                (named("run"), Some("run")),
                (named("run_later"), Some("run_later")),
            ] {
                let one = r#", "parallel_tool_calls": false"#;
                let (whole, ended) = ask(&choice, one);
                assert!(ended && whole.len() == 1, "{file}: {whole:?}");
                let (called, arguments) = &whole[0];
                assert!(name.is_none_or(|name| called == name), "{file}: {whole:?}");
                let arguments = Json::parse(arguments).unwrap();
                let command = arguments.get("command").unwrap();
                if called == "run" {
                    let words = command.as_array().unwrap();
                    assert!(!words.is_empty(), "{file}: {whole:?}");
                    assert!(
                        words.iter().all(|word| word.as_str().is_some()),
                        "{file}: {whole:?}"
                    );
                    let seconds = arguments.get("seconds").and_then(Json::as_f64).unwrap();
                    assert!((1.0..=60.0).contains(&seconds) && seconds.fract() == 0.0);
                } else {
                    assert_eq!(called, "run_later", "{file}");
                    let at = arguments.get("at").and_then(Json::as_str).unwrap();
                    assert!(command.as_str().is_some() && ["noon", "midnight"].contains(&at));
                }
                // The same in pieces.
                let streamed = ask(&choice, &format!(r#"{one}, "stream": true"#));
                assert_eq!(streamed, (whole, true), "{file}");
            }
        }
    }
}
