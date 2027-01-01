//! Requests as JSON, in the form of OpenAI's API with llama.cpp's additions.
//!
//! The server reads them, and so do the C API and what is built on it. One
//! request says what to answer and how: messages or a prompt, sampling
//! settings, a grammar or a schema, tools, and whether to think.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::audio::wav::{self, Encoding, Sound};
use crate::chat::{self, Format, Message, Role, Thinking, ToolCall};
use crate::error::{Error, Result as EngineResult};
use crate::generate::{self, Options, Overflow, ToolUse, Trigger};
use crate::grammar::Grammar;
use crate::json::Json;
use crate::media::{self, Attachment, File, Kind as MediaKind};
use crate::model::{Adapters, Prompt, Scales};
use crate::sampler::Step;
use crate::tokenizer::{Gap, Tokenizer};
use crate::{Model, SamplerConfig};

/// What stands for media in the text of a message, where an `input_audio`
/// or `image_url` part was, until its rows are made. It is llama.cpp's
/// marker of media, and the command line's too.
pub const MEDIA_MARK: &str = "<__media__>";

/// The largest image a request may hold, decoded: 64 MiB.
const MAX_IMAGE: usize = 64 << 20;

/// Reads a request's `logit_bias`: OpenAI's object of token ids and
/// biases, or llama.cpp's list of `[token, bias]` pairs, where `false`
/// bans the token.
fn logit_bias(value: &Json) -> Result<Vec<(u32, f32)>, String> {
    let bias = |value: &Json| match value {
        Json::Bool(false) => Some(f32::NEG_INFINITY),
        other => other.as_f64().map(|value| value as f32),
    };
    let bad = || "'logit_bias' must map token ids to numbers".to_string();
    match value {
        Json::Object(members) => members
            .iter()
            .map(|(token, value)| {
                Ok((
                    token.parse().map_err(|_| bad())?,
                    bias(value).ok_or_else(bad)?,
                ))
            })
            .collect(),
        Json::Array(pairs) => pairs
            .iter()
            .map(|pair| match pair.as_array() {
                Some([token, value]) => Ok((
                    token
                        .as_usize()
                        .and_then(|t| u32::try_from(t).ok())
                        .ok_or_else(bad)?,
                    bias(value).ok_or_else(bad)?,
                )),
                _ => Err(bad()),
            })
            .collect(),
        _ => Err(bad()),
    }
}

/// Reads a list of LoRA adapters, each an object with its number as `id` and
/// how much of it is added as `scale`, as llama.cpp's server takes them.
pub fn lora(list: &Json) -> Result<Vec<(usize, f32)>, String> {
    let entry = |entry: &Json| {
        let id = entry.get("id")?.as_usize()?;
        let scale = entry.get("scale")?.as_f64()? as f32;
        scale.is_finite().then_some((id, scale))
    };
    let entries = list.as_array().map(|list| list.iter().map(entry).collect());
    entries.flatten().ok_or_else(|| {
        "adapters are given as a list of objects with an 'id' and a 'scale'".to_string()
    })
}

/// The scales of all of a model's adapters where `chosen` has those of some.
/// The others are left out.
pub fn scales(adapters: &Adapters, chosen: &[(usize, f32)]) -> Result<Scales, String> {
    let count = adapters.list().len();
    let mut scales = vec![0.0; count];
    for &(id, scale) in chosen {
        *scales.get_mut(id).ok_or_else(|| match count {
            0 => "this model has no LoRA adapters".to_string(),
            _ => format!(
                "there is no LoRA adapter {id}: they are numbered from 0, and there are {count}"
            ),
        })? = scale;
    }
    Ok(scales.into())
}

/// The most answers a request may ask for.
const MAX_ANSWERS: usize = 64;

/// The most tokens whose probabilities a request may ask for at each place.
const MAX_PROBABILITIES: usize = 1000;

/// What a request asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The answer to a conversation.
    Chat,
    /// What comes after a text.
    Text,
}

/// What to generate from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    Chat(Vec<Message>),
    Text(String),
    /// Texts and tokens, one after the other.
    Mixed(Vec<Part>),
    /// A gap in code to fill.
    Gap(Gap),
}

/// A part of a prompt that is not one text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    Text(String),
    Token(u32),
}

/// Reads the texts that a request has under `name`, each a text or a list of
/// tokens and texts.
pub fn inputs(body: &Json, name: &str) -> Result<Vec<Input>, String> {
    let read = gathered(body, name)?;
    if read.iter().any(|(_, files)| !files.is_empty()) {
        return Err(format!("'{name}' cannot hold media here"));
    }
    Ok(read.into_iter().map(|(input, _)| input).collect())
}

/// The tokens of a prompt in parts. A text at its start begins as texts do,
/// with the model's first token.
pub fn mixed_tokens(tokenizer: &Tokenizer, parts: &[Part]) -> EngineResult<Vec<u32>> {
    let mut tokens = Vec::new();
    for (index, part) in parts.iter().enumerate() {
        match part {
            Part::Text(text) => tokens.extend(tokenizer.encode(text, index == 0, true)),
            Part::Token(token) if (*token as usize) < tokenizer.n_tokens() => tokens.push(*token),
            Part::Token(token) => {
                let message = format!("the prompt has token {token}, which the model does not");
                return Err(Error::invalid(message));
            }
        }
    }
    Ok(tokens)
}

/// A parsed completion request.
#[derive(Debug)]
pub struct Job {
    pub input: Input,
    /// The tokens of a conversation that the request goes on with. They end with an answer,
    /// and the messages or the text of the request come after them.
    pub before: Vec<u32>,
    pub options: Options,
    /// How many answers to give. Each has a seed of its own.
    pub count: usize,
    /// Send the prompt back before the answer, as plain completions can ask.
    pub echo: bool,
    /// Whether to go on when the model ends its answer, up to the limit. `None` leaves it
    /// to the server.
    pub ignore_end: Option<bool>,
    /// Whether the answer is the same every time, whatever was read and answered before it.
    /// `None` leaves it to the server.
    pub repeatable: Option<bool>,
    /// The context to use, out of those that a server keeps.
    pub slot: Option<usize>,
    /// How much of some of the model's LoRA adapters is added, over the
    /// server's choice: their numbers and scales. Empty for that choice.
    pub lora: Vec<(usize, f32)>,
    /// Tokens at the start of the prompt to keep when the context is full,
    /// over the server's choice.
    pub keep: Option<usize>,
    /// What to do when the context is full, over the server's choice.
    pub overflow: Option<Overflow>,
    /// Leave nothing of the prompt out, and refuse one that is too long for the context.
    pub whole: bool,
    /// The request's choice about thinking, over the server's.
    pub thinking: Option<Thinking>,
    /// Variables for the model's own chat template.
    pub variables: Vec<(String, Json)>,
    /// The tools the model may call, and whether it has to.
    pub tools: Arc<Vec<Json>>,
    pub tool_choice: ToolChoice,
    /// Whether an answer may hold several calls.
    pub parallel_calls: bool,
    /// Report calls while they are written, for a stream that sends them so.
    /// See [`Piece::begun`](generate::Piece::begun).
    pub live_calls: bool,
    pub stream: bool,
    /// Send token counts as a last event of a stream.
    pub include_usage: bool,
    /// The images and sounds that the messages hold, in order. A
    /// [`MEDIA_MARK`] stands for each in the text.
    pub files: Vec<File>,
    /// The prompt with their rows in it, once they are made.
    pub media: Option<Prompt>,
}

impl Job {
    /// The scales of all of the model's LoRA adapters that the request asks
    /// for, if it does.
    pub fn scales(&self, model: &Model) -> Result<Option<Scales>, String> {
        match &self.lora[..] {
            [] => Ok(None),
            chosen => scales(model.adapters(), chosen).map(Some),
        }
    }

    /// Whether the request is for the answer to a conversation.
    pub fn is_chat(&self) -> bool {
        matches!(self.input, Input::Chat(_))
    }

    /// The calls of an answer that the request allows: one where it wants no
    /// more, and those up to another tool where it names one.
    pub fn allowed_calls<'c>(&self, calls: &'c [ToolCall]) -> &'c [ToolCall] {
        let most = if self.parallel_calls { calls.len() } else { 1 };
        let other = calls.iter().position(|call| match &self.tool_choice {
            ToolChoice::Named(name) => call.name != *name,
            _ => false,
        });
        &calls[..other.unwrap_or(calls.len()).min(most)]
    }

    /// The chat format for the request: `format` with the request's choices.
    /// The tools become part of the job's options.
    pub fn format(&mut self, mut format: Format) -> Format {
        if let Some(thinking) = self.thinking {
            format.thinking = thinking;
        }
        format.variables.extend(self.variables.iter().cloned());
        self.options.marks = format.marks();
        if !self.tools.is_empty() && self.tool_choice != ToolChoice::None {
            format.tools = Arc::clone(&self.tools);
            let syntax = format.tool_syntax();
            // A model that has to call a tool finds its call begun.
            let mut tools = Arc::clone(&self.tools);
            let begun = match &self.tool_choice {
                ToolChoice::Required => syntax.prefill(None),
                ToolChoice::Named(name) => {
                    // The only one it may call, though it sees the others.
                    let named = tools.iter().filter(|tool| name_of(tool) == Some(name));
                    tools = Arc::new(named.cloned().collect());
                    syntax.prefill(Some(name))
                }
                ToolChoice::Auto | ToolChoice::None => String::new(),
            };
            self.options.tools = Some(Arc::new(ToolUse {
                syntax,
                tools,
                begun,
                live: self.live_calls,
                one: !self.parallel_calls,
            }));
        }
        format
    }

    /// The prompt of the request as tokens, for a context of `n_ctx` of
    /// them. A chat takes the model's `format`, and what does not fit is
    /// left out as `overflow` says. `keep` is how much of the start stays
    /// when the context is full, which is a chat's opening otherwise.
    pub fn prompt(
        &mut self,
        model: &Model,
        format: Option<&Format>,
        n_ctx: usize,
        overflow: Overflow,
        keep: Option<usize>,
    ) -> EngineResult<Vec<u32>> {
        let tokenizer = model.tokenizer();
        let keep = self.keep.or(keep);
        self.options.overflow = self.overflow.unwrap_or(overflow);
        self.options.keep = keep;
        self.name_tokens(model)?;
        if let Some(file) = self.files.first() {
            return Err(Error::unsupported(match file.kind() {
                MediaKind::Sound => "sounds here: they need the encoders of a model that hears",
                MediaKind::Image => "images here: they need the encoders of a model that sees",
            }));
        }
        let goes_on = !self.before.is_empty();
        match &self.input {
            Input::Text(prompt) if goes_on => {
                self.knows_before(tokenizer)?;
                let text = tokenizer.encode(prompt, false, true);
                return Ok([&self.before[..], &text].concat());
            }
            Input::Mixed(_) | Input::Gap(_) if goes_on => {
                return Err(Error::unsupported("a conversation around a gap"));
            }
            Input::Text(prompt) => return Ok(tokenizer.encode(prompt, true, true)),
            Input::Mixed(parts) => return mixed_tokens(tokenizer, parts),
            Input::Gap(gap) => return gap.prompt(tokenizer, n_ctx),
            Input::Chat(_) => {}
        }
        let (prompt, _) =
            self.chat_prompt(model, format, n_ctx, generate::room_for_answer(n_ctx), &[])?;
        Ok(prompt.tokens().to_vec())
    }

    /// Finds the tokens that the grammar names, before anything is generated,
    /// so that a request with others is refused.
    fn name_tokens(&mut self, model: &Model) -> EngineResult<()> {
        if let Some(grammar) = &mut self.options.grammar {
            *grammar = model.with_tokens(grammar)?;
        }
        Ok(())
    }

    /// Like [`prompt`](Self::prompt), for a chat or a text that holds the
    /// sounds and images of `attachments`, one for each [`MEDIA_MARK`], in
    /// order. What has no mark in a text goes before it.
    pub fn prompt_with(
        &mut self,
        model: &Model,
        format: Option<&Format>,
        n_ctx: usize,
        overflow: Overflow,
        keep: Option<usize>,
        attachments: &[Attachment],
    ) -> EngineResult<Prompt> {
        let keep = self.keep.or(keep);
        self.options.overflow = self.overflow.unwrap_or(overflow);
        self.options.keep = keep;
        self.name_tokens(model)?;
        self.place(attachments)?;
        if let Input::Text(text) = &self.input {
            return Ok(generate::text_prompt(model.tokenizer(), text, attachments));
        }
        let prompt = self.chat_prompt(
            model,
            format,
            n_ctx,
            generate::room_for_answer(n_ctx),
            attachments,
        );
        prompt.map(|(prompt, _)| prompt)
    }

    /// Makes places for `count` images and sounds that come beside the request.
    /// The texts of a chat may say where they go with a [`MEDIA_MARK`] each. Those
    /// without a place go before what the user said last.
    pub fn make_places(&mut self, count: usize) {
        // What has no mark in a text goes before it already.
        let Input::Chat(messages) = &mut self.input else {
            return;
        };
        let places = messages
            .iter()
            .map(|m| m.content.matches(MEDIA_MARK).count());
        let missing = count.saturating_sub(places.sum());
        let last = messages.iter_mut().rev().find(|m| m.role == Role::User);
        if let Some(message) = last.filter(|_| missing > 0) {
            message.content.insert_str(0, &MEDIA_MARK.repeat(missing));
        }
    }

    /// Puts the marker of each of `attachments` where a [`MEDIA_MARK`] is, in
    /// order.
    pub fn place(&mut self, attachments: &[Attachment]) -> EngineResult<()> {
        let mut markers = attachments.iter().map(Attachment::marker);
        let mut place = |text: &mut String| -> EngineResult<()> {
            while let Some(at) = text.find(MEDIA_MARK) {
                let marker = markers.next();
                let marker =
                    marker.ok_or_else(|| Error::invalid("too little media for its places"));
                text.replace_range(at..at + MEDIA_MARK.len(), marker?);
            }
            Ok(())
        };
        match &mut self.input {
            Input::Chat(messages) => {
                for message in messages.iter_mut() {
                    place(&mut message.content)?;
                }
                if markers.next().is_some() {
                    return Err(Error::invalid("more media than places for it"));
                }
            }
            // What has no mark in a text goes before it.
            Input::Text(text) => place(text)?,
            Input::Mixed(_) | Input::Gap(_) => {
                return Err(Error::unsupported("media among tokens or around a gap"));
            }
        }
        Ok(())
    }

    /// The prompt of a chat whose messages hold the markers of `attachments`.
    /// The oldest messages are left out where all would not fit in a context
    /// of `n_ctx` with `reserve` tokens for the answer. Returns how many, too.
    pub fn chat_prompt(
        &mut self,
        model: &Model,
        format: Option<&Format>,
        n_ctx: usize,
        reserve: usize,
        attachments: &[Attachment],
    ) -> EngineResult<(Prompt, usize)> {
        let tokenizer = model.tokenizer();
        let format = format.ok_or_else(|| Error::unsupported("chats with this model"))?;
        let format = self.format(format.clone());
        let Input::Chat(messages) = &self.input else {
            return Err(Error::invalid("this is the prompt of a chat"));
        };
        let overflow = self.options.overflow;
        let goes_on = !self.before.is_empty();
        let (mut prompt, dropped) = if goes_on {
            (self.goes_on(tokenizer, &format, messages, attachments)?, 0)
        } else if self.whole {
            let prompt = generate::chat_prompt(tokenizer, &format, messages, attachments)?;
            (prompt, 0)
        } else {
            generate::chat_prompt_fitting(
                tokenizer,
                &format,
                messages,
                attachments,
                n_ctx,
                reserve,
                overflow,
            )?
        };
        // Nobody knows where the opening of a conversation ends that is only tokens.
        if self.options.keep.is_none() && goes_on {
            self.options.keep = Some(usize::from(tokenizer.adds_bos()));
        }
        if self.options.keep.is_none() {
            let opening = generate::opening_places(
                tokenizer,
                &format,
                messages,
                attachments,
                prompt.tokens(),
            );
            self.options.keep = Some(opening);
        }
        if let Some(tools) = self.options.tools.as_ref().filter(|t| !t.begun.is_empty()) {
            let begun = tokenizer.encode_parts(&[(&tools.begun, true)], false);
            // Inkling's prompts can end with the marker that a call begins
            // with.
            let again = begun.first().filter(|&&first| tokenizer.is_control(first));
            let again = again.is_some_and(|first| prompt.tokens().last() == Some(first));
            prompt.push_tokens(&begun[usize::from(again)..]);
        }
        Ok((prompt, dropped))
    }

    /// The prompt of a conversation that goes on: its tokens so far, what ends the answer in
    /// them, and `messages`.
    fn goes_on(
        &self,
        tokenizer: &Tokenizer,
        format: &Format,
        messages: &[Message],
        attachments: &[Attachment],
    ) -> EngineResult<Prompt> {
        const ANSWER: &str = "An answer.";
        self.knows_before(tokenizer)?;
        let eos = tokenizer.eos().map(|token| tokenizer.token_text(token));
        let eos = String::from_utf8_lossy(eos.unwrap_or_default());
        // The format writes them after a conversation that nobody had. What it writes after
        // the answer there counts, as that ends the turn and has no opening.
        let after = |messages: &[Message]| -> EngineResult<Vec<_>> {
            let made_up = [
                Message::new(Role::User, "A question."),
                Message::new(Role::Assistant, ANSWER),
            ];
            let parts = format.render(&[&made_up[..], messages].concat(), true, &eos)?;
            let answer = |part: &chat::Part| !part.markup && part.text.trim() == ANSWER;
            match parts.iter().position(answer) {
                Some(at) => Ok(parts[at + 1..].to_vec()),
                None => format.render(messages, true, &eos),
            }
        };
        // Many formats only know instructions at the start.
        let parts = after(messages).or_else(|error| match messages {
            [system, user] if system.role == Role::System => {
                let text = format!("{}\n\n{}", system.content, user.content);
                after(&[Message::new(Role::User, text)])
            }
            _ => Err(error),
        })?;
        let parts: Vec<(&str, bool)> = parts
            .iter()
            .map(|part| (part.text.as_str(), part.markup))
            .collect();
        let mut prompt = Prompt::from_tokens(self.before.clone());
        prompt.append(&media::prompt_of(tokenizer, &parts, attachments, false));
        Ok(prompt)
    }

    /// Checks that the tokens the request goes on with are the model's.
    fn knows_before(&self, tokenizer: &Tokenizer) -> EngineResult<()> {
        let known = |token: &u32| (*token as usize) < tokenizer.n_tokens();
        match self.before.iter().all(known) {
            true => Ok(()),
            false => Err(Error::invalid(
                "the conversation so far has tokens that the model does not know",
            )),
        }
    }

    /// The text of a chat's prompt.
    pub fn prompt_text(&mut self, model: &Model, format: &Format) -> EngineResult<String> {
        let format = self.format(format.clone());
        let Input::Chat(messages) = &self.input else {
            return Err(Error::invalid("a template is for chats"));
        };
        let tokenizer = model.tokenizer();
        let eos = tokenizer.eos().map(|token| tokenizer.token_text(token));
        let eos = String::from_utf8_lossy(eos.unwrap_or_default());
        let parts = format.render(messages, true, &eos)?;
        let mut prompt: String = parts.into_iter().map(|part| part.text).collect();
        if let Some(tools) = &self.options.tools {
            let marker = "<|message_model|>";
            let again = tools.begun.starts_with(marker) && prompt.ends_with(marker);
            prompt.push_str(&tools.begun[if again { marker.len() } else { 0 }..]);
        }
        Ok(prompt)
    }

    /// Reads a request whose fields say which kind it is.
    pub fn parse(text: &str, defaults: &SamplerConfig) -> Result<Job, String> {
        let body = Json::parse(text)?;
        let kind = match body.get("messages") {
            Some(_) => Kind::Chat,
            None => Kind::Text,
        };
        Job::from_json(&body, kind, defaults, None)
    }

    /// Reads a request. Unknown fields are ignored, as API clients
    /// send many that only matter to other servers. Sampling settings the
    /// request does not give come from `defaults`, and the seed from
    /// `seed` or the clock.
    pub fn from_json(
        body: &Json,
        kind: Kind,
        defaults: &SamplerConfig,
        seed: Option<u64>,
    ) -> Result<Job, String> {
        let mut jobs = Job::each_from_json(body, kind, defaults, seed)?;
        match jobs.pop() {
            Some(job) if jobs.is_empty() => Ok(job),
            _ => Err("'prompt' must be one prompt, not several".to_string()),
        }
    }

    /// Like [`from_json`](Self::from_json), for a request that may have
    /// several prompts, as those for plain completions may. Each is a job of
    /// its own.
    pub fn each_from_json(
        body: &Json,
        kind: Kind,
        defaults: &SamplerConfig,
        seed: Option<u64>,
    ) -> Result<Vec<Job>, String> {
        let inputs = match kind {
            Kind::Chat => {
                let list = body
                    .get("messages")
                    .and_then(Json::as_array)
                    .ok_or("'messages' must be an array")?;
                let mut files = Vec::new();
                let mut messages = Vec::with_capacity(list.len());
                for item in list {
                    messages.push(message(item, &mut files)?);
                }
                name_results(&mut messages);
                if messages.is_empty() {
                    return Err("'messages' is empty".to_string());
                }
                vec![(Input::Chat(messages), files)]
            }
            Kind::Text => prompts(body)?,
        };
        let jobs = inputs.into_iter();
        jobs.map(|(input, files)| Job::read(body, kind, input, files, defaults, seed))
            .collect()
    }

    /// Reads a request to fill a gap in code, in the shape of llama.cpp's
    /// `/infill`: what is before it (`input_prefix`), what is after it
    /// (`input_suffix`), how what fills it begins (`prompt`), and other
    /// pieces of code (`input_extra`).
    pub fn infill(body: &Json, defaults: &SamplerConfig, seed: Option<u64>) -> Result<Job, String> {
        let text = |name: &str| match body.get(name) {
            None | Some(Json::Null) => Ok(None),
            Some(Json::String(text)) => Ok(Some(text.clone())),
            Some(_) => Err(format!("'{name}' must be a string")),
        };
        let needed = |name: &str| text(name)?.ok_or_else(|| format!("'{name}' is required"));
        let list = "'input_extra' must be a list of objects with a 'text', and a 'filename' if \
                    there is one";
        let others = match body.get("input_extra") {
            None | Some(Json::Null) => Vec::new(),
            Some(Json::Array(items)) => items
                .iter()
                .map(|item| {
                    let text = item.get("text").and_then(Json::as_str).ok_or(list)?;
                    let name = match item.get("filename") {
                        None => "tmp",
                        Some(name) => name.as_str().ok_or(list)?,
                    };
                    Ok((name.to_string(), text.to_string()))
                })
                .collect::<Result<_, String>>()?,
            Some(_) => return Err(list.to_string()),
        };
        let gap = Gap {
            before: needed("input_prefix")?,
            after: needed("input_suffix")?,
            begun: text("prompt")?.unwrap_or_default(),
            others,
            suffix_first: false,
        };
        Job::read(
            body,
            Kind::Text,
            Input::Gap(gap),
            Vec::new(),
            defaults,
            seed,
        )
    }

    /// Reads all of a request but what it generates from.
    fn read(
        body: &Json,
        kind: Kind,
        input: Input,
        files: Vec<File>,
        defaults: &SamplerConfig,
        seed: Option<u64>,
    ) -> Result<Job, String> {
        let number = |name: &str| body.get(name).and_then(Json::as_f64);
        let whole = |name: &str| body.get(name).and_then(Json::as_usize);
        let float = |name: &str, default: f32| number(name).map_or(default, |value| value as f32);
        // Below zero stands for all there are.
        let tokens_back = |name: &str| match number(name) {
            Some(n) if n < 0.0 => Some(usize::MAX),
            n => n.map(|n| n as usize),
        };
        let clock_seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |time| time.as_nanos() as u64);
        // Other servers do not have this one. Such an answer needs a seed that stays, too.
        let repeatable = body.get("repeatable").and_then(Json::as_bool);
        let fixed_seed = (repeatable == Some(true)).then_some(0);
        let mirostat = match whole("mirostat") {
            Some(version) if version > 2 => return Err("'mirostat' is 0, 1 or 2".to_string()),
            Some(version) => version as u8,
            None => defaults.mirostat,
        };
        let logit_bias = match body.get("logit_bias") {
            None | Some(Json::Null) => defaults.logit_bias.clone(),
            Some(bias) => logit_bias(bias)?,
        };
        let sampler = SamplerConfig {
            temperature: float("temperature", defaults.temperature),
            // Below zero stands for all of them, as zero does.
            top_k: number("top_k").map_or(defaults.top_k, |n| n as usize),
            top_p: float("top_p", defaults.top_p),
            min_p: float("min_p", defaults.min_p),
            repeat_penalty: float("repeat_penalty", defaults.repeat_penalty),
            repeat_last_n: tokens_back("repeat_last_n").unwrap_or(defaults.repeat_last_n),
            frequency_penalty: float("frequency_penalty", defaults.frequency_penalty),
            presence_penalty: float("presence_penalty", defaults.presence_penalty),
            typical_p: float("typical_p", defaults.typical_p),
            top_n_sigma: float("top_n_sigma", defaults.top_n_sigma),
            xtc_probability: float("xtc_probability", defaults.xtc_probability),
            xtc_threshold: float("xtc_threshold", defaults.xtc_threshold),
            dynatemp_range: float("dynatemp_range", defaults.dynatemp_range),
            dynatemp_exponent: float("dynatemp_exponent", defaults.dynatemp_exponent),
            mirostat,
            mirostat_tau: float("mirostat_tau", defaults.mirostat_tau),
            mirostat_eta: float("mirostat_eta", defaults.mirostat_eta),
            dry_multiplier: float("dry_multiplier", defaults.dry_multiplier),
            dry_base: float("dry_base", defaults.dry_base),
            dry_allowed_length: whole("dry_allowed_length").unwrap_or(defaults.dry_allowed_length),
            dry_penalty_last_n: tokens_back("dry_penalty_last_n")
                .unwrap_or(defaults.dry_penalty_last_n),
            dry_breakers: match body.get("dry_sequence_breakers").and_then(Json::as_array) {
                None => defaults.dry_breakers.clone(),
                Some(texts) => texts
                    .iter()
                    .filter_map(Json::as_str)
                    .map(str::to_string)
                    .collect(),
            },
            adaptive_target: float("adaptive_target", defaults.adaptive_target),
            adaptive_decay: float("adaptive_decay", defaults.adaptive_decay),
            // Samplers that other servers have are left out.
            order: match body.get("samplers") {
                Some(Json::Array(names)) => names
                    .iter()
                    .filter_map(Json::as_str)
                    .filter_map(Step::from_name)
                    .collect(),
                _ => defaults.order.clone(),
            },
            logit_bias,
            seed: match whole("seed") {
                Some(seed) => seed as u64,
                None => seed.or(fixed_seed).unwrap_or(clock_seed),
            },
        };
        let stop = match body.get("stop") {
            Some(Json::String(text)) => vec![text.clone()],
            Some(Json::Array(items)) => items
                .iter()
                .filter_map(Json::as_str)
                .map(str::to_string)
                .collect(),
            _ => Vec::new(),
        };
        let flag = |name: &str| body.get(name).and_then(Json::as_bool).unwrap_or(false);
        // llama.cpp's name goes before OpenAI's two. Below zero stands for no
        // limit.
        let limits = ["n_predict", "max_completion_tokens", "max_tokens"];
        let limit = limits.iter().find(|name| number(name).is_some());
        let max_tokens = limit.and_then(|name| whole(name));
        let above_zero = |name: &str| whole(name).filter(|&number| number > 0);
        let grammar = grammar(body)?.map(Arc::new);
        let options = Options {
            max_tokens: max_tokens.unwrap_or(0),
            // A text is scored that way, with an echo of it, and a prompt
            // read ahead of the next request.
            prompt_only: kind == Kind::Text && max_tokens == Some(0),
            sampler,
            stop,
            show_special: false,
            shown: match body.get("preserved_tokens") {
                Some(Json::Array(texts)) => {
                    let texts = texts.iter().filter_map(Json::as_str);
                    texts.map(str::to_string).collect()
                }
                _ => Vec::new(),
            },
            // A chat answer keeps the model's reasoning apart, as
            // `reasoning_content`. A plain completion is raw text.
            reasoning: kind == Kind::Chat,
            probabilities: probabilities(body, kind)?,
            triggers: match &grammar {
                Some(_) => triggers(body)?,
                None => Vec::new(),
            },
            grammar,
            reasoning_budget: whole("reasoning_budget")
                .or_else(|| whole("reasoning_budget_tokens"))
                .or_else(|| whole("thinking_budget_tokens")),
            fresh: body.get("cache_prompt") == Some(&Json::Bool(false)),
            exact: repeatable == Some(true),
            indent: whole("n_indent").unwrap_or(0),
            time_limit: above_zero("t_max_predict_ms").map(|ms| Duration::from_millis(ms as u64)),
            ids: flag("return_tokens"),
            drawn: flag("post_sampling_probs"),
            ..Options::default()
        };
        let include_usage = body
            .get("stream_options")
            .and_then(|o| o.get("include_usage"))
            .and_then(Json::as_bool)
            .unwrap_or(false);
        // Thinking is switched as llama.cpp's server takes it, through the
        // template's `enable_thinking`, or set with OpenAI's
        // `reasoning_effort`, at the top level or among the template's
        // arguments.
        let arguments = body.get("chat_template_kwargs");
        let argument = |name: &str| arguments.and_then(|arguments| arguments.get(name));
        let effort = body
            .get("reasoning_effort")
            .or_else(|| argument("reasoning_effort"))
            .and_then(Json::as_str);
        let mut thinking =
            thinking_choice(argument("enable_thinking").and_then(Json::as_bool), effort)?;
        if options.reasoning_budget == Some(0) {
            thinking = thinking.or(Some(Thinking::Off));
        }
        let count = match whole("n_cmpl").or_else(|| whole("n")) {
            Some(count) if count > MAX_ANSWERS => {
                return Err(format!("'n' is a number up to {MAX_ANSWERS}"));
            }
            count => count.unwrap_or(1).max(1),
        };
        let mut tools = tools(body)?;
        let tool_choice = tool_choice(body, &mut tools)?;
        Ok(Job {
            input,
            before: Vec::new(),
            options,
            count,
            echo: kind == Kind::Text && flag("echo"),
            ignore_end: body.get("ignore_eos").and_then(Json::as_bool),
            repeatable,
            slot: whole("id_slot"),
            lora: match body.get("lora") {
                None | Some(Json::Null) => Vec::new(),
                Some(list) => lora(list).map_err(|error| format!("'lora': {error}"))?,
            },
            keep: tokens_back("n_keep"),
            overflow: None,
            whole: false,
            thinking,
            variables: {
                let mut variables: Vec<_> = shown_format(body).into_iter().collect();
                if let Some(Json::Object(more)) = arguments {
                    variables.extend(more.iter().cloned());
                }
                variables
            },
            tools: Arc::new(tools),
            tool_choice,
            parallel_calls: body.get("parallel_tool_calls") != Some(&Json::Bool(false)),
            live_calls: false,
            stream: flag("stream"),
            include_usage,
            files,
            media: None,
        })
    }
}

/// Tool calls in the API's shape.
pub fn calls_json(calls: &[ToolCall]) -> Json {
    let calls = calls.iter().map(|call| {
        let function = Json::object([
            ("name", Json::string(&call.name)),
            ("arguments", Json::string(&call.arguments)),
        ]);
        Json::object([
            ("id", Json::string(&call.id)),
            ("type", Json::string("function")),
            ("function", function),
        ])
    });
    Json::Array(calls.collect())
}

/// Finds what is new in the calls of a stream, which sends each part of them
/// once. It holds how much of each call's arguments was sent.
#[derive(Default)]
pub struct SentCalls(Vec<usize>);

/// What is new of a call.
pub struct CallNews<'c> {
    /// The number of the call in the answer.
    pub index: usize,
    pub call: &'c ToolCall,
    /// Whether nothing of it was sent before.
    pub first: bool,
    /// What the arguments go on with.
    pub arguments: &'c str,
}

impl SentCalls {
    /// What is new in `calls`, the answer's calls so far or all of them.
    pub fn news<'c>(&mut self, calls: &'c [ToolCall]) -> Vec<CallNews<'c>> {
        let sent = &mut self.0;
        let news = calls.iter().enumerate().filter_map(|(index, call)| {
            let first = index >= sent.len();
            if first {
                sent.push(0);
            }
            let arguments = call.arguments.get(sent[index]..).unwrap_or_default();
            sent[index] += arguments.len();
            (first || !arguments.is_empty()).then_some(CallNews {
                index,
                call,
                first,
                arguments,
            })
        });
        news.collect()
    }
}

/// How many of the most likely tokens to report for each one of the answer.
/// A chat turns this on with `logprobs` and sets the number with
/// `top_logprobs`. A plain completion gives the number as `logprobs`.
/// llama.cpp's `n_probs` works for both.
fn probabilities(body: &Json, kind: Kind) -> Result<Option<usize>, String> {
    let given = |name: &str| body.get(name).filter(|value| **value != Json::Null);
    let count = |name: &str| match given(name) {
        None => Ok(None),
        Some(value) => match value.as_usize() {
            Some(count) if count <= MAX_PROBABILITIES => Ok(Some(count)),
            _ => Err(format!("'{name}' is a number up to {MAX_PROBABILITIES}")),
        },
    };
    if let Some(count) = count("n_probs")?.filter(|&count| count > 0) {
        return Ok(Some(count));
    }
    match kind {
        Kind::Chat => match given("logprobs").and_then(Json::as_bool) {
            Some(true) => Ok(Some(count("top_logprobs")?.unwrap_or(0))),
            _ => Ok(None),
        },
        // Some clients send the chat's `true` here.
        Kind::Text => match given("logprobs") {
            Some(Json::Bool(on)) => Ok(on.then_some(0)),
            _ => count("logprobs"),
        },
    }
}

/// What a request wants the answer to look like: OpenAI's
/// `response_format`, or llama.cpp's `grammar` and `json_schema`.
fn grammar(body: &Json) -> Result<Option<Grammar>, String> {
    let given = |name: &str| body.get(name).filter(|value| **value != Json::Null);
    let mut schema = given("json_schema");
    let mut any_object = false;
    if let Some(format) = given("response_format") {
        match format.get("type").and_then(Json::as_str) {
            Some("text") => {}
            // llama.cpp takes a schema here too.
            Some("json_object") => match format.get("schema") {
                Some(given) => schema = Some(given),
                None => any_object = true,
            },
            Some("json_schema") => {
                let wrapper = format.get("json_schema");
                schema = wrapper.and_then(|wrapper| wrapper.get("schema"));
                if schema.is_none() {
                    return Err("'response_format' has no schema".to_string());
                }
            }
            _ => {
                return Err(
                    "'response_format' is of the type text, json_object or json_schema".to_string(),
                );
            }
        }
    }
    let text = match given("grammar") {
        None => None,
        Some(Json::String(text)) if text.is_empty() => None,
        Some(Json::String(text)) => Some(text),
        Some(_) => return Err("'grammar' must be a string".to_string()),
    };
    match (text, schema) {
        (Some(_), _) if schema.is_some() || any_object => {
            Err("give a grammar or a JSON schema, not both".to_string())
        }
        (Some(text), _) => Grammar::parse(text).map(Some).map_err(|e| e.to_string()),
        (None, Some(schema)) => Grammar::from_schema(schema)
            .map(Some)
            .map_err(|e| e.to_string()),
        (None, None) => Ok(any_object.then(Grammar::json_object)),
    }
}

/// The JSON that a request wants, as the variable `response_format` of chat
/// templates. Some of them tell the model about it, which does better when it
/// knows what it is held to.
fn shown_format(body: &Json) -> Option<(String, Json)> {
    let given = |name: &str| body.get(name).filter(|value| **value != Json::Null);
    let format = given("response_format").cloned();
    let format = format.filter(|format| {
        let kind = format.get("type").and_then(Json::as_str);
        matches!(kind, Some("json_object" | "json_schema"))
    });
    let format = format.or_else(|| given("json_schema").map(as_response_format));
    format.map(|format| ("response_format".to_string(), format))
}

/// A schema in the form of OpenAI's `response_format`.
pub fn as_response_format(schema: &Json) -> Json {
    let named = [("name", Json::string("answer")), ("schema", schema.clone())];
    Json::object([
        ("type", Json::string("json_schema")),
        ("json_schema", Json::object(named)),
    ])
}

/// What a grammar waits for, as llama.cpp takes it: with `grammar_lazy`, a
/// list of `grammar_triggers`, tokens and words. Other servers have patterns
/// too.
fn triggers(body: &Json) -> Result<Vec<Trigger>, String> {
    if body.get("grammar_lazy").and_then(Json::as_bool) != Some(true) {
        return Ok(Vec::new());
    }
    let trigger = |one: &Json| {
        let number = |name: &str| one.get(name).and_then(Json::as_f64);
        let word = one.get("value").and_then(Json::as_str);
        match (number("type"), number("token"), word) {
            (Some(0.0), Some(token), _) if token >= 0.0 => Ok(Trigger::Token(token as u32)),
            (Some(1.0), _, Some(word)) if !word.is_empty() => Ok(Trigger::Word(word.to_string())),
            (Some(2.0 | 3.0), ..) => Err("patterns that start a grammar are not supported"),
            _ => Err("'grammar_triggers' are tokens (type 0) and words (type 1)"),
        }
    };
    let list = body.get("grammar_triggers").and_then(Json::as_array);
    match list.filter(|list| !list.is_empty()) {
        Some(list) => {
            let triggers: Result<Vec<Trigger>, &str> = list.iter().map(trigger).collect();
            Ok(triggers?)
        }
        None => Err("'grammar_lazy' needs 'grammar_triggers'".to_string()),
    }
}

/// A request's choice about thinking. `enable_thinking: false` turns it off
/// and `true` on. `reasoning_effort` sets a level: `none` is off, and
/// `minimal` is gpt-oss's lowest, `low`.
fn thinking_choice(enable: Option<bool>, effort: Option<&str>) -> Result<Option<Thinking>, String> {
    if enable == Some(false) {
        return Ok(Some(Thinking::Off));
    }
    let level = match effort {
        None => None,
        Some("none") => Some(Thinking::Off),
        Some("minimal" | "low") => Some(Thinking::Low),
        Some("medium") => Some(Thinking::Medium),
        Some("high") => Some(Thinking::High),
        Some("xhigh" | "max") => Some(Thinking::Max),
        Some(other) => {
            return Err(format!(
                "'reasoning_effort' is none, minimal, low, medium, high, xhigh or max, not \
                 '{other}'"
            ));
        }
    };
    Ok(level.or(enable.map(|_| Thinking::On)))
}

/// The sound of an `input_audio` part: `{"data": base64, "format": "wav"}`,
/// or with `"format": "pcm16"` 16-bit samples of one channel at 24 kHz, as
/// OpenAI's realtime API sends them.
pub(crate) fn sound(part: &Json) -> Result<Sound, String> {
    let audio = part.get("input_audio");
    let field = |name: &str| {
        audio
            .and_then(|audio| audio.get(name))
            .and_then(Json::as_str)
    };
    let data = field("data").ok_or("an 'input_audio' part has no 'data'")?;
    let bytes = from_base64(data).ok_or("the 'data' of a sound is not base64")?;
    let sound = match field("format").map(str::to_ascii_lowercase).as_deref() {
        None | Some("wav") => wav::read(&bytes),
        Some("pcm16") => wav::read_raw(&bytes, Encoding::I16, wav::RAW_RATE, 1),
        Some(other) => {
            return Err(format!(
                "sounds are WAV files or pcm16 samples, not {other}"
            ));
        }
    };
    sound.map_err(|error| error.to_string())
}

/// The file of an `image_url` part: a data URL, `{"url": "data:image/...;
/// base64,..."}` or the URL alone, or bare base64 as llama.cpp's server
/// takes it. Images on the web or on the disk are not fetched, so a
/// request cannot make the server read what it should not.
pub(crate) fn image(part: &Json) -> Result<Vec<u8>, String> {
    let url = match part.get("image_url") {
        Some(Json::String(url)) => url.as_str(),
        Some(image) => image.get("url").and_then(Json::as_str).unwrap_or_default(),
        None => "",
    };
    if url.is_empty() {
        return Err("an 'image_url' part has no 'url'".to_string());
    }
    match url.split_once(':') {
        Some(("data", rest)) => {
            let kind = rest.split_once(',').map_or(rest, |(kind, _)| kind);
            if !kind.starts_with("image/") || !kind.ends_with(";base64") {
                return Err("an image's data URL is 'data:image/...;base64,...'".to_string());
            }
        }
        Some((scheme, _)) if scheme.chars().all(|c| c.is_ascii_alphabetic()) => {
            return Err(format!(
                "images are not fetched from {scheme} URLs: send the image itself, as a \
                 data URL"
            ));
        }
        _ => {}
    }
    let bytes = from_base64(url).ok_or("an image's data is not base64")?;
    match bytes.len() {
        0 => Err("an image's data is empty".to_string()),
        len if len > MAX_IMAGE => Err("an image is larger than 64 MiB".to_string()),
        _ => Ok(bytes),
    }
}

/// Decodes base64, with or without padding, as a data URL may hold it after
/// its comma. Spaces and line ends are skipped.
pub fn from_base64(text: &str) -> Option<Vec<u8>> {
    let text = match text.strip_prefix("data:") {
        Some(url) => url.split_once(',')?.1,
        None => text,
    };
    let value = |byte: u8| match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    };
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut bits, mut count) = (0u32, 0);
    for byte in text.bytes().filter(|byte| !byte.is_ascii_whitespace()) {
        if byte == b'=' {
            break;
        }
        bits = (bits << 6) | value(byte)? as u32;
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
        }
    }
    Some(out)
}

/// Reads what a request has under `name`: a text, a list of tokens, or of
/// texts and tokens, or an object of llama.cpp's with a text and its media. A
/// list without tokens has several of them.
fn gathered(body: &Json, name: &str) -> Result<Vec<(Input, Vec<File>)>, String> {
    let read = match body.get(name) {
        None => return Err(format!("'{name}' is missing")),
        Some(Json::Array(items)) if items.iter().all(|item| item.as_f64().is_none()) => {
            let read = items.iter().map(|item| one_input(item, name));
            read.collect::<Result<Vec<_>, _>>()?
        }
        Some(one) => vec![one_input(one, name)?],
    };
    match read.is_empty() {
        true => Err(format!("'{name}' is empty")),
        false => Ok(read),
    }
}

/// Reads the `prompt` of a plain completion, which may be several. With a
/// `suffix`, a text is what comes before a gap.
fn prompts(body: &Json) -> Result<Vec<(Input, Vec<File>)>, String> {
    let read = gathered(body, "prompt")?;
    let after = body.get("suffix").and_then(Json::as_str);
    let Some(after) = after.filter(|after| !after.is_empty()) else {
        return Ok(read);
    };
    let read = read.into_iter().map(|(input, files)| match input {
        Input::Text(before) if files.is_empty() => {
            let gap = Gap {
                before,
                after: after.to_string(),
                ..Gap::default()
            };
            Ok((Input::Gap(gap), files))
        }
        _ => Err("'suffix' is for a prompt that is a text".to_string()),
    });
    read.collect()
}

/// Reads one text or list of what a request has under `name`.
fn one_input(json: &Json, name: &str) -> Result<(Input, Vec<File>), String> {
    let bad = || {
        format!(
            "'{name}' must be a string, a list of tokens and strings, an object with a \
             'prompt_string', or a list of those"
        )
    };
    let mut files = Vec::new();
    let input = match json {
        Json::String(text) => Input::Text(text.clone()),
        Json::Array(items) if items.is_empty() => return Err(format!("'{name}' is empty")),
        Json::Array(items) => {
            let part = |item: &Json| match item {
                Json::String(text) => Ok(Part::Text(text.clone())),
                other => {
                    let token = other.as_usize().and_then(|token| u32::try_from(token).ok());
                    token.map(Part::Token).ok_or_else(bad)
                }
            };
            Input::Mixed(items.iter().map(part).collect::<Result<_, _>>()?)
        }
        other => {
            let text = other.get("prompt_string").and_then(Json::as_str);
            let media = other.get("multimodal_data").and_then(Json::as_array);
            for file in media.unwrap_or(&[]) {
                let bytes = file.as_str().and_then(from_base64);
                let bytes = bytes.ok_or("'multimodal_data' is a list of files in base64")?;
                files.push(File::read(bytes).map_err(|error| error.to_string())?);
            }
            Input::Text(text.ok_or_else(bad)?.to_string())
        }
    };
    Ok((input, files))
}

/// Reads one chat message. Content is a string, or a list of text parts,
/// `input_audio` parts and `image_url` parts. The sounds and images go to
/// `files`, and a [`MEDIA_MARK`] in the text stands for each.
fn message(json: &Json, files: &mut Vec<File>) -> Result<Message, String> {
    let role = json
        .get("role")
        .and_then(Json::as_str)
        .ok_or("a message has no 'role'")?;
    let role = Role::from_name(role).ok_or_else(|| format!("unsupported message role '{role}'"))?;
    let content = match json.get("content") {
        Some(Json::String(text)) => text.clone(),
        Some(Json::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                match part.get("type").and_then(Json::as_str) {
                    Some("text") => {
                        text.push_str(part.get("text").and_then(Json::as_str).unwrap_or_default())
                    }
                    Some("input_audio") => {
                        files.push(File::Sound(sound(part)?));
                        text.push_str(MEDIA_MARK);
                    }
                    Some("image_url") => {
                        files.push(File::Image(image(part)?));
                        text.push_str(MEDIA_MARK);
                    }
                    other => {
                        return Err(format!(
                            "unsupported content part '{}'",
                            other.unwrap_or("?")
                        ));
                    }
                }
            }
            text
        }
        Some(Json::Null) | None => String::new(),
        _ => return Err("message 'content' must be a string".to_string()),
    };
    let text = |name: &str| json.get(name).and_then(Json::as_str).unwrap_or_default();
    let mut message = Message::new(role, content);
    // Clients of gpt-oss and of newer servers call it `reasoning`.
    message.reasoning = match text("reasoning_content") {
        "" => text("reasoning").to_string(),
        reasoning => reasoning.to_string(),
    };
    message.tool_call_id = text("tool_call_id").to_string();
    message.name = text("name").to_string();
    for call in json
        .get("tool_calls")
        .and_then(Json::as_array)
        .unwrap_or(&[])
    {
        let function = call
            .get("function")
            .ok_or("a tool call has no 'function'")?;
        let name = function.get("name").and_then(Json::as_str);
        let arguments = match function.get("arguments") {
            Some(Json::String(text)) => text.clone(),
            Some(other) => other.to_text(),
            None => "{}".to_string(),
        };
        message.tool_calls.push(ToolCall {
            id: call
                .get("id")
                .and_then(Json::as_str)
                .unwrap_or_default()
                .to_string(),
            name: name.ok_or("a tool call has no name")?.to_string(),
            arguments,
        });
    }
    Ok(message)
}

/// Names the tool of each result that only says which call it answers, for
/// templates that show it.
fn name_results(messages: &mut [Message]) {
    let mut calls: Vec<(String, String)> = Vec::new();
    for message in messages {
        let called = message.tool_calls.iter();
        calls.extend(called.map(|call| (call.id.clone(), call.name.clone())));
        let id = &message.tool_call_id;
        if message.role == Role::Tool && message.name.is_empty() && !id.is_empty() {
            let call = calls.iter().rev().find(|(other, _)| other == id);
            message.name = call.map(|(_, name)| name.clone()).unwrap_or_default();
        }
    }
}

/// A tool as chats have it, with what describes it under `function`. OpenAI's
/// realtime and Responses APIs have that next to the tool's type.
pub fn function_tool(tool: &Json) -> Json {
    match tool {
        Json::Object(members) if tool.get("function").is_none() => {
            let function = members.iter().filter(|(name, _)| name != "type");
            Json::object([
                ("type", Json::string("function")),
                ("function", Json::Object(function.cloned().collect())),
            ])
        }
        other => other.clone(),
    }
}

/// Whether the model has to call a tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    /// This one.
    Named(String),
}

/// Reads the tools of a request. Only functions can be called. Whether their
/// schemas are `strict` is between the client and the server, which always
/// holds calls to them. No model learned to read that.
fn tools(body: &Json) -> Result<Vec<Json>, String> {
    let given = match body.get("tools") {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(Json::Array(tools)) => tools,
        Some(_) => return Err("'tools' must be an array".to_string()),
    };
    for tool in given {
        let function = tool.get("function").ok_or("a tool has no 'function'")?;
        if function.get("name").and_then(Json::as_str).is_none() {
            return Err("a tool has no name".to_string());
        }
    }
    let without = |tool: &Json, name: &str| match tool {
        Json::Object(members) => {
            let others = members.iter().filter(|(other, _)| other != name);
            Json::Object(others.cloned().collect())
        }
        other => other.clone(),
    };
    let tools = given.iter().map(|tool| {
        let mut tool = without(tool, "strict");
        if let Json::Object(members) = &mut tool {
            let function = members.iter_mut().find(|(name, _)| name == "function");
            function
                .into_iter()
                .for_each(|(_, function)| *function = without(function, "strict"));
        }
        tool
    });
    Ok(tools.collect())
}

/// The name of a tool, with or without a `function` around it.
fn name_of(tool: &Json) -> Option<&str> {
    let function = tool.get("function").unwrap_or(tool);
    function.get("name").and_then(Json::as_str)
}

/// Reads whether one of `tools` has to be called. A request may allow some of
/// them only, and then the model does not hear of the others.
fn tool_choice(body: &Json, tools: &mut Vec<Json>) -> Result<ToolChoice, String> {
    let choice = body.get("tool_choice").unwrap_or(&Json::Null);
    let kind = choice.get("type").and_then(Json::as_str);
    if kind == Some("allowed_tools") {
        // The Responses API has these next to the type.
        let allowed = choice.get("allowed_tools").unwrap_or(choice);
        let some = allowed.get("tools").and_then(Json::as_array);
        let some = some.ok_or("'tool_choice' has no list of 'tools'")?;
        tools.retain(|tool| some.iter().any(|other| name_of(other) == name_of(tool)));
        return match allowed.get("mode").and_then(Json::as_str) {
            Some("required") => Ok(ToolChoice::Required),
            Some("auto") | None => Ok(ToolChoice::Auto),
            Some(other) => Err(format!("unknown 'mode' '{other}' in 'tool_choice'")),
        };
    }
    match choice {
        Json::Null => Ok(ToolChoice::Auto),
        Json::String(choice) => match choice.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" | "any" => Ok(ToolChoice::Required),
            other => Err(format!("unknown 'tool_choice' '{other}'")),
        },
        choice => match name_of(choice) {
            Some(name) if tools.iter().any(|tool| name_of(tool) == Some(name)) => {
                Ok(ToolChoice::Named(name.to_string()))
            }
            Some(name) => Err(format!(
                "'tool_choice' names '{name}', which is no tool here"
            )),
            None => Err("'tool_choice' names no function".to_string()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::base64;

    fn job(body: &str, kind: Kind) -> Result<Job, String> {
        Job::from_json(
            &Json::parse(body).unwrap(),
            kind,
            &SamplerConfig::default(),
            None,
        )
    }

    #[test]
    fn tools_reach_the_model_as_it_learned_them() {
        let function = r#""name":"f","description":"d","parameters":{"type":"object"}"#;
        let nested = format!(r#"{{"type":"function","function":{{{function}}}}}"#);
        let flat = format!(r#"{{"type":"function",{function}}}"#);
        for tool in [&nested, &flat] {
            let tool = function_tool(&Json::parse(tool).unwrap());
            assert_eq!(tool.to_text(), nested);
        }
        // Whether a schema is strict is no business of the model.
        let strict = format!(r#"{{"type":"function","function":{{{function},"strict":true}}}}"#);
        let body = format!(
            r#"{{"messages": [
                {{"role": "user", "content": "Go"}},
                {{"role": "assistant", "tool_calls": [
                    {{"id": "a", "function": {{"name": "f", "arguments": "{{}}"}}}},
                    {{"id": "b", "function": {{"name": "g", "arguments": "{{}}"}}}}]}},
                {{"role": "tool", "tool_call_id": "b", "content": "1"}},
                {{"role": "tool", "tool_call_id": "a", "name": "own", "content": "2"}},
                {{"role": "tool", "tool_call_id": "c", "content": "3"}}],
            "tools": [{strict}]}}"#
        );
        let job = job(&body, Kind::Chat).unwrap();
        assert_eq!(job.tools[0].to_text(), nested);
        // A result says which tool it is from, where the calls tell.
        let Input::Chat(messages) = &job.input else {
            panic!("a chat");
        };
        let names: Vec<&str> = messages[2..].iter().map(|m| &m.name[..]).collect();
        assert_eq!(names, ["g", "own", ""]);
    }

    #[test]
    fn thinking_is_switched_per_request() {
        let thinking = |body: &str| job(body, Kind::Chat).map(|job| job.thinking);
        let chat = r#""messages": [{"role": "user", "content": "Hi"}]"#;
        assert_eq!(thinking(&format!("{{{chat}}}")), Ok(None));
        let off = format!(r#"{{{chat}, "chat_template_kwargs": {{"enable_thinking": false}}}}"#);
        assert_eq!(thinking(&off), Ok(Some(Thinking::Off)));
        let on = format!(r#"{{{chat}, "chat_template_kwargs": {{"enable_thinking": true}}}}"#);
        assert_eq!(thinking(&on), Ok(Some(Thinking::On)));
        let high = format!(r#"{{{chat}, "reasoning_effort": "high"}}"#);
        assert_eq!(thinking(&high), Ok(Some(Thinking::High)));
        let inside =
            format!(r#"{{{chat}, "chat_template_kwargs": {{"reasoning_effort": "low"}}}}"#);
        assert_eq!(thinking(&inside), Ok(Some(Thinking::Low)));
        assert_eq!(
            thinking_choice(Some(true), Some("none")),
            Ok(Some(Thinking::Off))
        );
        assert_eq!(
            thinking_choice(Some(false), Some("high")),
            Ok(Some(Thinking::Off))
        );
        for most in ["xhigh", "max"] {
            assert_eq!(thinking_choice(None, Some(most)), Ok(Some(Thinking::Max)));
        }
        assert!(thinking(&format!(r#"{{{chat}, "reasoning_effort": "loud"}}"#)).is_err());
    }

    /// Templates learn what JSON the answer is held to, however the request
    /// says it, and a variable of the request's own wins over that.
    #[test]
    fn templates_see_the_wanted_format() {
        let shown = |more: &str| -> Vec<String> {
            let body = format!(r#"{{"messages": [{{"role": "user", "content": "Hi"}}]{more}}}"#);
            let variables = job(&body, Kind::Chat).unwrap().variables;
            let all = variables.iter();
            all.map(|(name, value)| format!("{name}={}", value.to_text()))
                .collect()
        };
        let none: [&str; 0] = [];
        assert_eq!(shown(""), none);
        assert_eq!(shown(r#", "response_format": {"type": "text"}"#), none);
        let object = r#"{"type":"json_object"}"#;
        assert_eq!(
            shown(&format!(r#", "response_format": {object}"#)),
            [format!("response_format={object}")]
        );
        let schema =
            r#"{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"array"}}}"#;
        let wanted = format!("response_format={schema}");
        assert_eq!(
            shown(&format!(r#", "response_format": {schema}"#)),
            [&wanted[..]]
        );
        assert_eq!(
            shown(r#", "json_schema": {"type": "array"}"#),
            [&wanted[..]]
        );
        let own =
            r#", "json_schema": {"type": "array"}, "chat_template_kwargs": {"response_format": 1}"#;
        assert_eq!(shown(own), [&wanted[..], "response_format=1"]);
    }

    #[test]
    fn new_sampling_fields_and_server_defaults_are_read() {
        let body = Json::parse(
            r#"{"prompt": "x", "typical_p": 0.9, "top_n_sigma": 1.5, "mirostat": 2,
                "dry_multiplier": 0.5, "dry_penalty_last_n": -1,
                "dry_sequence_breakers": ["\n"],
                "logit_bias": {"5": -100, "7": 2.5}}"#,
        )
        .unwrap();
        let defaults = SamplerConfig {
            temperature: 1.0,
            top_k: 64,
            ..SamplerConfig::default()
        };
        let job = Job::from_json(&body, Kind::Text, &defaults, Some(42)).unwrap();
        let sampler = &job.options.sampler;
        assert_eq!((sampler.temperature, sampler.top_k), (1.0, 64));
        assert_eq!(
            (sampler.typical_p, sampler.top_n_sigma, sampler.mirostat),
            (0.9, 1.5, 2)
        );
        assert_eq!(sampler.logit_bias, [(5, -100.0), (7, 2.5)]);
        assert_eq!(
            (sampler.dry_multiplier, sampler.dry_penalty_last_n),
            (0.5, usize::MAX)
        );
        assert_eq!(sampler.dry_breakers, ["\n"]);
        assert_eq!(sampler.order, Step::DEFAULT);
        assert_eq!(sampler.seed, 42);
        // llama.cpp's form, where false bans a token.
        let pairs = Json::parse(r#"[[3, false], [4, 1]]"#).unwrap();
        assert_eq!(
            logit_bias(&pairs).unwrap(),
            [(3, f32::NEG_INFINITY), (4, 1.0)]
        );
        assert!(logit_bias(&Json::parse(r#"{"x": 1}"#).unwrap()).is_err());
        let bad = Json::parse(r#"{"prompt": "x", "mirostat": 3}"#).unwrap();
        assert!(Job::from_json(&bad, Kind::Text, &defaults, None).is_err());
    }

    #[test]
    fn samplers_and_a_reasoning_budget_are_read() {
        let chat = |fields: &str| {
            let body = format!(r#"{{"messages": [{{"role": "user", "content": "x"}}], {fields}}}"#);
            job(&body, Kind::Chat).unwrap()
        };
        let asked = chat(r#""samplers": ["top_k", "wishes", "infill", "temperature"]"#);
        let order = [Step::TopK, Step::Infill, Step::Temperature];
        assert_eq!(asked.options.sampler.order, order);
        let asked = chat(r#""reasoning_budget": 100"#);
        assert_eq!(asked.options.reasoning_budget, Some(100));
        assert_eq!(asked.thinking, None);
        // None at all is what the switch for thinking does.
        let asked = chat(r#""thinking_budget_tokens": 0"#);
        assert_eq!(asked.thinking, Some(Thinking::Off));
        assert_eq!(
            chat(r#""reasoning_budget": -1"#).options.reasoning_budget,
            None
        );
    }

    #[test]
    fn a_chat_request_is_read() {
        let job = job(
            r#"{"model":"x","messages":[{"role":"system","content":"s"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}],
                "max_tokens":32,"temperature":0,"top_p":0.5,"seed":7,"stop":["END","X"],"stream":true,
                "frequency_penalty":0.5,"presence_penalty":0.25,
                "stream_options":{"include_usage":true},"unknown":1}"#,
            Kind::Chat,
        )
        .unwrap();
        let Input::Chat(messages) = &job.input else {
            panic!("expected a chat")
        };
        assert_eq!(messages[0], Message::new(Role::System, "s"));
        assert_eq!(messages[1], Message::new(Role::User, "ab"));
        assert_eq!(job.options.max_tokens, 32);
        assert_eq!(job.options.sampler.temperature, 0.0);
        assert_eq!(job.options.sampler.top_p, 0.5);
        assert_eq!(job.options.sampler.seed, 7);
        assert_eq!(job.options.sampler.frequency_penalty, 0.5);
        assert_eq!(job.options.sampler.presence_penalty, 0.25);
        assert_eq!(job.options.stop, ["END", "X"]);
        assert_eq!(job.count, 1);
        assert!(job.stream && job.include_usage);
    }

    #[test]
    fn probabilities_are_asked_for_in_each_endpoints_way() {
        let asked = |body: &str, kind: Kind| job(body, kind).map(|job| job.options.probabilities);
        let chat = |fields: &str| {
            let body = format!(r#"{{"messages": [{{"role": "user", "content": "x"}}]{fields}}}"#);
            asked(&body, Kind::Chat)
        };
        assert_eq!(chat(""), Ok(None));
        assert_eq!(chat(r#", "logprobs": false, "top_logprobs": 3"#), Ok(None));
        assert_eq!(chat(r#", "logprobs": true"#), Ok(Some(0)));
        assert_eq!(
            chat(r#", "logprobs": true, "top_logprobs": 5"#),
            Ok(Some(5))
        );
        assert!(chat(r#", "logprobs": true, "top_logprobs": 5000"#).is_err());
        assert_eq!(chat(r#", "n_probs": 4"#), Ok(Some(4)));
        let text = |fields: &str| asked(&format!(r#"{{"prompt": "x"{fields}}}"#), Kind::Text);
        assert_eq!(text(""), Ok(None));
        assert_eq!(text(r#", "logprobs": null"#), Ok(None));
        assert_eq!(text(r#", "logprobs": 2"#), Ok(Some(2)));
        assert_eq!(text(r#", "logprobs": 0"#), Ok(Some(0)));
        assert!(text(r#", "logprobs": -1"#).is_err());
        let echo = job(r#"{"prompt": "x", "echo": true}"#, Kind::Text).unwrap();
        assert!(echo.echo);
    }

    #[test]
    fn tools_and_calls_are_read() {
        let body = r#"{"messages": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": null, "reasoning_content": "hm", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "g", "arguments": {"y": 1}}}]},
            {"role": "tool", "tool_call_id": "a", "content": "done"}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "parallel_tool_calls": false, "tool_choice": CHOICE}"#;
        let with = |choice: &str| job(&body.replace("CHOICE", choice), Kind::Chat);
        let read = with("\"auto\"").unwrap();
        let Input::Chat(messages) = &read.input else {
            panic!("expected a chat")
        };
        assert_eq!(messages[1].reasoning, "hm");
        assert_eq!(messages[1].tool_calls.len(), 2);
        assert_eq!(messages[1].tool_calls[1].arguments, "{\"y\":1}");
        assert_eq!(
            (messages[2].role, &messages[2].tool_call_id[..]),
            (Role::Tool, "a")
        );
        assert_eq!((read.tools.len(), read.parallel_calls), (1, false));
        for (choice, expected) in [
            ("null", ToolChoice::Auto),
            ("\"none\"", ToolChoice::None),
            ("\"required\"", ToolChoice::Required),
            (
                r#"{"type": "function", "function": {"name": "f"}}"#,
                ToolChoice::Named("f".to_string()),
            ),
        ] {
            assert_eq!(with(choice).unwrap().tool_choice, expected);
        }
        assert!(with("\"maybe\"").is_err());
        assert!(with(r#"{"type": "function", "function": {"name": "g"}}"#).is_err());
        let call = |name: &str| ToolCall {
            id: String::new(),
            name: name.to_string(),
            arguments: "{}".to_string(),
        };
        let calls = ["f", "f", "g"].map(call);
        let mut named = with(r#"{"type": "function", "name": "f"}"#).unwrap();
        assert_eq!(named.allowed_calls(&calls).len(), 1);
        named.parallel_calls = true;
        assert_eq!(named.allowed_calls(&calls).len(), 2);
        named.tool_choice = ToolChoice::Auto;
        assert_eq!(named.allowed_calls(&calls).len(), 3);
        assert_eq!(named.allowed_calls(&[]).len(), 0);
        // Some of the tools, as both of OpenAI's APIs say it.
        for (name, count) in [("f", 1), ("g", 0)] {
            let tool = format!(r#""tools": [{{"type": "function", "name": "{name}"}}]"#);
            let flat = format!(r#"{{"type": "allowed_tools", "mode": "required", {tool}}}"#);
            let nested = format!(
                r#"{{"type": "allowed_tools", "allowed_tools": {{"mode": "auto", {}}}}}"#,
                tool.replace("\"name\"", "\"function\": {\"name\"")
                    .replace("}]", "}}]")
            );
            let read = with(&flat).unwrap();
            assert_eq!(
                (read.tools.len(), read.tool_choice),
                (count, ToolChoice::Required)
            );
            let read = with(&nested).unwrap();
            assert_eq!(
                (read.tools.len(), read.tool_choice),
                (count, ToolChoice::Auto)
            );
        }
        assert!(with(r#"{"type": "allowed_tools"}"#).is_err());
        let bad = r#"{"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "x"}]}"#;
        assert!(job(bad, Kind::Chat).is_err());
    }

    #[test]
    fn defaults_apply_to_missing_fields() {
        let job = job(
            r#"{"prompt":"Once","stop":"\n","max_completion_tokens":5}"#,
            Kind::Text,
        )
        .unwrap();
        let Input::Text(prompt) = &job.input else {
            panic!("expected text")
        };
        assert_eq!(prompt, "Once");
        assert_eq!(job.options.stop, ["\n"]);
        assert_eq!(job.options.max_tokens, 5);
        assert_eq!(job.options.sampler.top_k, SamplerConfig::default().top_k);
        assert!(!job.stream && !job.include_usage);
    }

    #[test]
    fn bad_requests_explain_themselves() {
        assert!(job(r#"{}"#, Kind::Chat).unwrap_err().contains("messages"));
        assert!(job(r#"{"messages":[]}"#, Kind::Chat).is_err());
        assert!(
            job(r#"{"messages":[{"content":"x"}]}"#, Kind::Chat)
                .unwrap_err()
                .contains("role")
        );
        assert!(
            job(
                r#"{"messages":[{"role":"critic","content":"x"}]}"#,
                Kind::Chat
            )
            .unwrap_err()
            .contains("critic")
        );
        assert!(
            job(
                r#"{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}"#,
                Kind::Chat
            )
            .is_err()
        );
        assert!(job(r#"{"prompt":7}"#, Kind::Text).is_err());
        assert!(job(r#"{"prompt":["a","b"]}"#, Kind::Text).is_err());
    }

    /// The jobs of a plain completion.
    fn jobs(body: &str) -> Result<Vec<Job>, String> {
        let body = Json::parse(body).unwrap();
        Job::each_from_json(&body, Kind::Text, &SamplerConfig::default(), None)
    }

    #[test]
    fn prompts_are_texts_tokens_or_both() {
        let text = |text: &str| Part::Text(text.to_string());
        let inputs = |body: &str| -> Vec<Input> {
            let jobs = jobs(&format!(r#"{{"prompt": {body}}}"#)).unwrap();
            jobs.into_iter().map(|job| job.input).collect()
        };
        let plain = |text: &str| Input::Text(text.to_string());
        assert_eq!(inputs(r#""a""#), [plain("a")]);
        assert_eq!(inputs(r#"["a", "b"]"#), [plain("a"), plain("b")]);
        // Tokens in a list make it one prompt.
        let tokens = Input::Mixed(vec![Part::Token(5), Part::Token(6)]);
        assert_eq!(inputs("[5, 6]"), std::slice::from_ref(&tokens));
        let mixed = Input::Mixed(vec![text("a"), Part::Token(5), text("b")]);
        assert_eq!(inputs(r#"["a", 5, "b"]"#), std::slice::from_ref(&mixed));
        assert_eq!(
            inputs(r#"[[5, 6], "a", ["a", 5, "b"], {"prompt_string": "c"}]"#),
            [tokens, plain("a"), mixed, plain("c")]
        );
        for bad in [
            r#"[]"#,
            r#"7"#,
            r#"[[]]"#,
            r#"[5, -1]"#,
            r#"[5, 1.5]"#,
            r#"[5, null]"#,
        ] {
            assert!(jobs(&format!(r#"{{"prompt": {bad}}}"#)).is_err(), "{bad}");
        }
        assert!(jobs("{}").unwrap_err().contains("missing"));
        // Each prompt has the request's options.
        let both = jobs(r#"{"prompt": ["a", "b"], "n_predict": 3, "n": 2}"#).unwrap();
        assert!(
            both.iter()
                .all(|job| (job.options.max_tokens, job.count) == (3, 2))
        );
        // OpenAI's suffix makes a gap of a text.
        let gap = jobs(r#"{"prompt": "a", "suffix": "b"}"#).unwrap();
        let Input::Gap(gap) = &gap[0].input else {
            panic!("expected a gap")
        };
        assert_eq!((gap.before.as_str(), gap.after.as_str()), ("a", "b"));
        assert!(jobs(r#"{"prompt": [5, 6], "suffix": "b"}"#).is_err());
    }

    #[test]
    fn gaps_in_code_are_read() {
        let infill =
            |body: &str| Job::infill(&Json::parse(body).unwrap(), &SamplerConfig::default(), None);
        let job = infill(
            r#"{"input_prefix": "a", "input_suffix": "b", "prompt": "c", "n_predict": 9,
                "input_extra": [{"filename": "x.py", "text": "d"}, {"text": "e"}]}"#,
        )
        .unwrap();
        let other = |name: &str, text: &str| (name.to_string(), text.to_string());
        let gap = Gap {
            before: "a".to_string(),
            after: "b".to_string(),
            begun: "c".to_string(),
            others: vec![other("x.py", "d"), other("tmp", "e")],
            suffix_first: false,
        };
        assert_eq!(job.input, Input::Gap(gap));
        assert_eq!(job.options.max_tokens, 9);
        for bad in [
            r#"{"input_prefix": "a"}"#,
            r#"{"input_suffix": "b"}"#,
            r#"{"input_prefix": "a", "input_suffix": 7}"#,
            r#"{"input_prefix": "a", "input_suffix": "b", "input_extra": ["c"]}"#,
            r#"{"input_prefix": "a", "input_suffix": "b", "input_extra": "c"}"#,
        ] {
            assert!(infill(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn scales_of_adapters_are_read() {
        let read = |lora: &str| jobs(&format!(r#"{{"prompt": "x", "lora": {lora}}}"#));
        let of = |lora: &str| read(lora).unwrap().remove(0).lora;
        assert_eq!(
            of(r#"[{"id": 1, "scale": 0.5}, {"id": 0, "scale": -1}]"#),
            [(1, 0.5), (0, -1.0)]
        );
        assert_eq!((of("[]"), of("null")), (Vec::new(), Vec::new()));
        for bad in [
            r#"{"id": 0, "scale": 1}"#,
            r#"[{"id": 0}]"#,
            r#"[{"scale": 1}]"#,
            r#"[{"id": -1, "scale": 1}]"#,
            r#"[{"id": 0, "scale": "1"}]"#,
            r#"[0.5]"#,
            r#""all""#,
        ] {
            let error = read(bad).unwrap_err();
            assert!(error.contains("'lora'"), "{bad}: {error}");
        }
        // A model without adapters has none to scale.
        let none = Adapters::default();
        assert_eq!(scales(&none, &[]).unwrap()[..], []);
        assert!(scales(&none, &[(0, 1.0)]).is_err());
    }

    #[test]
    fn fields_of_llama_cpps_own_are_read() {
        let read = |fields: &str| {
            jobs(&format!(r#"{{"prompt": "x"{fields}}}"#))
                .unwrap()
                .remove(0)
        };
        let job = read("");
        assert_eq!((job.slot, job.keep, job.ignore_end), (None, None, None));
        let options = job.options;
        assert!(!options.fresh && !options.ids && !options.prompt_only);
        assert_eq!((options.indent, options.time_limit), (0, None));
        assert_eq!((job.repeatable, options.exact), (None, false));

        let job = read(
            r#", "id_slot": 2, "n_keep": 5, "ignore_eos": true, "cache_prompt": false,
                "return_tokens": true, "n_indent": 4, "t_max_predict_ms": 250"#,
        );
        assert_eq!(
            (job.slot, job.keep, job.ignore_end),
            (Some(2), Some(5), Some(true))
        );
        let options = job.options;
        assert!(options.fresh && options.ids);
        let limit = Some(Duration::from_millis(250));
        assert_eq!((options.indent, options.time_limit), (4, limit));

        // Below zero has a meaning of its own for each of them.
        let job = read(
            r#", "id_slot": -1, "n_keep": -1, "n_predict": -1, "t_max_predict_ms": -1,
                "top_k": -1, "repeat_last_n": -1, "dry_penalty_last_n": -1, "seed": -1"#,
        );
        assert_eq!((job.slot, job.keep), (None, Some(usize::MAX)));
        let options = job.options;
        assert_eq!((options.max_tokens, options.time_limit), (0, None));
        let sampler = options.sampler;
        assert_eq!((sampler.top_k, sampler.repeat_last_n), (0, usize::MAX));
        assert_eq!(sampler.dry_penalty_last_n, usize::MAX);

        // One that is the same every time has a seed that is.
        for (fields, repeatable, seed) in [
            (r#", "repeatable": true"#, true, Some(0)),
            (r#", "repeatable": true, "seed": 7"#, true, Some(7)),
            (r#", "repeatable": true, "seed": -1"#, true, Some(0)),
            (r#", "repeatable": false"#, false, None),
        ] {
            let job = read(fields);
            assert_eq!(job.repeatable, Some(repeatable), "{fields}");
            assert_eq!(job.options.exact, repeatable, "{fields}");
            let of_job = job.options.sampler.seed;
            assert!(seed.map_or(of_job > 7, |seed| of_job == seed), "{fields}");
        }

        // A grammar may wait for tokens and words.
        let lazy = r#", "grammar": "root ::= [a-z]", "grammar_lazy": true"#;
        let triggers = r#""grammar_triggers": [{"type": 0, "value": "{", "token": 9},
            {"type": 1, "value": "call:"}]"#;
        let shown = r#""preserved_tokens": ["<a>", "<b>"]"#;
        let options = read(&format!("{lazy}, {triggers}, {shown}")).options;
        let word = Trigger::Word("call:".to_string());
        assert_eq!(options.triggers, [Trigger::Token(9), word]);
        assert_eq!(options.shown, ["<a>", "<b>"]);
        // They mean nothing without the switch, or without a grammar.
        let ready = lazy.replace("true", "false");
        assert!(
            read(&format!("{ready}, {triggers}"))
                .options
                .triggers
                .is_empty()
        );
        assert!(
            read(r#", "grammar_lazy": true"#)
                .options
                .triggers
                .is_empty()
        );
        for wrong in [
            "[]",
            "[7]",
            r#"[{"type": 2, "value": "a+"}]"#,
            r#"[{"type": 1, "value": ""}]"#,
        ] {
            let body = format!(r#"{{"prompt": "x"{lazy}, "grammar_triggers": {wrong}}}"#);
            assert!(jobs(&body).is_err(), "{wrong}");
        }

        // Its name for the limit goes first, and none of a prompt only reads
        // it.
        let job = read(r#", "n_predict": 3, "max_tokens": 9"#);
        assert_eq!(job.options.max_tokens, 3);
        for zero in [r#", "n_predict": 0"#, r#", "max_tokens": 0"#] {
            assert!(read(zero).options.prompt_only);
        }
    }

    #[test]
    fn sounds_are_read_from_messages() {
        let wav = base64(&crate::audio::wav::write(&[0.5, -0.5], 16_000));
        let pcm = base64(&crate::audio::wav::pcm16(&[0.25, 0.0, -0.25]));
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":[
            {{"type":"text","text":"What is it? "}},
            {{"type":"input_audio","input_audio":{{"data":"{wav}","format":"wav"}}}},
            {{"type":"input_audio","input_audio":{{"data":"data:audio/pcm;base64,{pcm}",
              "format":"PCM16"}}}}]}}]}}"#
        );
        let job = job(&body, Kind::Chat).unwrap();
        let sound = |file: &File| match file {
            File::Sound(sound) => (sound.rate, sound.samples.len()),
            File::Image(_) => panic!("a sound"),
        };
        let sounds: Vec<(u32, usize)> = job.files.iter().map(sound).collect();
        assert_eq!(sounds, [(16_000, 2), (24_000, 3)]);
        let Input::Chat(messages) = &job.input else {
            panic!("a chat")
        };
        assert_eq!(messages[0].content, "What is it? <__media__><__media__>");
        for bad in [
            format!(r#"{{"type":"input_audio","input_audio":{{"data":"{wav}","format":"mp3"}}}}"#),
            r#"{"type":"input_audio","input_audio":{"data":"UklGRg=="}}"#.to_string(),
            r#"{"type":"input_audio","input_audio":{"data":"*$%"}}"#.to_string(),
            r#"{"type":"input_audio"}"#.to_string(),
        ] {
            let body = format!(r#"{{"messages":[{{"role":"user","content":[{bad}]}}]}}"#);
            assert!(super::tests::job(&body, Kind::Chat).is_err(), "{bad}");
        }
        // Base64 with and without padding, and with line ends.
        assert_eq!(from_base64("aGk=").unwrap(), b"hi");
        assert_eq!(from_base64("aGk").unwrap(), b"hi");
        assert_eq!(from_base64("aG\nk=").unwrap(), b"hi");
        assert_eq!(from_base64("_-8=").unwrap(), [0xFF, 0xEF]);
        assert!(from_base64("a?").is_none());
    }

    #[test]
    fn images_are_read_from_messages() {
        let wav = base64(&crate::audio::wav::write(&[0.5, -0.5], 16_000));
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":[
            {{"type":"text","text":"Which? "}},
            {{"type":"image_url","image_url":{{"url":"data:image/png;base64,iVBORw=="}}}},
            {{"type":"input_audio","input_audio":{{"data":"{wav}"}}}},
            {{"type":"image_url","image_url":"AAEC"}},
            {{"type":"text","text":" Say."}}]}}]}}"#
        );
        let job = job(&body, Kind::Chat).unwrap();
        let [first, sound, last] = &job.files[..] else {
            panic!("three files")
        };
        assert_eq!(*first, File::Image(vec![0x89, b'P', b'N', b'G']));
        assert_eq!(sound.kind(), MediaKind::Sound);
        assert_eq!(*last, File::Image(vec![0, 1, 2]));
        let Input::Chat(messages) = &job.input else {
            panic!("a chat")
        };
        let marks = "<__media__>".repeat(3);
        assert_eq!(messages[0].content, format!("Which? {marks} Say."));
        // Images are sent, not fetched, and they are base64.
        for bad in [
            r#"{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}"#,
            r#"{"type":"image_url","image_url":{"url":"file:///a.png"}}"#,
            r#"{"type":"image_url","image_url":{"url":"data:text/plain;base64,AAEC"}}"#,
            r#"{"type":"image_url","image_url":{"url":"data:image/png,AAEC"}}"#,
            r#"{"type":"image_url","image_url":{"url":"*$%"}}"#,
            r#"{"type":"image_url","image_url":{"url":""}}"#,
        ] {
            let body = format!(r#"{{"messages":[{{"role":"user","content":[{bad}]}}]}}"#);
            assert!(super::tests::job(&body, Kind::Chat).is_err(), "{bad}");
        }
    }

    #[test]
    fn media_marks_become_the_markers_of_attachments() {
        use crate::chat::Template;
        use crate::media::Piece;
        use crate::model::{Layout, Media};
        let tiny = crate::testing::TinyModel::new("llama", crate::tensor::TensorType::F32);
        let model = Model::from_bytes(tiny.build()).unwrap();
        let format = Format::built_in(Template::ChatMl, None);
        let width = model.config().n_embd;
        let media = Media::new(vec![0.5; 2 * width], width, Layout::Line, 3).unwrap();
        let attachment = Attachment::new(vec![Piece::Media(Arc::new(media))]);
        let overflow = Overflow::default();
        let body = r#"{"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"AAEC"}},
            {"type":"text","text":"w1 w2"}]}]}"#;
        let prompt = |attachments: &[Attachment]| {
            let mut job = job(body, Kind::Chat).unwrap();
            job.prompt_with(&model, Some(&format), 64, overflow, None, attachments)
        };
        let made = prompt(std::slice::from_ref(&attachment)).unwrap();
        assert_eq!(made.media().len(), 1);
        assert!(made.is_whole());
        // Those that come beside a request go where it says, and else before the
        // last question.
        let beside = |body: &str, count: usize| {
            let mut job = super::tests::job(body, Kind::Chat).unwrap();
            job.make_places(count);
            let Input::Chat(messages) = job.input else {
                panic!("a chat")
            };
            messages.into_iter().map(|m| m.content).collect::<Vec<_>>()
        };
        let chat = r#"{"messages":[{"role":"user","content":"a <__media__> b"},
            {"role":"assistant","content":"c"},{"role":"user","content":"d"},
            {"role":"assistant","content":"e"}]}"#;
        assert_eq!(beside(chat, 1), ["a <__media__> b", "c", "d", "e"]);
        let two = "<__media__><__media__>d";
        assert_eq!(beside(chat, 3), ["a <__media__> b", "c", two, "e"]);
        // A file too many, or too few, is refused.
        assert!(prompt(&[attachment.clone(), attachment]).is_err());
        assert!(prompt(&[]).is_err());
        // Without the encoders, a job with images has no prompt.
        let mut job = job(body, Kind::Chat).unwrap();
        assert!(
            job.prompt(&model, Some(&format), 64, overflow, None)
                .is_err()
        );
    }
}
