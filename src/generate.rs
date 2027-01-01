//! The generation loop: prompt in, text out.
//!
//! [`run`] is the short way to use the engine. It brings a session's context
//! in line with a prompt, then samples tokens and hands their text to a
//! callback until the model finishes, a limit is reached or the callback
//! asks to stop.
//!
//! The context is reused between calls. When a new prompt starts with the
//! tokens already in the session, as every turn of a chat does, only the new
//! part is evaluated.
//!
//! A prompt may hold images and sounds (see [`media`]). A
//! message holds each as the marker of its [`Attachment`], and
//! [`chat_prompt`] puts what its encoder made where the marker is.

mod calls;
mod channels;
mod guess;
mod left;
mod marks;
mod rail;
mod record;
mod stream;

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::chat::{Format, Marks, Message, ToolCall};
use crate::error::{Error, Result};
use crate::grammar::Grammar;
use crate::media::{self, Attachment};
use crate::model::{Applied, Kept, Prompt, Session};
use crate::pulse;
use crate::sampler::{Sampler, SamplerConfig, Step};
use crate::tokenizer::Tokenizer;
pub use calls::ToolUse;
use calls::Watcher;
use channels::{Channels, To};
pub(crate) use guess::{Guesser, Source};
use rail::Rail;
pub use record::Record;
pub(crate) use stream::{Flow, TextStream};

/// Tokens guessed ahead, unless [`Options::guess`] says otherwise.
const DEFAULT_GUESS: usize = 15;

/// What generation does when the context window is full.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Overflow {
    /// Keep the start of the context, such as the system prompt, and drop
    /// the oldest tokens after it.
    #[default]
    Middle,
    /// Drop the oldest tokens and slide forward. Only the first token
    /// stays, when it marks the beginning of the text.
    Slide,
    /// End the answer.
    Stop,
}

impl Overflow {
    /// Every choice, for listings.
    pub const ALL: [Overflow; 3] = [Overflow::Middle, Overflow::Slide, Overflow::Stop];

    /// The name of the choice, as given on the command line.
    pub fn name(self) -> &'static str {
        match self {
            Overflow::Middle => "middle",
            Overflow::Slide => "slide",
            Overflow::Stop => "stop",
        }
    }

    /// Looks up a choice by its name.
    pub fn from_name(name: &str) -> Option<Overflow> {
        Overflow::ALL
            .into_iter()
            .find(|choice| choice.name() == name)
    }
}

/// Options for one generation.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Stop after this many tokens. Zero continues until the model ends its
    /// answer or the context is full. Reasoning counts, unless it has a
    /// limit of its own.
    pub max_tokens: usize,
    /// Read the prompt and generate nothing, for an answer that comes later.
    pub prompt_only: bool,
    /// End the model's reasoning after this many tokens, so that its answer
    /// begins. `None` leaves it as long as it is. Only reasoning that is told
    /// from the answer can be ended.
    pub reasoning_budget: Option<usize>,
    /// How tokens are chosen.
    pub sampler: SamplerConfig,
    /// Stop when the output contains any of these strings. The matching
    /// string is not part of the output.
    pub stop: Vec<String>,
    /// Show control tokens in the output instead of hiding them.
    pub show_special: bool,
    /// Control tokens to show all the same, by their text.
    pub shown: Vec<String>,
    /// Tell the model's reasoning from its answer, and leave out the
    /// markers between them. See [`run_tokens_with`].
    pub reasoning: bool,
    /// The marks around the reasoning that the model's template writes
    /// ([`Format::marks`]). Without them only the common ones are known.
    pub marks: Option<Arc<Marks>>,
    /// What to do when the context window is full.
    pub overflow: Overflow,
    /// Tokens at the start of the context that [`Overflow::Middle`] keeps.
    /// `None` keeps the prompt. At most half the window is kept either way.
    pub keep: Option<usize>,
    /// Evaluate up to this many guessed tokens along with the last one, to
    /// generate faster. Guesses come from the grammar, the context and a
    /// draft model if the session has one ([`Session::set_drafter`],
    /// [`Session::use_predictor`]). They are checked, so they never change the
    /// answer. `None` guesses up to 15, and zero none.
    pub guess: Option<usize>,
    /// Report how likely the model found each token of the answer, and this
    /// many of the most likely tokens it chose among. See [`Piece::tokens`].
    pub probabilities: Option<usize>,
    /// The tools the model may call. Calls are not part of the text. They
    /// come with the last piece, as [`Piece::calls`].
    pub tools: Option<Arc<ToolUse>>,
    /// What the answer must look like. Reasoning is free, when it is told
    /// from the answer (see [`reasoning`](Options::reasoning)), unless the
    /// grammar asks for the tokens around it. An answer that the grammar has
    /// nothing to add to ends there.
    pub grammar: Option<Arc<Grammar>>,
    /// What the grammar waits for. The answer is free until one of these is
    /// written, and follows the grammar from the start of it. With none, the
    /// grammar holds from the start.
    pub triggers: Vec<Trigger>,
    /// Read all of the prompt, also what the context holds of it. The last
    /// tokens of a prompt that is mostly there are computed a few at a time,
    /// with sums that end in other digits, so only this gives a prompt the
    /// same answer every time.
    pub fresh: bool,
    /// Give a prompt the same answer every time, and still leave out what the
    /// context holds of it where that changes no digit: whole batches from the
    /// start, read as this prompt would be.
    pub exact: bool,
    /// Where the tokens of the answer are kept as they are written. Those that
    /// are in it already, from an earlier run of the same request that broke
    /// off, are gone through again, several at a time, and the answer goes on
    /// after them. All of its text is reported, that of an earlier run too.
    pub record: Option<Arc<Record>>,
    /// Where the context is kept while the answer is made. What an earlier run
    /// of the same request left there is gone on from, without reading the
    /// prompt or the answer again. Not with a model whose encoder reads the
    /// prompt. With [`probabilities`](Options::probabilities), it is kept while
    /// the prompt is read and no longer.
    pub kept: Option<Arc<Kept>>,
    /// End the answer where a line after its first begins with fewer blanks
    /// than this, for filling in code that is indented.
    pub indent: usize,
    /// End the answer at the first line that is done after this long.
    pub time_limit: Option<Duration>,
    /// Report the tokens of the answer, as [`Piece::ids`].
    pub ids: bool,
    /// Report the tokens that have no text with the others, as llama.cpp's own
    /// API does: control tokens, and the one that ends the answer, which is
    /// counted then.
    pub every: bool,
    /// Report the probabilities as they were after the sampling steps, when
    /// the token was drawn, and not as the model gave them.
    pub drawn: bool,
}

/// What a grammar may wait for, see [`Options::triggers`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Trigger {
    /// The token with this number.
    Token(u32),
    /// This text, wherever its tokens begin and end. The text of control
    /// tokens counts.
    Word(String),
}

/// A piece of generated text.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece<'a> {
    pub text: &'a str,
    /// Whether it belongs to the model's reasoning rather than its answer.
    pub reasoning: bool,
    /// The tokens written since the piece before, when
    /// [`Options::probabilities`] asks for them. Text is held back until its
    /// characters are whole and it is clear of a stop string, so they may
    /// end a little behind or ahead of the text. Reasoning has none.
    pub tokens: &'a [Choice],
    /// The tools the model calls, in the last piece of an answer that does. If
    /// the answer broke off in one, its arguments do so too, and the end is not
    /// [`Finish::Calls`].
    pub calls: &'a [ToolCall],
    /// Where [`ToolUse::live`] asks for it, the calls so far each time there is
    /// more of them. The arguments of the last are the beginning of a JSON
    /// text, which only grows.
    pub begun: &'a [ToolCall],
    /// The tokens written since the piece before, when [`Options::ids`] asks
    /// for them, reasoning and all. The last piece may have no text, and the
    /// tokens that made none, such as those of a stop string.
    pub ids: &'a [u32],
    /// What the model says between its tokens, where it speaks as it writes
    /// (see [`Voice::reply`](crate::speech::Voice::reply)). A piece of sound
    /// has no text.
    pub samples: &'a [f32],
}

impl<'a> Piece<'a> {
    /// A piece of text alone.
    fn text(text: &'a str, reasoning: bool) -> Piece<'a> {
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

    /// A piece of sound.
    fn sound(samples: &'a [f32]) -> Piece<'a> {
        Piece {
            samples,
            ..Piece::text("", false)
        }
    }
}

/// What a model makes between the tokens of its answer that is no text: the
/// frames of speech of one that speaks as it writes (`speech/reply.rs`). The
/// loop tells it of every token, and hands over to it where a frame is next.
pub(crate) trait Aside {
    /// The token that the answer opens with, where it is not the model's to
    /// pick. It is no part of the text, and does not count.
    fn opening(&self) -> Option<u32>;

    /// Whether `token` ends the answer. `None` for one that this knows nothing
    /// of.
    fn ends(&self, token: u32) -> Option<bool>;

    /// Takes note of a token of the answer.
    fn wrote(&mut self, token: u32);

    /// Whether the next thing the model makes is not a token.
    fn is_next(&self) -> bool;

    /// Has `session` read `token`, the last one of the answer, and then what
    /// this makes, up to `most` rows, until a token is next. The session has
    /// the logits for it then. `hear` gets the sound, and false from it stops.
    /// Returns how many rows it made, and why the answer ends if it does.
    fn run(
        &mut self,
        session: &mut Session,
        token: u32,
        most: usize,
        hear: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<(usize, Option<Finish>)>;

    /// The sound that is left once the answer is over.
    fn rest(&mut self) -> Result<Vec<f32>>;
}

/// A token, and how likely the model found it, before any sampling setting
/// had a say, unless [`Options::drawn`] asks for the odds after them.
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub token: u32,
    /// The natural logarithm of its probability.
    pub log_probability: f32,
    /// The most likely tokens and theirs, best first.
    pub top: Vec<(u32, f32)>,
}

impl Choice {
    /// Reads off `logits` how likely `token` is, and the `top` most likely
    /// tokens.
    pub fn new(logits: &[f32], token: u32, top: usize) -> Choice {
        // The best token's probability says what the others divide by. It is
        // the only one taken from the softmax, which rounds small ones to
        // nothing.
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probabilities = logits.to_vec();
        crate::kernels::best().softmax(&mut probabilities);
        let best = probabilities.iter().copied().fold(0.0, f32::max).ln();
        let log_probability = |logit: f32| logit - max + best;
        // The best so far, in order.
        let mut best: Vec<(u32, f32)> = Vec::with_capacity(top + 1);
        for (token, &logit) in logits.iter().enumerate() {
            if best.len() < top || best.last().is_some_and(|&(_, least)| logit > least) {
                let at = best.partition_point(|&(_, other)| other >= logit);
                best.insert(at, (token as u32, logit));
                best.truncate(top);
            }
        }
        Choice {
            token,
            log_probability: logits
                .get(token as usize)
                .map_or(f32::NEG_INFINITY, |&logit| log_probability(logit)),
            top: best
                .into_iter()
                .map(|(token, logit)| (token, log_probability(logit)))
                .collect(),
        }
    }
}

/// How likely `token` was that the sampler picked, as the options want it.
fn chosen(options: &Options, sampler: &Sampler, logits: &[f32], token: u32, top: usize) -> Choice {
    match options.drawn {
        true => sampler.choice(token, top),
        false => Choice::new(logits, token, top),
    }
}

/// Why a generation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// The model produced an end token.
    End,
    /// The token limit was reached.
    Length,
    /// A stop string appeared.
    Stop,
    /// The context window is full.
    Context,
    /// The callback asked to stop.
    Canceled,
    /// The model called tools.
    Calls,
}

/// What a generation did.
#[derive(Clone, Copy, Debug)]
pub struct Stats {
    /// Tokens in the prompt.
    pub prompt_tokens: usize,
    /// Prompt tokens that were already in the context and not re-evaluated.
    pub reused_tokens: usize,
    /// Time spent evaluating the prompt.
    pub prompt_time: Duration,
    /// Tokens generated.
    pub generated_tokens: usize,
    /// How many of those are the model's reasoning.
    pub reasoning_tokens: usize,
    /// Time spent generating.
    pub generate_time: Duration,
    /// Tokens that were guessed ahead, and how many of them were right. See
    /// [`Options::guess`].
    pub guessed_tokens: usize,
    pub accepted_tokens: usize,
    /// Why the generation ended.
    pub finish: Finish,
    /// The string that ended it with [`Finish::Stop`], as its place in
    /// [`Options::stop`].
    pub stop: Option<usize>,
    /// Tokens in the context when the generation ended: the prompt and the
    /// answer, as far as the session holds them.
    pub context_tokens: usize,
    /// Size of the context window in tokens.
    pub context_size: usize,
    /// Tokens dropped from the context to make room, from the prompt or
    /// while generating.
    pub dropped_tokens: usize,
    /// Bytes of memory the context holds, for the key/value cache and any
    /// other per-token state.
    pub context_bytes: usize,
}

impl Stats {
    /// Prompt tokens evaluated per second.
    pub fn prompt_speed(&self) -> f64 {
        rate(self.prompt_tokens - self.reused_tokens, self.prompt_time)
    }

    /// Tokens generated per second.
    pub fn generate_speed(&self) -> f64 {
        rate(self.generated_tokens, self.generate_time)
    }

    /// The share of the context window in use, from 0 to 1.
    pub fn context_used(&self) -> f64 {
        if self.context_size == 0 {
            0.0
        } else {
            (self.context_tokens as f64 / self.context_size as f64).min(1.0)
        }
    }
}

fn rate(count: usize, time: Duration) -> f64 {
    if time.is_zero() {
        0.0
    } else {
        count as f64 / time.as_secs_f64()
    }
}

/// Completes `prompt` as plain text.
///
/// `on_text` receives each piece of output as it is produced, and returns
/// `false` to stop early.
pub fn run(
    session: &mut Session,
    prompt: &str,
    options: &Options,
    on_text: impl FnMut(&str) -> bool,
) -> Result<Stats> {
    let tokens = session.model().tokenizer().encode(prompt, true, true);
    run_tokens(session, &tokens, options, on_text)
}

/// Answers a conversation, written in `format`.
pub fn chat(
    session: &mut Session,
    format: &Format,
    messages: &[Message],
    options: &Options,
    on_text: impl FnMut(&str) -> bool,
) -> Result<Stats> {
    let tokens = chat_tokens(session.model().tokenizer(), format, messages)?;
    run_tokens(session, &tokens, options, on_text)
}

/// The tokens of a conversation that ends with an open assistant turn.
pub fn chat_tokens(
    tokenizer: &Tokenizer,
    format: &Format,
    messages: &[Message],
) -> Result<Vec<u32>> {
    Ok(chat_prompt(tokenizer, format, messages, &[])?
        .tokens()
        .to_vec())
}

/// The prompt of a conversation that ends with an open assistant turn, whose
/// messages hold the markers of `attachments` where they go. Each marker
/// becomes what its attachment's encoder made: rows of media, and the markup
/// around them.
pub fn chat_prompt(
    tokenizer: &Tokenizer,
    format: &Format,
    messages: &[Message],
    attachments: &[Attachment],
) -> Result<Prompt> {
    let eos = tokenizer
        .eos()
        .map(|token| tokenizer.token_text(token))
        .unwrap_or_default();
    let parts = format.render(messages, true, &String::from_utf8_lossy(eos))?;
    let parts: Vec<(&str, bool)> = parts
        .iter()
        .map(|part| (part.text.as_str(), part.markup))
        .collect();
    Ok(media::prompt_of(tokenizer, &parts, attachments, true))
}

/// The prompt of a plain text, with the markers of `attachments` where they
/// go. Those that are not in the text go before it, as llama.cpp's command
/// line puts them.
pub fn text_prompt(tokenizer: &Tokenizer, text: &str, attachments: &[Attachment]) -> Prompt {
    let text = media::with_markers(text, attachments);
    media::prompt_of(tokenizer, &[(&text, true)], attachments, true)
}

/// Like [`chat_tokens`], for a conversation that may have outgrown the
/// context window.
///
/// Drops the oldest turns until the prompt leaves `reserve` tokens of room
/// in a window of `n_ctx`. System messages and the newest message are always
/// kept. Returns the tokens and the number of messages dropped.
pub fn chat_tokens_fitting(
    tokenizer: &Tokenizer,
    format: &Format,
    messages: &[Message],
    n_ctx: usize,
    reserve: usize,
    overflow: Overflow,
) -> Result<(Vec<u32>, usize)> {
    let fitting = chat_prompt_fitting(tokenizer, format, messages, &[], n_ctx, reserve, overflow);
    fitting.map(|(prompt, dropped)| (prompt.tokens().to_vec(), dropped))
}

/// Like [`chat_tokens_fitting`], for a conversation with attachments. The
/// attachments of messages that are dropped are left out with them.
pub fn chat_prompt_fitting(
    tokenizer: &Tokenizer,
    format: &Format,
    messages: &[Message],
    attachments: &[Attachment],
    n_ctx: usize,
    reserve: usize,
    overflow: Overflow,
) -> Result<(Prompt, usize)> {
    use crate::chat::Role;
    let mut kept: Vec<Message> = messages.to_vec();
    loop {
        let tokens = chat_prompt(tokenizer, format, &kept, attachments)?;
        if tokens.len() + reserve <= n_ctx {
            return Ok((tokens, messages.len() - kept.len()));
        }
        // The oldest turn, unless it is the only one left. Sliding drops
        // system messages too. The other choices keep them.
        let droppable = kept
            .iter()
            .position(|message| overflow == Overflow::Slide || message.role != Role::System);
        match droppable {
            Some(index) if index + 1 < kept.len() => {
                kept.remove(index);
                // A conversation should not open with half a turn.
                let answers = [Role::Assistant, Role::Tool];
                while kept.get(index).is_some_and(|m| answers.contains(&m.role))
                    && index + 1 < kept.len()
                {
                    kept.remove(index);
                }
            }
            _ => return Ok((tokens, messages.len() - kept.len())),
        }
    }
}

/// How much of a context of `n_ctx` tokens a prompt leaves to an answer that may be longer.
/// A prompt that leaves less loses its oldest tokens, unless the answer ends with the context
/// ([`Overflow::Stop`]).
///
/// It is not much, since what a prompt loses is lost to every answer, and few answers go on
/// until the context is full. Those drop the oldest tokens when they get there.
pub fn room_for_answer(n_ctx: usize) -> usize {
    (n_ctx / 4).min(256)
}

/// The number of tokens a chat prompt spends on its opening: the system
/// messages and the first message of the user. That is the start
/// [`Overflow::Middle`] keeps in a chat, so the model never loses its
/// instructions or the question that began the conversation.
pub fn opening_tokens(
    tokenizer: &Tokenizer,
    format: &Format,
    messages: &[Message],
    prompt: &[u32],
) -> usize {
    opening_places(tokenizer, format, messages, &[], prompt)
}

/// Like [`opening_tokens`], for a conversation with attachments: the places
/// that the opening takes, media included.
pub fn opening_places(
    tokenizer: &Tokenizer,
    format: &Format,
    messages: &[Message],
    attachments: &[Attachment],
    prompt: &[u32],
) -> usize {
    use crate::chat::Role;
    let system = messages
        .iter()
        .take_while(|message| message.role == Role::System)
        .count();
    let first_user = usize::from(messages.get(system).is_some_and(|m| m.role == Role::User));
    if system + first_user == 0 {
        return 0;
    }
    // The opening renders the same in front of any conversation, up to the
    // turn after it.
    match chat_prompt(
        tokenizer,
        format,
        &messages[..system + first_user],
        attachments,
    ) {
        Ok(alone) => {
            let alone = alone.tokens().iter().zip(prompt);
            alone.take_while(|(a, b)| a == b).count()
        }
        Err(_) => 0,
    }
}

/// Holds a call to its grammar, if the model has begun one. `rail` is what
/// holds the output now. A grammar of the answer waits in `answers`.
fn hold(
    watcher: &mut Watcher,
    channels: &Channels,
    model: &crate::Model,
    rail: &mut Option<Rail>,
    answers: &mut Option<Rail>,
) {
    let Some((grammar, begun)) = watcher.guide(channels) else {
        return;
    };
    match Rail::within(grammar, model.token_bytes(), &begun) {
        Some(part) => *answers = rail.replace(part),
        None => watcher.release(channels, false),
    }
}

/// Delivers the text that streams still hold, each with whether it is
/// reasoning, and with it the tokens and ids that wait for a piece.
fn deliver_held(
    streams: [(&mut TextStream<'_>, bool); 2],
    (waiting, ids): (&mut Vec<Choice>, &mut Vec<u32>),
    on_piece: &mut dyn FnMut(Piece<'_>) -> bool,
) {
    for (stream, reasoning) in streams {
        let tokens: &[Choice] = if reasoning { &[] } else { waiting };
        let mut delivered = false;
        stream.finish(&mut |text: &str| {
            delivered = true;
            on_piece(Piece {
                tokens,
                ids,
                ..Piece::text(text, reasoning)
            })
        });
        if delivered {
            ids.clear();
        }
        if delivered && !reasoning {
            waiting.clear();
        }
    }
}

/// Where the protected start of the context ends, for `overflow`. The rest
/// of the context is what may be dropped.
fn kept_start(session: &Session, overflow: Overflow, keep: usize) -> usize {
    let tokens = session.tokens();
    let half = session.n_ctx() / 2;
    let bos = session.model().tokenizer().bos();
    let first_is_bos = usize::from(bos.is_some() && tokens.first().copied() == bos);
    match overflow {
        Overflow::Middle => keep.max(first_is_bos).min(half),
        Overflow::Slide | Overflow::Stop => first_is_bos,
    }
}

/// Generates from a prompt that is already tokenized.
pub fn run_tokens(
    session: &mut Session,
    prompt: &[u32],
    options: &Options,
    mut on_text: impl FnMut(&str) -> bool,
) -> Result<Stats> {
    run_tokens_with(session, prompt, options, |piece| {
        piece.reasoning || on_text(piece.text)
    })
}

/// Like [`run_tokens`], but `on_piece` receives the model's reasoning as
/// well as its answer, each piece marked with which it is.
///
/// With [`Options::reasoning`] set, reasoning is what a model writes
/// between `<think>` and `</think>` (Qwen3, DeepSeek R1), on Gemma 4's
/// thought channel, outside the final channel in OpenAI's Harmony format
/// (gpt-oss), or in Inkling 2's thinking messages. The markers are not
/// output, and stop strings apply to the answer only. Otherwise, or with
/// `show_special` set, nothing is taken apart and everything is answer.
pub fn run_tokens_with(
    session: &mut Session,
    prompt: &[u32],
    options: &Options,
    on_piece: impl FnMut(Piece<'_>) -> bool,
) -> Result<Stats> {
    let prompt = Prompt::from_tokens(prompt.to_vec());
    run_prompt_with(session, &prompt, options, on_piece)
}

/// Like [`run_tokens`], for a prompt that may hold media.
pub fn run_prompt(
    session: &mut Session,
    prompt: &Prompt,
    options: &Options,
    mut on_text: impl FnMut(&str) -> bool,
) -> Result<Stats> {
    run_prompt_with(session, prompt, options, |piece| {
        piece.reasoning || on_text(piece.text)
    })
}

/// Like [`run_tokens_with`], for a prompt that may hold media. A context
/// that already holds the same media, as the next turn of a chat about an
/// image does, does not read it again.
pub fn run_prompt_with(
    session: &mut Session,
    prompt: &Prompt,
    options: &Options,
    mut on_piece: impl FnMut(Piece<'_>) -> bool,
) -> Result<Stats> {
    let result = run_loop(session, prompt, options, None, &mut on_piece);
    // Sessions that share what runs the model need not wait for this one.
    session.rest();
    result
}

/// Like [`run_prompt_with`], for a model that makes more than tokens, which
/// `aside` runs.
pub(crate) fn run_prompt_beside(
    session: &mut Session,
    prompt: &Prompt,
    options: &Options,
    aside: &mut dyn Aside,
    on_piece: &mut dyn FnMut(Piece<'_>) -> bool,
) -> Result<Stats> {
    let options = Options {
        // A guess would run past the place where a token is not next.
        guess: Some(0),
        kept: None,
        ..options.clone()
    };
    let result = run_loop(session, prompt, &options, Some(aside), on_piece);
    session.rest();
    result
}

/// Cuts the context back to what `prompt` shares with it, as far as it was read
/// with the adapters as `applied` has them. Returns how much that is. The last
/// token of a prompt is always evaluated, to get fresh logits. Media is kept
/// whole or not at all.
fn shared_start(
    session: &mut Session,
    prompt: &Prompt,
    applied: &Applied,
    options: &Options,
) -> usize {
    let end = prompt.len() - 1;
    let shared = session
        .tokens()
        .iter()
        .zip(prompt.tokens())
        .take_while(|(have, want)| have == want && !options.fresh)
        .count()
        .min(applied.same(session.applied()))
        .min(end);
    // The last token may be read by itself, and the batch before it ends there.
    let shared = match options.exact {
        true => session.whole(shared, end),
        false => shared,
    };
    session.truncate(prompt.floor(shared));
    // Where embeddings cannot be read again, less of it is left.
    let reused = prompt.floor(session.tokens().len());
    session.truncate(reused);
    // A state that was built again from another place than a batch's start is
    // not what this prompt would leave.
    if options.exact && session.whole(reused, end) != reused {
        session.clear();
        return 0;
    }
    reused
}

/// [`run_prompt_with`], compiled once, whatever the callback.
fn run_loop(
    session: &mut Session,
    prompt: &Prompt,
    options: &Options,
    mut aside: Option<&mut dyn Aside>,
    on_piece: &mut dyn FnMut(Piece<'_>) -> bool,
) -> Result<Stats> {
    if prompt.is_empty() {
        return Err(Error::invalid("the prompt is empty"));
    }
    session.read_evenly(options.exact);
    let model = Arc::clone(session.model());
    let tokenizer = model.tokenizer();
    let mut rail = None;
    if let Some(grammar) = &options.grammar {
        let grammar = model.with_tokens(grammar)?;
        rail = Some(Rail::new(grammar, model.token_bytes()).after(&options.triggers));
    }
    let mut keep = options.keep.unwrap_or(prompt.len());
    let mut dropped = 0;

    // A decoder that attends to a sound reads the text around it alone.
    let decoder_start = model.decoder_start();
    let text;
    let (heard, prompt) = match model.attends_to_media() {
        true => {
            let (media, rest) = prompt.apart()?;
            text = rest;
            (Some(media), &text)
        }
        false => (None, prompt),
    };

    // A prompt too long for the window loses its oldest tokens after the
    // kept start, which leaves room for the answer. One that fits together with
    // the longest answer there may be stays whole. One that an encoder reads
    // does not share the window with the answer.
    let n_ctx = session.n_ctx();
    let reserve = match (decoder_start, options.max_tokens) {
        (Some(_), _) if heard.is_none() => 0,
        (_, 0) => room_for_answer(n_ctx),
        (_, most) => room_for_answer(n_ctx).min(most),
    };
    let cut: Prompt;
    let prompt = if prompt.len() + reserve > n_ctx && options.overflow != Overflow::Stop {
        let first = prompt.tokens().first().copied();
        let head = match options.overflow {
            Overflow::Middle => keep.min(n_ctx / 2),
            _ => usize::from(tokenizer.bos().is_some() && first == tokenizer.bos()),
        };
        let tail = (n_ctx - reserve).saturating_sub(head).max(1);
        // Media that either end goes through is left out whole.
        cut = prompt.cut(head, tail);
        dropped = prompt.len() - cut.len();
        &cut
    } else {
        prompt
    };

    // An adapter that tokens turn on is added from those of the prompt on.
    let start = Instant::now();
    let applied = model.adapters().over(prompt.tokens(), session.adapters());

    // The decoder of a model with an encoder attends to what that made of the
    // prompt or of a sound, unless it was given the same one last. The answer
    // starts from a token that stands for none of it.
    let prompt_tokens = prompt.len() + heard.map_or(0, |media| media.len());
    let mut encoded = None;
    let first;
    let prompt = match decoder_start {
        None => prompt,
        Some(token) => {
            if !prompt.media().is_empty() {
                return Err(Error::unsupported(
                    "media in the prompt of a model whose encoder reads it",
                ));
            }
            let rows: Vec<u32>;
            let source = match heard {
                Some(media) => {
                    rows = media.tokens().collect();
                    &rows[..]
                }
                None => prompt.tokens(),
            };
            let held = session.held(source, &applied);
            let same = session.encoded() == source && held == source.len();
            if !same {
                session.clear();
                session.adapt(applied.clone());
                match heard {
                    Some(media) => session.encode_media(media)?,
                    None => session.encode(source)?,
                }
            }
            encoded = Some(if same { source.len() } else { 0 });
            let mut begin = Prompt::from_tokens(vec![token]);
            if heard.is_some() {
                begin.append(prompt);
            }
            keep = options.keep.unwrap_or(begin.len());
            first = begin;
            &first
        }
    };

    // What an earlier run left of this very answer is all of use.
    let keeps = options.kept.as_ref().filter(|_| decoder_start.is_none());
    let left = keeps.and_then(|kept| left::find(kept, session, prompt, &applied));
    let reused = match &left {
        Some(_) => session.tokens().len().min(prompt.len()),
        None => shared_start(session, prompt, &applied, options),
    };
    session.adapt(applied);
    session.start_prompt();
    pulse::reads(prompt.len(), reused);
    if reused < prompt.len() {
        session.keep_in(keeps.cloned());
        let read = session.eval_prompt(prompt, reused);
        session.keep_in(None);
        read?;
    }
    session.start_answer();
    let prompt_time = start.elapsed();

    let start = Instant::now();
    let mut sampler = Sampler::for_tokenizer(options.sampler.clone(), tokenizer);
    if options.sampler.order.contains(&Step::Infill) {
        sampler = sampler.with_tokens(model.token_bytes());
    }
    // The model does not think before a call that the prompt has begun.
    let is_begun = |tools: &Arc<ToolUse>| !tools.begun.is_empty();
    let marks = options.marks.as_deref();
    let marks = marks.filter(|_| !options.tools.as_ref().is_some_and(is_begun));
    let mut channels = Channels::new(
        tokenizer,
        prompt.tokens(),
        marks,
        options.reasoning && !options.show_special,
    );
    if let Some(rail) = &mut rail {
        rail.look_at(&channels, tokenizer);
    }
    // Reasoning has no stop strings, so its stream only joins characters
    // split across tokens.
    let mut answer = TextStream::new(&options.stop, options.indent);
    let mut thoughts = TextStream::new(&[], 0);
    // Tokens of the answer whose text was not delivered yet.
    let mut waiting: Vec<Choice> = Vec::new();
    // Every token since the last piece that was delivered.
    let mut ids: Vec<u32> = Vec::new();
    let mut stop = None;
    // Whether a line of the answer has ended.
    let mut lines = false;
    let mut watcher = options
        .tools
        .as_ref()
        .map(|tools| Watcher::new(Arc::clone(tools)));
    // The grammar of the answer, while a call is held to its own.
    let mut answers = None;
    // A call that the prompt began is held from the start.
    if let Some(watcher) = &mut watcher {
        hold(watcher, &channels, &model, &mut rail, &mut answers);
    }
    let mut generated = 0;
    // Tokens of reasoning, and what is still to be written to end it.
    let mut reasoned = 0;
    let mut closing: VecDeque<u32> = VecDeque::new();
    let budget = options.reasoning_budget;
    if budget == Some(0) && channels.reasoning() {
        closing.extend(channels.closing(tokenizer));
    }
    // What counts against the limit of tokens.
    let counted = |generated: usize, reasoned: usize| match budget {
        Some(_) => generated - reasoned,
        None => generated,
    };
    // A sampled token is evaluated only when another one is wanted, so the
    // last token of an answer costs nothing. Guesses of what follows it are
    // evaluated with it.
    let mut pending: Option<u32> = aside.as_deref().and_then(Aside::opening);
    if let (Some(aside), Some(token)) = (&mut aside, pending) {
        aside.wrote(token);
    }
    let rows = session.max_rows();
    let most = options.guess.unwrap_or(DEFAULT_GUESS).min(rows - 1);
    let mut guesser = Guesser::new(most, session.cost());
    let mut guesses: Vec<u32> = Vec::new();
    let mut source = Source::Match(0);
    let (mut guessed, mut accepted) = (0, 0);
    let record = options.record.as_deref();
    // Tokens of the answer, as the record counts them.
    let mut written = 0;
    // Those that an earlier run left, of which the context has all but the last.
    let mut known = left.as_ref().map_or(&[][..], |left| &left.tokens);
    // Whether the context is no longer the prompt and the answer.
    let mut slid = false;
    let finish = 'answer: loop {
        let full = options.max_tokens > 0 && counted(generated, reasoned) >= options.max_tokens;
        if full || options.prompt_only {
            break Finish::Length;
        }
        guesses.clear();
        if let Some((_, before)) = known.split_last() {
            // They are like guesses that were evaluated, and all of them right.
            guesses.extend_from_slice(before);
        } else if let Some(token) = pending.take() {
            // How likely the tokens were is not kept, nor what a context dropped.
            let keeps = keeps.filter(|_| !slid && options.probabilities.is_none());
            if let Some(kept) = keeps.filter(|kept| kept.is_due()) {
                kept.save(session, &left::note(prompt.len(), token, &sampler));
            }
            if session.tokens().len() >= session.n_ctx() {
                // Make room by dropping the older half of what may go.
                let len = session.tokens().len();
                let start = kept_start(session, options.overflow, keep);
                if options.overflow == Overflow::Stop || len <= start + 1 {
                    break Finish::Context;
                }
                session.shift(start, (len - start) / 2);
                slid = true;
                dropped += len - session.tokens().len();
                if session.tokens().len() == len {
                    break Finish::Context;
                }
            }
            // No more than the context and the answer have room for. The
            // token after the last guess is one of the answer's as well.
            let room = session.n_ctx() - session.tokens().len() - 1;
            let left = match options.max_tokens {
                0 => usize::MAX,
                max => max - counted(generated, reasoned) - 1,
            };
            // Speech goes up to the next token, whose logits it leaves.
            let mut spoke = false;
            if let Some(aside) = aside.as_deref_mut().filter(|aside| aside.is_next()) {
                let most = left.saturating_add(1);
                let mut hear = |samples: &[f32]| on_piece(Piece::sound(samples));
                let (made, end) = aside.run(session, token, most, &mut hear)?;
                generated += made;
                if let Some(finish) = end {
                    break finish;
                }
                if options.max_tokens > 0 && made >= most {
                    break Finish::Length;
                }
                spoke = true;
            }
            if !spoke {
                // Guesses that would crowd out other sessions cost more than
                // they bring.
                let room = room.min(left).min(session.free_rows() - 1);
                // What was written before needs no other guess.
                let again = record.map(|record| record.after(written, room));
                let again = again.filter(|again| !again.is_empty());
                let room = match again {
                    Some(_) => 0,
                    None => guesser.room(room),
                };
                let certain = rail
                    .as_mut()
                    .filter(|rail| rail.is_part() || channels.answering());
                if let Some(rail) = certain.filter(|_| room > 0) {
                    rail.forced(room, &mut guesses);
                    source = Source::Forced;
                }
                // What ends the reasoning is known, so it runs as one batch.
                if !closing.is_empty() {
                    guesses.extend(closing.iter().take(room));
                    source = Source::Forced;
                }
                if source == Source::Forced {
                    guesses.truncate(guesser.worth(source, guesses.len()));
                }
                if guesses.is_empty() && room > 0 {
                    source = guess::find(session, token, room, &mut guesser, &mut guesses);
                }
                if let Some(again) = again {
                    guesses = again;
                    source = Source::Record;
                }
                // A step is to compute what its tokens would one by one.
                guesses.truncate(session.rows_alike(1 + guesses.len()) - 1);
                // Guesses of a draft model have cost their time already.
                if source != Source::Draft {
                    guesses.truncate(session.ready_rows(1 + guesses.len()) - 1);
                }
                if guesses.is_empty() {
                    // Where the pick depends only on the most likely tokens, a
                    // GPU behind a slow bus sends no more. Grammars, calls of
                    // tools and probabilities look at every token.
                    let top = match (&rail, &watcher, options.probabilities) {
                        (None, None, None) => sampler.top_needed(),
                        _ => None,
                    };
                    session.eval_top(&[token], top)?;
                } else {
                    guesses.insert(0, token);
                    session.eval_rows(&guesses)?;
                    guesses.remove(0);
                }
                if let Some(batch) = session.last_batch() {
                    guesser.evaluated(guesses.len(), batch);
                }
            }
        }

        // Pick the tokens after the evaluated one, as long as the guesses go
        // on being right. `base` is the context up to the evaluated token.
        let base = session.tokens().len() - guesses.len();
        let mut right = 0;
        let ended = loop {
            let before = known.get(right).copied();
            let logits = match guesses.len() {
                // They were looked at in the earlier run.
                _ if before.is_some() => &[],
                0 => session.logits(),
                _ => session.row_logits(right),
            };
            let history = &session.tokens()[..base + right];
            let mut held = None;
            let holding = rail.as_mut().filter(|rail| rail.holds(&channels));
            if let Some(holding) = holding.filter(|_| closing.is_empty()) {
                let around = (&channels, tokenizer);
                held = match before {
                    Some(token) => holding.follow(token, around)?,
                    None => holding.sample(&mut sampler, logits, history, around)?,
                };
                if held.is_none() && !holding.is_part() {
                    break Some(Finish::End);
                }
            }
            if let (None, Some(watcher), true) =
                (held, &mut watcher, rail.as_ref().is_some_and(Rail::is_part))
            {
                // No token fits this call, which goes on freely.
                watcher.release(&channels, false);
                rail = answers.take();
            }
            let token = match closing.pop_front() {
                Some(token) => {
                    if let Some(rail) = &mut rail {
                        rail.accept(token);
                    }
                    token
                }
                None => {
                    let picked = held.or(before);
                    let token = picked.unwrap_or_else(|| sampler.sample(logits, history));
                    sampler.accept();
                    let ends = aside.as_ref().and_then(|aside| aside.ends(token));
                    if ends.unwrap_or_else(|| tokenizer.is_end(token)) {
                        if options.every {
                            generated += 1;
                            ids.extend(options.ids.then_some(token));
                            let choice = |top| chosen(options, &sampler, logits, token, top);
                            waiting.extend(options.probabilities.map(choice));
                        }
                        break Some(Finish::End);
                    }
                    token
                }
            };
            generated += 1;
            pulse::has_written(1);
            reasoned += usize::from(!channels.answering());
            pending = Some(token);
            if let Some(record) = record {
                record.wrote(written, token);
            }
            written += 1;
            if let Some(aside) = &mut aside {
                aside.wrote(token);
            }
            if options.ids {
                ids.push(token);
            }

            let mut piece = Vec::new();
            // Control tokens that calls are written with have to be seen.
            let marker = tokenizer.is_control(token) && {
                let text = tokenizer.token_text(token);
                let needs = |watcher: &Watcher| watcher.needs(text);
                watcher.as_ref().is_some_and(needs)
                    || options.shown.iter().any(|shown| shown.as_bytes() == text)
            };
            let special = options.show_special || marker;
            tokenizer.append_piece(token, special, &mut piece);
            let spelled;
            let routed = match channels.spells() {
                false => channels.route(token, &piece),
                true => {
                    let mut whole = Vec::new();
                    tokenizer.append_piece(token, true, &mut whole);
                    spelled = channels.spell(&whole, !piece.is_empty());
                    if !options.every {
                        channels.forget(&mut waiting);
                    }
                    spelled.as_ref().map(|(text, to)| (&text[..], *to))
                }
            };
            if budget.is_some_and(|budget| reasoned >= budget)
                && channels.reasoning()
                && closing.is_empty()
            {
                closing.extend(channels.closing(tokenizer));
            }
            // What may be a call is not answer yet.
            let cleared;
            let routed = match (routed, &mut watcher) {
                (Some((text, To::Answer)), Some(watcher)) => {
                    cleared = watcher.push(text);
                    Some((&cleared[..], To::Answer))
                }
                (Some((text, To::Call)), Some(watcher)) => {
                    watcher.push_announced(channels.calls, &channels.called, text);
                    None
                }
                // A call that nobody asked for is not shown.
                (Some((text, To::Call)), None) => Some((text, To::Reasoning)),
                (routed, _) => routed,
            };
            let mut delivered = false;
            let choice = |top| chosen(options, &sampler, logits, token, top);
            let flow = match routed {
                None => {
                    // It may still turn out to be part of the answer.
                    let wanted = options.every || channels.is_unsure();
                    waiting.extend(options.probabilities.filter(|_| wanted).map(choice));
                    Flow::Continue
                }
                Some((text, To::Reasoning)) => thoughts.push(text, &mut |text: &str| {
                    delivered = true;
                    on_piece(Piece {
                        ids: &ids,
                        ..Piece::text(text, true)
                    })
                }),
                Some((text, _)) => {
                    waiting.extend(options.probabilities.map(choice));
                    let flow = answer.push(text, &mut |text: &str| {
                        delivered = true;
                        lines |= text.contains('\n');
                        on_piece(Piece {
                            tokens: &waiting,
                            ids: &ids,
                            ..Piece::text(text, false)
                        })
                    });
                    if delivered {
                        waiting.clear();
                    }
                    flow
                }
            };
            if delivered {
                ids.clear();
            }
            match flow {
                Flow::Continue => {}
                Flow::Stop(index) => {
                    stop = Some(index);
                    break Some(Finish::Stop);
                }
                Flow::Outdented => break Some(Finish::Length),
                Flow::Cancel => break Some(Finish::Canceled),
            }
            if let Some(begun) = watcher.as_mut().and_then(Watcher::news) {
                // What was said before a call comes before it.
                let held = [(&mut thoughts, true), (&mut answer, false)];
                deliver_held(held, (&mut waiting, &mut ids), on_piece);
                let piece = Piece {
                    begun,
                    ids: &ids,
                    ..Piece::text("", false)
                };
                if !on_piece(piece) {
                    break Some(Finish::Canceled);
                }
                ids.clear();
            }
            if lines
                && options
                    .time_limit
                    .is_some_and(|limit| start.elapsed() > limit)
            {
                break Some(Finish::Length);
            }
            // An answer nothing can follow ends. A call does not end it, unless
            // there may be one alone.
            let done = rail.as_ref().filter(|rail| rail.finished());
            match (done.map(Rail::is_part), &mut watcher) {
                (Some(true), Some(watcher)) => {
                    watcher.release(&channels, true);
                    rail = answers.take();
                    if watcher.wants_one() {
                        break Some(Finish::End);
                    }
                }
                (Some(_), _) => break Some(Finish::End),
                (None, _) => {}
            }
            if watcher.as_ref().is_some_and(Watcher::complete) {
                break Some(Finish::End);
            }
            if let Some(watcher) = &mut watcher {
                hold(watcher, &channels, &model, &mut rail, &mut answers);
            }
            // A right guess has its logits already.
            if guesses.get(right) != Some(&token) {
                break None;
            }
            pending = None;
            right += 1;
        };
        if !guesses.is_empty() {
            // Take the wrong guesses out of the context.
            session.truncate(base + right);
        }
        if let Some(left) = left.as_ref().filter(|_| !known.is_empty()) {
            left.resume(&mut sampler);
            known = &[];
        } else {
            guessed += guesses.len();
            accepted += right;
            guesser.turned_out(source, guesses.len(), right);
        }
        if let Some(finish) = ended {
            break 'answer finish;
        }
    };
    if let Some(aside) = aside.filter(|_| finish != Finish::Canceled) {
        let samples = aside.rest()?;
        if !samples.is_empty() {
            on_piece(Piece::sound(&samples));
        }
    }
    // Text that might have become a mark did not.
    let mut finish = finish;
    while !matches!(finish, Finish::Stop | Finish::Canceled) {
        let rest = channels.rest();
        if !options.every {
            channels.forget(&mut waiting);
        }
        let Some((text, to)) = rest else {
            break;
        };
        let (text, stream) = match (to, &mut watcher) {
            (To::Reasoning, _) => (text, &mut thoughts),
            (_, Some(watcher)) => (watcher.push(&text), &mut answer),
            (_, None) => (text, &mut answer),
        };
        let is_reasoning = to == To::Reasoning;
        match stream.push(&text, &mut |text| on_piece(Piece::text(text, is_reasoning))) {
            Flow::Continue | Flow::Outdented => {}
            Flow::Stop(index) => {
                stop = Some(index);
                finish = Finish::Stop;
            }
            Flow::Cancel => finish = Finish::Canceled,
        }
    }
    // What was held back for a call is answer, if it turned out to be none.
    let cut = matches!(finish, Finish::Length | Finish::Context);
    let watched = watcher.map(|watcher| watcher.finish(cut));
    let (rest, calls, whole) = watched.unwrap_or_default();
    if !matches!(finish, Finish::Stop | Finish::Canceled) {
        answer.push(&rest, &mut |text: &str| on_piece(Piece::text(text, false)));
        let held = [(&mut thoughts, true), (&mut answer, false)];
        deliver_held(held, (&mut waiting, &mut ids), on_piece);
        if !calls.is_empty() {
            // One that the answer broke off in is no call yet.
            if whole {
                finish = Finish::Calls;
            }
            on_piece(Piece {
                calls: &calls,
                ids: &ids,
                ..Piece::text("", false)
            });
            ids.clear();
        }
    }
    // Tokens at the end that have no text. How likely those were that make
    // up a stop string is not reported, as it is not in the answer.
    if finish == Finish::Stop {
        waiting.clear();
    }
    if !(ids.is_empty() && waiting.is_empty()) && finish != Finish::Canceled {
        on_piece(Piece {
            tokens: &waiting,
            ids: &ids,
            ..Piece::text("", false)
        });
    }

    Ok(Stats {
        prompt_tokens,
        // The token that a decoder starts from is no part of the prompt.
        reused_tokens: match encoded {
            Some(rows) => rows + reused.saturating_sub(1),
            None => reused,
        },
        prompt_time,
        generated_tokens: generated,
        reasoning_tokens: reasoned,
        generate_time: start.elapsed(),
        guessed_tokens: guessed,
        accepted_tokens: accepted,
        finish,
        stop,
        // A sampled token that was not evaluated yet still belongs to the
        // conversation, and the next turn evaluates it.
        context_tokens: session.tokens().len() + usize::from(pending.is_some()),
        context_size: session.n_ctx(),
        dropped_tokens: dropped,
        context_bytes: session.cache_bytes(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{CacheType, Model, Next, SessionConfig};
    use crate::tensor::TensorType;
    use crate::testing::TinyModel;
    use std::sync::Arc;

    /// Generates 80 tokens greedily in a window of 32.
    fn overflowing(overflow: Overflow, keep: Option<usize>) -> (Stats, Vec<u32>) {
        let model =
            Arc::new(Model::from_bytes(TinyModel::new("llama", TensorType::F32).build()).unwrap());
        let config = SessionConfig {
            n_ctx: 32,
            threads: 1,
            ..Default::default()
        };
        let mut session = Session::new(model, config).unwrap();
        let options = Options {
            max_tokens: 80,
            sampler: SamplerConfig {
                temperature: 0.0,
                ..Default::default()
            },
            overflow,
            keep,
            ..Default::default()
        };
        let prompt = [1, 5, 9, 12, 7, 30, 8, 8, 21, 3];
        let stats = run_tokens(&mut session, &prompt, &options, |_| true).unwrap();
        (stats, session.tokens().to_vec())
    }

    /// A prompt that fits into the context loses nothing, unless it would leave too little
    /// room for an answer that may be long.
    #[test]
    fn a_prompt_that_fits_stays_whole() {
        let model =
            Arc::new(Model::from_bytes(TinyModel::new("llama", TensorType::F32).build()).unwrap());
        let dropped = |n_ctx: usize, len: usize, max_tokens: usize, overflow: Overflow| {
            let config = SessionConfig {
                n_ctx,
                threads: 1,
                ..Default::default()
            };
            let mut session = Session::new(Arc::clone(&model), config).unwrap();
            let options = Options {
                max_tokens,
                overflow,
                ..Default::default()
            };
            let prompt: Vec<u32> = (0..len as u32).map(|i| 3 + i * 7 % 23).collect();
            // An answer without a limit ends here with its first piece.
            let stats = run_tokens(&mut session, &prompt, &options, |_| max_tokens > 0).unwrap();
            (stats.dropped_tokens, stats.prompt_tokens)
        };
        // The answer is short, and there is room for it.
        assert_eq!(dropped(2048, 2040, 8, Overflow::Middle), (0, 2040));
        // It may be long.
        assert_eq!(dropped(2048, 1792, 0, Overflow::Middle), (0, 1792));
        assert_eq!(dropped(2048, 1793, 0, Overflow::Middle), (1, 1792));
        assert_eq!(dropped(2048, 1793, 0, Overflow::Stop), (0, 1793));
        // In a small context a quarter is enough.
        assert_eq!(dropped(64, 48, 0, Overflow::Slide), (0, 48));
        assert_eq!(dropped(64, 50, 0, Overflow::Slide), (2, 48));
    }

    #[test]
    fn reasoning_ends_when_its_budget_does() {
        const OPEN: u32 = 30;
        const CLOSE: u32 = 31;
        let mut spec = TinyModel::new("llama", TensorType::F32);
        spec.controls = vec![(OPEN as usize, "<think>"), (CLOSE as usize, "</think>")];
        let model = Arc::new(Model::from_bytes(spec.build()).unwrap());
        let config = SessionConfig {
            n_ctx: 256,
            threads: 1,
            ..Default::default()
        };
        // The prompt opens the reasoning. The model never ends it, nor the
        // answer, since it may not.
        let prompt = [1, 5, 9, OPEN];
        let end = model.tokenizer().eos().unwrap();
        let run = |budget: Option<usize>, max_tokens: usize| {
            let mut session = Session::new(Arc::clone(&model), config.clone()).unwrap();
            let options = Options {
                max_tokens,
                reasoning: true,
                reasoning_budget: budget,
                sampler: SamplerConfig {
                    temperature: 0.0,
                    logit_bias: [OPEN, CLOSE, end]
                        .map(|id| (id, f32::NEG_INFINITY))
                        .to_vec(),
                    ..Default::default()
                },
                ..Default::default()
            };
            let (mut thoughts, mut answer) = (String::new(), String::new());
            let stats = run_tokens_with(&mut session, &prompt, &options, |piece| {
                match piece.reasoning {
                    true => thoughts.push_str(piece.text),
                    false => answer.push_str(piece.text),
                }
                true
            })
            .unwrap();
            let closed = session.tokens().iter().position(|&token| token == CLOSE);
            (
                stats.generated_tokens,
                closed,
                thoughts.is_empty(),
                answer.is_empty(),
            )
        };
        // Without a budget the limit ends it within the reasoning.
        assert_eq!(run(None, 12), (12, None, false, true));
        // With one, the answer gets the tokens of the limit to itself. What
        // closes the reasoning counts with it.
        for budget in [0, 1, 7] {
            let (generated, closed, no_thoughts, no_answer) = run(Some(budget), 12);
            let closed = closed.expect("the reasoning was closed") + 1 - prompt.len();
            assert!(closed > budget, "{closed} for {budget}");
            assert_eq!((no_thoughts, no_answer), (budget == 0, false));
            assert_eq!(generated, closed + 12, "{budget}");
        }
    }

    /// Three rows after every second token of an answer, a sample for each, and
    /// two more at the end.
    struct Trios {
        written: usize,
        owed: usize,
    }

    impl Aside for Trios {
        fn opening(&self) -> Option<u32> {
            Some(7)
        }

        fn ends(&self, _: u32) -> Option<bool> {
            Some(false)
        }

        fn wrote(&mut self, _: u32) {
            self.written += 1;
            self.owed = 3 * usize::from(self.written % 2 == 0);
        }

        fn is_next(&self) -> bool {
            self.owed > 0
        }

        fn run(
            &mut self,
            session: &mut Session,
            token: u32,
            most: usize,
            hear: &mut dyn FnMut(&[f32]) -> bool,
        ) -> Result<(usize, Option<Finish>)> {
            session.eval(&[token])?;
            let width = session.model().config().n_embd;
            for made in 1..=most.min(self.owed) {
                let row = vec![0.1; width];
                let row = crate::model::Media::new(row, width, crate::model::Layout::Line, 9)?;
                session.eval_media(&Arc::new(row))?;
                self.owed -= 1;
                let end = (!hear(&[0.5])).then_some(Finish::Canceled);
                if end.is_some() || made == most || self.owed == 0 {
                    return Ok((made, end));
                }
            }
            unreachable!("it runs where a row is next")
        }

        fn rest(&mut self) -> Result<Vec<f32>> {
            Ok(vec![1.0; 2])
        }
    }

    #[test]
    fn what_is_no_token_comes_between_tokens() {
        let model =
            Arc::new(Model::from_bytes(TinyModel::new("llama", TensorType::F32).build()).unwrap());
        let config = SessionConfig {
            n_ctx: 64,
            threads: 1,
            ..Default::default()
        };
        let mut session = Session::new(model, config).unwrap();
        let prompt = Prompt::from_tokens(vec![1, 5, 9]);
        // How the answer ends, with the number of tokens and rows it counts,
        // its tokens and its samples, of which `heard` are heard.
        let mut run = |max_tokens: usize, heard: usize| {
            let options = Options {
                max_tokens,
                ids: true,
                sampler: SamplerConfig {
                    temperature: 0.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut trios = Trios {
                written: 0,
                owed: 0,
            };
            let (mut ids, mut samples) = (0, 0);
            let stats =
                run_prompt_beside(&mut session, &prompt, &options, &mut trios, &mut |piece| {
                    assert!(piece.text.is_empty() || piece.samples.is_empty());
                    ids += piece.ids.len();
                    samples += piece.samples.len();
                    samples < heard
                })
                .unwrap();
            // The context has the opening token too, but not one picked last.
            let context = stats.context_tokens;
            assert_eq!(context, 3 + 1 + stats.generated_tokens);
            (stats.finish, stats.generated_tokens, ids, samples)
        };
        // A token after the opening one, three rows, two tokens, three rows.
        let all = usize::MAX;
        assert_eq!(run(1, all), (Finish::Length, 1, 1, 2));
        assert_eq!(run(3, all), (Finish::Length, 3, 1, 4));
        assert_eq!(run(4, all), (Finish::Length, 4, 1, 5));
        assert_eq!(run(6, all), (Finish::Length, 6, 3, 5));
        assert_eq!(run(9, all), (Finish::Length, 9, 3, 8));
        assert_eq!(run(14, all), (Finish::Length, 14, 5, 11));
        // Whoever hears it stops it.
        assert_eq!(run(14, 1).0, Finish::Canceled);
    }

    #[test]
    fn prompts_are_read_alone_or_anew() {
        let model =
            Arc::new(Model::from_bytes(TinyModel::new("llama", TensorType::F32).build()).unwrap());
        let config = SessionConfig {
            n_ctx: 64,
            threads: 1,
            ..Default::default()
        };
        let mut session = Session::new(model, config).unwrap();
        let prompt = [1, 5, 9, 12, 7, 30, 8, 8, 21, 3];
        let greedy = SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        };
        let mut run = |options: Options| {
            let options = Options {
                sampler: greedy.clone(),
                ids: true,
                ..options
            };
            let (mut ids, mut text) = (Vec::new(), String::new());
            let stats = run_tokens_with(&mut session, &prompt, &options, |piece| {
                ids.extend_from_slice(piece.ids);
                text.push_str(piece.text);
                true
            })
            .unwrap();
            assert_eq!(ids.len(), stats.generated_tokens);
            (stats, ids, text)
        };
        // A prompt that is only read leaves its tokens for the next answer.
        let (stats, ids, text) = run(Options {
            prompt_only: true,
            ..Default::default()
        });
        assert_eq!((stats.reused_tokens, stats.context_tokens), (0, 10));
        assert_eq!((ids.len(), text.as_str()), (0, ""));
        let short = |fresh: bool| Options {
            max_tokens: 6,
            fresh,
            ..Default::default()
        };
        let (stats, first, _) = run(short(false));
        assert_eq!((stats.reused_tokens, first.len()), (9, 6));
        // An answer that starts afresh reads all of it again.
        let (stats, again, _) = run(short(true));
        assert_eq!((stats.reused_tokens, again), (0, first));
    }

    #[test]
    fn a_time_limit_waits_for_the_end_of_a_line() {
        const LINE: u32 = 20;
        let mut spec = TinyModel::new("llama", TensorType::F32);
        spec.controls = vec![(LINE as usize, "\n")];
        let model = Arc::new(Model::from_bytes(spec.build()).unwrap());
        let config = SessionConfig {
            n_ctx: 128,
            threads: 1,
            ..Default::default()
        };
        let mut session = Session::new(model, config).unwrap();
        let end = session.model().tokenizer().eos().unwrap();
        let mut run = |line: f32| {
            let options = Options {
                max_tokens: 40,
                time_limit: Some(Duration::ZERO),
                show_special: true,
                sampler: SamplerConfig {
                    temperature: 0.0,
                    logit_bias: vec![(LINE, line), (end, f32::NEG_INFINITY)],
                    ..Default::default()
                },
                ..Default::default()
            };
            let stats = run_tokens(&mut session, &[1, 5, 9], &options, |_| true).unwrap();
            (stats.finish, stats.generated_tokens)
        };
        // Without a line's end the answer goes on to its limit.
        assert_eq!(run(f32::NEG_INFINITY), (Finish::Length, 40));
        assert_eq!(run(1e6), (Finish::Length, 1));
    }

    #[test]
    fn a_full_context_slides_or_keeps_its_start() {
        // Stopping ends the answer where the window ends.
        let (stats, _) = overflowing(Overflow::Stop, None);
        assert_eq!((stats.finish, stats.dropped_tokens), (Finish::Context, 0));

        // The others make room and finish the answer.
        for (overflow, keep, kept) in [
            (Overflow::Slide, None, 1),
            (Overflow::Middle, Some(4), 4),
            (Overflow::Middle, None, 10),
        ] {
            let (stats, tokens) = overflowing(overflow, keep);
            assert_eq!(stats.finish, Finish::Length, "{overflow:?}");
            assert_eq!(stats.generated_tokens, 80);
            assert!(stats.dropped_tokens > 0 && tokens.len() <= 32);
            // The kept start is still the prompt's.
            let prompt = [1u32, 5, 9, 12, 7, 30, 8, 8, 21, 3];
            assert_eq!(tokens[..kept], prompt[..kept], "{overflow:?}");
        }
    }

    /// The prompt that [`guessing`] goes on from.
    const GUESSED: [u32; 8] = [1, 5, 9, 12, 5, 9, 12, 5];

    /// Generates with the given number of guesses. Returns the tokens of the
    /// answer, the context it leaves and the stats.
    fn guessing(
        session: &mut Session,
        guess: usize,
        options: &Options,
    ) -> (Vec<u32>, Vec<u32>, Stats) {
        session.clear();
        let options = Options {
            guess: Some(guess),
            ..options.clone()
        };
        let mut answer = Vec::new();
        let stats = run_tokens_with(session, &GUESSED, &options, |piece| {
            answer.extend(piece.tokens.iter().map(|choice| choice.token));
            true
        })
        .unwrap();
        (answer, session.tokens().to_vec(), stats)
    }

    #[test]
    fn guesses_never_change_an_answer() {
        let config = SessionConfig {
            n_ctx: 160,
            threads: 2,
            ..Default::default()
        };
        let load = |arch: &'static str, ty: TensorType| {
            Arc::new(Model::from_bytes(TinyModel::new(arch, ty).build()).unwrap())
        };
        let grammar =
            Grammar::parse("root ::= (\"w4w5w6w7\" [0-9] \"w8\" | \"w9w10w11\"){3,20} \"w12\"");
        let grammar = Arc::new(grammar.unwrap());
        let sampled = |temperature: f32, seed: u64| SamplerConfig {
            temperature,
            seed,
            ..Default::default()
        };
        let mut guessed = 0;
        for arch in [
            "llama",
            "qwen3",
            "gemma2",
            "gemma3",
            "gemma4",
            "lfm2",
            "lfm3",
            "phi2",
            "phi3",
            "gpt-oss",
            "olmoe",
            "deepseek2",
            "lfm2moe",
            "rwkv7",
            "mamba2",
        ] {
            let mut session = Session::new(load(arch, TensorType::Q8_0), config.clone()).unwrap();
            // Every guess is made in one of them.
            let mut free = Session::new(load(arch, TensorType::Q8_0), config.clone()).unwrap();
            free.guess_freely();
            for (sampler, grammar, max_tokens) in [
                (sampled(0.0, 0), None, 60),
                (sampled(0.8, 7), None, 60),
                // Past the end of the context, which then slides.
                (sampled(0.3, 9), None, 300),
                (
                    SamplerConfig {
                        dry_multiplier: 0.5,
                        repeat_penalty: 1.2,
                        mirostat: 2,
                        ..sampled(0.8, 3)
                    },
                    None,
                    60,
                ),
                (sampled(0.9, 11), Some(Arc::clone(&grammar)), 80),
                (sampled(0.0, 0), None, 1),
                (sampled(0.0, 0), None, 2),
            ] {
                let options = Options {
                    max_tokens,
                    sampler,
                    probabilities: Some(1),
                    grammar,
                    ..Default::default()
                };
                let (answer, context, stats) = guessing(&mut session, 0, &options);
                assert_eq!(stats.guessed_tokens, 0);
                for (limit, all) in [(1, true), (3, false), (6, true), (100, true), (100, false)] {
                    let session = if all { &mut free } else { &mut session };
                    let (again, left, with) = guessing(session, limit, &options);
                    assert_eq!(again, answer, "{arch} {limit} {:?}", options.sampler);
                    assert_eq!(left, context, "{arch} {limit} {:?}", options.sampler);
                    assert_eq!(with.finish, stats.finish);
                    assert_eq!(with.generated_tokens, stats.generated_tokens);
                    assert_eq!(with.context_tokens, stats.context_tokens);
                    assert!(with.accepted_tokens <= with.guessed_tokens);
                    guessed += with.accepted_tokens;
                }
            }
        }
        assert!(guessed > 1000, "{guessed}");
    }

    /// Answers of every kind that a request may ask for.
    pub(super) fn kinds_of_answers() -> Vec<Options> {
        let grammar =
            Grammar::parse("root ::= (\"w4w5w6w7\" [0-9] \"w8\" | \"w9w10w11\"){3,20} \"w12\"");
        let grammar = Arc::new(grammar.unwrap());
        let sampled = |temperature: f32, seed: u64| SamplerConfig {
            temperature,
            seed,
            ..Default::default()
        };
        let all = [
            (sampled(0.0, 0), None, 50),
            (sampled(0.8, 7), None, 50),
            // Past the end of the context, which then slides.
            (sampled(0.3, 9), None, 200),
            (
                SamplerConfig {
                    dry_multiplier: 0.5,
                    repeat_penalty: 1.2,
                    mirostat: 2,
                    ..sampled(0.8, 3)
                },
                None,
                50,
            ),
            (sampled(0.9, 11), Some(grammar), 70),
        ];
        let options = all.map(|(sampler, grammar, max_tokens)| Options {
            max_tokens,
            sampler,
            probabilities: Some(1),
            grammar,
            ..Default::default()
        });
        options.into()
    }

    #[test]
    fn an_answer_goes_on_where_an_earlier_run_broke_off() {
        let config = SessionConfig {
            n_ctx: 160,
            threads: 2,
            ..Default::default()
        };
        let mut long = 0;
        for arch in ["llama", "gemma3", "lfm2", "olmoe", "rwkv7", "mamba2"] {
            let model = TinyModel::new(arch, TensorType::Q8_0).build();
            let model = Arc::new(Model::from_bytes(model).unwrap());
            for options in kinds_of_answers() {
                // Each run is one of a program that has just started.
                let run = |guess: usize, record: Option<Arc<Record>>| {
                    let mut session = Session::new(Arc::clone(&model), config.clone()).unwrap();
                    let options = Options {
                        record,
                        ..options.clone()
                    };
                    let (mut text, mut chances) = (String::new(), Vec::new());
                    let options = Options {
                        guess: Some(guess),
                        ..options
                    };
                    let stats = run_tokens_with(&mut session, &GUESSED, &options, |piece| {
                        text.push_str(piece.text);
                        chances.extend(piece.tokens.iter().cloned());
                        true
                    })
                    .unwrap();
                    let context = session.tokens().to_vec();
                    ((text, chances, stats.finish, context), stats)
                };
                let record = Record::new(Vec::new());
                let (whole, stats) = run(0, Some(Arc::clone(&record)));
                assert_eq!(whole, run(0, None).0, "{arch}");
                let (first, tokens) = record.take().unwrap_or_default();
                assert_eq!((first, tokens.len()), (0, stats.generated_tokens));
                // Some of these models have little to say.
                if tokens.len() < 3 {
                    continue;
                }
                long += usize::from(tokens.len() > 40);
                for broke in [1, 2, 17, tokens.len() / 2, tokens.len()] {
                    let begun = tokens[..broke.min(tokens.len())].to_vec();
                    let left = tokens.len() - begun.len();
                    let record = Record::new(begun);
                    let (again, stats) = run(0, Some(Arc::clone(&record)));
                    assert_eq!(again, whole, "{arch} from {broke} on");
                    // It wrote what was left, and nothing twice.
                    let news = record.take().map_or(0, |(_, news)| news.len());
                    assert_eq!(news, left);
                    // The others came several at a time. A step takes 15 of them
                    // and leads to one more, or fewer where the context ends.
                    let old = tokens.len() - left - 1;
                    assert!(stats.accepted_tokens >= old * 7 / 8, "{arch}: {stats:?}");
                }
                // One that would not have been written ends what is taken from
                // the record.
                let mut other = tokens.clone();
                let middle = other.len() / 2;
                other[middle] = other[middle] % 20 + 1;
                let record = Record::new(other);
                assert_eq!(run(5, Some(Arc::clone(&record))).0, whole, "{arch}");
                assert_eq!(record.take(), Some((middle, tokens[middle..].to_vec())));
            }
        }
        assert!(long > 10, "{long} long answers");
    }

    #[test]
    fn an_exact_answer_does_not_depend_on_what_was_read_before() {
        const BATCH: usize = 20;
        let config = SessionConfig {
            n_ctx: 256,
            batch: BATCH,
            threads: 2,
            ..Default::default()
        };
        let text = |len: usize, end: u32| -> Vec<u32> {
            let mut tokens: Vec<u32> = (0..len as u32).map(|i| 3 + i * 7 % 23).collect();
            tokens[len - 1] = end;
            tokens
        };
        let greedy = SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        };
        let read = |session: &mut Session, prompt: &[u32], exact: bool| {
            let options = Options {
                max_tokens: 9,
                sampler: greedy.clone(),
                exact,
                ..Default::default()
            };
            let stats = run_tokens(session, prompt, &options, |_| true).unwrap();
            // The context has the prompt and all of the answer but its end.
            let answer = session.tokens()[prompt.len()..].to_vec();
            session
                .eval_prompt(&Prompt::from_tokens(vec![5]), 0)
                .unwrap();
            let logits: Vec<u32> = session.logits().iter().map(|x| x.to_bits()).collect();
            session.truncate(prompt.len() + answer.len());
            ((answer, logits), stats.reused_tokens)
        };
        let mut others = 0;
        for arch in ["llama", "gemma3", "lfm2", "olmoe", "mamba2", "qwen3next"] {
            let model = TinyModel::new(arch, TensorType::Q8_0).build();
            let model = Arc::new(Model::from_bytes(model).unwrap());
            let new = || Session::new(Arc::clone(&model), config.clone()).unwrap();
            for (len, before) in [(95, 70), (95, 96), (61, 95), (41, 60), (90, 19), (100, 100)] {
                let (prompt, before) = (text(len, 4), text(before, 6));
                let (fresh, reused) = read(&mut new(), &prompt, false);
                assert_eq!(reused, 0);
                let mut session = new();
                read(&mut session, &before, false);
                let mut sibling = session.sibling();
                let start = session.start();
                let (exact, reused) = read(&mut session, &prompt, true);
                assert_eq!(exact, fresh, "{arch}: {len} after {}", before.len());
                assert!(reused % BATCH == 0 && reused < len.min(before.len()));
                if arch == "llama" {
                    let shared = len.min(before.len()) - 1;
                    assert_eq!(reused, shared / BATCH * BATCH);
                }
                // The same in a context that goes on from the start of another.
                if let Some(start) = start {
                    assert!(sibling.go_on_from(&start, start.tokens().len()));
                    assert_eq!(read(&mut sibling, &prompt, true).0, exact, "{arch}");
                }
                // Without asking for it, other digits may come out.
                let mut session = new();
                read(&mut session, &before, false);
                others += usize::from(read(&mut session, &prompt, false).0 != fresh);
            }
        }
        // The kernels for x86 and ARM add the floats of a long batch in another order. The
        // portable ones and those for RISC-V have one order for all.
        let is_portable = crate::kernels::best().name == "scalar";
        let matters = cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) && !is_portable;
        assert!(others > 0 || !matters, "nothing here shows that it matters");
    }

    /// A cache of 4-bit integers packs a chunk once the next one has some rows.
    /// No answer may depend on what else was read or guessed at that time.
    #[test]
    fn packing_the_cache_changes_no_answer() {
        let config = SessionConfig {
            n_ctx: 700,
            batch: 64,
            threads: 2,
            cache: CacheType::Q4,
            ..Default::default()
        };
        let text = |len: usize, end: u32| -> Vec<u32> {
            let mut tokens: Vec<u32> = (0..len as u32).map(|i| 3 + i * 7 % 23).collect();
            tokens[len - 1] = end;
            tokens
        };
        let mut guessed = 0;
        for arch in ["llama", "gemma3", "lfm2", "mamba2"] {
            let model = TinyModel::new(arch, TensorType::Q8_0).build();
            let model = Arc::new(Model::from_bytes(model).unwrap());
            let new = || Session::new(Arc::clone(&model), config.clone()).unwrap();
            // These models would end their answers early.
            let ends = (0..model.config().n_vocab as u32).filter(|&t| model.tokenizer().is_end(t));
            let sampler = SamplerConfig {
                temperature: 0.0,
                logit_bias: ends.map(|token| (token, f32::NEG_INFINITY)).collect(),
                ..Default::default()
            };
            // What an answer is made of: its tokens and how likely each was.
            let answer = |session: &mut Session, prompt: &[u32], options: Options| {
                let options = Options {
                    // The last one goes on past the end of the context.
                    max_tokens: if prompt.len() == 330 { 500 } else { 60 },
                    exact: true,
                    sampler: sampler.clone(),
                    probabilities: Some(1),
                    ..options
                };
                let mut chances = Vec::new();
                let stats = run_tokens_with(session, prompt, &options, |piece| {
                    let of = |choice: &Choice| (choice.token, choice.log_probability.to_bits());
                    chances.extend(piece.tokens.iter().map(of));
                    true
                });
                (chances, stats.unwrap())
            };
            let alone = || Options {
                guess: Some(0),
                ..Default::default()
            };
            for len in [230, 257, 270, 280, 320, 330] {
                let prompt = text(len, 4);
                let (whole, stats) = answer(&mut new(), &prompt, alone());
                assert_eq!((stats.reused_tokens, stats.guessed_tokens), (0, 0));
                assert_eq!(stats.dropped_tokens > 0, len == 330);

                // Guesses are read several at a time.
                let mut free = new();
                free.guess_freely();
                let (again, stats) = answer(&mut free, &prompt, Options::default());
                assert_eq!(again, whole, "{arch}: guesses after {len} tokens");
                guessed += stats.accepted_tokens;
                let tokens: Vec<u32> = whole.iter().map(|&(token, _)| token).collect();
                let written = Options {
                    record: Some(Record::new(tokens)),
                    ..alone()
                };
                let (again, stats) = answer(&mut new(), &prompt, written);
                assert_eq!(again, whole, "{arch}: written before after {len} tokens");
                guessed += stats.accepted_tokens;

                // The context went on further with another prompt.
                for before in [len + 10, len + 70, 640] {
                    let mut session = new();
                    answer(&mut session, &text(before, 6), alone());
                    let (again, stats) = answer(&mut session, &prompt, alone());
                    assert_eq!(again, whole, "{arch}: {len} tokens after {before}");
                    assert_eq!(stats.reused_tokens % 64, 0);
                }
            }
        }
        assert!(guessed > 1000, "{guessed}");
    }

    #[test]
    fn a_draft_model_guesses_for_another() {
        let config = SessionConfig {
            threads: 1,
            ..Default::default()
        };
        let load = |arch: &'static str, ty: TensorType| {
            Arc::new(Model::from_bytes(TinyModel::new(arch, ty).build()).unwrap())
        };
        let session = |arch| Session::new(load(arch, TensorType::F32), config.clone()).unwrap();
        let options = Options {
            max_tokens: 60,
            probabilities: Some(0),
            sampler: SamplerConfig {
                temperature: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut plain = session("llama");
        let (answer, context, _) = guessing(&mut plain, 0, &options);
        // Another model is no reason for a different answer.
        let mut guessed = 0;
        for arch in ["llama", "qwen3", "lfm2"] {
            let mut drafted = session("llama");
            drafted.set_drafter(session(arch)).unwrap();
            for limit in [1, 4, 6] {
                if limit == 6 {
                    drafted.guess_freely();
                }
                let (again, left, stats) = guessing(&mut drafted, limit, &options);
                assert_eq!((again, left), (answer.clone(), context.clone()), "{arch}");
                guessed += stats.guessed_tokens;
            }
        }
        assert!(guessed > 100, "{guessed}");
        // The same model is the best drafter there is.
        let mut drafted = session("llama");
        drafted.set_drafter(session("llama")).unwrap();
        drafted.eval(&GUESSED).unwrap();
        let mut right = 0;
        for at in 0..answer.len() - 6 {
            let mut guess = Vec::new();
            drafted.draft(answer[at], 6, &mut guess, &mut |place| {
                Next::Token(crate::sampler::argmax(place.scores) as usize)
            });
            assert_eq!(guess, answer[at + 1..][..guess.len()]);
            right += guess.len();
            drafted.eval(&[answer[at]]).unwrap();
        }
        assert!(right > answer.len(), "{right}");
        // It has to be one that can take its guesses back.
        assert!(plain.set_drafter(session("rwkv7")).is_err());
        let mut other = TinyModel::new("llama", TensorType::F32);
        other.n_vocab += 400;
        let other = Arc::new(Model::from_bytes(other.build()).unwrap());
        let other = Session::new(other, config.clone()).unwrap();
        assert!(plain.set_drafter(other).is_err());
    }

    #[test]
    fn choices_hold_their_probabilities() {
        // Probabilities 0.1, 0.4, 0.2 and 0.3, whatever is added to all.
        let logits: Vec<f32> = [0.1f32, 0.4, 0.2, 0.3]
            .iter()
            .map(|p| p.ln() + 3.0)
            .collect();
        let choice = Choice::new(&logits, 2, 3);
        assert_eq!(choice.token, 2);
        assert!((choice.log_probability.exp() - 0.2).abs() < 1e-5);
        let tokens: Vec<u32> = choice.top.iter().map(|&(token, _)| token).collect();
        assert_eq!(tokens, [1, 3, 2]);
        for (&(_, log), p) in choice.top.iter().zip([0.4, 0.3, 0.2]) {
            assert!((log.exp() - p).abs() < 1e-5);
        }
        assert!(Choice::new(&logits, 0, 0).top.is_empty());
        assert_eq!(Choice::new(&logits, 0, 9).top.len(), 4);
        // Equal scores come in order of their tokens.
        let even = Choice::new(&[1.0, 1.0, 1.0], 0, 2);
        assert_eq!((even.top[0].0, even.top[1].0), (0, 1));
    }

    #[test]
    fn pieces_carry_the_tokens_behind_them() {
        let model =
            Arc::new(Model::from_bytes(TinyModel::new("llama", TensorType::F32).build()).unwrap());
        let mut session = Session::new(
            Arc::clone(&model),
            SessionConfig {
                threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let options = Options {
            max_tokens: 12,
            probabilities: Some(2),
            sampler: SamplerConfig {
                temperature: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let (mut text, mut choices) = (String::new(), Vec::new());
        run_tokens_with(&mut session, &[1, 5, 9], &options, |piece| {
            text.push_str(piece.text);
            choices.extend_from_slice(piece.tokens);
            true
        })
        .unwrap();
        let tokens: Vec<u32> = choices.iter().map(|choice| choice.token).collect();
        assert_eq!(model.tokenizer().decode(&tokens, false), text);
        for choice in &choices {
            // Greedy picks are the most likely tokens.
            assert_eq!(choice.top[0], (choice.token, choice.log_probability));
            assert_eq!(choice.top.len(), 2);
            assert!(choice.log_probability < 0.0 && choice.top[1].1 <= choice.top[0].1);
        }
    }

    /// Marks with words in them, for a model that writes them in its own words,
    /// and what its answer is made of.
    #[test]
    fn marks_with_words_tell_reasoning_from_the_answer() {
        const TAGS: [(usize, &str); 3] = [(30, "<|open|>"), (31, "<|close|>"), (32, "<|sep|>")];
        let mut spec = TinyModel::new("llama", TensorType::F32);
        spec.controls = TAGS.to_vec();
        let model = Arc::new(Model::from_bytes(spec.build()).unwrap());
        let config = SessionConfig {
            threads: 1,
            ..Default::default()
        };
        let mut session = Session::new(model, config).unwrap();
        let marks = Marks {
            open: "<|open|>w5<|sep|>".to_string(),
            close: "<|close|>".to_string(),
            then: "w5<|sep|><|open|>w6<|sep|>".to_string(),
            answer: "<|open|>w6<|sep|>".to_string(),
            end: "<|close|>w6<|sep|>".to_string(),
            between: "<|close|>w5<|sep|><|open|>w6<|sep|>".to_string(),
            call: String::new(),
        };
        let marks = Some(Arc::new(marks));
        // What closes a thought that takes too long is one of the model's own.
        let options = Options {
            max_tokens: 3,
            reasoning: true,
            reasoning_budget: Some(2),
            marks: marks.clone(),
            sampler: SamplerConfig {
                temperature: 0.0,
                logit_bias: [2, 30, 31, 32].map(|id| (id, f32::NEG_INFINITY)).to_vec(),
                ..Default::default()
            },
            ..Default::default()
        };
        let stats = run_tokens(&mut session, &[1, 9, 30, 5, 32], &options, |_| true).unwrap();
        let written = &session.tokens()[7..];
        assert_eq!(written[..6], [31, 5, 32, 30, 6, 32], "{written:?}");
        assert_eq!(
            (stats.generated_tokens, stats.reasoning_tokens),
            (2 + 6 + 3, 8)
        );
        // A grammar has the model write these tokens.
        let mut run = |written: &[u32]| {
            let tokens: Vec<String> = written.iter().map(|id| format!("<[{id}]>")).collect();
            let grammar = format!("root ::= {}", tokens.join(" "));
            let options = Options {
                max_tokens: 40,
                reasoning: true,
                marks: marks.clone(),
                probabilities: Some(0),
                ids: true,
                grammar: Some(Arc::new(Grammar::parse(&grammar).unwrap())),
                ..Default::default()
            };
            let mut parts = [String::new(), String::new()];
            let (mut choices, mut ids) = (Vec::new(), Vec::new());
            let on_piece = |piece: Piece<'_>| {
                parts[usize::from(!piece.reasoning)].push_str(piece.text);
                choices.extend(piece.tokens.iter().map(|choice| choice.token));
                ids.extend_from_slice(piece.ids);
                true
            };
            run_tokens_with(&mut session, &[1, 5, 9], &options, on_piece).unwrap();
            assert_eq!(ids, written);
            (parts, choices)
        };
        let part = |reasoning: &str, answer: &str| [reasoning.to_string(), answer.to_string()];
        let thought = [30, 5, 32, 7, 6, 31, 5, 32];
        let answer = [30, 6, 32, 9, 5, 31, 6, 32];
        assert_eq!(
            run(&[thought, answer].concat()),
            (part("w7w6", "w9w5"), vec![9, 5])
        );
        assert_eq!(run(&answer), (part("", "w9w5"), vec![9, 5]));
        // One that broke off, and an answer without its mark.
        assert_eq!(run(&answer[..7]), (part("", "w9w5"), vec![9, 5]));
        assert_eq!(run(&thought[..7]), (part("w7w6", ""), vec![]));
        assert_eq!(
            run(&[&thought[..], &[5, 9]].concat()),
            (part("w7w6", "w5w9"), vec![5, 9])
        );
        assert_eq!(run(&[5, 9]), (part("", "w5w9"), vec![5, 9]));
        // One for the answer alone lets the marks before it through, and nothing
        // else.
        let grammar = Some(Arc::new(Grammar::parse("root ::= \"w9w5\"").unwrap()));
        let (mut thoughtful, mut done) = (0, 0);
        for seed in 0..80 {
            let options = Options {
                max_tokens: 60,
                reasoning: true,
                marks: marks.clone(),
                sampler: SamplerConfig {
                    temperature: 3.0,
                    seed,
                    // Or it might end while it thinks.
                    logit_bias: vec![(2, f32::NEG_INFINITY)],
                    ..Default::default()
                },
                grammar: grammar.clone(),
                ..Default::default()
            };
            let mut parts = [String::new(), String::new()];
            let on_piece = |piece: Piece<'_>| {
                parts[usize::from(!piece.reasoning)].push_str(piece.text);
                true
            };
            let stats = run_tokens_with(&mut session, &[1, 5, 9], &options, on_piece).unwrap();
            let [thought, answer] = parts;
            assert!("w9w5".starts_with(&answer), "{thought:?} {answer:?}");
            if stats.finish == Finish::End {
                assert_eq!(answer, "w9w5", "{thought:?}");
                done += 1;
                thoughtful += usize::from(!thought.is_empty());
            }
        }
        assert!(done > 20 && thoughtful > 5, "{done} {thoughtful}");
    }

    /// What a tiny model says at random, for each of many seeds, with a
    /// grammar and what that waits for.
    fn said(grammar: &str, triggers: &[Trigger]) -> Vec<Result<(String, Finish)>> {
        let model =
            Arc::new(Model::from_bytes(TinyModel::new("llama", TensorType::F32).build()).unwrap());
        let config = SessionConfig {
            threads: 1,
            ..Default::default()
        };
        let mut session = Session::new(model, config).unwrap();
        let grammar = Arc::new(Grammar::parse(grammar).unwrap());
        let mut answer = |seed: u64| {
            let options = Options {
                max_tokens: 40,
                sampler: SamplerConfig {
                    temperature: 2.0,
                    seed,
                    ..Default::default()
                },
                grammar: Some(Arc::clone(&grammar)),
                triggers: triggers.to_vec(),
                ..Default::default()
            };
            let mut text = String::new();
            let stats = run_tokens(&mut session, &[1, 5, 9], &options, |piece| {
                text.push_str(piece);
                true
            })?;
            Ok((text, stats.finish))
        };
        (0..60).map(&mut answer).collect()
    }

    /// A grammar that waits leaves the answer free up to its trigger, which
    /// may begin within a token, and holds from there on.
    #[test]
    fn a_grammar_may_wait_for_a_trigger() {
        let word = |text: &str| Trigger::Word(text.to_string());
        let texts = "root ::= \"w5w1\" [0-2] \"w29\"";
        let tokens = "root ::= <[5]> \"w1\" [0-2] \"w29\"";
        let within = "root ::= \"5w1\" [0-9]? \"w29\"";
        for (grammar, triggers, begins) in [
            (texts, vec![word("w5")], "w5"),
            (texts, vec![Trigger::Token(5)], "w5"),
            (tokens, vec![word("w5")], "w5"),
            (within, vec![word("nothing"), word("5w1")], "5w1"),
        ] {
            let mut held = 0;
            for said in said(grammar, &triggers) {
                let (text, finish) = said.unwrap();
                let Some(at) = text.find(begins) else {
                    continue;
                };
                // Nothing goes on after "w29", and little time may be left.
                let rest = text[at..].strip_prefix(begins).unwrap();
                let rest = rest.strip_prefix("w1").unwrap_or(rest);
                let digits = rest.trim_start_matches(|c: char| c.is_ascii_digit());
                assert!(rest.len() <= digits.len() + 1, "{text}");
                match finish {
                    Finish::End => assert_eq!(digits, "w29", "{text}"),
                    _ => assert_eq!(digits, "", "{text}"),
                }
                held += usize::from(finish == Finish::End);
            }
            assert!(held > 10, "{grammar}: {held}");
        }
        // What began the grammar has to fit it.
        let failed = said("root ::= \"w6\"", &[word("w5")]);
        let errors = failed.into_iter().filter_map(Result::err);
        let errors: Vec<String> = errors.map(|error| error.to_string()).collect();
        assert!(errors.len() > 10);
        assert!(
            errors[0].contains("does not fit what began it, \"w5\""),
            "{errors:?}"
        );
    }

    /// Tokens are asked for by number, whatever they write. A name that the
    /// vocabulary does not have is refused.
    #[test]
    fn a_grammar_may_ask_for_tokens() {
        for said in said("root ::= <[5-7]> !<[0-19,25-99]>{2} \"w5\"", &[]) {
            let (text, finish) = said.unwrap();
            let numbers: Vec<u32> = text
                .split('w')
                .skip(1)
                .map(|n| n.parse().unwrap())
                .collect();
            // The last one is asked for by number, so its text fits nowhere.
            assert_eq!((finish, numbers.len()), (Finish::End, 3), "{text}");
            assert!((5..8).contains(&numbers[0]), "{text}");
            assert!(numbers[1..].iter().all(|n| (20..25).contains(n)), "{text}");
        }
        let error = said("root ::= <think>", &[]).remove(0).err().unwrap();
        assert!(
            error.to_string().contains("<think> is not one token"),
            "{error}"
        );
    }

    #[test]
    fn a_grammar_holds_whatever_the_model_would_say() {
        let model =
            Arc::new(Model::from_bytes(TinyModel::new("llama", TensorType::F32).build()).unwrap());
        let config = SessionConfig {
            threads: 1,
            ..Default::default()
        };
        let mut session = Session::new(model, config).unwrap();
        let grammar = Grammar::parse("root ::= (\"w5\" | \"w1\" [0-2]){3} \"w29\"?").unwrap();
        let grammar = Some(Arc::new(grammar));
        let mut texts = std::collections::HashSet::new();
        for seed in 0..40 {
            let options = Options {
                max_tokens: 20,
                sampler: SamplerConfig {
                    temperature: if seed == 0 { 0.0 } else { 2.0 },
                    seed,
                    ..Default::default()
                },
                grammar: grammar.clone(),
                ..Default::default()
            };
            let mut text = String::new();
            let stats = run_tokens(&mut session, &[1, 5, 9], &options, |piece| {
                text.push_str(piece);
                true
            })
            .unwrap();
            assert_eq!(stats.finish, Finish::End, "{text}");
            let mut rest = text.strip_suffix("w29").unwrap_or(&text);
            for _ in 0..3 {
                let part = ["w5", "w10", "w11", "w12"]
                    .iter()
                    .find_map(|part| rest.strip_prefix(part));
                rest = part.unwrap_or_else(|| panic!("{text}"));
            }
            assert_eq!(rest, "", "{text}");
            // An answer that nothing can follow ends without an end token.
            assert_eq!(
                stats.generated_tokens,
                if text.ends_with("w29") { 4 } else { 3 }
            );
            texts.insert(text);
        }
        assert!(texts.len() > 10, "{texts:?}");

        // Nothing in the vocabulary fits this one.
        let options = Options {
            grammar: Some(Arc::new(Grammar::parse("root ::= \"x\"").unwrap())),
            ..Default::default()
        };
        let stats = run_tokens(&mut session, &[1, 5, 9], &options, |_| true).unwrap();
        assert_eq!((stats.finish, stats.generated_tokens), (Finish::End, 0));
    }

    #[test]
    fn rates_handle_zero_time() {
        assert_eq!(rate(10, Duration::ZERO), 0.0);
        assert_eq!(rate(10, Duration::from_secs(2)), 5.0);
    }
}
