//! A [`Session`]: one conversation with a model.
//!
//! A session has its own context. What runs the model, the threads and the
//! buffers, can be shared: see [`Session::sibling`] and `shared.rs`.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::Model;
use super::adapter::{Applied, Scales};
use super::config::{LayerSpec, Mixer};
use super::context::{Context, Lean, Whole};
use super::cost::Cost;
use super::device::Devices;
use super::draft::{Drafter, Pick};
use super::encoder::{Card, Stack};
use super::forward::{Each, Part, Rotary, Sight, Start as RowStart, TOP_TOKENS, Want, Worker};
use super::inputs::Inputs;
use super::kept::Kept;
use super::kv::{CHUNK_POSITIONS, CacheType, KvCache};
use super::media::{Layout, Media, Prompt, Span, axes, is_media};
use super::profile::Profile;
use super::recurrent;
use super::rope::{RopeTables, rope_factors};
use super::shared::{Batch, Shared, Step};
use super::state::{Fingerprint, Reader, Writer};
use super::weights::Linear;
use crate::error::{Error, Result};
use crate::gguf::TensorInfo;
use crate::gpu::DeviceChoice;
use crate::kernels::Kernels;
use crate::pulse;

/// Context length used when the caller does not choose one.
const DEFAULT_CONTEXT: usize = 4096;

/// A context window as long as the one that the model was trained with
/// ([`SessionConfig::n_ctx`]).
pub const WHOLE_CONTEXT: usize = usize::MAX;

/// What [`Session::tokens`] has at positions that embeddings took. No
/// vocabulary has it. Rows of media have numbers of their own, which are
/// not this one (see [`Media::tokens`]).
pub const NO_TOKEN: u32 = u32::MAX;

/// What a model reads.
#[derive(Clone, Copy)]
pub enum Input<'a> {
    Tokens(&'a [u32]),
    /// Rows of `n_embd` floats that take the place of token embeddings, one
    /// for each position. The audio side of a speech model makes such rows.
    Embeddings(&'a [f32]),
}

impl Input<'_> {
    /// The positions it takes in a model `n_embd` wide.
    pub(super) fn positions(&self, n_embd: usize) -> Result<usize> {
        match self {
            Input::Tokens(tokens) => Ok(tokens.len()),
            Input::Embeddings(rows) if rows.len() % n_embd == 0 => Ok(rows.len() / n_embd),
            Input::Embeddings(rows) => Err(Error::invalid(format!(
                "{} floats are not rows of {n_embd}",
                rows.len()
            ))),
        }
    }
}

/// As much of `prompt` as can be read again: what comes before the first
/// row of embeddings that are not media the context kept.
fn readable(prompt: Prompt) -> Prompt {
    let tokens = prompt.tokens();
    let lost = (0..tokens.len()).find(|&at| is_media(tokens[at]) && prompt.media_at(at).is_none());
    match lost {
        Some(end) => prompt.slice(0..end),
        None => prompt,
    }
}

/// Options for a [`Session`].
#[derive(Clone, Default)]
pub struct SessionConfig {
    /// Context window in tokens. Zero picks the model's training context,
    /// capped at 4096, and [`WHOLE_CONTEXT`] all of it. Any size is accepted:
    /// the cache grows as it fills.
    pub n_ctx: usize,
    /// Threads to generate with. Zero picks one per performance core, and
    /// uses fewer of them where steps of one token are faster so.
    pub threads: usize,
    /// Threads to read prompts with. Zero picks one per physical core,
    /// efficiency cores included, unless `threads` is set, which it then
    /// follows. Reading a prompt is arithmetic that every core speeds up,
    /// where generating waits on memory.
    pub batch_threads: usize,
    /// Tokens evaluated together while reading a prompt. Zero picks 64, or
    /// 128 for a model with experts, and twice that on more than eight threads.
    /// It picks 512 where layers run on a GPU, and up to 2,048 on a card with
    /// room for that while no other session has to wait.
    /// Larger batches read prompts faster and use more scratch memory.
    pub batch: usize,
    /// Leave the number of threads and other sessions out of that choice. The
    /// last digits of what a prompt leaves depend on its batches, and with them
    /// now and then an answer. So a prompt then leaves the same on any number of
    /// threads, where it is read a little slower on more than eight and on cards.
    pub steady: bool,
    /// The kernel backend. `None` picks the fastest one the CPU supports.
    pub kernels: Option<&'static Kernels>,
    /// What the key/value cache stores: 16-bit floats by default, half the
    /// memory of 32-bit ones.
    pub cache: CacheType,
    /// Where the model runs: on the CPU by default.
    pub device: DeviceChoice,
    /// How many of the model's layers run on GPUs, counted from its end. The
    /// CPU runs the others. `None` for as many as fit.
    pub gpu_layers: Option<usize>,
}

impl SessionConfig {
    /// The size of the context that a session with `model` gets.
    fn context_for(&self, model: &Model) -> usize {
        let trained_with = model.config().n_ctx_train;
        match self.n_ctx {
            0 => trained_with.min(DEFAULT_CONTEXT),
            WHOLE_CONTEXT => trained_with,
            n_ctx => n_ctx,
        }
    }
}

/// One conversation with a model.
pub struct Session {
    model: Arc<Model>,
    /// What runs the model, and this session's number there.
    shared: Arc<Shared>,
    number: u64,
    /// The state of the conversation. Only away while a step is run.
    context: Option<Box<Context>>,
    config: SessionConfig,
    n_ctx: usize,
    /// Tokens of a prompt that are evaluated together, and how many there is room
    /// for. Then the threads that generate and that read prompts. All are as the
    /// worker has them.
    batch: usize,
    most: usize,
    threads: usize,
    batch_threads: usize,
    kernels: &'static Kernels,
    /// Logits for the token after the last evaluated one.
    logits: Vec<f32>,
    /// Logits of several tokens, for [`eval_rows`](Self::eval_rows). Empty
    /// until it is used.
    logit_rows: Vec<f32>,
    /// Whether the evaluation that runs needs only the logits of the most
    /// likely tokens ([`eval_top`](Self::eval_top)).
    top: bool,
    /// How much of each of the model's LoRA adapters is added.
    scales: Scales,
    /// The batch that the last step ran in.
    ran: Option<Batch>,
    /// A small model that guesses this one's next tokens.
    drafter: Option<Box<Drafter>>,
    /// Where the context is kept while a prompt is read, if anywhere.
    kept: Option<Arc<Kept>>,
    /// Whether prompts are read in batches of the same size whatever else runs.
    evenly: bool,
}

/// The start of a conversation that another can go on from. It shares the
/// memory of the conversation it was taken from, and keeps it.
pub struct Start {
    tokens: Vec<u32>,
    kv: KvCache,
    /// The media among the tokens.
    media: Vec<Span>,
    /// The scales that adapters had when it was read.
    applied: Applied,
    /// What of it was read in whole batches.
    whole: Whole,
    /// What runs the sessions it is good for.
    shared: Arc<Shared>,
}

impl Start {
    /// The tokens it holds, with the numbers of media rows in their places.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// How many tokens `prompt` begins with as well, of those that were read
    /// with the adapters as `applied` has them.
    pub fn held(&self, prompt: &[u32], applied: &Applied) -> usize {
        common(&self.tokens, prompt).min(self.applied.same(applied))
    }

    /// Lets go of every token from position `len` on, or from the start of
    /// the media that `len` falls in.
    pub fn truncate(&mut self, len: usize) {
        let len = self.floor(len);
        self.kv.truncate(len);
        self.tokens.truncate(len);
        self.media.retain(|span| span.end() <= len);
    }

    /// `len`, or the start of the media whose rows it falls among.
    fn floor(&self, len: usize) -> usize {
        let inside = self
            .media
            .iter()
            .find(|span| span.start < len && len < span.end());
        inside.map_or(len, |span| span.start)
    }
}

impl Session {
    /// The start of this conversation, for its siblings to go on from
    /// instead of reading the same tokens again: as much as fills whole
    /// chunks of the cache. `None` for a model whose blocks keep more than
    /// keys and values, or that attends over a window.
    pub fn start(&self) -> Option<Start> {
        let len = self.tokens().len() / CHUNK_POSITIONS * CHUNK_POSITIONS;
        let len = self.context().floor(len);
        if len == 0 {
            return None;
        }
        let media = self.context().media.iter();
        let media = media.filter(|span| span.end() <= len);
        Some(Start {
            tokens: self.tokens()[..len].to_vec(),
            kv: self.context().start(self.model.config(), len)?,
            media: media.cloned().collect(),
            applied: self.context().applied.clone(),
            whole: self.context().whole,
            shared: Arc::clone(&self.shared),
        })
    }

    /// Replaces the context with the first `len` tokens of `start`. The
    /// memory is shared until this conversation writes to it. Returns false,
    /// with nothing changed, when the start is not a sibling's. The logits
    /// are stale until the next [`eval`](Self::eval). A draft model that reads
    /// hidden states knows only what comes after the start.
    pub fn go_on_from(&mut self, start: &Start, len: usize) -> bool {
        let len = start.floor(len.min(start.tokens.len()));
        if !Arc::ptr_eq(&self.shared, &start.shared) || len == 0 {
            return false;
        }
        let Some(kv) = start.kv.start(len) else {
            return false;
        };
        let own = self.model.adapters().over(&[], &self.scales);
        let context = self.context_mut();
        context.go_on(&start.tokens[..len], kv, &start.media);
        context.whole = start.whole;
        context.whole.truncate(len);
        context.applied = start.applied.clone();
        context.applied.change(len, Arc::clone(own.at(0)));
        true
    }

    /// Starts an empty conversation with `model`.
    pub fn new(model: Arc<Model>, config: SessionConfig) -> Result<Session> {
        if model.is_draft() {
            return Err(Error::invalid(
                "this is a draft model, which only guesses for the model it was made for",
            ));
        }
        if model.is_diffusion() {
            return Err(Error::invalid(
                "this is a diffusion model, which a Diffuser runs",
            ));
        }
        if model.is_decision() {
            return Err(Error::invalid(
                "this is a decision model, which a Decider runs",
            ));
        }
        if model.is_encoder() || !model.config().causal {
            return Err(Error::invalid(match model.is_speech() {
                true => "this is the encoder of a speech model, which an Embedder runs",
                false => "this is an embedding or reranking model, which an Embedder runs",
            }));
        }
        Session::unchecked(model, config)
    }

    /// Whether the GPUs that a session of `config` would run on have room for as many layers
    /// of the model as they could run, with `margin` bytes more. `None` if such a session runs
    /// on the CPU, whatever room there is. The same for an [`Embedder`](super::Embedder), if
    /// the model is an encoder.
    pub fn fits_on_gpus(model: &Model, config: &SessionConfig, margin: u64) -> Option<bool> {
        if model.is_encoder() {
            return Card::has_room(model, &config.device, margin);
        }
        let n_ctx = config.context_for(model);
        let rope = RopeTables::new(model.config(), rope_factors(model, n_ctx));
        Devices::have_room(model, config, n_ctx, &rope, margin)
    }

    /// Starts a session for a model that guesses for another one, which may be
    /// a draft model that does nothing else. See
    /// [`set_drafter`](Self::set_drafter).
    pub fn for_drafting(model: Arc<Model>, config: SessionConfig) -> Result<Session> {
        match model.is_draft() {
            true => Session::unchecked(model, config),
            false => Session::new(model, config),
        }
    }

    /// Starts a session, also for a model that reads its whole input at
    /// once. Such an input must fit in one batch.
    pub(crate) fn unchecked(model: Arc<Model>, config: SessionConfig) -> Result<Session> {
        let c = model.config();
        let n_ctx = config.context_for(&model);
        if c.learned_positions && n_ctx > c.n_ctx_train {
            return Err(Error::invalid(format!(
                "this model has positions for {} tokens, not {n_ctx}",
                c.n_ctx_train
            )));
        }
        model.gguf().read_ahead();
        let worker = Worker::new(Arc::clone(&model), &config, n_ctx)?;
        let shared = Arc::new(Shared::new(worker, model.config().n_vocab));
        Ok(Session::with(model, config, n_ctx, &shared))
    }

    /// Starts a session, also for a model that reads its whole input at once,
    /// that keeps what it reads. Rows that are read later see it, and each
    /// other, as in [`eval_together`](Self::eval_together): Reverb reads its
    /// prompt once, and the sound that it makes again and again. A model that
    /// reads its input at once keeps nothing in [`unchecked`](Self::unchecked)
    /// sessions, nor in siblings of this one. It computes on the CPU.
    pub(crate) fn that_keeps(model: Arc<Model>, config: SessionConfig) -> Result<Session> {
        let config = SessionConfig {
            device: DeviceChoice::Cpu,
            gpu_layers: None,
            ..config
        };
        let mut session = Session::unchecked(model, config)?;
        if !session.model.config().causal {
            session.context_mut().kv.stay();
        }
        Ok(session)
    }

    /// An empty conversation that `shared` runs.
    fn with(
        model: Arc<Model>,
        config: SessionConfig,
        n_ctx: usize,
        shared: &Arc<Shared>,
    ) -> Session {
        let number = shared.enter();
        let worker = shared.worker();
        let context = Context::new(
            &model,
            config.cache,
            n_ctx,
            worker.kernels(),
            worker.devices(),
        );
        Session {
            context: Some(Box::new(context)),
            logits: vec![0.0; model.config().n_vocab],
            batch: worker.batch(),
            most: worker.most(),
            threads: worker.threads(),
            batch_threads: worker.batch_threads(),
            kernels: worker.kernels(),
            shared: Arc::clone(shared),
            number,
            scales: Arc::clone(model.adapters().scales()),
            model,
            config,
            n_ctx,
            logit_rows: Vec::new(),
            top: false,
            ran: None,
            drafter: None,
            kept: None,
            evenly: false,
        }
    }

    /// Starts another conversation with the same model and settings, which
    /// shares this session's threads and buffers. Besides what its context
    /// grows to, it costs the logits of one token.
    ///
    /// Sessions that share may be used from different threads. The tokens
    /// they generate at the same time are computed together, which takes
    /// hardly longer than one of them, and an answer does not depend on what
    /// else runs. They take turns reading prompts, a batch at a time.
    ///
    /// A draft model comes along, as a sibling of this one's. The adapters
    /// have the model's own scales.
    pub fn sibling(&self) -> Session {
        let mut sibling = Session::with(
            Arc::clone(&self.model),
            self.config.clone(),
            self.n_ctx,
            &self.shared,
        );
        if let Some(drafter) = &self.drafter {
            sibling.use_drafter(drafter.sibling());
        }
        sibling
    }

    /// Says that this session's answer is over, so that those it shares with
    /// do not wait for its next token. They would notice by themselves.
    pub fn rest(&self) {
        self.shared.rest(self.number);
    }

    /// A session of `blocks`, a model without a vocabulary
    /// ([`Model::of_blocks`]), that goes on from all that this one holds: its
    /// rows attend to the keys and values of this session's tokens as if the
    /// two models were one. The cache is shared until one of them writes to
    /// it, so that this takes no memory of its own. It computes on the CPU,
    /// with this session's settings, and has room for as many places as the
    /// blocks were trained with.
    ///
    /// An error where the blocks of the two models do not keep the same, or
    /// where this one's cache is on a GPU.
    pub(crate) fn beside(&self, blocks: &Arc<Model>) -> Result<Session> {
        let config = SessionConfig {
            n_ctx: self.n_ctx.max(blocks.config().n_ctx_train),
            device: DeviceChoice::Cpu,
            gpu_layers: None,
            ..self.config.clone()
        };
        let len = self.tokens().len();
        let mut session = Session::unchecked(Arc::clone(blocks), config)?;
        let kv = self.context().start(self.model.config(), len);
        let kv = kv
            .filter(|kv| kv.is_here() && kv.fits(&session.context().kv))
            .ok_or_else(|| {
                Error::invalid("those blocks cannot read what this session's model keeps")
            })?;
        let tokens = self.tokens().to_vec();
        let media = self.context().media.clone();
        session.context_mut().go_on(&tokens, kv, &media);
        Ok(session)
    }

    /// Whether all of its context is in this machine's own memory.
    pub(crate) fn is_on_cpu(&self) -> bool {
        self.context().kv.is_here()
    }

    /// An empty session of this one's model that computes on the CPU, which
    /// is a sibling where this one does.
    pub(crate) fn on_cpu(&self) -> Result<Session> {
        if self.is_on_cpu() {
            return Ok(self.sibling());
        }
        let config = SessionConfig {
            n_ctx: self.n_ctx,
            device: DeviceChoice::Cpu,
            gpu_layers: None,
            ..self.config.clone()
        };
        Session::new(Arc::clone(&self.model), config)
    }

    /// Evaluates `rows` after what the session holds, each of which attends
    /// to all of them and to all before them, and calls `each` with the final
    /// hidden state of every one. The session then holds what it held before,
    /// as a flow that evaluates its rows again and again has it.
    pub(crate) fn eval_together(
        &mut self,
        rows: &[f32],
        mut each: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        let held = self.tokens().len();
        self.run_together(rows, Goal::Hidden(&mut each))?;
        self.truncate(held);
        Ok(())
    }

    /// Evaluates `rows` as [`eval_together`](Self::eval_together) does, and
    /// holds them from then on.
    pub(crate) fn read_together(&mut self, rows: &[f32]) -> Result<()> {
        self.run_together(rows, Goal::State)
    }

    /// Has the rows that are read from now on pay more attention to these
    /// positions than the model does by itself: `bias` is added to their
    /// scores. An empty range is for none. Only the CPU knows it, and only
    /// attention over all of the context.
    pub(crate) fn lean_on(&mut self, positions: Range<usize>, bias: f32) {
        debug_assert!(self.is_on_cpu());
        let lean = Lean { positions, bias };
        self.context_mut().lean = Some(lean).filter(|lean| !lean.positions.is_empty());
    }

    /// Evaluates `rows`, which attend to each other and to all before them, as
    /// one batch.
    fn run_together(&mut self, rows: &[f32], goal: Goal<'_>) -> Result<()> {
        let count = Input::Embeddings(rows).positions(self.model.config().n_embd)?;
        self.check_room(count)?;
        let shown = goal.shows_rows();
        let fits = (self.shared).alone(self.number, |worker| worker.fit(count, shown));
        if !fits {
            return Err(Error::unsupported(
                "more rows than a batch that attend both ways, on a GPU",
            ));
        }
        let place = Place {
            axes: &[],
            together: true,
            experts: false,
        };
        let tokens = vec![NO_TOKEN; count];
        self.run_placed(&tokens, rows, goal, false, place);
        Ok(())
    }

    /// Reads all of `prompt` in one batch, as a model that attends both ways
    /// needs it, and calls `each` with the final hidden state of every place,
    /// as [`eval_hidden`](Self::eval_hidden) does. `sight` says which rows see
    /// which. The session is empty before and after.
    pub(crate) fn read_whole(
        &mut self,
        prompt: &Prompt,
        sight: Sight<'_>,
        mut each: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        debug_assert!(!self.model.config().causal);
        self.clear();
        self.admit_prompt(prompt, 0, true)?;
        if !self
            .shared
            .alone(self.number, |worker| worker.fit(prompt.len(), true))
        {
            return Err(Error::unsupported(
                "a prompt that is longer than a batch and read both ways, on a GPU",
            ));
        }
        let grid = self.model.config().places_media();
        let media = || prompt.media().iter().map(|placed| &placed.media);
        let width = media().next().map_or(0, |media| media.width());
        if media().any(|media| media.width() != width || grid && media.canvas().is_some()) {
            return Err(Error::unsupported(
                "media of these kinds in a prompt that is read both ways",
            ));
        }
        let spans = prompt.media().iter().map(|placed| Span {
            start: placed.start,
            media: Arc::clone(&placed.media),
            positions: placed.media.positions(grid),
        });
        let spans: Vec<Span> = spans.collect();
        let places = match grid && !spans.is_empty() {
            true => axes(&spans, 0..prompt.len()),
            false => Vec::new(),
        };
        let rotary = (!places.is_empty()).then_some(Rotary::Axes(&places));
        let rows: Vec<&[f32]> = media().map(|media| media.rows()).collect();
        let rows = rows.concat();
        let context = self.context.as_mut().expect(HERE);
        context.media = spans;
        self.shared.alone(self.number, |worker| {
            let part = placed(context, prompt.tokens(), &rows, rotary, (false, false));
            worker.forward(&mut [part.seeing(sight)], Want::Hidden(&mut each));
        });
        pulse::has_read(prompt.len());
        self.clear();
        Ok(())
    }

    fn context(&self) -> &Context {
        self.context.as_ref().expect(HERE)
    }

    pub(super) fn context_mut(&mut self) -> &mut Context {
        self.context.as_mut().expect(HERE)
    }

    /// Gives this session a smaller model that guesses its next tokens
    /// while it generates (see [`Options::guess`](crate::generate::Options)).
    /// The vocabularies must be the same, and the smaller model one that
    /// can be cut back (see [`max_rows`](Self::max_rows)). A draft model that
    /// reads hidden states must have been made for this session's model, and
    /// knows only what is evaluated from here on.
    pub fn set_drafter(&mut self, drafter: Session) -> Result<()> {
        let (draft, own) = (drafter.model.tokenizer(), self.model.tokenizer());
        if !draft.same_vocabulary(own) {
            return Err(Error::invalid(
                "the draft model has another vocabulary, so it cannot guess for this one",
            ));
        }
        if drafter.max_rows() == 1 {
            return Err(Error::invalid(
                "a draft model takes its wrong guesses back, which this one cannot",
            ));
        }
        if drafter.model.decoder_start().is_some() || self.model.decoder_start().is_some() {
            return Err(Error::unsupported(
                "draft models with encoders, or for models with one",
            ));
        }
        let drafter = Drafter::new(&self.model, drafter)?;
        if drafter.given().is_some() && !self.places().is_empty() {
            return Err(Error::unsupported(
                "a draft model that reads the hidden states of a model on a GPU",
            ));
        }
        self.use_drafter(drafter);
        Ok(())
    }

    /// Lets the block that some models have for multi-token prediction guess
    /// this session's next tokens while it generates. Returns whether there is
    /// one that can. It knows only what is evaluated from here on.
    pub fn use_predictor(&mut self) -> Result<bool> {
        if !self.places().is_empty() {
            return Ok(false);
        }
        let Some(block) = self.model.predictor()? else {
            return Ok(false);
        };
        let config = SessionConfig {
            n_ctx: self.n_ctx,
            device: DeviceChoice::Cpu,
            gpu_layers: None,
            ..self.config.clone()
        };
        let session = Session::unchecked(Arc::new(block), config)?;
        let drafter = Drafter::new(&self.model, session)?;
        self.use_drafter(drafter);
        Ok(true)
    }

    fn use_drafter(&mut self, drafter: Drafter) {
        drafter.share_threads(&self.shared.worker());
        self.context_mut().given = drafter.given();
        self.drafter = Some(Box::new(drafter));
    }

    /// Whether a draft model guesses for this session.
    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    /// Whether it makes all of its guesses in one run, however many they are.
    pub(crate) fn drafts_at_once(&self) -> bool {
        self.drafter
            .as_ref()
            .is_some_and(|drafter| drafter.at_once())
    }

    /// Adds up to `limit` tokens to `out` that the draft model, if there is
    /// one, takes to follow the context and `next`. `pick` chooses each of
    /// them by the scores of all. The tokens are expected to be evaluated next,
    /// and sessions that share with this one wait for that. Returns how long
    /// it took, without the wait for others.
    pub fn draft(
        &mut self,
        next: u32,
        limit: usize,
        out: &mut Vec<u32>,
        pick: Pick<'_>,
    ) -> Duration {
        let (Some(drafter), Some(context)) = (&mut self.drafter, &mut self.context) else {
            return Duration::ZERO;
        };
        self.shared.draft(self.number, || {
            // What it still has to read of the text is not the cost of a guess.
            drafter.catch_up(context);
            let begun = Instant::now();
            let mut places = 0;
            drafter.guess(context, next, limit, out, &mut |place| {
                places += 1;
                pick(place)
            });
            // Some models make a block of guesses in one run.
            let runs = if drafter.at_once() {
                places.min(1)
            } else {
                places
            };
            (runs, begun.elapsed())
        })
    }

    /// The batch that the last token ran in, or the last few
    /// ([`eval_rows`](Self::eval_rows)). None before there is one.
    pub(crate) fn last_batch(&self) -> Option<Batch> {
        self.ran
    }

    /// Looks at the GPUs that run the model, for tests.
    #[cfg(test)]
    pub(super) fn on_devices<R>(&self, look: impl FnOnce(&Devices) -> R) -> Option<R> {
        self.shared.worker().devices().map(look)
    }

    /// Has guesses cost nothing from here on, for tests.
    #[cfg(test)]
    pub(crate) fn guess_freely(&self) {
        *self.shared.cost() = Cost::free();
    }

    /// How many of the next token and its guesses, `rows` together, can be evaluated
    /// without a wait for a GPU's shaders. Those that are missing are made
    /// meanwhile.
    pub(crate) fn ready_rows(&self, rows: usize) -> usize {
        self.shared.ready_rows(rows)
    }

    /// How many of the next token and its guesses, `rows` together, one step may
    /// evaluate and compute what steps of a single token would.
    pub(crate) fn rows_alike(&self, rows: usize) -> usize {
        self.context().kv.rows_alike(rows)
    }

    /// What generating takes, as this session and those that it shares with
    /// found so far.
    pub(crate) fn cost(&self) -> Cost {
        *self.shared.cost()
    }

    /// Has the context kept while the prompt that comes next is read, or no
    /// more. Tokens that are read again to go back are not to be kept.
    pub(crate) fn keep_in(&mut self, kept: Option<Arc<Kept>>) {
        self.kept = kept;
    }

    /// Has prompts read in batches of the same size, whatever other sessions do, or no
    /// more. What a prompt leaves is the same to the last digit then.
    pub(crate) fn read_evenly(&mut self, evenly: bool) {
        self.evenly = evenly;
    }

    /// How many of the `left` tokens of a prompt come into the next batch at most. Where
    /// that is more than a usual batch, a GPU has no room to show the rows.
    fn rows_to_read(&self, goal: &Goal<'_>, left: usize) -> usize {
        let many = match self.evenly {
            true => self.batch,
            false => (self.shared).rows_to_read(self.number, self.batch, self.most),
        };
        match goal {
            Goal::Hidden(_) => self.batch,
            // Only the last batch shows its rows.
            Goal::End(_) => {
                let before = left.saturating_sub(1) / self.batch * self.batch;
                many.min(before.max(self.batch))
            }
            _ => many,
        }
    }

    /// Brings the start of a prompt to the drive if it is kept and it is time to.
    fn keep(&self) {
        if let Some(kept) = self.kept.as_ref().filter(|kept| kept.is_due()) {
            kept.save(self, &[]);
        }
    }

    /// Evaluates tokens of a draft model's context, from rows that it made of
    /// what its target computed. They come at the end of the context, unless
    /// `place` has another position for them, or rotary positions.
    pub(super) fn run_from(
        &mut self,
        tokens: &[u32],
        start: RowStart<'_>,
        place: Option<Rotary<'_>>,
        want: Want<'_>,
    ) {
        let context = self.context.as_mut().expect(HERE);
        self.shared.alone(self.number, |worker| {
            let part = Part::new(context, tokens).from(start);
            let part = match place {
                Some(Rotary::From(position)) => part.at(position),
                Some(axes) => part.placed(axes, false),
                None => part,
            };
            worker.forward(&mut [part], want);
        });
    }

    /// Runs on the threads of `worker`, if they are as many.
    pub(super) fn share_threads(&self, worker: &Worker) {
        self.shared.worker().share_threads(worker);
    }

    /// The model this session runs.
    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// Tokens evaluated together at most.
    pub(super) fn batch(&self) -> usize {
        self.batch
    }

    /// The context window in tokens.
    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    /// The tokens in the context, in order, the numbers of media rows in
    /// their places (see [`Media::tokens`]), and [`NO_TOKEN`] for those that
    /// other embeddings took the place of.
    pub fn tokens(&self) -> &[u32] {
        &self.context().tokens
    }

    /// The context as a prompt: its tokens, and the media among them.
    pub fn prompt(&self) -> Prompt {
        let context = self.context();
        context.prompt_of(0..context.tokens.len())
    }

    /// Number of threads the session generates with, at most.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// How many of them generate now. Unless their number was asked for, steps
    /// of one token use as many as were the fastest so far.
    pub fn active_threads(&self) -> usize {
        self.shared.worker().active_threads()
    }

    /// Number of threads the session reads prompts with.
    pub fn batch_threads(&self) -> usize {
        self.batch_threads
    }

    /// The layers that run on GPUs: the name of each, and its layers. Empty
    /// when the CPU runs all.
    pub fn places(&self) -> Vec<(String, Range<usize>)> {
        let worker = self.shared.worker();
        worker.devices().map_or(Vec::new(), Devices::places)
    }

    /// Whether rows of floats may take the place of the embeddings of some
    /// tokens where the layers run: always on the CPU, and on GPUs whose
    /// backend has what that takes.
    fn takes_rows(&self) -> bool {
        let worker = self.shared.worker();
        worker.devices().is_none_or(Devices::takes_rows)
    }

    /// Bytes of device memory that the model takes there, and that this
    /// session's context does.
    pub fn device_bytes(&self) -> (u64, u64) {
        let worker = self.shared.worker();
        let model = worker.devices().map_or(0, Devices::bytes);
        (model, self.context().kv.device_bytes())
    }

    /// Bytes of device memory that this session's context may still take, when a
    /// conversation fills it. What else is to run on the same card should leave
    /// that much free.
    pub fn device_growth(&self) -> u64 {
        self.context().kv.device_growth(self.n_ctx())
    }

    /// Name of the kernel backend in use.
    pub fn kernels(&self) -> &'static str {
        self.kernels.name
    }

    /// The kernels in use.
    pub(super) fn table(&self) -> &'static Kernels {
        self.kernels
    }

    /// Bytes of memory held for the context: the key/value cache and the
    /// convolution state, here and on GPUs.
    pub fn cache_bytes(&self) -> usize {
        let context = self.context();
        context.bytes() + context.kv.device_bytes() as usize
    }

    /// Starts or stops timing the stages of every forward pass. Starting
    /// resets the timings.
    pub fn set_profiling(&mut self, on: bool) {
        self.shared.worker().set_profiling(on);
    }

    /// The stage timings gathered since profiling was turned on.
    pub fn profile(&self) -> Option<Profile> {
        self.shared.worker().profile()
    }

    /// Has what goes into each weight matrix added up from now on, or no longer.
    /// Returns what there was until now. Layers on a GPU leave nothing.
    pub(crate) fn add_up_inputs(&mut self, on: bool) -> Option<Box<Inputs>> {
        self.shared.worker().add_up_inputs(on)
    }

    /// Scores for the token that follows the context, one per vocabulary
    /// entry. Meaningful after [`eval`](Self::eval) has run on at least one
    /// token.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Says that the tokens evaluated next are a prompt, up to the next
    /// call of [`start_answer`](Self::start_answer). Layers that attend over
    /// a window may then drop what the window leaves behind while it is
    /// read, since a later cut-back inside a prompt still re-reads tokens.
    pub fn start_prompt(&mut self) {
        self.context_mut().start_prompt();
    }

    /// Says that an answer starts at the end of the context. Layers that
    /// attend over a window keep what a cut-back to here needs, and may drop
    /// the rest. A cut-back before this point reads the tokens again from
    /// the start.
    ///
    /// Only sessions that call this and [`start_prompt`](Self::start_prompt)
    /// save memory that way, as the generation loop does. Others keep all of
    /// the cache.
    pub fn start_answer(&mut self) {
        self.context_mut().start_answer();
    }

    /// Removes every token from position `len` on. The logits are stale
    /// until the next [`eval`](Self::eval). Media is not taken apart: where
    /// `len` falls among its rows, all of them go.
    ///
    /// A model with convolution or recurrent blocks may have to read tokens
    /// before `len` again to rebuild their state (see `conv.rs` and
    /// `recurrent.rs`). So may one that attends over a window, when what
    /// the window at `len` needs was freed (see
    /// [`start_answer`](Self::start_answer)). Media is read again from the
    /// rows the context keeps of it. Other embeddings cannot be read again,
    /// so the context then ends before the first of them.
    pub fn truncate(&mut self, len: usize) {
        let len = self.context().floor(len);
        if len < self.tokens().len() {
            let again = self.context_mut().truncate(len);
            self.read_again(again);
        }
    }

    /// Brings a context from a file up to its last token. Recurrent states may
    /// be a few guesses behind the rest of it. They are read as guesses again,
    /// and leave what they did to the last bit.
    pub(super) fn catch_up(&mut self) {
        let len = self.tokens().len();
        let again = self.context_mut().truncate(len);
        let tokens = again.tokens();
        let are_guesses = !tokens.is_empty() && tokens.len() <= self.max_rows();
        match are_guesses && !tokens.iter().any(|&token| is_media(token)) {
            true => self.step(tokens, &[], true, false),
            false => self.read_again(again),
        }
    }

    /// Reads what a cut-back or a shift left to be read again, as far as it
    /// can be.
    fn read_again(&mut self, again: Prompt) {
        let again = readable(again);
        if !again.is_empty() {
            self.run_prompt(&again, 0, Goal::State);
        }
    }

    /// Removes tokens `keep..keep + discard` from the context and moves the
    /// later ones down to close the gap. This is how a full context makes
    /// room for more: see [`Overflow`](crate::generate::Overflow).
    ///
    /// The moved tokens are not read again. Their cached keys are rotated
    /// back by `discard` positions, which rotary embeddings allow: a key
    /// rotated for position `p` and then back by `d` is the key for `p - d`.
    /// What the kept tokens took from the removed ones stays in their
    /// cache, as in llama.cpp's context shift. The last few tokens always
    /// stay, since a convolution's state is made of them. The logits are
    /// stale until the next [`eval`](Self::eval).
    pub fn shift(&mut self, keep: usize, discard: usize) {
        if let (Some(drafter), Some(context)) = (&mut self.drafter, &mut self.context) {
            drafter.catch_up(context);
        }
        let before = self.tokens().len();
        if let Some(rest) = self.shift_context(keep, discard) {
            // What is read again has the adapters it had.
            let applied = self.context().applied.clone();
            self.clear();
            self.context_mut().applied = applied;
            self.read_again(rest);
        } else if let Some(drafter) = &mut self.drafter {
            let len = self.context.as_ref().expect(HERE).tokens.len();
            drafter.shift(keep, before - len);
        }
    }

    /// The same without reading anything again. Returns the tokens that have
    /// to be, when the context cannot be moved.
    pub(super) fn shift_context(&mut self, keep: usize, discard: usize) -> Option<Prompt> {
        let worker = self.shared.worker();
        let context = self.context.as_mut().expect(HERE);
        context.shift(&self.model, worker.rope(), keep, discard)
    }

    /// How much of each of the model's LoRA adapters is added.
    pub fn adapters(&self) -> &Scales {
        &self.scales
    }

    /// Sets how much of each of the model's LoRA adapters is added to what
    /// is read from here on, in the order they were loaded. The model's own
    /// scales hold otherwise. What the context holds stays as it was read.
    ///
    /// An adapter that a sequence of tokens turns on (aLoRA) is added where
    /// the prompt of an answer has them ([`generate`](crate::generate)), and
    /// to nothing before. To evaluate tokens with one, see
    /// [`adapt`](Self::adapt).
    pub fn set_adapters(&mut self, scales: &[f32]) -> Result<()> {
        let adapters = self.model.adapters();
        adapters.check(scales)?;
        self.scales = scales.into();
        let applied = adapters.over(&[], &self.scales);
        let len = self.tokens().len();
        let now = Arc::clone(applied.at(0));
        self.context_mut().applied.change(len, now);
        Ok(())
    }

    /// The scales that adapters had at each place of the context, and have for
    /// what is read next.
    pub fn applied(&self) -> &Applied {
        &self.context().applied
    }

    /// Gives the model's LoRA adapters the scales that `applied` has for each
    /// place of the context. From the first place on that was read with
    /// others, the context is cut off.
    pub fn adapt(&mut self, applied: Applied) {
        self.truncate(applied.same(&self.context().applied));
        self.context_mut().applied = applied;
    }

    /// How many tokens of `prompt` need not be read again: those that the
    /// context begins with as well, up to where it was read with adapters of
    /// other scales than `applied` has. In a model whose encoder reads
    /// prompts, those that this read.
    pub fn held(&self, prompt: &[u32], applied: &Applied) -> usize {
        let context = self.context();
        match &context.encoded {
            Some(encoded) if encoded.scales != *applied.at(0) => 0,
            Some(encoded) => common(&encoded.tokens, prompt),
            None => common(&context.tokens, prompt).min(context.applied.same(applied)),
        }
    }

    /// How many of the first `len` tokens of the context are what a prompt of
    /// `end` tokens that begins with them would leave, to the last bit: those
    /// that were read in whole batches from the start, for the most part.
    pub(crate) fn whole(&self, len: usize, end: usize) -> usize {
        self.context().whole(len, end)
    }

    /// Empties the context without reading anything again, whatever state it
    /// is in.
    pub(super) fn reset(&mut self) {
        self.context_mut().reset();
    }

    /// A hash of what a saved context depends on: the model, how it rotates
    /// positions in this session, and what the cache stores.
    pub(super) fn fingerprint(&self) -> Fingerprint {
        let mut hash = Fingerprint::new();
        let model = &self.model;
        hash.add(&(model.config().n_layer as u64).to_le_bytes());
        hash.add(&(model.config().n_vocab as u64).to_le_bytes());
        hash.add(self.context().kv.ty().name().as_bytes());
        for (scale, freqs) in self.shared.worker().rope().settings() {
            hash.add(&scale.to_le_bytes());
            for frequency in freqs {
                hash.add(&frequency.to_le_bytes());
            }
        }
        model.adapters().mark(&mut hash);
        // Whether the indexer's keys are kept depends on the context's size.
        if model.config().indexer_for(self.n_ctx).is_some() {
            hash.add(b"indexer");
        }
        // The size and the start of some tensors, so that models of the same
        // shape are told apart without reading them.
        let file = model.gguf();
        let tensors = file.tensors();
        hash.add(&(tensors.len() as u64).to_le_bytes());
        let some = (0..64).filter_map(|index| tensors.get(index * tensors.len() / 64));
        let start = |tensor: &TensorInfo| tensor.offset..tensor.offset + tensor.size.min(64);
        file.mapping().read_soon(some.clone().map(start));
        for tensor in some {
            let data = file.tensor_data(tensor);
            hash.add(&(data.len() as u64).to_le_bytes());
            hash.add(&data[..data.len().min(64)]);
        }
        hash
    }

    /// Writes what the model keeps of the context, or what someone lacks who
    /// has its first `since` tokens.
    pub(super) fn save_states(&self, since: Option<usize>, out: &mut Writer<'_>) -> Result<()> {
        self.context().save_states(since, out)
    }

    /// The start of the context that was read in whole batches.
    pub(super) fn whole_start(&self) -> Whole {
        self.context().whole
    }

    /// Puts it back in a context that was restored.
    pub(super) fn set_whole_start(&mut self, whole: Whole) {
        self.context_mut().whole = whole;
    }

    /// The media in the context.
    pub(super) fn media_spans(&self) -> &[Span] {
        &self.context().media
    }

    /// Puts back the media of a context that was restored.
    pub(super) fn set_media(&mut self, media: Vec<Span>) {
        self.context_mut().media = media;
    }

    /// Puts back what a restored context was read with: the scales of the
    /// adapters at each place, and what they were for the encoder. What is
    /// read next has those of this session.
    pub(super) fn set_applied(&mut self, applied: Applied, encoded: Option<Scales>) {
        let own = self.model.adapters().over(&[], &self.scales);
        let context = self.context_mut();
        context.applied = applied;
        let len = context.tokens.len();
        context.applied.change(len, Arc::clone(own.at(0)));
        if let (Some(encoder), Some(scales)) = (&mut context.encoded, encoded) {
            encoder.scales = scales;
        }
    }

    /// The scales that adapters had when the encoder read its tokens, in a
    /// model that has one.
    pub(super) fn encoded_with(&self) -> Option<&Scales> {
        let encoded = self.context().encoded.as_ref();
        encoded.map(|encoded| &encoded.scales)
    }

    /// Reads what [`save_states`](Self::save_states) wrote for `tokens` into
    /// a context that is empty, or has the first ones of them.
    pub(super) fn restore_states(
        &mut self,
        tokens: Vec<u32>,
        input: &mut Reader<'_>,
    ) -> Result<()> {
        let sizes = (self.n_ctx, self.model.config().n_vocab);
        self.context_mut().restore_states(tokens, sizes, input)
    }

    /// Empties the context.
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Reads `tokens` with the encoder of a model that has one (T5), and
    /// empties the context. What is evaluated then, from the model's
    /// [`decoder_start`](super::Model::decoder_start) on, is written about
    /// them.
    pub fn encode(&mut self, tokens: &[u32]) -> Result<()> {
        let cross = self.model.weights().extras.cross.as_ref();
        let Some(encoder) = cross.and_then(|cross| cross.encoder.as_ref()) else {
            return Err(Error::invalid("this model has no encoder to read with"));
        };
        encoder.check(self.model.config(), Input::Tokens(tokens))?;
        self.attend_to(tokens, None)
    }

    /// Has the decoder of a model that
    /// [attends to media](super::Model::attends_to_media) attend to `media`
    /// from here on, and empties the context. What is evaluated then, from the
    /// model's [`decoder_start`](super::Model::decoder_start) on, is written
    /// about it. It has at most as many rows as the context has places.
    pub fn encode_media(&mut self, media: &Media) -> Result<()> {
        if !self.model.attends_to_media() {
            return Err(Error::invalid("this model reads media in its prompt"));
        }
        let wanted = self.model.config().n_embd;
        if media.width() != wanted {
            return Err(Error::invalid(format!(
                "media of rows of {} floats for a model that attends to {wanted}",
                media.width(),
            )));
        }
        let tokens: Vec<u32> = media.tokens().collect();
        self.attend_to(&tokens, Some(media.rows()))
    }

    /// Empties the context, and keeps what an encoder makes of `tokens`, or
    /// the `rows` that they stand for.
    fn attend_to(&mut self, tokens: &[u32], rows: Option<&[f32]>) -> Result<()> {
        if tokens.len() > self.n_ctx {
            return Err(Error::ContextFull {
                n_ctx: self.n_ctx,
                needed: tokens.len(),
            });
        }
        self.clear();
        let context = self.context.as_mut().expect(HERE);
        self.shared
            .alone(self.number, |worker| worker.encode(context, tokens, rows));
        Ok(())
    }

    /// The tokens the encoder has read last, in a model that has one, or the
    /// numbers that stand for the rows of media that the decoder attends to.
    pub fn encoded(&self) -> &[u32] {
        let encoded = self.context().encoded.as_ref();
        encoded.map_or(&[], |encoded| &encoded.tokens)
    }

    /// Appends `tokens` to the context and computes the logits for the
    /// token after them.
    pub fn eval(&mut self, tokens: &[u32]) -> Result<()> {
        self.eval_top(tokens, None)
    }

    /// Like [`eval`](Self::eval), where only the `top` most likely tokens
    /// after a single one need their logits, as a sampler's
    /// [`top_needed`](crate::sampler::Sampler::top_needed) says. A GPU
    /// behind a slow bus then sends only those, and the others are negative
    /// infinity. `None` gives all of them.
    pub fn eval_top(&mut self, tokens: &[u32], top: Option<usize>) -> Result<()> {
        self.check(tokens)?;
        self.top = top.is_some_and(|top| top <= TOP_TOKENS);
        self.run(tokens, Goal::Last);
        Ok(())
    }

    /// Like [`eval`](Self::eval), for rows that take the place of token
    /// embeddings, as [`Input::Embeddings`] has them. Some models
    /// [take none](super::Model::takes_embeddings).
    pub fn eval_embeddings(&mut self, rows: &[f32]) -> Result<()> {
        self.run_input(Input::Embeddings(rows), Goal::Last)
    }

    /// Like [`eval`](Self::eval), for a piece of media: its rows go where
    /// tokens would, placed as it says, and the context keeps it. See
    /// [`eval_prompt`](Self::eval_prompt).
    pub fn eval_media(&mut self, media: &Arc<Media>) -> Result<()> {
        let mut prompt = Prompt::default();
        // Rows that go before the media count from its place in the context.
        prompt.push_media_after(Arc::clone(media), self.tokens().len());
        self.eval_prompt(&prompt, 0)
    }

    /// Like [`eval_media`](Self::eval_media), but `each` gets the final hidden
    /// states of the rows, as [`eval_hidden`](Self::eval_hidden) has them. The
    /// logits are stale then.
    pub fn eval_media_hidden(
        &mut self,
        media: &Arc<Media>,
        mut each: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        let mut prompt = Prompt::default();
        prompt.push_media_after(Arc::clone(media), self.tokens().len());
        self.read_prompt(&prompt, 0, Goal::Hidden(&mut each))
    }

    /// Appends places `from..` of `prompt` to the context: its tokens, and
    /// the rows of its media where they stand. Computes the logits after the
    /// last of them.
    ///
    /// The rows of an image take rotary positions by their line and column
    /// in a model that rotates that way (M-RoPE), and an image takes as many
    /// positions there as its longer side. The rows of media that attend to
    /// each other both ways (Gemma 3's images) are read in one batch, for
    /// which the buffers grow if they have to. On a GPU, whose buffers do not
    /// grow, they have to fit into a batch. Whether the model reads media where
    /// it runs, [`takes_media`](Self::takes_media) says.
    pub fn eval_prompt(&mut self, prompt: &Prompt, from: usize) -> Result<()> {
        self.read_prompt(prompt, from, Goal::Last)
    }

    /// [`eval_prompt`](Self::eval_prompt) for a goal of the last place, or of
    /// the media that ends the prompt.
    fn read_prompt(&mut self, prompt: &Prompt, from: usize, goal: Goal<'_>) -> Result<()> {
        self.admit_prompt(prompt, from, goal.shows_rows())?;
        self.run_prompt(prompt, from, goal);
        Ok(())
    }

    /// Reads `prompt` for the final hidden state of its last place, which
    /// [`logits_among`](Self::logits_among) reads. The context goes back to
    /// where the prompt differs from it.
    ///
    /// The prompts of a group all begin with the first `shared` places. The
    /// recurrent states are kept there, where the next prompt goes back to,
    /// and not before the last token.
    pub(super) fn read_to_end(&mut self, prompt: &Prompt, shared: usize) -> Result<Vec<f32>> {
        let from = self.read_start(prompt, shared, prompt.len().saturating_sub(1))?;
        let mut state = vec![0.0; self.model.config().n_embd];
        self.run_prompt(prompt, from, Goal::End(&mut state));
        Ok(state)
    }

    /// The first part of that: goes back to where `prompt` differs from the
    /// context, at place `last` at the latest, and reads what is missing of
    /// the first `shared` places, which are not more than `last`. Returns how
    /// many places of the prompt are read.
    pub(super) fn read_start(
        &mut self,
        prompt: &Prompt,
        shared: usize,
        last: usize,
    ) -> Result<usize> {
        let held = common(self.tokens(), prompt.tokens());
        self.truncate(prompt.floor(held.min(last)));
        let from = self.tokens().len();
        self.admit_prompt(prompt, from, true)?;
        if from >= shared {
            return Ok(from);
        }
        self.run_prompt(&prompt.slice(0..shared), from, Goal::Start);
        self.context_mut().save_recurrent();
        Ok(shared)
    }

    /// Whether places `from..` of `prompt` can be appended to the context, and read for a
    /// goal that [shows](Goal::shows_rows) rows, if `shown`. Makes room for them.
    fn admit_prompt(&mut self, prompt: &Prompt, from: usize, shown: bool) -> Result<()> {
        if from >= prompt.len() {
            return Err(Error::invalid("nothing to evaluate"));
        }
        if prompt.floor(from) != from {
            return Err(Error::invalid(
                "a prompt is read from the start of its media",
            ));
        }
        if !prompt.is_whole() {
            return Err(Error::invalid(
                "the prompt has numbers of media without the media",
            ));
        }
        if self.model.is_draft() {
            return Err(Error::invalid("a draft model reads no tokens by itself"));
        }
        let n_vocab = self.model.config().n_vocab;
        let tokens = &prompt.tokens()[from..];
        let outside = |&&token: &&u32| !is_media(token) && token as usize >= n_vocab;
        if let Some(&bad) = tokens.iter().find(outside) {
            return Err(Error::invalid(format!(
                "token id {bad} is outside the vocabulary of {n_vocab}"
            )));
        }
        let mut media = prompt.media().iter().filter(|placed| placed.start >= from);
        media.try_for_each(|placed| self.check_media(&placed.media, shown))?;
        self.check_room(tokens.len())?;
        let needed = self.tokens().len() + tokens.len();
        self.context_mut().kv.reserve_devices(needed)?;
        self.context_mut().share_media(prompt);
        Ok(())
    }

    /// Whether this session reads rows of images and sounds: an error says why
    /// not. It is known before an encoder makes any. Metal's GPUs read none so
    /// far, and no GPU those of CogVLM and DeepSeek V4.
    pub fn takes_media(&self) -> Result<()> {
        if !self.model.takes_embeddings() || self.model.config().cross.is_some() {
            return Err(Error::unsupported("media as this model's input"));
        }
        let worker = self.shared.worker();
        let there = |devices: &Devices| devices.read_media(&self.model);
        match worker.devices().is_none_or(there) {
            true => Ok(()),
            false => Err(Error::unsupported(
                "images and sounds for this model on a GPU",
            )),
        }
    }

    /// Whether this session can read `media`, and show what it made of the rows, if
    /// `shown`.
    fn check_media(&self, media: &Media, shown: bool) -> Result<()> {
        self.takes_media()?;
        let config = self.model.config();
        if !config.takes_media_of(media.width()) {
            return Err(Error::invalid(format!(
                "media of rows of {} floats for a model that reads {}",
                media.width(),
                config.media_width()
            )));
        }
        // Rows that see each other are one batch, whose buffers on a GPU were
        // made for a size.
        let most = if shown { self.batch } else { self.most };
        if media.is_together() && media.len() > most && !self.places().is_empty() {
            return Err(Error::invalid(format!(
                "media of {} rows that a GPU has to read at once, in batches of {most}",
                media.len()
            )));
        }
        // Rows that see each other are read in one batch, by attention.
        let attends = |layer: &LayerSpec| {
            layer.mixer == Mixer::Attention && layer.mla.is_none() && layer.beside.is_none()
        };
        let plain = config.layers.iter().all(attends)
            && config.inkling.is_none()
            && config.indexer.is_none()
            && self.model.weights().altup.is_none();
        // DeepSeek V4's attention widens its window over such rows itself.
        let spans = config.compress.is_some();
        if media.is_together() && !plain && !spans {
            return Err(Error::unsupported(
                "media that attends both ways, in a model with other blocks than attention",
            ));
        }
        Ok(())
    }

    /// Evaluates places `from..` of `prompt`, which were checked: each run of
    /// tokens in batches, and each piece of media as its rows. What the goal
    /// asks for is of the last place. A recurrent state is kept before the
    /// last row only.
    fn run_prompt(&mut self, prompt: &Prompt, from: usize, goal: Goal<'_>) {
        let len = prompt.len();
        let mut at = from;
        let mut goal = Some(goal);
        // A piece that ends the prompt is evaluated for the goal, the others
        // for the state.
        let mut goal_at = |end: usize| match end == len {
            true => goal.take().unwrap_or(Goal::State),
            false => Goal::State,
        };
        let grid = self.model.config().places_media();
        for placed in prompt.media().iter().filter(|placed| placed.start >= from) {
            // The `<image>` before a MiniCPM-V 4.7 image has a place of its
            // own on the image's canvas.
            let halo = grid && placed.media.canvas().is_some() && at < placed.start;
            let before = placed.start - usize::from(halo);
            if at < before {
                let tokens = &prompt.tokens()[at..before];
                self.run_batches(tokens, &[], goal_at(before), false);
            }
            if halo {
                self.run_halo(prompt.tokens()[before], goal_at(placed.start));
            }
            let end = placed.end();
            self.run_media(&placed.media, goal_at(end), end == len);
            at = end;
            if end < len {
                self.keep();
            }
        }
        if at < len {
            let tokens = &prompt.tokens()[at..];
            match goal_at(len) {
                goal @ (Goal::State | Goal::Last) => self.run(tokens, goal),
                // These say themselves where a recurrent state is kept.
                goal @ (Goal::Start | Goal::End(_)) => self.run_batches(tokens, &[], goal, false),
                goal => self.run_batches(tokens, &[], goal, true),
            }
        }
    }

    /// Evaluates the token before a MiniCPM-V 4.7 image, its `<image>`: its
    /// time is its own place, which is the origin of the image's canvas, and
    /// its line and column are the place before, as the model places it.
    fn run_halo(&mut self, token: u32, goal: Goal<'_>) {
        let context = self.context();
        let place = (context.tokens.len() - context.lag()) as u32;
        let halo = place.saturating_sub(1);
        let axes = [[place, halo, halo, 0]];
        let place = Place {
            axes: &axes,
            together: false,
            experts: false,
        };
        self.run_placed(&[token], &[], goal, false, place);
    }

    /// Evaluates the rows of `media`, and keeps it in the context. `last`
    /// says whether it ends what is read, when a recurrent state is kept
    /// before its last row.
    fn run_media(&mut self, media: &Arc<Media>, goal: Goal<'_>, last: bool) {
        let grid = self.model.config().places_media();
        let context = self.context_mut();
        let start = context.tokens.len();
        let first = start - context.lag();
        context.media.push(Span {
            start,
            media: Arc::clone(media),
            positions: media.positions(grid),
        });
        let tokens: Vec<u32> = media.tokens().collect();
        let axes = match grid {
            true => media.axes(first),
            false => Vec::new(),
        };
        let place = Place {
            axes: &axes,
            together: media.is_together(),
            experts: matches!(media.layout(), Layout::Joined) && self.model.config().visual_experts,
        };
        if place.together {
            // The buffers were checked to be the CPU's, which can grow.
            let rows = tokens.len();
            (self.shared).alone(self.number, |worker| worker.fit(rows, goal.shows_rows()));
        }
        self.run_placed(&tokens, media.rows(), goal, last, place);
    }

    /// Evaluates `input` and calls `each` with the final hidden state of
    /// every position, in order, normalized as the output matrix reads it.
    /// [`logits_of`](Self::logits_of) has the logits of one.
    pub fn eval_hidden(
        &mut self,
        input: Input<'_>,
        mut each: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        self.run_input(input, Goal::Hidden(&mut each))
    }

    /// Evaluates several texts in one batch, each as if it were alone, and calls
    /// `each` with the number of the text, the index of the token in it and its
    /// final hidden state, as [`eval_hidden`](Self::eval_hidden) does. Together they
    /// have to fit in a [`batch`](Self::batch), and the model must be one that
    /// [`reads_texts_together`](Model::reads_texts_together). The session is empty
    /// before and after.
    pub(super) fn eval_texts(
        &mut self,
        texts: &[&[u32]],
        mut each: impl FnMut(usize, usize, &[f32]),
    ) -> Result<()> {
        debug_assert!(self.model.reads_texts_together() && self.drafter.is_none());
        let tokens = texts.concat();
        debug_assert!(tokens.len() <= self.batch);
        self.clear();
        self.check(&tokens)?;
        let mut ends = Vec::with_capacity(texts.len());
        let mut places = Vec::with_capacity(tokens.len());
        for (number, text) in texts.iter().enumerate() {
            places.extend((0..text.len()).map(|index| (number, index)));
            ends.push(places.len());
        }
        let context = self.context.as_mut().expect(HERE);
        self.shared.alone(self.number, |worker| {
            let part = Part::new(context, &tokens).of_texts(&ends);
            let mut each = |row: usize, hidden: &[f32]| {
                let (number, index) = places[row];
                each(number, index, hidden);
            };
            worker.forward(&mut [part], Want::Hidden(&mut each));
        });
        pulse::has_read(tokens.len());
        self.clear();
        Ok(())
    }

    /// Evaluates the same `input` in this session and in `other`, and calls
    /// `each` with the session, 0 or 1, the index of the position and its
    /// final hidden state, as [`eval_hidden`](Self::eval_hidden) does.
    ///
    /// This is for guidance, which follows the same tokens after two prompts.
    /// Two [`sibling`](Self::sibling)s run as one batch. That takes hardly
    /// longer than one of them, since the weights are read from memory once.
    pub fn eval_hidden_pair(
        &mut self,
        other: &mut Session,
        input: Input<'_>,
        mut each: impl FnMut(usize, usize, &[f32]),
    ) -> Result<()> {
        let siblings = Arc::ptr_eq(&self.shared, &other.shared)
            && self.shared.worker().batches_parts()
            && self.drafter.is_none()
            && other.drafter.is_none();
        if !siblings || self.batch < 2 {
            self.eval_hidden(input, |index, state| each(0, index, state))?;
            return other.eval_hidden(input, |index, state| each(1, index, state));
        }
        let (tokens, rows) = self.admit(input)?;
        other.admit(input)?;
        // Each session's rows are half of a batch.
        let size = self.batch / 2;
        let width = rows.len() / tokens.len().max(1);
        for (at, batch) in tokens.chunks(size).enumerate() {
            let (first, count) = (at * size, batch.len());
            let rows = &rows[first * width..(first + count) * width];
            let contexts = (
                self.context.as_mut().expect(HERE),
                other.context.as_mut().expect(HERE),
            );
            self.shared.alone(self.number, |worker| {
                let part = |context| placed(context, batch, rows, None, (false, false));
                let mut parts = [part(contexts.0), part(contexts.1)];
                let mut each = |row: usize, state: &[f32]| {
                    each(row / count, first + row % count, state);
                };
                worker.forward(&mut parts, Want::Hidden(&mut each));
            });
            self.context_mut().release();
            other.context_mut().release();
        }
        Ok(())
    }

    /// The logits of a final hidden state, or of several, row after row.
    pub fn logits_of(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        let config = self.model.config();
        let rows = Input::Embeddings(hidden).positions(config.n_embd)?;
        let mut logits = vec![0.0; rows * config.n_vocab];
        let scales = self.context().applied.at(self.tokens().len());
        self.shared.worker().logits(scales, hidden, &mut logits);
        Ok(logits)
    }

    /// The logits of the tokens of `ranges` alone, one range after another,
    /// of a final hidden state, or of several, row after row. For a model
    /// that may only write some of its tokens next, as those of speech write
    /// codes: a vocabulary of 250,000 tokens is up to half of what such a
    /// step reads from memory.
    pub fn logits_among(&self, hidden: &[f32], ranges: &[Range<u32>]) -> Result<Vec<f32>> {
        let config = self.model.config();
        let rows = Input::Embeddings(hidden).positions(config.n_embd)?;
        let ranges: Vec<Range<usize>> = ranges
            .iter()
            .map(|range| range.start as usize..range.end as usize)
            .collect();
        let fits = |range: &Range<usize>| range.start <= range.end && range.end <= config.n_vocab;
        if !ranges.iter().all(fits) {
            return Err(Error::invalid("those tokens are not in the vocabulary"));
        }
        let each: usize = ranges.iter().map(Range::len).sum();
        let mut logits = vec![0.0; rows * each];
        let scales = self.context().applied.at(self.tokens().len());
        let mut worker = self.shared.worker();
        worker.logits_among(scales, hidden, &ranges, &mut logits);
        Ok(logits)
    }

    /// Multiplies the rows of `x` by `linear`, on this session's threads.
    pub(super) fn apply(&self, linear: &Linear, x: &[f32]) -> Vec<f32> {
        let scales = self.context().applied.at(self.tokens().len());
        let mut worker = self.shared.worker();
        worker.apply(&self.model, scales, linear, x)
    }

    /// What the blocks of `stack`, which are in the file of the model, make of
    /// `rows`.
    pub(super) fn read_stack(&self, stack: &Stack, rows: &[f32]) -> Vec<f32> {
        let work = |worker: &mut Worker| worker.read_stack(stack, rows);
        self.shared.alone(self.number, work)
    }

    /// The same as [`apply`](Self::apply) with a map of another model, whose
    /// adapters have the scales they were loaded with.
    pub(super) fn apply_of(&self, model: &Model, linear: &Linear, x: &[f32]) -> Vec<f32> {
        let adapters = model.adapters();
        let applied = adapters.over(&[], adapters.scales());
        let mut worker = self.shared.worker();
        worker.apply(model, applied.at(0), linear, x)
    }

    /// The same with some rows of the map, those of `ranges`. For each row of
    /// `x` there is what one range after another makes of it.
    pub(super) fn apply_parts(
        &self,
        model: &Model,
        linear: &Linear,
        ranges: &[Range<usize>],
        x: &[f32],
    ) -> Vec<f32> {
        let adapters = model.adapters();
        let applied = adapters.over(&[], adapters.scales());
        let mut worker = self.shared.worker();
        worker.apply_parts(model, applied.at(0), linear, ranges, x)
    }

    /// Like [`eval`](Self::eval), and calls `each` with the logits after
    /// every one of `tokens`, in order: the token's index and the scores of
    /// what could follow it.
    pub fn eval_each(&mut self, tokens: &[u32], mut each: impl FnMut(usize, &[f32])) -> Result<()> {
        self.check(tokens)?;
        self.run(tokens, Goal::Logits(&mut each));
        Ok(())
    }

    /// Like [`eval_each`](Self::eval_each), for the logits after some of the
    /// tokens: those whose indices are in `rows`, in order.
    pub(crate) fn eval_some(
        &mut self,
        tokens: &[u32],
        rows: &[usize],
        mut each: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        self.check(tokens)?;
        self.run(tokens, Goal::Some(rows, &mut each));
        Ok(())
    }

    /// How many tokens [`eval_rows`](Self::eval_rows) takes at once.
    ///
    /// One for a model whose state cannot be cut back without reading tokens
    /// again: a recurrent one on a GPU, and one that makes one row of a few
    /// (DeepSeek V4). For the others cutting back costs nothing. The scores
    /// are, to the last bit, those of evaluating the tokens one by one.
    pub fn max_rows(&self) -> usize {
        let context = self.context();
        let waits = context.kv.devices.is_empty() && recurrent::waits(self.model.config());
        match context.recurrent.is_empty() || waits {
            true => self.shared.rows(),
            false => 1,
        }
    }

    /// How many of those this session may use when it shares what runs the
    /// model with others that generate, so that the tokens of all still fit
    /// in one batch. At least one.
    pub fn free_rows(&self) -> usize {
        self.shared.free_rows().min(self.max_rows())
    }

    /// Like [`eval`](Self::eval), for up to [`max_rows`](Self::max_rows)
    /// tokens, and keeps the logits after each of them for
    /// [`row_logits`](Self::row_logits).
    pub fn eval_rows(&mut self, tokens: &[u32]) -> Result<()> {
        self.check(tokens)?;
        self.check_rows(tokens.len())?;
        self.run(tokens, Goal::Rows);
        Ok(())
    }

    /// Like [`eval_rows`](Self::eval_rows), for rows that take the place of
    /// token embeddings.
    pub fn eval_embedding_rows(&mut self, rows: &[f32]) -> Result<()> {
        let (tokens, rows) = self.admit(Input::Embeddings(rows))?;
        self.check_rows(tokens.len())?;
        if !tokens.is_empty() {
            self.step(&tokens, rows, true, false);
        }
        Ok(())
    }

    /// Whether `count` tokens can be evaluated for the logits after each.
    fn check_rows(&self, count: usize) -> Result<()> {
        match count > self.max_rows() {
            true => Err(Error::invalid("too many tokens for one batch of rows")),
            false => Ok(()),
        }
    }

    /// The logits after token `row` of the last
    /// [`eval_rows`](Self::eval_rows).
    pub fn row_logits(&self, row: usize) -> &[f32] {
        let n = self.logits.len();
        &self.logit_rows[row * n..(row + 1) * n]
    }

    /// Whether `tokens` can be appended to the context. Makes room for them
    /// on the GPUs, which may run out of memory.
    fn check(&mut self, tokens: &[u32]) -> Result<()> {
        if self.model.is_draft() {
            return Err(Error::invalid("a draft model reads no tokens by itself"));
        }
        self.check_room(tokens.len())?;
        let n_vocab = self.model.config().n_vocab;
        if let Some(&bad) = tokens.iter().find(|&&token| token as usize >= n_vocab) {
            return Err(Error::invalid(format!(
                "token id {bad} is outside the vocabulary of {n_vocab}"
            )));
        }
        let needed = self.tokens().len() + tokens.len();
        self.context_mut().kv.reserve_devices(needed)
    }

    /// Whether the context has room for `count` more positions.
    fn check_room(&self, count: usize) -> Result<()> {
        if self.model.config().cross.is_some() && self.encoded().is_empty() {
            return Err(Error::invalid(match self.model.attends_to_media() {
                true => "this model writes about a sound, which it must be given first",
                false => "this model has an encoder, which must read something first",
            }));
        }
        let needed = self.tokens().len() + count;
        if needed > self.n_ctx {
            return Err(Error::ContextFull {
                n_ctx: self.n_ctx,
                needed,
            });
        }
        Ok(())
    }

    /// Checks `input` and evaluates it.
    fn run_input(&mut self, input: Input<'_>, goal: Goal<'_>) -> Result<()> {
        match self.admit(input)? {
            (tokens, []) => self.run(&tokens, goal),
            (tokens, rows) => self.run_batches(&tokens, rows, goal, true),
        }
        Ok(())
    }

    /// Checks `input` and makes room for it: its tokens, or the rows that
    /// take the place of their embeddings with a [`NO_TOKEN`] for each.
    fn admit<'i>(&mut self, input: Input<'i>) -> Result<(Cow<'i, [u32]>, &'i [f32])> {
        match input {
            Input::Tokens(tokens) => {
                self.check(tokens)?;
                Ok((Cow::Borrowed(tokens), &[]))
            }
            Input::Embeddings(rows) => {
                if !self.model.takes_embeddings() {
                    return Err(Error::unsupported("embeddings as this model's input"));
                }
                if !self.takes_rows() {
                    return Err(Error::unsupported("embeddings as input, with Metal"));
                }
                let count = input.positions(self.model.config().n_embd)?;
                self.check_room(count)?;
                let needed = self.tokens().len() + count;
                self.context_mut().kv.reserve_devices(needed)?;
                Ok((Cow::Owned(vec![NO_TOKEN; count]), rows))
            }
        }
    }

    /// Evaluates `tokens`.
    fn run(&mut self, tokens: &[u32], goal: Goal<'_>) {
        let top = std::mem::take(&mut self.top);
        match goal {
            Goal::Last if tokens.len() == 1 => self.step(tokens, &[], false, top),
            Goal::Rows if !tokens.is_empty() => self.step(tokens, &[], true, false),
            _ => self.run_batches(tokens, &[], goal, true),
        }
    }

    /// Evaluates `tokens` in batches. `embeddings` are the rows that take
    /// the place of theirs, if any do. `save` says whether a recurrent state
    /// is kept before the last of them.
    fn run_batches(&mut self, tokens: &[u32], embeddings: &[f32], goal: Goal<'_>, save: bool) {
        let place = Place {
            axes: &[],
            together: false,
            experts: false,
        };
        self.run_placed(tokens, embeddings, goal, save, place);
    }

    /// [`run_batches`](Self::run_batches) for rows placed as `place` says.
    /// Rows that attend to each other are one batch.
    fn run_placed(
        &mut self,
        tokens: &[u32],
        embeddings: &[f32],
        mut goal: Goal<'_>,
        save: bool,
        place: Place<'_>,
    ) {
        // A recurrent state is saved just before the last token of a
        // prompt, where a later prompt is likely to go back to (see
        // `recurrent.rs`). Single generated tokens are not worth a copy.
        let keeps_state = !self.context().recurrent.is_empty();
        let held = tokens.len() > 1 && keeps_state && save && !place.together;
        let (head, last) = tokens.split_at(tokens.len() - usize::from(held));
        let mut done = 0;
        while done < tokens.len() {
            if done == head.len() {
                self.context_mut().save_recurrent();
            }
            let left = head.len() - done.min(head.len());
            let size = match place.together {
                true => tokens.len(),
                false => self.rows_to_read(&goal, left),
            };
            // The adapters have one set of scales in a batch.
            let from = self.tokens().len();
            let alike = self.context().applied.next_change(from) - from;
            let batch = match left {
                0 => last,
                left => &head[done..done + left.min(size).min(alike)],
            };
            let final_batch = done + batch.len() == tokens.len();
            // Rows of media may be wider than the model (Qwen3-VL's
            // deepstack), other rows are as wide.
            let width = embeddings.len() / tokens.len();
            let rows = &embeddings[done * width..(done + batch.len()) * width];
            // Rows with rotary positions of their own have them in the part.
            let axes = match place.axes {
                [] => None,
                axes => Some(Rotary::Axes(&axes[done..done + batch.len()])),
            };
            let together = (place.together, place.experts);
            let context = self.context.as_mut().expect(HERE);
            let (logits, end) = (&mut self.logits, tokens.len());
            // Other sessions get their turn between two batches.
            let took = self.shared.alone(self.number, |worker| {
                let begun = Instant::now();
                // Hidden states may be given of tokens whose last layers would
                // not be computed. They are computed apart, so that the logits
                // come out as they would without.
                let last = final_batch && matches!(goal, Goal::Last);
                let mut given = None;
                if last && worker.computes_more_for(context) {
                    let part = placed(context, batch, rows, axes, together);
                    worker.forward(&mut [part], Want::State);
                    given = context.given.take();
                    context.truncate(context.tokens.len() - batch.len());
                }
                let mut forward = |want: Want<'_>| {
                    let part = placed(context, batch, rows, axes, together);
                    worker.forward(&mut [part], want)
                };
                match &mut goal {
                    Goal::Last if final_batch => forward(Want::Last(logits)),
                    Goal::End(state) if final_batch => {
                        forward(Want::Hidden(&mut |index, hidden| {
                            if done + index + 1 == end {
                                state.copy_from_slice(hidden);
                            }
                        }));
                    }
                    Goal::Last | Goal::End(_) | Goal::State | Goal::Start | Goal::Rows => {
                        forward(Want::State);
                    }
                    // The numbers of the tokens are those of the whole call.
                    Goal::Logits(each) => {
                        forward(Want::Logits(&mut |index, scores| {
                            if done + index + 1 == end {
                                logits.copy_from_slice(scores);
                            }
                            each(done + index, scores);
                        }));
                    }
                    Goal::Some(rows, each) => {
                        let here = rows.iter().filter(|&&row| row >= done);
                        let here = here.take_while(|&&row| row < done + batch.len());
                        let here: Vec<usize> = here.map(|row| row - done).collect();
                        forward(Want::Some(&here, &mut |index, scores| {
                            each(done + index, scores);
                        }));
                    }
                    Goal::Hidden(each) => {
                        forward(Want::Hidden(&mut |index, hidden| {
                            each(done + index, hidden);
                        }));
                    }
                }
                context.given = given.or(context.given.take());
                begun.elapsed()
            });
            if batch.len() >= self.batch {
                self.shared.has_read(batch.len(), took);
            }
            // Rows that take the place of tokens are read in batches of their
            // own, which other prompts need not have at the same places.
            let plain = embeddings.is_empty() && place.axes.is_empty() && !place.together;
            if plain && batch.len() == self.batch {
                self.context_mut().whole.read(from, batch.len());
            }
            self.context_mut().release();
            self.follow();
            pulse::has_read(batch.len());
            done += batch.len();
            // Another run that goes on from here reads the rest in the same
            // batches.
            if plain && batch.len() == self.batch && done < tokens.len() {
                self.keep();
            }
        }
    }

    /// Lets a draft model read what the last batch gave it.
    fn follow(&mut self) {
        if let (Some(drafter), Some(context)) = (&mut self.drafter, &mut self.context) {
            if drafter.is_behind(context) {
                // It runs on the same threads, so it takes its turn.
                (self.shared).alone(self.number, |_| drafter.catch_up(context));
            }
        }
    }

    /// Evaluates a few tokens for the logits after each of them, together
    /// with what the sessions this one shares with evaluate at the time.
    /// `embeddings` are the rows that take the place of theirs, if any do.
    fn step(&mut self, tokens: &[u32], embeddings: &[f32], rows: bool, top: bool) {
        let n_vocab = self.logits.len();
        // A single token's logits go where they are read from.
        let out = match rows {
            true => std::mem::take(&mut self.logit_rows),
            false => std::mem::take(&mut self.logits),
        };
        let step = self.shared.step(
            self.number,
            Step {
                context: self.context.take().expect(HERE),
                tokens: tokens.to_vec(),
                embeddings: embeddings.to_vec(),
                out,
                top,
                batch: None,
            },
        );
        self.context = Some(step.context);
        self.ran = step.batch;
        match rows {
            true => {
                let last = (tokens.len() - 1) * n_vocab;
                self.logits.copy_from_slice(&step.out[last..last + n_vocab]);
                self.logit_rows = step.out;
            }
            false => self.logits = step.out,
        }
        self.context_mut().release();
        self.follow();
    }

    /// [`truncate`](Self::truncate) for tests. Returns how many tokens it had
    /// to read again.
    #[cfg(test)]
    pub(crate) fn cut(&mut self, len: usize) -> usize {
        let again = self.context_mut().truncate(len);
        let count = again.len();
        self.read_again(again);
        count
    }

    /// What guesses for this session, for tests.
    #[cfg(test)]
    pub(super) fn drafter_mut(&mut self) -> &mut Drafter {
        self.drafter.as_mut().expect("a draft model")
    }

    /// The positions of the saved recurrent states, for tests.
    #[cfg(test)]
    pub(crate) fn saved_positions(&self) -> Vec<usize> {
        self.context().recurrent.saved()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.shared.leave(self.number);
    }
}

/// How many tokens two lists begin with that are the same.
pub(super) fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// Why a session's context must be there.
const HERE: &str = "the context is only away during a step";

/// How the rows of a run are placed: their rotary positions, when they have
/// their own (M-RoPE), and whether they attend to each other both ways.
#[derive(Clone, Copy)]
struct Place<'a> {
    axes: &'a [[u32; 4]],
    together: bool,
    /// Whether the blocks read the rows with their visual experts.
    experts: bool,
}

/// The part that a batch of a run makes: `tokens` at the end of `context`,
/// with `rows` in the place of their embeddings if there are any, and
/// rotary positions of their own if they have them.
fn placed<'a>(
    context: &'a mut Context,
    tokens: &'a [u32],
    rows: &'a [f32],
    axes: Option<Rotary<'a>>,
    (together, experts): (bool, bool),
) -> Part<'a> {
    let part = Part::new(context, tokens).with(rows);
    let rotary = axes.unwrap_or(part.rotary());
    part.placed(rotary, together).with_experts(experts)
}

/// What an evaluation is for.
enum Goal<'e> {
    /// What later tokens need, and nothing else.
    State,
    /// The same for the start that several prompts have in common.
    Start,
    /// The logits after the last token.
    Last,
    /// The final hidden state of the last token.
    End(&'e mut [f32]),
    /// The logits after each of a few tokens.
    Rows,
    /// The logits after every token, after some of them, or the hidden state
    /// of each.
    Logits(Each<'e>),
    Some(&'e [usize], Each<'e>),
    Hidden(Each<'e>),
}

impl Goal<'_> {
    /// Whether the hidden state of rows is read after the last layer. A GPU has room for
    /// those of a usual batch.
    fn shows_rows(&self) -> bool {
        matches!(self, Goal::End(_) | Goal::Hidden(_))
    }
}
