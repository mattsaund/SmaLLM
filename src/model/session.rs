//! A [`Session`]: one conversation with a model.
//!
//! A session has its own context. What runs the model, the threads and the
//! buffers, can be shared: see [`Session::sibling`] and `shared.rs`.

use std::sync::Arc;

use super::Model;
use super::context::Context;
use super::forward::{Each, LOGIT_ROWS, Part, Want, Worker};
use super::kv::{CHUNK_POSITIONS, CacheType, KvCache};
use super::matmul::TILE_BATCH;
use super::profile::Profile;
use super::shared::{Shared, Step};
use super::state::{Fingerprint, Reader, Writer};
use super::weights::Linear;
use crate::error::{Error, Result};
use crate::kernels::Kernels;

/// Context length used when the caller does not choose one.
const DEFAULT_CONTEXT: usize = 4096;

/// Options for a [`Session`].
#[derive(Clone, Default)]
pub struct SessionConfig {
    /// Context window in tokens. Zero picks the model's training context,
    /// capped at 4096. Any size is accepted: the cache grows as it fills.
    pub n_ctx: usize,
    /// Threads to generate with. Zero picks one per performance core.
    pub threads: usize,
    /// Threads to read prompts with. Zero picks one per physical core,
    /// efficiency cores included, unless `threads` is set, which it then
    /// follows. Reading a prompt is arithmetic that every core speeds up,
    /// where generating waits on memory.
    pub batch_threads: usize,
    /// Tokens evaluated together while reading a prompt. Zero picks 64, or
    /// 128 for a model with experts.
    /// Larger batches read prompts faster and use more scratch memory.
    pub batch: usize,
    /// The kernel backend. `None` picks the fastest one the CPU supports.
    pub kernels: Option<&'static Kernels>,
    /// What the key/value cache stores: 16-bit floats by default, half the
    /// memory of 32-bit ones.
    pub cache: CacheType,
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
    /// Tokens evaluated together at most, and the threads that generate and
    /// that read prompts, as the worker has them.
    batch: usize,
    threads: usize,
    batch_threads: usize,
    kernels: &'static Kernels,
    /// Logits for the token after the last evaluated one.
    logits: Vec<f32>,
    /// Logits of several tokens, for [`eval_rows`](Self::eval_rows). Empty
    /// until it is used.
    logit_rows: Vec<f32>,
    /// A small model that guesses this one's next tokens.
    drafter: Option<Box<Session>>,
}

/// The start of a conversation that another can go on from. It shares the
/// memory of the conversation it was taken from, and keeps it.
pub struct Start {
    tokens: Vec<u32>,
    kv: KvCache,
    /// What runs the sessions it is good for.
    shared: Arc<Shared>,
}

impl Start {
    /// The tokens it holds.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Lets go of every token from position `len` on.
    pub fn truncate(&mut self, len: usize) {
        self.kv.truncate(len);
        self.tokens.truncate(len);
    }
}

impl Session {
    /// The start of this conversation, for its siblings to go on from
    /// instead of reading the same tokens again: as much as fills whole
    /// chunks of the cache. `None` for a model whose blocks keep more than
    /// keys and values, or that attends over a window.
    pub fn start(&self) -> Option<Start> {
        let len = self.tokens().len() / CHUNK_POSITIONS * CHUNK_POSITIONS;
        if len == 0 {
            return None;
        }
        Some(Start {
            tokens: self.tokens()[..len].to_vec(),
            kv: self.context().start(self.model.config(), len)?,
            shared: Arc::clone(&self.shared),
        })
    }

    /// Replaces the context with the first `len` tokens of `start`. The
    /// memory is shared until this conversation writes to it. Returns false,
    /// with nothing changed, when the start is not a sibling's. The logits
    /// are stale until the next [`eval`](Self::eval).
    pub fn go_on_from(&mut self, start: &Start, len: usize) -> bool {
        let len = len.min(start.tokens.len());
        if !Arc::ptr_eq(&self.shared, &start.shared) || len == 0 {
            return false;
        }
        let Some(kv) = start.kv.start(len) else {
            return false;
        };
        self.context_mut().go_on(&start.tokens[..len], kv);
        true
    }

    /// Starts an empty conversation with `model`.
    pub fn new(model: Arc<Model>, config: SessionConfig) -> Result<Session> {
        if model.is_encoder() || !model.config().causal {
            return Err(Error::invalid(
                "this is an embedding or reranking model, which an Embedder runs",
            ));
        }
        Session::unchecked(model, config)
    }

    /// Starts a session, also for a model that reads its whole input at
    /// once. Such an input must fit in one batch.
    pub(super) fn unchecked(model: Arc<Model>, config: SessionConfig) -> Result<Session> {
        let c = model.config();
        let n_ctx = if config.n_ctx == 0 {
            c.n_ctx_train.min(DEFAULT_CONTEXT)
        } else {
            config.n_ctx
        };
        if c.learned_positions && n_ctx > c.n_ctx_train {
            return Err(Error::invalid(format!(
                "this model has positions for {} tokens, not {n_ctx}",
                c.n_ctx_train
            )));
        }
        let worker = Worker::new(Arc::clone(&model), &config, n_ctx)?;
        let shared = Arc::new(Shared::new(worker, model.config().n_vocab));
        Ok(Session::with(model, config, n_ctx, &shared))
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
        let context = Context::new(model.config(), config.cache, worker.kernels());
        Session {
            context: Some(Box::new(context)),
            logits: vec![0.0; model.config().n_vocab],
            batch: worker.batch(),
            threads: worker.threads(),
            batch_threads: worker.batch_threads(),
            kernels: worker.kernels(),
            shared: Arc::clone(shared),
            number,
            model,
            config,
            n_ctx,
            logit_rows: Vec::new(),
            drafter: None,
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
    /// A draft model comes along, as a sibling of this one's.
    pub fn sibling(&self) -> Session {
        let mut sibling = Session::with(
            Arc::clone(&self.model),
            self.config.clone(),
            self.n_ctx,
            &self.shared,
        );
        let drafter = self.drafter.as_ref();
        sibling.drafter = drafter.map(|drafter| Box::new(drafter.sibling()));
        sibling
    }

    /// Says that this session's answer is over, so that those it shares with
    /// do not wait for its next token. They would notice by themselves.
    pub fn rest(&self) {
        self.shared.rest(self.number);
    }

    fn context(&self) -> &Context {
        self.context.as_ref().expect(HERE)
    }

    fn context_mut(&mut self) -> &mut Context {
        self.context.as_mut().expect(HERE)
    }

    /// Gives this session a smaller model that guesses its next tokens
    /// while it generates (see [`Options::guess`](crate::generate::Options)).
    /// The vocabularies must be the same, and the smaller model one that
    /// can be cut back (see [`max_rows`](Self::max_rows)).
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
        self.drafter = Some(Box::new(drafter));
        Ok(())
    }

    /// Takes the draft model's session, for as long as one generation.
    pub(crate) fn take_drafter(&mut self) -> Option<Box<Session>> {
        self.drafter.take()
    }

    /// Puts back what [`take_drafter`](Self::take_drafter) gave.
    pub(crate) fn put_drafter(&mut self, drafter: Option<Box<Session>>) {
        self.drafter = drafter;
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

    /// The tokens in the context, in order.
    pub fn tokens(&self) -> &[u32] {
        &self.context().tokens
    }

    /// Number of threads the session generates with.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Number of threads the session reads prompts with.
    pub fn batch_threads(&self) -> usize {
        self.batch_threads
    }

    /// Name of the kernel backend in use.
    pub fn kernels(&self) -> &'static str {
        self.kernels.name
    }

    /// Bytes of memory held for the context: the key/value cache and the
    /// convolution state.
    pub fn cache_bytes(&self) -> usize {
        self.context().bytes()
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
    /// until the next [`eval`](Self::eval).
    ///
    /// A model with convolution or recurrent blocks may have to read tokens
    /// before `len` again to rebuild their state (see `conv.rs` and
    /// `recurrent.rs`). So may one that attends over a window, when what
    /// the window at `len` needs was freed (see
    /// [`start_answer`](Self::start_answer)).
    pub fn truncate(&mut self, len: usize) {
        if len < self.tokens().len() {
            let again = self.context_mut().truncate(len);
            self.run(&again, Goal::State);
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
        let again = {
            let worker = self.shared.worker();
            let context = self.context.as_mut().expect(HERE);
            context.shift(&self.model, worker.rope(), keep, discard)
        };
        if let Some(rest) = again {
            self.clear();
            self.run(&rest, Goal::State);
        }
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
        for scale in model.adapters().scales() {
            hash.add(&scale.to_le_bytes());
        }
        // The size and the start of some tensors, so that models of the same
        // shape are told apart without reading them.
        let file = model.gguf();
        let tensors = file.tensors();
        hash.add(&(tensors.len() as u64).to_le_bytes());
        for index in 0..64 {
            let Some(tensor) = tensors.get(index * tensors.len() / 64) else {
                continue;
            };
            let data = file.tensor_data(tensor);
            hash.add(&(data.len() as u64).to_le_bytes());
            hash.add(&data[..data.len().min(64)]);
        }
        hash
    }

    /// Writes what the model keeps of the context.
    pub(super) fn save_states(&self, out: &mut Writer<'_>) -> Result<()> {
        self.context().save_states(out)
    }

    /// Reads what [`save_states`](Self::save_states) wrote for `tokens` into
    /// an empty context.
    pub(super) fn restore_states(
        &mut self,
        tokens: Vec<u32>,
        input: &mut Reader<'_>,
    ) -> Result<()> {
        self.context_mut().restore_states(tokens, input)
    }

    /// Empties the context.
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Appends `tokens` to the context and computes the logits for the
    /// token after them.
    pub fn eval(&mut self, tokens: &[u32]) -> Result<()> {
        self.check(tokens)?;
        self.run(tokens, Goal::Last);
        Ok(())
    }

    /// Evaluates `tokens` and calls `each` with the final hidden state of
    /// every one, in order, normalized as the output matrix reads it. An
    /// [`Embedder`](super::Embedder) pools them.
    pub(super) fn eval_hidden(
        &mut self,
        tokens: &[u32],
        mut each: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        self.check(tokens)?;
        self.run(tokens, Goal::Hidden(&mut each));
        Ok(())
    }

    /// Multiplies the vector `x` by `linear`, on this session's threads.
    pub(super) fn apply(&self, linear: &Linear, x: &[f32]) -> Vec<f32> {
        self.shared.worker().apply(linear, x)
    }

    /// Like [`eval`](Self::eval), and calls `each` with the logits after
    /// every one of `tokens`, in order: the token's index and the scores of
    /// what could follow it.
    pub fn eval_each(&mut self, tokens: &[u32], mut each: impl FnMut(usize, &[f32])) -> Result<()> {
        self.check(tokens)?;
        self.run(tokens, Goal::Logits(&mut each));
        Ok(())
    }

    /// How many tokens [`eval_rows`](Self::eval_rows) takes at once.
    ///
    /// One for a model whose state cannot be cut back without reading tokens
    /// again (Mamba, RWKV). For the others it is the largest batch whose
    /// scores are, to the last bit, those of evaluating the tokens one by
    /// one, and cutting the context back by that much costs nothing.
    pub fn max_rows(&self) -> usize {
        if self.context().recurrent.is_empty() {
            self.batch.min(TILE_BATCH - 1).min(LOGIT_ROWS)
        } else {
            1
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
        if tokens.len() > self.max_rows() {
            return Err(Error::invalid("too many tokens for one batch of rows"));
        }
        self.run(tokens, Goal::Rows);
        Ok(())
    }

    /// The logits after token `row` of the last
    /// [`eval_rows`](Self::eval_rows).
    pub fn row_logits(&self, row: usize) -> &[f32] {
        let n = self.logits.len();
        &self.logit_rows[row * n..(row + 1) * n]
    }

    /// Whether `tokens` can be appended to the context.
    fn check(&self, tokens: &[u32]) -> Result<()> {
        let needed = self.tokens().len() + tokens.len();
        if needed > self.n_ctx {
            return Err(Error::ContextFull {
                n_ctx: self.n_ctx,
                needed,
            });
        }
        let n_vocab = self.model.config().n_vocab;
        if let Some(&bad) = tokens.iter().find(|&&token| token as usize >= n_vocab) {
            return Err(Error::invalid(format!(
                "token id {bad} is outside the vocabulary of {n_vocab}"
            )));
        }
        Ok(())
    }

    /// Evaluates `tokens` in batches.
    fn run(&mut self, tokens: &[u32], mut goal: Goal<'_>) {
        match goal {
            Goal::Last if tokens.len() == 1 => return self.step(tokens, false),
            Goal::Rows if !tokens.is_empty() => return self.step(tokens, true),
            _ => {}
        }
        // A recurrent state is saved just before the last token of a
        // prompt, where a later prompt is likely to go back to (see
        // `recurrent.rs`). Single generated tokens are not worth a copy.
        let keeps_state = !self.context().recurrent.is_empty();
        let held = usize::from(tokens.len() > 1 && keeps_state);
        let (head, last) = tokens.split_at(tokens.len() - held);
        let mut done = 0;
        while done < tokens.len() {
            if done == head.len() {
                self.context_mut().recurrent.save();
            }
            let batch = match head.len() - done.min(head.len()) {
                0 => last,
                left => &head[done..done + left.min(self.batch)],
            };
            let final_batch = done + batch.len() == tokens.len();
            let context = self.context.as_mut().expect(HERE);
            let (logits, end) = (&mut self.logits, tokens.len());
            // Other sessions get their turn between two batches.
            self.shared.alone(self.number, |worker| {
                let mut forward =
                    |want: Want<'_>| worker.forward(&mut [Part::new(context, batch)], want);
                match &mut goal {
                    Goal::Last if final_batch => forward(Want::Last(logits)),
                    Goal::Last | Goal::State | Goal::Rows => forward(Want::State),
                    // The numbers of the tokens are those of the whole call.
                    Goal::Logits(each) => {
                        forward(Want::Logits(&mut |index, scores| {
                            if done + index + 1 == end {
                                logits.copy_from_slice(scores);
                            }
                            each(done + index, scores);
                        }));
                    }
                    Goal::Hidden(each) => {
                        forward(Want::Hidden(&mut |index, hidden| {
                            each(done + index, hidden);
                        }));
                    }
                }
            });
            self.context_mut().release();
            done += batch.len();
        }
    }

    /// Evaluates a few tokens for the logits after each of them, together
    /// with what the sessions this one shares with evaluate at the time.
    fn step(&mut self, tokens: &[u32], rows: bool) {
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
                out,
            },
        );
        self.context = Some(step.context);
        match rows {
            true => {
                let last = (tokens.len() - 1) * n_vocab;
                self.logits.copy_from_slice(&step.out[last..last + n_vocab]);
                self.logit_rows = step.out;
            }
            false => self.logits = step.out,
        }
        self.context_mut().release();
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

/// Why a session's context must be there.
const HERE: &str = "the context is only away during a step";

/// What an evaluation is for.
enum Goal<'e> {
    /// What later tokens need, and nothing else.
    State,
    /// The logits after the last token.
    Last,
    /// The logits after each of a few tokens.
    Rows,
    /// The logits after every token, or its hidden state.
    Logits(Each<'e>),
    Hidden(Each<'e>),
}
