//! Draft models, which guess the next tokens of a session's model, the
//! target.
//!
//! Any small model with the same vocabulary can be one: it reads the same
//! tokens and writes the next ones. Others are trained for it. They are told
//! what the target made of the text so far: its hidden states, which a
//! session with such a draft model gives away (`given.rs`), or its cache. A
//! guess is checked by the target, so it changes when a token is ready and
//! never which one it is.
//!
//! ```text
//! EAGLE-3    g    = fuse(inputs of three layers)          for each token
//!            pair = norm(embedding of the token after it), norm(g)
//!            x    = g + attention(pair)
//!            x   += network(norm(x))          scores the token after that,
//!                                             and is the g that goes with it
//!
//! DFlash     g    = norm(fuse(inputs of some layers))     for each token
//!            every layer keeps keys and values made of it
//!            a block of the last token and masks attends to them, and to
//!            itself, both ways. Each mask scores the token in its place
//!
//!            The kinds made from it weigh the tokens of a place by the one
//!            chosen before (`draft/heads.rs`). In DFlash 2 and LiLiCorr what
//!            attention and the network read and put out of a token also gets
//!            a share of the token before it
//!
//! Prediction h    = norm(what the last layer put out)     for each token
//! block      x    = fuse(norm(embedding of the token after it), norm(h))
//!            h    = norm(block(x))            scores the token after that,
//!                                             and is the h that goes with it
//!
//! Gemma 4    x    = fuse(embedding of the last token, h)
//!            layers attend to the keys and values of the target's last ones
//!            h    = back(norm(x))             goes with the next token. The
//!                                             first one is the target's
//! ```
//!
//! A prediction block is part of the target's own file, or has one of its own.
//! All others are models in files of their own.
//!
//! What is kept of a text and how guesses are made of it is as in llama.cpp
//! (`common/speculative.cpp`).

mod heads;
mod listed;
#[cfg(test)]
mod tests;

use std::ops::Range;
use std::sync::Arc;

use heads::HeadWeights;
use listed::{Listed, RUN};

use super::config::{Config, Draft, DraftKind, Head, LayerSpec, Reach};
use super::context::Context;
use super::cross::Encoded;
use super::forward::{Rotary, Start, Want, Worker, normalize, read_row, rms_norm_in_place};
use super::given::Given;
use super::media::{Span, axes, is_media};
use super::weights::{Linear, Matrix, Norm, matrix, norm, optional_vector, vector, whole};
use super::{Model, Session};
use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};
use crate::tensor::TensorType;

/// What a draft model has beside its blocks.
pub struct DraftWeights {
    /// Makes a row of the model's own width of what it reads of the target.
    fuse: Linear,
    /// The gains of RMS norms of what that reads and of what it puts out.
    /// Empty for none.
    norm_first: Vec<f32>,
    norm_after: Vec<f32>,
    /// The same for what each layer of the target gave, one after the other.
    norm_each: Vec<f32>,
    /// The norms of both parts of a pair: the embedding of a token, and what
    /// goes with it (EAGLE-3 and prediction blocks).
    pair_norms: [Norm; 2],
    /// The gains of an RMS norm of embeddings. Empty for none.
    embd_norm: Vec<f32>,
    /// Back to the target's width (Gemma 4's assistant).
    back: Option<Linear>,
    /// The convolutions around attention and around the network of each
    /// layer (DFlash 2 and LiLiCorr). Empty for none.
    pub(super) smears: Vec<[Smear; 2]>,
    head: HeadWeights,
    /// The tokens that the rows of the output matrix score. Empty when they
    /// are those of the vocabulary in order.
    tokens: Vec<u32>,
}

impl DraftWeights {
    pub(super) fn bind(file: &Gguf, config: &Config, draft: &Draft) -> Result<DraftWeights> {
        let (d, read) = (config.n_embd, draft.layers.len() * draft.width);
        let mut weights = DraftWeights {
            fuse: match draft.kind {
                DraftKind::Assistant => whole(file, "nextn.pre_projection", d, 2 * draft.width)?,
                DraftKind::Predictor => whole(file, "blk.0.nextn.eh_proj", d, 2 * d)?,
                _ => whole(file, "fc", d, read)?,
            },
            norm_first: Vec::new(),
            norm_after: Vec::new(),
            norm_each: Vec::new(),
            pair_norms: Default::default(),
            embd_norm: Vec::new(),
            back: None,
            smears: Vec::new(),
            head: HeadWeights::Alone,
            tokens: draft_tokens(file, config.n_vocab)?,
        };
        match draft.kind {
            DraftKind::Eagle { norm_first, .. } => {
                if norm_first {
                    weights.norm_first = vector(file, "enc.output_norm.weight", read)?;
                }
                let both = ["blk.0.attn_norm", "blk.0.attn_norm_2"];
                weights.pair_norms = [norm(file, both[0], d)?, norm(file, both[1], d)?];
                // What else attention may have reads single rows.
                for part in ["qkv", "gate", "ve_gate", "vres_lambda"] {
                    if file.tensor(&format!("blk.0.attn_{part}.weight")).is_some() {
                        return Err(Error::unsupported(format!("EAGLE-3 with attn_{part}")));
                    }
                }
            }
            DraftKind::Block { size, head, .. } => {
                weights.norm_after = vector(file, "enc.output_norm.weight", d)?;
                let gains = |name: &str, len: usize| optional_vector(file, name, len);
                weights.norm_each = gains("fc_norm.weight", read)?.unwrap_or_default();
                weights.embd_norm = gains("token_embd_norm.weight", d)?.unwrap_or_default();
                for index in (0..config.n_layer).take_while(|_| draft.smear.is_some()) {
                    let reach = draft.smear.expect("just checked");
                    let around = |half: &str| Smear::bind(file, index, half, d, reach);
                    weights.smears.push([around("attn")?, around("ffn")?]);
                }
                let scored = match weights.tokens.len() {
                    0 => config.n_vocab,
                    listed => listed,
                };
                weights.head = HeadWeights::bind(file, config, head, size, scored)?;
            }
            DraftKind::Assistant => {
                weights.back = Some(whole(file, "nextn.post_projection", draft.width, d)?);
            }
            DraftKind::Predictor => {
                let both = ["blk.0.nextn.enorm", "blk.0.nextn.hnorm"];
                weights.pair_norms = [norm(file, both[0], d)?, norm(file, both[1], d)?];
            }
        }
        Ok(weights)
    }
}

/// A small convolution over the tokens of a block, around one half of a layer
/// (DFlash 2). What that half reads of a token becomes a sum of the token and
/// those before it, and so does what it puts out. Every number of a row has
/// weights that were learned, and what the half reads adds to them for a group
/// of numbers at a time.
pub(super) struct Smear {
    /// The learned weights: those of what goes in and then of what comes out,
    /// for each a row for the token itself, and for each one before it.
    learned: Vec<f32>,
    /// Makes the others, in the same order, one for each group.
    pub(super) added: Linear,
    reach: Reach,
}

impl Smear {
    fn bind(file: &Gguf, layer: usize, half: &str, d: usize, reach: Reach) -> Result<Smear> {
        let name = format!("blk.{layer}.{half}_conv");
        let weights = 2 * reach.tokens * (d / reach.group);
        Ok(Smear {
            learned: vector(file, &format!("{name}_base"), 2 * reach.tokens * d)?,
            added: whole(file, &format!("{name}_proj"), weights, d)?,
            reach,
        })
    }

    /// Sums up `rows`, those of a block, with the weights that were `added`
    /// for them. `out` says whether they are what the half puts out.
    pub(super) fn apply(&self, added: &[f32], out: bool, rows: &mut [f32]) {
        let Reach { tokens, group } = self.reach;
        let d = self.learned.len() / (2 * tokens);
        let groups = d / group;
        let side = usize::from(out) * tokens;
        // From the last token on, since each reads the others as they were.
        for at in (0..rows.len() / d).rev() {
            let (others, own) = rows.split_at_mut(at * d);
            let own = &mut own[..d];
            let added = &added[at * self.added.rows..][..self.added.rows];
            for back in 0..tokens.min(at + 1) {
                let learned = self.learned[(side + back) * d..][..d].chunks_exact(group);
                let added = &added[(side + back) * groups..][..groups];
                let parts = learned.zip(added).zip(own.chunks_exact_mut(group));
                match back {
                    0 => {
                        for ((learned, added), own) in parts {
                            for (own, learned) in own.iter_mut().zip(learned) {
                                *own *= learned + added;
                            }
                        }
                    }
                    _ => {
                        let other = others[(at - back) * d..][..d].chunks_exact(group);
                        for (((learned, added), own), other) in parts.zip(other) {
                            let numbers = own.iter_mut().zip(learned).zip(other);
                            for ((own, learned), other) in numbers {
                                *own += (learned + added) * other;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The tokens that the output matrix scores, where they are only some of the
/// vocabulary.
fn draft_tokens(file: &Gguf, n_vocab: usize) -> Result<Vec<u32>> {
    /// The number that GGUF files have for 64-bit integers.
    const I64: u32 = 27;
    let Some(tensor) = file.tensor("d2t") else {
        return Ok(Vec::new());
    };
    let bad = || Error::format("tensor d2t is not a list of tokens");
    let count = tensor.n_elements();
    if tensor.type_id != I64 || count == 0 || count > n_vocab {
        return Err(bad());
    }
    // The file reader knows the size of weights only.
    let end = tensor.offset.checked_add(count * size_of::<i64>());
    let list = end.and_then(|end| file.mapping().as_slice().get(tensor.offset..end));
    let token = |raw: &[u8]| {
        let token = i64::from_le_bytes(raw.try_into().expect("eight bytes"));
        let token = usize::try_from(token).ok().filter(|&token| token < n_vocab);
        token.map(|token| token as u32).ok_or_else(bad)
    };
    let list = list.ok_or_else(bad)?.chunks_exact(size_of::<i64>());
    list.map(token).collect()
}

/// The embeddings and the output matrix of a draft model. What it does not
/// have is the target's, and has no rows here.
pub(super) fn ends(file: &Gguf, config: &Config, draft: &Draft) -> Result<(Matrix, Linear)> {
    let (d, n_vocab) = (config.n_embd, config.n_vocab);
    let none = Matrix {
        ty: TensorType::F32,
        rows: 0,
        cols: d,
        offset: 0,
        row_bytes: 0,
        scales: None,
        fold: None,
    };
    let assists = draft.kind == DraftKind::Assistant;
    let token_embd = match file.tensor("token_embd.weight") {
        None if !assists => none,
        tensor => {
            // There may be more than the vocabulary.
            let rows = tensor.map_or(0, TensorInfo::rows).max(n_vocab);
            matrix(file, "token_embd.weight", rows, d)?
        }
    };
    let all = |matrix: Matrix, rows: usize| Linear {
        matrix,
        first_row: 0,
        rows,
        bias: None,
    };
    let scored = file.tensor("d2t").map(TensorInfo::n_elements);
    let output = match file.tensor("output.weight") {
        _ if assists => all(token_embd, n_vocab),
        Some(_) => whole(file, "output", scored.unwrap_or(n_vocab), d)?,
        None if scored.is_some() => {
            return Err(Error::format("the tokens of an output that is not there"));
        }
        None => all(none, 0),
    };
    if file.tensor("output_norm.weight").is_none() {
        return Err(Error::format("missing tensor: output_norm.weight"));
    }
    Ok((token_embd, output))
}

/// What a draft model makes of the next place in a text.
#[derive(Clone, Copy, Debug)]
pub struct Place<'s> {
    /// A score for each token that it knows.
    pub scores: &'s [f32],
    /// Those tokens. Empty when they are the vocabulary in order.
    pub tokens: &'s [u32],
    /// How likely the best of them is right, where the model learned to tell
    /// (DSpark).
    pub sure: Option<f32>,
}

/// What to guess for a place. A token is named by its index among the scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    /// Nothing, and the guess ends.
    Nothing,
    /// A token that ends the guess.
    Last(usize),
    /// A token after which it goes on.
    Token(usize),
}

/// Chooses what to guess for each place, one after another.
pub type Pick<'p> = &'p mut dyn FnMut(Place<'_>) -> Next;

/// What guesses the next tokens of a session.
pub(super) struct Drafter {
    /// Runs the draft model, in a context of its own.
    session: Session,
    /// The model that it guesses for.
    target: Arc<Model>,
    /// The place in the target's text that its context begins at. It knows
    /// nothing of what the target took from a file, or from another
    /// conversation, and begins after that.
    from: usize,
    /// The token at that place, for those that read pairs. Their contexts have
    /// the token that comes after each, so this one is not in there.
    first: u32,
    /// The tokens that a prediction block scores with the target's matrix.
    listed: Option<Listed>,
}

impl Drafter {
    /// Checks that a draft model fits its target.
    pub fn new(target: &Arc<Model>, session: Session) -> Result<Drafter> {
        if let Some(draft) = &session.model().config().draft {
            fits(draft, session.model(), target)?;
        }
        Ok(Drafter::with(Arc::clone(target), session))
    }

    fn with(target: Arc<Model>, mut session: Session) -> Drafter {
        let config = session.model().config();
        let kind = config.draft.as_ref().map(|draft| draft.kind);
        // EAGLE-3 goes on from what its block puts out.
        if let Some(DraftKind::Eagle { .. }) = kind {
            let given = Given::new(vec![config.n_layer], config.n_embd, false);
            session.context_mut().given = Some(Box::new(given));
        }
        let borrows = session.model().weights().output.rows == 0;
        let listed = (kind == Some(DraftKind::Predictor) && borrows)
            .then(|| Listed::new(target.config().n_vocab, share_of_scores(&target), RUN));
        Drafter {
            session,
            target,
            from: 0,
            first: 0,
            listed,
        }
    }

    /// Scores tokens in runs of `run`, for tests of small vocabularies.
    #[cfg(test)]
    pub fn list(&mut self, cost: f32, run: usize) {
        self.listed = Some(Listed::new(self.target.config().n_vocab, cost, run));
    }

    /// The same for a sibling of the target's session.
    pub fn sibling(&self) -> Drafter {
        Drafter::with(Arc::clone(&self.target), self.session.sibling())
    }

    /// Runs on the threads of the target's `worker`, if they are as many.
    pub fn share_threads(&self, worker: &Worker) {
        self.session.share_threads(worker);
    }

    fn draft(&self) -> Option<&Draft> {
        self.session.model().config().draft.as_ref()
    }

    fn kind(&self) -> Option<DraftKind> {
        self.draft().map(|draft| draft.kind)
    }

    fn weights(&self) -> &DraftWeights {
        let weights = &self.session.model().weights().extras.draft;
        weights.as_deref().expect("a model with a draft's settings")
    }

    /// Whether it makes all guesses in one run.
    pub fn at_once(&self) -> bool {
        matches!(self.kind(), Some(DraftKind::Block { .. }))
    }

    /// Whether it reads what the target made of every token.
    pub fn reads_all(&self) -> bool {
        self.draft()
            .is_some_and(|draft| draft.kind != DraftKind::Assistant)
    }

    /// What a context of the target gives.
    pub fn given(&self) -> Option<Box<Given>> {
        let (draft, config) = (self.draft()?, self.target.config());
        let layers = match self.reads_all() {
            true => draft.layers.clone(),
            // Gemma 4's assistant needs what the last token's scores are made
            // of.
            false => vec![config.n_layer],
        };
        let given = Given::new(layers, config.n_embd, self.reads_all());
        Some(Box::new(given))
    }

    /// Whether what the target gave fills a batch, and should be read.
    pub fn is_behind(&self, target: &Context) -> bool {
        let given = target.given.as_ref();
        given.is_some_and(|given| given.len() >= self.session.batch())
    }

    /// Reads what the target gave.
    pub fn catch_up(&mut self, target: &mut Context) {
        let Some(given) = &mut target.given else {
            return;
        };
        if !self.reads_all() {
            return given.forget(given.end().saturating_sub(1));
        }
        // LiLiCorr looks at the last one again with each guess.
        let again = usize::from(self.reads_text());
        // What of the context is of this text. Pairs are of a token and the
        // one after it, and the context holds that one.
        let after = self.after();
        let (tokens, held) = (&target.tokens, self.session.tokens());
        let mut same = match after {
            1 if tokens.get(self.from) != Some(&self.first) => 0,
            _ => {
                let pairs = held.iter().zip(tokens.iter().skip(self.from + after));
                // What a token is paired with changes little.
                pairs.take_while(|(a, b)| a == b).count() + after
            }
        };
        same = same.min(held.len());
        let context = self.session.context_mut();
        context.truncate(same);
        // It is not cut inside media.
        same = context.tokens.len();
        if same == 0 || given.first() > self.from + same {
            // It begins with what is there, after something it did not read.
            context.reset();
            (self.from, same) = (given.first(), 0);
        }
        // The pair that stays with another token counts as one with this.
        let next = tokens.get(self.from + same);
        if let (1, Some(&token), Some(last)) = (after, next, context.tokens.last_mut()) {
            *last = token;
        }
        self.first = tokens.get(self.from).copied().unwrap_or(0);
        // The media are at the same places as in the target's text.
        let own = |span: &Span| {
            let start = span.start.checked_sub(self.from)?;
            Some(Span {
                start,
                ..span.clone()
            })
        };
        let mut media: Vec<Span> = target.media.iter().filter_map(own).collect();
        let grid = !media.is_empty() && self.session.model().config().places_media();

        let end = given.end().min(tokens.len().saturating_sub(after));
        let mut at = self.from + same;
        if let (Some(listed), true) = (&mut self.listed, at < end) {
            listed.see(&tokens[at + after..end + after]);
        }
        while at < end {
            let places = at..end.min(at + self.session.batch());
            let fused = self.fuse(given.rows(places.clone()));
            let read = places.start + after..places.end + after;
            let axes = match grid {
                true => axes(&media, places.start - self.from..places.end - self.from),
                false => Vec::new(),
            };
            let place = grid.then_some(Rotary::Axes(&axes));
            match after {
                1 => {
                    let embedded = self.embed_all(tokens, &target.media, read.clone());
                    self.run_pairs(&fused, &embedded, &tokens[read], place, false);
                }
                _ => {
                    let start = Start::Kept(&fused);
                    self.session
                        .run_from(&tokens[read], start, place, Want::State);
                }
            }
            at = places.end;
        }
        // The rest of an image comes with the target's next batch.
        let context = self.session.context_mut();
        media.retain(|span| span.end() <= context.tokens.len());
        context.media = media;
        given.forget(end.saturating_sub(again));
    }

    /// Whether a guess starts from what was made of the last token, beside the
    /// cache.
    fn reads_text(&self) -> bool {
        let Some(DraftKind::Block { head, .. }) = self.kind() else {
            return false;
        };
        matches!(head, Head::Lattice(_))
    }

    /// How far behind its position the token is that a row of the context
    /// goes with.
    fn after(&self) -> usize {
        let pairs = matches!(
            self.kind(),
            Some(DraftKind::Eagle { .. } | DraftKind::Predictor)
        );
        usize::from(pairs)
    }

    /// Follows tokens `keep..keep + discard` of the target being dropped, and
    /// those after them moving down.
    pub fn shift(&mut self, keep: usize, discard: usize) {
        if !self.reads_all() || discard == 0 {
            return;
        }
        // What of that is before the place that its context begins at.
        let end = keep + discard;
        let before = self.from.min(end) - self.from.min(keep);
        let discard = discard - before;
        let keep = keep.saturating_sub(self.from);
        self.from -= before;
        if discard == 0 {
            return;
        }
        let held = self.session.tokens();
        if held.len() < keep + discard {
            let len = keep.min(held.len());
            self.session.context_mut().truncate(len);
            return;
        }
        if keep < self.after() {
            self.first = held[discard - 1];
        }
        let keep = keep.saturating_sub(self.after());
        if self.session.shift_context(keep, discard).is_some() {
            self.session.context_mut().reset();
        }
    }

    /// Guesses up to `limit` tokens that follow the target's context and
    /// `next`, as long as `pick` chooses some. What the target gave must have
    /// been read ([`catch_up`](Self::catch_up)).
    pub fn guess(
        &mut self,
        target: &mut Context,
        next: u32,
        limit: usize,
        out: &mut Vec<u32>,
        pick: Pick<'_>,
    ) {
        if limit == 0 {
            return;
        }
        let Some(kind) = self.kind() else {
            return self.guess_alone(&target.tokens, next, limit, out, pick);
        };
        let n = target.tokens.len();
        let Some(given) = &target.given else { return };
        let read = self.from + self.session.tokens().len();
        match kind {
            DraftKind::Eagle { .. } | DraftKind::Predictor => {
                // Only the last token is left, which goes with `next`.
                let Some(last) = given.last_of(n).filter(|_| read + 1 >= n) else {
                    return;
                };
                self.guess_by_pairs(last, n - self.from, next, limit, out, pick);
            }
            DraftKind::Block { size, mask, head } => {
                if n == 0 || read != n {
                    return;
                }
                let skipped = head.before_first();
                let mut count = limit.min(size - skipped);
                let mut text = Vec::new();
                if self.reads_text() {
                    let Some(last) = given.last_of(n) else { return };
                    text = self.fuse(last);
                    // It knows whole blocks only.
                    count = size - skipped;
                }
                let hidden = self.run_block(next, mask, skipped, count);
                self.choose_all(next, &hidden, &text, limit, out, pick);
            }
            DraftKind::Assistant => {
                if given.last_of(n).is_some() {
                    self.guess_on(target, next, limit, out, pick);
                }
            }
        }
    }

    /// Guesses with a model that reads the same tokens.
    fn guess_alone(
        &mut self,
        context: &[u32],
        next: u32,
        limit: usize,
        out: &mut Vec<u32>,
        pick: Pick<'_>,
    ) {
        // Bring the draft model's context in line. It sees and hears nothing,
        // and reads the text around images and sounds.
        let text = || context.iter().filter(|&&token| !is_media(token));
        let drafter = &mut self.session;
        let pairs = drafter.tokens().iter().zip(text());
        let shared = pairs.take_while(|(a, b)| a == b).count();
        drafter.truncate(shared);
        let mut missing: Vec<u32> = text().skip(shared).copied().collect();
        missing.push(next);
        if drafter.tokens().len() + missing.len() + limit > drafter.n_ctx() {
            return;
        }
        // The last guess is not evaluated by the draft model.
        for _ in 0..limit {
            if drafter.eval(&missing).is_err() {
                return;
            }
            let place = Place {
                scores: drafter.logits(),
                tokens: &[],
                sure: None,
            };
            let Some((_, token)) = choose(&self.target, place, out, pick) else {
                return;
            };
            missing.clear();
            missing.push(token);
        }
    }

    /// EAGLE-3 and prediction blocks: guesses one token after another, from
    /// what the target gave of the last of `n` tokens on, counted from where
    /// its own context begins.
    fn guess_by_pairs(
        &mut self,
        last: &[f32],
        n: usize,
        next: u32,
        limit: usize,
        out: &mut Vec<u32>,
        pick: Pick<'_>,
    ) {
        let mut fused = self.fuse(last);
        self.session.context_mut().truncate(n - 1);
        let mut token = next;
        let mut embedded = vec![0.0; fused.len()];
        for _ in 0..limit {
            self.embed(token, &mut embedded);
            let hidden = self.run_pairs(&fused, &embedded, &[token], None, true);
            match self.choose_one(&hidden, out, pick) {
                Some(chosen) => token = chosen,
                None => break,
            }
            // What the block put out stands for what the target would give.
            // EAGLE-3 goes on without the norm.
            let context = self.session.context_mut();
            let len = context.tokens.len();
            fused = match context.given.as_ref() {
                Some(given) => given.last_of(len).expect("just computed").to_vec(),
                None => hidden,
            };
        }
        self.session.context_mut().truncate(n);
    }

    /// DFlash: evaluates `next` and masks after it. Returns the last,
    /// normalized hidden states of `count` places, after the first `skipped`.
    fn run_block(&mut self, next: u32, mask: u32, skipped: usize, count: usize) -> Vec<f32> {
        let d = self.session.model().config().n_embd;
        let mut tokens = vec![mask; skipped + count];
        tokens[0] = next;
        let mut rows = vec![0.0; tokens.len() * d];
        for (row, &token) in rows.chunks_exact_mut(d).zip(&tokens) {
            self.embed(token, row);
        }
        let n = self.session.tokens().len();
        let mut hidden = Vec::with_capacity(count * d);
        let mut each = |index: usize, row: &[f32]| {
            if index >= skipped {
                hidden.extend_from_slice(row);
            }
        };
        let start = Start::Rows(&rows);
        self.session
            .run_from(&tokens, start, None, Want::Hidden(&mut each));
        self.session.context_mut().truncate(n);
        hidden
    }

    /// Has `pick` choose a token by one row of the last, normalized hidden
    /// state.
    fn choose_one(&self, hidden: &[f32], out: &mut Vec<u32>, pick: Pick<'_>) -> Option<u32> {
        let (scores, tokens) = match &self.listed {
            Some(listed) => {
                let output = &self.target.weights().output;
                let ranges = listed.ranges();
                let scores = (self.session).apply_parts(&self.target, output, ranges, hidden);
                (scores, listed.tokens())
            }
            None => (self.scores(hidden), &self.weights().tokens[..]),
        };
        let place = Place {
            scores: &scores,
            tokens,
            sure: None,
        };
        choose(&self.target, place, out, pick).map(|(_, token)| token)
    }

    /// Gemma 4's assistant: guesses one token after another, all of them from
    /// the position of the first.
    fn guess_on(
        &mut self,
        target: &mut Context,
        next: u32,
        limit: usize,
        out: &mut Vec<u32>,
        pick: Pick<'_>,
    ) {
        let model = Arc::clone(&self.target);
        let (config, n) = (model.config(), target.tokens.len());
        let last = target.given.as_ref().and_then(|given| given.last_of(n));
        let last = last.expect("the caller checked it");
        let mut h = vec![0.0; config.n_embd];
        let norm = &model.weights().output_norm;
        normalize(self.session.table(), config, last, norm, &mut h);
        self.session.context_mut().encoded = Some(Box::new(Encoded {
            tokens: Vec::new(),
            kv: target.kv.some(&borrowed(config)),
            scales: Vec::new().into(),
        }));
        let mut token = next;
        for _ in 0..limit {
            let mut input = vec![0.0; h.len()];
            self.embed(token, &mut input);
            input.extend_from_slice(&h);
            let x = self.session.apply(&self.weights().fuse, &input);
            let mut hidden = Vec::new();
            let mut each = |_: usize, row: &[f32]| hidden = row.to_vec();
            let (start, want) = (Start::Rows(&x), Want::Hidden(&mut each));
            let place = Some(Rotary::From(n));
            self.session.run_from(&[token], start, place, want);
            self.session.context_mut().truncate(0);
            match self.choose_one(&hidden, out, pick) {
                Some(chosen) => token = chosen,
                None => break,
            }
            let back = self.weights().back.as_ref();
            h = (self.session).apply(back.expect("an assistant has it"), &hidden);
        }
        self.session.context_mut().encoded = None;
    }

    /// Makes rows of the model's own width of what the target gave.
    fn fuse(&self, given: &[f32]) -> Vec<f32> {
        let (w, kernels) = (self.weights(), self.session.table());
        if self.kind() == Some(DraftKind::Predictor) {
            // What the target's own scores are made of.
            let (config, norm) = (self.target.config(), &self.target.weights().output_norm);
            let mut rows = vec![0.0; given.len()];
            let both = rows.chunks_exact_mut(config.n_embd);
            for (out, row) in both.zip(given.chunks_exact(config.n_embd)) {
                normalize(kernels, config, row, norm, out);
            }
            return rows;
        }
        let eps = self.session.model().config().norm_eps;
        let normalized;
        let given = match w.norm_first.len() {
            0 => given,
            width => {
                let mut rows = given.to_vec();
                for row in rows.chunks_exact_mut(width) {
                    rms_norm_in_place(kernels, row, &w.norm_first, eps);
                }
                normalized = rows;
                &normalized
            }
        };
        let each;
        let given = match w.norm_each.len() {
            0 => given,
            width => {
                let (mut rows, d) = (given.to_vec(), self.target.config().n_embd);
                for row in rows.chunks_exact_mut(width) {
                    for (part, gains) in row.chunks_exact_mut(d).zip(w.norm_each.chunks_exact(d)) {
                        rms_norm_in_place(kernels, part, gains, eps);
                    }
                }
                each = rows;
                &each
            }
        };
        let mut fused = self.session.apply(&w.fuse, given);
        if !w.norm_after.is_empty() {
            for row in fused.chunks_exact_mut(w.norm_after.len()) {
                rms_norm_in_place(kernels, row, &w.norm_after, eps);
            }
        }
        fused
    }

    /// The embeddings of the target's tokens at `places`, and the rows of its
    /// media there.
    fn embed_all(&self, tokens: &[u32], media: &[Span], places: Range<usize>) -> Vec<f32> {
        let d = self.session.model().config().n_embd;
        let mut rows = vec![0.0; places.len() * d];
        for (place, row) in places.zip(rows.chunks_exact_mut(d)) {
            let within = |span: &&Span| (span.start..span.end()).contains(&place);
            match media.iter().find(within) {
                Some(Span { start, media, .. }) => {
                    // They may be wider, with what later layers add.
                    let own = &media.rows()[(place - start) * media.width()..];
                    row.copy_from_slice(&own[..d]);
                }
                None => self.embed(tokens[place], row),
            }
        }
        rows
    }

    /// The embedding of a token as the blocks read it.
    fn embed(&self, token: u32, out: &mut [f32]) {
        self.embedding(token, out);
        let config = self.session.model().config();
        let gains = &self.weights().embd_norm;
        if !gains.is_empty() {
            rms_norm_in_place(self.session.table(), out, gains, config.norm_eps);
        }
        let scale = config.embedding_scale;
        out.iter_mut().for_each(|value| *value *= scale);
    }

    /// The embedding of a token, the model's own or the target's. Their
    /// vocabularies may end with other tokens, which have none.
    fn embedding(&self, token: u32, out: &mut [f32]) {
        let own = self.session.model();
        let model = match own.weights().token_embd.rows {
            0 => &self.target,
            _ if own.config().borrows_cache() => &self.target,
            _ => own,
        };
        let matrix = &model.weights().token_embd;
        match (token as usize) < matrix.rows {
            true => read_row(model.gguf().mapping(), matrix, token as usize, out),
            false => out.fill(0.0),
        }
    }

    /// Scores tokens by rows of the last, normalized hidden state, with the
    /// model's own output matrix or the target's.
    fn scores(&self, hidden: &[f32]) -> Vec<f32> {
        let own = self.session.model();
        let model = match own.weights().output.rows {
            0 => &self.target,
            _ => own,
        };
        self.session
            .apply_of(model, &model.weights().output, hidden)
    }

    /// EAGLE-3 and prediction blocks: evaluates the pairs that `fused` makes
    /// with `tokens`, which are `embedded`, at the rotary positions of `place`.
    /// Returns the last hidden state of the last one, normalized, if it is
    /// `wanted`.
    fn run_pairs(
        &mut self,
        fused: &[f32],
        embedded: &[f32],
        tokens: &[u32],
        place: Option<Rotary<'_>>,
        wanted: bool,
    ) -> Vec<f32> {
        let model = Arc::clone(self.session.model());
        let (config, w) = (model.config(), self.weights());
        let (d, kernels) = (config.n_embd, self.session.table());
        let mut pairs = vec![0.0; 2 * fused.len()];
        let rows = embedded.chunks_exact(d).zip(fused.chunks_exact(d));
        for (pair, (token, row)) in pairs.chunks_exact_mut(2 * d).zip(rows) {
            let (first, second) = pair.split_at_mut(d);
            normalize(kernels, config, token, &w.pair_norms[0], first);
            normalize(kernels, config, row, &w.pair_norms[1], second);
        }
        // EAGLE-3's attention reads the pairs themselves, beside the residual
        // stream. A prediction block is an ordinary one, and reads one row.
        let (x, start);
        match self.kind() {
            Some(DraftKind::Eagle { norm_residual, .. }) => {
                x = match norm_residual {
                    true => pairs
                        .chunks_exact(d)
                        .skip(1)
                        .step_by(2)
                        .flatten()
                        .copied()
                        .collect(),
                    false => fused.to_vec(),
                };
                start = Start::Pairs(&x, &pairs);
            }
            _ => {
                x = self.session.apply(&w.fuse, &pairs);
                start = Start::Rows(&x);
            }
        }
        let mut hidden = Vec::new();
        let mut each = |_: usize, row: &[f32]| hidden = row.to_vec();
        let want = match wanted {
            true => Want::Hidden(&mut each),
            false => Want::State,
        };
        self.session.run_from(tokens, start, place, want);
        hidden
    }
}

/// Has `pick` choose one of the tokens of `place`, and adds it to the guess
/// when the target knows it. Returns its index among the scores and the token,
/// unless the guess ends here.
fn choose(
    target: &Model,
    place: Place<'_>,
    out: &mut Vec<u32>,
    pick: Pick<'_>,
) -> Option<(usize, u32)> {
    let (index, more) = match pick(place) {
        Next::Nothing => return None,
        Next::Last(index) => (index, false),
        Next::Token(index) => (index, true),
    };
    if index >= place.scores.len() {
        return None;
    }
    let token = place.tokens.get(index).copied().unwrap_or(index as u32);
    let known = (token as usize) < target.config().n_vocab;
    out.extend(known.then_some(token));
    (known && more).then_some((index, token))
}

/// The part of a token's time that a model takes to score the vocabulary. The
/// weights that are read for each say it well enough.
fn share_of_scores(model: &Model) -> f32 {
    let config = model.config();
    let used = |tensor: &TensorInfo| {
        let block = tensor.name.strip_prefix("blk.")?;
        let block: usize = block.split('.').next()?.parse().ok()?;
        let share = match &config.routing {
            Some(routing) if tensor.name.contains("_exps.") => {
                routing.used as f32 / routing.count as f32
            }
            _ => 1.0,
        };
        (block < config.n_layer).then_some(share * tensor.size as f32)
    };
    let blocks: f32 = model.gguf().tensors().iter().filter_map(used).sum();
    let output = &model.weights().output;
    let scores = (output.rows * output.matrix.row_bytes) as f32;
    scores / (scores + blocks)
}

/// The places of the `count` highest scores, the highest first.
fn highest(scores: &[f32], count: usize) -> Vec<usize> {
    /// Scores that are passed over together when none of them is high enough.
    const TOGETHER: usize = 64;
    let mut best: Vec<(f32, usize)> = Vec::with_capacity(count + 1);
    let mut least = f32::NEG_INFINITY;
    for (index, scores) in scores.chunks(TOGETHER).enumerate() {
        let top = (scores.iter()).fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
        if top <= least && best.len() == count {
            continue;
        }
        for (at, &score) in scores.iter().enumerate() {
            if score > least || best.len() < count {
                let place = best.partition_point(|&(other, _)| other >= score);
                best.insert(place, (score, index * TOGETHER + at));
                best.truncate(count);
                least = best[best.len() - 1].0;
            }
        }
    }
    best.into_iter().map(|(_, index)| index).collect()
}

/// The layers of a Gemma 4 whose caches its assistant reads: those that the
/// last windowed layer and the last one read.
fn borrowed(target: &Config) -> [usize; 2] {
    let last = [target.n_layer - 2, target.n_layer - 1];
    last.map(|layer| target.layers[layer].kv_source.unwrap_or(layer))
}

/// Checks that what a draft model reads of its target is there.
fn fits(draft: &Draft, model: &Model, target: &Model) -> Result<()> {
    let (config, ends) = (model.config(), model.weights());
    let (own, weights) = (target.config(), target.weights());
    let other = |what: &str| {
        Err(Error::invalid(format!(
            "the draft model was made for another model, {what}"
        )))
    };
    // It may score tokens with the target's matrices.
    let shares = ends.token_embd.rows == 0 || ends.output.rows == 0;
    if draft.width != own.n_embd || (shares && config.n_embd != own.n_embd) {
        return other("of another width");
    }
    if draft.layers.iter().any(|&layer| layer > own.n_layer) {
        return other("with more layers");
    }
    if draft.kind == DraftKind::Predictor && draft.layers[0] != own.n_layer {
        return other("with fewer layers");
    }
    // These carry more than one row from block to block. A prediction block
    // reads the one that the scores are made of.
    let streams = weights.extras.hyper.is_some() && draft.kind != DraftKind::Predictor;
    if streams
        || weights.altup.is_some()
        || weights.inkling.is_some()
        || weights.extras.metis.is_some()
        || own.residual_group > 0
        || own.passes.is_some()
    {
        return Err(Error::unsupported(
            "draft models that read hidden states, for this model",
        ));
    }
    if draft.kind != DraftKind::Assistant {
        return Ok(());
    }
    if own.arch != "gemma4" || own.n_layer < 2 {
        return other("a Gemma 4");
    }
    for layer in &config.layers {
        let read = &own.layers[own.n_layer - 2 + layer.kv_source.unwrap_or(0)];
        let shape = |layer: &LayerSpec| (layer.n_head_kv, layer.head_dim, layer.value_width());
        // It must not look back further than the cache reaches.
        let reaches = match (read.window, layer.window) {
            (0, _) => true,
            (_, 0) => false,
            (kept, window) => window <= kept,
        };
        if shape(read) != shape(layer) || !reaches {
            return other("with other caches");
        }
    }
    Ok(())
}
