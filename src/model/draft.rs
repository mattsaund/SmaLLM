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
//! Gemma 4    x    = fuse(embedding of the last token, h)
//!            layers attend to the keys and values of the target's last ones
//!            h    = back(norm(x))             goes with the next token. The
//!                                             first one is the target's
//! ```
//!
//! What is kept of a text and how guesses are made of it is as in llama.cpp
//! (`common/speculative.cpp`).

#[cfg(test)]
mod tests;

use std::sync::Arc;

use super::config::{Config, Draft, DraftKind, LayerSpec};
use super::context::Context;
use super::forward::{Start, Want, normalize, read_row, rms_norm_in_place};
use super::given::Given;
use super::t5::Encoded;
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
    /// The norm of the second part of a pair (EAGLE-3).
    pair_norm: Norm,
    /// The gains of an RMS norm of embeddings. Empty for none.
    embd_norm: Vec<f32>,
    /// Back to the target's width (Gemma 4's assistant).
    back: Option<Linear>,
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
                _ => whole(file, "fc", d, read)?,
            },
            norm_first: Vec::new(),
            norm_after: Vec::new(),
            pair_norm: Norm::default(),
            embd_norm: Vec::new(),
            back: None,
            tokens: draft_tokens(file, config.n_vocab)?,
        };
        match draft.kind {
            DraftKind::Eagle { norm_first, .. } => {
                if norm_first {
                    weights.norm_first = vector(file, "enc.output_norm.weight", read)?;
                }
                weights.pair_norm = norm(file, "blk.0.attn_norm_2", d)?;
                // What else attention may have reads single rows.
                for part in ["qkv", "gate", "ve_gate", "vres_lambda"] {
                    if file.tensor(&format!("blk.0.attn_{part}.weight")).is_some() {
                        return Err(Error::unsupported(format!("EAGLE-3 with attn_{part}")));
                    }
                }
            }
            DraftKind::Block { .. } => {
                weights.norm_after = vector(file, "enc.output_norm.weight", d)?;
                let norm = optional_vector(file, "token_embd_norm.weight", d)?;
                weights.embd_norm = norm.unwrap_or_default();
            }
            DraftKind::Assistant => {
                weights.back = Some(whole(file, "nextn.post_projection", draft.width, d)?);
            }
        }
        Ok(weights)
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

/// Chooses one of the tokens that are scored, as its place among the scores.
/// They are those of the vocabulary in order, unless there is a list of them.
/// `None` ends the guess.
pub type Pick<'p> = &'p mut dyn FnMut(&[f32], &[u32]) -> Option<usize>;

/// What guesses the next tokens of a session.
pub(super) struct Drafter {
    /// Runs the draft model, in a context of its own.
    session: Session,
    /// The model that it guesses for.
    target: Arc<Model>,
    /// The first token of the text, for EAGLE-3. Its context has the token
    /// that comes after each, so this one is not in there.
    first: u32,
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
        // EAGLE-3 goes on from what its block puts out.
        if let Some(DraftKind::Eagle { .. }) = config.draft.as_ref().map(|draft| draft.kind) {
            let given = Given::new(vec![config.n_layer], config.n_embd, false);
            session.context_mut().given = Some(Box::new(given));
        }
        Drafter {
            session,
            target,
            first: 0,
        }
    }

    /// The same for a sibling of the target's session.
    pub fn sibling(&self) -> Drafter {
        Drafter::with(Arc::clone(&self.target), self.session.sibling())
    }

    fn draft(&self) -> Option<&Draft> {
        self.session.model().config().draft.as_ref()
    }

    fn weights(&self) -> &DraftWeights {
        let weights = &self.session.model().weights().extras.draft;
        weights.as_deref().expect("a model with a draft's settings")
    }

    /// Whether it must have read the text from its start.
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

    /// Reads what the target gave, once it fills a batch.
    pub fn follow(&mut self, target: &mut Context) {
        match &target.given {
            Some(given) if given.len() >= self.session.batch() => self.catch_up(target),
            _ => {}
        }
    }

    /// Reads what the target gave.
    pub fn catch_up(&mut self, target: &mut Context) {
        let Some(given) = &mut target.given else {
            return;
        };
        if !self.reads_all() {
            return given.forget(given.end().saturating_sub(1));
        }
        // What of the context is of this text. EAGLE-3 pairs a token with the
        // one after it, and its context holds that one.
        let after = self.after();
        let (tokens, held) = (&target.tokens, self.session.tokens());
        let mut same = match after {
            1 if tokens.first() != Some(&self.first) => 0,
            _ => {
                let pairs = held.iter().zip(&tokens[after.min(tokens.len())..]);
                // What a token is paired with changes little.
                pairs.take_while(|(a, b)| a == b).count() + after
            }
        };
        same = same.min(held.len());
        if given.first() > same {
            // Something was not read, so there are no guesses from here on.
            return given.forget(given.end());
        }
        let context = self.session.context_mut();
        context.truncate(same);
        // The pair that stays with another token counts as one with this.
        if let (1, Some(&token), Some(last)) = (after, tokens.get(same), context.tokens.last_mut())
        {
            *last = token;
        }
        self.first = tokens.first().copied().unwrap_or(0);
        let end = given.end().min(tokens.len().saturating_sub(after));
        while same < end {
            let count = (end - same).min(self.session.batch());
            let fused = self.fuse(given.rows(same..same + count));
            let tokens = &tokens[same + after..][..count];
            match after {
                1 => drop(self.run_pairs(&fused, tokens, false)),
                _ => {
                    let start = Start::Kept(&fused);
                    self.session.run_from(tokens, start, None, Want::State);
                }
            }
            same += count;
        }
        given.forget(end);
    }

    /// How far behind its position the token is that a row of the context
    /// goes with.
    fn after(&self) -> usize {
        let kind = self.draft().map(|draft| draft.kind);
        usize::from(matches!(kind, Some(DraftKind::Eagle { .. })))
    }

    /// Follows tokens `keep..keep + discard` of the target being dropped, and
    /// those after them moving down.
    pub fn shift(&mut self, keep: usize, discard: usize) {
        if !self.reads_all() || discard == 0 {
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
    /// `next`, as long as `pick` chooses some.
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
        let Some(kind) = self.draft().map(|draft| draft.kind) else {
            return self.guess_alone(&target.tokens, next, limit, out, pick);
        };
        self.catch_up(target);
        let n = target.tokens.len();
        let Some(given) = &target.given else { return };
        match kind {
            DraftKind::Eagle { .. } => {
                // Only the last token is left, which goes with `next`.
                let Some(last) = given
                    .last_of(n)
                    .filter(|_| self.session.tokens().len() + 1 >= n)
                else {
                    return;
                };
                self.guess_by_pairs(last, n, next, limit, out, pick);
            }
            DraftKind::Block { size, mask } => {
                if n > 0 && self.session.tokens().len() == n {
                    let count = limit.min(size - 1);
                    self.guess_block(next, mask, count, out, pick);
                }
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
        // Bring the draft model's context in line.
        let drafter = &mut self.session;
        let pairs = drafter.tokens().iter().zip(context);
        let shared = pairs.take_while(|(a, b)| a == b).count();
        drafter.truncate(shared);
        let mut missing = context[shared..].to_vec();
        missing.push(next);
        if drafter.tokens().len() + missing.len() + limit > drafter.n_ctx() {
            return;
        }
        // The last guess is not evaluated by the draft model.
        for _ in 0..limit {
            if drafter.eval(&missing).is_err() {
                return;
            }
            let Some(token) = choose(&self.target, drafter.logits(), &[], out, pick) else {
                return;
            };
            missing.clear();
            missing.push(token);
        }
    }

    /// EAGLE-3: guesses one token after another, from what the target gave of
    /// the last of `n` tokens on.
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
        for _ in 0..limit {
            let hidden = self.run_pairs(&fused, &[token], true);
            // What the block put out stands for what the target would give.
            let context = self.session.context_mut();
            let len = context.tokens.len();
            let own = context.given.as_ref().and_then(|given| given.last_of(len));
            fused = own.expect("it was just computed").to_vec();
            let scores = self.scores(&hidden);
            match choose(&self.target, &scores, &self.weights().tokens, out, pick) {
                Some(chosen) => token = chosen,
                None => break,
            }
        }
        self.session.context_mut().truncate(n);
    }

    /// DFlash: guesses `count` tokens at once.
    fn guess_block(
        &mut self,
        next: u32,
        mask: u32,
        count: usize,
        out: &mut Vec<u32>,
        pick: Pick<'_>,
    ) {
        let d = self.session.model().config().n_embd;
        let mut tokens = vec![mask; count + 1];
        tokens[0] = next;
        let mut rows = vec![0.0; tokens.len() * d];
        for (row, &token) in rows.chunks_exact_mut(d).zip(&tokens) {
            self.embed(token, row);
        }
        let n = self.session.tokens().len();
        let mut hidden = Vec::with_capacity(count * d);
        let mut each = |index: usize, row: &[f32]| {
            if index > 0 {
                hidden.extend_from_slice(row);
            }
        };
        let start = Start::Rows(&rows);
        self.session
            .run_from(&tokens, start, None, Want::Hidden(&mut each));
        self.session.context_mut().truncate(n);
        let scores = self.scores(&hidden);
        for row in scores.chunks_exact(scores.len() / count) {
            if choose(&self.target, row, &self.weights().tokens, out, pick).is_none() {
                return;
            }
        }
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
            self.session.run_from(&[token], start, Some(n), want);
            self.session.context_mut().truncate(0);
            let scores = self.scores(&hidden);
            match choose(&self.target, &scores, &self.weights().tokens, out, pick) {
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
        let mut fused = self.session.apply(&w.fuse, given);
        if !w.norm_after.is_empty() {
            for row in fused.chunks_exact_mut(w.norm_after.len()) {
                rms_norm_in_place(kernels, row, &w.norm_after, eps);
            }
        }
        fused
    }

    /// The embedding of a token, the model's own or the target's. Their
    /// vocabularies may end with other tokens, which have none.
    fn embed(&self, token: u32, out: &mut [f32]) {
        let own = self.session.model();
        let model = match own.weights().token_embd.rows {
            0 => &self.target,
            _ if own.config().borrows_cache() => &self.target,
            _ => own,
        };
        let matrix = &model.weights().token_embd;
        match (token as usize) < matrix.rows {
            true => read_row(model.gguf().mapping(), matrix, token as usize, out),
            false => return out.fill(0.0),
        }
        let (gains, eps) = (&self.weights().embd_norm, own.config().norm_eps);
        if !gains.is_empty() {
            rms_norm_in_place(self.session.table(), out, gains, eps);
        }
        let scale = own.config().embedding_scale;
        out.iter_mut().for_each(|value| *value *= scale);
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

    /// EAGLE-3: evaluates the pairs that `fused` makes with `tokens`. Returns
    /// the last hidden state of the last one, normalized, if it is `wanted`.
    fn run_pairs(&mut self, fused: &[f32], tokens: &[u32], wanted: bool) -> Vec<f32> {
        let model = Arc::clone(self.session.model());
        let (config, w) = (model.config(), self.weights());
        let (d, kernels) = (config.n_embd, self.session.table());
        let kind = config.draft.as_ref().map(|draft| draft.kind);
        let Some(DraftKind::Eagle { norm_residual, .. }) = kind else {
            unreachable!("only EAGLE-3 has pairs");
        };
        let none = Norm::default();
        let embd_norm = model.weights().layers[0].attn_norm.as_ref();
        let mut x = fused.to_vec();
        let mut pairs = vec![0.0; 2 * x.len()];
        let mut embedded = vec![0.0; d];
        let rows = pairs.chunks_exact_mut(2 * d).zip(x.chunks_exact_mut(d));
        for ((pair, x), &token) in rows.zip(tokens) {
            let (first, second) = pair.split_at_mut(d);
            self.embed(token, &mut embedded);
            normalize(
                kernels,
                config,
                &embedded,
                embd_norm.unwrap_or(&none),
                first,
            );
            normalize(kernels, config, x, &w.pair_norm, second);
            if norm_residual {
                x.copy_from_slice(second);
            }
        }
        let mut hidden = Vec::new();
        let mut each = |_: usize, row: &[f32]| hidden = row.to_vec();
        let want = match wanted {
            true => Want::Hidden(&mut each),
            false => Want::State,
        };
        let start = Start::Pairs(&x, &pairs);
        self.session.run_from(tokens, start, None, want);
        hidden
    }
}

/// Has `pick` choose one of the tokens that `scores` are for, and adds it to
/// the guess when the target knows it.
fn choose(
    target: &Model,
    scores: &[f32],
    tokens: &[u32],
    out: &mut Vec<u32>,
    pick: Pick<'_>,
) -> Option<u32> {
    let index = pick(scores, tokens).filter(|&index| index < scores.len())?;
    let token = tokens.get(index).copied().unwrap_or(index as u32);
    let known = (token as usize) < target.config().n_vocab;
    out.extend(known.then_some(token));
    known.then_some(token)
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
    // These carry more than one row from block to block.
    if weights.altup.is_some()
        || weights.inkling.is_some()
        || weights.extras.metis.is_some()
        || weights.extras.hyper.is_some()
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
