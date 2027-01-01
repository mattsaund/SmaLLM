//! Embedding and reranking: one vector, or a score, for a whole text.
//!
//! Two kinds of model do this. Encoders (`encoder.rs`) read their input at
//! once, every token seeing every other. Decoders made for it, such as
//! Qwen3-Embedding, read it like a prompt, and what they compute for its
//! tokens is pooled instead of turned into logits.

use std::ops::Range;
use std::sync::Arc;

use super::encoder::{Encoder, Runner};
use super::forward::DEFAULT_BATCH_DEVICES;
use super::matmul::TILE_BATCH;
use super::rwkv::layer_norm;
use super::session::common;
use super::{CacheType, Input, Model, Scales, Session, SessionConfig};
use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::gpu::DeviceChoice;
use crate::kernels;

/// How the token outputs become one result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    /// The average of every token's output.
    Mean,
    /// The output of the first token, `[CLS]`.
    Cls,
    /// The output of the last token.
    Last,
    /// One token's output through a classifier: a reranker's score. The
    /// first token's in an encoder, the last one's in a decoder.
    Rank,
    /// None: the output of every token, one after the other. The encoders of
    /// speech models are read like this.
    Each,
}

impl Pooling {
    /// The pooling an option names: mean, cls, last or none. Scores are for
    /// models made to give them.
    pub fn from_name(name: &str) -> Option<Pooling> {
        match name {
            "mean" => Some(Pooling::Mean),
            "cls" => Some(Pooling::Cls),
            "last" => Some(Pooling::Last),
            "none" => Some(Pooling::Each),
            _ => None,
        }
    }

    /// How a model file says its output is pooled, if it does.
    pub(super) fn of(file: &Gguf, arch: &str) -> Result<Option<Pooling>> {
        Ok(match file.get_usize(&format!("{arch}.pooling_type")) {
            Some(1) => Some(Pooling::Mean),
            Some(2) => Some(Pooling::Cls),
            Some(3) => Some(Pooling::Last),
            Some(4) => Some(Pooling::Rank),
            // A file that does not say how to pool, and carries a
            // classifier, is a reranker. llama.cpp needs `--reranking` to
            // know that.
            None if file.tensor("cls.output.weight").is_some() => Some(Pooling::Rank),
            None | Some(0) => None,
            Some(other) => {
                return Err(Error::unsupported(format!("pooling type {other}")));
            }
        })
    }
}

/// Runs an embedding or reranking model.
pub struct Embedder {
    model: Arc<Model>,
    pooling: Pooling,
    /// How much of each of the model's LoRA adapters is added.
    scales: Scales,
    /// The threads, batches and devices that were asked for.
    config: SessionConfig,
    runs: Runs,
}

/// What an embedder runs the model with.
enum Runs {
    Encoder(Box<Runner>),
    /// None only after another one could not be made.
    Decoder(Option<Box<Session>>),
}

impl Embedder {
    /// Prepares to run `model` on `threads` threads, with the pooling its
    /// file asks for. Zero threads picks one per physical core.
    pub fn new(model: Arc<Model>, threads: usize) -> Result<Embedder> {
        let pooling = model.pooling().ok_or_else(|| {
            Error::invalid("this is not an embedding or reranking model, and no pooling was chosen")
        })?;
        Embedder::with_pooling(model, threads, pooling)
    }

    /// Like [`new`](Self::new), for a model whose file does not say how to
    /// pool its output, or to pool it another way. Any decoder can be used
    /// like this.
    pub fn with_pooling(model: Arc<Model>, threads: usize, pooling: Pooling) -> Result<Embedder> {
        let config = SessionConfig {
            threads,
            batch_threads: threads,
            ..Default::default()
        };
        Embedder::with_config(model, &config, pooling)
    }

    /// Like [`with_pooling`](Self::with_pooling), with what `config` says of
    /// threads, batches and devices. The size of the context is that of the model.
    pub fn with_config(
        model: Arc<Model>,
        config: &SessionConfig,
        pooling: Pooling,
    ) -> Result<Embedder> {
        if model.decoder_start().is_some() {
            return Err(Error::unsupported(
                "embeddings from a model with a decoder too",
            ));
        }
        if model.is_decision() {
            return Err(Error::unsupported("embeddings from a decision model"));
        }
        if model.is_draft() {
            return Err(Error::unsupported("embeddings from a draft model"));
        }
        let ranks = match model.encoder() {
            Some(encoder) => encoder.ranks(),
            None => model.weights().head.classifier.is_some(),
        };
        if pooling == Pooling::Rank && !ranks {
            return Err(Error::invalid("this model has no classifier to rank with"));
        }
        model.gguf().read_ahead();
        let runs = match model.is_encoder() {
            true => {
                let mut runner = Runner::new(config.threads)?;
                runner.run_on(&model, &config.device)?;
                Runs::Encoder(Box::new(runner))
            }
            false => Runs::Decoder(Some(Box::new(session_for(&model, config, 1)?))),
        };
        Ok(Embedder {
            scales: Arc::clone(model.adapters().scales()),
            config: config.clone(),
            model,
            pooling,
            runs,
        })
    }

    /// The model this runs.
    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    /// The layers that run on GPUs: the name of each, and its layers. Empty when the
    /// CPU runs all.
    pub fn places(&self) -> Vec<(String, Range<usize>)> {
        match &self.runs {
            Runs::Encoder(runner) => {
                let card = runner.card().into_iter();
                let layers = 0..self.model.config().n_layer;
                card.map(|info| (info.name.clone(), layers.clone()))
                    .collect()
            }
            Runs::Decoder(session) => session.as_ref().map_or(Vec::new(), |s| s.places()),
        }
    }

    /// The share of the model's layers that run on GPUs.
    pub fn on_gpus(&self) -> f64 {
        let placed: usize = self.places().iter().map(|(_, layers)| layers.len()).sum();
        placed as f64 / self.model.config().n_layer.max(1) as f64
    }

    /// How the output is pooled.
    pub fn pooling(&self) -> Pooling {
        self.pooling
    }

    /// How much of each of the model's LoRA adapters is added.
    pub fn adapters(&self) -> &Scales {
        &self.scales
    }

    /// Sets how much of each of the model's LoRA adapters is added from now
    /// on, in the order they were loaded. The model's own scales hold
    /// otherwise.
    pub fn set_adapters(&mut self, scales: &[f32]) -> Result<()> {
        self.model.adapters().check(scales)?;
        self.scales = scales.into();
        Ok(())
    }

    /// The tokens of a text to embed.
    pub fn tokens(&self, text: &str) -> Vec<u32> {
        self.model.tokenizer().encode(text, true, true)
    }

    /// How many tokens an input may have: as many as those that the model was trained with.
    pub fn max_tokens(&self) -> usize {
        let trained_with = self.model.config().n_ctx_train;
        let places = self.model.encoder().and_then(Encoder::max_tokens);
        places.map_or(trained_with, |places| places.min(trained_with))
    }

    /// The same tokens without the end of a text that is too long. What the model wants
    /// after a text stays, since it was trained with that.
    pub fn cut(&self, tokens: &mut Vec<u32>) {
        let most = self.max_tokens();
        if tokens.len() <= most {
            return;
        }
        let around = self.tokens("");
        let (own, given) = (around.iter().rev(), tokens.iter().rev());
        let after = own.zip(given).take_while(|(own, given)| own == given);
        let after = after.count().min(most);
        tokens.drain(most - after..tokens.len() - after);
    }

    /// The tokens of a query and a document to score, laid out by the
    /// model's own template for that when it has one.
    pub fn pair(&self, query: &str, document: &str) -> Vec<u32> {
        let file = self.model.gguf();
        match file.get_str("tokenizer.chat_template.rerank") {
            Some(template) => {
                let text = fill(template, query, document);
                self.model.tokenizer().encode(&text, false, true)
            }
            None => self.model.tokenizer().encode_pair(query, document),
        }
    }

    /// The pooled output for `tokens`: an embedding, or a reranker's
    /// scores. Embeddings are not normalized. See [`normalize`].
    pub fn embed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.embed_input(Input::Tokens(tokens))
    }

    /// What [`embed`](Self::embed) gives for each of several inputs. Many short ones
    /// are read at once, which takes little longer on a graphics card than one does.
    /// On the CPU one that begins like the one before is read on from there, as the
    /// pairs of a reranking decoder are, which all begin with the same instruction.
    pub fn embed_all(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        if let Runs::Encoder(runner) = &mut self.runs {
            let inputs: Vec<Input<'_>> =
                inputs.iter().map(|tokens| Input::Tokens(tokens)).collect();
            return runner.embed(&self.model, &self.scales, &inputs, self.pooling);
        }
        let mut made = Vec::with_capacity(inputs.len());
        while made.len() < inputs.len() {
            let rest = &inputs[made.len()..];
            match self.at_once(rest) {
                1 => made.push(self.embed(&rest[0])?),
                count => made.extend(self.embed_together(&rest[..count])?),
            }
        }
        Ok(made)
    }

    /// How many of the first `inputs` are read in one batch, so that
    /// [`embed_all`](Self::embed_all) has the results for them at the same time. One at
    /// least.
    pub fn at_once(&self, inputs: &[Vec<u32>]) -> usize {
        let session = match &self.runs {
            Runs::Encoder(runner) => return runner.at_once(inputs),
            Runs::Decoder(Some(session)) => session,
            Runs::Decoder(None) => return 1,
        };
        let apart = self.model.adapters().wait_for_tokens(&self.scales);
        if apart || !self.model.reads_texts_together() {
            return 1;
        }
        // On the CPU a text gives the same in any company, to the last bit. A few rows
        // alone have kernels of their own, which round in another way.
        let least = match session.places().is_empty() {
            true => TILE_BATCH,
            false => 1,
        };
        let most = session.batch().min(session.n_ctx());
        let goes_on = self.goes_on(session);
        let mut rows = 0;
        let mut before: &[u32] = &[];
        let fitting = inputs.iter().take_while(|tokens| {
            rows += tokens.len();
            // One that has most of its tokens from the one before is read after it.
            let apart = goes_on && 2 * common(before, tokens) > tokens.len();
            before = tokens;
            tokens.len() >= least && rows <= most && !apart
        });
        fitting.count().max(1)
    }

    /// Whether a text is read on from where it begins to differ from the last one that
    /// `session` read. That takes a model whose tokens see all before them and none
    /// after, and a result that is made of the last token alone. A card reads texts
    /// together.
    fn goes_on(&self, session: &Session) -> bool {
        let last = match self.pooling {
            Pooling::Rank => !averages(&self.model, self.pooling),
            pooling => pooling == Pooling::Last,
        };
        let config = self.model.config();
        let sees_all = config.causal && config.layers.iter().all(|layer| layer.window == 0);
        last && sees_all && self.model.reads_texts_together() && session.places().is_empty()
    }

    /// Reads `inputs` in one batch, which has room for them.
    fn embed_together(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        let Runs::Decoder(Some(session)) = &mut self.runs else {
            unreachable!("a session that has room for them");
        };
        session.clear();
        session.adapt(self.model.adapters().over(&[], &self.scales));
        let texts: Vec<&[u32]> = inputs.iter().map(Vec::as_slice).collect();
        let counts = texts.iter().map(|text| text.len()).collect();
        let mut pools = Pools::new(&self.model, self.pooling, counts);
        session.eval_texts(&texts, |text, index, hidden| pools.add(text, index, hidden))?;
        Ok(pools.finish(session))
    }

    /// What [`embed`](Self::embed) gives for rows that take the place of token
    /// embeddings, too.
    pub fn embed_input(&mut self, input: Input<'_>) -> Result<Vec<f32>> {
        let config = self.model.config();
        let count = input.positions(config.n_embd)?;
        if count == 0 {
            return Err(Error::invalid("the input is empty"));
        }
        let goes_on = match &self.runs {
            Runs::Decoder(Some(session)) => self.goes_on(session),
            _ => false,
        };
        let session = match &mut self.runs {
            Runs::Encoder(runner) => {
                let mut made = runner.embed(&self.model, &self.scales, &[input], self.pooling)?;
                return Ok(made.pop().expect("one for each input"));
            }
            Runs::Decoder(session) => session,
        };
        // What is longer than the model's context is refused below.
        let wanted = count.min(config.n_ctx_train);
        let fits = |session: &Session| {
            wanted <= session.n_ctx() && (config.causal || wanted <= session.batch())
        };
        if !session.as_deref().is_some_and(fits) {
            // What the last session has on a card goes first.
            *session = None;
            let larger = session_for(&self.model, &self.config, wanted)?;
            *session = Some(Box::new(larger));
        }
        let session = session.as_mut().expect("there is one by now");
        let tokens = match input {
            Input::Tokens(tokens) => tokens,
            Input::Embeddings(_) => &[],
        };
        let applied = self.model.adapters().over(tokens, &self.scales);
        let batch = session.batch();
        let held = match goes_on {
            true => session.held(tokens, &applied),
            false => 0,
        };
        let held = reusable(held, session.tokens().len(), count, batch);
        session.truncate(held);
        session.adapt(applied);
        let mut pools = Pools::new(&self.model, self.pooling, vec![count]);
        if held == 0 {
            session.eval_hidden(input, |index, hidden| pools.add(0, index, hidden))?;
        }
        // The batches end where those of the whole text do.
        let mut from = held;
        while from > 0 && from < count {
            let to = (from / batch * batch + batch).min(count);
            let each = |index: usize, hidden: &[f32]| pools.add(0, from + index, hidden);
            session.eval_hidden(Input::Tokens(&tokens[from..to]), each)?;
            from = to;
        }
        let mut made = pools.finish(session);
        Ok(made.pop().expect("one for the input"))
    }
}

/// How many tokens of a text of `count` need not be read again, if the rest is to give
/// the same bits as the whole text. The context has the first `held` of them from a
/// text of `before`. Batches end at multiples of `batch`, and those of fewer than
/// [`TILE_BATCH`] rows have kernels of their own, which round in another way.
fn reusable(held: usize, before: usize, count: usize, batch: usize) -> usize {
    let mut held = held.min(before).min(count - 1);
    if held == 0 {
        return 0;
    }
    for len in [before, count] {
        let last = (len - 1) / batch * batch;
        if len - last < TILE_BATCH {
            held = held.min(last);
        }
    }
    let start = held / batch * batch;
    let end = (start + batch).min(count);
    match held == start {
        true => held,
        false => held.min(end.saturating_sub(TILE_BATCH).max(start)),
    }
}

/// Whether the result is the average of all tokens. That is what some rerankers'
/// classifiers read, too.
fn averages(model: &Model, pooling: Pooling) -> bool {
    let averaged = model.weights().head.prediction.is_some();
    pooling == Pooling::Mean || pooling == Pooling::Rank && averaged
}

/// What the tokens of some texts give, pooled for each text.
struct Pools<'m> {
    model: &'m Model,
    pooling: Pooling,
    /// The tokens of each text.
    counts: Vec<usize>,
    /// What was chosen of each text so far, added up, or one row after another for
    /// [`Pooling::Each`].
    pooled: Vec<Vec<f32>>,
}

impl<'m> Pools<'m> {
    fn new(model: &'m Model, pooling: Pooling, counts: Vec<usize>) -> Pools<'m> {
        let width = model.config().n_embd;
        let empty = |&count: &usize| match pooling {
            Pooling::Each => Vec::with_capacity(count * width),
            _ => vec![0.0; width],
        };
        Pools {
            pooled: counts.iter().map(empty).collect(),
            model,
            pooling,
            counts,
        }
    }

    /// Takes the output of token `index` of a text.
    fn add(&mut self, text: usize, index: usize, hidden: &[f32]) {
        let chosen = match self.pooling {
            _ if averages(self.model, self.pooling) => true,
            Pooling::Each => return self.pooled[text].extend_from_slice(hidden),
            Pooling::Cls => index == 0,
            _ => index + 1 == self.counts[text],
        };
        if chosen {
            for (sum, value) in self.pooled[text].iter_mut().zip(hidden) {
                *sum += value;
            }
        }
    }

    /// What the model's maps after the pooling make of each text, on the threads of
    /// `session`.
    fn finish(mut self, session: &Session) -> Vec<Vec<f32>> {
        if averages(self.model, self.pooling) {
            for (pooled, &count) in self.pooled.iter_mut().zip(&self.counts) {
                let share = 1.0 / count as f32;
                pooled.iter_mut().for_each(|value| *value *= share);
            }
        }
        let head = &self.model.weights().head;
        if self.pooling != Pooling::Rank && head.dense.is_empty() {
            return self.pooled;
        }
        // One after the other, each text gives the same bits in any company. What a
        // card read has others anyway, and the maps take all of it at once.
        if session.places().is_empty() {
            let each = self.pooled.iter().map(|pooled| self.map(session, pooled));
            return each.collect();
        }
        let width = self.model.config().n_embd;
        let rows = |pooled: &Vec<f32>| pooled.len() / width;
        let all = self.map(session, &self.pooled.concat());
        let width = all.len() / self.pooled.iter().map(rows).sum::<usize>().max(1);
        let mut rest = all.as_slice();
        let own = self.pooled.iter().map(|pooled| {
            let (own, others) = rest.split_at(rows(pooled) * width);
            rest = others;
            own.to_vec()
        });
        own.collect()
    }

    /// What the model's maps after the pooling make of each of the `rows`.
    fn map(&self, session: &Session, rows: &[f32]) -> Vec<f32> {
        let (config, head) = (self.model.config(), &self.model.weights().head);
        let mut rows = rows.to_vec();
        if self.pooling == Pooling::Rank {
            if let Some((linear, norm)) = &head.prediction {
                rows = session.apply(linear, &rows);
                kernels::best().gelu_exact(&mut rows);
                for row in rows.chunks_exact_mut(linear.rows) {
                    layer_norm(row, &norm.gain, &norm.bias, config.norm_eps);
                }
            }
            if let Some(classifier) = &head.classifier {
                let mut scores = session.apply(classifier, &rows);
                // Qwen3's reranker answers yes or no, and its score is how
                // sure it is of yes.
                if classifier.rows > 1 {
                    scores.chunks_exact_mut(classifier.rows).for_each(softmax);
                }
                return scores;
            }
        }
        for linear in &head.dense {
            rows = session.apply(linear, &rows);
        }
        rows
    }
}

/// Tokens that there is room for at first in a model that reads its input at once.
const FIRST: usize = 512;

/// Tokens that there is room for at first on a graphics card, where the cache of a
/// whole context is reckoned with. Few texts are longer.
const FIRST_ON_CARDS: usize = 8192;

/// A session for embedding inputs of up to `tokens` tokens, and longer ones where
/// that costs nothing. The model's layers go to the devices of `config`.
fn session_for(model: &Arc<Model>, config: &SessionConfig, tokens: usize) -> Result<Session> {
    let (causal, trained_with) = (model.config().causal, model.config().n_ctx_train);
    // One that reads its input at once needs room for that in a batch.
    let whole = match causal {
        true => 0,
        false => tokens
            .next_power_of_two()
            .clamp(FIRST.min(trained_with), trained_with),
    };
    if !matches!(config.device, DeviceChoice::Cpu) {
        let longer = tokens.next_power_of_two().max(FIRST_ON_CARDS);
        // Which rotary angles some models take depends on the size of the context.
        let n_ctx = match model.weights().rope_factors_long {
            Some(_) => trained_with,
            None => longer.min(trained_with),
        };
        let with = |batch: usize| SessionConfig {
            n_ctx,
            batch: batch.max(whole).min(n_ctx),
            cache: CacheType::F16,
            ..config.clone()
        };
        // Larger batches read many texts faster. They need more room.
        let fits = |config: &SessionConfig| Session::fits_on_gpus(model, config, 0) == Some(true);
        let config = match config.batch {
            0 => [2048, 1024].map(with).into_iter().find(fits),
            chosen => Some(with(chosen)),
        };
        let config = config.unwrap_or_else(|| with(DEFAULT_BATCH_DEVICES));
        let session = Session::unchecked(Arc::clone(model), config)?;
        if !session.places().is_empty() {
            return Ok(session);
        }
    }
    let config = SessionConfig {
        n_ctx: trained_with,
        device: DeviceChoice::Cpu,
        ..config.clone()
    };
    let config = match causal {
        true => config,
        // The cache keeps what is computed exactly: nothing of it outlives the input.
        false => SessionConfig {
            batch: whole,
            cache: CacheType::F32,
            ..config
        },
    };
    Session::unchecked(Arc::clone(model), config)
}

/// Puts a query and a document into a reranking template, in one pass, so
/// that what they say is never taken for a place to fill.
fn fill(template: &str, query: &str, document: &str) -> String {
    let mut out = String::new();
    let mut rest = template;
    while let Some(at) = rest.find('{') {
        let (before, from) = rest.split_at(at);
        out.push_str(before);
        let (text, len) = match from {
            from if from.starts_with("{query}") => (query, "{query}".len()),
            from if from.starts_with("{document}") => (document, "{document}".len()),
            _ => ("{", 1),
        };
        out.push_str(text);
        rest = &from[len..];
    }
    out + rest
}

/// Turns scores into shares of one.
fn softmax(scores: &mut [f32]) {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    scores
        .iter_mut()
        .for_each(|score| *score = (*score - top).exp());
    let sum: f32 = scores.iter().sum();
    scores.iter_mut().for_each(|score| *score /= sum);
}

/// Scales `vector` to length one, as embeddings are compared.
pub fn normalize(vector: &mut [f32]) {
    let norm = vector
        .iter()
        .map(|v| (*v as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    if norm > 0.0 {
        let scale = (1.0 / norm) as f32;
        vector.iter_mut().for_each(|v| *v *= scale);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn templates_are_filled_once() {
        let template = "<q>{query}</q><d>{document}</d>{other}";
        assert_eq!(
            fill(template, "{document}", "a {query} b"),
            "<q>{document}</q><d>a {query} b</d>{other}"
        );
        assert_eq!(fill("no places", "q", "d"), "no places");
    }
}
