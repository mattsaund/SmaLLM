//! Embedding and reranking: one vector, or a score, for a whole text.
//!
//! Two kinds of model do this. Encoders (`encoder.rs`) read their input at
//! once, every token seeing every other. Decoders made for it, such as
//! Qwen3-Embedding, read it like a prompt, and what they compute for its
//! tokens is pooled instead of turned into logits.

use std::ops::Range;
use std::sync::Arc;

use super::encoder::{Encoder, Runner};
use super::rwkv::layer_norm;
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
            false => Runs::Decoder(Some(Box::new(session(&model, config, 1)?))),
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

    /// What [`embed`](Self::embed) gives for each of several inputs. An encoder on a
    /// graphics card reads many of them at once, which takes little longer there than
    /// one.
    pub fn embed_all(&mut self, inputs: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        if let Runs::Encoder(runner) = &mut self.runs {
            let inputs: Vec<Input<'_>> =
                inputs.iter().map(|tokens| Input::Tokens(tokens)).collect();
            return runner.embed(&self.model, &self.scales, &inputs, self.pooling);
        }
        inputs.iter().map(|tokens| self.embed(tokens)).collect()
    }

    /// What [`embed`](Self::embed) gives for rows that take the place of token
    /// embeddings, too.
    pub fn embed_input(&mut self, input: Input<'_>) -> Result<Vec<f32>> {
        let config = self.model.config();
        let count = input.positions(config.n_embd)?;
        if count == 0 {
            return Err(Error::invalid("the input is empty"));
        }
        let session = match &mut self.runs {
            Runs::Encoder(runner) => {
                let mut made = runner.embed(&self.model, &self.scales, &[input], self.pooling)?;
                return Ok(made.pop().expect("one for each input"));
            }
            Runs::Decoder(session) => session,
        };
        let fits = |session: &Box<Session>| config.causal || count <= session.batch();
        if !session.as_ref().is_some_and(fits) {
            // Such a model reads its whole input in one batch, so there must
            // be room for that. What the last session has on a card goes first.
            *session = None;
            let larger = session_for_batch(&self.model, &self.config, count)?;
            *session = Some(Box::new(larger));
        }
        let session = session.as_mut().expect("there is one by now");
        session.clear();
        let tokens = match input {
            Input::Tokens(tokens) => tokens,
            Input::Embeddings(_) => &[],
        };
        session.adapt(self.model.adapters().over(tokens, &self.scales));
        let (pooling, last) = (self.pooling, count - 1);
        let averaged = self.model.weights().head.prediction.is_some();
        let mut pooled = vec![0.0f32; config.n_embd];
        session.eval_hidden(input, |index, hidden| {
            let chosen = match pooling {
                Pooling::Mean => true,
                Pooling::Rank if averaged => true,
                Pooling::Cls => index == 0,
                Pooling::Last | Pooling::Rank => index == last,
                Pooling::Each => {
                    pooled.truncate(index * hidden.len());
                    pooled.extend_from_slice(hidden);
                    false
                }
            };
            if chosen {
                for (sum, value) in pooled.iter_mut().zip(hidden) {
                    *sum += value;
                }
            }
        })?;
        if pooling == Pooling::Mean || pooling == Pooling::Rank && averaged {
            let share = 1.0 / count as f32;
            pooled.iter_mut().for_each(|value| *value *= share);
        }
        let head = &self.model.weights().head;
        if pooling == Pooling::Rank {
            if let Some((linear, norm)) = &head.prediction {
                pooled = session.apply(linear, &pooled);
                kernels::best().gelu_exact(&mut pooled);
                layer_norm(&mut pooled, &norm.gain, &norm.bias, config.norm_eps);
            }
            if let Some(classifier) = &head.classifier {
                let mut scores = session.apply(classifier, &pooled);
                // Qwen3's reranker answers yes or no, and its score is how
                // sure it is of yes.
                if scores.len() > 1 {
                    softmax(&mut scores);
                }
                return Ok(scores);
            }
        }
        for linear in &head.dense {
            pooled = session.apply(linear, &pooled);
        }
        Ok(pooled)
    }
}

/// A session for embedding inputs up to the length the model was trained
/// for. One that reads its input at once starts with room for `batch`
/// tokens.
fn session(model: &Arc<Model>, config: &SessionConfig, batch: usize) -> Result<Session> {
    match model.config().causal {
        true => {
            let config = SessionConfig {
                n_ctx: model.config().n_ctx_train,
                ..config.clone()
            };
            Session::unchecked(Arc::clone(model), config)
        }
        false => session_for_batch(model, config, batch),
    }
}

/// A session for a model that reads its input at once, with room for at
/// least `batch` tokens, on the threads and devices of `config`.
fn session_for_batch(model: &Arc<Model>, config: &SessionConfig, batch: usize) -> Result<Session> {
    /// Tokens there is room for at first.
    const FIRST: usize = 512;
    let n_ctx = model.config().n_ctx_train;
    let config = SessionConfig {
        n_ctx,
        batch: batch.next_power_of_two().clamp(FIRST.min(n_ctx), n_ctx),
        cache: CacheType::F16,
        ..config.clone()
    };
    if !matches!(config.device, DeviceChoice::Cpu) {
        let session = Session::unchecked(Arc::clone(model), config.clone())?;
        if !session.places().is_empty() {
            return Ok(session);
        }
    }
    // The CPU's cache keeps what it computes exactly: nothing of it outlives the
    // input.
    let config = SessionConfig {
        device: DeviceChoice::Cpu,
        cache: CacheType::F32,
        ..config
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
