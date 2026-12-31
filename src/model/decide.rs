//! Where decision models, which score the options of questions instead of
//! writing text, have their scores.
//!
//! - Most answer with a label. The score of an option is the logit of its
//!   label after the prompt, as if the model went on to write it.
//! - vLLM's Decision 2 has a head that compares the last token of each option
//!   with the last one of the question, of which a prompt has one.
//! - Clef's head answers all questions of a prompt together (`joint.rs`).
//! - Kev, Laya and D1 Omni on LFM2 score every option at a token of its own
//!   (`marked.rs`).
//! - MiniCPM-OCR-Jev has a score for each of two classes at the end of the
//!   prompt.

mod joint;
mod marked;
#[cfg(test)]
mod tests;

use std::ops::Range;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::kernels;

use super::config::{Config, Decision, DecisionFamily};
use super::forward::{Sight, read_row};
use super::media::{Prompt, Run};
use super::rwkv::layer_norm;
use super::weights::{Linear, Norm, vector, whole};
use super::{Input, Session};
use joint::{JointHead, States};
use marked::{MarkedHead, PointerHead};

/// What the answer to a question is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QuestionKind {
    /// How likely yes is.
    #[default]
    Noul,
    /// One of several options.
    Choice,
    /// A level of several.
    Score,
}

/// A question in a prompt: the tokens of its text, and of each option.
#[derive(Clone, Debug)]
pub struct Asked {
    pub kind: QuestionKind,
    pub text: Range<usize>,
    pub options: Vec<Range<usize>>,
}

/// A prompt that is answered with one of several labels.
#[derive(Clone, Debug)]
pub struct Labeled {
    pub prompt: Prompt,
    /// The tokens that say each of them. The likeliest one counts.
    pub labels: Vec<Vec<u32>>,
}

/// A prompt with several questions, which a model that attends both ways reads
/// together. The questions do not see each other.
#[derive(Clone, Debug)]
pub struct Packed {
    pub prompt: Prompt,
    /// The places at the start that all questions see. These see everything.
    pub shared: usize,
    /// Where each question ends.
    pub ends: Vec<usize>,
    /// The places that are answered, and the tokens that say each of the
    /// answers there. The likeliest one counts.
    pub places: Vec<(usize, Arc<[Vec<u32>]>)>,
}

/// A prompt with one question, whose options are scored at a token of their
/// own each.
#[derive(Clone, Debug)]
pub struct Marked {
    pub prompt: Prompt,
    pub kind: QuestionKind,
    /// Where these tokens are.
    pub marks: Vec<usize>,
}

/// The head of a decision model.
pub enum DecisionHead {
    /// vLLM's Decision 2.
    Each(Box<EachHead>),
    /// Clef.
    Joint(Box<JointHead>),
    /// Kev.
    Pointer(Box<PointerHead>),
    /// Laya, and D1 Omni on LFM2.
    Marked(Box<MarkedHead>),
    /// MiniCPM-OCR-Jev, whose head is a row for each class.
    Classes(Box<Linear>),
}

/// The head of vLLM's Decision 2.
pub struct EachHead {
    option_norm: Norm,
    query_norm: Norm,
    key: Linear,
    query: Linear,
    option_mlp: Linear,
    query_mlp: Linear,
    scorer_out: Linear,
}

/// A norm that has both its parts.
fn norm(file: &Gguf, name: &str, len: usize) -> Result<Norm> {
    Ok(Norm {
        gain: vector(file, &format!("{name}.weight"), len)?,
        bias: vector(file, &format!("{name}.bias"), len)?,
    })
}

/// A linear map that has a bias.
fn biased(file: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Linear> {
    let linear = whole(file, name, rows, cols)?;
    match linear.bias {
        Some(_) => Ok(linear),
        None => Err(Error::format(format!("missing tensor: {name}.bias"))),
    }
}

/// Rows of a tensor, which say how wide something is.
fn rows(file: &Gguf, name: &str) -> Result<usize> {
    let tensor = file.tensor(name);
    let tensor = tensor.ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
    match tensor.rows() {
        rows if rows > 0 && rows <= 1 << 20 => Ok(rows),
        rows => Err(Error::format(format!("tensor {name} has {rows} rows"))),
    }
}

impl DecisionHead {
    /// Binds the head of a model with these settings, if it has one.
    pub(super) fn bind(
        file: &Gguf,
        config: &Config,
        decision: &Decision,
    ) -> Result<Option<DecisionHead>> {
        let d = config.n_embd;
        Ok(match decision.family {
            DecisionFamily::Decision2 => {
                Some(DecisionHead::Each(Box::new(EachHead::bind(file, d)?)))
            }
            DecisionFamily::Clef => {
                let head = JointHead::bind(file, d, decision)?;
                Some(DecisionHead::Joint(Box::new(head)))
            }
            DecisionFamily::Kev => {
                let head = PointerHead::bind(file, d)?;
                Some(DecisionHead::Pointer(Box::new(head)))
            }
            DecisionFamily::MiniCpmOcrJev => {
                let classes = whole(file, "cls.output", 2, d)?;
                Some(DecisionHead::Classes(Box::new(classes)))
            }
            family if family.adds_blocks() => {
                let head = MarkedHead::bind(file, config, decision)?;
                Some(DecisionHead::Marked(Box::new(head)))
            }
            _ => None,
        })
    }
}

impl EachHead {
    fn bind(file: &Gguf, d: usize) -> Result<EachHead> {
        let width = rows(file, "decision.key.weight")?;
        let map = |name: &str| whole(file, &format!("decision.{name}"), width, d);
        Ok(EachHead {
            option_norm: norm(file, "decision.option_norm", d)?,
            query_norm: norm(file, "decision.query_norm", d)?,
            key: map("key")?,
            query: map("query")?,
            option_mlp: biased(file, "decision.option_mlp", width, d)?,
            query_mlp: map("query_mlp")?,
            scorer_out: whole(file, "decision.scorer_out", 1, width)?,
        })
    }

    /// The score of every row of `options`, which are what came out at the
    /// ends of them, against the row of the question.
    fn scores(
        &self,
        session: &Session,
        eps: f32,
        mut options: Vec<f32>,
        mut query: Vec<f32>,
    ) -> Vec<f32> {
        normalize(&mut options, &self.option_norm, eps);
        normalize(&mut query, &self.query_norm, eps);
        let width = self.key.rows;
        let kernels = kernels::best();
        let keys = session.apply(&self.key, &options);
        let asked = session.apply(&self.query, &query);
        let mut mixed = session.apply(&self.option_mlp, &options);
        let shared = session.apply(&self.query_mlp, &query);
        for row in mixed.chunks_exact_mut(width) {
            add(row, &shared);
            kernels.gelu_exact(row);
        }
        let residuals = session.apply(&self.scorer_out, &mixed);
        let scale = 1.0 / (width as f32).sqrt();
        let pairs = keys.chunks_exact(width).zip(residuals);
        pairs
            .map(|(key, residual)| kernels.dot(key, &asked) * scale + residual)
            .collect()
    }
}

/// Normalizes every row of `rows`.
fn normalize(rows: &mut [f32], norm: &Norm, eps: f32) {
    for row in rows.chunks_exact_mut(norm.gain.len()) {
        layer_norm(row, &norm.gain, &norm.bias, eps);
    }
}

fn add(to: &mut [f32], from: &[f32]) {
    for (to, from) in to.iter_mut().zip(from) {
        *to += from;
    }
}

/// Tokens that are read before they are put in the width of Clef's head, so
/// that no more than these are kept in the model's.
const CHUNK: usize = 256;

/// How many places all of these prompts begin with, if there are several. At
/// least the last one of each is left to read.
fn shared_start<'a>(mut prompts: impl Iterator<Item = &'a Prompt>) -> usize {
    let Some(first) = prompts.next() else {
        return 0;
    };
    let mut shared = None;
    for other in prompts {
        let both = first.tokens().iter().zip(other.tokens());
        let same = both.take_while(|(a, b)| a == b).count();
        let most = shared.unwrap_or(first.len().saturating_sub(1));
        shared = Some(most.min(same).min(other.len().saturating_sub(1)));
    }
    first.floor(shared.unwrap_or(0))
}

impl Session {
    /// The scores of the labels of every prompt: how likely the model is to
    /// write each of them after it. What all of them begin with is read once.
    pub(crate) fn decide_by_labels(&mut self, prompts: &[Labeled]) -> Result<Vec<Vec<f32>>> {
        if !self.model().config().causal {
            // Nothing of such a prompt can be read before the rest of it.
            let mut state = vec![0.0; self.model().config().n_embd];
            let scores = prompts.iter().map(|own| {
                let last = own.prompt.len().saturating_sub(1);
                self.read_whole(&own.prompt, Sight::All, |place, hidden| {
                    if place == last {
                        state.copy_from_slice(hidden);
                    }
                })?;
                self.label_scores(&state, &own.labels)
            });
            return scores.collect();
        }
        let shared = shared_start(prompts.iter().map(|own| &own.prompt));
        let scores = prompts.iter().map(|own| {
            let state = self.read_to_end(&own.prompt, shared)?;
            self.label_scores(&state, &own.labels)
        });
        scores.collect()
    }

    /// The scores of the answers at every place of a prompt that is answered.
    pub(crate) fn decide_packed(&mut self, packed: &Packed) -> Result<Vec<Vec<f32>>> {
        let (len, ends) = (packed.prompt.len(), &packed.ends);
        let mut before = packed.shared;
        let ordered = ends
            .iter()
            .all(|&end| std::mem::replace(&mut before, end) < end);
        let known = packed.places.iter().all(|(place, _)| *place < len);
        if self.model().config().causal || !ordered || ends.last() != Some(&len) || !known {
            return Err(Error::invalid("a prompt that is no set of questions"));
        }
        let d = self.model().config().n_embd;
        let mut states = vec![0.0; packed.places.len() * d];
        let sight = Sight::Groups(packed.shared, ends);
        self.read_whole(&packed.prompt, sight, |at, hidden| {
            for ((place, _), state) in packed.places.iter().zip(states.chunks_exact_mut(d)) {
                if *place == at {
                    state.copy_from_slice(hidden);
                }
            }
        })?;
        let scores = packed.places.iter().zip(states.chunks_exact(d));
        scores
            .map(|((_, labels), state)| self.label_scores(state, labels))
            .collect()
    }

    /// How likely the model is to write each of `labels` where it had the
    /// final hidden state `state`: the logit of the likeliest of its tokens.
    fn label_scores(&self, state: &[f32], labels: &[Vec<u32>]) -> Result<Vec<f32>> {
        let tokens = labels.iter().flatten();
        let tokens: Vec<Range<u32>> = tokens.map(|&token| token..token + 1).collect();
        let logits = self.logits_among(state, &tokens)?;
        let mut rest = &logits[..];
        let scores = labels.iter().map(|label| {
            let (own, others) = rest.split_at(label.len());
            rest = others;
            own.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        });
        Ok(scores.collect())
    }

    /// The scores of every option of the questions in `prompt`, in order.
    /// Only for models that have a head for it. The questions and their
    /// options are text.
    pub(crate) fn decide(&mut self, prompt: &Prompt, asked: &[Asked]) -> Result<Vec<f32>> {
        let model = Arc::clone(self.model());
        let decision = model.config().decision;
        let (Some(head), Some(decision)) = (&model.weights().extras.decision, decision) else {
            return Err(Error::invalid("this model has no head for decisions"));
        };
        let spans = || {
            let options = asked.iter().flat_map(|question| &question.options);
            asked.iter().map(|question| &question.text).chain(options)
        };
        if spans().any(|span| span.is_empty() || span.end > prompt.len()) {
            return Err(Error::invalid(
                "the instructions and the options of a question must not be empty",
            ));
        }
        let mut media = prompt.media().iter();
        if media.any(|own| spans().any(|span| span.start < own.end() && own.start < span.end)) {
            return Err(Error::invalid("a question or an option with media in it"));
        }
        if prompt.len() > self.n_ctx() {
            return Err(Error::ContextFull {
                n_ctx: self.n_ctx(),
                needed: prompt.len(),
            });
        }
        if asked.is_empty() || asked.iter().any(|question| question.options.is_empty()) {
            return Err(Error::invalid("a question needs options"));
        }
        match head {
            DecisionHead::Each(head) => {
                let [question] = asked else {
                    return Err(Error::invalid("this model answers one question at a time"));
                };
                let ends = question.options.iter().map(|option| option.end - 1);
                let places: Vec<usize> = ends.chain([question.text.end - 1]).collect();
                let mut options = self.read_places(prompt, 0, &places)?;
                let d = model.config().n_embd;
                let query = options.split_off(question.options.len() * d);
                Ok(head.scores(self, decision.eps, options, query))
            }
            DecisionHead::Joint(head) => self.decide_joint(head, decision.eps, prompt, asked),
            _ => Err(Error::invalid(
                "this model does not read the texts of the options",
            )),
        }
    }

    /// The scores of the options of every prompt, at their marks.
    pub(crate) fn decide_marked(&mut self, prompts: &[Marked]) -> Result<Vec<Vec<f32>>> {
        let model = Arc::clone(self.model());
        let decision = model.config().decision;
        let (Some(head), Some(decision)) = (&model.weights().extras.decision, decision) else {
            return Err(Error::invalid("this model has no head for decisions"));
        };
        let unknown = |own: &Marked| own.marks.iter().any(|&mark| mark >= own.prompt.len());
        if prompts
            .iter()
            .any(|own| own.marks.is_empty() || unknown(own))
        {
            return Err(Error::invalid("a question needs options"));
        }
        let (d, causal) = (model.config().n_embd, model.config().causal);
        match head {
            DecisionHead::Pointer(head) if causal => {
                let shared = shared_start(prompts.iter().map(|own| &own.prompt));
                let scores = prompts.iter().map(|own| {
                    let last = own.prompt.len() - 1;
                    let places: Vec<usize> = own.marks.iter().copied().chain([last]).collect();
                    let mut options = self.read_places(&own.prompt, shared, &places)?;
                    let question = options.split_off(own.marks.len() * d);
                    Ok(head.scores(self, &options, &question))
                });
                scores.collect()
            }
            DecisionHead::Marked(head) if !causal => {
                let scores = prompts.iter().map(|own| {
                    // Images and sounds come first. They do not see the text,
                    // and the head does not see them.
                    let media = own.prompt.media();
                    let first = media.last().map_or(0, |placed| placed.end());
                    let given: usize = media.iter().map(|placed| placed.media.len()).sum();
                    if given != first || own.marks.iter().any(|&mark| mark < first) {
                        return Err(Error::invalid("a question before the end of the media"));
                    }
                    let mut rows = Vec::with_capacity((own.prompt.len() - first) * d);
                    self.read_whole(&own.prompt, Sight::First(first), |place, hidden| {
                        if place >= first {
                            rows.extend_from_slice(hidden);
                        }
                    })?;
                    Ok(head.scores(self, decision.eps, own, first, rows))
                });
                scores.collect()
            }
            _ => Err(Error::invalid(
                "this model does not score options at tokens of their own",
            )),
        }
    }

    /// The scores of the classes that what a prompt says can belong to.
    pub(crate) fn decide_class(&mut self, prompt: &Prompt) -> Result<Vec<f32>> {
        let model = Arc::clone(self.model());
        let Some(DecisionHead::Classes(classes)) = &model.weights().extras.decision else {
            return Err(Error::invalid("this model knows no classes"));
        };
        let state = self.read_to_end(prompt, 0)?;
        Ok(self.apply(classes, &state))
    }

    /// The final hidden states at these `places` of a prompt of text, row
    /// after row. What it shares with the context is not read again. Where a
    /// request has several prompts, `shared` is how many places all of them
    /// begin with.
    fn read_places(
        &mut self,
        prompt: &Prompt,
        shared: usize,
        places: &[usize],
    ) -> Result<Vec<f32>> {
        if !prompt.media().is_empty() {
            return Err(Error::unsupported("media in this model's decisions"));
        }
        let d = self.model().config().n_embd;
        let first = places.iter().copied().min().unwrap_or(0);
        let from = self.read_start(prompt, shared.min(first), first)?;
        let mut rows = vec![0.0; places.len() * d];
        let rest = Input::Tokens(&prompt.tokens()[from..]);
        self.eval_hidden(rest, |index, hidden| {
            for (row, &place) in rows.chunks_exact_mut(d).zip(places) {
                if place == from + index {
                    row.copy_from_slice(hidden);
                }
            }
        })?;
        Ok(rows)
    }

    /// Scores the options of all questions of a prompt together.
    fn decide_joint(
        &mut self,
        head: &JointHead,
        eps: f32,
        prompt: &Prompt,
        asked: &[Asked],
    ) -> Result<Vec<f32>> {
        let model = Arc::clone(self.model());
        let d = model.config().n_embd;
        let kernels = kernels::best();
        let options: Vec<&Range<usize>> = asked.iter().flat_map(|asked| &asked.options).collect();
        let mut states = States {
            memory: Vec::with_capacity(prompt.len() * head.width),
            global: Vec::new(),
            questions: vec![0.0; asked.len() * d],
            contexts: vec![0.0; options.len() * d],
            lexical: vec![0.0; options.len() * d],
        };
        // Adds a row to the mean over a span, if it is one of the span's.
        let mean = |span: &Range<usize>, sum: &mut [f32], at: usize, row: &[f32]| {
            if span.contains(&at) {
                kernels.axpy(1.0 / span.len() as f32, row, sum);
            }
        };
        let map = model.gguf().mapping();
        let output = &model.weights().output.matrix;
        let mut word = vec![0.0; d];
        for (span, sum) in options.iter().zip(states.lexical.chunks_exact_mut(d)) {
            for at in (*span).clone() {
                // Out of range tokens are found when they are read below.
                let token = (prompt.tokens()[at] as usize).min(output.rows - 1);
                read_row(map, output, token, &mut word);
                mean(span, sum, at, &word);
            }
        }
        self.clear();
        let mut read = 0;
        for run in prompt.runs(CHUNK) {
            let mut rows = Vec::with_capacity(run.places() * d);
            let each = |_: usize, hidden: &[f32]| rows.extend_from_slice(hidden);
            match run {
                Run::Tokens(tokens) => self.eval_hidden(Input::Tokens(tokens), each)?,
                Run::Media(media) => self.eval_media_hidden(media, each)?,
            }
            normalize(&mut rows, &head.hidden_norm, eps);
            for (index, row) in rows.chunks_exact(d).enumerate() {
                let at = read + index;
                let sums = states.questions.chunks_exact_mut(d);
                for (question, sum) in asked.iter().zip(sums) {
                    mean(&question.text, sum, at, row);
                }
                for (span, sum) in options.iter().zip(states.contexts.chunks_exact_mut(d)) {
                    mean(span, sum, at, row);
                }
            }
            read += rows.len() / d;
            states.memory.extend(self.apply(&head.memory, &rows));
            states.global = rows.split_off(rows.len() - d);
        }
        // Nothing of the prompt is needed for the next one.
        self.clear();
        Ok(head.scores(self, eps, states, asked))
    }
}
