//! Where decision models, which score the options of questions instead of
//! writing text, have their scores.
//!
//! - Most answer with a label. The score of an option is the logit of its
//!   label after the prompt, as if the model went on to write it.
//! - vLLM's Decision 2 has a head that compares the last token of each option
//!   with the last one of the question, of which a prompt has one.
//! - Clef's head answers all questions of a prompt together. The options read
//!   the prompt, the questions read their options, each other and the prompt,
//!   and then each option is compared with its question.

#[cfg(test)]
mod tests;

use std::ops::Range;

use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::kernels::{self, Kernels};

use super::config::{Config, Decision, DecisionFamily};
use super::forward::read_row;
use super::media::{Prompt, Run};
use super::rwkv::layer_norm;
use super::weights::{Linear, Norm, vector, whole};
use super::{Input, Session};

/// What the answer to a question is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuestionKind {
    /// How likely yes is.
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

/// The head of a decision model.
pub enum DecisionHead {
    Each(Box<EachHead>),
    Joint(Box<JointHead>),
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

/// The head of Clef.
pub struct JointHead {
    /// Width of what the head computes with, and the attention heads it is
    /// split between.
    width: usize,
    heads: usize,
    hidden_norm: Norm,
    option_summary_norm: Norm,
    field_norm: Norm,
    option_norm: Norm,
    /// From the model's width to the head's.
    memory: Linear,
    question: Linear,
    option_question: Linear,
    global: Linear,
    option_context: Linear,
    option_lexical: Linear,
    /// How much the prior, the cosine and what the blocks add to it count.
    scales: Vec<f32>,
    /// A row for each kind of question.
    kinds: Vec<f32>,
    scorer: Linear,
    scorer_out: Linear,
    /// The options read the prompt in these.
    routing: Vec<RoutingBlock>,
    /// The questions read each other and the prompt in these.
    joint: Vec<JointBlock>,
}

/// A linear map for each part of attention.
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
}

/// A network without a gate, and the norm of its input.
struct Network {
    norm: Norm,
    up: Linear,
    down: Linear,
}

struct RoutingBlock {
    norm: Norm,
    memory_norm: Norm,
    cross: Attention,
    network: Network,
}

struct JointBlock {
    self_norm: Norm,
    own: Attention,
    norm: Norm,
    cross: Attention,
    network: Network,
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

impl Attention {
    /// Binds the attention called `name` of a block.
    fn bind(file: &Gguf, name: &str, width: usize) -> Result<Attention> {
        let part = |part: &str| biased(file, &format!("{name}_{part}"), width, width);
        Ok(Attention {
            q: part("q")?,
            k: part("k")?,
            v: part("v")?,
            o: part("o")?,
        })
    }
}

impl Network {
    fn bind(file: &Gguf, block: &str, width: usize, inner: usize) -> Result<Network> {
        Ok(Network {
            norm: norm(file, &format!("{block}.ffn_norm"), width)?,
            up: biased(file, &format!("{block}.ffn_up"), inner, width)?,
            down: biased(file, &format!("{block}.ffn_down"), width, inner)?,
        })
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

/// What Clef's head reads of a prompt, once the blocks have read it.
struct States {
    /// Every token in the head's width.
    memory: Vec<f32>,
    /// The last token.
    global: Vec<f32>,
    /// The mean over each question, and over each option.
    questions: Vec<f32>,
    contexts: Vec<f32>,
    /// The mean of the output rows of the tokens of each option.
    lexical: Vec<f32>,
}

impl JointHead {
    fn bind(file: &Gguf, d: usize, decision: &Decision) -> Result<JointHead> {
        let width = rows(file, "decision.proj_memory.weight")?;
        let inner = rows(file, "dec.blk.0.ffn_up.weight")?;
        if width % decision.heads != 0 {
            return Err(Error::format(format!(
                "a decision head of {width} with {} attention heads",
                decision.heads
            )));
        }
        let own = |name: &str| norm(file, &format!("decision.{name}"), width);
        let map = |name: &str| whole(file, &format!("decision.proj_{name}"), width, d);
        let block = |index: usize| format!("dec.blk.{index}");
        let cross = |name: &str| Attention::bind(file, &format!("{name}.cross_attn"), width);
        let routing = (0..decision.routing).map(|index| {
            let name = block(index);
            Ok(RoutingBlock {
                norm: norm(file, &format!("{name}.cross_attn_norm"), width)?,
                memory_norm: norm(file, &format!("{name}.cross_attn_norm_kv"), width)?,
                cross: cross(&name)?,
                network: Network::bind(file, &name, width, inner)?,
            })
        });
        let joint = (decision.routing..decision.routing + decision.joint).map(|index| {
            let name = block(index);
            Ok(JointBlock {
                self_norm: norm(file, &format!("{name}.attn_norm"), width)?,
                own: Attention::bind(file, &format!("{name}.attn"), width)?,
                norm: norm(file, &format!("{name}.cross_attn_norm"), width)?,
                cross: cross(&name)?,
                network: Network::bind(file, &name, width, inner)?,
            })
        });
        Ok(JointHead {
            width,
            heads: decision.heads,
            hidden_norm: norm(file, "decision.hidden_norm", d)?,
            option_summary_norm: own("option_summary_norm")?,
            field_norm: own("field_norm")?,
            option_norm: own("option_norm")?,
            memory: map("memory")?,
            question: map("question")?,
            option_question: map("option_question")?,
            global: map("global")?,
            option_context: map("option_context")?,
            option_lexical: map("option_lexical")?,
            scales: vector(file, "decision.scales", 3)?,
            kinds: vector(file, "token_types.weight", 3 * width)?,
            scorer: biased(file, "decision.scorer", width, 4 * width)?,
            scorer_out: biased(file, "decision.scorer_out", 1, width)?,
            routing: routing.collect::<Result<_>>()?,
            joint: joint.collect::<Result<_>>()?,
        })
    }

    /// What the rows of `queries` take from those of `memory`.
    fn attend(
        &self,
        session: &Session,
        attention: &Attention,
        queries: &[f32],
        memory: &[f32],
    ) -> Vec<f32> {
        let kernels: &Kernels = kernels::best();
        let (width, dim) = (self.width, self.width / self.heads);
        let scale = 1.0 / (dim as f32).sqrt();
        let q = session.apply(&attention.q, queries);
        let k = session.apply(&attention.k, memory);
        let v = session.apply(&attention.v, memory);
        let mut attended = vec![0.0; q.len()];
        let mut scores = vec![0.0; k.len() / width];
        for (q, out) in q.chunks_exact(width).zip(attended.chunks_exact_mut(width)) {
            for head in 0..self.heads {
                let part = head * dim..(head + 1) * dim;
                let (q, out) = (&q[part.clone()], &mut out[part.clone()]);
                for (score, key) in scores.iter_mut().zip(k.chunks_exact(width)) {
                    *score = kernels.dot(q, &key[part.clone()]) * scale;
                }
                kernels.softmax(&mut scores);
                for (&share, value) in scores.iter().zip(v.chunks_exact(width)) {
                    kernels.axpy(share, &value[part.clone()], out);
                }
            }
        }
        session.apply(&attention.o, &attended)
    }

    /// Adds what a network makes of `rows` to them.
    fn network(&self, session: &Session, eps: f32, network: &Network, rows: &mut [f32]) {
        let mut h = rows.to_vec();
        normalize(&mut h, &network.norm, eps);
        let mut inner = session.apply(&network.up, &h);
        kernels::best().gelu_exact(&mut inner);
        add(rows, &session.apply(&network.down, &inner));
    }

    /// The score of every option of the questions, in order.
    fn scores(&self, session: &Session, eps: f32, states: States, asked: &[Asked]) -> Vec<f32> {
        let kernels: &Kernels = kernels::best();
        let (width, d) = (self.width, self.memory.matrix.cols);
        let States {
            memory,
            global,
            mut questions,
            contexts,
            lexical,
        } = states;
        // The question each option belongs to, and the options of each.
        let mut owners = Vec::new();
        let mut of = Vec::with_capacity(asked.len());
        for (index, question) in asked.iter().enumerate() {
            let first = owners.len();
            owners.extend(std::iter::repeat_n(index, question.options.len()));
            of.push(first..owners.len());
        }

        // A row for each option, which reads the prompt.
        let mut options = session.apply(&self.option_context, &contexts);
        add(&mut options, &session.apply(&self.option_lexical, &lexical));
        let from_question = session.apply(&self.option_question, &questions);
        for (row, &owner) in options.chunks_exact_mut(width).zip(&owners) {
            add(row, &from_question[owner * width..][..width]);
        }
        for block in &self.routing {
            let (mut queries, mut memory) = (options.clone(), memory.clone());
            normalize(&mut queries, &block.norm, eps);
            normalize(&mut memory, &block.memory_norm, eps);
            let read = self.attend(session, &block.cross, &queries, &memory);
            add(&mut options, &read);
            self.network(session, eps, &block.network, &mut options);
        }

        // A row for each question: its text, its options by how near they
        // are, the end of the prompt and its kind.
        let mut fields = session.apply(&self.question, &questions);
        let global_field = session.apply(&self.global, &global);
        let scale = 1.0 / (width as f32).sqrt();
        for ((field, of), question) in fields.chunks_exact_mut(width).zip(&of).zip(asked) {
            let own = &options[of.start * width..of.end * width];
            let mut weights: Vec<f32> = own
                .chunks_exact(width)
                .map(|option| kernels.dot(option, field) * scale)
                .collect();
            kernels.softmax(&mut weights);
            let mut summary = vec![0.0; width];
            for (&weight, option) in weights.iter().zip(own.chunks_exact(width)) {
                kernels.axpy(weight, option, &mut summary);
            }
            normalize(&mut summary, &self.option_summary_norm, eps);
            add(field, &summary);
            add(field, &global_field);
            let kind = match question.kind {
                QuestionKind::Noul => 0,
                QuestionKind::Choice => 1,
                QuestionKind::Score => 2,
            };
            add(field, &self.kinds[kind * width..][..width]);
        }
        for block in &self.joint {
            let mut queries = fields.clone();
            normalize(&mut queries, &block.self_norm, eps);
            let read = self.attend(session, &block.own, &queries, &queries);
            add(&mut fields, &read);
            let mut queries = fields.clone();
            normalize(&mut queries, &block.norm, eps);
            let read = self.attend(session, &block.cross, &queries, &memory);
            add(&mut fields, &read);
            self.network(session, eps, &block.network, &mut fields);
        }
        normalize(&mut fields, &self.field_norm, eps);

        // The prior: the words of an option against its question and the end
        // of the prompt.
        for question in questions.chunks_exact_mut(d) {
            add(question, &global);
            unit(question);
        }
        let mut lexical = lexical;
        lexical.chunks_exact_mut(d).for_each(unit);
        // And each option against its question.
        normalize(&mut options, &self.option_norm, eps);
        let mut features = Vec::with_capacity(owners.len() * 4 * width);
        for (option, &owner) in options.chunks_exact(width).zip(&owners) {
            let field = &fields[owner * width..][..width];
            let pairs = || field.iter().zip(option);
            features.extend_from_slice(field);
            features.extend_from_slice(option);
            features.extend(pairs().map(|(a, b)| a * b));
            features.extend(pairs().map(|(a, b)| (a - b).abs()));
        }
        let mut mixed = session.apply(&self.scorer, &features);
        kernels.gelu_exact(&mut mixed);
        let residuals = session.apply(&self.scorer_out, &mixed);
        options.chunks_exact_mut(width).for_each(unit);
        fields.chunks_exact_mut(width).for_each(unit);
        (0..owners.len())
            .map(|index| {
                let owner = owners[index];
                let row = |rows: &[f32], row: usize, len: usize| {
                    rows[row * len..(row + 1) * len].to_vec()
                };
                let prior = kernels.dot(&row(&lexical, index, d), &row(&questions, owner, d));
                let near = kernels.dot(&row(&options, index, width), &row(&fields, owner, width));
                let joint = near * self.scales[1] + residuals[index];
                prior * self.scales[0] + joint * self.scales[2]
            })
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

/// Scales a row to length one.
fn unit(row: &mut [f32]) {
    let sum: f64 = row.iter().map(|&v| (v as f64).powi(2)).sum();
    let scale = 1.0 / (sum.sqrt() as f32).max(1e-12);
    row.iter_mut().for_each(|value| *value *= scale);
}

/// Tokens that are read before they are put in the head's width, so that no
/// more than these are kept in the model's.
const CHUNK: usize = 256;

impl Session {
    /// The scores of the labels of every prompt: how likely the model is to
    /// write each of them after it. What all of them begin with is read once.
    pub(crate) fn decide_by_labels(&mut self, prompts: &[Labeled]) -> Result<Vec<Vec<f32>>> {
        let Some((first, others)) = prompts.split_first() else {
            return Ok(Vec::new());
        };
        // At least the last token is left to read of each.
        let mut shared = match others {
            [] => 0,
            _ => first.prompt.len().saturating_sub(1),
        };
        for other in others {
            let both = first.prompt.tokens().iter().zip(other.prompt.tokens());
            let same = both.take_while(|(a, b)| a == b).count();
            shared = shared.min(same).min(other.prompt.len().saturating_sub(1));
        }
        let shared = first.prompt.floor(shared);
        let scores = prompts.iter().map(|own| {
            let state = self.read_to_end(&own.prompt, shared)?;
            let tokens = own.labels.iter().flatten();
            let tokens: Vec<Range<u32>> = tokens.map(|&token| token..token + 1).collect();
            let logits = self.logits_among(&state, &tokens)?;
            let mut rest = &logits[..];
            let scores = own.labels.iter().map(|label| {
                let (own, others) = rest.split_at(label.len());
                rest = others;
                own.iter().copied().fold(f32::NEG_INFINITY, f32::max)
            });
            Ok(scores.collect())
        });
        scores.collect()
    }

    /// The scores of every option of the questions in `prompt`, in order.
    /// Only for models that have a head for it. The questions and their
    /// options are text.
    pub(crate) fn decide(&mut self, prompt: &Prompt, asked: &[Asked]) -> Result<Vec<f32>> {
        let model = std::sync::Arc::clone(self.model());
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
                if !prompt.media().is_empty() {
                    return Err(Error::unsupported("media in this model's decisions"));
                }
                self.decide_each(head, decision.eps, prompt.tokens(), question)
            }
            DecisionHead::Joint(head) => self.decide_joint(head, decision.eps, prompt, asked),
        }
    }

    /// Scores the options of one question. What the prompt shares with the
    /// one before it is not read again.
    fn decide_each(
        &mut self,
        head: &EachHead,
        eps: f32,
        tokens: &[u32],
        question: &Asked,
    ) -> Result<Vec<f32>> {
        let d = self.model().config().n_embd;
        let ends = question.options.iter().map(|option| option.end - 1);
        let rows: Vec<usize> = ends.chain([question.text.end - 1]).collect();
        let first = rows.iter().copied().min().unwrap_or(0);
        let held = self.tokens().iter().zip(tokens);
        let shared = held.take_while(|(have, want)| have == want).count();
        let shared = shared.min(first);
        self.truncate(shared);
        let mut seen = vec![0.0; rows.len() * d];
        self.eval_hidden(Input::Tokens(&tokens[shared..]), |index, hidden| {
            for (place, &row) in rows.iter().enumerate() {
                if row == shared + index {
                    seen[place * d..][..d].copy_from_slice(hidden);
                }
            }
        })?;
        let query = seen.split_off(question.options.len() * d);
        Ok(head.scores(self, eps, seen, query))
    }

    /// Scores the options of all questions of a prompt together.
    fn decide_joint(
        &mut self,
        head: &JointHead,
        eps: f32,
        prompt: &Prompt,
        asked: &[Asked],
    ) -> Result<Vec<f32>> {
        let model = std::sync::Arc::clone(self.model());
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
