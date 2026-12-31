//! Clef's head, which answers all questions of a prompt together. The options
//! read the prompt, the questions read their options, each other and the
//! prompt, and then each option is compared with its question.

use super::{Asked, QuestionKind, add, biased, norm, normalize, rows};
use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::kernels::{self, Kernels};
use crate::model::Session;
use crate::model::config::Decision;
use crate::model::weights::{Linear, Norm, vector, whole};

/// The head of Clef.
pub struct JointHead {
    /// Width of what the head computes with, and the attention heads it is
    /// split between.
    pub(super) width: usize,
    heads: usize,
    pub(super) hidden_norm: Norm,
    option_summary_norm: Norm,
    field_norm: Norm,
    option_norm: Norm,
    /// From the model's width to the head's.
    pub(super) memory: Linear,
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

/// What Clef's head reads of a prompt, once the blocks have read it.
pub(super) struct States {
    /// Every token in the head's width.
    pub memory: Vec<f32>,
    /// The last token.
    pub global: Vec<f32>,
    /// The mean over each question, and over each option.
    pub questions: Vec<f32>,
    pub contexts: Vec<f32>,
    /// The mean of the output rows of the tokens of each option.
    pub lexical: Vec<f32>,
}

impl JointHead {
    pub(super) fn bind(file: &Gguf, d: usize, decision: &Decision) -> Result<JointHead> {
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
        let joint = (decision.routing..decision.routing + decision.blocks).map(|index| {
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
    pub(super) fn scores(
        &self,
        session: &Session,
        eps: f32,
        states: States,
        asked: &[Asked],
    ) -> Vec<f32> {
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

/// Scales a row to length one.
fn unit(row: &mut [f32]) {
    let sum: f64 = row.iter().map(|&v| (v as f64).powi(2)).sum();
    let scale = 1.0 / (sum.sqrt() as f32).max(1e-12);
    row.iter_mut().for_each(|value| *value *= scale);
}
