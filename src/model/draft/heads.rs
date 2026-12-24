//! How the rows that DFlash computes for a block become tokens.
//!
//! Each mask of a block scores the tokens for its own place, and knows nothing
//! of what the others settle on. "of course" and "no problem" may both follow
//! a text, and "of problem" does not. So the later kinds go through the places
//! in turn, and weigh the tokens of each by the one that was chosen before:
//!
//! ```text
//! DFlash 2    the best tokens of a place get a score for how they follow it,
//!             after[token] . (before[the last one] * gate), with a gate made of
//!             the hidden state of the place
//!
//! DSpark      all tokens of a place get one, after[token] . before[the last
//!             one]. It also says how likely its guess is right
//!
//! LiLiCorr    a small transformer reads the best tokens of all places at once.
//!             It makes two rows of each, what should stand before it and what
//!             after. A token is worth before[token] . after[the last one]
//! ```

use super::super::config::{Chain, Config, Head, Lattice, Selector};
use super::super::forward::{read_row, rms_norm_in_place};
use super::super::rwkv::layer_norm;
use super::super::weights::{Linear, Matrix, matrix, vector, whole};
use super::{Drafter, Pick, Place, choose, highest};
use crate::error::{Error, Result};
use crate::gguf::Gguf;

/// The weights of a [`Head`].
pub(super) enum HeadWeights {
    Alone,
    Selector(SelectorWeights),
    Chain(ChainWeights),
    Lattice(Box<LatticeWeights>),
}

/// What DFlash 2 knows of which token follows which.
pub(super) struct SelectorWeights {
    sizes: Selector,
    /// Makes of a normalized hidden state how much each number of the rows
    /// below counts in its place.
    gate: Linear,
    /// A row for each token, as the one before and as the one after.
    before: Matrix,
    after: Matrix,
}

/// What DSpark knows of it.
pub(super) struct ChainWeights {
    /// A row for each token, as the one before.
    before: Matrix,
    /// Scores the tokens by such a row.
    after: Linear,
    /// Makes of a normalized hidden state and such a row how sure the guess is.
    sure: Option<Linear>,
}

/// LiLiCorr's transformer.
pub(super) struct LatticeWeights {
    sizes: Lattice,
    /// Makes rows of its own width of the embeddings of tokens. `None` where
    /// they are as wide.
    tokens: Option<Linear>,
    /// The same of the hidden states of the places, and of what the target
    /// made of the text.
    places: Linear,
    text: Linear,
    /// The same of what is known of a token in its place ([`FACTS`]): a norm,
    /// with gains and a bias, and a network.
    fact_norm: [Vec<f32>; 2],
    fact_up: Linear,
    fact_down: Linear,
    /// A row for each place, and one for each rank of a token in its place.
    place_rows: Vec<f32>,
    rank_rows: Vec<f32>,
    /// For each head and pair of tokens what is added to their score.
    bias: Vec<f32>,
    layers: Vec<LatticeLayer>,
    /// The gains of norms of what comes out, and of the row of the text.
    norm: Vec<f32>,
    text_norm: Vec<f32>,
    /// Joins the two and their product, and makes the rows of a token of it.
    join: Linear,
    before: Linear,
    after: Linear,
    /// What should follow the text.
    text_after: Linear,
}

struct LatticeLayer {
    attn_norm: Vec<f32>,
    /// Queries, keys and values side by side.
    qkv: Linear,
    out: Linear,
    ffn_norm: Vec<f32>,
    up: Linear,
    down: Linear,
}

/// What LiLiCorr is told of a token in its place: its log-probability, its
/// probability, how far the first is below that of the best token, its rank,
/// from 0 to 1, and whether it is the best.
const FACTS: usize = 5;

impl HeadWeights {
    /// Those of a model with `blocks` blocks, whose output matrix scores
    /// `scored` tokens. A block of guesses has `size` tokens.
    pub fn bind(
        file: &Gguf,
        config: &Config,
        head: Head,
        size: usize,
        scored: usize,
    ) -> Result<HeadWeights> {
        let (d, n_vocab) = (config.n_embd, config.n_vocab);
        Ok(match head {
            Head::Alone => HeadWeights::Alone,
            Head::Selector(sizes) => {
                let of = |name: &str| matrix(file, name, n_vocab, sizes.rank);
                HeadWeights::Selector(SelectorWeights {
                    sizes,
                    gate: whole(file, "selector_hidden", sizes.rank, d)?,
                    before: of("selector_predecessor.weight")?,
                    after: of("selector_successor.weight")?,
                })
            }
            Head::Chain(Chain { rank, tells, .. }) => HeadWeights::Chain(ChainWeights {
                before: matrix(file, "markov_w1.weight", n_vocab, rank)?,
                after: whole(file, "markov_w2", scored, rank)?,
                sure: match tells {
                    true => Some(whole(file, "conf_proj", 1, d + rank)?),
                    false => None,
                },
            }),
            Head::Lattice(sizes) => {
                if sizes.choices > scored {
                    return Err(Error::format(
                        "LiLiCorr: it reads more tokens than there are",
                    ));
                }
                let lattice = LatticeWeights::bind(file, config, sizes, size - 1)?;
                HeadWeights::Lattice(Box::new(lattice))
            }
        })
    }
}

impl LatticeWeights {
    fn bind(file: &Gguf, config: &Config, sizes: Lattice, places: usize) -> Result<LatticeWeights> {
        let (d, blocks) = (config.n_embd, config.n_layer);
        let Lattice {
            width,
            choices,
            heads,
            network,
            factors,
            ..
        } = sizes;
        let own = |name: &str, rows: usize, cols: usize| {
            whole(file, &format!("lilicorr.{name}"), rows, cols)
        };
        let numbers = |name: &str, len: usize| vector(file, &format!("lilicorr.{name}"), len);
        let nodes = places * choices;
        // Its layers count on from the blocks, and the network of the facts
        // from there.
        let facts = format!("blk.{}", blocks + sizes.layers);
        let layer = |index: usize| -> Result<LatticeLayer> {
            let name = |part: &str| format!("blk.{}.{part}", blocks + index);
            Ok(LatticeLayer {
                attn_norm: vector(file, &name("attn_norm.weight"), width)?,
                qkv: own(&format!("layers.{index}.attn.in_proj"), 3 * width, width)?,
                out: whole(file, &name("attn_output"), width, width)?,
                ffn_norm: vector(file, &name("ffn_norm.weight"), width)?,
                up: whole(file, &name("ffn_up"), network, width)?,
                down: whole(file, &name("ffn_down"), width, network)?,
            })
        };
        Ok(LatticeWeights {
            sizes,
            tokens: match width == d {
                true => None,
                false => Some(own("token_proj", width, d)?),
            },
            places: own("pass_hidden_proj", width, d)?,
            text: own("context_proj", width, d)?,
            fact_norm: [
                vector(file, &format!("{facts}.ffn_norm.weight"), FACTS)?,
                vector(file, &format!("{facts}.ffn_norm.bias"), FACTS)?,
            ],
            fact_up: whole(file, &format!("{facts}.ffn_up"), width, FACTS)?,
            fact_down: whole(file, &format!("{facts}.ffn_down"), width, width)?,
            place_rows: numbers("slot_embedding.weight", places * width)?,
            rank_rows: numbers("rank_embedding.weight", choices * width)?,
            bias: numbers("attention_bias.bias", heads * nodes * nodes)?,
            layers: (0..sizes.layers).map(layer).collect::<Result<_>>()?,
            norm: numbers("output_norm.weight", width)?,
            text_norm: numbers("anchor_norm.weight", width)?,
            join: own("factor_input_proj", width, 3 * width)?,
            before: own("in_head", factors, width)?,
            after: own("out_head", factors, width)?,
            text_after: own("anchor_out_head", factors, width)?,
        })
    }
}

/// Adds the rows of `more` to those of `x`.
fn add(x: &mut [f32], more: &[f32]) {
    x.iter_mut().zip(more).for_each(|(x, more)| *x += more);
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Reads the row that `matrix` has for a token. Those that the draft model
/// does not know say nothing.
fn read(drafter: &Drafter, matrix: &Matrix, token: u32, row: &mut [f32]) {
    let map = drafter.session.model().gguf().mapping();
    match (token as usize) < matrix.rows {
        true => read_row(map, matrix, token as usize, row),
        false => row.fill(0.0),
    }
}

impl Drafter {
    /// Chooses up to `limit` tokens for the places of a block, whose last,
    /// normalized hidden states are the rows of `hidden`. They follow `next`.
    /// `text` is what the block read of the token before that one, where the
    /// head looks at it.
    pub(super) fn choose_all(
        &self,
        next: u32,
        hidden: &[f32],
        text: &[f32],
        limit: usize,
        out: &mut Vec<u32>,
        pick: Pick<'_>,
    ) {
        let config = self.session.model().config();
        if hidden.is_empty() {
            return;
        }
        let mut scores = self.scores(hidden);
        let each = scores.len() / (hidden.len() / config.n_embd);
        // The target's matrix may score more than there are tokens.
        let known = each.min(config.n_vocab);
        let places = scores.chunks_exact_mut(each).map(|row| &mut row[..known]);
        let places = places.zip(hidden.chunks_exact(config.n_embd)).take(limit);
        match &self.weights().head {
            HeadWeights::Alone => {
                for (scores, _) in places {
                    let place = Place {
                        scores,
                        tokens: &self.weights().tokens,
                        sure: None,
                    };
                    if choose(&self.target, place, out, pick).is_none() {
                        return;
                    }
                }
            }
            HeadWeights::Selector(selector) => self.select(selector, next, places, out, pick),
            HeadWeights::Chain(chain) => self.follow_on(chain, next, places, out, pick),
            HeadWeights::Lattice(lattice) => {
                let rows: Vec<&[f32]> = scores.chunks_exact(each).map(|r| &r[..known]).collect();
                self.cross(lattice, &rows, hidden, text, limit, out, pick);
            }
        }
    }

    /// DFlash 2.
    fn select<'r>(
        &self,
        w: &SelectorWeights,
        next: u32,
        places: impl Iterator<Item = (&'r mut [f32], &'r [f32])>,
        out: &mut Vec<u32>,
        pick: Pick<'_>,
    ) {
        let Selector {
            choices,
            rank,
            capped_last,
        } = w.sizes;
        let config = self.session.model().config();
        let (scale, cap) = (1.0 / config.logit_scale, config.logit_softcap);
        let press = |score: f32| match cap > 0.0 {
            true => cap * (score / cap).tanh(),
            false => score,
        };
        let (mut before, mut after) = (vec![0.0; rank], vec![0.0; rank]);
        let mut last = next;
        for (scores, hidden) in places {
            read(self, &w.before, last, &mut before);
            let gate = self.session.apply(&w.gate, hidden);
            for (value, gate) in before.iter_mut().zip(&gate) {
                *value *= gate;
            }
            let best = highest(scores, choices);
            let tokens = self.tokens_of(&best);
            let mut worth = |(&index, &token): (&usize, &u32)| {
                read(self, &w.after, token, &mut after);
                let fits = self.session.table().dot(&before, &after);
                let score = scores[index] * scale;
                match capped_last {
                    true => press(score + fits),
                    false => press(score) + fits,
                }
            };
            let weighed: Vec<f32> = best.iter().zip(&tokens).map(&mut worth).collect();
            let place = Place {
                scores: &weighed,
                tokens: &tokens,
                sure: None,
            };
            match choose(&self.target, place, out, pick) {
                Some((_, token)) => last = token,
                None => return,
            }
        }
    }

    /// DSpark.
    fn follow_on<'r>(
        &self,
        w: &ChainWeights,
        next: u32,
        places: impl Iterator<Item = (&'r mut [f32], &'r [f32])>,
        out: &mut Vec<u32>,
        pick: Pick<'_>,
    ) {
        let mut before = vec![0.0; w.before.cols];
        let mut last = next;
        for (scores, hidden) in places {
            read(self, &w.before, last, &mut before);
            add(scores, &self.session.apply(&w.after, &before));
            let sure = w.sure.as_ref().map(|sure| {
                let read = [hidden, &before].concat();
                sigmoid(self.session.apply(sure, &read)[0])
            });
            let place = Place {
                scores,
                tokens: &self.weights().tokens,
                sure,
            };
            match choose(&self.target, place, out, pick) {
                Some((_, token)) => last = token,
                None => return,
            }
        }
    }

    /// LiLiCorr. `scores` has a row for each place of the block, and `text` is
    /// what the block read of the last token of the text.
    #[allow(clippy::too_many_arguments)]
    fn cross(
        &self,
        w: &LatticeWeights,
        scores: &[&[f32]],
        hidden: &[f32],
        text: &[f32],
        limit: usize,
        out: &mut Vec<u32>,
        pick: Pick<'_>,
    ) {
        let (config, kernels) = (self.session.model().config(), self.session.table());
        let (Lattice { width, choices, .. }, eps) = (w.sizes, config.norm_eps);
        let apply = |linear: &Linear, rows: &[f32]| self.session.apply(linear, rows);
        let smooth = |rows: &mut [f32]| kernels.silu_mul(rows, &vec![1.0; rows.len()]);

        // The best tokens of each place, and what is known of them.
        let nodes = scores.len() * choices;
        let mut tokens = Vec::with_capacity(nodes);
        let mut facts = Vec::with_capacity(nodes * FACTS);
        let mut shares = Vec::new();
        for scores in scores {
            let best = highest(scores, choices);
            if best.len() < choices {
                return;
            }
            let top = best[0];
            shares.clear();
            shares.extend_from_slice(scores);
            kernels.softmax(&mut shares);
            for (rank, &index) in best.iter().enumerate() {
                // The share of an unlikely token may round to zero, and that
                // of the best one does not.
                let below = scores[index] - scores[top];
                let likely = shares[top].ln() + below;
                facts.extend([
                    likely,
                    likely.exp(),
                    below,
                    rank as f32 / (choices - 1).max(1) as f32,
                    f32::from(rank == 0),
                ]);
            }
            tokens.extend(self.tokens_of(&best));
        }

        // A row for each of them: the sum of what is made of the token, of its
        // place and of the facts.
        for row in facts.chunks_exact_mut(FACTS) {
            layer_norm(row, &w.fact_norm[0], &w.fact_norm[1], 1e-5);
        }
        let mut rows = apply(&w.fact_up, &facts);
        smooth(&mut rows);
        let mut x = apply(&w.fact_down, &rows);
        let mut embedded = vec![0.0; nodes * config.n_embd];
        for (row, &token) in embedded.chunks_exact_mut(config.n_embd).zip(&tokens) {
            self.embedding(token, row);
        }
        match &w.tokens {
            Some(linear) => add(&mut x, &apply(linear, &embedded)),
            None => add(&mut x, &embedded),
        }
        let places = apply(&w.places, hidden);
        let of_place = places.chunks_exact(width).zip(w.place_rows.chunks(width));
        for (x, (made, learned)) in x.chunks_exact_mut(choices * width).zip(of_place) {
            for (x, rank) in x.chunks_exact_mut(width).zip(w.rank_rows.chunks(width)) {
                add(x, made);
                add(x, learned);
                add(x, rank);
            }
        }

        let normalized = |x: &[f32], gains: &[f32]| {
            let mut rows = x.to_vec();
            for row in rows.chunks_exact_mut(width) {
                rms_norm_in_place(kernels, row, gains, eps);
            }
            rows
        };
        for layer in &w.layers {
            let qkv = apply(&layer.qkv, &normalized(&x, &layer.attn_norm));
            add(&mut x, &apply(&layer.out, &self.attend(w, &qkv)));
            let mut rows = apply(&layer.up, &normalized(&x, &layer.ffn_norm));
            smooth(&mut rows);
            add(&mut x, &apply(&layer.down, &rows));
        }

        // Each joins the row of the text, for what should be before and after.
        let x = normalized(&x, &w.norm);
        let text = normalized(&apply(&w.text, text), &w.text_norm);
        let mut joined = Vec::with_capacity(nodes * 3 * width);
        for row in x.chunks_exact(width) {
            joined.extend_from_slice(row);
            joined.extend_from_slice(&text);
            joined.extend(row.iter().zip(&text).map(|(a, b)| a * b));
        }
        let mut joined = apply(&w.join, &joined);
        smooth(&mut joined);
        let unit = |linear: &Linear, rows: &[f32]| {
            let mut rows = apply(linear, rows);
            for row in rows.chunks_exact_mut(w.sizes.factors) {
                let length = kernels.sum_squares(row).sqrt().max(w.sizes.least);
                row.iter_mut().for_each(|value| *value /= length);
            }
            rows
        };
        let (before, after) = (unit(&w.before, &joined), unit(&w.after, &joined));
        let text_after = unit(&w.text_after, &text);

        let mut expected = &text_after[..];
        let of_place = choices * w.sizes.factors;
        let places = tokens.chunks_exact(choices).zip(before.chunks(of_place));
        for ((tokens, before), after) in places.zip(after.chunks(of_place)).take(limit) {
            let worth = |row: &[f32]| w.sizes.scale * kernels.dot(row, expected);
            let scores: Vec<f32> = before.chunks(w.sizes.factors).map(worth).collect();
            let place = Place {
                scores: &scores,
                tokens,
                sure: None,
            };
            match choose(&self.target, place, out, pick) {
                Some((index, _)) => expected = &after[index * w.sizes.factors..][..w.sizes.factors],
                None => return,
            }
        }
    }

    /// The attention of one of LiLiCorr's layers: all rows of `qkv` look at
    /// each other.
    fn attend(&self, w: &LatticeWeights, qkv: &[f32]) -> Vec<f32> {
        let (Lattice { width, heads, .. }, kernels) = (w.sizes, self.session.table());
        let (nodes, dim) = (qkv.len() / (3 * width), width / heads);
        let scale = 1.0 / (dim as f32).sqrt();
        let mut out = vec![0.0; nodes * width];
        let mut scores = vec![0.0; nodes];
        for head in 0..heads {
            let part = |node: usize, part: usize| {
                let from = node * 3 * width + part * width + head * dim;
                &qkv[from..from + dim]
            };
            for node in 0..nodes {
                let bias = &w.bias[(head * nodes + node) * nodes..][..nodes];
                for (other, (score, bias)) in scores.iter_mut().zip(bias).enumerate() {
                    *score = scale * kernels.dot(part(node, 0), part(other, 1)) + bias;
                }
                kernels.softmax(&mut scores);
                let out = &mut out[node * width + head * dim..][..dim];
                for (other, &score) in scores.iter().enumerate() {
                    kernels.axpy(score, part(other, 2), out);
                }
            }
        }
        out
    }

    /// The tokens that these places among the scores stand for.
    fn tokens_of(&self, places: &[usize]) -> Vec<u32> {
        let listed = &self.weights().tokens;
        let token = |&index: &usize| listed.get(index).copied().unwrap_or(index as u32);
        places.iter().map(token).collect()
    }
}
