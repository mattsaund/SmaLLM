//! Measures how good a model is: how well it predicts a text, how far its
//! predictions are from those of another format of the same model, and how many
//! questions it answers right.
//!
//! These are the measures of llama.cpp's `llama-perplexity`, taken the same way
//! and from the same files, so that the numbers can be compared.
//!
//! A text is read in chunks, each on its own, and the second half of every chunk
//! is scored, so that each scored token has at least half a chunk before it
//! ([`score_chunk`]). The perplexity is how many tokens the model chooses among
//! at each of those, on average ([`Surprise`]). The KL divergence compares all of
//! its probabilities there with those that the unquantized model gave, which a
//! file keeps ([`saved`]). Questions with answers to choose from are in
//! [`questions`].

pub mod questions;
pub mod saved;

use crate::error::Result;
use crate::model::Session;
use crate::tokenizer::Tokenizer;

/// The tokens of a chunk as a text would have them: with the token that begins one
/// in place of the first, if the model wants that.
pub(crate) fn as_a_text(tokenizer: &Tokenizer, chunk: &[u32]) -> Vec<u32> {
    let mut chunk = chunk.to_vec();
    if let (Some(first), Some(bos)) = (chunk.first_mut(), tokenizer.bos()) {
        if tokenizer.adds_bos() {
            *first = bos;
        }
    }
    chunk
}

/// Reads `chunk`, tokens of a text, and calls `each` for every token of its
/// second half: with the logits before it, and with the token. A chunk starts as
/// a text would.
pub fn score_chunk(
    session: &mut Session,
    chunk: &[u32],
    mut each: impl FnMut(&[f32], u32),
) -> Result<()> {
    let model = session.model().clone();
    let chunk = as_a_text(model.tokenizer(), chunk);
    // The first half is only read. The last token is there to be predicted.
    let (read, scored) = chunk[..chunk.len() - 1].split_at(chunk.len() / 2);
    session.clear();
    session.start_prompt();
    session.eval(read)?;
    session.eval_each(scored, |at, logits| {
        each(logits, chunk[read.len() + at + 1])
    })
}

/// Takes logits to the logarithms of probabilities.
#[derive(Default)]
struct Normalizer {
    row: Vec<f32>,
}

impl Normalizer {
    /// How far `logits` are above the logarithms of the probabilities: the
    /// logarithm of the sum of their exponentials.
    fn excess(&mut self, logits: &[f32]) -> f32 {
        // Of the softmax only the best is taken, since it rounds small ones to
        // nothing.
        self.row.clear();
        self.row.extend_from_slice(logits);
        crate::kernels::best().softmax(&mut self.row);
        let largest = |row: &[f32], least: f32| row.iter().copied().fold(least, f32::max);
        largest(logits, f32::NEG_INFINITY) - largest(&self.row, 0.0).ln()
    }
}

/// How surprised a model was by the tokens of a text.
#[derive(Default)]
pub struct Surprise {
    count: usize,
    /// The sum of the surprises, and of their squares, for the spread.
    sum: f64,
    squares: f64,
    normalizer: Normalizer,
}

impl Surprise {
    /// Adds `token`, which came where the model gave `logits`.
    pub fn add(&mut self, logits: &[f32], token: u32) {
        let excess = self.normalizer.excess(logits);
        self.add_logarithm(logits[token as usize] - excess);
    }

    /// Adds a token whose probability has this logarithm.
    fn add_logarithm(&mut self, logarithm: f32) {
        let surprise = -f64::from(logarithm);
        self.count += 1;
        self.sum += surprise;
        self.squares += surprise * surprise;
    }

    /// How many tokens were scored.
    pub fn count(&self) -> usize {
        self.count
    }

    /// The perplexity: the number of tokens that the model was choosing among,
    /// on average. Lower is better, and 1 would be perfect.
    pub fn perplexity(&self) -> f64 {
        self.mean().0.exp()
    }

    /// The standard error of the perplexity.
    pub fn error(&self) -> f64 {
        self.mean().1 * self.perplexity()
    }

    /// The mean surprise and its standard error.
    fn mean(&self) -> (f64, f64) {
        mean(self.sum, self.squares, self.count)
    }
}

/// The mean of `count` values and its standard error, from their sum and the
/// sum of their squares.
fn mean(sum: f64, squares: f64, count: usize) -> (f64, f64) {
    if count == 0 {
        return (0.0, 0.0);
    }
    let n = count as f64;
    let mean = sum / n;
    let variance = squares / n - mean * mean;
    let error = match variance > 0.0 && count > 1 {
        true => (variance / (n - 1.0)).sqrt(),
        false => 0.0,
    };
    (mean, error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perplexity_is_the_number_of_equal_choices() {
        let mut even = Surprise::default();
        for token in 0..8 {
            even.add(&[-3.5; 8], token);
        }
        assert!((even.perplexity() - 8.0).abs() < 1e-4);
        assert!(even.error() < 1e-3 && even.count() == 8);
        // Half of the tokens certain, half of them one of 64.
        let mut half = Surprise::default();
        for index in 0..100 {
            half.add_logarithm(if index % 2 == 0 { 0.0 } else { -(64f32.ln()) });
        }
        assert!((half.perplexity() - 8.0).abs() < 1e-4);
        assert!((half.error() - 8.0 * 64f64.ln() / 2.0 / 99f64.sqrt()).abs() < 1e-3);
    }

    #[test]
    fn unlikely_tokens_keep_their_logarithms() {
        // The softmax alone would give nothing for the last of these.
        let logits = [2.0, 1.0, -200.0];
        let excess = Normalizer::default().excess(&logits);
        let sum = (2f64.exp() + 1f64.exp()).ln();
        assert!((f64::from(excess) - sum).abs() < 1e-5);
        assert!((f64::from(logits[2] - excess) - (-200.0 - sum)).abs() < 1e-4);
    }
}
