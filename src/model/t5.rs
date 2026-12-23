//! T5: an encoder that reads, and a decoder that writes.
//!
//! The encoder (`encoder.rs`) reads the prompt at once, every token seeing
//! every other one. The decoder runs like that of any model (`forward.rs`),
//! from a start token on, with one more step in each block:
//!
//! ```text
//! x += attention(norm(x))              over what was written so far
//! x += attention(norm(x), encoded)     over what the encoder read
//! x += network(norm(x))
//! ```
//!
//! What the encoder puts out stays the same while the decoder writes. Its
//! keys and values in every block are computed once for a prompt and kept, as
//! a cache is. `forward/cross.rs` has that step, and reading with the encoder.

#[cfg(test)]
mod tests;

use crate::error::{Error, Result};
use crate::gguf::Gguf;

use super::adapter::Scales;
use super::config::Config;
use super::distance::Distances;
use super::encoder::Encoder;
use super::kv::KvCache;
use super::state::{Reader, Writer, damaged};
use super::weights::{Linear, Matrix, Norm, norm, whole};

/// What a T5 has on top of the decoder that `Weights` holds as it does for
/// other models.
pub struct T5Weights {
    /// What reads the prompt.
    pub encoder: Encoder,
    /// What each block of the decoder attends to it with.
    pub cross: Vec<CrossWeights>,
    /// What each block of the decoder adds to the scores of its attention to
    /// what was written. Those without use the first one's.
    distances: Vec<Option<Distances>>,
}

/// The attention of a decoder's block to what the encoder read.
pub struct CrossWeights {
    pub norm: Norm,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub out: Linear,
}

impl T5Weights {
    pub(super) fn bind(file: &Gguf, config: &Config, token_embd: Matrix) -> Result<T5Weights> {
        let t5 = config.t5.ok_or_else(|| Error::invalid("not a T5 model"))?;
        let d = config.n_embd;
        let mut cross = Vec::with_capacity(config.n_layer);
        let mut distances = Vec::with_capacity(config.n_layer);
        for (index, spec) in config.layers.iter().enumerate() {
            let name = |part: &str| format!("{}.{index}.{part}", config.block_prefix);
            let (q_dim, kv_dim) = (spec.q_dim(), spec.kv_dim());
            cross.push(CrossWeights {
                norm: norm(file, &name("cross_attn_norm"), d)?,
                q: whole(file, &name("cross_attn_q"), q_dim, d)?,
                k: whole(file, &name("cross_attn_k"), kv_dim, d)?,
                v: whole(file, &name("cross_attn_v"), kv_dim, d)?,
                out: whole(file, &name("cross_attn_o"), d, q_dim)?,
            });
            let table = name("attn_rel_b.weight");
            distances.push(match file.tensor(&table) {
                None if index > 0 => None,
                _ => Some(Distances::bind(
                    file,
                    &table,
                    spec.n_head,
                    t5.buckets,
                    false,
                )?),
            });
        }
        Ok(T5Weights {
            encoder: Encoder::bind_t5(file, &config.arch, token_embd)?,
            cross,
            distances,
        })
    }

    /// What block `index` of the decoder adds to its scores.
    pub(super) fn distances(&self, index: usize) -> Option<&Distances> {
        self.distances[index]
            .as_ref()
            .or(self.distances[0].as_ref())
    }
}

/// What a decoder keeps of what the encoder read.
pub(super) struct Encoded {
    /// The tokens it read. Empty before it has read any.
    pub tokens: Vec<u32>,
    /// The keys and values of them, in each block of the decoder.
    pub kv: KvCache,
    /// The scales that adapters had when it read them.
    pub scales: Scales,
}

impl Encoded {
    /// Forgets everything.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.kv.clear();
    }

    /// Writes what is kept.
    pub fn save_to(&self, out: &mut Writer<'_>) -> Result<()> {
        out.u64(self.tokens.len() as u64)?;
        out.u32s(&self.tokens)?;
        self.kv.save_to(out)
    }

    /// Reads what [`save_to`](Self::save_to) wrote, of at most `limit`
    /// tokens of a vocabulary of `n_vocab`.
    pub fn restore_from(
        &mut self,
        limit: usize,
        n_vocab: usize,
        input: &mut Reader<'_>,
    ) -> Result<()> {
        let mut tokens = vec![0; input.count(limit)?];
        input.u32s(&mut tokens)?;
        if tokens.iter().any(|&token| token as usize >= n_vocab) {
            return Err(damaged());
        }
        self.kv.restore_from(tokens.len(), input)?;
        self.tokens = tokens;
        Ok(())
    }
}
