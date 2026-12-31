//! Models with two stacks: an encoder that reads, and a decoder that writes.
//!
//! The encoder takes in everything at once, each place seeing every other
//! one. The decoder runs like that of any model (`forward.rs`), from a start
//! token on, with one more step in each block:
//!
//! ```text
//! x += attention(norm(x))              over what was written so far
//! x += attention(norm(x), encoded)     over what the encoder made
//! x += network(norm(x))
//! ```
//!
//! T5's encoder (`encoder.rs`) is in the same file and reads the tokens of the
//! prompt. Neither stack rotates positions. Both add to the scores what they
//! learned for the distance.
//!
//! Cohere Transcribe writes down what is said. Its encoder is in a file of its
//! own, as those of images and sounds are (`media/cohereasr.rs`), and makes
//! rows as wide as the decoder's. The decoder rotates positions where it looks
//! back at its own text. Where it looks at the sound it does not, and each head
//! has keys and values of its own. Queries and keys have norms in both places.
//!
//! What the encoder puts out stays the same while the decoder writes. Its
//! keys and values in every block are computed once and kept, as a cache is.
//! `forward/cross.rs` has that step, and reading with the encoder.

#[cfg(test)]
mod tests;

use crate::error::{Error, Result};
use crate::gguf::Gguf;

use super::adapter::Scales;
use super::config::{Config, CrossSource, LayerSpec};
use super::distance::Distances;
use super::encoder::Encoder;
use super::head_norm::HeadNorm;
use super::kv::KvCache;
use super::media::is_media;
use super::state::{Reader, Writer, damaged};
use super::weights::{Linear, Matrix, Norm, norm, whole};

/// What a model with two stacks has on top of the decoder that `Weights`
/// holds as it does for other models.
pub struct CrossStack {
    /// What reads the prompt (T5). `None` for a model whose encoder is in a
    /// file of its own.
    pub encoder: Option<Encoder>,
    /// What each block of the decoder attends to the encoder's rows with.
    pub blocks: Vec<CrossWeights>,
    /// What each block of the decoder adds to the scores of its attention to
    /// what was written (T5). Those without use the first one's.
    distances: Vec<Option<Distances>>,
}

/// The attention of a decoder's block to what the encoder made.
pub struct CrossWeights {
    /// Its heads, which may be others than those that look back at the text.
    pub spec: LayerSpec,
    pub norm: Norm,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub q_norm: Option<HeadNorm>,
    pub k_norm: Option<HeadNorm>,
    pub out: Linear,
}

impl CrossStack {
    pub(super) fn bind(file: &Gguf, config: &Config, token_embd: Matrix) -> Result<CrossStack> {
        let cross = config.cross;
        let cross = cross.ok_or_else(|| Error::invalid("not a model with two stacks"))?;
        let mut blocks = Vec::with_capacity(config.n_layer);
        let mut distances = Vec::with_capacity(config.n_layer);
        for (index, spec) in config.layers.iter().enumerate() {
            blocks.push(CrossWeights::bind(file, config, cross.source, index)?);
            let table = format!("dec.blk.{index}.attn_rel_b.weight");
            distances.push(match (cross.source, file.tensor(&table)) {
                (CrossSource::Media, _) => None,
                (CrossSource::Prompt { .. }, None) if index > 0 => None,
                (CrossSource::Prompt { buckets }, _) => {
                    Some(Distances::bind(file, &table, spec.n_head, buckets, false)?)
                }
            });
        }
        Ok(CrossStack {
            encoder: match cross.source {
                CrossSource::Prompt { .. } => {
                    Some(Encoder::bind_t5(file, &config.arch, token_embd)?)
                }
                CrossSource::Media => None,
            },
            blocks,
            distances,
        })
    }

    /// What block `index` of the decoder adds to its scores.
    pub(super) fn distances(&self, index: usize) -> Option<&Distances> {
        self.distances[index]
            .as_ref()
            .or(self.distances[0].as_ref())
    }

    /// Key heads, key width and value width of what each block keeps of the
    /// encoder's rows.
    pub(super) fn shapes(&self) -> Vec<(usize, usize, usize)> {
        let shape = |spec: &LayerSpec| (spec.n_head_kv, spec.head_dim, spec.value_width());
        self.blocks.iter().map(|block| shape(&block.spec)).collect()
    }
}

impl CrossWeights {
    fn bind(
        file: &Gguf,
        config: &Config,
        source: CrossSource,
        index: usize,
    ) -> Result<CrossWeights> {
        let name = |part: &str| format!("dec.blk.{index}.{part}");
        let mut spec = config.layers[index].clone();
        // Heads that share keys and values where they look back at the text
        // do not where they look at a sound.
        if source == CrossSource::Media {
            spec.n_head_kv = spec.n_head;
        }
        let head_norm = |part: &str| -> Result<Option<HeadNorm>> {
            if source != CrossSource::Media {
                return Ok(None);
            }
            let (kind, name) = (config.qk_norms, name(part));
            let norm = HeadNorm::bind(file, &name, kind, spec.n_head, spec.head_dim)?;
            let missing = || Error::format(format!("missing tensor: {name}.weight"));
            norm.map(Some).ok_or_else(missing)
        };
        let (d, q_dim, kv_dim) = (config.n_embd, spec.q_dim(), spec.kv_dim());
        Ok(CrossWeights {
            norm: norm(file, &name("cross_attn_norm"), d)?,
            q: whole(file, &name("cross_attn_q"), q_dim, d)?,
            k: whole(file, &name("cross_attn_k"), kv_dim, d)?,
            v: whole(file, &name("cross_attn_v"), kv_dim, d)?,
            q_norm: head_norm("cross_attn_q_norm")?,
            k_norm: head_norm("cross_attn_k_norm")?,
            out: whole(file, &name("cross_attn_o"), d, q_dim)?,
            spec,
        })
    }
}

/// What a decoder keeps of what the encoder made.
pub(super) struct Encoded {
    /// The tokens that the encoder read, or the numbers that stand for rows of
    /// media. Empty before there are any.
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
        self.kv.save_to(0, out)
    }

    /// Reads what [`save_to`](Self::save_to) wrote, of at most `limit`
    /// tokens of a vocabulary of `n_vocab`, or as many rows of media.
    pub fn restore_from(
        &mut self,
        limit: usize,
        n_vocab: usize,
        input: &mut Reader<'_>,
    ) -> Result<()> {
        let mut tokens = vec![0; input.count(limit)?];
        input.u32s(&mut tokens)?;
        let outside = |&token: &u32| !is_media(token) && token as usize >= n_vocab;
        if tokens.iter().any(outside) {
            return Err(damaged());
        }
        self.kv.restore_from(tokens.len(), input)?;
        self.tokens = tokens;
        Ok(())
    }
}
