//! The weights that choose what a token attends to, and those that make
//! rows of blocks of positions. Their settings are in `config/indexer.rs` and
//! `config/blocks.rs`.

use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};

use super::config::{Compress, Indexer, LayerSpec};
use super::weights::{
    Growth, HeadMatrix, Linear, Norm, growth, matrix, norm, optional_vector, vector, whole,
};

/// What makes rows of blocks of positions (`forward/pool.rs`).
pub struct PoolWeights {
    /// Width of a row.
    pub width: usize,
    /// What each position has for a row. `None` for the keys of an indexer
    /// themselves.
    pub value: Option<Linear>,
    /// What its weight is made of. `None` where all weigh the same.
    pub gate: Option<Linear>,
    /// Added to the gates, by the place of a position in its block. Empty
    /// for nothing.
    pub places: Vec<f32>,
    /// The gains of the rows' norm. Empty for rows without one.
    pub norm: Vec<f32>,
}

/// The weights of an indexer (`forward/indexer.rs`). See [`Indexer`] for its
/// shape.
pub struct IndexerWeights {
    pub queries: IndexerQueries,
    pub keys: IndexerKeys,
}

/// What an indexer makes of a token to score keys with.
pub struct IndexerQueries {
    /// What the queries are made from.
    pub input: QueryInput,
    /// Every head's query.
    pub q: Linear,
    /// The gains of the norm of each query head, when the model has it
    /// (MiniMax M3).
    pub norm: Option<Vec<f32>>,
    /// Factors on the queries that grow with the position (Mistral Large 4).
    pub growth: Option<Growth>,
    /// How much each head's score counts, when the heads choose together.
    pub weights: Option<Linear>,
}

/// What the queries of an indexer are made from.
pub enum QueryInput {
    /// The compressed queries of the attention.
    Compressed,
    /// The hidden state that the attention reads.
    Hidden,
    /// That, behind a LayerNorm of its own (Mistral Large 4).
    Normalized(Norm),
}

/// An indexer's keys.
pub struct IndexerKeys {
    pub k: Linear,
    /// The norm of every key. `None` where blocks of them have one.
    pub norm: Option<Norm>,
    /// What makes one key of those of a block. It reads them, and where it
    /// pools the keys as they are, its gates read what the keys are made from.
    pub pool: Option<PoolWeights>,
}

/// Reads a LayerNorm of an indexer, which has biases.
fn layer_norm(file: &Gguf, name: &str, len: usize) -> Result<Norm> {
    let mut norm = norm(file, name, len)?;
    norm.bias.resize(len, 0.0);
    Ok(norm)
}

impl IndexerQueries {
    /// Binds the queries of the indexer of layer `layer`. They are made from
    /// the compressed queries of the attention, which are `compressed` wide,
    /// or from the hidden state where it has none.
    fn bind(
        file: &Gguf,
        layer: usize,
        d: usize,
        compressed: Option<usize>,
        indexer: &Indexer,
    ) -> Result<IndexerQueries> {
        let name = |part: &str| format!("blk.{layer}.indexer.{part}");
        let (heads, all) = (indexer.heads, indexer.heads * indexer.width);
        // Where nothing weighs them, they have names of their own.
        if !indexer.weighted {
            return Ok(IndexerQueries {
                input: QueryInput::Hidden,
                q: whole(file, &name("q_proj"), all, d)?,
                norm: Some(vector(file, &name("q_norm.weight"), indexer.width)?),
                growth: None,
                weights: None,
            });
        }
        let (input, width) = match compressed {
            Some(width) => (QueryInput::Compressed, width),
            None => {
                let norm = layer_norm(file, &name("q_norm"), d)?;
                (QueryInput::Normalized(norm), d)
            }
        };
        Ok(IndexerQueries {
            input,
            q: whole(file, &name("attn_q_b"), all, width)?,
            norm: None,
            growth: growth(file, &name("ssmax"), heads)?,
            weights: Some(whole(file, &name("proj"), heads, d)?),
        })
    }
}

impl IndexerWeights {
    /// Binds the indexer of layer `layer`, with keys that stand for `ratio`
    /// positions. `compressed` is as in [`IndexerQueries::bind`].
    pub(super) fn bind(
        file: &Gguf,
        layer: usize,
        d: usize,
        compressed: Option<usize>,
        indexer: &Indexer,
        ratio: usize,
    ) -> Result<IndexerWeights> {
        let name = |part: &str| format!("blk.{layer}.{part}");
        let width = indexer.width;
        let key = match indexer.weighted {
            true => "indexer.attn_k",
            false => "indexer.k_proj",
        };
        let own_norm = || match indexer.norm_eps {
            Some(_) => layer_norm(file, &name("indexer.k_norm"), width),
            None => norm(file, &name("indexer.k_norm"), width),
        };
        let pool = match ratio {
            1 => None,
            // The mean of a block's keys.
            _ if !indexer.weighted => Some(PoolWeights {
                width,
                value: None,
                gate: None,
                places: Vec::new(),
                norm: vector(file, &name("indexer.k_norm.weight"), width)?,
            }),
            ratio => {
                let part = |part: &str| name(&format!("indexer_compressor_{part}"));
                let made = file.tensor(&part("value.weight")).is_some();
                Some(PoolWeights {
                    width,
                    value: match made {
                        true => Some(whole(file, &part("value"), width, width)?),
                        false => None,
                    },
                    gate: Some(whole(
                        file,
                        &part("gate"),
                        width,
                        if made { width } else { d },
                    )?),
                    places: vector(file, &part("ape.weight"), ratio * width)?,
                    norm: match made {
                        true => vector(file, &part("norm.weight"), width)?,
                        false => Vec::new(),
                    },
                })
            }
        };
        Ok(IndexerWeights {
            queries: IndexerQueries::bind(file, layer, d, compressed, indexer)?,
            keys: IndexerKeys {
                k: whole(file, &name(key), width, d)?,
                norm: match pool {
                    Some(_) if !indexer.weighted => None,
                    _ => Some(own_norm()?),
                },
                pool,
            },
        })
    }
}

/// The weights of a layer of DeepSeek V4's attention
/// (`forward/compress.rs`).
pub struct CompressWeights {
    /// The compression of the hidden state that queries are made from, and
    /// the gains of its norm.
    pub q_a: Linear,
    pub q_a_norm: Vec<f32>,
    pub q: Linear,
    /// The row of a position, key and value in one, and the gains of its
    /// norm.
    pub kv: Linear,
    pub kv_norm: Vec<f32>,
    /// One score per head that joins every softmax with nothing behind it.
    pub sinks: Vec<f32>,
    /// What narrows the outputs of each group of heads, and what takes them
    /// all to the hidden state.
    pub out_a: HeadMatrix,
    pub out_b: Linear,
    /// What makes rows of blocks, in layers that do.
    pub rows: Option<PoolWeights>,
    /// What makes the index keys of these rows.
    pub index_rows: Option<IndexRows>,
    /// What chooses of them, in layers that do.
    pub index: Option<IndexerQueries>,
}

/// How the index keys of blocks are made.
pub enum IndexRows {
    /// Pooled from positions, as rows are (V4).
    Pooled(PoolWeights),
    /// Of the rows, by a map and a norm with these gains (V4.1).
    Mapped { map: Linear, norm: Vec<f32> },
}

impl CompressWeights {
    /// Binds the attention of layer `layer`. `indexer` is the shape of the
    /// model's indexers.
    pub(super) fn bind(
        file: &Gguf,
        layer: usize,
        d: usize,
        spec: &LayerSpec,
        shape: &Compress,
        indexer: Option<&Indexer>,
    ) -> Result<CompressWeights> {
        let name = |part: &str| format!("blk.{layer}.{part}");
        let (n_head, width) = (spec.n_head, spec.head_dim);
        let (groups, rank) = (shape.groups, shape.output_rank);
        let q_a = file.tensor(&name("attn_q_a.weight")).map(TensorInfo::rows);
        let q_rank = q_a.ok_or_else(|| Error::format("missing compressed queries"))?;
        // Blocks of one position are the position.
        let pool = |part: &str, width: usize, ratio: usize, overlap: bool| {
            let inputs = width * if overlap { 2 } else { 1 };
            let part = |of: &str| name(&format!("{part}_compressor_{of}"));
            Ok::<PoolWeights, Error>(PoolWeights {
                width,
                value: Some(whole(file, &part("kv"), inputs, d)?),
                gate: match ratio {
                    1 => None,
                    _ => Some(whole(file, &part("gate"), inputs, d)?),
                },
                places: optional_vector(file, &part("ape.weight"), ratio * inputs)?
                    .unwrap_or_default(),
                norm: vector(file, &part("norm.weight"), width)?,
            })
        };
        let (mut rows, mut index_rows) = (None, None);
        if let Some(blocks) = spec.block_rows.filter(|rows| rows.source == layer) {
            let (ratio, overlap) = (blocks.ratio, blocks.overlap);
            rows = Some(pool("attn", width, ratio, overlap)?);
            index_rows = match indexer.filter(|_| spec.index.is_some()) {
                Some(indexer) if shape.mapped_keys => Some(IndexRows::Mapped {
                    map: whole(file, &name("indexer.attn_k"), indexer.width, width)?,
                    norm: vector(file, &name("indexer.k_norm.weight"), indexer.width)?,
                }),
                Some(indexer) => {
                    let pool = pool("indexer", indexer.width, ratio, overlap)?;
                    Some(IndexRows::Pooled(pool))
                }
                None => None,
            };
        }
        let group = n_head / groups * width;
        Ok(CompressWeights {
            q_a: whole(file, &name("attn_q_a"), q_rank, d)?,
            q_a_norm: vector(file, &name("attn_q_a_norm.weight"), q_rank)?,
            q: whole(file, &name("attn_q_b"), n_head * width, q_rank)?,
            kv: whole(file, &name("attn_kv"), width, d)?,
            kv_norm: vector(file, &name("attn_kv_a_norm.weight"), width)?,
            sinks: vector(file, &name("attn_sinks.weight"), n_head)?,
            out_a: HeadMatrix {
                matrix: matrix(file, &name("attn_output_a.weight"), groups * rank, group)?,
                rows: rank,
                stride: rank,
                offset: 0,
            },
            out_b: whole(file, &name("attn_output_b"), d, groups * rank)?,
            rows,
            index_rows,
            index: match indexer.filter(|_| spec.own_index(layer).is_some()) {
                Some(indexer) => {
                    let queries = IndexerQueries::bind(file, layer, d, Some(q_rank), indexer)?;
                    Some(queries)
                }
                None => None,
            },
        })
    }
}
