//! The weights of Metis 16.
//!
//! Its blocks carry several residual streams, look things up in a memory
//! across depth, and run their experts in a space of their own. So they are
//! bound here and not by `weights.rs`. The settings are `Metis` in
//! `config.rs`, and the forward pass is in `forward/metis.rs`.
//!
//! Tensor names and shapes follow llama.cpp, which reads the same files.

use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};

use super::config::{Config, Metis, Mixer};
use super::weights::{
    ExpertMatrix, Experts, Latent, Linear, MambaWeights, Matrix, mamba, stacked, vector, whole,
};

/// How one half of a block reads the streams and writes to them. Each pass
/// has its own numbers, and they lie one pass after another.
pub struct Streams {
    /// What becomes of the streams: for each, how much of every stream.
    pub mix: Vec<f32>,
    /// How much of each stream the half reads.
    pub read: Vec<f32>,
    /// How much of its output each stream takes.
    pub write: Vec<f32>,
    /// The gains of the norm of what it reads.
    pub norm: Vec<f32>,
}

/// What a block mixes positions with.
pub enum MetisMixer {
    Attention(Box<MetisAttention>),
    Mamba(Box<MambaWeights>),
}

/// The weights of an attention block.
pub struct MetisAttention {
    /// Queries, keys and values, side by side.
    pub qkv: Linear,
    pub out: Linear,
    /// A low-rank map beside the projection, and how much of it each pass
    /// takes.
    pub low: Linear,
    pub high: Linear,
    pub gates: Vec<f32>,
}

/// The experts of a block, and a network that every token goes through beside
/// them.
pub struct MetisExperts {
    /// The experts work in a space of their own. Their router reads what they
    /// read, and the routing features.
    pub experts: Experts,
    /// A vector per expert, for what the routing remembers.
    pub identities: Vec<f32>,
    /// The gate, up and down projections of the network, which works in the
    /// same space.
    pub shared: [Linear; 3],
}

/// One block. Every pass runs it.
pub struct MetisLayer {
    pub mixer: MetisMixer,
    pub attn: Streams,
    pub ffn: Streams,
    pub experts: MetisExperts,
}

/// The memory across depth, which every token fills as it passes the blocks.
pub struct DepthMemory {
    /// What an entry is made of: the mean of the streams, what is known of
    /// the routing, and a bias per entry.
    pub state: Linear,
    pub meta: Linear,
    pub entry_bias: Vec<f32>,
    /// From an entry to its key and its value.
    pub key: Linear,
    pub value: Linear,
    /// From a stream to what it asks, and from what was found to what the
    /// stream takes.
    pub query: Linear,
    pub out: Linear,
    /// How much of that it takes: a gate per stream.
    pub gate: Vec<f32>,
    pub gate_bias: Vec<f32>,
}

/// Four maps whose outputs add up with a bias. They read the mean of the
/// streams, what was found in the memory, how far a pass moved the mean, and
/// the routing.
pub struct Features {
    pub maps: [Linear; 4],
    pub bias: Vec<f32>,
}

/// Every weight of a Metis model besides the token embeddings and the output,
/// which `Weights` holds as it does for other models.
pub struct MetisWeights {
    /// What each stream starts with beside the embedding, one after another.
    pub streams: Vec<f32>,
    pub memory: DepthMemory,
    /// What the routers read beside their input.
    pub features: Features,
    /// How sure the model is to go on after a pass: a hidden layer, and the
    /// logit made of it.
    pub hidden: Features,
    pub going_on: Linear,
    /// The blocks of one pass.
    pub layers: Vec<MetisLayer>,
}

/// Binds a Metis model's weights. Sets the widths of each layer's networks,
/// which the file gives through the tensors.
pub fn bind(file: &Gguf, config: &mut Config) -> Result<MetisWeights> {
    let metis = config
        .metis
        .ok_or_else(|| Error::invalid("not a Metis model"))?;
    let routing = config
        .routing
        .ok_or_else(|| Error::format("Metis without experts"))?;
    let d = config.n_embd;
    let blocks = config.blocks();
    let passes = config.n_layer / blocks;

    let mut layers = Vec::with_capacity(blocks);
    for (index, spec) in config.layers[..blocks].iter().enumerate() {
        let name = |part: &str| format!("blk.{index}.{part}");
        let mixer = match spec.mixer {
            Mixer::Mamba(ssm) => {
                let mut weights = mamba(file, index, d, &ssm)?;
                weights.norm_eps = Some(metis.ssm_norm_eps).filter(|eps| *eps > 0.0);
                MetisMixer::Mamba(Box::new(weights))
            }
            _ => {
                let (q_dim, width) = (spec.q_dim(), spec.q_dim() + 2 * spec.kv_dim());
                MetisMixer::Attention(Box::new(MetisAttention {
                    qkv: whole(file, &name("attn_qkv"), width, d)?,
                    out: whole(file, &name("attn_output"), d, q_dim)?,
                    low: whole(file, &name("attn_pass_lora_down"), metis.rank, d)?,
                    high: whole(file, &name("attn_pass_lora_up"), width, metis.rank)?,
                    gates: vector(file, &name("attn_pass_gate.weight"), passes)?,
                }))
            }
        };
        layers.push(MetisLayer {
            mixer,
            attn: streams(file, index, "attn", [metis.streams, passes, d])?,
            ffn: streams(file, index, "ffn", [metis.streams, passes, d])?,
            experts: experts(file, index, d, &metis, routing.count)?,
        });
    }
    for (index, spec) in config.layers.iter_mut().enumerate() {
        let experts = &layers[index % blocks].experts;
        spec.n_ff = experts.shared[2].matrix.cols;
        spec.n_ff_expert = experts.experts.up.rows;
    }

    let attention = |layer: &&MetisLayer| matches!(layer.mixer, MetisMixer::Attention(_));
    let entries = passes * (layers.iter().filter(attention).count() + 1);
    let (memory, route) = (metis.memory, metis.route);
    let map = |name: &str, rows: usize, cols: usize| whole(file, name, rows, cols);
    Ok(MetisWeights {
        streams: streams_first(file, metis.streams, d)?,
        memory: DepthMemory {
            state: map("depth_mem_state_write", memory, d)?,
            meta: map("depth_mem_meta_write", memory, route + 3)?,
            entry_bias: vector(file, "depth_mem_entry_bias.weight", memory * entries)?,
            key: map("depth_mem_key", memory, memory)?,
            value: map("depth_mem_value", memory, memory)?,
            query: map("depth_mem_query", memory, d)?,
            out: map("depth_mem_out", d, memory)?,
            gate: vector(file, "depth_mem_stream_gate.weight", metis.streams * d)?,
            gate_bias: vector(file, "depth_mem_stream_gate.bias", metis.streams)?,
        },
        features: Features {
            maps: [
                map("depth_mem_route_state", route, d)?,
                map("depth_mem_route_retr", route, d)?,
                map("depth_mem_route_diff", route, d)?,
                map("depth_mem_route_hist", route, route)?,
            ],
            bias: vector(file, "depth_mem_route.bias", route)?,
        },
        hidden: Features {
            maps: [
                map("cont_hidden_state", route, d)?,
                map("cont_hidden_retr", route, d)?,
                map("cont_hidden_diff", route, d)?,
                map("cont_hidden_route", route, route)?,
            ],
            bias: vector(file, "cont_hidden.bias", route)?,
        },
        going_on: map("cont_output", 1, route)?,
        layers,
    })
}

/// How a half of block `index` reads and writes the streams.
fn streams(
    file: &Gguf,
    index: usize,
    half: &str,
    [streams, passes, d]: [usize; 3],
) -> Result<Streams> {
    let each = |part: &str, len: usize| {
        let name = format!("blk.{index}.hc_{half}_{part}.weight");
        vector(file, &name, len * passes)
    };
    Ok(Streams {
        mix: each("mix", streams * streams)?,
        read: each("read", streams)?,
        write: each("write", streams)?,
        norm: vector(file, &format!("blk.{index}.{half}_norm.weight"), d)?,
    })
}

/// What each stream starts with. The file has it element by element.
fn streams_first(file: &Gguf, streams: usize, d: usize) -> Result<Vec<f32>> {
    let stored = vector(file, "stream_embd.weight", streams * d)?;
    let mut out = vec![0.0; streams * d];
    for (element, values) in stored.chunks_exact(streams).enumerate() {
        for (stream, value) in values.iter().enumerate() {
            out[stream * d + element] = *value;
        }
    }
    Ok(out)
}

/// The experts of block `index`.
fn experts(
    file: &Gguf,
    index: usize,
    d: usize,
    metis: &Metis,
    count: usize,
) -> Result<MetisExperts> {
    let name = |part: &str| format!("blk.{index}.{part}");
    let cols = |part: &str| file.tensor(&name(part)).map_or(0, TensorInfo::cols);
    let (latent, route) = (metis.latent, metis.route);
    let n_ff = cols("ffn_down_exps.weight");
    let n_shared = cols("ffn_down_shexp.weight");
    let gates = stacked(
        file,
        &name("ffn_gate_up_exps.weight"),
        count,
        2 * n_ff,
        latent,
    )?;
    let downs = stacked(file, &name("ffn_down_exps.weight"), count, latent, n_ff)?;
    // Each expert's gate rows come before its up rows.
    let part = |matrix: Matrix, rows: usize, stride: usize, offset: usize| ExpertMatrix {
        matrix,
        rows,
        stride,
        offset,
    };
    let gate = Some(part(gates, n_ff, 2 * n_ff, 0));
    let up = part(gates, n_ff, 2 * n_ff, n_ff);
    let down = part(downs, latent, latent, 0);
    let router = whole(file, &name("ffn_gate_inp"), count, latent + route)?;
    Ok(MetisExperts {
        experts: Experts {
            choice_bias: Some(vector(file, &name("exp_probs_b.bias"), count)?),
            latent: Some(Latent {
                down: whole(file, &name("ffn_latent_down"), latent, d)?,
                up: whole(file, &name("ffn_latent_up"), d, latent)?,
                norm: None,
                early_norm: None,
                sum_norm: None,
            }),
            ..Experts::plain(router, gate, up, down)
        },
        identities: vector(file, &name("ffn_exp_embd.weight"), route * count)?,
        shared: [
            whole(file, &name("ffn_gate_shexp"), n_shared, latent)?,
            whole(file, &name("ffn_up_shexp"), n_shared, latent)?,
            whole(file, &name("ffn_down_shexp"), latent, n_shared)?,
        ],
    })
}
