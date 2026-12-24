//! Models with more than one residual stream, and what most of them have
//! beside these: indexers, rows that stand for blocks of positions, tables of
//! n-grams, delta attention, delta nets and delta products, and experts that
//! the token names.
//!
//! The models are built here, as `tools/reference/tiny.py` builds them, and
//! checked against an oracle of their own. It works on the metadata and the
//! tensors that the model was built of, in f64, without a cache: every layer
//! computes all tokens, and every token looks at all it may see.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use super::{logits, relative_error, saved, session};
use crate::gguf::testing::Builder;
use crate::model::draft::Next;
use crate::model::{CacheType, Layout, Media, Model, Prompt, Session, SessionConfig};
use crate::sampler::argmax;
use crate::tensor::f16::e4m3_to_f32;
use crate::testing::Rng;

const D: usize = 32;
const HEADS: usize = 4;
const VOCAB: usize = 40;

/// The widths of latent attention: the compressed query, the latent, the
/// unrotated and the rotary part of a key head, and a value head.
const Q_RANK: usize = 12;
const RANK: usize = 14;
const NOPE: usize = 6;
const ROTARY: usize = 4;
const VALUE: usize = 8;

/// A head of DeepSeek V4's attention, the groups of heads, and what each
/// puts out.
const HEAD: usize = 10;
const GROUPS: usize = 2;
const NARROW: usize = 6;

/// A head of delta attention.
const DELTA: usize = 6;

/// The heads of delta products, how often each corrects its matrix for a
/// token, and the width of its values. Its keys are [`DELTA`] wide.
const PRODUCTS: usize = 2;
const UPDATES: usize = 3;
const SLIM: usize = 4;

/// The queries of an indexer, the width of one, and how many keys it
/// chooses.
const INDEX_HEADS: usize = 6;
const INDEX_WIDTH: usize = 8;
const TOP: usize = 4;

const EXPERTS: usize = 5;
const EPS: f64 = 1e-5;

/// The epsilon of NemoChonk's LayerNorms.
const LAYER_EPS: f64 = 1e-3;

/// A value in a file's metadata.
#[derive(Clone)]
enum Meta {
    Number(u32),
    Float(f32),
    Flag(bool),
    Text(&'static str),
    Numbers(Vec<i32>),
    Floats(Vec<f32>),
    Long(Vec<u64>),
    Flags(Vec<bool>),
}

/// A tensor, its dimensions innermost first.
#[derive(Clone)]
struct Tensor {
    dims: Vec<usize>,
    data: Data,
}

#[derive(Clone)]
enum Data {
    Floats(Vec<f32>),
    Ints(Vec<i32>),
    /// 8-bit floats.
    Bytes(Vec<u8>),
}

/// A model in parts.
#[derive(Clone)]
struct Tiny {
    arch: &'static str,
    layers: usize,
    meta: BTreeMap<String, Meta>,
    tensors: BTreeMap<String, Tensor>,
}

/// Builds one, with random weights.
struct Maker {
    tiny: Tiny,
    rng: Rng,
}

impl Maker {
    fn new(arch: &'static str, layers: usize, seed: u64) -> Maker {
        let mut maker = Maker {
            tiny: Tiny {
                arch,
                layers,
                meta: BTreeMap::new(),
                tensors: BTreeMap::new(),
            },
            rng: Rng(seed),
        };
        maker
            .number("context_length", 512)
            .number("embedding_length", D)
            .number("block_count", layers)
            .number("feed_forward_length", 24)
            .number("attention.head_count", HEADS)
            .number("attention.head_count_kv", 1)
            .number("rope.dimension_count", ROTARY)
            .number("expert_count", EXPERTS)
            .number("expert_used_count", 2)
            .number("expert_shared_count", 1)
            .set("expert_weights_norm", Meta::Flag(true))
            .float("expert_weights_scale", 1.5)
            .float("attention.layer_norm_rms_epsilon", EPS as f32)
            .float("rope.freq_base", 10000.0)
            .float("hyper_connection.epsilon", 1e-3);
        maker.floats("token_embd.weight", &[D, VOCAB], 0.0, 1.0);
        maker.matrix("output", VOCAB, D);
        maker.norm("output_norm", D);
        maker
    }

    fn set(&mut self, key: &str, value: Meta) -> &mut Maker {
        let key = format!("{}.{key}", self.tiny.arch);
        self.tiny.meta.insert(key, value);
        self
    }

    fn number(&mut self, key: &str, value: usize) -> &mut Maker {
        self.set(key, Meta::Number(value as u32))
    }

    fn float(&mut self, key: &str, value: f32) -> &mut Maker {
        self.set(key, Meta::Float(value))
    }

    fn numbers(&mut self, key: &str, values: &[usize]) -> &mut Maker {
        let values = values.iter().map(|&value| value as i32).collect();
        self.set(key, Meta::Numbers(values))
    }

    /// A tensor of floats in a range of `spread` to both sides of `around`.
    fn floats(&mut self, name: &str, dims: &[usize], around: f32, spread: f32) {
        let count = dims.iter().product();
        let data = self.rng.floats(count, around - spread, around + spread);
        self.tiny.tensors.insert(
            name.to_string(),
            Tensor {
                dims: dims.to_vec(),
                data: Data::Floats(data),
            },
        );
    }

    fn matrix(&mut self, name: &str, rows: usize, cols: usize) {
        let spread = 1.7 / (cols as f32).sqrt();
        self.floats(&format!("{name}.weight"), &[cols, rows], 0.0, spread);
    }

    fn norm(&mut self, name: &str, width: usize) {
        self.floats(&format!("{name}.weight"), &[width], 1.0, 0.4);
    }

    /// Hyper-connections around both halves of a block.
    /// Their maps make `mixing` numbers to mix the streams by.
    fn hyper(&mut self, layer: usize, streams: usize, mixing: usize) {
        let outputs = 2 * streams + mixing;
        for half in ["attn", "ffn"] {
            let name = |part: &str| format!("blk.{layer}.hc_{half}_{part}");
            self.matrix(&name("fn"), outputs, streams * D);
            self.floats(&name("base.weight"), &[outputs], 0.0, 0.5);
            let kinds = 2 + usize::from(mixing > 0) + usize::from(mixing == (streams - 1).pow(2));
            self.floats(&name("scale.weight"), &[kinds], 1.0, 0.3);
        }
    }

    /// What reads the streams channel by channel, by maps that may be
    /// `fused`. The output does not write to them.
    fn channels(&mut self, name: &str, streams: usize, rank: usize, fused: Option<bool>) {
        let (name, wide) = (|part: &str| format!("{name}_{part}"), streams * D);
        self.floats(&name("norm.weight"), &[D, streams], 1.0, 0.3);
        if fused == Some(true) {
            self.matrix(&name("down_inject"), rank + streams, wide);
        } else {
            self.matrix(&name("down"), rank, wide);
        }
        if fused == Some(false) {
            self.matrix(&name("inject"), streams, wide);
        }
        self.matrix(&name("up"), wide, rank);
    }

    /// Where the output reads the streams.
    fn hyper_head(&mut self, streams: usize) {
        self.matrix("output_hc_fn", streams, streams * D);
        self.floats("output_hc_base.weight", &[streams], 0.0, 0.5);
        self.floats("output_hc_scale.weight", &[1], 1.0, 0.3);
    }

    fn norms(&mut self, layer: usize, parts: &[&str]) {
        for part in parts {
            self.norm(&format!("blk.{layer}.{part}"), D);
        }
    }

    /// Latent attention's metadata.
    fn latent_meta(&mut self) {
        self.number("attention.q_lora_rank", Q_RANK)
            .number("attention.kv_lora_rank", RANK)
            .number("attention.key_length", RANK + ROTARY)
            .number("attention.value_length", RANK)
            .number("attention.key_length_mla", NOPE + ROTARY)
            .number("attention.value_length_mla", VALUE);
    }

    fn latent(&mut self, layer: usize, heads: usize) {
        let name = |part: &str| format!("blk.{layer}.{part}");
        self.matrix(&name("attn_q_a"), Q_RANK, D);
        self.norm(&name("attn_q_a_norm"), Q_RANK);
        self.matrix(&name("attn_q_b"), heads * (NOPE + ROTARY), Q_RANK);
        self.matrix(&name("attn_kv_a_mqa"), RANK + ROTARY, D);
        self.norm(&name("attn_kv_a_norm"), RANK);
        self.floats(&name("attn_k_b.weight"), &[NOPE, RANK, heads], 0.0, 0.6);
        self.floats(&name("attn_v_b.weight"), &[RANK, VALUE, heads], 0.0, 0.5);
        self.matrix(&name("attn_output"), D, heads * VALUE);
    }

    /// Gates on what latent attention puts out, and sinks.
    fn gates(&mut self, layer: usize, heads: usize) {
        self.matrix(&format!("blk.{layer}.attn_gate"), heads * VALUE, D);
        self.floats(
            &format!("blk.{layer}.attn_sinks.weight"),
            &[heads],
            0.0,
            1.0,
        );
    }

    fn index_meta(&mut self) {
        self.number("attention.indexer.head_count", INDEX_HEADS)
            .number("attention.indexer.key_length", INDEX_WIDTH)
            .number("attention.indexer.top_k", TOP);
    }

    /// What an indexer makes of a token to choose.
    fn index_queries(&mut self, layer: usize) {
        let name = |part: &str| format!("blk.{layer}.indexer.{part}");
        self.matrix(&name("attn_q_b"), INDEX_HEADS * INDEX_WIDTH, Q_RANK);
        self.matrix(&name("proj"), INDEX_HEADS, D);
    }

    /// What makes an indexer's keys, with biases in their norm or not.
    fn index_keys(&mut self, layer: usize, bias: bool) {
        let name = |part: &str| format!("blk.{layer}.indexer.{part}");
        self.matrix(&name("attn_k"), INDEX_WIDTH, D);
        self.norm(&name("k_norm"), INDEX_WIDTH);
        if bias {
            self.floats(&name("k_norm.bias"), &[INDEX_WIDTH], 0.0, 0.2);
        }
    }

    /// Delta attention's metadata, in the layers without key/value heads.
    fn delta_meta(&mut self, kv_heads: &[usize], bound: f32) {
        self.numbers("attention.head_count_kv", kv_heads)
            .number("ssm.conv_kernel", 3)
            .number("kda.head_dim", DELTA)
            .float("kda.gate_lower_bound", bound);
    }

    /// Kimi's delta attention. The map that decays are made by has two
    /// parts, the narrow side of which is `rank` wide. That of the output
    /// gates is `whole`, or like it.
    fn delta(&mut self, layer: usize, rank: usize, whole: bool) {
        let name = |part: &str| format!("blk.{layer}.{part}");
        let all = HEADS * DELTA;
        for part in ["q", "k", "v"] {
            self.matrix(&name(&format!("attn_{part}")), all, D);
            let conv = name(&format!("ssm_conv1d_{part}.weight"));
            self.floats(&conv, &[3, 1, all, 1], 0.2, 0.5);
        }
        self.matrix(&name("ssm_f_a"), rank, D);
        self.matrix(&name("ssm_f_b"), all, rank);
        if whole {
            self.matrix(&name("ssm_g"), all, D);
        } else {
            self.matrix(&name("ssm_g_a"), rank, D);
            self.matrix(&name("ssm_g_b"), all, rank);
        }
        self.matrix(&name("ssm_beta"), HEADS, D);
        self.floats(&name("ssm_a"), &[HEADS], -1.5, 0.4);
        self.floats(&name("ssm_dt.bias"), &[all], -1.0, 0.4);
        self.norm(&name("ssm_norm"), DELTA);
        self.matrix(&name("attn_output"), D, all);
    }

    /// The weights that half of a block reads, writes and mixes streams with,
    /// where these are the same for every token.
    fn constants(&mut self, name: &str, streams: usize) {
        self.floats(&format!("{name}read.weight"), &[streams], 0.4, 0.3);
        self.floats(&format!("{name}write.weight"), &[streams], 0.8, 0.4);
        self.floats(&format!("{name}mix.weight"), &[streams, streams], 0.0, 0.6);
    }

    /// Delta products. Their convolutions are one tensor.
    fn products(&mut self, layer: usize) {
        let name = |part: &str| format!("blk.{layer}.{part}");
        let (keys, values) = (PRODUCTS * DELTA, PRODUCTS * SLIM);
        self.matrix(&name("attn_q"), keys, D);
        self.matrix(&name("attn_k"), UPDATES * keys, D);
        self.matrix(&name("attn_v"), UPDATES * values, D);
        self.matrix(&name("attn_gate"), values, D);
        self.matrix(&name("attn_output"), D, values);
        let channels = keys + UPDATES * (keys + values);
        self.floats(&name("ssm_conv1d.weight"), &[3, channels], 0.2, 0.5);
        self.matrix(&name("ssm_alpha"), PRODUCTS, D);
        self.matrix(&name("ssm_beta"), UPDATES * PRODUCTS, D);
        self.floats(&name("ssm_a.weight"), &[PRODUCTS], -1.0, 0.4);
        self.floats(&name("ssm_dt.bias"), &[PRODUCTS], -1.0, 0.4);
        self.norm(&name("ssm_norm"), values);
    }

    /// Attention whose heads share a key and a value, and its indexer.
    fn shared_keys(&mut self, layer: usize) {
        let name = |part: &str| format!("blk.{layer}.{part}");
        for (part, width) in [("q", D), ("k", D / HEADS), ("v", D / HEADS)] {
            self.matrix(&name(&format!("attn_{part}")), width, D);
        }
        self.matrix(&name("attn_output"), D, D);
        self.matrix(&name("indexer.attn_q_b"), INDEX_HEADS * INDEX_WIDTH, D);
        self.matrix(&name("indexer.proj"), INDEX_HEADS, D);
        self.norm(&name("indexer.q_norm"), D);
        self.floats(&name("indexer.q_norm.bias"), &[D], 0.0, 0.2);
        self.index_keys(layer, true);
    }

    /// Experts without gates in a narrower space, a norm for what goes into
    /// it, and a shared one that reads the hidden state itself.
    fn latent_experts(&mut self, layer: usize) {
        let (name, latent) = (|part: &str| format!("blk.{layer}.{part}"), 20);
        self.norms(layer, &["ffn_pre_exp_norm"]);
        self.matrix(&name("ffn_gate_inp"), EXPERTS, D);
        self.floats(&name("exp_probs_b.bias"), &[EXPERTS], 0.0, 0.3);
        self.matrix(&name("ffn_latent_down"), latent, D);
        self.matrix(&name("ffn_latent_up"), D, latent);
        self.norm(&name("ffn_routed_norm"), latent);
        for (part, dims) in [
            ("up", [latent, 16, EXPERTS]),
            ("down", [16, latent, EXPERTS]),
        ] {
            self.floats(&name(&format!("ffn_{part}_exps.weight")), &dims, 0.0, 0.9);
        }
        self.matrix(&name("ffn_up_shexp"), 16, D);
        self.matrix(&name("ffn_down_shexp"), D, 16);
    }

    fn network(&mut self, layer: usize) {
        let name = |part: &str| format!("blk.{layer}.ffn_{part}");
        self.matrix(&name("gate"), 24, D);
        self.matrix(&name("up"), 24, D);
        self.matrix(&name("down"), D, 24);
    }

    /// Experts that read and write `width` channels, and a shared one.
    fn experts(&mut self, layer: usize, width: usize, bias: bool) {
        let name = |part: &str| format!("blk.{layer}.{part}");
        self.matrix(&name("ffn_gate_inp"), EXPERTS, D);
        if bias {
            self.floats(&name("exp_probs_b.bias"), &[EXPERTS], 0.0, 0.3);
        }
        if width != D {
            self.matrix(&name("ffn_routed_down"), width, D);
            self.matrix(&name("ffn_routed_up"), D, width);
        }
        for (part, dims) in [
            ("gate", [width, 16, EXPERTS]),
            ("up", [width, 16, EXPERTS]),
            ("down", [16, width, EXPERTS]),
        ] {
            self.floats(&name(&format!("ffn_{part}_exps.weight")), &dims, 0.0, 0.4);
        }
        self.matrix(&name("ffn_gate_shexp"), 20, D);
        self.matrix(&name("ffn_up_shexp"), 20, D);
        self.matrix(&name("ffn_down_shexp"), D, 20);
    }

    /// A table of n-grams of up to three tokens, for `layers`.
    fn engram_meta(&mut self, layers: &[usize]) {
        let (columns, width) = (4, 6);
        let count = layers.len() * columns;
        let sizes: Vec<u64> = (0..count as u64).map(|index| 7 + 2 * index).collect();
        let offsets = (0..count)
            .map(|index| sizes[..index].iter().sum())
            .collect();
        let rows: u64 = sizes.iter().sum();
        let factors = (0..layers.len() * 3).map(|_| self.rng.next() | 1).collect();
        let map: Vec<usize> = (0..VOCAB).map(|token| token * 3 % 25).collect();
        self.numbers("ple.layers", layers)
            .number("ple.ngram_size", 3)
            .number("ple.heads_per_ngram", 2)
            .number("embedding_length_per_layer_input", width)
            .set("ple.layer_multipliers", Meta::Long(factors))
            .set("ple.head_offsets", Meta::Long(offsets))
            .set("ple.head_vocab_sizes", Meta::Long(sizes))
            .number("engram.pad_token_id", 4)
            .numbers("engram.token_map", &map);
        self.floats(
            "per_layer_token_embd.weight",
            &[width, rows as usize],
            0.0,
            1.0,
        );
    }

    fn engram(&mut self, layer: usize, streams: usize, normalized: bool) {
        let name = |part: &str| format!("blk.{layer}.engram_{part}");
        self.matrix(&name("kv"), D * (streams + 1), 24);
        self.floats(&name("gate.weight"), &[D, streams], 0.0, 1.0);
        if normalized {
            self.floats(&name("kv_b.weight"), &[D, streams + 1], 0.0, 0.2);
            self.floats(&name("lookup_norm.weight"), &[6, 4], 1.0, 0.3);
            self.floats(&name("pre_gamma.weight"), &[D], 0.5, 0.3);
            self.floats(&name("hc_scale.weight"), &[D, streams], 0.0, 0.3);
        }
    }

    /// DeepSeek V4's metadata, for blocks of these sizes.
    fn compress_meta(&mut self, ratios: &[usize]) {
        self.index_meta();
        self.number("attention.key_length", HEAD)
            .number("attention.value_length", HEAD)
            .number("attention.q_lora_rank", Q_RANK)
            .number("attention.sliding_window", 6)
            .numbers("attention.compress_ratios", ratios)
            .float("attention.compress_rope_freq_base", 900.0)
            .number("attention.output_group_count", GROUPS)
            .number("attention.output_lora_rank", NARROW)
            .number("hyper_connection.count", 4)
            .number("hyper_connection.sinkhorn_iterations", 3)
            .number("expert_gating_func", 4)
            .set("swiglu_clamp_exp", Meta::Floats(vec![0.5; ratios.len()]));
    }

    fn compressed(&mut self, layer: usize) {
        let name = |part: &str| format!("blk.{layer}.{part}");
        self.matrix(&name("attn_q_a"), Q_RANK, D);
        self.norm(&name("attn_q_a_norm"), Q_RANK);
        self.matrix(&name("attn_q_b"), HEADS * HEAD, Q_RANK);
        self.matrix(&name("attn_kv"), HEAD, D);
        self.norm(&name("attn_kv_a_norm"), HEAD);
        self.floats(&name("attn_sinks.weight"), &[HEADS], 0.0, 1.0);
        let group = HEADS / GROUPS * HEAD;
        self.matrix(&name("attn_output_a"), GROUPS * NARROW, group);
        self.matrix(&name("attn_output_b"), D, GROUPS * NARROW);
    }

    /// What makes rows `width` wide for blocks of `ratio`.
    fn compressor(&mut self, name: &str, width: usize, ratio: usize) {
        let inputs = if ratio == 4 { 2 * width } else { width };
        self.matrix(&format!("{name}_kv"), inputs, D);
        self.matrix(&format!("{name}_gate"), inputs, D);
        self.floats(&format!("{name}_ape.weight"), &[inputs, ratio], 0.0, 0.8);
        self.norm(&format!("{name}_norm"), width);
    }
}

/// Latent attention between streams that mix.
fn xing() -> Tiny {
    let mut maker = Maker::new("xing4_0", 3, 11);
    maker.latent_meta();
    maker
        .number("hyper_connection.count", 4)
        .number("hyper_connection.sinkhorn_iterations", 5)
        .set("expert_weights_norm", Meta::Flag(false));
    for layer in 0..3 {
        maker.norms(layer, &["attn_norm", "ffn_norm"]);
        maker.latent(layer, HEADS);
        maker.hyper(layer, 4, 16);
        match layer {
            0 => maker.network(layer),
            _ => maker.experts(layer, D, true),
        }
    }
    maker.tiny
}

/// Gated latent attention between streams that do not mix. `index` says
/// which layers have an indexer.
fn hy4(layers: usize, streams: usize, index: &[bool]) -> Tiny {
    let mut maker = Maker::new("hy_v4", layers, 12);
    maker.latent_meta();
    maker
        .number("hyper_connection.count", streams)
        .float("hyper_connection.magnitude", 1.5)
        .number("expert_gating_func", 2)
        .set("swiglu_clamp_exp", Meta::Floats(vec![0.5; layers]));
    maker.hyper_head(streams);
    if !index.is_empty() {
        maker.index_meta();
        maker.set("attention.indexer.types", Meta::Flags(index.to_vec()));
    }
    for layer in 0..layers {
        maker.norms(layer, &["attn_norm", "ffn_norm"]);
        maker.latent(layer, HEADS);
        maker.gates(layer, HEADS);
        maker.hyper(layer, streams, 0);
        if index.get(layer) == Some(&true) {
            maker.index_queries(layer);
            maker.index_keys(layer, true);
        }
        match layer {
            0 => maker.network(layer),
            _ => maker.experts(layer, D, true),
        }
    }
    maker.tiny
}

/// Hy 4 Flash: windows, blocks of three positions that an indexer chooses,
/// a table of n-grams, and experts in a smaller space.
fn flash() -> Tiny {
    let windows = [false, true, false, false];
    let (layers, streams) = (windows.len(), 3);
    let mut maker = Maker::new("hy_v4_flash", layers, 13);
    maker.latent_meta();
    maker.index_meta();
    let heads = windows.map(|window| if window { 6 } else { HEADS });
    maker
        .number("hyper_connection.count", streams)
        .float("hyper_connection.magnitude", 1.5)
        .number("expert_gating_func", 2)
        .set("swiglu_clamp_exp", Meta::Floats(vec![0.5; layers]))
        .numbers("attention.head_count", &heads)
        .number("attention.sliding_window", 5)
        .set(
            "attention.sliding_window_pattern",
            Meta::Flags(windows.to_vec()),
        )
        .float("rope.freq_base_swa", 500.0)
        .set(
            "attention.indexer.types",
            Meta::Flags(windows.map(|w| !w).to_vec()),
        )
        .number("attention.indexer.top_k", 12)
        .number("attention.indexer.kpool", 3)
        .set("attention.indexer.kpool_select_tail", Meta::Flag(true));
    maker.hyper_head(streams);
    maker.engram_meta(&[1, 3]);
    for (layer, window) in windows.into_iter().enumerate() {
        let norms = [
            "attn_norm",
            "ffn_norm",
            "post_attention_norm",
            "post_ffw_norm",
        ];
        maker.norms(layer, &norms);
        maker.latent(layer, heads[layer]);
        maker.gates(layer, heads[layer]);
        maker.hyper(layer, streams, 0);
        if !window {
            maker.index_queries(layer);
            maker.index_keys(layer, false);
            let name = |part: &str| format!("blk.{layer}.{part}");
            maker.matrix(&name("indexer_compressor_value"), INDEX_WIDTH, INDEX_WIDTH);
            maker.matrix(&name("indexer_compressor_gate"), INDEX_WIDTH, INDEX_WIDTH);
            let places = [INDEX_WIDTH, 3];
            maker.floats(&name("indexer_compressor_ape.weight"), &places, 0.0, 0.8);
            maker.norm(&name("indexer_compressor_norm"), INDEX_WIDTH);
        }
        if matches!(layer, 1 | 3) {
            maker.engram(layer, streams, true);
        }
        match layer {
            0 => maker.network(layer),
            _ => maker.experts(layer, 20, true),
        }
    }
    maker.tiny
}

/// DeepSeek V4, with blocks of these sizes. The tokens name the experts of
/// the first `hashed` layers.
fn v4(ratios: &[usize], hashed: usize) -> Tiny {
    let mut maker = Maker::new("deepseek4", ratios.len(), 14);
    maker.compress_meta(ratios);
    maker.number("hash_layer_count", hashed);
    maker.hyper_head(4);
    for (layer, &ratio) in ratios.iter().enumerate() {
        maker.norms(layer, &["attn_norm", "ffn_norm"]);
        maker.compressed(layer);
        maker.hyper(layer, 4, 16);
        if ratio > 0 {
            maker.compressor(&format!("blk.{layer}.attn_compressor"), HEAD, ratio);
        }
        if ratio == 4 {
            maker.index_queries(layer);
            let name = format!("blk.{layer}.indexer_compressor");
            maker.compressor(&name, INDEX_WIDTH, ratio);
        }
        maker.experts(layer, D, layer >= hashed);
        if layer < hashed {
            let experts = (0..2 * VOCAB).map(|_| (maker.rng.next() % EXPERTS as u64) as i32);
            let table = Tensor {
                data: Data::Ints(experts.collect()),
                dims: vec![2, VOCAB],
            };
            let name = format!("blk.{layer}.ffn_gate_tid2eid.weight");
            maker.tiny.tensors.insert(name, table);
        }
    }
    maker.tiny
}

/// DeepSeek V4.1, whose layers share rows for blocks of two positions and of
/// one, and choices of them. The choice of layer 3 limits that of layer 5.
fn v41() -> Tiny {
    let (ratios, makers, choosers) = ([0, 2, 2, 1, 1, 1], [1, 3], [1, 2, 3, 5]);
    let mut maker = Maker::new("deepseek41", ratios.len(), 15);
    maker.compress_meta(&ratios);
    maker
        .numbers("attention.kv_source_layers", &makers)
        .numbers("attention.indexer.source_layers", &choosers)
        .number("attention.indexer.candidate_source_layer", 3)
        .number("attention.indexer.candidate_block_size", 3)
        .number("attention.indexer.candidate_top_k_blocks", 4);
    maker.engram_meta(&[2, 4]);
    for (layer, ratio) in ratios.into_iter().enumerate() {
        maker.norms(layer, &["attn_norm", "ffn_norm"]);
        maker.compressed(layer);
        maker.hyper(layer, 4, 16);
        let name = |part: &str| format!("blk.{layer}.{part}");
        if makers.contains(&layer) {
            maker.matrix(&name("attn_compressor_kv"), HEAD, D);
            if ratio > 1 {
                maker.matrix(&name("attn_compressor_gate"), HEAD, D);
            }
            maker.norm(&name("attn_compressor_norm"), HEAD);
            maker.matrix(&name("indexer.attn_k"), INDEX_WIDTH, HEAD);
            maker.norm(&name("indexer.k_norm"), INDEX_WIDTH);
        }
        if choosers.contains(&layer) {
            maker.index_queries(layer);
        }
        if matches!(layer, 2 | 4) {
            maker.engram(layer, 4, false);
        }
        maker.experts(layer, D, true);
    }
    maker.tiny
}

/// Kimi K3: delta attention and latent attention in groups of blocks, which
/// keep residual streams. K3.1 has an indexer, that of layer 1, which serves
/// layer 3 as well.
fn k3(arch: &'static str) -> Tiny {
    let kv_heads = [0, 1, 0, 1, 0];
    let layers = kv_heads.len();
    let mut maker = Maker::new(arch, layers, 16);
    let indexed = arch == "kimi-k31";
    if indexed {
        maker.index_meta();
        let types = Meta::Flags(vec![false, true, false, false, false]);
        maker.set("attention.indexer.types", types);
    }
    maker.latent_meta();
    maker.delta_meta(&kv_heads, -4.0);
    maker
        .number("expert_gating_func", 2)
        .number("attn_res.block_size", 2)
        .float("activation.situ_beta", 1.5)
        .float("activation.situ_linear_beta", 2.0);
    maker.floats("output_res_score.weight", &[D], 0.0, 0.3);
    for (layer, kv_heads) in kv_heads.into_iter().enumerate() {
        maker.norms(layer, &["attn_norm", "ffn_norm"]);
        for half in ["attn", "ffn"] {
            let name = format!("blk.{layer}.{half}_res_score.weight");
            maker.floats(&name, &[D], 0.0, 0.3);
        }
        match kv_heads {
            0 => maker.delta(layer, DELTA, true),
            _ => {
                maker.latent(layer, HEADS);
                maker.matrix(&format!("blk.{layer}.attn_gate"), HEADS * VALUE, D);
            }
        }
        if indexed && layer == 1 {
            maker.index_queries(layer);
            maker.index_keys(layer, true);
        }
        match layer {
            0 => maker.network(layer),
            _ => {
                maker.experts(layer, 20, true);
                maker.norm(&format!("blk.{layer}.ffn_routed_norm"), 20);
            }
        }
    }
    maker.tiny
}

/// Raon 1: delta attention that writes by a gate of its own, and latent
/// attention, between three streams. The decays have a bound below zero, or
/// none.
fn raon1(bound: f32) -> Tiny {
    let kv_heads = [0, 1, 0];
    let mut maker = Maker::new("raon1", kv_heads.len(), 17);
    maker.latent_meta();
    maker.delta_meta(&kv_heads, bound);
    maker
        .number("expert_gating_func", 2)
        .number("ssm.time_step_rank", 5)
        .float("attention.latent_norm_rms_epsilon", 0.01)
        .number("hyper_connection.count", 3)
        .float("hyper_connection.magnitude", 1.5)
        .float("activation.situ_beta", 1.5)
        .float("activation.situ_linear_beta", 2.0);
    if bound == 0.0 {
        maker.tiny.meta.remove("raon1.kda.gate_lower_bound");
    }
    for (layer, kv_heads) in kv_heads.into_iter().enumerate() {
        maker.norms(layer, &["attn_norm", "ffn_norm"]);
        maker.hyper(layer, 3, 4);
        match kv_heads {
            0 => {
                maker.delta(layer, 5, true);
                maker.matrix(&format!("blk.{layer}.ssm_rda"), HEADS, D);
            }
            _ => {
                maker.latent(layer, HEADS);
                maker.matrix(&format!("blk.{layer}.attn_gate"), HEADS * VALUE, D);
            }
        }
        match layer {
            0 => maker.network(layer),
            _ => maker.experts(layer, D, true),
        }
    }
    maker.tiny
}

/// GLM 5 Next: delta attention, and latent attention to the blocks of three
/// positions that an indexer chooses, between streams that mix. The indexer
/// of layer 1 serves layer 3 as well.
fn glm5() -> Tiny {
    let kv_heads = [0, 1, 0, 1];
    let layers = kv_heads.len();
    let mut maker = Maker::new("glm5-next", layers, 18);
    maker.latent_meta();
    maker.delta_meta(&kv_heads, -4.0);
    maker.index_meta();
    maker
        .number("attention.indexer.top_k", 12)
        .number("attention.indexer.kpool", 3)
        .set("attention.indexer.kpool_select_tail", Meta::Flag(true))
        .set(
            "attention.indexer.types",
            Meta::Flags((0..layers).map(|layer| layer < 2).collect()),
        )
        .float("attention.layer_norm_epsilon", EPS as f32)
        .number("expert_gating_func", 2)
        .set("swiglu_clamp_exp", Meta::Floats(vec![0.5; layers]))
        .number("hyper_connection.count", 4)
        .number("hyper_connection.sinkhorn_iterations", 3);
    for (layer, kv_heads) in kv_heads.into_iter().enumerate() {
        maker.norms(layer, &["attn_norm", "ffn_norm"]);
        maker.hyper(layer, 4, 16);
        match kv_heads {
            0 => maker.delta(layer, DELTA, false),
            _ => maker.latent(layer, HEADS),
        }
        if layer == 1 {
            maker.index_queries(layer);
            maker.index_keys(layer, true);
            let name = |part: &str| format!("blk.{layer}.indexer_compressor_{part}");
            maker.matrix(&name("gate"), INDEX_WIDTH, D);
            maker.floats(&name("ape.weight"), &[INDEX_WIDTH, 3], 0.0, 0.8);
        }
        match layer {
            0 => maker.network(layer),
            _ => maker.experts(layer, D, true),
        }
    }
    maker.tiny
}

/// Qwen 4 Exp: gated delta nets, and attention to the blocks of three
/// positions that an indexer chooses, between streams that are read channel
/// by channel. One of the delta nets has a table of n-grams in front of it.
/// Maps that read the same are `fused` or apart.
fn qwen4(fused: bool) -> Tiny {
    let (recurrent, streams, rank) = ([true, true, false, true], 3, 5);
    let mut maker = Maker::new("qwen4exp", recurrent.len(), 19);
    maker.tiny.tensors.remove("output_norm.weight");
    maker.index_meta();
    maker.engram_meta(&[1]);
    maker.tiny.meta.remove("qwen4exp.engram.token_map");
    maker
        .number("attention.head_count_kv", 2)
        .number("attention.key_length", HEAD)
        .number("attention.value_length", HEAD)
        .number("attention.indexer.top_k", 12)
        .set(
            "attention.recurrent_layers",
            Meta::Flags(recurrent.to_vec()),
        )
        .numbers("attention.compress_ratios", &[0, 0, 3, 0])
        .number("ssm.conv_kernel", 3)
        .number("ssm.inner_size", HEADS * DELTA)
        .number("ssm.state_size", DELTA)
        .number("ssm.time_step_rank", HEADS)
        .number("ssm.group_count", 2)
        .number("hyper_connection.count", streams)
        .number("hyper_connection.low_rank", rank)
        .number("ple.conv_kernel", 2)
        .number("ple.eos_token_id", 4);
    maker.floats("per_layer_token_embd.scale", &[1], 0.6, 0.0);
    maker.channels("output_hc", streams, rank, None);
    for (layer, recurrent) in recurrent.into_iter().enumerate() {
        let name = |part: &str| format!("blk.{layer}.{part}");
        for half in ["hc_attn", "hc_ffn"] {
            maker.channels(&name(half), streams, rank, Some(fused));
        }
        maker.experts(layer, D, false);
        maker.floats(&name("ffn_gate_inp_shexp.weight"), &[D], 0.0, 0.4);
        if !recurrent {
            maker.matrix(&name("attn_q"), 2 * HEADS * HEAD, D);
            maker.matrix(&name("attn_k"), 2 * HEAD, D);
            maker.matrix(&name("attn_v"), 2 * HEAD, D);
            maker.matrix(&name("attn_output"), D, HEADS * HEAD);
            maker.matrix(&name("indexer.q_proj"), INDEX_HEADS * INDEX_WIDTH, D);
            maker.matrix(&name("indexer.k_proj"), INDEX_WIDTH, D);
            for (part, width) in [("attn", HEAD), ("indexer.", INDEX_WIDTH)] {
                let part = part.replace("attn", "attn_");
                maker.norm(&name(&format!("{part}q_norm")), width);
                maker.norm(&name(&format!("{part}k_norm")), width);
            }
            continue;
        }
        let (values, channels) = (HEADS * DELTA, (2 * 2 + HEADS) * DELTA);
        if fused {
            maker.matrix(&name("attn_qkv_gate"), channels + values, D);
            maker.matrix(&name("ssm_beta_alpha"), 2 * HEADS, D);
        } else {
            maker.matrix(&name("attn_qkv"), channels, D);
            maker.matrix(&name("attn_gate"), values, D);
            maker.matrix(&name("ssm_beta"), HEADS, D);
            maker.matrix(&name("ssm_alpha"), HEADS, D);
        }
        maker.floats(&name("ssm_conv1d.weight"), &[3, channels], 0.2, 0.5);
        maker.floats(&name("ssm_a"), &[HEADS], -1.5, 0.4);
        maker.floats(&name("ssm_dt.bias"), &[HEADS], -1.0, 0.4);
        maker.norm(&name("ssm_norm"), DELTA);
        maker.matrix(&name("ssm_out"), D, values);
    }
    maker.matrix("blk.1.ple_key", streams * D, 24);
    maker.matrix("blk.1.ple_value", D, 24);
    for part in ["key", "query", "conv"] {
        let name = format!("blk.1.ple_norm_{part}.weight");
        maker.floats(&name, &[D, streams], 1.0, 0.4);
    }
    maker.floats("blk.1.ple_conv1d.weight", &[2, streams * D], 0.0, 0.8);
    maker.tiny
}

/// NemoChonk: delta products, and attention without positions to what an
/// indexer chooses, between three streams whose weights are constants. A block
/// ends with a network, with experts that read the streams as they were before
/// it, or without either. The router's bias goes to its scores or to what they
/// are made of (`space`), and the decays may have a `floor`.
fn nemochonk(space: &'static str, floor: f32) -> Tiny {
    let blocks = [(0, "network"), (1, "experts"), (0, "experts"), (1, "")];
    let kv_heads: Vec<usize> = blocks.iter().map(|block| block.0).collect();
    let mut maker = Maker::new("nemochonk", blocks.len(), 20);
    maker.index_meta();
    maker
        .numbers("attention.head_count_kv", &kv_heads)
        .number("ssm.conv_kernel", 3)
        .number("ssm.group_count", PRODUCTS)
        .number("ssm.time_step_rank", PRODUCTS)
        .number("ssm.state_size", DELTA)
        .number("ssm.inner_size", PRODUCTS * SLIM)
        .number("hyper_connection.count", 3)
        .number("expert_gating_func", 2)
        .set("router_bias_space", Meta::Text(space))
        .float("attention.layer_norm_epsilon", LAYER_EPS as f32);
    if floor != 0.0 {
        maker.float("ssm.decay_min", floor);
    }
    maker.floats("hc_head_read.weight", &[3], 0.4, 0.3);
    for (layer, (kv_heads, second)) in blocks.into_iter().enumerate() {
        let name = |part: &str| format!("blk.{layer}.{part}");
        maker.norms(layer, &["attn_norm"]);
        maker.constants(&name("hc_attn_"), 3);
        match kv_heads {
            0 => maker.products(layer),
            _ => maker.shared_keys(layer),
        }
        if second.is_empty() {
            continue;
        }
        maker.norms(layer, &["ffn_norm"]);
        maker.constants(&name("hc_ffn_"), 3);
        if second == "network" {
            maker.matrix(&name("ffn_up"), 24, D);
            maker.matrix(&name("ffn_down"), D, 24);
            continue;
        }
        maker.floats(&name("hc_moe_read.weight"), &[3], 0.4, 0.3);
        maker.latent_experts(layer);
    }
    maker.tiny
}

/// The same with a block that predicts the token after the next one, whose
/// residual stream is a single one. Its experts read what comes into it through
/// a norm (`early`), or else what the network reads.
fn predicting(early: bool) -> Tiny {
    let tiny = nemochonk("logit", 0.0);
    let layer = tiny.layers;
    let mut maker = Maker { tiny, rng: Rng(21) };
    maker
        .number("block_count", layer + 1)
        .number("nextn_predict_layers", 1)
        .numbers("attention.head_count_kv", &[0, 1, 0, 1, 1]);
    maker.norms(layer, &["attn_norm", "ffn_norm", "nextn.shared_head_norm"]);
    maker.norms(layer, &["nextn.enorm", "nextn.hnorm"]);
    maker.matrix(&format!("blk.{layer}.nextn.eh_proj"), D, 2 * D);
    maker.shared_keys(layer);
    maker.latent_experts(layer);
    if !early {
        let norm = format!("blk.{layer}.ffn_pre_exp_norm.weight");
        maker.tiny.tensors.remove(&norm);
    }
    maker.tiny
}

/// One model of each kind, and how many tokens it takes to use all of it.
fn kinds() -> Vec<(Tiny, usize)> {
    vec![
        (xing(), 20),
        (hy4(3, 4, &[]), 20),
        (hy4(3, 3, &[true, false, true]), 24),
        (flash(), 40),
        (v4(&[4, 0, 128, 4], 2), 140),
        (v41(), 40),
        (k3("kimi-k3"), 24),
        (k3("kimi-k31"), 24),
        (raon1(-4.0), 24),
        (raon1(0.0), 24),
        (glm5(), 40),
        (qwen4(true), 40),
        (qwen4(false), 40),
        (nemochonk("logit", 0.0), 24),
        (nemochonk("score", -0.3), 24),
    ]
}

impl Tiny {
    /// The bytes of its file.
    fn file(&self) -> Vec<u8> {
        self.file_ending_with("")
    }

    /// The same with the tensor `last` at the end.
    fn file_ending_with(&self, last: &str) -> Vec<u8> {
        let mut builder = Builder::new();
        builder.string("general.architecture", self.arch);
        for (key, value) in &self.meta {
            match value {
                Meta::Number(value) => builder.u32(key, *value),
                Meta::Float(value) => builder.f32(key, *value),
                Meta::Flag(value) => builder.bool(key, *value),
                Meta::Text(value) => builder.string(key, value),
                Meta::Numbers(values) => builder.i32s(key, values),
                Meta::Floats(values) => builder.f32s(key, values),
                Meta::Long(values) => builder.u64s(key, values),
                Meta::Flags(values) => builder.bools(key, values),
            };
        }
        let texts: Vec<String> = (0..VOCAB).map(|id| format!("w{id}")).collect();
        let texts: Vec<&[u8]> = texts.iter().map(|text| text.as_bytes()).collect();
        builder
            .string("tokenizer.ggml.model", "llama")
            .strings("tokenizer.ggml.tokens", &texts)
            .f32s("tokenizer.ggml.scores", &[0.0; VOCAB])
            .i32s("tokenizer.ggml.token_type", &[1; VOCAB]);
        let others = self.tensors.iter().filter(|(name, _)| *name != last);
        for (name, tensor) in others.chain(self.tensors.get_key_value(last)) {
            let dims: Vec<u64> = tensor.dims.iter().map(|&dim| dim as u64).collect();
            match &tensor.data {
                Data::Floats(data) => builder.tensor_f32(name, &dims, data),
                Data::Bytes(data) => builder.tensor(name, &dims, 43, data.clone()),
                Data::Ints(data) => {
                    let data = data.iter().flat_map(|value| value.to_le_bytes());
                    builder.tensor(name, &dims, 26, data.collect())
                }
            };
        }
        builder.build()
    }

    fn load(&self) -> Arc<Model> {
        Arc::new(Model::from_bytes(self.file()).expect("the model loads"))
    }

    /// A number of its metadata, zero where it has none.
    fn number(&self, key: &str) -> f64 {
        match self.meta.get(&format!("{}.{key}", self.arch)) {
            Some(Meta::Number(value)) => *value as f64,
            Some(Meta::Float(value)) => *value as f64,
            Some(Meta::Flag(value)) => f64::from(u8::from(*value)),
            _ => 0.0,
        }
    }

    /// Element `index` of an array of its metadata.
    fn numbers(&self, key: &str) -> Vec<u64> {
        match self.meta.get(&format!("{}.{key}", self.arch)) {
            Some(Meta::Numbers(values)) => values.iter().map(|&value| value as u64).collect(),
            Some(Meta::Long(values)) => values.clone(),
            Some(Meta::Flags(values)) => values.iter().map(|&flag| u64::from(flag)).collect(),
            _ => Vec::new(),
        }
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn has_key(&self, key: &str) -> bool {
        self.meta.contains_key(&format!("{}.{key}", self.arch))
    }

    /// The floats of a tensor.
    fn tensor(&self, name: &str) -> Vec<f64> {
        match self.tensors.get(name).map(|tensor| &tensor.data) {
            Some(Data::Floats(data)) => data.iter().map(|&value| value as f64).collect(),
            Some(Data::Bytes(data)) => {
                let bytes = data.iter();
                bytes.map(|&byte| e4m3_to_f32(byte) as f64).collect()
            }
            _ => panic!("no floats in {name}"),
        }
    }

    /// Matrix `number` of those in `name`, times `x`.
    fn times(&self, name: &str, number: usize, x: &[f64]) -> Vec<f64> {
        let name = format!("{name}.weight");
        let (dims, data) = (&self.tensors[&name].dims, self.tensor(&name));
        assert_eq!(dims[0], x.len(), "{name}");
        let rows = dims[1];
        data[number * rows * dims[0]..(number + 1) * rows * dims[0]]
            .chunks_exact(dims[0])
            .map(|row| dot(row, x))
            .collect()
    }

    /// An RMS norm with the gains in `name`.
    fn norm(&self, name: &str, x: &[f64]) -> Vec<f64> {
        rms_norm(x, &self.tensor(&format!("{name}.weight")), EPS)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn rms_norm(x: &[f64], gains: &[f64], eps: f64) -> Vec<f64> {
    let size = (dot(x, x) / x.len() as f64 + eps).sqrt();
    x.iter()
        .zip(gains)
        .map(|(x, gain)| x / size * gain)
        .collect()
}

/// The same without gains.
fn unit(x: &[f64], eps: f64) -> Vec<f64> {
    rms_norm(x, &vec![1.0; x.len()], eps)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn softmax(scores: &mut [f64]) {
    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    scores
        .iter_mut()
        .for_each(|score| *score = (*score - top).exp());
    let sum: f64 = scores.iter().sum();
    scores.iter_mut().for_each(|score| *score /= sum);
}

/// Rotates the last [`ROTARY`] channels of `x`, by a position or back by it.
/// Models without rotation have a base of zero.
fn rotated(x: &[f64], position: f64, base: f64) -> Vec<f64> {
    let mut out = x.to_vec();
    if base == 0.0 {
        return out;
    }
    let still = x.len() - ROTARY;
    for pair in 0..ROTARY / 2 {
        let angle = position * base.powf(-2.0 * pair as f64 / ROTARY as f64);
        let (a, b) = (x[still + 2 * pair], x[still + 2 * pair + 1]);
        out[still + 2 * pair] = a * angle.cos() - b * angle.sin();
        out[still + 2 * pair + 1] = a * angle.sin() + b * angle.cos();
    }
    out
}

/// Rotates the first [`ROTARY`] channels of `x`, of which each half pairs up
/// with the other.
fn turned_halves(x: &[f64], position: f64, base: f64) -> Vec<f64> {
    let (mut out, half) = (x.to_vec(), ROTARY / 2);
    for pair in 0..half {
        let angle = position * base.powf(-2.0 * pair as f64 / ROTARY as f64);
        let (a, b) = (x[pair], x[half + pair]);
        out[pair] = a * angle.cos() - b * angle.sin();
        out[half + pair] = a * angle.sin() + b * angle.cos();
    }
    out
}

/// The numbers of the best `top` of `scores`, in order. Of equal ones the
/// first are better.
fn best(scores: &[f64], top: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(top);
    order.sort();
    order
}

/// Rows of vectors, one per token.
type Rows = Vec<Vec<f64>>;

/// The logits after the last of `tokens`.
fn oracle(m: &Tiny, tokens: &[u32]) -> Vec<f64> {
    Oracle::new(m, tokens).run()
}

struct Oracle<'a> {
    m: &'a Tiny,
    tokens: &'a [u32],
    /// What the last indexer chose for every token.
    chosen: Vec<Vec<usize>>,
    /// The last rows for blocks that were made, and their index keys.
    rows: Rows,
    keys: Rows,
    /// The rows that later choices are limited to.
    stretches: Vec<Vec<usize>>,
}

/// The weights that a half of a block reads, writes and mixes streams with.
struct Mixes {
    read: Vec<f64>,
    write: Vec<f64>,
    /// How much of each stream each one becomes, by the target and the
    /// source. `None` where streams keep what they have.
    mix: Option<Vec<Vec<f64>>>,
}

impl<'a> Oracle<'a> {
    fn new(m: &'a Tiny, tokens: &'a [u32]) -> Oracle<'a> {
        Oracle {
            m,
            tokens,
            chosen: Vec::new(),
            rows: Vec::new(),
            keys: Vec::new(),
            stretches: Vec::new(),
        }
    }

    fn run(&mut self) -> Vec<f64> {
        let m = self.m;
        if m.has("output_res_score.weight") {
            return self.run_groups();
        }
        if m.has("output_hc_up.weight") {
            return self.run_channels();
        }
        if m.has("hc_head_read.weight") {
            let hidden = self.run_constants();
            return m.times("output", 0, hidden.last().expect("some tokens"));
        }
        let n = m.number("hyper_connection.count") as usize;
        let embedded = m.tensor("token_embd.weight");
        let mut x: Vec<Rows> = self
            .tokens
            .iter()
            .map(|&token| vec![embedded[token as usize * D..][..D].to_vec(); n])
            .collect();
        let last = m.arch == "deepseek41";
        let mut first = vec![0.0; n];
        first[0] = 1.0;
        let mut lagged = vec![first; x.len()];
        for layer in 0..m.layers {
            self.engram(layer, &mut x);
            for half in ["attn", "ffn"] {
                let name = format!("blk.{layer}.hc_{half}");
                let mixes: Vec<Mixes> =
                    x.iter().map(|streams| self.mixes(&name, streams)).collect();
                let h: Rows = (0..x.len())
                    .map(|t| {
                        let read = if last { &lagged[t] } else { &mixes[t].read };
                        let h = gathered(&x[t], read);
                        m.norm(&format!("blk.{layer}.{half}_norm"), &h)
                    })
                    .collect();
                if last {
                    lagged = mixes.iter().map(|mixes| mixes.read.clone()).collect();
                }
                let mut out = match half {
                    "attn" => self.attention(layer, &h),
                    _ => self.networks(layer, &h),
                };
                let post = match half {
                    "attn" => format!("blk.{layer}.post_attention_norm"),
                    _ => format!("blk.{layer}.post_ffw_norm"),
                };
                if m.has(&format!("{post}.weight")) {
                    out = out.iter().map(|row| m.norm(&post, row)).collect();
                }
                for ((streams, mixes), out) in x.iter_mut().zip(&mixes).zip(&out) {
                    *streams = joined(streams, mixes, out);
                }
            }
        }
        let streams = x.last().expect("some tokens");
        let weights = if last {
            lagged.pop().unwrap()
        } else if m.has("output_hc_fn.weight") {
            self.mixes("output_hc", streams).read
        } else {
            vec![1.0 / n as f64; n]
        };
        let hidden = m.norm("output_norm", &gathered(streams, &weights));
        m.times("output", 0, &hidden)
    }

    /// Kimi K3, whose blocks read the streams that groups before them kept.
    fn run_groups(&mut self) -> Vec<f64> {
        let m = self.m;
        let embedded = m.tensor("token_embd.weight");
        let rows = self.tokens.iter();
        let mut x: Rows = rows
            .map(|&token| embedded[token as usize * D..][..D].to_vec())
            .collect();
        let mut kept: Vec<Rows> = Vec::new();
        let read = |kept: &[Rows], x: &Rows, query: &str| -> Rows {
            let query = m.tensor(&format!("{query}.weight"));
            (0..x.len())
                .map(|t| {
                    let streams: Rows =
                        kept.iter().chain([x]).map(|rows| rows[t].clone()).collect();
                    let score = |stream: &Vec<f64>| dot(&unit(stream, EPS), &query);
                    let mut weights: Vec<f64> = streams.iter().map(score).collect();
                    softmax(&mut weights);
                    gathered(&streams, &weights)
                })
                .collect()
        };
        let group = m.number("attn_res.block_size") as usize;
        for layer in 0..m.layers {
            for half in ["attn", "ffn"] {
                let h = read(&kept, &x, &format!("blk.{layer}.{half}_res_score"));
                let norm = format!("blk.{layer}.{half}_norm");
                let h: Rows = h.iter().map(|row| m.norm(&norm, row)).collect();
                if half == "attn" && layer % group == 0 {
                    kept.push(x.clone());
                    x = vec![vec![0.0; D]; x.len()];
                }
                let out = match half {
                    "attn" => self.attention(layer, &h),
                    _ => self.networks(layer, &h),
                };
                for (x, out) in x.iter_mut().flatten().zip(out.iter().flatten()) {
                    *x += out;
                }
            }
        }
        let hidden = read(&kept, &x, "output_res_score");
        let hidden = m.norm("output_norm", hidden.last().expect("some tokens"));
        m.times("output", 0, &hidden)
    }

    /// Qwen 4 Exp, which reads its streams channel by channel.
    fn run_channels(&mut self) -> Vec<f64> {
        let m = self.m;
        let n = m.number("hyper_connection.count") as usize;
        let embedded = m.tensor("token_embd.weight");
        let mut x: Vec<Rows> = self
            .tokens
            .iter()
            .map(|&token| vec![embedded[token as usize * D..][..D].to_vec(); n])
            .collect();
        for layer in 0..m.layers {
            self.table(layer, &mut x);
            for half in ["attn", "ffn"] {
                let name = format!("blk.{layer}.hc_{half}");
                let read = x.iter().map(|streams| self.weighed(&name, streams));
                let (h, writes): (Rows, Rows) = read.unzip();
                let out = match half {
                    "attn" => self.attention(layer, &h),
                    _ => self.networks(layer, &h),
                };
                for ((streams, writes), out) in x.iter_mut().zip(&writes).zip(&out) {
                    for (stream, write) in streams.iter_mut().zip(writes) {
                        let added = out.iter().map(|out| out * 2.0 * sigmoid(*write));
                        stream.iter_mut().zip(added).for_each(|(x, out)| *x += out);
                    }
                }
            }
        }
        let (hidden, _) = self.weighed("output_hc", x.last().expect("some tokens"));
        m.times("output", 0, &hidden)
    }

    /// NemoChonk, whose weights for the streams are the same for every token.
    /// Returns the normalized hidden states that the scores are made of.
    fn run_constants(&mut self) -> Rows {
        let m = self.m;
        let embedded = m.tensor("token_embd.weight");
        let mut x: Vec<Rows> = self
            .tokens
            .iter()
            .map(|&token| vec![embedded[token as usize * D..][..D].to_vec(); 3])
            .collect();
        let read = |x: &[Rows], weights: &str, norm: &str| -> Rows {
            let weights = m.tensor(&format!("{weights}_read.weight"));
            let sums = x.iter().map(|streams| gathered(streams, &weights));
            sums.map(|sum| m.norm(norm, &sum)).collect()
        };
        for layer in 0..m.layers {
            let name = |part: &str| format!("blk.{layer}.{part}");
            // What the experts read, before the block adds anything.
            let early = m
                .has(&name("hc_moe_read.weight"))
                .then(|| read(&x, &name("hc_moe"), &name("ffn_pre_exp_norm")));
            for half in ["attn", "ffn"] {
                let (hyper, norm) = (name(&format!("hc_{half}")), name(&format!("{half}_norm")));
                if !m.has(&format!("{norm}.weight")) {
                    continue;
                }
                let h = read(&x, &hyper, &norm);
                let out: Rows = match (half, &early) {
                    ("attn", _) if m.has(&name("ssm_beta.weight")) => self.products(layer, &h),
                    ("attn", _) => self.shared(layer, &h),
                    (_, Some(early)) => {
                        let rows = h.iter().zip(early);
                        rows.map(|(h, early)| self.routed(layer, h, early))
                            .collect()
                    }
                    (_, None) => {
                        let maps = [name("ffn_up"), name("ffn_down")];
                        h.iter().map(|h| self.capped(&maps, 0, h)).collect()
                    }
                };
                let mix = m.tensor(&format!("{hyper}_mix.weight"));
                let mixes = Mixes {
                    read: Vec::new(),
                    write: m.tensor(&format!("{hyper}_write.weight")),
                    mix: Some(mix.chunks_exact(3).map(<[f64]>::to_vec).collect()),
                };
                for (streams, out) in x.iter_mut().zip(&out) {
                    *streams = joined(streams, &mixes, out);
                }
            }
        }
        read(&x, "hc_head", "output_norm")
    }

    /// The scores of `count` guesses that NemoChonk's prediction block makes
    /// after `next`, each the best by the scores before. It reads the embedding
    /// of a token beside the hidden state of the token before it.
    fn predict(&mut self, next: u32, count: usize) -> Rows {
        let m = self.m;
        let layer = m.layers;
        let name = |part: &str| format!("blk.{layer}.{part}");
        let embedded = m.tensor("token_embd.weight");
        let mut hidden = self.run_constants();
        let mut tokens = self.tokens[1..].to_vec();
        tokens.push(next);
        let (mut x, mut scores) = (Rows::new(), Rows::new());
        while scores.len() < count {
            for at in x.len()..tokens.len() {
                let embedding = &embedded[tokens[at] as usize * D..][..D];
                let first = m.norm(&name("nextn.enorm"), embedding);
                let second = m.norm(&name("nextn.hnorm"), &hidden[at]);
                x.push(m.times(&name("nextn.eh_proj"), 0, &[first, second].concat()));
            }
            let h: Rows = x.iter().map(|x| m.norm(&name("attn_norm"), x)).collect();
            let last = x.len() - 1;
            let add = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a + b).collect();
            let mixed: Vec<f64> = add(&x[last], &self.shared(layer, &h)[last]);
            let h = m.norm(&name("ffn_norm"), &mixed);
            let early = match m.has(&name("ffn_pre_exp_norm.weight")) {
                true => m.norm(&name("ffn_pre_exp_norm"), &x[last]),
                false => h.clone(),
            };
            let out: Vec<f64> = add(&mixed, &self.routed(layer, &h, &early));
            let out = m.norm(&name("nextn.shared_head_norm"), &out);
            scores.push(m.times("output", 0, &out));
            tokens.push(best(&scores[scores.len() - 1], 1)[0] as u32);
            hidden.push(out);
        }
        scores
    }

    /// Delta products. A token corrects the matrix of every head several
    /// times, each time by a key, a value and a gate of its own. The matrix
    /// decays before the first of these, and the query reads what the last one
    /// leaves.
    fn products(&self, layer: usize, h: &Rows) -> Rows {
        let m = self.m;
        let name = |part: &str| format!("blk.{layer}.{part}");
        let maps = |h: &Vec<f64>| {
            let maps = ["attn_q", "attn_k", "attn_v"];
            maps.map(|map| m.times(&name(map), 0, h)).concat()
        };
        let maps: Rows = h.iter().map(maps).collect();
        let kernel = m.tensor(&name("ssm_conv1d.weight"));
        let rates = m.tensor(&name("ssm_a.weight"));
        let bias = m.tensor(&name("ssm_dt.bias"));
        let gains = m.tensor(&name("ssm_norm.weight"));
        let mut states = vec![vec![vec![0.0; DELTA]; SLIM]; PRODUCTS];
        let short = |x: &[f64]| -> Vec<f64> {
            let size = (dot(x, x) + 1e-6).sqrt();
            x.iter().map(|x| x / size).collect()
        };
        (0..h.len())
            .map(|t| {
                let channel = |c: usize| {
                    let taps = (0..3).filter(|tap| t + tap >= 2);
                    let sum: f64 = taps
                        .map(|tap| kernel[3 * c + tap] * maps[t + tap - 2][c])
                        .sum();
                    sum * sigmoid(sum)
                };
                let mixed: Vec<f64> = (0..maps[t].len()).map(channel).collect();
                let (queries, rest) = mixed.split_at(PRODUCTS * DELTA);
                let (keys, values) = rest.split_at(UPDATES * PRODUCTS * DELTA);
                let [betas, alphas, gates] =
                    ["ssm_beta", "ssm_alpha", "attn_gate"].map(|map| m.times(&name(map), 0, &h[t]));
                let mut out = Vec::new();
                for (head, state) in states.iter_mut().enumerate() {
                    let mut fade = rates[head] * (alphas[head] + bias[head]).exp().ln_1p();
                    if m.has_key("ssm.decay_min") {
                        fade = fade.max(m.number("ssm.decay_min"));
                    }
                    state.iter_mut().flatten().for_each(|x| *x *= fade.exp());
                    for update in 0..UPDATES {
                        let at = update * PRODUCTS + head;
                        let key = short(&keys[at * DELTA..][..DELTA]);
                        for (row, value) in state.iter_mut().zip(&values[at * SLIM..]) {
                            let gain = sigmoid(betas[at]) * (value - dot(row, &key));
                            row.iter_mut().zip(&key).for_each(|(x, k)| *x += gain * k);
                        }
                    }
                    let query = short(&queries[head * DELTA..][..DELTA]);
                    let rows = state.iter().zip(&gates[head * SLIM..]);
                    let read = rows.map(|(row, gate)| {
                        dot(row, &query) / (DELTA as f64).sqrt() * gate * sigmoid(*gate)
                    });
                    out.extend(unit(&read.collect::<Vec<f64>>(), EPS));
                }
                out.iter_mut().zip(&gains).for_each(|(x, gain)| *x *= gain);
                m.times(&name("attn_output"), 0, &out)
            })
            .collect()
    }

    /// Attention without positions, whose heads share one key and value per
    /// token, to the tokens that an indexer chooses.
    fn shared(&self, layer: usize, h: &Rows) -> Rows {
        let m = self.m;
        let name = |part: &str| format!("blk.{layer}.{part}");
        let standard = |norm: &str, x: &[f64]| -> Vec<f64> {
            let mean = x.iter().sum::<f64>() / x.len() as f64;
            let centered: Vec<f64> = x.iter().map(|x| x - mean).collect();
            let [gains, bias] =
                ["weight", "bias"].map(|part| m.tensor(&name(&format!("{norm}.{part}"))));
            let out = rms_norm(&centered, &gains, LAYER_EPS);
            out.iter().zip(&bias).map(|(x, bias)| x + bias).collect()
        };
        let all = |map: &str| -> Rows { h.iter().map(|h| m.times(&name(map), 0, h)).collect() };
        let index_queries: Rows = h.iter().map(|h| standard("indexer.q_norm", h)).collect();
        let index_keys: Rows = all("indexer.attn_k")
            .iter()
            .map(|key| standard("indexer.k_norm", key))
            .collect();
        let scores = self.scores(layer, (h, &index_queries, &index_keys), 0.0, |t| t + 1);
        let (queries, keys, values) = (all("attn_q"), all("attn_k"), all("attn_v"));
        let width = D / HEADS;
        (0..h.len())
            .map(|t| {
                let chosen = best(&scores[t], TOP);
                let mut out = Vec::new();
                for query in queries[t].chunks_exact(width) {
                    let mut weights: Vec<f64> = chosen
                        .iter()
                        .map(|&p| dot(query, &keys[p]) / (width as f64).sqrt())
                        .collect();
                    softmax(&mut weights);
                    out.extend((0..width).map(|c| -> f64 {
                        let seen = chosen.iter().zip(&weights);
                        seen.map(|(&p, weight)| weight * values[p][c]).sum()
                    }));
                }
                m.times(&name("attn_output"), 0, &out)
            })
            .collect()
    }

    /// A network without gates, by matrix `number` of each of its two maps.
    /// Its activation is the square of the positive part under a soft cap.
    fn capped(&self, [up, down]: &[String; 2], number: usize, x: &[f64]) -> Vec<f64> {
        let mut inner = self.m.times(up, number, x);
        for x in &mut inner {
            *x = (16.0 * (x.max(0.0) / 16.0).tanh()).powi(2);
        }
        self.m.times(down, number, &inner)
    }

    /// NemoChonk's experts. The router and the experts it chooses read
    /// `early`, the one that all tokens share reads `h`.
    fn routed(&self, layer: usize, h: &[f64], early: &[f64]) -> Vec<f64> {
        let m = self.m;
        let name = |part: &str| format!("blk.{layer}.ffn_{part}");
        let scores = m.times(&name("gate_inp"), 0, early);
        let weights: Vec<f64> = scores.iter().map(|&score| sigmoid(score)).collect();
        let bias = m.tensor(&format!("blk.{layer}.exp_probs_b.bias"));
        let ranks = match m.meta["nemochonk.router_bias_space"] {
            Meta::Text("logit") => &scores,
            _ => &weights,
        };
        let ranks: Vec<f64> = ranks.iter().zip(&bias).map(|(x, bias)| x + bias).collect();
        let chosen = best(&ranks, 2);
        let whole: f64 = chosen.iter().map(|&expert| weights[expert]).sum();
        let input = m.times(&name("latent_down"), 0, early);
        let mut sum = vec![0.0; input.len()];
        for expert in chosen {
            let out = self.capped(&[name("up_exps"), name("down_exps")], expert, &input);
            let weight = weights[expert] / whole * m.number("expert_weights_scale");
            sum.iter_mut()
                .zip(out)
                .for_each(|(x, out)| *x += weight * out);
        }
        let sum = m.times(&name("latent_up"), 0, &m.norm(&name("routed_norm"), &sum));
        let own = self.capped(&[name("up_shexp"), name("down_shexp")], 0, h);
        sum.iter().zip(own).map(|(a, b)| a + b).collect()
    }

    /// What is read of a token's streams by the tensors of `name`, and what
    /// the weights to write with are made of.
    fn weighed(&self, name: &str, streams: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>) {
        let (m, n) = (self.m, streams.len());
        let name = |part: &str| format!("{name}_{part}");
        let gains = m.tensor(&name("norm.weight"));
        let normed = streams.iter().zip(gains.chunks_exact(D));
        let normed: Rows = normed.map(|(x, gains)| rms_norm(x, gains, EPS)).collect();
        let flat = normed.concat();
        let (low, writes) = if m.has(&name("down_inject.weight")) {
            let mut low = m.times(&name("down_inject"), 0, &flat);
            let writes = low.split_off(low.len() - n);
            (low, writes)
        } else {
            let writes = match m.has(&name("inject.weight")) {
                true => m.times(&name("inject"), 0, &flat),
                false => Vec::new(),
            };
            (m.times(&name("down"), 0, &flat), writes)
        };
        let share = |x: f64| x / n as f64;
        let low: Vec<f64> = low.into_iter().map(share).collect();
        let low: Vec<f64> = low.iter().map(|x| x * sigmoid(*x)).collect();
        let weights = m.times(&name("up"), 0, &low);
        let mut out = vec![0.0; D];
        for (index, (x, weight)) in flat.iter().zip(weights).enumerate() {
            out[index % D] += share(x * sigmoid(weight));
        }
        (out, writes.into_iter().map(share).collect())
    }

    /// What mixes positions in a layer.
    fn attention(&mut self, layer: usize, h: &Rows) -> Rows {
        if self.m.arch == "qwen4exp" {
            return match self.m.has(&format!("blk.{layer}.ssm_a")) {
                true => self.gated(layer, h),
                false => self.heads(layer, h),
            };
        }
        if self.m.arch.starts_with("deepseek") {
            self.compressed(layer, h)
        } else if self.m.has(&format!("blk.{layer}.ssm_a")) {
            self.delta(layer, h)
        } else {
            self.latent(layer, h)
        }
    }

    /// The feed-forward network of a layer, on every token.
    fn networks(&self, layer: usize, h: &Rows) -> Rows {
        let tokens = h.iter().enumerate();
        tokens.map(|(t, h)| self.network(layer, t, h)).collect()
    }

    /// Kimi's delta attention.
    fn delta(&self, layer: usize, h: &Rows) -> Rows {
        let m = self.m;
        let raon = m.arch == "raon1";
        let name = |part: &str| format!("blk.{layer}.{part}");
        // Queries, keys and values through their convolutions.
        let [q, k, v] = ["q", "k", "v"].map(|part| -> Rows {
            let map = name(&format!("attn_{part}"));
            let rows: Rows = h.iter().map(|h| m.times(&map, 0, h)).collect();
            let kernel = m.tensor(&name(&format!("ssm_conv1d_{part}.weight")));
            (0..h.len())
                .map(|t| {
                    let channel = |c: usize| {
                        let taps = (0..3).filter(|tap| t + tap >= 2);
                        let sum: f64 = taps
                            .map(|tap| kernel[3 * c + tap] * rows[t + tap - 2][c])
                            .sum();
                        sum * sigmoid(sum)
                    };
                    (0..rows[t].len()).map(channel).collect()
                })
                .collect()
        });
        let (rates, bias) = (m.tensor(&name("ssm_a")), m.tensor(&name("ssm_dt.bias")));
        let bound = m.number("kda.gate_lower_bound");
        let mut states = vec![vec![vec![0.0; DELTA]; DELTA]; HEADS];
        (0..h.len())
            .map(|t| {
                let x = m.times(&name("ssm_f_b"), 0, &m.times(&name("ssm_f_a"), 0, &h[t]));
                let betas = m.times(&name("ssm_beta"), 0, &h[t]);
                let further = match raon {
                    true => m.times(&name("ssm_rda"), 0, &h[t]),
                    false => vec![0.0; HEADS],
                };
                let mut out = Vec::new();
                for (head, state) in states.iter_mut().enumerate() {
                    let at = head * DELTA..(head + 1) * DELTA;
                    let short = |x: &[f64]| -> Vec<f64> {
                        let size = match raon {
                            true => dot(x, x).sqrt().max(1e-6),
                            false => (dot(x, x) + EPS).sqrt(),
                        };
                        x.iter().map(|x| x / size).collect()
                    };
                    let (q, k) = (short(&q[t][at.clone()]), short(&k[t][at.clone()]));
                    let decay = |channel: usize| {
                        let x = x[head * DELTA + channel] + bias[head * DELTA + channel];
                        match bound {
                            0.0 => (-(-rates[head] * x).exp().ln_1p()).exp(),
                            bound => (bound * sigmoid(-rates[head] * x)).exp(),
                        }
                    };
                    let erase = sigmoid(betas[head]);
                    let write = sigmoid(betas[head] + further[head]);
                    let mut read = Vec::new();
                    for (row, v) in state.iter_mut().zip(&v[t][at]) {
                        row.iter_mut().enumerate().for_each(|(c, x)| *x *= decay(c));
                        let known = dot(row, &k);
                        let gain = write * v - erase * known;
                        row.iter_mut().zip(&k).for_each(|(x, k)| *x += gain * k);
                        read.push(dot(row, &q) / (DELTA as f64).sqrt());
                    }
                    out.extend(m.norm(&name("ssm_norm"), &read));
                }
                let gates = match m.has(&name("ssm_g.weight")) {
                    true => m.times(&name("ssm_g"), 0, &h[t]),
                    false => {
                        let low = m.times(&name("ssm_g_a"), 0, &h[t]);
                        m.times(&name("ssm_g_b"), 0, &low)
                    }
                };
                for (out, gate) in out.iter_mut().zip(gates) {
                    *out *= sigmoid(gate);
                }
                m.times(&name("attn_output"), 0, &out)
            })
            .collect()
    }

    /// A gated delta net, with two heads of queries and keys.
    fn gated(&self, layer: usize, h: &Rows) -> Rows {
        let m = self.m;
        let name = |part: &str| format!("blk.{layer}.{part}");
        // Two maps, which may be one.
        let both = |fused: &str, first: &str, second: &str, h: &[f64]| -> Vec<f64> {
            match m.has(&name(&format!("{fused}.weight"))) {
                true => m.times(&name(fused), 0, h),
                false => [first, second]
                    .map(|map| m.times(&name(map), 0, h))
                    .concat(),
            }
        };
        let maps = |h: &Vec<f64>| both("attn_qkv_gate", "attn_qkv", "attn_gate", h);
        let maps: Rows = h.iter().map(maps).collect();
        let kernel = m.tensor(&name("ssm_conv1d.weight"));
        let (rates, bias) = (m.tensor(&name("ssm_a")), m.tensor(&name("ssm_dt.bias")));
        let channels = (2 * 2 + HEADS) * DELTA;
        let mut states = vec![vec![vec![0.0; DELTA]; DELTA]; HEADS];
        (0..h.len())
            .map(|t| {
                let channel = |c: usize| {
                    let taps = (0..3).filter(|tap| t + tap >= 2);
                    let sum: f64 = taps
                        .map(|tap| kernel[3 * c + tap] * maps[t + tap - 2][c])
                        .sum();
                    sum * sigmoid(sum)
                };
                let qkv: Vec<f64> = (0..channels).map(channel).collect();
                let part = |index: usize| &qkv[index * DELTA..][..DELTA];
                let gates = both("ssm_beta_alpha", "ssm_beta", "ssm_alpha", &h[t]);
                let mut out = Vec::new();
                for (head, state) in states.iter_mut().enumerate() {
                    let short = |x: &[f64]| -> Vec<f64> {
                        let size = (dot(x, x) + EPS).sqrt();
                        x.iter().map(|x| x / size).collect()
                    };
                    let (q, k) = (short(part(head % 2)), short(part(2 + head % 2)));
                    let open = (gates[HEADS + head] + bias[head]).exp().ln_1p();
                    let (decay, beta) = ((rates[head] * open).exp(), sigmoid(gates[head]));
                    let mut read = Vec::new();
                    for (row, v) in state.iter_mut().zip(part(4 + head)) {
                        row.iter_mut().for_each(|x| *x *= decay);
                        let gain = beta * (v - dot(row, &k));
                        row.iter_mut().zip(&k).for_each(|(x, k)| *x += gain * k);
                        read.push(dot(row, &q) / (DELTA as f64).sqrt());
                    }
                    out.extend(m.norm(&name("ssm_norm"), &read));
                }
                for (out, gate) in out.iter_mut().zip(&maps[t][channels..]) {
                    *out *= sigmoid(*gate);
                }
                m.times(&name("ssm_out"), 0, &out)
            })
            .collect()
    }

    /// Attention to the blocks that an indexer chooses, whose outputs have
    /// gates.
    fn heads(&self, layer: usize, h: &Rows) -> Rows {
        let m = self.m;
        let name = |part: &str| format!("blk.{layer}.{part}");
        let base = m.number("rope.freq_base");
        let prepared = |norm: &str, x: &[f64], t: usize| -> Vec<f64> {
            turned_halves(&m.norm(&name(norm), x), t as f64, base)
        };
        let mapped = |map: &str, h: &[f64], width: usize| -> Rows {
            let out = m.times(&name(map), 0, h);
            out.chunks_exact(width).map(<[f64]>::to_vec).collect()
        };
        // The key of a block is the mean of those of its positions.
        let pool = m.numbers("attention.compress_ratios")[layer] as usize;
        let raw: Rows = h
            .iter()
            .map(|h| m.times(&name("indexer.k_proj"), 0, h))
            .collect();
        let blocks = raw.chunks_exact(pool).enumerate();
        let block_keys: Rows = blocks
            .map(|(block, rows)| {
                let mean: Vec<f64> = (0..INDEX_WIDTH)
                    .map(|c| rows.iter().map(|row| row[c]).sum::<f64>() / pool as f64)
                    .collect();
                prepared("indexer.k_norm", &mean, block * pool)
            })
            .collect();
        let top = m.number("attention.indexer.top_k") as usize / pool;
        let chosen = |t: usize| -> Vec<usize> {
            let q = mapped("indexer.q_proj", &h[t], INDEX_WIDTH);
            let q = q.iter().map(|q| prepared("indexer.q_norm", q, t));
            let (q, seen): (Rows, usize) = (q.collect(), (t + 1) / pool);
            let score = |key: &Vec<f64>| q.iter().map(|q| dot(q, key).max(0.0)).sum();
            let scores: Vec<f64> = block_keys[..seen].iter().map(score).collect();
            let blocks = best(&scores, top).into_iter();
            let rows = blocks.flat_map(|block| block * pool..(block + 1) * pool);
            rows.chain(seen * pool..t + 1).collect()
        };
        let all = h.iter().enumerate();
        let keys: Vec<Rows> = all
            .map(|(t, h)| {
                let heads = mapped("attn_k", h, HEAD);
                heads
                    .iter()
                    .map(|k| prepared("attn_k_norm", k, t))
                    .collect()
            })
            .collect();
        let values: Vec<Rows> = h.iter().map(|h| mapped("attn_v", h, HEAD)).collect();
        (0..h.len())
            .map(|t| {
                let visible = chosen(t);
                let mut out = Vec::new();
                for (head, own) in mapped("attn_q", &h[t], 2 * HEAD).iter().enumerate() {
                    // Each head's query, and then its gates.
                    let q = prepared("attn_q_norm", &own[..HEAD], t);
                    let kv = head / 2;
                    let mut scores: Vec<f64> = visible
                        .iter()
                        .map(|&p| dot(&q, &keys[p][kv]) / (HEAD as f64).sqrt())
                        .collect();
                    softmax(&mut scores);
                    out.extend((0..HEAD).map(|c| {
                        let seen = visible.iter().zip(&scores);
                        let sum: f64 = seen.map(|(&p, score)| score * values[p][kv][c]).sum();
                        sum * sigmoid(own[HEAD + c])
                    }));
                }
                m.times(&name("attn_output"), 0, &out)
            })
            .collect()
    }

    /// Adds what Qwen 4 Exp's table of n-grams has for a layer to the streams,
    /// and what a convolution makes of it.
    fn table(&self, layer: usize, x: &mut [Rows]) {
        let m = self.m;
        if m.numbers("ple.layers") != [layer as u64] {
            return;
        }
        let name = |part: &str| format!("blk.{layer}.ple_{part}");
        let norm = |part: &str, stream: usize, x: &[f64]| {
            let gains = m.tensor(&name(&format!("norm_{part}.weight")));
            rms_norm(x, &gains[stream * D..][..D], EPS)
        };
        let width = m.number("embedding_length_per_layer_input") as usize;
        let (table, scale) = (
            m.tensor("per_layer_token_embd.weight"),
            m.tensor("per_layer_token_embd.scale")[0],
        );
        let [factors, offsets, sizes] = ["layer_multipliers", "head_offsets", "head_vocab_sizes"]
            .map(|key| m.numbers(&format!("ple.{key}")));
        let end = m.number("ple.eos_token_id") as u32;
        let mut read: Rows = Vec::new();
        for (t, streams) in x.iter_mut().enumerate() {
            let mut hash = u64::from(self.tokens[t]).wrapping_mul(factors[0]);
            let (mut rows, mut over) = (Vec::new(), false);
            for (back, &factor) in factors.iter().enumerate().take(3).skip(1) {
                // Nothing is read across the end of a text.
                over = over || back > t || self.tokens[t - back] == end;
                let token = if over { end } else { self.tokens[t - back] };
                hash ^= u64::from(token).wrapping_mul(factor);
                for column in 2 * (back - 1)..2 * back {
                    let row = (hash % sizes[column] + offsets[column]) as usize;
                    rows.extend(table[row * width..][..width].iter().map(|x| x * scale));
                }
            }
            let keys = m.times(&name("key"), 0, &rows);
            let value = m.times(&name("value"), 0, &rows);
            let mut own = Vec::new();
            for (s, stream) in streams.iter_mut().enumerate() {
                let key = norm("key", s, &keys[s * D..][..D]);
                let score = dot(&key, &norm("query", s, stream)) / (D as f64).sqrt();
                let gate = sigmoid(score.abs().max(1e-6).sqrt().copysign(score));
                let added: Vec<f64> = value.iter().map(|value| value * gate).collect();
                own.extend(norm("conv", s, &added));
                stream.iter_mut().zip(&added).for_each(|(x, y)| *x += y);
            }
            read.push(own);
        }
        // A tap for every third position, the last one for the token's own.
        let kernel = m.tensor(&name("conv1d.weight"));
        for (t, streams) in x.iter_mut().enumerate() {
            for (channel, x) in streams.iter_mut().flatten().enumerate() {
                let before = t.checked_sub(3).map_or(0.0, |before| read[before][channel]);
                let [first, last] = [0, 1].map(|tap| kernel[2 * channel + tap]);
                let sum = first * before + last * read[t][channel];
                *x += sum * sigmoid(sum);
            }
        }
    }

    /// The weights that the map `name` makes of a token's streams.
    fn mixes(&self, name: &str, streams: &[Vec<f64>]) -> Mixes {
        let (m, n) = (self.m, streams.len());
        let eps = m.number("hyper_connection.epsilon");
        let raon = m.arch == "raon1";
        let flat = unit(&streams.concat(), if raon { eps } else { EPS });
        let mut out = m.times(&format!("{name}_fn"), 0, &flat);
        let (base, scale) = (
            m.tensor(&format!("{name}_base.weight")),
            m.tensor(&format!("{name}_scale.weight")),
        );
        for (index, value) in out.iter_mut().enumerate() {
            *value = *value * scale[(index / n).min(2)] + base[index];
        }
        let hy = m.arch.starts_with("hy");
        let floor = if m.arch == "xing4_0" || raon {
            0.0
        } else {
            eps
        };
        let read = out[..n].iter().map(|&x| sigmoid(x) + floor).collect();
        let top = match m.number("hyper_connection.magnitude") {
            0.0 => 2.0,
            magnitude => magnitude,
        };
        let write = out[n..].iter().take(n);
        let write = write.map(|&x| top * sigmoid(x) + if hy { eps } else { 0.0 });
        let write = write.collect();
        if raon {
            let mix = Some(helmert(&out[2 * n..], n, sigmoid(scale[3])));
            return Mixes { read, write, mix };
        }
        let mix = (out.len() > 2 * n).then(|| {
            // A softmax of each row, and then the columns and the rows
            // divided by their sums in turn.
            let mut rows: Vec<Vec<f64>> = out[2 * n..]
                .chunks_exact(n)
                .map(|row| {
                    let mut row: Vec<f64> = row.iter().map(|x| x.clamp(-30.0, 30.0)).collect();
                    softmax(&mut row);
                    row.iter().map(|x| x + eps).collect()
                })
                .collect();
            for round in 0..m.number("hyper_connection.sinkhorn_iterations") as usize {
                if round > 0 {
                    for row in &mut rows {
                        let sum = row.iter().sum::<f64>() + eps;
                        row.iter_mut().for_each(|x| *x /= sum);
                    }
                }
                for column in 0..n {
                    let sum = rows.iter().map(|row| row[column]).sum::<f64>() + eps;
                    rows.iter_mut().for_each(|row| row[column] /= sum);
                }
            }
            // Its rows are targets in Xing, and sources in DeepSeek V4.
            (0..n)
                .map(|target| {
                    let source = |source: usize| match m.arch {
                        "xing4_0" => rows[target][source],
                        _ => rows[source][target],
                    };
                    (0..n).map(source).collect()
                })
                .collect()
        });
        Mixes { read, write, mix }
    }

    /// Adds what the table of n-grams has for a layer to the streams.
    fn engram(&self, layer: usize, x: &mut [Rows]) {
        let m = self.m;
        let layers = m.numbers("ple.layers");
        let Some(index) = layers.iter().position(|&own| own == layer as u64) else {
            return;
        };
        let name = |part: &str| format!("blk.{layer}.engram_{part}");
        let normalized = m.arch == "hy_v4_flash";
        let eps = if normalized { f32::EPSILON as f64 } else { EPS };
        let (map, table) = (
            m.numbers("engram.token_map"),
            m.tensor("per_layer_token_embd.weight"),
        );
        let pad = map[m.number("engram.pad_token_id") as usize];
        let width = m.number("embedding_length_per_layer_input") as usize;
        let of_layer = |key: &str, each: usize| m.numbers(key)[index * each..][..each].to_vec();
        let factors = of_layer("ple.layer_multipliers", 3);
        let offsets = of_layer("ple.head_offsets", 4);
        let sizes = of_layer("ple.head_vocab_sizes", 4);
        for (t, streams) in x.iter_mut().enumerate() {
            let number = |back: usize| match t.checked_sub(back) {
                Some(at) => map[self.tokens[at] as usize],
                None => pad,
            };
            let mut hash = number(0).wrapping_mul(factors[0]);
            let mut rows = Vec::new();
            for (back, factor) in factors.iter().enumerate().skip(1) {
                hash ^= number(back).wrapping_mul(*factor);
                for column in 2 * (back - 1)..2 * back {
                    let row = (hash % sizes[column] + offsets[column]) as usize;
                    let mut row = table[row * width..(row + 1) * width].to_vec();
                    if normalized {
                        let gains = m.tensor(&name("lookup_norm.weight"));
                        row = rms_norm(&row, &gains[column * width..][..width], eps);
                    }
                    rows.extend(row);
                }
            }
            let mut kv = m.times(&name("kv"), 0, &rows);
            if normalized {
                let bias = m.tensor(&name("kv_b.weight"));
                kv.iter_mut().zip(bias).for_each(|(kv, bias)| *kv += bias);
            }
            let gates = m.tensor(&name("gate.weight"));
            let n = streams.len();
            let mut value = kv[n * D..].to_vec();
            let mut offset = vec![0.0; n * D];
            if normalized {
                value = rms_norm(&value, &m.tensor(&name("pre_gamma.weight")), eps);
                offset = m.tensor(&name("hc_scale.weight"));
            }
            for (s, stream) in streams.iter_mut().enumerate() {
                let key = unit(&kv[s * D..(s + 1) * D], eps);
                let plain = unit(stream, eps);
                let gate = &gates[s * D..];
                let score: f64 = (0..D).map(|c| plain[c] * key[c] * gate[c]).sum();
                let score = score / (D as f64).sqrt();
                let gate = sigmoid(score.abs().max(1e-6).sqrt().copysign(score));
                for c in 0..D {
                    stream[c] += value[c] * (gate + offset[s * D + c]);
                }
            }
        }
    }

    /// A feed-forward network or experts, for token `t`.
    fn network(&self, layer: usize, t: usize, h: &[f64]) -> Vec<f64> {
        let m = self.m;
        let name = |part: &str| format!("blk.{layer}.{part}");
        let limit = |expert: bool| match m.meta.get(&format!("{}.swiglu_clamp_exp", m.arch)) {
            // Hy 4 clamps the experts that are chosen only.
            Some(Meta::Floats(limits)) if expert || !m.arch.starts_with("hy") => {
                limits[layer] as f64
            }
            _ => f64::INFINITY,
        };
        let gated = |maps: [String; 3], number: usize, limit: f64, x: &[f64]| {
            let gate = m.times(&maps[0], number, x);
            let up = m.times(&maps[1], number, x);
            let (beta, linear) = (
                m.number("activation.situ_beta"),
                m.number("activation.situ_linear_beta"),
            );
            let inner: Vec<f64> = gate
                .iter()
                .zip(&up)
                .map(|(gate, up)| {
                    if beta > 0.0 {
                        let soft = beta * (gate / beta).tanh() * sigmoid(*gate);
                        return soft * linear * (up / linear).tanh();
                    }
                    let gate = gate.min(limit);
                    gate * sigmoid(gate) * up.clamp(-limit, limit)
                })
                .collect();
            m.times(&maps[2], number, &inner)
        };
        let maps =
            |suffix: &str| ["gate", "up", "down"].map(|part| name(&format!("ffn_{part}{suffix}")));
        if !m.has(&name("ffn_gate_inp.weight")) {
            return gated(maps(""), 0, limit(false), h);
        }
        let mut probs = m.times(&name("ffn_gate_inp"), 0, h);
        match m.number("expert_gating_func") as u32 {
            0 => softmax(&mut probs),
            2 => probs.iter_mut().for_each(|p| *p = sigmoid(*p)),
            4 => probs.iter_mut().for_each(|p| *p = p.exp().ln_1p().sqrt()),
            other => panic!("gating {other}"),
        }
        let used = m.number("expert_used_count") as usize;
        let token = self.tokens[t] as usize;
        let table = m.tensors.get(&name("ffn_gate_tid2eid.weight"));
        let experts: Vec<usize> = match table.map(|table| &table.data) {
            Some(Data::Ints(ids)) => {
                let ids = &ids[token * used..(token + 1) * used];
                ids.iter().map(|&id| id as usize).collect()
            }
            _ => {
                let bias = match m.has(&name("exp_probs_b.bias")) {
                    true => m.tensor(&name("exp_probs_b.bias")),
                    false => vec![0.0; EXPERTS],
                };
                let keys: Vec<f64> = probs.iter().zip(&bias).map(|(p, b)| p + b).collect();
                best(&keys, used)
            }
        };
        let mut weights: Vec<f64> = experts.iter().map(|&expert| probs[expert]).collect();
        if m.number("expert_weights_norm") != 0.0 {
            let sum: f64 = weights.iter().sum();
            weights.iter_mut().for_each(|weight| *weight /= sum);
        }
        let scale = match m.arch {
            "qwen4exp" => 1.0,
            _ => m.number("expert_weights_scale"),
        };
        let latent = m.has(&name("ffn_routed_down.weight"));
        let input = match latent {
            true => m.times(&name("ffn_routed_down"), 0, h),
            false => h.to_vec(),
        };
        let mut sum = vec![0.0; input.len()];
        for (&expert, weight) in experts.iter().zip(&weights) {
            let out = gated(maps("_exps"), expert, limit(true), &input);
            sum.iter_mut()
                .zip(&out)
                .for_each(|(sum, out)| *sum += weight * scale * out);
        }
        if m.has(&name("ffn_routed_norm.weight")) {
            sum = m.norm(&name("ffn_routed_norm"), &sum);
        }
        if latent {
            sum = m.times(&name("ffn_routed_up"), 0, &sum);
        }
        let mut shared = gated(maps("_shexp"), 0, limit(false), h);
        if m.has(&name("ffn_gate_inp_shexp.weight")) {
            let gate = sigmoid(dot(&m.tensor(&name("ffn_gate_inp_shexp.weight")), h));
            shared.iter_mut().for_each(|value| *value *= gate);
        }
        sum.iter().zip(&shared).map(|(a, b)| a + b).collect()
    }

    /// Latent attention.
    fn latent(&mut self, layer: usize, h: &Rows) -> Rows {
        let m = self.m;
        let name = |part: &str| format!("blk.{layer}.{part}");
        let window = m.numbers("attention.sliding_window_pattern").get(layer) == Some(&1);
        let base = match window {
            true => m.number("rope.freq_base_swa"),
            // Models with delta attention do not rotate.
            false if m.number("kda.head_dim") > 0.0 => 0.0,
            false => m.number("rope.freq_base"),
        };
        let norm = |part: &str, x: &[f64]| {
            let eps = match m.number("attention.latent_norm_rms_epsilon") {
                0.0 => EPS,
                eps => eps,
            };
            rms_norm(x, &m.tensor(&name(part)), eps)
        };
        let compressed: Rows = h
            .iter()
            .map(|h| norm("attn_q_a_norm.weight", &m.times(&name("attn_q_a"), 0, h)))
            .collect();
        let (mut latents, mut rotary) = (Vec::new(), Vec::new());
        for (t, h) in h.iter().enumerate() {
            let kv = m.times(&name("attn_kv_a_mqa"), 0, h);
            latents.push(norm("attn_kv_a_norm.weight", &kv[..RANK]));
            rotary.push(rotated(&kv[RANK..], t as f64, base));
        }
        if m.has(&name("indexer.proj.weight")) {
            self.index(layer, h, &compressed, base);
        }
        let indexed = m.number("attention.indexer.top_k") > 0.0 && !window;
        let visible = |t: usize| -> Vec<usize> {
            match (indexed, window) {
                (true, _) => self.chosen[t].clone(),
                (_, true) => (0..=t).skip((t + 1).saturating_sub(5)).collect(),
                _ => (0..=t).collect(),
            }
        };
        // What head `head`'s matrix in `name` makes of a vector, or, from the
        // rows' side, of its columns.
        let k_b = m.tensor(&name("attn_k_b.weight"));
        let key = |head: usize, latent: &[f64]| -> Vec<f64> {
            let matrix = &k_b[head * RANK * NOPE..][..RANK * NOPE];
            (0..NOPE)
                .map(|c| (0..RANK).map(|r| latent[r] * matrix[r * NOPE + c]).sum())
                .collect()
        };
        (0..h.len())
            .map(|t| {
                let q = m.times(&name("attn_q_b"), 0, &compressed[t]);
                let mut values = Vec::new();
                for (head, q) in q.chunks_exact(NOPE + ROTARY).enumerate() {
                    let q = rotated(q, t as f64, base);
                    let visible = visible(t);
                    let scale = ((NOPE + ROTARY) as f64).sqrt();
                    let mut scores: Vec<f64> = visible
                        .iter()
                        .map(|&p| {
                            let nope = dot(&q[..NOPE], &key(head, &latents[p]));
                            (nope + dot(&q[NOPE..], &rotary[p])) / scale
                        })
                        .collect();
                    if m.has(&name("attn_sinks.weight")) {
                        scores.push(m.tensor(&name("attn_sinks.weight"))[head]);
                    }
                    softmax(&mut scores);
                    let mut mixed = vec![0.0; RANK];
                    for (&p, score) in visible.iter().zip(&scores) {
                        for (mixed, latent) in mixed.iter_mut().zip(&latents[p]) {
                            *mixed += score * latent;
                        }
                    }
                    values.extend(m.times(&name("attn_v_b"), head, &mixed));
                }
                if m.has(&name("attn_gate.weight")) {
                    let gates = m.times(&name("attn_gate"), 0, &h[t]);
                    for (value, gate) in values.iter_mut().zip(gates) {
                        *value *= sigmoid(gate);
                    }
                }
                m.times(&name("attn_output"), 0, &values)
            })
            .collect()
    }

    /// The scores that an indexer of `layer` gives every key for every
    /// token. Token `t` sees the first `seen(t)` of them.
    fn scores(
        &self,
        layer: usize,
        (h, compressed, keys): (&Rows, &Rows, &Rows),
        base: f64,
        seen: impl Fn(usize) -> usize,
    ) -> Rows {
        let (m, name) = (self.m, |part: &str| format!("blk.{layer}.indexer.{part}"));
        (0..h.len())
            .map(|t| {
                let q = m.times(&name("attn_q_b"), 0, &compressed[t]);
                let weights = m.times(&name("proj"), 0, &h[t]);
                let scale = ((INDEX_HEADS * INDEX_WIDTH) as f64).sqrt();
                keys[..seen(t)]
                    .iter()
                    .map(|key| {
                        let heads = q.chunks_exact(INDEX_WIDTH).zip(&weights);
                        heads
                            .map(|(q, weight)| {
                                let q = rotated(q, t as f64, base);
                                weight / scale * dot(&q, key).max(0.0)
                            })
                            .sum()
                    })
                    .collect()
            })
            .collect()
    }

    /// An indexer of latent attention, with a key per position or per block
    /// of three.
    fn index(&mut self, layer: usize, h: &Rows, compressed: &Rows, base: f64) {
        let m = self.m;
        let name = |part: &str| format!("blk.{layer}.{part}");
        let pool = m.number("attention.indexer.kpool") as usize;
        let plain: Rows = h
            .iter()
            .map(|h| {
                let key = m.times(&name("indexer.attn_k"), 0, h);
                if !m.has(&name("indexer.k_norm.bias")) {
                    return m.norm(&name("indexer.k_norm"), &key);
                }
                let mean = key.iter().sum::<f64>() / key.len() as f64;
                let centered: Vec<f64> = key.iter().map(|x| x - mean).collect();
                let gains = m.tensor(&name("indexer.k_norm.weight"));
                let bias = m.tensor(&name("indexer.k_norm.bias"));
                let out = rms_norm(&centered, &gains, EPS);
                out.iter().zip(&bias).map(|(a, b)| a + b).collect()
            })
            .collect();
        if pool == 0 {
            let keys: Rows = plain
                .iter()
                .enumerate()
                .map(|(t, key)| rotated(key, t as f64, base))
                .collect();
            let scores = self.scores(layer, (h, compressed, &keys), base, |t| t + 1);
            self.chosen = scores.iter().map(|scores| best(scores, TOP)).collect();
            return;
        }
        // GLM 5 Next pools the keys as they are, by gates that the hidden
        // state makes. A token sees the block that ends with it.
        let hy = m.arch.starts_with("hy");
        let values: Rows = match hy {
            true => plain
                .iter()
                .map(|key| m.times(&name("indexer_compressor_value"), 0, key))
                .collect(),
            false => plain.clone(),
        };
        let gates: Rows = if hy { &plain } else { h }
            .iter()
            .map(|row| m.times(&name("indexer_compressor_gate"), 0, row))
            .collect();
        let compressor = name("indexer_compressor");
        let keys = self.pooled((&values, &gates), &compressor, INDEX_WIDTH, pool);
        let keys = turned(&keys, pool, base);
        let seen = |t: usize| if hy { t / pool } else { (t + 1) / pool };
        let scores = self.scores(layer, (h, compressed, &keys), base, seen);
        let top = m.number("attention.indexer.top_k") as usize / pool - usize::from(hy);
        self.chosen = scores
            .iter()
            .enumerate()
            .map(|(t, scores)| {
                let blocks = best(scores, top).into_iter();
                let chosen = blocks.flat_map(|block| block * pool..(block + 1) * pool);
                chosen.chain(seen(t) * pool..t + 1).collect()
            })
            .collect();
    }

    /// The rows of the blocks of `ratio` positions that are over, normalized.
    /// Where values are twice as wide as rows, blocks overlap.
    fn pooled(
        &self,
        (values, gates): (&Rows, &Rows),
        name: &str,
        width: usize,
        ratio: usize,
    ) -> Rows {
        let m = self.m;
        let inputs = values[0].len();
        let overlap = inputs > width;
        let places = match m.has(&format!("{name}_ape.weight")) {
            true => m.tensor(&format!("{name}_ape.weight")),
            false => vec![0.0; inputs * ratio],
        };
        (0..values.len() / ratio)
            .map(|block| {
                let mut row = Vec::new();
                for channel in 0..width {
                    let (mut scores, mut own) = (Vec::new(), Vec::new());
                    let mut take = |positions: Range<usize>, channel: usize| {
                        for p in positions {
                            let place = places[p % ratio * inputs + channel];
                            scores.push(gates[p][channel] + place);
                            own.push(values[p][channel]);
                        }
                    };
                    let first = block * ratio;
                    if overlap {
                        take(first.saturating_sub(ratio)..first, channel);
                    }
                    let second = if overlap { width } else { 0 };
                    take(first..first + ratio, second + channel);
                    softmax(&mut scores);
                    row.push(dot(&scores, &own));
                }
                match m.has(&format!("{name}_norm.weight")) {
                    true => m.norm(&format!("{name}_norm"), &row),
                    false => row,
                }
            })
            .collect()
    }

    /// DeepSeek V4's attention.
    fn compressed(&mut self, layer: usize, h: &Rows) -> Rows {
        let m = self.m;
        let name = |part: &str| format!("blk.{layer}.{part}");
        let ratio = m.numbers("attention.compress_ratios")[layer] as usize;
        let base = match ratio {
            0 => m.number("rope.freq_base"),
            _ => m.number("attention.compress_rope_freq_base"),
        };
        let compressed: Rows = h
            .iter()
            .map(|h| m.norm(&name("attn_q_a_norm"), &m.times(&name("attn_q_a"), 0, h)))
            .collect();
        let raw: Rows = h
            .iter()
            .enumerate()
            .map(|(t, h)| {
                let row = m.norm(&name("attn_kv_a_norm"), &m.times(&name("attn_kv"), 0, h));
                rotated(&row, t as f64, base)
            })
            .collect();
        // The layer's own rows for blocks, and their index keys.
        if m.has(&name("attn_compressor_kv.weight")) {
            let of = |map: &str| -> Rows {
                let zeros = || h.iter().map(|_| vec![0.0; HEAD]).collect();
                match m.has(&format!("{map}.weight")) {
                    true => h.iter().map(|h| m.times(map, 0, h)).collect(),
                    false => zeros(),
                }
            };
            let pool = |name: &str, width: usize| -> Rows {
                let (values, gates) = (of(&format!("{name}_kv")), of(&format!("{name}_gate")));
                self.pooled((&values, &gates), name, width, ratio)
            };
            let rows = pool(&name("attn_compressor"), HEAD);
            let keys: Rows = if m.has(&name("indexer_compressor_kv.weight")) {
                pool(&name("indexer_compressor"), INDEX_WIDTH)
            } else if m.has(&name("indexer.attn_k.weight")) {
                let key = |row: &Vec<f64>| m.times(&name("indexer.attn_k"), 0, row);
                let keys = rows.iter().map(key);
                keys.map(|key| m.norm(&name("indexer.k_norm"), &key))
                    .collect()
            } else {
                Vec::new()
            };
            (self.rows, self.keys) = (turned(&rows, ratio, base), turned(&keys, ratio, base));
        }
        let over = |t: usize| (t + 1).checked_div(ratio).unwrap_or(0);
        if m.has(&name("indexer.proj.weight")) {
            let keys = std::mem::take(&mut self.keys);
            let mut scores = self.scores(layer, (h, &compressed, &keys), base, over);
            self.keys = keys;
            let source = m.number("attention.indexer.candidate_source_layer") as usize;
            let size = m.number("attention.indexer.candidate_block_size") as usize;
            if size > 0 && layer == source {
                let most = m.number("attention.indexer.candidate_top_k_blocks") as usize;
                self.stretches = scores
                    .iter()
                    .map(|scores| {
                        let mut tops: Vec<f64> = scores
                            .chunks(size)
                            .map(|part| part.iter().copied().fold(f64::NEG_INFINITY, f64::max))
                            .collect();
                        if let Some(last) = tops.last_mut() {
                            *last = f64::INFINITY;
                        }
                        best(&tops, most)
                    })
                    .collect();
            }
            if size > 0 && layer > source {
                for (scores, stretches) in scores.iter_mut().zip(&self.stretches) {
                    for (row, score) in scores.iter_mut().enumerate() {
                        if !stretches.contains(&(row / size)) {
                            *score = f64::NEG_INFINITY;
                        }
                    }
                }
            }
            self.chosen = scores
                .iter()
                .map(|scores| {
                    let mut chosen = best(scores, TOP);
                    chosen.retain(|&row| scores[row] > f64::NEG_INFINITY);
                    chosen
                })
                .collect();
        } else if ratio == 128 {
            self.chosen = (0..h.len()).map(|t| (0..over(t)).collect()).collect();
        }
        let sinks = m.tensor(&name("attn_sinks.weight"));
        (0..h.len())
            .map(|t| {
                let mut seen: Vec<&Vec<f64>> =
                    raw[..=t].iter().skip((t + 1).saturating_sub(6)).collect();
                if ratio > 0 {
                    seen.extend(self.chosen[t].iter().map(|&row| &self.rows[row]));
                }
                let q = m.times(&name("attn_q_b"), 0, &compressed[t]);
                let mut mixed = Vec::new();
                for (head, q) in q.chunks_exact(HEAD).enumerate() {
                    let q = match m.arch {
                        "deepseek4" => unit(q, EPS),
                        _ => q.to_vec(),
                    };
                    let q = rotated(&q, t as f64, base);
                    let scale = (HEAD as f64).sqrt();
                    let mut scores: Vec<f64> =
                        seen.iter().map(|row| dot(&q, row) / scale).collect();
                    scores.push(sinks[head]);
                    softmax(&mut scores);
                    let mut out = vec![0.0; HEAD];
                    for (row, score) in seen.iter().zip(&scores) {
                        out.iter_mut()
                            .zip(row.iter())
                            .for_each(|(out, x)| *out += score * x);
                    }
                    mixed.extend(rotated(&out, -(t as f64), base));
                }
                // Each group's part of the first map is a run of its rows.
                let group = HEADS / GROUPS * HEAD;
                let narrow: Vec<f64> = mixed
                    .chunks_exact(group)
                    .enumerate()
                    .flat_map(|(index, part)| {
                        let all = m.times(&name("attn_output_a"), 0, part);
                        all[index * NARROW..(index + 1) * NARROW].to_vec()
                    })
                    .collect();
                m.times(&name("attn_output_b"), 0, &narrow)
            })
            .collect()
    }
}

/// Raon 1's matrix of `(n - 1)^2` numbers, by the target and the source.
fn helmert(z: &[f64], n: usize, far: f64) -> Rows {
    let basis = |row: usize, column: usize| {
        let scale = (((column + 1) * (column + 2)) as f64).sqrt();
        match row {
            row if row <= column => 1.0 / scale,
            row if row == column + 1 => -((column + 1) as f64) / scale,
            _ => 0.0,
        }
    };
    let one = |target: usize, source: usize| if target == source { 1.0 } else { 0.0 };
    let even = |target: usize, source: usize| one(target, source) / 2.0 + 0.5 / n as f64;
    let mut rows: Rows = (0..n)
        .map(|target| {
            let entry = |source: usize| -> f64 {
                let parts = z.iter().enumerate();
                parts
                    .map(|(at, z)| basis(target, at / (n - 1)) * z * basis(source, at % (n - 1)))
                    .sum()
            };
            (0..n).map(entry).collect()
        })
        .collect();
    let mut most = 0.0f64;
    for (target, row) in rows.iter().enumerate() {
        for (source, entry) in row.iter().enumerate() {
            most = most.max(-entry / even(target, source));
        }
    }
    for (target, row) in rows.iter_mut().enumerate() {
        for (source, entry) in row.iter_mut().enumerate() {
            let (kept, whole) = (one(target, source), even(target, source));
            *entry = kept + far * (whole + *entry / (1.0 + most) - kept);
        }
    }
    rows
}

/// The sum of a token's streams with these weights.
fn gathered(streams: &[Vec<f64>], weights: &[f64]) -> Vec<f64> {
    (0..D)
        .map(|c| streams.iter().zip(weights).map(|(x, w)| x[c] * w).sum())
        .collect()
}

/// A token's streams after a half of a block put out `out`.
fn joined(streams: &[Vec<f64>], mixes: &Mixes, out: &[f64]) -> Rows {
    (0..streams.len())
        .map(|target| {
            let kept = match &mixes.mix {
                Some(mix) => gathered(streams, &mix[target]),
                None => streams[target].clone(),
            };
            let added = kept.iter().zip(out);
            added
                .map(|(x, out)| x + mixes.write[target] * out)
                .collect()
        })
        .collect()
}

/// Rows for blocks of `ratio`, each rotated by its block's first position.
fn turned(rows: &Rows, ratio: usize, base: f64) -> Rows {
    let numbered = rows.iter().enumerate();
    numbered
        .map(|(block, row)| rotated(row, (block * ratio) as f64, base))
        .collect()
}

fn random_tokens(rng: &mut Rng, count: usize) -> Vec<u32> {
    (0..count)
        .map(|_| (rng.next() % VOCAB as u64) as u32)
        .collect()
}

/// Logits as the oracle has them.
fn exactly(logits: &[f32]) -> Vec<f64> {
    logits.iter().map(|&value| value as f64).collect()
}

#[test]
fn models_with_streams_match_the_oracle() {
    for (tiny, count) in kinds() {
        let model = tiny.load();
        let tokens = random_tokens(&mut Rng(count as u64 * 31 + 7), count);
        // A batch, several, and one token at a time, and on more threads.
        for (threads, batch) in [(1, 256), (1, 1), (3, 7)] {
            let got = logits(&model, &tokens, threads, batch);
            let error = relative_error(&got, &oracle(&tiny, &tokens));
            assert!(error < 1e-4, "{} in batches of {batch}: {error}", tiny.arch);
        }
        // Shorter ones as well, before blocks and windows are full.
        for count in [1, 2, 5, 9] {
            let got = logits(&model, &tokens[..count], 2, 4);
            let error = relative_error(&got, &oracle(&tiny, &tokens[..count]));
            assert!(error < 1e-4, "{} after {count} tokens: {error}", tiny.arch);
        }
    }
}

/// NemoChonk's prediction block reads the hidden states that the scores are
/// made of, after the streams were gathered. It may be in the model's file or in
/// one of its own.
#[test]
fn a_prediction_block_reads_what_the_scores_are_made_of() {
    let tokens = random_tokens(&mut Rng(9), 24);
    for early in [true, false] {
        let tiny = predicting(early);
        let model = tiny.load();
        let expected = Oracle::new(&tiny, &tokens).predict(7, 4);
        let mut alone = tiny.clone();
        alone.tensors.retain(|name, _| {
            name.starts_with("blk.4.") || name == "token_embd.weight" || name == "output.weight"
        });
        for (threads, batch, apart) in [(1, 64, false), (3, 5, false), (2, 7, true)] {
            // Both caches are exact, or the errors of the guesses add up.
            let config = SessionConfig {
                n_ctx: 256,
                threads,
                batch,
                cache: CacheType::F32,
                ..Default::default()
            };
            let mut session = Session::new(Arc::clone(&model), config.clone()).unwrap();
            if apart {
                let block = Session::for_drafting(alone.load(), config);
                session.set_drafter(block.unwrap()).unwrap();
            } else {
                assert!(session.use_predictor().unwrap());
            }
            session.eval(&tokens).unwrap();
            let error = relative_error(session.logits(), &oracle(&tiny, &tokens));
            assert!(error < 1e-4, "in batches of {batch}: {error}");
            let (mut guess, mut scores) = (Vec::new(), Vec::new());
            session.draft(7, 4, &mut guess, &mut |place| {
                assert!(place.tokens.is_empty());
                scores.push(place.scores.to_vec());
                Next::Token(argmax(place.scores) as usize)
            });
            assert_eq!(guess.len(), 4);
            for (place, (scores, expected)) in scores.iter().zip(&expected).enumerate() {
                let error = relative_error(scores, expected);
                assert!(error < 1e-5, "guess {place}, early {early}: {error}");
            }
        }
    }
}

/// Qwen 4 Exp hashes a row of an image as its placeholder, and gives it that
/// token's rows of the table. So rows that are the placeholder's embedding are
/// worth as much as the placeholder.
#[test]
fn media_has_the_n_grams_of_its_placeholder() {
    const PLACEHOLDER: u32 = 7;
    let mut tiny = qwen4(true);
    // Without a placeholder of its own, a file's end of a text is one.
    for named in [true, false] {
        let own = if named { PLACEHOLDER } else { 4 };
        let key = "qwen4exp.ple.image_token_id".to_string();
        match named {
            true => tiny.meta.insert(key, Meta::Number(PLACEHOLDER)),
            false => tiny.meta.remove(&key),
        };
        let model = tiny.load();
        assert!(model.takes_embeddings());
        let mut tokens = random_tokens(&mut Rng(3), 40);
        tokens[11..20].fill(own);
        let row = model.token_row(own).unwrap();
        let media = Media::new(row.repeat(9), D, Layout::Line, 1).unwrap();
        let mut prompt = Prompt::from_tokens(tokens[..11].to_vec());
        prompt.push_media(Arc::new(media));
        prompt.push_tokens(&tokens[20..]);
        let expected = exactly(&logits(&model, &tokens, 1, 64));
        for (threads, batch) in [(1, 64), (3, 7)] {
            let mut session = session(&model, threads, batch, None);
            session.eval_prompt(&prompt, 0).unwrap();
            let error = relative_error(session.logits(), &expected);
            assert!(error < 1e-4, "{own}: {error}");
        }
    }
}

#[test]
fn logits_of_every_token_come_from_one_batch() {
    for (tiny, count) in kinds() {
        let model = tiny.load();
        let tokens = random_tokens(&mut Rng(5), count.min(30));
        let mut session = session(&model, 2, 64, None);
        let mut seen = Vec::new();
        session
            .eval_each(&tokens, |_, logits| seen.push(logits.to_vec()))
            .unwrap();
        for (index, seen) in seen.iter().enumerate() {
            let alone = exactly(&logits(&model, &tokens[..=index], 1, 1));
            let error = relative_error(seen, &alone);
            assert!(error < 1e-4, "{} token {index}: {error}", tiny.arch);
        }
    }
}

#[test]
fn contexts_of_models_with_streams_can_be_cut_back() {
    for (tiny, count) in kinds() {
        let model = tiny.load();
        let mut rng = Rng(count as u64 + 3);
        let tokens = random_tokens(&mut rng, count + 20);
        let mut session = session(&model, 2, 16, None);
        session.eval(&tokens[..count]).unwrap();
        for token in &tokens[count..] {
            session.eval(&[*token]).unwrap();
        }
        // Into the answer, to where the prompt ended, and into the prompt.
        for len in [count + 13, count + 12, count, count - 1, count / 2, 7, 1] {
            session.truncate(len);
            assert_eq!(session.tokens(), &tokens[..len]);
            session.eval(&[9, 30]).unwrap();
            let mut kept = tokens[..len].to_vec();
            kept.extend([9, 30]);
            let fresh = exactly(&logits(&model, &kept, 1, 8));
            let error = relative_error(session.logits(), &fresh);
            assert!(error < 1e-4, "{} back to {len}: {error}", tiny.arch);
            session.truncate(len);
        }
    }
}

#[test]
fn contexts_of_models_with_streams_shift() {
    // One layer's rows depend on their own token and position only, so that
    // a shift leaves what a fresh start has. Where it is not possible, the
    // tokens are read again, and that is so for any number of layers.
    let mut rng = Rng(23);
    let kinds = [
        (hy4(1, 3, &[]), 60),
        (hy4(1, 4, &[true]), 60),
        (flash(), 60),
        (v4(&[4, 128, 0], 1), 200),
        (v41(), 60),
        (glm5(), 60),
        (qwen4(true), 60),
    ];
    for (tiny, count) in kinds {
        let model = tiny.load();
        let tokens = random_tokens(&mut rng, count);
        let mut session = session(&model, 2, 16, None);
        session.eval(&tokens).unwrap();
        session.shift(3, count - 25);
        let mut kept = tokens[..3].to_vec();
        kept.extend(&tokens[count - 22..]);
        assert_eq!(session.tokens(), kept);
        session.eval(&[30, 31]).unwrap();
        kept.extend([30, 31]);
        let fresh = exactly(&logits(&model, &kept, 1, 16));
        let error = relative_error(session.logits(), &fresh);
        assert!(error < 1e-3, "{}: {error}", tiny.arch);
    }
}

#[test]
fn saved_contexts_of_models_with_streams_go_on() {
    for (tiny, count) in kinds() {
        let model = tiny.load();
        let tokens = random_tokens(&mut Rng(41), count + 1);
        for cache in [CacheType::F16, CacheType::F32] {
            let config = SessionConfig {
                n_ctx: 512,
                threads: 2,
                batch: 16,
                cache,
                ..Default::default()
            };
            let new = || Session::new(Arc::clone(&model), config.clone()).unwrap();
            let mut first = new();
            first.eval(&tokens[..count]).unwrap();
            let file = saved(&first);
            let mut second = new();
            second.eval(&[3, 3, 3]).unwrap();
            second.restore(&mut &file[..]).unwrap();
            assert_eq!(second.tokens(), first.tokens());
            for session in [&mut first, &mut second] {
                session.eval(&tokens[count..]).unwrap();
            }
            assert_eq!(first.logits(), second.logits(), "{}", tiny.arch);
            for session in [&mut first, &mut second] {
                session.truncate(count - 2);
                session.eval(&[8]).unwrap();
            }
            assert_eq!(first.logits(), second.logits(), "{}", tiny.arch);
            // A file that ends early is an error.
            for length in (0..file.len()).step_by(file.len() / 40 + 1) {
                assert!(second.restore(&mut &file[..length]).is_err());
            }
        }
    }
}

#[test]
fn sessions_with_streams_share_batches() {
    let mut rng = Rng(19);
    for (tiny, count) in kinds() {
        let model = tiny.load();
        let jobs: Vec<(Vec<u32>, Vec<u32>)> = [3, count / 2, count, 11]
            .into_iter()
            .map(|count| (random_tokens(&mut rng, count), random_tokens(&mut rng, 6)))
            .collect();
        let together = super::together(&model, &jobs);
        for (seen, (prompt, tokens)) in together.iter().zip(&jobs) {
            let mut alone = session(&model, 2, 16, None);
            alone.eval(prompt).unwrap();
            let close = |seen: &[f32], alone: &Session| {
                let error = relative_error(seen, &exactly(alone.logits()));
                assert!(error < 1e-4, "{}: {error}", tiny.arch);
            };
            close(&seen[0], &alone);
            for (token, seen) in tokens.iter().zip(&seen[1..]) {
                alone.eval(&[*token]).unwrap();
                close(seen, &alone);
            }
        }
    }
}

#[test]
fn windows_of_models_with_streams_free_what_they_no_longer_need() {
    for tiny in [flash(), v4(&[4, 0, 128], 0), v41()] {
        let model = tiny.load();
        let mut rng = Rng(67);
        let (mut free, mut whole) = (session(&model, 2, 32, None), session(&model, 2, 32, None));
        let prompt = random_tokens(&mut rng, 900);
        free.start_prompt();
        free.eval(&prompt).unwrap();
        free.start_answer();
        whole.eval(&prompt).unwrap();
        assert!(free.cache_bytes() < whole.cache_bytes(), "{}", tiny.arch);
        for token in random_tokens(&mut rng, 8) {
            free.eval(&[token]).unwrap();
            whole.eval(&[token]).unwrap();
        }
        for session in [&mut free, &mut whole] {
            session.truncate(902);
            session.eval(&[11]).unwrap();
        }
        let error = relative_error(free.logits(), &exactly(whole.logits()));
        assert!(error < 1e-3, "{}: {error}", tiny.arch);
    }
}

/// Loads a file, and runs the model if it loads. Neither may panic.
fn survives(tiny: &Tiny) {
    let Ok(model) = Model::from_bytes(tiny.file()) else {
        return;
    };
    let config = SessionConfig {
        n_ctx: 64,
        threads: 1,
        batch: 8,
        ..Default::default()
    };
    if let Ok(mut session) = Session::new(Arc::new(model), config) {
        let _ = session.eval(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        let _ = session.eval(&[12]);
    }
}

#[test]
fn files_with_wrong_settings_are_refused_or_run() {
    const NUMBERS: [u32; 8] = [0, 1, 2, 3, 7, 1 << 12, 1 << 20, u32::MAX];
    const FLOATS: [f32; 6] = [0.0, -1.0, 1e-30, 1e30, f32::NAN, f32::INFINITY];
    for (tiny, _) in kinds() {
        for (key, value) in &tiny.meta {
            let mut changed: Vec<Option<Meta>> = vec![None, Some(Meta::Flag(true))];
            // One element after another, and a list that is too short.
            fn each<T: Copy>(values: &[T], other: &[T]) -> Vec<Vec<T>> {
                let mut lists = vec![values[..values.len() - 1].to_vec()];
                for index in 0..values.len().min(8) {
                    for &value in other {
                        let mut list = values.to_vec();
                        list[index] = value;
                        lists.push(list);
                    }
                }
                lists
            }
            match value {
                Meta::Number(_) => {
                    changed.extend(NUMBERS.map(|value| Some(Meta::Number(value))));
                }
                Meta::Float(_) => {
                    changed.extend(FLOATS.map(|value| Some(Meta::Float(value))));
                }
                Meta::Flag(value) => changed.push(Some(Meta::Flag(!value))),
                Meta::Text(_) => {
                    changed.extend(["", "score", "logit"].map(|text| Some(Meta::Text(text))));
                }
                Meta::Numbers(values) => {
                    let other = [-1, 0, 1, 3, 4, 128, 1 << 30, i32::MAX];
                    let lists = each(values, &other).into_iter();
                    changed.extend(lists.map(|list| Some(Meta::Numbers(list))));
                }
                Meta::Floats(values) => {
                    let lists = each(values, &FLOATS).into_iter();
                    changed.extend(lists.map(|list| Some(Meta::Floats(list))));
                }
                Meta::Long(values) => {
                    let lists = each(values, &[0, 1, 1 << 31, u64::MAX]).into_iter();
                    changed.extend(lists.map(|list| Some(Meta::Long(list))));
                }
                Meta::Flags(values) => {
                    let lists = each(values, &[false, true]).into_iter();
                    changed.extend(lists.map(|list| Some(Meta::Flags(list))));
                }
            }
            for value in changed {
                let mut wrong = tiny.clone();
                match value {
                    Some(value) => wrong.meta.insert(key.clone(), value),
                    None => wrong.meta.remove(key),
                };
                survives(&wrong);
            }
        }
    }
}

#[test]
fn files_with_wrong_tensors_are_refused() {
    for (tiny, _) in kinds() {
        for (name, tensor) in &tiny.tensors {
            let mut wrong = tiny.clone();
            wrong.tensors.remove(name);
            survives(&wrong);
            // A row too few, where it has rows, or a channel.
            let mut dims = tensor.dims.clone();
            *dims.last_mut().unwrap() -= 1;
            let count: usize = dims.iter().product();
            let data = match &tensor.data {
                Data::Floats(data) => Data::Floats(data[..count].to_vec()),
                Data::Ints(data) => Data::Ints(data[..count].to_vec()),
                Data::Bytes(data) => Data::Bytes(data[..count].to_vec()),
            };
            let mut wrong = tiny.clone();
            wrong.tensors.insert(name.clone(), Tensor { dims, data });
            assert!(
                Model::from_bytes(wrong.file()).is_err(),
                "{} with a shorter {name}",
                tiny.arch
            );
        }
    }
}

#[test]
fn tables_of_small_floats_are_read_and_checked() {
    let (mut tiny, name) = (qwen4(true), "per_layer_token_embd.weight");
    let table = tiny.tensors.get_mut(name).unwrap();
    let count: usize = table.dims.iter().product();
    let bytes = (0..count).map(|index| (index * 37 % 0x48 + index % 2 * 0x80) as u8);
    table.data = Data::Bytes(bytes.collect());
    let model = tiny.load();
    let tokens = random_tokens(&mut Rng(29), 30);
    let got = logits(&model, &tokens, 2, 8);
    let error = relative_error(&got, &oracle(&tiny, &tokens));
    assert!(error < 1e-4, "{error}");
    // What is multiplied by a matrix of them needs the factors of its rows.
    let mut wrong = tiny.clone();
    let matrix = wrong.tensors.get_mut("blk.1.ple_value.weight").unwrap();
    matrix.data = Data::Bytes(vec![0x38; matrix.dims.iter().product()]);
    let error = Model::from_bytes(wrong.file()).err().unwrap().to_string();
    assert!(error.contains("has no scale"), "{error}");
    let mut wrong = tiny.clone();
    wrong.tensors.get_mut(name).unwrap().dims.reverse();
    assert!(Model::from_bytes(wrong.file()).is_err());
    let mut bytes = tiny.file_ending_with(name);
    assert!(Model::from_bytes(bytes.clone()).is_ok());
    bytes.truncate(bytes.len() - 32);
    let error = Model::from_bytes(bytes).err().unwrap().to_string();
    assert!(error.contains("past the end"), "{error}");
}

#[test]
fn tables_of_experts_are_checked() {
    let good = v4(&[4, 0], 2);
    let name = "blk.1.ffn_gate_tid2eid.weight";
    let change = |of: &dyn Fn(&mut Tensor)| {
        let mut wrong = good.clone();
        of(wrong.tensors.get_mut(name).unwrap());
        Model::from_bytes(wrong.file())
            .err()
            .map(|error| error.to_string())
    };
    let expert = |expert: i32| {
        change(&|table| match &mut table.data {
            Data::Ints(data) => data[17] = expert,
            _ => unreachable!(),
        })
    };
    assert_eq!(expert(0), None);
    for wrong in [-1, EXPERTS as i32, i32::MAX, i32::MIN] {
        assert!(expert(wrong).unwrap().contains("that is not there"));
    }
    let shape = change(&|table| table.dims = vec![VOCAB, 2]);
    assert!(shape.unwrap().contains("not a table"));
    let floats = change(&|table| table.data = Data::Floats(vec![1.0; 2 * VOCAB]));
    assert!(floats.unwrap().contains("not a table"));
    // The reader of files does not know the size of integers, so a table
    // that the file ends within is found when it is bound.
    let mut bytes = good.file_ending_with(name);
    assert!(Model::from_bytes(bytes.clone()).is_ok());
    bytes.truncate(bytes.len() - 1);
    let error = Model::from_bytes(bytes).err().unwrap().to_string();
    assert!(error.contains("past the end"), "{error}");
}
