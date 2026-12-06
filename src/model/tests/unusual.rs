//! Tests of the models that differ most from the others: blocks that run
//! several times, adapters in the file, values made in other ways, and
//! recurrent blocks of their own kinds.
//!
//! Each is written as a small random file. `slow` transcribes its math in
//! f64, from llama.cpp's graphs, and reads the file tensor by tensor. What a
//! model keeps of a conversation, and what it makes of a broken file, is
//! checked for all of them alike.

mod speech;

use super::*;
use crate::gguf::Gguf;
use crate::gguf::testing::Builder;
use crate::testing::{fitting, random_weights, type_id};
use slow::{File, Row};

/// The sizes of every file here.
const D: usize = 64;
const HEADS: usize = 4;
const KV: usize = 2;
const WIDTH: usize = D / HEADS;
const FF: usize = 96;
const VOCAB: usize = 40;
const EXPERTS: usize = 5;

/// What is wrong with a file.
#[derive(Clone, Debug, Default)]
enum Change {
    #[default]
    Nothing,
    /// A number of the metadata, or the first of a list, is another one.
    Number(String, i32),
    Float(String, f32),
    /// A tensor is missing, or has a row or 32 columns more.
    Missing(String),
    Longer(String),
    Wider(String),
}

/// A file as it is written.
struct Tiny {
    arch: &'static str,
    ty: TensorType,
    out: Builder,
    rng: Rng,
    change: Change,
    numbers: Vec<String>,
    floats: Vec<String>,
    tensors: Vec<String>,
}

impl Tiny {
    fn new(arch: &'static str, ty: TensorType, change: Change) -> Tiny {
        let tokens: Vec<String> = (0..VOCAB)
            .map(|id| match id {
                0 => "<unk>".to_string(),
                1 => "<s>".to_string(),
                2 => "</s>".to_string(),
                _ => format!("w{id}"),
            })
            .collect();
        let tokens: Vec<&[u8]> = tokens.iter().map(|token| token.as_bytes()).collect();
        let types: Vec<i32> = (0..VOCAB).map(|id| [2, 3, 3, 1][id.min(3)]).collect();
        let mut out = Builder::new();
        out.string("general.architecture", arch)
            .string("tokenizer.ggml.model", "llama")
            .strings("tokenizer.ggml.tokens", &tokens)
            .f32s("tokenizer.ggml.scores", &[0.0; VOCAB])
            .i32s("tokenizer.ggml.token_type", &types);
        Tiny {
            arch,
            ty,
            out,
            rng: Rng(0x5eed),
            change,
            numbers: Vec::new(),
            floats: Vec::new(),
            tensors: Vec::new(),
        }
    }

    /// The metadata that all of them have. `kv` is for models with as many
    /// heads in every layer.
    fn start(&mut self, layers: usize, kv: usize) {
        self.set("context_length", 2048);
        self.set("embedding_length", D);
        self.set("block_count", layers);
        self.set("feed_forward_length", FF);
        self.float("attention.layer_norm_rms_epsilon", 1e-5);
        if kv > 0 {
            self.set("attention.head_count", HEADS);
            self.set("attention.head_count_kv", kv);
        }
    }

    fn set(&mut self, key: &str, value: usize) {
        let value = match &self.change {
            Change::Number(name, other) if name == key => *other as u32,
            _ => value as u32,
        };
        self.numbers.push(key.to_string());
        self.out.u32(&format!("{}.{key}", self.arch), value);
    }

    fn list(&mut self, key: &str, values: &[i32]) {
        let mut values = values.to_vec();
        if let Change::Number(name, other) = &self.change {
            if name == key {
                values[0] = *other;
            }
        }
        self.numbers.push(key.to_string());
        self.out.i32s(&format!("{}.{key}", self.arch), &values);
    }

    fn float(&mut self, key: &str, value: f32) {
        let value = match &self.change {
            Change::Float(name, other) if name == key => *other,
            _ => value,
        };
        self.floats.push(key.to_string());
        self.out.f32(&format!("{}.{key}", self.arch), value);
    }

    /// A tensor with its shape as files have it, in the type of the model's
    /// matrices or in floats around `middle`.
    fn tensor(&mut self, name: &str, dims: &[usize], middle: Option<f32>, reach: f32) {
        let mut dims = dims.to_vec();
        let last = dims.len() - 1;
        match &self.change {
            Change::Missing(which) if which == name => return,
            Change::Longer(which) if which == name => dims[last] += 1,
            Change::Wider(which) if which == name => dims[0] += 32,
            _ => {}
        }
        self.tensors.push(name.to_string());
        let shape: Vec<u64> = dims.iter().map(|&size| size as u64).collect();
        let count = dims.iter().product();
        match middle {
            None => {
                let ty = fitting(self.ty, dims[0]);
                let data = random_weights(&mut self.rng, ty, count, reach);
                self.out.tensor(name, &shape, type_id(ty), data);
            }
            Some(middle) => {
                let values = self.rng.floats(count, middle - reach, middle + reach);
                self.out.tensor_f32(name, &shape, &values);
            }
        }
    }

    /// `{name}.weight`, a matrix.
    fn matrix(&mut self, name: &str, rows: usize, cols: usize) {
        let reach = 1.5 / (cols as f32).sqrt();
        self.tensor(&format!("{name}.weight"), &[cols, rows], None, reach);
    }

    /// `{name}.weight`, a matrix per expert.
    fn stack(&mut self, name: &str, rows: usize, cols: usize) {
        let dims = [cols, rows, EXPERTS];
        self.tensor(&format!("{name}.weight"), &dims, None, 0.2);
    }

    /// Floats, of any shape.
    fn vector(&mut self, name: &str, dims: &[usize], middle: f32, reach: f32) {
        self.tensor(name, dims, Some(middle), reach);
    }

    fn bias(&mut self, name: &str, len: usize) {
        self.vector(&format!("{name}.bias"), &[len], 0.0, 0.2);
    }

    fn norms(&mut self, block: usize, parts: &[&str]) {
        for part in parts {
            self.vector(&format!("blk.{block}.{part}.weight"), &[D], 1.0, 0.3);
        }
    }

    /// The embeddings, and what comes after the last block.
    fn ends(&mut self, gains: bool) {
        self.tensor("token_embd.weight", &[D, VOCAB], None, 1.0);
        if gains {
            self.vector("output_norm.weight", &[D], 1.0, 0.3);
        }
        self.matrix("output", VOCAB, D);
    }

    fn attention(&mut self, block: usize, kv: usize) {
        self.valueless(block, kv);
        self.matrix(&format!("blk.{block}.attn_v"), kv * WIDTH, D);
    }

    /// Attention whose values come from elsewhere.
    fn valueless(&mut self, block: usize, kv: usize) {
        let name = |part: &str| format!("blk.{block}.attn_{part}");
        self.matrix(&name("q"), D, D);
        self.matrix(&name("k"), kv * WIDTH, D);
        self.matrix(&name("output"), D, D);
    }

    fn network(&mut self, block: usize) {
        self.matrix(&format!("blk.{block}.ffn_gate"), FF, D);
        self.matrix(&format!("blk.{block}.ffn_up"), FF, D);
        self.matrix(&format!("blk.{block}.ffn_down"), D, FF);
    }

    fn experts(&mut self, block: usize) {
        self.matrix(&format!("blk.{block}.ffn_gate_inp"), EXPERTS, D);
        self.stack(&format!("blk.{block}.ffn_gate_exps"), FF, D);
        self.stack(&format!("blk.{block}.ffn_up_exps"), FF, D);
        self.stack(&format!("blk.{block}.ffn_down_exps"), D, FF);
    }

    /// A Mamba 2 block of 4 heads in 2 groups, with a state of 8.
    fn mamba2(&mut self, block: usize) {
        let name = |part: &str| format!("blk.{block}.ssm_{part}");
        let channels = D + 4 * 8;
        self.matrix(&name("in"), D + channels + 4, D);
        self.vector(&name("conv1d.weight"), &[4, channels], 0.0, 0.5);
        self.bias(&name("conv1d"), channels);
        self.bias(&name("dt"), 4);
        self.vector(&name("a"), &[1, 4], -1.5, 0.3);
        self.vector(&name("d"), &[1, 4], 1.0, 0.3);
        self.vector(&name("norm.weight"), &[D / 2, 2], 1.0, 0.3);
        self.matrix(&name("out"), D, D);
    }
}

const NORMS: [&str; 2] = ["attn_norm", "ffn_norm"];
const FOUR_NORMS: [&str; 4] = [
    "attn_norm",
    "post_attention_norm",
    "ffn_norm",
    "post_ffw_norm",
];

fn nanbeige(t: &mut Tiny) {
    t.start(2, KV);
    t.set("num_loops", 2);
    t.ends(true);
    for i in 0..2 {
        t.norms(i, &NORMS);
        t.attention(i, KV);
        t.network(i);
    }
}

/// Two blocks to a stack, the low one run twice for the high one, two times
/// over.
fn hrm_text(t: &mut Tiny) {
    t.start(12, HEADS);
    t.set("hrm.layers_per_stack", 2);
    t.set("hrm.h_cycles", 2);
    t.set("hrm.l_cycles", 2);
    t.float("embedding_scale", 2.0);
    t.ends(false);
    t.vector("hrm.z_l_init", &[D], 0.0, 1.0);
    for i in 0..4 {
        t.attention(i, HEADS);
        t.matrix(&format!("blk.{i}.attn_gate"), D, D);
        t.network(i);
    }
}

/// Windowed layers, and every third one over everything.
fn ricursive(t: &mut Tiny) {
    t.start(4, KV);
    t.set("attention.sliding_window", 4);
    t.list("attention.sliding_window_pattern", &[1, 1, 0, 1]);
    t.out.f32s("ricursive.swiglu_clamp", &[0.5, 0.0, 0.3, 1.0]);
    t.ends(true);
    for i in 0..4 {
        t.norms(i, &FOUR_NORMS);
        t.attention(i, KV);
        for part in ["q", "k"] {
            t.vector(
                &format!("blk.{i}.attn_{part}_norm.weight"),
                &[WIDTH],
                1.0,
                0.3,
            );
        }
        t.vector(&format!("blk.{i}.attn_vres_lambda.weight"), &[1], 0.0, 1.0);
        t.matrix(&format!("blk.{i}.attn_gate"), D, D);
        t.network(i);
    }
}

/// A plain layer, then two with experts for the network and the values.
fn k2_horizon(t: &mut Tiny) {
    t.start(3, KV);
    t.set("attention.group_norm_groups", 4);
    t.set("expert_count", EXPERTS);
    t.set("expert_used_count", 2);
    t.set("attention.value_expert_count", EXPERTS);
    t.set("attention.value_expert_used_count", 2);
    t.float("expert_weights_scale", 2.0);
    t.ends(true);
    for i in 0..3 {
        t.norms(i, &NORMS);
        let name = |part: &str| format!("blk.{i}.attn_{part}");
        t.vector(&name("q_norm.weight"), &[D], 1.0, 0.3);
        t.vector(&name("k_norm.weight"), &[KV * WIDTH], 1.0, 0.3);
        t.matrix(&name("gate"), D, D);
        if i == 0 {
            t.attention(i, KV);
            t.network(i);
            continue;
        }
        t.valueless(i, KV);
        t.matrix(&name("v_gate"), EXPERTS, D);
        t.bias(&name("v_gate"), EXPERTS);
        t.stack(&name("v_exps"), KV * WIDTH, D);
        t.experts(i);
        t.bias(&format!("blk.{i}.exp_probs_b"), EXPERTS);
    }
}

fn limite(t: &mut Tiny) {
    t.start(4, KV);
    t.float("attention.scale", 0.2);
    t.float("attention.xsa_epsilon", 1e-6);
    t.set("attention.sliding_window", 4);
    t.list("attention.sliding_window_pattern", &[1, 1, 0, 1]);
    t.out
        .f32s("limite.final_logit_sigmoid_capping", &[20.0, 1.5, 6.0]);
    t.set("mudd.tap_count", 3);
    let taps = [-1, -1, -1, -1, -1, -1, 0, 1, 2, 0, 2, 3];
    t.list("mudd.tap_indices", &taps);
    t.ends(false);
    t.matrix("value_embd", VOCAB, KV * WIDTH);
    for i in 0..4 {
        t.attention(i, KV);
        t.network(i);
        let name = |part: &str| format!("blk.{i}.{part}.weight");
        t.vector(&name("attn_resid_scale"), &[1], 0.9, 0.1);
        t.vector(&name("ffn_resid_scale"), &[1], 0.8, 0.1);
        t.matrix(&format!("blk.{i}.attn_gate"), HEADS, D);
        if i != 1 {
            t.matrix(&format!("blk.{i}.attn_ve_gate"), KV, D);
            t.vector(&name("attn_xsa_alpha"), &[HEADS], 0.0, 1.0);
        }
        if i >= 2 {
            t.matrix(&format!("blk.{i}.mudd_down"), 12, D);
            t.matrix(&format!("blk.{i}.mudd_up"), 6, 12);
            t.vector(&format!("blk.{i}.mudd_up.bias"), &[6], 0.3, 0.1);
        }
    }
}

/// Two adapters, switched on by tokens 12 and 8 of the prompt.
fn graniteswitch(t: &mut Tiny) {
    t.start(2, KV);
    t.float("logit_scale", 2.0);
    t.float("residual_scale", 0.5);
    t.float("embedding_scale", 3.0);
    t.float("attention.scale", 0.2);
    t.set("adapters.count", 2);
    t.set("adapters.lora_rank", 4);
    t.list("adapters.token_ids_activate", &[12, 8]);
    t.list("adapters.token_ids_substitute", &[5, 7]);
    t.ends(true);
    for i in 0..2 {
        t.norms(i, &NORMS);
        t.attention(i, KV);
        t.network(i);
        for (part, rows, cols) in [
            ("attn_q", D, D),
            ("attn_k", KV * WIDTH, D),
            ("attn_v", KV * WIDTH, D),
            ("attn_output", D, D),
            ("ffn_gate", FF, D),
            ("ffn_up", FF, D),
            ("ffn_down", D, FF),
        ] {
            t.vector(&format!("blk.{i}.{part}.lora_a"), &[cols, 4, 3], 0.0, 0.3);
            t.vector(&format!("blk.{i}.{part}.lora_b"), &[4, rows, 3], 0.0, 0.3);
        }
    }
}

/// What RWKV's distillations of Qwen have of Qwen.
fn rwkv_qwen(t: &mut Tiny, blocks: usize) {
    t.start(blocks, 0);
    t.set("attention.head_count", 0);
    t.set("wkv.head_size", WIDTH);
    t.ends(true);
    for i in 0..blocks {
        t.norms(i, &NORMS);
        t.network(i);
        t.matrix(&format!("blk.{i}.time_mix_output"), D, D);
    }
}

fn arwkv7(t: &mut Tiny) {
    rwkv_qwen(t, 2);
    for i in 0..2 {
        let name = |part: &str| format!("blk.{i}.time_mix_{part}");
        for (letter, rank) in [("w", 8), ("a", 6), ("v", 6), ("g", 16)] {
            t.matrix(&name(&format!("{letter}1")), rank, D);
            t.matrix(&name(&format!("{letter}2")), D, rank);
            if letter != "g" {
                t.vector(&name(&format!("{letter}0.weight")), &[D], 0.0, 0.5);
            }
        }
        t.vector(&name("lerp_fused.weight"), &[D, 1, 1, 6], 0.5, 0.3);
        t.vector(&name("k_k.weight"), &[D], 0.8, 0.1);
        t.vector(&name("k_a.weight"), &[D], 0.6, 0.1);
        t.vector(&name("r_k.weight"), &[D], 0.0, 0.2);
        for part in ["key", "value", "receptance"] {
            t.matrix(&name(part), D, D);
        }
        t.vector(&name("ln.weight"), &[D], 1.0, 0.3);
        t.bias(&name("ln"), D);
    }
}

fn rwkv6qwen2(t: &mut Tiny) {
    rwkv_qwen(t, 2);
    t.set("attention.head_count_kv", KV);
    for i in 0..2 {
        let name = |part: &str| format!("blk.{i}.time_mix_{part}");
        t.matrix(&name("w1"), 20, D);
        t.vector(&name("w2.weight"), &[4, D, 5], 0.0, 0.5);
        t.vector(&name("lerp_x.weight"), &[D, 1, 1], 0.5, 0.3);
        t.vector(&name("lerp_fused.weight"), &[D, 1, 1, 5], 0.5, 0.3);
        t.vector(&name("decay.weight"), &[D], -1.0, 0.5);
        t.matrix(&name("decay_w1"), 8, D);
        t.matrix(&name("decay_w2"), D, 8);
        for (part, rows) in [
            ("key", KV * WIDTH),
            ("value", KV * WIDTH),
            ("receptance", D),
        ] {
            t.matrix(&name(part), rows, D);
            t.bias(&name(part), rows);
        }
        t.matrix(&name("gate"), D, D);
    }
}

/// Mamba blocks of 4 heads, and attention in every other layer.
fn plamo2(t: &mut Tiny) {
    t.start(4, 0);
    t.list("attention.head_count", &[0, HEADS as i32, 0, HEADS as i32]);
    t.list("attention.head_count_kv", &[0, KV as i32, 0, KV as i32]);
    t.set("attention.key_length", WIDTH);
    t.set("ssm.state_size", 8);
    t.set("ssm.conv_kernel", 4);
    t.set("ssm.time_step_rank", 4);
    t.set("ssm.inner_size", D);
    t.set("ssm.group_count", 0);
    t.ends(true);
    for i in 0..4 {
        let name = |part: &str| format!("blk.{i}.{part}");
        t.norms(i, &NORMS);
        t.vector(&name("post_attention_norm"), &[D], 1.0, 0.3);
        t.vector(&name("post_ffw_norm"), &[D], 1.0, 0.3);
        t.matrix(&name("ffn_up"), 2 * FF, D);
        t.matrix(&name("ffn_down"), D, FF);
        if i % 2 == 1 {
            t.matrix(&name("attn_qkv"), D + 2 * KV * WIDTH, D);
            t.matrix(&name("attn_output"), D, D);
            t.vector(&name("attn_q_norm.weight"), &[WIDTH, HEADS], 1.0, 0.3);
            t.vector(&name("attn_k_norm.weight"), &[WIDTH, KV], 1.0, 0.3);
            continue;
        }
        t.matrix(&name("ssm_in"), 2 * D, D);
        t.vector(&name("ssm_conv1d.weight"), &[4, D], 0.0, 0.5);
        t.matrix(&name("ssm_x"), 64 + 16, D);
        t.matrix(&name("ssm_dt"), 4, 64);
        t.bias(&name("ssm_dt"), 4);
        t.vector(&name("ssm_a"), &[4], -1.5, 0.3);
        t.vector(&name("ssm_d"), &[4], 1.0, 0.3);
        t.matrix(&name("ssm_out"), D, D);
        for (part, len) in [("dt", 64), ("b", 8), ("c", 8)] {
            t.vector(&name(&format!("ssm_{part}_norm")), &[len], 1.0, 0.3);
        }
    }
}

fn minimax_01(t: &mut Tiny) {
    t.start(4, KV);
    t.float("residual_scale", 3.5);
    t.set("expert_count", EXPERTS);
    t.set("expert_used_count", 2);
    t.set("rope.dimension_count", WIDTH / 2);
    t.list("attention.recurrent_layers", &[1, 0, 1, 1]);
    t.ends(true);
    for i in 0..4 {
        t.norms(i, &NORMS);
        t.experts(i);
        if i == 1 {
            t.attention(i, KV);
            continue;
        }
        t.norms(i, &["attn_norm_2"]);
        t.matrix(&format!("blk.{i}.attn_qkv"), 3 * D, D);
        t.matrix(&format!("blk.{i}.attn_gate"), D, D);
        t.matrix(&format!("blk.{i}.attn_output"), D, D);
    }
}

fn zaya1(t: &mut Tiny) {
    let (router, channels) = (24, D + KV * WIDTH);
    t.start(3, KV);
    t.set("rope.dimension_count", WIDTH / 2);
    t.set("ssm.conv_kernel", 2);
    t.set("expert_count", EXPERTS);
    t.set("expert_used_count", 1);
    t.ends(true);
    t.vector("res_scale_in.weight", &[D], 1.2, 0.2);
    t.vector("res_scale_in.bias", &[D], 0.0, 0.2);
    for i in 0..3 {
        let name = |part: &str| format!("blk.{i}.{part}");
        t.norms(i, &NORMS);
        t.attention(i, KV);
        t.vector(&name("ssm_conv1d.weight"), &[2, channels], 0.0, 0.8);
        t.bias(&name("ssm_conv1d"), channels);
        t.vector(
            &name("cca_conv_grp.weight"),
            &[WIDTH, WIDTH, HEADS + KV, 2],
            0.0,
            0.4,
        );
        t.bias(&name("cca_conv_grp"), channels);
        t.vector(&name("cca_temp.weight"), &[KV], 1.0, 0.3);
        for half in ["attn", "ffn"] {
            t.norms(
                i,
                &[
                    &format!("{half}_res_scale_hs"),
                    &format!("{half}_resid_scale"),
                ],
            );
            t.bias(&name(&format!("{half}_resid_scale")), D);
        }
        t.matrix(&name("ffn_gate_inp"), router, D);
        t.bias(&name("ffn_gate_inp"), router);
        if i > 0 {
            t.vector(&name("ffn_router_eda.weight"), &[router], 0.5, 0.2);
        }
        t.vector(&name("ffn_router_norm.weight"), &[router], 1.0, 0.3);
        for part in ["fc1", "fc2"] {
            t.matrix(&name(&format!("ffn_router_{part}")), router, router);
            t.bias(&name(&format!("ffn_router_{part}")), router);
        }
        t.vector(
            &name("ffn_router_out.weight"),
            &[router, EXPERTS + 1],
            0.0,
            1.5,
        );
        t.vector(&name("exp_probs_b.bias"), &[EXPERTS + 1], 0.0, 0.1);
        t.stack(&name("ffn_gate_up_exps"), 2 * FF, D);
        t.stack(&name("ffn_down_exps"), D, FF);
    }
}

/// Two passes over a Mamba block, attention and a Mamba block.
fn metis16(t: &mut Tiny) {
    let (passes, streams, memory, route, latent, rank) = (2, 3, 24, 20, 32, 8);
    let kv = KV as i32;
    t.start(3 * passes, 0);
    t.set("attention.head_count", HEADS);
    t.list("attention.head_count_kv", &[0, kv, 0, 0, kv, 0]);
    t.set("expert_count", EXPERTS);
    t.set("expert_used_count", 2);
    t.set("moe_latent_size", latent);
    t.set("hyper_connection.count", streams);
    t.set("metis.pass_count", passes);
    t.set("metis.memory_length", memory);
    t.set("metis.route_length", route);
    t.float("metis.continuation_logit_limit", 4.0);
    t.set("attention.pass_lora_rank", rank);
    t.float("ssm.norm_epsilon", 0.01);
    t.set("ssm.conv_kernel", 4);
    t.set("ssm.inner_size", D);
    t.set("ssm.state_size", 8);
    t.set("ssm.time_step_rank", 4);
    t.set("ssm.group_count", 2);
    t.ends(true);
    t.vector("stream_embd.weight", &[streams, D], 0.0, 0.4);
    t.matrix("depth_mem_state_write", memory, D);
    t.matrix("depth_mem_meta_write", memory, route + 3);
    t.vector(
        "depth_mem_entry_bias.weight",
        &[memory, 2 * passes],
        0.0,
        0.4,
    );
    for (part, rows, cols) in [
        ("query", memory, D),
        ("key", memory, memory),
        ("value", memory, memory),
        ("out", D, memory),
    ] {
        t.matrix(&format!("depth_mem_{part}"), rows, cols);
        t.bias(&format!("depth_mem_{part}"), rows);
    }
    for (part, cols) in [("state", D), ("retr", D), ("diff", D), ("hist", route)] {
        t.matrix(&format!("depth_mem_route_{part}"), route, cols);
    }
    t.bias("depth_mem_route", route);
    t.vector("depth_mem_stream_gate.weight", &[D, streams], 0.0, 0.2);
    t.bias("depth_mem_stream_gate", streams);
    for (part, cols) in [("state", D), ("retr", D), ("diff", D), ("route", route)] {
        t.matrix(&format!("cont_hidden_{part}"), route, cols);
    }
    t.bias("cont_hidden", route);
    t.matrix("cont_output", 1, route);
    t.bias("cont_output", 1);
    for i in 0..3 {
        let name = |part: &str| format!("blk.{i}.{part}");
        t.norms(i, &NORMS);
        for half in ["attn", "ffn"] {
            let name = |part: &str| name(&format!("hc_{half}_{part}.weight"));
            t.vector(&name("mix"), &[streams, streams, passes], 0.3, 0.3);
            t.vector(&name("read"), &[streams, passes], 0.3, 0.2);
            t.vector(&name("write"), &[streams, passes], 0.3, 0.2);
        }
        if i == 1 {
            let width = D + 2 * KV * WIDTH;
            t.matrix(&name("attn_qkv"), width, D);
            t.matrix(&name("attn_output"), D, D);
            t.matrix(&name("attn_pass_lora_down"), rank, D);
            t.matrix(&name("attn_pass_lora_up"), width, rank);
            t.vector(&name("attn_pass_gate.weight"), &[passes], 0.0, 1.0);
        } else {
            t.mamba2(i);
        }
        t.matrix(&name("ffn_latent_down"), latent, D);
        t.matrix(&name("ffn_latent_up"), D, latent);
        t.matrix(&name("ffn_gate_inp"), EXPERTS, latent + route);
        t.bias(&name("ffn_gate_inp"), EXPERTS);
        t.bias(&name("exp_probs_b"), EXPERTS);
        t.vector(&name("ffn_exp_embd.weight"), &[route, EXPERTS], 0.0, 0.8);
        t.stack(&name("ffn_gate_up_exps"), 2 * FF, latent);
        t.stack(&name("ffn_down_exps"), latent, FF);
        t.matrix(&name("ffn_gate_shexp"), 64, latent);
        t.matrix(&name("ffn_up_shexp"), 64, latent);
        t.matrix(&name("ffn_down_shexp"), latent, 64);
    }
}

/// A model: its name, what writes its file, and its math.
type Case = (&'static str, fn(&mut Tiny), fn(&File, &[u32]) -> Row);

const CASES: [Case; 16] = [
    ("nanbeige", nanbeige, slow::nanbeige),
    ("hrm_text", hrm_text, slow::hrm_text),
    ("ricursive", ricursive, slow::ricursive),
    ("k2-horizon", k2_horizon, slow::k2_horizon),
    ("limite", limite, slow::limite),
    ("graniteswitch", graniteswitch, slow::graniteswitch),
    ("arwkv7", arwkv7, slow::arwkv7),
    ("rwkv6qwen2", rwkv6qwen2, slow::rwkv6qwen2),
    ("plamo2", plamo2, slow::plamo2),
    ("minimax-01", minimax_01, slow::minimax_01),
    ("zaya1", zaya1, slow::zaya1),
    ("metis16", metis16, slow::metis16),
    ("qwen3tts", speech::qwen3tts, speech::slow_qwen3tts),
    ("moshi", speech::moshi, speech::slow_moshi),
    ("pockettts", speech::pockettts, speech::slow_pockettts),
    ("zonos3", speech::zonos3, speech::slow_zonos3),
];

fn write(case: &Case, ty: TensorType, change: Change) -> Tiny {
    let mut tiny = Tiny::new(case.0, ty, change);
    (case.1)(&mut tiny);
    tiny
}

fn open(case: &Case, ty: TensorType) -> Arc<Model> {
    let bytes = write(case, ty, Change::Nothing).out.build();
    Arc::new(Model::from_bytes(bytes).unwrap_or_else(|error| panic!("{}: {error}", case.0)))
}

/// The file of the model called `name` here, for the tests of GPUs.
pub(in crate::model) fn file(name: &str, ty: TensorType) -> Option<Vec<u8>> {
    let case = CASES.iter().find(|case| case.0 == name)?;
    Some(write(case, ty, Change::Nothing).out.build())
}

/// The models' math, as plainly as it goes.
mod slow {
    use super::*;
    use crate::tensor::quant::dequantize_row;

    pub type Row = Vec<f64>;

    /// A model file, read as f64.
    pub struct File(pub Gguf);

    pub fn each(rows: &[Row], f: impl Fn(&Row) -> Row) -> Vec<Row> {
        rows.iter().map(f).collect()
    }

    pub fn add(x: &mut [f64], y: &[f64]) {
        x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
    }

    pub fn scaled(x: &[f64], scale: f64) -> Row {
        x.iter().map(|x| x * scale).collect()
    }

    pub fn times(x: &[f64], y: &[f64]) -> Row {
        x.iter().zip(y).map(|(x, y)| x * y).collect()
    }

    pub fn map(x: &[f64], f: impl Fn(f64) -> f64) -> Row {
        x.iter().map(|&x| f(x)).collect()
    }

    pub fn dot(x: &[f64], y: &[f64]) -> f64 {
        x.iter().zip(y).map(|(x, y)| x * y).sum()
    }

    pub fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    pub fn silu(x: f64) -> f64 {
        x * sigmoid(x)
    }

    pub fn softplus(x: f64) -> f64 {
        x.exp().ln_1p()
    }

    /// GELU by the series of the error function.
    fn gelu(x: f64) -> f64 {
        let z = x / std::f64::consts::SQRT_2;
        let (mut term, mut sum) = (z, z);
        for n in 1..200 {
            term *= -z * z / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        0.5 * x * (1.0 + sum * std::f64::consts::FRAC_2_SQRT_PI)
    }

    pub fn softmax(x: &[f64]) -> Row {
        let top = x.iter().copied().fold(f64::MIN, f64::max);
        let x = map(x, |x| (x - top).exp());
        scaled(&x, 1.0 / x.iter().sum::<f64>())
    }

    pub fn rms(x: &[f64], eps: f64) -> Row {
        scaled(x, 1.0 / (dot(x, x) / x.len() as f64 + eps).sqrt())
    }

    /// To a length of one.
    fn unit(x: &[f64], eps: f64) -> Row {
        scaled(x, 1.0 / dot(x, x).sqrt().max(eps))
    }

    fn mean(rows: &[Row]) -> Row {
        let mut out = vec![0.0; rows[0].len()];
        rows.iter().for_each(|row| add(&mut out, row));
        scaled(&out, 1.0 / rows.len() as f64)
    }

    /// Each head's RMS norm, with the gains of `gains`, which repeat when they
    /// are those of one head.
    pub fn head_norm(x: &[f64], gains: &[f64], eps: f64) -> Row {
        let heads: Row = x.chunks(WIDTH).flat_map(|head| rms(head, eps)).collect();
        let gains = gains.iter().cycle();
        heads.iter().zip(gains).map(|(x, gain)| x * gain).collect()
    }

    /// Rotates the first `dims` elements of every head.
    fn rotate(x: &mut [f64], position: usize, dims: usize, base: f64, pairs: bool) {
        for head in x.chunks_mut(WIDTH) {
            for i in 0..dims / 2 {
                let angle = position as f64 * base.powf(-2.0 * i as f64 / dims as f64);
                let (a, b) = match pairs {
                    true => (2 * i, 2 * i + 1),
                    false => (i, i + dims / 2),
                };
                let (x, y) = (head[a], head[b]);
                head[a] = x * angle.cos() - y * angle.sin();
                head[b] = x * angle.sin() + y * angle.cos();
            }
        }
    }

    pub fn rotate_all(rows: &mut [Row], dims: usize, pairs: bool) {
        for (position, row) in rows.iter_mut().enumerate() {
            rotate(row, position, dims, 10000.0, pairs);
        }
    }

    /// Attention over rows of heads, side by side.
    pub fn attend([q, k, v]: &[Vec<Row>; 3], scale: f64, window: usize) -> Vec<Row> {
        let shared = q[0].len() / k[0].len();
        (0..q.len())
            .map(|token| {
                let first = match window {
                    0 => 0,
                    window => (token + 1).saturating_sub(window),
                };
                let heads = q[token].chunks(WIDTH).enumerate();
                heads
                    .flat_map(|(head, query)| {
                        let at = head / shared * WIDTH;
                        let of = |rows: &[Row], row: usize| rows[row][at..at + WIDTH].to_vec();
                        let scores: Row = (first..=token)
                            .map(|past| dot(query, &of(k, past)) * scale)
                            .collect();
                        let mut out = vec![0.0; WIDTH];
                        for (past, weight) in (first..=token).zip(softmax(&scores)) {
                            add(&mut out, &scaled(&of(v, past), weight));
                        }
                        out
                    })
                    .collect()
            })
            .collect()
    }

    /// The best of `scores` and `bias`.
    pub fn best(scores: &[f64], bias: &[f64], count: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..scores.len()).collect();
        let key = |i: usize| scores[i] + bias.get(i).unwrap_or(&0.0);
        order.sort_by(|&a, &b| key(b).total_cmp(&key(a)));
        order.truncate(count);
        order
    }

    impl File {
        pub fn has(&self, name: &str) -> bool {
            self.0.tensor(name).is_some()
        }

        pub fn tensor(&self, name: &str) -> Row {
            let info = self.0.tensor(name).unwrap_or_else(|| panic!("{name}"));
            let mut out = vec![0.0f32; info.n_elements()];
            dequantize_row(info.ty.unwrap(), self.0.tensor_data(info), &mut out);
            out.iter().map(|x| *x as f64).collect()
        }

        fn optional(&self, name: &str) -> Row {
            match self.has(name) {
                true => self.tensor(name),
                false => Row::new(),
            }
        }

        pub fn float(&self, key: &str) -> f64 {
            let arch = self.0.get_str("general.architecture").unwrap();
            self.0.get_f32(&format!("{arch}.{key}")).unwrap() as f64
        }

        pub fn eps(&self) -> f64 {
            self.float("attention.layer_norm_rms_epsilon")
        }

        /// A matrix, and its bias, times a vector.
        pub fn times(&self, name: &str, x: &[f64]) -> Row {
            let weights = self.tensor(&format!("{name}.weight"));
            let mut out: Row = weights.chunks(x.len()).map(|row| dot(row, x)).collect();
            add(&mut out, &self.optional(&format!("{name}.bias")));
            out
        }

        /// The matrix of expert `index` times a vector.
        fn expert(&self, name: &str, index: usize, count: usize, x: &[f64]) -> Row {
            let weights = self.tensor(&format!("{name}.weight"));
            let size = weights.len() / count;
            let weights = &weights[index * size..(index + 1) * size];
            weights.chunks(x.len()).map(|row| dot(row, x)).collect()
        }

        /// An RMS norm, with gains where the file has some.
        pub fn norm(&self, name: &str, x: &[f64]) -> Row {
            let out = rms(x, self.eps());
            let gains = [format!("{name}.weight"), name.to_string()];
            match gains.iter().find(|name| self.has(name)) {
                Some(name) => times(&out, &self.tensor(name)),
                None => out,
            }
        }

        pub fn embed(&self, tokens: &[u32]) -> Vec<Row> {
            let table = self.tensor("token_embd.weight");
            let row = |&token: &u32| table[token as usize * D..(token as usize + 1) * D].to_vec();
            tokens.iter().map(row).collect()
        }

        /// The logits of the last row.
        pub fn finish(&self, x: &[Row]) -> Row {
            self.times("output", &self.norm("output_norm", &x[x.len() - 1]))
        }

        /// The projections of every row, from three matrices or one.
        pub fn qkv(&self, block: usize, h: &[Row]) -> [Vec<Row>; 3] {
            let name = |part: &str| format!("blk.{block}.attn_{part}");
            if self.has(&name("qkv.weight")) {
                let all = each(h, |h| self.times(&name("qkv"), h));
                let kv = KV * WIDTH;
                let part = |from: usize, len: usize| each(&all, |x| x[from..from + len].to_vec());
                return [part(0, D), part(D, kv), part(D + kv, kv)];
            }
            ["q", "k", "v"].map(|part| each(h, |h| self.times(&name(part), h)))
        }

        pub fn network(&self, block: usize, h: &[f64]) -> Row {
            let name = |part: &str| format!("blk.{block}.ffn_{part}");
            let gate = map(&self.times(&name("gate"), h), silu);
            self.times(&name("down"), &times(&gate, &self.times(&name("up"), h)))
        }

        /// What the chosen experts make of `h` together.
        pub fn experts(&self, block: usize, h: &[f64], chosen: &[(usize, f64)]) -> Row {
            let name = |part: &str| format!("blk.{block}.ffn_{part}_exps");
            let mut out = vec![0.0; h.len()];
            for &(expert, weight) in chosen {
                let of = |part: &str, x: &[f64]| self.expert(&name(part), expert, EXPERTS, x);
                let (gate, up) = match self.has(&format!("{}.weight", name("gate_up"))) {
                    true => {
                        let both = of("gate_up", h);
                        (both[..FF].to_vec(), both[FF..].to_vec())
                    }
                    false => (of("gate", h), of("up", h)),
                };
                let inner = times(&map(&gate, silu), &up);
                add(&mut out, &scaled(&of("down", &inner), weight));
            }
            out
        }

        /// Attention with nothing unusual about it but how much of a head
        /// rotates, and how.
        pub fn attention(&self, block: usize, h: &[Row], dims: usize, pairs: bool) -> Vec<Row> {
            let mut qkv = self.qkv(block, h);
            rotate_all(&mut qkv[0], dims, pairs);
            rotate_all(&mut qkv[1], dims, pairs);
            let y = attend(&qkv, 1.0 / (WIDTH as f64).sqrt(), 0);
            each(&y, |y| self.times(&format!("blk.{block}.attn_output"), y))
        }

        /// A block of both halves, each behind a norm. `mix` and `network` are
        /// the halves.
        pub fn block(
            &self,
            block: usize,
            x: &mut [Row],
            mix: impl Fn(&[Row]) -> Vec<Row>,
            network: impl Fn(usize, &Row) -> Row,
        ) {
            let name = |part: &str| format!("blk.{block}.{part}_norm");
            let h = each(x, |x| self.norm(&name("attn"), x));
            for (token, (x, y)) in x.iter_mut().zip(mix(&h)).enumerate() {
                add(x, &y);
                let h = self.norm(&name("ffn"), x);
                add(x, &network(token, &h));
            }
        }
    }

    pub fn nanbeige(f: &File, tokens: &[u32]) -> Row {
        let mut x = f.embed(tokens);
        for run in 0..2 {
            for i in 0..2 {
                let mix = |h: &[Row]| f.attention(i, h, WIDTH, true);
                f.block(i, &mut x, mix, |_, h| f.network(i, h));
            }
            if run == 0 {
                x = each(&x, |x| f.norm("output_norm", x));
            }
        }
        f.finish(&x)
    }

    pub fn hrm_text(f: &File, tokens: &[u32]) -> Row {
        let mut high = each(&f.embed(tokens), |x| scaled(x, f.float("embedding_scale")));
        let mut low = vec![f.tensor("hrm.z_l_init"); tokens.len()];
        let stack = |first: usize, high: &[Row], low: &[Row]| {
            let mut x = high.to_vec();
            x.iter_mut().zip(low).for_each(|(x, low)| add(x, low));
            for i in first..first + 2 {
                let mix = |h: &[Row]| {
                    let mut qkv = f.qkv(i, h);
                    rotate_all(&mut qkv[0], WIDTH, false);
                    rotate_all(&mut qkv[1], WIDTH, false);
                    let y = attend(&qkv, 1.0 / (WIDTH as f64).sqrt(), 0);
                    let rows = y.iter().zip(h);
                    rows.map(|(y, h)| {
                        let gate = map(&f.times(&format!("blk.{i}.attn_gate"), h), sigmoid);
                        f.times(&format!("blk.{i}.attn_output"), &times(y, &gate))
                    })
                    .collect()
                };
                f.block(i, &mut x, mix, |_, h| f.network(i, h));
            }
            each(&x, |x| rms(x, f.eps()))
        };
        for _ in 0..2 {
            for _ in 0..2 {
                low = stack(0, &high, &low);
            }
            high = stack(2, &high, &low);
        }
        f.times("output", &high[tokens.len() - 1])
    }

    pub fn ricursive(f: &File, tokens: &[u32]) -> Row {
        let start = f.embed(tokens);
        let mut x = start.clone();
        for (i, limit) in [0.5f32, 0.0, 0.3, 1.0].into_iter().enumerate() {
            let name = |part: &str| format!("blk.{i}.{part}");
            let h = each(&x, |x| f.norm(&name("attn_norm"), x));
            let mix = sigmoid(f.tensor(&name("attn_vres_lambda.weight"))[0]);
            let [q, k, _] = f.qkv(i, &h);
            let blended = start.iter().zip(&h).map(|(x0, h)| {
                let blend = x0.iter().zip(h).map(|(x0, h)| x0 + (h - x0) * mix);
                f.times(&name("attn_v"), &blend.collect::<Row>())
            });
            let gains = |part: &str| f.tensor(&name(&format!("attn_{part}_norm.weight")));
            let mut qkv = [
                each(&q, |q| head_norm(q, &gains("q"), f.eps())),
                each(&k, |k| head_norm(k, &gains("k"), f.eps())),
                blended.collect(),
            ];
            let window = if i == 2 { 0 } else { 4 };
            if window > 0 {
                rotate_all(&mut qkv[0], WIDTH, false);
                rotate_all(&mut qkv[1], WIDTH, false);
            }
            let y = attend(&qkv, 1.0 / (WIDTH as f64).sqrt(), window);
            for ((x, y), h) in x.iter_mut().zip(&y).zip(&h) {
                let gate = map(&f.times(&name("attn_gate"), h), sigmoid);
                let y = f.times(&name("attn_output"), &times(y, &gate));
                add(x, &f.norm(&name("post_attention_norm"), &y));
                let h = f.norm(&name("ffn_norm"), x);
                let (mut gate, mut up) =
                    (f.times(&name("ffn_gate"), &h), f.times(&name("ffn_up"), &h));
                if limit > 0.0 {
                    let limit = limit as f64;
                    gate = map(&gate, |x| x.min(limit));
                    up = map(&up, |x| x.clamp(-limit, limit));
                }
                let y = f.times(&name("ffn_down"), &times(&map(&gate, silu), &up));
                add(x, &f.norm(&name("post_ffw_norm"), &y));
            }
        }
        f.finish(&x)
    }

    pub fn k2_horizon(f: &File, tokens: &[u32]) -> Row {
        let group_norm = |name: &str, x: &[f64]| {
            let parts: Row = x.chunks(D / 4).flat_map(|x| rms(x, f.eps())).collect();
            times(&parts, &f.tensor(&format!("{name}.weight")))
        };
        // Sigmoid scores, the best two with the bias, and their scores
        // doubled.
        let route = |scores: Row, bias: Row| -> Vec<(usize, f64)> {
            let scores = map(&scores, sigmoid);
            let chosen = best(&scores, &bias, 2);
            chosen.iter().map(|&i| (i, 2.0 * scores[i])).collect()
        };
        let mut x = f.embed(tokens);
        for i in 0..3 {
            let name = |part: &str| format!("blk.{i}.{part}");
            let h = each(&x, |x| group_norm(&name("attn_norm"), x));
            let project = |part: &str| each(&h, |h| f.times(&name(part), h));
            let (q, k) = (project("attn_q"), project("attn_k"));
            let v = match i {
                0 => project("attn_v"),
                _ => each(&h, |h| {
                    let weights = f.tensor(&name("attn_v_gate.weight"));
                    let scores = weights.chunks(D).map(|row| dot(row, h)).collect();
                    let mut out = vec![0.0; KV * WIDTH];
                    for (expert, weight) in route(scores, f.tensor(&name("attn_v_gate.bias"))) {
                        let value = f.expert(&name("attn_v_exps"), expert, EXPERTS, h);
                        add(&mut out, &scaled(&map(&value, silu), weight));
                    }
                    out
                }),
            };
            let gains = |part: &str| f.tensor(&name(&format!("attn_{part}_norm.weight")));
            let mut qkv = [
                each(&q, |q| head_norm(q, &gains("q"), f.eps())),
                each(&k, |k| head_norm(k, &gains("k"), f.eps())),
                v,
            ];
            rotate_all(&mut qkv[0], WIDTH, false);
            rotate_all(&mut qkv[1], WIDTH, false);
            let y = attend(&qkv, 1.0 / (WIDTH as f64).sqrt(), 0);
            for ((x, y), h) in x.iter_mut().zip(&y).zip(&h) {
                let gate = map(&f.times(&name("attn_gate"), h), |x| x.exp2().ln_1p());
                let gate = scaled(&gate, std::f64::consts::LOG2_E);
                add(x, &f.times(&name("attn_output"), &times(y, &gate)));
                let h = group_norm(&name("ffn_norm"), x);
                let y = match i {
                    0 => f.network(i, &h),
                    _ => {
                        let scores = f.times(&name("ffn_gate_inp"), &h);
                        let chosen = route(scores, f.tensor(&name("exp_probs_b.bias")));
                        f.experts(i, &h, &chosen)
                    }
                };
                add(x, &y);
            }
        }
        f.times("output", &group_norm("output_norm", &x[tokens.len() - 1]))
    }

    pub fn limite(f: &File, tokens: &[u32]) -> Row {
        let mut x = each(&f.embed(tokens), |x| rms(x, f.eps()));
        let table = f.tensor("value_embd.weight");
        let mut inputs: Vec<Vec<Row>> = Vec::new();
        for i in 0..4 {
            let name = |part: &str| format!("blk.{i}.{part}");
            inputs.push(x.clone());
            // What attention reads, and what its output joins.
            let mut sources = x.clone();
            let taps: &[usize] = [&[][..], &[], &[0, 1, 2], &[0, 2, 3]][i];
            for (token, source) in sources.iter_mut().enumerate() {
                if taps.is_empty() {
                    continue;
                }
                let low = f.times(&name("mudd_down"), &rms(&x[token], f.eps()));
                let weights = f.times(&name("mudd_up"), &map(&low, gelu));
                let mix = |weights: &[f64]| {
                    let mut out = vec![0.0; D];
                    for (&tap, weight) in taps.iter().zip(weights) {
                        add(&mut out, &scaled(&inputs[tap][token], *weight));
                    }
                    out
                };
                *source = mix(&weights[..3]);
                x[token] = mix(&weights[3..]);
            }
            let h = each(&sources, |x| rms(x, f.eps()));
            let [q, k, mut v] = f.qkv(i, &h);
            if f.has(&name("attn_ve_gate.weight")) {
                for ((v, h), &token) in v.iter_mut().zip(&h).zip(tokens) {
                    let gates = map(&f.times(&name("attn_ve_gate"), h), sigmoid);
                    let at = token as usize * KV * WIDTH;
                    let own = table[at..at + KV * WIDTH].chunks(WIDTH);
                    for ((v, own), gate) in v.chunks_mut(WIDTH).zip(own).zip(gates) {
                        add(v, &scaled(own, gate));
                    }
                }
            }
            let mut qkv = [
                each(&q, |q| head_norm(q, &[1.0], f.eps())),
                each(&k, |k| head_norm(k, &[1.0], f.eps())),
                v.clone(),
            ];
            let window = if i == 2 { 0 } else { 4 };
            if window > 0 {
                rotate_all(&mut qkv[0], WIDTH, true);
                rotate_all(&mut qkv[1], WIDTH, true);
            }
            let y = attend(&qkv, f.float("attention.scale"), window);
            let alpha = f.optional(&name("attn_xsa_alpha.weight"));
            let scales = |part: &str| f.tensor(&name(&format!("{part}_resid_scale.weight")))[0];
            for (token, mut y) in y.into_iter().enumerate() {
                let gates = map(&f.times(&name("attn_gate"), &h[token]), sigmoid);
                for (head, y) in y.chunks_mut(WIDTH).enumerate() {
                    let at = head / 2 * WIDTH;
                    let own = unit(&v[token][at..at + WIDTH], 1e-6);
                    if let Some(alpha) = alpha.get(head) {
                        let part = -dot(y, &own) * alpha;
                        add(y, &scaled(&own, part));
                    }
                    y.iter_mut().for_each(|y| *y *= gates[head]);
                }
                let mut joined = scaled(&x[token], scales("attn"));
                add(&mut joined, &f.times(&name("attn_output"), &y));
                let y = f.network(i, &rms(&joined, f.eps()));
                x[token] = scaled(&joined, scales("ffn"));
                add(&mut x[token], &y);
            }
        }
        map(&f.finish(&x), |x| 20.0 * sigmoid((x + 1.5) / 6.0))
    }

    pub fn graniteswitch(f: &File, tokens: &[u32]) -> Row {
        // Tokens 12 and 8 are embedded as 5 and 7, and switch on adapters 1
        // and 2. Several average.
        let embedded: Vec<u32> = tokens
            .iter()
            .map(|token| match token {
                12 => 5,
                8 => 7,
                other => *other,
            })
            .collect();
        let slot = |token: usize| {
            let slots = tokens[..=token].iter().filter_map(|token| match token {
                12 => Some(1.0),
                8 => Some(2.0),
                _ => None,
            });
            let slots: Row = slots.collect();
            match slots.is_empty() {
                true => 0,
                false => (slots.iter().sum::<f64>() / slots.len() as f64).round() as usize,
            }
        };
        let map_row = |name: &str, token: usize, x: &[f64]| {
            let mut out = f.times(name, x);
            if slot(token) > 0 {
                let part = |suffix: &str, x: &[f64]| -> Row {
                    let weights = f.tensor(&format!("{name}.{suffix}"));
                    let size = weights.len() / 3;
                    let weights = &weights[slot(token) * size..(slot(token) + 1) * size];
                    weights.chunks(x.len()).map(|row| dot(row, x)).collect()
                };
                add(&mut out, &part("lora_b", &part("lora_a", x)));
            }
            out
        };
        let mut x = each(&f.embed(&embedded), |x| {
            scaled(x, f.float("embedding_scale"))
        });
        for i in 0..2 {
            let name = |part: &str| format!("blk.{i}.{part}");
            let h = each(&x, |x| f.norm(&name("attn_norm"), x));
            let mut qkv = ["attn_q", "attn_k", "attn_v"].map(|part| {
                let rows = h.iter().enumerate();
                let rows = rows.map(|(token, h)| map_row(&name(part), token, h));
                rows.collect::<Vec<Row>>()
            });
            rotate_all(&mut qkv[0], WIDTH, true);
            rotate_all(&mut qkv[1], WIDTH, true);
            let y = attend(&qkv, f.float("attention.scale"), 0);
            for (token, (x, y)) in x.iter_mut().zip(&y).enumerate() {
                let y = map_row(&name("attn_output"), token, y);
                add(x, &scaled(&y, f.float("residual_scale")));
                let h = f.norm(&name("ffn_norm"), x);
                let gate = map(&map_row(&name("ffn_gate"), token, &h), silu);
                let up = map_row(&name("ffn_up"), token, &h);
                let y = map_row(&name("ffn_down"), token, &times(&gate, &up));
                add(x, &scaled(&y, f.float("residual_scale")));
            }
        }
        scaled(&f.finish(&x), 1.0 / f.float("logit_scale"))
    }

    /// The previous row of every row, zeros before the first, less the row.
    fn shifted(h: &[Row]) -> Vec<Row> {
        (0..h.len())
            .map(|token| match token {
                0 => scaled(&h[0], -1.0),
                _ => h[token - 1]
                    .iter()
                    .zip(&h[token])
                    .map(|(a, b)| a - b)
                    .collect(),
            })
            .collect()
    }

    pub fn arwkv7(f: &File, tokens: &[u32]) -> Row {
        let mut x = f.embed(tokens);
        let first_values = std::cell::RefCell::new(Vec::new());
        for i in 0..2 {
            let name = |part: &str| format!("blk.{i}.time_mix_{part}");
            let mix = |h: &[Row]| -> Vec<Row> {
                let lerp = f.tensor(&name("lerp_fused.weight"));
                let mut states = vec![vec![vec![0.0; WIDTH]; WIDTH]; HEADS];
                let mut out = Vec::new();
                for (token, (h, sx)) in h.iter().zip(shifted(h)).enumerate() {
                    let input = |part: usize| {
                        let mut row = times(&sx, &lerp[part * D..(part + 1) * D]);
                        add(&mut row, h);
                        row
                    };
                    let two = |letter: &str, x: &[f64], f2: fn(f64) -> f64| {
                        let low = map(&f.times(&name(&format!("{letter}1")), x), f2);
                        f.times(&name(&format!("{letter}2")), &low)
                    };
                    let based = |letter: &str, mut x: Row| {
                        add(&mut x, &f.tensor(&name(&format!("{letter}0.weight"))));
                        map(&x, sigmoid)
                    };
                    let r = f.times(&name("receptance"), &input(0));
                    let w = based("w", two("w", &input(1), f64::tanh));
                    let w = map(&w, |w| (-0.606531 * w).exp());
                    let mut k = f.times(&name("key"), &input(2));
                    let mut v = f.times(&name("value"), &input(3));
                    if i == 0 {
                        first_values.borrow_mut().push(v.clone());
                    } else {
                        let share = based("v", two("v", &input(3), |x| x));
                        let first = &first_values.borrow()[token];
                        for ((v, first), share) in v.iter_mut().zip(first).zip(share) {
                            *v += (first - *v) * share;
                        }
                    }
                    let a = based("a", two("a", &input(4), |x| x));
                    let g = two("g", &input(5), sigmoid);
                    let kk = times(&k, &f.tensor(&name("k_k.weight")));
                    let kk: Row = kk.chunks(WIDTH).flat_map(|kk| unit(kk, 1e-12)).collect();
                    let ka = times(&k, &f.tensor(&name("k_a.weight")));
                    for ((k, a), ka) in k.iter_mut().zip(&a).zip(ka) {
                        *k += a * ka - ka;
                    }
                    let mut y = vec![0.0; D];
                    for (head, state) in states.iter_mut().enumerate() {
                        let of = |x: &[f64]| x[head * WIDTH..(head + 1) * WIDTH].to_vec();
                        let (r, w, k, v) = (of(&r), of(&w), of(&k), of(&v));
                        let (kk, a) = (of(&kk), of(&a));
                        for (row, (state, v)) in state.iter_mut().zip(v).enumerate() {
                            let held = dot(state, &kk);
                            for (j, value) in state.iter_mut().enumerate() {
                                *value = *value * w[j] - held * kk[j] * a[j] + v * k[j];
                            }
                            y[head * WIDTH + row] = dot(state, &r);
                        }
                    }
                    let normed: Row = y
                        .chunks(WIDTH)
                        .flat_map(|y| {
                            let mean = y.iter().sum::<f64>() / WIDTH as f64;
                            let y = map(y, |y| y - mean);
                            rms(&y, 64e-5)
                        })
                        .collect();
                    let mut y = times(&normed, &f.tensor(&name("ln.weight")));
                    add(&mut y, &f.tensor(&name("ln.bias")));
                    let bonus = times(&times(&k, &r), &f.tensor(&name("r_k.weight")));
                    for (head, bonus) in bonus.chunks(WIDTH).enumerate() {
                        let own = head * WIDTH..(head + 1) * WIDTH;
                        let sum = bonus.iter().sum::<f64>();
                        add(&mut y[own.clone()], &scaled(&v[own], sum));
                    }
                    out.push(f.times(&name("output"), &times(&y, &g)));
                }
                out
            };
            f.block(i, &mut x, mix, |_, h| f.network(i, h));
        }
        f.finish(&x)
    }

    pub fn rwkv6qwen2(f: &File, tokens: &[u32]) -> Row {
        let mut x = f.embed(tokens);
        for i in 0..2 {
            let name = |part: &str| format!("blk.{i}.time_mix_{part}");
            let mix = |h: &[Row]| -> Vec<Row> {
                let lerp = f.tensor(&name("lerp_fused.weight"));
                let up = f.tensor(&name("w2.weight"));
                let mut states = vec![vec![vec![0.0; WIDTH]; WIDTH]; HEADS];
                let mut out = Vec::new();
                for (h, sx) in h.iter().zip(shifted(h)) {
                    let mut start = times(&sx, &f.tensor(&name("lerp_x.weight")));
                    add(&mut start, h);
                    let low = map(&f.times(&name("w1"), &start), f64::tanh);
                    let input = |part: usize| -> Row {
                        let up = &up[part * 4 * D..(part + 1) * 4 * D];
                        let mut own: Row = up
                            .chunks(4)
                            .map(|row| dot(row, &low[part * 4..(part + 1) * 4]))
                            .collect();
                        add(&mut own, &lerp[part * D..(part + 1) * D]);
                        let mut row = times(&own, &sx);
                        add(&mut row, h);
                        row
                    };
                    let low = map(&f.times(&name("decay_w1"), &input(0)), f64::tanh);
                    let mut w = f.times(&name("decay_w2"), &low);
                    add(&mut w, &f.tensor(&name("decay.weight")));
                    let w = map(&w, |w| (-w.exp()).exp());
                    // Two heads share each key and value.
                    let repeat =
                        |x: Row| -> Row { x.chunks(WIDTH).flat_map(|x| [x, x].concat()).collect() };
                    let k = repeat(f.times(&name("key"), &input(1)));
                    let v = repeat(f.times(&name("value"), &input(2)));
                    let r = f.times(&name("receptance"), &input(3));
                    let g = map(&f.times(&name("gate"), &input(4)), sigmoid);
                    let mut y = vec![0.0; D];
                    for (head, state) in states.iter_mut().enumerate() {
                        let at = head * WIDTH;
                        for (row, state) in state.iter_mut().enumerate() {
                            let (w, k) = (w[at + row], k[at + row]);
                            for (j, value) in state.iter_mut().enumerate() {
                                *value = *value * w + k * (1.0 - w) * v[at + j];
                                y[at + j] += *value * r[at + row] / (WIDTH as f64).sqrt();
                            }
                        }
                    }
                    out.push(f.times(&name("output"), &times(&y, &g)));
                }
                out
            };
            f.block(i, &mut x, mix, |_, h| f.network(i, h));
        }
        f.finish(&x)
    }

    /// A causal convolution per channel, with the taps of each side by side.
    pub fn convolve(x: &[Row], kernel: &[f64], bias: &[f64], taps: usize) -> Vec<Row> {
        (0..x.len())
            .map(|token| {
                let channel = |c: usize| {
                    let past = (0..taps).filter_map(|tap| {
                        let row = (token + tap + 1).checked_sub(taps)?;
                        Some(kernel[c * taps + tap] * x[row][c])
                    });
                    past.sum::<f64>() + bias.get(c).unwrap_or(&0.0)
                };
                (0..x[0].len()).map(channel).collect()
            })
            .collect()
    }

    /// One token's step of a Mamba head's state, and its output.
    fn scan(
        state: &mut [Row],
        x: &[f64],
        [b, c]: [&[f64]; 2],
        [dt, a, d]: [f64; 3],
        y: &mut [f64],
    ) {
        let delta = softplus(dt);
        for ((state, x), y) in state.iter_mut().zip(x).zip(y) {
            for (s, b) in state.iter_mut().zip(b) {
                *s = *s * (delta * a).exp() + delta * x * b;
            }
            *y = dot(state, c) + d * x;
        }
    }

    pub fn plamo2(f: &File, tokens: &[u32]) -> Row {
        let mut x = f.embed(tokens);
        for i in 0..4 {
            let name = |part: &str| format!("blk.{i}.{part}");
            let h = each(&x, |x| f.norm(&name("attn_norm"), x));
            let y: Vec<Row> = if i % 2 == 1 {
                let [q, k, v] = f.qkv(i, &h);
                let gains = |part: &str| f.tensor(&name(&format!("attn_{part}_norm.weight")));
                let mut qkv = [
                    each(&q, |q| head_norm(q, &gains("q"), f.eps())),
                    each(&k, |k| head_norm(k, &gains("k"), f.eps())),
                    v,
                ];
                rotate_all(&mut qkv[0], WIDTH, false);
                rotate_all(&mut qkv[1], WIDTH, false);
                let y = attend(&qkv, 1.0 / (WIDTH as f64).sqrt(), 0);
                each(&y, |y| f.times(&name("attn_output"), y))
            } else {
                // Each head's gate and then its signal.
                let zx = each(&h, |h| f.times(&name("ssm_in"), h));
                let half = |from: usize| {
                    each(&zx, |zx| {
                        let heads = zx.chunks(2 * WIDTH);
                        heads.flat_map(|x| x[from..from + WIDTH].to_vec()).collect()
                    })
                };
                let signal = convolve(&half(WIDTH), &f.tensor(&name("ssm_conv1d.weight")), &[], 4);
                let signal = each(&signal, |x| map(x, silu));
                let (a, skip) = (f.tensor(&name("ssm_a")), f.tensor(&name("ssm_d")));
                let mut states = vec![vec![vec![0.0; 8]; WIDTH]; HEADS];
                let rows = signal.iter().zip(half(0));
                rows.map(|(signal, z)| {
                    let all = f.times(&name("ssm_x"), signal);
                    let b = f.norm(&name("ssm_b_norm"), &all[..8]);
                    let c = f.norm(&name("ssm_c_norm"), &all[8..16]);
                    let dt = f.norm(&name("ssm_dt_norm"), &all[16..]);
                    let dt = f.times(&name("ssm_dt"), &dt);
                    let mut y = vec![0.0; D];
                    let heads = states.iter_mut().zip(y.chunks_mut(WIDTH));
                    for (head, (state, y)) in heads.enumerate() {
                        let x = &signal[head * WIDTH..(head + 1) * WIDTH];
                        scan(state, x, [&b, &c], [dt[head], a[head], skip[head]], y);
                    }
                    f.times(&name("ssm_out"), &times(&map(&z, silu), &y))
                })
                .collect()
            };
            for (x, y) in x.iter_mut().zip(&y) {
                add(x, &f.norm(&name("post_attention_norm"), y));
                let both = f.times(&name("ffn_up"), &f.norm(&name("ffn_norm"), x));
                let inner = times(&map(&both[..FF], silu), &both[FF..]);
                let y = f.times(&name("ffn_down"), &inner);
                add(x, &f.norm(&name("post_ffw_norm"), &y));
            }
        }
        f.finish(&x)
    }

    pub fn minimax_01(f: &File, tokens: &[u32]) -> Row {
        let scale = f.float("residual_scale");
        let mut x = f.embed(tokens);
        for i in 0..4 {
            let name = |part: &str| format!("blk.{i}.{part}");
            let h = each(&x, |x| f.norm(&name("attn_norm"), x));
            let y: Vec<Row> = if i == 1 {
                f.attention(i, &h, WIDTH / 2, false)
            } else {
                let qkv = each(&h, |h| map(&f.times(&name("attn_qkv"), h), silu));
                let start = 2f64.powf(-(2f64.powf(-((HEADS as f64).log2() - 3.0))));
                let depth = 1.0 - i as f64 / 3.0 + 1e-5;
                (0..h.len())
                    .map(|token| {
                        let heads = (0..HEADS).flat_map(|head| {
                            let rate = start.powi(head as i32 + 1) * depth;
                            let part = |row: usize, which: usize| {
                                let at = (3 * head + which) * WIDTH;
                                qkv[row][at..at + WIDTH].to_vec()
                            };
                            // All tokens so far, each forgotten by its age.
                            let mut out = vec![0.0; WIDTH];
                            for past in 0..=token {
                                let fit = dot(&part(token, 0), &part(past, 1));
                                let kept = (-rate * (token - past) as f64).exp();
                                add(&mut out, &scaled(&part(past, 2), fit * kept));
                            }
                            out
                        });
                        let y = f.norm(&name("attn_norm_2"), &heads.collect::<Row>());
                        let gate = map(&f.times(&name("attn_gate"), &h[token]), sigmoid);
                        f.times(&name("attn_output"), &times(&y, &gate))
                    })
                    .collect()
            };
            for ((x, h), y) in x.iter_mut().zip(&h).zip(&y) {
                *x = scaled(h, scale);
                add(x, y);
                let h = f.norm(&name("ffn_norm"), x);
                let scores = softmax(&f.times(&name("ffn_gate_inp"), &h));
                let chosen = best(&scores, &[], 2);
                let total: f64 = chosen.iter().map(|&i| scores[i]).sum();
                let chosen: Vec<_> = chosen.iter().map(|&i| (i, scores[i] / total)).collect();
                *x = scaled(&h, scale);
                add(x, &f.experts(i, &h, &chosen));
            }
        }
        f.finish(&x)
    }

    pub fn zaya1(f: &File, tokens: &[u32]) -> Row {
        let (shift, gain) = (
            f.tensor("res_scale_in.bias"),
            f.tensor("res_scale_in.weight"),
        );
        let mut x = each(&f.embed(tokens), |x| {
            let mut x = x.clone();
            add(&mut x, &shift);
            times(&x, &gain)
        });
        let mut routed: Vec<Row> = Vec::new();
        for i in 0..3 {
            let name = |part: &str| format!("blk.{i}.{part}");
            let join = |half: &str, x: &mut Row, out: &[f64]| {
                let of = |part: &str| f.tensor(&name(&format!("{half}_{part}")));
                *x = times(x, &of("resid_scale.weight"));
                add(x, &of("resid_scale.bias"));
                add(x, &times(out, &of("res_scale_hs.weight")));
            };
            let h = each(&x, |x| f.norm(&name("attn_norm"), x));
            let [q, k, v] = f.qkv(i, &h);
            // Two rows of zeros come before the first.
            let mut qk = vec![vec![0.0; D + KV * WIDTH]; 2];
            qk.extend(q.iter().zip(&k).map(|(q, k)| [&q[..], &k[..]].concat()));
            let bias = f.tensor(&name("ssm_conv1d.bias"));
            let mixed = convolve(&qk, &f.tensor(&name("ssm_conv1d.weight")), &bias, 2);
            let groups = f.tensor(&name("cca_conv_grp.weight"));
            let group_bias = f.tensor(&name("cca_conv_grp.bias"));
            let size = WIDTH * WIDTH;
            let convolved = |token: usize, group: usize| -> Row {
                let own = group * WIDTH..(group + 1) * WIDTH;
                let mut out = group_bias[own.clone()].to_vec();
                for (tap, row) in [token + 1, token + 2].into_iter().enumerate() {
                    let at = (tap * (HEADS + KV) + group) * size;
                    let part = groups[at..at + size].chunks(WIDTH);
                    let part: Row = part.map(|w| dot(w, &mixed[row][own.clone()])).collect();
                    add(&mut out, &part);
                }
                out
            };
            let temperature = f.tensor(&name("cca_temp.weight"));
            let length = (WIDTH as f64).sqrt();
            let (mut queries, mut keys, mut values) = (Vec::new(), Vec::new(), Vec::new());
            for token in 0..tokens.len() {
                let part = |x: &[f64], head: usize| x[head * WIDTH..(head + 1) * WIDTH].to_vec();
                let shared = |head: usize| {
                    let mut out = part(&q[token], head);
                    add(&mut out, &part(&k[token], head / 2));
                    scaled(&out, 0.5)
                };
                let query = (0..HEADS).flat_map(|head| {
                    let mut out = convolved(token, head);
                    add(&mut out, &shared(head));
                    scaled(&unit(&out, 1e-6), length)
                });
                let key = (0..KV).flat_map(|head| {
                    let mut out = convolved(token, HEADS + head);
                    add(&mut out, &mean(&[shared(2 * head), shared(2 * head + 1)]));
                    scaled(&unit(&out, 1e-6), length * temperature[head])
                });
                queries.push(query.collect::<Row>());
                keys.push(key.collect::<Row>());
                let late = match token {
                    0 => vec![0.0; WIDTH],
                    _ => part(&v[token - 1], 1),
                };
                values.push([part(&v[token], 0), late].concat());
            }
            rotate_all(&mut queries, WIDTH / 2, false);
            rotate_all(&mut keys, WIDTH / 2, false);
            let y = attend(&[queries, keys, values], 1.0 / length, 0);
            for (token, (x, y)) in x.iter_mut().zip(&y).enumerate() {
                join("attn", x, &f.times(&name("attn_output"), y));
                let h = f.norm(&name("ffn_norm"), x);
                let mut r = f.times(&name("ffn_gate_inp"), &h);
                if i > 0 {
                    add(
                        &mut r,
                        &times(&routed[token], &f.tensor(&name("ffn_router_eda.weight"))),
                    );
                }
                let t = f.norm(&name("ffn_router_norm"), &r);
                match i {
                    0 => routed.push(r),
                    _ => routed[token] = r,
                }
                let t = map(&f.times(&name("ffn_router_fc1"), &t), gelu);
                let t = map(&f.times(&name("ffn_router_fc2"), &t), gelu);
                let shares = softmax(&f.times(&name("ffn_router_out"), &t));
                let mut scores = shares.clone();
                add(&mut scores, &f.tensor(&name("exp_probs_b.bias")));
                let expert = best(&scores[..EXPERTS], &[], 1)[0];
                let weight = match scores[EXPERTS] > scores[expert] {
                    true => 0.0,
                    false => shares[expert],
                };
                join("ffn", x, &f.experts(i, &h, &[(expert, weight)]));
            }
        }
        f.finish(&x)
    }

    /// What one token of Metis carries through the blocks.
    struct Token {
        streams: Vec<Row>,
        before: Row,
        keys: Vec<Row>,
        values: Vec<Row>,
        history: Row,
        chosen: Row,
        sure: [f64; 2],
        going_on: f64,
    }

    impl Token {
        /// Reads the memory into the streams. The mean of what they were
        /// offered, when there was something.
        fn recall(&mut self, f: &File) -> Option<Row> {
            if self.keys.is_empty() {
                return None;
            }
            let gates = f.tensor("depth_mem_stream_gate.weight");
            let biases = f.tensor("depth_mem_stream_gate.bias");
            let mut offered = Vec::new();
            for (s, stream) in self.streams.iter_mut().enumerate() {
                let query = f.times("depth_mem_query", stream);
                let scale = 1.0 / (query.len() as f64).sqrt();
                let fits: Row = self.keys.iter().map(|k| dot(k, &query) * scale).collect();
                let mut found = vec![0.0; query.len()];
                for (value, share) in self.values.iter().zip(softmax(&fits)) {
                    add(&mut found, &scaled(value, share));
                }
                let taken = f.times("depth_mem_out", &found);
                let gate = sigmoid(dot(stream, &gates[s * D..(s + 1) * D]) + biases[s]);
                add(stream, &scaled(&taken, gate));
                offered.push(taken);
            }
            Some(mean(&offered))
        }

        fn remember(&mut self, f: &File) {
            let known = [&self.chosen[..], &self.sure[..], &[self.going_on]].concat();
            let mut entry = f.times("depth_mem_state_write", &mean(&self.streams));
            add(&mut entry, &f.times("depth_mem_meta_write", &known));
            let biases = f.tensor("depth_mem_entry_bias.weight");
            let (at, len) = (self.keys.len() * entry.len(), entry.len());
            add(&mut entry, &biases[at..at + len]);
            self.keys.push(f.times("depth_mem_key", &entry));
            self.values.push(f.times("depth_mem_value", &entry));
        }

        /// The maps `names` of what there is, and the bias.
        fn features(&self, f: &File, names: [&str; 4], x: [Option<&Row>; 4], bias: &str) -> Row {
            let mut out = f.tensor(bias);
            for (name, x) in names.iter().zip(x) {
                if let Some(x) = x {
                    add(&mut out, &f.times(name, x));
                }
            }
            out
        }
    }

    const ROUTE: [&str; 4] = [
        "depth_mem_route_state",
        "depth_mem_route_retr",
        "depth_mem_route_diff",
        "depth_mem_route_hist",
    ];
    const HIDDEN: [&str; 4] = [
        "cont_hidden_state",
        "cont_hidden_retr",
        "cont_hidden_diff",
        "cont_hidden_route",
    ];

    pub fn metis16(f: &File, tokens: &[u32]) -> Row {
        let starts = f.tensor("stream_embd.weight");
        let mut all: Vec<Token> = f
            .embed(tokens)
            .into_iter()
            .map(|x| {
                let stream = |s: usize| {
                    let start = (0..D).map(|i| x[i] + starts[i * 3 + s]);
                    start.collect::<Row>()
                };
                let streams: Vec<Row> = (0..3).map(stream).collect();
                Token {
                    before: mean(&streams),
                    streams,
                    keys: Vec::new(),
                    values: Vec::new(),
                    history: vec![0.0; 20],
                    chosen: vec![0.0; 20],
                    sure: [0.0; 2],
                    going_on: 0.0,
                }
            })
            .collect();
        for pass in 0..2 {
            for i in 0..3 {
                let name = |part: &str| format!("blk.{i}.{part}");
                let of = |half: &str, part: &str, len: usize| {
                    let all = f.tensor(&name(&format!("hc_{half}_{part}.weight")));
                    all[pass * len..(pass + 1) * len].to_vec()
                };
                let read = |half: &str, streams: &[Row]| {
                    let mut out = vec![0.0; D];
                    for (stream, share) in streams.iter().zip(of(half, "read", 3)) {
                        add(&mut out, &scaled(stream, share));
                    }
                    f.norm(&name(&format!("{half}_norm")), &out)
                };
                let write = |half: &str, streams: &mut Vec<Row>, update: &[f64]| {
                    let (mix, write) = (of(half, "mix", 9), of(half, "write", 3));
                    let mixed = (0..3).map(|s| {
                        let mut out = scaled(update, write[s]);
                        for (stream, share) in streams.iter().zip(&mix[s * 3..]) {
                            add(&mut out, &scaled(stream, *share));
                        }
                        out
                    });
                    *streams = mixed.collect();
                };
                let mut features = Vec::new();
                for token in &mut all {
                    let found = token.recall(f);
                    let state = mean(&token.streams);
                    let x = [Some(&state), found.as_ref(), None, Some(&token.history)];
                    let own = token.features(f, ROUTE, x, "depth_mem_route.bias");
                    features.push(map(&own, f64::tanh));
                }
                let h: Vec<Row> = all
                    .iter()
                    .map(|token| read("attn", &token.streams))
                    .collect();
                let y = match i {
                    1 => metis_attention(f, i, pass, &h),
                    _ => mamba2(f, i, &h),
                };
                for ((token, y), features) in all.iter_mut().zip(&y).zip(&features) {
                    write("attn", &mut token.streams, y);
                    let h = read("ffn", &token.streams);
                    let latent = f.times(&name("ffn_latent_down"), &h);
                    let scores = [&latent[..], &features[..]].concat();
                    let scores = f.times(&name("ffn_gate_inp"), &scores);
                    let chosen = best(&scores, &f.tensor(&name("exp_probs_b.bias")), 2);
                    let picked: Row = chosen.iter().map(|&i| scores[i]).collect();
                    let chosen: Vec<_> = chosen.into_iter().zip(softmax(&picked)).collect();
                    let mut out = f.experts(i, &latent, &chosen);
                    let of =
                        |part: &str, x: &[f64]| f.times(&name(&format!("ffn_{part}_shexp")), x);
                    let inner = times(&map(&of("gate", &latent), silu), &of("up", &latent));
                    add(&mut out, &of("down", &inner));
                    write(
                        "ffn",
                        &mut token.streams,
                        &f.times(&name("ffn_latent_up"), &out),
                    );
                    let vectors = f.tensor(&name("ffn_exp_embd.weight"));
                    token.chosen.fill(0.0);
                    for &(expert, weight) in &chosen {
                        let own = &vectors[expert * 20..(expert + 1) * 20];
                        add(&mut token.chosen, &scaled(own, weight));
                    }
                    if i > 0 {
                        let shares = softmax(&scores);
                        let spread = shares.iter().map(|p| -p * p.clamp(1e-9, 1.0).ln()).sum();
                        token.sure = [spread, shares.iter().copied().fold(0.0, f64::max)];
                    }
                    let mut history = scaled(&token.history, 0.5);
                    add(&mut history, &scaled(&token.chosen, 0.5));
                    token.history = history;
                    if i == 1 {
                        token.remember(f);
                    }
                }
            }
            for token in &mut all {
                let found = token.recall(f);
                let state = mean(&token.streams);
                let mut change = state.clone();
                add(&mut change, &scaled(&token.before, -1.0));
                let x = [
                    Some(&state),
                    found.as_ref(),
                    Some(&change),
                    Some(&token.history),
                ];
                let features = token.features(f, ROUTE, x, "depth_mem_route.bias");
                let features = map(&features, f64::tanh);
                let x = [Some(&state), found.as_ref(), Some(&change), Some(&features)];
                let hidden = token.features(f, HIDDEN, x, "cont_hidden.bias");
                let logit = f.times("cont_output", &map(&hidden, silu))[0];
                let length = |x: &[f64]| (dot(x, x) / D as f64).sqrt();
                let moved = (length(&change) / length(&state).max(1e-6)).tanh() - 0.5;
                token.going_on = sigmoid((logit + moved).clamp(-4.0, 4.0));
                token.remember(f);
                token.before = state;
            }
        }
        let x: Vec<Row> = all.iter().map(|token| mean(&token.streams)).collect();
        f.finish(&x)
    }

    fn metis_attention(f: &File, i: usize, pass: usize, h: &[Row]) -> Vec<Row> {
        let name = |part: &str| format!("blk.{i}.attn_{part}");
        let gate = f.tensor(&name("pass_gate.weight"))[pass];
        let mut qkv = f.qkv(i, h);
        for (token, h) in h.iter().enumerate() {
            let low = f.times(&name("pass_lora_down"), h);
            let added = scaled(&f.times(&name("pass_lora_up"), &low), gate);
            let kv = KV * WIDTH;
            for (rows, from) in qkv.iter_mut().zip([0, D, D + kv]) {
                let len = rows[token].len();
                add(&mut rows[token], &added[from..from + len]);
            }
        }
        let y = attend(&qkv, 1.0 / (WIDTH as f64).sqrt(), 0);
        each(&y, |y| f.times(&name("output"), y))
    }

    fn mamba2(f: &File, i: usize, h: &[Row]) -> Vec<Row> {
        let name = |part: &str| format!("blk.{i}.ssm_{part}");
        let all = each(h, |h| f.times(&name("in"), h));
        let channels = D + 32;
        let signal = each(&all, |x| x[D..D + channels].to_vec());
        let bias = f.tensor(&name("conv1d.bias"));
        let signal = convolve(&signal, &f.tensor(&name("conv1d.weight")), &bias, 4);
        let (a, d) = (f.tensor(&name("a")), f.tensor(&name("d")));
        let (dt_bias, gains) = (f.tensor(&name("dt.bias")), f.tensor(&name("norm.weight")));
        let mut states = vec![vec![vec![0.0; 8]; WIDTH]; 4];
        let rows = all.iter().zip(&signal);
        rows.map(|(all, signal)| {
            let signal = map(signal, silu);
            let mut y = vec![0.0; D];
            for (head, (state, y)) in states.iter_mut().zip(y.chunks_mut(WIDTH)).enumerate() {
                let group = D + head / 2 * 8;
                let b_c = [&signal[group..group + 8], &signal[group + 16..group + 24]];
                let dt = all[D + channels + head] + dt_bias[head];
                let x = &signal[head * WIDTH..(head + 1) * WIDTH];
                scan(state, x, b_c, [dt, a[head], d[head]], y);
            }
            let y = times(&y, &map(&all[..D], silu));
            let eps = f.float("ssm.norm_epsilon");
            let y: Row = y.chunks(D / 2).flat_map(|y| rms(y, eps)).collect();
            f.times(&name("out"), &times(&y, &gains))
        })
        .collect()
    }
}

#[test]
fn the_models_match_their_math() {
    for case in &CASES {
        let bytes = write(case, TensorType::F32, Change::Nothing).out.build();
        let file = File(Gguf::from_bytes(bytes.clone()).unwrap());
        let expected = (case.2)(&file, &PROMPT);
        let model = Arc::new(Model::from_bytes(bytes).unwrap());
        for (threads, batch) in [(1, 1), (2, 4), (3, 32)] {
            let got = logits(&model, &PROMPT, threads, batch);
            let error = relative_error(&got, &expected);
            assert!(error < 2e-4, "{} batch {batch}: {error}", case.0);
        }
    }
}

#[test]
fn batches_threads_and_prefixes_change_nothing() {
    for case in &CASES {
        for ty in [TensorType::F32, TensorType::Q8_0] {
            let model = open(case, ty);
            let expected = logits(&model, &PROMPT, 1, 1);
            for (threads, batch) in [(1, 2), (1, 7), (4, 3), (3, 5)] {
                let got = logits(&model, &PROMPT, threads, batch);
                assert_eq!(got, expected, "{} threads {threads} batch {batch}", case.0);
            }
            // The logits of every token are those of every prefix.
            let mut whole = session(&model, 2, 7, None);
            let mut rows = Vec::new();
            whole
                .eval_each(&PROMPT, |_, logits| rows.push(logits.to_vec()))
                .unwrap();
            for (index, row) in rows.iter().enumerate() {
                let expected = logits(&model, &PROMPT[..index + 1], 1, 1);
                assert_eq!(*row, expected, "{} token {index}", case.0);
            }
        }
        // Large batches add in another order, so only rounding differs.
        let model = open(case, TensorType::F32);
        let wide = logits(&model, &LONG_PROMPT, 3, 32);
        let narrow = logits(&model, &LONG_PROMPT, 1, 1);
        let narrow: Vec<f64> = narrow.iter().map(|v| *v as f64).collect();
        let error = relative_error(&wide, &narrow);
        assert!(error < 1e-3, "{}: {error}", case.0);
    }
}

#[test]
fn conversations_go_back_and_are_kept() {
    // A prompt and a reply, cut back into the reply, to the end of the
    // prompt and before it.
    let prompt: Vec<u32> = (0..50u32).map(|i| 3 + (i * 7) % 37).collect();
    let context: Vec<u32> = [&prompt[..], &[30, 31, 32, 33]].concat();
    for case in &CASES {
        let model = open(case, TensorType::F32);
        let mut first = session(&model, 2, 5, None);
        first.eval(&prompt).unwrap();
        for token in &context[prompt.len()..] {
            first.eval(&[*token]).unwrap();
        }
        // A saved one goes on alike.
        let mut file = Vec::new();
        first.save(&mut file, b"").unwrap();
        let mut second = session(&model, 1, 4, None);
        second.restore(&mut &file[..]).unwrap();
        assert_eq!(second.tokens(), context);
        for len in [53, 50, 49, 20, 0] {
            for session in [&mut first, &mut second] {
                session.truncate(len);
                assert_eq!(session.tokens(), &context[..len]);
                session.eval(&[34, 35]).unwrap();
                let expected = [&context[..len], &[34, 35]].concat();
                let expected = logits(&model, &expected, 2, 5);
                assert_eq!(session.logits(), expected, "{} cut to {len}", case.0);
                session.truncate(len);
                session.eval(&context[len..]).unwrap();
                let expected = logits(&model, &context, 2, 5);
                assert_eq!(session.logits(), expected, "{}", case.0);
            }
        }
        // Moving the context along keeps the tokens that it should.
        for session in [&mut first, &mut second] {
            session.shift(3, 20);
            let kept = [&context[..3], &context[23..]].concat();
            assert_eq!(session.tokens(), kept, "{}", case.0);
            session.eval(&[5, 9]).unwrap();
            assert!(session.logits().iter().all(|x| !x.is_nan()));
        }
        assert_eq!(first.logits(), second.logits(), "{}", case.0);
    }
}

/// With one layer that attends, a key and a value are those of their token
/// and position alone, so a moved context is as good as one read afresh.
#[test]
fn a_moved_context_is_as_one_read_afresh() {
    fn one(t: &mut Tiny) {
        t.start(1, KV);
        t.set("num_loops", 1);
        t.set("attention.sliding_window", 200);
        t.float("attention.scale", 0.2);
        t.ends(true);
        t.norms(0, &FOUR_NORMS);
        t.attention(0, KV);
        t.network(0);
        for part in ["q", "k"] {
            let len = match (t.arch, part) {
                ("k2-horizon", "q") => D,
                ("k2-horizon", _) => KV * WIDTH,
                _ => WIDTH,
            };
            t.vector(&format!("blk.0.attn_{part}_norm.weight"), &[len], 1.0, 0.3);
        }
        if t.arch == "limite" {
            t.matrix("value_embd", VOCAB, KV * WIDTH);
            t.vector("blk.0.attn_resid_scale.weight", &[1], 0.9, 0.1);
            t.vector("blk.0.ffn_resid_scale.weight", &[1], 0.8, 0.1);
            t.matrix("blk.0.attn_ve_gate", KV, D);
        }
    }
    let tokens: Vec<u32> = (0..150u32).map(|i| 3 + (i * 7) % 37).collect();
    for arch in ["nanbeige", "ricursive", "k2-horizon", "limite"] {
        let case: Case = (arch, one, slow::nanbeige);
        let model = open(&case, TensorType::F32);
        let mut session = session(&model, 2, 8, None);
        session.eval(&tokens).unwrap();
        session.shift(3, 110);
        session.eval(&[30, 31]).unwrap();
        let kept = [&tokens[..3], &tokens[113..], &[30, 31]].concat();
        let fresh = logits(&model, &kept, 2, 8);
        let fresh: Vec<f64> = fresh.iter().map(|v| *v as f64).collect();
        let error = relative_error(session.logits(), &fresh);
        assert!(error < 1e-4, "{arch}: {error}");
    }
}

#[test]
fn several_conversations_share_a_batch() {
    let mut rng = Rng(91);
    for case in &CASES {
        let model = open(case, TensorType::Q8_0);
        let jobs: Vec<(Vec<u32>, Vec<u32>)> = (0..5)
            .map(|index| {
                let prompt = random_tokens(&mut rng, 3 + 5 * index);
                (prompt, random_tokens(&mut rng, 4))
            })
            .collect();
        for (seen, (prompt, tokens)) in together(&model, &jobs).iter().zip(&jobs) {
            let mut alone = session(&model, 2, 16, None);
            alone.eval(prompt).unwrap();
            assert!(seen[0] == alone.logits(), "{}: the prompt", case.0);
            for (token, seen) in tokens.iter().zip(&seen[1..]) {
                alone.eval(&[*token]).unwrap();
                assert!(seen == alone.logits(), "{}: a token", case.0);
            }
        }
    }
}

/// Any number or tensor may be wrong. Then the file does not load, or what it
/// says is fine and it runs.
#[test]
fn broken_files_are_refused() {
    for case in &CASES {
        let whole = write(case, TensorType::F32, Change::Nothing);
        let mut changes = Vec::new();
        for key in &whole.numbers {
            for value in [0, 1, 3, 1 << 20, i32::MAX, -1] {
                changes.push(Change::Number(key.clone(), value));
            }
        }
        for key in &whole.floats {
            for value in [0.0, -1.0, f32::NAN, f32::INFINITY] {
                changes.push(Change::Float(key.clone(), value));
            }
        }
        // Every tensor of the first two blocks and of the ends.
        let later = |name: &str| name.starts_with("blk.2") || name.starts_with("blk.3");
        for name in whole.tensors.iter().filter(|name| !later(name)) {
            changes.push(Change::Missing(name.clone()));
            changes.push(Change::Longer(name.clone()));
            changes.push(Change::Wider(name.clone()));
        }
        let mut refused = 0;
        for change in &changes {
            let bytes = write(case, TensorType::F32, change.clone()).out.build();
            match Model::from_bytes(bytes) {
                Err(_) => refused += 1,
                Ok(model) => {
                    let config = SessionConfig {
                        n_ctx: 64,
                        threads: 1,
                        batch: 4,
                        ..Default::default()
                    };
                    let mut session = Session::new(Arc::new(model), config).unwrap();
                    session.eval(&PROMPT).unwrap();
                    session.truncate(4);
                    session.eval(&[3]).unwrap();
                }
            }
        }
        // A tensor of another shape never goes unnoticed.
        assert!(3 * refused > 2 * changes.len(), "{}: {refused}", case.0);
    }
}
