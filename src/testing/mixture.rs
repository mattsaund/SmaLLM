//! Synthetic mixtures of experts for unit tests, in the shapes of the
//! architectures that `TinyModel::build` has no options for. The tensors and
//! the metadata have the names that converted files give them.

use super::{Rng, TinyModel, fitting, random_weights, type_id};
use crate::gguf::testing::Builder;

/// The architectures written here.
pub(crate) const MIXTURES: [&str; 18] = [
    "arctic",
    "beam",
    "cohere2moe",
    "dbrx",
    "ergo",
    "exaone-moe",
    "flint",
    "grok",
    "grovemoe",
    "kolibri1",
    "bienenelfe1",
    "laguna",
    "maion-coder",
    "maple",
    "mimo2",
    "muse-spark",
    "smallthinker",
    "step35",
];

/// A file being written, and where its random numbers come from.
pub(super) struct File<'a> {
    pub spec: &'a TinyModel,
    pub builder: &'a mut Builder,
    pub rng: Rng,
}

impl File<'_> {
    /// True when the model is of one of `archs`.
    fn is(&self, archs: &[&str]) -> bool {
        archs.contains(&self.spec.arch)
    }

    fn key(&self, suffix: &str) -> String {
        format!("{}.{suffix}", self.spec.arch)
    }

    pub fn number(&mut self, suffix: &str, value: usize) {
        self.builder.u32(&self.key(suffix), value as u32);
    }

    pub fn float(&mut self, suffix: &str, value: f32) {
        self.builder.f32(&self.key(suffix), value);
    }

    fn flag(&mut self, suffix: &str, value: bool) {
        self.builder.bool(&self.key(suffix), value);
    }

    /// One flag per layer, the first of `values` for the first one, over and
    /// over.
    pub fn flags(&mut self, suffix: &str, values: [bool; 4]) {
        let flags: Vec<bool> = (0..self.spec.n_layer).map(|i| values[i % 4]).collect();
        self.builder.bools(&self.key(suffix), &flags);
    }

    /// The same for numbers, with `each` giving the number of a layer.
    pub fn each(&mut self, suffix: &str, each: impl Fn(usize) -> usize) {
        let values: Vec<i32> = (0..self.spec.n_layer).map(|i| each(i) as i32).collect();
        self.builder.i32s(&self.key(suffix), &values);
    }

    /// A weight matrix.
    pub fn matrix(&mut self, name: &str, rows: usize, cols: usize) {
        self.stack(name, &[rows], cols);
    }

    /// Weight matrices in one tensor, whose outer dimensions are `outer`,
    /// rows first.
    fn stack(&mut self, name: &str, outer: &[usize], cols: usize) {
        let ty = fitting(self.spec.ty, cols);
        let magnitude = 1.5 / (cols as f32).sqrt();
        let count = outer.iter().product::<usize>() * cols;
        let data = random_weights(&mut self.rng, ty, count, magnitude);
        let dims: Vec<u64> = [&[cols], outer]
            .concat()
            .iter()
            .map(|&n| n as u64)
            .collect();
        self.builder
            .tensor(&format!("{name}.weight"), &dims, type_id(ty), data);
    }

    pub fn vector(&mut self, name: &str, len: usize, low: f32, high: f32) {
        let values = self.rng.floats(len, low, high);
        self.builder.tensor_f32(name, &[len as u64], &values);
    }

    /// A row of gains for each of `count` experts.
    fn gains(&mut self, name: &str, count: usize, len: usize) {
        let values = self.rng.floats(count * len, 0.5, 1.5);
        self.builder
            .tensor_f32(name, &[len as u64, count as u64], &values);
    }

    /// A matrix that files keep in floats.
    pub fn table(&mut self, name: &str, rows: usize, cols: usize) {
        let values = self.rng.floats(rows * cols, -0.5, 0.5);
        self.builder
            .tensor_f32(name, &[cols as u64, rows as u64], &values);
    }

    /// A minimal vocabulary: three special tokens, then one per id.
    pub fn vocabulary(&mut self) {
        let count = self.spec.n_vocab;
        let texts: Vec<String> = (0..count)
            .map(|id| {
                ["<unk>", "<s>", "</s>"]
                    .get(id)
                    .map_or_else(|| format!("w{id}"), |t| t.to_string())
            })
            .collect();
        let refs: Vec<&[u8]> = texts.iter().map(|text| text.as_bytes()).collect();
        let types: Vec<i32> = (0..count).map(|id| if id < 3 { 3 } else { 1 }).collect();
        self.builder
            .string("tokenizer.ggml.model", "llama")
            .strings("tokenizer.ggml.tokens", &refs)
            .f32s("tokenizer.ggml.scores", &vec![0.0; count])
            .i32s("tokenizer.ggml.token_type", &types);
    }

    /// The gains of a norm.
    pub fn norm(&mut self, name: &str, len: usize) {
        self.vector(&format!("{name}.weight"), len, 0.5, 1.5);
    }
}

impl TinyModel {
    /// Sets what the models written here have in common.
    pub(super) fn set_mixture(&mut self) {
        self.n_layer = if self.arch == "smallthinker" { 5 } else { 4 };
        self.experts = 4;
        self.experts_used = 2;
        self.window = 3;
    }

    /// Serializes one of [`MIXTURES`] as the bytes of a GGUF file.
    pub(super) fn build_mixture(&self) -> Vec<u8> {
        let mut builder = Builder::new();
        let mut f = File {
            spec: self,
            builder: &mut builder,
            rng: Rng(self.seed),
        };
        let (arch, d, hd) = (self.arch, self.n_embd, self.head_dim());
        f.builder
            .string("general.architecture", arch)
            .string("general.name", "tiny test model");
        f.number("context_length", 512);
        f.number("embedding_length", d);
        f.number("block_count", self.n_layer);
        f.number("feed_forward_length", self.n_ff);
        f.number("attention.key_length", hd);
        match arch {
            "dbrx" | "cohere2moe" => f.float("attention.layer_norm_epsilon", 1e-5),
            _ => f.float("attention.layer_norm_rms_epsilon", 1e-5),
        }
        // Windowed layers with more heads, and with more of them that share.
        let heads = |i: usize| match arch {
            "laguna" | "step35" if i % 4 != 0 => 6,
            _ => self.n_head,
        };
        let kv_heads = |i: usize| match arch {
            "mimo2" if i % 4 != 0 => 1,
            _ => self.n_head_kv,
        };
        f.each("attention.head_count", heads);
        f.each("attention.head_count_kv", kv_heads);
        f.number("expert_count", self.experts);
        f.number("expert_used_count", self.experts_used);
        f.number("attention.sliding_window", self.window);
        // All but the first layer of four, or all but the last.
        let windows = match arch {
            "laguna" | "step35" | "mimo2" => [false, true, true, true],
            _ => [true, true, true, false],
        };
        if !f.is(&["laguna", "smallthinker", "cohere2moe"]) {
            f.flags("attention.sliding_window_pattern", windows);
        }
        self.mixture_settings(&mut f);

        f.vocabulary();

        f.matrix("token_embd", self.n_vocab, d);
        f.matrix("output", self.n_vocab, d);
        f.norm("output_norm", d);
        for layer in 0..self.n_layer {
            self.mixture_attention(&mut f, layer, heads(layer), kv_heads(layer));
            self.mixture_network(&mut f, layer);
        }
        builder.build()
    }

    /// Adds the metadata of a Nemotron 3 with a latent space for its experts,
    /// whose numbers differ from layer to layer.
    pub(super) fn nemotron_settings(&self, builder: &mut Builder) {
        let mut f = File {
            spec: self,
            builder,
            rng: Rng(self.seed),
        };
        f.number("expert_count", 4);
        f.each("expert_used_count", |i| [0, 2, 0, 0, 3][i % 5]);
        f.number("moe_latent_size", self.n_embd / 2);
        f.float("expert_weights_scale", 2.0);
    }

    /// Adds the experts of one layer of it.
    pub(super) fn nemotron_experts(&self, builder: &mut Builder, layer: usize) {
        let mut f = File {
            spec: self,
            builder,
            rng: Rng(self.seed ^ (0xe0 + layer as u64)),
        };
        let name = |part: &str| format!("blk.{layer}.{part}");
        let (d, n_ff, count) = (self.n_embd, self.n_ff, if layer == 1 { 4 } else { 3 });
        // The names in Nemotron's files, and those in Kimi's, where a norm
        // may come with them.
        let space = if layer == 1 {
            "ffn_latent"
        } else {
            "ffn_routed"
        };
        f.matrix(&name(&format!("{space}_down")), d / 2, d);
        f.matrix(&name(&format!("{space}_up")), d, d / 2);
        if layer != 1 {
            f.norm(&name("ffn_routed_norm"), d / 2);
        }
        f.matrix(&name("ffn_gate_inp"), count, d);
        f.vector(&name("exp_probs_b.bias"), count, -1.0, 1.0);
        f.stack(&name("ffn_up_exps"), &[n_ff, count], d / 2);
        f.stack(&name("ffn_down_exps"), &[d / 2, count], n_ff);
        f.matrix(&name("ffn_up_shexp"), n_ff, d);
        f.matrix(&name("ffn_down_shexp"), d, n_ff);
    }

    /// The metadata of one architecture.
    fn mixture_settings(&self, f: &mut File<'_>) {
        let hd = self.head_dim();
        match self.arch {
            "beam" => {
                f.flag("expert_weights_norm", true);
                f.float("expert_weights_scale", 2.5);
                f.float("attention.temperature_scale", 0.7);
                f.number("attention.temperature_length", 4);
            }
            "cohere2moe" => {
                f.number("leading_dense_block_count", 1);
                f.float("logit_scale", 0.25);
            }
            "dbrx" => f.float("attention.clamp_kqv", 0.4),
            "ergo" => {
                f.number("leading_dense_block_count", 1);
                f.flag("expert_weights_norm", true);
                f.float("expert_weights_scale", 1.5);
            }
            "exaone-moe" => {
                f.number("expert_gating_func", 2);
                f.flag("expert_weights_norm", true);
                f.float("expert_weights_scale", 1.5);
            }
            "flint" => {
                f.number("expert_gating_func", 2);
                f.flag("expert_weights_norm", true);
                f.flags("attention.rope_pattern", [true, false, true, false]);
            }
            "grok" => {
                f.float("embedding_scale", 2.0);
                f.float("logit_scale", 0.7);
                f.float("attention.output_scale", 0.4);
                f.float("attn_logit_softcapping", 2.0);
                f.float("final_logit_softcapping", 5.0);
            }
            "grovemoe" => {
                f.number("experts_per_group", 2);
                f.float("expert_group_scale", 0.5);
            }
            "kolibri1" | "bienenelfe1" => {
                f.number("expert_gating_func", 2);
                f.flag("expert_weights_norm", true);
            }
            "laguna" => {
                f.float("expert_weights_scale", 1.5);
                f.flag("expert_weights_norm", true);
                f.number("rope.dimension_count", hd / 2);
                f.number("rope.dimension_count_swa", hd);
                f.float("rope.freq_base", 5000.0);
                f.float("rope.freq_base_swa", 1000.0);
                f.builder.string("laguna.rope.scaling.type", "yarn");
                f.float("rope.scaling.factor", 4.0);
                f.float("rope.scaling.yarn_ext_factor", 0.8);
                f.number("rope.scaling.original_context_length", 64);
            }
            "maion-coder" => {
                // Layers without experts use none.
                f.each("expert_used_count", |i| [0, 2, 0, 3][i % 4]);
            }
            "maple" => {
                f.number("rope.dimension_count", hd / 2);
                let key = f.key("swiglu_clamp_exp");
                f.builder.f32s(&key, &[0.3, 0.0, 7.0, 0.1]);
            }
            "mimo2" => {
                f.number("attention.value_length", hd / 2);
                f.float("attention.value_scale", 0.7);
                f.float("rope.freq_base_swa", 1000.0);
            }
            "muse-spark" => {
                f.float("post_norm_epsilon", 1e-3);
                f.float("rope.freq_base_swa", 1000.0);
                f.float("logit_scale", 0.4);
                f.float("final_logit_softcapping", 5.0);
                f.number("expert_gating_func", 2);
                f.flag("expert_weights_norm", true);
                f.float("expert_weights_scale", 2.0);
            }
            "smallthinker" => f.number("expert_gating_func", 2),
            "step35" => {
                f.flag("expert_weights_norm", true);
                for (suffix, limits) in [
                    ("swiglu_clamp_exp", [0.0, 0.3, 7.0, 0.1]),
                    ("swiglu_clamp_shexp", [0.2, 0.1, 0.0, 0.3]),
                ] {
                    let key = f.key(suffix);
                    f.builder.f32s(&key, &limits);
                }
            }
            _ => {}
        }
    }

    /// The attention of a layer, with its norms and gates.
    fn mixture_attention(&self, f: &mut File<'_>, layer: usize, heads: usize, kv_heads: usize) {
        let (d, hd) = (self.n_embd, self.head_dim());
        let vd = if f.is(&["mimo2"]) { hd / 2 } else { hd };
        let name = |part: &str| format!("blk.{layer}.{part}");
        f.norm(&name("attn_norm"), d);
        if f.is(&["dbrx", "mimo2"]) {
            let rows = heads * hd + kv_heads * (hd + vd);
            f.matrix(&name("attn_qkv"), rows, d);
        } else {
            f.matrix(&name("attn_q"), heads * hd, d);
            f.matrix(&name("attn_k"), kv_heads * hd, d);
            f.matrix(&name("attn_v"), kv_heads * vd, d);
        }
        f.matrix(&name("attn_output"), d, heads * vd);
        let without = [
            "arctic",
            "cohere2moe",
            "dbrx",
            "grok",
            "mimo2",
            "smallthinker",
        ];
        if !f.is(&without) {
            f.norm(&name("attn_q_norm"), hd);
            f.norm(&name("attn_k_norm"), hd);
        }
        if f.is(&["flint", "mimo2"]) {
            f.vector(&name("attn_sinks.weight"), heads, -1.0, 2.0);
        }
        // Gates for every element, or one per head.
        if f.is(&["beam", "muse-spark"]) || (f.is(&["laguna"]) && layer == 0) {
            f.matrix(&name("attn_gate"), heads * hd, d);
        } else if f.is(&["laguna", "step35"]) {
            f.matrix(&name("attn_gate"), heads, d);
        }
        if f.is(&["beam"]) {
            f.vector(&name("attn_gate.bias"), heads, -1.0, 1.0);
        }
    }

    /// The feed-forward half of a layer, with the norms around both halves.
    fn mixture_network(&self, f: &mut File<'_>, layer: usize) {
        let (d, n_ff, count) = (self.n_embd, self.n_ff, self.experts);
        let name = |part: &str| format!("blk.{layer}.{part}");
        let norms: &[&str] = match self.arch {
            "arctic" => &["ffn_norm", "ffn_norm_exps"],
            "beam" | "kolibri1" | "bienenelfe1" | "maion-coder" | "ergo" => {
                &["ffn_norm", "post_attention_norm", "post_ffw_norm"]
            }
            "cohere2moe" => &[],
            "dbrx" => &["attn_output_norm"],
            "grok" => &["attn_output_norm", "ffn_norm", "layer_output_norm"],
            "muse-spark" => &["ffn_norm", "post_ffw_norm"],
            _ => &["ffn_norm"],
        };
        for norm in norms {
            f.norm(&name(norm), d);
        }
        let lead = [
            "beam",
            "cohere2moe",
            "ergo",
            "exaone-moe",
            "flint",
            "laguna",
            "mimo2",
            "step35",
        ];
        let dense = match self.arch {
            "maion-coder" => layer % 2 == 0,
            _ => layer == 0 && f.is(&lead),
        };
        // Networks with gates, which Ergo has none of.
        let gated = !f.is(&["ergo"]);
        if !gated {
            for half in ["attn", "ffn"] {
                f.vector(&name(&format!("{half}_resid_scale.weight")), d, 0.6, 1.0);
            }
        }
        if dense || f.is(&["arctic", "grok"]) {
            let width = if f.is(&["arctic"]) { d } else { n_ff };
            if gated {
                f.matrix(&name("ffn_gate"), width, d);
            }
            f.matrix(&name("ffn_up"), width, d);
            f.matrix(&name("ffn_down"), d, width);
        }
        if dense {
            return;
        }
        let width = match self.arch {
            "maion-coder" | "muse-spark" => {
                f.matrix(&name("ffn_latent_down"), d / 2, d);
                f.matrix(&name("ffn_latent_up"), d, d / 2);
                d / 2
            }
            _ => d,
        };
        f.matrix(&name("ffn_gate_inp"), count, d);
        if gated {
            f.stack(&name("ffn_gate_exps"), &[n_ff, count], width);
        }
        f.stack(&name("ffn_up_exps"), &[n_ff, count], width);
        f.stack(&name("ffn_down_exps"), &[width, count], n_ff);
        let biased = [
            "ergo",
            "exaone-moe",
            "flint",
            "kolibri1",
            "bienenelfe1",
            "laguna",
            "mimo2",
            "muse-spark",
            "step35",
        ];
        if f.is(&["beam"]) || f.is(&biased) {
            f.vector(&name("exp_probs_b.bias"), count, -1.0, 1.0);
        }
        let shared = [
            "cohere2moe",
            "ergo",
            "exaone-moe",
            "flint",
            "kolibri1",
            "bienenelfe1",
            "laguna",
            "step35",
        ];
        if f.is(&shared) {
            if gated {
                f.matrix(&name("ffn_gate_shexp"), n_ff, d);
            }
            f.matrix(&name("ffn_up_shexp"), n_ff, d);
            f.matrix(&name("ffn_down_shexp"), d, n_ff);
        }
        if f.is(&["ergo"]) {
            f.gains(&name("ffn_post_exp_norm.weight"), count, d);
            f.norm(&name("ffn_post_shexp_norm"), d);
        }
        if f.is(&["grovemoe"]) {
            f.stack(&name("ffn_gate_chexps"), &[2 * n_ff, count / 2], d);
            f.stack(&name("ffn_up_chexps"), &[2 * n_ff, count / 2], d);
            f.stack(&name("ffn_down_chexps"), &[d, count / 2], 2 * n_ff);
        }
        if f.is(&["muse-spark"]) {
            f.norm(&name("ffn_pre_exp_norm"), width);
            f.norm(&name("ffn_post_exp_norm"), width);
            for half in ["attn", "ffn"] {
                f.vector(&name(&format!("{half}_resid_alpha.weight")), d, 0.6, 1.0);
                f.vector(&name(&format!("{half}_resid_beta.weight")), d, 0.2, 0.8);
            }
        }
    }
}
