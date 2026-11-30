//! The architectures, and the rules that set each one apart.
//!
//! A new architecture is a name in [`ARCHITECTURES`] and an arm in
//! [`apply`]. The arm starts from what most models have: attention and a
//! gated SiLU network one after the other, each behind an RMS norm, rotary
//! positions over whole heads.

use super::meta::Meta;
use super::{Activation, Config, Gating, LayerSpec, Mixer, Rope, Rwkv, Ssm, Temperature};
use crate::error::{Error, Result};

/// Architectures this engine runs, as named in `general.architecture`.
#[rustfmt::skip]
pub const ARCHITECTURES: [&str; 93] = [
    "llama", "qwen2", "qwen3", "qwen2moe", "qwen3moe", "gemma3", "gemma4",
    "lfm2", "lfm2moe", "lfm3", "granite", "granitemoe", "olmoe", "smollm3",
    "gemma2", "phi3", "gpt-oss", "phi2", "deepseek", "deepseek2", "mamba",
    "mamba2", "granitehybrid", "rwkv6", "rwkv7", "inkling2", "inkling2_loop",
    "gemma", "olmo", "olmo2", "mistral3", "mistral4", "internlm2", "minicpm",
    "exaone", "exaone4", "seed_oss", "glm4", "glm4moe", "chatglm", "ernie4_5",
    "ernie4_5-moe", "hunyuan-dense", "hunyuan-moe", "hy_v3", "command-r",
     "cohere2", "stablelm", "gptneox", "starcoder", "starcoder2",
    "gpt2", "falcon", "nemotron", "arcee", "apertus", "qwen", "qwen2vl",
    "qwen3vl", "qwen3vlmoe", "bailingmoe", "bailingmoe2", "dots1", "phimoe",
    "minimax-m2", "mellum", "orion", "xverse", "baichuan", "codeshell",
    "openelm", "plamo", "plamo3", "jais2", "maincoder", "granite_swa", "qwen3next", "qwen35",
    "qwen35moe", "falcon-h1", "jamba", "nemotron_h", "nemotron_h_moe",
    "gemma-embedding", "llama4", "afmoe", "spark2_5", "bitnet",
    "gemma3n", "eurobert", "neo-bert", "modern-bert", "minicpm5_moe",
];

/// What the rules choose from: the file's metadata, and the settings every
/// file may have.
pub(super) struct Settings<'a> {
    pub meta: Meta<'a>,
    /// Positions the windowed layers look back. Zero when the file names no
    /// window.
    pub window: usize,
    /// Multiplier on the rotary angles of the layers that are not windowed.
    pub rope_scale: f32,
    /// Head width and rotary settings of the windowed layers.
    pub local_head_dim: usize,
    pub local_rope_dims: usize,
    pub local_rope_base: f32,
    /// Width of an RWKV head.
    pub rwkv_head_size: usize,
}

impl Settings<'_> {
    /// Turns a layer into a sliding-window layer with the widths and rotary
    /// settings those layers use.
    fn make_local(&self, layer: &mut LayerSpec) {
        layer.window = self.window;
        layer.head_dim = self.local_head_dim;
        layer.rope_dims = self.local_rope_dims;
        layer.rope_base = self.local_rope_base;
        layer.rope_scale = 1.0;
        layer.rope_factors = false;
        layer.attention_scale = 1.0 / (self.local_head_dim as f32).sqrt();
    }

    /// Each layer, and whether it looks back over a window. `period` is the
    /// pattern of a file that gives none, see [`Meta::window_pattern`].
    fn windows<'c>(
        &self,
        config: &'c mut Config,
        period: usize,
    ) -> impl Iterator<Item = (&'c mut LayerSpec, bool)> + use<'c> {
        let pattern = self.meta.window_pattern(config.n_layer, period);
        config.layers.iter_mut().zip(pattern)
    }

    /// Makes the windowed layers of a model whose window may be absent.
    /// `scaled` keeps the file's rotary scaling in them.
    fn make_windows(&self, config: &mut Config, period: usize, scaled: bool) {
        if self.window == 0 {
            return;
        }
        for (layer, local) in self.windows(config, period) {
            if local {
                self.make_local(layer);
                if scaled {
                    layer.rope_scale = self.rope_scale;
                }
            }
        }
    }
}

/// Leaves a layer without rotary positions.
fn unrotated(layer: &mut LayerSpec) {
    layer.rope_dims = 0;
    layer.rope_factors = false;
}

/// Turns a layer into a Mamba block, which has no attention heads.
fn make_mamba(layer: &mut LayerSpec, ssm: Ssm) {
    layer.mixer = Mixer::Mamba(ssm);
    layer.n_head = 0;
    layer.n_head_kv = 0;
    unrotated(layer);
}

/// LayerNorm in place of RMS norm, with the epsilon files give for it.
fn use_layer_norm(config: &mut Config, meta: &Meta) {
    config.layer_norm = true;
    config.norm_eps = meta.f32("attention.layer_norm_epsilon").unwrap_or(1e-5);
}

/// A feed-forward network without a gate.
fn use_ungated(config: &mut Config, activation: Activation) {
    config.ungated = true;
    config.activation = activation;
}

/// Weighs the experts as llama.cpp hard-codes it for the architecture,
/// whatever the file says.
fn weigh_experts(config: &mut Config, gating: Gating, normalize: bool) {
    if let Some(routing) = &mut config.routing {
        routing.gating = gating;
        routing.normalize = normalize;
    }
}

/// Weighs the experts as the file says, with a sigmoid when it does not.
fn sigmoid_by_default(config: &mut Config, meta: &Meta) {
    if matches!(meta.usize("expert_gating_func"), None | Some(0)) {
        if let Some(routing) = &mut config.routing {
            routing.gating = Gating::Sigmoid;
        }
    }
}

/// Multiplies the rotary base as Hunyuan models do to stretch their context
/// (NTK-aware scaling), when the file gives the factor and not the base.
fn stretch_base(config: &mut Config, meta: &Meta) {
    let alpha = meta.f32("rope.scaling.alpha").unwrap_or(0.0);
    if alpha > 0.0 {
        for layer in &mut config.layers {
            let dims = layer.head_dim as f32;
            layer.rope_base *= alpha.powf(dims / (dims - 2.0));
        }
    }
}

/// The multipliers of Granite models, which MiniCPM shares.
fn granite_scales(config: &mut Config, meta: &Meta, defaults: [f32; 3]) {
    let scale = |key: &str, default: f32| meta.f32(key).unwrap_or(default);
    config.embedding_scale = scale("embedding_scale", defaults[0]);
    config.residual_scale = scale("residual_scale", defaults[1]);
    config.logit_scale = scale("logit_scale", defaults[2]);
    if let Some(scale) = meta.f32("attention.scale").filter(|&scale| scale != 0.0) {
        for layer in &mut config.layers {
            layer.attention_scale = scale;
        }
    }
}

/// The largest models of some families scale attention by their nominal
/// head width, which differs from the stored key width, in every layer. So
/// this comes after the windowed layers are set.
fn scale_by_nominal_width(config: &mut Config) {
    let width = config.n_embd / config.layers[0].n_head;
    let scale = 1.0 / (width as f32).sqrt();
    for layer in &mut config.layers {
        layer.attention_scale = scale;
    }
}

/// Sets what makes `config.arch` differ from the plain model.
pub(super) fn apply(config: &mut Config, settings: &Settings) -> Result<()> {
    let Settings {
        meta,
        window,
        rope_scale,
        ..
    } = settings;
    let (window, rope_scale) = (*window, *rope_scale);
    let (n_embd, n_layer) = (config.n_embd, config.n_layer);
    let arch = config.arch.clone();

    match arch.as_str() {
        // Llama weights are stored so that neighbors rotate together.
        // Mixtral is a Llama with experts.
        "llama" | "internlm2" | "xverse" | "ernie4_5" | "chatglm" => {
            config.rope = Rope::Pairs;
        }
        "maincoder" => {
            config.rope = Rope::Pairs;
            config.norm_after_rotation = true;
        }
        "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe" | "olmoe" | "exaone" | "openelm" => {}
        // Qwen3-Next and Qwen3.5: three of four layers are gated delta nets.
        // The attention of the others has a gate on every output.
        "qwen3next" | "qwen35" | "qwen35moe" => {
            config.ffn_norm = "post_attention_norm";
            weigh_experts(config, Gating::Softmax, true);
            let shape = meta.delta_net()?;
            let interval = meta.usize("full_attention_interval").unwrap_or(4);
            let recurrent = match meta.usize_array("attention.recurrent_layers") {
                Some(flags) => (0..n_layer)
                    .map(|layer| flags.get(layer).is_some_and(|flag| *flag != 0))
                    .collect(),
                None => (0..n_layer)
                    .map(|layer| interval == 0 || (layer + 1) % interval != 0)
                    .collect::<Vec<bool>>(),
            };
            for (layer, recurrent) in config.layers.iter_mut().zip(recurrent) {
                if recurrent {
                    layer.mixer = Mixer::DeltaNet(shape);
                    layer.n_head = 0;
                    layer.n_head_kv = 0;
                    unrotated(layer);
                }
            }
        }
        // The language models of image models. A text position is the same
        // along all their axes, so they rotate like the plain ones.
        "qwen2vl" | "qwen3vl" => {}
        "qwen3vlmoe" => weigh_experts(config, Gating::Softmax, true),
        // The first Qwen. Its files count the gate and up projections
        // together.
        "qwen" => {
            for layer in &mut config.layers {
                layer.n_ff /= 2;
            }
        }
        // The 13B Baichuan adds a bias by distance (ALiBi) in place of
        // rotation.
        "baichuan" => {
            if n_layer != 32 {
                return Err(Error::unsupported("Baichuan models other than the 7B"));
            }
            config.rope = Rope::Pairs;
        }
        "ernie4_5-moe" => {
            config.rope = Rope::Pairs;
            weigh_experts(config, Gating::Softmax, true);
        }
        // Mistral 3 and its small models (Ministral 3). YaRN's magnitude on
        // rotated values is set as llama.cpp sets it, and queries are scaled
        // up with the log of the position when the file says so.
        "mistral3" => {
            config.rope = Rope::Pairs;
            weigh_experts(config, Gating::Softmax, true);
            let log_mul = meta.f32("rope.scaling.yarn_log_multiplier").unwrap_or(0.0);
            if let Some(yarn) = &mut config.yarn {
                yarn.attn_factor = meta.yarn_magnitude(1.0 / rope_scale, 1.0, log_mul);
            }
            let scale = meta.f32("attention.temperature_scale").unwrap_or(0.0);
            if scale != 0.0 {
                config.temperature = Some(Temperature {
                    scale,
                    offset: 0.0,
                    floor: meta
                        .usize("rope.scaling.original_context_length")
                        .unwrap_or(config.n_ctx_train) as f32,
                });
            }
        }
        // SmolLM3 leaves every fourth layer unrotated.
        "smollm3" => {
            config.rope = Rope::Pairs;
            for layer in config.layers.iter_mut().skip(3).step_by(4) {
                layer.rope_dims = 0;
            }
        }
        // MiniCPM scales like Granite, by factors older files leave out.
        "minicpm" => {
            config.rope = Rope::Pairs;
            let residual = 1.4 / (n_layer as f32).sqrt();
            granite_scales(config, meta, [12.0, residual, 256.0 / n_embd as f32]);
        }
        "granite" | "granitemoe" | "granitehybrid" => {
            config.rope = Rope::Pairs;
            granite_scales(config, meta, [1.0; 3]);
            // Attention rotates only when the file says the model was
            // trained with rotation, as llama.cpp reads it.
            let rotates = meta.bool("rope.scaling.finetuned").unwrap_or(true);
            let ssm = match arch.as_str() {
                "granitehybrid" => Some(meta.ssm(true)?),
                _ => None,
            };
            for layer in &mut config.layers {
                match ssm {
                    // Granite 4.0 H: a layer without key/value heads is a
                    // Mamba 2 block.
                    Some(ssm) if layer.n_head_kv == 0 => make_mamba(layer, ssm),
                    _ if !rotates => unrotated(layer),
                    _ => {}
                }
            }
        }
        // Granite with windowed layers. Its files say which layers rotate.
        "granite_swa" => {
            config.rope = Rope::Pairs;
            granite_scales(config, meta, [1.0; 3]);
            let scale = meta.f32("attention.scale").filter(|&scale| scale != 0.0);
            let rotates = meta.flags("attention.rope_pattern", n_layer);
            settings.make_windows(config, 0, false);
            for (layer, rotates) in config.layers.iter_mut().zip(rotates) {
                if let Some(scale) = scale {
                    layer.attention_scale = scale;
                }
                if !rotates {
                    unrotated(layer);
                }
            }
        }
        // Llama 4, and MobileLLM, which is built like it without experts.
        // Three of four layers see the part of the context, 8192 positions
        // long, that a position falls in. The fourth sees all of it, without
        // rotation, and with queries that grow with the position. A file
        // with a window of zero has neither.
        "llama4" => {
            config.rope = Rope::Pairs;
            weigh_experts(config, Gating::Sigmoid, false);
            config.unit_qk = config.routing.is_none_or(|routing| routing.count != 128);
            config.norm_after_rotation = true;
            if meta.usize("attention.sliding_window") != Some(0) {
                config.chunked = true;
                config.temperature = Some(Temperature {
                    scale: 0.1,
                    offset: 1.0,
                    floor: 8192.0,
                });
                for (index, (layer, local)) in settings.windows(config, 4).enumerate() {
                    if local {
                        layer.window = 8192;
                        layer.rope_base = settings.local_rope_base;
                    }
                    if index % 4 == 3 {
                        unrotated(layer);
                    }
                }
            }
        }
        // MiniCPM 5: gates on the attention output and, after the first
        // layers, experts weighed by a sigmoid.
        "minicpm5_moe" => sigmoid_by_default(config, meta),
        // Arcee's mixture of experts: gates on the attention output, norms
        // around both halves, and windowed layers. Every fourth layer is
        // left unrotated.
        "afmoe" => {
            config.embedding_scale = (n_embd as f32).sqrt();
            sigmoid_by_default(config, meta);
            settings.make_windows(config, 4, true);
            for (index, layer) in config.layers.iter_mut().enumerate() {
                layer.rope_factors = true;
                if index % 4 == 3 {
                    unrotated(layer);
                }
            }
        }
        // Spark 2.5: a gate per head, and windowed layers.
        "spark2_5" => {
            config.activation = Activation::Gelu;
            settings.make_windows(config, 0, true);
        }
        // BitNet normalizes what its output projections read as well.
        "bitnet" => {}
        // Falcon-H1: a Mamba 2 block beside attention in every layer.
        "falcon-h1" => {
            let ssm = meta.ssm(true)?;
            for layer in &mut config.layers {
                layer.beside = Some(ssm);
            }
        }
        // Jamba: Mamba blocks, and attention without positions in the
        // layers that have key/value heads.
        "jamba" => {
            let ssm = meta.ssm(false)?;
            weigh_experts(config, Gating::Softmax, false);
            for layer in &mut config.layers {
                match layer.n_head_kv {
                    0 => make_mamba(layer, ssm),
                    _ => unrotated(layer),
                }
            }
        }
        // Nemotron-H: each layer is a Mamba 2 block, attention without
        // positions, or a feed-forward network.
        "nemotron_h" | "nemotron_h_moe" => {
            let ssm = meta.ssm(true)?;
            use_ungated(config, Activation::ReluSquared);
            weigh_experts(
                config,
                Gating::Sigmoid,
                meta.bool("expert_weights_norm").unwrap_or(false),
            );
            config.halves = true;
            if meta.f32("attention.layer_norm_rms_epsilon").is_none() {
                config.norm_eps = meta.f32("attention.layer_norm_epsilon").unwrap_or(1e-5);
            }
            for layer in &mut config.layers {
                unrotated(layer);
                match (layer.n_head_kv, layer.n_ff) {
                    (0, 0) => make_mamba(layer, ssm),
                    (_, 0) => {}
                    _ => {
                        layer.mixer = Mixer::None;
                        layer.n_head = 0;
                        layer.n_head_kv = 0;
                    }
                }
            }
        }
        // Mamba, Falcon Mamba and Mamba 2: every block is a Mamba block,
        // with no feed-forward network after it.
        "mamba" | "mamba2" => {
            let ssm = meta.ssm(arch == "mamba2")?;
            for layer in &mut config.layers {
                make_mamba(layer, ssm);
            }
        }
        "gemma" => {
            config.activation = Activation::Gelu;
            config.embedding_scale = (n_embd as f32).sqrt();
        }
        "gemma2" => {
            config.activation = Activation::Gelu;
            config.embedding_scale = (n_embd as f32).sqrt();
            config.logit_softcap = meta.f32("final_logit_softcapping").unwrap_or(30.0);
            config.attention_softcap = meta.f32("attn_logit_softcapping").unwrap_or(50.0);
            // Every other layer looks back over a window, by default 4096
            // positions.
            for (layer, local) in settings.windows(config, 2) {
                if local {
                    settings.make_local(layer);
                    layer.window = if window > 0 { window } else { 4096 };
                    layer.rope_scale = rope_scale;
                }
            }
            if n_layer == 46 {
                scale_by_nominal_width(config);
            }
        }
        // Gemma 3, and the embedding model made of it, which attends both
        // ways.
        "gemma3" | "gemma-embedding" => {
            config.causal = arch == "gemma3";
            config.activation = Activation::Gelu;
            config.embedding_scale = (n_embd as f32).sqrt();
            config.logit_softcap = meta.f32("final_logit_softcapping").unwrap_or(0.0);
            settings.make_windows(config, 6, false);
            if n_layer == 62 {
                scale_by_nominal_width(config);
            }
        }
        // Encoders, which are decoders that attend both ways.
        "eurobert" => config.causal = false,
        "neo-bert" => {
            config.causal = false;
            config.rope = Rope::Pairs;
        }
        // ModernBERT: every third block attends to everything, from the first
        // on, and the others over a window with angles of their own.
        "modern-bert" => {
            config.causal = false;
            config.embedding_norm = true;
            use_layer_norm(config, meta);
            config.activation = match meta.text("hidden_activation") {
                None | Some("gelu") => Activation::GeluExact,
                Some("silu") => Activation::Silu,
                Some(other) => {
                    return Err(Error::unsupported(format!("the activation {other}")));
                }
            };
            let every = meta
                .usize("attention.sliding_window_pattern")
                .unwrap_or(3)
                .max(1);
            if settings.window > 0 {
                for (index, layer) in config.layers.iter_mut().enumerate() {
                    if index % every != 0 {
                        settings.make_local(layer);
                    }
                }
            }
        }
        // Gemma 3n: four residual streams, and gates that are sparse in the
        // first ten layers. The layers after the twentieth read the keys and
        // values of the last layer of their kind before it.
        "gemma3n" => {
            config.activation = Activation::Gelu;
            config.embedding_scale = (n_embd as f32).sqrt();
            config.logit_softcap = meta.f32("final_logit_softcapping").unwrap_or(30.0);
            config.value_norm = true;
            config.altup = true;
            config.per_layer_embd = meta
                .usize("embedding_length_per_layer_input")
                .unwrap_or(256);
            for (index, (layer, local)) in settings.windows(config, 5).enumerate() {
                if local {
                    settings.make_local(layer);
                }
                layer.attention_scale = 1.0;
                if index < 10 {
                    // The 95th percentile of a normal distribution.
                    layer.sparsity = 1.644_853_6;
                }
            }
            if n_layer <= 20 {
                return Err(Error::format("Gemma 3n: too few layers"));
            }
            for layer in &mut config.layers[20..] {
                layer.kv_source = Some(if layer.window > 0 { 18 } else { 19 });
            }
        }
        "gemma4" => {
            config.activation = Activation::Gelu;
            config.embedding_scale = (n_embd as f32).sqrt();
            config.logit_softcap = meta.f32("final_logit_softcapping").unwrap_or(0.0);
            config.value_norm = true;
            config.per_layer_embd = meta.usize("embedding_length_per_layer_input").unwrap_or(0);
            for (layer, local) in settings.windows(config, 0) {
                if local {
                    settings.make_local(layer);
                }
                // Queries and keys are normalized, so scores need no scale.
                layer.attention_scale = 1.0;
            }
            // The last layers read the keys and values of the last layer of
            // their kind that has its own.
            let shared = meta.usize("attention.shared_kv_layers").unwrap_or(0);
            let first_shared = n_layer.saturating_sub(shared);
            if shared > 0 && first_shared < 2 {
                return Err(Error::format("too many layers share their keys and values"));
            }
            for layer in &mut config.layers[first_shared..] {
                let local = layer.window > 0;
                layer.kv_source = Some(first_shared - if local { 2 } else { 1 });
            }
        }
        // OLMo 1 normalizes without learned gains, and may clamp queries,
        // keys and values.
        "olmo" => {
            config.rope = Rope::Pairs;
            use_layer_norm(config, meta);
            config.learned_gains = false;
            config.clamp_qkv = meta.f32("attention.clamp_kqv").unwrap_or(0.0);
        }
        // OLMo 2 normalizes what its blocks put out, not what they read.
        // OLMo 3 adds windowed layers, three of four, and stretches the
        // positions of the others only.
        "olmo2" => {
            config.pre_norms = false;
            settings.make_windows(config, 4, false);
            for layer in &mut config.layers {
                if layer.window > 0 {
                    layer.rope_factors = true;
                    layer.stretched = false;
                }
            }
        }
        // EXAONE 4 normalizes as OLMo 2 does. In its largest model three of
        // four layers are windowed, and only those rotate.
        "exaone4" => {
            config.pre_norms = false;
            if n_layer == 64 {
                for (layer, local) in settings.windows(config, 4) {
                    if local {
                        settings.make_local(layer);
                        layer.window = if window > 0 { window } else { 4096 };
                        layer.rope_scale = rope_scale;
                        layer.rope_factors = true;
                    } else {
                        unrotated(layer);
                    }
                }
            }
        }
        // GLM 4, whose image models rotate halves.
        "glm4" => {
            if meta.usize_array("rope.dimension_sections").is_none() {
                config.rope = Rope::Pairs;
            }
        }
        "glm4moe" => {
            config.ffn_norm = "post_attention_norm";
            sigmoid_by_default(config, meta);
        }
        "seed_oss" => config.ffn_norm = "post_attention_norm",
        // Hunyuan normalizes queries and keys after they are rotated.
        "hunyuan-dense" => {
            config.norm_after_rotation = true;
            stretch_base(config, meta);
        }
        "hunyuan-moe" => {
            config.norm_after_rotation = true;
            weigh_experts(config, Gating::Softmax, true);
        }
        "hy_v3" => sigmoid_by_default(config, meta),
        "bailingmoe" => {
            config.rope = Rope::Pairs;
            let normalize = config.routing.is_some_and(|routing| routing.normalize);
            weigh_experts(config, Gating::Softmax, normalize);
        }
        "bailingmoe2" | "dots1" => {}
        "minimax-m2" => {
            if let Some(routing) = &mut config.routing {
                routing.normalize = true;
            }
        }
        // JetBrains' Mellum: experts, and windowed layers whose positions
        // are not stretched.
        "mellum" => settings.make_windows(config, 4, false),
        // gpt-oss: every other layer looks back over a short window, and
        // rotates like the others, YaRN included. Its experts are weighed
        // by a softmax over the chosen ones, and their gate is OpenAI's
        // clamped SwiGLU.
        "gpt-oss" => {
            config.activation = Activation::SwigluOai;
            config.ffn_norm = "post_attention_norm";
            settings.make_windows(config, 2, true);
            if let Some(routing) = &mut config.routing {
                routing.gating = Gating::SoftmaxChosen;
            }
        }
        // Phi-2 (and Phi-1.5) is built like GPT-J: LayerNorm, attention and
        // an ungated GELU network side by side, part of each head rotated.
        "phi2" => {
            use_layer_norm(config, meta);
            use_ungated(config, Activation::Gelu);
            config.parallel = true;
        }
        "phi3" => {}
        "phimoe" => weigh_experts(config, Gating::Softmax, true),
        // Command-R: one LayerNorm without a bias before attention and a
        // gated network side by side. Its logits are scaled down.
        "command-r" | "cohere2" => {
            config.rope = Rope::Pairs;
            use_layer_norm(config, meta);
            config.parallel = true;
            if let Some(scale) = meta.f32("logit_scale").filter(|&scale| scale != 0.0) {
                config.logit_scale = 1.0 / scale;
            }
            // Cohere 2: three of four layers are windowed, and only those
            // rotate.
            if arch == "cohere2" {
                for (layer, local) in settings.windows(config, 4) {
                    if local {
                        settings.make_local(layer);
                        layer.rope_scale = rope_scale;
                        layer.rope_factors = true;
                    } else {
                        unrotated(layer);
                    }
                }
            }
        }
        // StableLM 2. The 12B runs attention and its network side by side,
        // which its file shows by leaving out the second norm.
        "stablelm" => {
            use_layer_norm(config, meta);
            config.parallel = meta.file.tensor("blk.0.ffn_norm.weight").is_none();
        }
        // GPT-NeoX and Pythia: side by side, each behind its own norm.
        "gptneox" => {
            use_layer_norm(config, meta);
            use_ungated(config, Activation::Gelu);
            config.parallel = meta.bool("use_parallel_residual").unwrap_or(true);
        }
        // Falcon: side by side, behind one norm or two.
        "falcon" => {
            use_layer_norm(config, meta);
            use_ungated(config, Activation::Gelu);
            config.parallel = true;
            if meta.file.tensor("blk.0.attn_norm_2.weight").is_some() {
                config.attn_norm = "attn_norm_2";
                config.ffn_norm = "attn_norm";
            }
        }
        // GPT-2 and StarCoder add a learned vector per position to the
        // embeddings, and rotate nothing.
        "gpt2" | "starcoder" => {
            use_layer_norm(config, meta);
            use_ungated(config, Activation::Gelu);
            config.learned_positions = true;
            config.layers.iter_mut().for_each(unrotated);
        }
        "starcoder2" | "codeshell" => {
            use_layer_norm(config, meta);
            use_ungated(config, Activation::Gelu);
        }
        "orion" => use_layer_norm(config, meta),
        "nemotron" | "jais2" => {
            use_layer_norm(config, meta);
            use_ungated(config, Activation::ReluSquared);
        }
        "arcee" => {
            config.rope = Rope::Pairs;
            use_ungated(config, Activation::ReluSquared);
        }
        // Apertus: an activation with parameters of its own in each layer.
        // The file holds them as they were learned, before their softplus.
        "apertus" => {
            let softplus = |x: f32| if x > 20.0 { x } else { x.exp().ln_1p() };
            let each = |key: &str| meta.floats(key, n_layer);
            let (alpha_n, alpha_p) = (each("xielu.alpha_n")?, each("xielu.alpha_p")?);
            let (beta, eps) = (each("xielu.beta")?, each("xielu.eps")?);
            config.ungated = true;
            for (index, layer) in config.layers.iter_mut().enumerate() {
                layer.activation = Some(Activation::Xielu {
                    alpha_n: beta[index] + softplus(alpha_n[index]),
                    alpha_p: softplus(alpha_p[index]),
                    beta: beta[index],
                    eps: eps[index],
                });
            }
        }
        // PLaMo: attention and a gated network side by side.
        "plamo" => config.parallel = true,
        // PLaMo 3: norms around both halves, and windowed layers, seven of
        // eight.
        "plamo3" => settings.make_windows(config, 8, false),
        "lfm2" | "lfm2moe" | "lfm3" => {
            config.conv_kernel = meta.required("shortconv.l_cache")?;
            for layer in &mut config.layers {
                if layer.n_head_kv == 0 {
                    layer.mixer = Mixer::ShortConv;
                    layer.n_head = 0;
                    unrotated(layer);
                }
            }
            if arch == "lfm3" {
                for (layer, local) in settings.windows(config, 0) {
                    if local && layer.mixer == Mixer::Attention {
                        settings.make_local(layer);
                    }
                }
            } else if window > 0 {
                // LFM2 can window every attention layer.
                for layer in &mut config.layers {
                    if layer.mixer == Mixer::Attention {
                        layer.window = window;
                    }
                }
            }
        }
        // Every RWKV block mixes time with a recurrent state and normalizes
        // with layer norms.
        "rwkv6" | "rwkv7" => {
            let head_size = settings.rwkv_head_size;
            if head_size == 0 || n_embd % head_size != 0 || head_size > 1024 {
                return Err(Error::format(format!(
                    "RWKV heads of {head_size} do not fit a width of {n_embd}"
                )));
            }
            config.rwkv = Some(Rwkv {
                head_size,
                rescale_every: meta.usize("rescale_every_n_layers").unwrap_or(0),
            });
            use_layer_norm(config, meta);
            config.ffn_norm = "attn_norm_2";
            let mixer = if arch == "rwkv6" {
                Mixer::Rwkv6
            } else {
                Mixer::Rwkv7
            };
            for layer in &mut config.layers {
                layer.mixer = mixer;
                layer.n_head = 0;
                layer.n_head_kv = 0;
                unrotated(layer);
            }
        }
        // DeepSeek-MoE: a Llama with experts. llama.cpp weighs them by a
        // softmax and never normalizes, whatever the file says.
        "deepseek" => {
            config.rope = Rope::Pairs;
            weigh_experts(config, Gating::Softmax, false);
        }
        // DeepSeek V2 and V3, and the models converted to their shape:
        // latent attention, rotated in pairs, and experts.
        "deepseek2" | "mistral4" => {
            config.rope = Rope::Pairs;
            let rope_dims = config.layers[0].rope_dims;
            let mla = meta.mla(rope_dims)?;
            let (rotary, score_scale) = meta.deepseek2_scales(
                1.0 / rope_scale,
                mla.nope_dims + rope_dims,
                config.rope_attn_factor,
                config.yarn.is_some(),
            );
            if let Some(yarn) = &mut config.yarn {
                yarn.attn_factor = rotary;
            }
            for layer in &mut config.layers {
                layer.n_head_kv = 1;
                layer.head_dim = rope_dims + mla.kv_rank;
                layer.attention_scale = score_scale;
            }
            config.mla = Some(mla);
            // Files without a gating function weigh experts by a softmax,
            // except GLM 4.7 Lite, which llama.cpp knows by its shape.
            let unnamed = matches!(meta.usize("expert_gating_func"), None | Some(0));
            if unnamed && matches!(n_layer, 47 | 48) && config.n_vocab == 154880 {
                if let Some(routing) = &mut config.routing {
                    routing.gating = Gating::Sigmoid;
                }
            }
        }
        // Inkling 2 and Inkling 2 Mini. Positions come from a learned bias
        // on distances, not rotation. The experts are weighed by sigmoids
        // and normalized, which llama.cpp hard-codes for these models rather
        // than reading it from the file.
        "inkling2" | "inkling2_loop" => {
            let inkling = meta.inkling(config.n_vocab, n_layer, arch == "inkling2_loop")?;
            let beta = meta.f32("activation.situ_beta").unwrap_or(0.0);
            let linear = meta.f32("activation.situ_linear_beta").unwrap_or(0.0);
            if !(beta.is_finite() && beta > 0.0 && linear.is_finite() && linear >= 0.0) {
                return Err(Error::format("Inkling: invalid SiTU activation settings"));
            }
            config.activation = Activation::Situ { beta, linear };
            config.logit_softcap = meta.f32("final_logit_softcapping").unwrap_or(0.0);
            if window == 0 {
                return Err(Error::format("Inkling: missing attention window"));
            }
            for (layer, local) in settings.windows(config, 0) {
                unrotated(layer);
                if local {
                    layer.window = window;
                }
            }
            if config.routing.is_none() {
                return Err(Error::format("Inkling without experts"));
            }
            weigh_experts(config, Gating::Sigmoid, true);
            config.inkling = Some(inkling);
        }
        _ => unreachable!("architecture was checked by the caller"),
    }
    Ok(())
}
