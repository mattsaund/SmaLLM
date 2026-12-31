//! The architectures, and the rules that set each one apart.
//!
//! A new architecture is a name in [`ARCHITECTURES`] and an arm in
//! [`apply`]. The arm starts from what most models have: attention and a
//! gated SiLU network one after the other, each behind an RMS norm, rotary
//! positions over whole heads.

use super::meta::{Meta, latent};
use super::{
    Activation, Beside, Chunks, Config, Cross, CrossSource, Decay, Decision, DecisionFamily,
    DeltaNet, Diffusion, Draft, Gating, Hyper, Indexer, LayerSpec, Lightning, MAX_TAPS, Merge,
    Mixer, Mixing, Mla, Passes, QkNorms, Rope, Rwkv, Scored, Ssm, Temperature,
};
use crate::error::{Error, Result};

/// The most layers that blocks may make by running several times, as
/// llama.cpp has it.
pub const MAX_RUNS: usize = 512;

/// Architectures this engine runs, as named in `general.architecture`.
#[rustfmt::skip]
pub const ARCHITECTURES: [&str; 181] = [
    "llama", "qwen2", "qwen3", "qwen2moe", "qwen3moe", "gemma3", "gemma4",
    "lfm2", "lfm2moe", "lfm3", "granite", "granitemoe", "olmoe", "smollm3",
    "gemma2", "phi3", "gpt-oss", "phi2", "deepseek", "deepseek2", "mamba",
    "mamba2", "granitehybrid", "rwkv6", "rwkv7", "inkling2", "inkling2_loop",
    "gemma", "olmo", "olmo2", "mistral3", "mistral4", "internlm2", "minicpm",
    "exaone", "exaone4", "seed_oss", "glm4", "glm4moe", "chatglm", "ernie4_5",
    "ernie4_5-moe", "hunyuan-dense", "hunyuan-moe", "hy_v3", "command-r",
     "cohere2", "stablelm", "gptneox", "gptj", "starcoder", "starcoder2",
    "gpt2", "falcon", "nemotron", "arcee", "apertus", "qwen", "qwen2vl",
    "qwen3vl", "qwen3vlmoe", "bailingmoe", "bailingmoe2", "dots1", "phimoe",
    "minimax-m2", "mellum", "orion", "xverse", "baichuan", "codeshell",
    "openelm", "plamo", "plamo3", "jais2", "maincoder", "granite_swa", "qwen3next", "qwen35",
    "qwen35moe", "qwen4exp", "falcon-h1", "jamba", "nemotron_h", "nemotron_h_moe",
    "gemma-embedding", "llama4", "afmoe", "spark2_5", "bitnet",
    "gemma3n", "eurobert", "neo-bert", "modern-bert", "minicpm5_moe",
    "deci", "domynedge", "llama-embed", "minicpm3", "muse-glimmer",
    "pangu-embedded", "plm", "talkie", "chameleon", "cogvlm", "deepseek2-ocr",
    "hunyuan_vl", "paddleocr", "sensenova_u1", "bloom", "jais", "mpt", "refact",
    "xing4_0", "hy_v4", "hy_v4_flash", "deepseek4", "deepseek41",
    "nanbeige", "hrm_text", "ricursive", "k2-horizon", "limite", "graniteswitch",
    "rwkv6qwen2", "arwkv7", "plamo2", "minimax-01", "zaya1", "metis16",
    "kimi-linear", "kimi-k3", "kimi-k31", "raon1", "glm5-next", "bailingmoe3", "clover_moe",
    "nemochonk",
    "deepseek32", "glm-dsa", "mistral-large4", "dots3note", "minimax-m3",
    "arctic", "beam", "cohere2moe", "dbrx", "exaone-moe", "flint", "grok",
    "grovemoe", "kolibri1", "bienenelfe1", "laguna", "maion-coder", "maple",
    "mimo2", "muse-spark", "smallthinker", "step35", "aion", "ergo",
    "quark",
    "t5", "cohere_asr_v2", "gemma-embedding2", "dream", "llada", "llada-moe", "rnd1", "clef",
    "clef-omni", "clef2", "vllm-decision2", "qwen3tts", "moshi", "pockettts",
    "zonos3", "eagle3", "dflash", "gemma4-assistant",
];

/// Gives the tensors of files that name them their own way the names that
/// the rules look for, beside their own. GPT-J's files were made in 2023 for
/// a fork of llama.cpp, which never had GPT-J itself, and keep Hugging
/// Face's names for the queries, keys and values (`blk.0.attn.q_proj.weight`).
pub(crate) fn own_names(file: &mut crate::gguf::Gguf) {
    const GPTJ: [(&str, &str); 3] = [
        (".attn.q_proj.", ".attn_q."),
        (".attn.k_proj.", ".attn_k."),
        (".attn.v_proj.", ".attn_v."),
    ];
    if file.get_str("general.architecture") != Some("gptj") {
        return;
    }
    let renamed: Vec<(String, String)> = file
        .tensors()
        .iter()
        .filter_map(|tensor| {
            let name = &tensor.name;
            let (theirs, ours) = GPTJ.iter().find(|(theirs, _)| name.contains(theirs))?;
            Some((name.clone(), name.replacen(theirs, ours, 1)))
        })
        .collect();
    for (name, alias) in renamed {
        file.alias(&name, alias);
    }
}

/// What the rules choose from: the file's metadata, and the settings every
/// file may have.
pub(super) struct Settings<'a> {
    pub meta: Meta<'a>,
    /// Positions the windowed layers look back. Zero when the file names no
    /// window.
    pub window: usize,
    /// Multiplier on the rotary angles of the layers that are not windowed.
    pub rope_scale: f32,
    /// Head widths and rotary settings of the windowed layers.
    pub local_head_dim: usize,
    pub local_value_dim: usize,
    pub local_rope_dims: usize,
    pub local_rope_base: f32,
    /// Width of an RWKV head.
    pub rwkv_head_size: usize,
}

impl Settings<'_> {
    /// Turns a layer into a sliding-window layer with the widths and rotary
    /// settings those layers use.
    pub(super) fn make_local(&self, layer: &mut LayerSpec) {
        layer.window = self.window;
        layer.head_dim = self.local_head_dim;
        layer.value_dim = self.local_value_dim;
        layer.rope_dims = self.local_rope_dims;
        layer.rope_base = self.local_rope_base;
        layer.rope_scale = 1.0;
        layer.rope_factors = false;
        layer.attention_scale = 1.0 / (self.local_head_dim as f32).sqrt();
    }

    /// Each layer, and whether it looks back over a window. `period` is the
    /// pattern of a file that gives none, see [`Meta::window_pattern`].
    pub(super) fn windows<'c>(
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

    /// Checks that a file says how far windowed layers look, and, where no
    /// `period` stands in for it, which layers they are.
    fn need_windows(&self, config: &Config, period: usize) -> Result<()> {
        let pattern = self.meta.key("attention.sliding_window_pattern");
        if self.window == 0 || (period == 0 && self.meta.file.get(&pattern).is_none()) {
            return Err(Error::format(format!(
                "{}: missing attention windows",
                config.arch
            )));
        }
        Ok(())
    }

    /// Makes the windowed layers of a model that must have some, and that
    /// rotates no other layers. They rotate with `base` and the scaling of
    /// the file. `period` is as in [`windows`](Self::windows).
    fn rotate_windows_only(&self, config: &mut Config, period: usize, base: f32) -> Result<()> {
        self.need_windows(config, period)?;
        for (layer, local) in self.windows(config, period) {
            if local {
                self.make_local(layer);
                layer.rope_base = base;
                layer.rope_scale = self.rope_scale;
                layer.rope_factors = true;
            } else {
                unrotated(layer);
            }
        }
        Ok(())
    }

    /// The rotary base of the windowed layers of models in which it is that
    /// of the others unless the file gives another.
    fn window_base(&self, config: &Config) -> f32 {
        let base = config.layers[0].rope_base;
        self.meta.f32("rope.freq_base_swa").unwrap_or(base)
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

/// Rotates by the plain frequencies of the layer's base, whatever stretching
/// of positions the file describes.
fn rotate_plainly(layer: &mut LayerSpec) {
    layer.rope_scale = 1.0;
    layer.rope_factors = false;
    layer.stretched = false;
}

/// A bias by distance (ALiBi) in place of rotation. `steepest` is zero for
/// models that have neither.
fn use_alibi(config: &mut Config, steepest: f32) {
    config.alibi = steepest;
    config.layers.iter_mut().for_each(unrotated);
}

/// Turns a layer into a delta net, which has no attention heads.
fn make_delta(layer: &mut LayerSpec, shape: DeltaNet) {
    layer.mixer = Mixer::DeltaNet(shape);
    layer.n_head = 0;
    layer.n_head_kv = 0;
    unrotated(layer);
}

/// Turns the layers that the file says are recurrent into delta nets, three of
/// four where it does not.
fn delta_layers(config: &mut Config, meta: &Meta, shape: DeltaNet) {
    let recurrent = meta.recurrent_layers(config.n_layer, 4);
    for (layer, recurrent) in config.layers.iter_mut().zip(recurrent) {
        if recurrent {
            make_delta(layer, shape);
        }
    }
}

/// Turns a layer into one of latent attention.
fn make_latent(layer: &mut LayerSpec, mla: Mla) {
    layer.n_head_kv = 1;
    layer.head_dim = mla.kv_rank + mla.shared_dims;
    layer.attention_scale = 1.0 / (mla.key_dims() as f32).sqrt();
    layer.mla = Some(mla);
}

/// Kimi's delta attention in the layers without key/value heads, and latent
/// attention in the others.
fn kimi_layers(config: &mut Config, meta: &Meta) -> Result<()> {
    let heads = config.layers[0].n_head;
    let shape = meta.kimi_delta(heads, Decay::Softplus, config.norm_eps)?;
    delta_or_latent(config, meta, shape)
}

/// The same for delta nets of this shape.
fn delta_or_latent(config: &mut Config, meta: &Meta, shape: DeltaNet) -> Result<()> {
    let mla = meta.mla(config.layers[0].rope_dims)?;
    for layer in &mut config.layers {
        match layer.n_head_kv {
            0 => make_delta(layer, shape),
            _ => make_latent(layer, mla),
        }
    }
    Ok(())
}

/// Latent attention in every layer, without the corrections that DeepSeek V2
/// makes for stretched positions.
fn use_latent_attention(config: &mut Config, meta: &Meta) -> Result<Mla> {
    let mla = meta.mla(config.layers[0].rope_dims)?;
    for layer in &mut config.layers {
        make_latent(layer, mla);
    }
    Ok(mla)
}

/// DeepSeek's latent attention in every layer, rotated in pairs, and scaled
/// as theirs is under YaRN.
fn deepseek_attention(config: &mut Config, meta: &Meta, rope_scale: f32) -> Result<()> {
    config.rope = Rope::Pairs;
    let mla = use_latent_attention(config, meta)?;
    let (rotary, score_scale) = meta.deepseek2_scales(
        1.0 / rope_scale,
        mla.key_dims(),
        config.rope_attn_factor,
        config.yarn.is_some(),
    );
    if let Some(yarn) = &mut config.yarn {
        yarn.attn_factor = rotary;
    }
    for layer in &mut config.layers {
        layer.attention_scale = score_scale;
    }
    Ok(())
}

/// LayerNorm in place of RMS norm, with the epsilon files give for it. The
/// norms of queries and keys are LayerNorms then as well.
fn use_layer_norm(config: &mut Config, meta: &Meta) {
    config.layer_norm = true;
    config.norm_eps = meta.f32("attention.layer_norm_epsilon").unwrap_or(1e-5);
    config.qk_norms = QkNorms::Layer(config.norm_eps);
}

/// Scales token embeddings by the root of their width, and no rows that take
/// their place.
fn scale_tokens(config: &mut Config) {
    config.embedding_scale = (config.n_embd as f32).sqrt();
    config.scales_tokens = true;
}

/// Has the decoder of a model with two stacks attend to `source`. It starts
/// with the token that the file has for that, or else with the one that its
/// texts begin with.
fn attend_across(meta: &Meta, config: &mut Config, source: CrossSource) -> Result<()> {
    let start = meta
        .usize("decoder_start_token_id")
        .or_else(|| meta.file.get_usize("tokenizer.ggml.bos_token_id"))
        .filter(|&token| token < config.n_vocab)
        .ok_or_else(|| Error::format("a decoder without a token to start with"))?;
    config.cross = Some(Cross {
        start: start as u32,
        source,
    });
    Ok(())
}

/// A feed-forward network without a gate.
fn use_ungated(config: &mut Config, activation: Activation) {
    config.ungated = true;
    config.activation = activation;
}

/// The activation that a file names, in Hugging Face's words, or `other`
/// where it names none. Plain "gelu" is the one with the error function.
pub(super) fn named_activation(meta: &Meta, other: Activation) -> Result<Activation> {
    Ok(match meta.text("hidden_activation") {
        None => other,
        Some("gelu" | "gelu_python") => Activation::GeluExact,
        Some(
            "gelu_accurate" | "gelu_fast" | "gelu_new" | "gelu_python_tanh" | "gelu_pytorch_tanh",
        ) => Activation::Gelu,
        Some("silu" | "swish") => Activation::Silu,
        Some("relu") => Activation::Relu,
        Some(name) => return Err(Error::unsupported(format!("the activation {name}"))),
    })
}

/// Weighs the experts as llama.cpp hard-codes it for the architecture,
/// whatever the file says.
fn weigh_experts(config: &mut Config, gating: Gating, normalize: bool) {
    if let Some(routing) = &mut config.routing {
        routing.gating = gating;
        routing.normalize = normalize;
    }
}

/// The same, for architectures that leave the weights unscaled as well.
fn weigh_unscaled(config: &mut Config, gating: Gating, normalize: bool) {
    weigh_experts(config, gating, normalize);
    if let Some(routing) = &mut config.routing {
        routing.scale = 1.0;
    }
}

/// Normalizes the weights of the experts only if the file says so.
fn normalize_if_told(config: &mut Config, meta: &Meta) {
    if let Some(routing) = &mut config.routing {
        routing.normalize = meta.bool("expert_weights_norm").unwrap_or(false);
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

/// Limits the activations of the experts in the layers that the file has a
/// limit for. `after` is as in [`Activation::silu_clamped`].
fn clamp_experts(config: &mut Config, meta: &Meta, after: bool) -> Result<()> {
    let limits = meta.layer_floats("swiglu_clamp_exp", config.n_layer)?;
    for (layer, limit) in config.layers.iter_mut().zip(limits.unwrap_or_default()) {
        layer.expert_activation = Activation::silu_clamped(limit, after);
    }
    Ok(())
}

/// The same for the other networks, the shared expert among them. The limits
/// are under `key`.
fn clamp_networks(config: &mut Config, meta: &Meta, key: &str, after: bool) -> Result<()> {
    let limits = meta.layer_floats(key, config.n_layer)?;
    for (layer, limit) in config.layers.iter_mut().zip(limits.unwrap_or_default()) {
        layer.activation = Activation::silu_clamped(limit, after);
    }
    Ok(())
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

/// How many of the first blocks add rows of an image's own after them
/// (Qwen3-VL's deepstack), at most every block.
fn deepstack(meta: &Meta, n_layer: usize) -> Result<usize> {
    match meta.usize("n_deepstack_layers").unwrap_or(0) {
        count if count <= n_layer => Ok(count),
        count => Err(Error::format(format!(
            "{count} deepstack blocks in a model of {n_layer}"
        ))),
    }
}

/// The settings of a decision model, for a file that says it is one. Clef's
/// head is on the layers of Qwen3.5, or Qwen3-Omni's (Clef Omni), or Qwen 4
/// Exp's (Clef 2), and Decision 2's on those of Qwen3. The other families are
/// models of known architectures.
fn decision(meta: &Meta) -> Result<Option<Decision>> {
    let family = match (meta.text("decision.type"), meta.arch) {
        (_, "clef" | "clef-omni" | "clef2") => DecisionFamily::Clef,
        (_, "vllm-decision2") => DecisionFamily::Decision2,
        (Some(name), _) => DecisionFamily::from_name(name)
            .ok_or_else(|| Error::unsupported(format!("decision models of the type {name}")))?,
        (None, _) => return Ok(None),
    };
    let mut decision = Decision {
        family,
        eps: 0.0,
        heads: 0,
        blocks: 0,
        routing: 0,
    };
    let added = family.adds_blocks();
    if !added && !matches!(family, DecisionFamily::Clef | DecisionFamily::Decision2) {
        return Ok(Some(decision));
    }
    let eps = meta.f32("attention.layer_norm_epsilon");
    decision.eps = eps.ok_or_else(|| Error::format("a decision head without an epsilon"))?;
    if family == DecisionFamily::Decision2 {
        return Ok(Some(decision));
    }
    let blocks = |key: &str| {
        let blocks = meta.usize(key).filter(|&blocks| blocks <= 512);
        blocks.ok_or_else(|| Error::format(format!("missing or invalid {key}")))
    };
    decision.blocks = blocks("decision.block_count")?;
    let heads = match added {
        // Its blocks are the last of the file, which has their heads in the
        // list of all.
        true => {
            let all = meta.per_layer("attention.head_count", meta.required("block_count")?)?;
            all.last().copied().unwrap_or(0)
        }
        false => {
            decision.routing = blocks("decision.routing_block_count")?;
            meta.required("decision.head_count")?
        }
    };
    decision.heads = Some(heads)
        .filter(|heads| (1..=1 << 12).contains(heads))
        .ok_or_else(|| Error::format("a decision head without attention heads"))?;
    Ok(Some(decision))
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

/// Hy 4's hyper-connections (iHC).
fn independent_streams(meta: &Meta) -> Result<Hyper> {
    let eps = meta.hyper_eps()?;
    let write_scale = meta
        .f32("hyper_connection.magnitude")
        .filter(|scale| scale.is_finite())
        .ok_or_else(|| Error::format("missing or invalid hyper-connection magnitude"))?;
    Ok(Hyper {
        read_floor: eps,
        write_scale,
        write_floor: eps,
        merge: Merge::Learned,
        ..meta.hyper()?
    })
}

/// What DeepSeek V4 and V4.1 have around their attention: experts weighed by
/// the root of a softplus, with clamped activations, and hyper-connections
/// whose streams mix. Returns the latter.
fn compressed_streams(config: &mut Config, meta: &Meta) -> Result<Hyper> {
    let gating = config.routing.map(|routing| routing.gating);
    if gating != Some(Gating::SqrtSoftplus) {
        return Err(Error::unsupported("DeepSeek V4 with other expert weights"));
    }
    mixed_streams(config, meta)
}

/// Clamped activations, and hyper-connections whose streams mix by Sinkhorn's
/// matrices (DeepSeek V4, GLM 5 Next). Returns the latter.
fn mixed_streams(config: &mut Config, meta: &Meta) -> Result<Hyper> {
    // A file without limits for the networks beside the experts has theirs.
    clamp_experts(config, meta, false)?;
    let key = match meta.file.get(&meta.key("swiglu_clamp_shexp")) {
        Some(_) => "swiglu_clamp_shexp",
        None => "swiglu_clamp_exp",
    };
    clamp_networks(config, meta, key, false)?;
    let eps = meta.hyper_eps()?;
    Ok(Hyper {
        read_floor: eps,
        mixing: meta.sinkhorn(eps, f32::INFINITY, false)?,
        ..meta.hyper()?
    })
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
    config.decision = decision(meta)?;

    match arch.as_str() {
        // Llama weights are stored so that neighbors rotate together.
        // Mixtral is a Llama with experts.
        "llama" | "internlm2" | "xverse" | "ernie4_5" | "chatglm" | "llama-embed" => {
            config.rope = Rope::Pairs;
        }
        "maincoder" => {
            config.rope = Rope::Pairs;
            config.norm_after_rotation = true;
        }
        // Decision 2 is a Qwen3 with a head that scores the options of a
        // question.
        "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe" | "olmoe" | "exaone" | "openelm"
        | "vllm-decision2" => {}
        // Qwen3-Next and Qwen3.5: three of four layers are gated delta nets.
        // The attention of the others has a gate on every output. Clover is
        // built like Qwen3.5. Clef is one with a head that decides the
        // questions of a request together.
        "qwen3next" | "qwen35" | "qwen35moe" | "clover_moe" | "clef" => {
            config.ffn_norm = "post_attention_norm";
            weigh_experts(config, Gating::Softmax, true);
            // llama.cpp hard-codes Clover's epsilon.
            let eps = match arch.as_str() {
                "clover_moe" => 1e-6,
                _ => config.norm_eps,
            };
            let shape = meta.delta_net(eps)?;
            delta_layers(config, meta, shape);
            // Qwen3.5 places the rows of images by M-RoPE, whose sections
            // take turns pair by pair, as Qwen3-VL's do. Text turns as it
            // would without them.
            if matches!(arch.as_str(), "qwen35" | "qwen35moe" | "clef") {
                config.rope_sections = meta.rope_sections()?;
                config.rope_interleaved = true;
            }
        }
        // Qwen 4 Exp: these layers with sigmoids for gates, between
        // hyper-connections that normalize what halves read. The attention
        // chooses blocks of positions, and one of the delta nets has a table
        // of n-grams in front of it, which hashes an image as its
        // placeholder.
        "qwen4exp" | "clef2" => {
            config.rope_sections = meta.rope_sections()?;
            config.rope_interleaved = true;
            weigh_unscaled(config, Gating::Softmax, true);
            config.pre_norms = false;
            config.hyper = Some(Hyper {
                rank: meta.rank("hyper_connection.low_rank")?,
                merge: Merge::Learned,
                ..meta.hyper()?
            });
            let shape = DeltaNet {
                sigmoid: true,
                ..meta.delta_net(config.norm_eps)?
            };
            delta_layers(config, meta, shape);
            let ratios = meta.usize_array("attention.compress_ratios");
            let mut ratios = ratios.unwrap_or_default();
            ratios.resize(n_layer, 0);
            if let Some(&ratio) = ratios.iter().find(|&&ratio| ratio > 0) {
                if ratios.iter().any(|&other| other != 0 && other != ratio) {
                    return Err(Error::unsupported("blocks of several sizes"));
                }
                let indexer = Indexer {
                    weighted: false,
                    ..meta.indexer(config.rope, None)?
                };
                config.indexer = Some(meta.block_indexer(indexer, ratio)?);
                for (layer, own) in ratios.into_iter().enumerate() {
                    if own > 0 && config.layers[layer].mixer == Mixer::Attention {
                        config.add_index(layer, ratio);
                    }
                }
            }
            config.read_engram(meta, false)?;
            if config
                .engram
                .as_ref()
                .is_some_and(|engram| engram.taps == 0)
            {
                return Err(Error::format("Engram without a convolution"));
            }
            if let Some(engram) = &mut config.engram {
                let placeholder = meta.usize("ple.image_token_id").filter(|&token| token > 0);
                let placeholder = placeholder.and_then(|token| u32::try_from(token).ok());
                engram.media_token = Some(placeholder.unwrap_or(engram.pad));
            }
        }
        // The text side of ZONOS3: the same layers, with attention that has a
        // gate per head, and experts in a space of their own. Every half of a
        // block reads the embeddings and what each half before it put out.
        "zonos3" => {
            config.rope = Rope::Pairs;
            config.required = &["attn_gate"];
            config.unit_embeddings = true;
            config.residual_group = 1;
            config.qk_norms = QkNorms::RmsOfBoth;
            config.inner_eps = Some(1e-6);
            weigh_experts(config, Gating::SoftmaxChosen, false);
            if let Some(routing) = &mut config.routing {
                routing.normed = true;
            }
            let shape = meta.delta_net(1e-6)?;
            delta_layers(config, meta, shape);
        }
        // Kimi Linear: Kimi's delta attention in the layers without
        // key/value heads, and latent attention without positions in the
        // others.
        "kimi-linear" => {
            if let Some(routing) = &mut config.routing {
                routing.normalize = true;
            }
            kimi_layers(config, meta)?;
            config.layers.iter_mut().for_each(unrotated);
        }
        // Kimi K3: the same with a bound on the decays, gates on the latent
        // attention, SiTU, and experts in a space of their own. Halves of
        // blocks read the residual streams of earlier groups of them. K3.1
        // has indexers in its latent attention.
        "kimi-k3" | "kimi-k31" => {
            normalize_if_told(config, meta);
            config.activation = meta.situ()?;
            let blocks = meta.usize("attn_res.block_size").unwrap_or(0);
            config.residual_group = blocks.saturating_mul(2);
            kimi_layers(config, meta)?;
            config.layers.iter_mut().for_each(unrotated);
            if arch == "kimi-k31" && meta.usize("attention.indexer.top_k").unwrap_or(0) > 0 {
                let own = meta.flags("attention.indexer.types", n_layer);
                let eps = meta.f32("attention.layer_norm_epsilon").unwrap_or(1e-5);
                let indexer = meta.indexer(config.rope, Some(eps))?;
                config.index_layers(indexer, 1, &own)?;
            }
        }
        // Ling 3 has the same mix of layers, with a bound on the decays,
        // rotation and gates in latent attention, and limits on activations.
        // The files of its image model rotate halves.
        "bailingmoe3" => {
            let sections = meta.usize_array("rope.dimension_sections");
            let sections = sections.unwrap_or_default();
            if sections.len() < 2 || sections[0] == 0 || sections[1] == 0 {
                config.rope = Rope::Pairs;
            }
            normalize_if_told(config, meta);
            clamp_experts(config, meta, true)?;
            clamp_networks(config, meta, "swiglu_clamp_shexp", true)?;
            if meta.bool("kda.safe_gate") == Some(false) {
                return Err(Error::unsupported("delta attention with unbounded decays"));
            }
            if meta.f32("kda.gate_lower_bound").is_none() {
                return Err(Error::format("delta attention without a bound on decays"));
            }
            kimi_layers(config, meta)?;
        }
        // Raon 1: the same mix of layers between hyper-connections. Its delta
        // attention writes by a gate of its own. llama.cpp divides keys and
        // queries by their length, and by a millionth where they are shorter,
        // which is what the epsilon stands for here.
        "raon1" => {
            normalize_if_told(config, meta);
            if let Some(routing) = &mut config.routing {
                routing.sum_eps = 1e-20;
            }
            config.activation = meta.situ()?;
            config.inner_eps = Some(meta.number("attention.latent_norm_rms_epsilon")?);
            let heads = config.layers[0].n_head;
            let shape = DeltaNet {
                rank: meta.rank("ssm.time_step_rank")?,
                ..meta.kimi_delta(heads, Decay::Inside, 1e-12)?
            };
            delta_or_latent(config, meta, shape)?;
            config.layers.iter_mut().for_each(unrotated);
            config.hyper = Some(Hyper {
                write_scale: meta.number("hyper_connection.magnitude")?,
                eps: meta.hyper_eps()?,
                mixing: Mixing::Helmert,
                ..meta.hyper()?
            });
        }
        // GLM 5 Next: the mix of layers again, between DeepSeek V4's
        // hyper-connections. The indexers of its latent attention choose
        // blocks of positions.
        "glm5-next" => {
            normalize_if_told(config, meta);
            sigmoid_by_default(config, meta);
            let heads = config.layers[0].n_head;
            let shape = meta.kimi_delta(heads, Decay::Softplus, 1e-6)?;
            delta_or_latent(config, meta, shape)?;
            config.layers.iter_mut().for_each(unrotated);
            config.hyper = Some(mixed_streams(config, meta)?);
            let eps = meta.f32("attention.layer_norm_epsilon").unwrap_or(0.0);
            let indexer = meta.indexer(config.rope, Some(eps))?;
            let ratio = meta.indexer_pool()?;
            let indexer = meta.block_indexer(indexer, ratio)?;
            let own = meta.flags("attention.indexer.types", n_layer);
            config.index_layers(indexer, ratio, &own)?;
        }
        // NemoChonk: delta products in the layers without key/value heads, and
        // attention without positions in the others, to what an indexer
        // chooses. The residual streams have constant weights. Experts work in
        // a space of their own, and read the streams as they were before the
        // block.
        "nemochonk" => {
            use_ungated(config, Activation::ReluSquaredCapped(16.0));
            normalize_if_told(config, meta);
            sigmoid_by_default(config, meta);
            let by_scores = match meta.text("router_bias_space") {
                Some("logit") => true,
                Some("score") => false,
                _ => return Err(Error::unsupported("a router bias of another kind")),
            };
            if let Some(routing) = &mut config.routing {
                routing.by_scores = by_scores;
                routing.early = true;
            }
            let shape = meta.delta_products(3)?;
            for (index, layer) in config.layers.iter_mut().enumerate() {
                match layer.n_head_kv {
                    0 => make_delta(layer, shape),
                    _ => unrotated(layer),
                }
                let norm = format!("blk.{index}.ffn_norm.weight");
                layer.bare = meta.file.tensor(&norm).is_none();
            }
            config.hyper = Some(Hyper {
                mixing: Mixing::Fixed,
                merge: Merge::Learned,
                ..meta.hyper()?
            });
            let eps = meta.number("attention.layer_norm_epsilon")?;
            let indexer = meta.indexer(config.rope, Some(eps))?;
            config.index_layers(indexer, 1, &vec![true; n_layer])?;
        }
        // The language models of image models. A text position is the same
        // along their first three axes and zero along the fourth, so the pairs
        // of the fourth stay still. The rows of an image are placed by their
        // line and column (`media.rs`). Qwen3-VL's sections take turns pair by
        // pair. Qwen3-TTS, which goes from text to codes of speech, is built
        // like Qwen3-VL. Its output matrix scores the codes alone, which are
        // the last tokens.
        "qwen2vl" => config.rope_sections = meta.rope_sections()?,
        "qwen3vl" | "qwen3tts" => {
            config.scored = Scored::Last;
            config.rope_sections = meta.rope_sections()?;
            config.rope_interleaved = true;
            config.deepstack = deepstack(meta, config.n_layer)?;
        }
        // Hibiki, and other models made like Moshi: a Llama whose layers all
        // look back over a window. Its output matrix leaves out the last
        // tokens, which only start a stream.
        "moshi" => {
            config.rope = Rope::Pairs;
            config.scored = Scored::First;
            let window = meta.required("attention.sliding_window")?;
            config
                .layers
                .iter_mut()
                .for_each(|layer| layer.window = window);
        }
        "qwen3vlmoe" | "clef-omni" => {
            weigh_experts(config, Gating::Softmax, true);
            config.rope_sections = meta.rope_sections()?;
            config.rope_interleaved = true;
            config.deepstack = deepstack(meta, config.n_layer)?;
        }
        "paddleocr" => config.rope_sections = meta.rope_sections()?,
        // SenseNova U1 rotates the first half of a head by the position, and
        // the second half by the place in an image, which text has none of.
        // The halves are normalized on their own.
        "sensenova_u1" => {
            config.qk_norms = QkNorms::RmsOfHalves;
            for layer in &mut config.layers {
                rotate_plainly(layer);
                layer.rope_dims = layer.head_dim / 2;
            }
            config.spatial_rope = Some(meta.f32("rope.freq_base_spatial").unwrap_or(10000.0));
        }
        // CogVLM has matrices of its own for image tokens, which text does
        // not use. The rope base is the file's: the first CogVLM's files
        // have none and take 10000, CogVLM2's say 500000. llama.cpp uses
        // 10000 for both.
        "cogvlm" => {
            config.layers.iter_mut().for_each(rotate_plainly);
            config.visual_experts = true;
        }
        // Chameleon never answers with image tokens, as llama.cpp runs it. Its
        // larger model normalizes what the halves of its blocks put out. Its
        // networks read the hidden state, where llama.cpp b12870 gives them
        // what attention put out alone.
        "chameleon" => {
            config.rope = Rope::Pairs;
            config.qk_norms = QkNorms::Layer(1e-5);
            config.masked_tokens = 4..8196;
            if meta.bool("swin_norm").unwrap_or(false) {
                config.pre_norms = false;
                config.post_norms = ["attn_norm", "ffn_norm"];
            }
        }
        // The first Qwen. Its files count the gate and up projections
        // together.
        "qwen" => {
            for layer in &mut config.layers {
                layer.n_ff /= 2;
            }
        }
        // The 13B Baichuan adds a bias by distance (ALiBi) in place of
        // rotation.
        "baichuan" => match n_layer {
            32 => config.rope = Rope::Pairs,
            40 => use_alibi(config, 8.0),
            _ => {
                return Err(Error::unsupported(
                    "Baichuan models other than the 7B and the 13B",
                ));
            }
        },
        // These have a bias by distance in place of rotation. Bloom also
        // normalizes its embeddings.
        "refact" => use_alibi(config, 8.0),
        "bloom" => {
            use_layer_norm(config, meta);
            use_ungated(config, Activation::Gelu);
            use_alibi(config, 8.0);
            config.embedding_norm = true;
        }
        // Jais divides its scores by the width of a head, not its root.
        "jais" => {
            use_layer_norm(config, meta);
            use_alibi(config, meta.alibi()?);
            for layer in &mut config.layers {
                layer.attention_scale = 1.0 / layer.head_dim as f32;
            }
        }
        // MPT has the bias, or learned positions, or neither. It was trained
        // with the exact GELU, for which llama.cpp has the approximation.
        "mpt" => {
            use_layer_norm(config, meta);
            use_ungated(config, Activation::GeluExact);
            use_alibi(config, meta.alibi()?);
            config.clamp_qkv = meta.f32("attention.clamp_kqv").unwrap_or(0.0);
            config.learned_positions = meta.file.tensor("position_embd.weight").is_some();
        }
        "ernie4_5-moe" => {
            config.rope = Rope::Pairs;
            weigh_experts(config, Gating::Softmax, true);
        }
        // Mistral 3 and its small models (Ministral 3). YaRN's magnitude on
        // rotated values is set as llama.cpp sets it, and queries are scaled
        // up with the log of the position when the file says so. Voxtral
        // Realtime's text model lags its sound by a delay, and looks back
        // over 8192 places, as its config says and its file does not.
        "mistral3" => {
            config.rope = Rope::Pairs;
            weigh_experts(config, Gating::Softmax, true);
            if let Some(delay) = meta.usize("realtime_delay_tokens") {
                config.realtime_delay = Some(delay);
                let window = meta.usize("attention.sliding_window").unwrap_or(8192);
                config
                    .layers
                    .iter_mut()
                    .for_each(|layer| layer.window = window);
            }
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
                    power: false,
                    unrotated: false,
                });
            }
        }
        // Nanbeige: a Llama whose blocks run several times over. The file
        // counts each of them once.
        "nanbeige" => {
            config.rope = Rope::Pairs;
            let loops = meta.usize("num_loops").unwrap_or(1);
            if loops == 0 || n_layer > MAX_RUNS / loops {
                return Err(Error::format(format!(
                    "{n_layer} blocks that run {loops} times"
                )));
            }
            if loops > 1 {
                config.layers = vec![config.layers.clone(); loops].concat();
                config.n_layer = config.layers.len();
                config.passes = Some(Passes::Repeated {
                    blocks: n_layer,
                    norm: !meta.bool("skip_loop_final_norm").unwrap_or(false),
                });
            }
        }
        // HRM-Text: a low and a high stack of blocks take turns. Norms have
        // no gains, and every attention output has a gate. The file counts
        // every run of a block.
        "hrm_text" => {
            config.learned_gains = false;
            if let Some(scale) = meta.f32("embedding_scale").filter(|&scale| scale != 0.0) {
                config.embedding_scale = scale;
            }
            let blocks = meta.required("hrm.layers_per_stack")?;
            let cycles = meta.required("hrm.l_cycles")?;
            let high = meta.required("hrm.h_cycles")?;
            let runs = cycles
                .checked_add(1)
                .and_then(|runs| runs.checked_mul(high)?.checked_mul(blocks));
            if runs != Some(n_layer) || n_layer > MAX_RUNS {
                return Err(Error::format(format!(
                    "stacks of {blocks} layers, run {high} times {cycles} and one times, are not \
                     {n_layer} layers"
                )));
            }
            config.passes = Some(Passes::Hierarchy { blocks, cycles });
        }
        // Ricursive: gates on the attention output, norms around both halves,
        // and values that may read the embeddings. Windowed layers rotate,
        // and no others.
        "ricursive" => {
            if let Some(scale) = meta.f32("embedding_scale").filter(|&scale| scale != 0.0) {
                config.embedding_scale = scale;
            }
            let pattern = meta
                .file
                .get_array(&meta.key("attention.sliding_window_pattern"));
            if pattern.is_some_and(|pattern| pattern.len() != n_layer) {
                return Err(Error::format("Ricursive: invalid windows"));
            }
            settings.rotate_windows_only(config, 5, settings.local_rope_base)?;
            let rotates = meta.flags("attention.rope_pattern", n_layer);
            let given = meta.file.get(&meta.key("attention.rope_pattern")).is_some();
            let same = |(layer, rotates): (&LayerSpec, &bool)| (layer.window > 0) == *rotates;
            if given && !config.layers.iter().zip(&rotates).all(same) {
                return Err(Error::format("Ricursive: windowed layers must rotate"));
            }
            let limits = meta.layer_floats("swiglu_clamp", n_layer)?;
            let wrong = |limit: &&f32| !limit.is_finite() || **limit < 0.0;
            if let Some(limit) = limits.iter().flatten().find(wrong) {
                return Err(Error::format(format!("a feed-forward limit of {limit}")));
            }
            clamp_networks(config, meta, "swiglu_clamp", false)?;
        }
        // K2 Horizon: RMS norms over parts of a row, gains per head on
        // queries and keys, softplus gates on the attention output, and
        // experts in the feed-forward network and for the values.
        "k2-horizon" => {
            sigmoid_by_default(config, meta);
            config.qk_norms = QkNorms::RmsOfHeads;
            config.softplus_gates = std::f32::consts::LN_2;
            config.norm_groups = meta
                .usize("attention.group_norm_groups")
                .filter(|&groups| groups > 0)
                .unwrap_or(1);
            if n_embd % config.norm_groups != 0 {
                return Err(Error::format(format!(
                    "norms of {} parts for a width of {n_embd}",
                    config.norm_groups
                )));
            }
            if let Some(routing) = &config.routing {
                config.value_routing = meta.value_routing(routing)?;
            }
        }
        // Limite: no learned gains, values with an embedding of the token,
        // gates per head, learned residual scales, and blocks that mix the
        // inputs of earlier ones. Windowed layers rotate, and no others.
        "limite" => {
            config.rope = Rope::Pairs;
            config.learned_gains = false;
            config.unit_embeddings = true;
            config.qk_norms = QkNorms::RmsOfBoth;
            config.own_value_eps = meta.f32("attention.xsa_epsilon").unwrap_or(0.0);
            let scale = meta
                .f32("attention.scale")
                .ok_or_else(|| Error::format("Limite: missing attention scale"))?;
            settings.rotate_windows_only(config, 4, settings.local_rope_base)?;
            let taps = meta.taps(n_layer, MAX_TAPS)?;
            for (layer, taps) in config.layers.iter_mut().zip(taps) {
                layer.attention_scale = scale;
                layer.taps = taps;
            }
            let key = meta.key("final_logit_sigmoid_capping");
            let caps = meta.file.get_array(&key).filter(|caps| caps.len() == 3);
            if let Some(caps) = caps {
                let caps = [0, 1, 2].map(|index| caps.number(index).unwrap_or(0.0) as f32);
                if caps[0] != 0.0 && caps[2] != 0.0 {
                    config.logit_sigmoid = Some(caps);
                }
            }
        }
        // ZAYA1: attention over convolved queries and keys, and one expert
        // or none per token, picked by routers that pass a state on. What
        // the outputs join is scaled channel by channel.
        "zaya1" => {
            config.cca = true;
            weigh_experts(config, Gating::Softmax, false);
            let first = &config.layers[0];
            let same = |layer: &LayerSpec| {
                (layer.n_head, layer.n_head_kv, layer.head_dim) == (first.n_head, 2, first.head_dim)
            };
            let used = config.routing.map_or(0, |routing| routing.used);
            if meta.usize("ssm.conv_kernel") != Some(2)
                || used != 1
                || !config.layers.iter().all(same)
            {
                return Err(Error::unsupported(
                    "ZAYA1 with other convolutions, heads or experts",
                ));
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
        // MiniCPM 3 scales the same way, without factors in its files, and
        // attends through a latent.
        "minicpm3" => {
            config.embedding_scale = 12.0;
            config.residual_scale = 1.4 / (n_layer as f32).sqrt();
            config.logit_scale = n_embd as f32 / 256.0;
            use_latent_attention(config, meta)?;
        }
        "plm" => {
            config.rope = Rope::Pairs;
            use_ungated(config, Activation::ReluSquared);
            use_latent_attention(config, meta)?;
        }
        "granite" | "granitemoe" | "granitehybrid" | "graniteswitch" => {
            config.rope = Rope::Pairs;
            granite_scales(config, meta, [1.0; 3]);
            // Granite Switch: control tokens switch adapters on that are
            // part of the model.
            if arch == "graniteswitch" {
                config.switch = Some(meta.switch(config.n_vocab)?);
            }
            // Granite Vision 4.1: rows of media carry rows that blocks add
            // after them, and only tokens are scaled, as llama.cpp does it.
            if let Some((map, count)) = meta.deepstack_mapping(config.n_layer)? {
                config.deepstack = count;
                config.deepstack_map = map;
                config.scales_tokens = true;
            }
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
                    power: false,
                    unrotated: true,
                });
                for (layer, local) in settings.windows(config, 4) {
                    if local {
                        layer.window = 8192;
                        layer.rope_base = settings.local_rope_base;
                    }
                }
            }
            // Every fourth layer rotates nothing, unless the file says which.
            let named = meta.file.get(&meta.key("attention.rope_pattern")).is_some();
            let rotates = match named {
                true => meta.flags("attention.rope_pattern", n_layer),
                false => (0..n_layer)
                    .map(|i| !config.chunked || i % 4 != 3)
                    .collect(),
            };
            for (layer, _) in config.layers.iter_mut().zip(rotates).filter(|(_, r)| !r) {
                unrotated(layer);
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
            config.activation = Activation::GeluExact;
            settings.make_windows(config, 0, true);
        }
        // Muse Glimmer: normalized embeddings, gates on the attention output,
        // and norms around both halves. Three of four layers are windowed,
        // and only those rotate.
        "muse-glimmer" => {
            meta.required("attention.sliding_window")?;
            config.rope = Rope::Pairs;
            config.unit_embeddings = true;
            config.post_norm_eps = Some(1e-8);
            config.logit_scale = 1.0 / meta.number("logit_scale")?;
            config.logit_softcap = meta.f32("final_logit_softcapping").unwrap_or(30.0);
            for (layer, local) in settings.windows(config, 4) {
                match local {
                    true => settings.make_local(layer),
                    false => unrotated(layer),
                }
            }
        }
        // Domyn-Edge: windowed layers, whose heads have a width of their own,
        // and norms around both halves. Its files say which layers rotate.
        "domynedge" => {
            meta.required("attention.sliding_window")?;
            config.qk_norms = QkNorms::RmsOfBoth;
            let rope_base = config.layers[0].rope_base;
            settings.make_windows(config, 0, true);
            let rotates = meta.flags("attention.rope_pattern", n_layer);
            for (layer, rotates) in config.layers.iter_mut().zip(rotates) {
                layer.rope_base = rope_base;
                if !rotates {
                    unrotated(layer);
                }
            }
        }
        // Talkie: no norm has gains. The normalized embeddings join the output
        // of every block, and a file keeps a factor on each half of a block.
        "talkie" => {
            config.learned_gains = false;
            config.unit_embeddings = true;
            config.embedding_skips = true;
            config.required = &["layer_output_scale"];
            config.norm_after_rotation = true;
            config.qk_norms = QkNorms::RmsOfBoth;
            config.logit_scale = 1.0 / meta.number("logit_scale")?;
        }
        // Huawei's embedded Pangu rotates by plain frequencies.
        "pangu-embedded" => {
            for layer in &mut config.layers {
                layer.rope_factors = false;
            }
        }
        // DeciLM, and the Llamas NVIDIA has cut down the same way: the layers
        // differ. One with heads but no key/value heads has a linear map in
        // the place of attention. Others have no attention, or nothing at all.
        // llama.cpp leaves out a layer without a feed-forward network,
        // whatever else it has.
        "deci" => {
            config.rope = Rope::Pairs;
            meta.per_layer("feed_forward_length", n_layer)?;
            for layer in &mut config.layers {
                layer.bare = layer.n_ff == 0;
                if layer.bare || layer.n_head == 0 {
                    layer.mixer = Mixer::None;
                } else if layer.n_head_kv == 0 {
                    layer.mixer = Mixer::Linear;
                } else {
                    continue;
                }
                layer.n_head = 0;
                layer.n_head_kv = 0;
                unrotated(layer);
            }
        }
        // BitNet normalizes what its output projections read as well.
        "bitnet" => {}
        // Falcon-H1: a Mamba 2 block beside attention in every layer.
        "falcon-h1" => {
            let ssm = meta.ssm(true)?;
            for layer in &mut config.layers {
                layer.beside = Some(Beside::Mamba(ssm));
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
        // PLaMo 2: Mamba blocks of its own kind, and attention in the layers
        // with key/value heads, whose queries and keys have gains per head.
        // Attention rotates, as the models were trained. llama.cpp takes the
        // width of the rotation from the first layer, which has no heads in
        // the released models, and cannot run those.
        "plamo2" => {
            let ssm = meta.plamo_ssm(n_embd)?;
            for layer in &mut config.layers {
                if layer.n_head_kv == 0 {
                    make_mamba(layer, ssm);
                }
            }
        }
        // Metis 16: Mamba 2 blocks and attention without positions, whose
        // passes each count as layers, and experts in a space of their own.
        "metis16" => {
            let ssm = meta.ssm(true)?;
            config.metis = Some(meta.metis()?);
            weigh_experts(config, Gating::SoftmaxChosen, false);
            if let Some(routing) = &mut config.routing {
                routing.scale = 1.0;
                routing.groups = 0;
            }
            for layer in &mut config.layers {
                match layer.n_head_kv {
                    0 => make_mamba(layer, ssm),
                    _ => unrotated(layer),
                }
            }
            let passes = meta.required("metis.pass_count")?;
            if n_layer % passes != 0 || n_layer > MAX_RUNS {
                return Err(Error::format(format!(
                    "{n_layer} layers in {passes} passes"
                )));
            }
            let blocks = n_layer / passes;
            let (first, later) = config.layers.split_at(blocks);
            let repeats = later.chunks(blocks).all(|pass| pass == first);
            let attends = first.iter().any(|layer| layer.mixer == Mixer::Attention);
            if !repeats || !attends {
                return Err(Error::format(
                    "Metis: passes must be alike and have attention blocks",
                ));
            }
            config.passes = Some(Passes::Repeated {
                blocks,
                norm: false,
            });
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
            scale_tokens(config);
            config.logit_softcap = meta.f32("final_logit_softcapping").unwrap_or(0.0);
            settings.make_windows(config, 6, false);
            if n_layer == 62 {
                scale_by_nominal_width(config);
            }
        }
        // EmbeddingGemma 2: the blocks of Gemma 4, which attend both ways.
        // Their inputs of their own are made of the token embeddings alone.
        "gemma-embedding2" => {
            config.causal = false;
            config.activation = Activation::Gelu;
            scale_tokens(config);
            config.value_norm = true;
            config.output_embeds = true;
            config.per_layer_embd = meta.required("embedding_length_per_layer_input")?;
            settings.make_windows(config, 6, false);
            // Queries and keys are normalized, so scores need no scale.
            for layer in &mut config.layers {
                layer.attention_scale = 1.0;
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
            config.activation = named_activation(meta, Activation::GeluExact)?;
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
        // T5: an encoder, and these are the blocks of the decoder. Scores
        // move by what was learned for the distance, and are not scaled.
        // Flan-T5 has gates and the first T5 has none.
        "t5" => {
            let blocks = meta.usize("decoder_block_count").unwrap_or(n_layer);
            if blocks == 0 || blocks > 1 << 16 {
                return Err(Error::format(format!("a decoder of {blocks} blocks")));
            }
            unrotated(&mut config.layers[0]);
            config.layers[0].attention_scale = 1.0;
            config.layers = vec![config.layers[0].clone(); blocks];
            config.n_layer = blocks;
            config.block_prefix = "dec.blk";
            config.attn_out = "attn_o";
            match meta.file.tensor("dec.blk.0.ffn_gate.weight") {
                Some(_) => config.activation = Activation::Gelu,
                None => use_ungated(config, Activation::Relu),
            }
            let buckets = meta.required("attention.relative_buckets_count")?;
            attend_across(meta, config, CrossSource::Prompt { buckets })?;
        }
        // Cohere Transcribe 2: the decoder of a speech recognizer, a Llama with
        // norms of queries and keys that rotates halves. The encoder of sounds
        // is in a file of its own.
        "cohere_asr_v2" => attend_across(meta, config, CrossSource::Media)?,
        // Diffusion models, which fill in a whole answer at once. They are a
        // Qwen2, a Llama, an OLMoE and a Qwen3 with experts that attend both
        // ways.
        "dream" | "llada" | "llada-moe" | "rnd1" => {
            config.causal = false;
            weigh_experts(config, Gating::Softmax, arch == "rnd1");
            if arch == "llada" {
                config.rope = Rope::Pairs;
                config
                    .layers
                    .iter_mut()
                    .for_each(|layer| layer.rope_factors = false);
            }
            let file = meta.file;
            let mask = file.get_usize("tokenizer.ggml.mask_token_id");
            config.diffusion = Some(Diffusion {
                mask: mask
                    .filter(|&mask| mask < config.n_vocab)
                    .map(|mask| mask as u32),
                shifted: file.get_bool("diffusion.shift_logits").unwrap_or(true),
                blocks: matches!(arch.as_str(), "llada" | "llada-moe"),
            });
        }
        // Gemma 3n: four residual streams, and gates that are sparse in the
        // first ten layers. The layers after the twentieth read the keys and
        // values of the last layer of their kind before it.
        "gemma3n" => {
            config.activation = Activation::Gelu;
            scale_tokens(config);
            config.logit_softcap = meta.f32("final_logit_softcapping").unwrap_or(30.0);
            config.value_norm = true;
            config.altup = true;
            config.per_layer_embd = meta
                .usize("embedding_length_per_layer_input")
                .unwrap_or(256);
            if config.per_layer_embd == 0 {
                return Err(Error::format("Gemma 3n: no inputs of its layers"));
            }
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
            // The experts of the 26B model read and put out through norms of
            // their own, and their router scales what it reads.
            let router = |index: usize| format!("blk.{index}.ffn_gate_inp.weight");
            let mut routers = (0..n_layer).map(router);
            if config.routing.is_some() || routers.any(|name| meta.file.tensor(&name).is_some()) {
                return Err(Error::unsupported("Gemma 4 with experts"));
            }
            config.activation = Activation::Gelu;
            scale_tokens(config);
            config.logit_softcap = meta.f32("final_logit_softcapping").unwrap_or(30.0);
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
        // positions of the others only. Its older files give all of YaRN's
        // magnitude on rotated values as their attention factor.
        "olmo2" => {
            config.pre_norms = false;
            if config.rope_attn_factor != 1.0 {
                if let Some(yarn) = &mut config.yarn {
                    // What the rotation multiplies by itself.
                    yarn.attn_factor = 1.0 / (1.0 + 0.1 * (1.0 / rope_scale).ln());
                }
            }
            settings.make_windows(config, 4, false);
            for layer in &mut config.layers {
                if layer.window > 0 {
                    layer.rope_factors = true;
                    layer.stretched = false;
                }
            }
        }
        // EXAONE 4 normalizes as OLMo 2 does. Where it has windowed layers,
        // only those rotate, by the angles of the whole model. They are three
        // of four in its largest one, whose first files do not name the
        // window.
        "exaone4" => {
            config.pre_norms = false;
            let window = match window {
                0 if n_layer == 64 => 4096,
                window => window,
            };
            let windowed = meta.window_pattern(n_layer, 4).contains(&true);
            if window > 0 && windowed {
                for (layer, local) in settings.windows(config, 4) {
                    match local {
                        true => layer.window = window,
                        false => unrotated(layer),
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
        // Hunyuan normalizes queries and keys after they are rotated. The text
        // side of its image models leaves a part of each head as it is.
        "hunyuan-dense" | "hunyuan_vl" => {
            config.norm_after_rotation = true;
            stretch_base(config, meta);
            if arch == "hunyuan_vl" {
                config.rope_sections = meta.rope_sections()?;
            }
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
        // MiniMax-01: lightning attention in seven of eight layers, and
        // experts. The outputs join the normalized inputs, scaled.
        "minimax-01" => {
            weigh_unscaled(config, Gating::Softmax, true);
            let scale = meta.f32("residual_scale");
            let scale = scale.ok_or_else(|| Error::format("MiniMax-01: no residual scale"))?;
            config.norm_residual = Some(scale);
            let recurrent = meta.recurrent_layers(n_layer, 8);
            for (layer, _) in config.layers.iter_mut().zip(recurrent).filter(|(_, r)| *r) {
                let shape = Lightning {
                    heads: layer.n_head,
                    width: layer.head_dim,
                };
                if shape.heads > 1 << 12 || shape.width > 1 << 12 || shape.state_floats() > 1 << 26
                {
                    return Err(Error::format(format!(
                        "lightning attention with {} heads of {}",
                        shape.heads, shape.width
                    )));
                }
                layer.mixer = Mixer::Lightning(shape);
                layer.n_head = 0;
                layer.n_head_kv = 0;
                unrotated(layer);
            }
        }
        // K-EXAONE: experts after the first layers. Only its windowed layers
        // rotate.
        "exaone-moe" => {
            config.required = &["attn_q_norm", "attn_k_norm"];
            sigmoid_by_default(config, meta);
            normalize_if_told(config, meta);
            let base = config.layers[0].rope_base;
            settings.rotate_windows_only(config, 4, base)?;
        }
        // Kolibri, whose newer files call it Bienenelfe: experts in every
        // layer, chosen by their biased scores and weighed by the sigmoid of
        // the plain ones, and norms around both halves. Only the windowed
        // layers rotate.
        "kolibri1" | "bienenelfe1" => {
            config.required = &[
                "attn_q_norm",
                "attn_k_norm",
                "post_attention_norm",
                "post_ffw_norm",
            ];
            sigmoid_by_default(config, meta);
            normalize_if_told(config, meta);
            if let Some(routing) = &mut config.routing {
                routing.by_scores = true;
                routing.groups = 0;
                routing.scale = 1.0;
            }
            let base = config.layers[0].rope_base;
            settings.rotate_windows_only(config, 0, base)?;
        }
        // Maple: experts whose gates and up projections are clamped. Only
        // the windowed layers rotate.
        "maple" => {
            config.required = &["attn_q_norm", "attn_k_norm"];
            weigh_unscaled(config, Gating::Softmax, true);
            let base = settings.window_base(config);
            settings.rotate_windows_only(config, 0, base)?;
            // The file must have the limits.
            meta.floats(&meta.key("swiglu_clamp_exp"), n_layer)?;
            clamp_experts(config, meta, false)?;
        }
        // Maion Coder: every few layers, experts in a latent space. Norms
        // around both halves, and only the windowed layers rotate.
        "maion-coder" => {
            config.required = &[
                "attn_q_norm",
                "attn_k_norm",
                "post_attention_norm",
                "post_ffw_norm",
            ];
            weigh_unscaled(config, Gating::Softmax, true);
            let base = config.layers[0].rope_base;
            settings.rotate_windows_only(config, 0, base)?;
        }
        // Flint: attention sinks, experts after the first layers, and
        // windowed layers. Its files say which layers rotate.
        "flint" => {
            config.required = &["attn_q_norm", "attn_k_norm", "attn_sinks"];
            sigmoid_by_default(config, meta);
            normalize_if_told(config, meta);
            settings.need_windows(config, 0)?;
            let base = config.layers[0].rope_base;
            settings.make_windows(config, 0, true);
            let rotates = meta.flags("attention.rope_pattern", n_layer);
            for (layer, rotates) in config.layers.iter_mut().zip(rotates) {
                layer.rope_base = base;
                layer.rope_factors = true;
                if !rotates {
                    unrotated(layer);
                }
            }
        }
        // Laguna: gates on the attention output through a softplus, heads
        // that differ from layer to layer, and experts after the first
        // layers. In most models three of four layers are windowed, with
        // rotary settings of their own that YaRN does not touch.
        "laguna" => {
            config.required = &["attn_q_norm", "attn_k_norm", "attn_gate"];
            config.softplus_gates = 1.0;
            sigmoid_by_default(config, meta);
            normalize_if_told(config, meta);
            if window > 0 {
                let base = settings.window_base(config);
                let pattern = meta.windows_after_first(n_layer, 4);
                for (layer, local) in config.layers.iter_mut().zip(pattern) {
                    if local {
                        settings.make_local(layer);
                        layer.rope_base = base;
                        layer.stretched = false;
                    }
                }
            }
        }
        // Aion: Qwen 3 with windowed layers. These rotate by a base of their
        // own, and nothing stretches it.
        "aion" => {
            settings.need_windows(config, 0)?;
            for (layer, local) in settings.windows(config, 0) {
                if local {
                    settings.make_local(layer);
                    rotate_plainly(layer);
                }
            }
        }
        // Step 3.5: a gate per head, experts after the first layers, and
        // windowed layers. The others rotate half as much of each head. The
        // networks and the experts may be clamped.
        "step35" => {
            sigmoid_by_default(config, meta);
            normalize_if_told(config, meta);
            settings.need_windows(config, 0)?;
            for (layer, local) in settings.windows(config, 0) {
                match local {
                    true => settings.make_local(layer),
                    false => layer.rope_dims /= 2,
                }
            }
            clamp_experts(config, meta, true)?;
            clamp_networks(config, meta, "swiglu_clamp_shexp", true)?;
        }
        // MiMo V2: values narrower than keys, attention sinks, and windowed
        // layers. llama.cpp weighs its experts by a normalized sigmoid and
        // does not scale them, whatever the file says.
        "mimo2" => {
            weigh_unscaled(config, Gating::Sigmoid, true);
            settings.need_windows(config, 0)?;
            settings.make_windows(config, 0, false);
            let scale = meta.f32("attention.value_scale").unwrap_or(1.0);
            if scale != 0.0 {
                for layer in &mut config.layers {
                    layer.attn_scales[1] = scale;
                }
            }
        }
        // Muse Spark: experts in a latent space, gates on the attention
        // output, and norms in many places, most of them without gains. Each
        // half of a block joins the hidden state with factors per channel.
        // Only the windowed layers rotate.
        "muse-spark" => {
            config.required = &[
                "attn_q_norm",
                "attn_k_norm",
                "attn_gate",
                "attn_resid_alpha",
                "post_ffw_norm",
                "ffn_resid_alpha",
                "ffn_latent_down",
                "ffn_pre_exp_norm",
                "ffn_post_exp_norm",
            ];
            config.rope = Rope::Pairs;
            config.unit_embeddings = true;
            config.unit_heads = true;
            config.unit_post_norm = true;
            config.post_gain_first = true;
            config.post_norm_eps = meta.f32("post_norm_epsilon");
            config.logit_softcap = meta.f32("final_logit_softcapping").unwrap_or(0.0);
            config.logit_scale = 1.0 / meta.f32("logit_scale").unwrap_or(1.0);
            sigmoid_by_default(config, meta);
            normalize_if_told(config, meta);
            settings.rotate_windows_only(config, 0, settings.local_rope_base)?;
            for layer in &mut config.layers {
                layer.rope_scale = 1.0;
            }
        }
        // Ergo: a norm for what each expert puts out, with gains of its own,
        // and factors for each channel of the hidden state where a half of a
        // block joins it. Three of four layers have windows, and only those
        // rotate.
        "ergo" => {
            config.required = &[
                "attn_q_norm",
                "attn_k_norm",
                "post_attention_norm",
                "attn_resid_scale",
                "post_ffw_norm",
                "ffn_resid_scale",
            ];
            config.rope = Rope::Pairs;
            use_ungated(config, Activation::ReluSquared);
            sigmoid_by_default(config, meta);
            normalize_if_told(config, meta);
            settings.rotate_windows_only(config, 4, config.layers[0].rope_base)?;
        }
        // SmallThinker: a router that reads the block's input before
        // attention, and experts with ReLU. In the models with windows every
        // fourth layer sees everything and does not rotate. llama.cpp gives
        // them a window of 4096 whatever the file says, and rotates every
        // layer of a model of four.
        "smallthinker" => {
            config.activation = Activation::Relu;
            if let Some(routing) = &mut config.routing {
                routing.early = true;
                routing.normalize = true;
                routing.scale = 1.0;
            }
            if window > 0 {
                let base = settings.window_base(config);
                let pattern = meta.windows_after_first(n_layer, 4);
                for (index, layer) in config.layers.iter_mut().enumerate() {
                    if pattern[index] {
                        settings.make_local(layer);
                        layer.window = 4096;
                        layer.rope_base = base;
                        layer.rope_scale = rope_scale;
                    }
                    if index % 4 == 0 && n_layer != 4 {
                        unrotated(layer);
                    }
                }
            }
        }
        // Beam: gates and norms around attention, experts after the first
        // layers, and only windowed layers that rotate. The queries of the
        // others grow with the position. What the halves of the blocks put
        // out joins the hidden state like a running average. The `i`th, with
        // the embeddings as the first, takes the `i`th part of its square.
        "beam" => {
            config.required = &[
                "attn_q_norm",
                "attn_k_norm",
                "attn_gate",
                "post_attention_norm",
                "post_ffw_norm",
            ];
            config.logit_softcap = meta.f32("final_logit_softcapping").unwrap_or(0.0);
            sigmoid_by_default(config, meta);
            normalize_if_told(config, meta);
            let base = settings.window_base(config);
            settings.rotate_windows_only(config, 0, base)?;
            let length = meta.usize("attention.temperature_length").unwrap_or(2048);
            if length == 0 {
                return Err(Error::format("Beam: a temperature length of zero"));
            }
            config.temperature = Some(Temperature {
                scale: meta.f32("attention.temperature_scale").unwrap_or(0.1),
                offset: 1.0,
                floor: length as f32,
                power: true,
                unrotated: true,
            });
            let scales = |half: usize| {
                let half = half as f64;
                [
                    ((half - 1.0) / half).sqrt() as f32,
                    (1.0 / half.sqrt()) as f32,
                ]
            };
            for (index, layer) in config.layers.iter_mut().enumerate() {
                layer.attn_scales = scales(2 * index + 2);
                layer.ffn_scales = scales(2 * index + 3);
            }
        }
        // Grok: norms around both halves, scores scaled and capped, and GELU
        // experts. Grok 2 has a network beside them.
        "grok" => {
            config.activation = Activation::Gelu;
            config.post_norms[0] = "attn_output_norm";
            config.required = &["attn_output_norm", "post_ffw_norm"];
            if meta.file.tensor("blk.0.layer_output_norm.weight").is_some() {
                config.post_norms[1] = "layer_output_norm";
                config.required = &["attn_output_norm", "layer_output_norm"];
            }
            // The defaults are those of Grok 1, whose files lack the keys.
            let number = |key: &str, default: f32| meta.f32(key).unwrap_or(default);
            config.embedding_scale = number("embedding_scale", 78.383_67);
            config.logit_scale = 1.0 / number("logit_scale", 0.577_350_26);
            config.logit_softcap = number("final_logit_softcapping", 0.0);
            config.attention_softcap = number("attn_logit_softcapping", 30.0);
            let scale = number("attention.output_scale", 0.088_388_346);
            for layer in &mut config.layers {
                layer.attention_scale = scale;
            }
            if let Some(yarn) = &mut config.yarn {
                yarn.beta_fast = number("rope.scaling.yarn_beta_fast", 8.0);
            }
            weigh_unscaled(config, Gating::Softmax, true);
            if let Some(routing) = &mut config.routing {
                routing.shared_scale = std::f32::consts::FRAC_1_SQRT_2;
            }
        }
        // GroveMoE: a Qwen3 with experts, and chunk experts that groups of
        // them share.
        "grovemoe" => {
            config.required = &["attn_q_norm", "attn_k_norm"];
            weigh_unscaled(config, Gating::Softmax, true);
            let size = meta.required("experts_per_group")?;
            let scale = meta
                .f32("expert_group_scale")
                .ok_or_else(|| Error::format("GroveMoE: missing expert group scale"))?;
            if let Some(routing) = &mut config.routing {
                routing.by_scores = true;
                routing.chunks = Some(Chunks { size, scale });
            }
        }
        // DBRX: a LayerNorm before each half, clamped queries, keys and
        // values, and experts.
        "dbrx" => {
            use_layer_norm(config, meta);
            config.ffn_norm = "attn_output_norm";
            config.clamp_qkv = meta.f32("attention.clamp_kqv").unwrap_or(0.0);
            weigh_unscaled(config, Gating::Softmax, true);
        }
        // Arctic: a network as wide as the hidden state, and experts beside
        // it that read the block's input, behind a norm of their own.
        "arctic" => {
            config.rope = Rope::Pairs;
            config.experts_beside = true;
            weigh_unscaled(config, Gating::Softmax, true);
            for layer in &mut config.layers {
                layer.n_ff = n_embd;
            }
        }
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
        // Cohere 2 with experts after the first layers, averaged with a
        // network that every token goes through. Its windowed layers rotate,
        // and so do those first layers. The file names the kind of norm by
        // its epsilon.
        "cohere2moe" => {
            config.rope = Rope::Pairs;
            let rms = meta.f32("attention.layer_norm_rms_epsilon").unwrap_or(0.0);
            if rms == 0.0 {
                use_layer_norm(config, meta);
            }
            config.parallel = true;
            if let Some(scale) = meta.f32("logit_scale").filter(|&scale| scale != 0.0) {
                config.logit_scale = 1.0 / scale;
            }
            sigmoid_by_default(config, meta);
            normalize_if_told(config, meta);
            if let Some(routing) = &mut config.routing {
                routing.shared_scale = 0.5;
            }
            settings.need_windows(config, 4)?;
            let base = config.layers[0].rope_base;
            let lead = meta.usize("leading_dense_block_count").unwrap_or(0);
            let pattern = meta.windows_after_first(n_layer, 4);
            for (index, layer) in config.layers.iter_mut().enumerate() {
                if pattern[index] {
                    settings.make_local(layer);
                    layer.rope_base = base;
                    layer.rope_scale = rope_scale;
                    layer.rope_factors = true;
                } else if index >= lead {
                    unrotated(layer);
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
        // GPT-NeoX's model of 20 billion parameters has the approximation of
        // GELU. Those made after it, like Pythia, have the exact one. Newer
        // files name it.
        "gptneox" => {
            use_layer_norm(config, meta);
            let other = match (n_layer, config.layers[0].n_ff) {
                (44, 24576) => Activation::Gelu,
                _ => Activation::GeluExact,
            };
            use_ungated(config, named_activation(meta, other)?);
            config.parallel = meta.bool("use_parallel_residual").unwrap_or(true);
        }
        // GPT-J: attention and an ungated GELU network side by side behind
        // one LayerNorm, the first dimensions of each head rotated in pairs.
        // Its attention has no biases, its network and output matrix have.
        // Files leave out the network's width, which its tensors give.
        "gptj" => {
            config.rope = Rope::Pairs;
            use_layer_norm(config, meta);
            use_ungated(config, Activation::Gelu);
            config.parallel = true;
        }
        // Falcon: side by side, behind one norm or two.
        // Falcon's GELU is the exact one too.
        "falcon" => {
            use_layer_norm(config, meta);
            use_ungated(config, Activation::GeluExact);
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
        // The text side of Pocket TTS.
        // Phonon is built on it and was trained with the exact GELU. Only the
        // name of its files tells the two apart.
        "pockettts" => {
            config.rope = Rope::Pairs;
            use_layer_norm(config, meta);
            let phonon = config.name.to_ascii_lowercase().contains("phonon");
            use_ungated(
                config,
                match phonon {
                    true => Activation::GeluExact,
                    false => Activation::Gelu,
                },
            );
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
            // Version 1.5 reads images and sounds as tokens that it never
            // writes. Its output matrix ends before them.
            config.scored = Scored::First;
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
                config.windows_look_back = true;
                for (layer, local) in settings.windows(config, 0) {
                    if local && layer.mixer == Mixer::Attention {
                        settings.make_local(layer);
                    }
                }
            } else if config
                .decision
                .is_some_and(|own| own.family == DecisionFamily::Lfm2D1Omni)
            {
                config.centered_conv = true;
                if config.conv_kernel % 2 == 0 {
                    return Err(Error::unsupported(
                        "centered convolutions of an even length",
                    ));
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
        // Quark: blocks whose attention has a window run a short convolution
        // beside it, and rotate plainly. The others see everything, at
        // stretched positions. Each half of a block takes a smaller share of
        // the hidden state than the one before, and the values of the first
        // block join those of all others.
        "quark" => {
            config.required = &[
                "attn_q_norm",
                "attn_k_norm",
                "post_attention_norm",
                "post_ffw_norm",
            ];
            config.embedding_norm = true;
            config.first_values = true;
            config.activation = Activation::ReluSquared;
            config.conv_kernel = meta.required("shortconv.l_cache")?;
            settings.need_windows(config, 4)?;
            if meta.f32("rope.freq_base_swa").is_none() {
                return Err(Error::format("quark: missing rope.freq_base_swa"));
            }
            for (layer, local) in settings.windows(config, 4) {
                if local {
                    settings.make_local(layer);
                    rotate_plainly(layer);
                    layer.beside = Some(Beside::ShortConv);
                }
            }
            // Every block takes parts of the first one's values.
            let width = config.layers.first().map_or(0, |layer| layer.head_dim);
            if config.layers.iter().any(|layer| layer.head_dim != width) {
                return Err(Error::format("quark: heads of different widths"));
            }
            // The embedding counts as the first of the `parts` of a sum.
            let share = |parts: usize| {
                let parts = parts as f32;
                [((parts - 1.0) / parts).sqrt(), 1.0 / parts.sqrt()]
            };
            for (index, layer) in config.layers.iter_mut().enumerate() {
                layer.attn_scales = share(2 * index + 2);
                layer.ffn_scales = share(2 * index + 3);
            }
        }
        // Every RWKV block mixes time with a recurrent state and normalizes
        // with layer norms.
        //
        // RWKV's distillations of Qwen 2 have its norms and networks, and may
        // share keys and values between heads.
        "rwkv6" | "rwkv7" | "rwkv6qwen2" | "arwkv7" => {
            let head_size = settings.rwkv_head_size;
            if head_size == 0 || n_embd % head_size != 0 || head_size > 1024 {
                return Err(Error::format(format!(
                    "RWKV heads of {head_size} do not fit a width of {n_embd}"
                )));
            }
            let heads = n_embd / head_size;
            let kv_heads = match (arch.as_str(), config.layers[0].n_head_kv) {
                ("rwkv6qwen2", shared) if shared > 0 => shared,
                _ => heads,
            };
            if heads % kv_heads != 0 {
                return Err(Error::format(format!(
                    "{heads} heads cannot share {kv_heads} key/value heads"
                )));
            }
            let qwen = matches!(arch.as_str(), "rwkv6qwen2" | "arwkv7");
            config.rwkv = Some(Rwkv {
                head_size,
                rescale_every: match qwen {
                    true => 0,
                    false => meta.usize("rescale_every_n_layers").unwrap_or(0),
                },
                qwen,
                kv_heads,
            });
            if !qwen {
                use_layer_norm(config, meta);
                config.ffn_norm = "attn_norm_2";
            }
            let mixer = match arch.starts_with("rwkv6") {
                true => Mixer::Rwkv6,
                false => Mixer::Rwkv7,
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
        // DeepSeek OCR's text side: DeepSeek V2 with ordinary attention. Its
        // files describe the latent attention it does not have.
        "deepseek2-ocr" => {
            for layer in &mut config.layers {
                rotate_plainly(layer);
                layer.rope_dims = layer.head_dim;
                layer.n_head_kv = layer.n_head;
            }
        }
        // DeepSeek V2 and V3, and the models converted to their shape:
        // latent attention, rotated in pairs, and experts.
        "deepseek2" | "mistral4" => {
            deepseek_attention(config, meta, rope_scale)?;
            // Files without a gating function weigh experts by a softmax,
            // except GLM 4.7 Lite, which llama.cpp knows by its shape.
            let unnamed = matches!(meta.usize("expert_gating_func"), None | Some(0));
            if unnamed && matches!(n_layer, 47 | 48) && config.n_vocab == 154880 {
                if let Some(routing) = &mut config.routing {
                    routing.gating = Gating::Sigmoid;
                }
            }
        }
        // DeepSeek V3's blocks between hyper-connections (mHC). The map's
        // outputs are clamped before they become mixing weights, as its own
        // code does it.
        "xing4_0" => {
            deepseek_attention(config, meta, rope_scale)?;
            let eps = meta.hyper_eps()?;
            config.hyper = Some(Hyper {
                mixing: meta.sinkhorn(eps, 30.0, true)?,
                ..meta.hyper()?
            });
        }
        // Hy 4: latent attention with sinks, and a gate on what it puts out,
        // between hyper-connections whose streams do not mix.
        "hy_v4" => {
            config.rope = Rope::Pairs;
            use_latent_attention(config, meta)?;
            sigmoid_by_default(config, meta);
            clamp_experts(config, meta, false)?;
            config.hyper = Some(independent_streams(meta)?);
            if meta.usize("attention.indexer.top_k").unwrap_or(0) > 0 {
                let own = meta.marks("attention.indexer.types", n_layer);
                let indexer = Indexer {
                    rotates_end: true,
                    ..meta.indexer(config.rope, Some(config.norm_eps))?
                };
                config.index_layers(indexer, 1, &own)?;
            }
        }
        // Hy 4 Flash: some layers look back over a window, with bases and
        // heads of their own, and the others choose blocks of positions.
        // Norms are around both halves, and experts work in a smaller space.
        // A file of the model that reads images has M-RoPE's sections, which
        // take turns pair by pair, as Qwen3-VL's do. One for text alone has
        // none.
        "hy_v4_flash" => {
            config.rope = Rope::Pairs;
            config.rope_sections = meta.rope_sections()?;
            config.rope_interleaved = config.rope_sections.is_some();
            use_latent_attention(config, meta)?;
            sigmoid_by_default(config, meta);
            clamp_experts(config, meta, false)?;
            config.hyper = Some(independent_streams(meta)?);
            config.read_engram(meta, true)?;
            // Its code hashes an image's places as the image's placeholder
            // token in the n-grams after it.
            if let Some(engram) = &mut config.engram {
                engram.media_token = meta.token_named("<｜hy_image▁pad:opensource｜>");
            }
            for (layer, local) in settings.windows(config, 0) {
                if local && window == 0 {
                    return Err(Error::format("missing attention window"));
                }
                if local {
                    layer.window = window;
                    layer.rope_base = settings.local_rope_base;
                }
            }
            if meta.usize("attention.indexer.top_k").unwrap_or(0) > 0 {
                config.index_blocks(meta)?;
            }
        }
        // DeepSeek V4: attention over a window and over rows that stand for
        // blocks of positions, between hyper-connections. The first layers
        // choose their experts by the token.
        "deepseek4" => {
            config.compress_layers(meta, window, rope_scale, true)?;
            config.hash_layers = meta.usize("hash_layer_count").unwrap_or(0);
            config.hyper = Some(Hyper {
                merge: Merge::Learned,
                ..compressed_streams(config, meta)?
            });
        }
        // DeepSeek V4.1: layers share rows and choices of them, and halves
        // read the streams with the weights of the half before. Some layers
        // look n-grams up in a table.
        "deepseek41" => {
            config.compress_layers(meta, window, rope_scale, false)?;
            config.hyper = Some(Hyper {
                merge: Merge::Last,
                lagged: true,
                ..compressed_streams(config, meta)?
            });
            config.read_engram(meta, false)?;
            if let Some(routing) = &mut config.routing {
                routing.normalize &= routing.used > 1;
                routing.sum_eps = 1e-20;
            }
        }
        // DeepSeek V3.2 and GLM 5: DeepSeek V3 with sparse attention. The
        // layers of GLM 5.2 share indexers in a pattern that its files may
        // leave out, and those with a shorter context do not.
        "deepseek32" | "glm-dsa" => {
            deepseek_attention(config, meta, rope_scale)?;
            normalize_if_told(config, meta);
            let glm = arch == "glm-dsa";
            if glm {
                sigmoid_by_default(config, meta);
            }
            let rope = if glm { Rope::Pairs } else { Rope::Halves };
            let listed = meta.usize_array("attention.indexer.types");
            let mut own = meta.flags("attention.indexer.types", n_layer);
            let sharing = glm && listed.is_none() && config.n_ctx_train >= 1 << 20;
            for (layer, own) in own.iter_mut().enumerate() {
                *own = match sharing {
                    true => layer < 2 || (layer - 2) % 4 == 0,
                    false => !glm || *own,
                };
            }
            let indexer = meta.indexer(rope, Some(1e-6))?;
            config.index_layers(indexer, 1, &own)?;
        }
        // dots.note: sparse attention in the layers that attend to all of
        // the context. The others look back over a window, with latents and
        // heads of their own sizes. Every head has a gate, and the keys that
        // heads share a norm.
        "dots3note" => {
            config.rope = Rope::Pairs;
            normalize_if_told(config, meta);
            config.indexer = Some(meta.indexer(Rope::Halves, Some(1e-6))?);
            let full = meta.mla(config.layers[0].rope_dims)?;
            let local = latent(
                meta.required("attention.kv_lora_rank_swa")?,
                meta.required("attention.key_length_mla_swa")?,
                meta.required("attention.value_length_mla_swa")?,
                full.shared_dims,
            )?;
            if window == 0 {
                return Err(Error::format("dots.note: missing attention window"));
            }
            for (layer, windowed) in settings.windows(config, 0) {
                if windowed {
                    settings.make_local(layer);
                    layer.rope_scale = rope_scale;
                    layer.rope_dims = full.shared_dims;
                    make_latent(layer, local);
                } else {
                    make_latent(layer, full);
                }
            }
            for layer in 0..n_layer {
                if config.layers[layer].window == 0 {
                    config.add_index(layer, 1);
                }
            }
        }
        // Mistral Large 4: sparse latent attention. Some layers do not
        // rotate, and then their heads take all of their keys from the
        // latent. Some read the latents of earlier layers, and some the
        // choice of an earlier indexer. Queries grow with the position, by
        // factors of each head's own.
        "mistral-large4" => {
            config.rope = Rope::Pairs;
            normalize_if_told(config, meta);
            config.logit_softcap = meta.f32("final_logit_softcapping").unwrap_or(0.0);
            let log_mul = meta.f32("rope.scaling.yarn_log_multiplier").unwrap_or(0.0);
            if let Some(yarn) = &mut config.yarn {
                yarn.attn_factor = meta.yarn_magnitude(1.0 / rope_scale, 1.0, log_mul);
            }
            let eps = meta.f32("attention.layer_norm_epsilon").unwrap_or(1e-6);
            let types = meta.flags("attention.indexer.types", n_layer);
            let indexer = meta.indexer(Rope::Pairs, Some(eps))?;
            config.index_layers(indexer, 1, &types)?;
            let rotated = meta.mla(config.layers[0].rope_dims)?;
            let still = latent(rotated.kv_rank, rotated.key_dims(), rotated.value_dims, 0)?;
            let rotates = meta.flags("attention.rope_pattern", n_layer);
            let sources = match meta.usize_array("attention.kv_source_map") {
                Some(sources) if sources.len() >= n_layer => sources,
                Some(_) => return Err(Error::format("too few sources of keys and values")),
                None => (0..n_layer).collect(),
            };
            for (index, layer) in config.layers.iter_mut().enumerate() {
                if rotates[index] {
                    make_latent(layer, rotated);
                } else {
                    make_latent(layer, still);
                    unrotated(layer);
                }
                layer.kv_source = Some(sources[index]).filter(|&source| source != index);
            }
        }
        // MiniMax M3: OpenAI's clamped SwiGLU, and attention that sees the
        // best blocks of positions. Each key/value head has an indexer head
        // of its own, in all layers with experts unless the file lists them.
        "minimax-m3" => {
            config.activation = Activation::SwigluOai;
            normalize_if_told(config, meta);
            config.indexer = Some(Indexer {
                block: meta.required("attention.indexer.block_size")?,
                local: meta.usize("attention.indexer.local_blocks").unwrap_or(0),
                per_head: true,
                weighted: false,
                ..meta.indexer(Rope::Halves, None)?
            });
            let listed = meta.usize_array("attention.indexer.types").is_some();
            let types = meta.flags("attention.indexer.types", n_layer);
            let dense = meta.usize("leading_dense_block_count").unwrap_or(0);
            for (layer, own) in types.into_iter().enumerate() {
                if own && (listed || layer >= dense) {
                    config.add_index(layer, 1);
                }
            }
        }
        // Inkling 2 and Inkling 2 Mini. Positions come from a learned bias
        // on distances, not rotation. The experts are weighed by sigmoids
        // and normalized, which llama.cpp hard-codes for these models rather
        // than reading it from the file.
        "inkling2" | "inkling2_loop" => {
            let inkling = meta.inkling(config.n_vocab, n_layer, arch == "inkling2_loop")?;
            config.activation = meta.situ()?;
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
        // Draft models: a block of a Llama, blocks of a Qwen3, and blocks of a
        // Gemma 4.
        "eagle3" => {
            config.rope = Rope::Pairs;
            Draft::eagle(config, settings)?;
        }
        "dflash" => Draft::block(config, settings)?,
        "gemma4-assistant" => Draft::assistant(config, settings)?,
        _ => unreachable!("architecture was checked by the caller"),
    }
    Ok(())
}
