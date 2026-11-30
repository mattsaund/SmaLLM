//! Tests of reading configurations.

use super::*;
use crate::gguf::testing::Builder;

fn base(arch: &str) -> Builder {
    with_kv_heads(arch, 4)
}

fn with_kv_heads(arch: &str, kv_heads: u32) -> Builder {
    let mut builder = Builder::new();
    builder
        .string("general.architecture", arch)
        .u32(&format!("{arch}.context_length"), 2048)
        .u32(&format!("{arch}.embedding_length"), 64)
        .u32(&format!("{arch}.block_count"), 12)
        .u32(&format!("{arch}.attention.head_count"), 8)
        .u32(&format!("{arch}.attention.head_count_kv"), kv_heads);
    builder
}

fn config(builder: &Builder) -> Result<Config> {
    Config::from_gguf(&Gguf::from_bytes(builder.build()).unwrap(), 100)
}

#[test]
fn llama_defaults() {
    let c = config(&base("llama")).unwrap();
    let layer = &c.layers[0];
    assert_eq!(
        (
            c.n_embd,
            c.n_layer,
            layer.n_head,
            layer.n_head_kv,
            layer.head_dim
        ),
        (64, 12, 8, 4, 8)
    );
    assert_eq!((layer.q_dim(), layer.kv_dim()), (64, 32));
    assert_eq!(c.rope, Rope::Pairs);
    assert_eq!(c.activation, Activation::Silu);
    assert_eq!(layer.rope_base, 10000.0);
    assert!((layer.attention_scale - 1.0 / 8f32.sqrt()).abs() < 1e-7);
    assert!(
        c.layers
            .iter()
            .all(|layer| layer.window == 0 && layer.owns_kv())
    );
    assert_eq!(c.mixers(), (12, 0));
}

#[test]
fn qwen_rotates_halves() {
    assert_eq!(config(&base("qwen2")).unwrap().rope, Rope::Halves);
    assert_eq!(config(&base("qwen3")).unwrap().rope, Rope::Halves);
}

#[test]
fn gemma3_switches() {
    let mut builder = base("gemma3");
    builder
        .u32("gemma3.attention.sliding_window", 512)
        .f32("gemma3.rope.freq_base", 1e6);
    let c = config(&builder).unwrap();
    assert_eq!(c.activation, Activation::Gelu);
    assert_eq!(c.embedding_scale, 8.0);
    // Every sixth layer sees the whole context, with the global base.
    for (index, layer) in c.layers.iter().enumerate() {
        let local = index % 6 != 5;
        assert_eq!(layer.window, if local { 512 } else { 0 });
        assert_eq!(layer.rope_base, if local { 10000.0 } else { 1e6 });
    }
}

#[test]
fn the_largest_gemmas_scale_every_layer_alike() {
    for (arch, n_layer) in [("gemma3", 62), ("gemma2", 46)] {
        let mut builder = Builder::new();
        builder
            .string("general.architecture", arch)
            .u32(&format!("{arch}.context_length"), 2048)
            .u32(&format!("{arch}.embedding_length"), 96)
            .u32(&format!("{arch}.block_count"), n_layer)
            .u32(&format!("{arch}.attention.head_count"), 4)
            .u32(&format!("{arch}.attention.head_count_kv"), 2)
            .u32(&format!("{arch}.attention.key_length"), 32)
            .u32(&format!("{arch}.attention.sliding_window"), 64);
        let c = config(&builder).unwrap();
        // The nominal head width is 96 / 4 = 24, not the stored 32.
        let scale = 1.0 / 24f32.sqrt();
        assert!(
            c.layers.iter().all(|layer| layer.attention_scale == scale),
            "{arch}"
        );
        assert!(c.layers.iter().any(|layer| layer.window > 0), "{arch}");
    }
}

#[test]
fn lfm_models_mix_convolution_and_attention() {
    let mut builder = Builder::new();
    builder
        .string("general.architecture", "lfm2")
        .u32("lfm2.context_length", 2048)
        .u32("lfm2.embedding_length", 64)
        .u32("lfm2.block_count", 4)
        .u32("lfm2.attention.head_count", 8)
        .i32s("lfm2.attention.head_count_kv", &[0, 0, 4, 0])
        .u32("lfm2.shortconv.l_cache", 3);
    let c = config(&builder).unwrap();
    let mixers: Vec<Mixer> = c.layers.iter().map(|layer| layer.mixer).collect();
    use Mixer::*;
    assert_eq!(mixers, [ShortConv, ShortConv, Attention, ShortConv]);
    assert_eq!((c.conv_kernel, c.mixers()), (3, (1, 3)));
}

/// A Mamba model's metadata, with the shape of its blocks: `[inner,
/// state, time step rank or heads, groups]`, and `heads` of attention.
fn mamba(arch: &str, shape: [u32; 4], heads: u32) -> Builder {
    let key = |suffix: &str| format!("{arch}.{suffix}");
    let mut builder = Builder::new();
    builder
        .string("general.architecture", arch)
        .u32(&key("context_length"), 2048)
        .u32(&key("embedding_length"), 64)
        .u32(&key("block_count"), 3)
        .u32(&key("attention.head_count"), heads)
        .u32(&key("ssm.conv_kernel"), 4)
        .u32(&key("ssm.inner_size"), shape[0])
        .u32(&key("ssm.state_size"), shape[1])
        .u32(&key("ssm.time_step_rank"), shape[2])
        .u32(&key("ssm.group_count"), shape[3]);
    builder
}

#[test]
fn mamba_blocks_have_their_shape() {
    let c = config(&mamba("mamba2", [128, 16, 8, 2], 0)).unwrap();
    let ssm = Ssm {
        mamba2: true,
        inner: 128,
        state: 16,
        conv_kernel: 4,
        dt_rank: 8,
        groups: 2,
        dt_b_c_norm: false,
    };
    assert!(
        c.layers
            .iter()
            .all(|layer| layer.mixer == Mixer::Mamba(ssm))
    );
    // B and C of each group go through the convolution with the signal.
    assert_eq!(
        (ssm.heads(), ssm.conv_channels(), ssm.state_floats()),
        (8, 192, 3 * 192 + 128 * 16)
    );
    // Mamba 1 makes every channel a head, and ignores groups.
    let mut builder = mamba("mamba", [128, 16, 4, 3], 0);
    builder.bool("mamba.ssm.dt_b_c_rms", true);
    let Mixer::Mamba(ssm) = config(&builder).unwrap().layers[0].mixer else {
        panic!("a Mamba block");
    };
    assert_eq!((ssm.heads(), ssm.groups, ssm.dt_b_c_norm), (128, 1, true));
    assert_eq!(ssm.state_floats(), 3 * 128 + 128 * 16);

    // Heads must split the channels, and groups the heads.
    for shape in [
        [128, 16, 7, 1],
        [128, 16, 8, 3],
        [128, 0, 8, 1],
        [1 << 20, 16, 8, 1],
    ] {
        assert!(config(&mamba("mamba2", shape, 0)).is_err(), "{shape:?}");
    }
}

#[test]
fn granite_hybrids_mix_mamba_and_attention() {
    let mut builder = mamba("granitehybrid", [128, 16, 8, 1], 8);
    builder
        .i32s("granitehybrid.attention.head_count_kv", &[0, 4, 0])
        .bool("granitehybrid.rope.scaling.finetuned", false)
        .f32("granitehybrid.residual_scale", 0.25);
    let c = config(&builder).unwrap();
    assert!(matches!(c.layers[0].mixer, Mixer::Mamba(ssm) if ssm.mamba2));
    assert!(matches!(c.layers[2].mixer, Mixer::Mamba(_)));
    // The attention block does not rotate, as the file asks.
    let attention = &c.layers[1];
    assert_eq!(attention.mixer, Mixer::Attention);
    assert_eq!((attention.n_head_kv, attention.rope_dims), (4, 0));
    assert_eq!((c.rope, c.residual_scale), (Rope::Pairs, 0.25));
}

#[test]
fn rwkv_heads_come_from_the_head_size() {
    let rwkv = |head_size: u32| {
        let mut builder = Builder::new();
        builder
            .string("general.architecture", "rwkv7")
            .u32("rwkv7.context_length", 1 << 20)
            .u32("rwkv7.embedding_length", 64)
            .u32("rwkv7.block_count", 3)
            .u32("rwkv7.attention.head_count", 0)
            .u32("rwkv7.wkv.head_size", head_size)
            .f32("rwkv7.attention.layer_norm_epsilon", 1e-4);
        config(&builder)
    };
    let c = rwkv(16).unwrap();
    assert_eq!(c.rwkv.map(|rwkv| rwkv.head_size), Some(16));
    assert!(c.layers.iter().all(|layer| layer.mixer == Mixer::Rwkv7));
    assert_eq!((c.max_q_dim(), c.max_kv_dim(), c.mixers()), (0, 0, (0, 0)));
    assert_eq!(c.norm_eps, 1e-4);
    assert!(c.attention().is_none());
    // Heads must divide the width.
    assert!(rwkv(24).is_err());
}

#[test]
fn gemma4_layers_differ_by_kind_and_share_caches() {
    let mut builder = Builder::new();
    builder
        .string("general.architecture", "gemma4")
        .u32("gemma4.context_length", 2048)
        .u32("gemma4.embedding_length", 64)
        .u32("gemma4.block_count", 6)
        .u32("gemma4.attention.head_count", 4)
        .u32("gemma4.attention.head_count_kv", 1)
        .u32("gemma4.attention.key_length", 32)
        .u32("gemma4.attention.key_length_swa", 16)
        .u32("gemma4.attention.sliding_window", 8)
        .u32("gemma4.attention.shared_kv_layers", 2)
        .bools(
            "gemma4.attention.sliding_window_pattern",
            &[true, false, true, false, true, false],
        )
        .i32s("gemma4.feed_forward_length", &[32, 32, 32, 64, 64, 64]);
    let c = config(&builder).unwrap();
    let heads: Vec<usize> = c.layers.iter().map(|layer| layer.head_dim).collect();
    assert_eq!(heads, [16, 32, 16, 32, 16, 32]);
    let sources: Vec<Option<usize>> = c.layers.iter().map(|layer| layer.kv_source).collect();
    // Layers 4 and 5 read layers 2 and 3, the last of their kinds.
    assert_eq!(sources, [None, None, None, None, Some(2), Some(3)]);
    assert_eq!(c.layers[5].n_ff, 64);
    assert!(c.value_norm && c.layers.iter().all(|layer| layer.attention_scale == 1.0));
}

#[test]
fn unsupported_models_are_named() {
    let error = config(&base("bloom")).unwrap_err().to_string();
    assert!(
        error.contains("bloom") && error.contains("qwen2"),
        "{error}"
    );

    let mut builder = base("llama");
    builder.u32("llama.expert_count", 8);
    assert!(config(&builder).is_err(), "experts need a used count");
    builder.u32("llama.expert_used_count", 9);
    assert!(config(&builder).is_err(), "more used than there are");

    let mut builder = base("llama");
    builder.string("llama.rope.scaling.type", "dynamic");
    assert!(config(&builder).is_err());
}

#[test]
fn inconsistent_shapes_are_rejected() {
    let mut builder = Builder::new();
    builder
        .string("general.architecture", "llama")
        .u32("llama.context_length", 8);
    assert!(config(&builder).is_err());

    assert!(config(&with_kv_heads("llama", 3)).is_err());

    let mut builder = base("llama");
    builder.u32("llama.attention.key_length", 7);
    assert!(config(&builder).is_err());

    let mut builder = base("llama");
    builder.u32("llama.rope.dimension_count", 12);
    assert!(config(&builder).is_err());
}

#[test]
fn linear_position_scaling_is_applied() {
    let mut builder = base("llama");
    builder.f32("llama.rope.scaling.factor", 4.0);
    assert_eq!(config(&builder).unwrap().layers[0].rope_scale, 0.25);
    assert_eq!(config(&builder).unwrap().yarn, None);
}

/// DeepSeek V2 Lite's metadata. `newer` states the widths as files with
/// a split up-projection do, and `yarn` adds the model's YaRN.
fn deepseek2_lite(newer: bool, yarn: bool) -> Builder {
    let mut builder = Builder::new();
    builder
        .string("general.architecture", "deepseek2")
        .u32("deepseek2.context_length", 163840)
        .u32("deepseek2.embedding_length", 2048)
        .u32("deepseek2.block_count", 27)
        .u32("deepseek2.feed_forward_length", 10944)
        .u32("deepseek2.attention.head_count", 16)
        .u32("deepseek2.attention.kv_lora_rank", 512)
        .u32("deepseek2.rope.dimension_count", 64)
        .u32("deepseek2.expert_count", 64)
        .u32("deepseek2.expert_used_count", 6);
    if newer {
        builder
            .u32("deepseek2.attention.head_count_kv", 1)
            .u32("deepseek2.attention.key_length", 576)
            .u32("deepseek2.attention.value_length", 512)
            .u32("deepseek2.attention.key_length_mla", 192)
            .u32("deepseek2.attention.value_length_mla", 192);
    } else {
        builder
            .u32("deepseek2.attention.head_count_kv", 16)
            .u32("deepseek2.attention.key_length", 192)
            .u32("deepseek2.attention.value_length", 128);
    }
    if yarn {
        builder
            .string("deepseek2.rope.scaling.type", "yarn")
            .f32("deepseek2.rope.scaling.factor", 40.0)
            .u32("deepseek2.rope.scaling.original_context_length", 4096)
            .f32("deepseek2.rope.scaling.yarn_log_multiplier", 0.0707);
    }
    builder
}

#[test]
fn deepseek2_attends_through_a_latent() {
    let c = config(&deepseek2_lite(false, true)).unwrap();
    let mla = c.mla.unwrap();
    assert_eq!(
        (mla.kv_rank, mla.nope_dims, mla.value_dims),
        (512, 128, 128)
    );
    let layer = &c.layers[0];
    assert_eq!(
        (layer.n_head, layer.n_head_kv, layer.head_dim),
        (16, 1, 576)
    );
    assert_eq!((layer.rope_dims, c.rope), (64, Rope::Pairs));
    // llama.cpp's numbers for this model: YaRN's magnitude on rotated
    // values is canceled, and the scores take mscale twice.
    let stretch = 40f64.ln();
    let mscale = 1.0 + 0.1 * 0.707 * stretch;
    let expected = mscale * mscale / 192f64.sqrt();
    assert!((layer.attention_scale as f64 - expected).abs() < 1e-6);
    let rotary = c.yarn.unwrap().attn_factor as f64;
    assert!((rotary * (1.0 + 0.1 * stretch) - 1.0).abs() < 1e-6);
    // Experts are weighed by a softmax and not normalized by default.
    let routing = c.routing.unwrap();
    assert_eq!(
        (routing.gating, routing.normalize, routing.groups),
        (Gating::Softmax, false, 0)
    );
}

#[test]
fn newer_deepseek2_files_give_the_cache_widths() {
    // The split up-projection's files, V3's routing and no YaRN.
    let groups = |count: u32, used: u32| {
        let mut builder = deepseek2_lite(true, false);
        builder
            .u32("deepseek2.expert_gating_func", 2)
            .bool("deepseek2.expert_weights_norm", true)
            .u32("deepseek2.expert_group_count", count)
            .u32("deepseek2.expert_group_used_count", used);
        config(&builder)
    };
    let c = groups(8, 3).unwrap();
    let mla = c.mla.unwrap();
    assert_eq!(
        (mla.kv_rank, mla.nope_dims, mla.value_dims),
        (512, 128, 192)
    );
    assert_eq!(c.layers[0].head_dim, 576);
    assert!((c.layers[0].attention_scale - 1.0 / 192f32.sqrt()).abs() < 1e-7);
    let routing = c.routing.unwrap();
    assert_eq!((routing.gating, routing.normalize), (Gating::Sigmoid, true));
    assert_eq!((routing.groups, routing.groups_used), (8, 3));

    // Groups must divide the experts and hold enough of them.
    assert!(groups(5, 3).is_err());
    assert!(groups(8, 0).is_err());
    assert!(groups(32, 1).is_err(), "two experts cannot give six");
    assert!(groups(32, 3).is_ok());
}

#[test]
fn prediction_blocks_are_not_layers() {
    let with = |blocks: u32| {
        let mut builder = deepseek2_lite(false, true);
        builder.u32("deepseek2.nextn_predict_layers", blocks);
        config(&builder)
    };
    assert_eq!(with(1).unwrap().n_layer, 26);
    assert!(with(27).is_err());
}

#[test]
fn deepseek_moe_neither_normalizes_nor_uses_a_sigmoid() {
    let mut builder = base("deepseek");
    builder
        .u32("deepseek.expert_count", 8)
        .u32("deepseek.expert_used_count", 2)
        .u32("deepseek.expert_gating_func", 2)
        .bool("deepseek.expert_weights_norm", true);
    let c = config(&builder).unwrap();
    let routing = c.routing.unwrap();
    assert_eq!(
        (routing.gating, routing.normalize),
        (Gating::Softmax, false)
    );
    assert_eq!((c.rope, c.mla), (Rope::Pairs, None));
}

#[test]
fn yarn_settings_are_read() {
    let mut builder = base("llama");
    builder
        .string("llama.rope.scaling.type", "yarn")
        .f32("llama.rope.scaling.factor", 4.0)
        .f32("llama.rope.scaling.yarn_beta_fast", 16.0);
    let c = config(&builder).unwrap();
    assert_eq!(c.layers[0].rope_scale, 0.25);
    let yarn = c.yarn.unwrap();
    assert_eq!(yarn.original_context, c.n_ctx_train);
    assert_eq!((yarn.beta_fast, yarn.beta_slow), (16.0, 1.0));
    builder.u32("llama.rope.scaling.original_context_length", 64);
    assert_eq!(config(&builder).unwrap().yarn.unwrap().original_context, 64);
}

#[test]
fn every_architecture_has_rules() {
    // Every name reaches an arm, which may then ask for more metadata.
    for arch in ARCHITECTURES {
        let message = match config(&base(arch)) {
            Ok(c) => {
                assert_eq!(c.arch, arch);
                continue;
            }
            Err(error) => error.to_string(),
        };
        assert!(!message.contains("(supported: "), "{arch}: {message}");
    }
}

#[test]
fn windowed_layers_differ_from_the_others() {
    // Cohere 2 rotates its windowed layers only.
    let mut builder = base("cohere2");
    builder
        .u32("cohere2.attention.sliding_window", 64)
        .f32("cohere2.rope.freq_base", 50000.0)
        .f32("cohere2.logit_scale", 0.25);
    let c = config(&builder).unwrap();
    for (index, layer) in c.layers.iter().enumerate() {
        let local = index % 4 != 3;
        assert_eq!(layer.window, if local { 64 } else { 0 });
        assert_eq!(layer.rope_dims, if local { 8 } else { 0 });
        assert_eq!(layer.rope_base, 50000.0);
    }
    assert!(c.parallel && c.layer_norm);
    assert_eq!(c.logit_scale, 4.0);

    // OLMo 3 stretches the positions of the others only.
    let mut builder = base("olmo2");
    builder
        .u32("olmo2.attention.sliding_window", 64)
        .string("olmo2.rope.scaling.type", "yarn")
        .f32("olmo2.rope.scaling.factor", 8.0);
    let c = config(&builder).unwrap();
    for (index, layer) in c.layers.iter().enumerate() {
        let local = index % 4 != 3;
        assert_eq!(layer.stretched, !local);
        assert_eq!(layer.rope_scale, if local { 1.0 } else { 0.125 });
    }
    assert!(!c.pre_norms);

    // Without a window there are no windowed layers.
    let c = config(&base("olmo2")).unwrap();
    assert!(c.layers.iter().all(|layer| layer.window == 0));
}

#[test]
fn mistral3_scales_queries_by_position() {
    let mut builder = base("mistral3");
    builder
        .string("mistral3.rope.scaling.type", "yarn")
        .f32("mistral3.rope.scaling.factor", 16.0)
        .u32("mistral3.rope.scaling.original_context_length", 128)
        .f32("mistral3.rope.scaling.yarn_log_multiplier", 1.0)
        .f32("mistral3.attention.temperature_scale", 0.1);
    let c = config(&builder).unwrap();
    // The magnitude of rotated values is canceled entirely.
    let magnitude = c.yarn.unwrap().attn_factor * (1.0 + 0.1 * 16f32.ln());
    assert!((magnitude - 1.0).abs() < 1e-6);
    let temperature = c.temperature.unwrap();
    assert_eq!(temperature.at(0), 1.0);
    assert_eq!(temperature.at(127), 1.0);
    let expected = 1.0 + 0.1 * 3f32.ln();
    assert!((temperature.at(256) - expected).abs() < 1e-6);
}

#[test]
fn hunyuan_stretches_its_rotary_base() {
    let mut builder = base("hunyuan-dense");
    builder.f32("hunyuan-dense.rope.scaling.alpha", 50.0);
    let c = config(&builder).unwrap();
    let expected = 10000.0 * 50f32.powf(8.0 / 6.0);
    assert!((c.layers[0].rope_base / expected - 1.0).abs() < 1e-6);
    assert!(c.norm_after_rotation);
}

#[test]
fn only_the_baichuan_with_rotation_runs() {
    // The 13B has a bias by distance instead.
    let mut builder = Builder::new();
    builder
        .string("general.architecture", "baichuan")
        .u32("baichuan.context_length", 2048)
        .u32("baichuan.embedding_length", 64)
        .u32("baichuan.block_count", 40)
        .u32("baichuan.attention.head_count", 8);
    assert!(config(&builder).is_err());
}
