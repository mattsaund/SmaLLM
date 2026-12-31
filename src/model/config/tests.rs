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

/// Clef's head sits on the layers of other models, which it does not change.
#[test]
fn clef_has_the_layers_of_other_models() {
    let of = |arch: &str| {
        let mut builder = base(arch);
        for (key, value) in [
            ("expert_count", 8),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 32),
            ("feed_forward_length", 128),
            ("full_attention_interval", 4),
            ("n_deepstack_layers", 3),
            ("ssm.conv_kernel", 4),
            ("ssm.inner_size", 32),
            ("ssm.state_size", 16),
            ("ssm.time_step_rank", 2),
            ("ssm.group_count", 2),
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 12),
            ("ple.image_token_id", 9),
            ("decision.head_count", 6),
            ("decision.routing_block_count", 2),
            ("decision.block_count", 3),
        ] {
            builder.u32(&format!("{arch}.{key}"), value);
        }
        builder.i32s(&format!("{arch}.rope.dimension_sections"), &[2, 1, 1, 0]);
        builder.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
        builder.f32(&format!("{arch}.attention.layer_norm_epsilon"), 1e-5);
        config(&builder).unwrap()
    };
    for (arch, trunk) in [
        ("clef", "qwen35"),
        ("clef-omni", "qwen3vlmoe"),
        ("clef2", "qwen4exp"),
    ] {
        let (mut own, trunk) = (of(arch), of(trunk));
        assert!(trunk.decision.is_none());
        let head = own.decision.take().unwrap();
        assert_eq!((head.heads, head.routing, head.blocks), (6, 2, 3), "{arch}");
        assert_eq!(head.eps, 1e-5);
        // Images are on a grid in all of them.
        assert!(own.places_media(), "{arch}");
        own.arch.clone_from(&trunk.arch);
        assert_eq!(format!("{own:?}"), format!("{trunk:?}"));
    }
}

/// GPT-J rotates the first dimensions of each head in pairs. Its files name
/// no key/value heads and no feed-forward width.
#[test]
fn gptj_rotates_part_of_each_head_in_pairs() {
    let mut builder = Builder::new();
    builder
        .string("general.architecture", "gptj")
        .u32("gptj.context_length", 2048)
        .u32("gptj.embedding_length", 64)
        .u32("gptj.block_count", 2)
        .u32("gptj.attention.head_count", 4)
        .u32("gptj.rope.dimension_count", 4)
        .f32("gptj.attention.layer_norm_epsilon", 1e-5);
    let c = config(&builder).unwrap();
    let layer = &c.layers[0];
    assert_eq!(
        (c.rope, layer.rope_dims, layer.n_head_kv),
        (Rope::Pairs, 4, 4)
    );
    assert!(c.parallel && c.ungated && c.layer_norm);
    assert_eq!(c.activation, Activation::Gelu);
}

/// The GPT-J files made for a fork of llama.cpp keep Hugging Face's names
/// for queries, keys and values. They are found under the usual ones too.
#[test]
fn gptj_files_keep_their_own_names() {
    let mut builder = Builder::new();
    builder.string("general.architecture", "gptj");
    builder.tensor_f32("blk.0.attn.q_proj.weight", &[2, 2], &[0.0; 4]);
    builder.tensor_f32("blk.0.attn.v_proj.weight", &[2, 2], &[0.0; 4]);
    builder.tensor_f32("blk.0.attn_k.weight", &[2, 2], &[0.0; 4]);
    let mut file = Gguf::from_bytes(builder.build()).unwrap();
    own_names(&mut file);
    for name in ["attn_q", "attn.q_proj", "attn_v", "attn_k"] {
        assert!(
            file.tensor(&format!("blk.0.{name}.weight")).is_some(),
            "{name}"
        );
    }
    // Other architectures keep the names they have.
    let mut builder = Builder::new();
    builder.string("general.architecture", "llama");
    builder.tensor_f32("blk.0.attn.q_proj.weight", &[2, 2], &[0.0; 4]);
    let mut file = Gguf::from_bytes(builder.build()).unwrap();
    own_names(&mut file);
    assert!(file.tensor("blk.0.attn_q.weight").is_none());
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
        plamo_heads: 0,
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

/// Kimi's delta attention in the layers whose `kv_heads` are zero, and latent
/// attention in the others.
fn kimi(arch: &str, kv_heads: &[i32], head_dim: u32) -> Builder {
    let key = |suffix: &str| format!("{arch}.{suffix}");
    let mut builder = Builder::new();
    builder
        .string("general.architecture", arch)
        .u32(&key("context_length"), 2048)
        .u32(&key("embedding_length"), 64)
        .u32(&key("block_count"), kv_heads.len() as u32)
        .u32(&key("attention.head_count"), 4)
        .i32s(&key("attention.head_count_kv"), kv_heads)
        .u32(&key("attention.kv_lora_rank"), 24)
        .u32(&key("attention.key_length"), 32)
        .u32(&key("attention.value_length"), 24)
        .u32(&key("attention.key_length_mla"), 24)
        .u32(&key("attention.value_length_mla"), 20)
        .u32(&key("rope.dimension_count"), 8)
        .u32(&key("ssm.conv_kernel"), 4)
        .u32(&key("kda.head_dim"), head_dim);
    builder
}

#[test]
fn kimi_linear_mixes_delta_and_latent_attention() {
    let c = config(&kimi("kimi-linear", &[0, 0, 1], 16)).unwrap();
    let shape = DeltaNet {
        heads: 4,
        key_heads: 4,
        grouped: false,
        width: 16,
        value_width: 16,
        conv_kernel: 4,
        rank: 16,
        unit_eps: 1e-5,
        sigmoid: true,
        kind: DeltaKind::Kimi {
            decay: Decay::Softplus,
        },
    };
    assert!(
        c.layers[..2]
            .iter()
            .all(|layer| layer.mixer == Mixer::DeltaNet(shape))
    );
    // Queries, keys and values of 64, and a matrix for each head.
    assert_eq!((shape.conv_channels(), shape.decays()), (3 * 64, 64));
    assert_eq!(shape.state_floats(), 3 * 3 * 64 + 4 * 16 * 16);
    // The latent and the shared key are cached, and nothing rotates.
    let layer = &c.layers[2];
    let mla = layer.mla.unwrap();
    assert_eq!(
        (mla.nope_dims, mla.shared_dims, mla.value_dims),
        (16, 8, 20)
    );
    assert_eq!(
        (layer.n_head_kv, layer.head_dim, layer.rope_dims),
        (1, 32, 0)
    );
    assert!((layer.attention_scale - 1.0 / 24f32.sqrt()).abs() < 1e-7);

    for head_dim in [0, 1 << 13] {
        assert!(config(&kimi("kimi-linear", &[0, 0, 1], head_dim)).is_err());
    }
}

#[test]
fn nemochonk_keeps_three_streams_by_constant_weights() {
    let with = |space: &str, kv_heads: &[i32], values: u32| {
        let mut builder = Builder::new();
        builder
            .string("general.architecture", "nemochonk")
            .string("nemochonk.router_bias_space", space)
            .i32s("nemochonk.attention.head_count_kv", kv_heads);
        for (key, value) in [
            ("context_length", 2048),
            ("embedding_length", 64),
            ("block_count", kv_heads.len() as u32),
            ("attention.head_count", 4),
            ("attention.key_length", 24),
            ("attention.indexer.head_count", 2),
            ("attention.indexer.key_length", 8),
            ("attention.indexer.top_k", 5),
            ("expert_count", 8),
            ("expert_used_count", 2),
            ("hyper_connection.count", 3),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 16),
            ("ssm.inner_size", values),
            ("ssm.group_count", 2),
            ("ssm.time_step_rank", 2),
        ] {
            builder.u32(&format!("nemochonk.{key}"), value);
        }
        builder
            .f32("nemochonk.attention.layer_norm_epsilon", 1e-6)
            .f32("nemochonk.ssm.decay_min", -0.5)
            .bool("nemochonk.expert_weights_norm", true);
        config(&builder)
    };
    let c = with("score", &[0, 1, 0], 24).unwrap();
    let Mixer::DeltaNet(shape) = c.layers[0].mixer else {
        panic!("a delta net");
    };
    assert_eq!((shape.heads, shape.width, shape.value_width), (2, 16, 12));
    let floor = -0.5;
    assert_eq!(shape.kind, DeltaKind::Products { updates: 3, floor });
    // A query, and a key and a value for each of three corrections. A matrix
    // has a row for each value.
    assert_eq!(shape.conv_channels(), 2 * (16 + 3 * (16 + 12)));
    assert_eq!(shape.betas(), 6);
    assert_eq!(
        shape.state_floats(),
        3 * shape.conv_channels() + 2 * 12 * 16
    );
    // The others attend without positions, each by an indexer of its own.
    let attention = &c.layers[1];
    assert_eq!((attention.n_head_kv, attention.rope_dims), (1, 0));
    assert_eq!(attention.index.map(|index| index.source), Some(1));
    assert!(c.layers[0].index.is_none());
    let hyper = c.hyper.unwrap();
    assert_eq!((hyper.streams, hyper.mixing), (3, Mixing::Fixed));
    assert_eq!(c.activation, Activation::ReluSquaredCapped(16.0));
    let routing = c.routing.unwrap();
    assert!(routing.early && !routing.by_scores);
    assert!(
        with("logit", &[0, 1, 0], 24)
            .unwrap()
            .routing
            .unwrap()
            .by_scores
    );

    // A bias of another kind, and values that the heads cannot share.
    assert!(with("else", &[0, 1, 0], 24).is_err());
    assert!(with("score", &[0, 1, 0], 25).is_err());
}

#[test]
fn ling_3_bounds_its_decays_and_activations() {
    let with = |bound: f32, safe: bool| {
        let mut builder = kimi("bailingmoe3", &[0, 1, 1, 1], 16);
        builder
            .u32("bailingmoe3.nextn_predict_layers", 1)
            .f32("bailingmoe3.kda.gate_lower_bound", bound)
            .bool("bailingmoe3.kda.safe_gate", safe)
            .f32s("bailingmoe3.swiglu_clamp_exp", &[0.0, 7.0, 0.0, 0.0])
            .f32("bailingmoe3.swiglu_clamp_shexp", 5.0);
        config(&builder)
    };
    let c = with(-5.0, true).unwrap();
    assert_eq!((c.n_layer, c.rope), (3, Rope::Pairs));
    let Mixer::DeltaNet(shape) = c.layers[0].mixer else {
        panic!("a delta net");
    };
    let decay = Decay::Bounded(-5.0);
    assert_eq!(shape.kind, DeltaKind::Kimi { decay });
    assert_eq!(c.layers[1].rope_dims, 8);
    let clamped = |limit: f32| Activation::silu_clamped(limit, true);
    let experts: Vec<_> = c.layers.iter().map(|l| l.expert_activation).collect();
    assert_eq!(experts, [None, clamped(7.0), None]);
    assert!(c.layers.iter().all(|l| l.activation == clamped(5.0)));

    // A bound must be one, and the decays without one are another model's.
    for (bound, safe) in [(0.0, true), (2.0, true), (f32::NAN, true), (-5.0, false)] {
        assert!(with(bound, safe).is_err(), "{bound} {safe}");
    }
}

/// A model with an indexer, over latent attention but in MiniMax M3. `first`
/// sets what is not as usual. Of two values the first one counts.
fn sparse(arch: &str, first: impl Fn(&mut Builder)) -> Result<Config> {
    let key = |suffix: &str| format!("{arch}.{suffix}");
    let mut builder = Builder::new();
    first(&mut builder);
    builder
        .string("general.architecture", arch)
        .u32(&key("context_length"), 4096)
        .u32(&key("embedding_length"), 64)
        .u32(&key("block_count"), 4)
        .u32(&key("attention.head_count"), 4)
        .u32(&key("rope.dimension_count"), 8)
        .u32(&key("attention.indexer.head_count"), 2)
        .u32(&key("attention.indexer.key_length"), 16)
        .u32(&key("attention.indexer.top_k"), 100);
    if arch == "minimax-m3" {
        builder
            .u32(&key("attention.head_count_kv"), 2)
            .u32(&key("leading_dense_block_count"), 1)
            .u32(&key("attention.indexer.block_size"), 8)
            .u32(&key("attention.indexer.local_blocks"), 2);
    } else {
        builder
            .u32(&key("attention.head_count_kv"), 1)
            .u32(&key("attention.q_lora_rank"), 32)
            .u32(&key("attention.kv_lora_rank"), 24)
            .u32(&key("attention.key_length"), 32)
            .u32(&key("attention.value_length"), 24)
            .u32(&key("attention.key_length_mla"), 24)
            .u32(&key("attention.value_length_mla"), 20);
    }
    if arch == "dots3note" {
        builder
            .u32(&key("attention.kv_lora_rank_swa"), 12)
            .u32(&key("attention.key_length_mla_swa"), 16)
            .u32(&key("attention.value_length_mla_swa"), 10)
            .u32(&key("attention.sliding_window"), 64)
            .bools(
                &key("attention.sliding_window_pattern"),
                &[true, false, true, false],
            )
            .f32(&key("rope.freq_base_swa"), 500.0);
    }
    config(&builder)
}

/// The layer whose choice each layer of a model uses.
fn indexing(c: &Config) -> Vec<Option<usize>> {
    let indexes = c.layers.iter().map(|layer| layer.index);
    indexes
        .map(|index| index.map(|index| index.source))
        .collect()
}

#[test]
fn indexers_choose_for_their_layers_and_later_ones() {
    let own = [Some(0), Some(1), Some(2), Some(3)];
    let c = sparse("deepseek32", |_| {}).unwrap();
    let shape = Indexer {
        heads: 2,
        width: 16,
        rope: Rope::Halves,
        rotates_end: false,
        norm_eps: Some(1e-6),
        block: 1,
        top: 100,
        local: 0,
        per_head: false,
        weighted: true,
        own: true,
        tail: false,
    };
    assert_eq!(c.indexer, Some(shape));
    assert_eq!((shape.reach(), c.rope), (100, Rope::Pairs));
    assert_eq!(shape.rotary(&c.layers[0]), 0..8);
    assert_eq!(indexing(&c), own);
    assert_eq!(c.layers[3].index.unwrap().slot, 7);
    let keys = RowSlot {
        width: 16,
        ratio: 1,
        index_of: Some(3),
    };
    assert_eq!(c.slots[3], keys);
    // They have something to do in longer contexts than they reach.
    let needed = [100, 101].map(|n_ctx| c.indexer_for(n_ctx).is_some());
    assert_eq!(needed, [false, true]);
    assert!(c.layers.iter().all(|layer| layer.mla.is_some()));

    // The layers of GLM 5 share one where the file says so, and so do those
    // of the model with a long context.
    let types = |types: [bool; 4]| {
        sparse("glm-dsa", |builder| {
            builder.bools("glm-dsa.attention.indexer.types", &types);
        })
    };
    assert_eq!(indexing(&types([true; 4]).unwrap()), own);
    let c = types([true, false, true, false]).unwrap();
    assert_eq!(indexing(&c), [Some(0), Some(0), Some(2), Some(2)]);
    assert_eq!(c.slots.len(), 2);
    assert_eq!(c.indexer.unwrap().rope, Rope::Pairs);
    let c = sparse("glm-dsa", |builder| {
        builder.u32("glm-dsa.context_length", 1 << 20);
    });
    assert_eq!(indexing(&c.unwrap()), [Some(0), Some(1), Some(2), Some(2)]);
    // There must be one to share.
    assert!(types([false, true, true, true]).is_err());

    // MiniMax M3's choose blocks, in all layers with experts by default.
    let c = sparse("minimax-m3", |_| {}).unwrap();
    let shape = c.indexer.unwrap();
    assert_eq!(indexing(&c), [None, Some(1), Some(2), Some(3)]);
    assert_eq!((shape.block, shape.local, shape.reach()), (8, 2, 800));
    assert!(shape.per_head && shape.norm_eps.is_none());
    let c = sparse("minimax-m3", |builder| {
        let types = [true, true, false, true];
        builder.bools("minimax-m3.attention.indexer.types", &types);
    });
    assert_eq!(indexing(&c.unwrap()), [Some(0), Some(1), None, Some(3)]);
}

#[test]
fn mistral_large_4_shares_latents_and_rotates_some() {
    let with = |rotates: [bool; 4], sources: [i32; 4]| {
        sparse("mistral-large4", |builder| {
            builder
                .bools("mistral-large4.attention.rope_pattern", &rotates)
                .i32s("mistral-large4.attention.kv_source_map", &sources)
                .f32("mistral-large4.attention.layer_norm_epsilon", 1e-4)
                .f32("mistral-large4.final_logit_softcapping", 30.0);
        })
    };
    let rotates = [true, true, false, false];
    let c = with(rotates, [0, 0, 2, 2]).unwrap();
    assert_eq!(indexing(&c), [Some(0), Some(1), Some(2), Some(3)]);
    assert_eq!(c.indexer.unwrap().norm_eps, Some(1e-4));
    assert_eq!(c.logit_softcap, 30.0);
    let sources: Vec<_> = c.layers.iter().map(|layer| layer.kv_source).collect();
    assert_eq!(sources, [None, Some(0), None, Some(2)]);
    // A layer that does not rotate takes all of its keys from the latent.
    let shapes: Vec<_> = c
        .layers
        .iter()
        .map(|layer| {
            let mla = layer.mla.unwrap();
            (mla.nope_dims, layer.rope_dims, layer.head_dim)
        })
        .collect();
    assert_eq!(shapes, [(16, 8, 32), (16, 8, 32), (24, 0, 24), (24, 0, 24)]);

    // A source must come before, have a cache of its own, and one of the
    // same kind. There must be one for each layer.
    for sources in [
        [0, 2, 2, 2],
        [0, 1, 2, 4],
        [0, 1, 2, -1],
        [1, 1, 2, 2],
        [0, 1, 1, 2],
        [0, 0, 2, i32::MAX],
    ] {
        assert!(with(rotates, sources).is_err(), "{sources:?}");
    }
    assert!(with([true; 4], [0, 0, 1, 1]).is_err());
    let few = sparse("mistral-large4", |builder| {
        builder.i32s("mistral-large4.attention.kv_source_map", &[0, 1]);
    });
    assert!(few.is_err());
}

#[test]
fn dots_note_has_windows_of_their_own_shape() {
    let c = sparse("dots3note", |_| {}).unwrap();
    assert_eq!(indexing(&c), [None, Some(1), None, Some(3)]);
    let (local, full) = (&c.layers[0], &c.layers[1]);
    assert_eq!((local.window, full.window), (64, 0));
    assert_eq!((local.rope_base, full.rope_base), (500.0, 10000.0));
    let shape = |layer: &LayerSpec| {
        let mla = layer.mla.unwrap();
        (mla.kv_rank, mla.nope_dims, mla.value_dims, layer.head_dim)
    };
    assert_eq!(shape(local), (12, 8, 10, 20));
    assert_eq!(shape(full), (24, 16, 20, 32));

    for (key, value) in [
        ("attention.sliding_window", 0),
        ("attention.kv_lora_rank_swa", 0),
        ("attention.key_length_mla_swa", 8),
        ("attention.value_length_mla_swa", 1 << 20),
    ] {
        let c = sparse("dots3note", |builder| {
            builder.u32(&format!("dots3note.{key}"), value);
        });
        assert!(c.is_err(), "{key}");
    }
}

#[test]
fn indexers_of_no_use_are_refused() {
    for arch in ["deepseek32", "glm-dsa", "mistral-large4", "dots3note"] {
        assert!(sparse(arch, |_| {}).is_ok(), "{arch}");
        for (key, value) in [
            ("head_count", 0),
            ("head_count", u32::MAX),
            ("key_length", 0),
            ("key_length", u32::MAX),
            // Narrower than what rotates.
            ("key_length", 6),
            ("top_k", 0),
        ] {
            let c = sparse(arch, |builder| {
                builder.u32(&format!("{arch}.attention.indexer.{key}"), value);
            });
            assert!(c.is_err(), "{arch} {key} {value}");
        }
    }
    for (key, value) in [
        ("block_size", 0),
        ("top_k", 0),
        // Not one for each key/value head.
        ("head_count", 4),
        ("head_count", 1),
        ("key_length", 6),
    ] {
        let c = sparse("minimax-m3", |builder| {
            builder.u32(&format!("minimax-m3.attention.indexer.{key}"), value);
        });
        assert!(c.is_err(), "{key} {value}");
    }
    // The largest choices reach as far as any context.
    let c = sparse("minimax-m3", |builder| {
        for key in ["block_size", "top_k", "local_blocks"] {
            builder.u32(&format!("minimax-m3.attention.indexer.{key}"), u32::MAX);
        }
    });
    assert!(c.unwrap().indexer.unwrap().reach() >= u32::MAX as usize);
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
    // One with experts is refused, whatever says that it has some.
    let refused = |builder: &Builder| {
        let error = config(builder).unwrap_err().to_string();
        assert!(error.contains("Gemma 4 with experts"), "{error}");
    };
    let mut routed = builder.clone();
    routed
        .u32("gemma4.expert_count", 4)
        .u32("gemma4.expert_used_count", 2);
    refused(&routed);
    builder.tensor_f32("blk.3.ffn_gate_inp.weight", &[64, 4], &[0.0; 256]);
    refused(&builder);
}

#[test]
fn unsupported_models_are_named() {
    let error = config(&base("nope")).unwrap_err().to_string();
    assert!(error.contains("nope") && error.contains("qwen2"), "{error}");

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
    let mla = c.layers[0].mla.unwrap();
    assert_eq!(
        (mla.kv_rank, mla.nope_dims, mla.shared_dims, mla.value_dims),
        (512, 128, 64, 128)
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
    let mla = c.layers[0].mla.unwrap();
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
    assert_eq!((c.rope, c.layers[0].mla), (Rope::Pairs, None));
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
fn yarn_may_count_in_part_or_not_at_all() {
    let with = |share: f32| {
        let mut builder = base("llama");
        builder
            .string("llama.rope.scaling.type", "yarn")
            .f32("llama.rope.scaling.factor", 4.0)
            .f32("llama.rope.scaling.attn_factor", 0.5)
            .f32("llama.rope.scaling.yarn_attn_factor", 1.5)
            .f32("llama.rope.scaling.yarn_ext_factor", share);
        config(&builder).unwrap()
    };
    assert_eq!(with(0.25).yarn.unwrap().share, 0.25);
    assert_eq!(with(0.25).rope_attn_factor, 0.5);
    // A negative factor is none, and one of zero turns YaRN off. Then its
    // own factor on rotated values counts.
    assert_eq!(with(-1.0).yarn.unwrap().share, 1.0);
    assert_eq!(with(0.0).yarn, None);
    assert_eq!(with(0.0).rope_attn_factor, 0.75);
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
fn the_larger_baichuan_has_a_bias_by_distance() {
    let with = |layers: u32| {
        let mut builder = Builder::new();
        builder
            .string("general.architecture", "baichuan")
            .u32("baichuan.context_length", 2048)
            .u32("baichuan.embedding_length", 64)
            .u32("baichuan.block_count", layers)
            .u32("baichuan.attention.head_count", 8);
        config(&builder)
    };
    let (small, large) = (with(32).unwrap(), with(40).unwrap());
    assert_eq!((small.alibi, small.layers[0].rope_dims), (0.0, 8));
    assert_eq!((large.alibi, large.layers[0].rope_dims), (8.0, 0));
    // There is no other, and llama.cpp runs one without any positions.
    assert!(with(48).is_err());
}

#[test]
fn a_bias_by_distance_comes_from_the_file() {
    let with = |arch: &str, steepest: Option<f32>| {
        let mut builder = base(arch);
        if let Some(steepest) = steepest {
            builder.f32(&format!("{arch}.attention.max_alibi_bias"), steepest);
        }
        config(&builder)
    };
    for arch in ["jais", "mpt"] {
        assert_eq!(with(arch, Some(16.0)).unwrap().alibi, 16.0);
        // Without one there are no positions at all.
        for steepest in [None, Some(0.0), Some(-1.0)] {
            let c = with(arch, steepest).unwrap();
            assert_eq!((c.alibi, c.layers[0].rope_dims), (0.0, 0));
        }
        assert!(with(arch, Some(f32::NAN)).is_err());
        assert!(with(arch, Some(f32::INFINITY)).is_err());
    }
    let scale = with("jais", None).unwrap().layers[0].attention_scale;
    assert_eq!(scale, 1.0 / 8.0);
    let c = with("mpt", None).unwrap();
    assert!(!c.learned_positions && c.qk_norms == QkNorms::Layer(c.norm_eps));
}

#[test]
fn layers_of_decilm_differ() {
    let with = |ff: Option<&[i32]>| {
        let mut builder = Builder::new();
        builder
            .string("general.architecture", "deci")
            .u32("deci.context_length", 2048)
            .u32("deci.embedding_length", 64)
            .u32("deci.block_count", 5)
            .i32s("deci.attention.head_count", &[8, 8, 0, 0, 8])
            .i32s("deci.attention.head_count_kv", &[4, 0, 0, 0, 2]);
        if let Some(ff) = ff {
            builder.i32s("deci.feed_forward_length", ff);
        }
        config(&builder)
    };
    let c = with(Some(&[32, 32, 64, 0, 0])).unwrap();
    let mixers: Vec<Mixer> = c.layers.iter().map(|layer| layer.mixer).collect();
    use Mixer::*;
    assert_eq!(mixers, [Attention, Linear, None, None, None]);
    let bare: Vec<bool> = c.layers.iter().map(|layer| layer.bare).collect();
    assert_eq!(bare, [false, false, false, true, true]);
    assert_eq!((c.layers[0].n_head_kv, c.layers[1].n_head), (4, 0));
    assert_eq!(c.max_kv_dim(), 32);
    // Which layers are left out shows in their widths alone.
    assert!(with(Option::None).is_err());
    assert!(with(Some(&[32; 4])).is_err());
}

#[test]
fn latent_attention_without_experts() {
    let with = |arch: &str, entries: &[(&str, u32)]| {
        let mut builder = base(arch);
        for (key, value) in entries {
            builder.u32(&format!("{arch}.{key}"), *value);
        }
        config(&builder)
    };
    let shape = [
        ("attention.kv_lora_rank", 16),
        ("attention.key_length", 24),
        ("rope.dimension_count", 8),
    ];
    let c = with("minicpm3", &shape).unwrap();
    let mla = c.layers[0].mla.unwrap();
    // The value's width is the heads' share of the embedding.
    assert_eq!((mla.kv_rank, mla.nope_dims, mla.value_dims), (16, 16, 8));
    let layer = &c.layers[0];
    assert_eq!((layer.n_head_kv, layer.head_dim), (1, 24));
    assert!((layer.attention_scale - 1.0 / 24f32.sqrt()).abs() < 1e-7);
    assert_eq!((c.embedding_scale, c.logit_scale), (12.0, 64.0 / 256.0));
    assert!((c.residual_scale - 1.4 / 12f32.sqrt()).abs() < 1e-6);
    let c = with(
        "plm",
        &[&shape[..], &[("attention.value_length", 12)]].concat(),
    )
    .unwrap();
    assert_eq!(c.layers[0].mla.unwrap().value_dims, 12);
    assert_eq!(
        (c.rope, c.activation),
        (Rope::Pairs, Activation::ReluSquared)
    );
    for missing in 0..3 {
        let mut part = shape.to_vec();
        part.remove(missing);
        assert!(with("plm", &part).is_err(), "{missing}");
    }
    let zero = ("attention.value_length", 0);
    assert!(with("minicpm3", &[&shape[..], &[zero]].concat()).is_err());
}

#[test]
fn old_files_of_olmo3_give_the_whole_magnitude() {
    let with = |factor: Option<f32>| {
        let mut builder = base("olmo2");
        builder
            .string("olmo2.rope.scaling.type", "yarn")
            .f32("olmo2.rope.scaling.factor", 8.0);
        if let Some(factor) = factor {
            builder.f32("olmo2.rope.scaling.attn_factor", factor);
        }
        let c = config(&builder).unwrap();
        // What rotated values end up multiplied by.
        let own = 1.0 + 0.1 * 8f32.ln();
        c.yarn.unwrap().attn_factor * own * c.rope_attn_factor
    };
    let own = 1.0 + 0.1 * 8f32.ln();
    assert!((with(None) - own).abs() < 1e-6);
    assert!((with(Some(1.0)) - own).abs() < 1e-6);
    assert!((with(Some(1.2)) - 1.2).abs() < 1e-6);
}

#[test]
fn text_keeps_the_fourth_section_of_a_head_still() {
    let with = |sections: &[i32]| {
        let mut builder = base("hunyuan_vl");
        builder.i32s("hunyuan_vl.rope.dimension_sections", sections);
        config(&builder).map(|c| c.rope_sections)
    };
    assert_eq!(with(&[1, 1, 1, 1]).unwrap(), Some([1; 4]));
    assert_eq!(with(&[2, 1]).unwrap(), Some([2, 1, 0, 0]));
    // Without pairs for the first two axes, a head rotates as usual.
    assert_eq!(with(&[2, 0, 1, 1]).unwrap(), None);
    assert_eq!(with(&[0; 4]).unwrap(), None);
    assert_eq!(with(&[-5, 1, 1, 1]).unwrap(), None);
    assert!(with(&[1, 1, 1, i32::MAX]).is_err());
    // One expert is none.
    let mut builder = base("hunyuan_vl");
    builder.u32("hunyuan_vl.expert_count", 1);
    let c = config(&builder).unwrap();
    assert!(c.routing.is_none() && c.rope_sections.is_none());
}

#[test]
fn the_text_of_image_models_rotates_in_its_own_ways() {
    let stretched = |arch: &str| {
        let mut builder = base(arch);
        builder
            .string(&format!("{arch}.rope.scaling.type"), "yarn")
            .f32(&format!("{arch}.rope.scaling.factor"), 4.0)
            .f32(&format!("{arch}.rope.freq_base"), 500.0)
            .u32(&format!("{arch}.rope.dimension_count"), 4);
        config(&builder).unwrap().layers[0].clone()
    };
    for arch in ["cogvlm", "deepseek2-ocr", "sensenova_u1"] {
        let layer = stretched(arch);
        assert_eq!((layer.rope_scale, layer.stretched), (1.0, false), "{arch}");
    }
    assert_eq!(stretched("cogvlm").rope_base, 500.0);
    // The first CogVLM's files have no base.
    let first = config(&base("cogvlm")).unwrap().layers[0].clone();
    assert_eq!(first.rope_base, 10000.0);
    assert_eq!(stretched("deepseek2-ocr").rope_dims, 8);
    let layer = stretched("sensenova_u1");
    assert_eq!((layer.rope_base, layer.rope_dims), (500.0, 4));
    // Chameleon's vocabulary must have its image tokens.
    assert!(config(&base("chameleon")).is_err());
    let file = Gguf::from_bytes(base("chameleon").build()).unwrap();
    let c = Config::from_gguf(&file, 8196).unwrap();
    assert_eq!((c.masked_tokens, c.pre_norms), (4..8196, true));
    let mut builder = base("chameleon");
    builder.bool("chameleon.swin_norm", true);
    let file = Gguf::from_bytes(builder.build()).unwrap();
    let c = Config::from_gguf(&file, 8196).unwrap();
    assert_eq!(
        (c.post_norms, c.pre_norms),
        (["attn_norm", "ffn_norm"], false)
    );
}

#[test]
fn muse_glimmer_and_domyn_edge_rotate_their_windows() {
    let mut builder = base("muse-glimmer");
    builder
        .u32("muse-glimmer.attention.sliding_window", 64)
        .f32("muse-glimmer.rope.freq_base", 5e5);
    assert!(config(&builder).is_err(), "the logits have a factor");
    builder.f32("muse-glimmer.logit_scale", 0.25);
    let c = config(&builder).unwrap();
    for (index, layer) in c.layers.iter().enumerate() {
        let local = index % 4 != 3;
        let expected = if local { (64, 8, 5e5) } else { (0, 0, 5e5) };
        assert_eq!((layer.window, layer.rope_dims, layer.rope_base), expected);
    }
    assert_eq!((c.logit_scale, c.logit_softcap), (4.0, 30.0));
    assert_eq!((c.post_norm_eps, c.unit_embeddings), (Some(1e-8), true));

    let mut builder = base("domynedge");
    assert!(config(&builder).is_err(), "its layers have a window");
    builder
        .u32("domynedge.attention.sliding_window", 64)
        .u32("domynedge.attention.key_length", 8)
        .u32("domynedge.attention.key_length_swa", 12)
        .u32("domynedge.rope.dimension_count_swa", 12)
        .f32("domynedge.rope.freq_base", 5e5)
        .bools("domynedge.attention.sliding_window_pattern", &[true, false])
        .bools(
            "domynedge.attention.rope_pattern",
            &[true, false, false, true],
        );
    let c = config(&builder).unwrap();
    let of = |index: usize| {
        let layer = &c.layers[index];
        (
            layer.window,
            layer.head_dim,
            layer.rope_dims,
            layer.rope_base,
        )
    };
    assert_eq!(of(0), (64, 12, 12, 5e5));
    assert_eq!(of(1), (0, 8, 0, 5e5));
    assert_eq!(of(3), (0, 8, 8, 5e5));
    assert_eq!(c.qk_norms, QkNorms::RmsOfBoth);
}

#[test]
fn windows_of_exaone_4_follow_the_file() {
    let with = |layers: u32, window: Option<u32>, flags: Option<bool>| {
        let mut builder = Builder::new();
        builder
            .string("general.architecture", "exaone4")
            .u32("exaone4.context_length", 2048)
            .u32("exaone4.embedding_length", 64)
            .u32("exaone4.block_count", layers)
            .u32("exaone4.attention.head_count", 8)
            .f32("exaone4.rope.freq_base", 5e5)
            .f32("exaone4.rope.freq_base_swa", 2000.0);
        if let Some(window) = window {
            builder.u32("exaone4.attention.sliding_window", window);
        }
        if let Some(flag) = flags {
            let key = "exaone4.attention.sliding_window_pattern";
            builder.bools(key, &vec![flag; layers as usize]);
        }
        config(&builder).unwrap()
    };
    // The largest model has windows also where its file does not say so.
    for (layers, window, expected) in [
        (64, None, 4096),
        (64, Some(0), 4096),
        (64, Some(32), 32),
        (12, Some(32), 32),
    ] {
        for (index, layer) in with(layers, window, None).layers.iter().enumerate() {
            let local = index % 4 != 3;
            let shape = if local { (expected, 8) } else { (0, 0) };
            assert_eq!((layer.window, layer.rope_dims), shape, "{layers} {index}");
            // All of them turn by the same angles.
            assert_eq!(layer.rope_base, 5e5);
        }
    }
    // Without windowed layers all of them rotate.
    for (window, flags) in [(None, None), (Some(0), None), (Some(32), Some(false))] {
        let c = with(12, window, flags);
        let plain = |layer: &LayerSpec| (layer.window, layer.rope_dims) == (0, 8);
        assert!(c.layers.iter().all(plain));
    }
    let c = with(12, Some(32), Some(true));
    assert!(c.layers.iter().all(|layer| layer.window == 32));
}

#[test]
fn aion_rotates_its_windows_by_a_base_of_their_own() {
    let mut builder = base("aion");
    builder
        .f32("aion.rope.freq_base", 5e5)
        .f32("aion.rope.freq_base_swa", 2000.0)
        .string("aion.rope.scaling.type", "yarn")
        .f32("aion.rope.scaling.factor", 8.0)
        .u32("aion.attention.sliding_window", 64);
    assert!(
        config(&builder).is_err(),
        "it says which layers have a window"
    );
    let flags: Vec<bool> = (0..12).map(|index| index % 3 == 0).collect();
    builder.bools("aion.attention.sliding_window_pattern", &flags);
    let c = config(&builder).unwrap();
    for (layer, local) in c.layers.iter().zip(flags) {
        let shape = (layer.window, layer.rope_base, layer.rope_scale);
        let expected = if local {
            (64, 2000.0, 1.0)
        } else {
            (0, 5e5, 0.125)
        };
        assert_eq!((shape, layer.stretched), (expected, !local));
    }
}

#[test]
fn llama_4_may_say_which_layers_rotate() {
    let with = |window: Option<u32>, rotates: Option<&[bool]>| {
        let mut builder = base("llama4");
        if let Some(window) = window {
            builder.u32("llama4.attention.sliding_window", window);
        }
        if let Some(rotates) = rotates {
            builder.bools("llama4.attention.rope_pattern", rotates);
        }
        let layers = config(&builder).unwrap().layers;
        layers.iter().map(|layer| layer.rope_dims > 0).collect()
    };
    let every: Vec<bool> = (0..12).map(|index| index % 4 != 3).collect();
    let own: Vec<bool> = (0..12).map(|index| index % 5 != 1).collect();
    let rotating: Vec<bool> = with(None, None);
    assert_eq!(rotating, every);
    // A model without windows rotates everywhere.
    assert_eq!(with(Some(0), None), [true; 12]);
    assert_eq!(with(None, Some(&own)), own);
    assert_eq!(with(Some(0), Some(&own)), own);
}

#[test]
fn a_gelu_is_the_one_that_a_model_was_trained_with() {
    let with = |arch: &str, layers: u32, ff: u32, named: Option<&str>| {
        let mut builder = Builder::new();
        builder
            .string("general.architecture", arch)
            .u32(&format!("{arch}.context_length"), 2048)
            .u32(&format!("{arch}.embedding_length"), 64)
            .u32(&format!("{arch}.block_count"), layers)
            .u32(&format!("{arch}.feed_forward_length"), ff)
            .u32(&format!("{arch}.attention.head_count"), 8);
        if let Some(name) = named {
            builder.string(&format!("{arch}.hidden_activation"), name);
        }
        config(&builder).map(|c| c.activation)
    };
    use Activation::{Gelu, GeluExact, Relu, Silu};
    for arch in ["gptneox", "falcon", "mpt"] {
        assert_eq!(with(arch, 12, 256, None).unwrap(), GeluExact, "{arch}");
    }
    assert_eq!(with("gpt2", 12, 256, None).unwrap(), Gelu);
    // GPT-NeoX 20B is the one of its kind with the approximation.
    assert_eq!(with("gptneox", 44, 24576, None).unwrap(), Gelu);
    assert_eq!(with("gptneox", 44, 256, None).unwrap(), GeluExact);
    for (name, activation) in [
        ("gelu", GeluExact),
        ("gelu_python", GeluExact),
        ("gelu_fast", Gelu),
        ("gelu_new", Gelu),
        ("gelu_pytorch_tanh", Gelu),
        ("silu", Silu),
        ("relu", Relu),
    ] {
        let found = with("gptneox", 44, 24576, Some(name)).unwrap();
        assert_eq!(found, activation, "{name}");
    }
    assert!(with("gptneox", 12, 256, Some("snake")).is_err());
}

#[test]
fn norms_may_name_the_other_constant() {
    // Files of the first Qwen do.
    let mut builder = base("qwen");
    assert_eq!(config(&builder).unwrap().norm_eps, 1e-5);
    builder.f32("qwen.attention.layer_norm_epsilon", 1e-6);
    assert_eq!(config(&builder).unwrap().norm_eps, 1e-6);
    builder.f32("qwen.attention.layer_norm_rms_epsilon", 1e-7);
    assert_eq!(config(&builder).unwrap().norm_eps, 1e-7);
}

#[test]
fn a_clamped_gate_is_one_whose_input_is_clamped() {
    let silu = |x: f64| x / (1.0 + (-x).exp());
    for limit in [1e-3f32, 0.2, 1.0, 7.0, 30.0] {
        let Some(Activation::SiluClamped { gate, up }) = Activation::silu_clamped(limit, true)
        else {
            panic!("a limit of {limit} is one");
        };
        assert_eq!(up, limit);
        for step in -400..400 {
            let x = step as f64 * 0.1;
            let expected = silu(x).min(limit as f64);
            let got = silu(x.min(gate as f64));
            let error = (got - expected).abs();
            assert!(error < 1e-6 * (1.0 + limit as f64), "{limit} {x}");
        }
        let before = Activation::SiluClamped {
            gate: limit,
            up: limit,
        };
        assert_eq!(Activation::silu_clamped(limit, false), Some(before));
    }
    for limit in [0.0, -1.0, 1e-7, f32::NAN, f32::INFINITY] {
        assert_eq!(Activation::silu_clamped(limit, true), None);
    }
}

#[test]
fn only_windowed_layers_rotate_where_the_others_have_no_positions() {
    // Some take the file's base for windowed layers, where it gives one, and
    // some the base of the others.
    for (arch, own_base) in [
        ("exaone-moe", false),
        ("ergo", false),
        ("kolibri1", false),
        ("bienenelfe1", false),
        ("maion-coder", false),
        ("maple", true),
        ("beam", true),
        ("muse-spark", true),
    ] {
        let mut builder = base(arch);
        let flags: Vec<bool> = (0..12).map(|index| index % 3 != 0).collect();
        builder
            .u32(&format!("{arch}.attention.sliding_window"), 64)
            .f32(&format!("{arch}.rope.freq_base"), 50000.0)
            .f32(&format!("{arch}.rope.freq_base_swa"), 2000.0);
        if arch == "maple" {
            builder.f32("maple.swiglu_clamp_exp", 7.0);
        }
        // The pattern of most has to be in the file.
        let has_own = matches!(arch, "exaone-moe" | "ergo");
        assert_eq!(config(&builder).is_ok(), has_own, "{arch}");
        builder.bools(&format!("{arch}.attention.sliding_window_pattern"), &flags);
        let c = config(&builder).unwrap();
        let windowed = if own_base { 2000.0 } else { 50000.0 };
        for (layer, local) in c.layers.iter().zip(flags) {
            assert_eq!(layer.window, if local { 64 } else { 0 }, "{arch}");
            assert_eq!(layer.rope_dims, if local { 8 } else { 0 }, "{arch}");
            if local {
                assert_eq!(layer.rope_base, windowed, "{arch}");
            }
        }
    }
}

#[test]
fn phonon_is_known_by_its_name() {
    let activation = |name: &str| {
        let mut builder = base("pockettts");
        builder.string("general.name", name);
        config(&builder).unwrap().activation
    };
    assert_eq!(activation("Pocket Tts"), Activation::Gelu);
    assert_eq!(activation("phonon-31m-en"), Activation::GeluExact);
    assert_eq!(activation("Phonon 40m Fr"), Activation::GeluExact);
}

#[test]
fn quark_convolves_beside_its_windows() {
    let mut builder = base("quark");
    builder
        .u32("quark.attention.sliding_window", 256)
        .f32("quark.rope.freq_base", 4_000_000.0)
        .f32("quark.rope.scaling.attn_factor", 1.2079);
    // Neither the kernel's length nor the base of the windowed layers may be
    // missing.
    assert!(config(&builder).is_err());
    builder.u32("quark.shortconv.l_cache", 4);
    assert!(config(&builder).is_err());
    builder.f32("quark.rope.freq_base_swa", 10_000.0);
    let c = config(&builder).unwrap();
    assert_eq!(
        (c.rope, c.activation, c.conv_kernel),
        (Rope::Halves, Activation::ReluSquared, 4)
    );
    assert!(c.embedding_norm && !c.layer_norm && c.first_values);
    for (index, layer) in c.layers.iter().enumerate() {
        // Every fourth layer sees everything, at stretched positions.
        let local = index % 4 != 3;
        assert_eq!(layer.convolves(), local);
        assert_eq!(layer.mixer, Mixer::Attention);
        assert_eq!((layer.rope_factors, layer.stretched), (!local, !local));
        let (window, rope_base) = if local { (256, 1e4) } else { (0, 4e6) };
        assert_eq!((layer.window, layer.rope_base), (window, rope_base));
        // The halves of the blocks add up like an average of what came so
        // far, the embedding first.
        let before = 2.0 * index as f32 + 1.0;
        for (scales, parts) in [
            (layer.attn_scales, before + 1.0),
            (layer.ffn_scales, before + 2.0),
        ] {
            assert!((scales[0].powi(2) + scales[1].powi(2) - 1.0).abs() < 1e-6);
            assert!((scales[1] - parts.powf(-0.5)).abs() < 1e-6);
        }
    }
    // The values of the first block fit no heads of another width.
    builder.u32("quark.attention.key_length_swa", 16);
    builder.u32("quark.attention.value_length_swa", 16);
    assert!(config(&builder).is_err());
    let mut builder = base("quark");
    builder
        .u32("quark.attention.sliding_window", 256)
        .f32("quark.rope.freq_base_swa", 10_000.0)
        .u32("quark.shortconv.l_cache", 0);
    assert!(config(&builder).is_err());
}

#[test]
fn cohere2_moe_rotates_its_first_layers_and_its_windowed_ones() {
    let mut builder = base("cohere2moe");
    builder
        .u32("cohere2moe.attention.sliding_window", 64)
        .u32("cohere2moe.leading_dense_block_count", 2)
        .f32("cohere2moe.attention.layer_norm_epsilon", 1e-5);
    let c = config(&builder).unwrap();
    assert!(c.layer_norm && c.parallel);
    for (index, layer) in c.layers.iter().enumerate() {
        assert_eq!(layer.window, if index % 4 != 0 { 64 } else { 0 });
        let still = index % 4 == 0 && index >= 2;
        assert_eq!(layer.rope_dims, if still { 0 } else { 8 });
    }
    // The other epsilon means the other norm.
    builder.f32("cohere2moe.attention.layer_norm_rms_epsilon", 1e-6);
    assert!(!config(&builder).unwrap().layer_norm);
}

#[test]
fn laguna_and_step35_rotate_parts_of_heads() {
    let mut builder = base("laguna");
    builder
        .u32("laguna.attention.key_length", 16)
        .u32("laguna.rope.dimension_count", 8)
        .u32("laguna.rope.dimension_count_swa", 16)
        .u32("laguna.attention.sliding_window", 64)
        .string("laguna.rope.scaling.type", "yarn")
        .f32("laguna.rope.scaling.factor", 32.0)
        .f32("laguna.rope.freq_base", 500000.0)
        .f32("laguna.rope.freq_base_swa", 10000.0);
    let c = config(&builder).unwrap();
    for (index, layer) in c.layers.iter().enumerate() {
        let local = index % 4 != 0;
        assert_eq!(layer.rope_dims, if local { 16 } else { 8 });
        assert_eq!(layer.rope_base, if local { 10000.0 } else { 500000.0 });
        assert_eq!(layer.rope_scale, if local { 1.0 } else { 1.0 / 32.0 });
        assert_eq!(layer.stretched, !local);
    }
    assert_eq!(c.softplus_gates, 1.0);

    // Half of each head, in layers that are not windowed.
    let mut builder = base("step35");
    builder
        .u32("step35.attention.sliding_window", 64)
        .u32("step35.attention.sliding_window_pattern", 2)
        .f32("step35.swiglu_clamp_exp", 7.0);
    let c = config(&builder).unwrap();
    for (index, layer) in c.layers.iter().enumerate() {
        let local = index % 2 == 0;
        assert_eq!(layer.rope_dims, if local { 8 } else { 4 });
        assert!(matches!(
            layer.expert_activation,
            Some(Activation::SiluClamped { up: 7.0, .. })
        ));
        assert_eq!(layer.activation, None);
    }
}

#[test]
fn smallthinker_leaves_every_fourth_layer_unrotated() {
    let mut builder = base("smallthinker");
    builder
        .u32("smallthinker.expert_count", 8)
        .u32("smallthinker.expert_used_count", 2)
        .u32("smallthinker.attention.sliding_window", 64);
    let c = config(&builder).unwrap();
    for (index, layer) in c.layers.iter().enumerate() {
        let local = index % 4 != 0;
        assert_eq!(layer.window, if local { 4096 } else { 0 });
        assert_eq!(layer.rope_dims, if local { 8 } else { 0 });
    }
    let routing = c.routing.unwrap();
    assert!(routing.early && routing.normalize);
    assert_eq!(c.activation, Activation::Relu);
    // Without a window every layer rotates.
    let mut builder = base("smallthinker");
    builder.u32("smallthinker.attention.sliding_window", 0);
    let c = config(&builder).unwrap();
    let plain = |layer: &LayerSpec| layer.window == 0 && layer.rope_dims == 8;
    assert!(c.layers.iter().all(plain));
}

#[test]
fn layers_may_use_different_numbers_of_experts() {
    let with = |used: &[i32]| {
        let mut builder = base("maion-coder");
        builder
            .u32("maion-coder.expert_count", 8)
            .i32s("maion-coder.expert_used_count", used)
            .u32("maion-coder.attention.sliding_window", 64)
            .bools("maion-coder.attention.sliding_window_pattern", &[true; 12]);
        config(&builder)
    };
    let used: Vec<i32> = (0..12).map(|index| index % 4).collect();
    let c = with(&used).unwrap();
    assert_eq!(c.routing.unwrap().used, 3);
    for (layer, used) in c.layers.iter().zip(used) {
        assert_eq!(layer.experts_used, used as usize);
    }
    // Fewer numbers than layers, more experts than there are, and none.
    assert!(with(&[1; 11]).is_err());
    assert!(with(&[9; 12]).is_err());
    assert!(with(&[0; 12]).is_err());
}

#[test]
fn values_may_have_a_width_of_their_own() {
    let with = |width: u32| {
        let mut builder = base("mimo2");
        builder
            .u32("mimo2.attention.key_length", 24)
            .u32("mimo2.attention.value_length", width)
            .u32("mimo2.attention.sliding_window", 64)
            .i32s("mimo2.attention.sliding_window_pattern", &[1; 12]);
        config(&builder).unwrap()
    };
    for layer in &with(16).layers {
        let widths = (layer.kv_dim(), layer.v_dim(), layer.out_dim());
        assert_eq!(widths, (96, 64, 128));
    }
    // Values as wide as the keys have none.
    for layer in &with(24).layers {
        assert_eq!((layer.value_dim, layer.v_dim()), (0, 96));
    }
}

#[test]
fn beam_queries_grow_with_a_power_of_the_position() {
    let mut builder = base("beam");
    builder
        .u32("beam.attention.sliding_window", 64)
        .bools("beam.attention.sliding_window_pattern", &[true; 12]);
    let c = config(&builder).unwrap();
    let temperature = c.temperature.unwrap();
    for position in [0, 1, 100, 5000] {
        let expected = (1.0 + (position as f64 + 1.0) / 2048.0).powf(0.1);
        assert!((temperature.at(position) as f64 - expected).abs() < 1e-6);
    }
    // The halves of the blocks add up like an average of what came so far.
    let last = &c.layers[11];
    for (scales, half) in [(last.attn_scales, 24.0f32), (last.ffn_scales, 25.0)] {
        assert!((scales[0].powi(2) + scales[1].powi(2) - 1.0).abs() < 1e-6);
        assert!((scales[1] - half.powf(-0.5)).abs() < 1e-6);
    }
    builder.u32("beam.attention.temperature_length", 0);
    assert!(config(&builder).is_err());
}
