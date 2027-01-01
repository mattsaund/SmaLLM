//! What of a model a GPU can run.
//!
//! The lists below name every setting there is, so that a new one does not
//! compile until someone decides whether the GPU knows it. Vulkan's shaders
//! know everything that is let through. Another backend may not have some
//! of them yet, which it says through [`Backend::has`]: then the layers that
//! need them run on the CPU, as they did before Vulkan had them.
//!
//! [`Backend::has`]: crate::gpu::Backend::has

use super::mixers::{MOST_CHANNEL_STATE, MOST_STATE, MOST_TAPS, MOST_WIDTH};
use crate::gpu::Feature;
use crate::model::config::{
    Beside, Config, DeltaKind, DeltaNet, LayerSpec, Lightning, Mixer, Mla, Routing, Ssm,
};
use crate::model::head_norm::HeadNorm;
use crate::model::weights::{
    AttentionWeights, BesideWeights, ConvWeights, DeltaGates, DeltaWeights, Dense, Experts, Extras,
    FeedForward, Layer, LightningWeights, MambaWeights, MixerWeights, MlaWeights, Weights,
};

/// The most experts a layer may have on a GPU, and the most that a row may
/// go through: what the shaders that choose and sort them hold.
const MOST_EXPERTS: usize = 1024;
const MOST_USED: usize = 16;

/// The most groups that experts are chosen from (`choose.comp`).
const MOST_GROUPS: usize = 64;

/// The widest heads of attention, and the widest rows of latent attention's
/// cache, which its only head reads.
const MOST_HEAD_DIM: usize = 512;
const MOST_LATENT_WIDTH: usize = 576;

/// What is said of a layer that needs a [`Feature`] that the devices lack.
/// Metal is the only backend that lacks any.
const NOT_YET: &str = "this kind of model, with Metal";

/// The first reason that holds.
fn first(reasons: &[(bool, &'static str)]) -> Option<&'static str> {
    let reason = reasons.iter().find(|(holds, _)| *holds);
    reason.map(|(_, what)| *what)
}

/// Why no layer of a model can run on a GPU, if that is so.
pub fn model_lacks(config: &Config, weights: &Weights) -> Option<&'static str> {
    let Config {
        // Names and sizes.
        arch: _,
        name: _,
        n_vocab,
        n_ctx_train: _,
        n_embd: _,
        n_layer: _,
        layers: _,
        block_prefix: _,
        attn_out: _,
        attn_norm: _,
        ffn_norm: _,
        post_norms: _,
        required: _,
        // What the CPU does to the embeddings and to the logits.
        embedding_scale: _,
        scales_tokens: _,
        embedding_norm: _,
        unit_embeddings: _,
        learned_positions: _,
        output_embeds: _,
        masked_tokens: _,
        // Which tokens a file may leave out of its output matrix. The matrix
        // tells below whether this one does.
        scored: _,
        logit_sigmoid: _,
        pooling: _,
        diffusion: _,
        decision: _,
        // What is in the rotary tables, or in the weights. Blocks that are
        // halves are blocks without a mixer or without a network.
        halves: _,
        rope_sections: _,
        rope_interleaved: _,
        // Folded into the gains of the norms.
        realtime_delay: _,
        // What rows of media bring to blocks joins their output there too.
        // Those of blocks with experts for them are read on the CPU alone
        // (`Model::reads_media_on`).
        deepstack: _,
        deepstack_map: _,
        spatial_rope: _,
        visual_experts: _,
        rope_attn_factor: _,
        long_context_after: _,
        yarn: _,
        learned_gains: _,
        pre_norms: _,
        unit_qk: _,
        qk_norms: _,
        ungated: _,
        routing: _,
        // What the shaders know.
        norm_eps: _,
        post_norm_eps: _,
        rope: _,
        activation: _,
        logit_softcap: _,
        logit_scale: _,
        value_norm: _,
        residual_scale: _,
        attention_softcap: _,
        layer_norm: _,
        norm_after_rotation: _,
        clamp_qkv: _,
        temperature: _,
        chunked: _,
        causal: _,
        parallel: _,
        norm_residual: _,
        // What they do not.
        windows_look_back,
        centered_conv,
        inner_eps,
        residual_group,
        draft,
        embedding_skips,
        unit_heads,
        conv_kernel: _,
        per_layer_embd: _,
        // Each layer says whether its devices know it.
        alibi: _,
        post_gain_first,
        unit_post_norm,
        norm_groups,
        softplus_gates,
        own_value_eps: _,
        value_routing,
        altup,
        experts_beside,
        first_values,
        rwkv,
        inkling,
        hyper,
        indexer,
        compress,
        hash_layers,
        slots,
        engram,
        metis,
        passes,
        switch,
        cca,
        cross,
    } = config;
    let Weights {
        token_embd: _,
        output,
        output_norm: _,
        positions: _,
        head: _,
        rope_factors: _,
        rope_factors_long: _,
        layers,
        // Made by the device that runs the first layer, or by the CPU. The
        // layers that read them say whether the device can.
        per_layer_inputs,
        altup: _,
        embd_norm: _,
        inkling: _,
        extras,
    } = weights;
    let Extras {
        low_state: _,
        value_embd,
        embd_scale: _,
        metis: _,
        hyper: _,
        engram: _,
        cross: _,
        decision: _,
        residuals: _,
        draft: _,
    } = extras;
    first(&[
        (config.n_embd % 4 != 0, "rows of this width"),
        (draft.is_some(), "draft models"),
        (output.rows < *n_vocab, "scores of some tokens"),
        (inner_eps.is_some(), "its norms inside of attention"),
        (
            *windows_look_back && !config.causal,
            "windows that look back where other layers look both ways",
        ),
        (
            *centered_conv,
            "convolutions that read what comes after a token",
        ),
        (*embedding_skips, "embeddings that join every block"),
        (*unit_heads, "norms of what heads put out"),
        (*post_gain_first, "gains before norms"),
        (*unit_post_norm, "norms without gains after blocks"),
        (*norm_groups > 1, "norms over parts of a row"),
        (*softplus_gates != 0.0, "its gates of attention"),
        (value_routing.is_some(), "experts for values"),
        (value_embd.is_some(), "embeddings that join values"),
        (
            hyper.is_some() || *residual_group > 0,
            "several residual streams",
        ),
        (
            *altup && (weights.altup.is_none() || config.n_embd % 32 != 0),
            "several residual streams of this width",
        ),
        (*experts_beside, "experts beside the network"),
        (*first_values, "values from the first block"),
        (
            per_layer_inputs.is_some() && config.per_layer_embd % 32 != 0,
            "inputs per layer of this width",
        ),
        (rwkv.is_some(), "RWKV"),
        (inkling.is_some() || metis.is_some(), "its kind of blocks"),
        (
            indexer.is_some() || compress.is_some() || !slots.is_empty(),
            "sparse attention",
        ),
        (*hash_layers > 0, "experts by token"),
        (engram.is_some(), "tables of n-grams"),
        (passes.is_some(), "blocks that run several times"),
        (switch.is_some(), "adapters that are part of the model"),
        (*cca, "convolved keys"),
        (cross.is_some(), "encoders"),
        (layers.is_empty(), "its kind of blocks"),
    ])
}

/// Why a layer cannot run on a GPU, if that is so. `has` says whether the
/// devices all have a [`Feature`].
pub fn layer_lacks(
    config: &Config,
    layer: &Layer,
    spec: &LayerSpec,
    has: &dyn Fn(Feature) -> bool,
) -> Option<&'static str> {
    let LayerSpec {
        mixer,
        beside,
        n_head: _,
        n_head_kv: _,
        head_dim,
        value_dim,
        rope_dims: _,
        rope_base: _,
        rope_scale: _,
        rope_factors: _,
        stretched: _,
        window: _,
        kv_source: _,
        taps,
        attention_scale: _,
        bare: _,
        sparsity,
        activation: _,
        expert_activation: _,
        experts_used: _,
        mla,
        index,
        block_rows,
        pool_floats,
        attn_scales,
        ffn_scales,
        n_ff: _,
        n_ff_expert: _,
    } = spec;
    let Layer {
        attn_norm: _,
        mixer: weights,
        beside: beside_weights,
        attn_post_norm,
        ffn_norm: _,
        ffn,
        ffn_post_norm: _,
        experts_beside,
        joins,
        taps: _,
        per_layer,
        output_scale,
        // Only rows of media read them, and those are refused then.
        visual: _,
    } = layer;
    let recurrent = !matches!(mixer, Mixer::Attention | Mixer::None) || beside.is_some();
    let attends = *mixer == Mixer::Attention;
    let dense = matches!(ffn, FeedForward::Dense(_));
    // What only Gemma 4 and Gemma 3n have.
    let gemma = per_layer.is_some()
        || output_scale.is_some()
        || *sparsity != 0.0
        || config.altup
        || (attends && mla.is_none() && *head_dim > 256);
    let lacks = first(&[
        (gemma && !has(Feature::Gemma), NOT_YET),
        (config.alibi != 0.0 && !has(Feature::Alibi), NOT_YET),
        (
            recurrent && config.parallel,
            "networks beside recurrent blocks",
        ),
        (
            matches!(mixer, Mixer::Linear | Mixer::Rwkv6 | Mixer::Rwkv7),
            "its kind of blocks",
        ),
        (
            beside.is_some() && attn_post_norm.is_some(),
            "norms after blocks beside attention",
        ),
        (
            *beside == Some(Beside::ShortConv),
            "convolutions beside attention",
        ),
        (*pool_floats > 0, "blocks that keep more than their mixer"),
        (
            attends && mla.is_none() && *head_dim > MOST_HEAD_DIM,
            "heads this wide",
        ),
        (
            attends && mla.is_none() && *value_dim != 0 && value_dim != head_dim,
            "values of another width than keys",
        ),
        (!taps.is_empty(), "blocks that read several others"),
        (
            *sparsity != 0.0 && !(dense && spec.n_ff % 4 == 0),
            "sparse gates",
        ),
        (mla.is_some() && !has(Feature::Latent), NOT_YET),
        (index.is_some() || block_rows.is_some(), "sparse attention"),
        (
            *attn_scales != [1.0; 2] || *ffn_scales != [1.0; 2],
            "scales of its halves",
        ),
        (joins.is_some(), "scales of its halves"),
        (experts_beside.is_some(), "experts beside the network"),
        // A block's own input follows its network, and the hidden state is
        // scaled as that network's output or the input joins it.
        (
            per_layer.is_some() && !(attends && dense),
            "inputs per layer",
        ),
        (output_scale.is_some() && !dense, "scales of blocks"),
    ]);
    if lacks.is_some() {
        return lacks;
    }
    let lacks = match (weights, *mixer) {
        (MixerWeights::Attention(w), _) => attention_lacks(config, w, spec),
        (MixerWeights::Mla(w), _) => latent_lacks(w, spec),
        (MixerWeights::ShortConv(w), _) => conv_lacks(config, w),
        (MixerWeights::Mamba(w), Mixer::Mamba(ssm)) => mamba_lacks(&ssm, w),
        (MixerWeights::Delta(w), Mixer::DeltaNet(shape)) => delta_lacks(&shape, w),
        (MixerWeights::Lightning(w), Mixer::Lightning(shape)) => lightning_lacks(&shape, w),
        (MixerWeights::None, _) => None,
        _ => Some("its kind of blocks"),
    };
    if lacks.is_some() {
        return lacks;
    }
    if let (Some(BesideWeights::Mamba(w)), Some(Beside::Mamba(ssm))) = (beside_weights, beside) {
        if let Some(lacks) = mamba_lacks(ssm, w) {
            return Some(lacks);
        }
    }
    match ffn {
        FeedForward::Dense(dense) => dense_lacks(dense),
        FeedForward::Experts(experts) => experts_lack(config, experts, spec, has),
        FeedForward::None => None,
        FeedForward::ChannelMix(_) => Some("RWKV"),
    }
}

fn dense_lacks(dense: &Dense) -> Option<&'static str> {
    let Dense {
        gate: _,
        up: _,
        down: _,
        sub_norm,
        divisors,
        switched,
    } = dense;
    first(&[
        (sub_norm.is_some(), "norms inside of blocks"),
        (divisors.is_some(), "divisors inside of blocks"),
        (switched.is_some(), "adapters that are part of the model"),
    ])
}

/// Why a mixture of experts cannot run on a GPU, if that is so. The shaders
/// choose experts by a softmax, a sigmoid or a softplus of the scores, with
/// a choice bias, weights that are normalized or scaled or multiply what the
/// experts read, a network that every row goes through, and biases of each
/// expert's projections. Vulkan's also choose them by the scores as they
/// come, and from the best groups only.
fn experts_lack(
    config: &Config,
    w: &Experts,
    spec: &LayerSpec,
    has: &dyn Fn(Feature) -> bool,
) -> Option<&'static str> {
    let Some(routing) = config.routing else {
        return Some("experts without a router");
    };
    let Routing {
        count: _,
        used: _,
        gating: _,
        normalize: _,
        sum_eps: _,
        scale: _,
        weigh_inputs: _,
        groups,
        groups_used,
        by_scores,
        early,
        normed,
        shared_scale: _,
        chunks: second,
    } = routing;
    let Experts {
        router: _,
        depth,
        choice_bias: _,
        // Rows of media are refused on a GPU for experts with it.
        media_bias: _,
        by_token,
        gate: _,
        up: _,
        down: _,
        biases: _,
        scales,
        shared,
        latent,
        post_norm,
        shared_norm,
        chunks,
    } = w;
    let shared_lacks = shared.as_ref().and_then(|(dense, _)| dense_lacks(dense));
    first(&[
        (shared_lacks.is_some(), shared_lacks.unwrap_or("")),
        (depth.is_some(), "routers that pass a state on"),
        (by_token.is_some(), "experts by token"),
        (latent.is_some(), "experts in a latent space"),
        (
            post_norm.is_some() || shared_norm.is_some(),
            "norms of what experts put out",
        ),
        (
            chunks.is_some() || second.is_some(),
            "a second mixture of experts",
        ),
        (scales.iter().any(Option::is_some), "scales of experts"),
        ((groups > 1 || by_scores) && !has(Feature::Routing), NOT_YET),
        (
            groups > 1
                && (groups > MOST_GROUPS
                    || w.count() != routing.count
                    || w.count() % groups != 0
                    || groups_used > groups),
            "experts chosen in groups of this kind",
        ),
        (early, "routers that read the block's input"),
        (normed, "routers with a norm of their own"),
        (config.parallel, "experts beside attention"),
        (
            w.count() > MOST_EXPERTS || spec.experts_used > MOST_USED || spec.experts_used == 0,
            "so many experts",
        ),
    ])
}

/// Why a short convolution cannot run on a GPU.
fn conv_lacks(config: &Config, w: &ConvWeights) -> Option<&'static str> {
    let ConvWeights {
        b,
        c,
        x,
        kernel: _,
        out_proj: _,
    } = w;
    // The three maps are rows of one matrix, in this order.
    let parts = [b, c, x];
    let together = parts.iter().enumerate().all(|(index, part)| {
        part.matrix.offset == b.matrix.offset
            && part.first_row == b.first_row + index * config.n_embd
            && part.bias.is_none()
    });
    first(&[
        (config.conv_kernel > MOST_TAPS, "convolutions this long"),
        (!together, "convolutions of their own layout"),
    ])
}

/// Why a Mamba block cannot run on a GPU.
fn mamba_lacks(ssm: &Ssm, w: &MambaWeights) -> Option<&'static str> {
    let Ssm {
        mamba2,
        inner,
        state,
        conv_kernel,
        dt_rank: _,
        groups,
        dt_b_c_norm: _,
        plamo_heads,
    } = ssm;
    let MambaWeights {
        z,
        x,
        conv: _,
        conv_bias: _,
        low_rank,
        dt: _,
        a: _,
        d: _,
        norm: _,
        norm_eps,
        out: _,
    } = w;
    let per_channel = !ssm.decays_by_head();
    // The input projection is one matrix, which yields the gate and the
    // signal, and in Mamba 2 the time steps. Mamba 1 and PLaMo 2 project the
    // signal to the time steps, B and C with one more, where C follows B.
    let together = z.matrix.offset == x.matrix.offset && z.first_row.min(x.first_row) == 0;
    let low = match low_rank {
        Some(low) => {
            let one = [&low.b, &low.c]
                .iter()
                .all(|part| part.matrix.offset == low.dt.matrix.offset);
            !*mamba2 && one && low.c.first_row == low.b.first_row + state
        }
        None => *mamba2,
    };
    // PLaMo 2's gates and signals take turns, head by head.
    let turns = *plamo_heads == 0 || (z.first_row == 0 && x.first_row == 0);
    first(&[
        (*conv_kernel > MOST_TAPS, "convolutions this long"),
        (
            *state > MOST_STATE || (per_channel && *state > MOST_CHANNEL_STATE),
            "Mamba blocks with this much state",
        ),
        (norm_eps.is_some(), "norms of their own in Mamba blocks"),
        // Shaders take groups of four channels, and of four elements of the
        // state, B and C. Metal's scan of many rows holds at most 16 such
        // groups of a channel's state in each thread.
        (
            inner % 4 != 0 || (inner / groups) % 4 != 0 || state % 4 != 0,
            "Mamba blocks of this width",
        ),
        (
            !together || !low || !turns,
            "Mamba blocks of their own layout",
        ),
    ])
}

/// Why a delta net cannot run on a GPU.
fn delta_lacks(shape: &DeltaNet, w: &DeltaWeights) -> Option<&'static str> {
    let DeltaNet {
        heads,
        key_heads,
        grouped: _,
        width,
        conv_kernel,
        rank: _,
        unit_eps: _,
        sigmoid: _,
        value_width: _,
        kind,
    } = shape;
    let DeltaWeights {
        inputs,
        z,
        gates,
        alpha_bias: _,
        write,
        rates: _,
        conv_bias: _,
        norm: _,
        out: _,
    } = w;
    let factored = match gates {
        DeltaGates::Apart(_, alpha) => alpha.down.is_some(),
        DeltaGates::Grouped(_) => false,
    };
    let kimi = matches!(kind, DeltaKind::Kimi { .. });
    let products = matches!(kind, DeltaKind::Products { .. });
    first(&[
        (products, "delta products"),
        (
            *width > MOST_WIDTH || width % 4 != 0,
            "delta nets with heads this wide",
        ),
        (*conv_kernel > MOST_TAPS, "convolutions this long"),
        (heads % key_heads != 0, "delta nets of their own layout"),
        (
            kimi || inputs.len() != 1 || factored || z.down.is_some() || write.is_some(),
            "Kimi's delta attention",
        ),
    ])
}

/// Why lightning attention cannot run on a GPU. Its shaders are those of
/// the delta nets.
fn lightning_lacks(shape: &Lightning, w: &LightningWeights) -> Option<&'static str> {
    let Lightning { heads: _, width } = shape;
    let LightningWeights {
        qkv: _,
        gate: _,
        norm: _,
        out: _,
        decays: _,
    } = w;
    first(&[(
        *width > MOST_WIDTH || width % 4 != 0,
        "lightning attention with heads this wide",
    )])
}

/// Why latent attention cannot run on a GPU. Its shaders take the parts of
/// a head in groups of four, and its products groups of 32.
fn latent_lacks(w: &MlaWeights, spec: &LayerSpec) -> Option<&'static str> {
    let MlaWeights {
        q_a,
        q: _,
        kv_a: _,
        k_norm: _,
        growth,
        absorb: _,
        values: _,
        gate,
        sinks,
        indexer,
        out: _,
    } = w;
    let Some(Mla {
        kv_rank,
        nope_dims,
        shared_dims,
        value_dims,
    }) = spec.mla
    else {
        return Some("its kind of blocks");
    };
    let (heads, width) = (spec.n_head, spec.head_dim);
    let compressed = q_a.as_ref().map_or(0, |(linear, _)| linear.rows);
    first(&[
        (indexer.is_some(), "sparse attention"),
        (gate.is_some(), "gates of latent attention"),
        (sinks.is_some(), "sinks of latent attention"),
        (growth.is_some(), "queries that grow with the position"),
        (width > MOST_LATENT_WIDTH, "latent attention this wide"),
        (
            nope_dims % 32 != 0
                || kv_rank % 32 != 0
                || shared_dims % 4 != 0
                || compressed % 4 != 0
                || (heads * width) % 32 != 0
                || (heads * value_dims) % 32 != 0,
            "latent attention of this shape",
        ),
    ])
}

fn attention_lacks(
    config: &Config,
    w: &AttentionWeights,
    spec: &LayerSpec,
) -> Option<&'static str> {
    let AttentionWeights {
        q,
        kv: _,
        q_norm,
        k_norm,
        gate,
        sub_norm,
        sinks: _,
        values,
        own_value,
        out: _,
        indexer,
        switched,
    } = w;
    let odd = |norm: &Option<HeadNorm>, heads: usize| {
        norm.as_ref().is_some_and(|norm| {
            let all = heads * spec.head_dim;
            // The gains of a norm over all heads come before the rotation.
            let whole = norm.width == all && !config.norm_after_rotation;
            let usual = norm.width == spec.head_dim || whole;
            !usual || norm.layer_eps.is_some() || !norm.bias.is_empty()
        })
    };
    first(&[
        // Gates that follow each head's query are taken apart.
        (
            gate.is_none() && q.rows != spec.q_dim() && q.rows != 2 * spec.q_dim(),
            "gates among the queries",
        ),
        (
            odd(q_norm, spec.n_head) || odd(k_norm, spec.n_head_kv),
            "its norms of queries and keys",
        ),
        (sub_norm.is_some(), "norms inside of blocks"),
        (values.is_some(), "values that are more than a projection"),
        (own_value.is_some(), "what heads lose along their values"),
        (indexer.is_some(), "sparse attention"),
        (switched.is_some(), "adapters that are part of the model"),
    ])
}
