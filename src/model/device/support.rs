//! What of a model a GPU can run.
//!
//! The lists below name every setting there is, so that a new one does not
//! compile until someone decides whether the GPU knows it.

use crate::model::config::{Config, LayerSpec, Mixer, Scored};
use crate::model::head_norm::HeadNorm;
use crate::model::weights::{
    AttentionWeights, Dense, Extras, FeedForward, Layer, MixerWeights, Weights,
};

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
        n_vocab: _,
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
        logit_sigmoid: _,
        pooling: _,
        diffusion: _,
        decision: _,
        // What is in the rotary tables, or in the weights.
        rope_sections: _,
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
        // What they do not.
        inner_eps,
        scored,
        residual_group,
        draft,
        embedding_skips,
        unit_heads,
        conv_kernel: _,
        per_layer_embd: _,
        norm_residual,
        alibi,
        post_gain_first,
        unit_post_norm,
        norm_groups,
        softplus_gates,
        own_value_eps: _,
        value_routing,
        altup,
        halves,
        experts_beside,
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
        t5,
    } = config;
    let Weights {
        token_embd: _,
        output: _,
        output_norm: _,
        positions: _,
        head: _,
        rope_factors: _,
        rope_factors_long: _,
        layers,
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
        t5: _,
        decision: _,
        residuals: _,
        draft: _,
    } = extras;
    first(&[
        (draft.is_some(), "draft models"),
        (*scored != Scored::All, "scores of some tokens"),
        (inner_eps.is_some(), "its norms inside of attention"),
        (*embedding_skips, "embeddings that join every block"),
        (*unit_heads, "norms of what heads put out"),
        (norm_residual.is_some(), "residuals that are normalized"),
        (*alibi != 0.0, "attention by distance"),
        (*post_gain_first, "gains before norms"),
        (*unit_post_norm, "norms without gains after blocks"),
        (*norm_groups > 1, "norms over parts of a row"),
        (*softplus_gates != 0.0, "its gates of attention"),
        (value_routing.is_some(), "experts for values"),
        (value_embd.is_some(), "embeddings that join values"),
        (
            *altup || hyper.is_some() || *residual_group > 0,
            "several residual streams",
        ),
        (*halves, "blocks that are half ones"),
        (*experts_beside, "experts beside the network"),
        (per_layer_inputs.is_some(), "inputs per layer"),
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
        (t5.is_some(), "encoders"),
        (layers.is_empty(), "its kind of blocks"),
    ])
}

/// Why a layer cannot run on a GPU, if that is so.
pub fn layer_lacks(config: &Config, layer: &Layer, spec: &LayerSpec) -> Option<&'static str> {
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
        bare,
        sparsity,
        activation: _,
        expert_activation: _,
        experts_used: _,
        mla,
        index,
        block_rows,
        pool_floats: _,
        attn_scales,
        ffn_scales,
        n_ff: _,
        n_ff_expert: _,
    } = spec;
    let Layer {
        attn_norm: _,
        mixer: weights,
        beside: _,
        attn_post_norm: _,
        ffn_norm: _,
        ffn,
        ffn_post_norm: _,
        experts_beside,
        joins,
        taps: _,
        per_layer,
        output_scale,
    } = layer;
    let lacks = first(&[
        (*mixer != Mixer::Attention, "blocks other than attention"),
        (beside.is_some(), "blocks beside attention"),
        (*head_dim > 256, "heads this wide"),
        (
            *value_dim != 0 && value_dim != head_dim,
            "values of another width than keys",
        ),
        (!taps.is_empty(), "blocks that read several others"),
        (*bare, "blocks without a network"),
        (*sparsity != 0.0, "sparse gates"),
        (mla.is_some(), "latent attention"),
        (index.is_some() || block_rows.is_some(), "sparse attention"),
        (
            *attn_scales != [1.0; 2] || *ffn_scales != [1.0; 2],
            "scales of its halves",
        ),
        (joins.is_some(), "scales of its halves"),
        (experts_beside.is_some(), "experts beside the network"),
        (per_layer.is_some(), "inputs per layer"),
        (output_scale.is_some(), "scales of blocks"),
    ]);
    if lacks.is_some() {
        return lacks;
    }
    let MixerWeights::Attention(w) = weights else {
        return Some("blocks other than attention");
    };
    if let Some(lacks) = attention_lacks(config, w, spec) {
        return Some(lacks);
    }
    match ffn {
        FeedForward::Dense(dense) => {
            let Dense {
                gate: _,
                up: _,
                down: _,
                sub_norm,
                divisors,
                switched,
            } = &**dense;
            first(&[
                (sub_norm.is_some(), "norms inside of blocks"),
                (divisors.is_some(), "divisors inside of blocks"),
                (switched.is_some(), "adapters that are part of the model"),
            ])
        }
        FeedForward::Experts(_) => Some("experts"),
        FeedForward::None => Some("blocks without a network"),
        FeedForward::ChannelMix(_) => Some("RWKV"),
    }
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
        (
            gate.is_none() && q.rows != spec.q_dim(),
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
