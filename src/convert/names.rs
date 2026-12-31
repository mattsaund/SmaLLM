//! What a tensor is called in a GGUF file.
//!
//! Hugging Face's library names a tensor after the place that it has in its code,
//! such as `model.layers.3.self_attn.q_proj.weight`. GGUF has one name for each
//! purpose, `blk.3.attn_q.weight`.

use super::family::Kind;
use super::settings::Settings;

/// Names outside of the layers.
const OUTSIDE: [(&str, &str); 24] = [
    ("model.embed_tokens", "token_embd"),
    ("embed_tokens", "token_embd"),
    ("transformer.wte", "token_embd"),
    ("wte", "token_embd"),
    ("gpt_neox.embed_in", "token_embd"),
    ("transformer.wpe", "position_embd"),
    ("wpe", "position_embd"),
    ("backbone.embeddings", "token_embd"),
    ("backbone.embedding", "token_embd"),
    ("model.norm", "output_norm"),
    ("norm", "output_norm"),
    ("model.final_layernorm", "output_norm"),
    ("transformer.ln_f", "output_norm"),
    ("ln_f", "output_norm"),
    ("gpt_neox.final_layer_norm", "output_norm"),
    ("backbone.norm_f", "output_norm"),
    ("model.embedding_norm", "token_embd_norm"),
    ("lm_head", "output"),
    ("embed_out", "output"),
    // Gemma 3n and 4 have a second table of tokens, with something for each layer.
    ("model.embed_tokens_per_layer", "per_layer_token_embd"),
    ("model.per_layer_model_projection", "per_layer_model_proj"),
    ("model.per_layer_projection_norm", "per_layer_proj_norm"),
    ("model.altup_projections", "altup_proj"),
    ("model.altup_unembed_projections", "altup_unembd_proj"),
];

/// Names in a layer, after its number.
const IN_LAYER: [(&str, &str); 112] = [
    ("input_layernorm", "attn_norm"),
    ("operator_norm", "attn_norm"),
    ("attention_layernorm", "attn_norm"),
    ("ln_1", "attn_norm"),
    ("norm", "attn_norm"),
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.qkv_proj", "attn_qkv"),
    ("self_attn.o_proj", "attn_output"),
    ("self_attn.out_proj", "attn_output"),
    ("self_attn.dense", "attn_output"),
    ("self_attn.q_norm", "attn_q_norm"),
    ("self_attn.k_norm", "attn_k_norm"),
    ("self_attn.q_layernorm", "attn_q_norm"),
    ("self_attn.k_layernorm", "attn_k_norm"),
    ("self_attn.query_layernorm", "attn_q_norm"),
    ("self_attn.key_layernorm", "attn_k_norm"),
    ("self_attn.gate_proj", "attn_gate"),
    ("self_attn.sinks", "attn_sinks"),
    ("self_attn.q_a_proj", "attn_q_a"),
    ("self_attn.q_a_layernorm", "attn_q_a_norm"),
    ("self_attn.q_b_proj", "attn_q_b"),
    ("self_attn.kv_a_proj_with_mqa", "attn_kv_a_mqa"),
    ("self_attn.kv_a_layernorm", "attn_kv_a_norm"),
    ("attn.c_attn", "attn_qkv"),
    ("attn.c_proj", "attn_output"),
    ("attention.query_key_value", "attn_qkv"),
    ("attention.dense", "attn_output"),
    ("attn.attention.q_proj", "attn_q"),
    ("attn.attention.k_proj", "attn_k"),
    ("attn.attention.v_proj", "attn_v"),
    ("attn.attention.out_proj", "attn_output"),
    ("post_self_attn_layernorm", "post_attention_norm"),
    ("post_operator_norm", "post_attention_norm"),
    ("post_attention_layernorm", "ffn_norm"),
    ("pre_feedforward_layernorm", "ffn_norm"),
    ("feedforward_layernorm", "ffn_norm"),
    ("pre_ff_layernorm", "ffn_norm"),
    ("ffn_norm", "ffn_norm"),
    ("ln_2", "ffn_norm"),
    ("post_feedforward_layernorm", "post_ffw_norm"),
    ("post_mlp_layernorm", "post_ffw_norm"),
    ("post_ffn_norm", "post_ffw_norm"),
    ("pre_feedforward_layernorm_2", "pre_ffw_norm_2"),
    ("post_feedforward_layernorm_1", "post_ffw_norm_1"),
    ("post_feedforward_layernorm_2", "post_ffw_norm_2"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.gate_up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
    ("mlp.fc1", "ffn_up"),
    ("mlp.fc2", "ffn_down"),
    ("mlp.c_fc", "ffn_up"),
    ("mlp.c_proj", "ffn_down"),
    ("mlp.c_fc_0", "ffn_gate"),
    ("mlp.c_fc_1", "ffn_up"),
    ("mlp.dense_h_to_4h", "ffn_up"),
    ("mlp.dense_4h_to_h", "ffn_down"),
    ("feed_forward.gate_proj", "ffn_gate"),
    ("feed_forward.up_proj", "ffn_up"),
    ("feed_forward.down_proj", "ffn_down"),
    ("feed_forward.w1", "ffn_gate"),
    ("feed_forward.w2", "ffn_down"),
    ("feed_forward.w3", "ffn_up"),
    ("conv.conv", "shortconv.conv"),
    ("conv.in_proj", "shortconv.in_proj"),
    ("conv.out_proj", "shortconv.out_proj"),
    ("mlp.gate", "ffn_gate_inp"),
    ("mlp.router", "ffn_gate_inp"),
    ("router.proj", "ffn_gate_inp"),
    ("feed_forward.gate", "ffn_gate_inp"),
    ("feed_forward.expert_bias", "exp_probs_b"),
    ("mlp.gate.e_score_correction", "exp_probs_b"),
    ("mlp.moe_statics.e_score_correction", "exp_probs_b"),
    ("block_sparse_moe.gate", "ffn_gate_inp"),
    ("block_sparse_moe.router.layer", "ffn_gate_inp"),
    ("mlp.experts.gate_proj", "ffn_gate_exps"),
    ("mlp.experts.up_proj", "ffn_up_exps"),
    ("mlp.experts.down_proj", "ffn_down_exps"),
    ("experts.gate_up_proj", "ffn_gate_up_exps"),
    ("experts.down_proj", "ffn_down_exps"),
    ("block_sparse_moe.experts.w1", "ffn_gate_exps"),
    ("block_sparse_moe.experts.w2", "ffn_down_exps"),
    ("block_sparse_moe.experts.w3", "ffn_up_exps"),
    ("block_sparse_moe.output_linear", "ffn_down_exps"),
    ("shared_mlp.output_linear", "ffn_down_shexp"),
    ("mlp.shared_expert.gate_proj", "ffn_gate_shexp"),
    ("mlp.shared_expert.up_proj", "ffn_up_shexp"),
    ("mlp.shared_expert.down_proj", "ffn_down_shexp"),
    ("mlp.shared_expert_gate", "ffn_gate_inp_shexp"),
    ("mlp.shared_experts.gate_proj", "ffn_gate_shexp"),
    ("mlp.shared_experts.up_proj", "ffn_up_shexp"),
    ("mlp.shared_experts.down_proj", "ffn_down_shexp"),
    // What Gemma 3n and 4 add to a layer for each token.
    ("per_layer_input_gate", "inp_gate"),
    ("per_layer_projection", "proj"),
    ("post_per_layer_input_norm", "post_norm"),
    ("layer_scalar", "layer_output_scale"),
    ("altup.correction_coefs", "altup_correct_coef"),
    ("altup.correct_output_scale", "altup_correct_scale"),
    ("altup.prediction_coefs", "altup_predict_coef"),
    ("altup.modality_router", "altup_router"),
    ("altup.router_norm", "altup_router_norm"),
    ("laurel.linear_left", "laurel_l"),
    ("laurel.linear_right", "laurel_r"),
    ("laurel.post_laurel_norm", "laurel_post_norm"),
    // Layers that guess the tokens after the next one.
    ("eh_proj", "nextn.eh_proj"),
    ("enorm", "nextn.enorm"),
    ("hnorm", "nextn.hnorm"),
    ("embed_tokens", "nextn.embed_tokens"),
    ("shared_head.norm", "nextn.shared_head_norm"),
    ("shared_head.head", "nextn.shared_head_head"),
];

/// Names in the recurrent part of a layer, which the library calls `mixer`, `mamba` or
/// `linear_attn`. A Nemotron-H calls everything `mixer`.
const IN_RECURRENT: [(&str, &str); 25] = [
    ("in_proj", "ssm_in"),
    ("conv1d", "ssm_conv1d"),
    ("x_proj", "ssm_x"),
    ("dt_proj", "ssm_dt"),
    ("A_log", "ssm_a"),
    ("D", "ssm_d"),
    ("norm", "ssm_norm"),
    ("out_proj", "ssm_out"),
    ("in_proj_qkv", "attn_qkv"),
    ("in_proj_z", "attn_gate"),
    ("in_proj_b", "ssm_beta"),
    ("in_proj_a", "ssm_alpha"),
    ("in_proj_ba", "ssm_ba"),
    ("q_proj", "attn_q"),
    ("k_proj", "attn_k"),
    ("v_proj", "attn_v"),
    ("o_proj", "attn_output"),
    ("up_proj", "ffn_up"),
    ("down_proj", "ffn_down"),
    ("gate", "ffn_gate_inp"),
    ("gate.e_score_correction", "exp_probs_b"),
    ("shared_experts.up_proj", "ffn_up_shexp"),
    ("shared_experts.down_proj", "ffn_down_shexp"),
    ("fc1_latent_proj", "ffn_latent_down"),
    ("fc2_latent_proj", "ffn_latent_up"),
];

/// The GGUF name of the tensor `name` in the model with these settings. `None` for one
/// that no rule knows.
pub fn gguf_name(settings: &Settings, name: &str) -> Option<String> {
    let find = |table: &[(&str, &'static str)], name: &str| {
        let entry = table.iter().find(|(theirs, _)| *theirs == name);
        entry.map(|(_, ours)| *ours)
    };
    let (stem, ending) = ending_of(name);
    let kind = settings.family.kind;
    let Some((layer, place)) = layer_of(stem) else {
        return match stem {
            // An LFM2 has it before its layers, an LFM3 after them.
            "model.embedding_norm" if kind == Kind::Lfm3 => Some(format!("output_norm{ending}")),
            _ => Some(format!("{}{ending}", find(&OUTSIDE, stem)?)),
        };
    };
    let ours = match place {
        "post_attention_layernorm" if kind.has_norm_after_attention() => "post_attention_norm",
        "shared_mlp.output_linear" if settings.experts() == 0 => "ffn_down",
        // This one has no ending there.
        "pre_ff_layernorm" if kind == Kind::FalconH1 => {
            return Some(format!("blk.{layer}.ffn_norm"));
        }
        // What the scores of the experts and their outputs are multiplied with.
        "router.scale" => return Some(format!("blk.{layer}.ffn_gate_inp.scale")),
        "router.per_expert_scale" => return Some(format!("blk.{layer}.ffn_down_exps.scale")),
        _ => match place.split_once('.') {
            Some(("mixer" | "mamba" | "linear_attn", place)) => find(&IN_RECURRENT, place)?,
            _ => find(&IN_LAYER, place)?,
        },
    };
    Some(format!("blk.{layer}.{ours}{ending}"))
}

/// Parts a name from the `.weight` or `.bias` at its end.
fn ending_of(name: &str) -> (&str, &str) {
    let ending = [".weight", ".bias"]
        .into_iter()
        .find(|ending| name.ends_with(ending))
        .unwrap_or("");
    name.split_at(name.len() - ending.len())
}

/// The number of the layer that a tensor belongs to, and its place in there.
pub fn layer_of(name: &str) -> Option<(usize, &str)> {
    let inside = [
        "model.layers.",
        "layers.",
        "transformer.h.",
        "h.",
        "backbone.layers.",
        "gpt_neox.layers.",
    ]
    .iter()
    .find_map(|start| name.strip_prefix(start))?;
    let (layer, place) = inside.split_once('.')?;
    Some((layer.parse().ok()?, place))
}
