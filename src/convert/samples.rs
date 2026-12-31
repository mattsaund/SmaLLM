//! The small models that the tests convert.
//!
//! They are folders as Hugging Face has them, with the settings of real models in small
//! sizes, and random weights. The names of the tensors are those of the real ones too.
//!
//! They share a few vocabularies. One is a `tokenizer.model` with a few pieces. Another
//! is `tests/golden/convert-bpe.json`, a part of the one of SmolLM2 (Apache License 2.0):
//! the tokens and the pairs that split the text by which llama.cpp recognizes a
//! vocabulary. They have their old numbers, so it is recognized like the whole one.

use std::path::Path;

use super::without_infinities;
use crate::json::Json;
use crate::tensor::f16::f32_to_f16;
use crate::testing::Rng;

/// A model that is made for the test.
pub struct Model {
    /// The name of its folder, from which much is read.
    pub name: &'static str,
    /// Whether its vocabulary is a `tokenizer.model`.
    has_pieces: bool,
    /// What its weights are stored as, and in how many files.
    ty: &'static str,
    files: usize,
    /// Its settings beside [`USUAL`]. Those after a slash are the ones of its part for
    /// text, and the usual ones belong there too. One without a value is left out.
    settings: &'static str,
    /// Its tensors, see [`Model::tensors`].
    tensors: &'static [&'static str],
    /// Its model card.
    readme: &'static str,
}

/// Settings that all of them have if they do not say otherwise.
const USUAL: &str = "hidden_size=16 intermediate_size=24 num_attention_heads=4 \
                     num_hidden_layers=2 vocab_size=49152 max_position_embeddings=2048 \
                     rms_norm_eps=1e-5 rope_theta=10000.0 tie_word_embeddings=true";

const ENDS: &str = "model.embed_tokens.weight V.H, model.norm.weight H";
const HEAD: &str = "lm_head.weight V.H";
const NORMS: &str = ".input_layernorm.weight H, .post_attention_layernorm.weight H";
const NORMS_AROUND: &str = ".pre_feedforward_layernorm.weight H, \
                            .post_feedforward_layernorm.weight H";
const ATTENTION: &str = ".self_attn.q_proj.weight Q.H, .self_attn.k_proj.weight K.H, \
                         .self_attn.v_proj.weight K.H, .self_attn.o_proj.weight H.Q";
const BIASES: &str = ".self_attn.q_proj.bias Q, .self_attn.k_proj.bias K, \
                      .self_attn.v_proj.bias K";
const NORMS_OF_HEADS: &str = ".self_attn.q_norm.weight P, .self_attn.k_norm.weight P";
const NORMS_OF_ALL_HEADS: &str = ".self_attn.q_norm.weight Q, .self_attn.k_norm.weight K";
const FEED_FORWARD: &str = ".mlp.gate_proj.weight F.H, .mlp.up_proj.weight F.H, \
                            .mlp.down_proj.weight H.F";
const EXPERTS: &str = ".mlp.gate.weight E.H, .mlp.experts.#.gate_proj.weight X.H, \
                       .mlp.experts.#.up_proj.weight X.H, .mlp.experts.#.down_proj.weight H.X";
const SPARSE: &str = ".block_sparse_moe.gate.weight E.H, \
                      .block_sparse_moe.experts.#.w1.weight F.H, \
                      .block_sparse_moe.experts.#.w2.weight H.F, \
                      .block_sparse_moe.experts.#.w3.weight F.H";
const SHARED: &str = ".mlp.shared_expert.gate_proj.weight S.H, \
                      .mlp.shared_expert.up_proj.weight S.H, \
                      .mlp.shared_expert.down_proj.weight H.S, \
                      .mlp.shared_expert_gate.weight 1.H";
const SHARED_EXPERTS: &str = ".mlp.shared_experts.gate_proj.weight 16.H, \
                              .mlp.shared_experts.up_proj.weight 16.H, \
                              .mlp.shared_experts.down_proj.weight H.16";
/// What comes with a layer that guesses the tokens after the next one.
const GUESSING: &str = ".embed_tokens.weight V.H, .eh_proj.weight H.32, .enorm.weight H, \
                        .hnorm.weight H, .shared_head.norm.weight H, .shared_head.head.weight V.H";
/// The matrices of a DeepSeek 2 that make the queries at once, and those that make them of
/// a short vector.
const SHORT_KEYS: &str = ".self_attn.kv_a_proj_with_mqa.weight 8.H, \
                          .self_attn.kv_a_layernorm.weight 6, \
                          .self_attn.kv_b_proj.weight 36.6, .self_attn.o_proj.weight H.20";
const SHORT_QUERIES: &str = ".self_attn.q_a_proj.weight 10.H, .self_attn.q_a_layernorm.weight 10, \
                             .self_attn.q_b_proj.weight 24.10";
/// What Gemma 3n and 4 add to each layer for a token.
const FOR_EACH_LAYER: &str = ".per_layer_input_gate.weight 4.H, .per_layer_projection.weight H.4, \
                              .post_per_layer_input_norm.weight H";
/// The first layer of a small Gemma 4 sees a part of the text, and the second one all of
/// it, with wider heads.
const GEMMA_4: &str = "model.layers.0.self_attn.q_proj.weight 32.H, \
                       model.layers.0.self_attn.k_proj.weight 8.H, \
                       model.layers.0.self_attn.v_proj.weight 8.H, \
                       model.layers.0.self_attn.o_proj.weight H.32, \
                       model.layers.0.self_attn.q_norm.weight 8, \
                       model.layers.0.self_attn.k_norm.weight 8, \
                       model.layers.1.self_attn.q_proj.weight 64.H, \
                       model.layers.1.self_attn.k_proj.weight 16.H, \
                       model.layers.1.self_attn.o_proj.weight H.64, \
                       model.layers.1.self_attn.q_norm.weight 16, \
                       model.layers.1.self_attn.k_norm.weight 16";
const LFM3: &str = "model.embed_tokens.weight V.H, model.embedding_norm.weight H, \
                    .operator_norm.weight H, .post_operator_norm.weight H, .ffn_norm.weight H, \
                    .post_ffn_norm.weight H, .feed_forward.w1.weight F.H, \
                    .feed_forward.w2.weight H.F, .feed_forward.w3.weight F.H";
const CONVOLUTION: &str = ".conv.conv.weight H.1.7, .conv.in_proj.weight D.H, \
                           .conv.out_proj.weight H.H";
const GPT_OSS: &str = ".self_attn.o_proj.bias H, .self_attn.sinks 4, .mlp.router.weight E.H, \
                       .mlp.router.bias E, .mlp.experts.down_proj_bias E.H, \
                       .mlp.experts.gate_up_proj_bias E.128";
/// The parts of a Nemotron-H: a layer has one of them.
const NEMOTRON_H: &str = "backbone.embeddings.weight 49152.H, backbone.norm_f.weight H, \
                          lm_head.weight 49152.H, backbone.layers.@.norm.weight H";
const RECURRENT: &str = "backbone.layers.0.mixer.A_log 4, backbone.layers.0.mixer.D 4, \
                         backbone.layers.0.mixer.dt_bias 4, \
                         backbone.layers.0.mixer.conv1d.bias D, \
                         backbone.layers.0.mixer.conv1d.weight D.1.4, \
                         backbone.layers.0.mixer.in_proj.weight 84.H, \
                         backbone.layers.0.mixer.norm.weight 32, \
                         backbone.layers.0.mixer.out_proj.weight H.32";
const ATTENTION_ALONE: &str = "backbone.layers.2.mixer.q_proj.weight 16.H, \
                               backbone.layers.2.mixer.k_proj.weight 8.H, \
                               backbone.layers.2.mixer.v_proj.weight 8.H, \
                               backbone.layers.2.mixer.o_proj.weight H.16";
/// A layer with the linear attention of Qwen3.5, one with the usual attention, and what
/// belongs to its layer that guesses ahead.
const LINEAR: &str = "model.layers.0.linear_attn.A_log 6, model.layers.0.linear_attn.dt_bias 6, \
                      model.layers.0.linear_attn.norm.weight 4, \
                      model.layers.0.linear_attn.conv1d.weight 40.1.4, \
                      model.layers.0.linear_attn.in_proj_qkv.weight 40.H, \
                      model.layers.0.linear_attn.in_proj_z.weight 24.H, \
                      model.layers.0.linear_attn.in_proj_a.weight 6.H, \
                      model.layers.0.linear_attn.in_proj_b.weight 6.H, \
                      model.layers.0.linear_attn.out_proj.weight H.24, \
                      model.layers.1.self_attn.q_proj.weight 64.H, \
                      model.layers.1.self_attn.k_proj.weight K.H, \
                      model.layers.1.self_attn.v_proj.weight K.H, \
                      model.layers.1.self_attn.o_proj.weight H.Q, \
                      model.layers.1.self_attn.q_norm.weight P, \
                      model.layers.1.self_attn.k_norm.weight P, \
                      mtp.fc.weight H.32, mtp.norm.weight H, \
                      mtp.pre_fc_norm_embedding.weight H, mtp.pre_fc_norm_hidden.weight H, \
                      mtp.layers.0.input_layernorm.weight H, \
                      mtp.layers.0.post_attention_layernorm.weight H, \
                      mtp.layers.0.self_attn.q_proj.weight 64.H";
/// Layers that are named after a part of a larger model.
const LANGUAGE: &str = "=language_model.model.";
const INNER_LANGUAGE: &str = "=model.language_model.";

/// One or more models of each kind.
pub const MODELS: [Model; 68] = [
    Model {
        name: "Tiny-Llama-3B-Instruct-v0.2",
        has_pieces: true,
        ty: "F16",
        files: 2,
        settings: "architectures=[\"LlamaForCausalLM\"] model_type=\"llama\" \
                   vocab_size=304 num_key_value_heads=2 \
                   bos_token_id=1 eos_token_id=2 rope_scaling=null tie_word_embeddings=false",
        tensors: &[ENDS, HEAD, NORMS, ATTENTION, FEED_FORWARD],
        readme: "---\nlicense: apache-2.0\nlanguage:\n- en\n- de\ntags: [chat, \"tiny\"]\n\
                 base_model: someone/Tiny-Llama-3B\ndatasets:\n  - someone/texts\n\
                 pipeline_tag: text-generation\n---\n# A small one\n",
    },
    Model {
        name: "llama-3.2-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"LlamaForCausalLM\"] model_type=\"llama\" \
                   num_key_value_heads=2 head_dim=8 \
                   rope_scaling={\"factor\":32.0,\"high_freq_factor\":4.0,\
                   \"low_freq_factor\":1.0,\"original_max_position_embeddings\":8192,\
                   \"rope_type\":\"llama3\"}",
        tensors: &[ENDS, NORMS, ATTENTION, FEED_FORWARD],
        readme: "",
    },
    Model {
        name: "Some-Mixtral-4x7B-DPO",
        has_pieces: true,
        ty: "BF16",
        files: 3,
        settings: "architectures=[\"MixtralForCausalLM\"] model_type=\"mixtral\" \
                   vocab_size=301 num_key_value_heads=2 \
                   num_local_experts=3 num_experts_per_tok=2 rope_theta=1000000.0 \
                   sliding_window=null tie_word_embeddings=false",
        tensors: &[ENDS, HEAD, NORMS, ATTENTION, SPARSE],
        readme: "",
    },
    Model {
        name: "Ministral-3-tiny-2512",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Mistral3ForConditionalGeneration\"] model_type=\"mistral3\" \
                   text_config={\"model_type\":\"ministral3\",\"hidden_size\":16,\
                   \"intermediate_size\":24,\"num_attention_heads\":4,\
                   \"num_key_value_heads\":2,\"head_dim\":8,\"num_hidden_layers\":2,\
                   \"vocab_size\":49152,\"max_position_embeddings\":262144,\
                   \"rms_norm_eps\":1e-05,\"sliding_window\":null,\
                   \"rope_parameters\":{\"beta_fast\":32.0,\"beta_slow\":1.0,\"factor\":16.0,\
                   \"llama_4_scaling_beta\":0.1,\"mscale\":1.0,\"mscale_all_dim\":1.0,\
                   \"original_max_position_embeddings\":16384,\"rope_theta\":1000000.0,\
                   \"rope_type\":\"yarn\",\"type\":\"yarn\"}} vision_config={\"hidden_size\":8}",
        tensors: &[
            LANGUAGE,
            ENDS,
            NORMS,
            ATTENTION,
            FEED_FORWARD,
            "vision_tower.patch_conv.weight 8.3.4.4",
        ],
        readme: "",
    },
    Model {
        name: "SmolLM3-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"SmolLM3ForCausalLM\"] model_type=\"smollm3\" \
                   num_key_value_heads=1 \
                   num_hidden_layers=5 no_rope_layers=[1,1,1,0,1] no_rope_layer_interval=4 \
                   rope_theta=5000000.0",
        tensors: &[ENDS, NORMS, ATTENTION, FEED_FORWARD],
        readme: "",
    },
    Model {
        name: "AFM-tiny-base",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"ArceeForCausalLM\"] model_type=\"arcee\" \
                   num_key_value_heads=1 head_dim=8 \
                   rope_scaling={\"beta_fast\":32.0,\"beta_slow\":1.0,\"factor\":20.0,\
                   \"mscale\":1.0,\"original_max_position_embeddings\":4096,\
                   \"rope_type\":\"yarn\",\"type\":\"yarn\"} tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            NORMS,
            ATTENTION,
            ".mlp.up_proj.weight F.H, .mlp.down_proj.weight H.F",
        ],
        readme: "",
    },
    Model {
        name: "granite-9.1-tiny-instruct",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"GraniteForCausalLM\"] model_type=\"granite\" \
                   num_key_value_heads=1 \
                   embedding_multiplier=12.0 logits_scaling=8.0 residual_multiplier=0.22 \
                   attention_multiplier=0.015625",
        tensors: &[ENDS, NORMS, ATTENTION, FEED_FORWARD],
        readme: "---\nlicense: apache-2.0\nlibrary_name: transformers\nmodel_name: null\n---\n",
    },
    Model {
        name: "granite-9.1-1b-a400m-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"GraniteMoeForCausalLM\"] model_type=\"granitemoe\" \
                   num_key_value_heads=2 \
                   num_local_experts=3 num_experts_per_tok=2 embedding_multiplier=12.0 \
                   logits_scaling=6.0 residual_multiplier=0.22 attention_multiplier=0.015625",
        tensors: &[
            ENDS,
            NORMS,
            ATTENTION,
            ".block_sparse_moe.input_linear.weight E.D.H, \
             .block_sparse_moe.output_linear.weight E.H.F, \
             .block_sparse_moe.router.layer.weight E.H",
        ],
        readme: "",
    },
    Model {
        name: "Qwen2-tiny",
        has_pieces: false,
        ty: "F32",
        files: 2,
        settings: "architectures=[\"Qwen2ForCausalLM\"] model_type=\"qwen2\" \
                   num_key_value_heads=2 \
                   rope_theta=1000000.0 use_sliding_window=false",
        tensors: &[ENDS, NORMS, ATTENTION, BIASES, FEED_FORWARD],
        readme: "---\nlicense: other\nlicense_name: own\nlicense_link: https://example.com/own\n\
                 base_model:\n- someone/Qwen2-0.5B\n- someone/Another-7B-v2\n---\n",
    },
    Model {
        name: "Qwen3-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Qwen3ForCausalLM\"] model_type=\"qwen3\" \
                   num_key_value_heads=2 head_dim=8 \
                   rope_theta=1000000",
        tensors: &[ENDS, NORMS, ATTENTION, NORMS_OF_HEADS, FEED_FORWARD],
        readme: "",
    },
    Model {
        name: "Qwen3-Reranker-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Qwen3ForCausalLM\"] model_type=\"qwen3\" \
                   num_key_value_heads=2 head_dim=8",
        tensors: &[ENDS, NORMS, ATTENTION, NORMS_OF_HEADS, FEED_FORWARD],
        readme: "",
    },
    Model {
        name: "Qwen1.5-MoE-tiny-Chat",
        has_pieces: false,
        ty: "BF16",
        files: 2,
        settings: "architectures=[\"Qwen2MoeForCausalLM\"] model_type=\"qwen2_moe\" \
                   num_key_value_heads=4 num_experts=3 \
                   num_experts_per_tok=2 moe_intermediate_size=8 \
                   shared_expert_intermediate_size=12 tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            NORMS,
            ATTENTION,
            BIASES,
            EXPERTS,
            ".mlp.shared_expert.gate_proj.weight S.H, .mlp.shared_expert.up_proj.weight S.H, \
             .mlp.shared_expert.down_proj.weight H.S, .mlp.shared_expert_gate.weight 1.H",
        ],
        readme: "",
    },
    Model {
        name: "Qwen3-30B-A3B-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Qwen3MoeForCausalLM\"] model_type=\"qwen3_moe\" \
                   num_key_value_heads=1 head_dim=8 \
                   num_experts=3 num_experts_per_tok=2 moe_intermediate_size=8",
        tensors: &[ENDS, NORMS, ATTENTION, NORMS_OF_HEADS, EXPERTS],
        readme: "",
    },
    Model {
        name: "gemma-tiny-it",
        has_pieces: true,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"GemmaForCausalLM\"] model_type=\"gemma\" \
                   vocab_size=300 num_key_value_heads=1 \
                   head_dim=8",
        tensors: &[ENDS, NORMS, ATTENTION, FEED_FORWARD],
        readme: "",
    },
    Model {
        name: "gemma-2-tiny-it",
        has_pieces: true,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Gemma2ForCausalLM\"] model_type=\"gemma2\" \
                   vocab_size=300 num_key_value_heads=2 \
                   head_dim=8 attn_logit_softcapping=50.0 final_logit_softcapping=30.0 \
                   sliding_window=4096 query_pre_attn_scalar=256",
        tensors: &[ENDS, NORMS, NORMS_AROUND, ATTENTION, FEED_FORWARD],
        readme: "",
    },
    Model {
        name: "gemma-3-tiny-it",
        has_pieces: true,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Gemma3ForConditionalGeneration\"] model_type=\"gemma3\" \
                   eos_token_id=[1,106] \
                   text_config={\"hidden_size\":16,\"intermediate_size\":24,\
                   \"model_type\":\"gemma3_text\",\"num_hidden_layers\":2,\
                   \"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":8,\
                   \"vocab_size\":304,\"rope_scaling\":{\"factor\":8.0,\
                   \"rope_type\":\"linear\"},\"sliding_window\":1024} \
                   vision_config={\"hidden_size\":8}",
        tensors: &[
            LANGUAGE,
            ENDS,
            NORMS,
            NORMS_AROUND,
            ATTENTION,
            NORMS_OF_HEADS,
            FEED_FORWARD,
            "multi_modal_projector.mm_soft_emb_norm.weight 8, vision_tower.norm.bias 8",
        ],
        readme: "",
    },
    Model {
        name: "phi-2-tiny",
        has_pieces: false,
        ty: "F16",
        files: 1,
        settings: "architectures=[\"PhiForCausalLM\"] model_type=\"phi\" \
                   num_key_value_heads=4 layer_norm_eps=1e-05 \
                   partial_rotary_factor=0.5 tie_word_embeddings=false",
        tensors: &[
            "model.embed_tokens.weight V.H, lm_head.weight V.H, lm_head.bias V, \
             model.final_layernorm.bias H, model.final_layernorm.weight H, \
             .input_layernorm.bias H, .input_layernorm.weight H, .mlp.fc1.bias F, \
             .mlp.fc1.weight F.H, .mlp.fc2.bias H, .mlp.fc2.weight H.F, \
             .self_attn.dense.bias H, .self_attn.dense.weight H.H, \
             .self_attn.q_proj.weight H.H, .self_attn.k_proj.weight H.H, \
             .self_attn.v_proj.weight H.H",
            BIASES,
        ],
        readme: "",
    },
    Model {
        name: "Phi-3-tiny-128k-instruct",
        has_pieces: true,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Phi3ForCausalLM\"] model_type=\"phi3\" \
                   vocab_size=304 num_key_value_heads=4 \
                   max_position_embeddings=131072 original_max_position_embeddings=4096 \
                   rope_scaling={\"long_factor\":[1.07,1.12],\"short_factor\":[1.1,1.3],\
                   \"type\":\"longrope\"} sliding_window=262144 tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            NORMS,
            ".self_attn.qkv_proj.weight 48.H, .self_attn.o_proj.weight H.H, \
             .mlp.gate_up_proj.weight D.H, .mlp.down_proj.weight H.F",
        ],
        readme: "",
    },
    Model {
        name: "Phi-3.5-MoE-tiny",
        has_pieces: true,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"PhiMoEForCausalLM\"] model_type=\"phimoe\" \
                   vocab_size=304 num_key_value_heads=1 \
                   num_local_experts=3 num_experts_per_tok=2 max_position_embeddings=131072 \
                   original_max_position_embeddings=4096 \
                   rope_scaling={\"long_factor\":[1.02,1.03],\"long_mscale\":1.24,\
                   \"original_max_position_embeddings\":4096,\"short_factor\":[1.0,1.04],\
                   \"short_mscale\":1.24,\"type\":\"longrope\"} sliding_window=131072 \
                   tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            NORMS,
            ATTENTION,
            BIASES,
            SPARSE,
            "lm_head.bias V, model.norm.bias H, .input_layernorm.bias H, \
             .post_attention_layernorm.bias H, .self_attn.o_proj.bias H",
        ],
        readme: "",
    },
    Model {
        name: "OLMo-tiny-hf",
        has_pieces: false,
        ty: "F32",
        files: 1,
        settings: "architectures=[\"OlmoForCausalLM\"] model_type=\"olmo\" \
                   num_key_value_heads=4 clip_qkv=8.0",
        tensors: &["model.embed_tokens.weight V.H", ATTENTION, FEED_FORWARD],
        readme: "",
    },
    Model {
        name: "Olmo-3-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Olmo3ForCausalLM\"] model_type=\"olmo3\" \
                   num_key_value_heads=2 \
                   layer_types=[\"sliding_attention\",\"full_attention\"] sliding_window=4096 \
                   rope_scaling={\"attention_factor\":1.2,\"beta_fast\":32.0,\"beta_slow\":1.0,\
                   \"factor\":8.0,\"original_max_position_embeddings\":8192,\
                   \"rope_type\":\"yarn\"} tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            ATTENTION,
            NORMS_OF_ALL_HEADS,
            FEED_FORWARD,
            ".post_attention_layernorm.weight H, .post_feedforward_layernorm.weight H",
        ],
        readme: "",
    },
    Model {
        name: "OLMoE-1B-7B-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"OlmoeForCausalLM\"] model_type=\"olmoe\" \
                   intermediate_size=8 \
                   num_key_value_heads=4 num_experts=3 num_experts_per_tok=2 clip_qkv=null",
        tensors: &[ENDS, NORMS, ATTENTION, NORMS_OF_ALL_HEADS, EXPERTS],
        readme: "",
    },
    Model {
        name: "Seed-OSS-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"SeedOssForCausalLM\"] model_type=\"seed_oss\" \
                   num_key_value_heads=1 head_dim=8 \
                   rope_scaling={\"rope_type\":\"default\"}",
        tensors: &[ENDS, NORMS, ATTENTION, BIASES, FEED_FORWARD],
        readme: "",
    },
    Model {
        name: "LFM2-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Lfm2ForCausalLM\"] model_type=\"lfm2\" \
                   num_key_value_heads=2 \
                   layer_types=[\"conv\",\"full_attention\"] conv_L_cache=3 norm_eps=1e-05 \
                   intermediate_size=24 block_auto_adjust_ff_dim=false \
                   block_ffn_dim_multiplier=1.0 block_multiple_of=256",
        tensors: &[
            "model.embed_tokens.weight V.H, model.embedding_norm.weight H, \
             .operator_norm.weight H, .ffn_norm.weight H, .feed_forward.w1.weight F.H, \
             .feed_forward.w2.weight H.F, .feed_forward.w3.weight F.H, \
             model.layers.0.conv.conv.weight H.1.3, model.layers.0.conv.in_proj.weight 48.H, \
             model.layers.0.conv.out_proj.weight H.H, \
             model.layers.1.self_attn.q_proj.weight H.H, \
             model.layers.1.self_attn.k_proj.weight K.H, \
             model.layers.1.self_attn.v_proj.weight K.H, \
             model.layers.1.self_attn.out_proj.weight H.H, \
             model.layers.1.self_attn.q_layernorm.weight P, \
             model.layers.1.self_attn.k_layernorm.weight P",
        ],
        readme: "",
    },
    Model {
        name: "LFM2-MoE-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Lfm2MoeForCausalLM\"] model_type=\"lfm2_moe\" \
                   num_key_value_heads=2 norm_eps=1e-05 \
                   layer_types=[\"conv\",\"full_attention\"] conv_L_cache=3 \
                   moe_intermediate_size=8 num_dense_layers=1 num_experts=3 \
                   num_experts_per_tok=2 use_expert_bias=true",
        tensors: &[
            "model.embed_tokens.weight V.H, model.embedding_norm.weight H, \
             .operator_norm.weight H, .ffn_norm.weight H, \
             model.layers.0.feed_forward.w1.weight F.H, \
             model.layers.0.feed_forward.w2.weight H.F, \
             model.layers.0.feed_forward.w3.weight F.H, \
             model.layers.0.conv.conv.weight H.1.3, model.layers.0.conv.in_proj.weight D.H, \
             model.layers.0.conv.out_proj.weight H.H, \
             model.layers.1.feed_forward.gate.weight E.H, \
             model.layers.1.feed_forward.expert_bias E, \
             model.layers.1.feed_forward.experts.#.w1.weight X.H, \
             model.layers.1.feed_forward.experts.#.w2.weight H.X, \
             model.layers.1.feed_forward.experts.#.w3.weight X.H, \
             model.layers.1.self_attn.q_proj.weight H.H, \
             model.layers.1.self_attn.k_proj.weight K.H, \
             model.layers.1.self_attn.v_proj.weight K.H, \
             model.layers.1.self_attn.out_proj.weight H.H, \
             model.layers.1.self_attn.q_layernorm.weight P, \
             model.layers.1.self_attn.k_layernorm.weight P",
        ],
        readme: "",
    },
    Model {
        name: "SmolVLM-tiny-Instruct",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Idefics3ForConditionalGeneration\"] \
                   model_type=\"idefics3\" vision_config={\"model_type\":\"idefics3\"} / \
                   architectures=[\"VLlama3ForCausalLM\"] model_type=\"llama\" \
                   num_key_value_heads=2 head_dim=4",
        tensors: &[
            "=model.text_model.",
            ENDS,
            NORMS,
            ATTENTION,
            FEED_FORWARD,
            "/model.connector.modality_projection.proj.weight H.32, \
             /model.vision_model.embeddings.patch_embedding.weight 8.3.4.4",
        ],
        readme: "",
    },
    Model {
        name: "Apertus-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"ApertusForCausalLM\"] model_type=\"apertus\" \
                   num_key_value_heads=2 rope_scaling={\"rope_type\":\"default\"}",
        tensors: &[
            ENDS,
            ATTENTION,
            NORMS_OF_HEADS,
            ".attention_layernorm.weight H, .feedforward_layernorm.weight H, \
             .mlp.up_proj.weight F.H, .mlp.down_proj.weight H.F, \
             .mlp.act_fn.alpha_n 1, .mlp.act_fn.alpha_p 1, .mlp.act_fn.beta -, \
             .mlp.act_fn.eps -",
        ],
        readme: "",
    },
    // Tables that go through an exponential are in 16 bits here. In 32 bits the last one
    // of them is not the same on every machine with llama.cpp's converter.
    Model {
        name: "granite-9.0-h-tiny",
        has_pieces: false,
        ty: "F16",
        files: 1,
        settings: "architectures=[\"GraniteMoeHybridForCausalLM\"] \
                   model_type=\"granitemoehybrid\" vocab_size=49147 \
                   num_key_value_heads=2 intermediate_size=8 shared_intermediate_size=12 \
                   num_local_experts=3 num_experts_per_tok=2 \
                   layer_types=[\"mamba\",\"attention\"] mamba_d_conv=4 mamba_d_head=8 \
                   mamba_d_state=4 mamba_expand=2 mamba_n_groups=1 mamba_n_heads=4 \
                   attention_multiplier=0.0078125 embedding_multiplier=12 logits_scaling=6 \
                   residual_multiplier=0.22",
        tensors: &[
            "model.embed_tokens.weight 49152.H, model.norm.weight H",
            NORMS,
            ".block_sparse_moe.input_linear.weight E.H.H, \
             .block_sparse_moe.output_linear.weight E.H.X, \
             .block_sparse_moe.router.layer.weight E.H, \
             .shared_mlp.input_linear.weight F.H, .shared_mlp.output_linear.weight H.S, \
             model.layers.0.mamba.A_log 4, model.layers.0.mamba.D 4, \
             model.layers.0.mamba.conv1d.bias 40, model.layers.0.mamba.conv1d.weight 40.1.4, \
             model.layers.0.mamba.dt_bias 4, model.layers.0.mamba.in_proj.weight 76.H, \
             model.layers.0.mamba.norm.weight 32, model.layers.0.mamba.out_proj.weight H.32, \
             model.layers.1.self_attn.q_proj.weight Q.H, \
             model.layers.1.self_attn.k_proj.weight K.H, \
             model.layers.1.self_attn.v_proj.weight K.H, \
             model.layers.1.self_attn.o_proj.weight H.Q",
        ],
        readme: "",
    },
    Model {
        name: "granite-9.0-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"GraniteMoeHybridForCausalLM\"] \
                   model_type=\"granitemoehybrid\" num_key_value_heads=2 \
                   shared_intermediate_size=24 num_local_experts=0 num_experts_per_tok=0 \
                   layer_types=[\"attention\",\"attention\"] mamba_d_conv=4 mamba_d_head=8 \
                   mamba_d_state=4 mamba_expand=2 mamba_n_groups=1 mamba_n_heads=4 \
                   attention_multiplier=0.015625 embedding_multiplier=12 logits_scaling=10 \
                   residual_multiplier=0.22",
        tensors: &[
            ENDS,
            NORMS,
            ATTENTION,
            ".shared_mlp.input_linear.weight D.H, .shared_mlp.output_linear.weight H.F",
        ],
        readme: "",
    },
    Model {
        name: "Bamba-9B-tiny",
        has_pieces: false,
        ty: "F16",
        files: 1,
        settings: "architectures=[\"BambaForCausalLM\"] model_type=\"bamba\" \
                   num_key_value_heads=2 attn_layer_indices=[1] attn_rotary_emb=64 \
                   partial_rotary_factor=0.5 mamba_d_conv=4 mamba_d_head=8 mamba_d_state=4 \
                   mamba_expand=2 mamba_n_groups=1 mamba_n_heads=4 tie_word_embeddings=false",
        tensors: &[
            "model.embed_tokens.weight V.H, model.final_layernorm.weight H",
            HEAD,
            ".input_layernorm.weight H, .pre_ff_layernorm.weight H, \
             .feed_forward.gate_proj.weight F.H, .feed_forward.up_proj.weight F.H, \
             .feed_forward.down_proj.weight H.F, \
             model.layers.0.mamba.A_log 4, model.layers.0.mamba.D 4, \
             model.layers.0.mamba.conv1d.bias 40, model.layers.0.mamba.conv1d.weight 40.1.4, \
             model.layers.0.mamba.dt_bias 4, model.layers.0.mamba.in_proj.weight 76.H, \
             model.layers.0.mamba.norm.weight 32, model.layers.0.mamba.out_proj.weight H.32, \
             model.layers.1.self_attn.q_proj.weight Q.H, \
             model.layers.1.self_attn.k_proj.weight K.H, \
             model.layers.1.self_attn.v_proj.weight K.H, \
             model.layers.1.self_attn.o_proj.weight H.Q",
        ],
        readme: "",
    },
    Model {
        name: "Qwen2-VL-tiny-Instruct",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Qwen2VLForConditionalGeneration\"] \
                   model_type=\"qwen2_vl\" num_key_value_heads=2 sliding_window=32768 \
                   use_sliding_window=false max_window_layers=2 vision_config={} \
                   rope_scaling={\"type\":\"mrope\",\"mrope_section\":[16,24,24]}",
        tensors: &[
            ENDS,
            NORMS,
            ATTENTION,
            BIASES,
            FEED_FORWARD,
            "visual.patch_embed.proj.weight 8.3.2.4.4",
        ],
        readme: "",
    },
    Model {
        name: "Qwen3-VL-tiny-Instruct",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Qwen3VLForConditionalGeneration\"] \
                   model_type=\"qwen3_vl\" vision_config={\"model_type\":\"qwen3_vl\",\
                   \"deepstack_visual_indexes\":[5,11,17]} / model_type=\"qwen3_vl_text\" \
                   num_key_value_heads=2 head_dim=8 rope_scaling={\"rope_type\":\"default\",\
                   \"mrope_interleaved\":true,\"mrope_section\":[24,20,20]}",
        tensors: &[
            INNER_LANGUAGE,
            ENDS,
            NORMS,
            ATTENTION,
            NORMS_OF_HEADS,
            FEED_FORWARD,
            "/model.visual.blocks.0.norm1.weight 8",
        ],
        readme: "",
    },
    Model {
        name: "Qwen3-VL-MoE-tiny-Instruct",
        has_pieces: false,
        ty: "BF16",
        files: 2,
        settings: "architectures=[\"Qwen3VLMoeForConditionalGeneration\"] \
                   model_type=\"qwen3_vl_moe\" vision_config={\"model_type\":\"qwen3_vl_moe\",\
                   \"deepstack_visual_indexes\":[8,16,24]} / model_type=\"qwen3_vl_moe_text\" \
                   num_key_value_heads=2 head_dim=8 moe_intermediate_size=8 num_experts=3 \
                   num_experts_per_tok=2 decoder_sparse_step=1 mlp_only_layers=[] \
                   rope_scaling={\"rope_type\":\"default\",\"mrope_interleaved\":true,\
                   \"mrope_section\":[24,20,20]}",
        tensors: &[
            INNER_LANGUAGE,
            ENDS,
            NORMS,
            ATTENTION,
            NORMS_OF_HEADS,
            ".mlp.gate.weight E.H, .mlp.experts.gate_up_proj E.H.H, \
             .mlp.experts.down_proj E.X.H",
        ],
        readme: "",
    },
    Model {
        name: "Qwen3-Next-tiny-Instruct",
        has_pieces: false,
        ty: "F16",
        files: 2,
        settings: "architectures=[\"Qwen3NextForCausalLM\"] model_type=\"qwen3_next\" \
                   num_key_value_heads=2 head_dim=8 full_attention_interval=2 \
                   linear_conv_kernel_dim=4 linear_num_key_heads=2 linear_num_value_heads=4 \
                   linear_key_head_dim=4 linear_value_head_dim=6 partial_rotary_factor=0.25 \
                   decoder_sparse_step=1 mlp_only_layers=[] moe_intermediate_size=8 \
                   num_experts=3 num_experts_per_tok=2 shared_expert_intermediate_size=12 \
                   rope_scaling=null tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            NORMS,
            EXPERTS,
            SHARED,
            "model.layers.0.linear_attn.A_log 4, model.layers.0.linear_attn.dt_bias 4, \
             model.layers.0.linear_attn.norm.weight 6, \
             model.layers.0.linear_attn.conv1d.weight 40.1.4, \
             model.layers.0.linear_attn.in_proj_qkvz.weight 64.H, \
             model.layers.0.linear_attn.in_proj_ba.weight 8.H, \
             model.layers.0.linear_attn.out_proj.weight H.24, \
             model.layers.1.self_attn.q_proj.weight 64.H, \
             model.layers.1.self_attn.k_proj.weight K.H, \
             model.layers.1.self_attn.v_proj.weight K.H, \
             model.layers.1.self_attn.o_proj.weight H.Q, \
             model.layers.1.self_attn.q_norm.weight P, \
             model.layers.1.self_attn.k_norm.weight P, \
             mtp.fc.weight H.32, mtp.norm.weight H, mtp.pre_fc_norm_embedding.weight H, \
             mtp.pre_fc_norm_hidden.weight H, mtp.layers.0.input_layernorm.weight H, \
             mtp.layers.0.post_attention_layernorm.weight H, \
             mtp.layers.0.self_attn.q_proj.weight 64.H, \
             mtp.layers.0.mlp.gate.weight E.H, \
             mtp.layers.0.mlp.experts.#.gate_proj.weight X.H, \
             mtp.layers.0.mlp.experts.#.up_proj.weight X.H, \
             mtp.layers.0.mlp.experts.#.down_proj.weight H.X",
        ],
        readme: "",
    },
    Model {
        name: "Qwen3.5-tiny",
        has_pieces: false,
        ty: "F16",
        files: 1,
        settings: "architectures=[\"Qwen3_5ForConditionalGeneration\"] model_type=\"qwen3_5\" \
                   vision_config={\"model_type\":\"qwen3_5\"} / model_type=\"qwen3_5_text\" \
                   num_key_value_heads=2 head_dim=8 full_attention_interval=2 \
                   layer_types=[\"linear_attention\",\"full_attention\"] \
                   linear_conv_kernel_dim=4 linear_num_key_heads=2 linear_num_value_heads=6 \
                   linear_key_head_dim=4 linear_value_head_dim=4 mtp_num_hidden_layers=1 \
                   rope_parameters={\"rope_type\":\"default\",\"rope_theta\":10000000,\
                   \"mrope_interleaved\":true,\"mrope_section\":[11,11,10],\
                   \"partial_rotary_factor\":0.25}",
        tensors: &[
            INNER_LANGUAGE,
            ENDS,
            NORMS,
            FEED_FORWARD,
            LINEAR,
            "mtp.layers.0.mlp.gate_proj.weight F.H, mtp.layers.0.mlp.up_proj.weight F.H, \
             mtp.layers.0.mlp.down_proj.weight H.F, /model.visual.blocks.0.norm1.weight 8",
        ],
        readme: "",
    },
    Model {
        name: "Qwen3.5-MoE-tiny",
        has_pieces: false,
        ty: "F16",
        files: 1,
        settings: "architectures=[\"Qwen3_5MoeForConditionalGeneration\"] \
                   model_type=\"qwen3_5_moe\" vision_config={\"model_type\":\"qwen3_5_moe\"} / \
                   model_type=\"qwen3_5_moe_text\" \
                   num_key_value_heads=2 head_dim=8 full_attention_interval=2 \
                   layer_types=[\"linear_attention\",\"full_attention\"] \
                   linear_conv_kernel_dim=4 linear_num_key_heads=2 linear_num_value_heads=6 \
                   linear_key_head_dim=4 linear_value_head_dim=4 mtp_num_hidden_layers=1 \
                   moe_intermediate_size=8 num_experts=3 num_experts_per_tok=2 \
                   shared_expert_intermediate_size=12 \
                   rope_parameters={\"rope_type\":\"default\",\"rope_theta\":10000000,\
                   \"mrope_interleaved\":true,\"mrope_section\":[11,11,10],\
                   \"partial_rotary_factor\":0.25}",
        tensors: &[
            INNER_LANGUAGE,
            ENDS,
            NORMS,
            SHARED,
            ".mlp.gate.weight E.H, .mlp.experts.gate_up_proj E.H.H, \
             .mlp.experts.down_proj E.H.X",
            LINEAR,
            "mtp.layers.0.mlp.gate.weight E.H, \
             mtp.layers.0.mlp.experts.#.gate_proj.weight X.H, \
             mtp.layers.0.mlp.experts.#.up_proj.weight X.H, \
             mtp.layers.0.mlp.experts.#.down_proj.weight H.X",
        ],
        readme: "",
    },
    Model {
        name: "starcoder2-tiny",
        has_pieces: false,
        ty: "F32",
        files: 1,
        settings: "architectures=[\"Starcoder2ForCausalLM\"] model_type=\"starcoder2\" \
                   num_key_value_heads=2 norm_epsilon=1e-05 sliding_window=4096 use_bias=true",
        tensors: &[
            ENDS,
            NORMS,
            ATTENTION,
            BIASES,
            "model.norm.bias H, .input_layernorm.bias H, .post_attention_layernorm.bias H, \
             .self_attn.o_proj.bias H, .mlp.c_fc.weight F.H, .mlp.c_fc.bias F, \
             .mlp.c_proj.weight H.F, .mlp.c_proj.bias H",
        ],
        readme: "",
    },
    Model {
        name: "EXAONE-3.5-tiny-Instruct",
        has_pieces: false,
        ty: "F32",
        files: 1,
        settings: "architectures=[\"ExaoneForCausalLM\"] model_type=\"exaone\" num_layers=2 \
                   num_key_value_heads=2 head_dim=4 activation_function=\"silu\" \
                   layer_norm_epsilon=1e-05 rope_scaling={\"factor\":8.0,\
                   \"high_freq_factor\":4.0,\"low_freq_factor\":1.0,\
                   \"original_max_position_embeddings\":8192,\"rope_type\":\"llama3\"}",
        tensors: &["transformer.wte.weight V.H, transformer.ln_f.weight H, \
                    transformer.h.@.ln_1.weight H, transformer.h.@.ln_2.weight H, \
                    transformer.h.@.attn.attention.q_proj.weight Q.H, \
                    transformer.h.@.attn.attention.k_proj.weight K.H, \
                    transformer.h.@.attn.attention.v_proj.weight K.H, \
                    transformer.h.@.attn.attention.out_proj.weight H.Q, \
                    transformer.h.@.mlp.c_fc_0.weight F.H, transformer.h.@.mlp.c_fc_1.weight F.H, \
                    transformer.h.@.mlp.c_proj.weight H.F"],
        readme: "",
    },
    Model {
        name: "EXAONE-4.0-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Exaone4ForCausalLM\"] model_type=\"exaone4\" \
                   num_key_value_heads=2 head_dim=4 sliding_window=4096 \
                   sliding_window_pattern=\"LG\" \
                   layer_types=[\"sliding_attention\",\"full_attention\"] \
                   rope_scaling={\"factor\":16.0,\"high_freq_factor\":4.0,\
                   \"low_freq_factor\":1.0,\"original_max_position_embeddings\":8192,\
                   \"rope_type\":\"llama3\"}",
        tensors: &[
            ENDS,
            ATTENTION,
            NORMS_OF_HEADS,
            FEED_FORWARD,
            ".post_attention_layernorm.weight H, .post_feedforward_layernorm.weight H",
        ],
        readme: "",
    },
    Model {
        name: "ERNIE-4.5-tiny-PT",
        has_pieces: true,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Ernie4_5ForCausalLM\"] model_type=\"ernie4_5\" \
                   vocab_size=301 num_key_value_heads=2 head_dim=8 use_bias=false",
        tensors: &[ENDS, NORMS, ATTENTION, FEED_FORWARD],
        readme: "",
    },
    Model {
        name: "ERNIE-4.5-MoE-tiny-PT",
        has_pieces: true,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Ernie4_5_MoeForCausalLM\"] model_type=\"ernie4_5_moe\" \
                   vocab_size=301 num_key_value_heads=2 use_bias=false \
                   moe_intermediate_size=8 moe_k=2 moe_num_experts=3 moe_num_shared_experts=2 \
                   moe_layer_start_index=1 moe_layer_end_index=1 moe_layer_interval=1 \
                   num_nextn_predict_layers=1",
        tensors: &[
            ENDS,
            NORMS,
            ATTENTION,
            "model.layers.0.mlp.gate_proj.weight F.H, model.layers.0.mlp.up_proj.weight F.H, \
             model.layers.0.mlp.down_proj.weight H.F, model.layers.1.mlp.gate.weight E.H, \
             model.layers.1.mlp.moe_statics.e_score_correction_bias 1.E, \
             model.layers.1.mlp.experts.#.gate_proj.weight X.H, \
             model.layers.1.mlp.experts.#.up_proj.weight X.H, \
             model.layers.1.mlp.experts.#.down_proj.weight H.X, \
             model.layers.1.mlp.shared_experts.gate_proj.weight 16.H, \
             model.layers.1.mlp.shared_experts.up_proj.weight 16.H, \
             model.layers.1.mlp.shared_experts.down_proj.weight H.16, \
             model.mtp_emb_norm.0.weight H, model.mtp_linear_proj.0.weight H.32",
        ],
        readme: "",
    },
    Model {
        name: "Hunyuan-tiny-Instruct",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"HunYuanDenseV1ForCausalLM\"] \
                   model_type=\"hunyuan_v1_dense\" num_key_value_heads=2 head_dim=8 \
                   max_position_embeddings=262144 rope_scaling={\"alpha\":1000.0,\
                   \"beta_fast\":32,\"beta_slow\":1,\"factor\":1.0,\"mscale\":1.0,\
                   \"mscale_all_dim\":1.0,\"type\":\"dynamic\"}",
        tensors: &[
            ENDS,
            NORMS,
            ATTENTION,
            FEED_FORWARD,
            ".self_attn.query_layernorm.weight P, .self_attn.key_layernorm.weight P",
        ],
        readme: "",
    },
    Model {
        name: "command-r-tiny",
        has_pieces: false,
        ty: "F16",
        files: 1,
        settings: "architectures=[\"CohereForCausalLM\"] model_type=\"cohere\" \
                   num_key_value_heads=4 layer_norm_eps=1e-05 logit_scale=0.0625",
        tensors: &[ENDS, ATTENTION, FEED_FORWARD, ".input_layernorm.weight H"],
        readme: "",
    },
    Model {
        name: "command-r7b-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Cohere2ForCausalLM\"] model_type=\"cohere2\" \
                   num_key_value_heads=2 head_dim=8 layer_norm_eps=1e-05 logit_scale=0.25 \
                   rotary_pct=1.0 sliding_window=4096 sliding_window_pattern=2 \
                   layer_types=[\"sliding_attention\",\"full_attention\"]",
        tensors: &[ENDS, ATTENTION, FEED_FORWARD, ".input_layernorm.weight H"],
        readme: "",
    },
    Model {
        name: "GLM-4-tiny-0414",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Glm4ForCausalLM\"] model_type=\"glm4\" \
                   num_key_value_heads=2 head_dim=4 partial_rotary_factor=0.5 \
                   attention_bias=true tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            NORMS,
            ATTENTION,
            BIASES,
            ".post_self_attn_layernorm.weight H, .post_mlp_layernorm.weight H, \
             .mlp.gate_up_proj.weight D.H, .mlp.down_proj.weight H.F",
        ],
        readme: "",
    },
    Model {
        name: "MiniCPM4-tiny",
        has_pieces: true,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"MiniCPMForCausalLM\"] vocab_size=304 \
                   num_key_value_heads=2 scale_emb=12 dim_model_base=256 scale_depth=1.4 \
                   bos_token_id=1 eos_token_id=[2,300] \
                   rope_scaling={\"rope_type\":\"longrope\",\"long_factor\":[1.0004,1.0668],\
                   \"short_factor\":[1.0,1.5],\"original_max_position_embeddings\":2048}",
        tensors: &[ENDS, NORMS, ATTENTION, FEED_FORWARD],
        readme: "",
    },
    Model {
        name: "mamba-tiny-hf",
        has_pieces: false,
        ty: "F16",
        files: 1,
        settings: "architectures=[\"MambaForCausalLM\"] model_type=\"mamba\" \
                   vocab_size=49149 intermediate_size=32 conv_kernel=4 expand=2 state_size=4 \
                   time_step_rank=2 layer_norm_epsilon=1e-05",
        tensors: &[
            "backbone.embeddings.weight 49152.H, backbone.norm_f.weight H, \
                    backbone.layers.@.norm.weight H, backbone.layers.@.mixer.A_log 32.4, \
                    backbone.layers.@.mixer.D 32, backbone.layers.@.mixer.conv1d.bias 32, \
                    backbone.layers.@.mixer.conv1d.weight 32.1.4, \
                    backbone.layers.@.mixer.dt_proj.bias 32, \
                    backbone.layers.@.mixer.dt_proj.weight 32.2, \
                    backbone.layers.@.mixer.in_proj.weight 64.H, \
                    backbone.layers.@.mixer.out_proj.weight H.32, \
                    backbone.layers.@.mixer.x_proj.weight 10.32",
        ],
        readme: "",
    },
    Model {
        name: "mamba2-tiny",
        has_pieces: false,
        ty: "F16",
        files: 1,
        settings: "architectures=[\"Mamba2ForCausalLM\"] model_type=\"mamba2\" \
                   intermediate_size=32 conv_kernel=4 expand=2 head_dim=8 num_heads=4 \
                   n_groups=2 state_size=4 time_step_limit=[0.0,Infinity] \
                   layer_norm_epsilon=1e-05 tie_word_embeddings=false",
        tensors: &[
            HEAD,
            "backbone.embeddings.weight V.H, backbone.norm_f.weight H, \
             backbone.layers.@.norm.weight H, backbone.layers.@.mixer.A_log 4, \
             backbone.layers.@.mixer.D 4, backbone.layers.@.mixer.conv1d.bias D, \
             backbone.layers.@.mixer.conv1d.weight D.1.4, backbone.layers.@.mixer.dt_bias 4, \
             backbone.layers.@.mixer.in_proj.weight 84.H, backbone.layers.@.mixer.norm.weight 32, \
             backbone.layers.@.mixer.out_proj.weight H.32",
        ],
        readme: "",
    },
    Model {
        name: "Falcon-H1-tiny-Instruct",
        has_pieces: false,
        ty: "F16",
        files: 1,
        settings: "architectures=[\"FalconH1ForCausalLM\"] model_type=\"falcon_h1\" \
                   num_key_value_heads=2 head_dim=4 mamba_d_conv=4 mamba_d_head=8 \
                   mamba_d_ssm=32 mamba_d_state=4 mamba_expand=2 mamba_n_groups=1 \
                   mamba_n_heads=4 mamba_rms_norm=false attention_in_multiplier=1.0 \
                   attention_out_multiplier=0.9375 embedding_multiplier=5.656854249492381 \
                   key_multiplier=0.390625 lm_head_multiplier=0.0390625 \
                   mlp_multipliers=[0.8838834764831844,0.5859375] ssm_in_multiplier=1.25 \
                   ssm_multipliers=[0.35,0.25,0.36,0.5,0.37] \
                   ssm_out_multiplier=0.23570226039551587 tie_word_embeddings=false",
        tensors: &[
            "model.embed_tokens.weight V.H, model.final_layernorm.weight H",
            HEAD,
            ATTENTION,
            ".input_layernorm.weight H, .pre_ff_layernorm.weight H, \
             .feed_forward.gate_proj.weight F.H, .feed_forward.up_proj.weight F.H, \
             .feed_forward.down_proj.weight H.F, .mamba.A_log 4, .mamba.D 4, \
             .mamba.conv1d.bias 40, .mamba.conv1d.weight 40.1.4, .mamba.dt_bias 4, \
             .mamba.in_proj.weight 76.H, .mamba.out_proj.weight H.32",
        ],
        readme: "",
    },
    Model {
        name: "gemma-3n-tiny-it",
        has_pieces: true,
        ty: "BF16",
        files: 2,
        settings: "architectures=[\"Gemma3nForConditionalGeneration\"] model_type=\"gemma3n\" \
                   eos_token_id=[1,106] / model_type=\"gemma3n_text\" num_hidden_layers=3 \
                   num_key_value_heads=1 head_dim=8 vocab_size=304 \
                   vocab_size_per_layer_input=290 hidden_size_per_layer_input=4 laurel_rank=6 \
                   num_kv_shared_layers=1 activation_sparsity_pattern=[0.5,0.5,0.0] \
                   altup_num_inputs=4 altup_active_idx=0 final_logit_softcapping=30.0 \
                   rope_local_base_freq=10000.0 sliding_window=512 \
                   layer_types=[\"sliding_attention\",\"sliding_attention\",\"full_attention\"]",
        tensors: &[
            INNER_LANGUAGE,
            "model.embed_tokens.weight 300.H, model.norm.weight H, \
             model.embed_tokens_per_layer.weight 290.12, \
             model.per_layer_model_projection.weight 12.H, \
             model.per_layer_projection_norm.weight 4, model.altup_projections.0.weight H.H, \
             model.altup_projections.1.weight H.H, model.altup_projections.2.weight H.H, \
             model.altup_unembed_projections.0.weight H.H, \
             model.altup_unembed_projections.1.weight H.H, \
             model.altup_unembed_projections.2.weight H.H",
            NORMS,
            NORMS_AROUND,
            ATTENTION,
            NORMS_OF_HEADS,
            FEED_FORWARD,
            FOR_EACH_LAYER,
            ".altup.correct_output_scale H, .altup.correction_coefs.weight 4.4, \
             .altup.modality_router.weight 4.H, .altup.prediction_coefs.weight H.4, \
             .altup.router_norm.weight H, .laurel.linear_left.weight 6.H, \
             .laurel.linear_right.weight H.6, .laurel.post_laurel_norm.weight H, \
             /model.vision_tower.timm_model.conv_stem.conv.weight 4.3.3.3",
        ],
        readme: "",
    },
    Model {
        name: "gemma-4-tiny-it",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Gemma4ForConditionalGeneration\"] model_type=\"gemma4\" \
                   eos_token_id=[1,106] / model_type=\"gemma4_text\" num_key_value_heads=1 \
                   head_dim=8 global_head_dim=16 num_global_key_value_heads=null \
                   vocab_size=300 vocab_size_per_layer_input=300 hidden_size_per_layer_input=4 \
                   num_kv_shared_layers=1 use_double_wide_mlp=true num_experts=null \
                   final_logit_softcapping=30.0 sliding_window=512 rope_theta= \
                   layer_types=[\"sliding_attention\",\"full_attention\"] \
                   rope_parameters={\"full_attention\":{\"partial_rotary_factor\":0.25,\
                   \"rope_theta\":1000000.0,\"rope_type\":\"proportional\"},\
                   \"sliding_attention\":{\"rope_theta\":10000.0,\"rope_type\":\"default\"}}",
        tensors: &[
            INNER_LANGUAGE,
            ENDS,
            "model.embed_tokens_per_layer.weight V.8, \
             model.per_layer_model_projection.weight 8.H, \
             model.per_layer_projection_norm.weight 4, .layer_scalar 1",
            NORMS,
            NORMS_AROUND,
            FOR_EACH_LAYER,
            GEMMA_4,
            "model.layers.1.self_attn.v_proj.weight 16.H",
            "@0",
            FEED_FORWARD,
            "@1",
            ".mlp.gate_proj.weight D.H, .mlp.up_proj.weight D.H, .mlp.down_proj.weight H.D",
        ],
        readme: "",
    },
    Model {
        name: "gemma-4-tiny-A1B-it",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Gemma4ForConditionalGeneration\"] model_type=\"gemma4\" \
                   eos_token_id=[1,106] / model_type=\"gemma4_text\" num_key_value_heads=1 \
                   head_dim=8 global_head_dim=16 num_global_key_value_heads=1 \
                   vocab_size=300 vocab_size_per_layer_input=300 hidden_size_per_layer_input=0 \
                   num_kv_shared_layers=0 use_double_wide_mlp=false num_experts=3 \
                   top_k_experts=2 enable_moe_block=true moe_intermediate_size=8 \
                   final_logit_softcapping=30.0 sliding_window=1024 rope_theta= \
                   layer_types=[\"sliding_attention\",\"full_attention\"] \
                   rope_parameters={\"full_attention\":{\"partial_rotary_factor\":0.25,\
                   \"rope_theta\":1000000.0,\"rope_type\":\"proportional\"},\
                   \"sliding_attention\":{\"rope_theta\":10000.0,\"rope_type\":\"default\"}}",
        tensors: &[
            INNER_LANGUAGE,
            ENDS,
            NORMS,
            NORMS_AROUND,
            GEMMA_4,
            FEED_FORWARD,
            ".layer_scalar 1, .pre_feedforward_layernorm_2.weight H, \
             .post_feedforward_layernorm_1.weight H, .post_feedforward_layernorm_2.weight H, \
             .experts.down_proj E.H.X, .experts.gate_up_proj E.16.H, .router.scale H, \
             .router.per_expert_scale E, .router.proj.weight E.H",
        ],
        readme: "",
    },
    Model {
        name: "LFM3-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Lfm3ForCausalLM\"] model_type=\"lfm3\" num_hidden_layers=3 \
                   num_key_value_heads=2 head_dim=8 conv_L_cache=7 norm_eps=1e-05 rms_norm_eps= \
                   rope_theta= sliding_window=256 \
                   layer_types=[\"conv\",\"full_attention\",\"sliding_attention\"] \
                   rope_parameters={\"full_attention\":{\"partial_rotary_factor\":0.5,\
                   \"rope_theta\":1000000.0,\"rope_type\":\"proportional\"},\
                   \"sliding_attention\":{\"rope_theta\":10000,\"rope_type\":\"default\"}}",
        tensors: &[
            LFM3,
            "@0",
            CONVOLUTION,
            "@1-2",
            ATTENTION,
            NORMS_OF_HEADS,
            ".self_attn.gate_proj.weight 4.H",
        ],
        readme: "",
    },
    Model {
        name: "LFM3-Omni-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Lfm3OmniForConditionalGeneration\"] \
                   model_type=\"lfm3_omni\" / model_type=\"lfm3\" num_key_value_heads=2 \
                   head_dim=8 conv_L_cache=7 norm_eps=1e-05 rms_norm_eps= rope_theta= \
                   sliding_window=256 layer_types=[\"conv\",\"sliding_attention\"] \
                   rope_parameters={\"full_attention\":{\"partial_rotary_factor\":0.5,\
                   \"rope_theta\":1000000.0,\"rope_type\":\"default\"},\
                   \"sliding_attention\":{\"rope_theta\":10000,\"rope_type\":\"default\"}}",
        tensors: &[
            INNER_LANGUAGE,
            LFM3,
            "@0",
            CONVOLUTION,
            "@1",
            ATTENTION,
            NORMS_OF_HEADS,
            ".self_attn.gate_proj.weight 4.H, /model.codebook_embedding.weight 5.H, \
             /model.depth_decoder.mask_embedding 4, \
             /model.depth_decoder.model.layers.0.ffn_norm.weight 4",
        ],
        readme: "",
    },
    Model {
        name: "gpt-oss-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 2,
        settings: "architectures=[\"GptOssForCausalLM\"] model_type=\"gpt_oss\" hidden_size=32 \
                   intermediate_size=64 num_key_value_heads=2 head_dim=8 num_local_experts=3 \
                   num_experts_per_tok=2 sliding_window=128 rope_theta=150000 \
                   layer_types=[\"sliding_attention\",\"full_attention\"] \
                   quantization_config={\"quant_method\":\"mxfp4\"} tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            NORMS,
            ATTENTION,
            BIASES,
            GPT_OSS,
            ".mlp.experts.down_proj_blocks E.H.2.16, .mlp.experts.down_proj_scales E.H.2, \
             .mlp.experts.gate_up_proj_blocks E.128.1.16, \
             .mlp.experts.gate_up_proj_scales E.128.1",
        ],
        readme: "",
    },
    Model {
        name: "gpt-oss-tiny-BF16",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"GptOssForCausalLM\"] model_type=\"gpt_oss\" hidden_size=32 \
                   intermediate_size=64 num_key_value_heads=2 head_dim=8 num_local_experts=3 \
                   num_experts_per_tok=2 sliding_window=128 rope_theta=150000 \
                   layer_types=[\"sliding_attention\",\"full_attention\"] \
                   tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            NORMS,
            ATTENTION,
            BIASES,
            GPT_OSS,
            ".mlp.experts.down_proj E.I.H, .mlp.experts.gate_up_proj E.H.128",
        ],
        readme: "",
    },
    Model {
        name: "GLM-4.5-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Glm4MoeForCausalLM\"] model_type=\"glm4_moe\" \
                   num_key_value_heads=2 head_dim=8 n_routed_experts=3 n_shared_experts=2 \
                   num_experts_per_tok=2 moe_intermediate_size=8 first_k_dense_replace=1 \
                   routed_scaling_factor=1.5 num_nextn_predict_layers=1 use_qk_norm=true \
                   eos_token_id=[0,1] tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            "@0-2",
            NORMS,
            ATTENTION,
            BIASES,
            NORMS_OF_HEADS,
            "@0",
            FEED_FORWARD,
            "@1-2",
            EXPERTS,
            SHARED_EXPERTS,
            ".mlp.gate.e_score_correction_bias E",
            "@2",
            GUESSING,
        ],
        readme: "",
    },
    Model {
        name: "Solar-Open-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"SolarOpenForCausalLM\"] model_type=\"solar_open\" \
                   num_key_value_heads=2 head_dim=8 partial_rotary_factor=1.0 \
                   n_routed_experts=3 n_shared_experts=2 num_experts_per_tok=2 \
                   moe_intermediate_size=8 first_k_dense_replace=0 routed_scaling_factor=1.0 \
                   norm_topk_prob=true rope_scaling={\"type\":\"yarn\",\"factor\":2.0,\
                   \"original_max_position_embeddings\":65536} tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            NORMS,
            ATTENTION,
            EXPERTS,
            SHARED_EXPERTS,
            ".mlp.gate.e_score_correction_bias E",
        ],
        readme: "",
    },
    Model {
        name: "deepseek-moe-tiny-chat",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"DeepseekForCausalLM\"] model_type=\"deepseek\" \
                   num_key_value_heads=2 n_routed_experts=3 n_shared_experts=2 \
                   num_experts_per_tok=2 moe_intermediate_size=8 first_k_dense_replace=1 \
                   tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            NORMS,
            ATTENTION,
            "@0",
            FEED_FORWARD,
            "@1",
            EXPERTS,
            SHARED_EXPERTS,
        ],
        readme: "",
    },
    Model {
        name: "DeepSeek-V2-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"DeepseekV2ForCausalLM\"] model_type=\"deepseek_v2\" \
                   num_key_value_heads=4 kv_lora_rank=6 q_lora_rank=null qk_nope_head_dim=4 \
                   qk_rope_head_dim=2 v_head_dim=5 n_routed_experts=3 n_shared_experts=2 \
                   num_experts_per_tok=2 moe_intermediate_size=8 first_k_dense_replace=1 \
                   rope_scaling={\"beta_fast\":32,\"beta_slow\":1,\"factor\":40,\"mscale\":0.707,\
                   \"mscale_all_dim\":0.707,\"original_max_position_embeddings\":4096,\
                   \"type\":\"yarn\"} tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            NORMS,
            SHORT_KEYS,
            ".self_attn.q_proj.weight 24.H",
            "@0",
            FEED_FORWARD,
            "@1",
            EXPERTS,
            SHARED_EXPERTS,
        ],
        readme: "",
    },
    Model {
        name: "GLM-4.7-tiny-Flash",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"Glm4MoeLiteForCausalLM\"] model_type=\"glm4_moe_lite\" \
                   num_key_value_heads=4 kv_lora_rank=6 q_lora_rank=10 qk_nope_head_dim=4 \
                   qk_rope_head_dim=2 v_head_dim=5 n_routed_experts=3 n_shared_experts=2 \
                   num_experts_per_tok=2 moe_intermediate_size=8 first_k_dense_replace=1 \
                   routed_scaling_factor=1.8 norm_topk_prob=true num_nextn_predict_layers=1 \
                   tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            "@0-2",
            NORMS,
            SHORT_KEYS,
            SHORT_QUERIES,
            "@0",
            FEED_FORWARD,
            "@1-2",
            EXPERTS,
            SHARED_EXPERTS,
            ".mlp.gate.e_score_correction_bias E",
            "@2",
            GUESSING,
        ],
        readme: "",
    },
    Model {
        name: "Youtu-LLM-tiny",
        has_pieces: false,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"YoutuForCausalLM\"] model_type=\"youtu\" \
                   num_key_value_heads=4 kv_lora_rank=6 q_lora_rank=10 qk_nope_head_dim=4 \
                   qk_rope_head_dim=2 v_head_dim=5 rope_theta= \
                   rope_parameters={\"rope_theta\":1600000,\"rope_type\":\"default\"}",
        tensors: &[ENDS, HEAD, NORMS, SHORT_KEYS, SHORT_QUERIES, FEED_FORWARD],
        readme: "",
    },
    Model {
        name: "Nemotron-tiny-Instruct",
        has_pieces: true,
        ty: "BF16",
        files: 1,
        settings: "architectures=[\"NemotronForCausalLM\"] model_type=\"nemotron\" \
                   vocab_size=304 num_key_value_heads=2 norm_eps=1e-05 rms_norm_eps= \
                   partial_rotary_factor=0.5 tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            NORMS,
            ATTENTION,
            "model.norm.bias H, .input_layernorm.bias H, .post_attention_layernorm.bias H, \
             .mlp.up_proj.weight F.H, .mlp.down_proj.weight H.F",
        ],
        readme: "",
    },
    Model {
        name: "Nemotron-H-tiny",
        has_pieces: false,
        ty: "F16",
        files: 1,
        settings: "architectures=[\"NemotronHForCausalLM\"] model_type=\"nemotron_h\" \
                   vocab_size=49149 num_hidden_layers=3 hybrid_override_pattern=\"M-*\" \
                   num_key_value_heads=2 attention_head_dim=4 mamba_head_dim=8 d_head=8 \
                   mamba_num_heads=4 n_groups=2 ssm_state_size=4 conv_kernel=4 expand=2 \
                   layer_norm_epsilon=1e-05 tie_word_embeddings=false",
        tensors: &[
            NEMOTRON_H,
            RECURRENT,
            ATTENTION_ALONE,
            "backbone.layers.1.mixer.up_proj.weight F.H, \
             backbone.layers.1.mixer.down_proj.weight H.F",
        ],
        readme: "",
    },
    Model {
        name: "Nemotron-3-tiny-A1B",
        has_pieces: false,
        ty: "F16",
        files: 1,
        settings: "architectures=[\"NemotronHForCausalLM\"] model_type=\"nemotron_h\" \
                   num_hidden_layers=3 layers_block_type=[\"mamba\",\"moe\",\"attention\"] \
                   num_key_value_heads=2 head_dim=4 mamba_head_dim=8 d_head=8 mamba_num_heads=4 \
                   n_groups=2 ssm_state_size=4 conv_kernel=4 expand=2 n_routed_experts=3 \
                   n_shared_experts=1 num_experts_per_tok=2 n_group=1 moe_latent_size=6 \
                   moe_intermediate_size=8 moe_shared_expert_intermediate_size=12 \
                   norm_topk_prob=true routed_scaling_factor=2.5 num_nextn_predict_layers=1 \
                   layer_norm_epsilon=1e-05 tie_word_embeddings=false",
        tensors: &[
            NEMOTRON_H,
            RECURRENT,
            ATTENTION_ALONE,
            "backbone.layers.1.mixer.experts.#.up_proj.weight X.6, \
             backbone.layers.1.mixer.experts.#.down_proj.weight 6.X, \
             backbone.layers.1.mixer.gate.weight E.H, \
             backbone.layers.1.mixer.gate.e_score_correction_bias E, \
             backbone.layers.1.mixer.shared_experts.up_proj.weight S.H, \
             backbone.layers.1.mixer.shared_experts.down_proj.weight H.S, \
             backbone.layers.1.mixer.fc1_latent_proj.weight 6.H, \
             backbone.layers.1.mixer.fc2_latent_proj.weight H.6",
            "mtp.layers.0.eh_proj.weight H.32, mtp.layers.0.enorm.weight H, \
             mtp.layers.0.hnorm.weight H, mtp.layers.0.norm.weight H, \
             mtp.layers.0.mixer.q_proj.weight 16.H, mtp.layers.0.mixer.k_proj.weight 8.H, \
             mtp.layers.0.mixer.v_proj.weight 8.H, mtp.layers.0.mixer.o_proj.weight H.16, \
             mtp.layers.1.norm.weight H, mtp.layers.1.final_layernorm.weight H, \
             mtp.layers.1.mixer.experts.#.up_proj.weight X.6, \
             mtp.layers.1.mixer.experts.#.down_proj.weight 6.X, \
             mtp.layers.1.mixer.gate.weight E.H, \
             mtp.layers.1.mixer.shared_experts.up_proj.weight S.H, \
             mtp.layers.1.mixer.shared_experts.down_proj.weight H.S, \
             mtp.layers.1.mixer.fc1_latent_proj.weight 6.H, \
             mtp.layers.1.mixer.fc2_latent_proj.weight H.6",
        ],
        readme: "",
    },
    Model {
        name: "stablelm-2-tiny",
        has_pieces: false,
        ty: "F16",
        files: 1,
        settings: "architectures=[\"StableLmForCausalLM\"] model_type=\"stablelm\" \
                   num_key_value_heads=2 layer_norm_eps=1e-05 rms_norm_eps= \
                   partial_rotary_factor=0.5 qk_layernorm=true use_qkv_bias=true \
                   tie_word_embeddings=false",
        tensors: &[
            ENDS,
            HEAD,
            NORMS,
            ATTENTION,
            BIASES,
            FEED_FORWARD,
            "model.norm.bias H, .input_layernorm.bias H, .post_attention_layernorm.bias H, \
             .self_attn.q_layernorm.norms.0.weight P, .self_attn.q_layernorm.norms.1.weight P, \
             .self_attn.q_layernorm.norms.2.weight P, .self_attn.q_layernorm.norms.3.weight P, \
             .self_attn.k_layernorm.norms.0.weight P, .self_attn.k_layernorm.norms.1.weight P",
        ],
        readme: "",
    },
    Model {
        name: "pythia-tiny",
        has_pieces: false,
        ty: "F16",
        files: 1,
        settings: "architectures=[\"GPTNeoXForCausalLM\"] model_type=\"gpt_neox\" \
                   intermediate_size=64 layer_norm_eps=1e-05 rms_norm_eps= rope_theta= \
                   rotary_emb_base=10000 rotary_pct=0.5 use_parallel_residual=true \
                   hidden_act=\"gelu\" tie_word_embeddings=false",
        tensors: &["gpt_neox.embed_in.weight V.H, embed_out.weight V.H, \
             gpt_neox.final_layer_norm.weight H, gpt_neox.final_layer_norm.bias H, \
             gpt_neox.layers.@.input_layernorm.weight H, \
             gpt_neox.layers.@.input_layernorm.bias H, \
             gpt_neox.layers.@.post_attention_layernorm.weight H, \
             gpt_neox.layers.@.post_attention_layernorm.bias H, \
             gpt_neox.layers.@.attention.bias 1.1.8.8, gpt_neox.layers.@.attention.masked_bias -, \
             gpt_neox.layers.@.attention.rotary_emb.inv_freq 1, \
             gpt_neox.layers.@.attention.query_key_value.weight D.H, \
             gpt_neox.layers.@.attention.query_key_value.bias D, \
             gpt_neox.layers.@.attention.dense.weight H.H, \
             gpt_neox.layers.@.attention.dense.bias H, \
             gpt_neox.layers.@.mlp.dense_h_to_4h.weight I.H, \
             gpt_neox.layers.@.mlp.dense_h_to_4h.bias I, \
             gpt_neox.layers.@.mlp.dense_4h_to_h.weight H.I, \
             gpt_neox.layers.@.mlp.dense_4h_to_h.bias H"],
        readme: "",
    },
    Model {
        name: "gpt2-tiny",
        has_pieces: false,
        ty: "F32",
        files: 1,
        settings: "architectures=[\"GPT2LMHeadModel\"] model_type=\"gpt2\" n_embd=16 n_head=4 \
                   n_layer=2 n_ctx=2048 n_positions=2048 layer_norm_epsilon=1e-05 hidden_size= \
                   intermediate_size= num_attention_heads= num_hidden_layers= rms_norm_eps= \
                   max_position_embeddings= rope_theta= tie_word_embeddings=",
        tensors: &[
            "wte.weight V.H, wpe.weight 2048.H, ln_f.weight H, ln_f.bias H, h.@.ln_1.weight H, \
             h.@.ln_1.bias H, h.@.ln_2.weight H, h.@.ln_2.bias H, h.@.attn.bias 1.1.8.8, \
             h.@.attn.c_attn.weight H.D, h.@.attn.c_attn.bias D, h.@.attn.c_proj.weight H.H, \
             h.@.attn.c_proj.bias H, h.@.mlp.c_fc.weight H.64, h.@.mlp.c_fc.bias 64, \
             h.@.mlp.c_proj.weight 64.H, h.@.mlp.c_proj.bias H",
        ],
        readme: "",
    },
];

/// Parts settings from each other. They have no spaces in them.
fn settings_in(text: &str) -> Vec<(&str, &str)> {
    text.split_whitespace()
        .map(|setting| setting.split_once('=').unwrap())
        .collect()
}

/// The object with these members, where the later of two with a name counts. One without
/// a value takes the member away.
fn object(members: &[(&str, &str)]) -> String {
    let is_last = |at: usize| {
        members[at + 1..]
            .iter()
            .all(|(key, _)| *key != members[at].0)
    };
    let members: Vec<String> = (0..members.len())
        .filter(|&at| is_last(at) && !members[at].1.is_empty())
        .map(|at| format!("  \"{}\": {}", members[at].0, members[at].1))
        .collect();
    format!("{{\n{}\n}}\n", members.join(",\n"))
}

impl Model {
    pub fn config(&self) -> String {
        // A larger model has the settings of its part for text in one of its own.
        let (outer, inner) = match self.settings.split_once(" / ") {
            Some((outer, inner)) => (Some(outer), inner),
            None if self.settings.contains("text_config") => (Some(self.settings), ""),
            None => (None, self.settings),
        };
        let inner = object(&[settings_in(USUAL), settings_in(inner)].concat());
        let Some(outer) = outer else {
            return inner;
        };
        let mut outer = settings_in(outer);
        if !self.settings.contains("text_config") {
            outer.push(("text_config", &inner));
        }
        outer.push(("tie_word_embeddings", "true"));
        object(&outer)
    }

    /// A number among the settings, also of the part for text.
    fn setting(&self, key: &str) -> Option<usize> {
        let config = Json::parse(&without_infinities(&self.config())).unwrap();
        let text = config.get("text_config").unwrap_or(&config);
        text.get(key).and_then(Json::as_usize)
    }

    /// What a letter in a shape stands for.
    fn size(&self, letter: &str) -> usize {
        let setting = |key: &str| self.setting(key);
        let head = setting("head_dim").unwrap_or(4);
        match letter {
            "V" => setting("vocab_size").unwrap(),
            "H" => setting("hidden_size").unwrap_or(16),
            "F" => 24,
            "I" => setting("intermediate_size").unwrap(),
            "D" => 48,
            "Q" => 4 * head,
            "K" => setting("num_key_value_heads").unwrap() * head,
            "P" => head,
            "E" => 3,
            "X" => 8,
            "S" => 12,
            number => number.parse().unwrap(),
        }
    }

    /// Its tensors with their shapes.
    ///
    /// The lists have names and shapes. The letters of a shape are sizes, see
    /// [`Model::size`], and `-` is a single number. A name with an `@` is there in each
    /// layer, and one with a `#` for each expert. One that starts with a dot belongs to
    /// the usual layers. A list with an equals sign is what the names begin with in place
    /// of `model.`, but for those after a slash. One such as `@1-2` says to which layers the
    /// lists after it belong.
    fn tensors(&self) -> Vec<(String, Vec<usize>)> {
        let mut tensors = Vec::new();
        let count = self.setting("num_hidden_layers");
        let count = count.or(self.setting("n_layer")).unwrap();
        let start = self.tensors[0].strip_prefix('=').unwrap_or("model.");
        let mut layers = 0..count;
        for list in self.tensors.iter().filter(|list| !list.starts_with('=')) {
            if let Some(some) = list.strip_prefix('@') {
                let (first, last) = some.split_once('-').unwrap_or((some, some));
                layers = first.parse().unwrap()..last.parse::<usize>().unwrap() + 1;
                continue;
            }
            for tensor in list.split(", ") {
                let (name, shape) = tensor.split_once(' ').unwrap();
                let letters = shape.split('.').filter(|letter| *letter != "-");
                let shape: Vec<usize> = letters.map(|letter| self.size(letter)).collect();
                let name = match (name.split_at(1), name.strip_prefix("model.")) {
                    ((".", name), _) => format!("{start}layers.@.{name}"),
                    (("/", name), _) => name.to_string(),
                    (_, Some(name)) => format!("{start}{name}"),
                    _ => name.to_string(),
                };
                let layers = if name.contains('@') {
                    layers.clone()
                } else {
                    0..1
                };
                for layer in layers {
                    let name = name.replace('@', &layer.to_string());
                    for expert in 0..if name.contains('#') { 3 } else { 1 } {
                        tensors.push((name.replace('#', &expert.to_string()), shape.clone()));
                    }
                }
            }
        }
        tensors
    }

    /// Writes all of it into `folder`.
    pub fn write(&self, folder: &Path) {
        let write = |name: &str, text: &str| std::fs::write(folder.join(name), text).unwrap();
        write("config.json", &self.config());
        if !self.readme.is_empty() {
            write("README.md", self.readme);
        }
        if self.has_pieces {
            std::fs::write(folder.join("tokenizer.model"), pieces()).unwrap();
            write(
                "tokenizer_config.json",
                r#"{"add_bos_token": true, "add_eos_token": false, "bos_token": "<s>",
                    "eos_token": {"content": "</s>"}, "unk_token": "<unk>", "legacy": false,
                    "added_tokens_decoder": {"2": {"content": "</s>", "special": true},
                        "300": {"content": "<|user|>", "special": true}},
                    "tokenizer_class": "LlamaTokenizer",
                    "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}"}"#,
            );
            write("added_tokens.json", r#"{"<|user|>": 300}"#);
            if self.setting("vocab_size") == Some(300) {
                std::fs::remove_file(folder.join("added_tokens.json")).unwrap();
            }
        } else if self.name.starts_with("gemma-4") {
            let (tokenizer, config) = paired_pieces();
            write("tokenizer.json", &tokenizer);
            write("tokenizer_config.json", &config);
        } else {
            // The files of some need tokens with these names.
            let names: &[[&str; 2]] = match self.name {
                "Solar-Open-tiny" => &[
                    ["<|im_start|>", "<|startoftext|>"],
                    ["<repo_name>", "<unk>"],
                ],
                name if name.starts_with("GLM-4") => &[
                    ["<|im_start|>", "<|user|>"],
                    ["<repo_name>", "[gMASK]"],
                    ["<reponame>", "<|observation|>"],
                ],
                _ => &[],
            };
            // The one of 2025 has only the first.
            let count = if self.name == "GLM-4-tiny-0414" {
                1
            } else {
                names.len()
            };
            let named = |text: &str| {
                let names = names[..count].iter();
                names.fold(text.to_string(), |text, [old, new]| text.replace(old, new))
            };
            write(
                "tokenizer.json",
                &named(include_str!("../../tests/golden/convert-bpe.json")),
            );
            write(
                "tokenizer_config.json",
                &named(
                    r#"{"add_prefix_space": false, "bos_token": "<|im_start|>",
                    "eos_token": "<|im_end|>", "pad_token": "<|im_end|>",
                    "clean_up_tokenization_spaces": false, "tokenizer_class": "GPT2Tokenizer",
                    "chat_template": [{"name": "default", "template": "{{ messages }}"},
                        {"name": "tool_use", "template": "{{ tools }}"}]}"#,
                ),
            );
        }
        self.write_weights(folder);
    }

    fn write_weights(&self, folder: &Path) {
        let (tensors, mut rng) = (self.tensors(), Rng(0x5eed));
        let each = tensors.len().div_ceil(self.files);
        let mut places = Vec::new();
        for (index, some) in tensors.chunks(each).enumerate() {
            let name = match self.files {
                1 => "model.safetensors".to_string(),
                files => format!("model-{:05}-of-{files:05}.safetensors", index + 1),
            };
            let mut tensors = Vec::new();
            for (tensor, shape) in some {
                // Weights with 4 bits, and the numbers that they are multiplied with.
                let is_packed = tensor.ends_with("_blocks") || tensor.ends_with("_scales");
                let ty = if is_packed { "U8" } else { self.ty };
                let range = match () {
                    _ if tensor.ends_with("_blocks") => (0.0, 256.0),
                    _ if is_packed => (110.0, 124.0),
                    _ => (-0.1, 0.1),
                };
                let values = rng.floats(shape.iter().product(), range.0, range.1);
                tensors.push((tensor.clone(), ty, shape.clone(), values));
                places.push(format!("\"{tensor}\": \"{name}\""));
            }
            std::fs::write(folder.join(name), safetensors(&tensors)).unwrap();
        }
        if self.files > 1 {
            let index = format!("{{\"weight_map\": {{{}}}}}", places.join(", "));
            std::fs::write(folder.join("model.safetensors.index.json"), index).unwrap();
        }
    }
}

/// A tensor: its name, the type of its numbers, its shape and its values.
pub type Tensor = (String, &'static str, Vec<usize>, Vec<f32>);

/// A `safetensors` file with these tensors.
pub fn safetensors(tensors: &[Tensor]) -> Vec<u8> {
    let (mut entries, mut data) = (Vec::new(), Vec::new());
    for (name, ty, shape, values) in tensors {
        let start = data.len();
        for value in values {
            match *ty {
                "U8" => data.push(*value as u8),
                "F32" => data.extend(value.to_le_bytes()),
                "F16" => data.extend(f32_to_f16(*value).to_le_bytes()),
                _ => data.extend(((value.to_bits() >> 16) as u16).to_le_bytes()),
            }
        }
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{ty}\",\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}",
            data.len()
        ));
    }
    let header = format!(
        "{{\"__metadata__\":{{\"format\":\"pt\"}},{}}}",
        entries.join(",")
    );
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.extend(data);
    file
}

/// The rank of the adapters, and what their settings are.
pub const RANK: usize = 4;
const ADAPTER: &str = r#"{"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 4, "lora_alpha": 6,
    "base_model_name_or_path": "somebody/a-model", "use_rslora": false, "use_dora": false,
    "alpha_pattern": {}, "rank_pattern": {}, "init_lora_weights": true, "bias": "none"}"#;

impl Model {
    /// Writes a LoRA adapter for the model into `folder`. It changes every matrix but the
    /// tables of tokens and those with one of `without` in their names. With `with_table` it
    /// changes the table that reads tokens as well, and has a norm.
    pub fn write_adapter(&self, folder: &Path, without: &[&str], with_table: bool) {
        let mut rng = Rng(0xada);
        let mut tensors: Vec<Tensor> = Vec::new();
        let mut put = |name: String, shape: [usize; 2]| {
            let values = rng.floats(shape[0] * shape[1], -0.1, 0.1);
            tensors.push((name, self.ty, shape.to_vec(), values));
        };
        for (name, shape) in self.tensors() {
            let Some(module) = name.strip_suffix(".weight") else {
                continue;
            };
            let module = format!("base_model.model.{module}");
            let is_table = TABLES.iter().any(|table| module.ends_with(table));
            let &[rows, cols] = &shape[..] else {
                continue;
            };
            if is_table {
                if with_table && !module.ends_with("lm_head") {
                    put(format!("{module}.lora_embedding_A"), [RANK, rows]);
                    put(format!("{module}.lora_embedding_B"), [cols, RANK]);
                }
                continue;
            }
            if without.iter().any(|part| module.contains(part)) {
                continue;
            }
            // GPT-2 has a row for each input. StarCoder2 only has the names.
            let is_turned = self.name == "gpt2-tiny" && module.contains(".c_");
            let (outputs, inputs) = match is_turned {
                true => (cols, rows),
                false => (rows, cols),
            };
            put(format!("{module}.lora_A.weight"), [RANK, inputs]);
            put(format!("{module}.lora_B.weight"), [outputs, RANK]);
        }
        if with_table {
            let norm = "base_model.model.model.layers.0.input_layernorm.weight".to_string();
            let values = rng.floats(16, -0.1, 0.1);
            tensors.push((norm, self.ty, vec![16], values));
        }
        std::fs::create_dir_all(folder).unwrap();
        std::fs::write(folder.join("adapter_config.json"), ADAPTER).unwrap();
        let file = safetensors(&tensors);
        std::fs::write(folder.join("adapter_model.safetensors"), file).unwrap();
    }
}

/// The names of the matrices that have a row for each token.
const TABLES: [&str; 9] = [
    "embed_tokens",
    "embed_tokens_per_layer",
    "embeddings",
    "embed_in",
    "wte",
    "wpe",
    "lm_head",
    "embed_out",
    "shared_head.head",
];

/// A `tokenizer.model` with the tokens of a purpose, one for each byte, and a few more.
fn pieces() -> Vec<u8> {
    let mut file = Vec::new();
    let mut put = |text: &str, score: f32, kind: u8| {
        let mut piece = vec![0x0a, text.len() as u8];
        piece.extend(text.as_bytes());
        piece.push(0x15);
        piece.extend(score.to_le_bytes());
        piece.extend([0x18, kind]);
        file.extend([0x0a, piece.len() as u8]);
        file.extend(piece);
    };
    put("<unk>", 0.0, 2);
    put("<s>", 0.0, 3);
    put("</s>", 0.0, 3);
    for byte in 0..=255 {
        put(&format!("<0x{byte:02X}>"), 0.0, 6);
    }
    let words = "\u{2581}t he \u{2581}the in er \u{2581}a on re \u{2581}s en at or \u{2581}w es \
                 \u{2581}of nd \u{2581} e t a o i n s r h l d u c m f w g y p b";
    for (rank, text) in words.split(' ').enumerate() {
        put(text, -(rank as f32), 1);
    }
    for rank in words.split(' ').count()..41 {
        put(&format!("<unused{rank}>"), 0.0, 4);
    }
    // How it was made: of pairs, with bytes for what has no token, and with a space
    // before each text.
    file.extend([0x12, 5, 0x18, 2, 0x98, 0x02, 1]);
    file.extend([0x1a, 6, 0x18, 1, 0x20, 0, 0x28, 1]);
    file
}

/// The vocabulary of a small Gemma 4, `tokenizer.json` and `tokenizer_config.json`. Its
/// tokens are like those of a `tokenizer.model`, with a list of pairs that are joined.
fn paired_pieces() -> (String, String) {
    // A name for what each is for, as its settings have it.
    let special = [
        ("pad", "<pad>"),
        ("eos", "<eos>"),
        ("bos", "<bos>"),
        ("unk", "<unk>"),
        ("mask", "<mask>"),
        ("stc", "<|tool_call>"),
        ("etc", "<tool_call|>"),
        ("str", "<|tool_response>"),
        ("etr", "<tool_response|>"),
        ("escape", "<|\\\"|>"),
        ("soc", "<|channel>"),
        ("eoc", "<channel|>"),
        ("sot", "<|turn>"),
        ("eot", "<turn|>"),
    ];
    let mut tokens: Vec<String> = special.iter().map(|(_, text)| text.to_string()).collect();
    tokens.push("[multimodal]".to_string());
    tokens.extend((0..=255).map(|byte| format!("<0x{byte:02X}>")));
    let letters = "\u{2581} e t a o i n s r h l d u c m f w g y p b";
    tokens.extend(letters.split(' ').map(str::to_string));
    let pairs = [
        "\u{2581} t",
        "h e",
        "\u{2581}t he",
        "i n",
        "e r",
        "\u{2581} a",
        "o n",
    ];
    tokens.extend(pairs.iter().map(|pair| pair.replace(' ', "")));
    let numbered = tokens.iter().enumerate();
    let numbered: Vec<String> = numbered
        .map(|(id, text)| format!("\"{text}\": {id}"))
        .collect();
    let pairs = pairs.map(|pair| format!("[\"{}\"]", pair.replace(' ', "\", \"")));
    // One is written as text, though it is not joined of pairs. Another one comes after
    // all others.
    let mut added: Vec<_> = (0..special.len())
        .map(|id| (id, special[id].1, true))
        .collect();
    added.push((special.len(), "[multimodal]", false));
    added.push((tokens.len(), "<image_soft_token>", false));
    let added: Vec<String> = added
        .iter()
        .map(|(id, text, is_special)| {
            format!(
                "{{\"id\": {id}, \"content\": \"{text}\", \"single_word\": false, \"lstrip\": false, \
                 \"rstrip\": false, \"normalized\": false, \"special\": {is_special}}}"
            )
        })
        .collect();
    let tokenizer = format!(
        r#"{{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [{}],
        "normalizer": {{"type": "Replace", "pattern": {{"String": " "}}, "content": "{space}"}},
        "pre_tokenizer": {{"type": "Split", "pattern": {{"String": " "}},
            "behavior": "MergedWithPrevious", "invert": false}},
        "post_processor": null,
        "decoder": {{"type": "Sequence", "decoders": [
            {{"type": "Replace", "pattern": {{"String": "{space}"}}, "content": " "}},
            {{"type": "ByteFallback"}}, {{"type": "Fuse"}}]}},
        "model": {{"type": "BPE", "dropout": null, "unk_token": "<unk>",
            "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": true,
            "byte_fallback": true, "ignore_merges": false, "vocab": {{{}}}, "merges": [{}]}}}}"#,
        added.join(", "),
        numbered.join(", "),
        pairs.join(", "),
        space = '\u{2581}',
    );
    let named = |some: &[(&str, &str)]| -> String {
        let some = some.iter();
        let some = some.map(|(name, text)| format!("\"{name}_token\": \"{text}\""));
        some.collect::<Vec<_>>().join(", ")
    };
    let config = format!(
        r#"{{{}, "extra_special_tokens": {{{}}}, "tokenizer_class": "GemmaTokenizer"}}"#,
        named(&special[..5]),
        named(&special[5..]),
    );
    (tokenizer, config)
}
