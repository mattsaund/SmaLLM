//! Whole files against those of llama.cpp.
//!
//! The models here are folders as Hugging Face has them. They have the settings of real
//! models with small sizes, and random weights. `tests/golden/convert.txt` has the
//! checksum of what llama.cpp's `convert_hf_to_gguf.py` makes of each one. To write it
//! anew:
//!
//! ```sh
//! SMALLM_LLAMA_CONVERT="python3 /path/to/convert_hf_to_gguf.py" \
//!     cargo test --lib convert::tests::record -- --ignored
//! ```
//!
//! They share two vocabularies. One is a `tokenizer.model` with a few pieces. The other
//! is `tests/golden/convert-bpe.json`, a part of the one of SmolLM2 (Apache License 2.0):
//! the tokens and the pairs that split the text by which llama.cpp recognizes a
//! vocabulary. They have their old numbers, so it is recognized like the whole one.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

use super::*;
use crate::checksum::Checksum;
use crate::tensor::f16::f32_to_f16;
use crate::testing::Rng;

/// A model that is made for the test.
struct Model {
    /// The name of its folder, from which much is read.
    name: &'static str,
    /// Whether its vocabulary is a `tokenizer.model`.
    has_pieces: bool,
    /// What its weights are stored as, and in how many files.
    ty: &'static str,
    files: usize,
    /// Its settings beside [`USUAL`]. Those after a slash are the ones of its part for
    /// text, and the usual ones belong there too.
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
const MODELS: [Model; 49] = [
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
];

/// The types that the models are converted to. All of them are only tried with the
/// first few models, as the numbers become the same ones in the others.
const TYPES: [&str; 4] = ["auto", "f32", "f16", "bf16"];
const WITH_ALL_TYPES: [&str; 3] = [
    "Tiny-Llama-3B-Instruct-v0.2",
    "Qwen2-tiny",
    "gemma-2-tiny-it",
];

/// Parts settings from each other. They have no spaces in them.
fn settings_in(text: &str) -> Vec<(&str, &str)> {
    text.split_whitespace()
        .map(|setting| setting.split_once('=').unwrap())
        .collect()
}

/// The object with these members, where the later of two with a name counts.
fn object(members: &[(&str, &str)]) -> String {
    let is_last = |at: usize| {
        members[at + 1..]
            .iter()
            .all(|(key, _)| *key != members[at].0)
    };
    let members: Vec<String> = (0..members.len())
        .filter(|&at| is_last(at))
        .map(|at| format!("  \"{}\": {}", members[at].0, members[at].1))
        .collect();
    format!("{{\n{}\n}}\n", members.join(",\n"))
}

impl Model {
    fn config(&self) -> String {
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
            "H" => 16,
            "F" => 24,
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
    /// of `model.`, but for those after a slash.
    fn tensors(&self) -> Vec<(String, Vec<usize>)> {
        let mut tensors = Vec::new();
        let layers = self.setting("num_hidden_layers").unwrap();
        let start = self.tensors[0].strip_prefix('=').unwrap_or("model.");
        let lists = self.tensors.iter().filter(|list| !list.starts_with('='));
        for tensor in lists.flat_map(|list| list.split(", ")) {
            let (name, shape) = tensor.split_once(' ').unwrap();
            let letters = shape.split('.').filter(|letter| *letter != "-");
            let shape: Vec<usize> = letters.map(|letter| self.size(letter)).collect();
            let name = match (name.split_at(1), name.strip_prefix("model.")) {
                ((".", name), _) => format!("{start}layers.@.{name}"),
                (("/", name), _) => name.to_string(),
                (_, Some(name)) => format!("{start}{name}"),
                _ => name.to_string(),
            };
            for layer in 0..if name.contains('@') { layers } else { 1 } {
                let name = name.replace('@', &layer.to_string());
                for expert in 0..if name.contains('#') { 3 } else { 1 } {
                    tensors.push((name.replace('#', &expert.to_string()), shape.clone()));
                }
            }
        }
        tensors
    }

    /// Writes all of it into `folder`.
    fn write(&self, folder: &Path) {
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
        } else {
            // The files of a GLM-4 need a token with this name.
            let named = |text: &str| match self.name.starts_with("GLM-4") {
                true => text.replace("<|im_start|>", "<|user|>"),
                false => text.to_string(),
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
            let (mut entries, mut data) = (Vec::new(), Vec::new());
            for (tensor, shape) in some {
                let start = data.len();
                for value in rng.floats(shape.iter().product(), -0.1, 0.1) {
                    match self.ty {
                        "F32" => data.extend(value.to_le_bytes()),
                        "F16" => data.extend(f32_to_f16(value).to_le_bytes()),
                        _ => data.extend(((value.to_bits() >> 16) as u16).to_le_bytes()),
                    }
                }
                entries.push(format!(
                    "\"{tensor}\":{{\"dtype\":\"{}\",\"shape\":{shape:?},\
                     \"data_offsets\":[{start},{}]}}",
                    self.ty,
                    data.len()
                ));
                places.push(format!("\"{tensor}\": \"{name}\""));
            }
            let header = format!(
                "{{\"__metadata__\":{{\"format\":\"pt\"}},{}}}",
                entries.join(",")
            );
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend(header.as_bytes());
            file.extend(data);
            std::fs::write(folder.join(name), file).unwrap();
        }
        if self.files > 1 {
            let index = format!("{{\"weight_map\": {{{}}}}}", places.join(", "));
            std::fs::write(folder.join("model.safetensors.index.json"), index).unwrap();
        }
    }
}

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

/// A folder for the files of a test, which is empty.
fn folder(name: &str) -> PathBuf {
    let folder = std::env::temp_dir().join(format!("smallm-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

fn checksum(file: &[u8]) -> String {
    let mut sum = Checksum::default();
    sum.add(file);
    format!("{:016x}", sum.value())
}

/// Everything that is tried: the models and the types.
fn tries() -> impl Iterator<Item = (&'static Model, &'static str)> {
    MODELS.iter().flat_map(|model| {
        let has_all = WITH_ALL_TYPES.contains(&model.name);
        let types = if has_all { &TYPES[..] } else { &TYPES[..1] };
        types.iter().map(move |ty| (model, *ty))
    })
}

/// Converts the model in `folder`.
fn converted(folder: &Path, ty: &str) -> Vec<u8> {
    let options = Options {
        mix: Mix::from_name(ty),
        ..Options::default()
    };
    let model = Conversion::new(folder, &options).unwrap();
    let mut file = Vec::new();
    let pool = ThreadPool::new(2);
    model.write_to(&mut file, &pool, &mut |_| {}).unwrap();
    assert_eq!(file.len() as u64, model.file_size());
    file
}

/// The files are those of `convert_hf_to_gguf.py`, to the last byte.
#[test]
fn files_are_those_of_llama_cpp() {
    let folder = folder("converted");
    let golden = include_str!("../../tests/golden/convert.txt");
    let golden: Vec<&str> = golden
        .lines()
        .filter(|line| !line.starts_with('#'))
        .collect();
    let mut wrong = Vec::new();
    for model in &MODELS {
        let own = folder.join(model.name);
        std::fs::create_dir(&own).unwrap();
        model.write(&own);
        for (_, ty) in tries().filter(|(other, _)| std::ptr::eq(*other, model)) {
            let line = format!("{} {ty} {}", model.name, checksum(&converted(&own, ty)));
            if !golden.contains(&&line[..]) {
                wrong.push(line);
            }
        }
        std::fs::remove_dir_all(&own).unwrap();
    }
    std::fs::remove_dir_all(&folder).unwrap();
    assert_eq!(golden.len(), tries().count());
    assert!(
        wrong.is_empty(),
        "{} differ:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// A model may be quantized while it is converted. That gives the same file as one after
/// the other.
#[test]
fn one_step_is_as_good_as_two() {
    for name in [
        "Qwen1.5-MoE-tiny-Chat",
        "Qwen3.5-MoE-tiny",
        "granite-9.0-h-tiny",
    ] {
        let model = MODELS.iter().find(|model| model.name == name);
        steps_make_no_difference(model.unwrap());
    }
}

fn steps_make_no_difference(model: &Model) {
    let folder = folder("one-step");
    model.write(&folder);
    let pool = ThreadPool::new(2);
    let first = Gguf::from_bytes(converted(&folder, "auto")).unwrap();
    for mix in [Mix::Q4KM, Mix::Q8_0, Mix::F16] {
        let options = quantize::Options::new(mix);
        let mut two = Vec::new();
        let plan = Plan::new(&first, &options).unwrap();
        plan.write_to(&mut two, &pool, &mut |_| {}).unwrap();

        let wanted = Options {
            mix: (mix != Mix::F16).then_some(mix),
            ..Options::default()
        };
        let model = Conversion::new(&folder, &wanted).unwrap();
        let file = model.file().unwrap();
        let mut one = Vec::new();
        let plan = model.plan(&file, &options).unwrap();
        plan.write_to(&mut one, &pool, &mut |_| {}).unwrap();
        assert!(one == two, "{} {mix:?}", folder.display());
    }
    std::fs::remove_dir_all(&folder).unwrap();
}

/// What cannot be converted is refused with a reason, before anything is written.
#[test]
fn others_are_refused() {
    let folder = folder("refused");
    let model = &MODELS[0];
    let error = |options: &Options| match Conversion::new(&folder, options) {
        Ok(_) => String::from("it was taken"),
        Err(error) => error.to_string(),
    };
    let usual = Options::default();
    let config = model.config();
    let write = |config: &str| std::fs::write(folder.join("config.json"), config).unwrap();
    model.write(&folder);

    write(&config.replace("LlamaForCausalLM", "AnotherForCausalLM"));
    assert!(error(&usual).contains("AnotherForCausalLM"));
    write(&config.replacen('{', "{\"quantization_config\": {\"bits\": 4},", 1));
    assert!(error(&usual).contains("quantized already"));
    write(&config.replace("\"vocab_size\": 304", "\"vocab_size\": 100"));
    assert!(error(&usual).contains("100 tokens"), "{}", error(&usual));
    write(&config);
    assert_eq!(error(&usual), "it was taken");

    std::fs::remove_file(folder.join("model-00002-of-00002.safetensors")).unwrap();
    assert!(error(&usual).contains("model-00002-of-00002.safetensors"));
    std::fs::remove_dir_all(&folder).unwrap();
}

/// Writes `tests/golden/convert.txt` with the program that `SMALLM_LLAMA_CONVERT` names,
/// as the text above says.
#[test]
#[ignore = "needs llama.cpp's converter"]
fn record() {
    let program = std::env::var("SMALLM_LLAMA_CONVERT").expect("where is convert_hf_to_gguf.py?");
    let words: Vec<&str> = program.split_whitespace().collect();
    let folder = folder("record-converted");
    let mut text = "# Checksums (XXH64) of the files that llama.cpp's convert_hf_to_gguf.py makes \
                    of the\n# models of src/convert/tests.rs. That file says how they are made.\n"
        .to_string();
    for (model, ty) in tries() {
        let own = folder.join(model.name);
        if !own.is_dir() {
            std::fs::create_dir(&own).unwrap();
            model.write(&own);
        }
        let new = folder.join("new.gguf");
        let mut command = Command::new(words[0]);
        command.args(&words[1..]).arg(&own).arg("--outfile");
        command.arg(&new).args(["--outtype", ty]);
        let output = command.output().unwrap();
        let said = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{} {ty}:\n{said}", model.name);
        let file = std::fs::read(&new).unwrap();
        writeln!(text, "{} {ty} {}", model.name, checksum(&file)).unwrap();
        // Another one of ours is kept beside it, to look for the difference.
        if let Ok(kept) = std::env::var("SMALLM_KEEP") {
            let ours = converted(&own, ty);
            if ours != file {
                let path = Path::new(&kept).join(format!("{}-{ty}", model.name));
                std::fs::write(path.with_extension("ours"), ours).unwrap();
                std::fs::write(path.with_extension("theirs"), file).unwrap();
            }
        }
    }
    std::fs::remove_dir_all(&folder).unwrap();
    let own = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/convert.txt");
    std::fs::write(own, text).unwrap();
}
