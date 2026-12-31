//! The families of models that can be converted.

use super::config::Config;
use crate::error::{Error, Result};
use crate::json::Json;

/// Families that are alike in how they are converted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Nothing about it is special.
    Plain,
    Llama,
    Ministral3,
    Apertus,
    Granite,
    /// Granite 4, with recurrent layers or without.
    GraniteHybrid,
    Qwen,
    QwenExperts,
    /// A Qwen with recurrent layers, whose attention is linear.
    QwenLinear,
    Gemma,
    Gemma2,
    Gemma3,
    Phi2,
    Phi3,
    PhiExperts,
    Olmo,
    Olmo2,
    OlmoExperts,
    SeedOss,
    Lfm2,
    Lfm2Experts,
    Exaone,
    Exaone4,
    Ernie,
    ErnieExperts,
    Hunyuan,
    Cohere,
    Cohere2,
    Glm4,
    MiniCpm,
    Mamba,
    Mamba2,
    FalconH1,
    Gemma3n,
    Gemma4,
    Lfm3,
    GptOss,
    /// GLM-4.5 and those like it.
    GlmExperts,
    /// The first one with experts.
    DeepSeek,
    /// Those after it, which keep a short vector in place of keys and values.
    DeepSeek2,
    Nemotron,
    /// The later ones, with recurrent layers.
    NemotronH,
    StableLm,
    GptNeoX,
    Gpt2,
}

impl Kind {
    /// Whether `post_attention_layernorm` is a norm of the attention. Elsewhere it is
    /// the one before the feed forward part, whatever its name.
    pub fn has_norm_after_attention(self) -> bool {
        matches!(
            self,
            Kind::Gemma2
                | Kind::Gemma3
                | Kind::Gemma3n
                | Kind::Gemma4
                | Kind::Olmo2
                | Kind::SeedOss
                | Kind::Exaone4
                | Kind::QwenLinear
                | Kind::GlmExperts
                | Kind::GptOss
                | Kind::NemotronH
        )
    }

    /// Whether the rows of its queries and keys are in the order that Hugging Face's
    /// library computes with. GGUF files have them as they were trained.
    pub fn is_reordered(self) -> bool {
        matches!(
            self,
            Kind::Llama
                | Kind::Ministral3
                | Kind::Granite
                | Kind::GraniteHybrid
                | Kind::Olmo
                | Kind::MiniCpm
                | Kind::DeepSeek
                | Kind::NemotronH
        )
    }

    /// Whether its files have the norms less one.
    pub fn has_norms_less_one(self) -> bool {
        matches!(
            self,
            Kind::Gemma | Kind::Gemma2 | Kind::Gemma3 | Kind::QwenLinear | Kind::Nemotron
        )
    }
}

/// A family of models.
pub struct Family {
    /// What `config.json` calls its models.
    pub classes: &'static [&'static str],
    /// What GGUF files call it.
    pub name: &'static str,
    pub kind: Kind,
    /// What Hugging Face's library takes for settings that `config.json` leaves out.
    defaults: &'static str,
}

/// Every family. llama.cpp's converter reads the settings of some as they are, without
/// what the library takes for missing ones. Those have no defaults here either.
pub const FAMILIES: [Family; 65] = [
    Family {
        classes: &["LlamaForCausalLM", "LLaMAForCausalLM"],
        name: "llama",
        kind: Kind::Llama,
        defaults: "vocab_size=32000 max_position_embeddings=2048 rms_norm_eps=1e-6 \
                   rope_theta=10000.0",
    },
    Family {
        // The text model of SmolVLM.
        classes: &["VLlama3ForCausalLM"],
        name: "llama",
        kind: Kind::Llama,
        defaults: "vocab_size=32000 num_attention_heads=32 max_position_embeddings=2048 \
                   rms_norm_eps=1e-6 rope_theta=10000.0",
    },
    Family {
        classes: &["MistralForCausalLM"],
        name: "llama",
        kind: Kind::Llama,
        defaults: "vocab_size=32000 num_key_value_heads=8 max_position_embeddings=131072 \
                   rms_norm_eps=1e-6 rope_theta=10000.0",
    },
    Family {
        classes: &["MixtralForCausalLM"],
        name: "llama",
        kind: Kind::Llama,
        defaults: "vocab_size=32000 num_key_value_heads=8 max_position_embeddings=131072 \
                   rms_norm_eps=1e-5 rope_theta=1000000.0 num_experts_per_tok=2 \
                   num_local_experts=8",
    },
    Family {
        classes: &["Mistral3ForConditionalGeneration", "Ministral3ForCausalLM"],
        name: "mistral3",
        kind: Kind::Ministral3,
        defaults: "vocab_size=32000 num_key_value_heads=8 max_position_embeddings=131072 \
                   rms_norm_eps=1e-6 rope_theta=10000.0",
    },
    Family {
        classes: &["SmolLM3ForCausalLM"],
        name: "smollm3",
        kind: Kind::Llama,
        defaults: "vocab_size=128256 num_key_value_heads=4 max_position_embeddings=32768 \
                   rms_norm_eps=1e-6 rope_theta=2000000.0 no_rope_layer_interval=4",
    },
    Family {
        classes: &["ArceeForCausalLM"],
        name: "arcee",
        kind: Kind::Llama,
        defaults: "vocab_size=32000 max_position_embeddings=4096 rms_norm_eps=1e-5 \
                   rope_theta=10000.0",
    },
    Family {
        classes: &["ApertusForCausalLM"],
        name: "apertus",
        kind: Kind::Apertus,
        defaults: "vocab_size=131072 max_position_embeddings=65536 rms_norm_eps=1e-5 \
                   rope_theta=12000000.0 \
                   rope_scaling={\"rope_type\":\"llama3\",\"factor\":8.0,\
                   \"original_max_position_embeddings\":8192,\"low_freq_factor\":1.0,\
                   \"high_freq_factor\":4.0}",
    },
    Family {
        classes: &["GraniteForCausalLM"],
        name: "granite",
        kind: Kind::Granite,
        defaults: "vocab_size=32000 max_position_embeddings=2048 rms_norm_eps=1e-6 \
                   rope_theta=10000.0 embedding_multiplier=1.0 logits_scaling=1.0 \
                   residual_multiplier=1.0 attention_multiplier=1.0",
    },
    Family {
        classes: &["GraniteMoeForCausalLM", "GraniteMoeSharedForCausalLM"],
        name: "granitemoe",
        kind: Kind::Granite,
        defaults: "vocab_size=32000 max_position_embeddings=2048 rms_norm_eps=1e-6 \
                   rope_theta=10000.0 embedding_multiplier=1.0 logits_scaling=1.0 \
                   residual_multiplier=1.0 attention_multiplier=1.0 num_local_experts=8 \
                   num_experts_per_tok=2",
    },
    Family {
        classes: &["GraniteMoeHybridForCausalLM", "BambaForCausalLM"],
        name: "granitehybrid",
        kind: Kind::GraniteHybrid,
        defaults: "",
    },
    Family {
        classes: &["Qwen2ForCausalLM", "Qwen2Model"],
        name: "qwen2",
        kind: Kind::Qwen,
        defaults: "vocab_size=151936 num_key_value_heads=32 max_position_embeddings=32768 \
                   rms_norm_eps=1e-6 rope_theta=10000.0",
    },
    Family {
        classes: &["Qwen3ForCausalLM", "Qwen3Model"],
        name: "qwen3",
        kind: Kind::Qwen,
        defaults: "vocab_size=151936 num_key_value_heads=32 max_position_embeddings=32768 \
                   rms_norm_eps=1e-6 rope_theta=10000.0 head_dim=128",
    },
    Family {
        classes: &["Qwen2MoeForCausalLM"],
        name: "qwen2moe",
        kind: Kind::QwenExperts,
        defaults: "vocab_size=151936 num_key_value_heads=16 max_position_embeddings=32768 \
                   rms_norm_eps=1e-6 rope_theta=10000.0 moe_intermediate_size=1408 \
                   shared_expert_intermediate_size=5632 num_experts_per_tok=4 num_experts=60",
    },
    Family {
        classes: &["Qwen3MoeForCausalLM"],
        name: "qwen3moe",
        kind: Kind::QwenExperts,
        defaults: "vocab_size=151936 num_key_value_heads=4 max_position_embeddings=32768 \
                   rms_norm_eps=1e-6 rope_theta=10000.0 moe_intermediate_size=768 \
                   num_experts_per_tok=8 num_experts=128",
    },
    Family {
        classes: &[
            "Qwen2VLForConditionalGeneration",
            "Qwen2_5_VLForConditionalGeneration",
        ],
        name: "qwen2vl",
        kind: Kind::Qwen,
        defaults: "vocab_size=152064 num_key_value_heads=8 max_position_embeddings=32768 \
                   rms_norm_eps=1e-5 rope_theta=1000000.0",
    },
    Family {
        classes: &["Qwen3VLForConditionalGeneration"],
        name: "qwen3vl",
        kind: Kind::Qwen,
        defaults: "vocab_size=151936 num_key_value_heads=32 max_position_embeddings=128000 \
                   rms_norm_eps=1e-6 rope_theta=5000000.0 head_dim=128",
    },
    Family {
        classes: &["Qwen3VLMoeForConditionalGeneration"],
        name: "qwen3vlmoe",
        kind: Kind::QwenExperts,
        defaults: "vocab_size=151936 num_key_value_heads=16 max_position_embeddings=128000 \
                   rms_norm_eps=1e-6 rope_theta=5000000.0 moe_intermediate_size=1408 \
                   num_experts_per_tok=4 num_experts=60",
    },
    Family {
        classes: &["Qwen3NextForCausalLM"],
        name: "qwen3next",
        kind: Kind::QwenLinear,
        defaults: "vocab_size=151936 num_key_value_heads=2 max_position_embeddings=32768 \
                   rms_norm_eps=1e-6 rope_theta=10000.0 partial_rotary_factor=0.25 \
                   head_dim=256 linear_conv_kernel_dim=4 linear_key_head_dim=128 \
                   linear_value_head_dim=128 linear_num_key_heads=16 \
                   linear_num_value_heads=32 moe_intermediate_size=512 \
                   shared_expert_intermediate_size=512 num_experts_per_tok=10 num_experts=512",
    },
    Family {
        classes: &[
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5ForCausalLM",
            "Qwen3_5TextModel",
        ],
        name: "qwen35",
        kind: Kind::QwenLinear,
        defaults: "",
    },
    Family {
        classes: &[
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen3_5MoeForCausalLM",
        ],
        name: "qwen35moe",
        kind: Kind::QwenLinear,
        defaults: "",
    },
    Family {
        classes: &["GemmaForCausalLM"],
        name: "gemma",
        kind: Kind::Gemma,
        defaults: "vocab_size=256000 num_key_value_heads=16 head_dim=256 \
                   max_position_embeddings=8192 rms_norm_eps=1e-6 rope_theta=10000.0",
    },
    Family {
        classes: &["Gemma2ForCausalLM"],
        name: "gemma2",
        kind: Kind::Gemma2,
        defaults: "vocab_size=256000 num_key_value_heads=4 head_dim=256 \
                   max_position_embeddings=8192 rms_norm_eps=1e-6 rope_theta=10000.0 \
                   sliding_window=4096 attn_logit_softcapping=50.0 final_logit_softcapping=30.0",
    },
    Family {
        classes: &["Gemma3ForCausalLM", "Gemma3ForConditionalGeneration"],
        name: "gemma3",
        kind: Kind::Gemma3,
        // The files of the larger ones say little more than how large they are.
        defaults: "vocab_size=262208 hidden_size=2304 intermediate_size=9216 \
                   num_hidden_layers=26 num_attention_heads=8 num_key_value_heads=4 \
                   head_dim=256 max_position_embeddings=131072 rms_norm_eps=1e-6 \
                   rope_theta=1000000.0 rope_local_base_freq=10000.0 sliding_window=4096",
    },
    Family {
        classes: &["PhiForCausalLM"],
        name: "phi2",
        kind: Kind::Phi2,
        defaults: "vocab_size=51200 max_position_embeddings=2048 layer_norm_eps=1e-5 \
                   partial_rotary_factor=0.5",
    },
    Family {
        classes: &["Phi3ForCausalLM"],
        name: "phi3",
        kind: Kind::Phi3,
        defaults: "vocab_size=32064 max_position_embeddings=4096 \
                   original_max_position_embeddings=4096 rms_norm_eps=1e-5 rope_theta=10000.0 \
                   partial_rotary_factor=1.0",
    },
    Family {
        classes: &["PhiMoEForCausalLM"],
        name: "phimoe",
        kind: Kind::PhiExperts,
        defaults: "vocab_size=32064 num_key_value_heads=8 max_position_embeddings=131072 \
                   rms_norm_eps=1e-5 rope_theta=1000000.0 num_experts_per_tok=2 \
                   num_local_experts=16",
    },
    Family {
        classes: &["OlmoForCausalLM", "OLMoForCausalLM"],
        name: "olmo",
        kind: Kind::Olmo,
        defaults: "vocab_size=50304 max_position_embeddings=2048 rope_theta=10000.0",
    },
    Family {
        classes: &["Olmo2ForCausalLM"],
        name: "olmo2",
        kind: Kind::Olmo2,
        defaults: "vocab_size=50304 max_position_embeddings=2048 rms_norm_eps=1e-5 \
                   rope_theta=10000.0",
    },
    Family {
        classes: &["Olmo3ForCausalLM"],
        name: "olmo2",
        kind: Kind::Olmo2,
        defaults: "vocab_size=50304 max_position_embeddings=2048 rms_norm_eps=1e-5 \
                   rope_theta=10000.0 sliding_window=4096",
    },
    Family {
        classes: &["OlmoeForCausalLM"],
        name: "olmoe",
        kind: Kind::OlmoExperts,
        defaults: "vocab_size=50304 max_position_embeddings=4096 rms_norm_eps=1e-5 \
                   rope_theta=10000.0 num_experts_per_tok=8 num_experts=64",
    },
    Family {
        classes: &["SeedOssForCausalLM"],
        name: "seed_oss",
        kind: Kind::SeedOss,
        defaults: "vocab_size=155136 num_key_value_heads=8 max_position_embeddings=524288 \
                   rms_norm_eps=1e-6 rope_theta=10000.0 head_dim=128",
    },
    Family {
        classes: &["Lfm2ForCausalLM", "LFM2ForCausalLM"],
        name: "lfm2",
        kind: Kind::Lfm2,
        defaults: "vocab_size=65536 num_key_value_heads=8 max_position_embeddings=128000 \
                   norm_eps=1e-5 rope_theta=1000000.0 conv_L_cache=3 block_multiple_of=256 \
                   block_ffn_dim_multiplier=1.0 block_auto_adjust_ff_dim=true",
    },
    Family {
        classes: &["Lfm2MoeForCausalLM"],
        name: "lfm2moe",
        kind: Kind::Lfm2Experts,
        defaults: "",
    },
    Family {
        classes: &["Starcoder2ForCausalLM"],
        name: "starcoder2",
        kind: Kind::Plain,
        defaults: "vocab_size=49152 num_key_value_heads=2 max_position_embeddings=4096 \
                   norm_epsilon=1e-5 rope_theta=10000.0",
    },
    Family {
        classes: &["ExaoneForCausalLM"],
        name: "exaone",
        kind: Kind::Exaone,
        defaults: "",
    },
    Family {
        classes: &["Exaone4ForCausalLM"],
        name: "exaone4",
        kind: Kind::Exaone4,
        defaults: "vocab_size=102400 num_key_value_heads=32 max_position_embeddings=2048 \
                   rms_norm_eps=1e-5 rope_theta=10000.0 sliding_window=4096",
    },
    Family {
        classes: &["Ernie4_5ForCausalLM", "Ernie4_5_ForCausalLM"],
        name: "ernie4_5",
        kind: Kind::Ernie,
        defaults: "vocab_size=103424 num_key_value_heads=2 max_position_embeddings=131072 \
                   rms_norm_eps=1e-5 rope_theta=500000.0 head_dim=128",
    },
    Family {
        classes: &["Ernie4_5_MoeForCausalLM"],
        name: "ernie4_5-moe",
        kind: Kind::ErnieExperts,
        defaults: "vocab_size=103424 num_key_value_heads=4 max_position_embeddings=131072 \
                   rms_norm_eps=1e-5 rope_theta=500000.0 moe_intermediate_size=1536 moe_k=6 \
                   moe_num_experts=64 moe_num_shared_experts=2 moe_layer_start_index=1 \
                   moe_layer_interval=1",
    },
    Family {
        classes: &["HunYuanDenseV1ForCausalLM"],
        name: "hunyuan-dense",
        kind: Kind::Hunyuan,
        defaults: "vocab_size=290943 max_position_embeddings=2048 rms_norm_eps=1e-5 \
                   rope_theta=10000.0",
    },
    Family {
        classes: &["CohereForCausalLM"],
        name: "command-r",
        kind: Kind::Cohere,
        defaults: "vocab_size=256000 max_position_embeddings=8192 layer_norm_eps=1e-5 \
                   rope_theta=10000.0 logit_scale=0.0625",
    },
    Family {
        classes: &["Cohere2ForCausalLM"],
        name: "cohere2",
        kind: Kind::Cohere2,
        defaults: "vocab_size=256000 max_position_embeddings=8192 layer_norm_eps=1e-5 \
                   rope_theta=10000.0 logit_scale=0.0625 sliding_window=4096",
    },
    Family {
        classes: &["Glm4ForCausalLM"],
        name: "glm4",
        kind: Kind::Glm4,
        defaults: "vocab_size=151552 num_key_value_heads=2 max_position_embeddings=131072 \
                   rms_norm_eps=1.5625e-7 rope_theta=10000.0 partial_rotary_factor=0.5 \
                   head_dim=128",
    },
    Family {
        classes: &["MiniCPMForCausalLM"],
        name: "minicpm",
        kind: Kind::MiniCpm,
        defaults: "",
    },
    Family {
        classes: &["MambaForCausalLM", "FalconMambaForCausalLM"],
        name: "mamba",
        kind: Kind::Mamba,
        defaults: "",
    },
    Family {
        classes: &["Mamba2ForCausalLM"],
        name: "mamba2",
        kind: Kind::Mamba2,
        defaults: "",
    },
    Family {
        classes: &["FalconH1ForCausalLM"],
        name: "falcon-h1",
        kind: Kind::FalconH1,
        defaults: "",
    },
    Family {
        classes: &["Gemma3nForConditionalGeneration", "Gemma3nForCausalLM"],
        name: "gemma3n",
        kind: Kind::Gemma3n,
        // One layer in five sees everything, if nothing is said about them.
        defaults: "vocab_size=262400 hidden_size=2048 intermediate_size=16384 \
                   num_hidden_layers=35 num_attention_heads=8 num_key_value_heads=2 \
                   head_dim=256 max_position_embeddings=32768 rms_norm_eps=1e-6 \
                   rope_theta=1000000.0 rope_local_base_freq=10000.0 sliding_window=512 \
                   sliding_window_pattern=5 final_logit_softcapping=30.0 \
                   hidden_size_per_layer_input=256 num_kv_shared_layers=15 \
                   altup_active_idx=0 altup_num_inputs=4",
    },
    Family {
        classes: &["Gemma4ForConditionalGeneration", "Gemma4ForCausalLM"],
        name: "gemma4",
        kind: Kind::Gemma4,
        defaults: "",
    },
    Family {
        classes: &[
            "Lfm3ForCausalLM",
            "Lfm3VlForConditionalGeneration",
            "Lfm3OmniForConditionalGeneration",
        ],
        name: "lfm3",
        kind: Kind::Lfm3,
        defaults: "",
    },
    Family {
        classes: &["GptOssForCausalLM"],
        name: "gpt-oss",
        kind: Kind::GptOss,
        defaults: "vocab_size=201088 num_key_value_heads=8 max_position_embeddings=131072 \
                   rms_norm_eps=1e-5 rope_theta=150000.0 head_dim=64 sliding_window=128 \
                   num_experts_per_tok=4 num_local_experts=128 \
                   rope_scaling={\"rope_type\":\"yarn\",\"factor\":32.0,\"beta_fast\":32.0,\
                   \"beta_slow\":1.0,\"truncate\":false,\"original_max_position_embeddings\":4096}",
    },
    Family {
        classes: &["Glm4MoeForCausalLM"],
        name: "glm4moe",
        kind: Kind::GlmExperts,
        defaults: "vocab_size=151552 num_key_value_heads=8 max_position_embeddings=131072 \
                   rms_norm_eps=1e-5 rope_theta=10000.0 partial_rotary_factor=0.5 \
                   moe_intermediate_size=1408 num_experts_per_tok=8 n_group=1 topk_group=1 \
                   n_shared_experts=1 n_routed_experts=128 routed_scaling_factor=1.0 \
                   first_k_dense_replace=1 norm_topk_prob=true",
    },
    Family {
        classes: &["Glm4vMoeForConditionalGeneration"],
        name: "glm4moe",
        kind: Kind::GlmExperts,
        defaults: "vocab_size=151424 num_key_value_heads=8 max_position_embeddings=65536 \
                   rms_norm_eps=1e-5 rope_theta=10000.0 partial_rotary_factor=0.5 \
                   moe_intermediate_size=1408 num_experts_per_tok=8 n_group=1 topk_group=1 \
                   n_shared_experts=1 n_routed_experts=128 routed_scaling_factor=1.0 \
                   first_k_dense_replace=1 norm_topk_prob=true",
    },
    Family {
        classes: &["SolarOpenForCausalLM"],
        name: "glm4moe",
        kind: Kind::GlmExperts,
        defaults: "",
    },
    Family {
        classes: &["DeepseekForCausalLM"],
        name: "deepseek",
        kind: Kind::DeepSeek,
        defaults: "",
    },
    Family {
        classes: &["DeepseekV2ForCausalLM"],
        name: "deepseek2",
        kind: Kind::DeepSeek2,
        defaults: "vocab_size=32000 max_position_embeddings=2048 rms_norm_eps=1e-6 \
                   rope_theta=10000.0 first_k_dense_replace=0 kv_lora_rank=512 \
                   q_lora_rank=1536 qk_rope_head_dim=64 qk_nope_head_dim=128 v_head_dim=128 \
                   head_dim=64 moe_intermediate_size=1407 n_routed_experts=64 \
                   n_shared_experts=2 routed_scaling_factor=1.0 norm_topk_prob=false",
    },
    Family {
        classes: &["DeepseekV3ForCausalLM"],
        name: "deepseek2",
        kind: Kind::DeepSeek2,
        defaults: "vocab_size=129280 max_position_embeddings=4096 rms_norm_eps=1e-6 \
                   rope_theta=10000.0 first_k_dense_replace=3 kv_lora_rank=512 \
                   q_lora_rank=1536 qk_rope_head_dim=64 qk_nope_head_dim=128 v_head_dim=128 \
                   head_dim=64 moe_intermediate_size=2048 n_routed_experts=256 \
                   n_shared_experts=1 routed_scaling_factor=2.5 norm_topk_prob=true \
                   n_group=8 topk_group=4 num_experts_per_tok=8",
    },
    Family {
        // GLM-4.7-Flash.
        classes: &["Glm4MoeLiteForCausalLM"],
        name: "deepseek2",
        kind: Kind::DeepSeek2,
        defaults: "rms_norm_eps=1e-6",
    },
    Family {
        classes: &["YoutuForCausalLM", "YoutuVLForConditionalGeneration"],
        name: "deepseek2",
        kind: Kind::DeepSeek2,
        defaults: "rms_norm_eps=1e-6",
    },
    Family {
        classes: &["NemotronForCausalLM"],
        name: "nemotron",
        kind: Kind::Nemotron,
        defaults: "vocab_size=256000 max_position_embeddings=4096 norm_eps=1e-5 \
                   rope_theta=10000.0 partial_rotary_factor=0.5",
    },
    Family {
        classes: &["NemotronHForCausalLM"],
        name: "nemotron_h",
        kind: Kind::NemotronH,
        defaults: "",
    },
    Family {
        classes: &["StableLmForCausalLM"],
        name: "stablelm",
        kind: Kind::StableLm,
        defaults: "vocab_size=50304 num_key_value_heads=32 max_position_embeddings=4096 \
                   layer_norm_eps=1e-5 rope_theta=10000.0 partial_rotary_factor=0.25 \
                   use_parallel_residual=false",
    },
    Family {
        // The same before Hugging Face's library knew it.
        classes: &["StableLMEpochForCausalLM"],
        name: "stablelm",
        kind: Kind::StableLm,
        defaults: "",
    },
    Family {
        classes: &["GPTNeoXForCausalLM"],
        name: "gptneox",
        kind: Kind::GptNeoX,
        defaults: "vocab_size=50432 max_position_embeddings=2048 layer_norm_eps=1e-5 \
                   rotary_pct=0.25 use_parallel_residual=true hidden_act=\"gelu\"",
    },
    Family {
        classes: &["GPT2LMHeadModel"],
        name: "gpt2",
        kind: Kind::Gpt2,
        defaults: "vocab_size=50257 layer_norm_epsilon=1e-5",
    },
];

impl Family {
    /// The family of a model, by what its `config.json` calls it.
    pub fn of(config: &Config) -> Result<&'static Family> {
        let class = config.class().ok_or_else(|| {
            Error::format("config.json does not say of what architecture the model is")
        })?;
        let family = FAMILIES
            .iter()
            .find(|family| family.classes.contains(&class));
        family.ok_or_else(|| {
            let known: Vec<&str> = FAMILIES.iter().map(|family| family.classes[0]).collect();
            Error::unsupported(format!(
                "converting a {class}. These can be converted: {}",
                known.join(", ")
            ))
        })
    }

    /// The settings that `config.json` may leave out, and what they are then.
    pub fn defaults(&self) -> impl Iterator<Item = (&'static str, Json)> {
        self.defaults.split_whitespace().filter_map(|setting| {
            let (key, value) = setting.split_once('=')?;
            Some((key, Json::parse(value).ok()?))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_default_is_a_value() {
        for family in &FAMILIES {
            let settings = family.defaults.split_whitespace().count();
            assert_eq!(family.defaults().count(), settings, "{}", family.name);
        }
    }
}
