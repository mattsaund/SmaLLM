//! Shared helpers for unit tests: random data and small synthetic models.

mod mixture;
mod quark;

use crate::gguf::testing::Builder;
use crate::tensor::TensorType;
use crate::tensor::f16::f32_to_f16;

pub(crate) use mixture::MIXTURES;

/// Bytes in base64, with padding.
pub(crate) fn base64(bytes: &[u8]) -> String {
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for group in bytes.chunks(3) {
        let mut word = [0u8; 3];
        word[..group.len()].copy_from_slice(group);
        let bits = u32::from_be_bytes([0, word[0], word[1], word[2]]);
        for index in 0..4 {
            let six = (bits >> (18 - 6 * index)) & 63;
            let padding = index > group.len();
            out.push(if padding {
                '='
            } else {
                alphabet[six as usize] as char
            });
        }
    }
    out
}

/// A small deterministic generator, so a failure reproduces exactly.
pub(crate) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// A float in `[low, high)`.
    pub fn range(&mut self, low: f32, high: f32) -> f32 {
        let unit = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        low + unit * (high - low)
    }

    pub fn floats(&mut self, n: usize, low: f32, high: f32) -> Vec<f32> {
        (0..n).map(|_| self.range(low, high)).collect()
    }

    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 32) as u8).collect()
    }
}

/// The error function to 13 digits: its series near zero, and the continued
/// fraction of what is left of one further out.
pub(crate) fn erf(x: f64) -> f64 {
    let z = x.abs();
    let slope = 2.0 / std::f64::consts::PI.sqrt();
    let value = if z < 3.0 {
        let (mut term, mut sum, mut n) = (z, z, 0.0);
        while term.abs() > 1e-17 {
            n += 1.0;
            term *= -z * z / n;
            sum += term / (2.0 * n + 1.0);
        }
        slope * sum
    } else {
        let fraction = (1..60).rev().fold(0.0, |f, k| k as f64 / 2.0 / (z + f));
        1.0 - (-z * z).exp() / ((z + fraction) * std::f64::consts::PI.sqrt())
    };
    value.copysign(x)
}

/// GELU with that error function.
pub fn gelu_exact(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

/// Byte offsets of the half-float fields inside one block of `ty`.
fn half_offsets(ty: TensorType) -> &'static [usize] {
    match ty {
        TensorType::Q4_0
        | TensorType::Q5_0
        | TensorType::Q8_0
        | TensorType::Iq4Nl
        | TensorType::Q1_0
        | TensorType::Q2_0
        | TensorType::Pq2_0 => &[0],
        TensorType::Q4_1 | TensorType::Q5_1 | TensorType::Q4K | TensorType::Q5K => &[0, 2],
        TensorType::Q2K => &[80, 82],
        TensorType::Q3K => &[108],
        TensorType::Q6K => &[208],
        TensorType::Iq4Xs
        | TensorType::Iq3S
        | TensorType::Iq3Xxs
        | TensorType::Iq2S
        | TensorType::Iq2Xs
        | TensorType::Iq2Xxs
        | TensorType::Iq1S => &[0],
        TensorType::Tq2_0 => &[64],
        TensorType::Tq1_0 => &[52],
        TensorType::Ptq1_0 => &[26],
        _ => &[],
    }
}

/// How far the weights of `ty` reach for a scale of one, compared with the
/// 127 of Q8_0: the largest integer weight times the largest sub-block
/// scale the format can encode, over 127.
///
/// Random scales of the IQ, TQ, FP4 and the small Q formats are divided by
/// it, so that their random weights come out about as large as Q8_0's. The
/// older formats count as 1, as they did when their tests were tuned.
fn reach(ty: TensorType) -> f32 {
    let largest = match ty {
        // IQ4_NL levels up to 127, times 6-bit scales from -32.
        TensorType::Iq4Xs => 127.0 * 32.0,
        // Grid values up to 15, times 1 + 2 * 15.
        TensorType::Iq3S => 15.0 * 31.0,
        // Grid values up to 62, times (0.5 + 15) / 2.
        TensorType::Iq3Xxs => 62.0 * 7.75,
        // Grid values up to 43, times (0.5 + 15) / 4.
        TensorType::Iq2S | TensorType::Iq2Xs | TensorType::Iq2Xxs => 43.0 * 3.875,
        // A grid value of 1 plus a delta of 1/8, times 2 * 7 + 1.
        TensorType::Iq1M | TensorType::Iq1S => 1.125 * 15.0,
        TensorType::Tq2_0 | TensorType::Tq1_0 | TensorType::Ptq1_0 | TensorType::Q1_0 => 1.0,
        TensorType::Q2_0 | TensorType::Pq2_0 => 2.0,
        // The largest FP4 level, doubled. The scale is set directly.
        TensorType::Mxfp4 | TensorType::Nvfp4 => 12.0,
        _ => 127.0,
    };
    largest / 127.0
}

/// The largest UE4M3 scale byte of NVFP4 that stands for at most `scale`,
/// in ggml's reading, which halves it.
fn ue4m3_below(scale: f32) -> u8 {
    // Twice the scale, as the 4-bit exponent with a bias of 7 and the top
    // 3 bits of the mantissa. Tiny scales keep a mantissa without the
    // leading one, and the smallest of all become zero.
    let doubled = 2.0 * scale.clamp(0.0, 224.0);
    let exponent = ((doubled.to_bits() >> 23) & 0xff) as i32 - 127 + 7;
    if exponent >= 1 {
        ((exponent as u8) << 3) | ((doubled.to_bits() >> 20) & 7) as u8
    } else {
        (doubled * 512.0) as u8
    }
}

/// Overwrites the scale fields of every block with finite values of at most
/// `magnitude`. Random bytes are valid weights in every format, but not
/// valid scales.
pub(crate) fn set_scales(rng: &mut Rng, ty: TensorType, row: &mut [u8], magnitude: f32) {
    let magnitude = magnitude / reach(ty);
    for block in row.chunks_exact_mut(ty.block_bytes()) {
        for &at in half_offsets(ty) {
            let scale = rng.range(-magnitude, magnitude);
            block[at..at + 2].copy_from_slice(&f32_to_f16(scale).to_le_bytes());
        }
        match ty {
            // IQ1_M keeps its half scale in the top nibbles of its four
            // scale words, the first word's nibble lowest.
            TensorType::Iq1M => {
                let bits = f32_to_f16(rng.range(-magnitude, magnitude));
                for k in 0..4 {
                    let nibble = ((bits >> (4 * k)) & 0x0f) as u8;
                    block[49 + 2 * k] = (block[49 + 2 * k] & 0x0f) | (nibble << 4);
                }
            }
            // An MXFP4 scale is a power of two, stored as its exponent.
            // Exponent `e` stands for 2 to the `e - 128`, so the float
            // exponent of `scale`, plus one, picks the power just below it.
            TensorType::Mxfp4 => {
                let scale = rng.range(0.0, magnitude);
                block[0] = ((scale.to_bits() >> 23) & 0xff) as u8 + 1;
            }
            // NVFP4 has four unsigned 8-bit float scales, one per 16.
            TensorType::Nvfp4 => {
                for scale in &mut block[..4] {
                    *scale = ue4m3_below(rng.range(0.0, magnitude));
                }
            }
            _ => {}
        }
    }
}

/// The 8-bit float (E4M3) nearest to `value`, the even one of two.
pub(crate) fn f32_to_e4m3(value: f32) -> u8 {
    let size = value.abs().min(448.0);
    // The distance of two neighbors, a power of two: an eighth of the largest
    // power that is not above `size`, or that of the smallest numbers.
    let power = ((size.to_bits() >> 23) as i32 - 127).max(-6);
    let steps = (size / 2f32.powi(power - 3)).round_ties_even() as i32;
    // From 8 on, the steps have the leading one that belongs to the exponent.
    let byte = (power + 6) * 8 + steps;
    byte as u8 | if value.is_sign_negative() { 0x80 } else { 0 }
}

/// The bytes of `n` random weights of type `ty`.
pub(crate) fn random_weights(rng: &mut Rng, ty: TensorType, n: usize, magnitude: f32) -> Vec<u8> {
    match ty {
        TensorType::F32 => rng
            .floats(n, -magnitude, magnitude)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        TensorType::F16 => rng
            .floats(n, -magnitude, magnitude)
            .iter()
            .flat_map(|v| f32_to_f16(*v).to_le_bytes())
            .collect(),
        TensorType::BF16 => rng
            .floats(n, -magnitude, magnitude)
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        TensorType::F8E4M3 => {
            let values = rng.floats(n, -magnitude, magnitude);
            values.into_iter().map(f32_to_e4m3).collect()
        }
        _ => {
            let mut bytes = rng.bytes(ty.row_bytes(n).expect("whole blocks"));
            // Quantized values reach about 127, so the scale carries the
            // magnitude.
            set_scales(rng, ty, &mut bytes, magnitude / 64.0);
            bytes
        }
    }
}

/// The type a matrix of `ty` is stored in when its rows are `cols` long:
/// `ty` when they divide into its blocks, otherwise Q8_0, or f32 when they
/// do not divide into Q8_0's blocks either. Quantizers do the same.
pub(crate) fn fitting(ty: TensorType, cols: usize) -> TensorType {
    if cols % ty.block_len() == 0 {
        ty
    } else if cols % TensorType::Q8_0.block_len() == 0 {
        TensorType::Q8_0
    } else {
        TensorType::F32
    }
}

/// The GGUF type id of a tensor type.
pub(crate) fn type_id(ty: TensorType) -> u32 {
    (0..256)
        .find(|&id| TensorType::from_id(id) == Some(ty))
        .expect("every type has an id")
}

/// The shape and options of a synthetic model.
#[derive(Clone)]
pub(crate) struct TinyModel {
    pub arch: &'static str,
    /// Element type of every weight matrix.
    pub ty: TensorType,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    /// Adds per-head query and key norms.
    pub qk_norm: bool,
    /// Adds norms after attention and after the feed-forward.
    pub post_norm: bool,
    /// Adds biases to the query, key and value projections.
    pub bias: bool,
    /// What queries and keys have in the elements that do not rotate, all of them
    /// the same. It makes all scores larger by one number. Zero for random biases.
    pub qk_offset: f32,
    /// Stores query, key and value as one tensor, and the gate with `up`.
    pub fused: bool,
    /// Sliding window for architectures that support one. Zero for none.
    pub window: usize,
    /// Stores per-frequency rotary divisors.
    pub rope_factors: bool,
    /// Elements of each head that rotate. Zero for all of them.
    pub rope_dims: usize,
    /// Head width, when it is not `n_embd / n_head`. Sliding-window layers
    /// of LFM3 and Gemma 4 use the default width, the others this one.
    pub key_length: usize,
    /// Taps of the short convolution, which then replaces attention in the
    /// even layers (LFM models). Zero for none.
    pub conv_kernel: usize,
    /// Gates each attention head's output (LFM3).
    pub head_gate: bool,
    /// Gates every element of the attention output (AFMoE).
    pub output_gate: bool,
    /// Norms of what the output and down projections read (BitNet).
    pub sub_norms: bool,
    /// The last layers that read earlier layers' caches (Gemma 4).
    pub shared_kv: usize,
    /// Width of each layer's per-layer input (Gemma 4). Zero for none.
    pub per_layer: usize,
    /// Leaves out the value projections, so keys serve as values (Gemma 4).
    pub values_from_keys: bool,
    /// Scales the output of every block (Gemma 4).
    pub output_scale: bool,
    /// Doubles the feed-forward width of the second half of the layers.
    pub wide_late_ff: bool,
    /// Experts per mixture-of-experts layer. Zero for dense models.
    pub experts: usize,
    /// Experts each token goes through.
    pub experts_used: usize,
    /// Leading layers that stay dense in a model with experts.
    pub dense_lead: usize,
    /// GGUF's code for how router scores become weights: 1 for a softmax,
    /// 2 for a sigmoid, 3 for a softmax over the chosen experts.
    pub gating: u32,
    /// A bias on the router scores, used only to choose (LFM2 MoE).
    pub choice_bias: bool,
    /// An expert that every token goes through (Qwen2 MoE, DeepSeek).
    pub shared_expert: bool,
    /// Gates the shared expert's output (Qwen2 MoE).
    pub shared_gate: bool,
    /// Stores each expert's gate and up projections as one tensor.
    pub fused_experts: bool,
    /// Query and key norms as wide as all heads together (OLMoE).
    pub wide_qk_norm: bool,
    /// Granite's multipliers on embeddings, residuals, scores and logits.
    pub granite_scales: bool,
    /// Phi-3's LongRoPE: short and long rotary divisors, a short original
    /// context, and a rotary attention factor.
    pub longrope: bool,
    /// YaRN position scaling, with a short original context so that its
    /// ramp falls inside the small heads.
    pub yarn: bool,
    /// Groups of experts for group-limited routing (DeepSeek V3). Zero for
    /// none.
    pub expert_groups: usize,
    /// Groups a token's experts may come from.
    pub groups_used: usize,
    /// The router's multiplier on expert weights. One for none.
    pub expert_scale: f32,
    /// Overrides the architecture's default for normalizing expert
    /// weights.
    pub expert_norm: Option<bool>,
    /// Width of the latent of latent attention (DeepSeek V2), which then
    /// replaces attention. Zero for ordinary attention.
    pub kv_rank: usize,
    /// Width of the compressed query of latent attention. Zero for queries
    /// projected from the hidden state directly.
    pub q_rank: usize,
    /// Widths of the unrotated part of a query or key head, and of a value
    /// head, in latent attention. The rotary part is `rope_dims` wide.
    pub nope_dims: usize,
    pub value_dims: usize,
    /// Stores the latent's up-projection as two tensors, the key half
    /// transposed, as newer files do. Older files store one.
    pub split_kv_b: bool,
    /// Positions that an indexer chooses, or blocks of two positions in
    /// MiniMax M3. Zero for models without one.
    pub index_top: usize,
    /// gpt-oss: attention sinks, an output bias, biases on the router and
    /// on every expert, and the feed-forward norm under another name.
    pub gpt_oss: bool,
    /// Norms of what each half of a block reads (not in OLMo 2).
    pub pre_norms: bool,
    /// The feed-forward network has a norm of its own (not in Phi-2).
    pub ffn_norm: bool,
    /// Norms have gains (not in OLMo 1), and biases (Phi-2).
    pub gains: bool,
    pub norm_bias: bool,
    /// The feed-forward network has no gate.
    pub ungated: bool,
    /// Biases on the attention output, on an ungated network and on the
    /// model's output.
    pub out_bias: bool,
    /// A learned vector per position (GPT-2).
    pub positions: bool,
    /// The largest query, key and value (OLMo 1). Zero for no limit.
    pub clamp: f32,
    /// Queries that grow with the position (Mistral 3). Zero for none.
    pub temperature: f32,
    /// GGUF's code for how an embedding model pools its output. Zero for
    /// none.
    pub pooling: u32,
    /// Widths of the scores of a reranker. Zero for none.
    pub classes: usize,
    /// Heads of the gated delta nets that three of four layers are, with
    /// half as many key heads. Zero for models without them. The attention
    /// of the other layers has a gate for every output (Qwen3.5).
    pub delta_heads: usize,
    /// The delta nets are Kimi's delta attention, in two of three layers.
    /// The others have latent attention (Kimi Linear, Ling 3).
    pub kimi: bool,
    /// Floats of state per channel of the Mamba blocks. Zero for models
    /// without them, which [`build`](Self::build) writes in another way.
    pub ssm_state: usize,
    /// Groups of Mamba 2 heads that share B and C.
    pub ssm_groups: usize,
    /// Normalizes Mamba 1's time step, B and C (Falcon Mamba).
    pub ssm_norms: bool,
    pub seed: u64,
    /// Texts of some control tokens, instead of plain words.
    pub controls: Vec<(usize, &'static str)>,
    /// Texts of some plain words.
    pub words: Vec<(usize, &'static str)>,
    /// More settings of the file, texts, numbers and flags, by their whole
    /// names.
    pub texts: Vec<(&'static str, &'static str)>,
    pub numbers: Vec<(&'static str, u32)>,
    pub flags: Vec<(&'static str, bool)>,
    /// Leaves out the output matrix, so that the token embeddings serve as
    /// that (Gemma, Llama 3.2).
    pub tied: bool,
    /// The blocks that weights are folded in, and whether their inputs change
    /// signs (Bonsai 2). A block of zero for weights that are stored as they
    /// are.
    pub folded: (usize, bool),
}

impl TinyModel {
    /// The text of `id` as a control token.
    fn control(&self, id: usize) -> Option<&'static str> {
        let found = self.controls.iter().find(|(control, _)| *control == id);
        found.map(|(_, text)| *text)
    }

    /// A model small enough to evaluate in microseconds: two layers, or
    /// more for the architectures whose layers differ.
    pub fn new(arch: &'static str, ty: TensorType) -> TinyModel {
        let width = ty.block_len().max(32);
        let mut model = TinyModel {
            arch,
            ty,
            n_embd: width,
            n_layer: 2,
            n_head: 4,
            n_head_kv: 2,
            n_ff: width,
            n_vocab: 40,
            qk_norm: matches!(
                arch,
                "qwen3"
                    | "aion"
                    | "qwen3moe"
                    | "gemma3"
                    | "gemma4"
                    | "lfm2"
                    | "lfm2moe"
                    | "lfm3"
                    | "olmoe"
                    | "olmo2"
                    | "exaone4"
                    | "hunyuan-dense"
                    | "apertus"
                    | "gemma-embedding"
                    | "gemma-embedding2"
                    | "afmoe"
                    | "gemma3n"
                    | "minimax-m3"
                    | "llada-moe"
                    | "rnd1"
                    | "cohere_asr_v2"
            ),
            post_norm: matches!(
                arch,
                "gemma2"
                    | "gemma3"
                    | "gemma4"
                    | "lfm3"
                    | "olmo2"
                    | "exaone4"
                    | "glm4"
                    | "gemma-embedding"
                    | "gemma-embedding2"
                    | "afmoe"
                    | "gemma3n"
            ),
            bias: matches!(
                arch,
                "qwen2" | "qwen2moe" | "gpt-oss" | "phi2" | "gptneox" | "gpt2" | "glm4" | "dream"
            ),
            qk_offset: 0.0,
            fused: matches!(arch, "glm4"),
            window: 0,
            rope_factors: false,
            rope_dims: 0,
            key_length: 0,
            conv_kernel: 0,
            head_gate: matches!(arch, "spark2_5" | "dots3note"),
            output_gate: arch == "afmoe",
            sub_norms: arch == "bitnet",
            shared_kv: 0,
            per_layer: 0,
            values_from_keys: false,
            output_scale: false,
            wide_late_ff: false,
            experts: 0,
            experts_used: 0,
            dense_lead: 0,
            gating: 1,
            choice_bias: false,
            shared_expert: false,
            shared_gate: true,
            fused_experts: false,
            wide_qk_norm: matches!(arch, "olmoe" | "olmo2"),
            granite_scales: matches!(arch, "granite" | "granitemoe"),
            longrope: arch == "phi3",
            yarn: matches!(
                arch,
                "qwen3" | "gpt-oss" | "deepseek2" | "olmo2" | "mistral3" | "aion"
            ),
            expert_groups: 0,
            groups_used: 0,
            expert_scale: 1.0,
            expert_norm: None,
            kv_rank: 0,
            q_rank: 0,
            nope_dims: 0,
            value_dims: 0,
            split_kv_b: false,
            index_top: 0,
            gpt_oss: arch == "gpt-oss",
            pre_norms: !matches!(arch, "olmo2" | "exaone4"),
            ffn_norm: !matches!(arch, "phi2" | "gptj" | "command-r" | "cohere2" | "plamo"),
            gains: arch != "olmo",
            norm_bias: matches!(
                arch,
                "phi2" | "gptj" | "gptneox" | "gpt2" | "nemotron" | "starcoder2" | "stablelm"
            ),
            ungated: matches!(
                arch,
                "phi2"
                    | "gptj"
                    | "gptneox"
                    | "gpt2"
                    | "nemotron"
                    | "starcoder2"
                    | "arcee"
                    | "apertus"
            ),
            out_bias: matches!(arch, "phi2" | "gptj" | "gptneox" | "gpt2" | "starcoder2"),
            positions: arch == "gpt2",
            clamp: if arch == "olmo" { 0.4 } else { 0.0 },
            temperature: if arch == "mistral3" { 0.3 } else { 0.0 },
            pooling: 0,
            classes: 0,
            delta_heads: 0,
            kimi: false,
            ssm_state: 0,
            ssm_groups: 1,
            ssm_norms: false,
            seed: 1,
            controls: Vec::new(),
            words: Vec::new(),
            texts: Vec::new(),
            numbers: Vec::new(),
            flags: Vec::new(),
            tied: false,
            folded: (0, false),
        };
        if matches!(
            arch,
            "qwen2moe"
                | "qwen3moe"
                | "olmoe"
                | "granitemoe"
                | "lfm2moe"
                | "gpt-oss"
                | "qwen35moe"
                | "qwen3next"
                | "llama4"
                | "afmoe"
                | "llada-moe"
                | "rnd1"
        ) {
            model.experts = 4;
            model.experts_used = 2;
        }
        match arch {
            "lfm2" => {
                model.n_layer = 4;
                model.conv_kernel = 3;
            }
            "lfm2moe" => {
                model.n_layer = 4;
                model.conv_kernel = 3;
                model.dense_lead = 1;
                model.gating = 2;
                model.choice_bias = true;
            }
            "qwen2moe" => model.shared_expert = true,
            "qwen35" | "qwen35moe" | "qwen3next" => {
                model.n_layer = 4;
                model.qk_norm = true;
                model.key_length = 2 * model.head_dim();
                model.delta_heads = 4;
                model.shared_expert = model.experts > 0;
            }
            // DeepSeek-MoE: a dense first layer, then experts with an
            // ungated shared expert.
            "deepseek" => {
                model.n_layer = 3;
                model.experts = 8;
                model.experts_used = 3;
                model.dense_lead = 1;
                model.shared_expert = true;
                model.shared_gate = false;
                model.expert_scale = 1.5;
            }
            // DeepSeek V2: the same around latent attention, with keys and
            // queries half rotary, and values as wide as keys. Variants add
            // the compressed query, the split up-projection and V3's
            // routing.
            "deepseek2" => {
                let head_dim = model.head_dim();
                model.n_layer = 3;
                model.experts = 8;
                model.experts_used = 3;
                model.dense_lead = 1;
                model.shared_expert = true;
                model.shared_gate = false;
                model.kv_rank = width;
                model.nope_dims = head_dim;
                model.rope_dims = head_dim / 2;
                model.value_dims = head_dim;
            }
            // Kimi's delta attention, and latent attention that rotates and
            // has gates in Ling 3 only.
            "kimi-linear" | "bailingmoe3" => {
                let head_dim = model.head_dim();
                model.n_layer = 3;
                model.n_head_kv = 1;
                model.kimi = true;
                model.delta_heads = model.n_head;
                model.experts = 4;
                model.experts_used = 2;
                model.dense_lead = 1;
                model.gating = 2;
                model.choice_bias = true;
                model.shared_expert = true;
                model.shared_gate = false;
                model.expert_scale = 1.5;
                model.kv_rank = width;
                model.nope_dims = head_dim;
                model.rope_dims = head_dim / 2;
                model.value_dims = head_dim;
                model.split_kv_b = true;
                model.head_gate = arch == "bailingmoe3";
            }
            // Latent attention that sees what an indexer chooses. The second
            // layer of GLM 5 takes the choice of the first. That of Mistral
            // Large 4 reads its latents too, and the third does not rotate.
            // The first two of dots.note are windowed instead.
            "deepseek32" | "glm-dsa" | "mistral-large4" | "dots3note" => {
                let head_dim = model.head_dim();
                let mistral = arch == "mistral-large4";
                model.n_layer = 3;
                model.n_head_kv = 1;
                model.experts = 4;
                model.experts_used = 2;
                model.dense_lead = 1;
                model.gating = if mistral { 1 } else { 2 };
                model.choice_bias = !mistral;
                model.shared_expert = true;
                model.shared_gate = false;
                model.expert_scale = 1.5;
                model.kv_rank = width;
                model.q_rank = if mistral { 0 } else { width };
                model.nope_dims = head_dim;
                model.rope_dims = head_dim / 2;
                model.value_dims = head_dim;
                model.split_kv_b = true;
                model.rope_factors = mistral;
                model.window = if arch == "dots3note" { 4 } else { 0 };
                model.index_top = 3;
            }
            // A dense layer without an indexer, then experts behind one.
            "minimax-m3" => {
                model.n_layer = 3;
                model.rope_dims = model.head_dim() / 2;
                model.experts = 4;
                model.experts_used = 2;
                model.dense_lead = 1;
                model.gating = 2;
                model.choice_bias = true;
                model.shared_expert = true;
                model.shared_gate = false;
                model.index_top = 2;
            }
            // Phi-3 stores query, key and value together, and the gate
            // with `up`.
            "phi3" => model.fused = true,
            // These rotate part of each head.
            "phi2" | "gptj" | "gptneox" | "stablelm" | "nemotron" | "glm4" => {
                model.rope_dims = model.head_dim() / 2;
            }
            // Three of four layers are windowed. In Cohere 2 only those
            // rotate, in OLMo 3 only the others are stretched.
            "cohere2" | "olmo2" | "afmoe" | "spark2_5" => {
                model.n_layer = 4;
                model.window = 3;
                model.shared_expert = model.experts > 0;
                model.shared_gate = false;
            }
            "llama4" => {
                model.n_layer = 4;
                model.shared_expert = true;
                model.shared_gate = false;
            }
            // Every other layer of Gemma 2 and gpt-oss is windowed.
            "gemma2" | "gpt-oss" => {
                model.n_layer = 4;
                model.window = 3;
            }
            // Windowed layers with a base of their own, beside stretched ones.
            "aion" => {
                model.n_layer = 4;
                model.window = 3;
            }
            // Every fourth layer is left unrotated.
            "smollm3" => model.n_layer = 4,
            "gemma-embedding" => {
                model.n_layer = 7;
                model.window = 4;
                model.pooling = 1;
            }
            "gemma-embedding2" => {
                model.n_layer = 4;
                model.key_length = 2 * model.head_dim();
                model.window = 6;
                model.per_layer = width;
                model.output_scale = true;
                model.pooling = 1;
            }
            "eurobert" => model.pooling = 1,
            "neo-bert" => {
                model.fused = true;
                model.pooling = 1;
            }
            // Every third layer is not windowed, from the first on.
            "modern-bert" => {
                model.n_layer = 4;
                model.fused = true;
                model.window = 4;
                model.pooling = 1;
            }
            "lfm3" => {
                model.n_layer = 6;
                model.conv_kernel = 4;
                model.head_gate = true;
                model.key_length = 2 * model.head_dim();
                model.window = 3;
                model.rope_factors = true;
            }
            "gemma3n" => {
                model.n_layer = 23;
                model.window = 3;
                model.shared_kv = 3;
                model.per_layer = width;
            }
            "gemma4" => {
                model.n_layer = 6;
                model.n_head_kv = 1;
                model.key_length = 2 * model.head_dim();
                model.window = 3;
                model.rope_factors = true;
                model.shared_kv = 3;
                model.per_layer = width;
                model.values_from_keys = true;
                model.output_scale = true;
                model.wide_late_ff = true;
            }
            // Mamba models have no attention and no feed-forward network.
            // Their state rows do not fill the lanes of the scan's sums.
            "mamba" | "mamba2" => {
                model.n_head = 0;
                model.n_head_kv = 0;
                model.n_ff = 0;
                model.ssm_state = if arch == "mamba" { 12 } else { 20 };
                model.ssm_groups = 2;
            }
            // Mamba blocks with attention.
            "granitehybrid" | "jamba" | "falcon-h1" | "nemotron_h" | "nemotron_h_moe" => {
                model.n_layer = if arch == "nemotron_h_moe" { 5 } else { 4 };
                model.ssm_state = if arch == "jamba" { 12 } else { 20 };
                model.ssm_groups = 2;
                model.granite_scales = arch == "granitehybrid";
            }
            // Three blocks: RWKV-7's later blocks mix in the first one's
            // values, and RWKV-6 halves the state after the second.
            "rwkv6" | "rwkv7" => model.n_layer = 3,
            // A bias by distance in place of rotation.
            "refact" => model.n_head_kv = 1,
            "bloom" | "jais" | "mpt" => {
                model.bias = true;
                model.fused = true;
                model.norm_bias = true;
                model.out_bias = true;
                model.ungated = arch != "jais";
                model.clamp = if arch == "mpt" { 2.0 } else { 0.0 };
            }
            // A layer with a linear map in the place of attention, one
            // without attention, and one with nothing.
            "deci" => model.n_layer = 5,
            "domynedge" | "muse-glimmer" => {
                model.n_layer = 4;
                model.window = 3;
                model.post_norm = true;
                model.key_length = 2 * model.head_dim();
                model.qk_norm = arch == "muse-glimmer";
                model.output_gate = arch == "muse-glimmer";
            }
            "minicpm3" | "plm" => {
                let head_dim = model.head_dim();
                model.kv_rank = width;
                model.nope_dims = head_dim;
                model.rope_dims = head_dim / 2;
                model.value_dims = head_dim;
                model.ungated = arch == "plm";
                model.q_rank = if arch == "plm" { 0 } else { width };
                model.longrope = arch == "minicpm3";
            }
            "talkie" => {
                model.gains = false;
                model.output_scale = true;
            }
            "hunyuan_vl" | "sensenova_u1" => model.qk_norm = true,
            "llama-embed" => model.pooling = 1,
            // Enough tokens for the images it does not answer with.
            "chameleon" => model.n_vocab = 8200,
            _ if MIXTURES.contains(&arch) => model.set_mixture(),
            "quark" => model.set_quark(),
            _ => {}
        }
        model
    }

    /// The default head width: the embedding split between the heads.
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// True for the elements of queries and keys that have [`TinyModel::qk_offset`].
    fn has_offset(&self, element: usize) -> bool {
        let width = match self.key_length {
            0 => self.head_dim(),
            width => width,
        };
        self.qk_offset != 0.0 && element % width >= self.rope_dims
    }

    /// True when layer `index` is a short convolution.
    pub fn is_conv(&self, index: usize) -> bool {
        self.conv_kernel > 0 && index % 2 == 0
    }

    /// True when layer `index` is a delta net.
    pub fn is_delta(&self, index: usize) -> bool {
        let every = if self.kimi { 3 } else { 4 };
        self.delta_heads > 0 && index % every != every - 1
    }

    /// True when layer `index` uses the sliding window, for the
    /// architectures that store a flag per layer.
    pub fn is_local(&self, index: usize) -> bool {
        self.window > 0 && index % 3 != 2
    }

    /// True when the architecture stores one sliding-window flag per layer.
    fn has_window_flags(&self) -> bool {
        let arches = [
            "lfm3",
            "gemma4",
            "spark2_5",
            "domynedge",
            "dots3note",
            "gemma-embedding2",
            "aion",
        ];
        arches.contains(&self.arch) && self.window > 0
    }

    /// Head width of layer `index`.
    pub fn layer_head_dim(&self, index: usize) -> usize {
        let local = self.has_window_flags() && self.is_local(index);
        match self.key_length {
            0 => self.head_dim(),
            _ if local => self.head_dim(),
            width => width,
        }
    }

    /// Feed-forward width of layer `index`.
    pub fn layer_n_ff(&self, index: usize) -> usize {
        if self.wide_late_ff && index >= self.n_layer / 2 {
            2 * self.n_ff
        } else {
            self.n_ff
        }
    }

    /// True when layer `index` is a mixture of experts.
    pub fn has_experts(&self, index: usize) -> bool {
        self.experts > 0 && index >= self.dense_lead
    }

    /// True when layer `index` computes keys and values of its own.
    fn owns_kv(&self, index: usize) -> bool {
        !self.is_conv(index) && !self.is_delta(index) && index + self.shared_kv < self.n_layer
    }

    /// Heads of the latent attention of layer `index`, the rank of its
    /// latent, and the widths of a key's unrotated and rotated parts and of
    /// a value.
    fn latent_shape(&self, index: usize) -> [usize; 5] {
        let (heads, rank, rope) = (self.n_head, self.kv_rank, self.rope_dims);
        let (nope, value) = (self.nope_dims, self.value_dims);
        match self.arch {
            "dots3note" if self.is_local(index) => [heads / 2, rank / 2, nope / 2, rope, 2 * value],
            "mistral-large4" if index == 2 => [heads, rank, nope + rope, 0, value],
            _ => [heads, rank, nope, rope, value],
        }
    }

    /// The layer whose latents layer `index` reads.
    fn latent_source(&self, index: usize) -> usize {
        match self.arch {
            "mistral-large4" if index == 1 => 0,
            _ => index,
        }
    }

    /// True when layer `index` has an indexer of its own.
    fn has_indexer(&self, index: usize) -> bool {
        self.index_top > 0
            && match self.arch {
                "deepseek32" => true,
                "dots3note" => !self.is_local(index),
                "minimax-m3" => index >= self.dense_lead,
                _ => index != 1,
            }
    }

    /// Heads of the indexers, and their width.
    fn index_shape(&self) -> (usize, usize) {
        match self.arch {
            "minimax-m3" => (self.n_head_kv, self.head_dim()),
            _ => (3, self.head_dim()),
        }
    }

    /// Serializes the model as the bytes of a GGUF file.
    pub fn build(&self) -> Vec<u8> {
        if self.ssm_state > 0 {
            return self.build_ssm();
        }
        if self.arch.starts_with("rwkv") {
            return self.build_rwkv();
        }
        if MIXTURES.contains(&self.arch) {
            return self.build_mixture();
        }
        if self.arch == "quark" {
            return self.build_quark();
        }
        let mut rng = Rng(self.seed);
        let arch = self.arch;
        let d = self.n_embd;
        // Learned positions reach as far as the tests' sessions.
        let n_ctx = if self.positions { 2048 } else { 512 };
        let mut builder = Builder::new();
        self.own_metadata(&mut builder);
        for (key, text) in &self.texts {
            builder.string(key, text);
        }
        for (key, number) in &self.numbers {
            builder.u32(key, *number);
        }
        for (key, flag) in &self.flags {
            builder.bool(key, *flag);
        }
        builder
            .string("general.architecture", arch)
            .string("general.name", "tiny test model")
            .u32(&format!("{arch}.context_length"), n_ctx)
            .u32(&format!("{arch}.embedding_length"), d as u32)
            .u32(&format!("{arch}.block_count"), self.n_layer as u32)
            .f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5)
            .f32(&format!("{arch}.attention.layer_norm_epsilon"), 1e-5)
            .f32(&format!("{arch}.rope.freq_base"), 10000.0);
        let layers = 0..self.n_layer;
        let key = format!("{arch}.attention.head_count");
        if arch == "dots3note" {
            let heads = layers.clone().map(|i| self.latent_shape(i)[0] as i32);
            builder.i32s(&key, &heads.collect::<Vec<i32>>());
        } else {
            builder.u32(&key, self.n_head as u32);
        }
        if self.wide_late_ff {
            let widths: Vec<i32> = layers.clone().map(|i| self.layer_n_ff(i) as i32).collect();
            builder.i32s(&format!("{arch}.feed_forward_length"), &widths);
        } else {
            builder.u32(&format!("{arch}.feed_forward_length"), self.n_ff as u32);
        }
        if self.conv_kernel > 0 || self.kimi {
            // A convolution layer has no key/value heads, and neither has
            // Kimi's delta attention.
            let heads: Vec<i32> = layers
                .clone()
                .map(|i| {
                    if self.is_conv(i) || self.is_delta(i) {
                        0
                    } else {
                        self.n_head_kv as i32
                    }
                })
                .collect();
            builder
                .i32s(&format!("{arch}.attention.head_count_kv"), &heads)
                .u32(
                    &format!("{arch}.shortconv.l_cache"),
                    self.conv_kernel as u32,
                );
        } else {
            builder.u32(
                &format!("{arch}.attention.head_count_kv"),
                self.n_head_kv as u32,
            );
        }
        if self.key_length > 0 {
            builder.u32(
                &format!("{arch}.attention.key_length"),
                self.key_length as u32,
            );
            if self.has_window_flags() {
                builder.u32(
                    &format!("{arch}.attention.key_length_swa"),
                    self.head_dim() as u32,
                );
            }
        }
        if self.rope_dims > 0 {
            builder.u32(
                &format!("{arch}.rope.dimension_count"),
                self.rope_dims as u32,
            );
        }
        if self.window > 0 {
            builder.u32(
                &format!("{arch}.attention.sliding_window"),
                self.window as u32,
            );
        }
        if self.has_window_flags() {
            let flags: Vec<bool> = layers.clone().map(|i| self.is_local(i)).collect();
            builder
                .bools(&format!("{arch}.attention.sliding_window_pattern"), &flags)
                .f32(&format!("{arch}.rope.freq_base_swa"), 1000.0);
        }
        if self.shared_kv > 0 {
            builder.u32(
                &format!("{arch}.attention.shared_kv_layers"),
                self.shared_kv as u32,
            );
        }
        if self.per_layer > 0 {
            builder.u32(
                &format!("{arch}.embedding_length_per_layer_input"),
                self.per_layer as u32,
            );
        }
        if self.experts > 0 {
            builder
                .u32(&format!("{arch}.expert_count"), self.experts as u32)
                .u32(
                    &format!("{arch}.expert_used_count"),
                    self.experts_used as u32,
                )
                .u32(&format!("{arch}.expert_gating_func"), self.gating)
                .u32(
                    &format!("{arch}.expert_feed_forward_length"),
                    self.n_ff as u32,
                )
                .u32(
                    &format!("{arch}.leading_dense_block_count"),
                    self.dense_lead as u32,
                );
            if self.expert_groups > 0 {
                builder
                    .u32(
                        &format!("{arch}.expert_group_count"),
                        self.expert_groups as u32,
                    )
                    .u32(
                        &format!("{arch}.expert_group_used_count"),
                        self.groups_used as u32,
                    );
            }
            if self.expert_scale != 1.0 {
                builder.f32(&format!("{arch}.expert_weights_scale"), self.expert_scale);
            }
            if let Some(normalize) = self.expert_norm {
                builder.bool(&format!("{arch}.expert_weights_norm"), normalize);
            }
            if self.shared_expert {
                builder.u32(&format!("{arch}.expert_shared_count"), 1);
            }
        }
        if self.kv_rank > 0 {
            // Newer files give the cache's widths as the key and value
            // lengths, and the heads' widths under their own names.
            let (rank, key) = (
                self.kv_rank as u32,
                (self.nope_dims + self.rope_dims) as u32,
            );
            builder
                .u32(&format!("{arch}.attention.kv_lora_rank"), rank)
                .u32(&format!("{arch}.attention.q_lora_rank"), self.q_rank as u32);
            if self.split_kv_b {
                builder
                    .u32(
                        &format!("{arch}.attention.key_length"),
                        rank + self.rope_dims as u32,
                    )
                    .u32(&format!("{arch}.attention.value_length"), rank)
                    .u32(&format!("{arch}.attention.key_length_mla"), key)
                    .u32(
                        &format!("{arch}.attention.value_length_mla"),
                        self.value_dims as u32,
                    );
            } else {
                builder.u32(&format!("{arch}.attention.key_length"), key);
                if arch != "minicpm3" {
                    builder.u32(
                        &format!("{arch}.attention.value_length"),
                        self.value_dims as u32,
                    );
                }
            }
        }
        if self.index_top > 0 {
            let key = |suffix: &str| format!("{arch}.attention.{suffix}");
            let (heads, width) = self.index_shape();
            builder
                .u32(&key("indexer.head_count"), heads as u32)
                .u32(&key("indexer.key_length"), width as u32)
                .u32(&key("indexer.top_k"), self.index_top as u32);
            let each = |flag: &dyn Fn(usize) -> bool| layers.clone().map(flag).collect::<Vec<_>>();
            if arch == "minimax-m3" {
                builder
                    .u32(&key("indexer.block_size"), 2)
                    .u32(&key("indexer.local_blocks"), 1);
            } else if arch != "deepseek32" {
                builder.bools(&key("indexer.types"), &each(&|i| self.has_indexer(i)));
            }
            if arch == "mistral-large4" {
                let sources = layers.clone().map(|i| self.latent_source(i) as i32);
                builder
                    .bools(&key("rope_pattern"), &each(&|i| i != 2))
                    .i32s(&key("kv_source_map"), &sources.collect::<Vec<i32>>());
            }
            if arch == "dots3note" {
                let [_, rank, nope, rope, value] = self.latent_shape(0).map(|size| size as u32);
                builder
                    .u32(&key("kv_lora_rank_swa"), rank)
                    .u32(&key("key_length_swa"), rank + rope)
                    .u32(&key("value_length_swa"), rank)
                    .u32(&key("key_length_mla_swa"), nope + rope)
                    .u32(&key("value_length_mla_swa"), value);
            }
        }
        if self.kimi {
            builder
                .u32(&format!("{arch}.ssm.conv_kernel"), 3)
                .u32(&format!("{arch}.kda.head_dim"), self.n_embd as u32 / 2);
            if arch == "bailingmoe3" {
                // Small limits, so that they matter for random weights.
                let limits = |first: f32| -> Vec<f32> {
                    let limit = |i: usize| if i == 2 { 0.0 } else { first };
                    layers.clone().map(limit).collect()
                };
                builder
                    .bool(&format!("{arch}.kda.safe_gate"), true)
                    .f32(&format!("{arch}.kda.gate_lower_bound"), -5.0)
                    .f32s(&format!("{arch}.swiglu_clamp_exp"), &limits(0.2))
                    .f32s(&format!("{arch}.swiglu_clamp_shexp"), &limits(0.3))
                    .bool(&format!("{arch}.expert_weights_norm"), true);
            }
        } else if self.delta_heads > 0 {
            let width = self.n_embd as u32 / 2;
            builder
                .u32(&format!("{arch}.ssm.conv_kernel"), 3)
                .u32(
                    &format!("{arch}.ssm.inner_size"),
                    self.delta_heads as u32 * width,
                )
                .u32(&format!("{arch}.ssm.state_size"), width)
                .u32(
                    &format!("{arch}.ssm.time_step_rank"),
                    self.delta_heads as u32,
                )
                .u32(
                    &format!("{arch}.ssm.group_count"),
                    self.delta_heads as u32 / 2,
                );
        }
        if arch == "gemma2" {
            // Small caps, so that they matter for random weights.
            builder
                .f32(&format!("{arch}.attn_logit_softcapping"), 5.0)
                .f32(&format!("{arch}.final_logit_softcapping"), 10.0);
        }
        if self.pooling > 0 {
            builder.u32(&format!("{arch}.pooling_type"), self.pooling);
        }
        if self.clamp > 0.0 {
            builder.f32(&format!("{arch}.attention.clamp_kqv"), self.clamp);
        }
        if self.temperature > 0.0 {
            builder
                .f32(
                    &format!("{arch}.attention.temperature_scale"),
                    self.temperature,
                )
                .f32(&format!("{arch}.rope.scaling.yarn_log_multiplier"), 1.0);
        }
        if matches!(arch, "command-r" | "cohere2") {
            builder.f32(&format!("{arch}.logit_scale"), 0.25);
        }
        if arch == "apertus" {
            for (key, value) in [
                ("xielu.alpha_n", 0.3),
                ("xielu.alpha_p", 0.6),
                ("xielu.beta", 0.5),
                ("xielu.eps", -0.1),
            ] {
                builder.f32(key, value);
            }
        }
        if self.longrope {
            builder
                .u32(&format!("{arch}.rope.scaling.original_context_length"), 256)
                .f32(&format!("{arch}.rope.scaling.attn_factor"), 1.1);
        }
        if self.yarn {
            builder
                .string(&format!("{arch}.rope.scaling.type"), "yarn")
                .f32(&format!("{arch}.rope.scaling.factor"), 4.0)
                .u32(
                    &format!("{arch}.rope.scaling.original_context_length"),
                    if arch == "mistral3" { 4 } else { 64 },
                );
            if arch == "deepseek2" {
                // As DeepSeek V2 files store it: a tenth of `mscale_all_dim`.
                builder.f32(&format!("{arch}.rope.scaling.yarn_log_multiplier"), 0.0707);
            }
        }
        if self.granite_scales {
            builder
                .f32(&format!("{arch}.embedding_scale"), 2.0)
                .f32(&format!("{arch}.residual_scale"), 0.5)
                .f32(&format!("{arch}.logit_scale"), 3.0)
                .f32(&format!("{arch}.attention.scale"), 0.3);
        }
        if matches!(arch, "dream" | "llada" | "llada-moe" | "rnd1") {
            // The last token stands for one that is not filled in yet.
            builder.u32("tokenizer.ggml.mask_token_id", self.n_vocab as u32 - 1);
            if arch.starts_with("llada") {
                builder.bool("diffusion.shift_logits", false);
            }
        }

        // A minimal vocabulary: three special tokens, then one per id.
        let texts: Vec<String> = (0..self.n_vocab)
            .map(|id| match id {
                0 => "<unk>".to_string(),
                1 => "<s>".to_string(),
                2 => "</s>".to_string(),
                _ => {
                    let mut named = self.controls.iter().chain(&self.words);
                    let named = named.find(|(named, _)| *named == id);
                    named.map_or_else(|| format!("w{id}"), |(_, text)| text.to_string())
                }
            })
            .collect();
        let refs: Vec<&[u8]> = texts.iter().map(|text| text.as_bytes()).collect();
        let types: Vec<i32> = (0..self.n_vocab)
            .map(|id| match id < 3 || self.control(id).is_some() {
                true => 3,
                false => 1,
            })
            .collect();
        builder
            .string("tokenizer.ggml.model", "llama")
            .strings("tokenizer.ggml.tokens", &refs)
            .f32s("tokenizer.ggml.scores", &vec![0.0; self.n_vocab])
            .i32s("tokenizer.ggml.token_type", &types);

        let mut matrix =
            |builder: &mut Builder, name: &str, rows: usize, cols: usize, magnitude: f32| {
                let ty = fitting(self.ty, cols);
                let mut data = random_weights(&mut rng, ty, rows * cols, magnitude);
                let of_scores = ["attn_q.weight", "attn_k.weight"];
                if of_scores.iter().any(|end| name.ends_with(end)) {
                    let row_bytes = data.len() / rows;
                    for (row, bytes) in data.chunks_mut(row_bytes).enumerate() {
                        if self.has_offset(row) {
                            bytes.fill(0);
                        }
                    }
                }
                builder.weights(name, &[cols as u64, rows as u64], ty, data);
            };
        let weight_scale = 1.5 / (d as f32).sqrt();
        matrix(&mut builder, "token_embd.weight", self.n_vocab, d, 1.0);
        // EmbeddingGemma 2's makes embeddings.
        let output = match arch {
            "gemma-embedding2" => 2 * d,
            _ => self.n_vocab,
        };
        if !self.tied {
            matrix(&mut builder, "output.weight", output, d, weight_scale);
        }
        if arch == "gemma-embedding" {
            matrix(&mut builder, "dense_2.weight", 2 * d, d, weight_scale);
            matrix(&mut builder, "dense_3.weight", d, 2 * d, weight_scale);
        }
        if self.classes > 0 {
            let rows = self.classes;
            matrix(&mut builder, "cls.output.weight", rows, d, weight_scale);
        }
        if self.positions {
            let rows = n_ctx as usize;
            matrix(&mut builder, "position_embd.weight", rows, d, 0.5);
        }
        if self.per_layer > 0 {
            let width = self.per_layer * self.n_layer;
            if arch != "gemma-embedding2" {
                matrix(
                    &mut builder,
                    "per_layer_token_embd.weight",
                    self.n_vocab,
                    width,
                    1.0,
                );
            }
            matrix(
                &mut builder,
                "per_layer_model_proj.weight",
                width,
                d,
                weight_scale,
            );
        }
        for layer in layers.clone() {
            let name = |part: &str| format!("blk.{layer}.{part}");
            let n_ff = self.layer_n_ff(layer);
            let head_dim = self.layer_head_dim(layer);
            let (q_dim, kv_dim) = (self.n_head * head_dim, self.n_head_kv * head_dim);
            if self.is_conv(layer) {
                matrix(
                    &mut builder,
                    &name("shortconv.in_proj.weight"),
                    3 * d,
                    d,
                    weight_scale,
                );
                matrix(
                    &mut builder,
                    &name("shortconv.out_proj.weight"),
                    d,
                    d,
                    weight_scale,
                );
            } else if self.is_delta(layer) && self.kimi {
                let (heads, width) = (self.delta_heads, d / 2);
                let all = heads * width;
                let mut square = |part: &str, rows: usize, cols: usize| {
                    matrix(&mut builder, &name(part), rows, cols, weight_scale);
                };
                for part in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                    square(part, all, d);
                }
                square("ssm_beta.weight", heads, d);
                square("attn_output.weight", d, all);
                // The decays and the gate, in low-rank form or whole.
                for (first, second) in [
                    ("ssm_f_a.weight", "ssm_f_b.weight"),
                    ("ssm_g_a.weight", "ssm_g_b.weight"),
                ] {
                    match arch {
                        "kimi-linear" => {
                            square(first, width, d);
                            square(second, all, width);
                        }
                        _ => square(first, all, d),
                    }
                }
            } else if self.is_delta(layer) {
                // Queries and keys of half the heads, values of all.
                let (heads, width) = (self.delta_heads, d / 2);
                let (value, channels) = (heads * width, 2 * heads * width);
                let mut square = |part: &str, rows: usize, cols: usize| {
                    matrix(&mut builder, &name(part), rows, cols, weight_scale);
                };
                square("attn_qkv.weight", channels, d);
                square("attn_gate.weight", value, d);
                square("ssm_out.weight", d, value);
                if arch == "qwen3next" {
                    square("ssm_ba.weight", 2 * heads, d);
                } else {
                    square("ssm_beta.weight", heads, d);
                    square("ssm_alpha.weight", heads, d);
                }
            } else if self.kv_rank > 0 {
                let [n_head, rank, nope, rope, value] = self.latent_shape(layer);
                let q_width = n_head * (nope + rope);
                if self.q_rank > 0 {
                    let q_scale = 1.5 / (self.q_rank as f32).sqrt();
                    let q_rank = self.q_rank;
                    matrix(
                        &mut builder,
                        &name("attn_q_a.weight"),
                        q_rank,
                        d,
                        weight_scale,
                    );
                    matrix(
                        &mut builder,
                        &name("attn_q_b.weight"),
                        q_width,
                        q_rank,
                        q_scale,
                    );
                } else {
                    matrix(
                        &mut builder,
                        &name("attn_q.weight"),
                        q_width,
                        d,
                        weight_scale,
                    );
                }
                if self.latent_source(layer) == layer {
                    matrix(
                        &mut builder,
                        &name("attn_kv_a_mqa.weight"),
                        rank + rope,
                        d,
                        weight_scale,
                    );
                }
                let latent_scale = 1.5 / (rank as f32).sqrt();
                if self.split_kv_b {
                    // One matrix per head, stacked like the experts'.
                    let mut head_rng = Rng(self.seed ^ (0xa0 + layer as u64));
                    let mut per_head = |builder: &mut Builder, part: &str, rows, cols| {
                        let ty = fitting(self.ty, cols);
                        let n = n_head * rows * cols;
                        let data = random_weights(&mut head_rng, ty, n, latent_scale);
                        let dims = [cols as u64, rows as u64, n_head as u64];
                        builder.weights(&name(part), &dims, ty, data);
                    };
                    per_head(&mut builder, "attn_k_b.weight", rank, nope);
                    per_head(&mut builder, "attn_v_b.weight", value, rank);
                } else {
                    // Each head's key rows, then its value rows.
                    let rows = n_head * (nope + value);
                    matrix(
                        &mut builder,
                        &name("attn_kv_b.weight"),
                        rows,
                        rank,
                        latent_scale,
                    );
                }
            } else if self.fused {
                matrix(
                    &mut builder,
                    &name("attn_qkv.weight"),
                    q_dim + 2 * kv_dim,
                    d,
                    weight_scale,
                );
            } else {
                // A gate for every output comes with the queries.
                let q_rows = if self.delta_heads > 0 { 2 } else { 1 } * q_dim;
                matrix(
                    &mut builder,
                    &name("attn_q.weight"),
                    q_rows,
                    d,
                    weight_scale,
                );
                if self.owns_kv(layer) {
                    matrix(
                        &mut builder,
                        &name("attn_k.weight"),
                        kv_dim,
                        d,
                        weight_scale,
                    );
                    if !self.values_from_keys {
                        matrix(
                            &mut builder,
                            &name("attn_v.weight"),
                            kv_dim,
                            d,
                            weight_scale,
                        );
                    }
                }
            }
            if !self.is_conv(layer) && !self.is_delta(layer) {
                // Latent attention's output reads its value heads.
                let [n_head, _, _, _, value] = self.latent_shape(layer);
                let out_cols = if self.kv_rank > 0 {
                    n_head * value
                } else {
                    q_dim
                };
                matrix(
                    &mut builder,
                    &name("attn_output.weight"),
                    d,
                    out_cols,
                    weight_scale,
                );
                if self.head_gate || self.output_gate {
                    let rows = match self.output_gate {
                        true => q_dim,
                        false => n_head,
                    };
                    matrix(
                        &mut builder,
                        &name("attn_gate.weight"),
                        rows,
                        d,
                        weight_scale,
                    );
                }
            }
            if self.has_indexer(layer) {
                let (heads, width) = self.index_shape();
                let q_cols = if self.q_rank > 0 { self.q_rank } else { d };
                let maps = match arch {
                    "minimax-m3" => vec![("q_proj", heads * width, d), ("k_proj", width, d)],
                    _ => vec![
                        ("attn_q_b", heads * width, q_cols),
                        ("attn_k", width, d),
                        ("proj", heads, d),
                    ],
                };
                for (part, rows, cols) in maps {
                    let part = name(&format!("indexer.{part}.weight"));
                    matrix(&mut builder, &part, rows, cols, weight_scale);
                }
            }
            if self.has_experts(layer) {
                // One matrix per expert, stacked in a three-dimensional
                // tensor, innermost dimension first.
                let count = self.experts;
                let mut expert_rng = Rng(self.seed ^ (0xe0 + layer as u64));
                let mut stacked = |builder: &mut Builder, part: &str, rows: usize, cols: usize| {
                    let n = count * rows * cols;
                    let data = random_weights(&mut expert_rng, self.ty, n, weight_scale);
                    let dims = [cols as u64, rows as u64, count as u64];
                    builder.weights(&name(part), &dims, self.ty, data);
                };
                if self.fused_experts {
                    stacked(&mut builder, "ffn_gate_up_exps.weight", 2 * n_ff, d);
                } else {
                    stacked(&mut builder, "ffn_gate_exps.weight", n_ff, d);
                    stacked(&mut builder, "ffn_up_exps.weight", n_ff, d);
                }
                stacked(&mut builder, "ffn_down_exps.weight", d, n_ff);
                matrix(
                    &mut builder,
                    &name("ffn_gate_inp.weight"),
                    count,
                    d,
                    weight_scale,
                );
                if self.shared_expert {
                    matrix(
                        &mut builder,
                        &name("ffn_gate_shexp.weight"),
                        n_ff,
                        d,
                        weight_scale,
                    );
                    matrix(
                        &mut builder,
                        &name("ffn_up_shexp.weight"),
                        n_ff,
                        d,
                        weight_scale,
                    );
                    matrix(
                        &mut builder,
                        &name("ffn_down_shexp.weight"),
                        d,
                        n_ff,
                        weight_scale,
                    );
                }
            } else if self.ungated {
                matrix(&mut builder, &name("ffn_up.weight"), n_ff, d, weight_scale);
                matrix(
                    &mut builder,
                    &name("ffn_down.weight"),
                    d,
                    n_ff,
                    weight_scale,
                );
            } else if self.fused {
                matrix(
                    &mut builder,
                    &name("ffn_up.weight"),
                    2 * n_ff,
                    d,
                    weight_scale,
                );
                matrix(
                    &mut builder,
                    &name("ffn_down.weight"),
                    d,
                    n_ff,
                    weight_scale,
                );
            } else {
                matrix(
                    &mut builder,
                    &name("ffn_gate.weight"),
                    n_ff,
                    d,
                    weight_scale,
                );
                matrix(&mut builder, &name("ffn_up.weight"), n_ff, d, weight_scale);
                matrix(
                    &mut builder,
                    &name("ffn_down.weight"),
                    d,
                    n_ff,
                    weight_scale,
                );
            }
            if self.per_layer > 0 {
                let per = self.per_layer;
                matrix(&mut builder, &name("inp_gate.weight"), per, d, weight_scale);
                matrix(&mut builder, &name("proj.weight"), d, per, weight_scale);
            }
        }

        if arch == "gemma3n" {
            // Four streams, and a low-rank residual beside attention.
            let mut stream_rng = Rng(self.seed ^ 0xa1);
            let mut add = |builder: &mut Builder, name: &str, dims: &[usize], scale: f32| {
                let values = stream_rng.floats(dims.iter().product(), -scale, scale);
                let dims: Vec<u64> = dims.iter().map(|&dim| dim as u64).collect();
                builder.tensor_f32(name, &dims, &values);
            };
            add(&mut builder, "altup_proj.weight", &[d, d, 3], weight_scale);
            let name = "altup_unembd_proj.weight";
            add(&mut builder, name, &[d, d, 3], weight_scale);
            for layer in layers.clone() {
                let name = |part: &str| format!("blk.{layer}.{part}.weight");
                for (part, dims, scale) in [
                    ("altup_router", &[d, 4][..], 2.0),
                    ("altup_router_norm", &[d], 1.0),
                    ("altup_predict_coef", &[4, 16], 0.05),
                    ("altup_correct_coef", &[4, 4], 0.1),
                    ("altup_correct_scale", &[d], 1.0),
                    ("laurel_l", &[d, 8], weight_scale),
                    ("laurel_r", &[8, d], 0.5),
                    ("laurel_post_norm", &[d], 1.0),
                ] {
                    add(&mut builder, &name(part), dims, scale);
                }
            }
        }

        self.own_tensors(&mut builder);
        // Vectors are always stored as f32.
        let mut rng = Rng(self.seed ^ 0x5eed);
        let mut vector = |builder: &mut Builder, name: &str, len: usize, low: f32, high: f32| {
            builder.tensor_f32(name, &[len as u64], &rng.floats(len, low, high));
        };
        // LFM2 files name the final norm after the embeddings.
        let output_norm = match arch {
            "lfm2" => "token_embd_norm.weight",
            "neo-bert" => "enc.output_norm.weight",
            _ => "output_norm.weight",
        };
        if arch == "modern-bert" {
            vector(&mut builder, "token_embd_norm.weight", d, 0.5, 1.5);
        }
        if self.gains {
            vector(&mut builder, output_norm, d, 0.5, 1.5);
        }
        if self.norm_bias {
            vector(&mut builder, "output_norm.bias", d, -0.2, 0.2);
        }
        if matches!(arch, "phi2" | "gptj") {
            vector(&mut builder, "output.bias", self.n_vocab, -0.2, 0.2);
        }
        if self.rope_factors {
            // Divisors for the full-attention layers' rotation.
            let full = (0..self.n_layer)
                .find(|&i| !self.is_conv(i) && !(self.has_window_flags() && self.is_local(i)))
                .map_or(self.head_dim(), |i| self.layer_head_dim(i));
            let dims = if self.rope_dims > 0 {
                self.rope_dims
            } else {
                full
            };
            vector(&mut builder, "rope_freqs.weight", dims / 2, 1.0, 8.0);
        }
        if self.per_layer > 0 {
            vector(
                &mut builder,
                "per_layer_proj_norm.weight",
                self.per_layer,
                0.5,
                1.5,
            );
        }
        if self.longrope {
            let pairs = if self.rope_dims > 0 {
                self.rope_dims
            } else {
                self.head_dim()
            } / 2;
            vector(&mut builder, "rope_factors_short.weight", pairs, 1.0, 2.0);
            vector(&mut builder, "rope_factors_long.weight", pairs, 2.0, 16.0);
        }
        for layer in layers {
            let name = |part: &str| format!("blk.{layer}.{part}");
            let head_dim = self.layer_head_dim(layer);
            let (q_dim, kv_dim) = (self.n_head * head_dim, self.n_head_kv * head_dim);
            // These call their feed-forward norm the post-attention norm.
            let ffn_norm = if self.gpt_oss || (self.delta_heads > 0 && !self.kimi) {
                "post_attention_norm"
            } else {
                "ffn_norm"
            };
            // The norm of the embeddings is all that ModernBERT's first
            // block has.
            let attn_norm = arch != "modern-bert" || layer > 0;
            for (part, present) in [("attn_norm", attn_norm), (ffn_norm, self.ffn_norm)] {
                if !present || !self.pre_norms || !self.gains {
                    continue;
                }
                let (gain, bias) = (format!("{part}.weight"), format!("{part}.bias"));
                vector(&mut builder, &name(&gain), d, 0.5, 1.5);
                if self.norm_bias {
                    vector(&mut builder, &name(&bias), d, -0.2, 0.2);
                }
            }
            if self.sub_norms {
                let n_ff = self.layer_n_ff(layer);
                vector(&mut builder, &name("attn_sub_norm.weight"), q_dim, 0.5, 1.5);
                vector(&mut builder, &name("ffn_sub_norm.weight"), n_ff, 0.5, 1.5);
            }
            if self.out_bias {
                let n_ff = self.layer_n_ff(layer);
                // GPT-J's attention has no biases, its network has.
                if arch != "gptj" {
                    vector(&mut builder, &name("attn_output.bias"), d, -0.2, 0.2);
                }
                vector(&mut builder, &name("ffn_up.bias"), n_ff, -0.2, 0.2);
                vector(&mut builder, &name("ffn_down.bias"), d, -0.2, 0.2);
            }
            if self.gpt_oss {
                let n_ff = self.layer_n_ff(layer);
                vector(
                    &mut builder,
                    &name("attn_sinks.weight"),
                    self.n_head,
                    -1.0,
                    2.0,
                );
                vector(&mut builder, &name("attn_output.bias"), d, -0.2, 0.2);
                vector(
                    &mut builder,
                    &name("ffn_gate_inp.bias"),
                    self.experts,
                    -0.5,
                    0.5,
                );
                // One bias row per expert.
                let count = self.experts as u64;
                let mut bias_rng = Rng(self.seed ^ (0xb0 + layer as u64));
                for (part, width) in [
                    ("ffn_gate_exps.bias", n_ff),
                    ("ffn_up_exps.bias", n_ff),
                    ("ffn_down_exps.bias", d),
                ] {
                    let values = bias_rng.floats(width * self.experts, -0.3, 0.3);
                    builder.tensor_f32(&name(part), &[width as u64, count], &values);
                }
            }
            if self.is_conv(layer) {
                let taps = self.conv_kernel as u64;
                let mut taps_rng = Rng(self.seed ^ (0xc0 + layer as u64));
                let kernel = taps_rng.floats(self.conv_kernel * d, -1.0, 1.0);
                builder.tensor_f32(&name("shortconv.conv.weight"), &[taps, d as u64], &kernel);
            } else if self.is_delta(layer) && self.kimi {
                let (heads, width) = (self.delta_heads, d / 2);
                let mut taps_rng = Rng(self.seed ^ (0xd0 + layer as u64));
                let all = heads * width;
                for part in ["q", "k", "v"] {
                    let kernel = taps_rng.floats(3 * all, -1.0, 1.0);
                    let part = name(&format!("ssm_conv1d_{part}.weight"));
                    builder.tensor_f32(&part, &[3, 1, all as u64, 1], &kernel);
                }
                // Rates are negative, unless a bound is.
                let (low, high) = match arch {
                    "kimi-linear" => (-2.0, -0.5),
                    _ => (0.5, 2.0),
                };
                vector(&mut builder, &name("ssm_dt.bias"), all, -2.0, 0.0);
                vector(&mut builder, &name("ssm_a"), heads, low, high);
                vector(&mut builder, &name("ssm_norm.weight"), width, 0.5, 1.5);
            } else if self.is_delta(layer) {
                let (heads, width) = (self.delta_heads, d / 2);
                let channels = 2 * heads * width;
                let mut taps_rng = Rng(self.seed ^ (0xd0 + layer as u64));
                let kernel = taps_rng.floats(3 * channels, -1.0, 1.0);
                builder.tensor_f32(&name("ssm_conv1d.weight"), &[3, channels as u64], &kernel);
                vector(&mut builder, &name("ssm_dt.bias"), heads, -2.0, 0.0);
                vector(&mut builder, &name("ssm_a"), heads, -2.0, -0.5);
                vector(&mut builder, &name("ssm_norm.weight"), width, 0.5, 1.5);
            } else if self.qk_norm {
                let (q_width, k_width) = if self.wide_qk_norm {
                    (q_dim, kv_dim)
                } else {
                    (head_dim, head_dim)
                };
                vector(&mut builder, &name("attn_q_norm.weight"), q_width, 0.5, 1.5);
                if self.owns_kv(layer) {
                    vector(&mut builder, &name("attn_k_norm.weight"), k_width, 0.5, 1.5);
                }
            }
            if self.has_experts(layer) {
                if self.choice_bias {
                    vector(
                        &mut builder,
                        &name("exp_probs_b.bias"),
                        self.experts,
                        -0.5,
                        0.5,
                    );
                }
                if self.shared_expert && self.shared_gate {
                    vector(
                        &mut builder,
                        &name("ffn_gate_inp_shexp.weight"),
                        d,
                        -0.2,
                        0.2,
                    );
                }
            }
            if self.has_indexer(layer) {
                let width = self.index_shape().1;
                let mut norm = |part: &str, len: usize, bias: bool| {
                    let part = name(&format!("indexer.{part}"));
                    vector(&mut builder, &format!("{part}.weight"), len, 0.5, 1.5);
                    if bias {
                        vector(&mut builder, &format!("{part}.bias"), len, -0.2, 0.2);
                    }
                };
                norm("k_norm", width, arch != "minimax-m3");
                match arch {
                    "minimax-m3" => norm("q_norm", width, false),
                    "mistral-large4" => norm("q_norm", d, true),
                    _ => {}
                }
            }
            if arch == "mistral-large4" {
                // Each head's queries grow with the position.
                let mut grow = |part: &str, heads: usize| {
                    let part = name(part);
                    vector(&mut builder, &format!("{part}.weight"), heads, 0.1, 0.3);
                    vector(&mut builder, &format!("{part}.bias"), heads, 0.8, 1.2);
                };
                grow("attn_ssmax", self.n_head);
                if self.has_indexer(layer) {
                    grow("indexer.ssmax", self.index_shape().0);
                }
            }
            if arch == "dots3note" {
                let rope = self.rope_dims;
                vector(&mut builder, &name("attn_k_norm.weight"), rope, 0.5, 1.5);
            }
            let own_latent = self.latent_source(layer) == layer;
            if self.kv_rank > 0 && !self.is_delta(layer) && own_latent {
                vector(
                    &mut builder,
                    &name("attn_kv_a_norm.weight"),
                    self.latent_shape(layer)[1],
                    0.5,
                    1.5,
                );
                if self.q_rank > 0 {
                    vector(
                        &mut builder,
                        &name("attn_q_a_norm.weight"),
                        self.q_rank,
                        0.5,
                        1.5,
                    );
                }
            }
            if self.post_norm {
                vector(
                    &mut builder,
                    &name("post_attention_norm.weight"),
                    d,
                    0.5,
                    1.5,
                );
                vector(&mut builder, &name("post_ffw_norm.weight"), d, 0.5, 1.5);
            }
            if self.per_layer > 0 {
                vector(&mut builder, &name("post_norm.weight"), d, 0.5, 1.5);
            }
            if self.output_scale {
                vector(
                    &mut builder,
                    &name("layer_output_scale.weight"),
                    1,
                    0.5,
                    1.5,
                );
            }
            if self.bias && !self.is_conv(layer) {
                if self.fused {
                    vector(
                        &mut builder,
                        &name("attn_qkv.bias"),
                        q_dim + 2 * kv_dim,
                        -0.2,
                        0.2,
                    );
                } else {
                    if self.qk_offset == 0.0 {
                        vector(&mut builder, &name("attn_q.bias"), q_dim, -0.2, 0.2);
                        vector(&mut builder, &name("attn_k.bias"), kv_dim, -0.2, 0.2);
                    } else {
                        for (part, dim) in [("attn_q.bias", q_dim), ("attn_k.bias", kv_dim)] {
                            let all: Vec<f32> = (0..dim)
                                .map(|at| match self.has_offset(at) {
                                    true => self.qk_offset,
                                    false => 0.0,
                                })
                                .collect();
                            builder.tensor_f32(&name(part), &[dim as u64], &all);
                        }
                    }
                    vector(&mut builder, &name("attn_v.bias"), kv_dim, -0.2, 0.2);
                }
            }
        }
        self.fold(&mut builder);
        builder.build()
    }

    /// Says of the matrices so far that they are stored folded. They are
    /// random, so they stand for others then, and need no change.
    pub(crate) fn fold(&self, builder: &mut Builder) {
        let (block, signed) = self.folded;
        if block == 0 {
            return;
        }
        let kinds = [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_qkv",
            "attn_gate",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
            "ffn_gate_exps",
            "ffn_up_exps",
            "ffn_down_exps",
            "ffn_gate_up_exps",
            "ffn_gate_shexp",
            "ffn_up_shexp",
            "ffn_down_shexp",
            "ssm_out",
            "shortconv.in_proj",
            "shortconv.out_proj",
        ];
        let of_block = |name: &str| {
            let (_, kind) = name.strip_prefix("blk.")?.split_once('.')?;
            Some(kinds.contains(&kind.strip_suffix(".weight")?))
        };
        let mut widths = Vec::new();
        let (mut matrices, mut tables) = (Vec::new(), Vec::new());
        for (name, width) in builder.tensors() {
            match name {
                "token_embd.weight" => tables.push(name.to_string()),
                "output.weight" => matrices.push(name.to_string()),
                _ if of_block(name) == Some(true) => matrices.push(name.to_string()),
                _ => continue,
            }
            if !widths.contains(&(width as i32)) {
                widths.push(width as i32);
            }
        }
        let tied = !matrices.iter().any(|name| name == "output.weight");
        let key = |name: &str| format!("prism.hadamard.{name}");
        let matrices: Vec<&[u8]> = matrices.iter().map(|name| name.as_bytes()).collect();
        let tables: Vec<&[u8]> = tables.iter().map(|name| name.as_bytes()).collect();
        builder
            .u32(&key("version"), if tied { 2 } else { 1 })
            .bool(&key("tied_output"), tied)
            .u32(&key("block_size"), block as u32)
            .string(&key("transform"), "normalized-sylvester-walsh-hadamard")
            .string(&key("axis"), "input-last-dimension")
            .string(
                &key("sign_mode"),
                if signed { "explicit" } else { "identity" },
            )
            // Files of Qwen3-Next keep the heads in the order of the model.
            .bool(
                &key("gdn_v_grouped"),
                self.delta_heads > 0 && self.arch != "qwen3next",
            )
            .strings(&key("weight_names"), &matrices)
            .strings(&key("inverse_weight_names"), &tables);
        if signed {
            let count = widths.iter().sum::<i32>() as usize;
            let floats = Rng(self.seed + 40).floats(count, -1.0, 1.0);
            let signs: Vec<i32> = floats.iter().map(|v| 1 - 2 * (*v < 0.0) as i32).collect();
            builder
                .i32s(&key("sign_widths"), &widths)
                .i32s(&key("sign_values"), &signs);
        }
    }
}

/// What only some architectures have.
impl TinyModel {
    /// Metadata of one architecture. It comes before what all of them have,
    /// because the first of two entries under one key counts.
    fn own_metadata(&self, builder: &mut Builder) {
        let arch = self.arch;
        let key = |suffix: &str| format!("{arch}.{suffix}");
        match arch {
            "deci" => {
                // Attention, a linear map, no attention, nothing, attention.
                let (heads, kv) = (self.n_head as i32, self.n_head_kv as i32);
                let ff = self.n_ff as i32;
                builder
                    .i32s(&key("attention.head_count"), &[heads, heads, 0, 0, heads])
                    .i32s(&key("attention.head_count_kv"), &[kv, 0, 0, 0, kv])
                    .i32s(&key("feed_forward_length"), &[ff, ff, ff, 0, ff]);
            }
            "domynedge" => {
                let rotates: Vec<bool> = (0..self.n_layer).map(|i| self.is_local(i)).collect();
                builder.bools(&key("attention.rope_pattern"), &rotates);
            }
            "jais" | "mpt" => {
                builder.f32(&key("attention.max_alibi_bias"), 8.0);
            }
            "cohere_asr_v2" => {
                builder
                    .u32(&key("decoder_start_token_id"), 2)
                    .strings("general.languages", &[b"de", b"en", b"ja"]);
            }
            "muse-glimmer" => {
                builder
                    .f32(&key("logit_scale"), 0.5)
                    .f32(&key("final_logit_softcapping"), 5.0);
            }
            "talkie" => {
                builder.f32(&key("logit_scale"), 0.7);
            }
            "llama-embed" => {
                builder.bool(&key("attention.causal"), false);
            }
            // M-RoPE: sections of a head's pairs for the time, the line and
            // the column of a position. Qwen3-VL's take turns, and leave two
            // pairs to the fourth axis.
            "qwen2vl" => {
                builder.i32s(&key("rope.dimension_sections"), &[1, 1, 2, 0]);
            }
            // Rows of media add one more row after the first block
            // (deepstack), or after as many as `numbers` says.
            "qwen3vl" => {
                builder.i32s(&key("rope.dimension_sections"), &[4, 1, 1, 0]);
                let deepstack = key("n_deepstack_layers");
                if !self.numbers.iter().any(|(name, _)| *name == deepstack) {
                    builder.u32(&deepstack, 1);
                }
            }
            // A pair of a head's four for each axis, and a base that turns
            // even the last of them.
            "hunyuan_vl" => {
                let pairs = self.head_dim() as i32 / 8;
                builder
                    .i32s(&key("rope.dimension_sections"), &[pairs; 4])
                    .f32(&key("rope.freq_base"), 20.0)
                    .f32(&key("rope.scaling.alpha"), 2.0);
            }
            "minicpm3" => {
                // Files leave this out, and then it is the heads' share.
                assert_eq!(self.value_dims, self.head_dim());
                builder.u32(&key("rope.scaling.original_context_length"), 256);
            }
            _ => {}
        }
    }

    /// Tensors of one architecture: norms of queries and keys of other kinds,
    /// and factors.
    fn own_tensors(&self, builder: &mut Builder) {
        let mut rng = Rng(self.seed ^ 0x0a11);
        let d = self.n_embd;
        let mut add = |name: &str, dims: &[usize], low: f32, high: f32| {
            let values = rng.floats(dims.iter().product(), low, high);
            let dims: Vec<u64> = dims.iter().map(|&dim| dim as u64).collect();
            builder.tensor_f32(name, &dims, &values);
        };
        if self.arch == "bloom" {
            add("token_embd_norm.weight", &[d], 0.5, 1.5);
            add("token_embd_norm.bias", &[d], -0.2, 0.2);
        }
        for layer in 0..self.n_layer {
            let name = |part: &str| format!("blk.{layer}.{part}");
            let head_dim = self.layer_head_dim(layer);
            let both = [
                ("attn_q_norm", self.n_head),
                ("attn_k_norm", self.n_head_kv),
            ];
            match self.arch {
                "domynedge" => add(&name("attn_k_norm.weight"), &[head_dim], 0.5, 1.5),
                "talkie" => {
                    add(&name("attn_q_norm.weight"), &[1, self.n_head], 0.5, 1.5);
                    add(&name("attn_output.scale"), &[1], 0.5, 1.5);
                    add(&name("ffn_down.scale"), &[1], 0.5, 1.5);
                }
                "chameleon" => {
                    for (part, heads) in both {
                        let part = name(part);
                        add(&format!("{part}.weight"), &[head_dim, heads], 0.5, 1.5);
                        add(&format!("{part}.bias"), &[head_dim, heads], -0.2, 0.2);
                    }
                }
                // Each block attends to rows of a sound as well.
                "cohere_asr_v2" => {
                    let cross = |part: &str| format!("dec.blk.{layer}.cross_attn_{part}.weight");
                    add(&cross("norm"), &[d], 0.5, 1.5);
                    for part in ["q", "k", "v"] {
                        add(&cross(part), &[d, head_dim * self.n_head], -0.3, 0.3);
                    }
                    add(&cross("o"), &[head_dim * self.n_head, d], -0.3, 0.3);
                    add(&cross("q_norm"), &[head_dim], 0.5, 1.5);
                    add(&cross("k_norm"), &[head_dim], 0.5, 1.5);
                }
                "mpt" => {
                    for (part, heads) in both {
                        let part = name(part);
                        add(&format!("{part}.weight"), &[head_dim * heads], 0.5, 1.5);
                        add(&format!("{part}.bias"), &[head_dim * heads], -0.2, 0.2);
                    }
                    add(&name("ffn.act.scales"), &[self.n_ff], 0.5, 2.0);
                }
                _ => {}
            }
        }
    }
}

/// Synthetic models with Mamba blocks: Mamba and Falcon Mamba, Mamba 2, and
/// the hybrids with attention. Granite 4.0 H and Jamba alternate the two and
/// give every block a feed-forward network. Falcon-H1 runs them side by
/// side. Nemotron-H's layers are one half of a block each.
impl TinyModel {
    /// Channels of each Mamba 2 head.
    const SSM_HEAD_DIM: usize = 16;

    /// True when layer `index` has a Mamba block.
    pub fn is_mamba(&self, index: usize) -> bool {
        self.ssm_state > 0
            && match self.arch {
                "granitehybrid" | "jamba" => index % 3 != 1,
                "nemotron_h" | "nemotron_h_moe" => index % 3 == 0,
                _ => true,
            }
    }

    /// True when layer `index` of a model with Mamba blocks has attention.
    fn attends(&self, index: usize) -> bool {
        match self.arch {
            "granitehybrid" | "jamba" => !self.is_mamba(index),
            "nemotron_h" | "nemotron_h_moe" => index % 3 == 2,
            arch => arch == "falcon-h1",
        }
    }

    /// True when layer `index` of one has a feed-forward network.
    fn has_network(&self, index: usize) -> bool {
        match self.arch {
            "granitehybrid" | "jamba" | "falcon-h1" => true,
            arch => arch.starts_with("nemotron_h") && index % 3 == 1,
        }
    }

    /// Serializes a model with Mamba blocks as the bytes of a GGUF file,
    /// with the tensor names and shapes of llama.cpp's converter.
    fn build_ssm(&self) -> Vec<u8> {
        let (arch, d) = (self.arch, self.n_embd);
        let mamba2 = !matches!(arch, "mamba" | "jamba");
        let hybrid = !matches!(arch, "mamba" | "mamba2");
        let (inner, state, groups) = (2 * d, self.ssm_state, self.ssm_groups);
        let heads = if mamba2 {
            inner / Self::SSM_HEAD_DIM
        } else {
            inner
        };
        // Mamba 1's time step rank, as Hugging Face sets it by default.
        let rank = if mamba2 { heads } else { d.div_ceil(16) };
        let channels = if mamba2 {
            inner + 2 * groups * state
        } else {
            inner
        };
        let taps = 4;
        let layers = 0..self.n_layer;

        let mut builder = Builder::new();
        let key = |suffix: &str| format!("{arch}.{suffix}");
        builder
            .string("general.architecture", arch)
            .string("general.name", "tiny test model")
            .u32(&key("context_length"), 512)
            .u32(&key("embedding_length"), d as u32)
            .u32(&key("block_count"), self.n_layer as u32)
            .u32(&key("attention.head_count"), self.n_head as u32)
            .f32(&key("attention.layer_norm_rms_epsilon"), 1e-5)
            .u32(&key("ssm.conv_kernel"), taps as u32)
            .u32(&key("ssm.inner_size"), inner as u32)
            .u32(&key("ssm.state_size"), state as u32)
            .u32(&key("ssm.time_step_rank"), rank as u32);
        if mamba2 {
            builder.u32(&key("ssm.group_count"), groups as u32);
        } else {
            builder.bool(&key("ssm.dt_b_c_rms"), self.ssm_norms);
        }
        // Layers without attention have no key/value heads, and Nemotron-H's
        // layers without a feed-forward network no width of it.
        let each = |present: &dyn Fn(usize) -> bool, value: usize| -> Vec<i32> {
            layers
                .clone()
                .map(|i| if present(i) { value as i32 } else { 0 })
                .collect()
        };
        let halves = arch.starts_with("nemotron_h");
        let widths = each(&|i| self.has_network(i) || !halves, self.n_ff);
        builder.i32s(&key("feed_forward_length"), &widths);
        if hybrid {
            let kv_heads = each(&|i| self.attends(i), self.n_head_kv);
            builder
                .i32s(&key("attention.head_count_kv"), &kv_heads)
                .f32(&key("rope.freq_base"), 10000.0);
        }
        if arch == "nemotron_h_moe" {
            self.nemotron_settings(&mut builder);
        }
        if arch == "granitehybrid" {
            builder
                .bool(&key("rope.scaling.finetuned"), false)
                .f32(&key("embedding_scale"), 2.0)
                .f32(&key("residual_scale"), 0.5)
                .f32(&key("logit_scale"), 3.0)
                .f32(&key("attention.scale"), 0.3);
        }

        // A minimal vocabulary: three special tokens, then one per id.
        let texts: Vec<String> = (0..self.n_vocab)
            .map(|id| match id {
                0 => "<unk>".to_string(),
                1 => "<s>".to_string(),
                2 => "</s>".to_string(),
                _ => format!("w{id}"),
            })
            .collect();
        let refs: Vec<&[u8]> = texts.iter().map(|text| text.as_bytes()).collect();
        let types: Vec<i32> = (0..self.n_vocab)
            .map(|id| if id < 3 { 3 } else { 1 })
            .collect();
        builder
            .string("tokenizer.ggml.model", "llama")
            .strings("tokenizer.ggml.tokens", &refs)
            .f32s("tokenizer.ggml.scores", &vec![0.0; self.n_vocab])
            .i32s("tokenizer.ggml.token_type", &types);

        let mut rng = Rng(self.seed);
        let mut matrix = |builder: &mut Builder, name: &str, rows: usize, cols: usize| {
            // Mamba 1's time step projection is too narrow for blocks, so
            // files keep it in half floats, as llama.cpp's quantizer does.
            let ty = if cols % self.ty.block_len() == 0 {
                self.ty
            } else {
                TensorType::F16
            };
            let magnitude = 1.5 / (cols as f32).sqrt();
            let data = random_weights(&mut rng, ty, rows * cols, magnitude);
            builder.weights(name, &[cols as u64, rows as u64], ty, data);
        };
        matrix(&mut builder, "token_embd.weight", self.n_vocab, d);
        // Mamba models tie the output to the embeddings.
        if arch != "mamba" {
            matrix(&mut builder, "output.weight", self.n_vocab, d);
        }
        let head_dim = if hybrid { self.head_dim() } else { 0 };
        for layer in layers.clone() {
            let name = |part: &str| format!("blk.{layer}.{part}");
            if self.is_mamba(layer) {
                let in_rows = if mamba2 {
                    inner + channels + heads
                } else {
                    2 * inner
                };
                matrix(&mut builder, &name("ssm_in.weight"), in_rows, d);
                if !mamba2 {
                    matrix(&mut builder, &name("ssm_x.weight"), rank + 2 * state, inner);
                    matrix(&mut builder, &name("ssm_dt.weight"), inner, rank);
                }
                matrix(&mut builder, &name("ssm_out.weight"), d, inner);
            }
            if self.attends(layer) {
                let (q_dim, kv_dim) = (self.n_head * head_dim, self.n_head_kv * head_dim);
                matrix(&mut builder, &name("attn_q.weight"), q_dim, d);
                matrix(&mut builder, &name("attn_k.weight"), kv_dim, d);
                matrix(&mut builder, &name("attn_v.weight"), kv_dim, d);
                matrix(&mut builder, &name("attn_output.weight"), d, q_dim);
            }
            if self.has_network(layer) {
                if arch == "nemotron_h_moe" {
                    self.nemotron_experts(&mut builder, layer);
                    continue;
                }
                if !halves {
                    matrix(&mut builder, &name("ffn_gate.weight"), self.n_ff, d);
                }
                matrix(&mut builder, &name("ffn_up.weight"), self.n_ff, d);
                matrix(&mut builder, &name("ffn_down.weight"), d, self.n_ff);
            }
        }

        // Vectors are stored as f32. The decay rates are negative, and with
        // the time step's bias they keep a few positions in the state.
        let mut rng = Rng(self.seed ^ 0x55a);
        let mut vector =
            |builder: &mut Builder, name: &str, dims: &[usize], low: f32, high: f32| {
                let len = dims.iter().product();
                let dims: Vec<u64> = dims.iter().map(|&dim| dim as u64).collect();
                builder.tensor_f32(name, &dims, &rng.floats(len, low, high));
            };
        vector(&mut builder, "output_norm.weight", &[d], 0.5, 1.5);
        for layer in layers {
            let name = |part: &str| format!("blk.{layer}.{part}");
            vector(&mut builder, &name("attn_norm.weight"), &[d], 0.5, 1.5);
            if self.has_network(layer) && !halves {
                // Falcon-H1's files leave the suffix off.
                let ffn_norm = match arch {
                    "falcon-h1" => "ffn_norm",
                    _ => "ffn_norm.weight",
                };
                vector(&mut builder, &name(ffn_norm), &[d], 0.5, 1.5);
            }
            if !self.is_mamba(layer) {
                continue;
            }
            if arch == "jamba" {
                for (part, width) in [
                    ("ssm_dt_norm.weight", rank),
                    ("ssm_b_norm.weight", state),
                    ("ssm_c_norm.weight", state),
                ] {
                    vector(&mut builder, &name(part), &[width], 0.5, 1.5);
                }
            }
            let per_head = if mamba2 { 1 } else { state };
            let mut rates = Rng(self.seed ^ (0xa0 + layer as u64));
            let a: Vec<f32> = rates
                .floats(per_head * heads, -2.0, 0.5)
                .iter()
                .map(|log| -log.exp())
                .collect();
            builder.tensor_f32(&name("ssm_a"), &[per_head as u64, heads as u64], &a);
            vector(
                &mut builder,
                &name("ssm_conv1d.weight"),
                &[taps, channels],
                -1.0,
                1.0,
            );
            vector(
                &mut builder,
                &name("ssm_conv1d.bias"),
                &[channels],
                -0.2,
                0.2,
            );
            vector(&mut builder, &name("ssm_dt.bias"), &[heads], -2.0, 0.0);
            if mamba2 {
                vector(&mut builder, &name("ssm_d"), &[1, heads], 0.5, 1.5);
                vector(
                    &mut builder,
                    &name("ssm_norm.weight"),
                    &[inner / groups, groups],
                    0.5,
                    1.5,
                );
            } else {
                vector(&mut builder, &name("ssm_d"), &[inner], 0.5, 1.5);
            }
        }
        builder.build()
    }
}

impl TinyModel {
    /// Serializes an RWKV model, in the shapes llama.cpp's converter
    /// writes. The low-rank maps are f32 whatever the type of the large
    /// matrices, as converted files keep them in floats.
    fn build_rwkv(&self) -> Vec<u8> {
        let arch = self.arch;
        let v7 = arch == "rwkv7";
        let (d, n_ff) = (self.n_embd, self.n_ff);
        let head_size = self.head_dim();
        let mut builder = Builder::new();
        builder
            .string("general.architecture", arch)
            .string("general.name", "tiny test model")
            .u32(&format!("{arch}.context_length"), 1 << 20)
            .u32(&format!("{arch}.embedding_length"), d as u32)
            .u32(&format!("{arch}.block_count"), self.n_layer as u32)
            .u32(&format!("{arch}.attention.head_count"), 0)
            .u32(&format!("{arch}.wkv.head_size"), head_size as u32)
            .u32(&format!("{arch}.feed_forward_length"), n_ff as u32)
            .f32(&format!("{arch}.attention.layer_norm_epsilon"), 1e-5);
        if !v7 {
            builder.u32(&format!("{arch}.rescale_every_n_layers"), 2);
        }

        // An RWKV World vocabulary: a control token, then plain words.
        let texts: Vec<String> = (0..self.n_vocab)
            .map(|id| match id {
                0 => "<s>".to_string(),
                _ => format!("w{id} "),
            })
            .collect();
        let refs: Vec<&[u8]> = texts.iter().map(|text| text.as_bytes()).collect();
        let types: Vec<i32> = (0..self.n_vocab)
            .map(|id| if id == 0 { 3 } else { 1 })
            .collect();
        builder
            .string("tokenizer.ggml.model", "rwkv")
            .strings("tokenizer.ggml.tokens", &refs)
            .i32s("tokenizer.ggml.token_type", &types)
            .u32("tokenizer.ggml.bos_token_id", 0)
            .u32("tokenizer.ggml.eos_token_id", 0);

        // The large matrices, in the model's type.
        let mut rng = Rng(self.seed);
        let mut matrix =
            |builder: &mut Builder, name: &str, rows: usize, cols: usize, magnitude: f32| {
                let data = random_weights(&mut rng, self.ty, rows * cols, magnitude);
                builder.weights(name, &[cols as u64, rows as u64], self.ty, data);
            };
        let scale = |width: usize| 1.5 / (width as f32).sqrt();
        matrix(&mut builder, "token_embd.weight", self.n_vocab, d, 1.0);
        matrix(&mut builder, "output.weight", self.n_vocab, d, scale(d));
        for layer in 0..self.n_layer {
            let name = |part: &str| format!("blk.{layer}.{part}.weight");
            let mut squares = vec![
                "time_mix_key",
                "time_mix_value",
                "time_mix_receptance",
                "time_mix_output",
            ];
            if !v7 {
                squares.extend(["time_mix_gate", "channel_mix_receptance"]);
            }
            for part in squares {
                matrix(&mut builder, &name(part), d, d, scale(d));
            }
            matrix(&mut builder, &name("channel_mix_key"), n_ff, d, scale(d));
            matrix(
                &mut builder,
                &name("channel_mix_value"),
                d,
                n_ff,
                scale(n_ff),
            );
        }

        // Everything else in f32. Amounts that move toward the previous
        // token lie between 0 and 1.
        let mut rng = Rng(self.seed ^ 0x5eed);
        let mut floats = |builder: &mut Builder, name: &str, dims: &[u64], low: f32, high: f32| {
            let n = dims.iter().product::<u64>() as usize;
            builder.tensor_f32(name, dims, &rng.floats(n, low, high));
        };
        let d64 = d as u64;
        for norm in ["token_embd_norm", "output_norm"] {
            floats(&mut builder, &format!("{norm}.weight"), &[d64], 0.5, 1.5);
            floats(&mut builder, &format!("{norm}.bias"), &[d64], -0.2, 0.2);
        }
        // Ranks of the low-rank maps: decay, learning rate, value mix and
        // gate in RWKV-7, then the token shift's five parts and the decay
        // in RWKV-6.
        let (w_rank, a_rank, v_rank, g_rank) = (8u64, 8u64, 4u64, 16u64);
        let (mix_rank, decay_rank) = (4u64, 8u64);
        for layer in 0..self.n_layer {
            let name = |part: &str| format!("blk.{layer}.{part}");
            for norm in ["attn_norm", "attn_norm_2", "time_mix_ln"] {
                let weight = name(&format!("{norm}.weight"));
                floats(&mut builder, &weight, &[d64], 0.5, 1.5);
                floats(
                    &mut builder,
                    &name(&format!("{norm}.bias")),
                    &[d64],
                    -0.2,
                    0.2,
                );
            }
            floats(
                &mut builder,
                &name("channel_mix_lerp_k.weight"),
                &[d64],
                0.0,
                1.0,
            );
            if v7 {
                let lerp = name("time_mix_lerp_fused.weight");
                floats(&mut builder, &lerp, &[d64, 1, 1, 6], 0.0, 1.0);
                // Each low-rank map: a base (none for the gate), a map down
                // to its rank and one back up, each scaled for its input.
                // The converter gives the first block stand-ins for the
                // value mix, of the learning rate's rank.
                let value_rank = if layer == 0 { a_rank } else { v_rank };
                let maps = [
                    ("w", w_rank),
                    ("a", a_rank),
                    ("v", value_rank),
                    ("g", g_rank),
                ];
                for (part, rank) in maps {
                    if part != "g" {
                        let base = name(&format!("time_mix_{part}0.weight"));
                        floats(&mut builder, &base, &[d64], -1.0, 1.0);
                    }
                    let (down, up) = (scale(d), scale(rank as usize));
                    let first = name(&format!("time_mix_{part}1.weight"));
                    floats(&mut builder, &first, &[d64, rank], -down, down);
                    let second = name(&format!("time_mix_{part}2.weight"));
                    floats(&mut builder, &second, &[rank, d64], -up, up);
                }
                floats(&mut builder, &name("time_mix_k_k.weight"), &[d64], 0.5, 1.5);
                floats(&mut builder, &name("time_mix_k_a.weight"), &[d64], 0.0, 1.0);
                floats(
                    &mut builder,
                    &name("time_mix_r_k.weight"),
                    &[d64],
                    -0.5,
                    0.5,
                );
            } else {
                let (down, up) = (scale(d), scale(mix_rank as usize));
                let wide = [d64, 5 * mix_rank];
                floats(
                    &mut builder,
                    &name("time_mix_w1.weight"),
                    &wide,
                    -down,
                    down,
                );
                let stacked = [mix_rank, d64, 5];
                floats(&mut builder, &name("time_mix_w2.weight"), &stacked, -up, up);
                floats(
                    &mut builder,
                    &name("time_mix_lerp_x.weight"),
                    &[d64],
                    0.0,
                    1.0,
                );
                let lerp = name("time_mix_lerp_fused.weight");
                floats(&mut builder, &lerp, &[d64, 1, 1, 5], 0.0, 1.0);
                let heads = (d / head_size) as u64;
                let first = [head_size as u64, heads];
                floats(
                    &mut builder,
                    &name("time_mix_first.weight"),
                    &first,
                    -1.0,
                    1.0,
                );
                floats(
                    &mut builder,
                    &name("time_mix_decay.weight"),
                    &[d64],
                    -2.0,
                    1.0,
                );
                let (down, up) = (scale(d), scale(decay_rank as usize));
                let first = name("time_mix_decay_w1.weight");
                floats(&mut builder, &first, &[d64, decay_rank], -down, down);
                let second = name("time_mix_decay_w2.weight");
                floats(&mut builder, &second, &[decay_rank, d64], -up, up);
                floats(
                    &mut builder,
                    &name("channel_mix_lerp_r.weight"),
                    &[d64],
                    0.0,
                    1.0,
                );
            }
        }
        builder.build()
    }
}
