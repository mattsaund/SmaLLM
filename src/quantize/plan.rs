//! Which type each tensor of a model gets.
//!
//! A model loses little when its weights get fewer bits, but not every tensor
//! bears it as well as others. So a file of Q4_K_M has most of its weights in
//! Q4_K, and those that matter most in Q6_K. Vectors, norms and small tables stay
//! as they are.
//!
//! The rules are those of llama.cpp (`llama-quant.cpp`), and so is what they lead
//! to. They were found by trying, over years and on many models. Where one asks for
//! a name or a count of layers, there is no more to it than that.

use super::Options;
use crate::gguf::{Gguf, TensorInfo};
use crate::tensor::TensorType;

/// A mix of types. It is named for the one that most weights have, and most have an
/// S, M or L behind it for a small, a medium or a large one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mix {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q2KS,
    Q3KS,
    Q3KM,
    Q3KL,
    Q4KS,
    Q4KM,
    Q5KS,
    Q5KM,
    Q6K,
    Iq1S,
    Iq1M,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq2M,
    Iq3Xxs,
    Iq3Xs,
    Iq3S,
    Iq3M,
    Iq4Nl,
    Iq4Xs,
    Tq1_0,
    Tq2_0,
    Ptq1_0,
    Q1_0,
    Q2_0,
    Mxfp4Moe,
}

/// Every mix with its name, its number in `general.file_type`, and the type that
/// most weights get.
const MIXES: [(Mix, &str, u32, TensorType); 36] = [
    (Mix::F32, "F32", 0, TensorType::F32),
    (Mix::F16, "F16", 1, TensorType::F16),
    (Mix::Bf16, "BF16", 32, TensorType::BF16),
    (Mix::Q8_0, "Q8_0", 7, TensorType::Q8_0),
    (Mix::Q6K, "Q6_K", 18, TensorType::Q6K),
    (Mix::Q5KM, "Q5_K_M", 17, TensorType::Q5K),
    (Mix::Q5KS, "Q5_K_S", 16, TensorType::Q5K),
    (Mix::Q4KM, "Q4_K_M", 15, TensorType::Q4K),
    (Mix::Q4KS, "Q4_K_S", 14, TensorType::Q4K),
    (Mix::Q3KL, "Q3_K_L", 13, TensorType::Q3K),
    (Mix::Q3KM, "Q3_K_M", 12, TensorType::Q3K),
    (Mix::Q3KS, "Q3_K_S", 11, TensorType::Q3K),
    (Mix::Q2K, "Q2_K", 10, TensorType::Q2K),
    (Mix::Q2KS, "Q2_K_S", 21, TensorType::Q2K),
    (Mix::Iq4Nl, "IQ4_NL", 25, TensorType::Iq4Nl),
    (Mix::Iq4Xs, "IQ4_XS", 30, TensorType::Iq4Xs),
    (Mix::Iq3M, "IQ3_M", 27, TensorType::Iq3S),
    (Mix::Iq3S, "IQ3_S", 26, TensorType::Iq3S),
    (Mix::Iq3Xs, "IQ3_XS", 22, TensorType::Iq3S),
    (Mix::Iq3Xxs, "IQ3_XXS", 23, TensorType::Iq3Xxs),
    (Mix::Iq2M, "IQ2_M", 29, TensorType::Iq2S),
    (Mix::Iq2S, "IQ2_S", 28, TensorType::Iq2Xs),
    (Mix::Iq2Xs, "IQ2_XS", 20, TensorType::Iq2Xs),
    (Mix::Iq2Xxs, "IQ2_XXS", 19, TensorType::Iq2Xxs),
    (Mix::Iq1M, "IQ1_M", 31, TensorType::Iq1M),
    (Mix::Iq1S, "IQ1_S", 24, TensorType::Iq1S),
    (Mix::Q5_1, "Q5_1", 9, TensorType::Q5_1),
    (Mix::Q5_0, "Q5_0", 8, TensorType::Q5_0),
    (Mix::Q4_1, "Q4_1", 3, TensorType::Q4_1),
    (Mix::Q4_0, "Q4_0", 2, TensorType::Q4_0),
    (Mix::Mxfp4Moe, "MXFP4_MOE", 38, TensorType::Mxfp4),
    (Mix::Q2_0, "Q2_0", 41, TensorType::Q2_0),
    (Mix::Q1_0, "Q1_0", 40, TensorType::Q1_0),
    (Mix::Tq2_0, "TQ2_0", 37, TensorType::Tq2_0),
    (Mix::Tq1_0, "TQ1_0", 36, TensorType::Tq1_0),
    (Mix::Ptq1_0, "PTQ1_0", 143, TensorType::Ptq1_0),
];

impl Mix {
    /// The mix that is called `name`, in small letters or capitals, or that has it
    /// as its number. `Q3_K`, `Q4_K` and `Q5_K` are the medium ones.
    pub fn from_name(name: &str) -> Option<Mix> {
        let name = match &name.to_ascii_uppercase()[..] {
            medium @ ("Q3_K" | "Q4_K" | "Q5_K") => format!("{medium}_M"),
            name => name.to_string(),
        };
        let number = name.parse::<u32>().ok();
        let mut mixes = MIXES.iter();
        let is_it = |mix: &&(Mix, &str, u32, TensorType)| mix.1 == name || Some(mix.2) == number;
        mixes.find(is_it).map(|mix| mix.0)
    }

    /// Every mix.
    pub fn all() -> impl Iterator<Item = Mix> {
        MIXES.iter().map(|mix| mix.0)
    }

    fn row(self) -> &'static (Mix, &'static str, u32, TensorType) {
        let row = MIXES.iter().find(|mix| mix.0 == self);
        row.expect("every mix is in the table")
    }

    /// What it is called.
    pub fn name(self) -> &'static str {
        self.row().1
    }

    /// Its number in `general.file_type`.
    pub fn id(self) -> u32 {
        self.row().2
    }

    /// The type that most weights get.
    pub fn main_type(self) -> TensorType {
        self.row().3
    }

    /// Bits for each weight in the type that most of them get.
    pub fn bits(self) -> f32 {
        bits(self.main_type())
    }
}

/// Bits for each weight.
fn bits(ty: TensorType) -> f32 {
    (8 * ty.block_bytes()) as f32 / ty.block_len() as f32
}

/// Whether a type has levels and scales in place of floats.
fn has_blocks(ty: TensorType) -> bool {
    use TensorType::*;
    !matches!(ty, F32 | F16 | BF16 | F8E4M3)
}

/// What a tensor is for, as far as that matters here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// Scores the tokens at the end.
    Output,
    /// The table of tokens at the beginning.
    Tokens,
    Queries,
    Keys,
    /// Values, or a matrix that they share with queries and keys.
    Values,
    AttentionOutput,
    AttentionGate,
    Up,
    Gate,
    Down,
    Latent,
    Other,
}

impl Part {
    fn of(name: &str) -> Part {
        let has = |part: &str| name.contains(part);
        match name {
            "output.weight" => return Part::Output,
            "token_embd.weight" | "per_layer_token_embd.weight" => return Part::Tokens,
            _ => {}
        }
        // The first one that fits counts.
        let parts = [
            ("attn_qkv.weight", Part::Values),
            ("attn_qkv_gate.weight", Part::Values),
            ("attn_kv_b.weight", Part::Values),
            ("attn_v.weight", Part::Values),
            ("attn_k.weight", Part::Keys),
            ("attn_q.weight", Part::Queries),
            ("attn_output.weight", Part::AttentionOutput),
            ("ffn_up", Part::Up),
            ("ffn_gate", Part::Gate),
            ("ffn_latent", Part::Latent),
            ("attn_gate.weight", Part::AttentionGate),
            ("ffn_down", Part::Down),
        ];
        let fits = parts.iter().find(|(part, _)| has(part));
        fits.map_or(Part::Other, |(_, part)| *part)
    }
}

/// Names of tensors, or parts of them, that keep the type they have. They are
/// small, or they are no matrices that something is multiplied with.
const KEPT: [&str; 38] = [
    "_norm.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_tid2eid.weight",
    "engram_gate.weight",
    "altup",
    "laurel",
    "per_layer_model_proj",
    "ssm_conv1d",
    "shortconv.conv.weight",
    "conv2d_spatial.weight",
    "conv_dw",
    "indexer.k_proj.weight",
    "indexer.q_proj.weight",
    "time_mix_first.weight",
    "time_mix_w0.weight",
    "time_mix_w1.weight",
    "time_mix_w2.weight",
    "time_mix_v0.weight",
    "time_mix_v1.weight",
    "time_mix_v2.weight",
    "time_mix_a0.weight",
    "time_mix_a1.weight",
    "time_mix_a2.weight",
    "time_mix_g1.weight",
    "time_mix_g2.weight",
    "time_mix_decay_w1.weight",
    "time_mix_decay_w2.weight",
    "time_mix_lerp_fused.weight",
    "attn_rel_b.weight",
    // Encoders of images and sounds.
    ".position_embd",
    "sam.pos_embd",
    "sam.neck.",
    "sam.net_",
    ".rel_pos",
    ".patch_embd",
    ".patch_merger",
    "a.rvq.codebook",
    "mm.a.code_embd",
];

/// The same for single architectures.
fn kept_by(architecture: &str) -> &'static [&'static str] {
    match architecture {
        "hy_v4_flash" => &[
            "engram_kv_b.weight",
            "engram_hc_scale.weight",
            "indexer_compressor_ape.weight",
        ],
        "limite" => &["attn_gate.weight", "attn_ve_gate.weight", "mudd_"],
        "inkling2" | "inkling2_loop" => &[
            "_conv.weight",
            "_clip.weight",
            "_res_query.weight",
            "attn_rel_bias.weight",
            ".loop_",
        ],
        "quark" => &["attn_value_res_"],
        "zaya1" => &["ffn_router_", "cca_conv_grp"],
        "metis16" => &["stream_embd", "attn_pass_lora", "ffn_exp_embd", "hc_"],
        "kimi-k31" => &["indexer.attn_q_b", "indexer.attn_k", "indexer.proj"],
        "glm5-next" => &[
            "hc_",
            "indexer.attn_q_b",
            "indexer.attn_k",
            "indexer.proj",
            "indexer_compressor_gate",
            "indexer_compressor_ape",
            "ssm_f_a.weight",
            "ssm_f_b.weight",
            "ssm_g_a.weight",
            "ssm_g_b.weight",
            "ssm_beta.weight",
            "attn_kv_a_mqa.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
        ],
        "xing4_0" => &["hc_"],
        "raon1" => &[
            "hc_",
            "ssm_f_a.weight",
            "ssm_f_b.weight",
            "ssm_beta.weight",
            "ssm_rda.weight",
        ],
        _ => &[],
    }
}

/// The same for names that begin so.
fn kept_from_start(architecture: &str) -> &'static [&'static str] {
    match architecture {
        "metis16" => &["a.conv1d.", "a.gen.wav.quant.", "depth_mem_", "cont_"],
        "vllm-decision2" => &["a.conv1d.", "a.gen.wav.quant.", "decision."],
        _ => &["a.conv1d.", "a.gen.wav.quant."],
    }
}

/// Whether `tensor` gets another type at all.
fn may_change(architecture: &str, name: &str, tensor: &TensorInfo) -> bool {
    let has = |part: &&str| name.contains(*part);
    // Dimensions of one at the end are none.
    tensor.dims.len() >= 2
        && name.ends_with("weight")
        && !matches!(name, "position_embd.weight" | "token_types.weight")
        && !KEPT.iter().any(&has)
        && !kept_by(architecture).iter().any(has)
        && !kept_from_start(architecture)
            .iter()
            .any(|start| name.starts_with(start))
}

/// `ty`, or the type that takes its place where a row of `cols` weights is not a
/// number of whole blocks.
fn fitting(ty: TensorType, cols: usize) -> TensorType {
    use TensorType::*;
    let fits = |ty: TensorType| cols % ty.block_len() == 0;
    if fits(ty) {
        return ty;
    }
    let smaller = match ty {
        Iq1S | Iq1M | Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq3S | Iq4Xs => Iq4Nl,
        Q4K => Q5_0,
        Q5K => Q5_1,
        Q6K => Q8_0,
        // llama.cpp has none for Q1_0 and NVFP4, and fails.
        _ => Q4_0,
    };
    if ty.block_len() > 32 && fits(smaller) {
        return smaller;
    }
    F16
}

/// Whether layer `at` of `count` is one of those at both ends, or every third one
/// between them. These get more bits in some mixes.
fn gets_more(at: usize, count: usize) -> bool {
    at < count / 8 || at >= 7 * count / 8 || (at - count / 8) % 3 == 2
}

/// Whether this is a table that rows are looked up in, by tokens.
pub(super) fn is_token_table(name: &str) -> bool {
    Part::of(name) == Part::Tokens
}

/// Whether most weights would come out as nonsense without an importance matrix.
pub(super) fn needs_importance(name: &str, ty: TensorType, mix: Mix) -> bool {
    use TensorType::*;
    let is_table = matches!(Part::of(name), Part::Output | Part::Tokens);
    let is_coarse = matches!(ty, Iq3Xxs | Iq2Xxs | Iq2Xs | Iq2S | Iq1M | Iq1S);
    // Q2_K is made for a mix that gives the most important ones more. This has none.
    !is_table && (is_coarse || ty == Q2K && mix == Mix::Q2KS)
}

/// Chooses the types of one model, a tensor after the other. The order of them
/// counts, since the layers are counted as they come.
pub(super) struct Chooser<'a> {
    options: &'a Options,
    architecture: &'a str,
    blocks: usize,
    experts: usize,
    /// Heads of queries for each one of keys and values.
    shared_by: usize,
    /// One of the models with 80 layers, of which several heads share values. A few
    /// more bits for those cost next to nothing.
    is_large: bool,
    /// The table of tokens also scores them at the end.
    is_tied: bool,
    /// How many tensors with values there are.
    values: usize,
    /// How many of a kind there were so far.
    seen_values: usize,
    seen_down: usize,
    seen_gate: usize,
    seen_up: usize,
    /// Layers from this one on use the keys and values of earlier ones, and never
    /// touch their own.
    unused_from: Option<usize>,
}

impl<'a> Chooser<'a> {
    /// One for the tensors `names` of `file`.
    pub fn new<'n>(
        file: &'a Gguf,
        options: &'a Options,
        names: impl Iterator<Item = &'n str> + Clone,
    ) -> Chooser<'a> {
        let architecture = file.get_str("general.architecture").unwrap_or("");
        // The rules ask nothing of the encoders of images and sounds.
        let has_layers = architecture != "clip";
        let get = |key: &str| {
            let key = format!("{architecture}.{key}");
            // One number for all layers, or one for each.
            let value = file.get_usize(&key).or_else(|| {
                let values = file.get_array(&key)?;
                Some(values.unsigned(0)? as usize)
            });
            value.filter(|_| has_layers)
        };
        let blocks = get("block_count").unwrap_or(0);
        let heads = get("attention.head_count").unwrap_or(0);
        let key_heads = get("attention.head_count_kv").unwrap_or(heads);
        let is_large = match architecture {
            "llama" => blocks == 80 && heads != key_heads,
            "deci" | "apertus" | "qwen2" | "olmo" => blocks == 80,
            "jais2" => blocks == 68,
            _ => false,
        };
        let shared = get("attention.shared_kv_layers").unwrap_or(0);
        Chooser {
            options,
            architecture,
            blocks,
            experts: get("expert_count").unwrap_or(0),
            shared_by: heads.checked_div(key_heads).unwrap_or(0),
            is_large,
            is_tied: !names.clone().any(|name| name == "output.weight"),
            values: names.filter(|name| Part::of(name) == Part::Values).count(),
            seen_values: 0,
            seen_down: 0,
            seen_gate: 0,
            seen_up: 0,
            unused_from: (shared > 0 && shared <= blocks).then(|| blocks - shared),
        }
    }

    /// The type that the next tensor gets, which is called `name` in the new file.
    /// `None` for one that stays as it is.
    pub fn choose(&mut self, tensor: &TensorInfo, name: &str) -> Option<TensorType> {
        let options = self.options;
        let keeps_output = options.keep_output && name == "output.weight";
        if options.copy || keeps_output || !may_change(self.architecture, name, tensor) {
            return None;
        }
        let main = options.mix.main_type();
        let named = options.type_for(name);
        let chosen = match (Part::of(name), options.tokens, options.output) {
            // The table that has a row for each layer and token is large, so it can
            // be named by itself.
            (Part::Tokens, Some(tokens), _)
                if named.is_none() || name != "per_layer_token_embd.weight" =>
            {
                tokens
            }
            (Part::Output, _, Some(output)) => output,
            _ if !has_blocks(main) => main,
            (part, ..) => {
                let chosen = match named {
                    Some(named) => named,
                    None if options.pure => main,
                    None if self.is_worth_its_size(name) => return None,
                    None => self.of_mix(tensor, name, part),
                };
                fitting(chosen, tensor.cols())
            }
        };
        Some(match self.is_unused(&tensor.name) {
            true => fitting(TensorType::Q4_0, tensor.cols()),
            false => chosen,
        })
    }

    /// Whether Raon would lose much for little if this tensor got 6 or 8 bits.
    fn is_worth_its_size(&self, name: &str) -> bool {
        let parts = ["attn_kv_a_mqa.weight", "attn_k_b.weight", "attn_v_b.weight"];
        self.architecture == "raon1"
            && matches!(self.options.mix, Mix::Q6K | Mix::Q8_0)
            && parts.iter().any(|part| name.contains(part))
    }

    /// Whether a tensor has keys or values of a layer that takes those of an
    /// earlier one.
    pub fn is_unused(&self, name: &str) -> bool {
        let number = || -> Option<usize> {
            let (number, rest) = name.strip_prefix("blk.")?.split_once('.')?;
            let is_one = matches!(rest, "attn_k.weight" | "attn_v.weight");
            number.parse().ok().filter(|_| is_one)
        };
        match (self.unused_from, number()) {
            (Some(from), Some(number)) => number >= from,
            _ => false,
        }
    }

    /// The layer that a tensor belongs to. Those of a model with experts are
    /// not in every layer, so they are not counted.
    fn layer(&self, seen: usize, name: &str) -> usize {
        let number = || {
            let rest = name.strip_prefix("dec.").unwrap_or(name);
            let (number, _) = rest.strip_prefix("blk.")?.split_once('.')?;
            number.parse().ok()
        };
        match self.experts > 1 {
            true => number().unwrap_or(seen),
            false => seen,
        }
    }

    /// What the mix gives to a tensor.
    fn of_mix(&mut self, tensor: &TensorInfo, name: &str, part: Part) -> TensorType {
        use TensorType::*;
        let mix = self.options.mix;
        let has = |parts: &[&str]| parts.iter().any(|part| name.contains(part));
        let main = match (self.architecture, part, mix.main_type()) {
            ("glm5-next", ..) if has(&["attn_q_a", "attn_q_b", "nextn.eh_proj"]) => return Q8_0,
            // These are small.
            ("muse-spark", Part::Latent | Part::AttentionGate, ty) if bits(ty) < bits(Q8_0) => Q8_0,
            (.., ty) => ty,
        };
        let is_coarse = matches!(
            mix,
            Mix::Iq2Xxs | Mix::Iq2Xs | Mix::Iq2S | Mix::Iq2M | Mix::Iq1S | Mix::Iq1M
        );
        let chosen = match part {
            // A table that is both is as important as the one at the end.
            Part::Tokens if self.is_tied && self.options.output.is_some() => {
                self.options.output.unwrap_or(main)
            }
            Part::Output => self.for_output(main, tensor.cols()),
            Part::Tokens if self.is_tied => self.for_output(main, tensor.cols()),
            _ if mix == Mix::Mxfp4Moe && has(&["_exps.", "_chexps."]) => Mxfp4,
            _ if mix == Mix::Mxfp4Moe => Q8_0,
            Part::Tokens => match mix {
                Mix::Iq2Xxs | Mix::Iq2Xs | Mix::Iq1S | Mix::Iq1M => Q2K,
                Mix::Iq2S | Mix::Iq2M | Mix::Iq3Xxs => Iq3S,
                Mix::Tq1_0 | Mix::Tq2_0 | Mix::Q2_0 | Mix::Ptq1_0 => Q4K,
                _ => main,
            },
            _ if is_coarse => self.of_coarse(main, part),
            Part::Values => self.for_values(main),
            Part::Keys if self.experts == 8 => Q8_0,
            Part::Keys | Part::Queries => match mix {
                Mix::Iq3Xs => Iq3Xxs,
                Mix::Iq3Xxs => Iq2S,
                _ => main,
            },
            Part::Down => {
                let layer = self.layer(self.seen_down, name);
                self.seen_down += 1;
                self.for_down(main, layer)
            }
            Part::Gate => {
                let layer = self.layer(self.seen_gate, name);
                self.seen_gate += 1;
                self.for_gate_or_up(main, layer)
            }
            Part::Up => {
                let layer = self.layer(self.seen_up, name);
                self.seen_up += 1;
                self.for_gate_or_up(main, layer)
            }
            Part::AttentionOutput => self.for_attention_output(main),
            Part::AttentionGate | Part::Latent | Part::Other => main,
        };
        match self.least(name, part) {
            Some(least) if has_blocks(chosen) && bits(chosen) < bits(least) => least,
            _ => chosen,
        }
    }

    /// For the matrix that scores the tokens at the end.
    fn for_output(&self, main: TensorType, cols: usize) -> TensorType {
        use TensorType::*;
        match self.options.mix {
            Mix::Mxfp4Moe => Q8_0,
            _ if self.architecture == "falcon" || cols % main.block_len() != 0 => Q8_0,
            Mix::Iq2Xxs
            | Mix::Iq2Xs
            | Mix::Iq3Xxs
            | Mix::Iq1S
            | Mix::Iq2S
            | Mix::Iq2M
            | Mix::Iq1M => Q5K,
            Mix::Q8_0 => Q8_0,
            _ => Q6K,
        }
    }

    /// For the layers of the mixes with the fewest bits.
    fn of_coarse(&mut self, main: TensorType, part: Part) -> TensorType {
        use TensorType::*;
        let mix = self.options.mix;
        let is_larger = matches!(mix, Mix::Iq2S | Mix::Iq2M);
        let better = if is_larger { Iq3S } else { Q2K };
        match part {
            Part::Values => {
                self.seen_values += 1;
                match self.shared_by >= 4 || self.experts >= 4 {
                    true => Q4K,
                    false => better,
                }
            }
            Part::Keys if self.experts == 8 => Q4K,
            Part::Down => {
                let is_first = self.seen_down < self.blocks / 8;
                self.seen_down += 1;
                if is_first { better } else { main }
            }
            Part::AttentionOutput if self.experts == 8 => Q5K,
            Part::AttentionOutput if is_larger => Iq3S,
            Part::AttentionOutput if matches!(mix, Mix::Iq1S | Mix::Iq1M) => Iq2Xxs,
            _ => main,
        }
    }

    /// For the values of attention. They matter most, and there are few of them
    /// where heads share them.
    fn for_values(&mut self, main: TensorType) -> TensorType {
        use TensorType::*;
        let seen = self.seen_values;
        self.seen_values += 1;
        let are_shared = self.shared_by >= 4;
        let chosen = match self.options.mix {
            Mix::Q2K if are_shared => Q4K,
            Mix::Q2K => Q3K,
            Mix::Q2KS | Mix::Iq3Xxs | Mix::Iq3Xs | Mix::Iq3S if are_shared => Q4K,
            Mix::Iq3Xxs if self.options.importance.is_none() => Iq3S,
            Mix::Iq3M => Q4K,
            Mix::Q3KM if seen < 2 => Q5K,
            Mix::Q3KM => Q4K,
            Mix::Q3KL => Q5K,
            Mix::Iq4Nl | Mix::Iq4Xs if are_shared => Q5K,
            Mix::Q4KM | Mix::Q5KM if gets_more(seen, self.values) => Q6K,
            Mix::Q4KS if seen < 4 => Q5K,
            _ => main,
        };
        match chosen {
            _ if self.experts == 8 => Q8_0,
            Q3K | Q4K if self.is_large => Q5K,
            _ => chosen,
        }
    }

    /// For the matrix that leads out of a feed-forward network.
    fn for_down(&self, main: TensorType, layer: usize) -> TensorType {
        use TensorType::*;
        let is_falcon = self.architecture == "falcon";
        let is_first = layer < self.blocks / 8;
        let has_importance = self.options.importance.is_some();
        let gets_more = gets_more(layer, self.blocks);
        match self.options.mix {
            Mix::Q2K => Q3K,
            Mix::Q2KS if is_first => Q4K,
            Mix::Iq3Xxs if !has_importance => {
                if is_first {
                    Q4K
                } else {
                    Q3K
                }
            }
            Mix::Q3KM if layer < self.blocks / 16 => Q5K,
            Mix::Q3KM if !is_falcon || gets_more => Q4K,
            Mix::Iq3M if is_first || self.experts == 8 && gets_more => Q4K,
            Mix::Q3KL if is_falcon => Q4K,
            Mix::Q3KL => Q5K,
            Mix::Q4KM if is_falcon && layer >= self.blocks / 16 => {
                if gets_more {
                    Q5K
                } else {
                    Q4K
                }
            }
            Mix::Q4KM if is_falcon || gets_more => Q6K,
            Mix::Iq4Nl | Mix::Iq4Xs if is_first && !has_importance => Q5K,
            Mix::Q5KM if gets_more => Q6K,
            Mix::Q4KS if is_first && !is_falcon => Q5K,
            // The first layers do not bear one scale for a group with these.
            Mix::Q4_0 if is_first && has_importance => Q4_1,
            Mix::Q5_0 if is_first && has_importance => Q5_1,
            _ => main,
        }
    }

    /// For the two matrices that lead into a feed-forward network.
    fn for_gate_or_up(&self, main: TensorType, layer: usize) -> TensorType {
        let is_between = layer >= self.blocks / 8 && layer < 7 * self.blocks / 8;
        match self.options.mix {
            Mix::Iq3Xs if is_between => TensorType::Iq3Xxs,
            _ => main,
        }
    }

    /// For the matrix that leads out of attention.
    fn for_attention_output(&self, main: TensorType) -> TensorType {
        use TensorType::*;
        let mix = self.options.mix;
        match (mix, main) {
            (Mix::Q3KL, _) if self.architecture == "falcon" => Q4K,
            _ if self.architecture == "falcon" => main,
            (Mix::Q3KL | Mix::Q2KS, _) if self.experts == 8 => main,
            (_, Q2K | Q3K | Q4K | Iq3Xxs | Iq3S | Iq4Nl | Iq4Xs) if self.experts == 8 => Q5K,
            _ if self.experts == 8 => main,
            (Mix::Q2K, _) => Q3K,
            (Mix::Iq3Xxs, _) => Iq3S,
            (Mix::Q3KM | Mix::Iq3M, _) => Q4K,
            (Mix::Q3KL, _) => Q5K,
            _ => main,
        }
    }

    /// What a tensor of Raon gets at least. The projections of its attention, and
    /// the expert that all tokens share, lose the most with few bits.
    fn least(&self, name: &str, part: Part) -> Option<TensorType> {
        use TensorType::*;
        if self.architecture != "raon1" {
            return None;
        }
        let main = self.options.mix.main_type();
        let is_medium = matches!(main, Q4K | Q5K);
        let is_low = matches!(
            main,
            Q2K | Q3K | Iq1S | Iq1M | Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq3S | Iq4Nl | Iq4Xs
        );
        let has = |parts: &[&str]| parts.iter().any(|part| name.contains(part));
        let is_projection = has(&[
            "attn_q_a.weight",
            "attn_q_b.weight",
            "attn_k_b.weight",
            "attn_kv_a_mqa.weight",
            "attn_v_b.weight",
            "_shexp.weight",
        ]);
        let is_attention = has(&["attn_q.weight", "attn_k.weight", "attn_v.weight"]);
        match part {
            Part::AttentionOutput | Part::AttentionGate if is_medium => Some(Q8_0),
            Part::AttentionOutput | Part::AttentionGate => is_low.then_some(Q6K),
            _ if is_projection => (is_medium || is_low).then_some(Q6K),
            _ if is_attention || has(&["ssm_g.weight"]) => is_medium.then_some(Q6K),
            _ => None,
        }
    }
}
