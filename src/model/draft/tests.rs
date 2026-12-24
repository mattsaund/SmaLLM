//! Tests of draft models: their math against plain math, and that answers are
//! the same with them.

use std::time::Duration;

use super::*;
use crate::generate::{Options, Overflow, Stats, run_tokens_with};
use crate::kernels::{self, Rows};
use crate::model::media::{Layout, Media, Prompt};
use crate::model::plain::{
    Plain, Small, VOCAB, add, attend, damaged_for, dot, gelu, product, relative_error, softmax,
};
use crate::model::{CacheType, SessionConfig};
use crate::sampler::{SamplerConfig, argmax};
use crate::testing::gelu_exact;

/// Widths of the small models. Their query heads have key heads of their own.
const D: usize = 32;
const OWN: usize = 24;
const HEADS: usize = 2;
const HEAD: usize = 8;
const FF: usize = 40;
const LAYERS: usize = 4;
const EPS: f64 = 1e-5;
const MASK: u32 = 4;
/// What DFlash 2's convolutions reach over, how many numbers share a weight,
/// and the tokens that it weighs.
const REACH: usize = 2;
const GROUP: usize = 4;
const CHOICES: usize = 5;
/// The numbers that DFlash 2 and DSpark know of each token.
const RANK: usize = 6;
/// The tokens of a place that LiLiCorr reads, the width of its rows, that of
/// each of its two heads, and the numbers that it compares tokens by.
const READ: usize = 3;
const WIDTH: usize = 12;
const PART: usize = 6;
const FACTORS: usize = 7;

/// The kinds of draft models.
const KINDS: [&str; 8] = [
    "eagle",
    "eagle-shared",
    "dflash",
    "dflash-own",
    "dflash2",
    "dspark",
    "lilicorr",
    "assistant",
];

/// The block for multi-token prediction in the target's own file, with a norm
/// and scores of its own or the target's.
const PREDICTORS: [&str; 2] = ["predictor", "predictor-own"];

/// All of them.
fn kinds() -> impl Iterator<Item = &'static str> {
    KINDS.into_iter().chain(PREDICTORS)
}

fn start(arch: &'static str, d: usize, layers: usize, seed: u64) -> Small {
    start_of(arch, d, layers, seed, TensorType::F32)
}

fn start_of(arch: &'static str, d: usize, layers: usize, seed: u64, ty: TensorType) -> Small {
    let mut file = Small::new(arch, ty, seed);
    for (key, value) in [
        ("context_length", 512),
        ("embedding_length", d),
        ("block_count", layers),
        ("attention.head_count", HEADS),
        ("attention.key_length", HEAD),
        ("feed_forward_length", FF),
    ] {
        file.set(key, value);
    }
    file.set_f32("attention.layer_norm_rms_epsilon", EPS as f32);
    file
}

/// Writes a block whose attention reads rows of `read`.
fn block(file: &mut Small, index: usize, d: usize, read: usize, parts: &[&str]) {
    let inner = HEADS * HEAD;
    for (part, rows, cols) in [
        ("attn_q", inner, read),
        ("attn_k", inner, read),
        ("attn_v", inner, read),
        ("attn_output", d, inner),
        ("ffn_gate", FF, d),
        ("ffn_up", FF, d),
        ("ffn_down", d, FF),
    ] {
        if parts.contains(&part) || !part.starts_with("attn_") || part == "attn_output" {
            file.linear(&format!("blk.{index}.{part}"), rows, cols, false);
        }
    }
    for (norm, len) in [
        ("attn_norm", d),
        ("ffn_norm", d),
        ("attn_q_norm", HEAD),
        ("attn_k_norm", HEAD),
        ("post_attention_norm", d),
        ("post_ffw_norm", d),
    ] {
        if parts.contains(&norm) || norm == "attn_norm" || norm == "ffn_norm" {
            file.norm(&format!("blk.{index}.{norm}"), len, false);
        }
    }
}

const QKV: [&str; 3] = ["attn_q", "attn_k", "attn_v"];
const NORMED: [&str; 5] = ["attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm"];

/// The model that a kind of draft model guesses for. `sure` is a token that
/// it always goes on with.
fn target(kind: &str, sure: Option<usize>) -> Arc<Model> {
    target_of(kind, sure, TensorType::F32)
}

fn target_of(kind: &str, sure: Option<usize>, ty: TensorType) -> Arc<Model> {
    Arc::new(Model::from_bytes(target_file(kind, sure, ty)).unwrap())
}

fn target_file(kind: &str, sure: Option<usize>, ty: TensorType) -> Vec<u8> {
    model_file(kind, sure, ty, 0)
}

/// The bytes of a list of tokens, which an output matrix has rows for.
fn list(tokens: Range<i64>) -> Vec<u8> {
    tokens.flat_map(i64::to_le_bytes).collect()
}

/// The file of a kind's target, with its blocks from `first` on.
fn model_file(kind: &str, sure: Option<usize>, ty: TensorType, first: usize) -> Vec<u8> {
    let gemma = kind == "assistant";
    let predicts = kind.starts_with("predictor");
    let (arch, layers) = match gemma {
        true => ("gemma4", LAYERS),
        false if predicts => ("qwen35", LAYERS + 1),
        false => ("llama", LAYERS),
    };
    let mut file = start_of(arch, D, layers, 11, ty);
    if gemma {
        file.set("attention.key_length_swa", HEAD);
        file.set("attention.sliding_window", 6);
        file.set("embedding_length_per_layer_input", 0);
        let windows = [true, false, true, false];
        let pattern = "gemma4.attention.sliding_window_pattern";
        file.builder.bools(pattern, &windows);
    }
    let ends = |file: &mut Small| {
        file.scaled("token_embd.weight", VOCAB, D, 1.0);
        file.norm("output_norm", D, false);
        match kind {
            "predictor-listed" => {
                file.builder.tensor("d2t", &[30], 27, list(3..33));
                file.scaled("output.weight", 30, D, 2.0);
            }
            _ => file.scaled("output.weight", VOCAB, D, 2.0),
        }
    };
    // Some files have the model's own ends after its blocks.
    let last = kind == "predictor-own";
    if !last {
        ends(&mut file);
    }
    if let Some(token) = sure {
        let mut bias = [0.0; VOCAB];
        bias[token] = 1000.0;
        let dims = [VOCAB as u64];
        file.builder.tensor_f32("output.bias", &dims, &bias);
    }
    if predicts {
        qwen(&mut file, kind == "predictor-own", first);
        if last {
            ends(&mut file);
        }
        return file.build();
    }
    for index in 0..LAYERS {
        let mut parts = QKV.to_vec();
        if gemma {
            parts = NORMED.to_vec();
            parts.extend(["post_attention_norm", "post_ffw_norm"]);
        }
        block(&mut file, index, D, D, &parts);
    }
    file.build()
}

/// The blocks of Qwen3.5: delta nets and attention by turns, and the one for
/// multi-token prediction, which may have ends of its `own`. The file has
/// those from `first` on.
fn qwen(file: &mut Small, own: bool, first: usize) {
    let (heads, width, inner) = (4, D / 2, HEADS * HEAD);
    for (key, value) in [
        ("nextn_predict_layers", 1),
        ("full_attention_interval", 2),
        ("ssm.conv_kernel", 3),
        ("ssm.inner_size", heads * width),
        ("ssm.state_size", width),
        ("ssm.time_step_rank", heads),
        ("ssm.group_count", heads / 2),
    ] {
        file.set(key, value);
    }
    let sections = "qwen35.rope.dimension_sections";
    file.builder.i32s(sections, &[2, 1, 1, 0]);
    for index in first..=LAYERS {
        let name = |part: &str| format!("blk.{index}.{part}");
        let delta = index < LAYERS && index % 2 == 0;
        let (value, channels) = (heads * width, 2 * heads * width);
        let parts: &[(&str, usize, usize)] = match delta {
            true => &[
                ("attn_qkv", channels, D),
                ("attn_gate", value, D),
                ("ssm_out", D, value),
                ("ssm_beta", heads, D),
                ("ssm_alpha", heads, D),
            ],
            // Each query comes with a gate.
            false => &[
                ("attn_q", 2 * inner, D),
                ("attn_k", inner, D),
                ("attn_v", inner, D),
                ("attn_output", D, inner),
            ],
        };
        let feed = [("ffn_gate", FF, D), ("ffn_up", FF, D), ("ffn_down", D, FF)];
        for &(part, rows, cols) in parts.iter().chain(&feed) {
            file.linear(&name(part), rows, cols, false);
        }
        let norms: &[(&str, usize)] = match delta {
            true => &[("ssm_norm", width)],
            false => &[("attn_q_norm", HEAD), ("attn_k_norm", HEAD)],
        };
        for &(norm, len) in norms
            .iter()
            .chain(&[("attn_norm", D), ("post_attention_norm", D)])
        {
            file.norm(&name(norm), len, false);
        }
        if delta {
            let kernel = vec![0.4; 3 * channels];
            let dims = [3, channels as u64];
            (file.builder).tensor_f32(&name("ssm_conv1d.weight"), &dims, &kernel);
            file.vector(&name("ssm_dt.bias"), heads, -1.0);
            file.vector(&name("ssm_a"), heads, -1.2);
        }
    }
    let name = |part: &str| format!("blk.{LAYERS}.nextn.{part}");
    file.linear(&name("eh_proj"), D, 2 * D, false);
    file.norm(&name("enorm"), D, false);
    file.norm(&name("hnorm"), D, false);
    if own {
        file.norm(&name("shared_head_norm"), D, false);
        file.linear(&name("shared_head_head"), VOCAB, D, false);
        file.linear(&name("embed_tokens"), VOCAB, D, false);
    }
}

/// The bytes of a draft model's file. None for one that is in the target's.
fn draft_file(kind: &str) -> Vec<u8> {
    match kind {
        "predictor" | "predictor-own" => Vec::new(),
        "eagle" | "eagle-shared" => eagle(kind == "eagle"),
        "assistant" => assistant(),
        _ => dflash(kind),
    }
}

/// EAGLE-3, with embeddings and scores of its own or the target's.
fn eagle(own: bool) -> Vec<u8> {
    let d = if own { OWN } else { D };
    let mut file = start("eagle3", d, 1, 5);
    file.set("target_hidden_size", D);
    let (layers, told) = match own {
        true => ([1, 2, 3], false),
        false => ([4, 0, 3], true),
    };
    file.builder.i32s("eagle3.target_layers", &layers);
    file.builder.bool("eagle3.norm_before_fc", told);
    file.builder.bool("eagle3.norm_before_residual", told);
    file.linear("fc", d, 3 * D, false);
    file.norm("output_norm", d, false);
    file.norm("blk.0.attn_norm_2", d, false);
    if own {
        // It scores some of the tokens, and is sure of what it says.
        file.builder.tensor("d2t", &[30], 27, list(3..33));
        file.scaled("token_embd.weight", VOCAB, d, 1.0);
        file.scaled("output.weight", 30, d, 6.0);
    } else {
        file.norm("enc.output_norm", 3 * D, false);
    }
    block(&mut file, 0, d, 2 * d, &QKV);
    file.build()
}

/// DFlash, with a window, or embeddings and scores of its own, or as one of
/// the kinds made from it.
fn dflash(kind: &str) -> Vec<u8> {
    let mut file = start("dflash", D, 2, 6);
    file.set("block_size", 5);
    file.builder.i32s("dflash.target_layers", &[1, 3]);
    file.builder.u32("tokenizer.ggml.mask_token_id", MASK);
    file.linear("fc", D, 2 * D, false);
    file.norm("enc.output_norm", D, false);
    file.norm("output_norm", D, false);
    if kind == "dflash-own" {
        file.scaled("token_embd.weight", VOCAB, D, 1.0);
        file.scaled("output.weight", VOCAB, D, 6.0);
        file.norm("token_embd_norm", D, false);
        file.builder.string("dflash.hidden_activation", "gelu");
    } else {
        file.set("attention.sliding_window", 5);
        let pattern = "dflash.attention.sliding_window_pattern";
        file.builder.bools(pattern, &[true, false]);
    }
    for index in 0..2 {
        // Queries and keys may go without norms.
        let parts = if kind == "dflash-own" {
            &QKV[..]
        } else {
            &NORMED[..]
        };
        block(&mut file, index, D, D, parts);
    }
    if kind == "dspark" {
        file.scaled("markov_w1.weight", VOCAB, RANK, 1.0);
        file.linear("markov_w2", VOCAB, RANK, true);
        file.linear("conf_proj", 1, D + RANK, false);
        // It is sure of what it says.
        file.vector("conf_proj.bias", 1, 3.0);
    }
    if kind == "dflash2" || kind == "lilicorr" {
        file.set("conv_kernel_size", REACH);
        file.set("conv_group_size", GROUP);
        for index in 0..2 {
            for half in ["attn_conv", "ffn_conv"] {
                let name = format!("blk.{index}.{half}");
                file.vector(&format!("{name}_base"), 2 * REACH * D, 0.4);
                file.linear(&format!("{name}_proj"), 2 * REACH * D / GROUP, D, false);
            }
        }
    }
    if kind == "dflash2" {
        file.set("selector_rank", RANK);
        file.set("selector_top_k", CHOICES);
        file.set_f32("logit_scale", 0.5);
        file.set_f32("final_logit_softcapping", 30.0);
        file.norm("fc_norm", 2 * D, false);
        file.linear("selector_hidden", RANK, D, false);
        file.scaled("selector_predecessor.weight", VOCAB, RANK, 1.0);
        file.scaled("selector_successor.weight", VOCAB, RANK, 1.0);
    }
    if kind == "lilicorr" {
        lattice(&mut file, 4);
    }
    file.build()
}

/// LiLiCorr's transformer over the best tokens of `places` places, whose two
/// layers follow the two blocks of the model.
fn lattice(file: &mut Small, places: usize) {
    let (layers, network, nodes) = (2, 20, places * READ);
    for (key, value) in [
        ("hidden_size", WIDTH),
        ("candidate_topk", READ),
        ("num_heads", WIDTH / PART),
        ("num_layers", layers),
        ("factor_dim", FACTORS),
        ("mlp_hidden_size", network),
    ] {
        file.builder.u32(&format!("lilicorr.{key}"), value as u32);
    }
    file.builder.f32("lilicorr.vector_eps", 1e-6);
    file.builder.f32("lilicorr.logit_scale", 5.0);
    for (name, rows, cols) in [
        ("token_proj", WIDTH, D),
        ("pass_hidden_proj", WIDTH, D),
        ("context_proj", WIDTH, D),
        ("layers.0.attn.in_proj", 3 * WIDTH, WIDTH),
        ("layers.1.attn.in_proj", 3 * WIDTH, WIDTH),
        ("factor_input_proj", WIDTH, 3 * WIDTH),
        ("in_head", FACTORS, WIDTH),
        ("out_head", FACTORS, WIDTH),
        ("anchor_out_head", FACTORS, WIDTH),
    ] {
        file.linear(&format!("lilicorr.{name}"), rows, cols, true);
    }
    file.scaled("lilicorr.slot_embedding.weight", places, WIDTH, 0.5);
    file.scaled("lilicorr.rank_embedding.weight", READ, WIDTH, 0.5);
    let pairs = WIDTH / PART * nodes * nodes;
    file.vector("lilicorr.attention_bias.bias", pairs, 0.0);
    file.norm("lilicorr.output_norm", WIDTH, false);
    file.norm("lilicorr.anchor_norm", WIDTH, false);
    for index in 0..layers {
        let name = |part: &str| format!("blk.{}.{part}", 2 + index);
        file.norm(&name("attn_norm"), WIDTH, false);
        file.linear(&name("attn_output"), WIDTH, WIDTH, true);
        file.norm(&name("ffn_norm"), WIDTH, false);
        file.linear(&name("ffn_up"), network, WIDTH, true);
        file.linear(&name("ffn_down"), WIDTH, network, true);
    }
    let name = |part: &str| format!("blk.{}.{part}", 2 + layers);
    file.norm(&name("ffn_norm"), 5, true);
    file.linear(&name("ffn_up"), WIDTH, 5, true);
    file.linear(&name("ffn_down"), WIDTH, WIDTH, true);
}

/// Gemma 4's assistant.
fn assistant() -> Vec<u8> {
    let mut file = start("gemma4-assistant", OWN, 2, 7);
    file.set("embedding_length_out", D);
    file.set("nextn_predict_layers", 2);
    file.set("attention.key_length_swa", HEAD);
    file.set("attention.sliding_window", 6);
    let pattern = "gemma4-assistant.attention.sliding_window_pattern";
    file.builder.bools(pattern, &[true, false]);
    file.scaled("token_embd.weight", VOCAB, OWN, 6.0);
    file.norm("output_norm", OWN, false);
    file.linear("nextn.pre_projection", OWN, 2 * D, false);
    file.linear("nextn.post_projection", D, OWN, false);
    for index in 0..2 {
        let parts = [
            "attn_q",
            "attn_q_norm",
            "post_attention_norm",
            "post_ffw_norm",
        ];
        block(&mut file, index, OWN, OWN, &parts);
    }
    file.build()
}

fn exact() -> SessionConfig {
    SessionConfig {
        n_ctx: 256,
        threads: 1,
        batch: 8,
        kernels: Some(kernels::exact()),
        cache: CacheType::F32,
        ..Default::default()
    }
}

/// A session with a draft model.
fn drafted(target: &Arc<Model>, draft: Vec<u8>, config: &SessionConfig) -> Session {
    let mut session = Session::new(Arc::clone(target), config.clone()).unwrap();
    add_drafter(&mut session, draft, config);
    session
}

fn add_drafter(session: &mut Session, draft: Vec<u8>, config: &SessionConfig) {
    if draft.is_empty() {
        assert!(session.use_predictor().unwrap());
        return;
    }
    let draft = Arc::new(Model::from_bytes(draft).unwrap());
    let drafter = Session::for_drafting(draft, config.clone()).unwrap();
    session.set_drafter(drafter).unwrap();
}

/// The scores of up to `limit` guesses, each the best by the scores before.
fn scores(session: &mut Session, next: u32, limit: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    let (mut guess, mut all) = (Vec::new(), Vec::new());
    session.draft(next, limit, &mut guess, &mut |place| {
        all.push(place.scores.to_vec());
        Next::Token(argmax(place.scores) as usize)
    });
    (guess, all)
}

fn text(len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| 3 + (i * i * 7 + i) % 37).collect()
}

/// A head's vector rotated to its position, in neighbors or in halves.
fn rotate(x: &mut [f64], position: usize, pairs: bool) {
    for head in x.chunks_exact_mut(HEAD) {
        for i in 0..HEAD / 2 {
            let angle = position as f64 * 10000f64.powf(-2.0 * i as f64 / HEAD as f64);
            let (a, b) = match pairs {
                true => (2 * i, 2 * i + 1),
                false => (i, i + HEAD / 2),
            };
            let (x0, x1) = (head[a], head[b]);
            head[a] = x0 * angle.cos() - x1 * angle.sin();
            head[b] = x0 * angle.sin() + x1 * angle.cos();
        }
    }
}

/// Each head of a row, normalized with the gains of a tensor, if it has some.
fn normed(file: &Plain<'_>, name: &str, x: &[f64]) -> Vec<f64> {
    match file.has(&format!("{name}.weight")) {
        true => x
            .chunks(HEAD)
            .flat_map(|head| file.rms_norm(name, head, EPS))
            .collect(),
        false => x.to_vec(),
    }
}

/// Queries, keys or values of a block, from a row that attention reads.
fn project(file: &Plain<'_>, name: &str, x: &[f64], place: Option<(usize, bool)>) -> Vec<f64> {
    let mut out = normed(file, &format!("{name}_norm"), &file.apply(name, x));
    if let Some((position, pairs)) = place {
        rotate(&mut out, position, pairs);
    }
    out
}

/// What a block adds behind its attention.
fn network(file: &Plain<'_>, prefix: &str, x: &[f64], act: fn(f64) -> f64) -> Vec<f64> {
    let h = file.rms_norm(&format!("{prefix}.ffn_norm"), x, EPS);
    feed(file, prefix, &h, act)
}

/// The network of a block, of a normalized row.
fn feed(file: &Plain<'_>, prefix: &str, h: &[f64], act: fn(f64) -> f64) -> Vec<f64> {
    let gate = file.apply(&format!("{prefix}.ffn_gate"), h);
    let up = file.apply(&format!("{prefix}.ffn_up"), h);
    let h: Vec<f64> = gate.iter().zip(&up).map(|(g, u)| act(*g) * u).collect();
    file.apply(&format!("{prefix}.ffn_down"), &h)
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// What a target gives of every token of a text: the inputs of some layers.
fn given(target: &Arc<Model>, layers: &[usize], text: &[u32]) -> Vec<Vec<f64>> {
    let mut session = Session::new(Arc::clone(target), exact()).unwrap();
    let given = Given::new(layers.to_vec(), D, true);
    session.context_mut().given = Some(Box::new(given));
    session.eval(text).unwrap();
    let given = session.context_mut().given.as_ref().unwrap();
    assert_eq!((given.first(), given.len()), (0, text.len()));
    let rows = given.rows(0..text.len()).chunks(layers.len() * D);
    rows.map(|row| row.iter().map(|&v| v as f64).collect())
        .collect()
}

#[test]
fn a_target_gives_what_its_layers_read() {
    let whole = target("eagle", None);
    let text = text(21);
    let all = given(&whole, &[0, 2, 4, 2], &text);
    let file = Plain(whole.gguf());
    // The first layer reads the embeddings, and the output matrix what the
    // last layer put out.
    let mut session = Session::new(Arc::clone(&whole), exact()).unwrap();
    let mut logits = Vec::new();
    session
        .eval_each(&text, |_, row| logits.push(row.to_vec()))
        .unwrap();
    for (index, row) in all.iter().enumerate() {
        let embedded = file.row("token_embd.weight", text[index] as usize);
        assert_eq!(row[..D], embedded[..]);
        let last = file.rms_norm("output_norm", &row[2 * D..3 * D], EPS);
        let expected = file.apply("output", &last);
        assert!(relative_error(&logits[index], &expected) < 1e-5);
        assert_eq!(row[D..2 * D], row[3 * D..]);
    }
    // The third layer reads what a model of the first two puts out.
    let mut short = start("llama", D, 2, 11);
    let bytes = {
        short.scaled("token_embd.weight", VOCAB, D, 1.0);
        short.norm("output_norm", D, false);
        short.scaled("output.weight", VOCAB, D, 2.0);
        (0..2).for_each(|index| block(&mut short, index, D, D, &QKV));
        short.build()
    };
    let short = Arc::new(Model::from_bytes(bytes).unwrap());
    let some = given(&short, &[2], &text);
    for (all, some) in all.iter().zip(&some) {
        assert_eq!(all[D..2 * D], some[..]);
    }
}

#[test]
fn eagle_matches_plain_math() {
    for own in [true, false] {
        let target = target("eagle", None);
        let bytes = eagle(own);
        let draft = Model::from_bytes(bytes.clone()).unwrap();
        let (file, ends) = (Plain(draft.gguf()), Plain(target.gguf()));
        let mine = if own { &file } else { &ends };
        let layers = if own { [1, 2, 3] } else { [4, 0, 3] };
        let text = text(19);
        let next = 9;
        let mut rows: Vec<Vec<f64>> = given(&target, &layers, &text)
            .iter()
            .map(|row| match own {
                true => file.apply("fc", row),
                false => file.apply("fc", &file.rms_norm("enc.output_norm", row, EPS)),
            })
            .collect();
        let mut paired: Vec<u32> = text[1..].to_vec();
        paired.push(next);
        let mut session = drafted(&target, bytes, &exact());
        session.eval(&text[..10]).unwrap();
        session.eval(&text[10..]).unwrap();
        let (guess, got) = scores(&mut session, next, 4);
        assert_eq!(got.len(), 4);
        let d = rows[0].len();
        for (index, got) in got.iter().enumerate() {
            let n = rows.len();
            let gains = rows
                .iter()
                .map(|g| file.rms_norm("blk.0.attn_norm_2", g, EPS));
            let gains: Vec<Vec<f64>> = gains.collect();
            let pairs: Vec<Vec<f64>> = (paired.iter().zip(&gains))
                .map(|(&token, gain)| {
                    let embedded = mine.row("token_embd.weight", token as usize);
                    let mut pair = file.rms_norm("blk.0.attn_norm", &embedded, EPS);
                    pair.extend(gain);
                    pair
                })
                .collect();
            let all = |name: &str, rotated: bool| -> Vec<Vec<f64>> {
                let places = pairs.iter().enumerate();
                let place = |at: usize| rotated.then_some((at, true));
                places
                    .map(|(at, pair)| project(&file, name, pair, place(at)))
                    .collect()
            };
            let (q, k) = (all("blk.0.attn_q", true), all("blk.0.attn_k", true));
            let v = all("blk.0.attn_v", false);
            let scale = 1.0 / (HEAD as f64).sqrt();
            let attended = attend(&q[n - 1..], &k, &v, HEAD, scale, |_, _, _| 0.0);
            let mut x = match own {
                true => rows[n - 1].clone(),
                false => gains[n - 1].clone(),
            };
            add(&mut x, &file.apply("blk.0.attn_output", &attended[0]));
            let more = network(&file, "blk.0", &x, silu);
            add(&mut x, &more);
            let last = file.rms_norm("output_norm", &x, EPS);
            let expected = mine.apply("output", &last);
            assert!(relative_error(got, &expected) < 1e-4, "{own} {index}");
            assert_eq!(x.len(), d);
            // It goes on from what it put out.
            rows.push(x);
            paired.push(guess[index]);
        }
    }
}

/// DFlash 2's convolution around one half of a layer: sums over each of `rows`
/// and the one before it. `read` is what the half was given at first, which
/// makes some of the weights. They are for what goes in (`side` is 0) or for
/// what comes out (1).
fn smeared(
    file: &Plain<'_>,
    name: &str,
    read: &[Vec<f64>],
    side: usize,
    rows: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    if !file.has(&format!("{name}_base")) {
        return rows.to_vec();
    }
    let (learned, groups) = (file.tensor(&format!("{name}_base")), D / GROUP);
    let row = |t: usize| {
        let added = file.apply(&format!("{name}_proj"), &read[t]);
        let sum = |i: usize| {
            let share = |back: usize| {
                let part = back + REACH * side;
                (learned[i + D * part] + added[i / GROUP + groups * part]) * rows[t - back][i]
            };
            (0..REACH.min(t + 1)).map(share).sum()
        };
        (0..D).map(sum).collect()
    };
    (0..rows.len()).map(row).collect()
}

/// What DFlash makes of `next` and the masks behind it, in plain math: their
/// last hidden states, normalized. `ends` has the embeddings that it reads,
/// and `rows` is what it made of the text before.
fn block_by_hand(
    kind: &str,
    file: &Plain<'_>,
    ends: &Plain<'_>,
    rows: &[Vec<f64>],
    next: u32,
) -> Vec<Vec<f64>> {
    let n = rows.len();
    let embedded = |&token: &u32| {
        let row = ends.row("token_embd.weight", token as usize);
        match file.has("token_embd_norm.weight") {
            true => file.rms_norm("token_embd_norm", &row, EPS),
            false => row,
        }
    };
    let act = match kind {
        "dflash-own" => gelu_exact,
        _ => silu,
    };
    let tokens = [next, MASK, MASK, MASK, MASK];
    let mut x: Vec<Vec<f64>> = tokens.iter().map(embedded).collect();
    for layer in 0..2 {
        let name = |part: &str| format!("blk.{layer}.{part}");
        let normed = |norm: &str, x: &[Vec<f64>]| -> Vec<Vec<f64>> {
            let rows = x.iter();
            rows.map(|row| file.rms_norm(&name(norm), row, EPS))
                .collect()
        };
        let read = normed("attn_norm", &x);
        let h = smeared(file, &name("attn_conv"), &read, 0, &read);
        let all = |part: &str, rows: &[Vec<f64>], first: Option<usize>| -> Vec<Vec<f64>> {
            let places = rows.iter().enumerate();
            let place = |at: usize| first.map(|first| (first + at, false));
            places
                .map(|(at, row)| project(file, &name(part), row, place(at)))
                .collect()
        };
        let q = all("attn_q", &h, Some(n));
        let (mut k, mut v) = (all("attn_k", rows, Some(0)), all("attn_v", rows, None));
        k.extend(all("attn_k", &h, Some(n)));
        v.extend(all("attn_v", &h, None));
        // The first layer looks back over a window.
        let window = if kind != "dflash-own" && layer == 0 {
            5
        } else {
            1000
        };
        let hidden = |_: usize, query: usize, key: usize| match n + query >= key + window {
            true => f64::NEG_INFINITY,
            false => 0.0,
        };
        let scale = 1.0 / (HEAD as f64).sqrt();
        let attended = attend(&q, &k, &v, HEAD, scale, hidden);
        let out: Vec<Vec<f64>> = (attended.iter())
            .map(|row| file.apply(&name("attn_output"), row))
            .collect();
        for (x, out) in (x.iter_mut()).zip(smeared(file, &name("attn_conv"), &read, 1, &out)) {
            add(x, &out);
        }
        let read = normed("ffn_norm", &x);
        let out: Vec<Vec<f64>> = (smeared(file, &name("ffn_conv"), &read, 0, &read).iter())
            .map(|row| feed(file, &format!("blk.{layer}"), row, act))
            .collect();
        for (x, out) in (x.iter_mut()).zip(smeared(file, &name("ffn_conv"), &read, 1, &out)) {
            add(x, &out);
        }
    }
    x.iter()
        .map(|row| file.rms_norm("output_norm", row, EPS))
        .collect()
}

/// The best `count` tokens by their scores.
fn best(scores: &[f64], count: usize) -> Vec<usize> {
    let mut best: Vec<usize> = (0..scores.len()).collect();
    best.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    best.truncate(count);
    best
}

/// What LiLiCorr makes of a block, in plain math.
struct Crossed {
    /// What it expects before each of the best tokens of all places, and
    /// after it.
    before: Vec<Vec<f64>>,
    after: Vec<Vec<f64>>,
    /// What it expects after the text.
    text: Vec<f64>,
}

impl Crossed {
    /// Of the last hidden states of a block, the scores that they give, and
    /// what the block read of the last token of the text.
    fn of(
        file: &Plain<'_>,
        ends: &Plain<'_>,
        hidden: &[Vec<f64>],
        scores: &[Vec<f64>],
        text: &[f64],
    ) -> Crossed {
        let own = |name: &str| format!("lilicorr.{name}");
        let smooth = |row: Vec<f64>| -> Vec<f64> { row.into_iter().map(silu).collect() };
        let feed = |name: &str, h: &[f64]| {
            let up = smooth(file.apply(&format!("{name}.ffn_up"), h));
            file.apply(&format!("{name}.ffn_down"), &up)
        };
        let mut x: Vec<Vec<f64>> = Vec::new();
        for (place, (hidden, scores)) in hidden.iter().zip(scores).enumerate() {
            let likely = softmax(scores);
            let best = best(scores, READ);
            for (rank, &token) in best.iter().enumerate() {
                let below = (likely[token] / likely[best[0]]).ln();
                let facts = [
                    likely[token].ln(),
                    likely[token],
                    below,
                    rank as f64 / (READ - 1) as f64,
                    if rank == 0 { 1.0 } else { 0.0 },
                ];
                let mut row = feed("blk.4", &file.layer_norm("blk.4.ffn_norm", &facts, 1e-5));
                let embedded = ends.row("token_embd.weight", token);
                add(&mut row, &file.apply(&own("token_proj"), &embedded));
                add(&mut row, &file.apply(&own("pass_hidden_proj"), hidden));
                add(&mut row, &file.row(&own("slot_embedding.weight"), place));
                add(&mut row, &file.row(&own("rank_embedding.weight"), rank));
                x.push(row);
            }
        }
        let (bias, nodes) = (file.tensor(&own("attention_bias.bias")), x.len());
        for layer in 0..2 {
            let name = |part: &str| format!("blk.{}.{part}", 2 + layer);
            let project = |row: &Vec<f64>| {
                let h = file.rms_norm(&name("attn_norm"), row, EPS);
                file.apply(&own(&format!("layers.{layer}.attn.in_proj")), &h)
            };
            let qkv: Vec<Vec<f64>> = x.iter().map(project).collect();
            let part = |part: usize| -> Vec<Vec<f64>> {
                let part = part * WIDTH..(part + 1) * WIDTH;
                qkv.iter().map(|row| row[part.clone()].to_vec()).collect()
            };
            let scale = 1.0 / (PART as f64).sqrt();
            let bias =
                |head: usize, row: usize, other: usize| bias[(head * nodes + row) * nodes + other];
            let attended = attend(&part(0), &part(1), &part(2), PART, scale, bias);
            for (x, attended) in x.iter_mut().zip(&attended) {
                add(x, &file.apply(&name("attn_output"), attended));
                let h = file.rms_norm(&name("ffn_norm"), x, EPS);
                add(x, &feed(&format!("blk.{}", 2 + layer), &h));
            }
        }
        let text = file.apply(&own("context_proj"), text);
        let text = file.rms_norm(&own("anchor_norm"), &text, EPS);
        let unit = |name: &str, row: &[f64]| -> Vec<f64> {
            let row = file.apply(&own(name), row);
            let length = dot(&row, &row).sqrt();
            row.iter().map(|value| value / length).collect()
        };
        let joined = |row: &Vec<f64>| {
            let row = file.rms_norm(&own("output_norm"), row, EPS);
            let products = row.iter().zip(&text).map(|(a, b)| a * b);
            let all: Vec<f64> = (row.iter().chain(&text).copied()).chain(products).collect();
            smooth(file.apply(&own("factor_input_proj"), &all))
        };
        let joined: Vec<Vec<f64>> = x.iter().map(joined).collect();
        Crossed {
            before: joined.iter().map(|row| unit("in_head", row)).collect(),
            after: joined.iter().map(|row| unit("out_head", row)).collect(),
            text: unit("anchor_out_head", &text),
        }
    }
}

#[test]
fn dflash_matches_plain_math() {
    for kind in ["dflash", "dflash-own", "dflash2", "dspark", "lilicorr"] {
        let target = target(kind, None);
        let bytes = dflash(kind);
        let draft = Model::from_bytes(bytes.clone()).unwrap();
        let (file, theirs) = (Plain(draft.gguf()), Plain(target.gguf()));
        let ends = match kind {
            "dflash-own" => &file,
            _ => &theirs,
        };
        let (text, next) = (text(19), 9);
        let fused = |row: &Vec<f64>| {
            let mut row = row.clone();
            if file.has("fc_norm.weight") {
                // Each layer's part has a norm of its own.
                let gains = file.tensor("fc_norm.weight");
                for (part, gains) in row.chunks_mut(D).zip(gains.chunks(D)) {
                    let mean = part.iter().map(|v| v * v).sum::<f64>() / D as f64;
                    let parts = part.iter_mut().zip(gains);
                    parts.for_each(|(v, gain)| *v *= gain / (mean + EPS).sqrt());
                }
            }
            file.rms_norm("enc.output_norm", &file.apply("fc", &row), EPS)
        };
        let rows: Vec<Vec<f64>> = given(&target, &[1, 3], &text).iter().map(fused).collect();
        let last = block_by_hand(kind, &file, ends, &rows, next);
        let mut session = drafted(&target, bytes, &exact());
        session.eval(&text).unwrap();
        // The best token is not always taken, so that DFlash 2 has to look at
        // which one was.
        let (mut guess, mut got, mut sure) = (Vec::new(), Vec::new(), Vec::new());
        session.draft(next, 6, &mut guess, &mut |place| {
            got.push((place.scores.to_vec(), place.tokens.to_vec()));
            sure.extend(place.sure);
            Next::Token(got.len() % 3)
        });
        // There are four masks behind the token, in whose place DSpark guesses
        // as well.
        let last = match kind {
            "dspark" => &last[..],
            _ => &last[1..],
        };
        assert_eq!((guess.len(), got.len()), (last.len(), last.len()));
        let scored: Vec<Vec<f64>> = last.iter().map(|row| ends.apply("output", row)).collect();
        let text_row = rows.last().unwrap();
        let crossed =
            (kind == "lilicorr").then(|| Crossed::of(&file, ends, last, &scored, text_row));
        let mut before = next;
        let places = last.iter().zip(got.iter().zip(&guess)).enumerate();
        for (at, (last, ((got, tokens), &chosen))) in places {
            let mut expected = scored[at].clone();
            let known: Vec<usize> = tokens.iter().map(|&token| token as usize).collect();
            if kind == "dspark" {
                let row = file.row("markov_w1.weight", before as usize);
                add(&mut expected, &file.apply("markov_w2", &row));
                let read = [&last[..], &row].concat();
                let likely = 1.0 / (1.0 + (-file.apply("conf_proj", &read)[0]).exp());
                assert!((f64::from(sure[at]) - likely).abs() < 1e-5);
            }
            if let Some(crossed) = &crossed {
                assert_eq!(known, best(&expected, READ));
                let after = match at {
                    0 => &crossed.text,
                    // The one that was chosen in the place before.
                    _ => &crossed.after[(at - 1) * READ + at % 3],
                };
                let own = crossed.before[at * READ..].iter().take(READ);
                expected = own.map(|own| 5.0 * dot(own, after)).collect();
            }
            if kind == "dflash2" {
                let press = |score: f64| 30.0 * (0.5 * score / 30.0).tanh();
                let best = best(&expected, CHOICES);
                assert_eq!(known, best);
                let gate = file.apply("selector_hidden", last);
                let first = file.row("selector_predecessor.weight", before as usize);
                let fits = |token: usize| -> f64 {
                    let after = file.row("selector_successor.weight", token);
                    let parts = first.iter().zip(&gate).zip(&after);
                    parts
                        .map(|((first, gate), after)| first * gate * after)
                        .sum()
                };
                let worth = |&token: &usize| press(expected[token]) + fits(token);
                expected = best.iter().map(worth).collect();
            }
            let error = relative_error(got, &expected);
            assert!(error < 1e-4, "{kind}: {error}");
            before = chosen;
        }
    }
}

#[test]
fn the_assistant_matches_plain_math() {
    let target = target("assistant", None);
    let bytes = assistant();
    let draft = Model::from_bytes(bytes.clone()).unwrap();
    let (file, ends) = (Plain(draft.gguf()), Plain(target.gguf()));
    let (text, next) = (text(23), 9);
    let n = text.len();
    let mut session = drafted(&target, bytes, &exact());
    session.eval(&text).unwrap();
    // The keys and values of the last two layers.
    let cached = |layer: usize, session: &mut Session| {
        let kv = &session.context_mut().kv;
        let mut rows = [vec![Vec::new(); n], vec![Vec::new(); n]];
        for head in 0..HEADS {
            kv.for_each_run(layer, head, 0, n, |first, keys, values| {
                for (rows, part) in rows.iter_mut().zip([keys, values]) {
                    let Rows::F32(part) = part else {
                        panic!("an exact cache");
                    };
                    for (at, row) in part.chunks(HEAD).enumerate() {
                        rows[first + at].extend(row.iter().map(|&v| v as f64));
                    }
                }
            });
        }
        rows
    };
    let caches = [2, 3].map(|layer| cached(layer, &mut session));
    let last = given(&target, &[LAYERS], &text).pop().unwrap();
    let mut h = ends.rms_norm("output_norm", &last, EPS);
    let (guess, got) = scores(&mut session, next, 4);
    assert_eq!(got.len(), 4);
    let mut token = next;
    for (got, &chosen) in got.iter().zip(&guess) {
        let mut pair = ends.row("token_embd.weight", token as usize);
        pair.iter_mut().for_each(|v| *v *= (D as f64).sqrt());
        pair.extend(&h);
        let mut x = file.apply("nextn.pre_projection", &pair);
        for (layer, [keys, values]) in caches.iter().enumerate() {
            let name = |part: &str| format!("blk.{layer}.{part}");
            let norm = |part: &str, x: &[f64]| file.rms_norm(&name(part), x, EPS);
            let row = norm("attn_norm", &x);
            let q = project(&file, &name("attn_q"), &row, Some((n, false)));
            // The first layer looks back over a window that ends at the place
            // of the last token, which has no keys yet.
            let first = if layer == 0 { n + 1 - 6 } else { 0 };
            let attended = attend(
                &[q],
                &keys[first..],
                &values[first..],
                HEAD,
                1.0,
                |_, _, _| 0.0,
            );
            let out = file.apply(&name("attn_output"), &attended[0]);
            add(&mut x, &norm("post_attention_norm", &out));
            let out = network(&file, &format!("blk.{layer}"), &x, gelu);
            add(&mut x, &norm("post_ffw_norm", &out));
        }
        let last = file.rms_norm("output_norm", &x, EPS);
        let expected = product(&file.tensor("token_embd.weight"), &last);
        assert!(relative_error(got, &expected) < 1e-4);
        h = file.apply("nextn.post_projection", &last);
        token = chosen;
    }
}

/// What a prediction block makes of the last of some tokens, normalized: they
/// are `embedded`, `rows` are the target's hidden states before each, and
/// `axes` say where they are.
fn predicted(
    file: &Plain<'_>,
    embedded: &[Vec<f64>],
    rows: &[Vec<f64>],
    axes: &[[u32; 4]],
) -> Vec<f64> {
    let block = format!("blk.{LAYERS}");
    let name = |part: &str| format!("{block}.{part}");
    let normed = |norm: &str, x: &[f64]| file.rms_norm(&name(norm), x, EPS);
    let fuse = |(token, row): (&Vec<f64>, &Vec<f64>)| {
        let pair = [normed("nextn.enorm", token), normed("nextn.hnorm", row)];
        file.apply(&name("nextn.eh_proj"), &pair.concat())
    };
    let x: Vec<Vec<f64>> = embedded.iter().zip(rows).map(fuse).collect();
    let read: Vec<Vec<f64>> = x.iter().map(|x| normed("attn_norm", x)).collect();
    // The pairs of a head turn by the time, the line, the column and the time.
    let turned = |norm: &str, row: Vec<f64>, axes: &[u32; 4]| -> Vec<f64> {
        let heads = row.chunks(HEAD);
        let mut row: Vec<f64> = heads.flat_map(|head| normed(norm, head)).collect();
        for head in row.chunks_exact_mut(HEAD) {
            for (pair, axis) in [0, 1, 2, 0].into_iter().enumerate() {
                let speed = 10000f64.powf(-2.0 * pair as f64 / HEAD as f64);
                let (sin, cos) = (axes[axis] as f64 * speed).sin_cos();
                let (a, b) = (head[pair], head[pair + HEAD / 2]);
                head[pair] = a * cos - b * sin;
                head[pair + HEAD / 2] = a * sin + b * cos;
            }
        }
        row
    };
    let last = read.len() - 1;
    // Each head's gate comes after its query.
    let both = file.apply(&name("attn_q"), &read[last]);
    let half = |second: usize| -> Vec<f64> {
        let heads = both.chunks(2 * HEAD);
        heads
            .flat_map(|head| &head[second * HEAD..][..HEAD])
            .copied()
            .collect()
    };
    let query = turned("attn_q_norm", half(0), &axes[last]);
    let keys: Vec<Vec<f64>> = (read.iter().zip(axes))
        .map(|(h, axes)| turned("attn_k_norm", file.apply(&name("attn_k"), h), axes))
        .collect();
    let values: Vec<Vec<f64>> = (read.iter())
        .map(|h| file.apply(&name("attn_v"), h))
        .collect();
    let scale = 1.0 / (HEAD as f64).sqrt();
    let attended = attend(&[query], &keys, &values, HEAD, scale, |_, _, _| 0.0);
    let gated: Vec<f64> = (attended[0].iter().zip(half(1)))
        .map(|(value, gate)| value / (1.0 + (-gate).exp()))
        .collect();
    let mut out = x[last].clone();
    add(&mut out, &file.apply(&name("attn_output"), &gated));
    let h = normed("post_attention_norm", &out);
    add(&mut out, &feed(file, &block, &h, silu));
    match file.has(&name("nextn.shared_head_norm.weight")) {
        true => normed("nextn.shared_head_norm", &out),
        false => file.rms_norm("output_norm", &out, EPS),
    }
}

#[test]
fn a_prediction_block_matches_plain_math() {
    // Read from the start, and from a place in the middle on, as after a
    // context from a file. With an image in the text, whose rows are the
    // embeddings of some tokens, and without.
    for (kind, from, image) in [
        ("predictor", 0, false),
        ("predictor-own", 0, false),
        ("predictor", 7, false),
        ("predictor-own", 0, true),
        ("predictor", 3, true),
        ("predictor", 13, true),
    ] {
        let told = format!("{kind} {from} {image}");
        let target = target(kind, None);
        let file = Plain(target.gguf());
        let own = |part: &str, shared: &str| {
            let own = format!("blk.{LAYERS}.nextn.{part}");
            match file.has(&format!("{own}.weight")) {
                true => own,
                false => shared.to_string(),
            }
        };
        let ends = [
            own("embed_tokens", "token_embd"),
            own("shared_head_head", "output"),
        ];
        let text = text(19);
        // Six rows, three to a line, after six tokens.
        let grid = Layout::Grid {
            width: 3,
            height: 2,
        };
        let mut prompt = Prompt::from_tokens(text[..6].to_vec());
        let mut axes: Vec<[u32; 4]> = (0..6).map(|at| [at; 4]).collect();
        match image {
            true => {
                let rows = text[6..12].iter();
                let rows = rows.flat_map(|&token| file.row("token_embd.weight", token as usize));
                let rows = rows.map(|value| value as f32).collect();
                let media = Media::new(rows, D, grid, 5).unwrap();
                prompt.push_media(Arc::new(media));
                axes.extend((0..6).map(|row| [6, 6 + row / 3, 6 + row % 3, 0]));
                // It takes as many positions as its longer side.
                axes.extend((9..30).map(|at| [at; 4]));
            }
            false => {
                prompt.push_tokens(&text[6..12]);
                axes.extend((6..30).map(|at| [at; 4]));
            }
        }
        prompt.push_tokens(&text[12..]);

        let mut session = Session::new(Arc::clone(&target), exact()).unwrap();
        session.context_mut().given = Some(Box::new(Given::new(vec![LAYERS], D, true)));
        session.eval_prompt(&prompt, 0).unwrap();
        let given = session.context_mut().given.take().unwrap();
        let mut rows: Vec<Vec<f64>> = (given.rows(from..text.len()).chunks(D))
            .map(|row| {
                let row: Vec<f64> = row.iter().map(|&value| value as f64).collect();
                file.rms_norm("output_norm", &row, EPS)
            })
            .collect();
        let next = 9;
        let mut embedded: Vec<Vec<f64>> = (from + 1..text.len())
            .map(|at| match image && (6..12).contains(&at) {
                true => file.row("token_embd.weight", text[at] as usize),
                false => file.row(&format!("{}.weight", ends[0]), text[at] as usize),
            })
            .collect();

        let mut session = Session::new(Arc::clone(&target), exact()).unwrap();
        if from > 0 {
            session.eval_prompt(&prompt.slice(0..from.max(6)), 0).ok();
            session.truncate(from);
        }
        assert!(session.use_predictor().unwrap());
        session.eval_prompt(&prompt, from).unwrap();
        let (guess, got) = scores(&mut session, next, 4);
        assert_eq!(got.len(), 4, "{told}");
        let mut token = next;
        for (index, got) in got.iter().enumerate() {
            embedded.push(file.row(&format!("{}.weight", ends[0]), token as usize));
            let last = predicted(&file, &embedded, &rows, &axes[from..from + rows.len()]);
            let expected = file.apply(&ends[1], &last);
            let error = relative_error(got, &expected);
            assert!(error < 1e-4, "{told}: guess {index}: {error}");
            // It goes on from what it put out.
            rows.push(last);
            token = guess[index];
        }
    }
}

#[test]
fn some_of_the_tokens_are_scored_as_among_all_of_them() {
    let target = target("predictor", None);
    let mut session = drafted(&target, Vec::new(), &exact());
    session.drafter_mut().list(0.5, 4);
    // A text of a few tokens, so that most of the others are not scored.
    let text: Vec<u32> = (0..60).map(|at| [5, 6, 21, 34][at * at % 4]).collect();
    session.eval(&text).unwrap();
    let mut listed: Vec<(Vec<u32>, Vec<f32>)> = Vec::new();
    let mut guess = Vec::new();
    session.draft(7, 5, &mut guess, &mut |place| {
        listed.push((place.tokens.to_vec(), place.scores.to_vec()));
        Next::Token(argmax(place.scores) as usize)
    });
    assert_eq!((guess.len(), listed.len()), (5, 5));
    // The same guesses from the scores of all.
    let mut whole = drafted(&target, Vec::new(), &exact());
    whole.eval(&text).unwrap();
    let mut at = 0;
    let mut same = Vec::new();
    whole.draft(7, 5, &mut same, &mut |place| {
        assert!(place.tokens.is_empty() && place.scores.len() == VOCAB);
        let (tokens, scores) = &listed[at];
        assert!(!tokens.is_empty() && tokens.len() < VOCAB / 2, "{tokens:?}");
        assert!([5, 6, 21, 34].iter().any(|token| tokens.contains(token)));
        for (&token, score) in tokens.iter().zip(scores) {
            assert_eq!(*score, place.scores[token as usize], "{at} {token}");
        }
        at += 1;
        Next::Token(guess[at - 1] as usize)
    });
    assert_eq!(same, guess);
}

/// Goes on from `prompt` with up to so many guesses. Returns the tokens of
/// the answer, the context it leaves and the stats.
fn answer(
    session: &mut Session,
    prompt: &[u32],
    guess: usize,
    options: &Options,
) -> (Vec<u32>, Vec<u32>, Stats) {
    let options = Options {
        guess: Some(guess),
        probabilities: Some(0),
        ..options.clone()
    };
    let mut tokens = Vec::new();
    let stats = run_tokens_with(session, prompt, &options, |piece| {
        tokens.extend(piece.tokens.iter().map(|choice| choice.token));
        true
    });
    (tokens, session.tokens().to_vec(), stats.unwrap())
}

#[test]
fn answers_are_the_same_with_a_draft_model() {
    let config = SessionConfig {
        n_ctx: 48,
        threads: 1,
        batch: 8,
        ..Default::default()
    };
    let options = |temperature: f32, max_tokens: usize, overflow: Overflow| Options {
        max_tokens,
        overflow,
        sampler: SamplerConfig {
            temperature,
            seed: 5,
            ..Default::default()
        },
        ..Default::default()
    };
    for kind in kinds() {
        let mut guessed = 0;
        for sure in [None, Some(7)] {
            let target = target(kind, sure);
            let mut plain = Session::new(Arc::clone(&target), config.clone()).unwrap();
            let mut with = drafted(&target, draft_file(kind), &config);
            let mut sibling = with.sibling();
            for limit in [1, 3, 6] {
                if limit > 1 {
                    with.guess_freely();
                }
                plain.clear();
                with.clear();
                let mut prompt = text(20);
                // A conversation that goes on, past the end of the context,
                // and goes back.
                for (turn, options) in [
                    options(0.0, 12, Overflow::Middle),
                    options(0.9, 9, Overflow::Middle),
                    options(0.0, 40, Overflow::Middle),
                    options(0.0, 30, Overflow::Slide),
                ]
                .iter()
                .enumerate()
                {
                    let told = format!("{kind} {sure:?} {limit} {turn}");
                    let (tokens, context, _) = answer(&mut plain, &prompt, 0, options);
                    let (again, left, stats) = answer(&mut with, &prompt, limit, options);
                    assert_eq!((again, left), (tokens.clone(), context), "{told}");
                    if turn < 2 && limit == 3 {
                        let (other, ..) = answer(&mut sibling, &prompt, limit, options);
                        assert_eq!(other, tokens, "{told}");
                    }
                    guessed += stats.guessed_tokens;
                    if sure.is_some() && turn == 0 && kind != "eagle" && kind != "assistant" {
                        // Those that score with the target's matrix say the
                        // same as it does. LiLiCorr has the last word on the
                        // best of them.
                        let own = kind == "dflash-own" || kind == "lilicorr";
                        assert!(
                            own || stats.accepted_tokens == stats.guessed_tokens,
                            "{told}"
                        );
                        assert!(own || stats.accepted_tokens > 0, "{told}");
                    }
                    prompt.extend(tokens);
                    prompt.extend([8, 9, 10]);
                    if turn == 1 {
                        prompt.truncate(25);
                    }
                }
            }
        }
        assert!(guessed > 100, "{kind}: {guessed}");
    }
}

#[test]
fn guesses_follow_the_context() {
    let config = exact();
    for kind in kinds() {
        let target = target(kind, None);
        let mut session = drafted(&target, draft_file(kind), &config);
        // The token that is guessed from comes next, as when text is generated.
        let same = |session: &mut Session, tokens: &[u32], next: u32, what: &str| {
            assert_eq!(session.tokens(), tokens, "{kind}: {what}");
            let (guess, got) = scores(session, next, 4);
            let mut fresh = drafted(&target, draft_file(kind), &config);
            fresh.eval(tokens).unwrap();
            let (expected, rows) = scores(&mut fresh, next, 4);
            assert_eq!(guess, expected, "{kind}: {what}");
            for (got, rows) in got.iter().zip(&rows) {
                let rows: Vec<f64> = rows.iter().map(|&v| v as f64).collect();
                let error = relative_error(got, &rows);
                assert!(error < 1e-3, "{kind}: {what}: {error}");
            }
        };
        let text = text(60);
        // Read in pieces, guessed from twice, and in batches of few tokens.
        session.eval(&text[..30]).unwrap();
        same(&mut session, &text[..30], text[30], "a prompt");
        same(&mut session, &text[..30], text[30], "the same again");
        session.eval_rows(&text[30..35]).unwrap();
        same(&mut session, &text[..35], 9, "guesses");
        // Wrong guesses are taken back, and other tokens come.
        session.eval_rows(&[9, 8, 7, 6]).unwrap();
        session.truncate(36);
        session.eval(&[12]).unwrap();
        let mut tokens = text[..35].to_vec();
        tokens.extend([9, 12]);
        same(&mut session, &tokens, 9, "guesses taken back");
        // Empty, and another text.
        session.clear();
        assert!(scores(&mut session, 9, 4).0.is_empty());
        session.eval(&text[20..50]).unwrap();
        same(&mut session, &text[20..50], text[50], "another text");
        session.eval(&text[50..]).unwrap();
        session.truncate(13);
        session.eval(&text[..20]).unwrap();
        let mut tokens = text[20..33].to_vec();
        tokens.extend(&text[..20]);
        if !kind.starts_with("eagle") {
            same(&mut session, &tokens, 9, "a text cut back");
        }
        // Tokens from the middle go, which changes what the others saw.
        session.shift(4, 12);
        session.eval(&[5]).unwrap();
        let (guess, _) = scores(&mut session, 9, 4);
        assert_eq!(guess.len(), 4, "{kind}: a context that slid");
        // After something that it did not read, as in a context from a file, a
        // draft model guesses from what follows.
        let late = |known: &[u32], tokens: &[u32]| {
            let mut late = Session::new(Arc::clone(&target), config.clone()).unwrap();
            late.eval(known).unwrap();
            add_drafter(&mut late, draft_file(kind), &config);
            late.eval(tokens).unwrap();
            scores(&mut late, 9, 4)
        };
        session.clear();
        session.eval(&text[..40]).unwrap();
        let mut saved = Vec::new();
        session.save(&mut saved, &[]).unwrap();
        let mut other = session.sibling();
        other.restore(&mut &saved[..]).unwrap();
        assert!(kind == "assistant" || scores(&mut other, 9, 4).0.is_empty());
        other.eval(&text[40..47]).unwrap();
        let after = late(&text[..40], &text[40..47]);
        assert_eq!(after.0.len(), 4, "{kind}");
        assert_eq!(scores(&mut other, 9, 4), after, "{kind}: from a file");
        // Another text from the start is read whole again.
        other.clear();
        other.eval(&text[..9]).unwrap();
        same(&mut other, &text[..9], 9, "read again");
    }
}

#[test]
fn a_draft_model_goes_on_after_the_start_of_another_context() {
    let config = SessionConfig {
        n_ctx: 600,
        ..exact()
    };
    let text = text(300);
    for kind in ["eagle", "dflash"] {
        let target = target(kind, None);
        let mut session = drafted(&target, draft_file(kind), &config);
        session.eval(&text).unwrap();
        let start = session.start().unwrap();
        let mut other = session.sibling();
        other.eval(&text[..20]).unwrap();
        assert!(other.go_on_from(&start, 256));
        other.eval(&text[..7]).unwrap();
        // It is one that knows nothing of the start.
        let mut late = Session::new(Arc::clone(&target), config.clone()).unwrap();
        late.eval(&text[..256]).unwrap();
        add_drafter(&mut late, draft_file(kind), &config);
        late.eval(&text[..7]).unwrap();
        let guess = scores(&mut late, 9, 4);
        assert_eq!(guess.0.len(), 4, "{kind}");
        assert_eq!(scores(&mut other, 9, 4), guess, "{kind}");
        // The context slides, first over tokens that it never read and then
        // over some that it did.
        let known = |session: &mut Session| {
            let drafter = session.drafter_mut();
            (drafter.from, drafter.session.tokens().len())
        };
        let (from, held) = known(&mut other);
        assert!(from == 256 && held > 4, "{kind}: {held}");
        for (keep, discard, from, gone) in [(10, 100, 156, 0), (100, 58, 100, 2)] {
            for session in [&mut other, &mut late] {
                let (_, held) = known(session);
                session.shift(keep, discard);
                // It keeps what it knows of the tokens that stay.
                assert_eq!(known(session), (from, held - gone), "{kind}");
                session.eval(&[5]).unwrap();
            }
            assert_eq!(other.tokens(), late.tokens());
            let guess = scores(&mut late, 9, 4);
            assert_eq!(guess.0.len(), 4, "{kind}");
            assert_eq!(scores(&mut other, 9, 4), guess, "{kind}");
        }
    }
}

/// A step waits for a draft model that runs, since both sessions can share a
/// batch then.
#[test]
fn a_step_waits_for_the_guesses_of_others() {
    let target = target("predictor", None);
    let mut one = drafted(&target, Vec::new(), &exact());
    let mut two = one.sibling();
    one.eval(&text(20)).unwrap();
    two.eval(&text(20)).unwrap();
    let mut together = || {
        std::thread::scope(|scope| {
            let (tell, begun) = std::sync::mpsc::channel();
            let (one, two) = (&mut one, &mut two);
            scope.spawn(move || {
                let mut tokens = vec![7];
                let took = one.draft(9, 1, &mut tokens, &mut |place| {
                    tell.send(()).unwrap();
                    std::thread::sleep(Duration::from_millis(20));
                    Next::Last(argmax(place.scores) as usize)
                });
                assert!(took >= Duration::from_millis(20) && tokens.len() == 2);
                one.eval_rows(&tokens).unwrap();
                one.truncate(20);
            });
            begun.recv().unwrap();
            two.eval_rows(&[5]).unwrap();
            two.truncate(20);
            let batch = two.last_batch().unwrap();
            (batch.sessions, batch.rows) == (2, 3)
        })
    };
    // The first one may come too late for the other on a machine that does
    // much else.
    assert!((0..20).any(|_| together()));
}

/// Sessions that guess at once share batches and take turns with what each
/// other reads. Every one still writes what it writes alone.
#[test]
fn sessions_that_guess_at_once_write_what_they_write_alone() {
    const SESSIONS: usize = 4;
    let config = SessionConfig {
        n_ctx: 64,
        threads: 1,
        batch: 8,
        ..Default::default()
    };
    let prompt = |at: usize| text(40)[at..at + 7 + 3 * at].to_vec();
    for kind in ["predictor", "eagle", "dspark"] {
        let target = target(kind, None);
        let ends = target.tokenizer().end_tokens().iter();
        let options = Options {
            max_tokens: 20,
            sampler: SamplerConfig {
                temperature: 0.8,
                seed: 11,
                // No answer ends early.
                logit_bias: ends.map(|&token| (token, f32::NEG_INFINITY)).collect(),
                ..Default::default()
            },
            ..Default::default()
        };
        let mut first = drafted(&target, draft_file(kind), &config);
        first.guess_freely();
        let mut alone = |at| answer(&mut first, &prompt(at), 0, &options).0;
        let alone: Vec<Vec<u32>> = (0..2 * SESSIONS).map(&mut alone).collect();
        let mut sessions: Vec<Session> = (0..SESSIONS).map(|_| first.sibling()).collect();
        // What a session writes, and how often others were in its last batch.
        let write = |at: usize, session: &mut Session| {
            let mut shared = 0;
            // Two conversations, one after the other.
            for at in [at, at + SESSIONS] {
                session.clear();
                let (tokens, _, stats) = answer(session, &prompt(at), 5, &options);
                assert_eq!(tokens, alone[at], "{kind} {at}");
                assert!(stats.guessed_tokens > 0, "{kind} {at}");
                shared += session.last_batch().map_or(0, |batch| batch.sessions - 1);
            }
            shared
        };
        let mut round = || {
            std::thread::scope(|scope| {
                let write = &write;
                let threads: Vec<_> = sessions
                    .iter_mut()
                    .enumerate()
                    .map(|(at, session)| scope.spawn(move || write(at, session)))
                    .collect();
                let shared = threads.into_iter().map(|thread| thread.join().unwrap());
                shared.sum::<usize>()
            })
        };
        // Only the last batch of an answer is looked at, and on a machine
        // that does much else the sessions may miss each other there.
        assert!((0..20).any(|_| round() > 0), "{kind}");
    }
}

/// A draft model that fails takes no other session with it.
#[test]
fn a_draft_model_that_fails_holds_nobody_up() {
    let target = target("predictor", None);
    let mut one = drafted(&target, Vec::new(), &exact());
    let mut two = one.sibling();
    one.eval(&text(20)).unwrap();
    two.eval(&text(20)).unwrap();
    let failed = std::thread::scope(|scope| {
        let guess = || {
            one.draft(9, 1, &mut Vec::new(), &mut |_| panic!("on purpose"));
        };
        scope.spawn(guess).join().is_err()
    });
    assert!(failed);
    drop(one);
    // Neither a step nor what runs alone waits for it.
    two.eval_rows(&[5]).unwrap();
    two.eval(&text(9)).unwrap();
    assert_eq!(two.last_batch().unwrap().sessions, 1);
}

#[test]
fn a_prediction_block_may_have_a_file_of_its_own() {
    let blocks = |kind: &str, first: usize| {
        let file = model_file(kind, None, TensorType::F32, first);
        Arc::new(Model::from_bytes(file).unwrap())
    };
    let model = target("predictor", None);
    let (whole, alone) = (blocks("predictor", 0), blocks("predictor", LAYERS));
    assert!(!whole.is_draft() && alone.is_draft());
    assert!(Session::new(Arc::clone(&alone), exact()).is_err());
    let drafter = |model: &Arc<Model>| Session::for_drafting(Arc::clone(model), exact()).unwrap();
    let mut session = Session::new(Arc::clone(&model), exact()).unwrap();
    session.set_drafter(drafter(&alone)).unwrap();
    let guesses = |session: &mut Session| {
        session.eval(&text(20)).unwrap();
        scores(session, 9, 4)
    };
    // Copies of the target's matrices are not read, but its own are.
    let weights = alone.weights();
    assert_eq!((weights.token_embd.rows, weights.output.rows), (0, 0));
    let own = blocks("predictor-own", LAYERS);
    let weights = own.weights();
    assert_eq!(
        (weights.token_embd.rows, weights.output.rows),
        (VOCAB, VOCAB)
    );
    // An output matrix that scores a list of tokens is no copy.
    let listed = blocks("predictor-listed", LAYERS);
    let weights = listed.weights();
    assert_eq!((weights.token_embd.rows, weights.output.rows), (0, 30));
    let mut session = Session::new(Arc::clone(&model), exact()).unwrap();
    session.set_drafter(drafter(&listed)).unwrap();
    let (guessed, places) = guesses(&mut session);
    assert!(guessed.iter().all(|token| (3..33).contains(token)));
    assert!(guessed.len() == 4 && places.iter().all(|scores| scores.len() == 30));
    // Its weights are others than those in the model's file, which are as good.
    let mut session = Session::new(Arc::clone(&model), exact()).unwrap();
    session.set_drafter(drafter(&alone)).unwrap();
    assert_eq!(guesses(&mut session).0.len(), 4);
    let mut session = Session::new(Arc::clone(&model), exact()).unwrap();
    session.set_drafter(drafter(&own)).unwrap();
    assert_eq!(guesses(&mut session).0.len(), 4);
    // Not for a model with fewer or more layers, which is as wide.
    for layers in [LAYERS - 1, LAYERS + 1] {
        let mut other = start("llama", D, layers, 3);
        other.scaled("token_embd.weight", VOCAB, D, 1.0);
        other.norm("output_norm", D, false);
        (0..layers).for_each(|index| block(&mut other, index, D, D, &QKV));
        let other = Arc::new(Model::from_bytes(other.build()).unwrap());
        let mut session = Session::new(other, exact()).unwrap();
        assert!(session.set_drafter(drafter(&alone)).is_err(), "{layers}");
    }
}

#[test]
fn only_some_models_have_a_block_that_guesses() {
    // None, and one of a kind that is not run.
    let mut plain = Session::new(target("eagle", None), exact()).unwrap();
    assert!(!plain.use_predictor().unwrap() && !plain.has_drafter());
    let mut other = start("llama", D, LAYERS + 1, 3);
    other.set("nextn_predict_layers", 1);
    other.scaled("token_embd.weight", VOCAB, D, 1.0);
    other.norm("output_norm", D, false);
    (0..=LAYERS).for_each(|index| block(&mut other, index, D, D, &QKV));
    other.linear(&format!("blk.{LAYERS}.nextn.eh_proj"), D, 2 * D, false);
    let other = Arc::new(Model::from_bytes(other.build()).unwrap());
    assert!(
        !Session::new(other, exact())
            .unwrap()
            .use_predictor()
            .unwrap()
    );
    // The model is the same with it as without.
    let model = target("predictor", None);
    assert_eq!(model.config().n_layer, LAYERS);
    let mut session = Session::new(model, exact()).unwrap();
    assert!(!session.has_drafter());
    assert!(session.use_predictor().unwrap() && session.has_drafter());
    assert!(!session.drafts_at_once());
}

#[test]
fn prompts_score_the_same_when_their_last_layers_are_given() {
    // Of the last layer only the last token is computed, and rounds in another
    // way alone than with others. EAGLE-3 reads what it puts out for all.
    let config = SessionConfig {
        n_ctx: 256,
        threads: 1,
        ..Default::default()
    };
    for (kind, ty) in [
        ("eagle-shared", TensorType::Q8_0),
        ("dflash", TensorType::Q8_0),
    ] {
        let target = target_of(kind, None, ty);
        let mut plain = Session::new(Arc::clone(&target), config.clone()).unwrap();
        let mut with = drafted(&target, draft_file(kind), &config);
        for len in [2, 9, 40, 90] {
            plain.clear();
            with.clear();
            plain.eval(&text(len)).unwrap();
            with.eval(&text(len)).unwrap();
            assert_eq!(with.logits(), plain.logits(), "{kind} {len}");
            assert_eq!(with.tokens(), plain.tokens());
            assert_eq!(scores(&mut with, 9, 4).0.len(), 4, "{kind} {len}");
        }
    }
}

#[test]
fn draft_models_only_guess_for_their_targets() {
    for kind in KINDS {
        let model = Arc::new(Model::from_bytes(draft_file(kind)).unwrap());
        assert!(model.is_draft());
        // They run nothing by themselves.
        let alone = Session::new(Arc::clone(&model), exact());
        let error = alone.err().unwrap().to_string();
        assert!(error.contains("draft model"), "{error}");
        let session = || Session::for_drafting(Arc::clone(&model), exact()).unwrap();
        assert!(session().eval(&[1]).is_err());
        assert!(
            super::super::Embedder::with_pooling(
                Arc::clone(&model),
                1,
                super::super::Pooling::Mean
            )
            .is_err()
        );
        // Nor for a model of another shape.
        let mut other = start("llama", D, LAYERS, 3);
        other.scaled("token_embd.weight", VOCAB, D, 1.0);
        other.norm("output_norm", D, false);
        (0..LAYERS).for_each(|index| block(&mut other, index, D, D, &QKV));
        let refused = |model: Arc<Model>| {
            let mut target = Session::new(model, exact()).unwrap();
            target.set_drafter(session()).is_err()
        };
        let other = Arc::new(Model::from_bytes(other.build()).unwrap());
        assert_eq!(refused(other), kind == "assistant", "{kind}");
        let mut narrow = start("llama", OWN, LAYERS, 3);
        narrow.scaled("token_embd.weight", VOCAB, OWN, 1.0);
        narrow.norm("output_norm", OWN, false);
        (0..LAYERS).for_each(|index| block(&mut narrow, index, OWN, OWN, &QKV));
        assert!(refused(Arc::new(
            Model::from_bytes(narrow.build()).unwrap()
        )));
        let mut short = start("llama", D, 1, 3);
        short.scaled("token_embd.weight", VOCAB, D, 1.0);
        short.norm("output_norm", D, false);
        block(&mut short, 0, D, D, &QKV);
        assert!(refused(Arc::new(Model::from_bytes(short.build()).unwrap())));
        // The target runs on without it.
        let mut target = Session::new(target(kind, None), exact()).unwrap();
        assert!(!target.has_drafter());
        target.set_drafter(session()).unwrap();
        assert!(target.has_drafter());
    }
}

#[test]
fn damaged_draft_models_do_no_harm() {
    let config = SessionConfig {
        n_ctx: 64,
        threads: 1,
        batch: 5,
        ..Default::default()
    };
    for kind in KINDS {
        let target = target(kind, None);
        damaged_for(&draft_file(kind), &|model| {
            let mut session = Session::new(Arc::clone(&target), config.clone()).unwrap();
            let Ok(drafter) = Session::for_drafting(model, config.clone()) else {
                return;
            };
            if session.set_drafter(drafter).is_err() {
                return;
            }
            session.eval(&[1, 2, 0, 0, 1, 0, 2, 2, 0]).unwrap();
            scores(&mut session, 5, 6);
            session.truncate(4);
            session.eval(&[3, 1]).unwrap();
            session.shift(1, 2);
            session.eval(&[3]).unwrap();
            scores(&mut session, 5, 6);
        });
    }
    let file = target_file("predictor-own", None, TensorType::F32);
    damaged_for(&file, &|model| {
        let Ok(mut session) = Session::new(model, config.clone()) else {
            return;
        };
        if !session.use_predictor().unwrap_or(false) {
            return;
        }
        if session.eval(&[1, 2, 0, 0, 1, 0, 2, 2, 0]).is_ok() {
            scores(&mut session, 1, 6);
            session.shift(1, 2);
        }
    });
    // Kinds of DFlash that are not run.
    for (name, dims) in [
        ("joint_proj.weight", [D as u64, 8]),
        ("mask_embd.weight", [D as u64, 8]),
        ("blk.0.ctx_mix.weight", [D as u64, 8]),
    ] {
        let mut file = start("dflash", D, 2, 6);
        let zeros = vec![0.0; (dims[0] * dims[1]) as usize];
        file.builder.tensor_f32(name, &dims, &zeros);
        let error = Model::from_bytes(file.build()).err().unwrap().to_string();
        assert!(error.contains("DFlash with"), "{error}");
    }
    // DFlash 2 and LiLiCorr without the sizes of their parts.
    let mut file = start("dflash", D, 2, 6);
    file.linear("selector_hidden", 6, D, false);
    let error = Model::from_bytes(file.build()).err().unwrap().to_string();
    assert!(error.contains("DFlash 2"), "{error}");
    let mut file = start("dflash", D, 2, 6);
    file.builder.u32("lilicorr.hidden_size", 1 << 30);
    let error = Model::from_bytes(file.build()).err().unwrap().to_string();
    assert!(error.contains("LiLiCorr"), "{error}");
    // Tokens that are not there.
    let mut file = start("eagle3", D, 1, 5);
    file.set("target_hidden_size", D);
    file.builder.i32s("eagle3.target_layers", &[1, 2, 3]);
    let tokens = [3i64, VOCAB as i64];
    let bytes = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    file.builder.tensor("d2t", &[2], 27, bytes);
    let file = Gguf::from_bytes(file.build()).unwrap();
    assert!(draft_tokens(&file, VOCAB).is_err());
    assert_eq!(draft_tokens(&file, VOCAB + 1).unwrap(), [3, VOCAB as u32]);
}

#[test]
fn the_highest_scores_are_found() {
    let mut rng = crate::testing::Rng(3);
    for (len, count) in [(1, 1), (5, 16), (64, 3), (65, 16), (1000, 16), (1000, 1)] {
        // Many are the same, and then the first of them count.
        let scores: Vec<f32> = (rng.floats(len, 0.0, 40.0).iter())
            .map(|score| score.round())
            .collect();
        let mut places: Vec<usize> = (0..len).collect();
        places.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        places.truncate(count);
        assert_eq!(highest(&scores, count), places, "{len} {count}");
    }
    // Numbers that are none do no harm.
    assert_eq!(highest(&[f32::NAN; 70], 2).len(), 2);
}
