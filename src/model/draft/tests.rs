//! Tests of draft models: their math against plain math, and that answers are
//! the same with them.

use super::*;
use crate::generate::{Options, Overflow, Stats, run_tokens_with};
use crate::kernels::{self, Rows};
use crate::model::plain::{
    Plain, Small, VOCAB, add, attend, damaged_for, gelu, product, relative_error,
};
use crate::model::{CacheType, SessionConfig};
use crate::sampler::{SamplerConfig, argmax};

/// Widths of the small models. Their query heads have key heads of their own.
const D: usize = 32;
const OWN: usize = 24;
const HEADS: usize = 2;
const HEAD: usize = 8;
const FF: usize = 40;
const LAYERS: usize = 4;
const EPS: f64 = 1e-5;
const MASK: u32 = 4;

/// The kinds of draft models.
const KINDS: [&str; 5] = ["eagle", "eagle-shared", "dflash", "dflash-own", "assistant"];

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
    let gemma = kind == "assistant";
    let arch = if gemma { "gemma4" } else { "llama" };
    let mut file = start_of(arch, D, LAYERS, 11, ty);
    if gemma {
        file.set("attention.key_length_swa", HEAD);
        file.set("attention.sliding_window", 6);
        file.set("embedding_length_per_layer_input", 0);
        let windows = [true, false, true, false];
        let pattern = "gemma4.attention.sliding_window_pattern";
        file.builder.bools(pattern, &windows);
    }
    file.scaled("token_embd.weight", VOCAB, D, 1.0);
    file.norm("output_norm", D, false);
    file.scaled("output.weight", VOCAB, D, 2.0);
    if let Some(token) = sure {
        let mut bias = [0.0; VOCAB];
        bias[token] = 1000.0;
        let dims = [VOCAB as u64];
        file.builder.tensor_f32("output.bias", &dims, &bias);
    }
    for index in 0..LAYERS {
        let mut parts = QKV.to_vec();
        if gemma {
            parts = NORMED.to_vec();
            parts.extend(["post_attention_norm", "post_ffw_norm"]);
        }
        block(&mut file, index, D, D, &parts);
    }
    Arc::new(Model::from_bytes(file.build()).unwrap())
}

/// The bytes of a draft model's file.
fn draft_file(kind: &str) -> Vec<u8> {
    match kind {
        "eagle" | "eagle-shared" => eagle(kind == "eagle"),
        "dflash" | "dflash-own" => dflash(kind == "dflash-own"),
        _ => assistant(),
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
        let tokens: Vec<u8> = (3..33i64).flat_map(i64::to_le_bytes).collect();
        file.builder.tensor("d2t", &[30], 27, tokens);
        file.scaled("token_embd.weight", VOCAB, d, 1.0);
        file.scaled("output.weight", 30, d, 6.0);
    } else {
        file.norm("enc.output_norm", 3 * D, false);
    }
    block(&mut file, 0, d, 2 * d, &QKV);
    file.build()
}

/// DFlash, with a window, and embeddings and scores of its own or the
/// target's.
fn dflash(own: bool) -> Vec<u8> {
    let mut file = start("dflash", D, 2, 6);
    file.set("block_size", 5);
    file.builder.i32s("dflash.target_layers", &[1, 3]);
    file.builder.u32("tokenizer.ggml.mask_token_id", MASK);
    file.linear("fc", D, 2 * D, false);
    file.norm("enc.output_norm", D, false);
    file.norm("output_norm", D, false);
    if own {
        file.scaled("token_embd.weight", VOCAB, D, 1.0);
        file.scaled("output.weight", VOCAB, D, 6.0);
        file.norm("token_embd_norm", D, false);
    } else {
        file.set("attention.sliding_window", 5);
        let pattern = "dflash.attention.sliding_window_pattern";
        file.builder.bools(pattern, &[true, false]);
    }
    for index in 0..2 {
        block(&mut file, index, D, D, &NORMED);
    }
    file.build()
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
    let draft = Arc::new(Model::from_bytes(draft).unwrap());
    let drafter = Session::for_drafting(draft, config.clone()).unwrap();
    session.set_drafter(drafter).unwrap();
    session
}

/// The scores of up to `limit` guesses, each the best by the scores before.
fn scores(session: &mut Session, next: u32, limit: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    let (mut guess, mut all) = (Vec::new(), Vec::new());
    session.draft(next, limit, &mut guess, &mut |scores, _| {
        all.push(scores.to_vec());
        Some(argmax(scores) as usize)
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
    let gate = file.apply(&format!("{prefix}.ffn_gate"), &h);
    let up = file.apply(&format!("{prefix}.ffn_up"), &h);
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

#[test]
fn dflash_matches_plain_math() {
    for own in [true, false] {
        let target = target("dflash", None);
        let bytes = dflash(own);
        let draft = Model::from_bytes(bytes.clone()).unwrap();
        let (file, ends) = (Plain(draft.gguf()), Plain(target.gguf()));
        let mine = if own { &file } else { &ends };
        let (text, next) = (text(19), 9);
        let rows: Vec<Vec<f64>> = given(&target, &[1, 3], &text)
            .iter()
            .map(|row| file.rms_norm("enc.output_norm", &file.apply("fc", row), EPS))
            .collect();
        let mut session = drafted(&target, bytes, &exact());
        session.eval(&text).unwrap();
        let (guess, got) = scores(&mut session, next, 6);
        // There are four masks behind the token.
        assert_eq!((guess.len(), got.len()), (4, 4));
        let (n, count) = (text.len(), 5);
        let tokens = [next, MASK, MASK, MASK, MASK];
        let embedded = |&token: &u32| {
            let row = mine.row("token_embd.weight", token as usize);
            match own {
                true => file.rms_norm("token_embd_norm", &row, EPS),
                false => row,
            }
        };
        let mut x: Vec<Vec<f64>> = tokens.iter().map(embedded).collect();
        for layer in 0..2 {
            let name = |part: &str| format!("blk.{layer}.{part}");
            let h: Vec<Vec<f64>> = (x.iter())
                .map(|row| file.rms_norm(&name("attn_norm"), row, EPS))
                .collect();
            let all = |part: &str, rows: &[Vec<f64>], first: Option<usize>| -> Vec<Vec<f64>> {
                let places = rows.iter().enumerate();
                let place = |at: usize| first.map(|first| (first + at, false));
                places
                    .map(|(at, row)| project(&file, &name(part), row, place(at)))
                    .collect()
            };
            let q = all("attn_q", &h, Some(n));
            let (mut k, mut v) = (all("attn_k", &rows, Some(0)), all("attn_v", &rows, None));
            k.extend(all("attn_k", &h, Some(n)));
            v.extend(all("attn_v", &h, None));
            // The first layer looks back over a window.
            let window = if !own && layer == 0 { 5 } else { 1000 };
            let hidden = |_: usize, query: usize, key: usize| match n + query >= key + window {
                true => f64::NEG_INFINITY,
                false => 0.0,
            };
            let scale = 1.0 / (HEAD as f64).sqrt();
            let attended = attend(&q, &k, &v, HEAD, scale, hidden);
            for (x, attended) in x.iter_mut().zip(&attended) {
                add(x, &file.apply(&name("attn_output"), attended));
                let more = network(&file, &format!("blk.{layer}"), x, silu);
                add(x, &more);
            }
        }
        for index in 1..count {
            let last = file.rms_norm("output_norm", &x[index], EPS);
            let expected = mine.apply("output", &last);
            let error = relative_error(&got[index - 1], &expected);
            assert!(error < 1e-4, "{own} {index}: {error}");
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
    for kind in KINDS {
        let mut guessed = 0;
        for sure in [None, Some(7)] {
            let target = target(kind, sure);
            let mut plain = Session::new(Arc::clone(&target), config.clone()).unwrap();
            let mut with = drafted(&target, draft_file(kind), &config);
            let mut sibling = with.sibling();
            for limit in [1, 3, 6] {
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
                        // same as it does.
                        let own = kind == "dflash-own";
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
        assert!(guessed > 0, "{kind}");
    }
}

#[test]
fn guesses_follow_the_context() {
    let config = exact();
    for kind in KINDS {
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
        // What was not given is not guessed from.
        if kind == "assistant" {
            continue;
        }
        let mut saved = Vec::new();
        session.save(&mut saved, &[]).unwrap();
        let mut session = session.sibling();
        session.restore(&mut &saved[..]).unwrap();
        session.eval(&[5, 6]).unwrap();
        assert!(scores(&mut session, 9, 4).0.is_empty(), "{kind}");
        let start = session.start();
        assert!(start.is_none_or(|start| !session.go_on_from(&start, 8)));
        session.clear();
        session.eval(&text[..9]).unwrap();
        same(&mut session, &text[..9], 9, "read again");
    }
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
    // Kinds of DFlash that are not run.
    for (name, dims) in [
        ("markov_w1.weight", [8, VOCAB as u64]),
        ("selector_hidden.weight", [D as u64, 8]),
    ] {
        let mut file = start("dflash", D, 2, 6);
        let zeros = vec![0.0; (dims[0] * dims[1]) as usize];
        file.builder.tensor_f32(name, &dims, &zeros);
        let error = Model::from_bytes(file.build()).err().unwrap().to_string();
        assert!(error.contains("DFlash with"), "{error}");
    }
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
