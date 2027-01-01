//! Models on the GPU against the same models on the CPU.
//!
//! They run on the device that `SMALLM_TEST_GPU` numbers.

mod adapters;
mod hybrids;
mod long;
mod scores;
mod small;

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::record::FEW;
use super::{Devices, Ready, plan};
use crate::error::Error;
use crate::gguf::Gguf;
use crate::gpu::{self, DeviceChoice, DeviceInfo, DeviceKind, Feature};
use crate::kernels;
use crate::media::{File, Projector, prompt_of};
use crate::model::rope::RopeTables;
use crate::model::tests::unusual;
use crate::model::{
    CacheType, Embedder, Input, Layout, Media, Model, Pooling, Prompt, Session, SessionConfig,
};
use crate::tensor::TensorType;
use crate::testing::{Rng, TinyModel};

/// The device to test on.
fn device() -> Option<DeviceInfo> {
    gpu::test_device(0)
}

fn session(model: &Arc<Model>, batch: usize, device: Option<DeviceInfo>) -> Session {
    session_with(model, batch, device, CacheType::F16)
}

fn session_with(
    model: &Arc<Model>,
    batch: usize,
    device: Option<DeviceInfo>,
    cache: CacheType,
) -> Session {
    let config = SessionConfig {
        n_ctx: 2048,
        threads: 2,
        batch,
        kernels: Some(kernels::exact()),
        cache,
        device: match device {
            Some(info) => DeviceChoice::Devices(vec![info]),
            None => DeviceChoice::Cpu,
        },
        ..Default::default()
    };
    Session::new(Arc::clone(model), config).expect("a session")
}

/// A small model to test: one that `testing.rs` writes, or one of the
/// models with parts of their own that `model/tests/unusual.rs` writes.
enum Tiny {
    Model(Box<TinyModel>),
    Unusual(&'static str, TensorType),
}

impl Tiny {
    fn build(&self) -> Vec<u8> {
        match self {
            Tiny::Model(tiny) => tiny.build(),
            Tiny::Unusual(name, ty) => unusual::file(name, *ty).expect("a model of unusual.rs"),
        }
    }
}

/// The models with parts of their own that run on GPUs.
const UNUSUAL: [&str; 2] = ["plamo2", "minimax-01"];

#[test]
fn a_guess_takes_the_rows_that_have_their_shaders() {
    let ready = Ready::new();
    assert_eq!((ready.most(1), ready.wanted()), (1, None));
    assert_eq!((ready.most(5), ready.wanted()), (1, Some(5)));
    ready.settle(5, Ok(false));
    assert_eq!((ready.most(1), ready.wanted()), (1, Some(5)));
    ready.settle(5, Ok(true));
    assert_eq!((ready.most(5), ready.wanted()), (5, None));
    // Fewer rows have shaders of their own.
    assert_eq!((ready.most(4), ready.wanted()), (1, Some(4)));
    assert_eq!((ready.most(FEW), ready.wanted()), (5, Some(FEW)));
    // What arrives leaves alone what is wanted since.
    assert_eq!((ready.most(3), ready.wanted()), (1, Some(3)));
    ready.settle(4, Ok(true));
    assert_eq!((ready.most(4), ready.wanted()), (4, Some(3)));
    assert_eq!((ready.most(FEW), ready.wanted()), (5, Some(FEW)));
    // Where there can be none, batches stay smaller.
    ready.settle(FEW, Err(Error::invalid("no shader")));
    assert_eq!((ready.most(FEW), ready.wanted()), (5, Some(FEW - 1)));
    ready.settle(FEW - 1, Ok(true));
    assert_eq!((ready.most(FEW), ready.wanted()), (FEW - 1, None));
}

#[test]
fn a_card_has_room_for_a_model_or_not() {
    // Nothing runs here, so there need not be such a card.
    let model = plain("llama");
    let rope = RopeTables::new(model.config(), None);
    let has_room = |available: u64, wanted: Option<usize>, margin: u64| {
        let card = DeviceInfo {
            backend: "Vulkan",
            index: 0,
            name: "a card".to_string(),
            kind: DeviceKind::Card,
            memory: 8 << 30,
            available,
        };
        let wanted = plan::Wanted {
            layers: wanted,
            n_ctx: 2048,
            batch: 64,
            cache: CacheType::F16,
        };
        plan::has_room(&model, &[card], wanted, &rope, margin).unwrap()
    };
    let all = model.config().n_layer;
    for wanted in [None, Some(1), Some(all)] {
        let mut sizes = (0..8 << 10).map(|megabytes| megabytes << 20);
        let least = sizes.find(|&size| has_room(size, wanted, 0));
        let least = least.expect("8 GB are enough");
        // A twentieth of the card stays free for others.
        assert!(least > (8 << 30) / 20, "{wanted:?}: {least}");
        // A margin counts as if so much less were free.
        let margin = 100 << 20;
        assert!(!has_room(least + margin - (1 << 20), wanted, margin));
        assert!(has_room(least + margin, wanted, margin));
    }
}

/// A batch of guesses that may run waits for no shader, and its logits are those
/// of single tokens.
#[test]
#[ignore = "needs a GPU"]
fn batches_of_guesses_do_not_wait_for_shaders() {
    let Some(info) = device() else { return };
    for arch in ["llama", "qwen3moe", "lfm2", "gemma3n"] {
        let bytes = TinyModel::new(arch, TensorType::Q4K).build();
        let model = Arc::new(Model::from_gguf(Gguf::from_bytes(bytes).unwrap()).unwrap());
        let mut session = session(&model, 64, Some(info.clone()));
        let waited = |session: &Session| {
            let look = |devices: &Devices| devices.runners[0].waited_for();
            session.on_devices(look).expect("a GPU")
        };
        session.eval(&[1, 2, 3, 4, 5]).unwrap();
        let mut rng = Rng(5);
        let mut next = || 3 + (rng.next() % 30) as u32;
        for rows in 2..=FEW.min(session.max_rows()) {
            let kept = session.tokens().len();
            let begun = Instant::now();
            while session.ready_rows(rows) < rows {
                let waits = begun.elapsed();
                assert!(waits < Duration::from_secs(60), "{arch}, {rows} rows");
                session.eval(&[next()]).unwrap();
                session.truncate(kept);
            }
            let before = waited(&session);
            let tokens: Vec<u32> = (0..rows).map(|_| next()).collect();
            session.eval_rows(&tokens).unwrap();
            assert_eq!(waited(&session), before, "{arch}, {rows} rows");
            let together: Vec<Vec<f32>> = (0..rows)
                .map(|row| session.row_logits(row).to_vec())
                .collect();
            session.truncate(kept);
            for (token, together) in tokens.iter().zip(&together) {
                session.eval(&[*token]).unwrap();
                assert!(session.logits() == together, "{arch}, {rows} rows");
            }
        }
    }
}

/// Small models of every architecture, in variants.
fn models() -> Vec<(String, Tiny)> {
    let mut models = Vec::new();
    let archs = [
        "llama",
        "qwen2",
        "qwen3",
        "aion",
        "gemma3",
        "smollm3",
        "gemma2",
        "phi3",
        "phi2",
        "gemma",
        "olmo",
        "olmo2",
        "exaone4",
        "mistral3",
        "glm4",
        "hunyuan-dense",
        "command-r",
        "cohere2",
        "stablelm",
        "gptneox",
        "gptj",
        "gpt2",
        "starcoder2",
        "nemotron",
        "arcee",
        "apertus",
        "spark2_5",
        "granite",
        "llama4",
        "afmoe",
        "lfm2",
        "lfm3",
        "gemma4",
        "gemma3n",
        "qwen2moe",
        "qwen3moe",
        "granitemoe",
        "olmoe",
        "gpt-oss",
        "lfm2moe",
        "deepseek",
        "kolibri1",
        "bloom",
        "mpt",
        "jais",
        "refact",
        "bitnet",
        "qwen35",
        "qwen35moe",
        "qwen3next",
        "granitehybrid",
        "falcon-h1",
        "nemotron_h",
        "mamba2",
        "mamba",
        "jamba",
    ];
    for arch in archs {
        // Gemma 3n's streams amplify rounding in a small model of floats a
        // hundredfold: there the CPU's own kernels move the logits by 0.0014
        // from exact ones, and by 0.29 with wider heads. Rows of 256 random
        // weights of Q4_K do not do that, and it is tested with those.
        let ty = match arch {
            "gemma3n" => TensorType::Q4K,
            _ => TensorType::F32,
        };
        let plain = TinyModel::new(arch, ty);
        let mut windowed = plain.clone();
        windowed.window = 20;
        models.push((arch.to_string(), Tiny::Model(Box::new(plain.clone()))));
        models.push((
            format!("{arch} with windows"),
            Tiny::Model(Box::new(windowed)),
        ));
        for ty in [
            TensorType::Q8_0,
            TensorType::Q4K,
            TensorType::Mxfp4,
            TensorType::F8E4M3,
        ] {
            if arch == "gemma3n" {
                break;
            }
            // Random weights of this format are so large that projections of
            // a hidden state without a norm leave what half floats can hold,
            // as Gemma 4's gates of the inputs of layers are. Its hidden state
            // stays below 1300 in Gemma 4 E2B. So do the products of three
            // projections in LFM's convolutions, which stay below a thousand
            // in the released models, and the gated outputs of Mamba 1's
            // scans, which reach 4e7 here and stay below 250 in Mamba 370M.
            let large = matches!(
                arch,
                "olmo2" | "exaone4" | "lfm2" | "lfm3" | "lfm2moe" | "mamba" | "jamba" | "gemma4"
            );
            if ty == TensorType::Q4K && large {
                continue;
            }
            // Cards get 8-bit floats times the factors of their rows, rounded
            // to 16 bits. That swaps two experts of almost the same score in
            // the first token of this gpt-oss.
            if ty == TensorType::F8E4M3 && arch == "gpt-oss" {
                continue;
            }
            // MXFP4 is found in experts, and in a few plain models.
            let experts = [
                "llama4",
                "qwen2moe",
                "qwen3moe",
                "granitemoe",
                "olmoe",
                "gpt-oss",
            ];
            let rare = matches!(ty, TensorType::Mxfp4 | TensorType::F8E4M3);
            if rare && arch != "llama" && !experts.contains(&arch) {
                continue;
            }
            let tiny = TinyModel::new(arch, ty);
            models.push((format!("{arch} {ty:?}"), Tiny::Model(Box::new(tiny))));
        }
        for head in [16, 32, 48, 64, 96, 128, 256, 512] {
            let mut heads = plain.clone();
            heads.key_length = head;
            models.push((
                format!("{arch} with heads of {head}"),
                Tiny::Model(Box::new(heads)),
            ));
        }
    }
    // Latent attention (DeepSeek V2): as it is, with compressed queries and
    // V3's choice of experts, and with values wider than the keys' part
    // that does not rotate.
    for ty in [TensorType::F32, TensorType::Q8_0, TensorType::Q4K] {
        let latent = latent(ty);
        let mut v3 = latent.clone();
        v3.q_rank = latent.n_embd;
        v3.gating = 2;
        v3.choice_bias = true;
        v3.expert_groups = 4;
        v3.groups_used = 2;
        v3.expert_norm = Some(true);
        v3.expert_scale = 2.5;
        let mut wide = latent.clone();
        wide.value_dims = 2 * latent.nope_dims;
        // Older files have the up-projection in one tensor.
        let mut older = latent.clone();
        older.split_kv_b = false;
        for (name, tiny) in [
            ("deepseek2", latent),
            ("deepseek3", v3),
            ("deepseek2 wide", wide),
            ("deepseek2 older", older),
        ] {
            models.push((format!("{name} {ty:?}"), Tiny::Model(Box::new(tiny))));
        }
    }
    // DeepSeek V3's choice of experts: sigmoid scores with a bias, from the
    // two best of four groups, with normalized and scaled weights, around
    // attention of the usual kind.
    for ty in [TensorType::F32, TensorType::Q8_0] {
        let mut grouped = TinyModel::new("deepseek", ty);
        grouped.gating = 2;
        grouped.choice_bias = true;
        grouped.expert_groups = 4;
        grouped.groups_used = 2;
        grouped.expert_norm = Some(true);
        grouped.expert_scale = 2.5;
        models.push((
            format!("deepseek in groups {ty:?}"),
            Tiny::Model(Box::new(grouped)),
        ));
    }
    // Falcon Mamba: Mamba 1 blocks whose time steps, B and C have norms
    // without gains.
    for ty in [TensorType::F32, TensorType::Q8_0] {
        let mut falcon = TinyModel::new("mamba", ty);
        falcon.ssm_norms = true;
        models.push((
            format!("falcon mamba {ty:?}"),
            Tiny::Model(Box::new(falcon)),
        ));
    }
    for name in UNUSUAL {
        for ty in [TensorType::F32, TensorType::Q8_0] {
            models.push((format!("{name} {ty:?}"), Tiny::Unusual(name, ty)));
        }
    }
    models
}

/// The largest difference between two sets of logits, as a part of their
/// spread.
fn difference(a: &[f32], b: &[f32]) -> f32 {
    let spread = a.iter().fold(0f32, |most, value| most.max(value.abs()));
    let most = a
        .iter()
        .zip(b)
        .fold(0f32, |most, (a, b)| most.max((a - b).abs()));
    match most.is_finite() && b.iter().all(|value| value.is_finite()) {
        true => most / spread.max(1e-6),
        false => f32::INFINITY,
    }
}

/// A session on the CPU with its fast kernels, which round as they may.
fn fast_session(model: &Arc<Model>) -> Session {
    let config = SessionConfig {
        n_ctx: 2048,
        batch: 64,
        device: DeviceChoice::Cpu,
        ..Default::default()
    };
    Session::new(Arc::clone(model), config).expect("a session")
}

/// How far a GPU's logits may be from `exact` ones. Some small models of
/// random weights amplify rounding: there the CPU's own fast kernels move
/// the logits far from exact ones (`fast`). Those are held to twice what the
/// CPU's kernels do, the others to 0.02.
fn allowed(exact: &[f32], fast: &[f32]) -> f32 {
    (2.0 * difference(exact, fast)).max(0.02)
}

/// A prompt leaves what it leaves in batches of the usual size when it is read in larger
/// ones, as it is while nobody else waits. So do prompts that are read for their last
/// hidden state, for all of them, or for the logits after each token.
#[test]
#[ignore = "needs a GPU"]
fn larger_batches_of_a_prompt_leave_the_same() {
    let Some(info) = device() else { return };
    for arch in ["llama", "qwen2moe", "granitehybrid", "gemma3", "phi3"] {
        for ty in [TensorType::F32, TensorType::Q8_0] {
            let model = TinyModel::new(arch, ty).build();
            let model = Arc::new(Model::from_bytes(model).unwrap());
            let tokens = random_tokens(&model, 5001);
            let read = |steady: bool| {
                let config = SessionConfig {
                    n_ctx: 8192,
                    steady,
                    kernels: Some(kernels::exact()),
                    device: DeviceChoice::Devices(vec![info.clone()]),
                    ..Default::default()
                };
                let mut session = Session::new(Arc::clone(&model), config).unwrap();
                let bytes = session.device_bytes();
                // How fast it reads is known after the first time.
                let mut all = Vec::new();
                for _ in 0..3 {
                    session.clear();
                    session.eval(&tokens).unwrap();
                    all.push(session.logits().to_vec());
                }
                session.clear();
                // The last batch of the first of these could be all of it.
                for count in [2048, 5001] {
                    let prompt = Prompt::from_tokens(tokens[..count].to_vec());
                    all.push(session.read_to_end(&prompt, 0).unwrap());
                }
                session.clear();
                let mut rows = Vec::new();
                let input = Input::Tokens(&tokens[..3000]);
                let each = |_: usize, row: &[f32]| rows.extend_from_slice(row);
                session.eval_hidden(input, each).unwrap();
                all.push(rows);
                session.clear();
                let mut rows = Vec::new();
                let each = |_: usize, row: &[f32]| rows.extend_from_slice(row);
                session.eval_each(&tokens[..1100], each).unwrap();
                all.push(rows);
                (all, bytes)
            };
            let ((usual, small), (larger, large)) = (read(true), read(false));
            let pairs = usual.iter().zip(&larger);
            let errors: Vec<f32> = pairs.map(|(a, b)| difference(a, b)).collect();
            println!("{arch} {ty:?} {errors:?}, {small:?} and {large:?} bytes");
            assert_eq!(usual[0], usual[2], "{arch} {ty:?}");
            assert!(
                errors.iter().all(|error| *error < 0.01),
                "{arch} {ty:?}: {errors:?}"
            );
            if info.kind == DeviceKind::Card {
                assert!(large > small, "{arch}: no room for larger batches");
            }
        }
    }
}

/// Decoders read many texts in one batch there, each as if it were alone.
#[test]
#[ignore = "needs a GPU"]
fn texts_of_one_batch_are_read_as_each_is_alone() {
    let Some(info) = device() else { return };
    // With windows that look back and both ways, in one part of the text or around
    // each token, slopes in the place of positions, learned ones, and experts.
    let archs = [
        "llama",
        "qwen2",
        "qwen3",
        "gemma3",
        "gpt-oss",
        "llama4",
        "gpt2",
        "bloom",
        "gemma-embedding",
        "gemma-embedding2",
        "eurobert",
        "neo-bert",
        "modern-bert",
        "llama-embed",
    ];
    // A few rows, many, and texts that go from one page of the cache to the next.
    let lists: [&[usize]; 4] = [
        &[3, 2],
        &[9, 1, 4, 33, 17, 2, 64, 5, 80, 12],
        &[200, 100, 7, 150, 30],
        &[300, 1, 211, 250, 262, 500],
    ];
    for arch in archs {
        for ty in [TensorType::F16, TensorType::Q8_0, TensorType::Q4K] {
            let mut tiny = TinyModel::new(arch, ty);
            // Rounding can make a small router choose other experts, unless it takes
            // all of them.
            tiny.experts_used = tiny.experts;
            let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
            let with = |kernels: &'static kernels::Kernels, on_card: bool| {
                let config = SessionConfig {
                    threads: 2,
                    kernels: Some(kernels),
                    device: match on_card {
                        true => DeviceChoice::Devices(vec![info.clone()]),
                        false => DeviceChoice::Cpu,
                    },
                    ..Default::default()
                };
                Embedder::with_config(Arc::clone(&model), &config, Pooling::Mean).unwrap()
            };
            let mut card = with(kernels::best(), true);
            assert!(
                !card.places().is_empty(),
                "{arch} {ty:?} is not on the card"
            );
            let mut exact = with(kernels::exact(), false);
            let mut fast = with(kernels::best(), false);
            let all = random_tokens(&model, 601);
            for list in lists {
                let text = |(number, &len): (usize, &usize)| -> Vec<u32> {
                    let at = |index: usize| all[(41 * number + index) % all.len()];
                    (0..len).map(at).collect()
                };
                let texts: Vec<Vec<u32>> = list.iter().enumerate().map(text).collect();
                let got = card.embed_all(&texts).unwrap();
                for (text, got) in texts.iter().zip(&got) {
                    let expected = exact.embed(text).unwrap();
                    // Some amplify rounding. What a text should not see changes it by
                    // far more than this.
                    let limit = allowed(&expected, &fast.embed(text).unwrap()).max(0.05);
                    let error = difference(&expected, got);
                    let what = (arch, ty, list, text.len());
                    assert!(error < limit, "{what:?}: {error} of {limit}");
                }
            }
        }
    }
}

/// Random tokens of a model.
fn random_tokens(model: &Model, count: usize) -> Vec<u32> {
    let mut rng = Rng(7);
    let vocab = model.config().n_vocab as u64;
    (0..count).map(|_| (rng.next() % vocab) as u32).collect()
}

/// A small model of latent attention (DeepSeek V2) whose shapes the GPU
/// takes: its up-projection in two tensors, as newer files have it, and
/// heads that are whole groups of 32. Q4_K's rows are wide enough as they
/// are.
fn latent(ty: TensorType) -> TinyModel {
    let mut latent = TinyModel::new("deepseek2", ty);
    latent.split_kv_b = true;
    if ty != TensorType::Q4K {
        latent.n_embd = 128;
        latent.n_ff = 128;
        latent.kv_rank = 128;
        latent.nope_dims = 32;
        latent.rope_dims = 16;
        latent.value_dims = 32;
    }
    latent
}

/// A plain model, whose blocks the GPU knows.
fn plain(arch: &'static str) -> Arc<Model> {
    let tiny = TinyModel::new(arch, TensorType::F32);
    Arc::new(Model::from_bytes(tiny.build()).unwrap())
}

/// Guesses, and the steps of several conversations at once, have the logits of single
/// tokens to the last bit.
#[test]
#[ignore = "needs a GPU"]
fn a_few_rows_are_those_of_single_tokens() {
    let Some(info) = device() else { return };
    let mut models = Vec::new();
    for arch in [
        "llama", "qwen3", "gemma2", "phi2", "olmo2", "glm4", "gptneox", "spark2_5",
    ] {
        models.extend([TensorType::F32, TensorType::Q8_0].map(|ty| (TinyModel::new(arch, ty), ty)));
    }
    // Networks so wide that subgroups share out the columns of their last projection.
    for arch in ["llama", "gemma2", "phi2"] {
        for n_ff in [2048, 3072, 8448] {
            for ty in [TensorType::Q8_0, TensorType::Q4K] {
                let mut tiny = TinyModel::new(arch, ty);
                tiny.n_ff = n_ff;
                models.push((tiny, ty));
            }
        }
    }
    for (tiny, ty) in models {
        let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
        let tokens = random_tokens(&model, 40);
        let mut one = session(&model, 64, Some(info.clone()));
        let mut several = session(&model, 64, Some(info.clone()));
        one.eval(&tokens[..20]).unwrap();
        several.eval(&tokens[..20]).unwrap();
        let mut rest = &tokens[20..];
        for rows in [2, 3, 4, 5, 6].map(|rows| several.max_rows().min(rows)) {
            let (guesses, later) = rest.split_at(rows);
            rest = later;
            several.eval_rows(guesses).unwrap();
            for (row, &token) in guesses.iter().enumerate() {
                one.eval(&[token]).unwrap();
                assert!(
                    one.logits() == several.row_logits(row),
                    "{} {ty:?}, a network of {}: row {row} of {rows} differs by {}",
                    tiny.arch,
                    tiny.n_ff,
                    difference(one.logits(), several.row_logits(row))
                );
            }
        }
    }
}

/// Rows need not be whole groups of 32 wide. Products read whole groups all the same, and
/// what nobody has written is no number in tests.
#[test]
#[ignore = "needs a GPU"]
fn rows_may_end_within_a_group() {
    let Some(info) = device() else { return };
    let mut models = Vec::new();
    for arch in [
        "llama",
        "gemma2",
        "phi2",
        "gptneox",
        "gpt2",
        "olmo2",
        "qwen2moe",
        "mamba",
        "lfm2",
        "falcon-h1",
        "gpt-oss",
    ] {
        // The width of a row, of a head, and of the network.
        for (n_embd, head, n_ff) in [
            (64, 16, 304),
            (64, 16, 310),
            (64, 16, 144),
            (64, 12, 64),
            (80, 20, 64),
            (72, 18, 300),
            (300, 76, 1200),
        ] {
            let mut tiny = TinyModel::new(arch, TensorType::F16);
            (tiny.n_embd, tiny.key_length, tiny.n_ff) = (n_embd, head, n_ff);
            models.push((format!("{arch} {n_embd}, {head}, {n_ff}"), tiny));
        }
    }
    // The queries of latent attention, compressed to such a width.
    let mut tiny = latent(TensorType::F16);
    tiny.q_rank = 48;
    models.push(("deepseek2".to_string(), tiny));

    let mut bad = Vec::new();
    for (name, tiny) in models {
        let Ok(model) = Model::from_bytes(tiny.build()) else {
            println!("{name}: no such model");
            continue;
        };
        let model = Arc::new(model);
        let config = SessionConfig {
            n_ctx: 2048,
            batch: 64,
            device: DeviceChoice::Devices(vec![info.clone()]),
            ..Default::default()
        };
        if let Err(error) = Session::new(Arc::clone(&model), config) {
            println!("{name}: {error}");
            continue;
        }
        let tokens = random_tokens(&model, 110);
        let mut cpu = session(&model, 64, None);
        let mut card = session(&model, 64, Some(info.clone()));
        // Many rows, a few, and one alone, each behind others.
        let mut errors = Vec::new();
        let mut rest = &tokens[..];
        for count in [40, 1, 5, 1, 63] {
            let (now, later) = rest.split_at(count);
            rest = later;
            cpu.eval(now).unwrap();
            card.eval(now).unwrap();
            errors.push(difference(cpu.logits(), card.logits()));
        }
        println!("{name}: {errors:.5?}");
        if errors.iter().any(|error| *error > 0.05) {
            bad.push(name);
        }
    }
    assert!(bad.is_empty(), "differ: {bad:?}");
}

/// Says that `top`, logits of which only the most likely tokens' were
/// wanted, has those of `all` for them, and negative infinity for the rest,
/// none of which is more likely.
fn has_the_top_of(name: &str, all: &[f32], top: &[f32]) {
    let kept: Vec<usize> = (0..top.len())
        .filter(|&token| top[token].is_finite())
        .collect();
    let finite = all.iter().filter(|logit| logit.is_finite()).count();
    assert_eq!(kept.len(), finite.min(128), "{name}: tokens kept");
    let lowest = kept
        .iter()
        .map(|&token| all[token])
        .fold(f32::INFINITY, f32::min);
    for (token, (&all, &top)) in all.iter().zip(top).enumerate() {
        match top.is_finite() {
            true => assert_eq!(all, top, "{name}: token {token}"),
            false => assert!(all <= lowest, "{name}: token {token} at {all} was left out"),
        }
    }
}

/// Steps that need only the most likely tokens get the logits that steps
/// of all of them get, for those tokens, alone and in steps of several
/// conversations at once.
#[test]
#[ignore = "needs a GPU"]
fn the_most_likely_tokens_keep_their_logits() {
    let Some(info) = device() else { return };
    if !gpu::has(&info, Feature::Top) {
        return;
    }
    for arch in [
        "llama",
        "qwen3",
        "gemma2",
        "phi3",
        "granitehybrid",
        "lfm2moe",
    ] {
        let model =
            Arc::new(Model::from_bytes(TinyModel::new(arch, TensorType::Q8_0).build()).unwrap());
        let tokens = random_tokens(&model, 32);
        let mut all = session(&model, 64, Some(info.clone()));
        let mut top = session(&model, 64, Some(info.clone()));
        all.eval(&tokens[..20]).unwrap();
        top.eval(&tokens[..20]).unwrap();
        for &token in &tokens[20..] {
            all.eval(&[token]).unwrap();
            top.eval_top(&[token], Some(1)).unwrap();
            has_the_top_of(arch, all.logits(), top.logits());
        }
        // A step that does not ask for them has all.
        all.eval(&[tokens[0]]).unwrap();
        top.eval(&[tokens[0]]).unwrap();
        assert!(
            all.logits() == top.logits(),
            "{arch}: all logits after a plain step"
        );
    }
    // Conversations that step together.
    let model = plain("llama");
    let tokens = random_tokens(&model, 40);
    let first = session(&model, 64, Some(info.clone()));
    let sessions: Vec<Session> = (0..3).map(|_| first.sibling()).collect();
    std::thread::scope(|scope| {
        for (index, mut session) in sessions.into_iter().enumerate() {
            let (model, tokens, info) = (&model, &tokens, info.clone());
            scope.spawn(move || {
                let mut alone = super::tests::session(model, 64, Some(info));
                let prompt = &tokens[index..index + 12];
                session.eval(prompt).unwrap();
                alone.eval(prompt).unwrap();
                for &token in &tokens[index + 12..index + 24] {
                    session.eval_top(&[token], Some(40)).unwrap();
                    alone.eval(&[token]).unwrap();
                    has_the_top_of("llama, together", alone.logits(), session.logits());
                }
            });
        }
    });
}

#[test]
#[ignore = "needs a GPU"]
fn conversations_do_not_change_each_other() {
    let Some(info) = device() else { return };
    let model = plain("llama");
    let tokens = random_tokens(&model, 60);
    let first = session(&model, 64, Some(info.clone()));
    // Each alone.
    let expected: Vec<Vec<f32>> = (0..4)
        .map(|index| {
            let mut alone = session(&model, 64, Some(info.clone()));
            alone.eval(&tokens[index..index + 17]).unwrap();
            let next = tokens[index + 17..index + 25].iter();
            next.for_each(|&token| alone.eval(&[token]).unwrap());
            alone.logits().to_vec()
        })
        .collect();
    // All at the same time.
    let sessions: Vec<Session> = (0..4).map(|_| first.sibling()).collect();
    let got: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let threads: Vec<_> = sessions
            .into_iter()
            .enumerate()
            .map(|(index, mut session)| {
                let tokens = &tokens;
                scope.spawn(move || {
                    session.eval(&tokens[index..index + 17]).unwrap();
                    let next = tokens[index + 17..index + 25].iter();
                    next.for_each(|&token| session.eval(&[token]).unwrap());
                    session.logits().to_vec()
                })
            })
            .collect();
        let threads = threads.into_iter();
        threads.map(|thread| thread.join().unwrap()).collect()
    });
    for (index, (got, expected)) in got.iter().zip(&expected).enumerate() {
        assert!(got == expected, "conversation {index}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn contexts_are_cut_back_shared_and_moved() {
    let Some(info) = device() else { return };
    for arch in ["llama", "gemma2", "deepseek2"] {
        // A backend without latent attention refuses it (Metal, so far).
        if arch == "deepseek2" && !gpu::has(&info, Feature::Latent) {
            continue;
        }
        let mut tiny = match arch {
            // Latent attention keeps keys only.
            "deepseek2" => latent(TensorType::F32),
            arch => TinyModel::new(arch, TensorType::F32),
        };
        tiny.window = if arch == "gemma2" { 40 } else { 0 };
        let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
        let tokens = random_tokens(&model, 700);
        let mut whole = session(&model, 64, Some(info.clone()));
        whole.eval(&tokens[..600]).unwrap();
        let expected = whole.logits().to_vec();

        // Cut back, and go on.
        let mut cut = session(&model, 64, Some(info.clone()));
        cut.eval(&tokens[..590]).unwrap();
        cut.eval(&tokens[620..700]).unwrap();
        cut.truncate(590);
        cut.eval(&tokens[590..600]).unwrap();
        assert!(
            difference(&expected, cut.logits()) < 1e-3,
            "{arch}: cut back"
        );

        // A start that is shared, and then written to by both.
        if let Some(start) = whole.start() {
            let mut sibling = whole.sibling();
            assert!(sibling.go_on_from(&start, 512));
            sibling.eval(&tokens[512..600]).unwrap();
            assert!(
                difference(&expected, sibling.logits()) < 1e-3,
                "{arch}: start"
            );
            let mut other = whole.sibling();
            assert!(other.go_on_from(&start, 300));
            other.eval(&tokens[300..600]).unwrap();
            assert!(
                difference(&expected, other.logits()) < 1e-3,
                "{arch}: shorter start"
            );
            whole.truncate(500);
            whole.eval(&tokens[500..600]).unwrap();
            assert!(
                difference(&expected, whole.logits()) < 1e-3,
                "{arch}: the first"
            );
        }

        // A context that slides reads the rest again.
        let mut slid = session(&model, 64, Some(info.clone()));
        slid.eval(&tokens[..300]).unwrap();
        slid.shift(50, 100);
        assert_eq!(slid.tokens().len(), 200);
        slid.eval(&tokens[300..340]).unwrap();
        let mut again = session(&model, 64, Some(info.clone()));
        again.eval(&tokens[..50]).unwrap();
        again.eval(&tokens[150..340]).unwrap();
        // What is read again comes in other batches, which round otherwise,
        // and the choice of experts makes more of that.
        let most = if arch == "deepseek2" { 5e-3 } else { 1e-3 };
        let off = difference(again.logits(), slid.logits());
        assert!(off < most, "{arch}: slid, off by {off}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn every_kind_of_result_is_that_of_the_cpu() {
    let Some(info) = device() else { return };
    for arch in ["llama", "gemma2"] {
        let model = plain(arch);
        let tokens = random_tokens(&model, 100);
        let mut cpu = session(&model, 64, None);
        let mut on_gpu = session(&model, 64, Some(info.clone()));
        let mut expected = Vec::new();
        cpu.eval_each(&tokens, |row, logits| expected.push((row, logits.to_vec())))
            .unwrap();
        let mut at = 0;
        on_gpu
            .eval_each(&tokens, |row, logits| {
                assert_eq!(row, expected[at].0);
                let off = difference(&expected[at].1, logits);
                assert!(off < 0.01, "{arch}: logits of row {row} are off by {off}");
                at += 1;
            })
            .unwrap();
        assert_eq!(at, 100);
        on_gpu.clear();
        let some = [3, 4, 5, 40, 77];
        let mut seen = Vec::new();
        on_gpu
            .eval_some(&tokens, &some, |row, logits| {
                assert!(
                    difference(&expected[row].1, logits) < 0.01,
                    "{arch}: row {row}"
                );
                seen.push(row);
            })
            .unwrap();
        assert_eq!(seen, some);
        cpu.clear();
        on_gpu.clear();
        let mut hidden = Vec::new();
        cpu.eval_hidden(Input::Tokens(&tokens), |_, row| hidden.push(row.to_vec()))
            .unwrap();
        on_gpu
            .eval_hidden(Input::Tokens(&tokens), |row, got| {
                let off = difference(&hidden[row], got);
                assert!(
                    off < 0.01,
                    "{arch}: the hidden state of row {row} is off by {off}"
                );
            })
            .unwrap();
    }
}

#[test]
#[ignore = "needs a GPU"]
fn contexts_are_saved_and_loaded() {
    let Some(info) = device() else { return };
    for arch in ["llama", "gemma2", "deepseek2"] {
        // A backend without latent attention refuses it (Metal, so far).
        if arch == "deepseek2" && !gpu::has(&info, Feature::Latent) {
            continue;
        }
        let mut tiny = match arch {
            // Latent attention keeps keys only.
            "deepseek2" => latent(TensorType::F32),
            arch => TinyModel::new(arch, TensorType::F32),
        };
        tiny.window = if arch == "gemma2" { 40 } else { 0 };
        let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
        let tokens = random_tokens(&model, 620);
        let mut whole = session(&model, 64, Some(info.clone()));
        whole.eval(&tokens[..600]).unwrap();
        let mut saved = Vec::new();
        whole.save(&mut saved, b"").unwrap();
        whole.eval(&tokens[600..]).unwrap();
        // It can go on there, and on the CPU.
        for device in [Some(info.clone()), None] {
            let mut other = session(&model, 64, device);
            other.restore(&mut &saved[..]).unwrap();
            other.eval(&tokens[600..]).unwrap();
            let off = difference(whole.logits(), other.logits());
            assert!(off < 0.01, "{arch}: off by {off}");
        }
        // And what the CPU saves can go on there.
        let mut cpu = session(&model, 64, None);
        cpu.eval(&tokens[..600]).unwrap();
        let mut saved = Vec::new();
        cpu.save(&mut saved, b"").unwrap();
        let mut other = session(&model, 64, Some(info.clone()));
        other.restore(&mut &saved[..]).unwrap();
        other.eval(&tokens[600..]).unwrap();
        assert!(
            difference(whole.logits(), other.logits()) < 0.01,
            "{arch}: from the CPU"
        );
    }
}

/// What is kept of a context in parts comes back on the same device to the last
/// bit, and goes on elsewhere too.
#[test]
#[ignore = "needs a GPU"]
fn contexts_come_back_from_their_parts() {
    let Some(info) = device() else { return };
    let part = |session: &Session, since: usize| {
        let mut part = Vec::new();
        let sum = session.save_part(since, b"", &mut part).unwrap();
        part.extend(sum.to_le_bytes());
        part
    };
    for arch in ["llama", "gemma2", "deepseek2", "lfm2", "granitehybrid"] {
        if arch == "deepseek2" && !gpu::has(&info, Feature::Latent) {
            continue;
        }
        let mut tiny = match arch {
            "deepseek2" => latent(TensorType::F32),
            arch => TinyModel::new(arch, TensorType::F32),
        };
        if arch == "gemma2" {
            tiny.window = 40;
        }
        let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
        let tokens = random_tokens(&model, 640);
        let gpu = || Some(info.clone());
        for (from, to) in [(gpu(), gpu()), (gpu(), None), (None, gpu())] {
            let same = from.is_some() && to.is_some();
            let what = format!("{arch}, on a GPU {} and {}", from.is_some(), to.is_some());
            let mut first = session(&model, 64, from);
            let mut other = session(&model, 64, to);
            // Within a tile of 16 rows, within a page of 256, and on the edges.
            let mut since = 0;
            for end in [5, 64, 250, 256, 300, 513, 600, 601, 607] {
                first.eval(&tokens[since..end]).unwrap();
                let part = part(&first, since);
                other.restore_part(&mut &part[..]).unwrap();
                since = end;
            }
            other.catch_up();
            for step in [&tokens[607..608], &tokens[608..609], &tokens[609..]] {
                first.eval(step).unwrap();
                other.eval(step).unwrap();
                let off = difference(first.logits(), other.logits());
                let most = if same { 0.0 } else { 0.01 };
                assert!(off <= most, "{what}: off by {off}");
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn layers_may_be_split_between_devices() {
    let Some(mut info) = device() else { return };
    // The same device twice, unless a second one is named.
    let mut other = gpu::test_device(1).unwrap_or_else(|| info.clone());
    // Each gets as many layers as it has room for. Here both have the same,
    // whatever else runs on them.
    for info in [&mut info, &mut other] {
        (info.memory, info.available) = (4 << 30, 4 << 30);
    }
    for arch in ["llama", "gemma2", "gpt2"] {
        let model = plain(arch);
        let tokens = random_tokens(&model, 90);
        let mut cpu = session(&model, 64, None);
        cpu.eval(&tokens).unwrap();
        for (devices, layers) in [
            (vec![info.clone()], Some(1)),
            (vec![info.clone(), other.clone()], Some(2)),
        ] {
            let count = devices.len();
            let config = SessionConfig {
                n_ctx: 2048,
                batch: 64,
                kernels: Some(kernels::exact()),
                device: DeviceChoice::Devices(devices),
                gpu_layers: layers,
                ..Default::default()
            };
            let mut split = Session::new(Arc::clone(&model), config).unwrap();
            assert_eq!(split.places().len(), count, "{arch}");
            split.eval(&tokens[..80]).unwrap();
            for &token in &tokens[80..] {
                split.eval(&[token]).unwrap();
            }
            let off = difference(cpu.logits(), split.logits());
            assert!(off < 0.01, "{arch}: {count} devices are off by {off}");
        }
    }
}

/// Rows of floats take the place of the embeddings of some tokens, as those
/// of images and sounds do, also where the GPU makes embeddings itself.
#[test]
#[ignore = "needs a GPU"]
fn rows_take_the_place_of_embeddings() {
    let Some(info) = device() else { return };
    // A backend without rows in the places of embeddings refuses it (Metal, so far).
    if !gpu::has(&info, Feature::Embeddings) {
        return;
    }
    let models = [
        ("llama", TensorType::F32),
        ("gemma4", TensorType::F32),
        ("gemma3n", TensorType::Q4K),
        ("granitehybrid", TensorType::F32),
    ];
    for (arch, ty) in models {
        for tied in [false, true] {
            let mut tiny = TinyModel::new(arch, ty);
            tiny.tied = tied;
            // The first seed's tied Gemma 3n has an activation of 82,000 for
            // the input of its first layer at one token, more than half
            // floats hold, as tiny Gemma 4 of Q4_K has. The released models
            // stay far below that.
            if arch == "gemma3n" {
                tiny.seed = 2;
            }
            let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
            let tokens = random_tokens(&model, 60);
            let rows = Rng(11).floats(20 * model.config().n_embd, -1.0, 1.0);
            let run = |session: &mut Session| {
                session.eval(&tokens[..20]).unwrap();
                session.eval_embeddings(&rows).unwrap();
                session.eval(&tokens[20..]).unwrap();
                session.logits().to_vec()
            };
            let expected = run(&mut session(&model, 64, None));
            let fast = run(&mut fast_session(&model));
            // Tiny Gemma 3n amplifies rounding by amounts that differ between
            // cards. In batches of 64 its logits were off by 0.14 untied and
            // 0.10 tied on an RTX 5060 Ti, and by 0.03 and 0.14 on an RTX
            // 3060. The CPU's fast kernels move them by 0.05 to 0.07, and
            // single rows are off by 0.001 to 0.03. It is held to four times
            // the CPU's drift.
            let most = match arch {
                "gemma3n" => 2.0 * allowed(&expected, &fast),
                _ => allowed(&expected, &fast),
            };
            for batch in [1, 5, 64] {
                let mut on_gpu = session(&model, batch, Some(info.clone()));
                assert_eq!(on_gpu.places().len(), 1, "{arch} runs on the GPU");
                let off = difference(&expected, &run(&mut on_gpu));
                let name = if tied { "tied" } else { "apart" };
                assert!(
                    off < most,
                    "{arch}, {name}, batches of {batch}: off by {off}"
                );
            }
        }
    }
}

/// Media runs on GPUs: rows placed on a grid, which take fewer positions
/// than rows in a model that rotates by the place in an image, rows with more
/// for the output of deepstack blocks, and rows that see each other both ways.
/// Those take a batch at least as large as they are.
#[test]
#[ignore = "needs a GPU"]
fn media_runs_on_gpus() {
    let Some(info) = device() else { return };
    // A backend without rows in the places of embeddings refuses it (Metal, so far).
    if !gpu::has(&info, Feature::Embeddings) {
        return;
    }
    let grid = Layout::Grid {
        width: 3,
        height: 2,
    };
    let models = [
        ("llama", true),
        ("gemma3", true),
        ("qwen2vl", true),
        ("qwen3vl", true),
        ("gemma4", false),
        ("lfm2", false),
    ];
    for (arch, attends) in models {
        let model =
            Arc::new(Model::from_bytes(TinyModel::new(arch, TensorType::F32).build()).unwrap());
        let width = model.config().media_width();
        let tokens = random_tokens(&model, 30);
        let ways: &[bool] = if attends { &[false, true] } else { &[false] };
        for &together in ways {
            let rows = Rng(5).floats(6 * width, -1.0, 1.0);
            let media = Media::new(rows, width, grid, 9).unwrap();
            let media = media.together(together);
            let mut prompt = Prompt::from_tokens(tokens[..10].to_vec());
            prompt.push_media(Arc::new(media));
            prompt.push_tokens(&tokens[10..20]);
            let run = |session: &mut Session| {
                session.eval_prompt(&prompt, 0).unwrap();
                for &token in &tokens[20..] {
                    session.eval(&[token]).unwrap();
                }
                session.logits().to_vec()
            };
            let expected = run(&mut session(&model, 64, None));
            for batch in [1, 5, 8, 64] {
                let mut on_gpu = session(&model, batch, Some(info.clone()));
                assert_eq!(on_gpu.places().len(), 1, "{arch} runs on the GPU");
                if together && batch < 6 {
                    assert!(on_gpu.eval_prompt(&prompt, 0).is_err());
                    continue;
                }
                let off = difference(&expected, &run(&mut on_gpu));
                assert!(
                    off < 0.02,
                    "{arch}, together {together}, batches of {batch}: off by {off}"
                );
            }
        }
    }
}

/// Blocks that add a part of each row of media to what they put out may run on
/// both sides of a session that is split between the CPU and a GPU.
#[test]
#[ignore = "needs a GPU"]
fn deepstack_blocks_may_be_split() {
    let Some(info) = device() else { return };
    // A backend without rows in the places of embeddings refuses it (Metal, so far).
    if !gpu::has(&info, Feature::Embeddings) {
        return;
    }
    let mut tiny = TinyModel::new("qwen3vl", TensorType::F32);
    tiny.n_layer = 4;
    tiny.numbers.push(("qwen3vl.n_deepstack_layers", 3));
    let model = Arc::new(Model::from_bytes(tiny.build()).unwrap());
    let (n_layer, width) = (model.config().n_layer, model.config().media_width());
    assert_eq!(width, 4 * model.config().n_embd);
    let tokens = random_tokens(&model, 30);
    let grid = Layout::Grid {
        width: 5,
        height: 4,
    };
    let rows = Rng(6).floats(20 * width, -1.0, 1.0);
    let mut prompt = Prompt::from_tokens(tokens[..10].to_vec());
    prompt.push_media(Arc::new(Media::new(rows, width, grid, 3).unwrap()));
    prompt.push_tokens(&tokens[10..]);
    let mut cpu = session(&model, 64, None);
    cpu.eval_prompt(&prompt, 0).unwrap();
    for layers in 1..=n_layer {
        // Few rows and many take different ways through the blocks.
        for batch in [5, 64] {
            let config = SessionConfig {
                n_ctx: 2048,
                batch,
                kernels: Some(kernels::exact()),
                device: DeviceChoice::Devices(vec![info.clone()]),
                gpu_layers: Some(layers),
                ..Default::default()
            };
            let mut split = Session::new(Arc::clone(&model), config).unwrap();
            assert_eq!(split.places()[0].1.start, n_layer - layers);
            split.eval_prompt(&prompt, 0).unwrap();
            let off = difference(cpu.logits(), split.logits());
            assert!(
                off < 0.02,
                "{layers} layers there, batches of {batch}: off by {off}"
            );
        }
    }
}

/// A control vector adds to the output of each block on a GPU as on the CPU,
/// also where the CPU runs the first blocks.
#[test]
#[ignore = "needs a GPU"]
fn control_vectors_steer_blocks_there() {
    let Some(info) = device() else { return };
    // A backend without control vectors refuses it (Metal, so far).
    if !gpu::has(&info, Feature::Steering) {
        return;
    }
    let models = [
        ("llama", TinyModel::new("llama", TensorType::F32)),
        (
            "granitehybrid",
            TinyModel::new("granitehybrid", TensorType::F32),
        ),
        ("deepseek2", latent(TensorType::F32)),
    ];
    for (arch, spec) in models {
        let width = spec.n_embd;
        let mut rng = Rng(5);
        let mut file = crate::gguf::testing::Builder::new();
        for layer in 1..spec.n_layer {
            let values = rng.floats(width, -0.5, 0.5);
            file.tensor_f32(&format!("direction.{layer}"), &[width as u64], &values);
        }
        let file = crate::gguf::Gguf::from_bytes(file.build()).unwrap();
        let mut model = Model::from_bytes(spec.build()).unwrap();
        model.steer_with(&file, 0.75).unwrap();
        let model = Arc::new(model);
        let tokens = random_tokens(&model, 90);
        let mut cpu = session(&model, 64, None);
        cpu.eval(&tokens).unwrap();
        for (batch, layers) in [(1, None), (5, None), (64, None), (64, Some(1))] {
            let config = SessionConfig {
                n_ctx: 2048,
                batch,
                kernels: Some(kernels::exact()),
                device: DeviceChoice::Devices(vec![info.clone()]),
                gpu_layers: layers,
                ..Default::default()
            };
            let mut on_gpu = Session::new(Arc::clone(&model), config).unwrap();
            assert!(!on_gpu.places().is_empty(), "{arch} runs on the GPU");
            match batch {
                1 => tokens
                    .iter()
                    .for_each(|&token| on_gpu.eval(&[token]).unwrap()),
                _ => on_gpu.eval(&tokens).unwrap(),
            }
            let off = difference(cpu.logits(), on_gpu.logits());
            assert!(off < 0.02, "{arch}, batches of {batch}: off by {off}");
        }
    }
}

/// Where the CPU runs the first layers of Gemma 4, it makes the inputs that
/// layers have of their own, and the GPU takes those of its layers.
#[test]
#[ignore = "needs a GPU"]
fn inputs_of_layers_go_where_their_layers_run() {
    let Some(info) = device() else { return };
    // A backend without Gemma 4's inputs of layers refuses it (Metal, so far).
    if !gpu::has(&info, Feature::Gemma) {
        return;
    }
    let model = plain("gemma4");
    let tokens = random_tokens(&model, 90);
    let mut cpu = session(&model, 64, None);
    cpu.eval(&tokens).unwrap();
    // The last layers read the caches of the second and third, so the
    // first is all that the CPU can run alone.
    for (batch, layers) in [(64, 5), (5, 5), (64, 6)] {
        let config = SessionConfig {
            n_ctx: 2048,
            batch,
            kernels: Some(kernels::exact()),
            device: DeviceChoice::Devices(vec![info.clone(), info.clone()]),
            gpu_layers: Some(layers),
            ..Default::default()
        };
        let mut split = Session::new(Arc::clone(&model), config).unwrap();
        let places = split.places();
        assert_eq!(places.len(), 1, "one device makes the inputs");
        assert_eq!(places[0].1.start, 6 - layers);
        split.eval(&tokens[..80]).unwrap();
        for &token in &tokens[80..] {
            split.eval(&[token]).unwrap();
        }
        let off = difference(cpu.logits(), split.logits());
        assert!(
            off < 0.01,
            "{layers} layers of batches of {batch}: off by {off}"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_gpu_computes_what_the_cpu_does() {
    let Some(info) = device() else { return };
    let only = std::env::var("ONLY").ok();
    let mut bad = Vec::new();
    for (name, tiny) in models() {
        if only
            .as_ref()
            .is_some_and(|only| !name.contains(only.as_str()))
        {
            continue;
        }
        let Ok(model) = Model::from_bytes(tiny.build()) else {
            continue;
        };
        let model = Arc::new(model);
        let tokens = random_tokens(&model, 333);
        let config = SessionConfig {
            n_ctx: 2048,
            batch: 64,
            device: DeviceChoice::Devices(vec![info.clone()]),
            ..Default::default()
        };
        // Layers that the GPU does not know stay on the CPU, which is said.
        let first = match Session::new(Arc::clone(&model), config) {
            Ok(session) => session
                .places()
                .first()
                .map_or(0, |(_, layers)| layers.start),
            Err(error) => {
                println!("{name:32} {error}");
                continue;
            }
        };
        let some = match first {
            0 => String::new(),
            first => format!(" from layer {first} on"),
        };
        let mut cpu = session(&model, 64, None);
        let mut errors = Vec::new();
        // One token at a time, a few, and many.
        for (batch, count) in [(1, 40), (5, 40), (64, 333), (300, 333)] {
            cpu.clear();
            cpu.eval(&tokens[..count]).unwrap();
            let mut on_gpu = session(&model, batch, Some(info.clone()));
            match batch {
                1 => tokens[..count]
                    .iter()
                    .for_each(|&token| on_gpu.eval(&[token]).unwrap()),
                _ => on_gpu.eval(&tokens[..count]).unwrap(),
            }
            errors.push(difference(cpu.logits(), on_gpu.logits()));
        }
        let mut fast = fast_session(&model);
        fast.eval(&tokens).unwrap();
        let most = allowed(cpu.logits(), fast.logits());
        println!("{name:32} {errors:.5?}{some}");
        if errors.iter().any(|error| *error > most) {
            bad.push(name);
        }
    }
    assert!(bad.is_empty(), "differ: {bad:?}");
}

/// A real model, from `SMALLM_TEST_MODEL`, on a text from `SMALLM_TEST_TEXT`.
#[test]
#[ignore = "needs a GPU and a model"]
fn a_real_model_agrees() {
    let (Some(info), Ok(path)) = (device(), std::env::var("SMALLM_TEST_MODEL")) else {
        return;
    };
    let model = Arc::new(Model::load(path).unwrap());
    let text = match std::env::var("SMALLM_TEST_TEXT") {
        Ok(path) => std::fs::read_to_string(path).unwrap(),
        Err(_) => "The quick brown fox jumps over the lazy dog. ".repeat(30),
    };
    let mut tokens = model.tokenizer().encode(&text, true, false);
    tokens.truncate(700);
    let config = SessionConfig {
        n_ctx: 2048,
        kernels: Some(kernels::exact()),
        ..Default::default()
    };
    let exact = |tokens: &[u32]| {
        let mut session = Session::new(Arc::clone(&model), config.clone()).unwrap();
        session.eval(tokens).unwrap();
        session.logits().to_vec()
    };
    let fast = |tokens: &[u32]| {
        let config = SessionConfig {
            kernels: None,
            ..config.clone()
        };
        let mut session = Session::new(Arc::clone(&model), config).unwrap();
        session.eval(tokens).unwrap();
        session.logits().to_vec()
    };
    for count in [40, 200, tokens.len()] {
        let tokens = &tokens[..count.min(tokens.len())];
        let right = exact(tokens);
        let report = |name: &str, logits: &[f32]| {
            println!(
                "{count:4} tokens, {name:12} off by {:.4} at most, divergence {:.2e}",
                right
                    .iter()
                    .zip(logits)
                    .fold(0f32, |most, (a, b)| most.max((a - b).abs())),
                divergence(&right, logits)
            );
        };
        report("CPU", &fast(tokens));
        for batch in [1, 8, 64, 512] {
            let mut on_gpu = session(&model, batch, Some(info.clone()));
            match batch {
                1 => tokens
                    .iter()
                    .for_each(|&token| on_gpu.eval(&[token]).unwrap()),
                _ => on_gpu.eval(tokens).unwrap(),
            }
            report(&format!("batch {batch}"), on_gpu.logits());
        }
    }
}

/// A real model reads an image or a sound: the model from `SMALLM_TEST_MODEL`,
/// its encoders from `SMALLM_TEST_MMPROJ`, and a PNG, JPEG or WAV file from
/// `SMALLM_TEST_MEDIA`. The GPU has to be about as close to the exact logits as
/// the CPU's fast kernels are, or closer.
#[test]
#[ignore = "needs a GPU and a model"]
fn a_real_model_reads_media_there() {
    let named = |name: &str| std::env::var(name).ok();
    let (Some(info), Some(path), Some(encoders), Some(media)) = (
        device(),
        named("SMALLM_TEST_MODEL"),
        named("SMALLM_TEST_MMPROJ"),
        named("SMALLM_TEST_MEDIA"),
    ) else {
        return;
    };
    let model = Arc::new(Model::load(path).unwrap());
    let file = File::read(std::fs::read(media).unwrap()).unwrap();
    let projector = Projector::from_gguf(Gguf::open(encoders).unwrap(), 4).unwrap();
    let attachments = [projector.attach_file(&file, &model).unwrap()];
    drop(projector);
    let text = format!("Look: {} What is it? It is", attachments[0].marker());
    let prompt = prompt_of(model.tokenizer(), &[(&text, false)], &attachments, true);
    let read = |kernels, batch, device: Option<DeviceInfo>| {
        let config = SessionConfig {
            n_ctx: 4096,
            threads: 4,
            batch,
            kernels,
            device: device.map_or(DeviceChoice::Cpu, |info| DeviceChoice::Devices(vec![info])),
            ..Default::default()
        };
        let mut session = Session::new(Arc::clone(&model), config).unwrap();
        session.eval_prompt(&prompt, 0).unwrap();
        session.logits().to_vec()
    };
    let right = read(Some(kernels::exact()), 64, None);
    let report = |name: &str, logits: &[f32]| {
        let (off, apart) = (difference(&right, logits), divergence(&right, logits));
        println!("{name:10} off by {off:.4}, divergence {apart:.2e}");
        apart
    };
    let cpu = report("CPU", &read(None, 64, None));
    for batch in [8, 64, 512] {
        let there = report(
            &format!("batch {batch}"),
            &read(None, batch, Some(info.clone())),
        );
        assert!(there < 3.0 * cpu + 1e-3, "batches of {batch} differ");
    }
}

/// The Kullback-Leibler divergence of the second distribution from the first.
fn divergence(a: &[f32], b: &[f32]) -> f64 {
    let odds = |logits: &[f32]| -> Vec<f64> {
        let top = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let exps: Vec<f64> = logits.iter().map(|&l| ((l - top) as f64).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.iter().map(|e| e / sum).collect()
    };
    let (a, b) = (odds(a), odds(b));
    a.iter()
        .zip(&b)
        .filter(|(a, _)| **a > 0.0)
        .map(|(a, b)| a * (a / b.max(1e-300)).ln())
        .sum()
}
