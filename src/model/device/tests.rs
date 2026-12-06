//! Models on the GPU against the same models on the CPU.
//!
//! They run on the device that `SMALLM_TEST_GPU` numbers.

mod hybrids;

use std::sync::Arc;

use crate::gpu::{self, DeviceChoice, DeviceInfo};
use crate::kernels;
use crate::model::tests::unusual;
use crate::model::{CacheType, Input, Model, Session, SessionConfig};
use crate::tensor::TensorType;
use crate::testing::{Rng, TinyModel};

/// The device to test on.
fn device() -> Option<DeviceInfo> {
    let index: usize = std::env::var("SMALLM_TEST_GPU").ok()?.parse().ok()?;
    gpu::devices()
        .into_iter()
        .find(|device| device.index == index)
}

fn session(model: &Arc<Model>, batch: usize, device: Option<DeviceInfo>) -> Session {
    let config = SessionConfig {
        n_ctx: 2048,
        threads: 2,
        batch,
        kernels: Some(kernels::exact()),
        cache: CacheType::F16,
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

/// Small models of every architecture, in variants.
fn models() -> Vec<(String, Tiny)> {
    let mut models = Vec::new();
    let archs = [
        "llama",
        "qwen2",
        "qwen3",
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
        "qwen2moe",
        "qwen3moe",
        "granitemoe",
        "olmoe",
        "gpt-oss",
        "lfm2moe",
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
        let plain = TinyModel::new(arch, TensorType::F32);
        let mut windowed = plain.clone();
        windowed.window = 20;
        models.push((arch.to_string(), Tiny::Model(Box::new(plain.clone()))));
        models.push((
            format!("{arch} with windows"),
            Tiny::Model(Box::new(windowed)),
        ));
        for ty in [TensorType::Q8_0, TensorType::Q4K, TensorType::Mxfp4] {
            // Random weights of this format are so large that projections of
            // a hidden state without a norm leave what half floats can hold.
            // So do the products of three projections in LFM's convolutions,
            // which stay below a thousand in the released models, and the
            // gated outputs of Mamba 1's scans, which reach 4e7 here and stay
            // below 250 in Mamba 370M.
            let large = matches!(
                arch,
                "olmo2" | "exaone4" | "lfm2" | "lfm3" | "lfm2moe" | "mamba" | "jamba"
            );
            if ty == TensorType::Q4K && large {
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
            if ty == TensorType::Mxfp4 && arch != "llama" && !experts.contains(&arch) {
                continue;
            }
            let tiny = TinyModel::new(arch, ty);
            models.push((format!("{arch} {ty:?}"), Tiny::Model(Box::new(tiny))));
        }
        for head in [16, 32, 48, 64, 96, 128, 256] {
            let mut heads = plain.clone();
            heads.key_length = head;
            models.push((
                format!("{arch} with heads of {head}"),
                Tiny::Model(Box::new(heads)),
            ));
        }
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

/// Random tokens of a model.
fn random_tokens(model: &Model, count: usize) -> Vec<u32> {
    let mut rng = Rng(7);
    let vocab = model.config().n_vocab as u64;
    (0..count).map(|_| (rng.next() % vocab) as u32).collect()
}

/// A plain model, whose blocks the GPU knows.
fn plain(arch: &'static str) -> Arc<Model> {
    let tiny = TinyModel::new(arch, TensorType::F32);
    Arc::new(Model::from_bytes(tiny.build()).unwrap())
}

#[test]
#[ignore = "needs a GPU"]
fn a_few_rows_are_those_of_single_tokens() {
    let Some(info) = device() else { return };
    for arch in [
        "llama", "qwen3", "gemma2", "phi2", "olmo2", "glm4", "gptneox", "spark2_5",
    ] {
        for ty in [TensorType::F32, TensorType::Q8_0] {
            let model = Arc::new(Model::from_bytes(TinyModel::new(arch, ty).build()).unwrap());
            let tokens = random_tokens(&model, 40);
            let mut one = session(&model, 64, Some(info.clone()));
            let mut several = session(&model, 64, Some(info.clone()));
            one.eval(&tokens[..20]).unwrap();
            several.eval(&tokens[..20]).unwrap();
            for guesses in tokens[20..].chunks(several.max_rows()) {
                several.eval_rows(guesses).unwrap();
                for (row, &token) in guesses.iter().enumerate() {
                    one.eval(&[token]).unwrap();
                    assert!(
                        one.logits() == several.row_logits(row),
                        "{arch} {ty:?}: row {row} of {} differs by {}",
                        guesses.len(),
                        difference(one.logits(), several.row_logits(row))
                    );
                }
            }
        }
    }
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
    for arch in ["llama", "gemma2"] {
        let mut tiny = TinyModel::new(arch, TensorType::F32);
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
        assert!(
            difference(again.logits(), slid.logits()) < 1e-3,
            "{arch}: slid"
        );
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
    for arch in ["llama", "gemma2"] {
        let mut tiny = TinyModel::new(arch, TensorType::F32);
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

#[test]
#[ignore = "needs a GPU"]
fn layers_may_be_split_between_devices() {
    let Some(info) = device() else { return };
    // The same device twice, or another one.
    let other = gpu::devices()
        .into_iter()
        .find(|other| other.index == info.index + 1)
        .unwrap_or_else(|| info.clone());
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
        println!("{name:32} {errors:.5?}{some}");
        if errors.iter().any(|error| *error > 0.02) {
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
