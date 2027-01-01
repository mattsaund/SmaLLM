//! LoRA adapters on a GPU against the same adapters on the CPU: what they add to every
//! kind of matrix, how much of it, and from where on.

use super::*;
use crate::model::tests::adapters::{adapter_and_merged, gguf, of_embeddings};

/// What the adapters of these tests leave alone: matrices of all experts or heads in one
/// and the small ones of Gemma 3n's streams, whose layers the CPU runs then, and what
/// cannot have adapters.
const LEFT_ALONE: [&str; 13] = [
    "_exps.",
    "attn_k_b.",
    "attn_v_b.",
    "altup_router.",
    "altup_predict_coef.",
    "altup_correct_coef.",
    "norm",
    "_embd.",
    "_conv1d.",
    "shortconv.conv.",
    "attn_sinks.",
    "_scale.",
    "ssm_a.",
];

/// Plain and fused projections, norms in other places, networks beside attention and
/// without a gate, biases, gates of attention, experts with a network that all rows
/// share, convolutions, recurrent blocks beside attention and alone, and inputs of
/// layers.
const ARCHS: [&str; 27] = [
    "llama",
    "qwen2",
    "qwen3",
    "phi3",
    "phi2",
    "gemma2",
    "gemma3",
    "olmo2",
    "cohere2",
    "gptneox",
    "gpt2",
    "starcoder2",
    "granite",
    "spark2_5",
    "gemma4",
    "gemma3n",
    "qwen2moe",
    "gpt-oss",
    "qwen3next",
    "qwen35",
    "lfm2",
    "granitehybrid",
    "falcon-h1",
    "nemotron_h",
    "mamba2",
    "mamba",
    "jamba",
];

fn is_changed(name: &str) -> bool {
    let multiplied = name.starts_with("blk.") || name == "output.weight";
    multiplied && name.ends_with(".weight") && !LEFT_ALONE.iter().any(|part| name.contains(part))
}

/// A model with one adapter for each of `scales`, which are made for the matrices that
/// `pick` chooses.
fn adapted(tiny: &TinyModel, scales: &[f32], pick: impl Fn(&str) -> bool) -> Arc<Model> {
    let mut floats = tiny.clone();
    floats.ty = TensorType::F32;
    let floats = floats.build();
    let mut model = Model::from_bytes(tiny.build()).unwrap();
    for (salt, &scale) in scales.iter().enumerate() {
        let (adapter, _) = adapter_and_merged(&floats, 1.0, salt as u64, &pick);
        model.adapt_from(gguf(adapter), scale).unwrap();
    }
    Arc::new(model)
}

/// Every kind of block has its adapters there, whichever way its products are made: one
/// row, a few rows, and tiles of many.
#[test]
#[ignore = "needs a GPU"]
fn adapters_add_there_what_they_add_here() {
    let Some(info) = device() else { return };
    if !gpu::has(&info, Feature::Adapters) {
        return;
    }
    let only = std::env::var("ONLY").ok();
    let mut bad = Vec::new();
    for arch in ARCHS {
        if only.as_ref().is_some_and(|only| arch != only.as_str()) {
            continue;
        }
        // Gemma 3n's streams amplify rounding in a small model of random weights,
        // unless those are as small as they are in this format.
        let types = match arch {
            "gemma3n" => vec![TensorType::Q4K],
            _ => vec![TensorType::F32, TensorType::Q8_0],
        };
        for ty in types {
            let tiny = TinyModel::new(arch, ty);
            let base = Arc::new(Model::from_bytes(tiny.build()).unwrap());
            // An output with a cap keeps its adapters, and the model with them, on the
            // CPU.
            let capped = base.config().logit_softcap != 0.0;
            let pick = |name: &str| is_changed(name) && !(capped && name == "output.weight");
            let model = adapted(&tiny, &[0.4, -0.3], pick);
            let tokens = random_tokens(&model, 333);
            let mut errors = Vec::new();
            let mut cpu = session(&model, 64, None);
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
            // The adapters change more than ten times as much, so this would not pass
            // without them.
            let mut without = session(&base, 64, None);
            without.eval(&tokens).unwrap();
            let changed = difference(cpu.logits(), without.logits());
            let mut fast = fast_session(&model);
            fast.eval(&tokens).unwrap();
            let most = allowed(cpu.logits(), fast.logits()).min(0.1 * changed);
            println!("{arch:16} {ty:?} {errors:.5?}, allowed {most:.4}, changed {changed:.2}");
            if errors.iter().any(|error| *error > most) {
                bad.push(format!("{arch} {ty:?}"));
            }
        }
    }
    assert!(bad.is_empty(), "differ: {bad:?}");
}

/// The format for a small model of random weights. Gemma 3n's streams amplify rounding in
/// one, unless its weights are as small as they are in Q4_K.
fn format_for(arch: &str) -> TensorType {
    match arch {
        "gemma3n" => TensorType::Q4K,
        _ => TensorType::F32,
    }
}

/// An adapter may change any one matrix: what it adds is added there, or the CPU runs the
/// layer. None of them is left out without a word.
#[test]
#[ignore = "needs a GPU"]
fn an_adapter_of_any_matrix_counts_there() {
    let Some(info) = device() else { return };
    if !gpu::has(&info, Feature::Adapters) {
        return;
    }
    let only = std::env::var("ONLY").ok();
    let mut models: Vec<(&str, TinyModel)> = ARCHS
        .iter()
        .map(|arch| (*arch, TinyModel::new(arch, format_for(arch))))
        .collect();
    models.push(("deepseek2", latent(TensorType::F32)));
    let mut bad = Vec::new();
    for (arch, tiny) in models {
        if only.as_ref().is_some_and(|only| arch != only.as_str()) {
            continue;
        }
        let file = Gguf::from_bytes(tiny.build()).unwrap();
        let base = Arc::new(Model::from_bytes(tiny.build()).unwrap());
        let tokens = random_tokens(&base, 40);
        let mut without = session(&base, 64, None);
        without.eval(&tokens).unwrap();
        // One matrix of each name, in the last block that has it.
        let kind = |name: &str| match name.strip_prefix("blk.") {
            Some(rest) => rest
                .trim_start_matches(|c: char| c.is_ascii_digit())
                .to_string(),
            None => name.to_string(),
        };
        let mut names: Vec<&str> = Vec::new();
        // A gate for a row is a matrix of one row.
        let is_matrix = |name: &str| name.ends_with(".weight") && !name.contains("norm");
        for tensor in file
            .tensors()
            .iter()
            .filter(|tensor| is_matrix(&tensor.name))
        {
            names.retain(|name| kind(name) != kind(&tensor.name));
            names.push(&tensor.name);
        }
        let (mut there, mut here) = (Vec::new(), Vec::new());
        for name in names {
            let mut floats = tiny.clone();
            floats.ty = TensorType::F32;
            let (adapter, _) = adapter_and_merged(&floats.build(), 1.0, 7, |one| one == name);
            let mut model = Model::from_bytes(tiny.build()).unwrap();
            // Some matrices cannot have adapters at all, which is an error.
            if model.adapt_from(gguf(adapter), 1.5).is_err() {
                continue;
            }
            let model = Arc::new(model);
            let mut cpu = session(&model, 64, None);
            cpu.eval(&tokens).unwrap();
            let changed = difference(cpu.logits(), without.logits());
            let config = SessionConfig {
                n_ctx: 2048,
                batch: 64,
                kernels: Some(kernels::exact()),
                device: DeviceChoice::Devices(vec![info.clone()]),
                ..Default::default()
            };
            let Ok(mut on_gpu) = Session::new(Arc::clone(&model), config) else {
                here.push(format!("{name} {changed:.2}"));
                continue;
            };
            there.push(format!("{name} {changed:.2}"));
            on_gpu.eval(&tokens).unwrap();
            let many = difference(cpu.logits(), on_gpu.logits());
            on_gpu.clear();
            tokens.chunks(3).for_each(|few| on_gpu.eval(few).unwrap());
            let few = difference(cpu.logits(), on_gpu.logits());
            // Tiles of half floats round more than a few rows do. So those tell of matrices
            // that change little.
            let counts = changed > 0.0 && few < 0.1 * changed.max(0.002);
            if !counts || many > 0.02 || changed > 0.02 && many > 0.5 * changed {
                bad.push(format!(
                    "{arch} {name}: many {many:.4}, few {few:.4} of {changed:.4}"
                ));
            }
        }
        println!("{arch}: there {there:?}, here {here:?}");
    }
    assert!(bad.is_empty(), "differ: {bad:#?}");
}

/// Reads `tokens` in a new conversation, `batch` at a time.
fn read(model: &Arc<Model>, info: Option<&DeviceInfo>, batch: usize, tokens: &[u32]) -> Session {
    let mut session = session(model, batch, info.cloned());
    for part in tokens.chunks(batch) {
        session.eval(part).unwrap();
    }
    session
}

/// How much of an adapter is added may change in a conversation, and is for each
/// conversation its own. One that is left out changes nothing at all.
#[test]
#[ignore = "needs a GPU"]
fn conversations_have_scales_of_their_own_there() {
    let Some(info) = device() else { return };
    if !gpu::has(&info, Feature::Adapters) {
        return;
    }
    for arch in ["llama", "qwen2moe", "granitehybrid"] {
        let tiny = TinyModel::new(arch, TensorType::F32);
        let base = Arc::new(Model::from_bytes(tiny.build()).unwrap());
        let model = adapted(&tiny, &[1.0, 1.0], is_changed);
        let tokens = random_tokens(&model, 120);
        for batch in [1, 5, 64] {
            let what = format!("{arch}, batches of {batch}");
            let run = |info: Option<&DeviceInfo>| {
                let mut session = session(&model, batch, info.cloned());
                let mut all = Vec::new();
                for (part, scales) in tokens.chunks(40).zip([[0.3, 0.0], [0.0, -0.4], [0.2, 0.3]]) {
                    session.set_adapters(&scales).unwrap();
                    part.chunks(batch)
                        .for_each(|part| session.eval(part).unwrap());
                    all.push(session.logits().to_vec());
                }
                all
            };
            for (expected, got) in run(None).iter().zip(run(Some(&info))) {
                let off = difference(expected, &got);
                assert!(off < 0.02, "{what}: off by {off}");
            }
            // Without any the same bits as the model that has none.
            let mut none = session(&model, batch, Some(info.clone()));
            none.set_adapters(&[0.0, 0.0]).unwrap();
            tokens
                .chunks(batch)
                .for_each(|part| none.eval(part).unwrap());
            let plain = read(&base, Some(&info), batch, &tokens);
            assert_eq!(none.logits(), plain.logits(), "{what}");
        }
    }
}

/// Tokens turn an adapter on there, from the place on where a prompt has them.
#[test]
#[ignore = "needs a GPU"]
fn tokens_turn_an_adapter_on_there() {
    let Some(info) = device() else { return };
    if !gpu::has(&info, Feature::Adapters) {
        return;
    }
    let invocation = [33, 34, 35];
    let bytes = TinyModel::new("llama", TensorType::F32).build();
    let (mut adapter, _) = adapter_and_merged(&bytes, 1.0, 3, is_changed);
    adapter.u32s("adapter.alora.invocation_tokens", &invocation);
    let mut model = Model::from_bytes(bytes).unwrap();
    model.adapt_from(gguf(adapter), 0.4).unwrap();
    let model = Arc::new(model);
    let mut tokens: Vec<u32> = (0..90).map(|at| 3 + (at * 7) % 29).collect();
    tokens[50..53].copy_from_slice(&invocation);
    let run = |info: Option<&DeviceInfo>, batch: usize| {
        let mut session = session(&model, batch, info.cloned());
        let scales = model.adapters().scales();
        session.adapt(model.adapters().over(&tokens, scales));
        assert_eq!(session.applied().next_change(0), 50);
        session.eval(&tokens).unwrap();
        session.logits().to_vec()
    };
    for batch in [5, 64] {
        let off = difference(&run(None, batch), &run(Some(&info), batch));
        assert!(off < 0.02, "batches of {batch}: off by {off}");
    }
}

/// The CPU may run the first layers, and makes the embeddings where an adapter changes
/// those. Experts that an adapter changes stay on the CPU, which is said.
#[test]
#[ignore = "needs a GPU"]
fn adapters_may_be_split_between_the_two() {
    let Some(info) = device() else { return };
    if !gpu::has(&info, Feature::Adapters) {
        return;
    }
    let on = |model: &Arc<Model>, layers: Option<usize>| {
        let config = SessionConfig {
            n_ctx: 2048,
            batch: 64,
            kernels: Some(kernels::exact()),
            device: DeviceChoice::Devices(vec![info.clone()]),
            gpu_layers: layers,
            ..Default::default()
        };
        Session::new(Arc::clone(model), config)
    };
    for (tied, layers) in [(false, Some(1)), (false, None), (true, None)] {
        let mut tiny = TinyModel::new("llama", TensorType::F32);
        // Then the card would make the embeddings itself.
        tiny.tied = tied;
        let (adapter, _) = adapter_and_merged(&tiny.build(), 1.0, 4, is_changed);
        let mut model = Model::from_bytes(tiny.build()).unwrap();
        model.adapt_from(gguf(adapter), 0.3).unwrap();
        let (d, vocab) = (model.config().n_embd, model.config().n_vocab);
        model
            .adapt_from(gguf(of_embeddings(d, vocab).0), 0.3)
            .unwrap();
        let model = Arc::new(model);
        let tokens = random_tokens(&model, 150);
        let cpu = read(&model, None, 64, &tokens);
        let mut on_gpu = on(&model, layers).unwrap();
        assert!(!on_gpu.places().is_empty());
        on_gpu.eval(&tokens).unwrap();
        let off = difference(cpu.logits(), on_gpu.logits());
        assert!(off < 0.02, "tied {tied}, {layers:?} layers: off by {off}");
    }
    let experts = TinyModel::new("qwen2moe", TensorType::F32);
    let model = adapted(&experts, &[0.3], |name| name.contains("_exps."));
    let refused = on(&model, None).err().map(|error| error.to_string());
    let refused = refused.expect("experts with adapters run on the CPU");
    assert!(refused.contains("experts"), "{refused}");
}
