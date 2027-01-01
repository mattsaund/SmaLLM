//! LoRA adapters and control vectors: what they do to a model, how strongly
//! they do it to each conversation, and from where on.

use std::sync::Arc;

use super::oracle::unfolded;
use super::{LONG_PROMPT, PROMPT, load, logits, relative_error, saved, session};
use crate::generate::{Options, run_tokens};
use crate::gguf::Gguf;
use crate::gguf::testing::Builder;
use crate::model::plain::damaged_by;
use crate::model::{Applied, Model, Scales, Session};
use crate::tensor::TensorType;
use crate::tensor::f16::{f16_to_f32, f32_to_f16};
use crate::testing::{Rng, TinyModel};

/// The rank of the test's adapters, and their alpha.
const RANK: usize = 6;
const ALPHA: f32 = 9.0;

/// A LoRA adapter for the model in `bytes`, and the model with the adapter's
/// changes made to its weights, which are floats. `pick` says which of them
/// the adapter changes, and `salt` makes one adapter another.
pub fn adapter_and_merged(
    bytes: &[u8],
    scale: f32,
    salt: u64,
    pick: impl Fn(&str) -> bool,
) -> (Builder, Vec<u8>) {
    let file = Gguf::from_bytes(bytes.to_vec()).unwrap();
    let mut builder = Builder::new();
    builder
        .string("general.type", "adapter")
        .string(
            "general.architecture",
            file.get_str("general.architecture").unwrap(),
        )
        .string("adapter.type", "lora")
        .f32("adapter.lora.alpha", ALPHA);
    let mut merged = bytes.to_vec();
    let mut rng = Rng(77 + salt);
    for tensor in file.tensors().iter().filter(|tensor| pick(&tensor.name)) {
        assert_eq!(tensor.ty, Some(TensorType::F32), "{}", tensor.name);
        let [cols, rows, experts] = tensor.shape::<3>().unwrap();
        let a = rng.floats(RANK * cols * experts, -0.3, 0.3);
        // B in 16-bit floats, as most adapters are.
        let b: Vec<u16> = rng
            .floats(rows * RANK * experts, -0.3, 0.3)
            .iter()
            .map(|&value| f32_to_f16(value))
            .collect();
        let of_b = |index: usize| f16_to_f32(b[index]);
        for row in 0..rows * experts {
            let of_expert = row / rows * RANK;
            for col in 0..cols {
                let sum: f32 = (0..RANK)
                    .map(|k| of_b(row * RANK + k) * a[(of_expert + k) * cols + col])
                    .sum();
                let at = tensor.offset + (row * cols + col) * 4;
                let old = f32::from_le_bytes(merged[at..at + 4].try_into().unwrap());
                let new = old + scale * ALPHA / RANK as f32 * sum;
                merged[at..at + 4].copy_from_slice(&new.to_le_bytes());
            }
        }
        let halves = b.iter().flat_map(|half| half.to_le_bytes()).collect();
        // Files leave out a last dimension of one.
        let dims = |sizes: [usize; 3]| -> Vec<u64> {
            let used = if experts == 1 { 2 } else { 3 };
            sizes[..used].iter().map(|&size| size as u64).collect()
        };
        builder.tensor_f32(
            &format!("{}.lora_a", tensor.name),
            &dims([cols, RANK, experts]),
            &a,
        );
        builder.tensor(
            &format!("{}.lora_b", tensor.name),
            &dims([RANK, rows, experts]),
            1,
            halves,
        );
    }
    builder.tensor_f32("blk.0.attn_norm.weight", &[2], &[1.0, 1.0]);
    (builder, merged)
}

/// The matrices that the test's adapters change.
fn changed(name: &str) -> bool {
    let parts = [
        "attn_q",
        "attn_v",
        "attn_output.",
        "ffn_down",
        "ffn_up",
        "ffn_gate_exps",
        "attn_k_b.",
        "altup_router.",
        "altup_predict_coef.",
        "altup_correct_coef.",
        "altup_proj.",
        "altup_unembd_proj.",
        "ssm_in.",
        "ssm_out.",
    ];
    parts.iter().any(|part| name.contains(part))
        && name.ends_with("weight")
        && !name.contains("norm")
}

pub fn gguf(builder: Builder) -> Gguf {
    Gguf::from_bytes(builder.build()).unwrap()
}

/// `values` in double precision, to compare others with.
fn exact(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&value| value as f64).collect()
}

#[test]
fn adapters_do_what_changed_weights_do() {
    // Separate and fused projections, experts, latent attention, hybrids.
    let of = |arch| TinyModel::new(arch, TensorType::F32);
    let mut models = [
        "llama",
        "phi3",
        "qwen2moe",
        "gemma2",
        "deepseek2",
        "granitehybrid",
        "gpt2",
        "gemma3n",
    ]
    .map(of)
    .to_vec();
    // Latent keys and values are expanded by a matrix for each head in newer files.
    let mut split = of("deepseek2");
    split.split_kv_b = true;
    split.value_dims = 2 * split.nope_dims;
    models.push(split);
    for tiny in models {
        let (arch, bytes) = (tiny.arch, tiny.build());
        let (adapter, merged) = adapter_and_merged(&bytes, 0.7, 0, changed);
        let base = Arc::new(Model::from_bytes(bytes.clone()).unwrap());
        let merged = Arc::new(Model::from_bytes(merged).unwrap());
        let mut adapted = Model::from_bytes(bytes).unwrap();
        adapted.adapt_from(gguf(adapter), 0.7).unwrap();
        let adapted = Arc::new(adapted);
        let expected = exact(&logits(&merged, &LONG_PROMPT, 1, 1));
        assert!(
            relative_error(&logits(&base, &LONG_PROMPT, 1, 1), &expected) > 1e-2,
            "{arch}"
        );
        // Gemma 3n divides its streams by each other's lengths. That makes the rounding of
        // the merged weights about a thousand times larger than elsewhere.
        let most = if arch == "gemma3n" { 1e-3 } else { 2e-4 };
        for (threads, batch) in [(1, 1), (3, 5), (4, 32)] {
            let error = relative_error(&logits(&adapted, &LONG_PROMPT, threads, batch), &expected);
            assert!(error < most, "{arch} batch {batch}: error {error}");
        }
        // A few tokens together are exactly the single ones.
        let alone = logits(&adapted, &PROMPT, 1, 1);
        assert_eq!(logits(&adapted, &PROMPT, 3, 7), alone, "{arch}");
        // A saved context is not for the model without the adapter.
        let mut one = session(&adapted, 2, 8, None);
        one.eval(&PROMPT).unwrap();
        let file = saved(&one);
        assert!(session(&base, 2, 8, None).restore(&mut &file[..]).is_err());
        assert!(
            session(&adapted, 2, 8, None)
                .restore(&mut &file[..])
                .is_ok()
        );
    }
}

/// Adapters are trained on the weights before those are folded, so they read
/// an input that is not.
#[test]
fn adapters_of_folded_weights_read_the_plain_input() {
    for arch in ["llama", "qwen35", "qwen3moe"] {
        let mut tiny = TinyModel::new(arch, TensorType::F32);
        tiny.folded = (16, true);
        let folded = tiny.build();
        // The same model with the weights that the folded ones stand for.
        let file = Gguf::from_bytes(folded.clone()).unwrap();
        let mut plain = folded.clone();
        for tensor in file.tensors().iter().filter(|tensor| tensor.fold.is_some()) {
            let cols = tensor.shape::<3>().unwrap()[0];
            let stored = &mut plain[tensor.offset..][..tensor.size];
            for row in stored.chunks_exact_mut(4 * cols) {
                let floats = row.chunks_exact(4);
                let floats = floats.map(|float| f32::from_le_bytes(float.try_into().unwrap()));
                let own = unfolded(&file, &tensor.name, floats.map(f64::from).collect());
                for (float, own) in row.chunks_exact_mut(4).zip(own) {
                    float.copy_from_slice(&(own as f32).to_le_bytes());
                }
            }
        }
        let note = b"prism.hadamard.version";
        let at = plain.windows(note.len()).position(|bytes| bytes == note);
        plain[at.unwrap()] = b'x';
        let (adapter, merged) = adapter_and_merged(&plain, 0.7, 0, changed);
        let mut adapted = Model::from_bytes(folded.clone()).unwrap();
        adapted.adapt_from(gguf(adapter), 0.7).unwrap();
        let [adapted, merged, plain, folded] = [
            adapted,
            Model::from_bytes(merged).unwrap(),
            Model::from_bytes(plain).unwrap(),
            Model::from_bytes(folded).unwrap(),
        ]
        .map(Arc::new);
        let run = |model, batch| logits(model, &LONG_PROMPT, 2, batch);
        for batch in [1, 5, 32] {
            let error = relative_error(&run(&folded, batch), &exact(&run(&plain, 1)));
            assert!(error < 2e-4, "{arch} batch {batch}: error {error}");
            let expected = exact(&run(&merged, 1));
            let error = relative_error(&run(&adapted, batch), &expected);
            assert!(error < 2e-4, "{arch} batch {batch}: error {error}");
            assert!(relative_error(&run(&folded, batch), &expected) > 1e-2);
        }
    }
}

#[test]
fn control_vectors_are_added_to_the_outputs_of_blocks() {
    for arch in ["llama", "mamba", "rwkv7", "lfm2", "phi2", "granitehybrid"] {
        let spec = TinyModel::new(arch, TensorType::F32);
        let (width, layers) = (spec.n_embd, spec.n_layer);
        let bytes = spec.build();
        let mut rng = Rng(5);
        let vector = |file: &mut Builder, rng: &mut Rng, layer: usize| {
            let values = rng.floats(width, -0.2, 0.2);
            file.tensor_f32(&format!("direction.{layer}"), &[width as u64], &values);
        };
        let mut file = Builder::new();
        (1..layers).for_each(|layer| vector(&mut file, &mut rng, layer));
        let file = Gguf::from_bytes(file.build()).unwrap();
        let steered = |scales: &[f32]| {
            let mut model = Model::from_bytes(bytes.clone()).unwrap();
            for &scale in scales {
                model.steer_with(&file, scale).unwrap();
            }
            Arc::new(model)
        };
        let base = logits(&load(&spec), &PROMPT, 1, 1);
        let whole = steered(&[0.5]);
        let alone = logits(&whole, &PROMPT, 1, 1);
        assert_ne!(alone, base, "{arch}");
        assert_eq!(logits(&whole, &PROMPT, 3, 7), alone, "{arch}");
        // Scales add up, and opposite ones cancel.
        let halves = logits(&steered(&[0.25, 0.25]), &PROMPT, 1, 1);
        let expected = exact(&alone);
        assert!(relative_error(&halves, &expected) < 1e-5, "{arch}");
        let none = logits(&steered(&[0.5, -0.5]), &PROMPT, 1, 1);
        assert_eq!(none, base, "{arch}");
        // One that is not for this model is refused.
        let mut other = Builder::new();
        other.tensor_f32("direction.1", &[3], &[1.0; 3]);
        let other = Gguf::from_bytes(other.build()).unwrap();
        let mut model = Model::from_bytes(bytes.clone()).unwrap();
        assert!(model.steer_with(&other, 1.0).is_err());
        let empty = Builder::new().build();
        assert!(
            model
                .steer_with(&Gguf::from_bytes(empty).unwrap(), 1.0)
                .is_err()
        );
        assert_eq!(logits(&Arc::new(model), &PROMPT, 1, 1), base);
    }
}

#[test]
fn adapters_that_do_not_fit_are_refused() {
    let bytes = TinyModel::new("llama", TensorType::F32).build();
    let name = "blk.0.attn_q.weight";
    let width = TinyModel::new("llama", TensorType::F32).n_embd as u64;
    let refuse = |change: &dyn Fn(&mut Builder), why: &str| {
        let mut builder = Builder::new();
        builder.string("general.type", "adapter");
        builder.string("adapter.type", "lora");
        change(&mut builder);
        let mut model = Model::from_bytes(bytes.clone()).unwrap();
        let file = Gguf::from_bytes(builder.build()).unwrap();
        let error = model.adapt_from(file, 1.0).unwrap_err().to_string();
        assert!(error.contains(why), "{error}");
        assert!(model.adapters().is_empty());
    };
    refuse(
        &|b| {
            b.string("general.architecture", "qwen3");
        },
        "qwen3",
    );
    let half = |b: &mut Builder, cols: u64, rank: u64| {
        b.string("general.architecture", "llama");
        let values = vec![0.5; (cols * rank) as usize];
        b.tensor_f32(&format!("{name}.lora_a"), &[cols, rank], &values);
    };
    refuse(&|b| half(b, width, 2), "only half");
    let both = |b: &mut Builder, cols: u64, rank: u64| {
        half(b, cols, rank);
        let values = vec![0.5; (2 * width) as usize];
        b.tensor_f32(&format!("{name}.lora_b"), &[2, width], &values);
    };
    refuse(&|b| both(b, width / 2, 2), "another shape");
    refuse(&|b| both(b, width, 3), "another shape");
    refuse(
        &|b| {
            both(b, width, 2);
            b.tensor_f32("blk.0.attn_q.bias", &[1], &[1.0]);
        },
        "attn_q.bias",
    );
    refuse(
        &|b| {
            b.string("general.architecture", "llama");
            b.tensor_f32(
                "blk.9.attn_q.weight.lora_a",
                &[width, 1],
                &vec![0.0; width as usize],
            );
        },
        "no such tensor",
    );
    refuse(
        &|b| {
            b.string("general.architecture", "llama");
            b.tensor_f32(
                "token_embd.weight.lora_a",
                &[width, 1],
                &vec![0.0; width as usize],
            );
            b.tensor_f32("token_embd.weight.lora_b", &[1, 1], &[0.0]);
        },
        "token_embd",
    );
    let mut model = Model::from_bytes(bytes.clone()).unwrap();
    let whole = Gguf::from_bytes(bytes.clone()).unwrap();
    assert!(model.adapt_from(whole, 1.0).is_err());
}

/// Kernels of convolutions and lists of factors multiply no rows. An adapter of them would
/// change nothing, so it is refused.
#[test]
fn adapters_of_what_is_no_map_are_refused() {
    for (arch, name) in [
        ("lfm2", "shortconv.conv."),
        ("mamba", "ssm_conv1d."),
        ("phi3", "rope_factors_long."),
        ("gpt-oss", "attn_sinks."),
        ("gemma4", "layer_output_scale."),
        ("gemma3n", "altup_correct_scale."),
        ("qwen35", "ssm_a"),
    ] {
        let bytes = TinyModel::new(arch, TensorType::F32).build();
        let (adapter, _) = adapter_and_merged(&bytes, 1.0, 1, |one| one.contains(name));
        let mut model = Model::from_bytes(bytes).unwrap();
        let error = model.adapt_from(gguf(adapter), 1.0).unwrap_err();
        assert!(error.to_string().contains(name), "{arch}: {error}");
    }
}

/// One comes from anywhere, as a model does. It is refused, or adds what it says it adds.
#[test]
fn damaged_adapters_do_no_harm() {
    let bytes = TinyModel::new("llama", TensorType::F32).build();
    let (adapter, _) = adapter_and_merged(&bytes, 1.0, 0, changed);
    damaged_by(&adapter.build(), &|file| {
        let Ok(file) = Gguf::from_bytes(file) else {
            return;
        };
        let mut model = Model::from_bytes(bytes.clone()).unwrap();
        if model.adapt_from(file, 1.0).is_ok() {
            logits(&Arc::new(model), &PROMPT, 1, 3);
        }
    });
}

/// Two adapters of the same matrices, for a model of `arch` in floats. The
/// second is turned on by `invocation` unless that is empty.
fn with_two(arch: &'static str, invocation: &[u32]) -> Arc<Model> {
    let bytes = TinyModel::new(arch, TensorType::F32).build();
    let (first, _) = adapter_and_merged(&bytes, 1.0, 1, changed);
    let (mut second, _) = adapter_and_merged(&bytes, 1.0, 2, changed);
    if !invocation.is_empty() {
        second.u32s("adapter.alora.invocation_tokens", invocation);
    }
    let mut model = Model::from_bytes(bytes).unwrap();
    model.adapt_from(gguf(first), 0.5).unwrap();
    model.adapt_from(gguf(second), 0.25).unwrap();
    Arc::new(model)
}

/// The logits after `tokens` in a new conversation whose adapters have these
/// scales everywhere.
fn logits_with(model: &Arc<Model>, scales: &[f32], tokens: &[u32]) -> Vec<f32> {
    let mut session = session(model, 1, 8, None);
    session.adapt(Applied::everywhere(scales.into()));
    session.eval(tokens).unwrap();
    session.logits().to_vec()
}

#[test]
fn every_conversation_has_scales_of_its_own() {
    for arch in ["llama", "qwen2moe", "lfm2", "mamba2"] {
        let bytes = TinyModel::new(arch, TensorType::F32).build();
        let model = with_two(arch, &[]);
        assert_eq!(model.adapters().scales()[..], [0.5, 0.25]);
        // As they were loaded, one of them, and none.
        let loaded = logits(&model, &LONG_PROMPT, 1, 8);
        assert_eq!(logits_with(&model, &[0.5, 0.25], &LONG_PROMPT), loaded);
        let base = Arc::new(Model::from_bytes(bytes.clone()).unwrap());
        let none = logits(&base, &LONG_PROMPT, 1, 8);
        assert_eq!(
            logits_with(&model, &[0.0, 0.0], &LONG_PROMPT),
            none,
            "{arch}"
        );
        for (scales, salt) in [([0.75, 0.0], 1), ([0.0, 0.75], 2)] {
            let (_, merged) = adapter_and_merged(&bytes, 0.75, salt, changed);
            let merged = Arc::new(Model::from_bytes(merged).unwrap());
            let expected = exact(&logits(&merged, &LONG_PROMPT, 1, 8));
            let got = logits_with(&model, &scales, &LONG_PROMPT);
            assert!(relative_error(&got, &expected) < 2e-4, "{arch}");
        }
        // What a conversation has read keeps the scales it was read with, and
        // a cut back goes on with the last ones.
        let mut session = session(&model, 1, 8, None);
        session.eval(&PROMPT).unwrap();
        session.set_adapters(&[0.0, 1.0]).unwrap();
        session.eval(&LONG_PROMPT[..12]).unwrap();
        assert_eq!(session.applied().next_change(0), PROMPT.len());
        assert_eq!(session.applied().at(8)[..], [0.5, 0.25]);
        assert_eq!(session.applied().at(9)[..], [0.0, 1.0]);
        session.truncate(0);
        assert_eq!(session.applied().at(0)[..], [0.0, 1.0]);
        session.eval(&LONG_PROMPT).unwrap();
        let expected = logits_with(&model, &[0.0, 1.0], &LONG_PROMPT);
        assert_eq!(session.logits(), expected, "{arch}");
        assert!(session.set_adapters(&[1.0]).is_err());
        assert!(session.set_adapters(&[1.0, f32::NAN]).is_err());
        assert_eq!(session.adapters()[..], [0.0, 1.0]);
    }
}

#[test]
fn what_was_read_with_other_scales_is_read_again() {
    let model = with_two("llama", &[]);
    let options = Options {
        max_tokens: 6,
        ..Options::default()
    };
    let mut session = session(&model, 1, 8, None);
    let mut answer = |scales: &[f32], prompt: &[u32]| {
        session.set_adapters(scales).unwrap();
        let stats = run_tokens(&mut session, prompt, &options, |_| true).unwrap();
        (stats.reused_tokens, session.tokens().to_vec())
    };
    let (_, first) = answer(&[1.0, 0.0], &LONG_PROMPT);
    assert_eq!(answer(&[1.0, 0.0], &LONG_PROMPT), (39, first.clone()));
    let (reused, other) = answer(&[0.0, 1.0], &LONG_PROMPT);
    assert_eq!(reused, 0);
    assert_ne!(other, first);
    // A conversation that goes on with others keeps what it has.
    assert_eq!(answer(&[1.0, 0.0], &LONG_PROMPT), (0, first));
}

/// The prompt that the tests turn an adapter on in, and its tokens. They are
/// there twice, and only the last ones count.
const INVOCATION: [u32; 3] = [33, 34, 35];
const TURNED_ON: usize = 24;

fn invoking() -> Vec<u32> {
    let mut prompt = LONG_PROMPT.to_vec();
    prompt[4..7].copy_from_slice(&INVOCATION);
    prompt[TURNED_ON..TURNED_ON + 3].copy_from_slice(&INVOCATION);
    prompt
}

#[test]
fn tokens_turn_an_adapter_on() {
    let prompt = invoking();
    for arch in ["llama", "qwen2moe", "lfm2", "mamba2"] {
        let model = with_two(arch, &INVOCATION);
        let (off, on): ([f32; 2], [f32; 2]) = ([0.5, 0.0], [0.5, 0.25]);
        // Read by hand, in two parts.
        let mut by_hand = session(&model, 1, 8, None);
        by_hand.adapt(Applied::everywhere(off.as_slice().into()));
        by_hand.eval(&prompt[..TURNED_ON]).unwrap();
        let mut applied = Applied::everywhere(off.as_slice().into());
        applied.change(TURNED_ON, on.as_slice().into());
        by_hand.adapt(applied);
        by_hand.eval(&prompt[TURNED_ON..]).unwrap();
        // It does nothing before, and nothing where it is not asked for.
        let plan = model.adapters().over(&prompt, model.adapters().scales());
        assert_eq!(&plan, by_hand.applied());
        let without = model
            .adapters()
            .over(&LONG_PROMPT, model.adapters().scales());
        assert_eq!(without, Applied::everywhere(off.as_slice().into()));
        // A session that only evaluates leaves it out.
        let plain = logits(&model, &prompt, 1, 8);
        assert_eq!(plain, logits_with(&model, &off, &prompt), "{arch}");
        assert_ne!(plain, by_hand.logits(), "{arch}");
        // An answer has it from the last place on.
        let mut own = session(&model, 1, 8, None);
        let options = Options {
            prompt_only: true,
            ..Options::default()
        };
        run_tokens(&mut own, &prompt, &options, |_| true).unwrap();
        let expected = exact(by_hand.logits());
        assert!(relative_error(own.logits(), &expected) < 1e-4, "{arch}");
        assert_eq!(own.applied(), by_hand.applied(), "{arch}");
        // Of a text without the last ones, those before the first stay.
        let mut next = prompt[..TURNED_ON].to_vec();
        next.extend([2, 3, 4]);
        let stats = run_tokens(&mut own, &next, &options, |_| true).unwrap();
        assert_eq!(stats.reused_tokens, 4, "{arch}");
    }
}

#[test]
fn the_tokens_that_come_last_turn_their_adapter_on() {
    let bytes = TinyModel::new("llama", TensorType::F32).build();
    let mut model = Model::from_bytes(bytes.clone()).unwrap();
    let lists: [&[u32]; 4] = [&[], &[7, 8], &[6, 7, 8], &[9]];
    for (salt, tokens) in lists.iter().enumerate() {
        let (mut builder, _) = adapter_and_merged(&bytes, 1.0, salt as u64, changed);
        if !tokens.is_empty() {
            builder.u32s("adapter.alora.invocation_tokens", tokens);
        }
        model.adapt_from(gguf(builder), 1.0).unwrap();
        assert_eq!(model.adapters().list()[salt].invocation, *tokens);
    }
    let of = |prompt: &[u32], scales: [f32; 4]| {
        let applied = model.adapters().over(prompt, &Scales::from(scales));
        let runs = applied.runs().iter();
        runs.map(|(start, scales)| (*start, scales.to_vec()))
            .collect::<Vec<_>>()
    };
    let always = vec![1.0, 0.0, 0.0, 0.0];
    let all = [1.0; 4];
    assert_eq!(of(&[1, 7, 5], all), [(0, always.clone())]);
    let second = vec![1.0, 1.0, 0.0, 0.0];
    assert_eq!(
        of(&[1, 7, 8, 5], all),
        [(0, always.clone()), (1, second.clone())]
    );
    // Of two that end at the same place, the longer.
    let third = vec![1.0, 0.0, 1.0, 0.0];
    let both = [1, 9, 6, 7, 8, 5];
    assert_eq!(of(&both, all), [(0, always.clone()), (2, third)]);
    // One that is left out turns nothing on.
    let without = [1.0, 1.0, 0.0, 1.0];
    assert_eq!(of(&both, without), [(0, always.clone()), (3, second)]);
    // At the start of a prompt it holds everywhere.
    assert_eq!(of(&[9, 1], all), [(0, vec![1.0, 0.0, 0.0, 1.0])]);
}

#[test]
fn places_keep_their_scales() {
    let of = |scale: f32| -> Scales { [scale].into() };
    let mut applied = Applied::everywhere(of(1.0));
    applied.change(10, of(2.0));
    applied.change(20, of(3.0));
    let starts = |applied: &Applied| -> Vec<(usize, f32)> {
        let runs = applied.runs().iter();
        runs.map(|(start, scales)| (*start, scales[0])).collect()
    };
    assert_eq!(starts(&applied), [(0, 1.0), (10, 2.0), (20, 3.0)]);
    assert_eq!((applied.next_change(0), applied.next_change(10)), (10, 20));
    assert_eq!(applied.next_change(20), usize::MAX);
    // The same up to where one changes and the other does not.
    let mut other = Applied::everywhere(of(1.0));
    assert_eq!((applied.same(&other), other.same(&applied)), (10, 10));
    other.change(10, of(2.0));
    assert_eq!(applied.same(&other), 20);
    assert_eq!(applied.same(&applied), usize::MAX);
    assert_eq!(applied.same(&Applied::everywhere(of(5.0))), 0);
    // A shift takes places out, and what began among them begins there.
    let shifted = |keep: usize, discard: usize| {
        let mut moved = applied.clone();
        moved.shift(keep, discard);
        starts(&moved)
    };
    assert_eq!(shifted(4, 3), [(0, 1.0), (7, 2.0), (17, 3.0)]);
    assert_eq!(shifted(4, 8), [(0, 1.0), (4, 2.0), (12, 3.0)]);
    assert_eq!(shifted(4, 30), [(0, 1.0), (4, 3.0)]);
    assert_eq!(shifted(0, 30), [(0, 3.0)]);
    // A cut lets the last hold from there on.
    for (place, expected) in [
        (25, vec![(0, 1.0), (10, 2.0), (20, 3.0)]),
        (20, vec![(0, 1.0), (10, 2.0), (20, 3.0)]),
        (15, vec![(0, 1.0), (10, 2.0), (15, 3.0)]),
        (0, vec![(0, 3.0)]),
    ] {
        let mut cut = applied.clone();
        cut.cut(place);
        assert_eq!(starts(&cut), expected, "{place}");
    }
}

/// An adapter that changes the embeddings of a Llama model of this width and
/// vocabulary, with its two matrices: a row for each token, and one for each channel.
pub fn of_embeddings(d: usize, vocab: usize) -> (Builder, Vec<f32>, Vec<f32>) {
    let mut rng = Rng(9);
    let a = rng.floats(vocab * RANK, -0.4, 0.4);
    let b = rng.floats(d * RANK, -0.4, 0.4);
    let mut builder = Builder::new();
    builder
        .string("general.type", "adapter")
        .string("general.architecture", "llama")
        .string("adapter.type", "lora")
        .f32("adapter.lora.alpha", ALPHA);
    builder.tensor_f32("token_embd.weight.lora_a", &[RANK as u64, vocab as u64], &a);
    builder.tensor_f32("token_embd.weight.lora_b", &[RANK as u64, d as u64], &b);
    (builder, a, b)
}

#[test]
fn an_adapter_of_the_embeddings_leaves_the_scores_alone() {
    // A model with an output matrix of its own, and one that scores with the
    // embeddings.
    for tied in [false, true] {
        let mut spec = TinyModel::new("llama", TensorType::F32);
        spec.tied = tied;
        let bytes = spec.build();
        let model = Model::from_bytes(bytes.clone()).unwrap();
        let d = model.config().n_embd;
        let (builder, a, b) = of_embeddings(d, model.config().n_vocab);
        let mut adapted = Model::from_bytes(bytes).unwrap();
        adapted.adapt_from(gguf(builder), 0.5).unwrap();
        // The rows it is to read, made here.
        let mut rows = Vec::new();
        for &token in &LONG_PROMPT {
            let mut row = model.token_row(token).unwrap();
            for (channel, value) in row.iter_mut().enumerate() {
                let (a, b) = (&a[token as usize * RANK..], &b[channel * RANK..]);
                let product: f32 = (0..RANK).map(|k| a[k] * b[k]).sum();
                *value += 0.5 * ALPHA / RANK as f32 * product;
            }
            rows.extend(row);
        }
        let mut given = session(&Arc::new(model), 1, 8, None);
        given.eval_embeddings(&rows).unwrap();
        let expected = exact(given.logits());
        let adapted = Arc::new(adapted);
        let error = relative_error(&logits(&adapted, &LONG_PROMPT, 1, 8), &expected);
        assert!(error < 2e-4, "tied {tied}: error {error}");
        let row = adapted.token_row(LONG_PROMPT[3]).unwrap();
        assert!(relative_error(&row, &exact(&rows[3 * d..4 * d])) < 1e-6);
    }
}

#[test]
fn conversations_of_other_scales_share_what_runs_them() {
    let model = with_two("qwen3", &[]);
    let choices: [[f32; 2]; 3] = [[1.0, 0.0], [0.0, 0.0], [0.5, 1.0]];
    let first = session(&model, 2, 16, None);
    let mut sessions: Vec<Session> = (1..7).map(|_| first.sibling()).collect();
    sessions.push(first);
    std::thread::scope(|scope| {
        for (index, mut session) in sessions.into_iter().enumerate() {
            let (model, scales) = (&model, choices[index % 3]);
            scope.spawn(move || {
                session.set_adapters(&scales).unwrap();
                session.eval(&LONG_PROMPT[..5 + index]).unwrap();
                let mut alone = super::session(model, 2, 16, None);
                alone.set_adapters(&scales).unwrap();
                alone.eval(&LONG_PROMPT[..5 + index]).unwrap();
                assert_eq!(session.logits(), alone.logits());
                for token in PROMPT {
                    session.eval(&[token]).unwrap();
                    alone.eval(&[token]).unwrap();
                    assert_eq!(session.logits(), alone.logits(), "session {index}");
                }
            });
        }
    });
}

#[test]
fn starts_and_saved_contexts_know_their_scales() {
    let model = with_two("llama", &INVOCATION);
    let long: Vec<u32> = (0..300u32).map(|i| 3 + (i * 7 + i / 11) % 29).collect();
    let mut prompt = long.clone();
    prompt[250..253].copy_from_slice(&INVOCATION);
    let adapters = model.adapters();
    let plan = adapters.over(&prompt, adapters.scales());
    let mut session = session(&model, 1, 32, None);
    session.adapt(plan.clone());
    session.eval(&prompt).unwrap();
    assert_eq!(session.held(&prompt, &plan), 300);
    // For the same text without the tokens, what is before them.
    let without = adapters.over(&long, adapters.scales());
    assert_eq!(session.held(&long, &without), 250);
    let other = adapters.over(&prompt, &[0.5, 0.0].into());
    assert_eq!(session.held(&prompt, &other), 250);
    assert_eq!(
        session.held(&prompt, &Applied::everywhere([1.0, 1.0].into())),
        0
    );
    // Another conversation goes on from its start.
    let start = session.start().unwrap();
    let shared = start.held(&prompt, &plan);
    assert_eq!(shared, 256);
    assert_eq!(start.held(&prompt, &without), 250);
    let mut second = session.sibling();
    assert!(second.go_on_from(&start, shared));
    assert_eq!(second.applied().next_change(0), 250);
    second.adapt(plan.clone());
    assert_eq!(second.tokens().len(), 256);
    second.eval(&prompt[256..]).unwrap();
    let expected = exact(session.logits());
    assert!(relative_error(second.logits(), &expected) < 1e-4);
    // A file has them too. What is read next has the session's own.
    let file = saved(&session);
    let mut restored = super::session(&model, 1, 32, None);
    restored.set_adapters(&[1.0, 0.0]).unwrap();
    restored.restore(&mut &file[..]).unwrap();
    assert_eq!(restored.applied().same(&plan), 300);
    assert_eq!(restored.applied().at(300)[..], [1.0, 0.0]);
    restored.adapt(plan);
    assert_eq!(restored.tokens().len(), 300);
    restored.eval(&[3]).unwrap();
    session.eval(&[3]).unwrap();
    assert_eq!(restored.logits(), session.logits());
    // One that ends early leaves an empty context.
    for len in [file.len() - 3, file.len() - 12, file.len() - 30] {
        assert!(restored.restore(&mut &file[..len]).is_err());
        assert!(restored.tokens().is_empty());
    }
}

#[test]
fn a_shift_keeps_the_adapters_of_what_stays() {
    // One that moves its keys, and one that has to read again.
    for arch in ["llama", "gpt2"] {
        let model = with_two(arch, &INVOCATION);
        let prompt = invoking();
        let mut session = session(&model, 1, 8, None);
        session.adapt(model.adapters().over(&prompt, model.adapters().scales()));
        session.eval(&prompt).unwrap();
        session.shift(2, 10);
        assert_eq!(session.tokens().len(), prompt.len() - 10);
        assert_eq!(session.applied().next_change(0), TURNED_ON - 10, "{arch}");
        assert_eq!(session.applied().at(TURNED_ON - 10)[..], [0.5, 0.25]);
        if arch == "gpt2" {
            let mut again = super::session(&model, 1, 8, None);
            again.adapt(session.applied().clone());
            again.eval(session.tokens()).unwrap();
            session.eval(&[3]).unwrap();
            again.eval(&[3]).unwrap();
            let expected = exact(again.logits());
            assert!(relative_error(session.logits(), &expected) < 1e-4);
        }
    }
}
