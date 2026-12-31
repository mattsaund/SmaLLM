//! Whole files against those of llama.cpp.
//!
//! The models are in `samples.rs`. `tests/golden/convert.txt` has the checksum of what
//! llama.cpp's `convert_hf_to_gguf.py` makes of each one, and of what
//! `convert_lora_to_gguf.py` makes of an adapter for it. To write it anew:
//!
//! ```sh
//! SMALLM_LLAMA_CONVERT="python3 /path/to/convert_hf_to_gguf.py" \
//!     cargo test --lib convert::tests::record -- --ignored
//! ```

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::samples::{self, MODELS, Model};
use super::*;
use crate::checksum::Checksum;
use crate::model::Adapters;
use crate::tensor::quant::dequantize_row;

/// The types that the models are converted to. All of them are only tried with the
/// first few models, as the numbers become the same ones in the others.
const TYPES: [&str; 4] = ["auto", "f32", "f16", "bf16"];
const TYPES_OF_ADAPTERS: [&str; 4] = ["f32", "f16", "bf16", "q8_0"];
const WITH_ALL_TYPES: [&str; 3] = [
    "Tiny-Llama-3B-Instruct-v0.2",
    "Qwen2-tiny",
    "gemma-2-tiny-it",
];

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

/// Models whose adapters come out wrong in llama.cpp's converter. It turns the matrices of a
/// GPT-2 once too often, and writes the model itself in place of the adapter for a
/// Ministral 3. `adapters_add_what_they_add_to_the_original` has all of them.
const WRONG_ADAPTER: [&str; 2] = ["gpt2-tiny", "Ministral-3-tiny-2512"];

/// What stands in the place of a checksum where llama.cpp's converter gives up. It does so
/// with the adapters of a few models.
const FAILS: &str = "fails";

/// A file that is compared with the one of llama.cpp's converter.
#[derive(Clone, Copy)]
struct Try {
    model: &'static Model,
    ty: &'static str,
    /// Whether it is an adapter for the model.
    is_adapter: bool,
}

/// Everything that is tried.
fn tries() -> impl Iterator<Item = Try> {
    MODELS.iter().flat_map(|model| {
        let has_all = WITH_ALL_TYPES.contains(&model.name);
        let count = if has_all { 4 } else { 1 };
        let has_adapter = !WRONG_ADAPTER.contains(&model.name);
        let adapters = if has_adapter { count } else { 0 };
        let one = move |ty: &'static str, is_adapter| Try {
            model,
            ty,
            is_adapter,
        };
        let models = TYPES[..count].iter().map(move |ty| one(ty, false));
        let adapters = TYPES_OF_ADAPTERS[..adapters].iter();
        models.chain(adapters.map(move |ty| one(ty, true)))
    })
}

impl Try {
    /// What its line begins with.
    fn start(self) -> String {
        let what = if self.is_adapter { "+LoRA" } else { "" };
        format!("{}{what} {} ", self.model.name, self.ty)
    }

    /// Writes the model and the adapter, if it is one, into two new folders in `folder`,
    /// and returns those. Much is read from their names.
    fn write(self, folder: &Path) -> [PathBuf; 2] {
        let name = self.model.name;
        let own = folder.join(name);
        std::fs::create_dir_all(&own).unwrap();
        self.model.write(&own);
        let adapter = folder.join(format!("{name}-lora"));
        if self.is_adapter {
            let with_table = WITH_TABLE.contains(&name);
            self.model
                .write_adapter(&adapter, left_out(name), with_table);
        }
        [own, adapter]
    }

    fn ours(self, [model, adapter]: &[PathBuf; 2]) -> Vec<u8> {
        match self.is_adapter {
            true => converted_adapter(adapter, model, self.ty),
            false => converted(model, self.ty),
        }
    }
}

fn named(name: &str) -> &'static Model {
    MODELS.iter().find(|model| model.name == name).unwrap()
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

/// The files are those of `convert_hf_to_gguf.py` and `convert_lora_to_gguf.py`, to the last
/// byte.
#[test]
fn files_are_those_of_llama_cpp() {
    let folder = folder("converted");
    let golden = include_str!("../../tests/golden/convert.txt");
    let golden: Vec<&str> = golden
        .lines()
        .filter(|line| !line.starts_with('#'))
        .collect();
    let mut wrong = Vec::new();
    for one in tries() {
        let own = folder.join("one");
        let folders = one.write(&own);
        let line = one.start() + &checksum(&one.ours(&folders));
        let has = |line: String| golden.contains(&&line[..]);
        if !has(line.clone()) && !has(one.start() + FAILS) {
            wrong.push(line);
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
        "gpt-oss-tiny",
    ] {
        steps_make_no_difference(named(name));
    }
}

fn steps_make_no_difference(model: &Model) {
    let folder = folder("one-step");
    model.write(&folder);
    let pool = ThreadPool::new(2);
    let first = Gguf::from_bytes(converted(&folder, "auto")).unwrap();
    for mix in [Mix::Q4KM, Mix::Q8_0, Mix::F16, Mix::Mxfp4Moe] {
        let mut options = quantize::Options::new(mix);
        // Those of gpt-oss have 4 bits to begin with.
        options.again = true;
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

/// The experts of gpt-oss keep their 4 bits, unless they are to be rounded again.
#[test]
fn packed_weights_are_kept() {
    let folder = folder("packed");
    named("gpt-oss-tiny").write(&folder);
    let of = |mix| {
        let options = Options {
            mix,
            ..Options::default()
        };
        Conversion::new(&folder, &options).unwrap()
    };
    for mix in [None, Some(Mix::F16), Some(Mix::F32)] {
        let model = of(mix);
        assert!(model.is_whole());
        assert_eq!(model.mix(), Mix::Mxfp4Moe);
    }
    // All else gets 8 bits when their type is asked for by its name.
    let model = of(Some(Mix::Mxfp4Moe));
    assert!(!model.is_whole());
    let (file, options) = (model.file().unwrap(), quantize::Options::new(model.mix()));
    let plan = model.plan(&file, &options).unwrap();
    let mut packed = 0;
    for change in plan.changes() {
        let is_expert = change.name.ends_with("_exps.weight");
        let is_matrix = change.dims.len() > 1 && !change.name.contains("gate_inp");
        match (is_expert, is_matrix) {
            (true, _) => assert_eq!(change.from, TensorType::Mxfp4.id()),
            (_, true) if change.name.ends_with(".weight") => {
                assert_eq!(change.to, TensorType::Q8_0.id(), "{}", change.name);
            }
            _ => assert_eq!(change.to, change.from, "{}", change.name),
        }
        if is_expert {
            assert_eq!(change.to, change.from);
            packed += 1;
        }
    }
    // Three matrices in each of the two layers.
    assert_eq!(packed, 6);

    let model = of(Some(Mix::Q4KM));
    let (file, options) = (model.file().unwrap(), quantize::Options::new(model.mix()));
    let error = model.plan(&file, &options).err().unwrap().to_string();
    assert!(error.contains("MXFP4_MOE keeps them"), "{error}");
    std::fs::remove_dir_all(&folder).unwrap();
}

/// Converts the adapter in `folder` for the model in `base`.
fn converted_adapter(folder: &Path, base: &Path, ty: &str) -> Vec<u8> {
    let options = Options {
        mix: Mix::from_name(ty),
        base: Some(base.to_path_buf()),
        ..Options::default()
    };
    let adapter = Conversion::new(folder, &options).unwrap();
    let mut file = Vec::new();
    let pool = ThreadPool::new(2);
    adapter.write_to(&mut file, &pool, &mut |_| {}).unwrap();
    file
}

/// All tensors in the files of a folder, by their names.
fn tensors_in(weights: &Weights) -> BTreeMap<String, samples::Tensor> {
    let read = |(index, weight): (usize, &weights::Weight)| {
        let mut values = vec![0.0; weight.shape.iter().product()];
        weights.read(index, 0, 1, &mut values);
        let ty = match weight.number {
            weights::Number::U8 => "U8",
            _ => "F32",
        };
        let tensor = (weight.name.clone(), ty, weight.shape.clone(), values);
        (weight.name.clone(), tensor)
    };
    weights.list.iter().enumerate().map(read).collect()
}

/// How much of a product is added to the matrix with a name.
type Gain<'a> = &'a dyn Fn(&str) -> f32;

/// Adds the adapter in `folder` to the model in `base`, which has the matrices of a GPT-2
/// `turned`. `gain` says how much of the product is added to the matrix with a name.
fn merge(base: &Path, folder: &Path, turned: &str, gain: Gain<'_>) {
    let mut model = tensors_in(&Weights::open(base).unwrap());
    let path = folder.join("adapter_model.safetensors");
    let adapter = tensors_in(&Weights::of_adapter(&path).unwrap());
    for (name, (_, _, shape, a)) in &adapter {
        let own = name.strip_prefix("base_model.model.").unwrap();
        let (module, ending, is_table) = match own.split_once(".lora_") {
            Some((module, "A.weight")) => (module, "lora_B.weight", false),
            Some((module, "embedding_A")) => (module, "lora_embedding_B", true),
            Some(_) => continue,
            None => {
                model.get_mut(own).unwrap().3.clone_from(a);
                continue;
            }
        };
        let &[rank, inputs] = &shape[..] else {
            panic!("{name} is no matrix");
        };
        let b = &adapter[&format!("base_model.model.{module}.{ending}")].3;
        let matrix = &mut model.get_mut(&format!("{module}.weight")).unwrap().3;
        let outputs = b.len() / rank;
        assert_eq!(matrix.len(), outputs * inputs, "{name}");
        let is_turned = is_table || (!turned.is_empty() && module.contains(turned));
        for (at, value) in matrix.iter_mut().enumerate() {
            let (output, input) = match is_turned {
                true => (at % outputs, at / outputs),
                false => (at / inputs, at % inputs),
            };
            let product = |k: usize| b[output * rank + k] * a[k * inputs + input];
            *value += gain(module) * (0..rank).map(product).sum::<f32>();
        }
    }
    for entry in std::fs::read_dir(base).unwrap() {
        let path = entry.unwrap().path();
        if path.to_str().unwrap().contains(".safetensors") {
            std::fs::remove_file(path).unwrap();
        }
    }
    let model: Vec<samples::Tensor> = model.into_values().collect();
    let file = samples::safetensors(&model);
    std::fs::write(base.join("model.safetensors"), file).unwrap();
}

/// The values of a tensor in a GGUF file.
fn values_of(file: &Gguf, name: &str) -> Vec<f32> {
    let tensor = file.tensor(name).unwrap();
    let mut values = vec![0.0; tensor.dims.iter().product()];
    let row = tensor.size / tensor.rows();
    let rows = file.tensor_data(tensor).chunks_exact(row);
    for (row, out) in rows.zip(values.chunks_exact_mut(tensor.cols())) {
        dequantize_row(tensor.ty.unwrap(), row, out);
    }
    values
}

/// Checks that the file of an adapter adds to the file of the model what was added to the
/// model that `after` was made of. Returns how many matrices that were.
fn check_adapter(name: &str, before: &Gguf, after: &Gguf, adapter: &Gguf) -> usize {
    let alpha = adapter.get_f32("adapter.lora.alpha").unwrap();
    let mut changed = 0;
    for tensor in before
        .tensors()
        .iter()
        .filter(|tensor| tensor.ty == Some(TensorType::F32))
    {
        let (mut expected, found) = (
            values_of(before, &tensor.name),
            values_of(after, &tensor.name),
        );
        let half = |half: &str| adapter.tensor(&format!("{}.{half}", tensor.name));
        if let (Some(a), Some(b)) = (half("lora_a"), half("lora_b")) {
            changed += 1;
            let rank = b.dims[0];
            let (a, b) = (values_of(adapter, &a.name), values_of(adapter, &b.name));
            // A matrix of one row may be a vector.
            let (cols, rows) = (tensor.dims[0], tensor.dims.get(1).map_or(1, |rows| *rows));
            let gain = alpha / rank as f32;
            for (at, value) in expected.iter_mut().enumerate() {
                let (row, col) = (at / cols, at % cols);
                // Each expert has two matrices of its own.
                let first = row / rows * rank;
                let product = |k: usize| match tensor.name == "token_embd.weight" {
                    true => a[row * rank + k] * b[col * rank + k],
                    false => b[row * rank + k] * a[(first + k) * cols + col],
                };
                *value += gain * (0..rank).map(product).sum::<f32>();
            }
        } else if let Some(norm) = adapter.tensor(&tensor.name) {
            expected = values_of(adapter, &norm.name);
        }
        for (at, (found, expected)) in found.iter().zip(&expected).enumerate() {
            assert!(
                (found - expected).abs() < 2e-4,
                "{name}, {} [{at}]: {found} {expected}",
                tensor.name
            );
        }
    }
    changed
}

/// Models whose GGUF files say too little for an adapter. A Falcon-H1 has factors that are in
/// its weights there.
const SAY_TOO_LITTLE: [&str; 1] = ["Falcon-H1-tiny-Instruct"];

/// What an adapter adds to a model with its new file is what becomes of the original
/// matrices when it is added to those.
#[test]
fn adapters_add_what_they_add_to_the_original() {
    let folder = folder("adapters");
    for model in &MODELS {
        // Only seen when something is wrong with it.
        println!("{}", model.name);
        let (base, adapter) = (folder.join(model.name), folder.join("adapter"));
        std::fs::create_dir(&base).unwrap();
        model.write(&base);
        let with_table = WITH_TABLE.contains(&model.name);
        model.write_adapter(&adapter, left_out(model.name), with_table);
        let file = folder.join("adapter.gguf");
        std::fs::write(&file, converted_adapter(&adapter, &base, "f32")).unwrap();
        let new = Gguf::open(&file).unwrap();
        // The model has all of its numbers in 32 bits from here on.
        let turned = if model.name == "gpt2-tiny" { ".c_" } else { "" };
        merge(&base, &adapter, turned, &|_| 0.0);
        let before = Gguf::from_bytes(converted(&base, "f32")).unwrap();
        // The engine takes it, and the folder, unless the model's file says too little.
        for path in [&file, &adapter] {
            let loaded = Adapters::default().load(&before, path, 1.0);
            let may_fail = path == &adapter && SAY_TOO_LITTLE.contains(&model.name);
            if let Err(error) = loaded {
                assert!(may_fail, "{}: {error}", model.name);
            }
        }
        merge(&base, &adapter, turned, &|_| 6.0 / samples::RANK as f32);
        let after = Gguf::from_bytes(converted(&base, "f32")).unwrap();
        let changed = check_adapter(model.name, &before, &after, &new);
        let pairs = new
            .tensors()
            .iter()
            .filter(|tensor| tensor.name.ends_with(".lora_a"));
        assert_eq!(changed, pairs.count(), "{}", model.name);
        assert!(changed > 2, "{}", model.name);
        std::fs::remove_dir_all(&base).unwrap();
        std::fs::remove_dir_all(&adapter).unwrap();
    }
    std::fs::remove_dir_all(&folder).unwrap();
}

/// A GGUF file of the model says what an adapter needs as well as its `config.json`.
#[test]
fn an_adapter_only_needs_the_file_of_its_model() {
    let folder = folder("adapter-for-file");
    let mut wrong = Vec::new();
    for model in &MODELS {
        let (base, adapter) = (folder.join(model.name), folder.join("adapter"));
        std::fs::create_dir(&base).unwrap();
        model.write(&base);
        let with_table = WITH_TABLE.contains(&model.name);
        model.write_adapter(&adapter, left_out(model.name), with_table);
        let expected = converted_adapter(&adapter, &base, "auto");
        let file = folder.join("model.gguf");
        std::fs::write(&file, converted(&base, "auto")).unwrap();
        let options = Options {
            base: Some(file.clone()),
            ..Options::default()
        };
        let got = Conversion::new(&adapter, &options);
        let pool = ThreadPool::new(1);
        let got = got.and_then(|got| {
            let mut bytes = Vec::new();
            got.write_to(&mut bytes, &pool, &mut |_| {})?;
            Ok(bytes)
        });
        let refuses = SAY_TOO_LITTLE.contains(&model.name);
        match got {
            Ok(bytes) if bytes == expected && !refuses => {}
            Err(_) if refuses => {}
            Ok(_) => wrong.push(format!("{}: another file", model.name)),
            Err(error) => wrong.push(format!("{}: {error}", model.name)),
        }
        std::fs::remove_dir_all(&base).unwrap();
        std::fs::remove_dir_all(&adapter).unwrap();
    }
    std::fs::remove_dir_all(&folder).unwrap();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The settings of an adapter say how much of it is added, and may do so for each matrix.
#[test]
fn an_adapter_is_as_strong_as_it_says() {
    let folder = folder("strengths");
    let (base, adapter) = (folder.join("base"), folder.join("adapter"));
    let model = &MODELS[0];
    let rank = samples::RANK as f32;
    let by_root = |_: &str| 6.0 / rank.sqrt();
    // The first name that fits counts, and it may be a pattern.
    let by_name = |module: &str| match module {
        _ if module.ends_with(".k_proj") => 3.0 / rank,
        "model.layers.1.mlp.down_proj" => 12.0 / rank,
        _ if module.ends_with(".mlp.down_proj") => 6.0 / rank,
        _ => 8.0 / rank,
    };
    let names = r#""alpha_pattern": {"k_proj": 3, "layers.1.mlp.down_proj": 12,
        "mlp.down_proj": 6, "(q|v|o|gate|up)_proj": 8.0, "q_proj": 100, "proj": 100}"#;
    let gains: [(&str, &str, Gain<'_>); 2] = [
        ("\"use_rslora\": false", "\"use_rslora\": true", &by_root),
        ("\"alpha_pattern\": {}", names, &by_name),
    ];
    for (old, new, gain) in gains {
        std::fs::create_dir_all(&base).unwrap();
        model.write(&base);
        model.write_adapter(&adapter, &[], false);
        let path = adapter.join("adapter_config.json");
        let config = std::fs::read_to_string(&path).unwrap();
        assert!(config.contains(old));
        std::fs::write(&path, config.replace(old, new)).unwrap();
        let file = Gguf::from_bytes(converted_adapter(&adapter, &base, "f32")).unwrap();
        merge(&base, &adapter, "", &|_| 0.0);
        let before = Gguf::from_bytes(converted(&base, "f32")).unwrap();
        merge(&base, &adapter, "", gain);
        let after = Gguf::from_bytes(converted(&base, "f32")).unwrap();
        assert!(check_adapter(new, &before, &after, &file) > 10);
        std::fs::remove_dir_all(&base).unwrap();
    }
    std::fs::remove_dir_all(&folder).unwrap();
}

/// An adapter that would not work as a file is refused with a reason, and one is found by
/// its own settings.
#[test]
fn an_adapter_is_taken_or_refused_with_a_reason() {
    let folder = folder("adapter-refused");
    let (base, own) = (folder.join("base"), folder.join("Some-Tiny-LoRA-v1.2"));
    std::fs::create_dir_all(&base).unwrap();
    let model = &MODELS[0];
    model.write(&base);
    model.write_adapter(&own, &[], false);
    assert!(Conversion::is_adapter(&own) && !Conversion::is_adapter(&base));
    let path = own.join("adapter_config.json");
    let config = std::fs::read_to_string(&path).unwrap();
    let with_base = Options {
        base: Some(base.clone()),
        ..Options::default()
    };
    let answer = |options: &Options| match Conversion::new(&own, options) {
        Ok(adapter) => adapter.file_name(),
        Err(error) => error.to_string(),
    };
    let taken = "Some-Tiny-v1.2-F16-LoRA.gguf";
    assert_eq!(answer(&with_base), taken);
    let error = answer(&Options::default());
    assert!(
        error.contains("somebody/a-model") && error.contains("--base"),
        "{error}"
    );
    // Of the model only its settings are needed, wherever they are.
    for entry in std::fs::read_dir(&base).unwrap() {
        let path = entry.unwrap().path();
        if path.file_name().unwrap() != "config.json" {
            std::fs::remove_file(path).unwrap();
        }
    }
    let settings = |old: &str, new: &str| {
        assert!(config.contains(old), "{old}");
        std::fs::write(&path, config.replace(old, new)).unwrap();
    };
    let place = Json::string(base.to_str().unwrap()).to_text();
    settings("\"somebody/a-model\"", &place);
    assert_eq!(answer(&Options::default()), taken);

    for (old, new, reason) in [
        ("\"LORA\"", "\"IA3\"", "kind IA3"),
        ("\"use_dora\": false", "\"use_dora\": true", "use_dora"),
        (
            "\"init_lora_weights\": true",
            "\"init_lora_weights\": \"pissa_niter_16\"",
            "path_initial_model_for_weight_conversion",
        ),
        ("\"lora_alpha\": 6", "\"lora_alpha\": null", "lora_alpha"),
        (
            "\"alpha_pattern\": {}",
            "\"alpha_pattern\": {\"(\": 3}",
            "\"(\"",
        ),
    ] {
        settings(old, new);
        let error = answer(&with_base);
        assert!(error.contains(reason), "{new}: {error}");
    }
    std::fs::write(&path, &config).unwrap();
    let small = Options {
        mix: Some(Mix::Q4KM),
        ..with_base.clone()
    };
    let error = answer(&small);
    assert!(error.contains("other types than F32"), "{error}");

    // Tables of tokens that grew, a matrix without its other half, and one that no
    // language model has.
    let matrix = |name: &str| -> samples::Tensor {
        let name = format!("base_model.model.{name}");
        (name, "F32", vec![4, 4], vec![0.5; 16])
    };
    let half = "model.layers.0.self_attn.q_proj.lora_A.weight";
    let weights = own.join("adapter_model.safetensors");
    for (names, reason) in [
        (vec!["lm_head.modules_to_save.weight"], "table of tokens"),
        (vec![half], "only one of the two"),
        (
            vec!["model.layers.0.self_attn.q_proj.weight"],
            "no part of a LoRA adapter",
        ),
        (
            vec![
                "model.layers.0.odd.lora_A.weight",
                "model.layers.0.odd.lora_B.weight",
            ],
            "model.layers.0.odd.weight",
        ),
    ] {
        let tensors: Vec<samples::Tensor> = names.iter().map(|name| matrix(name)).collect();
        std::fs::write(&weights, samples::safetensors(&tensors)).unwrap();
        let error = answer(&with_base);
        assert!(error.contains(reason), "{names:?}: {error}");
    }
    std::fs::rename(&weights, own.join("adapter_model.bin")).unwrap();
    let error = answer(&with_base);
    assert!(error.contains("adapter_model.safetensors"), "{error}");
    std::fs::remove_dir_all(&folder).unwrap();
}

/// Models whose adapters change the table of tokens and a norm, too.
const WITH_TABLE: [&str; 2] = ["Tiny-Llama-3B-Instruct-v0.2", "gemma-2-tiny-it"];

/// Matrices of a model that its adapter leaves out. The new file has two of them in one,
/// and two pairs of small ones make no pair.
fn left_out(model: &str) -> &'static [&'static str] {
    match model {
        "Qwen3.5-tiny" | "Qwen3.5-MoE-tiny" => &["in_proj_"],
        _ => &[],
    }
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

#[test]
fn a_model_names_only_what_is_in_its_folder() {
    let folder = Path::new("models/one");
    for own in ["1_Pooling", "./a.safetensors", "a/b.json"] {
        assert_eq!(inside(folder, own).unwrap(), folder.join(own));
    }
    assert_eq!(inside(folder, "").unwrap(), folder);
    for other in ["../a.safetensors", "a/../../b", "/a.safetensors", ".."] {
        let error = inside(folder, other).unwrap_err().to_string();
        assert!(error.contains(other), "{error}");
    }
}

/// Writes `tests/golden/convert.txt` with the program that `SMALLM_LLAMA_CONVERT` names,
/// as the text above says. With names in `SMALLM_ONLY`, such as `gpt2-tiny,pythia-tiny`, the
/// others keep their lines.
#[test]
#[ignore = "needs llama.cpp's converter"]
fn record() {
    let program = std::env::var("SMALLM_LLAMA_CONVERT").expect("where is convert_hf_to_gguf.py?");
    let only = std::env::var("SMALLM_ONLY").unwrap_or_default();
    let is_wanted = |name: &str| only.is_empty() || only.split(',').any(|other| other == name);
    let folder = folder("record-converted");
    let own = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/convert.txt");
    let old = std::fs::read_to_string(own).unwrap();

    // That program takes seconds for each file, so four of it run at a time.
    let tries: Vec<_> = tries().collect();
    let lines: Vec<Mutex<String>> = tries.iter().map(|_| Mutex::default()).collect();
    let (next, failed) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
    let work = || loop {
        let at = next.fetch_add(1, Ordering::Relaxed);
        let Some(one) = tries.get(at) else {
            break;
        };
        let start = one.start();
        let line = match is_wanted(one.model.name) {
            false => old.lines().find(|line| line.starts_with(&start)),
            true => None,
        };
        let line = match line {
            Some(line) => line.to_string(),
            None => match theirs(&program, &folder.join(at.to_string()), *one) {
                Ok(file) => format!("{start}{}", checksum(&file)),
                Err(said) => {
                    failed.lock().unwrap().push(format!("{start}: {said}"));
                    format!("{start}{FAILS}")
                }
            },
        };
        *lines[at].lock().unwrap() = line;
    };
    std::thread::scope(|scope| (0..4).for_each(|_| drop(scope.spawn(work))));
    std::fs::remove_dir_all(&folder).unwrap();
    let mut text = "# Checksums (XXH64) of the files that llama.cpp's convert_hf_to_gguf.py makes \
                    of the\n# models in src/convert/samples.rs, and convert_lora_to_gguf.py of an \
                    adapter for each.\n# src/convert/tests.rs says how to write it.\n"
        .to_string();
    for line in lines {
        text += &line.into_inner().unwrap();
        text.push('\n');
    }
    std::fs::write(own, text).unwrap();
    eprintln!("{}", failed.into_inner().unwrap().join("\n"));
}

/// What llama.cpp's converter makes of a model or an adapter, which gets its own `folder`, or
/// the last thing it says when it fails. With a folder in `SMALLM_KEEP` a file of ours that differs is
/// kept there, next to theirs.
fn theirs(program: &str, folder: &Path, one: Try) -> std::result::Result<Vec<u8>, String> {
    let folders = one.write(folder);
    let new = folder.join("new.gguf");
    let program = match one.is_adapter {
        true => program.replace("convert_hf_to_gguf", "convert_lora_to_gguf"),
        false => program.to_string(),
    };
    let words: Vec<&str> = program.split_whitespace().collect();
    let mut command = Command::new(words[0]);
    command.args(&words[1..]);
    match (&folders, one.is_adapter) {
        ([model, adapter], true) => command.arg(adapter).arg("--base").arg(model),
        ([model, _], false) => command.arg(model),
    };
    command.arg("--outfile").arg(&new);
    command.args(["--outtype", one.ty]);
    let output = command.output().unwrap();
    if !output.status.success() {
        let said = String::from_utf8_lossy(&output.stderr);
        return Err(said.trim().lines().last().unwrap_or_default().to_string());
    }
    let file = std::fs::read(&new).unwrap();
    if let Ok(kept) = std::env::var("SMALLM_KEEP") {
        let ours = one.ours(&folders);
        if ours != file {
            for (whose, file) in [("ours", &ours), ("theirs", &file)] {
                let name = format!("{}.{whose}", one.start().trim_end().replace(' ', "-"));
                std::fs::write(Path::new(&kept).join(name), file).unwrap();
            }
        }
    }
    std::fs::remove_dir_all(folder).unwrap();
    Ok(file)
}
