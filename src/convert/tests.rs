//! Whole files against those of llama.cpp.
//!
//! The models are in `samples.rs`. `tests/golden/convert.txt` has the checksum of what
//! llama.cpp's `convert_hf_to_gguf.py` makes of each one. To write it anew:
//!
//! ```sh
//! SMALLM_LLAMA_CONVERT="python3 /path/to/convert_hf_to_gguf.py" \
//!     cargo test --lib convert::tests::record -- --ignored
//! ```

use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::samples::{MODELS, Model};
use super::*;
use crate::checksum::Checksum;

/// The types that the models are converted to. All of them are only tried with the
/// first few models, as the numbers become the same ones in the others.
const TYPES: [&str; 4] = ["auto", "f32", "f16", "bf16"];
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

/// Everything that is tried: the models and the types.
fn tries() -> impl Iterator<Item = (&'static Model, &'static str)> {
    MODELS.iter().flat_map(|model| {
        let has_all = WITH_ALL_TYPES.contains(&model.name);
        let types = if has_all { &TYPES[..] } else { &TYPES[..1] };
        types.iter().map(move |ty| (model, *ty))
    })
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

/// The files are those of `convert_hf_to_gguf.py`, to the last byte.
#[test]
fn files_are_those_of_llama_cpp() {
    let folder = folder("converted");
    let golden = include_str!("../../tests/golden/convert.txt");
    let golden: Vec<&str> = golden
        .lines()
        .filter(|line| !line.starts_with('#'))
        .collect();
    let mut wrong = Vec::new();
    for model in &MODELS {
        let own = folder.join(model.name);
        std::fs::create_dir(&own).unwrap();
        model.write(&own);
        for (_, ty) in tries().filter(|(other, _)| std::ptr::eq(*other, model)) {
            let line = format!("{} {ty} {}", model.name, checksum(&converted(&own, ty)));
            if !golden.contains(&&line[..]) {
                wrong.push(line);
            }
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
        let Some(&(model, ty)) = tries.get(at) else {
            break;
        };
        let start = format!("{} {ty} ", model.name);
        let line = match is_wanted(model.name) {
            false => old.lines().find(|line| line.starts_with(&start)),
            true => None,
        };
        let line = match line {
            Some(line) => Ok(line.to_string()),
            None => theirs(&program, &folder.join(at.to_string()), model, ty)
                .map(|file| format!("{start}{}", checksum(&file))),
        };
        match line {
            Ok(line) => *lines[at].lock().unwrap() = line,
            Err(said) => failed.lock().unwrap().push(format!("{start}:\n{said}")),
        }
    };
    std::thread::scope(|scope| (0..4).for_each(|_| drop(scope.spawn(work))));
    std::fs::remove_dir_all(&folder).unwrap();
    let failed = failed.into_inner().unwrap();
    assert!(failed.is_empty(), "{}", failed.join("\n"));

    let mut text = "# Checksums (XXH64) of the files that llama.cpp's convert_hf_to_gguf.py makes \
                    of the\n# models in src/convert/samples.rs. src/convert/tests.rs says how to write it.\n"
        .to_string();
    for line in lines {
        text += &line.into_inner().unwrap();
        text.push('\n');
    }
    std::fs::write(own, text).unwrap();
}

/// What llama.cpp's converter makes of a model, which gets its own `folder`, or what it says
/// when it fails. With a folder in `SMALLM_KEEP` a file of ours that differs is kept there,
/// next to theirs.
fn theirs(
    program: &str,
    folder: &Path,
    model: &Model,
    ty: &str,
) -> std::result::Result<Vec<u8>, String> {
    // Much is read from the name of the folder.
    let own = folder.join(model.name);
    std::fs::create_dir_all(&own).unwrap();
    model.write(&own);
    let new = folder.join("new.gguf");
    let words: Vec<&str> = program.split_whitespace().collect();
    let mut command = Command::new(words[0]);
    command.args(&words[1..]).arg(&own).arg("--outfile");
    command.arg(&new).args(["--outtype", ty]);
    let output = command.output().unwrap();
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned());
    }
    let file = std::fs::read(&new).unwrap();
    if let Ok(kept) = std::env::var("SMALLM_KEEP") {
        let ours = converted(&own, ty);
        if ours != file {
            for (whose, file) in [("ours", &ours), ("theirs", &file)] {
                let name = format!("{}-{ty}.{whose}", model.name);
                std::fs::write(Path::new(&kept).join(name), file).unwrap();
            }
        }
    }
    std::fs::remove_dir_all(folder).unwrap();
    Ok(file)
}
