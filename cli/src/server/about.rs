//! What lists tell of a model, which need not be loaded for it.
//!
//! Programs made for Ollama show what kind of model each one is, how many weights it has and
//! how those are packed. All of that is at the start of a model's file. It is read when
//! somebody asks for the first time, and again when the file has changed.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::time::SystemTime;

use smallm::gguf::{Gguf, Value, ValueType};
use smallm::json::Json;
use smallm::sha256::Sha256;

use crate::commands::{human_count, packing};
use crate::models;

/// How much of a file's start, and of its end, the digest is made of.
const END: u64 = 64 << 10;

/// What is known of the files of a model.
pub struct About {
    /// How long they are together.
    pub bytes: u64,
    /// When the first of them was changed last.
    pub changed: Option<SystemTime>,
    /// What stands for all that is in them.
    pub digest: String,
    /// The rest, as Ollama's API has it.
    pub details: Json,
}

impl About {
    /// Looks into the files of a model, of which the first has what it is. A Modelfile
    /// comes before that one.
    pub fn read(files: &[PathBuf]) -> About {
        let (bytes, changed) = measure(files);
        let weights = files.iter().find(|file| !models::is_modelfile(file));
        let parent = weights.filter(|weights| files.first() != Some(weights));
        let parent = parent.map(|parent| models::name_of(parent));
        // One that cannot be read has no details. Loading it says why.
        let file = weights.and_then(|path| Gguf::open(path).ok());
        About {
            bytes,
            changed,
            digest: digest(files, bytes),
            details: details(file.as_ref(), &parent.unwrap_or_default()),
        }
    }

    /// Whether this still is what there is to know of `files`.
    pub fn is_of(&self, files: &[PathBuf]) -> bool {
        (self.bytes, self.changed) == measure(files)
    }
}

/// How long `files` are together, and when the first of them was changed.
fn measure(files: &[PathBuf]) -> (u64, Option<SystemTime>) {
    let bytes = |path: &PathBuf| path.metadata().map_or(0, |meta| meta.len());
    let changed = files.first().and_then(|path| path.metadata().ok());
    let changed = changed.and_then(|meta| meta.modified().ok());
    (files.iter().map(bytes).sum(), changed)
}

/// What stands for the content of `files`, which are `bytes` long together.
///
/// Ollama has the SHA-256 of a list of checksums there, and its own program crashes without
/// one. A checksum of a whole model would take many seconds. So this is the one of its
/// length, of its start, which has its name, and of its end, which has some of its weights.
/// A copy has the same one, and another model has another.
fn digest(files: &[PathBuf], bytes: u64) -> String {
    let mut hash = Sha256::new();
    hash.update(&bytes.to_le_bytes());
    let mut add = |path: &PathBuf, is_start: bool| -> io::Result<()> {
        let mut file = File::open(path)?;
        if !is_start {
            let length = file.metadata()?.len();
            file.seek(SeekFrom::Start(length.saturating_sub(END)))?;
        }
        let mut part = Vec::new();
        file.take(END).read_to_end(&mut part)?;
        hash.update(&part);
        Ok(())
    };
    // What cannot be read is left out.
    let _ = files.first().map(|path| add(path, true));
    let _ = files.last().map(|path| add(path, false));
    hash.finish()
}

/// What kind of model `file` has, as Ollama's API writes it, and the name of the one that it
/// is made of.
pub fn details(file: Option<&Gguf>, parent: &str) -> Json {
    let format = ("format", Json::string("gguf"));
    let Some(file) = file else {
        return Json::object([format, ("family", Json::string(""))]);
    };
    let family = file.get_str("general.architecture").unwrap_or_default();
    let mut members = vec![
        ("parent_model", Json::string(parent)),
        format,
        ("family", Json::string(family)),
        ("families", Json::Array(vec![Json::string(family)])),
        ("parameter_size", Json::String(human_count(weights(file)))),
        ("quantization_level", Json::string(packing(file))),
    ];
    for name in ["context_length", "embedding_length"] {
        let length = file.get_usize(&format!("{family}.{name}"));
        members.extend(length.map(|length| (name, Json::Number(length as f64))));
    }
    Json::object(members)
}

/// How many weights `file` has.
fn weights(file: &Gguf) -> u64 {
    let counts = file.tensors().iter().map(|tensor| tensor.n_elements());
    counts.map(|count| count as u64).sum()
}

/// All that `file` says at its start, by the names that it has there, and how many weights
/// it has. The lists are long, as a vocabulary is one. They are left empty unless `whole`.
pub fn metadata(file: &Gguf, whole: bool) -> Vec<(String, Json)> {
    const COUNT: &str = "general.parameter_count";
    let entries = file.entries().filter(|(name, _)| *name != COUNT);
    let mut members: Vec<(String, Json)> = entries
        .map(|(name, value)| (name.to_string(), json(value, whole)))
        .collect();
    members.push((COUNT.to_string(), Json::Number(weights(file) as f64)));
    members
}

/// The tensors of `file` with the kind of their numbers and their sizes, the innermost first.
pub fn tensors(file: &Gguf) -> Json {
    let tensors = file.tensors().iter().map(|tensor| {
        let kind = tensor.ty.map_or("unknown", |ty| ty.name());
        let sizes = tensor.dims.iter().map(|&size| Json::Number(size as f64));
        Json::object([
            ("name", Json::string(&tensor.name)),
            ("type", Json::string(kind)),
            ("shape", Json::Array(sizes.collect())),
        ])
    });
    Json::Array(tensors.collect())
}

/// A value of a file's start.
fn json(value: Value<'_>, whole: bool) -> Json {
    let text = |bytes: &[u8]| Json::String(String::from_utf8_lossy(bytes).into_owned());
    match value {
        Value::Bool(is_so) => Json::Bool(is_so),
        Value::Str(bytes) => text(bytes),
        Value::F32(number) => Json::Number(as_written(number)),
        Value::F64(number) => Json::Number(number),
        Value::U8(number) => Json::whole(number.into()),
        Value::I8(number) => Json::whole(number.into()),
        Value::U16(number) => Json::whole(number.into()),
        Value::I16(number) => Json::whole(number.into()),
        Value::U32(number) => Json::whole(number.into()),
        Value::I32(number) => Json::whole(number.into()),
        Value::U64(number) => Json::whole(number.into()),
        Value::I64(number) => Json::whole(number.into()),
        Value::Array(_) if !whole => Json::Null,
        Value::Array(list) if list.elem_type() == ValueType::String => {
            Json::Array(list.strings().map(text).collect())
        }
        Value::Array(list) => {
            let kind = list.elem_type();
            let numbers = (0..list.len()).map_while(|index| list.number(index));
            let number = |number: f64| match kind {
                ValueType::Bool => Json::Bool(number != 0.0),
                ValueType::F32 => Json::Number(as_written(number as f32)),
                _ => Json::Number(number),
            };
            Json::Array(numbers.map(number).collect())
        }
    }
}

/// A number with the digits that somebody would write it with. As a 64-bit float, 0.1 is
/// 0.10000000149011612 otherwise.
fn as_written(number: f32) -> f64 {
    number.to_string().parse().unwrap_or(f64::from(number))
}

#[cfg(test)]
mod tests {
    use super::super::testing::small_model;
    use super::*;

    #[test]
    fn a_file_is_told_with_all_that_is_at_its_start() {
        let name = format!("smallm-told-{}.gguf", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, small_model()).unwrap();
        let file = Gguf::open(&path).unwrap();
        let told = |whole| Json::Object(metadata(&file, whole));
        let short = told(false);
        let member = |name: &str| short.get(name).map(Json::to_text);
        for (name, expected) in [
            ("general.architecture", "\"llama\""),
            ("llama.context_length", "64"),
            ("llama.attention.layer_norm_rms_epsilon", "0.00001"),
            ("tokenizer.ggml.tokens", "null"),
            // The embeddings, seven matrices and three norms, all 32 wide.
            ("general.parameter_count", "15552"),
        ] {
            assert_eq!(member(name).as_deref(), Some(expected), "{name}");
        }
        let long = told(true);
        let tokens = long.get("tokenizer.ggml.tokens").and_then(Json::as_array);
        let first = tokens.and_then(|tokens| Some((tokens.len(), tokens.get(1)?.as_str()?)));
        assert_eq!(first, Some((259, "<s>")));
        let tensors = tensors(&file);
        let tensors = tensors.as_array().unwrap();
        assert_eq!(
            (tensors.len(), tensors[0].to_text().as_str()),
            (
                11,
                r#"{"name":"token_embd.weight","type":"F32","shape":[32,259]}"#
            )
        );
        let details = details(Some(&file), "");
        for (name, expected) in [("context_length", 64), ("embedding_length", 32)] {
            assert_eq!(details.get(name).and_then(Json::as_usize), Some(expected));
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_digest_stands_for_what_is_in_the_files() {
        let folder = std::env::temp_dir().join(format!("smallm-about-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let write = |name: &str, bytes: &[u8]| {
            let path = folder.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let mut long = vec![7; 200_000];
        let of = |files: &[PathBuf]| About::read(files).digest;
        let first = write("first.gguf", &long);
        let digest = of(std::slice::from_ref(&first));
        assert!(digest.len() == 64 && digest.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(of(&[write("copy.gguf", &long)]), digest);
        // Another start, another end, another length.
        long[5] = 8;
        assert_ne!(of(&[write("start.gguf", &long)]), digest);
        long[5] = 7;
        long[199_999] = 8;
        assert_ne!(of(&[write("end.gguf", &long)]), digest);
        assert_ne!(of(&[write("short.gguf", &long[..199_000])]), digest);
        // Several files, a short one, and none.
        let short = write("tiny.gguf", b"tiny");
        assert_ne!(of(&[first, short.clone()]), digest);
        assert_ne!(of(std::slice::from_ref(&short)), of(&[]));

        let about = About::read(std::slice::from_ref(&short));
        assert_eq!(about.bytes, 4);
        assert!(about.is_of(std::slice::from_ref(&short)));
        write("tiny.gguf", b"tiny!");
        assert!(!about.is_of(&[short]));
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
