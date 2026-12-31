//! What lists tell of a model, which need not be loaded for it.
//!
//! Programs made for Ollama show what kind of model each one is, how many weights it has and
//! how those are packed. All of that is at the start of a model's file. It is read when
//! somebody asks for the first time, and again when the file has changed.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::time::SystemTime;

use smallm::gguf::Gguf;
use smallm::json::Json;
use smallm::sha256::Sha256;

use crate::commands::{human_count, packing};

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
    /// Looks into the files of a model, of which the first has what it is.
    pub fn read(files: &[PathBuf]) -> About {
        let (bytes, changed) = measure(files);
        About {
            bytes,
            changed,
            digest: digest(files, bytes),
            // One that cannot be read has no details. Loading it says why.
            details: details(
                files
                    .first()
                    .and_then(|path| Gguf::open(path).ok())
                    .as_ref(),
            ),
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

/// What kind of model `file` has, as Ollama's API writes it.
pub fn details(file: Option<&Gguf>) -> Json {
    let format = ("format", Json::string("gguf"));
    let Some(file) = file else {
        return Json::object([format, ("family", Json::string(""))]);
    };
    let family = file.get_str("general.architecture").unwrap_or_default();
    let weights = file.tensors().iter().map(|tensor| tensor.n_elements());
    let count = weights.map(|count| count as u64).sum();
    Json::object([
        ("parent_model", Json::string("")),
        format,
        ("family", Json::string(family)),
        ("families", Json::Array(vec![Json::string(family)])),
        ("parameter_size", Json::String(human_count(count))),
        ("quantization_level", Json::string(packing(file))),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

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
