//! The encoders of images and sounds: llama.cpp's `mmproj` files, which a
//! model sees and hears through.
//!
//! `--mmproj` names a model's file. Without, one is looked for next to the
//! model: the one `smallm pull` saved with it, `<model>.mmproj.gguf`, or
//! else an mmproj file whose encoder makes rows as wide as the model reads,
//! the one whose name is most like the model's first. Encoders run on the
//! CPU, and so must the model that reads their rows.
//!
//! A text-to-speech model's file holds its synthesizer, which makes the
//! sound of what the model writes. [`find_synth`] finds it the same way.

use std::path::{Path, PathBuf};

use smallm::gguf::Gguf;
use smallm::media::{Kind, Projector};
use smallm::{Model, Session};

use crate::args::Args;
use crate::models;

/// The encoders of `kind` of the model at `path`, found next to it: the
/// ones `smallm pull` saved, or else an mmproj file in the same folder
/// whose encoder of that kind fits the model. Of those, the one whose name
/// shares the longest start with the model's comes first, and a file whose
/// name shares nothing with it is taken only when it is the only one.
pub fn find(path: &Path, model: &Model, kind: Kind) -> Option<PathBuf> {
    find_by(path, &|file| fits(file, model, kind))
}

/// The file of the synthesizer of the model at `path`, found next to it as
/// [`find`] finds encoders: one whose `clip.has_gen_audio_encoder` is set.
/// Its kind and its fit are checked when it is opened.
pub fn find_synth(path: &Path) -> Option<PathBuf> {
    find_by(path, &is_synth)
}

/// Whether the mmproj file at `path` has a synthesizer.
pub fn is_synth(path: &Path) -> bool {
    let file = Gguf::open(path);
    file.is_ok_and(|file| file.get_bool("clip.has_gen_audio_encoder") == Some(true))
}

/// The file next to the model at `path` that `fits` takes: the one `smallm
/// pull` saved, or else the mmproj file whose name is most like the
/// model's.
fn find_by(path: &Path, fits: &dyn Fn(&Path) -> bool) -> Option<PathBuf> {
    let own = models::encoders_beside(path);
    if own.is_file() && fits(&own) {
        return Some(own);
    }
    let folder = path.parent().filter(|dir| !dir.as_os_str().is_empty());
    let folder = folder.unwrap_or(Path::new("."));
    let entries = std::fs::read_dir(folder).ok()?;
    let mut found: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|file| {
            let name = file.file_name().and_then(|name| name.to_str());
            name.is_some_and(models::is_encoder_file) && file.is_file()
        })
        .collect();
    let model_name = simple_name(&path.file_name()?.to_string_lossy());
    let shared = |file: &PathBuf| {
        let name = simple_name(&file.file_name().unwrap_or_default().to_string_lossy());
        let pairs = name.chars().zip(model_name.chars());
        pairs.take_while(|(a, b)| a == b).count()
    };
    let alone = found.len() == 1;
    found.retain(|file| alone || shared(file) > 0);
    found.sort_by_key(|file| std::cmp::Reverse(shared(file)));
    found.into_iter().find(|file| fits(file))
}

/// A file name for comparing: lowercase, without the extension, the word
/// `mmproj` and the separators around it.
fn simple_name(name: &str) -> String {
    let lower = name.to_lowercase();
    let lower = lower.trim_end_matches(".gguf").replace("mmproj", "");
    lower.trim_matches(['-', '_', '.']).to_string()
}

/// Whether the mmproj file at `path` has an encoder of `kind` whose rows
/// are as wide as `model` reads them, from its settings alone. Qwen3-VL's
/// rows of images are wider than its projection, by the blocks that add
/// more of them.
fn fits(path: &Path, model: &Model, kind: Kind) -> bool {
    let Ok(file) = Gguf::open(path) else {
        return false;
    };
    let (has, prefix, width) = match kind {
        Kind::Image => (
            "clip.has_vision_encoder",
            "vision",
            model.config().media_width(),
        ),
        Kind::Sound => ("clip.has_audio_encoder", "audio", model.config().n_embd),
    };
    let projection = file.get_usize(&format!("clip.{prefix}.projection_dim"));
    let deepstack = file.get_array("clip.vision.is_deepstack_layers");
    let added = match kind {
        Kind::Image => deepstack.map_or(0, |flags| {
            (0..flags.len())
                .filter(|&i| flags.number(i).is_some_and(|value| value != 0.0))
                .count()
        }),
        Kind::Sound => 0,
    };
    let has = file.get_bool(has).unwrap_or(false);
    has && projection.is_some_and(|projection| projection * (1 + added) == width)
}

/// The mmproj file of the model the user named as `name`, with an encoder
/// of `kind`: `--mmproj`, or one found next to the model. `None` when there
/// is none, which is an error when `needed`.
pub fn path(
    args: &Args,
    name: &str,
    model: &Model,
    kind: Kind,
    needed: bool,
) -> Result<Option<PathBuf>, String> {
    if let Some(path) = args.get("mmproj") {
        return Ok(Some(PathBuf::from(path)));
    }
    match find(&models::resolve(name)?, model, kind) {
        Some(path) => Ok(Some(path)),
        None if needed => Err(format!(
            "no encoder of {}s was found next to the model. Give its mmproj file with --mmproj",
            kind.name()
        )),
        None => Ok(None),
    }
}

/// The threads that encoders run on: those that read prompts.
pub fn threads(args: &Args) -> Result<usize, String> {
    Ok(args
        .number("threads-batch")?
        .or(args.number("threads")?)
        .unwrap_or(0))
}

/// Opens the encoders at `path` for `model`. Those of images must make rows
/// as wide as the model reads. Sounds are held to that as they are heard.
pub fn open(path: &Path, model: &Model, threads: usize) -> Result<Projector, String> {
    let shown = path.display();
    let file = Gguf::open(path).map_err(|error| format!("{shown}: {error}"))?;
    let projector =
        Projector::from_gguf(file, threads).map_err(|error| format!("{shown}: {error}"))?;
    if let Some(width) = projector.image_width() {
        let wanted = model.config().media_width();
        if width != wanted {
            return Err(format!(
                "{shown} makes rows of {width} for a model that reads {wanted}: they are not \
                 made for each other"
            ));
        }
    }
    Ok(projector)
}

/// Why `session` cannot read the rows of images and sounds, if it cannot:
/// it runs on a GPU, and they are read on the CPU alone.
pub fn refused(session: &Session) -> Option<String> {
    let on_gpu = !session.places().is_empty();
    on_gpu.then(|| {
        "images and sounds are read on the CPU, and the model runs on a GPU. Start with \
         --device cpu"
            .to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_compared_without_the_word_mmproj() {
        assert_eq!(
            simple_name("mmproj-Qwen3-VL-2B-Q8_0.gguf"),
            "qwen3-vl-2b-q8_0"
        );
        assert_eq!(simple_name("gemma.mmproj.gguf"), "gemma");
    }
}
