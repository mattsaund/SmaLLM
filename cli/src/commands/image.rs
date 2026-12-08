//! Images in prompts: `smallm run --image`, the chat's `/image`, and the
//! encoders that the server reads images with.
//!
//! A model sees through an encoder in a file of its own, llama.cpp's
//! `mmproj` file. `--mmproj` names it. Without, one is looked for next to
//! the model: the one `smallm pull` saved with it, `<model>.mmproj.gguf`,
//! or else an mmproj file whose encoder of images makes rows as wide as
//! the model reads, the one whose name is most like the model's first.
//! Images are read on the CPU.

use std::path::{Path, PathBuf};
use std::time::Instant;

use smallm::gguf::Gguf;
use smallm::media::{Attachment, Projector};
use smallm::{Model, Session};

use crate::args::{Args, Spec, value};
use crate::models;

/// The option that names a model's encoders, for `run` and `serve`.
pub const MMPROJ: Spec = value(
    "mmproj",
    None,
    "The model's encoder of images, an mmproj file (default: the one next to the model)",
);

/// Options of `smallm run` that show a model images.
pub const IMAGE_SPECS: [Spec; 2] = [
    MMPROJ,
    value(
        "image",
        None,
        "An image for the model to see, a PNG or JPEG file. May be repeated. Each \
         <__media__> in the prompt says where the next one goes, and the others go first",
    ),
];

/// What stands in a prompt for the next image, as in llama.cpp's.
pub const PLACE: &str = "<__media__>";

/// The encoders of images of the model at `path`, found next to it: the
/// ones `smallm pull` saved, or else an mmproj file in the same folder
/// whose encoder of images fits the model. Of those, the one whose name
/// shares the longest start with the model's comes first, and a file whose
/// name shares nothing with it is taken only when it is the only one.
pub fn find(path: &Path, model: &Model) -> Option<PathBuf> {
    let own = models::encoders_beside(path);
    if own.is_file() {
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
    let width = model.config().media_width();
    found.into_iter().find(|file| fits(file, width))
}

/// A file name for comparing: lowercase, without the extension, the word
/// `mmproj` and the separators around it.
fn simple_name(name: &str) -> String {
    let lower = name.to_lowercase();
    let lower = lower.trim_end_matches(".gguf").replace("mmproj", "");
    lower.trim_matches(['-', '_', '.']).to_string()
}

/// Whether the mmproj file at `path` has an encoder of images whose rows
/// are `width` wide, from its settings alone. Qwen3-VL's rows are wider
/// than its projection, by the blocks that add more of them.
fn fits(path: &Path, width: usize) -> bool {
    let Ok(file) = Gguf::open(path) else {
        return false;
    };
    let has = file.get_bool("clip.has_vision_encoder").unwrap_or(false);
    let projection = file.get_usize("clip.vision.projection_dim").unwrap_or(0);
    let deepstack = file.get_array("clip.vision.is_deepstack_layers");
    let added = deepstack.map_or(0, |flags| {
        (0..flags.len())
            .filter(|&i| flags.number(i).is_some_and(|value| value != 0.0))
            .count()
    });
    has && projection > 0 && projection * (1 + added) == width
}

/// Opens the encoders at `path` for `model`, to run on `threads` threads,
/// or one per core for zero. They must read images, and make rows as wide
/// as the model reads.
pub fn open(path: &Path, model: &Model, threads: usize) -> Result<Projector, String> {
    let shown = path.display();
    let file = Gguf::open(path).map_err(|error| format!("{shown}: {error}"))?;
    let projector =
        Projector::from_gguf(file, threads).map_err(|error| format!("{shown}: {error}"))?;
    let width = projector
        .image_width()
        .ok_or_else(|| format!("{shown} has no encoder of images"))?;
    let wanted = model.config().media_width();
    if width != wanted {
        return Err(format!(
            "{shown} makes rows of {width} for a model that reads {wanted}: they are not made \
             for each other"
        ));
    }
    Ok(projector)
}

/// The encoders of images of the model the user named as `name`: those of
/// `--mmproj`, or those found next to the model. `None` when there are
/// none, which is an error when `needed`.
pub fn encoders(
    args: &Args,
    name: &str,
    model: &Model,
    needed: bool,
) -> Result<Option<(PathBuf, Projector)>, String> {
    let threads = args
        .number("threads-batch")?
        .or(args.number("threads")?)
        .unwrap_or(0);
    let path = match args.get("mmproj") {
        Some(path) => Some(PathBuf::from(path)),
        None => find(&models::resolve(name)?, model),
    };
    match path {
        Some(path) => {
            let projector = open(&path, model, threads)?;
            Ok(Some((path, projector)))
        }
        None if needed => Err(
            "no encoder of images was found next to the model. Give its mmproj file with \
             --mmproj"
                .to_string(),
        ),
        None => Ok(None),
    }
}

/// Why `session` cannot read images, if it cannot: it runs on a GPU, and
/// images are read on the CPU alone.
pub fn refused(session: &Session) -> Option<String> {
    let on_gpu = !session.places().is_empty();
    on_gpu.then(|| {
        "images are read on the CPU, and the model runs on a GPU. Start with --device cpu"
            .to_string()
    })
}

/// What the model reads of the image file at `path`, through `projector`.
/// `verbose` prints how long the encoder took.
pub fn attach(projector: &Projector, path: &str, verbose: bool) -> Result<Attachment, String> {
    let image = smallm::image::open(path).map_err(|error| format!("{path}: {error}"))?;
    let start = Instant::now();
    let attachment = projector
        .attach_image(&image)
        .map_err(|error| format!("{path}: {error}"))?;
    if verbose {
        let rows: usize = attachment.media().map(|media| media.len()).sum();
        eprintln!(
            "{path}: {} by {} pixels, {rows} rows in {:.2} s",
            image.width(),
            image.height(),
            start.elapsed().as_secs_f64()
        );
    }
    Ok(attachment)
}

/// The images of `--image`, attached, through the encoders found for the
/// model the user named as `name`. None when no image is given.
pub fn attachments(
    args: &Args,
    name: &str,
    model: &Model,
    verbose: bool,
) -> Result<Vec<Attachment>, String> {
    let paths = args.all("image");
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let (file, projector) = encoders(args, name, model, true)?.expect("needed");
    if verbose {
        eprintln!("images through {}", file.display());
    }
    paths
        .iter()
        .map(|path| attach(&projector, path, verbose))
        .collect()
}

/// `text` with the markers of `attachments` where it has [`PLACE`], one
/// after another. The attachments it has no place for are left to go
/// first.
pub fn place(text: &str, attachments: &[Attachment]) -> String {
    let mut placed = String::with_capacity(text.len());
    let mut rest = text;
    for attachment in attachments {
        let Some((before, after)) = rest.split_once(PLACE) else {
            break;
        };
        placed.push_str(before);
        placed.push_str(attachment.marker());
        rest = after;
    }
    placed.push_str(rest);
    smallm::media::with_markers(&placed, attachments)
}

/// The encoders of a chat, opened when the first image comes, so that a
/// chat without images never pays for them.
pub struct Sight<'a> {
    args: &'a Args,
    name: &'a str,
    projector: Option<Projector>,
}

impl<'a> Sight<'a> {
    pub fn new(args: &'a Args, name: &'a str) -> Sight<'a> {
        Sight {
            args,
            name,
            projector: None,
        }
    }

    /// What the model of `session` reads of the image file at `path`.
    pub fn attach(&mut self, session: &Session, path: &str) -> Result<Attachment, String> {
        if let Some(reason) = refused(session) {
            return Err(reason);
        }
        if self.projector.is_none() {
            let model = session.model();
            let found = encoders(self.args, self.name, model, true)?;
            let (file, projector) = found.expect("needed");
            if self.args.has("verbose") {
                eprintln!("images through {}", file.display());
            }
            self.projector = Some(projector);
        }
        let projector = self.projector.as_ref().expect("opened above");
        attach(projector, path, self.args.has("verbose"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smallm::media::Piece;

    #[test]
    fn markers_go_where_the_prompt_says() {
        let a = Attachment::new(vec![Piece::Markup("a".into())]);
        let b = Attachment::new(vec![Piece::Markup("b".into())]);
        let both = [a.clone(), b.clone()];
        let placed = place("one <__media__> two", &both);
        assert_eq!(placed, format!("{}one {} two", b.marker(), a.marker()));
        let placed = place("<__media__><__media__>!", &both);
        assert_eq!(placed, format!("{}{}!", a.marker(), b.marker()));
        assert_eq!(place("plain", &[]), "plain");
    }

    #[test]
    fn names_are_compared_without_the_word_mmproj() {
        assert_eq!(
            simple_name("mmproj-Qwen3-VL-2B-Q8_0.gguf"),
            "qwen3-vl-2b-q8_0"
        );
        assert_eq!(simple_name("gemma.mmproj.gguf"), "gemma");
    }
}
