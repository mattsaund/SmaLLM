//! Images in prompts: `smallm run --image` and the chat's `/image`.
//!
//! A model sees through its encoder of images, an mmproj file that
//! `--mmproj` names or that is found next to the model (see
//! `encoders.rs`). The encoder makes rows of embeddings of an image, and
//! the prompt holds them where a marker of the image is, after the chat
//! template has written the conversation.

use std::time::Instant;

use smallm::Session;
use smallm::media::{Attachment, Kind, Projector};
use smallm::request::MEDIA_MARK;

use super::encoders::{self, Place};
use crate::args::{Args, Spec, value};

/// Options of `smallm run` that show a model images, besides `--mmproj`.
pub const IMAGE_SPECS: [Spec; 1] = [value(
    "image",
    None,
    "An image for the model to see, a PNG or JPEG file. May be repeated. Each <__media__> \
     in the prompt says where the next one goes, and the others go first",
)];

/// The encoder of images of the model the user named as `name`: that of
/// `--mmproj`, or one found next to the model. `verbose` says which.
fn open(args: &Args, name: &str, session: &Session, verbose: bool) -> Result<Projector, String> {
    let model = session.model();
    let path = encoders::path(args, name, model, Kind::Image, true)?.expect("needed");
    let projector = encoders::open(&path, model, &Place::of(args, session, 1)?)?;
    if projector.image_width().is_none() {
        return Err(format!("{} has no encoder of images", path.display()));
    }
    if verbose {
        eprintln!("images through {}", path.display());
    }
    Ok(projector)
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
        let card = projector.card().map(|card| format!(" on {card}"));
        eprintln!(
            "{path}: {} by {} pixels, {rows} rows in {:.2} s{}",
            image.width(),
            image.height(),
            start.elapsed().as_secs_f64(),
            card.unwrap_or_default()
        );
    }
    Ok(attachment)
}

/// The images of `--image`, attached, through the encoder of the model the
/// user named as `name`. None when no image is given.
pub fn attachments(
    args: &Args,
    name: &str,
    session: &Session,
    verbose: bool,
) -> Result<Vec<Attachment>, String> {
    let paths = args.all("image");
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let projector = open(args, name, session, verbose)?;
    paths
        .iter()
        .map(|path| attach(&projector, path, verbose))
        .collect()
}

/// `text` with the markers of `attachments` where it has [`MEDIA_MARK`],
/// one after another. The attachments it has no place for go first, as
/// llama.cpp's command line puts them.
pub fn place(text: &str, attachments: &[Attachment]) -> String {
    let mut placed = String::with_capacity(text.len());
    let mut rest = text;
    for attachment in attachments {
        let Some((before, after)) = rest.split_once(MEDIA_MARK) else {
            break;
        };
        placed.push_str(before);
        placed.push_str(attachment.marker());
        rest = after;
    }
    placed.push_str(rest);
    smallm::media::with_markers(&placed, attachments)
}

/// The encoder of a chat, opened when the first image comes, so that a
/// chat without images never pays for it.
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
        if let Some(reason) = encoders::refused(session) {
            return Err(reason);
        }
        let verbose = self.args.has("verbose");
        if self.projector.is_none() {
            self.projector = Some(open(self.args, self.name, session, verbose)?);
        }
        let projector = self.projector.as_ref().expect("opened above");
        attach(projector, path, verbose)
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
}
