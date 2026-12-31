//! The images and sounds that come with a request, and what a model reads of
//! them.
//!
//! The server, the C interface and the decision models get them as files. A
//! [`Projector`] makes an [`Attachment`] of each with [`attach`], and the prompt
//! holds those where the request says.
//!
//! [`attach`]: Projector::attach

use super::{Attachment, Kind, Projector};
use crate::audio::wav::{self, Sound};
use crate::error::{Error, Result};
use crate::image;
use crate::model::Model;

/// An image or a sound of a request.
#[derive(Clone, Debug, PartialEq)]
pub enum File {
    /// The bytes of a PNG or JPEG file. It is decoded when its turn comes, as an
    /// image takes a lot more memory than its file.
    Image(Vec<u8>),
    /// A sound that was read.
    Sound(Sound),
}

impl File {
    /// The file that `bytes` are: a sound if it is a WAV file, and otherwise an
    /// image, which nothing is checked of yet.
    pub fn read(bytes: Vec<u8>) -> Result<File> {
        let is_wav = bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WAVE");
        match is_wav {
            true => wav::read(&bytes).map(File::Sound),
            false => Ok(File::Image(bytes)),
        }
    }

    /// What it is.
    pub fn kind(&self) -> Kind {
        match self {
            File::Image(_) => Kind::Image,
            File::Sound(_) => Kind::Sound,
        }
    }
}

impl Projector {
    /// What `model` reads in the places of `files`, one after another. `n_ctx` is
    /// the size of its context, and sounds that do not fit into that are refused
    /// before the work.
    pub fn attach(&self, files: &[File], model: &Model, n_ctx: usize) -> Result<Vec<Attachment>> {
        let sounds = files.iter().filter_map(|file| match file {
            File::Sound(sound) => Some(sound),
            File::Image(_) => None,
        });
        self.fits(sounds, n_ctx)?;
        // An error says which one it is about, counted by kind.
        let (mut images, mut sounds) = (0, 0);
        let attach = |file: &File| {
            let count = match file.kind() {
                Kind::Image => &mut images,
                Kind::Sound => &mut sounds,
            };
            *count += 1;
            let attached = self.attach_file(file, model);
            attached
                .map_err(|error| Error::invalid(format!("{} {count}: {error}", file.kind().name())))
        };
        files.iter().map(attach).collect()
    }

    /// What `model` reads in the place of one file. A file that comes again is not
    /// encoded again while its rows are in a context, or anywhere else.
    pub fn attach_file(&self, file: &File, model: &Model) -> Result<Attachment> {
        let pieces = self.seen.pieces_of(file, || match file {
            File::Image(bytes) => self.image_pieces(&image::decode(bytes)?),
            File::Sound(sound) => self.hear(sound),
        })?;
        suits(Attachment::new(pieces), model)
    }

    /// What the language model reads in the place of `sound`: its rows, and the
    /// markup the model expects around them, with a marker of its own.
    pub fn attach_sound(&self, sound: &Sound) -> Result<Attachment> {
        Ok(Attachment::new(self.hear(sound)?))
    }

    /// Refuses sounds whose rows do not fit in a context of `n_ctx`. That is known
    /// before they are encoded, which is the long part of the work, and a server
    /// is sent long ones by anyone.
    pub fn fits<'s>(
        &self,
        sounds: impl IntoIterator<Item = &'s Sound>,
        n_ctx: usize,
    ) -> Result<()> {
        let mut rows = 0usize;
        for sound in sounds {
            rows = rows.saturating_add(self.heard_rows(sound)?);
        }
        match rows < n_ctx {
            true => Ok(()),
            false => Err(Error::invalid(format!(
                "the sounds make {rows} rows, which do not fit in a context of {n_ctx}"
            ))),
        }
    }

    /// Checks that `model` reads rows of the width that the encoder of images
    /// makes. Those of sounds are as wide as their last map, which is known once
    /// one is heard.
    pub fn suits(&self, model: &Model) -> Result<()> {
        let wanted = model.config().media_width();
        match self.image_width() {
            Some(width) if width != wanted => Err(unlike(width, wanted)),
            _ => Ok(()),
        }
    }
}

/// `attachment`, if `model` reads rows of its width.
fn suits(attachment: Attachment, model: &Model) -> Result<Attachment> {
    let config = model.config();
    let odd = attachment
        .media()
        .map(|media| media.width())
        .find(|&width| !config.takes_media_of(width));
    match odd {
        Some(width) => Err(unlike(width, config.media_width())),
        None => Ok(attachment),
    }
}

/// The error for encoders of another model.
fn unlike(width: usize, wanted: usize) -> Error {
    Error::invalid(format!(
        "the encoder makes rows of {width} floats for a model that reads {wanted}: they are not \
         made for each other"
    ))
}
