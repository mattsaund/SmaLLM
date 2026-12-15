//! Sounds in prompts: `smallm run --audio`, and what the server shares of it.
//!
//! A model hears through an encoder in a file of its own, llama.cpp's
//! `mmproj` file, which `--mmproj` names or which is found next to the
//! model (see `encoders.rs`). The encoder makes rows of
//! embeddings of a sound, and the prompt holds them where a marker of the
//! sound is, after the chat template has written the conversation.

use std::time::Instant;

use smallm::audio::wav::{self, Sound};
use smallm::chat::{Format, Message, Role};
use smallm::generate;
use smallm::gpu::DeviceChoice;
use smallm::media::{Attachment, Kind, Piece, Projector};
use smallm::request::MEDIA_MARK;
use smallm::{Model, SessionConfig};

use super::encoders;
use crate::args::{Args, Spec, value};

/// The encoders of a model, shared with `smallm serve`.
pub const MMPROJ: Spec = value(
    "mmproj",
    None,
    "The encoders that read images and sounds for the model, an mmproj file (default: the \
     one next to the model). They run on the CPU, and the model with them unless --device \
     names a GPU",
);

/// Options of `smallm run` that give a model sounds to hear.
pub const SOUND_SPECS: [Spec; 2] = [
    MMPROJ,
    value(
        "audio",
        None,
        "A sound for the model to hear: a WAV file, or samples at 24 kHz, \
         16-bit in a .pcm file or floats in a .f32 one. May be repeated. <__media__> in the \
         prompt says where each goes",
    ),
];

/// The session settings of a model that hears. Rows of media are read on
/// the CPU alone for now, so the model runs there too when the command line
/// leaves the device to the program.
pub fn hearing_config(args: &Args) -> Result<SessionConfig, String> {
    let mut config = super::session_config(args)?;
    if matches!(config.device, DeviceChoice::Auto) {
        config.device = DeviceChoice::Cpu;
    }
    Ok(config)
}

/// What a model is asked about a sound it is given without a question, as
/// llama.cpp's server asks it for a transcription.
pub const TRANSCRIBE: &str = "Transcribe audio to text";

/// Opens the encoders of `--mmproj`, to run on `threads` threads, zero for
/// every core. They must read sounds.
pub fn open_projector(path: &str, threads: usize) -> Result<Projector, String> {
    let file = smallm::gguf::Gguf::open(path).map_err(|error| format!("{path}: {error}"))?;
    let projector =
        Projector::from_gguf(file, threads).map_err(|error| format!("{path}: {error}"))?;
    if !projector.reads(Kind::Sound) {
        return Err(format!("{path} has no encoder of sounds"));
    }
    Ok(projector)
}

/// Reads a sound file: a WAV file of any rate and number of channels, or
/// raw samples at 24 kHz, as [`wav::read_named`] tells them apart.
pub fn read_sound(path: &str) -> Result<Sound, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{path}: {error}"))?;
    wav::read_named(&bytes, path).map_err(|error| format!("{path}: {error}"))
}

/// The attachment of a sound: what the encoder makes of it, which must be
/// as wide as the model's embeddings.
pub fn attach(projector: &Projector, sound: &Sound, model: &Model) -> Result<Attachment, String> {
    let pieces = projector.hear(sound).map_err(|error| error.to_string())?;
    let width = model.config().n_embd;
    for piece in &pieces {
        if let Piece::Media(media) = piece {
            if media.width() != width {
                return Err(format!(
                    "the encoder makes rows {} wide, and the model reads {width}: they are not \
                     made for each other",
                    media.width()
                ));
            }
        }
    }
    Ok(Attachment::new(pieces))
}

/// The sounds of `--audio`, attached, or none, through the encoders of the
/// model the user named as `name`. Sounds whose rows would not fit in a
/// context of `n_ctx` are refused before they are encoded. `verbose` prints
/// how long the encoder took, as it does for images.
pub fn attachments(
    args: &Args,
    name: &str,
    model: &Model,
    n_ctx: usize,
    verbose: bool,
) -> Result<Vec<Attachment>, String> {
    let paths = args.all("audio");
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let path = encoders::path(args, name, model, Kind::Sound, true)?.expect("needed");
    let projector = open_projector(&path.to_string_lossy(), encoders::threads(args)?)?;
    let sounds = paths
        .iter()
        .map(|path| read_sound(path))
        .collect::<Result<Vec<_>, _>>()?;
    fits(&projector, &sounds, n_ctx)?;
    let attach = |(path, sound): (&String, &Sound)| {
        let start = Instant::now();
        let attachment = attach(&projector, sound, model)?;
        if verbose {
            let rows: usize = attachment.media().map(|media| media.len()).sum();
            eprintln!(
                "{path}: {:.1} s of sound, {rows} rows in {:.2} s",
                sound.seconds(),
                start.elapsed().as_secs_f64()
            );
        }
        Ok(attachment)
    };
    paths.iter().zip(&sounds).map(attach).collect()
}

/// Transcribes the sounds of `--audio` as they are heard, one after another,
/// where the model is one that transcribes so (Voxtral Realtime): the text is
/// printed as it comes. False where the model is another, for the sounds to
/// go in a prompt.
pub fn realtime(
    args: &Args,
    name: &str,
    model: &Model,
    session: &mut smallm::Session,
    verbose: bool,
) -> Result<bool, String> {
    let paths = args.all("audio");
    if paths.is_empty() || model.config().realtime_delay.is_none() {
        return Ok(false);
    }
    let path = encoders::path(args, name, model, Kind::Sound, true)?.expect("needed");
    let projector = open_projector(&path.to_string_lossy(), encoders::threads(args)?)?;
    if !projector.transcribes() {
        return Ok(false);
    }
    for path in &paths {
        let sound = read_sound(path)?;
        session.clear();
        let start = Instant::now();
        let mut print = |bytes: &[u8]| {
            use std::io::Write;
            let mut out = std::io::stdout().lock();
            out.write_all(bytes).and_then(|()| out.flush()).is_ok() && !crate::term::interrupted()
        };
        crate::term::begin_generation();
        let result = projector.transcribe(model, session, &sound, &mut print);
        crate::term::end_generation();
        println!();
        result.map_err(|error| format!("{path}: {error}"))?;
        if verbose {
            eprintln!(
                "{path}: {:.1} s of sound transcribed in {:.2} s",
                sound.seconds(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    Ok(true)
}

/// Whether the rows of `sounds` fit in a context of `n_ctx`, which is
/// known before they are encoded, the long part of the work.
pub fn fits(projector: &Projector, sounds: &[Sound], n_ctx: usize) -> Result<(), String> {
    let mut rows = 0usize;
    for sound in sounds {
        let heard = projector
            .heard_rows(sound)
            .map_err(|error| error.to_string())?;
        rows = rows.saturating_add(heard);
    }
    match rows < n_ctx {
        true => Ok(()),
        false => Err(format!(
            "the sounds make {rows} rows, which do not fit in a context of {n_ctx}"
        )),
    }
}

/// The prompt of one question about `attachments`, in the chat format if
/// there is one. Each `<__media__>` in the text stands for the next sound,
/// and those it leaves go before the text, as llama.cpp's command line puts
/// them.
pub fn prompt(
    model: &Model,
    format: Option<&Format>,
    system: Option<&str>,
    text: &str,
    attachments: &[Attachment],
) -> Result<smallm::model::Prompt, String> {
    let tokenizer = model.tokenizer();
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
    let text = smallm::media::with_markers(&placed, attachments);
    let Some(format) = format else {
        return Ok(generate::text_prompt(tokenizer, &text, attachments));
    };
    let mut messages: Vec<Message> = system
        .iter()
        .map(|text| Message::new(Role::System, *text))
        .collect();
    messages.push(Message::new(Role::User, text));
    generate::chat_prompt(tokenizer, format, &messages, attachments).map_err(|e| e.to_string())
}
