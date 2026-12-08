//! Sounds in prompts: `smallm run --audio`, and what the server shares of it.
//!
//! A model hears through an encoder in a file of its own, llama.cpp's
//! `mmproj` file, which `--mmproj` names. The encoder makes rows of
//! embeddings of a sound, and the prompt holds them where a marker of the
//! sound is, after the chat template has written the conversation.

use smallm::Model;
use smallm::audio::wav::{self, Sound};
use smallm::chat::{Format, Message, Role};
use smallm::generate;
use smallm::media::{Attachment, Kind, Piece, Projector};

use crate::args::{Args, Spec, value};

/// The encoders of a model, shared with `smallm serve`.
pub const MMPROJ: Spec = value(
    "mmproj",
    None,
    "The encoders that read images and sounds for the model, an mmproj file",
);

/// Options of `smallm run` that give a model sounds to hear.
pub const SOUND_SPECS: [Spec; 2] = [
    MMPROJ,
    value(
        "audio",
        None,
        "A sound for the model to hear, a WAV file, with --mmproj. Repeatable. \
         <__media__> in the prompt says where",
    ),
];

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

/// Reads a sound file: a WAV file of any rate and number of channels.
pub fn read_sound(path: &str) -> Result<Sound, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{path}: {error}"))?;
    wav::read(&bytes).map_err(|error| format!("{path}: {error}"))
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

/// The sounds of `--audio`, attached, or none.
pub fn attachments(args: &Args, model: &Model) -> Result<Vec<Attachment>, String> {
    let paths = args.all("audio");
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let path = args
        .get("mmproj")
        .ok_or("--audio needs the model's encoders: give their mmproj file with --mmproj")?;
    let threads = args
        .number("threads-batch")?
        .or(args.number("threads")?)
        .unwrap_or(0);
    let projector = open_projector(path, threads)?;
    let mut attachments = Vec::with_capacity(paths.len());
    for path in &paths {
        let sound = read_sound(path)?;
        attachments.push(attach(&projector, &sound, model)?);
    }
    Ok(attachments)
}

/// What stands for a sound in a prompt, as in llama.cpp's.
pub const PLACEHOLDER: &str = "<__media__>";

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
        let Some((before, after)) = rest.split_once(PLACEHOLDER) else {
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
