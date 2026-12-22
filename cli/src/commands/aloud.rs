//! Answers aloud: `smallm run --speech`.
//!
//! A model that takes part in a conversation in speech, LFM3-Omni, writes its
//! answer and says it, a second of each by turns. The text is printed as it
//! comes, and the sound goes into a WAV file, or to standard output as it is
//! made. Then the text goes to standard error.

use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Arc;

use smallm::generate::Options;
use smallm::model::Prompt;
use smallm::speech::{Form, Reply, Voice};
use smallm::{Model, Session};

use super::encoders;
use super::speak::{Output, open_voice};
use crate::args::{Args, Spec, value};
use crate::{models, term};

/// The option of `smallm run` for it.
pub const SPEECH: Spec = value(
    "speech",
    None,
    "Have a model that speaks as well as it writes, such as LFM3-Omni, say its answer too: into \
     this WAV file, or to standard output (-) as it is made",
);

/// What says the answers of the model that the user named as `name`, where
/// `--speech` asks for that: the synthesizer of its mmproj file.
pub fn voice(args: &Args, name: &str, model: &Arc<Model>) -> Result<Option<Voice>, String> {
    if !args.given("speech") {
        return Ok(None);
    }
    let file: Option<PathBuf> = match args.get("mmproj") {
        Some(name) => Some(models::resolve(name)?),
        None => encoders::find_synth(&models::resolve(name)?),
    };
    let file = file.ok_or(
        "--speech is for a model that speaks through its mmproj file, and none was found next to \
         the model. Name it with --mmproj",
    )?;
    let voice = open_voice(&file, model, encoders::threads(args)?)?;
    match voice.replies() {
        true => Ok(Some(voice)),
        false => Err(
            "--speech is for a model that answers in speech, and this one only reads \
                      texts aloud: use smallm speak"
                .to_string(),
        ),
    }
}

/// Answers `prompt` in `session` through `voice`, as `--speech` says.
pub fn answer(
    args: &Args,
    voice: &Voice,
    session: &mut Session,
    prompt: &Prompt,
    options: &Options,
) -> Result<Reply, String> {
    let path = args.get("speech").unwrap_or("-");
    let mut output = Output::to(path, path == "-", (voice.rate(), voice.channels()));
    let mut samples = Vec::new();
    term::begin_generation();
    let result = voice.reply(session, prompt, Form::Speech, options, |piece| {
        let heard = output.take(piece.samples);
        if path != "-" {
            samples.extend_from_slice(piece.samples);
        }
        heard && show(piece.text, path == "-") && !term::interrupted()
    });
    term::end_generation();
    let reply = result.map_err(|error| error.to_string())?;
    show("\n", path == "-");
    output.finish(&samples, (voice.rate(), voice.channels()))?;
    Ok(reply)
}

/// Prints `text`, to standard error where the sound goes to standard output.
/// False once nobody reads it.
fn show(text: &str, aside: bool) -> bool {
    let write = |out: &mut dyn Write| out.write_all(text.as_bytes()).and_then(|()| out.flush());
    match aside {
        true => write(&mut io::stderr().lock()),
        false => write(&mut io::stdout().lock()),
    }
    .is_ok()
}
