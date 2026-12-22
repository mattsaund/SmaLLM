//! Sounds in prompts: `smallm run --audio`, and what the server shares of it.
//!
//! A model hears through an encoder in a file of its own, llama.cpp's
//! `mmproj` file, which `--mmproj` names or which is found next to the
//! model (see `encoders.rs`). The encoder makes rows of
//! embeddings of a sound, and the prompt holds them where a marker of the
//! sound is, after the chat template has written the conversation.

use std::time::Instant;

use smallm::audio::wav::{self, Sound};
use smallm::chat::{Format, Message, Role, Thinking};
use smallm::generate::{self, Options, Stats};
use smallm::gpu::DeviceChoice;
use smallm::media::{Attachment, Kind, Piece, Projector};
use smallm::model::Prompt;
use smallm::request::MEDIA_MARK;
use smallm::{Model, Session, SessionConfig};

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

/// A sound for a model to hear or to write down.
pub struct Recording {
    /// What the model's encoder made of it.
    pub attachment: Attachment,
    pub seconds: f64,
    /// The language it is in, a code or a name, if that is known.
    pub language: String,
    /// What to know about it, such as names that come up.
    pub hint: String,
}

/// Languages that models write down, by their codes and English names. Those
/// that [`QWEN3`] counts are Qwen3-ASR's.
const LANGUAGES: [(&str, &str); 32] = [
    ("zh", "Chinese"),
    ("en", "English"),
    ("yue", "Cantonese"),
    ("ar", "Arabic"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("pt", "Portuguese"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
    ("ja", "Japanese"),
    ("tr", "Turkish"),
    ("hi", "Hindi"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("sv", "Swedish"),
    ("da", "Danish"),
    ("fi", "Finnish"),
    ("pl", "Polish"),
    ("cs", "Czech"),
    ("fil", "Filipino"),
    ("fa", "Persian"),
    ("el", "Greek"),
    ("hu", "Hungarian"),
    ("mk", "Macedonian"),
    ("ro", "Romanian"),
    ("he", "Hebrew"),
    ("uk", "Ukrainian"),
];
const QWEN3: usize = 30;

/// Where `language`, a code such as `de` or `de-AT` or a name, is in
/// [`LANGUAGES`].
fn known_language(language: &str) -> Option<usize> {
    let code = language.split(['-', '_']).next()?;
    LANGUAGES.iter().position(|(known, name)| {
        known.eq_ignore_ascii_case(code) || name.eq_ignore_ascii_case(language)
    })
}

/// What has a model write a sound down.
struct Dictation {
    system: String,
    user: String,
    /// The start of its answer.
    begun: String,
}

/// How a model with the chat template `template` learned to be asked to write
/// down `recording`. `None` for one that learned no words of its own for that,
/// which is asked in plain ones ([`TRANSCRIBE`]). The words are those of
/// llama.cpp's `common_chat_get_asr_prompt`, and of Qwen3-ASR's own code.
fn dictation(template: &str, recording: &Recording) -> Option<Dictation> {
    let Recording {
        attachment,
        seconds,
        language,
        hint,
    } = recording;
    let marker = attachment.marker();
    let has = |text: &str| template.contains(text);
    let known = known_language(language);
    let own = |system: String, user: String| Dictation {
        system,
        user,
        begun: String::new(),
    };
    if has("<|tool_list_start|>") && has("<|tool_list_end|>") {
        // LFM2.5-Audio, which was told of no language.
        Some(own("Perform ASR.".to_string(), format!("{hint}{marker}")))
    } else if has("<additional_tools>") {
        // LFM3-Omni.
        let system = match known.map_or(&language[..], |known| LANGUAGES[known].1) {
            "" => "Perform ASR.".to_string(),
            name => format!("Perform ASR in {name}."),
        };
        Some(own(system, format!("{hint}{marker}")))
    } else if has("transcribes audio input into text output in JSON format") {
        // VibeVoice-ASR, which has to know the length.
        let keys = "with these keys: Start time, End time, Speaker ID, Content";
        let request = match &hint[..] {
            "" => format!("please transcribe it {keys}"),
            hint => format!("with extra info: {hint}\n\nPlease transcribe it {keys}"),
        };
        let user = format!("{marker}\nThis is a {seconds:.2} seconds audio, {request}");
        Some(own(String::new(), user))
    } else if has("<asr_text>") {
        // Qwen3-ASR begins with the language, unless that is given.
        let known = known.filter(|&known| known < QWEN3);
        let begun = known.map(|known| format!("language {}<asr_text>", LANGUAGES[known].1));
        Some(Dictation {
            system: hint.to_string(),
            user: marker.to_string(),
            begun: begun.unwrap_or_default(),
        })
    } else {
        None
    }
}

/// The prompt that has `model` write down `recording`, for a model that learned
/// to be asked for that in words of its own.
pub fn dictation_prompt(
    model: &Model,
    format: &Format,
    recording: &Recording,
) -> Option<smallm::Result<Prompt>> {
    let asked = dictation(model.chat_template()?, recording)?;
    let system = Some(asked.system).filter(|text| !text.is_empty());
    let system = system.map(|text| Message::new(Role::System, text));
    let messages = system
        .into_iter()
        .chain([Message::new(Role::User, asked.user)]);
    let messages: Vec<Message> = messages.collect();
    let format = format.clone().with_thinking(Thinking::Off);
    let attachments = std::slice::from_ref(&recording.attachment);
    let tokenizer = model.tokenizer();
    let prompt = generate::chat_prompt(tokenizer, &format, &messages, attachments);
    Some(prompt.map(|mut prompt| {
        prompt.push_tokens(&tokenizer.encode_parts(&[(&asked.begun, true)], false));
        prompt
    }))
}

/// Has a model write down the sound of `prompt`. `on_text` gets the transcript
/// as it is written, and says whether to go on. Returns all of it.
pub fn write_down(
    session: &mut Session,
    prompt: &Prompt,
    options: &Options,
    mut on_text: impl FnMut(&str) -> bool,
) -> smallm::Result<(String, Stats)> {
    let mut transcript = Transcript::default();
    let stats = generate::run_prompt_with(session, prompt, options, |piece| {
        on_text(match piece.reasoning {
            true => "",
            false => transcript.take(piece.text),
        })
    })?;
    on_text(transcript.finish());
    Ok((transcript.text, stats))
}

/// What a model wrote down, as it comes. Qwen3-ASR says the language first,
/// `language English<asr_text>`, which is no part of it.
#[derive(Default)]
struct Transcript {
    /// The transcript so far.
    text: String,
    /// What was written before it was clear whether it is part of it.
    held: String,
    /// Whether what comes is.
    begun: bool,
}

impl Transcript {
    /// Takes more of what the model writes. Returns what is new of the
    /// transcript.
    fn take(&mut self, piece: &str) -> &str {
        const LANGUAGE: &str = "language ";
        const MARK: &str = "<asr_text>";
        /// The longest name of a language, and more.
        const LONGEST: usize = 64;
        if self.begun {
            return self.add(piece);
        }
        self.held.push_str(piece);
        let held = std::mem::take(&mut self.held);
        if let Some((_, text)) = held.split_once(MARK) {
            self.begun = true;
            return self.add(text);
        }
        let open = LANGUAGE.starts_with(&held[..]) || held.starts_with(LANGUAGE);
        if open && held.len() < LONGEST {
            self.held = held;
            return "";
        }
        self.begun = true;
        self.add(&held)
    }

    /// Ends it. Returns what was held back to the end.
    fn finish(&mut self) -> &str {
        let held = std::mem::take(&mut self.held);
        self.add(&held)
    }

    /// Adds `text`, without the space that many models begin with.
    fn add(&mut self, text: &str) -> &str {
        let text = match self.text.is_empty() {
            true => text.trim_start(),
            false => text,
        };
        let from = self.text.len();
        self.text.push_str(text);
        &self.text[from..]
    }
}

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

/// The sounds of `--audio`, or none, heard through the encoders of the model
/// the user named as `name`. Sounds whose rows would not fit in a
/// context of `n_ctx` are refused before they are encoded. `verbose` prints
/// how long the encoder took, as it does for images.
pub fn recordings(
    args: &Args,
    name: &str,
    model: &Model,
    n_ctx: usize,
    verbose: bool,
) -> Result<Vec<Recording>, String> {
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
    let hear = |(path, sound): (&String, &Sound)| {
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
        Ok(Recording {
            attachment,
            seconds: sound.seconds(),
            language: String::new(),
            hint: String::new(),
        })
    };
    paths.iter().zip(&sounds).map(hear).collect()
}

/// Transcribes the sounds of `--audio` as they are heard, one after another,
/// where the model is one that transcribes so (Voxtral Realtime): the text is
/// printed as it comes. False where the model is another, for the sounds to
/// go in a prompt.
pub fn realtime(
    args: &Args,
    name: &str,
    model: &Model,
    session: &mut Session,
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
) -> Result<Prompt, String> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_are_asked_for_transcripts_in_their_own_words() {
        let recording = |language: &str, hint: &str| Recording {
            attachment: Attachment::new(Vec::new()),
            seconds: 11.0,
            language: language.to_string(),
            hint: hint.to_string(),
        };
        let ask = |template: &str, language: &str, hint: &str| {
            let recording = recording(language, hint);
            let marker = recording.attachment.marker().to_string();
            let asked = dictation(template, &recording)?;
            Some([asked.system, asked.user.replace(&marker, "#"), asked.begun])
        };
        let (lfm2, lfm3) = ("<|tool_list_start|><|tool_list_end|>", "<additional_tools>");
        let vibe = "You transcribes audio input into text output in JSON format.";
        let keys = "with these keys: Start time, End time, Speaker ID, Content";
        let plain = format!("#\nThis is a 11.00 seconds audio, please transcribe it {keys}");
        let hinted = format!(
            "#\nThis is a 11.00 seconds audio, with extra info: Ada\n\nPlease transcribe it {keys}"
        );
        for (template, language, hint, expected) in [
            (lfm2, "de", "", ["Perform ASR.", "#", ""]),
            (lfm3, "", "", ["Perform ASR.", "#", ""]),
            (lfm3, "de-AT", "", ["Perform ASR in German.", "#", ""]),
            (lfm3, "Klingon", "", ["Perform ASR in Klingon.", "#", ""]),
            (vibe, "de", "", ["", &plain, ""]),
            (vibe, "", "Ada", ["", &hinted, ""]),
            ("<asr_text>", "", "Ada", ["Ada", "#", ""]),
            (
                "<asr_text>",
                "french",
                "",
                ["", "#", "language French<asr_text>"],
            ),
            // One that it did not learn.
            ("<asr_text>", "he", "", ["", "#", ""]),
        ] {
            let asked = ask(template, language, hint).unwrap();
            assert_eq!(asked, expected, "{template} {language} {hint}");
        }
        assert!(ask("{{ messages }}", "de", "").is_none());
        assert_eq!(LANGUAGES[QWEN3 - 1].1, "Romanian");
    }

    #[test]
    fn a_transcript_has_no_word_about_its_language() {
        let write = |pieces: &[&str]| {
            let mut transcript = Transcript::default();
            let mut sent: Vec<String> = Vec::new();
            for piece in pieces {
                sent.push(transcript.take(piece).to_string());
            }
            sent.push(transcript.finish().to_string());
            assert_eq!(sent.concat(), transcript.text);
            sent
        };
        // What Qwen3-ASR writes, and what others do.
        let own = ["language", " English", "<asr_text>", "Ask not", " what"];
        assert_eq!(write(&own), ["", "", "", "Ask not", " what", ""]);
        assert_eq!(write(&["language None<asr_text>"]), ["", ""]);
        assert_eq!(write(&[" And", " so"]), ["And", " so", ""]);
        assert_eq!(write(&["l", "a", "nd"]), ["", "", "land", ""]);
        // A word about languages that is no mark.
        assert_eq!(write(&["language ", "is"]), ["", "", "language is"]);
        let long = format!("language {}", "a".repeat(80));
        assert_eq!(write(&[&long]), [&long[..], ""]);
    }
}
