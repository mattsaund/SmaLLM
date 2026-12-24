//! Sounds in prompts: `smallm run --audio`, and what the server shares of it.
//!
//! A model hears through an encoder in a file of its own, llama.cpp's
//! `mmproj` file, which `--mmproj` names or which is found next to the
//! model (see `encoders.rs`). The encoder makes rows of
//! embeddings of a sound, and the prompt holds them where a marker of the
//! sound is, after the chat template has written the conversation.
//!
//! A model that learned to write while it listens needs no prompt. It prints
//! what it hears as it comes, from a file or from a recorder:
//! `arecord -f S16_LE -r 16000 | smallm run MODEL --audio -`.

use std::io::{Read, Write};
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

use smallm::audio::resample::Resampler;
use smallm::audio::wav::{self, Incoming, Sound};
use smallm::chat::{Format, Message, Role, Thinking};
use smallm::generate::{self, Options, Stats};
use smallm::gpu::DeviceChoice;
use smallm::media::{Attachment, Kind, Piece, Projector, Scribe, Until};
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
pub const SOUND_SPECS: [Spec; 3] = [
    MMPROJ,
    value(
        "audio",
        None,
        "A sound for the model to hear: a WAV file, or samples at 24 kHz, \
         16-bit in a .pcm file or floats in a .f32 one. May be repeated. <__media__> in the \
         prompt says where each goes. - reads a WAV file from standard input, which \
         Voxtral Realtime, LFM3-Audio and Cohere Transcribe write down while it is recorded",
    ),
    value(
        "language",
        None,
        "The language of the sounds that the model writes down, by a code such as de or by \
         its name (default: the model finds it out)",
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

/// The code of `language` where that is a name, or a code with a country. What
/// nobody knows stays as it is.
pub fn language_code(language: &str) -> &str {
    known_language(language).map_or(language, |known| LANGUAGES[known].0)
}

/// The question that has a model write down a sound in plain words, as
/// llama.cpp's server asks it: `hint`, if there is one, and the `language`.
pub fn plain_question(hint: &str, language: &str) -> String {
    let question = if hint.is_empty() { TRANSCRIBE } else { hint };
    match language {
        "" => question.to_string(),
        language => format!("{question} (language: {language})"),
    }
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
pub struct Transcript {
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

    /// All of it so far.
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Adds `text`, without the space that many models begin with. Returns what
    /// is new of the transcript.
    pub fn add(&mut self, text: &str) -> &str {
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
const TRANSCRIBE: &str = "Transcribe audio to text";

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
/// raw samples at 24 kHz, as [`wav::read_named`] tells them apart. [`STDIN`] is
/// a WAV file from standard input.
pub fn read_sound(path: &str) -> Result<Sound, String> {
    let bytes = match path {
        STDIN => {
            let mut bytes = Vec::new();
            let read = std::io::stdin().read_to_end(&mut bytes);
            read.map(|_| bytes)
        }
        path => std::fs::read(path),
    };
    let bytes = bytes.map_err(|error| format!("{path}: {error}"))?;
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

/// Whether all that `model` does is to write down what it hears, as Voxtral
/// Realtime and Cohere Transcribe do.
pub fn only_writes_down(model: &Model) -> bool {
    model.config().realtime_delay.is_some() || model.attends_to_media()
}

/// What `--audio` calls the sound that comes through standard input.
const STDIN: &str = "-";

/// The sounds of `--audio`, and the encoder that the model hears them through.
pub struct Ears {
    projector: Projector,
    paths: Vec<String>,
    /// The language of `--language`.
    language: String,
}

impl Ears {
    /// Opens the encoder of the model that the user named as `name`, if there
    /// is anything to hear.
    pub fn open(args: &Args, name: &str, model: &Model) -> Result<Option<Ears>, String> {
        let paths = args.all("audio");
        if paths.is_empty() {
            return match only_writes_down(model) {
                true => Err(
                    "this model only writes down what it hears. Give it a sound with \
                             --audio FILE, or with --audio - one that is being recorded"
                        .to_string(),
                ),
                false => Ok(None),
            };
        }
        let path = encoders::path(args, name, model, Kind::Sound, true)?.expect("needed");
        let projector = open_projector(&path.to_string_lossy(), encoders::threads(args)?)?;
        let language = args.get("language").unwrap_or_default().to_string();
        Ok(Some(Ears {
            projector,
            paths,
            language,
        }))
    }

    /// Whether one of the sounds comes through standard input.
    pub fn read_stdin(&self) -> bool {
        self.paths.iter().any(|path| path == STDIN)
    }

    /// Prints what is said in the sounds while the model hears them, each on a
    /// line of its own, if that is all it does. One that can be asked about
    /// sounds too does that if they are `alone`, without a question, and come
    /// through standard input or are too long for its context. Cohere
    /// Transcribe can be told how to write one down, by a system message. False
    /// if the model is to be asked.
    pub fn write_live(
        &self,
        session: &mut Session,
        alone: bool,
        verbose: bool,
    ) -> Result<bool, String> {
        let model = std::sync::Arc::clone(session.model());
        if !Scribe::knows(&model, &self.projector) {
            return Ok(false);
        }
        if model.attends_to_media() && !alone {
            return Ok(false);
        }
        let read = |path: &String| match &path[..] {
            STDIN => Ok(None),
            path => read_sound(path).map(Some),
        };
        let sounds: Vec<Option<Sound>> = self.paths.iter().map(read).collect::<Result<_, _>>()?;
        if !only_writes_down(&model) {
            let files: Vec<Sound> = sounds.iter().flatten().cloned().collect();
            let fit = !self.read_stdin() && fits(&self.projector, &files, session.n_ctx()).is_ok();
            if fit || !alone {
                return Ok(false);
            }
        }
        for (path, sound) in self.paths.iter().zip(&sounds) {
            session.clear();
            let start = Instant::now();
            let scribe = Scribe::new(&model, &self.projector);
            let mut scribe = scribe.map_err(|error| error.to_string())?;
            let told = scribe.set_language(language_code(&self.language));
            told.map_err(|error| error.to_string())?;
            crate::term::begin_generation();
            let seconds = match sound {
                Some(sound) => {
                    let mut text = Transcript::default();
                    let mut print =
                        |piece: &str| print(text.add(piece)) && !crate::term::interrupted();
                    let written = scribe.write_down(session, sound, &mut print);
                    written
                        .map(|()| sound.seconds())
                        .map_err(|error| format!("{path}: {error}"))
                }
                None => write_recording(&mut scribe, session),
            };
            crate::term::end_generation();
            let seconds = seconds?;
            println!();
            if verbose {
                let took = start.elapsed().as_secs_f64();
                eprintln!("{path}: {seconds:.1} s of sound written down in {took:.2} s");
            }
        }
        Ok(true)
    }

    /// What the encoder makes of the sounds, for prompts of `model`. Sounds
    /// whose rows would not fit in a context of `n_ctx` are refused before they
    /// are encoded. `verbose` prints how long the encoder took, as it does for
    /// images.
    pub fn recordings(
        &self,
        model: &Model,
        n_ctx: usize,
        verbose: bool,
    ) -> Result<Vec<Recording>, String> {
        let sounds = self.paths.iter().map(|path| read_sound(path));
        let sounds = sounds.collect::<Result<Vec<_>, _>>()?;
        fits(&self.projector, &sounds, n_ctx)?;
        let hear = |(path, sound): (&String, &Sound)| {
            let start = Instant::now();
            let attachment = attach(&self.projector, sound, model)?;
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
                language: self.language.clone(),
                hint: String::new(),
            })
        };
        self.paths.iter().zip(&sounds).map(hear).collect()
    }
}

/// Prints `text` at once. False where nobody reads it any more.
fn print(text: &str) -> bool {
    let mut out = std::io::stdout().lock();
    let written = out.write_all(text.as_bytes());
    written.and_then(|()| out.flush()).is_ok()
}

/// Has `scribe` write down the sound that comes through standard input while it
/// is recorded, up to its end or until Ctrl+C is pressed. Returns how many
/// seconds it had.
///
/// A thread of its own takes what comes, since a recorder that has to wait for
/// the model loses sound.
fn write_recording(scribe: &mut Scribe, session: &mut Session) -> Result<f64, String> {
    let failed = |error: smallm::Error| format!("standard input: {error}");
    let incoming = Incoming::new(std::io::stdin()).map_err(failed)?;
    let mut ear = Resampler::new(incoming.rate(), Scribe::RATE);
    let (sender, sounds) = std::sync::mpsc::channel();
    let reader = std::thread::Builder::new().name("smallm-stdin".to_string());
    let read = move || {
        for piece in incoming {
            if sender.send(piece).is_err() {
                break;
            }
        }
    };
    reader.spawn(read).map_err(|error| error.to_string())?;
    let mut heard = 0;
    let mut text = Transcript::default();
    let mut print = |piece: &str| print(text.add(piece));
    let mut hear = |samples: Vec<f32>, until: Until| {
        heard += samples.len();
        scribe.hear(session, &samples, until, &mut print)
    };
    let mut goes_on = true;
    while goes_on && !crate::term::interrupted() {
        let mut samples = match sounds.recv_timeout(Duration::from_millis(100)) {
            Ok(piece) => piece.map_err(failed)?,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        // What came while the model was busy is heard together.
        for piece in sounds.try_iter() {
            samples.extend(piece.map_err(failed)?);
        }
        goes_on = hear(ear.push(&samples), Until::More).map_err(failed)?;
    }
    if goes_on {
        hear(ear.finish(), Until::End).map_err(failed)?;
    }
    Ok(heard as f64 / f64::from(Scribe::RATE))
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
    fn a_language_has_a_name_and_a_code() {
        for language in ["de", "DE", "de-AT", "de_CH", "German", "german"] {
            assert_eq!(language_code(language), "de", "{language}");
        }
        // What nobody knows is left to the model, which says so.
        for language in ["", "Klingon", "tlh"] {
            assert_eq!(language_code(language), language);
        }
        assert_eq!(plain_question("", ""), TRANSCRIBE);
        assert_eq!(plain_question("Ada and Bob", ""), "Ada and Bob");
        let german = "Transcribe audio to text (language: de)";
        assert_eq!(plain_question("", "de"), german);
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
