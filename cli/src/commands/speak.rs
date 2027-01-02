//! `smallm speak`: says a text with a text-to-speech model, into a WAV file.
//!
//! A model of OuteTTS writes codes of sound, and a vocoder, WavTokenizer,
//! makes a wave of them. The vocoder is a file of its own: the one
//! `--vocoder` names, or one beside the model with "wavtokenizer" in its
//! name.
//!
//! Other models speak through the synthesizer of their mmproj file, as
//! llama.cpp's `llama-tts` has them: the one `--mmproj` names, or one beside
//! the model that makes sound. Each takes the settings of its own code for
//! choosing tokens, which the options here change. `--voice` says who
//! speaks: a voice of the file by its name, or a recording to clone. YuE2
//! and MiniMax Music 3 sing. YuE2 writes the score of a song first, which
//! `--score` keeps.
//!
//! Hibiki and Moshi speak while they listen. They answer the recording of
//! `--audio` in place of a text, and what they write goes to standard output.
//!
//! With `--stream` the sound goes out while the rest is still made, so that a
//! player at the other end of a pipe starts early.

use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use smallm::audio::wav;
use smallm::generate::Finish;
use smallm::gguf::Gguf;
use smallm::media::Projector;
use smallm::model::Vocoder;
use smallm::speech::{Listener, Options, Progress, Speaker, Speech, Spoken, Voice};
use smallm::{Model, Session, SessionConfig};

use super::{SESSION_SPECS, describe, encoders, load_to_run, session_config, sound};
use crate::args::{self, Args, Spec, switch, value};
use crate::{models, term};

const SPECS: [Spec; 20] = [
    value(
        "audio",
        None,
        "A recording to answer in place of a text, a WAV file, for Hibiki and Moshi, which speak \
         while they listen",
    ),
    value(
        "output",
        Some('o'),
        "The file to write: a WAV file, or raw 16-bit samples if it ends in .pcm or .raw. \
         - writes WAV to standard output (default: speech.wav)",
    ),
    VOCODER,
    value(
        "mmproj",
        None,
        "The synthesizer that makes the sound of a model other than OuteTTS, its mmproj file \
         (default: one beside the model that makes sound)",
    ),
    SPEAKER,
    VOICE,
    VOICE_TEXT,
    value(
        "score",
        None,
        "Write the score of YuE2's song to this file, in ABC notation",
    ),
    LANG,
    value(
        "speed",
        None,
        "How fast to speak, 1 for the voice's own pace, for Kokoro, tiny-voca, ZONOS3 and Reverb \
         (default: 1)",
    ),
    value(
        "loudness",
        None,
        "How loud to speak, in LUFS such as -23, for ZONOS3 (default: the model's own)",
    ),
    value(
        "steps",
        None,
        "The steps that turn noise into sound, for YuE2, MiniMax Music 3 and VoxCPM2, or the \
         passes that decide the codes of Reverb's. Fewer are faster and less accurate (default: \
         the model's own: 32, 30, 10 and 8)",
    ),
    value(
        "guidance",
        None,
        "How far to steer the first three of these toward the text, 1 for not at all (default: \
         the model's own)",
    ),
    value(
        "max-tokens",
        Some('n'),
        "Stop after this many tokens, about 75 for every second of OuteTTS's speech \
         (default: 4096, or the model's own)",
    ),
    value(
        "temp",
        None,
        "Randomness, 0 for none (default: 1, or the model's own)",
    ),
    value(
        "top-k",
        None,
        "Choose among the k most likely tokens, 0 for all (default: 4, or the model's own)",
    ),
    value("seed", None, "Seed of the random draw (default: random)"),
    switch(
        "guide",
        None,
        "Start each word with its own first token, so that none is left out or made up",
    ),
    switch(
        "stream",
        None,
        "With -o -, write the sound while the rest is still made, for a player that reads from a \
         pipe",
    ),
    switch("quiet", Some('q'), "Print nothing but errors"),
];

/// Who speaks, in which words and which language. `smallm serve` takes these
/// for requests that do not say.
pub const VOICE: Spec = value(
    "voice",
    None,
    "Who speaks: a voice of the model's mmproj file by its name, such as Kokoro's af_heart, or a \
     WAV file of someone speaking, whose voice to clone (default: the first voice of the file). \
     A name it does not have lists those it has. LFM3-Omni speaks as female (the default) or \
     male. For YuE2, what it writes before it sings: a score with chords (full, the default), \
     the melody alone (melody), or nothing (off)",
);
pub const VOICE_TEXT: Spec = value(
    "voice-text",
    None,
    "The words that the recording of --voice says, for Reverb, which needs them, and for Drama \
     3, Fish S2 Pro and Qwen3-TTS, which clone a voice better when they know them",
);
pub const LANG: Spec = value(
    "lang",
    None,
    "The language of the text, by a code such as en, en-gb or de, for Kokoro, Qwen3-TTS, \
     ZONOS3, LFM3-Omni and Reverb (default: the model's own, mostly English, or that of Reverb's \
     voice)",
);

/// Shared with `smallm serve`.
pub const VOCODER: Spec = value(
    "vocoder",
    None,
    "The vocoder that makes waves of a speech model's codes, a WavTokenizer file \
     (default: one beside the model with wavtokenizer in its name)",
);

/// Shared with `smallm serve`.
pub const SPEAKER: Spec = value(
    "speaker",
    None,
    "How to speak: an OuteTTS speaker file, in JSON (default: OuteTTS's en_male_1)",
);

/// The context a speech takes when the command line does not say: its
/// prompt is about 900 tokens, and a second of speech some 80 more.
const CONTEXT: usize = 8192;

fn specs() -> Vec<Spec> {
    SPECS.into_iter().chain(SESSION_SPECS).collect()
}

/// The families that speak through the synthesizer in their mmproj file, and
/// what each speaks.
const FAMILIES: [(&str, &str); 16] = [
    (
        "Kokoro",
        "English, in the voices of its file, at any --speed",
    ),
    (
        "tiny-voca",
        "English, in the two voices of its file, at any --speed",
    ),
    ("Pocket TTS", "in the voices of its file, or a cloned one"),
    ("Phonon", "English, in the voice of its file"),
    (
        "Qwen3-TTS",
        "ten languages, in a voice of its own or a cloned one",
    ),
    (
        "VoxCPM2",
        "many languages, in a cloned voice or one described in parentheses",
    ),
    (
        "ZONOS3",
        "43 languages, in the voices of its file or a cloned one",
    ),
    (
        "Chatterbox Turbo",
        "English, in the voice of its file or a cloned one",
    ),
    (
        "Fish S2 Pro",
        "many languages, several speakers in a text, or a cloned voice",
    ),
    (
        "Drama 3",
        "many languages, up to 16 speakers in a text, or a cloned voice",
    ),
    (
        "Reverb",
        "seven languages, in the voices of its file or a cloned one",
    ),
    ("LFM3-Omni", "18 languages, in a female or a male voice"),
    ("Soprano", "English, in a voice of its own"),
    (
        "YuE2",
        "songs in stereo, of a style and lyrics, with a score it writes first",
    ),
    (
        "MiniMax Music 3",
        "songs in stereo, of a style and lyrics, up to six minutes",
    ),
    (
        "Hibiki, Moshi",
        "what they hear in --audio: Hibiki says French in English, Moshi answers",
    ),
];

pub fn help() -> String {
    let families = FAMILIES.map(|(name, what)| format!("  {name:<18}{what}\n"));
    format!(
        "Usage: smallm speak <model> [text] [options]\n       \
         smallm speak <model> --audio FILE [options]\n\n\
         Says the text with a speech model and writes the sound to a file.\n\
         Without a text, it reads standard input. With --audio it answers a\n\
         recording, and prints what it says.\n\n\
         Most models speak through the synthesizer in their mmproj file:\n\n\
         {}\n\
         OuteTTS 0.2 and 0.3 speak English through a vocoder, WavTokenizer.\n\
         Kokoro, tiny-voca and ZONOS3 write numbers and symbols out as words.\n\
         Give the others words.\n\n\
         The text of a song has a line [Tags], the style, a line [Lyrics] and the\n\
         words. YuE2 also takes a score to sing, under a line [ABC].\n\n\
         Options:\n{}",
        families.concat(),
        args::describe(&specs())
    )
}

/// What speaks: a model of OuteTTS and its vocoder, or a model and the
/// synthesizer of its mmproj file. The large parts are boxed, so that both
/// are small.
enum Talker {
    OuteTts {
        speech: Speech,
        vocoder: Box<Vocoder>,
    },
    Voice(Box<Voice>),
}

impl Talker {
    /// The talker of the model at `path`, by the options. A vocoder means
    /// OuteTTS, an mmproj file a synthesizer. Without either, OuteTTS's
    /// models look for a vocoder beside them and others for a synthesizer.
    fn new(args: &Args, model: &Arc<Model>, path: &Path) -> Result<Talker, String> {
        let wants_voice = args.get("mmproj").is_some() || !Speech::is_in(model);
        if args.get("vocoder").is_some() || !wants_voice {
            let options = [
                "voice",
                "voice-text",
                "lang",
                "speed",
                "loudness",
                "steps",
                "guidance",
            ];
            if let Some(name) = options.iter().find(|name| args.has(name)) {
                return Err(format!(
                    "--{name} is for models that speak through their mmproj file: OuteTTS speaks \
                     English as its --speaker"
                ));
            }
            let vocoder = open_vocoder(args, path)?;
            let speech = Speech::new(Arc::clone(model), &vocoder, speaker(args)?)
                .map_err(|error| error.to_string())?;
            let vocoder = Box::new(vocoder);
            return Ok(Talker::OuteTts { speech, vocoder });
        }
        if args.has("speaker") || args.has("guide") {
            return Err("--speaker and --guide are OuteTTS's, and this model is not".to_string());
        }
        let file = match args.get("mmproj") {
            Some(name) => models::resolve(name)?,
            None => encoders::find_synth(path).ok_or(
                "this model does not speak by itself: give the mmproj file of its synthesizer \
                 with --mmproj, or a vocoder with --vocoder for OuteTTS",
            )?,
        };
        let mut voice = open_voice(&file, model, encoders::threads(args)?)?;
        choose_voice(args, &mut voice)?;
        if let Some(speed) = args.number("speed")? {
            let set = voice.set_speed(speed);
            set.map_err(|error| format!("--speed {speed}: {error}"))?;
        }
        if let Some(loudness) = args.number("loudness")? {
            let set = voice.set_loudness(loudness);
            set.map_err(|error| format!("--loudness {loudness}: {error}"))?;
        }
        Ok(Talker::Voice(Box::new(voice)))
    }

    /// The seconds of speech that a code or a token makes.
    fn seconds_per_token(&self) -> f64 {
        match self {
            Talker::OuteTts { vocoder, .. } => {
                vocoder.samples_per_code() as f64 / vocoder.sample_rate() as f64
            }
            Talker::Voice(voice) => voice.seconds_per_token(),
        }
    }

    /// The samples a second of what it says, and the channels.
    fn format(&self) -> (u32, u16) {
        match self {
            Talker::OuteTts { vocoder, .. } => (vocoder.sample_rate(), 1),
            Talker::Voice(voice) => (voice.rate(), voice.channels()),
        }
    }

    /// How tokens are chosen when the options do not say.
    fn options(&self) -> Options {
        match self {
            Talker::OuteTts { .. } => Options::default(),
            Talker::Voice(voice) => voice.options(),
        }
    }

    /// The context it takes when the options do not say. OuteTTS's prompt is
    /// about 900 tokens, and a second of speech some 80 more.
    fn context(&self) -> usize {
        match self {
            Talker::OuteTts { .. } => CONTEXT,
            Talker::Voice(voice) => voice.context(),
        }
    }

    /// Whether it speaks in a session of its model. The models of Kokoro and
    /// tiny-voca are encoders, which read the text at once.
    fn needs_session(&self) -> bool {
        match self {
            Talker::OuteTts { .. } => true,
            Talker::Voice(voice) => voice.needs_session(),
        }
    }

    /// Speaks `text` in `session`, as [`Speech::speak`] and [`Voice::speak`],
    /// or without one, as [`Voice::say`]. OuteTTS's sound comes at once, at
    /// the end.
    fn speak(
        &mut self,
        session: Option<&mut Session>,
        text: &str,
        options: &Options,
        mut listen: impl FnMut(Progress<'_>) -> bool,
    ) -> smallm::Result<Spoken> {
        match (self, session) {
            (Talker::OuteTts { speech, vocoder }, Some(session)) => {
                let samples = &[];
                let spoken = speech.speak(session, vocoder, text, options, |tokens| {
                    listen(Progress { tokens, samples })
                })?;
                listen(Progress {
                    tokens: spoken.written.codes.len(),
                    samples: &spoken.samples,
                });
                Ok(spoken)
            }
            (Talker::Voice(voice), Some(session)) => voice.speak(session, text, options, listen),
            (Talker::Voice(voice), None) => voice.say(text, options, listen),
            (Talker::OuteTts { .. }, None) => {
                Err(smallm::Error::invalid("OuteTTS speaks in a session"))
            }
        }
    }
}

/// The voice of `model` through the synthesizer in `file`, an mmproj file,
/// which computes on `threads` threads, zero for every core.
pub fn open_voice(file: &Path, model: &Arc<Model>, threads: usize) -> Result<Voice, String> {
    let projector = open_projector(file, threads)?;
    Voice::new(Arc::clone(model), Arc::new(projector))
        .map_err(|error| format!("{}: {error}", file.display()))
}

/// The mmproj file `file`, which computes on `threads` threads, zero for every
/// core.
fn open_projector(file: &Path, threads: usize) -> Result<Projector, String> {
    let shown = file.display();
    let gguf = Gguf::open(file).map_err(|error| format!("{shown}: {error}"))?;
    Projector::from_gguf(gguf, threads).map_err(|error| format!("{shown}: {error}"))
}

/// Has `voice` speak as `--voice` and `--voice-text` say, in the language of
/// `--lang`.
pub fn choose_voice(args: &Args, voice: &mut Voice) -> Result<(), String> {
    // A file that exists is a recording, anything else the name of one of
    // the model's voices.
    let said = args.get("voice-text");
    let recorded = args
        .get("voice")
        .is_some_and(|name| Path::new(name).is_file());
    if said.is_some() && !recorded {
        return Err(match args.get("voice") {
            Some(name) => format!("--voice-text goes with a recording, and {name} is no file"),
            None => "--voice-text goes with a recording, given to --voice".to_string(),
        });
    }
    if let Some(name) = args.get("voice") {
        match recorded {
            true => {
                let sound = sound::read_sound(name)?;
                voice.clone_voice_saying(&sound, said.unwrap_or_default())
            }
            false => voice.set_voice(name),
        }
        .map_err(|error| format!("--voice {name}: {error}"))?;
    }
    if let Some(language) = args.get("lang") {
        let set = voice.set_language(language);
        set.map_err(|error| format!("--lang {language}: {error}"))?;
    }
    Ok(())
}

/// Where the sound goes: into a file once it is whole, or to standard output,
/// with `--stream` as it is made.
pub struct Output<'a> {
    path: &'a str,
    streams: bool,
    /// The bytes that wait to go out, the header of the stream first, and what
    /// kept them from it.
    waiting: Vec<u8>,
    written: std::io::Result<()>,
}

impl<'a> Output<'a> {
    /// The output that `--output` and `--stream` ask for, of sound with `rate`
    /// samples a second in `channels` channels.
    fn new(args: &'a Args, format: (u32, u16)) -> Result<Output<'a>, String> {
        let path = args.get("output").unwrap_or("speech.wav");
        let streams = args.has("stream");
        if streams && path != "-" {
            return Err("--stream goes with -o -, which writes to standard output".to_string());
        }
        Ok(Output::to(path, streams, format))
    }

    /// An output into the file at `path`, or to standard output for `-`, as
    /// the sound is made if it `streams`.
    pub fn to(path: &'a str, streams: bool, (rate, channels): (u32, u16)) -> Output<'a> {
        Output {
            path,
            streams,
            waiting: wav::header(rate, channels, None),
            written: Ok(()),
        }
    }

    /// Takes `samples` more, which go out at once in a stream. False once
    /// nobody reads them.
    pub fn take(&mut self, samples: &[f32]) -> bool {
        if self.streams && !samples.is_empty() && self.written.is_ok() {
            self.waiting.extend(wav::pcm16(samples));
            self.written = write_out(&self.waiting);
            self.waiting.clear();
        }
        self.written.is_ok()
    }

    /// Writes all of the sound, `samples`, unless it went out as it was made.
    pub fn finish(mut self, samples: &[f32], (rate, channels): (u32, u16)) -> Result<(), String> {
        let path = self.path;
        if !self.streams {
            let raw = [".pcm", ".raw"].iter().any(|end| path.ends_with(end));
            let bytes = match raw {
                true => wav::pcm16(samples),
                false => wav::write_channels(samples, rate, channels),
            };
            match path {
                "-" => self.written = write_out(&bytes),
                _ => std::fs::write(path, &bytes).map_err(|error| format!("{path}: {error}"))?,
            }
        }
        self.written
            .map_err(|error| format!("cannot write the sound: {error}"))
    }
}

/// What `model`, the text side of Hibiki or Moshi at `path`, hears and speaks
/// with: the mmproj file that `--mmproj` names, or the one beside it.
pub fn open_listener(args: &Args, model: &Arc<Model>, path: &Path) -> Result<Listener, String> {
    let file = match args.get("mmproj") {
        Some(name) => models::resolve(name)?,
        None => encoders::find_synth(path).ok_or(
            "this model hears and speaks through its mmproj file, which is not beside it: name it \
             with --mmproj",
        )?,
    };
    let projector = open_projector(&file, encoders::threads(args)?)?;
    Listener::new(Arc::clone(model), Arc::new(projector))
        .map_err(|error| format!("{}: {error}", file.display()))
}

/// Has `model`, which speaks as it listens, answer the recording of `--audio`.
/// What it writes goes to standard output as it comes, or to standard error
/// where the sound goes there, and what it says goes into the file of
/// `--output`.
fn answer(args: &Args, model: &Arc<Model>, path: &Path) -> Result<(), String> {
    for name in ["voice", "voice-text", "lang", "speed", "speaker", "vocoder"] {
        if args.has(name) {
            return Err(format!(
                "--{name} is for models that say a text, and this one answers what it hears"
            ));
        }
    }
    let heard = args.get("audio").ok_or(
        "this model speaks while it listens: give it a recording with --audio, such as someone \
         who speaks French for Hibiki",
    )?;
    if args.positional(1).is_some() {
        return Err("this model answers the recording of --audio, and reads no text".to_string());
    }
    let sound = sound::read_sound(heard)?;
    let listener = open_listener(args, model, path)?;
    let config = SessionConfig {
        n_ctx: super::context_option(args)?.unwrap_or(listener.context()),
        ..session_config(args)?
    };
    let mut session = Session::new(Arc::clone(model), config).map_err(|e| e.to_string())?;
    let options = options(args, listener.options())?;
    let mut output = Output::new(args, (Listener::RATE, 1))?;
    let (path, quiet) = (output.path, args.has("quiet"));
    if !quiet {
        eprintln!("{}", describe(model));
    }
    term::install_interrupt_handler();
    term::begin_generation();
    let mut begun = false;
    let mut show = |text: &str| {
        if text.is_empty() {
            return;
        }
        begun = true;
        match path {
            "-" if quiet => {}
            "-" => eprint!("{text}"),
            _ => {
                print!("{text}");
                std::io::stdout().flush().ok();
            }
        }
    };
    let most = options.max_tokens;
    let answer = listener.answer(&mut session, &sound, &options, |said| {
        show(said.text);
        let enough = most > 0 && said.frames >= most;
        output.take(said.samples) && !enough && !term::interrupted()
    });
    term::end_generation();
    if begun {
        match path {
            "-" => eprintln!(),
            _ => println!(),
        }
    }
    let spoken = answer.map_err(|error| error.to_string())?.spoken;
    output.finish(&spoken.samples, (spoken.rate, spoken.channels))?;
    if !quiet {
        let took = spoken.written.generate_time + spoken.wave_time;
        let file = if path == "-" { "" } else { " | " };
        eprintln!(
            "{:.2} s heard and {:.2} s said in {:.2} s{file}{}",
            sound.seconds(),
            spoken.seconds(),
            took.as_secs_f64(),
            path.trim_start_matches('-'),
        );
    }
    Ok(())
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &specs())?;
    let usage = "Usage: smallm speak <model> [text]";
    let name = args.positional(0).ok_or(format!("which model? {usage}"))?;
    let path = models::resolve(name)?;
    if let Some(sound) = args.get("audio") {
        // Before standard input is waited for.
        std::fs::metadata(sound).map_err(|error| format!("{sound}: {error}"))?;
        let model = load_to_run(name, &args)?.model;
        if model.config().arch != "moshi" {
            return Err(
                "--audio is for models that speak while they listen, Hibiki and Moshi. `smallm run \
                 --audio` asks a model about a sound, and --voice clones the voice of one"
                    .to_string(),
            );
        }
        return answer(&args, &model, &path);
    }
    let text = match args.rest(1) {
        [] => {
            let mut text = String::new();
            std::io::stdin()
                .read_to_string(&mut text)
                .map_err(|error| format!("cannot read standard input: {error}"))?;
            text
        }
        words => words.join(" "),
    };
    let loaded = load_to_run(name, &args)?;
    let model = &loaded.model;
    if model.config().arch == "moshi" {
        return answer(&args, model, &path);
    }
    let mut talker = Talker::new(&args, model, &path)?;
    let config = SessionConfig {
        n_ctx: super::context_option(&args)?.unwrap_or(talker.context()),
        ..session_config(&args)?
    };
    let mut session = match talker.needs_session() {
        true => Some(Session::new(Arc::clone(model), config).map_err(|e| e.to_string())?),
        false => None,
    };
    let options = options(&args, talker.options())?;
    let mut output = Output::new(&args, talker.format())?;
    let quiet = args.has("quiet");
    if !quiet {
        eprintln!("{}", describe(model));
    }

    term::install_interrupt_handler();
    term::begin_generation();
    let shows = !quiet && term::stderr_is_terminal();
    let per_token = talker.seconds_per_token();
    let mut shown = Instant::now();
    let spoken = talker.speak(session.as_mut(), &text, &options, |heard| {
        if shows && shown.elapsed().as_millis() >= 100 {
            shown = Instant::now();
            eprint!("\rspeaking: {:.1} s", heard.tokens as f64 * per_token);
        }
        output.take(heard.samples) && !term::interrupted()
    });
    term::end_generation();
    if shows {
        eprint!("\r\x1b[K");
    }
    let spoken = spoken.map_err(|error| error.to_string())?;
    if let Some(path) = args.get("score") {
        let score = spoken.score.as_deref().ok_or(
            "there is no score to write: YuE2 writes one, unless the text has it or --voice is off",
        )?;
        std::fs::write(path, score).map_err(|error| format!("{path}: {error}"))?;
    }

    let path = output.path;
    output.finish(&spoken.samples, (spoken.rate, spoken.channels))?;
    if !quiet {
        eprintln!("{}", report(&spoken, path));
    }
    if path == "-" && std::io::stdout().is_terminal() {
        eprintln!("smallm: that was sound, written to the terminal");
    }
    Ok(())
}

/// Writes `bytes` to standard output now.
fn write_out(bytes: &[u8]) -> std::io::Result<()> {
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(bytes)?;
    stdout.flush()
}

/// The vocoder of `--vocoder`, or the one beside the model at `model`.
pub fn open_vocoder(args: &Args, model: &Path) -> Result<Vocoder, String> {
    let path = match args.get("vocoder") {
        Some(name) => models::resolve(name)?,
        None => beside(model).ok_or(
            "no vocoder: give one with --vocoder. OuteTTS speaks through WavTokenizer, such as \
             WavTokenizer-Large-75-F16.gguf from ggml-org/WavTokenizer",
        )?,
    };
    let threads = args
        .count("threads-batch")?
        .or(args.count("threads")?)
        .unwrap_or(0);
    let shown = path.display();
    let file = Gguf::open(&path).map_err(|error| format!("{shown}: {error}"))?;
    if !Vocoder::is_in(&file) {
        return Err(format!("{shown} is not a vocoder"));
    }
    Vocoder::from_gguf(file, threads).map_err(|error| format!("{shown}: {error}"))
}

/// A vocoder in the folder of the model at `model`, if there is one: a GGUF
/// file with "wavtokenizer" in its name.
fn beside(model: &Path) -> Option<PathBuf> {
    let folder = model.parent().filter(|dir| !dir.as_os_str().is_empty());
    let entries = std::fs::read_dir(folder.unwrap_or(Path::new("."))).ok()?;
    let mut found: Vec<PathBuf> = entries
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| {
            let name = path
                .file_name()
                .map(|name| name.to_string_lossy().to_lowercase());
            name.is_some_and(|name| name.contains("wavtokenizer") && name.ends_with(".gguf"))
        })
        .collect();
    found.sort();
    found.into_iter().find(|path| {
        let file = Gguf::open(path);
        file.is_ok_and(|file| Vocoder::is_in(&file))
    })
}

/// The speaker of `--speaker`, if one is given.
pub fn speaker(args: &Args) -> Result<Option<Speaker>, String> {
    let Some(path) = args.get("speaker") else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
    let speaker = Speaker::from_json(&text).map_err(|error| format!("{path}: {error}"))?;
    Ok(Some(speaker))
}

/// How to write the speech: the options, over `defaults`.
fn options(args: &Args, defaults: Options) -> Result<Options, String> {
    let mut options = defaults;
    let sampler = &mut options.sampler;
    sampler.temperature = args.number("temp")?.unwrap_or(sampler.temperature);
    sampler.top_k = args.number("top-k")?.unwrap_or(sampler.top_k);
    let clock = SystemTime::now().duration_since(UNIX_EPOCH);
    let clock = clock.map_or(0, |time| time.as_nanos() as u64);
    sampler.seed = args.count("seed")?.unwrap_or(clock);
    options.max_tokens = args.count("max-tokens")?.unwrap_or(options.max_tokens);
    options.guide = args.has("guide");
    options.stream = args.has("stream");
    options.steps = args.number("steps")?.unwrap_or(options.steps);
    options.guidance = args.number("guidance")?.unwrap_or(options.guidance);
    Ok(options)
}

/// One line on how the speech went.
fn report(spoken: &Spoken, output: &str) -> String {
    let written = &spoken.written;
    let speed = |tokens: usize, seconds: f64| tokens as f64 / seconds.max(1e-9);
    let read = written.prompt_tokens - written.reused_tokens;
    let total = written.prompt_time + written.generate_time + spoken.wave_time;
    let what = if spoken.channels == 2 {
        "song"
    } else {
        "speech"
    };
    let mut line = format!(
        "{:.2} s of {what} in {:.2} s | prompt {read} tokens at {:.0} tok/s | {} tokens at {:.1} \
         tok/s | wave {:.0} ms",
        spoken.seconds(),
        total.as_secs_f64(),
        speed(read, written.prompt_time.as_secs_f64()),
        written.generated_tokens,
        speed(
            written.generated_tokens,
            written.generate_time.as_secs_f64()
        ),
        spoken.wave_time.as_secs_f64() * 1e3,
    );
    let stopped = match written.finish {
        Finish::Length => Some("token limit"),
        Finish::Context => Some("context full"),
        Finish::Canceled => Some("interrupted"),
        _ => None,
    };
    if let Some(reason) = stopped {
        line.push_str(&format!(" | stopped: {reason}"));
    }
    if output != "-" {
        line.push_str(&format!(" | {output}"));
    }
    line
}
