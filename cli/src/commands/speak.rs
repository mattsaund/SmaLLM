//! `smallm speak`: says a text with a model of OuteTTS, into a WAV file.
//!
//! The model writes codes of sound, and a vocoder, WavTokenizer, makes a
//! wave of them. The vocoder is a file of its own: the one `--vocoder`
//! names, or one beside the model with "wavtokenizer" in its name.

use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use smallm::audio::wav;
use smallm::generate::Finish;
use smallm::gguf::Gguf;
use smallm::model::Vocoder;
use smallm::speech::{Options, Speaker, Speech, Spoken};
use smallm::{Session, SessionConfig};

use super::{SESSION_SPECS, describe, load_model, session_config};
use crate::args::{self, Args, Spec, switch, value};
use crate::{models, term};

const SPECS: [Spec; 9] = [
    value(
        "output",
        Some('o'),
        "The file to write: a WAV file, or raw 16-bit samples if it ends in .pcm or .raw. \
         - writes WAV to standard output (default: speech.wav)",
    ),
    VOCODER,
    SPEAKER,
    value(
        "max-tokens",
        Some('n'),
        "Stop after this many tokens, about 75 for every second of speech (default: 4096)",
    ),
    value("temp", None, "Randomness, 0 for none (default: 1)"),
    value(
        "top-k",
        None,
        "Choose among the k most likely tokens, 0 for all (default: 4)",
    ),
    value("seed", None, "Seed of the random draw (default: random)"),
    switch(
        "guide",
        None,
        "Start each word with its own first token, so that none is left out or made up",
    ),
    switch("quiet", Some('q'), "Print nothing but errors"),
];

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

pub fn help() -> String {
    format!(
        "Usage: smallm speak <model> [text] [options]\n\n\
         Says the text with a speech model, OuteTTS 0.2 or 0.3, and writes the\n\
         sound to a file. Without a text, it reads standard input. The model\n\
         writes codes of sound, and a vocoder, WavTokenizer, makes a wave of\n\
         them. OuteTTS reads English: letters and numbers.\n\n\
         Options:\n{}",
        args::describe(&specs())
    )
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &specs())?;
    let usage = "Usage: smallm speak <model> [text]";
    let name = args.positional(0).ok_or(format!("which model? {usage}"))?;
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
    let loaded = load_model(name, &args)?;
    let model = &loaded.model;
    let mut vocoder = open_vocoder(&args, &models::resolve(name)?)?;
    let speech = Speech::new(Arc::clone(model), &vocoder, speaker(&args)?)
        .map_err(|error| error.to_string())?;
    let config = SessionConfig {
        n_ctx: args.number("ctx")?.unwrap_or(CONTEXT),
        ..session_config(&args)?
    };
    let mut session = Session::new(Arc::clone(model), config).map_err(|e| e.to_string())?;
    let options = options(&args)?;
    let quiet = args.has("quiet");
    if !quiet {
        eprintln!("{}", describe(model));
    }

    term::install_interrupt_handler();
    term::begin_generation();
    let shows = !quiet && term::stderr_is_terminal();
    let per_code = vocoder.samples_per_code() as f64 / vocoder.sample_rate() as f64;
    let mut shown = Instant::now();
    let spoken = speech.speak(&mut session, &mut vocoder, &text, &options, |codes| {
        if shows && shown.elapsed().as_millis() >= 100 {
            shown = Instant::now();
            eprint!("\rspeaking: {:.1} s", codes as f64 * per_code);
        }
        !term::interrupted()
    });
    term::end_generation();
    if shows {
        eprint!("\r\x1b[K");
    }
    let spoken = spoken.map_err(|error| error.to_string())?;

    let output = args.get("output").unwrap_or("speech.wav");
    let raw = [".pcm", ".raw"].iter().any(|end| output.ends_with(end));
    let bytes = match raw {
        true => wav::pcm16(&spoken.samples),
        false => wav::write(&spoken.samples, spoken.rate),
    };
    if output == "-" {
        let mut stdout = std::io::stdout().lock();
        stdout
            .write_all(&bytes)
            .and_then(|()| stdout.flush())
            .map_err(|error| format!("cannot write the sound: {error}"))?;
    } else {
        std::fs::write(output, &bytes).map_err(|error| format!("{output}: {error}"))?;
    }
    if !quiet {
        eprintln!("{}", report(&spoken, output));
    }
    if output == "-" && std::io::stdout().is_terminal() {
        eprintln!("smallm: that was sound, written to the terminal");
    }
    Ok(())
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
        .number("threads-batch")?
        .or(args.number("threads")?)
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

/// How to write the speech, from the options.
fn options(args: &Args) -> Result<Options, String> {
    let mut options = Options::default();
    let sampler = &mut options.sampler;
    sampler.temperature = args.number("temp")?.unwrap_or(sampler.temperature);
    sampler.top_k = args.number("top-k")?.unwrap_or(sampler.top_k);
    let clock = SystemTime::now().duration_since(UNIX_EPOCH);
    let clock = clock.map_or(0, |time| time.as_nanos() as u64);
    sampler.seed = args.number("seed")?.unwrap_or(clock);
    options.max_tokens = args.number("max-tokens")?.unwrap_or(options.max_tokens);
    options.guide = args.has("guide");
    Ok(options)
}

/// One line on how the speech went.
fn report(spoken: &Spoken, output: &str) -> String {
    let written = &spoken.written;
    let speed = |tokens: usize, seconds: f64| tokens as f64 / seconds.max(1e-9);
    let read = written.prompt_tokens - written.reused_tokens;
    let total = written.prompt_time + written.generate_time + spoken.wave_time;
    let mut line = format!(
        "{:.2} s of speech in {:.2} s | prompt {read} tokens at {:.0} tok/s | {} tokens at {:.1} \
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
