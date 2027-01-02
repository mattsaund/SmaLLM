//! `smallm perplexity`: how good a model is.
//!
//! It measures how well a model predicts a text, how far its predictions are
//! from those of another format of the same model, and how many questions it
//! answers right. The measures are in the library's `evaluate`, and are those
//! of llama.cpp's tool, so the numbers can be compared.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

use smallm::evaluate::questions::{Kind, Tally};
use smallm::evaluate::saved::{Distance, Reader, Writer};
use smallm::evaluate::{Surprise, score_chunk};
use smallm::{Session, SessionConfig};

use super::{Loaded, SESSION_SPECS, describe, load_to_run, session_config};
use crate::args::{self, Args, Spec, switch, value};

const SPECS: [Spec; 9] = [
    value("file", Some('f'), "The text, or '-' for standard input"),
    value("prompt", Some('p'), "The text itself"),
    value(
        "chunks",
        None,
        "Stop after this many chunks (default: all of the text)",
    ),
    value(
        "save-logits",
        None,
        "Keep the model's probabilities in this file, to measure other formats of it by",
    ),
    value(
        "kl-divergence",
        None,
        "Measure how far the model is from the probabilities in this file, on the text they are of",
    ),
    switch(
        "hellaswag",
        None,
        "Ask HellaSwag's questions, a text with six lines for each",
    ),
    switch("winogrande", None, "Ask WinoGrande's questions, a CSV file"),
    switch(
        "multiple-choice",
        None,
        "Ask questions from llama.cpp's binary files, or from lines of JSON",
    ),
    value(
        "tasks",
        None,
        "How many questions to ask (default: 400 of HellaSwag's, or all)",
    ),
];

/// Tokens in a chunk, unless `--ctx` says otherwise.
pub(super) const DEFAULT_CHUNK: usize = 512;

/// Questions of HellaSwag, which has 10,042, unless `--tasks` says otherwise.
const DEFAULT_STORIES: usize = 400;

const USAGE: &str = "smallm perplexity <model> -f <file>";

fn specs() -> Vec<Spec> {
    SPECS.into_iter().chain(SESSION_SPECS).collect()
}

pub fn help() -> String {
    format!(
        "Usage: {USAGE} [options]\n\n\
         Measures how well a model predicts a text: the perplexity, lower is\n\
         better. The text is read in chunks of --ctx tokens (default: {DEFAULT_CHUNK}), and\n\
         the second half of each is scored, as llama.cpp's llama-perplexity does.\n\n\
         With --hellaswag, --winogrande or --multiple-choice the file has questions\n\
         with several answers, and it says how many the model gets right.\n\n\
         --save-logits and --kl-divergence tell what quantizing costs: run the first\n\
         on the unquantized model, and the second on the others.\n\n\
         Options:\n{}",
        args::describe(&specs())
    )
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &specs())?;
    let name = args
        .positional(0)
        .ok_or(format!("which model? Usage: {USAGE}"))?;
    let kinds = [
        ("hellaswag", Kind::HellaSwag),
        ("winogrande", Kind::WinoGrande),
        ("multiple-choice", Kind::MultipleChoice),
    ];
    let kinds: Vec<_> = kinds.iter().filter(|(name, _)| args.has(name)).collect();
    let modes = kinds.len() + usize::from(args.given("kl-divergence"));
    if modes > 1 || (modes == 1 && args.given("save-logits")) {
        return Err("one measure at a time".to_string());
    }
    if let Some(path) = args.get("kl-divergence") {
        return compare(name, path, &args);
    }
    let text = text_of(&args)?.ok_or(format!("which text? Usage: {USAGE}"))?;
    if let [&(title, kind)] = kinds[..] {
        return ask(name, (title, kind), &text, &args);
    }
    let text = String::from_utf8(text).map_err(|_| "the text is not UTF-8".to_string())?;
    predict(name, &text, &args)
}

/// The text that the options name: that of a file, of standard input, or itself.
pub(super) fn text_of(args: &Args) -> Result<Option<Vec<u8>>, String> {
    Ok(Some(match (args.get("file"), args.get("prompt")) {
        (Some("-"), None) => {
            let mut text = Vec::new();
            let read = std::io::stdin().read_to_end(&mut text);
            read.map_err(|error| format!("cannot read standard input: {error}"))?;
            text
        }
        (Some(path), None) => std::fs::read(path).map_err(|error| format!("{path}: {error}"))?,
        (None, Some(text)) => text.as_bytes().to_vec(),
        (None, None) => return Ok(None),
        (Some(_), Some(_)) => return Err("either --file or --prompt, not both".to_string()),
    }))
}

/// A session of the model with chunks of `--ctx` tokens.
pub(super) fn session_of(
    loaded: &Loaded,
    mut config: SessionConfig,
    n_ctx: usize,
) -> Result<Session, String> {
    config.n_ctx = n_ctx;
    Session::new(loaded.model.clone(), config).map_err(|error| error.to_string())
}

/// Scores the tokens of `chunks`, and says how far it is.
fn score(
    session: &mut Session,
    tokens: &[u32],
    chunk: usize,
    mut each: impl FnMut(&[f32], u32) -> Result<String, String>,
) -> Result<(), String> {
    let start = Instant::now();
    let chunks = tokens.len() / chunk;
    for (index, part) in tokens.chunks_exact(chunk).enumerate() {
        let mut so_far = Ok(String::new());
        score_chunk(session, part, |logits, token| {
            if so_far.is_ok() {
                so_far = each(logits, token);
            }
        })
        .map_err(|error| error.to_string())?;
        progress(&format!("[{}/{chunks}] {}", index + 1, so_far?));
    }
    done(tokens.len(), start);
    Ok(())
}

/// Shows `text` in place of what it showed before.
pub(super) fn progress(text: &str) {
    eprint!("\r{text:<40}");
    let _ = std::io::stderr().flush();
}

/// Ends the line of [`progress`] with the speed.
pub(super) fn done(tokens: usize, start: Instant) {
    let speed = tokens as f64 / start.elapsed().as_secs_f64();
    eprintln!("\r{:<40}\r{speed:.1} tokens per second", "");
}

/// The perplexity of a text. Keeps the probabilities if asked to.
fn predict(name: &str, text: &str, args: &Args) -> Result<(), String> {
    let config = session_config(args)?;
    let chunk = match args.number("ctx")? {
        Some(n_ctx) if args.given("ctx") && n_ctx > 0 => n_ctx,
        _ => DEFAULT_CHUNK,
    };
    if chunk < 4 {
        return Err("--ctx is at least 4 here".into());
    }
    let loaded = load_to_run(name, args)?;
    let mut session = session_of(&loaded, config, chunk)?;
    let model = &loaded.model;
    let tokens = model.tokenizer().encode(text, true, false);
    if tokens.len() < 2 * chunk {
        return Err(format!(
            "the text is {} tokens and needs {}, two chunks of {chunk}. Give a longer one or a \
             smaller --ctx",
            tokens.len(),
            2 * chunk
        ));
    }
    let limit = args.number("chunks")?.unwrap_or(usize::MAX);
    let chunks = (tokens.len() / chunk).min(limit.max(1));
    eprintln!("{}", describe(model));
    eprintln!("{} tokens, {chunks} chunks of {chunk}", tokens.len());
    let tokens = &tokens[..chunks * chunk];

    let mut kept = match args.get("save-logits") {
        Some(path) => {
            let failed = |error| format!("{path}: {error}");
            let file = BufWriter::with_capacity(1 << 20, File::create(path).map_err(failed)?);
            let writer = Writer::new(file, tokens, chunk, session.logits().len());
            Some((path, writer.map_err(failed)?))
        }
        None => None,
    };
    let mut surprise = Surprise::default();
    score(&mut session, tokens, chunk, |logits, token| {
        surprise.add(logits, token);
        if let Some((path, writer)) = &mut kept {
            writer
                .add(logits)
                .map_err(|error| format!("{path}: {error}"))?;
        }
        Ok(format!("{:.4}", surprise.perplexity()))
    })?;
    if let Some((path, writer)) = kept {
        writer
            .finish()
            .map_err(|error| format!("{path}: {error}"))?;
    }
    println!(
        "perplexity {:.4} +/- {:.5} over {} tokens",
        surprise.perplexity(),
        surprise.error(),
        surprise.count()
    );
    Ok(())
}

/// How far the model is from saved probabilities.
fn compare(name: &str, path: &str, args: &Args) -> Result<(), String> {
    let failed = |error: &dyn std::fmt::Display| format!("{path}: {error}");
    let file = File::open(path).map_err(|error| failed(&error))?;
    let file = BufReader::with_capacity(1 << 20, file);
    let mut saved = Reader::new(file).map_err(|error| failed(&error))?;
    let chunk = saved.chunk();
    let loaded = load_to_run(name, args)?;
    let mut session = session_of(&loaded, session_config(args)?, chunk)?;
    let vocabulary = session.logits().len();
    if saved.vocabulary() != vocabulary {
        return Err(format!(
            "{path}: it is of a model with {} tokens, and this one has {vocabulary}",
            saved.vocabulary()
        ));
    }
    let limit = args.number("chunks")?.unwrap_or(usize::MAX);
    let chunks = (saved.tokens().len() / chunk).min(limit.max(1));
    eprintln!("{}", describe(&loaded.model));
    eprintln!("{chunks} chunks of {chunk} tokens");
    let tokens = saved.tokens()[..chunks * chunk].to_vec();

    let mut distance = Distance::default();
    let mut before = Vec::new();
    score(&mut session, &tokens, chunk, |logits, token| {
        saved.next(&mut before).map_err(|error| failed(&error))?;
        distance.add(logits, &before, token);
        Ok(format!("{:.5}", distance.divergence().0))
    })?;
    print!("{}", report(&distance));
    Ok(())
}

/// The distance between two formats of a model in words.
fn report(distance: &Distance) -> String {
    let percent = |(share, error): (f64, f64)| (100.0 * share, 100.0 * error);
    let mut text = String::new();
    let mut line = |name: &str, (value, error): (f64, f64), more: String| {
        text.push_str(&format!("{name:<26} {value:>10.5} +/- {error:.5}{more}\n"));
    };
    let of = |surprise: &Surprise| (surprise.perplexity(), surprise.error());
    line("perplexity", of(distance.own()), String::new());
    line(
        "perplexity of the file",
        of(distance.saved()),
        String::new(),
    );
    line("ln of their ratio", distance.ratio(), String::new());
    let [half, most, nearly, all] = distance.divergences(&[0.5, 0.9, 0.99, 1.0])[..] else {
        return text;
    };
    let more = format!(", median {half:.5}, 90% {most:.5}, 99% {nearly:.5}, largest {all:.5}");
    line("KL divergence", distance.divergence(), more);
    let ends = distance.gains(&[0.0, 1.0]);
    let more = format!(
        " %, from {:+.3} to {:+.3}",
        100.0 * ends[0],
        100.0 * ends[1]
    );
    line("change of probabilities", percent(distance.moved()), more);
    line(
        "same likeliest token",
        percent(distance.agreed()),
        " %".to_string(),
    );
    text
}

/// How many questions the model answers right.
fn ask(name: &str, (title, kind): (&str, Kind), file: &[u8], args: &Args) -> Result<(), String> {
    let questions = kind.read(file).map_err(|error| error.to_string())?;
    let all = match kind {
        Kind::HellaSwag => DEFAULT_STORIES,
        _ => usize::MAX,
    };
    let questions = kind.pick(questions, args.number("tasks")?.unwrap_or(all).max(1));
    let loaded = load_to_run(name, args)?;
    let tokenizer = loaded.model.tokenizer();
    let texts: Vec<_> = questions.iter().map(|one| one.tokens(tokenizer)).collect();
    let longest = texts.iter().map(|texts| texts.longest()).max().unwrap_or(0);
    let mut session = session_of(&loaded, session_config(args)?, longest)?;
    eprintln!("{}", describe(&loaded.model));
    eprintln!("{} questions", questions.len());

    let mut tally = Tally::default();
    let start = Instant::now();
    let mut read = 0;
    for (question, texts) in questions.iter().zip(&texts) {
        let likelihoods = texts.likelihoods(&mut session);
        tally.add(question, &likelihoods.map_err(|error| error.to_string())?);
        read += texts.count();
        let share = 100.0 * tally.share();
        progress(&format!(
            "[{}/{}] {share:.2}%",
            tally.asked,
            questions.len()
        ));
    }
    done(read, start);
    let (low, high) = tally.interval();
    println!(
        "{title} {:.4}% right, between {:.2}% and {:.2}% with 95% certainty, over {} questions \
         ({:.0}% by chance)",
        100.0 * tally.share(),
        100.0 * low,
        100.0 * high,
        tally.asked,
        100.0 * tally.chance()
    );
    Ok(())
}
