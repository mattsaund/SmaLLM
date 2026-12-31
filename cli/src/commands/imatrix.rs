//! `smallm imatrix`: which weights of a model matter most.
//!
//! It runs the model over a text and writes an importance matrix, a file that `smallm
//! quantize` packs the weights better with. Its options are those of llama.cpp's
//! `llama-imatrix`, and each program reads the files of the other.

use std::path::{Path, PathBuf};
use std::time::Instant;

use smallm::evaluate::Surprise;
use smallm::quantize::{Measure, Score};

use super::perplexity::{DEFAULT_CHUNK, done, progress, session_of, text_of};
use super::{SESSION_SPECS, describe, load_model, session_config};
use crate::args::{self, Args, Spec, switch, value};
use crate::models;

const USAGE: &str = "smallm imatrix [options] <model> -f <text>";

const SPECS: [Spec; 11] = [
    value("file", Some('f'), "The text, or '-' for standard input"),
    value("prompt", Some('p'), "The text itself"),
    value(
        "output",
        Some('o'),
        "The new file (default: beside the model, with its name and .imatrix)",
    ),
    value(
        "chunks",
        None,
        "Stop after this many chunks (default: all of the text)",
    ),
    value(
        "chunk",
        None,
        "Leave out this many chunks at the start of the text",
    ),
    value(
        "in-file",
        None,
        "An importance matrix that is added to the new one, or several with commas between \
         them. May be given again. Without a text the new file is the sum of these",
    ),
    value(
        "output-frequency",
        None,
        "Write the file after every so many chunks, and not just at the end (default: 10)",
    ),
    switch(
        "process-output",
        None,
        "Measure the matrix that scores the tokens too. It mostly stays large anyway",
    ),
    switch(
        "no-ppl",
        None,
        "Do not compute how well the model predicts the text, which takes a little time",
    ),
    switch(
        "parse-special",
        None,
        "Read names of control tokens in the text, like <|im_start|>, as these tokens",
    ),
    switch("force", None, "Write over a file that is there already"),
];

/// Options that say how a session answers. This one only reads.
const NOT_HERE: [&str; 4] = ["cache-type", "device", "gpu-layers", "mlock"];

fn specs() -> Vec<Spec> {
    let session = SESSION_SPECS.into_iter();
    let session = session.filter(|spec| !NOT_HERE.contains(&spec.long));
    SPECS.into_iter().chain(session).collect()
}

pub fn help() -> String {
    format!(
        "Usage: {USAGE}\n\n\
         Finds out which weights of a model matter most, and writes that to a file, an\n\
         importance matrix. 'smallm quantize --imatrix' spends its bits better with it.\n\
         The model should have 16 bits or more for each weight, and the text should be\n\
         like what the model is for. A few hundred thousand letters are enough.\n\n\
         The text is read in chunks of --ctx tokens (default: {DEFAULT_CHUNK}). If it is broken\n\
         off after 40 of them, --chunk 40 --in-file FILE goes on from there. This runs\n\
         on the CPU.\n\n\
         Options:\n{}",
        args::describe(&specs())
    )
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &specs())?;
    let mut others: Vec<String> = Vec::new();
    for list in args.all("in-file") {
        others.extend(list.split(',').map(str::to_string));
    }
    if !args.given("file") && !args.given("prompt") && !others.is_empty() {
        return add(&others, &args);
    }
    let name = args
        .positional(0)
        .ok_or(format!("which model? Usage: {USAGE}"))?;
    let text = text_of(&args)?.ok_or(format!("which text? Usage: {USAGE}"))?;
    let text = String::from_utf8(text).map_err(|_| "the text is not UTF-8".to_string())?;
    let output = match args.get("output") {
        Some(output) => PathBuf::from(output),
        None => beside(&models::resolve(name)?),
    };
    is_free(&output, &args)?;

    let mut config = session_config(&args)?;
    let chunk = match args.number("ctx")? {
        Some(n_ctx) if args.given("ctx") && n_ctx > 0 => n_ctx,
        _ => DEFAULT_CHUNK,
    };
    if chunk < 4 {
        return Err("--ctx is at least 4 here".into());
    }
    // The sums are made where the CPU multiplies.
    config.device = smallm::gpu::DeviceChoice::Cpu;
    let mut measure = Measure::new(chunk, args.has("process-output"));
    for path in &others {
        let added = measure.add_file(path);
        added.map_err(|error| format!("{path}: {error}"))?;
    }
    if let Some(path) = args.get("file").filter(|path| *path != "-") {
        measure.add_dataset(path);
    }

    let loaded = load_model(name, &args)?;
    let mut session = session_of(&loaded, config, chunk)?;
    let special = args.has("parse-special");
    let tokens = loaded.model.tokenizer().encode(&text, true, special);
    let all = tokens.len() / chunk;
    let from = args.number("chunk")?.unwrap_or(0);
    let limit = args.number("chunks")?.unwrap_or(usize::MAX).max(1);
    let count = all.saturating_sub(from).min(limit);
    if count == 0 {
        return Err(format!(
            "the text has {} tokens, which are {all} chunks of {chunk}, and {from} of them are \
             left out",
            tokens.len()
        ));
    }
    eprintln!("{}", describe(&loaded.model));
    eprintln!("{} tokens, {count} chunks of {chunk}", tokens.len());

    let often = args.number("output-frequency")?.unwrap_or(10).max(1);
    let save = |measure: &Measure| {
        let written = measure.write(&output);
        written.map_err(|error| format!("{}: {error}", output.display()))
    };
    let mut surprise = Surprise::default();
    let start = Instant::now();
    let tokens = &tokens[from * chunk..][..count * chunk];
    for (index, part) in tokens.chunks_exact(chunk).enumerate() {
        let mut add = |logits: &[f32], token| surprise.add(logits, token);
        let score: Option<Score<'_>> = match args.has("no-ppl") {
            true => None,
            false => Some(&mut add),
        };
        let read = measure.read(&mut session, part, score);
        read.map_err(|error| error.to_string())?;
        let how_well = match surprise.count() {
            0 => String::new(),
            _ => format!("{:.4}", surprise.perplexity()),
        };
        progress(&format!("[{}/{count}] {how_well}", index + 1));
        if (index + 1) % often == 0 && index + 1 < count {
            save(&measure)?;
        }
    }
    done(tokens.len(), start);
    if surprise.count() > 0 {
        println!(
            "perplexity {:.4} +/- {:.5} over {} tokens",
            surprise.perplexity(),
            surprise.error(),
            surprise.count()
        );
    }
    save(&measure)?;
    report(&measure, &output);
    Ok(())
}

/// Writes the sum of several importance matrices.
fn add(others: &[String], args: &Args) -> Result<(), String> {
    let output = args
        .get("output")
        .ok_or("where does the sum go? Name a file with -o")?;
    let output = Path::new(output);
    is_free(output, args)?;
    let chunk = args.number("ctx")?.filter(|chunk| *chunk > 0);
    let mut measure = Measure::new(chunk.unwrap_or(DEFAULT_CHUNK), true);
    for path in others {
        let added = measure.add_file(path);
        added.map_err(|error| format!("{path}: {error}"))?;
    }
    let written = measure.write(output);
    written.map_err(|error| format!("{}: {error}", output.display()))?;
    report(&measure, output);
    Ok(())
}

/// Fails when there is a file at `path` that nobody wants to lose. It took a while to
/// make.
fn is_free(path: &Path, args: &Args) -> Result<(), String> {
    // One that is read first is in the new one.
    let is_read = args.all("in-file").iter().any(|list| {
        let same = |other: &str| Path::new(other).canonicalize().ok() == path.canonicalize().ok();
        list.split(',').any(same)
    });
    match path.exists() && !is_read && !args.has("force") {
        true => Err(format!(
            "{} is there already. Name another file with -o, or write over it with --force",
            path.display()
        )),
        false => Ok(()),
    }
}

/// The name of the new file when nobody gave one. It does not end with .gguf, as
/// models do.
fn beside(model: &Path) -> PathBuf {
    let file = model.file_name().unwrap_or_default().to_string_lossy();
    let name = match smallm::gguf::Part::parse(&file) {
        Some(part) => part.name.to_string(),
        None => file.trim_end_matches(".gguf").to_string(),
    };
    model.with_file_name(format!("{name}.imatrix"))
}

/// Says what was written, and what the text has not shown.
fn report(measure: &Measure, path: &Path) {
    println!(
        "{}: {} matrices, {} chunks",
        path.display(),
        measure.len(),
        measure.chunks()
    );
    for unused in measure.unused() {
        println!(
            "{}: no token has chosen {} of {} experts, whose weights count alike now. A longer \
             text may help",
            unused.tensor, unused.experts, unused.of
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_new_file_is_named_after_the_model() {
        // As paths, since Windows has another separator.
        let is_named = |path: &str, name| assert_eq!(beside(Path::new(path)), Path::new(name));
        is_named("a/Model-1B-F16.gguf", "a/Model-1B-F16.imatrix");
        is_named("m-00001-of-00003.gguf", "m.imatrix");
    }

    #[test]
    fn a_sum_needs_a_name() {
        let run = |words: &[&str]| main(words.iter().map(|word| word.to_string()));
        let error = run(&["--in-file", "a,b"]).unwrap_err();
        assert!(error.contains("-o"), "{error}");
        let error = run(&["--in-file", "/nowhere/a", "-o", "/nowhere/b"]).unwrap_err();
        assert!(error.contains("/nowhere/a"), "{error}");
        assert!(run(&["model"]).unwrap_err().contains("which text?"));
        assert!(run(&["-f", "text"]).unwrap_err().contains("which model?"));
    }
}
