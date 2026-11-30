//! `smallm perplexity`: how well a model predicts a text.
//!
//! The perplexity of a text is the number of tokens a model is, on average,
//! choosing among at each place: lower is better, and 1 would be perfect.
//! It tells the loss of one weight format from another on the same model.
//!
//! The text is read in chunks of the context size, each on its own, and the
//! second half of every chunk is scored, so that each scored token has at
//! least half a chunk before it. That is how llama.cpp's tool works, so the
//! numbers can be compared.

use std::io::{Read, Write};
use std::time::Instant;

use smallm::Session;
use smallm::generate::Choice;

use super::{SESSION_SPECS, describe, load_model, session_config};
use crate::args::{self, Args, Spec, value};

const SPECS: [Spec; 3] = [
    value("file", Some('f'), "The text, or '-' for standard input"),
    value("prompt", Some('p'), "The text itself"),
    value(
        "chunks",
        None,
        "Stop after this many chunks (default: all of the text)",
    ),
];

/// Tokens in a chunk, unless `--ctx` says otherwise.
const DEFAULT_CHUNK: usize = 512;

fn specs() -> Vec<Spec> {
    SPECS.into_iter().chain(SESSION_SPECS).collect()
}

pub fn help() -> String {
    format!(
        "Usage: smallm perplexity <model> -f <text file> [options]\n\n\
         Measures how well a model predicts a text: the perplexity, lower is\n\
         better. The text is read in chunks of --ctx tokens (default: {DEFAULT_CHUNK}), and\n\
         the second half of each is scored, as llama.cpp's llama-perplexity does.\n\n\
         Options:\n{}",
        args::describe(&specs())
    )
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &specs())?;
    let usage = "smallm perplexity <model> -f <text file>";
    let name = args
        .positional(0)
        .ok_or(format!("which model? Usage: {usage}"))?;
    let text = match (args.get("file"), args.get("prompt")) {
        (Some("-"), None) => {
            let mut text = String::new();
            let read = std::io::stdin().read_to_string(&mut text);
            read.map_err(|error| format!("cannot read standard input: {error}"))?;
            text
        }
        (Some(path), None) => {
            std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?
        }
        (None, Some(text)) => text.to_string(),
        _ => return Err(format!("which text? Usage: {usage}")),
    };
    let loaded = load_model(name, &args)?;
    let model = &loaded.model;
    let mut config = session_config(&args)?;
    if !args.given("ctx") || config.n_ctx == 0 {
        config.n_ctx = DEFAULT_CHUNK;
    }
    let chunk = config.n_ctx;
    if chunk < 4 {
        return Err("--ctx is at least 4 here".into());
    }
    let mut session = Session::new(model.clone(), config).map_err(|error| error.to_string())?;

    let tokenizer = model.tokenizer();
    let tokens = tokenizer.encode(&text, true, false);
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

    // Every chunk starts as a text would, with the token that begins one.
    let bos = tokenizer.bos().filter(|_| tokenizer.adds_bos());
    let mut scores = Scores::default();
    let start = Instant::now();
    for index in 0..chunks {
        let mut part = tokens[index * chunk..(index + 1) * chunk].to_vec();
        if let Some(bos) = bos {
            part[0] = bos;
        }
        // The first half is only read. The last token of a chunk is there to
        // be predicted.
        let (read, scored) = part[..chunk - 1].split_at(chunk / 2);
        session.clear();
        session.start_prompt();
        session.eval(read).map_err(|error| error.to_string())?;
        session
            .eval_each(scored, |at, logits| {
                let next = part[read.len() + at + 1];
                scores.add(Choice::new(logits, next, 0).log_probability);
            })
            .map_err(|error| error.to_string())?;
        eprint!("\r[{}/{chunks}] {:.4} ", index + 1, scores.perplexity());
        let _ = std::io::stderr().flush();
    }
    let speed = (chunks * chunk) as f64 / start.elapsed().as_secs_f64();
    eprintln!("\r{:<30}\r{speed:.1} tokens per second", "");
    println!(
        "perplexity {:.4} +/- {:.5} over {} tokens",
        scores.perplexity(),
        scores.error(),
        scores.count
    );
    Ok(())
}

/// The surprise at the scored tokens.
#[derive(Default)]
struct Scores {
    count: usize,
    /// The sum of the surprises, and of their squares, for the spread.
    sum: f64,
    squares: f64,
}

impl Scores {
    fn add(&mut self, log_probability: f32) {
        let surprise = -f64::from(log_probability);
        self.count += 1;
        self.sum += surprise;
        self.squares += surprise * surprise;
    }

    fn perplexity(&self) -> f64 {
        (self.sum / self.count as f64).exp()
    }

    /// The standard error of the perplexity, from the spread of the
    /// surprises.
    fn error(&self) -> f64 {
        let n = self.count as f64;
        let mean = self.sum / n;
        let variance = self.squares / n - mean * mean;
        if variance <= 0.0 || self.count < 2 {
            return 0.0;
        }
        (variance / (n - 1.0)).sqrt() * self.perplexity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perplexity_is_the_number_of_equal_choices() {
        let mut scores = Scores::default();
        for _ in 0..10 {
            scores.add(-(8f32.ln()));
        }
        assert!((scores.perplexity() - 8.0).abs() < 1e-4);
        assert!(scores.error() < 1e-3);
        // Half of the tokens certain, half of them one of 64.
        let mut scores = Scores::default();
        for index in 0..100 {
            scores.add(if index % 2 == 0 { 0.0 } else { -(64f32.ln()) });
        }
        assert!((scores.perplexity() - 8.0).abs() < 1e-4);
        assert!((scores.error() - 8.0 * 64f64.ln() / 2.0 / 99f64.sqrt()).abs() < 1e-3);
    }
}
