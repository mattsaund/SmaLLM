//! `smallm embed` and `smallm rerank`: run an embedding or reranking model.
//!
//! An embedding model turns a text into a vector, and texts of similar
//! meaning get vectors that point the same way. A reranker scores how well
//! each document answers a query. Both only read, so these commands have no
//! chat and no generation.

use std::io::BufRead;
use std::sync::Arc;

use smallm::Model;
use smallm::gguf::Gguf;
use smallm::model::{Embedder, Pooling, Vocoder, normalize};

use super::{LORA, load_model};
use crate::args::{self, Args, Spec, switch, value};
use crate::models;

const SPECS: [Spec; 4] = [
    value(
        "threads",
        Some('t'),
        "Threads to compute with (default: every physical core)",
    ),
    POOLING,
    switch(
        "ids",
        None,
        "The texts are ids of tokens, with spaces in between",
    ),
    LORA,
];

/// Shared with `smallm serve`.
pub const POOLING: Spec = value(
    "pooling",
    None,
    "Make one vector of a text's tokens by 'mean', 'cls' or 'last', or keep them with 'none' \
     (default: what the model asks for)",
);

/// How to pool the model's output: as chosen, or as its file asks. `None`
/// for a model that generates text.
pub fn pooling(args: &Args, model: &Model) -> Result<Option<Pooling>, String> {
    match args.get("pooling") {
        None => Ok(model.pooling()),
        Some(name) => match Pooling::from_name(name) {
            Some(pooling) => Ok(Some(pooling)),
            None => Err(format!(
                "unknown pooling '{name}': use mean, cls, last or none"
            )),
        },
    }
}

pub fn embed_help() -> String {
    format!(
        "Usage: smallm embed <model> [text...]\n\n\
         Prints the embedding of each text, one JSON array per line, scaled\n\
         to length one so that a dot product compares two texts. Without\n\
         texts, each line of standard input is one. The encoders of speech\n\
         models, and others with '--pooling none', give an array for every\n\
         token, as it is. So does a vocoder for every code.\n\n\
         Options:\n{}",
        args::describe(&SPECS)
    )
}

pub fn rerank_help() -> String {
    format!(
        "Usage: smallm rerank <model> <query> <document>...\n\n\
         Scores how well each document answers the query, with a reranking\n\
         model, and prints the documents from best to worst, each after its\n\
         score.\n\n\
         Options:\n{}",
        args::describe(&SPECS)
    )
}

/// Loads a model and makes its embedder.
fn embedder(args: &Args, usage: &str) -> Result<Embedder, String> {
    let name = args
        .positional(0)
        .ok_or(format!("which model? Usage: {usage}"))?;
    let loaded = load_model(name, args)?;
    let Some(pooling) = pooling(args, &loaded.model)? else {
        return Err(format!(
            "{name} generates text: use 'smallm run'. To make embeddings with it, choose a --pooling"
        ));
    };
    let threads = args.number("threads")?.unwrap_or(0);
    Embedder::with_pooling(Arc::clone(&loaded.model), threads, pooling)
        .map_err(|error| error.to_string())
}

pub fn embed(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &SPECS)?;
    let mut embedder = match embedder(&args, "smallm embed <model> [text...]") {
        Ok(embedder) => embedder,
        // It is refused as a model, if it is a vocoder.
        Err(error) => {
            let mut vocoder = vocoder(&args)?.ok_or(error)?;
            for codes in texts(&args)? {
                let frames = vocoder.frames(&ids(&codes)?);
                let frames = frames.map_err(|error| error.to_string())?;
                println!("{}", rows(&frames, vocoder.width()));
            }
            return Ok(());
        }
    };
    if embedder.pooling() == Pooling::Rank {
        return Err("this is a reranking model: use 'smallm rerank'".into());
    }
    if embedder.model().is_speech() && !args.has("ids") {
        return Err(
            "this is the encoder of a speech model, which reads phonemes: \
                    give their token ids with --ids"
                .into(),
        );
    }
    for text in texts(&args)? {
        let tokens = match args.has("ids") {
            true => ids(&text)?,
            false => embedder.tokens(&text),
        };
        let mut vector = embedder.embed(&tokens).map_err(|error| error.to_string())?;
        if embedder.pooling() == Pooling::Each {
            println!("{}", rows(&vector, vector.len() / tokens.len()));
            continue;
        }
        normalize(&mut vector);
        println!("{}", array(&vector));
    }
    Ok(())
}

/// The vocoder, if the model is one.
fn vocoder(args: &Args) -> Result<Option<Vocoder>, String> {
    let Some(name) = args.positional(0) else {
        return Ok(None);
    };
    // What is wrong with another file was said by what loads models.
    let file = models::resolve(name).map(Gguf::open);
    let Some(file) = file.ok().and_then(|file| file.ok()).filter(Vocoder::is_in) else {
        return Ok(None);
    };
    let threads = args.number("threads")?.unwrap_or(0);
    let vocoder = Vocoder::from_gguf(file, threads);
    vocoder.map(Some).map_err(|error| error.to_string())
}

/// The texts to read: those given, or the lines of standard input.
fn texts(args: &Args) -> Result<Vec<String>, String> {
    let mut texts: Vec<String> = args.rest(1).to_vec();
    if texts.is_empty() {
        for line in std::io::stdin().lock().lines() {
            texts.push(line.map_err(|error| format!("cannot read standard input: {error}"))?);
        }
    }
    Ok(texts)
}

/// Reads numbers with spaces between them.
fn ids(text: &str) -> Result<Vec<u32>, String> {
    let id = |word: &str| word.parse().map_err(|_| format!("'{word}' is no token id"));
    text.split_whitespace().map(id).collect()
}

/// Numbers as a JSON array.
fn array(numbers: &[f32]) -> String {
    let numbers: Vec<String> = numbers.iter().map(|v| format!("{v:.6}")).collect();
    format!("[{}]", numbers.join(","))
}

/// Rows of `width` numbers as a JSON array of arrays.
fn rows(numbers: &[f32], width: usize) -> String {
    let rows: Vec<String> = numbers.chunks_exact(width).map(array).collect();
    format!("[{}]", rows.join(","))
}

pub fn rerank(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &SPECS)?;
    let usage = "smallm rerank <model> <query> <document>...";
    let mut embedder = embedder(&args, usage)?;
    if embedder.pooling() != Pooling::Rank {
        return Err("this model makes embeddings, not scores: use 'smallm embed'".into());
    }
    let query = args
        .positional(1)
        .ok_or(format!("what query? Usage: {usage}"))?;
    let documents = args.rest(2);
    if documents.is_empty() {
        return Err(format!("which documents? Usage: {usage}"));
    }
    let mut scored = Vec::with_capacity(documents.len());
    for document in documents {
        let tokens = embedder.pair(query, document);
        let scores = embedder.embed(&tokens).map_err(|error| error.to_string())?;
        scored.push((scores.first().copied().unwrap_or(0.0), document));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (score, document) in scored {
        println!("{score:>9.4}  {document}");
    }
    Ok(())
}
