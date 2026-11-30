//! `smallm embed` and `smallm rerank`: run an embedding or reranking model.
//!
//! An embedding model turns a text into a vector, and texts of similar
//! meaning get vectors that point the same way. A reranker scores how well
//! each document answers a query. Both only read, so these commands have no
//! chat and no generation.

use std::io::BufRead;
use std::sync::Arc;

use smallm::Model;
use smallm::model::{Embedder, Pooling, normalize};

use super::load_model;
use crate::args::{self, Args, Spec, value};

const SPECS: [Spec; 2] = [
    value(
        "threads",
        Some('t'),
        "Threads to compute with (default: every physical core)",
    ),
    POOLING,
];

/// Shared with `smallm serve`.
pub const POOLING: Spec = value(
    "pooling",
    None,
    "Make one vector of a text's tokens by 'mean', 'cls' or 'last' (default: what the model asks for)",
);

/// How to pool the model's output: as chosen, or as its file asks. `None`
/// for a model that generates text.
pub fn pooling(args: &Args, model: &Model) -> Result<Option<Pooling>, String> {
    match args.get("pooling") {
        None => Ok(model.pooling()),
        Some("mean") => Ok(Some(Pooling::Mean)),
        Some("cls") => Ok(Some(Pooling::Cls)),
        Some("last") => Ok(Some(Pooling::Last)),
        Some(other) => Err(format!("unknown pooling '{other}': use mean, cls or last")),
    }
}

pub fn embed_help() -> String {
    format!(
        "Usage: smallm embed <model> [text...]\n\n\
         Prints the embedding of each text, one JSON array per line, scaled\n\
         to length one so that a dot product compares two texts. Without\n\
         texts, each line of standard input is one.\n\n\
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
    let mut embedder = embedder(&args, "smallm embed <model> [text...]")?;
    if embedder.pooling() == Pooling::Rank {
        return Err("this is a reranking model: use 'smallm rerank'".into());
    }
    let mut texts: Vec<String> = args.rest(1).to_vec();
    if texts.is_empty() {
        for line in std::io::stdin().lock().lines() {
            texts.push(line.map_err(|error| format!("cannot read standard input: {error}"))?);
        }
    }
    for text in texts {
        let tokens = embedder.tokens(&text);
        let mut vector = embedder.embed(&tokens).map_err(|error| error.to_string())?;
        normalize(&mut vector);
        let numbers: Vec<String> = vector.iter().map(|v| format!("{v:.6}")).collect();
        println!("[{}]", numbers.join(","));
    }
    Ok(())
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
