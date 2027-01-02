//! `smallm embed` and `smallm rerank`: run an embedding or reranking model.
//!
//! An embedding model turns a text into a vector, and texts of similar
//! meaning get vectors that point the same way. A reranker scores how well
//! each document answers a query. Both only read, so these commands have no
//! chat and no generation.

use std::io::BufRead;
use std::sync::Arc;

use smallm::gguf::Gguf;
use smallm::gpu::DeviceChoice;
use smallm::model::{Embedder, Pooling, Vocoder, normalize};
use smallm::{Model, SessionConfig};

use super::{LORA, device_option, load_model, share_memory_beside};
use crate::args::{self, Args, Spec, switch, value};
use crate::models;

const SPECS: [Spec; 5] = [
    value(
        "threads",
        Some('t'),
        "Threads to compute with (default: every physical core)",
    ),
    value(
        "device",
        None,
        "Where to run: cpu, auto, or a GPU by its number in 'smallm devices'. auto takes a \
         graphics card if the model runs on one and there is much to read (default: auto)",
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

/// The work from which on a graphics card saves time, in products of a weight and a number. A
/// program with a card has its first result about half a second later than one without. The
/// processor of a desktop computer does up to twice this much meanwhile.
const CARD_FROM: u64 = 1 << 37;

/// Loads the model that is named, and says how its output becomes one vector.
fn load(args: &Args, usage: &str) -> Result<(Arc<Model>, Pooling), String> {
    let name = args
        .positional(0)
        .ok_or(format!("which model? Usage: {usage}"))?;
    let loaded = load_model(name, args)?;
    let Some(pooling) = pooling(args, &loaded.model)? else {
        return Err(format!(
            "{name} generates text: use 'smallm run'. To make embeddings with it, choose a --pooling"
        ));
    };
    Ok((Arc::clone(&loaded.model), pooling))
}

/// Makes the embedder of a model that is to read `bytes` bytes of text.
fn embedder(
    args: &Args,
    (model, pooling): (Arc<Model>, Pooling),
    bytes: usize,
) -> Result<Embedder, String> {
    let threads = args.count("threads")?.unwrap_or(0);
    // A token has about four bytes. It meets every weight once, except for those of
    // the other tokens, which are most of the weights of some small models.
    let table = model.config().n_vocab as u64 * model.config().n_embd as u64;
    let met = model.n_params().saturating_sub(table);
    let work = (bytes as u64 / 4).saturating_mul(met);
    let device = match device_option(args)? {
        DeviceChoice::Auto if work < CARD_FROM => DeviceChoice::Cpu,
        device => device,
    };
    share_memory_beside(&device);
    let config = SessionConfig {
        threads,
        batch_threads: threads,
        device,
        ..Default::default()
    };
    Embedder::with_config(model, &config, pooling).map_err(|error| error.to_string())
}

pub fn embed(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &SPECS)?;
    let (model, pooling) = match load(&args, "smallm embed <model> [text...]") {
        Ok(loaded) => loaded,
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
    if pooling == Pooling::Rank {
        return Err("this is a reranking model: use 'smallm rerank'".into());
    }
    if model.is_speech() && !args.has("ids") {
        return Err(
            "this is the encoder of a speech model, which reads phonemes: \
                    give their token ids with --ids"
                .into(),
        );
    }
    let texts = texts(&args)?;
    let bytes = texts.iter().map(String::len).sum();
    let mut embedder = embedder(&args, (model, pooling), bytes)?;
    for texts in texts.chunks(1024) {
        let tokens = texts.iter().map(|text| match args.has("ids") {
            true => ids(text),
            false => Ok(embedder.tokens(text)),
        });
        let tokens: Vec<Vec<u32>> = tokens.collect::<Result<_, _>>()?;
        let mut rest = &tokens[..];
        while !rest.is_empty() {
            // What is read together is printed as soon as it is there.
            let (now, later) = rest.split_at(embedder.at_once(rest));
            let vectors = embedder.embed_all(now);
            let vectors = vectors.map_err(|error| error.to_string())?;
            for (tokens, mut vector) in now.iter().zip(vectors) {
                if pooling == Pooling::Each {
                    println!("{}", rows(&vector, vector.len() / tokens.len()));
                    continue;
                }
                normalize(&mut vector);
                println!("{}", array(&vector));
            }
            rest = later;
        }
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
    let threads = args.count("threads")?.unwrap_or(0);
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
    let (model, pooling) = load(&args, usage)?;
    if pooling != Pooling::Rank {
        return Err("this model makes embeddings, not scores: use 'smallm embed'".into());
    }
    let query = args
        .positional(1)
        .ok_or(format!("what query? Usage: {usage}"))?;
    let documents = args.rest(2);
    if documents.is_empty() {
        return Err(format!("which documents? Usage: {usage}"));
    }
    // The model reads the query again with each of them.
    let bytes = documents.iter().map(|text| query.len() + text.len()).sum();
    let mut embedder = embedder(&args, (model, pooling), bytes)?;
    let pairs = documents.iter().map(|text| embedder.pair(query, text));
    let pairs: Vec<Vec<u32>> = pairs.collect();
    let scores = embedder.embed_all(&pairs);
    let scores = scores.map_err(|error| error.to_string())?;
    let first = scores.iter().map(|of| of.first().copied().unwrap_or(0.0));
    let mut scored: Vec<_> = first.zip(documents).collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (score, document) in scored {
        println!("{score:>9.4}  {document}");
    }
    Ok(())
}
