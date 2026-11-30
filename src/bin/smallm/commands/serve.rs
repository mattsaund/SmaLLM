//! `smallm serve`: an OpenAI-compatible API for one model.

use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;

use smallm::Session;
use smallm::model::{Embedder, Pooling};

use super::embed::{POOLING, pooling};
use super::{
    CONTEXT_SPECS, DRAFT_SPECS, SAMPLER_SPECS, SESSION_SPECS, TEMPLATE_SPECS, chat_template,
    describe, load_model, overflow_options, sampler_config, session_config,
};
use crate::args::{self, Args, Spec, value};
use crate::server::api::Server;
use crate::server::pool::Pool;

/// Requests answered at once when the command line does not say.
const PARALLEL: usize = 4;

const SPECS: [Spec; 6] = [
    value(
        "host",
        None,
        "Address to listen on (default: 127.0.0.1, this machine only)",
    ),
    value("port", Some('p'), "Port to listen on (default: 8080)"),
    value("api-key", None, "Require this key as a bearer token"),
    value(
        "parallel",
        None,
        "Requests answered at once, each in a context of its own (default: 4, and contexts not in use are shared)",
    ),
    value(
        "slot-save-path",
        None,
        "Folder that clients may save the context to and load it from (default: none)",
    ),
    POOLING,
];

fn specs() -> Vec<Spec> {
    SPECS
        .into_iter()
        .chain(SESSION_SPECS)
        .chain(CONTEXT_SPECS)
        .chain(TEMPLATE_SPECS)
        .chain(SAMPLER_SPECS)
        .chain(DRAFT_SPECS)
        .collect()
}

pub fn help() -> String {
    format!(
        "Usage: smallm serve <model> [options]\n\n\
         Serves the model over HTTP, in the API that OpenAI clients speak:\n\
         /v1/chat/completions, /v1/completions and /v1/models.\n\
         Also /tokenize and /detokenize. An embedding model is served at\n\
         /v1/embeddings, and so is any model with --pooling. A reranking\n\
         model is served at /v1/rerank. The sampling options set the\n\
         defaults for requests that do not give their own.\n\n\
         Options:\n{}",
        args::describe(&specs())
    )
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &specs())?;
    let name = args
        .positional(0)
        .ok_or("which model? Usage: smallm serve <model>")?;
    let host = args.get("host").unwrap_or("127.0.0.1");
    let port: u16 = args.number("port")?.unwrap_or(8080);
    let api_key = args.get("api-key").map(str::to_string);

    let loaded = load_model(name, &args)?;
    let model = &loaded.model;

    // Clients name the model in requests. The file name is what people
    // know it by.
    let model_id = crate::models::resolve(name)
        .ok()
        .and_then(|path| {
            path.file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| name.to_string());

    let listener = TcpListener::bind((host, port))
        .map_err(|error| format!("cannot listen on {host}:{port}: {error}"))?;
    let address = listener
        .local_addr()
        .map_or_else(|_| format!("{host}:{port}"), |address| address.to_string());
    eprintln!("{}", describe(model));

    // An embedding model serves embeddings or scores. Others generate.
    let server = if let Some(pooling) = pooling(&args, model)? {
        let threads = args
            .number("threads-batch")?
            .or(args.number("threads")?)
            .unwrap_or(0);
        let embedder = Embedder::with_pooling(model.clone(), threads, pooling)
            .map_err(|error| error.to_string())?;
        match pooling {
            Pooling::Rank => eprintln!("a reranking model, served at /v1/rerank"),
            _ => eprintln!("an embedding model, served at /v1/embeddings"),
        }
        Server::for_embedder(embedder, model_id, api_key.clone())
    } else {
        let template = chat_template(&args, model)?;
        let mut session = Session::new(model.clone(), session_config(&args)?)
            .map_err(|error| error.to_string())?;
        super::add_drafter(&mut session, &args)?;
        eprintln!(
            "{}, {} kernels, context {}, chat format {}",
            super::thread_counts(&session),
            session.kernels(),
            session.n_ctx(),
            template.as_ref().map_or("none", |format| format.name())
        );
        let parallel: Option<usize> = args.number("parallel")?;
        let count = parallel.unwrap_or(PARALLEL);
        if !(1..=64).contains(&count) {
            return Err("--parallel must be 1 to 64".into());
        }
        let pool = Pool::new(session, count, parallel.is_some());
        let mut server = Server::new(model.clone(), pool, template, model_id, api_key.clone());
        (server.overflow, server.keep) = overflow_options(&args)?;
        server.sampler = sampler_config(&args, model)?;
        server.seed = args.number("seed")?;
        server.guess = super::guess_option(&args)?;
        server.reasoning_budget = super::reasoning_budget(&args)?;
        server.slot_folder = args.get("slot-save-path").map(PathBuf::from);
        server
    };
    let reachable_by_others = !matches!(host, "127.0.0.1" | "localhost" | "::1");
    if reachable_by_others && api_key.is_none() {
        eprintln!("smallm: warning: other machines can reach this server and no --api-key is set");
    }
    eprintln!("listening on http://{address}");

    Arc::new(server).run(listener);
    Ok(())
}
