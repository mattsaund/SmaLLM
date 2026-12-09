//! `smallm serve`: an OpenAI-compatible API for one model, or several.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use smallm::Session;
use smallm::decide::Decider;
use smallm::gguf::Part;
use smallm::media::{Kind, Projector};
use smallm::model::{Embedder, Pooling};
use smallm::speech::Speech;

use super::embed::{POOLING, pooling};
use super::encoders;
use super::sound::{MMPROJ, hearing_config};
use super::speak::{SPEAKER, VOCODER, open_vocoder, speaker};
use super::{
    CONTEXT_SPECS, DRAFT_SPECS, SAMPLER_SPECS, SESSION_SPECS, TEMPLATE_SPECS, chat_template,
    describe, load_model, overflow_options, sampler_config, session_config,
};
use crate::args::{self, Args, Spec, value};
use crate::models;
use crate::server::api::Server;
use crate::server::audio::Speaking;
use crate::server::hub::Hub;
use crate::server::pool::Pool;

/// Requests answered at once when the command line does not say.
const PARALLEL: usize = 4;

/// Models that stay loaded when the command line does not say.
const MODELS: usize = 2;

const SPECS: [Spec; 10] = [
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
        "models-max",
        None,
        "Models that stay loaded at once, when several are served (default: 2)",
    ),
    value(
        "slot-save-path",
        None,
        "Folder that clients may save the context to and load it from (default: none)",
    ),
    POOLING,
    VOCODER,
    SPEAKER,
    MMPROJ,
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
        "Usage: smallm serve [model...] [options]\n\n\
         Serves the model over HTTP, in the API that OpenAI clients speak:\n\
         /v1/chat/completions, /v1/completions and /v1/models. With several\n\
         models, or with none for all that are downloaded, a request's\n\
         'model' says which. They are loaded when one is wanted.\n\
         Also /tokenize and /detokenize. An embedding model is served at\n\
         /v1/embeddings, and so is any model with --pooling. A reranking\n\
         model is served at /v1/rerank, and a decision model at\n\
         /v1/systemone. A speech model, OuteTTS, speaks at /v1/audio/speech\n\
         with its vocoder. A model served with its encoders, an mmproj file\n\
         found next to it or named with --mmproj, sees the images of chats\n\
         and hears sounds at /v1/audio/transcriptions and in chats. The\n\
         sampling options set the defaults for requests that do not give\n\
         their own.\n\n\
         Options:\n{}",
        args::describe(&specs())
    )
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &specs())?;
    let host = args.get("host").unwrap_or("127.0.0.1");
    let port: u16 = args.number("port")?.unwrap_or(8080);
    let api_key = args.get("api-key").map(str::to_string);
    let most = args.number("models-max")?.unwrap_or(MODELS).max(1);

    // Clients name the model in requests. The file name is what people know
    // it by.
    let mut names: Vec<String> = Vec::new();
    while let Some(name) = args.positional(names.len()) {
        names.push(name.to_string());
    }
    let given = !names.is_empty();
    if !given {
        let dir = models::models_dir();
        names.extend(models::list(&dir).into_iter().map(|model| model.name));
    }
    let mut list = Vec::new();
    for name in names {
        let path = models::resolve(&name)?;
        let file = path.file_name().unwrap_or_default().to_string_lossy();
        let id = match Part::parse(&file) {
            Some(part) => part.name.to_string(),
            None => file.trim_end_matches(".gguf").to_string(),
        };
        list.push((path.to_string_lossy().into_owned(), id));
    }
    if list.is_empty() {
        return Err("no models are downloaded. Usage: smallm serve <model>".to_string());
    }
    for option in ["lora", "control-vector", "model-draft", "mmproj"] {
        if list.len() > 1 && args.given(option) {
            return Err(format!(
                "--{option} is for one model, and there are several"
            ));
        }
    }

    let listener = TcpListener::bind((host, port))
        .map_err(|error| format!("cannot listen on {host}:{port}: {error}"))?;
    let address = listener
        .local_addr()
        .map_or_else(|_| format!("{host}:{port}"), |address| address.to_string());
    let (first, count) = (list[0].1.clone(), list.len());
    let reachable_by_others = !matches!(host, "127.0.0.1" | "localhost" | "::1");
    if reachable_by_others && api_key.is_none() {
        eprintln!("smallm: warning: other machines can reach this server and no --api-key is set");
    }
    let open = Box::new(move |name: &str| open(name, &args));
    let hub = Hub::new(list, open, most, api_key);
    // A model that was asked for is loaded now, so that a fault in it shows.
    if given {
        hub.model(Some(&first))?;
    }
    if count > 1 {
        eprintln!("{count} models, loaded when a request wants them, {most} at a time");
    }
    eprintln!("listening on http://{address}");

    Arc::new(hub).run(listener);
    Ok(())
}

/// Loads a model to serve.
fn open(name: &str, args: &Args) -> Result<Server, String> {
    let loaded = load_model(name, args)?;
    let model = &loaded.model;
    super::refuse_speech(model)?;
    eprintln!("{}", describe(model));

    // A decision model answers questions without generating anything.
    if model.is_decision() {
        let decider = Decider::new(model.clone(), session_config(args)?)
            .map_err(|error| error.to_string())?;
        eprintln!(
            "a decision model, served at /v1/systemone, context {}",
            decider.session().n_ctx()
        );
        return Ok(Server::for_decider(decider));
    }
    // An embedding model serves embeddings or scores. Others generate.
    if let Some(pooling) = pooling(args, model)? {
        if pooling == Pooling::Each {
            return Err("the server makes one vector of a text: choose a --pooling".into());
        }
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
        return Ok(Server::for_embedder(embedder));
    }
    if model.is_diffusion() {
        return Err(
            "a diffusion model fills in a whole answer at once, which the server does not do. \
             Use smallm run."
                .into(),
        );
    }
    let template = chat_template(args, model)?;
    // The model's encoders of images and sounds: those of --mmproj, or one
    // found next to it. They run on the CPU. With --mmproj the model runs
    // there too unless --device names a GPU. Encoders that were only found
    // leave the device to the usual choice, and go unused on a GPU.
    let encoders = match args.get("mmproj") {
        Some(path) => Some(PathBuf::from(path)),
        None => {
            let path = models::resolve(name)?;
            let found = |kind| encoders::find(&path, model, kind);
            found(Kind::Image).or_else(|| found(Kind::Sound))
        }
    };
    let config = match args.given("mmproj") {
        true => hearing_config(args)?,
        false => session_config(args)?,
    };
    let mut session = Session::new(model.clone(), config).map_err(|error| error.to_string())?;
    super::add_drafter(&mut session, args)?;
    eprintln!(
        "{}, context {}, chat format {}",
        super::engine(&session),
        session.n_ctx(),
        template.as_ref().map_or("none", |format| format.name())
    );
    let parallel: Option<usize> = args.number("parallel")?;
    let count = parallel.unwrap_or(PARALLEL);
    if !(1..=64).contains(&count) {
        return Err("--parallel must be 1 to 64".into());
    }
    let refused = encoders::refused(&session);
    let pool = Pool::new(session, count, parallel.is_some());
    let mut server = Server::new(model.clone(), pool, template);
    server.speaking = speaking(name, args, model)?;
    if let Some(path) = encoders {
        server.encoders = open_encoders(&path, args, model, refused)?;
    }
    (server.overflow, server.keep) = overflow_options(args)?;
    server.sampler = sampler_config(args, model)?;
    server.seed = args.number("seed")?;
    server.guess = super::guess_option(args)?;
    server.reasoning_budget = super::reasoning_budget(args)?;
    server.slot_folder = args.get("slot-save-path").map(PathBuf::from);
    Ok(server)
}

/// The encoders at `path` that the model sees and hears through, unless
/// the model runs where their rows cannot be read (`refused`). Encoders
/// that were found rather than named, and do not open, are left out.
fn open_encoders(
    path: &Path,
    args: &Args,
    model: &smallm::Model,
    refused: Option<String>,
) -> Result<Option<Projector>, String> {
    if let Some(reason) = refused {
        eprintln!("smallm: {} is not used: {reason}", path.display());
        return Ok(None);
    }
    let projector = match encoders::open(path, model, encoders::threads(args)?) {
        Ok(projector) => projector,
        Err(error) if !args.given("mmproj") => {
            eprintln!("smallm: the encoders next to the model are not used: {error}");
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    if projector.reads(Kind::Image) {
        eprintln!("sees the images of chats, through {}", path.display());
    }
    if projector.reads(Kind::Sound) {
        eprintln!("hears sounds at /v1/audio/transcriptions and in chats");
    }
    Ok(Some(projector))
}

/// What a speech model speaks with: its vocoder, from `--vocoder` or found
/// beside it. A speech model without one is served as one that writes text.
fn speaking(
    name: &str,
    args: &Args,
    model: &Arc<smallm::Model>,
) -> Result<Option<Speaking>, String> {
    if !Speech::is_in(model) {
        return Ok(None);
    }
    let vocoder = match open_vocoder(args, &models::resolve(name)?) {
        Ok(vocoder) => vocoder,
        Err(error) if !args.given("vocoder") => {
            eprintln!("smallm: a speech model, without a vocoder: {error}");
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    let speech = Speech::new(Arc::clone(model), &vocoder, speaker(args)?)
        .map_err(|error| error.to_string())?;
    eprintln!("a speech model, speaking at /v1/audio/speech");
    Ok(Some(Speaking {
        speech,
        vocoder: Mutex::new(vocoder),
    }))
}
