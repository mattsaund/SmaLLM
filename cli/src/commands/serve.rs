//! `smallm serve`: an OpenAI-compatible API for one model, or several.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use smallm::decide::Decider;
use smallm::gguf::{Integrity, open_files};
use smallm::media::{Kind, Projector, Scribe};
use smallm::model::{Embedder, Pooling};
use smallm::speech::{Options, Speech, Voice};
use smallm::{Session, SessionConfig};

use super::embed::{POOLING, pooling};
use super::encoders::{self, Place};
use super::sound::{MMPROJ, MMPROJ_DEVICE, NO_MMPROJ_OFFLOAD, media_config, only_writes_down};
use super::speak::{
    LANG, SPEAKER, VOCODER, VOICE, VOICE_TEXT, choose_voice, open_listener, open_vocoder,
    open_voice, speaker,
};
use super::{
    CONTEXT_SPECS, DRAFT_SPECS, SAMPLER_SPECS, SESSION_SPECS, TEMPLATE_SPECS, chat_template,
    context_option, describe, overflow_options, sampler_settings, session_config,
};
use crate::args::{self, Args, Spec, switch, value};
use crate::failure::{AGAIN, Failure};
use crate::names;
use crate::presets::{Preset, Presets};
use crate::server::api::Server;
use crate::server::hub::Hub;
use crate::server::idle::Stay;
use crate::server::pool::Pool;
use crate::server::realtime::Listening;
use crate::server::room;
use crate::server::speech::{Speaking, Talker};
use crate::watch::{Kind as Work, STALL_LIMIT, WATCH, stall_limit};
use crate::weights::{CHECK_WEIGHTS, Weights};
use crate::{models, term};

/// Requests answered at once when the command line does not say.
pub const PARALLEL: usize = 4;

/// How often a model is checked in memory.
const CHECK_EVERY: Duration = Duration::from_secs(60);

/// Models that stay loaded when the command line does not say.
const MODELS: usize = 2;

const SPECS: [Spec; 29] = [
    value(
        "host",
        None,
        "Address to listen on (default: 127.0.0.1, this machine only)",
    ),
    value("port", Some('p'), "Port to listen on (default: 8080)"),
    value(
        "api-key",
        None,
        "Require this key as a bearer token, or one of several with commas between them",
    ),
    value(
        "api-key-file",
        None,
        "Require one of the keys in this file, which has one on each line",
    ),
    switch(
        "manage",
        None,
        "Let every client download, make and delete models, as Ollama does (default: programs on \
         this machine, or those with the key)",
    ),
    value(
        "alias",
        Some('a'),
        "The name that clients know the model by (default: that of its file)",
    ),
    value(
        "max-tokens",
        Some('n'),
        "Stop an answer after this many tokens where the request does not say (default: no limit)",
    ),
    value(
        "parallel",
        None,
        "Requests answered at once, each in a context of its own (default: 4, and contexts not in use are shared)",
    ),
    value(
        "models-dir",
        None,
        "The folder of the models to serve, in which one may have a folder to itself, and which \
         downloads go to (default: that of 'smallm pull')",
    ),
    value(
        "models-max",
        None,
        "Models that stay loaded at once, when several are served. 0 sets no limit (default: 2, \
         or no limit with --models-memory-margin)",
    ),
    value(
        "models-memory-margin",
        None,
        "Megabytes that are to stay free when a model is loaded, in memory or on the graphics \
         card that it is for. Models that nobody uses go until it fits. With 0 they stay \
         (default: 256)",
    ),
    value(
        "models-preset",
        None,
        "File with options for each model, as llama-server takes it: a section [name] for each \
         and [*] for all, with lines like temp = 0.6 (default: none)",
    ),
    switch(
        "no-models-autoload",
        None,
        "Only load a model when a client asks for that alone, with /models/load (default: every \
         request loads its model)",
    ),
    value(
        "unload-after",
        None,
        "Unload a model that nobody has used for this long, in seconds or as in 10m. The next \
         request loads it again (default: never)",
    ),
    value(
        "slot-save-path",
        None,
        "Folder that clients may save the context to and load it from (default: none)",
    ),
    switch(
        "repeatable",
        None,
        "Give the same request the same answer every time, whatever was asked before it. Less of \
         the cache is used again, and the seed is 0 unless one is given",
    ),
    switch(
        "spm-infill",
        None,
        "Have the model read what is after a gap in code before what is ahead of it, \
         as some models prefer",
    ),
    STALL_LIMIT,
    CHECK_WEIGHTS,
    POOLING,
    MMPROJ,
    MMPROJ_DEVICE,
    NO_MMPROJ_OFFLOAD,
    switch(
        "no-mmproj",
        None,
        "Leave an mmproj file that is next to the model alone",
    ),
    VOICE,
    VOICE_TEXT,
    LANG,
    VOCODER,
    SPEAKER,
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
         /v1/chat/completions, /v1/responses and /v1/models. With several\n\
         models, or with none for all that are downloaded, a request's\n\
         'model' says which. They are loaded when one is wanted. A model\n\
         named as hf.co/user/name:quantization is downloaded the first time,\n\
         and programs on this machine may download others with /api/pull.\n\
         Options also have the names that llama-server has for them, and its\n\
         variables count too, such as LLAMA_ARG_CTX_SIZE.\n\
         Also /tokenize and /detokenize. An embedding model is served at\n\
         /v1/embeddings, and so is any model with --pooling. A reranking\n\
         model is served at /v1/rerank, and a decision model at\n\
         /v1/systemone. A model served with its encoders, an mmproj file\n\
         found next to it or named with --mmproj, sees the images of chats\n\
         and hears sounds at /v1/audio/transcriptions and in chats, and a\n\
         decision model with its own decides about both. A model\n\
         whose mmproj file has a synthesizer speaks at /v1/audio/speech and\n\
         /tts, as smallm speak does, and so does OuteTTS with its vocoder.\n\
         Conversations in real time go over a WebSocket at /v1/realtime, and live\n\
         transcripts at /v1/realtime?intent=transcription.\n\
         The sampling options set the defaults for requests that do not give\n\
         their own.\n\n\
         /health tells whether the work gets anywhere, with a count that moves\n\
         several times a second meanwhile. The same goes to systemd, or whatever\n\
         else has the socket in NOTIFY_SOCKET, once a second. The program ends\n\
         with status 1 when it cannot work, and with 75 when it may help to\n\
         start it again.\n\n\
         Options:\n{}",
        args::describe(&specs())
    )
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), Failure> {
    let variables = std::env::vars_os().filter_map(|(name, value)| {
        let both = (name.into_string(), value.into_string());
        Some((both.0.ok()?, both.1.ok()?))
    });
    let args = Args::parse_with(raw, &specs(), names::variables(variables))?;
    WATCH.start(stall_limit(&args)?, || term::leave(AGAIN));
    let host = args.get("host").unwrap_or("127.0.0.1");
    let port: u16 = args.number("port")?.unwrap_or(8080);
    let api_keys = api_keys(&args)?;
    // Whoever says how much memory is to stay free need not say how many models there may be.
    let usual = match args.has("models-memory-margin") {
        true => 0,
        false => MODELS,
    };
    let most = match args.number("models-max")?.unwrap_or(usual) {
        0 => usize::MAX,
        most => most,
    };
    let stay = match args.get("unload-after") {
        None => Stay::ForGood,
        Some(time) => Stay::parse(time).ok_or_else(|| {
            format!("--unload-after is a number of seconds, or a time such as 10m, not '{time}'")
        })?,
    };

    if let Some(dir) = args.get("models-dir") {
        let dir = PathBuf::from(dir);
        if !dir.is_dir() {
            let message = format!("--models-dir: there is no folder {}", dir.display());
            return Err(Failure::never(message));
        }
        models::choose_dir(dir);
    }

    // Clients name the model in requests. The file name is what people know
    // it by.
    let mut names: Vec<String> = Vec::new();
    while let Some(name) = args.positional(names.len()) {
        names.push(name.to_string());
    }
    let given = !names.is_empty();
    let folder = models::models_dir();
    let mut list = Vec::new();
    if !given {
        let here = models::list(&folder).into_iter();
        list.extend(here.map(|model| (model.path.to_string_lossy().into_owned(), model.name)));
    }
    for name in names {
        let path = models::locate(&name)?;
        list.push((path.to_string_lossy().into_owned(), models::name_of(&path)));
    }
    let presets = match args.get("models-preset") {
        Some(path) => Some(Presets::read(Path::new(path), specs())?),
        None => None,
    };
    let named = presets.as_ref().map_or(0, |presets| presets.names().len());
    let mut is_for_one = false;
    for option in [
        "alias",
        "lora",
        "control-vector",
        "model-draft",
        "mmproj",
        "voice",
        "check-weights",
    ] {
        if (list.len(), named) != (1, 0) && args.given(option) {
            let number = match list.len() + named {
                0 => "none",
                1 => "one that the file of presets names",
                _ => "several",
            };
            let message = format!("--{option} is for one model, and there are {number}");
            return Err(Failure::never(message));
        }
        // Then it is for that one, and others may not come.
        is_for_one |= args.given(option);
    }
    if let Some(name) = alias(&args) {
        list[0].1 = name.to_string();
    }

    let listener = TcpListener::bind((host, port))
        .map_err(|error| Failure::of_system(&format!("cannot listen on {host}:{port}"), &error))?;
    let address = listener
        .local_addr()
        .map_or_else(|_| format!("{host}:{port}"), |address| address.to_string());
    let first = list.first().map(|(_, id)| id.clone());
    let reachable_by_others = !matches!(host, "127.0.0.1" | "localhost" | "::1");
    if reachable_by_others && api_keys.is_empty() {
        eprintln!("smallm: warning: other machines can reach this server and no --api-key is set");
    }
    // This comes before anything is read from the model.
    let checking = || WATCH.begin(Work::Loading, "the checksums of the model".to_string());
    let weights = match args.get("check-weights") {
        Some(path) => {
            let _loading = checking();
            Some(Weights::verify(Path::new(path))?)
        }
        None => None,
    };
    let managed_by_all = args.has("manage");
    let loads_by_itself = !args.has("no-models-autoload");
    let args = Arc::new(args);
    let own = Arc::clone(&args);
    let by_name = Box::new(move |name: &str, hub: &Hub| open(name, &own, hub));
    let hub = match given || is_for_one {
        true => Hub::new(list, by_name, most, api_keys),
        false => Hub::of_folder(folder, by_name, most, api_keys, managed_by_all),
    };
    let mut hub = hub.unloading_after(stay).loading(loads_by_itself);
    if let Some(presets) = presets {
        let by_preset =
            move |name: &str, preset: &Preset, hub: &Hub| open(name, &preset.settle(&args), hub);
        hub = hub.with_presets(presets, Box::new(by_preset));
    }
    // A model that was asked for is loaded now, so that a fault in it shows.
    if given || weights.is_some() {
        hub.model(first.as_deref())?;
    }
    if let Some(weights) = weights {
        let _loading = checking();
        keep_whole(weights.watch(open_files())?);
    }
    match hub.count() {
        0 => eprintln!(
            "no models are downloaded yet. 'smallm pull user/name' gets one from Hugging Face, and \
             so does a client with /api/pull"
        ),
        1 => {}
        count => eprintln!("{count} models, loaded when a request wants them, {most} at a time"),
    }
    eprintln!("listening on http://{address}");
    WATCH.ready();

    Arc::new(hub).run(listener);
    Ok(())
}

/// The name of `--alias`. Of several with commas between them it is the first. The
/// others find the model as well, as it is the only one.
fn alias(args: &Args) -> Option<&str> {
    let names = args.get("alias")?.split(',').map(str::trim);
    names.into_iter().find(|name| !name.is_empty())
}

/// The keys that `--api-key` and `--api-key-file` give, of which a request has to
/// carry one. Without any the server is open to all, so an option that gives none
/// is an error.
fn api_keys(args: &Args) -> Result<Vec<String>, String> {
    let mut keys = Vec::new();
    if let Some(given) = args.get("api-key") {
        keys.extend(given.split(',').map(str::trim).map(str::to_string));
    }
    if let Some(path) = args.get("api-key-file") {
        let text = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
        let lines = text.lines().map(str::trim);
        let before = keys.len();
        keys.extend(
            lines
                .filter(|line| !line.is_empty() && !line.starts_with('#'))
                .map(str::to_string),
        );
        if keys.len() == before {
            return Err(format!("{path} has no keys"));
        }
    }
    match keys.iter().any(|key| key.is_empty()) {
        true => Err("--api-key has an empty key".to_string()),
        false => Ok(keys),
    }
}

/// Looks at the model once a minute from now on. When a bit of it has flipped,
/// the program ends, and whatever starts it again gets one that is whole.
fn keep_whole(integrity: Integrity) {
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(CHECK_EVERY);
            if !integrity.holds() {
                eprintln!(
                    "smallm: a bit of the model has flipped in memory. It is read from the drive \
                     again when the server is started again"
                );
                WATCH.stopping();
                term::leave(AGAIN)
            }
        }
    });
}

/// Loads a model to serve.
fn open(name: &str, args: &Args, hub: &Hub) -> Result<Server, String> {
    let found = models::find(name)?;
    let args = &found.settle(args);
    let name = &*found.path.to_string_lossy();
    let loaded = room::load(name, args, hub)?;
    let mut server = open_model(&loaded.model, name, args, args.has("repeatable"))?;
    server.made = found.made;
    Ok(server)
}

/// A server of `model`, which was loaded by `name`. A `steady` one gives the
/// same answers on any number of threads.
pub fn open_model(
    model: &Arc<smallm::Model>,
    name: &str,
    args: &Args,
    steady: bool,
) -> Result<Server, String> {
    let path = models::resolve(name)?;
    if model.config().arch == "moshi" {
        return open_listening(args, model, &path);
    }
    let voice = voice(args, model, &path)?;
    if voice.is_none() {
        super::refuse_speech(model)?;
    }
    eprintln!("{}", describe(model));

    // The text sides of Kokoro and tiny-voca are encoders. They speak without
    // a context.
    if let Some((_, voice)) = voice.as_ref().filter(|(_, voice)| !voice.needs_session()) {
        let mut server = Server::for_speech(model.clone(), speaking(args, voice.clone())?);
        server.seed = seed(args)?;
        return Ok(server);
    }

    if model.is_decision() {
        return open_decider(args, model, &path, steady);
    }
    // An embedding model serves embeddings or scores. Others generate.
    if let Some(pooling) = pooling(args, model)? {
        if pooling == Pooling::Each {
            return Err("the server makes one vector of a text: choose a --pooling".into());
        }
        let threads = args
            .count("threads-batch")?
            .or(args.count("threads")?)
            .unwrap_or(0);
        let config = SessionConfig {
            threads,
            batch_threads: threads,
            steady,
            ..session_config(args)?
        };
        let embedder = Embedder::with_config(model.clone(), &config, pooling)
            .map_err(|error| error.to_string())?;
        if let Some(places) = super::placed(model, &embedder.places()) {
            eprintln!("{places}");
        }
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
    // found next to it. Where the model runs on a GPU that does not read their
    // rows for it, --mmproj has it run on the CPU, and encoders that were only
    // found go unused. Those of a model that only speaks are for the voices it
    // clones.
    let encoders = match args.get("mmproj") {
        _ if model.is_speech() => None,
        Some(path) => Some(models::resolve(path)?),
        None if args.has("no-mmproj") => None,
        None => find_encoders(&path, model),
    };
    let mut config = match args.given("mmproj") && encoders.is_some() {
        true => media_config(args, model)?,
        false => session_config(args)?,
    };
    config.steady = steady;
    if let Some((_, voice)) = voice.as_ref().filter(|_| !args.given("ctx")) {
        config.n_ctx = voice.context();
    }
    let mut session = Session::new(model.clone(), config).map_err(|error| error.to_string())?;
    super::add_drafter(&mut session, args)?;
    eprintln!(
        "{}, context {}, chat format {}",
        super::engine(&session),
        session.n_ctx(),
        template.as_ref().map_or("none", |format| format.name())
    );
    let parallel = parallel(args)?;
    let refused = encoders::refused(&session);
    let place = Place::of(args, &session, parallel.unwrap_or(1))?;
    // Granite Switch makes decisions as well, in a context of its own.
    let decider = model.decides().then(|| Decider::over(session.sibling()));
    let pool = Pool::new(session, parallel.unwrap_or(PARALLEL), parallel.is_some());
    let mut server = Server::new(model.clone(), pool, template);
    match decider {
        Some(Ok(decider)) => {
            eprintln!("answers questions with decisions at /v1/systemone");
            server.set_decider(decider);
        }
        Some(Err(error)) => eprintln!("smallm: makes no decisions: {error}"),
        None => {}
    }
    let own = voice.as_ref();
    let own = own.map(|(file, voice)| (file.as_path(), voice.projector()));
    if let Some(path) = encoders {
        server.encoders = open_encoders(&path, args, model, (refused, place), own)?;
    }
    server.speaking = match voice {
        Some((_, voice)) => Some(speaking(args, voice)?),
        None => outetts(args, model, &path)?,
    };
    (server.overflow, server.keep) = overflow_options(args)?;
    server.sampler = sampler_settings(args, model)?;
    server.ignore_end = args.has("ignore-eos");
    server.repeatable = args.has("repeatable");
    server.seed = seed(args)?;
    server.max_tokens = args.count("max-tokens")?.filter(|most| *most > 0);
    server.guess = super::guess_option(args)?;
    server.reasoning_budget = super::reasoning_budget(args)?;
    server.slot_folder = args.get("slot-save-path").map(PathBuf::from);
    server.suffix_first = args.given("spm-infill");
    Ok(server)
}

/// A server of a decision model, which answers questions without generating
/// anything. Those of some are about images and sounds too, through the
/// encoders of `--mmproj` or those found next to the model.
fn open_decider(
    args: &Args,
    model: &Arc<smallm::Model>,
    path: &Path,
    steady: bool,
) -> Result<Server, String> {
    let mut config = match args.given("mmproj") {
        true => media_config(args, model)?,
        false => session_config(args)?,
    };
    config.steady = steady;
    let mut decider = Decider::new(model.clone(), config).map_err(|error| error.to_string())?;
    eprintln!(
        "a decision model, served at /v1/systemone, context {}",
        decider.session().n_ctx()
    );
    let encoders = match args.get("mmproj") {
        Some(path) => Some(models::resolve(path)?),
        None if !decider.takes_media() || args.has("no-mmproj") => None,
        None => find_encoders(path, model),
    };
    let mut opened = None;
    if let Some(path) = encoders {
        let session = decider.session();
        let (refused, place) = (encoders::refused(session), Place::of(args, session, 1)?);
        opened = open_encoders(&path, args, model, (refused, place), None)?;
    }
    if let Some(projector) = &opened {
        let set = decider.set_encoders(Arc::clone(projector));
        set.map_err(|error| error.to_string())?;
    }
    let mut server = Server::for_decider(decider);
    server.encoders = opened;
    Ok(server)
}

/// The encoders of images, or else of sounds, that are next to the model at
/// `path` and fit it.
fn find_encoders(path: &Path, model: &smallm::Model) -> Option<PathBuf> {
    let found = |kind| encoders::find(path, model, kind);
    found(Kind::Image).or_else(|| found(Kind::Sound))
}

/// A server of a model that speaks while it listens, Hibiki or Moshi.
fn open_listening(args: &Args, model: &Arc<smallm::Model>, path: &Path) -> Result<Server, String> {
    let listener = open_listener(args, model, path)?;
    eprintln!("{}", describe(model));
    let mut config = session_config(args)?;
    config.n_ctx = context_option(args)?.unwrap_or(listener.context());
    let session = Session::new(model.clone(), config).map_err(|error| error.to_string())?;
    eprintln!("{}, context {}", super::engine(&session), session.n_ctx());
    eprintln!("listens and speaks at once over a WebSocket at /v1/realtime");
    let options = speech_options(args, listener.options())?;
    let parallel = parallel(args)?;
    let pool = Pool::new(session, parallel.unwrap_or(PARALLEL), parallel.is_some());
    let listening = Listening {
        listener,
        pool,
        options,
    };
    let mut server = Server::for_listening(model.clone(), listening);
    server.seed = seed(args)?;
    Ok(server)
}

/// The seed for requests that give none, if there is one for all of them.
fn seed(args: &Args) -> Result<Option<u64>, String> {
    let fixed = args.has("repeatable").then_some(0);
    Ok(args.count("seed")?.or(fixed))
}

/// The contexts that `--parallel` asks for.
pub fn parallel(args: &Args) -> Result<Option<usize>, String> {
    let count: Option<usize> = args.count("parallel")?;
    match count {
        Some(count) if !(1..=64).contains(&count) => Err("--parallel must be 1 to 64".into()),
        count => Ok(count),
    }
}

/// The encoders at `path` that the model sees and hears through, to run at
/// `place`, unless the model runs where their rows cannot be read (`refused`).
/// Encoders
/// that were found rather than named, and do not open, are left out. `own` is
/// what the model speaks through and where that is from, which may be the same
/// file.
fn open_encoders(
    path: &Path,
    args: &Args,
    model: &smallm::Model,
    (refused, place): (Option<String>, Place),
    own: Option<(&Path, &Arc<Projector>)>,
) -> Result<Option<Arc<Projector>>, String> {
    if let Some(reason) = refused {
        eprintln!("smallm: {} is not used: {reason}", path.display());
        return Ok(None);
    }
    let opened = match own {
        Some((file, projector)) if file == path => Ok(Arc::clone(projector)),
        _ => encoders::open(path, model, &place).map(Arc::new),
    };
    let projector = match opened {
        Ok(projector) => projector,
        Err(error) if !args.given("mmproj") => {
            eprintln!("smallm: the encoders next to the model are not used: {error}");
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    if model.is_decision() {
        let kinds = [Kind::Image, Kind::Sound].into_iter();
        let kinds = kinds.filter(|&kind| projector.reads(kind));
        let kinds: Vec<String> = kinds.map(|kind| format!("{}s", kind.name())).collect();
        let shown = path.display();
        eprintln!("decides about {} too, through {shown}", kinds.join(" and "));
        return Ok(Some(projector));
    }
    if projector.reads(Kind::Image) {
        eprintln!("sees the images of chats, through {}", path.display());
    }
    if projector.reads(Kind::Sound) {
        let live = Scribe::knows(model, &projector);
        if !only_writes_down(model) {
            eprintln!("hears sounds at /v1/audio/transcriptions and in chats");
        } else if live {
            eprintln!("writes down sounds at /v1/audio/transcriptions");
        }
        if live {
            eprintln!(
                "writes down live what it hears over a WebSocket at \
                 /v1/realtime?intent=transcription"
            );
        }
    }
    Ok(Some(projector))
}

/// The voice of a model that speaks through a synthesizer: that of the mmproj
/// file which `--mmproj` names, or of one found beside the model, with that
/// file. `None` for a model that does not, and for OuteTTS, which has a
/// vocoder.
fn voice(
    args: &Args,
    model: &Arc<smallm::Model>,
    path: &Path,
) -> Result<Option<(PathBuf, Voice)>, String> {
    if args.given("vocoder") || (Speech::is_in(model) && !args.given("mmproj")) {
        return Ok(None);
    }
    let named = match args.get("mmproj") {
        Some(name) => Some(models::resolve(name)?),
        None => None,
    };
    let file = match &named {
        Some(file) => encoders::is_synth(file).then(|| file.clone()),
        None if args.has("no-mmproj") => None,
        None => encoders::find_synth(path),
    };
    let Some(file) = file else {
        return match args.given("voice") {
            true => Err(
                "--voice is for a model that speaks through the synthesizer of its \
                         mmproj file"
                    .to_string(),
            ),
            false => Ok(None),
        };
    };
    let mut voice = match open_voice(&file, model, encoders::threads(args)?) {
        Ok(voice) => voice,
        // A synthesizer that was only found, and is for another model.
        Err(_) if named.is_none() && !model.is_speech() && !args.given("voice") => {
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    choose_voice(args, &mut voice)?;
    Ok(Some((file, voice)))
}

/// What a model with a voice speaks with.
fn speaking(args: &Args, voice: Voice) -> Result<Speaking, String> {
    let names = match &voice.voices()[..] {
        [] => String::new(),
        [name] => format!(", in the voice {name}"),
        [first, rest @ ..] => format!(", in {} voices, {first} first", rest.len() + 1),
    };
    eprintln!("speaks at /v1/audio/speech and /tts{names}");
    let options = speech_options(args, voice.options())?;
    Ok(Speaking::new(Talker::Voice(Box::new(voice)), options))
}

/// How a model that speaks chooses its tokens where a request does not say:
/// by `own`, its own settings, but for those the command line gives.
fn speech_options(args: &Args, own: Options) -> Result<Options, String> {
    let mut options = own;
    let sampler = &mut options.sampler;
    sampler.temperature = args.number("temp")?.unwrap_or(sampler.temperature);
    sampler.top_k = args.number("top-k")?.unwrap_or(sampler.top_k);
    sampler.top_p = args.number("top-p")?.unwrap_or(sampler.top_p);
    Ok(options)
}

/// What OuteTTS speaks with: its vocoder, from `--vocoder` or found beside
/// it. Without one it is served as a model that writes text. `None` for other
/// models.
fn outetts(
    args: &Args,
    model: &Arc<smallm::Model>,
    path: &Path,
) -> Result<Option<Speaking>, String> {
    if !Speech::is_in(model) {
        return Ok(None);
    }
    let vocoder = match open_vocoder(args, path) {
        Ok(vocoder) => vocoder,
        Err(error) if !args.given("vocoder") => {
            eprintln!("smallm: a speech model, without a vocoder: {error}");
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    let speech = Speech::new(Arc::clone(model), &vocoder, speaker(args)?)
        .map_err(|error| error.to_string())?;
    eprintln!("speaks at /v1/audio/speech and /tts");
    let vocoder = Box::new(Mutex::new(vocoder));
    let options = speech_options(args, Options::default())?;
    let talker = Talker::OuteTts { speech, vocoder };
    Ok(Some(Speaking::new(talker, options)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(words: &[&str]) -> Args {
        let words = words.iter().map(|word| word.to_string());
        Args::parse(words, &specs()).unwrap()
    }

    #[test]
    fn a_server_has_keys_or_an_error_says_that_it_has_none() {
        let keys = |words: &[&str]| api_keys(&parse(words));
        assert_eq!(keys(&["model"]), Ok(Vec::new()));
        assert_eq!(keys(&["--api-key", "a, b"]).unwrap(), ["a", "b"]);
        // A variable of the shell that is not set leaves this.
        assert!(keys(&["--api-key", ""]).is_err());
        let empty = [("LLAMA_API_KEY".to_string(), String::new())];
        let variables = names::variables(empty.into_iter());
        let args = Args::parse_with(std::iter::empty(), &specs(), variables);
        assert!(api_keys(&args.unwrap()).is_err());
        let path = std::env::temp_dir().join(format!("smallm-keys-{}", std::process::id()));
        let file = path.to_str().unwrap();
        std::fs::write(&path, "# Two people.\n\nfirst\r\nsecond\n").unwrap();
        assert_eq!(
            keys(&["--api-key-file", file]).unwrap(),
            ["first", "second"]
        );
        let both = keys(&["--api-key", "a", "--api-key-file", file]);
        assert_eq!(both.unwrap(), ["a", "first", "second"]);
        std::fs::write(&path, "# Nobody yet.\n").unwrap();
        assert!(keys(&["--api-key-file", file]).is_err());
        std::fs::remove_file(&path).unwrap();
        assert!(keys(&["--api-key-file", file]).is_err());
    }

    /// What the documentation of llama.cpp starts servers with.
    #[test]
    fn commands_of_llama_server_are_read() {
        let args = parse(&[
            "-hf",
            "ggml-org/tiny-GGUF:Q8_0",
            "-c",
            "0",
            "-fa",
            "-np",
            "2",
            "-n",
            "256",
            "-ngl",
            "99",
            "-a",
            "tiny,small",
            "--jinja",
            "-cb",
            "--no-mmproj",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--api-key-file",
            "keys",
            "--chat-template-kwargs",
            "{\"enable_thinking\": false}",
        ]);
        assert_eq!(args.rest(0), ["hf.co/ggml-org/tiny-GGUF:Q8_0"]);
        assert_eq!(alias(&args), Some("tiny"));
        assert_eq!(context_option(&args), Ok(Some(smallm::WHOLE_CONTEXT)));
        assert_eq!(parallel(&args), Ok(Some(2)));
        assert_eq!(args.count::<usize>("max-tokens"), Ok(Some(256)));
        assert!(args.has("no-mmproj"));
        assert!(session_config(&args).is_ok());
        assert_eq!(parallel(&parse(&["-np", "-1"])), Ok(None));
        let args = parse(&[
            "--models-dir",
            "models",
            "--sleep-idle-seconds",
            "600",
            "--ignore-eos",
            "--keep",
            "-1",
        ]);
        assert_eq!(args.get("models-dir"), Some("models"));
        assert_eq!(args.get("unload-after"), Some("600"));
        assert!(args.has("ignore-eos"));
        assert_eq!(overflow_options(&args).unwrap().1, Some(usize::MAX));
    }
}
