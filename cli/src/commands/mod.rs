//! The commands of the `smallm` program, and what they share.

pub mod aloud;
pub mod batch;
pub mod bench;
pub mod config;
pub mod convert;
pub mod devices;
pub mod diffuse;
pub mod embed;
pub mod encoders;
pub mod image;
pub mod imatrix;
pub mod info;
pub mod perplexity;
pub mod pull;
pub mod quantize;
pub mod run;
pub mod serve;
pub mod sound;
pub mod speak;
pub mod uninstall;

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use smallm::chat::{Format, Template, Thinking};
use smallm::generate::{Finish, Overflow, Stats};
use smallm::gguf::Gguf;
use smallm::gpu::{self, DeviceChoice, DeviceKind};
use smallm::grammar::Grammar;
use smallm::json::Json;
use smallm::model::CacheType;
use smallm::quantize::Mix;
use smallm::request;
use smallm::sampler::Step;
use smallm::tensor::type_name;
use smallm::{Model, SamplerConfig, Session, SessionConfig, WHOLE_CONTEXT};

use crate::args::{Args, Spec, switch, value};
use crate::models;

/// An option of every command that runs a model.
pub const LORA: Spec = value(
    "lora",
    None,
    "A LoRA adapter for the model, a GGUF file, or file:scale. Several with commas, or given again. \
     Requests to a server may set other scales, and file:0 loads one for those that do",
);

/// Options of every command that runs a model.
pub const SESSION_SPECS: [Spec; 11] = [
    value(
        "threads",
        Some('t'),
        "Threads to generate with (default: one per performance core, or fewer where that is faster)",
    ),
    value(
        "threads-batch",
        None,
        "Threads to read prompts with (default: every core, or --threads when set)",
    ),
    value(
        "ctx",
        Some('c'),
        "Context window in tokens (default: the model's, up to 4096)",
    ),
    value(
        "batch",
        Some('b'),
        "Prompt tokens evaluated together (default: 64, or 128 for models with \
         experts, twice that on more than 8 threads, 512 on a GPU, up to 2048 on a \
         card while nobody else waits)",
    ),
    value(
        "cache-type",
        None,
        "What the key/value cache keeps: f16 (default), q8 (about half the memory), \
         q4 (about a third) or f32 (exact)",
    ),
    value(
        "device",
        None,
        "Where to run: cpu, auto, or GPUs by their numbers in 'smallm devices', such as 1 or \
         1,2. auto takes the graphics cards, if the model runs on them (default: auto)",
    ),
    value(
        "gpu-layers",
        None,
        "Layers that run on the GPU, counted from the model's end (default: as many as fit)",
    ),
    value(
        "cpus",
        None,
        "Run on these CPUs only, such as 6-7 or 0,2,4-5. Thread counts follow them. \
         Linux and Android (default: all)",
    ),
    switch(
        "mlock",
        None,
        "Read the whole model into memory at load and keep it there, for slow storage. \
         Needs a locked-memory limit (ulimit -l) as large as the file, but not on Windows",
    ),
    LORA,
    value(
        "control-vector",
        None,
        "A control vector for the model, a GGUF file, or file:scale",
    ),
];

/// Options for what happens when the context window fills.
pub const CONTEXT_SPECS: [Spec; 2] = [
    value(
        "overflow",
        None,
        "When the context is full: 'middle' keeps the start and drops the oldest after it, \
         'slide' drops the oldest, 'stop' ends the answer (default: middle)",
    ),
    value(
        "keep",
        None,
        "Tokens at the start that 'middle' keeps, -1 for the whole prompt (default: the system \
         prompt and first question)",
    ),
];

/// Options for guessing tokens ahead.
pub const DRAFT_SPECS: [Spec; 2] = [
    value(
        "draft-max",
        None,
        "The most tokens to guess ahead at a time, 0 for none. Guesses are \
         checked, so they change the speed and not the answer. They come from \
         the context, and from the model's own block for multi-token \
         prediction if its file has one (default: 15)",
    ),
    value(
        "model-draft",
        None,
        "A small model with the same vocabulary that guesses tokens ahead, or \
         one that was made for this model",
    ),
];

/// Reads `--draft-max`.
pub fn guess_option(args: &Args) -> Result<Option<usize>, String> {
    args.number("draft-max")
}

/// Adds the LoRA adapters of `--lora` and the control vectors of
/// `--control-vector` to a model.
fn add_adapters(model: &mut Model, args: &Args) -> Result<(), String> {
    for option in ["lora", "control-vector"] {
        for entry in args.all(option).iter().flat_map(|list| list.split(',')) {
            // A file, and after a colon how much of it.
            let (path, scale) = match entry.rsplit_once(':') {
                Some((path, number)) if number.parse::<f32>().is_ok() => (path, number),
                _ => (entry, "1"),
            };
            let scale = scale.parse().unwrap_or(1.0);
            match option {
                "lora" => model.load_adapter(path, scale),
                _ => model.load_control_vector(path, scale),
            }
            .map_err(|error| format!("--{option}: {path}: {error}"))?;
        }
    }
    Ok(())
}

/// Gives a session the draft model of `--model-draft`. Without one, the block
/// for multi-token prediction guesses that the model itself may have.
pub fn add_drafter(session: &mut Session, args: &Args) -> Result<(), String> {
    let Some(name) = args.get("model-draft") else {
        if guess_option(args)? != Some(0) {
            // It only saves time, so the model runs without a damaged one.
            if let Err(error) = session.use_predictor() {
                eprintln!("smallm: warning: guessing without its prediction block: {error}");
            }
        }
        return Ok(());
    };
    let path = models::resolve(name)?;
    let model = Model::load(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    let config = SessionConfig {
        n_ctx: session.n_ctx(),
        ..session_config(args)?
    };
    let drafter =
        Session::for_drafting(Arc::new(model), config).map_err(|error| error.to_string())?;
    session
        .set_drafter(drafter)
        .map_err(|error| format!("--model-draft: {error}"))
}

/// Reads `--reasoning-budget`.
pub fn reasoning_budget(args: &Args) -> Result<Option<usize>, String> {
    let budget: Option<i64> = args.number("reasoning-budget")?;
    // Below zero stands for no limit, as in llama.cpp.
    Ok(budget.and_then(|budget| usize::try_from(budget).ok()))
}

/// Reads `--overflow` and `--keep`.
pub fn overflow_options(args: &Args) -> Result<(Overflow, Option<usize>), String> {
    let overflow = match args.get("overflow") {
        None => Overflow::default(),
        Some(name) => Overflow::from_name(name).ok_or_else(|| {
            let names: Vec<&str> = Overflow::ALL.iter().map(|choice| choice.name()).collect();
            format!("--overflow is one of {}, not '{name}'", names.join(", "))
        })?,
    };
    // Below zero stands for the whole prompt, as in llama.cpp.
    let keep: Option<i64> = args.number("keep")?;
    let keep = keep.map(|tokens| usize::try_from(tokens).unwrap_or(usize::MAX));
    Ok((overflow, keep))
}

/// Sampling options. Where the model file recommends a setting, that is the
/// default, else the built-in one in parentheses.
pub const SAMPLER_SPECS: [Spec; 28] = [
    value(
        "temp",
        None,
        "Randomness, 0 for none (default: the model's, else 0.8)",
    ),
    value(
        "top-k",
        None,
        "Keep the k most likely tokens, 0 for all (default: the model's, else 40)",
    ),
    value(
        "top-p",
        None,
        "Keep tokens within this probability mass (default: the model's, else 0.95)",
    ),
    value(
        "min-p",
        None,
        "Drop tokens below this share of the best (default: the model's, else 0.05)",
    ),
    value(
        "repeat-penalty",
        None,
        "Penalty on recent tokens, 1 for none (default: the model's, else 1.0)",
    ),
    value(
        "repeat-last-n",
        None,
        "Tokens the penalties look back, -1 for all (default: the model's, else 64)",
    ),
    value(
        "typical",
        None,
        "Keep tokens of typical surprise up to this mass, 1 for all (default: 1)",
    ),
    value(
        "top-nsigma",
        None,
        "Keep tokens within n standard deviations of the best logit, 0 for all (default: 0)",
    ),
    value(
        "xtc-probability",
        None,
        "How often XTC drops the most likely tokens, 0 for never (default: the model's, else 0)",
    ),
    value(
        "xtc-threshold",
        None,
        "Probability a token needs for XTC to drop it (default: the model's, else 0.1)",
    ),
    value(
        "dynatemp-range",
        None,
        "Let the temperature move this far with the entropy, 0 for fixed (default: 0)",
    ),
    value(
        "dynatemp-exp",
        None,
        "How the dynamic temperature follows the entropy (default: 1)",
    ),
    value(
        "mirostat",
        None,
        "Mirostat version, 0 for off (default: the model's, else 0)",
    ),
    value(
        "mirostat-ent",
        None,
        "Mirostat's target surprise, tau (default: the model's, else 5)",
    ),
    value(
        "mirostat-lr",
        None,
        "Mirostat's learning rate, eta (default: the model's, else 0.1)",
    ),
    value(
        "dry-multiplier",
        None,
        "DRY's penalty on tokens that lengthen a repetition, 0 for none (default: 0)",
    ),
    value(
        "dry-base",
        None,
        "What DRY's penalty grows by per token of a repetition (default: 1.75)",
    ),
    value(
        "dry-allowed-length",
        None,
        "How long a repetition may be before DRY penalizes it (default: 2)",
    ),
    value(
        "dry-penalty-last-n",
        None,
        "Recent tokens that DRY looks at, 0 for none, -1 for all (default: 64)",
    ),
    value(
        "dry-sequence-breaker",
        None,
        "Text that ends a repetition for DRY, in place of line ends, ':', '\"' and '*'. \
         'none' for no breakers. Repeatable",
    ),
    value(
        "adaptive-target",
        None,
        "Adaptive-p: draw tokens with a probability near this, below 0 for off (default: -1)",
    ),
    value(
        "adaptive-decay",
        None,
        "How slowly adaptive-p forgets earlier choices, from 0 to 0.99 (default: 0.9)",
    ),
    value(
        "samplers",
        None,
        "The sampling steps in the order to take them, with ';' between (default: \
         penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature)",
    ),
    value(
        "logit-bias",
        None,
        "Add to a token's logit, as TOKEN+BIAS or TOKEN-BIAS (-inf bans it). Repeatable",
    ),
    switch(
        "ignore-eos",
        None,
        "Go on where the model would end its answer, up to --max-tokens",
    ),
    value(
        "frequency-penalty",
        None,
        "Lower a token's score for each recent use (default: 0)",
    ),
    value(
        "presence-penalty",
        None,
        "Lower the score of every recently used token (default: 0)",
    ),
    value("seed", None, "Seed of the random draw (default: random)"),
];

/// Options that choose how a prompt is formatted.
pub const TEMPLATE_SPECS: [Spec; 7] = [
    value(
        "template",
        None,
        "A built-in chat format instead of the model's own template: chatml, llama3, llama2, \
         mistral, gemma, gemma4, granite, phi3, phi4-mini, zephyr, deepseek, deepseek2, kimi, \
         harmony, inkling, rwkv-world",
    ),
    value(
        "chat-template-file",
        None,
        "A file with the Jinja chat template to use instead of the model's",
    ),
    value(
        "chat-template-kwargs",
        None,
        "Variables for the chat template, as a JSON object",
    ),
    switch(
        "no-jinja",
        None,
        "Use the built-in chat format the model's template is recognized as, if there is one",
    ),
    switch(
        "raw",
        None,
        "Complete the prompt as plain text, with no chat format",
    ),
    value(
        "think",
        None,
        "Whether a reasoning model thinks first: on or off, or low, medium, high or max for those \
         that know levels, such as gpt-oss, Inkling and Muse. gpt-oss and Muse Glimmer cannot turn \
         it off (default: as the model does)",
    ),
    value(
        "reasoning-budget",
        None,
        "End the reasoning after this many tokens, which --max-tokens then leaves out. \
         -1 for no end (default: -1)",
    ),
];

/// Options that keep an answer to a grammar.
pub const GRAMMAR_SPECS: [Spec; 4] = [
    value(
        "grammar",
        None,
        "Keep the answer to this grammar, written in GBNF",
    ),
    value(
        "grammar-file",
        None,
        "Keep the answer to the grammar in a file",
    ),
    value(
        "json-schema",
        Some('j'),
        "Keep the answer to JSON that follows this schema ({} for any object)",
    ),
    value(
        "json-schema-file",
        None,
        "Keep the answer to JSON that follows the schema in a file",
    ),
];

/// The text of the grammar options, and whether it is a JSON schema.
fn grammar_text(args: &Args) -> Result<Option<(bool, String)>, String> {
    let mut texts = Vec::new();
    for spec in &GRAMMAR_SPECS {
        let Some(given) = args.get(spec.long) else {
            continue;
        };
        let text = match spec.long.strip_suffix("-file") {
            Some(_) => std::fs::read_to_string(given).map_err(|e| format!("{given}: {e}"))?,
            None => given.to_string(),
        };
        texts.push((spec.long.starts_with("json"), text));
    }
    match texts.len() {
        0 | 1 => Ok(texts.pop()),
        _ => Err("give one grammar or one JSON schema".to_string()),
    }
}

/// Reads a JSON schema from a text.
fn json_schema(text: &str) -> Result<Json, String> {
    Json::parse(text).map_err(|error| format!("JSON schema: {error}"))
}

/// Reads the grammar options.
pub fn grammar_option(args: &Args) -> Result<Option<Arc<Grammar>>, String> {
    let grammar = match grammar_text(args)? {
        None => return Ok(None),
        Some((false, text)) => Grammar::parse(&text),
        Some((true, text)) => Grammar::from_schema(&json_schema(&text)?),
    };
    Ok(Some(Arc::new(grammar.map_err(|error| error.to_string())?)))
}

/// A model, and how long it took to open.
pub struct Loaded {
    pub model: Arc<Model>,
    pub load_time: Duration,
}

/// Loads a model that is to run, where commands that only look at one have [`load_model`]. What
/// belongs to a graphics card comes first, while there are no other threads.
pub fn load_to_run(name: &str, args: &Args) -> Result<Loaded, String> {
    share_memory_beside(&device_option(args)?);
    if let Some(named) = args.get("mmproj-device") {
        share_memory_beside(&devices_named("mmproj-device", named)?);
    }
    load_model(name, args)
}

/// Finds and opens the model the user named. `--cpus` applies before the
/// model opens, so every thread started after it stays on those CPUs, and
/// `--mlock` reads the weights in once the model is open.
pub fn load_model(name: &str, args: &Args) -> Result<Loaded, String> {
    if let Some(list) = args.get("cpus") {
        smallm::threads::run_on_cpus(list).map_err(|error| format!("--cpus: {error}"))?;
    }
    let path = models::resolve(name)?;
    let start = Instant::now();
    let open = || {
        let file = Gguf::open(&path)?;
        // The drive works while the vocabulary is read. Locking reads more.
        if !args.has("mlock") {
            file.read_ahead();
        }
        Model::from_gguf(file)
    };
    let mut model = open().map_err(|error| format!("{}: {error}", path.display()))?;
    add_adapters(&mut model, args)?;
    if args.has("mlock") {
        let size = models::human_bytes(model.file_size() as u64);
        model.lock_in_memory().map_err(|error| {
            let help = match cfg!(unix) {
                true => " The limit is 'ulimit -l'. Raise it, or set LimitMEMLOCK= for a service.",
                false => "",
            };
            // Its number would say that it may work the next time. It will not
            // before the limit is another one.
            let error = error.to_string();
            let error = error.split(" (os error").next().unwrap_or_default();
            format!("--mlock: could not keep the model's {size} in memory: {error}.{help}")
        })?;
        eprintln!("locked the model's {size} in memory");
    }
    let (pre, known) = model.tokenizer().pre_tokenizer();
    if !known {
        // Older files name none, and then llama.cpp's default is used too.
        let which = if pre.is_empty() {
            "the file names no pre-tokenizer, so the default one is used".to_string()
        } else {
            format!("unknown pre-tokenizer '{pre}'")
        };
        eprintln!(
            "smallm: warning: {which}. Text may be split differently from the model's training."
        );
    }
    Ok(Loaded {
        model: Arc::new(model),
        load_time: start.elapsed(),
    })
}

/// Refuses the text side of a speech model, where a model is to answer in
/// words.
pub fn refuse_speech(model: &Model) -> Result<(), String> {
    let arch = model.config().arch.as_str();
    match (model.is_speech(), arch) {
        (false, _) => Ok(()),
        (true, "moshi") => Err(
            "this is the text side of Moshi, which speaks while it listens. `smallm speak --audio` \
             has it answer a recording"
                .to_string(),
        ),
        (true, _) => Err(format!(
            "this is the text side of a speech model ({arch}). `smallm speak` runs it with the \
             synthesizer of its mmproj file"
        )),
    }
}

/// What computes, for status lines: "8 threads, avx2 kernels", and before that
/// the GPUs.
pub fn engine(session: &Session) -> String {
    let cpu = format!("{}, {} kernels", thread_counts(session), session.kernels());
    match places(session) {
        Some(places) => format!("{places}, {cpu}"),
        None => cpu,
    }
}

/// The thread counts of a session, for status lines: "8 threads" or
/// "8 threads, 20 for prompts", and "2 of 4 threads" where two generate the
/// fastest.
pub fn thread_counts(session: &smallm::Session) -> String {
    let threads = match (session.active_threads(), session.threads()) {
        (_, 1) => "1 thread".to_string(),
        (now, n) if now < n => format!("{now} of {n} threads"),
        (_, n) => format!("{n} threads"),
    };
    if session.batch_threads() == session.threads() {
        threads
    } else {
        format!("{threads}, {} for prompts", session.batch_threads())
    }
}

/// Where a session runs, for status lines: "all 16 layers on NVIDIA GeForce
/// RTX 3060", or `None` for the CPU.
pub fn places(session: &Session) -> Option<String> {
    placed(session.model(), &session.places())
}

/// The same for the `places` of the layers of a model.
pub fn placed(model: &Model, places: &[(String, Range<usize>)]) -> Option<String> {
    let count = model.config().n_layer;
    let place = |(name, layers): &(String, Range<usize>)| match layers.len() {
        all if all == count => format!("all {count} layers on {name}"),
        some => format!("{some} of {count} layers on {name}"),
    };
    let places: Vec<String> = places.iter().map(place).collect();
    (!places.is_empty()).then(|| places.join(", "))
}

/// Reads `--device`. A model that is to be checked runs on the CPU, since only
/// what is in the computer's own memory can be.
pub fn device_option(args: &Args) -> Result<DeviceChoice, String> {
    let is_checked = args.has("check-weights");
    match devices_named("device", args.get("device").unwrap_or("auto"))? {
        DeviceChoice::Auto if is_checked => Ok(DeviceChoice::Cpu),
        DeviceChoice::Devices(_) if is_checked => {
            Err("--check-weights is for models on the CPU, and --device names a GPU".into())
        }
        choice => Ok(choice),
    }
}

/// The devices that the value of `option` names: `auto`, `cpu`, which llama.cpp
/// calls `none`, or the numbers of GPUs.
fn devices_named(option: &str, value: &str) -> Result<DeviceChoice, String> {
    let numbers = match value {
        "auto" => return Ok(DeviceChoice::Auto),
        "cpu" | "none" => return Ok(DeviceChoice::Cpu),
        numbers => numbers,
    };
    let devices = gpu::devices();
    let mut chosen = Vec::new();
    for number in numbers.split(',') {
        let index = number
            .trim()
            .parse::<usize>()
            .ok()
            .and_then(|n| n.checked_sub(1));
        let device = index.and_then(|index| devices.get(index));
        chosen.push(device.cloned().ok_or_else(|| {
            format!("--{option}: there is no GPU '{number}'. 'smallm devices' lists them")
        })?);
    }
    Ok(DeviceChoice::Devices(chosen))
}

/// Whether a model may come to run on a graphics card, as far as the options say.
pub fn may_use_cards(device: &DeviceChoice) -> bool {
    let is_card = |kind: DeviceKind| matches!(kind, DeviceKind::Card | DeviceKind::Unified);
    match device {
        DeviceChoice::Cpu => false,
        DeviceChoice::Auto => gpu::devices().iter().any(|device| is_card(device.kind)),
        DeviceChoice::Devices(_) => true,
    }
}

/// Has all threads share one pool of memory if `device` may be a graphics card. Beside a card
/// many pools cost up to 200 MB more, and without one they take less
/// ([`smallm::memory::share_one_pool`]).
pub fn share_memory_beside(device: &DeviceChoice) {
    if may_use_cards(device) {
        smallm::memory::share_one_pool();
    }
}

/// The context window of `--ctx`, if there is one. Zero is as long a one as the
/// model was trained with, as in llama.cpp.
pub fn context_option(args: &Args) -> Result<Option<usize>, String> {
    Ok(match args.number("ctx")? {
        Some(0) => Some(WHOLE_CONTEXT),
        other => other,
    })
}

/// Reads the session options.
pub fn session_config(args: &Args) -> Result<SessionConfig, String> {
    Ok(SessionConfig {
        n_ctx: context_option(args)?.unwrap_or(0),
        threads: args.count("threads")?.unwrap_or(0),
        batch_threads: args.count("threads-batch")?.unwrap_or(0),
        batch: args.number("batch")?.unwrap_or(0),
        steady: false,
        kernels: None,
        cache: match args.get("cache-type") {
            None => CacheType::default(),
            Some(name) => CacheType::from_name(name)
                .ok_or_else(|| format!("unknown cache type '{name}'. Known: f16, q8, q4, f32"))?,
        },
        device: device_option(args)?,
        gpu_layers: args.count("gpu-layers")?,
    })
}

/// Reads the sampling options for answers to the command line.
pub fn sampler_config(args: &Args, model: &Model) -> Result<SamplerConfig, String> {
    let mut config = sampler_settings(args, model)?;
    if args.has("ignore-eos") {
        config.ban(model.tokenizer().end_tokens());
    }
    Ok(config)
}

/// Reads the sampling options but for `--ignore-eos`, which a request may have another word
/// on. A setting not given on the command line or in the settings file takes the value the
/// model file recommends, if any, else the built-in default. Without a seed, each run draws
/// its own.
pub fn sampler_settings(args: &Args, model: &Model) -> Result<SamplerConfig, String> {
    let defaults = SamplerConfig::from_model_file(model.gguf());
    let clock_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |time| time.as_nanos() as u64);
    // Below zero stands for all there are.
    let tokens_back = |name: &str| {
        let number: Option<i64> = args.number(name)?;
        Ok::<_, String>(number.map(|n| usize::try_from(n).unwrap_or(usize::MAX)))
    };
    let mut logit_bias = Vec::new();
    for entry in args.all("logit-bias") {
        logit_bias.push(parse_logit_bias(&entry)?);
    }
    Ok(SamplerConfig {
        temperature: args.number("temp")?.unwrap_or(defaults.temperature),
        top_k: args.number("top-k")?.unwrap_or(defaults.top_k),
        top_p: args.number("top-p")?.unwrap_or(defaults.top_p),
        min_p: args.number("min-p")?.unwrap_or(defaults.min_p),
        repeat_penalty: args
            .number("repeat-penalty")?
            .unwrap_or(defaults.repeat_penalty),
        repeat_last_n: tokens_back("repeat-last-n")?.unwrap_or(defaults.repeat_last_n),
        frequency_penalty: args
            .number("frequency-penalty")?
            .unwrap_or(defaults.frequency_penalty),
        presence_penalty: args
            .number("presence-penalty")?
            .unwrap_or(defaults.presence_penalty),
        typical_p: args.number("typical")?.unwrap_or(defaults.typical_p),
        top_n_sigma: args.number("top-nsigma")?.unwrap_or(defaults.top_n_sigma),
        xtc_probability: args
            .number("xtc-probability")?
            .unwrap_or(defaults.xtc_probability),
        xtc_threshold: args
            .number("xtc-threshold")?
            .unwrap_or(defaults.xtc_threshold),
        dynatemp_range: args
            .number("dynatemp-range")?
            .unwrap_or(defaults.dynatemp_range),
        dynatemp_exponent: args
            .number("dynatemp-exp")?
            .unwrap_or(defaults.dynatemp_exponent),
        mirostat: match args.number::<u8>("mirostat")? {
            Some(version) if version > 2 => {
                return Err(format!("--mirostat is 0, 1 or 2, not {version}"));
            }
            Some(version) => version,
            None => defaults.mirostat,
        },
        mirostat_tau: args
            .number("mirostat-ent")?
            .unwrap_or(defaults.mirostat_tau),
        mirostat_eta: args.number("mirostat-lr")?.unwrap_or(defaults.mirostat_eta),
        dry_multiplier: args
            .number("dry-multiplier")?
            .unwrap_or(defaults.dry_multiplier),
        dry_base: args.number("dry-base")?.unwrap_or(defaults.dry_base),
        dry_allowed_length: args
            .number("dry-allowed-length")?
            .unwrap_or(defaults.dry_allowed_length),
        dry_penalty_last_n: tokens_back("dry-penalty-last-n")?
            .unwrap_or(defaults.dry_penalty_last_n),
        dry_breakers: match args.all("dry-sequence-breaker") {
            none if none.is_empty() => defaults.dry_breakers,
            texts => texts
                .into_iter()
                .filter(|text| text != "none")
                .map(|text| unescape(&text))
                .collect(),
        },
        adaptive_target: args
            .number("adaptive-target")?
            .unwrap_or(defaults.adaptive_target),
        adaptive_decay: args
            .number("adaptive-decay")?
            .unwrap_or(defaults.adaptive_decay),
        order: match args.get("samplers") {
            None => defaults.order,
            Some(text) => {
                Step::parse_order(text).map_err(|error| format!("--samplers: {error}"))?
            }
        },
        logit_bias,
        seed: args.count("seed")?.unwrap_or(clock_seed),
    })
}

/// Replaces `\n`, `\r`, `\t`, `\'`, `\"` and `\\` with what they stand for, as
/// a shell makes them awkward to type.
fn unescape(text: &str) -> String {
    let mut out = String::new();
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some(c @ ('\'' | '"' | '\\')) => out.push(c),
            Some(c) => out.extend(['\\', c]),
            None => out.push('\\'),
        }
    }
    out
}

/// Reads a `--logit-bias` entry, `TOKEN+BIAS` or `TOKEN-BIAS`, as llama.cpp
/// writes it. `-inf` bans the token.
pub fn parse_logit_bias(entry: &str) -> Result<(u32, f32), String> {
    let split = entry
        .find(['+', '-'])
        .ok_or_else(|| format!("--logit-bias wants TOKEN+BIAS or TOKEN-BIAS, not '{entry}'"))?;
    let token = entry[..split]
        .trim()
        .parse::<u32>()
        .map_err(|_| format!("--logit-bias: '{}' is not a token id", &entry[..split]))?;
    let bias = entry[split..]
        .trim()
        .parse::<f32>()
        .map_err(|_| format!("--logit-bias: '{}' is not a number", &entry[split..]))?;
    Ok((token, bias))
}

/// The chat format of a run: the one asked for, or else the model's own,
/// with the choice of `--think`. `None` for plain text.
pub fn chat_template(args: &Args, model: &Model) -> Result<Option<Format>, String> {
    if args.has("raw") {
        return Ok(None);
    }
    let thinking = match args.get("think") {
        // No reasoning at all is what a model has a switch for.
        None if reasoning_budget(args)? == Some(0) => Thinking::Off,
        None => Thinking::Default,
        Some(name) => Thinking::from_name(name).ok_or_else(|| {
            format!("--think is on, off, low, medium, high, max or auto, not '{name}'")
        })?,
    };
    let built_in = |template| Format::built_in(template, model.chat_template());
    let format = if let Some(path) = args.get("chat-template-file") {
        let source = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
        let format = Format::own(&source, model.tokenizer());
        Some(format.map_err(|error| format!("{path}: {error}"))?)
    } else if let Some(source) = args.get("template").filter(|name| name.contains('{')) {
        // llama.cpp takes the text of a template in the place of a name.
        let format = Format::own(source, model.tokenizer());
        Some(format.map_err(|error| format!("--template: {error}"))?)
    } else if let Some(name) = args.get("template") {
        let template = Template::from_name(name).ok_or_else(|| {
            let known: Vec<&str> = Template::ALL.iter().map(|t| t.name()).collect();
            format!(
                "unknown chat template '{name}'. Known: {}",
                known.join(", ")
            )
        })?;
        Some(built_in(template))
    } else if args.has("no-jinja") {
        model
            .chat_template()
            .and_then(Template::detect)
            .map(built_in)
    } else {
        model.chat_format()
    };
    let Some(mut format) = format else {
        return Ok(None);
    };
    format.thinking = thinking;
    // Some templates tell the model what JSON it is held to.
    if let Some((true, text)) = grammar_text(args)? {
        let shown = request::as_response_format(&json_schema(&text)?);
        format.variables = vec![("response_format".to_string(), shown)];
    }
    if let Some(text) = args.get("chat-template-kwargs") {
        match Json::parse(text) {
            Ok(Json::Object(variables)) => format.variables.extend(variables),
            _ => return Err("--chat-template-kwargs wants a JSON object".to_string()),
        }
    }
    if args.given("think") && thinking != Thinking::Default && !format.can_switch_thinking() {
        eprintln!(
            "smallm: this model's chat format has no switch for thinking, so --think does nothing"
        );
    }
    Ok(Some(format))
}

/// The weight format that holds most of a model's parameters.
pub fn main_weight_type(file: &Gguf) -> &'static str {
    let mut elements: HashMap<u32, u64> = HashMap::new();
    for tensor in file.tensors() {
        *elements.entry(tensor.type_id).or_default() += tensor.n_elements() as u64;
    }
    elements
        .into_iter()
        .max_by_key(|&(id, count)| (count, id))
        .map_or("unknown", |(id, _)| type_name(id))
}

/// How the weights are packed. The file says it with the number of a mix, such as Q4_K_M, in
/// which most weights may well have another format than its name. Where it does not, it is
/// the format that most of them have.
pub fn packing(file: &Gguf) -> &'static str {
    let number = file.get_u64("general.file_type");
    let mix = number.and_then(|number| Mix::from_name(&number.to_string()));
    mix.map_or_else(|| main_weight_type(file), Mix::name)
}

/// One line that names a model: name, size and format.
pub fn describe(model: &Model) -> String {
    let config = model.config();
    let name = if config.name.is_empty() {
        config.arch.as_str()
    } else {
        config.name.as_str()
    };
    format!(
        "{name} ({} parameters, {}, {})",
        human_count(model.n_params()),
        packing(model.gguf()),
        models::human_bytes(model.file_size() as u64)
    )
}

/// One line on how an answer went: its speed, the prompt's speed, and how
/// much of the context window is in use.
///
/// It reads like
/// `42 tokens at 38.1 tok/s | prompt 23 tokens at 812 tok/s | context 612/4096 (15%), 9.4 MB`.
pub fn stats_line(stats: &Stats) -> String {
    let evaluated = stats.prompt_tokens - stats.reused_tokens;
    let mut prompt = format!(
        "prompt {evaluated} tokens at {:.0} tok/s",
        stats.prompt_speed()
    );
    if stats.reused_tokens > 0 {
        prompt.push_str(&format!(" (+{} reused)", stats.reused_tokens));
    }
    let mut line = format!(
        "{} tokens at {:.1} tok/s | {prompt} | context {}/{} ({:.0}%), {}",
        stats.generated_tokens,
        stats.generate_speed(),
        stats.context_tokens,
        stats.context_size,
        stats.context_used() * 100.0,
        models::human_bytes(stats.context_bytes as u64)
    );
    if stats.guessed_tokens > 0 {
        line.push_str(&format!(
            " | {} of {} guesses right",
            stats.accepted_tokens, stats.guessed_tokens
        ));
    }
    if stats.dropped_tokens > 0 {
        line.push_str(&format!(", {} oldest tokens dropped", stats.dropped_tokens));
    }
    let stopped = match stats.finish {
        Finish::End | Finish::Stop | Finish::Calls => None,
        Finish::Length => Some("token limit"),
        Finish::Context => Some("context full"),
        Finish::Canceled => Some("interrupted"),
    };
    if let Some(reason) = stopped {
        line.push_str(&format!(" | stopped: {reason}"));
    }
    line
}

/// Formats a parameter count: `134.5M`.
pub fn human_count(count: u64) -> String {
    match count {
        0..1_000 => count.to_string(),
        1_000..1_000_000 => format!("{:.1}K", count as f64 / 1e3),
        1_000_000..1_000_000_000 => format!("{:.1}M", count as f64 / 1e6),
        _ => format!("{:.2}B", count as f64 / 1e9),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logit_bias_entries_are_read_as_llama_cpp_writes_them() {
        assert_eq!(parse_logit_bias("15043+1"), Ok((15043, 1.0)));
        assert_eq!(parse_logit_bias("7-0.5"), Ok((7, -0.5)));
        assert_eq!(parse_logit_bias("3-inf"), Ok((3, f32::NEG_INFINITY)));
        assert!(parse_logit_bias("15043").is_err());
        assert!(parse_logit_bias("x+1").is_err());
        assert!(parse_logit_bias("4+y").is_err());
    }

    #[test]
    fn the_template_help_names_every_chat_format() {
        let help = TEMPLATE_SPECS[0].help;
        for template in Template::ALL {
            assert!(help.contains(template.name()), "{}", template.name());
        }
    }

    #[test]
    fn the_stats_line_says_speed_and_context() {
        let stats = Stats {
            reasoning_tokens: 0,
            prompt_tokens: 512,
            reused_tokens: 489,
            prompt_time: Duration::from_millis(50),
            generated_tokens: 42,
            generate_time: Duration::from_secs(2),
            guessed_tokens: 0,
            accepted_tokens: 0,
            finish: Finish::Context,
            stop: None,
            context_tokens: 554,
            context_size: 4096,
            dropped_tokens: 0,
            context_bytes: 9_400_000,
        };
        assert_eq!(
            stats_line(&stats),
            "42 tokens at 21.0 tok/s | prompt 23 tokens at 460 tok/s (+489 reused) | \
             context 554/4096 (14%), 9.4 MB | stopped: context full"
        );
        let slid = Stats {
            dropped_tokens: 2048,
            finish: Finish::End,
            stop: None,
            ..stats
        };
        assert!(stats_line(&slid).ends_with("9.4 MB, 2048 oldest tokens dropped"));
    }

    #[test]
    fn counts_are_readable() {
        assert_eq!(human_count(512), "512");
        assert_eq!(human_count(260_000), "260.0K");
        assert_eq!(human_count(134_515_008), "134.5M");
        assert_eq!(human_count(1_235_814_400), "1.24B");
    }
}
