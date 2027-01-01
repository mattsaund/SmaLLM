//! The names that llama.cpp's programs have for options.
//!
//! A command that was written for `llama-server` or `llama-cli` works here as it is, where
//! SmaLLM has what it asks for. An option that both have takes llama.cpp's name as well as
//! ours. One that asks for what SmaLLM does anyway is taken, and so is one that only makes
//! llama.cpp faster, which the program tells. All others stay an error, so that nobody
//! counts on something that is not there.

/// What an option of llama.cpp is here.
#[derive(Clone, Copy)]
pub enum Here {
    /// The option of this name. The function makes its value one of ours, or nothing where
    /// that is what happens without the option.
    Value(&'static str, fn(&str) -> Option<String>),
    /// The on/off option of this name.
    Switch(&'static str),
    /// The option of this name with this value, for an on/off option there.
    Set(&'static str, &'static str),
    /// The model, which has no name for its place on our command line.
    Model(fn(&str) -> Option<String>),
    /// What SmaLLM does anyway.
    Usual(Takes),
    /// The same for these values. Others ask for something that is not there.
    Only(&'static [&'static str]),
    /// Something that has no counterpart and changes no answer.
    Idle(Takes),
}

impl Here {
    /// The option of ours that this one leads to, if it does.
    pub fn option(&self) -> Option<&'static str> {
        match *self {
            Here::Value(name, _) | Here::Switch(name) | Here::Set(name, _) => Some(name),
            Here::Model(_) | Here::Usual(_) | Here::Only(_) | Here::Idle(_) => None,
        }
    }

    /// Whether `next`, which comes after the option, is its value.
    pub fn takes_value(&self, next: Option<&str>) -> bool {
        match self {
            Here::Value(..) | Here::Model(_) | Here::Only(_) => true,
            Here::Switch(_) | Here::Set(..) => false,
            Here::Usual(takes) | Here::Idle(takes) => takes.takes(next),
        }
    }

    pub fn is_nothing(&self) -> bool {
        matches!(self, Here::Usual(_) | Here::Idle(_))
    }
}

/// What comes after an option that does nothing here.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Takes {
    Nothing,
    Value,
    /// `on`, `off` or `auto`, which older versions of llama.cpp do without.
    State,
}

impl Takes {
    /// Whether `next` belongs to the option before it.
    fn takes(self, next: Option<&str>) -> bool {
        match self {
            Takes::Nothing => false,
            Takes::Value => true,
            Takes::State => next.is_some_and(|next| {
                matches!(
                    next,
                    "on" | "off" | "auto" | "1" | "0" | "true" | "false" | "enabled" | "disabled"
                )
            }),
        }
    }
}

/// What llama.cpp calls `name` is here, if it is anything.
pub fn here(name: &str) -> Option<Here> {
    let entry = NAMES.iter().find(|(names, _)| names.contains(&name));
    entry.map(|(_, here)| *here)
}

/// A variable of the environment that stands for an option of `llama-server`, as it is
/// used where a container is described rather than a command line.
#[derive(Debug, PartialEq, Eq)]
pub struct Variable {
    pub name: String,
    /// The option's name in llama.cpp, with its dashes.
    pub option: String,
    pub value: String,
}

/// Those of `all` that do, in the order of their names. The file of the model is the last
/// one: with a place on Hugging Face beside it, it only says where llama.cpp keeps it. One
/// that is empty counts as not set, but for the key. Without that the server is open.
pub fn variables(all: impl Iterator<Item = (String, String)>) -> Vec<Variable> {
    let read = |(name, value): (String, String)| {
        let option = option_of(&name)?;
        (!value.is_empty() || option == "--api-key").then_some(Variable {
            name,
            option,
            value,
        })
    };
    let mut found: Vec<Variable> = all.filter_map(read).collect();
    found.sort_by_key(|variable| (variable.option == "--model", variable.name.clone()));
    found
}

/// The option that the variable `name` stands for. Most have the option's name in capitals.
fn option_of(name: &str) -> Option<String> {
    let option = match name {
        "LLAMA_API_KEY" => "--api-key",
        "LLAMA_ARG_BATCH" => "--batch-size",
        "LLAMA_ARG_UBATCH" => "--ubatch-size",
        "LLAMA_ARG_N_PARALLEL" => "--parallel",
        "LLAMA_ARG_ENDPOINT_METRICS" => "--metrics",
        "LLAMA_ARG_ENDPOINT_PROPS" => "--props",
        "LLAMA_ARG_ENDPOINT_SLOTS" => "--slots",
        "LLAMA_ARG_THINK" => "--reasoning-format",
        "LLAMA_ARG_THINK_BUDGET" => "--reasoning-budget",
        "LLAMA_ARG_SPEC_DRAFT_HF_REPO" => "--hf-repo-draft",
        "LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT" => "--checkpoint-min-step",
        "MTMD_BACKEND_DEVICE" => "--mmproj-device",
        _ => {
            let name = name.strip_prefix("LLAMA_ARG_")?;
            return Some(format!("--{}", name.to_lowercase().replace('_', "-")));
        }
    };
    Some(option.to_string())
}

/// Whether a value turns something off.
pub fn is_no(value: &str) -> bool {
    matches!(value, "0" | "off" | "false" | "disabled")
}

/// What a variable for the on/off option `option` puts on the command line. One that is not
/// known here may take a value in llama.cpp.
pub fn switched(option: &str, value: &str, is_known: bool) -> Result<Vec<String>, String> {
    // These have no name for the opposite, which is what happens without them.
    const ALONE: [&str; 7] = [
        "--metrics",
        "--props",
        "--embeddings",
        "--reranking",
        "--swa-full",
        "--backend-sampling",
        "--no-host",
    ];
    let is_opposite = option.starts_with("--no-") && !ALONE.contains(&option);
    match value {
        // The name says no, whatever the value is.
        _ if is_opposite => Ok(vec![option.to_string()]),
        "1" | "on" | "true" | "enabled" => Ok(vec![option.to_string()]),
        no if is_no(no) && ALONE.contains(&option) => Ok(Vec::new()),
        no if is_no(no) => Ok(vec![option.replacen("--", "--no-", 1)]),
        _ if !is_known => Err("there is no such option here".to_string()),
        _ => Err(format!("this is 1 or 0, not '{value}'")),
    }
}

/// Whether this is llama.cpp's name for the number of tokens that are evaluated together.
pub fn is_micro_batch(name: &str) -> bool {
    matches!(name, "-ub" | "--ubatch-size")
}

/// A value that means the same in both.
pub fn same(value: &str) -> Option<String> {
    Some(value.to_string())
}

/// How many tokens are handed over at once. llama.cpp evaluates 512 of them together
/// whatever this says, unless it is less. Here that is as many as suit the model and what
/// runs it.
fn handed_over(value: &str) -> Option<String> {
    let many = value.parse::<usize>().is_ok_and(|tokens| tokens >= 512);
    (!many).then(|| value.to_string())
}

/// How many layers a GPU gets.
fn layers(value: &str) -> Option<String> {
    match value {
        "auto" => None,
        "all" => Some(usize::MAX.to_string()),
        number => same(number),
    }
}

/// The type of the numbers in the key/value cache.
fn cache_type(value: &str) -> Option<String> {
    Some(match value {
        "q8_0" => "q8".to_string(),
        "q4_0" => "q4".to_string(),
        other => other.to_string(),
    })
}

/// A model by its repository on Hugging Face.
fn repository(value: &str) -> Option<String> {
    Some(format!("hf.co/{value}"))
}

/// How many tokens are guessed ahead, for the ways to guess that llama.cpp has. We take the
/// one that suits the model.
fn guessed(way: &str) -> Option<String> {
    (way == "none").then(|| "0".to_string())
}

/// Whether a model thinks, or how much.
fn thinking(value: &str) -> Option<String> {
    match value {
        "auto" | "default" => None,
        "1" | "true" | "enabled" => Some("on".to_string()),
        "0" | "false" | "disabled" => Some("off".to_string()),
        "minimal" => Some("low".to_string()),
        "xhigh" => Some("high".to_string()),
        other => Some(other.to_string()),
    }
}

/// The chat formats that have another name here. What llama.cpp calls `deepseek` is the
/// format of an older model than ours is, so it becomes a name that nothing has.
fn chat_format(value: &str) -> Option<String> {
    let ours = match value {
        "gpt-oss" => "harmony",
        "kimi-k2" => "kimi",
        "deepseek3" => "deepseek",
        "deepseek" => "deepseek-coder",
        "llama2-sys" => "llama2",
        other => other,
    };
    Some(ours.to_string())
}

/// The sampling steps, which `--sampling-seq` gives as a letter each.
fn steps(value: &str) -> Option<String> {
    let names = value.chars().filter_map(|letter| {
        Some(match letter {
            'e' => "penalties",
            'd' => "dry",
            's' => "top_n_sigma",
            'k' => "top_k",
            'y' => "typ_p",
            'p' => "top_p",
            'm' => "min_p",
            'x' => "xtc",
            't' => "temperature",
            'a' => "adaptive_p",
            _ => return None,
        })
    });
    Some(names.collect::<Vec<_>>().join(";"))
}

use Here::{Idle, Model, Only, Set, Switch, Usual, Value};
use Takes::Nothing;

/// The options of llama.cpp b13642 (`common/arg.cpp`) that mean something here. Names that
/// both have are not in it.
const NAMES: &[(&[&str], Here)] = &[
    (&["-m", "--model", "-mu", "--model-url"], Model(same)),
    (&["-hf", "-hfr", "--hf-repo"], Model(repository)),
    // How it runs.
    (&["-tb"], Value("threads-batch", same)),
    (&["--ctx-size"], Value("ctx", same)),
    (&["--batch-size"], Value("batch", handed_over)),
    (&["-ub", "--ubatch-size"], Value("batch", same)),
    (
        &["-ctk", "--cache-type-k", "-ctv", "--cache-type-v"],
        Value("cache-type", cache_type),
    ),
    (&["-dev"], Value("device", same)),
    (&["-ngl", "--n-gpu-layers"], Value("gpu-layers", layers)),
    (&["-Cr", "--cpu-range"], Value("cpus", same)),
    (&["--lora-scaled"], Value("lora", same)),
    (&["--control-vector-scaled"], Value("control-vector", same)),
    (&["-np"], Value("parallel", same)),
    (&["--sleep-idle-seconds"], Value("unload-after", same)),
    (&["-mm"], Value("mmproj", same)),
    (&["-mmdev"], Value("mmproj-device", same)),
    (&["--no-mmproj-auto"], Switch("no-mmproj")),
    // Guessing ahead.
    (&["-md", "--spec-draft-model"], Value("model-draft", same)),
    (
        &["-hfd", "-hfrd", "--hf-repo-draft"],
        Value("model-draft", repository),
    ),
    (
        &["--draft", "--draft-n", "--spec-draft-n-max"],
        Value("draft-max", same),
    ),
    (&["--spec-type"], Value("draft-max", guessed)),
    // What is written.
    (
        &["-n", "--predict", "--n-predict"],
        Value("max-tokens", same),
    ),
    (&["-sys", "--system-prompt"], Value("system", same)),
    (&["-r", "--reverse-prompt"], Value("stop", same)),
    (&["-sp", "--special"], Switch("show-special")),
    (&["-no-cnv", "--no-conversation"], Switch("raw")),
    (&["--context-shift"], Set("overflow", "middle")),
    (&["--no-context-shift"], Set("overflow", "stop")),
    // Sampling.
    (&["-s"], Value("seed", same)),
    (&["--temperature"], Value("temp", same)),
    (&["--top-n-sigma"], Value("top-nsigma", same)),
    (&["--typical-p"], Value("typical", same)),
    (&["-l"], Value("logit-bias", same)),
    (
        &["--sampler-seq", "--sampling-seq"],
        Value("samplers", steps),
    ),
    (&["-jf"], Value("json-schema-file", same)),
    // The chat format.
    (&["--chat-template"], Value("template", chat_format)),
    (
        &["-rea", "--reasoning", "--reasoning-effort"],
        Value("think", thinking),
    ),
    // What is so anyway.
    (
        &[
            "--jinja",
            "-cb",
            "--cont-batching",
            "--metrics",
            "--slots",
            "--cache-prompt",
            "--embedding",
            "--embeddings",
            "--rerank",
            "--reranking",
            "--no-ui",
            "--no-webui",
            "--no-agent",
            "-no-ag",
            "--mmap",
            "--no-direct-io",
            "-ndio",
            "--no-display-prompt",
            "--no-escape",
            "-st",
            "--single-turn",
            "--no-warmup",
            "--no-perf",
            "--mmproj-auto",
            "--mmproj-offload",
            "--spec-default",
            "--models-autoload",
        ],
        Usual(Nothing),
    ),
    (&["-fa", "--flash-attn"], Usual(Takes::State)),
    (&["--reasoning-format"], Only(&["auto", "deepseek"])),
    // What only has to do with how llama.cpp works.
    (
        &[
            "--no-mmap",
            "-dio",
            "--direct-io",
            "--props",
            "--warmup",
            "--perf",
            "--repack",
            "-nr",
            "--no-repack",
            "--no-host",
            "-nocb",
            "--no-cont-batching",
            "-kvo",
            "--kv-offload",
            "-kvu",
            "--kv-unified",
            "-no-kvu",
            "--no-kv-unified",
            "--swa-full",
            "--cache-idle-slots",
            "--no-cache-idle-slots",
            "--op-offload",
            "--no-op-offload",
            "-bs",
            "--backend-sampling",
            "--check-tensors",
            "-cnv",
            "--conversation",
            "--simple-io",
            "-v",
            "--verbose",
            "--log-verbose",
            "--verbose-prompt",
            "--log-disable",
            "--log-prefix",
            "--no-log-prefix",
            "--log-timestamps",
            "--no-log-timestamps",
        ],
        Idle(Nothing),
    ),
    (
        &[
            "-lm",
            "--load-mode",
            "--prio",
            "--prio-batch",
            "--poll",
            "--poll-batch",
            "--cpu-strict",
            "--cpu-strict-batch",
            "--numa",
            "--threads-http",
            "-to",
            "--timeout",
            "--sse-ping-interval",
            "--tags",
            "--cache-reuse",
            "-cram",
            "--cache-ram",
            "-ctxcp",
            "--ctx-checkpoints",
            "--swa-checkpoints",
            "-cms",
            "--checkpoint-min-step",
            "-sps",
            "--slot-prompt-similarity",
            "--draft-min",
            "--draft-n-min",
            "--spec-draft-n-min",
            "--draft-p-min",
            "--spec-draft-p-min",
            "-ngld",
            "--gpu-layers-draft",
            "--n-gpu-layers-draft",
            "--spec-draft-ngl",
            "-td",
            "--threads-draft",
            "--spec-draft-threads",
            "-lcs",
            "--lookup-cache-static",
            "-lcd",
            "--lookup-cache-dynamic",
            "-dt",
            "--defrag-thold",
            "-fitt",
            "--fit-target",
            "-fitc",
            "--fit-ctx",
            "-lv",
            "--verbosity",
            "--log-verbosity",
        ],
        Idle(Takes::Value),
    ),
    (
        &["-co", "--color", "--log-colors", "-fit", "--fit"],
        Idle(Takes::State),
    ),
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn no_name_is_there_twice() {
        let mut seen = HashSet::new();
        for name in NAMES.iter().flat_map(|(names, _)| *names) {
            assert!(name.starts_with('-') && seen.insert(name), "{name}");
        }
    }

    #[test]
    fn values_become_ours() {
        let read = |name: &str, value: &str| match here(name) {
            Some(Value(_, read)) => read(value),
            _ => panic!("{name} takes no value"),
        };
        let ours = |text: &str| Some(text.to_string());
        assert_eq!(read("-ngl", "99"), ours("99"));
        assert_eq!(read("-ngl", "auto"), None);
        assert_eq!(read("-ctk", "q8_0"), ours("q8"));
        assert_eq!(read("--batch-size", "2048"), None);
        assert_eq!(read("--batch-size", "32"), ours("32"));
        assert_eq!(read("--reasoning", "off"), ours("off"));
        assert_eq!(read("--chat-template", "gpt-oss"), ours("harmony"));
        assert_eq!(read("--spec-type", "ngram-mod"), None);
        assert_eq!(
            read("-hfd", "me/Tiny-GGUF:q8_0"),
            ours("hf.co/me/Tiny-GGUF:q8_0")
        );
        assert_eq!(
            read("--sampling-seq", "edkt"),
            ours("penalties;dry;top_k;temperature")
        );
        assert!(here("--rope-scaling").is_none());
    }

    #[test]
    fn a_state_may_be_left_out() {
        assert!(Takes::State.takes(Some("on")));
        assert!(!Takes::State.takes(Some("--port")));
        assert!(!Takes::State.takes(None));
        assert!(Takes::Value.takes(None));
    }
}
