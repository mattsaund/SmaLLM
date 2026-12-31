//! The `smallm` command line program, on the engine.
//!
//! | File          | Role                                               |
//! |---------------|----------------------------------------------------|
//! | `args.rs`     | Parses options.                                    |
//! | `names.rs`    | The names that llama.cpp has for options.          |
//! | `commands/`   | One file per command.                              |
//! | `server/`     | The HTTP API behind `smallm serve`.                |
//! | `batch/`      | The jobs of `smallm batch`.                        |
//! | `watch/`      | Knows whether the work of those two gets anywhere. |
//! | `failure.rs`  | Whether it helps to start a command again.         |
//! | `models.rs`   | Finds downloaded models.                           |
//! | `modelfile.rs` | Ollama's Modelfiles, which make models of others.  |
//! | `presets.rs`  | llama.cpp's options for each model of a server.    |
//! | `term.rs`     | Signals, and what the terminal can show.           |
//! | `screen.rs`   | A scrolling log with one progress bar under it.    |
//! | `crc32.rs`    | The checksum of a job's results, and of a model.   |
//! | `weights.rs`  | Finds a bit of the model that has flipped.         |
//! | `config.rs`   | The settings file, `smallm.conf`.                  |

mod args;
mod batch;
mod commands;
mod config;
mod crc32;
mod failure;
mod modelfile;
mod models;
mod names;
mod presets;
mod screen;
mod server;
mod term;
mod watch;
mod weights;

use std::ffi::OsString;
use std::process::ExitCode;

const HELP: &str = "\
smallm: a small, fast LLM engine

Usage: smallm <command> [arguments]

Commands:
  run <model> [prompt]   Answer a prompt, or chat when none is given
  serve <model>          Serve an OpenAI-compatible API
  batch <model> <requests> <results>  Answer a file of requests, however often it is broken off
  pull <user/repo>       Download a model from Hugging Face
  list                   List downloaded models
  rm <model>             Delete a downloaded model
  info <model>           Show what a model is
  convert <folder> [new.gguf] [type]  Make a GGUF file of a model from Hugging Face
  quantize <model> [new.gguf] <type>  Write a model with fewer bits for each weight
  imatrix <model> -f <text>  Find out which weights matter most, for quantize
  bench <model>          Measure speed on this machine
  devices                List the GPUs that models can run on
  perplexity <model>     Measure how well a model predicts a text
  tokenize <model> <text>  Show how a model reads a text
  embed <model> [text]   Print the embedding of a text, with an embedding model
  rerank <model> <query> <doc>...  Score documents against a query
  speak <model> [text]   Say a text with a speech model, into a WAV file
  config                 Show the settings file, or reset it with --reset
  uninstall              Remove SmaLLM and the models it downloaded
  version                Print the version

Run 'smallm <command> --help' for the options of a command.
";

/// Runs the program, as its arguments say.
pub fn main() -> ExitCode {
    config::init();
    let mut raw = match arguments(std::env::args_os().skip(1)) {
        Ok(raw) => raw.into_iter(),
        Err(message) => {
            eprintln!("smallm: {message}");
            return ExitCode::FAILURE;
        }
    };
    let Some(command) = raw.next() else {
        print!("{HELP}");
        return ExitCode::SUCCESS;
    };
    let rest: Vec<String> = raw.collect();
    let wants_help = rest
        .iter()
        .take_while(|arg| *arg != "--")
        .any(|arg| arg == "--help" || arg == "-h");
    let rest = rest.into_iter();
    if command != "serve" {
        term::end_with_the_pipe();
    }

    let result = match (command.as_str(), wants_help) {
        ("help" | "--help" | "-h", _) => show(HELP.to_string()),
        ("version" | "--version" | "-V", _) => show(format!("smallm {}\n", smallm::VERSION)),
        ("run", true) => show(commands::run::help()),
        ("serve", true) => show(commands::serve::help()),
        ("batch", true) => show(commands::batch::help()),
        ("pull", true) => show(commands::pull::pull_help()),
        ("info", true) => show(commands::info::help()),
        ("bench", true) => show(commands::bench::help()),
        ("devices", true) => show(commands::devices::help()),
        ("tokenize", true) => show(commands::info::tokenize_help()),
        ("uninstall", true) => show(commands::uninstall::help()),
        ("perplexity", true) => show(commands::perplexity::help()),
        ("convert", true) => show(commands::convert::help()),
        ("quantize", true) => show(commands::quantize::help()),
        ("imatrix", true) => show(commands::imatrix::help()),
        ("embed", true) => show(commands::embed::embed_help()),
        ("rerank", true) => show(commands::embed::rerank_help()),
        ("speak", true) => show(commands::speak::help()),
        ("config", true) => show(commands::config::help()),
        ("list" | "ls", true) => show(commands::pull::list_help()),
        ("rm" | "remove", true) => show(commands::pull::rm_help()),
        ("run", false) => commands::run::main(rest),
        ("serve" | "batch", false) => {
            let result = match command.as_str() {
                "serve" => commands::serve::main(rest),
                _ => commands::batch::main(rest),
            };
            match result {
                // Whatever started it can tell whether to try again.
                Err(failure) if failure.again => {
                    eprintln!("smallm: {}", failure.message);
                    return ExitCode::from(failure::AGAIN);
                }
                result => result.map_err(|failure| failure.message),
            }
        }
        ("pull", false) => commands::pull::pull(rest),
        ("list" | "ls", false) => commands::pull::list(rest),
        ("rm" | "remove", false) => commands::pull::remove(rest),
        ("info", false) => commands::info::main(rest),
        ("bench", false) => commands::bench::main(rest),
        ("devices", false) => commands::devices::main(rest),
        ("tokenize", false) => commands::info::tokenize(rest),
        ("uninstall", false) => commands::uninstall::main(rest),
        ("perplexity", false) => commands::perplexity::main(rest),
        ("convert", false) => commands::convert::main(rest),
        ("quantize", false) => commands::quantize::main(rest),
        ("imatrix", false) => commands::imatrix::main(rest),
        ("embed", false) => commands::embed::embed(rest),
        ("rerank", false) => commands::embed::rerank(rest),
        ("speak", false) => commands::speak::main(rest),
        ("config", false) => commands::config::main(rest),
        (other, _) => Err(format!(
            "unknown command '{other}'. Run 'smallm help' for the list."
        )),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("smallm: {message}");
            ExitCode::FAILURE
        }
    }
}

/// The arguments as text. Unix lets one be any bytes, and `std::env::args`
/// panics at one that is not UTF-8.
fn arguments(raw: impl Iterator<Item = OsString>) -> Result<Vec<String>, String> {
    raw.map(OsString::into_string)
        .collect::<Result<_, _>>()
        .map_err(|odd| format!("this argument is not valid UTF-8: {odd:?}"))
}

/// Prints help or version text.
fn show(text: String) -> Result<(), String> {
    print!("{text}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{arguments, commands};
    use std::ffi::OsString;

    #[test]
    fn an_argument_that_is_no_text_is_an_error() {
        let plain = ["run", "m\u{f6}del.gguf"].map(OsString::from);
        assert_eq!(
            arguments(plain.into_iter()).unwrap(),
            ["run", "m\u{f6}del.gguf"]
        );
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let odd = OsString::from_vec(b"\xff.gguf".to_vec());
            assert!(arguments(std::iter::once(odd)).unwrap_err().contains("xFF"));
        }
    }

    /// The manual page, which `tools/man.py` writes from the help below.
    const MANUAL: &str = include_str!("../../docs/smallm.1");

    /// Every command, and every option that the help of a command names, is
    /// in the manual page, which is of this version. Run `tools/man.py`
    /// after changing one.
    #[test]
    fn the_manual_names_every_command_and_option() {
        let manual = MANUAL.replace("\\-", "-");
        let stale = "is not in docs/smallm.1: run tools/man.py";
        assert!(
            manual.contains(&format!("\"smallm {}\"", smallm::VERSION)),
            "this version {stale}"
        );
        let helps = [
            super::HELP.to_string(),
            commands::run::help(),
            commands::serve::help(),
            commands::pull::pull_help(),
            commands::pull::list_help(),
            commands::pull::rm_help(),
            commands::info::help(),
            commands::info::tokenize_help(),
            commands::bench::help(),
            commands::devices::help(),
            commands::perplexity::help(),
            commands::convert::help(),
            commands::quantize::help(),
            commands::imatrix::help(),
            commands::embed::embed_help(),
            commands::embed::rerank_help(),
            commands::speak::help(),
            commands::config::help(),
            commands::uninstall::help(),
        ];
        for help in &helps {
            let first = help.lines().next().unwrap_or_default();
            if let Some(command) = first.strip_prefix("Usage: smallm ") {
                let name = command.split_whitespace().next().unwrap_or_default();
                assert!(
                    manual.contains(&format!("smallm {name}")),
                    "the command {name} {stale}"
                );
            }
            let words = help.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-'));
            for option in words.filter(|word| word.starts_with("--") && word.len() > 2) {
                assert!(manual.contains(option), "{option} {stale}");
            }
        }
    }
}
