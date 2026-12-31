//! The answer of a diffusion model, for `smallm run`.
//!
//! Such a model fills in its whole answer at once, so there is nothing to
//! print before it is done. With `--diffusion-visual` the answer is drawn as
//! it fills in.

use std::io::{self, Write};
use std::sync::Arc;

use smallm::Model;
use smallm::chat::{Format, Message, Role};
use smallm::diffuse::{Algorithm, Answer, Diffuser, Options, Progress, Schedule};
use smallm::generate;

use crate::args::{Args, Spec, switch, value};
use crate::term;

/// Options of diffusion models, as llama.cpp has them.
pub const DIFFUSION_SPECS: [Spec; 5] = [
    value(
        "diffusion-steps",
        None,
        "Times a diffusion model reads its answer while it fills it in, at most (default: 128)",
    ),
    value(
        "diffusion-algorithm",
        None,
        "Which tokens it puts in first: those of most confidence, lowest entropy or largest \
         margin, or random ones (default: confidence)",
    ),
    value(
        "diffusion-eps",
        None,
        "Fill in the answer as a whole, by timesteps down to this (default: 0.001 for Dream and \
         RND1)",
    ),
    value(
        "diffusion-block-length",
        None,
        "Fill in the answer in blocks of this many tokens (default: 32 for LLaDA)",
    ),
    switch(
        "diffusion-visual",
        None,
        "Draw the answer while it is filled in",
    ),
];

/// Options of `smallm run` that mean nothing to a diffusion model.
const OTHERS: [&str; 6] = [
    "session",
    "model-draft",
    "grammar",
    "grammar-file",
    "json-schema",
    "json-schema-file",
];

/// Reads the options of a diffusion model, for a prompt of `prompt` tokens.
fn options(args: &Args, model: &Model, prompt: usize) -> Result<Options, String> {
    let defaults = Options::default();
    let algorithm = match args.get("diffusion-algorithm") {
        None => defaults.algorithm,
        Some(name) => Algorithm::from_name(name).ok_or_else(|| {
            let known: Vec<&str> = Algorithm::ALL.iter().map(|choice| choice.name()).collect();
            format!(
                "unknown diffusion algorithm '{name}'. Known: {}",
                known.join(", ")
            )
        })?,
    };
    let schedule = match (
        args.number("diffusion-eps")?,
        args.number("diffusion-block-length")?,
    ) {
        (None, None) => None,
        (Some(eps), None) => Some(Schedule::Timesteps { eps }),
        (None, Some(length)) => Some(Schedule::Blocks { length }),
        (Some(_), Some(_)) => {
            return Err("give one of --diffusion-eps and --diffusion-block-length".to_string());
        }
    };
    let canvas = match args.count::<usize>("max-tokens")? {
        None | Some(0) => {
            let canvas = args.number("ctx")?.filter(|canvas| *canvas > 0);
            canvas.unwrap_or(defaults.canvas)
        }
        Some(tokens) => prompt.saturating_add(tokens),
    };
    Ok(Options {
        canvas,
        steps: args.number("diffusion-steps")?.unwrap_or(defaults.steps),
        algorithm,
        schedule,
        sampler: super::sampler_config(args, model)?,
    })
}

/// Answers one prompt and prints the answer. `stats` prints how it went.
pub fn answer(
    args: &Args,
    model: &Arc<Model>,
    template: Option<&Format>,
    prompt: Option<String>,
    stats: bool,
) -> Result<(), String> {
    if let Some(option) = OTHERS.into_iter().find(|option| args.given(option)) {
        return Err(format!("--{option} does not work with a diffusion model"));
    }
    let prompt = prompt.ok_or(
        "a diffusion model answers one prompt at a time. Usage: smallm run <model> <prompt>",
    )?;
    let tokenizer = model.tokenizer();
    let tokens = match template {
        Some(template) => {
            let system = args.get("system");
            let mut messages: Vec<Message> = Vec::new();
            messages.extend(system.map(|text| Message::new(Role::System, text)));
            messages.push(Message::new(Role::User, prompt));
            generate::chat_tokens(tokenizer, template, &messages)
                .map_err(|error| error.to_string())?
        }
        None => tokenizer.encode(&prompt, true, true),
    };
    let options = options(args, model, tokens.len())?;
    let mut diffuser = Diffuser::new(Arc::clone(model), super::session_config(args)?)
        .map_err(|error| error.to_string())?;

    let special = args.has("show-special");
    let visual = args.has("diffusion-visual");
    let shows = visual || (stats && term::ansi());
    term::begin_generation();
    let result = diffuser.fill(&tokens, &options, |progress| {
        if visual {
            draw(model, progress, special);
        } else if shows {
            let (step, steps) = (progress.step + 1, progress.steps);
            eprint!("\r\x1b[2Kstep {step} of {steps}");
            let _ = io::stderr().flush();
        }
        !term::interrupted()
    });
    term::end_generation();
    if visual {
        eprint!("\x1b[2J\x1b[H");
    } else if shows {
        eprint!("\r\x1b[2K");
    }
    let answer = result.map_err(|error| error.to_string())?;
    let mut text = tokenizer.decode(&answer.tokens, special);
    for stop in args.all("stop") {
        if let Some(at) = text.find(&stop) {
            text.truncate(at);
        }
    }
    println!("{text}");
    if stats {
        eprintln!("{}", term::paint("2", &line(&answer)));
    }
    Ok(())
}

/// Clears the screen and draws how far the answer is.
fn draw(model: &Model, progress: &Progress<'_>, special: bool) {
    let mut text = Vec::new();
    for &token in progress.answer {
        match token == progress.mask {
            true => text.push(b' '),
            false => model.tokenizer().append_piece(token, special, &mut text),
        }
    }
    let (step, steps) = (progress.step, progress.steps);
    let done = step * 50 / steps.max(1);
    eprint!(
        "\x1b[2J\x1b[Hstep {step} of {steps} [{:50}]\n{}\n",
        "=".repeat(done),
        String::from_utf8_lossy(&text)
    );
    let _ = io::stderr().flush();
}

/// One line on how an answer went.
fn line(answer: &Answer) -> String {
    let seconds = answer.time.as_secs_f64();
    let rate = match seconds > 0.0 {
        true => answer.steps as f64 / seconds,
        false => 0.0,
    };
    let stopped = match answer.canceled {
        true => " | stopped: interrupted",
        false => "",
    };
    format!(
        "{} tokens in {} steps at {rate:.2} steps/s | canvas {} tokens{stopped}",
        answer.tokens.len(),
        answer.steps,
        answer.canvas
    )
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn the_line_says_what_was_filled_in() {
        let answer = Answer {
            tokens: vec![5; 57],
            canvas: 512,
            steps: 104,
            time: Duration::from_secs(52),
            canceled: false,
        };
        assert_eq!(
            line(&answer),
            "57 tokens in 104 steps at 2.00 steps/s | canvas 512 tokens"
        );
        let stopped = Answer {
            canceled: true,
            ..answer
        };
        assert!(line(&stopped).ends_with("stopped: interrupted"));
    }

    #[test]
    fn other_options_of_run_exist() {
        let help = super::super::run::help();
        for option in OTHERS {
            assert!(help.contains(&format!("--{option}")), "{option}");
        }
    }
}
