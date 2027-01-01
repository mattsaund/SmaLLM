//! `smallm run`: answer one prompt, or chat.
//!
//! With a prompt on the command line, in a file or piped in, the model
//! answers once and the program exits. Without one, it opens a chat that
//! keeps the conversation in context from turn to turn. Diffusion models
//! only answer once, see `diffuse.rs`. Images go with a prompt through
//! `--image`, or with a message of the chat through `/image`, see
//! `image.rs`. `--speech` has the answer spoken as well, see `aloud.rs`.

use std::fs::File;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::path::Path;

use smallm::chat::{Format, Message, Role};
use smallm::files;
use smallm::generate::{self, Options, Stats};
use smallm::json::Json;
use smallm::media::{Attachment, Piece};
use smallm::model::Prompt;
use smallm::speech::Form;
use smallm::{Model, Session};

use super::diffuse::{self, DIFFUSION_SPECS};
use super::encoders;
use super::image::{self, IMAGE_SPECS, Sight};
use super::sound::{self, Recording, SOUND_SPECS};
use super::{
    CONTEXT_SPECS, DRAFT_SPECS, GRAMMAR_SPECS, SAMPLER_SPECS, SESSION_SPECS, TEMPLATE_SPECS, aloud,
    chat_template, describe, load_model, sampler_config, stats_line,
};
use crate::args::{self, Args, Spec, switch, value};
use crate::modelfile::Modelfile;
use crate::{models, term};

const SPECS: [Spec; 10] = [
    value(
        "max-tokens",
        Some('n'),
        "Stop after this many tokens, reasoning included unless --reasoning-budget is given \
         (default: no limit)",
    ),
    value(
        "system",
        Some('s'),
        "A system message that sets the model's behavior",
    ),
    value(
        "prompt",
        Some('p'),
        "The prompt, for one that begins with a dash, or as llama.cpp takes it",
    ),
    value("file", Some('f'), "Read the prompt from a file"),
    switch(
        "escape",
        Some('e'),
        "Take \\n, \\t and the like in the prompt for what they stand for",
    ),
    value("stop", None, "Stop when this text appears. May be repeated"),
    value(
        "session",
        None,
        "Keep the conversation in this file: go on with the one in it, and save it at the end",
    ),
    switch("show-special", None, "Show control tokens in the output"),
    switch(
        "verbose",
        Some('v'),
        "Print how the model loaded, and the speed after every answer",
    ),
    switch(
        "quiet",
        Some('q'),
        "Print only the answer, without the speed and context line",
    ),
];

/// Tokens kept free for the answer when a long chat is trimmed to fit.
const ANSWER_RESERVE: usize = 256;

fn specs() -> Vec<Spec> {
    SPECS
        .into_iter()
        .chain(SESSION_SPECS)
        .chain(CONTEXT_SPECS)
        .chain(SAMPLER_SPECS)
        .chain(GRAMMAR_SPECS)
        .chain(DRAFT_SPECS)
        .chain(TEMPLATE_SPECS)
        .chain(DIFFUSION_SPECS)
        .chain(SOUND_SPECS)
        .chain(IMAGE_SPECS)
        .chain([aloud::SPEECH])
        .collect()
}

pub fn help() -> String {
    format!(
        "Usage: smallm run <model> [prompt] [options]\n\n\
         Answers the prompt and exits. Without a prompt, opens a chat.\n\
         The model is a .gguf file, the name of a downloaded model, or\n\
         hf.co/user/name:quantization, downloaded the first time.\n\
         With --image, a model that sees answers about images, and with\n\
         --audio, a model that hears writes sounds down when there is no\n\
         prompt. Their encoders, an mmproj file, are found next to the\n\
         model, or named with --mmproj. In a chat, /image shows an image\n\
         with the next message. With --speech, a model that speaks says its\n\
         answer as well.\n\n\
         Options:\n{}",
        args::describe(&specs())
    )
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &specs())?;
    let name = args
        .positional(0)
        .ok_or("which model? Usage: smallm run <model> [prompt]")?;
    let found = models::find(name)?;
    let args = found.settle(&args);
    let name = &*found.path.to_string_lossy();
    let verbose = args.has("verbose");
    // The line after each answer goes to stderr, so it is shown where a
    // person reads it and stays out of output that is piped on.
    let report = Report {
        stats: verbose || (term::stderr_is_terminal() && !args.has("quiet")),
    };

    let grammar = super::grammar_option(&args)?;
    let loaded = load_model(name, &args)?;
    let model = &loaded.model;
    super::refuse_speech(model)?;
    let template = chat_template(&args, model)?;
    if model.is_diffusion() {
        if verbose {
            let ms = loaded.load_time.as_secs_f64() * 1e3;
            eprintln!("{}\nloaded in {ms:.1} ms", describe(model));
        }
        term::install_interrupt_handler();
        let prompt = one_shot_prompt(&args)?;
        return diffuse::answer(&args, model, template.as_ref(), prompt, report.stats);
    }
    let media = ["image", "audio", "speech"].iter();
    let config = match media.clone().any(|name| args.given(name)) {
        true => sound::media_config(&args, model)?,
        false => super::session_config(&args)?,
    };
    let mut session = Session::new(model.clone(), config).map_err(|e| e.to_string())?;
    super::add_drafter(&mut session, &args)?;
    let (overflow, keep) = super::overflow_options(&args)?;
    let options = Options {
        max_tokens: args.count("max-tokens")?.unwrap_or(0),
        reasoning_budget: super::reasoning_budget(&args)?,
        sampler: sampler_config(&args, model)?,
        stop: args.all("stop"),
        show_special: args.has("show-special"),
        overflow,
        keep,
        grammar,
        guess: super::guess_option(&args)?,
        ..Options::default()
    };
    if verbose {
        eprintln!(
            "{}\nloaded in {:.1} ms, {}, context {}",
            describe(model),
            loaded.load_time.as_secs_f64() * 1e3,
            super::engine(&session),
            session.n_ctx()
        );
    }
    term::install_interrupt_handler();

    let file = args.get("session").map(Path::new);
    let save = |talk: &Conversation, session: &Session| match file {
        Some(path) => talk.save(path, session),
        None => Ok(()),
    };
    let example = found.made.as_ref().map(Modelfile::example);
    let example = example.unwrap_or_default();
    let mut talk = match file.filter(|path| path.exists()) {
        Some(path) => Conversation::load(path, &mut session)?,
        None => Conversation {
            messages: example.clone(),
            ..Conversation::default()
        },
    };
    talk.example = example;
    // A conversation that goes on keeps the one it had, unless another is asked for.
    let has_own = talk.system.is_some() && !args.given("system");
    if let Some(system) = args.get("system").filter(|_| !has_own) {
        talk.system = Some(system.to_string());
    }
    let media = media.into_iter().any(|name| args.given(name));
    if let Some(reason) = encoders::refused(&session).filter(|_| media) {
        return Err(reason);
    }
    let voice = aloud::voice(&args, name, model)?;
    let ears = sound::Ears::open(&args, name, &session)?;
    let images = image::attachments(&args, name, &session, verbose)?;
    // What is asked about the sounds or answered aloud. Standard input may have
    // a sound instead, and is not waited for where nothing can be asked.
    let text = match &ears {
        Some(ears) if ears.read_stdin() || sound::only_writes_down(model) => given_prompt(&args)?,
        None if voice.is_none() => None,
        _ => one_shot_prompt(&args)?,
    };
    let mut sounds = Vec::new();
    if let Some(ears) = ears {
        let silent = text.as_deref().is_none_or(|text| text.trim().is_empty());
        let asked = !silent || voice.is_some() || talk.system.is_some() || !images.is_empty();
        if ears.write_live(&mut session, !asked, verbose)? {
            return Ok(());
        }
        sounds = ears.recordings(model, session.n_ctx(), verbose)?;
    }
    if let Some(voice) = voice {
        // A sound without a text is the question.
        let text = match text {
            Some(text) => text,
            None if !sounds.is_empty() => String::new(),
            None => return Err("--speech answers a prompt, or the sound of --audio".to_string()),
        };
        let template = template.as_ref().ok_or("this model has no chat format")?;
        let sounds = sounds.into_iter().map(|sound| sound.attachment);
        talk.ask(&text, images.into_iter().chain(sounds).collect());
        let system = voice.system_prompt(talk.system.as_deref().unwrap_or(""), Form::Speech);
        let messages = talk.messages(Some(&system));
        let (prompt, options) = fitted(&session, template, &messages, &talk.media, &options)?;
        let reply = aloud::answer(&args, &voice, &mut session, &prompt, &options)?;
        report.answer(&reply.stats);
        talk.reply(reply.said.marker(), String::new());
        talk.media.push(reply.said);
        return save(&talk, &session);
    }
    if !sounds.is_empty() {
        // Sounds without a question are to be written down. A model that
        // learned to does so, one after another.
        let text = text.filter(|text| !text.trim().is_empty());
        let mut options = options.clone();
        if text.is_none() {
            // The most likely words, and not some of the likely ones.
            options.sampler.temperature = args.number("temp")?.unwrap_or(0.0);
        }
        let alone = text.is_none() && images.is_empty() && talk.system.is_none();
        if let Some(template) = template.as_ref().filter(|_| alone) {
            if write_down(&mut session, template, &sounds, &options, report)? {
                return Ok(());
            }
        }
        // A model that only writes down sounds reads no question.
        let text = text.unwrap_or_else(|| match sound::only_writes_down(model) {
            true => String::new(),
            false => sound::plain_question("", args.get("language").unwrap_or_default()),
        });
        let system = talk.system.as_deref();
        // Images go before the sounds.
        let sounds = sounds.into_iter().map(|sound| sound.attachment);
        let media: Vec<Attachment> = images.into_iter().chain(sounds).collect();
        let prompt = sound::prompt(model, template.as_ref(), system, &text, &media)?;
        term::begin_generation();
        let result = generate::run_prompt(&mut session, &prompt, &options, print_piece);
        term::end_generation();
        println!();
        report.answer(&result.map_err(|error| error.to_string())?);
        return Ok(());
    }
    // Images without a question are to be described.
    let prompt = match one_shot_prompt(&args)? {
        None if !images.is_empty() => Some(String::new()),
        prompt => prompt,
    };
    match prompt {
        Some(prompt) => {
            let stats = match &template {
                Some(template) => talk.answer(&mut session, template, &prompt, images, &options)?,
                None => complete(&mut session, &prompt, &images, &options)?,
            };
            println!();
            report.answer(&stats);
        }
        None => {
            let template = template.as_ref();
            let mut sight = Sight::new(&args, name);
            let chat_with = (&mut talk, &mut sight);
            chat(&mut session, model, template, chat_with, &options, report)?
        }
    }
    save(&talk, &session)
}

/// A conversation, as it is kept in a file.
#[derive(Default)]
struct Conversation {
    system: Option<String>,
    messages: Vec<Message>,
    /// The messages that a new conversation begins with, from a Modelfile.
    example: Vec<Message>,
    /// The images and sounds of the messages, and what the model said aloud.
    /// The messages' text holds the markers of them.
    media: Vec<Attachment>,
}

impl Conversation {
    /// Adds `prompt`, with `media`, as the next message.
    fn ask(&mut self, prompt: &str, media: Vec<Attachment>) {
        let content = image::place(prompt, &media);
        self.media.extend(media);
        self.messages.push(Message::new(Role::User, content));
    }

    /// Adds the model's answer, with what it thought before. The model's
    /// template decides whether the model sees that again.
    fn reply(&mut self, content: impl Into<String>, reasoning: String) {
        let mut message = Message::new(Role::Assistant, content);
        message.reasoning = reasoning;
        self.messages.push(message);
    }

    /// The messages, after a `system` prompt where there is one.
    fn messages(&self, system: Option<&str>) -> Vec<Message> {
        let system = system.filter(|text| !text.is_empty());
        let system = system.map(|text| Message::new(Role::System, text));
        let messages = system.into_iter().chain(self.messages.iter().cloned());
        messages.collect()
    }

    /// Answers `prompt`, with `images`, as the next message, and keeps
    /// both.
    fn answer(
        &mut self,
        session: &mut Session,
        template: &Format,
        prompt: &str,
        images: Vec<Attachment>,
        options: &Options,
    ) -> Result<Stats, String> {
        self.ask(prompt, images);
        let messages = self.messages(self.system.as_deref());
        let (reply, reasoning, stats) = answer(session, template, &messages, &self.media, options)?;
        self.reply(reply, reasoning);
        Ok(stats)
    }

    fn clear(&mut self, session: &mut Session) {
        self.messages.clone_from(&self.example);
        self.media.clear();
        session.clear();
    }

    /// The media, as a saved conversation keeps it: each one's marker
    /// and pieces, with the rows of its media named by their ids. The rows
    /// themselves are in the context, which is saved with it.
    fn media_json(&self) -> Json {
        let piece = |piece: &Piece| match piece {
            Piece::Markup(text) => Json::object([("markup", Json::string(text))]),
            Piece::Token(token) => Json::object([("token", Json::Number(f64::from(*token)))]),
            Piece::Media(media) => {
                Json::object([("media", Json::string(format!("{:016x}", media.id())))])
            }
            Piece::ImageId => Json::object([("image_id", Json::Bool(true))]),
        };
        let media = self.media.iter().map(|attachment| {
            let pieces = attachment.pieces().iter().map(piece).collect();
            Json::object([
                ("marker", Json::string(attachment.marker())),
                ("pieces", Json::Array(pieces)),
            ])
        });
        Json::Array(media.collect())
    }

    /// Takes back the media of a saved conversation, with the rows that
    /// the context of `session` holds of it. Each gets a marker of its own
    /// again, which takes the old one's place in the messages. An image
    /// whose rows the context no longer holds is left out of the messages.
    fn restore_media(&mut self, saved: &Json, session: &Session) {
        let prompt = session.prompt();
        let held = |id: &str| {
            let id = u64::from_str_radix(id, 16).ok()?;
            let found = prompt.media().iter().find(|placed| placed.media.id() == id);
            found.map(|placed| std::sync::Arc::clone(&placed.media))
        };
        for attachment in saved.as_array().unwrap_or(&[]) {
            let marker = attachment.get("marker").and_then(Json::as_str);
            let marker = marker.unwrap_or("");
            let pieces = attachment.get("pieces").and_then(Json::as_array);
            let pieces = pieces.unwrap_or(&[]);
            let piece = |piece: &Json| {
                let text = |name: &str| piece.get(name).and_then(Json::as_str);
                if let Some(markup) = text("markup") {
                    return Some(Piece::Markup(markup.to_string()));
                }
                if let Some(token) = piece.get("token").and_then(Json::as_usize) {
                    return Some(Piece::Token(u32::try_from(token).ok()?));
                }
                if piece.get("image_id").is_some() {
                    return Some(Piece::ImageId);
                }
                held(text("media")?).map(Piece::Media)
            };
            let pieces: Option<Vec<Piece>> = pieces.iter().map(piece).collect();
            let restored = pieces.map(Attachment::new);
            let new_marker = restored.as_ref().map_or("", Attachment::marker);
            if !marker.is_empty() {
                for message in &mut self.messages {
                    message.content = message.content.replace(marker, new_marker);
                }
            }
            self.media.extend(restored);
        }
    }

    /// Saves the conversation, and the context the model has of it.
    fn save(&self, path: &Path, session: &Session) -> Result<(), String> {
        let messages = self.messages.iter().map(|message| {
            Json::object([
                ("role", Json::string(message.role.name())),
                ("content", Json::string(&message.content)),
                ("reasoning_content", Json::string(&message.reasoning)),
            ])
        });
        let system = self.system.as_ref().map_or(Json::Null, Json::string);
        let note = Json::object([
            ("system", system),
            ("messages", Json::Array(messages.collect())),
            ("images", self.media_json()),
        ]);
        let note = note.to_text().into_bytes();
        // The new file takes the old one's place once it is on the drive.
        let saved = files::replace(path, &mut |mut out| session.save(&mut out, &note));
        match saved {
            Ok(_) => Ok(()),
            Err(error) => Err(format!("{}: {error}", path.display())),
        }
    }

    /// Loads a conversation, and the context the model had of it.
    fn load(path: &Path, session: &mut Session) -> Result<Conversation, String> {
        let error = |error: &dyn std::fmt::Display| format!("{}: {error}", path.display());
        let file = File::open(path).map_err(|problem| error(&problem))?;
        let note = session
            .restore(&mut BufReader::new(file))
            .map_err(|problem| error(&problem))?;
        let note = String::from_utf8_lossy(&note);
        let note = Json::parse(&note).map_err(|problem| error(&problem))?;
        let mut talk = Conversation {
            system: note
                .get("system")
                .and_then(Json::as_str)
                .map(str::to_string),
            ..Conversation::default()
        };
        for message in note.get("messages").and_then(Json::as_array).unwrap_or(&[]) {
            let text = |name: &str| message.get(name).and_then(Json::as_str);
            if let Some((role, content)) = text("role").zip(text("content")) {
                let role = Role::from_name(role).ok_or_else(|| error(&"unknown role"))?;
                let mut message = Message::new(role, content);
                message.reasoning = text("reasoning_content").unwrap_or("").to_string();
                talk.messages.push(message);
            }
        }
        if let Some(images) = note.get("images") {
            talk.restore_media(images, session);
        }
        Ok(talk)
    }
}

/// What to print about each answer.
#[derive(Clone, Copy)]
struct Report {
    /// The speed and context line.
    stats: bool,
}

impl Report {
    fn answer(self, stats: &Stats) {
        if self.stats {
            eprintln!("{}", term::paint("2", &stats_line(stats)));
        }
    }
}

/// The prompt of a one-shot run: from the command line, a file, or a pipe.
/// `None` when the user should be asked interactively.
fn one_shot_prompt(args: &Args) -> Result<Option<String>, String> {
    if let Some(prompt) = given_prompt(args)? {
        return Ok(Some(prompt));
    }
    if !io::stdin().is_terminal() {
        let mut prompt = String::new();
        io::stdin()
            .read_to_string(&mut prompt)
            .map_err(|error| format!("reading the prompt: {error}"))?;
        return Ok(Some(prompt));
    }
    Ok(None)
}

/// The prompt from the command line or from the file it names.
fn given_prompt(args: &Args) -> Result<Option<String>, String> {
    let words = args.rest(1);
    let prompt = match (args.get("file"), args.get("prompt")) {
        (Some(path), _) => {
            let text = std::fs::read_to_string(path);
            Some(text.map_err(|error| format!("{path}: {error}"))?)
        }
        (None, Some(_)) if !words.is_empty() => {
            return Err(format!("there is a second prompt: '{}'", words[0]));
        }
        (None, Some(prompt)) => Some(prompt.to_string()),
        (None, None) => (!words.is_empty()).then(|| words.join(" ")),
    };
    Ok(match args.has("escape") {
        true => prompt.as_deref().map(super::unescape),
        false => prompt,
    })
}

/// Prints a piece of the answer as it arrives. Returns false to stop the
/// generation, after Ctrl+C or when nobody is reading the output any more.
fn print_piece(piece: &str) -> bool {
    let mut out = io::stdout().lock();
    out.write_all(piece.as_bytes())
        .and_then(|()| out.flush())
        .is_ok()
        && !term::interrupted()
}

/// Prints what is said in `sounds`, each on lines of its own. False for a model
/// that did not learn to write sounds down in words of its own, which has to be
/// asked about them.
fn write_down(
    session: &mut Session,
    template: &Format,
    sounds: &[Recording],
    options: &Options,
    report: Report,
) -> Result<bool, String> {
    for sound in sounds {
        let Some(prompt) = sound::dictation_prompt(session.model(), template, sound) else {
            return Ok(false);
        };
        let prompt = prompt.map_err(|error| error.to_string())?;
        term::begin_generation();
        let result = sound::write_down(session, &prompt, options, print_piece);
        term::end_generation();
        println!();
        let (_, stats) = result.map_err(|error| error.to_string())?;
        report.answer(&stats);
    }
    Ok(true)
}

/// Completes a plain text prompt, with `images` where it says or before it.
fn complete(
    session: &mut Session,
    prompt: &str,
    images: &[Attachment],
    options: &Options,
) -> Result<Stats, String> {
    term::begin_generation();
    let result = match images.is_empty() {
        true => generate::run(session, prompt, options, print_piece),
        false => {
            let tokenizer = session.model().tokenizer();
            let prompt = generate::text_prompt(tokenizer, &image::place(prompt, images), images);
            generate::run_prompt(session, &prompt, options, print_piece)
        }
    };
    term::end_generation();
    result.map_err(|error| error.to_string())
}

/// The prompt of a conversation whose messages hold the markers of `media`,
/// without its oldest messages where all of them do not fit, and the options
/// for its answer.
fn fitted(
    session: &Session,
    template: &Format,
    messages: &[Message],
    media: &[Attachment],
    options: &Options,
) -> Result<(Prompt, Options), String> {
    let tokenizer = session.model().tokenizer();
    let (prompt, dropped) = generate::chat_prompt_fitting(
        tokenizer,
        template,
        messages,
        media,
        session.n_ctx(),
        ANSWER_RESERVE,
        options.overflow,
    )
    .map_err(|error| error.to_string())?;
    // In a chat, the start that `middle` keeps is the opening: the system
    // prompt and the first question.
    let mut options = options.clone();
    options.marks = template.marks();
    options.keep = options.keep.or_else(|| {
        let tokens = prompt.tokens();
        Some(generate::opening_places(
            tokenizer, template, messages, media, tokens,
        ))
    });
    if dropped > 0 {
        eprintln!("smallm: the context is full, so the {dropped} oldest messages were left out");
    }
    Ok((prompt, options))
}

/// Answers a conversation whose messages hold the markers of `media`.
/// Returns the answer, what the model thought before it, and how it went.
fn answer(
    session: &mut Session,
    template: &Format,
    messages: &[Message],
    media: &[Attachment],
    options: &Options,
) -> Result<(String, String, Stats), String> {
    let (prompt, mut options) = fitted(session, template, messages, media, options)?;
    // The reasoning of a thinking model is shown faint in a terminal and
    // left out of a file or pipe. The conversation keeps it apart from the
    // reply.
    options.reasoning = true;
    let show_reasoning = term::stdout_is_terminal();
    let (mut reply, mut reasoning) = (String::new(), String::new());
    let mut thinking = false;
    term::begin_generation();
    let result = generate::run_prompt_with(session, &prompt, &options, |piece| {
        if piece.reasoning {
            reasoning.push_str(piece.text);
            if !show_reasoning {
                return !term::interrupted();
            }
            thinking = true;
            return print_piece(&term::faint(piece.text));
        }
        // A blank line between the reasoning and the answer.
        let gap = if std::mem::take(&mut thinking) {
            "\n\n"
        } else {
            ""
        };
        reply.push_str(piece.text);
        print_piece(gap) && print_piece(piece.text)
    });
    term::end_generation();
    let stats = result.map_err(|error| error.to_string())?;
    Ok((reply, reasoning, stats))
}

const CHAT_HELP: &str = "\
Commands:
  /image <file>     show the model an image, a PNG or JPEG file, with the next message
  /clear            forget the conversation
  /system <text>    set the system message and start over
  /save <file>      save the conversation
  /load <file>      go on with a saved one
  /help             show this list
  /exit             leave (Ctrl+D works too)
Start a message with \"\"\" to write several lines, and end it the same way.
Ctrl+C stops an answer.";

/// The interactive chat, and the encoders its images go through.
fn chat(
    session: &mut Session,
    model: &Model,
    template: Option<&Format>,
    (talk, sight): (&mut Conversation, &mut Sight<'_>),
    options: &Options,
    report: Report,
) -> Result<(), String> {
    eprintln!("{}", describe(model));
    match template {
        Some(_) => eprintln!("Type a message, or /help for commands."),
        None => eprintln!(
            "This model has no chat format, so each line you type is completed as plain text."
        ),
    }
    if !talk.messages.is_empty() {
        eprintln!("Going on after {} messages.", talk.messages.len());
    }
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    // The images that go with the next message.
    let mut images: Vec<Attachment> = Vec::new();
    loop {
        eprint!(">>> ");
        let _ = io::stderr().flush();
        let Some(input) = read_message(&mut lines) else {
            break;
        };
        let input = input.trim();
        match input {
            "" => continue,
            "/exit" | "/quit" | "/bye" => break,
            "/help" | "/?" => {
                eprintln!("{CHAT_HELP}");
                continue;
            }
            "/clear" => {
                talk.clear(session);
                images.clear();
                eprintln!("Conversation cleared.");
                continue;
            }
            _ => {}
        }
        if let Some(path) = input.strip_prefix("/image ") {
            match sight.attach(session, path.trim()) {
                Ok(image) => {
                    images.push(image);
                    eprintln!("The image goes with the next message.");
                }
                Err(error) => eprintln!("smallm: {error}"),
            }
            continue;
        }
        if let Some(text) = input.strip_prefix("/system") {
            talk.system = Some(text.trim().to_string()).filter(|text| !text.is_empty());
            talk.clear(session);
            let done = if talk.system.is_some() {
                "set"
            } else {
                "removed"
            };
            eprintln!("System message {done}.");
            continue;
        }
        // A file that cannot be used is no reason to end the chat.
        if let Some(name) = input.strip_prefix("/save ") {
            match talk.save(Path::new(name.trim()), session) {
                Ok(()) => eprintln!("Saved {} messages.", talk.messages.len()),
                Err(error) => eprintln!("smallm: {error}"),
            }
            continue;
        }
        if let Some(name) = input.strip_prefix("/load ") {
            match Conversation::load(Path::new(name.trim()), session) {
                Ok(loaded) => {
                    *talk = loaded;
                    eprintln!("Going on after {} messages.", talk.messages.len());
                }
                Err(error) => eprintln!("smallm: {error}"),
            }
            continue;
        }
        if input.starts_with('/') {
            eprintln!("Unknown command. Type /help for the list.");
            continue;
        }

        let images = std::mem::take(&mut images);
        let stats = match template {
            Some(template) => talk.answer(session, template, input, images, options)?,
            None => complete(session, input, &images, options)?,
        };
        println!();
        report.answer(&stats);
    }
    Ok(())
}

/// Reads one message: a line, or several lines between `"""` marks.
/// `None` at the end of input.
fn read_message(lines: &mut impl Iterator<Item = io::Result<String>>) -> Option<String> {
    let first = lines.next()?.ok()?;
    let Some(rest) = first.trim_start().strip_prefix("\"\"\"") else {
        return Some(first);
    };
    if let Some(single) = rest.strip_suffix("\"\"\"") {
        return Some(single.to_string());
    }
    let mut message = rest.to_string();
    for line in lines {
        let line = line.ok()?;
        message.push('\n');
        match line.strip_suffix("\"\"\"") {
            Some(last) => {
                message.push_str(last);
                break;
            }
            None => message.push_str(&line),
        }
    }
    Some(message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(input: &str) -> Vec<String> {
        let mut lines = input.lines().map(|line| Ok(line.to_string()));
        std::iter::from_fn(|| read_message(&mut lines)).collect()
    }

    #[test]
    fn messages_are_lines_or_quoted_blocks() {
        assert_eq!(read("one\ntwo"), ["one", "two"]);
        assert_eq!(
            read("\"\"\"first\nsecond\nthird\"\"\"\nafter"),
            ["first\nsecond\nthird", "after"]
        );
        assert_eq!(read("\"\"\"inline\"\"\""), ["inline"]);
        assert_eq!(read("\"\"\"\ncode\n\"\"\""), ["\ncode\n"]);
        // An unfinished block ends with the input.
        assert_eq!(read("\"\"\"open\nstill"), ["open\nstill"]);
        assert!(read("").is_empty());
    }

    #[test]
    fn the_prompt_comes_from_words_or_a_file() {
        let parse =
            |words: &[&str]| Args::parse(words.iter().map(|w| w.to_string()), &specs()).unwrap();
        let args = parse(&["model", "What", "is", "this?"]);
        assert_eq!(
            one_shot_prompt(&args).unwrap().as_deref(),
            Some("What is this?")
        );
        let args = parse(&["model", "-p", "- 1 is"]);
        assert_eq!(one_shot_prompt(&args).unwrap().as_deref(), Some("- 1 is"));
        assert!(one_shot_prompt(&parse(&["model", "Why?", "-p", "What?"])).is_err());
        // As llama.cpp takes it, with what a shell makes awkward to type.
        let args = parse(&["-e", "-m", "model", "-n", "8", "-p", r"One.\nTwo\'s."]);
        let prompt = one_shot_prompt(&args).unwrap();
        assert_eq!(prompt.as_deref(), Some("One.\nTwo's."));
        assert_eq!(args.positional(0), Some("model"));

        let path = std::env::temp_dir().join(format!("smallm-prompt-{}", std::process::id()));
        std::fs::write(&path, "from a file").unwrap();
        let args = parse(&["model", "-f", path.to_str().unwrap()]);
        assert_eq!(
            one_shot_prompt(&args).unwrap().as_deref(),
            Some("from a file")
        );
        std::fs::remove_file(&path).unwrap();
        assert!(one_shot_prompt(&parse(&["model", "-f", "/nonexistent/prompt"])).is_err());
    }

    #[test]
    fn every_option_has_a_unique_name() {
        let specs = specs();
        for (index, spec) in specs.iter().enumerate() {
            for other in &specs[index + 1..] {
                assert_ne!(spec.long, other.long);
                assert!(
                    spec.short.is_none() || spec.short != other.short,
                    "-{:?}",
                    spec.short
                );
            }
        }
        assert!(help().contains("--max-tokens"));
    }
}
