//! Sounds that a model hears.
//!
//! | Method | Path                       | Purpose                        |
//! |--------|----------------------------|--------------------------------|
//! | POST   | `/v1/audio/transcriptions` | Writes down what a sound says. |
//!
//! A model that hears is served with its encoders, `--mmproj`. Sounds come
//! as files in a form to `/v1/audio/transcriptions`, and as `input_audio`
//! parts of the messages of `/v1/chat/completions`. Models that speak are in
//! `speech.rs`.

use std::time::{Duration, Instant};

use smallm::audio::wav::{self, Sound};
use smallm::chat::{Format, Message, Role, Thinking};
use smallm::generate::{self, Options, Stats};
use smallm::json::Json;
use smallm::media::{Attachment, Kind, Projector, Scribe};

use super::api::{Server, send_error, send_json};
use super::form;
use super::http::{self, Client, Request};
use super::pool::Pool;
use super::response::error_json;
use crate::commands::sound::{self, Recording, Transcript};

/// How a model writes a sound down.
enum Way<'a> {
    /// While it hears it, told the language where it can be.
    Live(&'a Projector, Sound, String),
    /// Asked for that, with the sound in the question.
    Asked(&'a Format, Recording),
}

/// The tokens that a transcript took, as OpenAI's API counts them.
pub(super) fn transcript_usage(stats: &Stats) -> Json {
    let (read, wrote) = (stats.prompt_tokens, stats.generated_tokens);
    usage(read, stats.reused_tokens, wrote)
}

/// The same for a model that read `read` tokens, `cached` of which it knew
/// before, and wrote `wrote`.
fn usage(read: usize, cached: usize, wrote: usize) -> Json {
    let number = |number: usize| Json::Number(number as f64);
    let cached = [("cached_tokens", number(cached))];
    Json::object([
        ("type", Json::string("tokens")),
        ("input_tokens", number(read)),
        ("output_tokens", number(wrote)),
        ("total_tokens", number(read + wrote)),
        ("input_tokens_details", Json::object(cached)),
    ])
}

impl Server {
    /// The attachments of sounds, made by the model's encoders. Sounds whose
    /// rows would not fit in a context of `n_ctx` are refused before the
    /// work, since anyone may send a long one.
    pub(super) fn hear(&self, sounds: &[Sound], n_ctx: usize) -> Result<Vec<Attachment>, String> {
        if sounds.is_empty() {
            return Ok(Vec::new());
        }
        let projector = self.encoders.as_ref().filter(|p| p.reads(Kind::Sound));
        let projector = projector.ok_or(
            "this model does not hear sounds. Serve it with its encoders, an mmproj file (--mmproj)",
        )?;
        sound::fits(projector, sounds, n_ctx)?;
        let attach = |sound: &Sound| sound::attach(projector, sound, &self.model);
        sounds.iter().map(attach).collect()
    }

    /// Handles `/v1/audio/transcriptions` in OpenAI's shape: a form with the
    /// sound as `file`, a WAV file or 16-bit samples at 24 kHz in a file
    /// named `.pcm`, and maybe `prompt`, `language`, `temperature`,
    /// `max_tokens`, `response_format`, `json` for `{"text": ...}` or `text`,
    /// and `stream`, for the text as it is written.
    pub(super) fn transcription(
        &self,
        request: &Request,
        out: &mut impl Client,
    ) -> std::io::Result<()> {
        let Some(pool) = &self.pool else {
            return send_error(out, 400, "this model does not write down sounds");
        };
        let fields = match form::read(request) {
            Ok(fields) => fields,
            Err(message) => return send_error(out, 400, &message),
        };
        let field = |name: &str| form::text(&fields, name);
        let Some(file) = fields.iter().find(|field| field.name == "file") else {
            return send_error(out, 400, "the form has no 'file'");
        };
        let raw = match field("response_format").as_deref() {
            None | Some("json") => false,
            Some("text") => true,
            Some(_) => return send_error(out, 400, "'response_format' is 'json' or 'text'"),
        };
        let name = file.filename.as_deref().unwrap_or_default();
        let sound = match wav::read_named(&file.bytes, name) {
            Ok(sound) => sound,
            Err(error) => return send_error(out, 400, &error.to_string()),
        };
        let language = field("language").unwrap_or_default();
        let hint = field("prompt").unwrap_or_default();
        let way = match self.way(pool, sound, language, hint) {
            Ok(way) => way,
            Err(message) => return send_error(out, 400, &message),
        };
        let temperature = field("temperature").and_then(|t| t.parse().ok());
        let mut options = self.dictation_options(pool, temperature);
        if let Some(most) = field("max_tokens").and_then(|most| most.parse().ok()) {
            options.max_tokens = most;
        }
        let streams = field("stream").as_deref() == Some("true");
        // The stream begins with the first words, so that what goes wrong
        // before is answered with an error.
        let mut begun = false;
        let mut outcome = Ok(());
        let on_text = |text: &str| {
            if streams && !text.is_empty() && outcome.is_ok() {
                let start = match begun {
                    true => Ok(()),
                    false => http::start_events(out),
                };
                begun = true;
                let kind = Json::string("transcript.text.delta");
                let event = Json::object([("type", kind), ("delta", Json::string(text))]);
                outcome = start.and_then(|()| http::send_event(out, &event.to_text()));
            }
            outcome.is_ok() && !out.gone()
        };
        let name = format!("transcription-{}", self.unique_id());
        let written = match &way {
            Way::Live(projector, sound, language) => {
                self.write_live(&name, (pool, projector), (sound, language), on_text)
            }
            Way::Asked(format, recording) => {
                let written = self.write_down((pool, format), recording, &options, on_text);
                written.map(|(text, stats)| {
                    self.log(&name, &stats);
                    (text, transcript_usage(&stats))
                })
            }
        };
        outcome?;
        let (text, usage) = match written {
            Ok(written) => written,
            Err(error) if begun => {
                return http::send_event(out, &error_json(&error.to_string()).to_text());
            }
            Err(error) => return send_error(out, 400, &error.to_string()),
        };
        let text = text.trim();
        if raw && !streams {
            return http::respond(out, 200, "text/plain; charset=utf-8", text.as_bytes());
        }
        let usage = ("usage", usage);
        if !streams {
            return send_json(
                out,
                200,
                &Json::object([("text", Json::string(text)), usage]),
            );
        }
        if !begun {
            http::start_events(out)?;
        }
        let kind = Json::string("transcript.text.done");
        let event = Json::object([("type", kind), ("text", Json::string(text)), usage]);
        http::send_event(out, &event.to_text())?;
        http::send_event(out, "[DONE]")
    }

    /// The contexts and the encoder of a model that writes sounds down while it
    /// hears them. One that can do other things with them too does so only if
    /// it is `wanted`.
    pub(super) fn live(&self, wanted: bool) -> Option<(&Pool, &Projector)> {
        let (pool, projector) = (self.pool.as_ref()?, self.encoders.as_deref()?);
        let does = Scribe::knows(&self.model, projector) && (wanted || self.only_writes_down());
        does.then_some((pool, projector))
    }

    /// Whether that is all the model does.
    pub(super) fn only_writes_down(&self) -> bool {
        sound::only_writes_down(&self.model)
    }

    /// How the model writes down `sound`. One that can be asked for that, and
    /// told the language, writes live only what is too long for its context.
    fn way(
        &self,
        pool: &Pool,
        sound: Sound,
        language: String,
        hint: String,
    ) -> Result<Way<'_>, String> {
        if let Some((_, projector)) = self.live(true) {
            let sounds = std::slice::from_ref(&sound);
            let fits = || sound::fits(projector, sounds, pool.n_ctx()).is_ok();
            if self.only_writes_down() || !fits() {
                return Ok(Way::Live(projector, sound, language));
            }
        }
        let format = self.template.as_ref();
        let format = format.ok_or("this model does not write down sounds")?;
        let recording = Recording {
            seconds: sound.seconds(),
            attachment: self.hear(&[sound], pool.n_ctx())?.remove(0),
            language,
            hint,
        };
        Ok(Way::Asked(format, recording))
    }

    /// Has the model write down `sound`, in `language`, while it hears it, in a
    /// context of `pool`. `on_text` gets the transcript as it is written, and
    /// says whether to go on. Returns all of it and what it took. `name` is for
    /// the terminal.
    fn write_live(
        &self,
        name: &str,
        (pool, projector): (&Pool, &Projector),
        (sound, language): (&Sound, &str),
        mut on_text: impl FnMut(&str) -> bool,
    ) -> smallm::Result<(String, Json)> {
        let mut scribe = Scribe::new(&self.model, projector)?;
        scribe.set_language(sound::language_code(language))?;
        let mut session = pool.take(&[], None);
        session.clear();
        let begun = Instant::now();
        let mut transcript = Transcript::default();
        let mut reader = |text: &str| on_text(transcript.add(text));
        let written = scribe.write_down(&mut session, sound, &mut reader);
        // Nobody goes on from what it heard.
        session.clear();
        self.log_scribe(name, sound.seconds(), &scribe, begun.elapsed());
        written?;
        let usage = usage(scribe.rows(), 0, scribe.tokens());
        Ok((transcript.as_str().to_string(), usage))
    }

    /// Notes that `scribe` took `time` to write down `seconds` of sound, on the
    /// terminal and for `/metrics`. It reads and writes at once.
    pub(super) fn log_scribe(&self, name: &str, seconds: f64, scribe: &Scribe, time: Duration) {
        let took = time.as_secs_f64();
        eprintln!("{name}: {seconds:.2} s of sound written down in {took:.2} s");
        self.count(scribe.rows(), Duration::ZERO, scribe.tokens(), time);
    }

    /// How the words of a transcript are chosen: the most likely ones, unless
    /// a request sets a `temperature`, as with OpenAI's models.
    pub(super) fn dictation_options(&self, pool: &Pool, temperature: Option<f32>) -> Options {
        let mut sampler = self.sampler.clone();
        sampler.temperature = temperature.unwrap_or(0.0);
        sampler.seed = self.any_seed();
        Options {
            max_tokens: pool.n_ctx(),
            sampler,
            reasoning: true,
            ..Options::default()
        }
    }

    /// Has the model write down a recording, in a context of `pool`. It is
    /// asked in the words it learned for that, or else as llama.cpp's server
    /// asks: the question, then the sound. `on_text` gets the transcript as it
    /// is written, and says whether to go on.
    pub(super) fn write_down(
        &self,
        (pool, format): (&Pool, &Format),
        recording: &Recording,
        options: &Options,
        on_text: impl FnMut(&str) -> bool,
    ) -> smallm::Result<(String, Stats)> {
        let own = sound::dictation_prompt(&self.model, format, recording);
        let prompt = own.unwrap_or_else(|| {
            let mut question = sound::plain_question(&recording.hint, &recording.language);
            question.push_str(recording.attachment.marker());
            let messages = [Message::new(Role::User, question)];
            let format = format.clone().with_thinking(Thinking::Off);
            let attachments = std::slice::from_ref(&recording.attachment);
            generate::chat_prompt(self.model.tokenizer(), &format, &messages, attachments)
        })?;
        if prompt.len() >= pool.n_ctx() {
            let message = "the prompt does not fit in the context window";
            return Err(smallm::Error::invalid(message));
        }
        let mut options = options.clone();
        options.marks = format.marks();
        let mut session = pool.take(prompt.tokens(), None);
        sound::write_down(&mut session, &prompt, &options, on_text)
    }
}
