//! What a session does with the events of its client: a conversation by turns,
//! or the writing down of sounds.
//!
//! The client sends sound or text, and asks for an answer. The conversation so
//! far makes the prompt of each answer, which takes a context of the server's
//! for as long as it is written. So a client that says nothing holds none, and
//! one that goes on finds what the model has read of it, unless another took
//! the context meanwhile.
//!
//! With turn detection ([`Intake`]) the end of a turn does what a commit and
//! `response.create` do otherwise. While an answer is written, the sound that
//! comes in is listened to after every token, so that the answer ends when
//! someone speaks up. The client says how much of it was heard by then.

use std::io::Write;
use std::time::Duration;

use smallm::audio::wav::{self, Sound};
use smallm::chat::{Format, Message, Role, ToolCall};
use smallm::generate::{self, Overflow};
use smallm::json::Json;
use smallm::media::{Attachment, File, Kind as MediaKind, Piece, Projector};
use smallm::model::Prompt;
use smallm::request::{Input, Job, Kind};
use smallm::speech::Voice;

use super::super::api::Server;
use super::super::audio::transcript_usage;
use super::super::pool::Pool;
use super::super::response::{object, to_base64};
use super::super::speech::Speaking;
use super::answer::{Answer, Usage, call_item, item};
use super::events::{Event, Fault, Mail, Outbox, samples};
use super::intake::Intake;
use super::settings::{Output, Purpose, Settings};
use crate::commands::sound::Recording;

/// The samples a second of the sound that comes in, unless the client says
/// otherwise. llama.cpp's server expects this rate, which is that of nearly
/// every encoder. OpenAI's has no other than 24 kHz, and its clients say so.
const RATE: u32 = 16_000;

/// The voice of the one model that answers aloud, LFM3-Omni. It has a second
/// one for reading a text, and none but this in a conversation, as
/// `src/speech/reply.rs` of the engine explains.
const VOICE: &str = "female";

/// The least and the most room that is kept in the context for an answer. One
/// in speech takes twelve tokens and more a second.
const ROOM: std::ops::RangeInclusive<usize> = 256..=1024;

/// The bytes of text that are taken for a token at least, when all that counts
/// is whether a message could ever fit in the context. Most are shorter.
const LONGEST: usize = 16;

/// A session, and the conversation in it.
pub struct Talk<'a, W> {
    server: &'a Server,
    pool: &'a Pool,
    format: &'a Format,
    /// The voice of a model that answers in speech.
    voice: Option<&'a Voice>,
    mail: &'a Mail,
    out: &'a Outbox<'a, W>,
    id: String,
    settings: Settings,
    /// The sound that came in and is no message yet.
    intake: Intake,
    /// The messages, one for each item, whose texts have the markers of `media`.
    messages: Vec<Message>,
    media: Vec<Attachment>,
    /// The spoken answers, which the client may shorten.
    spoken: Vec<Spoken>,
    /// The name of the last item.
    last: Option<String>,
    /// Whether there is anything to answer.
    asked: bool,
}

/// An answer in speech: the name of its item, and the marker of what was said.
struct Spoken {
    item: String,
    marker: String,
}

impl<'a, W: Write> Talk<'a, W> {
    /// A session for `purpose`, if the model can hold one.
    pub fn new(
        server: &'a Server,
        purpose: Purpose,
        mail: &'a Mail,
        out: &'a Outbox<'a, W>,
    ) -> Result<Talk<'a, W>, String> {
        let (Some(pool), Some(format)) = (&server.pool, &server.template) else {
            return Err(format!("{} does not support realtime", server.model_id));
        };
        if purpose == Purpose::Dictation && !server.reads(MediaKind::Sound) {
            let model = &server.model_id;
            return Err(format!("{model} does not support realtime transcription"));
        }
        let mut settings = Settings::new(purpose, RATE);
        settings.instructions = server.system().unwrap_or_default().to_string();
        Ok(Talk {
            server,
            pool,
            format,
            voice: server.speaking.as_ref().and_then(Speaking::partner),
            mail,
            out,
            id: out.id("sess"),
            settings,
            intake: Intake::new(RATE),
            messages: Vec::new(),
            media: Vec::new(),
            spoken: Vec::new(),
            last: None,
            asked: false,
        })
    }

    /// Answers the client's events until it leaves.
    pub fn run(&mut self) {
        self.show("session.created");
        while let Some(letter) = self.mail.next() {
            let result = match letter.event {
                Event::Sound(samples) => self.listen(samples, letter.number),
                // What it was meant for has ended by now.
                Event::Cancel => Ok(()),
                Event::Other(kind, body) => self.handle(&kind, &body, letter.number),
            };
            if let Err(fault) = result {
                self.out.error(&fault, letter.name.as_deref());
            }
            self.take_turns();
        }
    }

    /// Sends the session as it is now, in an event of `kind`.
    fn show(&self, kind: &str) {
        let sound = self.voice.map(|voice| (voice.rate(), VOICE));
        let session = self
            .settings
            .to_json(&self.id, &self.server.model_id, sound);
        self.out.send(kind, [("session", session)]);
    }

    fn handle(&mut self, kind: &str, body: &Json, number: u64) -> Result<(), Fault> {
        let result = match kind {
            "session.update" | "transcription_session.update" => self.update(body),
            "input_audio_buffer.commit" => self.commit(number),
            "input_audio_buffer.clear" => {
                self.intake.clear();
                self.out.send("input_audio_buffer.cleared", []);
                Ok(())
            }
            "conversation.item.create" => self.add(body),
            "conversation.item.truncate" => self.shorten(body),
            "response.create" => self.respond(body, number),
            other => return Err(format!("unknown event type: {other}").into()),
        };
        result.map_err(|fault| Fault::new(fault.kind, format!("{kind}: {}", fault.message)))
    }

    /// Takes new settings.
    fn update(&mut self, body: &Json) -> Result<(), Fault> {
        let change = body.get("session").ok_or("session must be an object")?;
        let mut settings = self.settings.clone();
        let begun = self.last.is_some() || !self.intake.is_empty();
        settings.update(change, begun)?;
        if settings.rate != self.settings.rate && !self.intake.is_empty() {
            let message = "the rate of the sound cannot change in the middle of it. Commit it or \
                           clear it first";
            return Err(message.into());
        }
        self.check(&settings)?;
        self.intake.set(&settings);
        self.settings = settings;
        self.show("session.updated");
        Ok(())
    }

    /// Whether the model can answer as `settings` say.
    fn check(&self, settings: &Settings) -> Result<(), Fault> {
        let silent = self.voice.is_none();
        if silent && matches!(settings.output, Output::Sound | Output::Both) {
            return Err("the model cannot generate audio".into());
        }
        self.voice(settings)?;
        Ok(())
    }

    /// The voice of the model, set to speak the language of `settings`.
    fn voice(&self, settings: &Settings) -> Result<Option<Voice>, Fault> {
        let Some(mut voice) = self.voice.cloned() else {
            return Ok(None);
        };
        if let Some(language) = &settings.language {
            voice.set_language(language)?;
        }
        Ok(Some(voice))
    }

    /// Adds to the sound of the next message. One that could never be read is
    /// refused as it comes, so that it does not fill the memory. A turn that
    /// the server finds ends before it is as long.
    fn listen(&mut self, samples: Vec<f32>, number: u64) -> Result<(), Fault> {
        let kind = "input_audio_buffer.append";
        let ears = self.ears();
        let ears = ears.ok_or_else(|| format!("{kind}: the model does not hear sounds"))?;
        let count = samples.len();
        self.intake.hear(samples, number);
        if self.settings.detection.is_some() {
            return Ok(());
        }
        if let Err(message) = ears.fits([self.intake.sound()], self.pool.n_ctx()) {
            self.intake.undo(count);
            return Err(format!("{kind}: {message}").into());
        }
        Ok(())
    }

    /// The encoder of sounds, if the model hears.
    fn ears(&self) -> Option<&'a Projector> {
        let encoders = self.server.encoders.as_deref();
        encoders.filter(|encoders| encoders.reads(MediaKind::Sound))
    }

    /// Makes a message of each turn that is over, and answers it if the client
    /// wants that. Someone who goes on by then is heard out first, and gets one
    /// answer to all of it.
    fn take_turns(&mut self) {
        let detection = self.settings.detection;
        let answers =
            self.settings.purpose == Purpose::Talk && detection.is_some_and(|d| d.answers);
        while !self.mail.is_over() {
            let Some((name, sound)) = self.intake.next_turn(self.out) else {
                if !self.is_long() {
                    return;
                }
                self.intake.break_off();
                continue;
            };
            let number = self.intake.number();
            let mut result = self.add_sound(name, sound, number);
            if result.is_ok() && answers && !self.intake.is_interrupted(self.mail, self.out) {
                result = self.respond(&Json::Null, number);
            }
            if let Err(fault) = result {
                self.out.error(&fault, None);
            }
        }
    }

    /// Whether someone speaks for so long that there is just room left in the
    /// context for what goes before and after it.
    fn is_long(&self) -> bool {
        let fits = |ears: &Projector| ears.fits([self.intake.sound()], self.pool.n_ctx() / 2);
        self.intake.is_speaking() && self.ears().is_some_and(|ears| fits(ears).is_err())
    }

    /// Makes a message of the sound so far, or writes it down.
    fn commit(&mut self, number: u64) -> Result<(), Fault> {
        match self.intake.take(self.out) {
            Some((name, sound)) => self.add_sound(name, sound, number),
            None => {
                let kind = "input_audio_buffer_commit_empty";
                Err(Fault::new(kind, "the buffer is empty"))
            }
        }
    }

    /// Makes the message `name` of `sound`, or writes it down. The event
    /// `number` asked for that.
    fn add_sound(&mut self, name: String, sound: Sound, number: u64) -> Result<(), Fault> {
        let seconds = sound.seconds();
        let heard = [File::Sound(sound)];
        let heard = self.server.attachments(&heard, self.pool.n_ctx())?;
        let content = vec![Json::object([("type", Json::string("input_audio"))])];
        let previous = self.last.replace(name.clone());
        let committed = [
            ("previous_item_id", or_null(previous.as_deref())),
            ("item_id", Json::string(&name)),
        ];
        self.out.send("input_audio_buffer.committed", committed);
        let members = [
            ("role", Json::string("user")),
            ("content", Json::Array(content)),
        ];
        let shown = item(&name, "message", "completed", members);
        self.show_item(previous.as_deref(), shown);
        match self.settings.purpose {
            Purpose::Talk => {
                let marker = heard[0].marker().to_string();
                self.media.extend(heard);
                self.say(marker);
            }
            Purpose::Dictation => {
                let recordings = heard.into_iter().map(|attachment| Recording {
                    attachment,
                    seconds,
                    language: self.settings.spoken.clone(),
                    hint: self.settings.hint.clone(),
                });
                recordings.for_each(|recording| self.write_down(&name, &recording, number));
            }
        }
        Ok(())
    }

    /// Writes down the sound of the item `name`, and sends the text as it is
    /// written.
    fn write_down(&self, name: &str, recording: &Recording, number: u64) {
        let event = |kind: &str, rest: &[(&'static str, Json)]| {
            let place = [
                ("item_id", Json::string(name)),
                ("content_index", Json::Number(0.0)),
            ];
            let kind = format!("conversation.item.input_audio_transcription.{kind}");
            self.out
                .send(&kind, place.into_iter().chain(rest.iter().cloned()))
        };
        let mut options = self.server.dictation_options(self.pool, None);
        if let Some(most) = self.settings.most {
            options.max_tokens = most;
        }
        let pool = (self.pool, self.format);
        let written = self.server.write_down(pool, recording, &options, |text| {
            let open = text.is_empty() || event("delta", &[("delta", Json::string(text))]);
            open && !self.mail.is_canceled(number)
        });
        match written {
            Ok((text, stats)) => {
                self.server.log(&self.out.id("transcription"), &stats);
                let text = Json::string(text.trim());
                let usage = ("usage", transcript_usage(&stats));
                event("completed", &[("transcript", text), usage]);
            }
            Err(error) => {
                let fault = Fault::new("server_error", error.to_string());
                event("failed", &[("error", fault.to_json(None))]);
            }
        }
    }

    /// Adds what the user said: a text, or the marker of a sound.
    fn say(&mut self, text: String) {
        self.asked = true;
        self.push(Message::new(Role::User, text));
    }

    /// Adds a message, and forgets those that have no room beside the newer
    /// ones. A client may send sound for days and never ask for an answer.
    fn push(&mut self, message: Message) {
        self.messages.push(message);
        let mut places = 0;
        let newest = self.messages.iter().rev().take_while(|message| {
            places += self.least(message);
            places <= self.pool.n_ctx()
        });
        let kept = newest.count().max(1);
        self.forget(self.messages.len() - kept);
    }

    /// About the least room that `message` takes of a context, in tokens.
    fn least(&self, message: &Message) -> usize {
        let of_message = |media: &&Attachment| message.content.contains(media.marker());
        let pieces = self
            .media
            .iter()
            .filter(of_message)
            .flat_map(|m| m.pieces());
        let rows = pieces.map(|piece| match piece {
            Piece::Media(media) => media.len(),
            _ => 0,
        });
        let calls = message.tool_calls.iter().map(|call| call.arguments.len());
        rows.sum::<usize>() + (message.content.len() + calls.sum::<usize>()) / LONGEST
    }

    /// Forgets the oldest `count` messages, with their sounds and images.
    fn forget(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        self.messages.drain(..count);
        // Nothing answers a question that is gone.
        let user = self.messages.iter().position(|m| m.role == Role::User);
        self.messages.drain(..user.unwrap_or_default());
        self.drop_media();
    }

    /// Drops the sounds and images that no message has any more.
    fn drop_media(&mut self) {
        let messages = &self.messages;
        let is_there = |marker: &str| messages.iter().any(|m| m.content.contains(marker));
        self.media.retain(|media| is_there(media.marker()));
        self.spoken.retain(|spoken| is_there(&spoken.marker));
    }

    /// Takes back what of a spoken answer was not heard, since someone spoke up
    /// and the client stopped playing it (`conversation.item.truncate`).
    fn shorten(&mut self, body: &Json) -> Result<(), Fault> {
        let item = body.get("item_id").and_then(Json::as_str);
        let item = item.ok_or("item_id is missing")?;
        let end = body.get("audio_end_ms").and_then(Json::as_usize);
        let end = end.ok_or("audio_end_ms must be a number of milliseconds")?;
        let unknown = || format!("{item} is no spoken answer of this conversation");
        let mut spoken = self.spoken.iter_mut();
        let spoken = spoken.find(|spoken| spoken.item == item);
        let spoken = spoken.ok_or_else(unknown)?;
        let said = self
            .media
            .iter()
            .find(|said| said.marker() == spoken.marker);
        let message = (self.messages.iter()).position(|message| message.content == spoken.marker);
        let message = message.ok_or_else(unknown)?;
        let (said, voice) = said.zip(self.voice).ok_or_else(unknown)?;
        let heard = voice.heard(said, Duration::from_millis(end as u64));
        let heard = heard.ok_or("audio_end_ms is after the end of the audio")?;
        if !heard.pieces().is_empty() {
            spoken.marker = heard.marker().to_string();
            self.messages[message].content = spoken.marker.clone();
            self.media.push(heard);
        } else if self.messages[message].tool_calls.is_empty() {
            // An answer that nobody heard is none.
            self.messages.remove(message);
            let last = self.messages.last().map(|message| message.role);
            self.asked |= last == Some(Role::User);
        } else {
            self.messages[message].content.clear();
        }
        self.drop_media();
        let place = body.get("content_index").cloned();
        let members = [
            ("item_id", Json::string(item)),
            ("content_index", place.unwrap_or(Json::Number(0.0))),
            ("audio_end_ms", Json::Number(end as f64)),
        ];
        self.out.send("conversation.item.truncated", members);
        Ok(())
    }

    /// The conversation as templates take it: what the user said before an
    /// answer is one message, since many models know no other than one of
    /// theirs for one of the user's. Returns of how many messages each is made,
    /// too.
    fn turns(&self) -> (Vec<Message>, Vec<usize>) {
        let is_mark = |text: &str| {
            let mut media = self.media.iter();
            media.any(|media| text.ends_with(media.marker()))
        };
        let (mut turns, mut sizes) = (Vec::<Message>::new(), Vec::new());
        for message in &self.messages {
            match (turns.last_mut(), sizes.last_mut()) {
                (Some(turn), Some(size))
                    if turn.role == Role::User && message.role == Role::User =>
                {
                    if !is_mark(&turn.content) && !is_mark(&message.content) {
                        turn.content.push('\n');
                    }
                    turn.content.push_str(&message.content);
                    *size += 1;
                }
                _ => {
                    turns.push(message.clone());
                    sizes.push(1);
                }
            }
        }
        (turns, sizes)
    }

    /// Tells the client of an item that is part of the conversation now.
    fn show_item(&self, previous: Option<&str>, item: Json) {
        for kind in ["conversation.item.added", "conversation.item.done"] {
            let members = [
                ("previous_item_id", or_null(previous)),
                ("item", item.clone()),
            ];
            self.out.send(kind, members);
        }
    }

    /// Adds an item that the client made: a message, or what a tool gave. A
    /// client that goes on with an old conversation can add the model's part
    /// of it too.
    fn add(&mut self, body: &Json) -> Result<(), Fault> {
        if self.settings.purpose == Purpose::Dictation {
            return Err("not supported in a transcription session".into());
        }
        let given = body.get("item").ok_or("item must be an object")?;
        let text = |name: &str| given.get(name).and_then(Json::as_str).unwrap_or_default();
        let place = body.get("previous_item_id").and_then(Json::as_str);
        if place.is_some_and(|place| Some(place) != self.last.as_deref()) {
            return Err("an item can only be added at the end of the conversation".into());
        }
        let name = match text("id") {
            "" => self.out.id("item"),
            name => name.to_string(),
        };
        let role = text("role");
        let shown = match text("type") {
            "function_call_output" => {
                let output = given.get("output").ok_or("output is missing")?;
                let output = match output {
                    Json::String(text) => text.clone(),
                    other => other.to_text(),
                };
                self.add_result(text("call_id"), &output)?;
                let members = [
                    ("call_id", Json::string(text("call_id"))),
                    ("output", Json::string(output)),
                ];
                item(&name, "function_call_output", "completed", members)
            }
            "function_call" => {
                let call = ToolCall {
                    id: text("call_id").to_string(),
                    name: text("name").to_string(),
                    arguments: text("arguments").to_string(),
                };
                let shown = call_item(&name, &call, "completed", true);
                // The calls of an answer belong to its message.
                match self.messages.last() {
                    Some(last) if last.role == Role::Assistant => {
                        if self.least(last) > self.pool.n_ctx() {
                            return Err("the calls do not fit in the context".into());
                        }
                        self.messages
                            .last_mut()
                            .expect("it is there")
                            .tool_calls
                            .push(call);
                    }
                    _ => {
                        let mut message = Message::new(Role::Assistant, "");
                        message.tool_calls.push(call);
                        self.push(message);
                    }
                }
                shown
            }
            "message" | "" if role == "user" || role == "assistant" => {
                let parts = given.get("content").and_then(Json::as_array);
                let parts = parts.unwrap_or_default();
                let (content, media) = self.read(parts)?;
                self.media.extend(media);
                match role {
                    "user" => self.say(content),
                    _ => self.push(Message::new(Role::Assistant, content)),
                }
                // Its sounds and images do not go back.
                let shown = parts.iter().map(|part| {
                    let kept = ["type", "text", "transcript"].into_iter();
                    object(kept.filter_map(|name| Some((name, part.get(name)?.clone()))))
                });
                let members = [
                    ("role", Json::string(role)),
                    ("content", Json::Array(shown.collect())),
                ];
                item(&name, "message", "completed", members)
            }
            _ => {
                let message = "only messages of the user and the assistant, function calls and \
                               their outputs are supported";
                return Err(message.into());
            }
        };
        let previous = self.last.replace(name);
        self.show_item(previous.as_deref(), shown);
        Ok(())
    }

    /// Adds what the call `id` of a tool gave.
    fn add_result(&mut self, id: &str, output: &str) -> Result<(), Fault> {
        let calls = self.messages.iter().rev().flat_map(|m| &m.tool_calls);
        let call = calls.into_iter().find(|call| call.id == id);
        let call = call.ok_or("a function call output must follow the response that called it")?;
        let mut result = Message::new(Role::Tool, output);
        result.tool_call_id = call.id.clone();
        result.name = call.name.clone();
        self.push(result);
        self.asked = true;
        Ok(())
    }

    /// The text of the parts of a message, with the markers of its sounds and
    /// images, which are read as those of a chat are.
    fn read(&self, parts: &[Json]) -> Result<(String, Vec<Attachment>), Fault> {
        let mut chat = Vec::with_capacity(parts.len());
        for part in parts {
            let text = |name: &str| part.get(name).and_then(Json::as_str);
            chat.push(match text("type").unwrap_or_default() {
                "input_text" | "output_text" | "output_audio" => {
                    let text = text("text").or(text("transcript"));
                    let text = text.ok_or("a part of the content has no text")?;
                    Json::object([("type", Json::string("text")), ("text", Json::string(text))])
                }
                "input_audio" => {
                    let samples = text("audio").and_then(samples);
                    let samples = samples.ok_or("invalid base64 audio")?;
                    let sound = wav::write_channels(&samples, self.settings.rate, 1);
                    let sound = Json::object([("data", Json::string(to_base64(&sound)))]);
                    Json::object([
                        ("type", Json::string("input_audio")),
                        ("input_audio", sound),
                    ])
                }
                "input_image" => {
                    let url = text("image_url").unwrap_or_default();
                    let url = Json::object([("url", Json::string(url))]);
                    Json::object([("type", Json::string("image_url")), ("image_url", url)])
                }
                other => return Err(format!("unsupported content type: {other}").into()),
            });
        }
        if chat.is_empty() {
            return Err("the message has no content".into());
        }
        let message = Json::object([
            ("role", Json::string("user")),
            ("content", Json::Array(chat)),
        ]);
        let body = Json::object([("messages", Json::Array(vec![message]))]);
        let mut job = Job::from_json(&body, Kind::Chat, &self.server.sampler, None)?;
        let media = self.server.attachments(&job.files, self.pool.n_ctx())?;
        job.place(&media)?;
        let Input::Chat(messages) = job.input else {
            unreachable!("a chat was read");
        };
        let content = messages.into_iter().map(|message| message.content);
        Ok((content.collect(), media))
    }

    /// Answers the conversation.
    fn respond(&mut self, body: &Json, number: u64) -> Result<(), Fault> {
        if self.settings.purpose == Purpose::Dictation {
            return Err("not supported in a transcription session".into());
        }
        let own = body.get("response").unwrap_or(&Json::Null);
        if own.get("input").is_some() {
            return Err("a response to an input of its own is not supported".into());
        }
        let mut settings = self.settings.clone();
        settings.update_answers(own)?;
        self.check(&settings)?;
        // What was said last may not be committed. A turn that the server
        // listens for is once it is over.
        if settings.detection.is_none() && !self.intake.is_empty() {
            self.commit(number)?;
        }
        if !self.asked {
            let kind = "conversation_empty";
            return Err(Fault::new(kind, "commit audio or create a message first"));
        }
        let voice = self.voice(&settings)?;
        let (job, prompt) = self.prompt(&settings, voice.as_ref())?;

        let mut answer = Answer::begin(self.out, settings.output, own.get("metadata"));
        let mut session = self.pool.take(prompt.tokens(), None);
        let form = settings.output.form();
        // An answer on the side is no part of the conversation.
        let aside = own.get("conversation").and_then(Json::as_str) == Some("none");
        let (intake, mail, out) = (&mut self.intake, self.mail, self.out);
        let on_piece = |piece: generate::Piece<'_>| {
            let text = if piece.reasoning { "" } else { piece.text };
            let mut open = answer.write(text) && answer.say(piece.samples);
            for calls in [piece.begun, piece.calls] {
                open &= answer.call_tools(job.allowed_calls(calls));
            }
            if !aside && intake.is_interrupted(mail, out) {
                answer.interrupt();
                open = false;
            }
            open && !mail.is_canceled(number)
        };
        let result = match &voice {
            Some(voice) => voice
                .reply(&mut session, &prompt, form, &job.options, on_piece)
                .map(|reply| (reply.stats, Some(reply.said))),
            None => generate::run_prompt_with(&mut session, &prompt, &job.options, on_piece)
                .map(|stats| (stats, None)),
        };
        drop(session);
        let (stats, said) = match result {
            Ok(result) => result,
            Err(error) => {
                answer.fail(&error.to_string());
                return Ok(());
            }
        };
        answer.end(stats.finish, Usage::from(&stats));
        self.server.log(&answer.id, &stats);
        if !aside {
            self.keep(&answer, said);
        }
        Ok(())
    }

    /// The prompt of an answer to the conversation, and how to write it. The
    /// oldest messages are forgotten once there is no room for them, also those
    /// of one long turn.
    fn prompt(
        &mut self,
        settings: &Settings,
        voice: Option<&Voice>,
    ) -> Result<(Job, Prompt), Fault> {
        let system = match voice {
            Some(voice) => voice.system_prompt(&settings.instructions, settings.output.form()),
            None => settings.instructions.clone(),
        };
        let system = Some(system).filter(|text| !text.is_empty());
        let system = system.map(|text| Message::new(Role::System, text));
        let (model, n_ctx) = (&self.server.model, self.pool.n_ctx());
        let format = Some(self.format);
        let room = (n_ctx / 4).clamp(*ROOM.start(), *ROOM.end());
        loop {
            let (turns, sizes) = self.turns();
            let messages = system.iter().cloned().chain(turns);
            let mut job = settings.job(messages.collect(), self.server)?;
            job.options.overflow = self.server.overflow;
            job.options.keep = self.server.keep;
            let (mut prompt, mut dropped) =
                job.chat_prompt(model, format, n_ctx, room, &self.media)?;
            if dropped > 0 {
                // What follows a gap has to be read again. So that this does
                // not happen at every turn from now on, half of the context is
                // made free at once.
                job.options.keep = self.server.keep;
                let half = room.max(n_ctx / 2);
                (prompt, dropped) = job.chat_prompt(model, format, n_ctx, half, &self.media)?;
            }
            // The newest turn stays, however long it is. When it leaves no
            // room for an answer, the older half of what was said in it goes.
            let newest = sizes.last().copied().unwrap_or_default();
            if prompt.len() + n_ctx / 8 > n_ctx && newest > 1 {
                self.forget(self.messages.len() - newest + newest / 2);
                continue;
            }
            // A window that slides loses the system prompt first.
            if self.server.overflow == Overflow::Slide {
                dropped = dropped.saturating_sub(usize::from(system.is_some()));
            }
            self.forget(sizes[..dropped].iter().sum());
            self.server.settle(&mut job, self.pool, prompt.len())?;
            return Ok((job, prompt));
        }
    }

    /// Makes an answer part of the conversation, as far as the model came.
    fn keep(&mut self, answer: &Answer<'_, W>, said: Option<Attachment>) {
        let calls = answer.whole_calls();
        if let Some(item) = answer.last_item() {
            self.last = Some(item.to_string());
        }
        let content = match &said {
            Some(said) => said.marker().to_string(),
            None => answer.text.clone(),
        };
        if content.is_empty() && calls.is_empty() {
            return;
        }
        self.asked = false;
        let mut message = Message::new(Role::Assistant, content);
        message.tool_calls = calls;
        if let Some((item, said)) = answer.message_item().zip(said.as_ref()) {
            self.spoken.push(Spoken {
                item: item.to_string(),
                marker: said.marker().to_string(),
            });
        }
        self.media.extend(said);
        self.push(message);
    }
}

fn or_null(text: Option<&str>) -> Json {
    text.map_or(Json::Null, Json::string)
}

#[cfg(test)]
mod tests {
    use super::super::super::testing::{server, test_model};
    use super::super::super::websocket::Sender;
    use super::*;

    #[test]
    fn a_client_that_never_asks_fills_no_memory() {
        let Some(model) = test_model("qwen2.5-0.5b-instruct-q4_k_m.gguf") else {
            return;
        };
        let server = server(&model, 512);
        let sender = Sender::new(Vec::new());
        let (mail, out) = (Mail::default(), Outbox::new(&sender, &server));
        let mut talk = Talk::new(&server, Purpose::Talk, &mail, &out).unwrap();
        let remark = |n: usize| format!("Remark {n}: {}", "nothing much, ".repeat(40));
        for n in 0..100 {
            talk.say(remark(n));
        }
        // A remark is 35 tokens at the least by this count, and more in truth.
        assert!((10..=15).contains(&talk.messages.len()));
        assert_eq!(talk.messages.last().unwrap().content, remark(99));
        // They are one turn, of which the newest that fit are read.
        assert_eq!(talk.turns().0.len(), 1);
        let settings = talk.settings.clone();
        let (_, prompt) = talk.prompt(&settings, None).unwrap();
        assert!((100..=448).contains(&prompt.len()), "{}", prompt.len());
        assert_eq!(talk.messages.last().unwrap().content, remark(99));

        // An answer to what is gone goes with it.
        let kept = talk.messages.len();
        talk.push(Message::new(Role::Assistant, "I see."));
        talk.say("Good.".to_string());
        talk.forget(kept);
        assert_eq!(talk.messages.len(), 1);
        assert_eq!(talk.messages[0].content, "Good.");
    }
}
