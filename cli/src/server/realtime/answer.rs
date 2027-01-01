//! The events of a response, in the order that OpenAI's API has them in.
//!
//! A response is a list of items: a message, and the calls of tools.
//! The message has a part for its text and one for its sound, each announced
//! with its first piece. Where the client asked for sound alone, the text goes
//! out as the transcript of the sound.

use std::io::Write;

use smallm::audio::wav;
use smallm::chat::ToolCall;
use smallm::generate::{Finish, Stats};
use smallm::json::Json;
use smallm::request::SentCalls;

use super::super::response::{object, to_base64};
use super::events::Outbox;
use super::settings::Output;

/// A part of a message.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    Text,
    Sound,
}

/// A response in progress.
pub struct Answer<'a, W> {
    out: &'a Outbox<'a, W>,
    pub id: String,
    output: Output,
    /// The name of the message.
    item: String,
    /// Its parts, in the order they came in.
    parts: Vec<Part>,
    /// How many calls came before the message.
    before: usize,
    pub text: String,
    /// The calls of tools, each with the name of its item, and what of them
    /// was sent.
    calls: Vec<(String, ToolCall)>,
    sent: SentCalls,
    /// What the client wants to find in the response, whatever it means.
    metadata: Option<Json>,
    /// Whether someone began to speak, which ends it.
    interrupted: bool,
}

/// An item of a conversation as the API shows it. `members` are those of its
/// `kind`.
pub fn item<'n>(
    name: &str,
    kind: &str,
    status: &str,
    members: impl IntoIterator<Item = (&'n str, Json)>,
) -> Json {
    let head = [
        ("id", Json::string(name)),
        ("object", Json::string("realtime.item")),
        ("type", Json::string(kind)),
        ("status", Json::string(status)),
    ];
    object(head.into_iter().chain(members))
}

/// The item of a call, with its arguments once it is `done`.
pub fn call_item(name: &str, call: &ToolCall, status: &str, done: bool) -> Json {
    let arguments = if done { &call.arguments[..] } else { "" };
    let members = [
        ("name", Json::string(&call.name)),
        ("call_id", Json::string(&call.id)),
        ("arguments", Json::string(arguments)),
    ];
    item(name, "function_call", status, members)
}

/// The tokens that an answer took.
#[derive(Clone, Copy, Default)]
pub struct Usage {
    /// Those of its prompt, and how many of these were in the context already.
    pub read: usize,
    pub reused: usize,
    pub wrote: usize,
}

impl From<&Stats> for Usage {
    fn from(stats: &Stats) -> Usage {
        Usage {
            read: stats.prompt_tokens,
            reused: stats.reused_tokens,
            wrote: stats.generated_tokens,
        }
    }
}

impl Usage {
    fn to_json(self) -> Json {
        let number = |number: usize| Json::Number(number as f64);
        let cached = [("cached_tokens", number(self.reused))];
        Json::object([
            ("total_tokens", number(self.read + self.wrote)),
            ("input_tokens", number(self.read)),
            ("output_tokens", number(self.wrote)),
            ("input_token_details", Json::object(cached)),
        ])
    }
}

impl<'a, W: Write> Answer<'a, W> {
    /// Begins a response that is sent as `output` says, with the client's
    /// `metadata`.
    pub fn begin(out: &'a Outbox<'a, W>, output: Output, metadata: Option<&Json>) -> Answer<'a, W> {
        let answer = Answer {
            out,
            id: out.id("resp"),
            output,
            item: out.id("item"),
            parts: Vec::new(),
            before: 0,
            text: String::new(),
            calls: Vec::new(),
            sent: SentCalls::default(),
            metadata: metadata.cloned(),
            interrupted: false,
        };
        let response = answer.response("in_progress", Json::Null, false, None);
        out.send("response.created", [("response", response)]);
        answer
    }

    /// Sends more of the text. False once nobody is there to read it.
    pub fn write(&mut self, text: &str) -> bool {
        if text.is_empty() {
            return true;
        }
        self.text.push_str(text);
        let (part, kind) = match self.output {
            Output::Sound => (Part::Sound, "response.output_audio_transcript.delta"),
            _ => (Part::Text, "response.output_text.delta"),
        };
        self.delta(part, kind, Json::string(text))
    }

    /// Sends more of the sound, as 16-bit samples.
    pub fn say(&mut self, samples: &[f32]) -> bool {
        if samples.is_empty() {
            return true;
        }
        let sound = Json::string(to_base64(&wav::pcm16(samples)));
        self.delta(Part::Sound, "response.output_audio.delta", sound)
    }

    fn delta(&mut self, part: Part, kind: &str, delta: Json) -> bool {
        let index = self.place(part);
        let place = self.part_place(index);
        self.out
            .send(kind, place.into_iter().chain([("delta", delta)]))
    }

    /// Where a part of the message is, which its first piece opens, and the
    /// message with it.
    fn place(&mut self, part: Part) -> usize {
        if let Some(index) = self.parts.iter().position(|&other| other == part) {
            return index;
        }
        if self.parts.is_empty() {
            self.before = self.calls.len();
            let message = self.message("in_progress", false);
            self.item_event("response.output_item.added", self.before, message);
        }
        self.parts.push(part);
        let index = self.parts.len() - 1;
        let place = self.part_place(index);
        let part = ("part", self.part(part, false));
        self.out.send(
            "response.content_part.added",
            place.into_iter().chain([part]),
        );
        index
    }

    /// What every event about part `index` of the message says.
    fn part_place(&self, index: usize) -> [(&'static str, Json); 4] {
        [
            ("response_id", Json::string(&self.id)),
            ("item_id", Json::string(&self.item)),
            ("output_index", Json::Number(self.before as f64)),
            ("content_index", Json::Number(index as f64)),
        ]
    }

    /// A part as the API shows it, with its text once it is `done`.
    fn part(&self, part: Part, done: bool) -> Json {
        let text = |shown: bool| Json::string(if shown { &self.text[..] } else { "" });
        match part {
            Part::Text => {
                Json::object([("type", Json::string("output_text")), ("text", text(done))])
            }
            Part::Sound => Json::object([
                ("type", Json::string("output_audio")),
                ("transcript", text(done && self.output == Output::Sound)),
            ]),
        }
    }

    /// The message as an item of the response.
    fn message(&self, status: &str, done: bool) -> Json {
        let parts = self.parts.iter().map(|&part| self.part(part, done));
        let members = [
            ("role", Json::string("assistant")),
            ("content", Json::Array(parts.collect())),
        ];
        item(&self.item, "message", status, members)
    }

    fn item_event(&self, kind: &str, index: usize, item: Json) -> bool {
        let members = [
            ("response_id", Json::string(&self.id)),
            ("output_index", Json::Number(index as f64)),
            ("item", item),
        ];
        self.out.send(kind, members)
    }

    /// Sends what is new in the answer's calls of tools, of which `calls` are
    /// all so far.
    pub fn call_tools(&mut self, calls: &[ToolCall]) -> bool {
        let mut open = true;
        for news in self.sent.news(calls) {
            let index = self.call_index(news.index);
            if news.first {
                let item = self.out.id("item");
                let begun = call_item(&item, news.call, "in_progress", false);
                open &= self.item_event("response.output_item.added", index, begun);
                let mut call = news.call.clone();
                call.arguments.clear();
                self.calls.push((item, call));
            }
            self.calls[news.index].1.arguments.push_str(news.arguments);
            let kind = "response.function_call_arguments.delta";
            let delta = [("delta", Json::string(news.arguments))];
            let (item, call) = &self.calls[news.index];
            let place = self.call_place(item, call, index);
            open &= self.out.send(kind, place.into_iter().chain(delta));
        }
        open
    }

    /// The calls that the answer did not break off in.
    pub fn whole_calls(&self) -> Vec<ToolCall> {
        let calls = self.calls.iter().map(|(_, call)| call);
        let whole = calls.filter(|call| Json::parse(&call.arguments).is_ok());
        whole.cloned().collect()
    }

    fn call_place(&self, item: &str, call: &ToolCall, index: usize) -> [(&'static str, Json); 4] {
        [
            ("response_id", Json::string(&self.id)),
            ("item_id", Json::string(item)),
            ("output_index", Json::Number(index as f64)),
            ("call_id", Json::string(&call.id)),
        ]
    }

    /// Where the call of this number is among the items.
    fn call_index(&self, number: usize) -> usize {
        number + usize::from(!self.parts.is_empty() && self.before <= number)
    }

    /// The response as the API shows it. Items appear in it once it is `done`.
    fn response(&self, status: &str, details: Json, done: bool, usage: Option<Usage>) -> Json {
        let mut output = Vec::new();
        if done {
            let calls = self.calls.iter();
            output.extend(calls.map(|(item, call)| call_item(item, call, status, true)));
            if !self.parts.is_empty() {
                output.insert(self.before, self.message(item_status(status), true));
            }
        }
        let metadata = self.metadata.clone().map(|own| ("metadata", own));
        let members = [
            ("id", Json::string(&self.id)),
            ("object", Json::string("realtime.response")),
            ("status", Json::string(status)),
            ("status_details", details),
            ("output_modalities", self.output.to_json()),
            ("output", Json::Array(output)),
        ];
        let usage = usage.map(|usage| ("usage", usage.to_json()));
        object(members.into_iter().chain(metadata).chain(usage))
    }

    /// Notes that the response ends because someone began to speak.
    pub fn interrupt(&mut self) {
        self.interrupted = true;
    }

    /// Ends the response, for the reason `finish`. It took `usage`.
    pub fn end(&mut self, finish: Finish, usage: Usage) {
        // A client looks for a message in every answer, even in an empty one.
        if self.calls.is_empty() && self.parts.is_empty() && finish != Finish::Canceled {
            self.place(match self.output {
                Output::Sound => Part::Sound,
                _ => Part::Text,
            });
        }
        // llama.cpp calls one that ran into its limit completed. OpenAI's
        // API has a status for that, which is in the details here.
        let (status, details) = match finish {
            Finish::Canceled if self.interrupted => (
                "cancelled",
                [("type", "cancelled"), ("reason", "turn_detected")],
            ),
            Finish::Canceled => (
                "cancelled",
                [("type", "cancelled"), ("reason", "client_cancelled")],
            ),
            Finish::Length => (
                "completed",
                [("type", "incomplete"), ("reason", "max_output_tokens")],
            ),
            Finish::Context => (
                "completed",
                [("type", "incomplete"), ("reason", "context_length")],
            ),
            _ => ("completed", [("type", ""), ("reason", "")]),
        };
        let details = match details[0].1 {
            "" => Json::Null,
            _ => Json::object(details.map(|(name, value)| (name, Json::string(value)))),
        };
        self.close(status, details, Some(usage));
    }

    /// Ends a response that broke off, for the reason `message`.
    pub fn fail(&self, message: &str) {
        let error = [
            ("type", Json::string("server_error")),
            ("message", Json::string(message)),
        ];
        let details = [
            ("type", Json::string("failed")),
            ("error", Json::object(error)),
        ];
        self.close("failed", Json::object(details), None);
    }

    /// Sends the last events: each part as it is whole, each item, and the
    /// response.
    fn close(&self, status: &str, details: Json, usage: Option<Usage>) {
        for (index, &part) in self.parts.iter().enumerate() {
            let place = || self.part_place(index).into_iter();
            let text = || Json::string(&self.text);
            match part {
                Part::Text => {
                    let text = [("text", text())];
                    self.out
                        .send("response.output_text.done", place().chain(text));
                }
                Part::Sound => {
                    self.out.send("response.output_audio.done", place());
                    if self.output == Output::Sound {
                        let kind = "response.output_audio_transcript.done";
                        self.out.send(kind, place().chain([("transcript", text())]));
                    }
                }
            }
            let part = [("part", self.part(part, true))];
            self.out
                .send("response.content_part.done", place().chain(part));
        }
        for (index, (item, call)) in self.calls.iter().enumerate() {
            let place = self.call_place(item, call, self.call_index(index));
            let whole = [
                ("name", Json::string(&call.name)),
                ("arguments", Json::string(&call.arguments)),
            ];
            let kind = "response.function_call_arguments.done";
            self.out.send(kind, place.into_iter().chain(whole));
        }
        if !self.parts.is_empty() {
            let message = self.message(item_status(status), true);
            self.item_event("response.output_item.done", self.before, message);
        }
        for (index, (item, call)) in self.calls.iter().enumerate() {
            let call = call_item(item, call, item_status(status), true);
            self.item_event("response.output_item.done", self.call_index(index), call);
        }
        let response = self.response(status, details, true, usage);
        self.out.send("response.done", [("response", response)]);
    }

    /// The name of its message, if it has one.
    pub fn message_item(&self) -> Option<&str> {
        (!self.parts.is_empty()).then_some(&self.item[..])
    }

    /// The name of its last item, if it has any.
    pub fn last_item(&self) -> Option<&str> {
        let call = self.calls.last().map(|(item, _)| &item[..]);
        call.or(self.message_item())
    }
}

/// The status of the items of a response with `status`. Those of one that
/// failed are not whole.
fn item_status(status: &str) -> &str {
    match status {
        "failed" => "incomplete",
        status => status,
    }
}
