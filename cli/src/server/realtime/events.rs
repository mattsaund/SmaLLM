//! The events of a realtime session: those of the client, which wait in a
//! [`Mail`] for their answer, and those sent to it, through an [`Outbox`].

use std::collections::VecDeque;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

use smallm::json::Json;
use smallm::pulse;
use smallm::request::from_base64;

use super::super::api::Server;
use super::super::response::object;
use super::super::websocket::{Message, Receiver, Sender};

/// The most bytes of events that wait for an answer. The client has to wait
/// once there are more, which sound makes in minutes at best.
const MOST_WAITING: usize = 16 << 20;

/// What is wrong with an event, for its sender.
#[derive(Debug, PartialEq, Eq)]
pub struct Fault {
    /// Its kind, by OpenAI's names or llama.cpp's.
    pub kind: &'static str,
    pub message: String,
}

impl From<String> for Fault {
    fn from(message: String) -> Fault {
        let kind = "invalid_request_error";
        Fault { kind, message }
    }
}

impl From<&str> for Fault {
    fn from(message: &str) -> Fault {
        message.to_string().into()
    }
}

impl From<smallm::Error> for Fault {
    fn from(error: smallm::Error) -> Fault {
        error.to_string().into()
    }
}

impl Fault {
    /// One of a `kind` of its own.
    pub fn new(kind: &'static str, message: impl Into<String>) -> Fault {
        let message = message.into();
        Fault { kind, message }
    }

    /// What is wrong, as the API writes it down.
    pub fn to_json(&self, event: Option<&str>) -> Json {
        Json::object([
            ("type", Json::string(self.kind)),
            ("code", Json::Null),
            ("message", Json::string(&self.message)),
            ("param", Json::Null),
            ("event_id", event.map_or(Json::Null, Json::string)),
        ])
    }
}

/// Sends events to the client. Any thread may.
pub struct Outbox<'a, W> {
    sender: &'a Sender<W>,
    server: &'a Server,
}

impl<'a, W: Write> Outbox<'a, W> {
    pub fn new(sender: &'a Sender<W>, server: &'a Server) -> Outbox<'a, W> {
        Outbox { sender, server }
    }

    /// A name for a thing of the session that no other has: `item_1f` for one
    /// of the kind `item`.
    pub fn id(&self, kind: &str) -> String {
        format!("{kind}_{}", self.server.unique_id())
    }

    /// Sends the event `kind`. False once nobody is there to read it.
    pub fn send<'n>(&self, kind: &str, members: impl IntoIterator<Item = (&'n str, Json)>) -> bool {
        let head = [
            ("type", Json::string(kind)),
            ("event_id", Json::string(self.id("event"))),
        ];
        let event = object(head.into_iter().chain(members));
        self.sender.text(&event.to_text())
    }

    /// Says what is wrong with the event that the client calls `name`.
    pub fn error(&self, fault: &Fault, name: Option<&str>) -> bool {
        self.send("error", [("error", fault.to_json(name))])
    }
}

/// An event of the client.
#[derive(Debug, PartialEq)]
pub enum Event {
    /// More sound (`input_audio_buffer.append`).
    Sound(Vec<f32>),
    /// The end of the response in progress (`response.cancel`).
    Cancel,
    /// Any other, by its type.
    Other(String, Json),
}

/// An event, and what is known of how it came.
#[derive(Debug, PartialEq)]
pub struct Letter {
    /// How many came before it, and this one.
    pub number: u64,
    /// What the client calls it.
    pub name: Option<String>,
    pub event: Event,
}

/// The events of a client, which one thread reads and another answers. That
/// way a response in progress learns at once that it is canceled, or that
/// nobody waits for it any more.
#[derive(Default)]
pub struct Mail {
    waiting: Mutex<Waiting>,
    changed: Condvar,
    /// The number of the last `response.cancel`.
    canceled: AtomicU64,
    /// Whether no event is answered any more.
    over: AtomicBool,
}

#[derive(Default)]
struct Waiting {
    /// The events, and how large each one is.
    letters: VecDeque<(Letter, usize)>,
    /// The bytes of all of them.
    held: usize,
    /// The events so far.
    count: u64,
    /// Whether the client sends no more.
    left: bool,
}

impl Mail {
    /// Reads what the client sends until it leaves.
    pub fn read<R: BufRead, W: Write>(&self, mut receiver: Receiver<R>, out: &Outbox<'_, W>) {
        while let Some(message) = receiver.next(out.sender) {
            match message {
                Message::Text(text) => match read(&text) {
                    Ok((name, event)) => self.take_in(name, event, text.len()),
                    Err(fault) => {
                        out.error(&fault, None);
                    }
                },
                Message::Binary(_) => {
                    out.error(&"an event is a text, and not binary".into(), None);
                }
            }
        }
        self.over.store(true, Ordering::Release);
        self.lock().left = true;
        self.changed.notify_all();
    }

    fn lock(&self) -> MutexGuard<'_, Waiting> {
        self.waiting
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn wait<'g>(&self, waiting: MutexGuard<'g, Waiting>) -> MutexGuard<'g, Waiting> {
        let _client = pulse::outside();
        self.changed
            .wait(waiting)
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Adds an event of `size` bytes, once there is room for it.
    pub(super) fn take_in(&self, name: Option<String>, event: Event, size: usize) {
        let mut waiting = self.lock();
        while waiting.held > MOST_WAITING && !self.is_over() {
            waiting = self.wait(waiting);
        }
        if self.is_over() {
            return;
        }
        waiting.count += 1;
        let number = waiting.count;
        if event == Event::Cancel {
            self.canceled.store(number, Ordering::Release);
        }
        waiting.held += size;
        let letter = Letter {
            number,
            name,
            event,
        };
        waiting.letters.push_back((letter, size));
        drop(waiting);
        self.changed.notify_all();
    }

    /// Waits for the next event. `None` once the client is gone, whatever it
    /// asked for before.
    pub fn next(&self) -> Option<Letter> {
        let mut waiting = self.lock();
        loop {
            if self.is_over() {
                return None;
            }
            if let Some((letter, size)) = waiting.letters.pop_front() {
                waiting.held -= size;
                drop(waiting);
                self.changed.notify_all();
                return Some(letter);
            }
            waiting = self.wait(waiting);
        }
    }

    /// Adds to `samples` the sound that waits already, up to the next event of
    /// another kind. Returns the number of the last event it was in, if any.
    pub fn add_sound(&self, samples: &mut Vec<f32>) -> Option<u64> {
        let mut last = None;
        let mut waiting = self.lock();
        let is_sound = |(letter, _): &mut (Letter, usize)| matches!(letter.event, Event::Sound(_));
        while waiting.letters.front_mut().is_some_and(is_sound) {
            let Some((letter, size)) = waiting.letters.pop_front() else {
                break;
            };
            waiting.held -= size;
            last = Some(letter.number);
            if let Event::Sound(more) = letter.event {
                samples.extend(more);
            }
        }
        drop(waiting);
        if last.is_some() {
            self.changed.notify_all();
        }
        last
    }

    /// Ends the session: no event is answered any more. Waits a moment for the
    /// client to leave, since a connection that is closed on one who still
    /// sends can lose what is on its way to them.
    pub fn end(&self, moment: Duration) {
        self.over.store(true, Ordering::Release);
        let waiting = self.lock();
        self.changed.notify_all();
        let stays = |waiting: &mut Waiting| !waiting.left;
        let _ = self.changed.wait_timeout_while(waiting, moment, stays);
    }

    /// Whether nothing is answered any more, since the client is gone.
    pub fn is_over(&self) -> bool {
        self.over.load(Ordering::Acquire)
    }

    /// Whether what event `number` asked for is not wanted any more.
    pub fn is_canceled(&self, number: u64) -> bool {
        self.is_over() || self.canceled.load(Ordering::Acquire) > number
    }
}

/// The samples of a sound in base64: 16-bit numbers.
pub fn samples(base64: &str) -> Option<Vec<f32>> {
    let bytes = from_base64(base64)?;
    let samples = bytes.chunks_exact(2);
    let samples = samples.map(|pair| i16::from_le_bytes([pair[0], pair[1]]));
    Some(samples.map(|sample| f32::from(sample) / 32768.0).collect())
}

/// Reads an event of the client, and what the client calls it.
fn read(text: &str) -> Result<(Option<String>, Event), Fault> {
    let body = Json::parse(text).map_err(|_| "invalid JSON")?;
    let text = |name: &str| body.get(name).and_then(Json::as_str);
    let name = text("event_id").map(str::to_string);
    let kind = text("type").unwrap_or_default().to_string();
    let event = match &kind[..] {
        "input_audio_buffer.append" => {
            let samples = text("audio").and_then(samples);
            Event::Sound(samples.ok_or("invalid base64 audio")?)
        }
        "response.cancel" => Event::Cancel,
        _ => Event::Other(kind, body),
    };
    Ok((name, event))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn other(name: &str) -> Event {
        Event::Other(name.to_string(), Json::Null)
    }

    #[test]
    fn events_are_read_from_their_text() {
        let sound = r#"{"type": "input_audio_buffer.append", "audio": "AAAAQAAAAMD/"}"#;
        // The last byte is half a sample.
        let samples = vec![0.0, 0.5, 0.0, -0.5];
        assert_eq!(read(sound), Ok((None, Event::Sound(samples))));
        let cancel = r#"{"type": "response.cancel", "event_id": "stop"}"#;
        assert_eq!(read(cancel), Ok((Some("stop".to_string()), Event::Cancel)));
        let (_, event) = read(r#"{"type": "response.create"}"#).unwrap();
        assert!(matches!(event, Event::Other(kind, _) if kind == "response.create"));
        assert_eq!(read("not json").unwrap_err().message, "invalid JSON");
        let bad = r#"{"type": "input_audio_buffer.append", "audio": "!"}"#;
        assert_eq!(read(bad).unwrap_err().message, "invalid base64 audio");
    }

    #[test]
    fn a_response_is_canceled_by_what_comes_after_it() {
        let mail = Mail::default();
        mail.take_in(None, other("first"), 1);
        mail.take_in(None, Event::Cancel, 1);
        mail.take_in(None, other("second"), 1);
        let numbers = [(1, true), (2, false), (3, false)];
        for (number, canceled) in numbers {
            assert_eq!(mail.next().map(|letter| letter.number), Some(number));
            assert_eq!(mail.is_canceled(number), canceled, "{number}");
        }
        // Nothing is wanted once the client is gone.
        mail.take_in(None, other("third"), 1);
        mail.end(Duration::ZERO);
        assert!(mail.next().is_none() && mail.is_canceled(3));
    }

    #[test]
    fn a_client_waits_while_too_much_does() {
        let mail = Mail::default();
        mail.take_in(None, other("large"), MOST_WAITING + 1);
        std::thread::scope(|scope| {
            let next = scope.spawn(|| mail.take_in(None, other("next"), 1));
            std::thread::sleep(Duration::from_millis(30));
            assert!(!next.is_finished());
            assert_eq!(mail.next().map(|letter| letter.number), Some(1));
            assert_eq!(mail.next().map(|letter| letter.number), Some(2));
        });
    }
}
