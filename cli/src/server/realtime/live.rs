//! A session with a model that writes down what is said while it is said:
//! Voxtral Realtime, which does nothing else, and LFM3-Audio for a client that
//! opens its session with `?intent=transcription`.
//!
//! The sound goes to the model as it comes, and its text comes back within a
//! second. A commit completes an item of the transcript: the model writes what
//! it still holds back, as if silence followed. One with `"final": true` is the
//! last, and ends the session. The model goes on from what it heard, so the
//! session keeps a context of the server's from its first sound to its end.

use std::io::Write;
use std::time::{Duration, Instant};

use smallm::audio::resample::Resampler;
use smallm::json::Json;
use smallm::media::{Projector, Scribe, Until};

use super::super::api::Server;
use super::super::pool::{Pool, Taken};
use super::events::{Event, Fault, Mail, Outbox};
use super::settings::{Purpose, Settings};
use crate::commands::sound::Transcript;

/// A session with such a model.
pub struct Live<'a, W> {
    server: &'a Server,
    pool: &'a Pool,
    projector: &'a Projector,
    mail: &'a Mail,
    out: &'a Outbox<'a, W>,
    id: String,
    settings: Settings,
    /// What writes, from the first sound on.
    desk: Option<Desk<'a>>,
    item: Item,
    /// Whether nothing comes any more.
    over: bool,
}

/// A scribe at work.
struct Desk<'a> {
    scribe: Scribe<'a>,
    session: Taken<'a>,
    /// Brings the sound to the model's rate.
    ear: Resampler,
    /// The samples so far at that rate, and the time they took.
    heard: usize,
    time: Duration,
}

/// The part of the transcript between two commits.
struct Item {
    name: String,
    /// The one before it.
    previous: Option<String>,
    text: Transcript,
    /// Whether any of its sound came.
    begun: bool,
}

impl Item {
    fn new(name: String, previous: Option<String>) -> Item {
        Item {
            name,
            previous,
            text: Transcript::default(),
            begun: false,
        }
    }

    /// Sends the event `kind` about its transcript, with `member`.
    fn send<W: Write>(&self, out: &Outbox<'_, W>, kind: &str, member: (&str, Json)) -> bool {
        let place = [
            ("item_id", Json::string(&self.name)),
            ("content_index", Json::Number(0.0)),
        ];
        let kind = format!("conversation.item.input_audio_transcription.{kind}");
        out.send(&kind, place.into_iter().chain([member]))
    }

    /// Adds `text`, and sends it. False once nobody is there to read it.
    fn write<W: Write>(&mut self, out: &Outbox<'_, W>, text: &str) -> bool {
        let delta = match self.text.add(text) {
            "" => return true,
            new => Json::string(new),
        };
        self.send(out, "delta", ("delta", delta))
    }
}

impl<'a, W: Write> Live<'a, W> {
    pub fn new(
        server: &'a Server,
        (pool, projector): (&'a Pool, &'a Projector),
        mail: &'a Mail,
        out: &'a Outbox<'a, W>,
    ) -> Live<'a, W> {
        Live {
            server,
            pool,
            projector,
            mail,
            out,
            id: out.id("sess"),
            settings: Settings::new(Purpose::Dictation, Scribe::RATE),
            desk: None,
            item: Item::new(out.id("item"), None),
            over: false,
        }
    }

    /// Answers the client's events until it leaves or ends its sound.
    pub fn run(&mut self) {
        self.show("session.created");
        while !self.over {
            let Some(letter) = self.mail.next() else {
                break;
            };
            let result = match letter.event {
                Event::Sound(samples) => self.listen(samples),
                Event::Cancel => self.handle("response.cancel", &Json::Null),
                Event::Other(kind, body) => self.handle(&kind, &body),
            };
            if let Err(fault) = result {
                self.out.error(&fault, letter.name.as_deref());
            }
        }
        if let Some(mut desk) = self.desk.take() {
            // Nobody goes on from what it heard.
            desk.session.clear();
            let seconds = desk.heard as f64 / f64::from(Scribe::RATE);
            self.server
                .log_scribe(&self.id, seconds, &desk.scribe, desk.time);
        }
    }

    /// Sends the session as it is now, in an event of `kind`.
    fn show(&self, kind: &str) {
        let session = self.settings.to_json(&self.id, &self.server.model_id, None);
        self.out.send(kind, [("session", session)]);
    }

    fn handle(&mut self, kind: &str, body: &Json) -> Result<(), Fault> {
        let result = match kind {
            "session.update" | "transcription_session.update" => self.update(body),
            "input_audio_buffer.commit" => {
                let last = body.get("final").and_then(Json::as_bool);
                self.commit(last.unwrap_or(false))
            }
            // What was heard is written down already.
            "input_audio_buffer.clear" => {
                self.out.send("input_audio_buffer.cleared", []);
                Ok(())
            }
            other => return Err(format!("unknown event type: {other}").into()),
        };
        result.map_err(|fault| Fault::new(fault.kind, format!("{kind}: {}", fault.message)))
    }

    /// Takes new settings, of which only the rate of the sound counts. These
    /// models find out the language by themselves, and were told of no names
    /// that come up.
    fn update(&mut self, body: &Json) -> Result<(), Fault> {
        let change = body.get("session").ok_or("session must be an object")?;
        let mut settings = self.settings.clone();
        settings.update(change, false)?;
        let rate = settings.rate;
        if rate != self.settings.rate {
            self.settings = Settings::new(Purpose::Dictation, rate);
            if let Some(desk) = &mut self.desk {
                let rest = desk.ear.finish();
                desk.ear = Resampler::new(rate, Scribe::RATE);
                self.write(&rest, Until::More)?;
            }
        }
        self.show("session.updated");
        Ok(())
    }

    /// Has the model hear `samples`, and with them all the sound that came
    /// while it was busy. A model that lags behind catches up that way, since
    /// it hears much at once in less time than a little after another.
    fn listen(&mut self, mut samples: Vec<f32>) -> Result<(), Fault> {
        self.mail.add_sound(&mut samples);
        self.item.begun |= !samples.is_empty();
        let desk = match &mut self.desk {
            Some(desk) => desk,
            none => {
                let mut session = self.pool.take(&[], None);
                session.clear();
                none.insert(Desk {
                    scribe: Scribe::new(&self.server.model, self.projector)?,
                    session,
                    ear: Resampler::new(self.settings.rate, Scribe::RATE),
                    heard: 0,
                    time: Duration::ZERO,
                })
            }
        };
        let heard = desk.ear.push(&samples);
        self.write(&heard, Until::More)
    }

    /// Completes the item, and begins the next, unless this was the `last`.
    fn commit(&mut self, last: bool) -> Result<(), Fault> {
        if !last {
            if !self.item.begun {
                let kind = "input_audio_buffer_commit_empty";
                return Err(Fault::new(kind, "no sound came since the last one"));
            }
            let previous = self.item.previous.as_deref();
            let committed = [
                (
                    "previous_item_id",
                    previous.map_or(Json::Null, Json::string),
                ),
                ("item_id", Json::string(&self.item.name)),
            ];
            self.out.send("input_audio_buffer.committed", committed);
        }
        if let Some(desk) = &mut self.desk {
            let rest = desk.ear.finish();
            self.write(&rest, if last { Until::End } else { Until::Pause })?;
        }
        let transcript = Json::string(self.item.text.as_str());
        self.item
            .send(self.out, "completed", ("transcript", transcript));
        self.over |= last;
        let previous = std::mem::take(&mut self.item.name);
        self.item = Item::new(self.out.id("item"), Some(previous));
        Ok(())
    }

    /// Has the scribe hear `samples` at its own rate, and sends what it writes.
    /// A transcript that went wrong does not go on.
    fn write(&mut self, samples: &[f32], until: Until) -> Result<(), Fault> {
        let Live {
            desk: Some(desk),
            item,
            out,
            mail,
            ..
        } = self
        else {
            return Ok(());
        };
        let begun = Instant::now();
        let mut reader = |text: &str| item.write(out, text) && !mail.is_over();
        let heard = desk
            .scribe
            .hear(&mut desk.session, samples, until, &mut reader);
        desk.time += begun.elapsed();
        desk.heard += samples.len();
        self.over = !matches!(heard, Ok(true));
        match heard {
            Ok(_) => Ok(()),
            Err(error) => Err(Fault::new("server_error", error.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use smallm::audio::wav;
    use smallm::media::Projector;

    use super::super::super::api::Server;
    use super::super::super::testing::{Line, ask, listen, server, test_model};
    use super::super::tests::{append, deltas, kinds, text};

    const DELTA: &str = "conversation.item.input_audio_transcription.delta";
    const COMPLETED: &str = "conversation.item.input_audio_transcription.completed";
    const DICTATION: &str = "/v1/realtime?intent=transcription";

    /// Real models, and tiny ones with random weights, each with the path of a
    /// live session with it. Voxtral Realtime needs no word about that.
    const REAL: [[&str; 3]; 2] = [
        [
            "speech/LFM3-Audio-2B-Q4_K_M.gguf",
            "speech/mmproj-LFM3-Audio-2B-Q8_0.gguf",
            DICTATION,
        ],
        [
            "speech/Voxtral-Mini-4B-Realtime-2602-Q4_K_M.gguf",
            "speech/mmproj-Voxtral-Mini-4B-Realtime-2602-Q8_0.gguf",
            "/v1/realtime",
        ],
    ];
    const TINY: [[&str; 3]; 2] = [
        [
            "speech/tinyLFM3-Omni-for-testing-Q2_K.gguf",
            "speech/mmproj-tinyLFM3-Omni-for-testing-Q2_K.gguf",
            DICTATION,
        ],
        [
            "speech/tinyVoxtral-Realtime-for-testing-Q8_0.gguf",
            "speech/mmproj-tinyVoxtral-Realtime-for-testing-Q8_0.gguf",
            "/v1/realtime",
        ],
    ];

    /// A server of a model with its ears and one context.
    fn listener([model, projector, _]: [&str; 3], n_ctx: usize) -> Option<Server> {
        let (model, projector) = (test_model(model)?, test_model(projector)?);
        let mut server = server(&model, n_ctx);
        server.encoders = Some(Arc::new(Projector::open(&projector).unwrap()));
        Some(server)
    }

    /// Two seconds of a tone at 16 kHz.
    fn tone(pitch: f32) -> Vec<f32> {
        let angle = std::f32::consts::TAU * pitch / 16_000.0;
        (0..32_000)
            .map(|n| 0.3 * (angle * n as f32).sin())
            .collect()
    }

    /// The transcript of the last of `events`, which has to be all of its
    /// deltas.
    fn transcript(events: &[smallm::json::Json]) -> String {
        let done = events.last().unwrap();
        let written = text(done, "transcript");
        assert_eq!(written, deltas(events, DELTA));
        written
    }

    #[test]
    fn a_sound_is_written_down_while_it_comes() {
        let speech = include_bytes!("../../../../tests/golden/hear/jfk.wav");
        let speech = wav::read(speech).unwrap().samples;
        for model in REAL {
            let Some(server) = listener(model, 1024) else {
                continue;
            };
            let line = &mut Line::open(listen(server, None), model[2], &[]);
            let session = &line.until("session.created")[0];
            let kind = text(session, "session.object");
            assert_eq!(kind, "realtime.transcription_session");
            assert_eq!(text(session, "session.audio.input.format.rate"), "16000");
            append(line, &speech);
            // The first words are there before anybody says that it is over.
            let mut events = line.until(DELTA);
            line.send("input_audio_buffer.commit", "");
            events.extend(line.until(COMPLETED));
            append(line, &speech);
            line.send("input_audio_buffer.commit", r#""final":true"#);
            let first = transcript(&events);
            let committed: Vec<_> = events
                .iter()
                .filter(|event| text(event, "type") == "input_audio_buffer.committed")
                .collect();
            assert_eq!(committed.len(), 1);
            assert_eq!(text(committed[0], "previous_item_id"), "null");
            assert_eq!(
                text(committed[0], "item_id"),
                text(events.last().unwrap(), "item_id")
            );
            let more = line.until(COMPLETED);
            assert_ne!(text(&more[0], "item_id"), text(&events[0], "item_id"));
            assert_eq!(kinds(&more), [DELTA, COMPLETED]);
            for words in [first, transcript(&more)] {
                assert!(words.to_lowercase().starts_with("and so"), "{words}");
                assert!(words.contains("fellow American"), "{words}");
            }
            // That was the end.
            assert!(line.next().is_none());
        }
    }

    #[test]
    fn a_live_session_answers_every_event() {
        for model in TINY {
            let Some(server) = listener(model, 512) else {
                continue;
            };
            let port = listen(server, None);
            let line = &mut Line::open(port, model[2], &[]);
            line.until("session.created");
            let rate = |rate: &str, more: &str| {
                format!(r#""session":{{{more}"audio":{{"input":{{"format":{{"rate":{rate}}}}}}}}}"#)
            };
            let mut fault = |kind: &str, members: &str| {
                line.send(kind, members);
                let error = line.until("error").pop().unwrap();
                (text(&error, "error.type"), text(&error, "error.message"))
            };
            let (_, message) = fault("session.update", &rate("4000", ""));
            assert!(message.contains("between 8000 and 192000"), "{message}");
            for kind in ["response.create", "response.cancel"] {
                let (_, message) = fault(kind, "");
                assert_eq!(message, format!("unknown event type: {kind}"));
            }
            let (kind, _) = fault("input_audio_buffer.commit", "");
            assert_eq!(kind, "input_audio_buffer_commit_empty");
            line.send("input_audio_buffer.clear", "");
            line.until("input_audio_buffer.cleared");
            // It is no conversation, whatever a client calls it.
            line.send(
                "session.update",
                &rate("24000", r#""type":"realtime","instructions":"x","#),
            );
            let session = line.until("session.updated").pop().unwrap();
            assert_eq!(text(&session, "session.type"), "transcription");
            assert_eq!(text(&session, "session.audio.input.format.rate"), "24000");
            append(line, &tone(440.0));
            // The rate may change in the middle.
            line.send("session.update", &rate("16000", ""));
            let mut events = line.until("session.updated");
            append(line, &tone(880.0));
            line.send("input_audio_buffer.commit", "");
            events.extend(line.until(COMPLETED));
            transcript(&events);
            // One that leaves does not keep the only context.
            append(line, &tone(440.0));
            *line = Line::open(port, model[2], &[]);
            line.until("session.created");
            append(line, &tone(440.0));
            line.send("input_audio_buffer.commit", r#""final":true"#);
            transcript(&line.until(COMPLETED));
            assert!(line.next().is_none());
            // One that said nothing gets an empty transcript.
            *line = Line::open(port, model[2], &[]);
            line.send("input_audio_buffer.commit", r#""final":true"#);
            assert_eq!(transcript(&line.until(COMPLETED)), "");
            assert!(line.next().is_none());
        }
    }

    #[test]
    fn a_live_transcript_does_not_depend_on_how_the_sound_comes() {
        let Some(server) = listener(TINY[0], 512) else {
            return;
        };
        let port = listen(server, None);
        let hear = |pitch: f32, piece: usize| {
            let line = &mut Line::open(port, DICTATION, &[]);
            line.until("session.created");
            tone(pitch)
                .chunks(piece)
                .for_each(|sound| append(line, sound));
            line.send("input_audio_buffer.commit", r#""final":true"#);
            transcript(&line.until(COMPLETED))
        };
        let whole = hear(220.0, 32_000);
        assert!(!whole.is_empty());
        assert_eq!(hear(220.0, 1_000), whole);
        assert_ne!(hear(880.0, 32_000), whole);
    }

    #[test]
    fn a_recording_longer_than_the_context_is_written_down() {
        for model in TINY {
            let Some(server) = listener(model, 256) else {
                continue;
            };
            // Forty seconds make 500 rows.
            let sound = wav::write(&tone(440.0).repeat(20), 16_000);
            let mut form = b"--b\r\nContent-Disposition: form-data; name=\"file\"; \
                filename=\"a.wav\"\r\n\r\n"
                .to_vec();
            form.extend_from_slice(&sound);
            form.extend_from_slice(b"\r\n--b--\r\n");
            let kind = "multipart/form-data; boundary=b";
            let (status, _, body) = ask(&server, "/v1/audio/transcriptions", kind, &form);
            let body = String::from_utf8(body).unwrap();
            assert_eq!(status, 200, "{body}");
            let body = smallm::json::Json::parse(&body).unwrap();
            let read: usize = text(&body, "usage.input_tokens").parse().unwrap();
            assert!((500..600).contains(&read), "{read}");
        }
        // A model that only writes down has nothing to say in a chat.
        let Some(server) = listener(TINY[1], 256) else {
            return;
        };
        let chat = br#"{"messages": [{"role": "user", "content": "Hello."}]}"#;
        let (status, _, body) = ask(&server, "/v1/chat/completions", "application/json", chat);
        let body = String::from_utf8(body).unwrap();
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("/v1/audio/transcriptions"), "{body}");
    }
}
