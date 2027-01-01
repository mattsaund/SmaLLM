//! Conversations over one connection: OpenAI's Realtime API at `/v1/realtime`,
//! as llama.cpp's server has it.
//!
//! The client and the server send each other events, JSON texts over a
//! WebSocket. The client sends sound as it is recorded, says when a turn is
//! over (`input_audio_buffer.commit`) and asks for an answer
//! (`response.create`), which comes back as it is made: text, or speech and its
//! text from a model that answers aloud. A client that wants it
//! (`turn_detection`) only sends its sound: the server finds out when someone
//! speaks and when they are done. With `?intent=transcription` each sound is
//! written down instead, and by a model that learned it while the sound still
//! comes.
//!
//! | File          | What is in it                                        |
//! |---------------|------------------------------------------------------|
//! | `events.rs`   | Events both ways, and those that wait for an answer. |
//! | `settings.rs` | What `session.update` changes.                       |
//! | `intake.rs`   | The sound that comes in, and the turns in it.        |
//! | `talk.rs`     | The conversation, or the writing down of sounds.     |
//! | `answer.rs`   | The events of a response.                            |
//! | `duplex.rs`   | A model that speaks while it listens.                |
//! | `live.rs`     | A model that writes down what it hears meanwhile.    |
//!
//! Two threads serve a connection. One reads the client's events, so that a
//! `response.cancel` counts at once, and the other answers them in order.
//!
//! What the API has and this does not: a turn is over after a silence, and
//! never by what was said (`semantic_vad`), nobody is asked whether they are
//! still there (`idle_timeout_ms`), and WebRTC is no way to connect.

mod answer;
mod duplex;
mod events;
mod intake;
mod live;
mod settings;
mod talk;

use std::io::BufReader;
use std::net::{Shutdown, TcpStream};
use std::time::Duration;

use super::api::Server;
use super::http::Request;
use super::websocket::{Receiver, Sender};
use duplex::Duplex;
pub use duplex::Listening;
use events::{Mail, Outbox};
use live::Live;
use settings::Purpose;
use talk::Talk;

/// How long a client may take to leave once the server has said goodbye.
const GOODBYE: Duration = Duration::from_secs(2);

/// Holds the session that `request` began on `stream`, until the client leaves.
/// `reader` has what came after the request.
pub fn serve(server: &Server, request: &Request, reader: BufReader<TcpStream>, stream: TcpStream) {
    let Ok(writer) = stream.try_clone() else {
        return;
    };
    let sender = Sender::new(writer);
    let out = Outbox::new(&sender, server);
    let mail = Mail::default();
    let purpose = match request.query_value("intent") {
        Some("transcription") => Purpose::Dictation,
        _ => Purpose::Talk,
    };
    std::thread::scope(|scope| {
        let read = || mail.read(Receiver::new(reader), &out);
        let reading = std::thread::Builder::new().name("smallm-realtime".to_string());
        if reading.spawn_scoped(scope, read).is_err() {
            return;
        }
        if let Some(listening) = &server.listening {
            Duplex::new(server, listening, &mail, &out).run();
        } else if let Some(ears) = server.live(purpose == Purpose::Dictation) {
            Live::new(server, ears, &mail, &out).run();
        } else {
            match Talk::new(server, purpose, &mail, &out) {
                Ok(mut talk) => talk.run(),
                Err(message) => {
                    out.error(&message.into(), None);
                }
            }
        }
        sender.close(1000, "");
        let _ = stream.shutdown(Shutdown::Write);
        mail.end(GOODBYE);
        // This wakes the thread that reads, if it still waits.
        let _ = stream.shutdown(Shutdown::Both);
    });
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use smallm::audio::wav;
    use smallm::json::Json;
    use smallm::media::Projector;
    use smallm::speech::{Listener, Options, Voice};
    use smallm::{Session, SessionConfig};

    use super::super::api::Server;
    use super::super::pool::Pool;
    use super::super::response::to_base64;
    use super::super::speech::{Speaking, Talker};
    use super::super::testing::{Line, listen, server, test_model};
    use super::Listening;

    /// The text at `path` in an event.
    pub fn text(event: &Json, path: &str) -> String {
        let found = path
            .split('.')
            .try_fold(event, |json, name| match name.parse() {
                Ok(index) => json.as_array()?.get::<usize>(index),
                Err(_) => json.get(name),
            });
        match found {
            Some(Json::String(text)) => text.clone(),
            Some(other) => other.to_text(),
            None => format!("no {path} in {}", event.to_text()),
        }
    }

    /// The types of `events`, each once where several follow each other.
    pub fn kinds(events: &[Json]) -> Vec<String> {
        let mut kinds: Vec<String> = events.iter().map(|event| text(event, "type")).collect();
        kinds.dedup();
        kinds
    }

    /// The deltas of the type `kind`, put together.
    pub fn deltas(events: &[Json], kind: &str) -> String {
        let of_kind = events.iter().filter(|event| text(event, "type") == kind);
        of_kind.map(|event| text(event, "delta")).collect()
    }

    pub fn append(line: &mut Line, samples: &[f32]) {
        for piece in samples.chunks(4_800) {
            let sound = to_base64(&wav::pcm16(piece));
            line.send(
                "input_audio_buffer.append",
                &format!("\"audio\":\"{sound}\""),
            );
        }
    }

    fn say(line: &mut Line, words: &str) {
        let content = format!("[{{\"type\":\"input_text\",\"text\":\"{words}\"}}]");
        let item = format!("{{\"type\":\"message\",\"role\":\"user\",\"content\":{content}}}");
        line.send("conversation.item.create", &format!("\"item\":{item}"));
    }

    /// LFM3-Omni with its ears and its voice, and a question that it asks
    /// itself aloud.
    fn omni(question: &str) -> Option<(Server, Vec<f32>)> {
        let model = test_model("LFM3-Omni-2B-Q4_K_M.gguf")?;
        let projector = test_model("mmproj-LFM3-Omni-2B-Q8_0.gguf")?;
        let mut server = server(&model, 2048);
        let projector = Arc::new(Projector::open(&projector).unwrap());
        let voice = Voice::new(Arc::clone(&server.model), Arc::clone(&projector)).unwrap();
        let options = voice.options();
        let mut session = server.pool.as_ref().unwrap().take(&[], None);
        let spoken = voice.speak(&mut session, question, &options, |_| true);
        drop(session);
        server.encoders = Some(projector);
        server.speaking = Some(Speaking::new(Talker::Voice(Box::new(voice)), options));
        Some((server, spoken.unwrap().samples))
    }

    const AT_24: &str =
        r#""session":{"audio":{"input":{"format":{"type":"audio/pcm","rate":24000}}}}"#;

    #[test]
    fn a_session_is_a_conversation_in_text_and_speech() {
        let Some((server, question)) = omni("What is the capital of Germany?") else {
            return;
        };
        let line = &mut Line::open(listen(server, None), "/v1/realtime", &[]);
        assert!(line.status.contains("101"), "{}", line.status);
        let session = &line.until("session.created")[0];
        assert_eq!(text(session, "session.object"), "realtime.session");
        assert_eq!(text(session, "session.audio.input.format.rate"), "16000");
        line.send(
            "session.update",
            r#""session":{"output_modalities":["text"]}"#,
        );
        line.until("session.updated");

        // In text, with every event that OpenAI's clients wait for.
        say(line, "What is the capital of France? Answer in one word.");
        let item = line.until("conversation.item.done").pop().unwrap();
        assert_eq!(text(&item, "previous_item_id"), "null");
        assert_eq!(text(&item, "item.content.0.type"), "input_text");
        line.send("response.create", "");
        let events = line.until("response.done");
        let expected = [
            "response.created",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.done",
        ];
        assert_eq!(kinds(&events), expected);
        let done = events.last().unwrap();
        let answer = text(done, "response.output.0.content.0.text");
        assert!(answer.contains("Paris"), "{answer}");
        assert_eq!(answer, deltas(&events, "response.output_text.delta"));
        assert_eq!(text(done, "response.status"), "completed");

        // Aloud, to a question that is asked aloud. The conversation goes on.
        line.send("session.update", AT_24);
        line.until("session.updated");
        append(line, &question);
        let own = r#""response":{"output_modalities":["audio"],"max_output_tokens":60}"#;
        line.send("response.create", own);
        let events = line.until("response.done");
        let opening = [
            "input_audio_buffer.committed",
            "conversation.item.added",
            "conversation.item.done",
            "response.created",
        ];
        assert_eq!(kinds(&events)[..4], opening);
        let last = text(done, "response.output.0.id");
        assert_eq!(text(&events[0], "previous_item_id"), last);
        let done = events.last().unwrap();
        let transcript = text(done, "response.output.0.content.0.transcript");
        assert!(transcript.contains("Berlin"), "{transcript}");
        let said = deltas(&events, "response.output_audio_transcript.delta");
        assert_eq!(transcript, said);
        assert!(deltas(&events, "response.output_audio.delta").len() > 40_000);

        // Nothing is left to answer, and the session goes on after an error.
        line.send("response.create", "");
        let error = line.until("error").pop().unwrap();
        assert_eq!(text(&error, "error.type"), "conversation_empty");

        // An answer on the side leaves no trace, and a canceled one ends.
        say(line, "Write a long story about the sea.");
        line.send(
            "response.create",
            r#""response":{"conversation":"none","max_output_tokens":3}"#,
        );
        let events = line.until("response.done");
        let done = events.last().unwrap();
        assert_eq!(text(done, "response.usage.output_tokens"), "3");
        assert_eq!(
            text(done, "response.status_details.reason"),
            "max_output_tokens"
        );
        line.send("response.create", "");
        line.until("response.output_text.delta");
        line.send("response.cancel", "");
        let done = line.until("response.done").pop().unwrap();
        assert_eq!(text(&done, "response.status"), "cancelled");
        assert_eq!(text(&done, "response.output.0.status"), "cancelled");
    }

    #[test]
    fn the_server_finds_the_turns_of_a_conversation() {
        let Some((server, question)) = omni("What is the capital of Germany?") else {
            return;
        };
        let line = &mut Line::open(listen(server, None), "/v1/realtime", &[]);
        line.until("session.created");
        let session = r#""session":{"output_modalities":["audio"],"max_output_tokens":80,
            "audio":{"input":{"format":{"type":"audio/pcm","rate":24000},
                              "turn_detection":{"type":"server_vad"}}}}"#;
        line.send("session.update", session);
        line.until("session.updated");

        // The client sends nothing but its sound.
        let pause = vec![0.0; 24_000];
        let ask = |line: &mut Line| {
            for sound in [&pause, &question, &pause] {
                append(line, sound);
            }
        };
        ask(line);
        let events = line.until("response.done");
        let turn = [
            "input_audio_buffer.speech_started",
            "input_audio_buffer.speech_stopped",
            "input_audio_buffer.committed",
            "conversation.item.added",
            "conversation.item.done",
            "response.created",
        ];
        assert_eq!(kinds(&events)[..6], turn);
        let item = text(&events[0], "item_id");
        let is_it = |event: &Json| text(event, "item_id") == item;
        assert!(events[1..3].iter().all(is_it));
        let start: usize = text(&events[0], "audio_start_ms").parse().unwrap();
        assert!((600..1_000).contains(&start), "{start}");
        let transcript = |events: &[Json]| {
            let done = events.last().unwrap();
            assert_eq!(text(done, "response.status"), "completed");
            text(done, "response.output.0.content.0.transcript")
        };
        let answer = transcript(&events);
        assert!(answer.contains("Berlin"), "{answer}");

        // Someone who speaks up ends an answer, and gets one of their own.
        say(line, "Tell me a long story about the sea.");
        let long = r#""response":{"max_output_tokens":1000}"#;
        line.send("response.create", long);
        // By the fourth piece half a second of it was said.
        for _ in 0..4 {
            line.until("response.output_audio.delta");
        }
        ask(line);
        let events = line.until("response.done");
        assert!(kinds(&events).contains(&turn[0].to_string()));
        let done = events.last().unwrap();
        assert_eq!(text(done, "response.status"), "cancelled");
        let reason = text(done, "response.status_details.reason");
        assert_eq!(reason, "turn_detected");
        let story = text(done, "response.output.0.id");
        let events = line.until("response.done");
        assert_eq!(kinds(&events)[..5], turn[1..]);
        let answer = transcript(&events);
        assert!(answer.contains("Berlin"), "{answer}");

        // The client says how much of the story was heard.
        let mut cut = |end: &str, answer: &str| {
            let members = format!(r#""item_id":"{story}","content_index":0,"audio_end_ms":{end}"#);
            line.send("conversation.item.truncate", &members);
            line.until(answer).pop().unwrap()
        };
        let whole = cut("600000", "error");
        assert!(text(&whole, "error.message").contains("after the end of the audio"));
        for end in ["400", "0"] {
            let shown = cut(end, "conversation.item.truncated");
            assert_eq!(text(&shown, "item_id"), story);
            assert_eq!(text(&shown, "audio_end_ms"), end);
        }
        let gone = cut("0", "error");
        assert!(text(&gone, "error.message").contains("no spoken answer"));
        say(line, "What is the capital of France?");
        line.send("response.create", "");
        let answer = transcript(&line.until("response.done"));
        assert!(answer.contains("Paris"), "{answer}");
    }

    #[test]
    fn a_session_goes_on_when_its_context_is_full() {
        let Some(model) = test_model("qwen2.5-0.5b-instruct-q4_k_m.gguf") else {
            return;
        };
        let line = &mut Line::open(listen(server(&model, 512), None), "/v1/realtime", &[]);
        let remark = "The weather was much the same as on every other day of that long summer.";
        for turn in 0..4 {
            // The third turn alone is more than the context holds.
            for _ in 0..[8, 8, 60, 1][turn] {
                say(line, remark);
            }
            say(line, "Now answer with the word yes.");
            line.send("response.create", r#""response":{"max_output_tokens":4}"#);
            let done = line.until("response.done").pop().unwrap();
            assert_ne!(text(&done, "response.status"), "failed", "{turn}");
            let read: usize = text(&done, "response.usage.input_tokens").parse().unwrap();
            assert!((40..=448).contains(&read), "{turn}: {read}");
            let answer = text(&done, "response.output.0.content.0.text");
            assert!(answer.to_lowercase().contains("yes"), "{turn}: {answer}");
        }
    }

    #[test]
    fn a_session_calls_tools() {
        let Some((server, _)) = omni("Hello.") else {
            return;
        };
        let line = &mut Line::open(listen(server, None), "/v1/realtime", &[]);
        let tool = r#"{"type":"function","name":"get_weather","description":"The weather of a city",
            "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}"#;
        let session = format!(
            r#""session":{{"output_modalities":["text"],"tool_choice":"required","tools":[{tool}]}}"#
        );
        line.send("session.update", &session);
        line.until("session.updated");
        say(line, "What is the weather in Oslo?");
        line.send("response.create", "");
        let events = line.until("response.done");
        let call = events
            .iter()
            .find(|event| text(event, "type") == "response.function_call_arguments.done");
        let call = call.expect("a call");
        assert_eq!(text(call, "name"), "get_weather");
        let arguments = text(call, "arguments");
        assert!(arguments.contains("Oslo"), "{}", call.to_text());
        // They came as they were written.
        let kind = "response.function_call_arguments.delta";
        let parts = events.iter().filter(|event| text(event, "type") == kind);
        let parts: Vec<String> = parts.map(|event| text(event, "delta")).collect();
        assert!(parts.len() > 2 && parts.concat() == arguments, "{parts:?}");
        let output = format!(
            r#""item":{{"type":"function_call_output","call_id":"{}","output":"Snow, -4 degrees"}}"#,
            text(call, "call_id")
        );
        line.send("conversation.item.create", &output);
        line.send(
            "response.create",
            r#""response":{"tool_choice":"none","max_output_tokens":60}"#,
        );
        let done = line.until("response.done").pop().unwrap();
        let answer = text(&done, "response.output.0.content.0.text").to_lowercase();
        assert!(answer.contains("snow") || answer.contains("4"), "{answer}");
    }

    #[test]
    fn a_session_writes_sounds_down() {
        let Some((server, sound)) = omni("The library closes at nine.") else {
            return;
        };
        let path = "/v1/realtime?intent=transcription";
        let line = &mut Line::open(listen(server, None), path, &[]);
        let session = &line.until("session.created")[0];
        assert_eq!(
            text(session, "session.object"),
            "realtime.transcription_session"
        );
        line.send("session.update", AT_24);
        line.until("session.updated");
        // Twice, since a session takes any number of them.
        for _ in 0..2 {
            append(line, &sound);
            line.send("input_audio_buffer.commit", "");
            let events = line.until("conversation.item.input_audio_transcription.completed");
            let done = events.last().unwrap();
            assert_eq!(text(done, "item_id"), text(&events[0], "item_id"));
            let transcript = text(done, "transcript");
            assert!(transcript.contains("library closes at"), "{transcript}");
        }
        line.send("response.create", "");
        let error = line.until("error").pop().unwrap();
        assert!(text(&error, "error.message").contains("not supported in a transcription session"));
    }

    #[test]
    fn a_model_speaks_while_it_listens() {
        let files = [
            "speech/hibiki-1b-Q8_0.gguf",
            "speech/mmproj-hibiki-1b-BF16.gguf",
        ];
        let [Some(model), Some(projector)] = files.map(test_model) else {
            return;
        };
        let line = &mut Line::open(
            listen(interpreter(&model, &projector), None),
            "/v1/realtime",
            &[],
        );
        let session = &line.until("session.created")[0];
        assert_eq!(text(session, "session.audio.input.format.rate"), "24000");
        line.send("input_audio_buffer.commit", "");
        let error = line.until("error").pop().unwrap();
        assert!(text(&error, "error.message").contains("no turn to commit"));
        // Each frame that is heard brings one, but for the first two, twice.
        for _ in 0..2 {
            append(line, &vec![0.0; 10 * 1_920 + 100]);
            let mut events = Vec::new();
            for _ in 0..8 {
                events.extend(line.until("response.output_audio.delta"));
            }
            assert_eq!(text(&events[0], "type"), "response.created");
            line.send("response.cancel", "");
            let done = line.until("response.done").pop().unwrap();
            assert_eq!(text(&done, "response.status"), "cancelled");
            assert_eq!(text(&done, "response.usage.output_tokens"), "10");
        }
    }

    /// A server of Hibiki.
    fn interpreter(model: &Path, projector: &Path) -> Server {
        let model = Arc::new(smallm::Model::load(model).unwrap());
        let projector = Arc::new(Projector::open(projector).unwrap());
        let listener = Listener::new(Arc::clone(&model), projector).unwrap();
        let config = SessionConfig {
            n_ctx: 100,
            threads: 4,
            ..Default::default()
        };
        let session = Session::new(Arc::clone(&model), config).unwrap();
        let listening = Listening {
            options: Options::default(),
            pool: Pool::new(session, 1, false),
            listener,
        };
        Server::for_listening(model, listening)
    }
}
