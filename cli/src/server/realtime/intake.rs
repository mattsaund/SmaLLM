//! The sound of the client until it is a message.
//!
//! A client that knows when someone speaks commits what they said by itself.
//! For one that does not, the server listens for turns (`turn_detection`), and
//! tells the client of each as it begins and ends. While nobody speaks, only
//! the last moment of the sound is kept, which may be the breath before a word.

use std::collections::VecDeque;
use std::io::Write;

use smallm::audio::vad::{Turn, Turns};
use smallm::audio::wav::Sound;
use smallm::json::Json;

use super::events::{Mail, Outbox};
use super::settings::{Detection, Settings};

/// Listens for turns, if the client wants that, and knows what time it is in
/// the sound of the session.
pub struct Ear {
    rate: u32,
    /// The samples at this rate so far, and the seconds at others before them.
    heard: usize,
    earlier: f64,
    detector: Option<(Detection, Turns)>,
    /// The sample that the detector counts from.
    origin: usize,
    /// The end of the last turn. None begins before it.
    done: usize,
}

impl Ear {
    pub fn new(rate: u32) -> Ear {
        Ear {
            rate,
            heard: 0,
            earlier: 0.0,
            detector: None,
            origin: 0,
            done: 0,
        }
    }

    /// The samples at this rate so far.
    pub fn heard(&self) -> usize {
        self.heard
    }

    fn detection(&self) -> Option<Detection> {
        self.detector.as_ref().map(|(detection, _)| *detection)
    }

    /// Follows what the session is set to now. What was learned of the room
    /// stays as long as the rate of the sound does.
    pub fn set(&mut self, settings: &Settings) {
        if settings.rate != self.rate {
            self.earlier += self.heard as f64 / f64::from(self.rate);
            (self.rate, self.heard, self.done) = (settings.rate, 0, 0);
            self.detector = None;
        }
        let before = self.detector.take();
        self.detector = settings.detection.map(|detection| {
            let turns = match before {
                Some((_, mut turns)) => {
                    turns.set_rules(detection.rules);
                    turns
                }
                None => {
                    self.origin = self.heard;
                    Turns::new(self.rate, detection.rules)
                }
            };
            (detection, turns)
        });
    }

    /// Hears `samples`, and returns the turns that were found, with the sound
    /// before each that belongs to it. Their numbers are those of the samples
    /// at this rate.
    pub fn hear(&mut self, samples: &[f32]) -> Vec<Turn> {
        self.heard += samples.len();
        let Some((detection, turns)) = &mut self.detector else {
            return Vec::new();
        };
        let padding = detection.padding.as_secs_f64() * f64::from(self.rate);
        let origin = self.origin;
        let mut found = turns.hear(samples);
        for turn in &mut found {
            match turn {
                Turn::Began(at) => {
                    *at = (origin + *at)
                        .saturating_sub(padding as usize)
                        .max(self.done);
                }
                Turn::Ended(at) => {
                    *at += origin;
                    self.done = *at;
                }
            }
        }
        found
    }

    /// Hears the last `count` samples as if they had not come yet.
    fn rewind(&mut self, count: usize) {
        self.heard -= count;
        self.origin = self.origin.min(self.heard);
    }

    /// Forgets the turn that someone is in, which is over for another reason
    /// than silence.
    pub fn forget(&mut self) {
        self.done = self.heard;
        if let Some((_, turns)) = &mut self.detector {
            turns.forget();
        }
    }

    /// Tells the client of `turn`, which the message `item` is made of.
    pub fn tell<W: Write>(&self, out: &Outbox<'_, W>, turn: Turn, item: &str) {
        let (kind, member, at) = match turn {
            Turn::Began(at) => ("input_audio_buffer.speech_started", "audio_start_ms", at),
            Turn::Ended(at) => ("input_audio_buffer.speech_stopped", "audio_end_ms", at),
        };
        let time = self.earlier + at as f64 / f64::from(self.rate);
        let members = [
            (member, Json::Number((1000.0 * time).round())),
            ("item_id", Json::string(item)),
        ];
        out.send(kind, members);
    }
}

/// The sound that came in and is no message yet.
pub struct Intake {
    ear: Ear,
    /// The newest samples. The last of them is the last that came.
    sound: Sound,
    /// What the ear found in it that nobody looked at yet.
    found: VecDeque<Turn>,
    /// While someone speaks, the name that their message will have.
    name: Option<String>,
    /// The number of the last event that had sound.
    number: u64,
}

impl Intake {
    /// Takes sound of `rate` samples a second.
    pub fn new(rate: u32) -> Intake {
        Intake {
            ear: Ear::new(rate),
            sound: Sound {
                samples: Vec::new(),
                rate,
            },
            found: VecDeque::new(),
            name: None,
            number: 0,
        }
    }

    /// Follows what the session is set to now.
    pub fn set(&mut self, settings: &Settings) {
        let detected = self.ear.detection().is_some();
        self.ear.set(settings);
        if self.sound.rate != settings.rate {
            self.sound.rate = settings.rate;
            self.sound.samples.clear();
        }
        match settings.detection {
            // What waits for a commit may be a turn.
            Some(_) if !detected => {
                let samples = std::mem::take(&mut self.sound.samples);
                self.ear.rewind(samples.len());
                self.hear(samples, self.number);
            }
            // Between two turns there is nothing to commit.
            None if detected && self.name.is_none() => self.sound.samples.clear(),
            _ => {}
        }
    }

    /// The sound so far.
    pub fn sound(&self) -> &Sound {
        &self.sound
    }

    /// The number of the last event that had sound.
    pub fn number(&self) -> u64 {
        self.number
    }

    /// Whether someone is in the middle of a turn that the server listens to.
    pub fn is_speaking(&self) -> bool {
        self.ear.detection().is_some() && self.name.is_some()
    }

    /// Whether there is nothing to make a message of.
    pub fn is_empty(&self) -> bool {
        match self.ear.detection() {
            Some(_) => !self.is_speaking(),
            None => self.sound.samples.is_empty(),
        }
    }

    /// Takes in the sound of the event `number`, and looks for turns in it.
    pub fn hear(&mut self, samples: Vec<f32>, number: u64) {
        self.number = number;
        self.found.extend(self.ear.hear(&samples));
        self.sound.samples.extend(samples);
        if let Some(detection) = self.ear.detection() {
            if self.found.is_empty() && !self.is_speaking() {
                let kept = (detection.padding + Turns::LOOK_BACK).as_secs_f64();
                let kept = (kept * f64::from(self.sound.rate)) as usize;
                let more = self.sound.samples.len().saturating_sub(kept);
                self.sound.samples.drain(..more);
            }
        }
    }

    /// Gives the last `count` samples back, as if they had never come.
    pub fn undo(&mut self, count: usize) {
        self.sound
            .samples
            .truncate(self.sound.samples.len() - count);
        self.ear.rewind(count);
    }

    /// Where the sample of this number is among those that are here.
    fn place(&self, number: usize) -> usize {
        let count = self.sound.samples.len();
        let first = self.ear.heard() - count;
        number.saturating_sub(first).min(count)
    }

    /// Tells the client that someone began to speak, if that was found next.
    /// What came before is no part of a message.
    fn begin<W: Write>(&mut self, out: &Outbox<'_, W>) -> bool {
        let Some(&turn @ Turn::Began(at)) = self.found.front() else {
            return false;
        };
        self.found.pop_front();
        self.sound.samples.drain(..self.place(at));
        let name = out.id("item");
        self.ear.tell(out, turn, &name);
        self.name = Some(name);
        true
    }

    /// The next turn that is over: the name of its message, and its sound. The
    /// client is told of it, and of one that began.
    pub fn next_turn<W: Write>(&mut self, out: &Outbox<'_, W>) -> Option<(String, Sound)> {
        while self.begin(out) {}
        let turn @ Turn::Ended(at) = self.found.pop_front()? else {
            return None;
        };
        let rest = self.sound.samples.split_off(self.place(at));
        let samples = std::mem::replace(&mut self.sound.samples, rest);
        let name = self.name.take().unwrap_or_else(|| out.id("item"));
        self.ear.tell(out, turn, &name);
        let rate = self.sound.rate;
        Some((name, Sound { samples, rate }))
    }

    /// Ends the turn that someone is in, though they still speak.
    pub fn break_off(&mut self) {
        self.ear.forget();
        self.found.push_back(Turn::Ended(self.ear.heard()));
    }

    /// Hears what waits in `mail` already, and whether someone began to speak
    /// whom an answer gives way to. The client is told so at once.
    pub fn is_interrupted<W: Write>(&mut self, mail: &Mail, out: &Outbox<'_, W>) -> bool {
        let gives_way = |detection: Detection| detection.interrupts;
        if !self.ear.detection().is_some_and(gives_way) {
            return false;
        }
        let mut samples = Vec::new();
        if let Some(number) = mail.add_sound(&mut samples) {
            self.hear(samples, number);
        }
        let begins = |turn: &Turn| matches!(turn, Turn::Began(_));
        self.begin(out) || self.found.iter().any(begins)
    }

    /// All the sound there is for a message, with the name of that.
    pub fn take<W: Write>(&mut self, out: &Outbox<'_, W>) -> Option<(String, Sound)> {
        if self.is_empty() {
            return None;
        }
        let name = self.name.take().unwrap_or_else(|| out.id("item"));
        let (samples, rate) = (std::mem::take(&mut self.sound.samples), self.sound.rate);
        self.clear();
        Some((name, Sound { samples, rate }))
    }

    /// Drops the sound, and the turn that someone is in.
    pub fn clear(&mut self) {
        self.sound.samples.clear();
        self.found.clear();
        self.name = None;
        self.ear.forget();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use smallm::audio::wav;
    use smallm::{Model, Session, SessionConfig};

    use super::super::super::api::Server;
    use super::super::super::pool::Pool;
    use super::super::super::testing::small_model;
    use super::super::super::websocket::Sender;
    use super::super::events::Event;
    use super::super::settings::Purpose;
    use super::*;

    /// "And so, my fellow Americans," until 2.2 s and "ask not." from 3.3 to
    /// 4.4 s, at 16 kHz.
    const SPEECH: &[u8] = include_bytes!("../../../../tests/golden/hear/jfk.wav");

    fn speech() -> Vec<f32> {
        let mut samples = wav::read(SPEECH).unwrap().samples;
        samples.resize(6 * 16_000, 0.0);
        samples
    }

    fn settings(rate: u32, detection: &str) -> Settings {
        let mut settings = Settings::new(Purpose::Talk, rate);
        let change = format!(r#"{{"audio": {{"input": {{"turn_detection": {detection}}}}}}}"#);
        settings
            .update(&Json::parse(&change).unwrap(), false)
            .unwrap();
        settings
    }

    /// What the server sends, where the test can read it.
    #[derive(Clone, Default)]
    struct Wire(Arc<Mutex<Vec<u8>>>);

    impl Write for Wire {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Wire {
        /// The events since the last time: the kind of each, its time in
        /// milliseconds and its item.
        fn events(&self) -> Vec<(String, f64, String)> {
            let bytes = std::mem::take(&mut *self.0.lock().unwrap());
            let text = String::from_utf8_lossy(&bytes);
            let event = |(at, _)| {
                let end = at + text[at..].find('}').unwrap() + 1;
                let event = Json::parse(&text[at..end]).unwrap();
                let word = |name| event.get(name).and_then(Json::as_str).unwrap().to_string();
                let time = event.get("audio_start_ms").or(event.get("audio_end_ms"));
                let time = time.and_then(Json::as_f64).unwrap();
                (word("type"), time, word("item_id"))
            };
            text.match_indices("{\"type\"").map(event).collect()
        }
    }

    /// Calls `check` with an outbox, and with what comes out of it.
    fn with_outbox(check: impl FnOnce(&Outbox<'_, Wire>, &Wire)) {
        let model = Arc::new(Model::from_bytes(small_model()).unwrap());
        let config = SessionConfig {
            threads: 1,
            ..Default::default()
        };
        let session = Session::new(model.clone(), config).unwrap();
        let server = Server::new(model, Pool::new(session, 1, false), None);
        let wire = Wire::default();
        let sender = Sender::new(wire.clone());
        check(&Outbox::new(&sender, &server), &wire);
    }

    #[test]
    fn turns_become_messages() {
        let speech = speech();
        with_outbox(|out, wire| {
            let mut intake = Intake::new(16_000);
            intake.set(&settings(16_000, r#"{"type": "server_vad"}"#));
            let (mut turns, mut events) = (Vec::new(), Vec::new());
            // Twice, with a pause in which nothing is kept for long.
            for _ in 0..2 {
                for piece in speech.chunks(1_600) {
                    intake.hear(piece.to_vec(), 7);
                    turns.extend(intake.next_turn(out));
                    events.extend(wire.events());
                }
                assert!(intake.is_empty() && intake.sound().samples.len() <= 22_400);
            }
            assert_eq!(intake.number(), 7);
            let (began, ended) = (
                "input_audio_buffer.speech_started",
                "input_audio_buffer.speech_stopped",
            );
            let kinds: Vec<&str> = events.iter().map(|(kind, ..)| &kind[..]).collect();
            assert_eq!(kinds, [began, ended].repeat(4));
            assert_eq!(turns.len(), 4);
            for (turn, events) in turns.iter().zip(events.chunks(2)) {
                let (name, sound) = turn;
                assert!(*name == events[0].2 && *name == events[1].2);
                // The message is the sound between both times.
                let (from, to) = (events[0].1 * 16.0, events[1].1 * 16.0);
                let count = sound.samples.len() as f64;
                assert!(
                    (count - (to - from)).abs() <= 16.0,
                    "{count}: {from} to {to}"
                );
                let first = (from as usize) % speech.len();
                let whole = &speech[first..(first + sound.samples.len()).min(speech.len())];
                assert_eq!(sound.samples[..whole.len()], *whole);
            }
            // The second begins 0.3 s before its first word.
            assert!((2_900.0..3_100.0).contains(&events[2].1), "{}", events[2].1);
        });
    }

    #[test]
    fn the_client_may_end_a_turn() {
        let speech = speech();
        with_outbox(|out, wire| {
            let mut intake = Intake::new(16_000);
            // What came before the client asked for turns may be one.
            intake.hear(speech[..8_000].to_vec(), 1);
            assert!(!intake.is_empty());
            intake.set(&settings(16_000, r#"{"type": "server_vad"}"#));
            assert!(intake.next_turn(out).is_none() && intake.is_speaking());
            assert_eq!(wire.events()[0].1, 0.0);
            intake.hear(speech[8_000..16_000].to_vec(), 2);
            let (_, sound) = intake.take(out).unwrap();
            assert_eq!(sound.samples, speech[..16_000]);
            assert!(intake.is_empty() && intake.take(out).is_none());
            // They go on, which is another turn and has nothing of the first.
            intake.hear(speech[16_000..32_000].to_vec(), 3);
            assert!(intake.next_turn(out).is_none() && intake.is_speaking());
            assert!(wire.events()[0].1 >= 1_000.0);
            assert!(intake.sound().samples.len() <= 16_000);
            // One that is too long ends where it is.
            intake.break_off();
            let (_, sound) = intake.next_turn(out).unwrap();
            assert_eq!(sound.samples.last(), Some(&speech[31_999]));
            assert_eq!(wire.events()[0].1, 2_000.0);
            // Without turns all of it waits for a commit again.
            intake.set(&settings(16_000, "null"));
            intake.hear(vec![0.0; 100], 4);
            assert_eq!(intake.take(out).unwrap().1.samples, [0.0; 100]);
            assert!(intake.next_turn(out).is_none() && wire.events().is_empty());
        });
    }

    #[test]
    fn time_goes_on_at_another_rate() {
        let speech = speech();
        with_outbox(|out, wire| {
            let mut intake = Intake::new(8_000);
            let detection = r#"{"type": "server_vad", "prefix_padding_ms": 0}"#;
            intake.set(&settings(8_000, detection));
            intake.hear(vec![0.0; 24_000], 1);
            intake.set(&settings(16_000, detection));
            assert!(intake.sound().samples.is_empty());
            intake.hear(vec![0.0; 16_000], 2);
            intake.hear(speech.clone(), 3);
            assert_eq!(intake.next_turn(out).unwrap().1.rate, 16_000);
            // After three seconds at one rate and one at the other.
            let time = wire.events()[0].1;
            assert!((3_950.0..4_150.0).contains(&time), "{time}");
        });
    }

    #[test]
    fn an_answer_gives_way_if_the_client_wants_that() {
        let speech = speech();
        with_outbox(|out, wire| {
            for interrupts in [true, false] {
                let detection =
                    format!(r#"{{"type": "server_vad", "interrupt_response": {interrupts}}}"#);
                let mut intake = Intake::new(16_000);
                intake.set(&settings(16_000, &detection));
                let mail = Mail::default();
                assert!(!intake.is_interrupted(&mail, out));
                mail.take_in(None, Event::Sound(vec![0.0; 16_000]), 1);
                assert!(!intake.is_interrupted(&mail, out));
                mail.take_in(None, Event::Sound(speech[..16_000].to_vec()), 1);
                assert_eq!(intake.is_interrupted(&mail, out), interrupts);
                assert_eq!(wire.events().len(), usize::from(interrupts));
                // What was not listened to waits.
                mail.end(Duration::ZERO);
                let mut rest = Vec::new();
                assert_eq!(mail.add_sound(&mut rest).is_none(), interrupts);
            }
        });
    }
}
