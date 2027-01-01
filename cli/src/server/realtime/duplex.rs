//! A session with a model that speaks while it listens: Hibiki, who
//! interprets, and Moshi, who chats.
//!
//! There are no turns. The first sound opens a response that goes on until the
//! client cancels it: each 80 ms heard brings 80 ms of speech, and now and then
//! a word of its text. The next sound opens another. A response keeps a context
//! of the server's for as long as it is open, since the model has to go on from
//! what it heard.

use std::io::Write;
use std::time::{Duration, Instant};

use smallm::audio::resample::Resampler;
use smallm::generate::Finish;
use smallm::json::Json;
use smallm::speech::{Exchange, Listener, Options};

use super::super::api::Server;
use super::super::pool::{Pool, Taken};
use super::answer::{Answer, Usage};
use super::events::{Event, Fault, Mail, Outbox};
use super::settings::{Output, Purpose, Settings};

/// A model that speaks while it listens, and the contexts for that.
pub struct Listening {
    pub listener: Listener,
    pub pool: Pool,
    /// How it draws the tokens of its text.
    pub options: Options,
}

/// A session with such a model.
pub struct Duplex<'a, W> {
    server: &'a Server,
    listening: &'a Listening,
    mail: &'a Mail,
    out: &'a Outbox<'a, W>,
    id: String,
    settings: Settings,
    /// The response that is open.
    open: Option<Open<'a, W>>,
}

/// An open response.
struct Open<'a, W> {
    session: Taken<'a>,
    exchange: Exchange,
    /// Brings what is heard to the model's rate.
    ear: Resampler,
    answer: Answer<'a, W>,
    /// The frames so far, and the time they took.
    frames: usize,
    time: Duration,
}

impl<'a, W: Write> Duplex<'a, W> {
    pub fn new(
        server: &'a Server,
        listening: &'a Listening,
        mail: &'a Mail,
        out: &'a Outbox<'a, W>,
    ) -> Duplex<'a, W> {
        let mut settings = Settings::new(Purpose::Talk, Listener::RATE);
        settings.output = Output::Both;
        Duplex {
            server,
            listening,
            mail,
            out,
            id: out.id("sess"),
            settings,
            open: None,
        }
    }

    /// Answers the client's events until it leaves.
    pub fn run(&mut self) {
        self.show("session.created");
        while let Some(letter) = self.mail.next() {
            let result = match letter.event {
                Event::Sound(samples) => self.listen(&samples, letter.number),
                Event::Cancel => {
                    self.close();
                    Ok(())
                }
                Event::Other(kind, body) => self.handle(&kind, &body),
            };
            if let Err(fault) = result {
                self.out.error(&fault, letter.name.as_deref());
            }
        }
    }

    /// Sends the session as it is now, in an event of `kind`.
    fn show(&self, kind: &str) {
        let (id, model) = (&self.id, &self.server.model_id);
        // Hibiki speaks like the one it hears, and Moshi has a voice without
        // a name.
        let session = self.settings.to_json(id, model, Some((Listener::RATE, "")));
        self.out.send(kind, [("session", session)]);
    }

    fn handle(&mut self, kind: &str, body: &Json) -> Result<(), Fault> {
        let why = match kind {
            "session.update" => match self.update(body) {
                Ok(()) => return Ok(()),
                Err(why) => why,
            },
            // Nothing waits there.
            "input_audio_buffer.clear" => {
                self.out.send("input_audio_buffer.cleared", []);
                return Ok(());
            }
            "input_audio_buffer.commit" => {
                "the model answers while it listens, there is no turn to commit".to_string()
            }
            "conversation.item.create" => "the model only takes audio".to_string(),
            "response.create" => "the model answers while it listens, its response opens with the \
                                  first audio"
                .to_string(),
            other => return Err(format!("unknown event type: {other}").into()),
        };
        Err(format!("{kind}: {why}").into())
    }

    /// Takes new settings, of which only the rate of what is heard counts.
    fn update(&mut self, body: &Json) -> Result<(), String> {
        let change = body.get("session").ok_or("session must be an object")?;
        let mut settings = self.settings.clone();
        settings.update(change, self.open.is_some())?;
        if settings.purpose != Purpose::Talk {
            return Err("the model only holds \"realtime\" sessions".to_string());
        }
        if settings.rate != self.settings.rate && self.open.is_some() {
            return Err("the rate of the sound cannot change in the middle of it".to_string());
        }
        if settings.detection.is_some() {
            return Err("the model answers while it listens, there are no turns".to_string());
        }
        // It writes and speaks, whatever is asked for.
        settings.output = Output::Both;
        self.settings = settings;
        self.show("session.updated");
        Ok(())
    }

    /// Has the model hear `samples`, and sends what it says to them.
    fn listen(&mut self, samples: &[f32], number: u64) -> Result<(), Fault> {
        // What follows ends the response, so this is for nobody.
        if self.mail.is_canceled(number) {
            return Ok(());
        }
        let Listening {
            listener,
            pool,
            options,
        } = self.listening;
        let open = match &mut self.open {
            Some(open) => open,
            none => {
                let mut session = pool.take(&[], None);
                let mut options = options.clone();
                options.sampler.seed = self.server.any_seed();
                let exchange = listener.listen(&mut session, &options)?;
                none.insert(Open {
                    session,
                    exchange,
                    ear: Resampler::new(self.settings.rate, Listener::RATE),
                    answer: Answer::begin(self.out, Output::Both, None),
                    frames: 0,
                    time: Duration::ZERO,
                })
            }
        };
        let begun = Instant::now();
        let heard = open.ear.push(samples);
        let (answer, frames) = (&mut open.answer, &mut open.frames);
        let result = listener.hear(&mut open.session, &mut open.exchange, &heard, |said| {
            *frames = said.frames;
            answer.write(said.text) && answer.say(said.samples) && !self.mail.is_canceled(number)
        });
        open.time += begun.elapsed();
        if let Err(error) = result {
            open.answer.fail(&error.to_string());
            self.open = None;
        }
        Ok(())
    }

    /// Ends the open response, if there is one.
    fn close(&mut self) {
        let Some(mut open) = self.open.take() else {
            return;
        };
        let usage = Usage {
            wrote: open.frames,
            ..Usage::default()
        };
        open.answer.end(Finish::Canceled, usage);
        let seconds = open.frames as f64 * self.listening.listener.seconds_per_frame();
        let took = open.time;
        eprintln!(
            "{}: {seconds:.2} s heard and answered in {:.2} s",
            open.answer.id,
            took.as_secs_f64()
        );
        self.server.count(0, Duration::ZERO, open.frames, took);
    }
}

impl<W> Drop for Duplex<'_, W> {
    /// A client that leaves cancels nothing, and what it had is counted too.
    fn drop(&mut self) {
        if let Some(open) = &self.open {
            self.server.count(0, Duration::ZERO, open.frames, open.time);
        }
    }
}
