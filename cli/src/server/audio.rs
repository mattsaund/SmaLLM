//! OpenAI's audio endpoints.
//!
//! | Method | Path               | Purpose                              |
//! |--------|--------------------|--------------------------------------|
//! | POST   | `/v1/audio/speech` | Says a text, with a speech model.    |
//!
//! A speech model (OuteTTS) is served with its vocoder, which `--vocoder`
//! names or which is found beside it. Its contexts are those of the pool, so
//! requests speak at the same time, and only the vocoder takes turns.

use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use smallm::audio::wav;
use smallm::json::Json;
use smallm::model::Vocoder;
use smallm::speech::{Options, Speech};

use super::api::{Server, parse_body, send_error};
use super::http::{self, Client, Request};

/// What a speech model speaks with.
pub struct Speaking {
    pub speech: Speech,
    pub vocoder: Mutex<Vocoder>,
}

impl Server {
    /// Handles `/v1/audio/speech` in OpenAI's shape: `{"input": text}` to a
    /// WAV file of the speech, or with `"response_format": "pcm"` to its
    /// 16-bit samples alone. As in llama.cpp's server, WAV is the default,
    /// since there is no MP3 here, and `seed`, `temperature` and `top_k` may
    /// be given. `voice`, `speed` and `instructions` change nothing.
    pub(super) fn speech(&self, request: &Request, out: &mut impl Client) -> std::io::Result<()> {
        let (Some(speaking), Some(pool)) = (&self.speaking, &self.pool) else {
            let message = "this model does not speak. Serve OuteTTS, with its vocoder (--vocoder)";
            return send_error(out, 400, message);
        };
        let body = match parse_body(request) {
            Ok(body) => body,
            Err(message) => return send_error(out, 400, &message),
        };
        let input = body.get("input").or_else(|| body.get("prompt"));
        let Some(text) = input.and_then(Json::as_str) else {
            return send_error(out, 400, "'input' must be a string");
        };
        let raw = match body.get("response_format").and_then(Json::as_str) {
            None | Some("wav") => false,
            Some("pcm") => true,
            Some(_) => return send_error(out, 400, "'response_format' is 'wav' or 'pcm'"),
        };
        // A stream of the sound is the sound itself, sent at the end.
        if !matches!(
            body.get("stream_format").and_then(Json::as_str),
            None | Some("audio")
        ) {
            return send_error(out, 400, "'stream_format' is 'audio' or none");
        }
        let options = match self.speech_options(&body) {
            Ok(options) => options,
            Err(message) => return send_error(out, 400, &message),
        };
        let prompt = match speaking.speech.prompt(text) {
            Ok(prompt) => prompt,
            Err(error) => return send_error(out, 400, &error.to_string()),
        };
        let mut session = pool.take(&prompt);
        let written = speaking
            .speech
            .codes(&mut session, text, &options, |_| !out.gone());
        drop(session);
        let spoken = written.and_then(|written| {
            let mut vocoder = speaking
                .vocoder
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            speaking.speech.wave(&mut vocoder, written)
        });
        let spoken = match spoken {
            Ok(spoken) => spoken,
            Err(error) => return send_error(out, 400, &error.to_string()),
        };
        let written = &spoken.written;
        eprintln!(
            "speech-{}: {:.2} s of speech, {} tokens at {:.1} tok/s, prompt {} tokens (+{} reused)",
            self.unique_id(),
            spoken.seconds(),
            written.generated_tokens,
            written.generated_tokens as f64 / written.generate_time.as_secs_f64().max(1e-9),
            written.prompt_tokens - written.reused_tokens,
            written.reused_tokens,
        );
        match raw {
            true => {
                let kind = format!("audio/pcm;rate={};encoding=signed-int;bits=16", spoken.rate);
                http::respond(out, 200, &kind, &wav::pcm16(&spoken.samples))
            }
            false => http::respond(
                out,
                200,
                "audio/wav",
                &wav::write(&spoken.samples, spoken.rate),
            ),
        }
    }

    /// How a request speaks: the speech defaults, with its own seed,
    /// temperature and top-k if it gives them.
    fn speech_options(&self, body: &Json) -> Result<Options, String> {
        let mut options = Options::default();
        let number = |name: &str| match body.get(name) {
            None | Some(Json::Null) => Ok(None),
            Some(value) => value
                .as_f64()
                .map(Some)
                .ok_or_else(|| format!("'{name}' must be a number")),
        };
        let sampler = &mut options.sampler;
        if let Some(temperature) = number("temperature")? {
            sampler.temperature = temperature as f32;
        }
        if let Some(top_k) = number("top_k")? {
            sampler.top_k = top_k.max(0.0) as usize;
        }
        let clock = SystemTime::now().duration_since(UNIX_EPOCH);
        let clock = clock.map_or(0, |time| time.as_nanos() as u64);
        sampler.seed = match number("seed")? {
            Some(seed) => seed as u64,
            None => self.seed.unwrap_or(clock),
        };
        Ok(options)
    }
}
