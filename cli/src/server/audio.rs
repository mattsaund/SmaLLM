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

use std::time::{SystemTime, UNIX_EPOCH};

use smallm::audio::wav::{self, Sound};
use smallm::chat::{Message, Role};
use smallm::generate::{self, Options};
use smallm::json::Json;
use smallm::media::{Attachment, Kind};

use super::api::{Server, send_error, send_json};
use super::form;
use super::http::{self, Client, Request};
use crate::commands::sound;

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
    /// named `.pcm`, and maybe `prompt`, `language`, `temperature` and
    /// `response_format`, `json` for `{"text": ...}` or `text`. The model
    /// is asked as llama.cpp's server asks it: the question, then the sound.
    pub(super) fn transcription(
        &self,
        request: &Request,
        out: &mut impl Client,
    ) -> std::io::Result<()> {
        let (Some(pool), Some(format)) = (&self.pool, &self.template) else {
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
        let attachments = match self.hear(&[sound], pool.n_ctx()) {
            Ok(attachments) => attachments,
            Err(message) => return send_error(out, 400, &message),
        };
        let mut question = field("prompt")
            .filter(|prompt| !prompt.is_empty())
            .unwrap_or_else(|| sound::TRANSCRIBE.to_string());
        if let Some(language) = field("language").filter(|language| !language.is_empty()) {
            question.push_str(&format!(" (language: {language})"));
        }
        question.push_str(attachments[0].marker());
        let messages = [Message::new(Role::User, question)];
        let tokenizer = self.model.tokenizer();
        let prompt = match generate::chat_prompt(tokenizer, format, &messages, &attachments) {
            Ok(prompt) => prompt,
            Err(error) => return send_error(out, 400, &error.to_string()),
        };
        if prompt.len() >= pool.n_ctx() {
            let message = "the prompt does not fit in the context window";
            return send_error(out, 400, message);
        }
        let mut sampler = self.sampler.clone();
        if let Some(temperature) = field("temperature").and_then(|t| t.parse().ok()) {
            sampler.temperature = temperature;
        }
        let clock = SystemTime::now().duration_since(UNIX_EPOCH);
        sampler.seed = self
            .seed
            .unwrap_or(clock.map_or(0, |time| time.as_nanos() as u64));
        let options = Options {
            max_tokens: pool.n_ctx(),
            sampler,
            reasoning: true,
            ..Options::default()
        };
        let mut session = pool.take(prompt.tokens());
        let mut text = String::new();
        let stats = generate::run_prompt_with(&mut session, &prompt, &options, |piece| {
            if !piece.reasoning {
                text.push_str(piece.text);
            }
            !out.gone()
        });
        drop(session);
        let stats = match stats {
            Ok(stats) => stats,
            Err(error) => return send_error(out, 500, &error.to_string()),
        };
        self.log(&format!("transcription-{}", self.unique_id()), &stats);
        let text = text.trim();
        match raw {
            true => http::respond(out, 200, "text/plain; charset=utf-8", text.as_bytes()),
            false => send_json(out, 200, &Json::object([("text", Json::string(text))])),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::response::to_base64;
    use super::super::testing::{ask, server, test_model};
    use super::*;

    // This runs a real model from the folder in `SMALLM_TEST_MODELS`, as the
    // golden tests do, and is skipped without it.

    #[test]
    fn sounds_are_heard_in_chats_and_written_down() {
        let (Some(model), Some(encoders)) = (
            test_model("Llama-3.2-1B-Instruct-Q4_K_M.gguf"),
            test_model("mmproj-ultravox-v0_5-llama-3_2-1b-f16.gguf"),
        ) else {
            return;
        };
        let mut server = server(&model, 1024);
        let json = "application/json";
        let jfk =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/golden/hear/jfk.wav");
        let jfk = std::fs::read(jfk).unwrap();
        let chat = |sound: &[u8]| {
            let data = to_base64(sound);
            let body = format!(
                r#"{{"messages": [{{"role": "user", "content": [
                    {{"type": "text", "text": "Who said this?"}},
                    {{"type": "input_audio", "input_audio": {{"data": "{data}"}}}}]}}],
                    "max_tokens": 4, "temperature": 0}}"#
            );
            body.into_bytes()
        };
        // Without its encoders, a model does not hear.
        let (status, _, answer) = ask(&server, "/v1/chat/completions", json, &chat(&jfk));
        assert_eq!(status, 400, "{}", String::from_utf8_lossy(&answer));
        let encoders = sound::open_projector(encoders.to_str().unwrap(), 0).unwrap();
        server.encoders = Some(encoders.into());
        let (status, _, answer) = ask(&server, "/v1/chat/completions", json, &chat(&jfk));
        let answer = String::from_utf8_lossy(&answer).into_owned();
        assert!(status == 200 && answer.contains("\"content\""), "{answer}");
        // A form, as OpenAI's clients send it.
        let mut body = b"--b\r\nContent-Disposition: form-data; name=\"file\"; \
            filename=\"jfk.wav\"\r\n\r\n"
            .to_vec();
        body.extend_from_slice(&jfk);
        body.extend_from_slice(
            b"\r\n--b\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n\
              text\r\n--b--\r\n",
        );
        let form = "multipart/form-data; boundary=b";
        let (status, kind, text) = ask(&server, "/v1/audio/transcriptions", form, &body);
        assert_eq!((status, kind.as_str()), (200, "text/plain; charset=utf-8"));
        assert!(!text.is_empty());
        // Seven minutes of silence make 2,618 rows, more than the context
        // holds: refused before they are encoded.
        let silence = wav::write(&vec![0.0; 7 * 60 * 1000], 1000);
        let start = std::time::Instant::now();
        let (status, _, answer) = ask(&server, "/v1/chat/completions", json, &chat(&silence));
        let answer = String::from_utf8_lossy(&answer).into_owned();
        assert!(status == 400 && answer.contains("2618 rows"), "{answer}");
        assert!(start.elapsed().as_secs() < 2, "the sound was encoded");
    }
}
