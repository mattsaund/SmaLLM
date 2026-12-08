//! OpenAI's audio endpoints, and sounds in chats.
//!
//! | Method | Path                       | Purpose                           |
//! |--------|----------------------------|-----------------------------------|
//! | POST   | `/v1/audio/speech`         | Says a text, with a speech model. |
//! | POST   | `/v1/audio/transcriptions` | Writes down what a sound says.    |
//!
//! A speech model (OuteTTS) is served with its vocoder, which `--vocoder`
//! names or which is found beside it. Its contexts are those of the pool, so
//! requests speak at the same time, and only the vocoder takes turns.
//!
//! A model that hears is served with its encoders, `--mmproj`. Sounds come
//! as files in a form to `/v1/audio/transcriptions`, and as `input_audio`
//! parts of the messages of `/v1/chat/completions`.

use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use smallm::audio::wav::{self, Sound};
use smallm::chat::{Format, Message, Role};
use smallm::generate::{self, Options as AnswerOptions};
use smallm::json::Json;
use smallm::media::Attachment;
use smallm::model::Vocoder;
use smallm::request::Job;
use smallm::speech::{Options, Speech};

use super::api::{Server, parse_body, send_error, send_json};
use super::http::{self, Client, Request};
use crate::commands::sound;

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

impl Server {
    /// The attachments of sounds, made by the model's encoders. Sounds whose
    /// rows would not fit in a context of `n_ctx` are refused before the
    /// work, since anyone may send a long one.
    fn hear(&self, sounds: &[Sound], n_ctx: usize) -> Result<Vec<Attachment>, String> {
        let projector = self.hearing.as_ref().ok_or(
            "this model does not hear sounds. Serve it with its encoders, an mmproj file (--mmproj)",
        )?;
        sound::fits(projector, sounds, n_ctx)?;
        let attach = |sound: &Sound| sound::attach(projector, sound, &self.model);
        sounds.iter().map(attach).collect()
    }

    /// The prompt of a chat whose messages hold sounds, with their rows in
    /// it. It stays with the job, which answers from it.
    pub(super) fn prompt_with_sounds(
        &self,
        job: &mut Job,
        format: Option<&Format>,
        n_ctx: usize,
    ) -> Result<Vec<u32>, String> {
        if job.count > 1 {
            return Err("a request with sounds gets one answer".to_string());
        }
        let attachments = self.hear(&job.sounds, n_ctx)?;
        let prompt = job
            .prompt_with(
                &self.model,
                format,
                n_ctx,
                self.overflow,
                self.keep,
                &attachments,
            )
            .map_err(|error| error.to_string())?;
        let tokens = prompt.tokens().to_vec();
        job.media = Some(prompt);
        Ok(tokens)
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
        let fields = match form(request) {
            Ok(fields) => fields,
            Err(message) => return send_error(out, 400, &message),
        };
        let field = |name: &str| {
            let found = fields.iter().find(|field| field.name == name);
            found.map(|field| String::from_utf8_lossy(&field.bytes).into_owned())
        };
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
        let options = AnswerOptions {
            max_tokens: pool.n_ctx(),
            sampler,
            reasoning: true,
            ..AnswerOptions::default()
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

/// A field of a form.
#[derive(Debug, PartialEq)]
struct Field {
    name: String,
    /// The name of the file it holds, if it holds one.
    filename: Option<String>,
    bytes: Vec<u8>,
}

/// The fields of a form sent as `multipart/form-data`. Every part is read
/// with its bounds checked, since anyone may send one.
fn form(request: &Request) -> Result<Vec<Field>, String> {
    let kind = request.header("content-type").unwrap_or_default();
    let boundary = kind
        .split(';')
        .filter_map(|part| part.trim().strip_prefix("boundary="))
        .next()
        .map(|boundary| boundary.trim_matches('"'))
        .filter(|boundary| !boundary.is_empty())
        .ok_or("send the sound in a form, as multipart/form-data")?;
    let body = &request.body[..];
    let delimiter = format!("--{boundary}");
    let between = format!("\r\n--{boundary}");
    let find = |needle: &[u8], from: usize| {
        let rest = body.get(from..)?;
        let at = rest
            .windows(needle.len())
            .position(|window| window == needle)?;
        Some(from + at)
    };
    let bad = || "the form is not whole".to_string();
    let mut at = find(delimiter.as_bytes(), 0).ok_or_else(bad)? + delimiter.len();
    let mut fields = Vec::new();
    // Each part: a line end, its head, an empty line, and what it holds.
    while !body.get(at..).unwrap_or_default().starts_with(b"--") {
        let start = at + 2;
        let head_end = find(b"\r\n\r\n", start).ok_or_else(bad)?;
        let head = String::from_utf8_lossy(body.get(start..head_end).ok_or_else(bad)?);
        let content = head_end + 4;
        let end = find(between.as_bytes(), content).ok_or_else(bad)?;
        // `Content-Disposition: form-data; name="file"; filename="a.wav"`.
        let disposition = head.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.trim()
                .eq_ignore_ascii_case("content-disposition")
                .then_some(value)
        });
        let parameter = |wanted: &str| {
            let parts = disposition?.split(';').map(str::trim);
            let value = parts
                .filter_map(|part| part.split_once('='))
                .find(|(key, _)| *key == wanted);
            value.map(|(_, value)| value.trim_matches('"').to_string())
        };
        if let Some(name) = parameter("name") {
            fields.push(Field {
                name,
                filename: parameter("filename"),
                bytes: body[content..end].to_vec(),
            });
        }
        at = end + between.len();
    }
    Ok(fields)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A request that sends `body` as a form with `boundary`.
    fn request(body: &[u8], boundary: &str) -> Request {
        let head = format!(
            "POST /v1/audio/transcriptions HTTP/1.1\r\ncontent-type: multipart/form-data; \
             boundary={boundary}\r\ncontent-length: {}\r\n\r\n",
            body.len()
        );
        let mut bytes = head.into_bytes();
        bytes.extend_from_slice(body);
        Request::read(&mut &bytes[..]).unwrap().unwrap()
    }

    #[test]
    fn forms_are_read_and_damaged_ones_refused() {
        let body = b"--XyZ\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n\
            --XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\
            Content-Type: audio/wav\r\n\r\nRIFF\r\n\x00\x01\r\n--XyZ--\r\n";
        let fields = form(&request(body, "XyZ")).unwrap();
        let field = |name: &str, filename: Option<&str>, bytes: &[u8]| Field {
            name: name.to_string(),
            filename: filename.map(str::to_string),
            bytes: bytes.to_vec(),
        };
        assert_eq!(
            fields,
            [
                field("model", None, b"whisper-1"),
                field("file", Some("a.wav"), b"RIFF\r\n\x00\x01")
            ]
        );
        assert_eq!(form(&request(body, "\"XyZ\"")).unwrap().len(), 2);
        assert!(form(&request(body, "")).is_err());
        assert!(form(&request(body, "Other")).is_err());
        // Every cut of the form is refused, or read as far as it is whole.
        for end in 0..body.len() {
            let _ = form(&request(&body[..end], "XyZ"));
        }
    }

    // The tests below run real models from the folder in
    // `SMALLM_TEST_MODELS`, as the golden tests do, and are skipped without
    // them.

    /// A model file from `SMALLM_TEST_MODELS`, if it is there.
    fn test_model(file: &str) -> Option<std::path::PathBuf> {
        let path = std::path::PathBuf::from(std::env::var_os("SMALLM_TEST_MODELS")?).join(file);
        if !path.is_file() {
            eprintln!("skipped: {file} is not in SMALLM_TEST_MODELS");
            return None;
        }
        Some(path)
    }

    /// A server of `model` with one context of `n_ctx` tokens.
    fn server(model: &std::path::Path, n_ctx: usize) -> Server {
        let model = std::sync::Arc::new(smallm::Model::load(model).unwrap());
        let config = smallm::SessionConfig {
            n_ctx,
            threads: 4,
            ..Default::default()
        };
        let session = smallm::Session::new(model.clone(), config).unwrap();
        let template = model.chat_format();
        Server::new(
            model,
            super::super::pool::Pool::new(session, 1, false),
            template,
        )
    }

    /// Sends `body` of the type `kind` to `path`: the status, the type and
    /// the body of the response.
    fn ask(server: &Server, path: &str, kind: &str, body: &[u8]) -> (u16, String, Vec<u8>) {
        let head = format!(
            "POST {path} HTTP/1.1\r\ncontent-type: {kind}\r\ncontent-length: {}\r\n\r\n",
            body.len()
        );
        let mut bytes = head.into_bytes();
        bytes.extend_from_slice(body);
        let request = Request::read(&mut &bytes[..]).unwrap().unwrap();
        let mut out = Vec::new();
        server.route(&request, &mut out).unwrap();
        let split = out.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = String::from_utf8_lossy(&out[..split]).into_owned();
        let kind = head.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.eq_ignore_ascii_case("content-type")
                .then(|| value.trim().to_string())
        });
        (
            head[9..12].parse().unwrap(),
            kind.unwrap_or_default(),
            out[split + 4..].to_vec(),
        )
    }

    #[test]
    fn speech_is_sent_as_wav_and_as_samples() {
        let (Some(model), Some(vocoder)) = (
            test_model("OuteTTS-0.2-500M-Q8_0.gguf"),
            test_model("WavTokenizer-Large-75-F16.gguf"),
        ) else {
            return;
        };
        let mut server = server(&model, 2048);
        let vocoder = Vocoder::load(&vocoder, 4).unwrap();
        let speech = Speech::new(server.model.clone(), &vocoder, None).unwrap();
        server.speaking = Some(Speaking {
            speech,
            vocoder: Mutex::new(vocoder),
        });
        let json = "application/json";
        let body = br#"{"input": "Hello there.", "temperature": 0}"#;
        let (status, kind, file) = ask(&server, "/v1/audio/speech", json, body);
        assert_eq!((status, kind.as_str()), (200, "audio/wav"));
        let sound = wav::read(&file).unwrap();
        assert!(sound.rate == 24_000 && sound.seconds() > 0.5, "{sound:?}");
        let body = br#"{"input": "Goodbye.", "response_format": "pcm", "seed": 7}"#;
        let (status, kind, samples) = ask(&server, "/v1/audio/speech", json, body);
        let pcm = "audio/pcm;rate=24000;encoding=signed-int;bits=16";
        assert_eq!((status, kind.as_str()), (200, pcm));
        assert!(samples.len() % 2 == 0 && samples.len() > 24_000);
        for body in [
            r#"{"input": 5}"#,
            r#"{"input": "Hi.", "response_format": "mp3"}"#,
            r#"{"input": "Hi.", "stream_format": "sse"}"#,
            r#"{"input": "!!!"}"#,
        ] {
            let (status, ..) = ask(&server, "/v1/audio/speech", json, body.as_bytes());
            assert_eq!(status, 400, "{body}");
        }
        // A model that speaks has no chat format, and writes nothing down.
        let form = "multipart/form-data; boundary=x";
        let (status, ..) = ask(&server, "/v1/audio/transcriptions", form, b"--x--\r\n");
        assert_eq!(status, 400);
    }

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
            let data: String = base64(sound);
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
        server.hearing = Some(sound::open_projector(encoders.to_str().unwrap(), 0).unwrap());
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

    /// Bytes in base64, with padding.
    fn base64(bytes: &[u8]) -> String {
        let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for group in bytes.chunks(3) {
            let mut word = [0u8; 3];
            word[..group.len()].copy_from_slice(group);
            let bits = u32::from_be_bytes([0, word[0], word[1], word[2]]);
            for index in 0..4 {
                let six = (bits >> (18 - 6 * index)) & 63;
                let padding = index > group.len();
                out.push(if padding {
                    '='
                } else {
                    alphabet[six as usize] as char
                });
            }
        }
        out
    }
}
