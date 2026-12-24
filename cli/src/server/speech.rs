//! Speech: a text in, its sound out.
//!
//! | Method | Path               | Purpose                         |
//! |--------|--------------------|---------------------------------|
//! | POST   | `/v1/audio/speech` | Says a text, in OpenAI's shape. |
//! | POST   | `/tts`             | Says one in llama.cpp's.        |
//!
//! Both take the same fields, as JSON or as a form, and differ in what the
//! format `pcm` is: 16-bit samples for OpenAI's clients, floats for
//! llama.cpp's.
//!
//! A model speaks through the synthesizer of its mmproj file, which
//! `--mmproj` names or which is found beside it, and OuteTTS through its
//! vocoder (`--vocoder`). Requests speak at the same time, each in a context
//! of the pool. Kokoro, tiny-voca and Reverb need none of those, and take turns
//! at their model.
//!
//! A request may name a voice of the file, or send a recording of one to
//! clone, and choose the language, the pace and more. It speaks with a copy
//! of the server's [`Voice`] then. Copies share the model and the
//! synthesizer, so they cost next to nothing.

use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use smallm::Error;
use smallm::audio::wav;
use smallm::json::Json;
use smallm::model::Vocoder;
use smallm::request::from_base64;
use smallm::speech::{Options, Progress, Speech, Spoken, Voice};

use super::api::{Server, send_error};
use super::form::Body;
use super::http::{self, Client, Request};

/// Who says the texts of a model that speaks.
pub enum Talker {
    /// OuteTTS, whose vocoder makes one sound at a time.
    OuteTts {
        speech: Speech,
        vocoder: Box<Mutex<Vocoder>>,
    },
    /// A model and the synthesizer of its mmproj file, as the options of the
    /// server have it speak.
    Voice(Box<Voice>),
}

/// What a model speaks with.
pub struct Speaking {
    talker: Talker,
    /// How tokens are chosen where a request does not say.
    options: Options,
    /// The voice that was cloned last, since the next request is likely to
    /// send the same recording.
    cloned: Mutex<Option<Cloned>>,
}

/// A voice cloned from a recording.
struct Cloned {
    recording: Vec<u8>,
    said: String,
    voice: Voice,
}

/// What the samples are sent as.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Format {
    /// A WAV file of 16-bit samples.
    Wav,
    /// 16-bit samples, and nothing else.
    Pcm16,
    /// 32-bit floats, and nothing else.
    Floats,
}

/// What a request wants said, and how.
struct Wanted {
    text: String,
    format: Format,
    options: Options,
    /// Who says it, where that is not the server's own voice.
    voice: Option<Voice>,
}

impl Speaking {
    pub fn new(talker: Talker, options: Options) -> Speaking {
        Speaking {
            talker,
            options,
            cloned: Mutex::new(None),
        }
    }

    /// The names of the voices that a request may ask for.
    pub fn voices(&self) -> Vec<String> {
        match &self.talker {
            Talker::OuteTts { .. } => Vec::new(),
            Talker::Voice(voice) => voice.voices(),
        }
    }

    /// The voice of a model that takes part in a conversation in speech, if it
    /// does.
    pub fn partner(&self) -> Option<&Voice> {
        match &self.talker {
            Talker::Voice(voice) if voice.replies() => Some(voice),
            _ => None,
        }
    }

    /// The samples a second of what it says, and the channels.
    fn sound(&self) -> (u32, u16) {
        match &self.talker {
            Talker::OuteTts { vocoder, .. } => {
                let vocoder = vocoder.lock().unwrap_or_else(|p| p.into_inner());
                (vocoder.sample_rate(), 1)
            }
            Talker::Voice(voice) => (voice.rate(), voice.channels()),
        }
    }

    /// Reads a request. `pcm` is what the format of that name is, and `seed`
    /// the server's, for a request without one.
    fn wanted(&self, request: &Request, pcm: Format, seed: Option<u64>) -> Result<Wanted, String> {
        let body = Body::read(request)?;
        let text = match body.text("input")? {
            Some(text) => Some(text),
            None => body.text("prompt")?,
        };
        let text = text.ok_or("'input' must be a text to say")?.to_string();
        let format = match body.text("response_format")? {
            None | Some("wav") => Format::Wav,
            Some("pcm") => pcm,
            Some("pcm16") => Format::Pcm16,
            Some(other) => {
                return Err(format!(
                    "'response_format' is 'wav', 'pcm' or 'pcm16', not '{other}'"
                ));
            }
        };
        let options = Options {
            stream: match body.text("stream_format")? {
                None => body.flag("stream")?,
                Some("audio") => true,
                Some(_) => return Err("'stream_format' is 'audio' or none".to_string()),
            },
            ..self.options(&body, seed)?
        };
        let voice = match &self.talker {
            Talker::Voice(voice) => self.voice(voice, &body)?,
            Talker::OuteTts { .. } => {
                let fields = ["speaker_ref_b64", "loudness", "flow_steps", "cfg_scale"];
                let mut asked = fields.iter().filter(|name| body.get(name).is_some());
                let other_pace = body.number("speed")?.is_some_and(|speed| speed != 1.0);
                if let Some(name) = asked.next().or(other_pace.then_some(&"speed")) {
                    return Err(format!("OuteTTS speaks in its own way, without '{name}'"));
                }
                None
            }
        };
        Ok(Wanted {
            text,
            format,
            options,
            voice,
        })
    }

    /// How the tokens of a request are chosen, and how many there may be.
    /// Zeros stand for the model's own settings, as in llama.cpp's server.
    fn options(&self, body: &Body, seed: Option<u64>) -> Result<Options, String> {
        let above_zero = |name: &str| -> Result<Option<f64>, String> {
            Ok(body.number(name)?.filter(|&number| number > 0.0))
        };
        let own = &self.options;
        let mut options = own.clone();
        let sampler = &mut options.sampler;
        if let Some(temperature) = body.number("temperature")?.filter(|&t| t >= 0.0) {
            sampler.temperature = temperature as f32;
        }
        sampler.top_k = above_zero("top_k")?.map_or(sampler.top_k, |k| k as usize);
        sampler.top_p = above_zero("top_p")?.map_or(sampler.top_p, |p| p as f32);
        let penalty = above_zero("repeat_penalty")?;
        sampler.repeat_penalty = penalty.map_or(sampler.repeat_penalty, |p| p as f32);
        let clock = SystemTime::now().duration_since(UNIX_EPOCH);
        let clock = clock.map_or(0, |time| time.as_nanos() as u64);
        sampler.seed = match body.number("seed")?.filter(|&seed| seed >= 0.0) {
            Some(seed) => seed as u64,
            None => seed.unwrap_or(clock),
        };
        let most: Option<f64> = match above_zero("n_predict")? {
            Some(most) => Some(most),
            None => above_zero("max_tokens")?,
        };
        options.max_tokens = most.map_or(own.max_tokens, |most| most as usize);
        options.steps = match body.number("flow_steps")? {
            Some(steps) if steps < 0.0 || steps.fract() != 0.0 => {
                return Err("'flow_steps' is a number of steps".to_string());
            }
            steps => steps.map_or(own.steps, |steps| steps as usize),
        };
        options.guidance = match body.number("cfg_scale")? {
            Some(scale) if scale < 0.0 => return Err("'cfg_scale' is above zero".to_string()),
            scale => scale.map_or(own.guidance, |scale| scale as f32),
        };
        options.raw = body.flag("raw_prompt")?;
        Ok(options)
    }

    /// Who speaks for a request, `None` for `own`, the server's voice.
    fn voice(&self, own: &Voice, body: &Body) -> Result<Option<Voice>, String> {
        // OpenAI's clients send a name, or an object with it.
        let name = match body.get("voice") {
            Some(Json::Object(_)) => body.get("voice").and_then(|voice| voice.get("id")),
            voice => voice,
        };
        let names = own.voices();
        let name = match name.map(|name| name.as_str().ok_or("'voice' must be a name")) {
            Some(name) => Some(name?).filter(|name| !name.is_empty()),
            None => None,
        };
        let recording = match (body.file("speaker_ref"), body.text("speaker_ref_b64")?) {
            (Some(file), _) => Some(file.bytes.clone()),
            (None, Some(text)) => {
                let bytes = from_base64(text);
                Some(bytes.ok_or("'speaker_ref_b64' is not valid base64")?)
            }
            (None, None) => None,
        };
        let mut voice = match (recording, name) {
            (Some(_), Some(_)) if !names.is_empty() => {
                return Err("'voice' and 'speaker_ref' cannot be used together".to_string());
            }
            (Some(recording), _) => {
                let said = body.text("speaker_ref_text")?.unwrap_or_default();
                Some(self.clone_of(own, recording, said)?)
            }
            (None, Some(name)) => {
                let mut voice = own.clone();
                match voice.set_voice(name) {
                    Ok(()) => Some(voice),
                    // OpenAI's clients always send a name, one of OpenAI's. A
                    // model without voices in its file goes on with its own,
                    // as in llama.cpp's server.
                    Err(_) if names.is_empty() => None,
                    Err(_) => {
                        let names = names.join(", ");
                        return Err(format!("unknown voice '{name}': this model has {names}"));
                    }
                }
            }
            (None, None) => None,
        };
        if let Some(language) = body.text("lang")? {
            let voice = voice.get_or_insert_with(|| own.clone());
            match voice.set_language(language) {
                // A model that does not ask which language it is told.
                Ok(()) | Err(Error::Unsupported(_)) => {}
                Err(error) => return Err(format!("'lang': {error}")),
            }
        }
        if let Some(speed) = body.number("speed")?.filter(|&speed| speed != 1.0) {
            let voice = voice.get_or_insert_with(|| own.clone());
            let set = voice.set_speed(speed as f32);
            set.map_err(|error| format!("'speed': {error}"))?;
        }
        if let Some(loudness) = body.number("loudness")?.filter(|&level| level != 0.0) {
            let voice = voice.get_or_insert_with(|| own.clone());
            let set = voice.set_loudness(loudness as f32);
            set.map_err(|error| format!("'loudness': {error}"))?;
        }
        Ok(voice)
    }

    /// The voice of `recording`, a WAV file of someone who says the words
    /// `said`, if they are known.
    fn clone_of(&self, own: &Voice, recording: Vec<u8>, said: &str) -> Result<Voice, String> {
        let last = |poisoned: std::sync::PoisonError<_>| poisoned.into_inner();
        if let Some(cloned) = &*self.cloned.lock().unwrap_or_else(last) {
            if cloned.recording == recording && cloned.said == said {
                return Ok(cloned.voice.clone());
            }
        }
        let sound = wav::read(&recording)
            .map_err(|error| format!("failed to decode 'speaker_ref': {error}"))?;
        let mut voice = own.clone();
        // Most models have no use for the words.
        let made = match voice.clone_voice_saying(&sound, said) {
            Err(Error::Unsupported(_)) if !said.is_empty() => voice.clone_voice(&sound),
            made => made,
        };
        made.map_err(|error| format!("'speaker_ref' cannot be used: {error}"))?;
        *self.cloned.lock().unwrap_or_else(last) = Some(Cloned {
            recording,
            said: said.to_string(),
            voice: voice.clone(),
        });
        Ok(voice)
    }
}

impl Format {
    /// The type of a response in this format.
    fn content_type(self, rate: u32, channels: u16) -> String {
        let encoding = match self {
            Format::Wav => return "audio/wav".to_string(),
            Format::Pcm16 => "signed-int;bits=16",
            Format::Floats => "float;bits=32",
        };
        let channels = match channels {
            0 | 1 => String::new(),
            count => format!(";channels={count}"),
        };
        format!("audio/pcm;rate={rate}{channels};encoding={encoding}")
    }

    /// `samples` as they are sent, without the head of a file.
    fn bytes(self, samples: &[f32]) -> Vec<u8> {
        match self {
            Format::Wav | Format::Pcm16 => wav::pcm16(samples),
            Format::Floats => samples.iter().flat_map(|s| s.to_le_bytes()).collect(),
        }
    }
}

/// A response whose sound is sent as it is made.
struct Stream<'a, C> {
    out: &'a mut C,
    format: Format,
    rate: u32,
    channels: u16,
    started: bool,
    /// What became of the writing. Nobody listens after a failure.
    outcome: std::io::Result<()>,
}

impl<C: Client> Stream<'_, C> {
    fn send(&mut self, samples: &[f32]) {
        if !samples.is_empty() && self.outcome.is_ok() {
            self.outcome = self.write(samples);
        }
    }

    /// The head of the response goes before the first samples, so that what
    /// fails before there are any is answered with an error.
    fn write(&mut self, samples: &[f32]) -> std::io::Result<()> {
        if !self.started {
            self.started = true;
            let kind = self.format.content_type(self.rate, self.channels);
            http::start_stream(self.out, &kind)?;
            if self.format == Format::Wav {
                self.out
                    .write_all(&wav::header(self.rate, self.channels, None))?;
            }
        }
        self.out.write_all(&self.format.bytes(samples))?;
        self.out.flush()
    }
}

impl Server {
    /// Says the text of a request: its `input`, or `prompt`. `pcm` is what
    /// the format of that name is. As in llama.cpp's server, WAV is the
    /// default, since there is no MP3 here.
    pub(super) fn speech(
        &self,
        request: &Request,
        out: &mut impl Client,
        pcm: Format,
    ) -> std::io::Result<()> {
        let Some(speaking) = &self.speaking else {
            let message = "this model does not speak. Serve one that does with the mmproj file \
                           of its synthesizer (--mmproj), or OuteTTS with its vocoder (--vocoder)";
            return send_error(out, 501, message);
        };
        let wanted = match speaking.wanted(request, pcm, self.seed) {
            Ok(wanted) => wanted,
            Err(message) => return send_error(out, 400, &message),
        };
        let start = Instant::now();
        let (rate, channels) = speaking.sound();
        let mut stream = Stream {
            out,
            format: wanted.format,
            rate,
            channels,
            started: false,
            outcome: Ok(()),
        };
        let streams = wanted.options.stream;
        let spoken = self.say(speaking, &wanted, &mut |heard| {
            if streams {
                stream.send(heard.samples);
            }
            stream.outcome.is_ok() && !stream.out.gone()
        });
        let Stream {
            out,
            started,
            outcome,
            ..
        } = stream;
        outcome?;
        let spoken = match spoken {
            Ok(spoken) => spoken,
            // A stream that has begun can only end.
            Err(error) if started => {
                eprintln!("smallm: a speech broke off: {error}");
                return Ok(());
            }
            Err(error) => return send_error(out, 400, &error.to_string()),
        };
        let written = &spoken.written;
        eprintln!(
            "speech-{}: {:.2} s of sound in {:.2} s, {} tokens at {:.1} tok/s, prompt {} tokens \
             (+{} reused)",
            self.unique_id(),
            spoken.seconds(),
            start.elapsed().as_secs_f64(),
            written.generated_tokens,
            written.generated_tokens as f64 / written.generate_time.as_secs_f64().max(1e-9),
            written.prompt_tokens - written.reused_tokens,
            written.reused_tokens,
        );
        self.count(
            written.prompt_tokens - written.reused_tokens,
            written.prompt_time,
            written.generated_tokens,
            written.generate_time,
        );
        if started {
            return Ok(());
        }
        let kind = wanted.format.content_type(spoken.rate, spoken.channels);
        let bytes = match wanted.format {
            Format::Wav => wav::write_channels(&spoken.samples, spoken.rate, spoken.channels),
            format => format.bytes(&spoken.samples),
        };
        http::respond(out, 200, &kind, &bytes)
    }

    /// Says what is `wanted`, in a context of the pool where that takes one.
    /// `listen` hears it, and says whether to go on.
    fn say(
        &self,
        speaking: &Speaking,
        wanted: &Wanted,
        listen: &mut dyn FnMut(Progress<'_>) -> bool,
    ) -> smallm::Result<Spoken> {
        let (text, options) = (&wanted.text[..], &wanted.options);
        let pool = || {
            let pool = self.pool.as_ref();
            pool.ok_or_else(|| Error::invalid("this model has no context to speak in"))
        };
        match &speaking.talker {
            Talker::Voice(own) => {
                let voice = wanted.voice.as_ref().unwrap_or(own);
                match voice.needs_session() {
                    true => voice.speak(&mut pool()?.take(&[], None), text, options, listen),
                    false => voice.say(text, options, listen),
                }
            }
            // The codes first, which many can write at once, and then the
            // wave from the one vocoder.
            Talker::OuteTts { speech, vocoder } => {
                let mut session = pool()?.take(&speech.prompt(text)?, None);
                let samples = &[];
                let written = speech.codes(&mut session, text, options, |tokens| {
                    listen(Progress { tokens, samples })
                })?;
                drop(session);
                let mut vocoder = vocoder.lock().unwrap_or_else(|p| p.into_inner());
                let spoken = speech.wave(&mut vocoder, written)?;
                listen(Progress {
                    tokens: spoken.written.codes.len(),
                    samples: &spoken.samples,
                });
                Ok(spoken)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use smallm::media::Projector;

    use super::super::response::to_base64;
    use super::super::testing::{ask, server, test_model};
    use super::*;

    const JSON: &str = "application/json";

    #[test]
    fn a_format_names_what_its_samples_are() {
        let kind = |format: Format, channels| format.content_type(24_000, channels);
        assert_eq!(kind(Format::Wav, 2), "audio/wav");
        assert_eq!(
            kind(Format::Floats, 1),
            "audio/pcm;rate=24000;encoding=float;bits=32"
        );
        assert_eq!(
            kind(Format::Pcm16, 2),
            "audio/pcm;rate=24000;channels=2;encoding=signed-int;bits=16"
        );
        assert_eq!(Format::Floats.bytes(&[0.5]), 0.5f32.to_le_bytes());
        assert_eq!(Format::Wav.bytes(&[1.0]), 32767i16.to_le_bytes());
    }

    #[test]
    fn a_stream_sends_its_head_with_the_first_samples() {
        let mut out: Vec<u8> = Vec::new();
        let mut stream = Stream {
            out: &mut out,
            format: Format::Wav,
            rate: 24_000,
            channels: 1,
            started: false,
            outcome: Ok(()),
        };
        stream.send(&[]);
        assert!(!stream.started && stream.out.is_empty());
        stream.send(&[0.5]);
        stream.send(&[-0.5]);
        assert!(stream.outcome.is_ok());
        let split = out.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = String::from_utf8_lossy(&out[..split]);
        assert!(head.contains("audio/wav") && !head.contains("Content-Length"));
        let sound = wav::read(&out[split + 4..]).unwrap();
        assert_eq!((sound.samples.len(), sound.rate), (2, 24_000));
    }

    // The tests below run real models from the folder in
    // `SMALLM_TEST_MODELS`, as the golden tests do, and are skipped without
    // them.

    /// A server of the speech model `model` through the synthesizer in
    /// `synth`, both in the folder `speech`.
    fn speaker(model: &str, synth: &str) -> Option<Server> {
        let model = test_model(&format!("speech/{model}"))?;
        let synth = test_model(&format!("speech/{synth}"))?;
        let open = |model: Arc<smallm::Model>| {
            let file = smallm::gguf::Gguf::open(&synth).unwrap();
            let projector = Projector::from_gguf(file, 4).unwrap();
            Voice::new(model, Arc::new(projector)).unwrap()
        };
        let speaking = |voice: Voice| {
            let options = voice.options();
            Some(Speaking::new(Talker::Voice(Box::new(voice)), options))
        };
        let loaded = Arc::new(smallm::Model::load(&model).unwrap());
        let voice = open(Arc::clone(&loaded));
        if !voice.needs_session() {
            return Some(Server::for_speech(loaded, speaking(voice).unwrap()));
        }
        let mut server = server(Path::new(&model), 1024);
        server.speaking = speaking(open(server.model.clone()));
        Some(server)
    }

    /// The samples of a WAV file, which must be whole.
    fn samples(file: &[u8]) -> Vec<f32> {
        wav::read(file).unwrap().samples
    }

    #[test]
    fn outetts_is_sent_as_wav_and_as_samples() {
        let (Some(model), Some(vocoder)) = (
            test_model("OuteTTS-0.2-500M-Q8_0.gguf"),
            test_model("WavTokenizer-Large-75-F16.gguf"),
        ) else {
            return;
        };
        let mut server = server(&model, 2048);
        // Before it has a vocoder, it does not speak.
        let (status, ..) = ask(&server, "/v1/audio/speech", JSON, br#"{"input": "Hi."}"#);
        assert_eq!(status, 501);
        let vocoder = Vocoder::load(&vocoder, 4).unwrap();
        let speech = Speech::new(server.model.clone(), &vocoder, None).unwrap();
        let vocoder = Box::new(Mutex::new(vocoder));
        server.speaking = Some(Speaking::new(
            Talker::OuteTts { speech, vocoder },
            Options::default(),
        ));
        let body = br#"{"input": "Hello there.", "temperature": 0, "voice": "alloy"}"#;
        let (status, kind, file) = ask(&server, "/v1/audio/speech", JSON, body);
        assert_eq!((status, kind.as_str()), (200, "audio/wav"));
        let sound = wav::read(&file).unwrap();
        assert!(sound.rate == 24_000 && sound.seconds() > 0.5, "{sound:?}");
        let body = br#"{"input": "Goodbye.", "response_format": "pcm", "seed": 7}"#;
        let (status, kind, samples) = ask(&server, "/v1/audio/speech", JSON, body);
        let pcm = "audio/pcm;rate=24000;encoding=signed-int;bits=16";
        assert_eq!((status, kind.as_str()), (200, pcm));
        assert!(samples.len() % 2 == 0 && samples.len() > 24_000);
        for body in [
            r#"{"input": 5}"#,
            r#"{"input": "Hi.", "response_format": "mp3"}"#,
            r#"{"input": "Hi.", "stream_format": "sse"}"#,
            r#"{"input": "Hi.", "speed": 1.5}"#,
            r#"{"input": "!!!"}"#,
        ] {
            let (status, ..) = ask(&server, "/v1/audio/speech", JSON, body.as_bytes());
            assert_eq!(status, 400, "{body}");
        }
        // A model that speaks has no chat format, and writes nothing down.
        let form = "multipart/form-data; boundary=x";
        let (status, ..) = ask(&server, "/v1/audio/transcriptions", form, b"--x--\r\n");
        assert_eq!(status, 400);
    }

    #[test]
    fn a_model_speaks_through_its_synthesizer() {
        let Some(server) = speaker(
            "tinyLFM3-Omni-for-testing-Q2_K.gguf",
            "mmproj-tinyLFM3-Omni-for-testing-Q2_K.gguf",
        ) else {
            return;
        };
        let say = |path: &str, more: &str| {
            let body = format!(
                r#"{{"input": "Hello there.", "seed": 42, "n_predict": 8, "voice": "alloy"{more}}}"#
            );
            ask(&server, path, JSON, body.as_bytes())
        };
        // The two endpoints send the same file.
        let (status, kind, file) = say("/v1/audio/speech", "");
        assert_eq!((status, kind.as_str()), (200, "audio/wav"));
        assert!(samples(&file).iter().any(|&s| s != 0.0));
        assert_eq!(say("/tts", "").2, file);
        // They differ in what "pcm" is.
        let (_, kind, short) = say("/v1/audio/speech", r#", "response_format": "pcm""#);
        assert_eq!(kind, "audio/pcm;rate=24000;encoding=signed-int;bits=16");
        assert_eq!(short, file[44..]);
        let (_, kind, floats) = say("/tts", r#", "response_format": "pcm""#);
        assert_eq!(kind, "audio/pcm;rate=24000;encoding=float;bits=32");
        let floats = floats.chunks_exact(4);
        let floats: Vec<f32> = floats
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(wav::pcm16(&floats), short);
        assert_eq!(say("/tts", r#", "response_format": "pcm16""#).2, short);
        // A stream is the same sound, in a file without a length.
        let (status, _, stream) = say("/v1/audio/speech", r#", "stream_format": "audio""#);
        assert!(status == 200 && stream[40..44] == [0xFF; 4]);
        assert_eq!(stream[44..], file[44..]);
        // The same as a form.
        let mut form = Vec::new();
        for (name, value) in [
            ("input", "Hello there."),
            ("seed", "42"),
            ("n_predict", "8"),
        ] {
            let part = format!(
                "--b\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            );
            form.extend_from_slice(part.as_bytes());
        }
        form.extend_from_slice(b"--b--\r\n");
        let kind = "multipart/form-data; boundary=b";
        assert_eq!(ask(&server, "/v1/audio/speech", kind, &form).2, file);
        // What the model cannot do is refused, what changes nothing is not.
        for (more, message) in [
            (r#", "speed": 1.5"#, "speed"),
            (r#", "loudness": -20"#, "loudness"),
            (r#", "flow_steps": 4"#, "steps"),
            (r#", "cfg_scale": 2"#, "guidance"),
            (r#", "response_format": "mp3""#, "response_format"),
            (r#", "speaker_ref_b64": "!!!""#, "not valid base64"),
            (r#", "speaker_ref_b64": "UklGRg==""#, "failed to decode"),
        ] {
            let (status, _, answer) = say("/v1/audio/speech", more);
            let answer = String::from_utf8_lossy(&answer).into_owned();
            assert!(
                status == 400 && answer.contains(message),
                "{more}: {answer}"
            );
        }
        for more in [
            r#", "speed": 1.0"#,
            r#", "lang": "en", "instructions": "Slowly.""#,
        ] {
            assert_eq!(say("/v1/audio/speech", more).2, file, "{more}");
        }
        // It speaks as a woman or a man, in the languages that it learned.
        let other = |more: &str| {
            let body = format!(r#"{{"input": "Hello there.", "seed": 42, "n_predict": 8{more}}}"#);
            ask(&server, "/v1/audio/speech", JSON, body.as_bytes())
        };
        assert_eq!(other(r#", "voice": "Female""#).2, file);
        for more in [
            r#", "voice": "male""#,
            r#", "voice": {"id": "male"}"#,
            r#", "lang": "de""#,
            r#", "lang": "en-GB""#,
        ] {
            let (status, _, changed) = other(more);
            assert!(status == 200 && changed != file, "{more}");
        }
        let (status, _, answer) = other(r#", "lang": "tlh""#);
        let answer = String::from_utf8_lossy(&answer).into_owned();
        assert!(status == 400 && answer.contains("en-gb"), "{answer}");
        let (status, ..) = ask(&server, "/v1/audio/speech", JSON, br#"{"input": ""}"#);
        assert_eq!(status, 400);
    }

    #[test]
    fn a_voice_is_named() {
        let Some(server) = speaker("Kokoro-82M-F32.gguf", "mmproj-Kokoro-82M-F16.gguf") else {
            return;
        };
        let say = |more: &str| {
            let body = format!(r#"{{"input": "Hello.", "seed": 1{more}}}"#);
            ask(&server, "/v1/audio/speech", JSON, body.as_bytes())
        };
        let own = say("");
        assert_eq!(own.0, 200);
        let voices = server.speaking.as_ref().unwrap().voices();
        let other = say(&format!(r#", "voice": "{}""#, voices[1]));
        assert!(other.0 == 200 && other.2 != own.2);
        let object = say(&format!(r#", "voice": {{"id": "{}"}}"#, voices[1]));
        assert_eq!(object.2, other.2);
        assert!(samples(&say(r#", "speed": 2"#).2).len() < samples(&own.2).len());
        // OpenAI's names are not among them.
        let (status, _, answer) = say(r#", "voice": "alloy""#);
        let answer = String::from_utf8_lossy(&answer).into_owned();
        assert!(
            status == 400 && answer.contains("unknown voice"),
            "{answer}"
        );
        // It needs no context, and it has no words to answer with.
        let chat = br#"{"messages": [{"role": "user", "content": "Hi."}]}"#;
        assert_eq!(ask(&server, "/v1/chat/completions", JSON, chat).0, 501);
    }

    /// A recording of someone who says "And so, my fellow Americans, ask not
    /// what your country can do for you, ask what you can do for your country."
    fn recording() -> Vec<u8> {
        let jfk = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/golden/hear/jfk.wav");
        std::fs::read(jfk).unwrap()
    }

    #[test]
    fn a_text_is_decided_in_passes() {
        let files = ("Reverb-TTS-Q8_0.gguf", "mmproj-Reverb-TTS-F16.gguf");
        let Some(server) = speaker(files.0, files.1) else {
            return;
        };
        let seeded = |seed: u32, more: &str| {
            let body =
                format!(r#"{{"input": "Hello there.", "seed": {seed}, "flow_steps": 2{more}}}"#);
            ask(&server, "/v1/audio/speech", JSON, body.as_bytes())
        };
        let say = |more: &str| seeded(1, more);
        let own = say("");
        assert_eq!(own.0, 200);
        assert!(samples(&own.2).iter().any(|&s| s.abs() > 0.05));
        assert_eq!(say("").2, own.2);
        assert_ne!(seeded(2, "").2, own.2);
        for more in [
            r#", "voice": "fr_male_standard""#,
            r#", "lang": "de""#,
            r#", "speed": 1.5"#,
        ] {
            let (status, _, changed) = say(more);
            assert!(status == 200 && changed != own.2, "{more}");
        }
        // It clones a voice whose words it is told.
        let recording = format!(r#", "speaker_ref_b64": "{}""#, to_base64(&recording()));
        let words = r#", "speaker_ref_text": "And so, my fellow Americans, ask not what your
            country can do for you, ask what you can do for your country.""#;
        let words = words.replace('\n', " ");
        let (status, _, cloned) = say(&format!("{recording}{words}"));
        assert!(status == 200 && cloned != own.2);
        for (more, message) in [
            (&recording[..], "the words of the recording"),
            (r#", "lang": "tlh""#, "de, en, es"),
            (r#", "cfg_scale": 2"#, "guidance"),
        ] {
            let (status, _, answer) = say(more);
            let answer = String::from_utf8_lossy(&answer).into_owned();
            assert!(status == 400 && answer.contains(message), "{answer}");
        }
    }

    #[test]
    fn a_recording_is_cloned_once() {
        let Some(server) = speaker(
            "pocket-tts-multilingual-q8_0.gguf",
            "mmproj-pocket-tts-multilingual-f32.gguf",
        ) else {
            return;
        };
        let jfk = recording();
        let say = |recording: &str| {
            let body = format!(
                r#"{{"input": "Hello.", "seed": 1, "n_predict": 8,
                     "speaker_ref_text": "And so.", "speaker_ref_b64": "{recording}"}}"#
            );
            ask(&server, "/tts", JSON, body.as_bytes())
        };
        // The file has no voice of its own.
        assert_eq!(say("").0, 400);
        let first = say(&to_base64(&jfk));
        assert_eq!(first.0, 200, "{}", String::from_utf8_lossy(&first.2));
        // A second time it is not cloned again, and it is the same.
        assert_eq!(say(&to_base64(&jfk)).2, first.2);
        let tone: Vec<f32> = (0..24_000).map(|i| (i as f32 * 0.06).sin() * 0.5).collect();
        let tone = say(&to_base64(&wav::write(&tone, 24_000)));
        assert!(tone.0 == 200 && tone.2 != first.2);
        assert_eq!(say(&to_base64(b"no sound")).0, 400);
        let chat = br#"{"messages": [{"role": "user", "content": "Hi."}]}"#;
        assert_eq!(ask(&server, "/v1/chat/completions", JSON, chat).0, 501);
        assert_eq!(ask(&server, "/v1/completions", JSON, chat).0, 501);
    }
}
