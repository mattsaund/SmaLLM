//! What a realtime session is set to: what `session.update` changes, and what
//! the client is shown of it.

use std::time::Duration;

use smallm::audio::vad::Rules;
use smallm::chat::Message;
use smallm::grammar::Grammar;
use smallm::json::Json;
use smallm::request::{Input, Job, Kind, function_tool};
use smallm::speech::Form;

use super::super::api::Server;
use super::super::response::object;

/// The rates that sound may come in, in samples a second.
const RATES: std::ops::RangeInclusive<usize> = 8_000..=192_000;

/// What a session is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    /// A conversation, which the API calls `realtime`.
    Talk,
    /// To write down each sound that is committed, `transcription`.
    Dictation,
}

/// What answers are sent as (`output_modalities`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Output {
    /// Text or both, as the model picks.
    #[default]
    Any,
    Text,
    /// Speech, with its text as the transcript.
    Sound,
    Both,
}

impl Output {
    fn read(json: &Json) -> Result<Output, String> {
        let list = match json {
            Json::Null => return Ok(Output::Any),
            Json::Array(list) if !list.is_empty() => list,
            _ => return Err("output_modalities must be a non-empty array".to_string()),
        };
        let (mut text, mut sound) = (false, false);
        for one in list {
            match one.as_str() {
                Some("text") => text = true,
                Some("audio") => sound = true,
                _ => {
                    let one = one.to_text();
                    return Err(format!("output_modalities: unknown modality {one}"));
                }
            }
        }
        Ok(match (text, sound) {
            (true, true) => Output::Both,
            (_, true) => Output::Sound,
            _ => Output::Text,
        })
    }

    pub fn to_json(self) -> Json {
        let names: &[&str] = match self {
            Output::Any => return Json::Null,
            Output::Text => &["text"],
            Output::Sound => &["audio"],
            Output::Both => &["text", "audio"],
        };
        Json::Array(names.iter().map(|&name| Json::string(name)).collect())
    }

    /// What the model has to answer in.
    pub fn form(self) -> Form {
        match self {
            Output::Any => Form::Any,
            Output::Text => Form::Text,
            Output::Sound | Output::Both => Form::Speech,
        }
    }
}

/// The longest time that turns may be set to wait, in milliseconds.
const LONGEST: usize = 10_000;

/// How the server finds out that someone's turn is over (`turn_detection`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    pub rules: Rules,
    /// How much of the sound before the first word belongs to a turn.
    pub padding: Duration,
    /// Whether each turn is answered.
    pub answers: bool,
    /// Whether an answer ends when someone begins to speak.
    pub interrupts: bool,
    /// The name of how soon a turn is over, for `semantic_vad`. OpenAI has a
    /// model that looks at what was said for that. Here it is a time.
    eagerness: Option<&'static str>,
}

/// The names of how soon a turn may be over, each with the silence that ends
/// it, in milliseconds.
const EAGERNESS: [(&str, u64); 4] = [("auto", 800), ("low", 1500), ("medium", 800), ("high", 500)];

impl Detection {
    fn read(json: &Json) -> Result<Option<Detection>, String> {
        let kind = match json {
            Json::Null => return Ok(None),
            json => json.get("type").and_then(Json::as_str),
        };
        let given = |name: &str| json.get(name).filter(|&value| *value != Json::Null);
        let flag = |name: &str| match given(name) {
            None => Ok(true),
            Some(value) => value
                .as_bool()
                .ok_or_else(|| format!("{name} must be true or false")),
        };
        let time = |name: &str, default: u64| match given(name) {
            None => Ok(Duration::from_millis(default)),
            Some(value) => value
                .as_usize()
                .filter(|&time| time <= LONGEST)
                .map(|time| Duration::from_millis(time as u64))
                .ok_or_else(|| format!("{name} must be between 0 and {LONGEST}")),
        };
        let mut found = Detection {
            rules: Rules::default(),
            padding: time("prefix_padding_ms", 300)?,
            answers: flag("create_response")?,
            interrupts: flag("interrupt_response")?,
            eagerness: None,
        };
        match kind {
            Some("server_vad") => {
                if given("idle_timeout_ms").is_some() {
                    return Err("idle_timeout_ms is not supported".to_string());
                }
                if let Some(threshold) = given("threshold") {
                    let threshold = threshold.as_f64().filter(|t| (0.0..=1.0).contains(t));
                    let message = "threshold must be between 0 and 1";
                    found.rules.threshold = threshold.ok_or(message)? as f32;
                }
                found.rules.silence = time("silence_duration_ms", 500)?;
            }
            Some("semantic_vad") => {
                let name = match given("eagerness") {
                    None => "auto",
                    Some(name) => name.as_str().unwrap_or_default(),
                };
                let known = EAGERNESS.iter().find(|(known, _)| *known == name);
                let message = "eagerness must be \"low\", \"medium\", \"high\" or \"auto\"";
                let (name, silence) = known.ok_or(message)?;
                found.eagerness = Some(name);
                found.rules.silence = Duration::from_millis(*silence);
            }
            _ => {
                let message =
                    "its type must be \"server_vad\" or \"semantic_vad\", or all of it null";
                return Err(message.to_string());
            }
        }
        Ok(Some(found))
    }

    /// The detection as the client is shown it. In a session that only writes
    /// down nothing is answered.
    fn to_json(self, purpose: Purpose) -> Json {
        let time = |time: Duration| Json::Number(time.as_millis() as f64);
        let mut members = match self.eagerness {
            Some(name) => vec![
                ("type", Json::string("semantic_vad")),
                ("eagerness", Json::string(name)),
            ],
            None => {
                // As the client wrote it, and not as 32 bits hold it.
                let threshold = (f64::from(self.rules.threshold) * 1e6).round() / 1e6;
                vec![
                    ("type", Json::string("server_vad")),
                    ("threshold", Json::Number(threshold)),
                    ("prefix_padding_ms", time(self.padding)),
                    ("silence_duration_ms", time(self.rules.silence)),
                    ("idle_timeout_ms", Json::Null),
                ]
            }
        };
        if purpose == Purpose::Talk {
            members.extend([
                ("create_response", Json::Bool(self.answers)),
                ("interrupt_response", Json::Bool(self.interrupts)),
            ]);
        }
        object(members)
    }
}

/// What a session is set to.
#[derive(Clone, Debug)]
pub struct Settings {
    pub purpose: Purpose,
    pub instructions: String,
    pub output: Output,
    /// The most tokens of an answer, or `None` for as many as it takes.
    pub most: Option<usize>,
    /// The tools the model may call, as the client gave them.
    tools: Vec<Json>,
    tool_choice: Json,
    /// The samples a second of the sound that comes in.
    pub rate: u32,
    /// Who finds out when a turn is over: the server, or `None` for the client.
    pub detection: Option<Detection>,
    /// The language that the model is to answer in.
    pub language: Option<String>,
    /// The language of the sounds to write down, and what to know about them.
    pub spoken: String,
    pub hint: String,
}

impl Settings {
    pub fn new(purpose: Purpose, rate: u32) -> Settings {
        Settings {
            purpose,
            instructions: String::new(),
            output: Output::default(),
            most: None,
            tools: Vec::new(),
            tool_choice: Json::string("auto"),
            rate,
            detection: None,
            language: None,
            spoken: String::new(),
            hint: String::new(),
        }
    }

    /// Takes what `change` has of a session, all of it or, with an error,
    /// nothing. The purpose of a session that has `begun` stays.
    pub fn update(&mut self, change: &Json, begun: bool) -> Result<(), String> {
        if !matches!(change, Json::Object(_)) {
            return Err("session must be an object".to_string());
        }
        let mut new = self.clone();
        if let Some(name) = change.get("type").and_then(Json::as_str) {
            new.purpose = match name {
                "realtime" => Purpose::Talk,
                "transcription" => Purpose::Dictation,
                other => return Err(format!("unknown session type {other}")),
            };
            if begun && new.purpose != self.purpose {
                let message = "the session type cannot change after the first audio or message";
                return Err(message.to_string());
            }
        }
        new.update_answers(change)?;
        let sound = |way: &str| change.get("audio").and_then(|audio| audio.get(way));
        if let Some(input) = sound("input") {
            new.update_input(input)?;
        }
        // Every client of OpenAI's names a voice, one of theirs. There is no
        // choice of one in a conversation, so it is not looked at.
        let language = sound("output").and_then(|output| output.get("language"));
        if let Some(language) = language {
            let name = language.as_str().filter(|name| !name.is_empty());
            new.language = name.map(str::to_string);
        }
        *self = new;
        Ok(())
    }

    /// Takes what `change` has of how to answer, which a single response may
    /// set for itself too.
    pub fn update_answers(&mut self, change: &Json) -> Result<(), String> {
        if let Some(text) = change.get("instructions").and_then(Json::as_str) {
            self.instructions = text.to_string();
        }
        if let Some(output) = change.get("output_modalities") {
            self.output = Output::read(output)?;
        }
        match change.get("max_output_tokens") {
            None => {}
            Some(Json::String(text)) if text == "inf" => self.most = None,
            Some(number) => match number.as_usize().filter(|&most| most > 0) {
                Some(most) => self.most = Some(most),
                None => {
                    let message = "max_output_tokens must be an integer or \"inf\"";
                    return Err(message.to_string());
                }
            },
        }
        match change.get("tools") {
            None | Some(Json::Null) => {}
            Some(Json::Array(tools)) => {
                check_tools(tools).map_err(|error| format!("tools: {error}"))?;
                self.tools = tools.clone();
            }
            Some(_) => return Err("tools must be an array".to_string()),
        }
        if let Some(choice) = change.get("tool_choice") {
            let known = match choice {
                Json::String(name) => ["auto", "none", "required"].contains(&&name[..]),
                choice => choice.get("name").and_then(Json::as_str).is_some(),
            };
            if !known {
                let message = "tool_choice must be \"auto\", \"none\" or \"required\", or name a \
                               function";
                return Err(message.to_string());
            }
            self.tool_choice = choice.clone();
        }
        Ok(())
    }

    /// Takes what a session has under `audio.input`.
    fn update_input(&mut self, input: &Json) -> Result<(), String> {
        if let Some(format) = input.get("format") {
            let kind = format.get("type").and_then(Json::as_str);
            if let Some(kind) = kind.filter(|&kind| kind != "audio/pcm") {
                return Err(format!("the input audio is audio/pcm, not {kind}"));
            }
            if let Some(rate) = format.get("rate") {
                let rate = rate.as_usize().filter(|rate| RATES.contains(rate));
                let message = "the input audio rate must be between 8000 and 192000 Hz";
                self.rate = rate.ok_or(message)? as u32;
            }
        }
        if let Some(detection) = input.get("turn_detection") {
            let detection = Detection::read(detection);
            self.detection = detection.map_err(|error| format!("turn_detection: {error}"))?;
        }
        if let Some(wanted) = input.get("transcription") {
            let text = |name: &str| wanted.get(name).and_then(Json::as_str);
            if let Some(language) = text("language") {
                self.spoken = language.to_string();
            }
            if let Some(hint) = text("prompt") {
                self.hint = hint.to_string();
            }
        }
        Ok(())
    }

    /// The session as the client is shown it. `sound` is the rate of what the
    /// model says and the name of its voice, if it speaks.
    pub fn to_json(&self, id: &str, model: &str, sound: Option<(u32, &str)>) -> Json {
        let format = |rate: u32| {
            let rate = Json::Number(f64::from(rate));
            Json::object([("type", Json::string("audio/pcm")), ("rate", rate)])
        };
        let or_null = |text: &str| match text {
            "" => Json::Null,
            text => Json::string(text),
        };
        let detection = self.detection.map(|found| found.to_json(self.purpose));
        let mut input = vec![
            ("format", format(self.rate)),
            ("turn_detection", detection.unwrap_or(Json::Null)),
        ];
        let id = ("id", Json::string(id));
        if self.purpose == Purpose::Dictation {
            let transcription = Json::object([
                ("model", Json::string(model)),
                ("language", or_null(&self.spoken)),
                ("prompt", Json::string(&self.hint)),
            ]);
            input.push(("transcription", transcription));
            return Json::object([
                id,
                ("object", Json::string("realtime.transcription_session")),
                ("type", Json::string("transcription")),
                ("audio", Json::object([("input", object(input))])),
            ]);
        }
        let mut audio = vec![("input", object(input))];
        if let Some((rate, voice)) = sound {
            let output = [
                ("format", format(rate)),
                ("voice", or_null(voice)),
                ("language", or_null(self.language.as_deref().unwrap_or(""))),
            ];
            audio.push(("output", Json::object(output)));
        }
        let most = match self.most {
            Some(most) => Json::Number(most as f64),
            None => Json::string("inf"),
        };
        Json::object([
            id,
            ("object", Json::string("realtime.session")),
            ("type", Json::string("realtime")),
            ("model", Json::string(model)),
            ("instructions", Json::string(&self.instructions)),
            ("output_modalities", self.output.to_json()),
            ("max_output_tokens", most),
            ("tools", Json::Array(self.tools.clone())),
            ("tool_choice", self.tool_choice.clone()),
            ("audio", object(audio)),
        ])
    }

    /// The job of answering `messages`, with these tools and this limit. The
    /// model does not think first, since someone waits for it to speak.
    pub fn job(&self, messages: Vec<Message>, server: &Server) -> Result<Job, String> {
        let question = Json::object([("role", Json::string("user"))]);
        let tools = self.tools.iter().map(function_tool).collect();
        let body = Json::object([
            ("messages", Json::Array(vec![question])),
            ("tools", Json::Array(tools)),
            ("tool_choice", self.tool_choice.clone()),
            ("max_tokens", Json::Number(self.most.unwrap_or(0) as f64)),
            ("reasoning_effort", Json::string("none")),
        ]);
        let mut job = Job::from_json(&body, Kind::Chat, &server.sampler, server.seed)?;
        job.input = Input::Chat(messages);
        server.begin(&mut job);
        job.live_calls = true;
        Ok(job)
    }
}

/// Whether the arguments of every tool can be written: each has a name, and
/// the schema of its arguments makes a grammar.
fn check_tools(tools: &[Json]) -> Result<(), String> {
    for tool in tools {
        let tool = function_tool(tool);
        let function = tool.get("function").ok_or("a tool is no function")?;
        let name = function.get("name").and_then(Json::as_str);
        let name = name.ok_or("a tool has no name")?;
        if let Some(schema) = function.get("parameters") {
            Grammar::from_schema(schema).map_err(|error| format!("{name}: {error}"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn update(settings: &mut Settings, change: &str) -> Result<(), String> {
        settings.update(&Json::parse(change).unwrap(), false)
    }

    #[test]
    fn a_session_takes_all_of_a_change_or_nothing() {
        let mut settings = Settings::new(Purpose::Talk, 16_000);
        let change = r#"{"type": "realtime", "instructions": "Be brief.", "max_output_tokens": 16,
            "output_modalities": ["audio", "text"], "tool_choice": {"type": "function", "name": "f"},
            "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}],
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}},
                      "output": {"voice": "alloy", "language": "de"}}}"#;
        update(&mut settings, change).unwrap();
        let shown = settings.to_json("sess_1", "model", Some((24_000, "female")));
        let text = |path: &[&str]| {
            let at = path.iter().try_fold(&shown, |json, name| json.get(name));
            at.map(Json::to_text).unwrap_or_default()
        };
        assert_eq!(text(&["instructions"]), "\"Be brief.\"");
        assert_eq!(text(&["output_modalities"]), "[\"text\",\"audio\"]");
        assert_eq!(text(&["max_output_tokens"]), "16");
        assert_eq!(text(&["audio", "input", "format", "rate"]), "24000");
        assert_eq!(text(&["audio", "output", "voice"]), "\"female\"");
        assert_eq!(text(&["audio", "output", "language"]), "\"de\"");
        assert!(text(&["tools"]).starts_with(r#"[{"type":"function","name":"f""#));

        for (change, message) in [
            (r#"{"type": "foo"}"#, "unknown session type foo"),
            (r#"{"output_modalities": []}"#, "non-empty array"),
            (
                r#"{"output_modalities": ["video"]}"#,
                "unknown modality \"video\"",
            ),
            (r#"{"max_output_tokens": 0}"#, "max_output_tokens"),
            (r#"{"max_output_tokens": "many"}"#, "max_output_tokens"),
            (r#"{"tool_choice": "maybe"}"#, "tool_choice"),
            (
                r#"{"tools": [{"type": "function"}]}"#,
                "tools: a tool has no name",
            ),
            (r#"{"tools": 1}"#, "tools"),
            (
                r#"{"audio": {"input": {"format": {"rate": 4000}}}}"#,
                "between 8000 and 192000",
            ),
            (
                r#"{"audio": {"input": {"format": {"type": "audio/pcmu"}}}}"#,
                "audio/pcmu",
            ),
            ("[]", "must be an object"),
        ] {
            // What comes before the fault is not taken either.
            let change = change.replacen('{', r#"{"instructions": "x", "#, 1);
            let error = update(&mut settings, &change).unwrap_err();
            assert!(error.contains(message), "{error}");
        }
        assert_eq!(settings.instructions, "Be brief.");
        update(
            &mut settings,
            r#"{"max_output_tokens": "inf", "output_modalities": null}"#,
        )
        .unwrap();
        assert_eq!((settings.most, settings.output), (None, Output::Any));

        // What a session is for is settled by its first message.
        let other = Json::parse(r#"{"type": "transcription"}"#).unwrap();
        assert!(
            settings
                .update(&other, true)
                .unwrap_err()
                .contains("cannot change after")
        );
        settings.update(&other, false).unwrap();
        let shown = settings.to_json("sess_1", "model", None).to_text();
        assert!(shown.contains("realtime.transcription_session"), "{shown}");
    }

    #[test]
    fn turns_are_detected_as_the_client_says() {
        let mut settings = Settings::new(Purpose::Talk, 16_000);
        let mut set = |detection: &str| {
            let change = format!(r#"{{"audio": {{"input": {{"turn_detection": {detection}}}}}}}"#);
            update(&mut settings, &change)?;
            let shown = settings.to_json("sess_1", "model", None);
            let path = ["audio", "input", "turn_detection"];
            let shown = path.iter().try_fold(&shown, |json, name| json.get(name));
            Ok::<_, String>((settings.detection, shown.unwrap().to_text()))
        };
        // OpenAI's defaults.
        let (detection, shown) = set(r#"{"type": "server_vad"}"#).unwrap();
        let detection = detection.unwrap();
        assert_eq!(detection.rules, Rules::default());
        assert_eq!(detection.padding, Duration::from_millis(300));
        assert!(detection.answers && detection.interrupts);
        let expected = r#"{"type":"server_vad","threshold":0.5,"prefix_padding_ms":300,"silence_duration_ms":500,"idle_timeout_ms":null,"create_response":true,"interrupt_response":true}"#;
        assert_eq!(shown, expected);

        let own = r#"{"type": "server_vad", "threshold": 0.7, "prefix_padding_ms": 0,
            "silence_duration_ms": 200, "create_response": false, "idle_timeout_ms": null}"#;
        let (detection, shown) = set(own).unwrap();
        let detection = detection.unwrap();
        assert_eq!(detection.rules.silence, Duration::from_millis(200));
        assert_eq!(
            (detection.padding, detection.answers),
            (Duration::ZERO, false)
        );
        assert!(
            shown.contains(r#""threshold":0.7,"prefix_padding_ms":0,"#),
            "{shown}"
        );

        let (detection, shown) = set(r#"{"type": "semantic_vad", "eagerness": "low"}"#).unwrap();
        assert_eq!(
            detection.unwrap().rules.silence,
            Duration::from_millis(1500)
        );
        let expected = r#"{"type":"semantic_vad","eagerness":"low","create_response":true,"interrupt_response":true}"#;
        assert_eq!(shown, expected);

        for (detection, message) in [
            (r#"{}"#, "its type must be"),
            (r#"true"#, "its type must be"),
            (r#"{"type": "client_vad"}"#, "its type must be"),
            (
                r#"{"type": "server_vad", "threshold": 2}"#,
                "between 0 and 1",
            ),
            (
                r#"{"type": "server_vad", "silence_duration_ms": -1}"#,
                "silence_duration_ms must be between 0 and 10000",
            ),
            (
                r#"{"type": "server_vad", "prefix_padding_ms": 60000}"#,
                "prefix_padding_ms must be between",
            ),
            (
                r#"{"type": "server_vad", "create_response": 1}"#,
                "create_response must be true or false",
            ),
            (
                r#"{"type": "server_vad", "idle_timeout_ms": 6000}"#,
                "not supported",
            ),
            (
                r#"{"type": "semantic_vad", "eagerness": "much"}"#,
                "eagerness",
            ),
        ] {
            let error = set(detection).unwrap_err();
            assert!(error.starts_with("turn_detection: "), "{error}");
            assert!(error.contains(message), "{error}");
        }
        // None of these changed anything.
        assert_eq!(set("null").unwrap(), (None, "null".to_string()));
        set(r#"{"type": "server_vad"}"#).unwrap();

        // Nothing is answered where sounds are only written down.
        let change = r#"{"type": "transcription"}"#;
        update(&mut settings, change).unwrap();
        let shown = settings.to_json("sess_1", "model", None).to_text();
        assert!(
            shown.contains("server_vad") && !shown.contains("create_response"),
            "{shown}"
        );
    }

    #[test]
    fn tools_come_in_either_shape() {
        let flat = r#"{"type":"function","name":"f","description":"d","parameters":{}}"#;
        let chats =
            r#"{"type":"function","function":{"name":"f","description":"d","parameters":{}}}"#;
        let (flat, chats) = (Json::parse(flat).unwrap(), Json::parse(chats).unwrap());
        assert_eq!(function_tool(&flat).to_text(), chats.to_text());
        assert_eq!(function_tool(&chats).to_text(), chats.to_text());
    }
}
