//! Ollama's Modelfile, which makes a model of another one.
//!
//! It is a short text that names a model and says how that one is to answer: with which
//! system message, after which example of a conversation, and with which settings. In the
//! folder of the models it is called `NAME.modelfile`, and stands for a model of that name
//! that takes no space of its own:
//!
//! ```text
//! FROM Qwen3-0.6B-Q4_K_M
//! PARAMETER temperature 1
//! SYSTEM """You are Mario from Super Mario Bros."""
//! ```
//!
//! Most of it becomes options of the command line ([`options`](Modelfile::options)), so
//! `run`, `serve` and `batch` know what to do with it. Options that were given go first.
//!
//! The same can be in the file as JSON, in the shape of a request to Ollama's `/api/create`.
//! That is for what a Modelfile cannot hold: a text with quotes at the end of a line.

use smallm::chat::{Message, Role};
use smallm::json::Json;

/// What a Modelfile says.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Modelfile {
    /// The model it makes one of: a name, a place or a file. There are several for the parts
    /// of a model, or for a model and its encoders.
    pub from: Vec<String>,
    /// Files of LoRA adapters.
    pub adapters: Vec<String>,
    /// How a conversation is written down.
    pub template: Option<String>,
    pub system: Option<String>,
    /// What was said before a conversation begins: who said it, and what.
    pub messages: Vec<(String, String)>,
    /// Settings by name, some of them more than once.
    pub parameters: Vec<(String, String)>,
    pub licenses: Vec<String>,
    /// What only Ollama has a use for.
    pub others: Vec<(String, String)>,
}

/// The settings, and the options that they stand for.
const SETTINGS: [(&str, &str); 21] = [
    ("num_ctx", "ctx"),
    ("num_predict", "max-tokens"),
    ("num_keep", "keep"),
    ("num_batch", "batch"),
    ("num_thread", "threads"),
    ("num_gpu", "gpu-layers"),
    ("draft_num_predict", "draft-max"),
    ("seed", "seed"),
    ("stop", "stop"),
    ("temperature", "temp"),
    ("top_k", "top-k"),
    ("top_p", "top-p"),
    ("min_p", "min-p"),
    ("typical_p", "typical"),
    ("repeat_last_n", "repeat-last-n"),
    ("repeat_penalty", "repeat-penalty"),
    ("presence_penalty", "presence-penalty"),
    ("frequency_penalty", "frequency-penalty"),
    ("mirostat", "mirostat"),
    ("mirostat_tau", "mirostat-ent"),
    ("mirostat_eta", "mirostat-lr"),
];

/// Settings of older Modelfiles that say how Ollama is to run a model. They change no
/// answer.
const IDLE: [&str; 10] = [
    "numa",
    "main_gpu",
    "low_vram",
    "f16_kv",
    "logits_all",
    "vocab_only",
    "use_mmap",
    "use_mlock",
    "penalize_newline",
    "tfs_z",
];

/// What only Ollama has a use for.
const OTHERS: [&str; 4] = ["renderer", "parser", "requires", "capability"];

/// The end of the name of a file in the folder of the models.
pub const SUFFIX: &str = ".modelfile";

/// Whether a file with this name is a Modelfile. Ollama's own examples call it only that.
pub fn is_named(file: &str) -> bool {
    let file = file.to_ascii_lowercase();
    file.ends_with(SUFFIX) || file == SUFFIX[1..]
}

impl Modelfile {
    /// Reads what is in a file.
    pub fn parse(text: &str) -> Result<Modelfile, String> {
        let text = text.trim_start_matches('\u{feff}');
        if text.trim_start().starts_with('{') {
            let json = Json::parse(text).map_err(|error| error.to_string())?;
            let made = Modelfile::from_json(&json)?;
            return match made.from.is_empty() {
                true => Err("it names no model in 'from'".to_string()),
                false => Ok(made),
            };
        }
        let mut made = Modelfile::default();
        let mut lines = text.lines().enumerate();
        while let Some((at, line)) = lines.next() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let wrong = |what: String| format!("line {}: {what}", at + 1);
            let (command, rest) = first_word(line);
            let command = command.to_ascii_lowercase();
            // The name of a setting, or who says a message.
            let (about, rest) = match &command[..] {
                "parameter" | "message" => first_word(rest),
                _ => ("", rest),
            };
            let value = unquote(rest, lines.by_ref().map(|(_, line)| line));
            let value = value.ok_or_else(|| wrong("the quotes are not closed".to_string()))?;
            if value.is_empty() && !matches!(&command[..], "system" | "template" | "license") {
                return Err(wrong(format!("{} has no value", command.to_uppercase())));
            }
            made.set(&command, about, value).map_err(wrong)?;
        }
        match made.from.is_empty() {
            true => Err("it has no FROM line, which names a model".to_string()),
            false => Ok(made),
        }
    }

    /// Takes what one line says.
    fn set(&mut self, command: &str, about: &str, value: String) -> Result<(), String> {
        match command {
            "from" => self.from.push(value),
            "adapter" => self.adapters.push(value),
            "template" => self.template = Some(value),
            "system" => self.system = Some(value),
            "license" => self.licenses.push(value),
            "parameter" => self.set_parameter(about, value)?,
            "message" => self.add_message(about, value)?,
            other if OTHERS.contains(&other) => self.others.push((other.to_string(), value)),
            other => return Err(format!("'{other}' is nothing that a Modelfile has")),
        }
        Ok(())
    }

    /// A setting. Only of `stop` there may be several.
    fn set_parameter(&mut self, name: &str, value: String) -> Result<(), String> {
        let name = name.to_ascii_lowercase();
        let is_known = option_of(&name).is_some();
        if !is_known && !IDLE.contains(&&name[..]) {
            return Err(format!("there is no parameter '{name}'"));
        }
        if name != "stop" {
            if is_known && value.parse::<f64>().is_err() {
                return Err(format!("the parameter '{name}' is a number, not '{value}'"));
            }
            self.parameters.retain(|(other, _)| *other != name);
        }
        self.parameters.push((name, value));
        Ok(())
    }

    /// Something that was said before. What the system says there is the system message.
    fn add_message(&mut self, role: &str, text: String) -> Result<(), String> {
        match &role.to_ascii_lowercase()[..] {
            "system" => self.system = Some(text),
            role @ ("user" | "assistant") => self.messages.push((role.to_string(), text)),
            other => {
                return Err(format!(
                    "a message is of the system, the user or the assistant, not of '{other}'"
                ));
            }
        }
        Ok(())
    }

    /// The same as text, in JSON where a Modelfile cannot hold it.
    pub fn to_text(&self) -> String {
        let text = self.to_lines();
        match Modelfile::parse(&text).is_ok_and(|read| read == *self) {
            true => text,
            false => self.to_json().to_text() + "\n",
        }
    }

    /// The same as Ollama's program shows it.
    pub fn to_lines(&self) -> String {
        let mut out = String::new();
        let mut line = |command: &str, value: &str| {
            let is_plain = !value.is_empty()
                && value.trim() == value
                && !value.contains(['\n', '\r'])
                && !value.starts_with('"');
            out.push_str(&match is_plain {
                true => format!("{command} {value}\n"),
                false => format!("{command} \"\"\"{value}\"\"\"\n"),
            });
        };
        for from in &self.from {
            line("FROM", from);
        }
        for adapter in &self.adapters {
            line("ADAPTER", adapter);
        }
        for (name, value) in &self.parameters {
            line(&format!("PARAMETER {name}"), value);
        }
        if let Some(template) = &self.template {
            line("TEMPLATE", template);
        }
        if let Some(system) = &self.system {
            line("SYSTEM", system);
        }
        for (role, text) in &self.messages {
            line(&format!("MESSAGE {role}"), text);
        }
        for (name, value) in &self.others {
            line(&name.to_uppercase(), value);
        }
        for license in &self.licenses {
            line("LICENSE", license);
        }
        out
    }

    /// Reads what a request to `/api/create` says of the model to make. The files that it
    /// brings are for others to look at.
    pub fn from_json(body: &Json) -> Result<Modelfile, String> {
        let mut made = Modelfile::default();
        for (member, command) in [
            ("from", "from"),
            ("adapters", "adapter"),
            ("template", "template"),
            ("system", "system"),
            ("license", "license"),
            ("renderer", "renderer"),
            ("parser", "parser"),
            ("requires", "requires"),
            ("capabilities", "capability"),
        ] {
            for text in texts(body.get(member)) {
                let text = text.ok_or_else(|| format!("'{member}' is no text"))?;
                made.set(command, "", text)?;
            }
        }
        match body.get("parameters") {
            None | Some(Json::Null) => {}
            Some(Json::Object(parameters)) => {
                for (name, value) in parameters {
                    for text in texts(Some(value)) {
                        let text = text.ok_or_else(|| format!("'{name}' is no setting"))?;
                        made.set_parameter(name, text)?;
                    }
                }
            }
            Some(_) => return Err("'parameters' is an object".to_string()),
        }
        match body.get("messages") {
            None | Some(Json::Null) => {}
            Some(Json::Array(messages)) => {
                for message in messages {
                    let text = |name: &str| message.get(name).and_then(Json::as_str);
                    let role = text("role").ok_or("a message has no 'role'")?;
                    let content = text("content").ok_or("a message has no 'content'")?;
                    made.add_message(role, content.to_string())?;
                }
            }
            Some(_) => return Err("'messages' is a list".to_string()),
        }
        Ok(made)
    }

    fn to_json(&self) -> Json {
        let list = |texts: &[String]| Json::Array(texts.iter().map(Json::string).collect());
        let mut members = vec![("from".to_string(), list(&self.from))];
        let mut set = |name: &str, value: Json| members.push((name.to_string(), value));
        if !self.adapters.is_empty() {
            set("adapters", list(&self.adapters));
        }
        if let Some(template) = &self.template {
            set("template", Json::string(template));
        }
        if let Some(system) = &self.system {
            set("system", Json::string(system));
        }
        if !self.parameters.is_empty() {
            let mut all: Vec<(String, Json)> = Vec::new();
            for (name, value) in &self.parameters {
                match all.iter_mut().find(|(other, _)| other == name) {
                    Some((_, Json::Array(values))) => values.push(Json::string(value)),
                    _ => all.push((name.clone(), Json::Array(vec![Json::string(value)]))),
                }
            }
            set("parameters", Json::Object(all));
        }
        if !self.messages.is_empty() {
            set("messages", messages(&self.messages));
        }
        for name in OTHERS {
            let own = self.others.iter().filter(|(other, _)| other == name);
            let own: Vec<String> = own.map(|(_, value)| value.clone()).collect();
            if !own.is_empty() {
                let name = match name {
                    "capability" => "capabilities",
                    name => name,
                };
                set(name, list(&own));
            }
        }
        if !self.licenses.is_empty() {
            set("license", list(&self.licenses));
        }
        Json::Object(members)
    }

    /// Takes what `base` says where this one says nothing, for a model that is made of one
    /// that is made itself. The files are those of `base`.
    pub fn over(mut self, base: Modelfile) -> Modelfile {
        let own = std::mem::take(&mut self.parameters);
        let inherited = base.parameters.into_iter();
        self.parameters = inherited
            .filter(|(name, _)| own.iter().all(|(other, _)| other != name))
            .collect();
        self.parameters.extend(own);
        if self.messages.is_empty() {
            self.messages = base.messages;
        }
        let join = |first: Vec<String>, then: Vec<String>| -> Vec<String> {
            let then = then.into_iter().filter(|one| !first.contains(one));
            let then: Vec<String> = then.collect();
            first.into_iter().chain(then).collect()
        };
        Modelfile {
            from: base.from,
            adapters: join(base.adapters, self.adapters),
            template: self.template.or(base.template),
            system: self.system.or(base.system),
            licenses: join(base.licenses, self.licenses),
            others: match self.others.is_empty() {
                true => base.others,
                false => self.others,
            },
            ..self
        }
    }

    /// What it says as options of the command line, but for the files that it names.
    pub fn options(&self) -> Vec<(&'static str, String)> {
        let mut options: Vec<(&'static str, String)> = Vec::new();
        for (name, value) in &self.parameters {
            let Some(option) = option_of(name) else {
                continue;
            };
            let value = match &name[..] {
                // Below zero stands for what the program finds best, or for all.
                "num_ctx" | "num_gpu" | "num_thread" | "num_batch" if value.starts_with('-') => {
                    continue;
                }
                "top_k" if value.starts_with('-') => "0".to_string(),
                _ => value.clone(),
            };
            options.push((option, value));
        }
        if let Some(system) = self.system.as_ref().filter(|text| !text.is_empty()) {
            options.push(("system", system.clone()));
        }
        // No command has this one. It tells the jobs of `batch` apart.
        for (role, text) in &self.messages {
            options.push(("message", format!("{role}: {text}")));
        }
        // One of Ollama's own is for its program only. The model's file has another.
        if let Some(template) = self.template.as_ref().filter(|text| text.contains('{')) {
            if !is_of_ollama(template) {
                options.push(("template", template.clone()));
            }
        }
        options
    }

    /// Whether it has a template that this program cannot read.
    pub fn has_foreign_template(&self) -> bool {
        self.template.as_deref().is_some_and(is_of_ollama)
    }

    /// The texts at which an answer ends.
    pub fn stop(&self) -> Vec<String> {
        let own = self.parameters.iter().filter(|(name, _)| name == "stop");
        own.map(|(_, text)| text.clone()).collect()
    }

    /// The example that a conversation begins with.
    pub fn example(&self) -> Vec<Message> {
        let own = self.messages.iter().map(|(role, text)| {
            let role = Role::from_name(role).unwrap_or(Role::User);
            Message::new(role, text.as_str())
        });
        own.collect()
    }
}

/// The messages as a request has them.
pub fn messages(messages: &[(String, String)]) -> Json {
    let messages = messages.iter().map(|(role, text)| {
        Json::object([
            ("role", Json::string(role)),
            ("content", Json::string(text)),
        ])
    });
    Json::Array(messages.collect())
}

/// The option that a setting stands for.
fn option_of(name: &str) -> Option<&'static str> {
    let known = SETTINGS.iter().find(|(own, _)| *own == name);
    known.map(|(_, option)| *option)
}

/// The text or texts of a member, `None` for each that is something else. Numbers and
/// choices are settings that are written as they are in JSON.
fn texts(value: Option<&Json>) -> Vec<Option<String>> {
    let text = |value: &Json| match value {
        Json::String(text) => Some(text.clone()),
        Json::Bool(_) | Json::Number(_) | Json::Whole(_) | Json::Real(_) => Some(value.to_text()),
        _ => None,
    };
    match value {
        None | Some(Json::Null) => Vec::new(),
        Some(Json::Array(values)) => values.iter().map(text).collect(),
        Some(value) => vec![text(value)],
    }
}

/// Whether a template is written for Ollama, in the language of Go's templates. What stands
/// between its braces begins with a dot, a variable or one of a few words. In the templates
/// that models bring along, which are in Jinja, none of that means anything.
fn is_of_ollama(template: &str) -> bool {
    const WORDS: [&str; 7] = ["if", "range", "end", "else", "with", "define", "template"];
    template.split("{{").skip(1).any(|action| {
        let action = action.trim_start_matches('-').trim_start();
        let word = action.split(|c: char| !c.is_ascii_alphanumeric() && c != '_');
        action.starts_with(['.', '$']) || word.take(1).any(|word| WORDS.contains(&word))
    })
}

/// The first word of a line, and what comes after it.
fn first_word(line: &str) -> (&str, &str) {
    let (word, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    (word, rest.trim())
}

/// The value that begins with `first`. One in quotes goes on over the next `lines` until a
/// line ends with the same quotes. `None` if none does.
fn unquote<'t>(first: &str, mut lines: impl Iterator<Item = &'t str>) -> Option<String> {
    let known = ["\"\"\"", "\""];
    let Some(quotes) = known.into_iter().find(|own| first.starts_with(own)) else {
        return Some(first.to_string());
    };
    let mut text = first.to_string();
    loop {
        let whole = text.trim_end();
        if whole.len() >= 2 * quotes.len() && whole.ends_with(quotes) {
            return Some(whole[quotes.len()..whole.len() - quotes.len()].to_string());
        }
        text.push('\n');
        text.push_str(lines.next()?);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(list: &[(&str, &str)]) -> Vec<(String, String)> {
        let own = list.iter().map(|(a, b)| (a.to_string(), b.to_string()));
        own.collect()
    }

    #[test]
    fn a_modelfile_is_read_as_ollama_reads_it() {
        let text = "# one\r\nFROM ./model-*.gguf\r\n\n  from ./mmproj.gguf\nPARAMETER temperature 0.7\n\
                    parameter temperature 1\nPARAMETER stop \"<|end|>\"\nPARAMETER stop AI assistant:\n\
                    ADAPTER ./tuned.gguf\nSYSTEM \"\"\"You are \"Mario\".\n  Say so.\"\"\"  \n\
                    MESSAGE user Is Toronto in Canada?\nMessage Assistant yes\n\
                    TEMPLATE \"\"\"\n{{ .Prompt }}\n\"\"\"\nLICENSE \"\"\nREQUIRES 0.14.0\n";
        let made = Modelfile::parse(text).unwrap();
        let expected = Modelfile {
            from: vec!["./model-*.gguf".to_string(), "./mmproj.gguf".to_string()],
            adapters: vec!["./tuned.gguf".to_string()],
            template: Some("\n{{ .Prompt }}\n".to_string()),
            system: Some("You are \"Mario\".\n  Say so.".to_string()),
            messages: pairs(&[("user", "Is Toronto in Canada?"), ("assistant", "yes")]),
            parameters: pairs(&[
                ("temperature", "1"),
                ("stop", "<|end|>"),
                ("stop", "AI assistant:"),
            ]),
            licenses: vec![String::new()],
            others: pairs(&[("requires", "0.14.0")]),
        };
        assert_eq!(made, expected);
        // The system may also speak in a message.
        let made = Modelfile::parse("FROM a\nMESSAGE system Be brief.").unwrap();
        assert_eq!(made.system.as_deref(), Some("Be brief."));

        for (text, expected) in [
            ("", "no FROM"),
            ("SYSTEM hello", "no FROM"),
            ("FROM", "line 1: FROM has no value"),
            ("FROM a\nSYSTEM \"\"\"never\nends", "line 2: the quotes"),
            ("FROM a\n\nSAY hello", "line 3: 'say' is nothing"),
            ("FROM a\nPARAMETER tempo 1", "no parameter 'tempo'"),
            ("FROM a\nPARAMETER top_k all", "is a number, not 'all'"),
            ("FROM a\nMESSAGE tool 5", "not of 'tool'"),
            ("{\"system\": \"a\"}", "no model in 'from'"),
        ] {
            let error = Modelfile::parse(text).unwrap_err();
            assert!(error.contains(expected), "{text:?}: {error}");
        }
    }

    #[test]
    fn what_is_written_is_read_again() {
        let plain = Modelfile {
            from: vec!["smol".to_string()],
            system: Some(" You say \"yes\".\n\nOnly that. ".to_string()),
            messages: pairs(&[("user", "\"Well?\""), ("assistant", "yes")]),
            parameters: pairs(&[("num_ctx", "4096"), ("stop", "\n"), ("stop", " b")]),
            others: pairs(&[("capability", "decision")]),
            ..Modelfile::default()
        };
        let text = plain.to_text();
        assert!(text.starts_with("FROM smol\nPARAMETER num_ctx 4096\n"));
        assert_eq!(Modelfile::parse(&text).unwrap(), plain);
        // Quotes at the end of a line, and other ends of lines, are for JSON.
        for text in [
            "Comment so:\n\"\"\"This adds.\"\"\"\nNothing else.",
            "a\r\nb",
            "a\"\"\"\nb",
        ] {
            let made = Modelfile {
                system: Some(text.to_string()),
                template: Some("{% if a %}{{ b }}{% endif %}".to_string()),
                licenses: vec!["one".to_string(), "two".to_string()],
                adapters: vec!["x.gguf".to_string()],
                ..plain.clone()
            };
            let written = made.to_text();
            assert!(written.starts_with('{'), "{written}");
            assert_eq!(Modelfile::parse(&written).unwrap(), made);
        }
    }

    #[test]
    fn a_request_says_the_same() {
        let body = r#"{"model": "mario", "from": "smol", "system": "You are Mario.",
            "parameters": {"temperature": 0.5, "num_ctx": 4096, "stop": ["a", "b"], "seed": null},
            "messages": [{"role": "user", "content": "Hi"}], "license": ["MIT", "BSD"],
            "stream": false}"#;
        let made = Modelfile::from_json(&Json::parse(body).unwrap()).unwrap();
        let settings = [
            ("temperature", "0.5"),
            ("num_ctx", "4096"),
            ("stop", "a"),
            ("stop", "b"),
        ];
        assert_eq!(made.parameters, pairs(&settings));
        assert_eq!(made.licenses, ["MIT", "BSD"]);
        assert_eq!(
            made.options(),
            [
                ("temp", "0.5".to_string()),
                ("ctx", "4096".to_string()),
                ("stop", "a".to_string()),
                ("stop", "b".to_string()),
                ("system", "You are Mario.".to_string()),
                ("message", "user: Hi".to_string()),
            ]
        );
        assert_eq!(made.stop(), ["a", "b"]);
        assert_eq!(made.example()[0].content, "Hi");
        // What stands for a choice of the program is none, and all are 0.
        let text = "FROM a\nPARAMETER num_gpu -1\nPARAMETER top_k -1\nPARAMETER num_predict -1";
        let options = Modelfile::parse(text).unwrap().options();
        let expected = [("top-k", "0".to_string()), ("max-tokens", "-1".to_string())];
        assert_eq!(options, expected);
        for wrong in [
            r#"{"parameters": {"tempo": 1}}"#,
            r#"{"parameters": {"stop": {}}}"#,
            r#"{"parameters": 1}"#,
            r#"{"messages": [{"role": "user"}]}"#,
            r#"{"from": {}}"#,
        ] {
            let body = Json::parse(wrong).unwrap();
            assert!(Modelfile::from_json(&body).is_err(), "{wrong}");
        }
    }

    #[test]
    fn every_setting_is_an_option() {
        use crate::commands::{run, serve};
        for (name, option) in SETTINGS {
            let is_in = |help: String| help.contains(&format!("--{option} "));
            assert!(is_in(run::help()), "{name}: --{option}");
            // A server gives the texts to stop at to each request itself.
            assert!(is_in(serve::help()) || name == "stop", "{name}: --{option}");
        }
    }

    #[test]
    fn a_model_that_is_made_of_a_made_one_has_what_that_has() {
        let base = "FROM smol\nSYSTEM Be brief.\nPARAMETER top_k 5\nPARAMETER stop a\n\
                    PARAMETER stop b\nMESSAGE user Hi\nLICENSE MIT\nADAPTER one.gguf";
        let own = "FROM base\nPARAMETER stop c\nPARAMETER seed 1\nLICENSE BSD\nLICENSE MIT";
        let made = Modelfile::parse(own)
            .unwrap()
            .over(Modelfile::parse(base).unwrap());
        let expected = "FROM smol\nADAPTER one.gguf\nPARAMETER top_k 5\nPARAMETER stop c\n\
                        PARAMETER seed 1\nSYSTEM Be brief.\nMESSAGE user Hi\nLICENSE MIT\n\
                        LICENSE BSD\n";
        assert_eq!(made.to_lines(), expected);
    }

    #[test]
    fn templates_of_ollama_are_told_from_those_of_models() {
        for (template, is_foreign) in [
            ("{{ if .System }}<|system|>{{ .System }}{{ end }}", true),
            ("{{- range $i, $_ := .Messages }}{{- end }}", true),
            ("{{.Prompt}}", true),
            ("{{ $last := 1 }}", true),
            (
                "{% for message in messages %}{{ message.content }}{% endfor %}",
                false,
            ),
            ("{{- bos_token }}{{ '<|user|>' + iff }}", false),
            ("{{ ending }}", false),
            ("chatml", false),
        ] {
            let made = Modelfile {
                template: Some(template.to_string()),
                ..Modelfile::default()
            };
            assert_eq!(made.has_foreign_template(), is_foreign, "{template}");
            let is_used = !is_foreign && template.contains('{');
            assert_eq!(made.options().len(), usize::from(is_used), "{template}");
        }
    }
}
