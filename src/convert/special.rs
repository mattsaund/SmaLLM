//! The tokens of a vocabulary that have a purpose, such as the one that starts a text,
//! and what else its files say about how to read and write text.
//!
//! Hugging Face's library has that in up to five files, which do not always agree.
//! llama.cpp's converter has rules for which of them to believe, and these are the same.

use std::path::Path;

use super::config::Config;
use super::facts::Facts;
use super::{read_json, read_text};
use crate::error::Result;
use crate::json::Json;

/// The purposes that most vocabularies have tokens for.
pub const USUAL: [&str; 7] = ["bos", "eos", "unk", "sep", "pad", "cls", "mask"];

/// What the files of a tokenizer say about its tokens.
pub struct Special {
    /// The purposes that are looked for.
    purposes: Vec<&'static str>,
    /// The tokens for them.
    ids: Vec<(&'static str, u32)>,
    /// Whether they are put around each text.
    adds: Vec<(&'static str, bool)>,
    template: Option<Json>,
    /// Further facts: their keys and values.
    others: Vec<(&'static str, Json)>,
    /// Whether Hugging Face's library starts and ends each text with a token, where its
    /// class for the vocabulary decides that and not `tokenizer.json`.
    pub around: Option<[bool; 2]>,
}

/// Those classes, and whether they start a text with a token if nothing is said.
const BY_CLASS: [(&str, bool); 5] = [
    ("LlamaTokenizer", true),
    ("CodeLlamaTokenizer", true),
    ("GemmaTokenizer", true),
    ("CohereTokenizer", true),
    ("GPTNeoXTokenizer", false),
];

impl Special {
    /// Reads them for the model in `folder`. `tokenizer` is its `tokenizer.json`, if it
    /// has one. Tokens from `count` on are not there.
    pub fn read(
        folder: &Path,
        tokenizer: Option<&Json>,
        purposes: &[&'static str],
        count: Option<usize>,
    ) -> Result<Special> {
        let mut special = Special {
            purposes: purposes.to_vec(),
            ids: Vec::new(),
            adds: Vec::new(),
            template: None,
            others: Vec::new(),
            around: None,
        };
        let path = folder.join("tokenizer_config.json");
        let config = match path.is_file() {
            true => Config::from_json(&read_json(&path)?),
            false => None,
        };
        let has_config = config.is_some();
        let mut config = config.unwrap_or_default();
        if let Some(tokenizer) = tokenizer {
            special.normalize(tokenizer.get("normalizer"));
            special.split(tokenizer.get("pre_tokenizer"));
            special.surround(tokenizer.get("post_processor"), &mut config, has_config);
        }
        if has_config {
            let class = config.text("tokenizer_class").unwrap_or_default();
            let class = class.strip_suffix("Fast").unwrap_or(class);
            let class = BY_CLASS.iter().find(|(name, _)| *name == class);
            special.around = class.map(|(_, starts)| {
                let adds = |key: &str| config.get(key).and_then(Json::as_bool);
                [
                    adds("add_bos_token").unwrap_or(*starts),
                    adds("add_eos_token").unwrap_or(false),
                ]
            });
            special.template = template_of(folder, &config)?;
            if let Some(cleans @ Json::Bool(_)) = config.get("clean_up_tokenization_spaces") {
                special.others.push(("clean_spaces", cleans.clone()));
            }
            let added = tokenizer.and_then(|tokenizer| tokenizer.get("added_tokens")?.as_array());
            special.name(&config, added.unwrap_or_default(), count);
        }
        let model = Config::read(folder)?;
        let text = model.get("text_config").and_then(Config::from_json);
        for purpose in special.purposes.clone() {
            let key = format!("{purpose}_token_id");
            // Several tokens are no token here.
            let id = match model.get(&key) {
                Some(id) => id.as_usize(),
                None => text.as_ref().and_then(|text| text.whole(&key)),
            };
            special.set(purpose, id, count);
        }
        Ok(special)
    }

    /// Says that the token `id` is for `purpose`. The first one that is said counts.
    pub fn set(&mut self, purpose: &'static str, id: Option<usize>, count: Option<usize>) {
        let known = self.ids.iter().any(|(other, _)| *other == purpose);
        let id = id.filter(|id| count.is_none_or(|count| *id < count));
        if let (Some(id), false) = (id, known) {
            self.ids.push((purpose, id as u32));
        }
    }

    /// Writes all of it down.
    pub fn tell(&self, facts: &mut Facts) {
        for (purpose, id) in &self.ids {
            let key = match *purpose {
                "unk" => "unknown",
                "sep" => "seperator",
                "pad" => "padding",
                "bos" | "eos" | "mask" | "eot" | "eom" => purpose,
                // llama.cpp finds the others by their texts.
                _ => continue,
            };
            facts.set(format!("tokenizer.ggml.{key}_token_id"), *id);
        }
        for (purpose, adds) in &self.adds {
            if matches!(*purpose, "bos" | "eos" | "sep") {
                facts.set(format!("tokenizer.ggml.add_{purpose}_token"), *adds);
            }
        }
        match &self.template {
            Some(Json::String(template)) => {
                facts.set("tokenizer.chat_template", &template[..]);
            }
            Some(Json::Array(templates)) => tell_templates(templates, facts),
            _ => {}
        }
        for key in [
            "normalizer.nfc",
            "normalizer.lowercase",
            "normalizer.strip_accents",
            "clean_spaces",
            "metaspace.prepend_scheme",
        ] {
            let mut said = self.others.iter().filter(|(name, _)| *name == key);
            match said.next_back() {
                Some((_, Json::Bool(value))) => facts.set(format!("tokenizer.ggml.{key}"), *value),
                Some((_, Json::String(text))) => {
                    facts.set(format!("tokenizer.ggml.{key}"), &text[..]);
                }
                _ => {}
            }
        }
    }

    /// What is done to the letters of a text before anything else.
    fn normalize(&mut self, normalizer: Option<&Json>) {
        let Some(normalizer) = normalizer else {
            return;
        };
        let yes = Json::Bool(true);
        match normalizer.get("type").and_then(Json::as_str) {
            Some("Lowercase") => self.others.push(("normalizer.lowercase", yes)),
            Some("NFC") => self.others.push(("normalizer.nfc", yes)),
            Some("StripAccents") => self.others.push(("normalizer.strip_accents", yes)),
            Some("Sequence") => {
                let steps = normalizer.get("normalizers").and_then(Json::as_array);
                for step in steps.unwrap_or_default() {
                    self.normalize(Some(step));
                }
            }
            _ => {}
        }
    }

    /// Where a space is put before a text, for those that take spaces as letters.
    fn split(&mut self, splitter: Option<&Json>) {
        let Some(splitter) = splitter else {
            return;
        };
        match splitter.get("type").and_then(Json::as_str) {
            Some("Metaspace") => {
                if let Some(scheme) = splitter.get("prepend_scheme") {
                    let key = "metaspace.prepend_scheme";
                    self.others.push((key, scheme.clone()));
                }
            }
            Some("Sequence") => {
                let steps = splitter.get("pretokenizers").and_then(Json::as_array);
                for step in steps.unwrap_or_default() {
                    self.split(Some(step));
                }
            }
            _ => {}
        }
    }

    /// Says whether `purpose` is put around each text.
    fn adds(&mut self, purpose: &'static str, adds: bool) {
        match self.adds.iter_mut().find(|(other, _)| *other == purpose) {
            Some((_, old)) => *old = adds,
            None => self.adds.push((purpose, adds)),
        }
    }

    /// The tokens that are put around each text.
    fn surround(&mut self, processor: Option<&Json>, config: &mut Config, has_config: bool) {
        // A text of the one class starts with [CLS] and ends with [SEP].
        for (purpose, other) in [("bos_token", "cls_token"), ("eos_token", "sep_token")] {
            if let (None, Some(token)) = (said(config, purpose), said(config, other)) {
                config.set(purpose, token);
            }
        }
        let Some(processor) = processor.filter(|processor| !matches!(processor, Json::Null)) else {
            return;
        };
        let steps = processor.get("processors").and_then(Json::as_array);
        for step in steps.unwrap_or(std::slice::from_ref(processor)) {
            match step.get("type").and_then(Json::as_str) {
                Some("ByteLevel") => {
                    for purpose in ["bos", "eos"] {
                        if !self.adds.iter().any(|(other, _)| *other == purpose) {
                            self.adds.push((purpose, false));
                        }
                    }
                }
                Some("TemplateProcessing") => self.follow(step, config, has_config),
                Some("RobertaProcessing") => {
                    for purpose in ["bos", "eos", "sep"] {
                        self.adds(purpose, true);
                    }
                    for (key, name, other) in [
                        ("cls", "cls_token", "bos_token"),
                        ("sep", "sep_token", "eos_token"),
                    ] {
                        if said(config, name).is_none() {
                            let own = step.get(key).and_then(|token| token.as_array()?.first());
                            let token = own.cloned().or_else(|| said(config, other));
                            config.set(name, token.unwrap_or(Json::Null));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Reads which tokens a template puts around one text, and between two.
    fn follow(&mut self, step: &Json, config: &mut Config, has_config: bool) {
        let list = |key: &str| step.get(key).and_then(Json::as_array).unwrap_or_default();
        let (single, pair) = (list("single"), list("pair"));
        let token = |part: Option<&Json>| -> Option<Json> {
            let id = part?.get("SpecialToken")?.get("id")?;
            id.as_str().filter(|id| !id.is_empty())?;
            Some(id.clone())
        };
        let mut start = said(config, "bos_token");
        let mut end = said(config, "eos_token");
        let (mut first, mut last) = (None, None);
        if single.len() > 1 {
            first = token(single.first());
            if let Some(first) = &first {
                let mut class = said(config, "cls_token");
                if !has_config {
                    start = Some(first.clone());
                } else if start.as_ref() != Some(first) && class.as_ref() != Some(first) {
                    if start.is_none() {
                        config.set("bos_token", first.clone());
                        start = Some(first.clone());
                    }
                    if class.is_none() {
                        config.set("cls_token", first.clone());
                        class = Some(first.clone());
                    }
                }
                let is_known = start.as_ref() == Some(first) || class.as_ref() == Some(first);
                self.adds("bos", is_known);
            }
            last = token(single.last());
            if let Some(last) = &last {
                if has_config && end.as_ref() != Some(last) {
                    // The end of a turn is another token than the end of a text.
                    for (purpose, key) in [("eot", "eot_token"), ("eom", "eom_token")] {
                        if !self.purposes.contains(&purpose) {
                            self.purposes.push(purpose);
                            config.set(key, end.clone().unwrap_or(Json::Null));
                            break;
                        }
                    }
                    config.set("eos_token", last.clone());
                }
                end = Some(last.clone());
                self.adds("eos", true);
            }
        }
        // Of A, a separator, an end and B only what lies between counts.
        let starts_so = first.is_some() && token(pair.first()) == first;
        let ends_so = last.is_some() && pair.len() > 1 && token(pair.last()) == last;
        let to = pair.len() - usize::from(ends_so);
        let Some(pair) = pair.get(usize::from(starts_so)..to) else {
            return;
        };
        let is_text = |part: Option<&Json>, name: &str| {
            let id = part.and_then(|part| part.get("Sequence")?.get("id")?.as_str());
            id == Some(name)
        };
        if pair.len() < 3 || !is_text(pair.first(), "A") || !is_text(pair.last(), "B") {
            return;
        }
        let between = &pair[1..pair.len() - 1];
        let separator = said(config, "sep_token");
        let parts = |part: Option<&Json>| {
            let part = token(part);
            part.is_some() && (part == separator || part == end)
        };
        let adds =
            parts(between.first()) && last.is_none() || between.len() == 2 && parts(between.last());
        self.adds("sep", adds);
        if adds && separator.is_none() && has_config {
            config.set("sep_token", end.unwrap_or(Json::Null));
        }
    }

    /// Finds the tokens for the purposes by their texts, which `tokenizer_config.json`
    /// has.
    fn name(&mut self, config: &Config, added: &[Json], count: Option<usize>) {
        for purpose in self.purposes.clone() {
            let adds = config.get(&format!("add_{purpose}_token"));
            if let Some(adds) = adds.and_then(Json::as_bool) {
                if !self.adds.iter().any(|(other, _)| *other == purpose) {
                    self.adds.push((purpose, adds));
                }
            }
            let Some(token) = config.get(&format!("{purpose}_token")) else {
                continue;
            };
            let text = token.as_str().or_else(|| token.get("content")?.as_str());
            let Some(text) = text else {
                continue;
            };
            let is_it = |token: &&Json| token.get("content").and_then(Json::as_str) == Some(text);
            let id = added.iter().find(is_it).and_then(|token| token.get("id"));
            self.set(purpose, id.and_then(Json::as_usize), count);
        }
    }
}

/// A setting that says something. An empty text does not.
fn said(config: &Config, key: &str) -> Option<Json> {
    let value = config.get(key)?;
    (value.as_str() != Some("")).then(|| value.clone())
}

/// The template that makes one text of a conversation. There may be several, for
/// different purposes.
fn template_of(folder: &Path, config: &Config) -> Result<Option<Json>> {
    let (jinja, json) = (
        folder.join("chat_template.jinja"),
        folder.join("chat_template.json"),
    );
    if jinja.is_file() {
        let usual = Json::String(read_text(&jinja)?);
        let more = folder.join("additional_chat_templates");
        if !more.is_dir() {
            return Ok(Some(usual));
        }
        let mut paths = Vec::new();
        for entry in std::fs::read_dir(&more)? {
            paths.push(entry?.path());
        }
        paths.retain(|path| path.extension().is_some_and(|end| end == "jinja"));
        paths.sort();
        if paths.is_empty() {
            return Ok(Some(usual));
        }
        let named = |name: &str, template: Json| {
            Json::object([("name", Json::string(name)), ("template", template)])
        };
        let mut templates = vec![named("default", usual)];
        for path in paths {
            let name = path.file_stem().and_then(|name| name.to_str());
            templates.push(named(name.unwrap_or(""), Json::String(read_text(&path)?)));
        }
        return Ok(Some(Json::Array(templates)));
    }
    if json.is_file() {
        return Ok(read_json(&json)?.get("chat_template").cloned());
    }
    Ok(config.get("chat_template").cloned())
}

/// Writes down with what words an LFM3 is asked to write or to speak a text, if the one
/// in `folder` hears and speaks. Its own files only have those for a conversation.
pub fn tell_spoken(folder: &Path, facts: &mut Facts) -> Result<()> {
    /// What it speaks. A request may name a language by its code or in English.
    const LANGUAGES: &str = concat!(
        r#"{"ar": "Arabic", "da": "Danish", "de": "German", "el": "Greek", "#,
        r#""en": "American English", "en-us": "American English", "#,
        r#""en-gb": "British English", "fi": "Finnish", "fr": "French", "#,
        r#""he": "Hebrew", "it": "Italian", "ja": "Japanese", "ko": "Korean", "#,
        r#""nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "es": "Spanish", "#,
        r#""sv": "Swedish", "tr": "Turkish", "zh": "Chinese"}"#,
    );
    const WRITE: &str = concat!(
        "{{- bos_token -}}",
        r"{{- '<|im_start|>system\nPerform live ASR.<|im_end|>\n' -}}",
        r"{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}",
    );
    const SPEAK: &str = concat!(
        "{%- set code = (language | lower) if language is defined and language else 'en' -%}",
        "{%- set lang = names[code] if code in names else language -%}",
        "{%- set v = (voice | lower) if voice is defined and voice and (voice | lower) in \
         ['female', 'male'] else 'female' -%}",
        "{{- bos_token -}}",
        r"{{- '<|im_start|>system\nPerform TTS in ' + lang + ' using a ' + v + ",
        r"' voice.<|im_end|>\n' -}}",
        r"{{- '<|im_start|>user\n' + messages[0]['content'] + '<|im_end|>\n' -}}",
        r"{{- '<|im_start|>assistant\n",
    );
    let config = read_json(&folder.join("config.json"))?;
    // LFM3-Omni begins each of its turns with an empty thought.
    let (writes, thought) = match config.get("model_type").and_then(Json::as_str) {
        Some("lfm3_audio") => (true, ""),
        Some("lfm3_omni") => (false, "<think></think>"),
        _ => return Ok(()),
    };
    let speak = format!("{{%- set names = {LANGUAGES} -%}}{SPEAK}{thought}<|audio_start|>' -}}}}");
    let named = |name: &str, template: &str| {
        Json::object([
            ("name", Json::string(name)),
            ("template", Json::string(template)),
        ])
    };
    let mut templates = vec![named("tts", &speak)];
    if writes {
        templates.insert(0, named("asr", WRITE));
    }
    tell_templates(&templates, facts);
    Ok(())
}

/// Writes down several templates by their names. The one called `default` is the usual
/// one.
fn tell_templates(templates: &[Json], facts: &mut Facts) {
    let mut names = Vec::new();
    let mut usual = None;
    for template in templates {
        let text = |key: &str| template.get(key).and_then(Json::as_str);
        let is_plain = |letter: char| letter.is_ascii_alphanumeric();
        let name = text("name").unwrap_or("");
        let name = name.replace(|letter| !is_plain(letter), "_");
        match text("template") {
            Some(template) if name == "default" => usual = Some(template),
            Some(template) if !name.is_empty() => {
                facts.set(format!("tokenizer.chat_template.{name}"), template);
                if !names.contains(&name) {
                    names.push(name);
                }
            }
            _ => {}
        }
    }
    facts.set("tokenizer.chat_templates", &names[..]);
    if let Some(usual) = usual {
        facts.set("tokenizer.chat_template", usual);
    }
}
