//! What a model is called, who made it, and what it was made of.
//!
//! Most of it is in the model card. The rest is read from the name of the model, such
//! as `Qwen2.5-Coder-7B-Instruct`, which has the name of its kind, its size and its
//! purpose. This follows the rules of llama.cpp's converter, so that the files say the
//! same.

use std::path::Path;

use super::facts::Facts;
use super::read_json;
use super::yaml::Card;
use crate::json::Json;

/// The texts of a GGUF file about the model, in their order, and the entries of a model
/// card that have them. The first of these that says something counts.
const TEXTS: [(&str, &[&str]); 15] = [
    ("name", &["name", "model_name"]),
    ("author", &["author", "model_author", "model_creator"]),
    ("version", &["version", "model_version"]),
    ("organization", &["organization", "model_organization"]),
    ("finetune", &["finetune", "model_finetune"]),
    ("basename", &["basename", "model_basename", "model_type"]),
    ("description", &["description", "model_description"]),
    ("size_label", &["size_label", "model_size_label"]),
    ("license", &["license"]),
    ("license.name", &["license_name"]),
    ("license.link", &["license_link"]),
    ("source.url", &["url", "model_url"]),
    ("source.doi", &["doi", "model_doi"]),
    ("source.uuid", &["uuid", "model_uuid"]),
    ("source.repo_url", &["repo_url", "model_repo_url"]),
];

/// What a file says of each model and each set of texts that a model was made of.
const PARTS: [&str; 9] = [
    "name",
    "author",
    "version",
    "organization",
    "description",
    "url",
    "doi",
    "uuid",
    "repo_url",
];

/// The settings for picking tokens in `generation_config.json`, in their order. The
/// value is a whole number for the second kind.
const SAMPLING: [(&str, &str, bool); 11] = [
    ("top_k", "top_k", true),
    ("top_p", "top_p", false),
    ("min_p", "min_p", false),
    ("xtc_probability", "xtc_probability", false),
    ("xtc_threshold", "xtc_threshold", false),
    ("temp", "temperature", false),
    ("penalty_last_n", "penalty_last_n", true),
    ("penalty_repeat", "repetition_penalty", false),
    ("mirostat", "mirostat", true),
    ("mirostat_tau", "mirostat_tau", false),
    ("mirostat_eta", "mirostat_eta", false),
];

/// The numbers of weights in a model, from which it gets the label of its size. A system
/// with 32 bits converts models with more weights than it has addresses.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counts {
    /// All of them. For an adapter it is those that it changes.
    pub all: u64,
    /// Those that every token uses.
    pub shared: u64,
    /// Those of one expert in each layer.
    pub expert: u64,
    /// How many experts there are, zero for a model without.
    pub experts: usize,
    /// Whether it is only an adapter for a model.
    pub is_adapter: bool,
}

/// What is known about a model.
pub struct About {
    texts: Vec<(&'static str, String)>,
    /// What it was made of. `None` if the card does not say.
    bases: Option<Vec<Json>>,
    datasets: Option<Vec<Json>>,
    tags: Vec<String>,
    languages: Vec<String>,
    /// `generation_config.json`
    sampling: Json,
    is_adapter: bool,
}

impl About {
    /// Gathers what the files in `folder` say. `name` is what the user calls the model.
    pub fn read(folder: &Path, name: Option<&str>, counts: Counts) -> About {
        // A file that cannot be read says nothing. The model works without all this.
        let readme = std::fs::read_to_string(folder.join("README.md"));
        let card = Card::new(&readme.unwrap_or_default());
        let json = |name: &str| read_json(&folder.join(name)).unwrap_or(Json::Null);
        let mut about = About {
            texts: Vec::new(),
            bases: made_of(&card, "base_model", "", &counts),
            datasets: made_of(&card, "dataset", "datasets/", &counts),
            tags: lists(&card, ["tags", "pipeline_tag"]),
            languages: lists(&card, ["languages", "language"]),
            sampling: json("generation_config.json"),
            is_adapter: counts.is_adapter,
        };
        for (key, entries) in TEXTS {
            let text = entries.iter().find_map(|entry| match card.get(entry)? {
                Json::String(text) => Some(text),
                Json::Array(texts) if key == "license" => {
                    let texts: Vec<&str> = texts.iter().filter_map(Json::as_str).collect();
                    Some(texts.join(","))
                }
                _ => None,
            });
            about.know(key, text);
        }
        // The name may also be in the settings, if it is not a path on somebody's
        // computer.
        let config = json("config.json");
        let path = config.get("_name_or_path").and_then(Json::as_str);
        let path = path.filter(|path| path.matches('/').count() <= 1);
        let folder = match folder.file_name() {
            Some(_) => folder.to_path_buf(),
            None => folder.canonicalize().unwrap_or_default(),
        };
        let folder = folder.file_name().and_then(|name| name.to_str());
        for name in [path, folder].into_iter().flatten() {
            let id = Id::new(name, &counts);
            about.know("name", id.name.as_deref().map(title));
            about.know("organization", id.organization.as_deref().map(title));
            about.know("basename", id.basename);
            about.know("finetune", id.finetune);
            about.know("version", id.version);
            about.know("size_label", id.size);
        }
        if let Some(name) = name {
            about.texts.retain(|(key, _)| *key != "name");
            about.know("name", Some(name.to_string()));
        }
        if counts.all > 0 && !counts.is_adapter {
            about.know("size_label", Some(counts.label()));
        }
        about
    }

    /// Notes a text, unless there is one already.
    fn know(&mut self, key: &'static str, text: Option<String>) {
        if let (None, Some(text)) = (self.get(key), text) {
            self.texts.push((key, text));
        }
    }

    fn get(&self, key: &str) -> Option<&str> {
        let mut texts = self.texts.iter();
        let (_, text) = texts.find(|(name, _)| *name == key)?;
        Some(text)
    }

    /// What the model is called.
    pub fn name(&self) -> &str {
        self.get("name").unwrap_or_default()
    }

    /// The name of a file for the model with weights of the type `ty`.
    pub fn file_name(&self, ty: &str) -> String {
        let plain = |text: &str| text.trim().replace(' ', "-");
        let name = self.get("basename").or(self.get("name"));
        let mut file = plain(name.unwrap_or("model")).replace('/', "-");
        for key in ["size_label", "finetune", "version"] {
            if let Some(text) = self.get(key) {
                file = format!("{file}-{}", plain(text));
            }
        }
        let kind = if self.is_adapter { "-LoRA" } else { "" };
        format!("{file}-{}{kind}.gguf", ty.to_uppercase())
    }

    /// Writes it all down.
    pub fn tell(&self, facts: &mut Facts) {
        for (key, entry, is_whole) in SAMPLING {
            let own = format!("penalty_{}", key.trim_start_matches("penalty_"));
            let value = self.sampling.get(entry);
            let value = self.sampling.get(&own).or(value).and_then(Json::as_f64);
            let key = format!("general.sampling.{key}");
            match value {
                Some(value) if is_whole => facts.set(key, value as i32),
                Some(value) => facts.set(key, value as f32),
                None => {}
            }
        }
        for (key, _) in TEXTS {
            if let Some(text) = self.get(key) {
                facts.set(format!("general.{key}"), text);
            }
        }
        for (key, parts) in [("base_model", &self.bases), ("dataset", &self.datasets)] {
            let Some(parts) = parts else {
                continue;
            };
            facts.set(format!("general.{key}.count"), parts.len() as u32);
            for (index, part) in parts.iter().enumerate() {
                for name in PARTS {
                    if let Some(text) = part.get(name).and_then(Json::as_str) {
                        facts.set(format!("general.{key}.{index}.{name}"), text);
                    }
                }
            }
        }
        facts.set("general.tags", &self.tags[..]);
        facts.set("general.languages", &self.languages[..]);
    }
}

impl Counts {
    /// The label of the model's size, such as `1.7B`, or `8x7.0B` for experts.
    fn label(&self) -> String {
        match self.experts {
            0 => rounded(self.all),
            experts => format!("{experts}x{}", rounded(self.shared + self.expert)),
        }
    }
}

/// A number with two digits at least, and a letter for the thousands.
fn rounded(count: u64) -> String {
    let count = count as f64;
    let (scaled, letter) = match count {
        count if count > 1e12 => (count * 1e-12, 'T'),
        count if count > 1e9 => (count * 1e-9, 'B'),
        count if count > 1e6 => (count * 1e-6, 'M'),
        count => (count * 1e-3, 'K'),
    };
    // Python rounds a half to the even number here.
    let whole = format!("{}", scaled.round_ties_even());
    let digits = whole.trim_start_matches('0').len();
    format!("{scaled:.*}{letter}", 2usize.saturating_sub(digits))
}

/// The entries of a card that can have a text or a list of them, as one list.
fn lists(card: &Card, keys: [&str; 2]) -> Vec<String> {
    let mut all = Vec::new();
    for value in keys.iter().filter_map(|key| card.get(key)) {
        match value {
            Json::String(text) => all.push(text),
            Json::Array(texts) => {
                all.extend(texts.iter().filter_map(Json::as_str).map(str::to_string));
            }
            _ => {}
        }
    }
    all
}

/// The models or the texts that a model was made of. The entry of the card has one of
/// three names, and has a name or an address for each.
fn made_of(card: &Card, key: &str, place: &str, counts: &Counts) -> Option<Vec<Json>> {
    let keys = [key.to_string(), format!("{key}s"), format!("{key}_sources")];
    // The set of texts is asked for in the plural first.
    let order = if key == "dataset" {
        [1, 0, 2]
    } else {
        [0, 1, 2]
    };
    let mut keys = order.iter().map(|index| &keys[*index]);
    let key = keys.find(|key| card.has(key))?;
    let entries = match card.get(key) {
        Some(Json::Array(entries)) => entries,
        Some(entry @ Json::String(_)) => vec![entry],
        _ => Vec::new(),
    };
    let read = |entry: Json| match entry {
        Json::String(text) => source(&text, place, counts),
        entry => entry,
    };
    Some(entries.into_iter().map(read).collect())
}

/// What a name or an address says about a model or a set of texts.
fn source(text: &str, place: &str, counts: &Counts) -> Json {
    let mut parts = Vec::new();
    let is_address = ["http://", "https://", "ssh://"];
    let is_address = is_address.iter().any(|start| text.starts_with(start));
    let id = match is_address {
        true => {
            parts.push(("repo_url".to_string(), Json::string(text)));
            id_in(text, place)
        }
        false => Some(text),
    };
    if let Some(id) = id {
        let id = Id::new(id, counts);
        let mut add = |key: &str, text: Option<String>| {
            parts.extend(text.map(|text| (key.to_string(), Json::String(text))));
        };
        add("name", id.name.as_deref().map(title));
        add("organization", id.organization.as_deref().map(title));
        add("version", id.version);
        if let (Some(organization), Some(name), false) = (id.organization, id.name, is_address) {
            let address = format!("https://huggingface.co/{place}{organization}/{name}");
            add("repo_url", Some(address));
        }
    }
    Json::Object(parts)
}

/// The name of a model in its address on Hugging Face.
fn id_in<'a>(address: &'a str, place: &str) -> Option<&'a str> {
    let (_, rest) = address.split_once("://")?;
    let rest = rest.strip_prefix("huggingface.co/")?;
    let rest = rest.strip_suffix('/').unwrap_or(rest);
    let is_id = |id: &&str| {
        let parts = id.split_once('/');
        parts.is_some_and(|(organization, name)| {
            !organization.is_empty() && !name.is_empty() && !name.contains('/')
        })
    };
    let own = rest.strip_prefix(place).filter(is_id);
    own.or(Some(rest).filter(is_id))
}

/// The words of a name with capitals, except those that have some and versions.
fn title(name: &str) -> String {
    let name = name.replace('-', " ");
    let words = name.split_whitespace().map(|word| {
        let has_small = word.chars().any(char::is_lowercase);
        let is_small = has_small && !word.chars().any(char::is_uppercase);
        let number = word.strip_prefix('v').unwrap_or(word);
        let is_version = match number.len() < word.len() {
            true => is_number(number),
            false => word.starts_with(|letter: char| letter.is_ascii_digit()),
        };
        if !is_small || is_version {
            return word.to_string();
        }
        let mut before = ' ';
        let capital = |letter: char| {
            let is_first = !before.is_alphabetic();
            before = letter;
            match is_first {
                true => letter.to_uppercase().collect::<String>(),
                false => letter.to_string(),
            }
        };
        word.chars().map(capital).collect()
    });
    words.collect::<Vec<String>>().join(" ")
}

/// Whether a text is a number with any count of points between its digits.
fn is_number(text: &str) -> bool {
    let is_whole = |part: &str| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit());
    text.split('.').all(is_whole)
}

/// The parts of a model's name.
#[derive(Debug, Default, PartialEq)]
struct Id {
    /// All of it but the organization.
    name: Option<String>,
    organization: Option<String>,
    basename: Option<String>,
    finetune: Option<String>,
    version: Option<String>,
    size: Option<String>,
}

/// What a part of a name is.
#[derive(Clone, Copy, PartialEq)]
enum Role {
    Base,
    Size,
    Finetune,
    Version,
    Type,
}

impl Id {
    /// Takes `id` apart, for a model with so many weights. A size in the name that is far
    /// from that is the length of the context.
    fn new(id: &str, counts: &Counts) -> Id {
        if id.contains(' ') {
            // A name for people.
            let name = Some(id.to_string());
            return Id {
                name,
                ..Id::default()
            };
        }
        let (organization, name) = match id.split_once('/') {
            Some((organization, name)) => (Some(organization), name),
            None => (None, id),
        };
        let organization = organization.filter(|organization| !organization.starts_with('.'));
        let mut parts: Vec<(String, Vec<Role>)> = name
            .split('-')
            .filter(|part| !part.is_empty())
            .enumerate()
            .map(|(index, part)| role_of(part, index == 0, counts))
            .collect();

        // A word such as `small` says nothing next to a number.
        let has_role = |roles: &[Role], role| roles.contains(&role);
        let is_size = |(_, roles): &&(String, Vec<Role>)| has_role(roles, Role::Size);
        let has_digit = |text: &str| text.contains(|letter: char| letter.is_ascii_digit());
        if parts
            .iter()
            .filter(is_size)
            .any(|(part, _)| has_digit(part))
        {
            for (part, roles) in &mut parts {
                if part.chars().all(char::is_alphabetic) {
                    roles.retain(|role| *role != Role::Size);
                }
            }
        }
        // The first words, and versions between them, are the name of its kind.
        let mut is_start = true;
        for (part, roles) in &mut parts {
            let is_word = roles.is_empty() && part.starts_with(char::is_alphabetic);
            is_start &= is_word || has_role(roles, Role::Version);
            if is_start {
                roles.push(Role::Base);
            } else if roles.is_empty() {
                roles.push(Role::Finetune);
            }
        }
        // A version at the end is that of the model.
        for (_, roles) in parts.iter_mut().rev() {
            if !has_role(roles, Role::Base) || roles.len() < 2 {
                break;
            }
            roles.retain(|role| *role != Role::Base);
        }

        let joined = |is_it: &dyn Fn(&[Role]) -> bool| {
            let mut texts: Vec<&str> = Vec::new();
            for (part, roles) in &parts {
                let is_new = !has_role(roles, Role::Size) || !texts.contains(&&part[..]);
                if is_it(roles) && is_new {
                    texts.push(part);
                }
            }
            Some(texts.join("-")).filter(|text| !text.is_empty())
        };
        let is_base = |roles: &[Role]| has_role(roles, Role::Base);
        let mut parts = Id {
            name: Some(name.to_string()),
            organization: organization.map(str::to_string),
            basename: joined(&is_base),
            finetune: joined(&|roles| has_role(roles, Role::Finetune)),
            version: joined(&|roles| has_role(roles, Role::Version) && !is_base(roles)),
            size: joined(&|roles| has_role(roles, Role::Size)),
        };
        if parts.size.is_none() && parts.finetune.is_none() && parts.version.is_none() {
            // That says too little.
            parts.basename = None;
        }
        parts
    }
}

/// What a part of a name is, if it can be seen by itself, and how it is written.
fn role_of(part: &str, is_first: bool, counts: &Counts) -> (String, Vec<Role>) {
    let small = part.to_ascii_lowercase();
    let number = small.strip_prefix("iter").or(small.strip_prefix('v'));
    if is_number(number.unwrap_or(&small)) {
        return (part.to_string(), vec![Role::Version]);
    }
    if is_type(&small) {
        return (part.to_uppercase(), vec![Role::Type]);
    }
    if is_first {
        return (part.to_string(), Vec::new());
    }
    if small == "lora" && counts.is_adapter {
        return (part.to_string(), vec![Role::Type]);
    }
    if matches!(&small[..], "chat" | "instruct" | "vision" | "lora") {
        return (part.to_string(), vec![Role::Finetune]);
    }
    let is_word = matches!(
        &small[..],
        "small" | "mini" | "medium" | "large" | "xl" | "xxl"
    );
    if is_word {
        return (part.to_string(), vec![Role::Size]);
    }
    let Some((digits, letter)) = size_in(&small) else {
        return (part.to_string(), Vec::new());
    };
    let (size, letter) = match digits.split_once(' ') {
        // `7b1` is 7.1 billion.
        Some((whole, rest)) => (format!("{whole}.{rest}"), letter),
        None => {
            let own = part[..part.len() - 1].replace('_', ".");
            (own, letter)
        }
    };
    let thousands = "kmbt".find(letter).unwrap_or(0) as i32 + 1;
    if let (Ok(number), weights @ 1..) = (size.parse::<f64>(), counts.all) {
        let size_of_name = number * 1000f64.powi(thousands);
        let is_far = match counts.is_adapter {
            // It may be for some of the layers only, so the model may be larger.
            true => size_of_name < (weights / 8) as f64,
            false => (size_of_name - weights as f64).abs() > (7 * weights / 8) as f64,
        };
        if is_far {
            // That is how long a text can be.
            return (format!("{size}{letter}"), vec![Role::Finetune]);
        }
    }
    let letter = letter.to_ascii_uppercase();
    (format!("{size}{letter}"), vec![Role::Size])
}

/// Whether a part of a name is a type of weights, such as `q4_k_m` or `fp16`.
fn is_type(part: &str) -> bool {
    let float = part.strip_prefix('b').unwrap_or(part).strip_prefix('f');
    let float = float.map(|bits| bits.strip_prefix('p').unwrap_or(bits));
    if matches!(float, Some("16" | "32")) {
        return true;
    }
    let part = part.strip_prefix('i').unwrap_or(part);
    let mut parts = part.split('_');
    let first = parts.next().and_then(|first| first.strip_prefix('q'));
    let is_digit = |digit: &str| digit.len() == 1 && digit.as_bytes()[0].is_ascii_digit();
    first.is_some_and(is_digit) && parts.all(|part| part.chars().count() == 1)
}

/// The digits and the letter of a size in small letters: `7b`, `1.5b`, `8x7b`, `a3b`
/// or `7b1`, whose two numbers come back with a space between them.
fn size_in(part: &str) -> Option<(String, char)> {
    let mut bytes = part.as_bytes();
    let mut after = "";
    if let [.., b'k' | b'm' | b'b' | b't', b'0'..=b'9'] = bytes {
        after = &part[part.len() - 1..];
        bytes = &bytes[..bytes.len() - 1];
    }
    let (letter, digits) = bytes.split_last()?;
    if !b"kmbt".contains(letter) {
        return None;
    }
    let digits = std::str::from_utf8(digits).ok()?;
    let number = match digits.split_once('x') {
        Some((experts, number)) if is_number(experts) && !experts.contains('.') => number,
        Some(_) => return None,
        None => digits.strip_prefix('a').unwrap_or(digits),
    };
    let number = number.replace('_', ".");
    if !is_number(&number) || number.matches('.').count() > 1 {
        return None;
    }
    let digits = match after {
        "" => digits.to_string(),
        after => format!("{digits} {after}"),
    };
    Some((digits, char::from(*letter)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The parts of a name: basename, finetune, version and size.
    fn parts(name: &str, weights: u64) -> [Option<String>; 4] {
        let counts = Counts {
            all: weights,
            ..Counts::default()
        };
        let id = Id::new(name, &counts);
        [id.basename, id.finetune, id.version, id.size]
    }

    /// What llama.cpp's converter reads out of the same names.
    #[test]
    fn names_have_parts() {
        const B: u64 = 1_000_000_000;
        for (name, weights, expected) in [
            (
                "Mistral/Mixtral-8x7B-Instruct-v0.1",
                0,
                ["Mixtral", "Instruct", "v0.1", "8x7B"],
            ),
            (
                "Mixtral-8x7B-Instruct-v0.1",
                0,
                ["Mixtral", "Instruct", "v0.1", "8x7B"],
            ),
            ("Mixtral", 0, ["", "", "", ""]),
            ("Mixtral-v0.1", 0, ["Mixtral", "", "v0.1", ""]),
            (
                "hermes-2-pro-llama-3-8b-DPO",
                0,
                ["hermes-2-pro-llama-3", "DPO", "", "8B"],
            ),
            (
                "NousResearch/Meta-Llama-3-8B",
                0,
                ["Meta-Llama-3", "", "", "8B"],
            ),
            (
                "Qwen1.5-MoE-A2.7B-Chat",
                0,
                ["Qwen1.5-MoE", "Chat", "", "A2.7B"],
            ),
            ("teknium/OpenHermes-2.5", 0, ["OpenHermes", "", "2.5", ""]),
            ("huggyllama/llama-30b", 0, ["llama", "", "", "30B"]),
            ("databricks/dbrx-instruct", 0, ["dbrx", "instruct", "", ""]),
            (
                "apple/OpenELM-1_1B-Instruct",
                0,
                ["OpenELM", "Instruct", "", "1.1B"],
            ),
            (
                "bigscience/bloom-7b1-petals",
                0,
                ["bloom", "petals", "", "7.1B"],
            ),
            (
                "SanctumAI/Meta-Llama-3-8B-Instruct-32K",
                8 * B,
                ["Meta-Llama-3", "Instruct-32k", "", "8B"],
            ),
            (
                "Smollm-1.7b-instruct-16k",
                17 * B / 10,
                ["Smollm", "instruct-16k", "", "1.7B"],
            ),
            (
                "Granite-3.1-1b-a400m-instruct",
                13 * B / 10,
                ["Granite-3.1", "instruct", "", "1B-a400M"],
            ),
            (
                "Nemotron-4-340B-Instruct",
                0,
                ["Nemotron-4", "Instruct", "", "340B"],
            ),
            (
                "phi-3.5-mini-instruct",
                4 * B,
                ["phi-3.5", "instruct", "", "mini"],
            ),
            (
                "gemma-2-2b-it-q4_k_m",
                26 * B / 10,
                ["gemma-2", "it", "", "2B"],
            ),
            (
                "Phi-3-small-8k-instruct",
                7 * B,
                ["Phi-3", "8k-instruct", "", "small"],
            ),
            (
                "Ministral-3-3B-Reasoning-2512",
                3 * B,
                ["Ministral-3", "Reasoning", "2512", "3B"],
            ),
            ("v2-small-x", 0, ["v2", "x", "", "small"]),
            ("A-B-C", 0, ["", "", "", ""]),
        ] {
            let expected = expected.map(|text| (!text.is_empty()).then(|| text.to_string()));
            assert_eq!(parts(name, weights), expected, "{name}");
        }
        let id = Id::new("./model", &Counts::default());
        assert_eq!(
            (id.organization, id.name),
            (None, Some("model".to_string()))
        );
    }

    #[test]
    fn words_get_capitals() {
        for (name, expected) in [
            ("Mixtral-8x7B-Instruct-v0.1", "Mixtral 8x7B Instruct v0.1"),
            ("smollm2-135m-instruct", "Smollm2 135m Instruct"),
            ("qwen3-reranker_small", "Qwen3 Reranker_Small"),
            ("vision-v2", "Vision v2"),
        ] {
            assert_eq!(title(name), expected);
        }
    }

    #[test]
    fn sizes_have_two_digits() {
        let label = |all, experts| {
            let counts = Counts {
                all,
                shared: all / 2,
                expert: all / 8,
                experts,
                is_adapter: false,
            };
            counts.label()
        };
        assert_eq!(label(1_234_567_890, 0), "1.2B");
        assert_eq!(label(12_345_678_901, 0), "12B");
        assert_eq!(label(134_515_008, 0), "135M");
        assert_eq!(label(999, 0), "1.0K");
        assert_eq!(label(48_000_000_000, 8), "8x30B");
    }

    #[test]
    fn addresses_have_names() {
        let read = |text: &str, place: &str| source(text, place, &Counts::default()).to_text();
        assert_eq!(
            read("Qwen/Qwen3-0.6B-Base", ""),
            r#"{"name":"Qwen3 0.6B Base","organization":"Qwen","repo_url":"https://huggingface.co/Qwen/Qwen3-0.6B-Base"}"#
        );
        assert_eq!(
            read("https://huggingface.co/datasets/a/b-v1.0/", "datasets/"),
            r#"{"repo_url":"https://huggingface.co/datasets/a/b-v1.0/","name":"B v1.0","organization":"A","version":"v1.0"}"#
        );
        assert_eq!(
            read("https://example.com/a/b", ""),
            r#"{"repo_url":"https://example.com/a/b"}"#
        );
    }
}
