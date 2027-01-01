//! What the answers of a job depend on: its model, and every option that may
//! change them.
//!
//! The name of a job is made of these, so a run with others does not go on with
//! it. The journal has them as well, for that run to say what differs. That is not
//! always plain from the command: options also come from the settings file, and a
//! service that has no home folder has none.

use std::collections::BTreeSet;

use smallm::json::Json;

use super::request::digest;

/// What the model goes by here. The others are names of options.
pub const MODEL: &str = "model";

/// Options that name files. What is in them belongs to the job, and not where
/// they are.
pub const FILES: [&str; 4] = ["lora", "control-vector", "mmproj", "chat-template-file"];

/// The most characters of a value that a message shows.
const SHOWN: usize = 40;

/// Names and values, in an order that does not depend on that of the command. In
/// the place of a file there is a checksum of it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Settings(Vec<(String, String)>);

impl Settings {
    pub fn add(&mut self, name: &str, value: String) {
        self.0.push((name.to_string(), value));
    }

    /// The name of the jobs with these settings. Another model, or another
    /// setting, has another name.
    pub fn name(&self) -> String {
        let mut parts = vec!["smallm batch 2".as_bytes()];
        for (name, value) in &self.0 {
            parts.extend([name.as_bytes(), value.as_bytes()]);
        }
        digest(&parts)
    }

    pub fn to_json(&self) -> Json {
        let pair = |(name, value): &(String, String)| {
            Json::Array(vec![Json::string(name), Json::string(value)])
        };
        Json::Array(self.0.iter().map(pair).collect())
    }

    /// What a journal says that the settings were.
    pub fn read(json: &Json) -> Option<Settings> {
        let pair = |pair: &Json| match pair.as_array()? {
            [name, value] => Some((name.as_str()?.to_string(), value.as_str()?.to_string())),
            _ => None,
        };
        let pairs = json.as_array()?.iter().map(pair);
        pairs.collect::<Option<_>>().map(Settings)
    }

    /// Every value that `name` has.
    fn values(&self, name: &str) -> Vec<&str> {
        let named = self.0.iter().filter(|(other, _)| other == name);
        named.map(|(_, value)| &**value).collect()
    }

    /// In words, what was otherwise in a job with these settings than it is `now`.
    /// Nothing is known of a job whose journal has no settings. Those of 0.8.4 have
    /// none.
    pub fn differences(&self, now: &Settings) -> Vec<String> {
        if self.0.is_empty() {
            return Vec::new();
        }
        let all = self.0.iter().chain(&now.0);
        let names: BTreeSet<&str> = all.map(|(name, _)| &**name).collect();
        let mut differences = Vec::new();
        for name in names {
            let (was, is) = (self.values(name), now.values(name));
            if was == is {
                continue;
            }
            let is_file = FILES.contains(&name);
            let said = |values: &[&str]| match values {
                [] => "not set".to_string(),
                _ if is_file => "set".to_string(),
                values => shown(values),
            };
            differences.push(if name == MODEL {
                "the model was another one".to_string()
            } else if is_file && !was.is_empty() && !is.is_empty() {
                format!("--{name} was another file")
            } else {
                format!("--{name} was {} and is {}", said(&was), said(&is))
            });
        }
        differences
    }
}

/// Values as a message has them. That of an on/off option is empty.
pub fn shown(values: &[&str]) -> String {
    let one = |value: &&str| {
        let is_plain = |c: char| !c.is_whitespace() && !c.is_control() && c != '"';
        match value.char_indices().nth(SHOWN) {
            Some((end, _)) => format!("{:?}...", &value[..end]),
            None if value.is_empty() => "set".to_string(),
            None if value.chars().all(is_plain) => value.to_string(),
            None => format!("{value:?}"),
        }
    };
    values.iter().map(one).collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(pairs: &[(&str, &str)]) -> Settings {
        let mut settings = Settings::default();
        for (name, value) in pairs {
            settings.add(name, value.to_string());
        }
        settings
    }

    #[test]
    fn a_job_says_what_differs_from_another() {
        let first = [
            (MODEL, "story 12ab"),
            ("ignore-eos", ""),
            ("lora", "34cd 1"),
            (
                "system",
                "You are a pirate, and you have been one for all of your life.",
            ),
            ("temp", "0.3"),
        ];
        let second = [
            (MODEL, "story 56ef"),
            ("lora", "78ab 1"),
            ("mmproj", "90cd"),
            ("system", "Be \"brief\"."),
            ("temp", "0.5"),
            ("top-k", "5"),
        ];
        let (first, second) = (settings(&first), settings(&second));
        assert_eq!(
            first.differences(&second),
            [
                "--ignore-eos was set and is not set",
                "--lora was another file",
                "--mmproj was not set and is set",
                "the model was another one",
                "--system was \"You are a pirate, and you have been one \"... and is \
                 \"Be \\\"brief\\\".\"",
                "--temp was 0.3 and is 0.5",
                "--top-k was not set and is 5",
            ]
        );
        assert!(Settings::default().differences(&second).is_empty());
        assert_eq!(
            second.differences(&first)[2..4],
            [
                "--mmproj was set and is not set",
                "the model was another one"
            ]
        );
        assert!(first.differences(&first).is_empty());

        // The name is that of all of them, and the journal has them.
        assert_ne!(first.name(), second.name());
        assert_ne!(
            settings(&[("a", "b")]).name(),
            settings(&[("ab", "")]).name()
        );
        let read = Json::parse(&first.to_json().to_text()).unwrap();
        assert_eq!(Settings::read(&read), Some(first));
        assert_eq!(Settings::read(&Json::parse("[[\"a\"]]").unwrap()), None);
    }
}
