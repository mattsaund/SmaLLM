//! The settings of a model, from its `config.json`.

use std::path::Path;

use super::read_json;
use crate::error::{Error, Result};
use crate::json::Json;

/// Settings in their order.
#[derive(Clone, Default)]
pub struct Config {
    members: Vec<(String, Json)>,
}

impl Config {
    /// Reads the settings of the model in `folder`.
    pub fn read(folder: &Path) -> Result<Config> {
        let json = read_json(&folder.join("config.json"))?;
        Config::from_json(&json).ok_or_else(|| Error::format("config.json has no settings"))
    }

    /// The members of an object. One that is there twice has the later value, as in
    /// Python.
    pub fn from_json(json: &Json) -> Option<Config> {
        let Json::Object(members) = json else {
            return None;
        };
        let mut config = Config::default();
        for (key, value) in members {
            config.set(key, value.clone());
        }
        Some(config)
    }

    /// The settings of the part that reads and writes text. A model that also sees or
    /// hears has them apart.
    fn of_text(&self) -> Option<Config> {
        self.get("text_config").and_then(Config::from_json)
    }

    /// The name of the class in Hugging Face's library that runs the model.
    pub fn class(&self) -> Option<&str> {
        let inner = self.get("text_config");
        let inner = inner.and_then(|inner| inner.get("architectures")?.as_array());
        let names = inner.or_else(|| self.get("architectures")?.as_array())?;
        names.first()?.as_str()
    }

    /// Moves the settings of the text model up to the others, with `defaults` for those
    /// that it leaves out.
    pub fn complete(&mut self, defaults: impl Iterator<Item = (&'static str, Json)>) {
        let inner = self.of_text();
        let text = inner.as_ref().unwrap_or(self);
        let missing: Vec<(&str, Json)> = defaults.filter(|(key, _)| !text.has(key)).collect();
        for (key, value) in inner.into_iter().flat_map(|inner| inner.members) {
            self.set(&key, value);
        }
        for (key, value) in missing {
            self.set(key, value);
        }
    }

    pub fn set(&mut self, key: &str, value: Json) {
        match self.members.iter_mut().find(|(name, _)| name == key) {
            Some((_, old)) => *old = value,
            None => self.members.push((key.to_string(), value)),
        }
    }

    pub fn remove(&mut self, key: &str) {
        self.members.retain(|(name, _)| name != key);
    }

    /// Whether the setting is there. It may be `null`.
    pub fn has(&self, key: &str) -> bool {
        self.members.iter().any(|(name, _)| name == key)
    }

    /// The setting `key`, unless it is missing or `null`.
    pub fn get(&self, key: &str) -> Option<&Json> {
        self.first(&[key])
    }

    /// The first of these settings that is there. Models have different names for the
    /// same thing. One that is `null` hides those after it.
    pub fn first(&self, keys: &[&str]) -> Option<&Json> {
        let member = |key: &&str| self.members.iter().find(|(name, _)| name == key);
        let (_, value) = keys.iter().find_map(member)?;
        (!matches!(value, Json::Null)).then_some(value)
    }

    /// A setting that is a number.
    pub fn number(&self, key: &str) -> Option<f64> {
        self.get(key)?.as_f64()
    }

    /// A setting that is a whole number.
    pub fn whole(&self, key: &str) -> Option<usize> {
        self.get(key)?.as_usize()
    }

    /// A whole number that the model has to have, under one of these names.
    pub fn needed(&self, keys: &[&str]) -> Result<usize> {
        let value = self.first(keys).and_then(Json::as_usize);
        value.ok_or_else(|| Error::format(format!("config.json does not say {}", keys[0])))
    }

    pub fn text(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }
}
