//! The settings of a model, from its `config.json`.

use std::path::Path;

use super::read_json;
use crate::error::{Error, Result};
use crate::json::Json;

/// No model has more layers, heads or experts than this, and none has a head that is wider.
/// What has something for each of them is made before the weights tell how many there are, and
/// a wrong number must not fill the memory. Two of them multiplied fit into 32 bits.
const MANY: usize = u16::MAX as usize;

/// The number of `what` that the settings of a model say, unless no model has so many.
pub fn few(count: usize, what: &str) -> Result<usize> {
    match count <= MANY {
        true => Ok(count),
        false => Err(Error::format(format!(
            "its settings say that the model has {count} {what}"
        ))),
    }
}

/// A whole number, if a GGUF file has room for it. Such a file has 32 bits for each.
fn whole(value: &Json) -> Option<usize> {
    value.as_usize().filter(has_room)
}

/// Whether a GGUF file has room for a size.
fn has_room(size: &usize) -> bool {
    u32::try_from(*size).is_ok()
}

/// `a` times `b`, two sizes that come from the settings of a model. Those may be anything,
/// and some systems have no room for more than 32 bits either.
pub fn times(a: usize, b: usize) -> Result<usize> {
    let product = a.checked_mul(b).filter(has_room);
    product.ok_or_else(|| too_large(&format!("{a} times {b}")))
}

/// The sum of two such sizes.
pub fn plus(a: usize, b: usize) -> Result<usize> {
    let sum = a.checked_add(b).filter(has_room);
    sum.ok_or_else(|| too_large(&format!("{a} and {b}")))
}

/// The smallest multiple of `multiple` that is not below `size`.
pub fn filled(size: usize, multiple: usize) -> Result<usize> {
    let multiple = multiple.max(1);
    times(size.div_ceil(multiple), multiple)
}

fn too_large(sizes: &str) -> Error {
    Error::format(format!("config.json has sizes that are too large: {sizes}"))
}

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
        whole(self.get(key)?)
    }

    /// A whole number that the model has to have, under one of these names.
    pub fn needed(&self, keys: &[&str]) -> Result<usize> {
        let value = self.first(keys);
        value.and_then(whole).ok_or_else(|| {
            Error::format(match value {
                Some(Json::Whole(number)) => format!("config.json has {number} for {}", keys[0]),
                _ => format!("config.json does not say {}", keys[0]),
            })
        })
    }

    pub fn text(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_that_no_file_has_room_for_are_refused() {
        let most = u32::MAX as usize;
        assert_eq!(times(3, 5).unwrap(), 15);
        assert_eq!(times(MANY, MANY).unwrap(), 4_294_836_225_u32 as usize);
        assert_eq!(times(1, most).unwrap(), most);
        for (a, b) in [(2, most), (most, most), (usize::MAX, 2)] {
            let error = times(a, b).unwrap_err().to_string();
            assert!(error.contains(&format!("{a} times {b}")), "{error}");
        }
        assert_eq!(plus(3, 5).unwrap(), 8);
        assert!(plus(1, most).is_err() && plus(usize::MAX, 1).is_err());
        assert_eq!(
            [filled(0, 8), filled(17, 8), filled(17, 0)].map(Result::unwrap),
            [0, 24, 17]
        );
        assert!(filled(most, 2).is_err());
    }
}
