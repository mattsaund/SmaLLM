//! What a model says of itself: the metadata of the new file.

use crate::gguf::{Array, Header, Value, ValueType, strings};

/// A value of the metadata.
#[derive(Clone, Debug, PartialEq)]
pub enum Fact {
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Text(String),
    /// Values of one type as they lie in a file, and how many.
    List(ValueType, usize, Vec<u8>),
}

impl Fact {
    /// Strings and lists without anything in them say nothing.
    fn is_empty(&self) -> bool {
        match self {
            Fact::Text(text) => text.is_empty(),
            Fact::List(_, len, _) => *len == 0,
            _ => false,
        }
    }
}

impl From<u32> for Fact {
    fn from(value: u32) -> Fact {
        Fact::U32(value)
    }
}

impl From<i32> for Fact {
    fn from(value: i32) -> Fact {
        Fact::I32(value)
    }
}

impl From<f32> for Fact {
    fn from(value: f32) -> Fact {
        Fact::F32(value)
    }
}

impl From<bool> for Fact {
    fn from(value: bool) -> Fact {
        Fact::Bool(value)
    }
}

impl From<&str> for Fact {
    fn from(text: &str) -> Fact {
        Fact::Text(text.to_string())
    }
}

impl From<String> for Fact {
    fn from(text: String) -> Fact {
        Fact::Text(text)
    }
}

impl From<&[String]> for Fact {
    fn from(list: &[String]) -> Fact {
        Fact::List(ValueType::String, list.len(), strings(list))
    }
}

impl From<&[u32]> for Fact {
    fn from(list: &[u32]) -> Fact {
        let bytes = list.iter().flat_map(|value| value.to_le_bytes());
        Fact::List(ValueType::U32, list.len(), bytes.collect())
    }
}

impl From<&[i32]> for Fact {
    fn from(list: &[i32]) -> Fact {
        let bytes = list.iter().flat_map(|value| value.to_le_bytes());
        Fact::List(ValueType::I32, list.len(), bytes.collect())
    }
}

impl From<&[f32]> for Fact {
    fn from(list: &[f32]) -> Fact {
        let bytes = list.iter().flat_map(|value| value.to_le_bytes());
        Fact::List(ValueType::F32, list.len(), bytes.collect())
    }
}

impl From<&[bool]> for Fact {
    fn from(list: &[bool]) -> Fact {
        let bytes = list.iter().map(|value| u8::from(*value));
        Fact::List(ValueType::Bool, list.len(), bytes.collect())
    }
}

/// All of the metadata, in the order in which it was first said.
#[derive(Default)]
pub struct Facts {
    entries: Vec<(String, Fact)>,
}

impl Facts {
    /// Says `fact` under `key`. A key that is there already keeps its place and gets
    /// the new value.
    pub fn set(&mut self, key: impl Into<String>, fact: impl Into<Fact>) {
        let (key, fact) = (key.into(), fact.into());
        if fact.is_empty() {
            return;
        }
        match self.entries.iter_mut().find(|(name, _)| *name == key) {
            Some((_, old)) => *old = fact,
            None => self.entries.push((key, fact)),
        }
    }

    /// What is said under `key`.
    pub fn get(&self, key: &str) -> Option<&Fact> {
        let entry = self.entries.iter().find(|(name, _)| name == key);
        entry.map(|(_, fact)| fact)
    }

    /// The same as the start of a file, still without tensors.
    pub fn header(&self) -> Header<'_> {
        let mut header = Header::new().with_plain_dims();
        for (key, fact) in &self.entries {
            header.set(
                &key[..],
                match fact {
                    Fact::U32(value) => Value::U32(*value),
                    Fact::I32(value) => Value::I32(*value),
                    Fact::F32(value) => Value::F32(*value),
                    Fact::Bool(value) => Value::Bool(*value),
                    Fact::Text(text) => Value::Str(text.as_bytes()),
                    Fact::List(ty, len, data) => Value::Array(Array::of_bytes(*ty, *len, data)),
                },
            );
        }
        header
    }
}
