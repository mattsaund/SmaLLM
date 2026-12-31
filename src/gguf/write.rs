//! Writes the start of a GGUF file: the metadata and the table of its tensors.
//!
//! It is what ggml writes for the same contents, to the byte. The data of the
//! tensors follows it in the order of the table, each filled up with zeros to a
//! multiple of the alignment.

use std::borrow::Cow;

#[cfg(doc)]
use super::Array;
use super::{DEFAULT_ALIGNMENT, MAGIC, MAX_DIMS, Value, ValueType};

/// The version of the format that is written.
const VERSION: u32 = 3;

/// A tensor in the table.
struct Row {
    name: String,
    dims: Vec<usize>,
    type_id: u32,
    size: usize,
}

/// The start of a file. The values may be borrowed from another one, whose
/// vocabulary would be copied otherwise.
pub struct Header<'a> {
    entries: Vec<(Cow<'a, str>, Value<'a>)>,
    tensors: Vec<Row>,
    alignment: usize,
    /// How many dimensions the table has for each tensor at least.
    least_dims: usize,
}

impl<'a> Header<'a> {
    /// One without any contents.
    pub fn new() -> Header<'a> {
        Header {
            entries: Vec::new(),
            tensors: Vec::new(),
            alignment: DEFAULT_ALIGNMENT,
            // ggml writes all four for every tensor, also those of one.
            least_dims: MAX_DIMS,
        }
    }

    /// Tensors get as many dimensions as they have, as llama.cpp's converter writes
    /// them.
    pub fn with_plain_dims(mut self) -> Header<'a> {
        self.least_dims = 0;
        self
    }

    /// Adds an entry to the metadata. One that has the same key goes.
    pub fn set(&mut self, key: impl Into<Cow<'a, str>>, value: Value<'a>) {
        let key = key.into();
        self.remove(&key);
        if let ("general.alignment", Some(alignment)) = (&*key, value.as_u64()) {
            self.alignment = alignment as usize;
        }
        self.entries.push((key, value));
    }

    /// Takes the entry `key` out of the metadata, if there is one.
    pub fn remove(&mut self, key: &str) {
        self.entries.retain(|(name, _)| name != key);
    }

    /// Adds a tensor of `size` bytes to the table.
    pub fn add(&mut self, name: &str, dims: &[usize], type_id: u32, size: usize) {
        self.tensors.push(Row {
            name: name.to_string(),
            dims: dims.to_vec(),
            type_id,
            size,
        });
    }

    /// How many zeros follow the data of a tensor of `size` bytes.
    pub fn zeros_after(&self, size: usize) -> usize {
        size.next_multiple_of(self.alignment) - size
    }

    /// Everything before the data of the first tensor.
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(MAGIC.to_le_bytes());
        out.extend(VERSION.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.entries.len() as u64).to_le_bytes());
        for (key, value) in &self.entries {
            put_text(&mut out, key.as_bytes());
            put_value(&mut out, value);
        }
        let mut offset = 0;
        for tensor in &self.tensors {
            put_text(&mut out, tensor.name.as_bytes());
            let count = tensor.dims.len().max(self.least_dims);
            out.extend((count as u32).to_le_bytes());
            for dim in tensor.dims.iter().chain(&[1; MAX_DIMS]).take(count) {
                out.extend((*dim as u64).to_le_bytes());
            }
            out.extend(tensor.type_id.to_le_bytes());
            out.extend((offset as u64).to_le_bytes());
            offset += tensor.size + self.zeros_after(tensor.size);
        }
        out.resize(out.len().next_multiple_of(self.alignment), 0);
        out
    }

    /// The size of the whole file.
    pub fn file_size(&self) -> u64 {
        let data = |tensor: &Row| (tensor.size + self.zeros_after(tensor.size)) as u64;
        self.bytes().len() as u64 + self.tensors.iter().map(data).sum::<u64>()
    }
}

/// Strings as they lie in a file, for an array of them ([`Array::of_bytes`]).
pub fn strings(list: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    list.iter()
        .for_each(|text| put_text(&mut out, text.as_bytes()));
    out
}

/// A length and as many bytes.
fn put_text(out: &mut Vec<u8>, text: &[u8]) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend_from_slice(text);
}

/// The type of a value and the value.
fn put_value(out: &mut Vec<u8>, value: &Value<'_>) {
    let ty = match value {
        Value::U8(_) => ValueType::U8,
        Value::I8(_) => ValueType::I8,
        Value::U16(_) => ValueType::U16,
        Value::I16(_) => ValueType::I16,
        Value::U32(_) => ValueType::U32,
        Value::I32(_) => ValueType::I32,
        Value::U64(_) => ValueType::U64,
        Value::I64(_) => ValueType::I64,
        Value::F32(_) => ValueType::F32,
        Value::F64(_) => ValueType::F64,
        Value::Bool(_) => ValueType::Bool,
        Value::Str(_) => ValueType::String,
        Value::Array(_) => ValueType::Array,
    };
    out.extend(ty.id().to_le_bytes());
    match value {
        Value::U8(value) => out.extend(value.to_le_bytes()),
        Value::I8(value) => out.extend(value.to_le_bytes()),
        Value::U16(value) => out.extend(value.to_le_bytes()),
        Value::I16(value) => out.extend(value.to_le_bytes()),
        Value::U32(value) => out.extend(value.to_le_bytes()),
        Value::I32(value) => out.extend(value.to_le_bytes()),
        Value::U64(value) => out.extend(value.to_le_bytes()),
        Value::I64(value) => out.extend(value.to_le_bytes()),
        Value::F32(value) => out.extend(value.to_le_bytes()),
        Value::F64(value) => out.extend(value.to_le_bytes()),
        Value::Bool(value) => out.push(u8::from(*value)),
        Value::Str(text) => put_text(out, text),
        Value::Array(array) => {
            out.extend(array.elem_type().id().to_le_bytes());
            out.extend((array.len() as u64).to_le_bytes());
            out.extend_from_slice(array.raw());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;

    #[test]
    fn what_is_written_is_read_again() {
        let mut builder = Builder::new();
        builder
            .u32("a.count", 7)
            .f32("a.scale", 0.5)
            .bool("a.flag", true)
            .string("general.name", "one")
            .strings("a.words", &[b"x", b"", b"\xffyz"])
            .f32s("a.numbers", &[1.0, -2.0]);
        let source = Gguf::from_bytes(builder.build()).unwrap();

        let mut header = Header::new();
        for (key, value) in source.entries() {
            header.set(key, value);
        }
        header.set("general.name", Value::Str(b"another"));
        header.set("a.more", Value::I64(-3));
        header.remove("a.flag");
        header.add("m.weight", &[3, 2], 0, 24);
        header.add("v.weight", &[2], 1, 4);
        let mut bytes = header.bytes();
        assert_eq!(bytes.len() % 32, 0);
        bytes.extend((0..6).flat_map(|value| (value as f32).to_le_bytes()));
        bytes.extend([0; 8]);
        bytes.extend([1, 2, 3, 4]);
        bytes.extend([0; 28]);
        assert_eq!(header.file_size(), bytes.len() as u64);

        let file = Gguf::from_bytes(bytes).unwrap();
        let keys: Vec<&str> = file.entries().map(|(key, _)| key).collect();
        // What was set again is at the end.
        assert_eq!(
            keys,
            [
                "a.count",
                "a.scale",
                "a.words",
                "a.numbers",
                "general.name",
                "a.more"
            ]
        );
        assert_eq!(file.get_u64("a.count"), Some(7));
        assert_eq!(file.get_f32("a.scale"), Some(0.5));
        assert_eq!(file.get_str("general.name"), Some("another"));
        assert!(matches!(file.get("a.more"), Some(Value::I64(-3))));
        let words = file.get_array("a.words").unwrap();
        let words: Vec<&[u8]> = words.strings().collect();
        assert_eq!(words, [&b"x"[..], b"", b"\xffyz"]);
        assert_eq!(file.get_array("a.numbers").unwrap().number(1), Some(-2.0));

        let matrix = file.tensor("m.weight").unwrap();
        assert_eq!((&matrix.dims[..], matrix.size), (&[3, 2][..], 24));
        let vector = file.tensor("v.weight").unwrap();
        assert_eq!((&vector.dims[..], vector.size), (&[2][..], 4));
        let data = file.mapping().as_slice();
        assert_eq!(data[vector.offset..][..4], [1, 2, 3, 4]);
    }

    #[test]
    fn the_alignment_of_the_source_stays() {
        let mut header = Header::new();
        header.set("general.alignment", Value::U32(64));
        header.add("a.weight", &[1], 0, 4);
        assert_eq!(header.bytes().len() % 64, 0);
        assert_eq!(header.zeros_after(4), 60);
        assert_eq!(header.zeros_after(128), 0);
    }
}
