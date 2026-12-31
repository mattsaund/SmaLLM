//! The weights of a model as Hugging Face has them: safetensors files.
//!
//! Such a file begins with the length of a table in JSON. The table says for each
//! tensor what its numbers are, its shape, and which of the bytes behind the table
//! are its own. A large model comes in several files, and a list says what is where.

use std::collections::BTreeSet;
use std::ops::Range;
use std::path::{Path, PathBuf};

use super::{inside, read_json};
use crate::error::{Error, Result};
use crate::gguf::Mapping;
use crate::json::Json;
use crate::tensor::{TensorType, quant::dequantize_row};

/// The list of what is where, in a model of several files.
const INDEX: &str = "model.safetensors.index.json";

/// What the numbers of a tensor are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Number {
    /// 32 or 16 bits, as a GGUF file has them too.
    Weight(TensorType),
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
}

impl Number {
    fn from_name(name: &str) -> Option<Number> {
        Some(match name {
            "F32" => Number::Weight(TensorType::F32),
            "F16" => Number::Weight(TensorType::F16),
            "BF16" => Number::Weight(TensorType::BF16),
            "F64" => Number::F64,
            "I64" => Number::I64,
            "I32" => Number::I32,
            "I16" => Number::I16,
            "I8" => Number::I8,
            "U8" | "BOOL" => Number::U8,
            _ => return None,
        })
    }

    /// The bytes of one.
    fn size(self) -> usize {
        match self {
            Number::Weight(ty) => ty.row_bytes(1).unwrap_or(4),
            Number::F64 | Number::I64 => 8,
            Number::I32 => 4,
            Number::I16 => 2,
            Number::I8 | Number::U8 => 1,
        }
    }

    /// Reads as many as `out` has room for.
    fn read(self, bytes: &[u8], out: &mut [f32]) {
        /// Reads numbers of `N` bytes.
        fn each<const N: usize>(bytes: &[u8], out: &mut [f32], read: impl Fn([u8; N]) -> f32) {
            for (bytes, out) in bytes.chunks_exact(N).zip(out) {
                *out = read(bytes.try_into().expect("as many bytes as asked for"));
            }
        }
        match self {
            Number::Weight(ty) => dequantize_row(ty, bytes, out),
            Number::F64 => each(bytes, out, |bytes| f64::from_le_bytes(bytes) as f32),
            Number::I64 => each(bytes, out, |bytes| i64::from_le_bytes(bytes) as f32),
            Number::I32 => each(bytes, out, |bytes| i32::from_le_bytes(bytes) as f32),
            Number::I16 => each(bytes, out, |bytes| i16::from_le_bytes(bytes).into()),
            Number::I8 => each(bytes, out, |bytes| i8::from_le_bytes(bytes).into()),
            Number::U8 => each(bytes, out, |bytes| u8::from_le_bytes(bytes).into()),
        }
    }
}

/// One tensor.
pub struct Weight {
    pub name: String,
    pub number: Number,
    /// Its shape. The last dimension is that of the values next to each other.
    pub shape: Vec<usize>,
    /// Where it lies in the files, as if they were one.
    place: Range<usize>,
}

/// All tensors of a model, in the order of the files and then of their names.
pub struct Weights {
    map: Mapping,
    pub list: Vec<Weight>,
}

impl Weights {
    /// Opens all the files of the model in `folder`.
    pub fn open(folder: &Path) -> Result<Weights> {
        let listed = listed(folder)?;
        let parts: BTreeSet<PathBuf> = match &listed {
            Some(listed) => {
                let parts = listed.iter().map(|(_, part)| inside(folder, part));
                parts.collect::<Result<_>>()?
            }
            None => unlisted(folder)?,
        };
        if parts.is_empty() {
            return Err(Error::invalid(format!(
                "{} has no model.safetensors. Weights in other files, such as \
                 pytorch_model.bin, cannot be read",
                folder.display()
            )));
        }
        let parts: Vec<PathBuf> = parts.into_iter().collect();
        if let Some(missing) = parts.iter().find(|part| !part.is_file()) {
            return Err(Error::invalid(format!(
                "{} is missing, which {INDEX} names",
                missing.display()
            )));
        }
        let mut weights = Weights::of_files(&parts)?;
        // The files stay in their order, and the tensors of each get that of their names.
        let of_file = |weight: &Weight| {
            let files = weights.map.files().iter();
            files
                .take_while(|file| file.end <= weight.place.start)
                .count()
        };
        weights
            .list
            .sort_by_cached_key(|weight| (of_file(weight), weight.name.clone()));
        if let Some(listed) = listed {
            weights.check(&listed)?;
        }
        Ok(weights)
    }

    /// Opens the file of an adapter. Its tensors keep the order that they have there.
    pub fn of_adapter(path: &Path) -> Result<Weights> {
        let mut weights = Weights::of_files(&[path.to_path_buf()])?;
        weights.list.sort_by_key(|weight| weight.place.start);
        Ok(weights)
    }

    /// Tensors that are in no file, and of which only this is known.
    pub fn of_shapes(list: Vec<(String, Number, Vec<usize>)>) -> Weights {
        let weight = |(name, number, shape)| Weight {
            name,
            number,
            shape,
            place: 0..0,
        };
        Weights {
            map: Mapping::from_vec(Vec::new()),
            list: list.into_iter().map(weight).collect(),
        }
    }

    fn of_files(files: &[PathBuf]) -> Result<Weights> {
        let map = Mapping::open_all(files)?;
        let mut list = Vec::new();
        for (path, part) in files.iter().zip(map.files()) {
            let table = table(&map.as_slice()[part.clone()], part.start);
            let mut table =
                table.map_err(|error| Error::format(format!("{}: {error}", path.display())))?;
            list.append(&mut table);
        }
        Ok(Weights { map, list })
    }

    /// Whether the files have what the list says, and nothing else.
    fn check(&self, listed: &[(String, String)]) -> Result<()> {
        let in_list: BTreeSet<&str> = listed.iter().map(|(name, _)| &name[..]).collect();
        let in_files: BTreeSet<&str> = self.list.iter().map(|weight| &weight.name[..]).collect();
        let missing = in_list.difference(&in_files).next();
        if let Some(name) = missing {
            return Err(Error::format(format!(
                "tensor {name} is in none of the files. One of them may be incomplete"
            )));
        }
        match in_files.difference(&in_list).next() {
            Some(name) => Err(Error::format(format!(
                "tensor {name} is not in {INDEX}, so the files do not belong together"
            ))),
            None => Ok(()),
        }
    }

    /// Reads the values from `first` on of the tensor with the number `index`, as
    /// many as `out` has room for. Each is `step` further than the one before it.
    pub fn read(&self, index: usize, first: usize, step: usize, out: &mut [f32]) {
        let weight = &self.list[index];
        let size = weight.number.size();
        let bytes = self.bytes(index);
        if step == 1 {
            let bytes = &bytes[first * size..][..out.len() * size];
            return weight.number.read(bytes, out);
        }
        for (at, value) in out.iter_mut().enumerate() {
            let bytes = &bytes[(first + at * step) * size..][..size];
            weight.number.read(bytes, std::slice::from_mut(value));
        }
    }

    /// The bytes of the tensor with the number `index`, as they are.
    pub fn bytes(&self, index: usize) -> &[u8] {
        &self.map.as_slice()[self.list[index].place.clone()]
    }

    /// Whether all values of a tensor are zero.
    pub fn is_zero(&self, index: usize) -> bool {
        let weight = &self.list[index];
        let bytes = self.bytes(index);
        let mut value = [0.0];
        bytes.chunks_exact(weight.number.size()).all(|bytes| {
            weight.number.read(bytes, &mut value);
            value == [0.0]
        })
    }

    /// Whether two tensors have the same shape and the same numbers.
    pub fn are_equal(&self, one: usize, other: usize) -> bool {
        let is_like = |a: &Weight, b: &Weight| a.shape == b.shape && a.number == b.number;
        is_like(&self.list[one], &self.list[other]) && self.bytes(one) == self.bytes(other)
    }

    /// The first tensor with this name.
    pub fn find(&self, name: &str) -> Option<usize> {
        self.list.iter().position(|weight| weight.name == name)
    }
}

/// Which tensor is in which file, for a model in several of them.
fn listed(folder: &Path) -> Result<Option<Vec<(String, String)>>> {
    let path = folder.join(INDEX);
    if !path.is_file() {
        return Ok(None);
    }
    let index = read_json(&path)?;
    let Some(Json::Object(members)) = index.get("weight_map") else {
        return Err(Error::format(format!("{INDEX} does not say what is where")));
    };
    let entry = |(name, part): &(String, Json)| Some((name.clone(), part.as_str()?.to_string()));
    Ok(Some(members.iter().filter_map(entry).collect()))
}

/// The files of a model without a list.
fn unlisted(folder: &Path) -> Result<BTreeSet<PathBuf>> {
    let mut parts = BTreeSet::new();
    for entry in std::fs::read_dir(folder)? {
        let path = entry?.path();
        let name = path.file_name().and_then(|name| name.to_str());
        if name.is_some_and(|name| name.starts_with("model") && name.ends_with(".safetensors")) {
            parts.insert(path);
        }
    }
    Ok(parts)
}

/// Reads the table at the start of a file, which begins at `start` of the mapping.
fn table(file: &[u8], start: usize) -> Result<Vec<Weight>> {
    let length = file.first_chunk().map(|bytes| u64::from_le_bytes(*bytes));
    let text = length
        .and_then(|length| usize::try_from(length).ok())
        .and_then(|length| file[8..].get(..length))
        .ok_or_else(|| Error::format("the file is cut off, or no safetensors file"))?;
    let data = start + 8 + text.len();
    let text = std::str::from_utf8(text).map_err(|_| Error::format("its table is no text"))?;
    let Json::Object(members) = Json::parse(text).map_err(Error::format)? else {
        return Err(Error::format("its table is no table"));
    };
    let tensors = members.iter().filter(|(name, _)| name != "__metadata__");
    let read = |(name, entry): &(String, Json)| -> Result<Weight> {
        let numbers = |key: &str| -> Option<Vec<usize>> {
            entry
                .get(key)?
                .as_array()?
                .iter()
                .map(Json::as_usize)
                .collect()
        };
        let kind = entry.get("dtype").and_then(Json::as_str).unwrap_or("");
        let number = Number::from_name(kind).ok_or_else(|| {
            Error::unsupported(format!("tensor {name} has numbers of the type {kind:?}"))
        })?;
        let wrong = || Error::format(format!("tensor {name} has no place in the file"));
        let shape = numbers("shape").ok_or_else(wrong)?;
        let place = numbers("data_offsets").ok_or_else(wrong)?;
        let &[from, to] = &place[..] else {
            return Err(wrong());
        };
        let size = shape
            .iter()
            .try_fold(number.size(), |size, dim| size.checked_mul(*dim));
        // One without any values could have any number of rows.
        let is_long = shape.iter().any(|dim| *dim > file.len());
        if from > to || to > start + file.len() - data || size != Some(to - from) || is_long {
            return Err(wrong());
        }
        Ok(Weight {
            name: name.clone(),
            number,
            shape,
            place: data + from..data + to,
        })
    };
    tensors.map(read).collect()
}
