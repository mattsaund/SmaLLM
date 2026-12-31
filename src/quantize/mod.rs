//! Writes models with smaller weights, as llama.cpp's `llama-quantize` does.
//!
//! A model comes with 16 bits for each weight. With 4 to 6 it needs a third of the
//! memory, and is as much faster, since a processor waits for memory most of the
//! time. The files are those that llama.cpp writes, to the byte.
//!
//! | File | What |
//! |---|---|
//! | `plan.rs` | Which type each tensor gets. |
//! | `importance.rs` | Reads how much each column of a matrix matters. |
//! | `measure.rs` | Finds that out, and writes it. |
//! | `rows.rs` | Packs the rows of a tensor on all cores, and writes them. |
//! | `search.rs` | The searches for the scale of a group of weights. |
//! | `blocks.rs` | Encoders of the formats without a grid. |
//! | `grids.rs` | Encoders of IQ1, IQ2 and IQ3, whose weights lie on a grid. |

mod blocks;
mod grids;
mod importance;
mod measure;
mod plan;
mod rows;
mod search;
#[cfg(test)]
mod tests;

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::files;
use crate::gguf::{self, Gguf, Header, TensorInfo, Value};
use crate::grammar::Grammar;
use crate::json::Json;
use crate::pulse;
use crate::tensor::{TensorType, type_name};
use crate::threads::ThreadPool;
use rows::{AT_ONCE, encoder};

pub use importance::Importance;
pub use measure::{Measure, Score, Unused};
pub use plan::Mix;
pub(crate) use rows::{ReadRows, Rows};

/// The version of the formats, which `general.quantization_version` says.
pub(crate) const FORMATS_VERSION: u32 = 2;

/// How a model is to be written.
pub struct Options {
    pub mix: Mix,
    /// Every tensor stays as it is.
    pub copy: bool,
    /// A model that has several files gets as many again. Otherwise they become one.
    pub keep_parts: bool,
    /// Every matrix gets the type that most weights get in the mix.
    pub pure: bool,
    /// Whether weights that have few bits already are packed again.
    pub again: bool,
    /// The matrix that scores the tokens at the end stays as it is.
    pub keep_output: bool,
    /// The type of that matrix.
    pub output: Option<TensorType>,
    /// The type of the table of tokens.
    pub tokens: Option<TensorType>,
    /// Types for the tensors with a name in which a pattern is. The first one
    /// that fits counts.
    pub named: Vec<(NamePattern, TensorType)>,
    pub importance: Option<Importance>,
    /// Layers that are left out, by their numbers.
    pub without: Vec<usize>,
    /// What the metadata is to say.
    pub metadata: Vec<(String, Setting)>,
}

impl Options {
    /// The usual way to `mix`.
    pub fn new(mix: Mix) -> Options {
        Options {
            mix,
            copy: false,
            keep_parts: false,
            pure: false,
            again: false,
            keep_output: false,
            output: None,
            tokens: None,
            named: Vec::new(),
            importance: None,
            without: Vec::new(),
            metadata: Vec::new(),
        }
    }

    /// The type that was asked for by a name in which `name` has a part.
    fn type_for(&self, name: &str) -> Option<TensorType> {
        let mut named = self.named.iter();
        let fits = named.find(|(pattern, _)| pattern.is_in(name));
        fits.map(|(_, ty)| *ty)
    }
}

/// A pattern for names of tensors: a regular expression, of which a name has to have
/// a match somewhere.
pub struct NamePattern(Grammar);

impl NamePattern {
    /// Compiles `source`. Names have no capitals, so it needs none either.
    pub fn new(source: &str) -> Result<NamePattern> {
        // Those of JSON schemas are the same, and match a text between quotes.
        let schema = Json::object([
            ("type", Json::string("string")),
            ("pattern", Json::string(source.to_lowercase())),
        ]);
        match Grammar::from_schema(&schema) {
            Ok(grammar) => Ok(NamePattern(grammar)),
            // It is the pattern that is wrong, and nobody asked for a schema.
            Err(error) => Err(Error::invalid(
                error.to_string().trim_start_matches("JSON schema: "),
            )),
        }
    }

    fn is_in(&self, name: &str) -> bool {
        let text = format!("\"{name}\"");
        let after = |state, byte| self.0.advance(&state, byte);
        text.bytes().fold(self.0.start(), after).complete()
    }
}

/// A value for the metadata.
#[derive(Clone, Debug, PartialEq)]
pub enum Setting {
    Int(u32),
    Float(f32),
    Bool(bool),
    Text(String),
}

impl Setting {
    fn value(&self) -> Value<'_> {
        match self {
            Setting::Int(value) => Value::U32(*value),
            Setting::Float(value) => Value::F32(*value),
            Setting::Bool(value) => Value::Bool(*value),
            Setting::Text(value) => Value::Str(value.as_bytes()),
        }
    }
}

/// What becomes of a tensor.
#[derive(Clone, Debug)]
pub struct Change {
    /// What it is called in the new file.
    pub name: String,
    pub dims: Vec<usize>,
    /// The number of its type in the old file, and in the new one.
    pub from: u32,
    pub to: u32,
    /// Its size in the old file, and in the new one.
    pub old_size: usize,
    pub new_size: usize,
    /// How far the new weights are from the old ones: the root of the mean square,
    /// against that of the weights. Zero until they are written, and where nothing
    /// changes.
    pub error: f32,
    /// Which tensor of the old file it is.
    source: usize,
    /// Which of the new files it is in.
    part: usize,
}

impl Change {
    /// The type that its weights get, if they get another one.
    fn target(&self) -> Option<TensorType> {
        TensorType::from_id(self.to).filter(|_| self.from != self.to)
    }
}

/// A model that is to be written.
pub struct Plan<'a> {
    file: &'a Gguf,
    /// The weights of its tensors, which may be elsewhere.
    weights: &'a dyn ReadRows,
    options: &'a Options,
    /// What each new file begins with. It is one, unless the parts of the old one are kept.
    headers: Vec<Header<'a>>,
    changes: Vec<Change>,
    /// The first tensor that would come out as nonsense, since nothing says which
    /// of its weights matter.
    lacks_importance: Option<usize>,
}

impl<'a> Plan<'a> {
    /// Decides what becomes of each tensor of `file`. Nothing is written yet.
    pub fn new(file: &'a Gguf, options: &'a Options) -> Result<Plan<'a>> {
        Plan::with(file, file, options)
    }

    /// The same for a `file` that only says what a model is like. Its weights come from
    /// `weights`.
    pub(crate) fn with(
        file: &'a Gguf,
        weights: &'a dyn ReadRows,
        options: &'a Options,
    ) -> Result<Plan<'a>> {
        let mut plan = Plan {
            file,
            weights,
            options,
            headers: vec![Header::new()],
            changes: Vec::new(),
            lacks_importance: None,
        };
        plan.set_metadata()?;
        plan.choose_types()?;
        let parts = plan.changes.iter().map(|change| change.part + 1);
        let parts = parts.max().unwrap_or(1);
        plan.headers.resize_with(parts, Header::new);
        for change in &plan.changes {
            plan.headers[change.part].add(&change.name, &change.dims, change.to, change.new_size);
        }
        // Only the first one has the metadata. The others just number themselves.
        for (number, header) in plan.headers.iter_mut().enumerate().filter(|_| parts > 1) {
            header.set("split.no", Value::U16(number as u16));
            header.set("split.count", Value::U16(parts as u16));
            let tensors = plan.changes.len() as i32;
            header.set("split.tensors.count", Value::I32(tensors));
        }
        Ok(plan)
    }

    /// What the new file says of itself: what the old one says, and what is new.
    fn set_metadata(&mut self) -> Result<()> {
        let (file, options, header) = (self.file, self.options, &mut self.headers[0]);
        for (key, value) in file.entries() {
            header.set(key, value);
        }
        let mix = match options.copy {
            // llama.cpp says what it guesses. The file knows it better.
            true => file.get_u64("general.file_type").map(|mix| mix as u32),
            false => Some(options.mix.id()),
        };
        header.set("general.quantization_version", Value::U32(FORMATS_VERSION));
        if let Some(mix) = mix {
            header.set("general.file_type", Value::U32(mix));
        }
        for key in ["split.no", "split.count", "split.tensors.count"] {
            header.remove(key);
        }
        for (key, setting) in &options.metadata {
            header.set(&key[..], setting.value());
        }
        if let Some(importance) = &options.importance {
            header.set(
                "quantize.imatrix.file",
                Value::Str(importance.file.as_bytes()),
            );
            if let Some(dataset) = &importance.dataset {
                header.set("quantize.imatrix.dataset", Value::Str(dataset.as_bytes()));
            }
            let count = Value::U32(importance.len() as u32);
            header.set("quantize.imatrix.entries_count", count);
            if importance.chunks > 0 {
                header.set(
                    "quantize.imatrix.chunks_count",
                    Value::U32(importance.chunks),
                );
            }
        }
        if !options.without.is_empty() {
            let architecture = file.get_str("general.architecture").unwrap_or("");
            let key = format!("{architecture}.block_count");
            let blocks = file.get_usize(&key).unwrap_or(0);
            if let Some(layer) = options.without.iter().find(|layer| **layer >= blocks) {
                return Err(Error::invalid(format!(
                    "the model has {blocks} layers, so there is no layer {layer} to leave out"
                )));
            }
            // What has a value for each layer would be wrong for those that move.
            let of_layers = |(name, value): &(&str, Value<'_>)| {
                let array = value.as_array();
                name.starts_with(architecture) && array.is_some_and(|array| array.len() == blocks)
            };
            if let Some((name, _)) = file.entries().find(of_layers) {
                return Err(Error::unsupported(format!(
                    "leaving out layers of a model that has a value for each of them ({name})"
                )));
            }
            let left = (0..blocks).filter(|layer| !options.without.contains(layer));
            header.set(key, Value::U32(left.count() as u32));
        }
        Ok(())
    }

    /// Decides on the types, in the order that the tensors will have.
    fn choose_types(&mut self) -> Result<()> {
        let options = self.options;
        let (tensors, files) = (self.file.tensors(), self.file.mapping().files());
        let mut order: Vec<usize> = (0..tensors.len()).collect();
        match options.keep_parts {
            true => order.sort_by_key(|&index| tensors[index].offset),
            false => {
                order.sort_by_key(|&index| (layer_of(&tensors[index].name), &tensors[index].name));
            }
        }
        let rename = |index: &usize| Some((*index, self.name_without(&tensors[*index].name)?));
        let order: Vec<(usize, String)> = order.iter().filter_map(rename).collect();
        let names = order.iter().map(|(_, name)| &name[..]);
        let mut chooser = plan::Chooser::new(self.file, options, names);
        for (source, name) in order {
            let tensor = &tensors[source];
            let old_size = size_of(tensor)?;
            let to = chooser
                .choose(tensor, &name)
                .filter(|ty| tensor.ty != Some(*ty));
            let new_size = match to {
                Some(ty) => {
                    let row = ty.row_bytes(tensor.cols()).ok_or_else(|| {
                        Error::invalid(format!(
                            "tensor {name} has rows of {} weights, which are no whole blocks of {}",
                            tensor.cols(),
                            ty.name()
                        ))
                    })?;
                    row * tensor.rows()
                }
                None => old_size,
            };
            if let Some(ty) = to {
                self.check(tensor, &name, ty)?;
            }
            self.changes.push(Change {
                name,
                dims: tensor.dims.clone(),
                from: tensor.type_id,
                to: to.map_or(tensor.type_id, TensorType::id),
                old_size,
                new_size,
                error: 0.0,
                source,
                part: match options.keep_parts {
                    true => files.partition_point(|file| file.end <= tensor.offset),
                    false => 0,
                },
            });
        }
        Ok(())
    }

    /// Whether `tensor` can get the type `ty`.
    fn check(&mut self, tensor: &TensorInfo, name: &str, ty: TensorType) -> Result<()> {
        let Some(old) = tensor.ty else {
            return Err(Error::unsupported(format!(
                "tensor {name} has the type {}, which cannot be read",
                tensor.type_name()
            )));
        };
        if encoder(ty).is_none() {
            return Err(Error::unsupported(format!("writing {}", ty.name())));
        }
        if old.block_len() > 1 && !self.options.again {
            let better = match old {
                // gpt-oss was published like this, so there is nothing better to begin with.
                TensorType::Mxfp4 => "MXFP4_MOE keeps them as they are",
                _ => {
                    "That costs more than rounding them once, so begin with the model in 16 or \
                     32 bits"
                }
            };
            return Err(Error::invalid(format!(
                "tensor {name} is {} already, and its weights would be rounded a second time. \
                 {better}. --allow-requantize does it all the same",
                old.name()
            )));
        }
        if self.importance_of(tensor)?.is_none()
            && plan::needs_importance(name, ty, self.options.mix)
        {
            self.lacks_importance.get_or_insert(self.changes.len());
        }
        Ok(())
    }

    /// What `tensor` is called in a model without some of its layers. `None` for
    /// one of these.
    fn name_without(&self, name: &str) -> Option<String> {
        let without = &self.options.without;
        let at = name.find("blk.").map(|at| at + 4);
        let number = at.and_then(|at| {
            let (number, _) = name[at..].split_once('.')?;
            Some((at..at + number.len(), number.parse::<usize>().ok()?))
        });
        match number {
            Some((_, layer)) if without.contains(&layer) => None,
            Some((place, layer)) => {
                let before = without.iter().filter(|left_out| **left_out < layer);
                let mut name = name.to_string();
                name.replace_range(place, &(layer - before.count()).to_string());
                Some(name)
            }
            None => Some(name.to_string()),
        }
    }

    /// The importance of the columns of `tensor`, for each expert that it has.
    fn importance_of(&self, tensor: &TensorInfo) -> Result<Option<&'a [f32]>> {
        let importance = self.options.importance.as_ref();
        let Some(values) = importance.and_then(|importance| importance.of(&tensor.name)) else {
            return Ok(None);
        };
        let expected = tensor.cols() * tensor.dim(2) * tensor.dim(3);
        if values.len() == expected {
            return Ok(Some(values));
        }
        if plan::is_token_table(&tensor.name) {
            return Ok(None);
        }
        Err(Error::invalid(format!(
            "the importance matrix has {} values for tensor {}, which needs {expected}. It was \
             made with another model",
            values.len(),
            tensor.name
        )))
    }

    /// What becomes of each tensor, in the order of the new file.
    pub fn changes(&self) -> &[Change] {
        &self.changes
    }

    /// The size of the new file, or of all of them.
    pub fn file_size(&self) -> u64 {
        self.headers.iter().map(Header::file_size).sum()
    }

    /// The files that are written when the new one is to be `path`. Parts have their
    /// numbers at the end of their names, as llama.cpp names them.
    pub fn paths(&self, path: &Path) -> Vec<PathBuf> {
        if !self.options.keep_parts {
            return vec![path.to_path_buf()];
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let own = gguf::Part::parse(&name).map(|part| part.name);
        let part = gguf::Part {
            name: own.unwrap_or(name.strip_suffix(".gguf").unwrap_or(&name)),
            number: 1,
            count: self.headers.len(),
        };
        part.names().map(|name| path.with_file_name(name)).collect()
    }

    /// The first tensor that needs an importance matrix, where there is none for
    /// it. Without one its weights would be of no use, so nothing is written then.
    pub fn lacks_importance(&self) -> Option<&Change> {
        self.lacks_importance.map(|index| &self.changes[index])
    }

    /// Writes the new file to `path`, or its parts to [`paths`](Self::paths), and calls
    /// `done` after each tensor. Whatever is there stays until all of it is on the drive.
    /// Returns its size.
    pub fn write(
        &self,
        path: &Path,
        pool: &ThreadPool,
        done: &mut dyn FnMut(&Change),
    ) -> Result<u64> {
        files::replace_all(&self.paths(path), &mut |part, out| {
            self.write_part(part, out, pool, done)
        })
    }

    /// The same to anything that takes bytes. Parts follow each other.
    pub fn write_to(
        &self,
        out: &mut dyn Write,
        pool: &ThreadPool,
        done: &mut dyn FnMut(&Change),
    ) -> Result<()> {
        (0..self.headers.len()).try_for_each(|part| self.write_part(part, out, pool, done))
    }

    fn write_part(
        &self,
        part: usize,
        out: &mut dyn Write,
        pool: &ThreadPool,
        done: &mut dyn FnMut(&Change),
    ) -> Result<()> {
        if let Some(change) = self.lacks_importance() {
            return Err(Error::invalid(format!(
                "tensor {} would be of no use as {} without an importance matrix, which says which \
                 of its weights matter. 'smallm imatrix' makes one, for --imatrix",
                change.name,
                type_name(change.to)
            )));
        }
        let header = &self.headers[part];
        out.write_all(&header.bytes())?;
        for change in self.changes.iter().filter(|change| change.part == part) {
            let error = self.write_tensor(change, pool, out)?;
            let zeros = header.zeros_after(change.new_size);
            out.write_all(&vec![0; zeros])?;
            done(&Change {
                error,
                ..change.clone()
            });
        }
        Ok(())
    }

    /// Writes the weights of one tensor, and returns how far they are from the old
    /// ones.
    fn write_tensor(&self, change: &Change, pool: &ThreadPool, out: &mut dyn Write) -> Result<f32> {
        let tensor = &self.file.tensors()[change.source];
        let target = change.target();
        if let (None, Some(old)) = (target, self.weights.bytes(change.source)) {
            for part in old.chunks(AT_ONCE) {
                out.write_all(part)?;
                pulse::beat();
            }
            return Ok(0.0);
        }
        let ty = target.or(tensor.ty).expect("the plan has checked it");
        let rows = Rows {
            weights: self.weights,
            tensor: change.source,
            ty,
            cols: tensor.cols(),
            rows: tensor.rows(),
            of_expert: tensor.dim(1).max(1),
            importance: self.importance_of(tensor)?,
            is_exact: target.is_none(),
        };
        rows.write(pool, out).map_err(|error| match error {
            Error::Format(message) => Error::Format(format!("tensor {}: {message}", change.name)),
            other => other,
        })
    }
}

/// The layer that a tensor belongs to. Those of no layer come before all others.
fn layer_of(name: &str) -> Option<usize> {
    let (number, _) = name.strip_prefix("blk.")?.split_once('.')?;
    number.parse().ok()
}

/// The bytes of a tensor, also of one with whole numbers, which is only copied.
fn size_of(tensor: &TensorInfo) -> Result<usize> {
    let each = match tensor.type_name() {
        _ if tensor.ty.is_some() => return Ok(tensor.size),
        "I8" => 1,
        "I16" => 2,
        "I32" => 4,
        "I64" | "F64" => 8,
        _ => {
            return Err(Error::unsupported(format!(
                "tensor {} has the type {}, which is not known",
                tensor.name, tensor.type_id
            )));
        }
    };
    Ok(tensor.n_elements() * each)
}
