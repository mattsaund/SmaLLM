//! Makes GGUF files of the models of Hugging Face, as llama.cpp's converter does.
//!
//! Most models are published as a folder in the form of Hugging Face's library. The
//! weights are in `safetensors` files, the settings in `config.json`, and the vocabulary
//! in `tokenizer.json` or `tokenizer.model`. This makes one GGUF file of all that. It is
//! the file that llama.cpp's `convert_hf_to_gguf.py` writes, to the byte, without Python
//! and with little memory. It can be quantized in the same step.
//!
//! | File | What |
//! |---|---|
//! | `family.rs` | The families of models that are known, and their usual settings. |
//! | `config.rs` | Reads `config.json`. |
//! | `settings.rs` | What a GGUF file says about how to run a model. |
//! | `weights.rs` | Reads the weights. |
//! | `names.rs` | What a tensor is called in a GGUF file. |
//! | `tensors.rs` | The tensors of the new file, and where their values are. |
//! | `vocab.rs` | The vocabulary: its tokens, and how text becomes tokens. |
//! | `special.rs` | The tokens with a purpose, such as the one that ends a text. |
//! | `pieces.rs` | Reads `tokenizer.model`. |
//! | `checks.rs` | How llama.cpp's converter recognizes a BPE vocabulary. |
//! | `about.rs` | What the model is called, who made it, and what of. |
//! | `yaml.rs` | Reads the settings at the top of a model card. |
//! | `facts.rs` | The metadata of the new file. |

mod about;
mod checks;
mod config;
mod facts;
mod family;
mod names;
mod pieces;
mod settings;
mod special;
mod tensors;
mod vocab;
mod weights;
mod yaml;

#[cfg(test)]
mod tests;

use std::io::Write;
use std::path::Path;

use crate::error::{Error, Result};
use crate::files;
use crate::gguf::{Gguf, Header};
use crate::json::Json;
use crate::quantize::{self, Mix, Plan, ReadRows, Rows};
use crate::tensor::TensorType;
use crate::threads::ThreadPool;
use about::{About, Counts};
use facts::{Fact, Facts};
use family::Kind;
use settings::Settings;
use tensors::{Part, Parts};
use weights::Weights;

/// How a model is to be converted.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// The type of the weights. `None` is the one that they have already.
    pub mix: Option<Mix>,
    /// What the model is called, if its own files do not say that well.
    pub name: Option<String>,
    /// How its vocabulary splits text into words, by the name that GGUF files have for
    /// it. It is only needed for a new one.
    pub splits_like: Option<String>,
}

/// A model that is to be converted.
pub struct Conversion {
    weights: Weights,
    parts: Vec<Part>,
    facts: Facts,
    about: About,
    mix: Mix,
}

impl Conversion {
    /// Reads all of the model in `folder` but its weights, and decides what becomes of
    /// each tensor. Nothing is written yet.
    pub fn new(folder: &Path, options: &Options) -> Result<Conversion> {
        let settings = Settings::read(folder)?;
        let weights = Weights::open(folder)?;
        let own = tensors::usual_type(&settings, &weights);
        let (mix, ty) = match (options.mix, own) {
            (Some(mix @ Mix::F32), _) => (mix, TensorType::F32),
            (Some(mix @ Mix::F16), _) => (mix, TensorType::F16),
            (Some(mix @ Mix::Bf16), _) => (mix, TensorType::BF16),
            (None, Some(TensorType::BF16)) => (Mix::Bf16, TensorType::BF16),
            // Nobody needs the last 16 bits of weights that have 32.
            (None, _) => (Mix::F16, TensorType::F16),
            // What is packed afterwards keeps all that it has until then.
            (Some(mix), own) => (mix, own.unwrap_or(TensorType::F32)),
        };
        let tokens = match settings.family.kind {
            Kind::Gemma3 => vocab::rows_of_gemma3(&settings, folder)?,
            _ => usize::MAX,
        };
        let mut facts = Facts::default();
        facts.set("general.architecture", settings.family.name);
        let made = settings.made(&mut facts)?;
        let parts = Parts::list(&settings, &weights, ty, tokens, made)?;
        let about = About::read(folder, options.name.as_deref(), count(&parts));
        facts.set("general.type", "model");
        about.tell(&mut facts);
        settings.tell(mix.id(), folder, &mut facts)?;
        facts.set("general.quantization_version", quantize::FORMATS_VERSION);
        vocab::tell(
            &settings,
            folder,
            options.splits_like.as_deref(),
            &mut facts,
        )?;
        check_vocabulary(&facts, &parts)?;
        Ok(Conversion {
            weights,
            parts,
            facts,
            about,
            mix,
        })
    }

    /// What the model is called.
    pub fn name(&self) -> &str {
        self.about.name()
    }

    /// The type of the new file.
    pub fn mix(&self) -> Mix {
        self.mix
    }

    /// The usual name for the new file.
    pub fn file_name(&self) -> String {
        self.about.file_name(self.mix.name())
    }

    /// The tensors of the new file, before they are quantized.
    pub fn parts(&self) -> &[Part] {
        &self.parts
    }

    /// The new file without its weights, before it is quantized.
    pub fn file(&self) -> Result<Gguf> {
        Gguf::of_header(self.header().bytes())
    }

    /// The size of the new file, before it is quantized.
    pub fn file_size(&self) -> u64 {
        self.header().file_size()
    }

    fn header(&self) -> Header<'_> {
        let mut header = self.facts.header();
        for part in &self.parts {
            header.add(&part.name, &part.dims, part.ty.id(), part.size());
        }
        header
    }

    /// Decides what becomes of the tensors of [`file`](Self::file) when the new file is
    /// quantized.
    pub fn plan<'a>(&'a self, file: &'a Gguf, options: &'a quantize::Options) -> Result<Plan<'a>> {
        Plan::with(file, self, options)
    }

    /// Writes the new file to `path` as it is, and calls `done` after each tensor.
    /// Whatever is at `path` stays there until all of it is on the drive. Returns its
    /// size.
    pub fn write(
        &self,
        path: &Path,
        pool: &ThreadPool,
        done: &mut dyn FnMut(&Part),
    ) -> Result<u64> {
        files::replace(path, &mut |out| self.write_to(out, pool, done))
    }

    /// The same to anything that takes bytes.
    pub fn write_to(
        &self,
        out: &mut dyn Write,
        pool: &ThreadPool,
        done: &mut dyn FnMut(&Part),
    ) -> Result<()> {
        let header = self.header();
        out.write_all(&header.bytes())?;
        for (index, part) in self.parts.iter().enumerate() {
            let rows = Rows {
                weights: self,
                tensor: index,
                ty: part.ty,
                cols: part.cols(),
                rows: part.rows(),
                of_expert: part.rows(),
                importance: None,
                is_exact: part.is_exact(&self.weights),
            };
            rows.write(pool, out).map_err(|error| match error {
                Error::Format(message) => Error::Format(format!("tensor {}: {message}", part.name)),
                other => other,
            })?;
            out.write_all(&vec![0; header.zeros_after(part.size())])?;
            done(part);
        }
        Ok(())
    }
}

impl ReadRows for Conversion {
    fn read_row(&self, tensor: usize, row: usize, out: &mut [f32]) {
        self.parts[tensor].read(&self.weights, row, out);
    }
}

/// Nothing can run a model that has more tokens than rows for them, or fewer.
fn check_vocabulary(facts: &Facts, parts: &[Part]) -> Result<()> {
    let embedding = parts.iter().find(|part| part.name == "token_embd.weight");
    let rows = embedding.and_then(|part| part.dims.get(1));
    match (facts.get("tokenizer.ggml.tokens"), rows) {
        (Some(Fact::List(_, tokens, _)), Some(rows)) if tokens != rows => {
            Err(Error::format(format!(
                "the vocabulary has {tokens} tokens, and the weights have {rows} rows for them"
            )))
        }
        _ => Ok(()),
    }
}

/// Counts the weights of a model for the label of its size.
fn count(parts: &[Part]) -> Counts {
    let mut counts = Counts::default();
    let mut matrices = 0;
    for part in parts {
        let size: usize = part.dims.iter().product();
        counts.all += size;
        // The last dimension is that of the experts.
        let is_of_experts = part.name.contains("_exps.");
        match part.dims.last() {
            Some(experts) if is_of_experts && part.dims.len() > 2 => {
                counts.expert += size / experts.max(&1);
                counts.experts += experts;
                matrices += 1;
            }
            _ => counts.shared += size,
        }
    }
    counts.experts /= matrices.max(1);
    counts
}

/// Reads a file with JSON.
fn read_json(path: &Path) -> Result<Json> {
    let text = read_text(path)?;
    Json::parse(&text).map_err(|error| Error::format(format!("{}: {error}", path.display())))
}

fn read_text(path: &Path) -> Result<String> {
    std::fs::read_to_string(path)
        .map_err(|error| Error::format(format!("{}: {error}", path.display())))
}
