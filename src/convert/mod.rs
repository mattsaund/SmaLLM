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
//! | `known.rs` | The same settings, from a GGUF file of the model. |
//! | `settings.rs` | What a GGUF file says about how to run a model. |
//! | `rope.rs` | The part of that on how a model tells positions apart. |
//! | `gemmas.rs` | The same for every Gemma. |
//! | `experts.rs` | GLM-4.5 and DeepSeek, whose layers are made of experts. |
//! | `hybrids.rs` | Models with recurrent layers: Mamba, Falcon-H1, Granite 4, Qwen3.5. |
//! | `older.rs` | GPT-2, GPT-NeoX, StableLM, and Phi 1 and 2. |
//! | `weights.rs` | Reads the weights. |
//! | `names.rs` | What a tensor is called in a GGUF file. |
//! | `tensors.rs` | The tensors of the new file, and what they are made of. |
//! | `apart.rs` | Those that are taken apart or turned. |
//! | `packed.rs` | The experts of gpt-oss, whose weights have 4 bits already. |
//! | `rows.rs` | Where the rows of a tensor are, and what is done to their values. |
//! | `adapter.rs` | LoRA adapters, which only have what training changed. |
//! | `vocab.rs` | The vocabulary: its tokens, and how text becomes tokens. |
//! | `special.rs` | The tokens with a purpose, such as the one that ends a text. |
//! | `pieces.rs` | Reads `tokenizer.model`. |
//! | `checks.rs` | How llama.cpp's converter recognizes a BPE vocabulary. |
//! | `about.rs` | What the model is called, who made it, and what of. |
//! | `yaml.rs` | Reads the settings at the top of a model card. |
//! | `facts.rs` | The metadata of the new file. |

mod about;
mod adapter;
mod apart;
mod checks;
mod config;
mod experts;
mod facts;
mod family;
mod gemmas;
mod hybrids;
mod known;
mod names;
mod older;
mod packed;
mod pieces;
mod rope;
mod rows;
mod settings;
mod special;
mod tensors;
mod vocab;
mod weights;
mod yaml;

#[cfg(test)]
mod damaged;
#[cfg(test)]
mod samples;
#[cfg(test)]
mod tests;

use std::io::Write;
use std::path::{Component, Path, PathBuf};

use crate::error::{Error, Result};
use crate::files;
use crate::gguf::{Gguf, Header};
use crate::json::Json;
use crate::quantize::{self, Mix, Plan, ReadRows, Rows};
use crate::tensor::TensorType;
use crate::threads::ThreadPool;
use about::{About, Counts};
use adapter::Adapter;
use facts::Facts;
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
    /// For an adapter the model that it is for, if it is not where the adapter says: its GGUF
    /// file, or a folder in which there is its `config.json`.
    pub base: Option<PathBuf>,
}

/// A model that is to be converted, or an adapter for one.
pub struct Conversion {
    weights: Weights,
    parts: Vec<Part>,
    facts: Facts,
    about: About,
    mix: Mix,
    is_whole: bool,
}

impl Conversion {
    /// Reads all of the model in `folder` but its weights, and decides what becomes of
    /// each tensor. Nothing is written yet.
    pub fn new(folder: &Path, options: &Options) -> Result<Conversion> {
        if Conversion::is_adapter(folder) {
            let adapter = Adapter::read(folder, options, None)?;
            return Ok(Conversion::of_adapter(adapter, folder, options));
        }
        let mut settings = Settings::read(folder)?;
        let weights = Weights::open(folder)?;
        settings.look_at(&weights);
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
            Kind::Gemma3 | Kind::Gemma4 => vocab::rows_of_gemma3(&settings, folder)?,
            _ => usize::MAX,
        };
        let mut facts = Facts::default();
        facts.set("general.architecture", settings.name);
        tensors::tell_curves(&settings, &weights, &mut facts)?;
        let made = settings.made(&mut facts)?;
        let parts = Parts::list(&settings, &weights, ty, tokens, made)?;
        let is_whole = matches!(mix, Mix::F32 | Mix::F16 | Mix::Bf16);
        // What has 4 bits already stays so, and then this is what the file is called.
        let has_packed = parts.iter().any(|part| part.ty == TensorType::Mxfp4);
        let mix = if has_packed && is_whole {
            Mix::Mxfp4Moe
        } else {
            mix
        };
        let about = About::read(folder, options.name.as_deref(), count(&parts));
        facts.set("general.type", "model");
        about.tell(&mut facts);
        settings.tell(mix.id(), folder, &mut facts)?;
        facts.set("general.quantization_version", quantize::FORMATS_VERSION);
        vocab::tell(
            &settings,
            folder,
            options.splits_like.as_deref(),
            rows_for_tokens(&parts),
            &mut facts,
        )?;
        Ok(Conversion {
            weights,
            parts,
            facts,
            about,
            mix,
            is_whole,
        })
    }

    /// Whether there is a LoRA adapter in `folder`.
    pub fn is_adapter(folder: &Path) -> bool {
        adapter::is_in(folder)
    }

    /// The two files of the adapter in `folder`: its settings and its weights.
    pub fn files_of_adapter(folder: &Path) -> [PathBuf; 2] {
        adapter::files_in(folder)
    }

    /// Makes the file of the adapter in `folder` for the model in `file`, in memory.
    pub fn adapter_for(folder: &Path, file: &Gguf) -> Result<Gguf> {
        let options = Options::default();
        let adapter = Adapter::read(folder, &options, Some(file))?;
        let adapter = Conversion::of_adapter(adapter, folder, &options);
        let mut bytes = Vec::with_capacity(adapter.file_size() as usize);
        adapter.write_to(&mut bytes, &ThreadPool::new(1), &mut |_| {})?;
        Gguf::from_bytes(bytes)
    }

    fn of_adapter(adapter: Adapter, folder: &Path, options: &Options) -> Conversion {
        let about = About::read(folder, options.name.as_deref(), count(&adapter.parts));
        let mut facts = Facts::default();
        facts.set("general.architecture", adapter.architecture);
        facts.set("general.type", "adapter");
        facts.set("adapter.type", "lora");
        about.tell(&mut facts);
        facts.set("adapter.lora.alpha", adapter.alpha);
        let tokens = &adapter.invocation[..];
        facts.set("adapter.alora.invocation_tokens", tokens);
        facts.set("general.quantization_version", quantize::FORMATS_VERSION);
        Conversion {
            weights: adapter.weights,
            parts: adapter.parts,
            facts,
            about,
            mix: adapter.mix,
            is_whole: true,
        }
    }

    /// What the model is called.
    pub fn name(&self) -> &str {
        self.about.name()
    }

    /// The type of the new file.
    pub fn mix(&self) -> Mix {
        self.mix
    }

    /// Whether the new file has this type as [`write`](Self::write) makes it. Otherwise
    /// it has to be quantized for that.
    pub fn is_whole(&self) -> bool {
        self.is_whole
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

    fn read_packed(&self, tensor: usize, row: usize, out: &mut [u8]) -> bool {
        self.parts[tensor].read_packed(&self.weights, row, out)
    }
}

/// How many tokens the weights have rows for.
fn rows_for_tokens(parts: &[Part]) -> usize {
    let table = parts.iter().find(|part| part.name == "token_embd.weight");
    let rows = table.and_then(|part| part.dims.get(1));
    rows.copied().unwrap_or(0)
}

/// Counts the weights of a model for the label of its size.
fn count(parts: &[Part]) -> Counts {
    let mut counts = Counts::default();
    let mut matrices = 0;
    // The two matrices of an adapter count as the large one that they are for.
    let mut cols = 0;
    for part in parts {
        let mut size: u64 = part.dims.iter().map(|&dim| dim as u64).product();
        if part.name.ends_with(".lora_a") {
            counts.is_adapter = true;
            cols = part.dims[0] as u64;
            continue;
        }
        if part.name.ends_with(".lora_b") {
            size = size / part.dims[0].max(1) as u64 * cols;
        }
        counts.all += size;
        // The last dimension is that of the experts.
        let is_of_experts = part.name.contains("_exps.");
        match part.dims.last() {
            Some(experts) if is_of_experts && part.dims.len() > 2 => {
                counts.expert += size / (*experts).max(1) as u64;
                counts.experts += experts;
                matrices += 1;
            }
            _ => counts.shared += size,
        }
    }
    counts.experts /= matrices.max(1);
    counts
}

/// The file or the folder that a file of the model in `folder` calls `name`. A model comes
/// from anywhere, and may name nothing that is not its own.
fn inside(folder: &Path, name: &str) -> Result<PathBuf> {
    let is_own = |part| matches!(part, Component::Normal(_) | Component::CurDir);
    match Path::new(name).components().all(is_own) {
        true => Ok(folder.join(name)),
        false => Err(Error::invalid(format!(
            "the model names {name}, which is not in its folder"
        ))),
    }
}

/// Reads a file with JSON.
fn read_json(path: &Path) -> Result<Json> {
    let text = read_text(path)?;
    Json::parse(&text)
        .or_else(|error| Json::parse(&without_infinities(&text)).map_err(|_| error))
        .map_err(|error| Error::format(format!("{}: {error}", path.display())))
}

/// Python writes numbers without an end as `Infinity`, which JSON does not know. None of
/// the settings that matter here is one, so they count as missing.
fn without_infinities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut is_in_string = false;
    let mut rest = text;
    while let Some(letter) = rest.chars().next() {
        let mut words = ["-Infinity", "Infinity", "NaN"].iter();
        let mut len = letter.len_utf8();
        match letter {
            '"' => is_in_string = !is_in_string,
            // The next letter does not end the string.
            '\\' => len += rest[1..].chars().next().map_or(0, char::len_utf8),
            _ if is_in_string => {}
            _ => {
                if let Some(word) = words.find(|word| rest.starts_with(**word)) {
                    out.push_str("null");
                    rest = &rest[word.len()..];
                    continue;
                }
            }
        }
        out.push_str(&rest[..len]);
        rest = &rest[len..];
    }
    out
}

fn read_text(path: &Path) -> Result<String> {
    std::fs::read_to_string(path)
        .map_err(|error| Error::format(format!("{}: {error}", path.display())))
}
