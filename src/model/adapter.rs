//! LoRA adapters and control vectors: small files that change what a model
//! does, beside its own.
//!
//! An adapter holds what training changed in the weight matrices. It adds
//! the product of two narrow matrices to a weight matrix, so that `y = W x`
//! becomes `y = W x + scale * B (A x)`. A has a few rows, its rank, and B as
//! many columns. The weights stay as they are in the model's file, and the
//! matrices of the adapter are read in place as well.
//!
//! Token embeddings are looked up, not multiplied by. There A has a row for
//! every token, as long as the rank, and B turns the token's row into what is
//! added to its embedding (jina-embeddings-v3). A model that scores tokens
//! with the same matrix scores them without the adapter, as in training,
//! where only the lookup had it.
//!
//! The scale is how much of an adapter is added. Every conversation has its
//! own, and what a context holds is good only for the scales it was read
//! with, so the context remembers them ([`Applied`]).
//!
//! An adapter may name a sequence of tokens that turns it on (aLoRA). It is
//! added from the last place on where a prompt has them, and not before, so
//! that what the model itself made of the text before can be used again.
//!
//! A control vector holds a direction for each block, which is added to the
//! block's output at every token.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::convert::Conversion;
use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};
use crate::kernels::Kernels;
use crate::tensor::quant::dequantize_row;
use crate::tensor::{Family, TensorType};

use super::encoder::ENCODERS;
use super::state::Fingerprint;
use super::weights::Matrix;

/// The widest adapter there is room for while it is applied.
const MAX_RANK: usize = 512;

/// The matrices of an adapter that tell it from others.
const MARKS: usize = 16;

/// What does more than multiply its input, or something else, so that what an
/// adapter adds would be left out: embeddings, which are looked up, what
/// expands latent keys and values in older files, whose rows for the keys meet
/// queries instead, and kernels of convolutions.
const ELSEWHERE: [&str; 4] = ["_embd.", "attn_kv_b.", "_conv1d.", "shortconv.conv."];

/// Maps to a single number. A file has them as lists, and its other lists are
/// factors of some kind that multiply no rows.
const ONE_ROW: [&str; 3] = ["ffn_gate_inp_shexp.", "cls.", "cont_output."];

/// The embeddings of the tokens, the only ones that an adapter may change.
const TOKENS: &str = "token_embd.weight";

/// Matrices that hold several of the same kind, one after another: those of
/// all experts, those of all heads that expand latent keys and values in newer
/// files, and those between the streams of Gemma 3n. The one for latent keys is
/// turned in those files, so that it multiplies queries.
const STACKED: [&str; 5] = [
    "_exps.",
    "attn_k_b.",
    "attn_v_b.",
    "altup_proj.",
    "altup_unembd_proj.",
];

/// How much of each LoRA adapter of a model is added, in the order they were
/// loaded. 1 is as it was trained, and 0 leaves it out.
pub type Scales = Arc<[f32]>;

/// A LoRA adapter of a model.
pub struct Adapter {
    /// The file it was read from. Empty when it was given parsed.
    pub path: PathBuf,
    /// What its file says it is for, and how its prompts begin.
    pub task: String,
    pub prompt_prefix: String,
    /// The tokens that turn it on. Empty for one that is always on.
    pub invocation: Vec<u32>,
    /// How much of it is added where nothing else is asked for.
    scale: f32,
    file: Arc<Gguf>,
}

/// The adapters and control vectors of a model.
pub struct Adapters {
    list: Vec<Adapter>,
    /// The scales they were loaded with.
    scales: Scales,
    /// What they add, by where the matrix it is added to starts in the
    /// model's file.
    deltas: HashMap<usize, Vec<Delta>>,
    /// What they add to the token embeddings.
    tokens: Vec<Delta>,
    /// By block, what is added to its output. Empty for nothing.
    directions: Vec<Vec<f32>>,
}

impl Default for Adapters {
    fn default() -> Adapters {
        Adapters {
            list: Vec::new(),
            scales: Vec::new().into(),
            deltas: HashMap::new(),
            tokens: Vec::new(),
            directions: Vec::new(),
        }
    }
}

/// What one adapter adds to one matrix, or to the same matrix of every
/// expert or head.
pub(super) struct Delta {
    file: Arc<Gguf>,
    /// The number of the adapter.
    adapter: usize,
    /// From the input to the rank.
    a: Narrow,
    /// From the rank to the output.
    b: Narrow,
    /// Elements of the product between the two.
    rank: usize,
    /// Rows of the matrix that belong to one expert or head, all of them where
    /// it is not stacked. Each has a pair of its own.
    rows: usize,
    /// What the product is multiplied by at scale 1.
    gain: f32,
}

/// The scales that a model's adapters have at each place of a context.
#[derive(Clone, Debug, PartialEq)]
pub struct Applied {
    /// Where they change, in order, and to what. The first is at 0.
    runs: Vec<(usize, Scales)>,
}

impl Applied {
    /// `scales` at every place.
    pub fn everywhere(scales: Scales) -> Applied {
        Applied {
            runs: vec![(0, scales)],
        }
    }

    /// The scales at `place`.
    pub fn at(&self, place: usize) -> &Scales {
        let after = self.runs.partition_point(|(start, _)| *start <= place);
        &self.runs[after - 1].1
    }

    /// The first place after `place` where they are others.
    pub fn next_change(&self, place: usize) -> usize {
        let mut starts = self.runs.iter().map(|(start, _)| *start);
        starts.find(|&start| start > place).unwrap_or(usize::MAX)
    }

    /// How many places from the start on have the same scales in both.
    pub fn same(&self, other: &Applied) -> usize {
        let mut place = 0;
        while self.at(place) == other.at(place) {
            place = self.next_change(place).min(other.next_change(place));
            if place == usize::MAX {
                break;
            }
        }
        place
    }

    /// Changes them to `scales` from `place` on.
    pub(super) fn change(&mut self, place: usize, scales: Scales) {
        self.runs.retain(|(start, _)| *start < place);
        if self.runs.last().is_none_or(|(_, last)| *last != scales) {
            self.runs.push((place, scales));
        }
    }

    /// Lets the last ones hold from `place` on, where a context was cut back
    /// to.
    pub(super) fn cut(&mut self, place: usize) {
        let last = self.runs[self.runs.len() - 1].1.clone();
        self.change(place, last);
    }

    /// Takes out the `discard` places after the first `keep`.
    pub(super) fn shift(&mut self, keep: usize, discard: usize) {
        let mut moved: Vec<(usize, Scales)> = Vec::new();
        for (start, scales) in self.runs.drain(..) {
            let start = match start >= keep + discard {
                true => start - discard,
                false => start.min(keep),
            };
            // Of those that now begin at one place, the last holds.
            moved.retain(|(before, _)| *before < start);
            moved.push((start, scales));
        }
        self.runs = moved;
    }

    /// Where they change and to what.
    pub(super) fn runs(&self) -> &[(usize, Scales)] {
        &self.runs
    }

    /// Those with these changes, unless they are not in order or do not
    /// begin at the start.
    pub(super) fn from_runs(runs: Vec<(usize, Scales)>) -> Option<Applied> {
        let begins = runs.first().is_some_and(|(start, _)| *start == 0);
        let ordered = runs.windows(2).all(|pair| pair[0].0 < pair[1].0);
        (begins && ordered).then_some(Applied { runs })
    }
}

/// One of the two matrices of an adapter.
struct Narrow {
    ty: TensorType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    /// Where it starts in the file.
    offset: usize,
    /// The values, when the file has them quantized.
    floats: Vec<f32>,
}

impl Narrow {
    /// Binds a tensor of an adapter's file.
    fn new(file: &Gguf, tensor: &TensorInfo) -> Result<Narrow> {
        let ty = tensor.ty.ok_or_else(|| {
            Error::unsupported(format!("{} of type {}", tensor.name, tensor.type_name()))
        })?;
        let (rows, cols) = (tensor.rows(), tensor.cols());
        let mut narrow = Narrow {
            ty,
            rows,
            cols,
            row_bytes: tensor.size / rows.max(1),
            offset: tensor.offset,
            floats: Vec::new(),
        };
        if ty.family() != Family::Float {
            narrow.floats = vec![0.0; rows * cols];
            let data = file.tensor_data(tensor).chunks_exact(narrow.row_bytes);
            for (row, out) in data.zip(narrow.floats.chunks_exact_mut(cols)) {
                dequantize_row(ty, row, out);
            }
            narrow.ty = TensorType::F32;
            narrow.row_bytes = cols * size_of::<f32>();
        }
        Ok(narrow)
    }

    /// Adds the products of `x`, which has `cols` elements, with the rows
    /// from `first_row` on to `out`, one for each.
    fn multiply(
        &self,
        file: &Gguf,
        kernels: &Kernels,
        first_row: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        assert!(first_row + out.len() <= self.rows && x.len() == self.cols);
        let start = first_row * self.row_bytes;
        let bytes = match self.floats.is_empty() {
            true => &file.mapping().as_slice()[self.offset + start..],
            false => floats_as_bytes(&self.floats[first_row * self.cols..]),
        };
        kernels.mul_floats(self.ty, bytes, x, out);
    }
}

/// The rows of one of the two matrices of an adapter, for a device to load.
#[derive(Clone, Copy)]
pub(super) struct NarrowRows<'a> {
    pub ty: TensorType,
    pub cols: usize,
    pub row_bytes: usize,
    /// All of them, one after another.
    pub bytes: &'a [u8],
}

/// The bytes of `values`, as a row of floats is stored.
fn floats_as_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: every byte of a float is a byte, and the length is theirs.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

impl Narrow {
    /// All of its rows.
    fn all<'a>(&'a self, file: &'a Gguf) -> NarrowRows<'a> {
        let bytes = match self.floats.is_empty() {
            true => &file.mapping().as_slice()[self.offset..][..self.rows * self.row_bytes],
            false => floats_as_bytes(&self.floats),
        };
        NarrowRows {
            ty: self.ty,
            cols: self.cols,
            row_bytes: self.row_bytes,
            bytes,
        }
    }

    /// Row `row` of the matrix.
    fn row(&self, file: &Gguf, row: usize, out: &mut [f32]) {
        if !self.floats.is_empty() {
            out.copy_from_slice(&self.floats[row * self.cols..(row + 1) * self.cols]);
            return;
        }
        let start = self.offset + row * self.row_bytes;
        let data = &file.mapping().as_slice()[start..start + self.row_bytes];
        dequantize_row(self.ty, data, out);
    }
}

/// The tokens that turn the adapter in `file` on, as its file lists them.
fn tokens_of(file: &Gguf) -> Option<Vec<u32>> {
    let list = file.get_array("adapter.alora.invocation_tokens")?;
    let tokens = (0..list.len()).map(|index| u32::try_from(list.unsigned(index)?).ok());
    tokens.collect()
}

impl Delta {
    /// Elements of the product between the two matrices.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// What the product is multiplied by, out of the `scales` of all
    /// adapters. Zero for an adapter that is left out.
    pub fn gain(&self, scales: &[f32]) -> f32 {
        self.gain * scales[self.adapter]
    }

    /// The number of the adapter among those of the model, and what the product is
    /// multiplied by at scale 1.
    pub fn strength(&self) -> (usize, f32) {
        (self.adapter, self.gain)
    }

    /// The matrix from the input to the rank, the one from there to the output, and
    /// how many rows of the output belong to one expert or head.
    pub fn matrices(&self) -> (NarrowRows<'_>, NarrowRows<'_>, usize) {
        (self.a.all(&self.file), self.b.all(&self.file), self.rows)
    }

    /// Adds `gain` times what the adapter makes of `x` to `out`, the outputs
    /// of the matrix from row `first_row` on, which belong to one expert or head.
    pub fn add(&self, kernels: &Kernels, gain: f32, x: &[f32], first_row: usize, out: &mut [f32]) {
        let mut between = [0.0f32; MAX_RANK];
        let between = &mut between[..self.rank];
        let of_stack = first_row / self.rows;
        let (file, a, b) = (&self.file, &self.a, &self.b);
        a.multiply(file, kernels, of_stack * self.rank, x, between);
        between.iter_mut().for_each(|value| *value *= gain);
        b.multiply(file, kernels, first_row, between, out);
    }
}

impl Adapters {
    /// True when no adapter was loaded.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// The LoRA adapters, in the order they were loaded.
    pub fn list(&self) -> &[Adapter] {
        &self.list
    }

    /// The scales the adapters were loaded with.
    pub fn scales(&self) -> &Scales {
        &self.scales
    }

    /// Checks that `scales` has one for each adapter.
    pub fn check(&self, scales: &[f32]) -> Result<()> {
        if scales.len() != self.list.len() {
            return Err(Error::invalid(format!(
                "{} scales for {} adapters",
                scales.len(),
                self.list.len()
            )));
        }
        match scales.iter().all(|scale| scale.is_finite()) {
            true => Ok(()),
            false => Err(Error::invalid("an adapter's scale is not a number")),
        }
    }

    /// Whether tokens turn on one of the adapters that are to have `scales`. All
    /// places of every prompt have the same scales otherwise.
    pub(super) fn wait_for_tokens(&self, scales: &[f32]) -> bool {
        let mut used = self
            .list
            .iter()
            .zip(scales)
            .filter(|(_, scale)| **scale != 0.0);
        used.any(|(adapter, _)| !adapter.invocation.is_empty())
    }

    /// The scales at each place of `prompt` and of the answer to it, when the
    /// adapters are to have `scales`. Those that tokens turn on are left out
    /// up to where the prompt has theirs for the last time. One prompt turns
    /// on one of them: the one whose tokens come last, and of two that end at
    /// the same place the one that names more of them.
    pub fn over(&self, prompt: &[u32], scales: &Scales) -> Applied {
        let waits = |index: usize| !self.list[index].invocation.is_empty();
        if !self.wait_for_tokens(scales) {
            return Applied::everywhere(Arc::clone(scales));
        }
        let always = |index: usize| if waits(index) { 0.0 } else { scales[index] };
        let mut wanted: Vec<f32> = (0..scales.len()).map(always).collect();
        let mut applied = Applied::everywhere(wanted.as_slice().into());
        let turned_on = (0..scales.len()).filter(|&index| scales[index] != 0.0 && waits(index));
        let last = turned_on.filter_map(|index| {
            let tokens = &self.list[index].invocation;
            let mut places = prompt.windows(tokens.len());
            let place = places.rposition(|window| window == tokens)?;
            Some((place + tokens.len(), tokens.len(), index))
        });
        if let Some((end, len, index)) = last.max() {
            wanted[index] = scales[index];
            applied.change(end - len, wanted.into());
        }
        applied
    }

    /// Whether an adapter changes the embeddings of tokens.
    pub(super) fn change_tokens(&self) -> bool {
        !self.tokens.is_empty()
    }

    /// The ranks of all adapters that change one matrix together at most, each rounded
    /// up to a multiple of `step`.
    pub(super) fn width(&self, step: usize) -> usize {
        let of_one = |deltas: &Vec<Delta>| -> usize {
            let ranks = deltas.iter().map(|delta| delta.rank.next_multiple_of(step));
            ranks.sum()
        };
        self.deltas.values().map(of_one).max().unwrap_or(0)
    }

    /// What to add to `matrix`.
    pub(super) fn of(&self, matrix: &Matrix) -> &[Delta] {
        self.deltas.get(&matrix.offset).map_or(&[], |list| list)
    }

    /// Adds to the embedding of `token` what adapters make of it.
    pub(super) fn embed(&self, kernels: &Kernels, scales: &[f32], token: usize, out: &mut [f32]) {
        for delta in &self.tokens {
            let gain = delta.gain(scales);
            if gain == 0.0 {
                continue;
            }
            let mut between = [0.0f32; MAX_RANK];
            let between = &mut between[..delta.rank];
            delta.a.row(&delta.file, token, between);
            between.iter_mut().for_each(|value| *value *= gain);
            delta.b.multiply(&delta.file, kernels, 0, between, out);
        }
    }

    /// What to add to every output of block `layer`.
    pub(super) fn direction(&self, layer: usize) -> Option<&[f32]> {
        let direction = self.directions.get(layer)?;
        (!direction.is_empty()).then_some(direction)
    }

    /// Adds the control vector in `file`, for a model of `layers` blocks and
    /// outputs of `width`.
    pub(super) fn steer(
        &mut self,
        (layers, width): (usize, usize),
        file: &Gguf,
        scale: f32,
    ) -> Result<()> {
        let mut found = vec![Vec::new(); layers];
        for tensor in file.tensors() {
            // `direction.N` is for block N. Block 0 has none.
            let layer = tensor.name.strip_prefix("direction.");
            let Some(layer) = layer.and_then(|number| number.parse::<usize>().ok()) else {
                continue;
            };
            let fits = tensor.ty == Some(TensorType::F32) && tensor.shape() == Some([width]);
            if !fits || layer >= layers {
                return Err(Error::invalid(format!(
                    "{} does not fit a model of {layers} blocks and {width} channels",
                    tensor.name
                )));
            }
            found[layer] = vec![0.0; width];
            dequantize_row(TensorType::F32, file.tensor_data(tensor), &mut found[layer]);
        }
        if found.iter().all(Vec::is_empty) {
            return Err(Error::format("not a control vector"));
        }
        self.directions.resize(layers, Vec::new());
        for (sum, direction) in self.directions.iter_mut().zip(found) {
            sum.resize(direction.len().max(sum.len()), 0.0);
            for (sum, value) in sum.iter_mut().zip(direction) {
                *sum += scale * value;
            }
        }
        Ok(())
    }

    /// Adds to `hash` what tells these adapters and control vectors from
    /// others: the sizes and the starts of some matrices, and the directions.
    pub(super) fn mark(&self, hash: &mut Fingerprint) {
        for adapter in &self.list {
            let tensors = adapter.file.tensors();
            hash.add(&(tensors.len() as u64).to_le_bytes());
            for index in 0..MARKS {
                let data = adapter
                    .file
                    .tensor_data(&tensors[index * tensors.len() / MARKS]);
                hash.add(&(data.len() as u64).to_le_bytes());
                hash.add(&data[..data.len().min(64)]);
            }
        }
        for value in self.directions.iter().flatten() {
            hash.add(&value.to_le_bytes());
        }
    }

    /// Adds the adapter at `path`, for the model in `model`, as strongly as
    /// `scale` says. 1 is as it was trained. It is a GGUF file, or a folder as
    /// Hugging Face's PEFT makes it, which is converted in memory.
    pub fn load(&mut self, model: &Gguf, path: &Path, scale: f32) -> Result<()> {
        let file = match Conversion::is_adapter(path) {
            true => Conversion::adapter_for(path, model)?,
            false => Gguf::open(path)?,
        };
        self.add(model, file, scale)?;
        if let Some(adapter) = self.list.last_mut() {
            adapter.path = path.to_path_buf();
        }
        Ok(())
    }

    /// [`load`](Self::load) from a parsed file.
    pub(super) fn add(&mut self, model: &Gguf, file: Gguf, scale: f32) -> Result<()> {
        if !scale.is_finite() {
            return Err(Error::invalid("an adapter's scale is not a number"));
        }
        let text = |key: &str| file.get_str(key).unwrap_or("").to_string();
        if text("general.type") != "adapter" || text("adapter.type") != "lora" {
            return Err(Error::format("not a LoRA adapter"));
        }
        let (own, wanted) = (
            text("general.architecture"),
            model.get_str("general.architecture").unwrap_or(""),
        );
        if own != wanted {
            return Err(Error::invalid(format!(
                "the adapter is for {own} models, and this is a {wanted} one"
            )));
        }
        let invocation = match file.get("adapter.alora.invocation_tokens") {
            None => Vec::new(),
            Some(_) => tokens_of(&file)
                .ok_or_else(|| Error::format("the tokens that turn the adapter on are no list"))?,
        };
        let encodes = ENCODERS.contains(&wanted) || matches!(wanted, "t5" | "cohere_asr_v2");
        if !invocation.is_empty() && encodes {
            return Err(Error::unsupported(
                "adapters that a sequence of tokens turns on, for a model with an encoder",
            ));
        }
        let alpha = file.get_f32("adapter.lora.alpha").unwrap_or(0.0);
        let (task, prompt_prefix) = (
            text("adapter.lora.task_name"),
            text("adapter.lora.prompt_prefix"),
        );
        let file = Arc::new(file);
        let (mut deltas, mut tokens) = (Vec::new(), Vec::new());
        for tensor in file.tensors() {
            let Some(name) = tensor.name.strip_suffix(".lora_a") else {
                // llama.cpp skips changed norms too. The rest is the other
                // half of a pair.
                if !tensor.name.ends_with(".lora_b") && !tensor.name.ends_with("_norm.weight") {
                    return Err(Error::unsupported(format!("the tensor {}", tensor.name)));
                }
                continue;
            };
            let missing = |what: &str| Error::format(format!("{name}: {what}"));
            let matrix = model
                .tensor(name)
                .ok_or_else(|| missing("the model has no such tensor"))?;
            let other = file
                .tensor(&format!("{name}.lora_b"))
                .ok_or_else(|| missing("the adapter has only half of it"))?;
            let looked_up = name == TOKENS;
            let among = |names: &[&str]| names.iter().any(|part| name.contains(part));
            let is_list = matrix.dims.len() == 1 && !among(&ONE_ROW);
            let elsewhere = among(&ELSEWHERE) || is_list || !name.ends_with(".weight");
            let stacked = matrix.dims.len() == 3 && among(&STACKED);
            if matrix.dims.len() > 2 && !stacked || elsewhere && !looked_up {
                return Err(Error::unsupported(format!("an adapter of {name}")));
            }
            let shapes = (matrix.shape::<3>(), tensor.shape::<3>(), other.shape::<3>());
            let (Some([cols, rows, stack]), Some(of_a), Some(of_b)) = shapes else {
                return Err(missing("the adapter has another shape"));
            };
            let rank = of_b[0];
            // The embeddings' matrices lie the other way around.
            let fits = match looked_up {
                true => (of_a, of_b) == ([rank, rows, 1], [rank, cols, 1]),
                false => (of_a, of_b) == ([cols, rank, stack], [rank, rows, stack]),
            };
            if !fits {
                return Err(missing("the adapter has another shape"));
            }
            if !(1..=MAX_RANK).contains(&rank) {
                return Err(Error::unsupported(format!("an adapter of rank {rank}")));
            }
            let delta = Delta {
                a: Narrow::new(&file, tensor)?,
                b: Narrow::new(&file, other)?,
                adapter: self.list.len(),
                rank,
                rows,
                gain: match alpha {
                    0.0 => 1.0,
                    alpha => alpha / rank as f32,
                },
                file: Arc::clone(&file),
            };
            match looked_up {
                true => tokens.push(delta),
                false => deltas.push((matrix.offset, delta)),
            }
        }
        if deltas.is_empty() && tokens.is_empty() {
            return Err(Error::format("the adapter changes nothing"));
        }
        // Only now, so that a file with a fault changes nothing.
        for (offset, delta) in deltas {
            self.deltas.entry(offset).or_default().push(delta);
        }
        self.tokens.extend(tokens);
        self.list.push(Adapter {
            path: PathBuf::new(),
            task,
            prompt_prefix,
            invocation,
            scale,
            file,
        });
        self.scales = self.list.iter().map(|adapter| adapter.scale).collect();
        Ok(())
    }
}
