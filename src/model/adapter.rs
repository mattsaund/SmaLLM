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
//! added to its embedding (jina-embeddings-v3).
//!
//! A control vector holds a direction for each block, which is added to the
//! block's output at every token.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};
use crate::kernels::Kernels;
use crate::tensor::quant::dequantize_row;
use crate::tensor::{Family, TensorType};

use super::encoder::ENCODERS;
use super::weights::Matrix;

/// The widest adapter there is room for while it is applied.
const MAX_RANK: usize = 512;

/// Matrices that do more than multiply their input: embeddings, which are
/// looked up, and what expands latent keys and values, which meets queries
/// instead.
const ELSEWHERE: [&str; 4] = ["_embd.", "attn_kv_b.", "attn_k_b.", "attn_v_b."];

/// The embeddings of the tokens, which an encoder's adapter may change. A
/// decoder's are often its output matrix as well.
const TOKENS: &str = "token_embd.weight";

/// The adapters and control vectors of a model.
#[derive(Default)]
pub struct Adapters {
    /// The adapters, by where the matrix they change starts in the model's
    /// file.
    deltas: HashMap<usize, Vec<Delta>>,
    /// The adapters of the token embeddings.
    tokens: Vec<Delta>,
    /// By block, what is added to its output. Empty for nothing.
    directions: Vec<Vec<f32>>,
    /// What each file was read with, for telling saved contexts apart.
    scales: Vec<f32>,
}

/// What one adapter adds to one matrix.
pub(super) struct Delta {
    file: Arc<Gguf>,
    /// From the input to the rank.
    a: Narrow,
    /// From the rank to the output.
    b: Narrow,
    scale: f32,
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

/// The bytes of `values`, as a row of floats is stored.
fn floats_as_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: every byte of a float is a byte, and the length is theirs.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

impl Narrow {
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

impl Delta {
    /// Elements of the product between the two matrices.
    pub fn rank(&self) -> usize {
        self.a.rows
    }

    /// Adds what the adapter makes of `x` to `out`, the outputs of the
    /// matrix from row `first_row` on.
    pub fn add(&self, kernels: &Kernels, x: &[f32], first_row: usize, out: &mut [f32]) {
        let mut between = [0.0f32; MAX_RANK];
        let between = &mut between[..self.rank()];
        self.a.multiply(&self.file, kernels, 0, x, between);
        between.iter_mut().for_each(|value| *value *= self.scale);
        let (file, b) = (&self.file, &self.b);
        b.multiply(file, kernels, first_row, between, out);
    }
}

impl Adapters {
    /// True when no adapter was loaded.
    pub fn is_empty(&self) -> bool {
        self.deltas.is_empty()
    }

    /// What to add to `matrix`.
    pub(super) fn of(&self, matrix: &Matrix) -> &[Delta] {
        self.deltas.get(&matrix.offset).map_or(&[], |list| list)
    }

    /// Adds to the embedding of `token` what adapters make of it.
    pub(super) fn embed(&self, kernels: &Kernels, token: usize, out: &mut [f32]) {
        for delta in &self.tokens {
            let mut between = [0.0f32; MAX_RANK];
            let between = &mut between[..delta.a.cols];
            delta.a.row(&delta.file, token, between);
            between.iter_mut().for_each(|value| *value *= delta.scale);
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
            let fits = tensor.ty == Some(TensorType::F32) && tensor.dims == [width];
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
        self.scales.push(scale);
        Ok(())
    }

    /// The scales of the files that were loaded, in order.
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// Adds the adapter at `path`, for the model in `model`, as strongly as
    /// `scale` says. 1 is as it was trained.
    pub fn load(&mut self, model: &Gguf, path: &Path, scale: f32) -> Result<()> {
        self.add(model, Gguf::open(path)?, scale)
    }

    /// [`load`](Self::load) from a parsed file.
    pub(super) fn add(&mut self, model: &Gguf, file: Gguf, scale: f32) -> Result<()> {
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
        if file.get("adapter.alora.invocation_tokens").is_some() {
            return Err(Error::unsupported(
                "adapters that a sequence of tokens turns on",
            ));
        }
        let alpha = file.get_f32("adapter.lora.alpha").unwrap_or(0.0);
        let encoder = ENCODERS.contains(&wanted);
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
            let looked_up = encoder && name == TOKENS;
            let elsewhere = ELSEWHERE.iter().any(|part| name.contains(part));
            if matrix.dims.len() > 2 || elsewhere && !looked_up {
                return Err(Error::unsupported(format!("an adapter of {name}")));
            }
            let delta = Delta {
                a: Narrow::new(&file, tensor)?,
                b: Narrow::new(&file, other)?,
                scale: match alpha {
                    0.0 => scale,
                    alpha => scale * alpha / other.cols().max(1) as f32,
                },
                file: Arc::clone(&file),
            };
            // The embeddings' matrices lie the other way around.
            let (rank, sizes) = match looked_up {
                true => (delta.a.cols, (delta.b.rows, delta.a.rows)),
                false => (delta.rank(), (delta.a.cols, delta.b.rows)),
            };
            if sizes != (matrix.cols(), matrix.rows()) || rank != delta.b.cols {
                return Err(missing("the adapter has another shape"));
            }
            if !(1..=MAX_RANK).contains(&rank) {
                return Err(Error::unsupported(format!("an adapter of rank {rank}")));
            }
            match looked_up {
                true => tokens.push(delta),
                false => deltas.push((matrix.offset, delta)),
            }
        }
        // Only now, so that a file with a fault changes nothing.
        for (offset, delta) in deltas {
            self.deltas.entry(offset).or_default().push(delta);
        }
        self.tokens.extend(tokens);
        self.scales.push(scale);
        Ok(())
    }
}
