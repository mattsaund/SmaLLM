//! LoRA adapters: what training changed in a model's weight matrices, kept
//! in a small file of its own.
//!
//! An adapter adds the product of two narrow matrices to a weight matrix, so
//! that `y = W x` becomes `y = W x + scale * B (A x)`. A has a few rows, its
//! rank, and B as many columns. The weights stay as they are in the model's
//! file, and the matrices of the adapter are read in place as well.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};
use crate::kernels::{Kernels, RowDot};
use crate::tensor::quant::dequantize_row;
use crate::tensor::{Family, TensorType};

use super::weights::Matrix;

/// The widest adapter there is room for while it is applied.
const MAX_RANK: usize = 512;

/// Matrices that do more than multiply their input: embeddings, which are
/// looked up, and what expands latent keys and values, which meets queries
/// instead.
const ELSEWHERE: [&str; 4] = ["_embd.", "attn_kv_b.", "attn_k_b.", "attn_v_b."];

/// The adapters of a model, by the matrix they belong to.
#[derive(Default)]
pub struct Adapters {
    /// By where the matrix starts in the model's file.
    deltas: HashMap<usize, Vec<Delta>>,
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

    /// The product of row `row` with `x`, which has `cols` elements.
    fn dot(&self, file: &Gguf, kernels: &Kernels, row: usize, x: &[f32]) -> f32 {
        assert!(row < self.rows && x.len() == self.cols);
        let data = match self.floats.is_empty() {
            true => file.mapping().as_slice()[self.offset..].as_ptr(),
            false => self.floats.as_ptr().cast(),
        };
        let RowDot::Float(dot) = kernels.row_dot(self.ty) else {
            unreachable!("quantized adapters are expanded");
        };
        // SAFETY: the row is below `rows`, which the tensor holds, and `x`
        // is as long as a row.
        unsafe { dot(data.add(row * self.row_bytes), x.as_ptr(), self.cols) }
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
        for (row, value) in between.iter_mut().enumerate() {
            *value = self.a.dot(&self.file, kernels, row, x);
        }
        for (row, value) in (first_row..).zip(out) {
            *value += self.scale * self.b.dot(&self.file, kernels, row, between);
        }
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
        let file = Arc::new(file);
        let mut deltas = Vec::new();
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
            if matrix.dims.len() > 2 || ELSEWHERE.iter().any(|part| name.contains(part)) {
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
            let fits = (delta.a.cols, delta.b.rows) == (matrix.cols(), matrix.rows())
                && delta.rank() == delta.b.cols;
            if !fits {
                return Err(missing("the adapter has another shape"));
            }
            if !(1..=MAX_RANK).contains(&delta.rank()) {
                return Err(Error::unsupported(format!(
                    "an adapter of rank {}",
                    delta.rank()
                )));
            }
            deltas.push((matrix.offset, delta));
        }
        // Only now, so that a file with a fault changes nothing.
        for (offset, delta) in deltas {
            self.deltas.entry(offset).or_default().push(delta);
        }
        self.scales.push(scale);
        Ok(())
    }
}
