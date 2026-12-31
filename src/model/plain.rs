//! Small models written tensor by tensor, and the plain math to check their
//! passes with. For the tests of models that `TinyModel` does not write:
//! encoders, T5 and decision models. And faults in the file of any model.

use std::sync::Arc;

use super::{
    Asked, Embedder, Layout, Marked, Media, Model, Pooling, Prompt, QuestionKind, Session,
    SessionConfig,
};
use crate::gguf::testing::Builder;
use crate::gguf::{Gguf, TensorInfo, Value, ValueType};
use crate::tensor::TensorType;
use crate::tensor::quant::dequantize_row;
pub use crate::testing::gelu_exact;
use crate::testing::{Rng, fitting, random_weights};

/// Tokens in the vocabulary of a small model.
pub const VOCAB: usize = 40;

/// A small model on its way into a file.
pub struct Small {
    pub builder: Builder,
    arch: &'static str,
    ty: TensorType,
    rng: Rng,
}

impl Small {
    /// Starts a model of `arch`, with weights of type `ty`.
    pub fn new(arch: &'static str, ty: TensorType, seed: u64) -> Small {
        let mut builder = Builder::new();
        let mut texts: Vec<String> = ["<unk>", "<s>", "</s>"].map(String::from).to_vec();
        texts.extend((texts.len()..VOCAB).map(|id| format!("\u{2581}w{id}")));
        let texts: Vec<&[u8]> = texts.iter().map(|text| text.as_bytes()).collect();
        let types: Vec<i32> = (0..VOCAB).map(|id| if id < 3 { 3 } else { 1 }).collect();
        builder
            .string("general.architecture", arch)
            .string("tokenizer.ggml.model", "llama")
            .strings("tokenizer.ggml.tokens", &texts)
            .f32s("tokenizer.ggml.scores", &[0.0; VOCAB])
            .i32s("tokenizer.ggml.token_type", &types);
        Small {
            builder,
            arch,
            ty,
            rng: Rng(seed),
        }
    }

    /// A number under the architecture's prefix.
    pub fn set(&mut self, key: &str, value: usize) {
        let key = format!("{}.{key}", self.arch);
        self.builder.u32(&key, value as u32);
    }

    /// The same for a float.
    pub fn set_f32(&mut self, key: &str, value: f32) {
        let key = format!("{}.{key}", self.arch);
        self.builder.f32(&key, value);
    }

    /// Random weights.
    pub fn matrix(&mut self, name: &str, rows: usize, cols: usize) {
        self.scaled(name, rows, cols, 1.5 / (cols as f32).sqrt());
    }

    /// Random weights up to `magnitude`.
    pub fn scaled(&mut self, name: &str, rows: usize, cols: usize, magnitude: f32) {
        let ty = fitting(self.ty, cols);
        let data = random_weights(&mut self.rng, ty, rows * cols, magnitude);
        let dims = [cols as u64, rows as u64];
        self.builder.weights(name, &dims, ty, data);
    }

    /// A linear map, with a bias if it has one.
    pub fn linear(&mut self, name: &str, rows: usize, cols: usize, bias: bool) {
        self.matrix(&format!("{name}.weight"), rows, cols);
        if bias {
            self.vector(&format!("{name}.bias"), rows, 0.0);
        }
    }

    /// Random floats around a number.
    pub fn vector(&mut self, name: &str, len: usize, around: f32) {
        let values = self.rng.floats(len, around - 0.3, around + 0.3);
        self.builder.tensor_f32(name, &[len as u64], &values);
    }

    /// The gains of a norm, with a bias if it has one.
    pub fn norm(&mut self, name: &str, len: usize, bias: bool) {
        self.vector(&format!("{name}.weight"), len, 1.0);
        if bias {
            self.vector(&format!("{name}.bias"), len, 0.0);
        }
    }

    /// One matrix per expert, in one tensor.
    pub fn stacked(&mut self, name: &str, count: usize, rows: usize, cols: usize) {
        let ty = fitting(self.ty, cols);
        let magnitude = 1.5 / (cols as f32).sqrt();
        let data = random_weights(&mut self.rng, ty, count * rows * cols, magnitude);
        let dims = [cols as u64, rows as u64, count as u64];
        self.builder.weights(name, &dims, ty, data);
    }

    /// The bytes of the file.
    pub fn build(&self) -> Vec<u8> {
        self.builder.build()
    }
}

/// A model's tensors by name, in double precision.
pub struct Plain<'a>(pub &'a Gguf);

impl Plain<'_> {
    pub fn info(&self, name: &str) -> &TensorInfo {
        let found = self.0.tensor(name);
        found.unwrap_or_else(|| panic!("no tensor {name}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.0.tensor(name).is_some()
    }

    /// All of a tensor.
    pub fn tensor(&self, name: &str) -> Vec<f64> {
        let info = self.info(name);
        let ty = info.ty.expect("a type there is");
        let data = self.0.tensor_data(info);
        let (cols, row_bytes) = (info.cols(), info.size / info.rows().max(1));
        let mut out = Vec::with_capacity(info.n_elements());
        let mut row = vec![0.0f32; cols];
        for bytes in data.chunks_exact(row_bytes) {
            dequantize_row(ty, bytes, &mut row);
            out.extend(row.iter().map(|v| *v as f64));
        }
        out
    }

    /// Row `row` of a matrix.
    pub fn row(&self, name: &str, row: usize) -> Vec<f64> {
        let cols = self.info(name).cols();
        self.tensor(name)[row * cols..(row + 1) * cols].to_vec()
    }

    /// The vector `x` times the matrix of a linear map, plus its bias.
    pub fn apply(&self, name: &str, x: &[f64]) -> Vec<f64> {
        let weights = self.tensor(&format!("{name}.weight"));
        let mut out = product(&weights, x);
        let bias = format!("{name}.bias");
        if self.has(&bias) {
            add(&mut out, &self.tensor(&bias));
        }
        out
    }

    /// LayerNorm, with what was learned.
    pub fn layer_norm(&self, name: &str, x: &[f64], eps: f64) -> Vec<f64> {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let centered: Vec<f64> = x
            .iter()
            .map(|v| (v - mean) / (variance + eps).sqrt())
            .collect();
        self.learned(name, centered)
    }

    /// RMS norm, with what was learned.
    pub fn rms_norm(&self, name: &str, x: &[f64], eps: f64) -> Vec<f64> {
        let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let scaled = x.iter().map(|v| v / (mean + eps).sqrt()).collect();
        self.learned(name, scaled)
    }

    fn learned(&self, name: &str, mut x: Vec<f64>) -> Vec<f64> {
        let gain = self.tensor(&format!("{name}.weight"));
        x.iter_mut().zip(&gain).for_each(|(v, gain)| *v *= gain);
        let bias = format!("{name}.bias");
        if self.has(&bias) {
            add(&mut x, &self.tensor(&bias));
        }
        x
    }
}

/// `x += other`.
pub fn add(x: &mut [f64], other: &[f64]) {
    assert_eq!(x.len(), other.len());
    x.iter_mut().zip(other).for_each(|(a, b)| *a += b);
}

/// A matrix, row after row, times a vector.
pub fn product(matrix: &[f64], x: &[f64]) -> Vec<f64> {
    matrix.chunks(x.len()).map(|row| dot(row, x)).collect()
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub fn softmax(scores: &[f64]) -> Vec<f64> {
    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let powers: Vec<f64> = scores.iter().map(|score| (score - top).exp()).collect();
    let sum: f64 = powers.iter().sum();
    powers.iter().map(|power| power / sum).collect()
}

/// GELU by the approximation that models are trained with.
pub fn gelu(x: f64) -> f64 {
    let z = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
    0.5 * x * (1.0 + z.tanh())
}

/// Attention of `queries` to `keys`, with heads of `width` side by side.
/// `bias` is what a head adds to the score of a query for a key.
pub fn attend(
    queries: &[Vec<f64>],
    keys: &[Vec<f64>],
    values: &[Vec<f64>],
    width: usize,
    scale: f64,
    bias: impl Fn(usize, usize, usize) -> f64,
) -> Vec<Vec<f64>> {
    let attended = |(token, query): (usize, &Vec<f64>)| {
        let heads = query.len() / width;
        let one = |head: usize| {
            let part = head * width..(head + 1) * width;
            let score = |(index, key): (usize, &Vec<f64>)| {
                let score = dot(&query[part.clone()], &key[part.clone()]) * scale;
                score + bias(head, token, index)
            };
            let scores: Vec<f64> = keys.iter().enumerate().map(score).collect();
            let mut sum = vec![0.0; width];
            for (weight, value) in softmax(&scores).iter().zip(values) {
                for (sum, value) in sum.iter_mut().zip(&value[part.clone()]) {
                    *sum += weight * value;
                }
            }
            sum
        };
        (0..heads).flat_map(one).collect()
    };
    queries.iter().enumerate().map(attended).collect()
}

/// The shape of a small T5, and its math.
#[derive(Clone)]
pub struct T5Shape {
    pub d: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub ff: usize,
    pub gated: bool,
    /// Blocks that have biases of their own.
    pub distances: usize,
    pub eps: f64,
}

impl T5Shape {
    /// Writes a stack of blocks: the encoder `enc`, or the decoder `dec`.
    pub fn write(&self, file: &mut Small, stack: &str, layers: usize) {
        let (d, inner) = (self.d, self.heads * self.head_dim);
        file.norm(&format!("{stack}.output_norm"), d, false);
        for layer in 0..layers {
            let name = |part: &str| format!("{stack}.blk.{layer}.{part}");
            let attentions: &[&str] = match stack {
                "enc" => &["attn"],
                _ => &["attn", "cross_attn"],
            };
            for part in attentions {
                file.norm(&name(&format!("{part}_norm")), d, false);
                for matrix in ["q", "k", "v"] {
                    file.linear(&name(&format!("{part}_{matrix}")), inner, d, false);
                }
                file.linear(&name(&format!("{part}_o")), d, inner, false);
            }
            if layer < self.distances {
                file.scaled(&name("attn_rel_b.weight"), 32, self.heads, 1.0);
            }
            file.norm(&name("ffn_norm"), d, false);
            if self.gated {
                file.linear(&name("ffn_gate"), self.ff, d, false);
            }
            file.linear(&name("ffn_up"), self.ff, d, false);
            file.linear(&name("ffn_down"), d, self.ff, false);
        }
    }

    /// What a stack makes of `tokens`. The decoder looks back only, and at
    /// what the encoder put out.
    pub fn run(
        &self,
        file: &Plain<'_>,
        stack: &str,
        layers: usize,
        tokens: &[u32],
        encoded: Option<&[Vec<f64>]>,
    ) -> Vec<Vec<f64>> {
        let embedded = |&token: &u32| file.row("token_embd.weight", token as usize);
        let mut x: Vec<Vec<f64>> = tokens.iter().map(embedded).collect();
        for layer in 0..layers {
            let name = |part: &str| format!("{stack}.blk.{layer}.{part}");
            // Blocks without biases use the first one's.
            let from = if layer < self.distances { layer } else { 0 };
            let table = file.tensor(&format!("{stack}.blk.{from}.attn_rel_b.weight"));
            let bias = |head: usize, token: usize, key: usize| {
                if encoded.is_some() && key > token {
                    return f64::NEG_INFINITY;
                }
                let offset = key as f64 - token as f64;
                table[bucket(offset, encoded.is_none()) * self.heads + head]
            };
            let project = |part: &str, rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
                let one = |row: &Vec<f64>| file.apply(&name(part), row);
                rows.iter().map(one).collect()
            };
            let normed = |part: &str, x: &[Vec<f64>]| -> Vec<Vec<f64>> {
                let one = |row: &Vec<f64>| file.rms_norm(&name(part), row, self.eps);
                x.iter().map(one).collect()
            };
            let h = normed("attn_norm", &x);
            let (q, k, v) = (
                project("attn_q", &h),
                project("attn_k", &h),
                project("attn_v", &h),
            );
            let attended = attend(&q, &k, &v, self.head_dim, 1.0, bias);
            for (row, attended) in x.iter_mut().zip(&attended) {
                add(row, &file.apply(&name("attn_o"), attended));
            }
            if let Some(encoded) = encoded {
                let h = normed("cross_attn_norm", &x);
                let q = project("cross_attn_q", &h);
                let k = project("cross_attn_k", encoded);
                let v = project("cross_attn_v", encoded);
                let attended = attend(&q, &k, &v, self.head_dim, 1.0, |_, _, _| 0.0);
                for (row, attended) in x.iter_mut().zip(&attended) {
                    add(row, &file.apply(&name("cross_attn_o"), attended));
                }
            }
            for row in x.iter_mut() {
                let h = file.rms_norm(&name("ffn_norm"), row, self.eps);
                let up = file.apply(&name("ffn_up"), &h);
                let h: Vec<f64> = match self.gated {
                    true => {
                        let gate = file.apply(&name("ffn_gate"), &h);
                        gate.iter().zip(&up).map(|(g, u)| gelu(*g) * u).collect()
                    }
                    false => up.iter().map(|v| v.max(0.0)).collect(),
                };
                add(row, &file.apply(&name("ffn_down"), &h));
            }
        }
        x.iter()
            .map(|row| file.rms_norm(&format!("{stack}.output_norm"), row, self.eps))
            .collect()
    }
}

/// The bucket of a distance among 32. Half of them are exact distances, and
/// half share the distances up to 128 by their logarithm. Looking both ways,
/// there are 16 for each side.
fn bucket(offset: f64, both_ways: bool) -> usize {
    let (count, side) = match both_ways {
        true => (16.0, if offset > 0.0 { 16 } else { 0 }),
        false => (32.0, 0),
    };
    let (exact, distance): (f64, f64) = (count / 2.0, offset.abs());
    let bucket = match distance {
        near if near < exact => near,
        far => {
            let along = (far / exact).ln() / (128.0 / exact).ln();
            (exact + along * exact).floor().min(count - 1.0)
        }
    };
    side + bucket as usize
}

/// The largest difference, relative to the largest number expected.
pub fn relative_error(got: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let scale = expected.iter().fold(1e-9f64, |max, v| max.max(v.abs()));
    let pairs = got.iter().zip(expected);
    pairs.fold(0.0f64, |max, (g, e)| max.max((*g as f64 - e).abs())) / scale
}

/// Loads and runs copies of a model file that have one fault each: a number
/// or an element of a list is another one, or a tensor has another name, size
/// or number of dimensions. They are refused, or run as what they say they
/// are. Nothing panics.
pub fn damaged(bytes: &[u8]) {
    damaged_for(bytes, &run);
}

/// The same, run by something else.
pub fn damaged_for(bytes: &[u8], run: &dyn Fn(Arc<Model>)) {
    damaged_by(bytes, &|bytes| {
        if let Ok(model) = Model::from_bytes(bytes) {
            run(Arc::new(model));
        }
    });
}

/// The same for a file that `try_to_run` loads and runs.
pub fn damaged_by(bytes: &[u8], try_to_run: &dyn Fn(Vec<u8>)) {
    let file = Gguf::from_bytes(bytes.to_vec()).unwrap();
    // Where the value of an entry, or the dimensions of a tensor, follow its
    // name.
    let after = |name: &str| {
        let mut entry = (name.len() as u64).to_le_bytes().to_vec();
        entry.extend(name.as_bytes());
        let mut found = bytes.windows(entry.len());
        let at = found.position(|window| window == entry).unwrap();
        at + entry.len()
    };
    let patched = |at: usize, value: &[u8]| {
        let mut bytes = bytes.to_vec();
        bytes[at..at + value.len()].copy_from_slice(value);
        bytes
    };
    for (key, value) in file.entries() {
        // An entry's value follows its type.
        let at = after(key) + 4;
        match value {
            Value::U32(_) | Value::F32(_) => {
                for value in [0, 1, 2, 5, 1 << 16, u32::MAX] {
                    try_to_run(patched(at, &value.to_le_bytes()));
                }
            }
            Value::Array(array) if !key.starts_with("tokenizer.") => {
                let flags = array.elem_type() == ValueType::Bool;
                let size = if flags { 1 } else { 4 };
                for index in 0..array.len() {
                    let at = array.file_offset() + index * size;
                    for value in [0, 1, 5, 1 << 16, u32::MAX] {
                        try_to_run(patched(at, &value.to_le_bytes()[..size]));
                    }
                }
            }
            _ => {}
        }
    }
    for tensor in file.tensors() {
        let at = after(&tensor.name);
        // Another name, for a tensor that is not there.
        try_to_run(patched(at - 1, b"!"));
        for (index, &dim) in tensor.dims.iter().enumerate() {
            let at = at + 4 + index * 8;
            for dim in [0, 1, dim / 2, dim - 1] {
                try_to_run(patched(at, &(dim as u64).to_le_bytes()));
            }
        }
        // As many dimensions fewer as it has.
        try_to_run(patched(at, &0u32.to_le_bytes()));
    }
}

/// Runs a model, whatever it is.
fn run(model: Arc<Model>) {
    let tokens = [1, 2, 0, 0, 1, 0, 2, 2, 0];
    if model.is_encoder() || !model.config().causal && !model.is_decision() {
        if let Ok(mut embedder) = Embedder::with_pooling(model, 1, Pooling::Mean) {
            let _ = embedder.embed(&tokens);
        }
        return;
    }
    let config = SessionConfig {
        n_ctx: 64,
        threads: 1,
        batch: 5,
        ..Default::default()
    };
    let Ok(mut session) = Session::unchecked(Arc::clone(&model), config) else {
        return;
    };
    if model.is_decision() {
        // Whichever of these its head is for.
        let prompt = Prompt::from_tokens(tokens.to_vec());
        let kind = QuestionKind::Choice;
        let asked = Asked {
            kind,
            text: 6..9,
            options: vec![1..2, 3..5],
        };
        let marked = Marked {
            prompt: prompt.clone(),
            kind,
            marks: vec![2, 5],
        };
        let _ = session.decide(&prompt, &[asked]);
        let _ = session.decide_marked(&[marked]);
        let _ = session.decide_class(&prompt);
        return;
    }
    if model.attends_to_media() {
        let width = model.config().n_embd;
        if let Ok(media) = Media::new(vec![0.1; 3 * width], width, Layout::Line, 1) {
            let _ = session.encode_media(&media);
        }
    } else if model.decoder_start().is_some() {
        let _ = session.encode(&tokens);
    }
    let _ = session.eval(&tokens);
    session.truncate(4);
    session.shift(1, 2);
    let _ = session.eval(&tokens[..1]);
}
