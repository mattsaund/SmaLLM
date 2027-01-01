//! Forward pass tests on small synthetic models.
//!
//! The optimized pass is checked against `oracle`, a slow transcription of
//! the same math with no cache, no batching and no SIMD. Agreement with the
//! reference implementation on real models is checked by the golden tests
//! in `tests/`.

pub(super) mod adapters;
mod inputs;
mod kept;
mod media;
mod streams;
pub(in crate::model) mod unusual;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::diffuse::Diffuser;
use crate::error::Error;
use crate::gguf::Gguf;
use crate::kernels::{self, Kernels};
use crate::tensor::TensorType;
use crate::testing::{MIXTURES, Rng, TinyModel};
use kv::CHUNK_POSITIONS;

const ARCHS: [&str; 86] = [
    "llama",
    "qwen2",
    "qwen3",
    "aion",
    "qwen2moe",
    "qwen3moe",
    "gemma3",
    "gemma4",
    "lfm2",
    "lfm2moe",
    "lfm3",
    "quark",
    "granite",
    "granitemoe",
    "olmoe",
    "smollm3",
    "gemma2",
    "phi3",
    "gpt-oss",
    "phi2",
    "deepseek",
    "deepseek2",
    "rwkv6",
    "rwkv7",
    "gemma",
    "olmo",
    "olmo2",
    "exaone4",
    "mistral3",
    "glm4",
    "hunyuan-dense",
    "command-r",
    "cohere2",
    "stablelm",
    "gptneox",
    "gptj",
    "gpt2",
    "starcoder2",
    "nemotron",
    "arcee",
    "apertus",
    "qwen35",
    "qwen35moe",
    "qwen3next",
    "llama4",
    "afmoe",
    "spark2_5",
    "bitnet",
    "gemma3n",
    "refact",
    "bloom",
    "jais",
    "mpt",
    "deci",
    "domynedge",
    "muse-glimmer",
    "minicpm3",
    "plm",
    "talkie",
    "hunyuan_vl",
    "sensenova_u1",
    "kimi-linear",
    "bailingmoe3",
    "deepseek32",
    "glm-dsa",
    "mistral-large4",
    "dots3note",
    "minimax-m3",
    "arctic",
    "beam",
    "cohere2moe",
    "dbrx",
    "exaone-moe",
    "flint",
    "grok",
    "grovemoe",
    "kolibri1",
    "bienenelfe1",
    "laguna",
    "maion-coder",
    "maple",
    "mimo2",
    "muse-spark",
    "ergo",
    "smallthinker",
    "step35",
];

const QUANT_TYPES: [TensorType; 27] = [
    TensorType::Q4_0,
    TensorType::Q4_1,
    TensorType::Q5_0,
    TensorType::Q5_1,
    TensorType::Q8_0,
    TensorType::Iq4Nl,
    TensorType::Q2K,
    TensorType::Q3K,
    TensorType::Q4K,
    TensorType::Q5K,
    TensorType::Q6K,
    TensorType::Iq4Xs,
    TensorType::Iq3S,
    TensorType::Iq3Xxs,
    TensorType::Iq2S,
    TensorType::Iq2Xs,
    TensorType::Iq2Xxs,
    TensorType::Iq1M,
    TensorType::Iq1S,
    TensorType::Tq2_0,
    TensorType::Tq1_0,
    TensorType::Mxfp4,
    TensorType::Nvfp4,
    TensorType::Q1_0,
    TensorType::Q2_0,
    TensorType::Ptq1_0,
    TensorType::Pq2_0,
];

const PROMPT: [u32; 9] = [1, 5, 9, 12, 7, 30, 8, 8, 21];

/// A prompt long enough to fill a batch that decodes weight rows up front.
const LONG_PROMPT: [u32; 40] = [
    1, 5, 9, 12, 7, 30, 8, 8, 21, 3, 17, 4, 26, 11, 2, 19, 6, 23, 14, 29, 10, 1, 13, 27, 5, 18, 22,
    9, 31, 16, 7, 25, 20, 2, 28, 15, 12, 24, 6, 3,
];

fn load(spec: &TinyModel) -> Arc<Model> {
    Arc::new(Model::from_bytes(spec.build()).expect("the synthetic model loads"))
}

/// A session whose cache keeps keys and values exactly, so that it can be
/// held to the f64 oracle.
fn session(
    model: &Arc<Model>,
    threads: usize,
    batch: usize,
    kernels: Option<&'static Kernels>,
) -> Session {
    let config = SessionConfig {
        n_ctx: 2048,
        threads,
        batch,
        kernels,
        cache: CacheType::F32,
        ..Default::default()
    };
    Session::new(Arc::clone(model), config).unwrap()
}

/// The logits after evaluating `tokens` in a fresh session.
fn logits(model: &Arc<Model>, tokens: &[u32], threads: usize, batch: usize) -> Vec<f32> {
    let mut session = session(model, threads, batch, None);
    session.eval(tokens).unwrap();
    session.logits().to_vec()
}

/// Runs `check` on every item, on all of the machine's cores. For the tests
/// that take seconds, which are many minutes in an emulator.
fn on_every_core<T: Sync>(items: &[T], check: impl Fn(&T) + Sync) {
    let next = AtomicUsize::new(0);
    let cores = std::thread::available_parallelism().map_or(1, |cores| cores.get());
    std::thread::scope(|scope| {
        for _ in 0..cores.min(items.len()) {
            scope.spawn(|| {
                while let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) {
                    check(item);
                }
            });
        }
    });
}

/// Largest difference between two logit vectors, relative to their scale.
/// Tokens that are never an answer are minus infinity in both.
fn relative_error(got: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let finite = expected.iter().filter(|value| value.is_finite());
    let scale = finite.fold(1.0f64, |max, value| max.max(value.abs()));
    let worst = got
        .iter()
        .zip(expected)
        .filter(|(g, e)| **g as f64 != **e)
        .fold(0.0f64, |max, (g, e)| max.max((*g as f64 - e).abs()));
    worst / scale
}

/// A direct implementation of the model in f64.
mod oracle {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::ops::Range;

    use super::super::weights::{BesideWeights, ExpertNorm, Norm};
    use super::super::*;
    use crate::tensor::TensorType;
    use crate::tensor::quant::dequantize_row;

    /// Where rows stand where they are not where text would, for
    /// [`logits_placed`]: the rotary position of every row, four numbers
    /// each (M-RoPE), and rows of media that attend to each other both ways.
    /// Some rows may lean on some positions, by what is added to their scores.
    #[derive(Clone, Default)]
    pub struct Places {
        pub axes: Vec<[usize; 4]>,
        pub together: Vec<Range<usize>>,
        pub lean: Option<(Range<usize>, Range<usize>, f64)>,
    }

    thread_local! {
        /// The places of the rows that the oracle reads now.
        static PLACES: RefCell<Option<Places>> = const { RefCell::new(None) };
    }

    /// The rotary position of row `position`: the row's own along three
    /// axes and zero along the fourth, unless it was placed otherwise.
    fn axes_of(position: usize) -> [usize; 4] {
        let placed = PLACES.with(|places| {
            let places = places.borrow();
            places.as_ref()?.axes.get(position).copied()
        });
        placed.unwrap_or([position, position, position, 0])
    }

    /// What is added to the score that row `row` gives position `position`.
    fn lean_of(row: usize, position: usize) -> f64 {
        PLACES.with(|places| {
            let places = places.borrow();
            let lean = places.as_ref().and_then(|places| places.lean.as_ref());
            match lean {
                Some((rows, on, bias)) if rows.contains(&row) && on.contains(&position) => *bias,
                _ => 0.0,
            }
        })
    }

    /// One past the last row that row `position` sees: the next one, or the
    /// end of the media whose rows see each other.
    fn causal_end(position: usize) -> usize {
        let together = PLACES.with(|places| {
            let places = places.borrow();
            let mut ranges = places.as_ref()?.together.iter();
            ranges.find(|range| range.contains(&position)).cloned()
        });
        together.map_or(position + 1, |range| range.end)
    }

    /// [`logits`] of rows placed as `places` says.
    pub fn logits_placed(model: &Model, tokens: &[u32], places: Places) -> Vec<f64> {
        PLACES.with(|placed| *placed.borrow_mut() = Some(places));
        let logits = logits(model, tokens);
        PLACES.with(|placed| *placed.borrow_mut() = None);
        logits
    }

    /// What a file has beside a matrix of 8-bit floats: a factor for all of
    /// it, for each row, or for each run of rows. Row `row`'s, or 1.
    fn factor(model: &Model, matrix: &Matrix, row: usize) -> f64 {
        let file = model.gguf();
        let mut tensors = file.tensors().iter();
        let weights = tensors.find(|tensor| tensor.offset == matrix.offset);
        let name = &weights.expect("the matrix is there").name;
        match file.tensor(&name.replace(".weight", ".scale")) {
            Some(tensor) if matrix.ty == TensorType::F8E4M3 => {
                let factors = file.tensor_data(tensor).chunks_exact(4);
                let run = matrix.rows / factors.len();
                let factor = factors.clone().nth(row / run).unwrap();
                f64::from(f32::from_le_bytes(factor.try_into().unwrap()))
            }
            _ => 1.0,
        }
    }

    /// The row that a stored one stands for in a file whose weights are
    /// folded, by the definition: each weight is a sum over a block of the
    /// stored ones, with the signs of a Hadamard matrix, times a sign of its
    /// own. Rows of tensors that are not folded stay as they are.
    pub fn unfolded(file: &Gguf, name: &str, row: Vec<f64>) -> Vec<f64> {
        let key = |name: &str| format!("prism.hadamard.{name}");
        let Some(block) = file.get_usize(&key("block_size")) else {
            return row;
        };
        let listed = |list: &str| {
            let mut names = file.get_array(&key(list)).unwrap().strings();
            names.any(|own| own == name.as_bytes())
        };
        if !listed("weight_names") && !listed("inverse_weight_names") {
            return row;
        }
        let cols = row.len();
        let mut signs = vec![1.0; cols];
        if let Some(widths) = file.get_array(&key("sign_widths")) {
            let widths: Vec<usize> = (0..widths.len())
                .map(|i| widths.unsigned(i).unwrap() as usize)
                .collect();
            let own = widths.iter().position(|&width| width == cols).unwrap();
            let before: usize = widths[..own].iter().sum();
            let values = file.get_array(&key("sign_values")).unwrap();
            for (col, sign) in signs.iter_mut().enumerate() {
                *sign = values.number(before + col).unwrap();
            }
        }
        let weight = |col: usize| {
            let start = col / block * block;
            let entry = |k: usize| match (k & (col - start)).count_ones() % 2 {
                0 => row[start + k],
                _ => -row[start + k],
            };
            let sum: f64 = (0..block).map(entry).sum();
            sum / (block as f64).sqrt() * signs[col]
        };
        let weights: Vec<f64> = (0..cols).map(weight).collect();
        let grouped = file.get_bool(&key("gdn_v_grouped")).unwrap();
        if !grouped || !name.contains("ssm_out") {
            return weights;
        }
        // The heads of a delta net were side by side when they shared a key
        // head. Now the first of all key heads come first.
        let arch = file.get_str("general.architecture").unwrap();
        let number = |name: &str| file.get_usize(&format!("{arch}.ssm.{name}")).unwrap();
        let (values, keys) = (number("time_step_rank"), number("group_count"));
        let width = cols / values;
        let head = |own: usize| own % keys * (values / keys) + own / keys;
        (0..cols)
            .map(|col| weights[head(col / width) * width + col % width])
            .collect()
    }

    /// What a matrix was multiplied with: how many vectors, their sum and the sum
    /// of their squares.
    #[derive(Default)]
    pub struct Met {
        pub rows: u64,
        pub values: Vec<f64>,
        pub squares: Vec<f64>,
    }

    thread_local! {
        /// What every matrix was multiplied with, by its place in the file, while
        /// somebody wants to know.
        static MET: RefCell<Option<HashMap<usize, Met>>> = const { RefCell::new(None) };
    }

    /// What every matrix is multiplied with when all of `tokens` go through all of
    /// the layers, by its place in the file.
    pub fn inputs(model: &Model, tokens: &[u32]) -> HashMap<usize, Met> {
        MET.with(|met| *met.borrow_mut() = Some(HashMap::new()));
        match model.config().rwkv.is_some() {
            true => drop(rwkv_logits(model, tokens)),
            false => drop(states(model, tokens)),
        }
        MET.with(|met| met.borrow_mut().take()).unwrap()
    }

    /// Notes that the matrix whose first row is at `place` is multiplied with `x`.
    fn meet(place: usize, x: &[f64]) {
        MET.with(|met| {
            if let Some(met) = met.borrow_mut().as_mut() {
                let met = met.entry(place).or_default();
                met.rows += 1;
                met.values.resize(x.len(), 0.0);
                met.squares.resize(x.len(), 0.0);
                add(&mut met.values, x);
                let squares: Vec<f64> = x.iter().map(|value| value * value).collect();
                add(&mut met.squares, &squares);
            }
        });
    }

    /// Applies a linear map to one vector.
    fn apply(model: &Model, linear: &Linear, x: &[f64]) -> Vec<f64> {
        let matrix = &linear.matrix;
        meet(matrix.offset + linear.first_row * matrix.row_bytes, x);
        (0..linear.rows)
            .map(|r| {
                let row = row_of(model, &linear.matrix, linear.first_row + r);
                let dot: f64 = row.iter().zip(x).map(|(w, v)| w * v).sum();
                dot + linear.bias.as_ref().map_or(0.0, |bias| bias[r] as f64)
            })
            .collect()
    }

    /// Row `row` of a matrix.
    fn row_of(model: &Model, matrix: &Matrix, row: usize) -> Vec<f64> {
        let data = model.gguf().mapping().as_slice();
        let mut out = vec![0.0f32; matrix.cols];
        let start = matrix.offset + row * matrix.row_bytes;
        dequantize_row(matrix.ty, &data[start..start + matrix.row_bytes], &mut out);
        let factor = factor(model, matrix, row);
        let row = out.iter().map(|v| *v as f64 * factor).collect();
        let mut tensors = model.gguf().tensors().iter();
        let weights = tensors.find(|tensor| tensor.offset == matrix.offset);
        let name = &weights.expect("the matrix is there").name;
        unfolded(model.gguf(), name, row)
    }

    /// A whole tensor of the file.
    pub fn tensor(model: &Model, name: &str) -> Vec<f64> {
        let file = model.gguf();
        let info = file.tensor(name).expect("tensor exists");
        let mut out = vec![0.0f32; info.n_elements()];
        dequantize_row(info.ty.unwrap(), file.tensor_data(info), &mut out);
        let rows = out.chunks_exact(info.cols());
        rows.map(|row| row.iter().map(|v| *v as f64).collect())
            .flat_map(|row| unfolded(file, name, row))
            .collect()
    }

    fn rms_norm(x: &[f64], weight: Option<&[f32]>, eps: f32) -> Vec<f64> {
        let mean: f64 = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let scale = 1.0 / (mean + eps as f64).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, v)| v * scale * weight.map_or(1.0, |w| w[i] as f64))
            .collect()
    }

    /// LayerNorm or RMS norm, as the model has it, with what was learned.
    fn norm(x: &[f64], norm: &Norm, config: &Config) -> Vec<f64> {
        let eps = config.norm_eps as f64;
        let n = x.len() as f64;
        let mean = match config.layer_norm {
            true => x.iter().sum::<f64>() / n,
            false => 0.0,
        };
        let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let learned = |values: &[f32], i: usize, default: f64| {
            values.get(i).map_or(default, |value| *value as f64)
        };
        x.iter()
            .enumerate()
            .map(|(i, v)| {
                (v - mean) / (variance + eps).sqrt() * learned(&norm.gain, i, 1.0)
                    + learned(&norm.bias, i, 0.0)
            })
            .collect()
    }

    fn rotate(
        head: &mut [f64],
        position: usize,
        spec: &LayerSpec,
        config: &Config,
        factors: Option<&[f32]>,
    ) {
        let axes = axes_of(position);
        let n = spec.rope_dims;
        let mut scale = match spec.stretched {
            true => config.rope_attn_factor as f64,
            false => 1.0,
        };
        // YaRN as Hugging Face's transformers writes it: the correction
        // range, then a linear ramp between interpolated and extrapolated
        // frequencies.
        let ramp = config.yarn.filter(|_| spec.stretched).map(|yarn| {
            let correction_dim = |rotations: f32| {
                let context = yarn.original_context as f64;
                n as f64 * (context / (rotations as f64 * 2.0 * std::f64::consts::PI)).ln()
                    / (2.0 * (spec.rope_base as f64).ln())
            };
            let factor = 1.0 / spec.rope_scale as f64;
            scale *= yarn.attn_factor as f64 * (0.1 * factor.ln() + 1.0);
            let low = correction_dim(yarn.beta_fast).floor().max(0.0);
            let high = correction_dim(yarn.beta_slow).ceil().min(n as f64 - 1.0);
            let high = if low == high { high + 0.001 } else { high };
            (low, high, yarn.share as f64)
        });
        for i in 0..n / 2 {
            let frequency = (spec.rope_base as f64).powf(-2.0 * i as f64 / n as f64);
            let divisor = factors.map_or(1.0, |f| f[i] as f64);
            let extrapolation = frequency / divisor;
            let interpolation = extrapolation * spec.rope_scale as f64;
            let inv_freq = match ramp {
                Some((low, high, share)) => {
                    let linear = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                    let extrapolation_factor = (1.0 - linear) * share;
                    interpolation * (1.0 - extrapolation_factor)
                        + extrapolation * extrapolation_factor
                }
                None => interpolation,
            };
            // Each pair rotates by one of the four numbers of a position
            // (M-RoPE), or all by the first. Qwen3-VL's line and column take
            // turns, three pairs to a turn, and the time has the rest, as
            // Qwen's code turns them. Text and images are at zero along the
            // fourth, which only other sections use.
            let axis = config.rope_sections.map_or(0, |sections| {
                let at = i % sections.iter().sum::<usize>();
                if config.rope_interleaved {
                    let turn = (1..3).find(|&axis| at % 3 == axis && at < 3 * sections[axis]);
                    return turn.unwrap_or(0);
                }
                let mut end = 0;
                (0..4)
                    .find(|&axis| {
                        end += sections[axis];
                        at < end
                    })
                    .unwrap_or(3)
            });
            let angle = axes[axis] as f64 * inv_freq;
            let (a, b) = match config.rope {
                Rope::Pairs => (2 * i, 2 * i + 1),
                Rope::Halves => (i, i + n / 2),
            };
            let (x0, x1) = (head[a], head[b]);
            head[a] = (x0 * angle.cos() - x1 * angle.sin()) * scale;
            head[b] = (x0 * angle.sin() + x1 * angle.cos()) * scale;
        }
    }

    /// The rotary divisors of a layer. The tests' sessions hold 2048
    /// tokens, past every synthetic model's original context, so a
    /// LongRoPE model uses its long ones.
    fn factors_of<'a>(model: &'a Model, spec: &LayerSpec) -> Option<&'a [f32]> {
        let w = model.weights();
        let factors = match &w.rope_factors_long {
            Some(long) if 2048 > model.config().long_context_after => Some(long.as_slice()),
            _ => w.rope_factors.as_deref(),
        };
        factors.filter(|_| spec.rope_factors)
    }

    /// The gate's activation times the up projection.
    fn activate(gate: f64, up: f64, activation: Activation) -> f64 {
        match activation {
            Activation::Silu => gate / (1.0 + (-gate).exp()) * up,
            Activation::Gelu => {
                let z = (2.0 / std::f64::consts::PI).sqrt() * (gate + 0.044715 * gate.powi(3));
                0.5 * gate * (1.0 + z.tanh()) * up
            }
            // By the series of the error function, which a test's small
            // numbers are fine for.
            Activation::GeluExact => {
                let z = gate / std::f64::consts::SQRT_2;
                let (mut term, mut sum) = (z, z);
                for n in 1..200 {
                    term *= -z * z / n as f64;
                    sum += term / (2 * n + 1) as f64;
                }
                let erf = sum * 2.0 / std::f64::consts::PI.sqrt();
                0.5 * gate * (1.0 + erf) * up
            }
            Activation::GeluQuick => gate / (1.0 + (-1.702 * gate).exp()) * up,
            Activation::SwigluOai => {
                let (gate, up) = (gate.min(7.0), up.clamp(-7.0, 7.0));
                gate / (1.0 + (-1.702 * gate).exp()) * (up + 1.0)
            }
            Activation::SiluClamped {
                gate: cap,
                up: limit,
            } => {
                let limit = limit as f64;
                let (gate, up) = (gate.min(cap as f64), up.clamp(-limit, limit));
                gate / (1.0 + (-gate).exp()) * up
            }
            Activation::Situ { beta, linear } => {
                let (beta, linear) = (beta as f64, linear as f64);
                let up = if linear > 0.0 {
                    linear * (up / linear).tanh()
                } else {
                    up
                };
                beta * (gate / beta).tanh() / (1.0 + (-gate).exp()) * up
            }
            Activation::Relu => gate.max(0.0) * up,
            Activation::ReluSquared => gate.max(0.0).powi(2) * up,
            Activation::ReluSquaredCapped(_) => unreachable!("tested in tests/streams.rs"),
            Activation::Xielu {
                alpha_n,
                alpha_p,
                beta,
                eps,
            } => {
                let curve = if gate > 0.0 {
                    alpha_p as f64 * gate * gate
                } else {
                    (gate.min(eps as f64).exp() - 1.0 - gate) * alpha_n as f64
                };
                (curve + beta as f64 * gate) * up
            }
        }
    }

    /// A feed-forward network of layer `index`, gated or not.
    fn feed_forward(model: &Model, index: usize, w: &Dense, h: &[f64]) -> Vec<f64> {
        let c = model.config();
        let activation = c.layers[index].activation.unwrap_or(c.activation);
        feed_forward_biased(model, w, h, None, activation)
    }

    /// The same, with each projection's bias when it has one (gpt-oss
    /// experts).
    fn feed_forward_biased(
        model: &Model,
        w: &Dense,
        h: &[f64],
        biases: Option<[Vec<f64>; 3]>,
        activation: Activation,
    ) -> Vec<f64> {
        let add = |mut values: Vec<f64>, index: usize| {
            if let Some(biases) = &biases {
                values
                    .iter_mut()
                    .zip(&biases[index])
                    .for_each(|(v, b)| *v += b);
            }
            values
        };
        let up = add(apply(model, &w.up, h), 1);
        let mixed: Vec<f64> = match &w.gate {
            Some(gate) => add(apply(model, gate, h), 0)
                .iter()
                .zip(&up)
                .map(|(g, u)| activate(*g, *u, activation))
                .collect(),
            None => up.iter().map(|u| activate(*u, 1.0, activation)).collect(),
        };
        let mixed = match &w.sub_norm {
            Some(gain) => rms_norm(&mixed, Some(gain), model.config().norm_eps),
            None => mixed,
        };
        let mixed: Vec<f64> = match &w.divisors {
            Some(divisors) => mixed
                .iter()
                .zip(divisors)
                .map(|(v, d)| v / *d as f64)
                .collect(),
            None => mixed,
        };
        add(apply(model, &w.down, &mixed), 2)
    }

    /// The mixture of experts of layer `index`, following llama.cpp's routing
    /// step by step. The experts read `h`, and an early router reads `raw`,
    /// the block's input.
    fn mixture(model: &Model, index: usize, w: &Experts, h: &[f64], raw: &[f64]) -> Vec<f64> {
        let c = model.config();
        let spec = &c.layers[index];
        let mut routing = c.routing.expect("routing");
        routing.count = w.count();
        routing.used = spec.experts_used;
        let scores = apply(model, &w.router, if routing.early { raw } else { h });
        let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
        let softmax = |x: &[f64]| {
            let top = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = x.iter().map(|v| (v - top).exp()).collect();
            let sum: f64 = exps.iter().sum();
            exps.iter().map(|e| e / sum).collect::<Vec<f64>>()
        };
        let probs: Vec<f64> = match routing.gating {
            Gating::Softmax => softmax(&scores),
            Gating::Sigmoid => scores.iter().map(|&s| sigmoid(s)).collect(),
            Gating::SoftmaxChosen => scores.clone(),
            Gating::SqrtSoftplus => unreachable!("this oracle has no such model"),
        };
        let key = |e: usize| {
            let own = if routing.by_scores {
                scores[e]
            } else {
                probs[e]
            };
            own + w.choice_bias.as_ref().map_or(0.0, |b| b[e] as f64)
        };
        // Group-limited routing: groups are ranked by the sum of their two
        // best keys, and experts come from the best groups only.
        let mut allowed = vec![true; routing.count];
        if routing.groups > 1 {
            let size = routing.count / routing.groups;
            let mut ratings: Vec<(usize, f64)> = (0..routing.groups)
                .map(|group| {
                    let mut keys: Vec<f64> = (group * size..(group + 1) * size).map(key).collect();
                    keys.sort_by(|a, b| b.total_cmp(a));
                    (group, keys.iter().take(2).sum())
                })
                .collect();
            ratings.sort_by(|a, b| b.1.total_cmp(&a.1));
            allowed.fill(false);
            for &(group, _) in &ratings[..routing.groups_used] {
                allowed[group * size..(group + 1) * size].fill(true);
            }
        }
        let mut order: Vec<usize> = (0..routing.count).filter(|&e| allowed[e]).collect();
        order.sort_by(|&a, &b| key(b).total_cmp(&key(a)));
        let chosen = &order[..routing.used];
        let mut weights: Vec<f64> = chosen.iter().map(|&e| probs[e]).collect();
        if routing.gating == Gating::SoftmaxChosen {
            weights = softmax(&weights);
        }
        if routing.normalize {
            let sum = weights.iter().sum::<f64>().max(6.103515625e-5);
            weights.iter_mut().for_each(|w| *w /= sum);
        }
        weights.iter_mut().for_each(|w| *w *= routing.scale as f64);

        // The sum of the outputs of these experts for `h`.
        let run = |w: &Experts, chosen: &[(usize, f64)], h: &[f64]| {
            let mut out = vec![0.0; w.up.matrix.cols];
            for &(expert, weight) in chosen {
                let gate = w.gate.map(|gate| gate.expert(expert));
                let dense = Dense::plain(gate, w.up.expert(expert), w.down.expert(expert));
                let biases = w
                    .biases
                    .as_ref()
                    .map(|matrices| matrices.each_ref().map(|m| row_of(model, m, expert)));
                let (inner, outer) = match routing.weigh_inputs {
                    true => (weight, 1.0),
                    false => (1.0, weight),
                };
                let h: Vec<f64> = h.iter().map(|value| value * inner).collect();
                let activation = spec.expert_activation.unwrap_or(c.activation);
                let mut result = feed_forward_biased(model, &dense, &h, biases, activation);
                match &w.post_norm {
                    None => {}
                    Some(ExpertNorm::Shared(gain)) => {
                        result = gain_first(&result, gain, c.post_eps());
                    }
                    Some(ExpertNorm::Each(gains)) => {
                        let gain = row_of(model, gains, expert);
                        let gain: Vec<f32> = gain.iter().map(|gain| *gain as f32).collect();
                        result = rms_norm(&result, Some(&gain), c.norm_eps);
                    }
                }
                out.iter_mut()
                    .zip(result)
                    .for_each(|(o, r)| *o += outer * r);
            }
            out
        };
        let picked: Vec<(usize, f64)> = chosen.iter().copied().zip(weights).collect();
        let mut out = match &w.latent {
            None => run(w, &picked, h),
            Some(latent) => {
                let mut inner = apply(model, &latent.down, h);
                if let Some(gain) = &latent.norm {
                    inner = rms_norm(&inner, Some(gain), c.norm_eps);
                }
                let mut sum = run(w, &picked, &inner);
                if let Some(gain) = &latent.sum_norm {
                    sum = rms_norm(&sum, Some(gain), c.norm_eps);
                }
                apply(model, &latent.up, &sum)
            }
        };
        if let Some((shared, gate)) = &w.shared {
            let g = gate
                .as_ref()
                .map_or(1.0, |gate| sigmoid(apply(model, gate, h)[0]));
            let mut result = feed_forward(model, index, shared, h);
            if let Some(gain) = &w.shared_norm {
                result = rms_norm(&result, Some(gain), c.norm_eps);
            }
            let scale = routing.shared_scale as f64;
            for (o, r) in out.iter_mut().zip(result) {
                *o = (*o + g * r) * scale;
            }
        }
        // GroveMoE's chunk experts read the same, and stand for the experts
        // that were chosen.
        if let (Some(chunks), Some(shape)) = (&w.chunks, routing.chunks) {
            let part = |&(e, weight): &(usize, f64)| (e / shape.size, weight * shape.scale as f64);
            let picked: Vec<_> = picked.iter().map(part).collect();
            let second = run(chunks, &picked, h);
            add(&mut out, &second);
        }
        out
    }

    /// An RMS norm whose gains multiply what it reads.
    fn gain_first(x: &[f64], gain: &[f32], eps: f32) -> Vec<f64> {
        let scaled: Vec<f64> = x.iter().zip(gain).map(|(v, g)| v * *g as f64).collect();
        rms_norm(&scaled, None, eps)
    }

    /// Joins the output of half a block to the hidden state `x`.
    fn join(c: &Config, x: &mut [f64], update: &[f64], join: Option<&Join>) {
        let factor = |factor: &Factor, i: usize| match factor {
            Factor::One(value) => *value as f64,
            Factor::Each(values) => values[i] as f64,
        };
        for (i, (value, delta)) in x.iter_mut().zip(update).enumerate() {
            *value = match join {
                None => *value + c.residual_scale as f64 * delta,
                Some(join) => {
                    let shift = join.shift.get(i).map_or(0.0, |shift| *shift as f64);
                    factor(&join.stream, i) * *value + shift + factor(&join.branch, i) * delta
                }
            };
        }
    }

    fn add(x: &mut [f64], update: &[f64]) {
        x.iter_mut()
            .zip(update)
            .for_each(|(value, delta)| *value += delta);
    }

    /// Each layer's keys and values for every position, once computed. The
    /// rotated shared keys and the latents in latent attention.
    type Caches = [Option<(Vec<Vec<f64>>, Vec<Vec<f64>>)>];

    /// What an indexer chose last, for every position: the positions it sees
    /// in each key/value head, or in all of them.
    type Chosen = Option<Vec<Vec<Vec<usize>>>>;

    /// What a layer's indexer chooses for every position, from scratch. `from`
    /// has what its queries are made of. Tensors are read by name.
    fn choose(model: &Model, index: usize, inputs: &[Vec<f64>], from: &[Vec<f64>]) -> Chosen {
        let c = model.config();
        let (spec, shape) = (&c.layers[index], c.indexer.expect("an indexer"));
        let name = |part: &str| format!("blk.{index}.indexer.{part}");
        let has = |part: &str| model.gguf().tensor(&name(part)).is_some();
        let gains = |part: &str| -> Vec<f32> {
            let gains = tensor(model, &name(part));
            gains.iter().map(|gain| *gain as f32).collect()
        };
        let blocks = has("q_proj.weight");
        let (q_map, k_map) = match blocks {
            true => ("q_proj.weight", "k_proj.weight"),
            false => ("attn_q_b.weight", "attn_k.weight"),
        };
        let layer_norm = |x: &[f64], part: &str| -> Vec<f64> {
            let eps = if c.arch == "mistral-large4" {
                1e-5
            } else {
                1e-6
            };
            let (gain, bias) = (format!("{part}.weight"), format!("{part}.bias"));
            let (gain, bias) = (tensor(model, &name(&gain)), tensor(model, &name(&bias)));
            let normed = standardize(x, eps);
            let learned = gain.iter().zip(&bias);
            let each = normed.iter().zip(learned);
            each.map(|(v, (gain, bias))| v * gain + bias).collect()
        };
        // It rotates in its own way, but as far as the attention.
        let mut turned = c.clone();
        turned.rope = match c.arch.as_str() {
            "glm-dsa" | "mistral-large4" => Rope::Pairs,
            _ => Rope::Halves,
        };
        let turn = |x: &mut [f64], position: usize| {
            rotate(x, position, spec, &turned, factors_of(model, spec));
        };
        let keys: Vec<Vec<f64>> = inputs
            .iter()
            .enumerate()
            .map(|(position, h)| {
                let key = by_name(model, &name(k_map), h);
                let mut key = match blocks {
                    true => rms_norm(&key, Some(&gains("k_norm.weight")), c.norm_eps),
                    false => layer_norm(&key, "k_norm"),
                };
                turn(&mut key, position);
                key
            })
            .collect();
        let each = inputs.iter().zip(from).enumerate();
        let chosen = each.map(|(position, (h, from))| {
            let from = match !blocks && has("q_norm.weight") {
                true => layer_norm(from, "q_norm"),
                false => from.clone(),
            };
            let queries = by_name(model, &name(q_map), &from);
            let scores: Vec<Vec<f64>> = queries
                .chunks(shape.width)
                .enumerate()
                .map(|(head, query)| {
                    let mut query = query.to_vec();
                    if blocks {
                        query = rms_norm(&query, Some(&gains("q_norm.weight")), c.norm_eps);
                    }
                    turn(&mut query, position);
                    let growth = match has("ssmax.weight") {
                        true => {
                            let scale = tensor(model, &name("ssmax.weight"))[head];
                            let offset = tensor(model, &name("ssmax.bias"))[head];
                            scale * (position as f64 + 1.0).ln() + offset
                        }
                        false => 1.0,
                    };
                    let seen = keys[..=position].iter();
                    seen.map(|key| key.iter().zip(&query).map(|(k, q)| k * q * growth).sum())
                        .collect()
                })
                .collect();
            // Blocks by their best position, for each head of its own.
            if blocks {
                let each = scores.iter().map(|scores| {
                    let best = scores.chunks(2).map(|block| {
                        let best = block.iter().copied();
                        best.fold(f64::NEG_INFINITY, f64::max)
                    });
                    let mut best: Vec<f64> = best.collect();
                    *best.last_mut().expect("a block") = f64::INFINITY;
                    let best = ranked(&best, shape.top);
                    let seen = (0..=position).filter(|j| best.contains(&(j / 2)));
                    seen.collect()
                });
                return each.collect();
            }
            let weights = by_name(model, &name("proj.weight"), h);
            let sums: Vec<f64> = (0..=position)
                .map(|j| {
                    let heads = scores.iter().zip(&weights);
                    heads.map(|(s, w)| w * s[j].max(0.0)).sum()
                })
                .collect();
            vec![ranked(&sums, shape.top)]
        });
        Some(chosen.collect())
    }

    /// The places of the `top` best scores, in order. The earlier ones of
    /// those that are the same.
    fn ranked(scores: &[f64], top: usize) -> Vec<usize> {
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        order.truncate(top);
        order.sort();
        order
    }

    /// What a layer sees of the positions `first..end` from `position`, in
    /// key/value head `head`.
    fn seen(
        spec: &LayerSpec,
        chosen: &Chosen,
        (position, head): (usize, usize),
        (first, end): (usize, usize),
    ) -> Vec<usize> {
        match (spec.index, chosen) {
            (None, _) | (_, None) => (first..end).collect(),
            (_, Some(chosen)) => {
                let lists = &chosen[position];
                lists[head.min(lists.len() - 1)].clone()
            }
        }
    }

    /// Gemma 3n's blocks, on the embeddings `x`: the merged streams.
    fn streams(
        model: &Model,
        w: &Altup,
        x: &[Vec<f64>],
        per_layer: &[Vec<f64>],
        caches: &mut Caches,
    ) -> Vec<Vec<f64>> {
        let (c, eps) = (model.config(), model.config().norm_eps);
        let (n, per) = (w.streams(), c.per_layer_embd);
        let length = |row: &[f64]| row.iter().map(|v| v * v).sum::<f64>().sqrt();
        let as_long_as = |row: Vec<f64>, like: &[f64]| -> Vec<f64> {
            let scale = length(like) / length(&row);
            row.iter().map(|v| v * scale).collect()
        };
        let route = |layer: &AltupLayer, row: &[f64]| -> Vec<f64> {
            let normed = rms_norm(row, Some(&layer.router_norm), eps);
            let scaled: Vec<f64> = normed.iter().map(|v| v / c.n_embd as f64).collect();
            apply(model, &layer.router, &scaled)
                .iter()
                .map(|v| v.tanh())
                .collect()
        };
        // streams[stream][position]
        let mut streams = vec![x.to_vec()];
        for linear in &w.proj {
            let project = |row: &Vec<f64>| as_long_as(apply(model, linear, row), row);
            streams.push(x.iter().map(project).collect());
        }
        for (index, (layer, extra)) in model.weights().layers.iter().zip(&w.layers).enumerate() {
            let mut predictions = streams.clone();
            for position in 0..x.len() {
                let modes = route(extra, &streams[0][position]);
                let coefs = apply(model, &extra.predict, &modes);
                for stream in 0..n {
                    for other in 0..n {
                        let coef = coefs[stream * n + other];
                        let from: Vec<f64> =
                            streams[other][position].iter().map(|v| v * coef).collect();
                        add(&mut predictions[stream][position], &from);
                    }
                }
            }
            let attn_norm = layer.attn_norm.as_ref().unwrap();
            let inputs: Vec<Vec<f64>> = predictions[0]
                .iter()
                .map(|row| norm(row, attn_norm, c))
                .collect();
            let MixerWeights::Attention(weights) = &layer.mixer else {
                panic!("an attention block");
            };
            let attended = attention(model, index, weights, &inputs, caches, &mut None);
            for position in 0..x.len() {
                let mut block = predictions[0][position].clone();
                let update = rms_norm(&attended[position], layer.attn_post_norm.as_deref(), eps);
                add(&mut block, &update);
                let low = apply(model, &extra.laurel_l, &inputs[position]);
                let up = apply(model, &extra.laurel_r, &low);
                add(&mut block, &rms_norm(&up, Some(&extra.laurel_norm), eps));
                add(&mut block, &inputs[position]);
                block.iter_mut().for_each(|v| *v /= 2f64.sqrt());

                let h = norm(&block, layer.ffn_norm.as_ref().unwrap(), c);
                let FeedForward::Dense(dense) = &layer.ffn else {
                    panic!("a gated network");
                };
                let mut gate = apply(model, dense.gate.as_ref().unwrap(), &h);
                let spread = c.layers[index].sparsity as f64;
                if spread > 0.0 {
                    let count = gate.len() as f64;
                    let mean = gate.iter().sum::<f64>() / count;
                    let squares: f64 = gate.iter().map(|g| (g - mean).powi(2)).sum();
                    let bar = mean + spread * (squares / (count - 1.0)).sqrt();
                    gate.iter_mut().for_each(|g| *g = (*g - bar).max(0.0));
                }
                let mixed: Vec<f64> = gate
                    .iter()
                    .zip(apply(model, &dense.up, &h))
                    .map(|(g, u)| activate(*g, u, Activation::Gelu))
                    .collect();
                let update = apply(model, &dense.down, &mixed);
                add(
                    &mut block,
                    &rms_norm(&update, layer.ffn_post_norm.as_deref(), eps),
                );

                let coefs = apply(model, &extra.correct, &route(extra, &block));
                let old = predictions[0][position].clone();
                for stream in 0..n {
                    let predicted = &predictions[stream][position];
                    streams[stream][position] = predicted
                        .iter()
                        .zip(block.iter().zip(&old))
                        .map(|(p, (new, old))| p + (new - old) * (coefs[stream] + 1.0))
                        .collect();
                }
                let plw = layer.per_layer.as_ref().unwrap();
                let scaled: Vec<f64> = streams[0][position]
                    .iter()
                    .zip(&extra.correct_scale)
                    .map(|(v, s)| v * *s as f64)
                    .collect();
                let gated: Vec<f64> = apply(model, &plw.gate, &scaled)
                    .iter()
                    .zip(&per_layer[position][index * per..(index + 1) * per])
                    .map(|(g, input)| activate(*g, *input, Activation::Gelu))
                    .collect();
                let update = apply(model, &plw.proj, &gated);
                let update = rms_norm(&update, Some(&plw.post_norm), eps);
                for stream in &mut streams[1..] {
                    add(&mut stream[position], &update);
                }
            }
        }
        (0..x.len())
            .map(|position| {
                let mut merged = streams[0][position].clone();
                for (linear, stream) in w.unembed.iter().zip(&streams[1..]) {
                    let back = apply(model, linear, &stream[position]);
                    add(&mut merged, &as_long_as(back, &streams[0][position]));
                }
                merged.iter().map(|v| v / n as f64).collect()
            })
            .collect()
    }

    /// Kimi's delta attention over every position, from scratch: the matrix
    /// of every head as the paper writes it, with keys along its rows.
    fn kimi_delta(
        model: &Model,
        index: usize,
        shape: DeltaNet,
        decay: Decay,
        inputs: &[Vec<f64>],
    ) -> Vec<Vec<f64>> {
        let eps = model.config().norm_eps;
        let name = |part: &str| format!("blk.{index}.{part}");
        let has = |part: &str| model.gguf().tensor(&name(part)).is_some();
        let get = |part: &str| tensor(model, &name(part));
        let map = |part: &str, x: &[f64]| by_name(model, &name(part), x);
        let (n, heads, taps) = (shape.width, shape.heads, shape.conv_kernel);
        // The convolved queries, keys or values of every position.
        let convolved = |part: &str| -> Vec<Vec<f64>> {
            let projection = format!("attn_{part}.weight");
            let kernel = get(&format!("ssm_conv1d_{part}.weight"));
            let projected: Vec<Vec<f64>> = inputs.iter().map(|h| map(&projection, h)).collect();
            let at = |position: usize, channel: usize| -> f64 {
                let sum: f64 = (0..taps)
                    .filter(|tap| position + tap + 1 >= taps)
                    .map(|tap| {
                        kernel[channel * taps + tap] * projected[position + tap + 1 - taps][channel]
                    })
                    .sum();
                sum * sigmoid(sum)
            };
            (0..inputs.len())
                .map(|position| {
                    (0..heads * n)
                        .map(|channel| at(position, channel))
                        .collect()
                })
                .collect()
        };
        let (q, k, v) = (convolved("q"), convolved("k"), convolved("v"));
        // One map, or two in turn.
        let factored = |part: &str, h: &[f64]| -> Vec<f64> {
            let first = map(&format!("{part}_a.weight"), h);
            let second = format!("{part}_b.weight");
            if has(&second) {
                map(&second, &first)
            } else {
                first
            }
        };
        let (bias, rates) = (get("ssm_dt.bias"), get("ssm_a"));
        let gain: Vec<f32> = get("ssm_norm.weight").iter().map(|v| *v as f32).collect();
        let unit = |part: &[f64]| -> Vec<f64> {
            let squares = part.iter().map(|v| v * v).sum::<f64>();
            let length = (squares + shape.unit_eps as f64).sqrt();
            part.iter().map(|v| v / length).collect()
        };
        let mut states = vec![vec![0.0f64; n * n]; heads];
        (0..inputs.len())
            .map(|position| {
                let h = &inputs[position];
                let (f, g) = (factored("ssm_f", h), factored("ssm_g", h));
                let betas = map("ssm_beta.weight", h);
                let mut gated = Vec::new();
                for (head, state) in states.iter_mut().enumerate() {
                    let own = head * n..(head + 1) * n;
                    let (q, k) = (
                        unit(&q[position][own.clone()]),
                        unit(&k[position][own.clone()]),
                    );
                    let v = &v[position][own.clone()];
                    for (key, row) in state.chunks_mut(n).enumerate() {
                        let x = f[head * n + key] + bias[head * n + key];
                        let log = match decay {
                            Decay::Softplus => rates[head] * x.exp().ln_1p(),
                            Decay::Bounded(bound) => bound as f64 * sigmoid(rates[head] * x),
                            Decay::Inside => unreachable!("tested in tests/streams.rs"),
                        };
                        row.iter_mut().for_each(|s| *s *= log.exp());
                    }
                    let read = |state: &[f64], with: &[f64], value: usize| -> f64 {
                        (0..n).map(|key| state[key * n + value] * with[key]).sum()
                    };
                    let mut y = vec![0.0; n];
                    for value in 0..n {
                        let wrong = v[value] - read(state, &k, value);
                        for key in 0..n {
                            state[key * n + value] += sigmoid(betas[head]) * wrong * k[key];
                        }
                        y[value] = read(state, &q, value) / (n as f64).sqrt();
                    }
                    let y = rms_norm(&y, Some(&gain), eps);
                    gated.extend(y.iter().zip(&g[own]).map(|(y, g)| y * sigmoid(*g)));
                }
                map("attn_output.weight", &gated)
            })
            .collect()
    }

    /// A delta net over every position, from scratch. A gated one has the
    /// matrix of every head with keys along its columns.
    fn delta_net(model: &Model, index: usize, inputs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let c = model.config();
        let Mixer::DeltaNet(shape) = c.layers[index].mixer else {
            panic!("a delta net");
        };
        if let DeltaKind::Kimi { decay } = shape.kind {
            return kimi_delta(model, index, shape, decay, inputs);
        }
        let name = |part: &str| format!("blk.{index}.{part}");
        let get = |part: &str| tensor(model, &name(part));
        let each = |part: &str| -> Vec<Vec<f64>> {
            inputs
                .iter()
                .map(|h| by_name(model, &name(part), h))
                .collect()
        };
        let (n, heads, channels) = (shape.width, shape.heads, shape.conv_channels());
        let taps = shape.conv_kernel;
        let (qkv, z) = (each("attn_qkv.weight"), each("attn_gate.weight"));
        // Per head: the betas and alphas of every position.
        let (betas, alphas): (Vec<Vec<f64>>, Vec<Vec<f64>>) = if shape.grouped {
            let per = heads / shape.key_heads;
            let pick = |row: &Vec<f64>, second: usize| -> Vec<f64> {
                (0..heads)
                    .map(|head| row[head / per * 2 * per + second * per + head % per])
                    .collect()
            };
            let both = each("ssm_ba.weight");
            (
                both.iter().map(|row| pick(row, 0)).collect(),
                both.iter().map(|row| pick(row, 1)).collect(),
            )
        } else {
            (each("ssm_beta.weight"), each("ssm_alpha.weight"))
        };
        let (conv, bias, rates) = (get("ssm_conv1d.weight"), get("ssm_dt.bias"), get("ssm_a"));
        let gain = get("ssm_norm.weight");
        let gain: Vec<f32> = gain.iter().map(|v| *v as f32).collect();
        let mut states = vec![vec![0.0f64; n * n]; heads];
        let key_dim = shape.key_heads * n;
        (0..inputs.len())
            .map(|position| {
                let signal: Vec<f64> = (0..channels)
                    .map(|channel| {
                        let sum: f64 = (0..taps)
                            .filter(|tap| position + tap + 1 >= taps)
                            .map(|tap| {
                                conv[channel * taps + tap] * qkv[position + tap + 1 - taps][channel]
                            })
                            .sum();
                        sum / (1.0 + (-sum).exp())
                    })
                    .collect();
                let unit = |part: &[f64]| -> Vec<f64> {
                    let length = part.iter().map(|v| v * v).sum::<f64>() + c.norm_eps as f64;
                    part.iter().map(|v| v / length.sqrt()).collect()
                };
                let mut gated = Vec::new();
                for (head, state) in states.iter_mut().enumerate() {
                    let at = shape.key_head(head) * n;
                    let q = unit(&signal[at..at + n]);
                    let k = unit(&signal[key_dim + at..key_dim + at + n]);
                    let v = &signal[2 * key_dim + head * n..][..n];
                    let alpha = (alphas[position][head] + bias[head]).exp().ln_1p();
                    let decay = (rates[head] * alpha).exp();
                    let beta = 1.0 / (1.0 + (-betas[position][head]).exp());
                    let mut y = vec![0.0; n];
                    for value in 0..n {
                        let row = &mut state[value * n..(value + 1) * n];
                        row.iter_mut().for_each(|s| *s *= decay);
                        let known: f64 = row.iter().zip(&k).map(|(s, k)| s * k).sum();
                        let gain = beta * (v[value] - known);
                        row.iter_mut().zip(&k).for_each(|(s, k)| *s += gain * k);
                        let read: f64 = row.iter().zip(&q).map(|(s, q)| s * q).sum();
                        y[value] = read / (n as f64).sqrt();
                    }
                    let y = rms_norm(&y, Some(&gain), c.norm_eps);
                    let z = &z[position][head * n..(head + 1) * n];
                    gated.extend(y.iter().zip(z).map(|(y, z)| y * z / (1.0 + (-z).exp())));
                }
                by_name(model, &name("ssm_out.weight"), &gated)
            })
            .collect()
    }

    /// A norm of queries or of keys, part by part of all heads' elements.
    fn qk_norm(row: &[f64], norm: &HeadNorm, eps: f32) -> Vec<f64> {
        let mut out = Vec::new();
        for part in row.chunks(norm.width) {
            let unit = match norm.layer_eps {
                Some(eps) => standardize(part, eps as f64),
                None => rms_norm(part, None, eps),
            };
            for value in unit {
                let at = out.len() % norm.gain.len();
                let bias = norm.bias.get(at).map_or(0.0, |bias| *bias as f64);
                out.push(value * norm.gain[at] as f64 + bias);
            }
        }
        out
    }

    /// The slope of a head's bias by distance, as the paper gives them: a
    /// geometric sequence for a power of two of heads, and for other numbers
    /// the next smaller one's, then every other one of the next larger one's.
    fn slope(head: usize, heads: usize, steepest: f64) -> f64 {
        let smaller = 1 << heads.ilog2();
        match head < smaller {
            true => 2f64.powf(-steepest * (head + 1) as f64 / smaller as f64),
            false => slope(2 * (head - smaller), 2 * smaller, steepest),
        }
    }

    /// Attention over every position of a layer, from scratch.
    fn attention(
        model: &Model,
        index: usize,
        a: &AttentionWeights,
        inputs: &[Vec<f64>],
        caches: &mut Caches,
        chosen: &mut Chosen,
    ) -> Vec<Vec<f64>> {
        let c = model.config();
        let spec = &c.layers[index];
        let (hd, vd) = (spec.head_dim, spec.value_width());
        if spec.own_index(index).is_some() {
            *chosen = choose(model, index, inputs, inputs);
        }
        let factors = factors_of(model, spec);
        let clamp = |values: &mut Vec<f64>| {
            if c.clamp_qkv > 0.0 {
                let limit = c.clamp_qkv as f64;
                values.iter_mut().for_each(|v| *v = v.clamp(-limit, limit));
            }
        };
        let prepare = |mut row: Vec<f64>, norm: &Option<HeadNorm>, position: usize| {
            clamp(&mut row);
            if let Some(norm) = norm.as_ref().filter(|_| !c.norm_after_rotation) {
                row = qk_norm(&row, norm, c.norm_eps);
            }
            for head in row.chunks_exact_mut(hd) {
                rotate(head, position, spec, c, factors);
            }
            if let Some(norm) = norm.as_ref().filter(|_| c.norm_after_rotation) {
                row = qk_norm(&row, norm, c.norm_eps);
            }
            row
        };
        if let Some((wk, wv)) = &a.kv {
            let mut keys = Vec::new();
            let mut values = Vec::new();
            for (position, h) in inputs.iter().enumerate() {
                let k = apply(model, wk, h);
                let mut v = match wv {
                    Some(wv) => apply(model, wv, h),
                    None => k.clone(),
                };
                let k = prepare(k, &a.k_norm, position);
                clamp(&mut v);
                if c.value_norm {
                    for head in v.chunks_exact_mut(vd) {
                        head.copy_from_slice(&rms_norm(head, None, c.norm_eps));
                    }
                }
                // Quark: each head takes parts of the first block's values.
                if c.first_values && index > 0 {
                    let first = &caches[0].as_ref().expect("the first block ran").1[position];
                    let stored =
                        |part: &str| tensor(model, &format!("blk.{index}.attn_value_res_{part}"));
                    let width = c.n_embd as f64;
                    let (map, always) = (stored("z.weight"), stored("lambda.weight"));
                    let z: Vec<f64> = map
                        .chunks(c.n_embd)
                        .map(|row| {
                            row.iter().zip(h).map(|(a, b)| a * b).sum::<f64>() / width.sqrt()
                        })
                        .collect();
                    let (heads, others) = (spec.n_head_kv, first.len() / vd);
                    for (g, value) in v.chunks_exact_mut(vd).enumerate() {
                        let gate = 2.0 / (1.0 + (-z[g]).exp());
                        value.iter_mut().for_each(|value| *value *= gate);
                        for (other, first) in first.chunks_exact(vd).enumerate() {
                            let at = g * others + other;
                            let part = z[heads + at].tanh() + always[at];
                            value
                                .iter_mut()
                                .zip(first)
                                .for_each(|(v, x)| *v += part * x);
                        }
                    }
                }
                keys.push(k);
                values.push(v);
            }
            caches[index] = Some((keys, values));
        }
        let (keys, values) = caches[spec.kv_source.unwrap_or(index)]
            .as_ref()
            .expect("the source layer ran first");
        let group = spec.n_head / spec.n_head_kv;
        inputs
            .iter()
            .enumerate()
            .map(|(position, h)| {
                // Queries may come with a gate for every output.
                let both = apply(model, &a.q, h);
                let (queries, own_gates): (Vec<f64>, Vec<f64>) = if both.len() > spec.q_dim() {
                    let part = |offset: usize| {
                        both.chunks(2 * hd)
                            .flat_map(|head| head[offset..offset + hd].to_vec())
                            .collect()
                    };
                    (part(0), part(hd))
                } else {
                    (both, Vec::new())
                };
                let mut q = prepare(queries, &a.q_norm, position);
                let grows = |t: &Temperature| !t.unrotated || spec.rope_dims == 0;
                if let Some(temperature) = c.temperature.filter(grows) {
                    let steps =
                        (position as f64 + temperature.offset as f64) / temperature.floor as f64;
                    let rate = temperature.scale as f64;
                    let scale = match temperature.power {
                        true => (1.0 + steps).powf(rate),
                        false => 1.0 + rate * (1.0 + steps.floor()).ln(),
                    };
                    q.iter_mut().for_each(|value| *value *= scale);
                }
                let last = causal_end(position);
                let (first, end) = match (c.causal, spec.window) {
                    (true, 0) => (0, last),
                    (true, window) if c.chunked => (position / window * window, last),
                    (true, window) => ((position + 1).saturating_sub(window), last),
                    (false, 0) => (0, inputs.len()),
                    (false, window) => (
                        position.saturating_sub(window / 2),
                        (position + window / 2 + 1).min(inputs.len()),
                    ),
                };
                let gates = a.gate.as_ref().map(|gate| apply(model, gate, h));
                // Gates go through a sigmoid or a softplus.
                let open = |gate: f64| match c.softplus_gates as f64 {
                    0.0 => 1.0 / (1.0 + (-gate).exp()),
                    sharpness => (1.0 + (sharpness * gate).exp()).ln() / sharpness,
                };
                let mut attended = vec![0.0f64; spec.out_dim()];
                for head in 0..spec.n_head {
                    let (kv_head, value_head) = (head / group * hd, head / group * vd);
                    let q = &q[head * hd..(head + 1) * hd];
                    let slope = match c.alibi > 0.0 {
                        true => slope(head, spec.n_head, c.alibi as f64),
                        false => 0.0,
                    };
                    let seen = seen(spec, chosen, (position, head / group), (first, end));
                    let scores: Vec<f64> = seen
                        .iter()
                        .map(|&j| {
                            let k = &keys[j][kv_head..kv_head + hd];
                            let score = q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>()
                                * spec.attention_scale as f64;
                            let score = match c.attention_softcap as f64 {
                                0.0 => score,
                                cap => cap * (score / cap).tanh(),
                            };
                            score - slope * position.abs_diff(j) as f64 + lean_of(position, j)
                        })
                        .collect();
                    // A sink counts in the softmax's total as one more
                    // score, with no value.
                    let sink = a.sinks.as_ref().map(|sinks| sinks[head] as f64);
                    let max = scores
                        .iter()
                        .chain(&sink)
                        .cloned()
                        .fold(f64::NEG_INFINITY, f64::max);
                    let total: f64 = scores.iter().chain(&sink).map(|s| (s - max).exp()).sum();
                    let gate = gates
                        .as_ref()
                        .filter(|gates| gates.len() == spec.n_head)
                        .map_or(1.0, |g| open(g[head]));
                    let own = &mut attended[head * vd..(head + 1) * vd];
                    for (&j, score) in seen.iter().zip(&scores) {
                        let weight = (score - max).exp() / total;
                        let v = &values[j][value_head..value_head + vd];
                        for (out, value) in own.iter_mut().zip(v) {
                            *out += weight * value;
                        }
                    }
                    if c.unit_heads {
                        own.copy_from_slice(&rms_norm(own, None, c.norm_eps));
                    }
                    own.iter_mut().for_each(|value| *value *= gate);
                }
                let each = gates.filter(|gates| gates.len() == spec.out_dim());
                for (value, gate) in attended.iter_mut().zip(&each.unwrap_or(own_gates)) {
                    *value *= open(*gate);
                }
                if let Some(gain) = &a.sub_norm {
                    attended = rms_norm(&attended, Some(gain), c.norm_eps);
                }
                apply(model, &a.out, &attended)
            })
            .collect()
    }

    /// A matrix of the file as `rows` vectors of `cols`, applied to `x`.
    fn product(matrix: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
        assert_eq!(matrix.len(), rows * cols);
        matrix
            .chunks_exact(cols)
            .map(|row| row.iter().zip(x).map(|(w, v)| w * v).sum())
            .collect()
    }

    /// Latent attention over every position of a layer, from scratch and
    /// the way the paper writes it: each head rebuilds its keys and values
    /// from the latent, and the queries stay as projected. The engine does
    /// the opposite. Tensors are read by name, with the file's own layout.
    fn latent_attention(
        model: &Model,
        index: usize,
        inputs: &[Vec<f64>],
        caches: &mut Caches,
        chosen: &mut Chosen,
    ) -> Vec<Vec<f64>> {
        let (c, file) = (model.config(), model.gguf());
        let spec = &c.layers[index];
        let (d, eps, n_head) = (c.n_embd, c.norm_eps, spec.n_head);
        let given = |key: &str| file.get_usize(&format!("{}.{key}", c.arch));
        let meta = |key: &str| given(key).unwrap();
        let name = |part: &str| format!("blk.{index}.{part}");
        let has = |part: &str| file.tensor(&name(part)).is_some();
        let weights = |part: &str| tensor(model, &name(part));
        let gains = |part: &str| -> Vec<f32> { weights(part).iter().map(|v| *v as f32).collect() };
        let factors = factors_of(model, spec);

        // Windowed layers may have sizes of their own.
        let own = |key: &str| match spec.window {
            0 => meta(key),
            _ => meta(&format!("{key}_swa")),
        };
        let rank = own("attention.kv_lora_rank");
        let (key, value) = if has("attn_k_b.weight") {
            (
                own("attention.key_length_mla"),
                own("attention.value_length_mla"),
            )
        } else {
            (
                meta("attention.key_length"),
                given("attention.value_length").unwrap_or(d / n_head),
            )
        };
        // A layer that does not rotate has no shared key in Mistral Large 4.
        let rope = match c.arch.as_str() {
            "mistral-large4" => spec.rope_dims,
            _ => meta("rope.dimension_count"),
        };
        let nope = key - rope;
        // Each head's key half `uk[h]` (nope rows of rank) and value half
        // `uv[h]` (value rows of rank). Newer files store the key half
        // transposed and the halves apart. Older ones stack each head's
        // key rows and value rows in one matrix.
        let mut uk = vec![vec![0.0; nope * rank]; n_head];
        let mut uv = vec![vec![0.0; value * rank]; n_head];
        if has("attn_k_b.weight") {
            let (k_b, v_b) = (weights("attn_k_b.weight"), weights("attn_v_b.weight"));
            for h in 0..n_head {
                for r in 0..rank {
                    for j in 0..nope {
                        uk[h][j * rank + r] = k_b[(h * rank + r) * nope + j];
                    }
                }
                uv[h].copy_from_slice(&v_b[h * value * rank..(h + 1) * value * rank]);
            }
        } else {
            let kv_b = weights("attn_kv_b.weight");
            for h in 0..n_head {
                let first = h * (nope + value) * rank;
                uk[h].copy_from_slice(&kv_b[first..first + nope * rank]);
                uv[h].copy_from_slice(&kv_b[first + nope * rank..first + (nope + value) * rank]);
            }
        }

        // Every position's shared key and latent, of this layer or of the one
        // whose it reads.
        if spec.kv_source.is_none() {
            let kv_a = weights("attn_kv_a_mqa.weight");
            let latent_gain = gains("attn_kv_a_norm.weight");
            let mut keys = Vec::new();
            let mut latents = Vec::new();
            for (position, h) in inputs.iter().enumerate() {
                let projected = product(&kv_a, rank + rope, d, h);
                latents.push(rms_norm(&projected[..rank], Some(&latent_gain), eps));
                let mut shared = projected[rank..].to_vec();
                if has("attn_k_norm.weight") {
                    shared = rms_norm(&shared, Some(&gains("attn_k_norm.weight")), eps);
                }
                rotate(&mut shared, position, spec, c, factors);
                keys.push(shared);
            }
            caches[index] = Some((keys, latents));
        }
        let (shared, latents) = caches[spec.kv_source.unwrap_or(index)]
            .as_ref()
            .expect("the source layer ran first");
        // And the keys and values that each head makes of them.
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for (shared, latent) in shared.iter().zip(latents) {
            let mut position_keys = Vec::new();
            let mut position_values = Vec::new();
            for h in 0..n_head {
                let mut head_key = product(&uk[h], nope, rank, latent);
                head_key.extend(shared);
                position_keys.push(head_key);
                position_values.push(product(&uv[h], value, rank, latent));
            }
            keys.push(position_keys);
            values.push(position_values);
        }
        // What queries are made of.
        let from: Vec<Vec<f64>> = match has("attn_q_a.weight") {
            true => inputs
                .iter()
                .map(|h| {
                    let compressed = by_name(model, &name("attn_q_a.weight"), h);
                    rms_norm(&compressed, Some(&gains("attn_q_a_norm.weight")), eps)
                })
                .collect(),
            false => inputs.to_vec(),
        };
        if spec.own_index(index).is_some() {
            *chosen = choose(model, index, inputs, &from);
        }

        let out = weights("attn_output.weight");
        let each = inputs.iter().zip(&from).enumerate();
        each.map(|(position, (h, from))| {
            let q = match has("attn_q_a.weight") {
                true => by_name(model, &name("attn_q_b.weight"), from),
                false => by_name(model, &name("attn_q.weight"), from),
            };
            let first = match spec.window {
                0 => 0,
                window => (position + 1).saturating_sub(window),
            };
            let seen = seen(spec, chosen, (position, 0), (first, position + 1));
            let mut attended = Vec::new();
            for (head, query) in q.chunks_exact(key).enumerate() {
                let mut query = query.to_vec();
                rotate(&mut query[nope..], position, spec, c, factors);
                if has("attn_ssmax.weight") {
                    let scale = weights("attn_ssmax.weight")[head];
                    let offset = weights("attn_ssmax.bias")[head];
                    let growth = scale * (position as f64 + 1.0).ln() + offset;
                    query.iter_mut().for_each(|value| *value *= growth);
                }
                let scores: Vec<f64> = seen
                    .iter()
                    .map(|&j| {
                        let dot: f64 = query.iter().zip(&keys[j][head]).map(|(a, b)| a * b).sum();
                        dot * spec.attention_scale as f64
                    })
                    .collect();
                let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = scores.iter().map(|s| (s - max).exp()).sum();
                let mut mixed = vec![0.0; value];
                for (&j, score) in seen.iter().zip(&scores) {
                    let weight = (score - max).exp() / total;
                    for (out, v) in mixed.iter_mut().zip(&values[j][head]) {
                        *out += weight * v;
                    }
                }
                attended.extend(mixed);
            }
            // A gate for each head or for each element.
            if has("attn_gate.weight") {
                let gates = by_name(model, &name("attn_gate.weight"), h);
                let per_gate = attended.len() / gates.len();
                for (part, gate) in attended.chunks_mut(per_gate).zip(gates) {
                    part.iter_mut().for_each(|value| *value *= sigmoid(gate));
                }
            }
            product(&out, d, n_head * value, &attended)
        })
        .collect()
    }

    /// A short convolution over every position of a layer, from scratch.
    /// The kernel is read as the file stores it, channel by channel.
    fn short_conv(
        model: &Model,
        index: usize,
        cw: &ConvWeights,
        inputs: &[Vec<f64>],
    ) -> Vec<Vec<f64>> {
        let c = model.config();
        let (d, taps) = (c.n_embd, c.conv_kernel);
        let kernel = tensor(model, &format!("blk.{index}.shortconv.conv.weight"));
        let gated: Vec<Vec<f64>> = inputs
            .iter()
            .map(|h| {
                let b = apply(model, &cw.b, h);
                let signal = apply(model, &cw.x, h);
                b.iter().zip(&signal).map(|(b, s)| b * s).collect()
            })
            .collect();
        inputs
            .iter()
            .enumerate()
            .map(|(position, h)| {
                let gate = apply(model, &cw.c, h);
                let mixed: Vec<f64> = (0..d)
                    .map(|channel| {
                        // Tap `taps - 1` is the current position.
                        let sum: f64 = (0..taps)
                            .filter_map(|tap| {
                                let earlier = (position + tap).checked_sub(taps - 1)?;
                                Some(kernel[channel * taps + tap] * gated[earlier][channel])
                            })
                            .sum();
                        gate[channel] * sum
                    })
                    .collect();
                apply(model, &cw.out_proj, &mixed)
            })
            .collect()
    }

    /// A Mamba block over every position, from scratch. It reads the small
    /// tensors as the file stores them, applies whole projection matrices
    /// and splits their outputs where llama.cpp does, and carries the
    /// state in f64 with the formulas of the Mamba papers.
    fn mamba(model: &Model, index: usize, w: &MambaWeights, inputs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let c = model.config();
        let ssm = c.layers[index].ssm().expect("a Mamba block");
        let stored = |part: &str| tensor(model, &format!("blk.{index}.{part}"));
        let whole = |matrix: &Matrix| Linear {
            matrix: *matrix,
            first_row: 0,
            rows: matrix.rows,
            bias: None,
        };
        let silu = |x: f64| x / (1.0 + (-x).exp());
        let softplus = |x: f64| (1.0 + x.exp()).ln();
        let (inner, n, taps, groups) = (ssm.inner, ssm.state, ssm.conv_kernel, ssm.groups);
        let heads = if ssm.mamba2 { ssm.dt_rank } else { inner };
        let head_dim = inner / heads;
        let channels = if ssm.mamba2 {
            inner + 2 * groups * n
        } else {
            inner
        };
        // The kernel is stored channel by channel.
        let (kernel, conv_bias) = (stored("ssm_conv1d.weight"), stored("ssm_conv1d.bias"));
        let (a, d, dt_bias) = (stored("ssm_a"), stored("ssm_d"), stored("ssm_dt.bias"));

        // Mamba 1's input projection holds x, then z. Mamba 2's holds z,
        // then x with B and C, then the time steps.
        let mut signal = Vec::new();
        let mut gates = Vec::new();
        let mut steps = Vec::new();
        for h in inputs {
            let all = apply(model, &whole(&w.x.matrix), h);
            if ssm.mamba2 {
                gates.push(all[..inner].to_vec());
                signal.push(all[inner..inner + channels].to_vec());
                let raw = &all[inner + channels..];
                steps.push(raw.iter().zip(&dt_bias).map(|(s, b)| s + b).collect());
            } else {
                signal.push(all[..inner].to_vec());
                gates.push(all[inner..].to_vec());
                steps.push(Vec::new());
            }
        }
        // The causal convolution sees zeros before the first position.
        let convolved: Vec<Vec<f64>> = (0..inputs.len())
            .map(|position| {
                (0..channels)
                    .map(|channel| {
                        let sum: f64 = (0..taps)
                            .filter_map(|tap| {
                                let earlier = (position + tap).checked_sub(taps - 1)?;
                                Some(kernel[channel * taps + tap] * signal[earlier][channel])
                            })
                            .sum();
                        silu(sum + conv_bias[channel])
                    })
                    .collect()
            })
            .collect();

        let gain: Vec<f32> = match ssm.mamba2 {
            true => stored("ssm_norm.weight")
                .iter()
                .map(|v| *v as f32)
                .collect(),
            false => Vec::new(),
        };
        let mut state = vec![0.0f64; inner * n];
        let mut outputs = Vec::new();
        for (position, x) in convolved.iter().enumerate() {
            let mut y = vec![0.0f64; inner];
            match &w.low_rank {
                // Mamba 1: every channel is a head, and every element of
                // its state decays at its own rate.
                Some(low_rank) => {
                    let rank = ssm.dt_rank;
                    let all = apply(model, &whole(&low_rank.dt.matrix), x);
                    let mut low = all[..rank].to_vec();
                    let mut b = all[rank..rank + n].to_vec();
                    let mut cc = all[rank + n..rank + 2 * n].to_vec();
                    if ssm.dt_b_c_norm || low_rank.gains.is_some() {
                        let gain = |part: usize| {
                            low_rank.gains.as_ref().map(|gains| gains[part].as_slice())
                        };
                        low = rms_norm(&low, gain(0), c.norm_eps);
                        b = rms_norm(&b, gain(1), c.norm_eps);
                        cc = rms_norm(&cc, gain(2), c.norm_eps);
                    }
                    let dt = apply(model, &w.dt, &low);
                    for channel in 0..inner {
                        let delta = softplus(dt[channel]);
                        for s in 0..n {
                            let at = channel * n + s;
                            let decay = (delta * a[at]).exp();
                            state[at] = state[at] * decay + delta * b[s] * x[channel];
                            y[channel] += state[at] * cc[s];
                        }
                        y[channel] += d[channel] * x[channel];
                    }
                }
                // Mamba 2: a head decays as one, and reads the B and C of
                // its group, which follow the signal.
                None => {
                    for head in 0..heads {
                        let delta = softplus(steps[position][head]);
                        let decay = (delta * a[head]).exp();
                        let group = head / (heads / groups);
                        let b = &x[inner + group * n..][..n];
                        let cc = &x[inner + (groups + group) * n..][..n];
                        for channel in head * head_dim..(head + 1) * head_dim {
                            for s in 0..n {
                                let at = channel * n + s;
                                state[at] = state[at] * decay + delta * b[s] * x[channel];
                                y[channel] += state[at] * cc[s];
                            }
                            y[channel] += d[head] * x[channel];
                        }
                    }
                }
            }
            let mut gated: Vec<f64> = y
                .iter()
                .zip(&gates[position])
                .map(|(y, z)| y * silu(*z))
                .collect();
            if ssm.mamba2 {
                let width = inner / groups;
                gated = gated
                    .chunks(width)
                    .zip(gain.chunks(width))
                    .flat_map(|(part, gain)| rms_norm(part, Some(gain), c.norm_eps))
                    .collect();
            }
            outputs.push(apply(model, &w.out, &gated));
        }
        outputs
    }

    /// A matrix of the file applied to `x`, read by name rather than from
    /// the bound weights.
    fn by_name(model: &Model, name: &str, x: &[f64]) -> Vec<f64> {
        let matrix = tensor(model, name);
        meet(model.gguf().tensor(name).unwrap().offset, x);
        matrix
            .chunks_exact(x.len())
            .map(|row| row.iter().zip(x).map(|(w, v)| w * v).sum())
            .collect()
    }

    /// Layer normalization in f64, with the file's weight and bias.
    fn layer_norm(model: &Model, x: &[f64], name: &str) -> Vec<f64> {
        let weight = tensor(model, &format!("{name}.weight"));
        let bias = tensor(model, &format!("{name}.bias"));
        let mut out = standardize(x, model.config().norm_eps as f64);
        for ((value, w), b) in out.iter_mut().zip(weight).zip(bias) {
            *value = *value * w + b;
        }
        out
    }

    /// `x` shifted to zero mean and scaled to unit variance.
    fn standardize(x: &[f64], eps: f64) -> Vec<f64> {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        x.iter()
            .map(|v| (v - mean) / (variance + eps).sqrt())
            .collect()
    }

    fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    /// What one RWKV block carries from token to token: the previous
    /// token's normalized inputs to its two parts, and each head's matrix.
    struct RwkvState {
        time_shift: Vec<f64>,
        channel_shift: Vec<f64>,
        heads: Vec<Vec<Vec<f64>>>,
    }

    /// The logits of an RWKV model after `tokens`, one token at a time as
    /// llama.cpp's graphs for RWKV-6 and RWKV-7 write it. Row `i` of a
    /// head's matrix is value channel `i` in RWKV-7 and key channel `i` in
    /// RWKV-6, as in llama.cpp's state.
    fn rwkv_logits(model: &Model, tokens: &[u32]) -> Vec<f64> {
        let c = model.config();
        let v7 = c.arch == "rwkv7";
        let d = c.n_embd;
        let n = c.rwkv.expect("an RWKV model").head_size;
        let heads = d / n;
        let rescale = c.rwkv.map_or(0, |rwkv| rwkv.rescale_every);
        let mut states: Vec<RwkvState> = (0..c.n_layer)
            .map(|_| RwkvState {
                time_shift: vec![0.0; d],
                channel_shift: vec![0.0; d],
                heads: vec![vec![vec![0.0; n]; n]; heads],
            })
            .collect();
        let mut x = Vec::new();
        for &token in tokens {
            let embedding = row_of(model, &model.weights().token_embd, token as usize);
            x = layer_norm(model, &embedding, "token_embd_norm");
            let mut first_value: Vec<f64> = Vec::new();
            for (layer, state) in states.iter_mut().enumerate() {
                let t = |part: &str| tensor(model, &format!("blk.{layer}.{part}.weight"));
                let mat = |part: &str, input: &[f64]| {
                    by_name(model, &format!("blk.{layer}.{part}.weight"), input)
                };

                // Time mixing.
                let xa = layer_norm(model, &x, &format!("blk.{layer}.attn_norm"));
                let sx: Vec<f64> = state
                    .time_shift
                    .iter()
                    .zip(&xa)
                    .map(|(p, c)| p - c)
                    .collect();
                state.time_shift = xa.clone();
                let moved = |amounts: &[f64]| -> Vec<f64> {
                    xa.iter()
                        .zip(&sx)
                        .zip(amounts)
                        .map(|((x, s), a)| x + s * a)
                        .collect()
                };
                let mut y = vec![0.0; d];
                let (r, k, v, gate);
                if v7 {
                    let lerp = t("time_mix_lerp_fused");
                    let input = |part: usize| moved(&lerp[part * d..(part + 1) * d]);
                    let (xr, xw, xk, xv, xa_, xg) =
                        (input(0), input(1), input(2), input(3), input(4), input(5));
                    let rr = mat("time_mix_receptance", &xr);
                    let kk0 = mat("time_mix_key", &xk);
                    let mut vv = mat("time_mix_value", &xv);
                    let low = |part: &str, input: &[f64], f: fn(f64) -> f64| {
                        let inner: Vec<f64> = mat(&format!("time_mix_{part}1"), input)
                            .into_iter()
                            .map(f)
                            .collect();
                        mat(&format!("time_mix_{part}2"), &inner)
                    };
                    let w0 = t("time_mix_w0");
                    let decay: Vec<f64> = low("w", &xw, f64::tanh)
                        .iter()
                        .zip(&w0)
                        .map(|(l, b)| (-0.606531 * sigmoid(b + l)).exp())
                        .collect();
                    if layer == 0 {
                        first_value = vv.clone();
                    } else {
                        let v0 = t("time_mix_v0");
                        let mix = low("v", &xv, |x| x);
                        for i in 0..d {
                            vv[i] += (first_value[i] - vv[i]) * sigmoid(v0[i] + mix[i]);
                        }
                    }
                    let g = low("g", &xg, sigmoid);
                    let a0 = t("time_mix_a0");
                    let a: Vec<f64> = low("a", &xa_, |x| x)
                        .iter()
                        .zip(&a0)
                        .map(|(l, b)| sigmoid(b + l))
                        .collect();
                    let (k_k, k_a) = (t("time_mix_k_k"), t("time_mix_k_a"));
                    let mut kk: Vec<f64> = kk0.iter().zip(&k_k).map(|(k, s)| k * s).collect();
                    for head in kk.chunks_exact_mut(n) {
                        let norm = head.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
                        head.iter_mut().for_each(|v| *v /= norm);
                    }
                    let key: Vec<f64> = (0..d)
                        .map(|i| kk0[i] + (a[i] * kk0[i] * k_a[i] - kk0[i] * k_a[i]))
                        .collect();
                    for (head, matrix) in state.heads.iter_mut().enumerate() {
                        let span = head * n..(head + 1) * n;
                        for (i, row) in matrix.iter_mut().enumerate() {
                            let sa: f64 = span.clone().map(|j| -kk[j] * row[j - span.start]).sum();
                            let vi = vv[span.start + i];
                            let mut out = 0.0;
                            for j in span.clone() {
                                let s = &mut row[j - span.start];
                                *s = *s * decay[j] + vi * key[j] + sa * kk[j] * a[j];
                                out += *s * rr[j];
                            }
                            y[span.start + i] = out;
                        }
                    }
                    (r, k, v, gate) = (rr, key, vv, g);
                } else {
                    let xxx = moved(&t("time_mix_lerp_x"));
                    let inner: Vec<f64> = mat("time_mix_w1", &xxx)
                        .into_iter()
                        .map(f64::tanh)
                        .collect();
                    let rank = inner.len() / 5;
                    let up = t("time_mix_w2");
                    let lerp = t("time_mix_lerp_fused");
                    // Part p's correction: matrix p of the stacked tensor
                    // applied to chunk p of the inner vector.
                    let input = |part: usize| -> Vec<f64> {
                        let chunk = &inner[part * rank..(part + 1) * rank];
                        (0..d)
                            .map(|i| {
                                let at = (part * d + i) * rank;
                                let correction: f64 = up[at..at + rank]
                                    .iter()
                                    .zip(chunk)
                                    .map(|(w, x)| w * x)
                                    .sum();
                                xa[i] + sx[i] * (lerp[part * d + i] + correction)
                            })
                            .collect()
                    };
                    let (xw, xk, xv, xr, xg) = (input(0), input(1), input(2), input(3), input(4));
                    let rr = mat("time_mix_receptance", &xr);
                    let key = mat("time_mix_key", &xk);
                    let vv = mat("time_mix_value", &xv);
                    let g: Vec<f64> = mat("time_mix_gate", &xg)
                        .into_iter()
                        .map(|x| x * sigmoid(x))
                        .collect();
                    let inner: Vec<f64> = mat("time_mix_decay_w1", &xw)
                        .into_iter()
                        .map(f64::tanh)
                        .collect();
                    let base = t("time_mix_decay");
                    let decay: Vec<f64> = mat("time_mix_decay_w2", &inner)
                        .iter()
                        .zip(&base)
                        .map(|(l, b)| (-(b + l).exp()).exp())
                        .collect();
                    let u = t("time_mix_first");
                    for (head, matrix) in state.heads.iter_mut().enumerate() {
                        let start = head * n;
                        for (i, row) in matrix.iter_mut().enumerate() {
                            let key_i = start + i;
                            for (j, s) in row.iter_mut().enumerate() {
                                let kv = key[key_i] * vv[start + j];
                                y[start + j] += rr[key_i] * (u[key_i] * kv + *s);
                                *s = *s * decay[key_i] + kv;
                            }
                        }
                    }
                    (r, k, v, gate) = (rr, key, vv, g);
                }
                // Each head's output: normalized, a bonus for the current
                // token (RWKV-7), gated, projected.
                let (ln_w, ln_b) = (
                    t("time_mix_ln"),
                    tensor(model, &format!("blk.{layer}.time_mix_ln.bias")),
                );
                let r_k = if v7 { t("time_mix_r_k") } else { Vec::new() };
                for head in 0..heads {
                    let span = head * n..(head + 1) * n;
                    let normed = standardize(&y[span.clone()], 64e-5);
                    let bonus: f64 = if v7 {
                        span.clone().map(|j| r[j] * k[j] * r_k[j]).sum()
                    } else {
                        0.0
                    };
                    for (offset, j) in span.enumerate() {
                        y[j] = (normed[offset] * ln_w[j] + ln_b[j] + bonus * v[j]) * gate[j];
                    }
                }
                add(&mut x, &mat("time_mix_output", &y));

                // Channel mixing.
                let xf = layer_norm(model, &x, &format!("blk.{layer}.attn_norm_2"));
                let sx: Vec<f64> = state
                    .channel_shift
                    .iter()
                    .zip(&xf)
                    .map(|(p, c)| p - c)
                    .collect();
                state.channel_shift = xf.clone();
                let moved = |amounts: &[f64]| -> Vec<f64> {
                    xf.iter()
                        .zip(&sx)
                        .zip(amounts)
                        .map(|((x, s), a)| x + s * a)
                        .collect()
                };
                let keys: Vec<f64> = mat("channel_mix_key", &moved(&t("channel_mix_lerp_k")))
                    .into_iter()
                    .map(|k| k.max(0.0).powi(2))
                    .collect();
                let mut out = mat("channel_mix_value", &keys);
                if !v7 {
                    let receptance =
                        mat("channel_mix_receptance", &moved(&t("channel_mix_lerp_r")));
                    for (o, r) in out.iter_mut().zip(receptance) {
                        *o *= sigmoid(r);
                    }
                }
                add(&mut x, &out);
                if rescale > 0 && (layer + 1) % rescale == 0 {
                    x.iter_mut().for_each(|v| *v *= 0.5);
                }
            }
        }
        let last = layer_norm(model, &x, "output_norm");
        by_name(model, "output.weight", &last)
    }

    /// The logits after `tokens`, computed from scratch.
    pub fn logits(model: &Model, tokens: &[u32]) -> Vec<f64> {
        if model.config().rwkv.is_some() {
            return rwkv_logits(model, tokens);
        }
        let states = states(model, tokens);
        scores(model, states.last().expect("at least one token"))
    }

    /// The logits after every one of `tokens`.
    pub fn logits_of_each(model: &Model, tokens: &[u32]) -> Vec<Vec<f64>> {
        let states = states(model, tokens);
        states.iter().map(|state| scores(model, state)).collect()
    }

    /// The logits of a final hidden state.
    fn scores(model: &Model, state: &[f64]) -> Vec<f64> {
        let (c, w) = (model.config(), model.weights());
        let mut logits = apply(model, &w.output, state);
        logits
            .iter_mut()
            .for_each(|logit| *logit /= c.logit_scale as f64);
        if c.logit_softcap > 0.0 {
            let cap = c.logit_softcap as f64;
            logits
                .iter_mut()
                .for_each(|logit| *logit = cap * (*logit / cap).tanh());
        }
        for token in c.masked_tokens.clone() {
            logits[token] = f64::NEG_INFINITY;
        }
        logits
    }

    /// What an embedding model makes of `tokens`.
    pub fn embedding(model: &Model, tokens: &[u32], pooling: Pooling) -> Vec<f64> {
        let states = states(model, tokens);
        let n = states.len();
        let head = &model.weights().head;
        let project = |state: Vec<f64>| {
            let maps = head.dense.iter();
            maps.fold(state, |state, linear| apply(model, linear, &state))
        };
        let pooled = match pooling {
            Pooling::Mean => {
                let mut sum = vec![0.0; model.config().n_embd];
                states.iter().for_each(|state| add(&mut sum, state));
                sum.iter().map(|value| value / n as f64).collect()
            }
            Pooling::Cls => states[0].clone(),
            Pooling::Last | Pooling::Rank => states[n - 1].clone(),
            Pooling::Each => return states.into_iter().flat_map(project).collect(),
        };
        if let (Pooling::Rank, Some(classifier)) = (pooling, &head.classifier) {
            let scores = apply(model, classifier, &pooled);
            let sum: f64 = scores.iter().map(|score| score.exp()).sum();
            return match scores.len() {
                1 => scores,
                _ => scores.iter().map(|score| score.exp() / sum).collect(),
            };
        }
        project(pooled)
    }

    /// The final hidden state of every token, normalized.
    fn states(model: &Model, tokens: &[u32]) -> Vec<Vec<f64>> {
        let (c, w) = (model.config(), model.weights());
        let eps = c.norm_eps;
        let mut x: Vec<Vec<f64>> = tokens
            .iter()
            .map(|&token| {
                row_of(model, &w.token_embd, token as usize)
                    .iter()
                    .map(|v| v * c.embedding_scale as f64)
                    .collect()
            })
            .collect();
        if let Some(positions) = &w.positions {
            for (position, row) in x.iter_mut().enumerate() {
                add(row, &row_of(model, positions, position));
            }
        }
        if c.embedding_norm {
            let gain = tensor(model, "token_embd_norm.weight");
            let biased = model.gguf().tensor("token_embd_norm.bias").is_some();
            for row in x.iter_mut() {
                *row = match c.layer_norm {
                    true => standardize(row, eps as f64),
                    false => rms_norm(row, None, eps),
                };
                row.iter_mut().zip(&gain).for_each(|(v, gain)| *v *= gain);
                if biased {
                    add(row, &tensor(model, "token_embd_norm.bias"));
                }
            }
        }
        if c.unit_embeddings {
            for row in x.iter_mut() {
                *row = rms_norm(row, None, eps);
            }
        }
        let embedded = x.clone();

        // Gemma 4: each token's input to every layer.
        let per = c.per_layer_embd;
        let per_layer: Vec<Vec<f64>> = match &w.per_layer_inputs {
            None => Vec::new(),
            Some(inputs) => x
                .iter()
                .zip(tokens)
                .map(|(row, &token)| {
                    let projected = apply(model, &inputs.model_proj, row);
                    let normed = projected.chunks(per).flat_map(|projected| {
                        let scaled: Vec<f64> = projected
                            .iter()
                            .map(|v| v / (c.n_embd as f64).sqrt())
                            .collect();
                        rms_norm(&scaled, Some(&inputs.proj_norm), eps)
                    });
                    let Some(token_embd) = &inputs.token_embd else {
                        return normed.collect();
                    };
                    normed
                        .zip(row_of(model, token_embd, token as usize))
                        .map(|(n, e)| (n + e * (per as f64).sqrt()) / 2f64.sqrt())
                        .collect()
                })
                .collect(),
        };

        let mut caches = vec![None; c.n_layer];
        let mut chosen = None;
        if let Some(altup) = &w.altup {
            let x = streams(model, altup, &x, &per_layer, &mut caches);
            return x.iter().map(|row| norm(row, &w.output_norm, c)).collect();
        }
        for (index, layer) in w.layers.iter().enumerate() {
            let inputs: Vec<Vec<f64>> = x
                .iter()
                .map(|row| match &layer.attn_norm {
                    Some(weights) => norm(row, weights, c),
                    None => row.clone(),
                })
                .collect();
            let before = x.clone();
            let mut updates = match &layer.mixer {
                MixerWeights::Attention(a) => {
                    attention(model, index, a, &inputs, &mut caches, &mut chosen)
                }
                MixerWeights::Linear(map) => {
                    inputs.iter().map(|row| apply(model, map, row)).collect()
                }
                MixerWeights::ShortConv(cw) => short_conv(model, index, cw, &inputs),
                MixerWeights::Rwkv(_) => unreachable!("RWKV models have an oracle of their own"),
                MixerWeights::Mamba(mw) => mamba(model, index, mw, &inputs),
                MixerWeights::Delta(_) => delta_net(model, index, &inputs),
                MixerWeights::Lightning(_) | MixerWeights::Cca(_) => {
                    unreachable!("`unusual` tests these")
                }
                MixerWeights::Mla(_) => {
                    latent_attention(model, index, &inputs, &mut caches, &mut chosen)
                }
                MixerWeights::Compress(_) => unreachable!("tested in tests/streams.rs"),
                MixerWeights::None => vec![vec![0.0; c.n_embd]; inputs.len()],
            };
            match &layer.beside {
                None => {}
                Some(BesideWeights::Mamba(mw)) => {
                    let others = mamba(model, index, mw, &inputs);
                    for (update, other) in updates.iter_mut().zip(&others) {
                        add(update, other);
                    }
                }
                Some(BesideWeights::ShortConv(both)) => {
                    let others = short_conv(model, index, &both.0, &inputs);
                    let share = tensor(model, &format!("blk.{index}.local_mix.weight"));
                    for (update, other) in updates.iter_mut().zip(&others) {
                        for ((value, other), share) in update.iter_mut().zip(other).zip(&share) {
                            *value = share * *value + (1.0 - share) * other;
                        }
                    }
                }
            }
            let post_norm = |update: &[f64], weight: &Vec<f32>| match c.post_gain_first {
                true => gain_first(update, weight, c.post_eps()),
                false => rms_norm(update, Some(weight), c.post_eps()),
            };
            let joins = layer.joins.as_ref();
            for (position, mut update) in updates.into_iter().enumerate() {
                if let Some(weight) = &layer.attn_post_norm {
                    update = post_norm(&update, weight);
                }
                join(c, &mut x[position], &update, joins.map(|joins| &joins.attn));

                // Mamba blocks are their mixer alone.
                if let FeedForward::None = layer.ffn {
                    continue;
                }
                // Side by side with attention, the network reads what that
                // reads, or the block's input behind a norm of its own.
                let h = match (&layer.ffn_norm, c.parallel) {
                    (None, true) => inputs[position].clone(),
                    (Some(weights), true) => norm(&before[position], weights, c),
                    (Some(weights), false) => norm(&x[position], weights, c),
                    (None, false) => x[position].clone(),
                };
                let mut update = match &layer.ffn {
                    FeedForward::Dense(dense) => feed_forward(model, index, dense, &h),
                    FeedForward::Experts(experts) => {
                        mixture(model, index, experts, &h, &before[position])
                    }
                    FeedForward::None => unreachable!("skipped above"),
                    FeedForward::ChannelMix(_) => unreachable!("handled with RWKV above"),
                };
                if let Some(weight) = &layer.ffn_post_norm {
                    update = post_norm(&update, weight);
                }
                join(c, &mut x[position], &update, joins.map(|joins| &joins.ffn));
                // Arctic's experts read the block's input.
                if let Some(beside) = &layer.experts_beside {
                    let raw = &before[position];
                    let h = norm(raw, &beside.0, c);
                    add(&mut x[position], &mixture(model, index, &beside.1, &h, raw));
                }

                if let Some(plw) = &layer.per_layer {
                    let gate = apply(model, &plw.gate, &x[position]);
                    let input = &per_layer[position][index * per..(index + 1) * per];
                    let mixed: Vec<f64> = gate
                        .iter()
                        .zip(input)
                        .map(|(g, i)| activate(*g, *i, Activation::Gelu))
                        .collect();
                    let update = apply(model, &plw.proj, &mixed);
                    add(
                        &mut x[position],
                        &rms_norm(&update, Some(&plw.post_norm), eps),
                    );
                }
                match layer.output_scale {
                    Some(scale) if c.embedding_skips => {
                        let row = &embedded[position];
                        let skip: Vec<f64> = row.iter().map(|v| v * scale as f64).collect();
                        add(&mut x[position], &skip);
                    }
                    Some(scale) => x[position].iter_mut().for_each(|v| *v *= scale as f64),
                    None => {}
                }
            }
        }

        x.iter().map(|row| norm(row, &w.output_norm, c)).collect()
    }
}

/// DeepSeek V2 models beyond the default one, which stores its latent's
/// up-projection as one tensor, as older files do:
///
/// - the up-projection in two tensors, as newer files store it, with values
///   wider than the unrotated part of the keys;
/// - DeepSeek V3: compressed queries, and experts chosen by sigmoid scores
///   with a bias, from the best groups only, with normalized and scaled
///   weights;
/// - no YaRN, with the older up-projection and compressed queries.
fn deepseek2_variants(ty: TensorType) -> Vec<TinyModel> {
    let base = TinyModel::new("deepseek2", ty);
    let mut split = base.clone();
    split.split_kv_b = true;
    split.value_dims = 2 * base.nope_dims;
    let mut v3 = base.clone();
    v3.split_kv_b = true;
    v3.q_rank = base.n_embd;
    v3.gating = 2;
    v3.choice_bias = true;
    v3.expert_groups = 4;
    v3.groups_used = 2;
    v3.expert_norm = Some(true);
    v3.expert_scale = 2.5;
    let mut plain = base.clone();
    plain.yarn = false;
    plain.q_rank = base.n_embd;
    vec![split, v3, plain]
}

#[test]
fn float_models_match_the_oracle() {
    for arch in ARCHS {
        let mut variants = vec![TinyModel::new(arch, TensorType::F32)];
        if matches!(arch, "llama" | "qwen2" | "qwen3" | "gemma3" | "lfm2") {
            let mut fused = TinyModel::new(arch, TensorType::F32);
            fused.fused = true;
            fused.bias = true;
            variants.push(fused);
            let mut with_factors = TinyModel::new(arch, TensorType::F32);
            with_factors.rope_factors = true;
            with_factors.n_head_kv = 4;
            variants.push(with_factors);
        }
        if arch == "llama" || arch == "qwen3" {
            // Only part of each head rotates.
            let mut partial = TinyModel::new(arch, TensorType::F32);
            partial.rope_dims = partial.head_dim() / 2;
            variants.push(partial);
        }
        if arch == "llama" {
            // Mixtral: a Llama with experts, gate and up stored together,
            // weighed by a softmax over the chosen experts only.
            let mut mixtral = TinyModel::new(arch, TensorType::F32);
            mixtral.experts = 4;
            mixtral.experts_used = 2;
            mixtral.fused_experts = true;
            mixtral.gating = 3;
            variants.push(mixtral);
        }
        if arch == "gemma4" {
            // Values of their own, and no layers that share caches.
            let mut plain = TinyModel::new(arch, TensorType::F32);
            plain.values_from_keys = false;
            plain.shared_kv = 0;
            variants.push(plain);
        }
        if arch == "gemma3" {
            let mut windowed = TinyModel::new(arch, TensorType::F32);
            windowed.window = 3;
            windowed.n_layer = 7;
            variants.push(windowed);
        }
        if arch == "deepseek2" {
            variants.extend(deepseek2_variants(TensorType::F32));
        }
        for (index, spec) in variants.iter().enumerate() {
            let model = load(spec);
            let expected = oracle::logits(&model, &PROMPT);
            for (threads, batch) in [(1, 1), (1, 4), (3, 32)] {
                let got = logits(&model, &PROMPT, threads, batch);
                let error = relative_error(&got, &expected);
                assert!(
                    error < 2e-4,
                    "{arch} variant {index} threads {threads} batch {batch}: error {error}"
                );
            }
        }
    }
}

#[test]
fn small_float_models_match_the_oracle() {
    for ty in [TensorType::F16, TensorType::BF16, TensorType::F8E4M3] {
        for arch in ["llama", "qwen2moe", "granitemoe"] {
            let model = load(&TinyModel::new(arch, ty));
            let expected = oracle::logits(&model, &PROMPT);
            let error = relative_error(&logits(&model, &PROMPT, 2, 4), &expected);
            assert!(error < 2e-4, "{arch} {}: error {error}", ty.name());
        }
    }
}

/// Models whose weights are stored folded, those that are published so and
/// others: with signs and without, with an output of their own and without,
/// with experts, and with delta nets whose heads were in another order.
fn folded_models(ty: TensorType) -> Vec<TinyModel> {
    let mut models = Vec::new();
    for (arch, block, signed) in [
        ("llama", 8, true),
        ("qwen3", 32, false),
        ("lfm3", 16, true),
        ("qwen3moe", 16, true),
        ("qwen35", 16, true),
        ("qwen35moe", 32, true),
        ("qwen3next", 8, false),
        ("gemma3", 4, true),
    ] {
        for tied in [false, true] {
            let mut model = TinyModel::new(arch, ty);
            (model.folded, model.tied) = ((block, signed), tied);
            models.push(model);
        }
    }
    models
}

#[test]
fn folded_models_match_the_oracle() {
    for spec in folded_models(TensorType::F32) {
        let what = format!("{} tied {}", spec.arch, spec.tied);
        let model = load(&spec);
        let expected = oracle::logits(&model, &PROMPT);
        for (threads, batch) in [(1, 1), (1, 4), (3, 32)] {
            let error = relative_error(&logits(&model, &PROMPT, threads, batch), &expected);
            assert!(
                error < 2e-4,
                "{what} threads {threads} batch {batch}: error {error}"
            );
        }
        // The same weights without the note stand for another model.
        let plain = TinyModel {
            folded: (0, false),
            ..spec
        };
        let other = logits(&load(&plain), &PROMPT, 1, 4);
        assert!(relative_error(&other, &expected) > 0.02, "{what}");
    }
}

/// Weights in 8-bit floats mean nothing without the factors of their rows.
#[test]
fn small_floats_need_their_factors() {
    let mut model = TinyModel::new("llama", TensorType::F8E4M3).build();
    let name = b"blk.1.ffn_down.scale";
    let at = model.windows(name.len()).position(|bytes| bytes == name);
    model[at.unwrap() + name.len() - 1] = b'!';
    let error = Model::from_bytes(model).err().unwrap().to_string();
    assert!(
        error.contains("blk.1.ffn_down.weight is in 8-bit floats and has no scale"),
        "{error}"
    );
}

#[test]
fn quantized_models_stay_close_to_the_oracle() {
    // The engine rounds activations to 8 bits before each multiply, so it
    // cannot match exactly. A wrong bit layout would be off by far more.
    for ty in QUANT_TYPES {
        for arch in ["llama", "gemma3"] {
            let model = load(&TinyModel::new(arch, ty));
            let expected = oracle::logits(&model, &PROMPT);
            let error = relative_error(&logits(&model, &PROMPT, 2, 4), &expected);
            assert!(error < 0.08, "{arch} {}: error {error}", ty.name());
        }
    }
}

#[test]
fn exact_kernels_match_the_oracle_on_quantized_models() {
    // Without activation rounding, only float precision separates the
    // engine from the oracle, whatever the weight format.
    for ty in QUANT_TYPES {
        let model = load(&TinyModel::new("qwen3", ty));
        let expected = oracle::logits(&model, &PROMPT);
        let mut session = session(&model, 2, 4, Some(kernels::exact()));
        assert_eq!(session.kernels(), "exact");
        session.eval(&PROMPT).unwrap();
        let error = relative_error(session.logits(), &expected);
        assert!(error < 2e-4, "{}: error {error}", ty.name());
    }
}

#[test]
fn quantized_folded_models_match_the_oracle() {
    // The formats that folded weights are published in, and one more.
    for ty in [
        TensorType::Ptq1_0,
        TensorType::Pq2_0,
        TensorType::Q2_0,
        TensorType::Q4K,
    ] {
        for spec in folded_models(ty) {
            // Every kind in one format, and two in the others.
            if ty != TensorType::Ptq1_0 && (spec.tied || !["llama", "qwen35"].contains(&spec.arch))
            {
                continue;
            }
            let what = format!("{} {} tied {}", spec.arch, ty.name(), spec.tied);
            let model = load(&spec);
            let expected = oracle::logits(&model, &PROMPT);
            let mut exact = session(&model, 2, 4, Some(kernels::exact()));
            exact.eval(&PROMPT).unwrap();
            let error = relative_error(exact.logits(), &expected);
            assert!(error < 2e-4, "{what}, exact: error {error}");
            // Rounded activations may choose another expert.
            if !spec.arch.ends_with("moe") && spec.arch != "qwen3next" {
                let error = relative_error(&logits(&model, &PROMPT, 2, 4), &expected);
                assert!(error < 0.1, "{what}: error {error}");
            }
        }
    }
}

#[test]
fn every_backend_matches_the_scalar_one() {
    // Every backend adds in an order of its own, so sums differ in their last
    // bits. For about one prompt in a hundred that moves an activation across
    // a rounding step of the 8-bit quantization, which then shows in the
    // logits, whichever backend it is. So the middle one of five prompts has
    // to match, and none may be further off than such a step takes it.
    let mut prompts = vec![PROMPT.to_vec()];
    prompts.extend((1..5).map(|shift| PROMPT.map(|t| 3 + (t * 5 + shift * 7) % 37).to_vec()));
    let mut types = QUANT_TYPES.to_vec();
    types.extend([TensorType::F32, TensorType::F16, TensorType::BF16]);
    for ty in types {
        let model = load(&TinyModel::new("qwen3", ty));
        let run = |prompt: &[u32], threads: usize, backend: &'static Kernels| {
            let mut session = session(&model, threads, 4, Some(backend));
            assert_eq!(session.kernels(), backend.name);
            session.eval(prompt).unwrap();
            session.logits().to_vec()
        };
        let expected: Vec<Vec<f64>> = prompts
            .iter()
            .map(|prompt| run(prompt, 1, kernels::scalar()))
            .map(|logits| logits.iter().map(|v| *v as f64).collect())
            .collect();
        for backend in kernels::available() {
            let pairs = prompts.iter().zip(&expected);
            let mut errors: Vec<f64> = pairs
                .map(|(prompt, expected)| relative_error(&run(prompt, 2, backend), expected))
                .collect();
            errors.sort_by(f64::total_cmp);
            assert!(
                errors[2] < 2e-4 && errors[4] < 0.05,
                "{} {}: errors {errors:?}",
                backend.name,
                ty.name()
            );
        }
    }
}

#[test]
fn blocks_longer_than_an_activation_group_take_both_routes() {
    // A block of NVFP4 or Q2_0 spans two groups of quantized activations, and
    // one of Q1_0 or PTQ1_0 four, each group with a scale of its own. Small
    // batches take the row kernels, and a batch of the long prompt the tile
    // route where the backend has one. Every vector of a batch must find
    // the scales of its own groups. The scales of the wrong groups are off
    // by about half.
    //
    // The routes are not compared with each other. They add in other
    // orders, and in these models a last-bit difference can move an
    // activation across a rounding step of the 8-bit quantization, which
    // then shows in the logits.
    for ty in [
        TensorType::Nvfp4,
        TensorType::Q1_0,
        TensorType::Q2_0,
        TensorType::Pq2_0,
        TensorType::Ptq1_0,
    ] {
        let model = load(&TinyModel::new("llama", ty));
        let expected = oracle::logits(&model, &LONG_PROMPT);
        for batch in [1, 4, 32] {
            let error = relative_error(&logits(&model, &LONG_PROMPT, 2, batch), &expected);
            assert!(error < 0.08, "{} batch {batch}: error {error}", ty.name());
        }
    }
}

#[test]
fn threads_that_come_and_go_do_not_change_the_result() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut rng = Rng(41);
    let mut specs: Vec<TinyModel> = ["llama", "gemma3", "deepseek2", "rwkv6", "lfm2"]
        .iter()
        .map(|arch| TinyModel::new(arch, TensorType::Q4K))
        .collect();
    specs.extend(mamba_models(TensorType::Q8_0));
    let jobs: Vec<_> = specs
        .iter()
        .map(|spec| (load(spec), random_tokens(&mut rng, 90)))
        .collect();
    // A prompt in batches, and then tokens one by one.
    let compute = |(model, tokens): &(Arc<Model>, Vec<u32>)| {
        let mut session = session(model, 4, 32, None);
        let mut all = Vec::new();
        session.eval(&tokens[..80]).unwrap();
        all.extend_from_slice(session.logits());
        for token in &tokens[80..] {
            session.eval(&[*token]).unwrap();
            all.extend_from_slice(session.logits());
        }
        all
    };
    let expected: Vec<Vec<f32>> = jobs.iter().map(compute).collect();
    let done = AtomicBool::new(false);
    let computed: Vec<Vec<f32>> = std::thread::scope(|scope| {
        scope.spawn(|| {
            for threads in (0..5).cycle() {
                crate::threads::limit(threads);
                std::thread::yield_now();
                if done.load(Ordering::Relaxed) {
                    break;
                }
            }
        });
        let computed = jobs.iter().map(compute).collect();
        done.store(true, Ordering::Relaxed);
        computed
    });
    crate::threads::limit(0);
    for ((spec, computed), expected) in specs.iter().zip(&computed).zip(&expected) {
        assert!(computed == expected, "{}", spec.arch);
    }
}

/// A session that finds out by itself how steps are the fastest computes what one
/// thread does, whatever it tries.
#[test]
fn a_number_of_threads_is_found_that_changes_no_result() {
    let model = load(&TinyModel::new("llama", TensorType::Q4K));
    let mut rng = Rng(43);
    let tokens = random_tokens(&mut rng, 90);
    let config = |threads| SessionConfig {
        n_ctx: 128,
        threads,
        batch: 16,
        ..Default::default()
    };
    let mut one = Session::new(Arc::clone(&model), config(1)).unwrap();
    let mut free = Session::new(Arc::clone(&model), config(0)).unwrap();
    assert_eq!(free.active_threads(), free.threads());
    one.eval(&tokens[..20]).unwrap();
    free.eval(&tokens[..20]).unwrap();
    for (at, &token) in tokens[20..].iter().enumerate() {
        one.eval(&[token]).unwrap();
        free.eval(&[token]).unwrap();
        assert!(one.logits() == free.logits(), "token {at}");
        assert!((1..=free.threads()).contains(&free.active_threads()));
    }
    // A number that was asked for stays.
    let mut asked = Session::new(Arc::clone(&model), config(3)).unwrap();
    tokens.iter().for_each(|&t| asked.eval(&[t]).unwrap());
    assert_eq!((asked.active_threads(), asked.threads()), (3, 3));
}

#[test]
fn batching_and_threads_do_not_change_the_result() {
    for ty in [TensorType::F32, TensorType::Q8_0, TensorType::Q4K] {
        let model = load(&TinyModel::new("llama", ty));
        let expected = logits(&model, &PROMPT, 1, 1);
        // Batches this small take the same route as single tokens, so the
        // result is the same to the last bit.
        for (threads, batch) in [(1, 2), (1, 7), (4, 1), (4, 3), (8, 7)] {
            assert_eq!(
                logits(&model, &PROMPT, threads, batch),
                expected,
                "threads {threads} batch {batch}"
            );
        }
        // Larger batches decode each weight row ahead of the multiply. That
        // adds the same numbers in another order, so only rounding differs.
        // The thread count still changes nothing.
        let wide = logits(&model, &LONG_PROMPT, 1, 32);
        let narrow: Vec<f64> = logits(&model, &LONG_PROMPT, 1, 1)
            .iter()
            .map(|v| *v as f64)
            .collect();
        assert!(
            relative_error(&wide, &narrow) < 1e-4,
            "{}",
            relative_error(&wide, &narrow)
        );
        for (threads, batch) in [(4, 32), (8, 32), (3, 16)] {
            let again = logits(&model, &LONG_PROMPT, threads, batch);
            if batch == 32 {
                assert_eq!(again, wide, "threads {threads} batch {batch}");
            } else {
                assert!(relative_error(&again, &narrow) < 1e-4);
            }
        }
        // Reading prompts on more threads than generating changes nothing.
        let config = SessionConfig {
            n_ctx: 2048,
            threads: 1,
            batch_threads: 5,
            batch: 32,
            cache: CacheType::F32,
            ..Default::default()
        };
        let mut split = Session::new(Arc::clone(&model), config).unwrap();
        assert_eq!((split.threads(), split.batch_threads()), (1, 5));
        split.eval(&LONG_PROMPT).unwrap();
        assert_eq!(split.logits(), logits(&model, &LONG_PROMPT, 1, 32));
        split.eval(&[3]).unwrap();
        let mut whole = LONG_PROMPT.to_vec();
        whole.push(3);
        assert!(
            relative_error(
                split.logits(),
                &logits(&model, &whole, 1, 1)
                    .iter()
                    .map(|v| *v as f64)
                    .collect::<Vec<_>>()
            ) < 1e-4
        );

        // Feeding the prompt in pieces is the same as feeding it at once.
        let mut session = session(&model, 2, 4, None);
        session.eval(&PROMPT[..4]).unwrap();
        session.eval(&PROMPT[4..5]).unwrap();
        session.eval(&[]).unwrap();
        session.eval(&PROMPT[5..]).unwrap();
        assert_eq!(session.logits(), expected);
        assert_eq!(session.tokens(), PROMPT);
    }
}

/// Random tokens of a vocabulary of 40.
fn random_tokens(rng: &mut Rng, n: usize) -> Vec<u32> {
    (0..n).map(|_| (rng.next() % 40) as u32).collect()
}

/// Layers that attend over a window free what falls behind it, once a
/// session says where its answers start. Nothing else may change: prompts,
/// answers and cut-backs of any kind give the logits of a session that keeps
/// its whole cache, up to the rounding of tokens that are read again.
#[test]
fn windowed_models_free_their_cache_without_changing_anything() {
    let models = [
        ("gemma2", 3),
        ("gemma2", 40),
        ("gemma4", 3),
        ("gpt-oss", 3),
        ("gpt-oss", 64),
        ("lfm3", 3),
        ("quark", 3),
        ("muse-glimmer", 40),
        ("domynedge", 3),
        ("aion", 3),
        ("dots3note", 5),
        ("beam", 40),
        ("mimo2", 3),
    ];
    on_every_core(&models, |&(arch, window)| {
        let spec = TinyModel {
            window,
            ..TinyModel::new(arch, TensorType::F32)
        };
        let model = load(&spec);
        let mut saved = 0;
        for seed in 1..=4 {
            let mut rng = Rng(seed * 7919 + 13);
            let mut free = session(&model, 1, 32, None);
            let mut whole = session(&model, 1, 32, None);
            for step in 0..24 {
                let len = free.tokens().len();
                match rng.next() % 10 {
                    // A prompt that keeps a random part of the context.
                    0..=4 => {
                        // Often most of a long context, sometimes little.
                        let keep = (rng.next() as usize) % (len + 1);
                        let keep = if rng.next() % 3 == 0 { keep } else { len };
                        let added = 1 + (rng.next() as usize) % 500;
                        let tokens = random_tokens(&mut rng, added.min(1800 - keep.min(1799)));
                        free.truncate(keep);
                        whole.truncate(keep);
                        free.start_prompt();
                        free.eval(&tokens).unwrap();
                        free.start_answer();
                        whole.eval(&tokens).unwrap();
                    }
                    // An answer, a token at a time.
                    5..=8 => {
                        for token in random_tokens(&mut rng, 1 + step % 25) {
                            if free.tokens().len() >= 1900 {
                                break;
                            }
                            free.eval(&[token]).unwrap();
                            whole.eval(&[token]).unwrap();
                        }
                    }
                    // A cut-back to anywhere, then one more token.
                    _ => {
                        if len == 0 {
                            continue;
                        }
                        let keep = (rng.next() as usize) % len;
                        free.truncate(keep);
                        whole.truncate(keep);
                        free.eval(&[7]).unwrap();
                        whole.eval(&[7]).unwrap();
                    }
                }
                assert_eq!(free.tokens(), whole.tokens());
                let expected: Vec<f64> = whole.logits().iter().map(|v| *v as f64).collect();
                let error = relative_error(free.logits(), &expected);
                assert!(
                    error < 1e-3,
                    "{arch} window {window} seed {seed} step {step}: {error}"
                );
                saved = saved.max(whole.cache_bytes().saturating_sub(free.cache_bytes()));
            }
        }
        assert!(
            saved > 0,
            "{arch} window {window}: nothing was freed in any step"
        );
    });
}

/// Context shifts of models with windows. Where the window's data is still
/// there the result is that of a cache kept whole. Where it is not, the
/// tokens that stay are read again, as if they had never been with the
/// removed ones.
#[test]
fn windowed_models_shift_their_context() {
    let spec = TinyModel {
        window: 3,
        ..TinyModel::new("gemma2", TensorType::F32)
    };
    let model = load(&spec);
    let mut rng = Rng(99);
    let prompt = random_tokens(&mut rng, 1000);

    // Nothing the window needs was freed: the shift is the same as with a
    // whole cache.
    let mut free = session(&model, 1, 32, None);
    let mut whole = session(&model, 1, 32, None);
    free.start_prompt();
    free.eval(&prompt).unwrap();
    free.start_answer();
    whole.eval(&prompt).unwrap();
    free.shift(50, 400);
    whole.shift(50, 400);
    assert_eq!(free.tokens(), whole.tokens());
    for token in random_tokens(&mut rng, 20) {
        free.eval(&[token]).unwrap();
        whole.eval(&[token]).unwrap();
    }
    let expected: Vec<f64> = whole.logits().iter().map(|v| *v as f64).collect();
    assert!(relative_error(free.logits(), &expected) < 1e-3);
    assert!(free.cache_bytes() < whole.cache_bytes());

    // A window as wide as the kept start needs more than was kept: the
    // shift reads the kept tokens again.
    let spec = TinyModel {
        window: 300,
        ..TinyModel::new("gemma2", TensorType::F32)
    };
    let model = load(&spec);
    let prompt = random_tokens(&mut rng, 1400);
    let mut free = session(&model, 1, 32, None);
    free.start_prompt();
    free.eval(&prompt).unwrap();
    free.start_answer();
    free.shift(800, 500);
    let kept: Vec<u32> = [&prompt[..800], &prompt[1300..]].concat();
    assert_eq!(free.tokens(), kept);
    let mut fresh = session(&model, 1, 32, None);
    fresh.eval(&kept).unwrap();
    for token in [5, 9, 30] {
        free.eval(&[token]).unwrap();
        fresh.eval(&[token]).unwrap();
    }
    let expected: Vec<f64> = fresh.logits().iter().map(|v| *v as f64).collect();
    assert!(relative_error(free.logits(), &expected) < 1e-3);
}

#[test]
fn rolling_back_restores_an_earlier_state() {
    for arch in ["qwen2", "mistral-large4", "minimax-m3"] {
        let model = load(&TinyModel::new(arch, TensorType::Q8_0));
        let mut session = session(&model, 2, 4, None);
        session.eval(&PROMPT).unwrap();
        session.truncate(6);
        assert_eq!(session.tokens(), &PROMPT[..6]);
        session.eval(&[33, 34]).unwrap();

        let mut replay = PROMPT[..6].to_vec();
        replay.extend([33, 34]);
        assert_eq!(session.logits(), logits(&model, &replay, 2, 4), "{arch}");

        session.clear();
        assert!(session.tokens().is_empty());
        assert_eq!(session.cache_bytes(), 0);
        session.eval(&PROMPT).unwrap();
        assert_eq!(session.logits(), logits(&model, &PROMPT, 2, 4), "{arch}");
    }
}

/// A model with an indexer, in floats and with one layer, or two where the
/// first has none. It chooses `top` positions, or blocks of two.
fn indexed(arch: &'static str, top: usize) -> TinyModel {
    TinyModel {
        n_layer: if arch == "minimax-m3" { 2 } else { 1 },
        index_top: top,
        ..TinyModel::new(arch, TensorType::F32)
    }
}

#[test]
fn an_indexer_hides_what_it_does_not_choose() {
    for arch in ["deepseek32", "mistral-large4", "minimax-m3"] {
        // Room for every position, for all but one block, and for few.
        let room = if arch == "minimax-m3" { 5 } else { 9 };
        let [all, most, few] = [room, room - 1, 2].map(|top| {
            let model = load(&indexed(arch, top));
            assert_eq!(model.config().indexer.unwrap().top, top);
            let expected = oracle::logits(&model, &PROMPT);
            let got = logits(&model, &PROMPT, 2, 4);
            assert!(relative_error(&got, &expected) < 2e-4, "{arch} {top}");
            got
        });
        assert_ne!(all, most, "{arch}");
        assert_ne!(most, few, "{arch}");
    }
}

/// A context that can not get longer than what is always chosen needs no
/// indexer, and keeps nothing for it.
#[test]
fn short_contexts_keep_no_keys_of_an_indexer() {
    for arch in ["deepseek32", "minimax-m3"] {
        let spec = indexed(arch, 8);
        let reach = if arch == "minimax-m3" { 16 } else { 8 };
        let model = load(&spec);
        assert_eq!(model.config().indexer.unwrap().reach(), reach);
        let with = |n_ctx: usize| {
            let config = SessionConfig {
                n_ctx,
                threads: 2,
                cache: CacheType::F32,
                ..Default::default()
            };
            let mut session = Session::new(Arc::clone(&model), config).unwrap();
            session.eval(&PROMPT[..8]).unwrap();
            session
        };
        let (mut short, mut long) = (with(reach), with(reach + 1));
        // The long one has a key of eight floats for each position.
        let keys = CHUNK_POSITIONS * 8 * std::mem::size_of::<f32>();
        assert_eq!(long.cache_bytes() - short.cache_bytes(), keys, "{arch}");
        // It sees all the same, as long as it fits.
        assert_eq!(short.logits(), long.logits(), "{arch}");
        let file = saved(&short);
        for session in [&mut short, &mut long] {
            session.truncate(4);
            session.eval(&PROMPT[4..7]).unwrap();
        }
        assert_eq!(short.logits(), long.logits(), "{arch}");
        // But it can not go on from one that has no keys.
        let error = long.restore(&mut &file[..]).unwrap_err().to_string();
        assert!(error.contains("another"), "{error}");
        short.restore(&mut &file[..]).unwrap();
        assert_eq!(short.tokens(), &PROMPT[..8]);
    }
}

#[test]
fn mixtures_can_be_cut_back() {
    for arch in MIXTURES {
        let model = load(&TinyModel::new(arch, TensorType::Q8_0));
        let mut session = session(&model, 2, 4, None);
        session.eval(&PROMPT).unwrap();
        session.truncate(4);
        session.eval(&[33, 34]).unwrap();
        let mut replay = PROMPT[..4].to_vec();
        replay.extend([33, 34]);
        assert_eq!(session.logits(), logits(&model, &replay, 2, 4), "{arch}");
    }
}

#[test]
fn new_layer_kinds_batch_and_thread_exactly() {
    // Batches below the tile route compute each token the same way, so the
    // convolution state, shared caches and skipped rows must not change a
    // bit of the result.
    for arch in [
        "gemma4",
        "lfm2",
        "lfm3",
        "quark",
        "qwen2moe",
        "lfm2moe",
        "olmoe",
        "granitemoe",
        "deepseek",
        "deepseek2",
        "rwkv6",
        "rwkv7",
        "kimi-linear",
        "bailingmoe3",
        "deepseek32",
        "glm-dsa",
        "mistral-large4",
        "dots3note",
        "minimax-m3",
        "arctic",
        "grovemoe",
        "mimo2",
        "muse-spark",
        "ergo",
        "smallthinker",
    ] {
        for ty in [TensorType::F32, TensorType::Q8_0] {
            let model = load(&TinyModel::new(arch, ty));
            let expected = logits(&model, &PROMPT, 1, 1);
            for (threads, batch) in [(1, 2), (1, 7), (4, 3), (3, 5)] {
                assert_eq!(
                    logits(&model, &PROMPT, threads, batch),
                    expected,
                    "{arch} {} threads {threads} batch {batch}",
                    ty.name()
                );
            }
            // Large batches add in another order, so only rounding differs.
            // Where weights have 8 bits, so has what they are multiplied
            // with. In about one model of ten, one of those values lies so
            // close to an edge that the last bit of a sum decides, and which
            // models these are depends on the processor. So others with the
            // same layers may stand in. A fault would show in all of them.
            let agrees = |more: u64| {
                let mut spec = TinyModel::new(arch, ty);
                spec.seed += more;
                let model = load(&spec);
                let wide = logits(&model, &LONG_PROMPT, 3, 32);
                let narrow = logits(&model, &LONG_PROMPT, 1, 1);
                let narrow: Vec<f64> = narrow.iter().map(|v| *v as f64).collect();
                relative_error(&wide, &narrow) < 1e-3
            };
            let models = if ty == TensorType::F32 { 1 } else { 4 };
            assert!((0..models).any(agrees), "{arch} {}", ty.name());
        }
    }
}

#[test]
fn new_layer_kinds_stay_close_to_the_oracle_when_quantized() {
    for arch in [
        "gemma4", "lfm2", "lfm3", "quark", "qwen3moe", "lfm2moe", "deepseek",
    ] {
        for ty in [TensorType::Q8_0, TensorType::Q4_0, TensorType::Q4K] {
            let model = load(&TinyModel::new(arch, ty));
            let expected = oracle::logits(&model, &PROMPT);
            let error = relative_error(&logits(&model, &PROMPT, 2, 4), &expected);
            assert!(error < 0.08, "{arch} {}: error {error}", ty.name());
        }
    }
}

#[test]
fn latent_attention_matches_the_oracle_when_quantized() {
    // Each file layout, in formats with small and large blocks. The large
    // ones make the heads wide enough to spread over threads.
    for ty in [
        TensorType::Q8_0,
        TensorType::Q4_0,
        TensorType::Q4K,
        TensorType::Q6K,
    ] {
        let mut specs = vec![TinyModel::new("deepseek2", ty)];
        specs.extend(deepseek2_variants(ty));
        for (index, spec) in specs.iter_mut().enumerate() {
            // Without rounding activations, only float precision separates
            // the engine from the oracle, whatever the weight format.
            let model = load(spec);
            let expected = oracle::logits(&model, &PROMPT);
            let mut session = session(&model, 3, 4, Some(kernels::exact()));
            session.eval(&PROMPT).unwrap();
            let error = relative_error(session.logits(), &expected);
            assert!(
                error < 2e-4,
                "{} variant {index} exact: error {error}",
                ty.name()
            );

            // Rounded activations add a percent or so, and more in these
            // models, whose random weights make them sensitive: rounding one
            // activation the other way can move the logits by a few percent,
            // or change a choice of experts. So this part runs without
            // experts, on the formats whose random weights stay small, with
            // a margin. A misread layout or a misplaced head is off by far
            // more.
            if ty == TensorType::Q6K {
                continue;
            }
            spec.experts = 0;
            let model = load(spec);
            let expected = oracle::logits(&model, &PROMPT);
            for (threads, batch) in [(1, 1), (4, 4), (3, 32)] {
                let error = relative_error(&logits(&model, &PROMPT, threads, batch), &expected);
                assert!(
                    error < 0.12,
                    "{} variant {index} threads {threads} batch {batch}: error {error}",
                    ty.name()
                );
            }
        }
    }
}

#[test]
fn latent_attention_batches_and_threads_exactly() {
    // Below the tile route every token is computed the same way, so how
    // the prompt is split and spread must not change a bit.
    for ty in [TensorType::F32, TensorType::Q8_0, TensorType::Q4K] {
        for spec in deepseek2_variants(ty) {
            let model = load(&spec);
            let expected = logits(&model, &PROMPT, 1, 1);
            for (threads, batch) in [(1, 2), (1, 7), (4, 3), (3, 5)] {
                assert_eq!(
                    logits(&model, &PROMPT, threads, batch),
                    expected,
                    "{} threads {threads} batch {batch}",
                    ty.name()
                );
            }
            // Large batches add in another order. With rounded activations
            // that can round one of them the other way, which in a model this
            // small moves the logits by a percent or two. The exact kernels
            // show what is left of the reordering.
            let exact = |threads, batch| {
                let mut session = session(&model, threads, batch, Some(kernels::exact()));
                session.eval(&LONG_PROMPT).unwrap();
                session.logits().to_vec()
            };
            let narrow: Vec<f64> = exact(1, 1).iter().map(|v| *v as f64).collect();
            let error = relative_error(&exact(3, 32), &narrow);
            assert!(error < 1e-5, "{}: error {error}", ty.name());
        }
    }
}

#[test]
fn group_limited_routing_changes_the_choice() {
    // The V3 variant keeps two of four groups. Letting every group in must
    // change the result, or the test above would not cover the groups.
    let v3 = deepseek2_variants(TensorType::F32).remove(1);
    assert_eq!(v3.expert_groups, 4);
    let mut open = v3.clone();
    open.expert_groups = 0;
    let (grouped, ungrouped) = (load(&v3), load(&open));
    let routing = grouped.config().routing.unwrap();
    assert_eq!((routing.groups, routing.groups_used), (4, 2));
    let expected = oracle::logits(&grouped, &PROMPT);
    let unexpected = oracle::logits(&ungrouped, &PROMPT);
    assert!(relative_error(&logits(&grouped, &PROMPT, 2, 4), &expected) < 2e-4);
    assert!(relative_error(&logits(&ungrouped, &PROMPT, 2, 4), &unexpected) < 2e-4);
    assert!(relative_error(&logits(&grouped, &PROMPT, 2, 4), &unexpected) > 1e-3);
}

#[test]
fn latent_attention_caches_one_row_per_position() {
    // A layer's cache holds the rotary key and the latent, and no values.
    let spec = TinyModel::new("deepseek2", TensorType::F32);
    let model = load(&spec);
    let layer = &model.config().layers[0];
    assert_eq!(
        (layer.n_head_kv, layer.head_dim),
        (1, spec.rope_dims + spec.kv_rank)
    );
    let mut session = session(&model, 1, 4, None);
    session.eval(&PROMPT).unwrap();
    let row = (spec.rope_dims + spec.kv_rank) * std::mem::size_of::<f32>();
    assert_eq!(session.cache_bytes(), spec.n_layer * CHUNK_POSITIONS * row);
}

#[test]
fn convolution_state_survives_rolling_back() {
    // Long enough to pass two checkpoints of the convolution state.
    let tokens: Vec<u32> = (0..600u32).map(|i| 3 + (i * 7) % 37).collect();
    let next = [30, 31, 32];
    for arch in ["lfm2", "lfm3", "quark"] {
        let model = load(&TinyModel::new(arch, TensorType::F32));
        let mut session = session(&model, 2, 5, None);
        session.eval(&tokens).unwrap();
        let full_size = session.cache_bytes();
        // Short cuts stay within the recent inputs. Long ones restore a
        // checkpoint and read the tokens after it again.
        for len in [599, 596, 520, 300, 256, 255, 3, 0] {
            session.truncate(len);
            assert_eq!(session.tokens(), &tokens[..len]);
            session.eval(&next).unwrap();
            let mut expected = tokens[..len].to_vec();
            expected.extend(next);
            assert_eq!(
                session.logits(),
                logits(&model, &expected, 2, 5),
                "{arch} cut to {len}"
            );
            // Back to the whole context for the next cut.
            session.truncate(len);
            session.eval(&tokens[len..]).unwrap();
            assert_eq!(session.logits(), logits(&model, &tokens, 2, 5));
        }
        assert_eq!(session.cache_bytes(), full_size);
        session.clear();
        assert!(session.cache_bytes() < full_size / 4);
    }
}

/// The models with Mamba blocks, in weights of type `ty`.
fn mamba_models(ty: TensorType) -> Vec<TinyModel> {
    let mut falcon = TinyModel::new("mamba", ty);
    falcon.ssm_norms = true;
    // With the first seed's weights, an activation of these two lies so
    // close to the edge between two 8-bit values that the last bit of a
    // sum decides. It is another one in a batch than alone on ARM.
    let mut beside = TinyModel::new("falcon-h1", ty);
    beside.seed = 5;
    let mut jamba = TinyModel::new("jamba", ty);
    jamba.seed = 2;
    vec![
        TinyModel::new("mamba", ty),
        falcon,
        TinyModel::new("mamba2", ty),
        TinyModel::new("granitehybrid", ty),
        jamba,
        beside,
        TinyModel::new("nemotron_h", ty),
        TinyModel::new("nemotron_h_moe", ty),
    ]
}

#[test]
fn mamba_models_match_the_oracle() {
    for spec in mamba_models(TensorType::F32) {
        let model = load(&spec);
        // The long prompt fills batches that take the tile route.
        for tokens in [&PROMPT[..], &LONG_PROMPT[..]] {
            let expected = oracle::logits(&model, tokens);
            for (threads, batch) in [(1, 1), (1, 4), (3, 32)] {
                let got = logits(&model, tokens, threads, batch);
                let error = relative_error(&got, &expected);
                assert!(
                    error < 2e-4,
                    "{} norms {} {} tokens, threads {threads} batch {batch}: error {error}",
                    spec.arch,
                    spec.ssm_norms,
                    tokens.len()
                );
            }
        }
    }
}

#[test]
fn quantized_mamba_models_stay_close_to_the_oracle() {
    for ty in [TensorType::Q8_0, TensorType::Q4_0, TensorType::Q4K] {
        for spec in mamba_models(ty) {
            let model = load(&spec);
            let expected = oracle::logits(&model, &PROMPT);
            let error = relative_error(&logits(&model, &PROMPT, 2, 4), &expected);
            assert!(error < 0.08, "{} {}: error {error}", spec.arch, ty.name());
        }
    }
}

#[test]
fn logits_of_every_token_are_those_of_every_prefix() {
    let mut specs = mamba_models(TensorType::Q8_0);
    specs.extend(ARCHS.map(|arch| TinyModel::new(arch, TensorType::Q8_0)));
    for spec in specs {
        let model = load(&spec);
        // Batches of seven and one token stay below the tile route, so the
        // scores are the same to the last bit.
        for batch in [7, 1] {
            let mut whole = session(&model, 2, batch, None);
            let mut rows = Vec::new();
            whole.eval(&PROMPT[..2]).unwrap();
            whole
                .eval_each(&PROMPT[2..], |index, logits| {
                    assert_eq!(index, rows.len());
                    rows.push(logits.to_vec());
                })
                .unwrap();
            assert_eq!(rows.len(), PROMPT.len() - 2);
            for (index, row) in rows.iter().enumerate() {
                let expected = logits(&model, &PROMPT[..index + 3], 1, 1);
                assert_eq!(*row, expected, "{} token {index}", spec.arch);
            }
            // The last token's are kept, and the context goes on as usual.
            assert_eq!(whole.logits(), &rows[rows.len() - 1][..]);
            whole.eval(&[3]).unwrap();
            let mut longer = PROMPT.to_vec();
            longer.push(3);
            assert_eq!(
                whole.logits(),
                logits(&model, &longer, 1, 1),
                "{}",
                spec.arch
            );
        }
        // More tokens than are computed together, in one batch. A sum's last
        // bit may then differ, and where an activation lies between two
        // 8-bit values that decides which one it becomes. So this only
        // tells the tokens apart.
        let mut whole = session(&model, 3, 32, None);
        let mut rows = Vec::new();
        whole
            .eval_each(&LONG_PROMPT[..21], |_, logits| rows.push(logits.to_vec()))
            .unwrap();
        for (index, row) in rows.iter().enumerate().step_by(5) {
            let expected: Vec<f64> = logits(&model, &LONG_PROMPT[..index + 1], 1, 1)
                .iter()
                .map(|&v| v as f64)
                .collect();
            let error = relative_error(row, &expected);
            assert!(error < 0.05, "{} token {index}: {error}", spec.arch);
        }
        assert_eq!(whole.logits(), &rows[20][..]);
    }
}

#[test]
fn some_of_the_logits_are_those_among_all_of_them() {
    for spec in ARCHS.map(|arch| TinyModel::new(arch, TensorType::Q8_0)) {
        let model = load(&spec);
        let mut session = session(&model, 2, 8, None);
        let mut state = Vec::new();
        session
            .eval_hidden(Input::Tokens(&PROMPT), |_, row| state = row.to_vec())
            .unwrap();
        let all = session.logits_of(&state).unwrap();
        let n = all.len() as u32;
        let some = session
            .logits_among(&state, &[n - 1..n, 2..7, 3..3, 0..1])
            .unwrap();
        let mut expected = vec![all[n as usize - 1]];
        expected.extend_from_slice(&all[2..7]);
        expected.push(all[0]);
        assert_eq!(some, expected, "{}", spec.arch);
        assert!(session.logits_among(&state, &[0..1, 0..n + 1]).is_err());
        assert!(session.logits_among(&state[1..], &[0..1, 1..2]).is_err());
    }
}

#[test]
fn mamba_models_batch_and_thread_exactly() {
    // The scan runs every token in order whatever the batch, and threads
    // split it by heads, so neither changes a bit of the result below the
    // batches that take the tile route.
    for ty in [TensorType::F32, TensorType::Q8_0] {
        for spec in mamba_models(ty) {
            let model = load(&spec);
            let expected = logits(&model, &PROMPT, 1, 1);
            for (threads, batch) in [(1, 2), (1, 7), (4, 3), (3, 5), (8, 1)] {
                assert_eq!(
                    logits(&model, &PROMPT, threads, batch),
                    expected,
                    "{} {} threads {threads} batch {batch}",
                    spec.arch,
                    ty.name()
                );
            }
            let wide = logits(&model, &LONG_PROMPT, 3, 32);
            let narrow: Vec<f64> = logits(&model, &LONG_PROMPT, 1, 1)
                .iter()
                .map(|v| *v as f64)
                .collect();
            let error = relative_error(&wide, &narrow);
            assert!(error < 1e-3, "{} {}: error {error}", spec.arch, ty.name());
        }
    }
}

#[test]
fn recurrent_state_survives_rolling_back() {
    // A chat: a prompt, a reply generated one token at a time, then cuts
    // back into the reply, to the end of the prompt, and before it. The
    // session restores the state saved at the end of a prompt, or starts
    // over, and reads the tokens after it again.
    let prompt: Vec<u32> = (0..50u32).map(|i| 3 + (i * 7) % 37).collect();
    let reply = [30, 31, 32, 33];
    let next = [34, 35];
    let mut specs = mamba_models(TensorType::F32);
    let delta_nets = ["qwen35", "kimi-linear", "bailingmoe3"];
    specs.extend(delta_nets.map(|arch| TinyModel::new(arch, TensorType::F32)));
    for spec in specs {
        let model = load(&spec);
        let mut session = session(&model, 2, 5, None);
        session.eval(&prompt).unwrap();
        for token in reply {
            session.eval(&[token]).unwrap();
        }
        let mut context = prompt.clone();
        context.extend(reply);
        for len in [53, 50, 49, 20, 0] {
            session.truncate(len);
            assert_eq!(session.tokens(), &context[..len]);
            session.eval(&next).unwrap();
            let mut expected = context[..len].to_vec();
            expected.extend(next);
            assert_eq!(
                session.logits(),
                logits(&model, &expected, 2, 5),
                "{} cut to {len}",
                spec.arch
            );
            // Back to the whole conversation for the next cut.
            session.truncate(len);
            session.eval(&context[len..]).unwrap();
            assert_eq!(session.logits(), logits(&model, &context, 2, 5));
        }
        // The state and the copies saved at prompt ends, which are a few.
        let state = session.cache_bytes();
        session.clear();
        assert!(session.cache_bytes() < state);
    }
}

#[test]
fn rwkv_models_stay_close_to_the_oracle_when_quantized() {
    for arch in ["rwkv6", "rwkv7"] {
        for ty in QUANT_TYPES {
            let model = load(&TinyModel::new(arch, ty));
            let expected = oracle::logits(&model, &PROMPT);
            // Without rounding activations, only float precision separates
            // the engine from the oracle, whatever the weight format.
            let mut exact = session(&model, 2, 4, Some(kernels::exact()));
            exact.eval(&PROMPT).unwrap();
            let error = relative_error(exact.logits(), &expected);
            assert!(error < 2e-4, "{arch} {} exact: error {error}", ty.name());
            // Rounding activations to 8 bits costs more here than in other
            // blocks. Each head's output is normalized, which magnifies the
            // small errors of a quiet head. A wrong bit layout would still
            // be off by far more.
            let error = relative_error(&logits(&model, &PROMPT, 2, 4), &expected);
            assert!(error < 0.3, "{arch} {}: error {error}", ty.name());
        }
    }
}

#[test]
fn rwkv_state_survives_rolling_back() {
    // Prompts of several lengths, read one after another as a chat would,
    // leave saved states behind. Each cut restores one, or starts over,
    // and reads the tokens after it again.
    let tokens: Vec<u32> = (0..90u32).map(|i| 1 + (i * 7) % 39).collect();
    let next = [30, 31, 32];
    for arch in ["rwkv6", "rwkv7"] {
        let model = load(&TinyModel::new(arch, TensorType::F32));
        let mut session = session(&model, 2, 5, None);
        for end in [20, 50, 51, 90] {
            let start = session.tokens().len();
            session.eval(&tokens[start..end]).unwrap();
        }
        let full_size = session.cache_bytes();
        for len in [89, 60, 50, 49, 20, 7, 0] {
            session.truncate(len);
            assert_eq!(session.tokens(), &tokens[..len]);
            session.eval(&next).unwrap();
            let mut expected = tokens[..len].to_vec();
            expected.extend(next);
            assert_eq!(
                session.logits(),
                logits(&model, &expected, 2, 5),
                "{arch} cut to {len}"
            );
            session.truncate(len);
            session.eval(&tokens[len..]).unwrap();
            assert_eq!(session.logits(), logits(&model, &tokens, 2, 5));
        }
        assert!(session.cache_bytes() <= full_size + 3 * model_state_bytes(&model));
        session.clear();
        assert_eq!(session.cache_bytes(), model_state_bytes(&model));
    }
}

/// Bytes of one copy of every block's recurrent state.
fn model_state_bytes(model: &Model) -> usize {
    let c = model.config();
    let per_block = 2 * c.n_embd + c.n_embd * c.rwkv.map_or(0, |rwkv| rwkv.head_size);
    c.n_layer * per_block * 4
}

#[test]
fn shifting_the_context_matches_a_fresh_start_in_one_layer() {
    // With one layer, every key and value depends only on its own token and
    // position, so after a shift the session holds exactly what a fresh one
    // reading the kept tokens would. Rotating keys back must get there.
    let tokens: Vec<u32> = (0..300u32).map(|i| 3 + (i * 7) % 37).collect();
    // Hunyuan's keys are normalized after they are rotated. GPT-2's carry
    // their position another way, so its tokens are read again. Bloom's carry
    // none, so there is nothing to undo.
    for arch in [
        "llama",
        "qwen3",
        "gemma3",
        "lfm2",
        "smollm3",
        "deepseek2",
        "hunyuan-dense",
        "gpt2",
        "bloom",
        "refact",
        "minicpm3",
        "talkie",
        "hunyuan_vl",
        "sensenova_u1",
        "deepseek32",
        "mistral-large4",
        "dots3note",
        "minimax-m3",
        "arctic",
        "beam",
        "laguna",
        "mimo2",
    ] {
        let mut spec = TinyModel::new(arch, TensorType::F32);
        spec.n_layer = 1;
        spec.rope_factors |= arch == "llama";
        // So that the layer has an indexer.
        spec.dense_lead = 0;
        let model = load(&spec);
        let mut session = session(&model, 2, 8, None);
        session.eval(&tokens).unwrap();
        session.shift(3, 260);
        let mut kept = tokens[..3].to_vec();
        kept.extend(&tokens[263..]);
        assert_eq!(session.tokens(), kept);
        session.eval(&[30, 31]).unwrap();
        kept.extend([30, 31]);
        let fresh: Vec<f64> = logits(&model, &kept, 2, 8)
            .iter()
            .map(|v| *v as f64)
            .collect();
        let error = relative_error(session.logits(), &fresh);
        assert!(error < 1e-4, "{arch}: error {error}");
    }
}

#[test]
fn a_long_context_crosses_cache_chunks() {
    for arch in ["llama", "deepseek2", "deepseek32", "minimax-m3"] {
        let mut spec = TinyModel::new(arch, TensorType::F32);
        spec.n_layer = if arch == "llama" { 1 } else { 2 };
        // Blocks of positions do not end where chunks do.
        spec.index_top *= 10;
        let model = load(&spec);
        let tokens: Vec<u32> = (0..600u32).map(|i| 3 + (i * 7 + i / 11) % 37).collect();
        let expected = oracle::logits(&model, &tokens);
        let got = logits(&model, &tokens, 4, 32);
        let error = relative_error(&got, &expected);
        assert!(error < 5e-4, "{arch}: error {error}");
        // The tokens of larger batches go through blocks of positions, which
        // start at the same places whatever the batch.
        assert_eq!(logits(&model, &tokens, 2, 20), got, "{arch}");
        // Those of small ones go through all positions one after the other.
        let few = logits(&model, &tokens, 2, 7);
        let error = relative_error(&few, &expected);
        assert!(error < 5e-4, "{arch}: error {error} in small batches");
        // One token at a time on more threads than tokens: threads take the
        // blocks of a long row of latent attention apart, and the result
        // has to be the same to the bit.
        assert_eq!(logits(&model, &tokens, 4, 1), few, "{arch} one by one");
    }
}

/// The time attention takes for the last tokens of a context, token by token
/// and block by block, in nanoseconds per token, position and query head. Run
/// it alone and in release mode:
///
/// `cargo test --release --lib attention_speed -- --ignored --nocapture`
///
/// `SMALLM_TEST_THREADS` sets the threads, one of them if it is not set.
#[test]
#[ignore = "prints timings"]
fn attention_speed() {
    let threads = std::env::var("SMALLM_TEST_THREADS").ok();
    let threads = threads.and_then(|n| n.parse().ok()).unwrap_or(1);
    // Llama 3.2 1B's heads, Qwen3 0.6B's, Gemma 3 1B's, and GPT-2's.
    for (heads, shared, width) in [(32, 8, 64), (16, 8, 128), (4, 1, 256), (12, 12, 64)] {
        let mut spec = TinyModel::new("llama", TensorType::F32);
        (spec.n_head, spec.n_head_kv, spec.n_embd) = (heads, shared, heads * width);
        let model = load(&spec);
        for cache in [CacheType::F16, CacheType::Q8, CacheType::Q4] {
            for len in [64, 256, 1024, 4096] {
                let mut line = format!("{heads:>3} heads, {shared:>2} shared, {width:>3} wide, ");
                line += &format!("{cache:?} {len:>5} positions:");
                for batch in [7, 64] {
                    let mut best = f64::MAX;
                    let config = SessionConfig {
                        n_ctx: len,
                        threads,
                        batch,
                        cache,
                        ..Default::default()
                    };
                    let mut session = Session::new(Arc::clone(&model), config).unwrap();
                    let mut rng = Rng(5);
                    let tokens = random_tokens(&mut rng, len);
                    session.eval(&tokens[..len - 64]).unwrap();
                    for _ in 0..if len > 1024 { 7 } else { 25 } {
                        session.truncate(len - 64);
                        session.set_profiling(true);
                        session.eval(&tokens[len - 64..]).unwrap();
                        let profile = session.profile().unwrap();
                        let time = profile.phases[Phase::Attention as usize].as_secs_f64();
                        best = best.min(time);
                    }
                    // The last block computes the last token alone.
                    let work = (spec.n_layer - 1) * 64 * len * heads;
                    line += &format!("  {:.3}", best * 1e9 / work as f64);
                }
                println!("{line}");
            }
        }
    }
}

#[test]
fn a_sliding_window_hides_older_positions() {
    let mut unlimited = TinyModel::new("gemma3", TensorType::F32);
    unlimited.n_layer = 6;
    let mut wide = unlimited.clone();
    wide.window = 64;
    let mut narrow = unlimited.clone();
    narrow.window = 2;

    // A window wider than the context changes only the rotary base of the
    // windowed layers, which the synthetic model sets equal to the global.
    let reference = logits(&load(&unlimited), &PROMPT, 1, 4);
    assert_eq!(logits(&load(&wide), &PROMPT, 1, 4), reference);
    assert_ne!(logits(&load(&narrow), &PROMPT, 1, 4), reference);

    let model = load(&narrow);
    let windows: Vec<usize> = model
        .config()
        .layers
        .iter()
        .map(|layer| layer.window)
        .collect();
    assert_eq!(windows, [2, 2, 2, 2, 2, 0]);
}

#[test]
fn limits_are_enforced() {
    let model = load(&TinyModel::new("llama", TensorType::F32));
    let config = SessionConfig {
        n_ctx: 4,
        threads: 1,
        ..Default::default()
    };
    let mut session = Session::new(Arc::clone(&model), config).unwrap();
    assert_eq!(session.n_ctx(), 4);
    session.eval(&[1, 2, 3]).unwrap();
    assert!(matches!(
        session.eval(&[4, 5]),
        Err(Error::ContextFull {
            n_ctx: 4,
            needed: 5
        })
    ));
    // A rejected call leaves the context as it was.
    assert_eq!(session.tokens(), [1, 2, 3]);
    session.eval(&[4]).unwrap();
    assert!(matches!(
        session.eval(&[40]),
        Err(Error::ContextFull { .. })
    ));

    // As long as the model was trained for, up to a limit unless all of it is
    // wanted.
    for (arch, wanted, n_ctx) in [
        ("llama", 0, 512),
        ("rwkv7", 0, 4096),
        ("rwkv7", WHOLE_CONTEXT, 1 << 20),
    ] {
        let config = SessionConfig {
            n_ctx: wanted,
            threads: 1,
            ..Default::default()
        };
        let model = load(&TinyModel::new(arch, TensorType::F32));
        assert_eq!(
            Session::new(model, config).unwrap().n_ctx(),
            n_ctx,
            "{arch}"
        );
    }
    let mut session = Session::new(Arc::clone(&model), SessionConfig::default()).unwrap();
    assert!(matches!(session.eval(&[40]), Err(Error::Invalid(_))));
    assert!(session.tokens().is_empty());

    // Learned positions end where they were learned to.
    let model = load(&TinyModel::new("gpt2", TensorType::F32));
    let with = |n_ctx: usize| {
        let config = SessionConfig {
            n_ctx,
            threads: 1,
            ..Default::default()
        };
        Session::new(Arc::clone(&model), config)
    };
    assert!(with(2048).is_ok());
    assert!(matches!(with(2049), Err(Error::Invalid(_))));
}

#[test]
fn model_facts_are_reported() {
    let spec = TinyModel::new("qwen3", TensorType::Q4K);
    let model = load(&spec);
    let c = model.config();
    assert_eq!(
        (c.arch.as_str(), c.name.as_str()),
        ("qwen3", "tiny test model")
    );
    assert_eq!(
        (c.n_vocab, c.n_embd, c.layers[0].n_ff, c.layers[0].head_dim),
        (40, 256, 256, 64)
    );
    assert_eq!(model.tokenizer().n_tokens(), 40);
    assert!(model.n_params() > 256 * 256 * 10);
    assert_eq!(model.file_size(), spec.build().len());
    assert!(model.chat_template().is_none());
}

#[test]
fn broken_models_fail_to_load() {
    // A matrix of the wrong shape.
    let mut spec = TinyModel::new("llama", TensorType::F32);
    spec.n_ff = 64;
    let mut bytes = spec.build();
    assert!(Model::from_bytes(bytes.clone()).is_ok());
    // Claim a different embedding width than the tensors have.
    let key = b"llama.embedding_length";
    let at = bytes
        .windows(key.len())
        .position(|window| window == key)
        .unwrap()
        + key.len()
        + 4;
    bytes[at..at + 4].copy_from_slice(&64u32.to_le_bytes());
    let error = Model::from_bytes(bytes)
        .err()
        .expect("shape mismatch")
        .to_string();
    assert!(error.contains("token_embd.weight"), "{error}");

    // An architecture this engine does not run.
    let mut spec = TinyModel::new("llama", TensorType::F32);
    spec.arch = "nope";
    assert!(matches!(
        Model::from_bytes(spec.build()),
        Err(Error::Unsupported(_))
    ));
}

/// Files that lack a part only some architectures have.
#[test]
fn the_parts_of_an_architecture_must_be_there() {
    // Renames a tensor, so that it is not found.
    let without = |arch: &'static str, name: &str| {
        let mut bytes = TinyModel::new(arch, TensorType::F32).build();
        let name = name.as_bytes();
        let at = bytes.windows(name.len()).position(|window| window == name);
        let last = at.expect("the model has the tensor") + name.len() - 1;
        bytes[last] = b'_';
        Model::from_bytes(bytes)
            .err()
            .map(|error| error.to_string())
    };
    for (arch, name) in [
        ("bloom", "token_embd_norm.weight"),
        ("talkie", "blk.1.layer_output_scale.weight"),
        ("deci", "blk.1.attn_output.weight"),
        ("deci", "blk.2.ffn_norm.weight"),
        ("deci", "blk.2.ffn_down.weight"),
        ("muse-glimmer", "blk.3.ffn_norm.weight"),
        ("minicpm3", "blk.0.attn_q_a_norm.weight"),
        ("plm", "blk.1.attn_kv_b.weight"),
    ] {
        let error = without(arch, name).expect("a part is missing");
        assert!(error.contains(name), "{arch}: {error}");
    }
    // What a layer does without it need not have.
    for name in [
        "blk.1.attn_k.weight",
        "blk.2.attn_norm.weight",
        "blk.3.ffn_norm.weight",
    ] {
        assert_eq!(without("deci", name), None, "{name}");
    }
}

/// Models with a number changed, a tensor missing or a tensor of another
/// shape are refused, or run as what they say they are. Nothing panics.
#[test]
fn damaged_files_do_no_harm() {
    let both_ways = ["gemma-embedding2", "modern-bert", "llada-moe", "rnd1"];
    for arch in ARCHS.into_iter().chain(["nemotron_h_moe"]).chain(both_ways) {
        plain::damaged(&TinyModel::new(arch, TensorType::F32).build());
    }
}

/// A chat goes back into the last reply, and a regenerated answer goes
/// back to just before the last prompt token. Both find the state saved
/// there and read nothing before it again.
#[test]
fn recurrent_states_are_saved_where_chats_go_back_to() {
    let model =
        Arc::new(Model::from_bytes(TinyModel::new("mamba2", TensorType::F32).build()).unwrap());
    let config = SessionConfig {
        threads: 1,
        ..Default::default()
    };
    let mut session = Session::new(model, config).unwrap();
    let prompt: Vec<u32> = (3..13).collect();
    session.eval(&prompt).unwrap();
    assert_eq!(session.saved_positions(), [9]);
    for token in [20, 21, 22] {
        session.eval(&[token]).unwrap();
    }
    assert_eq!(session.saved_positions(), [9]);
    // Regenerating: the prompt again, its last token read afresh. Had the
    // session read the prompt again from the start, it would have saved a
    // new state at 8.
    session.truncate(9);
    assert_eq!(session.tokens(), &prompt[..9]);
    assert_eq!(session.saved_positions(), [9]);
    session.eval(&prompt[9..]).unwrap();
    // The next turn: back into the reply, which is read again from the
    // saved state, then a new prompt saves a new one.
    session.eval(&[20, 21]).unwrap();
    let next: Vec<u32> = [&prompt[..], &[20, 21, 30, 31, 32]].concat();
    session.truncate(11);
    session.eval(&next[11..]).unwrap();
    assert_eq!(session.tokens(), &next[..]);
    assert_eq!(session.saved_positions(), [next.len() - 1]);
}

/// The default cache rounds keys and values to 16-bit floats. That moves
/// the logits by about a thousandth, as in llama.cpp, and no more.
#[test]
fn half_caches_stay_close_to_the_oracle() {
    for arch in [
        "llama",
        "qwen3",
        "gemma3",
        "gpt-oss",
        "deepseek2",
        "granitehybrid",
        "deepseek32",
        "minimax-m3",
    ] {
        let mut spec = TinyModel::new(arch, TensorType::F32);
        // With the first seed's weights, two positions score so much alike
        // for an indexer that rounding decides between them.
        spec.seed += u64::from(arch == "deepseek32");
        let model = load(&spec);
        let expected = oracle::logits(&model, &LONG_PROMPT);
        let config = SessionConfig {
            threads: 2,
            ..Default::default()
        };
        assert_eq!(config.cache, CacheType::F16);
        let mut session = Session::new(Arc::clone(&model), config).unwrap();
        session.eval(&LONG_PROMPT).unwrap();
        let error = relative_error(session.logits(), &expected);
        assert!(error < 1e-2, "{arch}: error {error}");
        // Half the memory of the exact cache. Granite 4.0 H also keeps a
        // recurrent state, which stays in 32-bit floats.
        let mut exact = self::session(&model, 2, 32, None);
        exact.eval(&LONG_PROMPT).unwrap();
        if arch == "granitehybrid" {
            assert!(session.cache_bytes() < exact.cache_bytes(), "{arch}");
        } else {
            assert_eq!(session.cache_bytes() * 2, exact.cache_bytes(), "{arch}");
        }
    }
}

#[test]
fn caches_of_8_bit_integers_stay_close_to_the_oracle() {
    for arch in [
        "llama",
        "qwen3",
        "gemma3",
        "gpt-oss",
        "deepseek2",
        "qwen35",
        "deepseek32",
        "minimax-m3",
        "mimo2",
    ] {
        let model = load(&TinyModel::new(arch, TensorType::F32));
        let expected = oracle::logits(&model, &LONG_PROMPT);
        let with = |cache: CacheType| {
            let config = SessionConfig {
                n_ctx: 2048,
                threads: 2,
                cache,
                ..Default::default()
            };
            let mut session = Session::new(Arc::clone(&model), config).unwrap();
            session.eval(&LONG_PROMPT).unwrap();
            session
        };
        let mut session = with(CacheType::Q8);
        let error = relative_error(session.logits(), &expected);
        assert!(error < 0.06, "{arch}: error {error}");
        let half = with(CacheType::F16);
        assert!(session.cache_bytes() < half.cache_bytes(), "{arch}");

        // It can be cut back, shifted, saved and loaded like any other.
        let whole = session.logits().to_vec();
        session.truncate(20);
        session.eval(&LONG_PROMPT[20..]).unwrap();
        let again: Vec<f64> = whole.iter().map(|v| *v as f64).collect();
        assert!(relative_error(session.logits(), &again) < 0.02, "{arch}");
        let mut file = Vec::new();
        session.save(&mut file, b"").unwrap();
        let mut other = with(CacheType::Q8);
        other.restore(&mut &file[..]).unwrap();
        session.eval(&[5]).unwrap();
        other.eval(&[5]).unwrap();
        assert_eq!(session.logits(), other.logits(), "{arch}");
        // But not by a session that keeps something else.
        assert!(with(CacheType::F16).restore(&mut &file[..]).is_err());
        session.shift(2, 10);
        session.eval(&[6]).unwrap();
        assert!(session.logits().iter().all(|logit| logit.is_finite()));
    }
}

#[test]
fn caches_of_4_bit_integers_stay_close_to_the_exact_one() {
    // Two chunks are packed at the end of it, and one in the middle.
    let long: Vec<u32> = (0..600u32).map(|i| 3 + (i * 7 + i / 11) % 37).collect();
    let mut shared = 0;
    for arch in [
        "llama",
        "qwen3",
        "gemma3",
        "gpt-oss",
        "deepseek2",
        "qwen35",
        "deepseek32",
        "minimax-m3",
        "mimo2",
    ] {
        // Heads and latent rows that fill whole groups of 32, as real ones do.
        let mut spec = TinyModel::new(arch, TensorType::F32);
        spec.n_embd = 32 * spec.n_head;
        if spec.kv_rank > 0 {
            spec.kv_rank = 64 - spec.rope_dims;
        }
        let model = load(&spec);
        // These read a few rows that they choose by their scores. In a random
        // model many are nearly equal, and a little decides among them.
        let chooses = matches!(arch, "deepseek32" | "minimax-m3");
        let limit = if chooses { 1.0 } else { 0.12 };
        let with = |cache: CacheType| {
            let config = SessionConfig {
                n_ctx: 2048,
                threads: 2,
                cache,
                ..Default::default()
            };
            Session::new(Arc::clone(&model), config).unwrap()
        };
        let read = |cache: CacheType| {
            let mut session = with(cache);
            session.eval(&long).unwrap();
            session
        };
        let error = |session: &Session, expected: &[f32]| {
            let expected: Vec<f64> = expected.iter().map(|v| *v as f64).collect();
            relative_error(session.logits(), &expected)
        };
        let exact = read(CacheType::F32).logits().to_vec();
        let eight = read(CacheType::Q8);
        let mut session = read(CacheType::Q4);
        let off = error(&session, &exact);
        assert!(off < limit, "{arch}: error {off}");
        let (small, large) = (session.cache_bytes(), eight.cache_bytes());
        assert!(small < large, "{arch}: {small} and {large} bytes");

        // Cut back into a packed chunk, it goes on, also from a file.
        session.truncate(300);
        let start = session.start();
        session.eval(&long[300..]).unwrap();
        let off = error(&session, &exact);
        assert!(off < limit, "{arch}: error {off} after going back");
        let mut file = Vec::new();
        session.save(&mut file, b"").unwrap();
        let mut other = with(CacheType::Q4);
        other.restore(&mut &file[..]).unwrap();
        assert_eq!(session.cache_bytes(), other.cache_bytes(), "{arch}");
        session.eval(&[5]).unwrap();
        other.eval(&[5]).unwrap();
        assert_eq!(session.logits(), other.logits(), "{arch}");
        assert!(with(CacheType::Q8).restore(&mut &file[..]).is_err());

        // Another conversation shares what was packed, where a model has
        // neither windows nor a recurrent state.
        if let Some(start) = start {
            shared += 1;
            let mut second = session.sibling();
            assert!(second.go_on_from(&start, 256), "{arch}");
            second.eval(&long[256..]).unwrap();
            let off = error(&second, &exact);
            assert!(off < limit, "{arch}: error {off} from another's start");
        }
        session.shift(2, 290);
        session.eval(&[6]).unwrap();
        assert!(session.logits().iter().all(|logit| logit.is_finite()));
    }
    assert!(shared >= 4);
}

#[test]
fn conversations_go_on_from_the_start_of_another() {
    let long: Vec<u32> = (0..600u32).map(|i| 3 + (i * 7 + i / 11) % 37).collect();
    for arch in [
        "llama",
        "qwen3",
        "deepseek2",
        "gpt2",
        "phi2",
        "qwen3moe",
        "deepseek32",
        "minimax-m3",
    ] {
        let model = load(&TinyModel::new(arch, TensorType::F32));
        let mut first = session(&model, 2, 32, None);
        first.eval(&long[..512]).unwrap();
        first.eval(&long[512..]).unwrap();
        let start = first.start().unwrap();
        assert_eq!(start.tokens(), &long[..512], "{arch}");
        // It goes on as one that read the same tokens the same way, to the
        // last bit, also from within a chunk.
        for len in [512, 300] {
            let mut second = first.sibling();
            assert!(second.go_on_from(&start, len));
            assert_eq!(second.tokens(), &long[..len]);
            second.eval(&[9, 8, 7]).unwrap();
            let mut alone = session(&model, 2, 32, None);
            alone.eval(&long[..512]).unwrap();
            alone.truncate(len);
            alone.eval(&[9, 8, 7]).unwrap();
            assert_eq!(second.logits(), alone.logits(), "{arch} {len}");
        }
        // The first is none the wiser.
        first.eval(&[4, 5]).unwrap();
        let mut whole = session(&model, 2, 32, None);
        whole.eval(&long[..512]).unwrap();
        whole.eval(&long[512..]).unwrap();
        whole.eval(&[4, 5]).unwrap();
        assert_eq!(first.logits(), whole.logits(), "{arch}");
        // Only siblings can.
        assert!(!session(&model, 2, 32, None).go_on_from(&start, 512));
    }
    // Models that keep more than keys and values, or not all of those.
    for arch in ["granitehybrid", "lfm2", "gpt-oss", "rwkv7", "qwen35"] {
        let model = load(&TinyModel::new(arch, TensorType::F32));
        let mut session = session(&model, 2, 32, None);
        session.eval(&long).unwrap();
        assert!(session.start().is_none(), "{arch}");
    }
}

/// Saves a context, with a note.
fn saved(session: &Session) -> Vec<u8> {
    let mut file = Vec::new();
    session.save(&mut file, b"a note").unwrap();
    file
}

#[test]
fn a_saved_context_goes_on_where_it_was() {
    let mut specs = mamba_models(TensorType::Q8_0);
    specs.extend(ARCHS.map(|arch| TinyModel::new(arch, TensorType::Q8_0)));
    for spec in specs {
        let model = load(&spec);
        for cache in [CacheType::F16, CacheType::F32] {
            let config = SessionConfig {
                n_ctx: 2048,
                threads: 2,
                batch: 4,
                cache,
                ..Default::default()
            };
            let new = || Session::new(Arc::clone(&model), config.clone()).unwrap();
            let mut session = new();
            session.eval(&LONG_PROMPT).unwrap();
            let file = saved(&session);
            let mut loaded = new();
            // Whatever was there before is gone.
            loaded.eval(&[4, 4, 4]).unwrap();
            assert_eq!(loaded.restore(&mut &file[..]).unwrap(), b"a note");
            assert_eq!(loaded.tokens(), &LONG_PROMPT);
            // Both go on alike: forward, back, and forward again.
            for session in [&mut session, &mut loaded] {
                session.eval(&[7, 3]).unwrap();
            }
            assert_eq!(session.logits(), loaded.logits(), "{}", spec.arch);
            for session in [&mut session, &mut loaded] {
                session.truncate(LONG_PROMPT.len() - 1);
                session.eval(&[9]).unwrap();
            }
            assert_eq!(session.logits(), loaded.logits(), "{}", spec.arch);
            // An empty context is one too.
            session.clear();
            loaded.restore(&mut &saved(&session)[..]).unwrap();
            assert!(loaded.tokens().is_empty());
            loaded.eval(&PROMPT).unwrap();
            session.eval(&PROMPT).unwrap();
            assert_eq!(session.logits(), loaded.logits(), "{}", spec.arch);
        }
    }
}

/// Guesses are not in a recurrent state yet when a context is saved. The
/// session that loads it reads those that stayed again.
#[test]
fn a_saved_context_has_the_guesses_that_stayed() {
    for arch in ["qwen3next", "mamba", "mamba2", "rwkv7", "falcon-h1", "lfm2"] {
        let model = load(&TinyModel::new(arch, TensorType::Q8_0));
        let mut alone = session(&model, 1, 16, None);
        let mut first = session(&model, 1, 16, None);
        alone.eval(&PROMPT).unwrap();
        first.eval(&PROMPT).unwrap();
        first.eval_rows(&[3, 1, 4, 1, 5, 9]).unwrap();
        first.truncate(PROMPT.len() + 4);
        let file = saved(&first);
        let mut second = session(&model, 1, 16, None);
        second.restore(&mut &file[..]).unwrap();
        assert_eq!(second.tokens(), first.tokens(), "{arch}");
        for token in [3, 1, 4, 1, 8, 2] {
            alone.eval(&[token]).unwrap();
        }
        for session in [&mut first, &mut second] {
            session.eval(&[8]).unwrap();
            session.eval(&[2]).unwrap();
            assert!(session.logits() == alone.logits(), "{arch}");
        }
    }
}

#[test]
fn a_saved_window_keeps_what_it_kept() {
    // A prompt long enough for layers with a window to free parts of it.
    let spec = TinyModel {
        window: 40,
        ..TinyModel::new("gemma2", TensorType::Q8_0)
    };
    let model = load(&spec);
    let tokens = random_tokens(&mut Rng(5), 1300);
    let config = SessionConfig {
        n_ctx: 2048,
        threads: 2,
        batch: 64,
        ..Default::default()
    };
    let new = || Session::new(Arc::clone(&model), config.clone()).unwrap();
    let mut session = new();
    session.start_prompt();
    session.eval(&tokens).unwrap();
    session.start_answer();
    let mut whole = new();
    whole.eval(&tokens).unwrap();
    let (file, longer) = (saved(&session), saved(&whole));
    assert!(file.len() < longer.len(), "{} {}", file.len(), longer.len());
    let mut loaded = new();
    loaded.restore(&mut &file[..]).unwrap();
    assert_eq!(loaded.cache_bytes(), session.cache_bytes());
    for session in [&mut session, &mut loaded] {
        for token in [5, 8, 13] {
            session.eval(&[token]).unwrap();
        }
        // Back into the answer, and then into the prompt.
        session.truncate(1301);
        session.eval(&[2]).unwrap();
    }
    assert_eq!(session.logits(), loaded.logits());
    for session in [&mut session, &mut loaded] {
        session.truncate(900);
        session.eval(&[2]).unwrap();
    }
    assert_eq!(session.logits(), loaded.logits());
}

#[test]
fn saved_contexts_are_checked() {
    let model = load(&TinyModel::new("llama", TensorType::Q8_0));
    let mut session = session(&model, 1, 4, None);
    session.eval(&PROMPT).unwrap();
    let file = saved(&session);
    let expected = {
        session.eval(&[3]).unwrap();
        session.logits().to_vec()
    };
    // Every way to cut the file short is an error, and leaves a session
    // that works.
    for length in (0..file.len()).step_by(37).chain([file.len() - 1]) {
        session.clear();
        session.eval(&PROMPT).unwrap();
        assert!(session.restore(&mut &file[..length]).is_err(), "{length}");
        let kept = session.tokens().len();
        assert!(kept == 0 || kept == PROMPT.len());
        session.clear();
        session.eval(&PROMPT).unwrap();
        session.eval(&[3]).unwrap();
        assert_eq!(session.logits(), expected);
    }
    // So is a file with a bit that changed on the drive, wherever that is.
    let inside = (80..file.len() - 12).step_by(101);
    let ends = (0..80).chain(file.len() - 12..file.len());
    for byte in ends.chain(inside) {
        let mut broken = file.clone();
        broken[byte] ^= 1 << (byte % 8);
        assert!(session.restore(&mut &broken[..]).is_err(), "{byte}");
        session.clear();
        session.eval(&PROMPT).unwrap();
        session.eval(&[3]).unwrap();
        assert_eq!(session.logits(), expected, "{byte}");
    }
    // The files of older versions have no checksum, and are read as before.
    let mut old = file[..file.len() - 8].to_vec();
    old[7] = 1;
    session.restore(&mut &old[..]).unwrap();
    session.eval(&[3]).unwrap();
    assert_eq!(session.logits(), expected);
    let message = |model: &Arc<Model>, config: SessionConfig| {
        let mut other = Session::new(Arc::clone(model), config).unwrap();
        other.restore(&mut &file[..]).unwrap_err().to_string()
    };
    // Another model, another cache, too small a window, and no file at all.
    let other = load(&TinyModel::new("qwen3", TensorType::Q8_0));
    let exact = SessionConfig {
        n_ctx: 2048,
        threads: 1,
        cache: CacheType::F32,
        ..Default::default()
    };
    assert!(message(&other, exact.clone()).contains("another model"));
    let half = SessionConfig {
        cache: CacheType::F16,
        ..exact.clone()
    };
    assert!(message(&model, half).contains("another kind of cache"));
    let small = SessionConfig {
        n_ctx: 4,
        ..exact.clone()
    };
    assert!(message(&model, small).contains("context full"));
    let mut plain = Session::new(Arc::clone(&model), exact).unwrap();
    let error = plain.restore(&mut &b"GGUF and more text"[..]).unwrap_err();
    assert!(error.to_string().contains("not a saved context"));
}

#[test]
fn decoders_embed_like_the_oracle() {
    let mut specs = Vec::new();
    for arch in [
        "llama",
        "qwen3",
        "qwen35",
        "gemma-embedding",
        "gemma-embedding2",
        "eurobert",
        "neo-bert",
        "modern-bert",
        "llama-embed",
    ] {
        let mut spec = TinyModel::new(arch, TensorType::F32);
        spec.pooling = 3;
        specs.push(spec);
    }
    for spec in specs {
        let model = load(&spec);
        for pooling in [Pooling::Mean, Pooling::Cls, Pooling::Last, Pooling::Each] {
            let mut embedder = Embedder::with_pooling(Arc::clone(&model), 2, pooling).unwrap();
            // The second input reuses what the first left behind.
            for tokens in [&LONG_PROMPT[..], &PROMPT[..]] {
                let got = embedder.embed(tokens).unwrap();
                let expected = oracle::embedding(&model, tokens, pooling);
                let error = relative_error(&got, &expected);
                assert!(error < 5e-4, "{} {pooling:?}: error {error}", spec.arch);
            }
        }
        assert!(
            Embedder::new(Arc::clone(&model), 1)
                .unwrap()
                .embed(&[])
                .is_err()
        );
    }
}

/// A text that begins like the one before is read on from there, and gives the same bits
/// as if it were read whole, wherever batches end.
#[test]
fn texts_that_begin_alike_are_read_on() {
    let text = |from: u32, len: u32| -> Vec<u32> {
        (from..from + len)
            .map(|i| 3 + (i * 7 + from) % 30)
            .collect()
    };
    for ty in [TensorType::F32, TensorType::Q8_0, TensorType::Q4K] {
        let model = load(&TinyModel::new("qwen3", ty));
        for batch in [4, 16, 32] {
            let config = SessionConfig {
                threads: 2,
                batch,
                ..Default::default()
            };
            let embedder = || {
                let model = Arc::clone(&model);
                Embedder::with_config(model, &config, Pooling::Last).unwrap()
            };
            // Ends of all kinds, for the texts and for what they have in common.
            let mut texts = Vec::new();
            for common in [1, 7, 8, 15, 16, 17, 30, 32, 33, 40, 47, 60] {
                for (number, rest) in [1, 2, 8, 9, 20, 41, 3, 64].into_iter().enumerate() {
                    let begin = text(0, common);
                    texts.push([begin, text(100 + number as u32, rest)].concat());
                }
            }
            texts.push(texts[5].clone());
            texts.push(texts[5].clone());
            let all = embedder().embed_all(&texts).unwrap();
            let mut alone = embedder();
            for (number, (tokens, got)) in texts.iter().zip(&all).enumerate() {
                // Nothing of this begins like a text.
                alone.embed(&[1, 2, 1, 2]).unwrap();
                let expected = alone.embed(tokens).unwrap();
                assert!(
                    got == &expected,
                    "{ty:?}, batches of {batch}, text {number}"
                );
            }
        }
    }
}

/// In every model whose tokens learn of others by attention alone, and to the last bit
/// if there are no experts. How many rows an expert gets depends on the company, and a
/// few have kernels of their own.
#[test]
fn texts_of_one_batch_know_nothing_of_each_other() {
    let embed = [
        "gemma-embedding",
        "gemma-embedding2",
        "eurobert",
        "neo-bert",
        "modern-bert",
        "llama-embed",
    ];
    let text = |len: u32| -> Vec<u32> { (0..len).map(|i| 3 + (i * 7 + len) % 30).collect() };
    // Some stand across the blocks that attention is computed in, and across the
    // chunks of the cache. A few tokens are read alone.
    let lens = [12, 30, 17, 60, 8, 3, 23, 9, 70, 200, 11];
    let texts: Vec<Vec<u32>> = lens.map(text).to_vec();
    let mut together = Vec::new();
    for arch in ARCHS.into_iter().chain(embed) {
        for ty in [TensorType::F32, TensorType::Q8_0] {
            let model = load(&TinyModel::new(arch, ty));
            let experts = model.config().routing.is_some();
            if !model.reads_texts_together() || experts && ty != TensorType::F32 {
                continue;
            }
            let poolings = match arch {
                "llama-embed" => &[Pooling::Each, Pooling::Mean, Pooling::Last][..],
                _ => &[Pooling::Each],
            };
            for &pooling in poolings {
                let config = SessionConfig {
                    threads: 2,
                    batch: 512,
                    ..Default::default()
                };
                let embedder = Embedder::with_config(Arc::clone(&model), &config, pooling);
                let mut embedder = embedder.unwrap();
                assert!(embedder.at_once(&texts) == 5, "{arch}");
                let all = embedder.embed_all(&texts).unwrap();
                assert_eq!(all.len(), texts.len());
                for (tokens, got) in texts.iter().zip(&all) {
                    let alone = embedder.embed(tokens).unwrap();
                    let exact: Vec<f64> = alone.iter().copied().map(f64::from).collect();
                    let same = got == &alone || experts && relative_error(got, &exact) < 1e-3;
                    assert!(same, "{arch} {ty:?} {pooling:?}, {} tokens", tokens.len());
                }
                // An empty text is an error there, too.
                let mut texts = texts.clone();
                texts[4].clear();
                assert!(embedder.embed_all(&texts).is_err());
            }
            together.push(arch);
        }
    }
    assert!(embed.iter().all(|arch| together.contains(arch)));
    for (arch, can) in [
        ("llama", true),
        ("gemma3", true),
        ("lfm2", false),
        ("rwkv7", false),
    ] {
        assert_eq!(together.contains(&arch), can, "{arch}");
    }
}

#[test]
fn diffusion_models_read_a_canvas_like_the_oracle() {
    for arch in ["dream", "llada", "llada-moe", "rnd1"] {
        for (ty, limit) in [(TensorType::F32, 2e-4), (TensorType::Q8_0, 0.1)] {
            let spec = TinyModel::new(arch, ty);
            // Rounding can make a small router choose other experts.
            if spec.experts > 0 && ty != TensorType::F32 {
                continue;
            }
            let model = load(&spec);
            // Only a whole canvas can be read.
            assert!(model.is_diffusion() && !model.config().causal);
            assert!(Session::new(Arc::clone(&model), SessionConfig::default()).is_err());
            let config = SessionConfig {
                threads: 2,
                ..Default::default()
            };
            let mut diffuser = Diffuser::new(Arc::clone(&model), config).unwrap();
            for tokens in [&PROMPT[..], &LONG_PROMPT[..], &PROMPT[..1]] {
                let expected = oracle::logits_of_each(&model, tokens);
                for every in [1, 3] {
                    let rows: Vec<usize> = (0..tokens.len()).step_by(every).collect();
                    let mut seen = Vec::new();
                    diffuser
                        .read(tokens, &rows, |row, scores| {
                            let error = relative_error(scores, &expected[row]);
                            assert!(error < limit, "{arch} {ty:?} row {row}: error {error}");
                            seen.push(row);
                        })
                        .unwrap();
                    assert_eq!(seen, rows);
                }
            }
            assert!(diffuser.read(&[], &[], |_, _| {}).is_err());
            assert!(diffuser.read(&[40], &[0], |_, _| {}).is_err());
        }
    }
}

#[test]
fn a_reranker_scores_with_its_classifier() {
    for classes in [1, 2] {
        let mut spec = TinyModel::new("qwen3", TensorType::F32);
        spec.classes = classes;
        let model = load(&spec);
        // A classifier makes a reranker, unless the file says otherwise.
        assert_eq!(model.pooling(), Some(Pooling::Rank));
        let mut embedder = Embedder::new(Arc::clone(&model), 1).unwrap();
        let got = embedder.embed(&PROMPT).unwrap();
        let expected = oracle::embedding(&model, &PROMPT, Pooling::Rank);
        assert!(relative_error(&got, &expected) < 2e-4);
    }
    // Without one there is nothing to rank with.
    let model = load(&TinyModel::new("qwen3", TensorType::F32));
    assert_eq!(model.pooling(), None);
    assert!(Embedder::new(Arc::clone(&model), 1).is_err());
    assert!(Embedder::with_pooling(Arc::clone(&model), 1, Pooling::Rank).is_err());
}

#[test]
fn a_model_that_reads_both_ways_grows_its_batch() {
    let model = load(&TinyModel::new("gemma-embedding", TensorType::F32));
    assert!(Session::new(Arc::clone(&model), SessionConfig::default()).is_err());
    let mut embedder = Embedder::new(Arc::clone(&model), 2).unwrap();
    // The model was trained for 512 tokens, and reads no more.
    let tokens: Vec<u32> = (0..512u32).map(|i| 3 + (i * 7) % 37).collect();
    let got = embedder.embed(&tokens).unwrap();
    let expected = oracle::embedding(&model, &tokens, Pooling::Mean);
    assert!(relative_error(&got, &expected) < 5e-4);
    let longer: Vec<u32> = (0..513u32).map(|i| 3 + i % 37).collect();
    assert!(embedder.embed(&longer).is_err());
}

#[test]
fn chameleon_never_answers_with_image_tokens() {
    let bytes = TinyModel::new("chameleon", TensorType::F32).build();
    let model = Arc::new(Model::from_bytes(bytes.clone()).unwrap());
    let expected = oracle::logits(&model, &PROMPT);
    let mut whole = session(&model, 2, 4, None);
    let mut rows = 0;
    whole
        .eval_each(&PROMPT, |_, logits| {
            rows += 1;
            let masked = |&token: &usize| logits[token] == f32::NEG_INFINITY;
            assert_eq!((0..logits.len()).filter(masked).count(), 8192);
            assert!(masked(&4) && masked(&8195));
            assert!(logits[3].is_finite() && logits[8196].is_finite());
        })
        .unwrap();
    assert_eq!(rows, PROMPT.len());
    // The others are as in a model that answers with everything.
    let mut open = Model::from_bytes(bytes).unwrap();
    open.config.masked_tokens = 0..0;
    let open = Arc::new(open);
    let all = oracle::logits(&open, &PROMPT);
    for (threads, batch) in [(1, 1), (2, 4), (3, 32)] {
        let error = relative_error(&logits(&open, &PROMPT, threads, batch), &all);
        assert!(error < 2e-4, "threads {threads} batch {batch}: {error}");
    }
    let picked = |of: &[f64]| [&of[..4], &of[8196..]].concat();
    let got: Vec<f64> = whole.logits().iter().map(|&logit| logit as f64).collect();
    assert_eq!(picked(&expected), picked(&all));
    let got: Vec<f32> = picked(&got).iter().map(|&logit| logit as f32).collect();
    assert!(relative_error(&got, &picked(&all)) < 2e-4);

    // Its larger model normalizes what its blocks put out, with the same
    // tensors.
    let file = Gguf::from_bytes(TinyModel::new("chameleon", TensorType::F32).build()).unwrap();
    let mut config = Config::from_gguf(&file, 8200).unwrap();
    assert!(config.pre_norms);
    config.pre_norms = false;
    config.post_norms = ["attn_norm", "ffn_norm"];
    config.masked_tokens = 0..0;
    let weights = Weights::bind(&file, &mut config).unwrap();
    let mut swin = Model::from_gguf(file).unwrap();
    (swin.config, swin.weights) = (config, weights);
    let swin = Arc::new(swin);
    let expected = oracle::logits(&swin, &PROMPT);
    let error = relative_error(&logits(&swin, &PROMPT, 2, 4), &expected);
    assert!(error < 2e-4, "{error}");
    assert!(relative_error(&logits(&open, &PROMPT, 2, 4), &expected) > 1e-2);
}

#[test]
fn a_chunked_window_is_a_part_of_the_context() {
    // Llama 4's are 8192 positions long, too long to fill here.
    let spec = TinyModel::new("llama4", TensorType::F32);
    let mut model = Model::from_bytes(spec.build()).unwrap();
    assert!(model.config.chunked && model.config.unit_qk);
    for layer in &mut model.config.layers {
        if layer.window > 0 {
            layer.window = 5;
        }
    }
    let model = Arc::new(model);
    let expected = oracle::logits(&model, &LONG_PROMPT);
    for (threads, batch) in [(1, 1), (2, 7), (3, 32)] {
        let got = logits(&model, &LONG_PROMPT, threads, batch);
        assert!(relative_error(&got, &expected) < 2e-4);
    }
}

/// What each of `jobs` sessions that share their threads computes while the
/// others do: the logits after its prompt and after each of its tokens.
fn together(model: &Arc<Model>, jobs: &[(Vec<u32>, Vec<u32>)]) -> Vec<Vec<Vec<f32>>> {
    let first = session(model, 2, 16, None);
    let mut sessions: Vec<Session> = (1..jobs.len()).map(|_| first.sibling()).collect();
    sessions.push(first);
    std::thread::scope(|scope| {
        let threads: Vec<_> = sessions
            .into_iter()
            .zip(jobs)
            .map(|(mut session, (prompt, tokens))| {
                scope.spawn(move || {
                    session.eval(prompt).unwrap();
                    let mut seen = vec![session.logits().to_vec()];
                    for token in tokens {
                        session.eval(&[*token]).unwrap();
                        seen.push(session.logits().to_vec());
                    }
                    session.rest();
                    seen
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().unwrap())
            .collect()
    })
}

#[test]
fn sessions_that_share_compute_what_they_would_alone() {
    let mut specs: Vec<TinyModel> = ARCHS
        .iter()
        .map(|arch| TinyModel::new(arch, TensorType::Q4K))
        .collect();
    specs.extend(mamba_models(TensorType::Q8_0));
    let specs: Vec<(u64, TinyModel)> = (77..).zip(specs).collect();
    on_every_core(&specs, |(seed, spec)| {
        let mut rng = Rng(*seed);
        let model = load(spec);
        // At different positions. There are enough of them for the tiles that
        // prompts take, and for one model more than fit in one batch.
        let count = if spec.arch == "llama" { 18 } else { 9 };
        let jobs: Vec<(Vec<u32>, Vec<u32>)> = (0..count)
            .map(|index| {
                let prompt = random_tokens(&mut rng, 3 + 5 * index);
                (prompt, random_tokens(&mut rng, 6))
            })
            .collect();
        for (index, (seen, (prompt, tokens))) in
            together(&model, &jobs).iter().zip(&jobs).enumerate()
        {
            let mut alone = session(&model, 2, 16, None);
            alone.eval(prompt).unwrap();
            let what = format!("{} session {index}", spec.arch);
            assert!(seen[0] == alone.logits(), "{what}: the prompt differs");
            for (token, seen) in tokens.iter().zip(&seen[1..]) {
                alone.eval(&[*token]).unwrap();
                assert!(seen == alone.logits(), "{what}: a token differs");
            }
        }
    });
}

/// A batch of guesses gives every token the scores that it gets alone, to the
/// last bit, however many there are and however many were wrong before.
#[test]
fn guesses_get_the_scores_of_single_tokens() {
    let types = [TensorType::Q4K, TensorType::Q8_0, TensorType::F16];
    let specs = types.into_iter().flat_map(|ty| {
        let specs = ARCHS.iter().map(move |arch| TinyModel::new(arch, ty));
        specs.chain(mamba_models(ty))
    });
    let specs: Vec<(u64, TinyModel)> = (5..).zip(specs).collect();
    on_every_core(&specs, |(seed, spec)| {
        let model = load(spec);
        let what = format!("{} {:?}", spec.arch, spec.ty);
        let (mut alone, mut together) =
            (session(&model, 1, 64, None), session(&model, 2, 64, None));
        for session in [&mut alone, &mut together] {
            session.eval(&PROMPT).unwrap();
        }
        let most = together.max_rows();
        // Blocks that make one row of a few cannot go back.
        let pools = model.config().layers.iter().any(|l| l.pool_floats > 0);
        assert_eq!(most, if pools { 1 } else { 16 }, "{what}");
        let mut rng = Rng(*seed);
        for (count, kept) in [(16, 16), (16, 1), (8, 5), (16, 9), (6, 6), (16, 2)] {
            let (count, kept) = (most.min(count), most.min(kept));
            let tokens = random_tokens(&mut rng, count);
            let held = together.tokens().len();
            together.eval_rows(&tokens).unwrap();
            for (row, token) in tokens[..kept].iter().enumerate() {
                alone.eval(&[*token]).unwrap();
                assert!(
                    together.row_logits(row) == alone.logits(),
                    "{what}: row {row} of {count}"
                );
            }
            // The rest were wrong. They go without anything read again.
            assert_eq!(together.cut(held + kept), 0, "{what}: {kept} of {count}");
        }
    });
}

#[test]
fn guesses_of_several_sessions_share_a_batch() {
    let model = load(&TinyModel::new("qwen3", TensorType::Q4_0));
    let first = session(&model, 2, 16, None);
    let others: Vec<Session> = (0..4).map(|_| first.sibling()).collect();
    let mut alone = session(&model, 2, 16, None);
    alone.eval(&PROMPT).unwrap();
    alone.eval_rows(&[4, 5, 6]).unwrap();
    let expected: Vec<Vec<f32>> = (0..3).map(|row| alone.row_logits(row).to_vec()).collect();
    std::thread::scope(|scope| {
        for mut session in others.into_iter().chain([first]) {
            let expected = &expected;
            scope.spawn(move || {
                session.eval(&PROMPT).unwrap();
                for _ in 0..5 {
                    session.eval_rows(&[4, 5, 6]).unwrap();
                    for (row, expected) in expected.iter().enumerate() {
                        assert!(session.row_logits(row) == expected);
                    }
                    assert!(session.logits() == expected[2]);
                    session.truncate(PROMPT.len());
                    // One guess fewer than none is still a row.
                    session.eval_rows(&[4]).unwrap();
                    assert!(session.row_logits(0) == expected[0]);
                    session.truncate(PROMPT.len());
                }
            });
        }
    });
}

#[test]
fn a_session_that_stays_away_holds_nobody_up() {
    let model = load(&TinyModel::new("llama", TensorType::F32));
    let mut first = session(&model, 1, 16, None);
    let mut second = first.sibling();
    // The second one steps once and never again, without saying so.
    second.eval(&PROMPT).unwrap();
    second.eval(&[3]).unwrap();
    first.eval(&PROMPT).unwrap();
    let start = std::time::Instant::now();
    for _ in 0..50 {
        first.eval(&[4]).unwrap();
    }
    assert!(start.elapsed().as_secs_f64() < 2.0);
    // A long prompt of one lets the steps of the other through.
    let prompt: Vec<u32> = (0..1500u32).map(|i| 3 + i % 37).collect();
    std::thread::scope(|scope| {
        scope.spawn(move || second.eval(&prompt).unwrap());
        for _ in 0..50 {
            first.eval(&[5]).unwrap();
        }
    });
}
