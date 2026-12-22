//! The decoder of Chatterbox's flow: conditional flow matching, which turns
//! noise into mel frames in a few steps of Euler's method, as CosyVoice's
//! `CausalConditionalCFM` and Resemble AI's `s3gen/flow_matching.py` run
//! it.
//!
//! Each step asks the estimator, a 1D U-Net, which way the frames move at
//! time `t`, and moves them that far:
//!
//! ```text
//! x  = [x, mu, speaker, cond]                       320 channels a frame
//! x  = resnet(x, t); x = transformers(x); skip = x; x = causal_conv(x)
//! x  = 12 x (resnet(x, t), transformers(x))
//! x  = resnet([x, skip], t); x = transformers(x); x = causal_conv(x)
//! v  = conv1x1(mish(layer_norm(causal_conv(x))))    80 channels a frame
//! ```
//!
//! A resnet is two causal convolutions of three taps, each with a layer
//! norm over channels and Mish, the second after the time's embedding is
//! added, and a convolution of one tap of what it read. A transformer is
//! diffusers' `BasicTransformerBlock`: attention of every frame to every
//! frame, and a GELU network, each after a layer norm.
//!
//! Chatterbox Turbo's estimator is a mean flow: it is told the time it goes
//! to as well, and two steps from 0 to 1 do. The multilingual model's takes
//! ten steps on a cosine schedule, each asking the estimator twice, with
//! and without the conditions, for guidance of 0.7.

use super::super::{Projector, SharedOut, vit};
use super::conv::{Conv, Walk};
use crate::error::{Error, Result};
use crate::model::{Linear, Norm};

/// The tensors of the estimator, under `a.gen.est.`.
const PREFIX: &str = "a.gen.est";

/// The channels of the mel frames, and of the time's sinusoids.
const MELS: usize = 80;
const TIME: usize = 320;

/// The heads of the transformers' attention, and the width of each.
const HEADS: usize = 8;
const HEAD_DIM: usize = 64;

/// The epsilon of every layer norm.
const EPS: f32 = 1e-5;

/// The steps of the solver of a mean flow, and of the others.
const MEAN_STEPS: usize = 2;
const STEPS: usize = 10;

/// How strongly the others steer toward the conditions
/// (`inference_cfg_rate`).
const GUIDANCE: f32 = 0.7;

/// A causal convolution of three taps, a layer norm over channels, and
/// Mish: `CausalBlock1D`.
struct Causal {
    conv: Conv,
    norm: Norm,
}

/// `CausalResnetBlock1D`.
struct Resnet {
    block1: Causal,
    block2: Causal,
    /// The time's embedding, after Mish, to the block's channels.
    time: Linear,
    residual: Conv,
}

/// `BasicTransformerBlock`, with attention and a GELU network.
struct Transformer {
    norm1: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    norm3: Norm,
    up: Linear,
    down: Linear,
}

/// A resnet, its transformers, and the convolution after them, where the
/// stage has one.
struct Stage {
    resnet: Resnet,
    blocks: Vec<Transformer>,
    conv: Option<Conv>,
}

/// The estimator and its solver, bound to the weights of the file.
pub(crate) struct Cfm {
    time1: Linear,
    time2: Linear,
    /// A mean flow's map from the embeddings of both times to one.
    mixer: Option<Linear>,
    down: Stage,
    mid: Vec<Stage>,
    up: Stage,
    last: Causal,
    output: Conv,
    /// The width of the estimator's rows.
    width: usize,
}

impl Cfm {
    /// Binds the estimator of `projector`. Its width comes from its first
    /// convolution.
    pub(crate) fn bind(projector: &Projector) -> Result<Cfm> {
        let file = projector.gguf();
        let name = |part: &str| format!("{PREFIX}.{part}");
        let first = name("down_blocks.0.0.block1.block.0.weight");
        let width = match file.tensor(&first).map(|t| t.dims.clone()).as_deref() {
            Some([3, inputs, width]) if *inputs == 4 * MELS => *width,
            Some(dims) => {
                return Err(Error::format(format!(
                    "{first} has shape {dims:?}, not a convolution of {} channels",
                    4 * MELS
                )));
            }
            None => return Err(Error::format(format!("missing tensor: {first}"))),
        };
        let time_width = file
            .tensor(&name("time_mlp.linear_1.weight"))
            .and_then(|t| t.dims.get(1).copied())
            .unwrap_or(0);
        let causal = |prefix: &str, inputs: usize| -> Result<Causal> {
            Ok(Causal {
                conv: Conv::bind(
                    projector,
                    &name(&format!("{prefix}.block.0")),
                    inputs,
                    width,
                )?,
                norm: projector.norm(&name(&format!("{prefix}.block.2")), width)?,
            })
        };
        let resnet = |prefix: &str, inputs: usize| -> Result<Resnet> {
            Ok(Resnet {
                block1: causal(&format!("{prefix}.block1"), inputs)?,
                block2: causal(&format!("{prefix}.block2"), width)?,
                time: projector.linear(&name(&format!("{prefix}.mlp.1")), width, time_width)?,
                residual: Conv::bind(
                    projector,
                    &name(&format!("{prefix}.res_conv")),
                    inputs,
                    width,
                )?,
            })
        };
        let inner = HEADS * HEAD_DIM;
        let transformer = |prefix: &str| -> Result<Transformer> {
            let part = |what: &str| name(&format!("{prefix}.{what}"));
            let up = file
                .tensor(&part("ff.net.0.proj.weight"))
                .and_then(|t| t.dims.get(1).copied())
                .unwrap_or(0);
            Ok(Transformer {
                norm1: projector.norm(&part("norm1"), width)?,
                q: projector.linear(&part("attn1.to_q"), inner, width)?,
                k: projector.linear(&part("attn1.to_k"), inner, width)?,
                v: projector.linear(&part("attn1.to_v"), inner, width)?,
                out: projector.linear(&part("attn1.to_out.0"), width, inner)?,
                norm3: projector.norm(&part("norm3"), width)?,
                up: projector.linear(&part("ff.net.0.proj"), up, width)?,
                down: projector.linear(&part("ff.net.2"), width, up)?,
            })
        };
        let stage = |prefix: &str, inputs: usize, conv: bool| -> Result<Stage> {
            let count = (0..)
                .take_while(|j| {
                    file.tensor(&name(&format!("{prefix}.1.{j}.norm1.weight")))
                        .is_some()
                })
                .count();
            Ok(Stage {
                resnet: resnet(&format!("{prefix}.0"), inputs)?,
                blocks: (0..count)
                    .map(|j| transformer(&format!("{prefix}.1.{j}")))
                    .collect::<Result<_>>()?,
                conv: match conv {
                    true => Some(Conv::bind(
                        projector,
                        &name(&format!("{prefix}.2")),
                        width,
                        width,
                    )?),
                    false => None,
                },
            })
        };
        let mids = (0..)
            .take_while(|i| {
                file.tensor(&name(&format!("mid_blocks.{i}.0.block1.block.0.weight")))
                    .is_some()
            })
            .count();
        let mixer = match file.tensor(&name("time_embed_mixer.weight")) {
            Some(_) => {
                Some(projector.linear(&name("time_embed_mixer"), time_width, 2 * time_width)?)
            }
            None => None,
        };
        Ok(Cfm {
            time1: projector.linear(&name("time_mlp.linear_1"), time_width, TIME)?,
            time2: projector.linear(&name("time_mlp.linear_2"), time_width, time_width)?,
            mixer,
            down: stage("down_blocks.0", 4 * MELS, true)?,
            mid: (0..mids)
                .map(|i| stage(&format!("mid_blocks.{i}"), width, false))
                .collect::<Result<_>>()?,
            up: stage("up_blocks.0", 2 * width, true)?,
            last: causal("final_block", width)?,
            output: Conv::bind(projector, &name("final_proj"), width, MELS)?,
            width,
        })
    }

    /// Whether it is a mean flow, which takes two steps without guidance.
    pub(crate) fn is_mean_flow(&self) -> bool {
        self.mixer.is_some()
    }

    /// The times of the steps of the solver, as llama.cpp computes them in
    /// floats: evenly apart for a mean flow, on a cosine schedule for the
    /// others.
    pub(crate) fn span(&self) -> Vec<f32> {
        let steps = if self.is_mean_flow() {
            MEAN_STEPS
        } else {
            STEPS
        };
        (0..=steps)
            .map(|i| {
                let u = i as f32 / steps as f32;
                match self.is_mean_flow() {
                    true => u,
                    false => 1.0 - (u * std::f32::consts::PI / 2.0).cos(),
                }
            })
            .collect()
    }

    /// The mel frames that `noise` flows to, rows of 80 for each frame: the
    /// encoder's `mu`, the `speaker` row of 80, and the frames of the
    /// reference in `cond`, zero after them. Each step is Euler's.
    pub(crate) fn solve(
        &self,
        projector: &Projector,
        noise: &[f32],
        mu: &[f32],
        speaker: &[f32],
        cond: &[f32],
    ) -> Vec<f32> {
        let span = self.span();
        let steps = span.len() - 1;
        // The times' sinusoids as llama.cpp fills them, in double precision.
        let sinusoids: Vec<Vec<f32>> = (0..=steps)
            .map(|s| {
                let u = s as f64 / steps as f64;
                let t = match self.is_mean_flow() {
                    true => u,
                    false => 1.0 - (u * std::f64::consts::PI / 2.0).cos(),
                };
                sinusoid(t)
            })
            .collect();
        let mut x = noise.to_vec();
        let zeros = vec![0.0f32; mu.len()];
        let no_speaker = vec![0.0f32; speaker.len()];
        for step in 0..steps {
            let time = match &self.mixer {
                Some(mixer) => {
                    let mut both = self.time(projector, &sinusoids[step]);
                    both.extend(self.time(projector, &sinusoids[step + 1]));
                    let mut mixed = vec![0.0; mixer.rows];
                    projector.multiply(&both, both.len(), &mut [(mixer, &mut mixed)]);
                    mixed
                }
                None => self.time(projector, &sinusoids[step]),
            };
            let mut velocity = self.velocity(projector, &x, mu, speaker, cond, &time);
            if !self.is_mean_flow() {
                let free = self.velocity(projector, &x, &zeros, &no_speaker, &zeros, &time);
                for (v, f) in velocity.iter_mut().zip(&free) {
                    *v = (1.0 + GUIDANCE) * *v + -GUIDANCE * f;
                }
            }
            let dt = span[step + 1] - span[step];
            x.iter_mut().zip(&velocity).for_each(|(x, v)| *x += v * dt);
        }
        x
    }

    /// The embedding of a time from its sinusoids: a linear map, SiLU, and
    /// another (`TimestepEmbedding`).
    fn time(&self, projector: &Projector, sinusoids: &[f32]) -> Vec<f32> {
        let mut hidden = vec![0.0; self.time1.rows];
        projector.multiply(sinusoids, TIME, &mut [(&self.time1, &mut hidden)]);
        hidden.iter_mut().for_each(|v| *v = silu(*v));
        let mut out = vec![0.0; self.time2.rows];
        projector.multiply(&hidden, hidden.len(), &mut [(&self.time2, &mut out)]);
        out
    }

    /// The estimator: which way the frames `x` move, given the conditions
    /// and the embedding of the time.
    fn velocity(
        &self,
        projector: &Projector,
        x: &[f32],
        mu: &[f32],
        speaker: &[f32],
        cond: &[f32],
        time: &[f32],
    ) -> Vec<f32> {
        let rows = x.len() / MELS;
        let mut input = Vec::with_capacity(rows * 4 * MELS);
        for row in 0..rows {
            let at = row * MELS..(row + 1) * MELS;
            input.extend_from_slice(&x[at.clone()]);
            input.extend_from_slice(&mu[at.clone()]);
            input.extend_from_slice(speaker);
            input.extend_from_slice(&cond[at]);
        }
        let mut h = self.stage(projector, &self.down, &input, time);
        let skip = h.clone();
        if let Some(conv) = &self.down.conv {
            h = conv.apply(projector, &h, Walk::causal(conv.taps()));
        }
        for stage in &self.mid {
            h = self.stage(projector, stage, &h, time);
        }
        let w = self.width;
        let mut joined = Vec::with_capacity(rows * 2 * w);
        for (a, b) in h.chunks_exact(w).zip(skip.chunks_exact(w)) {
            joined.extend_from_slice(a);
            joined.extend_from_slice(b);
        }
        let mut h = self.stage(projector, &self.up, &joined, time);
        if let Some(conv) = &self.up.conv {
            h = conv.apply(projector, &h, Walk::causal(conv.taps()));
        }
        let h = causal(projector, &self.last, &h, self.width);
        self.output.apply(projector, &h, Walk::padded(0, 0))
    }

    /// A stage's resnet and transformers, without its last convolution.
    fn stage(&self, projector: &Projector, stage: &Stage, x: &[f32], time: &[f32]) -> Vec<f32> {
        let mut h = resnet(projector, &stage.resnet, x, time, self.width);
        for block in &stage.blocks {
            transformer(projector, block, &mut h, self.width);
        }
        h
    }
}

/// The sinusoids of time `t`, in matcha's layout: 160 sines, then their
/// cosines, of `1000 t` at frequencies from 1 down to 1/10000.
fn sinusoid(t: f64) -> Vec<f32> {
    let half = TIME / 2;
    let mut out = vec![0.0f32; TIME];
    for i in 0..half {
        let frequency = (-(i as f64) * 10_000f64.ln() / (half - 1) as f64).exp();
        out[i] = (1000.0 * t * frequency).sin() as f32;
        out[i + half] = (1000.0 * t * frequency).cos() as f32;
    }
    out
}

/// `CausalBlock1D`: the causal convolution, the layer norm over each row,
/// and Mish.
fn causal(projector: &Projector, block: &Causal, x: &[f32], width: usize) -> Vec<f32> {
    let mut h = block
        .conv
        .apply(projector, x, Walk::causal(block.conv.taps()));
    let mut normed = vec![0.0; h.len()];
    vit::layer_norm_rows(projector, &h, &block.norm, EPS, &mut normed);
    h = normed;
    map(projector, &mut h, width, &mish);
    h
}

/// `CausalResnetBlock1D`: two causal blocks, the second after the time's
/// embedding is added to every row, and the residual's map of the input.
fn resnet(
    projector: &Projector,
    block: &Resnet,
    x: &[f32],
    time: &[f32],
    width: usize,
) -> Vec<f32> {
    let mut h = causal(projector, &block.block1, x, width);
    let activated: Vec<f32> = time.iter().map(|&v| mish(v)).collect();
    let mut shift = vec![0.0; width];
    projector.multiply(
        &activated,
        activated.len(),
        &mut [(&block.time, &mut shift)],
    );
    for row in h.chunks_exact_mut(width) {
        row.iter_mut().zip(&shift).for_each(|(v, s)| *v += s);
    }
    let mut h = causal(projector, &block.block2, &h, width);
    let residual = block.residual.apply(projector, x, Walk::padded(0, 0));
    h.iter_mut().zip(&residual).for_each(|(h, r)| *h += r);
    h
}

/// A transformer block on the rows of `x`, in place: attention of every row
/// to every row after a layer norm, and the GELU network after another,
/// each added to the rows.
fn transformer(projector: &Projector, block: &Transformer, x: &mut [f32], width: usize) {
    let rows = x.len() / width;
    let inner = block.q.rows;
    let mut normed = vec![0.0; x.len()];
    vit::layer_norm_rows(projector, x, &block.norm1, EPS, &mut normed);
    let (mut q, mut k, mut v) = (
        vec![0.0; rows * inner],
        vec![0.0; rows * inner],
        vec![0.0; rows * inner],
    );
    vit::multiply(
        projector,
        &normed,
        width,
        &mut [(&block.q, &mut q), (&block.k, &mut k), (&block.v, &mut v)],
    );
    let mut attended = vec![0.0; rows * inner];
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    vit::attend(
        projector,
        &q,
        &k,
        &v,
        HEADS,
        std::slice::from_ref(&(0..rows)),
        scale,
        &mut attended,
    );
    let mut out = vec![0.0; rows * width];
    vit::multiply(projector, &attended, inner, &mut [(&block.out, &mut out)]);
    vit::add(x, &out);
    vit::layer_norm_rows(projector, x, &block.norm3, EPS, &mut normed);
    let mut up = vec![0.0; rows * block.up.rows];
    vit::multiply(projector, &normed, width, &mut [(&block.up, &mut up)]);
    let up_width = block.up.rows;
    vit::activate(projector, vit::Activation::GeluErf, &mut up);
    vit::multiply(projector, &up, up_width, &mut [(&block.down, &mut out)]);
    vit::add(x, &out);
}

/// `f` on every value of `x`, rows `width` wide, on the projector's
/// threads, some rows each.
fn map(projector: &Projector, x: &mut [f32], width: usize, f: &(dyn Fn(f32) -> f32 + Sync)) {
    let rows = x.len() / width;
    let shared = SharedOut(x.as_mut_ptr());
    projector.pool().ranges(rows, 64, &|range| {
        // SAFETY: the ranges of rows are disjoint and lie inside `x`.
        let values = unsafe { shared.slice(range.start * width, range.len() * width) };
        values.iter_mut().for_each(|v| *v = f(*v));
    });
}

/// Mish: `x tanh(softplus(x))`, with PyTorch's softplus, which is `x` itself
/// above 20.
pub(crate) fn mish(x: f32) -> f32 {
    let softplus = if x > 20.0 { x } else { x.exp().ln_1p() };
    x * softplus.tanh()
}

/// SiLU: `x sigmoid(x)`.
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activations_follow_pytorch() {
        // Values of torch.nn.functional.mish and silu.
        for (x, mish_of, silu_of) in [
            (0.0f32, 0.0f32, 0.0f32),
            (1.0, 0.865_098_4, 0.731_058_6),
            (-2.0, -0.252_501_2, -0.238_405_84),
            (25.0, 25.0, 25.0),
        ] {
            assert!((mish(x) - mish_of).abs() < 1e-6, "{x}: {}", mish(x));
            assert!((silu(x) - silu_of).abs() < 1e-6, "{x}: {}", silu(x));
        }
    }

    #[test]
    fn sinusoids_are_matchas() {
        let t = 0.5;
        let s = sinusoid(t);
        assert_eq!(s.len(), TIME);
        // The first frequency is one, the last 1/10000.
        assert!((f64::from(s[0]) - (500.0f64).sin()).abs() < 1e-6);
        assert!((f64::from(s[160]) - (500.0f64).cos()).abs() < 1e-6);
        assert!((f64::from(s[159]) - (500.0f64 / 10_000.0).sin()).abs() < 1e-6);
    }
}
