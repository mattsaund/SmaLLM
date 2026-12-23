//! Kyutai's Mimi codec, as Pocket TTS and Moshi run it and llama.cpp's
//! `mtmd` ports it (`pockettts-seanet.cpp` and `moshi.cpp`).
//!
//! Mimi turns sound at 24 kHz into rows at 12.5 a second, and back. Its
//! encoder is a SEANet: a causal convolution, then stages that each run a
//! residual unit and a strided convolution that shrinks time by the stage's
//! ratio, then a last convolution. A residual unit adds to its input an ELU,
//! a convolution of 3 to half the channels, an ELU and a convolution of 1
//! back. A transformer follows at the encoder's rate, and a strided
//! convolution takes it to the frame rate. The decoder mirrors it: a
//! transposed convolution of each channel from the frame rate, the
//! transformer, then a SEANet whose stages each run a transposed
//! convolution that grows time and a residual unit.
//!
//! ```text
//! encoder: conv_in, (res, elu, conv/stride)*, elu, conv_out, transformer, down
//! decoder: up, transformer, conv_in, (elu, convtr*stride, res)*, elu, conv_out
//! ```
//!
//! Every step is causal, so both directions stream: each convolution keeps
//! the steps before a call as the context of the next, each transposed one
//! keeps what spills past the end of a call to add to the start of the next,
//! and the transformer keeps the keys and values of the 249 rows before.
//! Its blocks are pre-norm, with a layer scale on both residual paths, a
//! rope, and attention that sees a row and the 249 before it. A stream started from nothing gives what the model's code
//! gives for the whole sound at once: zeros before the first step, and the
//! first row repeated before the downsampling convolution, whose padding
//! repeats its edge.
//!
//! Moshi's Mimi quantizes the rows with a split residual quantizer: one
//! codebook of meaning on a projection of the row, and residual codebooks
//! of sound on another, nearest entry by entry ([`SplitRvq`]). Pocket TTS
//! has no codebooks: its rows are continuous. Qwen3-TTS reads the codes of
//! a recording with an encoder and a quantizer of the same build, in the
//! layout of the `transformers` library.
//!
//! The ratios and strides come from the kernels' shapes, each twice its
//! stride, as Mimi builds them: Pocket TTS's SEANet has ratios 4, 5 and 6 and
//! a downsampling of 16, Moshi's 4, 5, 6 and 8 and one of 2. Both make a
//! frame of 1,920 samples.

use super::super::{Projector, SharedOut, gemm, vit};
use crate::error::{Error, Result};
use crate::gguf::Mapping;
use crate::model::{Linear, Matrix, Norm};
use crate::tensor::TensorType;
use crate::tensor::quant::dequantize_row;

/// The rate Mimi hears and speaks at.
pub(crate) const SAMPLE_RATE: u32 = 24_000;

/// The rows the transformer's attention sees: a row and those before it.
const CONTEXT: usize = 250;

/// The base of the transformer's rope.
const ROPE_BASE: f64 = 10_000.0;

/// The epsilon of the transformer's layer norms.
const EPS: f32 = 1e-5;

/// Frames run through at a time, as many as llama.cpp's loop decodes at
/// once. A call of more frames goes through in pieces of this many, the
/// state carried from one to the next, which keeps the memory of the stages
/// at 24 kHz small whatever the call's length.
const BLOCK_FRAMES: usize = 8;

/// Output steps of a convolution gathered at a time: enough that the
/// multiply has work for a dozen threads.
const GATHER_STEPS: usize = 2048;

/// Floats of a transposed convolution's taps made at a time.
const SPREAD_FLOATS: usize = 1 << 20;

/// Queries of a head that a unit of the transformer's attention scores
/// together.
const QUERY_BLOCK: usize = 16;

/// The GELU of the transformer's networks: Pocket TTS's is the tanh form,
/// Moshi's the exact one, with the error function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gelu {
    Tanh,
    Erf,
}

/// Which two numbers of a head turn together in the rope of a transformer.
/// The rows of a file's queries and keys are ordered for one of them.
#[derive(Clone, Copy)]
pub(crate) enum Rope {
    /// Neighbors, as Mimi's own code pairs them, and ggml's normal rope.
    Neighbors,
    /// Each with the one half a head further, as the `transformers` library
    /// pairs them.
    Halves,
}

/// A causal convolution over time, as Mimi's `StreamingConv1d`. Each output
/// step reads `kernel` steps of every input channel, `dilation` apart, the
/// last of them the last step of its stride. The steps before the first
/// come from a context that a stream keeps between calls.
struct Conv {
    /// The kernel as a matrix: a row for each output channel, the taps of an
    /// input channel after another's, as the file stores it.
    map: Linear,
    kernel: usize,
    stride: usize,
    dilation: usize,
    inputs: usize,
}

impl Conv {
    /// The convolution `{name}.weight`, of `stride`, with its bias where the
    /// file has one. Its shape is `[kernel, inputs, outputs]`.
    fn bind(projector: &Projector, name: &str, stride: usize) -> Result<Conv> {
        let weight = format!("{name}.weight");
        let (kernel, inputs, outputs) = kernel_shape(projector, &weight)?;
        if stride == 0 || kernel < stride {
            return Err(Error::format(format!(
                "{weight} is shorter than its stride"
            )));
        }
        let mut map = vit::matrix_of(projector, &weight, outputs)?;
        let bias = format!("{name}.bias");
        if projector.gguf().tensor(&bias).is_some() {
            map.bias = Some(projector.vector(&bias, outputs)?);
        }
        Ok(Conv {
            map,
            kernel,
            stride,
            dilation: 1,
            inputs,
        })
    }

    /// The steps of context it keeps: what its kernel reaches back past
    /// the steps of a stride.
    fn context(&self) -> usize {
        (self.kernel - 1) * self.dilation + 1 - self.stride
    }

    /// The channels it makes.
    fn outputs(&self) -> usize {
        self.map.rows
    }

    /// A context of zeros, as a stream starts.
    fn start(&self) -> Vec<f32> {
        vec![0.0; self.context() * self.inputs]
    }

    /// The convolution of `x`, steps of `inputs` channels, after the steps in
    /// `context`. The context becomes the last steps read. A sound may end
    /// within a stride, which zeros fill up. The patches each output reads
    /// are gathered a few thousand at a time, on the projector's threads, and
    /// multiplied by the kernel.
    fn run(&self, projector: &Projector, context: &mut [f32], x: &[f32]) -> Vec<f32> {
        let (k, s, c) = (self.kernel, self.stride, self.inputs);
        let count = (x.len() / c).div_ceil(s);
        let outputs = self.outputs();
        let mut out = vec![0.0f32; count * outputs];
        if k == 1 && s == 1 {
            vit::multiply(projector, x, c, &mut [(&self.map, &mut out)]);
            return out;
        }
        let steps = context.len() + count * s * c;
        let mut padded = Vec::with_capacity(steps);
        padded.extend_from_slice(context);
        padded.extend_from_slice(x);
        padded.resize(steps, 0.0);
        let cols = c * k;
        let mut patches = vec![0.0f32; GATHER_STEPS.min(count) * cols];
        for (piece, out) in out.chunks_mut(GATHER_STEPS * outputs).enumerate() {
            let rows = out.len() / outputs;
            let patches = &mut patches[..rows * cols];
            let at = SharedOut(patches.as_mut_ptr());
            projector.pool().ranges(rows, 256, &|range| {
                for row in range {
                    // SAFETY: each row's patch is written by one thread,
                    // inside `patches`.
                    let patch = unsafe { at.slice(row * cols, cols) };
                    let first = (piece * GATHER_STEPS + row) * s;
                    for tap in 0..k {
                        let step = &padded[(first + tap * self.dilation) * c..][..c];
                        for (channel, &value) in step.iter().enumerate() {
                            patch[channel * k + tap] = value;
                        }
                    }
                }
            });
            vit::multiply(projector, patches, cols, &mut [(&self.map, out)]);
        }
        let kept = context.len();
        context.copy_from_slice(&padded[padded.len() - kept..]);
        out
    }
}

/// A transposed convolution over time, as Mimi's `StreamingConvTranspose1d`:
/// each input step spreads `kernel` steps of outputs from its place times
/// the stride. What spills past the steps of a call is kept, without the
/// bias, and added to the first steps of the next, as the model's streaming
/// code does.
struct ConvTr {
    /// The kernel as a matrix in memory of its own: a row for each tap and
    /// output channel, the outputs of a tap together, and a column for each
    /// input channel. The file stores it the other way round.
    map: Linear,
    memory: Mapping,
    bias: Vec<f32>,
    kernel: usize,
    stride: usize,
    inputs: usize,
    outputs: usize,
}

impl ConvTr {
    /// The transposed convolution `{name}.weight` and its bias, of the
    /// stride half its kernel, as Mimi's are. Its shape is `[kernel,
    /// outputs, inputs]`.
    fn bind(projector: &Projector, name: &str) -> Result<ConvTr> {
        let weight = format!("{name}.weight");
        let (kernel, outputs, inputs) = kernel_shape(projector, &weight)?;
        if kernel % 2 != 0 {
            return Err(Error::format(format!("{weight} is not twice its stride")));
        }
        let (memory, map) = transposed(projector, &weight, kernel, outputs, inputs)?;
        Ok(ConvTr {
            map,
            memory,
            bias: projector.vector(&format!("{name}.bias"), outputs)?,
            kernel,
            stride: kernel / 2,
            inputs,
            outputs,
        })
    }

    /// The tail a stream starts with: nothing spilled yet.
    fn start(&self) -> Vec<f32> {
        vec![0.0; (self.kernel - self.stride) * self.outputs]
    }

    /// The transposed convolution of `x`, steps of `inputs` channels: a
    /// stride of steps for each, after `partial` is added to the first. The
    /// taps of a few thousand input steps are made at a time, by a multiply,
    /// and added where they land.
    fn run(&self, projector: &Projector, partial: &mut [f32], x: &[f32]) -> Vec<f32> {
        let (k, s, oc) = (self.kernel, self.stride, self.outputs);
        let steps = x.len() / self.inputs;
        let mut y = vec![0.0f32; (steps * s + k - s) * oc];
        let piece = (SPREAD_FLOATS / (k * oc)).max(1);
        let mut spread = vec![0.0f32; piece.min(steps) * k * oc];
        for first in (0..steps).step_by(piece) {
            let count = piece.min(steps - first);
            let spread = &mut spread[..count * k * oc];
            let rows = &x[first * self.inputs..(first + count) * self.inputs];
            gemm::multiply(
                projector,
                &self.memory,
                rows,
                self.inputs,
                &self.map,
                spread,
            );
            for (t, taps) in spread.chunks_exact(k * oc).enumerate() {
                let at = (first + t) * s * oc;
                vit::add(&mut y[at..at + k * oc], taps);
            }
        }
        vit::add(&mut y[..partial.len()], partial);
        let emitted = steps * s * oc;
        partial.copy_from_slice(&y[emitted..]);
        y.truncate(emitted);
        for row in y.chunks_exact_mut(oc) {
            vit::add(row, &self.bias);
        }
        y
    }
}

/// Mimi's upsampling from the frame rate (`ConvTrUpsample1d`): a
/// transposed convolution of each channel on its own, with a kernel of twice
/// its stride and no bias.
struct Upsample {
    /// The taps, the channels of a tap together.
    taps: Vec<f32>,
    kernel: usize,
    stride: usize,
    channels: usize,
}

impl Upsample {
    /// The upsampling `{name}`, whose shape is `[kernel, 1, channels]`.
    fn bind(projector: &Projector, name: &str) -> Result<Upsample> {
        let (kernel, one, channels) = kernel_shape(projector, name)?;
        if one != 1 || kernel % 2 != 0 {
            return Err(Error::format(format!(
                "{name} is not an upsampling of each channel"
            )));
        }
        let by_channel = projector.vector(name, kernel * channels)?;
        let mut taps = vec![0.0f32; kernel * channels];
        for (channel, values) in by_channel.chunks_exact(kernel).enumerate() {
            for (tap, &value) in values.iter().enumerate() {
                taps[tap * channels + channel] = value;
            }
        }
        Ok(Upsample {
            taps,
            kernel,
            stride: kernel / 2,
            channels,
        })
    }

    /// The tail a stream starts with.
    fn start(&self) -> Vec<f32> {
        vec![0.0; (self.kernel - self.stride) * self.channels]
    }

    /// The upsampling of `x`, rows of `channels`: a stride of rows for each,
    /// after `partial` is added to the first, as [`ConvTr::run`].
    fn run(&self, partial: &mut [f32], x: &[f32]) -> Vec<f32> {
        let (k, s, c) = (self.kernel, self.stride, self.channels);
        let steps = x.len() / c;
        let mut y = vec![0.0f32; (steps * s + k - s) * c];
        for (t, row) in x.chunks_exact(c).enumerate() {
            for (tap, taps) in self.taps.chunks_exact(c).enumerate() {
                let out = &mut y[(t * s + tap) * c..][..c];
                for ((out, &value), &weight) in out.iter_mut().zip(row).zip(taps) {
                    *out += value * weight;
                }
            }
        }
        vit::add(&mut y[..partial.len()], partial);
        let emitted = steps * s * c;
        partial.copy_from_slice(&y[emitted..]);
        y.truncate(emitted);
        y
    }
}

/// How a SEANet stage changes the rate: a strided convolution in the
/// encoder, a transposed one in the decoder.
enum Scale {
    Down(Conv),
    Up(ConvTr),
}

/// A stage of a SEANet: its change of rate and its residual unit.
struct Stage {
    scale: Scale,
    /// The residual unit's convolution of 3 to half the channels, and its
    /// pointwise one back.
    res1: Conv,
    res2: Conv,
}

/// A SEANet, either way.
struct Seanet {
    conv_in: Conv,
    stages: Vec<Stage>,
    conv_out: Conv,
}

/// What a SEANet keeps between the calls of a stream: each convolution's
/// context and each transposed one's tail.
#[derive(Clone)]
struct SeanetState {
    conv_in: Vec<f32>,
    /// Each stage's change of rate, then its residual unit.
    stages: Vec<(Vec<f32>, Vec<f32>)>,
    conv_out: Vec<f32>,
}

impl Seanet {
    /// The SEANet under `prefix`: `a.seanet` for an encoder, which shrinks
    /// time, or `a.gen.wav.seanet` for a decoder, which grows it. Its stages
    /// are as many as the file has.
    fn bind(projector: &Projector, prefix: &str, decoder: bool) -> Result<Seanet> {
        let file = projector.gguf();
        let count = (0..)
            .take_while(|stage| {
                file.tensor(&format!("{prefix}.blk.{stage}.scale_conv.weight"))
                    .is_some()
            })
            .count();
        if count == 0 {
            return Err(Error::format(format!("{prefix} has no stages")));
        }
        let mut stages = Vec::with_capacity(count);
        for index in 0..count {
            let name = |part: &str| format!("{prefix}.blk.{index}.{part}");
            let scale = match decoder {
                true => Scale::Up(ConvTr::bind(projector, &name("scale_conv"))?),
                false => {
                    let weight = name("scale_conv.weight");
                    let (kernel, ..) = kernel_shape(projector, &weight)?;
                    if kernel % 2 != 0 {
                        return Err(Error::format(format!("{weight} is not twice its stride")));
                    }
                    Scale::Down(Conv::bind(projector, &name("scale_conv"), kernel / 2)?)
                }
            };
            stages.push(Stage {
                scale,
                res1: Conv::bind(projector, &name("res_conv1"), 1)?,
                res2: Conv::bind(projector, &name("res_conv2"), 1)?,
            });
        }
        let seanet = Seanet {
            conv_in: Conv::bind(projector, &format!("{prefix}.conv_in"), 1)?,
            stages,
            conv_out: Conv::bind(projector, &format!("{prefix}.conv_out"), 1)?,
        };
        seanet.check(prefix)?;
        Ok(seanet)
    }

    /// Checks that each step reads as many channels as the one before
    /// makes, so a broken file is refused when it is bound, not when it
    /// runs.
    fn check(&self, prefix: &str) -> Result<()> {
        let mut channels = self.conv_in.outputs();
        for stage in &self.stages {
            let (reads, makes) = match &stage.scale {
                Scale::Down(conv) => (conv.inputs, conv.outputs()),
                Scale::Up(conv) => (conv.inputs, conv.outputs),
            };
            let (res_in, res_out) = (stage.res1.inputs, stage.res2.outputs());
            let res_ok = stage.res1.outputs() == stage.res2.inputs && stage.res2.kernel == 1;
            let fits = match &stage.scale {
                Scale::Down(_) => res_in == channels && res_out == channels && reads == channels,
                Scale::Up(_) => reads == channels && res_in == makes && res_out == makes,
            };
            if !fits || !res_ok {
                return Err(Error::format(format!(
                    "the stages of {prefix} do not fit together"
                )));
            }
            channels = makes;
        }
        if self.conv_out.inputs != channels {
            return Err(Error::format(format!(
                "the last convolution of {prefix} does not fit its stages"
            )));
        }
        Ok(())
    }

    /// The steps of sound a step of its far end stands for: the product of
    /// its strides.
    fn hop(&self) -> usize {
        let stride = |stage: &Stage| match &stage.scale {
            Scale::Down(conv) => conv.stride,
            Scale::Up(conv) => conv.stride,
        };
        self.stages.iter().map(stride).product()
    }

    /// A state of nothing heard yet.
    fn start(&self) -> SeanetState {
        let stages = self.stages.iter().map(|stage| {
            let scale = match &stage.scale {
                Scale::Down(conv) => conv.start(),
                Scale::Up(conv) => conv.start(),
            };
            (scale, stage.res1.start())
        });
        SeanetState {
            conv_in: self.conv_in.start(),
            stages: stages.collect(),
            conv_out: self.conv_out.start(),
        }
    }

    /// The encoder's rows of `x`, steps of sound, a whole number of hops of
    /// them but at the end of the sound.
    fn encode(&self, projector: &Projector, state: &mut SeanetState, x: &[f32]) -> Vec<f32> {
        let mut x = self.conv_in.run(projector, &mut state.conv_in, x);
        for (stage, (scale, residual)) in self.stages.iter().zip(&mut state.stages) {
            stage.residual(projector, residual, &mut x);
            elu(projector, &mut x);
            if let Scale::Down(conv) = &stage.scale {
                x = conv.run(projector, scale, &x);
            }
        }
        elu(projector, &mut x);
        self.conv_out.run(projector, &mut state.conv_out, &x)
    }

    /// The decoder's sound of `x`, rows at its near end.
    fn decode(&self, projector: &Projector, state: &mut SeanetState, x: &[f32]) -> Vec<f32> {
        let mut x = self.conv_in.run(projector, &mut state.conv_in, x);
        for (stage, (scale, residual)) in self.stages.iter().zip(&mut state.stages) {
            elu(projector, &mut x);
            if let Scale::Up(conv) = &stage.scale {
                x = conv.run(projector, scale, &x);
            }
            stage.residual(projector, residual, &mut x);
        }
        elu(projector, &mut x);
        self.conv_out.run(projector, &mut state.conv_out, &x)
    }
}

impl Stage {
    /// The residual unit: `x += res2(elu(res1(elu(x))))`, with the first
    /// convolution's context in `context`.
    fn residual(&self, projector: &Projector, context: &mut [f32], x: &mut [f32]) {
        let mut h = x.to_vec();
        elu(projector, &mut h);
        let mut h = self.res1.run(projector, context, &h);
        elu(projector, &mut h);
        let h = self.res2.run(projector, &mut [], &h);
        vit::add(x, &h);
    }
}

/// A block of the transformer.
struct Layer {
    norm1: Norm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    scale1: Vec<f32>,
    norm2: Norm,
    up: Linear,
    down: Linear,
    scale2: Vec<f32>,
}

/// Mimi's transformer: causal, each row seeing itself and the rows before
/// it within the context, with a rope.
struct Transformer {
    layers: Vec<Layer>,
    width: usize,
    heads: usize,
    n_ff: usize,
    gelu: Gelu,
    rope: Rope,
    /// The rows attention sees, 250 in Mimi.
    context: usize,
}

/// What the transformer keeps between the calls of a stream: the number of
/// rows it has read, which is the position of the next, and each block's
/// keys and values of the last rows, up to one fewer than the context.
#[derive(Clone)]
struct TransformerState {
    position: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl Transformer {
    /// The blocks under `{prefix}.blk.`, as many as the file has, `heads`
    /// heads each.
    fn bind(projector: &Projector, prefix: &str, heads: usize, gelu: Gelu) -> Result<Transformer> {
        let file = projector.gguf();
        let count = (0..)
            .take_while(|layer| {
                file.tensor(&format!("{prefix}.blk.{layer}.attn_q.weight"))
                    .is_some()
            })
            .count();
        let first = file
            .tensor(&format!("{prefix}.blk.0.attn_q.weight"))
            .ok_or_else(|| Error::format(format!("{prefix} has no transformer")))?;
        let width = first.cols();
        let n_ff = file
            .tensor(&format!("{prefix}.blk.0.ffn_up.weight"))
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format(format!("{prefix} has no network")))?;
        if heads == 0 || width % heads != 0 || (width / heads) % 2 != 0 {
            return Err(Error::format(format!(
                "the heads of {prefix} do not divide its width"
            )));
        }
        let mut layers = Vec::with_capacity(count);
        for index in 0..count {
            let name = |part: &str| format!("{prefix}.blk.{index}.{part}");
            layers.push(Layer {
                norm1: projector.norm(&name("ln1"), width)?,
                q: projector.linear(&name("attn_q"), width, width)?,
                k: projector.linear(&name("attn_k"), width, width)?,
                v: projector.linear(&name("attn_v"), width, width)?,
                out: projector.linear(&name("attn_out"), width, width)?,
                scale1: projector.vector(&name("ls1.weight"), width)?,
                norm2: projector.norm(&name("ln2"), width)?,
                up: projector.linear(&name("ffn_up"), n_ff, width)?,
                down: projector.linear(&name("ffn_down"), width, n_ff)?,
                scale2: projector.vector(&name("ls2.weight"), width)?,
            });
        }
        Ok(Transformer {
            layers,
            width,
            heads,
            n_ff,
            gelu,
            rope: Rope::Neighbors,
            context: CONTEXT,
        })
    }

    /// A state of no rows read.
    fn start(&self) -> TransformerState {
        TransformerState {
            position: 0,
            keys: vec![Vec::new(); self.layers.len()],
            values: vec![Vec::new(); self.layers.len()],
        }
    }

    /// Runs the rows of `x` through the blocks, in place, after the rows
    /// the state has read.
    fn run(&self, projector: &Projector, state: &mut TransformerState, x: &mut [f32]) {
        let d = self.width;
        let n = x.len() / d;
        if n == 0 {
            return;
        }
        let head_dim = d / self.heads;
        let angles = rope_angles(state.position, n, head_dim);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut h = vec![0.0f32; n * d];
        let mut middle = vec![0.0f32; n * self.n_ff];
        let mut out = vec![0.0f32; n * d];
        let layers = self
            .layers
            .iter()
            .zip(&mut state.keys)
            .zip(&mut state.values);
        for ((layer, keys), values) in layers {
            vit::layer_norm_rows(projector, x, &layer.norm1, EPS, &mut h);
            // The rows kept from before, then this call's: the queries of
            // the rows kept are not asked for.
            let before = keys.len() / d;
            let total = before + n;
            let mut q = vec![0.0f32; total * d];
            keys.resize(total * d, 0.0);
            values.resize(total * d, 0.0);
            vit::multiply(
                projector,
                &h,
                d,
                &mut [
                    (&layer.q, &mut q[before * d..]),
                    (&layer.k, &mut keys[before * d..]),
                    (&layer.v, &mut values[before * d..]),
                ],
            );
            rotate_pairs(&mut q[before * d..], &angles, head_dim, self.rope);
            rotate_pairs(&mut keys[before * d..], &angles, head_dim, self.rope);
            let mut mixed = vec![0.0f32; total * d];
            attend_window(
                projector,
                (&q, keys, values),
                (self.heads, d),
                (before, self.context),
                scale,
                &mut mixed,
            );
            vit::multiply(
                projector,
                &mixed[before * d..],
                d,
                &mut [(&layer.out, &mut out)],
            );
            add_scaled(x, &out, &layer.scale1);
            // What the next call sees of this one.
            let kept = (self.context - 1).min(total);
            keys.drain(..(total - kept) * d);
            values.drain(..(total - kept) * d);
            vit::layer_norm_rows(projector, x, &layer.norm2, EPS, &mut h);
            vit::multiply(projector, &h, d, &mut [(&layer.up, &mut middle)]);
            gelu(projector, &mut middle, self.gelu);
            vit::multiply(
                projector,
                &middle,
                self.n_ff,
                &mut [(&layer.down, &mut out)],
            );
            add_scaled(x, &out, &layer.scale2);
        }
        state.position += n;
    }
}

/// Mimi's encoder, from sound to rows at the frame rate.
pub(crate) struct Encoder {
    seanet: Seanet,
    transformer: Transformer,
    /// The convolution to the frame rate, of twice its stride, without a
    /// bias, whose padding repeats the first row.
    down: Conv,
}

/// What the encoder keeps between the calls of a stream.
#[derive(Clone)]
pub(crate) struct EncoderState {
    seanet: SeanetState,
    transformer: TransformerState,
    down: Vec<f32>,
    /// Whether the downsampling has read a row, before which its context
    /// is the first row repeated.
    started: bool,
}

impl Encoder {
    /// The encoder of the file: its SEANet under `a.seanet`, its transformer
    /// under `a.blk` with `heads` heads, and its downsampling `a.downsample.conv`.
    pub fn bind(projector: &Projector, heads: usize, gelu: Gelu) -> Result<Encoder> {
        Encoder::bind_with(projector, "a", heads, gelu, Rope::Neighbors)
    }

    /// [`bind`](Self::bind) with the transformer under `{prefix}.blk` and its
    /// rope.
    pub fn bind_with(
        projector: &Projector,
        prefix: &str,
        heads: usize,
        gelu: Gelu,
        rope: Rope,
    ) -> Result<Encoder> {
        let seanet = Seanet::bind(projector, "a.seanet", false)?;
        let mut transformer = Transformer::bind(projector, prefix, heads, gelu)?;
        transformer.rope = rope;
        let weight = "a.downsample.conv.weight";
        let (kernel, ..) = kernel_shape(projector, weight)?;
        if kernel % 2 != 0 {
            return Err(Error::format(format!("{weight} is not twice its stride")));
        }
        let down = Conv::bind(projector, "a.downsample.conv", kernel / 2)?;
        let width = transformer.width;
        if seanet.conv_out.outputs() != width || down.inputs != width {
            return Err(Error::format(
                "the encoder's transformer does not fit its convolutions",
            ));
        }
        Ok(Encoder {
            seanet,
            transformer,
            down,
        })
    }

    /// The samples of a frame: a row of what the encoder makes.
    pub fn frame_samples(&self) -> usize {
        self.seanet.hop() * self.down.stride
    }

    /// The width of its rows.
    pub fn width(&self) -> usize {
        self.down.outputs()
    }

    /// A state of nothing heard.
    pub fn start(&self) -> EncoderState {
        EncoderState {
            seanet: self.seanet.start(),
            transformer: self.transformer.start(),
            down: self.down.start(),
            started: false,
        }
    }

    /// The rows of `samples`, at 24 kHz, a whole number of frames of them,
    /// after what `state` has heard: a row of [`width`](Self::width) for
    /// each frame. They go through a few frames at a time.
    pub fn encode(
        &self,
        projector: &Projector,
        state: &mut EncoderState,
        samples: &[f32],
    ) -> Vec<f32> {
        let whole = samples.len() - samples.len() % self.frame_samples();
        self.encode_blocks(projector, state, &samples[..whole])
    }

    /// The rows of `samples`, a sound from its start to its end, a frame of
    /// which the end may cut short. The model's code fills such a frame up in
    /// front of each convolution by itself, with zeros, and in front of the
    /// downsampling with its last row, which is not the same as a sound with
    /// silence after it.
    pub fn encode_clip(&self, projector: &Projector, samples: &[f32]) -> Vec<f32> {
        self.encode_blocks(projector, &mut self.start(), samples)
    }

    /// [`encode`](Self::encode) of samples whose last frame may be cut short,
    /// after which `state` has reached the end of its sound.
    fn encode_blocks(
        &self,
        projector: &Projector,
        state: &mut EncoderState,
        samples: &[f32],
    ) -> Vec<f32> {
        let frame = self.frame_samples();
        let width = self.transformer.width;
        let mut rows = Vec::with_capacity(samples.len().div_ceil(frame) * self.width());
        for block in samples.chunks(BLOCK_FRAMES * frame) {
            let mut x = self.seanet.encode(projector, &mut state.seanet, block);
            self.transformer
                .run(projector, &mut state.transformer, &mut x);
            // The padding of the downsampling repeats its first row, and its
            // last one.
            if !state.started {
                for step in state.down.chunks_exact_mut(width) {
                    step.copy_from_slice(&x[..width]);
                }
                state.started = true;
            }
            while x.len() / width % self.down.stride != 0 {
                x.extend_from_within(x.len() - width..);
            }
            rows.extend(self.down.run(projector, &mut state.down, &x));
        }
        rows
    }
}

/// Mimi's decoder, from rows at the frame rate to sound.
pub(crate) struct Decoder {
    up: Upsample,
    transformer: Transformer,
    seanet: Seanet,
}

/// What the decoder keeps between the calls of a stream.
#[derive(Clone)]
pub(crate) struct DecoderState {
    up: Vec<f32>,
    transformer: TransformerState,
    seanet: SeanetState,
}

impl Decoder {
    /// The decoder of the file: its upsampling `a.gen.wav.upsample`, its
    /// transformer under `a.gen.wav.tfm` with `heads` heads, and its SEANet
    /// under `a.gen.wav.seanet`.
    pub fn bind(projector: &Projector, heads: usize, gelu: Gelu) -> Result<Decoder> {
        let up = Upsample::bind(projector, "a.gen.wav.upsample.weight")?;
        let transformer = Transformer::bind(projector, "a.gen.wav.tfm", heads, gelu)?;
        let seanet = Seanet::bind(projector, "a.gen.wav.seanet", true)?;
        let width = transformer.width;
        if up.channels != width || seanet.conv_in.inputs != width || seanet.conv_out.outputs() != 1
        {
            return Err(Error::format(
                "the decoder's transformer does not fit its convolutions",
            ));
        }
        Ok(Decoder {
            up,
            transformer,
            seanet,
        })
    }

    /// The width of the rows it reads.
    pub fn width(&self) -> usize {
        self.transformer.width
    }

    /// The samples it makes of a row.
    pub fn frame_samples(&self) -> usize {
        self.up.stride * self.seanet.hop()
    }

    /// A state of nothing said.
    pub fn start(&self) -> DecoderState {
        DecoderState {
            up: self.up.start(),
            transformer: self.transformer.start(),
            seanet: self.seanet.start(),
        }
    }

    /// The sound of `rows`, rows of [`width`](Self::width) at the frame
    /// rate, after what `state` has said: [`frame_samples`](Self::frame_samples)
    /// samples for each row. They go through a few rows at a time.
    pub fn decode(
        &self,
        projector: &Projector,
        state: &mut DecoderState,
        rows: &[f32],
    ) -> Vec<f32> {
        let width = self.width();
        let mut samples = Vec::with_capacity(rows.len() / width * self.frame_samples());
        for block in rows.chunks(BLOCK_FRAMES * width) {
            let block = &block[..block.len() / width * width];
            if block.is_empty() {
                break;
            }
            let mut x = self.up.run(&mut state.up, block);
            self.transformer
                .run(projector, &mut state.transformer, &mut x);
            samples.extend(self.seanet.decode(projector, &mut state.seanet, &x));
        }
        samples
    }
}

/// Moshi's split residual quantizer: the first codebook quantizes one
/// projection of a row, its meaning, and the others in turn what each
/// leaves of another projection, its sound. Each code is the nearest entry
/// of its codebook. A row of codes decodes to the sum of their entries, each
/// part through a projection back.
pub(crate) struct SplitRvq {
    /// The two projections in, from the encoder's rows, where the file has
    /// them, and the two out, to the decoder's, where it has those.
    first_in: Option<Linear>,
    rest_in: Option<Linear>,
    first_out: Option<Linear>,
    rest_out: Option<Linear>,
    /// The codebooks: the first, then the others one after another, `bins`
    /// entries of `dim` each.
    first: Linear,
    rest: Linear,
    bins: usize,
    dim: usize,
    count: usize,
}

impl SplitRvq {
    /// The quantizer of the file: the codebooks `{prefix}.first.codebook`
    /// and `{prefix}.rest.codebook`, and the projections `in_proj` and
    /// `out_proj` of each, those it has. `a.codec.vq` holds an encoder's,
    /// `a.gen.wav.quant` a decoder's. `width` is the rows' width.
    pub fn bind(projector: &Projector, prefix: &str, width: usize) -> Result<SplitRvq> {
        let file = projector.gguf();
        let book = |name: &str| -> Result<Vec<usize>> {
            file.tensor(name)
                .map(|tensor| tensor.dims.clone())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let first_name = format!("{prefix}.first.codebook.weight");
        let rest_name = format!("{prefix}.rest.codebook.weight");
        let (dim, bins) = match book(&first_name)?[..] {
            [dim, bins] => (dim, bins),
            _ => return Err(Error::format("the first codebook is not a table")),
        };
        let rest = match book(&rest_name)?[..] {
            [d, b, rest] if d == dim && b == bins => rest,
            _ => return Err(Error::format("the codebooks are not alike")),
        };
        let projection = |part: &str, rows: usize, cols: usize| -> Result<Option<Linear>> {
            let name = format!("{prefix}.{part}");
            match file.tensor(&format!("{name}.weight")) {
                Some(_) => projector.linear(&name, rows, cols).map(Some),
                None => Ok(None),
            }
        };
        Ok(SplitRvq {
            first_in: projection("first.in_proj", dim, width)?,
            rest_in: projection("rest.in_proj", dim, width)?,
            first_out: projection("first.out_proj", width, dim)?,
            rest_out: projection("rest.out_proj", width, dim)?,
            first: vit::matrix_of(projector, &first_name, bins)?,
            rest: vit::matrix_of(projector, &rest_name, bins * rest)?,
            bins,
            dim,
            count: rest + 1,
        })
    }

    /// The codes of a frame.
    pub fn count(&self) -> usize {
        self.count
    }

    /// The entries of each codebook.
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// The rows of `codes`, a frame of [`count`](Self::count) codes after
    /// another, each code below [`bins`](Self::bins): the decoder's rows of
    /// `width`.
    pub fn decode(&self, projector: &Projector, codes: &[u32]) -> Result<Vec<f32>> {
        let (Some(first_out), Some(rest_out)) = (&self.first_out, &self.rest_out) else {
            return Err(Error::invalid("this file's codebooks do not decode"));
        };
        if codes.iter().any(|&code| code as usize >= self.bins) {
            return Err(Error::invalid("a code is past its codebook"));
        }
        let frames = codes.len() / self.count;
        let (dim, width) = (self.dim, first_out.rows);
        let map = projector.gguf().mapping();
        let mut first = vec![0.0f32; frames * dim];
        let mut rest = vec![0.0f32; frames * dim];
        let mut entry = vec![0.0f32; dim];
        for (frame, codes) in codes.chunks_exact(self.count).enumerate() {
            super::super::vision::read_row(
                map,
                &self.first.matrix,
                codes[0] as usize,
                &mut first[frame * dim..][..dim],
            );
            let sum = &mut rest[frame * dim..][..dim];
            for (book, &code) in codes[1..].iter().enumerate() {
                let row = book * self.bins + code as usize;
                super::super::vision::read_row(map, &self.rest.matrix, row, &mut entry);
                vit::add(sum, &entry);
            }
        }
        let mut rows = vec![0.0f32; frames * width];
        let mut other = vec![0.0f32; frames * width];
        vit::multiply(projector, &first, dim, &mut [(first_out, &mut rows)]);
        vit::multiply(projector, &rest, dim, &mut [(rest_out, &mut other)]);
        vit::add(&mut rows, &other);
        Ok(rows)
    }

    /// The codes of `rows`, the encoder's rows of `width`: a frame of
    /// [`count`](Self::count) for each row.
    pub fn encode(&self, projector: &Projector, rows: &[f32]) -> Result<Vec<u32>> {
        let (Some(first_in), Some(rest_in)) = (&self.first_in, &self.rest_in) else {
            return Err(Error::invalid("this file's codebooks do not encode"));
        };
        let width = first_in.matrix.cols;
        let frames = rows.len() / width;
        let dim = self.dim;
        let mut first = vec![0.0f32; frames * dim];
        let mut residual = vec![0.0f32; frames * dim];
        vit::multiply(
            projector,
            rows,
            width,
            &mut [(first_in, &mut first), (rest_in, &mut residual)],
        );
        let mut codes = vec![0u32; frames * self.count];
        let book = Linear {
            matrix: self.first.matrix,
            first_row: 0,
            rows: self.bins,
            bias: None,
        };
        for (frame, code) in self
            .nearest(projector, &book, &first)
            .into_iter()
            .enumerate()
        {
            codes[frame * self.count] = code;
        }
        let map = projector.gguf().mapping();
        let mut entry = vec![0.0f32; dim];
        for index in 1..self.count {
            let book = Linear {
                matrix: self.rest.matrix,
                first_row: (index - 1) * self.bins,
                rows: self.bins,
                bias: None,
            };
            let found = self.nearest(projector, &book, &residual);
            for (frame, &code) in found.iter().enumerate() {
                codes[frame * self.count + index] = code;
                let row = book.first_row + code as usize;
                super::super::vision::read_row(map, &book.matrix, row, &mut entry);
                for (value, &taken) in residual[frame * dim..][..dim].iter_mut().zip(&entry) {
                    *value -= taken;
                }
            }
        }
        Ok(codes)
    }

    /// The entry of `book` nearest each row of `x`: the one whose distance
    /// is least, which is the one whose dot product less half its squared
    /// length is greatest.
    fn nearest(&self, projector: &Projector, book: &Linear, x: &[f32]) -> Vec<u32> {
        let (dim, bins) = (self.dim, self.bins);
        let map = projector.gguf().mapping();
        let mut entry = vec![0.0f32; dim];
        let halves: Vec<f32> = (0..bins)
            .map(|bin| {
                super::super::vision::read_row(map, &book.matrix, book.first_row + bin, &mut entry);
                entry
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>() as f32
                    / 2.0
            })
            .collect();
        let mut dots = vec![0.0f32; x.len() / dim * bins];
        vit::multiply(projector, x, dim, &mut [(book, &mut dots)]);
        dots.chunks_exact(bins)
            .map(|dots| {
                let mut best = (0, f32::NEG_INFINITY);
                for (bin, (&dot, &half)) in dots.iter().zip(&halves).enumerate() {
                    if dot - half > best.1 {
                        best = (bin, dot - half);
                    }
                }
                best.0 as u32
            })
            .collect()
    }
}

/// The shape `[kernel, inputs, outputs]` of the convolution `name`.
fn kernel_shape(projector: &Projector, name: &str) -> Result<(usize, usize, usize)> {
    let tensor = projector
        .gguf()
        .tensor(name)
        .ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
    match tensor.shape() {
        Some([kernel, inputs, outputs]) if kernel > 0 && inputs > 0 && outputs > 0 => {
            Ok((kernel, inputs, outputs))
        }
        _ => Err(Error::format(format!("{name} is not a convolution"))),
    }
}

/// The kernel `name` of a transposed convolution, `[kernel, outputs,
/// inputs]` in the file, as a matrix in memory whose rows are its taps
/// and outputs, the outputs of a tap together, and whose columns are its
/// inputs: what a multiply of input steps reads. Floats of 16 or 32 bits
/// keep their type. Anything else becomes floats of 32.
fn transposed(
    projector: &Projector,
    name: &str,
    kernel: usize,
    outputs: usize,
    inputs: usize,
) -> Result<(Mapping, Linear)> {
    let file = projector.gguf();
    let tensor = file
        .tensor(name)
        .ok_or_else(|| Error::format(format!("missing tensor: {name}")))?;
    let stored = tensor.ty.ok_or_else(|| {
        Error::unsupported(format!("{name} uses the {} format", tensor.type_name()))
    })?;
    let data = file.tensor_data(tensor);
    // The source element of a row and a column: input `i`, output `o`, tap `t`
    // is at `(i * outputs + o) * kernel + t`.
    let source = |row: usize, col: usize| (col * outputs + row % outputs) * kernel + row / outputs;
    let rows = kernel * outputs;
    let (ty, bytes) = match stored {
        TensorType::F16 | TensorType::BF16 | TensorType::F32 => {
            let size = stored.block_bytes();
            let mut bytes = vec![0u8; rows * inputs * size];
            for (at, place) in bytes.chunks_exact_mut(size).enumerate() {
                let from = source(at / inputs, at % inputs) * size;
                place.copy_from_slice(&data[from..from + size]);
            }
            (stored, bytes)
        }
        _ => {
            let mut values = vec![0.0f32; rows * inputs];
            let mut all = vec![0.0f32; tensor.n_elements()];
            dequantize_row(stored, data, &mut all);
            for (at, value) in values.iter_mut().enumerate() {
                *value = all[source(at / inputs, at % inputs)];
            }
            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            (TensorType::F32, bytes)
        }
    };
    let row_bytes = ty
        .row_bytes(inputs)
        .ok_or_else(|| Error::format(format!("{name} has a bad row size")))?;
    let map = Linear {
        matrix: Matrix {
            ty,
            rows,
            cols: inputs,
            offset: 0,
            row_bytes,
            scales: None,
        },
        first_row: 0,
        rows,
        bias: None,
    };
    Ok((Mapping::from_vec(bytes), map))
}

/// The ELU of every value, `x` or `e^x - 1` below zero, as Mimi's
/// activations are, on the projector's threads for long rows.
fn elu(projector: &Projector, x: &mut [f32]) {
    let each = |piece: &mut [f32]| piece.iter_mut().for_each(|value| *value = elu_of(*value));
    if x.len() < 1 << 16 {
        return each(x);
    }
    let pieces: Vec<std::sync::Mutex<&mut [f32]>> =
        x.chunks_mut(1 << 15).map(std::sync::Mutex::new).collect();
    projector.pool().run(pieces.len(), &|index| {
        let mut piece = pieces[index].lock().unwrap_or_else(|p| p.into_inner());
        each(&mut piece);
    });
}

/// The ELU of `x`, in operations that vectorize: `e^x - 1` from the
/// engine's exponential below -1/2, and from the first terms of its series
/// above, where `e^x - 1` would lose the digits of a small result. Both are
/// within four parts in ten million of it.
#[inline(always)]
fn elu_of(x: f32) -> f32 {
    let mut series = 1.0 / 40320.0;
    for coefficient in [5040.0, 720.0, 120.0, 24.0, 6.0, 2.0, 1.0] {
        series = series * x + 1.0 / coefficient;
    }
    let series = series * x;
    let far = crate::kernels::exp_approx(x) - 1.0;
    let below = if x > -0.5 { series } else { far };
    if x < 0.0 { below } else { x }
}

/// The GELU of every value of `x`, of the given form.
fn gelu(projector: &Projector, x: &mut [f32], form: Gelu) {
    let activation = match form {
        Gelu::Tanh => vit::Activation::Gelu,
        Gelu::Erf => vit::Activation::GeluErf,
    };
    vit::activate(projector, activation, x);
}

/// `x += y * scale`, `scale` a factor for each channel of a row.
fn add_scaled(x: &mut [f32], y: &[f32], scale: &[f32]) {
    for (x, y) in x
        .chunks_exact_mut(scale.len())
        .zip(y.chunks_exact(scale.len()))
    {
        for ((x, &y), &scale) in x.iter_mut().zip(y).zip(scale) {
            *x += y * scale;
        }
    }
}

/// The angles of the rope for `n` rows from `position` on: for each row,
/// the `(cos, sin)` of each pair of a head. Pair `i` turns by the position
/// times `10000^(-2i / head_dim)`.
fn rope_angles(position: usize, n: usize, head_dim: usize) -> Vec<f32> {
    let pairs = head_dim / 2;
    let mut angles = Vec::with_capacity(n * head_dim);
    for row in 0..n {
        let at = (position + row) as f64;
        for pair in 0..pairs {
            let angle = at * ROPE_BASE.powf(-2.0 * pair as f64 / head_dim as f64);
            angles.push(angle.cos() as f32);
            angles.push(angle.sin() as f32);
        }
    }
    angles
}

/// Turns each head of each row by its row's angles, the numbers paired as
/// `rope` says.
fn rotate_pairs(rows: &mut [f32], angles: &[f32], head_dim: usize, rope: Rope) {
    let width = rows.len() / (angles.len() / head_dim).max(1);
    for (row, angles) in rows
        .chunks_exact_mut(width)
        .zip(angles.chunks_exact(head_dim))
    {
        let turn = |x: &mut f32, y: &mut f32, angle: &[f32]| {
            let (x0, y0) = (*x, *y);
            *x = x0 * angle[0] - y0 * angle[1];
            *y = x0 * angle[1] + y0 * angle[0];
        };
        for head in row.chunks_exact_mut(head_dim) {
            let angles = angles.chunks_exact(2);
            match rope {
                Rope::Neighbors => {
                    for (pair, angle) in head.chunks_exact_mut(2).zip(angles) {
                        let (x, y) = pair.split_at_mut(1);
                        turn(&mut x[0], &mut y[0], angle);
                    }
                }
                Rope::Halves => {
                    let (low, high) = head.split_at_mut(head_dim / 2);
                    for ((x, y), angle) in low.iter_mut().zip(high).zip(angles) {
                        turn(x, y, angle);
                    }
                }
            }
        }
    }
}

/// Causal attention within a window: the queries of the rows from `first`
/// on, of `q`, `k` and `v` together, each see the keys of its own row and
/// of the `context - 1` rows before it. The rows before `first` are the
/// keys and values kept from before, whose queries are not asked for. Their
/// outputs go to the same rows of `out`.
///
/// The keys, values and queries are regrouped by head, each head's rows
/// together, so that the engine's kernels of attention (`dot_rows` and
/// `mix_rows`) read them in a line. A unit of work is a head and a few
/// queries, which read only the keys their windows reach. A few hundred
/// keys of 64 floats are too few for the tiled multiply of the encoders,
/// which packs them first.
fn attend_window(
    projector: &Projector,
    (q, k, v): (&[f32], &[f32], &[f32]),
    (heads, width): (usize, usize),
    (first, context): (usize, usize),
    scale: f32,
    out: &mut [f32],
) {
    let head_dim = width / heads;
    let total = k.len() / width;
    let count = total.saturating_sub(first);
    if count == 0 {
        return;
    }
    // Each head's keys and values together, and its queries, scaled.
    let mut keys = vec![0.0f32; heads * total * head_dim];
    let mut values = vec![0.0f32; heads * total * head_dim];
    let mut queries = vec![0.0f32; heads * count * head_dim];
    for row in 0..total {
        for head in 0..heads {
            let from = row * width + head * head_dim;
            let to = (head * total + row) * head_dim;
            keys[to..to + head_dim].copy_from_slice(&k[from..from + head_dim]);
            values[to..to + head_dim].copy_from_slice(&v[from..from + head_dim]);
            if row >= first {
                let to = (head * count + row - first) * head_dim;
                for (query, &value) in queries[to..to + head_dim]
                    .iter_mut()
                    .zip(&q[from..from + head_dim])
                {
                    *query = value * scale;
                }
            }
        }
    }
    let kernels = projector.kernels();
    let blocks = count.div_ceil(QUERY_BLOCK);
    let out_at = SharedOut(out.as_mut_ptr());
    projector.pool().run(heads * blocks, &|unit| {
        let (head, block) = (unit / blocks, unit % blocks);
        // The block's queries, by row, and the keys their windows reach.
        let start = first + block * QUERY_BLOCK;
        let end = (start + QUERY_BLOCK).min(total);
        let reach = start.saturating_sub(context - 1)..end;
        let n = reach.len();
        let head_keys = &keys[head * total * head_dim..][..total * head_dim];
        let head_values = &values[head * total * head_dim..][..total * head_dim];
        let head_queries =
            &queries[(head * count + start - first) * head_dim..][..(end - start) * head_dim];
        let mut scores = vec![0.0f32; (end - start) * n];
        let reached = reach.start * head_dim..reach.end * head_dim;
        kernels.dot_rows(
            head_queries,
            &head_keys[reached.clone()],
            head_dim,
            &mut scores,
            n,
        );
        for (row, scores) in (start..end).zip(scores.chunks_exact_mut(n)) {
            for (key, score) in reach.clone().zip(scores.iter_mut()) {
                if key > row || row - key >= context {
                    *score = f32::NEG_INFINITY;
                }
            }
            kernels.softmax(scores);
        }
        let mut mixed = vec![0.0f32; (end - start) * head_dim];
        kernels.mix_rows(&scores, &head_values[reached], head_dim, &mut mixed, n);
        for (row, mixed) in (start..end).zip(mixed.chunks_exact(head_dim)) {
            // SAFETY: each unit writes its own head of its own rows, inside
            // `out`.
            let target = unsafe { out_at.slice(row * width + head * head_dim, head_dim) };
            target.copy_from_slice(mixed);
        }
    });
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::tensor::f16::{f16_to_f32, f32_to_f16};
    use crate::testing::Rng;

    /// The tensors of a tiny file, by name: their shape, innermost first,
    /// and the values the file holds.
    pub(crate) type Values = HashMap<String, (Vec<usize>, Vec<f64>)>;

    /// Rows of values, one a step.
    pub(crate) type Rows = Vec<Vec<f64>>;

    /// Builds a tiny file's tensors, recording what it holds.
    pub(crate) struct Tensors {
        pub builder: Builder,
        pub values: Values,
        rng: Rng,
    }

    impl Tensors {
        /// A file of encoders whose encoder of sounds is Pocket TTS's, with
        /// the settings of the tiny codec.
        pub(crate) fn new(seed: u64) -> Tensors {
            let mut builder = Builder::new();
            builder.string("general.architecture", "clip");
            builder.bool("clip.has_audio_encoder", true);
            builder.string("clip.audio.projector_type", "pockettts_spkenc");
            for (key, value) in [
                ("embedding_length", WIDTH as u32),
                ("feed_forward_length", N_FF as u32),
                ("block_count", 2),
                ("attention.head_count", HEADS as u32),
                ("projection_dim", 6),
            ] {
                builder.u32(&format!("clip.audio.{key}"), value);
            }
            Tensors {
                builder,
                values: Values::new(),
                rng: Rng(seed),
            }
        }

        /// A tensor of `dims` with values in `low..high`, in floats of 32
        /// bits or, for `half`, of 16.
        pub(crate) fn add(
            &mut self,
            name: &str,
            dims: &[usize],
            (low, high): (f32, f32),
            half: bool,
        ) {
            let n = dims.iter().product();
            let raw = self.rng.floats(n, low, high);
            let shape: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
            let held: Vec<f64> = match half {
                true => {
                    let bits: Vec<u16> = raw.iter().map(|&v| f32_to_f16(v)).collect();
                    let bytes = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
                    self.builder.tensor(name, &shape, 1, bytes);
                    bits.iter().map(|&b| f64::from(f16_to_f32(b))).collect()
                }
                false => {
                    self.builder.tensor_f32(name, &shape, &raw);
                    raw.iter().map(|&v| f64::from(v)).collect()
                }
            };
            self.values.insert(name.to_string(), (dims.to_vec(), held));
        }

        /// The file.
        pub(crate) fn open(&self) -> Projector {
            Projector::from_gguf(Gguf::from_bytes(self.builder.build()).unwrap(), 2).unwrap()
        }
    }

    /// The width of the tiny transformer, its heads and its network.
    pub(crate) const WIDTH: usize = 8;
    pub(crate) const HEADS: usize = 2;
    pub(crate) const N_FF: usize = 12;

    /// The samples of a frame of the tiny codec: SEANet ratios of 2 and 3,
    /// and a resampling by 2.
    pub(crate) const FRAME: usize = 12;

    /// Adds a SEANet under `prefix` with two filters, of ratios 2 and 3 in
    /// the encoder's order, to rows of [`WIDTH`]. The decoder's kernels of
    /// transposed convolutions are half floats, as the real files have.
    fn seanet(tensors: &mut Tensors, prefix: &str, decoder: bool) {
        let weights = (-0.5, 0.5);
        let biases = (-0.1, 0.1);
        let conv = |tensors: &mut Tensors, name: &str, dims: [usize; 3], bias: usize, half| {
            tensors.add(&format!("{prefix}.{name}.weight"), &dims, weights, half);
            tensors.add(&format!("{prefix}.{name}.bias"), &[bias], biases, false);
        };
        match decoder {
            false => {
                conv(tensors, "conv_in", [7, 1, 2], 2, false);
                for (stage, (ratio, channels)) in [(2, 2), (3, 4)].into_iter().enumerate() {
                    let name = |part: &str| format!("blk.{stage}.{part}");
                    conv(
                        tensors,
                        &name("res_conv1"),
                        [3, channels, channels / 2],
                        channels / 2,
                        false,
                    );
                    conv(
                        tensors,
                        &name("res_conv2"),
                        [1, channels / 2, channels],
                        channels,
                        false,
                    );
                    let scale = [2 * ratio, channels, 2 * channels];
                    conv(tensors, &name("scale_conv"), scale, 2 * channels, false);
                }
                conv(tensors, "conv_out", [3, WIDTH, WIDTH], WIDTH, false);
            }
            true => {
                conv(tensors, "conv_in", [7, WIDTH, WIDTH], WIDTH, false);
                for (stage, (ratio, channels)) in [(3, 8), (2, 4)].into_iter().enumerate() {
                    let name = |part: &str| format!("blk.{stage}.{part}");
                    let scale = [2 * ratio, channels / 2, channels];
                    conv(tensors, &name("scale_conv"), scale, channels / 2, true);
                    let half = channels / 2;
                    conv(
                        tensors,
                        &name("res_conv1"),
                        [3, half, half / 2],
                        half / 2,
                        false,
                    );
                    conv(
                        tensors,
                        &name("res_conv2"),
                        [1, half / 2, half],
                        half,
                        false,
                    );
                }
                conv(tensors, "conv_out", [3, 2, 1], 1, false);
            }
        }
    }

    /// Adds a transformer of two blocks under `prefix`.
    fn transformer(tensors: &mut Tensors, prefix: &str) {
        for block in 0..2 {
            let name = |part: &str| format!("{prefix}.blk.{block}.{part}");
            for norm in ["ln1", "ln2"] {
                tensors.add(
                    &name(&format!("{norm}.weight")),
                    &[WIDTH],
                    (0.5, 1.5),
                    false,
                );
                tensors.add(&name(&format!("{norm}.bias")), &[WIDTH], (-0.2, 0.2), false);
            }
            for map in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                tensors.add(
                    &name(&format!("{map}.weight")),
                    &[WIDTH, WIDTH],
                    (-0.6, 0.6),
                    false,
                );
            }
            tensors.add(&name("ffn_up.weight"), &[WIDTH, N_FF], (-0.5, 0.5), false);
            tensors.add(&name("ffn_down.weight"), &[N_FF, WIDTH], (-0.5, 0.5), false);
            tensors.add(&name("ls1.weight"), &[WIDTH], (-0.5, 0.5), false);
            tensors.add(&name("ls2.weight"), &[WIDTH], (-0.5, 0.5), false);
        }
    }

    /// Adds a tiny Mimi: its encoder, to rows of `latent`, and its decoder,
    /// from rows of [`WIDTH`].
    pub(crate) fn codec(tensors: &mut Tensors, latent: usize) {
        seanet(tensors, "a.seanet", false);
        transformer(tensors, "a");
        tensors.add(
            "a.downsample.conv.weight",
            &[4, WIDTH, latent],
            (-0.5, 0.5),
            true,
        );
        tensors.add(
            "a.gen.wav.upsample.weight",
            &[4, 1, WIDTH],
            (-0.8, 0.8),
            true,
        );
        transformer(tensors, "a.gen.wav.tfm");
        seanet(tensors, "a.gen.wav.seanet", true);
    }

    /// The values of `name`.
    pub(crate) fn tensor<'a>(values: &'a Values, name: &str) -> &'a [f64] {
        &values.get(name).unwrap_or_else(|| panic!("no {name}")).1
    }

    /// The map `name` of each row, with its bias where it has one.
    pub(crate) fn apply(values: &Values, name: &str, x: &[Vec<f64>]) -> Rows {
        let (dims, w) = &values[&format!("{name}.weight")];
        let cols = dims[0];
        let rows = w.len() / cols;
        let bias = values.get(&format!("{name}.bias")).map(|(_, b)| b);
        x.iter()
            .map(|x| {
                (0..rows)
                    .map(|r| {
                        let sum: f64 = (0..cols).map(|c| w[r * cols + c] * x[c]).sum();
                        sum + bias.map_or(0.0, |b| b[r])
                    })
                    .collect()
            })
            .collect()
    }

    /// A layer norm of a row, with the gains and biases of `name` where it
    /// is given.
    pub(crate) fn norm(values: &Values, name: Option<&str>, x: &[f64], eps: f64) -> Vec<f64> {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let unit = x.iter().map(|v| (v - mean) / (var + eps).sqrt());
        match name {
            Some(name) => {
                let gain = tensor(values, &format!("{name}.weight"));
                let bias = tensor(values, &format!("{name}.bias"));
                unit.enumerate()
                    .map(|(i, v)| v * gain[i] + bias[i])
                    .collect()
            }
            None => unit.collect(),
        }
    }

    fn elu(x: &mut Rows) {
        for v in x.iter_mut().flatten() {
            if *v < 0.0 {
                *v = v.exp_m1();
            }
        }
    }

    /// The causal convolution `name` of `x`, from steps before the first
    /// that are zeros or, for `replicate`, the first step repeated, as the
    /// model's code pads them for a whole sound. The steps after the last
    /// that fill up its stride are zeros or the last step in the same way.
    fn conv(values: &Values, name: &str, x: &[Vec<f64>], stride: usize, replicate: bool) -> Rows {
        let (dims, w) = &values[&format!("{name}.weight")];
        let (k, ic, oc) = (dims[0], dims[1], dims[2]);
        let bias = values.get(&format!("{name}.bias")).map(|(_, b)| b);
        let (before, after) = match replicate {
            true => (x[0].clone(), x[x.len() - 1].clone()),
            false => (vec![0.0; ic], vec![0.0; ic]),
        };
        let count = x.len().div_ceil(stride);
        let padded: Rows = std::iter::repeat_n(before, k - stride)
            .chain(x.iter().cloned())
            .chain(std::iter::repeat_n(after, count * stride - x.len()))
            .collect();
        (0..count)
            .map(|t| {
                (0..oc)
                    .map(|o| {
                        let mut sum = bias.map_or(0.0, |b| b[o]);
                        for i in 0..ic {
                            for tap in 0..k {
                                sum += w[(o * ic + i) * k + tap] * padded[t * stride + tap][i];
                            }
                        }
                        sum
                    })
                    .collect()
            })
            .collect()
    }

    /// The transposed convolution `name` of `x`, whose outputs past a
    /// stride of steps for each input step are left out.
    fn convtr(values: &Values, name: &str, x: &[Vec<f64>]) -> Rows {
        let (dims, w) = &values[&format!("{name}.weight")];
        let (k, oc, ic) = (dims[0], dims[1], dims[2]);
        let stride = k / 2;
        let bias = values.get(&format!("{name}.bias")).map(|(_, b)| b);
        let mut y = vec![vec![0.0; oc]; x.len() * stride + k];
        for (t, x) in x.iter().enumerate() {
            for i in 0..ic {
                for o in 0..oc {
                    for tap in 0..k {
                        y[t * stride + tap][o] += x[i] * w[(i * oc + o) * k + tap];
                    }
                }
            }
        }
        y.truncate(x.len() * stride);
        for row in &mut y {
            for (o, v) in row.iter_mut().enumerate() {
                *v += bias.map_or(0.0, |b| b[o]);
            }
        }
        y
    }

    /// A SEANet's residual unit.
    fn residual(values: &Values, name: &str, x: &mut Rows) {
        let mut h = x.clone();
        elu(&mut h);
        let mut h = conv(values, &format!("{name}.res_conv1"), &h, 1, false);
        elu(&mut h);
        let h = conv(values, &format!("{name}.res_conv2"), &h, 1, false);
        for (x, h) in x.iter_mut().zip(h) {
            x.iter_mut().zip(h).for_each(|(x, h)| *x += h);
        }
    }

    /// The SEANet under `prefix` on a whole sound or all its rows.
    fn seanet_plain(values: &Values, prefix: &str, decoder: bool, x: &[Vec<f64>]) -> Rows {
        let mut x = conv(values, &format!("{prefix}.conv_in"), x, 1, false);
        for stage in 0..2 {
            let name = format!("{prefix}.blk.{stage}");
            let scale = format!("{name}.scale_conv");
            match decoder {
                true => {
                    elu(&mut x);
                    x = convtr(values, &scale, &x);
                    residual(values, &name, &mut x);
                }
                false => {
                    residual(values, &name, &mut x);
                    elu(&mut x);
                    let stride = values[&format!("{scale}.weight")].0[0] / 2;
                    x = conv(values, &scale, &x, stride, false);
                }
            }
        }
        elu(&mut x);
        conv(values, &format!("{prefix}.conv_out"), &x, 1, false)
    }

    /// GELU, either form.
    fn gelu_plain(x: f64, form: Gelu) -> f64 {
        match form {
            Gelu::Tanh => {
                let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
                0.5 * x * (1.0 + inner.tanh())
            }
            Gelu::Erf => {
                // The error function by Abramowitz and Stegun's 7.1.26,
                // good to 1.5e-7.
                let z = x / std::f64::consts::SQRT_2;
                let t = 1.0 / (1.0 + 0.327_591_1 * z.abs());
                let poly = t
                    * (0.254_829_592
                        + t * (-0.284_496_736
                            + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
                let erf = (1.0 - poly * (-z * z).exp()).copysign(z);
                0.5 * x * (1.0 + erf)
            }
        }
    }

    /// The transformer under `prefix` on all the rows of a sound, each
    /// seeing itself and the `context - 1` rows before it.
    pub(crate) fn transformer_plain(
        values: &Values,
        prefix: &str,
        x: &[Vec<f64>],
        context: usize,
        form: Gelu,
        rope: Rope,
    ) -> Rows {
        let n = x.len();
        let head_dim = WIDTH / HEADS;
        let mut x = x.to_vec();
        for block in 0..2 {
            let name = |part: &str| format!("{prefix}.blk.{block}.{part}");
            let h: Rows = x
                .iter()
                .map(|x| norm(values, Some(&name("ln1")), x, 1e-5))
                .collect();
            let turn = |rows: Rows| -> Rows {
                rows.into_iter()
                    .enumerate()
                    .map(|(at, mut row)| {
                        for head in row.chunks_mut(head_dim) {
                            for pair in 0..head_dim / 2 {
                                let angle =
                                    at as f64 * 10000f64.powf(-2.0 * pair as f64 / head_dim as f64);
                                let (i, j) = match rope {
                                    Rope::Neighbors => (2 * pair, 2 * pair + 1),
                                    Rope::Halves => (pair, pair + head_dim / 2),
                                };
                                let (a, b) = (head[i], head[j]);
                                head[i] = a * angle.cos() - b * angle.sin();
                                head[j] = a * angle.sin() + b * angle.cos();
                            }
                        }
                        row
                    })
                    .collect()
            };
            let q = turn(apply(values, &name("attn_q"), &h));
            let k = turn(apply(values, &name("attn_k"), &h));
            let v = apply(values, &name("attn_v"), &h);
            let mut mixed = vec![vec![0.0; WIDTH]; n];
            for head in 0..HEADS {
                let part = head * head_dim..(head + 1) * head_dim;
                for query in 0..n {
                    let first = (query + 1).saturating_sub(context);
                    let scores: Vec<f64> = (first..=query)
                        .map(|key| {
                            let dot: f64 = part.clone().map(|d| q[query][d] * k[key][d]).sum();
                            dot / (head_dim as f64).sqrt()
                        })
                        .collect();
                    let max = scores.iter().cloned().fold(f64::MIN, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                    let total: f64 = weights.iter().sum();
                    for (key, weight) in (first..=query).zip(&weights) {
                        for d in part.clone() {
                            mixed[query][d] += weight / total * v[key][d];
                        }
                    }
                }
            }
            let out = apply(values, &name("attn_out"), &mixed);
            let scale1 = tensor(values, &name("ls1.weight"));
            for (x, out) in x.iter_mut().zip(&out) {
                for c in 0..WIDTH {
                    x[c] += scale1[c] * out[c];
                }
            }
            let h: Rows = x
                .iter()
                .map(|x| norm(values, Some(&name("ln2")), x, 1e-5))
                .collect();
            let mut up = apply(values, &name("ffn_up"), &h);
            up.iter_mut()
                .flatten()
                .for_each(|v| *v = gelu_plain(*v, form));
            let down = apply(values, &name("ffn_down"), &up);
            let scale2 = tensor(values, &name("ls2.weight"));
            for (x, down) in x.iter_mut().zip(&down) {
                for c in 0..WIDTH {
                    x[c] += scale2[c] * down[c];
                }
            }
        }
        x
    }

    /// Mimi's decoder on all the rows of a sound at once, as the model's
    /// code decodes them.
    pub(crate) fn decode_plain(
        values: &Values,
        rows: &[Vec<f64>],
        context: usize,
        form: Gelu,
    ) -> Vec<f64> {
        let (dims, taps) = &values["a.gen.wav.upsample.weight"];
        let (k, channels) = (dims[0], dims[2]);
        let stride = k / 2;
        let mut up = vec![vec![0.0; channels]; rows.len() * stride + k];
        for (t, row) in rows.iter().enumerate() {
            for c in 0..channels {
                for tap in 0..k {
                    up[t * stride + tap][c] += row[c] * taps[c * k + tap];
                }
            }
        }
        up.truncate(rows.len() * stride);
        let rope = Rope::Neighbors;
        let x = transformer_plain(values, "a.gen.wav.tfm", &up, context, form, rope);
        let sound = seanet_plain(values, "a.gen.wav.seanet", true, &x);
        sound.into_iter().map(|step| step[0]).collect()
    }

    /// Mimi's encoder on a whole sound at once.
    pub(crate) fn encode_plain(
        values: &Values,
        samples: &[f32],
        context: usize,
        form: Gelu,
    ) -> Rows {
        encode_plain_with(values, samples, context, form, Rope::Neighbors)
    }

    /// [`encode_plain`] with the rope of its transformer.
    fn encode_plain_with(
        values: &Values,
        samples: &[f32],
        context: usize,
        form: Gelu,
        rope: Rope,
    ) -> Rows {
        let x: Rows = samples.iter().map(|&s| vec![f64::from(s)]).collect();
        let x = seanet_plain(values, "a.seanet", false, &x);
        let x = transformer_plain(values, "a", &x, context, form, rope);
        conv(values, "a.downsample.conv", &x, 2, true)
    }

    /// The largest difference of two lists, over the largest value.
    pub(crate) fn error(got: &[f32], expected: &[f64]) -> f64 {
        assert_eq!(got.len(), expected.len());
        let scale = expected.iter().fold(1e-9f64, |m, v| m.max(v.abs()));
        let worst = got
            .iter()
            .zip(expected)
            .fold(0.0f64, |m, (g, e)| m.max((f64::from(*g) - e).abs()));
        worst / scale
    }

    #[test]
    fn the_decoder_streams_what_the_model_decodes_at_once() {
        let mut tensors = Tensors::new(5);
        codec(&mut tensors, WIDTH);
        let projector = tensors.open();
        let mut decoder = Decoder::bind(&projector, HEADS, Gelu::Erf).unwrap();
        assert_eq!((decoder.width(), decoder.frame_samples()), (WIDTH, FRAME));
        let mut rng = Rng(9);
        let frames = 9;
        let rows = rng.floats(frames * WIDTH, -1.0, 1.0);
        let plain_rows: Rows = rows
            .chunks(WIDTH)
            .map(|r| r.iter().map(|&v| f64::from(v)).collect())
            .collect();
        // A window short enough that a call reaches past its own rows.
        for context in [5, CONTEXT] {
            decoder.transformer.context = context;
            let expected = decode_plain(&tensors.values, &plain_rows, context, Gelu::Erf);
            for per_call in [frames, 1, 2, 5] {
                let mut state = decoder.start();
                let mut got = Vec::new();
                for call in rows.chunks(per_call * WIDTH) {
                    got.extend(decoder.decode(&projector, &mut state, call));
                }
                let error = error(&got, &expected);
                assert!(error < 1e-4, "{context} rows, {per_call} a call: {error}");
            }
        }
    }

    #[test]
    fn the_encoder_streams_what_the_model_encodes_at_once() {
        let mut tensors = Tensors::new(6);
        codec(&mut tensors, 6);
        let projector = tensors.open();
        let mut encoder = Encoder::bind(&projector, HEADS, Gelu::Tanh).unwrap();
        assert_eq!((encoder.width(), encoder.frame_samples()), (6, FRAME));
        let mut rng = Rng(10);
        let frames = 11;
        let samples = rng.floats(frames * FRAME, -0.8, 0.8);
        for context in [4, CONTEXT] {
            encoder.transformer.context = context;
            let expected: Vec<f64> = encode_plain(&tensors.values, &samples, context, Gelu::Tanh)
                .into_iter()
                .flatten()
                .collect();
            for per_call in [frames, 1, 3] {
                let mut state = encoder.start();
                let mut got = Vec::new();
                for call in samples.chunks(per_call * FRAME) {
                    got.extend(encoder.encode(&projector, &mut state, call));
                }
                let error = error(&got, &expected);
                assert!(error < 1e-4, "{context} rows, {per_call} a call: {error}");
            }
        }
    }

    /// A recording ends where it does. The rows of its last frame are those of
    /// the model's code, which pads each convolution's input by itself.
    #[test]
    fn a_clip_is_encoded_to_its_end() {
        let mut tensors = Tensors::new(8);
        codec(&mut tensors, 6);
        let projector = tensors.open();
        let (form, rope) = (Gelu::Erf, Rope::Halves);
        let encoder = Encoder::bind_with(&projector, "a", HEADS, form, rope).unwrap();
        let mut rng = Rng(11);
        // More frames than go through at a time, too.
        for length in [
            1,
            FRAME - 1,
            FRAME,
            FRAME + 1,
            5 * FRAME + 7,
            8 * FRAME + 3,
            19 * FRAME - 2,
        ] {
            let samples = rng.floats(length, -0.8, 0.8);
            let expected = encode_plain_with(&tensors.values, &samples, CONTEXT, form, rope);
            let got = encoder.encode_clip(&projector, &samples);
            assert_eq!(got.len() / 6, length.div_ceil(FRAME));
            let expected: Vec<f64> = expected.into_iter().flatten().collect();
            let error = error(&got, &expected);
            assert!(error < 1e-4, "{length} samples: {error}");
        }
    }

    /// More rows than a stretch of queries, at once and in calls, against
    /// the whole sequence: the windows of stretches and of calls meet.
    #[test]
    fn long_runs_of_rows_attend_within_their_window() {
        let mut tensors = Tensors::new(7);
        codec(&mut tensors, WIDTH);
        let projector = tensors.open();
        let mut transformer = Transformer::bind(&projector, "a", HEADS, Gelu::Tanh).unwrap();
        let mut rng = Rng(11);
        let n = 3 * 128 + 17;
        let x = rng.floats(n * WIDTH, -1.0, 1.0);
        let plain: Rows = x
            .chunks(WIDTH)
            .map(|r| r.iter().map(|&v| f64::from(v)).collect())
            .collect();
        for context in [7, 150] {
            transformer.context = context;
            let expected: Vec<f64> = transformer_plain(
                &tensors.values,
                "a",
                &plain,
                context,
                Gelu::Tanh,
                Rope::Neighbors,
            )
            .into_iter()
            .flatten()
            .collect();
            for per_call in [n, 100] {
                let mut state = transformer.start();
                let mut got = Vec::new();
                for call in x.chunks(per_call * WIDTH) {
                    let mut rows = call.to_vec();
                    transformer.run(&projector, &mut state, &mut rows);
                    got.extend(rows);
                }
                let error = error(&got, &expected);
                assert!(error < 1e-4, "{context} rows, {per_call} a call: {error}");
                assert_eq!(state.position, n);
                assert_eq!(state.keys[0].len(), (context - 1) * WIDTH);
            }
        }
    }

    /// A tiny split quantizer: a first codebook and two more of 5 entries
    /// of 4, with projections in and out of rows of [`WIDTH`].
    pub(crate) fn quantizer(tensors: &mut Tensors) {
        tensors.add(
            "a.codec.vq.first.in_proj.weight",
            &[WIDTH, 4],
            (-0.7, 0.7),
            false,
        );
        tensors.add(
            "a.codec.vq.rest.in_proj.weight",
            &[WIDTH, 4],
            (-0.7, 0.7),
            false,
        );
        tensors.add(
            "a.codec.vq.first.codebook.weight",
            &[4, 5],
            (-1.0, 1.0),
            false,
        );
        tensors.add(
            "a.codec.vq.rest.codebook.weight",
            &[4, 5, 2],
            (-1.0, 1.0),
            true,
        );
        tensors.add(
            "a.gen.wav.quant.first.out_proj.weight",
            &[4, WIDTH],
            (-0.7, 0.7),
            false,
        );
        tensors.add(
            "a.gen.wav.quant.rest.out_proj.weight",
            &[4, WIDTH],
            (-0.7, 0.7),
            true,
        );
        tensors.add(
            "a.gen.wav.quant.first.codebook.weight",
            &[4, 5],
            (-1.0, 1.0),
            false,
        );
        tensors.add(
            "a.gen.wav.quant.rest.codebook.weight",
            &[4, 5, 2],
            (-1.0, 1.0),
            false,
        );
    }

    #[test]
    fn the_quantizer_finds_the_nearest_entries_and_decodes_codes() {
        let mut tensors = Tensors::new(8);
        codec(&mut tensors, WIDTH);
        quantizer(&mut tensors);
        let projector = tensors.open();
        let values = &tensors.values;
        let encoder = SplitRvq::bind(&projector, "a.codec.vq", WIDTH).unwrap();
        let decoder = SplitRvq::bind(&projector, "a.gen.wav.quant", WIDTH).unwrap();
        assert_eq!((encoder.count(), encoder.bins()), (3, 5));
        assert!(encoder.decode(&projector, &[0, 0, 0]).is_err());
        assert!(decoder.encode(&projector, &[0.0; WIDTH]).is_err());
        let entry = |name: &str, index: usize| -> Vec<f64> {
            tensor(values, name)[index * 4..][..4].to_vec()
        };
        let nearest = |name: &str, base: usize, x: &[f64]| -> usize {
            let distance = |bin: usize| -> f64 {
                entry(name, base + bin)
                    .iter()
                    .zip(x)
                    .map(|(e, x)| (e - x).powi(2))
                    .sum()
            };
            (0..5)
                .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
                .unwrap()
        };
        let mut rng = Rng(12);
        let rows = rng.floats(6 * WIDTH, -1.5, 1.5);
        let codes = encoder.encode(&projector, &rows).unwrap();
        for (row, codes) in rows.chunks(WIDTH).zip(codes.chunks(3)) {
            let row: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
            let first = &apply(
                values,
                "a.codec.vq.first.in_proj",
                std::slice::from_ref(&row),
            )[0];
            assert_eq!(
                codes[0] as usize,
                nearest("a.codec.vq.first.codebook.weight", 0, first)
            );
            let mut residual = apply(values, "a.codec.vq.rest.in_proj", &[row])[0].clone();
            for book in 0..2 {
                let name = "a.codec.vq.rest.codebook.weight";
                let code = nearest(name, book * 5, &residual);
                assert_eq!(codes[1 + book] as usize, code);
                residual
                    .iter_mut()
                    .zip(entry(name, book * 5 + code))
                    .for_each(|(r, e)| *r -= e);
            }
        }
        // Decoding sums each part's entries and maps them back.
        let codes = [1, 4, 0, 3, 2, 2];
        let got = decoder.decode(&projector, &codes).unwrap();
        let mut expected = Vec::new();
        for frame in codes.chunks(3) {
            let first = entry("a.gen.wav.quant.first.codebook.weight", frame[0] as usize);
            let rest: Vec<f64> = (0..4)
                .map(|d| {
                    (1..3)
                        .map(|b| {
                            entry(
                                "a.gen.wav.quant.rest.codebook.weight",
                                (b - 1) * 5 + frame[b] as usize,
                            )[d]
                        })
                        .sum()
                })
                .collect();
            let a = &apply(values, "a.gen.wav.quant.first.out_proj", &[first])[0];
            let b = &apply(values, "a.gen.wav.quant.rest.out_proj", &[rest])[0];
            expected.extend(a.iter().zip(b).map(|(a, b)| a + b));
        }
        assert!(error(&got, &expected) < 1e-5);
        assert!(
            decoder.decode(&projector, &[1, 5, 0]).is_err(),
            "a code past its book"
        );
    }

    #[test]
    fn the_elu_is_close_to_the_exact_one() {
        for step in -40_000..=10_000 {
            let x = step as f32 / 1000.0;
            let exact = match x < 0.0 {
                true => f64::from(x).exp_m1(),
                false => f64::from(x),
            };
            let got = f64::from(elu_of(x));
            // A few parts in ten million of the value, or of the float's
            // step near zero.
            let allowed = 4e-7 * exact.abs().max(1e-3);
            assert!((got - exact).abs() <= allowed, "{x}: {got} for {exact}");
        }
        assert_eq!(elu_of(-1e-30), -1e-30);
        assert_eq!(elu_of(-200.0), -1.0);
    }

    #[test]
    fn files_whose_parts_do_not_fit_are_refused() {
        // A stage that reads other channels than the one before it makes.
        let mut tensors = Tensors::new(9);
        codec(&mut tensors, WIDTH);
        tensors.add(
            "a.gen.wav.seanet.blk.1.res_conv1.weight",
            &[3, 3, 1],
            (-0.5, 0.5),
            false,
        );
        let projector = tensors.open();
        assert!(Decoder::bind(&projector, HEADS, Gelu::Erf).is_err());
        assert!(Encoder::bind(&projector, HEADS, Gelu::Erf).is_ok());
        assert!(
            Encoder::bind(&projector, 3, Gelu::Erf).is_err(),
            "heads that do not divide"
        );
        // A transposed kernel of an odd length.
        let mut tensors = Tensors::new(9);
        codec(&mut tensors, WIDTH);
        tensors.add(
            "a.gen.wav.upsample.weight",
            &[3, 1, WIDTH],
            (-0.5, 0.5),
            false,
        );
        assert!(Decoder::bind(&tensors.open(), HEADS, Gelu::Erf).is_err());
    }
}
