//! ZONOS3's speaker encoder, `zonos3_spkenc`: MECT-B2, which makes of a
//! clip of a voice the row of its speaker that ZONOS3's prompt starts with.
//!
//! ```text
//! x  = fbank(clip at 16 kHz, its first minute), less each band's mean
//! x  = bn(conv3x3(x))                               32 channels, 80 bands
//! x  = mect_block(x) x 14, in four stages          2,560 values a frame
//! f  = sum over the stages of w[s] * x[s]          their last blocks' x
//! p  = [mean, std] of f over time, as attention weighs the frames
//! s  = linear(bn(p))                               the speaker, 192 wide
//! row = proj(s)                                    1,024 wide
//! ```
//!
//! A MECT block runs residual blocks of grouped 3x3 convolutions over the
//! frames and bands, maps what they make (as many values a frame as its
//! input has) to 64 channels, adds a depthwise convolution of 113 frames
//! over them, and runs a transformer layer: attention of four heads, and a
//! soft mixture of four experts, each half added and normed after. The
//! result is mapped back to the frame's values, added to what the
//! convolutions made, repeated to as many frames as the input where the
//! convolutions halved them, and added to the input. The first block of
//! the last three stages halves the bands, and the others halve the frames.
//!
//! The stages' blocks and strides are MECT-B2's, fixed in its code and in
//! llama.cpp's (`tools/mtmd/models/zonos3-spkenc.cpp`), as here. This
//! follows the model's code (`antspeaker/models/backbones/mect.py` in
//! Zyphra/ZONOS3-Mini), where llama.cpp's graph departs from it: the
//! experts' GELU is the tanh form computed in floats, as the model's
//! `NewGELUActivation` and Zyphra's own ggml port compute it, where
//! llama.cpp's `ggml_gelu` rounds each value to 16 bits for a table.

use std::ops::Range;

use super::super::vit::{self, layer_norm_rows};
use super::super::{Projector, SharedOut, gelu_exact};
use crate::audio::fbank::{self, Fbank, Window};
use crate::audio::resample::resample;
use crate::error::{Error, Result};
use crate::model::{Linear, Norm};

/// The channels of the first map, the bands of the banks, and the width of
/// the transformer layers.
const CHANNELS: usize = 32;
const BANDS: usize = 80;
const HIDDEN: usize = 64;

/// The heads of attention, and the experts of the mixture.
const HEADS: usize = 4;
const EXPERTS: usize = 4;

/// The epsilon of every layer norm, and the least variance of the pooling.
const EPS: f32 = 1e-6;
const VARIANCE_FLOOR: f32 = 1e-7;

/// The scale the samples are read on: 16-bit integers.
const SCALE: f32 = 32768.0;

/// The most of a clip that is read: a minute, as the model's code reads.
const MOST_SECONDS: usize = 60;

/// MECT-B2's stages: the residual blocks of each MECT block, and its
/// strides over bands and over frames.
const STAGES: [&[(usize, usize, usize)]; 4] = [
    &[(3, 1, 1), (3, 1, 1)],
    &[(3, 2, 1), (3, 1, 2), (3, 1, 2), (3, 1, 2)],
    &[(3, 2, 1), (3, 1, 2), (3, 1, 2), (3, 1, 2), (3, 1, 2)],
    &[(3, 2, 1), (2, 1, 2), (2, 1, 2)],
];

/// The tensors of the encoder, under `a.spk.`.
const PREFIX: &str = "a.spk";

/// A feature map: the channels of each band of each frame, a band's frames
/// after another, the channels of a place side by side.
struct Map {
    data: Vec<f32>,
    bands: usize,
    frames: usize,
    channels: usize,
}

/// A batch norm, as a scale and a shift of each channel.
struct Affine {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

/// A grouped 3x3 convolution without bias, padded with a zero all round:
/// each output channel reads `slots` input channels, those of its group.
struct Conv3 {
    /// The weights of each tap, of each slot, of each output channel.
    weights: Vec<f32>,
    slots: usize,
    outputs: usize,
}

/// A residual block of two grouped convolutions, each followed by a 1x1
/// convolution, a batch norm and a ReLU, with a shortcut where the shape
/// changes.
struct Residual {
    conv1: Conv3,
    pw1: Linear,
    bn1: Affine,
    conv2: Conv3,
    pw2: Linear,
    bn2: Affine,
    shortcut: Option<(Linear, Affine)>,
    /// The strides over bands and frames, of the first convolution and the
    /// shortcut.
    stride: (usize, usize),
}

/// The depthwise convolution over frames that gives the block's rows their
/// places, and what follows it.
struct Places {
    /// The taps of each channel, a tap's weights for every channel after
    /// another, centered.
    taps: Vec<f32>,
    bias: Vec<f32>,
    bn: Affine,
    pointwise: Linear,
}

/// A MECT block.
struct Block {
    cnn: Vec<Residual>,
    reduce: Option<(Linear, Affine)>,
    project: Linear,
    project_norm: Norm,
    places: Places,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    norm1: Norm,
    gate: Linear,
    experts: Linear,
    out: Linear,
    norm2: Norm,
    expand: Linear,
    /// The stride over frames, which the block undoes at its end.
    frame_stride: usize,
}

/// MECT-B2, bound to the weights of its file, and the speaker projection
/// of ZONOS3's language model after it.
pub struct Mect {
    head: Conv3,
    head_bias: Vec<f32>,
    head_bn: Affine,
    stages: Vec<Vec<Block>>,
    /// The weight of each stage's values in their sum, a row of each.
    dense: Vec<f32>,
    pool1: Linear,
    pool2: Linear,
    bn: Affine,
    linear: Linear,
    projection: Linear,
    /// The values of a frame: the channels of every band.
    features: usize,
    fbank: Fbank,
}

impl Mect {
    /// Binds the speaker encoder of `projector`, a file whose encoder of
    /// sounds is `zonos3_spkenc`. Its stages must be MECT-B2's.
    pub fn bind(projector: &Projector) -> Result<Mect> {
        let file = projector.gguf();
        let name = |part: &str| format!("{PREFIX}.{part}");
        let wrong = |what: String| Error::format(format!("ZONOS3's speaker encoder {what}"));
        let features = CHANNELS * BANDS;
        let mut stages = Vec::with_capacity(STAGES.len());
        // The channels and bands of the maps as they go.
        let (mut channels, mut bands) = (CHANNELS, BANDS);
        for (stage, blocks) in STAGES.iter().enumerate() {
            let mut bound = Vec::with_capacity(blocks.len());
            for (index, &(depth, band_stride, frame_stride)) in blocks.iter().enumerate() {
                let prefix = format!("fe.b{}.{index}", stage + 1);
                let block = Block::bind(
                    projector,
                    &prefix,
                    (depth, band_stride, frame_stride),
                    (channels, bands),
                )?;
                bands /= band_stride;
                channels = features / bands;
                bound.push(block);
            }
            if file
                .tensor(&name(&format!(
                    "fe.b{}.{}.rproj.weight",
                    stage + 1,
                    blocks.len()
                )))
                .is_some()
            {
                return Err(wrong(format!("has more blocks in stage {}", stage + 1)));
            }
            stages.push(bound);
        }
        let embedding = file
            .tensor(&name("linear.weight"))
            .map_or(0, |tensor| tensor.rows());
        let width = file
            .tensor(&name("proj.weight"))
            .map_or(0, |tensor| tensor.rows());
        if embedding == 0 || width == 0 {
            return Err(wrong(
                "has no linear map to the speaker, or no projection".into(),
            ));
        }
        let bottleneck = file
            .tensor(&name("pool.l1.weight"))
            .map_or(0, |tensor| tensor.rows());
        Ok(Mect {
            head: Conv3::bind(projector, &name("fe.head.conv.weight"), 1, CHANNELS)?,
            head_bias: projector.vector(&name("fe.head.conv.bias"), CHANNELS)?,
            head_bn: Affine::bind(projector, &name("fe.head.bn"), CHANNELS)?,
            stages,
            dense: projector.vector(&name("fe.dense_w"), STAGES.len() * features)?,
            pool1: linear(projector, &name("pool.l1"), bottleneck, features, true)?,
            pool2: linear(projector, &name("pool.l2"), features, bottleneck, true)?,
            bn: Affine::bind(projector, &name("bn"), 2 * features)?,
            linear: linear(projector, &name("linear"), embedding, 2 * features, false)?,
            projection: linear(projector, &name("proj"), width, embedding, true)?,
            features,
            fbank: Fbank::new(BANDS, Window::Hamming),
        })
    }

    /// The width of the row it makes: the language model's.
    pub fn width(&self) -> usize {
        self.projection.rows
    }

    /// The row of the speaker of `samples`, one channel at `rate` samples a
    /// second: its first minute, at 16 kHz, through the encoder and the
    /// speaker projection. It takes a quarter of a second at least.
    pub fn speaker(&self, projector: &Projector, samples: &[f32], rate: u32) -> Result<Vec<f32>> {
        let samples = match rate == fbank::SAMPLE_RATE {
            true => samples.to_vec(),
            false => resample(samples, rate, fbank::SAMPLE_RATE),
        };
        let most = MOST_SECONDS * fbank::SAMPLE_RATE as usize;
        let samples = &samples[..samples.len().min(most)];
        let mut banks = self.fbank.compute(samples, SCALE);
        let frames = banks.len() / BANDS;
        if frames < 2 {
            return Err(Error::invalid(
                "the clip of the speaker is too short: it takes a quarter of a second at least",
            ));
        }
        fbank::subtract_mean(&mut banks, BANDS);
        // The banks as a map of one channel: a band's frames after another.
        let mut data = vec![0.0; banks.len()];
        for (frame, values) in banks.chunks_exact(BANDS).enumerate() {
            for (band, &value) in values.iter().enumerate() {
                data[band * frames + frame] = value;
            }
        }
        let input = Map {
            data,
            bands: BANDS,
            frames,
            channels: 1,
        };
        let mut map = self.head.apply(projector, &input, (1, 1));
        add_bias(&mut map.data, &self.head_bias);
        self.head_bn.apply(&mut map.data);
        let mut fused = vec![0.0; frames * self.features];
        for (stage, blocks) in self.stages.iter().enumerate() {
            let mut flat = flatten(&map);
            for block in blocks {
                (map, flat) = block.forward(projector, &map, flat);
            }
            let weights = &self.dense[stage * self.features..(stage + 1) * self.features];
            for (fused, flat) in fused
                .chunks_exact_mut(self.features)
                .zip(flat.chunks_exact(self.features))
            {
                for ((fused, value), weight) in fused.iter_mut().zip(flat).zip(weights) {
                    *fused += weight * value;
                }
            }
        }
        let mut pooled = pool(projector, (&self.pool1, &self.pool2), &fused, frames);
        self.bn.apply(&mut pooled);
        let mut speaker = vec![0.0; self.linear.rows];
        vit::multiply(
            projector,
            &pooled,
            pooled.len(),
            &mut [(&self.linear, &mut speaker)],
        );
        let mut row = vec![0.0; self.projection.rows];
        let targets = &mut [(&self.projection, &mut row[..])];
        vit::multiply(projector, &speaker, speaker.len(), targets);
        Ok(row)
    }
}

/// Attentive statistics pooling: each value's mean and deviation over the
/// frames of `x`, the frames weighed by a softmax over them of what the two
/// maps make of each frame (`tanh` between them).
fn pool(
    projector: &Projector,
    (first, second): (&Linear, &Linear),
    x: &[f32],
    frames: usize,
) -> Vec<f32> {
    let d = first.matrix.cols;
    let mut hidden = vec![0.0; frames * first.rows];
    vit::multiply(projector, x, d, &mut [(first, &mut hidden)]);
    hidden.iter_mut().for_each(|value| *value = value.tanh());
    let mut scores = vec![0.0; frames * d];
    vit::multiply(projector, &hidden, first.rows, &mut [(second, &mut scores)]);
    let mut pooled = vec![0.0; 2 * d];
    let (means, deviations) = pooled.split_at_mut(d);
    for c in 0..d {
        let most = (0..frames).fold(f32::NEG_INFINITY, |most, t| most.max(scores[t * d + c]));
        let (mut total, mut mean, mut square) = (0.0f64, 0.0f64, 0.0f64);
        for t in 0..frames {
            let weight = f64::from((scores[t * d + c] - most).exp());
            let value = f64::from(x[t * d + c]);
            total += weight;
            mean += weight * value;
            square += weight * value * value;
        }
        let (mean, square) = (mean / total, square / total);
        let variance = (square - mean * mean).max(f64::from(VARIANCE_FLOOR));
        means[c] = mean as f32;
        deviations[c] = variance.sqrt() as f32;
    }
    pooled
}

/// The map `{name}.weight` of `rows` outputs of `cols` inputs, whatever
/// shape the file stores it in (a 1x1 convolution's has four), with the
/// bias `{name}.bias` where `bias` says it has one.
fn linear(
    projector: &Projector,
    name: &str,
    rows: usize,
    cols: usize,
    bias: bool,
) -> Result<Linear> {
    let full = format!("{name}.weight");
    let mut map = vit::matrix_of(projector, &full, rows)?;
    if map.matrix.cols != cols {
        return Err(Error::format(format!(
            "{full} is no map of {cols} inputs to {rows} outputs"
        )));
    }
    if bias {
        map.bias = Some(projector.vector(&format!("{name}.bias"), rows)?);
    }
    Ok(map)
}

impl Affine {
    /// The batch norm `{name}.scale` and `{name}.shift` of `len` channels.
    fn bind(projector: &Projector, name: &str, len: usize) -> Result<Affine> {
        Ok(Affine {
            scale: projector.vector(&format!("{name}.scale"), len)?,
            shift: projector.vector(&format!("{name}.shift"), len)?,
        })
    }

    /// Applies it to rows of its channels.
    fn apply(&self, x: &mut [f32]) {
        for row in x.chunks_exact_mut(self.scale.len()) {
            for ((value, scale), shift) in row.iter_mut().zip(&self.scale).zip(&self.shift) {
                *value = *value * scale + shift;
            }
        }
    }
}

/// Adds `bias` to every row of its channels.
fn add_bias(x: &mut [f32], bias: &[f32]) {
    for row in x.chunks_exact_mut(bias.len()) {
        vit::add(row, bias);
    }
}

/// `max(0, x)` of every value.
fn relu(x: &mut [f32]) {
    x.iter_mut().for_each(|value| *value = value.max(0.0));
}

/// GELU in the form of its tanh, `0.5 x (1 + tanh(sqrt(2 / pi) (x +
/// 0.044715 x^3)))`, in floats, as the model's `NewGELUActivation` has it.
fn gelu_tanh(x: f32) -> f32 {
    let inner = 0.797_884_6 * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

impl Conv3 {
    /// Binds the grouped convolution whose kernels for each input slot of a
    /// group are `{name}0`, `{name}1` and so on, or `name` itself where it
    /// has a single one of `inputs` channels. Each holds a 3x3 kernel for
    /// each of `outputs` channels.
    fn bind(projector: &Projector, name: &str, inputs: usize, outputs: usize) -> Result<Conv3> {
        let file = projector.gguf();
        let mut kernels = Vec::new();
        if file.tensor(name).is_some() {
            kernels.push(projector.vector(name, inputs * 9 * outputs)?);
        } else {
            while let Some(tensor) = file.tensor(&format!("{name}{}", kernels.len())) {
                let at = format!("{name}{}", kernels.len());
                if tensor.n_elements() != 9 * outputs {
                    return Err(Error::format(format!("{at} is no 3x3 kernel of {outputs}")));
                }
                kernels.push(projector.vector(&at, 9 * outputs)?);
            }
        }
        let slots = kernels.len()
            * if file.tensor(name).is_some() {
                inputs
            } else {
                1
            };
        if kernels.is_empty() || (file.tensor(name).is_none() && inputs % slots != 0) {
            return Err(Error::format(format!("missing tensor: {name}")));
        }
        // The file keeps each output channel's 3x3 taps, a slot's after
        // another: made a tap's slots' outputs after another.
        let mut weights = vec![0.0; 9 * slots * outputs];
        match file.tensor(name).is_some() {
            true => {
                let stored = &kernels[0];
                for o in 0..outputs {
                    for j in 0..slots {
                        for tap in 0..9 {
                            weights[(tap * slots + j) * outputs + o] =
                                stored[(o * slots + j) * 9 + tap];
                        }
                    }
                }
            }
            false => {
                for (j, stored) in kernels.iter().enumerate() {
                    for o in 0..outputs {
                        for tap in 0..9 {
                            weights[(tap * slots + j) * outputs + o] = stored[o * 9 + tap];
                        }
                    }
                }
            }
        }
        Ok(Conv3 {
            weights,
            slots,
            outputs,
        })
    }

    /// The convolution of `map` with `stride` over bands and frames: output
    /// channel `o` of group `g` reads input channels `g * slots` to
    /// `g * slots + slots - 1` of the 3x3 places around its own.
    fn apply(&self, projector: &Projector, map: &Map, stride: (usize, usize)) -> Map {
        let (outputs, slots) = (self.outputs, self.slots);
        let groups = map.channels / slots;
        let per_group = outputs / groups.max(1);
        let bands = (map.bands - 1) / stride.0 + 1;
        let frames = (map.frames - 1) / stride.1 + 1;
        // The input channel each output channel reads in each slot.
        let reads: Vec<Vec<usize>> = (0..slots)
            .map(|j| (0..outputs).map(|o| o / per_group * slots + j).collect())
            .collect();
        let mut out = vec![0.0; bands * frames * outputs];
        let shared = SharedOut(out.as_mut_ptr());
        projector.pool().ranges(bands, 1, &|range: Range<usize>| {
            let mut gathered = vec![0.0f32; outputs];
            for band in range {
                for frame in 0..frames {
                    // SAFETY: each place is written by one thread, inside `out`.
                    let sums = unsafe { shared.slice((band * frames + frame) * outputs, outputs) };
                    for ky in 0..3 {
                        let Some(y) = (band * stride.0 + ky)
                            .checked_sub(1)
                            .filter(|&y| y < map.bands)
                        else {
                            continue;
                        };
                        for kx in 0..3 {
                            let Some(x) = (frame * stride.1 + kx)
                                .checked_sub(1)
                                .filter(|&x| x < map.frames)
                            else {
                                continue;
                            };
                            let at = (y * map.frames + x) * map.channels;
                            let place = &map.data[at..at + map.channels];
                            for (j, reads) in reads.iter().enumerate() {
                                for (value, &channel) in gathered.iter_mut().zip(reads) {
                                    *value = place[channel];
                                }
                                let tap = ky * 3 + kx;
                                let weights =
                                    &self.weights[(tap * slots + j) * outputs..][..outputs];
                                for ((sum, value), weight) in
                                    sums.iter_mut().zip(&gathered).zip(weights)
                                {
                                    *sum += weight * value;
                                }
                            }
                        }
                    }
                }
            }
        });
        Map {
            data: out,
            bands,
            frames,
            channels: outputs,
        }
    }
}

impl Residual {
    /// The residual block `{prefix}` from `inputs` channels to `outputs`,
    /// with `stride` over bands and frames.
    fn bind(
        projector: &Projector,
        prefix: &str,
        (inputs, outputs): (usize, usize),
        stride: (usize, usize),
    ) -> Result<Residual> {
        let name = |part: &str| format!("{prefix}.{part}");
        let shortcut = match projector.gguf().tensor(&name("sc.weight")) {
            Some(_) => Some((
                linear(projector, &name("sc"), outputs, inputs, false)?,
                Affine::bind(projector, &name("sc.bn"), outputs)?,
            )),
            None => None,
        };
        if shortcut.is_none() && (inputs != outputs || stride != (1, 1)) {
            return Err(Error::format(format!("{prefix} has no shortcut")));
        }
        Ok(Residual {
            conv1: Conv3::bind(projector, &name("conv1.w"), inputs, outputs)?,
            pw1: linear(projector, &name("pw1"), outputs, outputs, true)?,
            bn1: Affine::bind(projector, &name("bn1"), outputs)?,
            conv2: Conv3::bind(projector, &name("conv2.w"), outputs, outputs)?,
            pw2: linear(projector, &name("pw2"), outputs, outputs, true)?,
            bn2: Affine::bind(projector, &name("bn2"), outputs)?,
            shortcut,
            stride,
        })
    }

    /// Runs the block over `map`.
    fn forward(&self, projector: &Projector, map: &Map) -> Map {
        let half = |conv: &Conv3, pw: &Linear, bn: &Affine, input: &Map, stride| {
            let mut x = conv.apply(projector, input, stride);
            let mut y = vec![0.0; x.data.len()];
            vit::multiply(projector, &x.data, x.channels, &mut [(pw, &mut y)]);
            bn.apply(&mut y);
            relu(&mut y);
            x.data = y;
            x
        };
        let x = half(&self.conv1, &self.pw1, &self.bn1, map, self.stride);
        let mut x = half(&self.conv2, &self.pw2, &self.bn2, &x, (1, 1));
        match &self.shortcut {
            Some((conv, bn)) => {
                // A 1x1 convolution at the strided places.
                let (bands, frames) = (x.bands, x.frames);
                let mut picked = Vec::with_capacity(bands * frames * map.channels);
                for band in 0..bands {
                    for frame in 0..frames {
                        let at = ((band * self.stride.0) * map.frames + frame * self.stride.1)
                            * map.channels;
                        picked.extend_from_slice(&map.data[at..at + map.channels]);
                    }
                }
                let mut short = vec![0.0; x.data.len()];
                vit::multiply(projector, &picked, map.channels, &mut [(conv, &mut short)]);
                bn.apply(&mut short);
                vit::add(&mut x.data, &short);
            }
            None => vit::add(&mut x.data, &map.data),
        }
        x
    }
}

impl Block {
    /// Binds the MECT block `{prefix}` whose input has `channels` channels
    /// of `bands` bands, with `depth` residual blocks and the strides.
    fn bind(
        projector: &Projector,
        prefix: &str,
        (depth, band_stride, frame_stride): (usize, usize, usize),
        (channels, bands): (usize, usize),
    ) -> Result<Block> {
        let file = projector.gguf();
        let name = |part: &str| format!("{PREFIX}.{prefix}.{part}");
        // The residual blocks widen the channels, the outputs of their 1x1
        // convolutions, which the last dimension counts. A reduction may
        // narrow them to the bands' share of the frame's values after.
        let outputs = |part: &str| {
            let tensor = file.tensor(&name(part));
            tensor.and_then(|tensor| tensor.dims.last().copied())
        };
        let wide = outputs("cnn.0.pw1.weight").unwrap_or(0);
        if wide == 0 {
            return Err(Error::format(format!(
                "missing tensor: {}",
                name("cnn.0.pw1.weight")
            )));
        }
        let mut cnn = Vec::with_capacity(depth);
        for index in 0..depth {
            let inputs = if index == 0 { channels } else { wide };
            let stride = if index == 0 {
                (band_stride, frame_stride)
            } else {
                (1, 1)
            };
            cnn.push(Residual::bind(
                projector,
                &name(&format!("cnn.{index}")),
                (inputs, wide),
                stride,
            )?);
        }
        if file
            .tensor(&name(&format!("cnn.{depth}.pw1.weight")))
            .is_some()
        {
            return Err(Error::format(format!("{prefix} has more residual blocks")));
        }
        let features = channels * bands;
        let narrowed = features / (bands / band_stride);
        let reduce = match file.tensor(&name("reduce.weight")) {
            Some(_) => Some((
                linear(projector, &name("reduce"), narrowed, wide, true)?,
                Affine::bind(projector, &name("reduce.bn"), narrowed)?,
            )),
            None if wide == narrowed => None,
            None => return Err(Error::format(format!("{prefix} has no reduction"))),
        };
        let taps = file
            .tensor(&name("pos.dw.weight"))
            .map_or(0, |tensor| tensor.n_elements() / HIDDEN);
        if taps % 2 == 0 {
            return Err(Error::format(format!(
                "{prefix} has no odd convolution of places"
            )));
        }
        let stored = projector.vector(&name("pos.dw.weight"), taps * HIDDEN)?;
        let mut tap_first = vec![0.0; stored.len()];
        for channel in 0..HIDDEN {
            for tap in 0..taps {
                tap_first[tap * HIDDEN + channel] = stored[channel * taps + tap];
            }
        }
        let hidden = |part: &str, bias| linear(projector, &name(part), HIDDEN, HIDDEN, bias);
        Ok(Block {
            cnn,
            reduce,
            project: linear(projector, &name("rproj"), HIDDEN, features, true)?,
            project_norm: projector.norm(&name("rproj.ln"), HIDDEN)?,
            places: Places {
                taps: tap_first,
                bias: projector.vector(&name("pos.dw.bias"), HIDDEN)?,
                bn: Affine::bind(projector, &name("pos.bn"), HIDDEN)?,
                pointwise: hidden("pos.pw", true)?,
            },
            q: hidden("attn.q", true)?,
            k: hidden("attn.k", true)?,
            v: hidden("attn.v", true)?,
            o: hidden("attn.o", true)?,
            norm1: projector.norm(&name("ln1"), HIDDEN)?,
            gate: linear(projector, &name("moe.gate"), EXPERTS, HIDDEN, false)?,
            experts: linear(
                projector,
                &name("moe.experts"),
                EXPERTS * HIDDEN,
                HIDDEN,
                false,
            )?,
            out: hidden("ffn_out", true)?,
            norm2: projector.norm(&name("ln2"), HIDDEN)?,
            expand: linear(projector, &name("eproj"), features, HIDDEN, true)?,
            frame_stride,
        })
    }

    /// Runs the block over `map`, whose values `flat` holds a frame at a
    /// time (band-major: band `f`, channel `c` at `f * channels + c`).
    /// Returns the next map and its values the same way.
    fn forward(&self, projector: &Projector, map: &Map, flat: Vec<f32>) -> (Map, Vec<f32>) {
        let mut x = self.cnn[0].forward(projector, map);
        for residual in &self.cnn[1..] {
            x = residual.forward(projector, &x);
        }
        if let Some((conv, bn)) = &self.reduce {
            let mut y = vec![0.0; x.bands * x.frames * conv.rows];
            vit::multiply(projector, &x.data, x.channels, &mut [(conv, &mut y)]);
            bn.apply(&mut y);
            x = Map {
                data: y,
                bands: x.bands,
                frames: x.frames,
                channels: conv.rows,
            };
        }
        let (bands, channels, short) = (x.bands, x.channels, x.frames);
        let features = bands * channels;
        let x2 = flatten(&x);
        let mut h = vec![0.0; short * HIDDEN];
        vit::multiply(projector, &x2, features, &mut [(&self.project, &mut h)]);
        let mut normed = vec![0.0; h.len()];
        layer_norm_rows(projector, &h, &self.project_norm, EPS, &mut normed);
        let mut h = normed;
        let places = self.places(projector, &h);
        vit::add(&mut h, &places);
        let attended = self.attend(projector, &h);
        vit::add(&mut h, &attended);
        let mut normed = vec![0.0; h.len()];
        layer_norm_rows(projector, &h, &self.norm1, EPS, &mut normed);
        let mut h = normed;
        let mixed = self.mixture(projector, &h);
        vit::add(&mut h, &mixed);
        let mut normed = vec![0.0; h.len()];
        layer_norm_rows(projector, &h, &self.norm2, EPS, &mut normed);
        let mut e = vec![0.0; short * features];
        vit::multiply(projector, &normed, HIDDEN, &mut [(&self.expand, &mut e)]);
        vit::add(&mut e, &x2);
        // The frames the convolutions halved, each repeated, cut to the
        // input's, and added to it.
        let frames = map.frames;
        let mut next = flat;
        for (t, row) in next.chunks_exact_mut(features).enumerate() {
            let at = (t / self.frame_stride) * features;
            vit::add(row, &e[at..at + features]);
        }
        let map = unflatten(&next, bands, channels, frames);
        (map, next)
    }

    /// What the depthwise convolution over frames, its batch norm, its GELU
    /// and its 1x1 map make of the rows `h`, padded with zeros.
    fn places(&self, projector: &Projector, h: &[f32]) -> Vec<f32> {
        let frames = h.len() / HIDDEN;
        let taps = self.places.taps.len() / HIDDEN;
        let around = taps / 2;
        let mut conv = vec![0.0; h.len()];
        let shared = SharedOut(conv.as_mut_ptr());
        projector.pool().ranges(frames, 32, &|range: Range<usize>| {
            for t in range {
                // SAFETY: each row is written by one thread, inside `conv`.
                let out = unsafe { shared.slice(t * HIDDEN, HIDDEN) };
                out.copy_from_slice(&self.places.bias);
                for tap in 0..taps {
                    let Some(at) = (t + tap).checked_sub(around).filter(|&at| at < frames) else {
                        continue;
                    };
                    let weights = &self.places.taps[tap * HIDDEN..(tap + 1) * HIDDEN];
                    let row = &h[at * HIDDEN..(at + 1) * HIDDEN];
                    for ((out, w), x) in out.iter_mut().zip(weights).zip(row) {
                        *out += w * x;
                    }
                }
            }
        });
        self.places.bn.apply(&mut conv);
        conv.iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let mut out = vec![0.0; h.len()];
        let targets = &mut [(&self.places.pointwise, &mut out[..])];
        vit::multiply(projector, &conv, HIDDEN, targets);
        out
    }

    /// Attention of every row of `h` to every row, four heads, and the map
    /// out.
    fn attend(&self, projector: &Projector, h: &[f32]) -> Vec<f32> {
        let frames = h.len() / HIDDEN;
        let (mut q, mut k, mut v) = (vec![0.0; h.len()], vec![0.0; h.len()], vec![0.0; h.len()]);
        vit::multiply(
            projector,
            h,
            HIDDEN,
            &mut [(&self.q, &mut q), (&self.k, &mut k), (&self.v, &mut v)],
        );
        let mut attended = vec![0.0; h.len()];
        let scale = 1.0 / ((HIDDEN / HEADS) as f32).sqrt();
        let all = 0..frames;
        let windows = std::slice::from_ref(&all);
        vit::attend(projector, &q, &k, &v, HEADS, windows, scale, &mut attended);
        let mut out = vec![0.0; h.len()];
        vit::multiply(projector, &attended, HIDDEN, &mut [(&self.o, &mut out)]);
        out
    }

    /// The soft mixture of experts: every expert's GELU of its map, weighed
    /// by a softmax of the gate, summed, then a GELU and the map out.
    fn mixture(&self, projector: &Projector, h: &[f32]) -> Vec<f32> {
        let frames = h.len() / HIDDEN;
        let mut gates = vec![0.0; frames * EXPERTS];
        let mut experts = vec![0.0; frames * EXPERTS * HIDDEN];
        vit::multiply(
            projector,
            h,
            HIDDEN,
            &mut [(&self.gate, &mut gates), (&self.experts, &mut experts)],
        );
        let mut mixed = vec![0.0; h.len()];
        for ((mixed, gates), experts) in mixed
            .chunks_exact_mut(HIDDEN)
            .zip(gates.chunks_exact(EXPERTS))
            .zip(experts.chunks_exact(EXPERTS * HIDDEN))
        {
            let most = gates.iter().fold(f32::NEG_INFINITY, |most, &g| most.max(g));
            let weights: Vec<f32> = gates.iter().map(|g| (g - most).exp()).collect();
            let total: f32 = weights.iter().sum();
            for (expert, weight) in experts.chunks_exact(HIDDEN).zip(&weights) {
                for (mixed, &value) in mixed.iter_mut().zip(expert) {
                    *mixed += gelu_tanh(value) * weight / total;
                }
            }
            mixed
                .iter_mut()
                .for_each(|value| *value = gelu_tanh(*value));
        }
        let mut out = vec![0.0; h.len()];
        vit::multiply(projector, &mixed, HIDDEN, &mut [(&self.out, &mut out)]);
        out
    }
}

/// The values of each frame of `map`, band-major: band `f`, channel `c` at
/// `f * channels + c`, as the model's blocks flatten their maps.
fn flatten(map: &Map) -> Vec<f32> {
    let (bands, frames, channels) = (map.bands, map.frames, map.channels);
    let mut out = vec![0.0; map.data.len()];
    for band in 0..bands {
        for frame in 0..frames {
            let from = (band * frames + frame) * channels;
            let to = (frame * bands + band) * channels;
            out[to..to + channels].copy_from_slice(&map.data[from..from + channels]);
        }
    }
    out
}

/// The map of `bands` bands of `channels` channels whose values `flat`
/// holds a frame at a time, as [`flatten`] makes them.
fn unflatten(flat: &[f32], bands: usize, channels: usize, frames: usize) -> Map {
    let mut data = vec![0.0; flat.len()];
    for frame in 0..frames {
        for band in 0..bands {
            let from = (frame * bands + band) * channels;
            let to = (band * frames + frame) * channels;
            data[to..to + channels].copy_from_slice(&flat[from..from + channels]);
        }
    }
    Map {
        data,
        bands,
        frames,
        channels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf::testing::Builder;
    use crate::testing::Rng;

    /// A file with the tensors `tensors` adds, opened on two threads.
    fn projector(tensors: impl FnOnce(&mut Builder)) -> Projector {
        let mut builder = Builder::new();
        builder.string("general.architecture", "clip");
        builder.bool("clip.has_gen_audio_encoder", true);
        builder.string("clip.gen.audio.projector_type", "zonos3_gen");
        tensors(&mut builder);
        Projector::from_gguf(Gguf::from_bytes(builder.build()).unwrap(), 2).unwrap()
    }

    #[test]
    fn grouped_convolutions_follow_the_definition() {
        let mut rng = Rng(61);
        // Six input channels in three groups of two, nine outputs.
        let (inputs, slots, outputs) = (6, 2, 9);
        let kernels: Vec<Vec<f32>> = (0..slots)
            .map(|_| rng.floats(9 * outputs, -1.0, 1.0))
            .collect();
        let projector = projector(|builder| {
            for (j, kernel) in kernels.iter().enumerate() {
                builder.tensor_f32(&format!("conv.w{j}"), &[3, 3, 1, outputs as u64], kernel);
            }
        });
        let conv = Conv3::bind(&projector, "conv.w", inputs, outputs).unwrap();
        let (bands, frames) = (5, 7);
        let map = Map {
            data: rng.floats(bands * frames * inputs, -1.0, 1.0),
            bands,
            frames,
            channels: inputs,
        };
        let at = |c: usize, y: isize, x: isize| -> f64 {
            if y < 0 || x < 0 || y >= bands as isize || x >= frames as isize {
                return 0.0;
            }
            f64::from(map.data[(y as usize * frames + x as usize) * inputs + c])
        };
        for stride in [(1, 1), (2, 1), (1, 2), (2, 2)] {
            let got = conv.apply(&projector, &map, stride);
            assert_eq!(
                (got.bands, got.frames),
                ((bands - 1) / stride.0 + 1, (frames - 1) / stride.1 + 1)
            );
            for y in 0..got.bands {
                for x in 0..got.frames {
                    for o in 0..outputs {
                        let group = o / 3;
                        let mut want = 0.0;
                        for (j, kernel) in kernels.iter().enumerate() {
                            for ky in 0..3 {
                                for kx in 0..3 {
                                    let w = f64::from(kernel[o * 9 + ky * 3 + kx]);
                                    let (iy, ix) = (
                                        (y * stride.0 + ky) as isize - 1,
                                        (x * stride.1 + kx) as isize - 1,
                                    );
                                    want += w * at(group * slots + j, iy, ix);
                                }
                            }
                        }
                        let got = got.data[(y * got.frames + x) * outputs + o];
                        assert!(
                            (f64::from(got) - want).abs() < 1e-5,
                            "{stride:?} {y} {x} {o}: {got} for {want}"
                        );
                    }
                }
            }
        }
        // A single kernel of all the inputs, as the first map's.
        let single = rng.floats(9 * 4, -1.0, 1.0);
        let projector = projector_with_head(&single);
        let head = Conv3::bind(&projector, "head", 1, 4).unwrap();
        let input = Map {
            data: vec![1.0; 9],
            bands: 3,
            frames: 3,
            channels: 1,
        };
        let out = head.apply(&projector, &input, (1, 1));
        // The middle place sees all nine taps.
        for o in 0..4 {
            let want: f32 = single[o * 9..(o + 1) * 9].iter().sum();
            assert!((out.data[4 * 4 + o] - want).abs() < 1e-5);
        }
    }

    /// A file whose `head` is one kernel of one input channel for four
    /// outputs.
    fn projector_with_head(kernel: &[f32]) -> Projector {
        projector(|builder| {
            builder.tensor_f32("head", &[3, 3, 1, 4], kernel);
        })
    }

    #[test]
    fn maps_flatten_band_major_and_back() {
        let (bands, frames, channels) = (3, 4, 2);
        let map = Map {
            data: (0..bands * frames * channels).map(|i| i as f32).collect(),
            bands,
            frames,
            channels,
        };
        let flat = flatten(&map);
        for f in 0..bands {
            for t in 0..frames {
                for c in 0..channels {
                    let want = map.data[(f * frames + t) * channels + c];
                    assert_eq!(flat[t * bands * channels + f * channels + c], want);
                }
            }
        }
        let back = unflatten(&flat, bands, channels, frames);
        assert_eq!(back.data, map.data);
    }

    #[test]
    fn pooling_weighs_the_frames_by_attention() {
        let mut rng = Rng(62);
        let (d, bottleneck, frames) = (6, 4, 9);
        let first = rng.floats(d * bottleneck, -1.0, 1.0);
        let second = rng.floats(bottleneck * d, -1.0, 1.0);
        let projector = projector(|builder| {
            builder.tensor_f32("one.weight", &[d as u64, bottleneck as u64], &first);
            builder.tensor_f32("one.bias", &[bottleneck as u64], &[0.1; 4]);
            builder.tensor_f32("two.weight", &[bottleneck as u64, d as u64], &second);
            builder.tensor_f32("two.bias", &[d as u64], &[-0.2; 6]);
        });
        let one = linear(&projector, "one", bottleneck, d, true).unwrap();
        let two = linear(&projector, "two", d, bottleneck, true).unwrap();
        let mut x = rng.floats(frames * d, -2.0, 2.0);
        // A value that does not change has no deviation but the floor's.
        for t in 0..frames {
            x[t * d + 5] = 0.75;
        }
        let got = pool(&projector, (&one, &two), &x, frames);
        for c in 0..d {
            let scores: Vec<f64> = (0..frames)
                .map(|t| {
                    let row = &x[t * d..(t + 1) * d];
                    let hidden: Vec<f64> = (0..bottleneck)
                        .map(|h| {
                            let dot: f64 =
                                (0..d).map(|i| f64::from(first[h * d + i] * row[i])).sum();
                            (dot + 0.1).tanh()
                        })
                        .collect();
                    (0..bottleneck)
                        .map(|h| f64::from(second[c * bottleneck + h]) * hidden[h])
                        .sum::<f64>()
                        - 0.2
                })
                .collect();
            let most = scores.iter().cloned().fold(f64::MIN, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - most).exp()).collect();
            let total: f64 = weights.iter().sum();
            let mean: f64 = (0..frames)
                .map(|t| weights[t] / total * f64::from(x[t * d + c]))
                .sum();
            let square: f64 = (0..frames)
                .map(|t| weights[t] / total * f64::from(x[t * d + c]).powi(2))
                .sum();
            let deviation = (square - mean * mean).max(1e-7).sqrt();
            assert!((f64::from(got[c]) - mean).abs() < 1e-4, "{c}");
            assert!((f64::from(got[d + c]) - deviation).abs() < 1e-3, "{c}");
        }
        assert!((got[d + 5] - 1e-7f32.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn gelu_is_the_tanh_form() {
        for x in [-3.0f32, -0.5, 0.0, 0.3, 1.0, 4.0] {
            let x64 = f64::from(x);
            let inner = (2.0 / std::f64::consts::PI).sqrt() * (x64 + 0.044715 * x64.powi(3));
            let want = 0.5 * x64 * (1.0 + inner.tanh());
            assert!((f64::from(gelu_tanh(x)) - want).abs() < 1e-6, "{x}");
        }
    }
}
