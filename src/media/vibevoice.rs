//! VibeVoice-ASR's encoder of sounds (`vibevoice_asr`), as Microsoft's code
//! runs it in transformers and llama.cpp's `mtmd` ports it.
//!
//! No spectrogram: the waveform at 24 kHz, its loudness set to -25 dBFS and
//! its peaks kept within one as the model's feature extractor sets them,
//! padded with silence to whole rows. Two encoders read it, an acoustic one
//! and a semantic one, built alike. Each is a pyramid of stages, and a stage
//! is a causal convolution that shrinks time by its stride and then ConvNeXt
//! blocks. A block normalizes each step (RMS), runs a causal depthwise
//! convolution over time, scales it and adds it to its input. Then it
//! normalizes again and runs an exact GELU network, scaled and added. A last
//! causal convolution makes the latents. Each encoder's latents go through
//! their own connector (a map, an RMS norm and a map) and the two are added.
//! VibeVoice-ASR's strides make a row of 3,200 samples, 7.5 rows a second.
//!
//! Every step is causal, so the sound is encoded a block at a time, each
//! convolution keeping the end of the block before as its left context. That
//! gives what one pass over the whole sound gives, without its memory: the
//! first stage alone would hold 128 floats a sample. The model's code adds
//! random noise to the acoustic latents by default. Here they are used as
//! they are, as llama.cpp uses them, so the rows are the same on every run.
//! llama.cpp also keeps the loudness of a very quiet sound from rising more
//! than 25 dB. The model's code does not, and neither does this.

use std::sync::Arc;

use super::vit;
use super::whisper::gelu_exact;
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::model::{Layout, Linear, Media};

/// The rate it hears at.
pub(crate) const SAMPLE_RATE: u32 = 24_000;

/// Rows encoded at once. Ten rows are 32,000 samples, 1.3 seconds.
const BLOCK_ROWS: usize = 10;

/// The loudness the sound is set to, in dB below full scale.
const LOUDNESS_DB: f64 = -25.0;

/// The epsilon of the connectors' RMS norms.
const CONNECTOR_EPS: f32 = 1e-6;

/// A causal convolution over time: each output reads `kernel` steps of every
/// input channel, the step it ends on and those before it, a channel's taps
/// after another's.
struct CausalConv {
    map: Linear,
    kernel: usize,
    stride: usize,
    inputs: usize,
}

impl CausalConv {
    /// The convolution `{name}.weight` and its bias.
    fn bind(projector: &Projector, name: &str, stride: usize) -> Result<CausalConv> {
        let weight = format!("{name}.weight");
        let tensor = projector
            .gguf()
            .tensor(&weight)
            .ok_or_else(|| Error::format(format!("missing tensor: {weight}")))?;
        let (kernel, inputs, outputs) = match tensor.dims[..] {
            [kernel, inputs, outputs] => (kernel, inputs, outputs),
            _ => return Err(Error::format(format!("{weight} is not a convolution"))),
        };
        if kernel < stride || stride == 0 {
            return Err(Error::format(format!(
                "{weight} is shorter than its stride"
            )));
        }
        let mut map = vit::matrix_of(projector, &weight, outputs)?;
        map.bias = Some(projector.vector(&format!("{name}.bias"), outputs)?);
        Ok(CausalConv {
            map,
            kernel,
            stride,
            inputs,
        })
    }

    /// The steps of the left context it keeps.
    fn context(&self) -> usize {
        self.kernel - self.stride
    }

    /// The convolution of `x`, steps of `inputs` channels, a whole number of
    /// strides of them, after the steps in `context`. The context becomes
    /// the end of `x`.
    fn run(&self, projector: &Projector, context: &mut [f32], x: &[f32]) -> Vec<f32> {
        let (k, s, c) = (self.kernel, self.stride, self.inputs);
        let steps = x.len() / c;
        let mut padded = Vec::with_capacity(context.len() + x.len());
        padded.extend_from_slice(context);
        padded.extend_from_slice(x);
        let count = steps / s;
        let cols = c * k;
        let mut patches = vec![0.0f32; count * cols];
        for (t, patch) in patches.chunks_mut(cols).enumerate() {
            for tap in 0..k {
                let step = &padded[(t * s + tap) * c..][..c];
                for (channel, &value) in step.iter().enumerate() {
                    patch[channel * k + tap] = value;
                }
            }
        }
        context.copy_from_slice(&padded[steps * c..]);
        drop(padded);
        let mut out = vec![0.0f32; count * self.map.rows];
        vit::multiply(projector, &patches, cols, &mut [(&self.map, &mut out)]);
        out
    }
}

/// A ConvNeXt block.
struct Block {
    norm: Vec<f32>,
    /// The depthwise convolution's taps, a channel's after another, and its
    /// bias.
    taps: Vec<f32>,
    bias: Vec<f32>,
    scale: Vec<f32>,
    ffn_norm: Vec<f32>,
    up: Linear,
    down: Linear,
    ffn_scale: Vec<f32>,
}

/// A stage: its convolution, then its blocks.
struct Stage {
    conv: CausalConv,
    blocks: Vec<Block>,
}

/// One of the two encoders, and the connector after it.
struct Tower {
    stages: Vec<Stage>,
    head: CausalConv,
    first: Linear,
    norm: Vec<f32>,
    second: Linear,
}

/// What a tower keeps between blocks of the sound: the left context of
/// each convolution, its input's last steps, and of each block's depthwise
/// convolution, its normalized input's.
struct Contexts {
    convs: Vec<Vec<f32>>,
    blocks: Vec<Vec<f32>>,
}

/// VibeVoice-ASR's encoder of sounds.
pub(crate) struct VibeVoice {
    towers: [Tower; 2],
    /// The taps of every depthwise convolution.
    kernel: usize,
    eps: f32,
}

impl VibeVoice {
    pub fn bind(projector: &Projector) -> Result<VibeVoice> {
        let settings = projector
            .settings(Kind::Sound)
            .ok_or_else(|| Error::invalid("the file has no encoder of sounds"))?;
        let file = projector.gguf();
        let list = |key: &str| -> Result<Vec<usize>> {
            let array = file
                .get_array(key)
                .ok_or_else(|| Error::format(format!("missing setting: {key}")))?;
            (0..array.len())
                .map(|i| {
                    array
                        .number(i)
                        .filter(|&v| (0.0..=64.0).contains(&v))
                        .map(|v| v as usize)
                        .ok_or_else(|| Error::format(format!("a bad value in {key}")))
                })
                .collect()
        };
        let strides = list("clip.audio.patch_sizes")?;
        let depths = list("clip.audio.depths")?;
        if strides.is_empty() || strides.len() != depths.len() || strides.contains(&0) {
            return Err(Error::format("the stages of the encoder do not agree"));
        }
        if depths.iter().sum::<usize>() != settings.layers {
            return Err(Error::format("the blocks of the stages are not the file's"));
        }
        let kernel = file
            .get_usize("clip.audio.conv_kernel_size")
            .filter(|&k| (1..=64).contains(&k))
            .ok_or_else(|| Error::format("missing setting: clip.audio.conv_kernel_size"))?;
        let output = settings.output;
        let tower = |e: usize| -> Result<Tower> {
            let mut stages = Vec::with_capacity(strides.len());
            let mut index = 0;
            for (i, (&stride, &depth)) in strides.iter().zip(&depths).enumerate() {
                let conv = CausalConv::bind(projector, &format!("a.cnx.{e}.conv.{i}"), stride)?;
                let width = conv.map.rows;
                let mut blocks = Vec::with_capacity(depth);
                for _ in 0..depth {
                    let name = |part: &str| format!("a.cnx.{e}.blk.{index}.{part}");
                    let hidden = file
                        .tensor(&name("ffn_up.weight"))
                        .map(|tensor| tensor.rows())
                        .ok_or_else(|| Error::format("missing tensor: a.cnx.N.blk.N.ffn_up"))?;
                    blocks.push(Block {
                        norm: projector.vector(&name("norm.weight"), width)?,
                        taps: projector.vector(&name("dw.weight"), kernel * width)?,
                        bias: projector.vector(&name("dw.bias"), width)?,
                        scale: projector.vector(&name("ls1.weight"), width)?,
                        ffn_norm: projector.vector(&name("ffn_norm.weight"), width)?,
                        up: projector.linear(&name("ffn_up"), hidden, width)?,
                        down: projector.linear(&name("ffn_down"), width, hidden)?,
                        ffn_scale: projector.vector(&name("ls2.weight"), width)?,
                    });
                    index += 1;
                }
                stages.push(Stage { conv, blocks });
            }
            let head =
                CausalConv::bind(projector, &format!("a.cnx.{e}.conv.{}", strides.len()), 1)?;
            // Each convolution reads what the one before it makes.
            let mut channels = 1;
            for stage in &stages {
                if stage.conv.inputs != channels {
                    return Err(Error::format("the stages of the encoder do not chain"));
                }
                channels = stage.conv.map.rows;
            }
            if head.inputs != channels {
                return Err(Error::format("the stages of the encoder do not chain"));
            }
            let latents = head.map.rows;
            Ok(Tower {
                stages,
                first: projector.linear(&format!("mm.a.mlp.{}", 2 * e), output, latents)?,
                norm: projector.vector(&format!("mm.a.mlp_norm.{}.weight", 2 * e), output)?,
                second: projector.linear(&format!("mm.a.mlp.{}", 2 * e + 1), output, output)?,
                head,
            })
        };
        Ok(VibeVoice {
            towers: [tower(0)?, tower(1)?],
            kernel,
            eps: settings.eps,
        })
    }

    /// Samples a row takes: the strides of every stage.
    pub fn samples_per_row(&self) -> usize {
        self.towers[0]
            .stages
            .iter()
            .map(|stage| stage.conv.stride)
            .product()
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.towers[0].second.rows
    }

    /// The rows of `samples` at 24 kHz, as one piece of media.
    pub fn encode(&self, projector: &Projector, samples: &[f32], id: u64) -> Result<Arc<Media>> {
        let per_row = self.samples_per_row();
        let count = samples.len().div_ceil(per_row).max(1);
        let sound = loudness(samples);
        let mut rows = vec![0.0f32; count * self.width()];
        for tower in &self.towers {
            let latents = self.latents(projector, tower, &sound, count);
            let width = tower.head.map.rows;
            let output = self.width();
            let mut hidden = vec![0.0f32; count * output];
            vit::multiply(
                projector,
                &latents,
                width,
                &mut [(&tower.first, &mut hidden)],
            );
            for row in hidden.chunks_mut(output) {
                vit::rms_norm(row, &tower.norm, CONNECTOR_EPS);
            }
            let mut out = vec![0.0f32; count * output];
            vit::multiply(projector, &hidden, output, &mut [(&tower.second, &mut out)]);
            vit::add(&mut rows, &out);
        }
        Ok(Arc::new(Media::new(rows, self.width(), Layout::Line, id)?))
    }

    /// A tower's latents of `count` rows of `sound`, silence after its end,
    /// encoded a block of rows at a time.
    fn latents(
        &self,
        projector: &Projector,
        tower: &Tower,
        sound: &[f32],
        count: usize,
    ) -> Vec<f32> {
        let per_row = self.samples_per_row();
        let mut contexts = Contexts {
            convs: tower
                .stages
                .iter()
                .map(|stage| &stage.conv)
                .chain([&tower.head])
                .map(|conv| vec![0.0f32; conv.context() * conv.inputs])
                .collect(),
            blocks: tower
                .stages
                .iter()
                .flat_map(|stage| {
                    let width = stage.conv.map.rows;
                    stage
                        .blocks
                        .iter()
                        .map(move |_| vec![0.0f32; (self.kernel - 1) * width])
                })
                .collect(),
        };
        let mut latents = Vec::with_capacity(count * tower.head.map.rows);
        for first in (0..count).step_by(BLOCK_ROWS) {
            let rows = BLOCK_ROWS.min(count - first);
            let (start, end) = (first * per_row, (first + rows) * per_row);
            let mut x = vec![0.0f32; end - start];
            if start < sound.len() {
                let have = sound.len().min(end) - start;
                x[..have].copy_from_slice(&sound[start..start + have]);
            }
            let mut blocks = contexts.blocks.iter_mut();
            for (stage, context) in tower.stages.iter().zip(&mut contexts.convs) {
                x = stage.conv.run(projector, context, &x);
                let width = stage.conv.map.rows;
                for (block, context) in stage.blocks.iter().zip(&mut blocks) {
                    self.block(projector, block, context, &mut x, width);
                }
            }
            let head = contexts.convs.last_mut().expect("the head has a context");
            latents.extend(tower.head.run(projector, head, &x));
        }
        latents
    }

    /// One block over the steps of `x`, `width` channels each, after the
    /// normalized steps in `context`, which become the last of these.
    fn block(
        &self,
        projector: &Projector,
        block: &Block,
        context: &mut [f32],
        x: &mut [f32],
        width: usize,
    ) {
        let steps = x.len() / width;
        let kernel = self.kernel;
        let mut normed = Vec::with_capacity(context.len() + x.len());
        normed.extend_from_slice(context);
        normed.extend_from_slice(x);
        for row in normed[context.len()..].chunks_mut(width) {
            vit::rms_norm(row, &block.norm, self.eps);
        }
        // The depthwise convolution reads the step and those before it.
        for (t, out) in x.chunks_mut(width).enumerate() {
            for (channel, out) in out.iter_mut().enumerate() {
                let taps = &block.taps[channel * kernel..][..kernel];
                let mut sum = 0.0f32;
                for (tap, &weight) in taps.iter().enumerate() {
                    sum += weight * normed[(t + tap) * width + channel];
                }
                *out += block.scale[channel] * (sum + block.bias[channel]);
            }
        }
        context.copy_from_slice(&normed[steps * width..]);
        drop(normed);
        let mut h = x.to_vec();
        for row in h.chunks_mut(width) {
            vit::rms_norm(row, &block.ffn_norm, self.eps);
        }
        let hidden = block.up.rows;
        let mut middle = vec![0.0f32; steps * hidden];
        vit::multiply(projector, &h, width, &mut [(&block.up, &mut middle)]);
        drop(h);
        middle
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let mut out = vec![0.0f32; steps * width];
        vit::multiply(projector, &middle, hidden, &mut [(&block.down, &mut out)]);
        for (row, out) in x.chunks_mut(width).zip(out.chunks(width)) {
            for ((x, &y), &scale) in row.iter_mut().zip(out).zip(&block.ffn_scale) {
                *x += scale * y;
            }
        }
    }
}

/// `samples` at -25 dBFS, scaled down where that would take a peak past
/// one, as VibeVoice's feature extractor sets them.
fn loudness(samples: &[f32]) -> Vec<f32> {
    let squares: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    let rms = (squares / samples.len().max(1) as f64).sqrt();
    let mut gain = 10f64.powf(LOUDNESS_DB / 20.0) / (rms + 1e-6);
    let peak = samples
        .iter()
        .fold(0.0f64, |peak, &s| peak.max(f64::from(s).abs()));
    if peak * gain > 1.0 {
        gain /= peak * gain + 1e-6;
    }
    samples
        .iter()
        .map(|&s| (f64::from(s) * gain) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sounds_are_set_to_minus_25_dbfs_and_kept_below_one() {
        // A square wave of 0.1 has an RMS of 0.1: it is scaled to 10^-1.25.
        let quiet: Vec<f32> = (0..100)
            .map(|i| if i % 2 == 0 { 0.1 } else { -0.1 })
            .collect();
        let set = loudness(&quiet);
        let rms = (set.iter().map(|s| s * s).sum::<f32>() / 100.0).sqrt();
        assert!((rms - 10f32.powf(-1.25)).abs() < 1e-5, "{rms}");
        // One loud click in silence would pass one: its peak is kept below.
        let mut click = vec![0.0f32; 10_000];
        click[5] = 0.5;
        let set = loudness(&click);
        assert!(set[5] < 1.0 && set[5] > 0.999, "{}", set[5]);
    }
}
