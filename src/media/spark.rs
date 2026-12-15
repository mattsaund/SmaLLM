//! Muse Spark's encoder of sounds (`muse-spark-audio`), as llama.cpp's
//! `mtmd` runs it.
//!
//! No spectrogram: the waveform at 24 kHz, padded with silence to whole
//! rows, goes through a pyramid of stages. Each stage folds a few steps of
//! time into one, their channels side by side, maps them to its width and
//! normalizes them (RMS), then runs its blocks: a causal depthwise
//! convolution over time with a bias, an RMS norm, and an exact GELU network
//! whose output is added to the block's input. After the last stage an RMS
//! norm, a map to the language model's width and another RMS norm. Muse
//! Spark's stages fold 16, 6, 5 and 4 steps, a row for every 1,920 samples,
//! 80 milliseconds.

use std::sync::Arc;

use super::vit;
use super::whisper::gelu_exact;
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::model::{Layout, Linear, Media};

/// The rate it hears at.
pub(crate) const SAMPLE_RATE: u32 = 24_000;

/// A stage: its fold of time, the map and norm after it, and its blocks.
struct Stage {
    fold: usize,
    map: Linear,
    norm: Vec<f32>,
    blocks: Vec<Block>,
}

/// A block of a stage.
struct Block {
    /// The depthwise convolution's taps, a channel's after another, and its
    /// bias.
    taps: Vec<f32>,
    bias: Vec<f32>,
    norm: Vec<f32>,
    up: Linear,
    down: Linear,
}

/// Muse Spark's encoder of sounds.
pub(crate) struct SparkAudio {
    stages: Vec<Stage>,
    /// The taps of every convolution.
    kernel: usize,
    eps: f32,
    norm_in: Vec<f32>,
    map: Linear,
    norm_out: Vec<f32>,
}

impl SparkAudio {
    pub fn bind(projector: &Projector) -> Result<SparkAudio> {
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
                        .filter(|&v| v >= 1.0)
                        .map(|v| v as usize)
                        .ok_or_else(|| Error::format(format!("a bad value in {key}")))
                })
                .collect()
        };
        let widths = list("clip.audio.hidden_sizes")?;
        let folds = list("clip.audio.patch_sizes")?;
        let depths = list("clip.audio.depths")?;
        if widths.len() != folds.len() || widths.len() != depths.len() || widths.is_empty() {
            return Err(Error::format("the stages of the encoder do not agree"));
        }
        let kernel = file
            .get_usize("clip.audio.conv_kernel_size")
            .filter(|&k| (1..=64).contains(&k))
            .ok_or_else(|| Error::format("missing setting: clip.audio.conv_kernel_size"))?;
        let mut stages = Vec::with_capacity(widths.len());
        let (mut channels, mut block) = (1usize, 0usize);
        for ((&width, &fold), &depth) in widths.iter().zip(&folds).zip(&depths) {
            let name = |part: &str| format!("a.patch.{}.{part}", stages.len());
            let map =
                projector.linear(&format!("a.patch.{}", stages.len()), width, channels * fold)?;
            let norm = projector.vector(&name("norm.weight"), width)?;
            let mut blocks = Vec::with_capacity(depth);
            for _ in 0..depth {
                let conv = |part: &str| format!("a.conv1d.{block}.{part}");
                let hidden = file
                    .tensor(&format!("a.blk.{block}.ffn_up.weight"))
                    .map(|tensor| tensor.rows())
                    .ok_or_else(|| Error::format("missing tensor: a.blk.N.ffn_up.weight"))?;
                blocks.push(Block {
                    taps: projector.vector(&conv("weight"), kernel * width)?,
                    bias: projector.vector(&conv("bias"), width)?,
                    norm: projector.vector(&conv("norm.weight"), width)?,
                    up: projector.linear(&format!("a.blk.{block}.ffn_up"), hidden, width)?,
                    down: projector.linear(&format!("a.blk.{block}.ffn_down"), width, hidden)?,
                });
                block += 1;
            }
            stages.push(Stage {
                fold,
                map,
                norm,
                blocks,
            });
            channels = width;
        }
        if block != settings.layers {
            return Err(Error::format("the blocks of the stages are not the file's"));
        }
        Ok(SparkAudio {
            stages,
            kernel,
            eps: settings.eps,
            norm_in: projector.vector("a.pre_ln.weight", channels)?,
            map: projector.linear("mm.a.fc", settings.output, channels)?,
            norm_out: projector.vector("a.post_ln.weight", settings.output)?,
        })
    }

    /// Samples a row takes: the folds of every stage.
    pub fn samples_per_row(&self) -> usize {
        self.stages.iter().map(|stage| stage.fold).product()
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.map.rows
    }

    /// The rows of `samples` at 24 kHz, as one piece of media.
    pub fn encode(&self, projector: &Projector, samples: &[f32], id: u64) -> Result<Arc<Media>> {
        let per_row = self.samples_per_row();
        let padded = samples.len().div_ceil(per_row).max(1) * per_row;
        let mut x = vec![0.0f32; padded];
        x[..samples.len()].copy_from_slice(samples);
        let mut channels = 1;
        for stage in &self.stages {
            // A fold of steps is one step: their channels side by side, the
            // earliest first, which is the same memory.
            let cols = channels * stage.fold;
            let steps = x.len() / cols;
            let width = stage.map.rows;
            let mut y = vec![0.0f32; steps * width];
            vit::multiply(projector, &x, cols, &mut [(&stage.map, &mut y)]);
            for row in y.chunks_mut(width) {
                vit::rms_norm(row, &stage.norm, self.eps);
            }
            x = y;
            for block in &stage.blocks {
                self.block(projector, block, &mut x, width);
            }
            channels = width;
        }
        for row in x.chunks_mut(channels) {
            vit::rms_norm(row, &self.norm_in, self.eps);
        }
        let count = x.len() / channels;
        let mut rows = vec![0.0f32; count * self.map.rows];
        vit::multiply(projector, &x, channels, &mut [(&self.map, &mut rows)]);
        for row in rows.chunks_mut(self.map.rows) {
            vit::rms_norm(row, &self.norm_out, self.eps);
        }
        Ok(Arc::new(Media::new(rows, self.width(), Layout::Line, id)?))
    }

    /// One block over the steps of `x`, `width` channels each: the causal
    /// convolution, its norm and the network, added to the input.
    fn block(&self, projector: &Projector, block: &Block, x: &mut [f32], width: usize) {
        let steps = x.len() / width;
        let kernel = self.kernel;
        let mut conv = vec![0.0f32; x.len()];
        for (t, out) in conv.chunks_mut(width).enumerate() {
            out.copy_from_slice(&block.bias);
            // The taps read the steps before this one and this one, zeros
            // before the first.
            for tap in 0..kernel {
                let Some(source) = (t + tap).checked_sub(kernel - 1) else {
                    continue;
                };
                let input = &x[source * width..(source + 1) * width];
                for (channel, (out, &value)) in out.iter_mut().zip(input).enumerate() {
                    *out += block.taps[channel * kernel + tap] * value;
                }
            }
        }
        for row in conv.chunks_mut(width) {
            vit::rms_norm(row, &block.norm, self.eps);
        }
        let hidden = block.up.rows;
        let mut middle = vec![0.0f32; steps * hidden];
        vit::multiply(projector, &conv, width, &mut [(&block.up, &mut middle)]);
        drop(conv);
        middle
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let mut out = vec![0.0f32; steps * width];
        vit::multiply(projector, &middle, hidden, &mut [(&block.down, &mut out)]);
        vit::add(x, &out);
    }
}
