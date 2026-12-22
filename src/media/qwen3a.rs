//! Qwen3-ASR's encoder of sounds (`qwen3a`), as llama.cpp's `mtmd` runs it.
//!
//! The sound's log-mel spectrogram of 128 bands, made as Whisper's feature
//! extractor makes it without truncation (`LogMel::centered`), is read 800
//! frames at a time, each window media of its own. A window is cut into
//! chunks of 100 frames, the last one padded with zeros, and three
//! convolutions of 3 by 3 and stride 2 over time and bands, each followed
//! by GELU, make 13 rows of 16 bands by 480 channels of each chunk. A map
//! makes each row the encoder's width, and the positions 0 to 12 of the
//! learned ones are added in every chunk. The rows of the padding are left
//! out, and the encoder's blocks follow (`vit.rs`, under `a.blk.`), and a
//! GELU network maps them into the language model's embeddings.

use std::sync::Arc;

use super::Projector;
use super::convolve::{Conv, Walk, rows_of_bands};
use super::vit::{self, Activation, Pass, Vit};
use crate::audio::mel::LogMel;
use crate::error::{Error, Result};
use crate::model::{Layout, Linear, Media};

/// Frames a chunk of the convolutions takes.
const CHUNK: usize = 100;

/// Frames the encoder reads at a time (`n_window_infer`).
pub(crate) const WINDOW: usize = 800;

/// Rows a whole chunk makes: 100 frames halved three times.
const PER_CHUNK: usize = 13;

/// Qwen3-ASR's encoder.
pub(crate) struct Qwen3Audio {
    bands: usize,
    convolutions: [Conv; 3],
    /// What makes each row of the convolutions the encoder's width.
    project: Linear,
    /// The learned positions of a chunk's rows.
    positions: Vec<f32>,
    vit: Vit,
    up: Linear,
    down: Linear,
}

/// The rows a window of `frames` frames makes: 13 for each whole chunk, and
/// the last chunk's frames halved three times, rounding up.
pub(crate) fn rows_for(frames: usize) -> usize {
    let tail = frames % CHUNK;
    let tail = if tail == 0 {
        0
    } else {
        tail.div_ceil(2).div_ceil(2).div_ceil(2)
    };
    frames / CHUNK * PER_CHUNK + tail
}

impl Qwen3Audio {
    pub fn bind(projector: &Projector) -> Result<Qwen3Audio> {
        let settings = projector
            .settings(super::Kind::Sound)
            .ok_or_else(|| Error::invalid("this file has no encoder of sounds"))?;
        let file = projector.gguf();
        let bands = file.get_usize("clip.audio.num_mel_bins").unwrap_or(128);
        let width = settings.width;
        let convolution = |index: usize, inputs: usize| -> Result<Conv> {
            let name = format!("a.conv2d.{index}");
            let conv = Conv::bind(projector, &name, 3)?;
            match conv.inputs == inputs {
                true => Ok(conv),
                false => Err(Error::format(format!("{name} is not a 3 by 3 convolution"))),
            }
        };
        let first = convolution(1, 1)?;
        let second = convolution(2, first.kernels.rows)?;
        let third = convolution(3, second.kernels.rows)?;
        let features = third.kernels.rows * bands.div_ceil(2).div_ceil(2).div_ceil(2);
        let project = projector.linear("a.conv_out", width, features)?;
        let table = file
            .tensor("a.position_embd.weight")
            .map(|tensor| tensor.rows())
            .filter(|&rows| rows >= PER_CHUNK)
            .ok_or_else(|| Error::format("the positions of the sound are missing or too few"))?;
        let matrix = vit::matrix_of(projector, "a.position_embd.weight", table)?.matrix;
        let mut positions = vec![0.0f32; PER_CHUNK * width];
        for (index, row) in positions.chunks_mut(width).enumerate() {
            super::vision::read_row(file.mapping(), &matrix, index, row);
        }
        let vit = Vit::bind_in(
            projector,
            "a",
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            Activation::GeluErf,
        )?;
        let hidden = file
            .tensor("mm.a.mlp.1.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.a.mlp.1.weight"))?;
        Ok(Qwen3Audio {
            bands,
            convolutions: [first, second, third],
            project,
            positions,
            vit,
            up: projector.linear("mm.a.mlp.1", hidden, width)?,
            down: projector.linear("mm.a.mlp.2", settings.output, hidden)?,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The media of a sound at 16 kHz: one for each window of 800 frames.
    pub fn encode(
        &self,
        projector: &Projector,
        samples: &[f32],
        id: u64,
    ) -> Result<Vec<Arc<Media>>> {
        let (mel, frames) = LogMel::new(self.bands).centered(samples);
        let mut out = Vec::new();
        for (index, first) in (0..frames).step_by(WINDOW).enumerate() {
            let count = WINDOW.min(frames - first);
            let rows = self.window(projector, &mel, frames, first, count);
            let id = id ^ (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            out.push(Arc::new(Media::new(rows, self.width(), Layout::Line, id)?));
        }
        Ok(out)
    }

    /// The rows of the window of `count` frames from `first` of a
    /// spectrogram of `frames` frames a band.
    fn window(
        &self,
        projector: &Projector,
        mel: &[f32],
        frames: usize,
        first: usize,
        count: usize,
    ) -> Vec<f32> {
        let chunks = count.div_ceil(CHUNK);
        // The first input: a plane of bands by frames for every chunk,
        // zeros past the window. Planes are lines of bands, columns of
        // frames, with one channel.
        let (mut height, mut width, mut channels) = (self.bands, CHUNK, 1);
        let mut x = vec![0.0f32; chunks * height * width];
        for chunk in 0..chunks {
            for band in 0..height {
                for frame in 0..width {
                    let at = chunk * CHUNK + frame;
                    if at < count {
                        x[(chunk * height + band) * width + frame] =
                            mel[band * frames + first + at];
                    }
                }
            }
        }
        for conv in &self.convolutions {
            let sides = (width, height);
            let walk = Walk::padded(sides, conv.size, 2, 1);
            x = conv.apply(projector, &x, chunks, sides, walk);
            (width, height) = walk.out;
            vit::activate(projector, Activation::GeluErf, &mut x);
            channels = conv.kernels.rows;
        }
        // Each row of a chunk: its bands, channel after channel.
        let features = height * channels;
        let steps = (chunks * width, height);
        let rows = rows_of_bands(projector, &x, steps, channels, |step, band| {
            let (chunk, column) = (step / width, step % width);
            (chunk * height + band) * width + column
        });
        let d = self.vit.width;
        let mut h = vec![0.0f32; chunks * width * d];
        vit::multiply(projector, &rows, features, &mut [(&self.project, &mut h)]);
        for (index, row) in h.chunks_mut(d).enumerate() {
            let position = index % width;
            vit::add(row, &self.positions[position * d..(position + 1) * d]);
        }
        h.truncate(rows_for(count) * d);
        self.vit
            .run(projector, &mut h, &Pass::default(), |_, _| Ok(()))
            .expect("no taps");
        let n = h.len() / d;
        let mut hidden = vec![0.0f32; n * self.up.rows];
        vit::multiply(projector, &h, d, &mut [(&self.up, &mut hidden)]);
        vit::activate(projector, Activation::GeluErf, &mut hidden);
        let mut out = vec![0.0f32; n * self.down.rows];
        let hidden_width = self.up.rows;
        vit::multiply(
            projector,
            &hidden,
            hidden_width,
            &mut [(&self.down, &mut out)],
        );
        out
    }
}
