//! dots3-note's encoder of sounds (`dots3note_a`), as its transformers code
//! runs it and llama.cpp's `mtmd` ports it.
//!
//! The sound at 16 kHz is cut into pieces of 60 seconds, and each piece has
//! a log-mel spectrogram of 128 bands of its own: Whisper's, scaled over the
//! piece alone, as Higgs Audio's is (`LogMel::pieces`). Three convolutions of
//! 3 by 3 with a step of 2, each followed by an exact GELU, shrink its frames
//! and its bands by 8. Each step of time then has 480 channels of 16 bands,
//! which a map takes to the encoder's width. The blocks are a text model's:
//! RMS norms, a rope on the first half of each head in NEOX's layout, and
//! gated SiLU networks. After an RMS norm, a layer norm and an exact GELU
//! network make the language model's rows, one for every 8 frames, 80
//! milliseconds.
//!
//! The convolutions run over a few seconds at a time. The first one's
//! output, 480 channels of 64 bands for every two frames, would be 370 MB
//! for a whole piece. A stretch of rows starts 16 frames early, as its first
//! outputs see zeros where the frames before it are, and those are left out.
//! Its end needs no margin: a whole number of rows' frames reads none past
//! it.

use std::ops::Range;
use std::sync::Arc;

use super::convolve::Conv;
use super::convolve::rows_of_bands;
use super::hearing::name_of_piece;
use super::vision::convolve;
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Projector};
use crate::audio::mel::{LogMel, SAMPLE_RATE};
use crate::error::{Error, Result};
use crate::model::{Layout, Linear, Media, Norm};

/// Seconds of sound in a piece.
const PIECE_SECONDS: usize = 60;

/// Frames a row takes: the steps of the three convolutions.
const FRAMES_PER_ROW: usize = 8;

/// Rows the convolutions make at a time, about five seconds.
const STEM_ROWS: usize = 64;

/// Frames a stretch of the convolutions starts early.
const MARGIN: usize = 16;

/// The base of the rope's frequencies.
const ROPE_BASE: f32 = 10_000.0;

/// The epsilon of the adapter's layer norm.
const ADAPTER_EPS: f32 = 1e-5;

/// How many rows it makes of so many samples: of pieces of a minute, a frame every
/// 160 samples of each.
pub(super) fn rows_for(samples: usize) -> usize {
    let size = PIECE_SECONDS * SAMPLE_RATE as usize;
    let pieces = (0..samples).step_by(size);
    pieces
        .map(|start| (size.min(samples - start) / 160).div_ceil(FRAMES_PER_ROW))
        .sum()
}

/// dots3-note's encoder of sounds.
pub(crate) struct Dots3Audio {
    convs: [Conv; 3],
    /// The map from a step's channels of every band to the encoder's width.
    conv_out: Linear,
    vit: Vit,
    norm: Norm,
    up: Linear,
    down: Linear,
    bands: usize,
}

impl Dots3Audio {
    pub fn bind(projector: &Projector) -> Result<Dots3Audio> {
        let settings = projector
            .settings(Kind::Sound)
            .ok_or_else(|| Error::invalid("the file has no encoder of sounds"))?;
        let file = projector.gguf();
        let bands = file
            .get_usize("clip.audio.num_mel_bins")
            .filter(|&bands| (8..=256).contains(&bands) && bands % FRAMES_PER_ROW == 0)
            .ok_or_else(|| Error::format("missing or invalid metadata: clip.audio.num_mel_bins"))?;
        let convs = [
            Conv::bind(projector, "a.conv2d.1", 3)?,
            Conv::bind(projector, "a.conv2d.2", 3)?,
            Conv::bind(projector, "a.conv2d.3", 3)?,
        ];
        if convs[0].inputs != 1
            || convs[1].inputs != convs[0].kernels.rows
            || convs[2].inputs != convs[1].kernels.rows
        {
            return Err(Error::format("the convolutions do not chain"));
        }
        let width = settings.width;
        let features = convs[2].kernels.rows * (bands / FRAMES_PER_ROW);
        let mut vit = Vit::bind_in(
            projector,
            "a",
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            Activation::Silu,
        )?;
        vit.rms = true;
        if vit.head_dim % 4 != 0 {
            return Err(Error::format(
                "a head does not split into two halves of pairs",
            ));
        }
        let hidden = file
            .tensor("mm.a.mlp.1.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.a.mlp.1.weight"))?;
        Ok(Dots3Audio {
            conv_out: projector.linear("a.conv_out", width, features)?,
            norm: projector.norm("mm.a.norm_pre", width)?,
            up: projector.linear("mm.a.mlp.1", hidden, width)?,
            down: projector.linear("mm.a.mlp.3", settings.output, hidden)?,
            convs,
            vit,
            bands,
        })
    }

    /// The rows of `samples`, each piece of a minute as media of its own.
    pub fn encode(
        &self,
        projector: &Projector,
        samples: &[f32],
        id: u64,
    ) -> Result<Vec<Arc<Media>>> {
        let pieces = LogMel::new(self.bands).pieces(samples, PIECE_SECONDS, projector.pool());
        let encode = |(index, (mel, frames)): (usize, (Vec<f32>, usize))| {
            let rows = self.rows(projector, &mel, frames)?;
            let id = name_of_piece(id, index);
            Ok(Arc::new(Media::new(
                rows,
                self.down.rows,
                Layout::Line,
                id,
            )?))
        };
        pieces.into_iter().enumerate().map(encode).collect()
    }

    /// The rows of a piece, from its `frames` frames of `mel`, band after
    /// band.
    fn rows(&self, projector: &Projector, mel: &[f32], frames: usize) -> Result<Vec<f32>> {
        let rows = frames.div_ceil(FRAMES_PER_ROW);
        let d = self.vit.width;
        let mut x = Vec::with_capacity(rows * d);
        for first in (0..rows).step_by(STEM_ROWS) {
            let range = first..(first + STEM_ROWS).min(rows);
            x.extend(self.stem(projector, mel, frames, range));
        }
        let rope = half_rope(rows, self.vit.head_dim);
        let pass = Pass {
            rope: Some(&rope),
            rope_parts: 2,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        let mut normed = vec![0.0f32; x.len()];
        vit::layer_norm_rows(projector, &x, &self.norm, ADAPTER_EPS, &mut normed);
        drop(x);
        let hidden = self.up.rows;
        let mut middle = vec![0.0f32; rows * hidden];
        vit::multiply(projector, &normed, d, &mut [(&self.up, &mut middle)]);
        vit::activate(projector, Activation::GeluErf, &mut middle);
        let mut out = vec![0.0f32; rows * self.down.rows];
        vit::multiply(projector, &middle, hidden, &mut [(&self.down, &mut out)]);
        Ok(out)
    }

    /// The rows `range` of a piece of `frames` frames, from the
    /// convolutions and the map after them.
    fn stem(
        &self,
        projector: &Projector,
        mel: &[f32],
        frames: usize,
        range: Range<usize>,
    ) -> Vec<f32> {
        // The frames the rows read, from a whole number of rows' frames
        // before them, so that the steps of the convolutions fall where they
        // fall over the whole piece.
        let start = (range.start * FRAMES_PER_ROW).saturating_sub(MARGIN);
        let end = (range.end * FRAMES_PER_ROW).min(frames);
        let span = end - start;
        // The image the first convolution reads: a line for each band.
        let mut x = Vec::with_capacity(self.bands * span);
        for band in 0..self.bands {
            x.extend_from_slice(&mel[band * frames + start..band * frames + end]);
        }
        let (mut across, mut down) = (span, self.bands);
        for conv in &self.convs {
            let (y, (w, h)) = convolve(projector, &x, (across, down), conv, 2, 1);
            (x, across, down) = (y, w, h);
            vit::activate(projector, Activation::GeluErf, &mut x);
        }
        // Each row's features, a channel's bands after another's, as the
        // reference flattens them.
        let channels = self.convs[2].kernels.rows;
        let features = channels * down;
        let offset = start / FRAMES_PER_ROW;
        let first = range.start - offset;
        let mut flat = vec![0.0f32; range.len() * features];
        let place = |row: usize, band: usize| band * across + first + row;
        rows_of_bands(projector, &x, down, channels, place, &mut flat);
        drop(x);
        let mut out = vec![0.0f32; range.len() * self.conv_out.rows];
        vit::multiply(
            projector,
            &flat,
            features,
            &mut [(&self.conv_out, &mut out)],
        );
        out
    }
}

/// The rope of `rows` rows in two parts of each head: the first turns by
/// the row's place, in NEOX's layout, and the second stays as it is.
fn half_rope(rows: usize, head_dim: usize) -> Vec<f32> {
    let pairs = head_dim / 4;
    let step = ROPE_BASE.powf(-2.0 / (head_dim / 2) as f32);
    let mut out = Vec::with_capacity(rows * head_dim);
    for position in 0..rows {
        let mut theta = position as f32;
        for _ in 0..pairs {
            out.push(theta.cos());
            out.push(theta.sin());
            theta *= step;
        }
        for _ in 0..pairs {
            out.extend([1.0, 0.0]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_first_half_of_a_head_turns() {
        let rope = half_rope(3, 8);
        // Row 2: the first part's pairs turn by 2 and 2 / 100, the second's
        // stay.
        let row = &rope[16..24];
        assert!((row[0] - 2f32.cos()).abs() < 1e-6 && (row[1] - 2f32.sin()).abs() < 1e-6);
        assert!((row[2] - 0.02f32.cos()).abs() < 1e-6 && (row[3] - 0.02f32.sin()).abs() < 1e-6);
        assert_eq!(&row[4..], &[1.0, 0.0, 1.0, 0.0]);
    }
}
