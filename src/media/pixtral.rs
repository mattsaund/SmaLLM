//! Pixtral's encoder of images (`pixtral`), and LightOnOCR's, which is
//! built the same way (`lightonocr`), as llama.cpp's `mtmd` runs them.
//!
//! The image keeps its shape. Pixtral 12B's is resized with a bicubic
//! filter so that its sides are whole patches of 16 pixels and it has 8 to
//! 1,024 of them, and padded to keep its proportions. Files that give the
//! longest side scale the image to fit it instead, as LightOnOCR's do, and
//! those of Mistral's decision models with OpenCV's bicubic filter. A
//! convolution without bias makes each patch a row, and an RMS norm
//! follows. The blocks have RMS norms and a SwiGLU network. Queries and
//! keys turn by the patch's line in the first half of each head and by its
//! column in the second, with the numbers of a pair next to each other.
//!
//! Mistral Small 3.1's encoder merges squares of 2 by 2 patches into a row
//! after an RMS norm. A GELU network maps the rows into the language
//! model's embeddings, and Pixtral puts the embedding of `[IMG_BREAK]`
//! after every line of the image but the last.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media};

/// The base of the rotary angles of the encoder.
const ROPE_BASE: f32 = 10_000.0;

/// How an image is sized before its patches are cut.
enum Sizing {
    /// Between `min` and `max` pixels, padded to keep its shape.
    Pixels { min: usize, max: usize },
    /// Scaled so that its longer side is `edge`, with at most `max` pixels
    /// where that is not zero.
    Edge { edge: usize, max: usize, fit: Fit },
}

/// How an image is brought to the longest side that its file gives.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fit {
    /// Padded to keep its shape (LightOnOCR).
    Padded,
    /// A larger image scaled down to the side first, rounding down (Pixtral's
    /// files that give the side).
    Floored,
    /// The same, rounding to the nearest number, halves to even, and resized
    /// with OpenCV's bicubic filter (`bicubic_opencv`).
    OpenCv,
}

impl Sizing {
    /// The size an image of `w` by `h` is read in, its sides whole multiples
    /// of `align`.
    fn size(&self, w: usize, h: usize, align: usize) -> (usize, usize) {
        match *self {
            Sizing::Pixels { min, max } => resize::kept_shape(w, h, align, min, max, false),
            Sizing::Edge { edge, max, fit } => {
                let ratio = w.max(h) as f64 / edge as f64;
                let scaled = |side: usize| match fit {
                    Fit::Floored if ratio > 1.0 => (side as f64 / ratio).floor().max(1.0) as usize,
                    Fit::OpenCv if ratio > 1.0 => {
                        (side as f64 / ratio).round_ties_even().max(1.0) as usize
                    }
                    _ => side,
                };
                let (w, h) = (scaled(w), scaled(h));
                resize::edge_shape(w, h, align, edge.min(w.max(h)), 0, max)
            }
        }
    }
}

/// The encoder of Pixtral and LightOnOCR.
pub(crate) struct Pixtral {
    common: Common,
    vit: Vit,
    patches: PatchEmbedding,
    /// Patches merged into a row, per side: one where nothing is merged.
    merge: usize,
    /// The gains of the norm before the merge, and the map that merges.
    merger: Option<(Vec<f32>, Linear)>,
    up: Linear,
    down: Linear,
    /// The embedding of `[IMG_BREAK]`, put after every line but the last.
    line_break: Option<Vec<f32>>,
    sizing: Sizing,
}

impl Pixtral {
    pub fn bind(projector: &Projector) -> Result<Pixtral> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read(projector)?;
        let file = projector.gguf();
        let width = settings.width;
        let activation = match () {
            _ if file.get_bool("clip.use_gelu") == Some(true) => Activation::Gelu,
            _ if file.get_bool("clip.use_silu") == Some(true) => Activation::Silu,
            _ => Activation::GeluQuick,
        };
        let mut vit = Vit::bind(
            projector,
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            activation,
        )?;
        vit.rms = true;
        if (width / settings.heads) % 4 != 0 {
            return Err(Error::format("a head is not two halves of pairs"));
        }
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let merge = file
            .get_usize("clip.vision.spatial_merge_size")
            .unwrap_or(1);
        if !(1..=4).contains(&merge) {
            return Err(Error::format("the merge of patches is out of range"));
        }
        let merger = match file.tensor("mm.patch_merger.weight") {
            Some(_) => {
                let gains = projector.vector("mm.input_norm.weight", width)?;
                let map = projector.linear("mm.patch_merger", width, width * merge * merge)?;
                Some((gains, map))
            }
            None => None,
        };
        let hidden = file
            .tensor("mm.1.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.1.weight"))?;
        // The width of the language model, from the last map: some files
        // give another `projection_dim`, as Ministral 3's do.
        let output = file
            .tensor("mm.2.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: mm.2.weight"))?;
        let up = projector.linear("mm.1", hidden, width)?;
        let down = projector.linear("mm.2", output, hidden)?;
        let line_break = match file.tensor("v.token_embd.img_break") {
            Some(_) => Some(projector.vector("v.token_embd.img_break", output)?),
            None => None,
        };
        let area = common.patch_size * common.patch_size * merge * merge;
        let given = file.get_usize("clip.vision.preproc_image_size");
        let sizing = match settings.projector.as_str() {
            "lightonocr" => Sizing::Edge {
                edge: given.unwrap_or(common.image_size),
                max: 0,
                fit: Fit::Padded,
            },
            _ => match given {
                Some(edge) if edge > 0 => {
                    let side = edge.div_ceil(common.patch_size * merge);
                    let opencv = file.get_str("clip.vision.image_resize_algo");
                    Sizing::Edge {
                        edge,
                        max: side * side * area,
                        fit: match opencv == Some("bicubic_opencv") {
                            true => Fit::OpenCv,
                            false => Fit::Floored,
                        },
                    }
                }
                _ => Sizing::Pixels {
                    min: 8 * area,
                    max: 1024 * area,
                },
            },
        };
        Ok(Pixtral {
            common,
            vit,
            patches,
            merge,
            merger,
            up,
            down,
            line_break,
            sizing,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The image as the encoder reads it: its planes, width and height.
    fn prepared(&self, image: &Image) -> (Vec<f32>, usize, usize) {
        let align = self.common.patch_size * self.merge;
        let (width, height) = self.sizing.size(image.width(), image.height(), align);
        let (mean, std) = (self.common.mean, self.common.std);
        let resized = match self.sizing {
            Sizing::Edge {
                fit: Fit::OpenCv, ..
            } => {
                let floats = resize::resize_opencv(image, width, height);
                let planes = resize::normalize_floats(&floats, mean, std);
                return (planes, width, height);
            }
            Sizing::Edge {
                fit: Fit::Floored, ..
            } => resize::resize(image, width, height, Filter::Bicubic),
            _ => resize::fit_and_pad(image, width, height, Filter::Bicubic, [0, 0, 0]),
        };
        (resize::normalize(&resized, mean, std), width, height)
    }

    /// The rows of an image, followed by `[IMG_END]` for Pixtral.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let (planes, width, height) = self.prepared(image);
        let (across, down) = (width / patch, height / patch);
        let mut x = self.patches.apply(projector, &planes, width, height);
        let d = self.vit.width;
        let rope = two_axis_angles(across, down, d / self.vit.heads, ROPE_BASE, false);
        let pass = Pass {
            rope: Some(&rope),
            rope_pairs: true,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;

        // Squares of patches merged into a row: each channel's square in
        // turn, line by line, as `im2col` lays them out.
        let m = self.merge;
        let (out_across, out_down) = (across / m, down / m);
        let (x, cols) = match &self.merger {
            Some((gains, map)) => {
                for row in x.chunks_mut(d) {
                    vit::rms_norm(row, gains, self.vit.eps);
                }
                let cols = d * m * m;
                let mut gathered = vec![0.0f32; out_across * out_down * cols];
                for (index, out) in gathered.chunks_mut(cols).enumerate() {
                    let (ox, oy) = (index % out_across, index / out_across);
                    for ky in 0..m {
                        for kx in 0..m {
                            let at = ((oy * m + ky) * across + ox * m + kx) * d;
                            for (c, &value) in x[at..at + d].iter().enumerate() {
                                out[c * m * m + ky * m + kx] = value;
                            }
                        }
                    }
                }
                let mut merged = vec![0.0f32; out_across * out_down * d];
                vit::multiply(projector, &gathered, cols, &mut [(map, &mut merged)]);
                (merged, d)
            }
            None => (x, d),
        };
        let count = x.len() / cols;
        let mut hidden = vec![0.0f32; count * self.up.rows];
        vit::multiply(projector, &x, cols, &mut [(&self.up, &mut hidden)]);
        vit::activate(projector, Activation::Gelu, &mut hidden);
        let output = self.down.rows;
        let mut rows = vec![0.0f32; count * output];
        let hidden_width = self.up.rows;
        vit::multiply(
            projector,
            &hidden,
            hidden_width,
            &mut [(&self.down, &mut rows)],
        );
        let (rows, layout) = match &self.line_break {
            Some(line_break) => {
                let lines = rows.len() / (out_across * output);
                let mut out = Vec::with_capacity((count + lines) * output);
                for (index, line) in rows.chunks(out_across * output).enumerate() {
                    out.extend_from_slice(line);
                    if index + 1 < lines {
                        out.extend_from_slice(line_break);
                    }
                }
                (out, Layout::Line)
            }
            None => {
                let layout = Layout::Grid {
                    width: out_across,
                    height: out_down,
                };
                (rows, layout)
            }
        };
        let media = Media::new(rows, output, layout, media_id(projector, image))?;
        Ok(Arc::new(media))
    }
}

/// The angles of each patch's rope in two halves, pairs next to each other,
/// as ggml's `build_rope_2d` computes them in single precision. Pixtral's
/// first half turns by the patch's line and the second by its column, at the
/// frequencies between the first half's. Kimi-VL's (`kimi`) first half
/// turns by the column and the second by the line, at the same frequencies,
/// and Step3-VL's as well.
pub(crate) fn two_axis_angles(
    across: usize,
    down: usize,
    head_dim: usize,
    base: f32,
    kimi: bool,
) -> Vec<f32> {
    let pairs = head_dim / 4;
    let step = base.powf(-2.0 / (head_dim / 2) as f32);
    let odd = base.powf(-2.0 / head_dim as f32);
    let mut out = Vec::with_capacity(across * down * head_dim);
    for index in 0..across * down {
        let (line, column) = ((index / across) as f32, (index % across) as f32);
        let halves = match kimi {
            true => [(column, 1.0f32), (line, 1.0f32)],
            false => [(line, 1.0f32), (column, odd)],
        };
        for (position, scale) in halves {
            let mut theta = position;
            for _ in 0..pairs {
                let angle = scale * theta;
                out.push(angle.cos());
                out.push(angle.sin());
                theta *= step;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_get_the_sizes_of_mistrals_own_code() {
        let edge = |fit| Sizing::Edge {
            edge: 1540,
            max: 1540 * 1540,
            fit,
        };
        // The numbers of llama.cpp's tests, which hold it to mistral-common.
        let same = [
            ((463, 463), (476, 476)),
            ((463, 300), (476, 308)),
            ((448, 280), (448, 280)),
            ((2000, 1000), (1540, 784)),
        ];
        for fit in [Fit::Floored, Fit::OpenCv] {
            for ((w, h), size) in same {
                assert_eq!(edge(fit).size(w, h, 28), size, "{w} by {h}");
            }
        }
        // The two part where a side is scaled to just over whole squares: to
        // 84.7 pixels here, and to 84.5 there.
        assert_eq!(edge(Fit::Floored).size(2000, 110, 28), (1540, 84));
        assert_eq!(edge(Fit::OpenCv).size(2000, 110, 28), (1540, 112));
        assert_eq!(edge(Fit::OpenCv).size(3080, 169, 28), (1540, 84));
        assert_eq!(edge(Fit::OpenCv).size(4000, 1, 28), (1540, 28));
    }
}
