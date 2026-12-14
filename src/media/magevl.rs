//! Mage-VL's encoder of images (`magevl`), as Microsoft's code runs it.
//!
//! The image keeps its shape, resized with Pillow's bicubic filter so that
//! its sides are whole squares of 2 by 2 patches of 16 pixels, as Qwen2-VL's
//! processor sizes it. A convolution makes each patch a row, and the rows go
//! square by square, the four of a square together. The blocks are a ViT
//! with layer norms and an exact GELU, and a norm before them.
//!
//! Queries and keys turn by a 3D rope: of a head's 32 pairs, 8 turn by the
//! time (none for an image), 12 by the line and 12 by the column. Microsoft's
//! code pairs neighboring numbers but lays its angles out for halves, so the
//! two numbers of a pair turn by angles of their own. llama.cpp's converter
//! stores each head in halves, the pairs sorted by what they turn by, and
//! the two tables of angles (`v.rope_freqs`), and so does this.
//!
//! Each square's four rows, normalized (`v.post_ln`, the merger's own norm),
//! go side by side through a GELU network to the language model's width.
//!
//! The rows meet the Q8_0 maps as floats ([`vit::multiply_floats`]).
//! Rounded to 8 bits, as llama.cpp rounds them, they end 0.985 from exact
//! on a small image of text, one row at 0.71. As floats they match llama.cpp
//! computing from the same weights in floats to 1.000000.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media};

/// The squares of patches that merge into one row are 2 by 2.
const MERGE: usize = 2;

/// Mage-VL's encoder of images.
pub(crate) struct MageVl {
    common: Common,
    patches: PatchEmbedding,
    vit: Vit,
    /// For each pair of a head, the spans of position that turn the first
    /// and the second number by one radian: `v.rope_freqs`, the first half
    /// for the first numbers.
    spans: Vec<f32>,
    /// The pairs that turn by the time, then by the line, the rest by the
    /// column.
    time_pairs: usize,
    line_pairs: usize,
    min_pixels: usize,
    max_pixels: usize,
    up: Linear,
    down: Linear,
}

impl MageVl {
    pub fn bind(projector: &Projector) -> Result<MageVl> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read(projector)?;
        let file = projector.gguf();
        let width = settings.width;
        let mut vit = Vit::bind(
            projector,
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            Activation::GeluErf,
        )?;
        vit.float_rows = true;
        let half = vit.head_dim / 2;
        if half % 16 != 0 {
            return Err(Error::format(
                "a head's pairs do not split 4 to 6 to 6 in whole sixteenths",
            ));
        }
        let unit = half / 16;
        let merge = file
            .get_usize("clip.vision.spatial_merge_size")
            .unwrap_or(MERGE);
        if merge != MERGE {
            return Err(Error::unsupported(format!(
                "Mage-VL merging {merge} by {merge}"
            )));
        }
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let pixels = |key: &str| {
            file.get_usize(key)
                .filter(|&value| value > 0)
                .ok_or_else(|| Error::format(format!("{key} is missing")))
        };
        let merged = width * MERGE * MERGE;
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let hidden = rows("mm.0.weight")?;
        let output = rows("mm.2.weight")?;
        Ok(MageVl {
            spans: projector.vector("v.rope_freqs.weight", 2 * half)?,
            time_pairs: 4 * unit,
            line_pairs: 6 * unit,
            min_pixels: pixels("clip.vision.image_min_pixels")?,
            max_pixels: pixels("clip.vision.image_max_pixels")?,
            up: projector.linear("mm.0", hidden, merged)?,
            down: projector.linear("mm.2", output, hidden)?,
            common,
            patches,
            vit,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.down.rows
    }

    /// The rows of an image: one for each square of 2 by 2 patches, line by
    /// line.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let (width, height) = resize::smart_size(
            image.width(),
            image.height(),
            patch * MERGE,
            self.min_pixels,
            self.max_pixels,
        )?;
        let resized = resize::resize(image, width, height, Filter::Bicubic);
        let planes = resize::normalize(&resized, self.common.mean, self.common.std);
        drop(resized);
        let (across, down) = (width / patch, height / patch);
        let lines = self.patches.apply(projector, &planes, width, height);
        drop(planes);
        // The rows square by square, and the line and column of each.
        let d = self.vit.width;
        let mut x = Vec::with_capacity(lines.len());
        let mut places = Vec::with_capacity(across * down);
        for square_line in 0..down / MERGE {
            for square_column in 0..across / MERGE {
                for dy in 0..MERGE {
                    for dx in 0..MERGE {
                        let (line, column) = (square_line * MERGE + dy, square_column * MERGE + dx);
                        x.extend_from_slice(&lines[(line * across + column) * d..][..d]);
                        places.push((line, column));
                    }
                }
            }
        }
        drop(lines);
        let rope = self.angles(&places);
        let pass = Pass {
            rope: Some(&rope),
            rope_split: true,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        // Each square's four rows side by side, through the network.
        let cols = d * MERGE * MERGE;
        let count = x.len() / cols;
        let mut hidden = vec![0.0f32; count * self.up.rows];
        vit::multiply_floats(projector, &x, cols, &mut [(&self.up, &mut hidden)]);
        drop(x);
        hidden
            .iter_mut()
            .for_each(|value| *value = super::whisper::gelu_exact(*value));
        let mut rows = vec![0.0f32; count * self.down.rows];
        vit::multiply_floats(
            projector,
            &hidden,
            self.up.rows,
            &mut [(&self.down, &mut rows)],
        );
        let layout = Layout::Grid {
            width: across / MERGE,
            height: down / MERGE,
        };
        let media = Media::new(rows, self.down.rows, layout, media_id(projector, image))?;
        Ok(Arc::new(media))
    }

    /// The angles each pair of a head turns by at each place, in double
    /// precision: the cos and sin of the first number's angle, then of the
    /// second's. A pair's angle is its time, line or column over its span,
    /// and an image's time is zero.
    fn angles(&self, places: &[(usize, usize)]) -> Vec<f32> {
        let half = self.spans.len() / 2;
        let mut out = Vec::with_capacity(places.len() * 4 * half);
        for &(line, column) in places {
            for pair in 0..half {
                let position = match pair {
                    _ if pair < self.time_pairs => 0.0,
                    _ if pair < self.time_pairs + self.line_pairs => line as f64,
                    _ => column as f64,
                };
                let first = position / f64::from(self.spans[pair]);
                let second = position / f64::from(self.spans[half + pair]);
                out.extend(
                    [first.cos(), first.sin(), second.cos(), second.sin()].map(|v| v as f32),
                );
            }
        }
        out
    }
}
