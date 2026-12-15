//! MiniMax-M3's encoder of images (`minimax_m3`), as its transformers code
//! runs it and llama.cpp's `mtmd` ports it.
//!
//! The image is stretched with torchvision's bicubic filter, as the model's
//! processor resizes it, to sides of whole squares of 2 by 2 patches of 14
//! pixels: the nearest, halves to even, then fewer where that is more than
//! 451,584 pixels or more where it is fewer than 3,136. Two kernels read
//! each patch, as the model's 3D convolution reads the image as two frames,
//! and their rows are added. A layer norm, then a ViT of layer norms and
//! exact GELU networks with a rope on part of each head. The converter
//! orders a head's dimensions as time's, the line's, the column's and two
//! more, 26, 26, 26 and 2 of 80. The line's and the column's turn, each in
//! NEOX's layout, and time's stay as they are for an image. An exact GELU
//! network maps each patch, and another each square of 2 by 2 patches side
//! by side, which makes the language model's rows.
//!
//! llama.cpp resizes with Pillow's bicubic filter instead, and gives an
//! image at least 6,272 pixels.

use std::sync::Arc;

use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, media_id, merge_patches};
use super::vit::{self, Activation, Pass, Vit};
use super::whisper::gelu_exact;
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media};

/// The fewest and the most pixels the processor resizes an image to.
const MIN_PIXELS: usize = 3_136;
const MAX_PIXELS: usize = 451_584;

/// The base of the rope's frequencies.
const ROPE_BASE: f32 = 10_000.0;

/// Rows the network of each patch takes at once.
const NETWORK_ROWS: usize = 256;

/// MiniMax-M3's encoder of images.
pub(crate) struct MiniMax {
    common: Common,
    patches: PatchEmbedding,
    vit: Vit,
    /// The dimensions of a head that time, the line and the column each
    /// take.
    axis: usize,
    up: Linear,
    down: Linear,
    merge_up: Linear,
    merge_down: Linear,
    merge: usize,
}

impl MiniMax {
    pub fn bind(projector: &Projector) -> Result<MiniMax> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read_unsized(projector)?;
        let width = settings.width;
        // An exact GELU, as the model's code has it: the file's `use_gelu`
        // would make it the one with tanh.
        let vit = Vit::bind(
            projector,
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            Activation::GeluErf,
        )?;
        let head_dim = vit.head_dim;
        let axis = 2 * ((2 * (head_dim / 2) / 3) / 2);
        if axis < 2 || 3 * axis > head_dim {
            return Err(Error::format("the heads are too small for the rope"));
        }
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?
            .with_second_frame(projector)?;
        let file = projector.gguf();
        let merge = file
            .get_usize("clip.vision.spatial_merge_size")
            .unwrap_or(2);
        if !(1..=4).contains(&merge) {
            return Err(Error::format("the merge of patches is out of range"));
        }
        let rows = |name: &str| -> Result<usize> {
            file.tensor(name)
                .map(|tensor| tensor.rows())
                .ok_or_else(|| Error::format(format!("missing tensor: {name}")))
        };
        let (hidden, inner) = (rows("mm.1.weight")?, rows("mm.2.weight")?);
        let merge_hidden = rows("mm.merger.fc1.weight")?;
        Ok(MiniMax {
            up: projector.linear("mm.1", hidden, width)?,
            down: projector.linear("mm.2", inner, hidden)?,
            merge_up: projector.linear("mm.merger.fc1", merge_hidden, inner * merge * merge)?,
            merge_down: projector.linear("mm.merger.fc2", settings.output, merge_hidden)?,
            common,
            patches,
            vit,
            axis,
            merge,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.merge_down.rows
    }

    /// The rows of an image.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let m = self.merge;
        let (width, height) = smart_size(image.width(), image.height(), patch * m);
        let resized = resize::resize_torch(image, width, height, Filter::Bicubic);
        let planes = resize::normalize(&resized, self.common.mean, self.common.std);
        let mut x = self.patches.apply(projector, &planes, width, height);
        drop(planes);
        let (across, down) = (width / patch, height / patch);
        let rope = angles(across, down, self.axis);
        let pass = Pass {
            rope: Some(&rope),
            rope_parts: 2,
            rope_span: Some(self.axis..3 * self.axis),
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        // The patches in squares of 2 by 2, so that the network of each
        // patch puts its rows where the merger reads them.
        let d = self.vit.width;
        let x = merge_patches(&x, d, across, down, m);
        let n = x.len() / d;
        let (hidden, inner) = (self.up.rows, self.down.rows);
        let mut merged = vec![0.0f32; n * inner];
        let mut middle = vec![0.0f32; NETWORK_ROWS * hidden];
        for (rows, out) in x
            .chunks(NETWORK_ROWS * d)
            .zip(merged.chunks_mut(NETWORK_ROWS * inner))
        {
            let middle = &mut middle[..rows.len() / d * hidden];
            vit::multiply(projector, rows, d, &mut [(&self.up, &mut *middle)]);
            middle
                .iter_mut()
                .for_each(|value| *value = gelu_exact(*value));
            vit::multiply(projector, middle, hidden, &mut [(&self.down, out)]);
        }
        drop(x);
        let cols = inner * m * m;
        let count = merged.len() / cols;
        let merge_hidden = self.merge_up.rows;
        let mut hidden_rows = vec![0.0f32; count * merge_hidden];
        vit::multiply(
            projector,
            &merged,
            cols,
            &mut [(&self.merge_up, &mut hidden_rows)],
        );
        drop(merged);
        hidden_rows
            .iter_mut()
            .for_each(|value| *value = gelu_exact(*value));
        let mut rows = vec![0.0f32; count * self.width()];
        vit::multiply(
            projector,
            &hidden_rows,
            merge_hidden,
            &mut [(&self.merge_down, &mut rows)],
        );
        Ok(Arc::new(Media::new(
            rows,
            self.width(),
            Layout::Line,
            media_id(projector, image),
        )?))
    }
}

/// The size MiniMax-M3's processor resizes an image to, as its
/// `smart_resize` computes it in double precision: each side the nearest
/// whole multiple of `factor`, halves to even, then scaled down within
/// [`MAX_PIXELS`] or up to [`MIN_PIXELS`]. A side is at least one multiple,
/// where the model's code refuses images more than 200 times as long as
/// they are wide.
fn smart_size(width: usize, height: usize, factor: usize) -> (usize, usize) {
    let f = factor as f64;
    let (w, h) = (width as f64, height as f64);
    let round = |x: f64| (x / f).round_ties_even() as usize * factor;
    let (mut w_bar, mut h_bar) = (factor.max(round(w)), factor.max(round(h)));
    if w_bar * h_bar > MAX_PIXELS {
        let beta = (h * w / MAX_PIXELS as f64).sqrt();
        h_bar = (h / beta / f).floor() as usize * factor;
        w_bar = (w / beta / f).floor() as usize * factor;
    } else if w_bar * h_bar < MIN_PIXELS {
        let beta = (MIN_PIXELS as f64 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() as usize * factor;
        w_bar = (w * beta / f).ceil() as usize * factor;
    }
    (w_bar.max(factor), h_bar.max(factor))
}

/// The angles of each patch's rope over the line's and the column's
/// dimensions of a head, `axis` of each: the line's pairs, then the
/// column's, each in NEOX's layout, as ggml computes them in single
/// precision.
fn angles(across: usize, down: usize, axis: usize) -> Vec<f32> {
    let pairs = axis / 2;
    let step = ROPE_BASE.powf(-2.0 / axis as f32);
    let mut out = Vec::with_capacity(across * down * 2 * axis);
    for index in 0..across * down {
        for position in [(index / across) as f32, (index % across) as f32] {
            let mut theta = position;
            for _ in 0..pairs {
                out.push(theta.cos());
                out.push(theta.sin());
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
    fn images_are_sized_as_minimax_m3_sizes_them() {
        // 640 by 488: 22.86 and 17.43 squares of 28 round to 23 and 17.
        assert_eq!(smart_size(640, 488, 28), (644, 476));
        // A large photo shrinks within 672 by 672 pixels.
        let (w, h) = smart_size(4000, 3000, 28);
        assert!(
            w * h <= MAX_PIXELS && w % 28 == 0 && h % 28 == 0,
            "{w} by {h}"
        );
        assert_eq!((w, h), (756, 560));
        // A small one grows to 3,136 pixels at least.
        let (w, h) = smart_size(30, 30, 28);
        assert!(w * h >= MIN_PIXELS, "{w} by {h}");
        // 14 is half of 28: it rounds to even, none, then one.
        assert_eq!(smart_size(14, 1000, 28).0, 28);
    }
}
