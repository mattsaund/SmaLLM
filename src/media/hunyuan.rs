//! HunyuanOCR's encoder of images (`hunyuanvl`), as Tencent's own code runs
//! it.
//!
//! The image keeps its shape, resized with Pillow's bicubic filter so that
//! its sides are whole squares of 2 by 2 patches of 16 pixels, with 512 by
//! 512 to 2,048 by 2,048 pixels in all. A convolution makes each patch a
//! row, and the learned positions, a table of 128 by 128, are resized to
//! the patches and added. The blocks are a ViT with layer norms and an
//! exact GELU.
//!
//! The rows are normalized (an RMS norm), squares of 2 by 2 are merged by a
//! convolution, and after an exact GELU a convolution of 1 by 1 widens them.
//! Each line of merged squares ends in a learned newline row, and all are
//! mapped to the language model's width. A learned row goes before them and
//! another after, and all of them are normalized again. The language model
//! places the rows between by their column and line (`Layout::Framed`).
//!
//! The table of positions is resized bilinearly with a scale of the side
//! plus a tenth over the table's, as Tencent's code passes it to
//! `F.interpolate` (DINO's way of keeping the size whole), and llama.cpp
//! follows it there. It departs in two places, and this follows Tencent's
//! code: the image is resized with a bicubic filter, where the file's
//! settings name Lanczos, which Tencent's code never used, and the GELUs
//! are exact.
//!
//! The rows meet the Q8_0 maps as floats, as every encoder's do
//! ([`vit::multiply`]). Rounded to 8 bits, as llama.cpp rounds them, they
//! end 0.9992 from what Tencent's code computes in double precision, some
//! rows of a photo at 0.92. As floats they match it to 1.000000.
//!
//! Hy4's encoder (`hy_v4_flash`) is the same up to the convolution of 1 by
//! 1, which gives the language model's width. The newline rows end the
//! lines, and there is no map, no row before or after and no last norm.
//! Its image is resized with torchvision's bicubic filter, as transformers'
//! processor for it resizes, and its rows take their line and column in the
//! grid of merged squares and newlines (`Layout::Grid`). The GELU of its
//! blocks is the tanh form, as llama.cpp takes it: the checkpoint's vision
//! settings say it was trained with `bias_activation_fusion`, and Megatron's
//! fused bias and GELU is the tanh form. The merger's GELU is not fused and
//! is exact. transformers' port takes the exact one in both.

use std::sync::Arc;

use super::convolve::Conv;
use super::resize::{self, Filter};
use super::vision::{Common, PatchEmbedding, convolve, media_id, read_row};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media};

/// The epsilon of the projector's RMS norms.
const EPS: f32 = 1e-5;

/// HunyuanOCR's encoder of images.
pub(crate) struct HunyuanOcr {
    common: Common,
    patches: PatchEmbedding,
    /// The learned positions, `side` by `side`, in the file.
    positions: Linear,
    side: usize,
    vit: Vit,
    merge: usize,
    min_pixels: usize,
    max_pixels: usize,
    /// The projector: a norm, a convolution of the squares, a convolution of
    /// 1 by 1, a newline row, and in HunyuanOCR's, a map, the rows before
    /// and after, and a norm.
    pre_norm: Vec<f32>,
    squares: Conv,
    widen: Conv,
    newline: Vec<f32>,
    frame: Option<Frame>,
}

/// What HunyuanOCR's projector has after the newlines, which Hy4's has not.
struct Frame {
    map: Linear,
    begin: Vec<f32>,
    end: Vec<f32>,
    post_norm: Vec<f32>,
}

impl HunyuanOcr {
    pub fn bind(projector: &Projector) -> Result<HunyuanOcr> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        // The image is sized from its own sides, so a file may give no size.
        let common = Common::read_unsized(projector)?;
        let file = projector.gguf();
        let width = settings.width;
        let ocr = settings.projector != "hy_v4_flash";
        let vit = Vit::bind(
            projector,
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            match ocr {
                true => Activation::GeluErf,
                false => Activation::Gelu,
            },
        )?;
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let count = file
            .tensor("v.position_embd.weight")
            .map(|tensor| tensor.n_elements() / width.max(1))
            .ok_or_else(|| Error::format("missing tensor: v.position_embd.weight"))?;
        let side = (count as f64).sqrt() as usize;
        if side == 0 || side * side != count {
            return Err(Error::format("the positions are not a square"));
        }
        let merge = file
            .get_usize("clip.vision.spatial_merge_size")
            .unwrap_or(2);
        if !(1..=4).contains(&merge) {
            return Err(Error::format("the merge of patches is out of range"));
        }
        let pixels = |key: &str, default: usize| {
            file.get_usize(key)
                .filter(|&value| value > 0)
                .unwrap_or(default)
        };
        let squares = Conv::bind(projector, "mm.0", merge)?;
        let widen = Conv::bind(projector, "mm.2", 1)?;
        if squares.inputs != width || widen.inputs != squares.kernels.rows {
            return Err(Error::format("the projector's convolutions do not chain"));
        }
        let wide = widen.kernels.rows;
        let frame = match ocr {
            true => {
                let output = file
                    .tensor("mm.model.fc.weight")
                    .map(|tensor| tensor.rows())
                    .ok_or_else(|| Error::format("missing tensor: mm.model.fc.weight"))?;
                Some(Frame {
                    map: projector.linear("mm.model.fc", output, wide)?,
                    begin: projector.vector("mm.image_begin", output)?,
                    end: projector.vector("mm.image_end", output)?,
                    post_norm: projector.vector("mm.post_norm.weight", output)?,
                })
            }
            false => None,
        };
        Ok(HunyuanOcr {
            positions: vit::matrix_of(projector, "v.position_embd.weight", count)?,
            side,
            merge,
            min_pixels: pixels("clip.vision.image_min_pixels", 512 * 512),
            max_pixels: pixels("clip.vision.image_max_pixels", 2048 * 2048),
            pre_norm: projector.vector("mm.pre_norm.weight", width)?,
            squares,
            widen,
            newline: projector.vector("v.image_newline", wide)?,
            frame,
            common,
            patches,
            vit,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        match &self.frame {
            Some(frame) => frame.map.rows,
            None => self.widen.kernels.rows,
        }
    }

    /// The learned positions for `across` by `down` patches: the table
    /// resized bilinearly, with the scale of `F.interpolate(scale_factor =
    /// (n + 0.1) / side)` on each side and without smoothing, in single
    /// precision as PyTorch resizes it. Two lines of the table are read from
    /// the file at a time.
    fn positions(&self, projector: &Projector, across: usize, down: usize) -> Vec<f32> {
        let (side, d) = (self.side, self.vit.width);
        // The two places and the weight of the second, for each place of an
        // axis of `count`.
        let taps = |count: usize| -> Vec<(usize, usize, f32)> {
            let scale = (side as f64 / (count as f64 + 0.1)) as f32;
            (0..count)
                .map(|i| {
                    let x = ((i as f32 + 0.5) * scale - 0.5).max(0.0);
                    let first = (x as usize).min(side - 1);
                    let next = (first + 1).min(side - 1);
                    (first, next, (x - first as f32).clamp(0.0, 1.0))
                })
                .collect()
        };
        let (lines, columns) = (taps(down), taps(across));
        let map = projector.gguf().mapping();
        let read_line = |line: usize, out: &mut Vec<f32>| {
            out.resize(side * d, 0.0);
            for (column, row) in out.chunks_mut(d).enumerate() {
                read_row(map, &self.positions.matrix, line * side + column, row);
            }
        };
        let (mut upper, mut lower) = (Vec::new(), Vec::new());
        let mut held = (usize::MAX, usize::MAX);
        let mut out = vec![0.0f32; across * down * d];
        for (y, &(h0, h1, dh)) in lines.iter().enumerate() {
            if held != (h0, h1) {
                read_line(h0, &mut upper);
                read_line(h1, &mut lower);
                held = (h0, h1);
            }
            for (x, &(w0, w1, dw)) in columns.iter().enumerate() {
                let row = &mut out[(y * across + x) * d..][..d];
                let (a, b) = (&upper[w0 * d..][..d], &upper[w1 * d..][..d]);
                let (c, e) = (&lower[w0 * d..][..d], &lower[w1 * d..][..d]);
                for (i, value) in row.iter_mut().enumerate() {
                    let top = a[i] * (1.0 - dw) + b[i] * dw;
                    let bottom = c[i] * (1.0 - dw) + e[i] * dw;
                    *value = top * (1.0 - dh) + bottom * dh;
                }
            }
        }
        out
    }

    /// The rows of an image: the row before, the merged squares line by
    /// line with a newline after each line, and the row after.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Arc<Media>> {
        let patch = self.common.patch_size;
        let factor = patch * self.merge;
        let (width, height) = resize::smart_size(
            image.width(),
            image.height(),
            factor,
            self.min_pixels,
            self.max_pixels,
        )?;
        let resized = match self.frame {
            Some(_) => resize::resize(projector.pool(), image, width, height, Filter::Bicubic),
            None => resize::resize_torch(projector.pool(), image, width, height, Filter::Bicubic),
        };
        let planes = resize::normalize(&resized, self.common.mean, self.common.std);
        drop(resized);
        let (across, down) = (width / patch, height / patch);
        let mut x = self.patches.apply(projector, &planes, width, height);
        drop(planes);
        vit::add(&mut x, &self.positions(projector, across, down));
        self.vit
            .run(projector, &mut x, &Pass::default(), |_, _| Ok(()))?;
        for row in x.chunks_mut(self.vit.width) {
            vit::rms_norm(row, &self.pre_norm, EPS);
        }
        // Squares of patches merged, then widened, with an exact GELU
        // between.
        let (mut merged, (columns, lines)) =
            convolve(projector, &x, (across, down), &self.squares, self.merge, 0);
        drop(x);
        vit::activate(projector, Activation::GeluErf, &mut merged);
        let (wide, _) = convolve(projector, &merged, (columns, lines), &self.widen, 1, 0);
        drop(merged);
        // Each line of squares ends in the newline row.
        let channels = self.widen.kernels.rows;
        let mut lined = Vec::with_capacity((columns + 1) * lines * channels);
        for line in wide.chunks(columns * channels) {
            lined.extend_from_slice(line);
            lined.extend_from_slice(&self.newline);
        }
        drop(wide);
        let id = media_id(projector, image);
        let Some(frame) = &self.frame else {
            // Hy4's rows are the lines and their newlines.
            let layout = Layout::Grid {
                width: columns + 1,
                height: lines,
            };
            return Ok(Arc::new(Media::new(lined, channels, layout, id)?));
        };
        let d = frame.map.rows;
        let inner = (columns + 1) * lines;
        let mut rows = vec![0.0f32; (inner + 2) * d];
        vit::multiply(
            projector,
            &lined,
            channels,
            &mut [(&frame.map, &mut rows[d..(inner + 1) * d])],
        );
        rows[..d].copy_from_slice(&frame.begin);
        rows[(inner + 1) * d..].copy_from_slice(&frame.end);
        for row in rows.chunks_mut(d) {
            vit::rms_norm(row, &frame.post_norm, EPS);
        }
        let layout = Layout::Framed {
            width: columns + 1,
            height: lines,
        };
        let media = Media::new(rows, d, layout, id)?;
        Ok(Arc::new(media))
    }
}
