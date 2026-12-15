//! Step3-VL's encoder of images (`step3vl`), as StepFun's code runs it and
//! llama.cpp's `mtmd` ports it.
//!
//! The image is prepared as Step3-VL's processor prepares it. A very thin
//! one is padded to a square with black, and one longer than 3,024 pixels
//! is shrunk with Pillow's bilinear filter. The whole of it is then
//! stretched to 728 pixels square for the overview. One longer than 728
//! pixels, or one more than half again as long as it is wide, is also cut
//! into windows: squares of 504 pixels, or of its short side where it is
//! very long or small. The image is stretched to whole windows first, and
//! each window to 504 pixels. The stretches to 728 and 504 are torchvision's
//! antialiased bilinear filter on the normalized floats, as the processor
//! runs it. llama.cpp's port uses the plain bilinear filter there, which
//! differs where an image shrinks.
//!
//! Each square goes through a ViT with learned positions, resized to its
//! patches with the plain bilinear filter, and a 2D rope: the column turns
//! the first half of each head and the line the second, the numbers of a
//! pair next to each other. Its blocks have layer scale and quick GELU, as
//! the model was trained, whatever the file says. Two convolutions of 3 by
//! 3 with a step of 2 then shrink each side by 4, and a map takes the rows
//! to the language model's width. The windows come first, line by line,
//! each between `<patch_start>` and `<patch_end>` with `<patch_newline>`
//! between lines, and then the overview between `<im_start>` and
//! `<im_end>`.
//!
//! llama.cpp's port resizes the positions with its antialiased filter. That
//! smooths them as they shrink from 52 to a window's 36 patches a side, and
//! moves the windows' rows.
//!
//! Three namings of the tensors are published. llama.cpp's converter writes
//! `mm.0` and `mm.1` for the convolutions and `mm.model.fc` for the last map.
//! An older conversion writes `v.downsample.0` and `v.downsample.1` and
//! `mm.0`, another `mm.0` to `mm.2`. All three are read.

use std::sync::Arc;

use super::pixtral::two_axis_angles;
use super::resize::{self, Filter};
use super::vision::{
    Common, Conv, PatchEmbedding, bilinear_positions, convolve, media_id, read_row,
};
use super::vit::{self, Activation, Pass, Vit};
use super::{Kind, Piece, Projector};
use crate::error::{Error, Result};
use crate::image::Image;
use crate::model::{Layout, Linear, Media, hash_bytes};

/// The side of a window, in pixels, after it is stretched.
const WINDOW: usize = 504;

/// The longest side an image keeps, where the file does not say.
const LONGEST: usize = 3024;

/// The base of the rope's frequencies.
const ROPE_BASE: f32 = 10000.0;

/// Step3-VL's encoder of images.
pub(crate) struct Step3 {
    common: Common,
    vit: Vit,
    patches: PatchEmbedding,
    /// The learned positions, a square of `side` by `side`.
    positions: Vec<f32>,
    side: usize,
    shrink: [Conv; 2],
    projection: Linear,
    longest: usize,
}

impl Step3 {
    pub fn bind(projector: &Projector) -> Result<Step3> {
        let settings = projector
            .settings(Kind::Image)
            .expect("checked by the caller");
        let common = Common::read(projector)?;
        let width = settings.width;
        // Quick GELU, as the model's code computes it. An early conversion
        // sets `use_gelu`, which would make it GELU with tanh.
        let vit = Vit::bind(
            projector,
            settings.layers,
            width,
            settings.n_ff,
            settings.heads,
            settings.eps,
            Activation::GeluQuick,
        )?;
        if vit.head_dim % 4 != 0 {
            return Err(Error::format("the encoder's heads do not split into four"));
        }
        let patches = PatchEmbedding::bind(projector, width, common.patch_size)?;
        let file = projector.gguf();
        let count = file
            .tensor("v.position_embd.weight")
            .map(|tensor| tensor.rows())
            .ok_or_else(|| Error::format("missing tensor: v.position_embd.weight"))?;
        let side = (count as f64).sqrt() as usize;
        if side == 0 || side * side != count {
            return Err(Error::format(
                "the positions of the patches are not a square",
            ));
        }
        let matrix = vit::matrix_of(projector, "v.position_embd.weight", count)?.matrix;
        if matrix.cols != width {
            return Err(Error::format(
                "the positions of the patches have another width",
            ));
        }
        let mut positions = vec![0.0f32; count * width];
        for (index, row) in positions.chunks_mut(width).enumerate() {
            read_row(file.mapping(), &matrix, index, row);
        }
        let (first, second, last) = match () {
            _ if file.tensor("v.downsample.0.weight").is_some() => {
                ("v.downsample.0", "v.downsample.1", "mm.0")
            }
            _ if file.tensor("mm.model.fc.weight").is_some() => ("mm.0", "mm.1", "mm.model.fc"),
            _ => ("mm.0", "mm.1", "mm.2"),
        };
        let shrink = [
            Conv::bind(projector, first, 3)?,
            Conv::bind(projector, second, 3)?,
        ];
        if shrink[0].inputs != width || shrink[1].inputs != shrink[0].kernels.rows {
            return Err(Error::format("the convolutions do not chain"));
        }
        let projection = projector.linear(last, settings.output, shrink[1].kernels.rows)?;
        let longest = file
            .get_usize("clip.vision.preproc_image_size")
            .filter(|&longest| longest > 0)
            .unwrap_or(LONGEST);
        if common.image_size % common.patch_size != 0 || WINDOW % common.patch_size != 0 {
            return Err(Error::format("the squares are not whole patches"));
        }
        Ok(Step3 {
            common,
            vit,
            patches,
            positions,
            side,
            shrink,
            projection,
            longest,
        })
    }

    /// The width of the rows it makes.
    pub fn width(&self) -> usize {
        self.projection.rows
    }

    /// The pieces of an image: its windows where it has any, line by line,
    /// and then the overview.
    pub fn encode(&self, projector: &Projector, image: &Image) -> Result<Vec<Piece>> {
        let id = media_id(projector, image);
        let markup = |text: &str| Piece::Markup(text.to_string());
        let padded;
        let image = match square_pad(image) {
            Some(square) => {
                padded = square;
                &padded
            }
            None => image,
        };
        let shrunk;
        let (w, h) = (image.width(), image.height());
        let image = match w.max(h) > self.longest {
            true => {
                let scale = self.longest as f64 / w.max(h) as f64;
                let (new_w, new_h) = ((w as f64 * scale) as usize, (h as f64 * scale) as usize);
                shrunk = resize::resize(image, new_w.max(1), new_h.max(1), Filter::Bilinear);
                &shrunk
            }
            false => image,
        };
        let (w, h) = (image.width(), image.height());
        let mut pieces = Vec::new();
        let window = window_size(w.max(h), w.min(h), self.common.image_size);
        if window > 0 {
            let (crop_w, crop_h) = (crop_extent(w, window), crop_extent(h, window));
            let stretched;
            let source = match (crop_w, crop_h) == (w, h) {
                true => image,
                false => {
                    stretched = resize::resize(image, crop_w, crop_h, Filter::Bilinear);
                    &stretched
                }
            };
            let (across, down) = (starts(crop_w, window), starts(crop_h, window));
            for (line, &y) in down.iter().enumerate() {
                if line > 0 {
                    pieces.push(markup("<patch_newline>"));
                }
                for (column, &x) in across.iter().enumerate() {
                    let part = crop_padded(source, x, y, window);
                    let index = 1 + line * across.len() + column;
                    pieces.push(markup("<patch_start>"));
                    pieces.push(Piece::Media(
                        self.square(projector, &part, WINDOW, id, index)?,
                    ));
                    pieces.push(markup("<patch_end>"));
                }
            }
        }
        pieces.push(markup("<im_start>"));
        let size = self.common.image_size;
        pieces.push(Piece::Media(self.square(projector, image, size, id, 0)?));
        pieces.push(markup("<im_end>"));
        Ok(pieces)
    }

    /// The rows of `image` stretched to a square of `size` pixels.
    fn square(
        &self,
        projector: &Projector,
        image: &Image,
        size: usize,
        id: u64,
        index: usize,
    ) -> Result<Arc<Media>> {
        let planes = stretch(
            &resize::normalize(image, self.common.mean, self.common.std),
            (image.width(), image.height()),
            size,
        );
        let mut x = self.patches.apply(projector, &planes, size, size);
        drop(planes);
        let d = self.vit.width;
        let side = size / self.common.patch_size;
        vit::add(
            &mut x,
            &bilinear_positions(&self.positions, self.side, d, side, side),
        );
        let rope = two_axis_angles(side, side, self.vit.head_dim, ROPE_BASE, true);
        let pass = Pass {
            rope: Some(&rope),
            rope_pairs: true,
            ..Pass::default()
        };
        self.vit.run(projector, &mut x, &pass, |_, _| Ok(()))?;
        let (y, half) = convolve(projector, &x, (side, side), &self.shrink[0], 2, 1);
        drop(x);
        let (y, (across, down)) = convolve(projector, &y, half, &self.shrink[1], 2, 1);
        let mut rows = vec![0.0f32; across * down * self.projection.rows];
        vit::multiply(
            projector,
            &y,
            self.shrink[1].kernels.rows,
            &mut [(&self.projection, &mut rows)],
        );
        let id = hash_bytes(&[id.to_le_bytes(), (index as u64).to_le_bytes()].concat());
        Ok(Arc::new(Media::new(rows, self.width(), Layout::Line, id)?))
    }
}

/// A very thin image, under 32 pixels across and more than four times as
/// long, on a black square of its long side, at the top left. Other images
/// stay as they are.
fn square_pad(image: &Image) -> Option<Image> {
    let (w, h) = (image.width(), image.height());
    let ratio = w as f64 / h as f64;
    if w.min(h) >= 32 || (0.25..=4.0).contains(&ratio) {
        return None;
    }
    let side = w.max(h);
    let mut pixels = vec![0u8; side * side * 3];
    for (line, row) in image.pixels().chunks(w * 3).enumerate() {
        pixels[line * side * 3..][..w * 3].copy_from_slice(row);
    }
    Some(Image::new(side, side, pixels).expect("the sizes were made for the pixels"))
}

/// The side of the windows of an image of sides `long` and `short`: none
/// for one that fits the overview and is not long, its short side for one
/// that fits but is long, and 504 or its short side for a very long one.
fn window_size(long: usize, short: usize, overview: usize) -> usize {
    let ratio = long as f64 / short as f64;
    match long <= overview {
        true if ratio > 1.5 => short,
        true => 0,
        false if ratio > 4.0 => short.min(WINDOW),
        false => WINDOW,
    }
}

/// The length a side is stretched to, in whole windows: the next whole
/// number where more than a fifth of a window is left over, the last
/// otherwise. A side shorter than a window stays.
fn crop_extent(length: usize, window: usize) -> usize {
    let ratio = length as f64 / window as f64;
    if ratio < 1.0 {
        return length;
    }
    let whole = length / window;
    match ratio - whole as f64 > 0.2 {
        true => window * (whole + 1),
        false => window * whole,
    }
}

/// Where the windows along a side of `length` start: a window at a time,
/// the last moved back to end at the side.
fn starts(length: usize, window: usize) -> Vec<usize> {
    let count = match length <= window {
        true => 1,
        false => ((length - window) as f64 / window as f64 + 1.0).ceil() as usize,
    };
    let mut starts: Vec<usize> = (0..count).map(|i| i * window).collect();
    if count > 1 && starts[count - 1] + window > length {
        starts[count - 1] = length - window;
    }
    starts
}

/// The square of `side` pixels of `image` at `x` and `y`, black where it
/// reaches past the image, as Pillow's `crop` makes it.
fn crop_padded(image: &Image, x: usize, y: usize, side: usize) -> Image {
    let mut pixels = vec![0u8; side * side * 3];
    let width = side.min(image.width().saturating_sub(x));
    for line in 0..side.min(image.height().saturating_sub(y)) {
        let from = ((y + line) * image.width() + x) * 3;
        pixels[line * side * 3..][..width * 3]
            .copy_from_slice(&image.pixels()[from..from + width * 3]);
    }
    Image::new(side, side, pixels).expect("the sizes were made for the pixels")
}

/// Planes of `width` by `height` floats stretched to `size` square with
/// antialiased bilinear weights, as torchvision's `Resize` does it with
/// `antialias=True`.
fn stretch(planes: &[f32], (width, height): (usize, usize), size: usize) -> Vec<f32> {
    if (width, height) == (size, size) {
        return planes.to_vec();
    }
    planes
        .chunks(width * height)
        .flat_map(|plane| {
            resize::resize_floats(plane, (width, height), 1, (size, size), Filter::Bilinear)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_are_cut_into_windows_as_step3_vl_cuts_them() {
        // A photo that fits the overview has no windows; a long one has
        // windows of its short side; a large one has windows of 504.
        assert_eq!(window_size(640, 488, 728), 0);
        assert_eq!(window_size(700, 350, 728), 350);
        assert_eq!(window_size(1092, 896, 728), 504);
        assert_eq!(window_size(3024, 500, 728), 500);
        // 1092 is 2.17 windows: 2. 896 is 1.78: 2.
        assert_eq!(
            (crop_extent(1092, 504), crop_extent(896, 504)),
            (1008, 1008)
        );
        // 1300 is 2.58 windows: 3. A side under a window stays.
        assert_eq!((crop_extent(1300, 504), crop_extent(400, 504)), (1512, 400));
        assert_eq!(starts(1008, 504), vec![0, 504]);
        assert_eq!(starts(400, 504), vec![0]);
        assert_eq!(starts(1100, 504), vec![0, 504, 596]);
    }

    #[test]
    fn thin_images_are_padded_to_squares_at_the_top_left() {
        let image = Image::new(2, 30, vec![200; 2 * 30 * 3]).unwrap();
        let square = square_pad(&image).unwrap();
        assert_eq!((square.width(), square.height()), (30, 30));
        assert_eq!(
            &square.pixels()[..9],
            &[200, 200, 200, 200, 200, 200, 0, 0, 0]
        );
        assert!(square_pad(&Image::new(40, 30, vec![0; 40 * 30 * 3]).unwrap()).is_none());
    }

    #[test]
    fn windows_past_the_image_are_black() {
        let image = Image::new(3, 2, (1..=18).collect()).unwrap();
        let part = crop_padded(&image, 1, 0, 3);
        assert_eq!(&part.pixels()[..9], &[4, 5, 6, 7, 8, 9, 0, 0, 0]);
        assert_eq!(&part.pixels()[18..], &[0; 9]);
    }
}
