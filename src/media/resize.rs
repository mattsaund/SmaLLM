//! Images made the size an encoder reads, as llama.cpp's `mtmd` makes them.
//!
//! Resizing is Pillow's: each output pixel is a weighted sum of the input
//! pixels near its center, with a filter that widens when the image
//! shrinks, so that nothing aliases. Rows are resized first, then columns,
//! each in fixed point with 22 bits after the point, and rounded to bytes
//! in between, as Pillow and `mtmd` do it. An image that has to keep its
//! shape is resized to fit and padded around.
//!
//! [`resize_torch`] is torchvision's resize, which `mtmd` follows for the
//! models trained with it (LFM2-VL): the same, but for weights rounded to 16
//! bits, with as many bits after the point as the largest weight leaves.

use crate::image::Image;

/// The filter of a resize.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Filter {
    /// Linear, a pixel either side.
    Bilinear,
    /// Cubic, with Pillow's `a = -0.5`, two pixels either side.
    Bicubic,
    /// Lanczos, a sinc windowed by a sinc three times as wide, three pixels
    /// either side.
    Lanczos,
}

impl Filter {
    /// How far the filter reaches, in input pixels at full scale.
    fn support(self) -> f64 {
        match self {
            Filter::Bilinear => 1.0,
            Filter::Bicubic => 2.0,
            Filter::Lanczos => 3.0,
        }
    }

    /// The filter's weight at distance `x` from a pixel's center.
    fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            Filter::Bilinear => (1.0 - x).max(0.0),
            Filter::Bicubic => {
                let a = -0.5;
                if x < 1.0 {
                    ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * a
                } else {
                    0.0
                }
            }
            Filter::Lanczos if x < 3.0 => sinc(x) * sinc(x / 3.0),
            Filter::Lanczos => 0.0,
        }
    }
}

/// `sin(pi x) / (pi x)`, and 1 at 0.
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let angle = x * std::f64::consts::PI;
    angle.sin() / angle
}

/// Bits after the point of the weights.
const PRECISION: u32 = 22;

/// The weights of a resize along one side: for each output pixel, the first
/// input pixel it reads and its weights, in fixed point.
struct Weights {
    first: Vec<usize>,
    count: Vec<usize>,
    /// `width` weights for each output pixel.
    weights: Vec<i32>,
    width: usize,
}

impl Weights {
    /// The weights of a resize from `input` to `output` pixels, as Pillow
    /// computes them, or torchvision where `torch` is set.
    fn new(input: usize, output: usize, filter: Filter, torch: bool) -> Weights {
        let scale = input as f64 / output as f64;
        let filter_scale = scale.max(1.0);
        let support = filter.support() * filter_scale;
        // Pillow multiplies by the inverse, which rounds unlike a division.
        let inverse = 1.0 / filter_scale;
        let width = support.ceil() as usize * 2 + 1;
        let mut out = Weights {
            first: Vec::with_capacity(output),
            count: Vec::with_capacity(output),
            weights: vec![0; output * width],
            width,
        };
        let mut row = vec![0f64; width];
        let mut all = vec![0f64; output * width];
        for x in 0..output {
            let center = (x as f64 + 0.5) * scale;
            // Truncated toward zero, as C casts.
            let min = ((center - support + 0.5) as i64).max(0) as usize;
            let max = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let count = max.saturating_sub(min);
            let mut total = 0.0;
            row.fill(0.0);
            for (k, weight) in row.iter_mut().enumerate().take(count) {
                *weight = filter.weight((k as f64 + min as f64 - center + 0.5) * inverse);
                total += *weight;
            }
            if total != 0.0 {
                row.iter_mut().for_each(|weight| *weight /= total);
            }
            all[x * width..(x + 1) * width].copy_from_slice(&row);
            out.first.push(min);
            out.count.push(count);
        }
        // torchvision rounds to 16 bits, with as many after the point as the
        // largest weight of the whole resize leaves, and the passes below
        // then give what its own do.
        let mut precision = PRECISION;
        if torch {
            let largest = all.iter().copied().fold(f64::MIN, f64::max);
            precision = (0..PRECISION)
                .find(|&bits| (0.5 + largest * f64::from(1u32 << (bits + 1))) as i64 >= 1 << 15)
                .unwrap_or(PRECISION);
        }
        let one = f64::from(1u32 << precision);
        for (slot, weight) in out.weights.iter_mut().zip(&all) {
            // Pillow adds a half away from zero and truncates.
            let half = if *weight < 0.0 { -0.5 } else { 0.5 };
            *slot = ((weight * one + half) as i32) << (PRECISION - precision);
        }
        out
    }
}

/// A byte of a fixed-point sum, clamped.
fn to_byte(sum: i32) -> u8 {
    (sum >> PRECISION).clamp(0, 255) as u8
}

/// The size an image is resized to: its shape kept, each side whole
/// multiples of `factor`, and between `min` and `max` pixels in all, as
/// llama.cpp's `calc_size_preserved_ratio` computes it in single precision.
/// Halves round to even where `even` is set, as Python rounds, and away
/// from zero otherwise, as C rounds.
pub(crate) fn kept_shape(
    width: usize,
    height: usize,
    factor: usize,
    min: usize,
    max: usize,
    even: bool,
) -> (usize, usize) {
    let f = factor as f32;
    let round = |x: f32| {
        let q = x / f;
        (if even { q.round_ties_even() } else { q.round() }) as usize * factor
    };
    let (w, h) = (width as f32, height as f32);
    let (w_bar, h_bar) = (factor.max(round(w)), factor.max(round(h)));
    limited(w, h, factor, (w_bar, h_bar), min, max)
}

/// [`kept_shape`] for an image scaled so that its longer side is `edge`,
/// each side rounded up to whole multiples of `factor`, as
/// `calc_size_preserved_ratio` does when it is given the longest edge.
pub(crate) fn edge_shape(
    width: usize,
    height: usize,
    factor: usize,
    edge: usize,
    min: usize,
    max: usize,
) -> (usize, usize) {
    let f = factor as f32;
    let ceil = |x: f32| ((x / f).ceil() as usize) * factor;
    let (w, h) = (width as f32, height as f32);
    let scale = (edge as f32 / w).min(edge as f32 / h);
    limited(w, h, factor, (ceil(w * scale), ceil(h * scale)), min, max)
}

/// The sides `bars` of an image of `w` by `h`, brought back between `min`
/// and `max` pixels where they fall outside, as `calc_size_preserved_ratio`
/// does last.
fn limited(
    w: f32,
    h: f32,
    factor: usize,
    (mut w_bar, mut h_bar): (usize, usize),
    min: usize,
    max: usize,
) -> (usize, usize) {
    let f = factor as f32;
    let ceil = |x: f32| ((x / f).ceil() as usize) * factor;
    let floor = |x: f32| ((x / f).floor() as usize) * factor;
    if max > 0 && h_bar * w_bar > max {
        let beta = (h * w / max as f32).sqrt();
        h_bar = factor.max(floor(h / beta));
        w_bar = factor.max(floor(w / beta));
    } else if min > 0 && h_bar * w_bar < min {
        let beta = (min as f32 / (h * w)).sqrt();
        h_bar = ceil(h * beta);
        w_bar = ceil(w * beta);
    }
    (w_bar, h_bar)
}

/// Of `candidates`, sizes in pixels, the one that an image of `width` by
/// `height` fitted into keeps the most of, and then wastes the least of, as
/// llama.cpp's `select_best_resolution` picks it in single precision. The
/// first candidate where there are none better.
pub(crate) fn best_resolution(
    width: usize,
    height: usize,
    candidates: &[(usize, usize)],
) -> (usize, usize) {
    let mut best = candidates.first().copied().unwrap_or((width, height));
    let (mut most_kept, mut least_wasted) = (0, usize::MAX);
    for &(cw, ch) in candidates {
        let scale = (cw as f32 / width as f32).min(ch as f32 / height as f32);
        let tw = (width as f32 * scale) as usize;
        let th = (height as f32 * scale) as usize;
        let kept = (tw * th).min(width * height);
        let wasted = (cw * ch).saturating_sub(kept);
        if kept > most_kept || (kept == most_kept && wasted < least_wasted) {
            (best, most_kept, least_wasted) = ((cw, ch), kept, wasted);
        }
    }
    best
}

/// `image` resized to `width` by `height` with `filter`: across, then down.
pub(crate) fn resize(image: &Image, width: usize, height: usize, filter: Filter) -> Image {
    resize_with(image, width, height, filter, false)
}

/// [`resize`] as torchvision does it, with weights of 16 bits.
pub(crate) fn resize_torch(image: &Image, width: usize, height: usize, filter: Filter) -> Image {
    resize_with(image, width, height, filter, true)
}

/// [`resize`], with torchvision's weights where `torch` is set.
fn resize_with(image: &Image, width: usize, height: usize, filter: Filter, torch: bool) -> Image {
    let (in_width, in_height) = (image.width(), image.height());
    if (width, height) == (in_width, in_height) {
        return image.clone();
    }
    let mut pixels = image.pixels().to_vec();
    let mut current = in_width;
    if width != in_width {
        let weights = Weights::new(in_width, width, filter, torch);
        let mut out = vec![0u8; width * in_height * 3];
        for y in 0..in_height {
            let row = &pixels[y * in_width * 3..(y + 1) * in_width * 3];
            for x in 0..width {
                let (first, count) = (weights.first[x], weights.count[x]);
                let k = &weights.weights[x * weights.width..];
                let mut sums = [1i32 << (PRECISION - 1); 3];
                for (i, &weight) in k[..count].iter().enumerate() {
                    let pixel = &row[(first + i) * 3..(first + i) * 3 + 3];
                    for (sum, &value) in sums.iter_mut().zip(pixel) {
                        *sum = sum.wrapping_add(i32::from(value).wrapping_mul(weight));
                    }
                }
                let at = (y * width + x) * 3;
                for (channel, sum) in sums.into_iter().enumerate() {
                    out[at + channel] = to_byte(sum);
                }
            }
        }
        pixels = out;
        current = width;
    }
    if height != in_height {
        let weights = Weights::new(in_height, height, filter, torch);
        let row_len = current * 3;
        let mut out = vec![0u8; row_len * height];
        let mut sums = vec![0i32; row_len];
        for y in 0..height {
            let (first, count) = (weights.first[y], weights.count[y]);
            let k = &weights.weights[y * weights.width..];
            sums.fill(1 << (PRECISION - 1));
            for (i, &weight) in k[..count].iter().enumerate() {
                let row = &pixels[(first + i) * row_len..(first + i + 1) * row_len];
                for (sum, &value) in sums.iter_mut().zip(row) {
                    *sum = sum.wrapping_add(i32::from(value).wrapping_mul(weight));
                }
            }
            let out_row = &mut out[y * row_len..(y + 1) * row_len];
            for (byte, &sum) in out_row.iter_mut().zip(&sums) {
                *byte = to_byte(sum);
            }
        }
        pixels = out;
    }
    Image::new(width, height, pixels).expect("the sizes were made for the pixels")
}

/// `image` resized to fit inside `width` by `height` with its shape kept,
/// and padded with `color` to that size, centered: `mtmd`'s padding that
/// rounds the fitted size up.
pub(crate) fn fit_and_pad(
    image: &Image,
    width: usize,
    height: usize,
    filter: Filter,
    color: [u8; 3],
) -> Image {
    if (image.width(), image.height()) == (width, height) {
        return image.clone();
    }
    // In single precision, as `mtmd` computes it.
    let scale_w = width as f32 / image.width() as f32;
    let scale_h = height as f32 / image.height() as f32;
    let scale = scale_w.min(scale_h);
    let fitted_w = ((image.width() as f32 * scale).ceil() as usize).clamp(1, width);
    let fitted_h = ((image.height() as f32 * scale).ceil() as usize).clamp(1, height);
    let fitted = resize(image, fitted_w, fitted_h, filter);
    let mut pixels: Vec<u8> = color
        .iter()
        .copied()
        .cycle()
        .take(width * height * 3)
        .collect();
    let (left, top) = ((width - fitted_w) / 2, (height - fitted_h) / 2);
    for y in 0..fitted_h {
        let from = &fitted.pixels()[y * fitted_w * 3..(y + 1) * fitted_w * 3];
        let at = ((top + y) * width + left) * 3;
        pixels[at..at + fitted_w * 3].copy_from_slice(from);
    }
    Image::new(width, height, pixels).expect("the sizes were made for the pixels")
}

/// The part of `image` of `width` by `height` pixels whose top left corner
/// is at `x` and `y`. It must lie inside the image.
pub(crate) fn crop(image: &Image, x: usize, y: usize, width: usize, height: usize) -> Image {
    let mut pixels = Vec::with_capacity(width * height * 3);
    for line in y..y + height {
        let start = (line * image.width() + x) * 3;
        pixels.extend_from_slice(&image.pixels()[start..start + width * 3]);
    }
    Image::new(width, height, pixels).expect("the part lies inside the image")
}

/// The pixels of `image` as floats an encoder reads, a plane per channel:
/// each byte over 255, less the channel's mean, over its deviation, in
/// single precision as `mtmd` computes it.
pub(crate) fn normalize(image: &Image, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let plane = image.width() * image.height();
    let mut out = vec![0.0; plane * 3];
    for (at, pixel) in image.pixels().chunks_exact(3).enumerate() {
        for channel in 0..3 {
            let value = f32::from(pixel[channel]) / 255.0;
            out[channel * plane + at] = (value - mean[channel]) / std[channel];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(width: usize, height: usize) -> Image {
        let pixels = (0..width * height)
            .flat_map(|at| {
                let (x, y) = (at % width, at / width);
                [(x * 255 / width) as u8, (y * 255 / height) as u8, 128]
            })
            .collect();
        Image::new(width, height, pixels).unwrap()
    }

    #[test]
    fn a_resize_keeps_flat_colors_and_sizes() {
        let flat = Image::new(5, 3, [10u8, 200, 30].repeat(15)).unwrap();
        for filter in [Filter::Bilinear, Filter::Bicubic, Filter::Lanczos] {
            for (w, h) in [(7, 9), (2, 2), (5, 1), (1, 3)] {
                let out = resize(&flat, w, h, filter);
                assert_eq!((out.width(), out.height()), (w, h));
                assert!(
                    out.pixels().chunks(3).all(|p| p == [10, 200, 30]),
                    "{filter:?}"
                );
            }
        }
    }

    #[test]
    fn the_weights_are_pillows() {
        // Halving a row averages pairs: Pillow's bilinear filter widens to
        // two pixels either side and weighs them 1/8, 3/8, 3/8, 1/8.
        let weights = Weights::new(8, 4, Filter::Bilinear, false);
        assert_eq!(weights.first[1], 1);
        let one = (1 << PRECISION) as f64;
        let row: Vec<f64> = weights.weights[weights.width..weights.width + 4]
            .iter()
            .map(|&w| w as f64 / one)
            .collect();
        assert_eq!(row, [0.125, 0.375, 0.375, 0.125]);
        let image = gradient(16, 8);
        let half = resize(&image, 8, 4, Filter::Bicubic);
        assert_eq!((half.width(), half.height()), (8, 4));
    }

    #[test]
    fn padding_centers_the_fitted_image() {
        let image = Image::new(4, 2, vec![255; 24]).unwrap();
        let out = fit_and_pad(&image, 4, 4, Filter::Bilinear, [0, 0, 0]);
        let rows: Vec<u8> = (0..4).map(|y| out.get(0, y)[0]).collect();
        assert_eq!(rows, [0, 255, 255, 0]);
        let planes = normalize(&out, [0.5; 3], [0.5; 3]);
        assert_eq!((planes[0], planes[4]), (-1.0, 1.0));
    }
}
