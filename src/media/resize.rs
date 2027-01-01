//! Images made the size an encoder reads, as llama.cpp's `mtmd` makes them.
//!
//! Resizing is Pillow's: each output pixel is a weighted sum of the input
//! pixels near its center, with a filter that widens when the image
//! shrinks, so that nothing aliases. Rows are resized and columns are, each
//! in fixed point with 22 bits after the point, and rounded to bytes in
//! between. An image that has to keep its shape is resized to fit and
//! padded around.
//!
//! The two passes run in the order of Pillow 13.0 (October 2026): rows
//! first, but columns first where that leaves much less to do for the rows
//! ([`down_first`]). Older versions of Pillow and llama.cpp's `mtmd` always
//! begin with the rows, which gives some bytes of such an image a few levels
//! more or less.
//!
//! [`resize_torch`] is torchvision's resize, which `mtmd` follows for the
//! models trained with it (LFM2-VL): the same, but for weights rounded to 16
//! bits, with as many bits after the point as the largest weight leaves.

use super::SharedOut;
use crate::error::{Error, Result};
use crate::image::Image;
use crate::pulse;
use crate::threads::ThreadPool;

/// Lines of an image that a thread takes at a time.
const LINES: usize = 8;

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

/// The weights of a resize along one side before they are rounded: for
/// each output, the first input it reads, how many it reads, and `width`
/// weights, as Pillow computes them in double precision. PyTorch's
/// `F.interpolate(antialias=True)` computes the same.
struct Exact {
    first: Vec<usize>,
    count: Vec<usize>,
    weights: Vec<f64>,
    width: usize,
}

impl Exact {
    /// The weights of a resize from `input` to `output` places.
    fn new(input: usize, output: usize, filter: Filter) -> Exact {
        let scale = input as f64 / output as f64;
        let filter_scale = scale.max(1.0);
        let support = filter.support() * filter_scale;
        // Pillow multiplies by the inverse, which rounds unlike a division.
        let inverse = 1.0 / filter_scale;
        let width = support.ceil() as usize * 2 + 1;
        let mut out = Exact {
            first: Vec::with_capacity(output),
            count: Vec::with_capacity(output),
            weights: vec![0.0; output * width],
            width,
        };
        for (x, row) in out.weights.chunks_mut(width).enumerate() {
            let center = (x as f64 + 0.5) * scale;
            // Truncated toward zero, as C casts.
            let min = ((center - support + 0.5) as i64).max(0) as usize;
            let max = ((center + support + 0.5) as i64).min(input as i64) as usize;
            let count = max.saturating_sub(min);
            let mut total = 0.0;
            for (k, weight) in row.iter_mut().enumerate().take(count) {
                *weight = filter.weight((k as f64 + min as f64 - center + 0.5) * inverse);
                total += *weight;
            }
            if total != 0.0 {
                row.iter_mut().for_each(|weight| *weight /= total);
            }
            out.first.push(min);
            out.count.push(count);
        }
        out
    }
}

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
        let exact = Exact::new(input, output, filter);
        let all = &exact.weights;
        let mut out = Weights {
            first: exact.first.clone(),
            count: exact.count.clone(),
            weights: vec![0; all.len()],
            width: exact.width,
        };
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
        for (slot, weight) in out.weights.iter_mut().zip(all) {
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
    match max {
        0 => (w_bar, h_bar),
        max => within((w_bar, h_bar), factor, max),
    }
}

/// `width` by `height`, whole multiples of `factor`, with the longer side cut
/// where they still have more than `max` pixels. Only a very thin image has:
/// its shorter side was raised to `factor`. llama.cpp's `limit_long_edge`.
pub(crate) fn within((width, height): (usize, usize), factor: usize, max: usize) -> (usize, usize) {
    if width * height <= max {
        return (width, height);
    }
    let cut = |short: usize| factor.max(max / short / factor * factor);
    match width > height {
        true => (cut(height), height),
        false => (width, cut(width)),
    }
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

/// The tiles across and down that Cohere's and Llama 4's processors cut an
/// image of `width` by `height` into, as `get_optimal_tiled_canvas` and
/// `get_best_fit` pick them: of the grids of at most `most` tiles, by count
/// and then by width, the first that grows the image least, or where every
/// one shrinks it, the first that shrinks it least.
pub(crate) fn grid_of_tiles(
    width: usize,
    height: usize,
    tile: usize,
    most: usize,
) -> (usize, usize) {
    let mut shrunk = (-1.0f64, (1, 1));
    let mut grown: Option<(f64, (usize, usize))> = None;
    for count in 1..=most {
        for across in (1..=count).filter(|across| count % across == 0) {
            let down = count / across;
            let scale =
                ((across * tile) as f64 / width as f64).min((down * tile) as f64 / height as f64);
            if scale < 1.0 {
                if scale > shrunk.0 {
                    shrunk = (scale, (across, down));
                }
            } else if grown.is_none_or(|(least, _)| scale < least) {
                grown = Some((scale, (across, down)));
            }
        }
    }
    grown.map_or(shrunk.1, |(_, grid)| grid)
}

/// `image` resized to `width` by `height` with `filter`, as Pillow 13 does, on the
/// threads of `pool`. Each line of a pass is made by itself, so the bytes are the same
/// with any number of them.
pub(crate) fn resize(
    pool: &ThreadPool,
    image: &Image,
    width: usize,
    height: usize,
    filter: Filter,
) -> Image {
    resize_with(pool, image, (width, height), filter, false)
}

/// [`resize`] as torchvision does it: with weights of 16 bits, and always
/// across before down.
pub(crate) fn resize_torch(
    pool: &ThreadPool,
    image: &Image,
    width: usize,
    height: usize,
    filter: Filter,
) -> Image {
    resize_with(pool, image, (width, height), filter, true)
}

/// Calls `each` with a few lines of `out` at a time, `len` values each, and the number
/// of the first of them, on the threads of `pool`.
fn in_lines<T: Send>(
    pool: &ThreadPool,
    out: &mut [T],
    len: usize,
    each: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    let count = out.len() / len.max(1);
    let at = SharedOut(out.as_mut_ptr());
    pool.ranges(count, LINES, &|lines| {
        // SAFETY: the ranges are disjoint and lie inside `out`.
        let part = unsafe { at.slice(lines.start * len, lines.len() * len) };
        each(lines.start, part);
    });
}

/// Whether Pillow 13 resizes an image of the size `from` to the size `to`
/// down before across: where it loses lines, and more than twice as many as
/// it loses columns. The pass across then has fewer lines to go over.
fn down_first(from: (usize, usize), to: (usize, usize)) -> bool {
    // An image may also grow along either side, so the losses have a sign.
    let columns = from.0 as i64 - to.0 as i64;
    let lines = from.1 as i64 - to.1 as i64;
    lines > 0 && lines > columns * 2
}

/// [`resize`], or torchvision's where `torch` is set.
fn resize_with(
    pool: &ThreadPool,
    image: &Image,
    (width, height): (usize, usize),
    filter: Filter,
    torch: bool,
) -> Image {
    let from = (image.width(), image.height());
    if (width, height) == from {
        return image.clone();
    }
    let pixels = image.pixels();
    let pixels = if !torch && down_first(from, (width, height)) {
        let short = down(pool, pixels, from, height, (filter, torch));
        across(pool, &short, (from.0, height), width, (filter, torch))
    } else {
        let narrow = across(pool, pixels, from, width, (filter, torch));
        down(pool, &narrow, (width, from.1), height, (filter, torch))
    };
    Image::new(width, height, pixels).expect("the sizes were made for the pixels")
}

/// The pass over the rows of `pixels`, an image of `in_width` by `height`:
/// each row resized to `width` pixels and rounded to bytes.
fn across(
    pool: &ThreadPool,
    pixels: &[u8],
    (in_width, height): (usize, usize),
    width: usize,
    (filter, torch): (Filter, bool),
) -> Vec<u8> {
    if width == in_width {
        return pixels.to_vec();
    }
    let weights = Weights::new(in_width, width, filter, torch);
    let mut out = vec![0u8; width * height * 3];
    in_lines(pool, &mut out, width * 3, &|first_line, out| {
        pulse::beat();
        let rows = pixels[first_line * in_width * 3..].chunks(in_width * 3);
        for (out, row) in out.chunks_mut(width * 3).zip(rows) {
            for (x, out) in out.chunks_mut(3).enumerate() {
                let (first, count) = (weights.first[x], weights.count[x]);
                let k = &weights.weights[x * weights.width..];
                let mut sums = [1i32 << (PRECISION - 1); 3];
                for (i, &weight) in k[..count].iter().enumerate() {
                    let pixel = &row[(first + i) * 3..(first + i) * 3 + 3];
                    for (sum, &value) in sums.iter_mut().zip(pixel) {
                        *sum = sum.wrapping_add(i32::from(value).wrapping_mul(weight));
                    }
                }
                for (out, sum) in out.iter_mut().zip(sums) {
                    *out = to_byte(sum);
                }
            }
        }
    });
    out
}

/// The pass over the columns of `pixels`, an image of `width` by
/// `in_height`: each column resized to `height` pixels and rounded to
/// bytes. It goes over the image row by row, as memory lies.
fn down(
    pool: &ThreadPool,
    pixels: &[u8],
    (width, in_height): (usize, usize),
    height: usize,
    (filter, torch): (Filter, bool),
) -> Vec<u8> {
    if height == in_height {
        return pixels.to_vec();
    }
    let weights = Weights::new(in_height, height, filter, torch);
    let row_len = width * 3;
    let mut out = vec![0u8; row_len * height];
    in_lines(pool, &mut out, row_len, &|first_line, out| {
        pulse::beat();
        let mut sums = vec![0i32; row_len];
        for (line, out_row) in out.chunks_mut(row_len).enumerate() {
            let y = first_line + line;
            let (first, count) = (weights.first[y], weights.count[y]);
            let k = &weights.weights[y * weights.width..];
            sums.fill(1 << (PRECISION - 1));
            for (i, &weight) in k[..count].iter().enumerate() {
                let row = &pixels[(first + i) * row_len..(first + i + 1) * row_len];
                for (sum, &value) in sums.iter_mut().zip(row) {
                    *sum = sum.wrapping_add(i32::from(value).wrapping_mul(weight));
                }
            }
            for (byte, &sum) in out_row.iter_mut().zip(&sums) {
                *byte = to_byte(sum);
            }
        }
    });
    out
}

/// The size an image of `width` by `height` is resized to, as the
/// `smart_resize` of transformers' Qwen2-VL processor finds it in double
/// precision, which HunyuanOCR's and Mage-VL's processors share: each side
/// the nearest whole multiple of `factor`, halves to even, then shrunk or
/// grown to keep its shape within `min_pixels` and `max_pixels`. An image
/// more than 200 times as wide as tall, or as tall as wide, is refused.
pub(crate) fn smart_size(
    width: usize,
    height: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    let factor = factor as f64;
    let (w, h) = (width as f64, height as f64);
    if w.max(h) / w.min(h) > 200.0 {
        return Err(Error::invalid(format!(
            "an image of {width} by {height} is too narrow"
        )));
    }
    let whole = |side: f64| (side / factor).round_ties_even() * factor;
    let (mut w_bar, mut h_bar) = (whole(w), whole(h));
    if w_bar * h_bar > max_pixels as f64 {
        let beta = (w * h / max_pixels as f64).sqrt();
        w_bar = factor.max((w / beta / factor).floor() * factor);
        h_bar = factor.max((h / beta / factor).floor() * factor);
    } else if w_bar * h_bar < min_pixels as f64 {
        let beta = (min_pixels as f64 / (w * h)).sqrt();
        w_bar = (w * beta / factor).ceil() * factor;
        h_bar = (h * beta / factor).ceil() * factor;
    }
    Ok((w_bar as usize, h_bar as usize))
}

/// `image` resized to fit inside `width` by `height` with its shape kept,
/// and padded with `color` to that size, centered: `mtmd`'s padding that
/// rounds the fitted size up.
pub(crate) fn fit_and_pad(
    pool: &ThreadPool,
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
    let fitted = resize(pool, image, fitted_w, fitted_h, filter);
    let mut pixels = color.repeat(width * height);
    let (left, top) = ((width - fitted_w) / 2, (height - fitted_h) / 2);
    for y in 0..fitted_h {
        let from = &fitted.pixels()[y * fitted_w * 3..(y + 1) * fitted_w * 3];
        let at = ((top + y) * width + left) * 3;
        pixels[at..at + fitted_w * 3].copy_from_slice(from);
    }
    Image::new(width, height, pixels).expect("the sizes were made for the pixels")
}

/// `image` resized to fit inside `width` by `height` with its shape kept,
/// and padded with `color` to that size, centered, as Pillow's
/// `ImageOps.pad` makes it: the fitted side and the margin before it
/// rounded half to even, in double precision as Python computes them.
pub(crate) fn pillow_pad(
    pool: &ThreadPool,
    image: &Image,
    width: usize,
    height: usize,
    filter: Filter,
    color: [u8; 3],
) -> Image {
    let (w, h) = (image.width() as f64, image.height() as f64);
    let (ratio, target) = (w / h, width as f64 / height as f64);
    // The side that does not fill its target keeps the shape. An image too
    // thin for a pixel keeps one, where Pillow would keep none.
    let (fitted_w, fitted_h) = match () {
        _ if ratio > target => (
            width,
            ((h / w * width as f64).round_ties_even() as usize).max(1),
        ),
        _ if ratio < target => (
            ((w / h * height as f64).round_ties_even() as usize).max(1),
            height,
        ),
        _ => (width, height),
    };
    let fitted = resize(pool, image, fitted_w, fitted_h, filter);
    if (fitted_w, fitted_h) == (width, height) {
        return fitted;
    }
    let margin = |room: usize| (room as f64 * 0.5).round_ties_even() as usize;
    let (left, top) = (margin(width - fitted_w), margin(height - fitted_h));
    let mut pixels = color.repeat(width * height);
    for y in 0..fitted_h {
        let from = &fitted.pixels()[y * fitted_w * 3..(y + 1) * fitted_w * 3];
        let at = ((top + y) * width + left) * 3;
        pixels[at..at + fitted_w * 3].copy_from_slice(from);
    }
    Image::new(width, height, pixels).expect("the sizes were made for the pixels")
}

/// `image` at the top left of a black canvas of `width` by `height`.
pub(crate) fn on_canvas(image: &Image, width: usize, height: usize) -> Image {
    if (image.width(), image.height()) == (width, height) {
        return image.clone();
    }
    let mut pixels = vec![0u8; width * height * 3];
    for (line, row) in image.pixels().chunks(image.width() * 3).enumerate() {
        pixels[line * width * 3..][..row.len()].copy_from_slice(row);
    }
    Image::new(width, height, pixels).expect("the sizes were made for the pixels")
}

/// A grid of `width` by `height` places of `d` floats each, line by line,
/// resized to `new_width` by `new_height` with Pillow's weights, across and
/// then down, without rounding: what PyTorch's
/// `F.interpolate(antialias=True)` does to a table of positions
/// (DeepSeek-OCR's). The sums are in double precision.
pub(crate) fn resize_floats(
    values: &[f32],
    (width, height): (usize, usize),
    d: usize,
    (new_width, new_height): (usize, usize),
    filter: Filter,
) -> Vec<f32> {
    let across = Exact::new(width, new_width, filter);
    let mut wide = vec![0f64; height * new_width * d];
    for y in 0..height {
        for x in 0..new_width {
            let out = &mut wide[(y * new_width + x) * d..][..d];
            let weights = &across.weights[x * across.width..][..across.count[x]];
            for (k, &weight) in weights.iter().enumerate() {
                let place = &values[(y * width + across.first[x] + k) * d..][..d];
                for (sum, &value) in out.iter_mut().zip(place) {
                    *sum += weight * f64::from(value);
                }
            }
        }
    }
    let down = Exact::new(height, new_height, filter);
    let line = new_width * d;
    let mut out = vec![0f32; new_height * line];
    let mut sums = vec![0f64; line];
    for (y, row) in out.chunks_mut(line).enumerate() {
        sums.fill(0.0);
        let weights = &down.weights[y * down.width..][..down.count[y]];
        for (k, &weight) in weights.iter().enumerate() {
            let from = &wide[(down.first[y] + k) * line..][..line];
            for (sum, &value) in sums.iter_mut().zip(from) {
                *sum += weight * value;
            }
        }
        for (value, &sum) in row.iter_mut().zip(&sums) {
            *value = sum as f32;
        }
    }
    out
}

/// `image` resized to `width` by `height` as OpenCV resizes 32-bit floats with
/// `INTER_CUBIC`, across and then down: four pixels either way whatever the
/// size, so a smaller image is not smoothed. The values are not rounded or cut
/// to a byte's range. Three floats a pixel, line by line.
pub(crate) fn resize_opencv(
    pool: &ThreadPool,
    image: &Image,
    width: usize,
    height: usize,
) -> Vec<f32> {
    // For each pixel of a side, the four it is made of and their weights. A
    // place outside the image is its edge.
    let taps = |from: usize, to: usize| -> Vec<([usize; 4], [f32; 4])> {
        const A: f32 = -0.75;
        let scale = from as f64 / to as f64;
        let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
        let taps = (0..to).map(|at| {
            let place = ((at as f64 + 0.5) * scale - 0.5) as f32;
            let base = place.floor();
            let (x, y) = (place - base, 1.0 - (place - base));
            let pixel = |k: i64| (base as i64 + k).clamp(0, from as i64 - 1) as usize;
            let (first, second, third) = (A * x * y * y, near(x), near(y));
            let last = 1.0 - first - second - third;
            let pixels = [pixel(-1), pixel(0), pixel(1), pixel(2)];
            (pixels, [first, second, third, last])
        });
        taps.collect()
    };
    let columns = taps(image.width(), width);
    let mut wide = vec![0f32; image.height() * width * 3];
    in_lines(pool, &mut wide, width * 3, &|first, wide| {
        let lines = image.pixels()[first * image.width() * 3..].chunks_exact(image.width() * 3);
        for (line, out) in lines.zip(wide.chunks_exact_mut(width * 3)) {
            for ((pixels, weights), out) in columns.iter().zip(out.chunks_exact_mut(3)) {
                for (channel, out) in out.iter_mut().enumerate() {
                    let parts = pixels.iter().zip(weights);
                    *out = parts
                        .map(|(&x, &weight)| f32::from(line[x * 3 + channel]) * weight)
                        .sum();
                }
            }
        }
    });
    let mut out = vec![0f32; height * width * 3];
    let rows = taps(image.height(), height);
    in_lines(pool, &mut out, width * 3, &|first, out| {
        let rows = rows[first..].iter();
        for ((lines, weights), out) in rows.zip(out.chunks_exact_mut(width * 3)) {
            for (&y, &weight) in lines.iter().zip(weights) {
                let line = &wide[y * width * 3..][..width * 3];
                for (out, &value) in out.iter_mut().zip(line) {
                    *out += value * weight;
                }
            }
        }
    });
    out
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
    normalize_floats(image.pixels(), mean, std)
}

/// [`normalize`] for pixels of three values each, bytes or floats of their
/// range.
pub(crate) fn normalize_floats<T: Copy + Into<f32>>(
    pixels: &[T],
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let plane = pixels.len() / 3;
    let mut out = vec![0.0; plane * 3];
    for (at, pixel) in pixels.chunks_exact(3).enumerate() {
        for channel in 0..3 {
            let value = pixel[channel].into() / 255.0;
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
        let pool = ThreadPool::new(3);
        let flat = Image::new(5, 3, [10u8, 200, 30].repeat(15)).unwrap();
        for filter in [Filter::Bilinear, Filter::Bicubic, Filter::Lanczos] {
            for (w, h) in [(7, 9), (2, 2), (5, 1), (1, 3)] {
                let out = resize(&pool, &flat, w, h, filter);
                assert_eq!((out.width(), out.height()), (w, h));
                assert!(
                    out.pixels().chunks(3).all(|p| p == [10, 200, 30]),
                    "{filter:?}"
                );
            }
        }
    }

    #[test]
    fn a_thin_image_stays_within_its_pixels() {
        // Sixteen patches of 28 by 28 at most: a line of 5,000 by 10 pixels
        // would have 178 of them, since its height cannot be less than one.
        let max = 16 * 28 * 28;
        assert_eq!(kept_shape(5000, 10, 28, 0, max, false), (448, 28));
        assert_eq!(edge_shape(10, 5000, 28, 5000, 0, max), (28, 448));
        assert_eq!(kept_shape(100, 60, 28, 0, max, false), (112, 56));
        assert_eq!(within((56, 28), 28, 28), (28, 28));
    }

    #[test]
    fn opencvs_cubic_takes_four_pixels_and_keeps_floats() {
        let pool = ThreadPool::new(3);
        // A row whose fourth pixel alone is bright, halved: each new pixel lies
        // between two and weighs the four around it -3, 19, 19 and -3 in 32.
        // Pillow's filter, widened to eight, would reach it from the first.
        let mut pixels = vec![0u8; 8 * 3];
        pixels[3 * 3..3 * 3 + 3].copy_from_slice(&[32, 64, 96]);
        let image = Image::new(8, 1, pixels).unwrap();
        let out = resize_opencv(&pool, &image, 4, 1);
        let red: Vec<f32> = out.chunks(3).map(|pixel| pixel[0]).collect();
        assert_eq!(red, [0.0, 19.0, -3.0, 0.0]);
        assert_eq!(out[3 + 1], 38.0);
        // What OpenCV makes of a checkerboard of 2 by 2, twice as large: past
        // the range of a byte on both sides.
        let mut pixels = vec![0u8; 2 * 2 * 3];
        (pixels[3], pixels[6]) = (255, 255);
        let image = Image::new(2, 2, pixels).unwrap();
        let red = resize_opencv(&pool, &image, 4, 4);
        let expected = [-0.233_184_81f32, 0.168_884_28, 0.831_115_7, 1.233_184_8];
        for (pixel, expected) in red.chunks(3).zip(expected) {
            assert!((pixel[0] / 255.0 - expected).abs() < 1e-6, "{pixel:?}");
        }
        // The same size leaves an image as it is, and a flat one stays flat.
        let image = gradient(9, 5);
        let same: Vec<f32> = image.pixels().iter().map(|&v| f32::from(v)).collect();
        assert_eq!(resize_opencv(&pool, &image, 9, 5), same);
        let flat = Image::new(5, 3, [10u8, 200, 30].repeat(15)).unwrap();
        for pixel in resize_opencv(&pool, &flat, 11, 7).chunks(3) {
            let apart = pixel.iter().zip([10.0f32, 200.0, 30.0]);
            assert!(apart.map(|(a, b)| (a - b).abs()).sum::<f32>() < 1e-3);
        }
    }

    #[test]
    fn the_weights_are_pillows() {
        let pool = ThreadPool::new(3);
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
        let half = resize(&pool, &image, 8, 4, Filter::Bicubic);
        assert_eq!((half.width(), half.height()), (8, 4));
    }

    /// Every byte of a resize is Pillow 13.0.0's, whichever pass comes
    /// first. The images are noise, and the hashes are FNV-1a of what Pillow
    /// made of them. Pillow 12 differs on the three that go down and then
    /// across. The fourth loses exactly twice as many lines as columns, and
    /// so still goes across first.
    #[test]
    fn a_resize_has_pillow_13s_bytes() {
        let pool = ThreadPool::new(3);
        let filters = [Filter::Bilinear, Filter::Bicubic, Filter::Lanczos];
        #[rustfmt::skip]
        let cases = [
            ((64, 48), (32, 20), false, [0x84a63d6a4e7217b7, 0x590a0605c7837894, 0xb277ddf5b8eeacaa]),
            ((64, 96), (60, 20), true, [0x96b92d4c2496558c, 0x486c1fa3a9382fb6, 0xe9fcda09e911106e]),
            ((40, 90), (56, 30), true, [0xe5214f7c195e9bf4, 0x0283cc4ba88c86af, 0xe6f170dce9531314]),
            ((50, 100), (25, 50), false, [0x9e85052d61fa0db1, 0x0d61fc76f037e4d0, 0xcc039711eda376be]),
            ((50, 101), (25, 50), true, [0x69e6b5ceb8292e68, 0x041aaefb72470ab7, 0xa8a7904489e4023d]),
            ((30, 60), (30, 20), true, [0xcafacebc6fd630d0, 0x8ecae15f7d3de8c8, 0x30591ae46dab5444]),
            ((60, 30), (20, 45), false, [0x0bfe9e99425ce2bf, 0x2cc60020e906a4e5, 0x5356fd8f64bae758u64]),
        ];
        for (from, to, down, hashes) in cases {
            assert_eq!(down_first(from, to), down, "{from:?} to {to:?}");
            let mut seed = 1u32;
            let noise: Vec<u8> = (0..from.0 * from.1 * 3)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 24) as u8
                })
                .collect();
            let image = Image::new(from.0, from.1, noise).unwrap();
            for (filter, want) in filters.into_iter().zip(hashes) {
                let out = resize(&pool, &image, to.0, to.1, filter);
                let hash = out
                    .pixels()
                    .iter()
                    .fold(0xcbf2_9ce4_8422_2325, |hash: u64, &b| {
                        (hash ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
                    });
                assert_eq!(hash, want, "{from:?} to {to:?}, {filter:?}");
            }
        }
    }

    #[test]
    fn images_are_cut_into_the_grid_that_fits_them() {
        // Cohere's tiles. A small image fits one of them.
        assert_eq!(grid_of_tiles(300, 200, 512, 12), (1, 1));
        // A photo of 640 by 488 needs some growth: two tiles across grow it
        // by 1.05, less than one tile down would need.
        assert_eq!(grid_of_tiles(640, 488, 512, 12), (2, 1));
        // A wide image takes a wide grid.
        assert_eq!(grid_of_tiles(2000, 500, 512, 12), (4, 1));
        // An image larger than 12 tiles can hold shrinks least in the grid
        // of its shape.
        assert_eq!(grid_of_tiles(8000, 6000, 512, 12), (4, 3));
    }

    #[test]
    fn padding_centers_the_fitted_image() {
        let pool = ThreadPool::new(3);
        let image = Image::new(4, 2, vec![255; 24]).unwrap();
        let out = fit_and_pad(&pool, &image, 4, 4, Filter::Bilinear, [0, 0, 0]);
        let rows: Vec<u8> = (0..4).map(|y| out.get(0, y)[0]).collect();
        assert_eq!(rows, [0, 255, 255, 0]);
        let planes = normalize(&out, [0.5; 3], [0.5; 3]);
        assert_eq!((planes[0], planes[4]), (-1.0, 1.0));
    }

    #[test]
    fn pillows_pad_rounds_halves_to_even() {
        let pool = ThreadPool::new(3);
        // Where Pillow's ImageOps.pad puts a white image of each size in a
        // gray square of 1,024: left, top, width and height.
        let cases = [
            ((640, 488), (0, 122, 1024, 781)),
            ((1000, 667), (0, 170, 1024, 683)),
            ((667, 1000), (170, 0, 683, 1024)),
            ((1023, 1024), (0, 0, 1023, 1024)),
            ((300, 1100), (372, 0, 279, 1024)),
        ];
        for ((width, height), (left, top, w, h)) in cases {
            let image = Image::new(width, height, vec![255; width * height * 3]).unwrap();
            let out = pillow_pad(&pool, &image, 1024, 1024, Filter::Bicubic, [127; 3]);
            let white = |x: usize, y: usize| out.pixels()[(y * 1024 + x) * 3] > 200;
            let (xs, ys): (Vec<usize>, Vec<usize>) = (0..1024 * 1024)
                .map(|at| (at % 1024, at / 1024))
                .filter(|&(x, y)| white(x, y))
                .unzip();
            let (min_x, min_y) = (*xs.iter().min().unwrap(), *ys.iter().min().unwrap());
            let (max_x, max_y) = (*xs.iter().max().unwrap(), *ys.iter().max().unwrap());
            let found = (min_x, min_y, max_x - min_x + 1, max_y - min_y + 1);
            assert_eq!(found, (left, top, w, h), "{width} by {height}");
        }
    }

    #[test]
    fn floats_resize_as_pytorch_smooths_them() {
        // F.interpolate(mode="bicubic", antialias=True) of a grid of 5 by 4
        // places of two floats, x * x / 7 for the x-th float, to 3 by 2.
        let values: Vec<f32> = (0..40).map(|x| (x * x) as f32 / 7.0).collect();
        let out = resize_floats(&values, (5, 4), 2, (3, 2), Filter::Bicubic);
        let expected: [f64; 12] = [
            9.901807, 11.923368, 17.722018, 20.684237, 28.466225, 32.369104, 91.871111, 99.111089,
            116.871958, 125.052596, 144.796803, 153.9181,
        ];
        for (got, want) in out.iter().zip(expected) {
            assert!((f64::from(*got) - want).abs() < 1e-4, "{out:?}");
        }
    }

    #[test]
    fn images_are_sized_as_qwen2_vls_processor_sizes_them() {
        // From Tencent's smart_resize (Qwen2-VL's), with a factor of 32 and
        // 512 by 512 to 2,048 by 2,048 pixels.
        let cases = [
            ((654, 150), (1088, 256)),
            ((640, 488), (640, 480)),
            ((1100, 900), (1088, 896)),
            ((4000, 3000), (2336, 1760)),
            ((300, 1100), (288, 1088)),
            ((2049, 31), (4192, 64)),
            ((1000, 1000), (992, 992)),
            ((3000, 1000), (3008, 992)),
        ];
        for ((width, height), expected) in cases {
            let got = smart_size(width, height, 32, 512 * 512, 2048 * 2048).unwrap();
            assert_eq!(got, expected, "{width} by {height}");
        }
        assert!(smart_size(4000, 10, 32, 512 * 512, 2048 * 2048).is_err());
    }
}
