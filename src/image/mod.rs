//! Images: PNG and JPEG files decoded to pixels, with the standard library
//! alone.
//!
//! The pixels are what llama.cpp's `stb_image` makes of the same file, to
//! the bit, so that a vision encoder gets the same input in both engines.
//! The one difference is on purpose: a JPEG photo that says it was taken
//! turned (EXIF orientation) is turned upright, as a viewer shows it.
//!
//! Images come from people and from the network, so a file is untrusted.
//! Every read is checked, nothing panics on a damaged file, and the size an
//! image says it has is checked against [`Limits`] before anything is
//! allocated for it.
//!
//! | File         | Role                                                  |
//! |--------------|-------------------------------------------------------|
//! | `png.rs`     | PNG: chunks, filters, palettes, interlacing.          |
//! | `inflate.rs` | The zlib compression that PNG uses.                   |
//! | `jpeg.rs`    | JPEG: baseline and progressive, as `stb_image` reads it. |

mod inflate;
mod jpeg;
mod png;

use std::path::Path;

use crate::error::{Error, Result};

/// An image: 8-bit RGB pixels, row after row, from the top left.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl Image {
    /// An image of `pixels`, three bytes each, row after row.
    pub fn new(width: usize, height: usize, pixels: Vec<u8>) -> Result<Image> {
        let size = width.checked_mul(height).and_then(|n| n.checked_mul(3));
        if width == 0 || height == 0 || size != Some(pixels.len()) {
            return Err(Error::invalid(format!(
                "{} bytes are not the pixels of an image of {width} by {height}",
                pixels.len()
            )));
        }
        Ok(Image {
            width,
            height,
            pixels,
        })
    }

    /// A black image, which a decoder fills in.
    pub(crate) fn black(width: usize, height: usize) -> Image {
        Image {
            width,
            height,
            pixels: vec![0; width * height * 3],
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    /// The pixels, three bytes each, row after row.
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    pub(crate) fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.pixels
    }

    /// The pixel at column `x` and row `y`.
    pub fn get(&self, x: usize, y: usize) -> [u8; 3] {
        let at = (y * self.width + x) * 3;
        [self.pixels[at], self.pixels[at + 1], self.pixels[at + 2]]
    }

    /// Sets the pixel at column `x` and row `y`.
    pub(crate) fn put(&mut self, x: usize, y: usize, rgb: [u8; 3]) {
        let at = (y * self.width + x) * 3;
        self.pixels[at..at + 3].copy_from_slice(&rgb);
    }

    /// A hash of the size and the pixels: the same for the same image,
    /// whatever file it came from.
    pub fn id(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut add = |word: u64| hash = (hash ^ word).wrapping_mul(0x0000_0100_0000_01b3);
        add(self.width as u64);
        add(self.height as u64);
        for chunk in self.pixels.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            add(u64::from_le_bytes(word));
        }
        // SplitMix64's finalizer, so that every bit depends on every pixel.
        hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        hash ^ (hash >> 31)
    }
}

/// How large an image may be. A file says how large it is before its
/// pixels, so a small file can ask for a great deal of memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Pixels at most, width times height.
    pub pixels: usize,
    /// The longest side.
    pub side: usize,
}

impl Default for Limits {
    /// 64 megapixels, and 32,768 pixels a side: more than cameras make,
    /// and a little over a gigabyte to decode a progressive JPEG.
    fn default() -> Limits {
        Limits {
            pixels: 1 << 26,
            side: 1 << 15,
        }
    }
}

impl Limits {
    /// Whether an image of this size may be decoded.
    pub(crate) fn check(&self, width: usize, height: usize) -> Result<()> {
        let pixels = width.checked_mul(height);
        if width == 0 || height == 0 {
            return Err(Error::invalid("the image has no pixels"));
        }
        if width > self.side || height > self.side || pixels.is_none_or(|n| n > self.pixels) {
            return Err(Error::invalid(format!(
                "the image is {width} by {height} pixels, more than the {} megapixels allowed",
                self.pixels >> 20
            )));
        }
        Ok(())
    }
}

/// Whether `bytes` begin as a PNG or a JPEG file.
pub fn is_image(bytes: &[u8]) -> bool {
    bytes.starts_with(&png::SIGNATURE) || bytes.starts_with(&[0xff, 0xd8, 0xff])
}

/// Decodes a PNG or JPEG file, within the default limits.
pub fn decode(bytes: &[u8]) -> Result<Image> {
    decode_within(bytes, &Limits::default())
}

/// Decodes a PNG or JPEG file, within `limits`.
pub fn decode_within(bytes: &[u8], limits: &Limits) -> Result<Image> {
    if bytes.starts_with(&png::SIGNATURE) {
        png::decode(bytes, limits)
    } else if bytes.starts_with(&[0xff, 0xd8]) {
        jpeg::decode(bytes, limits)
    } else {
        Err(Error::unsupported(
            "images other than PNG and JPEG (this file is neither)",
        ))
    }
}

/// Reads and decodes the image file at `path`, within the default limits.
pub fn open(path: impl AsRef<Path>) -> Result<Image> {
    decode(&std::fs::read(path)?)
}

/// Where a pixel of a turned image comes from: its column and row there,
/// and the width and height of the image it was turned from.
type Source = fn(usize, usize, usize, usize) -> (usize, usize);

/// `image` turned as EXIF orientation `orientation` (1 to 8) says it is to
/// be shown: mirrored, turned by a half or a quarter, or both. Other values
/// leave it as it is.
pub(crate) fn orient(image: Image, orientation: u8) -> Image {
    let (w, h) = (image.width, image.height);
    // The size of the result, and where each of its pixels comes from: the
    // column and row in the image of the result's column and row.
    let (width, height, from): (usize, usize, Source) = match orientation {
        2 => (w, h, |x, y, w, _| (w - 1 - x, y)),
        3 => (w, h, |x, y, w, h| (w - 1 - x, h - 1 - y)),
        4 => (w, h, |x, y, _, h| (x, h - 1 - y)),
        5 => (h, w, |x, y, _, _| (y, x)),
        6 => (h, w, |x, y, _, h| (y, h - 1 - x)),
        7 => (h, w, |x, y, w, h| (w - 1 - y, h - 1 - x)),
        8 => (h, w, |x, y, w, _| (w - 1 - y, x)),
        _ => return image,
    };
    let mut out = Image::black(width, height);
    for y in 0..height {
        for x in 0..width {
            let (sx, sy) = from(x, y, w, h);
            out.put(x, y, image.get(sx, sy));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An image of 3 by 2 whose pixels are numbered.
    fn numbered() -> Image {
        let pixels = (0..6u8).flat_map(|n| [n, n, n]).collect();
        Image::new(3, 2, pixels).unwrap()
    }

    fn numbers(image: &Image) -> Vec<u8> {
        image
            .pixels()
            .chunks_exact(3)
            .map(|pixel| pixel[0])
            .collect()
    }

    #[test]
    fn orientations_turn_and_mirror() {
        // 0 1 2
        // 3 4 5
        let cases: [(u8, &[u8]); 8] = [
            (1, &[0, 1, 2, 3, 4, 5]),
            (2, &[2, 1, 0, 5, 4, 3]),
            (3, &[5, 4, 3, 2, 1, 0]),
            (4, &[3, 4, 5, 0, 1, 2]),
            (5, &[0, 3, 1, 4, 2, 5]),
            (6, &[3, 0, 4, 1, 5, 2]),
            (7, &[5, 2, 4, 1, 3, 0]),
            (8, &[2, 5, 1, 4, 0, 3]),
        ];
        for (orientation, expected) in cases {
            let turned = orient(numbered(), orientation);
            assert_eq!(numbers(&turned), expected, "{orientation}");
            let quarter = orientation >= 5;
            assert_eq!(turned.width(), if quarter { 2 } else { 3 });
        }
    }

    #[test]
    fn sizes_past_the_limits_are_refused() {
        let limits = Limits {
            pixels: 100,
            side: 20,
        };
        assert!(limits.check(10, 10).is_ok());
        assert!(limits.check(10, 11).is_err());
        assert!(limits.check(21, 1).is_err());
        assert!(limits.check(0, 1).is_err());
        assert!(Limits::default().check(usize::MAX, 2).is_err());
        assert!(Image::new(2, 2, vec![0; 11]).is_err());
        assert!(decode(b"GIF89a").is_err());
    }

    #[test]
    fn the_id_follows_the_pixels() {
        let image = numbered();
        let mut other = numbered();
        other.put(2, 1, [6, 5, 5]);
        assert_ne!(image.id(), other.id());
        assert_eq!(image.id(), numbered().id());
        let wide = Image::new(6, 1, image.pixels().to_vec()).unwrap();
        assert_ne!(image.id(), wide.id());
    }
}
