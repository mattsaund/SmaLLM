//! PNG: rows of pixels, each filtered against the row above, compressed
//! together with zlib, in chunks after a header.
//!
//! The output is 8-bit RGB, as llama.cpp's `stb_image` gives it: 16-bit
//! samples keep their high byte, gray samples of fewer than 8 bits are
//! stretched to the full range, palettes are looked up, and alpha is left
//! out, not blended with a background. Interlaced images (Adam7) come in
//! seven passes of smaller images, which are put back together.
//!
//! The file is untrusted. Every chunk is checked against the end of the
//! data, the image's size against the limits before anything is allocated
//! for it, and the decompressed data is never more than the image needs.

use super::inflate::inflate_zlib;
use super::{Image, Limits};
use crate::error::{Error, Result};
use crate::pulse;

/// What every PNG file begins with.
pub(super) const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

/// The passes of Adam7: the first column and row of each, and the steps
/// between columns and rows.
const ADAM7: [[usize; 4]; 7] = [
    [0, 0, 8, 8],
    [4, 0, 8, 8],
    [0, 4, 4, 8],
    [2, 0, 4, 4],
    [0, 2, 2, 4],
    [1, 0, 2, 2],
    [0, 1, 1, 2],
];

fn damaged(what: &str) -> Error {
    Error::invalid(format!("the PNG image is damaged: {what}"))
}

/// What the header says.
struct Header {
    width: usize,
    height: usize,
    /// Bits per sample.
    depth: usize,
    /// 0 gray, 2 RGB, 3 palette, 4 gray and alpha, 6 RGBA.
    color: u8,
    interlaced: bool,
}

impl Header {
    /// Samples per pixel.
    fn channels(&self) -> usize {
        match self.color {
            0 | 3 => 1,
            2 => 3,
            4 => 2,
            _ => 4,
        }
    }

    /// Bytes of a row of `width` pixels, after its filter byte.
    fn row_bytes(&self, width: usize) -> usize {
        (width * self.channels() * self.depth).div_ceil(8)
    }

    /// The bytes a filter looks back by: those of a pixel, or one.
    fn filter_step(&self) -> usize {
        (self.channels() * self.depth / 8).max(1)
    }

    /// Each pass of the image: where its pixels are in the whole image
    /// (first column and row, steps), and its width and height. An image
    /// that is not interlaced is one pass. Passes may be empty.
    fn passes(&self) -> Vec<([usize; 4], usize, usize)> {
        let all: &[[usize; 4]] = match self.interlaced {
            true => &ADAM7,
            false => &[[0, 0, 1, 1]],
        };
        all.iter()
            .map(|&[x0, y0, dx, dy]| {
                let width = (self.width + dx - 1).saturating_sub(x0) / dx;
                let height = (self.height + dy - 1).saturating_sub(y0) / dy;
                ([x0, y0, dx, dy], width, height)
            })
            .collect()
    }
}

/// Reads the header chunk, and checks the size against the limits.
fn read_header(body: &[u8], limits: &Limits) -> Result<Header> {
    if body.len() < 13 {
        return Err(damaged("the header is short"));
    }
    let number =
        |at: usize| u32::from_be_bytes([body[at], body[at + 1], body[at + 2], body[at + 3]]);
    let (width, height) = (number(0) as usize, number(4) as usize);
    let (depth, color) = (body[8] as usize, body[9]);
    let valid = match color {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        2 | 4 | 6 => matches!(depth, 8 | 16),
        _ => false,
    };
    if !valid || body[10] != 0 || body[11] != 0 || body[12] > 1 {
        return Err(Error::unsupported(format!(
            "PNG images of color type {color} with {depth}-bit samples"
        )));
    }
    limits.check(width, height)?;
    Ok(Header {
        width,
        height,
        depth,
        color,
        interlaced: body[12] == 1,
    })
}

/// Decodes a PNG file to 8-bit RGB.
pub(super) fn decode(data: &[u8], limits: &Limits) -> Result<Image> {
    if !data.starts_with(&SIGNATURE) {
        return Err(Error::invalid("not a PNG image"));
    }
    let mut at = SIGNATURE.len();
    let mut header = None;
    let mut palette: &[u8] = &[];
    let mut compressed = Vec::new();
    while let Some(head) = data.get(at..at + 8) {
        let length = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let kind = &head[4..8];
        let end = (at + 8).checked_add(length);
        let body = end.and_then(|end| data.get(at + 8..end));
        let body = body.ok_or_else(|| damaged("a chunk runs past the end"))?;
        match kind {
            b"IHDR" if header.is_none() => header = Some(read_header(body, limits)?),
            b"PLTE" => palette = body,
            b"IDAT" if header.is_some() => compressed.extend_from_slice(body),
            b"IEND" => break,
            // Chunks that may be left alone have a lowercase first letter.
            _ if header.is_none() => return Err(damaged("the header is not the first chunk")),
            _ if kind[0] & 0x20 == 0 && !matches!(kind, b"IHDR" | b"IDAT") => {
                let name = String::from_utf8_lossy(kind);
                return Err(Error::unsupported(format!("PNG images with {name} chunks")));
            }
            _ => {}
        }
        // The chunk's checksum follows its body.
        at += 12 + length;
    }
    let header = header.ok_or_else(|| damaged("there is no header"))?;
    if header.color == 3 && palette.is_empty() {
        return Err(damaged("a paletted image has no palette"));
    }
    let passes = header.passes();
    // Each row of a pass that has pixels has a filter byte before them.
    let size: usize = passes
        .iter()
        .filter(|(_, width, height)| *width > 0 && *height > 0)
        .map(|(_, width, height)| height * (1 + header.row_bytes(*width)))
        .sum();
    let mut raw = inflate_zlib(&compressed, size)?;
    let mut image = Image::black(header.width, header.height);
    let mut offset = 0;
    for ([x0, y0, dx, dy], width, height) in passes {
        if width == 0 || height == 0 {
            continue;
        }
        let row_bytes = header.row_bytes(width);
        let pass = &mut raw[offset..offset + height * (1 + row_bytes)];
        offset += pass.len();
        unfilter(pass, row_bytes, header.filter_step())?;
        let mut samples = vec![0u8; width * header.channels()];
        for (y, row) in pass.chunks_exact(1 + row_bytes).enumerate() {
            to_samples(&row[1..], &header, &mut samples);
            for (x, pixel) in samples.chunks_exact(header.channels()).enumerate() {
                let rgb = to_rgb(pixel, header.color, palette);
                image.put(x0 + x * dx, y0 + y * dy, rgb);
            }
        }
    }
    Ok(image)
}

/// Undoes the filter of each row of `rows`, in place. A row is its filter
/// byte and `row_bytes` bytes. The filters predict each byte from the one
/// `step` bytes to the left, the one above, and the one above that.
fn unfilter(rows: &mut [u8], row_bytes: usize, step: usize) -> Result<()> {
    let stride = 1 + row_bytes;
    for y in 0..rows.len() / stride {
        pulse::beat_at(y, 64);
        let (done, rest) = rows.split_at_mut(y * stride);
        let above = match y {
            0 => None,
            _ => Some(&done[done.len() - row_bytes..]),
        };
        let (filter, row) = rest[..stride]
            .split_first_mut()
            .expect("rows have a filter byte");
        let up = |at: usize| above.map_or(0, |above| above[at]);
        match *filter {
            0 => {}
            1 => {
                for at in step..row_bytes {
                    row[at] = row[at].wrapping_add(row[at - step]);
                }
            }
            2 => {
                for (at, value) in row.iter_mut().enumerate() {
                    *value = value.wrapping_add(up(at));
                }
            }
            3 => {
                for at in 0..row_bytes {
                    let left = if at >= step { row[at - step] } else { 0 };
                    let mean = ((u16::from(left) + u16::from(up(at))) / 2) as u8;
                    row[at] = row[at].wrapping_add(mean);
                }
            }
            4 => {
                for at in 0..row_bytes {
                    let left = if at >= step { row[at - step] } else { 0 };
                    let corner = if at >= step { up(at - step) } else { 0 };
                    row[at] = row[at].wrapping_add(paeth(left, up(at), corner));
                }
            }
            _ => return Err(damaged("a row has an unknown filter")),
        }
    }
    Ok(())
}

/// The neighbor closest to `left + up - corner`, the left one first on a
/// tie, then the one above.
fn paeth(left: u8, up: u8, corner: u8) -> u8 {
    let guess = i16::from(left) + i16::from(up) - i16::from(corner);
    let (a, b, c) = (
        (guess - i16::from(left)).abs(),
        (guess - i16::from(up)).abs(),
        (guess - i16::from(corner)).abs(),
    );
    if a <= b && a <= c {
        left
    } else if b <= c {
        up
    } else {
        corner
    }
}

/// The samples of a row, 8 bits each: the high byte of 16-bit ones, and
/// gray of fewer bits stretched to 0..255 as `stb_image` does. Palette
/// indices stay indices.
fn to_samples(row: &[u8], header: &Header, out: &mut [u8]) {
    match header.depth {
        8 => out.copy_from_slice(&row[..out.len()]),
        16 => {
            for (sample, pair) in out.iter_mut().zip(row.chunks_exact(2)) {
                *sample = pair[0];
            }
        }
        depth => {
            let scale = match (header.color, depth) {
                (3, _) => 1,
                (_, 1) => 0xff,
                (_, 2) => 0x55,
                _ => 0x11,
            };
            let per_byte = 8 / depth;
            let mask = (1u8 << depth) - 1;
            for (index, sample) in out.iter_mut().enumerate() {
                let byte = row[index / per_byte];
                let shift = 8 - depth * (index % per_byte + 1);
                *sample = ((byte >> shift) & mask) * scale;
            }
        }
    }
}

/// The RGB of a pixel's samples. Alpha is dropped. A palette index past
/// the palette is black.
fn to_rgb(pixel: &[u8], color: u8, palette: &[u8]) -> [u8; 3] {
    match color {
        0 | 4 => [pixel[0]; 3],
        3 => {
            let at = pixel[0] as usize * 3;
            match palette.get(at..at + 3) {
                Some(rgb) => [rgb[0], rgb[1], rgb[2]],
                None => [0; 3],
            }
        }
        _ => [pixel[0], pixel[1], pixel[2]],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paeth_picks_the_nearest_neighbor() {
        assert_eq!(paeth(10, 20, 10), 20);
        assert_eq!(paeth(20, 10, 10), 20);
        assert_eq!(paeth(10, 10, 10), 10);
        assert_eq!(paeth(0, 255, 255), 0);
    }

    #[test]
    fn rows_unfilter_with_every_filter() {
        // Two rows of three bytes, one byte a pixel: the second row is
        // filtered by each filter in turn against the first.
        let first = [10u8, 20, 30];
        let second = [12u8, 200, 7];
        for filter in 0..5u8 {
            let mut rows = vec![0u8, 10, 20, 30, filter];
            for at in 0..3 {
                let left = if at > 0 { second[at - 1] } else { 0 };
                let corner = if at > 0 { first[at - 1] } else { 0 };
                let up = first[at];
                let predicted = match filter {
                    0 => 0,
                    1 => left,
                    2 => up,
                    3 => ((u16::from(left) + u16::from(up)) / 2) as u8,
                    _ => paeth(left, up, corner),
                };
                rows.push(second[at].wrapping_sub(predicted));
            }
            unfilter(&mut rows, 3, 1).unwrap();
            assert_eq!(rows[5..], second, "filter {filter}");
        }
        let mut bad = vec![5u8, 1, 2, 3];
        assert!(unfilter(&mut bad, 3, 1).is_err());
    }

    #[test]
    fn low_depth_gray_stretches_to_the_full_range() {
        let header = |depth, color| Header {
            width: 4,
            height: 1,
            depth,
            color,
            interlaced: false,
        };
        let mut out = [0u8; 4];
        to_samples(&[0b0110_1100], &header(2, 0), &mut out);
        assert_eq!(out, [0x55, 0xaa, 0xff, 0]);
        to_samples(&[0b0110_1100], &header(2, 3), &mut out);
        assert_eq!(out, [1, 2, 3, 0]);
        to_samples(&[0b1010_0000], &header(1, 0), &mut out);
        assert_eq!(out, [0xff, 0, 0xff, 0]);
    }
}
