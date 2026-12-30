//! JPEG: baseline and progressive, with Huffman coding.
//!
//! An image is up to four components, each cut into blocks of 8 by 8
//! samples. A block is stored as 64 frequencies (its discrete cosine
//! transform), divided by a table of steps and rounded, in zigzag order, and
//! Huffman coded. Components may have fewer samples than the image has
//! pixels (chroma subsampling). A baseline file has the frequencies of each
//! block together. A progressive one sends them in several scans: the lowest
//! frequency of every block first, then the others in bands, each in its
//! high bits first and then in refinements of one bit.
//!
//! The pixels come out as llama.cpp's `stb_image` makes them, to the bit:
//! the same integer inverse transform, the same upsampling of chroma, which
//! blends neighbors where a component has half the samples, and the same
//! fixed-point conversion from YCbCr to RGB. So an image is the same input
//! to a vision encoder here as there. `stb_image` leaves EXIF orientation
//! alone; this decoder turns the image upright (`super::orient`).
//!
//! The file is untrusted. Every read is checked, the size is checked against
//! the limits before anything is allocated for it, and coded data that ends
//! early reads as zeros, as `stb_image` reads it, so a cut-off file shows
//! what it has.

use super::{Image, Limits};
use crate::error::{Error, Result};
use crate::pulse;

/// Where each of the 64 frequencies in zigzag order goes in a block, row
/// after row. The extra entries catch runs that go past the end, as
/// `stb_image` has them.
const DEZIGZAG: [u8; 80] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63,
];

/// Bits that the table of a Huffman code is indexed by.
const FAST_BITS: u32 = 9;

fn damaged(what: &str) -> Error {
    Error::invalid(format!("the JPEG image is damaged: {what}"))
}

/// A Huffman table as `stb_image` builds it: the codes in canonical order,
/// a table of the next nine bits, and the largest code of each length.
struct Huffman {
    /// For each value of the next nine bits, the index of the code, or 255.
    fast: [u8; 1 << FAST_BITS],
    /// The length and the value of each code, in canonical order.
    sizes: [u8; 257],
    values: [u8; 256],
    /// One past the largest code of each length, shifted to 16 bits.
    max_code: [u32; 18],
    /// What turns a code of each length into its index.
    delta: [i32; 17],
}

impl Huffman {
    /// The table of `counts[l]` codes of each length `l + 1`, with `values`.
    fn new(counts: &[u8; 16], values: &[u8]) -> Result<Huffman> {
        let mut table = Huffman {
            fast: [255; 1 << FAST_BITS],
            sizes: [0; 257],
            values: [0; 256],
            max_code: [0; 18],
            delta: [0; 17],
        };
        let mut k = 0;
        for (length, &count) in counts.iter().enumerate() {
            for _ in 0..count {
                if k >= 256 {
                    return Err(damaged("a Huffman table has too many codes"));
                }
                table.sizes[k] = length as u8 + 1;
                k += 1;
            }
        }
        table.values[..values.len()].copy_from_slice(values);
        let mut codes = [0u16; 256];
        let (mut code, mut k) = (0u32, 0usize);
        for length in 1..=16u32 {
            table.delta[length as usize] = k as i32 - code as i32;
            if u32::from(table.sizes[k]) == length {
                while u32::from(table.sizes[k]) == length {
                    codes[k] = code as u16;
                    code += 1;
                    k += 1;
                }
                if code > 1 << length {
                    return Err(damaged("a Huffman table's code lengths"));
                }
            }
            table.max_code[length as usize] = code << (16 - length);
            code <<= 1;
        }
        table.max_code[17] = u32::MAX;
        let sizes = &table.sizes[..k];
        for (index, (&size, &bits)) in sizes.iter().zip(&codes[..k]).enumerate() {
            let size = u32::from(size);
            if size <= FAST_BITS {
                let first = (u32::from(bits) << (FAST_BITS - size)) as usize;
                let count = 1 << (FAST_BITS - size);
                table.fast[first..first + count].fill(index as u8);
            }
        }
        Ok(table)
    }
}

/// The coded data of a scan: bits most significant first, with the zero
/// that follows a stuffed 0xFF byte taken out, up to the next marker.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    /// Bits read ahead, the next one highest.
    buffer: u32,
    count: u32,
    /// The marker that ended the coded data, once one did. Zeros follow it.
    marker: Option<u8>,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], at: usize) -> Bits<'a> {
        Bits {
            data,
            at,
            buffer: 0,
            count: 0,
            marker: None,
        }
    }

    /// Reads bytes ahead until at least 25 bits are held.
    fn fill(&mut self) {
        while self.count <= 24 {
            let mut byte = 0;
            if self.marker.is_none() {
                byte = self.next_byte();
                if byte == 0xff {
                    let mut after = self.next_byte();
                    while after == 0xff {
                        after = self.next_byte();
                    }
                    if after != 0 {
                        self.marker = Some(after);
                        return;
                    }
                }
            }
            self.buffer |= u32::from(byte) << (24 - self.count);
            self.count += 8;
        }
    }

    /// The next byte of the data, or a zero past its end, which counts as
    /// a marker that ends the coded data.
    fn next_byte(&mut self) -> u8 {
        match self.data.get(self.at) {
            Some(&byte) => {
                self.at += 1;
                byte
            }
            None => {
                self.marker = Some(0xd9);
                0
            }
        }
    }

    /// Reads one Huffman coded value.
    fn decode(&mut self, table: &Huffman) -> Result<u8> {
        if self.count < 16 {
            self.fill();
        }
        let index = table.fast[(self.buffer >> (32 - FAST_BITS)) as usize];
        if index < 255 {
            let size = u32::from(table.sizes[index as usize]);
            if size > self.count {
                return Err(damaged("a Huffman code runs past the data"));
            }
            self.buffer <<= size;
            self.count -= size;
            return Ok(table.values[index as usize]);
        }
        let top = self.buffer >> 16;
        let length = (FAST_BITS as usize + 1..18).find(|&k| top < table.max_code[k]);
        let length = match length {
            Some(length) if length < 17 => length as u32,
            _ => return Err(damaged("a Huffman code is in no table")),
        };
        if length > self.count {
            return Err(damaged("a Huffman code runs past the data"));
        }
        let code = (self.buffer >> (32 - length)) as i32 + table.delta[length as usize];
        if !(0..256).contains(&code) {
            return Err(damaged("a Huffman code is out of range"));
        }
        self.buffer <<= length;
        self.count -= length;
        Ok(table.values[code as usize])
    }

    /// Takes `n` bits, `n` up to 16.
    fn take(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.count < n {
            self.fill();
        }
        let value = self.buffer >> (32 - n);
        self.buffer = self.buffer.checked_shl(n).unwrap_or(0);
        self.count = self.count.saturating_sub(n);
        value
    }

    /// Takes `n` bits that hold a value of that many bits, whose sign is the
    /// opposite of its first bit's (JPEG's `EXTEND`).
    fn signed(&mut self, n: u32) -> i32 {
        if n == 0 {
            return 0;
        }
        let value = self.take(n) as i32;
        if value < 1 << (n - 1) {
            value - (1 << n) + 1
        } else {
            value
        }
    }

    /// Starts the coded data again after a restart marker.
    fn restart(&mut self) {
        self.buffer = 0;
        self.count = 0;
        self.marker = None;
    }
}

/// One component of the image.
struct Component {
    id: u8,
    /// Samples across and down per block of the largest sampling.
    h: usize,
    v: usize,
    /// The quantization table.
    tq: usize,
    /// The Huffman tables of the scan being read.
    dc_table: usize,
    ac_table: usize,
    /// The samples it has across and down.
    width: usize,
    height: usize,
    /// The plane of samples, `stride` wide, padded to whole units of the
    /// interleaved scans.
    stride: usize,
    samples: Vec<u8>,
    /// The frequencies of a progressive image, 64 a block, kept until the
    /// last scan.
    frequencies: Vec<i16>,
    dc: i32,
}

/// The decoder's state while it reads the markers of a file.
struct Decoder<'a> {
    data: &'a [u8],
    at: usize,
    width: usize,
    height: usize,
    progressive: bool,
    components: Vec<Component>,
    h_max: usize,
    v_max: usize,
    quant: [[u16; 64]; 4],
    dc_tables: [Option<Huffman>; 4],
    ac_tables: [Option<Huffman>; 4],
    restart_interval: usize,
    jfif: bool,
    /// What Adobe's marker says of the colors: 0 for none (RGB or CMYK), 1
    /// for YCbCr, 2 for YCCK. `None` without the marker.
    transform: Option<u8>,
    /// How many component ids are 'R', 'G' and 'B' in order.
    rgb: usize,
    /// The EXIF orientation, 1 when upright.
    orientation: u8,
    eob_run: u32,
}

/// Decodes a JPEG file to 8-bit RGB, upright.
pub(super) fn decode(data: &[u8], limits: &Limits) -> Result<Image> {
    if !data.starts_with(&[0xff, 0xd8]) {
        return Err(Error::invalid("not a JPEG image"));
    }
    let mut decoder = Decoder {
        data,
        at: 2,
        width: 0,
        height: 0,
        progressive: false,
        components: Vec::new(),
        h_max: 1,
        v_max: 1,
        quant: [[0; 64]; 4],
        dc_tables: [None, None, None, None],
        ac_tables: [None, None, None, None],
        restart_interval: 0,
        jfif: false,
        transform: None,
        rgb: 0,
        orientation: 1,
        eob_run: 0,
    };
    decoder.read(limits)?;
    if decoder.components.is_empty() {
        return Err(damaged("there is no frame"));
    }
    decoder.finish_frequencies();
    let image = decoder.to_rgb();
    Ok(super::orient(image, decoder.orientation))
}

impl<'a> Decoder<'a> {
    /// A byte of the file.
    fn byte(&mut self) -> Result<u8> {
        let byte = self.data.get(self.at).copied();
        self.at += 1;
        byte.ok_or_else(|| damaged("it ends early"))
    }

    /// A big-endian 16-bit number of the file.
    fn word(&mut self) -> Result<usize> {
        Ok(usize::from(self.byte()?) << 8 | usize::from(self.byte()?))
    }

    /// The body of a marker segment, after its length.
    fn segment(&mut self) -> Result<&'a [u8]> {
        let length = self.word()?;
        let start = self.at;
        let body = length
            .checked_sub(2)
            .and_then(|len| self.data.get(start..start + len));
        let body = body.ok_or_else(|| damaged("a segment runs past the end"))?;
        self.at = start + body.len();
        Ok(body)
    }

    /// The next marker: a 0xFF byte, any fill bytes, and the marker's code.
    fn marker(&mut self) -> Result<u8> {
        loop {
            if self.byte()? != 0xff {
                continue;
            }
            let mut code = self.byte()?;
            while code == 0xff {
                code = self.byte()?;
            }
            if code != 0 {
                return Ok(code);
            }
        }
    }

    /// Reads the file's markers up to the end of the image, decoding each
    /// scan.
    fn read(&mut self, limits: &Limits) -> Result<()> {
        let mut marker = self.marker()?;
        loop {
            match marker {
                // The end of the image, or of a file that stops after a scan.
                0xd9 => return Ok(()),
                0xc0..=0xc2 => self.frame(marker == 0xc2, limits)?,
                0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => {
                    return Err(Error::unsupported(
                        "JPEG images that are lossless, hierarchical or arithmetic coded",
                    ));
                }
                0xc4 => self.huffman_tables()?,
                0xdb => self.quant_tables()?,
                0xdd => {
                    let body = self.segment()?;
                    if body.len() != 2 {
                        return Err(damaged("a restart interval"));
                    }
                    self.restart_interval = usize::from(body[0]) << 8 | usize::from(body[1]);
                }
                0xda => {
                    // A scan's coded data ends at the next marker.
                    if let Some(next) = self.scan()? {
                        marker = next;
                        continue;
                    }
                }
                0xe0 => {
                    let body = self.segment()?;
                    self.jfif |= body.starts_with(b"JFIF\0");
                }
                0xe1 => {
                    let body = self.segment()?;
                    if let Some(exif) = body.strip_prefix(b"Exif\0\0") {
                        self.orientation = exif_orientation(exif).unwrap_or(1);
                    }
                }
                0xee => {
                    let body = self.segment()?;
                    if body.len() >= 12 && body.starts_with(b"Adobe\0") {
                        self.transform = Some(body[11]);
                    }
                }
                0xe2..=0xef | 0xfe | 0xdc | 0xde | 0xdf => {
                    self.segment()?;
                }
                // Restart markers between scans, and anything else alone.
                0xd0..=0xd7 | 0x01 => {}
                _ => return Err(damaged("an unknown marker")),
            }
            marker = match self.marker() {
                Ok(marker) => marker,
                // A file that ends without its end marker still has an image.
                Err(_) if !self.components.is_empty() => return Ok(()),
                Err(error) => return Err(error),
            };
        }
    }

    /// Reads the frame header: the size, and the components with their
    /// sampling. Makes the planes, after the size passed the limits.
    fn frame(&mut self, progressive: bool, limits: &Limits) -> Result<()> {
        if !self.components.is_empty() {
            return Err(damaged("a second frame"));
        }
        let body = self.segment()?;
        if body.len() < 6 {
            return Err(damaged("the frame header is short"));
        }
        if body[0] != 8 {
            return Err(Error::unsupported(
                "JPEG images of other than 8-bit samples",
            ));
        }
        let height = usize::from(body[1]) << 8 | usize::from(body[2]);
        let width = usize::from(body[3]) << 8 | usize::from(body[4]);
        let count = body[5] as usize;
        if height == 0 || width == 0 {
            return Err(damaged("the image has no size"));
        }
        if !matches!(count, 1 | 3 | 4) || body.len() != 6 + 3 * count {
            return Err(damaged("the frame's components"));
        }
        limits.check(width, height)?;
        self.width = width;
        self.height = height;
        self.progressive = progressive;
        let mut components = Vec::with_capacity(count);
        for (index, spec) in body[6..].chunks_exact(3).enumerate() {
            let (h, v, tq) = (
                (spec[1] >> 4) as usize,
                (spec[1] & 15) as usize,
                spec[2] as usize,
            );
            if !(1..=4).contains(&h) || !(1..=4).contains(&v) || tq > 3 {
                return Err(damaged("a component's sampling"));
            }
            if count == 3 && spec[0] == b"RGB"[index] {
                self.rgb += 1;
            }
            components.push((spec[0], h, v, tq));
        }
        self.h_max = components.iter().map(|c| c.1).max().unwrap_or(1);
        self.v_max = components.iter().map(|c| c.2).max().unwrap_or(1);
        // Fractions of the largest sampling are not supported, as in
        // `stb_image`.
        if components
            .iter()
            .any(|&(_, h, v, _)| self.h_max % h != 0 || self.v_max % v != 0)
        {
            return Err(Error::unsupported(
                "JPEG images with uneven chroma sampling",
            ));
        }
        let mcus_x = width.div_ceil(8 * self.h_max);
        let mcus_y = height.div_ceil(8 * self.v_max);
        for (id, h, v, tq) in components {
            let (stride, rows) = (mcus_x * h * 8, mcus_y * v * 8);
            let frequencies = match progressive {
                true => vec![0i16; stride * rows],
                false => Vec::new(),
            };
            self.components.push(Component {
                id,
                h,
                v,
                tq,
                dc_table: 0,
                ac_table: 0,
                width: (width * h).div_ceil(self.h_max),
                height: (height * v).div_ceil(self.v_max),
                stride,
                samples: vec![0u8; stride * rows],
                frequencies,
                dc: 0,
            });
        }
        Ok(())
    }

    /// Reads the quantization tables of a segment, in zigzag order, into
    /// tables in natural order.
    fn quant_tables(&mut self) -> Result<()> {
        let mut body = self.segment()?;
        while let Some((&spec, rest)) = body.split_first() {
            let (wide, index) = (spec >> 4, (spec & 15) as usize);
            if wide > 1 || index > 3 {
                return Err(damaged("a quantization table's header"));
            }
            let size = if wide == 1 { 128 } else { 64 };
            let values = rest
                .get(..size)
                .ok_or_else(|| damaged("a quantization table"))?;
            for (k, &natural) in DEZIGZAG[..64].iter().enumerate() {
                self.quant[index][natural as usize] = match wide {
                    1 => u16::from(values[2 * k]) << 8 | u16::from(values[2 * k + 1]),
                    _ => u16::from(values[k]),
                };
            }
            body = &rest[size..];
        }
        Ok(())
    }

    /// Reads the Huffman tables of a segment.
    fn huffman_tables(&mut self) -> Result<()> {
        let mut body = self.segment()?;
        while let Some((&spec, rest)) = body.split_first() {
            let (class, index) = (spec >> 4, (spec & 15) as usize);
            if class > 1 || index > 3 || rest.len() < 16 {
                return Err(damaged("a Huffman table's header"));
            }
            let counts: [u8; 16] = rest[..16].try_into().expect("16 bytes");
            let total: usize = counts.iter().map(|&count| count as usize).sum();
            let values = rest
                .get(16..16 + total)
                .filter(|_| total <= 256)
                .ok_or_else(|| damaged("a Huffman table"))?;
            let table = Huffman::new(&counts, values)?;
            match class {
                0 => self.dc_tables[index] = Some(table),
                _ => self.ac_tables[index] = Some(table),
            }
            body = &rest[16 + total..];
        }
        Ok(())
    }

    /// Reads a scan's header and its coded data. Returns the marker that
    /// ended the data, if the data ended at one.
    fn scan(&mut self) -> Result<Option<u8>> {
        if self.components.is_empty() {
            return Err(damaged("a scan before the frame"));
        }
        let body = self.segment()?;
        let count = *body.first().ok_or_else(|| damaged("a scan header"))? as usize;
        if count == 0 || count > self.components.len() || body.len() != 4 + 2 * count {
            return Err(damaged("a scan header"));
        }
        let mut order = Vec::with_capacity(count);
        for spec in body[1..1 + 2 * count].chunks_exact(2) {
            let which = self.components.iter().position(|c| c.id == spec[0]);
            let which = which.ok_or_else(|| damaged("a scan names no component"))?;
            let (dc, ac) = ((spec[1] >> 4) as usize, (spec[1] & 15) as usize);
            if dc > 3 || ac > 3 {
                return Err(damaged("a scan's tables"));
            }
            self.components[which].dc_table = dc;
            self.components[which].ac_table = ac;
            order.push(which);
        }
        let tail = &body[1 + 2 * count..];
        let (mut start, mut end) = (tail[0] as usize, tail[1] as usize);
        let (high, low) = (u32::from(tail[2] >> 4), u32::from(tail[2] & 15));
        if self.progressive {
            if start > 63 || end > 63 || start > end || high > 13 || low > 13 {
                return Err(damaged("a progressive scan's bands"));
            }
        } else {
            if start != 0 || high != 0 || low != 0 {
                return Err(damaged("a baseline scan's bands"));
            }
            (start, end) = (0, 63);
        }
        let scan = Scan {
            order,
            start,
            end,
            high,
            low,
        };
        let mut bits = Bits::new(self.data, self.at);
        self.entropy(&scan, &mut bits)?;
        self.at = bits.at;
        match bits.marker {
            // Past the end of the data, the file stops here.
            Some(0xd9) if bits.at >= self.data.len() => Ok(Some(0xd9)),
            Some(marker) => Ok(Some(marker)),
            // Data that ends without a marker leaves it to be found.
            None => Ok(None),
        }
    }

    /// Decodes the blocks of a scan, a unit at a time, with a restart marker
    /// after every `restart_interval` units.
    fn entropy(&mut self, scan: &Scan, bits: &mut Bits<'_>) -> Result<()> {
        for &which in &scan.order {
            self.components[which].dc = 0;
        }
        self.eob_run = 0;
        // A scan of one component goes over its blocks in order, without
        // the padding of whole units. Otherwise each unit has `h` by `v`
        // blocks of each component.
        let units: Vec<Vec<(usize, usize, usize)>> = match scan.order[..] {
            [which] => {
                let component = &self.components[which];
                let (across, down) = (component.width.div_ceil(8), component.height.div_ceil(8));
                (0..down)
                    .flat_map(|y| (0..across).map(move |x| vec![(which, x, y)]))
                    .collect()
            }
            _ => {
                let mcus_x = self.width.div_ceil(8 * self.h_max);
                let mcus_y = self.height.div_ceil(8 * self.v_max);
                let mut units = Vec::with_capacity(mcus_x * mcus_y);
                for my in 0..mcus_y {
                    for mx in 0..mcus_x {
                        let mut unit = Vec::new();
                        for &which in &scan.order {
                            let c = &self.components[which];
                            for by in 0..c.v {
                                for bx in 0..c.h {
                                    unit.push((which, mx * c.h + bx, my * c.v + by));
                                }
                            }
                        }
                        units.push(unit);
                    }
                }
                units
            }
        };
        let mut todo = match self.restart_interval {
            0 => usize::MAX,
            interval => interval,
        };
        for (index, unit) in units.iter().enumerate() {
            pulse::beat_at(index, 1024);
            for &(which, x, y) in unit {
                self.block(scan, bits, which, x, y)?;
            }
            todo -= 1;
            if todo == 0 {
                if bits.count < 24 {
                    bits.fill();
                }
                // Without a restart marker here, the data is damaged: what
                // was read so far stays.
                if !matches!(bits.marker, Some(0xd0..=0xd7)) {
                    return Ok(());
                }
                bits.restart();
                for &which in &scan.order {
                    self.components[which].dc = 0;
                }
                self.eob_run = 0;
                todo = self.restart_interval;
            }
        }
        Ok(())
    }

    /// Decodes one block of a scan: into samples for a baseline image, into
    /// its frequencies for a progressive one.
    fn block(
        &mut self,
        scan: &Scan,
        bits: &mut Bits<'_>,
        which: usize,
        x: usize,
        y: usize,
    ) -> Result<()> {
        let component = &self.components[which];
        let dc_table = self.dc_tables[component.dc_table].as_ref();
        let ac_table = self.ac_tables[component.ac_table].as_ref();
        if !self.progressive {
            let (Some(dc_table), Some(ac_table)) = (dc_table, ac_table) else {
                return Err(damaged("a scan uses a Huffman table that is not there"));
            };
            let quant = &self.quant[component.tq];
            let mut block = [0i16; 64];
            let dc = baseline(bits, dc_table, ac_table, &mut block, quant, component.dc)?;
            let component = &mut self.components[which];
            component.dc = dc;
            let at = y * 8 * component.stride + x * 8;
            idct(&block, &mut component.samples[at..], component.stride);
            return Ok(());
        }
        let stride = component.stride / 8;
        let at = (y * stride + x) * 64;
        if scan.start == 0 {
            let Some(dc_table) = dc_table else {
                return Err(damaged("a scan uses a Huffman table that is not there"));
            };
            let component = &mut self.components[which];
            let block = &mut component.frequencies[at..at + 64];
            if scan.high == 0 {
                let t = u32::from(bits.decode(dc_table)?);
                if t > 15 {
                    return Err(damaged("a DC code"));
                }
                let dc = component.dc.wrapping_add(bits.signed(t));
                component.dc = dc;
                block[0] = dc.wrapping_mul(1 << scan.low) as i16;
            } else if bits.take(1) == 1 {
                block[0] = block[0].wrapping_add(1 << scan.low);
            }
            return Ok(());
        }
        let Some(ac_table) = ac_table else {
            return Err(damaged("a scan uses a Huffman table that is not there"));
        };
        let block = &mut self.components[which].frequencies[at..at + 64];
        match scan.high {
            0 => first_ac(bits, ac_table, block, scan, &mut self.eob_run),
            _ => refine_ac(bits, ac_table, block, scan, &mut self.eob_run),
        }
    }

    /// Turns the frequencies of a progressive image into samples, as the
    /// last scan left them.
    fn finish_frequencies(&mut self) {
        if !self.progressive {
            return;
        }
        for component in &mut self.components {
            let quant = &self.quant[component.tq];
            let blocks = component.stride / 8;
            for y in 0..component.height.div_ceil(8) {
                pulse::beat_at(y, 8);
                for x in 0..component.width.div_ceil(8) {
                    let at = (y * blocks + x) * 64;
                    let mut block = [0i16; 64];
                    for (k, value) in block.iter_mut().enumerate() {
                        let frequency = i32::from(component.frequencies[at + k]);
                        *value = frequency.wrapping_mul(i32::from(quant[k])) as i16;
                    }
                    let place = y * 8 * component.stride + x * 8;
                    idct(&block, &mut component.samples[place..], component.stride);
                }
            }
            component.frequencies = Vec::new();
        }
    }

    /// The image in RGB: components upsampled to full size and converted,
    /// as `stb_image` does.
    fn to_rgb(&self) -> Image {
        let (width, height) = (self.width, self.height);
        let mut image = Image::black(width, height);
        let count = self.components.len();
        // RGB stored as such: three components with ids R, G and B, or
        // Adobe's marker that says there is no transform, without JFIF's.
        let is_rgb = count == 3 && (self.rgb == 3 || (self.transform == Some(0) && !self.jfif));
        let mut samplers: Vec<Sampler<'_>> = self
            .components
            .iter()
            .map(|c| Sampler::new(c, self.h_max, self.v_max, width))
            .collect();
        let mut lines: Vec<Vec<u8>> = vec![Vec::new(); count];
        let mut row = vec![0u8; width * 3];
        for y in 0..height {
            pulse::beat_at(y, 64);
            for (sampler, line) in samplers.iter_mut().zip(&mut lines) {
                *line = sampler.next_row();
            }
            match count {
                3 if is_rgb => {
                    for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                        pixel.copy_from_slice(&[lines[0][x], lines[1][x], lines[2][x]]);
                    }
                }
                3 => ycbcr_to_rgb(&lines[0], &lines[1], &lines[2], &mut row),
                4 => match self.transform {
                    // CMYK.
                    Some(0) => {
                        for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                            let k = lines[3][x];
                            pixel[0] = blinn(lines[0][x], k);
                            pixel[1] = blinn(lines[1][x], k);
                            pixel[2] = blinn(lines[2][x], k);
                        }
                    }
                    // YCCK.
                    Some(2) => {
                        ycbcr_to_rgb(&lines[0], &lines[1], &lines[2], &mut row);
                        for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                            let k = lines[3][x];
                            for value in pixel.iter_mut() {
                                *value = blinn(255 - *value, k);
                            }
                        }
                    }
                    _ => ycbcr_to_rgb(&lines[0], &lines[1], &lines[2], &mut row),
                },
                _ => {
                    for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                        pixel.fill(lines[0][x]);
                    }
                }
            }
            image.pixels_mut()[y * width * 3..(y + 1) * width * 3].copy_from_slice(&row);
        }
        image
    }
}

/// What a scan's header says.
struct Scan {
    /// The components it has, in order.
    order: Vec<usize>,
    /// The band of frequencies, and the bits of them it sends.
    start: usize,
    end: usize,
    high: u32,
    low: u32,
}

/// Decodes a baseline block into `block`, dequantized, in natural order.
/// Returns the new DC value, from `dc` before it.
fn baseline(
    bits: &mut Bits<'_>,
    dc_table: &Huffman,
    ac_table: &Huffman,
    block: &mut [i16; 64],
    quant: &[u16; 64],
    dc: i32,
) -> Result<i32> {
    let t = u32::from(bits.decode(dc_table)?);
    if t > 15 {
        return Err(damaged("a DC code"));
    }
    let dc = dc.wrapping_add(bits.signed(t));
    block[0] = dc.wrapping_mul(i32::from(quant[0])) as i16;
    let mut k = 1;
    while k < 64 {
        let rs = bits.decode(ac_table)?;
        let (run, size) = (usize::from(rs >> 4), u32::from(rs & 15));
        if size == 0 {
            if rs != 0xf0 {
                break;
            }
            k += 16;
            continue;
        }
        k += run;
        let natural = DEZIGZAG[k.min(79)] as usize;
        k += 1;
        let value = bits.signed(size);
        block[natural] = value.wrapping_mul(i32::from(quant[natural])) as i16;
    }
    Ok(dc)
}

/// The first pass of a band of AC frequencies of a progressive block: their
/// high bits, or a run of blocks that have none in the band.
fn first_ac(
    bits: &mut Bits<'_>,
    table: &Huffman,
    block: &mut [i16],
    scan: &Scan,
    eob_run: &mut u32,
) -> Result<()> {
    if *eob_run > 0 {
        *eob_run -= 1;
        return Ok(());
    }
    let mut k = scan.start;
    while k <= scan.end {
        let rs = bits.decode(table)?;
        let (run, size) = (u32::from(rs >> 4), u32::from(rs & 15));
        if size == 0 {
            if run < 15 {
                *eob_run = (1 << run) - 1 + bits.take(run);
                break;
            }
            k += 16;
            continue;
        }
        k += run as usize;
        let natural = DEZIGZAG[k.min(79)] as usize;
        k += 1;
        block[natural] = bits.signed(size).wrapping_mul(1 << scan.low) as i16;
    }
    Ok(())
}

/// A refining pass over a band of AC frequencies of a progressive block:
/// one more bit of each frequency that has some, and new ones of one bit,
/// as `stb_image` reads them.
fn refine_ac(
    bits: &mut Bits<'_>,
    table: &Huffman,
    block: &mut [i16],
    scan: &Scan,
    eob_run: &mut u32,
) -> Result<()> {
    let bit = 1i16 << scan.low;
    // A frequency that has bits gets one more, away from zero.
    let refine = |bits: &mut Bits<'_>, value: &mut i16| {
        if bits.take(1) == 1 && *value & bit == 0 {
            *value = match *value > 0 {
                true => value.wrapping_add(bit),
                false => value.wrapping_sub(bit),
            };
        }
    };
    if *eob_run > 0 {
        *eob_run -= 1;
        for k in scan.start..=scan.end {
            let value = &mut block[DEZIGZAG[k] as usize];
            if *value != 0 {
                refine(bits, value);
            }
        }
        return Ok(());
    }
    let mut k = scan.start;
    while k <= scan.end {
        let rs = bits.decode(table)?;
        let (mut run, size) = (u32::from(rs >> 4), u32::from(rs & 15));
        let mut new = 0i16;
        if size == 0 {
            if run < 15 {
                *eob_run = (1 << run) - 1 + bits.take(run);
                run = 64;
            }
        } else {
            if size != 1 {
                return Err(damaged("a refining code"));
            }
            new = if bits.take(1) == 1 { bit } else { -bit };
        }
        // Past `run` frequencies that have none yet, refining the others,
        // to where the new one goes.
        while k <= scan.end {
            let value = &mut block[DEZIGZAG[k] as usize];
            k += 1;
            if *value != 0 {
                refine(bits, value);
            } else {
                if run == 0 {
                    *value = new;
                    break;
                }
                run -= 1;
            }
        }
    }
    Ok(())
}

/// The constants of the inverse transform: cosines times 4096, as
/// `stb_image`'s `stbi__f2f` makes them (in C, which truncates the negative
/// ones toward zero).
const C0_541: i32 = 2217;
const C1_847: i32 = -7567;
const C0_765: i32 = 3135;
const C1_175: i32 = 4816;
const C0_298: i32 = 1223;
const C2_053: i32 = 8410;
const C3_072: i32 = 12586;
const C1_501: i32 = 6149;
const C0_899: i32 = -3685;
const C2_562: i32 = -10497;
const C1_961: i32 = -8034;
const C0_390: i32 = -1597;

/// One pass of the inverse transform over eight values: `stb_image`'s
/// version of the IJG's accurate integer one (`jidctint`). Returns the
/// even and odd halves, which the caller adds and subtracts.
#[inline(always)]
fn idct_1d(s: [i32; 8]) -> ([i32; 4], [i32; 4]) {
    let (mut p2, mut p3) = (s[2], s[6]);
    let mut p1 = p2.wrapping_add(p3).wrapping_mul(C0_541);
    let mut t2 = p1.wrapping_add(p3.wrapping_mul(C1_847));
    let mut t3 = p1.wrapping_add(p2.wrapping_mul(C0_765));
    p2 = s[0];
    p3 = s[4];
    let mut t0 = p2.wrapping_add(p3).wrapping_mul(4096);
    let mut t1 = p2.wrapping_sub(p3).wrapping_mul(4096);
    let x0 = t0.wrapping_add(t3);
    let x3 = t0.wrapping_sub(t3);
    let x1 = t1.wrapping_add(t2);
    let x2 = t1.wrapping_sub(t2);
    t0 = s[7];
    t1 = s[5];
    t2 = s[3];
    t3 = s[1];
    p3 = t0.wrapping_add(t2);
    let mut p4 = t1.wrapping_add(t3);
    p1 = t0.wrapping_add(t3);
    p2 = t1.wrapping_add(t2);
    let p5 = p3.wrapping_add(p4).wrapping_mul(C1_175);
    t0 = t0.wrapping_mul(C0_298);
    t1 = t1.wrapping_mul(C2_053);
    t2 = t2.wrapping_mul(C3_072);
    t3 = t3.wrapping_mul(C1_501);
    p1 = p5.wrapping_add(p1.wrapping_mul(C0_899));
    p2 = p5.wrapping_add(p2.wrapping_mul(C2_562));
    p3 = p3.wrapping_mul(C1_961);
    p4 = p4.wrapping_mul(C0_390);
    t3 = t3.wrapping_add(p1.wrapping_add(p4));
    t2 = t2.wrapping_add(p2.wrapping_add(p3));
    t1 = t1.wrapping_add(p2.wrapping_add(p4));
    t0 = t0.wrapping_add(p1.wrapping_add(p3));
    ([x0, x1, x2, x3], [t0, t1, t2, t3])
}

/// The inverse transform of a dequantized block, in natural order, into 8
/// by 8 samples `stride` apart, as `stb_image` computes it to the bit.
fn idct(block: &[i16; 64], out: &mut [u8], stride: usize) {
    let mut values = [0i32; 64];
    for column in 0..8 {
        let at = |row: usize| i32::from(block[row * 8 + column]);
        // A column with nothing but its first value is that, scaled.
        if (1..8).all(|row| block[row * 8 + column] == 0) {
            for row in 0..8 {
                values[row * 8 + column] = at(0).wrapping_mul(4);
            }
            continue;
        }
        let (even, odd) = idct_1d(std::array::from_fn(at));
        let [x0, x1, x2, x3] = even.map(|x| x.wrapping_add(512));
        let [t0, t1, t2, t3] = odd;
        let column_values = [
            x0.wrapping_add(t3),
            x1.wrapping_add(t2),
            x2.wrapping_add(t1),
            x3.wrapping_add(t0),
            x3.wrapping_sub(t0),
            x2.wrapping_sub(t1),
            x1.wrapping_sub(t2),
            x0.wrapping_sub(t3),
        ];
        for (row, value) in column_values.into_iter().enumerate() {
            values[row * 8 + column] = value >> 10;
        }
    }
    for row in 0..8 {
        let line = &values[row * 8..row * 8 + 8];
        let (even, odd) = idct_1d(std::array::from_fn(|i| line[i]));
        // The rounding, and 128 to make the samples unsigned.
        let bias = 65536 + (128 << 17);
        let [x0, x1, x2, x3] = even.map(|x| x.wrapping_add(bias));
        let [t0, t1, t2, t3] = odd;
        let samples = [
            x0.wrapping_add(t3),
            x1.wrapping_add(t2),
            x2.wrapping_add(t1),
            x3.wrapping_add(t0),
            x3.wrapping_sub(t0),
            x2.wrapping_sub(t1),
            x1.wrapping_sub(t2),
            x0.wrapping_sub(t3),
        ];
        let out = &mut out[row * stride..row * stride + 8];
        for (sample, value) in out.iter_mut().zip(samples) {
            *sample = (value >> 17).clamp(0, 255) as u8;
        }
    }
}

/// The rows of a component at the image's full size, one at a time, as
/// `stb_image`'s resampler makes them: a component with half the rows
/// blends the two nearest with weights of three and one, and likewise for
/// half the columns. Other factors repeat samples.
struct Sampler<'a> {
    component: &'a Component,
    /// How many times it is sampled less than the image, across and down.
    hs: usize,
    vs: usize,
    /// Its samples across, and the full width.
    narrow: usize,
    width: usize,
    /// The two rows of samples between which the next row lies.
    near: usize,
    far: usize,
    step: usize,
    position: usize,
}

impl<'a> Sampler<'a> {
    fn new(component: &'a Component, h_max: usize, v_max: usize, width: usize) -> Sampler<'a> {
        let (hs, vs) = (h_max / component.h, v_max / component.v);
        Sampler {
            component,
            hs,
            vs,
            narrow: width.div_ceil(hs),
            width,
            near: 0,
            far: 0,
            step: vs >> 1,
            position: 0,
        }
    }

    /// The next row at full width.
    fn next_row(&mut self) -> Vec<u8> {
        let c = self.component;
        let row = |at: usize| &c.samples[at * c.stride..at * c.stride + self.narrow];
        let bottom = self.step >= self.vs >> 1;
        let (near, far) = match bottom {
            true => (row(self.far), row(self.near)),
            false => (row(self.near), row(self.far)),
        };
        let mut out = vec![0u8; self.narrow * self.hs];
        match (self.hs, self.vs) {
            (1, 1) => out.copy_from_slice(near),
            (1, 2) => {
                for (out, (&a, &b)) in out.iter_mut().zip(near.iter().zip(far)) {
                    *out = ((3 * u32::from(a) + u32::from(b) + 2) >> 2) as u8;
                }
            }
            (2, 1) => upsample_across(near, &mut out),
            (2, 2) => upsample_both(near, far, &mut out),
            (hs, _) => {
                for (out, &sample) in out.chunks_exact_mut(hs).zip(near) {
                    out.fill(sample);
                }
            }
        }
        self.step += 1;
        if self.step >= self.vs {
            self.step = 0;
            self.near = self.far;
            self.position += 1;
            if self.position < c.height {
                self.far += 1;
            }
        }
        out.truncate(self.width);
        out
    }
}

/// Twice the samples across, each new one three parts the nearer one and
/// one part the farther, rounded.
fn upsample_across(input: &[u8], out: &mut [u8]) {
    let w = input.len();
    if w == 1 {
        out[..2].fill(input[0]);
        return;
    }
    let s = |at: usize| u32::from(input[at]);
    out[0] = input[0];
    out[1] = ((s(0) * 3 + s(1) + 2) >> 2) as u8;
    for i in 1..w - 1 {
        let n = 3 * s(i) + 2;
        out[i * 2] = ((n + s(i - 1)) >> 2) as u8;
        out[i * 2 + 1] = ((n + s(i + 1)) >> 2) as u8;
    }
    out[2 * w - 2] = ((s(w - 2) * 3 + s(w - 1) + 2) >> 2) as u8;
    out[2 * w - 1] = input[w - 1];
}

/// Twice the samples across and down: the blend of two rows, then across,
/// with one rounding at the end.
fn upsample_both(near: &[u8], far: &[u8], out: &mut [u8]) {
    let w = near.len();
    let blend = |at: usize| 3 * u32::from(near[at]) + u32::from(far[at]);
    if w == 1 {
        out[..2].fill(((blend(0) + 2) >> 2) as u8);
        return;
    }
    let mut t1 = blend(0);
    out[0] = ((t1 + 2) >> 2) as u8;
    for i in 1..w {
        let t0 = t1;
        t1 = blend(i);
        out[i * 2 - 1] = ((3 * t0 + t1 + 8) >> 4) as u8;
        out[i * 2] = ((3 * t1 + t0 + 8) >> 4) as u8;
    }
    out[w * 2 - 1] = ((t1 + 2) >> 2) as u8;
}

/// YCbCr to RGB in `stb_image`'s fixed point, which its scalar and SIMD
/// paths share: 1.402, -0.71414, -0.34414 and 1.772 times 4096, rounded,
/// times 256.
fn ycbcr_to_rgb(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) {
    let (r_cr, g_cr, g_cb, b_cb) = (1_470_208, -748_800, -360_960, 1_858_048);
    for (i, pixel) in out.chunks_exact_mut(3).enumerate() {
        let y_fixed = (i32::from(y[i]) << 20) + (1 << 19);
        let cr = i32::from(cr[i]) - 128;
        let cb = i32::from(cb[i]) - 128;
        let r = y_fixed.wrapping_add(cr * r_cr);
        let g = y_fixed
            .wrapping_add(cr * g_cr)
            .wrapping_add(((cb * g_cb) as u32 & 0xffff_0000) as i32);
        let b = y_fixed.wrapping_add(cb * b_cb);
        pixel[0] = (r >> 20).clamp(0, 255) as u8;
        pixel[1] = (g >> 20).clamp(0, 255) as u8;
        pixel[2] = (b >> 20).clamp(0, 255) as u8;
    }
}

/// `x * y / 255`, rounded, as `stb_image` multiplies a color by black.
fn blinn(x: u8, y: u8) -> u8 {
    let t = u32::from(x) * u32::from(y) + 128;
    ((t + (t >> 8)) >> 8) as u8
}

/// The orientation an EXIF block (after "Exif\0\0") gives the image: tag
/// 0x0112 of the first directory of its TIFF structure.
fn exif_orientation(tiff: &[u8]) -> Option<u8> {
    let big = match tiff.get(..2)? {
        b"MM" => true,
        b"II" => false,
        _ => return None,
    };
    let u16_at = |at: usize| {
        let bytes: [u8; 2] = tiff.get(at..at + 2)?.try_into().ok()?;
        Some(match big {
            true => u16::from_be_bytes(bytes),
            false => u16::from_le_bytes(bytes),
        })
    };
    let u32_at = |at: usize| {
        let bytes: [u8; 4] = tiff.get(at..at + 4)?.try_into().ok()?;
        Some(match big {
            true => u32::from_be_bytes(bytes),
            false => u32::from_le_bytes(bytes),
        })
    };
    if u16_at(2)? != 42 {
        return None;
    }
    let directory = u32_at(4)? as usize;
    let count = u16_at(directory)? as usize;
    (0..count.min(1024)).find_map(|entry| {
        let at = directory.checked_add(2 + entry * 12)?;
        // A short, one of it, in the first two bytes of the value.
        let fits = u16_at(at)? == 0x0112 && u16_at(at + 2)? == 3 && u32_at(at + 4)? == 1;
        let value = u16_at(at + 8).filter(|_| fits)?;
        u8::try_from(value)
            .ok()
            .filter(|value| (1..=8).contains(value))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_of_one_value_is_flat() {
        // The first frequency alone is a flat block: 8 times the mean.
        let mut block = [0i16; 64];
        block[0] = 80;
        let mut out = [0u8; 64];
        idct(&block, &mut out, 8);
        assert!(out.iter().all(|&sample| sample == 128 + 10), "{out:?}");
        block[0] = -2000;
        idct(&block, &mut out, 8);
        assert!(out.iter().all(|&sample| sample == 0));
    }

    #[test]
    fn chroma_upsampling_blends_neighbors() {
        let mut out = [0u8; 6];
        // The one before the last leans the other way, as in stb_image.
        upsample_across(&[0, 100, 200], &mut out);
        assert_eq!(out, [0, 25, 75, 125, 125, 200]);
        let mut out = [0u8; 4];
        // Rows blend three to one first: 100 and 400, then across.
        upsample_both(&[0, 100], &[100, 100], &mut out);
        assert_eq!(out, [25, 44, 81, 100]);
    }

    #[test]
    fn colors_convert_in_fixed_point() {
        let mut out = [0u8; 9];
        ycbcr_to_rgb(&[128, 0, 255], &[128, 0, 255], &[128, 255, 0], &mut out);
        assert_eq!(out[..3], [128, 128, 128]);
        assert_eq!(out[3..6], [178, 0, 0]);
        assert_eq!(out[6..], [76, 255, 255]);
    }

    #[test]
    fn exif_orientation_is_read_both_ways() {
        let little = [
            b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0,
        ];
        assert_eq!(exif_orientation(&little), Some(6));
        let big = [
            b'M', b'M', 0, 42, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 8, 0, 0,
        ];
        assert_eq!(exif_orientation(&big), Some(8));
        assert_eq!(exif_orientation(&big[..12]), None);
        assert_eq!(exif_orientation(b"XX"), None);
    }
}
