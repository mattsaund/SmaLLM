//! DEFLATE (RFC 1951) in zlib's wrapper (RFC 1950): how PNG files compress
//! their pixels.
//!
//! A stream is a series of blocks. A block is stored as it is, or coded with
//! Huffman codes: literal bytes, and copies of what came before, each a
//! length and a distance back. The codes are fixed, or described at the
//! start of the block by code lengths, which are themselves Huffman coded.
//!
//! Codes are read through a table of the next ten bits, which holds every
//! code that short. Longer ones, which are rare, are read a bit at a time.
//! Bits come least significant first, and a code's bits most significant
//! first, so the table is indexed by the bits as they come.
//!
//! The input is untrusted. Every read is checked, and the output never grows
//! past what the image needs.

use crate::error::{Error, Result};
use crate::pulse;

/// Bits that the table of a code is indexed by.
const FAST_BITS: u32 = 10;

/// The longest code DEFLATE allows.
const MAX_BITS: usize = 15;

/// The base length of each length symbol from 257, and its extra bits.
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// The base distance of each distance symbol, and its extra bits.
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// The order in which the lengths of the code-length code are given.
const CLEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// The error for a stream that does not decode.
fn damaged(what: &str) -> Error {
    Error::invalid(format!("the image's compressed data is damaged: {what}"))
}

/// Reads bits, least significant first.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    /// Bits read ahead, the next one lowest.
    held: u64,
    count: u32,
    /// Bits handed out past the end of the data, which were zeros.
    over: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Bits<'a> {
        Bits {
            data,
            at: 0,
            held: 0,
            count: 0,
            over: 0,
        }
    }

    /// Fills the bits read ahead to at least 32, with zeros past the end.
    #[inline]
    fn refill(&mut self) {
        while self.count <= 56 {
            let byte = match self.data.get(self.at) {
                Some(&byte) => byte,
                None if self.count >= 32 => return,
                None => {
                    self.over += 8;
                    0
                }
            };
            self.at += 1;
            self.held |= u64::from(byte) << self.count;
            self.count += 8;
        }
    }

    /// The next `n` bits without taking them, `n` up to 32.
    #[inline]
    fn peek(&mut self, n: u32) -> u32 {
        if self.count < n {
            self.refill();
        }
        (self.held & ((1u64 << n) - 1)) as u32
    }

    /// Takes `n` bits that were peeked. Fails where they run past the end.
    #[inline]
    fn consume(&mut self, n: u32) -> Result<()> {
        self.held >>= n;
        self.count -= n;
        // Zeros that filled in past the end and were taken mean the data
        // ended early.
        if self.over > self.count {
            return Err(damaged("it ends early"));
        }
        Ok(())
    }

    /// Takes the next `n` bits, `n` up to 32.
    #[inline]
    fn take(&mut self, n: u32) -> Result<u32> {
        let value = self.peek(n);
        self.consume(n)?;
        Ok(value)
    }

    /// Skips to the next whole byte and gives back the bytes read ahead.
    /// Returns where that byte is in the data.
    fn align(&mut self) -> usize {
        self.at -= (self.count / 8) as usize;
        self.held = 0;
        self.count = 0;
        self.over = 0;
        self.at
    }
}

/// A Huffman code: a table of the codes up to [`FAST_BITS`] long, and what
/// a canonical code is decoded with.
struct Huffman {
    /// For each value of the next bits: the symbol and the code's length,
    /// `len << 9 | symbol`, or zero where the code is longer.
    fast: Vec<u16>,
    /// How many codes there are of each length.
    counts: [u16; MAX_BITS + 1],
    /// The symbols, by the length of their code and then by value.
    symbols: Vec<u16>,
}

impl Huffman {
    /// The code of symbols with these code lengths, zero for unused. Fails
    /// where the lengths describe no prefix code.
    fn new(lengths: &[u8]) -> Result<Huffman> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &length in lengths {
            counts[length as usize] += 1;
        }
        counts[0] = 0;
        // More codes of a length than there is room for is no code.
        let mut room = 1i32;
        for &count in &counts[1..] {
            room = room * 2 - i32::from(count);
            if room < 0 {
                return Err(damaged("a code is oversubscribed"));
            }
        }
        let mut offsets = [0u16; MAX_BITS + 2];
        for length in 1..=MAX_BITS {
            offsets[length + 1] = offsets[length] + counts[length];
        }
        let mut symbols = vec![0u16; lengths.len()];
        let mut next = offsets;
        for (symbol, &length) in lengths.iter().enumerate() {
            if length > 0 {
                symbols[next[length as usize] as usize] = symbol as u16;
                next[length as usize] += 1;
            }
        }
        // The table: each short code, reversed, repeated over the bits after
        // it.
        let mut fast = vec![0u16; 1 << FAST_BITS];
        let mut code = 0u32;
        let mut index = 0usize;
        for length in 1..=MAX_BITS as u32 {
            for _ in 0..counts[length as usize] {
                if length <= FAST_BITS {
                    let reversed = code.reverse_bits() >> (32 - length);
                    let entry = (length << 9) as u16 | symbols[index];
                    let mut at = reversed as usize;
                    while at < fast.len() {
                        fast[at] = entry;
                        at += 1 << length;
                    }
                }
                code += 1;
                index += 1;
            }
            code <<= 1;
        }
        Ok(Huffman {
            fast,
            counts,
            symbols,
        })
    }

    /// Reads one symbol.
    #[inline]
    fn decode(&self, bits: &mut Bits<'_>) -> Result<u16> {
        let entry = self.fast[bits.peek(FAST_BITS) as usize];
        if entry != 0 {
            bits.consume(u32::from(entry >> 9))?;
            return Ok(entry & 0x1ff);
        }
        self.decode_slowly(bits)
    }

    /// Reads a symbol a bit at a time, for codes past the table.
    fn decode_slowly(&self, bits: &mut Bits<'_>) -> Result<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for length in 1..=MAX_BITS {
            code |= bits.take(1)? as i32;
            let count = i32::from(self.counts[length]);
            if code - first < count {
                let at = (index + code - first) as usize;
                return self
                    .symbols
                    .get(at)
                    .copied()
                    .ok_or_else(|| damaged("a code is out of range"));
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(damaged("a code is not in its table"))
    }
}

/// Decompresses a zlib stream into at most `limit` bytes. Data past the
/// limit is not decoded. Fails on a damaged stream, or one that holds less
/// than `limit` bytes.
pub(super) fn inflate_zlib(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let [cmf, flg, ..] = *data else {
        return Err(damaged("there is no header"));
    };
    if cmf & 0x0f != 8 || (u16::from(cmf) << 8 | u16::from(flg)) % 31 != 0 {
        return Err(damaged("the header is not zlib's"));
    }
    if flg & 0x20 != 0 {
        return Err(damaged("it needs a preset dictionary"));
    }
    let mut out = Vec::with_capacity(limit);
    inflate(&data[2..], limit, &mut out)?;
    if out.len() < limit {
        return Err(damaged("it holds fewer pixels than the image"));
    }
    Ok(out)
}

/// Decompresses raw DEFLATE data into `out`, up to `limit` bytes.
fn inflate(data: &[u8], limit: usize, out: &mut Vec<u8>) -> Result<()> {
    let mut bits = Bits::new(data);
    loop {
        // A block is some ten thousand bytes in most files.
        pulse::beat_within();
        let last = bits.take(1)? == 1;
        match bits.take(2)? {
            0 => {
                // A stored block starts at a byte, with its length and the
                // length's complement.
                let start = bits.align();
                let header = data.get(start..start + 4);
                let header = header.ok_or_else(|| damaged("it ends early"))?;
                let len = u16::from_le_bytes([header[0], header[1]]);
                let nlen = u16::from_le_bytes([header[2], header[3]]);
                if len != !nlen {
                    return Err(damaged("a stored block's length"));
                }
                let (from, to) = (start + 4, start + 4 + len as usize);
                let stored = data.get(from..to);
                let stored = stored.ok_or_else(|| damaged("a stored block runs past the end"))?;
                let room = limit - out.len();
                out.extend_from_slice(&stored[..stored.len().min(room)]);
                bits.at = to;
            }
            1 => {
                let (literals, distances) = fixed_codes()?;
                codes(&mut bits, &literals, &distances, limit, out)?;
            }
            2 => {
                let (literals, distances) = dynamic_codes(&mut bits)?;
                codes(&mut bits, &literals, &distances, limit, out)?;
            }
            _ => return Err(damaged("a block of an unknown kind")),
        }
        if last || out.len() >= limit {
            return Ok(());
        }
    }
}

/// The fixed codes of blocks of kind 1.
fn fixed_codes() -> Result<(Huffman, Huffman)> {
    let mut lengths = [0u8; 288];
    lengths[..144].fill(8);
    lengths[144..256].fill(9);
    lengths[256..280].fill(7);
    lengths[280..].fill(8);
    Ok((Huffman::new(&lengths)?, Huffman::new(&[5; 30])?))
}

/// Reads the codes that a block of kind 2 describes.
fn dynamic_codes(bits: &mut Bits<'_>) -> Result<(Huffman, Huffman)> {
    let literals = bits.take(5)? as usize + 257;
    let distances = bits.take(5)? as usize + 1;
    let code_lengths = bits.take(4)? as usize + 4;
    if literals > 286 || distances > 30 {
        return Err(damaged("too many codes"));
    }
    let mut clens = [0u8; 19];
    for &at in &CLEN_ORDER[..code_lengths] {
        clens[at] = bits.take(3)? as u8;
    }
    let clen_code = Huffman::new(&clens)?;
    let mut lengths = vec![0u8; literals + distances];
    let mut at = 0;
    while at < lengths.len() {
        let symbol = clen_code.decode(bits)?;
        let (value, repeat) = match symbol {
            0..=15 => (symbol as u8, 1),
            16 => match at.checked_sub(1) {
                Some(before) => (lengths[before], 3 + bits.take(2)? as usize),
                None => return Err(damaged("a length repeats nothing")),
            },
            17 => (0, 3 + bits.take(3)? as usize),
            18 => (0, 11 + bits.take(7)? as usize),
            _ => return Err(damaged("a code length symbol")),
        };
        if at + repeat > lengths.len() {
            return Err(damaged("code lengths run over"));
        }
        lengths[at..at + repeat].fill(value);
        at += repeat;
    }
    if lengths[256] == 0 {
        return Err(damaged("a block without an end"));
    }
    let (literal_lengths, distance_lengths) = lengths.split_at(literals);
    Ok((
        Huffman::new(literal_lengths)?,
        Huffman::new(distance_lengths)?,
    ))
}

/// Decodes the literals and copies of a block, up to the end of the block
/// or `limit` bytes of output.
fn codes(
    bits: &mut Bits<'_>,
    literals: &Huffman,
    distances: &Huffman,
    limit: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    loop {
        let symbol = literals.decode(bits)? as usize;
        if symbol < 256 {
            if out.len() >= limit {
                return Ok(());
            }
            out.push(symbol as u8);
            continue;
        }
        if symbol == 256 {
            return Ok(());
        }
        let index = symbol - 257;
        let (Some(&base), Some(&extra)) = (LENGTH_BASE.get(index), LENGTH_EXTRA.get(index)) else {
            return Err(damaged("a length symbol"));
        };
        let length = base as usize + bits.take(u32::from(extra))? as usize;
        let index = distances.decode(bits)? as usize;
        let (Some(&base), Some(&extra)) = (DIST_BASE.get(index), DIST_EXTRA.get(index)) else {
            return Err(damaged("a distance symbol"));
        };
        let distance = base as usize + bits.take(u32::from(extra))? as usize;
        if distance > out.len() {
            return Err(damaged("a copy reaches before the start"));
        }
        let length = length.min(limit - out.len());
        let from = out.len() - distance;
        // A copy may overlap what it makes, so it goes a byte at a time
        // unless it does not.
        if distance >= length {
            out.extend_from_within(from..from + length);
        } else {
            for at in from..from + length {
                let byte = out[at];
                out.push(byte);
            }
        }
        if out.len() >= limit {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A zlib stream of one stored block.
    fn stored(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01, 0x01];
        let len = data.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn stored_blocks_come_out_as_they_are() {
        assert_eq!(inflate_zlib(&stored(b"hello"), 5).unwrap(), b"hello");
        // What the image does not need is left.
        assert_eq!(inflate_zlib(&stored(b"hello"), 3).unwrap(), b"hel");
        assert!(inflate_zlib(&stored(b"hello"), 6).is_err());
        let mut bad = stored(b"hello");
        bad[5] ^= 1;
        assert!(inflate_zlib(&bad, 5).is_err());
    }

    #[test]
    fn compressed_streams_decode() {
        // zlib.compress(b"abcabcabcabcabcabc x" * 3, 9), from Python.
        let data = [
            0x78, 0xda, 0x4b, 0x4c, 0x4a, 0x4e, 0x44, 0x45, 0x0a, 0x15, 0x89, 0x44, 0x8a, 0x01,
            0x00, 0xb1, 0x28, 0x16, 0x75,
        ];
        let expected = b"abcabcabcabcabcabc x".repeat(3);
        assert_eq!(inflate_zlib(&data, expected.len()).unwrap(), expected);
        // Cut short, it fails, or has what was asked for before the cut.
        for end in 2..data.len() - 4 {
            match inflate_zlib(&data[..end], expected.len()) {
                Ok(out) => assert_eq!(out, expected, "{end}"),
                Err(_) => assert!(end < data.len() - 5, "{end}"),
            }
        }
        assert!(inflate_zlib(&data[..8], expected.len()).is_err());
    }

    #[test]
    fn damaged_streams_fail_without_harm() {
        let data = [
            0x78, 0xda, 0x4b, 0x4c, 0x4a, 0x4e, 0x44, 0x45, 0x0a, 0x15, 0x89, 0x44, 0x8a, 0x01,
            0x00, 0xb1, 0x28, 0x16, 0x75,
        ];
        for at in 0..data.len() {
            for bit in 0..8 {
                let mut bad = data;
                bad[at] ^= 1 << bit;
                let _ = inflate_zlib(&bad, 60);
            }
        }
        assert!(inflate_zlib(&[0x78], 1).is_err());
        assert!(inflate_zlib(&[0x79, 0x9c, 0x00], 1).is_err());
    }
}
