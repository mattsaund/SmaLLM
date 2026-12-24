//! WAV files and raw samples: read into floats of one channel, and written
//! as 16-bit integers, of one channel or several.
//!
//! A WAV file is a RIFF file: `RIFF`, a size, `WAVE`, and then chunks, each
//! a four-letter name, a size and that many bytes, padded to an even number.
//! `fmt ` says how samples are stored and `data` holds them, the channels of
//! a sample one after the other. What comes from the network is read here,
//! so every size is checked against what is there, and nothing panics.

use std::io::{ErrorKind, Read};

use crate::error::{Error, Result};

/// Sound of one channel.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sound {
    /// Samples between -1 and 1.
    pub samples: Vec<f32>,
    /// Samples a second.
    pub rate: u32,
}

impl Sound {
    /// How long it lasts, in seconds.
    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / self.rate.max(1) as f64
    }

    /// The same sound at `rate` samples a second.
    pub fn at_rate(&self, rate: u32) -> Sound {
        Sound {
            samples: super::resample::resample(&self.samples, self.rate, rate),
            rate,
        }
    }
}

/// How raw samples are stored, one after the other with no header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// 16-bit signed integers, little-endian.
    I16,
    /// 32-bit floats, little-endian.
    F32,
}

/// The format codes of `fmt `, and of the extensible format's subformat.
const PCM: u16 = 1;
const FLOAT: u16 = 3;
const EXTENSIBLE: u16 = 0xFFFE;

/// The least size of the data that says nothing about its length. Programs that
/// write into a pipe do not know it when they begin. They write a size of zero,
/// of all ones or, as ALSA's `arecord` does, of about 2 GB.
const ENDLESS: u32 = 0x7FFF_FF00;

/// The longest `fmt ` there may be. It has 40 bytes at most.
const LONGEST_FORMAT: u32 = 1024;

/// Rates outside this are taken for a damaged file.
const RATES: std::ops::RangeInclusive<u32> = 1_000..=768_000;

/// The rate of raw samples in a file, as `smallm speak` writes them and as
/// OpenAI's `pcm16` is: 24 kHz.
pub const RAW_RATE: u32 = 24_000;

/// Reads a WAV file of 8, 16, 24 or 32-bit integers or 32 or 64-bit floats.
/// Several channels are mixed into one, as their average.
pub fn read(mut bytes: &[u8]) -> Result<Sound> {
    let (format, size) = begin(&mut bytes)?;
    let size = size.map_or(bytes.len(), |size| bytes.len().min(size as usize));
    format.decode(&bytes[..size])
}

/// Reads a WAV file up to where its samples begin. Returns their format, and
/// how many bytes they take if the file knows that.
fn begin(input: &mut impl Read) -> Result<(Format, Option<u64>)> {
    let bad = |what: &str| Error::invalid(format!("not a WAV file this can read: {what}"));
    let mut head = Vec::new();
    input.by_ref().take(12).read_to_end(&mut head)?;
    if head.len() < 12 || &head[..4] != b"RIFF" || &head[8..] != b"WAVE" {
        // Compressed sounds are common, and need a decoder this has not.
        let compressed = match head[..] {
            [b'I', b'D', b'3', ..] | [0xFF, 0xE0..=0xFF, ..] => Some("MP3"),
            [b'f', b'L', b'a', b'C', ..] => Some("FLAC"),
            [b'O', b'g', b'g', b'S', ..] => Some("Ogg"),
            _ => None,
        };
        return Err(match compressed {
            Some(name) => Error::invalid(format!("{name} is not read here. Convert it to WAV")),
            None => bad("it does not start with RIFF and WAVE"),
        });
    }
    let mut format = None;
    loop {
        let mut head = Vec::new();
        input.by_ref().take(8).read_to_end(&mut head)?;
        let [name @ .., a, b, c, d] = &head[..] else {
            return Err(bad("it has no data"));
        };
        let size = u32::from_le_bytes([*a, *b, *c, *d]);
        match name {
            _ if name.len() < 4 => return Err(bad("it has no data")),
            b"data" => {
                let format = format.ok_or_else(|| bad("the data comes before its format"))?;
                let known = size != 0 && size < ENDLESS;
                return Ok((format, known.then_some(u64::from(size))));
            }
            b"fmt " if size <= LONGEST_FORMAT => {
                let mut chunk = Vec::new();
                input.by_ref().take(size.into()).read_to_end(&mut chunk)?;
                format = Some(Format::read(&chunk).ok_or_else(|| bad("fmt"))?);
            }
            _ => {
                std::io::copy(&mut input.by_ref().take(size.into()), &mut std::io::sink())?;
            }
        }
        // Chunks have an even size.
        std::io::copy(
            &mut input.by_ref().take((size & 1).into()),
            &mut std::io::sink(),
        )?;
    }
}

/// A WAV file that comes while it is recorded, from a pipe. It gives the
/// samples as they come, mixed into one channel, and waits for more until the
/// file ends.
pub struct Incoming<R> {
    input: R,
    format: Format,
    /// The bytes of samples that are still to come, if the file knows that.
    left: Option<u64>,
    /// The start of a frame whose rest has not come.
    held: Vec<u8>,
}

impl<R: Read> Incoming<R> {
    /// Waits for the start of the file.
    pub fn new(mut input: R) -> Result<Incoming<R>> {
        let (format, left) = begin(&mut input)?;
        Ok(Incoming {
            input,
            format,
            left,
            held: Vec::new(),
        })
    }

    /// Its samples a second.
    pub fn rate(&self) -> u32 {
        self.format.rate
    }
}

impl<R: Read> Iterator for Incoming<R> {
    type Item = Result<Vec<f32>>;

    fn next(&mut self) -> Option<Result<Vec<f32>>> {
        let mut block = [0; 16 * 1024];
        let frame = self.format.frame();
        loop {
            let most = self
                .left
                .map_or(block.len(), |left| block.len().min(left as usize));
            let count = match self.input.read(&mut block[..most]) {
                Ok(0) => return None,
                Ok(count) => count,
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(error) => return Some(Err(error.into())),
            };
            self.left = self.left.map(|left| left - count as u64);
            self.held.extend_from_slice(&block[..count]);
            let whole = self.held.len() / frame * frame;
            if whole > 0 {
                let samples = self.format.samples(&self.held[..whole]);
                self.held.drain(..whole);
                return Some(Ok(samples));
            }
        }
    }
}

/// Reads raw samples of `channels` channels, mixed into one, at `rate`.
pub fn read_raw(bytes: &[u8], encoding: Encoding, rate: u32, channels: u16) -> Result<Sound> {
    let (code, bits) = match encoding {
        Encoding::I16 => (PCM, 16),
        Encoding::F32 => (FLOAT, 32),
    };
    let format = Format {
        code,
        channels,
        rate,
        bits,
    };
    format
        .check()
        .ok_or_else(|| Error::invalid("a rate or channel count out of range"))?;
    format.decode(bytes)
}

/// Reads the bytes of a sound file whose name is `name`: a WAV file, or raw
/// samples of one channel at [`RAW_RATE`], 16-bit if the name ends in
/// `.pcm` or `.raw`, as `smallm speak` writes them, and 32-bit floats if it
/// ends in `.f32`.
pub fn read_named(bytes: &[u8], name: &str) -> Result<Sound> {
    let name = name.to_ascii_lowercase();
    let ends = |ending: &str| name.ends_with(ending);
    if ends(".pcm") || ends(".raw") {
        read_raw(bytes, Encoding::I16, RAW_RATE, 1)
    } else if ends(".f32") {
        read_raw(bytes, Encoding::F32, RAW_RATE, 1)
    } else {
        read(bytes)
    }
}

/// What `fmt ` says.
#[derive(Clone, Copy)]
struct Format {
    code: u16,
    channels: u16,
    rate: u32,
    bits: u16,
}

impl Format {
    fn read(chunk: &[u8]) -> Option<Format> {
        let u16_at = |at: usize| Some(u16::from_le_bytes(chunk.get(at..at + 2)?.try_into().ok()?));
        let u32_at = |at: usize| Some(u32::from_le_bytes(chunk.get(at..at + 4)?.try_into().ok()?));
        let mut code = u16_at(0)?;
        // The extensible format names the real one first in its GUID.
        if code == EXTENSIBLE {
            code = u16_at(24)?;
        }
        let format = Format {
            code,
            channels: u16_at(2)?,
            rate: u32_at(4)?,
            bits: u16_at(14)?,
        };
        format.check()
    }

    /// The format, if it is one that can be read.
    fn check(self) -> Option<Format> {
        let known = matches!(
            (self.code, self.bits),
            (PCM, 8 | 16 | 24 | 32) | (FLOAT, 32 | 64)
        );
        let fits = (1..=64).contains(&self.channels) && RATES.contains(&self.rate);
        (known && fits).then_some(self)
    }

    /// The bytes of a sample of every channel.
    fn frame(self) -> usize {
        self.bits as usize / 8 * self.channels as usize
    }

    /// The sound that `data` holds.
    fn decode(self, data: &[u8]) -> Result<Sound> {
        let samples = self.samples(data);
        if samples.is_empty() {
            return Err(Error::invalid("the sound has no samples"));
        }
        Ok(Sound {
            samples,
            rate: self.rate,
        })
    }

    /// The samples of `data`, mixed into one channel. A frame cut short at
    /// the end is left out.
    fn samples(self, data: &[u8]) -> Vec<f32> {
        let width = self.bits as usize / 8;
        let channels = self.channels as usize;
        let value = |bytes: &[u8]| -> f32 {
            match (self.code, width) {
                (PCM, 1) => (bytes[0] as f32 - 128.0) / 128.0,
                (PCM, 2) => i16::from_le_bytes([bytes[0], bytes[1]]) as f32 / 32768.0,
                (PCM, 3) => {
                    let whole = i32::from_le_bytes([0, bytes[0], bytes[1], bytes[2]]) >> 8;
                    whole as f32 / 8_388_608.0
                }
                (PCM, _) => {
                    let whole = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    whole as f32 / 2_147_483_648.0
                }
                (_, 4) => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                _ => {
                    let mut eight = [0; 8];
                    eight.copy_from_slice(&bytes[..8]);
                    f64::from_le_bytes(eight) as f32
                }
            }
        };
        let samples = data.chunks_exact(self.frame()).map(|frame| {
            let sum: f32 = frame.chunks_exact(width).map(value).sum();
            sum / channels as f32
        });
        samples.collect()
    }
}

/// A sample as a 16-bit integer, as llama.cpp writes it: scaled by 32,767,
/// kept in range, and cut toward zero.
fn to_i16(sample: f32) -> i16 {
    (sample as f64 * 32767.0).clamp(-32768.0, 32767.0) as i16
}

/// Samples as 16-bit little-endian integers, with no header.
pub fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|&s| to_i16(s).to_le_bytes())
        .collect()
}

/// A WAV file of one channel of 16-bit samples at `rate`.
pub fn write(samples: &[f32], rate: u32) -> Vec<u8> {
    write_channels(samples, rate, 1)
}

/// A WAV file of `channels` channels of 16-bit samples at `rate`. The
/// samples of the channels alternate in `samples`, as they do in the file:
/// left and right, for two. A frame cut short at the end is left out, and
/// zero channels are taken for one.
pub fn write_channels(samples: &[f32], rate: u32, channels: u16) -> Vec<u8> {
    let whole = samples.len() - samples.len() % channels.max(1) as usize;
    let mut out = header(rate, channels, Some((2 * whole) as u32));
    out.extend_from_slice(&pcm16(&samples[..whole]));
    out
}

/// The start of a WAV file of 16-bit samples at `rate`, up to where they
/// begin. There are `bytes` bytes of them. `None` is for a stream, whose
/// length nobody knows when it starts: its sizes are the largest there are,
/// as FFmpeg writes them into a pipe, and players read on to the end.
pub fn header(rate: u32, channels: u16, bytes: Option<u32>) -> Vec<u8> {
    let channels = channels.max(1);
    let frame = 2 * u32::from(channels);
    let size = bytes.map_or(u32::MAX, |bytes| bytes.saturating_add(36));
    let mut out = Vec::with_capacity(44 + bytes.unwrap_or(0) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&PCM.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&rate.wrapping_mul(frame).to_le_bytes());
    out.extend_from_slice(&(frame as u16).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&bytes.unwrap_or(u32::MAX).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A WAV file with the given format fields and data.
    fn file(code: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut out = b"RIFF\0\0\0\0WAVE".to_vec();
        // A chunk that is skipped, of odd size.
        out.extend_from_slice(b"LIST\x03\0\0\0abc\0");
        out.extend_from_slice(b"fmt \x10\0\0\0");
        out.extend_from_slice(&code.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * channels as u32 * bits as u32 / 8).to_le_bytes());
        out.extend_from_slice(&(channels * bits / 8).to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn written_files_read_back() {
        let samples = [0.0, 0.5, -0.5, 1.0, -1.0, 2.0];
        let bytes = write(&samples, 24_000);
        assert_eq!(bytes.len(), 44 + 12);
        let sound = read(&bytes).unwrap();
        assert_eq!(sound.rate, 24_000);
        let want = [0.0, 16383.0, -16383.0, 32767.0, -32767.0, 32767.0].map(|v| v / 32768.0);
        assert_eq!(sound.samples, want);
        assert_eq!(&pcm16(&samples)[..4], &[0, 0, 0xFF, 0x3F]);
    }

    #[test]
    fn a_stream_starts_without_its_length() {
        let samples = [0.5, -0.5, 0.25];
        let mut bytes = header(24_000, 1, None);
        assert_eq!(bytes[4..8], [0xFF; 4]);
        assert_eq!(bytes[40..44], [0xFF; 4]);
        bytes.extend(pcm16(&samples));
        // All that follows is its sound.
        let whole = write(&samples, 24_000);
        assert_eq!(read(&bytes).unwrap(), read(&whole).unwrap());
        assert_eq!(bytes[8..40], whole[8..40]);
        assert_eq!(header(24_000, 1, Some(6)), whole[..44]);
    }

    #[test]
    fn a_recording_is_read_while_it_is_made() {
        /// Gives the bytes a few at a time, as a pipe does.
        struct Pipe<'a>(&'a [u8], usize);
        impl Read for Pipe<'_> {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                let most = out.len().min(self.1);
                self.0.read(&mut out[..most])
            }
        }
        let samples: Vec<f32> = (0..50).map(|n| n as f32 / 64.0).collect();
        let known = write_channels(&samples, 48_000, 2);
        let whole = read(&known).unwrap();
        // One that knows its length may have more after the sound. Others go
        // on to the end.
        let mut tagged = known.clone();
        tagged.extend_from_slice(b"LIST\x04\0\0\0abcd");
        let endless = |size: u32| {
            let mut bytes = known.clone();
            bytes[40..44].copy_from_slice(&size.to_le_bytes());
            bytes
        };
        for bytes in [tagged, endless(0), endless(u32::MAX), endless(0x7FFF_FF00)] {
            assert_eq!(read(&bytes).unwrap(), whole);
            for piece in [1, 3, 7, 1000] {
                let incoming = Incoming::new(Pipe(&bytes, piece)).unwrap();
                assert_eq!(incoming.rate(), 48_000);
                let samples: Vec<Vec<f32>> = incoming.map(|piece| piece.unwrap()).collect();
                assert_eq!(samples.concat(), whole.samples, "{piece} bytes at a time");
            }
        }
        assert!(Incoming::new(&known[..40]).is_err());
        assert!(
            Incoming::new(&b"ID3\x04"[..])
                .err()
                .unwrap()
                .to_string()
                .contains("MP3")
        );
    }

    #[test]
    fn files_of_two_channels_are_written() {
        // Left and right alternate: a frame cut short is left out.
        let samples = [0.5, -0.5, 1.0, 0.0, 0.25];
        let bytes = write_channels(&samples, 48_000, 2);
        assert_eq!(bytes.len(), 44 + 8);
        let field = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let short = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        // Two channels, 48,000 frames a second of four bytes each.
        assert_eq!(
            (short(22), field(24), field(28), short(32)),
            (2, 48_000, 192_000, 4)
        );
        assert_eq!(field(40), 8);
        // Read back, the channels are mixed into one.
        let sound = read(&bytes).unwrap();
        assert_eq!(sound.rate, 48_000);
        assert_eq!(sound.samples, [0.0, 32767.0 / 2.0 / 32768.0]);
        // One channel is what `write` makes.
        assert_eq!(write_channels(&samples, 24_000, 1), write(&samples, 24_000));
    }

    #[test]
    fn every_format_is_read_and_channels_are_mixed() {
        let rate = 16_000;
        let cases: [(u16, u16, Vec<u8>, f32); 6] = [
            (PCM, 8, vec![192, 64], 0.0),
            (
                PCM,
                16,
                [16384i16, 0].iter().flat_map(|v| v.to_le_bytes()).collect(),
                0.25,
            ),
            (PCM, 24, vec![0, 0, 0x40, 0, 0, 0xC0], 0.0),
            (
                PCM,
                32,
                [i32::MIN, 0].iter().flat_map(|v| v.to_le_bytes()).collect(),
                -0.5,
            ),
            (
                FLOAT,
                32,
                [0.5f32, 0.25]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
                0.375,
            ),
            (
                FLOAT,
                64,
                [-1.0f64, 0.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
                -0.5,
            ),
        ];
        for (code, bits, data, want) in cases {
            let sound = read(&file(code, 2, rate, bits, &data)).unwrap();
            assert_eq!(sound.samples, [want], "{code} {bits}");
            assert_eq!(sound.rate, rate);
        }
        // The extensible format, with float samples.
        let mut bytes = file(EXTENSIBLE, 1, rate, 32, &0.75f32.to_le_bytes());
        let fmt = bytes.windows(4).position(|w| w == b"fmt ").unwrap();
        bytes.splice(fmt + 4..fmt + 8, 40u32.to_le_bytes());
        let mut extra = vec![22, 0, 32, 0, 4, 0, 0, 0];
        extra.extend_from_slice(&FLOAT.to_le_bytes());
        extra.extend_from_slice(&[0; 14]);
        bytes.splice(fmt + 24..fmt + 24, extra);
        assert_eq!(read(&bytes).unwrap().samples, [0.75]);
        // Raw samples.
        let raw: Vec<u8> = [1000i16, -1000, 2000, 0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let sound = read_raw(&raw, Encoding::I16, 8_000, 2).unwrap();
        assert_eq!(sound.samples, [0.0, 1000.0 / 32768.0]);
        assert_eq!(sound.seconds(), 2.0 / 8_000.0);
        let raw = 0.5f32.to_le_bytes();
        assert_eq!(
            read_raw(&raw, Encoding::F32, 16_000, 1).unwrap().samples,
            [0.5]
        );
        // Files are told apart by their names: raw samples at 24 kHz, or WAV.
        let speech = [0.5, -0.25];
        let sound = read_named(&pcm16(&speech), "speech.PCM").unwrap();
        assert_eq!((sound.rate, sound.samples.len()), (RAW_RATE, 2));
        let sound = read_named(&write(&speech, 16_000), "speech.wav").unwrap();
        assert_eq!((sound.rate, sound.samples.len()), (16_000, 2));
        let floats: Vec<u8> = speech.iter().flat_map(|v: &f32| v.to_le_bytes()).collect();
        assert_eq!(read_named(&floats, "speech.f32").unwrap().samples, speech);
        assert!(read_named(&pcm16(&speech), "speech.wav").is_err());
    }

    #[test]
    fn damaged_files_are_refused_without_panics() {
        let good = file(PCM, 1, 16_000, 16, &[1, 2, 3, 4]);
        assert!(read(&good).is_ok());
        assert!(read(b"RIFF").is_err());
        assert!(read(&good[..good.len() - 4]).is_err());
        for (code, channels, rate, bits) in [
            (2, 1, 16_000, 16),
            (PCM, 0, 16_000, 16),
            (PCM, 1, 10, 16),
            (PCM, 1, 16_000, 12),
            (FLOAT, 1, 16_000, 16),
        ] {
            assert!(read(&file(code, channels, rate, bits, &[0; 8])).is_err());
        }
        assert!(read_raw(&[1], Encoding::I16, 16_000, 1).is_err());
        assert!(read_raw(&[0; 4], Encoding::I16, 0, 1).is_err());
        // Compressed sounds are named in the error.
        for (start, name) in [
            (&b"ID3\x04"[..], "MP3"),
            (b"\xFF\xFB\x90", "MP3"),
            (b"fLaC", "FLAC"),
        ] {
            let error = read(start).unwrap_err().to_string();
            assert!(error.contains(name), "{error}");
        }
        // Every cut and every changed byte.
        for end in 0..good.len() {
            let _ = read(&good[..end]);
        }
        for at in 0..good.len() {
            for value in [0, 0x7F, 0xFF] {
                let mut bytes = good.clone();
                bytes[at] = value;
                let _ = read(&bytes);
            }
        }
    }
}
