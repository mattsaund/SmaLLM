//! Saving a session's context to a file, and loading it again.
//!
//! Reading a long prompt takes a while on a small machine, a minute for two
//! thousand tokens on some boards. A saved context is back as fast as the
//! file is read. What is saved is what the model keeps of the tokens: the
//! key/value cache, convolution states and recurrent states, as they are.
//!
//! A file belongs to one model, and to how the session was set up. Both are
//! checked by a fingerprint. The file is not trusted otherwise: what it says
//! is checked against the session before it is used, and a file that ends
//! early leaves an empty context. So does one that was damaged on the drive,
//! which its checksum tells.

use std::io::{Read, Write};
use std::sync::Arc;

use super::adapter::{Applied, Scales};
use super::config::Config;
use super::context::Whole;
use super::media::{Canvas, Layout, Media, Span, is_media};
use super::session::{NO_TOKEN, Session};
use crate::checksum::Summed;
use crate::error::{Error, Result};
use crate::pulse;

/// What a file starts with. The version of the layout follows.
const MAGIC: &[u8; 7] = b"smallm\x00";

/// The version. Files of the first one have no checksum, and are the same
/// otherwise.
const VERSION: u8 = 2;

/// What a part of a context starts with, and the version of its layout.
const PART: &[u8; 8] = b"smallmp\x01";

/// What it ends with.
const END: u32 = 0x5d5d_5d5d;

/// What comes before the media of a context that holds some, in the place
/// of the end. A file without media ends as files did before there was any.
const MEDIA: u32 = 0x6d65_6469;

/// The same for the scales that adapters had, in a model that has some.
const ADAPTED: u32 = 0x6164_6170;

/// The longest note kept with a context.
const MAX_NOTE: u64 = 64 << 20;

/// Writes numbers and slices of them, in little-endian order.
pub(super) struct Writer<'a> {
    out: &'a mut dyn Write,
    /// Reused between slices.
    buffer: Vec<u8>,
}

impl<'a> Writer<'a> {
    pub fn over(out: &'a mut dyn Write) -> Writer<'a> {
        Writer {
            out,
            buffer: Vec::new(),
        }
    }

    pub fn u32(&mut self, value: u32) -> Result<()> {
        Ok(self.out.write_all(&value.to_le_bytes())?)
    }

    pub fn u64(&mut self, value: u64) -> Result<()> {
        Ok(self.out.write_all(&value.to_le_bytes())?)
    }

    /// Writes `values`, each as the bytes that `bytes` makes of it.
    fn slice<T: Copy, const N: usize>(
        &mut self,
        values: &[T],
        bytes: impl Fn(T) -> [u8; N],
    ) -> Result<()> {
        for part in values.chunks(1 << 14) {
            self.buffer.clear();
            self.buffer
                .extend(part.iter().flat_map(|&value| bytes(value)));
            self.out.write_all(&self.buffer)?;
            pulse::beat_within();
        }
        Ok(())
    }

    pub fn u16s(&mut self, values: &[u16]) -> Result<()> {
        self.slice(values, u16::to_le_bytes)
    }

    pub fn u32s(&mut self, values: &[u32]) -> Result<()> {
        self.slice(values, u32::to_le_bytes)
    }

    pub fn i8s(&mut self, values: &[i8]) -> Result<()> {
        self.slice(values, i8::to_le_bytes)
    }

    pub fn u8s(&mut self, values: &[u8]) -> Result<()> {
        Ok(self.out.write_all(values)?)
    }

    pub fn f32s(&mut self, values: &[f32]) -> Result<()> {
        self.slice(values, f32::to_le_bytes)
    }
}

/// Reads what [`Writer`] wrote.
pub(super) struct Reader<'a> {
    input: &'a mut dyn Read,
    buffer: Vec<u8>,
}

impl<'a> Reader<'a> {
    pub fn over(input: &'a mut dyn Read) -> Reader<'a> {
        Reader {
            input,
            buffer: Vec::new(),
        }
    }

    pub fn u32(&mut self) -> Result<u32> {
        let mut bytes = [0; 4];
        self.input.read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    pub fn u64(&mut self) -> Result<u64> {
        let mut bytes = [0; 8];
        self.input.read_exact(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    /// A number that is 0 or 1.
    pub fn mark(&mut self) -> Result<bool> {
        match self.u32()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(damaged()),
        }
    }

    /// A number that must not be above `limit`.
    pub fn count(&mut self, limit: usize) -> Result<usize> {
        let value = self.u64()?;
        match usize::try_from(value) {
            Ok(value) if value <= limit => Ok(value),
            _ => Err(damaged()),
        }
    }

    fn slice<T, const N: usize>(
        &mut self,
        values: &mut [T],
        from: impl Fn([u8; N]) -> T,
    ) -> Result<()> {
        for part in values.chunks_mut(1 << 14) {
            self.buffer.resize(part.len() * N, 0);
            self.input.read_exact(&mut self.buffer)?;
            pulse::beat_within();
            for (value, bytes) in part.iter_mut().zip(self.buffer.chunks_exact(N)) {
                *value = from(bytes.try_into().expect("chunks are whole"));
            }
        }
        Ok(())
    }

    pub fn u16s(&mut self, values: &mut [u16]) -> Result<()> {
        self.slice(values, u16::from_le_bytes)
    }

    pub fn u32s(&mut self, values: &mut [u32]) -> Result<()> {
        self.slice(values, u32::from_le_bytes)
    }

    pub fn i8s(&mut self, values: &mut [i8]) -> Result<()> {
        self.slice(values, i8::from_le_bytes)
    }

    pub fn u8s(&mut self, values: &mut [u8]) -> Result<()> {
        Ok(self.input.read_exact(values)?)
    }

    pub fn f32s(&mut self, values: &mut [f32]) -> Result<()> {
        self.slice(values, f32::from_le_bytes)
    }
}

/// The error for a file whose contents do not add up.
pub(super) fn damaged() -> Error {
    Error::invalid("the saved context is damaged")
}

/// A hash of what a saved context depends on.
#[derive(Clone, Copy)]
pub(super) struct Fingerprint(pub u64);

impl Fingerprint {
    pub fn new() -> Fingerprint {
        Fingerprint(0xcbf2_9ce4_8422_2325)
    }

    /// Adds bytes to the hash (FNV-1a).
    pub fn add(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

impl Session {
    /// Writes the context to `out`, to be loaded by
    /// [`restore`](Self::restore). `note` is kept with it, for the caller's own use.
    ///
    /// The file takes what the context takes in memory, such as 32 KB per
    /// token for Llama 3.2 1B.
    ///
    /// Whoever writes over an older file does well to use
    /// [`files::replace`](crate::files::replace), which leaves that one as it is
    /// if the power goes meanwhile.
    pub fn save(&self, out: &mut impl Write, note: &[u8]) -> Result<()> {
        let mut out = Summed::new(out);
        let mut writer = Writer::over(&mut out);
        writer.out.write_all(MAGIC)?;
        writer.out.write_all(&[VERSION])?;
        writer.u64(self.fingerprint().0)?;
        writer.u64(note.len() as u64)?;
        writer.out.write_all(note)?;
        writer.u64(self.tokens().len() as u64)?;
        writer.u32s(self.tokens())?;
        self.write_context(None, &mut writer)?;
        let sum = out.sum.value();
        Ok(out.around.write_all(&sum.to_le_bytes())?)
    }

    /// Writes to `out` what the context has come to since it had its first
    /// `since` tokens, all of it from zero on. [`restore_part`](Self::restore_part)
    /// adds it to those. Without what the copies are for that some models keep to
    /// go back to.
    ///
    /// Returns the checksum of it, which has to follow it, for a caller who has
    /// something to look at before the part counts.
    pub(crate) fn save_part(&self, since: usize, note: &[u8], out: &mut impl Write) -> Result<u64> {
        if !self.encoded().is_empty() {
            return Err(Error::unsupported("parts of what a decoder writes"));
        }
        let mut out = Summed::new(out);
        let mut writer = Writer::over(&mut out);
        writer.u8s(PART)?;
        writer.u64(self.fingerprint().0)?;
        writer.u64(note.len() as u64)?;
        writer.u8s(note)?;
        writer.u64(self.tokens().len() as u64)?;
        writer.u64(since as u64)?;
        writer.u32s(&self.tokens()[since..])?;
        let whole = self.whole_start();
        writer.u64(whole.tokens as u64)?;
        writer.u64(whole.batch as u64)?;
        self.write_context(Some(since), &mut writer)?;
        Ok(out.sum.value())
    }

    /// Writes what a context has beside its tokens. `since` is for a part.
    fn write_context(&self, since: Option<usize>, writer: &mut Writer<'_>) -> Result<()> {
        self.save_states(since, writer)?;
        if !self.model().adapters().is_empty() {
            writer.u32(ADAPTED)?;
            let runs = self.applied().runs();
            writer.u64(runs.len() as u64)?;
            for (start, scales) in runs {
                writer.u64(*start as u64)?;
                writer.f32s(scales)?;
            }
            let encoded = self.encoded_with();
            writer.u32(u32::from(encoded.is_some()))?;
            writer.f32s(encoded.map_or(&[], |scales| scales))?;
        }
        let media = self.media_spans();
        let before = media.partition_point(|span| span.start < since.unwrap_or(0));
        let media = &media[before..];
        if !media.is_empty() {
            writer.u32(MEDIA)?;
            writer.u64(media.len() as u64)?;
            for span in media {
                save_media(writer, span)?;
            }
        }
        writer.u32(END)
    }

    /// Replaces the context with the one that [`save`](Self::save) wrote,
    /// and returns the note kept with it.
    ///
    /// A file saved by another model, or by a session set up differently, is
    /// an error that changes nothing. One that turns out to be damaged
    /// leaves an empty context.
    pub fn restore(&mut self, input: &mut impl Read) -> Result<Vec<u8>> {
        let mut input = Summed::new(input);
        let mut reader = Reader::over(&mut input);
        let (mut magic, mut version) = ([0; 7], [0]);
        reader.input.read_exact(&mut magic)?;
        reader.input.read_exact(&mut version)?;
        if magic != *MAGIC {
            return Err(Error::invalid("this is not a saved context"));
        }
        let [version] = version;
        if !(1..=VERSION).contains(&version) || reader.u64()? != self.fingerprint().0 {
            return Err(Error::invalid(
                "the saved context is from another model, another kind of cache, or another \
                 version of SmaLLM",
            ));
        }
        let note = read_note(&mut reader)?;
        let n_ctx = self.n_ctx();
        let count = reader.u64()?;
        if count > n_ctx as u64 {
            return Err(Error::ContextFull {
                n_ctx,
                needed: usize::try_from(count).unwrap_or(usize::MAX),
            });
        }
        let tokens = self.read_tokens(&mut reader, Vec::new(), count as usize)?;
        self.reset();
        let restored = self
            .read_context(tokens, &mut reader)
            .and_then(|()| match version {
                1 => Ok(()),
                _ => check(&mut input),
            });
        if let Err(error) = restored {
            self.reset();
            return Err(error);
        }
        self.catch_up();
        Ok(note)
    }

    /// Adds what [`save_part`](Self::save_part) wrote, with its checksum after
    /// it, to a context that has the tokens before it. Returns the note.
    ///
    /// After the last part the context has to [catch up](Self::catch_up) before
    /// anything is evaluated. After an error it is of no use, and has to be
    /// [emptied](Self::reset).
    pub(crate) fn restore_part(&mut self, input: &mut impl Read) -> Result<Vec<u8>> {
        let mut input = Summed::new(input);
        let mut reader = Reader::over(&mut input);
        let mut start = [0; 8];
        reader.u8s(&mut start)?;
        if start != *PART || reader.u64()? != self.fingerprint().0 {
            return Err(damaged());
        }
        let note = read_note(&mut reader)?;
        let count = reader.count(self.n_ctx())?;
        let before = self.tokens().to_vec();
        if reader.count(count)? != before.len() {
            return Err(damaged());
        }
        let tokens = self.read_tokens(&mut reader, before, count)?;
        let whole = Whole {
            tokens: reader.count(count)?,
            batch: reader.count(usize::MAX)?,
        };
        self.read_context(tokens, &mut reader)?;
        self.set_whole_start(whole);
        check(&mut input)?;
        Ok(note)
    }

    /// Reads tokens that follow `tokens`, until there are `count` of them.
    fn read_tokens(
        &self,
        input: &mut Reader<'_>,
        mut tokens: Vec<u32>,
        count: usize,
    ) -> Result<Vec<u32>> {
        let first = tokens.len();
        tokens.resize(count, 0);
        input.u32s(&mut tokens[first..])?;
        let n_vocab = self.model().config().n_vocab;
        let known = |&token: &u32| (token as usize) < n_vocab || is_media(token);
        match tokens.iter().all(known) {
            true => Ok(tokens),
            false => Err(damaged()),
        }
    }

    /// Reads what [`write_context`](Self::write_context) wrote for `tokens`.
    fn read_context(&mut self, tokens: Vec<u32>, reader: &mut Reader<'_>) -> Result<()> {
        self.restore_states(tokens.clone(), reader)?;
        let mut kind = reader.u32()?;
        if kind == ADAPTED {
            self.restore_scales(reader)?;
            kind = reader.u32()?;
        }
        if kind == MEDIA {
            let media = self.restore_media(&tokens, reader)?;
            self.set_media(media);
            kind = reader.u32()?;
        }
        match kind {
            END => Ok(()),
            _ => Err(damaged()),
        }
    }

    /// Reads the scales of adapters that [`save`](Self::save) wrote, and puts
    /// them back.
    fn restore_scales(&mut self, input: &mut Reader<'_>) -> Result<()> {
        let count = self.model().adapters().list().len();
        let scales = |input: &mut Reader<'_>| -> Result<Scales> {
            let mut scales = vec![0.0; count];
            input.f32s(&mut scales)?;
            Ok(scales.into())
        };
        let changes = input.count(self.n_ctx())?;
        let mut runs = Vec::new();
        for _ in 0..changes {
            let start = input.count(self.n_ctx())?;
            runs.push((start, scales(input)?));
        }
        let applied = Applied::from_runs(runs).ok_or_else(damaged)?;
        let encoded = match input.u32()? {
            0 => None,
            1 => Some(scales(input)?),
            _ => return Err(damaged()),
        };
        self.set_applied(applied, encoded);
        Ok(())
    }

    /// Reads the media that [`save`](Self::save) wrote, and checks that it
    /// stands where `tokens` say. Every other number of embeddings in them
    /// must be [`NO_TOKEN`]. Returns it after the media that is there already.
    fn restore_media(&self, tokens: &[u32], input: &mut Reader<'_>) -> Result<Vec<Span>> {
        let config = self.model().config();
        let grid = config.places_media();
        let count = input.count(tokens.len())?;
        let mut spans: Vec<Span> = self.media_spans().to_vec();
        for _ in 0..count {
            let start = input.count(tokens.len())?;
            let media = read_media(input, config, tokens.len())?;
            let end = start + media.len();
            let after = spans.last().map_or(0, Span::end);
            if start < after || end > tokens.len() {
                return Err(damaged());
            }
            if !tokens[start..end].iter().copied().eq(media.tokens()) {
                return Err(damaged());
            }
            spans.push(Span {
                start,
                positions: media.positions(grid),
                media: Arc::new(media),
            });
        }
        let within = |at: usize| spans.iter().any(|span| span.start <= at && at < span.end());
        let loose = |at: usize| is_media(tokens[at]) && tokens[at] != NO_TOKEN && !within(at);
        if (0..tokens.len()).any(loose) {
            return Err(damaged());
        }
        Ok(spans)
    }
}

/// Reads the checksum that follows what was read, and holds that against it.
fn check(input: &mut Summed<impl Read>) -> Result<()> {
    let sum = input.sum.value();
    let mut kept = [0; 8];
    input.around.read_exact(&mut kept)?;
    match u64::from_le_bytes(kept) == sum {
        true => Ok(()),
        false => Err(damaged()),
    }
}

/// Reads the note that is kept with a context.
fn read_note(input: &mut Reader<'_>) -> Result<Vec<u8>> {
    let length = input.u64()?;
    if length > MAX_NOTE {
        return Err(damaged());
    }
    let mut note = Vec::new();
    input.input.take(length).read_to_end(&mut note)?;
    match note.len() as u64 == length {
        true => Ok(note),
        false => Err(damaged()),
    }
}

/// Writes a piece of media of a context: where it starts, how its rows are
/// placed, its id and its rows.
fn save_media(out: &mut Writer<'_>, span: &Span) -> Result<()> {
    let media = &span.media;
    out.u64(span.start as u64)?;
    let (kind, width, height) = match media.layout() {
        Layout::Line => (0, media.len(), 1),
        Layout::Grid { width, height } => (1, width, height),
        Layout::Framed { width, height } => (2, width, height),
        Layout::Canvas(canvas) => (3, canvas.overview.0, canvas.overview.1),
        Layout::Plane { width, height } => (4, width, height),
        Layout::Joined => (5, media.len(), 1),
    };
    out.u32(kind)?;
    out.u64(width as u64)?;
    out.u64(height as u64)?;
    if let Layout::Canvas(canvas) = media.layout() {
        for side in [
            canvas.slices.0,
            canvas.slices.1,
            canvas.slice.0,
            canvas.slice.1,
        ] {
            out.u64(side as u64)?;
        }
        out.u32(u32::from(canvas.newline))?;
    }
    out.u32(u32::from(media.is_together()))?;
    out.u64(media.id())?;
    out.u64(media.width() as u64)?;
    out.u64(media.len() as u64)?;
    out.f32s(media.rows())
}

/// Reads what [`save_media`] wrote after the start, for a model with this
/// configuration, in a context of `n_ctx` places.
fn read_media(input: &mut Reader<'_>, config: &Config, n_ctx: usize) -> Result<Media> {
    let kind = input.u32()?;
    let width = input.count(n_ctx)?;
    let height = input.count(n_ctx)?;
    // A canvas has the shape of its slices after its whole image's, and
    // whether it ends in a line break.
    let mut sides = [0usize; 4];
    let mut newline = false;
    if kind == 3 {
        for side in &mut sides {
            *side = input.count(n_ctx)?;
        }
        newline = match input.u32()? {
            0 => false,
            1 => true,
            _ => return Err(damaged()),
        };
    }
    let together = input.u32()?;
    let id = input.u64()?;
    let row_width = input.count(config.media_width())?;
    if !config.takes_media_of(row_width) || together > 1 {
        return Err(damaged());
    }
    let len = input.count(n_ctx)?;
    let layout = match kind {
        0 if height == 1 && width == len => Layout::Line,
        1 => Layout::Grid { width, height },
        2 => Layout::Framed { width, height },
        3 => Layout::Canvas(Canvas {
            overview: (width, height),
            slices: (sides[0], sides[1]),
            slice: (sides[2], sides[3]),
            newline,
        }),
        4 => Layout::Plane { width, height },
        5 if height == 1 && width == len => Layout::Joined,
        _ => return Err(damaged()),
    };
    let mut rows = vec![0.0; len * row_width];
    input.f32s(&mut rows)?;
    let media = Media::new(rows, row_width, layout, id).map_err(|_| damaged())?;
    Ok(media.together(together == 1))
}
