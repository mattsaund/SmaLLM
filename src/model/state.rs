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
//! early leaves an empty context.

use std::io::{Read, Write};

use super::session::{NO_TOKEN, Session};
use crate::error::{Error, Result};

/// What a file starts with. The last byte is the version of the layout.
const MAGIC: &[u8; 8] = b"smallm\x00\x01";

/// What it ends with.
const END: u32 = 0x5d5d_5d5d;

/// The longest note kept with a context.
const MAX_NOTE: u64 = 64 << 20;

/// Writes numbers and slices of them, in little-endian order.
pub(super) struct Writer<'a> {
    out: &'a mut dyn Write,
    /// Reused between slices.
    buffer: Vec<u8>,
}

impl<'a> Writer<'a> {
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
    pub fn save(&self, out: &mut impl Write, note: &[u8]) -> Result<()> {
        let mut writer = Writer {
            out,
            buffer: Vec::new(),
        };
        writer.out.write_all(MAGIC)?;
        writer.u64(self.fingerprint().0)?;
        writer.u64(note.len() as u64)?;
        writer.out.write_all(note)?;
        writer.u64(self.tokens().len() as u64)?;
        writer.u32s(self.tokens())?;
        self.save_states(&mut writer)?;
        writer.u32(END)?;
        Ok(())
    }

    /// Replaces the context with the one that [`save`](Self::save) wrote,
    /// and returns the note kept with it.
    ///
    /// A file saved by another model, or by a session set up differently, is
    /// an error that changes nothing. One that turns out to be damaged
    /// leaves an empty context.
    pub fn restore(&mut self, input: &mut impl Read) -> Result<Vec<u8>> {
        let mut reader = Reader {
            input,
            buffer: Vec::new(),
        };
        let mut magic = [0; 8];
        reader.input.read_exact(&mut magic)?;
        if magic[..7] != MAGIC[..7] {
            return Err(Error::invalid("this is not a saved context"));
        }
        if magic != *MAGIC || reader.u64()? != self.fingerprint().0 {
            return Err(Error::invalid(
                "the saved context is from another model, another kind of cache, or another \
                 version of SmaLLM",
            ));
        }
        let length = reader.u64()?;
        if length > MAX_NOTE {
            return Err(damaged());
        }
        let mut note = Vec::new();
        reader.input.take(length).read_to_end(&mut note)?;
        if note.len() as u64 != length {
            return Err(damaged());
        }
        let n_ctx = self.n_ctx();
        let count = reader.u64()?;
        if count > n_ctx as u64 {
            return Err(Error::ContextFull {
                n_ctx,
                needed: usize::try_from(count).unwrap_or(usize::MAX),
            });
        }
        let mut tokens = vec![0; count as usize];
        reader.u32s(&mut tokens)?;
        let n_vocab = self.model().config().n_vocab;
        let known = |&token: &u32| (token as usize) < n_vocab || token == NO_TOKEN;
        if !tokens.iter().all(known) {
            return Err(damaged());
        }
        self.reset();
        let restored =
            self.restore_states(tokens, &mut reader)
                .and_then(|()| match reader.u32()? {
                    END => Ok(()),
                    _ => Err(damaged()),
                });
        if let Err(error) = restored {
            self.reset();
            return Err(error);
        }
        Ok(note)
    }
}
