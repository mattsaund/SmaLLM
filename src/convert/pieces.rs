//! Reads `tokenizer.model`, the vocabulary of a SentencePiece tokenizer.
//!
//! It is a message of Google's protocol buffers: fields one after the other, each with
//! its number and the kind of its value. The first field comes once for each token, and
//! is a message itself.

use crate::error::{Error, Result};

/// A token.
#[derive(Debug, PartialEq)]
pub struct Piece {
    pub text: String,
    /// Pairs that make a token with a higher score are joined first.
    pub score: f32,
    /// What it is for, with the same numbers as in a GGUF file: 1 for text, 2 for what
    /// is unknown, 3 for control, 4 for what the maker of the vocabulary has added, 5
    /// for nothing, 6 for a byte.
    pub kind: i32,
}

/// The value of a field.
enum Value<'a> {
    Number(u64),
    /// Four bytes, a number with 32 bits or a float.
    Short([u8; 4]),
    Bytes(&'a [u8]),
}

/// Reads all tokens of the file.
pub fn read(file: &[u8]) -> Result<Vec<Piece>> {
    let mut pieces = Vec::new();
    for field in Fields(file) {
        let (1, Value::Bytes(message)) = field? else {
            continue;
        };
        let mut piece = Piece {
            text: String::new(),
            score: 0.0,
            kind: 1,
        };
        for field in Fields(message) {
            match field? {
                (1, Value::Bytes(text)) => {
                    let text = std::str::from_utf8(text);
                    piece.text = text.map_err(|_| broken())?.to_string();
                }
                (2, Value::Short(score)) => piece.score = f32::from_le_bytes(score),
                (3, Value::Number(kind)) => piece.kind = kind as i32,
                _ => {}
            }
        }
        pieces.push(piece);
    }
    match pieces.is_empty() {
        true => Err(broken()),
        false => Ok(pieces),
    }
}

fn broken() -> Error {
    Error::format("tokenizer.model is no vocabulary of SentencePiece")
}

/// The fields of a message, in their order.
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    /// A number in groups of seven bits, the lowest ones first. All bytes but the last
    /// have their highest bit set.
    fn number(&mut self) -> Option<u64> {
        let mut number = 0;
        for shift in (0..64).step_by(7) {
            let (&byte, rest) = self.0.split_first()?;
            self.0 = rest;
            number |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return Some(number);
            }
        }
        None
    }

    fn bytes(&mut self, count: usize) -> Option<&'a [u8]> {
        let (bytes, rest) = self.0.split_at_checked(count)?;
        self.0 = rest;
        Some(bytes)
    }

    fn field(&mut self) -> Option<(u64, Value<'a>)> {
        let key = self.number()?;
        let value = match key & 7 {
            0 => Value::Number(self.number()?),
            1 => Value::Bytes(self.bytes(8)?),
            2 => {
                let count = usize::try_from(self.number()?).ok()?;
                Value::Bytes(self.bytes(count)?)
            }
            5 => Value::Short(self.bytes(4)?.try_into().ok()?),
            _ => return None,
        };
        Some((key >> 3, value))
    }
}

impl<'a> Iterator for Fields<'a> {
    type Item = Result<(u64, Value<'a>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.0.is_empty() {
            return None;
        }
        let field = self.field().ok_or_else(broken);
        if field.is_err() {
            self.0 = &[];
        }
        Some(field)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A field with a text.
    fn text(number: u8, text: &[u8]) -> Vec<u8> {
        let mut field = vec![number << 3 | 2, text.len() as u8];
        field.extend_from_slice(text);
        field
    }

    #[test]
    fn pieces_have_texts_scores_and_kinds() {
        let mut unknown = text(1, b"<unk>");
        unknown.extend([2 << 3 | 5, 0, 0, 0, 0, 3 << 3, 2]);
        let mut word = text(1, "\u{2581}the".as_bytes());
        word.push(2 << 3 | 5);
        word.extend((-2.5f32).to_le_bytes());
        let mut file = text(1, &unknown);
        file.extend(text(1, &word));
        // The settings of the trainer, which nobody needs.
        file.extend(text(2, &[8, 1]));
        let piece = |text: &str, score, kind| Piece {
            text: text.to_string(),
            score,
            kind,
        };
        let expected = [piece("<unk>", 0.0, 2), piece("\u{2581}the", -2.5, 1)];
        assert_eq!(read(&file).unwrap(), expected);
        // Without the last byte its last field ends too early.
        assert!(read(&file[..file.len() - 1]).is_err());
        assert!(read(b"").is_err());
        assert!(read(b"no such file").is_err());
    }
}
