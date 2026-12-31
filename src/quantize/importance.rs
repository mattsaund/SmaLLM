//! Reads importance matrices: how much each column of a weight matrix matters.
//!
//! They come from running a model over some text. Each column of a matrix is
//! multiplied with one number of what goes in, and where that number is large, an
//! error in the column does harm. So a matrix has the mean of the squares of these
//! numbers. For the stacked matrices of experts it has that for each expert, whose
//! tokens are not those of the others.
//!
//! llama.cpp's `llama-imatrix` writes them, as GGUF files since 2025 and in a form of
//! its own before that.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{Error, Result};
use crate::gguf::{Gguf, TensorInfo};
use crate::tensor::TensorType;

/// An importance matrix.
pub struct Importance {
    /// The name of the file that it was read from.
    pub file: String,
    /// The name of the file with the text that it was made with.
    pub dataset: Option<String>,
    /// How many pieces of text those were.
    pub chunks: u32,
    /// The importance of each column, by the names of the matrices.
    columns: HashMap<String, Vec<f32>>,
}

impl Importance {
    /// Reads the file at `path`.
    pub fn read(path: impl AsRef<Path>) -> Result<Importance> {
        let path = path.as_ref();
        let mut read = Importance::of_sums(Contents::read(path)?);
        read.file = name_of(&path.to_string_lossy());
        Ok(read)
    }

    /// Makes means of the sums that a file has.
    fn of_sums(contents: Contents) -> Importance {
        let mean = |sums: Sums| {
            // A count for each expert, or one for all of the columns.
            let each = (sums.squares.len() / sums.counts.len()).max(1);
            let mut values = Vec::with_capacity(sums.squares.len());
            for (squares, count) in sums.squares.chunks_exact(each).zip(&sums.counts) {
                let count = count.round();
                // An expert that no token has chosen. All of its columns are alike.
                match count > 0.0 {
                    true => values.extend(squares.iter().map(|sum| sum / count)),
                    false => values.extend(squares.iter().map(|_| 1.0)),
                }
            }
            (sums.name, values)
        };
        Importance {
            file: String::new(),
            dataset: contents.datasets.into_iter().next(),
            chunks: contents.chunks,
            columns: contents.sums.into_iter().map(mean).collect(),
        }
    }

    /// Forgets those of the matrices for which `keep` says no, by their names.
    /// Returns nothing when none is left.
    pub fn only(mut self, keep: impl Fn(&str) -> bool) -> Option<Importance> {
        self.columns.retain(|name, _| keep(name));
        (!self.columns.is_empty()).then_some(self)
    }

    /// Of how many matrices it knows.
    pub fn len(&self) -> usize {
        self.columns.len()
    }

    /// Whether it knows of none.
    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }

    /// The importance of the columns of the matrix `name`: one after the other, and
    /// expert after expert.
    pub fn of(&self, name: &str) -> Option<&[f32]> {
        self.columns.get(name).map(Vec::as_slice)
    }
}

/// What the file of an importance matrix says.
#[derive(Debug, Default)]
pub(super) struct Contents {
    /// The names of the files with the text.
    pub datasets: Vec<String>,
    /// How many pieces of text those were.
    pub chunks: u32,
    pub sums: Vec<Sums>,
    /// Whether it is of the older form, which counts chunks and not tokens.
    pub is_old: bool,
}

/// What a file has for one matrix, or for those of all experts.
#[derive(Debug, PartialEq)]
pub(super) struct Sums {
    pub name: String,
    /// The sum of the squares in each column.
    pub squares: Vec<f32>,
    /// The sum of the numbers themselves. Not every file has that.
    pub values: Vec<f32>,
    /// How many rows were added up, for each expert or for all.
    pub counts: Vec<f32>,
}

impl Contents {
    pub fn read(path: &Path) -> Result<Contents> {
        let bytes = std::fs::read(path)?;
        let read = match bytes.starts_with(b"GGUF") {
            true => Contents::of_gguf(&Gguf::from_bytes(bytes)?)?,
            false => Contents::of_old_file(&bytes)?,
        };
        let is_wrong = |sums: &&Sums| {
            let mut all = sums.squares.iter().chain(&sums.values).chain(&sums.counts);
            all.any(|value| !value.is_finite())
        };
        match read.sums.iter().find(is_wrong) {
            Some(sums) => Err(Error::format(format!(
                "the importance matrix has values for {} that are no numbers",
                sums.name
            ))),
            None => Ok(read),
        }
    }

    /// Takes the sums and the counts out of a GGUF file.
    pub fn of_gguf(file: &Gguf) -> Result<Contents> {
        let mut all = Vec::new();
        for squares in file.tensors() {
            let Some(name) = squares.name.strip_suffix(".in_sum2") else {
                continue;
            };
            let counts = file.tensor(&format!("{name}.counts")).ok_or_else(|| {
                Error::format(format!(
                    "the importance matrix has no counts for {name}, so its sums say nothing"
                ))
            })?;
            let values = match file.tensor(&format!("{name}.in_sum")) {
                Some(values) => floats(file, values)?,
                None => Vec::new(),
            };
            let (squares, counts) = (floats(file, squares)?, floats(file, counts)?);
            if !counts.is_empty() && !squares.is_empty() {
                all.push(Sums {
                    name: name.to_string(),
                    values: if values.len() == squares.len() {
                        values
                    } else {
                        Vec::new()
                    },
                    squares,
                    counts,
                });
            }
        }
        if all.is_empty() {
            return Err(Error::format("this is a model, not an importance matrix"));
        }
        let datasets = file.get_array("imatrix.datasets");
        let names = datasets.iter().flat_map(|array| array.strings());
        let chunks = file.get_u64("imatrix.chunk_count").unwrap_or(0);
        Ok(Contents {
            datasets: names
                .map(|name| name_of(&String::from_utf8_lossy(name)))
                .collect(),
            chunks: u32::try_from(chunks).unwrap_or(0),
            sums: all,
            is_old: false,
        })
    }

    /// Reads the form that was there before: a count of the matrices, then for each
    /// one its name, how often it was used, and the sums.
    fn of_old_file(bytes: &[u8]) -> Result<Contents> {
        let mut rest = bytes;
        let count = number(&mut rest).filter(|count| *count > 0);
        let count = count.ok_or_else(|| Error::format("this is no importance matrix"))?;
        let mut sums = Vec::new();
        for _ in 0..count {
            sums.push(entry(&mut rest).ok_or_else(|| {
                Error::format("the importance matrix ends too early, or is none")
            })?);
        }
        // Later versions of that form end with the text it was made with.
        let chunks = number(&mut rest).unwrap_or(0);
        let dataset = text(&mut rest).filter(|name| !name.is_empty());
        Ok(Contents {
            datasets: dataset.iter().map(|name| name_of(name)).collect(),
            chunks: u32::try_from(chunks).unwrap_or(0),
            sums,
            is_old: true,
        })
    }
}

/// The values of a tensor of an importance matrix.
fn floats(file: &Gguf, tensor: &TensorInfo) -> Result<Vec<f32>> {
    if tensor.ty != Some(TensorType::F32) {
        return Err(Error::format(format!(
            "tensor {} of the importance matrix has the type {}, not F32",
            tensor.name,
            tensor.type_name()
        )));
    }
    let bytes = &file.mapping().as_slice()[tensor.offset..][..tensor.size];
    let float = |raw: &[u8]| f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    Ok(bytes.chunks_exact(4).map(float).collect())
}

/// The name of the file at the end of a path. This goes into the models that are
/// made with it, and where it was is nobody's business.
pub(super) fn name_of(path: &str) -> String {
    let name = path.rsplit(['/', '\\']).next();
    let mut name = name.unwrap_or(path).to_string();
    // llama.cpp has room for so many bytes.
    while name.len() > 127 {
        name.pop();
    }
    name
}

/// Takes `count` bytes from the start of `rest`.
fn take<'a>(rest: &mut &'a [u8], count: usize) -> Option<&'a [u8]> {
    let (taken, after) = rest.split_at_checked(count)?;
    *rest = after;
    Some(taken)
}

/// A number of 32 bits.
fn number(rest: &mut &[u8]) -> Option<i32> {
    let bytes = take(rest, 4)?;
    Some(i32::from_le_bytes(bytes.try_into().ok()?))
}

/// A length and as many bytes of text.
fn text(rest: &mut &[u8]) -> Option<String> {
    let len = usize::try_from(number(rest)?).ok()?;
    Some(String::from_utf8_lossy(take(rest, len)?).into_owned())
}

/// What the older form has for a matrix.
fn entry(rest: &mut &[u8]) -> Option<Sums> {
    let name = text(rest)?;
    let calls = number(rest)?;
    let count = usize::try_from(number(rest)?).ok().filter(|n| *n > 0)?;
    let bytes = take(rest, count.checked_mul(4)?)?;
    let value = |raw: &[u8]| f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    Some(Sums {
        name,
        squares: bytes.chunks_exact(4).map(value).collect(),
        values: Vec::new(),
        counts: vec![calls.max(1) as f32],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::testing::Builder;

    fn bytes_of(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    #[test]
    fn means_come_from_sums_and_counts() {
        let mut builder = Builder::new();
        builder
            .strings("imatrix.datasets", &[b"/home/somebody/text.txt"])
            .u32("imatrix.chunk_count", 12);
        builder.tensor("a.weight.in_sum2", &[2], 0, bytes_of(&[8.0, 2.0]));
        builder.tensor("a.weight.counts", &[1], 0, bytes_of(&[4.0]));
        // Two experts, of which no token has chosen the second.
        let sums = bytes_of(&[6.0, 3.0, 0.0, 0.0]);
        builder.tensor("b_exps.weight.in_sum2", &[2, 2], 0, sums);
        builder.tensor("b_exps.weight.counts", &[1, 2], 0, bytes_of(&[3.0, 0.0]));
        let file = Gguf::from_bytes(builder.build()).unwrap();
        let read = Importance::of_sums(Contents::of_gguf(&file).unwrap());
        assert_eq!(read.of("a.weight"), Some(&[2.0, 0.5][..]));
        assert_eq!(read.of("b_exps.weight"), Some(&[2.0, 1.0, 1.0, 1.0][..]));
        assert_eq!(read.of("c.weight"), None);
        assert_eq!((read.len(), read.chunks), (2, 12));
        assert_eq!(read.dataset.as_deref(), Some("text.txt"));

        let read = read.only(|name| name.contains("exps")).unwrap();
        assert_eq!((read.len(), read.of("a.weight")), (1, None));
        assert!(read.only(|_| false).is_none());
    }

    #[test]
    fn the_older_form_is_read_too() {
        let mut bytes = Vec::new();
        let number = |bytes: &mut Vec<u8>, value: i32| bytes.extend(value.to_le_bytes());
        number(&mut bytes, 2);
        for (name, calls, values) in [("a", 2, [2.0, 6.0]), ("bc", 0, [5.0, 7.0])] {
            number(&mut bytes, name.len() as i32);
            bytes.extend(name.as_bytes());
            number(&mut bytes, calls);
            number(&mut bytes, 2);
            bytes.extend(bytes_of(&values));
        }
        let importance = |bytes: &[u8]| Contents::of_old_file(bytes).map(Importance::of_sums);
        let short = importance(&bytes).unwrap();
        assert_eq!((short.dataset, short.chunks), (None, 0));
        number(&mut bytes, 7);
        number(&mut bytes, 3);
        bytes.extend(b"txt");
        let read = importance(&bytes).unwrap();
        assert_eq!(read.of("a"), Some(&[1.0, 3.0][..]));
        assert_eq!(read.of("bc"), Some(&[5.0, 7.0][..]));
        assert_eq!((read.dataset.as_deref(), read.chunks), (Some("txt"), 7));

        // One that is cut off, and what is none at all.
        assert!(importance(&bytes[..20]).is_err());
        assert!(importance(b"hello").is_err());
        assert!(importance(b"").is_err());
    }

    #[test]
    fn a_model_is_no_importance_matrix() {
        let mut builder = Builder::new();
        builder.tensor("a.weight", &[1], 0, bytes_of(&[1.0]));
        let file = Gguf::from_bytes(builder.build()).unwrap();
        assert!(Contents::of_gguf(&file).is_err());
    }
}
