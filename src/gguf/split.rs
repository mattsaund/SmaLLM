//! Models that come in several files, the way large ones are published:
//! `name-00001-of-00004.gguf` and so on. The first file has the metadata,
//! and each has some of the tensors.

use std::path::{Path, PathBuf};

/// A file name that is one of several.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part<'a> {
    /// What the names have in common, `name` above.
    pub name: &'a str,
    /// Which one it is, from 1.
    pub number: usize,
    /// How many there are.
    pub count: usize,
}

impl<'a> Part<'a> {
    /// Takes the name of a file apart. `None` when it is a whole model's.
    pub fn parse(file_name: &'a str) -> Option<Part<'a>> {
        let stem = file_name.strip_suffix(".gguf")?;
        let (rest, count) = stem.rsplit_once("-of-")?;
        let (name, number) = rest.rsplit_once('-')?;
        let digits = |text: &str| {
            (text.len() == 5 && text.bytes().all(|byte| byte.is_ascii_digit()))
                .then(|| text.parse().ok())?
        };
        let (number, count) = (digits(number)?, digits(count)?);
        (number >= 1 && number <= count).then_some(Part {
            name,
            number,
            count,
        })
    }

    /// The file names of all the parts, in order.
    pub fn names(&self) -> impl Iterator<Item = String> {
        let (name, count) = (self.name.to_string(), self.count);
        (1..=count).map(move |number| format!("{name}-{number:05}-of-{count:05}.gguf"))
    }
}

/// The files of the model that `path` is a part of, in order. `None` when
/// its name is not that of a part.
pub fn parts(path: &Path) -> Option<Vec<PathBuf>> {
    let part = Part::parse(path.file_name()?.to_str()?)?;
    Some(part.names().map(|name| path.with_file_name(name)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_of_parts_are_taken_apart() {
        let part = Part::parse("Big-Q4_K_M-00002-of-00003.gguf").unwrap();
        assert_eq!((part.name, part.number, part.count), ("Big-Q4_K_M", 2, 3));
        let names: Vec<String> = part.names().collect();
        assert_eq!(names[0], "Big-Q4_K_M-00001-of-00003.gguf");
        assert_eq!(names.len(), 3);
        for whole in [
            "Big-Q4_K_M.gguf",
            "Big-00004-of-00003.gguf",
            "Big-00000-of-00003.gguf",
            "Big-1-of-3.gguf",
            "Big-00001-of-00003.bin",
            "one-of-a-kind.gguf",
        ] {
            assert_eq!(Part::parse(whole), None, "{whole}");
        }
        let paths = parts(Path::new("/models/a-00001-of-00002.gguf")).unwrap();
        assert_eq!(paths[1], Path::new("/models/a-00002-of-00002.gguf"));
    }
}
