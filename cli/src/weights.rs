//! Keeps a model from being used with a bit that has flipped (`--check-weights`).
//!
//! Memory without error correction (ECC) changes a bit now and then, and the
//! pages of a model stay in the file cache of the system when a program ends. So
//! ending it is not enough to be rid of a damaged one, and what is in memory when
//! it starts need not be what is on the drive.
//!
//! That is why the user names a file with the checksums that the model has to
//! have. Its lines are those of `cksum -a crc32b`: the CRC-32 of a file, how many
//! bytes it has, and its name. The first run makes it from what is on the drive.
//! Each later one holds the model against it before it opens it, and has what
//! does not fit read from the drive again ([`Weights::verify`]). While the program
//! works it only compares the model to what it was at the start
//! ([`Integrity`](smallm::gguf::Integrity)), which is faster.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use smallm::files;
use smallm::gguf::{Integrity, Mapping, sums_of_blocks};

use crate::args::{Spec, value};
use crate::crc32::Sum;
use crate::failure::Failure;

/// The option that names the file.
pub const CHECK_WEIGHTS: Spec = value(
    "check-weights",
    None,
    "A file with the checksums of the model's files, as 'cksum -a crc32b' prints them. It is made \
     from what is on the drive if it is not there. The model is held against it at the start, and \
     then checked in memory, so that nothing counts that was made with a bit of it flipped. This \
     is for computers whose memory does not correct errors, and for models on the CPU. A name \
     without a folder is looked for where the program runs, and then next to this file",
);

/// The file with the checksums of a model.
pub struct Weights {
    path: PathBuf,
    /// The files that it lists. `None` before there is one.
    listed: Option<Vec<PathBuf>>,
}

impl Weights {
    /// Holds the files that the one at `path` lists against their checksums, if
    /// it is there already. This is for before they are opened.
    pub fn verify(path: &Path) -> Result<Weights, Failure> {
        let shown = path.display();
        let text = match std::fs::read(path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let path = path.to_path_buf();
                return Ok(Weights { path, listed: None });
            }
            Err(error) => return Err(Failure::of_system(&shown.to_string(), &error)),
        };
        let lines = String::from_utf8_lossy(&text);
        let lines: Option<Vec<(Sum, &str)>> = lines.lines().map(Sum::read).collect();
        let Some(lines) = lines.filter(|lines| !lines.is_empty()) else {
            return Err(Failure::never(format!(
                "{shown} is no list of checksums as 'cksum -a crc32b' prints it. Delete it to have \
                 it made again"
            )));
        };
        let mut listed = Vec::new();
        for (sum, name) in lines {
            let place = place_of(name, path);
            let map = Mapping::open(&place).map_err(|error| {
                Failure::from(format!("{shown} has a line for {name}: {error}"))
            })?;
            let map = Arc::new(map);
            if sum_of(&map) != sum {
                eprintln!("smallm: {name} is damaged in memory. It is read from the drive again");
                let reason = match map.read_again() {
                    Ok(()) => "Either another program keeps it in memory",
                    // The checksum shows whether it was so.
                    Err(_) => "Either the computer has to be started again to be rid of that",
                };
                if sum_of(&map) != sum {
                    return Err(Failure::later(format!(
                        "{name} is not what {shown} says. {reason}, or it is another one on the \
                         drive. Delete {shown} if that was meant"
                    )));
                }
            }
            listed.push(whole_path(&place));
        }
        Ok(Weights {
            path: path.to_path_buf(),
            listed: Some(listed),
        })
    }

    /// What tells from now on whether `files`, which the program has opened, are
    /// whole. All of them have to be listed. If there is no list yet it is made
    /// here.
    pub fn watch(self, files: Vec<Arc<Mapping>>) -> Result<Integrity, Failure> {
        let shown = self.path.display();
        let paths = files.iter().flat_map(|map| map.paths());
        match &self.listed {
            Some(listed) => {
                for path in paths {
                    if !listed.contains(&whole_path(path)) {
                        return Err(Failure::never(format!(
                            "{shown} has no line for {}. Delete it to have it made again, or add \
                             what 'cksum -a crc32b' prints",
                            path.display()
                        )));
                    }
                }
            }
            None => {
                eprintln!("{shown} is made, from the model as it is on the drive");
                let mut lines: Vec<String> = Vec::new();
                for map in &files {
                    // Where the system cannot do this, what is in memory is taken
                    // for right.
                    let _ = map.read_again();
                    for (path, sum) in map.paths().iter().zip(sums_of(map)) {
                        let line = sum.line(&whole_path(path).display().to_string());
                        // One file may be open twice.
                        if !lines.contains(&line) {
                            lines.push(line);
                        }
                    }
                }
                let write = files::replace(&self.path, &mut |out| {
                    Ok(out.write_all(lines.concat().as_bytes())?)
                });
                write.map_err(|error| Failure::from(format!("{shown}: {error}")))?;
            }
        }
        Ok(Integrity::of(files))
    }
}

/// Where the file is that the list at `list` names. As with `cksum -c`, that is
/// seen from the folder that the program runs in. A name that is not found there
/// may be that of a file next to the list. Whichever it is, it only counts if the
/// program opens the same file.
fn place_of(name: &str, list: &Path) -> PathBuf {
    let here = PathBuf::from(name);
    let beside = list.parent().unwrap_or(Path::new("")).join(name);
    match !here.exists() && beside.exists() {
        true => beside,
        false => here,
    }
}

/// The path of a file, whichever way it was named.
fn whole_path(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

/// The checksum of a single file.
fn sum_of(map: &Arc<Mapping>) -> Sum {
    sums_of(map).into_iter().fold(Sum::default(), Sum::then)
}

/// The checksum of each file of a model.
fn sums_of(map: &Arc<Mapping>) -> Vec<Sum> {
    let files = sums_of_blocks(std::slice::from_ref(map), Sum::of);
    let whole = |blocks: Vec<Sum>| blocks.into_iter().fold(Sum::default(), Sum::then);
    files.into_iter().map(whole).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_is_held_against_its_checksums() {
        let folder = std::env::temp_dir().join(format!("smallm-weights-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let folder = folder.canonicalize().unwrap();
        let [first, second, list] =
            ["a b.gguf", "c.gguf", "model.sum"].map(|name| folder.join(name));
        let bytes: Vec<u8> = (0..3_000_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&first, &bytes).unwrap();
        std::fs::write(&second, b"abc\n").unwrap();
        let maps = |paths: &[&Path]| -> Vec<Arc<Mapping>> {
            let open = |path: &&Path| Arc::new(Mapping::open(path).unwrap());
            paths.iter().map(open).collect()
        };

        // The list is made the first time.
        let weights = Weights::verify(&list).unwrap();
        assert!(!list.exists());
        assert!(weights.watch(maps(&[&first, &second])).unwrap().holds());
        let text = std::fs::read_to_string(&list).unwrap();
        let expected = [
            Sum::of(&bytes).line(first.to_str().unwrap()),
            format!("1200128334 4 {}\n", second.display()),
        ];
        assert_eq!(text, expected.concat());

        // It holds from then on, for some of the files as well.
        let watch = |paths: &[&Path]| Weights::verify(&list)?.watch(maps(paths));
        assert!(watch(&[&first, &second]).unwrap().holds());
        assert!(watch(&[&second]).unwrap().holds());
        let relative = folder.join("..").join(folder.file_name().unwrap());
        assert!(watch(&[&relative.join("c.gguf")]).is_ok());

        // Names without a folder are those of files next to the list, wherever the
        // program runs. One that is nowhere is named with the list it came from.
        std::fs::write(&list, "1200128334 4 c.gguf\n").unwrap();
        assert!(watch(&[&second]).unwrap().holds());
        std::fs::write(&list, "1200128334 4 d.gguf\n").unwrap();
        let failure = watch(&[&second]).err().unwrap();
        let named = format!("{} has a line for d.gguf: ", list.display());
        assert!(!failure.again && failure.message.starts_with(&named));
        std::fs::write(&list, &text).unwrap();

        // A bit that is another one on the drive too stays so.
        let mut damaged = bytes.clone();
        damaged[1_500_000] ^= 8;
        std::fs::write(&first, &damaged).unwrap();
        let failure = watch(&[&first]).err().unwrap();
        assert!(failure.again && failure.message.contains("a b.gguf is not what"));
        std::fs::write(&first, &bytes).unwrap();
        assert!(watch(&[&first]).is_ok());

        // A file that nobody listed, or that is gone, and a list that is none.
        let other = folder.join("other.gguf");
        std::fs::write(&other, b"other").unwrap();
        let failure = watch(&[&first, &other]).err().unwrap();
        assert!(!failure.again && failure.message.contains("no line for"));
        std::fs::remove_file(&second).unwrap();
        let failure = watch(&[&first]).err().unwrap();
        assert!(!failure.again, "{failure:?}");
        for text in ["", "my notes\n", "12 x a.gguf\n"] {
            std::fs::write(&list, text).unwrap();
            let failure = watch(&[&first]).err().unwrap();
            assert!(!failure.again && failure.message.contains("no list of checksums"));
            assert_eq!(std::fs::read_to_string(&list).unwrap(), text);
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
