//! Files that a power cut leaves whole.
//!
//! A file that is written over is neither the old one nor the new one for as
//! long as that takes. A program that ends then, or a computer that loses its
//! power, leaves neither. And what a program has written is not on the drive
//! yet. The system keeps it in memory for up to half a minute, and may write a
//! new name before what it names.
//!
//! So a new file is written beside the old one, brought to the drive, and only
//! then given the name of the old one, which is one step. Whatever happens and
//! whenever, there is a whole file with that name: the new one, or the one
//! before.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::pulse;

/// A file is brought to the drive in steps of this size. A slow card takes less
/// than a second for one, and whoever watches sees it go on.
const STEP: usize = 8 << 20;

/// What is collected before it is written.
pub(crate) const AT_ONCE: usize = 1 << 17;

/// What the new file at `path` is called until all of it is on the drive.
pub fn partial(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".part");
    PathBuf::from(name)
}

/// Writes the file at `path` anew, as `write` does it. It takes the place of
/// the old one once it is on the drive. If anything goes wrong, the old one
/// stays. Returns the size of the file.
///
/// Until then the new one is [`partial`]. One that a break has left is written
/// over the next time.
pub fn replace(path: &Path, write: &mut dyn FnMut(&mut dyn Write) -> Result<()>) -> Result<u64> {
    replace_all(&[path.to_path_buf()], &mut |_, out| write(out))
}

/// The same for files that belong together, all of them in one folder. `write` gets the
/// number of each one, from 0. Those that were there stay until all of the new ones are
/// on the drive. Returns their size together.
pub fn replace_all(
    paths: &[PathBuf],
    write: &mut dyn FnMut(usize, &mut dyn Write) -> Result<()>,
) -> Result<u64> {
    let mut written = || -> Result<u64> {
        let mut size = 0;
        for (number, path) in paths.iter().enumerate() {
            let file = File::create(partial(path))?;
            let mut out = BufWriter::with_capacity(AT_ONCE, Steps::to(&file));
            write(number, &mut out)?;
            out.flush()?;
            file.sync_all()?;
            size += file.metadata()?.len();
        }
        // A break from here on leaves too few files, which everybody notices. New ones
        // beside old ones would look like a whole.
        for old in paths.iter().skip(1).filter(|path| path.exists()) {
            std::fs::remove_file(old)?;
        }
        for path in paths {
            std::fs::rename(partial(path), path)?;
        }
        Ok(size)
    };
    let size = written().inspect_err(|_| {
        for path in paths {
            let _ = std::fs::remove_file(partial(path));
        }
    })?;
    if let Some(path) = paths.first() {
        sync_folder_of(path)?;
    }
    Ok(size)
}

/// Writes to a file, and brings it to the drive meanwhile.
pub(crate) struct Steps<'f> {
    file: &'f File,
    /// Bytes since it was the last time.
    since: usize,
}

impl<'f> Steps<'f> {
    pub fn to(file: &'f File) -> Steps<'f> {
        Steps { file, since: 0 }
    }
}

impl Write for Steps<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let count = self.file.write(bytes)?;
        self.since += count;
        if self.since >= STEP {
            self.file.sync_data()?;
            self.since = 0;
            pulse::beat();
        }
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

/// Brings the names in the folder of `path` to the drive, after a file was made,
/// renamed or deleted there.
pub fn sync_folder_of(path: &Path) -> io::Result<()> {
    // Only Unix opens folders like files. Other systems see to it themselves.
    if cfg!(not(unix)) {
        return Ok(());
    }
    let folder = match path.parent() {
        Some(folder) if !folder.as_os_str().is_empty() => folder,
        _ => Path::new("."),
    };
    // Some file systems do not know how, and say that it is not valid.
    match File::open(folder)?.sync_all() {
        Err(error) if error.kind() == io::ErrorKind::InvalidInput => Ok(()),
        result => result,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;

    #[test]
    fn a_file_is_replaced_whole_or_not_at_all() {
        let folder = std::env::temp_dir().join(format!("smallm-files-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("context.bin");
        let whole = |text: &'static str| {
            move |out: &mut dyn Write| -> Result<()> { Ok(out.write_all(text.as_bytes())?) }
        };
        assert_eq!(replace(&path, &mut whole("the first")).unwrap(), 9);
        assert_eq!(replace(&path, &mut whole("another")).unwrap(), 7);
        assert_eq!(std::fs::read(&path).unwrap(), b"another");

        // One that fails in the middle changes nothing and leaves nothing.
        let failed = replace(&path, &mut |out| {
            out.write_all(&[7; 100_000])?;
            Err(Error::invalid("enough"))
        });
        assert_eq!(failed.unwrap_err().to_string(), "enough");
        assert_eq!(std::fs::read(&path).unwrap(), b"another");
        let left: Vec<_> = std::fs::read_dir(&folder).unwrap().collect();
        assert_eq!(left.len(), 1);

        // What a break has left is no obstacle.
        std::fs::write(folder.join("context.bin.part"), b"ha").unwrap();
        replace(&path, &mut whole("a third")).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"a third");

        // Of several, all are replaced or none.
        let all = [path.clone(), folder.join("more.bin")];
        let mut number = |number: usize, out: &mut dyn Write| -> Result<()> {
            Ok(out.write_all(&vec![b'0' + number as u8; 3 + number])?)
        };
        assert_eq!(replace_all(&all, &mut number).unwrap(), 7);
        let failed = replace_all(&all, &mut |number, out| match number {
            0 => Ok(out.write_all(b"new")?),
            _ => Err(Error::invalid("enough")),
        });
        assert_eq!(failed.unwrap_err().to_string(), "enough");
        assert_eq!(std::fs::read(&all[0]).unwrap(), b"000");
        assert_eq!(std::fs::read(&all[1]).unwrap(), b"1111");
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 2);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
