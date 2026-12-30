//! The file of `--sum`: what the results of a job have to be.
//!
//! It has one line, as `cksum -a crc32b` prints it: the CRC-32 of the results,
//! how many bytes they are, and the name of their file. The checksum comes from
//! the results as they were made. So whoever looks at the file of results later
//! can tell whether it is still what the program computed.
//!
//! The file is there while the results are whole, and not while there is
//! something left to do.

use std::io;
use std::path::Path;

use smallm::files;

use crate::crc32::Sum;
use crate::failure::Failure;

/// The longest file that may be one of these. A path has 4,096 bytes at most.
const LONGEST: u64 = 8192;

/// What the file at `path` says of the results called `name`. `None` if there is
/// no such file, or if it was damaged or is about others. A file that is
/// something else is not to be written over.
pub fn read(path: &Path, name: &str) -> Result<Option<Sum>, Failure> {
    let shown = path.display();
    let system = |error: io::Error| Failure::of_system(&shown.to_string(), &error);
    let len = match std::fs::metadata(path) {
        Ok(metadata) => metadata.len(),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(system(error)),
    };
    let text = match len {
        0..=LONGEST => std::fs::read(path).map_err(system)?,
        _ => Vec::new(),
    };
    let text = String::from_utf8_lossy(&text);
    let mut parts = text.trim_end_matches('\n').splitn(3, ' ');
    let crc = parts.next().and_then(|part| part.parse().ok());
    let bytes = parts.next().and_then(|part| part.parse().ok());
    match (crc, bytes, parts.next()) {
        (Some(crc), Some(bytes), Some(of)) => Ok((of == name).then_some(Sum { crc, bytes })),
        // One bit is enough to make a digit something else.
        (_, _, Some(of)) if of == name => Ok(None),
        _ => Err(Failure::never(format!(
            "{shown} is there already, and is no checksum of results"
        ))),
    }
}

/// Says at `path` that the results called `name` have to have this checksum.
pub fn write(path: &Path, name: &str, sum: Sum) -> Result<(), Failure> {
    let line = format!("{} {} {name}\n", sum.crc, sum.bytes);
    let written = files::replace(path, &mut |out| Ok(out.write_all(line.as_bytes())?));
    match written {
        Ok(_) => Ok(()),
        Err(smallm::Error::Io(error)) => {
            Err(Failure::of_system(&path.display().to_string(), &error))
        }
        Err(other) => Err(Failure::never(other.to_string())),
    }
}

/// Takes back what was said at `path`, as the results are about to change.
pub fn withdraw(path: &Path) -> Result<(), Failure> {
    let system = |error: io::Error| Failure::of_system(&path.display().to_string(), &error);
    match std::fs::remove_file(path) {
        Ok(()) => files::sync_folder_of(path).map_err(system),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(system(error)),
    }
}
