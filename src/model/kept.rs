//! A context that is kept on the drive while it grows.
//!
//! An answer that broke off, since the program was stopped or the power went,
//! can be made again from its tokens (`generate/record.rs`). Another run reads
//! the prompt again and goes through the tokens, which is several times as fast
//! as writing them. But where that takes longer than the power lasts, the answer
//! never gets any further. So whoever knows that an answer breaks off has its
//! context kept as well.
//!
//! A context takes tens of kilobytes for each token, on a card that wears out
//! with every byte. So a save writes only what came since the last one: a part
//! (`state.rs`). The file begins with whose context it is, and has the parts one
//! after the other, each with its length before it and its checksum after it.
//!
//! The length is written last. It is zero until then, and tells a part that was
//! broken off without reading it. A drive may not keep the order in which it is
//! written to, so the length can be there and the part not. Then the checksum is
//! wrong. What comes before a part like that is good.
//!
//! The states of recurrent blocks are in each part, and so are chunks of the
//! cache that were packed meanwhile. A file that has become twice as long as the
//! context is in memory is written anew, as one part.

use std::fmt;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::session::Session;
use crate::error::Error;
use crate::files::{self, AT_ONCE, Steps};

/// What the file starts with, and the version of its layout. The key follows.
const MAGIC: &[u8; 8] = b"smallmk\x01";
const HEADER: u64 = 16;

/// The bytes that a length and a checksum take.
const WORD: u64 = 8;

/// Tells whether the model is whole in memory.
pub type IsWhole = Arc<dyn Fn() -> bool + Send + Sync>;

/// How a context is kept.
#[derive(Clone)]
pub struct Keeping {
    /// The time between two saves. The first ones come sooner, each after twice
    /// the time of the one before: who knows how long the power lasts.
    pub every: Duration,
    /// How many times as long as the last save took the next one waits. With 20
    /// they take 5 percent of the time at most.
    pub rest: u32,
    /// The most bytes that the file may have.
    pub limit: u64,
    /// Asked after each save, which counts only if the model is whole then. What
    /// a model with a wrong weight computes would be gone on from otherwise.
    pub is_whole: Option<IsWhole>,
}

impl Keeping {
    /// How long the next save waits after one that took `took`, when the work
    /// began `begun` ago.
    fn wait(&self, begun: Duration, took: Duration) -> Duration {
        let most = took.saturating_mul(self.rest);
        self.every.min(begun / 2).max(most)
    }
}

/// The context of one answer in a file. One session uses it at a time.
pub struct Kept {
    path: PathBuf,
    /// Whose context it is. One with another key is not used.
    key: u64,
    keeping: Keeping,
    state: Mutex<State>,
    /// Whether something was saved since somebody asked. The state is locked
    /// while something is.
    news: AtomicBool,
    /// Why nothing more is saved, until somebody asks.
    trouble: Mutex<Option<String>>,
}

struct State {
    file: Option<File>,
    /// The bytes of it that are good.
    size: u64,
    /// The tokens that its parts have.
    tokens: Vec<u32>,
    /// When the work began.
    begun: Instant,
    /// When the last save was done, and what it took. The work began then if
    /// there was none.
    saved: Instant,
    took: Duration,
    /// Whether nothing more is saved.
    over: bool,
}

/// Why a part could not be added.
enum Failed {
    /// The file would be longer than it may.
    Full,
    /// The model is not whole in memory.
    Damaged,
    Other(Error),
}

impl<E: Into<Error>> From<E> for Failed {
    fn from(error: E) -> Failed {
        Failed::Other(error.into())
    }
}

impl Kept {
    /// A context that is kept at `path`, where one with the same `key` may be
    /// from an earlier run.
    pub fn new(path: PathBuf, key: u64, keeping: Keeping) -> Arc<Kept> {
        Arc::new(Kept {
            path,
            key,
            keeping,
            state: Mutex::new(State {
                file: None,
                size: 0,
                tokens: Vec::new(),
                begun: Instant::now(),
                saved: Instant::now(),
                took: Duration::ZERO,
                over: false,
            }),
            news: AtomicBool::new(false),
            trouble: Mutex::new(None),
        })
    }

    /// Where it is.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// How many bytes of the context at `path` are in parts that were written to
    /// their end, or zero without any. After a save it is another number, and a part
    /// that was broken off changes nothing.
    pub fn whole_bytes(path: &Path) -> u64 {
        let Ok(file) = File::open(path) else {
            return 0;
        };
        let len = file.metadata().map_or(0, |of| of.len());
        let mut end = HEADER;
        while let Some(length) = length_at(&file, end, len) {
            end += WORD + length;
        }
        if end > HEADER { end } else { 0 }
    }

    /// Whether something was saved since the last call.
    pub fn take_news(&self) -> bool {
        self.news.swap(false, Ordering::Relaxed)
    }

    /// The same, for the next one to be told as well.
    pub fn has_news(&self) -> bool {
        self.news.load(Ordering::Relaxed)
    }

    /// Why nothing more is saved, the first time that somebody asks.
    pub fn take_trouble(&self) -> Option<String> {
        let trouble = self.trouble.lock();
        trouble
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }

    fn state(&self) -> MutexGuard<'_, State> {
        let state = self.state.lock();
        state.unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// What the file starts with.
    fn header(&self) -> [u8; HEADER as usize] {
        let mut header = [0; HEADER as usize];
        header[..8].copy_from_slice(MAGIC);
        header[8..].copy_from_slice(&self.key.to_le_bytes());
        header
    }

    /// Puts what was kept into `session`, in the place of what it has. Returns
    /// the note that was saved with it, or `None` if there is nothing to go on
    /// from. The work begins here.
    pub(crate) fn restore(&self, session: &mut Session) -> Option<Vec<u8>> {
        let mut state = self.state();
        let note = self.read(session, &mut state);
        if note.is_none() {
            self.forget(&mut state);
        }
        state.begun = Instant::now();
        state.saved = state.begun;
        note
    }

    fn read(&self, session: &mut Session, state: &mut State) -> Option<Vec<u8>> {
        let file = File::options().read(true).write(true).open(&self.path);
        let mut file = file.ok()?;
        let mut header = [0; HEADER as usize];
        file.read_exact(&mut header).ok()?;
        if header != self.header() {
            return None;
        }
        // A damaged part spoils the context. Those before it are read once more
        // then, without it.
        let mut most = usize::MAX;
        let (end, note) = loop {
            session.reset();
            match read_parts(&file, most, session) {
                Ok(read) => break read,
                Err(good) => most = good,
            }
        };
        if end == HEADER || file.set_len(end).is_err() {
            session.reset();
            return None;
        }
        state.tokens = session.tokens().to_vec();
        (state.file, state.size) = (Some(file), end);
        session.catch_up();
        Some(note)
    }

    /// Deletes what was kept, which is of no use.
    pub(crate) fn clear(&self) {
        self.forget(&mut self.state());
    }

    fn forget(&self, state: &mut State) {
        state.file = None;
        state.size = 0;
        state.tokens.clear();
        // There may be none.
        let _ = std::fs::remove_file(&self.path);
    }

    /// Whether it is time to save again.
    pub(crate) fn is_due(&self) -> bool {
        let state = self.state();
        let wait = self.keeping.wait(state.begun.elapsed(), state.took);
        !state.over && state.saved.elapsed() >= wait
    }

    /// Saves what `session` has come to, and `note` with it. Where that fails,
    /// nothing more is saved, and the work goes on without.
    pub(crate) fn save(&self, session: &Session, note: &[u8]) {
        let mut state = self.state();
        let begun = Instant::now();
        match self.add(session, note, &mut state) {
            Ok(()) => self.news.store(true, Ordering::Relaxed),
            Err(failed) => {
                state.over = true;
                let trouble = match &failed {
                    Failed::Full => {
                        format!("it takes more than {} MB", self.keeping.limit >> 20)
                    }
                    Failed::Damaged => "a bit of the model has flipped in memory".to_string(),
                    Failed::Other(error) => error.to_string(),
                };
                let mut said = self
                    .trouble
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *said = Some(trouble);
                match (failed, &state.file) {
                    // What was saved before is good. Whatever is left of this
                    // part has no length.
                    (Failed::Full | Failed::Damaged, Some(file)) => {
                        let _ = file.set_len(state.size);
                    }
                    // A drive that is full has better uses for its space.
                    _ => self.forget(&mut state),
                }
            }
        }
        state.saved = Instant::now();
        state.took = state.saved - begun;
    }

    /// Adds a part, or writes the file anew.
    fn add(&self, session: &Session, note: &[u8], state: &mut State) -> Result<(), Failed> {
        let is_long = state.size > 2 * session.cache_bytes() as u64;
        let goes_on = session.tokens().starts_with(&state.tokens);
        match &state.file {
            Some(file) if goes_on && !is_long => {
                let since = state.tokens.len();
                state.size = self.write_part(file, state.size, session, since, note)?;
            }
            _ => self.write_anew(session, note, state)?,
        }
        state.tokens = session.tokens().to_vec();
        Ok(())
    }

    /// Writes a file of one part, which takes the place of the one that is there.
    fn write_anew(&self, session: &Session, note: &[u8], state: &mut State) -> Result<(), Failed> {
        let mut name = self.path.as_os_str().to_os_string();
        name.push(".part");
        let partial = PathBuf::from(name);
        let mut write = || {
            let mut file = File::options()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&partial)?;
            file.write_all(&self.header())?;
            let size = self.write_part(&file, HEADER, session, 0, note)?;
            // Windows replaces no file that is open.
            state.file = None;
            std::fs::rename(&partial, &self.path)?;
            files::sync_folder_of(&self.path)?;
            (state.file, state.size) = (Some(file), size);
            Ok(())
        };
        let written = write();
        if written.is_err() {
            let _ = std::fs::remove_file(&partial);
        }
        written
    }

    /// Writes a part with what comes after the first `since` tokens, from `at` on.
    /// Returns where it ends.
    fn write_part(
        &self,
        mut file: &File,
        at: u64,
        session: &Session,
        since: usize,
        note: &[u8],
    ) -> Result<u64, Failed> {
        file.seek(SeekFrom::Start(at))?;
        let limited = Limited {
            around: Steps::to(file),
            left: self.keeping.limit.saturating_sub(at),
            is_full: false,
        };
        let mut out = BufWriter::with_capacity(AT_ONCE, limited);
        let mut write = || {
            out.write_all(&[0; WORD as usize])?;
            let sum = session.save_part(since, note, &mut out)?;
            out.write_all(&sum.to_le_bytes())?;
            Ok(out.flush()?)
        };
        let written: Result<(), Error> = write();
        let is_full = out.get_ref().is_full;
        // What it still holds of a part that failed is not written.
        let _ = out.into_parts();
        if is_full {
            return Err(Failed::Full);
        }
        written?;
        if self
            .keeping
            .is_whole
            .as_ref()
            .is_some_and(|is_whole| !is_whole())
        {
            return Err(Failed::Damaged);
        }
        let end = file.stream_position()?;
        file.seek(SeekFrom::Start(at))?;
        file.write_all(&(end - at - WORD).to_le_bytes())?;
        file.sync_data()?;
        Ok(end)
    }
}

impl fmt::Debug for Kept {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "Kept({:?})", self.path)
    }
}

/// Writes no more than so many bytes.
struct Limited<W> {
    around: W,
    left: u64,
    /// Whether more was to be written.
    is_full: bool,
}

impl<W: Write> Write for Limited<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() as u64 > self.left {
            self.is_full = true;
            return Err(io::Error::other("the file is as long as it may be"));
        }
        let count = self.around.write(bytes)?;
        self.left -= count as u64;
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.around.flush()
    }
}

/// The length of the part that begins at `at`, in a file of `len` bytes. `None`
/// if there is none, or not all of it.
fn length_at(mut file: &File, at: u64, len: u64) -> Option<u64> {
    let mut length = [0; WORD as usize];
    file.seek(SeekFrom::Start(at)).ok()?;
    file.read_exact(&mut length).ok()?;
    let length = u64::from_le_bytes(length);
    let end = length.checked_add(at + WORD)?;
    (length > 0 && end <= len).then_some(length)
}

/// Adds the parts of `file` to an empty context, `most` of them at most. Returns
/// where they end, and the note of the last one. If one is damaged, how many
/// there are before it.
fn read_parts(file: &File, most: usize, session: &mut Session) -> Result<(u64, Vec<u8>), usize> {
    let len = file.metadata().map_or(0, |of| of.len());
    let (mut at, mut note) = (HEADER, Vec::new());
    for part in 0..most {
        let Some(length) = length_at(file, at, len) else {
            break;
        };
        let mut input = BufReader::with_capacity(AT_ONCE, file.take(length));
        let read = session.restore_part(&mut input);
        match (read, input.fill_buf()) {
            (Ok(said), Ok([])) => note = said,
            _ => return Err(part),
        }
        at += WORD + length;
    }
    Ok((at, note))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_take_little_of_the_time() {
        let keeping = |every| Keeping {
            every: Duration::from_secs(every),
            rest: 20,
            limit: 0,
            is_whole: None,
        };
        let wait = |every, begun, took| {
            let [begun, took] = [begun, took].map(Duration::from_secs);
            keeping(every).wait(begun, took).as_secs()
        };
        // The first one comes at once, and then twice as late each time.
        assert_eq!(wait(10, 0, 0), 0);
        assert_eq!(wait(10, 8, 0), 4);
        assert_eq!(wait(10, 500, 0), 10);
        // Where they are slow they are fewer.
        assert_eq!(wait(10, 500, 3), 60);
        assert_eq!(wait(90, 500, 3), 90);
        assert_eq!(wait(10, 8, 3), 60);
        keeping(1).wait(Duration::MAX, Duration::MAX);
    }
}
