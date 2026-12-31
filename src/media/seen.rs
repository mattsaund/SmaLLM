//! Which images and sounds were encoded before, and who still has what came of
//! them.
//!
//! A client of a server sends the whole conversation with each question, and its
//! images as well. An encoder takes seconds for one, often longer than the model
//! takes for the answer. But the context that the conversation is in has the
//! rows, until something else takes their place. So this list says which rows
//! came of which file. It does not keep them alive, and takes no memory to speak
//! of.
//!
//! Where requests come with the same file at the same time, the first one encodes
//! it and the others wait for that. A job with many questions about one image has
//! those.

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};

use super::{File, Piece};
use crate::error::Result;
use crate::model::Media;
use crate::pulse;

/// Files whose rows are gone leave the list once it has this many.
const MANY: usize = 64;

/// The list.
#[derive(Default)]
pub(super) struct Seen {
    /// Hashes files with keys drawn at random, so nobody can make a file that
    /// passes for another one.
    hasher: RandomState,
    files: Mutex<HashMap<u64, Rows>>,
    /// Told when a file has been encoded, or could not be.
    done: Condvar,
}

/// What came of a file.
enum Rows {
    /// A thread is encoding it.
    Soon,
    /// This, if someone still has its media.
    There(Vec<Part>),
}

/// A [`Piece`] that keeps no media alive.
enum Part {
    Media(Weak<Media>),
    Other(Piece),
}

impl Part {
    fn of(piece: &Piece) -> Part {
        match piece {
            Piece::Media(media) => Part::Media(Arc::downgrade(media)),
            other => Part::Other(other.clone()),
        }
    }

    /// The piece, if it is still there.
    fn piece(&self) -> Option<Piece> {
        match self {
            Part::Media(media) => media.upgrade().map(Piece::Media),
            Part::Other(piece) => Some(piece.clone()),
        }
    }
}

impl Rows {
    /// All pieces, if they are there.
    fn pieces(&self) -> Option<Vec<Piece>> {
        match self {
            Rows::Soon => None,
            Rows::There(parts) => parts.iter().map(Part::piece).collect(),
        }
    }
}

impl Seen {
    /// What came of `file` before, if someone still has it, and otherwise what
    /// `encode` makes of it now.
    pub fn pieces_of(
        &self,
        file: &File,
        encode: impl FnOnce() -> Result<Vec<Piece>>,
    ) -> Result<Vec<Piece>> {
        let key = self.key_of(file);
        if let Some(pieces) = self.find(key) {
            return Ok(pieces);
        }
        let mut turn = Turn {
            seen: self,
            key,
            rows: None,
        };
        let pieces = encode()?;
        turn.rows = Some(Rows::There(pieces.iter().map(Part::of).collect()));
        Ok(pieces)
    }

    /// What there is of the file with this key, after a thread that encodes it is
    /// done. If that is nothing, it is on the caller to encode it.
    fn find(&self, key: u64) -> Option<Vec<Piece>> {
        let mut files = self.files();
        let mut waits = None;
        while matches!(files.get(&key), Some(Rows::Soon)) {
            waits.get_or_insert_with(pulse::wait);
            let woken = self.done.wait(files);
            files = woken.unwrap_or_else(PoisonError::into_inner);
        }
        let pieces = files.get(&key).and_then(Rows::pieces);
        if pieces.is_none() {
            files.insert(key, Rows::Soon);
        }
        pieces
    }

    fn files(&self) -> MutexGuard<'_, HashMap<u64, Rows>> {
        self.files.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn key_of(&self, file: &File) -> u64 {
        const SOME: usize = 1024;
        let mut hasher = self.hasher.build_hasher();
        match file {
            File::Image(bytes) => {
                hasher.write_u8(0);
                hasher.write(bytes);
            }
            File::Sound(sound) => {
                hasher.write_u8(1);
                hasher.write_u32(sound.rate);
                let mut bytes = [0; 4 * SOME];
                for samples in sound.samples.chunks(SOME) {
                    let places = bytes.chunks_exact_mut(4).zip(samples);
                    places.for_each(|(place, sample)| {
                        place.copy_from_slice(&sample.to_bits().to_le_bytes());
                    });
                    hasher.write(&bytes[..4 * samples.len()]);
                }
            }
        }
        hasher.finish()
    }
}

/// The turn of a thread to encode a file. When it is over the others go on, also
/// after an error or a panic.
struct Turn<'s> {
    seen: &'s Seen,
    key: u64,
    /// What came of it.
    rows: Option<Rows>,
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        let mut files = self.seen.files();
        if files.len() >= MANY {
            files.retain(|_, rows| matches!(rows, Rows::Soon) || rows.pieces().is_some());
        }
        match self.rows.take() {
            Some(rows) => files.insert(self.key, rows),
            None => files.remove(&self.key),
        };
        self.seen.done.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::wav::Sound;
    use crate::error::Error;
    use crate::model::Layout;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    fn image(byte: u8) -> File {
        File::Image(vec![byte; 100])
    }

    fn sound(rate: u32, sample: f32) -> File {
        let mut samples = vec![0.0; 3000];
        samples[2999] = sample;
        File::Sound(Sound { samples, rate })
    }

    /// Rows as an encoder makes them, with the text around them.
    fn rows(id: u64) -> Vec<Piece> {
        let media = Media::new(vec![0.5; 8], 4, Layout::Line, id).unwrap();
        vec![
            Piece::Markup("<image>".to_string()),
            Piece::Media(Arc::new(media)),
            Piece::Token(7),
        ]
    }

    fn media(pieces: &[Piece]) -> &Arc<Media> {
        match &pieces[1] {
            Piece::Media(media) => media,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_file_is_encoded_again_once_nobody_has_its_rows() {
        let seen = Seen::default();
        let count = AtomicUsize::new(0);
        let ask = |file: &File| {
            let encode = || Ok(rows(count.fetch_add(1, Ordering::Relaxed) as u64));
            seen.pieces_of(file, encode).unwrap()
        };
        let first = ask(&image(1));
        let again = ask(&image(1));
        assert_eq!(count.load(Ordering::Relaxed), 1);
        assert_eq!(again.len(), 3);
        assert!(Arc::ptr_eq(media(&first), media(&again)));
        // Another file, and one that differs in a single sample or its rate.
        let others = [
            image(2),
            sound(16000, 0.5),
            sound(16000, 0.25),
            sound(8000, 0.5),
        ];
        let kept: Vec<_> = others.iter().map(ask).collect();
        assert_eq!(count.load(Ordering::Relaxed), 5);
        others.iter().map(ask).for_each(drop);
        assert_eq!(count.load(Ordering::Relaxed), 5);
        // Someone who has the media alone is enough.
        let left = Arc::clone(media(&first));
        drop((first, again));
        assert!(Arc::ptr_eq(media(&ask(&image(1))), &left));
        drop(left);
        ask(&image(1));
        assert_eq!(count.load(Ordering::Relaxed), 6);
        drop(kept);
    }

    #[test]
    fn those_that_come_together_encode_a_file_once() {
        let seen = Seen::default();
        let count = AtomicUsize::new(0);
        let ask = || {
            seen.pieces_of(&image(1), || {
                let turn = count.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(30));
                // The first one fails, and another one takes over.
                match turn {
                    0 => Err(Error::invalid("no image")),
                    _ => Ok(rows(3)),
                }
            })
        };
        let results: Vec<_> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4).map(|_| scope.spawn(ask)).collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        assert_eq!(count.load(Ordering::Relaxed), 2);
        assert_eq!(results.iter().filter(|result| result.is_err()).count(), 1);
        assert_eq!(seen.files().len(), 1);
    }

    #[test]
    fn files_whose_rows_are_gone_leave_the_list() {
        let seen = Seen::default();
        let kept = seen.pieces_of(&image(0), || Ok(rows(0))).unwrap();
        for byte in 1..=200 {
            seen.pieces_of(&image(byte), || Ok(rows(1))).unwrap();
            assert!(seen.files().len() <= MANY);
        }
        let again = seen.pieces_of(&image(0), || Ok(rows(9))).unwrap();
        assert!(Arc::ptr_eq(media(&kept), media(&again)));
    }
}
