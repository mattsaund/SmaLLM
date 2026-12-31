//! Reads the weights of a model before they are used, on Linux and Android.
//!
//! A page that is not in memory yet comes from the drive when a thread meets it,
//! and the thread waits. That leaves a fast drive idle most of the time, and asks
//! a slow one for many small pieces, which take it longer than a few large ones.
//! So a thread of its own asks for the weights, in the order in which they are
//! needed and in large portions. A thread that computes waits until that one has
//! what it needs, in place of fetching it ([`Mapping::wait_for`]).
//!
//! Linux sorts what an SD card or a hard disk is to read by where it lies, and
//! goes on in one direction while there is more to read. What a program misses
//! elsewhere waits for half a second then, the most that Linux lets anything
//! wait. So such a drive gets two requests at a time: the one that it works on,
//! and the next one, which its driver holds ready. That leaves nothing to sort,
//! the drive is never idle, and what else is missing comes after these two.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::mmap::Mapping;
use crate::memory;
use crate::pulse::{self, Pulse};

/// Bytes of a piece of the file. Linux reads this much for one call at least,
/// and ignores the rest of a longer range where the drive takes no more at a
/// time. A program is not told how much that is.
const PIECE: usize = 128 * 1024;

/// No system has smaller pages.
const PAGE: usize = 4096;

/// Less than this is there at once.
const LEAST: usize = 1024 * 1024;

/// So many portions are on their way at a time.
const PORTIONS: usize = 2;

/// How many pieces a slow drive is asked for together. That is half a megabyte,
/// which such drives read as one request.
const REQUEST: usize = 4;

/// What a thread waits for goes before all others, unless it is among the next
/// ones anyway: 64 megabytes, more than a layer of a small model. Reading that in
/// the order of the file is faster than reading what is needed first and the rest
/// around it later. An SD card gave 63 megabytes in a second in place of 58.
const SOON: usize = 512;

/// The same for a drive that is faster than its driver is with one request after
/// the other. It has a long queue, and nothing in it is sorted. That queue has room
/// for this many. Where it is full the thread that asks waits, and if the drive has
/// died that thread cannot be stopped, nor can the program end.
const MOST_PIECES: usize = 32;

/// How many pieces to ask for together, after `count` of them have kept the drive
/// busy for `time`. A very slow one gets less than a whole request at once, since
/// whatever else is missing waits for two of them.
fn next_portion(count: usize, time: Duration) -> usize {
    let piece = time.as_secs_f64() / count as f64;
    // Over a gigabyte in a second is a drive on PCIe, or memory: a part of the file
    // may be there already. So this takes a few steps.
    if piece < 125e-6 {
        return (count * 2).min(MOST_PIECES);
    }
    ((0.03 / piece) as usize).clamp(1, REQUEST)
}

/// The pieces that `range` lies in.
fn pieces_of(range: &Range<usize>) -> Range<usize> {
    range.start / PIECE..range.end.div_ceil(PIECE)
}

/// What to ask for so that `portion` comes: from the start of each piece to the
/// end of the pieces that follow it without a gap. The first call for such a run
/// has the drive read as much of it at once as it can. Those after it are for
/// what that call has ignored.
fn runs(portion: &[usize]) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::with_capacity(portion.len());
    for &piece in portion.iter().rev() {
        let end = match runs.last() {
            Some(next) if next.start == piece + 1 => next.end,
            _ => piece + 1,
        };
        runs.push(piece..end);
    }
    runs.reverse();
    runs
}

/// What of a mapping is read ahead.
#[derive(Default)]
pub(super) struct Ahead {
    /// Whether a thread is at it. Without one there is nothing to wait for.
    is_at_work: AtomicBool,
    pieces: Mutex<Pieces>,
    /// Some of them have come, or no more will.
    came: Condvar,
}

#[derive(Default)]
struct Pieces {
    /// Those that have not come yet, a bit for each piece of the file.
    missing: Vec<u64>,
    /// Those that threads wait for. They go before all others.
    wanted: Vec<Range<usize>>,
}

impl Pieces {
    fn is_missing(&self, piece: usize) -> bool {
        let word = self.missing.get(piece / 64);
        word.is_some_and(|word| word >> (piece % 64) & 1 == 1)
    }

    /// The next pieces to ask for, `count` at most: what threads wait for, where
    /// that would take long otherwise, and then what comes next in `order`. `asked`
    /// are on their way already.
    fn portion(&self, order: &mut Order, asked: &VecDeque<Portion>, count: usize) -> Vec<usize> {
        let mut portion = Vec::with_capacity(count);
        let is_new = |piece: usize, portion: &[usize]| {
            let is_asked = asked.iter().any(|(pieces, _)| pieces.contains(&piece));
            self.is_missing(piece) && !is_asked && !portion.contains(&piece)
        };
        for piece in self.wanted.iter().cloned().flatten() {
            if portion.len() < count && is_new(piece, &portion) && !order.has_soon(piece) {
                portion.push(piece);
            }
        }
        while portion.len() < count {
            let Some(piece) = order.next() else {
                break;
            };
            if is_new(piece, &portion) {
                portion.push(piece);
            }
        }
        portion
    }
}

/// The pieces in the order in which they are to come.
struct Order(VecDeque<Range<usize>>);

impl Order {
    /// Whether `piece` is one of the next.
    fn has_soon(&self, piece: usize) -> bool {
        let mut left = SOON;
        self.0
            .iter()
            .take_while(|range| {
                let is_near = left > 0;
                left = left.saturating_sub(range.len());
                is_near
            })
            .any(|range| range.contains(&piece))
    }
}

impl Iterator for Order {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        loop {
            match self.0.front_mut()?.next() {
                Some(piece) => return Some(piece),
                None => self.0.pop_front(),
            };
        }
    }
}

/// Pieces that are on their way, and since when.
type Portion = (Vec<usize>, Instant);

impl Ahead {
    fn lock(&self) -> MutexGuard<'_, Pieces> {
        let pieces = self.pieces.lock();
        pieces.unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Whether the thread may begin with `order`. It may not while another one is
    /// at it.
    fn begin(&self, order: &[Range<usize>], count: usize) -> bool {
        let mut pieces = self.lock();
        if self.is_at_work.load(Ordering::Relaxed) {
            return false;
        }
        pieces.missing = vec![0; count.div_ceil(64)];
        for piece in order.iter().cloned().flatten() {
            pieces.missing[piece / 64] |= 1 << (piece % 64);
        }
        self.is_at_work.store(true, Ordering::Relaxed);
        true
    }

    /// Says that nothing more comes. Whoever still waits fetches it.
    fn end(&self) {
        let mut pieces = self.lock();
        pieces.missing = Vec::new();
        self.is_at_work.store(false, Ordering::Relaxed);
        drop(pieces);
        self.came.notify_all();
    }

    /// Waits until none of `wanted` is missing. Whatever comes meanwhile is
    /// progress of the work that waits.
    fn wait_for(&self, wanted: Range<usize>) {
        let is_missing = |pieces: &Pieces| wanted.clone().any(|piece| pieces.is_missing(piece));
        let mut pieces = self.lock();
        if !is_missing(&pieces) {
            return;
        }
        pieces.wanted.push(wanted.clone());
        while is_missing(&pieces) {
            let waited = self.came.wait(pieces);
            pieces = waited.unwrap_or_else(|poisoned| poisoned.into_inner());
            pulse::beat();
        }
        // Another thread may wait for the same ones.
        let own = pieces.wanted.iter().position(|other| *other == wanted);
        if let Some(own) = own {
            pieces.wanted.swap_remove(own);
        }
    }
}

/// Ends the reading when it is dropped, however that comes.
struct Ends<'a>(&'a Ahead);

impl Drop for Ends<'_> {
    fn drop(&mut self) {
        self.0.end();
    }
}

impl Mapping {
    /// Reads `ranges` of the file into memory in the background, in this order
    /// but for what a thread waits for. What arrives counts for the work that
    /// calls this.
    ///
    /// Nothing happens where they do not fit in the memory that is available,
    /// since they would push each other out, or while other ranges are read.
    pub fn read_ahead(self: &Arc<Self>, ranges: Vec<Range<usize>>) {
        let bytes: usize = ranges.iter().map(|range| range.len()).sum();
        let fits = || memory::available().is_some_and(|available| bytes as u64 <= available);
        if !self.is_mapped() || bytes < LEAST || !fits() {
            return;
        }
        let count = self.len().div_ceil(PIECE);
        let within = |pieces: Range<usize>| pieces.start.min(count)..pieces.end.min(count);
        let order: Vec<_> = ranges.iter().map(pieces_of).map(within).collect();
        if !self.ahead.begin(&order, count) {
            return;
        }
        let map = Arc::clone(self);
        let pulse = Pulse::current();
        let read = move || {
            // A slow drive looks like one that is dead otherwise.
            let _carries = Pulse::carry(pulse);
            let _ends = Ends(&map.ahead);
            map.fetch(order);
        };
        // Without the thread the pages are read as they are used.
        let thread = std::thread::Builder::new().name("smallm-ahead".to_string());
        if thread.spawn(read).is_err() {
            self.ahead.end();
        }
    }

    /// Asks for everything in `order`, and looks at it when it has come.
    fn fetch(self: &Arc<Self>, order: Vec<Range<usize>>) {
        let mut order = Order(order.into());
        let mut count = REQUEST;
        let mut asked: VecDeque<Portion> = VecDeque::new();
        // When the last portion came.
        let mut last = Instant::now();
        // Nobody else may have the file any more.
        while Arc::strong_count(self) > 1 {
            while asked.len() < PORTIONS {
                // Asking takes long by itself where the driver of a card has
                // this thread wait until the card has taken a request.
                let since = Instant::now();
                let portion = self.ahead.lock().portion(&mut order, &asked, count);
                match count > REQUEST {
                    // Large requests are no better for a fast drive.
                    true => portion.iter().for_each(|&piece| self.ask(piece..piece + 1)),
                    false => runs(&portion).into_iter().for_each(|run| self.ask(run)),
                }
                asked.push_back((portion, since));
            }
            let Some((portion, since)) = asked.pop_front() else {
                break;
            };
            if portion.is_empty() {
                break;
            }
            portion.iter().for_each(|&piece| self.meet(piece));
            // It was busy with the one before until that came.
            let now = Instant::now();
            count = next_portion(portion.len(), now - since.max(last));
            last = now;
            let mut pieces = self.ahead.lock();
            for piece in portion {
                pieces.missing[piece / 64] &= !(1 << (piece % 64));
            }
            drop(pieces);
            // Who waits goes on while the drive reads the next portion.
            self.ahead.came.notify_all();
        }
    }

    /// Asks the drive for pieces that lie next to each other.
    fn ask(&self, pieces: Range<usize>) {
        self.ask_for(pieces.start * PIECE..pieces.end * PIECE);
    }

    /// Looks at each page of a piece, and waits for those that are on their way.
    fn meet(&self, piece: usize) {
        let piece = piece * PIECE..(piece + 1) * PIECE;
        for file in self.files() {
            let there = piece.start.max(file.start)..piece.end.min(file.end);
            for page in there.step_by(PAGE) {
                std::hint::black_box(self.as_slice()[page]);
            }
        }
        pulse::beat();
    }

    /// Waits for a part of the file that is being read ahead. It goes before
    /// everything else then, unless its turn is near. A thread that comes to it
    /// earlier would fetch it page by page, and the drive would have many small
    /// pieces to read. Each arrival counts for the work that waits.
    ///
    /// This returns at once when nothing is read ahead, or not this part.
    pub fn wait_for(&self, range: Range<usize>) {
        if self.ahead.is_at_work.load(Ordering::Relaxed) {
            self.ahead.wait_for(pieces_of(&range));
        }
    }

    /// Asks for `ranges` together, which are small and all over the file, while
    /// the drive is busy with what is read ahead. Each of them would wait for its
    /// turn otherwise when it is used. At other times this does nothing.
    pub fn read_soon(&self, ranges: impl Iterator<Item = Range<usize>>) {
        if self.ahead.is_at_work.load(Ordering::Relaxed) {
            ranges.for_each(|range| self.ask_for(range));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file of `lens` bytes in as many parts, and the mapping of them.
    fn files(name: &str, lens: &[usize]) -> (Vec<std::path::PathBuf>, Arc<Mapping>) {
        let part = |(part, &len): (usize, &usize)| {
            let name = format!("smallm-ahead-{name}-{}-{part}", std::process::id());
            let path = std::env::temp_dir().join(name);
            let bytes: Vec<u8> = (0..len).map(|n| (n / 7) as u8).collect();
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let paths: Vec<_> = lens.iter().enumerate().map(part).collect();
        let map = Arc::new(Mapping::open_all(&paths).unwrap());
        assert!(map.is_mapped());
        (paths, map)
    }

    fn remove(paths: &[std::path::PathBuf]) {
        for path in paths {
            std::fs::remove_file(path).unwrap();
        }
    }

    fn wait_for_the_end(map: &Arc<Mapping>) {
        while Arc::strong_count(map) > 1 {
            std::thread::yield_now();
        }
        assert!(!map.ahead.is_at_work.load(Ordering::Relaxed));
        assert!(map.ahead.lock().wanted.is_empty());
    }

    /// What is read ahead stays as it is, threads that wait for parts of it go
    /// on, and a mapping that goes away meanwhile stops it.
    #[test]
    fn a_mapping_is_read_ahead() {
        let len = 9_000_001;
        let (paths, _) = files("whole", &[len]);
        for waits in [true, false] {
            let map = Arc::new(Mapping::open(&paths[0]).unwrap());
            // One that ends within a page, one in the same piece, one from
            // before both, one that goes on past the end of the file, and one
            // that is not in it.
            map.read_ahead(vec![
                800_000..1_500_000,
                1_500_001..1_500_002,
                100..900_000,
                1_600_000..19_000_000,
                19_000_000..19_000_001,
            ]);
            // Rows of a table in between, the last one of the file among them.
            map.read_soon([5..6, 70_000..70_100, len - 10..len].into_iter());
            if !waits {
                continue;
            }
            std::thread::scope(|scope| {
                for part in 0..4 {
                    let map = &map;
                    scope.spawn(move || {
                        // From the end, against the order it is read in.
                        for start in (0..len).step_by(1_000_000).rev() {
                            let end = (start + 1_000_000 + part).min(len);
                            map.wait_for(start..end);
                            let right = |(n, &byte): (usize, &u8)| byte == ((start + n) / 7) as u8;
                            let bytes = map.as_slice()[start..end].iter().enumerate();
                            assert!(bytes.step_by(997).all(right));
                        }
                    });
                }
            });
            wait_for_the_end(&map);
            // There is nothing to wait for any more.
            map.wait_for(0..len);
        }
        remove(&paths);
        assert!(memory::available().unwrap() > 1024 * 1024);
    }

    /// Whoever waits for a slow drive sees that it is not a dead one. Nothing is
    /// read that lies between two files, where there is no memory, and nothing
    /// twice.
    #[test]
    fn what_was_read_ahead_counts() {
        let (paths, map) = files("counts", &[5000, 20_000_000, 70_000]);
        let pulse = Pulse::new();
        {
            let _carries = Pulse::carry(Some(Arc::clone(&pulse)));
            map.read_ahead(vec![3_000_000..4_000_000, 0..map.len(), 0..9_000_000]);
        }
        wait_for_the_end(&map);
        assert_eq!(pulse.beats(), map.len().div_ceil(PIECE) as u64);
        remove(&paths);
    }

    /// Those who wait see each arrival, and what they wait for goes first where it
    /// would take long. When nothing more comes they fetch it themselves.
    #[test]
    fn who_waits_is_served_first() {
        // As many as come soon, and then those that somebody waits for.
        const FAR: usize = 20 + SOON;
        let ahead = Ahead::default();
        assert!(ahead.begin(&[0..10, 20..FAR + 10], FAR + 100));
        assert!(!ahead.begin(&[40..50, 60..61], 100));
        // Neither of these is missing.
        ahead.wait_for(10..20);
        ahead.wait_for(5..5);
        let pulse = Pulse::new();
        let waits = |wanted: Range<usize>| {
            let _carries = Pulse::carry(Some(Arc::clone(&pulse)));
            ahead.wait_for(wanted);
        };
        let has = |count: usize| {
            while ahead.lock().wanted.len() != count {
                std::thread::yield_now();
            }
        };
        std::thread::scope(|scope| {
            scope.spawn(|| waits(FAR + 5..FAR + 7));
            has(1);
            // One of these two comes soon.
            scope.spawn(|| waits(FAR..FAR + 1));
            has(2);
            scope.spawn(|| waits(19..21));
            has(3);
            let ranges = [0..10, 20..FAR, FAR..FAR + 10];
            let mut order = Order(ranges.into());
            let mut asked = VecDeque::new();
            let first = ahead.lock().portion(&mut order, &asked, 5);
            assert_eq!(first, [FAR + 5, FAR + 6, FAR, 0, 1]);
            asked.push_back((first, Instant::now()));
            let second = ahead.lock().portion(&mut order, &asked, 14);
            let rest: Vec<usize> = (2..10).chain(20..26).collect();
            assert_eq!(second, rest);
            // The first of what each waits for comes, then the other.
            for (piece, left) in [(FAR + 5, 3), (FAR, 2), (20, 1)] {
                ahead.lock().missing[piece / 64] &= !(1 << (piece % 64));
                ahead.came.notify_all();
                has(left);
            }
            ahead.end();
            has(0);
        });
        assert!(pulse.beats() >= 2);
        // Nobody waits when nothing is read.
        ahead.wait_for(0..10);
        assert!(ahead.begin(&[40..50, 60..61], 100));
    }

    #[test]
    fn a_run_is_asked_for_as_a_whole_first() {
        assert_eq!(
            runs(&[3, 4, 5, 9, 7, 8]),
            [3..6, 4..6, 5..6, 9..10, 7..9, 8..9]
        );
        assert!(runs(&[]).is_empty());
    }

    /// A slow drive has two requests at a time once it has shown how fast it is, and
    /// a fast one a long queue. Nothing else waits for long on either.
    #[test]
    fn portions_follow_the_drive() {
        // Two old cards, a good one, a hard disk, a drive on SATA and two on PCIe.
        let drives = [
            (1, 1),
            (10, 2),
            (90, REQUEST),
            (200, REQUEST),
            (550, REQUEST),
            (1500, MOST_PIECES),
            (7000, MOST_PIECES),
        ];
        for (megabytes, expected) in drives {
            let time = |count: usize| {
                Duration::from_secs_f64((count * PIECE) as f64 / f64::from(megabytes) / 1e6)
            };
            // It may have looked faster or slower than it is.
            for first in [1, REQUEST, MOST_PIECES] {
                let mut count = first;
                for _ in 0..5 {
                    count = next_portion(count, time(count));
                }
                assert_eq!(count, expected, "{megabytes} MB/s");
                let waits = time(PORTIONS * count).as_millis();
                assert!(count == 1 || waits <= 60, "{megabytes} MB/s: {waits} ms");
            }
        }
        // What is in memory comes at once.
        assert_eq!(next_portion(REQUEST, Duration::ZERO), 2 * REQUEST);
    }
}
