//! Tells whether a bit of a model has flipped in memory.
//!
//! Memory without error correction (ECC) changes a bit now and then. Radiation
//! does it, and so does a weak supply. A model is most of what a program has in
//! memory, and with a wrong weight it still writes fluent text. Its pages belong
//! to the file cache of the system. So a damaged one is there for the next
//! program as well, until the system needs the memory for something else.
//!
//! [`Integrity`] takes checksums of all the pages, and holds the pages against
//! them later. That reads every weight once, which is what a token does.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread;

use super::mmap::Mapping;
use crate::pulse::{self, Pulse};

/// Bytes that have a checksum of their own.
const BLOCK: usize = 1 << 20;

/// Threads for a check. Memory is not read any faster with more of them.
const THREADS: usize = 4;

/// The files that were opened, which are open for as long as someone uses them.
static OPEN: Mutex<Vec<Weak<Mapping>>> = Mutex::new(Vec::new());

/// Takes note of the files of a model that was opened.
pub(super) fn has_opened(map: &Arc<Mapping>) {
    let mut open = pulse::lock(&OPEN);
    open.retain(|map| map.strong_count() > 0);
    open.push(Arc::downgrade(map));
}

/// The files of all models that this program has open, encoders and voices among
/// them.
pub fn open_files() -> Vec<Arc<Mapping>> {
    pulse::lock(&OPEN)
        .iter()
        .filter_map(Weak::upgrade)
        .collect()
}

/// The checksums of files as they were in memory at some time.
pub struct Integrity {
    maps: Vec<Arc<Mapping>>,
    sums: Vec<Vec<u64>>,
}

impl Integrity {
    /// Takes the checksums of all that is in `maps`, as it is now.
    pub fn of(maps: Vec<Arc<Mapping>>) -> Integrity {
        let sums = sums_of_blocks(&maps, sum_of);
        Integrity { maps, sums }
    }

    /// Whether every bit is still what it was.
    pub fn holds(&self) -> bool {
        sums_of_blocks(&self.maps, sum_of) == self.sums
    }
}

/// What `sum` makes of each file in `maps`, for each block of it. A few threads
/// do this, since a single one reads memory slower than it could be read.
pub fn sums_of_blocks<T: Send>(
    maps: &[Arc<Mapping>],
    sum: impl Fn(&[u8]) -> T + Sync,
) -> Vec<Vec<T>> {
    // What lies between two files is not to be read.
    let files = maps.iter().flat_map(|map| {
        let files = map.files().iter();
        files.map(|file| &map.as_slice()[file.clone()])
    });
    let files: Vec<&[u8]> = files.collect();
    let blocks: Vec<(usize, &[u8])> = files
        .iter()
        .enumerate()
        .flat_map(|(file, bytes)| bytes.chunks(BLOCK).map(move |block| (file, block)))
        .collect();
    let next = AtomicUsize::new(0);
    // This counts as progress of the work that it is done for. Where it is done
    // on the side it does not, as something else may be stuck meanwhile.
    let pulse = Pulse::current();
    let work = || {
        let _carries = Pulse::carry(pulse.clone());
        let mut found = Vec::new();
        loop {
            let at = next.fetch_add(1, Ordering::Relaxed);
            let Some((_, block)) = blocks.get(at) else {
                return found;
            };
            found.push((at, sum(block)));
            if pulse.is_some() {
                pulse::beat();
            }
        }
    };
    let there = thread::available_parallelism().map_or(1, |count| count.get());
    let threads = THREADS.min(there).min(blocks.len());
    let mut found = thread::scope(|scope| {
        // Without one of them the others do its share.
        let others = (1..threads).map_while(|_| {
            let thread = thread::Builder::new().name("smallm-check".to_string());
            thread.spawn_scoped(scope, work).ok()
        });
        let others: Vec<_> = others.collect();
        let mut found = work();
        for other in others {
            found.extend(other.join().expect("a checksum does not panic"));
        }
        found
    });
    found.sort_unstable_by_key(|&(at, _)| at);
    let mut sums: Vec<Vec<T>> = files.iter().map(|_| Vec::new()).collect();
    for (at, sum) in found {
        sums[blocks[at].0].push(sum);
    }
    sums
}

/// A checksum of `block`: for each eighth word the sum of all of them, and the
/// sum of what that was after each one. The second tells words that changed
/// places. This is Fletcher's checksum with 64 bits, which the compiler turns
/// into vector code, so it is as fast as the memory.
fn sum_of(block: &[u8]) -> u64 {
    const WORDS: usize = 8;
    let (mut sums, mut of_sums) = ([0u64; WORDS], [0u64; WORDS]);
    let mut add = |stripe: &[u8]| {
        for (i, word) in stripe.chunks_exact(8).enumerate() {
            let word = u64::from_le_bytes(word.try_into().expect("eight bytes"));
            sums[i] = sums[i].wrapping_add(word);
            of_sums[i] = of_sums[i].wrapping_add(sums[i]);
        }
    };
    let mut stripes = block.chunks_exact(8 * WORDS);
    stripes.by_ref().for_each(&mut add);
    let rest = stripes.remainder();
    let mut last = [0; 8 * WORDS];
    last[..rest.len()].copy_from_slice(rest);
    add(&last);
    sums.iter()
        .chain(&of_sums)
        .fold(block.len() as u64, |all, sum| {
            // The factor is odd, so no two sums become the same.
            (all.rotate_left(29) ^ sum).wrapping_mul(0x9E37_79B1_85EB_CA87)
        })
}

#[cfg(test)]
mod tests {
    use super::super::Gguf;
    use super::*;
    use crate::tensor::TensorType;
    use crate::testing::TinyModel;
    use std::fs::OpenOptions;
    use std::io::{Seek, SeekFrom, Write};
    use std::path::PathBuf;

    #[test]
    fn a_checksum_sees_every_bit_and_its_place() {
        for len in [0, 1, 7, 8, 63, 64, 65, 200] {
            let mut block: Vec<u8> = (0..len).map(|i| (i * 37 % 251) as u8).collect();
            let sum = sum_of(&block);
            for bit in 0..8 * len {
                block[bit / 8] ^= 1 << (bit % 8);
                assert_ne!(sum_of(&block), sum, "bit {bit} of {len} bytes");
                block[bit / 8] ^= 1 << (bit % 8);
            }
            assert_eq!(sum_of(&block), sum);
            // Another number of zeros is something else as well.
            assert_ne!(sum_of(&vec![0; len]), sum_of(&vec![0; len + 1]));
        }
        // Lines that changed places have the same words.
        let mut block: Vec<u8> = (0..640).map(|i| (i % 251) as u8).collect();
        let sum = sum_of(&block);
        let (first, second) = block.split_at_mut(64);
        first.swap_with_slice(&mut second[64..128]);
        assert_ne!(sum_of(&block), sum);
    }

    /// A model in a file of its own, which goes away in the end.
    struct Model(PathBuf);

    impl Model {
        fn new(name: &str) -> Model {
            let name = format!("smallm-integrity-{name}-{}", std::process::id());
            let path = std::env::temp_dir().join(name);
            std::fs::write(&path, TinyModel::new("llama", TensorType::Q4_0).build()).unwrap();
            Model(path)
        }

        /// Flips a bit of the byte at `at`, on the drive as well.
        #[cfg_attr(any(target_os = "openbsd", target_vendor = "apple"), allow(dead_code))]
        fn flip(&self, at: usize) {
            let byte = std::fs::read(&self.0).unwrap()[at] ^ 16;
            let mut file = OpenOptions::new().write(true).open(&self.0).unwrap();
            file.seek(SeekFrom::Start(at as u64)).unwrap();
            file.write_all(&[byte]).unwrap();
        }
    }

    impl Drop for Model {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[cfg_attr(any(target_os = "openbsd", target_vendor = "apple"), allow(dead_code))]
    fn open(model: &Model) -> Arc<Mapping> {
        Arc::new(Mapping::open(&model.0).unwrap())
    }

    // OpenBSD keeps what is written to a file apart from what is mapped of it. Apple's
    // systems leave a private mapping as the file was when it was made. So there is no way
    // for a test to change the memory of a model there.
    #[cfg(not(any(target_os = "openbsd", target_vendor = "apple")))]
    #[test]
    fn a_flipped_bit_of_a_model_is_noticed() {
        let models = [Model::new("a"), Model::new("b")];
        let maps: Vec<_> = models.iter().map(open).collect();
        let len = maps[1].len();
        let integrity = Integrity::of(maps);
        assert!(integrity.holds());
        for at in [0, len / 2, len - 1] {
            for model in &models {
                model.flip(at);
                assert!(!integrity.holds());
                model.flip(at);
                assert!(integrity.holds());
            }
        }
    }

    #[test]
    fn models_are_known_as_long_as_they_are_open() {
        let model = Model::new("open");
        let is_known = || {
            let of_model = |map: &Arc<Mapping>| map.paths() == [model.0.clone()];
            open_files().iter().any(of_model)
        };
        assert!(!is_known());
        let first = Gguf::open(&model.0).unwrap();
        let second = Gguf::open(&model.0).unwrap();
        drop(first);
        assert!(is_known());
        drop(second);
        assert!(!is_known());
    }

    #[test]
    fn a_check_counts_only_for_the_work_that_wants_it() {
        let maps = [Arc::new(Mapping::from_vec(vec![1; 5 * BLOCK]))];
        let pulse = Pulse::new();
        sums_of_blocks(&maps, sum_of);
        assert_eq!(pulse.beats(), 0);
        let _carries = Pulse::carry(Some(Arc::clone(&pulse)));
        sums_of_blocks(&maps, sum_of);
        assert_eq!(pulse.beats(), 5);
    }

    #[test]
    fn the_blocks_of_each_file_are_in_order() {
        let bytes: Vec<u8> = (0..5 * BLOCK / 2).map(|i| (i / BLOCK) as u8).collect();
        let maps = [bytes, vec![7; 10], Vec::new()].map(|bytes| Arc::new(Mapping::from_vec(bytes)));
        let blocks = sums_of_blocks(&maps, |block| (block[0], block.len()));
        let expected = [
            vec![(0, BLOCK), (1, BLOCK), (2, BLOCK / 2)],
            vec![(7, 10)],
            Vec::new(),
        ];
        assert_eq!(blocks, expected);
    }

    /// A bit that flipped in memory alone. The program may write to its own
    /// memory through a file, whatever is said of the pages. The system gives it
    /// a copy of the page then, which goes when the page is read again.
    #[cfg(target_os = "linux")]
    #[test]
    fn what_was_damaged_in_memory_is_read_again() {
        let model = Model::new("memory");
        let map = open(&model);
        let integrity = Integrity::of(vec![Arc::clone(&map)]);
        for is_locked in [false, true] {
            // Not everyone may lock this much.
            if is_locked && map.lock().is_err() {
                break;
            }
            let byte = &map.as_slice()[map.len() / 2];
            let (at, damaged) = (std::ptr::from_ref(byte) as u64, *byte ^ 2);
            let written = OpenOptions::new()
                .write(true)
                .open("/proc/self/mem")
                .and_then(|mut memory| {
                    memory.seek(SeekFrom::Start(at))?;
                    memory.write_all(&[damaged])
                });
            // Some systems do not allow this.
            if written.is_err() {
                return;
            }
            assert!(!integrity.holds());
            map.read_again().unwrap();
            assert!(integrity.holds());
        }
    }
}
