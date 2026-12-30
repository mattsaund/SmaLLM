//! A read-only view of a model file.
//!
//! The file is memory mapped where the platform allows it. Mapped pages are
//! shared with the page cache, so loading is instant and the weights cost no
//! private memory. Platforms without a mapping call read the file into the
//! heap instead.
//!
//! A model in several files is mapped as one: the files lie one after
//! another in a range of addresses, and an offset says where a tensor is
//! whichever file it came from.

#[cfg(any(target_os = "linux", target_os = "android"))]
use std::collections::VecDeque;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(any(target_os = "linux", target_os = "android"))]
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::Result;
use crate::pulse::{self, Pulse};

/// Files that are mapped together start at multiples of this, which is what
/// Windows maps at and a multiple of every page size in use.
const FILE_ALIGNMENT: usize = 64 * 1024;

/// The bytes of a model's files, mapped or owned.
pub struct Mapping {
    ptr: *const u8,
    len: usize,
    /// Where each file is. What lies between two of them is not to be read.
    files: Vec<Range<usize>>,
    /// What they are called. Bytes that were in memory already have no name.
    paths: Vec<PathBuf>,
    backing: Backing,
    /// The files themselves, to say what the system may drop of them.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    opened: Vec<File>,
    /// Whether the pages are kept in memory, see [`lock`](Self::lock).
    #[cfg(any(target_os = "linux", target_os = "android"))]
    is_locked: AtomicBool,
}

/// What keeps the bytes alive, and how to release them.
enum Backing {
    /// A memory mapping made by the operating system.
    #[cfg(any(unix, windows))]
    Mapped,
    /// A heap buffer. Also used for models built in memory.
    Heap(#[allow(dead_code)] Vec<u8>),
}

// The mapping is read-only for its whole life, so sharing it is safe.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    /// Opens `path` read-only.
    pub fn open(path: &Path) -> Result<Mapping> {
        Mapping::open_all(&[path])
    }

    /// Opens files that belong together read-only, one after another.
    /// [`files`](Self::files) says where each one is.
    pub fn open_all<P: AsRef<Path>>(paths: &[P]) -> Result<Mapping> {
        let too_large =
            || crate::Error::invalid("the model is larger than this system can address");
        let mut files = Vec::with_capacity(paths.len());
        let mut opened = Vec::with_capacity(paths.len());
        let mut end = 0usize;
        for path in paths {
            let path = path.as_ref();
            let file = match File::open(path) {
                // The name matters when a part of a model is missing.
                Err(error) if paths.len() > 1 => {
                    let what = format!("{}: {error}", path.display());
                    return Err(std::io::Error::new(error.kind(), what).into());
                }
                file => file?,
            };
            let len = usize::try_from(file.metadata()?.len()).map_err(|_| too_large())?;
            let start = end
                .checked_next_multiple_of(FILE_ALIGNMENT)
                .ok_or_else(too_large)?;
            end = start.checked_add(len).ok_or_else(too_large)?;
            files.push(start..end);
            opened.push(file);
        }
        let mut mapping = match files.iter().any(|file| file.is_empty()) {
            true => Mapping::read_files(opened, files),
            false => Mapping::map_files(opened, files),
        }?;
        mapping.paths = paths.iter().map(|path| path.as_ref().into()).collect();
        Ok(mapping)
    }

    /// Wraps bytes that are already in memory.
    pub fn from_vec(bytes: Vec<u8>) -> Mapping {
        let whole = 0..bytes.len();
        Mapping {
            ptr: bytes.as_ptr(),
            len: bytes.len(),
            files: vec![whole],
            paths: Vec::new(),
            backing: Backing::Heap(bytes),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            opened: Vec::new(),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            is_locked: AtomicBool::new(false),
        }
    }

    /// All the files, with what lies between them.
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `ptr` points at `len` bytes for as long as `self` lives,
        // and nothing writes to them. Those of the files are readable, and
        // the parser hands out no others.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Where each file is, in order.
    pub fn files(&self) -> &[Range<usize>] {
        &self.files
    }

    /// What each file is called, as it was opened.
    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    /// Size of the mapping in bytes: of the file, or of all of them with
    /// what lies between them.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when there are no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// True when the bytes are shared with the page cache.
    pub fn is_mapped(&self) -> bool {
        !matches!(self.backing, Backing::Heap(_))
    }

    /// Reads every page of the file into memory and keeps it there, so that
    /// the system cannot drop the weights under memory pressure and read
    /// them again later. This gives up the on-demand loading, so it is for
    /// machines with slow storage and memory to spare. It fails when the
    /// file is larger than the process may lock (`ulimit -l` on Linux), and
    /// for anyone but root on DragonFly BSD, illumos and Solaris. Windows lets
    /// a process lock as much as it may hold at least, so that is raised first.
    ///
    /// This is done a piece at a time, so that who watches sees it go on. When
    /// it fails, nothing stays locked.
    #[cfg(unix)]
    pub fn lock(&self) -> std::io::Result<()> {
        for (index, piece) in self.pieces().enumerate() {
            // SAFETY: the range is this mapping's own, which stays valid for
            // as long as `self` does. Locking only changes how pages are
            // kept.
            if unsafe { sys::mlock(self.ptr.add(piece.start).cast(), piece.len()) } != 0 {
                let error = std::io::Error::last_os_error();
                self.unlock(index);
                return Err(error);
            }
            pulse::beat();
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        self.is_locked.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// Lets the system drop the first `count` pieces again.
    #[cfg(unix)]
    fn unlock(&self, count: usize) {
        for piece in self.pieces().take(count) {
            // SAFETY: the range is this mapping's own. Unlocking only changes
            // how pages are kept.
            unsafe { sys::munlock(self.ptr.add(piece.start).cast(), piece.len()) };
        }
    }

    /// The files in pieces that a slow drive reads in less than a second. Each
    /// begins with a page.
    #[cfg(any(unix, windows))]
    fn pieces(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        const PIECE: usize = 16 * 1024 * 1024;
        self.files.iter().flat_map(|file| {
            let starts = file.clone().step_by(PIECE);
            starts.map(|start| start..(start + PIECE).min(file.end))
        })
    }

    /// Reads every page of the file into memory and keeps it there, as above.
    #[cfg(windows)]
    pub fn lock(&self) -> std::io::Result<()> {
        // What the system needs of it for itself.
        const OVERHEAD: usize = 1024 * 1024;
        let failed = |done: i32| match done {
            0 => Err(std::io::Error::last_os_error()),
            _ => Ok(()),
        };
        let bytes: usize = self.files.iter().map(|file| file.len()).sum();
        if bytes == 0 {
            return Ok(());
        }
        let (mut least, mut most) = (0, 0);
        // SAFETY: the calls ask and say how much memory this process may hold.
        // They write to the two numbers alone.
        unsafe {
            let process = sys::GetCurrentProcess();
            failed(sys::GetProcessWorkingSetSize(
                process, &mut least, &mut most,
            ))?;
            let more = bytes + OVERHEAD;
            failed(sys::SetProcessWorkingSetSize(
                process,
                least + more,
                most + more,
            ))?;
        }
        for piece in self.pieces() {
            // SAFETY: the range is this mapping's own, which stays valid for as
            // long as `self` does. Locking only changes how pages are kept.
            failed(unsafe { sys::VirtualLock(self.ptr.add(piece.start).cast(), piece.len()) })?;
            pulse::beat();
        }
        Ok(())
    }

    /// Locking pages is not supported here.
    #[cfg(not(any(unix, windows)))]
    pub fn lock(&self) -> std::io::Result<()> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "this system cannot lock memory",
        ))
    }

    /// Has the system read `ranges` of the file into its cache in the
    /// background, in order, while the program goes on. Many reads are on
    /// their way at a time then. Threads that find a page missing wait for
    /// one each, which leaves a fast drive idle: a model of 0.8 GB on an
    /// NVMe drive has its first token after 0.22 seconds in place of 0.28.
    /// What arrives counts for the work that calls this.
    ///
    /// Nothing happens where the ranges do not fit in the memory that is
    /// available, since they would push each other out.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub fn read_ahead(self: &Arc<Self>, ranges: Vec<Range<usize>>) {
        // Linux reads this much for one call at least. It ignores the rest of
        // a longer range.
        const PIECE: usize = 128 * 1024;
        // Less than this is there at once.
        const LEAST: usize = 1024 * 1024;
        // This much is on its way at a time, which keeps any drive busy. With
        // more a thread that finds a page missing would wait for all of it.
        const PIECES: usize = 64;
        // No system has smaller pages.
        const PAGE: usize = 4096;
        let bytes: usize = ranges.iter().map(|range| range.len()).sum();
        let fits = || available_memory().is_some_and(|available| bytes as u64 <= available);
        if !self.is_mapped() || bytes < LEAST || !fits() {
            return;
        }
        let map = Arc::clone(self);
        let pulse = Pulse::current();
        let read = move || {
            // What arrives is progress of the work that waits for it. A slow
            // drive looks like one that is dead otherwise.
            let _carries = Pulse::carry(pulse);
            let arrives = |piece: Range<usize>| {
                for file in &map.files {
                    let there = piece.start.max(file.start)..piece.end.min(file.end);
                    for page in there.step_by(PAGE) {
                        std::hint::black_box(map.as_slice()[page]);
                    }
                }
                pulse::beat();
            };
            let mut on_the_way = VecDeque::with_capacity(PIECES);
            let mut from = 0;
            for range in ranges {
                // Two ranges may share a piece.
                from = from.max(range.start / PIECE * PIECE);
                while from < range.end.min(map.len) {
                    // Nobody else has the file any more.
                    if Arc::strong_count(&map) == 1 {
                        return;
                    }
                    let piece = from..(from + PIECE).min(map.len);
                    // SAFETY: the piece is the mapping's own and begins with a
                    // page. The system may read it, and changes nothing.
                    unsafe {
                        let start = map.ptr.add(from).cast_mut().cast();
                        sys::madvise(start, piece.len(), sys::MADV_WILLNEED);
                    }
                    if on_the_way.len() == PIECES {
                        on_the_way.pop_front().into_iter().for_each(arrives);
                    }
                    on_the_way.push_back(piece);
                    from += PIECE;
                }
            }
            on_the_way.into_iter().for_each(arrives);
        };
        // Without the thread the pages are read as they are used.
        let thread = std::thread::Builder::new().name("smallm-ahead".to_string());
        let _ = thread.spawn(read);
    }

    /// Other systems read the pages as they are used.
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    pub fn read_ahead(self: &Arc<Self>, _: Vec<Range<usize>>) {}

    /// Lets the system count the pages that were read so far as free again.
    /// They are read again, mostly from its file cache, when they are needed.
    /// This is for weights that now are elsewhere.
    #[cfg(unix)]
    pub fn forget(&self) {
        if !self.is_mapped() {
            return;
        }
        for file in &self.files {
            // SAFETY: the range is this mapping's own, and the pages of a file
            // that is only read come back unchanged.
            unsafe {
                let start = self.ptr.add(file.start).cast_mut().cast();
                sys::madvise(start, file.len(), sys::MADV_DONTNEED);
            }
        }
    }

    /// The system does this by itself here.
    #[cfg(not(unix))]
    pub fn forget(&self) {}

    /// Has the system drop what it holds of the files in memory, so that they
    /// are read from the drive again. This is for pages that were damaged in
    /// memory. Those that another program uses as well stay, and so may some
    /// that another thread reads at this time.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub fn read_again(&self) -> std::io::Result<()> {
        use std::os::fd::AsRawFd;
        if !self.is_mapped() {
            return Err(std::io::ErrorKind::Unsupported.into());
        }
        // Pages that are locked, or that this program sees, are not dropped.
        let is_locked = self.is_locked.swap(false, Ordering::Relaxed);
        if is_locked {
            self.unlock(usize::MAX);
        }
        self.forget();
        for file in &self.opened {
            // SAFETY: advice about all of an open file, which changes nothing in
            // it. This call returns what went wrong.
            let error =
                unsafe { sys::posix_fadvise(file.as_raw_fd(), 0, 0, sys::POSIX_FADV_DONTNEED) };
            if error != 0 {
                return Err(std::io::Error::from_raw_os_error(error));
            }
        }
        match is_locked {
            true => self.lock(),
            false => Ok(()),
        }
    }

    /// Other systems have no way to do this that is known to work.
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    pub fn read_again(&self) -> std::io::Result<()> {
        Err(std::io::ErrorKind::Unsupported.into())
    }

    /// Maps `files` at their places. The first one is mapped over the whole
    /// range, which reserves the addresses, and the others over it.
    #[cfg(unix)]
    fn map_files(opened: Vec<File>, files: Vec<Range<usize>>) -> Result<Mapping> {
        use std::os::fd::AsRawFd;
        let len = files.last().map_or(0, |file| file.end);
        let (shared, fixed) = (sys::MAP_PRIVATE, sys::MAP_PRIVATE | sys::MAP_FIXED);
        let map = |at: *mut std::ffi::c_void, len: usize, flags, file: &File| {
            // SAFETY: private read-only mappings of open files. The kernel
            // validates every argument, and failure is reported as
            // MAP_FAILED. A fixed address is only given within a mapping of
            // this function's own.
            unsafe { sys::mmap(at, len, sys::PROT_READ, flags, file.as_raw_fd(), 0) }
        };
        let ptr = map(std::ptr::null_mut(), len, shared, &opened[0]);
        if ptr as isize == -1 {
            // Some filesystems cannot be mapped. Reading still works there.
            return Mapping::read_files(opened, files);
        }
        #[allow(unused_mut)]
        let mut mapping = Mapping {
            ptr: ptr as *const u8,
            len,
            files,
            paths: Vec::new(),
            backing: Backing::Mapped,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            opened: Vec::new(),
            #[cfg(any(target_os = "linux", target_os = "android"))]
            is_locked: AtomicBool::new(false),
        };
        for (place, file) in mapping.files.iter().zip(&opened).skip(1) {
            // SAFETY: the place lies within the mapping above.
            let at = unsafe { ptr.add(place.start) };
            if map(at, place.len(), fixed, file) as isize == -1 {
                let files = mapping.files.clone();
                drop(mapping);
                return Mapping::read_files(opened, files);
            }
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            mapping.opened = opened;
        }
        Ok(mapping)
    }

    /// Maps `files` at their places, in a range of addresses that was free a
    /// moment ago. Another thread may have taken some of it since, which is
    /// why this tries a few times.
    #[cfg(windows)]
    fn map_files(opened: Vec<File>, files: Vec<Range<usize>>) -> Result<Mapping> {
        use std::os::windows::io::AsRawHandle;
        let len = files.last().map_or(0, |file| file.end);
        for _ in 0..8 {
            let mut mapping = Mapping {
                ptr: std::ptr::null(),
                len,
                files: Vec::new(),
                paths: Vec::new(),
                backing: Backing::Mapped,
            };
            if files.len() > 1 {
                // SAFETY: reserves addresses and frees them again, which
                // touches no memory. Failure is reported as null.
                let free = unsafe {
                    let at = sys::VirtualAlloc(std::ptr::null(), len, sys::RESERVE, sys::NO_ACCESS);
                    if !at.is_null() {
                        sys::VirtualFree(at, 0, sys::RELEASE);
                    }
                    at
                };
                if free.is_null() {
                    break;
                }
                mapping.ptr = free as *const u8;
            }
            for (place, file) in files.iter().zip(&opened) {
                // SAFETY: the calls validate their arguments and return null
                // on failure. The view keeps the file data alive after the
                // handle of its mapping is closed.
                let view = unsafe {
                    let handle = sys::CreateFileMappingW(
                        file.as_raw_handle() as *mut _,
                        std::ptr::null_mut(),
                        sys::PAGE_READONLY,
                        0,
                        0,
                        std::ptr::null(),
                    );
                    if handle.is_null() {
                        break;
                    }
                    let at = match mapping.ptr.is_null() {
                        true => std::ptr::null(),
                        false => mapping.ptr.wrapping_add(place.start).cast(),
                    };
                    let view = sys::MapViewOfFileEx(handle, sys::FILE_MAP_READ, 0, 0, 0, at);
                    sys::CloseHandle(handle);
                    view
                };
                if view.is_null() {
                    break;
                }
                if mapping.ptr.is_null() {
                    mapping.ptr = view as *const u8;
                }
                mapping.files.push(place.clone());
            }
            if mapping.files.len() == files.len() {
                return Ok(mapping);
            }
        }
        Mapping::read_files(opened, files)
    }

    #[cfg(not(any(unix, windows)))]
    fn map_files(opened: Vec<File>, files: Vec<Range<usize>>) -> Result<Mapping> {
        Mapping::read_files(opened, files)
    }

    /// Reads `files` into the heap, at their places.
    fn read_files(opened: Vec<File>, files: Vec<Range<usize>>) -> Result<Mapping> {
        use std::io::Read;
        let mut bytes = Vec::with_capacity(files.last().map_or(0, |file| file.end));
        for (mut file, place) in opened.into_iter().zip(&files) {
            bytes.resize(place.start, 0);
            file.read_to_end(&mut bytes)?;
            if bytes.len() != place.end {
                return Err(crate::Error::invalid("a file changed while it was read"));
            }
        }
        let mut mapping = Mapping::from_vec(bytes);
        mapping.files = files;
        Ok(mapping)
    }
}

/// The memory that can be used without anything going to swap, in bytes.
/// `None` where the system does not say.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn available_memory() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?;
    let kilobytes: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    Some(kilobytes * 1024)
}

impl Drop for Mapping {
    fn drop(&mut self) {
        match self.backing {
            #[cfg(unix)]
            Backing::Mapped => {
                // SAFETY: `ptr` and `len` are exactly what mmap returned,
                // and the other files lie within that.
                unsafe {
                    sys::munmap(self.ptr as *mut _, self.len);
                }
            }
            #[cfg(windows)]
            Backing::Mapped => {
                for file in &self.files {
                    // SAFETY: each is the address of a view of its own.
                    unsafe {
                        sys::UnmapViewOfFile(self.ptr.add(file.start) as *const _);
                    }
                }
            }
            Backing::Heap(_) => {}
        }
    }
}

/// The few system calls a mapping needs, declared here to avoid a dependency.
#[cfg(unix)]
mod sys {
    use std::ffi::{c_int, c_void};

    pub const PROT_READ: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;
    /// Haiku has two numbers of its own here. Every other Unix agrees.
    pub const MAP_FIXED: c_int = if cfg!(target_os = "haiku") { 4 } else { 0x10 };
    pub const MADV_DONTNEED: c_int = if cfg!(target_os = "haiku") { 5 } else { 4 };
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub const MADV_WILLNEED: c_int = 3;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub const POSIX_FADV_DONTNEED: c_int = 4;

    /// `off_t`. It is 32 bits wide only on 32-bit systems whose C library
    /// predates large file support by default.
    #[cfg(all(
        target_pointer_width = "32",
        any(target_env = "gnu", target_env = "uclibc", target_os = "android")
    ))]
    pub type Offset = i32;
    #[cfg(not(all(
        target_pointer_width = "32",
        any(target_env = "gnu", target_env = "uclibc", target_os = "android")
    )))]
    pub type Offset = i64;

    unsafe extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: Offset,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
        pub fn mlock(addr: *const c_void, len: usize) -> c_int;
        pub fn munlock(addr: *const c_void, len: usize) -> c_int;
        pub fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        pub fn posix_fadvise(fd: c_int, offset: Offset, len: Offset, advice: c_int) -> c_int;
    }
}

/// The few Win32 calls a mapping needs, declared here to avoid a dependency.
#[cfg(windows)]
mod sys {
    use std::ffi::c_void;

    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x04;
    /// `MEM_RESERVE`, `MEM_RELEASE` and `PAGE_NOACCESS`.
    pub const RESERVE: u32 = 0x2000;
    pub const RELEASE: u32 = 0x8000;
    pub const NO_ACCESS: u32 = 0x01;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn CreateFileMappingW(
            file: *mut c_void,
            attributes: *mut c_void,
            protect: u32,
            size_high: u32,
            size_low: u32,
            name: *const u16,
        ) -> *mut c_void;
        pub fn MapViewOfFileEx(
            mapping: *mut c_void,
            access: u32,
            offset_high: u32,
            offset_low: u32,
            bytes: usize,
            address: *const c_void,
        ) -> *mut c_void;
        pub fn VirtualAlloc(
            address: *const c_void,
            bytes: usize,
            kind: u32,
            protect: u32,
        ) -> *mut c_void;
        pub fn VirtualFree(address: *mut c_void, bytes: usize, kind: u32) -> i32;
        pub fn UnmapViewOfFile(address: *const c_void) -> i32;
        pub fn VirtualLock(address: *const c_void, bytes: usize) -> i32;
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn GetProcessWorkingSetSize(
            process: *mut c_void,
            least: *mut usize,
            most: *mut usize,
        ) -> i32;
        pub fn SetProcessWorkingSetSize(process: *mut c_void, least: usize, most: usize) -> i32;
        pub fn CloseHandle(handle: *mut c_void) -> i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_mapping_exposes_its_bytes() {
        let map = Mapping::from_vec(vec![1, 2, 3]);
        assert_eq!(map.as_slice(), &[1, 2, 3]);
        assert_eq!(map.len(), 3);
        assert!(!map.is_mapped());
    }

    #[test]
    fn file_mapping_matches_the_file() {
        let path = std::env::temp_dir().join(format!("smallm-mmap-test-{}", std::process::id()));
        std::fs::write(&path, b"hello mapping").unwrap();
        let map = Mapping::open(&path).unwrap();
        assert_eq!(map.as_slice(), b"hello mapping");
        drop(map);
        std::fs::remove_file(&path).unwrap();
    }

    /// A small file locks within the smallest usual limit (64 KB). A
    /// mapping that exceeds the limit reports the system's error instead, and
    /// so does any where only root may lock memory.
    #[cfg(any(unix, windows))]
    #[test]
    fn a_small_mapping_can_be_locked() {
        let path = std::env::temp_dir().join(format!("smallm-mmap-lock-{}", std::process::id()));
        std::fs::write(&path, vec![7u8; 16 * 1024]).unwrap();
        let map = Mapping::open(&path).unwrap();
        let for_root = cfg!(any(
            target_os = "dragonfly",
            target_os = "illumos",
            target_os = "solaris"
        ));
        match map.lock() {
            Err(error) if for_root && error.kind() == std::io::ErrorKind::PermissionDenied => {}
            locked => locked.unwrap(),
        }
        assert_eq!(map.as_slice()[16 * 1024 - 1], 7);
        drop(map);
        std::fs::remove_file(&path).unwrap();
        assert!(Mapping::from_vec(Vec::new()).lock().is_ok());
    }

    /// What is read ahead stays as it is, and a mapping that goes away
    /// meanwhile stops it.
    #[test]
    fn a_mapping_is_read_ahead() {
        let path = std::env::temp_dir().join(format!("smallm-mmap-ahead-{}", std::process::id()));
        let bytes: Vec<u8> = (0..3_000_001u32).map(|n| (n / 7) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        for wait in [true, false] {
            let map = Arc::new(Mapping::open(&path).unwrap());
            // One that ends within a page, one in the same piece, and one that
            // goes on past the end of the file.
            map.read_ahead(vec![
                100..1_500_000,
                1_500_001..1_500_002,
                1_600_000..9_000_000,
            ]);
            if wait {
                assert!(map.as_slice() == bytes);
                while Arc::strong_count(&map) > 1 {
                    std::thread::yield_now();
                }
            }
        }
        std::fs::remove_file(&path).unwrap();
        #[cfg(any(target_os = "linux", target_os = "android"))]
        assert!(available_memory().unwrap() > 1024 * 1024);
    }

    /// Whoever waits for a slow drive sees that it is not a dead one. Nothing is
    /// read that lies between two files, where there is no memory.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn what_was_read_ahead_counts() {
        let name = format!("smallm-mmap-counts-{}", std::process::id());
        let paths = [0, 1, 2].map(|part| std::env::temp_dir().join(format!("{name}-{part}")));
        let lens = [5000, 20_000_000, 70_000];
        for (path, len) in paths.iter().zip(lens) {
            std::fs::write(path, vec![5; len]).unwrap();
        }
        let map = Arc::new(Mapping::open_all(&paths).unwrap());
        assert!(map.is_mapped());
        let pulse = Pulse::new();
        {
            let _carries = Pulse::carry(Some(Arc::clone(&pulse)));
            map.read_ahead(std::iter::once(0..map.len()).collect());
        }
        while Arc::strong_count(&map) > 1 {
            std::thread::yield_now();
        }
        let pieces = map.len().div_ceil(128 * 1024) as u64;
        assert_eq!(pulse.beats(), pieces);
        for path in &paths {
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn several_files_lie_one_after_another() {
        let dir = std::env::temp_dir().join(format!("smallm-mmap-parts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Lengths that end within a page, at its end, and beyond the
        // alignment.
        let contents = [
            vec![1u8; 5000],
            vec![2u8; 65536],
            vec![3u8; 70000],
            vec![4u8; 1],
        ];
        let paths: Vec<_> = (0..contents.len())
            .map(|index| dir.join(index.to_string()))
            .collect();
        for (path, bytes) in paths.iter().zip(&contents) {
            std::fs::write(path, bytes).unwrap();
        }
        let map = Mapping::open_all(&paths).unwrap();
        assert_eq!(map.is_mapped(), cfg!(any(unix, windows)));
        for _ in 0..2 {
            for (file, bytes) in map.files().iter().zip(&contents) {
                assert_eq!(file.start % FILE_ALIGNMENT, 0);
                assert_eq!(&map.as_slice()[file.clone()], &bytes[..]);
            }
        }
        assert_eq!(map.len(), map.files()[3].end);
        // A file that is not there is named.
        let missing = [paths[0].clone(), dir.join("missing")];
        let error = Mapping::open_all(&missing).err().unwrap().to_string();
        assert!(error.contains("missing"), "{error}");
        // An empty file cannot be mapped. Then all of them are read.
        let empty = dir.join("empty");
        std::fs::write(&empty, b"").unwrap();
        let copy = Mapping::open_all(&[&paths[0], &empty, &paths[2]]).unwrap();
        assert!(!copy.is_mapped());
        assert_eq!(&copy.as_slice()[copy.files()[2].clone()], &contents[2][..]);
        drop(copy);
        drop(map);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn empty_file_is_an_empty_slice() {
        let path = std::env::temp_dir().join(format!("smallm-mmap-empty-{}", std::process::id()));
        std::fs::write(&path, b"").unwrap();
        let map = Mapping::open(&path).unwrap();
        assert!(map.is_empty());
        drop(map);
        std::fs::remove_file(&path).unwrap();
    }
}
