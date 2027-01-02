//! Keeps two programs from working on the same job.
//!
//! The system lets go of a lock when the program that has it ends, however it
//! ends. So nothing is left over after a break.

use std::fs::File;
use std::ops::{Deref, DerefMut};
use std::thread;
use std::time::{Duration, Instant};

/// A file that no other program works on for as long as this lives.
pub struct Locked(File);

impl Locked {
    /// Takes the lock on `file`. None if another program still has it after `patience`.
    /// Where the system has no such locks nobody has one.
    ///
    /// A program that was killed has its files until the system has taken all of it
    /// apart. With a large model that is a moment after whoever killed it goes on, so
    /// the same command, given at once, would find the job in use.
    pub fn new(file: File, patience: Duration) -> Option<Locked> {
        let begun = Instant::now();
        while !take(&file) {
            if begun.elapsed() >= patience {
                return None;
            }
            thread::sleep(Duration::from_millis(10));
        }
        Some(Locked(file))
    }
}

impl Deref for Locked {
    type Target = File;

    fn deref(&self) -> &File {
        &self.0
    }
}

impl DerefMut for Locked {
    fn deref_mut(&mut self) -> &mut File {
        &mut self.0
    }
}

/// Closing the file ends the lock too, but not at once while another thread starts a
/// program. That one has all the files that are open here until it runs.
#[cfg(all(unix, not(target_os = "solaris")))]
impl Drop for Locked {
    fn drop(&mut self) {
        flock(&self.0, LOCK_UN);
    }
}

#[cfg(all(unix, not(target_os = "solaris")))]
use locks::{LOCK_EX, LOCK_NB, LOCK_UN, flock};

/// The locks of Unix, on whole files.
#[cfg(all(unix, not(target_os = "solaris")))]
mod locks {
    use std::ffi::c_int;
    use std::fs::File;
    use std::os::fd::AsRawFd;

    pub const LOCK_EX: c_int = 2;
    pub const LOCK_NB: c_int = 4;
    pub const LOCK_UN: c_int = 8;

    /// Takes a lock or lets go of it. Gives the status, which is 0 when that went well.
    pub fn flock(file: &File, operation: c_int) -> c_int {
        unsafe extern "C" {
            fn flock(file: c_int, operation: c_int) -> c_int;
        }
        // SAFETY: the file is open.
        unsafe { flock(file.as_raw_fd(), operation) }
    }
}

/// Takes the lock on `file` for as long as it is open. False if another
/// program has it.
#[cfg(all(unix, not(target_os = "solaris")))]
fn take(file: &File) -> bool {
    use std::io::{Error, ErrorKind};

    let status = flock(file, LOCK_EX | LOCK_NB);
    // Some file systems have no locks, which is no reason to refuse.
    status == 0 || Error::last_os_error().kind() != ErrorKind::WouldBlock
}

#[cfg(windows)]
fn take(file: &File) -> bool {
    use std::ffi::c_void;
    use std::io::Error;
    use std::os::windows::io::AsRawHandle;

    /// Where the lock begins, and no event to wait for.
    #[repr(C)]
    struct Overlapped {
        internal: [usize; 2],
        offset: [u32; 2],
        event: *mut c_void,
    }

    const LOCKFILE_FAIL_IMMEDIATELY: u32 = 1;
    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 2;
    const ERROR_LOCK_VIOLATION: i32 = 33;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LockFileEx(
            file: *mut c_void,
            flags: u32,
            reserved: u32,
            low: u32,
            high: u32,
            overlapped: *mut Overlapped,
        ) -> i32;
    }

    // A lock on Windows keeps others from reading what it covers. This one is
    // on a byte that no file is long enough to have.
    let mut place = Overlapped {
        internal: [0; 2],
        offset: [0, 0x4000_0000],
        event: std::ptr::null_mut(),
    };
    let flags = LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY;
    // SAFETY: the file is open, and `place` lives until the call returns, which
    // it does at once.
    let status = unsafe { LockFileEx(file.as_raw_handle(), flags, 0, 1, 0, &raw mut place) };
    status != 0 || Error::last_os_error().raw_os_error() != Some(ERROR_LOCK_VIOLATION)
}

#[cfg(not(any(all(unix, not(target_os = "solaris")), windows)))]
fn take(_file: &File) -> bool {
    true
}

#[cfg(all(test, unix, not(target_os = "solaris")))]
mod tests {
    use super::*;

    #[test]
    fn a_lock_ends_with_its_owner() {
        let path = std::env::temp_dir().join(format!("smallm-lock-{}", std::process::id()));
        let open = || File::create(&path).unwrap();
        let at_once = |file| Locked::new(file, Duration::ZERO);
        let first = at_once(open()).unwrap();
        // What a program that is being started has of it.
        let copy = first.try_clone().unwrap();
        assert!(at_once(open()).is_none());
        drop(first);
        assert!(at_once(open()).is_some());
        drop(copy);
        // One that ends while another waits for it.
        let first = at_once(open()).unwrap();
        let ending = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            drop(first);
        });
        assert!(Locked::new(open(), Duration::from_secs(60)).is_some());
        ending.join().unwrap();
        std::fs::remove_file(&path).unwrap();
    }
}
