//! Keeps two programs from working on the same job.
//!
//! The system lets go of a lock when the program that has it ends, however it
//! ends. So nothing is left over after a break.

use std::fs::File;

/// Takes the lock on `file` for as long as it is open. False if another
/// program has it. True where the system has no such locks.
#[cfg(all(unix, not(target_os = "solaris")))]
pub fn take(file: &File) -> bool {
    use std::ffi::c_int;
    use std::io::{Error, ErrorKind};
    use std::os::fd::AsRawFd;

    const LOCK_EX: c_int = 2;
    const LOCK_NB: c_int = 4;

    unsafe extern "C" {
        fn flock(file: c_int, operation: c_int) -> c_int;
    }

    // SAFETY: the file is open.
    let status = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
    // Some file systems have no locks, which is no reason to refuse.
    status == 0 || Error::last_os_error().kind() != ErrorKind::WouldBlock
}

#[cfg(windows)]
pub fn take(file: &File) -> bool {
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
pub fn take(_file: &File) -> bool {
    true
}
