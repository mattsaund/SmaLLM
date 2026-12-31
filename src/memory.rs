//! How much memory is free for another model.
//!
//! Weights are read in place, so nothing fails when there is too little memory for all models
//! that are loaded. The system drops the pages of one model to read those of another from the
//! drive, again and again, and all of them crawl. A server asks here before it loads one, and
//! unloads what nobody uses.

/// The memory that can be used without anything going to swap, in bytes. What the system keeps
/// of files counts as free on Linux and Android, whether a program uses it or not. `None`
/// where the system does not say.
pub fn available() -> Option<u64> {
    system::available()
}

/// Bytes that another model may have in memory, while `mapped` bytes of the files of others
/// stay there. `None` where the system does not say.
pub fn free_beside(mapped: u64) -> Option<u64> {
    let counted = if system::COUNTS_FILES { mapped } else { 0 };
    Some(available()?.saturating_sub(counted))
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod system {
    use std::fs::read_to_string;
    use std::path::{Path, PathBuf};

    /// Pages of files that a program uses count as available. The system can drop them.
    pub const COUNTS_FILES: bool = true;

    pub fn available() -> Option<u64> {
        let info = read_to_string("/proc/meminfo").ok()?;
        let line = info
            .lines()
            .find_map(|line| line.strip_prefix("MemAvailable:"))?;
        let kilobytes: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
        let all = kilobytes * 1024;
        Some(of_group().map_or(all, |group| group.min(all)))
    }

    /// What is left for the control group of this process, if it has a limit, as containers and
    /// services do.
    fn of_group() -> Option<u64> {
        let groups = read_to_string("/proc/self/cgroup").ok()?;
        // The groups of the first version are numbered from 1. They are rare by now.
        let own = groups.lines().find_map(|line| line.strip_prefix("0::/"))?;
        let root = Path::new("/sys/fs/cgroup");
        let folder: PathBuf = root.join(own);
        // Whatever it is a part of may have a lower limit.
        let all = folder
            .ancestors()
            .take_while(|folder| folder.starts_with(root));
        all.filter_map(left_in).min()
    }

    /// What is left in the group of this folder, if it has a limit.
    fn left_in(folder: &Path) -> Option<u64> {
        let read = |name: &str| read_to_string(folder.join(name)).ok();
        let number = |name: &str| read(name)?.trim().parse::<u64>().ok();
        // Above the second limit the system takes pages away, as it does above the first.
        let limits = ["memory.max", "memory.high"];
        let limit = limits.into_iter().filter_map(number).min()?;
        let used = number("memory.current")?;
        let about = read("memory.stat")?;
        let files = ["inactive_file ", "active_file "].map(|name| {
            let line = about.lines().find_map(|line| line.strip_prefix(name));
            line.and_then(|line| line.parse::<u64>().ok()).unwrap_or(0)
        });
        let held = used.saturating_sub(files.iter().sum());
        Some(limit.saturating_sub(held))
    }
}

#[cfg(windows)]
mod system {
    /// What programs have of files in memory does not count as available.
    pub const COUNTS_FILES: bool = false;

    /// `MEMORYSTATUSEX`.
    #[repr(C)]
    struct Status {
        length: u32,
        load: u32,
        /// Bytes of memory, and how many are available.
        total: u64,
        available: u64,
        /// The same with the page file, and for this process.
        others: [u64; 5],
    }

    unsafe extern "system" {
        #[link_name = "GlobalMemoryStatusEx"]
        fn global_memory_status(status: *mut Status) -> i32;
    }

    pub fn available() -> Option<u64> {
        let mut status = Status {
            length: std::mem::size_of::<Status>() as u32,
            load: 0,
            total: 0,
            available: 0,
            others: [0; 5],
        };
        // SAFETY: `status` is writable and says how long it is.
        let done = unsafe { global_memory_status(&raw mut status) };
        (done != 0 && status.total > 0).then_some(status.available)
    }
}

#[cfg(target_os = "macos")]
mod system {
    use std::ffi::c_int;

    /// Pages that programs used a moment ago are active, and those do not count.
    pub const COUNTS_FILES: bool = false;

    /// `HOST_VM_INFO64`: the pages of the computer, by what they are used for.
    const PAGES: c_int = 4;

    /// Places in what that returns, in units of 32 bits. The ones that count as free may have
    /// been read ahead. Nine numbers of 64 bits come after the first four.
    const FREE: usize = 0;
    const INACTIVE: usize = 2;
    const PURGEABLE: usize = 22;

    unsafe extern "C" {
        fn mach_host_self() -> u32;
        fn host_statistics64(host: u32, what: c_int, numbers: *mut u32, count: *mut u32) -> c_int;
        fn getpagesize() -> c_int;
    }

    pub fn available() -> Option<u64> {
        let mut numbers = [0u32; 64];
        let mut count = numbers.len() as u32;
        // SAFETY: `numbers` has room for `count` numbers. The system writes no more than those.
        let (status, page) = unsafe {
            let host = mach_host_self();
            let numbers = numbers.as_mut_ptr();
            let status = host_statistics64(host, PAGES, numbers, &raw mut count);
            (status, getpagesize())
        };
        if status != 0 || (count as usize) <= PURGEABLE {
            return None;
        }
        let pages = [FREE, INACTIVE, PURGEABLE].map(|at| u64::from(numbers[at]));
        Some(pages.iter().sum::<u64>() * u64::try_from(page).ok()?)
    }
}

#[cfg(target_os = "freebsd")]
mod system {
    use std::ffi::{CStr, c_char, c_int, c_void};

    /// Pages that programs used a moment ago are active, and those do not count.
    pub const COUNTS_FILES: bool = false;

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
        fn getpagesize() -> c_int;
    }

    pub fn available() -> Option<u64> {
        let read = |name: &CStr| {
            let mut value = 0u32;
            let mut size = std::mem::size_of::<u32>();
            // SAFETY: `value` and `size` describe a writable number, and the name ends in a
            // zero byte.
            let status = unsafe {
                sysctlbyname(
                    name.as_ptr(),
                    (&raw mut value).cast(),
                    &raw mut size,
                    std::ptr::null_mut(),
                    0,
                )
            };
            (status == 0 && size == std::mem::size_of::<u32>()).then_some(u64::from(value))
        };
        let free = read(c"vm.stats.vm.v_free_count")?;
        let inactive = read(c"vm.stats.vm.v_inactive_count")?;
        // SAFETY: it takes nothing and always works.
        let page = unsafe { getpagesize() };
        Some((free + inactive) * u64::try_from(page).ok()?)
    }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "freebsd",
    windows
)))]
mod system {
    pub const COUNTS_FILES: bool = false;

    pub fn available() -> Option<u64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_system_says_what_is_free() {
        let known = cfg!(any(
            target_os = "linux",
            target_os = "android",
            target_os = "macos",
            target_os = "freebsd",
            windows
        ));
        let free = available();
        assert_eq!(free.is_some(), known);
        let Some(free) = free else {
            return;
        };
        // No computer that runs this has a mebibyte or an exbibyte.
        assert!((1 << 20..1 << 60).contains(&free), "{free}");
        // What others have of their files is not free for another one. Where such pages are not
        // counted anyway, it makes no difference.
        let beside = free_beside(u64::MAX).unwrap();
        assert_eq!(beside == 0, system::COUNTS_FILES);
    }
}
