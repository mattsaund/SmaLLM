//! The terminal: Ctrl+C handling, and what the terminal can show. Also what is
//! done when the program is asked to end.
//!
//! While the model is writing an answer, the first Ctrl+C stops the answer
//! and returns to the prompt. At any other time, and on a second press,
//! Ctrl+C ends the program as usual.
//!
//! Status lines and progress bars go to stderr, so that what a command
//! prints on stdout can be piped without them. They use ANSI escape codes
//! only when stderr is a terminal that understands them.

use std::io::IsTerminal;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// True while an answer is being generated.
static GENERATING: AtomicBool = AtomicBool::new(false);

/// True once Ctrl+C was pressed during the current generation.
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Starts handling Ctrl+C as described above. Does nothing on systems
/// without a handler below.
pub fn install_interrupt_handler() {
    sys::install();
}

/// Has `last` run when the program is asked to end: by SIGTERM, which `kill`,
/// service managers and a shutdown send, by Ctrl+C, or by a terminal that is
/// closed. It is given the status to end with, 128 and the number of the
/// signal, as shells have it, and ends the program itself ([`leave`]). It runs
/// in a thread of its own, whatever the others do.
///
/// A second request while it runs ends the program at once. A signal that the
/// program was started to ignore, as `nohup` does it, is ignored still.
pub fn before_the_end(last: impl FnOnce(u8) + Send + 'static) {
    sys::before_the_end(Box::new(last));
}

/// Ends the program now, while its other threads still work.
pub fn leave(status: u8) -> ! {
    sys::leave(status)
}

/// Marks the start of a generation.
pub fn begin_generation() {
    INTERRUPTED.store(false, Ordering::Relaxed);
    GENERATING.store(true, Ordering::Relaxed);
}

/// Marks the end of a generation. Returns whether it was interrupted.
pub fn end_generation() -> bool {
    GENERATING.store(false, Ordering::Relaxed);
    INTERRUPTED.swap(false, Ordering::Relaxed)
}

/// True when Ctrl+C was pressed during the current generation.
pub fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::Relaxed)
}

/// Decides what a Ctrl+C means right now. Returns true when it was taken as
/// a request to stop the answer, false when the program should end.
fn take_interrupt() -> bool {
    GENERATING.load(Ordering::Relaxed) && !INTERRUPTED.swap(true, Ordering::Relaxed)
}

/// True when stderr is a terminal a person is looking at.
pub fn stderr_is_terminal() -> bool {
    std::io::stderr().is_terminal()
}

/// True when standard output is a terminal, not a file or a pipe.
pub fn stdout_is_terminal() -> bool {
    std::io::stdout().is_terminal()
}

/// Faint text for standard output, when it is a terminal that shows
/// styles. A model's reasoning is printed this way.
pub fn faint(text: &str) -> String {
    if stdout_is_terminal() && ansi() {
        format!("\x1b[2m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

/// True when stderr is a terminal that understands ANSI escape codes: colors,
/// and clearing a line to redraw a progress bar.
///
/// `NO_COLOR` turns them off, as does `TERM=dumb`. On Windows the console
/// is asked to interpret them first, which Windows 10 and later can do.
pub fn ansi() -> bool {
    static ANSI: OnceLock<bool> = OnceLock::new();
    *ANSI.get_or_init(|| {
        stderr_is_terminal()
            && std::env::var_os("NO_COLOR").is_none()
            && std::env::var("TERM").map_or(true, |term| term != "dumb")
            && sys::enable_ansi()
    })
}

/// True when the terminal can be expected to draw Unicode block characters.
/// Windows consoles can. Elsewhere the locale says whether text is UTF-8.
pub fn unicode() -> bool {
    if cfg!(windows) {
        return true;
    }
    ["LC_ALL", "LC_CTYPE", "LANG"]
        .iter()
        .find_map(|name| std::env::var(name).ok().filter(|value| !value.is_empty()))
        .is_some_and(|locale| {
            let locale = locale.to_lowercase();
            locale.contains("utf-8") || locale.contains("utf8")
        })
}

/// Width of the terminal in columns. 80 when it cannot be told.
pub fn width() -> usize {
    sys::columns()
        .or_else(|| std::env::var("COLUMNS").ok()?.parse().ok())
        .filter(|&columns| columns >= 20)
        .unwrap_or(80)
}

/// Wraps `text` in an ANSI style when the terminal shows styles: `"1;32"`
/// is bold green, `"2"` is faint.
pub fn paint(style: &str, text: &str) -> String {
    if ansi() {
        format!("\x1b[{style}m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

/// Makes the program end when what reads its output does, as in
/// `smallm list | head -1`. Not for a server, which outlives its clients.
pub fn end_with_the_pipe() {
    sys::end_with_the_pipe();
}

/// What is done before the program ends, with the status to end with.
type Last = Box<dyn FnOnce(u8) + Send>;

#[cfg(unix)]
mod sys {
    use std::ffi::{c_int, c_void};
    use std::io::Read;
    use std::os::fd::IntoRawFd;
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicI32, Ordering};

    use super::Last;

    const SIGHUP: c_int = 1;
    const SIGINT: c_int = 2;
    const SIGTERM: c_int = 15;
    /// Haiku numbers its signals its own way.
    const SIGPIPE: c_int = if cfg!(target_os = "haiku") { 7 } else { 13 };

    /// What a signal does without a handler, and one that does nothing. They
    /// stand in the place of a handler's address.
    const DEFAULT: usize = 0;
    const IGNORED: usize = 1;

    unsafe extern "C" {
        fn signal(signal: c_int, handler: usize) -> usize;
        fn write(file: c_int, bytes: *const c_void, count: usize) -> isize;
        fn _exit(code: c_int) -> !;
    }

    /// Has `handler` take a signal. Returns what took it before.
    ///
    /// # Safety
    ///
    /// The handler must be async-signal-safe.
    unsafe fn handle(number: c_int, handler: extern "C" fn(c_int)) -> usize {
        // SAFETY: as the caller promises.
        unsafe { signal(number, handler as usize) }
    }

    /// Ends the program in silence, as a tool whose output nobody reads any
    /// more does.
    extern "C" fn on_closed_pipe(_signal: c_int) {
        // SAFETY: as above. 141 is the conventional status.
        unsafe { _exit(141) }
    }

    pub fn end_with_the_pipe() {
        // SAFETY: the handler is async-signal-safe.
        unsafe {
            handle(SIGPIPE, on_closed_pipe);
        }
    }

    /// Runs inside the signal, so it only touches atomics and `_exit`.
    extern "C" fn on_interrupt(_signal: c_int) {
        if !super::take_interrupt() {
            // SAFETY: `_exit` is safe to call from a signal handler. 130 is
            // the conventional status of a program ended by Ctrl+C.
            unsafe { _exit(130) }
        }
    }

    pub fn install() {
        // SAFETY: the handler is async-signal-safe.
        unsafe {
            handle(SIGINT, on_interrupt);
        }
    }

    /// The signals that ask the program to end.
    const ENDS: [c_int; 3] = [SIGHUP, SIGINT, SIGTERM];

    /// Where a signal's number is written, for the thread that waits for it.
    static ASKED: AtomicI32 = AtomicI32::new(-1);

    extern "C" fn on_end(number: c_int) {
        let byte = number as u8;
        // SAFETY: `write` is async-signal-safe. The other end stays open.
        unsafe {
            write(ASKED.load(Ordering::Relaxed), (&raw const byte).cast(), 1);
        }
    }

    pub fn before_the_end(last: Last) {
        let Ok((mut woken, waker)) = UnixStream::pair() else {
            return;
        };
        ASKED.store(waker.into_raw_fd(), Ordering::Relaxed);
        let wait = move || {
            let mut number = [0];
            if woken.read_exact(&mut number).is_ok() {
                for end in ENDS {
                    // SAFETY: this sets no handler.
                    unsafe { signal(end, DEFAULT) };
                }
                last(128 + number[0]);
            }
        };
        let thread = std::thread::Builder::new().name("smallm-end".to_string());
        if thread.spawn(wait).is_err() {
            return;
        }
        for end in ENDS {
            // SAFETY: the handler is async-signal-safe.
            unsafe {
                if handle(end, on_end) == IGNORED {
                    signal(end, IGNORED);
                }
            }
        }
    }

    pub fn leave(status: u8) -> ! {
        // SAFETY: this ends the process, and nothing else.
        unsafe { _exit(c_int::from(status)) }
    }

    /// Unix terminals take ANSI codes as they are.
    pub fn enable_ansi() -> bool {
        true
    }

    /// The size of a terminal, as the kernel reports it.
    #[repr(C)]
    #[derive(Default)]
    struct WindowSize {
        rows: u16,
        columns: u16,
        width_pixels: u16,
        height_pixels: u16,
    }

    /// The request that reads a `WindowSize`. The BSDs and macOS number it
    /// one way, and so does Linux on the processors whose other Unix it
    /// followed. Linux on every other processor, Solaris with illumos, and
    /// Haiku each have a number of their own.
    const GET_WINDOW_SIZE: std::ffi::c_ulong = if cfg!(target_os = "haiku") {
        0x800c
    } else if cfg!(any(target_os = "solaris", target_os = "illumos")) {
        0x5468
    } else if cfg!(all(
        any(target_os = "linux", target_os = "android"),
        not(any(target_arch = "powerpc64", target_arch = "powerpc"))
    )) {
        0x5413
    } else {
        0x4008_7468
    };

    unsafe extern "C" {
        fn ioctl(fd: c_int, request: std::ffi::c_ulong, ...) -> c_int;
    }

    /// Columns of the terminal on stderr.
    pub fn columns() -> Option<usize> {
        let mut size = WindowSize::default();
        // SAFETY: the request writes one `WindowSize`, which `size` is.
        let status = unsafe { ioctl(2, GET_WINDOW_SIZE, &raw mut size) };
        (status == 0 && size.columns > 0).then_some(size.columns as usize)
    }
}

#[cfg(windows)]
mod sys {
    use std::sync::Mutex;

    use super::Last;

    const CTRL_C_EVENT: u32 = 0;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(
            handler: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
    }

    /// Returning 1 tells Windows the event was handled. Returning 0 passes
    /// it on to the default handler, which ends the program.
    unsafe extern "system" fn on_control(kind: u32) -> i32 {
        i32::from(kind == CTRL_C_EVENT && super::take_interrupt())
    }

    /// What to do before the end, once.
    static LAST: Mutex<Option<Last>> = Mutex::new(None);

    /// Runs in a thread of its own when Ctrl+C is pressed, the console is
    /// closed or the machine shuts down. Windows ends the program once it
    /// returns. The status is that of a Unix program ended by Ctrl+C.
    unsafe extern "system" fn on_end(_kind: u32) -> i32 {
        let last = LAST.lock().map_or(None, |mut last| last.take());
        if let Some(last) = last {
            last(130);
        }
        0
    }

    pub fn before_the_end(last: Last) {
        if let Ok(mut held) = LAST.lock() {
            *held = Some(last);
        }
        // SAFETY: the handler runs in a thread of its own, and may do anything.
        unsafe {
            SetConsoleCtrlHandler(Some(on_end), 1);
        }
    }

    pub fn leave(status: u8) -> ! {
        std::process::exit(i32::from(status))
    }

    /// Writes fail here instead, which ends the program as well.
    pub fn end_with_the_pipe() {}

    pub fn install() {
        // SAFETY: the handler only touches atomics.
        unsafe {
            SetConsoleCtrlHandler(Some(on_control), 1);
        }
    }

    type Handle = *mut std::ffi::c_void;

    /// `GetStdHandle` names stderr with this number.
    const STD_ERROR_HANDLE: u32 = -12i32 as u32;
    /// The console mode bit that makes ANSI codes work.
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;

    #[repr(C)]
    #[derive(Default)]
    struct Coord {
        x: i16,
        y: i16,
    }

    #[repr(C)]
    #[derive(Default)]
    struct SmallRect {
        left: i16,
        top: i16,
        right: i16,
        bottom: i16,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ScreenBufferInfo {
        size: Coord,
        cursor: Coord,
        attributes: u16,
        window: SmallRect,
        maximum_window_size: Coord,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetStdHandle(which: u32) -> Handle;
        fn GetConsoleMode(console: Handle, mode: *mut u32) -> i32;
        fn SetConsoleMode(console: Handle, mode: u32) -> i32;
        fn GetConsoleScreenBufferInfo(console: Handle, info: *mut ScreenBufferInfo) -> i32;
    }

    /// Asks the console on stderr to interpret ANSI codes. False on a
    /// console too old to do it.
    pub fn enable_ansi() -> bool {
        // SAFETY: the calls only read and write the local `mode`.
        unsafe {
            let console = GetStdHandle(STD_ERROR_HANDLE);
            let mut mode = 0u32;
            if GetConsoleMode(console, &raw mut mode) == 0 {
                return false;
            }
            mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING != 0
                || SetConsoleMode(console, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
        }
    }

    /// Columns of the console window on stderr.
    pub fn columns() -> Option<usize> {
        let mut info = ScreenBufferInfo::default();
        // SAFETY: the call writes one `ScreenBufferInfo`, which `info` is.
        let status =
            unsafe { GetConsoleScreenBufferInfo(GetStdHandle(STD_ERROR_HANDLE), &raw mut info) };
        let columns = info.window.right as i32 - info.window.left as i32 + 1;
        (status != 0 && columns > 0).then_some(columns as usize)
    }
}

#[cfg(not(any(unix, windows)))]
mod sys {
    use super::Last;

    pub fn before_the_end(_last: Last) {}

    pub fn leave(status: u8) -> ! {
        std::process::exit(i32::from(status))
    }

    pub fn end_with_the_pipe() {}

    pub fn install() {}

    pub fn enable_ansi() -> bool {
        false
    }

    pub fn columns() -> Option<usize> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_first_press_during_a_generation_is_taken() {
        // Outside a generation, Ctrl+C is not ours to take.
        assert!(!take_interrupt());
        begin_generation();
        assert!(!interrupted());
        assert!(take_interrupt());
        assert!(interrupted());
        // A second press is left to end the program.
        assert!(!take_interrupt());
        assert!(end_generation());
        // The flag does not leak into the next generation.
        begin_generation();
        assert!(!interrupted());
        assert!(!end_generation());
    }
}
