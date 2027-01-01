//! Messages to whoever watches the program, as systemd has them.
//!
//! It gives a program the name of a socket in `NOTIFY_SOCKET`. A message is one
//! datagram, with a `NAME=value` on each line. Any other program may own such a
//! socket as well, so this does not need systemd.
//!
//! A message that nobody takes is dropped, and the next one is tried again. So
//! whoever watches may be started anew meanwhile, and one that hangs does not
//! hold up the program.

use std::time::Duration;

/// How often the watcher wants to hear that all is well at least, if it said so
/// to this program.
pub fn interval() -> Option<Duration> {
    let number = |name: &str| -> Option<u64> { std::env::var(name).ok()?.parse().ok() };
    let is_meant = number("WATCHDOG_PID").is_none_or(|id| id == u64::from(std::process::id()));
    let time = number("WATCHDOG_USEC").filter(|&time| time > 0 && is_meant)?;
    Some(Duration::from_micros(time))
}

pub use sys::Notifier;

#[cfg(unix)]
mod sys {
    use std::ffi::{OsStr, OsString};
    use std::io;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::net::{SocketAddr, UnixDatagram};

    /// The way to whoever watches.
    pub struct Notifier {
        socket: UnixDatagram,
        to: SocketAddr,
    }

    impl Notifier {
        /// The one that the environment names, if there is one.
        pub fn from_environment() -> Option<Notifier> {
            let name: OsString = std::env::var_os("NOTIFY_SOCKET")?;
            match Notifier::to(&name) {
                Ok(notifier) => Some(notifier),
                Err(error) => {
                    let name = name.to_string_lossy();
                    eprintln!("smallm: warning: NOTIFY_SOCKET is not used: {name}: {error}");
                    None
                }
            }
        }

        /// The one with the socket `name`: a path, or a name without a file,
        /// which begins with `@`.
        pub fn to(name: &OsStr) -> io::Result<Notifier> {
            let to = match name.as_bytes() {
                [b'/', ..] => SocketAddr::from_pathname(name)?,
                [b'@', name @ ..] => without_a_file(name)?,
                _ => return Err(unknown("it has to begin with / or @")),
            };
            let socket = UnixDatagram::unbound()?;
            socket.set_nonblocking(true)?;
            Ok(Notifier { socket, to })
        }

        pub fn send(&self, message: &str) {
            // One that is lost is followed by the next.
            let _ = self.socket.send_to_addr(message.as_bytes(), &self.to);
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn without_a_file(name: &[u8]) -> io::Result<SocketAddr> {
        #[cfg(target_os = "android")]
        use std::os::android::net::SocketAddrExt;
        #[cfg(target_os = "linux")]
        use std::os::linux::net::SocketAddrExt;
        SocketAddr::from_abstract_name(name)
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    fn without_a_file(_name: &[u8]) -> io::Result<SocketAddr> {
        Err(unknown("this system has no sockets without a file"))
    }

    fn unknown(what: &str) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidInput, what)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::time::Duration;

        #[test]
        fn a_message_arrives_and_none_waits() {
            let folder = std::env::temp_dir();
            let path = folder.join(format!("smallm-notify-{}", std::process::id()));
            let _ = std::fs::remove_file(&path);
            let notifier = Notifier::to(path.as_os_str()).unwrap();
            // Nobody is there yet.
            notifier.send("X_COUNT=1");
            let watcher = UnixDatagram::bind(&path).unwrap();
            notifier.send("WATCHDOG=1\nX_COUNT=2");
            let mut message = [0; 64];
            let len = watcher.recv(&mut message).unwrap();
            assert_eq!(&message[..len], b"WATCHDOG=1\nX_COUNT=2");
            // It has stopped to read, and the program goes on.
            let sent = 10_000;
            for _ in 0..sent {
                notifier.send("X_COUNT=3");
            }
            // It is started anew. After so many messages, Haiku brings the new one only
            // empty ones.
            drop(watcher);
            if cfg!(target_os = "haiku") {
                let _ = std::fs::remove_file(&path);
                return;
            }
            std::fs::remove_file(&path).unwrap();
            notifier.send("X_COUNT=4");
            let watcher = UnixDatagram::bind(&path).unwrap();
            watcher
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            // illumos may bring it messages that waited for the old one, up to as many as
            // were sent. The new ones follow.
            let mut others = 0;
            loop {
                notifier.send("X_COUNT=5");
                let len = watcher.recv(&mut message).unwrap();
                if &message[..len] == b"X_COUNT=5" {
                    break;
                }
                others += 1;
                let text = message[..len].escape_ascii();
                let may_wait = cfg!(not(target_os = "linux"));
                assert!(may_wait && others <= sent, "{others}: {text}");
            }
            let _ = std::fs::remove_file(&path);
        }

        #[cfg(target_os = "linux")]
        #[test]
        fn a_socket_needs_no_file() {
            let name = format!("smallm-notify-{}", std::process::id());
            let watcher = UnixDatagram::bind_addr(&without_a_file(name.as_bytes()).unwrap());
            let watcher = watcher.unwrap();
            let notifier = Notifier::to(OsStr::new(&format!("@{name}"))).unwrap();
            notifier.send("READY=1");
            let mut message = [0; 64];
            let len = watcher.recv(&mut message).unwrap();
            assert_eq!(&message[..len], b"READY=1");
        }

        #[test]
        fn a_name_of_another_kind_is_refused() {
            assert!(Notifier::to(OsStr::new("vsock:2:1234")).is_err());
            assert!(Notifier::to(OsStr::new("")).is_err());
        }
    }
}

/// Other systems have no such sockets.
#[cfg(not(unix))]
mod sys {
    pub struct Notifier;

    impl Notifier {
        pub fn from_environment() -> Option<Notifier> {
            None
        }

        pub fn send(&self, _message: &str) {}
    }
}
