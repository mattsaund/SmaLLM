//! Failures that say whether to try again.
//!
//! Whatever starts `smallm serve` or `smallm batch` again after they ended
//! needs to know if that can help. A wrong option stays wrong, and a drive that
//! was full may have room the next time. The status of the program tells: 1 or
//! [`AGAIN`].

use std::io;

use smallm::pulse;

/// The status of a program that failed and may do better the next time:
/// `EX_TEMPFAIL` of `sysexits.h`.
pub const AGAIN: u8 = 75;

/// Why a command did not do what it was to do.
#[derive(Debug)]
pub struct Failure {
    pub message: String,
    /// Whether it may work the next time without any change.
    pub again: bool,
}

impl Failure {
    /// One that stays until someone changes something.
    pub fn never(message: String) -> Failure {
        Failure {
            message,
            again: false,
        }
    }

    pub fn later(message: String) -> Failure {
        Failure {
            message,
            again: true,
        }
    }

    /// What the system said about `what`.
    pub fn of_system(what: &str, error: &io::Error) -> Failure {
        use io::ErrorKind::{
            InvalidInput, IsADirectory, NotADirectory, NotFound, PermissionDenied,
        };
        let stays = [
            InvalidInput,
            IsADirectory,
            NotADirectory,
            NotFound,
            PermissionDenied,
        ];
        Failure {
            message: format!("{what}: {error}"),
            again: !stays.contains(&error.kind()),
        }
    }
}

impl From<String> for Failure {
    /// Errors that come as text name what the system said, if it did, and end
    /// with its number. A GPU has none. Its memory may be free the next time,
    /// and one that was lost may be back.
    fn from(message: String) -> Failure {
        let number = message.rsplit_once("(os error ").and_then(|(_, rest)| {
            let digits = rest.split(')').next()?;
            digits.parse().ok()
        });
        let of_system = number.is_some_and(|number| {
            let error = io::Error::from_raw_os_error(number);
            Failure::of_system("", &error).again
        });
        let of_gpu = message.contains("out of GPU memory") || pulse::is_broken();
        Failure {
            message,
            again: of_system || of_gpu,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_error_says_whether_to_try_again() {
        let missing = std::fs::read("/there/is/no/such/file").unwrap_err();
        let failure = Failure::from(format!("model.gguf: {missing}"));
        assert!(!failure.again, "{failure:?}");
        let message = "--device: there is no GPU '9'".to_string();
        assert!(!Failure::from(message).again);
        // A full drive, on systems that number their errors like Linux.
        if cfg!(target_os = "linux") {
            let full = io::Error::from_raw_os_error(28);
            assert!(Failure::from(format!("results: {full}")).again);
            assert!(Failure::of_system("results", &full).again);
        }
    }
}
