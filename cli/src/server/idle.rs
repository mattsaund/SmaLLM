//! How long a model stays loaded once nobody uses it.
//!
//! A loaded model costs what its contexts hold. With `--unload-after` a server gives that
//! back when a model was not used for a while, as llama.cpp's server does when it sleeps.
//! The next request loads the model again. That takes milliseconds, but a conversation that
//! goes on then is read from its start. In Ollama's API every request may say how long its
//! model stays (`keep_alive`). `hub.rs` does the unloading.

use std::time::{Duration, Instant};

use smallm::json::Json;

/// How long a model stays loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stay {
    ForGood,
    For(Duration),
}

impl Stay {
    /// No longer than it is in use.
    pub const NOT: Stay = Stay::For(Duration::ZERO);

    /// Reads a time as Ollama's programs write it: `10m`, `1h30m` or `0.5h`. A number alone
    /// has seconds, and one below zero is for good.
    pub fn parse(text: &str) -> Option<Stay> {
        let text = text.trim();
        let (is_below_zero, mut rest) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text),
        };
        let mut seconds = None;
        while !rest.is_empty() || seconds.is_none() {
            let is_of_number = |c: char| c.is_ascii_digit() || c == '.';
            let digits = rest.find(|c| !is_of_number(c)).unwrap_or(rest.len());
            let number: f64 = rest[..digits].parse().ok()?;
            rest = &rest[digits..];
            let letters = rest.find(is_of_number).unwrap_or(rest.len());
            let unit = match &rest[..letters] {
                "" if seconds.is_none() => 1.0,
                "ns" => 1e-9,
                "us" | "µs" => 1e-6,
                "ms" => 1e-3,
                "s" => 1.0,
                "m" => 60.0,
                "h" => 3600.0,
                _ => return None,
            };
            rest = &rest[letters..];
            seconds = Some(seconds.unwrap_or(0.0) + number * unit);
        }
        Stay::of_seconds(if is_below_zero { -seconds? } else { seconds? })
    }

    /// Reads what a request has for it: a number of seconds, or a text.
    pub fn read(value: &Json) -> Option<Stay> {
        match value {
            Json::String(text) => Stay::parse(text),
            value => Stay::of_seconds(value.as_f64()?),
        }
    }

    fn of_seconds(seconds: f64) -> Option<Stay> {
        match seconds {
            _ if seconds.is_nan() => None,
            _ if seconds < 0.0 => Some(Stay::ForGood),
            // Longer than the clock can count.
            _ => Some(Duration::try_from_secs_f64(seconds).map_or(Stay::ForGood, Stay::For)),
        }
    }

    /// When a model has to go that nobody has used since `since`, if it ever has to.
    pub fn end(self, since: Instant) -> Option<Instant> {
        match self {
            Stay::ForGood => None,
            Stay::For(time) => since.checked_add(time),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_are_read_as_ollama_writes_them() {
        let of = |seconds: f64| Some(Stay::For(Duration::from_secs_f64(seconds)));
        for (text, expected) in [
            ("0", Some(Stay::NOT)),
            ("0s", Some(Stay::NOT)),
            ("-0", Some(Stay::NOT)),
            ("90", of(90.0)),
            ("5m", of(300.0)),
            ("1h30m", of(5400.0)),
            ("0.5h", of(1800.0)),
            ("1m0.5s", of(60.5)),
            (" 300ms ", of(0.3)),
            ("-1", Some(Stay::ForGood)),
            ("-5m", Some(Stay::ForGood)),
            ("99999999999999999999h", Some(Stay::ForGood)),
            ("", None),
            ("-", None),
            ("m", None),
            ("5 m", None),
            ("1h30", None),
            ("5d", None),
            ("1.2.3s", None),
            ("inf", None),
            ("forever", None),
        ] {
            assert_eq!(Stay::parse(text), expected, "{text:?}");
        }
        for (json, expected) in [
            ("0", Some(Stay::NOT)),
            ("60", of(60.0)),
            ("-1", Some(Stay::ForGood)),
            ("\"24h\"", of(86_400.0)),
            ("true", None),
            ("null", None),
            ("[5]", None),
        ] {
            assert_eq!(Stay::read(&Json::parse(json).unwrap()), expected, "{json}");
        }
    }

    #[test]
    fn a_time_ends_or_never_does() {
        let since = Instant::now();
        assert_eq!(Stay::NOT.end(since), Some(since));
        let hour = Duration::from_secs(3600);
        assert_eq!(Stay::For(hour).end(since), Some(since + hour));
        assert_eq!(Stay::ForGood.end(since), None);
        assert_eq!(Stay::For(Duration::MAX).end(since), None);
    }
}
