//! Turns the bytes of tokens into text for the caller.

/// What the text stream wants the generation loop to do next.
pub(super) enum Flow {
    Continue,
    Stop,
    Cancel,
}

/// Turns token bytes into text for the callback.
///
/// Two things are held back until more bytes arrive: the start of a UTF-8
/// character whose other bytes are in a later token, and text that could be
/// the beginning of a stop string.
pub(super) struct TextStream<'a> {
    stop: &'a [String],
    /// Bytes not yet known to be whole characters.
    bytes: Vec<u8>,
    /// Text not yet known to be clear of a stop string.
    held: String,
}

impl<'a> TextStream<'a> {
    pub fn new(stop: &'a [String]) -> TextStream<'a> {
        TextStream {
            stop,
            bytes: Vec::new(),
            held: String::new(),
        }
    }

    /// Adds the bytes of one token and delivers what can be delivered.
    pub fn push(&mut self, piece: &[u8], on_text: &mut impl FnMut(&str) -> bool) -> Flow {
        self.bytes.extend_from_slice(piece);
        // Move every complete character to `held`.
        loop {
            match std::str::from_utf8(&self.bytes) {
                Ok(valid) => {
                    self.held.push_str(valid);
                    self.bytes.clear();
                    break;
                }
                Err(error) => {
                    let (valid, rest) = self.bytes.split_at(error.valid_up_to());
                    self.held
                        .push_str(std::str::from_utf8(valid).unwrap_or_default());
                    match error.error_len() {
                        // Bytes that can never be valid become U+FFFD.
                        Some(bad) => {
                            self.held.push('\u{fffd}');
                            self.bytes = rest[bad..].to_vec();
                        }
                        // The start of a character: wait for the rest.
                        None => {
                            self.bytes = rest.to_vec();
                            break;
                        }
                    }
                }
            }
        }

        // A stop string ends the output just before it.
        if let Some(at) = self
            .stop
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| self.held.find(s.as_str()))
            .min()
        {
            let before = self.held[..at].to_string();
            self.held.clear();
            if !before.is_empty() {
                on_text(&before);
            }
            return Flow::Stop;
        }

        // Hold back the longest tail that could still become a stop string.
        let mut keep = 0;
        for stop in self.stop {
            for len in (1..stop.len().min(self.held.len() + 1)).rev() {
                if stop.is_char_boundary(len) && self.held.ends_with(&stop[..len]) {
                    keep = keep.max(len);
                    break;
                }
            }
        }
        let deliver = self.held.len() - keep;
        if deliver > 0 {
            let ready: String = self.held.drain(..deliver).collect();
            if !on_text(&ready) {
                return Flow::Cancel;
            }
        }
        Flow::Continue
    }

    /// Delivers everything still held, at the end of a generation.
    pub fn finish(&mut self, on_text: &mut impl FnMut(&str) -> bool) {
        if !self.bytes.is_empty() {
            self.held.push_str(&String::from_utf8_lossy(&self.bytes));
            self.bytes.clear();
        }
        if !self.held.is_empty() {
            on_text(&self.held);
            self.held.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds byte pieces through a stream and collects what it delivers.
    fn stream(stop: &[&str], pieces: &[&[u8]]) -> (Vec<String>, bool) {
        let stop: Vec<String> = stop.iter().map(|s| s.to_string()).collect();
        let mut text = TextStream::new(&stop);
        let mut out = Vec::new();
        let mut sink = |piece: &str| {
            out.push(piece.to_string());
            true
        };
        let mut stopped = false;
        for piece in pieces {
            if matches!(text.push(piece, &mut sink), Flow::Stop) {
                stopped = true;
                break;
            }
        }
        if !stopped {
            text.finish(&mut sink);
        }
        (out, stopped)
    }

    #[test]
    fn whole_characters_pass_straight_through() {
        let (out, stopped) = stream(&[], &[b"Hello", b", ", b"world"]);
        assert_eq!(out, ["Hello", ", ", "world"]);
        assert!(!stopped);
    }

    #[test]
    fn characters_split_across_tokens_are_joined() {
        // U+1F600 is four bytes, delivered here one or two at a time.
        let (out, _) = stream(&[], &[b"a\xf0", b"\x9f\x98", b"\x80b"]);
        assert_eq!(out, ["a", "\u{1f600}b"]);
        // An unfinished character at the very end becomes U+FFFD.
        let (out, _) = stream(&[], &[b"x\xe4\xb8"]);
        assert_eq!(out, ["x", "\u{fffd}"]);
        // Bytes that cannot start a character become U+FFFD at once.
        let (out, _) = stream(&[], &[b"a\xffb"]);
        assert_eq!(out, ["a\u{fffd}b"]);
    }

    #[test]
    fn stop_strings_end_the_output_before_them() {
        let (out, stopped) = stream(&["END"], &[b"one ", b"two E", b"N", b"D three"]);
        assert_eq!(out.concat(), "one two ");
        assert!(stopped);
        // The earliest of several stop strings wins.
        let (out, stopped) = stream(&["zz", "\n\n"], &[b"a\n\nbzz"]);
        assert_eq!(out.concat(), "a");
        assert!(stopped);
    }

    #[test]
    fn text_that_only_resembles_a_stop_string_is_released() {
        let (out, stopped) = stream(&["END"], &[b"an E", b"N", b"Tity"]);
        assert_eq!(out.concat(), "an ENTity");
        assert!(!stopped);
        // Held text is delivered when the generation ends.
        let (out, _) = stream(&["END"], &[b"the EN"]);
        assert_eq!(out.concat(), "the EN");
        // Empty stop strings are ignored.
        let (out, stopped) = stream(&[""], &[b"abc"]);
        assert_eq!((out.concat().as_str(), stopped), ("abc", false));
    }
}
