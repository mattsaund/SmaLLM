//! Turns the bytes of tokens into text for the caller.

/// What the text stream wants the generation loop to do next.
#[derive(Debug, PartialEq)]
pub(super) enum Flow {
    Continue,
    /// A stop string came: the one at this place in the list.
    Stop(usize),
    /// A line came that is indented less than it has to be.
    Outdented,
    Cancel,
}

/// Turns token bytes into text for the callback.
///
/// Two things are held back until more bytes arrive: the start of a UTF-8
/// character whose other bytes are in a later token, and text that could be
/// the beginning of a stop string.
pub(super) struct TextStream<'a> {
    stop: &'a [String],
    /// How far every line after the first has to be indented.
    indent: usize,
    /// The blanks that the current line begins with, until anything else
    /// comes. The first line has none that count.
    blanks: Option<usize>,
    /// Bytes not yet known to be whole characters.
    bytes: Vec<u8>,
    /// Text not yet known to be clear of a stop string.
    held: String,
}

impl<'a> TextStream<'a> {
    /// Ends at the strings in `stop`, and where a line after the first
    /// begins with fewer than `indent` blanks.
    pub fn new(stop: &'a [String], indent: usize) -> TextStream<'a> {
        TextStream {
            stop,
            indent,
            blanks: None,
            bytes: Vec::new(),
            held: String::new(),
        }
    }

    /// Adds the bytes of one token and delivers what can be delivered.
    pub fn push(&mut self, piece: &[u8], on_text: &mut dyn FnMut(&str) -> bool) -> Flow {
        self.bytes.extend_from_slice(piece);
        let known = self.held.len();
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

        // A stop string ends the output just before it, and so does the first
        // letter of a line that is not indented enough.
        let strings = self.stop.iter().enumerate();
        let stop = strings
            .filter(|(_, string)| !string.is_empty())
            .filter_map(|(index, string)| Some((self.held.find(string.as_str())?, index)))
            .min();
        let end = match (stop, self.outdented(known)) {
            (Some((at, _)), Some(line)) if line < at => Some((line, Flow::Outdented)),
            (Some((at, index)), _) => Some((at, Flow::Stop(index))),
            (None, line) => line.map(|line| (line, Flow::Outdented)),
        };
        if let Some((at, end)) = end {
            let before = self.held[..at].to_string();
            self.held.clear();
            if !before.is_empty() {
                on_text(&before);
            }
            return end;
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

    /// Where in the held text, from byte `from` on, a line has begun with too
    /// few blanks. An empty line has none.
    fn outdented(&mut self, from: usize) -> Option<usize> {
        if self.indent == 0 {
            return None;
        }
        for (at, letter) in self.held[from..].char_indices() {
            match (letter, self.blanks) {
                (' ' | '\t', Some(count)) => self.blanks = Some(count + 1),
                (_, Some(count)) if count < self.indent => return Some(from + at),
                ('\n', _) => self.blanks = Some(0),
                _ => self.blanks = None,
            }
        }
        None
    }

    /// Delivers everything still held, at the end of a generation.
    pub fn finish(&mut self, on_text: &mut dyn FnMut(&str) -> bool) {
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

    /// Feeds byte pieces through a stream and collects what it delivers, and
    /// what ended it.
    fn stream_with(stop: &[&str], indent: usize, pieces: &[&[u8]]) -> (Vec<String>, Flow) {
        let stop: Vec<String> = stop.iter().map(|s| s.to_string()).collect();
        let mut text = TextStream::new(&stop, indent);
        let mut out = Vec::new();
        let mut sink = |piece: &str| {
            out.push(piece.to_string());
            true
        };
        for piece in pieces {
            let flow = text.push(piece, &mut sink);
            if flow != Flow::Continue {
                return (out, flow);
            }
        }
        text.finish(&mut sink);
        (out, Flow::Continue)
    }

    /// The same without an indentation, and only whether a stop string came.
    fn stream(stop: &[&str], pieces: &[&[u8]]) -> (Vec<String>, bool) {
        let (out, flow) = stream_with(stop, 0, pieces);
        (out, matches!(flow, Flow::Stop(_)))
    }

    #[test]
    fn the_stop_string_that_came_is_known() {
        for (text, index) in [("a\n\nbzz", 1), ("azzb\n\n", 0), ("a\n\nzz", 1)] {
            let (out, flow) = stream_with(&["zz", "\n\n"], 0, &[text.as_bytes()]);
            assert_eq!((out.concat().as_str(), flow), ("a", Flow::Stop(index)));
        }
        // Of two that begin at one place, the first in the list counts. An
        // empty one never comes.
        let (_, flow) = stream_with(&["", "ab", "a"], 0, &[b"xab"]);
        assert_eq!(flow, Flow::Stop(1));
    }

    #[test]
    fn a_line_with_too_little_indentation_ends_the_output() {
        let run = |indent: usize, pieces: &[&[u8]]| {
            let (out, flow) = stream_with(&["END"], indent, pieces);
            (out.concat(), flow)
        };
        // The first line goes on from what was there and may begin anywhere.
        let (out, flow) = run(4, &[b"return x\n", b"    y\n", b"  ", b"z"]);
        assert_eq!(
            (out.as_str(), flow),
            ("return x\n    y\n  ", Flow::Outdented)
        );
        // So does a line within one piece, one with a tab too few, and an
        // empty one.
        let (out, flow) = run(2, &[b"a\n\t\tb\nc\n"]);
        assert_eq!((out.as_str(), flow), ("a\n\t\tb\n", Flow::Outdented));
        let (out, flow) = run(1, &[b"a\n b\n", b"\n c"]);
        assert_eq!((out.as_str(), flow), ("a\n b\n", Flow::Outdented));
        // Text that is held for a stop string counts once.
        let (out, flow) = run(2, &[b"a\n  E", b"N", b"T\n  b"]);
        assert_eq!((out.as_str(), flow), ("a\n  ENT\n  b", Flow::Continue));
        // What comes first ends it.
        let (out, flow) = run(2, &[b"a\n  END\nb"]);
        assert_eq!((out.as_str(), flow), ("a\n  ", Flow::Stop(0)));
        let (out, flow) = run(2, &[b"a\nb END"]);
        assert_eq!((out.as_str(), flow), ("a\n", Flow::Outdented));
        // Without a number to keep to, lines begin anywhere.
        let (out, flow) = run(0, &[b"  a\nb"]);
        assert_eq!((out.as_str(), flow), ("  a\nb", Flow::Continue));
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
