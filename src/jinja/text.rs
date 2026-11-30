//! Strings that remember which part came from outside.
//!
//! The text of a prompt mixes the template's own markup with what people,
//! tools and documents said. Control tokens must be read from the markup
//! only. So every string knows which of its bytes came in with the
//! variables, and cutting and joining strings keeps that.

use std::ops::Range;
use std::rc::Rc;

/// A string, with the parts of it that came from outside.
#[derive(Clone, Debug, Default)]
pub struct Text(Rc<Inner>);

#[derive(Debug, Default)]
struct Inner {
    text: String,
    /// The bytes that came from outside, as ranges in order that do not
    /// touch.
    outside: Vec<Range<usize>>,
}

impl Text {
    /// Text that the template wrote.
    pub fn own(text: impl Into<String>) -> Text {
        Text(Rc::new(Inner {
            text: text.into(),
            outside: Vec::new(),
        }))
    }

    /// Text that came from outside.
    pub fn outside(text: impl Into<String>) -> Text {
        let text = text.into();
        let whole = 0..text.len();
        let outside = if text.is_empty() {
            Vec::new()
        } else {
            Vec::from_iter([whole])
        };
        Text(Rc::new(Inner { text, outside }))
    }

    pub fn as_str(&self) -> &str {
        &self.0.text
    }

    /// Whether any of it came from outside.
    pub fn has_outside(&self) -> bool {
        !self.0.outside.is_empty()
    }

    /// The bytes in `range`, which must be whole characters.
    pub fn slice(&self, range: Range<usize>) -> Text {
        let mut outside = Vec::new();
        for part in &self.0.outside {
            let start = part.start.max(range.start);
            let end = part.end.min(range.end);
            if start < end {
                outside.push(start - range.start..end - range.start);
            }
        }
        Text(Rc::new(Inner {
            text: self.0.text[range].to_string(),
            outside,
        }))
    }

    /// The part of it that `sub` is, which must be a slice of its string.
    pub fn part(&self, sub: &str) -> Text {
        let start = sub.as_ptr() as usize - self.0.text.as_ptr() as usize;
        self.slice(start..start + sub.len())
    }

    /// What `change` makes of it. If any of it came from outside, all of the
    /// result counts as that.
    pub fn changed(&self, change: impl FnOnce(&str) -> String) -> Text {
        Text::like(change(&self.0.text), self.has_outside())
    }

    /// A text that is all from outside, or not at all.
    pub fn like(text: String, outside: bool) -> Text {
        if outside {
            Text::outside(text)
        } else {
            Text::own(text)
        }
    }

    /// This text with another one after it.
    pub fn and(&self, other: &Text) -> Text {
        let mut out = Builder::default();
        out.push(self);
        out.push(other);
        out.finish()
    }

    /// The pieces, with whether each came from outside.
    pub fn pieces(&self) -> Vec<(&str, bool)> {
        let mut pieces = Vec::new();
        let mut at = 0;
        for part in &self.0.outside {
            if part.start > at {
                pieces.push((&self.0.text[at..part.start], false));
            }
            pieces.push((&self.0.text[part.clone()], true));
            at = part.end;
        }
        if at < self.0.text.len() {
            pieces.push((&self.0.text[at..], false));
        }
        pieces
    }
}

/// A text being put together.
#[derive(Debug, Default)]
pub struct Builder(Inner);

impl Builder {
    pub fn push(&mut self, text: &Text) {
        let start = self.0.text.len();
        self.0.text.push_str(text.as_str());
        for part in &text.0.outside {
            let part = start + part.start..start + part.end;
            match self.0.outside.last_mut() {
                Some(last) if last.end == part.start => last.end = part.end,
                _ => self.0.outside.push(part),
            }
        }
    }

    /// Adds text that the template wrote.
    pub fn push_own(&mut self, text: &str) {
        self.0.text.push_str(text);
    }

    pub fn len(&self) -> usize {
        self.0.text.len()
    }

    pub fn finish(self) -> Text {
        Text(Rc::new(self.0))
    }
}
