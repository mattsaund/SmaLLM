//! Turns regular expressions into the grammar of the texts they match.
//!
//! A schema's `pattern` says what a text is, not how it is spelled. Each
//! character is spelled the way the text around it asks for: with escapes
//! between quotes, or as it is between two markers.

use super::schema::{literal, repeat, unsupported};
use super::{MAX_REPEAT, Node, complement, merged};
use crate::error::{Error, Result};
use crate::json::Json;

/// How the characters of a text are spelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Spelling {
    /// Between two of these quotes, with JSON's escapes.
    Quoted(char),
    /// As they are, up to a marker that begins with this character.
    Plain(char),
}

impl Spelling {
    /// The characters that are written as they are.
    pub fn plain(self) -> Vec<(u32, u32)> {
        let one = |c: char| (u32::from(c), u32::from(c));
        complement(match self {
            Spelling::Quoted(quote) => vec![(0, 0x1f), one(quote), one('\\'), (0x7f, 0x7f)],
            Spelling::Plain(end) => vec![one(end)],
        })
    }

    /// Any one character of a text. Where one could begin the marker, it is
    /// left out, since the two could not be told apart.
    pub fn any(self) -> Node {
        match self {
            Spelling::Quoted('"') => Node::Rule("char".to_string()),
            Spelling::Quoted(_) => Node::Rule("single".to_string()),
            Spelling::Plain(_) => Node::Class(self.plain()),
        }
    }

    /// `text` as it is written.
    pub fn spell(self, text: &str) -> String {
        let Spelling::Quoted(quote) = self else {
            return text.to_string();
        };
        let json = Json::string(text).to_text();
        let inner = &json[1..json.len() - 1];
        match quote {
            '"' => inner.to_string(),
            _ => inner.replace("\\\"", "\"").replace('\'', "\\'"),
        }
    }

    pub fn text(self, text: &str) -> Node {
        literal(&self.spell(text))
    }
}

/// The pattern of the formats that have one here.
pub(super) fn format_pattern(format: &str) -> Option<String> {
    let date = r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])";
    let time = r"([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d{1,9})?(Z|[+-]([01]\d|2[0-3]):[0-5]\d)";
    Some(match format {
        "date" => format!("^{date}$"),
        "time" => format!("^{time}$"),
        "date-time" => format!("^{date}T{time}$"),
        "uuid" => r"^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$".to_string(),
        _ => return None,
    })
}

/// The texts that match a regular expression.
pub(super) fn pattern_node(pattern: &str, spelling: Spelling) -> Result<Node> {
    let mut reader = Pattern {
        text: pattern.chars().collect(),
        pos: 0,
        ended: false,
        spelling,
    };
    // A pattern matches anywhere unless it is tied to an end.
    let tied = reader.take('^');
    let node = reader.choice(0)?;
    if reader.pos != reader.text.len() {
        return Err(reader.error("expected its end"));
    }
    let anything = || repeat(spelling.any(), 0, None);
    let before = (!tied).then(anything);
    let after = (!reader.ended).then(anything);
    let parts = before.into_iter().chain([node]).chain(after);
    Ok(Node::Sequence(parts.collect()))
}

/// Reads a regular expression.
struct Pattern {
    text: Vec<char>,
    pos: usize,
    /// Whether the pattern is tied to the end of the text.
    ended: bool,
    spelling: Spelling,
}

impl Pattern {
    fn error(&self, message: &str) -> Error {
        let pattern: String = self.text.iter().collect();
        unsupported(&format!(
            "pattern {pattern}, character {}: {message}",
            self.pos + 1
        ))
    }

    fn peek(&self) -> Option<char> {
        self.text.get(self.pos).copied()
    }

    fn take(&mut self, c: char) -> bool {
        let found = self.peek() == Some(c);
        self.pos += usize::from(found);
        found
    }

    fn choice(&mut self, depth: usize) -> Result<Node> {
        if depth > 64 {
            return Err(self.error("it is nested too deep"));
        }
        let mut choices = vec![self.sequence(depth)?];
        while self.take('|') {
            choices.push(self.sequence(depth)?);
        }
        Ok(match choices.len() {
            1 => choices.remove(0),
            _ => Node::Choice(choices),
        })
    }

    fn sequence(&mut self, depth: usize) -> Result<Node> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            let node = match c {
                '|' | ')' => break,
                '$' if self.pos + 1 == self.text.len() && depth == 0 => {
                    self.pos += 1;
                    self.ended = true;
                    break;
                }
                '^' | '$' => return Err(self.error("anchors belong at its ends")),
                '(' => {
                    self.pos += 1;
                    if self.take('?') {
                        if self.take('<') && !matches!(self.peek(), Some('=' | '!')) {
                            while self.peek().is_some_and(|c| c != '>') {
                                self.pos += 1;
                            }
                            self.pos += 1;
                        } else if !self.take(':') {
                            return Err(self.error("looking ahead or behind is not supported"));
                        }
                    }
                    let node = self.choice(depth + 1)?;
                    if !self.take(')') {
                        return Err(self.error("expected a closing parenthesis"));
                    }
                    node
                }
                '[' => {
                    self.pos += 1;
                    characters(self.class()?, self.spelling)
                }
                '.' => {
                    self.pos += 1;
                    let line = vec![(0x0a, 0x0a), (0x0d, 0x0d)];
                    characters(complement(line), self.spelling)
                }
                '\\' => {
                    self.pos += 1;
                    characters(self.escape()?, self.spelling)
                }
                '*' | '+' | '?' => return Err(self.error("there is nothing to repeat")),
                c => {
                    self.pos += 1;
                    characters(vec![(u32::from(c), u32::from(c))], self.spelling)
                }
            };
            items.push(self.repeated(node)?);
        }
        Ok(Node::Sequence(items))
    }

    /// `node`, repeated if an operator follows it.
    fn repeated(&mut self, node: Node) -> Result<Node> {
        let range = match self.peek() {
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('?') => (0, Some(1)),
            Some('{')
                if self
                    .text
                    .get(self.pos + 1)
                    .is_some_and(char::is_ascii_digit) =>
            {
                self.pos += 1;
                let min = self.number();
                let max = if self.take(',') {
                    self.peek()
                        .is_some_and(|c| c.is_ascii_digit())
                        .then(|| self.number())
                } else {
                    Some(min)
                };
                if self.peek() != Some('}') {
                    return Err(self.error("expected a closing brace"));
                }
                (min, max)
            }
            _ => return Ok(node),
        };
        self.pos += 1;
        // A lazy quantifier matches the same texts.
        self.take('?');
        let (min, max) = range;
        if max.is_some_and(|max| max < min) || min.max(max.unwrap_or(0)) > MAX_REPEAT {
            return Err(self.error(&format!("repeats go up to {MAX_REPEAT}, in order")));
        }
        Ok(repeat(node, min, max))
    }

    fn number(&mut self) -> u32 {
        let mut value: u32 = 0;
        while let Some(digit) = self.peek().and_then(|c| c.to_digit(10)) {
            value = value.saturating_mul(10).saturating_add(digit);
            self.pos += 1;
        }
        value
    }

    /// The characters that an escape stands for.
    fn escape(&mut self) -> Result<Vec<(u32, u32)>> {
        let Some(c) = self.peek() else {
            return Err(self.error("an escape has no character"));
        };
        self.pos += 1;
        let digit = vec![(0x30, 0x39)];
        let word = vec![(0x30, 0x39), (0x41, 0x5a), (0x5f, 0x5f), (0x61, 0x7a)];
        let space = vec![(0x09, 0x0d), (0x20, 0x20)];
        let one = |c: u32| vec![(c, c)];
        Ok(match c {
            'd' => digit,
            'D' => complement(digit),
            'w' => word,
            'W' => complement(word),
            's' => space,
            'S' => complement(space),
            'n' => one(0x0a),
            'r' => one(0x0d),
            't' => one(0x09),
            'f' => one(0x0c),
            'v' => one(0x0b),
            'x' | 'u' => {
                let digits = if c == 'x' { 2 } else { 4 };
                let end = (self.pos + digits).min(self.text.len());
                let text: String = self.text[self.pos..end].iter().collect();
                let value = u32::from_str_radix(&text, 16)
                    .ok()
                    .filter(|_| text.len() == digits)
                    .ok_or_else(|| self.error("an escape needs hexadecimal digits"))?;
                self.pos = end;
                one(value)
            }
            c if c.is_ascii_alphanumeric() => {
                return Err(self.error(&format!("the escape \\{c} is not supported")));
            }
            c => one(u32::from(c)),
        })
    }

    /// A character class, after its opening bracket.
    fn class(&mut self) -> Result<Vec<(u32, u32)>> {
        let negated = self.take('^');
        let mut ranges = Vec::new();
        loop {
            let Some(c) = self.peek() else {
                return Err(self.error("a character class has no closing bracket"));
            };
            self.pos += 1;
            let low = match c {
                ']' => break,
                '\\' => self.escape()?,
                c => vec![(u32::from(c), u32::from(c))],
            };
            // A dash between two characters makes a range.
            let range = self.peek() == Some('-')
                && self.text.get(self.pos + 1).is_some_and(|&c| c != ']')
                && low.len() == 1
                && low[0].0 == low[0].1;
            if !range {
                ranges.extend(low);
                continue;
            }
            self.pos += 1;
            let c = self.peek().expect("checked above");
            self.pos += 1;
            let high = match c {
                '\\' => self.escape()?,
                c => vec![(u32::from(c), u32::from(c))],
            };
            let (low, high) = (low[0].0, high.last().map_or(0, |range| range.1));
            if high < low {
                return Err(self.error("a character range runs backwards"));
            }
            ranges.push((low, high));
        }
        let ranges = if negated {
            complement(ranges)
        } else {
            merged(ranges)
        };
        if ranges.is_empty() {
            return Err(self.error("a character class matches nothing"));
        }
        Ok(ranges)
    }
}

/// One of the characters in `ranges`, as a text spells it.
fn characters(ranges: Vec<(u32, u32)>, spelling: Spelling) -> Node {
    let holds = |c: u32| ranges.iter().any(|&(low, high)| (low..=high).contains(&c));
    // What is written as itself.
    let mut not_plain = complement(spelling.plain());
    not_plain.extend(complement(ranges.clone()));
    let plain = complement(not_plain);
    let Spelling::Quoted(quote) = spelling else {
        // What begins the marker is only meant when it is all there is.
        return Node::Class(if plain.is_empty() { ranges } else { plain });
    };
    let mut choices = Vec::new();
    if !plain.is_empty() {
        choices.push(Node::Class(plain));
    }
    // What has a short escape.
    let quoted = format!("\\{quote}");
    for (c, text) in [
        (u32::from(quote), quoted.as_str()),
        (0x5c, "\\\\"),
        (0x0a, "\\n"),
        (0x0d, "\\r"),
        (0x09, "\\t"),
        (0x08, "\\b"),
        (0x0c, "\\f"),
    ] {
        if holds(c) {
            choices.push(literal(text));
        }
    }
    match choices.len() {
        1 => choices.remove(0),
        // A control character without a short escape is spelled in full.
        0 => Node::Choice(
            (0..0x20)
                .filter(|&c| holds(c))
                .map(|c| Node::Literal(format!("\\u{c:04x}")))
                .collect(),
        ),
        _ => Node::Choice(choices),
    }
}
