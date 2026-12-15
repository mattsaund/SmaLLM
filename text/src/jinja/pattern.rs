//! The matching language of llama.cpp's text normalization for speech.
//!
//! The "tts" templates of speech models spell out numbers, dates and
//! symbols before their text is read. Jinja has no regular expressions, so
//! llama.cpp gives those templates a small language of its own
//! (`common/chat-tts-norm.cpp`, described in `docs/tts-norm-patterns.md`),
//! whose results are defined to the character. This is that language.
//!
//! It is no regular expression engine. It matches as a PEG does: the first
//! alternative that matches is kept, and a quantifier takes as many
//! repetitions as it can and gives none back. So a match is found in one
//! pass, in time linear in the text, with no backtracking to limit.
//!
//! ```text
//! x  %x         a character, or the character after % when it is no letter or digit
//! .             any character
//! %d %s %p %a %w %u %l %h %c   classes, %D and the like for the rest
//! [...] [^...]  sets of characters, ranges and classes
//! (...) (?:...) groups, with a capture and without
//! a|b           alternatives, the first that matches
//! ? * + {m} {m,} {m,n}         repetitions, as many as match
//! ^ $ %b        the start and end of the text, a boundary of a word
//! (?=...) (?!...)              what follows, and what does not
//! (?<=c) (?<!c)                one character before, or not
//! (?i)          at the start: ASCII letters in either case
//! ```
//!
//! Classes are ranges of code points written out below, not a Unicode
//! database, so that every implementation agrees on every character.

/// The most repetitions a quantifier may name.
const MAX_REPEAT: usize = 1000;

/// The longest pattern, in bytes.
const MAX_PATTERN: usize = 4096;

/// Unlimited repetitions.
const UNLIMITED: usize = usize::MAX;

/// Ranges of code points, both ends included.
type Ranges = [(u32, u32)];

/// `%s`: white space.
const SPACE: &Ranges = &[
    (0x0009, 0x000D),
    (0x0020, 0x0020),
    (0x0085, 0x0085),
    (0x00A0, 0x00A0),
    (0x1680, 0x1680),
    (0x2000, 0x200A),
    (0x2028, 0x2029),
    (0x202F, 0x202F),
    (0x205F, 0x205F),
    (0x3000, 0x3000),
];

/// `%p`: punctuation and symbols, of ASCII and the blocks after it, the
/// currencies, arrows and shapes, CJK punctuation and emoji.
const PUNCTUATION: &Ranges = &[
    (0x0021, 0x002F),
    (0x003A, 0x0040),
    (0x005B, 0x0060),
    (0x007B, 0x007E),
    (0x00A1, 0x00A9),
    (0x00AB, 0x00B4),
    (0x00B6, 0x00B9),
    (0x00BB, 0x00BF),
    (0x00D7, 0x00D7),
    (0x00F7, 0x00F7),
    (0x2010, 0x2027),
    (0x2030, 0x205E),
    (0x20A0, 0x20CF),
    (0x2100, 0x218F),
    (0x2190, 0x2BFF),
    (0x3001, 0x3003),
    (0x3008, 0x3020),
    (0x3030, 0x3030),
    (0x303D, 0x303D),
    (0x30FB, 0x30FB),
    (0xFE10, 0xFE19),
    (0xFE30, 0xFE4F),
    (0xFE50, 0xFE6B),
    (0xFF01, 0xFF0F),
    (0xFF1A, 0xFF20),
    (0xFF3B, 0xFF40),
    (0xFF5B, 0xFF65),
    (0x1F000, 0x1FAFF),
];

/// `%c`: control characters and invisible ones that format.
const CONTROL: &Ranges = &[
    (0x0000, 0x001F),
    (0x007F, 0x009F),
    (0x200B, 0x200F),
    (0x2060, 0x206F),
    (0xFEFF, 0xFEFF),
];

/// `%h`: Han characters.
const HAN: &Ranges = &[
    (0x2E80, 0x2FDF),
    (0x3005, 0x3005),
    (0x3007, 0x3007),
    (0x3021, 0x3029),
    (0x3038, 0x303B),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x20000, 0x323AF),
];

fn within(ranges: &Ranges, c: u32) -> bool {
    ranges.iter().any(|&(low, high)| (low..=high).contains(&c))
}

/// `%a`: ASCII letters, three letters of Latin-1, and every code point from
/// U+00C0 on that is not space, punctuation or a control. So every script,
/// its combining marks and CJK count, and `%b` finds the end of a word in
/// any language.
fn is_letter(c: u32) -> bool {
    if c < 0x80 && (c as u8).is_ascii_alphabetic() {
        return true;
    }
    if matches!(c, 0xAA | 0xB5 | 0xBA) {
        return true;
    }
    c >= 0xC0 && !within(SPACE, c) && !within(PUNCTUATION, c) && !within(CONTROL, c)
}

fn is_digit(c: u32) -> bool {
    (u32::from(b'0')..=u32::from(b'9')).contains(&c)
}

/// Whether `c` is in the class named by the lowercase letter `kind`.
fn in_class(kind: u8, c: u32) -> bool {
    match kind {
        b'd' => is_digit(c),
        b's' => within(SPACE, c),
        b'p' => within(PUNCTUATION, c),
        b'a' => is_letter(c),
        b'w' => is_letter(c) || is_digit(c),
        b'u' => (u32::from(b'A')..=u32::from(b'Z')).contains(&c),
        b'l' => (u32::from(b'a')..=u32::from(b'z')).contains(&c),
        b'h' => within(HAN, c),
        b'c' => within(CONTROL, c),
        _ => false,
    }
}

/// The lowercase letter of a class, if `c` names one in either case.
fn class_letter(c: u32) -> Option<u8> {
    let lower = ascii_lower(c);
    let letter = u8::try_from(lower).ok()?;
    b"dspawulhc".contains(&letter).then_some(letter)
}

fn ascii_lower(c: u32) -> u32 {
    match c {
        0x41..=0x5A => c + 0x20,
        _ => c,
    }
}

fn ascii_swap_case(c: u32) -> u32 {
    match c {
        0x41..=0x5A => c + 0x20,
        0x61..=0x7A => c - 0x20,
        _ => c,
    }
}

fn is_ascii_alphanumeric(c: u32) -> bool {
    c < 0x80 && (c as u8).is_ascii_alphanumeric()
}

/// The code points of `text`, with the byte where each starts and, last, its
/// length. A Rust string is valid UTF-8, so there are none of the bytes
/// that llama.cpp reads as U+FFFD.
pub fn decode(text: &str) -> (Vec<u32>, Vec<usize>) {
    let mut points = Vec::with_capacity(text.len());
    let mut starts = Vec::with_capacity(text.len() + 1);
    for (at, c) in text.char_indices() {
        points.push(c as u32);
        starts.push(at);
    }
    starts.push(text.len());
    (points, starts)
}

/// A class in a set, or negated: `%d` or `%D`.
#[derive(Clone, Copy, Debug)]
struct Class {
    kind: u8,
    negated: bool,
}

/// A set of code points: ranges and classes, or what they leave out.
#[derive(Clone, Debug, Default)]
struct Set {
    negated: bool,
    ranges: Vec<(u32, u32)>,
    classes: Vec<Class>,
}

/// What one item of a pattern matches.
#[derive(Clone, Debug)]
enum Atom {
    Literal(u32),
    Set(Set),
    Any,
    Start,
    End,
    Boundary,
    /// Alternatives, and the number of the capture, if it is one.
    Group(Vec<Sequence>, Option<usize>),
    /// Alternatives that must match after this place, or must not.
    Ahead(Vec<Sequence>, bool),
    /// One code point that must be before this place, or must not.
    Behind(Box<Atom>, bool),
}

impl Atom {
    /// Atoms that match no character, which cannot be repeated.
    fn is_zero_width(&self) -> bool {
        matches!(
            self,
            Atom::Start | Atom::End | Atom::Boundary | Atom::Ahead(..) | Atom::Behind(..)
        )
    }
}

/// An atom and how often it repeats.
#[derive(Clone, Debug)]
struct Item {
    atom: Atom,
    least: usize,
    most: usize,
}

type Sequence = Vec<Item>;

/// A compiled pattern.
#[derive(Clone, Debug)]
pub struct Pattern {
    alternatives: Vec<Sequence>,
    captures: usize,
    ignore_case: bool,
}

/// Reads a pattern, a code point at a time.
struct Parser {
    source: Vec<u32>,
    at: usize,
    captures: usize,
}

impl Parser {
    /// An error at the current place, as llama.cpp words it.
    fn fail<T>(&self, message: &str) -> Result<T, String> {
        Err(format!(
            "invalid TTS norm pattern: {message} at position {}",
            self.at
        ))
    }

    fn done(&self) -> bool {
        self.at >= self.source.len()
    }

    fn peek(&self) -> Option<u32> {
        self.source.get(self.at).copied()
    }

    fn peek_is(&self, c: char) -> bool {
        self.peek() == Some(c as u32)
    }

    fn alternatives(&mut self) -> Result<Vec<Sequence>, String> {
        let mut alternatives = vec![self.sequence()?];
        while self.peek_is('|') {
            self.at += 1;
            alternatives.push(self.sequence()?);
        }
        Ok(alternatives)
    }

    fn sequence(&mut self) -> Result<Sequence, String> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' as u32 || c == ')' as u32 {
                break;
            }
            let atom = self.atom()?;
            items.push(self.quantifier(atom)?);
        }
        Ok(items)
    }

    /// A whole number of a quantifier, at most `MAX_REPEAT`.
    fn number(&mut self) -> Result<usize, String> {
        if !self.peek().is_some_and(is_digit) {
            return self.fail("expected number in quantifier");
        }
        let mut value = 0;
        while let Some(c) = self.peek().filter(|&c| is_digit(c)) {
            value = value * 10 + (c - u32::from(b'0')) as usize;
            if value > MAX_REPEAT {
                return self.fail(&format!("repetition count exceeds {MAX_REPEAT}"));
            }
            self.at += 1;
        }
        Ok(value)
    }

    fn quantifier(&mut self, atom: Atom) -> Result<Item, String> {
        let is_quantifier =
            |c: Option<u32>| c.is_some_and(|c| b"?*+{".iter().any(|&q| u32::from(q) == c));
        let mut item = Item {
            atom,
            least: 1,
            most: 1,
        };
        let Some(c) = self.peek().filter(|&c| is_quantifier(Some(c))) else {
            return Ok(item);
        };
        if item.atom.is_zero_width() {
            return self.fail("zero-width assertion cannot be repeated");
        }
        self.at += 1;
        (item.least, item.most) = match char::from_u32(c) {
            Some('?') => (0, 1),
            Some('*') => (0, UNLIMITED),
            Some('+') => (1, UNLIMITED),
            _ => {
                let least = self.number()?;
                let mut most = least;
                if self.peek_is(',') {
                    self.at += 1;
                    most = match self.peek_is('}') {
                        true => UNLIMITED,
                        false => self.number()?,
                    };
                }
                if !self.peek_is('}') {
                    return self.fail("expected '}' to close quantifier");
                }
                self.at += 1;
                if most < least {
                    return self.fail("quantifier max is smaller than min");
                }
                (least, most)
            }
        };
        if is_quantifier(self.peek()) {
            return self.fail("multiple quantifiers");
        }
        Ok(item)
    }

    /// A group, after its `(`.
    fn group(&mut self) -> Result<Atom, String> {
        let mut capture = None;
        let mut ahead = None;
        if self.peek_is('?') {
            self.at += 1;
            let Some(c) = self.peek() else {
                return self.fail("unterminated group");
            };
            let next = self.source.get(self.at + 1).copied();
            match char::from_u32(c) {
                Some(':') => self.at += 1,
                Some(kind @ ('=' | '!')) => {
                    self.at += 1;
                    ahead = Some(kind == '!');
                }
                Some('<') if next == Some('=' as u32) || next == Some('!' as u32) => {
                    let negated = next == Some('!' as u32);
                    self.at += 2;
                    let one = "lookbehind must contain exactly one codepoint matcher";
                    if self.done() || self.peek_is(')') {
                        return self.fail(one);
                    }
                    let atom = self.atom()?;
                    if !matches!(atom, Atom::Literal(_) | Atom::Set(_) | Atom::Any) {
                        return self.fail(one);
                    }
                    if !self.peek_is(')') {
                        return self.fail(one);
                    }
                    self.at += 1;
                    return Ok(Atom::Behind(Box::new(atom), negated));
                }
                Some('i') => {
                    return self.fail("(?i) is only allowed at the start of the pattern");
                }
                _ => return self.fail("unknown group type"),
            }
        } else {
            capture = Some(self.captures);
            self.captures += 1;
        }
        let alternatives = self.alternatives()?;
        if !self.peek_is(')') {
            return self.fail("expected ')' to close group");
        }
        self.at += 1;
        Ok(match ahead {
            Some(negated) => Atom::Ahead(alternatives, negated),
            None => Atom::Group(alternatives, capture),
        })
    }

    /// What follows a `%`: a class, a boundary (outside of sets) or a
    /// character.
    fn escape(&mut self, in_set: bool) -> Result<Escaped, String> {
        let Some(c) = self.peek() else {
            return self.fail("dangling '%'");
        };
        self.at += 1;
        if let Some(kind) = class_letter(c) {
            let negated = (u32::from(b'A')..=u32::from(b'Z')).contains(&c);
            return Ok(Escaped::Class(Class { kind, negated }));
        }
        if c == u32::from(b'b') && !in_set {
            return Ok(Escaped::Boundary);
        }
        if is_ascii_alphanumeric(c) {
            self.at -= 1;
            return self.fail(&format!("unknown escape '%{}'", c as u8 as char));
        }
        Ok(Escaped::Literal(c))
    }

    /// A set, after its `[`.
    fn set(&mut self) -> Result<Atom, String> {
        let mut set = Set::default();
        if self.peek_is('^') {
            set.negated = true;
            self.at += 1;
        }
        let mut empty = true;
        loop {
            let Some(c) = self.peek() else {
                return self.fail("unterminated set");
            };
            if c == u32::from(b']') {
                self.at += 1;
                break;
            }
            empty = false;
            let low = if c == u32::from(b'%') {
                self.at += 1;
                match self.escape(true)? {
                    Escaped::Class(class) => {
                        set.classes.push(class);
                        continue;
                    }
                    Escaped::Literal(c) => c,
                    Escaped::Boundary => unreachable!("no boundary in a set"),
                }
            } else {
                self.at += 1;
                c
            };
            let mut high = low;
            let after = self.source.get(self.at + 1).copied();
            if self.peek_is('-') && after.is_some_and(|c| c != u32::from(b']')) {
                self.at += 1;
                if self.peek_is('%') {
                    self.at += 1;
                    match self.escape(true)? {
                        Escaped::Literal(c) => high = c,
                        _ => return self.fail("character class cannot be used in a range"),
                    }
                } else {
                    high = self.source[self.at];
                    self.at += 1;
                }
                if high < low {
                    return self.fail("invalid range in set");
                }
            }
            set.ranges.push((low, high));
        }
        if empty {
            return self.fail("empty set");
        }
        Ok(Atom::Set(set))
    }

    fn atom(&mut self) -> Result<Atom, String> {
        let c = self.source[self.at];
        self.at += 1;
        Ok(match char::from_u32(c) {
            Some('(') => self.group()?,
            Some('[') => self.set()?,
            Some('.') => Atom::Any,
            Some('^') => Atom::Start,
            Some('$') => Atom::End,
            Some('%') => match self.escape(false)? {
                Escaped::Class(class) => Atom::Set(Set {
                    classes: vec![class],
                    ..Set::default()
                }),
                Escaped::Boundary => Atom::Boundary,
                Escaped::Literal(c) => Atom::Literal(c),
            },
            Some('?' | '*' | '+' | '{') => {
                self.at -= 1;
                return self.fail("nothing to repeat");
            }
            Some(close @ (']' | '}')) => {
                self.at -= 1;
                return self.fail(&format!("unescaped '{close}', use '%{close}'"));
            }
            _ => Atom::Literal(c),
        })
    }
}

/// What a `%` stands for.
enum Escaped {
    Class(Class),
    Boundary,
    Literal(u32),
}

impl Pattern {
    /// Compiles `source`, or says what is wrong with it and where, in code
    /// points.
    pub fn new(source: &str) -> Result<Pattern, String> {
        if source.len() > MAX_PATTERN {
            return Err(format!(
                "invalid TTS norm pattern: pattern is longer than {MAX_PATTERN} bytes"
            ));
        }
        let (points, _) = decode(source);
        let mut parser = Parser {
            source: points,
            at: 0,
            captures: 0,
        };
        let prefix = "(?i)".chars().map(|c| c as u32);
        let ignore_case = parser.source.len() >= 4 && parser.source[..4].iter().copied().eq(prefix);
        if ignore_case {
            parser.at = 4;
        }
        let alternatives = parser.alternatives()?;
        if !parser.done() {
            return parser.fail("unbalanced ')'");
        }
        Ok(Pattern {
            alternatives,
            captures: parser.captures,
            ignore_case,
        })
    }

    /// The number of its captures.
    pub fn captures(&self) -> usize {
        self.captures
    }

    /// Matches at code point `at` of `text`. On success, the end of the
    /// match and where each capture starts and ends, `None` for one that
    /// took no part.
    pub fn match_at(&self, text: &[u32], at: usize) -> Option<(usize, Captures)> {
        let mut matcher = Matcher {
            text,
            ignore_case: self.ignore_case,
            captures: vec![None; self.captures],
        };
        let end = matcher.alternatives(&self.alternatives, at)?;
        Some((end, matcher.captures))
    }
}

/// Where each capture starts and ends, in code points.
pub type Captures = Vec<Option<(usize, usize)>>;

/// The state of one match.
struct Matcher<'a> {
    text: &'a [u32],
    ignore_case: bool,
    captures: Captures,
}

impl Matcher<'_> {
    fn is_word(&self, at: usize) -> bool {
        self.text.get(at).is_some_and(|&c| in_class(b'w', c))
    }

    fn in_set(&self, set: &Set, c: u32) -> bool {
        let test = |c: u32| {
            set.ranges
                .iter()
                .any(|&(low, high)| (low..=high).contains(&c))
                || set
                    .classes
                    .iter()
                    .any(|class| in_class(class.kind, c) != class.negated)
        };
        let mut found = test(c);
        if !found && self.ignore_case {
            let other = ascii_swap_case(c);
            if other != c {
                found = test(other);
            }
        }
        found != set.negated
    }

    /// The first alternative that matches at `at`, which is kept whatever
    /// follows. Its end.
    fn alternatives(&mut self, alternatives: &[Sequence], at: usize) -> Option<usize> {
        for sequence in alternatives {
            let saved = self.captures.clone();
            if let Some(end) = self.sequence(sequence, at) {
                return Some(end);
            }
            self.captures = saved;
        }
        None
    }

    /// Each item in turn, each repeated as often as it matches, up to its
    /// most. A repetition that matches nothing ends the loop and counts as
    /// enough of them.
    fn sequence(&mut self, sequence: &[Item], at: usize) -> Option<usize> {
        let mut at = at;
        for item in sequence {
            let mut count = 0;
            while count < item.most {
                let is_group = matches!(item.atom, Atom::Group(..));
                let saved = is_group.then(|| self.captures.clone());
                let Some(end) = self.once(&item.atom, at) else {
                    if let Some(saved) = saved {
                        self.captures = saved;
                    }
                    break;
                };
                if end == at {
                    count = (count + 1).max(item.least);
                    break;
                }
                at = end;
                count += 1;
            }
            if count < item.least {
                return None;
            }
        }
        Some(at)
    }

    /// One match of `atom` at `at`, and where it ends.
    fn once(&mut self, atom: &Atom, at: usize) -> Option<usize> {
        let current = self.text.get(at).copied();
        match atom {
            Atom::Literal(c) => {
                let found = current?;
                let same =
                    found == *c || (self.ignore_case && ascii_lower(found) == ascii_lower(*c));
                same.then_some(at + 1)
            }
            Atom::Set(set) => self.in_set(set, current?).then_some(at + 1),
            Atom::Any => current.map(|_| at + 1),
            Atom::Start => (at == 0).then_some(at),
            Atom::End => (at == self.text.len()).then_some(at),
            Atom::Boundary => {
                let before = at > 0 && self.is_word(at - 1);
                (before != self.is_word(at)).then_some(at)
            }
            Atom::Group(alternatives, capture) => {
                let end = self.alternatives(alternatives, at)?;
                if let Some(index) = capture {
                    self.captures[*index] = Some((at, end));
                }
                Some(end)
            }
            Atom::Ahead(alternatives, negated) => {
                // Captures inside are forgotten.
                let saved = self.captures.clone();
                let found = self.alternatives(alternatives, at).is_some();
                self.captures = saved;
                (found != *negated).then_some(at)
            }
            Atom::Behind(atom, negated) => {
                let found = at > 0 && self.once(atom, at - 1) == Some(at);
                (found != *negated).then_some(at)
            }
        }
    }
}

/// A piece of a scanned text, in bytes: the rule that matched it, or none,
/// and where its captures are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub rule: Option<usize>,
    pub start: usize,
    pub end: usize,
    /// Each capture's bytes, or `None` for one that took no part.
    pub groups: Vec<Option<(usize, usize)>>,
}

/// Cuts `text` into what the rules match and what they do not. At each
/// place the rules are tried in order, and the first that matches anything
/// wins. The scan goes on after its match. Where none matches, one
/// character is passed over. What is passed over in a row is one segment.
pub fn scan(text: &str, rules: &[&Pattern]) -> Vec<Segment> {
    let (points, starts) = decode(text);
    let mut segments = Vec::new();
    let (mut at, mut pending) = (0, 0);
    while at < points.len() {
        let found = rules.iter().enumerate().find_map(|(rule, pattern)| {
            let (end, captures) = pattern.match_at(&points, at)?;
            (end > at).then_some((rule, end, captures))
        });
        let Some((rule, end, captures)) = found else {
            at += 1;
            continue;
        };
        if pending < at {
            segments.push(Segment {
                rule: None,
                start: starts[pending],
                end: starts[at],
                groups: Vec::new(),
            });
        }
        segments.push(Segment {
            rule: Some(rule),
            start: starts[at],
            end: starts[end],
            groups: captures
                .iter()
                .map(|range| range.map(|(start, end)| (starts[start], starts[end])))
                .collect(),
        });
        at = end;
        pending = at;
    }
    if pending < points.len() {
        segments.push(Segment {
            rule: None,
            start: starts[pending],
            end: text.len(),
            groups: Vec::new(),
        });
    }
    segments
}

/// A piece of a replacement: text, the whole match (0) or a capture.
enum Piece {
    Text(String),
    Group(usize),
}

/// Reads a replacement: `%0` for the whole match, `%1` to `%9` for
/// captures, `%%` for a percent sign. It goes byte by byte, as llama.cpp's
/// does.
fn replacement(replace: &str, pattern: &Pattern) -> Result<Vec<Piece>, String> {
    let bytes = replace.as_bytes();
    let mut pieces = Vec::new();
    let mut literal = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at] != b'%' {
            literal.push(bytes[at]);
            at += 1;
            continue;
        }
        let Some(&c) = bytes.get(at + 1) else {
            return Err("invalid TTS norm replacement: dangling '%'".to_string());
        };
        at += 2;
        match c {
            b'%' => literal.push(b'%'),
            b'0'..=b'9' => {
                let group = usize::from(c - b'0');
                if group > pattern.captures() {
                    return Err(format!(
                        "invalid TTS norm replacement: group %{} does not exist",
                        c as char
                    ));
                }
                if !literal.is_empty() {
                    let text = String::from_utf8_lossy(&literal).into_owned();
                    pieces.push(Piece::Text(text));
                    literal.clear();
                }
                pieces.push(Piece::Group(group));
            }
            _ => {
                // The byte alone, as llama.cpp prints it, which is part of
                // a character where it is not ASCII.
                let shown = String::from_utf8_lossy(&[c]).into_owned();
                return Err(format!(
                    "invalid TTS norm replacement: unknown escape '%{shown}'"
                ));
            }
        }
    }
    if !literal.is_empty() {
        pieces.push(Piece::Text(String::from_utf8_lossy(&literal).into_owned()));
    }
    Ok(pieces)
}

/// Replaces every match of `pattern` in `text` with `replace`, matches
/// found as [`scan`] finds them.
pub fn substitute(text: &str, pattern: &Pattern, replace: &str) -> Result<String, String> {
    let pieces = replacement(replace, pattern)?;
    let mut out = String::with_capacity(text.len());
    for segment in scan(text, &[pattern]) {
        if segment.rule.is_none() {
            out.push_str(&text[segment.start..segment.end]);
            continue;
        }
        for piece in &pieces {
            match piece {
                Piece::Text(literal) => out.push_str(literal),
                Piece::Group(0) => out.push_str(&text[segment.start..segment.end]),
                Piece::Group(group) => {
                    if let Some((start, end)) = segment.groups[group - 1] {
                        out.push_str(&text[start..end]);
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The segments of `text` as `[rule:text]`, `-` for what no rule matched.
    fn segments(text: &str, rules: &[(&str, &str)]) -> String {
        let patterns: Vec<Pattern> = rules
            .iter()
            .map(|(_, source)| Pattern::new(source).unwrap())
            .collect();
        let patterns: Vec<&Pattern> = patterns.iter().collect();
        let mut out = String::new();
        for segment in scan(text, &patterns) {
            let rule = segment.rule.map_or("-", |rule| rules[rule].0);
            out.push_str(&format!("[{rule}:{}]", &text[segment.start..segment.end]));
        }
        out
    }

    fn sub(text: &str, pattern: &str, replace: &str) -> String {
        substitute(text, &Pattern::new(pattern).unwrap(), replace).unwrap()
    }

    fn error(pattern: &str) -> String {
        Pattern::new(pattern).unwrap_err()
    }

    /// The cases of llama.cpp's `test_tts_norm_patterns`, in
    /// `tests/test-jinja.cpp`.
    #[test]
    fn llama_cpps_cases() {
        assert_eq!(
            segments("abc 123, x9", &[("num", "%d+"), ("word", "%a+")]),
            "[word:abc][-: ][num:123][-:, ][word:x][num:9]"
        );
        assert_eq!(
            segments(
                "the 3rd of 10 or 4three",
                &[("ordinal", "%d+(?:st|nd|rd|th)%b"), ("number", "%d+")]
            ),
            "[-:the ][ordinal:3rd][-: of ][number:10][-: or ][number:4][-:three]"
        );
        // An alternative that matched is kept, so `(?:a|ab)c` never
        // matches "abc".
        assert_eq!(
            segments("abc ac", &[("match", "(?:a|ab)c")]),
            "[-:abc ][match:ac]"
        );
        assert_eq!(sub("100 20", "%d+0", "X"), "100 20");
        assert_eq!(sub("100 20", "%d+", "X"), "X X");
        assert_eq!(
            sub("123-4 123-45 123-456789", "%d{3}-%d{2,}", "#"),
            "123-4 # #"
        );
        assert_eq!(
            sub("GPT-5 is -5, (-3)", "(?<!%w)-(%d+)", "minus %1"),
            "GPT-5 is minus 5, (minus 3)"
        );
        assert_eq!(
            sub("at 10:30 or 1:234", "(%d%d?):(%d%d)(?!%d)", "%1h%2"),
            "at 10h30 or 1:234"
        );
        assert_eq!(
            sub("up 50%", "(%d+)%%", "%1 percent (%0) 100%%"),
            "up 50 percent (50%) 100%"
        );
        assert_eq!(
            sub(
                &sub("R2D2 café2 4K", "(%a)(%d)", "%1 %2"),
                "(%d)(%a)",
                "%1 %2"
            ),
            "R 2 D 2 café 2 4 K"
        );
        assert_eq!(
            sub("Dr. Who and dr. No, not Mdr.", "(?i)%bdr%.", "doctor"),
            "doctor Who and doctor No, not Mdr."
        );
        assert_eq!(sub("€ 5 & $6!", "[$€£]%s*(%d+)", "<%1>"), "<5> & <6>!");
        assert_eq!(sub("€ 5 & $6!", "[^%w%s]", ""), " 5  6");
        assert_eq!(
            sub("你 好 world 世界", "(%h) +(%h)", "%1%2"),
            "你好 world 世界"
        );
    }

    #[test]
    fn errors_say_what_and_where() {
        for (pattern, message) in [
            ("(a", "expected ')' to close group"),
            ("a)", "unbalanced ')'"),
            ("*a", "nothing to repeat"),
            ("a+?", "multiple quantifiers"),
            ("a{2,1}", "quantifier max is smaller than min"),
            ("%b+", "zero-width assertion cannot be repeated"),
            ("%q", "unknown escape '%q'"),
            ("a]", "unescaped ']'"),
            ("(?<n>a)", "unknown group type"),
            (
                "(?<=ab)c",
                "lookbehind must contain exactly one codepoint matcher",
            ),
            ("[]", "empty set"),
            ("[a", "unterminated set"),
            ("[a-%d]", "character class cannot be used in a range"),
            ("[z-a]", "invalid range in set"),
            ("a{1001}", "repetition count exceeds 1000"),
            ("a(?i)", "(?i) is only allowed at the start"),
            ("%", "dangling '%'"),
        ] {
            let found = error(pattern);
            assert!(found.contains(message), "{pattern}: {found}");
        }
        assert_eq!(
            error("*a"),
            "invalid TTS norm pattern: nothing to repeat at position 0"
        );
        assert_eq!(
            error("ab%q"),
            "invalid TTS norm pattern: unknown escape '%q' at position 3"
        );
        let long = "a".repeat(MAX_PATTERN + 1);
        assert!(error(&long).contains("longer than 4096 bytes"));
        let pattern = Pattern::new("(a)").unwrap();
        let wrong = substitute("a", &pattern, "%2").unwrap_err();
        assert_eq!(
            wrong,
            "invalid TTS norm replacement: group %2 does not exist"
        );
        assert!(substitute("a", &pattern, "%").is_err());
        assert!(
            substitute("a", &pattern, "%x")
                .unwrap_err()
                .contains("unknown escape '%x'")
        );
    }

    #[test]
    fn quantifiers_take_all_and_give_none_back() {
        assert_eq!(segments("aaa", &[("x", "a*a")]), "[-:aaa]");
        assert_eq!(segments("aaa", &[("x", "a{2}")]), "[x:aa][-:a]");
        assert_eq!(segments("aaaa", &[("x", "a{1,3}")]), "[x:aaa][x:a]");
        assert_eq!(segments("abab", &[("x", "(?:ab)+")]), "[x:abab]");
        // A group that matches nothing ends its loop.
        assert_eq!(segments("b", &[("x", "(?:a*)+b")]), "[x:b]");
    }

    #[test]
    fn captures_keep_their_last_repetition() {
        let pattern = Pattern::new("(?:(%d))+").unwrap();
        let (points, _) = decode("123");
        let (end, captures) = pattern.match_at(&points, 0).unwrap();
        assert_eq!((end, captures), (3, vec![Some((2, 3))]));
        // An optional group that did not match took no part.
        let pattern = Pattern::new("%$(%d+)(?:%.(%d%d))?").unwrap();
        let (points, _) = decode("$3");
        let (_, captures) = pattern.match_at(&points, 0).unwrap();
        assert_eq!(captures, vec![Some((1, 2)), None]);
        // Captures inside a lookahead are forgotten.
        let pattern = Pattern::new("a(?=(b))").unwrap();
        let (points, _) = decode("ab");
        assert_eq!(pattern.match_at(&points, 0).unwrap().1, vec![None]);
    }

    #[test]
    fn classes_cover_every_script() {
        assert_eq!(
            segments("été 東京 мир", &[("w", "%a+")]),
            "[w:été][-: ][w:東京][-: ][w:мир]"
        );
        assert_eq!(segments("a×b", &[("w", "%a+")]), "[w:a][-:×][w:b]");
        assert_eq!(segments("x\u{a0}y", &[("s", "%s")]), "[-:x][s:\u{a0}][-:y]");
        assert_eq!(segments("一二", &[("h", "%h")]), "[h:一][h:二]");
        assert_eq!(segments("A1", &[("w", "%W")]), "[-:A1]");
        assert_eq!(segments("ab1", &[("x", "[^%d]+")]), "[x:ab][-:1]");
        assert_eq!(segments("Ab", &[("x", "(?i)[a-b]+")]), "[x:Ab]");
        assert_eq!(segments("word, end", &[("b", "%b")]), "[-:word, end]");
        assert_eq!(segments("cat cats", &[("x", "cat%b")]), "[x:cat][-: cats]");
    }

    #[test]
    fn anchors_see_the_whole_text() {
        assert_eq!(segments("aa", &[("x", "^a")]), "[x:a][-:a]");
        assert_eq!(segments("aa", &[("x", "a$")]), "[-:a][x:a]");
        assert_eq!(segments("", &[("x", "a")]), "");
        assert_eq!(segments("ab", &[]), "[-:ab]");
    }
}
