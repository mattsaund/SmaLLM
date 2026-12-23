//! Reads GBNF, llama.cpp's notation for grammars: rules of the form
//! `name ::= alternatives`, with `"literals"`, `[character classes]`, `.`
//! for any character, tokens by number or name (`<[1000,1005-1010]>`,
//! `<think>`, and `!<think>` for any other), groups, the operators
//! `* + ? {m,n}` and names of other rules.

use super::{MAX_REPEAT, Node, Rules, TokenSet, complement, merged};
use crate::error::{Error, Result};

/// Reads the rules of a grammar.
pub(super) fn rules(text: &str) -> Result<Rules> {
    Parser {
        text: text.as_bytes(),
        pos: 0,
    }
    .rules()
}

struct Parser<'a> {
    text: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    /// The error for what went wrong here, with the line.
    fn error(&self, message: &str) -> Error {
        let line = 1 + self.text[..self.pos.min(self.text.len())]
            .iter()
            .filter(|&&byte| byte == b'\n')
            .count();
        Error::invalid(format!("grammar, line {line}: {message}"))
    }

    fn peek(&self) -> Option<u8> {
        self.text.get(self.pos).copied()
    }

    /// Takes `byte` if it is next.
    fn take(&mut self, byte: u8) -> bool {
        let found = self.peek() == Some(byte);
        self.pos += usize::from(found);
        found
    }

    /// Skips spaces and comments, and line ends too where `lines` is set.
    fn skip(&mut self, lines: bool) {
        while let Some(byte) = self.peek() {
            match byte {
                b' ' | b'\t' => self.pos += 1,
                b'\r' | b'\n' if lines => self.pos += 1,
                b'#' => {
                    while self.peek().is_some_and(|byte| byte != b'\n') {
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
    }

    /// Every rule of the text.
    fn rules(mut self) -> Result<Rules> {
        let mut rules: Rules = Vec::new();
        loop {
            self.skip(true);
            if self.pos >= self.text.len() {
                break;
            }
            let name = self.name()?;
            self.skip(false);
            if self.pos + 3 > self.text.len() || &self.text[self.pos..self.pos + 3] != b"::=" {
                return Err(self.error(&format!("expected \"::=\" after the name {name}")));
            }
            self.pos += 3;
            self.skip(true);
            let node = self.choice(0)?;
            self.skip(false);
            match self.peek() {
                None | Some(b'\n' | b'\r') => {}
                Some(_) => return Err(self.error("expected a new line or the end of the grammar")),
            }
            if rules.iter().any(|(known, _)| *known == name) {
                return Err(self.error(&format!("the rule {name} is defined twice")));
            }
            rules.push((name, node));
        }
        Ok(rules)
    }

    fn name(&mut self) -> Result<String> {
        let start = self.pos;
        while self
            .peek()
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            self.pos += 1;
        }
        if start == self.pos {
            return Err(self.error("expected a rule name"));
        }
        Ok(String::from_utf8_lossy(&self.text[start..self.pos]).into_owned())
    }

    /// Alternatives, `depth` parentheses deep. Line ends are allowed inside
    /// parentheses and after `|`.
    fn choice(&mut self, depth: usize) -> Result<Node> {
        if depth > 200 {
            return Err(self.error("the parentheses are nested too deep"));
        }
        let mut alternatives = vec![self.sequence(depth)?];
        while self.take(b'|') {
            self.skip(true);
            alternatives.push(self.sequence(depth)?);
        }
        Ok(match alternatives.len() {
            1 => alternatives.remove(0),
            _ => Node::Choice(alternatives),
        })
    }

    fn sequence(&mut self, depth: usize) -> Result<Node> {
        let mut items = Vec::new();
        loop {
            self.skip(depth > 0);
            let Some(byte) = self.peek() else {
                break;
            };
            let node = match byte {
                b'"' => Node::Literal(self.literal()?),
                b'[' => Node::Class(self.class()?),
                b'.' => {
                    self.pos += 1;
                    Node::Class(vec![(0, char::MAX as u32)])
                }
                b'(' => {
                    self.pos += 1;
                    self.skip(true);
                    let node = self.choice(depth + 1)?;
                    self.skip(true);
                    if !self.take(b')') {
                        return Err(self.error("expected \")\""));
                    }
                    node
                }
                byte if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_') => {
                    Node::Rule(self.name()?)
                }
                b'<' | b'!' => Node::Tokens(self.tokens()?),
                _ => break,
            };
            items.push(self.repeated(node)?);
        }
        Ok(Node::Sequence(items))
    }

    /// `<text>` for the token with that text, brackets and all, or
    /// `<[numbers and ranges]>`. A `!` before either stands for every other
    /// token.
    fn tokens(&mut self) -> Result<TokenSet> {
        let not = self.take(b'!');
        let start = self.pos;
        if !self.take(b'<') {
            return Err(self.error("expected a token after \"!\", such as <think>"));
        }
        let mut set = TokenSet {
            name: None,
            ids: Vec::new(),
            not,
        };
        if self.take(b'[') {
            loop {
                let Some(low) = self.number()? else {
                    return Err(self.error("expected the number of a token"));
                };
                let high = match self.take(b'-') {
                    true => self.number()?.unwrap_or(0),
                    false => low,
                };
                if high < low {
                    return Err(self.error("a range of tokens runs backwards"));
                }
                set.ids.push((low, high));
                if !self.take(b',') {
                    break;
                }
            }
            if !(self.take(b']') && self.take(b'>')) {
                return Err(self.error("expected \"]>\" after the numbers of tokens"));
            }
            return Ok(set);
        }
        let rest = &self.text[start..];
        let Some(end) = rest.iter().position(|&byte| byte == b'>') else {
            return Err(self.error("a token has no closing \">\""));
        };
        self.pos = start + end + 1;
        set.name = Some(String::from_utf8_lossy(&rest[..=end]).into_owned());
        Ok(set)
    }

    /// `node`, repeated if an operator follows it.
    fn repeated(&mut self, mut node: Node) -> Result<Node> {
        loop {
            let range = match self.peek() {
                Some(b'*') => (0, None),
                Some(b'+') => (1, None),
                Some(b'?') => (0, Some(1)),
                Some(b'{') => {
                    self.pos += 1;
                    self.skip(false);
                    let min = self.number()?;
                    self.skip(false);
                    let range = if self.take(b',') {
                        self.skip(false);
                        let max = match self.peek() {
                            Some(byte) if byte.is_ascii_digit() => {
                                Some(self.number()?.unwrap_or(0))
                            }
                            _ => None,
                        };
                        (min.unwrap_or(0), max)
                    } else {
                        let Some(min) = min else {
                            return Err(self.error("expected a number of repeats"));
                        };
                        (min, Some(min))
                    };
                    self.skip(false);
                    if self.peek() != Some(b'}') {
                        return Err(self.error("expected \"}\""));
                    }
                    range
                }
                _ => return Ok(node),
            };
            self.pos += 1;
            let (min, max) = range;
            if max.is_some_and(|max| max < min) || min.max(max.unwrap_or(0)) > MAX_REPEAT {
                return Err(self.error(&format!("repeats go up to {MAX_REPEAT}, in order")));
            }
            node = Node::Repeat(Box::new(node), min, max);
        }
    }

    fn number(&mut self) -> Result<Option<u32>> {
        let start = self.pos;
        let mut value: u32 = 0;
        while let Some(byte) = self.peek().filter(u8::is_ascii_digit) {
            value = value
                .saturating_mul(10)
                .saturating_add(u32::from(byte - b'0'));
            self.pos += 1;
        }
        Ok((self.pos > start).then_some(value))
    }

    fn literal(&mut self) -> Result<String> {
        self.pos += 1;
        let mut text = String::new();
        loop {
            match self.peek() {
                None => return Err(self.error("a literal has no closing quote")),
                Some(b'"') => {
                    self.pos += 1;
                    return Ok(text);
                }
                _ => {
                    let c = self.character(b'"')?;
                    text.push(
                        char::from_u32(c)
                            .ok_or_else(|| self.error("a literal holds an invalid character"))?,
                    );
                }
            }
        }
    }

    /// One character, or what an escape stands for. `close` is the byte that
    /// ends what it is in.
    fn character(&mut self, close: u8) -> Result<u32> {
        let rest = std::str::from_utf8(&self.text[self.pos..])
            .map_err(|_| self.error("the text is not UTF-8"))?;
        let mut chars = rest.chars();
        let first = chars
            .next()
            .ok_or_else(|| self.error("unexpected end of the grammar"))?;
        self.pos += first.len_utf8();
        if first != '\\' {
            return Ok(first as u32);
        }
        let escape = chars
            .next()
            .ok_or_else(|| self.error("an escape has no character"))?;
        self.pos += escape.len_utf8();
        Ok(match escape {
            'n' => 0x0a,
            'r' => 0x0d,
            't' => 0x09,
            'x' => self.hexadecimal(2)?,
            'u' => self.hexadecimal(4)?,
            'U' => self.hexadecimal(8)?,
            '\\' | '[' | ']' | '-' | '^' | '"' => escape as u32,
            c if c as u32 == u32::from(close) => c as u32,
            _ => return Err(self.error(&format!("unknown escape \\{escape}"))),
        })
    }

    fn hexadecimal(&mut self, digits: usize) -> Result<u32> {
        let end = self.pos + digits;
        let value = self
            .text
            .get(self.pos..end)
            .and_then(|digits| std::str::from_utf8(digits).ok())
            .and_then(|digits| u32::from_str_radix(digits, 16).ok())
            .ok_or_else(|| self.error("an escape needs hexadecimal digits"))?;
        self.pos = end;
        Ok(value)
    }

    /// `[...]`, as sorted ranges of characters.
    fn class(&mut self) -> Result<Vec<(u32, u32)>> {
        self.pos += 1;
        let negated = self.take(b'^');
        let mut ranges = Vec::new();
        loop {
            match self.peek() {
                None => return Err(self.error("a character class has no closing bracket")),
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    let low = self.character(b']')?;
                    let mut high = low;
                    // A dash makes a range, unless it is last.
                    if self.peek() == Some(b'-') && self.text.get(self.pos + 1) != Some(&b']') {
                        self.pos += 1;
                        high = self.character(b']')?;
                    }
                    if high < low {
                        return Err(self.error("a character range runs backwards"));
                    }
                    ranges.push((low, high));
                }
            }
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
