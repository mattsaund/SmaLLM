//! Splits a template into text, tags and what is in them.
//!
//! White space around tags follows Jinja with `trim_blocks` and
//! `lstrip_blocks` on. A block tag alone on its line takes the whole line
//! with it: the spaces before it and the line end after it. A minus sign
//! inside a tag takes all white space on that side, and a plus sign turns
//! the rules off.

use crate::json::Whole;

/// A piece of a template.
#[derive(Clone, Debug, PartialEq)]
pub enum Token {
    /// Text outside of tags.
    Text(String),
    /// `{{` and `}}`.
    PrintOpen,
    PrintClose,
    /// `{%` and `%}`.
    BlockOpen,
    BlockClose,
    Name(String),
    Str(String),
    Int(Whole),
    Float(f64),
    /// An operator or a bracket.
    Op(&'static str),
}

/// Operators, longer ones first.
const OPERATORS: [&str; 26] = [
    "**", "//", "==", "!=", "<=", ">=", "+", "-", "*", "/", "%", "~", "<", ">", "=", "(", ")", "[",
    "]", "{", "}", ",", ".", ":", "|", ";",
];

struct Lexer<'a> {
    source: &'a str,
    pos: usize,
    tokens: Vec<Token>,
    /// Whether the text at `pos` starts a line.
    line_start: bool,
}

/// Splits `source` into tokens.
pub fn lex(source: &str) -> Result<Vec<Token>, String> {
    let source = source.replace("\r\n", "\n");
    let source = source.strip_suffix('\n').unwrap_or(&source);
    let mut lexer = Lexer {
        source,
        pos: 0,
        tokens: Vec::new(),
        line_start: true,
    };
    lexer.run()?;
    Ok(lexer.tokens)
}

impl Lexer<'_> {
    fn rest(&self) -> &str {
        &self.source[self.pos..]
    }

    fn error(&self, message: &str) -> String {
        let line = 1 + self.source[..self.pos].matches('\n').count();
        format!("line {line}: {message}")
    }

    fn run(&mut self) -> Result<(), String> {
        loop {
            // The next tag, if there is one.
            let rest = self.rest();
            let tag = rest
                .char_indices()
                .filter(|&(_, c)| c == '{')
                .map(|(at, _)| at)
                .find(|&at| matches!(rest.as_bytes().get(at + 1), Some(b'{' | b'%' | b'#')));
            let Some(at) = tag else {
                let text = rest.to_string();
                self.text(text);
                return Ok(());
            };
            let kind = rest.as_bytes()[at + 1];
            let sign = rest.as_bytes().get(at + 2).copied();
            let mut text = &rest[..at];
            match sign {
                Some(b'-') => text = text.trim_end(),
                Some(b'+') => {}
                _ if kind != b'{' => {
                    // Spaces that start the line of a block are its own.
                    let line = text.rfind('\n').map_or(0, |newline| newline + 1);
                    let blank = text[line..].chars().all(char::is_whitespace);
                    if blank && (line > 0 || self.line_start) {
                        text = &text[..line];
                    }
                }
                _ => {}
            }
            let text = text.to_string();
            self.text(text);
            self.pos += at + 2 + usize::from(matches!(sign, Some(b'-' | b'+')));
            match kind {
                b'#' => {
                    let end = self.rest().find("#}");
                    let end = end.ok_or_else(|| self.error("a comment has no end"))?;
                    let sign = self.rest()[..end].bytes().last();
                    self.pos += end + 2;
                    self.after(sign, true);
                }
                b'%' if self.raw()? => {}
                b'%' => {
                    self.tokens.push(Token::BlockOpen);
                    let sign = self.tag("%}")?;
                    self.tokens.push(Token::BlockClose);
                    self.after(sign, true);
                }
                _ => {
                    self.tokens.push(Token::PrintOpen);
                    let sign = self.tag("}}")?;
                    self.tokens.push(Token::PrintClose);
                    self.after(sign, false);
                }
            }
        }
    }

    fn text(&mut self, text: String) {
        if !text.is_empty() {
            self.tokens.push(Token::Text(text));
        }
    }

    /// Skips the white space that belongs to the tag before it.
    fn after(&mut self, sign: Option<u8>, block: bool) {
        let rest = self.rest();
        let skip = match sign {
            Some(b'-') => rest.len() - rest.trim_start().len(),
            Some(b'+') => 0,
            _ => usize::from(block && rest.starts_with('\n')),
        };
        self.line_start = rest[..skip].ends_with('\n');
        self.pos += skip;
    }

    /// Reads `{% raw %}...{% endraw %}` as text. Returns false, with nothing
    /// read, if it is another block.
    fn raw(&mut self) -> Result<bool, String> {
        /// What follows a block tag's name, if `rest` starts with the tag.
        fn closed<'r>(rest: &'r str, name: &str) -> Option<(&'r str, Option<u8>)> {
            let after = rest.trim_start().strip_prefix(name)?.trim_start();
            match after.strip_prefix("%}") {
                Some(after) => Some((after, None)),
                None => Some((after.strip_prefix("-%}")?, Some(b'-'))),
            }
        }
        let Some((body, sign)) = closed(self.rest(), "raw") else {
            return Ok(false);
        };
        self.pos = self.source.len() - body.len();
        self.after(sign, true);
        let rest = self.rest();
        for (at, _) in rest.match_indices("{%") {
            let inside = &rest[at + 2..];
            let stripped = inside.starts_with('-');
            let tag = inside.strip_prefix(['-', '+']).unwrap_or(inside);
            if let Some((after, sign)) = closed(tag, "endraw") {
                let mut text = &rest[..at];
                if stripped {
                    text = text.trim_end();
                }
                let (text, end) = (text.to_string(), self.source.len() - after.len());
                self.text(text);
                self.pos = end;
                self.after(sign, true);
                return Ok(true);
            }
        }
        Err(self.error("a raw block has no end"))
    }

    /// Reads what is inside a tag, up to `close`. Returns the sign before it.
    fn tag(&mut self, close: &str) -> Result<Option<u8>, String> {
        let mut open: Vec<u8> = Vec::new();
        loop {
            let rest = self.rest();
            let trimmed = rest.trim_start();
            self.pos += rest.len() - trimmed.len();
            let rest = self.rest();
            if open.is_empty() {
                for sign in [None, Some(b'-'), Some(b'+')] {
                    let after = match sign {
                        None => Some(rest),
                        Some(sign) => rest.strip_prefix(sign as char),
                    };
                    if after.is_some_and(|after| after.starts_with(close)) {
                        self.pos += usize::from(sign.is_some()) + close.len();
                        return Ok(sign);
                    }
                }
            }
            let Some(first) = rest.chars().next() else {
                return Err(self.error("a tag has no end"));
            };
            if first.is_alphabetic() || first == '_' {
                let end = rest
                    .find(|c: char| !c.is_alphanumeric() && c != '_')
                    .unwrap_or(rest.len());
                self.tokens.push(Token::Name(rest[..end].to_string()));
                self.pos += end;
            } else if first.is_ascii_digit() {
                self.number()?;
            } else if first == '"' || first == '\'' {
                self.string(first)?;
            } else {
                let operator = OPERATORS.iter().find(|op| rest.starts_with(**op));
                let Some(&operator) = operator else {
                    return Err(self.error(&format!("unexpected character '{first}'")));
                };
                match operator {
                    "(" | "[" | "{" => open.push(operator.as_bytes()[0]),
                    ")" | "]" | "}" => {
                        open.pop();
                    }
                    _ => {}
                }
                self.tokens.push(Token::Op(operator));
                self.pos += operator.len();
            }
        }
    }

    fn number(&mut self) -> Result<(), String> {
        let rest = self.rest();
        let digits = |from: usize| {
            let part = &rest[from..];
            from + part
                .find(|c: char| !c.is_ascii_digit() && c != '_')
                .unwrap_or(part.len())
        };
        let mut end = digits(0);
        let mut float = false;
        let digit_at = |at: usize| rest.as_bytes().get(at).is_some_and(u8::is_ascii_digit);
        if rest[end..].starts_with('.') && digit_at(end + 1) {
            end = digits(end + 1);
            float = true;
        }
        if rest[end..].starts_with(['e', 'E']) {
            let sign = usize::from(rest[end + 1..].starts_with(['+', '-']));
            if digit_at(end + 1 + sign) {
                end = digits(end + 1 + sign);
                float = true;
            }
        }
        let text = rest[..end].replace('_', "");
        let bad = |_| self.error("a number is out of range");
        let token = if float {
            Token::Float(text.parse().map_err(|_| self.error("malformed number"))?)
        } else {
            Token::Int(text.parse::<i128>().map_err(bad)?.into())
        };
        self.tokens.push(token);
        self.pos += end;
        Ok(())
    }

    fn string(&mut self, quote: char) -> Result<(), String> {
        let mut text = String::new();
        let rest = self.rest();
        let mut chars = rest.char_indices().skip(1);
        while let Some((at, c)) = chars.next() {
            if c == quote {
                self.pos += at + 1;
                self.tokens.push(Token::Str(text));
                return Ok(());
            }
            if c != '\\' {
                text.push(c);
                continue;
            }
            let Some((_, escape)) = chars.next() else {
                break;
            };
            let mut code = |digits: usize| {
                let hex: String = chars.by_ref().take(digits).map(|(_, c)| c).collect();
                u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32)
            };
            let bad = "a string has a malformed escape";
            match escape {
                'n' => text.push('\n'),
                't' => text.push('\t'),
                'r' => text.push('\r'),
                'b' => text.push('\u{8}'),
                'f' => text.push('\u{c}'),
                '0' => text.push('\0'),
                '\\' | '\'' | '"' => text.push(escape),
                '\n' => {}
                'x' => text.push(code(2).ok_or_else(|| self.error(bad))?),
                'u' => text.push(code(4).ok_or_else(|| self.error(bad))?),
                'U' => text.push(code(8).ok_or_else(|| self.error(bad))?),
                // Python keeps the backslash of an escape it does not know.
                other => text.extend(['\\', other]),
            }
        }
        Err(self.error("a string has no closing quote"))
    }
}
