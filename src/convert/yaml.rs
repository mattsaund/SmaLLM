//! Reads the settings at the top of a model card.
//!
//! The README of a model on Hugging Face begins with some lines of YAML between two
//! lines of dashes. They say what the model is called, which license it has and what it
//! was made of. This reads the parts of YAML that those are written in: texts with and
//! without quotes, lists, maps and blocks of text. All values are texts, also what other
//! programs take for a number. An entry that nobody asks for can hold anything.

use crate::json::Json;

/// The settings of a model card.
#[derive(Default)]
pub struct Card {
    /// The lines, without comments and empty lines at their ends.
    entries: Vec<(String, Vec<String>)>,
}

impl Card {
    /// Reads those of a whole README. Without any it has no entries.
    pub fn new(readme: &str) -> Card {
        let mut lines = readme.lines();
        let mut card = Card::default();
        if lines.next() != Some("---") {
            return card;
        }
        for line in lines.take_while(|line| *line != "---") {
            let line = line.replace('\t', "  ");
            let is_inside = line.starts_with([' ', '-', '#']) || line.trim().is_empty();
            match (is_inside, split_key(&line)) {
                (false, Some((key, rest))) => {
                    card.entries.push((key, vec![rest.to_string()]));
                }
                _ => {
                    if let Some((_, lines)) = card.entries.last_mut() {
                        lines.push(line);
                    }
                }
            }
        }
        card
    }

    /// Whether there is an entry for `key`, also one that says nothing.
    pub fn has(&self, key: &str) -> bool {
        self.entries.iter().any(|(name, _)| name == key)
    }

    /// What the entry for `key` says. The last one counts if there are several.
    pub fn get(&self, key: &str) -> Option<Json> {
        let (_, lines) = self.entries.iter().rev().find(|(name, _)| name == key)?;
        let lines: Vec<&str> = lines.iter().map(|line| &line[..]).collect();
        Some(value(lines[0], &lines[1..], 0)).filter(|value| !matches!(value, Json::Null))
    }
}

/// How many spaces a line begins with.
fn indent(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

/// Whether a line says something.
fn says_something(line: &str) -> bool {
    let line = line.trim_start();
    !line.is_empty() && !line.starts_with('#')
}

/// The key of an entry and what follows the colon. A key may be between quotes.
fn split_key(line: &str) -> Option<(String, &str)> {
    let line = line.trim_start();
    if let Some(quote @ ('"' | '\'')) = line.chars().next() {
        let (key, rest) = quoted(line, quote);
        let rest = rest.trim_start().strip_prefix(':')?;
        return Some((key, rest));
    }
    if line.starts_with(['[', '{', '#', '&', '*', '!', '|', '>', '%', '@', '`']) {
        return None;
    }
    let at = line
        .match_indices(':')
        .map(|(at, _)| at)
        .find(|at| line[at + 1..].is_empty() || line[at + 1..].starts_with(' '))?;
    Some((line[..at].trim_end().to_string(), &line[at + 1..]))
}

/// How many values may be inside of each other. A card has two or three. What is further
/// inside than this does not count.
const MAX_LEVEL: usize = 64;

/// A value that begins with `first`, the rest of the line of its key, and goes on with
/// `more`, which are further inside. It is inside of `level` others.
fn value(first: &str, more: &[&str], level: usize) -> Json {
    let first = first.trim();
    match first.chars().next() {
        Some('|' | '>') => Json::String(block(first, more)),
        Some('[' | '{') => {
            let all = joined(first, more);
            flow(&mut &all[..], level)
        }
        Some(quote @ ('"' | '\'')) => Json::String(quoted(&joined(first, more), quote).0),
        Some('#') | None => nested(more, level + 1),
        Some(_) => plain(&joined(first, more)),
    }
}

/// The value in lines of its own: a list, a map, or a text.
fn nested(lines: &[&str], level: usize) -> Json {
    let start = lines.iter().position(|line| says_something(line));
    let Some(start) = start.filter(|_| level < MAX_LEVEL) else {
        return Json::Null;
    };
    let lines = &lines[start..];
    let depth = indent(lines[0]);
    let text = &lines[0][depth..];
    let is_item = |line: &str| {
        let is_here = says_something(line) && indent(line) == depth;
        is_here && (line[depth..].starts_with("- ") || line[depth..].trim_end() == "-")
    };
    // The lines of each entry end before the next one that is as far to the left.
    let entries = |starts: &dyn Fn(&str) -> bool| {
        let mut entries: Vec<Vec<&str>> = Vec::new();
        for line in lines {
            match entries.last_mut() {
                Some(entry) if !starts(line) => entry.push(line),
                _ => entries.push(vec![line]),
            }
        }
        entries
    };
    if is_item(lines[0]) {
        let items = entries(&is_item).into_iter();
        return Json::Array(items.map(|lines| item(depth, &lines, level)).collect());
    }
    if split_key(text).is_none() {
        return value(text, &lines[1..], level);
    }
    let is_entry = |line: &str| says_something(line) && indent(line) <= depth && !is_item(line);
    let member = |lines: Vec<&str>| {
        let (key, rest) = split_key(lines[0])?;
        Some((key, value(rest, &lines[1..], level)))
    };
    Json::Object(entries(&is_entry).into_iter().filter_map(member).collect())
}

/// An item of a list, whose dash is `depth` spaces in.
fn item(depth: usize, lines: &[&str], level: usize) -> Json {
    let first = &lines[0][depth + 1..];
    if split_key(first).is_none() {
        return value(first, &lines[1..], level);
    }
    // A map that begins right after the dash. Its other lines are below this one.
    let first = format!("{}{first}", " ".repeat(depth + 1));
    let mut lines = lines.to_vec();
    lines[0] = &first;
    nested(&lines, level + 1)
}

/// The lines of a value as one, as a text without quotes goes on in the next line.
fn joined(first: &str, more: &[&str]) -> String {
    let mut all = first.to_string();
    for line in more.iter().map(|line| line.trim()) {
        if !line.is_empty() {
            all.push(' ');
            all.push_str(line);
        }
    }
    all
}

/// A text without quotes, up to a comment.
fn plain(text: &str) -> Json {
    let text = text.split_once(" #").map_or(text, |(text, _)| text).trim();
    match text {
        "" | "~" | "null" | "Null" | "NULL" => Json::Null,
        text => Json::string(text),
    }
}

/// The text between the quotes at the start of `text`, and what follows them.
fn quoted(text: &str, quote: char) -> (String, &str) {
    let mut out = String::new();
    let mut letters = text.char_indices().skip(1).peekable();
    while let Some((at, letter)) = letters.next() {
        match letter {
            // Two quotes are one that belongs to the text.
            '\'' if quote == '\'' && letters.peek().is_some_and(|(_, next)| *next == '\'') => {
                letters.next();
                out.push('\'');
            }
            letter if letter == quote => return (out, &text[at + letter.len_utf8()..]),
            '\\' if quote == '"' => {
                let Some((_, letter)) = letters.next() else {
                    break;
                };
                let digits = match letter {
                    'x' => 2,
                    'u' => 4,
                    'U' => 8,
                    _ => 0,
                };
                let code = (0..digits).try_fold(0, |code, _| {
                    Some(code << 4 | letters.next()?.1.to_digit(16)?)
                });
                out.push(match letter {
                    'n' => '\n',
                    't' => '\t',
                    'r' => '\r',
                    '0' => '\0',
                    'x' | 'u' | 'U' => code.and_then(char::from_u32).unwrap_or('\u{fffd}'),
                    letter => letter,
                });
            }
            letter => out.push(letter),
        }
    }
    (out, "")
}

/// A list or a map in brackets.
fn flow(text: &mut &str, level: usize) -> Json {
    *text = text.trim_start();
    if level >= MAX_LEVEL {
        *text = "";
    }
    match text.chars().next() {
        Some(open @ ('[' | '{')) => {
            *text = &text[1..];
            let (mut items, mut members) = (Vec::new(), Vec::new());
            loop {
                *text = text.trim_start_matches([' ', ',']);
                if text.is_empty() {
                    break;
                }
                if let Some(rest) = text.strip_prefix([']', '}']) {
                    *text = rest;
                    break;
                }
                let value = flow(text, level + 1);
                *text = text.trim_start();
                match (text.strip_prefix(':'), value) {
                    (Some(rest), Json::String(key)) => {
                        *text = rest;
                        members.push((key, flow(text, level + 1)));
                    }
                    (_, value) => items.push(value),
                }
            }
            match open {
                '[' => Json::Array(items),
                _ => Json::Object(members),
            }
        }
        Some(quote @ ('"' | '\'')) => {
            let (value, rest) = quoted(text, quote);
            *text = rest;
            Json::String(value)
        }
        _ => {
            // A colon only ends a key if a space follows.
            let ends = |at: &usize| {
                let rest = &text[*at..];
                rest.starts_with([',', ']', '}', '[', '{']) || rest.starts_with(": ") || rest == ":"
            };
            let mut places = text.char_indices().map(|(at, _)| at);
            let at = places.find(ends).unwrap_or(text.len());
            let (value, rest) = text.split_at(at);
            // It always goes on, whatever is there.
            *text = match at {
                0 => rest.get(1..).unwrap_or(""),
                _ => rest,
            };
            plain(value)
        }
    }
}

/// A text in lines of its own, after `|` or `>`.
fn block(head: &str, lines: &[&str]) -> String {
    let depth = lines.iter().find(|line| !line.trim().is_empty());
    let depth = depth.map_or(0, |line| indent(line));
    let mut out = String::new();
    // With `>` a line goes on in the next one, unless an empty line is between them.
    let folds = head.starts_with('>');
    for line in lines {
        let line = line.get(depth.min(indent(line))..).unwrap_or("").trim_end();
        if folds && !line.is_empty() && out.ends_with(|letter: char| letter != '\n') {
            out.push(' ');
        }
        out.push_str(line);
        if !folds || line.is_empty() {
            out.push('\n');
        }
    }
    let end = if head.contains('-') { "" } else { "\n" };
    if !head.contains('+') {
        out.truncate(out.trim_end_matches('\n').len());
        if !out.is_empty() {
            out.push_str(end);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the card with these lines says about `key`, as JSON.
    fn read(lines: &str, key: &str) -> Option<String> {
        let card = Card::new(&format!("---\n{lines}\n---\n# A model\nkey: no setting\n"));
        card.get(key).map(|value| value.to_text())
    }

    #[test]
    fn values_have_many_forms() {
        for (lines, expected) in [
            ("key: apache-2.0", r#""apache-2.0""#),
            ("key: \"a: b\" # so", r#""a: b""#),
            ("key: 'it''s'", r#""it's""#),
            ("key: no # not a truth value", r#""no""#),
            ("key: https://a.b/c#d", r#""https://a.b/c#d""#),
            ("key: \"\\u00e9\\n\"", "\"\u{e9}\\n\""),
            ("key:\n- en\n- no\n- 'fr'", r#"["en","no","fr"]"#),
            ("key:\n  - en\n\n  # one more\n  - de", r#"["en","de"]"#),
            ("key: [en, \"d,e\", {a: b}]", r#"["en","d,e",{"a":"b"}]"#),
            ("key:\n  [en,\n  de]", r#"["en","de"]"#),
            ("key: one\n  two", r#""one two""#),
            ("key: |\n  one\n    two\n\n", r#""one\n  two\n""#),
            ("key: >-\n  one\n  two\n\n  three\n", r#""one two\nthree""#),
            (
                "key:\n- name: a\n  url: b\n- name: c",
                r#"[{"name":"a","url":"b"},{"name":"c"}]"#,
            ),
            ("key:\n  a: b\n  c:\n  - d", r#"{"a":"b","c":["d"]}"#),
        ] {
            assert_eq!(read(lines, "key").as_deref(), Some(expected), "{lines}");
        }
    }

    #[test]
    fn entries_end_where_others_begin() {
        let lines = "widget:\n- text: |\n    key: not this\n  [odd: {\nkey: this\nempty:\nlast: x";
        assert_eq!(read(lines, "key").as_deref(), Some(r#""this""#));
        assert_eq!(read(lines, "last").as_deref(), Some(r#""x""#));
        assert_eq!(read(lines, "empty"), None);
        assert!(Card::new(&format!("---\n{lines}\n---\n")).has("empty"));
        assert_eq!(Card::new("# No settings\nkey: x").get("key"), None);
        assert_eq!(Card::new("").get("key"), None);
    }

    /// A card comes from anywhere, and nothing in it ends the program.
    #[test]
    fn values_inside_of_each_other_without_end_do_no_harm() {
        let below = |line: &str| -> String {
            let lines = (0..1500).map(|depth| format!("{}{line}\n", " ".repeat(depth)));
            lines.collect()
        };
        for deep in [
            "[".repeat(200_000),
            "{a: ".repeat(200_000),
            "[{a: ".repeat(200_000),
            format!("\n{}", "- ".repeat(200_000)),
            format!("\n{}", "- a: ".repeat(100_000)),
            format!("\n{}", below("a:")),
            format!("\n{}", below("- a:")),
            format!("\n{}", below("-")),
        ] {
            let lines = format!("key: {deep}\nlast: x");
            read(&lines, "key");
            assert_eq!(read(&lines, "last").as_deref(), Some(r#""x""#));
        }
    }
}
