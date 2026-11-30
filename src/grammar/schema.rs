//! Turns a JSON schema into the grammar of the documents it describes.
//!
//! What is followed: `type` (one or several), `properties`, `required`,
//! `additionalProperties`, `items`, `prefixItems`, `minItems`, `maxItems`,
//! `enum`, `const`, `anyOf`, `oneOf`, `allOf`, `$ref` within the document,
//! `nullable`, the length, `pattern` and `format` of strings, and the limits
//! of integers. Keywords that only narrow things further are ignored, as
//! llama.cpp ignores them.
//!
//! Properties are written in the schema's order. A property that the schema
//! does not name may follow only where `additionalProperties` asks for it.
//!
//! White space is allowed where people put it, after brackets, commas and
//! colons and before closing brackets, and at most one line break with its
//! indentation at a time. A model cannot pad a document without end, and a
//! document ends with its last bracket.

use std::collections::HashSet;

use super::{MAX_REPEAT, Node, Rules, complement, gbnf, merged};
use crate::error::{Error, Result};
use crate::json::Json;

/// The rules that a schema's own rules build on.
const PRIMITIVES: &str = r#"
ws ::= (" " | "\n" [ \t]{0,32})?
value ::= object | array | string | number | boolean | null
object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)* ws)? "}"
array ::= "[" ws (value ("," ws value)* ws)? "]"
string ::= "\"" char* "\""
char ::= [^"\\\x7F\x00-\x1F] | escape
escape ::= "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
number ::= integer ("." [0-9]{1,16})? ([eE] [-+]? [0-9]{1,3})?
integer ::= "-"? ("0" | [1-9] [0-9]{0,15})
boolean ::= "true" | "false"
null ::= "null"
"#;

/// The most digits of an integer without an upper limit.
const MAX_DIGITS: usize = 16;

/// The rules of a schema, the rule `root` among them. `spaced` lets a space
/// come before the document.
pub(super) fn rules(schema: &Json, spaced: bool) -> Result<Rules> {
    let mut converter = Converter {
        document: schema,
        rules: gbnf::rules(PRIMITIVES)?,
        known: HashSet::new(),
    };
    // A schema that says nothing asks for any object, as in llama.cpp. One
    // further in stands for any value.
    let root = match schema {
        Json::Object(members) if members.is_empty() => rule("object"),
        _ => converter.node(schema, 0)?,
    };
    let root = match spaced {
        true => Node::Sequence(vec![optional(literal(" ")), root]),
        false => root,
    };
    converter.rules.push(("root".to_string(), root));
    Ok(converter.rules)
}

/// A schema that cannot be followed.
fn unsupported(what: &str) -> Error {
    Error::invalid(format!("JSON schema: {what}"))
}

fn rule(name: &str) -> Node {
    Node::Rule(name.to_string())
}

fn literal(text: &str) -> Node {
    Node::Literal(text.to_string())
}

fn repeat(node: Node, min: u32, max: Option<u32>) -> Node {
    Node::Repeat(Box::new(node), min, max)
}

fn optional(node: Node) -> Node {
    repeat(node, 0, Some(1))
}

/// Nothing at all.
fn empty() -> Node {
    Node::Sequence(Vec::new())
}

/// A JSON value spelled out, without extra white space.
fn spelled(value: &Json) -> Node {
    Node::Literal(value.to_text())
}

struct Converter<'a> {
    /// The whole schema, which references point into.
    document: &'a Json,
    rules: Rules,
    /// The references that have a rule, or are about to have one.
    known: HashSet<String>,
}

impl<'a> Converter<'a> {
    /// The values that `schema` describes, `depth` schemas deep.
    fn node(&mut self, schema: &'a Json, depth: usize) -> Result<Node> {
        if depth > 64 {
            return Err(unsupported("it is nested too deep"));
        }
        match schema {
            Json::Bool(true) => return Ok(rule("value")),
            Json::Object(_) => {}
            _ => return Err(unsupported("a schema is an object or true")),
        }
        let node = self.value(schema, depth)?;
        if schema.get("nullable").and_then(Json::as_bool) == Some(true) {
            return Ok(Node::Choice(vec![node, rule("null")]));
        }
        Ok(node)
    }

    fn value(&mut self, schema: &'a Json, depth: usize) -> Result<Node> {
        if let Some(target) = schema.get("$ref") {
            let target = target
                .as_str()
                .ok_or_else(|| unsupported("a $ref is not text"))?;
            return self.reference(target, depth);
        }
        // An object's own properties tell more than the choices next to
        // them, which often only say which properties are required.
        let has_properties = matches!(schema.get("properties"), Some(Json::Object(_)));
        for key in ["anyOf", "oneOf"] {
            let choices = schema.get(key).and_then(Json::as_array);
            let Some(choices) = choices.filter(|_| !has_properties) else {
                continue;
            };
            if choices.is_empty() {
                return Err(unsupported(&format!("{key} has no choices")));
            }
            let nodes = choices
                .iter()
                .map(|choice| self.node(choice, depth + 1))
                .collect::<Result<Vec<_>>>()?;
            return Ok(Node::Choice(nodes));
        }
        // One part is the usual way to hang a description on a reference.
        // The parts of a larger one are objects to be joined.
        if let Some([part]) = schema.get("allOf").and_then(Json::as_array) {
            if !has_properties {
                return self.node(part, depth + 1);
            }
        }
        if let Some(value) = schema.get("const") {
            return Ok(spelled(value));
        }
        if let Some(values) = schema.get("enum").and_then(Json::as_array) {
            if values.is_empty() {
                return Err(unsupported("enum has no values"));
            }
            return Ok(Node::Choice(values.iter().map(spelled).collect()));
        }
        match schema.get("type") {
            Some(Json::Array(types)) => {
                let mut nodes = Vec::new();
                for name in types {
                    let name = name
                        .as_str()
                        .ok_or_else(|| unsupported("a type is not text"))?;
                    nodes.push(self.typed(schema, name, depth)?);
                }
                Ok(Node::Choice(nodes))
            }
            Some(Json::String(name)) => self.typed(schema, name, depth),
            Some(_) => Err(unsupported("a type is not text")),
            // Without a type, the keywords tell.
            None if has_properties
                || schema.get("additionalProperties").is_some()
                || schema.get("allOf").is_some() =>
            {
                self.object(schema, depth)
            }
            None if schema.get("items").is_some() || schema.get("prefixItems").is_some() => {
                self.array(schema, depth)
            }
            None if ["pattern", "format", "minLength", "maxLength"]
                .iter()
                .any(|key| schema.get(key).is_some()) =>
            {
                self.string(schema)
            }
            None if ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"]
                .iter()
                .any(|key| schema.get(key).is_some()) =>
            {
                Ok(rule("number"))
            }
            None => Ok(rule("value")),
        }
    }

    /// The values of the type `name`.
    fn typed(&mut self, schema: &'a Json, name: &str, depth: usize) -> Result<Node> {
        match name {
            "object" => self.object(schema, depth),
            "array" => self.array(schema, depth),
            "string" => self.string(schema),
            "integer" => integer(schema),
            "number" | "boolean" | "null" => Ok(rule(name)),
            _ => Err(unsupported(&format!("the type {name} is unknown"))),
        }
    }

    /// The rule of the schema that `target` points to, made the first time.
    /// A schema that refers to itself refers to its rule.
    fn reference(&mut self, target: &str, depth: usize) -> Result<Node> {
        let name = format!("ref {target}");
        if self.known.insert(target.to_string()) {
            let schema = self.resolve(target)?;
            let node = self.node(schema, depth + 1)?;
            self.rules.push((name.clone(), node));
        }
        Ok(Node::Rule(name))
    }

    /// What `target`, such as `#/$defs/name`, points to.
    fn resolve(&self, target: &str) -> Result<&'a Json> {
        let missing = || unsupported(&format!("$ref {target} points to nothing in it"));
        let path = target.strip_prefix('#').ok_or_else(missing)?;
        let mut at = self.document;
        for part in path.split('/').skip(1) {
            let part = part.replace("~1", "/").replace("~0", "~");
            at = match at {
                Json::Array(items) => part
                    .parse::<usize>()
                    .ok()
                    .and_then(|index| items.get(index)),
                other => other.get(&part),
            }
            .ok_or_else(missing)?;
        }
        Ok(at)
    }

    /// Objects. `allOf` adds the properties of its parts.
    fn object(&mut self, schema: &'a Json, depth: usize) -> Result<Node> {
        let mut members = Members::default();
        self.gather(schema, &mut members, depth)?;
        if members.properties.is_empty() && members.additional.is_none() {
            // `false` with no properties is the empty object.
            return Ok(if members.closed {
                literal("{}")
            } else {
                rule("object")
            });
        }

        // Every member after the first has a comma in front. The rules are
        // made from the last property back. Each comes in two forms, for
        // whether anything was written before it.
        let others = match members.additional {
            Some(other) => {
                let names: Vec<String> = members
                    .properties
                    .iter()
                    .map(|(name, _)| Json::string(name.as_str()).to_text())
                    .collect();
                let name = other_names(&names);
                let value = self.node(other, depth + 1)?;
                let member = self.add(Node::Sequence(vec![name, literal(":"), rule("ws"), value]));
                Some(member)
            }
            None => None,
        };
        // What is left after the last property: white space before the
        // closing bracket, if anything was written.
        let (mut first, mut later) = match &others {
            Some(member) => {
                let next = Node::Sequence(vec![literal(","), rule("ws"), rule(member)]);
                let rest = self.add(Node::Sequence(vec![repeat(next, 0, None), rule("ws")]));
                (
                    optional(Node::Sequence(vec![rule(member), rule(&rest)])),
                    rule(&rest),
                )
            }
            None => (empty(), rule("ws")),
        };
        for (name, value) in members.properties.iter().rev() {
            let required = members.required.contains(name.as_str());
            let value = self.node(value, depth + 1)?;
            let key = Json::string(name.as_str()).to_text() + ":";
            let rest = self.add(later);
            // The member and everything after it.
            let written = self.add(Node::Sequence(vec![
                literal(&key),
                rule("ws"),
                value,
                rule(&rest),
            ]));
            let after_comma = Node::Sequence(vec![literal(","), rule("ws"), rule(&written)]);
            (first, later) = if required {
                (rule(&written), after_comma)
            } else {
                let without = self.add(first);
                (
                    Node::Choice(vec![rule(&written), rule(&without)]),
                    Node::Choice(vec![after_comma, rule(&rest)]),
                )
            };
        }
        Ok(Node::Sequence(vec![
            literal("{"),
            rule("ws"),
            first,
            literal("}"),
        ]))
    }

    /// Collects the members that `schema` and its parts allow.
    fn gather(&self, schema: &'a Json, members: &mut Members<'a>, depth: usize) -> Result<()> {
        if depth > 64 {
            return Err(unsupported("it is nested too deep"));
        }
        if let Some(Json::Object(properties)) = schema.get("properties") {
            for (name, value) in properties {
                match members
                    .properties
                    .iter_mut()
                    .find(|(known, _)| *known == name)
                {
                    Some(known) => known.1 = value,
                    None => members.properties.push((name, value)),
                }
            }
        }
        if let Some(names) = schema.get("required").and_then(Json::as_array) {
            members
                .required
                .extend(names.iter().filter_map(Json::as_str));
        }
        match schema.get("additionalProperties") {
            Some(Json::Bool(false)) => members.closed = true,
            Some(other @ (Json::Bool(true) | Json::Object(_))) => members.additional = Some(other),
            _ => {}
        }
        for part in schema.get("allOf").and_then(Json::as_array).unwrap_or(&[]) {
            let part = match part.get("$ref").and_then(Json::as_str) {
                Some(target) => self.resolve(target)?,
                None => part,
            };
            self.gather(part, members, depth + 1)?;
        }
        Ok(())
    }

    /// Arrays.
    fn array(&mut self, schema: &'a Json, depth: usize) -> Result<Node> {
        let limit = |key: &str| schema.get(key).and_then(Json::as_usize);
        let min = limit("minItems").unwrap_or(0);
        let max = limit("maxItems");
        if max.is_some_and(|max| max < min) {
            return Err(unsupported("maxItems is below minItems"));
        }
        let listed = schema
            .get("prefixItems")
            .or(schema.get("items"))
            .and_then(Json::as_array);
        let items = match listed {
            // A list of schemas is one for each place.
            Some(listed) => {
                let mut items = Vec::new();
                for (index, item) in listed.iter().enumerate() {
                    if index > 0 {
                        items.extend([literal(","), rule("ws")]);
                    }
                    items.push(self.node(item, depth + 1)?);
                }
                items.push(rule("ws"));
                Node::Sequence(items)
            }
            None => {
                if max == Some(0) {
                    return Ok(literal("[]"));
                }
                let item = match schema.get("items") {
                    Some(item) => self.node(item, depth + 1)?,
                    None => rule("value"),
                };
                let item = self.add(item);
                // The count is of the items after the first. Limits too high
                // to spell out are not enforced.
                let highest = MAX_REPEAT as usize;
                let least = min.saturating_sub(1).min(highest) as u32;
                let most = max.map(|max| max - 1).filter(|&max| max <= highest);
                let more = Node::Sequence(vec![literal(","), rule("ws"), rule(&item)]);
                let list = Node::Sequence(vec![
                    rule(&item),
                    repeat(more, least, most.map(|max| max as u32)),
                    rule("ws"),
                ]);
                if min == 0 { optional(list) } else { list }
            }
        };
        Ok(Node::Sequence(vec![
            literal("["),
            rule("ws"),
            items,
            literal("]"),
        ]))
    }

    /// Strings.
    fn string(&mut self, schema: &Json) -> Result<Node> {
        if let Some(pattern) = schema.get("pattern").and_then(Json::as_str) {
            return pattern_node(pattern);
        }
        let format = schema.get("format").and_then(Json::as_str);
        if let Some(pattern) = format.and_then(format_pattern) {
            return pattern_node(&pattern);
        }
        let limit = |key: &str| schema.get(key).and_then(Json::as_usize);
        let (min, max) = (limit("minLength"), limit("maxLength"));
        if max.is_some_and(|max| max < min.unwrap_or(0)) {
            return Err(unsupported("maxLength is below minLength"));
        }
        // Limits too high to spell out are not enforced.
        let within = |limit: &usize| *limit <= MAX_REPEAT as usize;
        let min = min.filter(within);
        let max = max.filter(within);
        if min.is_none() && max.is_none() {
            return Ok(rule("string"));
        }
        let characters = repeat(
            rule("char"),
            min.unwrap_or(0) as u32,
            max.map(|max| max as u32),
        );
        Ok(Node::Sequence(vec![
            literal("\""),
            characters,
            literal("\""),
        ]))
    }

    /// Makes a rule of `node`, and returns its name.
    fn add(&mut self, node: Node) -> String {
        let name = format!("part {}", self.rules.len());
        self.rules.push((name.clone(), node));
        name
    }
}

/// The members an object may have.
#[derive(Default)]
struct Members<'a> {
    properties: Vec<(&'a String, &'a Json)>,
    required: HashSet<&'a str>,
    /// What other members hold, when there may be any.
    additional: Option<&'a Json>,
    /// Other members are ruled out.
    closed: bool,
}

/// A string that is none of `names`, which are spelled as JSON.
fn other_names(names: &[String]) -> Node {
    // Telling a name apart takes a rule for each of its characters.
    if names.iter().map(String::len).sum::<usize>() > 4096
        || names.iter().any(|name| name.len() > 128)
    {
        return rule("string");
    }
    // The names as they are between their quotes.
    let inner: Vec<Vec<char>> = names
        .iter()
        .map(|name| name[1..name.len() - 1].chars().collect())
        .collect();
    let inner: Vec<&[char]> = inner.iter().map(Vec::as_slice).collect();
    Node::Sequence(vec![literal("\""), differing(&inner), literal("\"")])
}

/// The text of a string that differs from all of `names`, given what is left
/// of them. Escapes are taken as they are written, so this keeps out the
/// plain spelling of a name.
fn differing(names: &[&[char]]) -> Node {
    let mut heads: Vec<char> = names
        .iter()
        .filter_map(|name| name.first().copied())
        .collect();
    heads.sort_unstable();
    heads.dedup();
    // Leave the names at this character, and then write anything.
    let mut not_here = vec![(0, 0x1f), (0x22, 0x22), (0x5c, 0x5c), (0x7f, 0x7f)];
    not_here.extend(heads.iter().map(|&c| (u32::from(c), u32::from(c))));
    let mut other = vec![Node::Class(complement(not_here))];
    if !heads.contains(&'\\') {
        other.push(rule("escape"));
    }
    let mut choices = vec![Node::Sequence(vec![
        Node::Choice(other),
        repeat(rule("char"), 0, None),
    ])];
    // Follow some of them for one more character.
    for head in heads {
        let rest: Vec<&[char]> = names
            .iter()
            .filter(|name| name.first() == Some(&head))
            .map(|name| &name[1..])
            .collect();
        choices.push(Node::Sequence(vec![
            Node::Literal(head.to_string()),
            differing(&rest),
        ]));
    }
    // End here, unless a name does.
    if names.iter().all(|name| !name.is_empty()) {
        choices.push(empty());
    }
    Node::Choice(choices)
}

/// Integers within the limits of `schema`.
fn integer(schema: &Json) -> Result<Node> {
    let number = |key: &str| schema.get(key).and_then(Json::as_f64);
    // Limits beyond what a double holds exactly are not enforced.
    let exact = |value: f64| (value.abs() < 1e15).then_some(value as i64);
    let mut min = number("minimum").and_then(|value| exact(value.ceil()));
    let mut max = number("maximum").and_then(|value| exact(value.floor()));
    if let Some(value) = number("exclusiveMinimum").and_then(|value| exact(value.floor())) {
        min = Some(min.unwrap_or(i64::MIN).max(value + 1));
    }
    if let Some(value) = number("exclusiveMaximum").and_then(|value| exact(value.ceil())) {
        max = Some(max.unwrap_or(i64::MAX).min(value - 1));
    }
    if min.is_none() && max.is_none() {
        return Ok(rule("integer"));
    }
    if min.zip(max).is_some_and(|(min, max)| max < min) {
        return Err(unsupported("no integer is within its limits"));
    }
    let mut choices = Vec::new();
    if min.is_none_or(|min| min < 0) {
        // The numbers below zero, by their size.
        let least = max
            .filter(|&max| max < 0)
            .map_or(1, |max| max.unsigned_abs());
        let most = min.map(i64::unsigned_abs);
        choices.push(Node::Sequence(vec![literal("-"), whole(least, most)]));
    }
    if max.is_none_or(|max| max >= 0) {
        let least = min.filter(|&min| min > 0).map_or(0, |min| min as u64);
        choices.push(whole(least, max.map(|max| max as u64)));
    }
    Ok(Node::Choice(choices))
}

/// The whole numbers from `min` to `max`, without leading zeros.
fn whole(min: u64, max: Option<u64>) -> Node {
    let digits = |value: u64| value.to_string().into_bytes();
    let mut choices = Vec::new();
    let shortest = digits(min).len();
    let longest = max.map_or(MAX_DIGITS, |max| digits(max).len());
    for length in shortest..=longest {
        // The numbers with this many digits, within the limits.
        let low = if length == shortest {
            digits(min)
        } else {
            let mut low = vec![b'0'; length];
            low[0] = b'1';
            low
        };
        let high = match max {
            Some(max) if length == longest => digits(max),
            _ => vec![b'9'; length],
        };
        choices.push(between(&low, &high));
    }
    Node::Choice(choices)
}

/// The digits from `low` to `high`, which are equally long.
fn between(low: &[u8], high: &[u8]) -> Node {
    let digit = |from: u8, to: u8| Node::Class(vec![(u32::from(from), u32::from(to))]);
    let length = low.len();
    if length == 0 {
        return empty();
    }
    if low.iter().all(|&d| d == b'0') && high.iter().all(|&d| d == b'9') {
        return repeat(digit(b'0', b'9'), length as u32, Some(length as u32));
    }
    let step = |at: u8, rest: Node| Node::Sequence(vec![digit(at, at), rest]);
    if low[0] == high[0] {
        return step(low[0], between(&low[1..], &high[1..]));
    }
    let nines = vec![b'9'; length - 1];
    let zeros = vec![b'0'; length - 1];
    let mut choices = vec![step(low[0], between(&low[1..], &nines))];
    if low[0] + 1 < high[0] {
        choices.push(Node::Sequence(vec![
            digit(low[0] + 1, high[0] - 1),
            between(&zeros, &nines),
        ]));
    }
    choices.push(step(high[0], between(&zeros, &high[1..])));
    Node::Choice(choices)
}

/// The pattern of the formats that have one here.
fn format_pattern(format: &str) -> Option<String> {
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

/// The JSON strings whose text matches a regular expression.
fn pattern_node(pattern: &str) -> Result<Node> {
    let mut reader = Pattern {
        text: pattern.chars().collect(),
        pos: 0,
        ended: false,
    };
    // A pattern matches anywhere unless it is tied to an end.
    let tied = reader.take('^');
    let node = reader.choice(0)?;
    if reader.pos != reader.text.len() {
        return Err(reader.error("expected its end"));
    }
    let mut parts = vec![literal("\"")];
    if !tied {
        parts.push(repeat(rule("char"), 0, None));
    }
    parts.push(node);
    if !reader.ended {
        parts.push(repeat(rule("char"), 0, None));
    }
    parts.push(literal("\""));
    Ok(Node::Sequence(parts))
}

/// Reads a regular expression.
struct Pattern {
    text: Vec<char>,
    pos: usize,
    /// Whether the pattern is tied to the end of the text.
    ended: bool,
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
                    characters(self.class()?)
                }
                '.' => {
                    self.pos += 1;
                    let line = vec![(0x0a, 0x0a), (0x0d, 0x0d)];
                    characters(complement(line))
                }
                '\\' => {
                    self.pos += 1;
                    characters(self.escape()?)
                }
                '*' | '+' | '?' => return Err(self.error("there is nothing to repeat")),
                c => {
                    self.pos += 1;
                    characters(vec![(u32::from(c), u32::from(c))])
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

/// One of the characters in `ranges`, as a JSON string spells it.
fn characters(ranges: Vec<(u32, u32)>) -> Node {
    let holds = |c: u32| ranges.iter().any(|&(low, high)| (low..=high).contains(&c));
    let mut choices = Vec::new();
    // What JSON writes as itself.
    let mut escaped = vec![(0, 0x1f), (0x22, 0x22), (0x5c, 0x5c), (0x7f, 0x7f)];
    escaped.extend(complement(ranges.clone()));
    let plain = complement(escaped);
    if !plain.is_empty() {
        choices.push(Node::Class(plain));
    }
    // What has a short escape.
    for (c, text) in [
        (0x22, "\\\""),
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
