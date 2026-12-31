//! Turns a JSON schema into the grammar of the values it describes.
//!
//! What is followed: `type` (one or several), `properties`, `required`,
//! `additionalProperties`, `items`, `prefixItems`, `minItems`, `maxItems`,
//! `enum`, `const`, `anyOf`, `oneOf`, `allOf`, `$ref` within the document,
//! `nullable`, the length, `pattern` and `format` of strings, and the limits
//! of integers. Keywords that only narrow things further are ignored, as
//! llama.cpp ignores them.
//!
//! A document is written in JSON, with its properties in the schema's order. A
//! property that the schema does not name may follow only where
//! `additionalProperties` asks for it.
//!
//! The arguments of a tool call have a schema as well, and many models write
//! them in a notation of their own, see [`Notation`]. They may come in any
//! order, since a model that is made to follow another one than it has in mind
//! would leave out what it is past. What cannot be followed in a tool's schema
//! is left open, so that the rest of it holds all the same.
//!
//! White space is allowed where people put it, after brackets, commas and
//! colons and before closing brackets, and at most one line break with its
//! indentation at a time. A model cannot pad a document without end, and a
//! document ends with its last bracket.

use std::collections::HashSet;

use super::pattern::{Spelling, format_pattern, pattern_node};
use super::prune::prune;
use super::until::{self, Follows};
use super::{Grammar, MAX_REPEAT, Member, Members, Node, Rules, compile, complement, gbnf};
use crate::error::{Error, Result};
use crate::json::Json;

/// The rules of JSON's values.
const JSON: &str = r#"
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

/// Those of Python's, as models write them. Their templates put texts between
/// quotes as they are, so line ends stand for themselves, and a quote belongs
/// to the text when what follows could not follow the text.
const PYTHON: &str = r#"
ws ::= (" " | "\n" [ \t]{0,32})?
value ::= object | array | string | number | boolean | null
object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)* ws)? "}"
array ::= "[" ws (value ("," ws value)* ws)? "]"
string ::= "\"" char* "\"" | "'" single* "'"
char ::= [^"\\\x7F\x00-\x08\x0B\x0C\x0E-\x1F] | escape | "\"" inside
single ::= [^'\\\x7F\x00-\x08\x0B\x0C\x0E-\x1F] | escape | "'" inside
inside ::= [ \t\n]{0,4} [^ ,:)}"'\]\\\x7F\x00-\x1F]
escape ::= "\\" [^\x7F\x00-\x1F]
number ::= integer ("." [0-9]{1,16})? ([eE] [-+]? [0-9]{1,3})?
integer ::= "-"? ("0" | [1-9] [0-9]{0,15})
boolean ::= "True" | "False" | "true" | "false"
null ::= "None" | "null"
"#;

/// Those of Gemma 4's values. The rule `text` of what stands between two of
/// its quotes is made apart.
const GEMMA: &str = r#"
ws ::= (" " | "\n" [ \t]{0,32})?
value ::= object | array | string | number | boolean | null
object ::= "{" ws (name ":" ws value ("," ws name ":" ws value)* ws)? "}"
name ::= [A-Za-z0-9_.-]+ | string
array ::= "[" ws (value ("," ws value)* ws)? "]"
string ::= "<|\"|>" text
number ::= integer ("." [0-9]{1,16})? ([eE] [-+]? [0-9]{1,3})?
integer ::= "-"? ("0" | [1-9] [0-9]{0,15})
boolean ::= "true" | "false"
null ::= "null" | "None"
"#;

/// Gemma 4's quote, one token of its own.
const GEMMA_QUOTE: &str = "<|\"|>";

/// What may be between two tags.
const GAP: &str = "gap ::= [ \\t\\r\\n]{0,8}\n";

/// The most digits of an integer without an upper limit.
const MAX_DIGITS: usize = 16;

/// Stands in a marker for a word or number that is not always the same.
pub(crate) const ANY_WORD: char = '\u{fffc}';

/// Whether `c` can be in such a word.
pub(crate) fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-')
}

/// A word of at most `longest` characters.
pub(crate) fn word(longest: u32) -> Node {
    let letters = vec![
        (0x2d, 0x2d),
        (0x30, 0x39),
        (0x41, 0x5a),
        (0x5f, 0x5f),
        (0x61, 0x7a),
    ];
    repeat(Node::Class(letters), 1, Some(longest))
}

/// How values are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Notation {
    Json,
    /// Python's literals.
    Python,
    /// The arguments of a call in Python: `(name=value, ...)`.
    Keywords,
    /// Gemma 4's. Names have no quotes, and a text stands between two tokens.
    Gemma,
    /// Arguments between markers, see [`Tags`].
    Tags,
    /// One value between those: a text as it is, and anything else in JSON,
    /// or in elements.
    Tagged,
}

/// The markers around the arguments of a call, for a model that writes them
/// as `<parameter=name>value</parameter>` or in a like way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tags {
    /// Before a name.
    pub key: String,
    /// After a name: before a text, and before anything else.
    pub keyed: [String; 2],
    /// After a value.
    pub value: String,
    /// After the last value, to end the call.
    pub close: String,
    /// Lists and objects are written as Python does.
    pub python: bool,
    /// Texts may stand in a CDATA section, as in XML.
    pub cdata: bool,
    /// A value stands on lines of its own, whose ends are none of it.
    pub lines: bool,
    /// An argument is an element that has its name, `<name>value</name>`, and
    /// so are the members of an object, and the items of a list as `<item>`.
    /// The marker `value` is what the tag at the end has before the name, and
    /// `key` is the same without its slash.
    pub elements: bool,
}

/// The name of the elements that a list has.
pub(crate) const ITEM: &str = "item";

impl Tags {
    /// The tag at the end of the element `name`.
    pub fn end_of(&self, name: &str) -> String {
        format!("{}{name}{}", self.value, self.keyed[0])
    }
}

/// The types there are besides texts.
pub(crate) const NO_TEXTS: [&str; 6] = ["null", "boolean", "integer", "number", "array", "object"];

/// Which values are meant, where the marker before a value tells texts from
/// others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kinds {
    All,
    Texts,
    Others,
}

/// A schema that cannot be followed.
pub(super) fn unsupported(what: &str) -> Error {
    Error::invalid(format!("JSON schema: {what}"))
}

pub(crate) fn rule(name: &str) -> Node {
    Node::Rule(name.to_string())
}

pub(crate) fn literal(text: &str) -> Node {
    Node::Literal(text.to_string())
}

pub(crate) fn repeat(node: Node, min: u32, max: Option<u32>) -> Node {
    Node::Repeat(Box::new(node), min, max)
}

pub(crate) fn optional(node: Node) -> Node {
    repeat(node, 0, Some(1))
}

/// The empty text.
fn empty() -> Node {
    Node::Sequence(Vec::new())
}

/// Not even that: what no text matches.
fn never() -> Node {
    Node::Choice(Vec::new())
}

/// A marker of a call. Between two tags, any white space is fine.
pub(crate) fn marker(text: &str) -> Node {
    let mut parts = Vec::new();
    let mut plain = String::new();
    let mut last = None;
    let mut space = String::new();
    for c in text.chars() {
        if c.is_whitespace() {
            space.push(c);
            continue;
        }
        let tags = [last == Some('>'), c == '<'];
        if tags == [true; 2] || (!space.is_empty() && tags != [false; 2]) {
            parts.push(literal(&std::mem::take(&mut plain)));
            parts.push(rule("gap"));
        } else {
            plain.push_str(&space);
        }
        space.clear();
        if c == ANY_WORD {
            parts.push(literal(&std::mem::take(&mut plain)));
            parts.push(word(64));
        } else {
            plain.push(c);
        }
        last = Some(c);
    }
    parts.push(literal(&plain));
    Node::Sequence(parts)
}

/// The rules of a grammar in the making.
pub(crate) struct Builder {
    rules: Rules,
    notation: Notation,
    tags: Option<Tags>,
    /// Whether this is a document, which follows its schema to the letter and
    /// has its members in order.
    document: bool,
    /// How many schemas were read, which may have the same names in them.
    schemas: usize,
    /// The rules there are of texts in elements.
    texts: HashSet<String>,
}

impl Builder {
    /// For a JSON document.
    pub fn document() -> Result<Builder> {
        Ok(Builder {
            rules: gbnf::rules(JSON)?,
            notation: Notation::Json,
            tags: None,
            document: true,
            schemas: 0,
            texts: HashSet::new(),
        })
    }

    /// For calls, with their arguments in `notation`.
    pub fn calls(notation: Notation, tags: Option<Tags>) -> Result<Builder> {
        let python = tags.as_ref().is_some_and(|tags| tags.python);
        let values = match notation {
            Notation::Gemma => GEMMA,
            Notation::Python | Notation::Keywords => PYTHON,
            _ if python => PYTHON,
            _ => JSON,
        };
        let mut rules = gbnf::rules(&format!("{values}{GAP}"))?;
        if notation == Notation::Gemma {
            until::add(&mut rules, "text", GEMMA_QUOTE, &[], false);
        }
        if let Some(tags) = tags.as_ref().filter(|tags| tags.elements) {
            elements(&mut rules, tags);
        } else if let Some(tags) = &tags {
            // A text ends before the next argument or the end of the call.
            let next = format!("{}{}", tags.value, tags.key);
            let close = format!("{}{}", tags.value, tags.close);
            for (name, may_close) in [("text", true), ("early text", false)] {
                let follows = [(&next, true), (&close, may_close)];
                let follows = follows.map(|(text, allowed)| Follows { text, allowed });
                until::add(&mut rules, name, &tags.value, &follows, true);
            }
            rules.push(("end".to_string(), marker(&tags.value)));
        }
        Ok(Builder {
            rules,
            notation,
            tags,
            document: false,
            schemas: 0,
            texts: HashSet::new(),
        })
    }

    /// The values that `schema` describes.
    pub fn values(&mut self, schema: &Json) -> Result<Node> {
        let mut converter = Converter::new(self, schema);
        match schema {
            // A schema that says nothing asks for any object, as in
            // llama.cpp. One further in stands for any value.
            Json::Object(members) if members.is_empty() => converter.object(schema, 0),
            _ => converter.node(schema, 0),
        }
    }

    /// The arguments that the parameters of a tool describe.
    pub fn arguments(&mut self, parameters: &Json) -> Result<Node> {
        if !matches!(self.notation, Notation::Keywords | Notation::Tags) {
            return self.values(parameters);
        }
        // These are not values, but always the members of an object.
        let mut converter = Converter::new(self, parameters);
        let mut schema = parameters;
        for _ in 0..8 {
            let target = schema.get("$ref").and_then(Json::as_str);
            match target.and_then(|target| resolve(parameters, target)) {
                Some(next) => schema = next,
                None => break,
            }
        }
        converter.object(schema, 0)
    }

    /// Adds the rule `name`.
    pub fn add(&mut self, name: &str, node: Node) {
        self.rules.push((name.to_string(), node));
    }

    /// A member of an object whose name is none of `known`, in JSON.
    pub fn other_member(&mut self, known: &[&str]) -> Node {
        let name = Converter::new(self, &Json::Null).other_name(known);
        Node::Sequence(vec![name, literal(":"), rule("ws"), rule("value")])
    }

    /// The grammar of `root`.
    pub fn grammar(mut self, root: Node) -> Result<Grammar> {
        self.add("root", root);
        prune(&mut self.rules);
        compile(self.rules)
    }
}

/// Adds the rules of elements that a schema says nothing of. Where a value is
/// not known to be a text, one ends at the first tag, so that it cannot be
/// taken for the elements of a list or an object.
fn elements(rules: &mut Rules, tags: &Tags) {
    until::add(rules, TO_TAG, &tags.key, &[], false);
    // What an end has after the beginning that all tags have.
    let slash = tags.value.strip_prefix(tags.key.as_str()).unwrap_or("/");
    let after = &tags.keyed[0];
    let any_name = || differing(&[&[]], None);
    // The end repeats the name only where that is known here.
    let ends = [
        ("any end", any_name(), "any value"),
        ("end of an item", literal(ITEM), "any item"),
    ];
    for (end, name, value) in ends {
        let rest = vec![literal(slash), name, literal(after)];
        rules.push((end.to_string(), Node::Sequence(rest)));
        let text = Node::Sequence(vec![rule(TO_TAG), rule(end)]);
        let nested = [
            rule("any elements"),
            rule("gap"),
            literal(&tags.key),
            rule(end),
        ];
        let nested = Node::Sequence(nested.into_iter().collect());
        rules.push((value.to_string(), Node::Choice(vec![text, nested])));
    }
    let element = |name: Node, value: &str| {
        let parts = [literal(&tags.key), name, literal(after), rule(value)];
        Node::Sequence([rule("gap")].into_iter().chain(parts).collect())
    };
    // The name of the first one tells a list from an object.
    let item: Vec<char> = ITEM.chars().collect();
    let items = repeat(element(literal(ITEM), "any item"), 1, None);
    let members = Node::Sequence(vec![
        element(differing(&[&[], &item], None), "any value"),
        repeat(element(any_name(), "any value"), 0, None),
    ]);
    rules.push((
        "any elements".to_string(),
        Node::Choice(vec![items, members]),
    ));
}

/// The rule of a text up to the first tag, and with what that begins with.
const TO_TAG: &str = "text to a tag";

/// A value written as elements, the way that MiniMax M3's template does it.
fn in_elements(value: &Json, tags: &Tags) -> String {
    let element = |name: &str, value: &Json| {
        let start = format!("{}{name}{}", tags.key, tags.keyed[0]);
        format!("{start}{}{}", in_elements(value, tags), tags.end_of(name))
    };
    match value {
        Json::String(text) => text.clone(),
        Json::Array(items) => items.iter().map(|item| element(ITEM, item)).collect(),
        Json::Object(members) => {
            let there = members.iter().filter(|(_, value)| *value != Json::Null);
            there.map(|(name, value)| element(name, value)).collect()
        }
        other => other.to_text(),
    }
}

/// What `target`, such as `#/$defs/name`, points to in `document`.
pub(crate) fn resolve<'a>(document: &'a Json, target: &str) -> Option<&'a Json> {
    let mut at = document;
    for part in target.strip_prefix('#')?.split('/').skip(1) {
        let part = part.replace("~1", "/").replace("~0", "~");
        at = match at {
            Json::Array(items) => items.get(part.parse::<usize>().ok()?)?,
            other => other.get(&part)?,
        };
    }
    Some(at)
}

/// The type of a value, as schemas name it.
pub(crate) fn kind_of(value: &Json) -> &'static str {
    match value {
        Json::Null => "null",
        Json::Bool(_) => "boolean",
        Json::Whole(_) => "integer",
        Json::Number(number) | Json::Real(number) if number.fract() == 0.0 => "integer",
        Json::Number(_) | Json::Real(_) => "number",
        Json::String(_) => "string",
        Json::Array(_) => "array",
        Json::Object(_) => "object",
    }
}

/// Whether a value of the type `kind` could fit `schema`, a part of
/// `document`. Without a word on types, any does.
pub(crate) fn takes(document: &Json, schema: &Json, kind: &str) -> bool {
    fn at(document: &Json, schema: &Json, kind: &str, depth: usize) -> bool {
        let within = |schema: &Json| at(document, schema, kind, depth + 1);
        let has = |keys: &[&str]| keys.iter().any(|key| schema.get(key).is_some());
        let is = |name: &str| name == kind || (name == "number" && kind == "integer");
        if depth > 32 {
            return true;
        }
        if kind == "null" && schema.get("nullable").and_then(Json::as_bool) == Some(true) {
            return true;
        }
        if let Some(target) = schema.get("$ref").and_then(Json::as_str) {
            return resolve(document, target).is_none_or(within);
        }
        if has(&["properties"]) {
            return kind == "object";
        }
        let list = |key: &str| schema.get(key).and_then(Json::as_array);
        if let Some(choices) = list("anyOf").or(list("oneOf")) {
            return choices.iter().any(within);
        }
        if let Some(value) = schema.get("const") {
            return is(kind_of(value));
        }
        if let Some(values) = list("enum") {
            return values.iter().any(|value| is(kind_of(value)));
        }
        match schema.get("type") {
            Some(Json::String(name)) => is(name),
            Some(Json::Array(names)) => names.iter().filter_map(Json::as_str).any(is),
            _ if has(&["allOf"]) => list("allOf").is_none_or(|parts| parts.iter().all(within)),
            _ if has(&["additionalProperties"]) => kind == "object",
            _ if has(&["items", "prefixItems"]) => kind == "array",
            _ if has(&["pattern", "format", "minLength", "maxLength"]) => kind == "string",
            _ if has(&["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"]) => {
                is("number")
            }
            _ => true,
        }
    }
    at(document, schema, kind, 0)
}

/// Reads one schema.
struct Converter<'a, 'b> {
    /// The whole schema, which references point into.
    document: &'a Json,
    build: &'b mut Builder,
    /// The number of the schema, which is part of the names of its rules.
    number: usize,
    /// The references that have a rule, or are about to have one.
    known: HashSet<String>,
    /// How what is read now is written.
    notation: Notation,
    /// Of a tagged value: what it may be, and whether it comes before another
    /// argument that is missing.
    kinds: Kinds,
    early: bool,
    /// The element whose value is read, where arguments are elements.
    element: Element,
}

/// What a value in an element depends on.
#[derive(Clone, Debug, Default)]
struct Element {
    /// The name, which the end repeats. Nothing where it may be any.
    name: Option<String>,
    /// Nothing but a text fits. Such a text may have tags in it.
    text: bool,
}

impl<'a, 'b> Converter<'a, 'b> {
    fn new(build: &'b mut Builder, document: &'a Json) -> Converter<'a, 'b> {
        build.schemas += 1;
        Converter {
            document,
            number: build.schemas,
            known: HashSet::new(),
            notation: build.notation,
            kinds: Kinds::All,
            early: false,
            element: Element::default(),
            build,
        }
    }

    /// The tags around arguments that are elements.
    fn elements(&self) -> Option<&Tags> {
        self.build.tags.as_ref().filter(|tags| tags.elements)
    }

    /// What `make` makes of the value of the element `name`, which `schema`
    /// describes. Nothing changes where arguments are no elements.
    fn inside<T>(
        &mut self,
        name: Option<&str>,
        schema: &Json,
        make: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let Some(tags) = self.elements() else {
            return make(self);
        };
        let fits = |kind: &&str| takes(self.document, schema, kind);
        let inner = Element {
            name: name.map(str::to_string),
            text: !NO_TEXTS.iter().any(fits),
        };
        if let Some(name) = name.filter(|_| inner.text) {
            let (rule, end) = (text_in(name), tags.end_of(name));
            if self.build.texts.insert(rule.clone()) {
                until::add(&mut self.build.rules, &rule, &end, &[], false);
            }
        }
        let outer = std::mem::replace(&mut self.element, inner);
        let made = make(self);
        self.element = outer;
        made
    }

    /// What follows a tagged value.
    fn end(&self) -> Node {
        let Some(tags) = self.elements() else {
            return rule("end");
        };
        match &self.element.name {
            Some(name) => literal(&tags.end_of(name)),
            None => Node::Sequence(vec![literal(&tags.key), rule("any end")]),
        }
    }

    /// What `make` makes in another notation.
    fn within<T>(&mut self, notation: Notation, make: impl FnOnce(&mut Self) -> T) -> T {
        let outer = std::mem::replace(&mut self.notation, notation);
        let made = make(self);
        self.notation = outer;
        made
    }

    /// The values that `schema` describes, `depth` schemas deep.
    fn node(&mut self, schema: &'a Json, depth: usize) -> Result<Node> {
        let node = match self.followed(schema, depth) {
            // A call is better held to the rest of its schema than to nothing.
            Err(_) if !self.build.document => self.any(),
            node => node?,
        };
        if schema.get("nullable").and_then(Json::as_bool) == Some(true) {
            return Ok(Node::Choice(vec![node, self.typed(schema, "null", depth)?]));
        }
        Ok(node)
    }

    fn followed(&mut self, schema: &'a Json, depth: usize) -> Result<Node> {
        if depth > 64 {
            return Err(unsupported("it is nested too deep"));
        }
        match schema {
            Json::Bool(true) => return Ok(self.any()),
            Json::Object(_) => {}
            _ => return Err(unsupported("a schema is an object or true")),
        }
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
            return Ok(self.spelled(value));
        }
        if let Some(values) = schema.get("enum").and_then(Json::as_array) {
            if values.is_empty() {
                return Err(unsupported("enum has no values"));
            }
            let values = values.iter().map(|value| self.spelled(value));
            return Ok(Node::Choice(values.collect()));
        }
        let has = |keys: &[&str]| keys.iter().any(|key| schema.get(key).is_some());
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
            None if has_properties || has(&["additionalProperties", "allOf"]) => {
                self.typed(schema, "object", depth)
            }
            None if has(&["items", "prefixItems"]) => self.typed(schema, "array", depth),
            None if has(&["pattern", "format", "minLength", "maxLength"]) => self.string(schema),
            None if has(&["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"]) => {
                self.typed(schema, "number", depth)
            }
            None => Ok(self.any()),
        }
    }

    /// The values of the type `name`.
    fn typed(&mut self, schema: &'a Json, name: &str, depth: usize) -> Result<Node> {
        let nests = self.elements().is_some() && ["object", "array"].contains(&name);
        if self.notation == Notation::Tagged && name != "string" && !nests {
            let python = self.build.tags.as_ref().is_some_and(|tags| tags.python);
            let inner = if python {
                Notation::Python
            } else {
                Notation::Json
            };
            let node = self.within(inner, |inner| inner.typed(schema, name, depth))?;
            return Ok(match name {
                // Many templates write these as Python does.
                "boolean" => {
                    self.closed(Node::Choice(vec![node, literal("True"), literal("False")]))
                }
                "null" => self.closed(Node::Choice(vec![node, literal("None")])),
                _ => self.closed(node),
            });
        }
        match name {
            "object" => self.object(schema, depth),
            "array" if self.notation == Notation::Tagged => self.items(schema, depth),
            "array" => self.array(schema, depth),
            "string" => self.string(schema),
            "integer" => integer(schema),
            "number" | "boolean" | "null" => Ok(rule(name)),
            _ => Err(unsupported(&format!("the type {name} is unknown"))),
        }
    }

    /// Any value.
    fn any(&self) -> Node {
        if self.notation != Notation::Tagged {
            return rule("value");
        }
        if self.elements().is_some() {
            let elements = Node::Sequence(vec![rule("any elements"), rule("gap"), self.end()]);
            return Node::Choice(vec![self.text(), elements]);
        }
        if self.kinds != Kinds::Others {
            // Whatever it is, it is text.
            return self.text();
        }
        let kinds = ["object", "array", "number", "boolean", "null"].map(rule);
        let words = ["True", "False", "None"].map(literal);
        self.closed(Node::Choice(kinds.into_iter().chain(words).collect()))
    }

    /// Any text.
    fn text(&self) -> Node {
        let tags = self
            .elements()
            .filter(|_| self.notation == Notation::Tagged);
        if let Some(tags) = tags {
            return match &self.element {
                Element {
                    name: Some(name),
                    text: true,
                } => rule(&text_in(name)),
                Element {
                    name: Some(name), ..
                } => {
                    let end = tags.end_of(name);
                    let rest = end.strip_prefix(tags.key.as_str()).unwrap_or(&end);
                    Node::Sequence(vec![rule(TO_TAG), literal(rest)])
                }
                Element { name: None, .. } => Node::Sequence(vec![rule(TO_TAG), rule("any end")]),
            };
        }
        match self.notation {
            Notation::Tagged if self.kinds == Kinds::Others => never(),
            Notation::Tagged if self.early => rule("early text"),
            Notation::Tagged => rule("text"),
            _ => rule("string"),
        }
    }

    /// A tagged value that is no text, with the marker after it.
    fn closed(&self, node: Node) -> Node {
        match self.kinds {
            Kinds::Texts => never(),
            _ => Node::Sequence(vec![rule("gap"), node, rule("gap"), self.end()]),
        }
    }

    /// A text with what sets it apart, in every way there is. `inner` makes
    /// what is between, for characters that are spelled in a way.
    fn quoted(&self, inner: impl Fn(Spelling) -> Result<Node>) -> Result<Node> {
        let between = |quote: &str, spelling: Spelling| {
            let inner = inner(spelling)?;
            Ok(Node::Sequence(vec![literal(quote), inner, literal(quote)]))
        };
        match self.notation {
            Notation::Json => between("\"", Spelling::Quoted('"')),
            Notation::Python | Notation::Keywords => Ok(Node::Choice(vec![
                between("\"", Spelling::Quoted('"'))?,
                between("'", Spelling::Quoted('\''))?,
            ])),
            Notation::Gemma => between(GEMMA_QUOTE, Spelling::Plain('<')),
            Notation::Tags | Notation::Tagged if self.kinds == Kinds::Others => Ok(never()),
            Notation::Tags | Notation::Tagged => {
                let tags = self.build.tags.as_ref();
                let end = tags.and_then(|tags| tags.value.chars().next());
                // The line ends are part of a text that has no lines of its own.
                let lines = tags.is_some_and(|tags| tags.lines);
                let line = || match lines {
                    true => optional(literal("\n")),
                    false => empty(),
                };
                let inner = inner(Spelling::Plain(end.unwrap_or('<')))?;
                Ok(Node::Sequence(vec![line(), inner, line(), self.end()]))
            }
        }
    }

    /// A value spelled out, without extra white space.
    fn spelled(&self, value: &Json) -> Node {
        let word = |json: &str, python: &str| {
            let python = match self.notation {
                Notation::Json => None,
                Notation::Gemma if python != "None" => None,
                _ => Some(literal(python)),
            };
            Node::Choice([literal(json)].into_iter().chain(python).collect())
        };
        let node = match value {
            Json::String(_) if self.notation == Notation::Json => literal(&value.to_text()),
            Json::String(text) => {
                let text = self.quoted(|spelling| Ok(spelling.text(text)));
                return text.unwrap_or_else(|_| never());
            }
            Json::Null => word("null", "None"),
            Json::Bool(true) => word("true", "True"),
            Json::Bool(false) => word("false", "False"),
            Json::Array(items) if self.notation == Notation::Gemma => {
                let items = items.iter().map(|item| self.spelled(item));
                listed("[", items, "]")
            }
            Json::Object(members) if self.notation == Notation::Gemma => {
                let members = members.iter().map(|(name, value)| {
                    Node::Sequence(vec![self.name(name), literal(":"), self.spelled(value)])
                });
                listed("{", members, "}")
            }
            // Python reads JSON's as well.
            other => match self.elements() {
                Some(tags) => literal(&in_elements(other, tags)),
                None => literal(&other.to_text()),
            },
        };
        match self.notation {
            Notation::Tagged => self.closed(node),
            _ => node,
        }
    }

    /// The rule of the schema that `target` points to, made the first time.
    /// A schema that refers to itself refers to its rule.
    fn reference(&mut self, target: &str, depth: usize) -> Result<Node> {
        let missing = || unsupported(&format!("$ref {target} points to nothing in it"));
        let schema = resolve(self.document, target).ok_or_else(missing)?;
        // In another place it may be written in another way.
        let place = (self.notation, self.kinds, self.early, &self.element);
        let name = format!("schema {} {place:?} {target}", self.number);
        if self.known.insert(name.clone()) {
            let node = self.node(schema, depth + 1)?;
            self.build.rules.push((name.clone(), node));
        }
        Ok(Node::Rule(name))
    }

    /// Objects. `allOf` adds the properties of its parts.
    fn object(&mut self, schema: &'a Json, depth: usize) -> Result<Node> {
        static ANY: Json = Json::Bool(true);
        let mut members = Gathered::default();
        self.gather(schema, &mut members, depth)?;
        if members.properties.is_empty() && members.additional.is_none() {
            let value = matches!(
                self.notation,
                Notation::Json | Notation::Python | Notation::Gemma
            );
            match members.closed {
                // `false` with no properties is the empty object.
                true if value => return Ok(literal("{}")),
                true => {}
                false if value => return Ok(rule("object")),
                false => members.additional = Some(&ANY),
            }
        }
        let mut named = Vec::with_capacity(members.properties.len());
        for &(name, value) in &members.properties {
            let required = members.required.contains(name.as_str());
            let node = |object: &Self| object.name(name);
            let member = |object: &mut Self| object.member(node, value, required, depth);
            named.push(self.inside(Some(name), value, member)?);
        }
        let others = match members.additional {
            Some(other) => {
                let known = members.properties.iter().map(|(name, _)| name.as_str());
                let known: Vec<&str> = known.collect();
                let name = |object: &Self| object.other_name(&known);
                let member = |object: &mut Self| object.member(name, other, false, depth);
                Some(self.inside(None, other, member)?)
            }
            None => None,
        };
        let comma = || Node::Sequence(vec![literal(","), rule("ws")]);
        let (open, between, after, close) = match self.notation {
            Notation::Tags => (empty(), rule("gap"), rule("gap"), empty()),
            Notation::Tagged => (rule("gap"), rule("gap"), rule("gap"), self.end()),
            Notation::Keywords => (
                Node::Sequence(vec![literal("("), rule("ws")]),
                comma(),
                rule("ws"),
                literal(")"),
            ),
            _ => (
                Node::Sequence(vec![literal("{"), rule("ws")]),
                comma(),
                rule("ws"),
                literal("}"),
            ),
        };
        let members = Members {
            named,
            others,
            ordered: self.build.document,
            between,
            after,
        };
        Ok(Node::Sequence(vec![
            open,
            Node::Members(Box::new(members)),
            close,
        ]))
    }

    /// A member of an object: its name, and a value that `schema` describes.
    fn member(
        &mut self,
        name: impl Fn(&Self) -> Node,
        schema: &'a Json,
        required: bool,
        depth: usize,
    ) -> Result<Member> {
        let name = |object: &Self| name(object);
        let mut early = None;
        let node = match self.notation {
            Notation::Tags | Notation::Tagged => {
                // A text has to know whether the call may end after it, but
                // for one whose end has the name.
                if self.elements().is_none() && takes(self.document, schema, "string") {
                    let start = name(self);
                    self.early = true;
                    let node = self.tagged(start, schema, depth);
                    self.early = false;
                    early = Some(node?);
                }
                self.tagged(name(self), schema, depth)?
            }
            Notation::Keywords => {
                let start = name(self);
                let value = |python: &mut Self| python.node(schema, depth + 1);
                let value = self.within(Notation::Python, value)?;
                Node::Sequence(vec![start, literal("="), value])
            }
            _ => {
                let start = name(self);
                let value = self.node(schema, depth + 1)?;
                Node::Sequence(vec![start, literal(":"), rule("ws"), value])
            }
        };
        Ok(Member {
            node,
            early,
            required,
        })
    }

    /// An argument between markers.
    fn tagged(&mut self, name: Node, schema: &'a Json, depth: usize) -> Result<Node> {
        let Some(tags) = self.build.tags.clone() else {
            return Ok(never());
        };
        let [text, other] = &tags.keyed;
        let ways = match text == other {
            true => vec![(Kinds::All, text)],
            false => vec![(Kinds::Texts, text), (Kinds::Others, other)],
        };
        let mut values = Vec::new();
        for (kinds, keyed) in ways {
            self.kinds = kinds;
            let value = |value: &mut Self| value.node(schema, depth + 1);
            let value = self.within(Notation::Tagged, value);
            self.kinds = Kinds::All;
            values.push(Node::Sequence(vec![marker(keyed), value?]));
        }
        let value = Node::Choice(values);
        Ok(Node::Sequence(vec![marker(&tags.key), name, value]))
    }

    /// The name of a member as it is written.
    fn name(&self, name: &str) -> Node {
        let quoted = || {
            let quoted = self.quoted(|spelling| Ok(spelling.text(name)));
            quoted.unwrap_or_else(|_| never())
        };
        let bare = |c: char| is_word(c) && c != '-';
        match self.notation {
            Notation::Json | Notation::Python => quoted(),
            Notation::Keywords | Notation::Tags | Notation::Tagged => literal(name),
            Notation::Gemma if !name.is_empty() && name.chars().all(bare) => literal(name),
            // The template writes any name bare, and models are not sure.
            Notation::Gemma => {
                let clear = !name.contains([':', ',', '{', '}', '<', '"', '\'', '[', ']']);
                let bare = (clear && name.trim() == name).then(|| literal(name));
                Node::Choice([quoted()].into_iter().chain(bare).collect())
            }
        }
    }

    /// Any name that is none of `known`.
    fn other_name(&self, known: &[&str]) -> Node {
        // Telling a name apart takes a rule for each of its characters.
        let few = known.iter().map(|name| name.len()).sum::<usize>() <= 4096
            && known.iter().all(|name| name.len() <= 128);
        let known = if few { known } else { &[] };
        let differing = |names: Vec<Vec<char>>, spelling| {
            let names: Vec<&[char]> = names.iter().map(Vec::as_slice).collect();
            differing(&names, spelling)
        };
        if matches!(self.notation, Notation::Json | Notation::Python) {
            let name = self.quoted(|spelling| {
                // The names as they are between their quotes.
                let known = known
                    .iter()
                    .map(|name| spelling.spell(name).chars().collect());
                Ok(differing(known.collect(), Some(spelling)))
            });
            return name.unwrap_or_else(|_| rule("string"));
        }
        // Without quotes there is no empty name.
        let known = known.iter().chain(&[""]);
        differing(known.map(|name| name.chars().collect()).collect(), None)
    }

    /// Collects the members that `schema` and its parts allow.
    fn gather(&self, schema: &'a Json, members: &mut Gathered<'a>, depth: usize) -> Result<()> {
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
                Some(target) => resolve(self.document, target).ok_or_else(|| {
                    unsupported(&format!("$ref {target} points to nothing in it"))
                })?,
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
                    None => self.any(),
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

    /// Arrays as elements, one for each item.
    fn items(&mut self, schema: &'a Json, depth: usize) -> Result<Node> {
        static ANY: Json = Json::Bool(true);
        let limit = |key: &str| schema.get(key).and_then(Json::as_usize);
        let min = limit("minItems").unwrap_or(0);
        let max = limit("maxItems");
        if max.is_some_and(|max| max < min) {
            return Err(unsupported("maxItems is below minItems"));
        }
        let Some(tags) = self.elements() else {
            return Ok(never());
        };
        let start = format!("{}{ITEM}{}", tags.key, tags.keyed[0]);
        let mut item = |schema: &'a Json| -> Result<Node> {
            let value = |list: &mut Self| list.node(schema, depth + 1);
            let value = self.inside(Some(ITEM), schema, value)?;
            Ok(Node::Sequence(vec![rule("gap"), literal(&start), value]))
        };
        let items = schema.get("prefixItems").or(schema.get("items"));
        let items = match items {
            // A list of schemas is one for each place.
            Some(Json::Array(listed)) => {
                let items: Result<Vec<Node>> = listed.iter().map(item).collect();
                Node::Sequence(items?)
            }
            items => {
                let item = item(items.unwrap_or(&ANY))?;
                let item = self.add(item);
                // Limits too high to spell out are not enforced.
                let highest = MAX_REPEAT as usize;
                let most = max.filter(|&max| max <= highest).map(|max| max as u32);
                repeat(rule(&item), min.min(highest) as u32, most)
            }
        };
        Ok(Node::Sequence(vec![items, rule("gap"), self.end()]))
    }

    /// Strings.
    fn string(&self, schema: &Json) -> Result<Node> {
        let word = |key: &str| schema.get(key).and_then(Json::as_str);
        let pattern = word("pattern").map(str::to_string);
        if let Some(pattern) = pattern.or(word("format").and_then(format_pattern)) {
            return match self.quoted(|spelling| pattern_node(&pattern, spelling)) {
                // It is a text at least.
                Err(_) if !self.build.document => Ok(self.text()),
                node => node,
            };
        }
        let limit = |key: &str| schema.get(key).and_then(Json::as_usize);
        let (min, max) = (limit("minLength"), limit("maxLength"));
        if max.is_some_and(|max| max < min.unwrap_or(0)) {
            return Err(unsupported("maxLength is below minLength"));
        }
        // Limits too high to spell out are not enforced, and none is where a
        // text ends with a marker instead of a quote.
        let quotes = matches!(self.notation, Notation::Json | Notation::Python);
        let within = |limit: &usize| quotes && *limit <= MAX_REPEAT as usize;
        let min = min.filter(within);
        let max = max.filter(within);
        if min.is_none() && max.is_none() {
            return Ok(self.text());
        }
        let (min, max) = (min.unwrap_or(0) as u32, max.map(|max| max as u32));
        self.quoted(|spelling| Ok(repeat(spelling.any(), min, max)))
    }

    /// Makes a rule of `node`, and returns its name.
    fn add(&mut self, node: Node) -> String {
        let name = format!("part {}", self.build.rules.len());
        self.build.rules.push((name.clone(), node));
        name
    }
}

/// The name of the rule of a text in the element `name`, up to its end.
fn text_in(name: &str) -> String {
    format!("text in {name:?}")
}

/// The members an object may have.
#[derive(Default)]
struct Gathered<'a> {
    properties: Vec<(&'a String, &'a Json)>,
    required: HashSet<&'a str>,
    /// What other members hold, when there may be any.
    additional: Option<&'a Json>,
    /// Other members are ruled out.
    closed: bool,
}

/// `items` with commas between them.
fn listed(open: &str, items: impl Iterator<Item = Node>, close: &str) -> Node {
    let mut parts = vec![literal(open)];
    for (index, item) in items.enumerate() {
        parts.extend((index > 0).then(|| literal(",")));
        parts.push(item);
    }
    parts.push(literal(close));
    Node::Sequence(parts)
}

/// The text of a name that differs from all of `names`, given what is left of
/// them. Escapes are taken as they are written, so this keeps out the plain
/// spelling of a name. Without a `spelling` it stands without quotes.
fn differing(names: &[&[char]], spelling: Option<Spelling>) -> Node {
    let mut heads: Vec<char> = names
        .iter()
        .filter_map(|name| name.first().copied())
        .collect();
    heads.sort_unstable();
    heads.dedup();
    // Leave the names at this character, and then write anything.
    let letters = match spelling {
        Some(spelling) => spelling.plain(),
        None => vec![
            (0x2d, 0x2e),
            (0x30, 0x39),
            (0x41, 0x5a),
            (0x5f, 0x5f),
            (0x61, 0x7a),
        ],
    };
    let mut not_here = complement(letters.clone());
    not_here.extend(heads.iter().map(|&c| (u32::from(c), u32::from(c))));
    let mut other = vec![Node::Class(complement(not_here))];
    if spelling.is_some() && !heads.contains(&'\\') {
        other.push(rule("escape"));
    }
    let any = spelling.map_or(Node::Class(letters), Spelling::any);
    let mut choices = vec![Node::Sequence(vec![
        Node::Choice(other),
        repeat(any, 0, None),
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
            differing(&rest, spelling),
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
