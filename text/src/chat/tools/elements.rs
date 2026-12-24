//! Reads arguments that are elements, as MiniMax M3 writes them.
//!
//! Each has the name of the argument, and in it are the items of a list and
//! the members of an object as elements of their own:
//!
//! ```text
//! <city>Oslo</city><days><item>1</item><item>2</item></days>
//! ```
//!
//! Before every tag M3 writes a mark, one token, which tells its tags from
//! those that a text has in it. Nothing in this says of what type a value is,
//! so the tool's schema has to: whether `5` is a number, and an empty element
//! an empty text or a list without items.
//!
//! The arguments become JSON text that only grows while they are written, as
//! `live.rs` wants it. Where a text fits and something else as well, a value
//! is known once it is whole.

use super::{begins, clear_of, scalar, skip};
use crate::grammar::{ITEM, NO_TEXTS, Tags, resolve, takes};
use crate::json::Json;

/// How deep lists and objects may be in one another.
const DEEPEST: usize = 32;

/// Reads the arguments that `text` starts with, for a tool that takes what
/// `parameters` describe: them as JSON, and what follows the call once that
/// has ended. Of text that `grows` the JSON has what is certain, without its
/// end. Of other text it is whole, and ends where the text does. Nothing, if
/// this is no call.
pub(super) fn read<'t>(
    text: &'t str,
    tags: &Tags,
    parameters: Option<&Json>,
    grows: bool,
) -> Option<(String, Option<&'t str>)> {
    let mut reader = Reader {
        tags,
        rest: text,
        grows,
        json: String::new(),
    };
    let place = parameters.map(|parameters| Place {
        document: parameters,
        schema: parameters,
    });
    let whole = reader.members(&End::Call, place, 0)?;
    Some((reader.json, whole.then_some(reader.rest)))
}

/// A schema, and the document that its references point into.
#[derive(Clone, Copy)]
struct Place<'s> {
    document: &'s Json,
    schema: &'s Json,
}

impl<'s> Place<'s> {
    /// Whether a value of the type `kind` fits.
    fn fits(&self, kind: &str) -> bool {
        takes(self.document, self.schema, kind)
    }

    /// The first thing that `find` has for this schema, for what it refers to,
    /// or for one of its parts.
    fn search(
        &self,
        find: &dyn Fn(&'s Json) -> Option<&'s Json>,
        depth: usize,
    ) -> Option<Place<'s>> {
        let at = |schema: &'s Json| Place {
            document: self.document,
            schema,
        };
        if depth > DEEPEST {
            return None;
        }
        if let Some(found) = find(self.schema) {
            return Some(at(found));
        }
        let target = self.schema.get("$ref").and_then(Json::as_str);
        let target = target.and_then(|target| resolve(self.document, target));
        let parts = ["allOf", "anyOf", "oneOf"].into_iter();
        let parts = parts.filter_map(|key| self.schema.get(key)?.as_array());
        let mut all = target.into_iter().chain(parts.flatten());
        all.find_map(|part| at(part).search(find, depth + 1))
    }

    /// What describes the member `name`, if one is known by that name.
    fn member(&self, name: &str) -> Option<Place<'s>> {
        self.search(&|schema| schema.get("properties")?.get(name), 0)
    }

    /// What describes members that the schema has no names for.
    fn others(&self) -> Option<Place<'s>> {
        self.search(&|schema| schema.get("additionalProperties"), 0)
    }

    /// What describes the item `index`.
    fn item(&self, index: usize) -> Option<Place<'s>> {
        let find = |schema: &'s Json| {
            let items = schema.get("prefixItems").or(schema.get("items"))?;
            match items {
                Json::Array(items) => items.get(index),
                items => Some(items),
            }
        };
        self.search(&find, 0)
    }
}

/// Where an element ends.
enum End<'n> {
    /// With the call.
    Call,
    /// With a tag of this name.
    Named(&'n str),
    /// With a tag of any name. That is all that the grammar can ask for where
    /// the name is the model's own.
    Any,
}

struct Reader<'t, 'g> {
    tags: &'g Tags,
    /// What is still to be read.
    rest: &'t str,
    grows: bool,
    /// What was read, as JSON.
    json: String,
}

impl<'t> Reader<'t, '_> {
    /// The members of an object, up to and with their end. Returns whether
    /// that came. Nothing, if these are no elements.
    fn members(&mut self, end: &End, place: Option<Place>, depth: usize) -> Option<bool> {
        self.json.push('{');
        let mut first = true;
        loop {
            if self.ends(end) {
                self.json.push('}');
                return Some(true);
            }
            let Some(name) = self.tag(end)? else {
                return self.stop('}');
            };
            if !std::mem::take(&mut first) {
                self.json.push(',');
            }
            self.json.push_str(&quoted(name));
            self.json.push(':');
            let known = place.and_then(|place| place.member(name));
            let (end, inner) = match known {
                Some(_) => (End::Named(name), known),
                None => (End::Any, place.and_then(|place| place.others())),
            };
            if !self.value(&end, inner, depth + 1)? {
                return self.stop('}');
            }
        }
    }

    /// The items of a list, in the same way.
    fn items(&mut self, end: &End, place: Option<Place>, depth: usize) -> Option<bool> {
        self.json.push('[');
        for index in 0.. {
            if self.ends(end) {
                break;
            }
            let Some(name) = self.tag(end)? else {
                return self.stop(']');
            };
            if name != ITEM {
                return None;
            }
            if index > 0 {
                self.json.push(',');
            }
            let place = place.and_then(|place| place.item(index));
            if !self.value(&End::Named(ITEM), place, depth + 1)? {
                return self.stop(']');
            }
        }
        self.json.push(']');
        Some(true)
    }

    /// The value of an element, up to and with its end.
    fn value(&mut self, end: &End, place: Option<Place>, depth: usize) -> Option<bool> {
        if depth > DEEPEST {
            return None;
        }
        let fits = |kind: &str| place.is_none_or(|place| place.fits(kind));
        let text = !NO_TEXTS.into_iter().any(fits);
        if text {
            return Some(self.text(end));
        }
        let start = self.rest.trim_start();
        let nests = ["array", "object"].into_iter().any(fits);
        let first = start.strip_prefix(self.tags.key.as_str());
        let first = first.filter(|_| nests && !start.starts_with(&self.tags.value));
        if let Some(first) = first {
            // Its first tag tells a list from an object, once it is whole.
            let first = first.split_once(self.tags.keyed[0].as_str());
            let Some((name, _)) = first else {
                self.json.push_str(if self.grows { "" } else { "null" });
                return Some(false);
            };
            self.rest = start;
            let own = place.is_some_and(|place| place.member(ITEM).is_some());
            return match name == ITEM && fits("array") && !own {
                true => self.items(end, place, depth),
                false => self.members(end, place, depth),
            };
        }
        // Anything else is known once it is whole.
        let (written, whole) = match self.split(end) {
            Some((written, rest)) => {
                self.rest = rest;
                (written, true)
            }
            None if self.grows => return Some(false),
            None => (self.clear(&self.tags.key), false),
        };
        let empty = [("string", "\"\""), ("array", "[]"), ("object", "{}")];
        let empty = empty.into_iter().find(|(kind, _)| fits(kind));
        match empty.filter(|_| written.trim().is_empty()) {
            Some((_, empty)) => self.json.push_str(empty),
            None => {
                let place = place.map(|place| (place.document, place.schema));
                self.json.push_str(&scalar(place, written).to_text());
            }
        }
        Some(whole)
    }

    /// A value that is a text whatever it says. It is known as it comes.
    fn text(&mut self, end: &End) -> bool {
        if let Some((text, rest)) = self.split(end) {
            self.json.push_str(&quoted(text));
            self.rest = rest;
            return true;
        }
        let text = match end {
            End::Named(name) => self.clear(&self.tags.end_of(name)),
            _ => self.clear(&self.tags.key),
        };
        self.json.push_str(&quoted(text));
        if self.grows {
            self.json.pop();
        }
        false
    }

    /// What there is of a value whose end is still to come. What may be the
    /// beginning of `marker` is no part of it.
    fn clear(&self, marker: &str) -> &'t str {
        let whole = self.rest.find(marker);
        &self.rest[..whole.unwrap_or_else(|| clear_of(self.rest, marker))]
    }

    /// Whether `end` comes next. If so, that is read.
    fn ends(&mut self, end: &End) -> bool {
        self.rest = self.rest.trim_start();
        let rest = match end {
            End::Call => skip(self.rest, &self.tags.close),
            End::Named(name) => self.rest.strip_prefix(self.tags.end_of(name).as_str()),
            End::Any => {
                let tag = self.rest.strip_prefix(self.tags.value.as_str());
                let tag = tag.and_then(|tag| tag.split_once(self.tags.keyed[0].as_str()));
                tag.map(|(_, rest)| rest)
            }
        };
        if let Some(rest) = rest {
            self.rest = rest;
        }
        rest.is_some()
    }

    /// The name in the tag that comes next. The inner nothing means that the
    /// text ends before that is whole, the outer one that it is no tag.
    fn tag(&mut self, end: &End) -> Option<Option<&'t str>> {
        let Some(after) = self.rest.strip_prefix(self.tags.key.as_str()) else {
            let close = match end {
                End::Call => &self.tags.close,
                _ => &self.tags.key,
            };
            let begun = begins(self.rest, &self.tags.key) || begins(self.rest, close);
            return begun.then_some(None);
        };
        let Some((name, rest)) = after.split_once(self.tags.keyed[0].as_str()) else {
            return Some(None);
        };
        // The end of something else.
        if name.is_empty() || self.rest.starts_with(self.tags.value.as_str()) {
            return None;
        }
        self.rest = rest;
        Some(Some(name))
    }

    /// The text ends inside of a list or an object. Unless more of it is to
    /// come, `bracket` ends that in JSON.
    fn stop(&mut self, bracket: char) -> Option<bool> {
        if !self.grows {
            self.json.push(bracket);
        }
        Some(false)
    }

    /// What is before the end of an element, and what is after it.
    fn split(&self, end: &End) -> Option<(&'t str, &'t str)> {
        let value = self.tags.value.as_str();
        for (at, _) in self.rest.match_indices(value) {
            let after = &self.rest[at + value.len()..];
            let (name, rest) = after.split_once(self.tags.keyed[0].as_str())?;
            if !matches!(end, End::Named(wanted) if *wanted != name) {
                return Some((&self.rest[..at], rest));
            }
        }
        None
    }
}

/// `text` as JSON has it.
fn quoted(text: &str) -> String {
    Json::string(text).to_text()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::Syntax;
    use super::super::held::tests::elements;
    use super::super::live::tests::follow_with;
    use super::*;

    /// What stands before every tag.
    const MARK: &str = "]<]minimax[>[";

    fn minimax() -> Syntax {
        elements(MARK)
    }

    fn tools(properties: &str) -> Arc<Vec<Json>> {
        let text = format!(
            r##"{{"type": "function", "function": {{"name": "edit", "parameters": {{
                "type": "object", "properties": {{{properties}}},
                "$defs": {{"tree": {{"type": "object", "properties": {{
                    "name": {{"type": "string"}},
                    "size": {{"type": "integer"}},
                    "in": {{"type": "array", "items": {{"$ref": "#/$defs/tree"}}}}}}}}}}}}}}}}"##
        );
        Arc::new(vec![Json::parse(&text).unwrap()])
    }

    /// A call with `arguments`, written without the marks before the tags that
    /// stand on lines of their own here, or after another tag.
    fn call(arguments: &str) -> String {
        format!("{MARK}<tool_call>\n{MARK}<invoke name=\"edit\">{arguments}{MARK}</invoke>\n")
    }

    /// `text` with the mark before every tag of these names.
    fn marked(text: &str) -> String {
        text.replace('<', &format!("{MARK}<"))
    }

    /// The arguments in `text`, read whole and while they grow.
    fn arguments(properties: &str, text: &str) -> Option<String> {
        let (syntax, tools) = (minimax(), tools(properties));
        let text = call(text);
        let calls = syntax.read(&text, &tools)?;
        assert_eq!(calls.len(), 1, "{text}");
        follow_with(&syntax, &text, &tools);
        Some(calls[0].arguments.clone())
    }

    #[test]
    fn a_schema_says_what_elements_are() {
        for (properties, text, wanted) in [
            // What llama.cpp tries its own reader with.
            (
                r#""city": {"type": "string"}"#,
                "<city>Tokyo</city>",
                r#"{"city":"Tokyo"}"#,
            ),
            (
                r#""arg": {"type": "integer"}"#,
                "<arg>-14</arg>",
                r#"{"arg":-14}"#,
            ),
            (
                r#""arg": {"type": "number"}"#,
                "<arg>3.14</arg>",
                r#"{"arg":3.14}"#,
            ),
            (
                r#""on": {"type": "boolean"}"#,
                "<on>true</on>",
                r#"{"on":true}"#,
            ),
            ("", "", "{}"),
            (
                r#""ref": {"type": "integer"}, "name": {"type": "string"}"#,
                "<ref>42</ref><name>foo bar</name>",
                r#"{"ref":42,"name":"foo bar"}"#,
            ),
            (
                r#""number": {"type": "object", "properties": {"real": {"type": "number"},
                    "imaginary": {"type": "number"}}}"#,
                "<number><real>1.5</real><imaginary>-2.5</imaginary></number>",
                r#"{"number":{"real":1.5,"imaginary":-2.5}}"#,
            ),
            (
                r#""tags": {"type": "array", "items": {"type": "string"}},
                   "entries": {"type": "array", "items": {"type": "object", "properties": {
                       "id": {"type": "integer"}, "label": {"type": "string"}}}}"#,
                "<tags><item>alpha</item><item>5</item></tags>\
                 <entries><item><id>1</id><label>1</label></item></entries>",
                r#"{"tags":["alpha","5"],"entries":[{"id":1,"label":"1"}]}"#,
            ),
            (
                r#""limit": {"oneOf": [{"type": "integer"},
                    {"type": "object", "properties": {"max": {"type": "integer"}}}]}"#,
                "<limit>5</limit>",
                r#"{"limit":5}"#,
            ),
            (
                r#""limit": {"oneOf": [{"type": "integer"},
                    {"type": "object", "properties": {"max": {"type": "integer"}}}]}"#,
                "<limit><max>10</max></limit>",
                r#"{"limit":{"max":10}}"#,
            ),
            // An object is what it looks like where a text would fit as well.
            (
                r#""label": {"anyOf": [{"type": "string"},
                    {"type": "object", "properties": {"text": {"type": "string"}}}]}"#,
                "<label><text>hi</text></label>",
                r#"{"label":{"text":"hi"}}"#,
            ),
            // An empty element, and white space between tags.
            (
                r#""a": {"type": "string"}, "b": {"type": "array"}, "c": {"type": "object"},
                   "d": {"type": ["array", "null"]}"#,
                "<a></a>\n<b></b>\n <c>\n</c><d></d>",
                r#"{"a":"","b":[],"c":{},"d":[]}"#,
            ),
            // Lists in lists, and objects in a list of themselves.
            (
                r#""rows": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}}"#,
                "<rows><item><item>1</item><item>2</item></item><item></item></rows>",
                r#"{"rows":[[1,2],[]]}"#,
            ),
            (
                r##""root": {"$ref": "#/$defs/tree"}"##,
                "<root><name>1</name><in><item><name>2</name><size>2</size></item>\
                 <item><in></in></item></in></root>",
                r#"{"root":{"name":"1","in":[{"name":"2","size":2},{"in":[]}]}}"#,
            ),
            // A member may be called what the items of a list are.
            (
                r#""order": {"type": "object", "properties": {"item": {"type": "string"}}}"#,
                "<order><item>5</item></order>",
                r#"{"order":{"item":"5"}}"#,
            ),
            // Without a word on types, a value is what it looks like.
            (
                r#""more": {}"#,
                "<more><a>1</a><b><item>x</item><item>null</item></b><c></c></more>",
                r#"{"more":{"a":1,"b":["x",null],"c":""}}"#,
            ),
            (
                "",
                "<new>[1, 2]</new><other>text</other>",
                r#"{"new":[1,2],"other":"text"}"#,
            ),
            (
                r#""env": {"type": "object", "additionalProperties": {"type": "string"}}"#,
                "<env><PORT>80</PORT><a.b>1</a.b></env>",
                r#"{"env":{"PORT":"80","a.b":"1"}}"#,
            ),
        ] {
            let read = arguments(properties, &marked(text));
            assert_eq!(read.as_deref(), Some(wanted), "{text}");
        }
    }

    /// Tags without the mark are part of a text, and so are those with it where
    /// nothing but a text fits. A text grows with each character.
    #[test]
    fn texts_may_have_tags_in_them() {
        let text = format!("<b>1 < 2</b>\n{MARK}<b>{MARK}</b> \"]<] </text>\n");
        let properties = r#""text": {"type": "string"}, "n": {"type": "integer"}"#;
        let written = format!("{MARK}<text>{text}{MARK}</text>{MARK}<n>12{MARK}</n>");
        let json = Json::string(text.as_str()).to_text();
        assert_eq!(
            arguments(properties, &written),
            Some(format!("{{\"text\":{json},\"n\":12}}"))
        );
        let states = follow_with(&minimax(), &call(&written), &tools(properties));
        for state in [
            "{",
            r#"{"text":""#,
            r#"{"text":"<"#,
            r#"{"text":"<b>1 < 2"#,
            &format!("{{\"text\":{json},\"n\":"),
            &format!("{{\"text\":{json},\"n\":12"),
        ] {
            assert!(
                states.iter().any(|known| known == state),
                "{state} in {states:?}"
            );
        }
        // A number is known once it is whole.
        assert!(!states.contains(&format!("{{\"text\":{json},\"n\":1")));
        // The texts in lists and objects grow as well.
        let properties = r#""edits": {"type": "array", "items": {"type": "object",
            "properties": {"old": {"type": "string"}, "new": {"type": "string"}}}}"#;
        let written = marked("<edits><item><old>a b</old><new>c</new></item></edits>");
        let states = follow_with(&minimax(), &call(&written), &tools(properties));
        for state in [
            r#"{"edits":[{"old":"a"#,
            r#"{"edits":[{"old":"a b","new":""#,
            r#"{"edits":[{"old":"a b","new":"c"}"#,
        ] {
            assert!(
                states.iter().any(|known| known == state),
                "{state} in {states:?}"
            );
        }
    }

    /// A call that a limit cut off has what there was of it.
    #[test]
    fn a_call_that_was_cut_ends_where_the_text_does() {
        let properties = r#""a": {"type": "array", "items": {"type": "object", "properties": {
            "b": {"type": "string"}, "c": {"type": "integer"}}}}"#;
        let tools = tools(properties);
        let whole = marked("<a><item><b>x y</b><c>12</c></item></a>");
        for (length, wanted) in [
            (0, "{}"),
            (whole.find("<item").unwrap(), r#"{"a":[]}"#),
            (whole.find(" y").unwrap(), r#"{"a":[{"b":"x"}]}"#),
            (whole.find("2]").unwrap(), r#"{"a":[{"b":"x y","c":1}]}"#),
            (whole.len(), r#"{"a":[{"b":"x y","c":12}]}"#),
        ] {
            let text = call(&whole[..length]);
            let text = &text[..text.rfind(MARK).unwrap()];
            let calls = minimax().read(text, &tools).unwrap();
            assert_eq!(calls[0].arguments, wanted, "{text}");
        }
        // Wherever it is cut, it is JSON.
        let text = call(&whole);
        let named = text.find("\">").unwrap() + 2;
        for end in named..text.len() {
            let calls = minimax().read(&text[..end], &tools);
            let calls = calls.unwrap_or_else(|| panic!("{}", &text[..end]));
            assert!(Json::parse(&calls[0].arguments).is_ok());
        }
        // Text between two elements is no call, and neither is the end of one
        // that never began. One without an end goes on to that of the text.
        let read = |text: &str| minimax().read(&call(&marked(text)), &tools);
        assert_eq!(read("<a></b>").unwrap()[0].arguments, "{\"a\":[]}");
        for text in ["<a></a> and <b>2</b>", "</item>", "<a><item></item>x</a>"] {
            assert!(read(text).is_none(), "{text}");
        }
    }
}
