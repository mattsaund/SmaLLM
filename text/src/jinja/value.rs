//! The values of templates, and how Python would print and compare them.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::rc::Rc;

use super::text::Text;
use crate::json::{Json, Whole};

/// A value.
#[derive(Clone, Debug, Default)]
pub enum Value {
    /// A variable that was never set, or a field that is not there.
    #[default]
    Undefined,
    None,
    Bool(bool),
    /// A whole number. Python's have no end. This is wide enough for ids of
    /// 64 bits with either sign, and for sums of them.
    Int(Whole),
    Float(f64),
    Str(Text),
    List(Rc<RefCell<Vec<Value>>>),
    Tuple(Rc<Vec<Value>>),
    Dict(Rc<RefCell<Dict>>),
    /// An object whose fields can be assigned, from `namespace()`.
    Namespace(Rc<RefCell<Dict>>),
    /// The macro with this number.
    Macro(usize),
    /// A function of the interpreter.
    Function(&'static str),
    /// What `loop` is in a loop.
    Loop(Rc<Loop>),
}

/// Keys and values in the order they were set.
pub type Dict = Vec<(Value, Value)>;

/// The state of a loop, for one item.
#[derive(Debug)]
pub struct Loop {
    pub index: usize,
    pub items: Rc<Vec<Value>>,
    pub depth: usize,
}

impl Value {
    /// Text that the template wrote.
    pub fn own(text: impl Into<String>) -> Value {
        Value::Str(Text::own(text))
    }

    /// Text that came from outside.
    pub fn outside(text: impl Into<String>) -> Value {
        Value::Str(Text::outside(text))
    }

    /// A whole number.
    pub fn int(number: i128) -> Value {
        Value::Int(number.into())
    }

    pub fn list(items: Vec<Value>) -> Value {
        Value::List(Rc::new(RefCell::new(items)))
    }

    /// A dictionary with text keys.
    pub fn dict(items: Vec<(&str, Value)>) -> Value {
        let items = items.into_iter();
        Value::from_dict(items.map(|(key, value)| (Value::own(key), value)).collect())
    }

    pub fn from_dict(items: Dict) -> Value {
        Value::Dict(Rc::new(RefCell::new(items)))
    }

    /// What `json` is, with its texts marked as coming from outside.
    pub fn from_json(json: &Json) -> Value {
        match json {
            Json::Null => Value::None,
            Json::Bool(value) => Value::Bool(*value),
            Json::Whole(number) => Value::Int(*number),
            Json::Number(number) if number.fract() == 0.0 && number.abs() < 1e15 => {
                Value::int(*number as i128)
            }
            Json::Number(number) | Json::Real(number) => Value::Float(*number),
            Json::String(text) => Value::outside(text.as_str()),
            Json::Array(items) => Value::list(items.iter().map(Value::from_json).collect()),
            Json::Object(members) => Value::from_dict(
                members
                    .iter()
                    .map(|(name, value)| (Value::outside(name.as_str()), Value::from_json(value)))
                    .collect(),
            ),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(text) => Some(text.as_str()),
            _ => None,
        }
    }

    pub fn is_undefined(&self) -> bool {
        matches!(self, Value::Undefined)
    }

    /// The name of the type, for messages.
    pub fn kind(&self) -> &'static str {
        match self {
            Value::Undefined => "undefined",
            Value::None => "None",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::List(_) => "list",
            Value::Tuple(_) => "tuple",
            Value::Dict(_) => "dict",
            Value::Namespace(_) => "namespace",
            Value::Macro(_) | Value::Function(_) => "function",
            Value::Loop(_) => "loop",
        }
    }

    /// Whether the value counts as true.
    pub fn truthy(&self) -> bool {
        match self {
            Value::Undefined | Value::None => false,
            Value::Bool(value) => *value,
            Value::Int(value) => value.get() != 0,
            Value::Float(value) => *value != 0.0,
            Value::Str(text) => !text.as_str().is_empty(),
            Value::List(items) => !items.borrow().is_empty(),
            Value::Tuple(items) => !items.is_empty(),
            Value::Dict(items) => !items.borrow().is_empty(),
            Value::Namespace(_) | Value::Macro(_) | Value::Function(_) | Value::Loop(_) => true,
        }
    }

    /// The number it is, if it is one. Booleans count as 0 and 1.
    pub fn number(&self) -> Option<f64> {
        match self {
            Value::Bool(value) => Some(f64::from(u8::from(*value))),
            Value::Int(value) => Some(value.get() as f64),
            Value::Float(value) => Some(*value),
            _ => None,
        }
    }

    /// The whole number it is, if it is one.
    pub fn integer(&self) -> Option<i128> {
        match self {
            Value::Bool(value) => Some(i128::from(*value)),
            Value::Int(value) => Some(value.get()),
            _ => None,
        }
    }

    /// The items of a list, a tuple, the characters of a string, or the keys
    /// of a dictionary.
    pub fn items(&self) -> Option<Vec<Value>> {
        Some(match self {
            Value::Undefined => Vec::new(),
            Value::List(items) => items.borrow().clone(),
            Value::Tuple(items) => items.to_vec(),
            Value::Dict(items) => items.borrow().iter().map(|(key, _)| key.clone()).collect(),
            Value::Str(text) => {
                let whole = text.as_str();
                let ends = whole.char_indices().map(|(at, c)| at..at + c.len_utf8());
                ends.map(|range| Value::Str(text.slice(range))).collect()
            }
            _ => return None,
        })
    }

    /// How many items there are.
    pub fn length(&self) -> Option<usize> {
        Some(match self {
            Value::Undefined => 0,
            Value::List(items) => items.borrow().len(),
            Value::Tuple(items) => items.len(),
            Value::Dict(items) => items.borrow().len(),
            Value::Str(text) => text.as_str().chars().count(),
            _ => return None,
        })
    }

    /// The value of `key` in a dictionary or namespace.
    pub fn get(&self, key: &Value) -> Option<Value> {
        match self {
            Value::Dict(items) | Value::Namespace(items) => items
                .borrow()
                .iter()
                .find(|(known, _)| known.equals(key))
                .map(|(_, value)| value.clone()),
            _ => None,
        }
    }

    /// The value of the field `name` of a dictionary or namespace.
    pub fn field(&self, name: &str) -> Option<Value> {
        match self {
            Value::Dict(items) | Value::Namespace(items) => items
                .borrow()
                .iter()
                .find(|(known, _)| known.as_str() == Some(name))
                .map(|(_, value)| value.clone()),
            _ => None,
        }
    }

    /// Whether the two are equal. Numbers are, whatever their type.
    pub fn equals(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Undefined, Value::Undefined) | (Value::None, Value::None) => true,
            (Value::Str(a), Value::Str(b)) => a.as_str() == b.as_str(),
            (Value::List(a), Value::List(b)) => {
                Rc::ptr_eq(a, b) || same_items(&a.borrow(), &b.borrow())
            }
            (Value::Tuple(a), Value::Tuple(b)) => same_items(a, b),
            (Value::Dict(a), Value::Dict(b)) => {
                let (a, b) = (a.borrow(), b.borrow());
                a.len() == b.len()
                    && a.iter()
                        .all(|(key, value)| b.iter().any(|(k, v)| k.equals(key) && v.equals(value)))
            }
            (Value::Macro(a), Value::Macro(b)) => a == b,
            (Value::Function(a), Value::Function(b)) => a == b,
            (Value::Namespace(a), Value::Namespace(b)) => Rc::ptr_eq(a, b),
            _ => match (self.number(), other.number()) {
                (Some(a), Some(b)) => a == b,
                _ => false,
            },
        }
    }

    /// Which of the two comes first, for values that have an order.
    pub fn order(&self, other: &Value) -> Result<Ordering, String> {
        let unordered = || {
            Err(format!(
                "'{}' and '{}' cannot be compared",
                self.kind(),
                other.kind()
            ))
        };
        match (self, other) {
            (Value::Str(a), Value::Str(b)) => Ok(a.as_str().cmp(b.as_str())),
            (Value::List(a), Value::List(b)) => order_items(&a.borrow(), &b.borrow()),
            (Value::Tuple(a), Value::Tuple(b)) => order_items(a, b),
            _ => match (self.number(), other.number()) {
                (Some(a), Some(b)) => a.partial_cmp(&b).map_or_else(unordered, Ok),
                _ => unordered(),
            },
        }
    }

    /// What `{{ value }}` writes.
    pub fn print(&self) -> Text {
        match self {
            Value::Str(text) => text.clone(),
            Value::Undefined => Text::default(),
            other => {
                let mut out = String::new();
                let mut outside = false;
                other.represent(&mut out, &mut outside, 0);
                Text::like(out, outside)
            }
        }
    }

    /// Writes the value as Python's `repr` does, and notes whether any of it
    /// came from outside.
    fn represent(&self, out: &mut String, outside: &mut bool, depth: usize) {
        if depth > 64 {
            out.push_str("...");
            return;
        }
        let list = |out: &mut String, outside: &mut bool, items: &[Value]| {
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                item.represent(out, outside, depth + 1);
            }
        };
        match self {
            Value::Undefined => out.push_str("Undefined"),
            Value::None => out.push_str("None"),
            Value::Bool(true) => out.push_str("True"),
            Value::Bool(false) => out.push_str("False"),
            Value::Int(value) => out.push_str(&value.to_string()),
            Value::Float(value) => out.push_str(&python_float(*value)),
            Value::Str(text) => {
                *outside |= text.has_outside();
                quote(text.as_str(), out);
            }
            Value::List(items) => {
                out.push('[');
                list(out, outside, &items.borrow());
                out.push(']');
            }
            Value::Tuple(items) => {
                out.push('(');
                list(out, outside, items);
                out.push_str(if items.len() == 1 { ",)" } else { ")" });
            }
            Value::Dict(items) | Value::Namespace(items) => {
                out.push('{');
                for (index, (key, value)) in items.borrow().iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    key.represent(out, outside, depth + 1);
                    out.push_str(": ");
                    value.represent(out, outside, depth + 1);
                }
                out.push('}');
            }
            Value::Macro(_) | Value::Function(_) => out.push_str("<function>"),
            Value::Loop(_) => out.push_str("<loop>"),
        }
    }

    /// Writes the value as `json.dumps` does with these options.
    pub fn dump(&self, options: &Dump) -> Result<Text, String> {
        let mut out = String::new();
        let mut outside = false;
        self.dump_to(&mut out, &mut outside, options, 0)?;
        Ok(Text::like(out, outside))
    }

    fn dump_to(
        &self,
        out: &mut String,
        outside: &mut bool,
        options: &Dump,
        depth: usize,
    ) -> Result<(), String> {
        if depth > 64 {
            return Err("a value is nested too deep for JSON".to_string());
        }
        // A new line for each item, when there is an indentation.
        let line = |out: &mut String, depth: usize| {
            if let Some(indent) = options.indent {
                out.push('\n');
                out.extend(std::iter::repeat_n(' ', indent * depth));
            }
        };
        match self {
            Value::None => out.push_str("null"),
            Value::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
            Value::Int(value) => out.push_str(&value.to_string()),
            Value::Float(value) => out.push_str(&python_float(*value)),
            Value::Str(text) => {
                *outside |= text.has_outside();
                options.string(text.as_str(), out);
            }
            Value::List(_) | Value::Tuple(_) => {
                let items = self.items().unwrap_or_default();
                if items.is_empty() {
                    out.push_str("[]");
                    return Ok(());
                }
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(&options.between);
                    }
                    line(out, depth + 1);
                    item.dump_to(out, outside, options, depth + 1)?;
                }
                line(out, depth);
                out.push(']');
            }
            Value::Dict(items) | Value::Namespace(items) => {
                let mut items: Dict = items.borrow().clone();
                if items.is_empty() {
                    out.push_str("{}");
                    return Ok(());
                }
                if options.sort {
                    items.sort_by(|a, b| a.0.order(&b.0).unwrap_or(Ordering::Equal));
                }
                out.push('{');
                for (index, (key, value)) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(&options.between);
                    }
                    line(out, depth + 1);
                    // Keys are text in JSON, whatever they are here.
                    match key {
                        Value::Str(_) => key.dump_to(out, outside, options, depth + 1)?,
                        other => {
                            let mut text = String::new();
                            other.dump_to(&mut text, outside, options, depth + 1)?;
                            options.string(&text, out);
                        }
                    }
                    out.push_str(&options.after_key);
                    value.dump_to(out, outside, options, depth + 1)?;
                }
                line(out, depth);
                out.push('}');
            }
            other => return Err(format!("'{}' is nothing JSON can hold", other.kind())),
        }
        Ok(())
    }
}

/// How JSON is written.
pub struct Dump {
    pub indent: Option<usize>,
    pub between: String,
    pub after_key: String,
    pub sort: bool,
    pub ascii: bool,
}

impl Dump {
    /// A JSON string.
    fn string(&self, text: &str, out: &mut String) {
        out.push('"');
        for c in text.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                c if (c as u32) < 0x20 || (self.ascii && c > '~') => {
                    let mut units = [0; 2];
                    for unit in c.encode_utf16(&mut units) {
                        out.push_str(&format!("\\u{unit:04x}"));
                    }
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }
}

fn same_items(a: &[Value], b: &[Value]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.equals(b))
}

fn order_items(a: &[Value], b: &[Value]) -> Result<Ordering, String> {
    for (a, b) in a.iter().zip(b) {
        if !a.equals(b) {
            return a.order(b);
        }
    }
    Ok(a.len().cmp(&b.len()))
}

/// A string as Python quotes it.
fn quote(text: &str, out: &mut String) {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => out.extend(['\\', c]),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
}

/// A float as Python prints it: the shortest digits that read back as the
/// same number, with a point or an exponent.
pub fn python_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let size = value.abs();
    if size != 0.0 && !(1e-4..1e16).contains(&size) {
        // Python writes at least two digits of the exponent, and its sign.
        let text = format!("{value:e}");
        let (digits, exponent) = text.split_once('e').unwrap_or((&text, "0"));
        let (sign, exponent) = match exponent.strip_prefix('-') {
            Some(exponent) => ('-', exponent),
            None => ('+', exponent),
        };
        return format!("{digits}e{sign}{exponent:0>2}");
    }
    let text = format!("{value}");
    if text.contains('.') {
        text
    } else {
        text + ".0"
    }
}
