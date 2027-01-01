//! Filters, tests, methods and functions.

use std::cmp::Ordering;
use std::rc::Rc;

use super::clock;
use super::eval::{MAX_ITEMS, Outcome, contains, insert, namespace};
use super::text::{Builder, Text};
use super::value::{Dump, Value, python_float};

/// The arguments of a call.
#[derive(Default)]
pub struct Args {
    pub positional: Vec<Value>,
    pub named: Vec<(String, Value)>,
}

impl Args {
    /// The argument at `index`, or the one called `name`.
    fn get(&self, index: usize, name: &str) -> Option<&Value> {
        self.positional.get(index).or_else(|| {
            let named = self.named.iter().find(|(known, _)| known == name);
            named.map(|(_, value)| value)
        })
    }

    fn truthy(&self, index: usize, name: &str) -> bool {
        self.get(index, name).is_some_and(Value::truthy)
    }

    fn integer(&self, index: usize, name: &str) -> Option<i128> {
        self.get(index, name).and_then(Value::integer)
    }

    /// The text of an argument that has to be there.
    fn text(&self, index: usize, name: &str) -> Outcome<Text> {
        match self.get(index, name) {
            Some(Value::Str(text)) => Ok(text.clone()),
            Some(other) => Err(format!("'{name}' is a '{}', not text", other.kind())),
            None => Err(format!("'{name}' is missing")),
        }
    }

    /// The arguments from `index` on.
    fn after(&self, index: usize) -> Args {
        Args {
            positional: self.positional.iter().skip(index).cloned().collect(),
            named: self.named.clone(),
        }
    }
}

/// The items of a value that has some.
fn items(value: &Value) -> Outcome<Vec<Value>> {
    value
        .items()
        .ok_or_else(|| format!("a '{}' has no items", value.kind()))
}

/// The items of a value, or nothing for one that counts as false, which the
/// filters that go over items one by one let through.
fn items_if_any(value: &Value) -> Outcome<Vec<Value>> {
    match value.truthy() {
        true => items(value),
        false => Ok(Vec::new()),
    }
}

/// The field, or fields of fields, that a filter's `attribute` names.
fn attribute(value: &Value, path: &Value) -> Value {
    let Some(path) = path.as_str() else {
        return match path.integer().and_then(|at| usize::try_from(at).ok()) {
            Some(at) => items(value).ok().and_then(|items| items.get(at).cloned()),
            None => None,
        }
        .unwrap_or_default();
    };
    let mut value = value.clone();
    for part in path.split('.') {
        value = match part.parse::<usize>() {
            Ok(at) => items(&value).ok().and_then(|items| items.get(at).cloned()),
            Err(_) => value.field(part),
        }
        .unwrap_or_default();
    }
    value
}

/// Applies a filter.
pub fn filter(name: &str, value: Value, args: &Args) -> Outcome<Value> {
    let text = || value.print();
    Ok(match name {
        "safe" | "string" => Value::Str(text()),
        "list" => Value::list(items(&value)?),
        "length" | "count" => match value.length() {
            Some(length) => Value::int(length as i128),
            None => return Err(format!("a '{}' has no length", value.kind())),
        },
        "default" | "d" => {
            let unset = value.is_undefined() || (args.truthy(1, "boolean") && !value.truthy());
            match unset {
                true => args
                    .get(0, "default_value")
                    .cloned()
                    .unwrap_or(Value::own("")),
                false => value,
            }
        }
        "trim" => {
            let text = text();
            let trimmed = strip(&text, args.get(0, "chars"), true, true)?;
            Value::Str(trimmed)
        }
        "upper" | "lower" | "capitalize" | "title" => {
            return method(&Value::Str(text()), name, &Args::default());
        }
        "replace" => {
            let (old, new) = (args.text(0, "old")?, args.text(1, "new")?);
            let most = args.integer(2, "count").filter(|&count| count >= 0);
            Value::Str(replace(&text(), &old, &new, most))
        }
        "tojson" => {
            let indent = args
                .integer(usize::MAX, "indent")
                .or(args.integer(0, "indent"));
            let indent = indent.and_then(|indent| usize::try_from(indent.min(16)).ok());
            let between = if indent.is_some() { "," } else { ", " };
            let mut dump = Dump {
                indent,
                between: between.to_string(),
                after_key: ": ".to_string(),
                sort: args.truthy(usize::MAX, "sort_keys"),
                ascii: args.truthy(usize::MAX, "ensure_ascii"),
            };
            if let Some(pair) = args.get(usize::MAX, "separators") {
                let pair = items(pair)?;
                if let [Value::Str(between), Value::Str(after_key)] = &pair[..] {
                    dump.between = between.as_str().to_string();
                    dump.after_key = after_key.as_str().to_string();
                }
            }
            Value::Str(value.dump(&dump)?)
        }
        "items" => match &value {
            Value::Undefined => Value::list(Vec::new()),
            Value::Dict(_) => pairs(&value),
            other => return Err(format!("a '{}' has no items", other.kind())),
        },
        "dictsort" => {
            let by_value = args.get(1, "by").and_then(Value::as_str) == Some("value");
            let column = Value::int(i128::from(by_value));
            let sorted = sort(
                items(&pairs(&value))?,
                Some(&column),
                args.truthy(0, "case_sensitive"),
                args.truthy(2, "reverse"),
            )?;
            Value::list(sorted)
        }
        "first" => items(&value)?.into_iter().next().unwrap_or_default(),
        "last" => items(&value)?.pop().unwrap_or_default(),
        "join" => {
            let between = match args.get(0, "d") {
                Some(between) => between.print(),
                None => Text::default(),
            };
            let mut parts = items(&value)?;
            if let Some(path) = args.get(1, "attribute") {
                parts = parts.iter().map(|item| attribute(item, path)).collect();
            }
            Value::Str(join(&parts, &between))
        }
        "reverse" => match &value {
            Value::Str(text) => {
                Value::Str(text.changed(|text| text.chars().rev().collect::<String>()))
            }
            _ => {
                let mut items = items(&value)?;
                items.reverse();
                Value::list(items)
            }
        },
        "sort" => {
            let path = args.get(2, "attribute");
            let (reverse, case) = (args.truthy(0, "reverse"), args.truthy(1, "case_sensitive"));
            Value::list(sort(items(&value)?, path, case, reverse)?)
        }
        "unique" => {
            let path = args.get(1, "attribute");
            let case = args.truthy(0, "case_sensitive");
            let mut seen: Vec<Value> = Vec::new();
            let mut kept = Vec::new();
            for item in items(&value)? {
                let key = sort_key(&item, path, case);
                if !seen.iter().any(|known| known.equals(&key)) {
                    seen.push(key);
                    kept.push(item);
                }
            }
            Value::list(kept)
        }
        "min" | "max" => {
            let path = args.get(1, "attribute");
            let case = args.truthy(0, "case_sensitive");
            let sorted = sort(items(&value)?, path, case, name == "max")?;
            sorted.into_iter().next().unwrap_or_default()
        }
        "sum" => {
            let mut total = args.get(1, "start").cloned().unwrap_or(Value::int(0));
            for item in items(&value)? {
                let item = match args.get(0, "attribute") {
                    Some(path) => attribute(&item, path),
                    None => item,
                };
                total = match (&total, &item) {
                    (Value::Int(a), Value::Int(b)) => {
                        let sum = a.get().checked_add(b.get());
                        Value::int(sum.ok_or("a number is out of range")?)
                    }
                    _ => match (total.number(), item.number()) {
                        (Some(a), Some(b)) => Value::Float(a + b),
                        _ => return Err(format!("a sum with a '{}'", item.kind())),
                    },
                };
            }
            total
        }
        "map" => {
            let mapped = items_if_any(&value)?.into_iter().map(|item| {
                if let Some(path) = args.named.iter().find(|(name, _)| name == "attribute") {
                    let found = attribute(&item, &path.1);
                    let default = args.named.iter().find(|(name, _)| name == "default");
                    return Ok(match default {
                        Some((_, default)) if found.is_undefined() => default.clone(),
                        _ => found,
                    });
                }
                let name = args.text(0, "filter")?;
                filter(name.as_str(), item, &args.after(1))
            });
            Value::list(mapped.collect::<Outcome<Vec<_>>>()?)
        }
        "select" | "reject" | "selectattr" | "rejectattr" => {
            let by_field = name.ends_with("attr");
            let path = by_field.then(|| args.get(0, "attribute")).flatten();
            let at = usize::from(by_field);
            let mut kept = Vec::new();
            for item in items_if_any(&value)? {
                let tested = match path {
                    Some(path) => attribute(&item, path),
                    None => item.clone(),
                };
                let passed = match args.positional.get(at) {
                    Some(Value::Str(name)) => test(name.as_str(), &tested, &args.after(at + 1))?,
                    Some(other) => return Err(format!("a '{}' is no test", other.kind())),
                    None => tested.truthy(),
                };
                if passed == name.starts_with("select") {
                    kept.push(item);
                }
            }
            Value::list(kept)
        }
        "groupby" => {
            let path = args
                .get(0, "attribute")
                .ok_or("groupby needs an attribute")?;
            let mut groups: Vec<(Value, Vec<Value>)> = Vec::new();
            for item in sort(items(&value)?, Some(path), false, false)? {
                let key = attribute(&item, path);
                match groups.iter_mut().find(|(known, _)| known.equals(&key)) {
                    Some((_, group)) => group.push(item),
                    None => groups.push((key, vec![item])),
                }
            }
            let groups = groups.into_iter();
            Value::list(
                groups
                    .map(|(key, group)| Value::Tuple(Rc::new(vec![key, Value::list(group)])))
                    .collect(),
            )
        }
        "batch" | "slice" => {
            let count = args.integer(0, "linecount").filter(|&count| count > 0);
            let count = count.ok_or("a count is missing")? as usize;
            let items = items(&value)?;
            let fill = args.get(1, "fill_with");
            let mut parts: Vec<Vec<Value>> = if name == "batch" {
                items.chunks(count).map(<[Value]>::to_vec).collect()
            } else {
                // As even as it goes, the first ones with one more.
                let (each, more) = (items.len() / count, items.len() % count);
                let mut rest = &items[..];
                let sizes = (0..count.min(MAX_ITEMS)).map(|part| each + usize::from(part < more));
                sizes
                    .map(|size| {
                        let (part, after) = rest.split_at(size);
                        rest = after;
                        part.to_vec()
                    })
                    .collect()
            };
            if let Some(fill) = fill {
                let size = parts.iter().map(Vec::len).max().unwrap_or(0);
                let size = if name == "batch" {
                    count.min(MAX_ITEMS)
                } else {
                    size
                };
                parts
                    .iter_mut()
                    .filter(|part| part.len() < size)
                    .for_each(|part| part.resize(size, fill.clone()));
            }
            Value::list(parts.into_iter().map(Value::list).collect())
        }
        "int" => {
            let default = args.get(0, "default").cloned().unwrap_or(Value::int(0));
            match &value {
                Value::Float(number) => Value::int(*number as i128),
                Value::Str(text) => {
                    let text = text.as_str().trim();
                    // Python's whole numbers have no end. A text whose
                    // number does not fit in 128 bits gives the default,
                    // where its float would be cut off.
                    let fits = |value: &f64| value.abs() < 1.7e38;
                    match (text.parse::<i128>(), text.parse::<f64>()) {
                        (Ok(value), _) => Value::int(value),
                        (_, Ok(value)) if fits(&value) => Value::int(value as i128),
                        _ => default,
                    }
                }
                other => other.integer().map_or(default, Value::int),
            }
        }
        "float" => {
            let default = args.get(0, "default").cloned().unwrap_or(Value::Float(0.0));
            match &value {
                Value::Str(text) => text.as_str().trim().parse().map_or(default, Value::Float),
                other => other.number().map_or(default, Value::Float),
            }
        }
        "abs" => match &value {
            Value::Float(number) => Value::Float(number.abs()),
            other => {
                let whole = other.integer().and_then(i128::checked_abs);
                Value::int(whole.ok_or_else(|| format!("abs of a '{}'", other.kind()))?)
            }
        },
        "round" => {
            let number = value.number().ok_or("only numbers can be rounded")?;
            let scale =
                10f64.powi(args.integer(0, "precision").unwrap_or(0).clamp(-300, 300) as i32);
            let method = args.get(1, "method").and_then(Value::as_str);
            let scaled = number * scale;
            Value::Float(match method {
                Some("ceil") => scaled.ceil() / scale,
                Some("floor") => scaled.floor() / scale,
                _ => scaled.round_ties_even() / scale,
            })
        }
        "indent" => {
            let width = match args.get(0, "width") {
                Some(Value::Str(text)) => text.as_str().to_string(),
                Some(other) => " ".repeat(other.integer().unwrap_or(4).clamp(0, 256) as usize),
                None => "    ".to_string(),
            };
            let (first, blank) = (args.truthy(1, "first"), args.truthy(2, "blank"));
            Value::Str(text().changed(|text| {
                let mut out = String::new();
                for (index, line) in text.split('\n').enumerate() {
                    if index > 0 {
                        out.push('\n');
                    }
                    if (index > 0 || first) && (blank || !line.is_empty()) {
                        out.push_str(&width);
                    }
                    out.push_str(line);
                }
                out
            }))
        }
        "escape" | "e" => Value::Str(text().changed(|text| {
            text.replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('\'', "&#39;")
                .replace('"', "&#34;")
        })),
        "wordcount" => Value::int(text().as_str().split_whitespace().count() as i128),
        "format" => Value::Str(percent_format(&text(), &args.positional)?),
        "attr" => attribute(&value, args.get(0, "name").unwrap_or(&Value::Undefined)),
        _ => return Err(format!("unknown filter '{name}'")),
    })
}

/// Runs a test.
pub fn test(name: &str, value: &Value, args: &Args) -> Outcome<bool> {
    let other = || args.positional.first().cloned().unwrap_or_default();
    let order = || value.order(&other());
    Ok(match name {
        "defined" => !value.is_undefined(),
        "undefined" => value.is_undefined(),
        "none" => matches!(value, Value::None),
        "boolean" => matches!(value, Value::Bool(_)),
        "true" => matches!(value, Value::Bool(true)),
        "false" => matches!(value, Value::Bool(false)),
        "string" => matches!(value, Value::Str(_)),
        "mapping" => matches!(value, Value::Dict(_)),
        "number" => value.number().is_some(),
        "integer" => matches!(value, Value::Int(_)),
        "float" => matches!(value, Value::Float(_)),
        "callable" => matches!(value, Value::Macro(_) | Value::Function(_)),
        "iterable" => value.items().is_some(),
        "sequence" => value.items().is_some() && !value.is_undefined(),
        "equalto" | "eq" | "==" => value.equals(&other()),
        "ne" | "!=" => !value.equals(&other()),
        "lt" | "lessthan" | "<" => order()?.is_lt(),
        "le" | "<=" => order()?.is_le(),
        "gt" | "greaterthan" | ">" => order()?.is_gt(),
        "ge" | ">=" => order()?.is_ge(),
        "in" => contains(&other(), value)?,
        "sameas" => value.kind() == other().kind() && value.equals(&other()),
        "odd" | "even" | "divisibleby" => {
            let whole = value.integer();
            let whole = whole.ok_or_else(|| format!("a '{}' is no whole number", value.kind()))?;
            match name {
                "odd" => whole % 2 != 0,
                "even" => whole % 2 == 0,
                _ => match other().integer() {
                    Some(0) | None => return Err("division by zero".to_string()),
                    Some(divisor) => whole.checked_rem(divisor) == Some(0),
                },
            }
        }
        "lower" => value.print().as_str().to_lowercase() == value.print().as_str(),
        "upper" => value.print().as_str().to_uppercase() == value.print().as_str(),
        _ => return Err(format!("unknown test '{name}'")),
    })
}

/// Calls a function of the interpreter.
pub fn function(name: &str, args: Args) -> Outcome<Value> {
    let fields = |args: Args| {
        let named = args.named.into_iter();
        named.map(|(name, value)| (Value::own(name), value))
    };
    Ok(match name {
        "namespace" | "dict" => {
            let mut all = Vec::new();
            for given in &args.positional {
                for pair in items(&pairs(given))? {
                    if let [key, value] = &items(&pair)?[..] {
                        insert(&mut all, key.clone(), value.clone());
                    }
                }
            }
            for (key, value) in fields(args) {
                insert(&mut all, key, value);
            }
            match name {
                "dict" => Value::from_dict(all),
                _ => namespace(all),
            }
        }
        "raise_exception" => {
            let message = args
                .positional
                .first()
                .map(Value::print)
                .unwrap_or_default();
            return Err(message.as_str().to_string());
        }
        "range" => {
            let numbers: Option<Vec<i128>> = args.positional.iter().map(Value::integer).collect();
            let (start, stop, step) = match numbers.as_deref() {
                Some(&[stop]) => (0, stop, 1),
                Some(&[start, stop]) => (start, stop, 1),
                Some(&[start, stop, step]) if step != 0 => (start, stop, step),
                _ => return Err("range() takes whole numbers".to_string()),
            };
            let mut numbers = Vec::new();
            let mut at = start;
            while (step > 0 && at < stop) || (step < 0 && at > stop) {
                if numbers.len() >= MAX_ITEMS {
                    return Err("a range is too long".to_string());
                }
                numbers.push(Value::int(at));
                at = at.saturating_add(step);
            }
            Value::list(numbers)
        }
        "strftime_now" => Value::own(clock::now(args.text(0, "format")?.as_str())),
        _ => return Err(format!("unknown function '{name}'")),
    })
}

/// Calls a method of a value.
pub fn method(value: &Value, name: &str, args: &Args) -> Outcome<Value> {
    let unknown = || Err(format!("a '{}' has no method '{name}'", value.kind()));
    match value {
        Value::Str(text) => text_method(text, name, args),
        Value::Dict(dict) => Ok(match name {
            "items" => pairs(value),
            "keys" => Value::list(value.items().unwrap_or_default()),
            "values" => Value::list(dict.borrow().iter().map(|(_, v)| v.clone()).collect()),
            "get" => {
                let key = args.get(0, "key").unwrap_or(&Value::Undefined);
                let default = args.get(1, "default").cloned();
                value.get(key).or(default).unwrap_or(Value::None)
            }
            "copy" => Value::from_dict(dict.borrow().clone()),
            "update" => {
                let mut more = Vec::new();
                for given in &args.positional {
                    if let Value::Dict(given) = given {
                        more.extend(given.borrow().iter().cloned());
                    }
                }
                let named = args.named.iter();
                more.extend(named.map(|(key, value)| (Value::own(key.as_str()), value.clone())));
                let mut dict = dict.borrow_mut();
                more.into_iter()
                    .for_each(|(key, value)| insert(&mut dict, key, value));
                Value::None
            }
            "pop" => {
                let key = args.get(0, "key").unwrap_or(&Value::Undefined);
                let mut dict = dict.borrow_mut();
                match dict.iter().position(|(known, _)| known.equals(key)) {
                    Some(at) => dict.remove(at).1,
                    None => args.get(1, "default").cloned().unwrap_or(Value::None),
                }
            }
            "setdefault" => {
                let key = args.get(0, "key").cloned().unwrap_or_default();
                let default = args.get(1, "default").cloned().unwrap_or(Value::None);
                let known = value.get(&key);
                known.unwrap_or_else(|| {
                    dict.borrow_mut().push((key, default.clone()));
                    default
                })
            }
            _ => return unknown(),
        }),
        Value::List(list) => {
            let first = || args.positional.first().cloned().unwrap_or_default();
            let room = |list: &[Value]| match list.len() < MAX_ITEMS {
                true => Ok(()),
                false => Err("a list is too long".to_string()),
            };
            Ok(match name {
                "append" => {
                    room(&list.borrow())?;
                    list.borrow_mut().push(first());
                    Value::None
                }
                "extend" => {
                    let more = items(&first())?;
                    room(&list.borrow())?;
                    list.borrow_mut().extend(more);
                    Value::None
                }
                "insert" => {
                    room(&list.borrow())?;
                    let mut list = list.borrow_mut();
                    let length = list.len() as i128;
                    let at = args.integer(0, "index").unwrap_or(0);
                    let at = (if at < 0 { at + length } else { at }).clamp(0, length);
                    list.insert(
                        at as usize,
                        args.positional.get(1).cloned().unwrap_or_default(),
                    );
                    Value::None
                }
                "pop" => {
                    let mut list = list.borrow_mut();
                    let length = list.len() as i128;
                    let at = args.integer(0, "index").unwrap_or(-1);
                    let at = if at < 0 { at + length } else { at };
                    if !(0..length).contains(&at) {
                        return Err("pop from a list without that item".to_string());
                    }
                    list.remove(at as usize)
                }
                "reverse" => {
                    list.borrow_mut().reverse();
                    Value::None
                }
                "copy" => Value::list(list.borrow().clone()),
                "count" => {
                    let item = first();
                    let list = list.borrow();
                    Value::int(list.iter().filter(|known| known.equals(&item)).count() as i128)
                }
                "index" => {
                    let item = first();
                    let at = list.borrow().iter().position(|known| known.equals(&item));
                    Value::int(at.ok_or("the item is not in the list")? as i128)
                }
                _ => return unknown(),
            })
        }
        Value::Loop(state) if name == "cycle" => {
            let count = args.positional.len().max(1);
            let picked = args.positional.get(state.index % count);
            Ok(picked.cloned().unwrap_or_default())
        }
        _ => unknown(),
    }
}

/// Calls a method of a text.
fn text_method(text: &Text, name: &str, args: &Args) -> Outcome<Value> {
    let whole = text.as_str();
    let all = |test: fn(char) -> bool| Value::Bool(!whole.is_empty() && whole.chars().all(test));
    let part = |sub: &str| Value::Str(text.part(sub));
    Ok(match name {
        "strip" => Value::Str(strip(text, args.get(0, "chars"), true, true)?),
        "lstrip" => Value::Str(strip(text, args.get(0, "chars"), true, false)?),
        "rstrip" => Value::Str(strip(text, args.get(0, "chars"), false, true)?),
        "upper" => Value::Str(text.changed(str::to_uppercase)),
        "lower" => Value::Str(text.changed(str::to_lowercase)),
        "capitalize" => Value::Str(text.changed(capitalize)),
        "title" => Value::Str(text.changed(|text| {
            let mut out = String::new();
            let mut inside = false;
            for c in text.chars() {
                match inside {
                    true => out.extend(c.to_lowercase()),
                    false => out.extend(c.to_uppercase()),
                }
                inside = c.is_alphabetic();
            }
            out
        })),
        "startswith" | "endswith" => {
            let given = args.get(0, "prefix").cloned().unwrap_or_default();
            let options = match &given {
                Value::Tuple(options) => options.to_vec(),
                other => vec![other.clone()],
            };
            let mut found = false;
            for option in options {
                let option = option.as_str().ok_or("a text is missing")?.to_string();
                found |= match name {
                    "startswith" => whole.starts_with(&option),
                    _ => whole.ends_with(&option),
                };
            }
            Value::Bool(found)
        }
        "split" | "rsplit" => {
            let most = args.integer(1, "maxsplit").filter(|&most| most >= 0);
            let most = most.map_or(usize::MAX, |most| most as usize);
            let parts: Vec<&str> = match args.get(0, "sep") {
                None | Some(Value::None) if most == usize::MAX => {
                    whole.split_whitespace().collect()
                }
                None | Some(Value::None) => {
                    // White space around the rest goes too.
                    let trimmed = whole.trim();
                    let mut parts = Vec::new();
                    let mut rest = trimmed;
                    while parts.len() < most {
                        let Some(at) = rest.find(char::is_whitespace) else {
                            break;
                        };
                        parts.push(&rest[..at]);
                        rest = rest[at..].trim_start();
                    }
                    if !rest.is_empty() {
                        parts.push(rest);
                    }
                    parts
                }
                Some(Value::Str(sep)) if !sep.as_str().is_empty() => {
                    let sep = sep.as_str();
                    let limit = most.saturating_add(1);
                    if name == "split" {
                        whole.splitn(limit, sep).collect()
                    } else {
                        let mut parts: Vec<&str> = whole.rsplitn(limit, sep).collect();
                        parts.reverse();
                        parts
                    }
                }
                _ => return Err("split() needs a separator".to_string()),
            };
            if parts.len() > MAX_ITEMS {
                return Err("a list is too long".to_string());
            }
            Value::list(parts.into_iter().map(part).collect())
        }
        "splitlines" => Value::list(whole.lines().map(part).collect()),
        "partition" | "rpartition" => {
            let sep = args.text(0, "sep")?;
            let found = match name {
                "partition" => whole.find(sep.as_str()),
                _ => whole.rfind(sep.as_str()),
            };
            let empty = || Value::own("");
            let parts = match (found, name) {
                (Some(at), _) => {
                    let after = at + sep.as_str().len();
                    vec![
                        part(&whole[..at]),
                        part(&whole[at..after]),
                        part(&whole[after..]),
                    ]
                }
                (None, "partition") => vec![Value::Str(text.clone()), empty(), empty()],
                _ => vec![empty(), empty(), Value::Str(text.clone())],
            };
            Value::Tuple(Rc::new(parts))
        }
        "replace" => {
            let most = args.integer(2, "count").filter(|&count| count >= 0);
            Value::Str(replace(
                text,
                &args.text(0, "old")?,
                &args.text(1, "new")?,
                most,
            ))
        }
        "find" | "rfind" | "index" => {
            let sub = args.text(0, "sub")?;
            let found = match name {
                "rfind" => whole.rfind(sub.as_str()),
                _ => whole.find(sub.as_str()),
            };
            match found {
                Some(at) => Value::int(whole[..at].chars().count() as i128),
                None if name == "index" => return Err("the text is not in it".to_string()),
                None => Value::int(-1),
            }
        }
        "count" => {
            let sub = args.text(0, "sub")?;
            Value::int(match sub.as_str().is_empty() {
                true => whole.chars().count() as i128 + 1,
                false => whole.matches(sub.as_str()).count() as i128,
            })
        }
        "join" => {
            let parts = items(args.positional.first().unwrap_or(&Value::Undefined))?;
            Value::Str(join(&parts, text))
        }
        "removeprefix" => {
            let prefix = args.text(0, "prefix")?;
            part(whole.strip_prefix(prefix.as_str()).unwrap_or(whole))
        }
        "removesuffix" => {
            let suffix = args.text(0, "suffix")?;
            part(whole.strip_suffix(suffix.as_str()).unwrap_or(whole))
        }
        "isdigit" | "isnumeric" | "isdecimal" => all(char::is_numeric),
        "isalpha" => all(char::is_alphabetic),
        "isalnum" => all(char::is_alphanumeric),
        "isspace" => all(char::is_whitespace),
        "isupper" => Value::Bool(
            whole.chars().any(char::is_uppercase) && !whole.chars().any(char::is_lowercase),
        ),
        "islower" => Value::Bool(
            whole.chars().any(char::is_lowercase) && !whole.chars().any(char::is_uppercase),
        ),
        "zfill" | "ljust" | "rjust" | "center" => {
            let width = args.integer(0, "width").unwrap_or(0).clamp(0, 65_536) as usize;
            let missing = width.saturating_sub(whole.chars().count());
            let fill = match args.get(1, "fillchar") {
                _ if name == "zfill" => "0".to_string(),
                Some(fill) => fill.print().as_str().to_string(),
                None => " ".to_string(),
            };
            let left = match name {
                "ljust" => 0,
                "center" => missing / 2 + (missing & width & 1),
                _ => missing,
            };
            Value::Str(text.changed(|text| {
                let (sign, digits) = match text.strip_prefix(['-', '+']) {
                    Some(digits) if name == "zfill" => text.split_at(text.len() - digits.len()),
                    _ => ("", text),
                };
                [
                    sign,
                    &fill.repeat(left),
                    digits,
                    &fill.repeat(missing - left),
                ]
                .concat()
            }))
        }
        "format" => Value::Str(brace_format(text, args)?),
        _ => return Err(format!("a text has no method '{name}'")),
    })
}

/// The pairs of a dictionary, as a list of tuples.
fn pairs(value: &Value) -> Value {
    let Value::Dict(dict) = value else {
        return Value::list(Vec::new());
    };
    let dict = dict.borrow();
    let pairs = dict.iter();
    Value::list(
        pairs
            .map(|(key, value)| Value::Tuple(Rc::new(vec![key.clone(), value.clone()])))
            .collect(),
    )
}

/// Cuts white space, or the given characters, off the ends of a text.
fn strip(text: &Text, chars: Option<&Value>, left: bool, right: bool) -> Outcome<Text> {
    let chars: Option<Vec<char>> = match chars {
        None | Some(Value::None | Value::Undefined) => None,
        Some(Value::Str(chars)) => Some(chars.as_str().chars().collect()),
        Some(other) => return Err(format!("strip() of a '{}'", other.kind())),
    };
    let cut = |c: char| match &chars {
        Some(chars) => chars.contains(&c),
        None => c.is_whitespace(),
    };
    let mut part = text.as_str();
    if left {
        part = part.trim_start_matches(cut);
    }
    if right {
        part = part.trim_end_matches(cut);
    }
    Ok(text.part(part))
}

fn capitalize(text: &str) -> String {
    let mut chars = text.chars();
    let first = chars.next().map(|c| c.to_uppercase().collect::<String>());
    first.unwrap_or_default() + &chars.as_str().to_lowercase()
}

/// A text with `old` replaced, at most `most` times. What came from outside
/// is told apart for as long as the pieces are.
fn replace(text: &Text, old: &Text, new: &Text, most: Option<i128>) -> Text {
    let whole = text.as_str();
    let most = most.map_or(usize::MAX, |most| most as usize);
    let mut out = Builder::default();
    if old.as_str().is_empty() {
        // Between all characters, as Python does it.
        let mut left = most;
        let mut at = 0;
        for c in whole.chars() {
            if left > 0 {
                out.push(new);
                left -= 1;
            }
            out.push(&text.slice(at..at + c.len_utf8()));
            at += c.len_utf8();
        }
        if left > 0 {
            out.push(new);
        }
        return out.finish();
    }
    let mut at = 0;
    for (found, _) in whole.match_indices(old.as_str()).take(most) {
        out.push(&text.slice(at..found));
        out.push(new);
        at = found + old.as_str().len();
    }
    out.push(&text.slice(at..whole.len()));
    out.finish()
}

/// Texts with another one between them.
fn join(parts: &[Value], between: &Text) -> Text {
    let mut out = Builder::default();
    for (index, part) in parts.iter().enumerate() {
        if index > 0 {
            out.push(between);
        }
        out.push(&part.print());
    }
    out.finish()
}

/// What a value is sorted by.
fn sort_key(value: &Value, path: Option<&Value>, case: bool) -> Value {
    let key = match path {
        Some(path) => attribute(value, path),
        None => value.clone(),
    };
    match &key {
        Value::Str(text) if !case => Value::own(text.as_str().to_lowercase()),
        _ => key,
    }
}

fn sort(
    values: Vec<Value>,
    path: Option<&Value>,
    case: bool,
    reverse: bool,
) -> Outcome<Vec<Value>> {
    let mut keyed: Vec<(Value, Value)> = values
        .into_iter()
        .map(|value| (sort_key(&value, path, case), value))
        .collect();
    let mut problem = None;
    keyed.sort_by(|a, b| {
        let order = a.0.order(&b.0).unwrap_or_else(|error| {
            problem = Some(error);
            Ordering::Equal
        });
        match reverse {
            true => order.reverse(),
            false => order,
        }
    });
    match problem {
        Some(error) => Err(error),
        None => Ok(keyed.into_iter().map(|(_, value)| value).collect()),
    }
}

/// `format % values`, for the conversions that templates use.
pub fn percent_format(format: &Text, values: &[Value]) -> Outcome<Text> {
    let mut values = values.iter();
    let mut out = Builder::default();
    let whole = format.as_str();
    let mut at = 0;
    while let Some(found) = whole[at..].find('%') {
        out.push(&format.slice(at..at + found));
        let spec = &whole[at + found + 1..];
        let end = spec
            .find(|c: char| !c.is_ascii_digit() && !matches!(c, '.' | '-' | '+' | ' ' | '#'))
            .ok_or("a format ends early")?;
        let kind = spec[end..].chars().next().unwrap_or('%');
        at += found + 1 + end + kind.len_utf8();
        if kind == '%' {
            out.push_own("%");
            continue;
        }
        let value = values.next().ok_or("a format has too few values")?;
        out.push(&formatted(value, &spec[..end], kind)?);
    }
    out.push(&format.slice(at..whole.len()));
    Ok(out.finish())
}

/// `text.format(...)`, with positions, names and simple format rules.
fn brace_format(text: &Text, args: &Args) -> Outcome<Text> {
    let whole = text.as_str();
    let mut out = Builder::default();
    let mut next = 0;
    let mut at = 0;
    while let Some(found) = whole[at..].find(['{', '}']) {
        let brace = at + found;
        out.push(&text.slice(at..brace));
        let twice = whole[brace + 1..].starts_with(&whole[brace..brace + 1]);
        if twice {
            out.push(&text.slice(brace..brace + 1));
            at = brace + 2;
            continue;
        }
        let end = whole[brace..].find('}').filter(|&end| end > 0);
        let end = brace + end.ok_or("a format has a brace too many")?;
        let (name, spec) = match whole[brace + 1..end].split_once(':') {
            Some((name, spec)) => (name, spec),
            None => (&whole[brace + 1..end], ""),
        };
        let value = match name.parse::<usize>() {
            Ok(index) => args.positional.get(index),
            Err(_) if name.is_empty() => {
                next += 1;
                args.positional.get(next - 1)
            }
            Err(_) => args.get(usize::MAX, name),
        };
        let value = value.ok_or_else(|| format!("a format has no value for '{name}'"))?;
        let kind = spec.chars().last().filter(char::is_ascii_alphabetic);
        let rules = spec.trim_end_matches(|c: char| c.is_ascii_alphabetic());
        out.push(&formatted(value, rules, kind.unwrap_or('s'))?);
        at = end + 1;
    }
    out.push(&text.slice(at..whole.len()));
    Ok(out.finish())
}

/// A value in a format: its rules, such as `02` or `.1`, and its kind.
fn formatted(value: &Value, rules: &str, kind: char) -> Outcome<Text> {
    let (width, precision) = match rules.split_once('.') {
        Some((width, precision)) => (width, precision.parse::<usize>().ok()),
        None => (rules, None),
    };
    let left = width.contains(['-', '<']);
    let digits: String = width.chars().filter(char::is_ascii_digit).collect();
    let zeros = digits.starts_with('0') && !left;
    let width = digits.parse::<usize>().unwrap_or(0).min(65_536);
    let number = || {
        let number = value.number();
        number.ok_or_else(|| format!("a '{}' in a format for numbers", value.kind()))
    };
    // A float loses the digits behind its point.
    let whole = || match value.integer() {
        Some(whole) => Ok(whole),
        None => number().map(|number| number as i128),
    };
    let text = match kind {
        'd' | 'i' => Text::own(format!("{}", whole()?)),
        'f' | 'F' => Text::own(format!("{:.*}", precision.unwrap_or(6).min(300), number()?)),
        'x' => Text::own(format!("{:x}", whole()?)),
        'X' => Text::own(format!("{:X}", whole()?)),
        'e' | 'g' => Text::own(python_float(number()?)),
        's' => match precision {
            Some(most) => value
                .print()
                .changed(|text| text.chars().take(most).collect()),
            None => value.print(),
        },
        'r' => {
            let list = Value::list(vec![value.clone()]).print();
            let length = list.as_str().len();
            list.slice(1..length - 1)
        }
        other => return Err(format!("unknown format '{other}'")),
    };
    let missing = width.saturating_sub(text.as_str().chars().count());
    if missing == 0 {
        return Ok(text);
    }
    Ok(text.changed(|text| match (left, zeros) {
        (true, _) => text.to_string() + &" ".repeat(missing),
        (false, true) if kind != 's' => {
            let (sign, digits) = match text.strip_prefix('-') {
                Some(digits) => ("-", digits),
                None => ("", text),
            };
            [sign, &"0".repeat(missing), digits].concat()
        }
        _ => " ".repeat(missing) + text,
    }))
}
