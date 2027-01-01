//! Walks the tree of a template and writes its output.

use std::cell::RefCell;
use std::rc::Rc;

use super::Template;
use super::filters::{self, Args};
use super::parser::{Applied, Arguments, Comparison, Expr, For, Node, Target};
use super::speech::{self, Lexicon, Speech};
use super::text::{Builder, Text};
use super::value::{Loop, Value};

/// How many statements and expressions a template may run.
const MAX_STEPS: usize = 10_000_000;

/// How many more a template that prepares a text to speak may run for each
/// byte of the text. Spelling a text out is work in proportion to it, and
/// Kokoro's template takes some 600 steps a byte.
const STEPS_PER_BYTE: usize = 2_000;

/// How deep expressions and macro calls may be nested together.
const MAX_DEPTH: usize = 300;

/// The longest text and the largest list a template may make.
pub const MAX_TEXT: usize = 64 << 20;
pub const MAX_ITEMS: usize = 1 << 20;

/// Functions of the interpreter, which a variable of the same name hides.
const FUNCTIONS: [&str; 5] = [
    "dict",
    "namespace",
    "raise_exception",
    "range",
    "strftime_now",
];

pub type Outcome<T> = Result<T, String>;

/// What comes after a statement.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow {
    On,
    Break,
    Continue,
}

/// Variables by name.
type Scope = Vec<(String, Value)>;

/// Runs a template. With a lexicon, it has the functions of templates that
/// prepare a text to speak (`speech.rs`).
pub fn render(
    template: &Template,
    variables: Vec<(&str, Value)>,
    lexicon: Option<&dyn Lexicon>,
) -> Outcome<Text> {
    let size: usize = variables.iter().map(|(_, value)| text_size(value, 0)).sum();
    let most_steps = match lexicon {
        Some(_) => MAX_STEPS.saturating_add(size.saturating_mul(STEPS_PER_BYTE)),
        None => MAX_STEPS,
    };
    let globals = variables.into_iter();
    let mut interpreter = Interpreter {
        template,
        scopes: vec![
            globals
                .map(|(name, value)| (name.to_string(), value))
                .collect(),
        ],
        steps: 0,
        most_steps,
        depth: 0,
        loops: 0,
        speech: lexicon.map(Speech::new),
    };
    let mut out = Builder::default();
    interpreter.run(&template.body, &mut out)?;
    Ok(out.finish())
}

/// The bytes of the texts in a value, those of lists and dictionaries too.
fn text_size(value: &Value, depth: usize) -> usize {
    match value {
        Value::Str(text) => text.as_str().len(),
        Value::List(_) | Value::Tuple(_) | Value::Dict(_) if depth < 8 => {
            let items = match value {
                Value::Dict(pairs) => pairs.borrow().iter().map(|(_, v)| v.clone()).collect(),
                _ => value.items().unwrap_or_default(),
            };
            items.iter().map(|item| text_size(item, depth + 1)).sum()
        }
        _ => 0,
    }
}

struct Interpreter<'t> {
    template: &'t Template,
    /// The variables, the outermost first.
    scopes: Vec<Scope>,
    steps: usize,
    /// How many steps it may take.
    most_steps: usize,
    depth: usize,
    /// How many loops there are around this place.
    loops: usize,
    /// The functions of a template that prepares a text to speak.
    speech: Option<Speech<'t>>,
}

impl<'t> Interpreter<'t> {
    fn step(&mut self) -> Outcome<()> {
        self.steps += 1;
        match self.steps <= self.most_steps {
            true => Ok(()),
            false => Err("it runs too long".to_string()),
        }
    }

    fn run(&mut self, nodes: &'t [Node], out: &mut Builder) -> Outcome<Flow> {
        if self.depth >= MAX_DEPTH {
            return Err("it is nested too deep".to_string());
        }
        self.depth += 1;
        let flow = self.run_here(nodes, out);
        self.depth -= 1;
        flow
    }

    fn run_here(&mut self, nodes: &'t [Node], out: &mut Builder) -> Outcome<Flow> {
        for node in nodes {
            self.step()?;
            if out.len() > MAX_TEXT {
                return Err("its output is too long".to_string());
            }
            match node {
                Node::Text(text) => out.push_own(text),
                Node::Print(value) => out.push(&self.eval(value)?.print()),
                Node::If(cases, otherwise) => {
                    let mut body = otherwise;
                    for (condition, case) in cases {
                        if self.eval(condition)?.truthy() {
                            body = case;
                            break;
                        }
                    }
                    let flow = self.run(body, out)?;
                    if flow != Flow::On {
                        return Ok(flow);
                    }
                }
                Node::For(each) => self.each(each, out)?,
                Node::Set(target, value) => {
                    let value = self.eval(value)?;
                    self.assign(target, value)?;
                }
                Node::SetBlock(target, body) => {
                    let mut text = Builder::default();
                    self.run(body, &mut text)?;
                    self.assign(target, Value::Str(text.finish()))?;
                }
                Node::Filter(applied, body) => {
                    let mut text = Builder::default();
                    self.run(body, &mut text)?;
                    let mut value = Value::Str(text.finish());
                    for filter in applied {
                        value = self.filter(value, filter)?;
                    }
                    out.push(&value.print());
                }
                Node::Macro(index) => {
                    let name = self.template.macros[*index].name.clone();
                    self.set(name, Value::Macro(*index));
                }
                Node::Break => return Ok(Flow::Break),
                Node::Continue => return Ok(Flow::Continue),
            }
        }
        Ok(Flow::On)
    }

    fn each(&mut self, each: &'t For, out: &mut Builder) -> Outcome<()> {
        let items = self.eval(&each.items)?;
        // Python has no loop over `None`. Templates written for a fixed use,
        // such as one with tools, have it where the use is another one.
        let Some(mut items) = items.items().or(match items {
            Value::None => Some(Vec::new()),
            _ => None,
        }) else {
            return Err(format!("a loop over '{}'", items.kind()));
        };
        if let Some(condition) = &each.condition {
            let mut kept = Vec::new();
            for item in items {
                self.step()?;
                self.scopes.push(Scope::new());
                self.assign(&each.target, item.clone())?;
                if self.eval(condition)?.truthy() {
                    kept.push(item);
                }
                self.scopes.pop();
            }
            items = kept;
        }
        if items.is_empty() {
            self.run(&each.otherwise, out)?;
            return Ok(());
        }
        let items = Rc::new(items);
        self.loops += 1;
        for (index, item) in items.iter().enumerate() {
            self.step()?;
            // Every round has variables of its own.
            let state = Loop {
                index,
                items: Rc::clone(&items),
                depth: self.loops,
            };
            let state = Value::Loop(Rc::new(state));
            self.scopes.push(vec![("loop".to_string(), state)]);
            self.assign(&each.target, item.clone())?;
            let flow = self.run(&each.body, out)?;
            self.scopes.pop();
            if flow == Flow::Break {
                break;
            }
        }
        self.loops -= 1;
        Ok(())
    }

    fn set(&mut self, name: String, value: Value) {
        let scope = self.scopes.last_mut().expect("there is always a scope");
        match scope.iter_mut().find(|(known, _)| *known == name) {
            Some((_, known)) => *known = value,
            None => scope.push((name, value)),
        }
    }

    fn assign(&mut self, target: &Target, value: Value) -> Outcome<()> {
        match target {
            Target::Name(name) => self.set(name.clone(), value),
            Target::Field(name, field) => {
                let Value::Namespace(fields) = self.look_up(name) else {
                    return Err(format!("'{name}' is not a namespace"));
                };
                let mut fields = fields.borrow_mut();
                match fields
                    .iter_mut()
                    .find(|(key, _)| key.as_str() == Some(field))
                {
                    Some((_, known)) => *known = value,
                    None => fields.push((Value::own(field.as_str()), value)),
                }
            }
            Target::Several(targets) => {
                let items = value.items().unwrap_or_default();
                if items.len() != targets.len() {
                    return Err(format!(
                        "{} values for {} names",
                        items.len(),
                        targets.len()
                    ));
                }
                for (target, item) in targets.iter().zip(items) {
                    self.assign(target, item)?;
                }
            }
        }
        Ok(())
    }

    fn look_up(&self, name: &str) -> Value {
        for scope in self.scopes.iter().rev() {
            if let Some((_, value)) = scope.iter().find(|(known, _)| known == name) {
                return value.clone();
            }
        }
        let speech = self
            .speech
            .as_ref()
            .map_or(&[][..], |_| &speech::FUNCTIONS[..]);
        match FUNCTIONS
            .iter()
            .chain(speech)
            .find(|function| **function == name)
        {
            Some(function) => Value::Function(function),
            None => Value::Undefined,
        }
    }

    fn eval(&mut self, expr: &'t Expr) -> Outcome<Value> {
        self.step()?;
        if self.depth >= MAX_DEPTH {
            return Err("it is nested too deep".to_string());
        }
        self.depth += 1;
        let value = self.eval_here(expr);
        self.depth -= 1;
        value
    }

    fn eval_here(&mut self, expr: &'t Expr) -> Outcome<Value> {
        Ok(match expr {
            Expr::None => Value::None,
            Expr::Bool(value) => Value::Bool(*value),
            Expr::Int(value) => Value::Int(*value),
            Expr::Float(value) => Value::Float(*value),
            Expr::Str(text) => Value::own(text.as_str()),
            Expr::Name(name) => self.look_up(name),
            Expr::List(items) => Value::list(self.eval_all(items)?),
            Expr::Tuple(items) => Value::Tuple(Rc::new(self.eval_all(items)?)),
            Expr::Dict(items) => {
                let mut dict = Vec::new();
                for (key, value) in items {
                    let key = self.eval(key)?;
                    let value = self.eval(value)?;
                    insert(&mut dict, key, value);
                }
                Value::from_dict(dict)
            }
            Expr::Field(value, name) => {
                let of = self.eval(value)?;
                self.field(&of, name, value)?
            }
            Expr::Item(value, index) => {
                let of = self.eval(value)?;
                let index = self.eval(index)?;
                self.item(&of, &index, value)?
            }
            Expr::Slice(value, parts) => {
                let value = self.eval(value)?;
                let mut bounds = [None; 3];
                for (bound, part) in bounds.iter_mut().zip(parts) {
                    if let Some(part) = part {
                        match self.eval(part)? {
                            Value::None => {}
                            other => {
                                let whole = other.integer();
                                *bound = Some(whole.ok_or("a slice needs whole numbers")?);
                            }
                        }
                    }
                }
                slice(&value, bounds)?
            }
            Expr::Call(callee, arguments) => self.call(callee, arguments)?,
            Expr::Filter(value, applied) => {
                let value = self.eval(value)?;
                self.filter(value, applied)?
            }
            Expr::Test(value, applied, negated) => {
                let value = self.eval(value)?;
                let args = self.arguments(&applied.arguments)?;
                let passed = filters::test(&applied.name, &value, &args)?;
                Value::Bool(passed != *negated)
            }
            Expr::Not(value) => Value::Bool(!self.eval(value)?.truthy()),
            Expr::Negate(value) => match self.eval(value)? {
                Value::Float(value) => Value::Float(-value),
                other => {
                    let whole = other.integer().and_then(i128::checked_neg);
                    Value::int(whole.ok_or_else(|| format!("minus a '{}'", other.kind()))?)
                }
            },
            Expr::And(left, right) => {
                let left = self.eval(left)?;
                match left.truthy() {
                    true => self.eval(right)?,
                    false => left,
                }
            }
            Expr::Or(left, right) => {
                let left = self.eval(left)?;
                match left.truthy() {
                    true => left,
                    false => self.eval(right)?,
                }
            }
            Expr::Binary(op, left, right) => {
                let left = self.eval(left)?;
                let right = self.eval(right)?;
                binary(op, &left, &right)?
            }
            Expr::Compare(first, rest) => {
                let mut left = self.eval(first)?;
                for (comparison, right) in rest {
                    let right = self.eval(right)?;
                    if !compare(*comparison, &left, &right)? {
                        return Ok(Value::Bool(false));
                    }
                    left = right;
                }
                Value::Bool(true)
            }
            Expr::If(condition, then, otherwise) => match self.eval(condition)?.truthy() {
                true => self.eval(then)?,
                false => match otherwise {
                    Some(otherwise) => self.eval(otherwise)?,
                    None => Value::Undefined,
                },
            },
        })
    }

    fn eval_all(&mut self, items: &'t [Expr]) -> Outcome<Vec<Value>> {
        items.iter().map(|item| self.eval(item)).collect()
    }

    fn arguments(&mut self, arguments: &'t Arguments) -> Outcome<Args> {
        let positional = self.eval_all(&arguments.positional)?;
        let mut named = Vec::new();
        for (name, value) in &arguments.named {
            named.push((name.clone(), self.eval(value)?));
        }
        Ok(Args { positional, named })
    }

    fn filter(&mut self, value: Value, applied: &'t Applied) -> Outcome<Value> {
        let args = self.arguments(&applied.arguments)?;
        filters::filter(&applied.name, value, &args)
    }

    /// `value.name`, where `expr` is what `value` was written as.
    fn field(&self, value: &Value, name: &str, expr: &Expr) -> Outcome<Value> {
        match value {
            Value::Undefined => Err(undefined(expr)),
            Value::Loop(state) => Ok(loop_field(state, name)),
            _ => Ok(value.field(name).unwrap_or_default()),
        }
    }

    /// `value[index]`
    fn item(&self, value: &Value, index: &Value, expr: &Expr) -> Outcome<Value> {
        Ok(match (value, index) {
            (Value::Undefined, _) => return Err(undefined(expr)),
            (Value::Dict(_) | Value::Namespace(_), _) => value.get(index).unwrap_or_default(),
            (Value::Loop(state), Value::Str(name)) => loop_field(state, name.as_str()),
            (Value::List(_) | Value::Tuple(_) | Value::Str(_), _) => match index.integer() {
                Some(index) => {
                    let length = value.length().unwrap_or_default() as i128;
                    let at = if index < 0 { index + length } else { index };
                    match usize::try_from(at) {
                        Ok(at) => nth(value, at),
                        Err(_) => Value::Undefined,
                    }
                }
                None => Value::Undefined,
            },
            _ => Value::Undefined,
        })
    }

    fn call(&mut self, callee: &'t Expr, arguments: &'t Arguments) -> Outcome<Value> {
        if let Expr::Field(object, name) = callee {
            let value = self.eval(object)?;
            // A dictionary may hold a macro under the name.
            match value.field(name) {
                Some(Value::Macro(index)) => {
                    let args = self.arguments(arguments)?;
                    return self.call_macro(index, args);
                }
                _ if value.is_undefined() => return Err(undefined(object)),
                _ => {}
            }
            let args = self.arguments(arguments)?;
            return filters::method(&value, name, &args);
        }
        let value = self.eval(callee)?;
        let args = self.arguments(arguments)?;
        match value {
            Value::Macro(index) => self.call_macro(index, args),
            Value::Function(name) => match &self.speech {
                Some(speech) if speech::FUNCTIONS.contains(&name) => speech.call(name, &args),
                _ => filters::function(name, args),
            },
            Value::Undefined => Err(undefined(callee)),
            other => Err(format!("a '{}' is not a function", other.kind())),
        }
    }

    fn call_macro(&mut self, index: usize, args: Args) -> Outcome<Value> {
        if self.depth + 8 >= MAX_DEPTH {
            return Err("it is nested too deep".to_string());
        }
        let template = self.template;
        let definition = &template.macros[index];
        // A macro sees the variables of the template, and its own.
        let around = self.scopes.split_off(1);
        self.scopes.push(Scope::new());
        self.depth += 8;
        let result = self.run_macro(definition, args);
        self.depth -= 8;
        self.scopes.truncate(1);
        self.scopes.extend(around);
        result
    }

    fn run_macro(&mut self, definition: &'t super::parser::Macro, args: Args) -> Outcome<Value> {
        let name = &definition.name;
        if args.positional.len() > definition.parameters.len() {
            return Err(format!("{name}() got too many arguments"));
        }
        let mut positional = args.positional.into_iter();
        let mut named = args.named;
        for (parameter, default) in &definition.parameters {
            let given = positional.next().or_else(|| {
                let at = named.iter().position(|(name, _)| name == parameter)?;
                Some(named.remove(at).1)
            });
            let value = match (given, default) {
                (Some(value), _) => value,
                (None, Some(default)) => self.eval(default)?,
                (None, None) => Value::Undefined,
            };
            self.set(parameter.clone(), value);
        }
        if let Some((unknown, _)) = named.first() {
            return Err(format!("{name}() has no argument '{unknown}'"));
        }
        let mut out = Builder::default();
        self.run(&definition.body, &mut out)?;
        Ok(Value::Str(out.finish()))
    }
}

/// The error for using a value that is not there.
fn undefined(expr: &Expr) -> String {
    fn name(expr: &Expr) -> String {
        match expr {
            Expr::Name(name) => name.clone(),
            Expr::Field(value, field) => format!("{}.{field}", name(value)),
            Expr::Item(value, _) => format!("{}[...]", name(value)),
            _ => "a value".to_string(),
        }
    }
    format!("{} is undefined", name(expr))
}

/// Sets a key of a dictionary.
pub fn insert(dict: &mut Vec<(Value, Value)>, key: Value, value: Value) {
    match dict.iter_mut().find(|(known, _)| known.equals(&key)) {
        Some((_, known)) => *known = value,
        None => dict.push((key, value)),
    }
}

fn nth(value: &Value, at: usize) -> Value {
    match value {
        Value::List(items) => items.borrow().get(at).cloned().unwrap_or_default(),
        Value::Tuple(items) => items.get(at).cloned().unwrap_or_default(),
        Value::Str(text) => {
            let found = text.as_str().char_indices().nth(at);
            match found {
                Some((start, c)) => Value::Str(text.slice(start..start + c.len_utf8())),
                None => Value::Undefined,
            }
        }
        _ => Value::Undefined,
    }
}

/// What a loop knows about itself.
fn loop_field(state: &Loop, name: &str) -> Value {
    let (index, length) = (state.index, state.items.len());
    let count = |n: usize| Value::int(n as i128);
    match name {
        "index" => count(index + 1),
        "index0" => count(index),
        "revindex" => count(length - index),
        "revindex0" => count(length - index - 1),
        "first" => Value::Bool(index == 0),
        "last" => Value::Bool(index + 1 == length),
        "length" => count(length),
        "depth" => count(state.depth),
        "depth0" => count(state.depth - 1),
        "previtem" if index > 0 => state.items[index - 1].clone(),
        "nextitem" => state.items.get(index + 1).cloned().unwrap_or_default(),
        _ => Value::Undefined,
    }
}

/// `value[start:stop:step]`
fn slice(value: &Value, [start, stop, step]: [Option<i128>; 3]) -> Outcome<Value> {
    let step = step.unwrap_or(1);
    if step == 0 {
        return Err("a slice with a step of zero".to_string());
    }
    let Some(length) = value.length().filter(|_| !matches!(value, Value::Dict(_))) else {
        return Err(format!("a slice of a '{}'", value.kind()));
    };
    let length = length as i128;
    // Where a bound is, counted from the start and kept in range.
    let bound = |given: Option<i128>, default: i128, least: i128, most: i128| match given {
        None => default,
        Some(at) => (if at < 0 {
            at.saturating_add(length)
        } else {
            at
        })
        .clamp(least, most),
    };
    let (start, stop) = if step > 0 {
        (bound(start, 0, 0, length), bound(stop, length, 0, length))
    } else {
        (
            bound(start, length - 1, -1, length - 1),
            bound(stop, -1, -1, length - 1),
        )
    };
    let mut indexes = Vec::new();
    let mut at = start;
    while (step > 0 && at < stop) || (step < 0 && at > stop) {
        indexes.push(at as usize);
        at = at.saturating_add(step);
    }
    match value {
        Value::Str(text) => {
            let whole = text.as_str();
            let starts: Vec<usize> = whole.char_indices().map(|(at, _)| at).collect();
            let end = |index: usize| starts.get(index + 1).copied().unwrap_or(whole.len());
            if step == 1 {
                return Ok(Value::Str(match (indexes.first(), indexes.last()) {
                    (Some(&first), Some(&last)) => text.slice(starts[first]..end(last)),
                    _ => Text::default(),
                }));
            }
            let mut out = Builder::default();
            for index in indexes {
                out.push(&text.slice(starts[index]..end(index)));
            }
            Ok(Value::Str(out.finish()))
        }
        _ => {
            let items = value.items().unwrap_or_default();
            let picked = indexes.into_iter().map(|index| items[index].clone());
            Ok(match value {
                Value::Tuple(_) => Value::Tuple(Rc::new(picked.collect())),
                _ => Value::list(picked.collect()),
            })
        }
    }
}

fn compare(comparison: Comparison, left: &Value, right: &Value) -> Outcome<bool> {
    Ok(match comparison {
        Comparison::Equal => left.equals(right),
        Comparison::Different => !left.equals(right),
        Comparison::Less => left.order(right)?.is_lt(),
        Comparison::LessOrEqual => left.order(right)?.is_le(),
        Comparison::Greater => left.order(right)?.is_gt(),
        Comparison::GreaterOrEqual => left.order(right)?.is_ge(),
        Comparison::In => contains(right, left)?,
        Comparison::NotIn => !contains(right, left)?,
    })
}

/// `item in value`
pub fn contains(value: &Value, item: &Value) -> Outcome<bool> {
    Ok(match (value, item) {
        (Value::Undefined, _) => false,
        (Value::Str(text), Value::Str(part)) => text.as_str().contains(part.as_str()),
        (Value::List(items), _) => items.borrow().iter().any(|known| known.equals(item)),
        (Value::Tuple(items), _) => items.iter().any(|known| known.equals(item)),
        (Value::Dict(_) | Value::Namespace(_), _) => value.get(item).is_some(),
        _ => {
            return Err(format!(
                "'in' with a '{}' and a '{}'",
                item.kind(),
                value.kind()
            ));
        }
    })
}

fn binary(op: &str, left: &Value, right: &Value) -> Outcome<Value> {
    let mismatch = || format!("'{}' {op} '{}'", left.kind(), right.kind());
    if op == "~" {
        return join(&left.print(), &right.print());
    }
    match (op, left, right) {
        ("+", Value::Str(a), Value::Str(b)) => return join(a, b),
        ("+", Value::List(a), Value::List(b)) => {
            let mut items = a.borrow().clone();
            items.extend(b.borrow().iter().cloned());
            if items.len() > MAX_ITEMS {
                return Err("a list is too long".to_string());
            }
            return Ok(Value::list(items));
        }
        ("+", Value::Tuple(a), Value::Tuple(b)) => {
            return Ok(Value::Tuple(Rc::new([&a[..], &b[..]].concat())));
        }
        ("*", Value::Str(text), Value::Int(count)) | ("*", Value::Int(count), Value::Str(text)) => {
            let count = usize::try_from(count.get()).unwrap_or(0);
            if text.as_str().len().saturating_mul(count) > MAX_TEXT {
                return Err("a text is too long".to_string());
            }
            let mut out = Builder::default();
            (0..count).for_each(|_| out.push(text));
            return Ok(Value::Str(out.finish()));
        }
        ("*", Value::List(items), Value::Int(count)) => {
            let count = usize::try_from(count.get()).unwrap_or(0);
            let items = items.borrow();
            if items.len().saturating_mul(count) > MAX_ITEMS {
                return Err("a list is too long".to_string());
            }
            let copies = std::iter::repeat_n(&items[..], count);
            return Ok(Value::list(copies.flatten().cloned().collect()));
        }
        ("%", Value::Str(format), _) => {
            let values = match right {
                Value::Tuple(items) => items.to_vec(),
                other => vec![other.clone()],
            };
            return filters::percent_format(format, &values).map(Value::Str);
        }
        _ => {}
    }
    if let (Some(a), Some(b)) = (left.integer(), right.integer()) {
        let exact = match op {
            "+" => a.checked_add(b),
            "-" => a.checked_sub(b),
            "*" => a.checked_mul(b),
            "//" | "%" if b == 0 => return Err("division by zero".to_string()),
            // Python rounds down, where Rust rounds toward zero.
            "//" => a.checked_div(b).map(|quotient| {
                let down = a % b != 0 && (a < 0) != (b < 0);
                quotient - i128::from(down)
            }),
            "%" => a.checked_rem(b).map(|rest| {
                let up = rest != 0 && (rest < 0) != (b < 0);
                rest + if up { b } else { 0 }
            }),
            "**" if b >= 0 => u32::try_from(b).ok().and_then(|b| a.checked_pow(b)),
            _ => None,
        };
        match (exact, op) {
            (Some(value), _) => return Ok(Value::int(value)),
            (None, "/") | (None, "**") => {}
            (None, _) => return Err("a number is out of range".to_string()),
        }
    }
    let (Some(a), Some(b)) = (left.number(), right.number()) else {
        return Err(mismatch());
    };
    if b == 0.0 && matches!(op, "/" | "//" | "%") {
        return Err("division by zero".to_string());
    }
    Ok(Value::Float(match op {
        "+" => a + b,
        "-" => a - b,
        "*" => a * b,
        "/" => a / b,
        "//" => (a / b).floor(),
        "%" => a - b * (a / b).floor(),
        "**" => a.powf(b),
        _ => return Err(mismatch()),
    }))
}

/// Two texts as one.
fn join(a: &Text, b: &Text) -> Outcome<Value> {
    let mut out = Builder::default();
    out.push(a);
    out.push(b);
    match out.len() <= MAX_TEXT {
        true => Ok(Value::Str(out.finish())),
        false => Err("a text is too long".to_string()),
    }
}

/// An empty namespace with the given fields.
pub fn namespace(fields: Vec<(Value, Value)>) -> Value {
    Value::Namespace(Rc::new(RefCell::new(fields)))
}
