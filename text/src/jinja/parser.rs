//! Turns the tokens of a template into a tree.

use super::lexer::Token;
use crate::json::Whole;

/// How deep statements and expressions may be nested.
const MAX_DEPTH: usize = 128;

/// A statement, or text.
#[derive(Debug)]
pub enum Node {
    Text(String),
    Print(Expr),
    /// The conditions with their bodies, and what happens otherwise.
    If(Vec<(Expr, Vec<Node>)>, Vec<Node>),
    For(Box<For>),
    Set(Target, Expr),
    /// A `set` with a body, whose output is the value.
    SetBlock(Target, Vec<Node>),
    /// Output that goes through filters.
    Filter(Vec<Applied>, Vec<Node>),
    /// The definition of the macro with this number.
    Macro(usize),
    Break,
    Continue,
}

#[derive(Debug)]
pub struct For {
    pub target: Target,
    pub items: Expr,
    /// Which items to keep.
    pub condition: Option<Expr>,
    pub body: Vec<Node>,
    /// What happens without any item.
    pub otherwise: Vec<Node>,
}

/// What an assignment assigns to.
#[derive(Debug)]
pub enum Target {
    Name(String),
    /// A field of a namespace.
    Field(String, String),
    /// Several, for a value to be taken apart.
    Several(Vec<Target>),
}

#[derive(Debug)]
pub struct Macro {
    pub name: String,
    /// The parameters, with their defaults.
    pub parameters: Vec<(String, Option<Expr>)>,
    pub body: Vec<Node>,
}

/// A filter or a test with its arguments.
#[derive(Debug)]
pub struct Applied {
    pub name: String,
    pub arguments: Arguments,
}

#[derive(Debug, Default)]
pub struct Arguments {
    pub positional: Vec<Expr>,
    pub named: Vec<(String, Expr)>,
}

#[derive(Debug)]
pub enum Expr {
    None,
    Bool(bool),
    Int(Whole),
    Float(f64),
    Str(String),
    Name(String),
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    /// `value.name`
    Field(Box<Expr>, String),
    /// `value[index]`
    Item(Box<Expr>, Box<Expr>),
    /// `value[start:stop:step]`
    Slice(Box<Expr>, [Option<Box<Expr>>; 3]),
    Call(Box<Expr>, Arguments),
    Filter(Box<Expr>, Applied),
    /// A test, and whether it must fail.
    Test(Box<Expr>, Applied, bool),
    Not(Box<Expr>),
    Negate(Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    /// `+ - * / // % ** ~`
    Binary(&'static str, Box<Expr>, Box<Expr>),
    /// A chain of comparisons, as in `a < b <= c`.
    Compare(Box<Expr>, Vec<(Comparison, Expr)>),
    /// `then if condition else otherwise`
    If(Box<Expr>, Box<Expr>, Option<Box<Expr>>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Comparison {
    Equal,
    Different,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    In,
    NotIn,
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
    macros: Vec<Macro>,
}

type Parsed<T> = Result<T, String>;

/// Parses a whole template. Returns its body and its macros.
pub fn parse(tokens: Vec<Token>) -> Parsed<(Vec<Node>, Vec<Macro>)> {
    let mut parser = Parser {
        tokens,
        pos: 0,
        depth: 0,
        macros: Vec::new(),
    };
    let body = parser.nodes(&[])?;
    if parser.pos < parser.tokens.len() {
        return Err(parser.unexpected());
    }
    Ok((body, parser.macros))
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn unexpected(&self) -> String {
        match self.peek() {
            Some(token) => format!("unexpected {token:?}"),
            None => "unexpected end".to_string(),
        }
    }

    fn next(&mut self) -> Parsed<Token> {
        let token = self.peek().cloned().ok_or("unexpected end")?;
        self.pos += 1;
        Ok(token)
    }

    /// Takes `token` if it is next.
    fn take(&mut self, token: &Token) -> bool {
        let found = self.peek() == Some(token);
        self.pos += usize::from(found);
        found
    }

    fn take_op(&mut self, op: &'static str) -> bool {
        self.take(&Token::Op(op))
    }

    fn expect_op(&mut self, op: &'static str) -> Parsed<()> {
        if self.take_op(op) {
            return Ok(());
        }
        Err(format!("expected '{op}', {}", self.unexpected()))
    }

    fn at_name(&self, name: &str) -> bool {
        matches!(self.peek(), Some(Token::Name(found)) if found == name)
    }

    /// Takes the keyword `name` if it is next.
    fn take_name(&mut self, name: &str) -> bool {
        let found = self.at_name(name);
        self.pos += usize::from(found);
        found
    }

    fn name(&mut self) -> Parsed<String> {
        match self.next()? {
            Token::Name(name) => Ok(name),
            other => Err(format!("expected a name, found {other:?}")),
        }
    }

    fn close(&mut self) -> Parsed<()> {
        if self.take(&Token::BlockClose) {
            return Ok(());
        }
        Err(format!("a block tag goes on: {}", self.unexpected()))
    }

    /// Runs `parse` one level deeper.
    fn deeper<T>(&mut self, parse: impl FnOnce(&mut Parser) -> Parsed<T>) -> Parsed<T> {
        if self.depth >= MAX_DEPTH {
            return Err("it is nested too deep".to_string());
        }
        self.depth += 1;
        let parsed = parse(self);
        self.depth -= 1;
        parsed
    }

    /// Statements up to a block tag named one of `ends`, whose opening and
    /// name are taken. At the top there are none, and the end of the
    /// template ends them.
    fn nodes(&mut self, ends: &[&str]) -> Parsed<Vec<Node>> {
        self.deeper(|parser| parser.nodes_here(ends))
    }

    fn nodes_here(&mut self, ends: &[&str]) -> Parsed<Vec<Node>> {
        let mut nodes = Vec::new();
        while let Some(token) = self.peek() {
            match token {
                Token::Text(text) => {
                    nodes.push(Node::Text(text.clone()));
                    self.pos += 1;
                }
                Token::PrintOpen => {
                    self.pos += 1;
                    let value = self.tuple()?;
                    if !self.take(&Token::PrintClose) {
                        return Err(self.unexpected());
                    }
                    nodes.push(Node::Print(value));
                }
                Token::BlockOpen => {
                    self.pos += 1;
                    if let Some(Token::Name(name)) = self.peek() {
                        if ends.contains(&name.as_str()) {
                            return Ok(nodes);
                        }
                    }
                    self.statement(&mut nodes)?;
                }
                _ => return Err(self.unexpected()),
            }
        }
        match ends.is_empty() {
            true => Ok(nodes),
            false => Err(format!("missing {}", ends.join(" or "))),
        }
    }

    /// A body up to the closing tag `end`, which is taken.
    fn body(&mut self, end: &str) -> Parsed<Vec<Node>> {
        let body = self.nodes(&[end])?;
        self.pos += 1;
        // `endmacro` and others may repeat the name.
        if let Some(Token::Name(_)) = self.peek() {
            self.pos += 1;
        }
        self.close()?;
        Ok(body)
    }

    fn statement(&mut self, nodes: &mut Vec<Node>) -> Parsed<()> {
        let name = self.name()?;
        let node = match name.as_str() {
            "if" => self.conditions()?,
            "for" => self.each()?,
            "set" => self.set()?,
            "macro" => {
                let name = self.name()?;
                let parameters = self.parameters()?;
                self.close()?;
                let body = self.body("endmacro")?;
                self.macros.push(Macro {
                    name,
                    parameters,
                    body,
                });
                Node::Macro(self.macros.len() - 1)
            }
            "filter" => {
                let mut filters = vec![self.applied()?];
                while self.take_op("|") {
                    filters.push(self.applied()?);
                }
                self.close()?;
                Node::Filter(filters, self.body("endfilter")?)
            }
            // Marks what the model wrote, for training. It changes nothing.
            "generation" => {
                self.close()?;
                nodes.extend(self.body("endgeneration")?);
                return Ok(());
            }
            "break" | "continue" => {
                self.close()?;
                match name.as_str() {
                    "break" => Node::Break,
                    _ => Node::Continue,
                }
            }
            other => return Err(format!("unknown statement '{other}'")),
        };
        nodes.push(node);
        Ok(())
    }

    fn conditions(&mut self) -> Parsed<Node> {
        let mut cases = Vec::new();
        loop {
            let condition = self.tuple()?;
            self.close()?;
            let body = self.nodes(&["elif", "else", "endif"])?;
            cases.push((condition, body));
            match self.name()?.as_str() {
                "elif" => {}
                "else" => {
                    self.close()?;
                    return Ok(Node::If(cases, self.body("endif")?));
                }
                _ => {
                    self.close()?;
                    return Ok(Node::If(cases, Vec::new()));
                }
            }
        }
    }

    fn each(&mut self) -> Parsed<Node> {
        let target = self.target()?;
        if !self.take_name("in") {
            return Err(format!("expected 'in', {}", self.unexpected()));
        }
        // A condition here filters the items, so it is not part of them.
        let items = self.tuple_of(Parser::or)?;
        let condition = match self.take_name("if") {
            true => Some(self.expression()?),
            false => None,
        };
        if self.take_name("recursive") {
            return Err("recursive loops are not supported".to_string());
        }
        self.close()?;
        let body = self.nodes(&["else", "endfor"])?;
        let otherwise = match self.name()?.as_str() {
            "else" => {
                self.close()?;
                self.body("endfor")?
            }
            _ => {
                self.close()?;
                Vec::new()
            }
        };
        Ok(Node::For(Box::new(For {
            target,
            items,
            condition,
            body,
            otherwise,
        })))
    }

    fn set(&mut self) -> Parsed<Node> {
        let target = self.target()?;
        if self.take_op("=") {
            let value = self.tuple()?;
            self.close()?;
            return Ok(Node::Set(target, value));
        }
        let mut filters = Vec::new();
        while self.take_op("|") {
            filters.push(self.applied()?);
        }
        self.close()?;
        let mut body = self.body("endset")?;
        if !filters.is_empty() {
            body = vec![Node::Filter(filters, body)];
        }
        Ok(Node::SetBlock(target, body))
    }

    /// What is assigned to: names, separated by commas, or a field.
    fn target(&mut self) -> Parsed<Target> {
        let mut targets = Vec::new();
        loop {
            if self.take_op("(") {
                targets.push(self.target()?);
                self.expect_op(")")?;
            } else {
                let name = self.name()?;
                targets.push(match self.take_op(".") {
                    true => Target::Field(name, self.name()?),
                    false => Target::Name(name),
                });
            }
            if !self.take_op(",") {
                break;
            }
        }
        Ok(match targets.len() {
            1 => targets.remove(0),
            _ => Target::Several(targets),
        })
    }

    fn parameters(&mut self) -> Parsed<Vec<(String, Option<Expr>)>> {
        self.expect_op("(")?;
        let mut parameters = Vec::new();
        while !self.take_op(")") {
            let name = self.name()?;
            let default = match self.take_op("=") {
                true => Some(self.expression()?),
                false => None,
            };
            parameters.push((name, default));
            if !self.take_op(",") {
                self.expect_op(")")?;
                break;
            }
        }
        Ok(parameters)
    }

    /// An expression, or several with commas between them.
    fn tuple(&mut self) -> Parsed<Expr> {
        self.tuple_of(Parser::expression)
    }

    fn tuple_of(&mut self, item: fn(&mut Parser) -> Parsed<Expr>) -> Parsed<Expr> {
        let first = item(self)?;
        if self.peek() != Some(&Token::Op(",")) {
            return Ok(first);
        }
        let mut items = vec![first];
        while self.take_op(",") {
            match self.peek() {
                None | Some(Token::BlockClose | Token::PrintClose) => break,
                _ => items.push(item(self)?),
            }
        }
        Ok(Expr::Tuple(items))
    }

    fn expression(&mut self) -> Parsed<Expr> {
        self.deeper(|parser| {
            let mut value = parser.or()?;
            while parser.take_name("if") {
                let condition = parser.or()?;
                let otherwise = match parser.take_name("else") {
                    true => Some(Box::new(parser.expression()?)),
                    false => None,
                };
                value = Expr::If(Box::new(condition), Box::new(value), otherwise);
            }
            Ok(value)
        })
    }

    fn or(&mut self) -> Parsed<Expr> {
        let mut left = self.and()?;
        while self.take_name("or") {
            left = Expr::Or(Box::new(left), Box::new(self.and()?));
        }
        Ok(left)
    }

    fn and(&mut self) -> Parsed<Expr> {
        let mut left = self.not()?;
        while self.take_name("and") {
            left = Expr::And(Box::new(left), Box::new(self.not()?));
        }
        Ok(left)
    }

    fn not(&mut self) -> Parsed<Expr> {
        if self.at_name("not") {
            return self.deeper(|parser| {
                parser.pos += 1;
                Ok(Expr::Not(Box::new(parser.not()?)))
            });
        }
        self.compare()
    }

    fn compare(&mut self) -> Parsed<Expr> {
        let first = self.sum()?;
        let mut rest = Vec::new();
        loop {
            let comparison = match self.peek() {
                Some(Token::Op("==")) => Comparison::Equal,
                Some(Token::Op("!=")) => Comparison::Different,
                Some(Token::Op("<")) => Comparison::Less,
                Some(Token::Op("<=")) => Comparison::LessOrEqual,
                Some(Token::Op(">")) => Comparison::Greater,
                Some(Token::Op(">=")) => Comparison::GreaterOrEqual,
                Some(Token::Name(name)) if name == "in" => Comparison::In,
                Some(Token::Name(name)) if name == "not" => {
                    let after = self.tokens.get(self.pos + 1);
                    if !matches!(after, Some(Token::Name(name)) if name == "in") {
                        break;
                    }
                    self.pos += 1;
                    Comparison::NotIn
                }
                _ => break,
            };
            self.pos += 1;
            rest.push((comparison, self.sum()?));
        }
        Ok(match rest.is_empty() {
            true => first,
            false => Expr::Compare(Box::new(first), rest),
        })
    }

    /// Operators of one strength, from left to right.
    fn binary(
        &mut self,
        operators: &[&'static str],
        operand: fn(&mut Parser) -> Parsed<Expr>,
    ) -> Parsed<Expr> {
        let mut left = operand(self)?;
        while let Some(&op) = operators
            .iter()
            .find(|&&op| self.peek() == Some(&Token::Op(op)))
        {
            self.pos += 1;
            left = Expr::Binary(op, Box::new(left), Box::new(operand(self)?));
        }
        Ok(left)
    }

    fn sum(&mut self) -> Parsed<Expr> {
        self.binary(&["+", "-"], Parser::concat)
    }

    fn concat(&mut self) -> Parsed<Expr> {
        self.binary(&["~"], Parser::product)
    }

    fn product(&mut self) -> Parsed<Expr> {
        self.binary(&["*", "//", "/", "%"], Parser::power)
    }

    fn power(&mut self) -> Parsed<Expr> {
        self.binary(&["**"], Parser::unary)
    }

    fn unary(&mut self) -> Parsed<Expr> {
        self.deeper(|parser| {
            let value = parser.signed()?;
            parser.filters(value)
        })
    }

    /// A value with its sign. A filter applies to the signed value.
    fn signed(&mut self) -> Parsed<Expr> {
        if self.take_op("-") {
            let value = self.deeper(Parser::signed)?;
            return Ok(Expr::Negate(Box::new(value)));
        }
        if self.take_op("+") {
            return self.deeper(Parser::signed);
        }
        let value = self.primary()?;
        self.postfix(value)
    }

    fn primary(&mut self) -> Parsed<Expr> {
        Ok(match self.next()? {
            Token::Name(name) => match name.as_str() {
                "true" | "True" => Expr::Bool(true),
                "false" | "False" => Expr::Bool(false),
                "none" | "None" => Expr::None,
                _ => Expr::Name(name),
            },
            Token::Int(value) => Expr::Int(value),
            Token::Float(value) => Expr::Float(value),
            Token::Str(mut text) => {
                // Strings next to each other are one.
                while let Some(Token::Str(more)) = self.peek() {
                    text.push_str(more);
                    self.pos += 1;
                }
                Expr::Str(text)
            }
            Token::Op("(") => {
                if self.take_op(")") {
                    return Ok(Expr::Tuple(Vec::new()));
                }
                let first = self.expression()?;
                if self.take_op(")") {
                    return Ok(first);
                }
                let mut items = vec![first];
                while self.take_op(",") {
                    if self.peek() == Some(&Token::Op(")")) {
                        break;
                    }
                    items.push(self.expression()?);
                }
                self.expect_op(")")?;
                Expr::Tuple(items)
            }
            Token::Op("[") => Expr::List(self.listed("]")?),
            Token::Op("{") => {
                let mut items = Vec::new();
                while !self.take_op("}") {
                    let key = self.expression()?;
                    self.expect_op(":")?;
                    items.push((key, self.expression()?));
                    if !self.take_op(",") {
                        self.expect_op("}")?;
                        break;
                    }
                }
                Expr::Dict(items)
            }
            other => return Err(format!("unexpected {other:?}")),
        })
    }

    /// Expressions with commas between them, up to `close`.
    fn listed(&mut self, close: &'static str) -> Parsed<Vec<Expr>> {
        let mut items = Vec::new();
        while !self.take_op(close) {
            items.push(self.expression()?);
            if !self.take_op(",") {
                self.expect_op(close)?;
                break;
            }
        }
        Ok(items)
    }

    /// Fields, items and calls after a value.
    fn postfix(&mut self, mut value: Expr) -> Parsed<Expr> {
        loop {
            if self.take_op(".") {
                value = match self.next()? {
                    Token::Name(name) => Expr::Field(Box::new(value), name),
                    // `pair.0` is an item.
                    Token::Int(index) => Expr::Item(Box::new(value), Box::new(Expr::Int(index))),
                    other => return Err(format!("expected a name, found {other:?}")),
                };
            } else if self.take_op("[") {
                value = self.subscript(value)?;
            } else if self.take_op("(") {
                value = Expr::Call(Box::new(value), self.arguments()?);
            } else {
                return Ok(value);
            }
        }
    }

    fn subscript(&mut self, value: Expr) -> Parsed<Expr> {
        let mut parts: [Option<Box<Expr>>; 3] = [None, None, None];
        let mut colons = 0;
        loop {
            if self.take_op("]") {
                break;
            }
            if self.take_op(":") {
                colons += 1;
                if colons > 2 {
                    return Err("a slice has too many parts".to_string());
                }
                continue;
            }
            if parts[colons].is_some() {
                return Err(self.unexpected());
            }
            parts[colons] = Some(Box::new(self.expression()?));
        }
        if colons > 0 {
            return Ok(Expr::Slice(Box::new(value), parts));
        }
        match parts[0].take() {
            Some(index) => Ok(Expr::Item(Box::new(value), index)),
            None => Err("an empty subscript".to_string()),
        }
    }

    /// The arguments of a call, after the opening parenthesis.
    fn arguments(&mut self) -> Parsed<Arguments> {
        let mut arguments = Arguments::default();
        while !self.take_op(")") {
            let after = self.tokens.get(self.pos + 1);
            match (self.peek(), after) {
                (Some(Token::Name(name)), Some(Token::Op("="))) => {
                    let name = name.clone();
                    self.pos += 2;
                    arguments.named.push((name, self.expression()?));
                }
                _ => arguments.positional.push(self.expression()?),
            }
            if !self.take_op(",") {
                self.expect_op(")")?;
                break;
            }
        }
        Ok(arguments)
    }

    /// A filter's name and arguments.
    fn applied(&mut self) -> Parsed<Applied> {
        let name = self.name()?;
        let arguments = match self.take_op("(") {
            true => self.arguments()?,
            false => Arguments::default(),
        };
        Ok(Applied { name, arguments })
    }

    /// Filters and tests after a value.
    fn filters(&mut self, mut value: Expr) -> Parsed<Expr> {
        loop {
            if self.take_op("|") {
                value = Expr::Filter(Box::new(value), self.applied()?);
            } else if self.take_name("is") {
                let negated = self.take_name("not");
                let name = self.name()?;
                let arguments = if self.take_op("(") {
                    self.arguments()?
                } else if self.test_argument() {
                    // One argument may follow without parentheses.
                    let argument = self.primary()?;
                    Arguments {
                        positional: vec![self.postfix(argument)?],
                        named: Vec::new(),
                    }
                } else {
                    Arguments::default()
                };
                value = Expr::Test(Box::new(value), Applied { name, arguments }, negated);
            } else if self.take_op("(") {
                value = Expr::Call(Box::new(value), self.arguments()?);
            } else {
                return Ok(value);
            }
        }
    }

    /// Whether an argument of a test follows.
    fn test_argument(&self) -> bool {
        match self.peek() {
            Some(Token::Name(name)) => !matches!(
                name.as_str(),
                "else" | "or" | "and" | "if" | "is" | "in" | "not"
            ),
            Some(Token::Str(_) | Token::Int(_) | Token::Float(_)) => true,
            Some(Token::Op(op)) => matches!(*op, "[" | "{"),
            _ => false,
        }
    }
}
