//! Output that follows a grammar.
//!
//! A grammar comes from GBNF, llama.cpp's notation ([`Grammar::parse`]), or
//! from a JSON schema ([`Grammar::from_schema`]). The rule `root` is where
//! the output starts.
//!
//! Rules are compiled to bytes, not characters. A character class becomes
//! the UTF-8 byte sequences of its characters, so a token that ends in the
//! middle of a character needs no special case.
//!
//! What may come next is a set of stacks. Each stack holds the places to
//! return to, and the next byte range to match is on top. An empty stack
//! means the grammar is complete. Adding a byte keeps the stacks it fits,
//! moved past it, with every rule opened that could come next.
//!
//! GBNF may also ask for tokens, by number (`<[1000]>`) or by name
//! (`<think>`), whatever they write. Those stand on a stack like a byte range
//! does and are passed by a token as a whole. A token that the grammar asks
//! for anywhere is never met by its text.
//!
//! The members of an object may come in any order, each at most once. Rules
//! for every order would be too many, so there is a step for it. While it is on
//! a stack, the entries under it say which of the members came.
//!
//! A [`Constraint`] follows a grammar over a model's tokens.

mod constraint;
mod gbnf;
mod pattern;
mod prune;
mod schema;
#[cfg(test)]
pub(crate) mod tests;
mod until;

pub use constraint::{Constraint, TokenBytes};
pub use schema::Tags;
pub(crate) use schema::{
    ANY_WORD, Builder, ITEM, NO_TEXTS, Notation, is_word, kind_of, literal, marker, optional,
    repeat, resolve, rule, takes, word,
};

use std::collections::{HashMap, HashSet};

use crate::error::{Error, Result};
use crate::json::Json;

/// The most copies of an expression `{m,n}` may make.
const MAX_REPEAT: u32 = 2000;

/// The most steps a compiled grammar may have. A grammar needs more only
/// by accident, such as a repeat of a repeat.
const MAX_ELEMENTS: usize = 400_000;

/// The most stacks a state may hold. A grammar that can be read in more
/// ways than this is ambiguous beyond use, and the state keeps no more.
const MAX_STACKS: usize = 4096;

/// One step of an alternative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Element {
    /// A byte between the two bounds, inclusive.
    Byte(u8, u8),
    /// Whatever the rule with this number matches.
    Rule(u32),
    /// A token of the set with this number, in `Grammar::tokens`.
    Tokens(u32),
    /// The members with this number, in `Grammar::members`. Three of them
    /// stand in a row, one for each [`Step`], and then the rule of what
    /// follows the last member.
    Members(u32, Step),
    /// The end of the alternative.
    End,
}

/// Where among the members of an object a stack is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// Before the first. There may be none.
    First,
    /// After one: another may follow, or the end.
    Next,
    /// After what stands between two: another has to follow.
    Pick,
}

/// The members of an object, compiled.
#[derive(Clone, Debug)]
struct MemberRules {
    /// The rules of each member: while one is still missing after it that has
    /// to come, and when none is.
    rules: Vec<[u32; 2]>,
    /// Those of any other member, which may come any number of times. It
    /// counts as one more of `rules`.
    others: Option<[u32; 2]>,
    /// Which members have to come, a bit for each.
    required: Vec<u32>,
    /// Whether they come in the order of `rules`.
    ordered: bool,
    /// The rule of what stands between two.
    between: u32,
}

impl MemberRules {
    /// Whether a member that has to come is not among those that `came`.
    fn misses(&self, came: &[u32]) -> bool {
        let mut words = self.required.iter().zip(came);
        words.any(|(required, came)| required & !came != 0)
    }

    /// Whether the member with this number may come after those that `came`.
    fn takes(&self, came: &[u32], index: usize) -> bool {
        let bit = |index: usize| came[index / 32] >> (index % 32) & 1 == 1;
        let again = index == self.rules.len();
        if bit(index) && !again {
            return false;
        }
        // In order, nothing that comes later came yet, and nothing that has
        // to come is left out.
        !self.ordered
            || (!(index + 1..=self.rules.len()).any(bit)
                && !(0..index).any(|before| {
                    self.required[before / 32] >> (before % 32) & 1 == 1 && !bit(before)
                }))
    }

    /// The numbers of the members that may come after those that `came`, each
    /// with its rules.
    fn left<'m>(&'m self, came: &'m [u32]) -> impl Iterator<Item = (usize, [u32; 2])> + 'm {
        let all = self.rules.iter().chain(&self.others).copied().enumerate();
        all.filter(|&(index, _)| self.takes(came, index))
    }
}

/// Tokens that a grammar asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TokenSet {
    /// The text of the one token, such as `<think>`, until its number was
    /// looked up.
    name: Option<String>,
    /// Their numbers, as ranges with both ends included.
    ids: Vec<(u32, u32)>,
    /// Whether it is every token but these.
    not: bool,
}

impl TokenSet {
    fn names(&self, token: u32) -> bool {
        self.ids
            .iter()
            .any(|&(low, high)| (low..=high).contains(&token))
    }

    fn matches(&self, token: u32) -> bool {
        self.names(token) != self.not
    }
}

/// A compiled grammar.
#[derive(Clone, Debug)]
pub struct Grammar {
    /// Every alternative of every rule, one after another, each ending in
    /// [`Element::End`].
    elements: Vec<Element>,
    /// Where each rule's alternatives start in `elements`.
    rules: Vec<Vec<u32>>,
    /// The rule named `root`.
    root: u32,
    /// The tokens it asks for.
    tokens: Vec<TokenSet>,
    /// The members of its objects.
    members: Vec<MemberRules>,
}

/// A place in a grammar: the stacks of positions in `Grammar::elements`
/// that could come next. The last position of a stack is the next element,
/// and the others are where to return to. The members of an object also have
/// entries that say which of them came. Sorted, without repeats.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct State {
    stacks: Vec<Vec<u32>>,
}

impl Grammar {
    /// Compiles a grammar written in GBNF. The numbers of the tokens that it
    /// asks for by name are up to [`find_tokens`](Self::find_tokens).
    pub fn parse(text: &str) -> Result<Grammar> {
        compile(gbnf::rules(text)?)
    }

    /// Whether it asks for tokens by name whose numbers are not known yet.
    pub fn needs_tokens(&self) -> bool {
        self.tokens.iter().any(|set| set.name.is_some())
    }

    /// Looks up the tokens that it asks for by name, in the vocabulary of the
    /// model that will follow it. `find` says which token has a text.
    pub fn find_tokens(&mut self, find: impl Fn(&str) -> Option<u32>) -> Result<()> {
        for set in &mut self.tokens {
            if let Some(name) = &set.name {
                let token = find(name).ok_or_else(|| {
                    Error::invalid(format!("grammar: {name} is not one token of this model"))
                })?;
                set.ids = vec![(token, token)];
                set.name = None;
            }
        }
        Ok(())
    }

    /// Whether it asks for `token`, or for any but that one. Such a token is
    /// never met by what it writes.
    pub fn names(&self, token: u32) -> bool {
        self.tokens.iter().any(|set| set.names(token))
    }

    /// Compiles the grammar of the JSON documents a schema describes. An
    /// empty schema, `{}`, stands for any object.
    pub fn from_schema(schema: &Json) -> Result<Grammar> {
        let mut document = Builder::document()?;
        let root = document.values(schema)?;
        document.grammar(root)
    }

    /// The grammar of any JSON object.
    pub fn json_object() -> Grammar {
        Grammar::from_schema(&Json::Object(Vec::new())).expect("the schema is known to be valid")
    }

    /// Where a grammar starts.
    pub fn start(&self) -> State {
        let mut work = Vec::new();
        let mut seen = HashSet::new();
        for &at in &self.rules[self.root as usize] {
            work.push(vec![at]);
        }
        self.settle(work, &mut seen)
    }

    /// The state after one more byte. Empty when the byte does not fit.
    pub fn advance(&self, state: &State, byte: u8) -> State {
        self.pass(
            state,
            |next| matches!(next, Element::Byte(low, high) if (low..=high).contains(&byte)),
        )
    }

    /// Like [`advance`](Self::advance), where the grammar has no choice but
    /// this byte, as in a literal.
    fn advance_exactly(&self, state: &State, byte: u8) -> State {
        self.pass(state, |next| next == Element::Byte(byte, byte))
    }

    /// Whether a literal of the grammar holds `text`.
    pub fn spells(&self, text: &[u8]) -> bool {
        let same = |(element, byte): (&Element, &u8)| *element == Element::Byte(*byte, *byte);
        let mut places = self.elements.windows(text.len().max(1));
        places.any(|elements| elements.iter().zip(text).all(same))
    }

    /// The state after a token that the grammar asks for as such.
    fn advance_token(&self, state: &State, token: u32) -> State {
        let sets = &self.tokens;
        self.pass(
            state,
            |next| matches!(next, Element::Tokens(set) if sets[set as usize].matches(token)),
        )
    }

    /// The state after the stacks whose next element `fits`.
    fn pass(&self, state: &State, fits: impl Fn(Element) -> bool) -> State {
        let mut work = Vec::new();
        for stack in &state.stacks {
            let fits = |&top: &u32| fits(self.elements[top as usize]);
            if stack.last().is_some_and(fits) {
                let mut next = stack.clone();
                *next.last_mut().expect("not empty") += 1;
                work.push(next);
            }
        }
        self.settle(work, &mut HashSet::new())
    }

    /// Opens rules until every stack has a byte range or tokens on top, or is
    /// empty.
    fn settle(&self, mut work: Vec<Vec<u32>>, seen: &mut HashSet<Vec<u32>>) -> State {
        let mut stacks: Vec<Vec<u32>> = Vec::new();
        // The stacks that the first element of one leads to.
        let mut opened: Vec<Vec<u32>> = Vec::new();
        while let Some(mut stack) = work.pop() {
            if stacks.len() >= MAX_STACKS {
                break;
            }
            loop {
                let Some(&top) = stack.last() else {
                    stacks.push(Vec::new());
                    break;
                };
                match self.elements[top as usize] {
                    Element::End => {
                        stack.pop();
                    }
                    Element::Byte(..) | Element::Tokens(_) => {
                        stacks.push(stack);
                        break;
                    }
                    Element::Rule(rule) => {
                        // A rule at the end of an alternative is not
                        // returned to, so a list read from right to left
                        // does not grow the stack.
                        stack.pop();
                        if self.elements[top as usize + 1] != Element::End {
                            stack.push(top + 1);
                        }
                        self.open(rule, stack, &mut opened);
                        break;
                    }
                    Element::Members(members, step) => {
                        self.choose(members, step, stack, &mut opened);
                        break;
                    }
                }
            }
            for next in opened.drain(..) {
                if seen.insert(next.clone()) {
                    work.push(next);
                }
            }
        }
        stacks.sort_unstable();
        stacks.dedup();
        State { stacks }
    }

    /// Adds the stacks that begin an alternative of `rule` on `stack`.
    fn open(&self, rule: u32, stack: Vec<u32>, opened: &mut Vec<Vec<u32>>) {
        opened.extend(self.rules[rule as usize].iter().map(|&start| {
            let mut next = stack.clone();
            next.push(start);
            next
        }));
    }

    /// Adds the stacks that follow one that is among the members of an
    /// object. Its last entry is the step, and those under it say which of the
    /// members came, once there is one.
    fn choose(&self, members: u32, step: Step, mut stack: Vec<u32>, opened: &mut Vec<Vec<u32>>) {
        let members = &self.members[members as usize];
        let at = stack.pop().expect("the step itself");
        // Where the steps and what follows them are.
        let first = at - step as u32;
        let (next, pick, after) = (first + 1, first + 2, first + 3);
        let words = members.required.len();
        let came = match step {
            Step::First => vec![0; words],
            Step::Next | Step::Pick => stack.split_off(stack.len() - words),
        };
        let on = |entries: &[u32], place: u32| {
            let mut stack = stack.clone();
            stack.extend_from_slice(entries);
            stack.push(place);
            stack
        };
        if step != Step::Pick && !members.misses(&came) {
            // Without any member there is nothing after the last.
            let nothing = u32::from(step == Step::First);
            opened.push(on(&[], after + nothing));
        }
        if step == Step::Next {
            if members.left(&came).next().is_some() {
                self.open(members.between, on(&came, pick), opened);
            }
            return;
        }
        for (index, rules) in members.left(&came) {
            let mut now = came.clone();
            now[index / 32] |= 1 << (index % 32);
            let rule = rules[usize::from(!members.misses(&now))];
            self.open(rule, on(&now, next), opened);
        }
    }
}

impl State {
    /// Whether the grammar could end here.
    pub fn complete(&self) -> bool {
        self.stacks.first().is_some_and(Vec::is_empty)
    }

    /// Whether nothing at all fits here: an earlier byte broke the grammar.
    pub fn dead(&self) -> bool {
        self.stacks.is_empty()
    }
}

/// An expression as it is written, before it is compiled to bytes.
pub(crate) enum Node {
    /// Characters that match one after another.
    Literal(String),
    /// One character from the given ranges, which are sorted and apart.
    Class(Vec<(u32, u32)>),
    /// One token.
    Tokens(TokenSet),
    /// What the named rule matches.
    Rule(String),
    /// Everything in order.
    Sequence(Vec<Node>),
    /// One of several.
    Choice(Vec<Node>),
    /// A number of copies, with no upper limit when there is none.
    Repeat(Box<Node>, u32, Option<u32>),
    /// The members of an object.
    Members(Box<Members>),
}

/// The members of an object as they are written. None of them is empty.
pub(crate) struct Members {
    /// Each comes at most once.
    named: Vec<Member>,
    /// What other members look like, if there may be any.
    others: Option<Member>,
    /// Whether they come in this order, the others last.
    ordered: bool,
    /// What stands between two.
    between: Node,
    /// What follows the last, if there is one.
    after: Node,
}

/// A member of an object.
struct Member {
    node: Node,
    /// How it is written while a member is still missing after it that has to
    /// come, if that is another way.
    early: Option<Node>,
    /// Whether it has to come.
    required: bool,
}

/// The rules of a grammar in the order they were written.
type Rules = Vec<(String, Node)>;

/// Ranges of characters in order, with those that touch joined.
fn merged(mut ranges: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    ranges.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::new();
    for (low, high) in ranges {
        match merged.last_mut() {
            Some(last) if low <= last.1.saturating_add(1) => last.1 = last.1.max(high),
            _ => merged.push((low, high)),
        }
    }
    merged
}

/// The ranges of every character that is in none of `ranges`.
fn complement(ranges: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    let mut rest = Vec::new();
    let mut next = 0;
    for (low, high) in merged(ranges) {
        if low > next {
            rest.push((next, low - 1));
        }
        next = high + 1;
    }
    if next <= char::MAX as u32 {
        rest.push((next, char::MAX as u32));
    }
    rest
}

/// Turns what the parser read into steps on bytes.
struct Compiler {
    /// The numbers of the written rules, by name.
    names: HashMap<String, u32>,
    /// The alternatives of every rule, including the ones made along the
    /// way.
    rules: Vec<Vec<Vec<Element>>>,
    /// How many of `rules` were named.
    elements: usize,
    /// The sets of tokens so far.
    tokens: Vec<TokenSet>,
    /// The members of objects so far.
    members: Vec<MemberRules>,
}

/// Compiles the rules of a grammar.
fn compile(written: Rules) -> Result<Grammar> {
    let mut compiler = Compiler {
        names: HashMap::new(),
        rules: Vec::new(),
        elements: 0,
        tokens: Vec::new(),
        members: Vec::new(),
    };
    for (name, _) in &written {
        let id = compiler.rules.len() as u32;
        compiler.names.insert(name.clone(), id);
        compiler.rules.push(Vec::new());
    }
    let Some(&root) = compiler.names.get("root") else {
        return Err(Error::invalid("grammar: there is no rule named root"));
    };
    for (id, (_, node)) in written.iter().enumerate() {
        let alternatives = match node {
            Node::Choice(items) => items
                .iter()
                .map(|item| compiler.lower(item))
                .collect::<Result<Vec<_>>>()?,
            other => vec![compiler.lower(other)?],
        };
        compiler.rules[id] = alternatives;
    }
    let mut elements = Vec::new();
    let mut rules = Vec::with_capacity(compiler.rules.len());
    for alternatives in &compiler.rules {
        let mut starts = Vec::with_capacity(alternatives.len());
        for alternative in alternatives {
            starts.push(elements.len() as u32);
            elements.extend_from_slice(alternative);
            elements.push(Element::End);
        }
        rules.push(starts);
    }
    if let Some(rule) = left_recursive(&compiler.rules, &compiler.members) {
        let name = compiler
            .names
            .iter()
            .find(|&(_, &id)| id == rule)
            .map_or("a group", |(name, _)| name);
        return Err(Error::invalid(format!(
            "grammar: {name} is left recursive, so it could repeat without reading anything"
        )));
    }
    Ok(Grammar {
        elements,
        rules,
        root,
        tokens: compiler.tokens,
        members: compiler.members,
    })
}

impl Compiler {
    /// Adds a rule and returns its number.
    fn rule(&mut self, alternatives: Vec<Vec<Element>>) -> Result<u32> {
        self.elements += alternatives
            .iter()
            .map(|alternative| alternative.len() + 1)
            .sum::<usize>();
        if self.elements > MAX_ELEMENTS {
            return Err(Error::invalid("grammar: it is too large"));
        }
        self.rules.push(alternatives);
        Ok(self.rules.len() as u32 - 1)
    }

    /// The steps that match `node`.
    fn lower(&mut self, node: &Node) -> Result<Vec<Element>> {
        Ok(match node {
            Node::Literal(text) => text.bytes().map(|byte| Element::Byte(byte, byte)).collect(),
            Node::Class(ranges) => {
                let sequences: Vec<Vec<Element>> = ranges
                    .iter()
                    .flat_map(|&(low, high)| utf8_sequences(low, high))
                    .map(|bytes| {
                        bytes
                            .into_iter()
                            .map(|(low, high)| Element::Byte(low, high))
                            .collect()
                    })
                    .collect();
                match &sequences[..] {
                    [one] if one.len() == 1 => one.clone(),
                    _ => vec![Element::Rule(self.rule(sequences)?)],
                }
            }
            Node::Tokens(set) => {
                let known = self.tokens.iter().position(|known| known == set);
                let at = known.unwrap_or(self.tokens.len());
                if known.is_none() {
                    self.tokens.push(set.clone());
                }
                vec![Element::Tokens(at as u32)]
            }
            Node::Rule(name) => vec![Element::Rule(self.names.get(name).copied().ok_or_else(
                || Error::invalid(format!("grammar: the rule {name} is not defined")),
            )?)],
            Node::Sequence(items) => {
                let mut steps = Vec::new();
                for item in items {
                    steps.extend(self.lower(item)?);
                }
                steps
            }
            Node::Choice(items) => {
                let alternatives = items
                    .iter()
                    .map(|item| self.lower(item))
                    .collect::<Result<Vec<_>>>()?;
                vec![Element::Rule(self.rule(alternatives)?)]
            }
            Node::Repeat(item, min, max) => self.repeat(item, *min, *max)?,
            Node::Members(members) => self.members(members)?,
        })
    }

    /// The members of an object: a step for each place among them, and what
    /// follows the last.
    fn members(&mut self, members: &Members) -> Result<Vec<Element>> {
        let mut required = vec![0; (members.named.len() + 1).div_ceil(32)];
        for (index, _) in members.named.iter().enumerate().filter(|(_, m)| m.required) {
            required[index / 32] |= 1 << (index % 32);
        }
        let mut both = |member: &Member| -> Result<[u32; 2]> {
            let last = self.rule_of(&member.node)?;
            let early = member.early.as_ref().map(|node| self.rule_of(node));
            Ok([early.transpose()?.unwrap_or(last), last])
        };
        let rules = members.named.iter().map(&mut both);
        let rules = rules.collect::<Result<Vec<_>>>()?;
        let others = members.others.as_ref().map(both).transpose()?;
        let compiled = MemberRules {
            rules,
            others,
            required,
            ordered: members.ordered,
            between: self.rule_of(&members.between)?,
        };
        let after = self.rule_of(&members.after)?;
        let at = self.members.len() as u32;
        self.members.push(compiled);
        let steps = [Step::First, Step::Next, Step::Pick];
        let mut steps: Vec<Element> = steps.map(|step| Element::Members(at, step)).to_vec();
        steps.push(Element::Rule(after));
        Ok(steps)
    }

    /// The number of a rule that matches `node`.
    fn rule_of(&mut self, node: &Node) -> Result<u32> {
        let steps = self.lower(node)?;
        match steps[..] {
            [Element::Rule(rule)] => Ok(rule),
            _ => self.rule(vec![steps]),
        }
    }

    /// `item` repeated between `min` and `max` times, or without limit.
    fn repeat(&mut self, item: &Node, min: u32, max: Option<u32>) -> Result<Vec<Element>> {
        let copy = self.lower(item)?;
        let mut steps = Vec::new();
        if copy.is_empty() {
            return Ok(steps);
        }
        if (min as usize).saturating_mul(copy.len()) + self.elements > MAX_ELEMENTS {
            return Err(Error::invalid("grammar: it is too large"));
        }
        for _ in 0..min {
            steps.extend_from_slice(&copy);
        }
        match max {
            // The rest is one rule that takes another copy, or stops.
            None => {
                let star = self.rules.len() as u32;
                self.rule(vec![Vec::new()])?;
                let mut more = copy.clone();
                more.push(Element::Rule(star));
                self.rules[star as usize] = vec![more, Vec::new()];
                self.elements += copy.len() + 1;
                steps.push(Element::Rule(star));
            }
            // A chain of optional copies, built from the last to the first.
            Some(max) => {
                let mut tail: Option<u32> = None;
                for _ in min..max {
                    let mut more = copy.clone();
                    more.extend(tail.map(Element::Rule));
                    tail = Some(self.rule(vec![more, Vec::new()])?);
                }
                steps.extend(tail.map(Element::Rule));
            }
        }
        Ok(steps)
    }
}

/// A rule that can reach itself without reading anything, if there is one.
fn left_recursive(rules: &[Vec<Vec<Element>>], members: &[MemberRules]) -> Option<u32> {
    // What of an alternative comes after the element at `at`, if that can
    // match nothing. The steps of members and what follows the last of them are
    // four elements.
    let past = |element: &Element, at: usize, nullable: &[bool]| match element {
        Element::Rule(rule) if nullable[*rule as usize] => Some(at + 1),
        Element::Members(group, _) => {
            let required = &members[*group as usize].required;
            required.iter().all(|&word| word == 0).then_some(at + 4)
        }
        _ => None,
    };
    // The rules that can match nothing.
    let mut nullable = vec![false; rules.len()];
    loop {
        let mut changed = false;
        for (id, alternatives) in rules.iter().enumerate() {
            let can_be_empty = alternatives.iter().any(|alternative| {
                let mut at = 0;
                while let Some(element) = alternative.get(at) {
                    match past(element, at, &nullable) {
                        Some(next) => at = next,
                        None => return false,
                    }
                }
                true
            });
            if can_be_empty && !nullable[id] {
                nullable[id] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Which rules stand first in each, past those that can be empty. A cycle
    // among them never reads a byte.
    let first = |id: usize| -> Vec<u32> {
        let mut next = Vec::new();
        for alternative in &rules[id] {
            let mut at = 0;
            while let Some(element) = alternative.get(at) {
                match element {
                    Element::Rule(rule) => next.push(*rule),
                    Element::Members(group, _) => {
                        let group = &members[*group as usize];
                        next.extend(group.rules.iter().chain(&group.others).flatten());
                    }
                    _ => {}
                }
                match past(element, at, &nullable) {
                    Some(after) => at = after,
                    None => break,
                }
            }
        }
        next
    };
    // A depth-first search without recursion: 0 new, 1 open, 2 done.
    let mut state = vec![0u8; rules.len()];
    for start in 0..rules.len() {
        if state[start] != 0 {
            continue;
        }
        let mut path: Vec<(usize, Vec<u32>, usize)> = vec![(start, first(start), 0)];
        state[start] = 1;
        while let Some((id, next, index)) = path.last_mut() {
            match next.get(*index) {
                Some(&rule) => {
                    *index += 1;
                    let rule = rule as usize;
                    match state[rule] {
                        1 => return Some(rule as u32),
                        0 => {
                            state[rule] = 1;
                            path.push((rule, first(rule), 0));
                        }
                        _ => {}
                    }
                }
                None => {
                    state[*id] = 2;
                    path.pop();
                }
            }
        }
    }
    None
}

/// The byte sequences of the characters from `low` to `high`, each a run of
/// byte ranges. Characters in the gap that UTF-8 does not use are left out.
fn utf8_sequences(low: u32, high: u32) -> Vec<Vec<(u8, u8)>> {
    let mut out = Vec::new();
    let mut work = vec![(low, high)];
    'next: while let Some((mut low, mut high)) = work.pop() {
        loop {
            if low > high {
                continue 'next;
            }
            // The surrogates, U+D800 to U+DFFF, are not characters.
            if low <= 0xdfff && high >= 0xd800 {
                work.push((0xe000, high));
                high = 0xd7ff;
                if low > high {
                    low = 0xe000;
                    continue;
                }
                continue;
            }
            // Characters of one encoded length at a time.
            if let Some(last) = [0x7f, 0x7ff, 0xffff]
                .into_iter()
                .find(|&last| low <= last && last < high)
            {
                work.push((last + 1, high));
                high = last;
                continue;
            }
            // Ranges that share no encoded byte are split at the position
            // where they first differ, until each byte has a range.
            let length = match low {
                0..=0x7f => 1,
                0x80..=0x7ff => 2,
                0x800..=0xffff => 3,
                _ => 4,
            };
            let mut split = false;
            for index in 1..length {
                let mask = (1u32 << (6 * index)) - 1;
                if low & !mask != high & !mask {
                    if low & mask != 0 {
                        work.push(((low | mask) + 1, high));
                        high = low | mask;
                        split = true;
                        break;
                    }
                    if high & mask != mask {
                        work.push((high & !mask, high));
                        high = (high & !mask) - 1;
                        split = true;
                        break;
                    }
                }
            }
            if split {
                continue;
            }
            let encode = |c: u32| {
                let mut bytes = [0u8; 4];
                let c = char::from_u32(c).expect("not a surrogate");
                let n = c.encode_utf8(&mut bytes).len();
                (bytes, n)
            };
            let ((first, n), (last, _)) = (encode(low), encode(high));
            out.push((0..n).map(|i| (first[i], last[i])).collect());
            continue 'next;
        }
    }
    out
}
