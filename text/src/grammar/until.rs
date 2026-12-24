//! Texts that stand as they are, up to a marker.
//!
//! Some models write the values of a call without quotes, as in
//! `<parameter=path>src/main.rs</parameter>`. The text ends where the marker
//! begins. Yet a file that is written that way may hold such a marker itself.
//! What tells the two apart is what follows: another value, or the end of the
//! call. So a text may go on after its end marker, until one of those is
//! whole.
//!
//! There is a rule for each beginning of a marker, for what was written of it
//! when a character comes (Aho and Corasick's way to look for several words at
//! once). A character that does not continue the marker leads to the longest
//! beginning that the text still ends with.

use std::collections::VecDeque;

use super::{Node, Rules, complement};

/// What follows a text, from its end marker on.
pub(super) struct Follows<'t> {
    pub text: &'t str,
    /// Whether it may come. If not, a text may not begin it either, or the
    /// model would find out when it is too late.
    pub allowed: bool,
}

/// One beginning of a marker.
#[derive(Default)]
struct State {
    /// The characters that lead to longer ones.
    next: Vec<(char, usize)>,
    /// The longest other beginning that this one ends with.
    back: usize,
    /// A text may not come here.
    barred: bool,
    /// The text may end here: its end marker was just written.
    ends: bool,
}

/// Adds the rule `name` of a text, up to and with the marker `end`. Each of
/// `follows` begins with it. `spaced` looks for them past white space, which
/// models put between tags.
pub(super) fn add(rules: &mut Rules, name: &str, end: &str, follows: &[Follows<'_>], spaced: bool) {
    let states = states(end, follows, spaced);
    let mut letters: Vec<char> = states
        .iter()
        .flat_map(|state| &state.next)
        .map(|&(c, _)| c)
        .collect();
    letters.sort_unstable();
    letters.dedup();
    let last = follows.is_empty() || follows.iter().any(|follows| follows.text == end);
    let rule = |state: usize| match state {
        0 => name.to_string(),
        state => format!("{name} {state}"),
    };
    const SPACE: [(u32, u32); 2] = [(0x09, 0x0d), (0x20, 0x20)];
    for (at, state) in states.iter().enumerate().filter(|(_, state)| !state.barred) {
        // What does not lead back to the beginning.
        let mut other = Vec::new();
        let mut steps = Vec::new();
        for &c in &letters {
            let to = step(&states, at, c);
            if to != 0 {
                other.push((u32::from(c), u32::from(c)));
                steps.extend((!states[to].barred).then_some((c, to)));
            }
        }
        let spaced = spaced && at != 0;
        other.extend(SPACE.into_iter().filter(|_| spaced));
        let after = |ranges: Vec<(u32, u32)>, next: String| {
            Node::Sequence(vec![Node::Class(ranges), Node::Rule(next)])
        };
        // The text goes on, with white space first in the rule `space`.
        let on = |space: &str| {
            let steps = steps
                .iter()
                .map(|&(c, to)| after(vec![(u32::from(c), u32::from(c))], rule(to)));
            let mut choices: Vec<Node> = steps.collect();
            choices.push(after(complement(other.clone()), rule(0)));
            choices.extend(spaced.then(|| after(SPACE.to_vec(), space.to_string())));
            choices
        };
        let mut choices = Vec::new();
        // Nothing can follow a marker that says it all.
        if !(state.ends && last) {
            // White space after an end is not another place to end at.
            let later = match state.ends && spaced {
                true => format!("{} later", rule(at)),
                false => rule(at),
            };
            choices = on(&later);
            if later != rule(at) {
                rules.push((later.clone(), Node::Choice(on(&later))));
            }
        }
        choices.extend(state.ends.then(|| Node::Sequence(Vec::new())));
        rules.push((rule(at), Node::Choice(choices)));
    }
}

/// The state after `c`.
fn step(states: &[State], from: usize, c: char) -> usize {
    let mut at = from;
    loop {
        if let Some(&(_, to)) = states[at].next.iter().find(|&&(next, _)| next == c) {
            return to;
        }
        if at == 0 {
            return 0;
        }
        at = states[at].back;
    }
}

/// The beginnings of what follows a text, the empty one first.
fn states(end: &str, follows: &[Follows<'_>], spaced: bool) -> Vec<State> {
    let mut states = vec![State::default()];
    // The states along `text`, which are made where there are none.
    let mut along = |text: &str| -> Vec<usize> {
        let mut path = Vec::new();
        let mut at = 0;
        for c in text.chars().filter(|c| !spaced || !c.is_whitespace()) {
            let known = states[at].next.iter().find(|&&(next, _)| next == c);
            at = match known {
                Some(&(_, to)) => to,
                None => {
                    let to = states.len();
                    states[at].next.push((c, to));
                    states.push(State::default());
                    to
                }
            };
            path.push(at);
        }
        path
    };
    let own = along(end);
    let paths: Vec<Vec<usize>> = follows.iter().map(|follows| along(follows.text)).collect();
    if let Some(&last) = own.last() {
        states[last].ends = true;
    }
    for (path, this) in paths.iter().zip(follows) {
        let others = || paths.iter().zip(follows).filter(|(_, other)| other.allowed);
        for &at in path.iter().skip(own.len()) {
            let shared = others().any(|(path, _)| path.contains(&at));
            states[at].barred |= !this.allowed && !shared;
        }
        // One that is whole ends the text.
        if let Some(&last) = path.last().filter(|_| path.len() > own.len()) {
            states[last].barred = true;
        }
    }
    // What a beginning ends with, from the short ones to the long ones.
    let mut open: VecDeque<usize> = states[0].next.iter().map(|&(_, to)| to).collect();
    while let Some(at) = open.pop_front() {
        let back = states[at].back;
        states[at].barred |= states[back].barred;
        states[at].ends |= states[back].ends;
        for (c, to) in states[at].next.clone() {
            states[to].back = step(&states, back, c);
            open.push_back(to);
        }
    }
    states
}
