//! Takes out the ways through a grammar that lead nowhere.
//!
//! A schema can ask for what a notation has no spelling for, such as a text
//! where the marker before a value says that it is none. In the rules that is
//! a choice of nothing. What needs it can never be whole either, and a model
//! that went that way would be stuck.

use std::collections::HashSet;

use super::{Member, Node, Rules};

pub(super) fn prune(rules: &mut Rules) {
    let mut dead: HashSet<String> = HashSet::new();
    loop {
        let more: Vec<String> = rules
            .iter()
            .filter(|(name, node)| !dead.contains(name) && is_dead(node, &dead))
            .map(|(name, _)| name.clone())
            .collect();
        if more.is_empty() {
            break;
        }
        dead.extend(more);
    }
    for (_, node) in rules {
        clear(node, &dead);
    }
}

/// Whether no text matches `node`, given the rules that none does.
fn is_dead(node: &Node, dead: &HashSet<String>) -> bool {
    match node {
        Node::Literal(_) | Node::Class(_) | Node::Tokens(_) => false,
        Node::Rule(name) => dead.contains(name),
        Node::Sequence(items) => items.iter().any(|item| is_dead(item, dead)),
        Node::Choice(items) => items.iter().all(|item| is_dead(item, dead)),
        Node::Repeat(item, min, _) => *min > 0 && is_dead(item, dead),
        Node::Members(members) => {
            let missing = |member: &Member| member.required && is_dead(&member.node, dead);
            members.named.iter().any(missing) || is_dead(&members.after, dead)
        }
    }
}

/// Leaves out the parts of `node` that no text matches.
fn clear(node: &mut Node, dead: &HashSet<String>) {
    if is_dead(node, dead) {
        *node = Node::Choice(Vec::new());
    }
    match node {
        Node::Literal(_) | Node::Class(_) | Node::Tokens(_) | Node::Rule(_) => {}
        Node::Sequence(items) => items.iter_mut().for_each(|item| clear(item, dead)),
        Node::Choice(items) => {
            items.retain(|item| !is_dead(item, dead));
            items.iter_mut().for_each(|item| clear(item, dead));
        }
        Node::Repeat(item, ..) if is_dead(item, dead) => *node = Node::Sequence(Vec::new()),
        Node::Repeat(item, ..) => clear(item, dead),
        Node::Members(members) => {
            for member in members.named.iter_mut().chain(&mut members.others) {
                clear(&mut member.node, dead);
                member.early.iter_mut().for_each(|node| clear(node, dead));
            }
            clear(&mut members.between, dead);
        }
    }
}
