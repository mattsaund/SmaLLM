//! A grammar followed over a model's tokens.
//!
//! Two questions come up for each token. May the one the sampler picked
//! follow what was written so far? If not, which tokens may? The second is
//! answered for the whole vocabulary at once. The pieces are sorted, so
//! tokens that share a beginning share the work, and a beginning that does
//! not fit skips every token under it.
//!
//! The states of a grammar are numbered as they are met, and the moves
//! between them are kept. Most of a JSON document is in the same few states,
//! so nearly every step is a look at a table.

use std::collections::HashMap;
use std::sync::Arc;

use super::{Element, Grammar, State};
use crate::tokenizer::Tokenizer;

/// The most states kept, at about a kilobyte each. Past it, all but the
/// ones in use are dropped.
const MAX_STATES: usize = 2048;

/// The most masks kept. One has a bit for each token of the vocabulary.
const MAX_MASKS: usize = 64;

/// The state that nothing leads out of, for what does not fit.
const DEAD: u32 = 0;

/// The states of a grammar that were met, numbered, and the moves between
/// them.
struct Machine {
    grammar: Arc<Grammar>,
    states: Vec<Arc<State>>,
    ids: HashMap<Arc<State>, u32>,
    /// Where each byte leads from a state, once any was asked for.
    moves: Vec<Option<Box<[u32; 256]>>>,
}

impl Machine {
    fn new(grammar: Arc<Grammar>) -> Machine {
        let mut machine = Machine {
            grammar,
            states: Vec::new(),
            ids: HashMap::new(),
            moves: Vec::new(),
        };
        machine.intern(State { stacks: Vec::new() });
        machine
    }

    /// The number of a state.
    fn intern(&mut self, state: State) -> u32 {
        if let Some(&id) = self.ids.get(&state) {
            return id;
        }
        let state = Arc::new(state);
        let id = self.states.len() as u32;
        self.states.push(Arc::clone(&state));
        self.ids.insert(state, id);
        self.moves.push(None);
        id
    }

    /// Where `byte` leads from a state.
    fn step(&mut self, id: u32, byte: u8) -> u32 {
        if let Some(moves) = &self.moves[id as usize] {
            return moves[byte as usize];
        }
        let moves = self.expand(id);
        let next = moves[byte as usize];
        self.moves[id as usize] = Some(moves);
        next
    }

    /// Works out where every byte leads. Bytes between two bounds of the
    /// ranges that could come next lead to the same state, so each such run
    /// is followed once.
    fn expand(&mut self, id: u32) -> Box<[u32; 256]> {
        let state = Arc::clone(&self.states[id as usize]);
        let grammar = Arc::clone(&self.grammar);
        let mut bounds = [false; 257];
        for &top in state.stacks.iter().filter_map(|stack| stack.last()) {
            if let Element::Byte(low, high) = grammar.elements[top as usize] {
                bounds[usize::from(low)] = true;
                bounds[usize::from(high) + 1] = true;
            }
        }
        let mut moves = Box::new([DEAD; 256]);
        let mut next = DEAD;
        for byte in 0..256 {
            if bounds[byte] {
                next = self.intern(grammar.advance(&state, byte as u8));
            }
            moves[byte] = next;
        }
        moves
    }

    /// The one byte that leads anywhere from a state, if there is one.
    fn only(&mut self, id: u32) -> Option<(u8, u32)> {
        // A state with a byte on top of many stacks is seldom forced, and
        // seen without working out where each byte leads.
        let stacks = &self.states[id as usize].stacks;
        let single = |stack: &Vec<u32>| match self.grammar.elements[*stack.last()? as usize] {
            Element::Byte(low, high) if low == high => Some(low),
            _ => None,
        };
        let byte = single(stacks.first()?)?;
        if !stacks.iter().all(|stack| single(stack) == Some(byte)) {
            return None;
        }
        Some((byte, self.step(id, byte)))
    }

    fn complete(&self, id: u32) -> bool {
        self.states[id as usize].complete()
    }

    /// Whether the grammar is complete and nothing can follow.
    fn finished(&self, id: u32) -> bool {
        let stacks = &self.states[id as usize].stacks;
        stacks.len() == 1 && stacks[0].is_empty()
    }

    fn full(&self) -> bool {
        self.states.len() > MAX_STATES
    }

    /// Drops every state but the ones named, which get new numbers.
    fn trim(&mut self, keep: &mut [u32]) {
        let kept: Vec<Arc<State>> = keep
            .iter()
            .map(|&id| Arc::clone(&self.states[id as usize]))
            .collect();
        *self = Machine::new(Arc::clone(&self.grammar));
        for (id, state) in keep.iter_mut().zip(kept) {
            *id = self.intern(State::clone(&state));
        }
    }
}

/// A vocabulary's tokens as bytes, in the order that lets tokens with the
/// same beginning be handled together.
pub struct TokenBytes {
    /// The bytes of every token, one after another.
    bytes: Vec<u8>,
    /// Where each token's bytes start, with one more for the end.
    starts: Vec<u32>,
    /// Tokens that write something, sorted by what they write.
    order: Vec<u32>,
    /// For each token of `order`, how many of its first bytes it shares with
    /// the one before it, up to 255.
    shared: Vec<u8>,
    /// Tokens that end the output.
    ends: Vec<u32>,
    /// Tokens that write nothing but white space.
    blanks: Vec<u32>,
}

impl TokenBytes {
    /// Collects the bytes of `tokenizer`'s tokens.
    pub fn new(tokenizer: &Tokenizer) -> TokenBytes {
        let tokens = 0..tokenizer.n_tokens() as u32;
        let ends = tokens
            .clone()
            .filter(|&token| tokenizer.is_end(token))
            .collect();
        // A control token writes nothing.
        TokenBytes::collect(tokens, ends, |token, out| {
            tokenizer.append_piece(token, false, out);
        })
    }

    /// Collects tokens whose bytes `write` appends. Those in `ends` have
    /// none.
    pub(super) fn collect(
        tokens: std::ops::Range<u32>,
        ends: Vec<u32>,
        mut write: impl FnMut(u32, &mut Vec<u8>),
    ) -> TokenBytes {
        let mut all = TokenBytes {
            bytes: Vec::new(),
            starts: vec![0],
            order: Vec::new(),
            shared: Vec::new(),
            ends,
            blanks: Vec::new(),
        };
        let mut order = Vec::new();
        for token in tokens {
            let before = all.bytes.len();
            if !all.ends.contains(&token) {
                write(token, &mut all.bytes);
            }
            if all.bytes.len() > before {
                order.push(token);
                if all.bytes[before..].iter().all(u8::is_ascii_whitespace) {
                    all.blanks.push(token);
                }
            }
            all.starts.push(all.bytes.len() as u32);
        }
        order.sort_unstable_by(|&a, &b| all.token(a).cmp(all.token(b)));
        let mut last: &[u8] = &[];
        let mut shared = Vec::with_capacity(order.len());
        for &token in &order {
            let text = all.token(token);
            let same = last.iter().zip(text).take_while(|(a, b)| a == b).count();
            shared.push(same.min(255) as u8);
            last = text;
        }
        all.order = order;
        all.shared = shared;
        all
    }

    /// The longest token that `text` starts with.
    fn longest(&self, text: &[u8]) -> Option<u32> {
        // In sorted order, the tokens that begin `text` come before it, the
        // longest last.
        let mut end = self
            .order
            .partition_point(|&token| self.token(token) <= text);
        while end > 0 {
            let token = self.order[end - 1];
            let bytes = self.token(token);
            if text.starts_with(bytes) {
                return Some(token);
            }
            // Only tokens that share the beginning can still fit.
            let shared = bytes.iter().zip(text).take_while(|(a, b)| a == b).count();
            if shared == 0 {
                return None;
            }
            let text = &text[..shared];
            end = self.order[..end].partition_point(|&token| self.token(token) <= text);
        }
        None
    }

    /// What a token writes.
    fn token(&self, token: u32) -> &[u8] {
        let (start, end) = (
            self.starts[token as usize] as usize,
            self.starts[token as usize + 1] as usize,
        );
        &self.bytes[start..end]
    }

    /// Tokens that write nothing but white space.
    pub fn blanks(&self) -> &[u32] {
        &self.blanks
    }

    /// Tokens in the vocabulary.
    fn len(&self) -> usize {
        self.starts.len() - 1
    }
}

/// The tokens that may follow a state, one bit each.
struct Mask(Vec<u64>);

impl Mask {
    fn get(&self, token: u32) -> bool {
        self.0
            .get(token as usize / 64)
            .is_some_and(|word| word >> (token % 64) & 1 == 1)
    }
}

/// A grammar followed over the tokens of a vocabulary.
pub struct Constraint {
    machine: Machine,
    tokens: Arc<TokenBytes>,
    state: u32,
    /// The masks of the states that needed one.
    masks: HashMap<u32, Arc<Mask>>,
}

impl Constraint {
    /// Starts at the beginning of `grammar`.
    pub fn new(grammar: Arc<Grammar>, tokens: Arc<TokenBytes>) -> Constraint {
        let start = grammar.start();
        let mut machine = Machine::new(grammar);
        let state = machine.intern(start);
        Constraint {
            machine,
            tokens,
            state,
            masks: HashMap::new(),
        }
    }

    /// Whether the grammar could end here.
    pub fn complete(&self) -> bool {
        self.machine.complete(self.state)
    }

    /// Whether the grammar ends here, with nothing that could follow.
    pub fn finished(&self) -> bool {
        self.machine.finished(self.state)
    }

    /// Whether `token` may come next.
    pub fn allows(&mut self, token: u32) -> bool {
        if token as usize >= self.tokens.len() {
            return false;
        }
        if self.tokens.ends.contains(&token) {
            return self.complete();
        }
        let after = self.after(token);
        after != DEAD && !self.tokens.token(token).is_empty()
    }

    /// Adds to `out` up to `limit` tokens that write what must come next, as
    /// far as there is only one way to go on.
    pub fn forced(&mut self, limit: usize, out: &mut Vec<u32>) {
        self.make_room();
        let mut text = Vec::new();
        let mut state = self.state;
        while text.len() < 8 * limit {
            let Some((byte, next)) = self.machine.only(state) else {
                break;
            };
            text.push(byte);
            state = next;
        }
        let mut rest = &text[..];
        for _ in 0..limit {
            let Some(token) = self.tokens.longest(rest) else {
                break;
            };
            out.push(token);
            rest = &rest[self.tokens.token(token).len()..];
        }
    }

    /// Follows `token`, which [`allows`](Self::allows) has passed. A token
    /// that ends the output changes nothing.
    pub fn accept(&mut self, token: u32) {
        if (token as usize) < self.tokens.len() {
            self.state = self.after(token);
        }
    }

    /// Follows text that did not come as tokens. Returns false when it does
    /// not fit.
    pub fn accept_text(&mut self, text: &str) -> bool {
        self.make_room();
        for byte in text.bytes() {
            if self.state == DEAD {
                break;
            }
            self.state = self.machine.step(self.state, byte);
        }
        self.state != DEAD
    }

    /// The state that `token` leads to. One with no bytes leads nowhere.
    fn after(&mut self, token: u32) -> u32 {
        self.make_room();
        let tokens = Arc::clone(&self.tokens);
        let mut state = self.state;
        for &byte in tokens.token(token) {
            if state == DEAD {
                break;
            }
            state = self.machine.step(state, byte);
        }
        state
    }

    /// Drops the states that are not in use when there are too many.
    fn make_room(&mut self) {
        if self.machine.full() {
            let mut keep = [self.state];
            self.machine.trim(&mut keep);
            self.state = keep[0];
            self.masks.clear();
        }
    }

    /// Writes negative infinity over the logits of the tokens that may not
    /// come next, all but those in `also`. Returns false, with nothing
    /// changed, when no token may.
    pub fn apply(&mut self, logits: &mut [f32], also: &[u32]) -> bool {
        let mask = self.mask();
        let kept: Vec<(u32, f32)> = also
            .iter()
            .filter_map(|&token| Some((token, *logits.get(token as usize)?)))
            .collect();
        if kept.is_empty() && mask.0.iter().all(|&word| word == 0) {
            return false;
        }
        for (token, logit) in logits.iter_mut().enumerate() {
            if !mask.get(token as u32) {
                *logit = f32::NEG_INFINITY;
            }
        }
        for (token, logit) in kept {
            logits[token as usize] = logit;
        }
        true
    }

    /// The tokens that may come next.
    fn mask(&mut self) -> Arc<Mask> {
        self.make_room();
        if let Some(mask) = self.masks.get(&self.state) {
            return Arc::clone(mask);
        }
        let mask = Arc::new(self.compute());
        if self.masks.len() >= MAX_MASKS {
            self.masks.clear();
        }
        self.masks.insert(self.state, Arc::clone(&mask));
        mask
    }

    /// Tries every token, sharing the states of the beginnings they share.
    fn compute(&mut self) -> Mask {
        let tokens = Arc::clone(&self.tokens);
        let mut bits = vec![0u64; tokens.len().div_ceil(64)];
        let mut allow = |token: u32| bits[token as usize / 64] |= 1 << (token % 64);
        if self.complete() {
            tokens.ends.iter().for_each(|&token| allow(token));
        }
        // `path[d]` is the state after the first `d` bytes of the last token
        // that was tried, as far as they fit.
        let mut path = vec![self.state];
        let mut index = 0;
        while index < tokens.order.len() {
            let token = tokens.order[index];
            let text = tokens.token(token);
            path.truncate(usize::from(tokens.shared[index]) + 1);
            let mut broken = None;
            for (depth, &byte) in text.iter().enumerate().skip(path.len() - 1) {
                if self.machine.full() {
                    // The path and the state the mask is for stay.
                    path.push(self.state);
                    self.machine.trim(&mut path);
                    self.state = path.pop().expect("pushed above");
                    self.masks.clear();
                }
                let next = self.machine.step(path[depth], byte);
                if next == DEAD {
                    broken = Some(depth + 1);
                    break;
                }
                path.push(next);
            }
            index += 1;
            match broken {
                None => allow(token),
                // Every token that starts with these bytes breaks too, and
                // they all come right after this one.
                Some(prefix) if prefix <= 255 => {
                    while index < tokens.order.len() && usize::from(tokens.shared[index]) >= prefix
                    {
                        index += 1;
                    }
                }
                Some(_) => {}
            }
        }
        Mask(bits)
    }
}
