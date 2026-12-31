//! Keeps an answer to a grammar.

use std::sync::Arc;

use super::Trigger;
use super::channels::Channels;
use crate::error::{Error, Result};
use crate::grammar::{Constraint, Grammar, TokenBytes};
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;

/// Keeps an answer to a grammar.
pub(super) struct Rail {
    constraint: Constraint,
    tokens: Arc<TokenBytes>,
    /// Whether the grammar is that of a part of the output, a tool call,
    /// rather than all of the answer.
    part: bool,
    /// Whether any of the answer was written.
    started: bool,
    /// Whether the answer may still come after white space. One token of it
    /// is let through, so that a model cannot write it without end.
    blank: bool,
    /// Whether the grammar is that of the reasoning as well, since it asks for
    /// the tokens around it.
    whole: bool,
    /// What the grammar waits for, if it does not hold yet.
    waiting: Option<Waiting>,
    /// The logits with the tokens that do not fit taken out.
    logits: Vec<f32>,
}

/// A grammar that holds from one of its triggers on.
struct Waiting {
    triggers: Vec<Trigger>,
    /// What was written, the text of control tokens too.
    text: Vec<u8>,
    /// Its tokens, each with where its text begins.
    tokens: Vec<(u32, usize)>,
}

impl Waiting {
    /// Adds `token`, which writes `piece`. Returns where the grammar begins,
    /// if a trigger came with it.
    fn add(&mut self, token: u32, piece: &[u8]) -> Option<usize> {
        let before = self.text.len();
        self.tokens.push((token, before));
        self.text.extend_from_slice(piece);
        let place = |trigger: &Trigger| match trigger {
            Trigger::Token(wanted) => (*wanted == token).then_some(before),
            Trigger::Word(word) => {
                // One that ends in an earlier token was found then.
                let from = (before + 1).saturating_sub(word.len());
                let mut places = self.text[from..].windows(word.len().max(1));
                let at = places.position(|text| text == word.as_bytes());
                at.map(|at| from + at)
            }
        };
        self.triggers.iter().filter_map(place).min()
    }
}

impl Rail {
    pub fn new(grammar: Arc<Grammar>, tokens: Arc<TokenBytes>) -> Rail {
        Rail {
            constraint: Constraint::new(grammar, Arc::clone(&tokens)),
            tokens,
            part: false,
            started: false,
            blank: true,
            whole: false,
            waiting: None,
            logits: Vec::new(),
        }
    }

    /// Lets the answer be free until one of `triggers` is written, if there
    /// are any.
    pub fn after(mut self, triggers: &[Trigger]) -> Rail {
        self.waiting = (!triggers.is_empty()).then(|| Waiting {
            triggers: triggers.to_vec(),
            text: Vec::new(),
            tokens: Vec::new(),
        });
        self
    }

    /// Holds the reasoning to the grammar too, if that has one of the tokens
    /// which stand around the reasoning.
    pub fn look_at(&mut self, channels: &Channels, tokenizer: &Tokenizer) {
        let grammar = self.constraint.grammar();
        let has = |token| grammar.names(token) || grammar.spells(tokenizer.token_text(token));
        let mut marks = channels.marks();
        self.whole = channels.around().into_iter().any(has)
            || marks.any(|mark| self.constraint.grammar().spells(mark.as_bytes()));
    }

    /// Whether the next token is the grammar's concern.
    pub fn holds(&self, channels: &Channels) -> bool {
        // A mark that was begun before the answer has to be written to its end.
        let marks = self.is_ahead() && channels.is_marking();
        self.whole || self.part || marks || channels.answering()
    }

    /// Whether the answer is still to begin, after the model's reasoning maybe.
    fn is_ahead(&self) -> bool {
        self.waiting.is_none() && !self.started && !self.whole
    }

    /// Keeps a part of the output to a grammar, of which `begun` is written.
    /// Nothing, if that does not fit.
    pub fn within(grammar: Grammar, tokens: Arc<TokenBytes>, begun: &str) -> Option<Rail> {
        let mut rail = Rail::new(Arc::new(grammar), tokens);
        rail.part = true;
        rail.started = true;
        rail.constraint.accept_text(begun).then_some(rail)
    }

    /// Whether the grammar is that of a part of the output.
    pub fn is_part(&self) -> bool {
        self.part
    }

    /// Guesses up to `limit` tokens from text that must come next.
    pub fn forced(&mut self, limit: usize, out: &mut Vec<u32>) {
        if self.started {
            self.constraint.forced(limit, out);
        }
    }

    /// Whether the answer is whole, with nothing that could follow.
    pub fn finished(&self) -> bool {
        self.waiting.is_none() && self.constraint.finished()
    }

    /// Follows a token that was not up to the model.
    pub fn accept(&mut self, token: u32) {
        if self.whole && self.waiting.is_none() {
            self.constraint.accept(token);
            self.started = true;
        }
    }

    /// Picks a token of the answer, or nothing when none fits.
    ///
    /// The choice is free at first and only checked, which is quick. If it
    /// does not fit, a second one is made among the tokens that do. Drawing
    /// by probability, the two steps together choose each token as often as
    /// drawing from the fitting ones alone would.
    pub fn sample(
        &mut self,
        sampler: &mut Sampler,
        logits: &[f32],
        history: &[u32],
        (channels, tokenizer): (&Channels, &Tokenizer),
    ) -> Result<Option<u32>> {
        if self.waiting.is_some() {
            let token = sampler.sample(logits, history);
            self.watch(token, tokenizer)?;
            return Ok(Some(token));
        }
        let (also, alone) = self.beside(channels, tokenizer);
        if alone {
            return Ok(Some(self.one_of(&also, sampler, logits, history)));
        }
        let mut token = sampler.sample(logits, history);
        if !self.constraint.allows(token) && !also.contains(&token) {
            self.logits.clear();
            self.logits.extend_from_slice(logits);
            if !self.constraint.apply(&mut self.logits, &also) {
                return Ok(None);
            }
            token = sampler.sample(&self.logits, history);
        }
        self.took(token);
        Ok(Some(token))
    }

    /// Follows `token`, which an earlier run of the same answer picked where
    /// [`sample`](Self::sample) would now. Nothing if none had fit there, and
    /// the model wrote it freely.
    pub fn follow(
        &mut self,
        token: u32,
        (channels, tokenizer): (&Channels, &Tokenizer),
    ) -> Result<Option<u32>> {
        if self.waiting.is_some() {
            self.watch(token, tokenizer)?;
            return Ok(Some(token));
        }
        let (also, alone) = self.beside(channels, tokenizer);
        let fits = also.contains(&token) || self.constraint.allows(token);
        if fits && !alone {
            self.took(token);
        }
        Ok(fits.then_some(token))
    }

    /// The tokens that may come beside those of the grammar, and whether no
    /// others may. Before the answer has begun, the model may still open its
    /// reasoning. White space between the two is not part of the answer.
    fn beside(&self, channels: &Channels, tokenizer: &Tokenizer) -> (Vec<u32>, bool) {
        let mut also = Vec::new();
        if self.is_ahead() {
            also.extend(channels.next_of_mark(tokenizer));
            if channels.is_marking() && !also.is_empty() {
                return (also, true);
            }
            also.extend(channels.markers());
            if channels.fresh && self.blank {
                also.extend_from_slice(self.tokens.blanks());
            }
        }
        (also, false)
    }

    /// Takes note of a token that was picked.
    fn took(&mut self, token: u32) {
        if self.constraint.allows(token) {
            self.constraint.accept(token);
            self.started = true;
        } else if self.tokens.blanks().contains(&token) {
            self.blank = false;
        }
    }

    /// Picks one of `tokens`.
    fn one_of(
        &mut self,
        tokens: &[u32],
        sampler: &mut Sampler,
        logits: &[f32],
        history: &[u32],
    ) -> u32 {
        let token = sampler.sample(logits, history);
        if tokens.contains(&token) {
            return token;
        }
        self.logits.clear();
        self.logits.resize(logits.len(), f32::NEG_INFINITY);
        for &token in tokens {
            self.logits[token as usize] = logits[token as usize];
        }
        sampler.sample(&self.logits, history)
    }

    /// Looks for a trigger once `token` was chosen freely. The grammar holds
    /// from the trigger on, so it follows what was written since then first.
    fn watch(&mut self, token: u32, tokenizer: &Tokenizer) -> Result<()> {
        let mut piece = Vec::new();
        tokenizer.append_piece(token, true, &mut piece);
        let begun = |waiting: &mut Waiting| waiting.add(token, &piece);
        let Some(start) = self.waiting.as_mut().and_then(begun) else {
            return Ok(());
        };
        let Some(Waiting { text, tokens, .. }) = self.waiting.take() else {
            return Ok(());
        };
        self.started = true;
        for (index, &(token, at)) in tokens.iter().enumerate() {
            let end = tokens.get(index + 1).map_or(text.len(), |&(_, next)| next);
            // The trigger may begin within a token.
            let fits = end <= start || self.constraint.accept_as(token, &text[at.max(start)..end]);
            if !fits {
                let begun = String::from_utf8_lossy(&text[start..]);
                let message = format!("grammar: it does not fit what began it, {begun:?}");
                return Err(Error::invalid(message));
            }
        }
        Ok(())
    }
}
