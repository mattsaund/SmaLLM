//! Keeps an answer to a grammar.

use std::sync::Arc;

use super::channels::Channels;
use crate::grammar::{Constraint, Grammar, TokenBytes};
use crate::sampler::Sampler;

/// Keeps an answer to a grammar.
pub(super) struct Rail {
    constraint: Constraint,
    tokens: Arc<TokenBytes>,
    /// Whether the grammar is that of a part of the answer, the arguments of
    /// a tool call, rather than all of it.
    part: bool,
    /// Whether any of the answer was written.
    started: bool,
    /// Whether the answer may still come after white space. One token of it
    /// is let through, so that a model cannot write it without end.
    blank: bool,
    /// The logits with the tokens that do not fit taken out.
    logits: Vec<f32>,
}

impl Rail {
    pub fn new(grammar: Arc<Grammar>, tokens: Arc<TokenBytes>) -> Rail {
        Rail {
            constraint: Constraint::new(grammar, Arc::clone(&tokens)),
            tokens,
            part: false,
            started: false,
            blank: true,
            logits: Vec::new(),
        }
    }

    /// Keeps a part of the answer to a grammar, of which `begun` is written.
    /// Nothing, if that does not fit.
    pub fn within(grammar: Grammar, tokens: Arc<TokenBytes>, begun: &str) -> Option<Rail> {
        let mut rail = Rail::new(Arc::new(grammar), tokens);
        rail.part = true;
        rail.started = true;
        rail.constraint.accept_text(begun).then_some(rail)
    }

    /// Whether the grammar is that of a part of the answer.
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
        self.constraint.finished()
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
        channels: &Channels,
    ) -> Option<u32> {
        // Before the answer has begun, the model may still open its
        // reasoning. White space between the two is not part of the answer.
        let mut also = Vec::new();
        if !self.started {
            also.extend(channels.markers());
            if channels.fresh && self.blank {
                also.extend_from_slice(self.tokens.blanks());
            }
        }
        let mut token = sampler.sample(logits, history);
        if !self.constraint.allows(token) && !also.contains(&token) {
            self.logits.clear();
            self.logits.extend_from_slice(logits);
            if !self.constraint.apply(&mut self.logits, &also) {
                return None;
            }
            token = sampler.sample(&self.logits, history);
        }
        if self.constraint.allows(token) {
            self.constraint.accept(token);
            self.started = true;
        } else if self.tokens.blanks().contains(&token) {
            self.blank = false;
        }
        Some(token)
    }
}
