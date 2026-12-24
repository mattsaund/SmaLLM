//! The step for gaps in code, which ends an answer in time.
//!
//! What fills a gap is short, and a model that is not sure of more had better
//! stop. So an end wins as soon as it has a fair share of the probability.
//! Tokens that begin alike, such as `re`, `ret` and `return`, stand for one
//! way to go on, and count together. When no way is likely enough after that,
//! the answer ends too. The rules and the numbers follow llama.cpp's sampler,
//! which editors ask for by the name `infill`.

use super::Candidate;
use crate::grammar::TokenBytes;

/// The probability that a way to go on needs. After the others are gone it
/// also needs more than an even share among those that are left and an end.
const LEAST: f32 = 0.2;

/// The most candidates whose beginnings are compared, each with every other.
/// Clients keep the best 40 before this step. The whole vocabulary would take
/// a minute for every token.
const COMPARED: usize = 512;

/// Leaves the ends, or the few likely ways to go on. The candidates are in
/// order, with these probabilities.
pub(super) fn apply(tokens: &TokenBytes, candidates: &mut Vec<Candidate>, probabilities: &[f32]) {
    let is_end = |candidate: &Candidate| tokens.ends().contains(&candidate.token);
    let (mut text, mut end) = (0.0, 0.0);
    for (candidate, probability) in candidates.iter().zip(probabilities) {
        match is_end(candidate) {
            true => end += probability,
            false => text += probability,
        }
    }
    if 3.0 * end * candidates.len() as f32 > text {
        candidates.retain(is_end);
        return;
    }

    let ways = candidates
        .iter()
        .copied()
        .zip(probabilities.iter().copied());
    let mut ways: Vec<(Candidate, f32)> = ways.take(COMPARED).collect();
    join_beginnings(tokens, &mut ways);
    // Drops the ways less likely than `least`, but no ends, and has the rest
    // add up to one again. Says how many are left.
    let mut keep = |least: f32| {
        ways.retain(|(candidate, probability)| *probability >= least || is_end(candidate));
        let sum: f32 = ways.iter().map(|(_, probability)| probability).sum();
        ways.iter_mut()
            .for_each(|(_, probability)| *probability /= sum);
        ways.iter()
            .filter(|(candidate, _)| !is_end(candidate))
            .count()
    };
    let left = keep(LEAST);
    if left > 0 {
        keep(1.0 / (left + 1) as f32);
        candidates.clear();
        candidates.extend(ways.iter().map(|(candidate, _)| candidate));
    } else if let Some(&token) = tokens.ends().first() {
        candidates.clear();
        candidates.push(Candidate { token, logit: 0.0 });
    }
}

/// Adds the probability of a token to that of another that begins with it, or
/// the other way around: the more likely of the two gets both.
fn join_beginnings(tokens: &TokenBytes, ways: &mut [(Candidate, f32)]) {
    let gone = |way: &(Candidate, f32)| way.0.logit == f32::NEG_INFINITY;
    for a in 0..ways.len() {
        let start = tokens.token(ways[a].0.token);
        for b in 0..ways.len() {
            if gone(&ways[a]) || start.is_empty() {
                break;
            }
            let other = tokens.token(ways[b].0.token);
            if a == b || gone(&ways[b]) || !other.starts_with(start) {
                continue;
            }
            let (to, from) = match ways[b].1 > ways[a].1 {
                true => (b, a),
                false => (a, b),
            };
            ways[to].1 += ways[from].1;
            ways[from] = (
                Candidate {
                    logit: f32::NEG_INFINITY,
                    ..ways[from].0
                },
                0.0,
            );
        }
    }
}
