//! From the scores of options to an answer: their shares, how sure it is, and
//! the form it has in a reply.

use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::json::Json;
use crate::model::{DecisionFamily as Family, QuestionKind};

use super::family::{MOST_OPTIONS, RATINGS};
use super::request::Question;
use super::texts::{dumped, sorted};

/// How a model's scores become shares, which its file says.
#[derive(Default)]
pub struct Calibration {
    /// What scores are divided by, by the kind of question, or the kind and
    /// how many options there are.
    temperatures: Vec<(String, f32)>,
    /// What is added to the scores of the levels, when there are so many.
    score_bias: Vec<(usize, Vec<f32>)>,
}

impl Calibration {
    /// Reads what `file`, a model of the architecture `arch`, says of it.
    pub fn of(file: &Gguf, arch: &str) -> Result<Calibration> {
        let (heat, bias) = (
            format!("{arch}.decision.temperature."),
            format!("{arch}.decision.score_bias."),
        );
        let mut own = Calibration::default();
        for (key, _) in file.entries() {
            let number = || {
                file.get_f32(key)
                    .ok_or_else(|| Error::format(format!("{key} is not a number")))
            };
            if let Some(name) = key.strip_prefix(&heat) {
                let temperature = number()?;
                if temperature.is_nan() || temperature <= 0.0 {
                    return Err(Error::format(format!("{key} is {temperature}")));
                }
                own.temperatures.push((name.to_string(), temperature));
            } else if let Some(level) = key.strip_prefix(&bias) {
                // "<levels>.<level>".
                let (levels, level) = level.split_once('.').unwrap_or_default();
                let (levels, level) = (levels.parse::<usize>(), level.parse::<usize>());
                let (levels, level) = match (levels, level) {
                    (Ok(levels), Ok(level))
                        if level < levels && (2..=MOST_OPTIONS).contains(&levels) =>
                    {
                        (levels, level)
                    }
                    _ => return Err(Error::format(format!("a bias for no level: {key}"))),
                };
                let mut known = own.score_bias.iter();
                let known = known.position(|(known, _)| *known == levels);
                let place = known.unwrap_or_else(|| {
                    own.score_bias.push((levels, vec![0.0; levels]));
                    own.score_bias.len() - 1
                });
                own.score_bias[place].1[level] = number()?;
            }
        }
        Ok(own)
    }

    /// What the scores of a question with `n` options are divided by.
    pub fn temperature(&self, family: Family, kind: QuestionKind, n: usize, media: bool) -> f32 {
        let many = match n {
            0..=8 if family == Family::Lev => "small",
            0..=26 if family == Family::Lev => "mid",
            _ if family == Family::Lev => "large",
            0..=2 => "2",
            3..=5 => "3_5",
            6..=10 => "6_10",
            _ => "11",
        };
        let find = |name: &str| self.temperatures.iter().find(|(known, _)| known == name);
        let kind = name(kind);
        let found = match (find("image"), family) {
            // Some have another one for requests with media, or none.
            (Some(own), _) if media => Some(own),
            (_, Family::Lfm2D1Omni) if media => None,
            _ => find(&format!("{kind}.{many}")).or_else(|| find(kind)),
        };
        found.map_or(1.0, |&(_, temperature)| temperature)
    }

    /// The shares of the outputs of a question, which has these `scores`.
    pub fn shares(&self, scores: &[f32], kind: QuestionKind, temperature: f32) -> Result<Vec<f64>> {
        let bad = |score: &f32| score.is_nan() || *score == f32::INFINITY;
        if scores.iter().any(bad) {
            return Err(Error::format("the model could not evaluate the decision"));
        }
        let mut logits: Vec<f64> = scores.iter().map(|&score| f64::from(score)).collect();
        let mut bias = self.score_bias.iter();
        let bias = bias.find(|(levels, _)| *levels == scores.len());
        if let (QuestionKind::Score, Some((_, bias))) = (kind, bias) {
            for (logit, bias) in logits.iter_mut().zip(bias) {
                *logit += f64::from(*bias);
            }
        }
        let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let shares = logits.iter();
        let shares = shares.map(|logit| ((logit - top) / f64::from(temperature)).exp());
        let mut shares: Vec<f64> = shares.collect();
        let sum: f64 = shares.iter().sum();
        shares.iter_mut().for_each(|share| *share /= sum);
        Ok(shares)
    }
}

/// The answer to a question whose outputs have these shares.
pub fn format(family: Family, question: &Question, shares: &[f64]) -> Result<Json> {
    let kind = ("type", Json::string(name(question.kind)));
    let keys = || question.options.iter().map(|(key, _)| key);
    if question.kind == QuestionKind::Noul {
        let yes = match family {
            // How far up its scale the answer is.
            Family::Lev => mean(shares) / (RATINGS - 1) as f64,
            _ => {
                let yes = keys().zip(shares).find(|(key, _)| *key == "true");
                yes.map_or(0.0, |(_, &share)| share)
            }
        };
        return Ok(Json::object([kind, ("noul", Json::Number(yes))]));
    }
    let each = keys().zip(shares);
    let each = each.map(|(key, &share)| (key.clone(), Json::Number(share)));
    let probabilities = ("probabilities", Json::Object(each.collect()));
    let sure = confidence(family, question.kind, shares);
    let sure = ("confidence", Json::Number(sure));
    if question.kind == QuestionKind::Choice {
        let choice = keys().nth(first_best(shares)).cloned().unwrap_or_default();
        let choice = ("choice", Json::String(choice));
        return Ok(Json::object([kind, choice, probabilities, sure]));
    }
    let score = match family.is_lfm3() {
        true => median(shares) as f64,
        false => mean(shares),
    };
    let mut legend = Vec::with_capacity(shares.len());
    for (key, about) in &question.options {
        let about = match family.has_text_legend() {
            true => Json::String(dumped(&sorted(about), None, [",", ":"], false)?),
            false => about.clone(),
        };
        legend.push((key.clone(), about));
    }
    Ok(Json::object([
        kind,
        ("score", Json::Number(score)),
        ("legend", Json::Object(legend)),
        probabilities,
        sure,
    ]))
}

/// How sure an answer is, from 0 to 1, by the formula that its family was
/// published with.
pub fn confidence(family: Family, kind: QuestionKind, shares: &[f64]) -> f64 {
    let best = shares[first_best(shares)];
    if family.is_lfm3() {
        return best;
    }
    if shares.len() < 2 {
        return 1.0;
    }
    let n = shares.len() as f64;
    if matches!(family, Family::Decision2 | Family::VllmD3) {
        let some = shares.iter().filter(|&&p| p > 0.0);
        let entropy: f64 = some.map(|p| -p * p.ln()).sum();
        return (1.0 - entropy / n.ln()).clamp(0.0, 1.0);
    }
    if kind == QuestionKind::Choice {
        return ((best - 1.0 / n) / (1.0 - 1.0 / n)).max(0.0);
    }
    // The mean distance from the likeliest level, against that of even shares
    // from their middle.
    let mode = first_best(shares) as f64;
    let (mut distance, mut even) = (0.0, 0.0);
    for (at, p) in shares.iter().enumerate() {
        distance += p * (at as f64 - mode).abs();
        even += (at as f64 - (n - 1.0) / 2.0).abs() / n;
    }
    (1.0 - distance / even).max(0.0)
}

/// The mean level.
fn mean(shares: &[f64]) -> f64 {
    shares.iter().enumerate().map(|(at, p)| at as f64 * p).sum()
}

/// The first level at which half of the shares are reached.
fn median(shares: &[f64]) -> usize {
    let mut sum = 0.0;
    let reached = shares.iter().position(|share| {
        sum += share;
        sum >= 0.5
    });
    reached.unwrap_or(shares.len() - 1)
}

/// The name of a kind of question.
pub fn name(kind: QuestionKind) -> &'static str {
    match kind {
        QuestionKind::Noul => "noul",
        QuestionKind::Choice => "choice",
        QuestionKind::Score => "score",
    }
}

/// The first of the largest shares.
fn first_best(shares: &[f64]) -> usize {
    let mut best = 0;
    for (index, share) in shares.iter().enumerate() {
        if *share > shares[best] {
            best = index;
        }
    }
    best
}
