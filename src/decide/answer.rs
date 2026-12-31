//! From the scores of options to an answer: their shares, how sure it is, and
//! the form it has in a reply.

use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::json::Json;
use crate::model::{DecisionFamily as Family, QuestionKind};

use super::d1::is_something;
use super::family::{MOST_OPTIONS, RATINGS};
use super::request::{Question, Reading, Readout};
use super::texts::{self, dumped, sorted};

/// How a model's scores become shares, which its file says.
#[derive(Default)]
pub struct Calibration {
    /// What scores are divided by, by the kind of question, or the kind and
    /// how many options there are.
    temperatures: Vec<(String, f32)>,
    /// What is added to the scores of the levels, when there are so many.
    score_bias: Vec<(usize, Vec<f32>)>,
    /// How often a model was right that was as sure as this, for each kind of
    /// typed answer: pairs of what it says and of what is so.
    tables: Vec<(String, Vec<(f64, f64)>)>,
}

impl Calibration {
    /// Reads what `file`, a model of the architecture `arch`, says of it.
    pub fn of(file: &Gguf, arch: &str) -> Result<Calibration> {
        let own = |name: &str| format!("{arch}.decision.{name}.");
        let (heat, bias, table) = (own("temperature"), own("score_bias"), own("calibration"));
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
            } else if let Some(name) = key.strip_prefix(&table) {
                let values = file.get_array(key).filter(|values| values.len() % 2 == 0);
                let pairs = values.and_then(|values| {
                    let pair = |at: usize| Some((values.number(at)?, values.number(at + 1)?));
                    (0..values.len()).step_by(2).map(pair).collect()
                });
                let wrong = || Error::format(format!("{key} is no list of pairs of numbers"));
                own.tables
                    .push((name.to_string(), pairs.ok_or_else(wrong)?));
            }
        }
        Ok(own)
    }

    /// What is so where a model says `value`, by the table with this name.
    /// Without one it is what it says.
    pub fn through(&self, name: &str, value: f64) -> f64 {
        between(self.table(name).iter().copied(), value)
    }

    /// What a model says where `value` is so.
    pub fn back(&self, name: &str, value: f64) -> f64 {
        let pairs = self.table(name).iter();
        between(pairs.map(|&(said, so)| (so, said)), value)
    }

    fn table(&self, name: &str) -> &[(f64, f64)] {
        let table = self.tables.iter().find(|(known, _)| known == name);
        table.map_or(&[], |(_, pairs)| pairs)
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
        Ok(shares_of(&logits, temperature))
    }
}

/// The softmax of scores that are divided by `temperature`.
pub fn shares_of(scores: &[f64], temperature: f32) -> Vec<f64> {
    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let shares = scores.iter();
    let shares = shares.map(|score| ((score - top) / f64::from(temperature)).exp());
    let mut shares: Vec<f64> = shares.collect();
    let sum: f64 = shares.iter().sum();
    shares.iter_mut().for_each(|share| *share /= sum);
    shares
}

/// Where `value` falls on the line through these points, which rise. Outside
/// of them the line is flat, and without any it is the value itself.
fn between(points: impl Iterator<Item = (f64, f64)>, value: f64) -> f64 {
    let mut before: Option<(f64, f64)> = None;
    for (x, y) in points {
        if value <= x {
            let on = before.map(|(from, low)| low + (value - from) * (y - low) / (x - from));
            return on.unwrap_or(y);
        }
        before = Some((x, y));
    }
    before.map_or(value, |(_, last)| last)
}

/// The option that says that the answer is not known, if there is one.
fn unknown(question: &Question) -> Option<usize> {
    let says = |(key, about): &(String, Json)| {
        let text = match is_something(about) {
            true => super::d1::python(about),
            false => key.clone(),
        };
        let text = text.trim_matches(texts::is_space).to_ascii_lowercase();
        let text = text.replace('\u{2019}', "'");
        let text = text.trim_end_matches(['.', '!']);
        let text = text.strip_suffix(" the answer").unwrap_or(text);
        matches!(text, "i don't know" | "i do not know")
    };
    question.options.iter().position(says)
}

/// The answer to a question whose outputs have these shares.
pub fn format(
    family: Family,
    question: &Question,
    shares: &[f64],
    reading: &Reading,
) -> Result<Json> {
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
    let mut sure = confidence(family, question.kind, shares);
    if question.kind == QuestionKind::Choice {
        let mut best = first_best(shares);
        let unknown = reading
            .abstain_below
            .and_then(|least| Some((least, unknown(question)?)));
        if let Some((least, unknown)) = unknown {
            // Whether one of the others has enough of what they have together.
            let others = shares.iter().enumerate().filter(|(at, _)| *at != unknown);
            let (mut all, mut most) = (0.0, 0.0f64);
            for (_, &share) in others {
                all += share;
                most = most.max(share);
            }
            if all <= 0.0 || most < least * all {
                best = unknown;
            }
            sure = shares[best];
        }
        let choice = keys().nth(best).cloned().unwrap_or_default();
        let choice = ("choice", Json::String(choice));
        let sure = ("confidence", Json::Number(sure));
        return Ok(Json::object([kind, choice, probabilities, sure]));
    }
    let sure = ("confidence", Json::Number(sure));
    let score = match reading.score {
        Readout::Mean => mean(shares),
        Readout::Median => median(shares) as f64,
        Readout::Likeliest => first_best(shares) as f64,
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
