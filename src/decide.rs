//! Decisions: typed questions about a state, answered without any text.
//!
//! A request has a `state`, which can be any JSON value, and `questions`,
//! each with a `type`, `instructions` and `criteria`. A `noul` is answered
//! with how likely yes is, a `choice` with one of its options, and a `score`
//! with a level. Requests and answers have the form of TypeSafe's System One
//! API, which llama.cpp's server speaks at `/v1/systemone`.
//!
//! The model's own template writes the prompt, in pieces with marks at the
//! spans that its head reads (see `model/decide.rs`).

#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::jinja::{Template, Text, Value};
use crate::json::Json;
use crate::model::{Asked, Model, QuestionKind, Session, SessionConfig};

/// What separates the pieces of a prompt, and what marks one as the text of a
/// question or of an option. The input has none of these.
const MARKER: &str = "<<clef:";
const SEPARATOR: &str = "<<clef:sep>>";
const MARK_QUESTION: &str = "<<clef:question>>";
const MARK_OPTION: &str = "<<clef:option>>";

/// Options a question may have.
const MOST_OPTIONS: usize = 255;

/// A question of a request.
struct Question {
    id: String,
    kind: QuestionKind,
    instructions: Json,
    /// The options and their descriptions, in the order the model sees them.
    options: Vec<(String, Json)>,
}

/// The answers to a request.
#[derive(Clone, Debug)]
pub struct Decisions {
    /// An object with the answer to every question.
    pub answers: Json,
    /// Tokens of the prompts.
    pub input_tokens: usize,
}

/// Runs a decision model.
pub struct Decider {
    session: Session,
    template: Template,
    /// All questions of a request go into one prompt, and are decided
    /// together (Clef). Otherwise each has a prompt of its own (Decision 2).
    joint: bool,
    /// What scores are divided by, by the kind of question, or the kind and
    /// how many options there are.
    temperatures: Vec<(String, f32)>,
    /// What is added to the scores of the levels, when there are so many.
    score_bias: Vec<(usize, Vec<f32>)>,
}

impl Decider {
    /// Prepares to run `model`.
    pub fn new(model: Arc<Model>, config: SessionConfig) -> Result<Decider> {
        let Some(decision) = model.config().decision else {
            return Err(Error::invalid("this is not a decision model"));
        };
        let file = model.gguf();
        let template = file
            .get_str("tokenizer.chat_template.systemone")
            .ok_or_else(|| Error::format("a decision model without a \"systemone\" template"))?;
        let template = Template::parse(template)?;
        let arch = &model.config().arch;
        let (heat, bias) = (
            format!("{arch}.decision.temperature."),
            format!("{arch}.decision.score_bias."),
        );
        let (mut temperatures, mut score_bias) = (Vec::new(), Vec::<(usize, Vec<f32>)>::new());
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
                temperatures.push((name.to_string(), temperature));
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
                let known = score_bias.iter().position(|(known, _)| *known == levels);
                let place = known.unwrap_or_else(|| {
                    score_bias.push((levels, vec![0.0; levels]));
                    score_bias.len() - 1
                });
                score_bias[place].1[level] = number()?;
            }
        }
        Ok(Decider {
            joint: decision.heads > 0,
            session: Session::unchecked(model, config)?,
            template,
            temperatures,
            score_bias,
        })
    }

    /// The model this runs.
    pub fn model(&self) -> &Arc<Model> {
        self.session.model()
    }

    /// The session it runs in, for status lines.
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Answers the questions of a request.
    pub fn answer(&mut self, request: &Json) -> Result<Decisions> {
        let questions = self.questions(request)?;
        no_images(request)?;
        let state = prepared(request.get("state").unwrap_or(&Json::Null));
        // One prompt for all questions, or one for each.
        let prompts = match self.joint {
            true => questions.chunks(questions.len().max(1)),
            false => questions.chunks(1),
        };
        let (mut answers, mut input_tokens) = (Vec::new(), 0);
        for asked in prompts {
            let (tokens, spans) = self.prompt(&state, asked)?;
            input_tokens += tokens.len();
            let scores = self.session.decide(&tokens, &spans)?;
            let mut scores = &scores[..];
            for question in asked {
                let (own, others) = scores.split_at(question.options.len());
                scores = others;
                answers.push((question.id.clone(), self.format(question, own)?));
            }
        }
        Ok(Decisions {
            answers: Json::Object(answers),
            input_tokens,
        })
    }

    /// The scores of every option of the questions in a prompt, in order.
    pub fn scores(&mut self, tokens: &[u32], asked: &[Asked]) -> Result<Vec<f32>> {
        self.session.decide(tokens, asked)
    }

    /// Reads the questions of a request.
    fn questions(&self, request: &Json) -> Result<Vec<Question>> {
        // Decision 2 wants what it was trained on.
        let strict = !self.joint;
        let text =
            |value: &Json| matches!(value, Json::String(_) | Json::Object(_) | Json::Array(_));
        match request.get("state") {
            None | Some(Json::Null) => return Err(Error::invalid("\"state\" must be provided")),
            Some(state) if strict && !text(state) => {
                return Err(Error::invalid(
                    "\"state\" must be text, an object or an array",
                ));
            }
            Some(_) => {}
        }
        let questions = match request.get("questions") {
            Some(Json::Object(questions)) if !questions.is_empty() => questions,
            _ => return Err(Error::invalid("\"questions\" must be a non-empty object")),
        };
        let mut out = Vec::with_capacity(questions.len());
        for (id, question) in questions {
            let error = |message: &str| Error::invalid(format!("questions.{id}: {message}"));
            if !matches!(question, Json::Object(_)) {
                return Err(error("must be an object"));
            }
            let instructions = match question.get("instructions") {
                None | Some(Json::Null) => return Err(error("\"instructions\" must be provided")),
                Some(instructions) => instructions,
            };
            if strict && (!text(instructions) || instructions.as_str() == Some("")) {
                return Err(error(
                    "\"instructions\" must be non-empty text, an object or an array",
                ));
            }
            if instructions.get("type").and_then(Json::as_str) == Some("input_audio") {
                return Err(error("spoken instructions are not supported"));
            }
            let criteria = question.get("criteria").unwrap_or(&Json::Null);
            let (kind, options) = match question.get("type").and_then(Json::as_str) {
                Some("choice") => {
                    let mut options = match criteria {
                        Json::Object(options) if !options.is_empty() => options.clone(),
                        _ => return Err(error("\"criteria\" must be a non-empty object")),
                    };
                    let good = |(key, about): &(String, Json)| {
                        !key.is_empty() && (*about == Json::Null || text(about))
                    };
                    if strict && !options.iter().all(good) {
                        return Err(error(
                            "option keys must be non-empty, descriptions must be null, text, an \
                             object or an array",
                        ));
                    }
                    if strict && options.len() < 2 {
                        return Err(error("\"criteria\" must have at least 2 options"));
                    }
                    if self.joint {
                        options.sort_by(|a, b| a.0.cmp(&b.0));
                    }
                    (QuestionKind::Choice, options)
                }
                Some("score") => {
                    let levels = match criteria.as_array() {
                        Some(levels) if (2..=10).contains(&levels.len()) => levels,
                        _ => return Err(error("\"criteria\" must be an array of 2 to 10 levels")),
                    };
                    if strict && !levels.iter().all(text) {
                        return Err(error(
                            "level descriptions must be text, an object or an array",
                        ));
                    }
                    let levels = levels.iter().enumerate();
                    let options = levels.map(|(level, about)| (level.to_string(), about.clone()));
                    (QuestionKind::Score, options.collect())
                }
                Some("noul") => {
                    let given: &[(String, Json)] = match criteria {
                        Json::Null => &[],
                        Json::Object(given) => given,
                        _ => return Err(error("\"criteria\" must be an object")),
                    };
                    let good = |(key, about): &(String, Json)| {
                        matches!(key.as_str(), "false" | "true") && text(about)
                    };
                    if strict && !given.iter().all(good) {
                        return Err(error(
                            "\"criteria\" may only describe \"false\" and \"true\" with text, an \
                             object or an array",
                        ));
                    }
                    let mut keys = ["false", "true"];
                    if self.joint || given.len() == 2 && given[0].0 == "true" {
                        keys.reverse();
                    }
                    let options = keys.map(|key| {
                        let about = criteria.get(key).unwrap_or(&Json::Null);
                        (key.to_string(), about.clone())
                    });
                    (QuestionKind::Noul, options.to_vec())
                }
                _ => return Err(error("\"type\" must be one of: choice, score, noul")),
            };
            if options.len() > MOST_OPTIONS {
                return Err(error(&format!(
                    "too many options ({}), this model supports at most {MOST_OPTIONS}",
                    options.len()
                )));
            }
            out.push(Question {
                id: id.clone(),
                kind,
                instructions: instructions.clone(),
                options,
            });
        }
        Ok(out)
    }

    /// The tokens of a prompt with these questions, and where they are.
    fn prompt(&self, state: &Json, questions: &[Question]) -> Result<(Vec<u32>, Vec<Asked>)> {
        let list = questions.iter().map(|question| {
            let options = question.options.iter().map(|(key, about)| {
                Json::object([
                    ("description", prepared(about)),
                    ("key", prepared(&Json::string(key))),
                ])
            });
            Value::from_json(&Json::object([
                ("id", prepared(&Json::string(&question.id))),
                ("instructions", prepared(&question.instructions)),
                ("options", Json::Array(options.collect())),
                ("type", Json::string(name(question.kind))),
            ]))
        });
        let written = self.template.render(vec![
            ("state", Value::from_json(state)),
            ("questions", Value::list(list.collect())),
            ("images", Value::list(Vec::new())),
            ("sep", Value::own(SEPARATOR)),
            ("mark_question", Value::own(MARK_QUESTION)),
            ("mark_option", Value::own(MARK_OPTION)),
        ])?;

        // The models were trained on pieces that were tokenized one by one.
        let layout = || Error::format("the decision template does not write every question");
        let mut tokens = Vec::new();
        let ask = |question: &Question, text| Asked {
            kind: question.kind,
            text,
            options: Vec::new(),
        };
        // Options come before their question in Decision 2's prompts, which
        // have one.
        let mut asked: Vec<Asked> = Vec::new();
        if !self.joint {
            asked.extend(questions.first().map(|question| ask(question, 0..0)));
        }
        let mut text = written.as_str();
        let mut start = 0;
        loop {
            let len = text.find(SEPARATOR).unwrap_or(text.len());
            let piece = &text[..len];
            let mark = [MARK_QUESTION, MARK_OPTION]
                .into_iter()
                .find(|mark| piece.starts_with(mark));
            let skipped = mark.map_or(0, str::len);
            let piece = written.slice(start + skipped..start + len);
            let first = tokens.len();
            tokens.extend(self.encode(&piece));
            let span = first..tokens.len();
            match mark {
                Some(MARK_QUESTION) if self.joint => {
                    let question = questions.get(asked.len()).ok_or_else(layout)?;
                    asked.push(ask(question, span));
                }
                Some(MARK_QUESTION) => asked.last_mut().ok_or_else(layout)?.text = span,
                Some(_) => asked.last_mut().ok_or_else(layout)?.options.push(span),
                None => {}
            }
            match text.get(len + SEPARATOR.len()..) {
                Some(rest) if len < text.len() => text = rest,
                _ => break,
            }
            start += len + SEPARATOR.len();
        }
        let counts = asked.iter().map(|asked| asked.options.len());
        if !counts.eq(questions.iter().map(|question| question.options.len())) {
            return Err(layout());
        }
        Ok((tokens, asked))
    }

    /// The tokens of a piece of a prompt. What the request says is text, and
    /// never control tokens.
    fn encode(&self, piece: &Text) -> Vec<u32> {
        let parts: Vec<(&str, bool)> = piece
            .pieces()
            .into_iter()
            .map(|(text, outside)| (text, !outside))
            .collect();
        self.model().tokenizer().encode_parts(&parts, false)
    }

    /// What the scores of a question with `n` options are divided by.
    fn temperature(&self, kind: QuestionKind, n: usize) -> f32 {
        let many = match n {
            0..=2 => "2",
            3..=5 => "3_5",
            6..=10 => "6_10",
            _ => "11",
        };
        let find = |name: &str| self.temperatures.iter().find(|(known, _)| known == name);
        let kind = name(kind);
        let found = find(&format!("{kind}.{many}")).or_else(|| find(kind));
        found.map_or(1.0, |&(_, temperature)| temperature)
    }

    /// The answer to a question whose options have these scores.
    fn format(&self, question: &Question, scores: &[f32]) -> Result<Json> {
        if scores
            .iter()
            .any(|score| score.is_nan() || *score == f32::INFINITY)
        {
            return Err(Error::format("the model could not evaluate the decision"));
        }
        let n = scores.len();
        let mut logits: Vec<f64> = scores.iter().map(|&score| score as f64).collect();
        let bias = self.score_bias.iter().find(|(levels, _)| *levels == n);
        if let (QuestionKind::Score, Some((_, bias))) = (question.kind, bias) {
            for (logit, bias) in logits.iter_mut().zip(bias) {
                *logit += *bias as f64;
            }
        }
        let temperature = self.temperature(question.kind, n) as f64;
        let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let shares = logits
            .iter()
            .map(|logit| ((logit - top) / temperature).exp());
        let mut shares: Vec<f64> = shares.collect();
        let sum: f64 = shares.iter().sum();
        shares.iter_mut().for_each(|share| *share /= sum);

        let kind = ("type", Json::string(name(question.kind)));
        let keys = || question.options.iter().map(|(key, _)| key);
        if question.kind == QuestionKind::Noul {
            let yes = keys().zip(&shares).find(|(key, _)| *key == "true");
            let yes = yes.map_or(0.0, |(_, &share)| share);
            return Ok(Json::object([kind, ("noul", Json::Number(yes))]));
        }
        let each = keys().zip(&shares);
        let each = each.map(|(key, &share)| (key.clone(), Json::Number(share)));
        let probabilities = ("probabilities", Json::Object(each.collect()));
        let sure = (
            "confidence",
            Json::Number(self.confidence(question.kind, &shares)),
        );
        if question.kind == QuestionKind::Choice {
            let best = first_best(&shares);
            let choice = keys().nth(best).cloned().unwrap_or_default();
            let choice = ("choice", Json::String(choice));
            return Ok(Json::object([kind, choice, probabilities, sure]));
        }
        let score: f64 = shares.iter().enumerate().map(|(at, p)| at as f64 * p).sum();
        let legend = question.options.iter().map(|(key, about)| {
            // Decision 2's legend is all text.
            let about = match about {
                Json::String(_) => about.clone(),
                _ if self.joint => about.clone(),
                other => Json::String(sorted(other).to_text()),
            };
            (key.clone(), about)
        });
        Ok(Json::object([
            kind,
            ("score", Json::Number(score)),
            ("legend", Json::Object(legend.collect())),
            probabilities,
            sure,
        ]))
    }

    /// How sure an answer is, from 0 to 1, by the formulas the models were
    /// published with.
    fn confidence(&self, kind: QuestionKind, shares: &[f64]) -> f64 {
        if shares.len() < 2 {
            return 1.0;
        }
        let n = shares.len() as f64;
        if !self.joint {
            let entropy: f64 = shares
                .iter()
                .filter(|&&p| p > 0.0)
                .map(|p| -p * p.ln())
                .sum();
            return (1.0 - entropy / n.ln()).clamp(0.0, 1.0);
        }
        let mode = first_best(shares);
        if kind == QuestionKind::Choice {
            return ((shares[mode] - 1.0 / n) / (1.0 - 1.0 / n)).max(0.0);
        }
        // The mean distance from the likeliest level, against that of even
        // shares from their middle.
        let (mut distance, mut even) = (0.0, 0.0);
        for (at, p) in shares.iter().enumerate() {
            distance += p * (at as f64 - mode as f64).abs();
            even += (at as f64 - (n - 1.0) / 2.0).abs() / n;
        }
        (1.0 - distance / even).max(0.0)
    }
}

/// The name of a kind of question.
fn name(kind: QuestionKind) -> &'static str {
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

/// A value with the members of its objects in order.
fn sorted(value: &Json) -> Json {
    match value {
        Json::Array(items) => Json::Array(items.iter().map(sorted).collect()),
        Json::Object(members) => {
            let mut members: Vec<(String, Json)> = members
                .iter()
                .map(|(key, value)| (key.clone(), sorted(value)))
                .collect();
            members.sort_by(|a, b| a.0.cmp(&b.0));
            Json::Object(members)
        }
        other => other.clone(),
    }
}

/// A value as the template is given it: its members in order, and without
/// anything that looks like a mark.
fn prepared(value: &Json) -> Json {
    fn clean(value: &mut Json) {
        match value {
            Json::String(text) if text.contains(MARKER) => {
                *text = text.replace(MARKER, "<<clef ");
            }
            Json::Array(items) => items.iter_mut().for_each(clean),
            Json::Object(members) => members.iter_mut().for_each(|(_, value)| clean(value)),
            _ => {}
        }
    }
    let mut value = sorted(value);
    clean(&mut value);
    value
}

/// Refuses a request with images or other media, which no model here reads:
/// beside the state, or in the messages it is made of.
fn no_images(request: &Json) -> Result<()> {
    let images = || Err(Error::unsupported("images in decisions"));
    for key in ["files", "images", "videos"] {
        match request.get(key) {
            None | Some(Json::Null) => {}
            Some(Json::Array(items)) if items.is_empty() => {}
            Some(Json::Array(_)) => return images(),
            Some(_) => return Err(Error::invalid(format!("\"{key}\" must be an array"))),
        }
    }
    let state = request.get("state");
    let messages = state.and_then(|state| state.get("messages").or(Some(state)));
    for message in messages.and_then(Json::as_array).unwrap_or(&[]) {
        let content = message.get("content").and_then(Json::as_array);
        for part in content.unwrap_or(&[]) {
            let kind = part.get("type").and_then(Json::as_str);
            let is = |name: &str| kind == Some(name) && part.get(name).is_some();
            if is("image_url") || is("input_audio") {
                return images();
            }
        }
    }
    Ok(())
}
