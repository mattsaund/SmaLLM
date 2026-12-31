//! Decisions: typed questions about a state, answered without any text.
//!
//! A request has a `state`, which can be any JSON value, and `questions`,
//! each with a `type`, `instructions` and `criteria`. A `noul` is answered
//! with how likely yes is, a `choice` with one of its options, and a `score`
//! with a level. Requests and answers have the form of TypeSafe's System One
//! API, which llama.cpp's server speaks at `/v1/systemone`.
//!
//! The model's own template writes the prompt. Where the scores are read from
//! what the model makes of it depends on its family:
//!
//! - Most answer with a label. A question is a prompt of its own, and its
//!   options are scored by the logits of their labels after it.
//! - Clef and Decision 2 have heads that read the texts of the options and of
//!   the questions. Their templates put marks around those (`spans.rs`).
//!
//! The parts of this module:
//!
//! | File          | What it does                                             |
//! |---------------|----------------------------------------------------------|
//! | `family.rs`   | What sets the families of models apart.                  |
//! | `request.rs`  | Reads the questions and files of a request.              |
//! | `texts.rs`    | Texts as the models were trained to read them.           |
//! | `labels.rs`   | The labels of options, and their tokens.                 |
//! | `spans.rs`    | Prompts with marks around the options and the questions. |
//! | `answer.rs`   | Makes answers of scores.                                 |

mod answer;
mod family;
mod labels;
mod request;
mod spans;
#[cfg(test)]
mod tests;
mod texts;

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::jinja::{Template, Text, Value};
use crate::json::Json;
use crate::media::{self, Attachment, File, Projector};
use crate::model::{
    Asked, DecisionFamily as Family, Labeled, Model, Prompt, QuestionKind, Session, SessionConfig,
};

use answer::Calibration;
use family::{MOST_OPTIONS, RATINGS};
use labels::Label;
use request::Question;
use texts::Spellings;

/// Tokens of a state that H2O Lightning reads. A longer one loses its middle.
const H2O_STATE: usize = 32_000;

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
    family: Family,
    /// How scores become shares.
    calibration: Calibration,
    /// The labels that options have by their place, for families that know
    /// them before the question.
    labels: Vec<Label>,
    /// The names of special tokens that this family reads in another spelling.
    spellings: Option<Spellings>,
    /// What the model sees and hears through, if it does.
    encoders: Option<Arc<Projector>>,
}

impl Decider {
    /// Prepares to run `model`.
    pub fn new(model: Arc<Model>, config: SessionConfig) -> Result<Decider> {
        match model.decides() {
            true => Decider::over(Session::unchecked(model, config)?),
            false => Err(Error::invalid("this is not a decision model")),
        }
    }

    /// Runs the model of `session` in its context. A program that also writes
    /// text with the model gives a [`sibling`](Session::sibling) of its
    /// session, which shares the threads.
    pub fn over(session: Session) -> Result<Decider> {
        let model = Arc::clone(session.model());
        let Some(decision) = model.config().decision else {
            return Err(Error::invalid("this is not a decision model"));
        };
        let family = decision.family;
        let (file, tokenizer) = (model.gguf(), model.tokenizer());
        let template = file
            .get_str("tokenizer.chat_template.systemone")
            .ok_or_else(|| Error::format("a decision model without a \"systemone\" template"))?;
        let template = Template::parse(template)?;
        let arch = &model.config().arch;
        let labels = match family {
            Family::OpenJev => labels::letters(tokenizer)?,
            Family::H2oLightning => {
                let listed = file.get_array(&format!("{arch}.decision.labels"));
                let listed = listed.into_iter().flat_map(|labels| labels.strings());
                let texts = listed.map(|text| String::from_utf8_lossy(text).into_owned());
                labels::listed(tokenizer, texts.collect())?
            }
            _ if family.has_codes() => labels::codes(tokenizer),
            _ => Vec::new(),
        };
        let spellings = match family {
            Family::H2oLightning => Some(Spellings::of(tokenizer, |token, _| {
                tokenizer.is_control(token) || tokenizer.is_user_defined(token)
            })),
            _ if family.is_lfm3() => Some(Spellings::of(tokenizer, |token, text| {
                tokenizer.is_control(token) && text.len() > 1
            })),
            _ => None,
        };
        let known = matches!(
            family,
            Family::Clef
                | Family::Decision2
                | Family::OpenJev
                | Family::H2oLightning
                | Family::Lfm2D1
        );
        if !known && !family.has_codes() || !model.config().causal {
            return Err(Error::unsupported(format!(
                "decision models of the type {}",
                family.name()
            )));
        }
        Ok(Decider {
            calibration: Calibration::of(file, arch)?,
            session,
            template,
            family,
            labels,
            spellings,
            encoders: None,
        })
    }

    /// Whether the model reads images and sounds, given its encoders.
    pub fn takes_media(&self) -> bool {
        self.family.sees() && self.model().takes_embeddings()
    }

    /// Lets requests have images and sounds, which `encoders` read.
    pub fn set_encoders(&mut self, encoders: Arc<Projector>) -> Result<()> {
        if !self.takes_media() {
            return Err(Error::unsupported("images and sounds for this model"));
        }
        self.encoders = Some(encoders);
        Ok(())
    }

    /// The encoders of images and sounds, if it has any.
    pub fn encoders(&self) -> Option<&Arc<Projector>> {
        self.encoders.as_ref()
    }

    /// The model this runs.
    pub fn model(&self) -> &Arc<Model> {
        self.session.model()
    }

    /// The session it runs in, for status lines.
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Options a question may have at most.
    fn most_options(&self) -> usize {
        match self.labels.len() {
            0 => MOST_OPTIONS,
            labels => labels,
        }
    }

    /// Answers the questions of a request.
    pub fn answer(&mut self, request: &Json) -> Result<Decisions> {
        let questions = request::questions(self.family, self.most_options(), request)?;
        let (state, files) = request::without_files(self.family, request)?;
        let attachments = self.attachments(&files)?;
        let (shares, input_tokens) = match self.family {
            Family::Clef | Family::Decision2 => self.by_spans(&state, &questions, &attachments)?,
            _ => self.by_labels(state, &questions, &attachments)?,
        };
        let answers = questions.iter().zip(shares).map(|(question, shares)| {
            let answer = answer::format(self.family, question, &shares)?;
            Ok((question.id.clone(), answer))
        });
        Ok(Decisions {
            answers: Json::Object(answers.collect::<Result<_>>()?),
            input_tokens,
        })
    }

    /// The scores of every option of the questions in a prompt, in order. For
    /// Clef and Decision 2.
    pub fn scores(&mut self, tokens: &[u32], asked: &[Asked]) -> Result<Vec<f32>> {
        let prompt = Prompt::from_tokens(tokens.to_vec());
        self.session.decide(&prompt, asked)
    }

    /// What the encoders make of the images and sounds of a request.
    fn attachments(&self, files: &[File]) -> Result<Vec<Attachment>> {
        if files.is_empty() {
            return Ok(Vec::new());
        }
        let encoders = self.encoders.as_ref().ok_or_else(|| {
            Error::unsupported(
                "images and sounds in decisions without the model's encoders, an mmproj file",
            )
        })?;
        encoders.attach(files, self.model(), self.session.n_ctx())
    }

    /// The shares of the options of every question, from the texts that the
    /// model's head reads, and how many tokens the prompts have.
    fn by_spans(
        &mut self,
        state: &Json,
        questions: &[Question],
        attachments: &[Attachment],
    ) -> Result<(Vec<Vec<f64>>, usize)> {
        let state = spans::prepared(state);
        // One prompt for all questions, or one for each.
        let prompts = match self.family.is_joint() {
            true => questions.chunks(questions.len().max(1)),
            false => questions.chunks(1),
        };
        let (mut all, mut input_tokens) = (Vec::new(), 0);
        for asked in prompts {
            let (prompt, spans) = self.prompt(&state, asked, attachments)?;
            input_tokens += prompt.len();
            let scores = self.session.decide(&prompt, &spans)?;
            let mut scores = &scores[..];
            for question in asked {
                let (own, others) = scores.split_at(question.options.len());
                scores = others;
                all.push(self.shares(question, own, !attachments.is_empty())?);
            }
        }
        Ok((all, input_tokens))
    }

    /// The same from the logits of the labels that a prompt offers.
    fn by_labels(
        &mut self,
        state: Json,
        questions: &[Question],
        attachments: &[Attachment],
    ) -> Result<(Vec<Vec<f64>>, usize)> {
        let state = self.state(state)?;
        let mut prompts = Vec::with_capacity(questions.len());
        for question in questions {
            for turned in self.turns(question) {
                prompts.push(self.labeled(&state, questions, question, *turned, attachments)?);
            }
        }
        let input_tokens = prompts.iter().map(|own| own.prompt.len()).sum();
        let scores = self.session.decide_by_labels(&prompts)?;
        let (mut all, mut scores) = (Vec::with_capacity(questions.len()), scores.into_iter());
        for question in questions {
            let turns = self.turns(question);
            let mut mean = Vec::new();
            for (turned, scores) in turns.iter().zip(&mut scores) {
                let mut shares = self.shares(question, &scores, !attachments.is_empty())?;
                if *turned {
                    shares.reverse();
                }
                mean.resize(shares.len(), 0.0);
                for (sum, share) in mean.iter_mut().zip(shares) {
                    *sum += share / turns.len() as f64;
                }
            }
            all.push(mean);
        }
        Ok((all, input_tokens))
    }

    /// Whether the options of a question are turned around, for each time that
    /// it is asked. Lev is asked twice for a choice, so that the place of an
    /// option does not count.
    fn turns(&self, question: &Question) -> &'static [bool] {
        let twice = question.kind == QuestionKind::Choice && question.options.len() > 1;
        match self.family == Family::Lev && twice {
            true => &[false, true],
            false => &[false],
        }
    }

    /// The state of a request as the template of this family is given it.
    fn state(&self, state: Json) -> Result<Json> {
        if self.family != Family::H2oLightning {
            return Ok(state);
        }
        let mut text = texts::dumped(&state, None, [",", ":"], false)?;
        // No text has more tokens than bytes.
        if text.len() > H2O_STATE {
            let tokenizer = self.model().tokenizer();
            let tokens = tokenizer.encode(&text, false, true);
            if tokens.len() > H2O_STATE {
                let half = H2O_STATE / 2;
                let start = tokenizer.decode(&tokens[..half], true);
                let end = tokenizer.decode(&tokens[tokens.len() - half..], true);
                text = format!("{start}\n...\n{end}");
            }
        }
        Ok(Json::String(self.spelled(text)))
    }

    /// `text` with the names of special tokens in the spelling that H2O
    /// Lightning reads.
    fn spelled(&self, text: String) -> String {
        let spellings = self.spellings.as_ref();
        let other = spellings.and_then(|spellings| spellings.escaped(&text));
        other.unwrap_or(text)
    }

    /// The labels of what a question can be answered with.
    fn labels(&self, question: &Question) -> Result<Vec<Label>> {
        let count = match (self.family, question.kind) {
            // This one rates how likely yes is.
            (Family::Lev, QuestionKind::Noul) => RATINGS,
            _ => question.options.len(),
        };
        if self.labels.is_empty() {
            let wide = self.family.is_lfm3();
            return labels::d1(self.model().tokenizer(), question, wide);
        }
        let own = self.labels.get(..count);
        let own = own.ok_or_else(|| Error::format("the model has too few labels"))?;
        Ok(own.to_vec())
    }

    /// The prompt for a question whose options have labels.
    fn labeled(
        &self,
        state: &Json,
        questions: &[Question],
        question: &Question,
        turned: bool,
        attachments: &[Attachment],
    ) -> Result<Labeled> {
        let labels = self.labels(question)?;
        let mut inputs = match self.family {
            Family::H2oLightning => self.h2o_inputs(state, question, &labels)?,
            _ => {
                let mut members = self.asked(question, &labels, turned);
                members.push(("state".to_string(), state.clone()));
                members
            }
        };
        // Nimble's prompt lists all questions of the request.
        if self.family == Family::Nimble {
            let all = questions.iter().map(|question| {
                let labels = self.labels(question)?;
                Ok(Json::Object(self.asked(question, &labels, false)))
            });
            let all = Json::Array(all.collect::<Result<_>>()?);
            inputs.push(("questions".to_string(), all));
        }
        let mut inputs = Json::Object(inputs);
        if self.family == Family::Lev {
            inputs = texts::sorted(&inputs);
        }
        let prompt = self.written(&inputs, attachments)?;
        let labels = labels.into_iter().map(|label| label.tokens).collect();
        Ok(Labeled { prompt, labels })
    }

    /// What a template is told of a question: its options with their labels,
    /// from the last to the first if they are `turned` around.
    fn asked(&self, question: &Question, labels: &[Label], turned: bool) -> Vec<(String, Json)> {
        let count = question.options.len();
        let options = (0..count).map(|place| {
            let own = if turned { count - 1 - place } else { place };
            let (key, about) = &question.options[own];
            let mut option = vec![
                ("key".to_string(), Json::string(key)),
                ("description".to_string(), about.clone()),
            ];
            // OpenJev's template writes the letters itself.
            let label = labels.get(place).filter(|_| self.family != Family::OpenJev);
            option.extend(label.map(|label| ("label".to_string(), Json::string(&label.text))));
            Json::Object(option)
        });
        let own = [
            ("id", Json::string(&question.id)),
            ("type", Json::string(answer::name(question.kind))),
            ("instructions", question.instructions.clone()),
            ("options", Json::Array(options.collect())),
        ];
        own.map(|(name, value)| (name.to_string(), value)).to_vec()
    }

    /// What H2O Lightning's template is told of a question: texts alone, made
    /// as the program that it was published with makes them.
    fn h2o_inputs(
        &self,
        state: &Json,
        question: &Question,
        labels: &[Label],
    ) -> Result<Vec<(String, Json)>> {
        let instructions = texts::dumped(&question.instructions, Some(1), [",", ": "], true)?;
        let instructions = instructions.trim_start_matches(texts::is_space).to_string();
        let mut options = Vec::with_capacity(labels.len());
        for (place, (key, about)) in question.options.iter().enumerate() {
            let key = self.spelled(key.clone());
            let mut about = match about {
                Json::Null if question.kind == QuestionKind::Score => Some("null".to_string()),
                Json::Null => None,
                about => Some(self.spelled(texts::dumped(about, None, [", ", ": "], false)?)),
            };
            // The text that ends the prompt loses the spaces at its end. A
            // space stays of one that is nothing else.
            if place + 1 == question.options.len() {
                let last = match (&about, question.kind) {
                    (None, QuestionKind::Choice) => Some(&key),
                    (about, _) => about.as_ref(),
                };
                let short = last.map(|text| (text.trim_end_matches(texts::is_space), text));
                about = match short {
                    Some((short, text)) if short.len() < text.len() => Some(match short {
                        "" => " ".to_string(),
                        short => short.to_string(),
                    }),
                    _ => about,
                };
            }
            options.push(Json::object([
                ("label", Json::string(&labels[place].text)),
                ("key", Json::String(key)),
                ("description", about.map_or(Json::Null, Json::String)),
            ]));
        }
        let own = [
            ("type", Json::string(answer::name(question.kind))),
            ("state", state.clone()),
            ("instructions", Json::String(self.spelled(instructions))),
            ("options", Json::Array(options)),
        ];
        Ok(own.map(|(name, value)| (name.to_string(), value)).to_vec())
    }

    /// The prompt that the template makes of `inputs`, with the rows of
    /// `attachments` where it puts their markers.
    fn written(&self, inputs: &Json, attachments: &[Attachment]) -> Result<Prompt> {
        let Json::Object(members) = inputs else {
            return Err(Error::invalid("a template needs an object"));
        };
        let markers = attachments.iter().map(|own| Value::own(own.marker()));
        let images = Value::list(markers.collect());
        let members = members.iter();
        let members = members.map(|(name, value)| (name.as_str(), Value::from_json(value)));
        let text = self
            .template
            .render(members.chain([("images", images)]).collect())?;
        let prompt = self.encode(&text, attachments);
        check_media(&prompt, attachments)?;
        Ok(prompt)
    }

    /// A piece of a prompt, with what the model reads in the place of the
    /// markers of `attachments`. What the request says is text, and never
    /// control tokens.
    fn encode(&self, piece: &Text, attachments: &[Attachment]) -> Prompt {
        let parts: Vec<(&str, bool)> = piece
            .pieces()
            .into_iter()
            .map(|(text, outside)| (text, !outside))
            .collect();
        media::prompt_of(self.model().tokenizer(), &parts, attachments, false)
    }

    /// The shares of what a question can be answered with, whose scores are
    /// `scores`. `media` says whether the request has any.
    fn shares(&self, question: &Question, scores: &[f32], media: bool) -> Result<Vec<f64>> {
        let (kind, count) = (question.kind, question.options.len());
        let own = &self.calibration;
        let temperature = own.temperature(self.family, kind, count, media);
        own.shares(scores, kind, temperature)
    }
}

/// Whether every piece of media is in the prompt.
fn check_media(prompt: &Prompt, attachments: &[Attachment]) -> Result<()> {
    let media: usize = attachments.iter().map(|own| own.media().count()).sum();
    match prompt.media().len() == media {
        true => Ok(()),
        false => Err(Error::format(
            "the decision template does not write every image",
        )),
    }
}
