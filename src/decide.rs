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
//! - Kev, Laya and D1 Omni on LFM2 have a token for each option, at which they
//!   score it (`marks.rs`).
//! - MiniCPM-OCR-Jev has one question, and a score for each of its answers.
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
//! | `marks.rs`    | Prompts with a token for each option.                    |
//! | `h2o.rs`      | What H2O Lightning's template is told.                   |
//! | `nemotron.rs` | Nemotron Decision's prompts.                             |
//! | `d1.rs`       | The prompts of D1 on LFM3, each with several questions.  |
//! | `typed.rs`    | Numbers, boxes and more that D1 on LFM3 can be asked.    |
//! | `answer.rs`   | Makes answers of scores.                                 |

mod answer;
mod d1;
mod family;
mod h2o;
mod labels;
mod marks;
mod nemotron;
mod request;
mod spans;
#[cfg(test)]
mod tests;
mod texts;
mod typed;

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::jinja::{Template, Text, Value};
use crate::json::Json;
use crate::media::{self, Attachment, File, Kind, Projector};
use crate::model::{
    Asked, DecisionFamily as Family, Labeled, Marked, Model, Prompt, QuestionKind, Session,
    SessionConfig,
};

use crate::audio::{resample, wav::Sound};
use answer::Calibration;
use d1::Layout;
use family::{MOST_OPTIONS, RATINGS};
use labels::Label;
use marks::Marks;
use nemotron::Ends;
use request::{Question, Reading};
use texts::Spellings;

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
    /// The tokens that the parts of a prompt end with, in Nemotron Decision.
    ends: Option<Ends>,
    /// Those at which options are scored, in families that have such.
    marks: Option<Marks>,
    /// How D1 on LFM3 lays out its prompts.
    layout: Option<Layout>,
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
            Family::H2oLightning | Family::Nemotron => {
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
        let ends = match family {
            Family::Nemotron => Some(Ends::of(file, arch)?),
            _ => None,
        };
        let marks = match family.marks_options() {
            true => Some(Marks::of(family, file, tokenizer, arch)?),
            false => None,
        };
        if model.config().causal == family.reads_both_ways() {
            return Err(Error::unsupported(format!(
                "decision models of the type {} that read a prompt in this way",
                family.name()
            )));
        }
        let mut own = Decider {
            calibration: Calibration::of(file, arch)?,
            session,
            template,
            family,
            labels,
            spellings,
            ends,
            marks,
            layout: None,
            encoders: None,
        };
        if family.is_lfm3() {
            own.layout = Some(Layout::of(&own)?);
        }
        Ok(own)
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
        let reading = request::reading(self.family, request)?;
        let hears = self
            .encoders
            .as_ref()
            .is_some_and(|own| own.reads(Kind::Sound));
        let questions = request::questions(self.family, self.most_options(), hears, request)?;
        let (state, files) = request::without_files(self.family, request)?;
        self.check_files(&questions, &files)?;
        let attachments = self.attachments(&files)?;
        if self.family.is_lfm3() {
            return self.d1_answers(&state, &questions, &attachments, &reading);
        }
        let sound = files.iter().any(|file| file.kind() == Kind::Sound);
        let (shares, input_tokens) = match self.family {
            Family::Clef | Family::Decision2 => self.by_spans(&state, &questions, &attachments)?,
            Family::MiniCpmOcrJev => self.by_class(state, &questions, &attachments)?,
            family if family.marks_options() => {
                self.by_marks(state, &questions, &attachments, sound)?
            }
            _ => self.by_labels(state, &questions, &attachments)?,
        };
        let answers = questions.iter().zip(shares).map(|(question, shares)| {
            let answer = answer::format(self.family, question, &shares, &reading)?;
            Ok((question.id.clone(), answer))
        });
        Ok(Decisions {
            answers: Json::Object(answers.collect::<Result<_>>()?),
            input_tokens,
        })
    }

    /// Checks that a request has the images and sounds that its questions
    /// need, and no others.
    fn check_files(&self, questions: &[Question], files: &[File]) -> Result<()> {
        let images = files.iter().filter(|file| file.kind() == Kind::Image);
        let images = images.count();
        let mut typed = questions.iter().filter_map(|own| own.typed.as_ref());
        if typed.any(|typed| typed.looks()) && images != 1 {
            return Err(Error::invalid(format!(
                "a question about boxes needs exactly one image, this request has {images}"
            )));
        }
        if self.family == Family::MiniCpmOcrJev && (images != 2 || files.len() != 2) {
            return Err(Error::invalid(format!(
                "this model needs exactly 2 images, the original and one that was drawn from \
                 the text, this request has {images}"
            )));
        }
        if matches!(self.family, Family::Kev | Family::Laya) && !files.is_empty() {
            return Err(Error::unsupported("images or sounds for this model"));
        }
        if self.family == Family::Lfm2D1Omni && files.len() > images.max(1) {
            return Err(Error::invalid(
                "this model reads the images of a request or one sound, not both",
            ));
        }
        Ok(())
    }

    /// The answers of D1 on LFM3, which reads several questions at once and
    /// answers some in ways of their own.
    fn d1_answers(
        &mut self,
        state: &Json,
        questions: &[Question],
        attachments: &[Attachment],
        reading: &Reading,
    ) -> Result<Decisions> {
        let size = reading.set_size;
        let (scores, input_tokens) = self.d1_scores(state, questions, attachments, size)?;
        let edges = self.layout.as_ref().and_then(|own| own.edges().ok());
        let edges = edges.map(|edges| edges.grid);
        let answers = questions.iter().zip(scores).map(|(question, scores)| {
            let own = &self.calibration;
            let answer = match &question.typed {
                Some(typed) => typed::format(question, typed, &scores, own, edges)?,
                None => {
                    let shares = self.shares(question, &scores, !attachments.is_empty())?;
                    answer::format(self.family, question, &shares, reading)?
                }
            };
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
        let n_ctx = self.session.n_ctx();
        if !self.family.is_lfm3() {
            return encoders.attach(files, self.model(), n_ctx);
        }
        // D1 on LFM3 was trained on sounds that PyTorch's filter resampled.
        let rate = encoders.sound_rate();
        let files = files.iter().map(|file| match file {
            File::Sound(sound) if sound.rate != rate && sound.rate > 0 => File::Sound(Sound {
                samples: resample::torchaudio(&sound.samples, sound.rate, rate),
                rate,
            }),
            other => other.clone(),
        });
        let files: Vec<File> = files.collect();
        encoders.attach(&files, self.model(), n_ctx)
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

    /// The same from the scores that options have at tokens of their own.
    /// `sound` says whether the attachments are a sound.
    fn by_marks(
        &mut self,
        state: Json,
        questions: &[Question],
        attachments: &[Attachment],
        sound: bool,
    ) -> Result<(Vec<Vec<f64>>, usize)> {
        let marks = self.marks.ok_or_else(|| {
            Error::invalid("this model does not score its options at tokens of their own")
        })?;
        let state = self.marked_state(state);
        let prompts = questions
            .iter()
            .map(|own| self.marked(marks, &state, own, attachments, sound));
        let prompts: Vec<Marked> = prompts.collect::<Result<_>>()?;
        let input_tokens = prompts.iter().map(|own| own.prompt.len()).sum();
        let scores = self.session.decide_marked(&prompts)?;
        let shares = questions.iter().zip(scores);
        let shares = shares
            .map(|(question, scores)| self.shares(question, &scores, !attachments.is_empty()));
        Ok((shares.collect::<Result<_>>()?, input_tokens))
    }

    /// The same from the scores of the two answers of MiniCPM-OCR-Jev, which
    /// are in the order of the options: that the state is not the text of the
    /// first image, and that it is.
    fn by_class(
        &mut self,
        mut state: Json,
        questions: &[Question],
        attachments: &[Attachment],
    ) -> Result<(Vec<Vec<f64>>, usize)> {
        let [question] = questions else {
            return Err(Error::invalid("this model answers exactly one question"));
        };
        texts::change(&mut state, false, &texts::broken_bars);
        let mut inputs = self.asked(question, &[], false);
        inputs.push(("state".to_string(), state));
        let prompt = self.written(&Json::Object(inputs), attachments)?;
        let scores = self.session.decide_class(&prompt)?;
        let shares = self.shares(question, &scores, !attachments.is_empty())?;
        Ok((vec![shares], prompt.len()))
    }

    /// The same from the logits of the labels that a prompt offers.
    fn by_labels(
        &mut self,
        state: Json,
        questions: &[Question],
        attachments: &[Attachment],
    ) -> Result<(Vec<Vec<f64>>, usize)> {
        let state = match self.family {
            Family::H2oLightning => self.h2o_state(&state)?,
            _ => state,
        };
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
        let of = |prompt: Prompt, labels: Vec<Label>| Labeled {
            prompt,
            labels: labels.into_iter().map(|label| label.tokens).collect(),
        };
        if let Some(ends) = self.ends {
            let prompt = self.nemotron_prompt(ends, state, question, &labels)?;
            return Ok(of(prompt, labels));
        }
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
        Ok(of(self.written(&inputs, attachments)?, labels))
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

    /// The prompt that the template makes of `inputs`, with the rows of
    /// `attachments` where it puts their markers.
    fn written(&self, inputs: &Json, attachments: &[Attachment]) -> Result<Prompt> {
        let prompt = self.encode(&self.rendered(inputs, attachments)?, attachments);
        check_media(&prompt, attachments)?;
        Ok(prompt)
    }

    /// What the template makes of `inputs`, with the markers of `attachments`.
    fn rendered(&self, inputs: &Json, attachments: &[Attachment]) -> Result<Text> {
        let Json::Object(members) = inputs else {
            return Err(Error::invalid("a template needs an object"));
        };
        let markers = attachments.iter().map(|own| Value::own(own.marker()));
        let images = Value::list(markers.collect());
        let members = members.iter();
        let members = members.map(|(name, value)| (name.as_str(), Value::from_json(value)));
        let members = members.chain([("images", images)]);
        self.template.render(members.collect())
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
