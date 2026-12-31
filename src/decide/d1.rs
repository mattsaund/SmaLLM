//! The prompts of D1 on LFM3. The questions of a request share one: the state
//! first, then each question with an ending of its own. The model reads the
//! state with all of the questions in view, and a question with the state and
//! itself. So an answer depends a little on what else is asked, as it did in
//! training.
//!
//! The template knows a noul, a choice and a score. What else can be asked
//! (`typed.rs`) is written here, in the place of a noul's ending.

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::jinja::{Text, Value};
use crate::json::Json;
use crate::media::Attachment;
use crate::model::{Packed, Prompt, QuestionKind};
use crate::tokenizer::Tokenizer;

use super::labels::{self, Label};
use super::request::Question;
use super::typed::{Grid, MOST_BOXES, Typed};
use super::{Decider, check_media, texts};

/// Questions that share a prompt, if a request does not say.
const SET: usize = 16;

/// Places that a prompt is read at at most. Questions with many of them go
/// into smaller sets.
const MOST_PLACES: usize = 256;

/// What the template begins with, what it has before the instructions if there
/// is a state, and what it has between them and the answer.
const HEAD: &str = "<|startoftext|><|im_start|>user\n";
const HEADER: &str = "QUESTION:\n";
const ASSISTANT: &str = "<|im_end|>\n<|im_start|>assistant\n";

/// The edges of a box, in the order of its outputs.
const EDGES: [&str; 4] = ["top", "bottom", "left", "right"];

/// The tokens that say each of the answers at a place.
type Labels = Arc<[Vec<u32>]>;

/// What D1 on LFM3 has beside its template.
pub struct Layout {
    /// All that a noul without words has after the head.
    noul: String,
    /// What the model finds at the start of its answer.
    lead: String,
    /// How the edges of a box are read, if the vocabulary has tokens for that.
    edges: Option<Edges>,
}

/// The values that an edge of a box can have, and how they are said.
pub struct Edges {
    pub grid: Grid,
    /// The codes of the first and of the last, if they are not said as numbers.
    codes: Option<(String, String)>,
    labels: Labels,
}

/// A question as a part of a prompt.
pub(super) struct Part {
    text: Text,
    /// What it hears instead of instructions.
    spoken: Vec<Attachment>,
    /// Its tokens where it comes after another question.
    tokens: Prompt,
    /// Where it is answered, counted back from its last token, and with what.
    reads: Vec<(usize, Labels)>,
}

/// The error for a template that is not the one these models came with.
fn unknown_layout() -> Error {
    Error::format("a decision template that is not laid out as D1's is")
}

/// Yes and no, for the places where one of them is the answer.
fn yes_or_no(question: &Question) -> Question {
    Question {
        kind: QuestionKind::Noul,
        options: vec![("true".into(), Json::Null), ("false".into(), Json::Null)],
        typed: None,
        ..question.clone()
    }
}

/// A value as Python's `str` writes it.
pub fn python(value: &Json) -> String {
    match value {
        Json::String(text) => text.clone(),
        other => Value::from_json(other).print().as_str().to_string(),
    }
}

/// Whether Python takes a value for true: anything but nothing.
pub fn is_something(value: &Json) -> bool {
    match value {
        Json::Null => false,
        Json::Bool(value) => *value,
        Json::String(text) => !text.is_empty(),
        Json::Array(items) => !items.is_empty(),
        Json::Object(members) => !members.is_empty(),
        number => number.as_f64() != Some(0.0),
    }
}

/// A number as C's `%g` writes it: with six digits at most, and no zeros
/// after the last one behind the point.
fn general(value: f64) -> String {
    let short = |text: &str| match text.contains('.') {
        true => text.trim_end_matches('0').trim_end_matches('.').to_string(),
        false => text.to_string(),
    };
    // Rounded to six digits, which can add one before the point.
    let rounded = format!("{value:.5e}");
    let (digits, exponent) = rounded.split_once('e').unwrap_or((&rounded, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..6).contains(&exponent) {
        return short(&format!("{value:.*}", (5 - exponent) as usize));
    }
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{}e{sign}{:02}", short(digits), exponent.abs())
}

/// The labels of the values of a grid that are not said as numbers: digits for
/// up to ten of them, and codes for more.
fn codes(tokenizer: &Tokenizer, grid: Grid) -> Result<Vec<Label>> {
    let question = Question {
        kind: match grid.count {
            0..=10 => QuestionKind::Score,
            _ => QuestionKind::Choice,
        },
        options: (0..grid.count)
            .map(|at| (at.to_string(), Json::Null))
            .collect(),
        ..Question::default()
    };
    labels::d1(tokenizer, &question, true)
}

/// The tokens of labels.
fn tokens_of(labels: Vec<Label>) -> Labels {
    labels.into_iter().map(|label| label.tokens).collect()
}

impl Edges {
    /// In thousandths where every number up to 999 is a token, and with 128
    /// codes otherwise. Vocabularies without enough codes have no edges.
    fn of(tokenizer: &Tokenizer) -> Option<Edges> {
        let grid = |high: f64, count: usize| Grid {
            low: 0.0,
            high,
            count,
        };
        let thousandths = grid(0.999, 1000);
        let values = thousandths.values().map(|value| value * 1000.0);
        if let Some(numbers) = labels::numbers(tokenizer, values) {
            return Some(Edges {
                grid: thousandths,
                codes: None,
                labels: numbers.into(),
            });
        }
        let grid = grid(1.0, 128);
        let own = codes(tokenizer, grid).ok()?;
        let ends = (own.first()?.text.clone(), own.last()?.text.clone());
        Some(Edges {
            grid,
            codes: Some(ends),
            labels: tokens_of(own),
        })
    }

    /// What a prompt says of them, and what it calls one.
    fn legend(&self) -> (String, &'static str) {
        match &self.codes {
            None => (
                "Each edge is a number from 0 to 999, in thousandths of the picture: top and \
                 bottom from its top edge, left and right from its left edge."
                    .into(),
                "number",
            ),
            Some((first, last)) => (
                format!(
                    "Each edge is a code on a {}-value scale: {first} is 0 (top or left), {last} \
                     is 1 (bottom or right). Values are equally spaced.",
                    self.grid.count
                ),
                "code",
            ),
        }
    }
}

impl Layout {
    /// How `decider`'s template lays out a prompt.
    pub fn of(decider: &Decider) -> Result<Layout> {
        let question = yes_or_no(&Question {
            instructions: Json::string(""),
            ..Question::default()
        });
        let text = decider.d1_rendered(&Json::Null, &question, &[], &[])?;
        let noul = text.as_str().strip_prefix(HEAD);
        let noul = noul.ok_or_else(unknown_layout)?;
        let (_, lead) = noul.rsplit_once(ASSISTANT).ok_or_else(unknown_layout)?;
        Ok(Layout {
            noul: noul.to_string(),
            lead: lead.to_string(),
            edges: Edges::of(decider.model().tokenizer()),
        })
    }

    /// The values that an edge of a box can have.
    pub fn edges(&self) -> Result<&Edges> {
        let none = || Error::unsupported("questions about boxes for this model");
        self.edges.as_ref().ok_or_else(none)
    }
}

impl Decider {
    /// The scores of every question, from prompts that several of them share,
    /// and how many tokens the prompts have. `size` is how many questions go
    /// into one, if a request says so.
    pub(super) fn d1_scores(
        &mut self,
        state: &Json,
        questions: &[Question],
        attachments: &[Attachment],
        size: Option<usize>,
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        let parts = questions
            .iter()
            .map(|question| self.d1_part(state, question, attachments));
        let parts: Vec<Part> = parts.collect::<Result<_>>()?;
        let shared = self.d1_state(state, &questions[0], &parts[0], attachments)?;
        let size = self.d1_set_size(size, &parts, shared.len())?;
        let (mut all, mut input_tokens) = (Vec::with_capacity(parts.len()), 0);
        for set in parts.chunks(size) {
            let packed = self.d1_packed(&shared, set)?;
            input_tokens += packed.prompt.len();
            let scores = self.session.decide_packed(&packed)?;
            let mut scores = scores.into_iter();
            for part in set {
                let own = scores.by_ref().take(part.reads.len());
                all.push(own.flatten().collect());
            }
        }
        Ok((all, input_tokens))
    }

    /// How many questions share a prompt: as many as `wanted`, or those that
    /// it has room for after the `shared` tokens of the state.
    fn d1_set_size(&self, wanted: Option<usize>, parts: &[Part], shared: usize) -> Result<usize> {
        let largest = |size: usize, of: &dyn Fn(&Part) -> usize| {
            let sets = parts
                .chunks(size)
                .map(|set| set.iter().map(of).sum::<usize>());
            sets.max().unwrap_or(0)
        };
        let mut size = wanted.unwrap_or(SET);
        while size > 1 && largest(size, &|part| part.reads.len()) > MOST_PLACES {
            if wanted.is_some() {
                return Err(Error::invalid(format!(
                    "the questions of a set are read at more than {MOST_PLACES} places, ask for \
                     a smaller \"set_size\""
                )));
            }
            size -= 1;
        }
        let room = self.session.n_ctx().saturating_sub(shared);
        while wanted.is_none() && size > 1 && largest(size, &|part| part.tokens.len()) > room {
            size -= 1;
        }
        Ok(size)
    }

    /// The prompt for the questions of a set.
    pub(super) fn d1_packed(&self, shared: &Prompt, set: &[Part]) -> Result<Packed> {
        let mut packed = Packed {
            prompt: shared.clone(),
            shared: shared.len(),
            ends: Vec::with_capacity(set.len()),
            places: Vec::new(),
        };
        for (index, part) in set.iter().enumerate() {
            // The header of the first one stands at the end of the state.
            match index {
                0 => packed.prompt.append(&self.encode(&part.text, &part.spoken)),
                _ => packed.prompt.append(&part.tokens),
            }
            let end = packed.prompt.len();
            packed.ends.push(end);
            for (back, labels) in &part.reads {
                packed.places.push((end - 1 - back, Arc::clone(labels)));
            }
        }
        Ok(packed)
    }

    /// The part of a prompt that all questions read: everything before the
    /// instructions of the first one.
    pub(super) fn d1_state(
        &self,
        state: &Json,
        question: &Question,
        part: &Part,
        attachments: &[Attachment],
    ) -> Result<Prompt> {
        let whole = self.d1_text(state, question, attachments, &part.spoken)?;
        let before = whole.as_str().strip_suffix(part.text.as_str());
        let before = before.ok_or_else(unknown_layout)?.len();
        let shared = self.encode(&whole.slice(0..before), attachments);
        check_media(&shared, attachments)?;
        Ok(shared)
    }

    /// A question as a part of a prompt about `state`.
    pub(super) fn d1_part(
        &self,
        state: &Json,
        question: &Question,
        attachments: &[Attachment],
    ) -> Result<Part> {
        let spoken = match &question.spoken {
            Some(sound) => self.attachments(&[crate::media::File::Sound(sound.clone())])?,
            None => Vec::new(),
        };
        let whole = self.d1_text(&Json::Null, question, attachments, &spoken)?;
        let head = attachments.iter().map(|own| own.marker());
        let head = HEAD.to_string() + &head.collect::<String>();
        if !whole.as_str().starts_with(&head) {
            return Err(unknown_layout());
        }
        let text = whole.slice(head.len()..whole.as_str().len());
        let tokens = match state {
            Json::Null => self.encode(&text, &spoken),
            _ => self.encode(&Text::own(HEADER).and(&text), &spoken),
        };
        check_media(&tokens, &spoken)?;
        Ok(Part {
            text,
            spoken,
            tokens,
            reads: self.d1_reads(question)?,
        })
    }

    /// The text of a prompt with one question.
    fn d1_text(
        &self,
        state: &Json,
        question: &Question,
        attachments: &[Attachment],
        spoken: &[Attachment],
    ) -> Result<Text> {
        let Some(typed) = &question.typed else {
            return self.d1_rendered(state, question, attachments, spoken);
        };
        let text = self.d1_rendered(state, &yes_or_no(question), attachments, spoken)?;
        let layout = self.layout.as_ref().ok_or_else(unknown_layout)?;
        let before = text.as_str().strip_suffix(&layout.noul);
        let before = before.ok_or_else(unknown_layout)?.len();
        let (question, answer, _) = self.d1_typed(layout, question, typed)?;
        Ok(text.slice(0..before).and(&question).and(&answer))
    }

    /// What the template makes of a question that it knows. It was trained on
    /// values that Python wrote, with the names of control tokens broken in
    /// two.
    fn d1_rendered(
        &self,
        state: &Json,
        question: &Question,
        attachments: &[Attachment],
        spoken: &[Attachment],
    ) -> Result<Text> {
        let mut own = question.clone();
        if !spoken.is_empty() {
            own.instructions = Json::string("");
        }
        own.instructions = Json::String(python(&own.instructions));
        for (_, about) in &mut own.options {
            // An option without a description is written as its key.
            let empty = question.kind == QuestionKind::Choice && !is_something(about);
            if !empty && *about != Json::Null {
                *about = Json::String(python(about));
            }
        }
        let labels = labels::d1(self.model().tokenizer(), &own, true)?;
        let mut inputs = self.asked(&own, &labels, false);
        inputs.push(("state".to_string(), state.clone()));
        let mut inputs = Json::Object(inputs);
        texts::change(&mut inputs, true, &|text| self.d1_broken(text));
        if let (Json::Object(members), [clip]) = (&mut inputs, spoken) {
            // The clip is heard where its words would be.
            let mut members = members.iter_mut();
            if let Some((_, heard)) = members.find(|(name, _)| name == "instructions") {
                *heard = Json::string(clip.marker());
            }
        }
        self.rendered(&inputs, attachments)
    }

    /// `text` with the names of control tokens in it broken in two.
    fn d1_broken(&self, text: &str) -> Option<String> {
        self.spellings.as_ref()?.broken(text)
    }

    /// What follows the instructions of a typed question: what is asked, the
    /// answer as far as it is given, and where in the bytes of the answer the
    /// outputs end that are read before its last token.
    fn d1_typed(
        &self,
        layout: &Layout,
        question: &Question,
        typed: &Typed,
    ) -> Result<(Text, Text, Vec<usize>)> {
        let given = |value: &str| {
            let broken = self.d1_broken(value);
            Text::outside(broken.unwrap_or_else(|| value.to_string()))
        };
        let answer = Text::own(ASSISTANT.to_string() + &layout.lead);
        // A line for each output, with its name.
        let slots = |names: &[Text]| {
            let (mut text, mut ends) = (answer.clone(), Vec::with_capacity(names.len()));
            for (index, name) in names.iter().enumerate() {
                let line = Text::own(if index > 0 { "\n" } else { "" });
                text = text.and(&line).and(name).and(&Text::own(":"));
                ends.push(text.as_str().len());
            }
            (text, ends)
        };
        let tokenizer = self.model().tokenizer();
        Ok(match typed {
            Typed::Number(grid, unit) => {
                let [low, high, step] = [grid.low, grid.high, grid.step()].map(general);
                let mut text = Text::own(format!("\n\nEstimate from {low} to {high}"));
                if let Some(unit) = unit {
                    text = text.and(&Text::own(" ")).and(&given(unit));
                }
                let rest = match labels::numbers(tokenizer, grid.values()) {
                    Some(_) => format!(", in steps of {step}. Reply with the number only."),
                    None => {
                        let codes = codes(tokenizer, *grid)?;
                        let [first, last] = [&codes[0], &codes[codes.len() - 1]];
                        format!(
                            " on {} equally spaced values, step {step}: {} is {low}, {} is \
                             {high}. Reply with the code only.",
                            grid.count, first.text, last.text
                        )
                    }
                };
                (text.and(&Text::own(rest)), answer, Vec::new())
            }
            Typed::Several => {
                let mut text = Text::own("\n\nOptions:");
                let mut names = Vec::with_capacity(question.options.len());
                for (key, about) in &question.options {
                    let name = given(&Json::string(key).to_text());
                    let about = match is_something(about) {
                        true => given(&python(about)),
                        false => given(key),
                    };
                    let line = Text::own("\n").and(&name).and(&Text::own(": ")).and(&about);
                    text = text.and(&line);
                    names.push(name);
                }
                let rest = Text::own("\n\nReply with yes or no for each option.");
                let (answer, ends) = slots(&names);
                (text.and(&rest), answer, ends)
            }
            Typed::Box => {
                let (legend, what) = layout.edges()?.legend();
                let names = ["present"].into_iter().chain(EDGES);
                let names: Vec<Text> = names.map(Text::own).collect();
                let (answer, ends) = slots(&names);
                let text = format!(
                    "\n\nPresence is yes or no. {legend} Reply with yes or no at present, then \
                     one {what} at top, bottom, left and right."
                );
                (Text::own(text), answer, ends)
            }
            Typed::Boxes(most) => {
                let (legend, _) = layout.edges()?.legend();
                let names = (1..=*most).flat_map(|number| {
                    let names = ["present"].into_iter().chain(EDGES);
                    names.map(move |name| Text::own(format!("{name} {number}")))
                });
                let names: Vec<Text> = names.collect();
                let (mut answer, ends) = slots(&names);
                let text = format!(
                    "\n\nEvery one of them, {MOST_BOXES} at most, in reading order (left edge, \
                     then top). Present k is yes when there are at least k. {legend} Reply with \
                     yes or no at each present, then its top, bottom, left and right."
                );
                // In training another box came after all but the last one. If
                // the line break before it is part of the colon's token, it
                // has to be there.
                let more = answer.and(&Text::own("\n"));
                if *most < MOST_BOXES && self.ends_in_colon(&more) {
                    answer = more;
                }
                (Text::own(text), answer, ends)
            }
        })
    }

    /// Whether the last token of `text` is a colon with nothing but spaces
    /// after it.
    fn ends_in_colon(&self, text: &Text) -> bool {
        let tokens = self.encode(text, &[]);
        let last = tokens.tokens().last().map(|&token| {
            let tokenizer = self.model().tokenizer();
            tokenizer.decode(&[token], true)
        });
        let after = last.as_deref().and_then(|last| last.rsplit_once(':'));
        after.is_some_and(|(_, after)| after.trim_matches([' ', '\t', '\n']).is_empty())
    }

    /// Where a question is answered, counted back from its last token, and the
    /// labels there.
    fn d1_reads(&self, question: &Question) -> Result<Vec<(usize, Labels)>> {
        let tokenizer = self.model().tokenizer();
        let typed = match &question.typed {
            None => {
                let labels = labels::d1(tokenizer, question, true)?;
                return Ok(vec![(0, tokens_of(labels))]);
            }
            Some(Typed::Number(grid, _)) => {
                let numbers = labels::numbers(tokenizer, grid.values());
                let labels = match numbers {
                    Some(numbers) => numbers.into(),
                    None => tokens_of(codes(tokenizer, *grid)?),
                };
                return Ok(vec![(0, labels)]);
            }
            Some(typed) => typed,
        };
        let layout = self.layout.as_ref().ok_or_else(unknown_layout)?;
        let (_, answer, ends) = self.d1_typed(layout, question, typed)?;
        let answers: Labels = tokens_of(labels::d1(tokenizer, &yes_or_no(question), true)?);
        let prompt = self.encode(&answer, &[]);
        let tokens = prompt.tokens();
        // Where each token ends in the bytes of the answer.
        let mut bytes = Vec::with_capacity(answer.as_str().len());
        let until = tokens.iter().map(|&token| {
            tokenizer.append_piece(token, true, &mut bytes);
            bytes.len()
        });
        let until: Vec<usize> = until.collect();
        if bytes != answer.as_str().as_bytes() {
            return Err(unknown_layout());
        }
        let reads = ends.iter().enumerate().map(|(index, &end)| {
            // The token that has the colon, which may have a line break too.
            let at = until.partition_point(|&until| until < end);
            let after = until.get(at).and_then(|&until| bytes.get(end..until));
            let blank = |after: &[u8]| after.iter().all(|byte| b" \t\n".contains(byte));
            if !after.is_some_and(blank) {
                return Err(unknown_layout());
            }
            // A box has its presence, and then its edges.
            let labels = match typed.looks() && index % (1 + EDGES.len()) != 0 {
                true => &layout.edges()?.labels,
                false => &answers,
            };
            Ok((tokens.len() - 1 - at, Arc::clone(labels)))
        });
        reads.collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_written_as_c_writes_them() {
        let same = [
            (0.0, "0"),
            (1.0, "1"),
            (0.5, "0.5"),
            (100.0, "100"),
            (-3.25, "-3.25"),
            (0.1 + 0.2, "0.3"),
            (1.0 / 3.0, "0.333333"),
            (99999.94, "99999.9"),
            (99999.96, "100000"),
            (999999.5, "1e+06"),
            (123456.0, "123456"),
            (1234567.0, "1.23457e+06"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e300, "1.5e+300"),
        ];
        for (value, text) in same {
            assert_eq!(general(value), text);
        }
    }
}
