//! What a request holds: its questions, its state, and the images and sounds
//! that belong to the state.

use crate::audio::wav::{self, Sound};
use crate::error::{Error, Result};
use crate::json::Json;
use crate::media::File;
use crate::model::{DecisionFamily as Family, QuestionKind};
use crate::request;

use super::typed::Typed;

/// Images and sounds a request may have, as many as in llama.cpp, and those of
/// a request to D1 on LFM3.
const MOST_FILES: usize = 8;
const MOST_FILES_D1: usize = 16;

/// Questions that a request to Nemotron Decision may have.
const MOST_QUESTIONS: usize = 512;

/// A question of a request.
#[derive(Clone)]
pub struct Question {
    pub id: String,
    pub kind: QuestionKind,
    pub instructions: Json,
    /// What the model hears instead of instructions.
    pub spoken: Option<Sound>,
    /// The options and their descriptions, in the order the model sees them.
    pub options: Vec<(String, Json)>,
    /// What only D1 on LFM3 can be asked. The kind says nothing then.
    pub typed: Option<Typed>,
}

impl Default for Question {
    fn default() -> Question {
        Question {
            id: String::new(),
            kind: QuestionKind::default(),
            instructions: Json::Null,
            spoken: None,
            options: Vec::new(),
            typed: None,
        }
    }
}

/// How a score is read from the shares of its levels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Readout {
    Mean,
    /// The first level at which half of the shares are reached.
    Median,
    Likeliest,
}

/// How a request wants its answers. Only D1 on LFM3 gives it a choice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    pub score: Readout,
    /// The share of what the other options have together that one of them
    /// needs, or the answer is the option that says it is not known.
    pub abstain_below: Option<f64>,
    /// Questions that share a prompt.
    pub set_size: Option<usize>,
}

/// Reads how a request to a model of this family wants its answers.
pub fn reading(family: Family, request: &Json) -> Result<Reading> {
    let given = |name: &str| match request.get(name) {
        None | Some(Json::Null) => Ok(None),
        Some(_) if !family.is_lfm3() => Err(Error::unsupported(format!(
            "\"{name}\" for this decision model"
        ))),
        Some(value) => Ok(Some(value)),
    };
    let score = match given("score_readout")? {
        None if family.is_lfm3() => Readout::Median,
        None => Readout::Mean,
        Some(readout) => match readout.as_str() {
            Some("mean") => Readout::Mean,
            Some("median") => Readout::Median,
            Some("argmax") => Readout::Likeliest,
            _ => {
                return Err(Error::invalid(
                    "\"score_readout\" must be one of: mean, median, argmax",
                ));
            }
        },
    };
    let least = given("abstain_below")?.map(|least| {
        let least = least.as_f64().filter(|&least| least > 0.0 && least <= 1.0);
        least.ok_or_else(|| Error::invalid("\"abstain_below\" must be above 0 and at most 1"))
    });
    let size = given("set_size")?.map(|size| {
        let size = size.as_usize().filter(|&size| size > 0);
        size.ok_or_else(|| Error::invalid("\"set_size\" must be a whole number from 1"))
    });
    Ok(Reading {
        score,
        abstain_below: least.transpose()?,
        set_size: size.transpose()?,
    })
}

/// Text, or a value that a template can write as JSON.
fn is_payload(value: &Json) -> bool {
    matches!(value, Json::String(_) | Json::Object(_) | Json::Array(_))
}

/// Reads the questions of a request to a model of this family, whose
/// questions may have as many as `most` options. `hears` says whether the model
/// has an encoder of sounds.
pub fn questions(
    family: Family,
    most: usize,
    hears: bool,
    request: &Json,
) -> Result<Vec<Question>> {
    match request.get("state") {
        Some(Json::Null) if family.takes_no_state() => {}
        None | Some(Json::Null) => return Err(Error::invalid("\"state\" must be provided")),
        Some(state) if family.is_strict() && !is_payload(state) => {
            return Err(Error::invalid(
                "\"state\" must be text, an object or an array",
            ));
        }
        Some(state) if family == Family::MiniCpmOcrJev && state.as_str().is_none() => {
            return Err(Error::invalid("\"state\" must be the text of an image"));
        }
        Some(_) => {}
    }
    let questions = match request.get("questions") {
        Some(Json::Object(questions)) if !questions.is_empty() => questions,
        _ => return Err(Error::invalid("\"questions\" must be a non-empty object")),
    };
    if family == Family::MiniCpmOcrJev && questions.len() != 1 {
        return Err(Error::invalid("this model answers exactly one question"));
    }
    if family == Family::Nemotron {
        only_text(request)?;
        if questions.len() > MOST_QUESTIONS {
            return Err(Error::invalid(format!(
                "this model answers at most {MOST_QUESTIONS} questions"
            )));
        }
    }
    let read = |(id, asked): &(String, Json)| {
        let wrong = |message: String| Error::invalid(format!("questions.{id}: {message}"));
        let question = question(family, most, hears, id, asked).map_err(wrong)?;
        match question.options.len() {
            count if count > most => Err(wrong(format!(
                "too many options ({count}), this model supports at most {most}"
            ))),
            _ => Ok(question),
        }
    };
    questions.iter().map(read).collect()
}

/// Checks that a request to Nemotron Decision has nothing beside its state and
/// its questions. The model was made for text, and says so.
fn only_text(request: &Json) -> Result<()> {
    let Json::Object(members) = request else {
        return Ok(());
    };
    for (key, value) in members {
        match key.as_str() {
            "state" | "questions" | "model" => {}
            "assets" if matches!(value, Json::Object(assets) if assets.is_empty()) => {}
            "assets" => {
                return Err(Error::invalid(
                    "\"assets\" must be an empty object for decisions about text",
                ));
            }
            _ => {
                return Err(Error::invalid(format!(
                    "unsupported field for decisions about text: {key}"
                )));
            }
        }
    }
    Ok(())
}

/// The same for one of its questions, which needs a name and instructions,
/// though they may be null.
fn only_known(id: &str, asked: &Json) -> std::result::Result<(), String> {
    if id.is_empty() || asked.get("instructions").is_none() {
        return Err("a question needs a name and \"instructions\"".into());
    }
    let Json::Object(members) = asked else {
        return Ok(());
    };
    let known = ["type", "instructions", "criteria"];
    match members
        .iter()
        .find(|(key, _)| !known.contains(&key.as_str()))
    {
        Some((key, _)) => Err(format!("unsupported field: {key}")),
        None => Ok(()),
    }
}

/// Reads one question, which may have `most` options. An error says what is
/// wrong with it.
fn question(
    family: Family,
    most: usize,
    hears: bool,
    id: &str,
    asked: &Json,
) -> std::result::Result<Question, String> {
    let strict = family.is_strict();
    if !matches!(asked, Json::Object(_)) {
        return Err("must be an object".into());
    }
    if family == Family::Nemotron {
        only_known(id, asked)?;
    }
    // H2O Lightning takes missing instructions for empty ones, and a missing
    // type for a choice.
    let lenient = family == Family::H2oLightning;
    let instructions = match asked.get("instructions") {
        Some(instructions) => instructions.clone(),
        None if lenient => Json::string(""),
        None => Json::Null,
    };
    if instructions == Json::Null && !family.takes_no_instructions() {
        return Err("\"instructions\" must be provided".into());
    }
    if strict && (!is_payload(&instructions) || instructions.as_str() == Some("")) {
        return Err("\"instructions\" must be non-empty text, an object or an array".into());
    }
    let spoken = instructions.get("type").and_then(Json::as_str) == Some("input_audio");
    // Nemotron Decision takes any value for text.
    let spoken = match spoken && family != Family::Nemotron {
        false => None,
        true if hears && family == Family::Lfm3D1Omni => Some(request::sound(&instructions)?),
        true => {
            return Err(
                "only D1 Omni on LFM3 hears instructions, with its encoder of sounds".into(),
            );
        }
    };
    let criteria = asked.get("criteria").unwrap_or(&Json::Null);
    let kind = asked.get("type").and_then(Json::as_str);
    let typed = Typed::read(family.is_lfm3(), kind, asked)?;
    let (kind, options) = match kind.or(lenient.then_some("choice")) {
        _ if matches!(&typed, Some(typed) if *typed != Typed::Several) => Default::default(),
        Some("choice") => (QuestionKind::Choice, choice(family, criteria)?),
        Some("score") => {
            // H2O Lightning and Nemotron Decision have a label for each level
            // that there can be.
            let count = match family {
                Family::H2oLightning => 1..=usize::MAX,
                Family::Nemotron => 2..=most,
                _ => 2..=10,
            };
            let levels = match criteria.as_array() {
                Some(levels) if count.contains(&levels.len()) => levels,
                _ if lenient => return Err("\"criteria\" must be a non-empty array".into()),
                _ => {
                    let most = count.end();
                    return Err(format!(
                        "\"criteria\" must be an array of 2 to {most} levels"
                    ));
                }
            };
            if strict && !levels.iter().all(is_payload) {
                return Err("level descriptions must be text, an object or an array".into());
            }
            let levels = levels.iter().enumerate();
            let options = levels.map(|(level, about)| (level.to_string(), about.clone()));
            (QuestionKind::Score, options.collect())
        }
        Some("noul") => (QuestionKind::Noul, noul(family, criteria)?),
        _ if family.is_lfm3() => {
            return Err("\"type\" must be one of: choice, score, noul, number, box, boxes".into());
        }
        _ => return Err("\"type\" must be one of: choice, score, noul".into()),
    };
    if family == Family::MiniCpmOcrJev {
        only_consistent(&instructions, kind, criteria, &options)?;
    }
    Ok(Question {
        id: id.to_string(),
        kind,
        instructions,
        spoken,
        options,
        typed,
    })
}

/// The options of a choice.
fn choice(family: Family, criteria: &Json) -> std::result::Result<Vec<(String, Json)>, String> {
    let mut options = match criteria {
        Json::Object(options) if !options.is_empty() => options.clone(),
        _ => return Err("\"criteria\" must be a non-empty object".into()),
    };
    if family.is_strict() {
        let good = |(key, about): &(String, Json)| {
            !key.is_empty() && (*about == Json::Null || is_payload(about))
        };
        if !options.iter().all(good) {
            return Err(
                "option keys must be non-empty, descriptions must be null, text, an \
                        object or an array"
                    .into(),
            );
        }
    }
    if family == Family::Nemotron && options.iter().any(|(key, _)| key.is_empty()) {
        return Err("option keys must be non-empty".into());
    }
    if options.len() < 2 && matches!(family, Family::Decision2 | Family::Nemotron) {
        return Err("\"criteria\" must have at least 2 options".into());
    }
    if family.sorts_choices() {
        options.sort_by(|a, b| a.0.cmp(&b.0));
    }
    Ok(options)
}

/// Yes and no, with what a request says of them.
fn noul(family: Family, criteria: &Json) -> std::result::Result<Vec<(String, Json)>, String> {
    let given: &[(String, Json)] = match criteria {
        Json::Null => &[],
        Json::Object(given) => given,
        _ => return Err("\"criteria\" must be an object".into()),
    };
    let good = |(key, about): &(String, Json)| {
        matches!(key.as_str(), "false" | "true") && is_payload(about)
    };
    if family.is_strict() && !given.iter().all(good) {
        return Err(
            "\"criteria\" may only describe \"false\" and \"true\" with text, an object \
                    or an array"
                .into(),
        );
    }
    let named = |(key, _): &(String, Json)| matches!(key.as_str(), "false" | "true");
    if family == Family::Nemotron && !given.iter().all(named) {
        return Err("\"criteria\" may only describe \"false\" and \"true\"".into());
    }
    let mut keys = [("false", "no"), ("true", "yes")];
    // Decision 2 keeps the order of a request that describes both.
    let given_first = family == Family::Decision2 && given.len() == 2 && given[0].0 == "true";
    if family.yes_first() || given_first {
        keys.reverse();
    }
    let other = matches!(family, Family::H2oLightning | Family::Lfm2D1Omni);
    let options = keys.map(|(key, name)| {
        let about = criteria.get(key);
        let about = about.or_else(|| criteria.get(name).filter(|_| other));
        let about = about.cloned().unwrap_or(match (family, key) {
            (Family::Nemotron, "true") => Json::string("Yes, the condition holds."),
            (Family::Nemotron, _) => Json::string("No, the condition does not hold."),
            _ => Json::Null,
        });
        (key.to_string(), about)
    });
    Ok(options.to_vec())
}

/// MiniCPM-OCR-Jev's question is part of its prompt. A request can only choose
/// the form of the answer.
fn only_consistent(
    instructions: &Json,
    kind: QuestionKind,
    criteria: &Json,
    options: &[(String, Json)],
) -> std::result::Result<(), String> {
    if *instructions != Json::Null {
        return Err("this model takes no \"instructions\", what it does is in its prompt".into());
    }
    let classes = [("0", Json::Null), ("1", Json::Null)];
    let plain = options.iter().map(|(key, about)| (key.as_str(), about));
    match kind {
        QuestionKind::Choice if plain.eq(classes.iter().map(|(key, about)| (*key, about))) => {
            Ok(())
        }
        QuestionKind::Choice => Err("\"criteria\" must be {\"0\": null, \"1\": null}".into()),
        QuestionKind::Noul if *criteria == Json::Null => Ok(()),
        QuestionKind::Noul => Err("a noul has no \"criteria\" with this model".into()),
        QuestionKind::Score => Err("this model answers a choice or a noul".into()),
    }
}

/// The state of a request without its images and sounds, and those, in the
/// order that this family reads them in. They are data URLs in `files`,
/// `images` or `audio`, or parts of the messages that the state is made of.
pub fn without_files(family: Family, request: &Json) -> Result<(Json, Vec<File>)> {
    if family == Family::Nemotron {
        // Messages with images in them are JSON like any other to this one.
        let state = request.get("state").cloned();
        return Ok((state.unwrap_or(Json::Null), Vec::new()));
    }
    let mut files = Vec::new();
    for key in ["files", "images", "audio", "videos"] {
        let urls = match request.get(key) {
            None | Some(Json::Null) => continue,
            Some(Json::Array(urls)) => urls,
            Some(_) => return Err(Error::invalid(format!("\"{key}\" must be an array"))),
        };
        if key == "videos" && !urls.is_empty() {
            return Err(Error::unsupported("videos in decisions"));
        }
        for url in urls {
            files.push(listed(url)?);
        }
    }
    let mut state = request.get("state").cloned().unwrap_or(Json::Null);
    let messages = match &mut state {
        Json::Object(members) => {
            let messages = members.iter_mut().find(|(key, _)| key == "messages");
            messages.map(|(_, messages)| messages)
        }
        other => Some(other),
    };
    let messages = match messages {
        Some(Json::Array(messages)) => &mut messages[..],
        _ => &mut [],
    };
    for message in messages {
        let Json::Object(members) = message else {
            continue;
        };
        let content = members.iter_mut().find(|(key, _)| key == "content");
        let Some((_, Json::Array(parts))) = content else {
            continue;
        };
        for part in std::mem::take(parts) {
            let kind = part.get("type").and_then(Json::as_str);
            let is = |name: &str| kind == Some(name) && part.get(name).is_some();
            if is("image_url") {
                let image = request::image(&part).map_err(Error::invalid)?;
                files.push(File::Image(image));
            } else if is("input_audio") {
                let sound = request::sound(&part).map_err(Error::invalid)?;
                files.push(File::Sound(sound));
            } else {
                parts.push(part);
            }
        }
    }
    let most = match family.is_lfm3() {
        true => MOST_FILES_D1,
        false => MOST_FILES,
    };
    if files.len() > most {
        return Err(Error::invalid(format!(
            "too many images and sounds ({}), the maximum is {most}",
            files.len()
        )));
    }
    if family.is_joint() {
        // Clef was trained with the images first.
        files.sort_by_key(|file| matches!(file, File::Sound(_)));
    }
    Ok((state, files))
}

/// An image or a sound in a list of data URLs.
fn listed(url: &Json) -> Result<File> {
    let text = url.as_str().unwrap_or_default();
    if !text.starts_with("data:") {
        return Err(Error::invalid(
            "images and sounds are data URLs (data:image/...;base64,... or data:audio/...)",
        ));
    }
    if text.starts_with("data:audio/") {
        let bytes = request::from_base64(text);
        let bytes = bytes.ok_or_else(|| Error::invalid("the data of a sound is not base64"))?;
        return wav::read(&bytes).map(File::Sound);
    }
    let part = Json::object([("image_url", url.clone())]);
    let image = request::image(&part).map_err(Error::invalid)?;
    Ok(File::Image(image))
}
