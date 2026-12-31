//! What a request holds: its questions, its state, and the images and sounds
//! that belong to the state.

use crate::audio::wav;
use crate::error::{Error, Result};
use crate::json::Json;
use crate::media::File;
use crate::model::{DecisionFamily as Family, QuestionKind};
use crate::request;

/// Images and sounds a request may have, as many as in llama.cpp.
const MOST_FILES: usize = 8;

/// A question of a request.
#[derive(Clone)]
pub struct Question {
    pub id: String,
    pub kind: QuestionKind,
    pub instructions: Json,
    /// The options and their descriptions, in the order the model sees them.
    pub options: Vec<(String, Json)>,
}

/// Text, or a value that a template can write as JSON.
fn is_payload(value: &Json) -> bool {
    matches!(value, Json::String(_) | Json::Object(_) | Json::Array(_))
}

/// Reads the questions of a request to a model of this family, whose
/// questions may have as many as `most` options.
pub fn questions(family: Family, most: usize, request: &Json) -> Result<Vec<Question>> {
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
    let read = |(id, asked): &(String, Json)| {
        let wrong = |message: String| Error::invalid(format!("questions.{id}: {message}"));
        let question = question(family, id, asked).map_err(wrong)?;
        match question.options.len() {
            count if count > most => Err(wrong(format!(
                "too many options ({count}), this model supports at most {most}"
            ))),
            _ => Ok(question),
        }
    };
    questions.iter().map(read).collect()
}

/// Reads one question. An error says what is wrong with it.
fn question(family: Family, id: &str, asked: &Json) -> std::result::Result<Question, String> {
    let strict = family.is_strict();
    if !matches!(asked, Json::Object(_)) {
        return Err("must be an object".into());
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
    if instructions.get("type").and_then(Json::as_str) == Some("input_audio") {
        return Err("spoken instructions are not supported".into());
    }
    let criteria = asked.get("criteria").unwrap_or(&Json::Null);
    let kind = asked.get("type").and_then(Json::as_str);
    let (kind, options) = match kind.or(lenient.then_some("choice")) {
        Some("choice") => (QuestionKind::Choice, choice(family, criteria)?),
        Some("score") => {
            let levels = match criteria.as_array() {
                // H2O Lightning has one label for each level it can have.
                Some(levels) if lenient && !levels.is_empty() => levels,
                Some(levels) if !lenient && (2..=10).contains(&levels.len()) => levels,
                _ if lenient => return Err("\"criteria\" must be a non-empty array".into()),
                _ => return Err("\"criteria\" must be an array of 2 to 10 levels".into()),
            };
            if strict && !levels.iter().all(is_payload) {
                return Err("level descriptions must be text, an object or an array".into());
            }
            let levels = levels.iter().enumerate();
            let options = levels.map(|(level, about)| (level.to_string(), about.clone()));
            (QuestionKind::Score, options.collect())
        }
        Some("noul") => (QuestionKind::Noul, noul(family, criteria)?),
        _ => return Err("\"type\" must be one of: choice, score, noul".into()),
    };
    if family == Family::MiniCpmOcrJev {
        only_consistent(&instructions, kind, criteria, &options)?;
    }
    Ok(Question {
        id: id.to_string(),
        kind,
        instructions,
        options,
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
        if options.len() < 2 {
            return Err("\"criteria\" must have at least 2 options".into());
        }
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
        (key.to_string(), about.cloned().unwrap_or(Json::Null))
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
    if files.len() > MOST_FILES {
        return Err(Error::invalid(format!(
            "too many images and sounds ({}), the maximum is {MOST_FILES}",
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
