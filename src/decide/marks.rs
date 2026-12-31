//! The prompts of the models that score every option at a token of its own:
//! Kev, Laya and D1 Omni on LFM2. What a request says is never read as such a
//! token, so those in a prompt are the template's.
//!
//! Laya and D1 Omni were trained on prompts that are cut to a budget, and are
//! given such here.

use crate::error::{Error, Result};
use crate::gguf::Gguf;
use crate::jinja::Value;
use crate::json::Json;
use crate::media::Attachment;
use crate::model::{DecisionFamily as Family, Marked, Prompt};
use crate::tokenizer::Tokenizer;

use super::request::Question;
use super::spans::pieces;
use super::texts::{broken_bars, change, outline, replaced};
use super::{Decider, check_media};

/// The tokens that these prompts are read by.
#[derive(Clone, Copy)]
pub struct Marks {
    /// The one at which an option is scored: the last one of each in Kev's
    /// prompts, and a mask token before each in the others'.
    option: u32,
    /// The one after the question, after the options and after the state, in
    /// Laya's.
    end: u32,
    /// How many tokens Laya's question and options may have together.
    most: usize,
}

/// Tokens that an option of Laya's may have.
const OPTION: usize = 48;

/// What separates the pieces of a prompt of D1 Omni on LFM2, and what marks
/// one as the state, the question or an option. The input has none of these.
const MARKER: &str = "<<d1omni:";
const SEPARATOR: &str = "<<d1omni:sep>>";
const MARK_STATE: &str = "<<d1omni:state>>";
const MARK_QUESTION: &str = "<<d1omni:question>>";
const MARK_OPTION: &str = "<<d1omni:option>>";

/// Tokens that these prompts may have. Behind images and behind a sound the
/// text has a budget of its own, and there must be some room for it.
const PROMPT: usize = 16_384;
const AFTER_IMAGES: usize = 896;
const AFTER_SOUND: usize = 15_360;
const LEAST: usize = 64;

/// The mask token of a model.
pub fn mask_token(file: &Gguf) -> Result<u32> {
    let token = file.get_usize("tokenizer.ggml.mask_token_id");
    let token = token.and_then(|token| u32::try_from(token).ok());
    token.ok_or_else(|| Error::format("a decision model without a mask token"))
}

impl Marks {
    /// Those of a model of this family, whose file is `file`.
    pub fn of(family: Family, file: &Gguf, tokenizer: &Tokenizer, arch: &str) -> Result<Marks> {
        let mut marks = Marks {
            option: 0,
            end: 0,
            most: 0,
        };
        if family == Family::Kev {
            let end = tokenizer.find(b"<|box_end|>");
            let missing = || Error::format("a decision model without a <|box_end|> token");
            marks.option = end.ok_or_else(missing)?;
            return Ok(marks);
        }
        marks.option = mask_token(file)?;
        if family == Family::Laya {
            // The key is written like this in every file.
            let end = file.get_usize("tokenizer.ggml.seperator_token_id");
            let end = end.and_then(|token| u32::try_from(token).ok());
            marks.end = end.ok_or_else(|| Error::format("no token between a prompt's parts"))?;
            let most = file.get_usize(&format!("{arch}.decision.max_head_tokens"));
            let most = most.filter(|&most| most > 0);
            marks.most = most.ok_or_else(|| Error::format("no limit for questions and options"))?;
        }
        Ok(marks)
    }
}

/// The places of `mark` among `tokens`.
fn places_of(mark: u32, tokens: &[u32]) -> Vec<usize> {
    let places = tokens.iter().enumerate();
    let places = places.filter(|&(_, &token)| token == mark);
    places.map(|(place, _)| place).collect()
}

/// A text as Kev and D1 Omni were trained to read it.
fn plain(text: &str) -> String {
    broken_bars(text).unwrap_or_else(|| text.to_string())
}

/// Cuts a prompt of Laya's, `[start] question [end] ([mask] option)... [end]
/// state [end]`, the way those in its training were. Returns the prompt and
/// the places of its marks, or `None` if it is not of this form with as many
/// options as `count`.
fn cut(marks: Marks, count: usize, tokens: &[u32]) -> Option<(Vec<u32>, Vec<usize>)> {
    let places = places_of(marks.option, tokens);
    let (&first, &last) = (places.first()?, places.last()?);
    let bounded = first >= 2 && tokens[first - 1] == marks.end;
    if places.len() != count || !bounded || tokens.last() != Some(&marks.end) {
        return None;
    }
    let behind = tokens[last..]
        .iter()
        .position(|&token| token == marks.end)?;
    let behind = last + behind;
    if behind + 1 == tokens.len() {
        return None;
    }
    let ends = places[1..].iter().copied().chain([behind]);
    let options = places.iter().zip(ends);
    let options: Vec<&[u32]> = options.map(|(&start, end)| &tokens[start..end]).collect();
    // How many tokens the options have if none has more than `most`.
    let taken = |most: usize| -> usize { options.iter().map(|own| own.len().min(most)).sum() };
    let mut most = OPTION + 1;
    if taken(most) + 16 > marks.most {
        // They share what there is.
        most = most.min((marks.most.saturating_sub(16) / count).max(4));
    }
    let question = marks.most.saturating_sub(taken(most)).max(8);
    let mut out = tokens[..(first - 1).min(1 + question)].to_vec();
    out.push(marks.end);
    let mut places = Vec::with_capacity(count);
    for option in options {
        places.push(out.len());
        out.extend_from_slice(&option[..option.len().min(most)]);
    }
    out.extend_from_slice(&tokens[behind..]);
    Some((out, places))
}

impl Decider {
    /// The state of a request, for the prompts below.
    pub(super) fn marked_state(&self, state: Json) -> Json {
        match self.family {
            Family::Kev => Json::String(plain(&outline(&state))),
            _ => state,
        }
    }

    /// The prompt for a question to one of these models. `hears` says whether
    /// `attachments` is a sound.
    pub(super) fn marked(
        &self,
        marks: Marks,
        state: &Json,
        question: &Question,
        attachments: &[Attachment],
        hears: bool,
    ) -> Result<Marked> {
        let (prompt, marks) = match self.family {
            Family::Kev => self.kev_prompt(marks, state, question)?,
            Family::Laya => self.laya_prompt(marks, state, question)?,
            _ => self.d1_omni_prompt(marks, state, question, attachments, hears)?,
        };
        Ok(Marked {
            prompt,
            kind: question.kind,
            marks,
        })
    }

    /// Kev's prompt. Its template takes texts alone.
    fn kev_prompt(
        &self,
        marks: Marks,
        state: &Json,
        question: &Question,
    ) -> Result<(Prompt, Vec<usize>)> {
        let text = |value: &Json| Json::String(plain(&outline(value)));
        let options = question.options.iter().map(|(key, about)| {
            let about = match about {
                Json::Null => Json::Null,
                about => text(about),
            };
            (plain(key), about)
        });
        let question = Question {
            instructions: text(&question.instructions),
            options: options.collect(),
            ..question.clone()
        };
        let mut inputs = self.asked(&question, &[], false);
        inputs.push(("state".to_string(), state.clone()));
        let prompt = self.written(&Json::Object(inputs), &[])?;
        let places = places_of(marks.option, prompt.tokens());
        match places.len() == question.options.len() {
            true => Ok((prompt, places)),
            false => Err(Error::format(
                "a decision template that does not end every option",
            )),
        }
    }

    /// Laya's prompt.
    fn laya_prompt(
        &self,
        marks: Marks,
        state: &Json,
        question: &Question,
    ) -> Result<(Prompt, Vec<usize>)> {
        let mut inputs = self.asked(question, &[], false);
        inputs.push(("state".to_string(), state.clone()));
        let mut inputs = Json::Object(inputs);
        let mask = self.model().tokenizer().token_text(marks.option);
        let mask = String::from_utf8_lossy(mask);
        change(&mut inputs, false, &|text| replaced(text, &mask, " "));
        let prompt = self.written(&inputs, &[])?;
        let (tokens, places) = cut(marks, question.options.len(), prompt.tokens())
            .ok_or_else(|| Error::format("a decision template of another form than Laya's"))?;
        Ok((Prompt::from_tokens(tokens), places))
    }

    /// The prompt of D1 Omni on LFM2: the images or the sound, and then text.
    /// Each piece of the text is cut to its budget, and the state gets the
    /// room that the others leave.
    fn d1_omni_prompt(
        &self,
        marks: Marks,
        state: &Json,
        question: &Question,
        attachments: &[Attachment],
        hears: bool,
    ) -> Result<(Prompt, Vec<usize>)> {
        let mut inputs = self.asked(question, &[], false);
        inputs.push(("state".to_string(), state.clone()));
        let mut inputs = Json::Object(inputs);
        change(&mut inputs, true, &broken_bars);
        change(&mut inputs, false, &|text| {
            replaced(text, MARKER, "<<d1omni ")
        });
        let Json::Object(inputs) = &inputs else {
            unreachable!("this is an object");
        };
        let inputs = inputs.iter();
        let inputs = inputs.map(|(name, value)| (name.as_str(), Value::from_json(value)));
        let markers = attachments.iter().map(|own| Value::own(own.marker()));
        let written = self.template.render(
            inputs
                .chain([
                    ("audio", Value::Bool(hears)),
                    ("images", Value::list(markers.collect())),
                    ("sep", Value::own(SEPARATOR)),
                    ("mark_state", Value::own(MARK_STATE)),
                    ("mark_question", Value::own(MARK_QUESTION)),
                    ("mark_option", Value::own(MARK_OPTION)),
                ])
                .collect(),
        )?;
        let layout = || Error::format("a decision template of another form than D1 Omni's");
        let pieces = pieces(&written, SEPARATOR);
        let (media, text) = pieces.split_first().ok_or_else(layout)?;
        let mut prompt = self.encode(media, attachments);
        check_media(&prompt, attachments)?;
        let given = prompt.len();
        let most = match (attachments, hears) {
            ([], _) => PROMPT,
            (_, true) => AFTER_SOUND.min(PROMPT.saturating_sub(given)),
            (_, false) => AFTER_IMAGES.min(PROMPT.saturating_sub(given)),
        };
        if most < LEAST {
            return Err(Error::invalid(format!(
                "the images take {given} of the {PROMPT} places of a prompt, send fewer"
            )));
        }

        // The options share a part of the budget evenly. The question may have
        // as much as all of them together.
        let count = question.options.len();
        let budget = (24 * count + 32).min(most / 2).max(96);
        let each = (budget.saturating_sub(3 * count) / count).max(2);
        // What comes before the state, the state, and what comes after it.
        let (mut before, mut own, mut after) = (Vec::new(), None, Vec::new());
        for piece in text {
            let limits = [
                (MARK_STATE, usize::MAX),
                (MARK_QUESTION, budget),
                (MARK_OPTION, each),
            ];
            let text = piece.as_str();
            let found = limits.iter().find(|(mark, _)| text.starts_with(mark));
            let &(mark, limit) = found.unwrap_or(&("", usize::MAX));
            let piece = self.encode(&piece.slice(mark.len()..text.len()), &[]);
            let tokens = &piece.tokens()[..piece.len().min(limit)];
            match &own {
                None if mark == MARK_STATE => own = Some(tokens.to_vec()),
                Some(_) if mark == MARK_STATE => return Err(layout()),
                None => before.extend_from_slice(tokens),
                Some(_) => after.extend_from_slice(tokens),
            }
        }
        let mut own = own.ok_or_else(layout)?;
        own.truncate(most.saturating_sub(before.len() + after.len()));
        let mut tokens = [before, own, after].concat();
        tokens.truncate(most);
        let places = places_of(marks.option, &tokens);
        if places.len() != count {
            return Err(Error::invalid(
                "too many options for the length of a prompt",
            ));
        }
        prompt.push_tokens(&tokens);
        Ok((prompt, places.iter().map(|place| given + place).collect()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::tests::{asked, decider, request, text};
    use super::*;
    use crate::media::Piece;
    use crate::model::{Layout, Media};

    /// Templates that write what the real ones do, with less text around it.
    const KEV: &str = "<s>{{ state }}|{{ instructions }}{% for o in options %}#\
        {% if type != 'score' %}{{ o.key }}: {% endif %}{% if o.description %}\
        {{ o.description }}{% endif %}<|box_end|>{% endfor %}>";
    const LAYA: &str = "<s>{{ type }}: {{ instructions if instructions is string else \
        instructions | tojson }}<|sep|>{% for o in options %}<|mask|>{{ o.key }}: \
        {{ o.description if o.description is string else o.description | tojson }}\
        {% endfor %}<|sep|>{{ state if state is string else state | tojson }}<|sep|>";
    const D1_OMNI: &str = "{% for image in images %}{{ image }}{% endfor %}{{ sep }}<s>\
        {{ sep }}{{ mark_state }}{{ state if state is string else state | tojson }}{{ sep }}\
        {{ mark_question }}?{{ instructions }}{% for o in options %}{{ sep }}<|mask|>{{ sep }}\
        {{ mark_option }}{% if audio %}~{% endif %}{{ o.key }}/{{ o.description }}{{ sep }}\
        <|sep|>{% endfor %}{{ sep }}!";

    /// The prompts of the questions of a request, and for each mark the text
    /// from there to the end.
    fn prompts(
        decider: &Decider,
        request: &Json,
        attachments: &[Attachment],
        hears: bool,
    ) -> Result<Vec<Marked>> {
        let marks = decider.marks.unwrap();
        let state = decider.marked_state(request.get("state").unwrap().clone());
        let questions = asked(decider, request).unwrap();
        let prompts = questions
            .iter()
            .map(|own| decider.marked(marks, &state, own, attachments, hears));
        prompts.collect()
    }

    /// Answers a request, and checks that every question got one and that all
    /// tokens were counted.
    fn answers(decider: &mut Decider, request: &Json) {
        let prompts = prompts(decider, request, &[], false).unwrap();
        let decisions = decider.answer(request).unwrap();
        let total = prompts.iter().map(|own| own.prompt.len()).sum::<usize>();
        assert_eq!(decisions.input_tokens, total);
        let Json::Object(answers) = decisions.answers else {
            panic!("no answers");
        };
        assert_eq!(answers.len(), prompts.len());
    }

    #[test]
    fn bars_of_names_are_broken() {
        for (text, expected) in [
            ("<|end|>", "<\u{a6}end\u{a6}>"),
            (
                "\u{e9}<|a|><|B_1|>b",
                "\u{e9}<\u{a6}a\u{a6}><\u{a6}B_1\u{a6}>b",
            ),
            ("<<|x|>>", "<<\u{a6}x\u{a6}>>"),
            ("<|<|x|>|>", "<|<\u{a6}x\u{a6}>|>"),
        ] {
            assert_eq!(broken_bars(text).as_deref(), Some(expected));
        }
        for text in [
            "",
            "<|",
            "<||>",
            "<|a b|>",
            "<|\u{e9}|>",
            "<|end|",
            "|>",
            "<end>",
        ] {
            assert_eq!(broken_bars(text), None);
        }
    }

    /// Kev reads texts, and what looks like the name of a token has other bars
    /// in them.
    #[test]
    fn options_of_kev_are_scored_at_their_ends() {
        let mut kev = decider(Family::Kev, Some(KEV), &[]).unwrap();
        let request = request(
            r#"{"state": {"b": 1, "a": [true, "<s>", {"x": null, "y": [2.5]}], "c": "<|box_end|>"},
                "questions": {
                    "one": {"type": "choice", "instructions": {"ask": ["which"]},
                            "criteria": {"z": null, "<|a|>": {"k": "<|v|>"}, "m": ""}},
                    "two": {"type": "noul", "instructions": "so?",
                            "criteria": {"true": "yes", "false": "no"}},
                    "three": {"type": "score", "instructions": "how", "criteria": ["none", 2]}}}"#,
        );
        let state = "<s>b: 1\na:\n  - True\n  - <s>\n  - x: \n    y:\n      - 2.5\n\
            c: <\u{a6}box_end\u{a6}>|";
        let expected = [
            "ask:\n  - which#z: <|box_end|>#<\u{a6}a\u{a6}>: k: <\u{a6}v\u{a6}><|box_end|>\
             #m: <|box_end|>>",
            "so?#false: no<|box_end|>#true: yes<|box_end|>>",
            "how#none<|box_end|>#2<|box_end|>>",
        ];
        let prompts = prompts(&kev, &request, &[], false).unwrap();
        for (own, expected) in prompts.iter().zip(expected) {
            let tokens = own.prompt.tokens();
            assert_eq!(text(&kev, tokens), state.to_string() + expected);
            assert_eq!(own.marks.len(), expected.matches("<|box_end|>").count());
            // A mark is the last token of its option.
            for &mark in &own.marks {
                assert_eq!(text(&kev, &tokens[mark..mark + 1]), "<|box_end|>");
            }
            assert_eq!(tokens.iter().filter(|&&token| token == 1).count(), 1);
        }
        answers(&mut kev, &request);
        // A template that does not end each option.
        let bad = KEV.replace("<|box_end|>", "");
        let bad = decider(Family::Kev, Some(&bad), &[]).unwrap();
        assert!(self::prompts(&bad, &request, &[], false).is_err());
    }

    const ASKED: &str = r#"{"state": {"b": 1, "a": "<|mask|> <|sep|> <s>"}, "questions": {
        "one": {"type": "choice", "instructions": "which <|mask|>?", "criteria": {"z": null, "a": "b"}},
        "two": {"type": "noul", "instructions": {"x": 1}, "criteria": {"true": "<<d1omni:sep>>"}},
        "three": {"type": "score", "instructions": "how", "criteria": ["none", "<|a|>", "all"]}}}"#;

    #[test]
    fn options_of_laya_follow_their_marks() {
        let mut laya = decider(Family::Laya, Some(LAYA), &[]).unwrap();
        let request = request(ASKED);
        // The name of the mask token is a space in a request.
        let state = r#"<|sep|>{"b": 1, "a": "  <|sep|> <s>"}<|sep|>"#;
        let expected = [
            "<s>choice: which  ?<|sep|><|mask|>z: null<|mask|>a: b",
            r#"<s>noul: {"x": 1}<|sep|><|mask|>false: null<|mask|>true: <<d1omni:sep>>"#,
            "<s>score: how<|sep|><|mask|>0: none<|mask|>1: <|a|><|mask|>2: all",
        ];
        let prompts = prompts(&laya, &request, &[], false).unwrap();
        let marks = laya.marks.unwrap();
        for (own, expected) in prompts.iter().zip(expected) {
            let tokens = own.prompt.tokens();
            assert_eq!(text(&laya, tokens), expected.to_string() + state);
            assert_eq!(own.marks, places_of(marks.option, tokens));
            assert_eq!(places_of(marks.end, tokens).len(), 3);
        }
        answers(&mut laya, &request);
        // A long question makes room for the options, and a long state is
        // read whole.
        let long = self::request(&format!(
            r#"{{"state": "{}", "questions": {{"q": {{"type": "choice", "instructions": "{}",
                "criteria": {{"a": "{}", "b": "x"}}}}}}}}"#,
            "s".repeat(600),
            "q".repeat(300),
            "o".repeat(90)
        ));
        let own = &self::prompts(&laya, &long, &[], false).unwrap()[0];
        let first = own.marks[0];
        assert_eq!(own.marks[1] - first, 1 + OPTION);
        // "b: x" and its mark. A space has three bytes here.
        assert_eq!(first - 2, 192 - (1 + OPTION) - 7);
        assert_eq!(own.prompt.len(), own.marks[1] + 7 + 602);
        for bad in ["<|sep|>", "<|mask|>"] {
            let bad = LAYA.replace(bad, "");
            let bad = decider(Family::Laya, Some(&bad), &[]).unwrap();
            assert!(self::prompts(&bad, &request, &[], false).is_err());
        }
    }

    #[test]
    fn pieces_of_d1_omni_fit_their_budgets() {
        let mut omni = decider(Family::Lfm2D1Omni, Some(D1_OMNI), &[]).unwrap();
        let request = request(ASKED);
        let state = "<s>{\"b\": 1, \"a\": \"<\u{a6}mask\u{a6}> <\u{a6}sep\u{a6}> <s>\"}?";
        let expected = [
            "which <\u{a6}mask\u{a6}>?<|mask|>z/None<|sep|><|mask|>a/b<|sep|>!",
            "{'x': 1}<|mask|>false/None<|sep|><|mask|>true/<<d1omni sep>><|sep|>!",
            "how<|mask|>0/none<|sep|><|mask|>1/<\u{a6}a\u{a6}><|sep|><|mask|>2/all<|sep|>!",
        ];
        let prompts = prompts(&omni, &request, &[], false).unwrap();
        let marks = omni.marks.unwrap();
        for (own, expected) in prompts.iter().zip(expected) {
            let tokens = own.prompt.tokens();
            assert_eq!(text(&omni, tokens), state.to_string() + expected);
            assert_eq!(own.marks, places_of(marks.option, tokens));
        }
        answers(&mut omni, &request);

        // Two options share 96 tokens and leave 3 of them each.
        let long = |state: usize, options: usize| {
            let options = (0..options).map(|at| format!("\"{at:03}{}\": null", "o".repeat(90)));
            let options: Vec<String> = options.collect();
            self::request(&format!(
                r#"{{"state": "{}", "questions": {{"q": {{"type": "choice",
                    "instructions": "{}", "criteria": {{{}}}}}}}}}"#,
                "s".repeat(state),
                "q".repeat(300),
                options.join(", ")
            ))
        };
        let count = |tokens: &[u32], c: char| {
            let own = tokens.iter().filter(|&&token| token == 3 + c as u32);
            own.count()
        };
        let own = &self::prompts(&omni, &long(20_000, 2), &[], false).unwrap()[0];
        let tokens = own.prompt.tokens();
        assert_eq!(tokens.len(), PROMPT);
        assert_eq!(own.marks[1] - own.marks[0], 45 + 2);
        assert_eq!(count(tokens, 'q'), 95);
        // `<s>`, the question, two options with two tokens around each, `!`.
        assert_eq!(count(tokens, 's'), PROMPT - 1 - 96 - 2 * 47 - 1);

        // Behind an image there is less room, and behind a sound more.
        let media = Media::new(vec![0.5; 100 * 8], 8, Layout::Line, 1).unwrap();
        let media = [Attachment::new(vec![Piece::Media(Arc::new(media))])];
        for (hears, room) in [(false, AFTER_IMAGES), (true, AFTER_SOUND)] {
            let own = &self::prompts(&omni, &long(20_000, 2), &media, hears).unwrap()[0];
            let tokens = own.prompt.tokens();
            assert_eq!(tokens.len(), 100 + room);
            assert_eq!(own.prompt.media()[0].start, 0);
            // The template says so of a sound.
            assert_eq!(count(tokens, '~'), if hears { 2 } else { 0 });
            let places = places_of(marks.option, tokens);
            assert_eq!(own.marks, places);
            assert_eq!(places.len(), 2);
        }
        // With many options each has two tokens, of which 255 are too many
        // behind an image.
        let own = &self::prompts(&omni, &long(9, 100), &media, false).unwrap()[0];
        assert_eq!(own.marks[1] - own.marks[0], 2 + 2);
        assert!(self::prompts(&omni, &long(9, 255), &media, false).is_err());
        assert!(self::prompts(&omni, &long(9, 255), &[], false).is_ok());
        // Hardly any room at all.
        let media = Media::new(vec![0.5; (PROMPT - 63) * 8], 8, Layout::Line, 1).unwrap();
        let media = [Attachment::new(vec![Piece::Media(Arc::new(media))])];
        assert!(self::prompts(&omni, &long(9, 2), &media, false).is_err());
        // Without a state, with two of them, or with text around the images.
        for (from, to) in [
            ("{{ mark_state }}", ""),
            ("{{ mark_question }}", "{{ mark_state }}"),
            ("<|mask|>", ""),
            ("{{ image }}", ""),
        ] {
            let bad = D1_OMNI.replace(from, to);
            let bad = decider(Family::Lfm2D1Omni, Some(&bad), &[]).unwrap();
            let media = Media::new(vec![0.5; 16], 8, Layout::Line, 1).unwrap();
            let media = [Attachment::new(vec![Piece::Media(Arc::new(media))])];
            assert!(self::prompts(&bad, &request, &media, false).is_err());
        }
    }

    /// MiniCPM-OCR-Jev compares two images and the text of the first one.
    #[test]
    fn a_text_belongs_to_its_images_or_not() {
        let template = "{{ images[0] }}{{ state }}{{ images[1] }}>";
        let mut jev = decider(Family::MiniCpmOcrJev, Some(template), &[]).unwrap();
        let state = Json::string("so <|a|>");
        let media = |seed: f32| {
            let rows = (0..3 * 8).map(|at| (at as f32 * seed).sin()).collect();
            let media = Media::new(rows, 8, Layout::Line, seed as u64).unwrap();
            Attachment::new(vec![Piece::Media(Arc::new(media))])
        };
        let images = [media(1.0), media(2.0)];
        let ask = |question: &str| {
            let text = format!(r#"{{"state": "s", "questions": {{"q": {question}}}}}"#);
            request(&text)
        };
        let mut all = Vec::new();
        for question in [
            r#"{"type": "noul"}"#,
            r#"{"type": "choice", "criteria": {"1": null, "0": null}}"#,
        ] {
            let questions = asked(&jev, &ask(question)).unwrap();
            let (shares, tokens) = jev.by_class(state.clone(), &questions, &images).unwrap();
            // The bars have two bytes each, and the space three.
            assert_eq!(tokens, 3 + "so<a>".len() + 3 + 4 + 3 + 1);
            assert_eq!(shares.len(), 1);
            assert!((shares[0].iter().sum::<f64>() - 1.0).abs() < 1e-9);
            all.push(shares);
        }
        // No and yes are 0 and 1.
        assert_eq!(all[0], all[1]);
        let missing = jev.answer(&ask(r#"{"type": "noul"}"#));
        assert!(missing.is_err_and(|error| error.to_string().contains("exactly 2 images")));
    }

    #[test]
    fn models_without_the_tokens_of_their_family_are_refused() {
        let kev = decider(Family::Kev, Some(KEV), &[]).unwrap();
        let laya = decider(Family::Laya, Some(LAYA), &[]).unwrap();
        let of = |family: Family, own: &Decider| {
            let model = own.model();
            Marks::of(family, model.gguf(), model.tokenizer(), "qwen3")
        };
        assert!(of(Family::Kev, &kev).is_ok());
        assert!(of(Family::Kev, &laya).is_err());
        assert!(of(Family::Laya, &laya).is_ok_and(|marks| marks.most == 192));
        assert!(of(Family::Laya, &kev).is_err());
        assert!(of(Family::Lfm2D1Omni, &laya).is_ok());
        assert!(of(Family::Lfm2D1Omni, &kev).is_err());
    }

    /// A prompt of Laya's: 1 is its start, 2 the end of a part and 3 the mask.
    /// The numbers of tokens are those of the question, of each option and of
    /// the state.
    fn prompt(question: usize, options: &[usize], state: usize) -> Vec<u32> {
        let mut tokens = vec![1];
        tokens.extend((0..question).map(|at| 100 + at as u32));
        tokens.push(2);
        for (place, &len) in options.iter().enumerate() {
            tokens.push(3);
            tokens.extend((0..len).map(|at| (1000 * (place + 1) + at) as u32));
        }
        tokens.push(2);
        tokens.extend((0..state).map(|at| 100_000 + at as u32));
        tokens.push(2);
        tokens
    }

    /// The numbers of tokens that are left of each, after a cut to `most`.
    fn left(most: usize, question: usize, options: &[usize]) -> (usize, Vec<usize>) {
        let marks = Marks {
            option: 3,
            end: 2,
            most,
        };
        let tokens = prompt(question, options, 5);
        let (out, places) = cut(marks, options.len(), &tokens).unwrap();
        assert_eq!(out[0], 1);
        assert_eq!(out[places[0] - 1], 2);
        assert!(places.iter().all(|&place| out[place] == 3));
        // The state is never cut.
        let behind = out.len() - 7;
        assert_eq!(out[behind..], tokens[tokens.len() - 7..]);
        let ends = places[1..].iter().copied().chain([behind]);
        let sizes: Vec<usize> = places.iter().zip(ends).map(|(a, b)| b - a - 1).collect();
        // Each keeps its first tokens.
        for (place, (&start, &len)) in places.iter().zip(&sizes).enumerate() {
            let kept = &out[start + 1..start + 1 + len];
            let own = (0..len).map(|at| (1000 * (place + 1) + at) as u32);
            assert!(kept.iter().copied().eq(own));
        }
        (places[0] - 2, sizes)
    }

    #[test]
    fn questions_and_options_of_laya_are_cut_as_in_its_training() {
        // Enough room for all.
        assert_eq!(left(192, 20, &[5, 9]), (20, vec![5, 9]));
        // No option has more than 48 tokens beside its mark, and the question
        // has what they leave: 192 - 49 - 10.
        assert_eq!(left(192, 500, &[60, 9]), (133, vec![48, 9]));
        // Too many for all: (192 - 16) / 5 = 35 with the mark.
        assert_eq!(left(192, 500, &[60; 5]), (17, vec![34; 5]));
        // An option has four tokens and the question eight, however little
        // room there is.
        assert_eq!(left(20, 500, &[60; 30]), (8, vec![3; 30]));
    }

    #[test]
    fn a_prompt_of_another_form_is_not_cut() {
        let marks = Marks {
            option: 3,
            end: 2,
            most: 192,
        };
        let good = prompt(4, &[2, 2], 3);
        assert!(cut(marks, 2, &good).is_some());
        assert!(cut(marks, 3, &good).is_none());
        assert!(cut(marks, 0, &[1, 7, 2, 2]).is_none());
        // Without an end after the state, or without a state.
        assert!(cut(marks, 2, &good[..good.len() - 1]).is_none());
        assert!(cut(marks, 1, &[1, 7, 2, 3, 8, 2]).is_none());
        // Without a question before the options.
        assert!(cut(marks, 1, &[2, 3, 8, 2, 9, 2]).is_none());
        assert!(cut(marks, 1, &[1, 7, 3, 8, 2, 9, 2]).is_none());
    }
}
