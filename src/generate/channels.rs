//! Tells a model's reasoning from its answer.

use std::collections::VecDeque;

use super::marks::{Spelled, ending};
use crate::chat::Marks;
use crate::chat::thoughts::pieces;
use crate::tokenizer::Tokenizer;

/// What a piece of output belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum To {
    Answer,
    Reasoning,
    /// A tool call that a header announced.
    Call,
}

/// What comes before the name of whom a message of Muse is for, and who that may
/// be besides a tool. Only the first is not for the user to read.
const TO: &str = "to=";
const OTHERS: [&str; 3] = ["self", "user", "commentary"];

/// Follows which part of its output a model is writing: its reasoning or
/// its answer. Five conventions are known, and other marks are learned from the
/// model's template ([`Marks`]).
///
/// - `<think>` and `</think>` around the reasoning (Qwen3, DeepSeek R1).
///   A prompt may open the reasoning itself, and then the model starts
///   inside it. K2 Horizon has three such pairs, one for each effort, may
///   close one with the tag of another, and may go on to its tool calls
///   without closing it at all.
/// - OpenAI's Harmony format (gpt-oss). Each message starts with a header,
///   `<|start|>assistant<|channel|>final<|message|>`, and ends with
///   `<|end|>`. The final channel is the answer and the others (analysis,
///   commentary) are reasoning. A message to a function, as in
///   `to=functions.name`, is a tool call. Headers are not output.
/// - Gemma 4's channels: `<|channel>thought`, a newline, the reasoning, and
///   `<channel|>`. The answer follows. The name line is not output.
/// - Inkling 2's messages. Each starts with `<|message_model|>` and a
///   content token, and ends with `<|end_message|>`. Text after
///   `<|content_thinking|>` is reasoning, and text after `<|content_text|>`
///   is the answer. Text after `<|content_invoke_tool_json|>` is a call of
///   the tool named before it. None of these tokens is output.
/// - Muse's messages. The header of each says whom it is for, as in
///   `<|start|>assistant to=self<|message|>`, and `<|eom|>` ends all but the
///   last. What a model tells itself is reasoning. The user reads what is for
///   `user` and for `commentary`, and anyone else is a tool. Headers are not
///   output.
pub(super) struct Channels {
    /// `<think>` and `</think>`, and other pairs like it.
    think: Vec<(u32, u32)>,
    /// Which of them the reasoning opened with.
    pair: usize,
    /// Whether the reasoning is over: the model has ended it, or the prompt
    /// did for a model that is not to think.
    closed: bool,
    /// The mark of calls that ends the reasoning too: K2 Horizon's
    /// `<ifm|tool_calls>`, or the one in [`Marks::call`].
    cut: Option<u32>,
    /// What the template writes between the reasoning and the answer, with the
    /// token in it that ends the reasoning.
    between: Option<(u32, String)>,
    /// Marks that are more than a token each, and what they have sorted.
    spelled: Option<Spelled>,
    sorted: VecDeque<(Vec<u8>, To)>,
    /// Gemma 4's `<|channel>` and `<channel|>`.
    gemma: Option<(u32, u32)>,
    /// True while the name line of a Gemma 4 channel is read.
    naming: bool,
    /// Harmony's `<|start|>`, `<|channel|>`, `<|message|>` and `<|end|>`.
    harmony: Option<[u32; 4]>,
    /// Inkling 2's `<|message_model|>`, `<|content_thinking|>`,
    /// `<|content_text|>` and `<|end_message|>`.
    inkling: Option<[u32; 4]>,
    /// Inkling 2's `<|content_invoke_tool_json|>`.
    invoke: Option<u32>,
    /// Muse's `<|start|>`, `<|message|>` and `<|eom|>`.
    muse: Option<[u32; 3]>,
    /// Harmony's `<|constrain|>`, which can sit in a header.
    constrain: Option<u32>,
    /// What the text now belongs to.
    to: To,
    /// The header being read, in Harmony, Inkling and Muse. Each channel in
    /// Harmony's starts a line.
    header: Option<Vec<u8>>,
    /// How many calls headers announced, and the name in the last.
    pub calls: usize,
    pub called: String,
    /// Whitespace that starts the next part is dropped, such as the blank
    /// line after `</think>`.
    pub fresh: bool,
}

impl Channels {
    /// Finds the markers in `tokenizer`. `prompt` tells whether the model
    /// starts inside its reasoning. `marks` are those of its template, if they
    /// are known. A disabled router passes all text on as answer.
    pub fn new(
        tokenizer: &Tokenizer,
        prompt: &[u32],
        marks: Option<&Marks>,
        enabled: bool,
    ) -> Channels {
        let find = |text: &str| tokenizer.find(text.as_bytes()).filter(|_| enabled);
        let tags = [
            "think",
            "mm:think",
            "ifm|think",
            "ifm|think_fast",
            "ifm|think_faster",
        ];
        let pair = |tag| find(&format!("<{tag}>")).zip(find(&format!("</{tag}>")));
        let mut think: Vec<(u32, u32)> = tags.into_iter().filter_map(pair).collect();
        let gemma = find("<|channel>").zip(find("<channel|>"));
        let harmony = match (
            find("<|start|>"),
            find("<|channel|>"),
            find("<|message|>"),
            find("<|end|>"),
        ) {
            (Some(start), Some(channel), Some(message), Some(end)) => {
                Some([start, channel, message, end])
            }
            _ => None,
        };
        let inkling = match (
            find("<|message_model|>"),
            find("<|content_thinking|>"),
            find("<|content_text|>"),
            find("<|end_message|>"),
        ) {
            (Some(message), Some(thinking), Some(text), Some(end)) => {
                Some([message, thinking, text, end])
            }
            _ => None,
        };
        let muse = match (find("<|start|>"), find("<|message|>"), find("<|eom|>")) {
            (Some(start), Some(message), Some(end)) => Some([start, message, end]),
            _ => None,
        };
        let harmony = harmony.filter(|_| muse.is_none());
        // Those tell more than reasoning, by marks of their own.
        let is_own = gemma.is_some() || harmony.or(inkling).is_some() || muse.is_some();
        let marks = marks.filter(|_| enabled && !is_own);
        // Two tokens are enough where nothing else around them is shown.
        let hides = |text: &str| {
            pieces(text).into_iter().all(|(_, piece)| {
                let token = find(piece).filter(|&token| tokenizer.is_control(token));
                piece.trim().is_empty() || token.is_some()
            })
        };
        let is_hidden = |marks: &&Marks| hides(&marks.then) && hides(ending(marks, tokenizer));
        let learned = marks.filter(is_hidden);
        let learned = learned.and_then(|marks| find(&marks.open).zip(find(&marks.close)));
        think.extend(learned.filter(|pair| !think.contains(pair)));
        let between = learned.zip(marks);
        let between = between.map(|((_, close), marks)| (close, marks.between.clone()));
        let spelled = marks.filter(|_| learned.is_none());
        let spelled = spelled.map(|marks| Spelled::new(marks, tokenizer, prompt));
        if spelled.is_some() {
            think.clear();
        }
        let call = marks
            .map(|marks| &marks.call)
            .filter(|call| !call.is_empty());
        let cut = find("<ifm|tool_calls>").or(call.and_then(|call| find(call)));
        let opened = opens_thought(&think, cut, prompt);
        let begun = spelled.as_ref().is_some_and(Spelled::reasoning);
        let to = match opened.is_some() || begun {
            true => To::Reasoning,
            false => To::Answer,
        };
        let mut closers: Vec<u32> = think.iter().map(|&(_, close)| close).collect();
        closers.extend(gemma.map(|(_, close)| close));
        // What the template writes after those may be there as well.
        let then = marks.filter(|_| learned.is_some());
        let then = then.map_or_else(Vec::new, |marks| pieces(&marks.then));
        let then: Vec<u32> = then
            .into_iter()
            .filter_map(|(_, piece)| find(piece))
            .collect();
        // The line breaks after an empty thought are none of the answer.
        let closed = closes_thought((&closers, &then), prompt, tokenizer)
            || spelled.as_ref().is_some_and(Spelled::is_closed);
        let mut channels = Channels {
            think,
            pair: opened.unwrap_or(0),
            closed,
            cut,
            between,
            spelled,
            sorted: VecDeque::new(),
            gemma,
            naming: false,
            harmony,
            inkling,
            invoke: find("<|content_invoke_tool_json|>"),
            muse,
            constrain: find("<|constrain|>"),
            to,
            header: None,
            calls: 0,
            called: String::new(),
            fresh: closed,
        };
        // A prompt may end inside a message, or in the header of one.
        let framed = harmony.or(inkling).map(|[start, .., end]| (start, end));
        let framed = framed.or(muse.map(|[start, _, end]| (start, end)));
        let begun = framed.and_then(|(start, end)| {
            let at = prompt.iter().rposition(|&token| token == start)?;
            Some(&prompt[at..]).filter(|message| !message.contains(&end))
        });
        for &token in begun.unwrap_or_default() {
            let mut piece = Vec::new();
            tokenizer.append_piece(token, false, &mut piece);
            channels.route(token, &piece);
        }
        channels
    }

    /// Whether the next token is part of the answer, rather than reasoning
    /// or a header.
    pub fn answering(&self) -> bool {
        let within = self.spelled.as_ref().is_some_and(Spelled::within);
        self.to != To::Reasoning && self.header.is_none() && !self.naming && !within
    }

    /// Whether the next token is part of the reasoning itself.
    pub fn reasoning(&self) -> bool {
        self.to == To::Reasoning && self.header.is_none() && !self.naming
    }

    /// What there is of a tool's name in the header being read, once that is
    /// the header of a call. In Harmony with the dot before it. `must` says
    /// that it can be no other header.
    pub fn calling(&self, must: bool) -> Option<&str> {
        let header = std::str::from_utf8(self.header.as_ref()?).ok()?;
        if self.muse.is_some() {
            // It may still become the name of someone who is no tool.
            let (_, name) = header.split_once(TO)?;
            let other = OTHERS.iter().any(|other| other.starts_with(name));
            return (must || !other).then_some(name);
        }
        match self.harmony {
            Some(_) => header.split_once("to=functions").map(|(_, name)| name),
            // Nothing else stands in Inkling's as text.
            None => Some(header).filter(|name| must || !name.trim().is_empty()),
        }
    }

    /// The tokens that end the reasoning and begin the answer.
    pub fn closing(&self, tokenizer: &Tokenizer) -> Vec<u32> {
        let text = |text: &str| tokenizer.encode(text, false, false);
        if let Some([start, channel, message, end]) = self.harmony {
            return [
                vec![end, start],
                text("assistant"),
                vec![channel],
                text("final"),
                vec![message],
            ]
            .concat();
        }
        if let Some([message, _, text, end]) = self.inkling {
            return vec![end, message, text];
        }
        if let Some([start, message, end]) = self.muse {
            return [vec![end, start], text("assistant to=user"), vec![message]].concat();
        }
        // As the template writes it, where that is known.
        let pair = self.think.get(self.pair);
        let ends = |(close, _): &&(u32, String)| pair.is_some_and(|pair| pair.1 == *close);
        let between = match &self.spelled {
            Some(spelled) => Some(spelled.between()),
            None => self
                .between
                .as_ref()
                .filter(ends)
                .map(|(_, text)| &text[..]),
        };
        if let Some(between) = between {
            return tokenizer.encode(between, false, true);
        }
        match (self.gemma, pair) {
            (Some((_, close)), _) => vec![close],
            // K2 Horizon goes on right after it.
            (None, Some(&(_, close))) if self.cut.is_some() => vec![close],
            // On a line of its own, as models are trained to write it.
            (None, Some(&(_, close))) => [text("\n"), vec![close], text("\n\n")].concat(),
            (None, None) => Vec::new(),
        }
    }

    /// The tokens that may come before an answer, such as the one that opens
    /// the reasoning. Once that is over it is not opened again. A model that is
    /// held to a grammar may prefer that to anything the grammar allows, and
    /// would do it without end.
    pub fn markers(&self) -> Vec<u32> {
        let mut markers = match self.closed {
            true => Vec::new(),
            false => self.openers(),
        };
        markers.extend(self.harmony.into_iter().flatten());
        markers.extend(self.inkling.into_iter().flatten());
        markers.extend(self.muse.into_iter().flatten());
        markers.extend(self.constrain);
        markers
    }

    /// Whether a mark of more than a token is begun before the answer.
    pub fn is_marking(&self) -> bool {
        self.spelled.as_ref().is_some_and(Spelled::is_begun)
    }

    /// The tokens that go on with it, or that may begin one.
    pub fn next_of_mark(&self, tokenizer: &Tokenizer) -> Vec<u32> {
        let spelled = self.spelled.as_ref();
        spelled.map_or_else(Vec::new, |spelled| spelled.next_tokens(tokenizer))
    }

    /// The tokens that open the reasoning, `<think>` and those like it.
    fn openers(&self) -> Vec<u32> {
        let mut openers: Vec<u32> = self.think.iter().map(|&(open, _)| open).collect();
        openers.extend(self.gemma.map(|(open, _)| open));
        openers
    }

    /// The tokens that stand around the reasoning.
    pub fn around(&self) -> Vec<u32> {
        let mut around = self.markers();
        around.extend(self.openers());
        around.extend(self.think.iter().map(|&(_, close)| close));
        around.extend(self.gemma.map(|(_, close)| close));
        around.extend(self.spelled.iter().flat_map(Spelled::around));
        around
    }

    /// The marks around the reasoning that are more than a token each.
    pub fn marks(&self) -> impl Iterator<Item = &str> {
        let marks = self.spelled.iter().flat_map(Spelled::marks);
        marks.filter(|mark| !mark.is_empty())
    }

    /// Where the text of `token`, `piece`, goes: `None` to drop it, or the
    /// text to show and what it belongs to.
    pub fn route<'p>(&mut self, token: u32, piece: &'p [u8]) -> Option<(&'p [u8], To)> {
        let mut piece = piece;
        if let Some((open, close)) = self.gemma {
            if token == open || token == close {
                self.naming = token == open;
                self.think(token == open);
                return None;
            }
            if self.naming {
                // The channel's name runs to the end of its line, and its
                // reasoning starts after that.
                let end = piece.iter().position(|&byte| byte == b'\n')?;
                self.naming = false;
                piece = &piece[end + 1..];
            }
        }
        if let Some([start, channel, message, end]) = self.harmony {
            if token == start {
                self.header = Some(Vec::new());
                return None;
            }
            if token == channel {
                // The channel part of a header starts a line of it.
                self.header.get_or_insert_default().push(b'\n');
                return None;
            }
            if token == message {
                if let Some(header) = self.header.take() {
                    let header = String::from_utf8_lossy(&header);
                    let channel = header.lines().last().unwrap_or_default();
                    let is_final = channel.trim_start().starts_with("final");
                    let to = header.split("to=").nth(1);
                    let to = to.and_then(|to| to.split_whitespace().next());
                    match to.and_then(|to| to.strip_prefix("functions.")) {
                        Some(name) => self.announce(name.to_string()),
                        None => self.think(!is_final),
                    }
                }
                return None;
            }
            if token == end {
                return None;
            }
            if let Some(header) = &mut self.header {
                // The format behind `<|constrain|>` is a word of its own, also where the
                // model leaves out the space before it.
                let is_mark = Some(token) == self.constrain;
                header.extend_from_slice(if is_mark { b" " } else { piece });
                return None;
            }
            if Some(token) == self.constrain {
                return None;
            }
        }
        if let Some([start, message, end]) = self.muse {
            if token == start {
                self.header = Some(Vec::new());
                return None;
            }
            if token == message {
                if let Some(header) = self.header.take() {
                    let header = String::from_utf8_lossy(&header);
                    let to = header.split_once(TO).map_or("user", |(_, to)| to.trim());
                    match OTHERS.iter().position(|other| *other == to) {
                        Some(other) => self.think(other == 0),
                        None => self.announce(to.to_string()),
                    }
                }
                return None;
            }
            if token == end {
                return None;
            }
            if let Some(header) = &mut self.header {
                header.extend_from_slice(piece);
                return None;
            }
        }
        if let Some(pair) = self.think.iter().position(|&(open, _)| open == token) {
            self.pair = pair;
            self.think(true);
            return None;
        }
        if self.think.iter().any(|&(_, close)| close == token) {
            self.think(false);
            return None;
        }
        if self.cut == Some(token) && self.to == To::Reasoning {
            self.think(false);
        }
        if let Some([message, thinking, text, end]) = self.inkling {
            // The content token says what the message holds. The tokens
            // that open and close a message only frame it. A tool's name
            // stands between the first two.
            if token == thinking || token == text {
                self.header = None;
                self.think(token == thinking);
                return None;
            }
            if Some(token) == self.invoke {
                let name = self.header.take().unwrap_or_default();
                let name = String::from_utf8_lossy(&name);
                self.announce(name.trim().to_string());
                return None;
            }
            if token == message || token == end {
                self.header = (token == message).then(Vec::new);
                return None;
            }
            if let Some(header) = &mut self.header {
                header.extend_from_slice(piece);
                return None;
            }
        }
        let text = if self.fresh {
            piece.trim_ascii_start()
        } else {
            piece
        };
        if text.is_empty() {
            return None;
        }
        self.fresh = false;
        Some((text, self.to))
    }

    /// Whether the marks are more than a token each. Then [`spell`](Self::spell)
    /// takes the place of [`route`](Self::route).
    pub fn spells(&self) -> bool {
        self.spelled.is_some()
    }

    /// Adds the text of a token, `whole`, of which nothing may be shown if it is a
    /// control token. Returns the next text to show and what it belongs to.
    /// Text that may be the beginning of a mark comes with a later token.
    pub fn spell(&mut self, whole: &[u8], shown: bool) -> Option<(Vec<u8>, To)> {
        self.spelled.as_mut()?.push(whole, shown);
        self.sort(false);
        self.sorted.pop_front()
    }

    /// Whether the last token is held back, since it may be part of a mark.
    pub fn is_unsure(&self) -> bool {
        self.spelled.as_ref().is_some_and(Spelled::is_unsure)
    }

    /// Takes out of `waiting` what belongs to tokens that were held back, and that
    /// the last one showed to be no part of the answer.
    pub fn forget<T>(&self, waiting: &mut Vec<T>) {
        if let Some(spelled) = &self.spelled {
            spelled.forget(waiting);
        }
    }

    /// The text that was held back, one part after the other, when the model
    /// writes no more.
    pub fn rest(&mut self) -> Option<(Vec<u8>, To)> {
        // As after one more token, so that those held back count as before it.
        self.spelled.as_mut()?.push(&[], false);
        self.sort(true);
        self.sorted.pop_front()
    }

    /// Sorts what the marks tell so far, or all there is once the text `ends`.
    fn sort(&mut self, ends: bool) {
        while let Some(spelled) = &mut self.spelled {
            let next = match spelled.next() {
                None if ends => spelled.rest(),
                next => next,
            };
            let Some((text, reasoning)) = next else {
                break;
            };
            if text.is_empty() {
                self.think(reasoning);
                continue;
            }
            let text = match self.fresh {
                true => text.trim_ascii_start(),
                false => &text,
            };
            if text.is_empty() {
                continue;
            }
            self.fresh = false;
            match self.sorted.back_mut().filter(|(_, to)| *to == self.to) {
                Some((before, _)) => before.extend_from_slice(text),
                None => self.sorted.push_back((text.to_vec(), self.to)),
            }
        }
    }

    /// Starts a part of the output, reasoning or not.
    fn think(&mut self, reasoning: bool) {
        self.to = match reasoning {
            true => To::Reasoning,
            false => To::Answer,
        };
        self.closed |= !reasoning;
        self.fresh = true;
    }

    /// Starts a call of the tool `name`.
    fn announce(&mut self, name: String) {
        self.to = To::Call;
        self.calls += 1;
        self.called = name;
        self.fresh = true;
    }
}

/// Which of the pairs `think` is open at the end of `prompt`, as in DeepSeek
/// R1's prompts: the last of their tags in it is one that opens. A call that
/// began with `cut` ended it.
fn opens_thought(think: &[(u32, u32)], cut: Option<u32>, prompt: &[u32]) -> Option<usize> {
    let since = prompt.iter().rposition(|&token| Some(token) == cut);
    let since = &prompt[since.unwrap_or(0)..];
    let mut tags = since.iter().rev().filter_map(|&token| {
        let is_tag = |&(open, close): &(u32, u32)| token == open || token == close;
        think.iter().position(is_tag).map(|pair| (pair, token))
    });
    let (pair, token) = tags.next()?;
    (think[pair].0 == token).then_some(pair)
}

/// Whether `prompt` ends with reasoning that is over: with one of `closers`, and
/// nothing but white space and marks of the answer, `then`, after it. Those of
/// models that can think or not end that way when they are not to.
fn closes_thought(
    (closers, then): (&[u32], &[u32]),
    prompt: &[u32],
    tokenizer: &Tokenizer,
) -> bool {
    let is_blank = |token: u32| {
        let mut piece = Vec::new();
        tokenizer.append_piece(token, true, &mut piece);
        !piece.is_empty() && piece.trim_ascii().is_empty()
    };
    let mut last = prompt.iter().rev();
    let last = last.find(|&&token| !is_blank(token) && !then.contains(&token));
    last.is_some_and(|token| closers.contains(token))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// Routes `(token, text)` pairs and joins what comes out, as
    /// `(answer, reasoning)`.
    fn route(channels: &mut Channels, tokens: &[(u32, &str)]) -> (String, String) {
        let (mut answer, mut reasoning) = (String::new(), String::new());
        for &(token, text) in tokens {
            match channels.route(token, text.as_bytes()) {
                Some((text, To::Reasoning)) => {
                    reasoning.push_str(std::str::from_utf8(text).unwrap())
                }
                Some((text, To::Answer)) => answer.push_str(std::str::from_utf8(text).unwrap()),
                // A call is in neither.
                Some((_, To::Call)) | None => {}
            }
        }
        (answer, reasoning)
    }

    pub(in crate::generate) fn channels(
        think: Option<(u32, u32)>,
        harmony: Option<[u32; 4]>,
    ) -> Channels {
        Channels {
            think: think.into_iter().collect(),
            pair: 0,
            closed: false,
            cut: None,
            between: None,
            spelled: None,
            sorted: VecDeque::new(),
            gemma: None,
            naming: false,
            harmony,
            inkling: None,
            invoke: None,
            muse: None,
            constrain: Some(5),
            to: To::Answer,
            header: None,
            calls: 0,
            called: String::new(),
            fresh: false,
        }
    }

    #[test]
    fn a_grammar_leaves_reasoning_alone() {
        // The answer starts after the closing tag.
        let mut router = channels(Some((10, 11)), None);
        assert!(router.answering());
        assert_eq!(router.markers(), [10, 5]);
        router.route(10, b"<think>");
        assert!(!router.answering());
        router.route(20, b"plan");
        assert!(!router.answering());
        router.route(11, b"</think>");
        assert!(router.answering() && router.fresh);
        // It does not think twice, but a grammar can still have the tags.
        assert_eq!(router.markers(), [5]);
        assert!([10, 11].iter().all(|tag| router.around().contains(tag)));
        // Harmony's headers are free too, and so are its other channels.
        let mut router = channels(None, Some([1, 2, 3, 4]));
        assert!(router.answering());
        for (token, text) in [(2, "<|channel|>"), (20, "analysis"), (3, "<|message|>")] {
            router.route(token, text.as_bytes());
            assert!(!router.answering(), "{text}");
        }
        for (token, text) in [(21, "so"), (4, "<|end|>"), (1, "<|start|>"), (22, "final")] {
            router.route(token, text.as_bytes());
            assert!(!router.answering(), "{text}");
        }
        router.route(3, b"<|message|>");
        assert!(router.answering());
    }

    #[test]
    fn thoughts_between_think_tags_are_reasoning() {
        let mut router = channels(Some((10, 11)), None);
        let (answer, reasoning) = route(
            &mut router,
            &[
                (10, "<think>"),
                (20, "\nplan"),
                (21, " it"),
                (11, "</think>"),
                (22, "\n\n"),
                (23, "Done."),
            ],
        );
        assert_eq!((answer.as_str(), reasoning.as_str()), ("Done.", "plan it"));
        // Without tags, everything is answer, leading space included.
        let mut router = channels(Some((10, 11)), None);
        assert_eq!(route(&mut router, &[(20, " Hi")]).0, " Hi");
    }

    #[test]
    fn k2_horizon_has_a_pair_of_tags_for_each_effort() {
        let router = || {
            let mut router = channels(None, None);
            router.think = vec![(10, 11), (14, 15)];
            router.cut = Some(16);
            router
        };
        // It may close one with the tag of another.
        let mut other = router();
        let written = [
            (14, "<ifm|think_fast>"),
            (20, "\nplan"),
            (11, "</ifm|think>"),
            (21, "Done."),
        ];
        let (answer, reasoning) = route(&mut other, &written);
        assert_eq!((answer.as_str(), reasoning.as_str()), ("Done.", "plan"));
        assert_eq!(other.pair, 1);
        // It may begin its calls without closing any. Their tag is shown, since
        // calls are found by it.
        let written = [
            (10, "<ifm|think>"),
            (20, "plan"),
            (16, "<ifm|tool_calls>"),
            (21, "\n<ifm|tool_call>f"),
        ];
        let (answer, reasoning) = route(&mut router(), &written);
        assert_eq!(reasoning, "plan");
        assert_eq!(answer, "<ifm|tool_calls>\n<ifm|tool_call>f");
    }

    #[test]
    fn gemma_4_channels_are_reasoning() {
        let mut router = channels(None, None);
        router.gemma = Some((30, 31));
        let (answer, reasoning) = route(
            &mut router,
            &[
                (30, "<|channel>"),
                (20, "thought"),
                (21, "\nPlan"),
                (22, " it."),
                (31, "<channel|>"),
                (23, "Done."),
            ],
        );
        assert_eq!((answer.as_str(), reasoning.as_str()), ("Done.", "Plan it."));
        // A name line split over tokens, and an empty channel.
        let mut router = channels(None, None);
        router.gemma = Some((30, 31));
        let (answer, reasoning) = route(
            &mut router,
            &[
                (30, ""),
                (20, "thou"),
                (21, "ght"),
                (22, "\n"),
                (31, ""),
                (23, "Hi"),
            ],
        );
        assert_eq!((answer.as_str(), reasoning.as_str()), ("Hi", ""));
    }

    #[test]
    fn inkling_messages_split_reasoning_from_the_answer() {
        // Ids 40 to 43 stand for `<|message_model|>`, `<|content_thinking|>`,
        // `<|content_text|>` and `<|end_message|>`.
        let inkling = Some([40, 41, 42, 43]);
        let mut router = channels(None, None);
        router.inkling = inkling;
        let (answer, reasoning) = route(
            &mut router,
            &[
                (40, "<|message_model|>"),
                (41, "<|content_thinking|>"),
                (20, "Seven"),
                (21, " times six."),
                (43, "<|end_message|>"),
                (40, "<|message_model|>"),
                (42, "<|content_text|>"),
                (22, "\n42"),
                (23, "."),
                (43, "<|end_message|>"),
            ],
        );
        assert_eq!(
            (answer.as_str(), reasoning.as_str()),
            ("42.", "Seven times six.")
        );
        // With thinking off, the answer is the only message. Control tokens
        // reach the router without text.
        let mut router = channels(None, None);
        router.inkling = inkling;
        let (answer, reasoning) = route(
            &mut router,
            &[(40, ""), (42, ""), (20, "Hi"), (21, " there."), (43, "")],
        );
        assert_eq!((answer.as_str(), reasoning.as_str()), ("Hi there.", ""));
        // An empty thinking message leaves nothing behind.
        let mut router = channels(None, None);
        router.inkling = inkling;
        let (answer, reasoning) = route(
            &mut router,
            &[
                (40, ""),
                (41, ""),
                (43, ""),
                (40, ""),
                (42, ""),
                (20, "Hi"),
                (43, ""),
            ],
        );
        assert_eq!((answer.as_str(), reasoning.as_str()), ("Hi", ""));
    }

    /// A tokenizer of these texts. The first `plain` of them are no control
    /// tokens.
    fn tokenizer(pre: &str, texts: &[&str], plain: usize) -> Tokenizer {
        use crate::gguf::Gguf;
        use crate::gguf::testing::Builder;
        let tokens: Vec<&[u8]> = texts.iter().map(|text| text.as_bytes()).collect();
        let kind = |at| if at < plain { 1 } else { 3 };
        let kinds: Vec<i32> = (0..texts.len()).map(kind).collect();
        let mut builder = Builder::new();
        builder
            .string("tokenizer.ggml.model", "gpt2")
            .string("tokenizer.ggml.pre", pre)
            .strings("tokenizer.ggml.tokens", &tokens)
            .strings("tokenizer.ggml.merges", &[])
            .i32s("tokenizer.ggml.token_type", &kinds);
        Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).unwrap()
    }

    #[test]
    fn a_prompt_can_open_or_close_the_reasoning() {
        // The third is a line break in the letters of these vocabularies.
        let texts = ["a", "b", "\u{10a}", "<think>", "</think>", "<|im_end|>"];
        let tokenizer = tokenizer("qwen2", &texts, 3);
        let after = |prompt: &[u32]| Channels::new(&tokenizer, prompt, None, true);
        // The model may think first, also when it did in an earlier turn.
        for prompt in [&[0, 1][..], &[3, 0, 4, 2, 1, 5, 2], &[4, 1]] {
            let router = after(prompt);
            assert!(router.answering() && router.markers() == [3], "{prompt:?}");
        }
        assert!(after(&[0, 3, 2]).reasoning());
        // It is not to think after an empty thought.
        for prompt in [&[0, 3, 2, 4, 2][..], &[3, 4]] {
            let router = after(prompt);
            assert!(
                router.answering() && router.markers().is_empty(),
                "{prompt:?}"
            );
            assert!(router.around().contains(&3));
            // A line break more is not shown.
            assert_eq!(route(&mut after(prompt), &[(2, "\n"), (0, "a")]).0, "a");
        }
    }

    /// The marks of a template: around the reasoning, before the answer and after
    /// it.
    fn marks([open, close, then, end]: [&str; 4]) -> Marks {
        Marks {
            open: open.to_string(),
            close: close.to_string(),
            then: then.to_string(),
            answer: then.to_string(),
            end: end.to_string(),
            between: format!("{close}{then}"),
            call: String::new(),
        }
    }

    #[test]
    fn a_template_s_marks_may_be_a_token_each() {
        let texts = [
            "a", "b", "\u{10a}", "[THINK]", "[/THINK]", "<|text|>", "</s>",
        ];
        let tokenizer = tokenizer("qwen2", &texts, 3);
        let mistral = marks(["[THINK]", "[/THINK]", "", "</s>"]);
        let after = |marks: &Marks, prompt: &[u32]| {
            let router = Channels::new(&tokenizer, prompt, Some(marks), true);
            assert!(!router.spells() && router.marks().next().is_none());
            router
        };
        let written = [(3, ""), (0, "a"), (2, "\n"), (4, ""), (2, "\n"), (1, "b")];
        let mut router = after(&mistral, &[0]);
        assert_eq!(router.markers(), [3]);
        assert_eq!(router.closing(&tokenizer), [4]);
        let (answer, reasoning) = route(&mut router, &written);
        assert_eq!((answer.as_str(), reasoning.as_str()), ("b", "a\n"));
        // Nobody knows them without the template.
        let mut router = Channels::new(&tokenizer, &[0], None, true);
        assert_eq!(route(&mut router, &written).1, "");
        // One that begins the answer with a mark as well, which ends the thought
        // that a prompt is to have none of.
        let cohere = marks(["[THINK]", "[/THINK]", "<|text|>", "<|text|></s>"]);
        assert_eq!(after(&cohere, &[0, 3]).closing(&tokenizer), [4, 5]);
        assert!(after(&cohere, &[0, 3]).reasoning());
        for prompt in [&[0, 3, 4][..], &[3, 2, 4, 5], &[3, 4, 5, 2]] {
            assert!(after(&cohere, prompt).markers().is_empty(), "{prompt:?}");
        }
        assert_eq!(after(&cohere, &[3, 4, 5, 0]).markers(), [3]);
        // A call that ends the reasoning by itself, also in an earlier turn.
        let mut apertus = mistral;
        apertus.call = "<|text|>".to_string();
        let mut router = after(&apertus, &[0, 3]);
        assert_eq!(
            route(&mut router, &[(0, "a"), (5, "<|text|>"), (1, "b")]).0,
            "<|text|>b"
        );
        assert!(after(&apertus, &[3, 0, 5, 1]).answering());
    }

    #[test]
    fn a_template_s_marks_may_have_words() {
        let texts = [
            "t",
            "s",
            "a",
            "b",
            "<|open|>",
            "<|close|>",
            "<|sep|>",
            "<|end|>",
        ];
        let tokenizer = tokenizer("qwen2", &texts, 4);
        let mut kimi = marks([
            "<|open|>t<|sep|>",
            "<|close|>",
            "t<|sep|><|open|>s<|sep|>",
            "<|close|>s<|sep|><|end|>",
        ]);
        kimi.answer = "<|open|>s<|sep|>".to_string();
        let mut router = Channels::new(&tokenizer, &[2], Some(&kimi), true);
        assert!(router.spells() && router.answering());
        assert!(router.next_of_mark(&tokenizer) == [4, 4] && router.around().contains(&5));
        assert_eq!(router.closing(&tokenizer), [5, 0, 6, 4, 1, 6]);
        let said = |router: &mut Channels, tokens: &[u32]| {
            let mut said = Vec::new();
            for &token in tokens {
                let whole = tokenizer.token_text(token);
                said.extend(router.spell(whole, !tokenizer.is_control(token)));
            }
            let text = |(text, to)| (String::from_utf8(text).unwrap(), to);
            let said: Vec<(String, To)> = said.into_iter().map(text).collect();
            (said, router.answering(), router.reasoning())
        };
        let part = |text: &str, to| vec![(text.to_string(), to)];
        for (tokens, expected) in [
            (&[4, 0][..], (vec![], false, false)),
            (&[6], (vec![], false, true)),
            (&[2], (part("a", To::Reasoning), false, true)),
            (&[5, 0, 6, 4, 1], (vec![], false, false)),
            (&[6], (vec![], true, false)),
            (&[3], (part("b", To::Answer), true, false)),
        ] {
            assert_eq!(said(&mut router, tokens), expected, "{tokens:?}");
            // Each mark goes on as it has to.
            let next = match tokens {
                [4, 0] => vec![6],
                [5, 0, 6, 4, 1] => vec![6],
                _ => vec![],
            };
            assert_eq!(router.next_of_mark(&tokenizer), next, "{tokens:?}");
            assert_eq!(router.is_marking(), !next.is_empty());
        }
        // What stands after the answer is no part of it.
        assert_eq!(said(&mut router, &[5, 1, 6]).0, vec![]);
        assert_eq!(router.rest(), None);
    }

    #[test]
    fn inkling_markers_are_found_by_their_text() {
        let texts = [
            "a",
            "<|message_model|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|end_message|>",
        ];
        let tokenizer = tokenizer("inkling2", &texts, 1);
        // The parts of a message that a prompt ends in count as well.
        let after = |prompt: &[u32]| Channels::new(&tokenizer, prompt, None, true);
        assert!(after(&[1, 2, 0]).reasoning() && after(&[1, 3, 0]).answering());
        assert!(after(&[1, 2, 0, 4]).answering() && !after(&[1, 2, 0, 4, 1]).answering());
        assert_eq!(after(&[1, 3, 4, 1, 0]).calling(false), Some("a"));
        // An empty header may become any, but for a model that has to call.
        assert_eq!(after(&[1]).calling(false), None);
        assert_eq!(after(&[1]).calling(true), Some(""));
        assert_eq!(after(&[1, 3, 0]).calling(true), None);

        let router = Channels::new(&tokenizer, &[], None, true);
        assert_eq!(router.inkling, Some([1, 2, 3, 4]));
        assert!(router.think.is_empty() && router.gemma.is_none() && router.harmony.is_none());
        // A router that is off finds no markers.
        assert_eq!(Channels::new(&tokenizer, &[], None, false).inkling, None);
    }

    #[test]
    fn muse_says_whom_each_message_is_for() {
        let muse = |tokens: &[(u32, &str)]| {
            let mut router = channels(None, None);
            router.muse = Some([50, 51, 52]);
            let written = route(&mut router, tokens);
            (written, router)
        };
        let ((answer, reasoning), router) = muse(&[
            (50, ""),
            (20, "assistant"),
            (21, " to"),
            (22, "=self"),
            (51, ""),
            (23, "Seven"),
            (24, " times six."),
            (52, ""),
            (50, ""),
            (20, "assistant"),
            (21, " to"),
            (25, "=user"),
            (51, ""),
            (26, "\n42"),
        ]);
        assert_eq!((&answer[..], &reasoning[..]), ("42", "Seven times six."));
        assert!(router.answering() && router.calls == 0);
        // What it says while it goes on working is for the user as well, and
        // so is a message for nobody in particular.
        for to in [" to=commentary", ""] {
            let ((answer, _), _) = muse(&[(50, ""), (27, to), (51, ""), (28, "Hi.")]);
            assert_eq!(answer, "Hi.");
        }
        let (_, router) = muse(&[(50, ""), (27, "assistant to=get.weather"), (51, "")]);
        assert_eq!((router.calls, &router.called[..]), (1, "get.weather"));
        // The name of a tool shows once it can be no other.
        for (header, name) in [
            ("assistant", None),
            ("assistant to=", None),
            ("assistant to=comment", None),
            ("assistant to=user", None),
            ("assistant to=user_of", Some("user_of")),
            ("assistant to=ge", Some("ge")),
        ] {
            let (_, router) = muse(&[(50, ""), (27, header)]);
            assert_eq!(router.calling(false), name, "{header}");
            assert!(!router.answering() && !router.reasoning());
        }
        let (_, router) = muse(&[(50, ""), (27, "assistant to=")]);
        assert_eq!(router.calling(true), Some(""));
    }

    #[test]
    fn a_prompt_can_open_the_reasoning() {
        let think = [(10, 11)];
        assert_eq!(opens_thought(&think, None, &[1, 10, 12]), Some(0));
        assert_eq!(opens_thought(&think, None, &[1, 10, 12, 11]), None);
        assert_eq!(opens_thought(&think, None, &[10, 11, 10]), Some(0));
        assert_eq!(opens_thought(&think, None, &[1, 2]), None);
        assert_eq!(opens_thought(&[], None, &[10]), None);
        // One of several pairs.
        let think = [(10, 11), (14, 15)];
        assert_eq!(opens_thought(&think, None, &[10, 11, 14, 9]), Some(1));
        assert_eq!(opens_thought(&think, None, &[14, 9, 15]), None);
        assert_eq!(opens_thought(&think, None, &[14, 11]), None);
    }

    /// gpt-oss names the format of a call's arguments behind `<|constrain|>`, sometimes
    /// without a space before it.
    #[test]
    fn a_calls_name_ends_before_its_format() {
        for (to, called) in [
            ("commentary to=functions.write_file ", "write_file"),
            ("commentary to=functions.write_file", "write_file"),
            ("commentary to=functions.get.weather", "get.weather"),
        ] {
            let mut router = channels(None, Some([1, 2, 3, 4]));
            let header = [(1, ""), (20, "assistant"), (2, ""), (21, to), (5, "")];
            route(&mut router, &header);
            let (answer, reasoning) = route(&mut router, &[(22, "json"), (3, ""), (23, "{}")]);
            assert_eq!((router.calls, &router.called[..]), (1, called), "{to:?}");
            assert_eq!((answer, reasoning), (String::new(), String::new()));
        }
    }

    #[test]
    fn harmony_channels_split_reasoning_from_the_answer() {
        let mut router = channels(None, Some([1, 2, 3, 4]));
        let (answer, reasoning) = route(
            &mut router,
            &[
                (2, ""),
                (20, "analysis"),
                (3, ""),
                (21, "Think"),
                (22, " more."),
                (4, ""),
                (1, ""),
                (23, "assistant"),
                (2, ""),
                (24, "commentary to=functions.f "),
                (5, ""),
                (25, "json"),
                (3, ""),
                (26, "{}"),
                (4, ""),
                (1, ""),
                (23, "assistant"),
                (2, ""),
                (27, "final"),
                (3, ""),
                (28, "Hello"),
            ],
        );
        assert_eq!(answer, "Hello");
        assert_eq!(reasoning, "Think more.");
        assert_eq!((router.calls, &router.called[..]), (1, "f"));
    }
}
