//! Tells a model's reasoning from its answer.

use crate::tokenizer::Tokenizer;

/// What a piece of output belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum To {
    Answer,
    Reasoning,
    /// A tool call that a header announced.
    Call,
}

/// Follows which part of its output a model is writing: its reasoning or
/// its answer. Four conventions are known.
///
/// - `<think>` and `</think>` around the reasoning (Qwen3, DeepSeek R1).
///   A prompt may open the reasoning itself, and then the model starts
///   inside it.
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
pub(super) struct Channels {
    /// `<think>` and `</think>`.
    think: Option<(u32, u32)>,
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
    /// Harmony's `<|constrain|>`, which can sit in a header.
    constrain: Option<u32>,
    /// What the text now belongs to.
    to: To,
    /// The header being read, in Harmony and Inkling. Each channel in it
    /// starts a line.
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
    /// starts inside its reasoning. A disabled router passes all text on
    /// as answer.
    pub fn new(tokenizer: &Tokenizer, prompt: &[u32], enabled: bool) -> Channels {
        let find = |text: &str| tokenizer.find(text.as_bytes()).filter(|_| enabled);
        let think = find("<think>").zip(find("</think>"));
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
        // A prompt that ends inside a header leaves the model to finish it.
        let in_header = |start: u32, end: u32| {
            let last = |id: u32| prompt.iter().rposition(|&token| token == id);
            last(start).is_some_and(|start| last(end).is_none_or(|end| end < start))
        };
        let in_header = harmony.is_some_and(|[start, _, message, _]| in_header(start, message));
        let to = match opens_thought(think, prompt) {
            true => To::Reasoning,
            false => To::Answer,
        };
        Channels {
            think,
            gemma,
            naming: false,
            harmony,
            inkling,
            invoke: find("<|content_invoke_tool_json|>"),
            constrain: find("<|constrain|>"),
            to,
            header: in_header.then(Vec::new),
            calls: 0,
            called: String::new(),
            fresh: false,
        }
    }

    /// Whether the next token is part of the answer, rather than reasoning
    /// or a header.
    pub fn answering(&self) -> bool {
        self.to != To::Reasoning && self.header.is_none() && !self.naming
    }

    /// Whether the next token is part of the reasoning itself.
    pub fn reasoning(&self) -> bool {
        self.to == To::Reasoning && self.header.is_none() && !self.naming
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
        match (self.gemma, self.think) {
            (Some((_, close)), _) => vec![close],
            // On a line of its own, as models are trained to write it.
            (None, Some((_, close))) => [text("\n"), vec![close], text("\n\n")].concat(),
            (None, None) => Vec::new(),
        }
    }

    /// The tokens that may come before an answer, such as the one that opens
    /// the reasoning.
    pub fn markers(&self) -> Vec<u32> {
        let mut markers = Vec::new();
        markers.extend(self.think.map(|(open, _)| open));
        markers.extend(self.gemma.map(|(open, _)| open));
        markers.extend(self.harmony.into_iter().flatten());
        markers.extend(self.inkling.into_iter().flatten());
        markers.extend(self.constrain);
        markers
    }

    /// The tokens that stand around the reasoning.
    pub fn around(&self) -> Vec<u32> {
        let mut around = self.markers();
        around.extend(self.think.map(|(_, close)| close));
        around.extend(self.gemma.map(|(_, close)| close));
        around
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
            if token == end || Some(token) == self.constrain {
                return None;
            }
            if let Some(header) = &mut self.header {
                header.extend_from_slice(piece);
                return None;
            }
        }
        if let Some((open, close)) = self.think {
            if token == open || token == close {
                self.think(token == open);
                return None;
            }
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

    /// Starts a part of the output, reasoning or not.
    fn think(&mut self, reasoning: bool) {
        self.to = match reasoning {
            true => To::Reasoning,
            false => To::Answer,
        };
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

/// True when `prompt` ends inside a `<think>` block, as DeepSeek R1's
/// prompts do: its last `<think>` is not closed.
fn opens_thought(think: Option<(u32, u32)>, prompt: &[u32]) -> bool {
    think.is_some_and(|(open, close)| {
        let last = |id: u32| prompt.iter().rposition(|&token| token == id);
        last(open).is_some_and(|opened| last(close).is_none_or(|closed| closed < opened))
    })
}

#[cfg(test)]
mod tests {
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

    fn channels(think: Option<(u32, u32)>, harmony: Option<[u32; 4]>) -> Channels {
        Channels {
            think,
            gemma: None,
            naming: false,
            harmony,
            inkling: None,
            invoke: None,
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

    #[test]
    fn inkling_markers_are_found_by_their_text() {
        use crate::gguf::Gguf;
        use crate::gguf::testing::Builder;
        let texts = [
            "a",
            "<|message_model|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|end_message|>",
        ];
        let tokens: Vec<&[u8]> = texts.iter().map(|text| text.as_bytes()).collect();
        let mut builder = Builder::new();
        builder
            .string("tokenizer.ggml.model", "gpt2")
            .string("tokenizer.ggml.pre", "inkling2")
            .strings("tokenizer.ggml.tokens", &tokens)
            .strings("tokenizer.ggml.merges", &[])
            .i32s("tokenizer.ggml.token_type", &[1, 3, 3, 3, 3]);
        let tokenizer = Tokenizer::from_gguf(&Gguf::from_bytes(builder.build()).unwrap()).unwrap();
        let router = Channels::new(&tokenizer, &[], true);
        assert_eq!(router.inkling, Some([1, 2, 3, 4]));
        assert!(router.think.is_none() && router.gemma.is_none() && router.harmony.is_none());
        // A router that is off finds no markers.
        assert_eq!(Channels::new(&tokenizer, &[], false).inkling, None);
    }

    #[test]
    fn a_prompt_can_open_the_reasoning() {
        let think = Some((10, 11));
        assert!(opens_thought(think, &[1, 10, 12]));
        assert!(!opens_thought(think, &[1, 10, 12, 11]));
        assert!(opens_thought(think, &[10, 11, 10]));
        assert!(!opens_thought(think, &[1, 2]));
        assert!(!opens_thought(None, &[10]));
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
