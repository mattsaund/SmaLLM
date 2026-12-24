//! What stands around the reasoning in an answer.
//!
//! Most models think between `<think>` and `</think>`. Others have marks of
//! their own, and in some a word between two marks tells the reasoning from the
//! answer. A template writes them all when it is given an answer with its
//! reasoning, so they are read off that.

/// The marks around what a model thinks, as text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Marks {
    /// What comes before the reasoning: `<think>`, or `<|open|>think<|sep|>`
    /// (Kimi K3).
    pub open: String,
    /// The first mark after it, which ends it: `</think>`, or `<|close|>`.
    pub close: String,
    /// What follows that one before the answer: nothing as a rule, `<response>`
    /// (Granite 3.3), or `think<|sep|><|open|>response<|sep|>`.
    pub then: String,
    /// What begins an answer without reasoning, out of `then`:
    /// `<|open|>response<|sep|>`.
    pub answer: String,
    /// What comes after the answer: `</response>`.
    pub end: String,
    /// All that stands between the reasoning and the answer, line breaks too.
    pub between: String,
    /// The mark of a call that ends the reasoning by itself, where the template
    /// does not write `close` before it: `<|tools_prefix|>` (Apertus).
    pub call: String,
}

impl Marks {
    /// Reads the marks off `text`, what a template wrote for an answer
    /// `answer` with the reasoning `thought`. A call may be there instead of the
    /// answer. Nothing, if no marks tell the two apart.
    pub(super) fn learn(text: &str, thought: &str, answer: &str) -> Option<Marks> {
        let at = text.find(thought)?;
        let after = at + thought.len();
        let said = text[after..].find(answer).map(|said| after + said);
        let between = &text[after..said.unwrap_or(text.len())];
        // From the last mark before the reasoning on, as far back as it takes for
        // the answer to begin another way.
        let before = text[..at].trim_end();
        let mut open = None;
        for (start, piece) in pieces(before).into_iter().rev().take(5) {
            let is_last = start + piece.len() == before.len();
            match is_mark(piece) {
                true if !text[..after + between.len()]
                    .trim_end()
                    .ends_with(&before[start..]) =>
                {
                    open = Some(&before[start..]);
                    break;
                }
                // Words before the reasoning are no mark.
                false if is_last => return None,
                _ => {}
            }
        }
        let open = open?;
        let (_, close) = pieces(between.trim()).into_iter().next()?;
        if !is_mark(close) {
            return None;
        }
        // Only the first mark is the reasoning's where a call follows.
        let (then, end, between) = match said {
            Some(said) => {
                let then = between.trim()[close.len()..].trim();
                (then, text[said + answer.len()..].trim(), between)
            }
            None => ("", "", close),
        };
        Some(Marks {
            open: open.to_string(),
            close: close.to_string(),
            then: then.to_string(),
            answer: beginning(open, then).to_string(),
            end: end.to_string(),
            between: between.to_string(),
            call: String::new(),
        })
    }

    /// Notes what a template writes between the reasoning `thought` and a call that
    /// follows it in `text`.
    pub(super) fn look_at_call(&mut self, text: &str, thought: &str) {
        let after = text.split_once(thought).map_or("", |(_, after)| after);
        let first = pieces(after.trim_start()).first().map(|&(_, piece)| piece);
        let call = first.filter(|piece| is_mark(piece) && *piece != self.close);
        self.call = call.unwrap_or_default().to_string();
    }

    /// The marks of a template that writes no reasoning, but takes it out of
    /// earlier answers or tells the model about the marks in words.
    pub(super) fn mentioned(source: &str) -> Option<Marks> {
        let known = [
            ("<think>", "</think>"),
            ("[THINK]", "[/THINK]"),
            // Apriel 1.5 thinks from the start.
            ("", "[BEGIN FINAL RESPONSE]"),
        ];
        let (open, close) = known
            .into_iter()
            .find(|(_, close)| source.contains(close))?;
        // The answer may have a pair of its own (Granite 3.3, Hunyuan).
        let answers = [
            ("<response>", "</response>"),
            ("<answer>", "</answer>"),
            ("", "[END FINAL RESPONSE]"),
        ];
        let answer = answers.into_iter().find(|(_, end)| source.contains(end));
        let (then, end) = answer.unwrap_or_default();
        let between = match (open, answer) {
            // On a line of its own, as most models are trained to write it.
            ("<think>", None) => format!("\n{close}\n\n"),
            _ => format!("{close}{then}"),
        };
        Some(Marks {
            open: open.to_string(),
            close: close.to_string(),
            then: then.to_string(),
            answer: then.to_string(),
            end: end.to_string(),
            between,
            call: String::new(),
        })
    }
}

/// What begins an answer without reasoning, where one with it has `then` after
/// the reasoning that `open` began. It is a mark of the same kind as `open`, or the
/// last one.
fn beginning<'t>(open: &str, then: &'t str) -> &'t str {
    let marks = pieces(then);
    let same = pieces(open).first().map(|&(_, first)| first);
    let like = marks.iter().rev().find(|(_, piece)| Some(*piece) == same);
    let last = marks.last().filter(|(_, piece)| is_mark(piece));
    like.or(last).map_or("", |&(start, _)| &then[start..])
}

/// Cuts `text` into marks and what is between them, each with where it begins.
pub fn pieces(text: &str) -> Vec<(usize, &str)> {
    let mut pieces = Vec::new();
    let (mut start, mut at) = (0, 0);
    while let Some(next) = text[at..].find(['<', '[']) {
        at += next;
        match mark(&text[at..]) {
            Some(mark) => {
                if start < at {
                    pieces.push((start, &text[start..at]));
                }
                pieces.push((at, mark));
                at += mark.len();
                start = at;
            }
            None => at += 1,
        }
    }
    if start < text.len() {
        pieces.push((start, &text[start..]));
    }
    pieces
}

/// The mark that `text` begins with: `<|sep|>`, `</think>`, or `[/THINK]`.
fn mark(text: &str) -> Option<&str> {
    let end = text.find(['>', ']', '\n']).map(|end| end + 1)?;
    let inner = text.get(1..end - 1)?;
    let is_mark = match (text.as_bytes()[0], text.as_bytes()[end - 1]) {
        (b'<', b'>') => !inner.contains('<') && !inner.starts_with(' '),
        (b'[', b']') => {
            let is_part = |byte: u8| byte.is_ascii_uppercase() || b"/_ ".contains(&byte);
            inner.bytes().all(is_part)
        }
        _ => false,
    };
    (is_mark && !inner.is_empty()).then(|| &text[..end])
}

/// Whether a piece of a text is a mark.
pub fn is_mark(piece: &str) -> bool {
    mark(piece).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is learned from an answer with `around` its reasoning.
    fn learn(before: &str, between: &str, after: &str) -> Option<Marks> {
        let text = format!("<|user|>Why?<|end|>\n{before}so it is{between}Because.{after}");
        Marks::learn(&text, "so it is", "Because.")
    }

    #[test]
    fn marks_are_read_off_an_answer() {
        for (around, expected) in [
            // Qwen 3, Mistral and Cohere.
            (
                ["<|bot|>\n<think>\n", "\n</think>\n\n", "<|end|>\n"],
                ["<think>", "</think>", "", ""],
            ),
            (
                ["[INST][THINK]", "[/THINK]", "</s>"],
                ["[THINK]", "[/THINK]", "", ""],
            ),
            (
                [
                    "<|bot|><|START_THINKING|>",
                    "<|END_THINKING|><|START_TEXT|>",
                    "<|END_TEXT|>",
                ],
                [
                    "<|START_THINKING|>",
                    "<|END_THINKING|>",
                    "<|START_TEXT|>",
                    "<|START_TEXT|>",
                ],
            ),
            // A word between two marks tells them apart: Kimi K3 and gpt-oss.
            (
                [
                    "<|open|>message role=\"bot\"<|sep|><|open|>think<|sep|>",
                    "<|close|>think<|sep|><|open|>response<|sep|>",
                    "<|close|>response<|sep|>",
                ],
                [
                    "<|open|>think<|sep|>",
                    "<|close|>",
                    "think<|sep|><|open|>response<|sep|>",
                    "<|open|>response<|sep|>",
                ],
            ),
            (
                [
                    "<|start|>assistant<|channel|>analysis<|message|>",
                    "<|end|><|start|>assistant<|channel|>final<|message|>",
                    "<|return|>",
                ],
                [
                    "<|channel|>analysis<|message|>",
                    "<|end|>",
                    "<|start|>assistant<|channel|>final<|message|>",
                    "<|channel|>final<|message|>",
                ],
            ),
            // Solar begins the answer with a message of its own.
            (
                [
                    "<|begin|>assistant<|think|>",
                    "<|end|><|begin|>assistant<|content|>",
                    "<|end|>",
                ],
                [
                    "<|think|>",
                    "<|end|>",
                    "<|begin|>assistant<|content|>",
                    "<|content|>",
                ],
            ),
            // Apriel thinks from the start, so the mark before it is the turn's.
            (
                ["<|bot|>\n", "\n[BEGIN FINAL RESPONSE]\n", "\n<|end|>\n"],
                ["<|bot|>", "[BEGIN FINAL RESPONSE]", "", ""],
            ),
        ] {
            let marks = learn(around[0], around[1], around[2]).unwrap();
            let learned = [&marks.open, &marks.close, &marks.then, &marks.answer];
            assert_eq!(learned, expected);
            assert_eq!(marks.end, around[2].trim());
            assert_eq!(marks.between, around[1]);
        }
        // Without marks nothing is learned: words before, none after, or the same.
        assert_eq!(learn("<|bot|>assistant\n", "<asr>", ""), None);
        assert_eq!(learn("<|bot|><think>", "\n\n", ""), None);
        assert_eq!(Marks::learn("Because.", "so it is", "Because."), None);
        let none_before = "so it is</think>Because.";
        assert_eq!(Marks::learn(none_before, "so it is", "Because."), None);
        // A call follows the reasoning (Command R7B).
        let called = "<|bot|><|THINK|>so it is<|/THINK|><|ACTION|>[{}]<|/ACTION|>";
        let marks = Marks::learn(called, "so it is", "Because.").unwrap();
        assert_eq!([&marks.open, &marks.close], ["<|THINK|>", "<|/THINK|>"]);
        assert_eq!([&marks.then, &marks.answer, &marks.end], [""; 3]);
        assert_eq!(marks.between, "<|/THINK|>");
    }

    #[test]
    fn a_template_may_only_speak_of_the_marks() {
        let old = "{{ content.split('</think>')[-1] }}";
        let marks = Marks::mentioned(old).unwrap();
        assert_eq!([&marks.open, &marks.close], ["<think>", "</think>"]);
        assert_eq!([&marks.then, &marks.end], ["", ""]);
        let granite = "Write your thoughts between <think></think> and your response between \
                       <response></response>.";
        let marks = Marks::mentioned(granite).unwrap();
        assert_eq!([&marks.then, &marks.answer], ["<response>"; 2]);
        assert_eq!(marks.end, "</response>");
        let mistral = "Your thoughts go here: [THINK]a draft[/THINK]";
        let marks = Marks::mentioned(mistral).unwrap();
        assert_eq!([&marks.open, &marks.close], ["[THINK]", "[/THINK]"]);
        let apriel = "[BEGIN FINAL RESPONSE] ... [END FINAL RESPONSE]";
        let marks = Marks::mentioned(apriel).unwrap();
        assert_eq!([&marks.open, &marks.then], [""; 2]);
        assert_eq!(marks.end, "[END FINAL RESPONSE]");
        assert_eq!(Marks::mentioned("{{ content }}"), None);
    }

    #[test]
    fn a_text_is_cut_at_its_marks() {
        let cut =
            |text| -> Vec<&str> { pieces(text).into_iter().map(|(_, piece)| piece).collect() };
        assert_eq!(cut("<|a|>b c<d>"), ["<|a|>", "b c", "<d>"]);
        assert_eq!(cut("a < b, [1, 2] <c"), ["a < b, [1, 2] <c"]);
        assert_eq!(cut("[A][/B_C] [d]"), ["[A]", "[/B_C]", " [d]"]);
        assert_eq!(cut("<a\n>"), ["<a\n>"]);
        assert!(cut("").is_empty());
    }
}
