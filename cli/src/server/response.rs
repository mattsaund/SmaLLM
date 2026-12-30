//! Builds completion responses.

use smallm::Tokenizer;
use smallm::chat::ToolCall;
use smallm::generate::{Choice, Finish, Stats};
use smallm::json::Json;

use smallm::request::{CallNews, Kind, calls_json};

use super::http::InJob;

/// What was generated, as far as a response reports it.
#[derive(Clone, Default)]
pub struct Answer {
    pub text: String,
    pub reasoning: String,
    /// The tokens of the text, when the request asks how likely they were.
    pub tokens: Option<Vec<Scored>>,
    /// The tools the model calls.
    pub calls: Vec<ToolCall>,
}

/// A token, and how likely the model found it. The first token of a prompt
/// has nothing it could be likely after.
#[derive(Clone)]
pub struct Scored {
    pub token: u32,
    pub choice: Option<Choice>,
}

impl From<&Choice> for Scored {
    fn from(choice: &Choice) -> Scored {
        Scored {
            token: choice.token,
            choice: Some(choice.clone()),
        }
    }
}

/// The fields every response of one request shares.
pub struct Envelope<'a> {
    pub id: &'a str,
    pub created: u64,
    pub model: &'a str,
    pub kind: Kind,
    pub tokenizer: &'a Tokenizer,
    /// Whether the probabilities are those after the sampling steps.
    pub drawn: bool,
    /// What the job says that the request is one of.
    pub job: Option<&'a InJob>,
}

impl Envelope<'_> {
    fn base(&self, object: &str) -> Vec<(String, Json)> {
        vec![
            ("id".to_string(), Json::string(self.id)),
            ("object".to_string(), Json::string(object)),
            ("created".to_string(), Json::Number(self.created as f64)),
            ("model".to_string(), Json::string(self.model)),
        ]
    }

    /// A whole, unstreamed response, with `each` answers to each prompt.
    pub fn complete(&self, answers: &[(Answer, Stats)], each: usize) -> Json {
        let object = match self.kind {
            Kind::Chat => "chat.completion",
            Kind::Text => "text_completion",
        };
        let choices = answers.iter().enumerate();
        let choices = choices.map(|(index, (answer, stats))| self.choice(index, answer, stats));
        let choices = Json::Array(choices.collect());
        let mut members = self.base(object);
        members.push(("choices".to_string(), choices));
        let all: Vec<&Stats> = answers.iter().map(|(_, stats)| stats).collect();
        members.push(("usage".to_string(), usage(&all, each)));
        members.extend(all.first().map(|s| ("timings".to_string(), timings(s))));
        Json::Object(members)
    }

    /// One answer of a whole response.
    fn choice(&self, index: usize, answer: &Answer, stats: &Stats) -> Json {
        let text = ("text", Json::string(&answer.text));
        let body = match self.kind {
            Kind::Chat => {
                // Calls without words have no content.
                let content = match answer.text.trim().is_empty() && !answer.calls.is_empty() {
                    true => Json::Null,
                    false => Json::string(&answer.text),
                };
                let mut message = vec![
                    ("role".to_string(), Json::string("assistant")),
                    ("content".to_string(), content),
                ];
                // The field llama.cpp and DeepSeek's API use.
                if !answer.reasoning.is_empty() {
                    let reasoning = Json::string(&answer.reasoning);
                    message.push(("reasoning_content".to_string(), reasoning));
                }
                if !answer.calls.is_empty() {
                    message.push(("tool_calls".to_string(), calls_json(&answer.calls)));
                }
                ("message", Json::Object(message))
            }
            Kind::Text => text,
        };
        let logprobs = match &answer.tokens {
            Some(tokens) => self.logprobs(tokens, 0),
            None => Json::Null,
        };
        Json::object([
            ("index", Json::Number(index as f64)),
            body,
            ("logprobs", logprobs),
            ("finish_reason", Json::string(finish_reason(stats.finish))),
        ])
    }

    /// One event of a streamed response. `logprobs` is what
    /// [`logprobs`](Self::logprobs) makes of its tokens.
    pub fn chunk(
        &self,
        index: usize,
        role: Option<&str>,
        text: Option<&str>,
        logprobs: Option<Json>,
        finish: Option<&str>,
    ) -> Json {
        let (object, body) = match self.kind {
            Kind::Chat => {
                let mut delta = Vec::new();
                if let Some(role) = role {
                    delta.push(("role".to_string(), Json::string(role)));
                }
                if let Some(text) = text {
                    delta.push(("content".to_string(), Json::string(text)));
                }
                ("chat.completion.chunk", ("delta", Json::Object(delta)))
            }
            Kind::Text => {
                let text = Json::string(text.unwrap_or_default());
                ("text_completion", ("text", text))
            }
        };
        let mut choice = vec![("index", Json::Number(index as f64)), body];
        choice.extend(logprobs.map(|logprobs| ("logprobs", logprobs)));
        choice.push(("finish_reason", finish.map_or(Json::Null, Json::string)));
        let choice = choice
            .into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect();
        let mut members = self.base(object);
        let choices = Json::Array(vec![Json::Object(choice)]);
        members.push(("choices".to_string(), choices));
        Json::Object(members)
    }

    /// How likely the model found `tokens`, in the endpoint's shape. A plain
    /// completion also says where in the text each begins, counted in
    /// characters from `offset`.
    pub fn logprobs(&self, tokens: &[Scored], offset: usize) -> Json {
        let number = |value: f32| Json::Number(f64::from(value));
        match self.kind {
            Kind::Chat => {
                let content = probabilities(self.tokenizer, tokens, self.drawn);
                Json::object([("content", content)])
            }
            Kind::Text => {
                let text = |token: u32| {
                    let mut bytes = Vec::new();
                    self.tokenizer.append_piece(token, true, &mut bytes);
                    String::from_utf8_lossy(&bytes).into_owned()
                };
                let (mut texts, mut offsets) = (Vec::new(), Vec::new());
                let (mut values, mut tops) = (Vec::new(), Vec::new());
                let mut offset = offset;
                for scored in tokens {
                    let piece = text(scored.token);
                    offsets.push(Json::Number(offset as f64));
                    offset += piece.chars().count();
                    texts.push(Json::string(piece));
                    // Nothing comes before the first token of a prompt.
                    let Some(choice) = &scored.choice else {
                        values.push(Json::Null);
                        tops.push(Json::Null);
                        continue;
                    };
                    values.push(number(choice.log_probability));
                    let top = choice.top.iter();
                    let top = top.map(|&(token, value)| (text(token), number(value)));
                    tops.push(Json::Object(top.collect()));
                }
                Json::object([
                    ("tokens", Json::Array(texts)),
                    ("token_logprobs", Json::Array(values)),
                    ("top_logprobs", Json::Array(tops)),
                    ("text_offset", Json::Array(offsets)),
                ])
            }
        }
    }

    /// One event of a streamed chat answer that carries what is new of its
    /// tool calls: for the first part of one its id and name as well.
    pub fn calls_chunk(&self, index: usize, news: &[CallNews<'_>]) -> Json {
        let calls = news.iter().map(|news| {
            let number = ("index", Json::Number(news.index as f64));
            let arguments = ("arguments", Json::string(news.arguments));
            match news.first {
                true => Json::object([
                    number,
                    ("id", Json::string(&news.call.id)),
                    ("type", Json::string("function")),
                    (
                        "function",
                        Json::object([("name", Json::string(&news.call.name)), arguments]),
                    ),
                ]),
                false => Json::object([number, ("function", Json::object([arguments]))]),
            }
        });
        let delta = Json::object([("tool_calls", Json::Array(calls.collect()))]);
        let choice = Json::object([
            ("index", Json::Number(index as f64)),
            ("delta", delta),
            ("finish_reason", Json::Null),
        ]);
        let mut members = self.base("chat.completion.chunk");
        members.push(("choices".to_string(), Json::Array(vec![choice])));
        Json::Object(members)
    }

    /// One event of a streamed chat answer that carries reasoning.
    pub fn reasoning_chunk(&self, index: usize, text: &str) -> Json {
        let delta = Json::object([("reasoning_content", Json::string(text))]);
        let choice = Json::object([
            ("index", Json::Number(index as f64)),
            ("delta", delta),
            ("finish_reason", Json::Null),
        ]);
        let mut members = self.base("chat.completion.chunk");
        members.push(("choices".to_string(), Json::Array(vec![choice])));
        Json::Object(members)
    }

    /// The closing event that carries token counts, when a client asks.
    pub fn usage_chunk(&self, stats: &[&Stats], each: usize) -> Json {
        let object = if self.kind == Kind::Chat {
            "chat.completion.chunk"
        } else {
            "text_completion"
        };
        let mut members = self.base(object);
        members.push(("choices".to_string(), Json::Array(Vec::new())));
        members.push(("usage".to_string(), usage(stats, each)));
        Json::Object(members)
    }
}

/// How likely the model found each of `tokens`, and the most likely ones in
/// its place, in the shape that llama.cpp's own API and OpenAI's chats share.
/// A token is given as text, as a number and in bytes. The probabilities
/// after the sampling steps, `drawn`, are not logarithms, and have names of
/// their own.
pub fn probabilities(tokenizer: &Tokenizer, tokens: &[Scored], drawn: bool) -> Json {
    let names = match drawn {
        true => ("prob", "top_probs"),
        false => ("logprob", "top_logprobs"),
    };
    let spell = |token: u32, log_probability: f32| {
        let value = match drawn {
            true => log_probability.exp(),
            false => log_probability,
        };
        let mut bytes = Vec::new();
        tokenizer.append_piece(token, true, &mut bytes);
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let bytes = bytes.iter().map(|&byte| Json::Number(f64::from(byte)));
        vec![
            ("id".to_string(), Json::Number(f64::from(token))),
            ("token".to_string(), Json::string(text)),
            ("bytes".to_string(), Json::Array(bytes.collect())),
            (names.0.to_string(), Json::Number(f64::from(value))),
        ]
    };
    let content = tokens.iter().filter_map(|scored| {
        let choice = scored.choice.as_ref()?;
        let mut members = spell(choice.token, choice.log_probability);
        let top = choice.top.iter();
        let top = top.map(|&(token, value)| Json::Object(spell(token, value)));
        members.push((names.1.to_string(), Json::Array(top.collect())));
        Some(Json::Object(members))
    });
    Json::Array(content.collect())
}

/// The tokens that a request read and had written. The `each` answers to one
/// prompt share it, and the first of them is the one that read it. The cached
/// tokens are those that were in its context before.
fn usage(answers: &[&Stats], each: usize) -> Json {
    let count = |tokens: usize| Json::Number(tokens as f64);
    let firsts = || answers.iter().step_by(each);
    let read: usize = firsts().map(|stats| stats.prompt_tokens).sum();
    let cached = firsts().map(|stats| stats.reused_tokens).sum();
    let generated: usize = answers.iter().map(|stats| stats.generated_tokens).sum();
    let reasoning = answers.iter().map(|stats| stats.reasoning_tokens).sum();
    let details = Json::object([("cached_tokens", count(cached))]);
    let written = Json::object([("reasoning_tokens", count(reasoning))]);
    Json::object([
        ("prompt_tokens", count(read)),
        ("completion_tokens", count(generated)),
        ("total_tokens", count(read + generated)),
        ("prompt_tokens_details", details),
        ("completion_tokens_details", written),
    ])
}

/// How long the prompt and the answer took, in the shape llama.cpp's server
/// reports it, so that clients written for it read the same numbers. The
/// context fields are SmaLLM's own.
pub fn timings(stats: &Stats) -> Json {
    let prompt_n = stats.prompt_tokens - stats.reused_tokens;
    let prompt_ms = stats.prompt_time.as_secs_f64() * 1e3;
    let predicted_ms = stats.generate_time.as_secs_f64() * 1e3;
    let per_token = |ms: f64, n: usize| if n == 0 { 0.0 } else { ms / n as f64 };
    let mut members = vec![
        ("cache_n", Json::Number(stats.reused_tokens as f64)),
        ("prompt_n", Json::Number(prompt_n as f64)),
        ("prompt_ms", Json::Number(prompt_ms)),
        (
            "prompt_per_token_ms",
            Json::Number(per_token(prompt_ms, prompt_n)),
        ),
        ("prompt_per_second", Json::Number(stats.prompt_speed())),
        ("predicted_n", Json::Number(stats.generated_tokens as f64)),
        ("predicted_ms", Json::Number(predicted_ms)),
        (
            "predicted_per_token_ms",
            Json::Number(per_token(predicted_ms, stats.generated_tokens)),
        ),
        ("predicted_per_second", Json::Number(stats.generate_speed())),
        ("context_n", Json::Number(stats.context_tokens as f64)),
        ("context_size", Json::Number(stats.context_size as f64)),
        ("context_bytes", Json::Number(stats.context_bytes as f64)),
    ];
    // Guessed tokens, only when there were some, as in llama.cpp.
    if stats.guessed_tokens > 0 {
        let count = |n: usize| Json::Number(n as f64);
        members.push(("draft_n", count(stats.guessed_tokens)));
        members.push(("draft_n_accepted", count(stats.accepted_tokens)));
    }
    let members = members.into_iter();
    Json::Object(
        members
            .map(|(name, value)| (name.to_string(), value))
            .collect(),
    )
}

/// The API's name for why a generation ended.
pub fn finish_reason(finish: Finish) -> &'static str {
    match finish {
        Finish::End | Finish::Stop | Finish::Canceled => "stop",
        Finish::Calls => "tool_calls",
        Finish::Length | Finish::Context => "length",
    }
}

/// An object whose members are only known as it is made.
pub fn object<'n>(members: impl IntoIterator<Item = (&'n str, Json)>) -> Json {
    let members = members.into_iter();
    Json::Object(
        members
            .map(|(name, value)| (name.to_string(), value))
            .collect(),
    )
}

pub fn error_json(message: &str) -> Json {
    let kind = Json::string("invalid_request_error");
    Json::object([(
        "error",
        Json::object([("message", Json::string(message)), ("type", kind)]),
    )])
}

/// `bytes` in base64, the alphabet and padding of RFC 4648.
pub fn to_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let mut word = 0u32;
        for index in 0..3 {
            word = word << 8 | group.get(index).copied().unwrap_or(0) as u32;
        }
        for index in 0..4 {
            let digit = (word >> (18 - 6 * index)) as usize & 63;
            out.push(match index <= group.len() {
                true => ALPHABET[digit] as char,
                false => '=',
            });
        }
    }
    out
}

#[cfg(test)]
pub(super) mod tests {
    use smallm::request::SentCalls;

    use super::*;

    #[test]
    fn base64_matches_the_standard() {
        // The examples of RFC 4648.
        for (text, expected) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(to_base64(text.as_bytes()), expected);
        }
        assert_eq!(to_base64(&[0xfb, 0xff]), "+/8=");
    }
    use std::time::Duration;

    /// A tokenizer of four tokens: the three that are special, and "ab".
    pub fn tokenizer() -> Tokenizer {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        let text = |out: &mut Vec<u8>, text: &str| {
            out.extend((text.len() as u64).to_le_bytes());
            out.extend(text.as_bytes());
        };
        text(&mut bytes, "tokenizer.ggml.model");
        bytes.extend(8u32.to_le_bytes());
        text(&mut bytes, "llama");
        text(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(4u64.to_le_bytes());
        for token in ["<unk>", "<s>", "</s>", "ab"] {
            text(&mut bytes, token);
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        Tokenizer::from_gguf(&smallm::gguf::Gguf::from_bytes(bytes).unwrap()).unwrap()
    }

    fn answer(text: &str, reasoning: &str) -> Answer {
        Answer {
            text: text.to_string(),
            reasoning: reasoning.to_string(),
            ..Answer::default()
        }
    }

    fn stats() -> Stats {
        Stats {
            prompt_tokens: 5,
            reused_tokens: 0,
            prompt_time: Duration::ZERO,
            generated_tokens: 3,
            reasoning_tokens: 2,
            generate_time: Duration::ZERO,
            guessed_tokens: 0,
            accepted_tokens: 0,
            finish: Finish::Length,
            stop: None,
            context_tokens: 8,
            context_size: 64,
            dropped_tokens: 0,
            context_bytes: 1024,
        }
    }

    #[test]
    fn responses_follow_the_api_shape() {
        let tokenizer = tokenizer();
        let chat = Envelope {
            id: "chatcmpl-1",
            created: 10,
            model: "m",
            kind: Kind::Chat,
            tokenizer: &tokenizer,
            drawn: false,
            job: None,
        };
        let full = chat.complete(&[(answer("hi", ""), stats())], 1);
        assert_eq!(
            full.get("object").unwrap().as_str(),
            Some("chat.completion")
        );
        let choice = &full.get("choices").unwrap().as_array().unwrap()[0];
        // Reasoning appears only when there was some.
        assert!(
            choice
                .get("message")
                .unwrap()
                .get("reasoning_content")
                .is_none()
        );
        let thought = chat.complete(&[(answer("hi", "plan"), stats())], 1);
        let message = thought.get("choices").unwrap().as_array().unwrap()[0]
            .get("message")
            .unwrap();
        assert_eq!(
            message.get("reasoning_content").unwrap().as_str(),
            Some("plan")
        );
        let delta = chat.reasoning_chunk(0, "step");
        let delta = delta.get("choices").unwrap().as_array().unwrap()[0]
            .get("delta")
            .unwrap();
        assert_eq!(
            delta.get("reasoning_content").unwrap().as_str(),
            Some("step")
        );
        assert_eq!(
            choice
                .get("message")
                .unwrap()
                .get("content")
                .unwrap()
                .as_str(),
            Some("hi")
        );
        assert_eq!(
            choice.get("finish_reason").unwrap().as_str(),
            Some("length")
        );
        assert_eq!(
            full.get("usage")
                .unwrap()
                .get("total_tokens")
                .unwrap()
                .as_usize(),
            Some(8)
        );
        let timings = full.get("timings").unwrap();
        assert_eq!(timings.get("prompt_n").unwrap().as_usize(), Some(5));
        assert_eq!(timings.get("predicted_n").unwrap().as_usize(), Some(3));
        assert_eq!(timings.get("context_size").unwrap().as_usize(), Some(64));

        let chunk = chat.chunk(0, None, Some("x"), None, None);
        let choice = &chunk.get("choices").unwrap().as_array().unwrap()[0];
        assert_eq!(
            choice
                .get("delta")
                .unwrap()
                .get("content")
                .unwrap()
                .as_str(),
            Some("x")
        );
        assert_eq!(choice.get("finish_reason"), Some(&Json::Null));
        let last = chat.chunk(0, None, None, None, Some("stop"));
        assert_eq!(last.to_text().matches("\"delta\":{}").count(), 1);

        let text = Envelope {
            id: "cmpl-1",
            created: 10,
            model: "m",
            kind: Kind::Text,
            tokenizer: &tokenizer,
            drawn: false,
            job: None,
        };
        let full = text.complete(&[(answer("out", ""), stats())], 1);
        assert_eq!(
            full.get("choices").unwrap().as_array().unwrap()[0]
                .get("text")
                .unwrap()
                .as_str(),
            Some("out")
        );
        assert!(
            text.usage_chunk(&[&stats()], 1)
                .get("choices")
                .unwrap()
                .as_array()
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn probabilities_follow_each_endpoints_shape() {
        let tokenizer = tokenizer();
        let envelope = |kind| Envelope {
            id: "x",
            created: 10,
            model: "m",
            kind,
            tokenizer: &tokenizer,
            drawn: false,
            job: None,
        };
        let choice = Choice {
            token: 3,
            log_probability: -0.5,
            top: vec![(3, -0.5), (2, -1.5)],
        };
        let tokens = [
            Scored {
                token: 3,
                choice: None,
            },
            Scored::from(&choice),
        ];
        let chat = envelope(Kind::Chat).logprobs(&tokens[1..], 0);
        assert_eq!(
            chat.to_text(),
            r#"{"content":[{"id":3,"token":"ab","bytes":[97,98],"logprob":-0.5,"top_logprobs":[{"id":3,"token":"ab","bytes":[97,98],"logprob":-0.5},{"id":2,"token":"</s>","bytes":[60,47,115,62],"logprob":-1.5}]}]}"#
        );
        let text = envelope(Kind::Text).logprobs(&tokens, 4);
        assert_eq!(
            text.to_text(),
            r#"{"tokens":["ab","ab"],"token_logprobs":[null,-0.5],"top_logprobs":[null,{"ab":-0.5,"</s>":-1.5}],"text_offset":[4,6]}"#
        );
        // They are part of the choice, whole or streamed.
        let mut whole = answer("ab", "");
        whole.tokens = Some(vec![Scored::from(&choice)]);
        let full = envelope(Kind::Text).complete(&[(whole.clone(), stats())], 1);
        let choice = &full.get("choices").unwrap().as_array().unwrap()[0];
        assert!(choice.get("logprobs").unwrap().get("tokens").is_some());
        let chunk = envelope(Kind::Chat).chunk(0, None, Some("ab"), Some(chat), None);
        let choice = &chunk.get("choices").unwrap().as_array().unwrap()[0];
        assert!(choice.get("logprobs").unwrap().get("content").is_some());
    }

    #[test]
    fn tool_calls_follow_the_api_shape() {
        let tokenizer = tokenizer();
        let envelope = Envelope {
            id: "x",
            created: 10,
            model: "m",
            kind: Kind::Chat,
            tokenizer: &tokenizer,
            drawn: false,
            job: None,
        };
        let call = ToolCall {
            id: "a1".to_string(),
            name: "f".to_string(),
            arguments: "{\"x\":1}".to_string(),
        };
        let mut whole = answer("", "");
        whole.calls.push(call.clone());
        let full = envelope.complete(&[(whole.clone(), stats())], 1);
        let choice = &full.get("choices").unwrap().as_array().unwrap()[0];
        let message = choice.get("message").unwrap();
        assert_eq!(message.get("content"), Some(&Json::Null));
        assert_eq!(
            message.get("tool_calls").unwrap().to_text(),
            r#"[{"id":"a1","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}]"#
        );
        // A stream sends each part of a call once.
        let mut sent = SentCalls::default();
        let mut begun = call.clone();
        begun.arguments.truncate(4);
        for (calls, wanted) in [
            (
                vec![begun],
                r#"{"index":0,"id":"a1","type":"function","function":{"name":"f","arguments":"{\"x\""}}"#,
            ),
            (
                vec![call.clone()],
                r#"{"index":0,"function":{"arguments":":1}"}}"#,
            ),
            (
                vec![call.clone(), call],
                r#"{"index":1,"id":"a1","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}"#,
            ),
        ] {
            let chunk = envelope.calls_chunk(0, &sent.news(&calls)).to_text();
            let wanted = format!(r#""delta":{{"tool_calls":[{wanted}]}}"#);
            assert!(chunk.contains(&wanted), "{chunk}");
        }
        assert_eq!(finish_reason(Finish::Calls), "tool_calls");
    }

    #[test]
    fn finish_reasons_use_the_api_names() {
        assert_eq!(finish_reason(Finish::End), "stop");
        assert_eq!(finish_reason(Finish::Stop), "stop");
        assert_eq!(finish_reason(Finish::Length), "length");
        assert_eq!(finish_reason(Finish::Context), "length");
    }
}
