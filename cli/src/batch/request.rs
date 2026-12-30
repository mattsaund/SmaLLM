//! The requests of a job, a line each.
//!
//! A line is one of OpenAI's batch files:
//!
//! ```json
//! {"custom_id": "a", "method": "POST", "url": "/v1/chat/completions", "body": {"messages": [...]}}
//! ```
//!
//! or the body alone, which says by its members what it is for.

use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use smallm::json::Json;
use smallm::pulse;

use crate::sha256::Sha256;

/// The endpoints that the requests of a job may be for.
const ENDPOINTS: [&str; 6] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/embeddings",
    "/v1/rerank",
    "/v1/systemone",
];

/// A short name that only the same `parts` have.
pub fn digest(parts: &[&[u8]]) -> String {
    let mut hash = Sha256::new();
    for part in parts {
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    let mut name = hash.finish();
    name.truncate(16);
    name
}

/// A line of the file of requests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    /// Its number, from zero.
    pub number: usize,
    /// A name that the same line has in every run of the job, and no other one
    /// has, nor the same one in another job.
    pub name: String,
    pub text: Vec<u8>,
}

/// The lines of the file of requests, one after the other. Empty ones do not
/// count.
pub struct Lines {
    input: BufReader<File>,
    /// What the names are made with: which job this is.
    job: String,
    next: usize,
    /// A line that was put back.
    back: Option<Line>,
}

impl Lines {
    /// Reads `path` for the job of the name `job`.
    pub fn open(path: &Path, job: &str) -> io::Result<Lines> {
        Ok(Lines {
            input: BufReader::new(File::open(path)?),
            job: job.to_string(),
            next: 0,
            back: None,
        })
    }

    /// Reads all that is left, and says how many lines those are.
    pub fn count(&mut self) -> io::Result<usize> {
        let mut count = 0;
        while self.text()?.is_some() {
            count += 1;
        }
        Ok(count)
    }

    /// The text of the next line that has any.
    fn text(&mut self) -> io::Result<Option<Vec<u8>>> {
        // A long file is gone through more than once before the work begins.
        pulse::beat();
        let mut text = Vec::new();
        while self.input.read_until(b'\n', &mut text)? > 0 {
            // Editors on Windows begin a file with a mark.
            let mark = b"\xef\xbb\xbf";
            let line = text.strip_prefix(mark).unwrap_or(&text).trim_ascii();
            if !line.is_empty() {
                return Ok(Some(line.to_vec()));
            }
            text.clear();
        }
        Ok(None)
    }

    /// The next line, or `None` after the last one.
    pub fn read(&mut self) -> io::Result<Option<Line>> {
        if let Some(line) = self.back.take() {
            return Ok(Some(line));
        }
        let Some(text) = self.text()? else {
            return Ok(None);
        };
        let number = self.next;
        self.next += 1;
        let at = number.to_string();
        let name = digest(&[self.job.as_bytes(), at.as_bytes(), &text]);
        Ok(Some(Line { number, name, text }))
    }

    /// Puts the last line back, to be read again.
    pub fn put_back(&mut self, line: Line) {
        self.back = Some(line);
    }
}

/// What a line asks for.
#[derive(Debug, PartialEq)]
pub struct Wanted {
    /// The name that its result has as well.
    pub custom_id: Json,
    pub path: String,
    pub body: Json,
}

/// Why a line asks for nothing.
#[derive(Debug, PartialEq)]
pub struct Unreadable {
    pub custom_id: Json,
    pub code: &'static str,
    pub message: String,
}

impl Wanted {
    /// Reads a line. `embeds` says whether the model makes embeddings, which is
    /// what an `input` is for then.
    pub fn read(line: &Line, embeds: bool) -> Result<Wanted, Unreadable> {
        let number = Json::string((line.number + 1).to_string());
        let refuse = |custom_id: &Json, code, message: &str| {
            Err(Unreadable {
                custom_id: custom_id.clone(),
                code,
                message: message.to_string(),
            })
        };
        let parsed = std::str::from_utf8(&line.text)
            .map_err(|_| "it is not UTF-8".to_string())
            .and_then(Json::parse);
        let request = match parsed {
            Ok(request @ Json::Object(_)) => request,
            Ok(_) => return refuse(&number, "invalid_json", "a request is a JSON object"),
            Err(message) => return refuse(&number, "invalid_json", &message),
        };
        let custom_id = request.get("custom_id").cloned().unwrap_or(number);
        let has = |name: &str| request.get(name).is_some();
        let (path, mut body) = match (request.get("url"), request.get("body")) {
            (Some(url), Some(body @ Json::Object(_))) => (url.as_str().unwrap_or(""), body.clone()),
            (Some(_), _) | (_, Some(_)) => {
                let message = "a request has a 'url' and a 'body', or is the body alone";
                return refuse(&custom_id, "invalid_request", message);
            }
            _ if has("messages") => ("/v1/chat/completions", request.clone()),
            _ if has("prompt") => ("/v1/completions", request.clone()),
            _ if has("documents") => ("/v1/rerank", request.clone()),
            _ if has("questions") => ("/v1/systemone", request.clone()),
            _ if has("input") && embeds => ("/v1/embeddings", request.clone()),
            _ if has("input") => ("/v1/responses", request.clone()),
            _ => {
                let message = "it has none of 'messages', 'prompt', 'input', 'documents' and \
                               'questions'";
                return refuse(&custom_id, "invalid_request", message);
            }
        };
        let method = request.get("method").and_then(Json::as_str);
        if !method.unwrap_or("POST").eq_ignore_ascii_case("post") {
            return refuse(&custom_id, "invalid_method", "the method must be POST");
        }
        let path = match path.trim_end_matches('/') {
            path if ENDPOINTS.contains(&path) => path.to_string(),
            path => {
                let message = format!("a job has no '{path}', only {}", ENDPOINTS.join(", "));
                return refuse(&custom_id, "invalid_url", &message);
            }
        };
        // An answer comes whole. A bare body has the name of its result in it.
        if let Json::Object(members) = &mut body {
            let ours = ["custom_id", "stream", "stream_options"];
            members.retain(|(name, _)| !ours.contains(&&name[..]));
        }
        Ok(Wanted {
            custom_id,
            path,
            body,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Result<Wanted, Unreadable> {
        let line = Line {
            number: 6,
            name: String::new(),
            text: text.as_bytes().to_vec(),
        };
        Wanted::read(&line, false)
    }

    #[test]
    fn a_line_is_openais_or_a_body_alone() {
        let wanted = read(
            r#"{"custom_id": "a", "method": "POST", "url": "/v1/chat/completions",
                "body": {"messages": [], "stream": true, "max_tokens": 5}}"#,
        )
        .unwrap();
        assert_eq!(wanted.custom_id, Json::string("a"));
        assert_eq!(wanted.path, "/v1/chat/completions");
        assert_eq!(wanted.body.to_text(), r#"{"messages":[],"max_tokens":5}"#);

        for (text, path) in [
            (r#"{"messages": []}"#, "/v1/chat/completions"),
            (r#"{"prompt": "a"}"#, "/v1/completions"),
            (r#"{"query": "a", "documents": []}"#, "/v1/rerank"),
            (r#"{"input": "a"}"#, "/v1/responses"),
        ] {
            let wanted = read(text).unwrap();
            assert_eq!(wanted.path, path);
            // The seventh line.
            assert_eq!(wanted.custom_id, Json::string("7"));
        }
        let named = read(r#"{"custom_id": "b", "prompt": "a"}"#).unwrap();
        assert_eq!(named.custom_id, Json::string("b"));
        assert_eq!(named.body.to_text(), r#"{"prompt":"a"}"#);
    }

    #[test]
    fn a_line_that_asks_for_nothing_says_why() {
        for (text, code) in [
            ("{", "invalid_json"),
            ("[]", "invalid_json"),
            (r#"{"custom_id": "a"}"#, "invalid_request"),
            (r#"{"url": "/v1/completions"}"#, "invalid_request"),
            (r#"{"url": "/v1/files", "body": {}}"#, "invalid_url"),
            (
                r#"{"url": "/v1/completions", "method": "GET", "body": {}}"#,
                "invalid_method",
            ),
        ] {
            assert_eq!(read(text).unwrap_err().code, code, "{text}");
        }
        let refused = read(r#"{"custom_id": "a", "method": "PUT", "prompt": ""}"#);
        assert_eq!(refused.unwrap_err().custom_id, Json::string("a"));
    }
}
