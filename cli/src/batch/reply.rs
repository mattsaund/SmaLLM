//! A response of the server as a line of results.
//!
//! The line is what the request, the model and the settings make it, and
//! nothing else. So what a response says of the time that it took, of what was
//! in the context before, and of how many others there were, is left out.

use smallm::json::Json;

use super::request::{Line, digest};
use crate::server::http;

/// The start of a line of results, up to the name of the request that it is
/// for.
fn start_of(name: &str) -> String {
    format!("{{\"id\":\"batch_req_{name}\"")
}

/// Whether `line` begins as a result does, whatever request it is for.
pub fn is_result(line: &[u8]) -> bool {
    line.starts_with(b"{\"id\":\"batch_req_")
}

/// Whether `result`, which is whole, is that of the request of that name.
pub fn starts_as(result: &str, name: &str) -> bool {
    result.starts_with(&start_of(name))
}

/// Whether `result` is whole and the result of the request of that name.
/// `None` for a line that is damaged.
pub fn is_of(result: &str, name: &str) -> Option<bool> {
    // No line has such bytes as they are. A power cut may leave zeros where it
    // kept something from being written.
    let is_text = result.bytes().all(|byte| byte >= b' ');
    let whole = is_text && matches!(Json::parse(result), Ok(Json::Object(_)));
    whole.then(|| starts_as(result, name))
}

fn line(name: &str, custom_id: &Json, response: &Json, error: &Json) -> String {
    format!(
        "{},\"custom_id\":{},\"response\":{},\"error\":{}}}",
        start_of(name),
        custom_id.to_text(),
        response.to_text(),
        error.to_text()
    )
}

/// The result of a request that got no response.
pub fn failed(name: &str, custom_id: &Json, code: &str, message: &str) -> String {
    let error = Json::object([
        ("code", Json::string(code)),
        ("message", Json::string(message)),
    ]);
    line(name, custom_id, &Json::Null, &error)
}

/// The result of `request`, whose `response` the server wrote. `time` is that of
/// the job. Also whether it is an answer rather than an error.
pub fn answered(request: &Line, custom_id: &Json, response: &[u8], time: u64) -> (String, bool) {
    let name = &request.name[..];
    let parsed = http::parts(response).and_then(|(status, _, body)| {
        let body = std::str::from_utf8(body).ok()?;
        Some((status, Json::parse(body).ok()?))
    });
    let Some((status, mut body)) = parsed else {
        let message = "the response was not JSON";
        return (failed(name, custom_id, "no_response", message), false);
    };
    settle(&mut body, name, time);
    let response = Json::object([
        ("status_code", Json::Number(f64::from(status))),
        ("request_id", Json::string(name)),
        ("body", body),
    ]);
    (line(name, custom_id, &response, &Json::Null), status == 200)
}

/// The members of an object that is at `path` in `json`.
fn members<'j>(json: &'j mut Json, path: &[&str]) -> Option<&'j mut Vec<(String, Json)>> {
    match (json, path) {
        (Json::Object(members), []) => Some(members),
        (Json::Object(inner), [name, rest @ ..]) => {
            let (_, next) = inner.iter_mut().find(|(key, _)| key == name)?;
            members(next, rest)
        }
        _ => None,
    }
}

/// The items of the list that is the member `name` of `json`.
fn items<'j>(json: &'j mut Json, name: &str) -> impl Iterator<Item = &'j mut Json> {
    let list = match json {
        Json::Object(members) => members.iter_mut().find(|(key, _)| key == name),
        _ => None,
    };
    let items = match list {
        Some((_, Json::Array(items))) => Some(items.iter_mut()),
        _ => None,
    };
    items.into_iter().flatten()
}

/// Gives a response the names and the time that it has in every run, and takes
/// out what depends on the run.
fn settle(body: &mut Json, name: &str, time: u64) {
    if let Some(members) = members(body, &[]) {
        members.retain(|(key, _)| key != "timings");
        for (key, value) in members {
            let is_time = matches!(&key[..], "created" | "created_at" | "completed_at");
            if is_time && value.as_f64().is_some() {
                *value = Json::Number(time as f64);
            }
        }
    }
    // Tokens that were in the context before, as these are counted by the two
    // kinds of responses.
    for details in ["prompt_tokens_details", "input_tokens_details"] {
        for (key, value) in members(body, &["usage", details]).into_iter().flatten() {
            if key == "cached_tokens" {
                *value = Json::Number(0.0);
            }
        }
    }

    // The names of the response, of its items and of the calls of tools. Those
    // that say what they are of go on doing so.
    let mut names = 0;
    let mut rename = |json: &mut Json, key: &str| {
        for (_, value) in members(json, &[])
            .into_iter()
            .flatten()
            .filter(|(member, _)| member == key)
        {
            let Json::String(old) = value else { continue };
            let new = match old.rfind(['-', '_']) {
                Some(at) if names == 0 => format!("{}{name}", &old[..=at]),
                Some(at) => format!("{}{name}{names}", &old[..=at]),
                // Some templates want nine letters and digits for a call.
                None => digest(&[name.as_bytes(), names.to_string().as_bytes()])[..9].to_string(),
            };
            *old = new;
            names += 1;
        }
    };
    rename(body, "id");
    for item in items(body, "output") {
        rename(item, "id");
        rename(item, "call_id");
    }
    for choice in items(body, "choices") {
        let message = match choice {
            Json::Object(members) => members.iter_mut().find(|(key, _)| key == "message"),
            _ => None,
        };
        if let Some((_, message)) = message {
            items(message, "tool_calls").for_each(|call| rename(call, "id"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_result_is_the_same_whenever_it_was_made() {
        let request = Line {
            number: 0,
            name: "0123456789abcdef".to_string(),
            text: Vec::new(),
        };
        let result = |id: &str, call: &str, created: u32, cached: u32| {
            let body = format!(
                r#"{{"id":"chatcmpl-{id}","created":{created},"choices":[{{"index":0,"message":{{
                "content":"timings, id: {{\"id\":\"x\"}}","tool_calls":[{{"id":"{call}","function":
                {{"name":"f","arguments":"{{\"id\":\"mine\"}}"}}}}]}}}}],"usage":{{"prompt_tokens":9,
                "prompt_tokens_details":{{"cached_tokens":{cached}}}}},"timings":{{"prompt_ms":{created}}}}}"#
            );
            let response =
                format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{body}");
            answered(&request, &Json::string("a"), response.as_bytes(), 77)
        };
        let (first, fine) = result("1f", "aB3dE5gH7", 1000, 0);
        assert!(fine);
        assert_eq!(first, result("20", "zzzzzzzzz", 2000, 64).0);
        assert_eq!(is_of(&first, &request.name), Some(true));
        assert_eq!(is_of(&first, "0123456789abcdee"), Some(false));
        assert_eq!(is_of(&first[..first.len() - 9], &request.name), None);

        let json = Json::parse(&first).unwrap();
        let body = json.get("response").and_then(|r| r.get("body")).unwrap();
        let id = body.get("id").and_then(Json::as_str);
        assert_eq!(id, Some("chatcmpl-0123456789abcdef"));
        assert_eq!(body.get("created").and_then(Json::as_f64), Some(77.0));
        assert!(body.get("timings").is_none() && body.get("usage").is_some());
        // What the model wrote is left alone.
        assert!(first.contains(r#"timings, id: {\"id\":\"x\"}"#));
        assert!(first.contains(r#"{\"id\":\"mine\"}"#));
    }

    #[test]
    fn a_response_that_is_an_error_is_a_result_too() {
        let request = Line {
            number: 3,
            name: "aa".to_string(),
            text: Vec::new(),
        };
        let response = b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\n\r\n{\"error\":{\"message\":\"no\"}}";
        let (line, fine) = answered(&request, &Json::Null, response, 0);
        assert!(!fine);
        assert_eq!(
            line,
            "{\"id\":\"batch_req_aa\",\"custom_id\":null,\"response\":{\"status_code\":400,\
             \"request_id\":\"aa\",\"body\":{\"error\":{\"message\":\"no\"}}},\"error\":null}"
        );
        let (line, _) = answered(&request, &Json::Null, b"HTTP/1.1 200 OK\r\n\r\n\xff", 0);
        assert!(line.contains("no_response"), "{line}");
    }
}
