//! Bodies of requests that hold named fields: forms, sent as
//! `multipart/form-data`, which is how files come, and JSON.

use smallm::json::Json;

use super::api::parse_body;
use super::http::Request;

/// A field of a form.
#[derive(Debug, PartialEq)]
pub struct Field {
    pub name: String,
    /// The name of the file it holds, if it holds one.
    pub filename: Option<String>,
    pub bytes: Vec<u8>,
}

/// Whether `request` sends a form.
pub fn is_form(request: &Request) -> bool {
    let kind = request.header("content-type").unwrap_or_default();
    kind.trim_start()
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
}

/// The text in the field `name` of `fields`.
pub fn text(fields: &[Field], name: &str) -> Option<String> {
    let found = fields.iter().find(|field| field.name == name);
    found.map(|field| String::from_utf8_lossy(&field.bytes).into_owned())
}

/// The fields of a form. Every part is read with its bounds checked, since
/// anyone may send one.
pub fn read(request: &Request) -> Result<Vec<Field>, String> {
    let kind = request.header("content-type").unwrap_or_default();
    let boundary = kind
        .split(';')
        .filter_map(|part| part.trim().strip_prefix("boundary="))
        .next()
        .map(|boundary| boundary.trim_matches('"'))
        .filter(|boundary| !boundary.is_empty())
        .ok_or("send the sound in a form, as multipart/form-data")?;
    let body = &request.body[..];
    let delimiter = format!("--{boundary}");
    let between = format!("\r\n--{boundary}");
    let find = |needle: &[u8], from: usize| {
        let rest = body.get(from..)?;
        let at = rest
            .windows(needle.len())
            .position(|window| window == needle)?;
        Some(from + at)
    };
    let bad = || "the form is not whole".to_string();
    let mut at = find(delimiter.as_bytes(), 0).ok_or_else(bad)? + delimiter.len();
    let mut fields = Vec::new();
    // Each part: a line end, its head, an empty line, and what it holds.
    while !body.get(at..).unwrap_or_default().starts_with(b"--") {
        let start = at + 2;
        let head_end = find(b"\r\n\r\n", start).ok_or_else(bad)?;
        let head = String::from_utf8_lossy(body.get(start..head_end).ok_or_else(bad)?);
        let content = head_end + 4;
        let end = find(between.as_bytes(), content).ok_or_else(bad)?;
        // `Content-Disposition: form-data; name="file"; filename="a.wav"`.
        let disposition = head.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.trim()
                .eq_ignore_ascii_case("content-disposition")
                .then_some(value)
        });
        let parameter = |wanted: &str| {
            let parts = disposition?.split(';').map(str::trim);
            let value = parts
                .filter_map(|part| part.split_once('='))
                .find(|(key, _)| *key == wanted);
            value.map(|(_, value)| value.trim_matches('"').to_string())
        };
        if let Some(name) = parameter("name") {
            fields.push(Field {
                name,
                filename: parameter("filename"),
                bytes: body[content..end].to_vec(),
            });
        }
        at = end + between.len();
    }
    Ok(fields)
}

/// The body of a request that may come as JSON or as a form. A form's values
/// are texts, so numbers and switches are also read from texts.
pub struct Body {
    json: Json,
    files: Vec<Field>,
}

impl Body {
    pub fn read(request: &Request) -> Result<Body, String> {
        if !is_form(request) {
            return Ok(Body {
                json: parse_body(request)?,
                files: Vec::new(),
            });
        }
        let (files, texts): (Vec<Field>, Vec<Field>) = read(request)?
            .into_iter()
            .partition(|field| field.filename.is_some());
        let texts = texts.into_iter().map(|field| {
            let text = String::from_utf8_lossy(&field.bytes).into_owned();
            (field.name, Json::string(text))
        });
        Ok(Body {
            json: Json::Object(texts.collect()),
            files,
        })
    }

    /// A field that is there and not null.
    pub fn get(&self, name: &str) -> Option<&Json> {
        self.json.get(name).filter(|value| **value != Json::Null)
    }

    /// The file sent as `name`.
    pub fn file(&self, name: &str) -> Option<&Field> {
        self.files.iter().find(|field| field.name == name)
    }

    /// A text, `None` where there is none or an empty one.
    pub fn text(&self, name: &str) -> Result<Option<&str>, String> {
        let Some(value) = self.get(name) else {
            return Ok(None);
        };
        let text = value.as_str();
        let text = text.ok_or_else(|| format!("'{name}' must be a string"))?;
        Ok(Some(text).filter(|text| !text.is_empty()))
    }

    pub fn number(&self, name: &str) -> Result<Option<f64>, String> {
        let Some(value) = self.get(name) else {
            return Ok(None);
        };
        let number = match value {
            Json::String(text) => text.trim().parse().ok(),
            value => value.as_f64(),
        };
        let number = number.filter(|number: &f64| number.is_finite());
        number
            .map(Some)
            .ok_or_else(|| format!("'{name}' must be a number"))
    }

    pub fn flag(&self, name: &str) -> Result<bool, String> {
        match self.get(name) {
            None => Ok(false),
            Some(Json::Bool(flag)) => Ok(*flag),
            Some(Json::String(text)) if text == "true" => Ok(true),
            Some(Json::String(text)) if text == "false" => Ok(false),
            Some(_) => Err(format!("'{name}' must be true or false")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::post;
    use super::*;

    /// A request that sends `body` as a form with `boundary`.
    fn form(body: &[u8], boundary: &str) -> Request {
        let kind = format!("multipart/form-data; boundary={boundary}");
        post("/v1/audio/transcriptions", &kind, body)
    }

    #[test]
    fn forms_are_read_and_damaged_ones_refused() {
        let body = b"--XyZ\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n\
            --XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\
            Content-Type: audio/wav\r\n\r\nRIFF\r\n\x00\x01\r\n--XyZ--\r\n";
        let fields = read(&form(body, "XyZ")).unwrap();
        let field = |name: &str, filename: Option<&str>, bytes: &[u8]| Field {
            name: name.to_string(),
            filename: filename.map(str::to_string),
            bytes: bytes.to_vec(),
        };
        assert_eq!(
            fields,
            [
                field("model", None, b"whisper-1"),
                field("file", Some("a.wav"), b"RIFF\r\n\x00\x01")
            ]
        );
        assert_eq!(text(&fields, "model").unwrap(), "whisper-1");
        assert_eq!(text(&fields, "voice"), None);
        assert_eq!(read(&form(body, "\"XyZ\"")).unwrap().len(), 2);
        assert!(read(&form(body, "")).is_err());
        assert!(read(&form(body, "Other")).is_err());
        // Every cut of the form is refused, or read as far as it is whole.
        for end in 0..body.len() {
            let _ = read(&form(&body[..end], "XyZ"));
        }
    }

    #[test]
    fn a_body_is_the_same_as_json_and_as_a_form() {
        let json = br#"{"input": "Hi.", "top_k": 5, "speed": "1.5", "stream": true, "lang": null}"#;
        let json = Body::read(&post("/tts", "application/json", json)).unwrap();
        let mut sent = Vec::new();
        for (name, value) in [
            ("input", "Hi."),
            ("top_k", "5"),
            ("speed", "1.5"),
            ("stream", "true"),
        ] {
            let part = format!(
                "--b\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            );
            sent.extend_from_slice(part.as_bytes());
        }
        sent.extend_from_slice(
            b"--b\r\nContent-Disposition: form-data; name=\"speaker_ref\"; \
              filename=\"me.wav\"\r\n\r\nRIFF\r\n--b--\r\n",
        );
        let form = Body::read(&form(&sent, "b")).unwrap();
        for body in [&json, &form] {
            assert_eq!(body.text("input"), Ok(Some("Hi.")));
            assert_eq!(body.number("top_k"), Ok(Some(5.0)));
            assert_eq!(body.number("speed"), Ok(Some(1.5)));
            assert_eq!(body.flag("stream"), Ok(true));
            assert_eq!(body.text("lang"), Ok(None));
            assert_eq!(body.flag("raw_prompt"), Ok(false));
            assert!(body.number("input").is_err() && body.flag("input").is_err());
        }
        assert!(json.text("top_k").is_err() && json.file("speaker_ref").is_none());
        assert_eq!(form.file("speaker_ref").unwrap().bytes, b"RIFF");
    }
}
