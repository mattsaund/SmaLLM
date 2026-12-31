//! Downloads, copies and deletes models for a client, in Ollama's API.
//!
//! | Method | Path          | Purpose                                         |
//! |--------|---------------|-------------------------------------------------|
//! | POST   | `/api/pull`   | Downloads a model, and says how far it is.      |
//! | POST   | `/api/copy`   | Gives a model a second name.                    |
//! | DELETE | `/api/delete` | Deletes a model.                                |
//!
//! They are for a server of the folder that models are downloaded to. One that was
//! started for certain models keeps those, and only tells that they are here.
//!
//! Whoever may talk to a model may not fill the drive or empty it. That takes the API
//! key. On a server without one it takes a program on the same machine, unless
//! `--manage` lets everybody do it, as Ollama does. A page of another site that is open
//! in somebody's browser never may.

use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use smallm::json::Json;
use smallm::pulse;

use super::api::send_json;
use super::http::{self, Client, Request};
use super::hub::Hub;
use super::ollama::refuse;
use super::websocket;
use crate::commands::pull::{self, Step};
use crate::models;
use crate::screen::Screen;

/// How often a client hears how far a download is.
const TELL_EVERY: Duration = Duration::from_millis(200);

/// The headers with which a proxy says that a request came from somewhere else.
const PASSED_ON: [&str; 3] = ["forwarded", "x-forwarded-for", "x-real-ip"];

impl Hub {
    /// Whether these requests are for this file.
    pub(super) fn manages(path: &str) -> bool {
        matches!(path, "/api/pull" | "/api/copy" | "/api/delete")
    }

    /// Answers a request that changes which models there are.
    pub(super) fn manage(&self, request: &Request, out: &mut impl Client) -> io::Result<()> {
        match (&request.method[..], &request.path[..]) {
            ("POST", "/api/pull" | "/api/copy") | ("DELETE", "/api/delete") => {}
            _ => return refuse(out, 405, "method not allowed"),
        }
        if let Err(message) = self.may_manage(request, out.is_here()) {
            return refuse(out, 403, message);
        }
        let body = std::str::from_utf8(&request.body).unwrap_or_default();
        let body = match Json::parse(body) {
            Ok(body) => body,
            Err(error) => return refuse(out, 400, &format!("the body is no JSON: {error}")),
        };
        match &request.path[..] {
            "/api/pull" => self.pull(&body, out),
            "/api/copy" => self.copy(&body, out),
            _ => self.delete(&body, out),
        }
    }

    /// Whether whoever sent `request` may change which models there are, or why not.
    fn may_manage(&self, request: &Request, is_here: bool) -> Result<(), &'static str> {
        if self.has_keys() {
            // It would not have come here without one.
            return Ok(());
        }
        if websocket::is_from_elsewhere(request, is_here) {
            return Err("pages of other sites may not change the models of a server");
        }
        let was_passed_on = PASSED_ON.iter().any(|name| request.header(name).is_some());
        match self.is_managed_by_all() || (is_here && !was_passed_on) {
            true => Ok(()),
            false => Err(
                "only programs on the machine of this server may change its models. Start it with \
                 --api-key to let others do so with the key, or with --manage to let everyone",
            ),
        }
    }

    /// Downloads a model.
    fn pull(&self, body: &Json, out: &mut impl Client) -> io::Result<()> {
        let Some(name) = named(body, &["model", "name"]) else {
            return refuse(out, 400, "the request has no model");
        };
        let streams = body.get("stream") != Some(&Json::Bool(false));
        // Many programs ask for their model each time they start.
        let is_here = self.path_of(name, true).is_some();
        let place = pull::repository(name);
        let (folder, place) = match (self.folder(), place) {
            _ if is_here => (None, String::new()),
            (None, _) => {
                let message = "this server was started for certain models, and this is none of \
                               them. Start it without naming one to have it download others";
                return refuse(out, 400, message);
            }
            (Some(_), None) => {
                let message = format!(
                    "{name} is no model that can be downloaded. Name one on Hugging Face, as in \
                     hf.co/user/name:quantization"
                );
                return refuse(out, 400, &message);
            }
            (Some(folder), Some(place)) => (Some(folder), place),
        };
        if streams {
            http::start_stream(out, "application/x-ndjson")?;
            http::send_line(out, &status("pulling manifest").to_text())?;
        }
        if let Some(folder) = folder {
            // It gets on as fast as the network does.
            let _outside = pulse::outside();
            let mut last: Option<(Option<String>, Instant)> = None;
            let mut tell = |step: Step<'_>| {
                if !streams {
                    return !out.gone();
                }
                let line = match step {
                    Step::Checking => status("verifying sha256 digest"),
                    Step::Received { sha256, size, here } => {
                        let is_due = here == size
                            || last.as_ref().is_none_or(|(file, at)| {
                                file.as_deref() != sha256 || at.elapsed() >= TELL_EVERY
                            });
                        if !is_due {
                            return true;
                        }
                        last = Some((sha256.map(str::to_string), Instant::now()));
                        received(sha256, size, here)
                    }
                };
                http::send_line(out, &line.to_text()).is_ok()
            };
            let fetched = pull::get(folder, &place, &mut Screen::of_lines(), &mut tell);
            self.look_again();
            if let Err(message) = fetched {
                eprintln!("smallm: {place}: {message}");
                return match streams {
                    true => {
                        let error = Json::object([("error", Json::String(message))]);
                        http::send_line(out, &error.to_text())
                    }
                    false => refuse(out, 500, &message),
                };
            }
        }
        if !streams {
            return send_json(out, 200, &status("success"));
        }
        http::send_line(out, &status("writing manifest").to_text())?;
        http::send_line(out, &status("success").to_text())
    }

    /// Gives a model a second name.
    fn copy(&self, body: &Json, out: &mut impl Client) -> io::Result<()> {
        let both = (named(body, &["source"]), named(body, &["destination"]));
        let (Some(source), Some(name)) = both else {
            return refuse(out, 400, "the request needs a source and a destination");
        };
        let (dir, path) = match self.own_path_of(source) {
            Ok(both) => both,
            Err((status, message)) => return refuse(out, status, &message),
        };
        let Some(name) = file_name(name) else {
            let message = "a model's name has letters, digits and - _ . in it";
            return refuse(out, 400, message);
        };
        let copied = models::copy(dir, &path, &name);
        self.look_again();
        match copied {
            Ok(_) => send_json(out, 200, &status("success")),
            Err(message) => refuse(out, 400, &message),
        }
    }

    /// Deletes a model.
    fn delete(&self, body: &Json, out: &mut impl Client) -> io::Result<()> {
        let Some(name) = named(body, &["model", "name"]) else {
            return refuse(out, 400, "the request has no model");
        };
        let (dir, path) = match self.own_path_of(name) {
            Ok(both) => both,
            Err((status, message)) => return refuse(out, status, &message),
        };
        // Not every system deletes a file that is in use.
        self.forget(&path);
        let deleted = models::delete(dir, &path);
        self.look_again();
        match deleted {
            Ok(()) => {
                eprintln!("deleted {}", path.display());
                send_json(out, 200, &status("success"))
            }
            Err(message) => refuse(out, 500, &message),
        }
    }

    /// The folder of this server, and the file of the model `name` in it. It takes the
    /// whole name, as there may be others that begin like it.
    fn own_path_of(&self, name: &str) -> Result<(&Path, PathBuf), (u16, String)> {
        let Some(folder) = self.folder() else {
            let message = "this server was started for certain models, and keeps those";
            return Err((400, message.to_string()));
        };
        let missing = || (404, format!("model '{name}' not found"));
        Ok((folder, self.path_of(name, false).ok_or_else(missing)?))
    }
}

/// The first of these members that has a text.
fn named<'b>(body: &'b Json, members: &[&str]) -> Option<&'b str> {
    let mut texts = members
        .iter()
        .filter_map(|member| body.get(member)?.as_str());
    texts.find(|text| !text.is_empty())
}

/// The name of the file for a model that a client calls `name`. Ollama's names may have a
/// tag after a colon, which not every file system takes.
fn file_name(name: &str) -> Option<String> {
    let name = name.trim_end_matches(":latest").replace(':', "-");
    let is_plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
    let is_name = !name.is_empty()
        && name.len() <= 200
        && !name.starts_with('.')
        && name.chars().all(is_plain)
        && !models::is_encoder_file(&format!("{name}.gguf"))
        && smallm::gguf::Part::parse(&format!("{name}.gguf")).is_none();
    is_name.then_some(name)
}

/// A line that says what is done.
fn status(text: &str) -> Json {
    Json::object([("status", Json::string(text))])
}

/// The line on a download of which `here` bytes have come.
fn received(sha256: Option<&str>, size: u64, here: u64) -> Json {
    let hash = sha256.unwrap_or_default();
    let short = hash.get(..12).unwrap_or(hash);
    let mut line = vec![(
        "status".to_string(),
        Json::String(format!("pulling {short}")),
    )];
    if !hash.is_empty() {
        line.push(("digest".to_string(), Json::String(format!("sha256:{hash}"))));
    }
    if size > 0 {
        line.push(("total".to_string(), Json::Number(size as f64)));
    }
    line.push(("completed".to_string(), Json::Number(here as f64)));
    Json::Object(line)
}

#[cfg(test)]
mod tests {
    use super::super::hub::Open;
    use super::*;

    /// A client that is on this machine, or not.
    struct Asks {
        answer: Vec<u8>,
        is_here: bool,
    }

    impl io::Write for Asks {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.answer.write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Client for Asks {
        fn gone(&self) -> bool {
            false
        }

        fn is_here(&self) -> bool {
            self.is_here
        }
    }

    /// Sends a request with `headers`, each a line with its end. Returns the status and
    /// the body of the answer.
    fn send(hub: &Hub, line: &str, headers: &str, body: &str, is_here: bool) -> (u16, String) {
        let request = format!(
            "{line} HTTP/1.1\r\n{headers}content-length: {}\r\n\r\n{body}",
            body.len()
        );
        let request = Request::read(&mut request.as_bytes()).unwrap().unwrap();
        let answer = Vec::new();
        let mut client = Asks { answer, is_here };
        hub.route(&request, &mut client).unwrap();
        let text = String::from_utf8(client.answer).unwrap();
        let (head, body) = text.split_once("\r\n\r\n").unwrap();
        (head[9..12].parse().unwrap(), body.to_string())
    }

    /// The same from this machine, and without headers.
    fn ask(hub: &Hub, line: &str, body: &str) -> (u16, String) {
        send(hub, line, "", body, true)
    }

    /// A new folder, with files that are named like models.
    fn folder(name: &str, files: &[&str]) -> PathBuf {
        let name = format!("smallm-library-{name}-{}", std::process::id());
        let folder = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        for file in files {
            std::fs::write(folder.join(file), file).unwrap();
        }
        folder
    }

    /// Opens no model, and says which one it was asked for.
    fn nothing() -> Open {
        Box::new(|name| Err(format!("opened {name}")))
    }

    fn of(folder: &Path, managed_by_all: bool) -> Hub {
        let folder = folder.to_path_buf();
        Hub::of_folder(folder, nothing(), 1, Vec::new(), managed_by_all)
    }

    /// The files in `folder`, sorted.
    fn files_in(folder: &Path) -> Vec<String> {
        let entries = std::fs::read_dir(folder).unwrap();
        let name = |entry: io::Result<std::fs::DirEntry>| entry.unwrap().file_name();
        let names = entries.map(|entry| name(entry).into_string().unwrap());
        let mut names: Vec<String> = names.collect();
        names.sort();
        names
    }

    #[test]
    fn the_list_follows_the_folder() {
        let folder = folder("follows", &["b.gguf"]);
        let hub = of(&folder, false);
        let has = |name: &str| {
            let (status, list) = ask(&hub, "GET /api/tags", "");
            assert_eq!(status, 200);
            list.contains(&format!("\"{name}\""))
        };
        assert!(has("b") && !has("a"));
        // One that has come is found by its name at once, and is in the list.
        std::fs::write(folder.join("a-Q4_0.gguf"), "").unwrap();
        std::fs::write(folder.join("c-Q8_0.gguf"), "").unwrap();
        let (status, said) = ask(&hub, "POST /api/chat", r#"{"model": "c-q8_0"}"#);
        assert_eq!(status, 404);
        assert!(
            said.contains("opened") && said.contains("c-Q8_0.gguf"),
            "{said}"
        );
        assert!(has("a-Q4_0") && has("b") && has("c-Q8_0"));
        // It is also found by where it was downloaded from.
        std::fs::write(
            folder.join("places.txt"),
            "hf.co/some/one:q4_0\ta-Q4_0.gguf\n",
        )
        .unwrap();
        for name in ["hf.co/some/one:q4_0", "hf.co/other/a-GGUF:latest"] {
            let (_, said) = ask(&hub, "POST /api/chat", &format!(r#"{{"model": "{name}"}}"#));
            assert!(said.contains("a-Q4_0.gguf"), "{name}: {said}");
        }
        for file in ["a-Q4_0.gguf", "b.gguf", "c-Q8_0.gguf"] {
            std::fs::remove_file(folder.join(file)).unwrap();
        }
        assert!(!has("b"));
        let (status, said) = ask(&hub, "POST /api/chat", r#"{"model": "b"}"#);
        assert_eq!(status, 404);
        // Errors have the shape of Ollama's.
        assert_eq!(
            said,
            r#"{"error":"model not found: 'b' is not one model of this server. It has none yet"}"#
        );
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn models_are_copied_and_deleted() {
        let files = [
            "a.gguf",
            "a.mmproj.gguf",
            "b-00001-of-00002.gguf",
            "b-00002-of-00002.gguf",
            "other.txt",
        ];
        let folder = folder("copies", &files);
        let hub = of(&folder, false);
        let copy = |source: &str, destination: &str| {
            let body = format!(r#"{{"source": "{source}", "destination": "{destination}"}}"#);
            ask(&hub, "POST /api/copy", &body).0
        };
        assert_eq!(copy("A:latest", "a:mine"), 200);
        assert_eq!(copy("b", "c"), 200);
        for (source, destination) in [("a", "b"), ("a", "../x"), ("a", ".x"), ("a", "")] {
            assert_eq!(copy(source, destination), 400, "{source} {destination:?}");
        }
        // Only a whole name will do.
        std::fs::write(folder.join("long-name.gguf"), "").unwrap();
        for name in ["none", "long"] {
            assert_eq!(copy(name, "d"), 404);
            let body = format!(r#"{{"model": "{name}"}}"#);
            let (status, said) = ask(&hub, "DELETE /api/delete", &body);
            assert_eq!(status, 404);
            assert_eq!(said, format!("{{\"error\":\"model '{name}' not found\"}}"));
        }
        let mut all = vec!["a-mine.gguf", "a-mine.mmproj.gguf"];
        all.extend(["c-00001-of-00002.gguf", "c-00002-of-00002.gguf"]);
        all.extend(files);
        all.push("long-name.gguf");
        all.sort();
        assert_eq!(files_in(&folder), all);
        let read = |name: &str| std::fs::read_to_string(folder.join(name)).unwrap();
        assert_eq!(read("a-mine.mmproj.gguf"), "a.mmproj.gguf");
        assert_eq!(read("c-00002-of-00002.gguf"), "b-00002-of-00002.gguf");

        for name in ["a", "b", "c", "a:mine"] {
            let body = format!(r#"{{"model": "{name}"}}"#);
            assert_eq!(ask(&hub, "DELETE /api/delete", &body).0, 200, "{name}");
        }
        assert_eq!(files_in(&folder), ["long-name.gguf", "other.txt"]);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_model_that_is_here_is_not_downloaded() {
        let folder = folder("here", &["Some-Model-Q4_K_M.gguf", "other.gguf"]);
        let hub = of(&folder, false);
        let pull = |body: &str| ask(&hub, "POST /api/pull", body);
        let done = [
            r#"{"status":"pulling manifest"}"#,
            r#"{"status":"writing manifest"}"#,
            r#"{"status":"success"}"#,
            "",
        ];
        for name in [
            "some-model",
            "hf.co/user/Some-Model-GGUF",
            "user/Some-Model-GGUF:Q4_K_M",
            "other:latest",
        ] {
            let (status, said) = pull(&format!(r#"{{"model": "{name}"}}"#));
            assert_eq!((status, said), (200, done.join("\n")), "{name}");
        }
        let (status, said) = pull(r#"{"name": "other", "stream": false}"#);
        assert_eq!((status, &said[..]), (200, r#"{"status":"success"}"#));
        // A client does not send this machine to an address of its choice.
        for name in ["llama3.2", "https://example.com/a.gguf", "../a", ""] {
            let (status, said) = pull(&format!(r#"{{"model": "{name}"}}"#));
            assert_eq!(status, 400, "{name}: {said}");
        }
        std::fs::remove_dir_all(&folder).unwrap();

        // A server of certain models has those, and no others.
        let models = |names: &[&str]| {
            let names = names
                .iter()
                .map(|name| (format!("/m/{name}.gguf"), name.to_string()));
            Hub::new(names.collect(), nothing(), 1, Vec::new())
        };
        let hub = models(&["a", "b"]);
        assert_eq!(ask(&hub, "POST /api/pull", r#"{"model": "a"}"#).0, 200);
        assert_eq!(
            ask(&hub, "POST /api/pull", r#"{"model": "hf.co/c/d"}"#).0,
            400
        );
        assert_eq!(ask(&hub, "DELETE /api/delete", r#"{"model": "a"}"#).0, 400);
        // With one it answers to every name.
        let body = r#"{"model": "llama3.2"}"#;
        assert_eq!(ask(&models(&["a"]), "POST /api/pull", body).0, 200);
    }

    #[test]
    fn only_those_who_may_change_the_models() {
        let folder = folder("may", &["a.gguf"]);
        let body = r#"{"model": "none"}"#;
        let delete = |hub: &Hub, headers: &str, is_here: bool| {
            send(hub, "DELETE /api/delete", headers, body, is_here).0
        };
        // Whoever may gets to hear that there is no such model.
        let (may, may_not) = (404, 403);
        let page = "Host: localhost:8080\r\nOrigin: https://example.com\r\n";
        let own_page = "Host: localhost:8080\r\nOrigin: http://localhost:8080\r\n";
        let proxy = "X-Forwarded-For: 10.1.2.3\r\n";
        let hub = of(&folder, false);
        for (headers, is_here, expected) in [
            ("", true, may),
            (own_page, true, may),
            ("", false, may_not),
            (page, true, may_not),
            (proxy, true, may_not),
        ] {
            assert_eq!(
                delete(&hub, headers, is_here),
                expected,
                "{headers} {is_here}"
            );
        }
        let hub = of(&folder, true);
        for (headers, is_here, expected) in [
            ("", false, may),
            (proxy, true, may),
            (page, false, may_not),
            (page, true, may_not),
        ] {
            assert_eq!(
                delete(&hub, headers, is_here),
                expected,
                "{headers} {is_here}"
            );
        }
        let keys = vec!["secret".to_string()];
        let hub = Hub::of_folder(folder.clone(), nothing(), 1, keys, false);
        assert_eq!(delete(&hub, "", true), 401);
        assert_eq!(delete(&hub, "Authorization: Bearer secret\r\n", false), may);
        // Everybody may look.
        let hub = of(&folder, false);
        assert_eq!(send(&hub, "GET /api/tags", page, "", false).0, 200);
        for line in ["GET /api/pull", "POST /api/delete", "GET /api/copy"] {
            assert_eq!(ask(&hub, line, "").0, 405, "{line}");
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn lines_say_how_far_a_download_is() {
        let hash = "29fdb92e57cf0827ded04ae6461b5931d01fa595843f55d36f5b275a52087dd2";
        assert_eq!(
            received(Some(hash), 2_142_590_208, 241_970).to_text(),
            format!(
                "{{\"status\":\"pulling 29fdb92e57cf\",\"digest\":\"sha256:{hash}\",\
                 \"total\":2142590208,\"completed\":241970}}"
            )
        );
        assert_eq!(
            received(None, 0, 7).to_text(),
            r#"{"status":"pulling ","completed":7}"#
        );
    }
}
