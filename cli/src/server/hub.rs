//! The models of a server, which are loaded when a request wants them.
//!
//! | Method | Path           | Purpose                            |
//! |--------|----------------|------------------------------------|
//! | GET    | `/health`      | Whether the work gets anywhere, see `watch/`. |
//! | GET    | `/v1/models`   | Names the models.                  |
//! | GET    | `/metrics`     | What the loaded ones did.          |
//! | GET    | `/v1/realtime` | A conversation over a WebSocket, see `realtime/`. |
//! | GET    | `/api/tags`    | Names them for Ollama's clients, as do `/api/ps`, `/api/version` and `/`. |
//! | any    | anything else  | For a model, see `api.rs`.         |
//!
//! With one model, every request is for it, whatever name it gives. With
//! several, a request's `model` says which. Weights are read in place, so
//! loading takes milliseconds, and a loaded model costs what its contexts
//! hold. The one that rested longest makes room for another. Models are loaded
//! one after another, and the list of them stays free for others meanwhile.

use std::io::{BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use smallm::json::Json;
use smallm::pulse;

use super::api::{Server, send_error, send_json};
use super::form;
use super::http::{self, Client, Request};
use super::ollama;
use super::realtime;
use super::websocket;
use crate::models;
use crate::watch::{Kind, WATCH, Working};

/// Connections served at once. More than this are turned away, which keeps
/// a flood of requests from exhausting threads.
const MAX_CONNECTIONS: usize = 32;

/// How long a client may take to send its request.
const READ_TIMEOUT: Duration = Duration::from_secs(30);

/// How long a client may read nothing of what it is sent. One that never goes
/// on would keep a context for good. A conversation in real time has less.
const WRITE_TIMEOUT: Duration = Duration::from_secs(600);
const LIVE_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

/// The protocol of the realtime API, and what an API key follows in the name of
/// another. OpenAI's client for browsers names them, since a page cannot send
/// headers with a WebSocket.
const REALTIME: &str = "realtime";
const KEY_PROTOCOL: &str = "openai-insecure-api-key.";

/// Loads the model with a name.
type Open = Box<dyn Fn(&str) -> Result<Server, String> + Send + Sync>;

/// One model.
struct Entry {
    /// What it is loaded by.
    name: String,
    /// The name clients see.
    id: String,
    server: Option<Arc<Server>>,
    /// When it was used last, counted in requests.
    used: u64,
}

/// Every model of a server.
pub struct Hub {
    /// Nobody holds these for longer than a look takes.
    entries: Mutex<Vec<Entry>>,
    /// Whose turn it is to load a model.
    loading: Mutex<()>,
    /// Whether there is one model only.
    single: bool,
    open: Open,
    /// How many models stay loaded.
    most: usize,
    /// Requests must carry one of these as a bearer token, if there are any.
    api_keys: Vec<String>,
    connections: AtomicUsize,
    /// Requests so far, which numbers them.
    requests: AtomicUsize,
}

/// A client that may be slow to read what it is sent.
struct Slow(TcpStream);

impl Write for Slow {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let _slow = pulse::outside();
        self.0.write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

impl Client for Slow {
    fn gone(&self) -> bool {
        self.0.gone()
    }
}

impl Hub {
    /// A server of `models`, pairs of a name to load one by and the name
    /// clients see.
    pub fn new(
        models: Vec<(String, String)>,
        open: Open,
        most: usize,
        api_keys: Vec<String>,
    ) -> Hub {
        let single = models.len() == 1;
        let entries = models.into_iter().map(|(name, id)| Entry {
            name,
            id,
            server: None,
            used: 0,
        });
        Hub {
            entries: Mutex::new(entries.collect()),
            loading: Mutex::new(()),
            single,
            open,
            most,
            api_keys,
            connections: AtomicUsize::new(0),
            requests: AtomicUsize::new(0),
        }
    }

    fn entries(&self) -> MutexGuard<'_, Vec<Entry>> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The model that a request wants, loaded. A part of a name is enough if
    /// it singles one out, and without a name there has to be one only.
    pub fn model(&self, wanted: Option<&str>) -> Result<Arc<Server>, String> {
        let mut entries = self.entries();
        let ids: Vec<&str> = entries.iter().map(|entry| &entry.id[..]).collect();
        let Some(index) = choose(&ids, wanted) else {
            let what = match wanted {
                Some(wanted) => format!("'{wanted}' is not one model of this server"),
                None => "the request names no model".to_string(),
            };
            return Err(format!("{what}. It has: {}", ids.join(", ")));
        };
        let newest = entries.iter().map(|entry| entry.used).max().unwrap_or(0);
        entries[index].used = newest + 1;
        if let Some(server) = &entries[index].server {
            return Ok(Arc::clone(server));
        }
        drop(entries);
        let _turn = pulse::lock(&self.loading);
        // Whoever had the turn before may have wanted the same one.
        let mut entries = self.entries();
        if let Some(server) = &entries[index].server {
            return Ok(Arc::clone(server));
        }
        // Room for it first. A model that answers a request stays.
        let mut unloaded = Vec::new();
        while entries.iter().filter(|e| e.server.is_some()).count() >= self.most {
            let idle = entries
                .iter_mut()
                .filter(|e| e.server.as_ref().is_some_and(|s| Arc::strong_count(s) == 1));
            match idle.min_by_key(|entry| entry.used) {
                Some(entry) => {
                    eprintln!("unloading {}", entry.id);
                    unloaded.extend(entry.server.take());
                }
                None => break,
            }
        }
        let (name, id) = (entries[index].name.clone(), entries[index].id.clone());
        drop(entries);
        // What the others need goes on without the list being held, as this
        // may take a while.
        drop(unloaded);
        let mut server = {
            let _waits = pulse::wait();
            let _loads = WATCH.begin(Kind::Loading, format!("loading {id}"));
            (self.open)(&name)?
        };
        server.model_id = id;
        let server = Arc::new(server);
        self.entries()[index].server = Some(Arc::clone(&server));
        Ok(server)
    }

    /// Has a request for a model watched for as long as the result lives.
    fn watched(&self, request: &Request) -> Working<'static> {
        let number = self.requests.fetch_add(1, Ordering::Relaxed) + 1;
        let name = format!("request {number} ({})", request.path);
        WATCH.begin(Kind::Request, name)
    }

    /// Accepts connections until the process ends.
    pub fn run(self: Arc<Hub>, listener: TcpListener) {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue };
            let hub = Arc::clone(&self);
            if hub.connections.fetch_add(1, Ordering::Relaxed) >= MAX_CONNECTIONS {
                hub.connections.fetch_sub(1, Ordering::Relaxed);
                let mut stream = stream;
                let _ = send_error(&mut stream, 503, "the server is busy");
                continue;
            }
            let spawned = std::thread::Builder::new()
                .name("smallm-http".to_string())
                .spawn(move || {
                    let connection = Connection(hub);
                    connection.0.connection(stream);
                });
            if spawned.is_err() {
                self.connections.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    /// Serves the one request of a connection.
    fn connection(&self, stream: TcpStream) {
        let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
        let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));
        let _ = stream.set_nodelay(true);
        let Ok(writer) = stream.try_clone() else {
            return;
        };
        let mut writer = Slow(writer);
        let mut reader = BufReader::new(stream);
        let outcome = match Request::read(&mut reader) {
            Ok(Some(request)) if websocket::is_wanted(&request) => {
                self.upgrade(&request, reader, writer.0)
            }
            Ok(Some(request)) => self.route(&request, &mut writer),
            Ok(None) => Ok(()),
            Err(rejection) => {
                let sent = send_error(&mut writer, rejection.status, rejection.message);
                let _ = writer.0.shutdown(Shutdown::Write);
                hear_out(reader);
                sent
            }
        };
        // A failed write means the client left. There is nobody to tell.
        let _ = outcome;
    }

    /// Makes a WebSocket of a connection whose `request` asks for it, and
    /// serves that. The realtime API is the only one with a use for them.
    fn upgrade(
        &self,
        request: &Request,
        reader: BufReader<TcpStream>,
        mut stream: TcpStream,
    ) -> std::io::Result<()> {
        let out = &mut stream;
        let mut protocols = request.list("sec-websocket-protocol");
        let key = protocols.find_map(|name| name.strip_prefix(KEY_PROTOCOL));
        if !self.admits(key.or_else(|| sent_key(request))) {
            return send_error(out, 401, "missing or wrong API key");
        }
        // Browsers let any page connect. One that has the key may.
        let local = out
            .local_addr()
            .is_ok_and(|address| address.ip().is_loopback());
        if self.api_keys.is_empty() && websocket::is_from_elsewhere(request, local) {
            let message = "pages of other sites may not connect to a server without an API key";
            return send_error(out, 403, message);
        }
        if !matches!(&request.path[..], "/v1/realtime" | "/realtime") {
            return send_error(out, 404, "WebSockets are for /v1/realtime");
        }
        let _work = self.watched(request);
        let server = match self.model(request.query_value("model")) {
            Ok(server) => server,
            Err(message) => return send_error(out, 404, &message),
        };
        let head = match websocket::accept(request, REALTIME) {
            Ok(head) => head,
            Err(rejection) => return send_error(out, rejection.status, rejection.message),
        };
        out.set_write_timeout(Some(LIVE_WRITE_TIMEOUT))?;
        out.write_all(head.as_bytes())?;
        realtime::serve(&server, request, reader, stream);
        Ok(())
    }

    /// Whether a client with `key` may use the server.
    fn admits(&self, key: Option<&str>) -> bool {
        self.api_keys.is_empty()
            || key.is_some_and(|key| self.api_keys.iter().any(|own| own == key))
    }

    /// Answers a request, or hands it to the model it is for.
    fn route(&self, request: &Request, out: &mut impl Client) -> std::io::Result<()> {
        if !self.admits(sent_key(request)) {
            return send_error(out, 401, "missing or wrong API key");
        }
        match (request.method.as_str(), request.path.as_str()) {
            ("GET", "/health" | "/v1/health") => {
                let (status, health) = WATCH.health();
                send_json(out, status, &health)
            }
            ("GET", "/v1/models" | "/models") => send_json(out, 200, &self.list()),
            ("GET", "/metrics") => http::respond(
                out,
                200,
                "text/plain; version=0.0.4",
                self.metrics().as_bytes(),
            ),
            // Programs made for Ollama look for these first.
            ("GET" | "HEAD", "/") => http::respond(out, 200, "text/plain", b"SmaLLM is running"),
            ("GET", "/api/version") => {
                let version = Json::object([("version", Json::string(smallm::VERSION))]);
                send_json(out, 200, &version)
            }
            ("GET", "/api/tags") => send_json(out, 200, &self.tags(false)),
            ("GET", "/api/ps") => send_json(out, 200, &self.tags(true)),
            ("GET", "/v1/realtime" | "/realtime") => {
                send_error(out, 426, "this path is for WebSockets")
            }
            (
                _,
                "/health" | "/v1/health" | "/v1/models" | "/models" | "/metrics" | "/"
                | "/api/version" | "/api/tags" | "/api/ps",
            ) => send_error(out, 405, "method not allowed"),
            _ => {
                // Others only ask how things are, which takes no time.
                let works = request.method == "POST";
                let _work = works.then(|| self.watched(request));
                let answered = match self.model(self.wanted(request).as_deref()) {
                    Ok(server) => server.route(request, out),
                    Err(message) => send_error(out, 404, &message),
                };
                if works {
                    WATCH.done();
                }
                answered
            }
        }
    }

    /// The model a request names, if that matters.
    fn wanted(&self, request: &Request) -> Option<String> {
        if self.single {
            return None;
        }
        if let Some(name) = request.query_value("model") {
            return Some(name.to_string());
        }
        if form::is_form(request) {
            return form::text(&form::read(request).ok()?, "model");
        }
        let body = std::str::from_utf8(&request.body).ok()?;
        let body = Json::parse(body).ok()?;
        Some(body.get("model")?.as_str()?.to_string())
    }

    /// What the loaded models did, as Prometheus reads it.
    fn metrics(&self) -> String {
        let mut out = String::new();
        WATCH.metrics(&mut out);
        for server in self.entries().iter().filter_map(|e| e.server.as_ref()) {
            server.metrics(&mut out);
        }
        out
    }

    /// The models in Ollama's shape, or only those that are loaded.
    fn tags(&self, loaded: bool) -> Json {
        let entries = self.entries();
        let entries = entries.iter().filter(|e| !loaded || e.server.is_some());
        let models = entries.map(|entry| {
            let path = Path::new(&entry.name);
            let files = models::files(path);
            let size = |file: &PathBuf| file.metadata().map_or(0, |meta| meta.len());
            let modified = path.metadata().and_then(|meta| meta.modified()).ok();
            ollama::entry(&entry.id, files.iter().map(size).sum(), modified)
        });
        Json::object([("models", Json::Array(models.collect()))])
    }

    /// The models, and which of them are loaded.
    fn list(&self) -> Json {
        let entries = self.entries();
        let models = entries.iter().map(|entry| {
            let status = match entry.server {
                Some(_) => "loaded",
                None => "unloaded",
            };
            let mut model = vec![
                ("id", Json::string(&entry.id)),
                ("object", Json::string("model")),
                ("owned_by", Json::string("smallm")),
                ("status", Json::object([("value", Json::string(status))])),
            ];
            if let Some(server) = &entry.server {
                model.push(("architecture", server.modalities()));
            }
            let model = model.into_iter();
            Json::Object(
                model
                    .map(|(name, value)| (name.to_string(), value))
                    .collect(),
            )
        });
        Json::object([
            ("object", Json::string("list")),
            ("data", Json::Array(models.collect())),
        ])
    }
}

/// Reads what a client still sends that was refused, for a moment. A connection
/// that is closed with something unread is reset, which can take the answer
/// away before the client has read it.
fn hear_out(mut reader: BufReader<TcpStream>) {
    const MOMENT: Duration = Duration::from_secs(2);
    let _ = reader.get_ref().set_read_timeout(Some(MOMENT));
    let began = Instant::now();
    let mut heard = vec![0; 1 << 16];
    while began.elapsed() < MOMENT && reader.read(&mut heard).is_ok_and(|count| count > 0) {}
}

/// A connection that is served. It counts no more once this is gone, also when
/// answering it panicked.
struct Connection(Arc<Hub>);

impl Drop for Connection {
    fn drop(&mut self) {
        self.0.connections.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The API key that came with a request.
fn sent_key(request: &Request) -> Option<&str> {
    let bearer = request.header("authorization");
    let bearer = bearer.and_then(|value| value.strip_prefix("Bearer "));
    bearer.or_else(|| request.header("x-api-key"))
}

/// Which of the models named `ids` a request wants.
fn choose(ids: &[&str], wanted: Option<&str>) -> Option<usize> {
    if ids.len() == 1 {
        return Some(0);
    }
    // Programs made for Ollama add a tag to names without one.
    let wanted = wanted?
        .trim_end_matches(":latest")
        .trim_end_matches(".gguf")
        .to_lowercase();
    let exact = ids.iter().position(|id| id.to_lowercase() == wanted);
    exact.or_else(|| {
        let mut parts = (0..ids.len()).filter(|&at| ids[at].to_lowercase().contains(&wanted));
        parts.next().filter(|_| parts.next().is_none())
    })
}

#[cfg(test)]
mod tests {
    use super::super::testing::Line;
    use super::*;

    #[test]
    fn requests_find_their_model() {
        let ids = ["Qwen3-0.6B-Q4_K_M", "Qwen3-Embedding", "Llama-3.2-1B"];
        for (wanted, expected) in [
            (Some("qwen3-0.6b-q4_k_m"), Some(0)),
            (Some("Qwen3-Embedding.gguf"), Some(1)),
            (Some("llama"), Some(2)),
            (Some("Llama-3.2-1B:latest"), Some(2)),
            (Some("0.6b"), Some(0)),
            (Some("qwen3"), None),
            (Some("mistral"), None),
            (None, None),
        ] {
            assert_eq!(choose(&ids, wanted), expected, "{wanted:?}");
        }
        // A server of one model takes any name.
        assert_eq!(choose(&ids[..1], Some("gpt-4o")), Some(0));
        assert_eq!(choose(&ids[..1], None), Some(0));
        assert_eq!(choose(&[], None), None);
    }

    /// Sends a request, and returns the status and the body.
    fn ask(hub: &Hub, method: &str, path: &str, body: &str) -> (u16, String) {
        let request = format!(
            "{method} {path} HTTP/1.1\r\ncontent-length: {}\r\n\r\n{body}",
            body.len()
        );
        let request = Request::read(&mut request.as_bytes());
        let mut out = Vec::new();
        hub.route(&request.ok().flatten().unwrap(), &mut out)
            .unwrap();
        let text = String::from_utf8(out).unwrap();
        let status = text[9..12].parse().unwrap();
        (status, text.split("\r\n\r\n").nth(1).unwrap().to_string())
    }

    #[test]
    fn a_websocket_is_for_those_who_may_and_for_the_realtime_api() {
        let hub = |key: Option<&str>| {
            let open = Box::new(|_: &str| Err("no model is here".to_string()));
            let models = vec![("a".to_string(), "a".to_string())];
            // One of two keys, where it needs any.
            let keys = key.map(|key| vec!["another".to_string(), key.to_string()]);
            let hub = Arc::new(Hub::new(models, open, 1, keys.unwrap_or_default()));
            let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let port = listener.local_addr().unwrap().port();
            std::thread::spawn(move || hub.run(listener));
            port
        };
        let (free, kept) = (hub(None), hub(Some("secret")));
        let own = format!("Origin: http://localhost:{free}");
        // The last step that a connection comes to is the model.
        for (port, path, headers, status) in [
            (free, "/v1/realtime", vec![], 404),
            (free, "/v1/chat/completions", vec![], 404),
            (free, "/v1/realtime", vec![&own[..]], 404),
            (
                free,
                "/v1/realtime",
                vec!["Origin: https://example.com"],
                403,
            ),
            (kept, "/v1/realtime", vec![], 401),
            (
                kept,
                "/v1/realtime",
                vec!["Authorization: Bearer wrong"],
                401,
            ),
            (
                kept,
                "/v1/realtime",
                vec!["Authorization: Bearer secret"],
                404,
            ),
            (
                kept,
                "/v1/realtime",
                vec![
                    "Origin: https://example.com",
                    "Sec-WebSocket-Protocol: realtime, openai-insecure-api-key.secret",
                ],
                404,
            ),
        ] {
            let line = Line::open(port, path, &headers);
            let expected = format!("HTTP/1.1 {status} ");
            assert!(
                line.status.starts_with(&expected),
                "{path} {headers:?} {}",
                line.status
            );
        }
    }

    #[test]
    fn others_are_answered_while_a_model_loads() {
        use std::sync::mpsc;
        let (loads, began) = mpsc::channel();
        let (go_on, may) = mpsc::channel::<()>();
        // Loading takes until the test says so.
        let (loads, may) = (Mutex::new(loads), Mutex::new(may));
        let open = Box::new(move |name: &str| {
            loads.lock().unwrap().send(name.to_string()).unwrap();
            may.lock().unwrap().recv().unwrap();
            Err(format!("{name} is broken"))
        });
        let names = ["a", "b"].map(|name| (name.to_string(), name.to_string()));
        let hub = &Hub::new(names.to_vec(), open, 2, Vec::new());
        std::thread::scope(|scope| {
            let load = |name: &'static str| {
                scope.spawn(move || {
                    let body = format!("{{\"model\":\"{name}\"}}");
                    ask(hub, "POST", "/v1/completions", &body).0
                })
            };
            let first = load("a");
            assert_eq!(began.recv().unwrap(), "a");
            let second = load("b");
            for path in ["/health", "/metrics", "/v1/models", "/api/tags", "/"] {
                assert_eq!(ask(hub, "GET", path, "").0, 200, "{path}");
            }
            // One after another.
            assert!(began.recv_timeout(Duration::from_millis(50)).is_err());
            go_on.send(()).unwrap();
            assert_eq!(first.join().unwrap(), 404);
            assert_eq!(began.recv().unwrap(), "b");
            go_on.send(()).unwrap();
            assert_eq!(second.join().unwrap(), 404);
        });
    }

    #[test]
    fn a_request_that_is_too_large_is_told_so() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let hub = Hub::new(Vec::new(), Box::new(|_| Err(String::new())), 1, Vec::new());
        std::thread::scope(|scope| {
            scope.spawn(|| hub.connection(listener.accept().unwrap().0));
            let mut client = TcpStream::connect(address).unwrap();
            let length = http::MAX_BODY + 1;
            let head = format!("POST /v1/completions HTTP/1.1\r\ncontent-length: {length}\r\n\r\n");
            client.write_all(head.as_bytes()).unwrap();
            // It sends all of it before it reads, as most clients do.
            let piece = vec![b' '; 1 << 20];
            for _ in 0..length / piece.len() {
                client.write_all(&piece).unwrap();
            }
            let mut response = String::new();
            client.read_to_string(&mut response).unwrap();
            assert!(response.starts_with("HTTP/1.1 413"), "{response}");
        });
    }

    #[test]
    fn a_model_that_cannot_be_loaded_says_why() {
        let names = ["a", "b"].map(|name| (format!("/models/{name}.gguf"), name.to_string()));
        let open = Box::new(|name: &str| Err(format!("{name} is broken")));
        let hub = Hub::new(names.to_vec(), open, 1, Vec::new());
        let (status, body) = ask(&hub, "GET", "/v1/models", "");
        assert_eq!(status, 200);
        assert!(
            body.contains("\"unloaded\"") && body.contains("\"b\""),
            "{body}"
        );
        let chat = |model: &str| {
            let body = format!("{{\"model\": \"{model}\"}}");
            ask(&hub, "POST", "/v1/chat/completions", &body)
        };
        let (status, body) = chat("a");
        assert_eq!(status, 404);
        assert!(body.contains("/models/a.gguf is broken"), "{body}");
        let (_, body) = chat("c");
        assert!(body.contains("It has: a, b"), "{body}");
        assert_eq!(ask(&hub, "POST", "/health", "").0, 405);
        assert_eq!(ask(&hub, "GET", "/v1/realtime", "").0, 426);
    }
}
