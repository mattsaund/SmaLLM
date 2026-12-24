//! What the tests of the server's endpoints share: requests, and servers of
//! real models from the folder in `SMALLM_TEST_MODELS`. Tests of those are
//! skipped without them, as the golden tests are.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use smallm::json::Json;
use smallm::{Model, Session, SessionConfig};

use super::api::Server;
use super::http::Request;
use super::hub::Hub;
use super::pool::Pool;

/// A request that sends `body` of the type `kind` to `path`.
pub fn post(path: &str, kind: &str, body: &[u8]) -> Request {
    let head = format!(
        "POST {path} HTTP/1.1\r\ncontent-type: {kind}\r\ncontent-length: {}\r\n\r\n",
        body.len()
    );
    let mut bytes = head.into_bytes();
    bytes.extend_from_slice(body);
    Request::read(&mut &bytes[..]).unwrap().unwrap()
}

/// A model file from `SMALLM_TEST_MODELS`, if it is there.
pub fn test_model(file: &str) -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("SMALLM_TEST_MODELS")?).join(file);
    if !path.is_file() {
        eprintln!("skipped: {file} is not in SMALLM_TEST_MODELS");
        return None;
    }
    Some(path)
}

/// A server of `model` with one context of `n_ctx` tokens.
pub fn server(model: &Path, n_ctx: usize) -> Server {
    adapted_server(model, &[], 1, n_ctx)
}

/// A server of `model` with LoRA adapters and `parallel` contexts, each
/// conversation in one of its own.
pub fn adapted_server(model: &Path, lora: &[PathBuf], parallel: usize, n_ctx: usize) -> Server {
    let mut model = Model::load(model).unwrap();
    for adapter in lora {
        model.load_adapter(adapter, 1.0).unwrap();
    }
    let model = Arc::new(model);
    let config = SessionConfig {
        n_ctx,
        threads: 4,
        ..Default::default()
    };
    let session = Session::new(model.clone(), config).unwrap();
    let template = model.chat_format();
    Server::new(model, Pool::new(session, parallel, parallel > 1), template)
}

/// Sends `body` of the type `kind` to `path`: the status, the type and the
/// body of the response.
pub fn ask(server: &Server, path: &str, kind: &str, body: &[u8]) -> (u16, String, Vec<u8>) {
    let mut out = Vec::new();
    server.route(&post(path, kind, body), &mut out).unwrap();
    let split = out.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head = String::from_utf8_lossy(&out[..split]).into_owned();
    let kind = head.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.eq_ignore_ascii_case("content-type")
            .then(|| value.trim().to_string())
    });
    (
        head[9..12].parse().unwrap(),
        kind.unwrap_or_default(),
        out[split + 4..].to_vec(),
    )
}

/// Serves `server` on a port of this machine, for as long as the tests run.
/// Returns the port.
pub fn listen(server: Server, api_key: Option<&str>) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = Mutex::new(Some(server));
    let open = move |_: &str| {
        let server = server.lock().unwrap().take();
        server.ok_or("it was opened before".to_string())
    };
    let models = vec![("model".to_string(), "model".to_string())];
    let hub = Hub::new(models, Box::new(open), 1, api_key.map(str::to_string));
    std::thread::spawn(move || Arc::new(hub).run(listener));
    port
}

/// The other end of a WebSocket.
pub struct Line {
    stream: BufReader<TcpStream>,
    /// The first line of the response.
    pub status: String,
}

impl Line {
    /// Connects to `path` with `headers`, each a line without its end.
    pub fn open(port: u16, path: &str, headers: &[&str]) -> Line {
        let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let mut head = format!(
            "GET {path} HTTP/1.1\r\nHost: localhost:{port}\r\nUpgrade: websocket\r\n\
             Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        );
        for header in headers {
            head.push_str(header);
            head.push_str("\r\n");
        }
        head.push_str("\r\n");
        (&stream).write_all(head.as_bytes()).unwrap();
        let mut stream = BufReader::new(stream);
        let mut lines = Vec::new();
        loop {
            let mut line = String::new();
            stream.read_line(&mut line).unwrap();
            match line.trim_end() {
                "" => break,
                line => lines.push(line.to_string()),
            }
        }
        let status = lines.swap_remove(0);
        Line { stream, status }
    }

    /// Sends the event `kind` with `members`, which are JSON.
    pub fn send(&mut self, kind: &str, members: &str) {
        let comma = if members.is_empty() { "" } else { "," };
        let event = format!("{{\"type\":\"{kind}\"{comma}{members}}}");
        let mut frame = vec![0x81, 0x80 | 127];
        frame.extend_from_slice(&(event.len() as u64).to_be_bytes());
        // A mask of zeros changes nothing.
        frame.extend_from_slice(&[0; 4]);
        frame.extend_from_slice(event.as_bytes());
        self.stream.get_ref().write_all(&frame).unwrap();
    }

    /// Answers a ping that had `data`, as every client does.
    fn pong(&self, data: &[u8]) {
        let mut frame = vec![0x8a, 0x80 | data.len() as u8, 0, 0, 0, 0];
        frame.extend_from_slice(data);
        self.stream.get_ref().write_all(&frame).unwrap();
    }

    /// Waits for the next event. `None` once the server ended the session.
    pub fn next(&mut self) -> Option<Json> {
        let mut head = [0; 2];
        self.stream.read_exact(&mut head).ok()?;
        let mut long = |bytes: usize| {
            let mut len = [0; 8];
            self.stream.read_exact(&mut len[8 - bytes..]).unwrap();
            u64::from_be_bytes(len) as usize
        };
        let len = match head[1] {
            126 => long(2),
            127 => long(8),
            len => len as usize,
        };
        let mut text = vec![0; len];
        self.stream.read_exact(&mut text).unwrap();
        match head[0] {
            0x81 => Some(Json::parse(std::str::from_utf8(&text).unwrap()).unwrap()),
            // The server asks a client that has been silent for long whether
            // it is still there. On a slow machine an answer takes that long.
            0x89 => {
                self.pong(&text);
                self.next()
            }
            // The only other frame here is the goodbye.
            _ => None,
        }
    }

    /// The events up to the next one of `kind`. There may be no error among
    /// them, unless that is what is waited for.
    pub fn until(&mut self, kind: &str) -> Vec<Json> {
        let mut events = Vec::new();
        loop {
            let event = self.next();
            let event = event.unwrap_or_else(|| panic!("no {kind} came after {events:?}"));
            let is = event
                .get("type")
                .and_then(Json::as_str)
                .unwrap()
                .to_string();
            assert!(is == kind || is != "error", "{}", event.to_text());
            events.push(event);
            if is == kind {
                return events;
            }
        }
    }
}
