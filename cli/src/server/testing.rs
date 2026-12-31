//! What the tests of the server's endpoints share: requests, a small model whose
//! answers have no meaning, and servers of real models from the folder in
//! `SMALLM_TEST_MODELS`. Tests of those are skipped without them, as the golden
//! tests are.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use smallm::json::Json;
use smallm::sha256::Sha256;
use smallm::{Model, Session, SessionConfig};

use super::api::Server;
use super::http::{self, Client, Request, parts};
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

/// A client that is on this machine, or not.
pub struct Asks {
    pub answer: Vec<u8>,
    pub is_here: bool,
}

impl Write for Asks {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.answer.write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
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
pub fn send(hub: &Arc<Hub>, line: &str, headers: &str, body: &str, is_here: bool) -> (u16, String) {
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
pub fn ask_hub(hub: &Arc<Hub>, line: &str, body: &str) -> (u16, String) {
    send(hub, line, "", body, true)
}

/// A repository of the stand-in for Hugging Face.
#[derive(Default)]
pub struct Repo {
    pub files: Vec<(&'static str, Vec<u8>)>,
    /// After how many bytes the connections for files break off, the next one first.
    pub breaks: Vec<usize>,
    /// Whether a file comes in small pieces, 5 KB of it in a second. That is longer than a
    /// test needs to look at a download, and one that is to stop is soon there.
    pub is_slow: bool,
}

static REPOS: Mutex<Vec<(String, Repo)>> = Mutex::new(Vec::new());

/// Puts a repository onto the stand-in for Hugging Face, in the place of the one that has
/// its name. Each test has names of its own.
pub fn publish(name: &str, repo: Repo) {
    let mut repos = REPOS.lock().unwrap();
    repos.retain(|(other, _)| other != name);
    repos.push((name.to_string(), repo));
}

/// Where the stand-in is, for what downloads. No test asks the network for anything.
pub fn hub_address() -> Option<String> {
    static ADDRESS: OnceLock<String> = OnceLock::new();
    let start = || {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                std::thread::spawn(move || hand_out(stream));
            }
        });
        address
    };
    Some(ADDRESS.get_or_init(start).clone())
}

/// Whether there is a program to download with. Small systems may have none.
pub fn has_curl() -> bool {
    let asked = Command::new("curl").arg("--version").output();
    asked.is_ok_and(|output| output.status.success())
}

/// Answers a request to the stand-in: for the files of a repository, or for one of them.
fn hand_out(mut stream: TcpStream) -> std::io::Result<()> {
    let request = Request::read(&mut BufReader::new(stream.try_clone()?));
    let Some(request) = request.ok().flatten() else {
        return Ok(());
    };
    let path = &request.path[1..];
    let mut repos = REPOS.lock().unwrap();
    let at = |repos: &[(String, Repo)], name: &str| repos.iter().position(|(own, _)| own == name);
    let list = path.strip_prefix("api/models/");
    if let Some(name) = list.and_then(|path| path.strip_suffix("/tree/main")) {
        let Some(at) = at(&repos, name) else {
            return http::respond(&mut stream, 404, "text/plain", b"");
        };
        let files = repos[at].1.files.iter().map(|(path, bytes)| {
            let mut sum = Sha256::new();
            sum.update(bytes);
            Json::object([
                ("type", Json::string("file")),
                ("path", Json::string(*path)),
                ("size", Json::Number(bytes.len() as f64)),
                ("lfs", Json::object([("oid", Json::String(sum.finish()))])),
            ])
        });
        let list = Json::Array(files.collect()).to_text();
        return http::respond(&mut stream, 200, "application/json", list.as_bytes());
    }
    let file = path.split_once("/resolve/main/");
    let file = file.and_then(|(name, path)| {
        let at = at(&repos, name)?;
        let repo = &mut repos[at].1;
        let file = repo.files.iter().find(|(own, _)| *own == path)?;
        let most = match request.method == "GET" && !repo.breaks.is_empty() {
            true => repo.breaks.remove(0),
            false => usize::MAX,
        };
        Some((file.1.clone(), most, repo.is_slow))
    });
    drop(repos);
    let Some((bytes, most, is_slow)) = file else {
        return http::respond(&mut stream, 404, "text/plain", b"");
    };
    let start = request.header("range").and_then(|range| {
        let start = range.strip_prefix("bytes=")?.strip_suffix('-')?;
        start.parse::<usize>().ok()
    });
    let rest = &bytes[start.unwrap_or(0)..];
    let status = match start {
        Some(start) => {
            let (last, all) = (bytes.len() - 1, bytes.len());
            format!("206 Partial Content\r\ncontent-range: bytes {start}-{last}/{all}")
        }
        None => "200 OK".to_string(),
    };
    let length = rest.len();
    let head =
        format!("HTTP/1.1 {status}\r\ncontent-length: {length}\r\nconnection: close\r\n\r\n");
    stream.write_all(head.as_bytes())?;
    if request.method == "HEAD" {
        return Ok(());
    }
    let rest = &rest[..rest.len().min(most)];
    for piece in rest.chunks(if is_slow { 512 } else { 1 << 16 }) {
        stream.write_all(piece)?;
        if is_slow {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    Ok(())
}

/// A new folder, with files that are named like models.
pub fn folder(name: &str, files: &[&str]) -> PathBuf {
    let name = format!("smallm-folder-{name}-{}", std::process::id());
    let folder = std::env::temp_dir().join(name);
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    for file in files {
        std::fs::write(folder.join(file), file).unwrap();
    }
    folder
}

/// The files in `folder`, sorted.
pub fn files_in(folder: &Path) -> Vec<String> {
    let entries = std::fs::read_dir(folder).unwrap();
    let name = |entry: std::io::Result<std::fs::DirEntry>| entry.unwrap().file_name();
    let names = entries.map(|entry| name(entry).into_string().unwrap());
    let mut names: Vec<String> = names.collect();
    names.sort();
    names
}

/// The file of a model with one block and a token for each byte, which knows nothing.
pub fn small_model() -> Vec<u8> {
    const WIDTH: usize = 32;
    let text = |text: &str| [&(text.len() as u64).to_le_bytes()[..], text.as_bytes()].concat();
    // An entry has its key, the number of its type, and its value.
    let entry =
        |key: &str, ty: u32, value: &[u8]| [&text(key), &ty.to_le_bytes()[..], value].concat();
    let number = |key: &str, value: u32| entry(key, 4, &value.to_le_bytes());
    let string = |key: &str, value: &str| entry(key, 8, &text(value));
    let bytes = (0..=255).map(|byte| format!("<0x{byte:02X}>"));
    let tokens: Vec<String> = ["<unk>", "<s>", "</s>"]
        .map(str::to_string)
        .into_iter()
        .chain(bytes)
        .collect();
    let mut list = [
        &8u32.to_le_bytes()[..],
        &(tokens.len() as u64).to_le_bytes(),
    ]
    .concat();
    tokens.iter().for_each(|token| list.extend(text(token)));
    let entries = [
        string("general.architecture", "llama"),
        string("general.name", "Small"),
        number("general.file_type", 0),
        number("llama.block_count", 1),
        number("llama.context_length", 64),
        number("llama.embedding_length", WIDTH as u32),
        number("llama.feed_forward_length", WIDTH as u32),
        number("llama.attention.head_count", 2),
        entry(
            "llama.attention.layer_norm_rms_epsilon",
            6,
            &1e-5f32.to_le_bytes(),
        ),
        string("tokenizer.ggml.model", "llama"),
        entry("tokenizer.ggml.tokens", 9, &list),
    ];
    let matrices = [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    ];
    let matrices = matrices.map(|name| (format!("blk.0.{name}.weight"), vec![WIDTH, WIDTH]));
    let norms = ["blk.0.attn_norm", "blk.0.ffn_norm", "output_norm"];
    let norms = norms.map(|name| (format!("{name}.weight"), vec![WIDTH]));
    let mut tensors = vec![("token_embd.weight".to_string(), vec![WIDTH, tokens.len()])];
    tensors.extend(matrices);
    tensors.extend(norms);

    let mut file = b"GGUF".to_vec();
    file.extend(3u32.to_le_bytes());
    file.extend(
        [tensors.len() as u64, entries.len() as u64]
            .map(u64::to_le_bytes)
            .concat(),
    );
    file.extend(entries.concat());
    let mut weights: Vec<u8> = Vec::new();
    for (name, dims) in &tensors {
        file.extend(text(name));
        file.extend((dims.len() as u32).to_le_bytes());
        dims.iter()
            .for_each(|dim| file.extend((*dim as u64).to_le_bytes()));
        file.extend(0u32.to_le_bytes());
        file.extend((weights.len() as u64).to_le_bytes());
        // Any numbers do. All rows have a multiple of 32 bytes.
        let values = (0..dims.iter().product()).map(|at: usize| (at * 7919 % 101) as f32 / 101.0);
        weights.extend(values.flat_map(|value| (value - 0.4).to_le_bytes()));
    }
    file.resize(file.len().next_multiple_of(32), 0);
    file.extend(weights);
    file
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
    let (status, kind, body) = parts(&out).unwrap();
    (status, kind.to_string(), body.to_vec())
}

/// Serves `server` on a port of this machine, for as long as the tests run.
/// Returns the port.
pub fn listen(server: Server, api_key: Option<&str>) -> u16 {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = Mutex::new(Some(server));
    let open = move |_: &str, _: &Hub| {
        let server = server.lock().unwrap().take();
        server.ok_or("it was opened before".to_string())
    };
    let models = vec![("model".to_string(), "model".to_string())];
    let keys = api_key.map(str::to_string).into_iter().collect();
    let hub = Hub::new(models, Box::new(open), 1, keys);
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
