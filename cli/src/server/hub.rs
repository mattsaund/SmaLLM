//! The models of a server, which are loaded when a request wants them.
//!
//! | Method | Path           | Purpose                            |
//! |--------|----------------|------------------------------------|
//! | GET    | `/health`      | Whether the work gets anywhere, see `watch/`. |
//! | GET    | `/v1/models`   | Names the models.                  |
//! | GET    | `/metrics`     | What the loaded ones did.          |
//! | GET    | `/v1/realtime` | A conversation over a WebSocket, see `realtime/`. |
//! | GET    | `/api/tags`    | Names them for Ollama's clients, as do `/api/ps`, `/api/version` and `/`. |
//! | POST   | `/api/pull`    | Downloads one, see `library.rs`. `/api/copy` and `/api/delete` too. |
//! | POST   | `/api/create`  | Makes one of another or of files, see `create.rs`. |
//! | any    | anything else  | For a model, see `api.rs`.         |
//!
//! With one model, every request is for it, whatever name it gives. With
//! several, a request's `model` says which. Weights are read in place, so
//! loading takes milliseconds, and a loaded model costs what its contexts
//! hold. The one that rested longest makes room for another. Models are loaded
//! one after another, and the list of them stays free for others meanwhile.
//! One that nobody uses for as long as `--unload-after` says is unloaded, and so is
//! one that a request of Ollama's API gives less time. See `idle.rs`.
//!
//! A server that was not started for certain models has all that are in the folder for
//! downloads. It looks there again whenever somebody asks for the list, or for a model
//! that it does not know.

use std::io::{BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use smallm::json::Json;
use smallm::pulse;

use super::about::About;
use super::api::{Server, send_error, send_json};
use super::create;
use super::form;
use super::http::{self, Client, Request};
use super::idle::Stay;
use super::library;
use super::ollama;
use super::pool::Pool;
use super::realtime;
use super::websocket;
use crate::commands::pull;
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

/// What a client without the right key hears.
const NO_KEY: &str = "missing or wrong API key";

/// Loads the model with a name.
pub type Open = Box<dyn Fn(&str) -> Result<Server, String> + Send + Sync>;

/// One model.
struct Entry {
    /// What it is loaded by.
    name: String,
    /// The name clients see.
    id: String,
    server: Option<Arc<Server>>,
    /// When it was used last, counted in requests.
    used: u64,
    /// Since when nobody uses it, and how long it then stays loaded.
    rests: Instant,
    stay: Stay,
    /// What it said of itself when it was unloaded, for those who only ask how it is.
    props: Option<Json>,
    /// What lists tell of its files, once somebody has asked.
    about: Option<Arc<About>>,
    /// When its file was changed last, for one in the folder of the models.
    changed: Option<SystemTime>,
}

impl Entry {
    fn new(name: String, id: String, stay: Stay) -> Entry {
        Entry {
            name,
            id,
            server: None,
            used: 0,
            rests: Instant::now(),
            stay,
            props: None,
            about: None,
            changed: None,
        }
    }

    /// Whether it is loaded and nobody uses it.
    fn is_idle(&self) -> bool {
        let server = self.server.as_ref();
        server.is_some_and(|server| Arc::strong_count(server) == 1)
    }

    /// When it is to be unloaded, if it is loaded and nobody uses it until then.
    fn end(&self) -> Option<Instant> {
        self.is_idle().then(|| self.stay.end(self.rests)).flatten()
    }

    /// Ends that it is loaded. Whoever uses it still has it. What this returns should be
    /// dropped when the list is free again, as that takes a moment.
    fn unload(&mut self) -> Option<Arc<Server>> {
        let server = self.server.take()?;
        eprintln!("unloading {}", self.id);
        self.props = Some(server.props(true));
        Some(server)
    }
}

/// A model that somebody uses. Its rest begins when this is gone.
pub struct Used<'h> {
    hub: &'h Hub,
    server: Option<Arc<Server>>,
    /// Whether it works, and is not only asked how it is.
    works: bool,
}

impl Deref for Used<'_> {
    type Target = Server;

    fn deref(&self) -> &Server {
        self.server.as_deref().expect("it is there until the end")
    }
}

impl Drop for Used<'_> {
    fn drop(&mut self) {
        let Some(server) = self.server.take() else {
            return;
        };
        let mut entries = self.hub.entries();
        let own = entries.iter_mut().find(|entry| {
            let listed = entry.server.as_ref();
            listed.is_some_and(|listed| Arc::ptr_eq(listed, &server))
        });
        // It is freed here if it was taken off the list meanwhile.
        let last = match own {
            Some(entry) => {
                if self.works {
                    entry.rests = Instant::now();
                }
                drop(server);
                None
            }
            None => Some(server),
        };
        drop(entries);
        drop(last);
        self.hub.rested.notify_one();
    }
}

/// What a request says of the model that it is for.
#[derive(Default)]
struct Asks {
    /// Which one it is.
    name: Option<String>,
    /// How long it stays loaded afterwards.
    stay: Option<Stay>,
    /// Whether nothing is asked of it, and it is only to be loaded or unloaded.
    is_empty: bool,
}

/// Every model of a server.
pub struct Hub {
    /// Nobody holds these for longer than a look takes.
    entries: Mutex<Vec<Entry>>,
    /// Told when a model is not in use any more, or is to go.
    rested: Condvar,
    /// How long a model stays loaded that nobody uses, if no request says so.
    stay: Stay,
    /// Whose turn it is to load a model.
    loading: Mutex<()>,
    /// Whether there is one model only, and stays the only one.
    single: bool,
    /// The folder of the models, for a server that has all that are in it.
    folder: Option<PathBuf>,
    /// Whether everybody may change what is in there.
    managed_by_all: bool,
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

    fn is_here(&self) -> bool {
        self.0.is_here()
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
        let stay = Stay::ForGood;
        let entries = models
            .into_iter()
            .map(|(name, id)| Entry::new(name, id, stay));
        Hub {
            entries: Mutex::new(entries.collect()),
            rested: Condvar::new(),
            stay,
            loading: Mutex::new(()),
            single,
            folder: None,
            managed_by_all: false,
            open,
            most,
            api_keys,
            connections: AtomicUsize::new(0),
            requests: AtomicUsize::new(0),
        }
    }

    /// A server of all models in `folder`, also of those that come later. With
    /// `managed_by_all` every client may download and delete some.
    pub fn of_folder(
        folder: PathBuf,
        open: Open,
        most: usize,
        api_keys: Vec<String>,
        managed_by_all: bool,
    ) -> Hub {
        // What was sent to it once, and never became a model.
        create::clean(&folder.join(create::UPLOADS));
        let hub = Hub {
            single: false,
            folder: Some(folder),
            managed_by_all,
            ..Hub::new(Vec::new(), open, most, api_keys)
        };
        hub.look_again();
        hub
    }

    /// The same server, which unloads a model that nobody has used for this long.
    pub fn unloading_after(mut self, stay: Stay) -> Hub {
        self.stay = stay;
        self.entries()
            .iter_mut()
            .for_each(|entry| entry.stay = stay);
        self
    }

    fn entries(&self) -> MutexGuard<'_, Vec<Entry>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// How many models there are.
    pub fn count(&self) -> usize {
        self.entries().len()
    }

    pub(super) fn folder(&self) -> Option<&Path> {
        self.folder.as_deref()
    }

    pub(super) fn has_keys(&self) -> bool {
        !self.api_keys.is_empty()
    }

    pub(super) fn is_managed_by_all(&self) -> bool {
        self.managed_by_all
    }

    /// Looks which models are in the folder now. One that is gone or has changed is unloaded
    /// once nobody uses it any more.
    pub(super) fn look_again(&self) {
        let Some(folder) = &self.folder else {
            return;
        };
        let here = models::list(folder);
        let is_of = |entry: &Entry, model: &models::Entry| {
            Path::new(&entry.name) == model.path && entry.changed == model.changed
        };
        let mut entries = self.entries();
        let known = std::mem::take(&mut *entries);
        let (mut kept, gone): (Vec<Entry>, Vec<Entry>) = known
            .into_iter()
            .partition(|entry| here.iter().any(|model| is_of(entry, model)));
        for model in here {
            if !kept.iter().any(|entry| is_of(entry, &model)) {
                let name = model.path.to_string_lossy().into_owned();
                kept.push(Entry {
                    changed: model.changed,
                    ..Entry::new(name, model.name, self.stay)
                });
            }
        }
        kept.sort_by(|a, b| a.id.cmp(&b.id));
        *entries = kept;
        drop(entries);
        // Unloading takes a moment, which the others need not wait for.
        drop(gone);
    }

    /// Takes the model at `path` off the list, and unloads it unless it is in use.
    pub(super) fn forget(&self, path: &Path) {
        let mut entries = self.entries();
        let at = entries.iter().position(|e| Path::new(&e.name) == path);
        let gone = at.map(|at| entries.remove(at));
        drop(entries);
        drop(gone);
    }

    /// The file of the model with this name, if it is here. With `in_part` a part of the
    /// name is enough if it singles one out.
    pub(super) fn path_of(&self, name: &str, in_part: bool) -> Option<PathBuf> {
        self.look_again();
        let entries = self.entries();
        let index = self.choose(&entries, name, in_part)?;
        Some(PathBuf::from(&entries[index].name))
    }

    /// Which entry `name` stands for: one that is called so, or was downloaded from there,
    /// or with `in_part` the only one in whose name it is.
    fn choose(&self, entries: &[Entry], name: &str, in_part: bool) -> Option<usize> {
        let ids: Vec<&str> = entries.iter().map(|entry| &entry.id[..]).collect();
        let of_place = || {
            let path = pull::find(self.folder()?, name)?;
            let own = entries.iter().position(|e| Path::new(&e.name) == path);
            // Its settings may be in a Modelfile, which stands for it then.
            own.or_else(|| is_called(&ids, &models::name_of(&path)))
        };
        let whole = is_called(&ids, name).or_else(of_place);
        whole.or_else(|| match in_part {
            // The only model of a server is meant by every name.
            true if self.single => Some(0),
            true => has_part(&ids, name),
            false => None,
        })
    }

    /// The list, and where in it the model is that a request wants. A part of a name is
    /// enough if it singles one out, and without a name there has to be one only.
    fn find(&self, wanted: Option<&str>) -> Result<(MutexGuard<'_, Vec<Entry>>, usize), String> {
        let mut entries = self.entries();
        let choose = |entries: &[Entry]| self.choose(entries, wanted?, true);
        let mut chosen = choose(&entries);
        if chosen.is_none() && self.folder.is_some() {
            // It may have come since.
            drop(entries);
            self.look_again();
            entries = self.entries();
            chosen = choose(&entries);
        }
        // With one model every name is for it.
        let only = (entries.len() == 1).then_some(0);
        let Some(index) = chosen.or(only) else {
            let what = match wanted {
                Some(wanted) => format!("'{wanted}' is not one model of this server"),
                None => "the request names no model".to_string(),
            };
            let ids: Vec<&str> = entries.iter().map(|entry| &entry.id[..]).collect();
            return Err(match ids.is_empty() {
                true => format!("{what}. It has none yet"),
                false => format!("{what}. It has: {}", ids.join(", ")),
            });
        };
        Ok((entries, index))
    }

    /// The model that a request wants, loaded.
    pub fn model(&self, wanted: Option<&str>) -> Result<Used<'_>, String> {
        self.take(wanted, None, true)
    }

    /// The same for one that says how long the model stays loaded afterwards, or that only
    /// asks how it is and gives it no work.
    fn take(
        &self,
        wanted: Option<&str>,
        stay: Option<Stay>,
        works: bool,
    ) -> Result<Used<'_>, String> {
        let used = |server: &Arc<Server>| Used {
            hub: self,
            server: Some(Arc::clone(server)),
            works,
        };
        let (mut entries, index) = self.find(wanted)?;
        let newest = entries.iter().map(|entry| entry.used).max().unwrap_or(0);
        let entry = &mut entries[index];
        entry.used = newest + 1;
        if works {
            entry.stay = stay.unwrap_or(self.stay);
        }
        if let Some(server) = &entry.server {
            return Ok(used(server));
        }
        let (name, id) = (entry.name.clone(), entry.id.clone());
        drop(entries);
        let _turn = pulse::lock(&self.loading);
        // Whoever had the turn before may have wanted the same one.
        let mut entries = self.entries();
        let own = entries.iter().find(|entry| entry.name == name);
        if let Some(server) = own.and_then(|entry| entry.server.as_ref()) {
            return Ok(used(server));
        }
        // Room for it first. A model that answers a request stays.
        let mut unloaded = Vec::new();
        while entries.iter().filter(|e| e.server.is_some()).count() >= self.most {
            let idle = entries.iter_mut().filter(|entry| entry.is_idle());
            match idle.min_by_key(|entry| entry.used) {
                Some(entry) => unloaded.extend(entry.unload()),
                None => break,
            }
        }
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
        // The list may be another one by now, and the model may even be gone.
        let mut entries = self.entries();
        if let Some(own) = entries.iter_mut().find(|entry| entry.name == name) {
            own.server = Some(Arc::clone(&server));
            own.rests = Instant::now();
        }
        Ok(used(&server))
    }

    /// Unloads the model that a request names, or has it go once it is not in use any more.
    /// Returns what clients call it.
    fn let_go(&self, wanted: Option<&str>) -> Result<String, String> {
        let (mut entries, index) = self.find(wanted)?;
        entries[index].stay = Stay::NOT;
        let id = entries[index].id.clone();
        drop(entries);
        self.unload_rested();
        Ok(id)
    }

    /// Unloads the models that nobody has used for as long as they stay.
    fn unload_rested(&self) {
        // Whoever loads one after this finds the memory of the others free.
        let _turn = pulse::lock(&self.loading);
        let now = Instant::now();
        let mut entries = self.entries();
        let rested = entries
            .iter_mut()
            .filter(|entry| entry.end().is_some_and(|end| end <= now));
        let unloaded: Vec<Arc<Server>> = rested.filter_map(Entry::unload).collect();
        drop(entries);
        drop(unloaded);
    }

    /// Unloads each model when its time has come, until the process ends.
    fn keep_unloading(&self) {
        let mut entries = self.entries();
        loop {
            let now = Instant::now();
            entries = match entries.iter().filter_map(Entry::end).min() {
                None => {
                    let woken = self.rested.wait(entries);
                    woken.unwrap_or_else(PoisonError::into_inner)
                }
                Some(end) if end > now => {
                    let woken = self.rested.wait_timeout(entries, end - now);
                    woken.unwrap_or_else(PoisonError::into_inner).0
                }
                Some(_) => {
                    drop(entries);
                    self.unload_rested();
                    self.entries()
                }
            };
        }
    }

    /// Has a request for a model watched for as long as the result lives.
    pub(super) fn watched(&self, request: &Request) -> Working<'static> {
        let number = self.requests.fetch_add(1, Ordering::Relaxed) + 1;
        let name = format!("request {number} ({})", request.path);
        WATCH.begin(Kind::Request, name)
    }

    /// Accepts connections until the process ends.
    pub fn run(self: Arc<Hub>, listener: TcpListener) {
        let hub = Arc::clone(&self);
        let unloads = std::thread::Builder::new().name("smallm-idle".to_string());
        // Without it all models stay loaded.
        let _ = unloads.spawn(move || hub.keep_unloading());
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
        let read = Request::read_head(&mut reader).and_then(|request| {
            let Some(mut request) = request else {
                return Ok(None);
            };
            // A file goes to the drive while it comes in.
            if !Hub::receives(&request) {
                request.read_body(&mut reader, &mut writer)?;
            }
            Ok(Some(request))
        });
        let outcome = match read {
            Ok(Some(request)) if websocket::is_wanted(&request) => {
                self.upgrade(&request, reader, writer.0)
            }
            Ok(Some(request)) if Hub::receives(&request) => {
                let received = match self.admits(sent_key(&request)) {
                    true => self.receive(&request, &mut reader, &mut writer),
                    false => send_error(&mut writer, 401, NO_KEY),
                };
                let _ = writer.0.shutdown(Shutdown::Write);
                hear_out(reader);
                received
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
            return send_error(out, 401, NO_KEY);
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
    pub(super) fn route(&self, request: &Request, out: &mut impl Client) -> std::io::Result<()> {
        if !self.admits(sent_key(request)) {
            return send_error(out, 401, NO_KEY);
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
            (_, path) if Hub::manages(path) => {
                let work = self.watched(request);
                let answered = self.manage(request, out);
                drop(work);
                WATCH.done();
                answered
            }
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
                let works = request.method == "POST" && request.path != "/api/show";
                let _work = works.then(|| self.watched(request));
                let answered = self.hand_over(request, out, works);
                if works {
                    WATCH.done();
                }
                answered
            }
        }
    }

    /// Hands a request to the model that it is for. One that asks nothing of it is
    /// answered here, and so is a look at one that is unloaded.
    fn hand_over(
        &self,
        request: &Request,
        out: &mut impl Client,
        works: bool,
    ) -> std::io::Result<()> {
        let path = &request.path[..];
        let is_ollama = path.starts_with("/api/");
        let asks = match self.asks(request) {
            Ok(asks) => asks,
            Err(message) => return ollama::refuse(out, 400, &message),
        };
        let name = asks.name.as_deref();
        let refuse = |out: &mut _, message: &str| match is_ollama {
            // Its programs look for these words.
            true => ollama::refuse(out, 404, &format!("model not found: {message}")),
            false => send_error(out, 404, message),
        };
        if asks.is_empty && asks.stay == Some(Stay::NOT) {
            return match self.let_go(name) {
                Ok(id) => ollama::answer_nothing(out, path, &id, "unload"),
                Err(message) => refuse(out, &message),
            };
        }
        if (&request.method[..], path) == ("GET", "/props") {
            // Whoever looks now and then does not keep it loaded.
            if let Some(props) = self.props_of_unloaded(name) {
                return send_json(out, 200, &props);
            }
        }
        match self.take(name, asks.stay, works) {
            Ok(server) if asks.is_empty => {
                ollama::answer_nothing(out, path, &server.model_id, "load")
            }
            Ok(server) => server.route(request, out),
            Err(message) => refuse(out, &message),
        }
    }

    /// What a request says of its model, as far as that matters.
    fn asks(&self, request: &Request) -> Result<Asks, String> {
        let is_ollama = request.method == "POST" && request.path.starts_with("/api/");
        let mut asks = Asks::default();
        if self.single && !is_ollama {
            return Ok(asks);
        }
        asks.name = request.query_value("model").map(str::to_string);
        if asks.name.is_none() && form::is_form(request) {
            let form = form::read(request).ok();
            asks.name = form.and_then(|form| form::text(&form, "model"));
        } else if asks.name.is_none() || is_ollama {
            let body = std::str::from_utf8(&request.body).ok();
            // What is wrong with it is told when it is read for its answer.
            let Some(body) = body.and_then(|body| Json::parse(body).ok()) else {
                return Ok(asks);
            };
            // Ollama's program asks what a model is by `name`, and leaves `model` empty.
            let members: &[&str] = if is_ollama {
                &["model", "name"]
            } else {
                &["model"]
            };
            let named = library::named(&body, members);
            asks.name = asks.name.or(named.map(str::to_string));
            if is_ollama {
                (asks.stay, asks.is_empty) = ollama::wishes(&request.path, &body)?;
            }
        }
        Ok(asks)
    }

    /// What the model that a request wants said of itself, if it was unloaded since.
    fn props_of_unloaded(&self, wanted: Option<&str>) -> Option<Json> {
        let (entries, index) = self.find(wanted).ok()?;
        let entry = &entries[index];
        match entry.server {
            Some(_) => None,
            None => entry.props.clone(),
        }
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
        self.look_again();
        self.look_into_files(loaded);
        let entries = self.entries();
        let models = entries.iter().filter_map(|entry| {
            let state = match &entry.server {
                Some(server) if loaded => Some(ollama::Loaded {
                    stays: match (entry.stay, entry.end()) {
                        (Stay::ForGood, _) => Duration::MAX,
                        (_, Some(end)) => end.saturating_duration_since(Instant::now()),
                        // It is in use. Its time begins afterwards.
                        (Stay::For(time), None) => time,
                    },
                    on_gpus: server.pool.as_ref().map_or(0.0, Pool::on_gpus),
                    context: server.pool.as_ref().map_or(0, Pool::n_ctx),
                }),
                None if loaded => return None,
                _ => None,
            };
            Some(ollama::entry(&entry.id, entry.about.as_ref()?, state))
        });
        Json::object([("models", Json::Array(models.collect()))])
    }

    /// Finds out what lists tell of all models, or of those that are loaded. A file is only
    /// read when it is new or has changed, and the list of models is free meanwhile.
    fn look_into_files(&self, loaded: bool) {
        let entries = self.entries();
        let wanted = entries
            .iter()
            .filter(|entry| !loaded || entry.server.is_some());
        let wanted: Vec<(String, Option<Arc<About>>)> = wanted
            .map(|entry| (entry.name.clone(), entry.about.clone()))
            .collect();
        drop(entries);
        for (name, about) in wanted {
            let files = models::sources(Path::new(&name));
            if about.is_some_and(|about| about.is_of(&files)) {
                continue;
            }
            let about = Arc::new(About::read(&files));
            let mut entries = self.entries();
            if let Some(entry) = entries.iter_mut().find(|entry| entry.name == name) {
                entry.about = Some(about);
            }
        }
    }

    /// The models, and which of them are loaded.
    fn list(&self) -> Json {
        self.look_again();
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

/// The one of the models named `ids` in whose name this is, if there is one only.
fn has_part(ids: &[&str], part: &str) -> Option<usize> {
    let part = models::plain(part);
    let mut having = (0..ids.len()).filter(|&at| ids[at].to_lowercase().contains(&part));
    having.next().filter(|_| having.next().is_none())
}

/// The one of the models named `ids` that has this name.
fn is_called(ids: &[&str], wanted: &str) -> Option<usize> {
    let wanted = models::plain(wanted);
    ids.iter().position(|id| id.to_lowercase() == wanted)
}

#[cfg(test)]
mod tests {
    use super::super::testing::{self, Line};
    use super::*;

    #[test]
    fn requests_find_their_model() {
        let ids = ["Qwen3-0.6B-Q4_K_M", "Qwen3-Embedding", "Llama-3.2-1B"];
        // The models only say which one was opened.
        let hub = |ids: &[&str]| {
            let open = Box::new(|name: &str| Err(format!("opened {name}")));
            let models = ids.iter().map(|id| (id.to_string(), id.to_string()));
            Hub::new(models.collect(), open, 1, Vec::new())
        };
        let asked = |hub: &Hub, wanted: Option<&str>| {
            let said = hub.model(wanted).err().unwrap();
            let name = said.strip_prefix("opened ")?;
            ids.iter().position(|id| *id == name)
        };
        for (wanted, expected) in [
            (Some("qwen3-0.6b-q4_k_m"), Some(0)),
            (Some("Qwen3-Embedding.gguf"), Some(1)),
            (Some("llama"), Some(2)),
            (Some("Llama-3.2-1B:latest"), Some(2)),
            (Some("llama-3.2:1b"), Some(2)),
            (Some("0.6b"), Some(0)),
            (Some("qwen3"), None),
            (Some("mistral"), None),
            (None, None),
        ] {
            assert_eq!(asked(&hub(&ids), wanted), expected, "{wanted:?}");
        }
        // A server of one model takes any name.
        assert_eq!(asked(&hub(&ids[..1]), Some("gpt-4o")), Some(0));
        assert_eq!(asked(&hub(&ids[..1]), None), Some(0));
        assert_eq!(asked(&hub(&[]), None), None);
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

    /// A server of two small models that are in a folder of their own, which counts how
    /// often one is loaded.
    fn of_small_models(folder: &str, stay: Stay) -> (Arc<Hub>, PathBuf, Arc<AtomicUsize>) {
        let name = format!("smallm-hub-{folder}-{}", std::process::id());
        let folder = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&folder).unwrap();
        for name in ["one", "two"] {
            let path = folder.join(format!("{name}.gguf"));
            std::fs::write(path, testing::small_model()).unwrap();
        }
        let loaded = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&loaded);
        let open = Box::new(move |name: &str| {
            count.fetch_add(1, Ordering::Relaxed);
            Ok(testing::server(Path::new(name), 64))
        });
        let hub = Hub::of_folder(folder.clone(), open, 2, Vec::new(), false);
        let hub = Arc::new(hub.unloading_after(stay));
        let unloads = Arc::clone(&hub);
        std::thread::spawn(move || unloads.keep_unloading());
        (hub, folder, loaded)
    }

    /// The models that are loaded, by what Ollama's API says of them.
    fn running(hub: &Hub) -> Vec<Json> {
        let (status, body) = ask(hub, "GET", "/api/ps", "");
        assert_eq!(status, 200);
        let body = Json::parse(&body).unwrap();
        body.get("models")
            .and_then(Json::as_array)
            .unwrap()
            .to_vec()
    }

    #[test]
    fn a_model_that_nobody_uses_is_unloaded() {
        let stay = Stay::For(Duration::from_millis(80));
        let (hub, folder, loaded) = of_small_models("rest", stay);
        let wait = |wanted: usize| {
            let began = Instant::now();
            while running(&hub).len() != wanted {
                assert!(began.elapsed() < Duration::from_secs(20), "it stays");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let write = |model: &str| {
            let body = format!(r#"{{"model": "{model}", "prompt": "a", "max_tokens": 2}}"#);
            let (status, body) = ask(&hub, "POST", "/v1/completions", &body);
            assert_eq!(status, 200, "{body}");
        };
        write("one");
        assert_eq!(loaded.load(Ordering::Relaxed), 1);
        wait(0);
        // Whoever asks how it is does not wake it, and hears what it was.
        let (status, props) = ask(&hub, "GET", "/props?model=one", "");
        assert!(
            status == 200 && props.contains(r#""is_sleeping":true"#),
            "{props}"
        );
        assert!(props.contains(r#""model_alias":"one""#), "{props}");
        assert_eq!(loaded.load(Ordering::Relaxed), 1);
        // One that is in use stays, and others go meanwhile.
        let used = hub.model(Some("one")).unwrap();
        write("two");
        wait(1);
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(running(&hub).len(), 1);
        let (_, props) = ask(&hub, "GET", "/props?model=one", "");
        assert!(props.contains(r#""is_sleeping":false"#), "{props}");
        drop(used);
        wait(0);
        assert_eq!(loaded.load(Ordering::Relaxed), 3);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_request_of_ollama_says_how_long_its_model_stays() {
        let (hub, folder, loaded) = of_small_models("stay", Stay::ForGood);
        let ask = |path: &str, body: &str| {
            let (status, body) = ask(&hub, "POST", path, body);
            (status, Json::parse(&body).unwrap())
        };
        let text = |body: &Json, name: &str| {
            let text = body.get(name).and_then(Json::as_str);
            text.map(str::to_string).unwrap_or_default()
        };
        // Without a question it is only loaded.
        let (status, body) = ask("/api/generate", r#"{"model": "one"}"#);
        assert_eq!((status, &text(&body, "done_reason")[..]), (200, "load"));
        assert_eq!(body.get("response"), Some(&Json::string("")));
        let known = running(&hub);
        assert_eq!(known.len(), 1);
        assert_eq!(text(&known[0], "name"), "one");
        assert_eq!(text(&known[0], "digest").len(), 64);
        assert_eq!(known[0].get("context_length"), Some(&Json::Number(64.0)));
        let details = known[0].get("details").unwrap();
        assert_eq!(text(details, "family"), "llama");
        assert_eq!(text(details, "quantization_level"), "F32");
        // Its own program names a model so to ask about it.
        let (status, body) = ask("/api/show", r#"{"model": "", "name": "one"}"#);
        assert_eq!((status, body.get("details").is_some()), (200, true));
        // For good is a time that is far away.
        let years = |model: &Json| text(model, "expires_at")[..4].parse::<u32>().unwrap();
        let now = ollama::now()[..4].parse::<u32>().unwrap();
        assert!(years(&known[0]) > now + 90);

        // Its time counts from the end of the answer.
        let (status, body) = ask(
            "/api/generate",
            r#"{"model": "one", "prompt": "Hi", "raw": true, "stream": false,
                "keep_alive": "2h", "options": {"num_predict": 3, "temperature": 0}}"#,
        );
        assert_eq!(status, 200, "{}", body.to_text());
        assert_eq!(body.get("eval_count"), Some(&Json::Number(3.0)));
        assert!(years(&running(&hub)[0]) <= now + 1);
        // The next request that says nothing has the time of the server again.
        ask("/api/chat", r#"{"model": "one", "messages": []}"#);
        assert!(years(&running(&hub)[0]) > now + 90);
        assert_eq!(loaded.load(Ordering::Relaxed), 1);

        // Nothing to answer and no time is to unload it.
        let (status, body) = ask(
            "/api/chat",
            r#"{"model": "one", "messages": [], "keep_alive": 0}"#,
        );
        assert_eq!((status, &text(&body, "done_reason")[..]), (200, "unload"));
        let message = body.get("message").unwrap();
        assert_eq!(text(message, "role"), "assistant");
        assert!(running(&hub).is_empty());
        // One that is not loaded need not be loaded for it.
        let (status, _) = ask("/api/generate", r#"{"model": "two", "keep_alive": "0s"}"#);
        assert_eq!((status, loaded.load(Ordering::Relaxed)), (200, 1));

        let (status, body) = ask("/api/generate", r#"{"model": "three", "keep_alive": 0}"#);
        assert!(status == 404 && text(&body, "error").contains("not found"));
        let (status, body) = ask("/api/generate", r#"{"model": "one", "keep_alive": "soon"}"#);
        assert!(status == 400 && text(&body, "error").contains("keep_alive"));
        std::fs::remove_dir_all(&folder).unwrap();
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
    fn a_file_comes_in_on_a_connection() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let folder = testing::folder("connection", &[]);
        let open = Box::new(|_: &str| Err(String::new()));
        let hub = Hub::of_folder(folder.clone(), open, 1, vec!["key".to_string()], false);
        let hash = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";
        let send = |headers: &str, body: &str| {
            std::thread::scope(|scope| {
                scope.spawn(|| hub.connection(listener.accept().unwrap().0));
                let mut client = TcpStream::connect(address).unwrap();
                let line = format!("POST /api/blobs/sha256:{hash} HTTP/1.1");
                write!(client, "{line}\r\n{headers}\r\n{body}").unwrap();
                let mut response = String::new();
                client.read_to_string(&mut response).unwrap();
                response
            })
        };
        let refused = send("content-length: 5\r\n", "hello");
        assert!(refused.starts_with("HTTP/1.1 401"), "{refused}");
        let headers = "authorization: Bearer key\r\ntransfer-encoding: chunked\r\n";
        let taken = send(headers, "5\r\nhello\r\n0\r\n\r\n");
        assert!(taken.starts_with("HTTP/1.1 201"), "{taken}");
        // It is not asked for again, and what comes of it is let go.
        let taken = send(headers, "5\r\nhello\r\n0\r\n\r\n");
        assert!(taken.starts_with("HTTP/1.1 200"), "{taken}");
        std::fs::remove_dir_all(&folder).unwrap();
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
