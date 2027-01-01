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
//! | POST   | `/models`      | llama.cpp's way to do such things, see `router.rs`. |
//! | any    | anything else  | For a model, see `api.rs`.         |
//!
//! With one model, every request is for it, whatever name it gives. With
//! several, a request's `model` says which. Weights are read in place, so
//! loading takes milliseconds, and a loaded model costs what its contexts
//! hold. The one that rested longest makes room for another, when there are as
//! many as may be or the memory has no room for one more (`room.rs`). Models are
//! loaded one after another, and the list of them stays free for others meanwhile.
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
use super::http::{self, Client, HeadOnly, Rejection, Request};
use super::idle::Stay;
use super::library;
use super::ollama;
use super::pool::Pool;
use super::realtime;
use super::room::Place;
use super::router::{self, Downloads, News};
use super::websocket;
use crate::commands::pull;
use crate::models;
use crate::presets::{Preset, Presets};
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

/// What the path of one model begins with in OpenAI's API. Its name follows.
const ONE_MODEL: &str = "/v1/models/";

/// What a client without the right key hears.
const NO_KEY: &str = "missing or wrong API key";

/// Loads the model with a name. It may have the hub make room for it first
/// ([`Hub::make_room`]).
pub type Open = Box<dyn Fn(&str, &Hub) -> Result<Server, String> + Send + Sync>;

/// The same with what a file of presets says about the model.
pub type OpenPreset = Box<dyn Fn(&str, &Preset, &Hub) -> Result<Server, String> + Send + Sync>;

/// One model.
struct Entry {
    /// What it is loaded by, or its name in the file of presets if that gave it one. No
    /// other one has it.
    name: String,
    /// The name clients see.
    id: String,
    server: Option<Arc<Server>>,
    /// When it was used last, counted in requests.
    used: u64,
    /// Since when nobody uses it, and how long it then stays loaded. Without a request
    /// that says so it is as long as usual.
    rests: Instant,
    stay: Stay,
    usual: Stay,
    /// What the file of presets says of it, for a server that has one.
    preset: Option<Arc<Preset>>,
    /// What it said of itself when it was unloaded, for those who only ask how it is.
    props: Option<Json>,
    /// What lists tell of its files, once somebody has asked.
    about: Option<Arc<About>>,
    /// When its file was changed last, for one in the folder of the models.
    changed: Option<SystemTime>,
    /// Whether it is being loaded, and whether that failed the last time.
    loads: bool,
    failed: bool,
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
            usual: stay,
            preset: None,
            props: None,
            about: None,
            changed: None,
            loads: false,
            failed: false,
        }
    }

    /// The same with what the file of presets says of it.
    fn with(mut self, preset: Arc<Preset>) -> Entry {
        self.usual = preset.stay.unwrap_or(self.usual);
        self.stay = self.usual;
        self.preset = Some(preset);
        self
    }

    /// What it is loaded by.
    fn source(&self) -> &str {
        let preset = self.preset.as_ref();
        let named = preset.and_then(|preset| preset.model.as_deref());
        named.unwrap_or(&self.name)
    }

    /// Whether the file of presets gave it its name. Then it is not one of the folder.
    fn is_named(&self) -> bool {
        self.preset
            .as_ref()
            .is_some_and(|preset| preset.model.is_some())
    }

    /// Its file, or its Modelfile, if it is here.
    fn path(&self) -> Option<PathBuf> {
        match self.is_named() {
            true => models::locate_here(self.source()),
            false => Some(PathBuf::from(&self.name)),
        }
    }

    /// Whether `other` is this one, as it was when it was put on the list.
    fn is_still(&self, other: &Entry) -> bool {
        self.name == other.name && self.changed == other.changed && self.preset == other.preset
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
    /// The folder of the models, for a server that has all that are in it, or what each
    /// one is loaded by and the name that clients see.
    folder: Option<PathBuf>,
    given: Vec<(String, String)>,
    /// The file of presets, and what loads a model by it.
    presets: Option<(Presets, OpenPreset)>,
    /// Whether everybody may change what is in there.
    managed_by_all: bool,
    /// Whether a request for a model loads it.
    loads_by_itself: bool,
    /// Those who listen to what becomes of the models, and what is on its way.
    pub(super) news: News,
    pub(super) downloads: Downloads,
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
        let entries = models.iter();
        let entries = entries.map(|(name, id)| Entry::new(name.clone(), id.clone(), stay));
        Hub {
            entries: Mutex::new(entries.collect()),
            rested: Condvar::new(),
            stay,
            loading: Mutex::new(()),
            single,
            folder: None,
            given: models,
            presets: None,
            managed_by_all: false,
            loads_by_itself: true,
            news: News::default(),
            downloads: Downloads::default(),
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
        for entry in self.entries().iter_mut() {
            (entry.stay, entry.usual) = (stay, stay);
        }
        self
    }

    /// The same server, which `open` loads models for by what a file of presets says of
    /// them. It has those as well that get their names there.
    pub fn with_presets(mut self, presets: Presets, open: OpenPreset) -> Hub {
        self.single &= presets.names().is_empty();
        self.presets = Some((presets, open));
        self.look_again();
        self
    }

    /// Reads the file of presets again, if there is one.
    fn read_presets(&self) -> Result<(), String> {
        let presets = self.presets.as_ref();
        presets.map_or(Ok(()), |(presets, _)| presets.read_again())
    }

    /// The same server, which only loads a model when somebody asks for that alone, if it
    /// does not do so `by_itself`.
    pub fn loading(mut self, by_itself: bool) -> Hub {
        self.loads_by_itself = by_itself;
        self
    }

    pub(super) fn loads_by_itself(&self) -> bool {
        self.loads_by_itself
    }

    /// How many models stay loaded.
    pub(super) fn most(&self) -> usize {
        self.most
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

    /// The models that there should be, each as if it had just come.
    fn wanted(&self) -> Vec<Entry> {
        let mut all: Vec<Entry> = match &self.folder {
            Some(folder) => {
                let here = models::list(folder).into_iter();
                here.map(|model| Entry {
                    changed: model.changed,
                    ..Entry::new(
                        model.path.to_string_lossy().into_owned(),
                        model.name,
                        self.stay,
                    )
                })
                .collect()
            }
            None => {
                let given = self.given.iter().cloned();
                given
                    .map(|(name, id)| Entry::new(name, id, self.stay))
                    .collect()
            }
        };
        if let Some((presets, _)) = &self.presets {
            let names = presets.names();
            let hides = names.iter().filter(|preset| preset.hides);
            let hidden: Vec<PathBuf> = hides
                .filter_map(|preset| models::locate_here(preset.model.as_deref()?))
                .collect();
            // A name that is given anew stands for the new one only.
            all.retain(|entry| {
                let id = models::plain(&entry.id);
                let is_taken = names.iter().any(|preset| models::plain(&preset.name) == id);
                !is_taken && !hidden.iter().any(|path| path == Path::new(&entry.name))
            });
            let folder = self.folder.clone().unwrap_or_else(models::models_dir);
            let find = presets.finder(&folder);
            all = all
                .into_iter()
                .map(|entry| {
                    let preset = find(&entry.id, Path::new(&entry.name));
                    entry.with(preset)
                })
                .collect();
            let named = names.into_iter();
            all.extend(named.map(|preset| {
                Entry::new(preset.name.clone(), preset.name.clone(), self.stay).with(preset)
            }));
        }
        if self.folder.is_some() {
            all.sort_by(|a, b| a.id.cmp(&b.id));
        }
        all
    }

    /// Looks which models are in the folder now, and what the file of presets said when it
    /// was read last. One that is gone or has changed is unloaded once nobody uses it any
    /// more.
    pub(super) fn look_again(&self) {
        if self.folder.is_none() && self.presets.is_none() {
            return;
        }
        let wanted = self.wanted();
        let mut entries = self.entries();
        let mut known = std::mem::take(&mut *entries);
        let mut is_other = false;
        for new in wanted {
            let at = known.iter().position(|entry| entry.is_still(&new));
            is_other |= at.is_none();
            entries.push(at.map_or(new, |at| known.swap_remove(at)));
        }
        is_other |= !known.is_empty();
        drop(entries);
        // Unloading takes a moment, which the others need not wait for.
        drop(known);
        if is_other {
            self.news.tell("models_reload", "*", None);
        }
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
    /// name is enough if it singles one out, and every name is for the only model of a
    /// server. A name from the file of presets is no file's.
    pub(super) fn path_of(&self, name: &str, in_part: bool) -> Option<PathBuf> {
        self.look_again();
        let entries = self.entries();
        let only = || (in_part && self.single).then_some(0);
        let index = self.choose(&entries, name, in_part).or_else(only)?;
        let own = &entries[index];
        (!own.is_named()).then(|| PathBuf::from(&own.name))
    }

    /// Whether the file of presets has given this name to a model.
    pub(super) fn is_named(&self, name: &str) -> bool {
        let entries = self.entries();
        let index = self.choose(&entries, name, false);
        index.is_some_and(|index| entries[index].is_named())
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
        let by_alias = || {
            let wanted = models::plain(name);
            let is_it = |alias: &String| models::plain(alias) == wanted;
            entries.iter().position(|entry| {
                let preset = entry.preset.as_ref();
                preset.is_some_and(|preset| preset.aliases.iter().any(is_it))
            })
        };
        let whole = is_called(&ids, name).or_else(by_alias);
        let whole = whole.or_else(of_place);
        whole.or_else(|| in_part.then(|| has_part(&ids, name)).flatten())
    }

    /// The list, and where in it the model is that a request wants. A part of a name is
    /// enough if it singles one out, and without a name there has to be one only. With one
    /// model every name is for it.
    fn find(&self, wanted: Option<&str>) -> Result<(MutexGuard<'_, Vec<Entry>>, usize), String> {
        self.find_among(wanted, true)
    }

    /// The same for a model that has this name, be it the only one or not. Gives what clients
    /// call it, and whether it is loaded.
    pub(super) fn state_of(&self, name: &str) -> Result<(String, bool), String> {
        let (entries, index) = self.find_among(Some(name), false)?;
        let own = &entries[index];
        Ok((own.id.clone(), own.server.is_some()))
    }

    fn find_among(
        &self,
        wanted: Option<&str>,
        any_for_one: bool,
    ) -> Result<(MutexGuard<'_, Vec<Entry>>, usize), String> {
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
        let only = (any_for_one && entries.len() == 1).then_some(0);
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
            entry.stay = stay.unwrap_or(entry.usual);
        }
        if let Some(server) = &entry.server {
            return Ok(used(server));
        }
        let (name, id) = (entry.name.clone(), entry.id.clone());
        let (source, preset) = (entry.source().to_string(), entry.preset.clone());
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
                Some(entry) => unloaded.extend(self.unload_entry(entry)),
                None => break,
            }
        }
        if let Some(own) = entries.iter_mut().find(|entry| entry.name == name) {
            own.loads = true;
        }
        drop(entries);
        self.news.tell_status(&id, "loading", Vec::new());
        // What the others need goes on without the list being held, as this
        // may take a while.
        drop(unloaded);
        let opened = {
            let _waits = pulse::wait();
            let _loads = WATCH.begin(Kind::Loading, format!("loading {id}"));
            match (&self.presets, preset) {
                (Some((_, open)), Some(preset)) => open(&source, &preset, self),
                _ => (self.open)(&source, self),
            }
        };
        let opened = opened.map(|mut server| {
            server.model_id.clone_from(&id);
            Arc::new(server)
        });
        // The list may be another one by now, and the model may even be gone.
        let mut entries = self.entries();
        if let Some(own) = entries.iter_mut().find(|entry| entry.name == name) {
            (own.loads, own.failed) = (false, opened.is_err());
            if let Ok(server) = &opened {
                own.server = Some(Arc::clone(server));
                own.rests = Instant::now();
            }
        }
        drop(entries);
        match opened {
            Ok(server) => {
                let info = Json::object([("architecture", server.modalities())]);
                self.news.tell_status(&id, "loaded", vec![("info", info)]);
                Ok(used(&server))
            }
            Err(message) => {
                let code = ("exit_code", Json::Number(1.0));
                self.news.tell_status(&id, "unloaded", vec![code]);
                Err(message)
            }
        }
    }

    /// Unloads models that nobody uses and that have something in `place`, the one that
    /// rested longest first, until `fits` says that there is room for another one, or none is
    /// left. `fits` gets the bytes of files that the others read in place. This is only for
    /// what loads a model, since nobody else does so meanwhile.
    pub fn make_room(&self, place: Place, fits: &dyn Fn(u64) -> bool) {
        loop {
            let entries = self.entries();
            let loaded = entries.iter().filter_map(|entry| entry.server.as_ref());
            let mapped = loaded.map(|server| server.weights_in(Place::Memory)).sum();
            drop(entries);
            if fits(mapped) {
                return;
            }
            let mut entries = self.entries();
            let takes_some = |entry: &&mut Entry| {
                let server = entry.server.as_ref();
                entry.is_idle() && server.is_some_and(|server| server.weights_in(place) > 0)
            };
            let idle = entries.iter_mut().filter(takes_some);
            let Some(entry) = idle.min_by_key(|entry| entry.used) else {
                return;
            };
            let unloaded = self.unload_entry(entry);
            drop(entries);
            // What it took is free after this.
            drop(unloaded);
        }
    }

    /// Whether a model is to go, and still answers somebody.
    pub(super) fn is_leaving(&self, name: &str) -> bool {
        let found = self.find(Some(name));
        found.is_ok_and(|(entries, index)| {
            let entry = &entries[index];
            entry.server.is_some() && entry.stay == Stay::NOT
        })
    }

    /// Whether a request may load the model that it is for, if it is not loaded.
    fn may_load(&self, request: &Request, wanted: Option<&str>) -> Result<(), String> {
        let loads = match request.query_value("autoload") {
            None => self.loads_by_itself || self.single,
            Some(answer) => matches!(answer, "1" | "true"),
        };
        let is_missing = || {
            let found = self.find(wanted);
            found.is_ok_and(|(entries, index)| entries[index].server.is_none())
        };
        match loads || !is_missing() {
            true => Ok(()),
            false => Err("the model is not loaded. /models/load does that".to_string()),
        }
    }

    /// Unloads a model of the list. See [`Entry::unload`].
    fn unload_entry(&self, entry: &mut Entry) -> Option<Arc<Server>> {
        let server = entry.unload()?;
        let code = ("exit_code", Json::Number(0.0));
        self.news.tell_status(&entry.id, "unloaded", vec![code]);
        Some(server)
    }

    /// Unloads the model that a request names, or has it go once it is not in use any more.
    /// Returns what clients call it.
    pub(super) fn let_go(&self, wanted: Option<&str>) -> Result<String, String> {
        let (mut entries, index) = self.find(wanted)?;
        entries[index].stay = Stay::NOT;
        let id = entries[index].id.clone();
        drop(entries);
        self.unload_rested();
        Ok(id)
    }

    /// Unloads the models that nobody has used for as long as they stay.
    pub(super) fn unload_rested(&self) {
        // Whoever loads one after this finds the memory of the others free.
        let _turn = pulse::lock(&self.loading);
        let now = Instant::now();
        let mut entries = self.entries();
        let rested = entries
            .iter_mut()
            .filter(|entry| entry.end().is_some_and(|end| end <= now));
        let unloaded: Vec<Arc<Server>> = rested
            .filter_map(|entry| self.unload_entry(entry))
            .collect();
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

    /// Loads the models that the file of presets wants from the start on, as many as stay.
    fn load_first(&self) {
        let is_first = |entry: &&Entry| {
            let preset = entry.preset.as_ref();
            preset.is_some_and(|preset| preset.is_first)
        };
        let entries = self.entries();
        let first = entries.iter().filter(is_first).take(self.most);
        let first: Vec<String> = first.map(|entry| entry.id.clone()).collect();
        drop(entries);
        for id in first {
            if let Err(message) = self.model(Some(&id)) {
                eprintln!("smallm: {id}: {message}");
            }
        }
    }

    /// Accepts connections until the process ends.
    pub fn run(self: Arc<Hub>, listener: TcpListener) {
        let hub = Arc::clone(&self);
        let unloads = std::thread::Builder::new().name("smallm-idle".to_string());
        // Without it all models stay loaded.
        let _ = unloads.spawn(move || hub.keep_unloading());
        let hub = Arc::clone(&self);
        let loads = std::thread::Builder::new().name("smallm-first".to_string());
        // Without it they are loaded when somebody wants them.
        let _ = loads.spawn(move || hub.load_first());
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
    fn connection(self: &Arc<Hub>, stream: TcpStream) {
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
            // This has no body, and may have its key somewhere else.
            if websocket::is_wanted(&request) {
                return Ok(Some(request));
            }
            // Nobody gets to fill the memory without a key.
            if !self.is_welcome(&request) {
                return Err(Rejection {
                    status: 401,
                    message: NO_KEY,
                });
            }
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
                let received = self.receive(&request, &mut reader, &mut writer);
                let _ = writer.0.shutdown(Shutdown::Write);
                hear_out(reader);
                received
            }
            Ok(Some(mut request)) if request.method == "HEAD" => {
                request.method = "GET".to_string();
                self.route(&request, &mut HeadOnly::new(&mut writer))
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
        let name = request.query_value("model");
        if let Err(message) = self.may_load(request, name) {
            return send_error(out, 400, &message);
        }
        let server = match self.model(name) {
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
        let is_own = |key| self.api_keys.iter().any(|own| is_same_key(own, key));
        self.api_keys.is_empty() || key.is_some_and(is_own)
    }

    /// Whether `request` is answered. Whoever watches the server asks how it is, and has no
    /// need of a key for that.
    fn is_welcome(&self, request: &Request) -> bool {
        let is_look = matches!(&request.path[..], "/health" | "/v1/health");
        is_look || self.admits(sent_key(request))
    }

    /// Answers a request, or hands it to the model it is for.
    pub(super) fn route(
        self: &Arc<Hub>,
        request: &Request,
        out: &mut impl Client,
    ) -> std::io::Result<()> {
        if !self.is_welcome(request) {
            return send_error(out, 401, NO_KEY);
        }
        match (request.method.as_str(), request.path.as_str()) {
            ("GET", "/health" | "/v1/health") => {
                let (status, health) = WATCH.health();
                send_json(out, status, &health)
            }
            ("GET", "/v1/models" | "/models") => {
                let is_new = matches!(request.query_value("reload"), Some("1" | "true"));
                match is_new.then(|| self.read_presets()) {
                    Some(Err(message)) => send_error(out, 500, &message),
                    _ => send_json(out, 200, &self.list()),
                }
            }
            ("GET", path) if path.starts_with(ONE_MODEL) => {
                self.show(&http::decoded(&path[ONE_MODEL.len()..]), out)
            }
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
            _ if Hub::steers(request) => self.steer(request, out),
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
            if name.is_none() && self.find(None).is_err() {
                return send_json(out, 200, &self.props_of_all());
            }
        }
        if !asks.is_empty {
            if let Err(message) = self.may_load(request, name) {
                return match is_ollama {
                    true => ollama::refuse(out, 400, &message),
                    false => send_error(out, 400, &message),
                };
            }
        }
        let begun = Instant::now();
        match self.take(name, asks.stay, works) {
            Ok(server) if asks.is_empty => {
                ollama::answer_nothing(out, path, &server.model_id, "load")
            }
            Ok(server) => {
                let _ = request.waited.set(begun.elapsed());
                server.route(request, out)
            }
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
                    on_gpus: server.on_gpus(),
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
        let wanted: Vec<(String, Option<PathBuf>, Option<Arc<About>>)> = wanted
            .map(|entry| (entry.name.clone(), entry.path(), entry.about.clone()))
            .collect();
        drop(entries);
        for (name, path, about) in wanted {
            let files = path.map(|path| models::sources(&path)).unwrap_or_default();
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

    /// The models, how each one is, and what is on its way.
    fn list(&self) -> Json {
        self.look_again();
        let folder = self.folder.as_deref();
        let places = folder.map(pull::places).unwrap_or_default();
        let unfinished = folder.map(pull::unfinished).unwrap_or_default();
        let entries = self.entries();
        let is_whole = |entry: &&Entry| {
            let is_it = |one: &pull::Noted| one.path == Path::new(&entry.name);
            !unfinished.iter().any(is_it)
        };
        let models = entries.iter().filter(is_whole);
        let mut models: Vec<Json> = models.map(|entry| self.line_of(entry, &places)).collect();
        drop(entries);
        models.extend(self.downloads.list(&unfinished));
        Json::object([
            ("object", Json::string("list")),
            ("data", Json::Array(models)),
        ])
    }

    /// What the list says of a model. `places` has where those come from that were
    /// downloaded, which are names for them as well.
    fn line_of(&self, entry: &Entry, places: &[(String, PathBuf)]) -> Json {
        let path = entry.path();
        let status = match entry.server {
            Some(_) => "loaded",
            None if entry.loads => "loading",
            None => "unloaded",
        };
        let mut status = vec![("value", Json::string(status))];
        if entry.failed {
            status.push(("failed", Json::Bool(true)));
        }
        let own = places
            .iter()
            .filter(|(_, of)| *of == Path::new(&entry.name));
        let own = own.map(|(place, _)| router::short(place));
        let given = entry.preset.iter().flat_map(|preset| &preset.aliases);
        let aliases = given.map(|alias| &alias[..]).chain(own).map(Json::string);
        let changed = entry.changed.or_else(|| models::changed(&path?));
        let since = changed.and_then(|at| at.duration_since(SystemTime::UNIX_EPOCH).ok());
        let created = since.map_or(0, |since| since.as_secs());
        let mut model = vec![
            ("id", Json::string(&entry.id)),
            ("aliases", Json::Array(aliases.collect())),
            ("object", Json::string("model")),
            ("created", Json::Number(created as f64)),
            ("owned_by", Json::string("smallm")),
            ("status", Json::object(status)),
            (
                "can_remove",
                Json::Bool(self.folder.is_some() && !entry.is_named()),
            ),
        ];
        if let Some(server) = &entry.server {
            model.push(("architecture", server.modalities()));
            model.push(("meta", server.measures()));
        }
        let pool = entry
            .server
            .as_ref()
            .and_then(|server| server.pool.as_ref());
        if let Some(pool) = pool {
            model.push(("context_length", Json::Number(pool.n_ctx() as f64)));
        }
        Json::object(model)
    }

    /// The same for one model, by OpenAI's API.
    fn show(&self, name: &str, out: &mut impl Client) -> std::io::Result<()> {
        self.look_again();
        let places = self.folder.as_deref().map(pull::places);
        let found = self.find(Some(name));
        let line =
            found.map(|(entries, at)| self.line_of(&entries[at], &places.unwrap_or_default()));
        match line {
            Ok(line) => send_json(out, 200, &line),
            Err(message) => send_error(out, 404, &message),
        }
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

/// Whether two keys are the same. A wrong one takes as long as one that is almost right,
/// so the time does not give a key away letter by letter.
fn is_same_key(own: &str, sent: &str) -> bool {
    let pairs = own.bytes().zip(sent.bytes());
    let differs = pairs.fold(0, |all, (own, sent)| all | (own ^ sent));
    own.len() == sent.len() && std::hint::black_box(differs) == 0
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
            let open = Box::new(|name: &str, _: &Hub| Err(format!("opened {name}")));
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
    fn ask(hub: &Arc<Hub>, method: &str, path: &str, body: &str) -> (u16, String) {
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
            let open = Box::new(|_: &str, _: &Hub| Err("no model is here".to_string()));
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
        let open = Box::new(move |name: &str, _: &Hub| {
            loads.lock().unwrap().send(name.to_string()).unwrap();
            may.lock().unwrap().recv().unwrap();
            Err(format!("{name} is broken"))
        });
        let names = ["a", "b"].map(|name| (name.to_string(), name.to_string()));
        let hub = &Arc::new(Hub::new(names.to_vec(), open, 2, Vec::new()));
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
        let open = Box::new(move |name: &str, _: &Hub| {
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
    fn running(hub: &Arc<Hub>) -> Vec<Json> {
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
    fn models_make_room_for_another() {
        let name = format!("smallm-hub-room-{}", std::process::id());
        let folder = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&folder).unwrap();
        let names = ["one", "two", "three", "four"];
        for name in names {
            let path = folder.join(format!("{name}.gguf"));
            std::fs::write(path, testing::small_model()).unwrap();
        }
        let size = testing::small_model().len() as u64;
        // There is memory for two and a half. No card has anything of them.
        let open = Box::new(move |name: &str, hub: &Hub| {
            hub.make_room(Place::Cards, &|_| false);
            hub.make_room(Place::Memory, &|others| others + size <= 5 * size / 2);
            Ok(testing::server(Path::new(name), 64))
        });
        let most = usize::MAX;
        let hub = Hub::of_folder(folder.clone(), open, most, Vec::new(), false);
        let hub = Arc::new(hub);
        let loaded = || {
            let entries = hub.entries();
            let loaded = entries.iter().filter(|entry| entry.server.is_some());
            let mut loaded: Vec<String> = loaded.map(|entry| entry.id.clone()).collect();
            loaded.sort();
            loaded.join(" ")
        };
        let ask = |name: &str| drop(hub.model(Some(name)).unwrap());
        ask("one");
        ask("two");
        assert_eq!(loaded(), "one two");
        // The one that rested longest goes.
        ask("one");
        ask("three");
        assert_eq!(loaded(), "one three");
        // One that is in use stays, and so do all where that does not suffice.
        let one = hub.model(Some("one")).unwrap();
        ask("four");
        assert_eq!(loaded(), "four one");
        let four = hub.model(Some("four")).unwrap();
        ask("two");
        assert_eq!(loaded(), "four one two");
        drop((one, four));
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

        // An answer says how long it waited for its model.
        let (_, body) = ask(
            "/api/generate",
            r#"{"model": "two", "prompt": "Hi", "stream": false, "options": {"num_predict": 1}}"#,
        );
        let time = |name: &str| body.get(name).and_then(Json::as_f64).unwrap();
        assert!(time("load_duration") > 0.0);
        assert!(time("total_duration") > time("load_duration"));

        let (status, body) = ask("/api/generate", r#"{"model": "three", "keep_alive": 0}"#);
        assert!(status == 404 && text(&body, "error").contains("not found"));
        let (status, body) = ask("/api/generate", r#"{"model": "one", "keep_alive": "soon"}"#);
        assert!(status == 400 && text(&body, "error").contains("keep_alive"));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_file_of_presets_has_options_for_models() {
        let folder = testing::folder("set", &["one.gguf", "two.gguf", "three.gguf"]);
        let file = folder.join("presets.ini");
        let three = folder.join("three.gguf");
        let write = |more: &str| {
            let text = format!(
                "[*]\nc = 1\n[one]\nc = 2\nalias = first\nunload-after = 5m\n[code]\nm = {}\n\
                 dedup-cache-models = 1\nload-on-startup = 1\n{more}",
                three.display()
            );
            std::fs::write(&file, text).unwrap();
        };
        write("");
        let specs = ["ctx", "alias", "unload-after"];
        let specs = || specs.map(|long| crate::args::value(long, long.chars().next(), ""));
        // Loading only tells what it was asked for.
        let presets = Presets::read(&file, specs().into()).unwrap();
        let open = Box::new(|name: &str, _: &Hub| Err(format!("opened {name}")));
        let set = |name: &str, preset: &Preset, _: &Hub| {
            let args = preset.settle(&crate::args::Args::default());
            let name = Path::new(name).file_name().unwrap().to_string_lossy();
            Err(format!("opened {name} with {:?}", args.get("ctx")))
        };
        let hub = Hub::of_folder(folder.clone(), open, 1, Vec::new(), true);
        let hub = Arc::new(hub.with_presets(presets, Box::new(set)));
        let opened = |name: &str| hub.model(Some(name)).err().unwrap();
        assert_eq!(opened("two"), "opened two.gguf with Some(\"1\")");
        for name in ["one", "first", "First:latest"] {
            assert_eq!(opened(name), "opened one.gguf with Some(\"2\")", "{name}");
        }
        assert_eq!(opened("code"), "opened three.gguf with Some(\"1\")");
        // The model that got another name is only there under that one.
        let ids = |list: &str| {
            let list = Json::parse(&ask(&hub, "GET", list, "").1).unwrap();
            let models = list.get("data").or(list.get("models")).unwrap();
            let id = |model: &Json| {
                let id = model.get("id").or(model.get("name")).unwrap();
                id.as_str().unwrap().to_string()
            };
            let ids: Vec<String> = models.as_array().unwrap().iter().map(id).collect();
            ids.join(" ")
        };
        assert_eq!(ids("/models"), "code one two");
        assert_eq!(ids("/api/tags"), "code one two");
        assert!(
            ask(&hub, "GET", "/models", "")
                .1
                .contains(r#""aliases":["first"]"#)
        );
        let stays = |id: &str| {
            let entries = hub.entries();
            entries.iter().find(|entry| entry.id == id).unwrap().usual
        };
        assert_eq!(
            (Some(stays("one")), stays("two")),
            (Stay::parse("5m"), Stay::ForGood)
        );

        // A name of the file is not deleted with a request, and needs no download.
        let named = r#"{"model": "code"}"#;
        assert_eq!(ask(&hub, "DELETE", "/api/delete", named).0, 400);
        assert_eq!(ask(&hub, "POST", "/api/pull", named).0, 200);
        assert!(three.is_file());
        // The one that is wanted from the start on was tried.
        hub.load_first();
        let failed = |id: &str| {
            let entries = hub.entries();
            entries.iter().find(|entry| entry.id == id).unwrap().failed
        };
        assert!(failed("code"));

        // The file is read again when somebody asks for that. What it says no more about
        // stays as it is.
        write("[two]\nc = 3\n");
        assert_eq!(opened("two"), "opened two.gguf with Some(\"1\")");
        assert_eq!(ask(&hub, "GET", "/models?reload=1", "").0, 200);
        assert_eq!(opened("two"), "opened two.gguf with Some(\"3\")");
        assert!(failed("one") && failed("code"));
        write("foo = 1\n");
        let (status, said) = ask(&hub, "GET", "/models?reload=1", "");
        assert!(status == 500 && said.contains("foo"), "{said}");
        assert_eq!(ids("/models"), "code one two");
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// The client's end of a new connection, and the server's. The client's comes first. A
    /// thread that waits for a connection would wait forever if that failed, and hide why.
    fn connected(listener: &TcpListener) -> (TcpStream, TcpStream) {
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        // The server would wait for longer than this for what never comes.
        client.set_read_timeout(Some(READ_TIMEOUT / 3)).unwrap();
        (client, listener.accept().unwrap().0)
    }

    #[test]
    fn a_request_that_is_too_large_is_told_so() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let open = Box::new(|_: &str, _: &Hub| Err(String::new()));
        let hub = &Arc::new(Hub::new(Vec::new(), open, 1, Vec::new()));
        let (mut client, server) = connected(&listener);
        std::thread::scope(|scope| {
            scope.spawn(move || hub.connection(server));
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
    fn nothing_is_read_from_those_who_have_no_key() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let open = Box::new(|_: &str, _: &Hub| Err(String::new()));
        let names = vec![("a".to_string(), "a".to_string())];
        let hub = &Arc::new(Hub::new(names, open, 1, vec!["key".to_string()]));
        let send = |head: &str| {
            let (mut client, server) = connected(&listener);
            std::thread::scope(|scope| {
                scope.spawn(move || hub.connection(server));
                write!(client, "{head}\r\n").unwrap();
                let mut response = String::new();
                client.read_to_string(&mut response).unwrap();
                response
            })
        };
        let long = "content-length: 1000000\r\n";
        for (line, more) in [
            ("POST /v1/completions", ""),
            ("POST /v1/completions", "authorization: Bearer kez\r\n"),
            ("POST /api/blobs/sha256:00", ""),
            ("GET /v1/realtime", "upgrade: websocket\r\n"),
        ] {
            let refused = send(&format!("{line} HTTP/1.1\r\n{long}{more}"));
            assert!(
                refused.starts_with("HTTP/1.1 401"),
                "{line} {more} {refused}"
            );
        }
        // Whoever watches the server needs none, and may only want to know that it answers.
        let health = send("GET /health HTTP/1.1\r\n");
        let (head, body) = health.split_once("\r\n\r\n").unwrap();
        assert!(
            head.starts_with("HTTP/1.1 200") && body.starts_with('{'),
            "{health}"
        );
        let head_only = send("HEAD /health HTTP/1.1\r\n");
        assert!(head_only.starts_with("HTTP/1.1 200"), "{head_only}");
        assert_eq!(head_only.split_once("\r\n\r\n").unwrap().1, "");
        assert!(send("HEAD /metrics HTTP/1.1\r\n").starts_with("HTTP/1.1 401"));
    }

    #[test]
    fn keys_are_the_same_or_not() {
        assert!(is_same_key("secret", "secret"));
        for other in ["", "s", "secre", "secrets", "Secret", "secreT"] {
            assert!(!is_same_key("secret", other), "{other:?}");
        }
    }

    #[test]
    fn a_file_comes_in_on_a_connection() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let folder = testing::folder("connection", &[]);
        let open = Box::new(|_: &str, _: &Hub| Err(String::new()));
        let keys = vec!["key".to_string()];
        let hub = &Arc::new(Hub::of_folder(folder.clone(), open, 1, keys, false));
        let hash = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";
        let send = |headers: &str, body: &str| {
            let (mut client, server) = connected(&listener);
            std::thread::scope(|scope| {
                scope.spawn(move || hub.connection(server));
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
        let open = Box::new(|name: &str, _: &Hub| Err(format!("{name} is broken")));
        let hub = Arc::new(Hub::new(names.to_vec(), open, 1, Vec::new()));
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
