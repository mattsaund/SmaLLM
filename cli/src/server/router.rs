//! Loads, unloads, downloads and deletes models for a client, in the API that llama.cpp's
//! server has when it is started without a model.
//!
//! | Method | Path             | Purpose                                          |
//! |--------|------------------|--------------------------------------------------|
//! | POST   | `/models/load`   | Loads a model.                                   |
//! | POST   | `/models/unload` | Unloads one, or breaks its download off.         |
//! | POST   | `/models`        | Downloads one, and answers before it is here.    |
//! | DELETE | `/models`        | Deletes the one that `?model=` names.            |
//! | GET    | `/models/sse`    | Tells what becomes of the models, as it happens. |
//!
//! `GET /models` lists them and says how each one is (`hub.rs`).
//!
//! A download goes on when the client leaves. One that was broken off goes on from there
//! when somebody asks for it again. Who may download and delete is as in Ollama's API
//! (`library.rs`). Everybody may load a model, as every request for one does that.

use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use smallm::json::Json;
use smallm::pulse;

use super::api::{send_error, send_json, unix_time};
use super::create::KEEPS_ITS_OWN;
use super::http::{self, Client, Request};
use super::hub::Hub;
use super::library::{TELL_EVERY, named, no_repository};
use crate::commands::pull::{self, Noted, Step};
use crate::screen::Screen;
use crate::watch::{Kind, WATCH};

/// How often somebody who listens to the events is looked after, and how often a line
/// that says nothing goes to them. It keeps the connection open, and shows who has left.
const LOOK_EVERY: Duration = Duration::from_millis(500);
const REMIND_EVERY: Duration = Duration::from_secs(30);

/// How long a model is waited for that still answers somebody, before the next look.
const MOMENT: Duration = Duration::from_millis(20);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Those who listen to what becomes of the models.
#[derive(Default)]
pub(super) struct News(Mutex<Vec<Sender<String>>>);

impl News {
    /// Tells what has happened to `model`. The names of the events are llama.cpp's.
    pub(super) fn tell(&self, event: &str, model: &str, about: Option<Json>) {
        let mut listeners = lock(&self.0);
        if listeners.is_empty() {
            return;
        }
        let mut members = vec![
            ("model", Json::string(model)),
            ("event", Json::string(event)),
        ];
        members.extend(about.map(|about| ("data", about)));
        let line = Json::object(members).to_text();
        listeners.retain(|listener| listener.send(line.clone()).is_ok());
    }

    /// Tells how a model is now, by the words of `GET /models`.
    pub(super) fn tell_status(&self, model: &str, status: &str, more: Vec<(&str, Json)>) {
        // It has another name for the first one.
        let event = match status {
            "loading" => "model_status",
            _ => "status_change",
        };
        let status = [("status", Json::string(status))].into_iter().chain(more);
        self.tell(event, model, Some(Json::object(status)));
    }

    fn listen(&self) -> Receiver<String> {
        let (tells, hears) = channel();
        lock(&self.0).push(tells);
        hears
    }
}

/// A download that goes on. Nobody has to wait for it.
pub(super) struct Download {
    /// Where the model comes from.
    place: String,
    is_stopped: AtomicBool,
    /// Whether what is here of it goes as well.
    is_unwanted: AtomicBool,
    files: Mutex<Vec<Part>>,
}

/// A file of a download.
struct Part {
    url: String,
    here: u64,
    size: u64,
}

impl Download {
    /// What lists and events call it, which is what llama.cpp's do.
    fn name(&self) -> &str {
        short(&self.place)
    }

    fn stop(&self) {
        self.is_stopped.store(true, Ordering::Relaxed);
    }

    fn is_stopped(&self) -> bool {
        self.is_stopped.load(Ordering::Relaxed)
    }

    /// Notes how much of a file is here. Returns whether it is the first time.
    fn note(&self, url: &str, here: u64, size: u64) -> bool {
        let mut files = lock(&self.files);
        if let Some(file) = files.iter_mut().find(|file| file.url == url) {
            (file.here, file.size) = (here, size);
            return false;
        }
        files.push(Part {
            url: url.to_string(),
            here,
            size,
        });
        true
    }

    /// How much of each file is here.
    fn progress(&self) -> Json {
        let files = lock(&self.files);
        let files = files.iter().map(|file| {
            let state = Json::object([
                ("done", Json::Number(file.here as f64)),
                ("total", Json::Number(file.size as f64)),
            ]);
            (file.url.clone(), state)
        });
        Json::Object(files.collect())
    }
}

/// A place on Hugging Face without the address in front.
pub(super) fn short(place: &str) -> &str {
    place.strip_prefix("hf.co/").unwrap_or(place)
}

/// The downloads that go on.
#[derive(Default)]
pub(super) struct Downloads(Mutex<Vec<Arc<Download>>>);

impl Downloads {
    /// The one of the model that a client calls `name`.
    fn of(&self, name: &str) -> Option<Arc<Download>> {
        let place = pull::repository(name)?;
        let all = lock(&self.0);
        all.iter().find(|download| download.place == place).cloned()
    }

    /// Notes one that begins, unless the same one goes on already.
    fn begin(&self, place: &str) -> Option<Arc<Download>> {
        let mut all = lock(&self.0);
        if all.iter().any(|download| download.place == place) {
            return None;
        }
        all.push(Arc::new(Download {
            place: place.to_string(),
            is_stopped: AtomicBool::new(false),
            is_unwanted: AtomicBool::new(false),
            files: Mutex::default(),
        }));
        all.last().cloned()
    }

    fn end(&self, download: &Arc<Download>) {
        lock(&self.0).retain(|other| !Arc::ptr_eq(other, download));
    }

    /// Lines for the list of models: these, and what is in `folder` of others that broke
    /// off.
    pub(super) fn list(&self, unfinished: &[Noted]) -> Vec<Json> {
        let all = lock(&self.0);
        let is_other = |one: &&Noted| all.iter().all(|download| download.place != one.place);
        let line = |name: &str, status: Vec<(&str, Json)>| {
            Json::object([
                ("id", Json::string(name)),
                ("aliases", Json::Array(Vec::new())),
                ("object", Json::string("model")),
                ("created", Json::Number(unix_time() as f64)),
                ("owned_by", Json::string("smallm")),
                ("status", Json::object(status)),
                ("can_remove", Json::Bool(true)),
            ])
        };
        let coming = all.iter().map(|download| {
            let value = ("value", Json::string("downloading"));
            let progress = ("progress", download.progress());
            line(download.name(), vec![value, progress])
        });
        let others = unfinished.iter().filter(is_other).map(|one| {
            let value = ("value", Json::string("incomplete"));
            line(short(&one.place), vec![value])
        });
        coming.chain(others).collect()
    }
}

fn succeed(out: &mut impl Client) -> io::Result<()> {
    send_json(out, 200, &Json::object([("success", Json::Bool(true))]))
}

impl Hub {
    /// Whether a request is one of these.
    pub(super) fn steers(request: &Request) -> bool {
        match &request.path[..] {
            "/models" => request.method != "GET",
            path => ["/models/load", "/models/unload", "/models/sse"].contains(&path),
        }
    }

    pub(super) fn steer(
        self: &Arc<Hub>,
        request: &Request,
        out: &mut impl Client,
    ) -> io::Result<()> {
        let path = &request.path[..];
        match (&request.method[..], path) {
            ("GET", "/models/sse") => return self.tell_news(out),
            ("POST", "/models" | "/models/load" | "/models/unload") | ("DELETE", "/models") => {}
            _ => return send_error(out, 405, "method not allowed"),
        }
        if path == "/models" {
            if let Err(message) = self.may_manage(request, out.is_here()) {
                return send_error(out, 403, message);
            }
        }
        let body = std::str::from_utf8(&request.body).ok();
        let body = body.and_then(|body| Json::parse(body).ok());
        let name = match &request.method[..] {
            "DELETE" => request.query_value("model"),
            _ => body.as_ref().and_then(|body| named(body, &["model"])),
        };
        let Some(name) = name.filter(|name| !name.is_empty()) else {
            return send_error(out, 400, "the request names no model");
        };
        let _work = self.watched(request);
        let answered = match (&request.method[..], path) {
            ("DELETE", _) => self.drop_model(name, out),
            (_, "/models/load") => self.load(name, out),
            (_, "/models/unload") => {
                let waits = matches!(request.query_value("wait"), Some("1" | "true"));
                self.unload(name, waits, out)
            }
            _ => self.download(name, out),
        };
        WATCH.done();
        answered
    }

    /// Loads a model. llama.cpp's server answers before that is done, and a client looks at
    /// the list of models then, or listens to the events. Both say here that it is.
    fn load(&self, name: &str, out: &mut impl Client) -> io::Result<()> {
        let id = match self.state_of(name) {
            Ok((id, false)) => id,
            Ok(_) => return send_error(out, 400, "the model is loaded already"),
            Err(message) => return send_error(out, 404, &message),
        };
        match self.model(Some(&id)) {
            Ok(_) => succeed(out),
            Err(message) => send_error(out, 500, &message),
        }
    }

    /// Unloads a model, or has it go when nobody uses it any more. One that `waits` is only
    /// answered then.
    fn unload(&self, name: &str, waits: bool, out: &mut impl Client) -> io::Result<()> {
        if let Some(download) = self.downloads.of(name) {
            download.stop();
            return succeed(out);
        }
        let id = match self.state_of(name) {
            Ok((id, true)) => id,
            Ok(_) => return send_error(out, 400, "the model is not loaded"),
            Err(message) => return send_error(out, 404, &message),
        };
        if let Err(message) = self.let_go(Some(&id)) {
            return send_error(out, 404, &message);
        }
        while waits && self.is_leaving(&id) && !out.gone() {
            let _wait = pulse::wait();
            std::thread::sleep(MOMENT);
        }
        succeed(out)
    }

    /// Deletes a model, or what is here of one whose download goes on or broke off.
    fn drop_model(&self, name: &str, out: &mut impl Client) -> io::Result<()> {
        if let Some(download) = self.downloads.of(name) {
            download.is_unwanted.store(true, Ordering::Relaxed);
            download.stop();
            return succeed(out);
        }
        match self.delete_model(name) {
            Ok(()) => succeed(out),
            Err((status, message)) => send_error(out, status, &message),
        }
    }

    /// Begins to download a model. What is wrong with its name is told at once.
    fn download(self: &Arc<Hub>, name: &str, out: &mut impl Client) -> io::Result<()> {
        let Some(folder) = self.folder() else {
            return send_error(out, 400, KEEPS_ITS_OWN);
        };
        let Some(place) = pull::repository(name) else {
            return send_error(out, 400, &no_repository(name));
        };
        if self.downloads.of(name).is_some() {
            return succeed(out);
        }
        if pull::find(folder, &place).is_none() {
            // It goes as fast as the network does.
            let _outside = pulse::outside();
            if let Err(message) = pull::check(&place) {
                return send_error(out, 400, &message);
            }
        }
        // Another client may have been faster.
        let Some(download) = self.downloads.begin(&place) else {
            return succeed(out);
        };
        let (hub, own) = (Arc::clone(self), Arc::clone(&download));
        let thread = std::thread::Builder::new().name("smallm-download".to_string());
        let begun = thread.spawn(move || {
            let work = format!("the download of {}", own.name());
            let work = WATCH.begin(Kind::Request, work);
            let outside = pulse::outside();
            // Whoever asked for it hears of its end in the events.
            let _ = hub.bring(&own, &mut |_| true);
            drop(outside);
            drop(work);
            WATCH.done();
        });
        match begun {
            Ok(_) => succeed(out),
            Err(error) => {
                self.downloads.end(&download);
                send_error(out, 503, &format!("the download did not begin: {error}"))
            }
        }
    }

    /// Downloads the model from `place` for a client that waits for it, which `tell` tells
    /// how far that is. It ends the download by returning false.
    pub(super) fn get(
        &self,
        place: &str,
        tell: &mut dyn FnMut(&Step<'_>) -> bool,
    ) -> Result<PathBuf, String> {
        match self.downloads.begin(place) {
            Some(download) => self.bring(&download, tell),
            // It is on its way, and this waits for it.
            None => self.take_in(place, &mut |step| tell(&step)),
        }
    }

    fn take_in(
        &self,
        place: &str,
        tell: &mut dyn FnMut(Step<'_>) -> bool,
    ) -> Result<PathBuf, String> {
        let folder = self.folder().ok_or(KEEPS_ITS_OWN)?;
        let got = pull::get(folder, place, &mut Screen::of_lines(), tell);
        got.inspect_err(|message| eprintln!("smallm: {place}: {message}"))
    }

    /// Downloads a model to its end, and tells those who listen how far it is.
    fn bring(
        &self,
        download: &Arc<Download>,
        tell: &mut dyn FnMut(&Step<'_>) -> bool,
    ) -> Result<PathBuf, String> {
        let name = download.name();
        let mut told = Instant::now();
        let got = self.take_in(&download.place, &mut |step| {
            if let Step::Received {
                url, size, here, ..
            } = step
            {
                let is_new = download.note(url, here, size);
                if is_new || here == size || told.elapsed() >= TELL_EVERY {
                    told = Instant::now();
                    let progress = Json::object([("progress", download.progress())]);
                    self.news.tell("download_progress", name, Some(progress));
                }
            }
            tell(&step) && !download.is_stopped()
        });
        self.downloads.end(download);
        self.look_again();
        if download.is_unwanted.load(Ordering::Relaxed) {
            // It may have come to its end meanwhile.
            let _ = self.delete_model(name);
        }
        match &got {
            Ok(_) => self.news.tell("download_finished", name, None),
            Err(_) => {
                let stopped = Json::object([("stopped", Json::Bool(true))]);
                let about = download.is_stopped().then_some(stopped);
                self.news.tell("download_failed", name, about);
            }
        }
        got
    }

    /// Sends the events to a client until it leaves.
    fn tell_news(&self, out: &mut impl Client) -> io::Result<()> {
        let news = self.news.listen();
        http::start_events(out)?;
        let mut spoke = Instant::now();
        loop {
            match news.recv_timeout(LOOK_EVERY) {
                Ok(event) => http::send_event(out, &event)?,
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
                Err(RecvTimeoutError::Timeout) if out.gone() => return Ok(()),
                Err(RecvTimeoutError::Timeout) if spoke.elapsed() < REMIND_EVERY => continue,
                Err(RecvTimeoutError::Timeout) => {
                    out.write_all(b":\n\n")?;
                    out.flush()?;
                }
            }
            spoke = Instant::now();
        }
    }

    /// What a server of several models says of itself, in the place of a model's `/props`.
    pub(super) fn props_of_all(&self) -> Json {
        // Zero says that there is no limit.
        let most = Some(self.most()).filter(|most| *most != usize::MAX);
        let settings = Json::object([
            ("params", Json::Object(Vec::new())),
            ("n_ctx", Json::Number(0.0)),
        ]);
        Json::object([
            ("role", Json::string("router")),
            ("max_instances", Json::Number(most.unwrap_or(0) as f64)),
            ("models_autoload", Json::Bool(self.loads_by_itself())),
            ("model_alias", Json::string("smallm")),
            ("model_path", Json::string("none")),
            ("default_generation_settings", settings),
            (
                "build_info",
                Json::String(format!("smallm {}", smallm::VERSION)),
            ),
        ])
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::super::testing::{self, Repo, ask_hub as ask, files_in, folder};
    use super::*;
    use crate::models;

    /// A server of the models in `folder` that loads small ones, and of which one stays.
    fn of(folder: &Path) -> Hub {
        let open = |name: &str, _: &Hub| match models::name_of(Path::new(name)) == "broken" {
            true => Err("it is broken".to_string()),
            false => Ok(testing::server(Path::new(name), 64)),
        };
        Hub::of_folder(folder.to_path_buf(), Box::new(open), 1, Vec::new(), false)
    }

    /// What a request says that names a model.
    fn naming(model: &str) -> String {
        format!(r#"{{"model": "{model}"}}"#)
    }

    /// The next event of this name.
    fn wait_for(news: &Receiver<String>, event: &str) -> Json {
        loop {
            let told = news.recv_timeout(Duration::from_secs(60)).unwrap();
            let told = Json::parse(&told).unwrap();
            if told.get("event").and_then(Json::as_str) == Some(event) {
                return told;
            }
        }
    }

    /// How each model is, by the list of them.
    fn states(hub: &Arc<Hub>) -> Vec<(String, String)> {
        let list = Json::parse(&ask(hub, "GET /models", "").1).unwrap();
        let text = |json: Option<&Json>| json.and_then(Json::as_str).unwrap().to_string();
        let state = |model: &Json| {
            let value = model.get("status").and_then(|status| status.get("value"));
            (text(model.get("id")), text(value))
        };
        let models = list.get("data").and_then(Json::as_array).unwrap();
        models.iter().map(state).collect()
    }

    fn is_so(hub: &Arc<Hub>, expected: &[(&str, &str)]) {
        let states = states(hub);
        let states: Vec<(&str, &str)> = states.iter().map(|(a, b)| (&a[..], &b[..])).collect();
        assert_eq!(states, expected);
    }

    #[test]
    fn models_are_loaded_and_unloaded() {
        let folder = folder("router", &["broken.gguf"]);
        for name in ["one.gguf", "two.gguf"] {
            std::fs::write(folder.join(name), testing::small_model()).unwrap();
        }
        let hub = Arc::new(of(&folder));
        let news = hub.news.listen();
        let hear = || {
            let told: Vec<String> = news.try_iter().collect();
            told.join("\n")
        };
        let load = |model: &str| ask(&hub, "POST /models/load", &naming(model));
        let done = (200, r#"{"success":true}"#.to_string());
        assert_eq!(load("one"), done);
        is_so(
            &hub,
            &[
                ("broken", "unloaded"),
                ("one", "loaded"),
                ("two", "unloaded"),
            ],
        );
        let architecture = r#"{"input_modalities":["text"],"output_modalities":["text"]}"#;
        assert_eq!(
            hear(),
            format!(
                "{}\n{}",
                r#"{"model":"one","event":"model_status","data":{"status":"loading"}}"#,
                format_args!(
                    "{}{architecture}}}}}}}",
                    r#"{"model":"one","event":"status_change","data":{"status":"loaded","info":{"architecture":"#
                )
            )
        );
        assert_eq!((load("one").0, load("three").0), (400, 404));
        // Only one stays.
        assert_eq!(load("two"), done);
        is_so(
            &hub,
            &[
                ("broken", "unloaded"),
                ("one", "unloaded"),
                ("two", "loaded"),
            ],
        );
        let gone =
            r#"{"model":"one","event":"status_change","data":{"status":"unloaded","exit_code":0}}"#;
        assert!(hear().contains(gone));
        let (status, said) = load("broken");
        assert!(status == 500 && said.contains("it is broken"), "{said}");
        assert!(hear().contains(r#""exit_code":1"#));
        let (_, list) = ask(&hub, "GET /models", "");
        assert!(
            list.contains(r#"{"value":"unloaded","failed":true}"#),
            "{list}"
        );

        // One is shown by itself, too. The place of this one was needed for the last try.
        assert_eq!(load("two"), done);
        let (status, two) = ask(&hub, "GET /v1/models/two", "");
        let two = Json::parse(&two).unwrap();
        assert_eq!(
            (status, two.get("context_length")),
            (200, Some(&Json::Number(64.0)))
        );
        let trained = two.get("meta").and_then(|meta| meta.get("n_ctx_train"));
        assert_eq!(trained, Some(&Json::Number(64.0)));
        assert!(two.get("created").and_then(Json::as_f64) > Some(1.7e9));
        assert_eq!(ask(&hub, "GET /v1/models/three", "").0, 404);

        let unload = |line: &str, model: &str| ask(&hub, line, &naming(model));
        assert_eq!(unload("POST /models/unload?wait=1", "two"), done);
        assert_eq!(unload("POST /models/unload", "two").0, 400);
        assert_eq!(unload("POST /models/unload", "three").0, 404);
        for (line, status) in [
            ("GET /models/load", 405),
            ("PUT /models", 405),
            ("POST /models/sse", 405),
            ("POST /models/load", 400),
            ("DELETE /models", 400),
        ] {
            assert_eq!(ask(&hub, line, "{}").0, status, "{line}");
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_model_in_use_is_waited_for() {
        let folder = folder("leaving", &[]);
        std::fs::write(folder.join("one.gguf"), testing::small_model()).unwrap();
        let hub = &Arc::new(of(&folder));
        let used = hub.model(Some("one")).unwrap();
        std::thread::scope(|scope| {
            let waits = scope.spawn(|| ask(hub, "POST /models/unload?wait=1", &naming("one")));
            while !hub.is_leaving("one") {
                std::thread::sleep(MOMENT);
            }
            assert!(!waits.is_finished());
            is_so(hub, &[("one", "loaded")]);
            drop(used);
            hub.unload_rested();
            assert_eq!(waits.join().unwrap().0, 200);
        });
        is_so(hub, &[("one", "unloaded")]);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_model_is_only_loaded_when_somebody_asks_for_that() {
        let folder = folder("autoload", &[]);
        for name in ["one.gguf", "two.gguf"] {
            std::fs::write(folder.join(name), testing::small_model()).unwrap();
        }
        let hub = Arc::new(of(&folder).loading(false));
        let body = r#"{"model": "one", "prompt": "a", "max_tokens": 1}"#;
        let write = |line: &str| ask(&hub, line, body);
        let (status, said) = write("POST /v1/completions");
        assert!(status == 400 && said.contains("/models/load"), "{said}");
        let chat = r#"{"model": "one", "messages": [{"role": "user", "content": "a"}]}"#;
        assert_eq!(ask(&hub, "POST /api/chat", chat).0, 400);
        assert_eq!(write("POST /v1/completions?autoload=true").0, 200);
        // It is loaded now.
        assert_eq!(write("POST /v1/completions").0, 200);
        assert_eq!(write("POST /v1/completions?autoload=false").0, 200);
        let (status, props) = ask(&hub, "GET /props", "");
        assert_eq!(status, 200);
        for part in [
            r#""role":"router""#,
            r#""models_autoload":false"#,
            r#""max_instances":1"#,
        ] {
            assert!(props.contains(part), "{props}");
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_model_is_downloaded_in_the_background() {
        if !testing::has_curl() {
            return;
        }
        let folder = folder("background", &["old.gguf", "other.gguf"]);
        let publish = |is_slow: bool| {
            let files = vec![("Small-Q4_0.gguf", testing::small_model())];
            let repo = Repo {
                files,
                is_slow,
                ..Repo::default()
            };
            testing::publish("org/Small-GGUF", repo);
        };
        let hub = Arc::new(of(&folder));
        let news = hub.news.listen();
        let name = "org/Small-GGUF:Q4_0";
        let ask_for = |line: &str| ask(&hub, line, &naming(name)).0;
        let [old, other] = ["old", "other"].map(|name| (name, "unloaded"));

        publish(true);
        assert_eq!(ask_for("POST /models"), 200);
        let told = wait_for(&news, "download_progress");
        assert_eq!(told.get("model"), Some(&Json::string(name)));
        let told = told.to_text();
        assert!(
            told.contains("/org/Small-GGUF/resolve/main/Small-Q4_0.gguf"),
            "{told}"
        );
        is_so(&hub, &[old, other, (name, "downloading")]);
        // Nobody needs it twice.
        assert_eq!(ask_for("POST /models"), 200);
        assert_eq!(states(&hub).len(), 3);
        assert_eq!(ask_for("POST /v1/completions"), 404);

        assert_eq!(ask_for("POST /models/unload"), 200);
        let told = wait_for(&news, "download_failed");
        assert_eq!(
            told.get("data"),
            Some(&Json::object([("stopped", Json::Bool(true))]))
        );
        is_so(&hub, &[old, other, (name, "incomplete")]);
        // Clients find the same members in each line of the list.
        let (_, list) = ask(&hub, "GET /models", "");
        for member in ["aliases", "created", "status", "can_remove"] {
            let count = list.matches(&format!(r#""{member}":"#)).count();
            assert_eq!(count, 3, "{member}: {list}");
        }

        publish(false);
        assert_eq!(ask_for("POST /models"), 200);
        wait_for(&news, "download_finished");
        is_so(&hub, &[("Small-Q4_0", "unloaded"), old, other]);
        let (_, list) = ask(&hub, "GET /models", "");
        assert!(list.contains(&format!(r#""aliases":["{name}"]"#)), "{list}");
        assert_eq!(
            std::fs::read(folder.join("Small-Q4_0.gguf")).unwrap(),
            testing::small_model()
        );
        // It is found by both names.
        assert_eq!(ask_for("POST /models/load"), 200);
        is_so(&hub, &[("Small-Q4_0", "loaded"), old, other]);

        let line = "DELETE /models?model=org%2FSmall-GGUF%3AQ4_0";
        assert_eq!(ask(&hub, line, "").0, 200);
        assert_eq!(
            wait_for(&news, "model_remove").get("model"),
            Some(&Json::string("Small-Q4_0"))
        );
        let rest = ["old.gguf", "other.gguf", "places.txt"];
        assert_eq!(files_in(&folder), rest);
        assert_eq!(ask(&hub, line, "").0, 404);

        // One that is deleted while it comes, and what one that broke off has left.
        publish(true);
        assert_eq!(ask_for("POST /models"), 200);
        wait_for(&news, "download_progress");
        assert_eq!(ask(&hub, line, "").0, 200);
        wait_for(&news, "download_failed");
        assert_eq!(files_in(&folder), rest);
        assert_eq!(ask_for("POST /models"), 200);
        wait_for(&news, "download_progress");
        assert_eq!(ask_for("POST /models/unload"), 200);
        wait_for(&news, "download_failed");
        assert_eq!(files_in(&folder).len(), 4);
        assert_eq!(ask(&hub, line, "").0, 200);
        is_so(&hub, &[old, other]);
        assert_eq!(files_in(&folder), rest);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn what_cannot_be_downloaded_is_told_at_once() {
        let folder = folder("nowhere", &["a.gguf"]);
        let hub = Arc::new(of(&folder));
        let pull = |name: &str| ask(&hub, "POST /models", &naming(name));
        for name in ["llama3.2", "https://example.com/a.gguf", "../a"] {
            let (status, said) = pull(name);
            assert!(
                status == 400 && said.contains("Hugging Face"),
                "{name}: {said}"
            );
        }
        if testing::has_curl() {
            assert!(pull("org/none:Q4_0").1.contains("has no repository"));
            let files = vec![("Other-Q8_0.gguf", Vec::new())];
            let repo = Repo {
                files,
                ..Repo::default()
            };
            testing::publish("org/Other-GGUF", repo);
            assert_eq!(pull("org/Other-GGUF:Q4_0").0, 400);
        }
        // Those who may not change the models may load them.
        let from = |line: &str, body: &str| testing::send(&hub, line, "", body, false).0;
        assert_eq!(from("POST /models", &naming("org/none")), 403);
        assert_eq!(from("DELETE /models?model=a", ""), 403);
        assert_eq!(from("POST /models/load", &naming("b")), 404);
        std::fs::remove_dir_all(&folder).unwrap();
        // A server of certain models keeps those.
        let models = ["a", "b"].map(|name| (name.to_string(), name.to_string()));
        let open = Box::new(|name: &str, _: &Hub| Err(name.to_string()));
        let hub = Arc::new(Hub::new(models.to_vec(), open, 1, Vec::new()));
        for line in ["POST /models", "DELETE /models?model=a"] {
            assert_eq!(ask(&hub, line, &naming("org/none")).0, 400, "{line}");
        }
    }

    /// Somebody who hears the events for a while.
    struct Listens {
        heard: Arc<Mutex<Vec<u8>>>,
        has_left: Arc<AtomicBool>,
    }

    impl io::Write for Listens {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            lock(&self.heard).write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Client for Listens {
        fn gone(&self) -> bool {
            self.has_left.load(Ordering::Relaxed)
        }
    }

    #[test]
    fn clients_hear_what_becomes_of_the_models() {
        let folder = folder("news", &["a.gguf"]);
        let hub = Arc::new(of(&folder));
        let heard = Arc::new(Mutex::new(Vec::new()));
        let has_left = Arc::new(AtomicBool::new(false));
        let mut client = Listens {
            heard: Arc::clone(&heard),
            has_left: Arc::clone(&has_left),
        };
        let own = Arc::clone(&hub);
        let listens = std::thread::spawn(move || {
            let line = "GET /models/sse HTTP/1.1\r\n\r\n";
            let request = Request::read(&mut line.as_bytes()).unwrap().unwrap();
            own.route(&request, &mut client).unwrap();
        });
        let has = |text: &str| {
            let heard = String::from_utf8(lock(&heard).clone()).unwrap();
            heard.contains(text)
        };
        let wait = |text: &str| {
            let began = Instant::now();
            while !has(text) {
                assert!(began.elapsed() < Duration::from_secs(60), "{text}");
                std::thread::sleep(MOMENT);
            }
        };
        wait("text/event-stream");
        assert_eq!(ask(&hub, "DELETE /models?model=a", "").0, 200);
        wait("data: {\"model\":\"a\",\"event\":\"model_remove\"}\n\n");
        // One that somebody puts into the folder is there with the next look at the list.
        assert!(!has("models_reload"));
        std::fs::write(folder.join("b.gguf"), "").unwrap();
        is_so(&hub, &[("b", "unloaded")]);
        wait("data: {\"model\":\"*\",\"event\":\"models_reload\"}\n\n");
        has_left.store(true, Ordering::Relaxed);
        listens.join().unwrap();
        // Nobody is told any more.
        hub.news.tell("nothing", "a", None);
        assert!(lock(&hub.news.0).is_empty());
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
