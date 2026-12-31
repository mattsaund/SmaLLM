//! Makes models of others or of files, in Ollama's API.
//!
//! | Method | Path                | Purpose                                |
//! |--------|---------------------|----------------------------------------|
//! | POST   | `/api/create`       | Makes a model.                         |
//! | HEAD   | `/api/blobs/DIGEST` | Says whether a file is here.           |
//! | POST   | `/api/blobs/DIGEST` | Takes a file that is to become a model. |
//!
//! A model that is made of another one is a Modelfile in the folder of the models, and
//! takes no space of its own (`modelfile.rs`). A client on another machine that has a model
//! itself sends the files first, each by its SHA-256, and says then what they are called.
//! They may be GGUF files, or a model or an adapter in the form of Hugging Face's libraries,
//! which is converted.
//!
//! The files wait in a folder of their own, next to the models. What is made of them takes
//! them away from there, so they do not need their space twice. Those that nobody makes
//! anything of are deleted after two days.
//!
//! Who may do this is as for the rest of the requests that change models (`library.rs`).

use std::fs::{self, File};
use std::io::{self, BufRead, Read};
use std::path::{MAIN_SEPARATOR, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

use smallm::convert::{self, Conversion};
use smallm::error::Error;
use smallm::files;
use smallm::gguf::{Gguf, Mapping, Part};
use smallm::json::Json;
use smallm::pulse;
use smallm::quantize::{self, Mix, Plan};
use smallm::sha256::Sha256;
use smallm::threads::{self, ThreadPool};

use super::api::send_json;
use super::http::{self, Client, Request};
use super::hub::Hub;
use super::library::{TELL_EVERY, file_name, named, send_error_line, status};
use super::ollama::refuse;
use crate::commands::pull;
use crate::modelfile::Modelfile;
use crate::models;
use crate::watch::WATCH;

/// The path of the files that models are made of. The SHA-256 of one follows it.
pub(super) const FILES: &str = "/api/blobs/";

/// Where they wait, in the folder of the models.
pub const UPLOADS: &str = ".smallm-uploads";

/// How long they wait there.
const KEPT: Duration = Duration::from_secs(2 * 24 * 60 * 60);

/// Numbers what is written at the same time.
static COUNT: AtomicU64 = AtomicU64::new(0);

impl Hub {
    /// Whether the body of a request is one of these files, which may not fit into memory.
    pub(super) fn receives(request: &Request) -> bool {
        request.method == "POST" && request.path.starts_with(FILES)
    }

    /// Takes a file, whose bytes are still to come from `reader`.
    pub(super) fn receive(
        &self,
        request: &Request,
        reader: &mut impl BufRead,
        out: &mut impl Client,
    ) -> io::Result<()> {
        let work = self.watched(request);
        let answered = self.take_file(request, reader, out);
        drop(work);
        WATCH.done();
        answered
    }

    fn take_file(
        &self,
        request: &Request,
        reader: &mut impl BufRead,
        out: &mut impl Client,
    ) -> io::Result<()> {
        if let Err(message) = self.may_manage(request, out.is_here()) {
            return refuse(out, 403, message);
        }
        let (folder, hash) = match self.uploads_for(request) {
            Ok(both) => both,
            Err(message) => return refuse(out, 400, &message),
        };
        clean(&folder);
        if upload(&folder, &hash).is_file() {
            return http::respond(out, 200, "text/plain", b"");
        }
        let mut body = match request.body_from(reader) {
            Ok(body) => body,
            Err(rejection) => return refuse(out, rejection.status, rejection.message),
        };
        request.go_on(out)?;
        match store(&folder, &hash, &mut body) {
            Ok(()) => http::respond(out, 201, "text/plain", b""),
            Err(message) => refuse(out, 400, &message),
        }
    }

    /// Says whether a file is here.
    pub(super) fn show_file(&self, request: &Request, out: &mut impl Client) -> io::Result<()> {
        let (folder, hash) = match self.uploads_for(request) {
            Ok(both) => both,
            Err(message) => return refuse(out, 400, &message),
        };
        let is_here = upload(&folder, &hash).is_file();
        let status = if is_here { 200 } else { 404 };
        http::respond(out, status, "text/plain", b"")
    }

    /// The folder in which files wait, and the SHA-256 of the one that a request is about.
    fn uploads_for(&self, request: &Request) -> Result<(PathBuf, String), String> {
        let folder = self.folder().ok_or(KEEPS_ITS_OWN)?;
        let hash = hash_of(&request.path[FILES.len()..]);
        let hash = hash.ok_or("a file is named by its SHA-256, as in sha256:0123...")?;
        Ok((folder.join(UPLOADS), hash))
    }

    /// Makes a model.
    pub(super) fn create(&self, body: &Json, out: &mut impl Client) -> io::Result<()> {
        let Some(folder) = self.folder() else {
            return refuse(out, 400, KEEPS_ITS_OWN);
        };
        let wish = match Wish::read(body) {
            Ok(wish) => wish,
            Err(message) => return refuse(out, 400, &message),
        };
        let streams = body.get("stream") != Some(&Json::Bool(false));
        if streams {
            http::start_stream(out, "application/x-ndjson")?;
        }
        let made = self.make(folder, wish, &mut Listener::new(out, streams));
        self.look_again();
        match made {
            Ok(()) if streams => http::send_line(out, &status("success").to_text()),
            Ok(()) => send_json(out, 200, &status("success")),
            Err(message) if streams => send_error_line(out, &message),
            Err(message) => refuse(out, 400, &message),
        }
    }

    fn make(
        &self,
        folder: &Path,
        wish: Wish,
        out: &mut Listener<'_, impl Client>,
    ) -> Result<(), String> {
        let uploads = folder.join(UPLOADS);
        let given = Given::read(&uploads, &wish)?;
        let bench = Bench::new(&uploads)?;
        self.make_of(given, folder, &wish, &bench, out)
            .map_err(|message| bench.plain(&message))?;
        // What has become a model needs its space only once.
        for (_, hash) in wish.files.iter().chain(&wish.adapters) {
            let _ = fs::remove_file(upload(&uploads, hash));
        }
        Ok(())
    }

    fn make_of(
        &self,
        given: Given,
        folder: &Path,
        wish: &Wish,
        bench: &Bench,
        out: &mut Listener<'_, impl Client>,
    ) -> Result<(), String> {
        let mut made = wish.made.clone();
        // What is ready, and what it will be called.
        let mut ready: Vec<(PathBuf, PathBuf)> = Vec::new();

        let base = match &wish.from {
            Some(from) => Some(self.base(folder, from, out)?),
            None => None,
        };
        // One that has another way to write the same name is the same.
        let same_name =
            |entry: &models::Entry| models::plain(&entry.name) == models::plain(&wish.name);
        let old = models::list(folder).into_iter().find(same_name);
        let name = old
            .as_ref()
            .map_or(wish.name.clone(), |old| old.name.clone());
        let file = |end: &str| folder.join(format!("{name}{end}"));
        if let Some(base) = &base {
            made.from = vec![base.name.clone()];
            if models::is_modelfile(&base.path) {
                let mut other = models::read(&base.path)?;
                let own = models::rename_beside(folder, &base.path, &mut other, &name);
                for (to, from) in own {
                    ready.push((bench.link(&from)?, to));
                }
                made = made.over(other);
            }
        }

        // The weights, if they are not those of the other model.
        let has_weights = !given.weights.is_empty() || given.converts();
        let is_new = has_weights || wish.mix.is_some();
        match (&base, has_weights) {
            (Some(_), true) => {
                let message = "a model is made of another one or of files, not of both";
                return Err(message.to_string());
            }
            (None, false) => return Err(NOTHING.to_string()),
            _ => {}
        }
        check_old(folder, &name, old.as_ref(), base.as_ref(), is_new)?;
        let whole = file(".gguf");
        let model = match given.sources.is_empty() {
            true => None,
            false => Some(bench.folder(MODEL, &name, &given.sources)?),
        };
        match (&given.weights[..], wish.mix) {
            ([], mix) if given.converts() => {
                let model = model.as_ref().ok_or(NOTHING)?;
                ready.push((convert(model, mix, None, bench, out)?, whole));
            }
            ([], None) => {}
            ([], Some(mix)) => {
                let base = base.as_ref().ok_or(NOTHING)?;
                let weights = models::find(&base.path.to_string_lossy())?.path;
                if models::weights_of(folder, &whole).is_some_and(|own| own == weights) {
                    let message = "give the model another name, since it is made of the old one";
                    return Err(message.to_string());
                }
                let theirs = Gguf::open(&weights).map_err(|error| error.to_string())?;
                ready.push((pack(&theirs, mix, bench, out)?, whole));
                match &models::encoders_of(folder, &weights)[..] {
                    [] => {}
                    [one] => ready.push((bench.link(one)?, file(models::ENCODER_SUFFIX))),
                    _ => return Err("the model has several files of encoders".to_string()),
                }
            }
            (weights, mix) => {
                out.say("parsing GGUF");
                let names = names_of_parts(weights, &name)?;
                // One may be damaged, or a part whose name does not say so.
                let model = open(weights)?;
                match mix {
                    None => {
                        let parts = weights.iter().zip(names);
                        ready.extend(
                            parts.map(|((_, path), name)| (path.clone(), folder.join(name))),
                        );
                    }
                    Some(mix) => ready.push((pack(&model, mix, bench, out)?, whole)),
                }
            }
        }
        if let Some(encoders) = &given.encoders {
            let target = file(models::ENCODER_SUFFIX);
            if ready.iter().any(|(_, to)| *to == target) {
                return Err("the model has encoders already".to_string());
            }
            if !is_new {
                made.from.push(format!("{name}{}", models::ENCODER_SUFFIX));
            }
            ready.push((encoders.clone(), target));
        }

        // The adapters follow those that the other model has.
        let own = |adapter: &&String| models::is_beside(adapter) && !adapter.contains(['/', '\\']);
        let count = made.adapters.iter().filter(own).count();
        let mut files = given.adapters.clone();
        if !given.adapter_sources.is_empty() {
            let adapter = bench.folder(ADAPTER, &name, &given.adapter_sources)?;
            let has_settings = |folder: &&PathBuf| folder.join("config.json").is_file();
            let sent = model.iter().chain([&adapter]).find(has_settings);
            // The file of the model says the same.
            let base = match (sent, &base) {
                (Some(folder), _) => folder.clone(),
                (None, Some(base)) => models::find(&base.path.to_string_lossy())?.path,
                (None, None) => {
                    let first = given.weights.first().map(|(_, path)| path.clone());
                    first.ok_or(NEEDS_SETTINGS)?
                }
            };
            files.push(convert(&adapter, None, Some(&base), bench, out)?);
        }
        for (at, adapter) in files.into_iter().enumerate() {
            let target = models::adapter_of(folder, &name, count + at + 1);
            let named = target.file_name().unwrap_or_default().to_string_lossy();
            made.adapters.push(named.into_owned());
            ready.push((adapter, target));
        }

        out.say("writing manifest");
        if let Some(old) = &old {
            // Not every system writes over a file that is in use.
            self.forget(&old.path);
        }
        let says_more = made
            != Modelfile {
                from: made.from.clone(),
                ..Modelfile::default()
            };
        if is_new {
            made.from = vec![name.clone()];
        }
        let made = (!is_new || says_more).then_some(made);
        place(folder, &name, old.as_ref(), &ready, made.as_ref())?;
        eprintln!("made {name}");
        Ok(())
    }

    /// The model that another one is to be made of, downloaded if it is not here.
    fn base(
        &self,
        folder: &Path,
        from: &str,
        out: &mut Listener<'_, impl Client>,
    ) -> Result<models::Entry, String> {
        out.say("reading model metadata");
        let missing = || format!("model '{from}' not found");
        let path = match self.whole_one(from) {
            Some(path) => path,
            None => {
                let place = pull::repository(from).ok_or_else(missing)?;
                self.fetch(&place, out.streams, out.client)?
            }
        };
        let mut models = models::list(folder).into_iter();
        let is_it =
            |model: &models::Entry| model.path == path || model.name == models::name_of(&path);
        models.find(is_it).ok_or_else(missing)
    }
}

/// What a server of certain models says to those who want to make others.
pub(super) const KEEPS_ITS_OWN: &str =
    "this server was started for certain models, and keeps those";

/// What a request needs.
const NOTHING: &str = "the request names no model to make this of, in 'from' or in 'files'";

/// What an adapter needs that is to be converted.
const NEEDS_SETTINGS: &str = "an adapter in this form is converted with the help of its \
    model's config.json. Send that among the files, or the adapter as GGUF";

/// What a request asks for.
struct Wish {
    name: String,
    from: Option<String>,
    /// Files, each by its name and its SHA-256.
    files: Vec<(String, String)>,
    adapters: Vec<(String, String)>,
    /// The type of the weights, if they are to get another one.
    mix: Option<Mix>,
    /// What else there is to say of the model.
    made: Modelfile,
}

impl Wish {
    fn read(body: &Json) -> Result<Wish, String> {
        let name = named(body, &["model", "name"]).ok_or("the request has no model")?;
        let name = file_name(name).ok_or("a model's name has letters, digits and - _ . in it")?;
        let files = files_in(body, "files")?;
        let from = named(body, &["from"]).map(str::to_string);
        if from.is_none() && files.is_empty() {
            return Err(NOTHING.to_string());
        }
        let mix = match named(body, &["quantize", "quantization"]) {
            None => None,
            // What Ollama calls the usual types of so many bits.
            Some(name) if name.eq_ignore_ascii_case("int4") => Some(Mix::Q4KM),
            Some(name) if name.eq_ignore_ascii_case("int8") => Some(Mix::Q8_0),
            Some(name) => Some(Mix::from_name(name).ok_or_else(|| {
                let names: Vec<&str> = Mix::all().map(Mix::name).collect();
                format!("'{name}' is no type. There are {}", names.join(", "))
            })?),
        };
        // Paths on this machine are nothing that a client may name.
        let rest = match body {
            Json::Object(members) => {
                let is_file = |name: &str| ["from", "files", "adapters"].contains(&name);
                let rest = members.iter().filter(|(name, _)| !is_file(name));
                Json::Object(rest.cloned().collect())
            }
            _ => return Err(NOTHING.to_string()),
        };
        Ok(Wish {
            name,
            from,
            files,
            adapters: files_in(body, "adapters")?,
            mix,
            made: Modelfile::from_json(&rest)?,
        })
    }
}

/// The files that a member of a request names, each with its SHA-256.
fn files_in(body: &Json, member: &str) -> Result<Vec<(String, String)>, String> {
    let files = match body.get(member) {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(Json::Object(files)) => files,
        Some(_) => {
            return Err(format!(
                "'{member}' has the names of files with their SHA-256"
            ));
        }
    };
    let read = |(name, digest): &(String, Json)| {
        let hash = digest.as_str().and_then(hash_of);
        let hash = hash.ok_or_else(|| format!("the file {name} has no SHA-256"))?;
        // They all go into one folder.
        let plain = name.rsplit(['/', '\\']).next().unwrap_or_default();
        let is_name = !plain.is_empty()
            && !plain.starts_with('.')
            && !plain.contains(|c: char| c.is_control() || ":*?\"<>|".contains(c));
        match is_name {
            true => Ok((plain.to_string(), hash)),
            false => Err(format!("a file cannot be called '{name}'")),
        }
    };
    files.iter().map(read).collect()
}

/// The hexadecimal digits of a SHA-256 as Ollama writes it.
fn hash_of(digest: &str) -> Option<String> {
    let hash = digest.strip_prefix("sha256")?.strip_prefix([':', '-'])?;
    let is_hash = hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit());
    is_hash.then(|| hash.to_ascii_lowercase())
}

/// Where a file waits.
fn upload(uploads: &Path, hash: &str) -> PathBuf {
    uploads.join(format!("sha256-{hash}"))
}

/// Writes a file that comes in to the drive, if it has the SHA-256 that it should have.
fn store(uploads: &Path, hash: &str, body: &mut impl Read) -> Result<(), String> {
    fs::create_dir_all(uploads)
        .map_err(|error| format!("could not make {}: {error}", uploads.display()))?;
    // Two clients may send the same one at once.
    let number = COUNT.fetch_add(1, Ordering::Relaxed);
    let new = uploads.join(format!("new-{}-{number}", std::process::id()));
    let mut buffer = vec![0; 1 << 17];
    let written = files::replace(&new, &mut |out| {
        let mut sum = Sha256::new();
        loop {
            let count = {
                // It gets on as fast as the client sends it.
                let _outside = pulse::outside();
                body.read(&mut buffer)?
            };
            if count == 0 {
                break;
            }
            sum.update(&buffer[..count]);
            out.write_all(&buffer[..count])?;
        }
        match sum.finish() == hash {
            true => Ok(()),
            false => Err(Error::Format("its SHA-256 is another one".to_string())),
        }
    });
    written.map_err(|error| format!("the file was not taken: {error}"))?;
    fs::rename(&new, upload(uploads, hash)).map_err(|error| error.to_string())
}

/// Deletes what has waited for too long, and what a program that ended has left.
pub(super) fn clean(uploads: &Path) {
    let entries = fs::read_dir(uploads).into_iter().flatten().flatten();
    for entry in entries {
        let changed = entry.metadata().and_then(|about| about.modified());
        let age = changed.map(|changed| SystemTime::now().duration_since(changed));
        if !age.is_ok_and(|age| age.is_ok_and(|age| age > KEPT)) {
            continue;
        }
        let _ = match entry.path().is_dir() {
            true => fs::remove_dir_all(entry.path()),
            false => fs::remove_file(entry.path()),
        };
    }
}

/// The files of a request, by what is in them.
#[derive(Default)]
struct Given {
    /// Those with the weights of a model, by name.
    weights: Vec<(String, PathBuf)>,
    encoders: Option<PathBuf>,
    adapters: Vec<PathBuf>,
    /// Those of a model that is to be converted, by name. There may be no more than the
    /// `config.json` of the model that an adapter is for.
    sources: Vec<(String, PathBuf)>,
    /// Those of an adapter that is to be converted.
    adapter_sources: Vec<(String, PathBuf)>,
}

impl Given {
    fn read(uploads: &Path, wish: &Wish) -> Result<Given, String> {
        let mut given = Given::default();
        let files = wish.files.iter().map(|file| (file, false));
        let adapters = wish.adapters.iter().map(|file| (file, true));
        for ((name, hash), is_adapter) in files.chain(adapters) {
            let path = upload(uploads, hash);
            let mut start = [0; 4];
            let read = File::open(&path).and_then(|mut file| file.read(&mut start));
            if read.is_err() {
                let send = "Send it to /api/blobs/ with its SHA-256 first";
                return Err(format!("the file {name} is not here. {send}"));
            }
            if &start != b"GGUF" {
                // What PEFT calls the two files of an adapter.
                let is_adapter = is_adapter || name.starts_with("adapter_");
                let sources = match is_adapter {
                    true => &mut given.adapter_sources,
                    false => &mut given.sources,
                };
                sources.push((name.clone(), path));
                continue;
            }
            // Only the first part of a model says what it is, and all belong to that.
            let file = Gguf::open(&path);
            let text = |key: &str| {
                let text = file.as_ref().ok()?.get_str(key);
                text.map(str::to_string)
            };
            if text("general.type").as_deref() == Some("adapter") {
                given.adapters.push(path);
            } else if is_adapter {
                return Err(format!("{name} is no adapter"));
            } else if text("general.architecture").as_deref() == Some("clip") {
                if given.encoders.replace(path).is_some() {
                    return Err("there are two files of encoders".to_string());
                }
            } else {
                given.weights.push((name.clone(), path));
            }
        }
        if given.converts() && !given.weights.is_empty() {
            let (one, other) = (&given.sources[0].0, &given.weights[0].0);
            return Err(format!("{one} and {other} are of two models"));
        }
        Ok(given)
    }

    /// Whether there is a model to convert. Next to an adapter only one with weights is.
    fn converts(&self) -> bool {
        let is_weights = |(file, _): &(String, PathBuf)| file.ends_with(".safetensors");
        match self.adapter_sources.is_empty() {
            true => !self.sources.is_empty(),
            false => self.sources.iter().any(is_weights),
        }
    }
}

/// Opens a model whose file, or whose parts, have other names on the drive.
fn open(files: &[(String, PathBuf)]) -> Result<Gguf, String> {
    let mut files: Vec<&(String, PathBuf)> = files.iter().collect();
    // The names of parts have their numbers in them.
    files.sort();
    let paths: Vec<&Path> = files.iter().map(|(_, path)| path.as_path()).collect();
    let file = Mapping::open_all(&paths).and_then(|file| Gguf::parse(Arc::new(file)));
    file.map_err(|error| format!("{}: {error}", files[0].0))
}

/// What the files of a model are called when it gets the name `name`. They have to be the
/// parts of one model, all of them.
fn names_of_parts(files: &[(String, PathBuf)], name: &str) -> Result<Vec<String>, String> {
    let parts = files.iter().map(|(file, _)| Part::parse(file));
    let parts: Option<Vec<Part<'_>>> = parts.collect();
    let (Some(parts), true) = (parts, files.len() > 1) else {
        return match files {
            [_] => Ok(vec![format!("{name}.gguf")]),
            _ => Err("the files are of several models".to_string()),
        };
    };
    let is_there = |file: &String| files.iter().any(|(other, _)| other == file);
    let first = &parts[0];
    if parts.len() != first.count || !first.names().all(|file| is_there(&file)) {
        return Err(format!(
            "the model has {} parts, and some are missing",
            first.count
        ));
    }
    let named = |part: &Part<'_>| {
        Part {
            name,
            ..part.clone()
        }
        .names()
        .nth(part.number - 1)
    };
    Ok(parts.iter().filter_map(named).collect())
}

/// Checks that the model `old` may go for one that has the same name. One with weights is
/// not lost for a Modelfile, but it may get one that is about itself.
fn check_old(
    folder: &Path,
    name: &str,
    old: Option<&models::Entry>,
    base: Option<&models::Entry>,
    is_new: bool,
) -> Result<(), String> {
    let old_files = old
        .map(|old| models::all_files(folder, &old.path))
        .unwrap_or_default();
    let file = folder.join(format!("{name}.gguf"));
    if is_new && file.exists() && !old_files.contains(&file) {
        return Err(format!(
            "there is a file {name}.gguf already, which is another model"
        ));
    }
    let Some(old) = old else {
        return Ok(());
    };
    if is_new {
        return models::is_free(folder, &old.path);
    }
    let weights = |entry: &models::Entry| models::weights_of(folder, &entry.path);
    match weights(old) {
        Some(own) if base.and_then(weights).as_ref() != Some(&own) => Err(format!(
            "there is a model named {name} already, with weights of its own. Delete it first"
        )),
        _ => Ok(()),
    }
}

/// Puts the files of the model `name` where they belong, and `made` with them. What the
/// `old` one had and this one has not is deleted.
fn place(
    folder: &Path,
    name: &str,
    old: Option<&models::Entry>,
    ready: &[(PathBuf, PathBuf)],
    made: Option<&Modelfile>,
) -> Result<(), String> {
    let old_files = old
        .map(|old| models::all_files(folder, &old.path))
        .unwrap_or_default();
    for (from, to) in ready {
        fs::rename(from, to)
            .map_err(|error| format!("could not write {}: {error}", to.display()))?;
    }
    let new: Vec<PathBuf> = ready.iter().map(|(_, to)| to.clone()).collect();
    let path = match made {
        Some(made) => models::write(folder, name, made)?,
        None => {
            let mut weights = new
                .iter()
                .filter(|to| !models::is_beside(&to.to_string_lossy()));
            weights.next().cloned().unwrap_or_default()
        }
    };
    models::delete_rest(folder, old_files, &new, &path)?;
    files::sync_folder_of(&path).map_err(|error| error.to_string())
}

/// A folder to work in. It goes with everything in it when the work is done.
struct Bench(PathBuf);

/// The folders in it for what is to be converted, each with one that has the name of the
/// model, since the converter goes by that.
const MODEL: &str = "model";
const ADAPTER: &str = "adapter";

impl Bench {
    fn new(uploads: &Path) -> Result<Bench, String> {
        let number = COUNT.fetch_add(1, Ordering::Relaxed);
        let path = uploads.join(format!("work-{}-{number}", std::process::id()));
        fs::create_dir_all(&path)
            .map_err(|error| format!("could not make {}: {error}", path.display()))?;
        Ok(Bench(path))
    }

    /// A name in here that nothing has yet.
    fn new_path(&self) -> PathBuf {
        let number = COUNT.fetch_add(1, Ordering::Relaxed);
        self.0.join(format!("file-{number}"))
    }

    /// A second name for a file, or a copy of it.
    fn link(&self, file: &Path) -> Result<PathBuf, String> {
        let new = self.new_path();
        models::share(&[(new.clone(), file.to_path_buf())])?;
        Ok(new)
    }

    /// A folder `name` with these files, for one of the two kinds of things.
    fn folder(
        &self,
        kind: &str,
        name: &str,
        files: &[(String, PathBuf)],
    ) -> Result<PathBuf, String> {
        let folder = self.0.join(kind).join(name);
        fs::create_dir_all(&folder)
            .map_err(|error| format!("could not make {}: {error}", folder.display()))?;
        let pairs = files
            .iter()
            .map(|(name, path)| (folder.join(name), path.clone()));
        models::share(&pairs.collect::<Vec<_>>())?;
        Ok(folder)
    }

    /// A message without the place of this folder, which says nothing to a client.
    fn plain(&self, message: &str) -> String {
        let without = |message: String, kind: &str| {
            let place = self.0.join(kind).display().to_string();
            message.replace(&format!("{place}{MAIN_SEPARATOR}"), "")
        };
        without(without(message.to_string(), MODEL), ADAPTER)
    }
}

impl Drop for Bench {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Converts the model in `folder`, or the adapter, which is for the model in `base`.
/// Returns the new file.
fn convert(
    folder: &Path,
    mix: Option<Mix>,
    base: Option<&PathBuf>,
    bench: &Bench,
    out: &mut Listener<'_, impl Client>,
) -> Result<PathBuf, String> {
    out.say("converting model");
    let is_adapter = Conversion::is_adapter(folder);
    if !is_adapter && !folder.join("config.json").is_file() {
        return Err("the files are no model. One would have a config.json".to_string());
    }
    let options = convert::Options {
        mix,
        base: base.cloned(),
        ..convert::Options::default()
    };
    let text = |error: Error| error.to_string();
    let model = Conversion::new(folder, &options).map_err(text)?;
    if !model.is_whole() {
        let file = model.file().map_err(text)?;
        let options = quantize::Options::new(model.mix());
        let plan = model.plan(&file, &options).map_err(text)?;
        return write_plan(&plan, model.mix(), bench, out);
    }
    let new = bench.new_path();
    let pool = ThreadPool::new(threads::default_batch_threads());
    let (all, mut done) = (model.file_size(), 0);
    let what = format!("converting to {}", model.mix().name());
    let written = model.write(&new, &pool, &mut |part| {
        done += part.size() as u64;
        out.tell(&what, all, done);
    });
    written.map_err(text)?;
    // The file has more in it than the weights.
    out.tell(&what, all, all);
    Ok(new)
}

/// Packs the weights of a model. Returns the new file.
fn pack(
    model: &Gguf,
    mix: Mix,
    bench: &Bench,
    out: &mut Listener<'_, impl Client>,
) -> Result<PathBuf, String> {
    let options = quantize::Options::new(mix);
    let plan = Plan::new(model, &options).map_err(|error| error.to_string())?;
    write_plan(&plan, mix, bench, out)
}

fn write_plan(
    plan: &Plan<'_>,
    mix: Mix,
    bench: &Bench,
    out: &mut Listener<'_, impl Client>,
) -> Result<PathBuf, String> {
    let new = bench.new_path();
    let pool = ThreadPool::new(threads::default_batch_threads());
    let sizes = plan.changes().iter().map(|change| change.old_size as u64);
    let (all, mut done) = (sizes.sum(), 0);
    let what = format!("quantizing to {}", mix.name());
    let written = plan.write(&new, &pool, &mut |change| {
        done += change.old_size as u64;
        out.tell(&what, all, done);
    });
    written.map_err(|error| error.to_string())?;
    Ok(new)
}

/// A client that hears how far the work is, if it wants to. One that has left does not end
/// the work.
struct Listener<'c, C> {
    client: &'c mut C,
    streams: bool,
    told: Option<Instant>,
}

impl<'c, C: Client> Listener<'c, C> {
    fn new(client: &'c mut C, streams: bool) -> Listener<'c, C> {
        Listener {
            client,
            streams,
            told: None,
        }
    }

    fn say(&mut self, what: &str) {
        if self.streams {
            let _ = http::send_line(self.client, &status(what).to_text());
        }
    }

    /// Tells how much is done, now and then. Ollama's program shows a bar for it.
    fn tell(&mut self, what: &str, all: u64, done: u64) {
        let is_due = done >= all || self.told.is_none_or(|at| at.elapsed() >= TELL_EVERY);
        if !self.streams || !is_due {
            return;
        }
        self.told = Some(Instant::now());
        let line = Json::object([
            ("status", Json::string(what)),
            // It tells the bars apart by this.
            ("digest", Json::String(format!("sha256:{:064}", 0))),
            ("total", Json::Number(all as f64)),
            ("completed", Json::Number(done as f64)),
        ]);
        let _ = http::send_line(self.client, &line.to_text());
    }
}

#[cfg(test)]
mod tests {
    use smallm::model::Model;

    use super::super::api::Server;
    use super::super::testing::{self, Asks, ask_hub as ask, files_in, folder};
    use super::*;

    /// A server of the models in `folder` that loads small ones.
    fn of(folder: &Path) -> Arc<Hub> {
        let open = |name: &str, _: &Hub| -> Result<Server, String> {
            let found = models::find(name)?;
            let mut server = testing::server(&found.path, 64);
            server.made = found.made;
            Ok(server)
        };
        let folder = folder.to_path_buf();
        Arc::new(Hub::of_folder(folder, Box::new(open), 2, Vec::new(), false))
    }

    fn sum_of(bytes: &[u8]) -> String {
        let mut sum = Sha256::new();
        sum.update(bytes);
        sum.finish()
    }

    /// Sends a file under a SHA-256, as its body comes in a request with `headers`. Returns
    /// the status, and what the answer says.
    fn push(hub: &Hub, digest: &str, headers: &str, body: &[u8], is_here: bool) -> (u16, String) {
        let head = format!("POST {FILES}{digest} HTTP/1.1\r\n{headers}\r\n");
        let request = [head.as_bytes(), body].concat();
        let mut stream = &request[..];
        let request = Request::read_head(&mut stream).unwrap().unwrap();
        assert!(Hub::receives(&request));
        let answer = Vec::new();
        let mut client = Asks { answer, is_here };
        hub.receive(&request, &mut stream, &mut client).unwrap();
        let answer = String::from_utf8(client.answer).unwrap();
        let (head, body) = answer.rsplit_once("\r\n\r\n").unwrap();
        let status = head.lines().rev().find(|line| line.starts_with("HTTP/"));
        (status.unwrap()[9..12].parse().unwrap(), body.to_string())
    }

    /// Sends a file as it should be sent, unless it is there. Returns its SHA-256.
    fn send(hub: &Hub, bytes: &[u8]) -> String {
        let digest = format!("sha256:{}", sum_of(bytes));
        let length = format!("content-length: {}\r\n", bytes.len());
        let status = push(hub, &digest, &length, bytes, true).0;
        assert!(status == 201 || status == 200, "{status}");
        digest
    }

    /// A GGUF file without tensors that says this of itself, and that it is one of so many.
    fn saying(entries: &[(&str, &str)], parts: u32) -> Vec<u8> {
        let text = |text: &str| [&(text.len() as u64).to_le_bytes()[..], text.as_bytes()].concat();
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(0u64.to_le_bytes());
        file.extend((entries.len() as u64 + 1).to_le_bytes());
        for (key, value) in entries {
            file.extend([&text(key), &8u32.to_le_bytes()[..], &text(value)].concat());
        }
        let count = [4u32.to_le_bytes(), parts.to_le_bytes()].concat();
        file.extend([text("split.count"), count].concat());
        file
    }

    #[test]
    fn a_file_is_taken_by_its_sha_256() {
        let folder = folder("uploads", &[]);
        let hub = of(&folder);
        let uploads = folder.join(UPLOADS);
        let digest = format!("sha256:{}", sum_of(b"hello"));
        let is_here = || ask(&hub, &format!("HEAD {FILES}{digest}"), "").0;
        let five = "content-length: 5\r\n";
        assert_eq!(is_here(), 404);
        // One that is something else, or breaks off, leaves nothing.
        let (status, said) = push(&hub, &digest, five, b"other", true);
        assert!(status == 400 && said.contains("SHA-256"), "{said}");
        assert_eq!(
            push(&hub, &digest, "content-length: 9\r\n", b"hello", true).0,
            400
        );
        assert!(files_in(&uploads).is_empty());
        assert_eq!(push(&hub, &digest, five, b"hello", false).0, 403);
        assert_eq!(is_here(), 404);
        // Ollama's client sends it in chunks.
        let chunks = "transfer-encoding: chunked\r\nexpect: 100-continue\r\n";
        let body = b"2\r\nhe\r\n3\r\nllo\r\n0\r\n\r\n";
        assert_eq!(push(&hub, &digest, chunks, body, true).0, 201);
        assert_eq!(is_here(), 200);
        assert_eq!(files_in(&uploads), [digest.replace(':', "-")]);
        // It need not come twice.
        assert_eq!(push(&hub, &digest, five, b"", true).0, 200);
        for digest in ["", "sha256:12", "../../a", &digest.replace("sha256", "md5")] {
            assert_eq!(push(&hub, digest, five, b"hello", true).0, 400, "{digest}");
            assert_eq!(ask(&hub, &format!("HEAD {FILES}{digest}"), "").0, 400);
        }
        // Nobody has made anything of it for days.
        let file = File::options()
            .write(true)
            .open(uploads.join(digest.replace(':', "-")));
        let long_ago = SystemTime::now() - KEPT - Duration::from_secs(60);
        file.unwrap().set_modified(long_ago).unwrap();
        send(&hub, b"another");
        assert_eq!((is_here(), files_in(&uploads).len()), (404, 1));
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_model_is_made_of_another() {
        let folder = folder("of-another", &["smol-Q4_0.gguf", "other.gguf"]);
        let hub = of(&folder);
        let create = |body: &str| ask(&hub, "POST /api/create", body);
        let read = |file: &str| fs::read_to_string(folder.join(file)).unwrap();
        let body = r#"{"model": "Mario", "from": "smol", "system": "You are Mario."}"#;
        let lines = [
            r#"{"status":"reading model metadata"}"#,
            r#"{"status":"writing manifest"}"#,
            r#"{"status":"success"}"#,
            "",
        ];
        assert_eq!(create(body), (200, lines.join("\n")));
        let expected = "FROM smol-Q4_0\nSYSTEM You are Mario.\n";
        assert_eq!(read("Mario.modelfile"), expected);
        // One that is made of that has what it has, and does not need it.
        let done = (200, r#"{"status":"success"}"#.to_string());
        let body = r#"{"model": "luigi", "from": "mario:latest", "parameters": {"top_k": 5},
                       "stream": false}"#;
        assert_eq!(create(body), done);
        let expected = "FROM smol-Q4_0\nPARAMETER top_k 5\nSYSTEM You are Mario.\n";
        assert_eq!(read("luigi.modelfile"), expected);
        // The next one with a name takes the place of the one before.
        let body = r#"{"name": "mario:latest", "from": "other", "stream": false}"#;
        assert_eq!(create(body), done);
        assert_eq!(read("Mario.modelfile"), "FROM other\n");
        // Weights do not go for that, but they may get settings.
        let body = r#"{"model": "other", "from": "smol", "stream": false}"#;
        let (status, said) = create(body);
        assert!(
            status == 400 && said.contains("weights of its own"),
            "{said}"
        );
        let body = r#"{"model": "other", "from": "other", "system": "Hi", "stream": false}"#;
        assert_eq!(create(body), done);
        assert_eq!(read("other.modelfile"), "FROM other\nSYSTEM Hi\n");
        assert_eq!(read("other.gguf"), "other.gguf");

        for (body, expected) in [
            (r#"{"from": "smol"}"#, "has no model"),
            (r#"{"model": "x"}"#, "names no model"),
            (r#"{"model": "../x", "from": "smol"}"#, "letters"),
            (
                r#"{"model": "x", "from": "nothing-like-it", "stream": false}"#,
                "not found",
            ),
            (
                r#"{"model": "x", "from": "smol", "parameters": {"tempo": 1}}"#,
                "tempo",
            ),
            (
                r#"{"model": "x", "from": "smol", "quantize": "q9"}"#,
                "Q4_K_M",
            ),
            (
                r#"{"model": "x", "from": "smol", "adapters": ["/etc/passwd"]}"#,
                "SHA-256",
            ),
            (r#"{"model": "x", "files": {"a": "sha256:1"}}"#, "SHA-256"),
        ] {
            let (status, said) = create(body);
            assert!(status == 400 && said.contains(expected), "{body}: {said}");
        }
        // After the first line the status is out.
        let (status, said) = create(r#"{"model": "x", "from": "nothing-like-it"}"#);
        let expected = "\n{\"error\":\"model 'nothing-like-it' not found\"}\n";
        assert!(status == 200 && said.ends_with(expected), "{said}");
        assert!(files_in(&folder.join(UPLOADS)).is_empty());
        let models = [
            "Mario.modelfile",
            "luigi.modelfile",
            "other.gguf",
            "other.modelfile",
        ];
        let mut all = vec![UPLOADS];
        all.extend(models);
        all.push("smol-Q4_0.gguf");
        assert_eq!(files_in(&folder), all);
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_model_is_made_of_files() {
        let folder = folder("of-files", &[]);
        let hub = of(&folder);
        let create = |body: String| {
            let (status, said) = ask(
                &hub,
                "POST /api/create",
                &body.replace("}!", ", \"stream\": false}"),
            );
            assert!(status == 200 || said.starts_with("{\"error\""), "{said}");
            said
        };
        let success = r#"{"status":"success"}"#;
        let model = testing::small_model();
        let digest = send(&hub, &model);
        let clip = send(&hub, &saying(&[("general.architecture", "clip")], 1));
        let files = format!(r#"{{"model.gguf": "{digest}", "see.gguf": "{clip}"}}"#);
        assert_eq!(
            create(format!(r#"{{"model": "small", "files": {files}}}!"#)),
            success
        );
        assert_eq!(
            files_in(&folder),
            [UPLOADS, "small.gguf", "small.mmproj.gguf"]
        );
        assert_eq!(fs::read(folder.join("small.gguf")).unwrap(), model);
        // They are not there twice.
        assert!(files_in(&folder.join(UPLOADS)).is_empty());
        let said = create(format!(r#"{{"model": "small", "files": {files}}}!"#));
        assert!(said.contains("model.gguf is not here"), "{said}");

        // The same with fewer bits and more to say takes the place of that.
        send(&hub, &model);
        let files = format!(r#"{{"model.gguf": "{digest}"}}"#);
        let body = format!(
            r#"{{"model": "small", "files": {files}, "quantize": "q8_0", "system": "Hi",
                "messages": [{{"role": "user", "content": "Ho"}}]}}!"#
        );
        assert_eq!(create(body), success);
        assert_eq!(
            files_in(&folder),
            [UPLOADS, "small.gguf", "small.modelfile"]
        );
        let size = fs::metadata(folder.join("small.gguf")).unwrap().len();
        assert!(size < model.len() as u64 / 2);

        // An adapter gets a name of the model that it is for.
        let says = saying(&[("general.type", "adapter"), ("adapter.type", "lora")], 1);
        let digest = send(&hub, &says);
        let adapters =
            format!(r#"{{"model": "tuned", "from": "small", "adapters": {{"a": "{digest}"}}}}!"#);
        assert_eq!(create(adapters), success);
        let made = fs::read_to_string(folder.join("tuned.modelfile")).unwrap();
        let expected = "FROM small\nADAPTER tuned.1.adapter.gguf\nSYSTEM Hi\nMESSAGE user Ho\n";
        assert_eq!(made, expected);
        assert_eq!(fs::read(folder.join("tuned.1.adapter.gguf")).unwrap(), says);
        let (status, shown) = ask(&hub, "POST /api/show", r#"{"model": "tuned"}"#);
        let shown = Json::parse(&shown).unwrap();
        let text = |name: &str| shown.get(name).and_then(Json::as_str).unwrap_or_default();
        assert_eq!((status, text("system")), (200, "Hi"));
        assert!(
            text("modelfile").ends_with(expected),
            "{}",
            text("modelfile")
        );
        let parent = shown
            .get("details")
            .and_then(|details| details.get("parent_model"));
        assert_eq!(parent.and_then(Json::as_str), Some("small"));
        // What another one is made of stays as it is.
        send(&hub, &model);
        let said = create(format!(r#"{{"model": "small", "files": {files}}}!"#));
        assert!(said.contains("tuned is made of it"), "{said}");
        // A copy with fewer bits needs nothing of the old one.
        let body = r#"{"model": "smaller", "from": "tuned", "quantize": "int8"}!"#;
        assert_eq!(create(body.to_string()), success);
        let made = fs::read_to_string(folder.join("smaller.modelfile")).unwrap();
        assert_eq!(
            made,
            expected
                .replace("small\n", "smaller\n")
                .replace("tuned", "smaller")
        );
        assert!(folder.join("smaller.1.adapter.gguf").is_file());

        // An adapter may be among the files as well.
        let digest = send(&hub, &says);
        let body = format!(r#"{{"model": "t2", "from": "small", "files": {{"a": "{digest}"}}}}!"#);
        assert_eq!(create(body), success);
        assert!(folder.join("t2.1.adapter.gguf").is_file());
        // The name of a file is only believed when it is one of several.
        let digest = send(&hub, &model);
        let body = |file: &str, digest: &str| {
            create(format!(
                r#"{{"model": "x", "files": {{"{file}": "{digest}"}}}}!"#
            ))
        };
        assert_eq!(body("a-00001-of-00002.gguf", &digest), success);
        assert!(folder.join("x.gguf").is_file());
        fs::remove_file(folder.join("x.gguf")).unwrap();

        // What is no model leaves nothing.
        let before = files_in(&folder);
        let (json, one) = (send(&hub, SETTINGS.as_bytes()), send(&hub, &says));
        let part = send(&hub, &saying(&[("general.architecture", "llama")], 2));
        for (file, digest, expected) in [
            ("a.json", &json, "have a config.json"),
            ("config.json", &json, "\"x has no model.safetensors"),
            ("a.gguf", &one, "names no model"),
            ("adapter_config.json", &json, "names no model"),
            ("a.gguf", &part, "the files are not the parts"),
        ] {
            let said = body(file, digest);
            assert!(said.contains(expected), "{file}: {said}");
        }
        let digest = send(&hub, &model);
        let said = create(format!(
            r#"{{"model": "x", "from": "small", "adapters": {{"a.gguf": "{digest}"}}}}!"#
        ));
        assert!(said.contains("a.gguf is no adapter"), "{said}");
        assert_eq!(files_in(&folder), before);
        fs::remove_dir_all(&folder).unwrap();
    }

    /// The settings of a model that is to be converted.
    const SETTINGS: &str = r#"{"architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
        "num_hidden_layers": 1, "num_key_value_heads": 2, "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5, "vocab_size": 32}"#;

    /// A file of tensors of 32-bit floats, all of them 1.
    fn safetensors(tensors: &[(&str, [usize; 2])]) -> Vec<u8> {
        let (mut about, mut end) = (Vec::new(), 0);
        for (name, shape) in tensors {
            let start = end;
            end += 4 * shape[0] * shape[1];
            about.push(format!(
                r#""{name}": {{"dtype": "F32", "shape": {shape:?}, "data_offsets": [{start}, {end}]}}"#
            ));
        }
        let about = format!("{{{}}}", about.join(", "));
        let mut file = (about.len() as u64).to_le_bytes().to_vec();
        file.extend(about.as_bytes());
        file.extend(1f32.to_le_bytes().repeat(end / 4));
        file
    }

    #[test]
    fn an_adapter_is_converted() {
        let folder = folder("adapter", &["small.gguf"]);
        fs::write(folder.join("small.gguf"), testing::small_model()).unwrap();
        let hub = of(&folder);
        let about = r#"{"peft_type": "LORA", "r": 2, "lora_alpha": 4, "target_modules": ["v_proj"],
                        "base_model_name_or_path": "someone/small"}"#;
        let place = "base_model.model.model.layers.0.self_attn.v_proj";
        let weights = safetensors(&[
            (&format!("{place}.lora_A.weight"), [2, 32]),
            (&format!("{place}.lora_B.weight"), [32, 2]),
        ]);
        let create = |more: &str| {
            let (about, weights) = (send(&hub, about.as_bytes()), send(&hub, &weights));
            let body = format!(
                r#"{{"model": "tuned", "from": "small", "stream": false, "adapters":
                    {{"adapter_config.json": "{about}", "adapter_model.safetensors": "{weights}"}}
                    {more}}}"#
            );
            ask(&hub, "POST /api/create", &body)
        };
        // What it is for says the file of the model, or the settings that come with it.
        let success = (200, r#"{"status":"success"}"#.to_string());
        let path = folder.join("tuned.1.adapter.gguf");
        assert_eq!(create(""), success);
        let made = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        let settings = send(&hub, SETTINGS.as_bytes());
        let more = format!(r#", "files": {{"config.json": "{settings}"}}"#);
        assert_eq!(create(&more), success);
        assert!(fs::read(&path).unwrap() == made);
        let made = Gguf::from_bytes(made).unwrap();
        assert_eq!(made.get_str("general.type"), Some("adapter"));
        assert_eq!(made.tensors().len(), 2);
        let mut model = Model::from_bytes(testing::small_model()).unwrap();
        model.adapt_from(made, 1.0).unwrap();
        assert!(files_in(&folder.join(UPLOADS)).is_empty());
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn parts_keep_their_numbers() {
        let names = |files: &[&str]| {
            let files = files.iter().map(|file| (file.to_string(), PathBuf::new()));
            names_of_parts(&files.collect::<Vec<_>>(), "new")
        };
        assert_eq!(names(&["a.gguf"]).unwrap(), ["new.gguf"]);
        assert_eq!(
            names(&["a-00002-of-00002.gguf", "a-00001-of-00002.gguf"]).unwrap(),
            ["new-00002-of-00002.gguf", "new-00001-of-00002.gguf"]
        );
        for (files, expected) in [
            (&["a.gguf", "b.gguf"][..], "several models"),
            (
                &["a-00001-of-00002.gguf", "b-00002-of-00002.gguf"],
                "missing",
            ),
            (
                &["a-00001-of-00003.gguf", "a-00002-of-00003.gguf"],
                "missing",
            ),
        ] {
            assert!(names(files).unwrap_err().contains(expected), "{files:?}");
        }
    }
}
