//! `smallm pull`, `list` and `rm`: manage downloaded models.
//!
//! A model that sees images has its encoder in a file of its own, an mmproj
//! file. `pull` fetches it with the model when the repository has one, and
//! keeps it beside the model as `<model>.mmproj.gguf`, which `list` does not
//! show as a model and `rm` removes with it.
//!
//! Downloads go through `curl`, which every supported system ships. That
//! keeps a TLS stack and an HTTP client out of this program. curl hands the
//! bytes over through a pipe, and this program writes them to disk, hashes
//! them and draws the progress, so the screen shows one log and one bar
//! whatever curl would have printed.

use std::fs::OpenOptions;
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::args::{self, Args, Spec, switch};
use crate::models::{self, human_bytes};
use crate::screen::{Screen, clock};
use smallm::gguf::{Gguf, Part};
use smallm::json::Json;
use smallm::sha256::Sha256;

/// Quantizations to prefer when the user names none, best first. Q4_K_M is
/// the usual balance of size and quality.
const PREFERRED: [&str; 5] = ["q4_k_m", "q4_0", "q5_k_m", "q8_0", "q6_k"];

pub fn pull_help() -> String {
    "Usage: smallm pull <user/repo>[:quantization]\n       smallm pull <url>\n\n\
     Downloads a GGUF model from Hugging Face, or from any URL. A\n\
     repository's encoder of images, its mmproj file, comes with the model.\n\
     A token of yours in HF_TOKEN opens your private repositories, and models\n\
     whose terms you have accepted on Hugging Face.\n\n\
     Examples:\n\
     \x20 smallm pull bartowski/SmolLM2-135M-Instruct-GGUF\n\
     \x20 smallm pull Qwen/Qwen2.5-0.5B-Instruct-GGUF:q8_0\n"
        .to_string()
}

/// Where the repositories are. `HF_ENDPOINT` names a mirror or a hub of one's own to
/// Hugging Face's programs, and `MODEL_ENDPOINT` does to llama.cpp.
fn endpoint() -> String {
    // Tests have one on this machine.
    #[cfg(test)]
    let named = crate::server::testing::hub_address();
    #[cfg(not(test))]
    let named = ["MODEL_ENDPOINT", "HF_ENDPOINT"]
        .into_iter()
        .filter_map(|name| std::env::var(name).ok())
        .find(|address| !address.is_empty());
    let address = named.unwrap_or_else(|| "https://huggingface.co".to_string());
    address.trim_end_matches('/').to_string()
}

/// Whether `url` is an address there.
fn is_at_endpoint(url: &str) -> bool {
    let rest = url.strip_prefix(&endpoint());
    rest.is_some_and(|rest| rest.starts_with('/'))
}

/// What `smallm pull` was asked to fetch.
#[derive(Debug, PartialEq, Eq)]
enum Source {
    /// A direct link to a model file.
    Url(String),
    /// A Hugging Face repository and an optional quantization tag.
    Repo { repo: String, tag: Option<String> },
}

/// Whether a model is named by where it comes from, rather than by its file or its
/// name here: `hf.co/user/name:quantization`, as Ollama has it too, or a URL.
pub fn is_place(name: &str) -> bool {
    let places = ["hf.co/", "huggingface.co/", "https://", "http://"];
    places.iter().any(|place| name.starts_with(place))
}

/// The file of a model that is named by where it comes from, downloaded unless
/// it is here. Nothing is asked of the network when it is, so a server starts
/// without one too.
pub fn find_or_fetch(place: &str) -> Result<PathBuf, String> {
    // A command wants to know several times, for the encoders next to the model
    // and the like.
    static FOUND: Mutex<Vec<(String, PathBuf)>> = Mutex::new(Vec::new());
    let mut found = FOUND
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((_, path)) = found.iter().find(|(other, _)| other == place) {
        return Ok(path.clone());
    }
    let path = get(
        &models::models_dir(),
        place,
        &mut Screen::new(),
        &mut |_| true,
    )?;
    found.push((place.to_string(), path.clone()));
    Ok(path)
}

/// The same for `dir`. `tell` hears how far a download is, and ends it by returning
/// false. The next one goes on from there.
pub fn get(
    dir: &Path,
    place: &str,
    screen: &mut Screen,
    tell: &mut dyn FnMut(Step<'_>) -> bool,
) -> Result<PathBuf, String> {
    if let Some(path) = find(dir, place) {
        return Ok(path);
    }
    fetch(dir, place, screen, tell)
}

/// The file in `dir` of a model that is named by where it comes from, if it is there.
pub fn find(dir: &Path, place: &str) -> Option<PathBuf> {
    let source = parse_source(place).ok()?;
    let noted = noted(dir);
    let is_here = |path: &PathBuf| path.is_file() && !is_broken_off(&noted, path);
    match &source {
        Source::Url(url) => {
            let path = url.split(['?', '#']).next().unwrap_or(url);
            Some(dir.join(base_name(path))).filter(is_here)
        }
        Source::Repo { repo, tag } => {
            let is_it = |one: &&Noted| parse_source(&one.place).as_ref() == Ok(&source);
            let own = noted.iter().find(is_it).map(|one| one.path.clone());
            let tag = tag.as_ref().map(|tag| [tag.as_str()]);
            let tags = tag.as_ref().map_or(&PREFERRED[..], |tag| &tag[..]);
            let by_name = || models::of_repository(dir, repo, tags).filter(is_here);
            own.filter(is_here).or_else(by_name)
        }
    }
}

/// Whether there is a model at `place` that can be downloaded, or what is wrong with it.
pub fn check(place: &str) -> Result<(), String> {
    if let Source::Repo { repo, tag } = parse_source(place)? {
        let files = repo_files(&repo)?;
        let files: Vec<(String, u64)> = files
            .into_iter()
            .map(|file| (file.path, file.size))
            .collect();
        choose_file(&files, tag.as_deref())?;
    }
    Ok(())
}

/// How a repository is written as a place, whatever way `name` has it. A client may
/// not have a server fetch what it likes, so it is not for URLs.
pub fn repository(name: &str) -> Option<String> {
    match parse_source(name).ok()? {
        Source::Repo { repo, tag: None } => Some(format!("hf.co/{repo}")),
        Source::Repo {
            repo,
            tag: Some(tag),
        } => Some(format!("hf.co/{repo}:{tag}")),
        Source::Url(_) => None,
    }
}

/// The file in the folder of the models that says which of them came from where. It has
/// a line for each, the place and the file. The newest one on a place holds.
const PLACES: &str = "places.txt";

/// What a line has at its end until all that belongs to the model is here. A download may
/// break off between two files, and what there is then looks like a whole model.
const UNFINISHED: &str = "unfinished";

/// A model that was downloaded, or a part of it.
#[derive(Debug, PartialEq, Eq)]
pub struct Noted {
    /// Where it comes from.
    pub place: String,
    /// Its file, the first one if it is in several.
    pub path: PathBuf,
    is_whole: bool,
}

impl Noted {
    /// What is here of it, with the pieces of files that are not whole.
    pub fn files(&self) -> Vec<PathBuf> {
        let mut files = models::files(&self.path);
        files.push(models::encoders_beside(&self.path));
        let pieces: Vec<PathBuf> = files.iter().map(|file| piece_of(file)).collect();
        files.extend(pieces);
        files.retain(|file| file.is_file());
        files
    }

    /// Deletes that.
    pub fn delete(&self) -> Result<(), String> {
        for file in self.files() {
            std::fs::remove_file(&file)
                .map_err(|error| format!("could not remove {}: {error}", file.display()))?;
        }
        Ok(())
    }
}

/// What is noted in `dir` on its models, the newest first and once for each place.
fn noted(dir: &Path) -> Vec<Noted> {
    let text = std::fs::read_to_string(dir.join(PLACES)).unwrap_or_default();
    let mut all: Vec<Noted> = Vec::new();
    for line in text.lines().rev() {
        let mut members = line.split('\t');
        let (Some(place), Some(file)) = (members.next(), members.next()) else {
            continue;
        };
        if all.iter().all(|other| other.place != place) {
            all.push(Noted {
                place: place.to_string(),
                path: dir.join(base_name(file)),
                is_whole: members.next() != Some(UNFINISHED),
            });
        }
    }
    all
}

/// Whether the download of the model at `path` broke off, by what is noted.
fn is_broken_off(noted: &[Noted], path: &Path) -> bool {
    let own = noted.iter().find(|one| one.path == path);
    own.is_some_and(|one| !one.is_whole)
}

/// The models in `dir` of which only a part was downloaded.
pub fn unfinished(dir: &Path) -> Vec<Noted> {
    let mut all = noted(dir);
    let is_one: Vec<bool> = all
        .iter()
        .map(|one| !one.is_whole && is_broken_off(&all, &one.path) && !one.files().is_empty())
        .collect();
    let mut is_one = is_one.into_iter();
    all.retain(|_| is_one.next() == Some(true));
    all
}

/// The one of them that comes from `place`.
pub fn broken_off(dir: &Path, place: &str) -> Option<Noted> {
    let source = parse_source(place).ok()?;
    let is_it = |one: &Noted| parse_source(&one.place).as_ref() == Ok(&source);
    unfinished(dir).into_iter().find(is_it)
}

/// Whether not all is here of the model at `path`.
pub fn is_unfinished(dir: &Path, path: &Path) -> bool {
    is_broken_off(&noted(dir), path)
}

/// Where the models in `dir` come from that were downloaded, each with its file.
pub fn places(dir: &Path) -> Vec<(String, PathBuf)> {
    let all = noted(dir).into_iter().filter(|one| one.is_whole);
    all.map(|one| (one.place, one.path)).collect()
}

/// Writes down that the model at `path` was downloaded from `place`, or that this begins.
/// Where that fails, the network is asked again the next time.
fn note(dir: &Path, place: &str, path: &Path, is_whole: bool) {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return;
    };
    let line = Noted {
        place: place.to_string(),
        path: dir.join(name),
        is_whole,
    };
    if noted(dir).contains(&line) {
        return;
    }
    let state = if is_whole { "" } else { "\tunfinished" };
    let mut open = OpenOptions::new();
    if let Ok(mut file) = open.create(true).append(true).open(dir.join(PLACES)) {
        let _ = file.write_all(format!("{place}\t{name}{state}\n").as_bytes());
    }
}

/// Where a file is until all of it has come.
pub fn piece_of(file: &Path) -> PathBuf {
    file.with_extension("gguf.part")
}

/// The last part of a path, which is all that is taken from the names in a repository.
/// A file has to end up in the folder of the models.
fn base_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or_default()
}

/// Parses the argument of `smallm pull`.
fn parse_source(arg: &str) -> Result<Source, String> {
    if arg.starts_with("https://") || arg.starts_with("http://") {
        return Ok(Source::Url(arg.to_string()));
    }
    let arg = arg
        .strip_prefix("hf.co/")
        .or_else(|| arg.strip_prefix("huggingface.co/"))
        .unwrap_or(arg);
    // Ollama's clients say `latest` where they mean the usual one.
    let (repo, tag) = match arg.split_once(':') {
        Some((repo, "" | "latest")) => (repo, None),
        Some((repo, tag)) => (repo, Some(tag.to_string())),
        None => (arg, None),
    };
    // Repository names are a user and a name, in a small alphabet.
    let is_name = |part: &str| {
        !part.is_empty()
            && !part.starts_with('.')
            && part
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    };
    // What is downloaded is noted in a file of lines.
    let is_tag = |tag: &String| !tag.contains(char::is_control);
    match repo.split_once('/') {
        Some((user, name)) if is_name(user) && is_name(name) && tag.iter().all(is_tag) => {
            Ok(Source::Repo {
                repo: repo.to_string(),
                tag,
            })
        }
        _ => Err(format!(
            "'{arg}' is not a repository like user/name, nor a URL"
        )),
    }
}

/// The files of the model that `path` in a repository names: itself, or all
/// the parts of one in several files.
fn model_files(path: &str) -> Vec<String> {
    let (folder, name) = match path.rfind('/') {
        Some(slash) => path.split_at(slash + 1),
        None => ("", path),
    };
    match Part::parse(name) {
        Some(part) => part.names().map(|name| format!("{folder}{name}")).collect(),
        None => vec![path.to_string()],
    }
}

/// Picks the model to download from a repository listing.
///
/// `files` are `(path, size)` pairs. Returns the path, the first one's when
/// the model is in several files, or an error that lists what the repository
/// holds.
fn choose_file(files: &[(String, u64)], tag: Option<&str>) -> Result<String, String> {
    // Vision projectors are not models. The first part of one in several
    // files stands for all of them.
    let size = |wanted: &String| files.iter().find(|(path, _)| path == wanted);
    let models: Vec<(String, u64)> = files
        .iter()
        .filter(|(path, _)| {
            let lower = path.to_lowercase();
            lower.ends_with(".gguf") && !lower.contains("mmproj")
        })
        .filter_map(|(path, _)| {
            let parts = model_files(path);
            let sizes = parts.iter().map(|part| size(part).map(|(_, size)| size));
            // A part alone, without the others, is no model either.
            let total = sizes.sum::<Option<u64>>()?;
            (parts[0] == *path).then(|| (path.clone(), total))
        })
        .collect();
    if models.is_empty() {
        return Err("the repository has no GGUF model files".to_string());
    }
    let matching = |tag: &str| -> Vec<&String> {
        let tag = tag.to_lowercase();
        models
            .iter()
            .map(|(path, _)| path)
            .filter(|path| path.to_lowercase().contains(&tag))
            .collect()
    };
    let available = || {
        let names: Vec<String> = models
            .iter()
            .map(|(path, size)| format!("  {path} ({})", human_bytes(*size)))
            .collect();
        names.join("\n")
    };
    match tag {
        Some(tag) => match matching(tag).as_slice() {
            [] => Err(format!(
                "no file matches '{tag}'. The repository has:\n{}",
                available()
            )),
            // Several matches: the shortest name is the plain variant.
            found => Ok(found
                .iter()
                .min_by_key(|path| path.len())
                .map(|path| path.to_string())
                .unwrap_or_default()),
        },
        None => {
            for preferred in PREFERRED {
                if let Some(path) = matching(preferred)
                    .into_iter()
                    .min_by_key(|path| path.len())
                {
                    return Ok(path.clone());
                }
            }
            match models.as_slice() {
                [(only, _)] => Ok(only.clone()),
                _ => Err(format!(
                    "add a quantization, like ':q8_0'. The repository has:\n{}",
                    available()
                )),
            }
        }
    }
}

/// The encoder of images in a repository's listing, if it has one: its
/// 8-bit file, which is half the size of 16-bit floats and sees as well,
/// else 16-bit floats, else the file with the shortest name.
fn choose_encoder(files: &[(String, u64)]) -> Option<String> {
    let encoders: Vec<&String> = files
        .iter()
        .map(|(path, _)| path)
        .filter(|path| models::is_encoder_file(base_name(path)))
        .collect();
    let with = |tag: &str| {
        let found = encoders
            .iter()
            .filter(|path| path.to_lowercase().contains(tag));
        found
            .min_by_key(|path| path.len())
            .map(|path| path.to_string())
    };
    ["q8_0", "f16", "bf16", "f32"]
        .into_iter()
        .find_map(with)
        .or_else(|| {
            encoders
                .iter()
                .min_by_key(|path| path.len())
                .map(|path| path.to_string())
        })
}

/// The line of curl's settings that shows Hugging Face `token`. It opens the models of
/// its owner, and those whose terms the owner has accepted.
fn credentials(url: &str, token: Option<&str>) -> Option<String> {
    let token = token?.trim();
    let is_token = !token.is_empty()
        && token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'));
    (is_token && is_at_endpoint(url))
        .then(|| format!("header = \"Authorization: Bearer {token}\"\n"))
}

/// Starts curl for `url`. The token in `HF_TOKEN` goes through its input, as everyone on
/// a machine can read the arguments of a program. curl keeps it from other hosts.
fn curl(arguments: &[&str], url: &str) -> Result<Child, String> {
    let token = std::env::var("HF_TOKEN").ok();
    let settings = credentials(url, token.as_deref());
    let mut command = Command::new("curl");
    command.args(arguments);
    match settings {
        Some(_) => command.args(["--config", "-"]).stdin(Stdio::piped()),
        None => command.stdin(Stdio::null()),
    };
    command
        .arg(url)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().map_err(curl_missing)?;
    if let (Some(mut input), Some(settings)) = (child.stdin.take(), settings) {
        // If it has ended already, its own message says why.
        let _ = input.write_all(settings.as_bytes());
    }
    Ok(child)
}

/// Whether curl was told that something is not there, or not for everyone. Hugging Face
/// says the same of a repository that is private and of one that does not exist.
fn is_refused(complaint: &str) -> bool {
    let codes = ["error: 401", "error: 403", "error: 404"];
    codes.iter().any(|code| complaint.contains(code))
}

/// How curl ends where the network failed it, so that it may go better a moment later: no
/// connection, none that is encrypted, no answer, or one that broke off.
const NETWORK_FAILED: [i32; 4] = [7, 35, 52, 56];

/// Runs curl and returns what it printed.
fn curl_text(url: &str) -> Result<String, String> {
    let arguments = [
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--max-time",
        "60",
    ];
    let mut tries = 1;
    let output = loop {
        let output = curl(&arguments, url)?
            .wait_with_output()
            .map_err(|error| format!("could not run curl: {error}"))?;
        let code = output.status.code();
        let may_go = code.is_some_and(|code| NETWORK_FAILED.contains(&code));
        if !may_go || tries == FIRST_TRIES {
            break output;
        }
        std::thread::sleep(FIRST_WAIT * tries);
        tries += 1;
    };
    if !output.status.success() {
        return Err(format!(
            "could not fetch {url}: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8(output.stdout).map_err(|_| format!("{url} did not return text"))
}

fn curl_missing(error: std::io::Error) -> String {
    if error.kind() == std::io::ErrorKind::NotFound {
        "curl is needed to download models, and it was not found".to_string()
    } else {
        format!("could not run curl: {error}")
    }
}

/// One file of a Hugging Face repository.
struct RepoFile {
    path: String,
    size: u64,
    /// The SHA-256 Hugging Face publishes for large files.
    sha256: Option<String>,
}

/// Lists the files of a Hugging Face repository.
fn repo_files(repo: &str) -> Result<Vec<RepoFile>, String> {
    let endpoint = endpoint();
    let url = format!("{endpoint}/api/models/{repo}/tree/main?recursive=true");
    let listing = curl_text(&url).map_err(|complaint| {
        let has_token = std::env::var_os("HF_TOKEN").is_some();
        match (is_refused(&complaint), has_token) {
            (false, _) => complaint,
            (true, false) => format!("Hugging Face has no repository {repo}, or it is private"),
            (true, true) => format!(
                "Hugging Face has no repository {repo}, or does not show it for the token in HF_TOKEN"
            ),
        }
    })?;
    let json = Json::parse(&listing)
        .map_err(|error| format!("unexpected answer from Hugging Face: {error}"))?;
    let entries = json
        .as_array()
        .ok_or("unexpected answer from Hugging Face")?;
    Ok(entries
        .iter()
        .filter(|entry| entry.get("type").and_then(Json::as_str) == Some("file"))
        .filter_map(|entry| {
            let lfs = entry.get("lfs");
            Some(RepoFile {
                path: entry.get("path")?.as_str()?.to_string(),
                size: entry.get("size").and_then(Json::as_f64).unwrap_or(0.0) as u64,
                sha256: lfs
                    .and_then(|lfs| lfs.get("oid"))
                    .and_then(Json::as_str)
                    .filter(|oid| oid.len() == 64)
                    .map(str::to_lowercase),
            })
        })
        .collect())
}

/// The size of the file at `url`, from the headers of a request that reads
/// none of it. `None` when the server does not say.
fn remote_size(url: &str) -> Option<u64> {
    let arguments = [
        "--fail",
        "--silent",
        "--location",
        "--head",
        "--max-time",
        "60",
    ];
    let output = curl(&arguments, url).ok()?.wait_with_output().ok()?;
    // After redirects, the last length is the file's own.
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .rev()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse().ok())?
        })
}

/// What to fetch, and what is known about it in advance.
struct Download<'a> {
    url: &'a str,
    /// Bytes in all, or zero when unknown.
    size: u64,
    sha256: Option<&'a str>,
}

/// How far a download is, for a program that waits for it.
pub enum Step<'a> {
    /// This many bytes of a file are here, of `size` or of a number that nobody knows,
    /// which is zero. Its SHA-256 is known if it has one.
    Received {
        url: &'a str,
        sha256: Option<&'a str>,
        size: u64,
        here: u64,
    },
    /// All of the files are here.
    Checking,
}

/// Why a connection did not bring a file to its end.
enum Broken {
    /// It broke off. Another one may go on from there.
    Off(String),
    /// The server cannot begin in the middle of a file.
    Whole,
    /// Another one would not help.
    Down(String),
}

/// How often a new connection is made in a row that brings nothing, and how long the first
/// wait for one is. Each is twice as long as the one before, up to a minute. A network that
/// is gone for two minutes breaks no download off, unless it was not there to begin with.
const TRIES: u32 = 8;
const FIRST_TRIES: u32 = 3;
const FIRST_WAIT: Duration = Duration::from_millis(if cfg!(test) { 1 } else { 1000 });
const LONGEST_WAIT: Duration = Duration::from_secs(60);

/// How long curl waits for the next byte, in seconds.
const STALLS_AFTER: &str = "20";

/// Reads what is at `url` from the byte `start` on, and gives it to `take` in pieces.
fn receive(
    url: &str,
    start: u64,
    take: &mut dyn FnMut(&[u8]) -> Result<(), String>,
) -> Result<(), Broken> {
    let mut arguments = vec!["--fail", "--location", "--silent", "--show-error"];
    arguments.extend(["--connect-timeout", STALLS_AFTER]);
    arguments.extend(["--speed-limit", "1", "--speed-time", STALLS_AFTER]);
    let start = start.to_string();
    if start != "0" {
        arguments.extend(["--continue-at", &start]);
    }
    let mut child = curl(&arguments, url).map_err(Broken::Down)?;
    let output = child.stdout.take();
    let mut output = output.ok_or_else(|| Broken::Down("curl gave no output".to_string()))?;
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = match output.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => read,
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Broken::Off(error.to_string()));
            }
        };
        if let Err(error) = take(&buffer[..read]) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(Broken::Down(error));
        }
    }
    let mut complaint = String::new();
    if let Some(mut errors) = child.stderr.take() {
        let _ = errors.read_to_string(&mut complaint);
    }
    let status = child
        .wait()
        .map_err(|error| Broken::Down(format!("could not run curl: {error}")))?;
    if status.success() {
        return Ok(());
    }
    let complaint = complaint.trim().trim_start_matches("curl: ").to_string();
    match status.code() {
        // The server says that it is too busy, or that it is not well.
        Some(22)
            if ["error: 408", "error: 429", "error: 5"]
                .iter()
                .any(|error| complaint.contains(error)) =>
        {
            Err(Broken::Off(complaint))
        }
        // There is no such server, no connection or an end too soon, for each kind of them.
        Some(5 | 6 | 7 | 16 | 18 | 28 | 35 | 52 | 55 | 56 | 92 | 95 | 96) => {
            Err(Broken::Off(complaint))
        }
        Some(33) => Err(Broken::Whole),
        _ => Err(Broken::Down(complaint)),
    }
}

/// Downloads to `dest`, resuming a partial download when there is one.
///
/// The bytes come through curl's output, so this function writes them,
/// hashes them and reports progress itself. A connection that breaks off is
/// followed by another one, which goes on from there. When that does not help
/// either, the file stays as `<name>.gguf.part`, and running the command again
/// resumes it.
fn download(
    screen: &mut Screen,
    item: &Download<'_>,
    dest: &Path,
    tell: &mut dyn FnMut(Step<'_>) -> bool,
) -> Result<(), String> {
    let partial = piece_of(dest);
    let unread = |error: std::io::Error| format!("could not read {}: {error}", partial.display());
    let unsaved = |error: std::io::Error| format!("could not write {}: {error}", partial.display());
    let mut received = std::fs::metadata(&partial).map_or(0, |meta| meta.len());
    if item.size > 0 && received > item.size {
        // Longer than the file can be: not a piece of it.
        let _ = std::fs::remove_file(&partial);
        received = 0;
    }

    // A resumed download hashes the part it already has.
    let mut hasher = Sha256::new();
    if received > 0 && item.sha256.is_some() {
        screen.log(
            "Rereading",
            &format!("{} already downloaded", human_bytes(received)),
        );
        let mut file = std::fs::File::open(&partial).map_err(unread)?;
        let mut buffer = vec![0u8; 1 << 20];
        loop {
            let read = file.read(&mut buffer).map_err(unread)?;
            if read == 0 {
                break;
            }
            hasher.update(&buffer[..read]);
        }
    }
    if received > 0 {
        let (here, size) = (human_bytes(received), human_bytes(item.size));
        screen.log("Resuming", &format!("at {here} of {size}"));
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&partial)
        .map_err(unsaved)?;
    let mut is_wanted = |here: u64| {
        let step = Step::Received {
            url: item.url,
            sha256: item.sha256,
            size: item.size,
            here,
        };
        let here = human_bytes(here);
        let gone = format!("nobody waits for the download any more. {here} of it are here");
        tell(step).then_some(()).ok_or(gone)
    };

    screen.begin(item.size, received);
    // A log line every tenth of the way, so the progress also reads as text.
    let step = (item.size / 10).max(1);
    let mut next_mark = (received / step + 1) * step;
    let (mut has_come, mut tries) = (false, 0);
    while item.size == 0 || received < item.size {
        let start = received;
        let connection = receive(item.url, start, &mut |bytes| {
            file.write_all(bytes).map_err(unsaved)?;
            hasher.update(bytes);
            received += bytes.len() as u64;
            screen.advance(bytes.len() as u64);
            is_wanted(received)?;
            if item.size > 0 && received >= next_mark && received < item.size {
                screen.log(
                    "Received",
                    &format!(
                        "{} of {} ({}%), {}/s",
                        human_bytes(received),
                        human_bytes(item.size),
                        received * 100 / item.size,
                        human_bytes(screen.speed() as u64)
                    ),
                );
                next_mark = (received / step + 1) * step;
            }
            Ok(())
        });
        let complaint = match connection {
            Ok(()) => break,
            Err(Broken::Whole) => {
                screen.warn("Restarting", "the server only sends whole files");
                file.set_len(0).map_err(unsaved)?;
                (hasher, received) = (Sha256::new(), 0);
                screen.begin(item.size, 0);
                next_mark = step;
                continue;
            }
            Err(Broken::Down(complaint)) => {
                if received == 0 {
                    let _ = std::fs::remove_file(&partial);
                }
                let is_refused = is_refused(&complaint) && is_at_endpoint(item.url);
                let next = match is_refused {
                    true => {
                        ". Some models are only for people who have accepted their terms on \
                         Hugging Face. A token in HF_TOKEN shows that you have"
                    }
                    false => "",
                };
                return Err(format!("the download failed: {complaint}{next}."));
            }
            Err(Broken::Off(complaint)) => complaint,
        };
        if received > start {
            (has_come, tries) = (true, 0);
        }
        tries += 1;
        if tries > if has_come { TRIES } else { FIRST_TRIES } {
            if received == 0 {
                let _ = std::fs::remove_file(&partial);
            }
            return Err(format!(
                "the download broke off: {complaint}. Run the command again to resume it."
            ));
        }
        screen.warn("Interrupted", &format!("{complaint}. Trying again"));
        let wait = LONGEST_WAIT.min(FIRST_WAIT * (1 << (tries - 1)));
        let until = Instant::now() + wait;
        while Instant::now() < until {
            is_wanted(received)?;
            std::thread::sleep(Duration::from_millis(500).min(wait));
        }
    }
    // What has its name is to be whole after a power cut, too.
    file.sync_all().map_err(unsaved)?;
    screen.log(
        "Received",
        &format!(
            "{} in {} ({}/s)",
            human_bytes(received),
            clock(screen.elapsed()),
            human_bytes(screen.speed() as u64)
        ),
    );
    if item.size > 0 && received != item.size {
        return Err(format!(
            "the download stopped at {} of {}. Run the command again to resume it.",
            human_bytes(received),
            human_bytes(item.size)
        ));
    }

    if let Some(expected) = item.sha256 {
        let actual = hasher.finish();
        if actual != expected {
            let _ = std::fs::remove_file(&partial);
            return Err(format!(
                "the download is damaged: its SHA-256 is {actual}, not {expected}. \
                 It was deleted. Run the command again to download it anew."
            ));
        }
        screen.log(
            "Verified",
            &format!("SHA-256 {} matches Hugging Face", short_hash(&actual)),
        );
    }

    // A model file starts with the letters GGUF. Anything else is an error
    // page or a wrong link.
    let mut magic = [0u8; 4];
    let is_model = std::fs::File::open(&partial)
        .and_then(|mut file| file.read_exact(&mut magic))
        .is_ok_and(|()| &magic == b"GGUF");
    if !is_model {
        let _ = std::fs::remove_file(&partial);
        return Err("the downloaded file is not a GGUF model".to_string());
    }
    std::fs::rename(&partial, dest)
        .and_then(|()| smallm::files::sync_folder_of(dest))
        .map_err(|error| format!("could not save {}: {error}", dest.display()))
}

/// The start and the end of a hash, which is enough to compare by eye.
fn short_hash(hash: &str) -> String {
    if hash.len() > 16 {
        format!("{}...{}", &hash[..8], &hash[hash.len() - 8..])
    } else {
        hash.to_string()
    }
}

/// A file to download.
struct Fetch {
    url: String,
    name: String,
    /// Bytes, or zero when not known.
    size: u64,
    sha256: Option<String>,
}

pub fn pull(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &[])?;
    let name = args.positional(0).ok_or_else(pull_help)?;
    // Others look for it by this form of its name.
    let place = repository(name).unwrap_or(name.to_string());
    let dir = models::models_dir();
    let first = fetch(&dir, &place, &mut Screen::new(), &mut |_| true)?;
    let file = first.file_name().unwrap_or_default().to_string_lossy();
    let name = match Part::parse(&file) {
        Some(part) => part.name.to_string(),
        None => file.trim_end_matches(".gguf").to_string(),
    };
    // A speech model speaks and does not chat, unless it sees as well, as
    // LFM3-Omni does.
    let file = Gguf::open(models::encoders_beside(&first)).ok();
    let has = |key: &str| file.as_ref().and_then(|file| file.get_bool(key)) == Some(true);
    let speaks = has("clip.has_gen_audio_encoder");
    if !speaks || has("clip.has_vision_encoder") {
        println!("Run it with: smallm run {name}");
    }
    if speaks {
        println!("Have it speak with: smallm speak {name} \"Hello there.\"");
    }
    Ok(())
}

/// Downloads a model and what goes with it to `dir`, as far as it is not here, and notes
/// where it comes from. Returns its file, the first one when it is in several.
fn fetch(
    dir: &Path,
    place: &str,
    screen: &mut Screen,
    tell: &mut dyn FnMut(Step<'_>) -> bool,
) -> Result<PathBuf, String> {
    // The encoder of images, fetched after the model and named for it.
    let mut encoder: Option<Fetch> = None;
    let mut fetches: Vec<Fetch> = match parse_source(place)? {
        Source::Url(url) => {
            let end = url.find(['?', '#']).unwrap_or(url.len());
            let (path, rest) = url.split_at(end);
            if !path.to_lowercase().ends_with(".gguf") {
                return Err("the URL must point at a .gguf file".to_string());
            }
            let fetch = |path: String| Fetch {
                name: base_name(&path).to_string(),
                url: path + rest,
                size: 0,
                sha256: None,
            };
            model_files(path).into_iter().map(fetch).collect()
        }
        Source::Repo { repo, tag } => {
            screen.log("Resolving", &format!("{repo} on Hugging Face"));
            let files = repo_files(&repo)?;
            let models = files
                .iter()
                .filter(|file| file.path.to_lowercase().ends_with(".gguf"))
                .count();
            screen.log(
                "Found",
                &format!("{} files, {models} of them GGUF", files.len()),
            );
            let listing: Vec<(String, u64)> = files
                .iter()
                .map(|file| (file.path.clone(), file.size))
                .collect();
            let folder = format!("{}/{repo}/resolve/main", endpoint());
            let path = choose_file(&listing, tag.as_deref())?;
            if let Some(path) = choose_encoder(&listing) {
                let file = files.iter().find(|file| file.path == path);
                encoder = Some(Fetch {
                    url: format!("{folder}/{path}"),
                    name: path.clone(),
                    size: file.map_or(0, |file| file.size),
                    sha256: file.and_then(|file| file.sha256.clone()),
                });
            }
            let mut fetches = Vec::new();
            for path in model_files(&path) {
                let file = files
                    .iter()
                    .find(|file| file.path == path)
                    .ok_or("the chosen file is not in the listing")?;
                fetches.push(Fetch {
                    url: format!("{folder}/{path}"),
                    name: base_name(&path).to_string(),
                    size: file.size,
                    sha256: file.sha256.clone(),
                });
            }
            let parts = match fetches.len() {
                1 => String::new(),
                count => format!(" in {count} files"),
            };
            let total: u64 = fetches.iter().map(|fetch| fetch.size).sum();
            screen.log(
                "Choosing",
                &format!(
                    "{path} ({}{parts}){}",
                    human_bytes(total),
                    if tag.is_none() {
                        ", the default size and quality"
                    } else {
                        ""
                    }
                ),
            );
            fetches
        }
    };

    std::fs::create_dir_all(dir)
        .map_err(|error| format!("could not create {}: {error}", dir.display()))?;
    let first = dir.join(&fetches[0].name);
    let encoder_file = models::encoders_beside(&first);
    if let Some(mut fetch) = encoder.take() {
        screen.log(
            "Choosing",
            &format!("{} as the encoder of images", fetch.name),
        );
        fetch.name = encoder_file
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into();
        fetches.push(fetch);
    }
    let _turn = Turn::wait_for(&first);
    if fetches.iter().any(|fetch| !dir.join(&fetch.name).is_file()) {
        note(dir, place, &first, false);
    }
    let mut fetched = false;
    for fetch in &fetches {
        let dest = dir.join(&fetch.name);
        if dest.is_file() {
            screen.log(
                "Present",
                &format!("{} is already downloaded", dest.display()),
            );
            continue;
        }
        let mut size = fetch.size;
        if size == 0 {
            screen.log("Asking", &format!("{} for its size", fetch.url));
            size = remote_size(&fetch.url).unwrap_or(0);
        }
        screen.log("Downloading", &fetch.url);
        screen.log(
            "Into",
            &format!(
                "{}{}",
                dest.display(),
                if size > 0 {
                    format!(", {}", human_bytes(size))
                } else {
                    String::new()
                }
            ),
        );
        let item = Download {
            url: &fetch.url,
            size,
            sha256: fetch.sha256.as_deref(),
        };
        download(screen, &item, &dest, tell)?;
        fetched = true;
    }
    note(dir, place, &first, true);

    tell(Step::Checking);
    if fetched {
        // Say whether this version of the engine can run what arrived.
        match smallm::Model::load(&first) {
            Ok(model) => screen.log("Checked", &super::describe(&model)),
            Err(error) => screen.warn(
                "Warning",
                &format!("this version of smallm cannot run it yet: {error}"),
            ),
        }
        if encoder_file.is_file() {
            match smallm::media::Projector::open(&encoder_file) {
                Ok(file) if file.synth().is_some() => {
                    screen.log("Checked", "the synthesizer it speaks through")
                }
                Ok(_) => screen.log("Checked", "its encoder of images or sounds"),
                Err(error) => screen.warn(
                    "Warning",
                    &format!("this version of smallm cannot use its mmproj file yet: {error}"),
                ),
            }
        }
        screen.log("Saved", &first.display().to_string());
    }
    screen.finish();
    Ok(first)
}

/// The turn to download a model, named by its first file. Two that write to the same file
/// would spoil it. The second one waits, and finds it here.
struct Turn(PathBuf);

static BUSY: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
static HAS_ENDED: Condvar = Condvar::new();

impl Turn {
    fn wait_for(file: &Path) -> Turn {
        let mut busy = BUSY.lock().unwrap_or_else(PoisonError::into_inner);
        while busy.iter().any(|other| other == file) {
            let woken = HAS_ENDED.wait(busy);
            busy = woken.unwrap_or_else(PoisonError::into_inner);
        }
        busy.push(file.to_path_buf());
        Turn(file.to_path_buf())
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        let mut busy = BUSY.lock().unwrap_or_else(PoisonError::into_inner);
        busy.retain(|other| *other != self.0);
        HAS_ENDED.notify_all();
    }
}

/// The options of `smallm rm`.
const RM_SPECS: [Spec; 1] = [switch("yes", Some('y'), "Delete without asking first")];

pub fn list_help() -> String {
    "Usage: smallm list\n\n\
     Lists the downloaded models, with their sizes, and the folder they are\n\
     kept in. The models setting, or SMALLM_MODELS, chooses the folder.\n\n\
     A file NAME.modelfile in it, a Modelfile as Ollama has them, makes a model\n\
     NAME of another one, with a system message, settings or adapters of its own.\n"
        .to_string()
}

pub fn rm_help() -> String {
    format!(
        "Usage: smallm rm <model> [options]\n\n\
         Deletes a downloaded model. Part of its name is enough when it\n\
         singles one out. Asks first.\n\n\
         Options:\n{}",
        args::describe(&RM_SPECS)
    )
}

pub fn list(raw: impl Iterator<Item = String>) -> Result<(), String> {
    Args::parse(raw, &[])?;
    let dir = models::models_dir();
    let unfinished = unfinished(&dir);
    let mut models = models::list(&dir);
    models.retain(|model| unfinished.iter().all(|one| one.path != model.path));
    if models.is_empty() && unfinished.is_empty() {
        println!(
            "No models in {}. Download one with: smallm pull <user/repo>",
            dir.display()
        );
        return Ok(());
    }
    let width = models
        .iter()
        .map(|model| model.name.len())
        .max()
        .unwrap_or(0);
    for model in &models {
        let of = models::parent(&dir, &model.path);
        let of = of.map_or(String::new(), |of| format!("  made of {of}"));
        println!(
            "{:<width$}  {:>9}{of}",
            model.name,
            human_bytes(model.bytes)
        );
    }
    let size = |file: &PathBuf| std::fs::metadata(file).map_or(0, |meta| meta.len());
    for one in &unfinished {
        let here = human_bytes(one.files().iter().map(size).sum());
        println!("{}  {here} of it, smallm pull goes on with it", one.place);
    }
    eprintln!("in {}", dir.display());
    Ok(())
}

pub fn remove(raw: impl Iterator<Item = String>) -> Result<(), String> {
    use std::io::{BufRead, IsTerminal};

    let args = Args::parse(raw, &RM_SPECS)?;
    let name = args
        .positional(0)
        .ok_or("which model? Usage: smallm rm <model>")?;
    // Only downloaded models are removed, never an arbitrary path.
    let dir = models::models_dir();
    let piece = broken_off(&dir, name);
    let path = match &piece {
        Some(piece) => piece.path.clone(),
        None => models::resolve_in(&dir, name)?,
    };
    // Its encoder of images goes with it.
    let files = match &piece {
        Some(piece) => piece.files(),
        None => models::all_files(&dir, &path),
    };
    // Ask first, as uninstall does. Without a terminal to ask on, only
    // --yes deletes.
    if !args.has("yes") {
        if !std::io::stdin().is_terminal() {
            return Err("nothing was deleted. Pass --yes to delete without being asked.".into());
        }
        let size = |file| std::fs::metadata(file).map_or(0, |meta| meta.len());
        let total: u64 = files.iter().map(size).sum();
        let more = match files.len() {
            1 => String::new(),
            count => format!(" and its {} other files", count - 1),
        };
        print!(
            "Delete {}{more} ({})? [y/N] ",
            path.display(),
            human_bytes(total)
        );
        std::io::stdout().flush().ok();
        let mut answer = String::new();
        std::io::stdin().lock().read_line(&mut answer).ok();
        if !matches!(answer.trim(), "y" | "Y" | "yes" | "Yes" | "YES") {
            println!("Nothing was deleted.");
            return Ok(());
        }
    }
    match &piece {
        Some(piece) => piece.delete()?,
        None => models::delete(&dir, &path)?,
    }
    println!(
        "removed {}",
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(name)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::testing::{self, Repo};

    fn repo(repo: &str, tag: Option<&str>) -> Source {
        Source::Repo {
            repo: repo.to_string(),
            tag: tag.map(str::to_string),
        }
    }

    #[test]
    fn a_place_is_not_taken_for_a_file() {
        for place in ["hf.co/a/b", "huggingface.co/a/b:q8_0", "https://a.b/c.gguf"] {
            assert!(is_place(place) && parse_source(place).is_ok(), "{place}");
        }
        for name in ["models/a.gguf", "a/b", "qwen", "hf.co"] {
            assert!(!is_place(name), "{name}");
        }
    }

    #[test]
    fn a_file_is_found_by_the_place_it_came_from() {
        let place = "hf.co/ggml-org/test-model-stories260K";
        let dir = testing::folder("places", &["old.gguf", "b.gguf", "stories260K-f32.gguf"]);
        assert_eq!(find(&dir, place), None);
        for (place, name) in [
            (place, "old.gguf"),
            ("hf.co/a/b:q8_0", "b.gguf"),
            (place, "stories260K-f32.gguf"),
        ] {
            note(&dir, place, &dir.join(name), true);
        }
        let newest = dir.join("stories260K-f32.gguf");
        for name in [place, "ggml-org/test-model-stories260K:latest"] {
            assert_eq!(find(&dir, name), Some(newest.clone()), "{name}");
        }
        assert_eq!(find(&dir, "hf.co/a/b"), None);
        assert_eq!(places(&dir).len(), 2);
        // What is noted already is not noted again.
        let length = || std::fs::metadata(dir.join(PLACES)).unwrap().len();
        let before = length();
        note(&dir, place, &newest, true);
        assert_eq!(length(), before);
        // One of which more is to come is not whole, whatever its file is called.
        note(&dir, place, &newest, false);
        assert_eq!((find(&dir, place), unfinished(&dir).len()), (None, 1));
        assert!(is_unfinished(&dir, &newest) && !is_unfinished(&dir, &dir.join("b.gguf")));
        note(&dir, place, &newest, true);
        assert_eq!(find(&dir, place), Some(newest.clone()));
        // One that was deleted is downloaded again.
        std::fs::remove_file(newest).unwrap();
        assert_eq!(find(&dir, place), None);
        // Nothing outside of the folder is taken for a model.
        std::fs::write(dir.join(PLACES), "hf.co/a/b\t../../etc/passwd\n").unwrap();
        assert_eq!(find(&dir, "hf.co/a/b"), None);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(base_name("a/b\\..\\c.gguf"), "c.gguf");
    }

    /// Bytes that begin like a model.
    fn like_a_model(length: usize) -> Vec<u8> {
        let rest = (0..length as u64 - 4).map(|at| (at * at / 7) as u8);
        b"GGUF".iter().copied().chain(rest).collect()
    }

    fn get_quietly(dir: &Path, place: &str) -> Result<PathBuf, String> {
        get(dir, place, &mut Screen::of_lines(), &mut |_| true)
    }

    #[test]
    fn a_download_goes_on_after_a_lost_connection() {
        if !testing::has_curl() {
            return;
        }
        let dir = testing::folder("breaks", &[]);
        let bytes = like_a_model(100_000);
        let publish = |breaks: Vec<usize>| {
            let files = vec![("Breaks-Q4_0.gguf", bytes.clone())];
            let repo = Repo {
                files,
                breaks,
                ..Repo::default()
            };
            testing::publish("org/Breaks-GGUF", repo);
        };
        let place = "hf.co/org/Breaks-GGUF";
        publish(vec![1000, 0, 0, 0, 0, 5000, 0]);
        let mut last = 0;
        let path = get(&dir, place, &mut Screen::of_lines(), &mut |step| {
            if let Step::Received { size, here, .. } = step {
                assert!(size == 100_000 && here >= last);
                last = here;
            }
            true
        });
        let path = path.unwrap();
        assert_eq!(
            (path.file_name().unwrap(), last),
            ("Breaks-Q4_0.gguf".as_ref(), 100_000)
        );
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert_eq!(testing::files_in(&dir), ["Breaks-Q4_0.gguf", PLACES]);

        // Where nothing comes at all it gives up sooner, and leaves nothing.
        std::fs::remove_file(&path).unwrap();
        publish(vec![0; 9]);
        let error = get_quietly(&dir, place).unwrap_err();
        assert!(error.contains("broke off"), "{error}");
        assert_eq!(testing::files_in(&dir), [PLACES]);
        // What somebody ends stays for the next time.
        publish(vec![1000]);
        let ended = get(&dir, place, &mut Screen::of_lines(), &mut |_| false);
        assert!(ended.unwrap_err().contains("nobody waits"));
        assert_eq!(testing::files_in(&dir), ["Breaks-Q4_0.gguf.part", PLACES]);
        let piece = broken_off(&dir, "org/Breaks-GGUF").unwrap();
        assert_eq!(piece.files(), [dir.join("Breaks-Q4_0.gguf.part")]);
        assert_eq!(
            std::fs::read(get_quietly(&dir, place).unwrap()).unwrap(),
            bytes
        );
        assert_eq!(broken_off(&dir, place), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_is_only_downloaded_once() {
        if !testing::has_curl() {
            return;
        }
        let dir = &testing::folder("once", &[]);
        let publish = |name: &str, file: &'static str, breaks: Vec<usize>| {
            let files = vec![(file, like_a_model(200_000))];
            let repo = Repo {
                files,
                breaks,
                ..Repo::default()
            };
            testing::publish(name, repo);
        };
        // Any connection after the first one would end the download.
        publish(
            "org/Once-GGUF",
            "Once-Q4_0.gguf",
            [vec![usize::MAX], vec![0; 20]].concat(),
        );
        publish("org/Other-Once-GGUF", "Other-Q4_0.gguf", Vec::new());
        // Three names for the same file, and another one that waits for none of them.
        let places = [
            "hf.co/org/Once-GGUF",
            "hf.co/org/Once-GGUF:Q4_0",
            "hf.co/org/Once-GGUF:q4_0",
            "hf.co/org/Other-Once-GGUF",
        ];
        std::thread::scope(|scope| {
            for place in places {
                scope.spawn(move || get_quietly(dir, place).unwrap());
            }
        });
        assert_eq!(
            testing::files_in(dir),
            ["Once-Q4_0.gguf", "Other-Q4_0.gguf", PLACES]
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_model_without_all_that_belongs_to_it_is_not_whole() {
        if !testing::has_curl() {
            return;
        }
        let dir = testing::folder("whole", &[]);
        let files = [
            "Whole-Q4_0-00001-of-00002.gguf",
            "Whole-Q4_0-00002-of-00002.gguf",
            "mmproj-Whole-f16.gguf",
        ];
        let publish = |breaks: Vec<usize>| {
            let files = files.map(|name| (name, like_a_model(5000 + name.len())));
            let repo = Repo {
                files: files.to_vec(),
                breaks,
                ..Repo::default()
            };
            testing::publish("org/Whole-GGUF", repo);
        };
        let place = "hf.co/org/Whole-GGUF:Q4_0";
        // The network is gone after the first file, and then after the second one.
        for whole in [vec![9999], vec![9999]] {
            publish([whole, vec![0; 9]].concat());
            assert!(get_quietly(&dir, place).is_err());
            assert!(dir.join(files[0]).is_file());
            assert_eq!(find(&dir, place), None);
            assert_eq!(unfinished(&dir).len(), 1);
        }
        assert!(dir.join(files[1]).is_file());
        publish(Vec::new());
        assert_eq!(get_quietly(&dir, place), Ok(dir.join(files[0])));
        assert_eq!(find(&dir, place), Some(dir.join(files[0])));
        assert!(dir.join("Whole-Q4_0.mmproj.gguf").is_file());
        assert!(unfinished(&dir).is_empty());
        assert_eq!(check(place), Ok(()));
        assert!(check("hf.co/org/Whole-GGUF:Q2_K").is_err() && check("hf.co/org/none").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_token_is_shown_to_hugging_face_only() {
        let own = endpoint();
        let file = format!("{own}/a/b/resolve/main/c.gguf");
        let line = "header = \"Authorization: Bearer hf_Ab1\"\n";
        assert_eq!(credentials(&file, Some("hf_Ab1\n")).as_deref(), Some(line));
        assert_eq!(credentials(&file, None), None);
        assert_eq!(credentials(&file, Some("")), None);
        // This would be another line of settings.
        assert_eq!(credentials(&file, Some("a\"\nurl = \"b")), None);
        for other in [
            format!("{}/a", own.replace("http", "https")),
            format!("{own}.example.com/a"),
            format!("https://example.com/{own}/a.gguf"),
        ] {
            assert_eq!(credentials(&other, Some("hf_Ab1")), None, "{other}");
        }
    }

    #[test]
    fn sources_are_recognized() {
        assert_eq!(
            parse_source("Qwen/Qwen2.5-0.5B-Instruct-GGUF"),
            Ok(repo("Qwen/Qwen2.5-0.5B-Instruct-GGUF", None))
        );
        assert_eq!(
            parse_source("hf.co/a/b:Q8_0"),
            Ok(repo("a/b", Some("Q8_0")))
        );
        assert_eq!(parse_source("huggingface.co/a/b:"), Ok(repo("a/b", None)));
        assert_eq!(
            parse_source("https://example.com/m.gguf?download=true"),
            Ok(Source::Url(
                "https://example.com/m.gguf?download=true".to_string()
            ))
        );
        for bad in [
            "model", "a/b/c", "/b", "a/", "a b/c", "../etc", "a/..", "a/b;rm", "a/b:c\td",
            "a/b:c\n",
        ] {
            assert!(parse_source(bad).is_err(), "{bad}");
        }
    }

    fn files(names: &[&str]) -> Vec<(String, u64)> {
        names
            .iter()
            .map(|name| (name.to_string(), 1_000_000))
            .collect()
    }

    #[test]
    fn the_preferred_quantization_is_chosen_by_default() {
        let listing = files(&[
            "README.md",
            "m-Q2_K.gguf",
            "m-Q4_K_M.gguf",
            "m-Q8_0.gguf",
            "mmproj-f16.gguf",
        ]);
        assert_eq!(choose_file(&listing, None).unwrap(), "m-Q4_K_M.gguf");
        assert_eq!(choose_file(&listing, Some("q8_0")).unwrap(), "m-Q8_0.gguf");
        assert!(
            choose_file(&listing, Some("q6_k"))
                .unwrap_err()
                .contains("m-Q2_K.gguf")
        );
        // With no preferred quantization, a lone model is taken.
        assert_eq!(
            choose_file(&files(&["only-f16.gguf"]), None).unwrap(),
            "only-f16.gguf"
        );
        assert!(choose_file(&files(&["a-f16.gguf", "b-bf16.gguf"]), None).is_err());
        assert!(choose_file(&files(&["README.md"]), None).is_err());
    }

    #[test]
    fn the_encoder_of_images_comes_with_the_model() {
        let listing = files(&[
            "m-Q4_K_M.gguf",
            "mmproj-m-f16.gguf",
            "mmproj-m-Q8_0.gguf",
            "extra/mmproj-m-bf16.gguf",
        ]);
        assert_eq!(choose_encoder(&listing).unwrap(), "mmproj-m-Q8_0.gguf");
        assert_eq!(
            choose_encoder(&files(&["m.gguf", "mmproj-model-f16.gguf"])).unwrap(),
            "mmproj-model-f16.gguf"
        );
        assert_eq!(
            choose_encoder(&files(&["m.gguf", "MMPROJ-x.gguf"])).unwrap(),
            "MMPROJ-x.gguf"
        );
        assert!(choose_encoder(&files(&["m-Q4_K_M.gguf", "README.md"])).is_none());
    }

    #[test]
    fn the_plain_variant_wins_among_several_matches() {
        let listing = files(&[
            "m-Q4_K_M-imat.gguf",
            "m-Q4_K_M.gguf",
            "m-Q4_K_M-00001-of-00002.gguf",
        ]);
        assert_eq!(
            choose_file(&listing, Some("Q4_K_M")).unwrap(),
            "m-Q4_K_M.gguf"
        );
    }

    #[test]
    fn models_in_several_files_are_downloaded_whole() {
        let listing = files(&[
            "Q8_0/m-Q8_0-00002-of-00003.gguf",
            "Q8_0/m-Q8_0-00001-of-00003.gguf",
            "Q8_0/m-Q8_0-00003-of-00003.gguf",
            "m-Q2_K-00001-of-00002.gguf",
        ]);
        let first = "Q8_0/m-Q8_0-00001-of-00003.gguf";
        assert_eq!(choose_file(&listing, None).unwrap(), first);
        assert_eq!(
            model_files(first)[2],
            "Q8_0/m-Q8_0-00003-of-00003.gguf".to_string()
        );
        // One whose other part is not there cannot be had.
        let error = choose_file(&listing, Some("Q2_K")).unwrap_err();
        assert!(error.contains("3.0 MB"), "{error}");
        assert!(!error.contains("m-Q2_K"), "{error}");
        assert_eq!(model_files("a/m-Q4_0.gguf"), ["a/m-Q4_0.gguf"]);
    }
}
