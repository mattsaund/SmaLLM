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
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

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
    // Two that write to the same file would spoil it. The second finds it here.
    static TURN: Mutex<()> = Mutex::new(());
    let _turn = TURN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(path) = find(dir, place) {
        return Ok(path);
    }
    let path = fetch(dir, parse_source(place)?, screen, tell)?;
    note(dir, place, &path);
    Ok(path)
}

/// The file in `dir` of a model that is named by where it comes from, if it is there.
pub fn find(dir: &Path, place: &str) -> Option<PathBuf> {
    match parse_source(place).ok()? {
        Source::Url(url) => {
            let path = url.split(['?', '#']).next().unwrap_or(&url);
            let file = dir.join(base_name(path));
            file.is_file().then_some(file)
        }
        Source::Repo { repo, tag } => {
            let tag = tag.as_ref().map(|tag| [tag.as_str()]);
            let tags = tag.as_ref().map_or(&PREFERRED[..], |tag| &tag[..]);
            came_from(dir, place).or_else(|| models::of_repository(dir, &repo, tags))
        }
    }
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

/// The file in the folder of the models that says which of them came from where, for
/// those whose names do not tell. It has a line for each, the place and the file.
const PLACES: &str = "places.txt";

/// The file in `dir` that was downloaded for `place`, if it still is there.
fn came_from(dir: &Path, place: &str) -> Option<PathBuf> {
    let places = std::fs::read_to_string(dir.join(PLACES)).ok()?;
    let mut lines = places
        .lines()
        .rev()
        .filter_map(|line| line.split_once('\t'));
    let (_, name) = lines.find(|(other, _)| *other == place)?;
    let path = dir.join(base_name(name));
    path.is_file().then_some(path)
}

/// Writes down that `path` was downloaded for `place`. Where that fails, the network
/// is asked again the next time.
fn note(dir: &Path, place: &str, path: &Path) {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return;
    };
    let mut open = OpenOptions::new();
    if let Ok(mut file) = open.create(true).append(true).open(dir.join(PLACES)) {
        let _ = file.write_all(format!("{place}\t{name}\n").as_bytes());
    }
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
    match repo.split_once('/') {
        Some((user, name)) if is_name(user) && is_name(name) => Ok(Source::Repo {
            repo: repo.to_string(),
            tag,
        }),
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
    (is_token && url.starts_with("https://huggingface.co/"))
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
    let output = curl(&arguments, url)?
        .wait_with_output()
        .map_err(|error| format!("could not run curl: {error}"))?;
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
    let url = format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true");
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
        sha256: Option<&'a str>,
        size: u64,
        here: u64,
    },
    /// All of the files are here.
    Checking,
}

/// Downloads to `dest`, resuming a partial download when there is one.
///
/// The bytes come through curl's output, so this function writes them,
/// hashes them and reports progress itself. A download that is cut off
/// stays as `<name>.gguf.part`, and running the command again resumes it.
fn download(
    screen: &mut Screen,
    item: &Download<'_>,
    dest: &Path,
    tell: &mut dyn FnMut(Step<'_>) -> bool,
) -> Result<(), String> {
    let partial = dest.with_extension("gguf.part");
    let mut already = std::fs::metadata(&partial).map_or(0, |meta| meta.len());
    if item.size > 0 && already > item.size {
        // Longer than the file can be: not a piece of it.
        let _ = std::fs::remove_file(&partial);
        already = 0;
    }

    // A resumed download hashes the part it already has.
    let mut hasher = Sha256::new();
    if already > 0 && item.sha256.is_some() {
        screen.log(
            "Rereading",
            &format!("{} already downloaded", human_bytes(already)),
        );
        let mut file = std::fs::File::open(&partial)
            .map_err(|error| format!("could not read {}: {error}", partial.display()))?;
        let mut buffer = vec![0u8; 1 << 20];
        loop {
            let read = file
                .read(&mut buffer)
                .map_err(|error| format!("could not read {}: {error}", partial.display()))?;
            if read == 0 {
                break;
            }
            hasher.update(&buffer[..read]);
        }
    }
    if already > 0 {
        screen.log(
            "Resuming",
            &format!("at {} of {}", human_bytes(already), human_bytes(item.size)),
        );
    }

    let mut arguments = vec![
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--retry",
        "3",
    ];
    let start = already.to_string();
    if already > 0 {
        arguments.extend(["--continue-at", &start]);
    }
    let mut child = curl(&arguments, item.url)?;
    let mut output = child.stdout.take().ok_or("curl gave no output")?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&partial)
        .map_err(|error| format!("could not write {}: {error}", partial.display()))?;

    screen.begin(item.size, already);
    let mut received = already;
    // A log line every tenth of the way, so the progress also reads as text.
    let step = (item.size / 10).max(1);
    let mut next_mark = (already / step + 1) * step;
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = output
            .read(&mut buffer)
            .map_err(|error| format!("the download broke off: {error}"))?;
        if read == 0 {
            break;
        }
        file.write_all(&buffer[..read])
            .map_err(|error| format!("could not write {}: {error}", partial.display()))?;
        hasher.update(&buffer[..read]);
        received += read as u64;
        screen.advance(read as u64);
        let is_wanted = tell(Step::Received {
            sha256: item.sha256,
            size: item.size,
            here: received,
        });
        if !is_wanted {
            let _ = child.kill();
            let _ = child.wait();
            let here = human_bytes(received);
            return Err(format!(
                "nobody waits for the download any more. {here} of it are here"
            ));
        }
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
    }
    file.flush()
        .map_err(|error| format!("could not write {}: {error}", partial.display()))?;
    let mut complaint = String::new();
    if let Some(mut errors) = child.stderr.take() {
        let _ = errors.read_to_string(&mut complaint);
    }
    let status = child
        .wait()
        .map_err(|error| format!("could not run curl: {error}"))?;
    if !status.success() {
        if received == 0 {
            let _ = std::fs::remove_file(&partial);
        }
        let complaint = complaint.trim().trim_start_matches("curl: ");
        let next = match is_refused(complaint) && item.url.contains("//huggingface.co/") {
            true => {
                "Some models are only for people who have accepted their terms on Hugging Face. \
                 A token in HF_TOKEN shows that you have"
            }
            false => "Run the command again to resume it",
        };
        return Err(format!("the download failed: {complaint}. {next}."));
    }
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
    let source = parse_source(args.positional(0).ok_or_else(pull_help)?)?;
    let dir = models::models_dir();
    let first = fetch(&dir, source, &mut Screen::new(), &mut |_| true)?;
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

/// Downloads a model and what goes with it to `dir`, as far as it is not here. Returns
/// its file, the first one when it is in several.
fn fetch(
    dir: &Path,
    source: Source,
    screen: &mut Screen,
    tell: &mut dyn FnMut(Step<'_>) -> bool,
) -> Result<PathBuf, String> {
    // The encoder of images, fetched after the model and named for it.
    let mut encoder: Option<Fetch> = None;
    let mut fetches: Vec<Fetch> = match source {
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
            let path = choose_file(&listing, tag.as_deref())?;
            if let Some(path) = choose_encoder(&listing) {
                let file = files.iter().find(|file| file.path == path);
                encoder = Some(Fetch {
                    url: format!("https://huggingface.co/{repo}/resolve/main/{path}"),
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
                    url: format!("https://huggingface.co/{repo}/resolve/main/{path}"),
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
    let models = models::list(&dir);
    if models.is_empty() {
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
    let path = models::resolve_in(&dir, name)?;
    // Its encoder of images goes with it.
    let files = models::all_files(&dir, &path);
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
    models::delete(&dir, &path)?;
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
        let dir = std::env::temp_dir().join(format!("smallm-places-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let place = "hf.co/ggml-org/test-model-stories260K";
        assert_eq!(came_from(&dir, place), None);
        for (place, name) in [
            (place, "old.gguf"),
            ("hf.co/a/b:q8_0", "b.gguf"),
            (place, "stories260K-f32.gguf"),
        ] {
            std::fs::write(dir.join(name), "").unwrap();
            note(&dir, place, &dir.join(name));
        }
        let newest = dir.join("stories260K-f32.gguf");
        assert_eq!(came_from(&dir, place), Some(newest.clone()));
        assert_eq!(came_from(&dir, "hf.co/a/b"), None);
        // One that was deleted is downloaded again.
        std::fs::remove_file(newest).unwrap();
        assert_eq!(came_from(&dir, place), None);
        // Nothing outside of the folder is taken for a model.
        std::fs::write(dir.join(PLACES), "hf.co/a/b\t../../etc/passwd\n").unwrap();
        assert_eq!(came_from(&dir, "hf.co/a/b"), None);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(base_name("a/b\\..\\c.gguf"), "c.gguf");
    }

    #[test]
    fn a_token_is_shown_to_hugging_face_only() {
        let file = "https://huggingface.co/a/b/resolve/main/c.gguf";
        let line = "header = \"Authorization: Bearer hf_Ab1\"\n";
        assert_eq!(credentials(file, Some("hf_Ab1\n")).as_deref(), Some(line));
        assert_eq!(credentials(file, None), None);
        assert_eq!(credentials(file, Some("")), None);
        // This would be another line of settings.
        assert_eq!(credentials(file, Some("a\"\nurl = \"b")), None);
        for other in [
            "http://huggingface.co/a",
            "https://huggingface.co.example.com/a",
            "https://example.com/huggingface.co/a.gguf",
        ] {
            assert_eq!(credentials(other, Some("hf_Ab1")), None, "{other}");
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
            "model", "a/b/c", "/b", "a/", "a b/c", "../etc", "a/..", "a/b;rm",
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
