//! Where downloaded models live, and how a model name becomes a file.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use smallm::gguf::{Part, parts};

use crate::commands::pull;

/// The folder that the command line chose.
static CHOSEN: OnceLock<PathBuf> = OnceLock::new();

/// Has `dir` be the folder for models until the program ends.
pub fn choose_dir(dir: PathBuf) {
    let _ = CHOSEN.set(dir);
}

/// The folder downloaded models are kept in.
///
/// `--models-dir`, `SMALLM_MODELS`, then the `models` setting, override the
/// default, which follows each system's convention for application data.
pub fn models_dir() -> PathBuf {
    if let Some(dir) = CHOSEN.get() {
        return dir.clone();
    }
    if let Some(dir) = std::env::var_os("SMALLM_MODELS").filter(|dir| !dir.is_empty()) {
        return PathBuf::from(dir);
    }
    if let Some(dir) = crate::config::get().and_then(|settings| settings.value("models")) {
        return PathBuf::from(dir);
    }
    default_models_dir()
}

/// The models folder when nothing chooses another: `smallm/models` in each
/// system's folder for application data. Only this folder, and the
/// `smallm` folder around it, are SmaLLM's own.
pub fn default_models_dir() -> PathBuf {
    let var = |name: &str| {
        std::env::var_os(name)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    };
    let base = if cfg!(windows) {
        var("LOCALAPPDATA")
            .or_else(|| var("USERPROFILE").map(|home| home.join("AppData").join("Local")))
    } else if cfg!(target_os = "macos") {
        var("HOME").map(|home| home.join("Library").join("Application Support"))
    } else {
        var("XDG_DATA_HOME").or_else(|| var("HOME").map(|home| home.join(".local").join("share")))
    };
    base.unwrap_or_else(|| PathBuf::from("."))
        .join("smallm")
        .join("models")
}

/// One downloaded model.
pub struct Entry {
    /// The file name without its `.gguf` extension, and without the number
    /// of a part when the model is in several files. A model that has a folder
    /// to itself is called like that.
    pub name: String,
    /// The file, or the first of several.
    pub path: PathBuf,
    /// Its size, that of all the files.
    pub bytes: u64,
}

/// The end of the name of the encoders that `smallm pull` saves next to a
/// model, after the model's name.
pub const ENCODER_SUFFIX: &str = ".mmproj.gguf";

/// Whether a file name is that of an mmproj file, the encoders of a model,
/// rather than of a model.
pub fn is_encoder_file(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.ends_with(".gguf") && lower.contains("mmproj")
}

/// Where `smallm pull` keeps the encoders of the model at `path`: its name,
/// without the number of a part, and [`ENCODER_SUFFIX`].
pub fn encoders_beside(path: &Path) -> PathBuf {
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    let name = match Part::parse(&file) {
        Some(part) => part.name.to_string(),
        None => file.trim_end_matches(".gguf").to_string(),
    };
    path.with_file_name(format!("{name}{ENCODER_SUFFIX}"))
}

/// The files of the model at `path`, which are several when its name is that
/// of a part.
pub fn files(path: &Path) -> Vec<PathBuf> {
    parts(path).unwrap_or_else(|| vec![path.to_path_buf()])
}

/// The files of the model at `path`, and those of its encoders. A model that has a
/// folder in `dir` to itself has all encoders that are in there.
pub fn all_files(dir: &Path, path: &Path) -> Vec<PathBuf> {
    let mut all = files(path);
    match own_folder(dir, path) {
        Some(folder) => all.extend(encoder_files(&folder)),
        None => all.extend(Some(encoders_beside(path)).filter(|file| file.is_file())),
    }
    all
}

/// The folder in `dir` that the model at `path` has to itself, if it has one.
fn own_folder(dir: &Path, path: &Path) -> Option<PathBuf> {
    let folder = path.parent().filter(|folder| *folder != dir)?;
    (in_folder(folder).len() == 1).then(|| folder.to_path_buf())
}

/// The mmproj files in `folder`, by name.
pub fn encoder_files(folder: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(folder).into_iter().flatten().flatten();
    let is_one = |file: &PathBuf| {
        let name = file.file_name().unwrap_or_default().to_string_lossy();
        is_encoder_file(&name) && file.is_file()
    };
    let mut files: Vec<PathBuf> = entries.map(|entry| entry.path()).filter(is_one).collect();
    files.sort();
    files
}

/// Deletes the model at `path` with its encoders, and the folder in `dir` that it had to
/// itself unless something else is in there.
pub fn delete(dir: &Path, path: &Path) -> Result<(), String> {
    let folder = own_folder(dir, path);
    for file in all_files(dir, path) {
        match std::fs::remove_file(&file) {
            // A download that was cut off has fewer.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            result => {
                result.map_err(|error| format!("could not remove {}: {error}", file.display()))?;
            }
        }
    }
    // This only deletes one that is empty.
    let _ = folder.map(std::fs::remove_dir);
    Ok(())
}

/// Gives the model at `path` a second name in `dir`, and its encoders with it. Both share
/// the space on the drive where the file system can do that. Returns the new file.
///
/// The copy of a model that has a folder to itself gets one as well, since that has its name.
pub fn copy(dir: &Path, path: &Path, name: &str) -> Result<PathBuf, String> {
    if list(dir).iter().any(|model| model.name == name) {
        return Err(format!("there is a model named {name} already"));
    }
    if own_folder(dir, path).is_some() {
        let folder = dir.join(name);
        let into = |file: PathBuf| (folder.join(file.file_name().unwrap_or_default()), file);
        let new = folder.join(path.file_name().unwrap_or_default());
        std::fs::create_dir(&folder)
            .map_err(|error| format!("could not make {}: {error}", folder.display()))?;
        let pairs: Vec<_> = all_files(dir, path).into_iter().map(into).collect();
        return share(&pairs).map(|()| new).inspect_err(|_| {
            let _ = std::fs::remove_dir(&folder);
        });
    }
    let named = |file: &Path| {
        let old = file.file_name().unwrap_or_default().to_string_lossy();
        let new = match Part::parse(&old) {
            Some(part) => format!("{name}{}", &old[part.name.len()..]),
            None => format!("{name}.gguf"),
        };
        dir.join(new)
    };
    let new = named(path);
    let mut pairs: Vec<(PathBuf, PathBuf)> = files(path)
        .into_iter()
        .map(|file| (named(&file), file))
        .collect();
    let encoders = encoders_beside(path);
    if encoders.is_file() {
        pairs.push((encoders_beside(&new), encoders));
    }
    share(&pairs).map(|()| new)
}

/// Gives files a second name each, of pairs of the new and the old one: all of them, or
/// none if there is an error.
fn share(pairs: &[(PathBuf, PathBuf)]) -> Result<(), String> {
    for (at, (to, from)) in pairs.iter().enumerate() {
        let linked = std::fs::hard_link(from, to);
        if let Err(error) = linked.or_else(|_| std::fs::copy(from, to).map(drop)) {
            // A model with a part of its files is none.
            for (made, _) in &pairs[..=at] {
                let _ = std::fs::remove_file(made);
            }
            return Err(format!("could not write {}: {error}", to.display()));
        }
    }
    Ok(())
}

/// The models in `dir` and in the folders in it, sorted by name.
///
/// llama.cpp's server wants a model with encoders or in several files in a folder of its
/// own there, and calls it like that. Where a folder has several models, each is called
/// like its file.
pub fn list(dir: &Path) -> Vec<Entry> {
    let mut models = in_folder(dir);
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    for folder in entries.map(|entry| entry.path()) {
        let name = folder.file_name().unwrap_or_default().to_string_lossy();
        if name.starts_with('.') || !folder.is_dir() {
            continue;
        }
        let mut own = in_folder(&folder);
        if let [only] = &mut own[..] {
            only.name = name.into_owned();
        }
        models.extend(own);
    }
    models.sort_by(|a, b| a.name.cmp(&b.name));
    models
}

/// The models whose files are in `dir` itself, sorted by name.
pub fn in_folder(dir: &Path) -> Vec<Entry> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut models: Vec<Entry> = entries
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let file = path.file_name()?.to_str()?;
            // The encoders of a model go with it.
            if is_encoder_file(file) {
                return None;
            }
            let name = match Part::parse(file) {
                // The first part stands for all of them.
                Some(part) if part.number > 1 => return None,
                Some(part) => part.name.to_string(),
                None => file.strip_suffix(".gguf")?.to_string(),
            };
            let size = |path: &PathBuf| path.metadata().map_or(0, |meta| meta.len());
            let bytes = files(&path).iter().map(size).sum();
            Some(Entry { name, path, bytes })
        })
        .collect();
    models.sort_by(|a, b| a.name.cmp(&b.name));
    models
}

/// Turns what the user typed into a model file.
///
/// A path to an existing file is used as it is. Anything else is looked up
/// among the downloaded models: first by exact name, then as a part of a
/// name, ignoring case, when that singles out one model. One that is named by
/// where it comes from is downloaded the first time.
pub fn resolve(name: &str) -> Result<PathBuf, String> {
    let path = Path::new(name);
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if pull::is_place(name) {
        return pull::find_or_fetch(name);
    }
    resolve_in(&models_dir(), name)
}

/// The model in `dir` that comes from the repository `repo` on Hugging Face, as
/// far as names tell: its files are called like the repository, and then after
/// the quantization, for which `tags` has some in the order to look for them.
pub fn of_repository(dir: &Path, repo: &str, tags: &[&str]) -> Option<PathBuf> {
    let base = repo.rsplit('/').next().unwrap_or(repo).to_lowercase();
    let base = base.trim_end_matches("-gguf");
    let models = list(dir);
    let is_called = |model: &&Entry, tag: &str| {
        let name = model.name.to_lowercase();
        let rest = name.strip_prefix(base);
        rest.is_some_and(|rest| rest.trim_start_matches(['-', '.', '_']) == tag.to_lowercase())
    };
    let find = |tag: &&str| models.iter().find(|model| is_called(model, tag));
    tags.iter().find_map(find).map(|model| model.path.clone())
}

/// The lookup half of [`resolve`], in a given folder.
pub fn resolve_in(dir: &Path, name: &str) -> Result<PathBuf, String> {
    let models = list(dir);
    let wanted = match Part::parse(name) {
        Some(part) => part.name,
        None => name.strip_suffix(".gguf").unwrap_or(name),
    };
    if let Some(exact) = models.iter().find(|model| model.name == wanted) {
        return Ok(exact.path.clone());
    }
    let lower = wanted.to_lowercase();
    let matches: Vec<&Entry> = models
        .iter()
        .filter(|model| model.name.to_lowercase().contains(&lower))
        .collect();
    match matches.as_slice() {
        [only] => Ok(only.path.clone()),
        [] => Err(format!(
            "no model named '{name}'. Give a path to a .gguf file, or download one with 'smallm pull'."
        )),
        several => {
            let names: Vec<&str> = several.iter().map(|model| model.name.as_str()).collect();
            Err(format!(
                "'{name}' matches several models: {}",
                names.join(", ")
            ))
        }
    }
}

/// Formats a byte count for people: `105.5 MB`.
pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1000.0 && unit + 1 < UNITS.len() {
        value /= 1000.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch folder that is removed when the test ends.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let dir =
                std::env::temp_dir().join(format!("smallm-models-{tag}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }

        fn add(&self, name: &str, bytes: usize) {
            std::fs::write(self.0.join(name), vec![0u8; bytes]).unwrap();
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn lists_only_model_files() {
        let dir = TempDir::new("list");
        dir.add("b-model.gguf", 20);
        dir.add("a-model.gguf", 10);
        dir.add("notes.txt", 5);
        dir.add("partial.gguf.part", 5);
        dir.add("a-model.mmproj.gguf", 5);
        dir.add("mmproj-b-model-f16.gguf", 5);
        let models = list(&dir.0);
        let names: Vec<&str> = models.iter().map(|model| model.name.as_str()).collect();
        assert_eq!(names, ["a-model", "b-model"]);
        let encoders = encoders_beside(&models[0].path);
        assert_eq!(encoders, dir.0.join("a-model.mmproj.gguf"));
        assert!(is_encoder_file("Qwen3-VL-2B.mmproj.gguf") && !is_encoder_file("q.gguf"));
        assert_eq!(models[0].bytes, 10);
        assert!(list(&dir.0.join("missing")).is_empty());
    }

    #[test]
    fn a_model_in_several_files_is_listed_once() {
        let dir = TempDir::new("parts");
        for part in 1..=3 {
            dir.add(&format!("big-Q4_0-{part:05}-of-00003.gguf"), part * 10);
        }
        let models = list(&dir.0);
        assert_eq!(models.len(), 1);
        assert_eq!((models[0].name.as_str(), models[0].bytes), ("big-Q4_0", 60));
        let encoders = encoders_beside(&models[0].path);
        assert_eq!(encoders, dir.0.join("big-Q4_0.mmproj.gguf"));
        for name in ["big-Q4_0", "q4_0", "big-Q4_0-00002-of-00003.gguf"] {
            let path = resolve_in(&dir.0, name).unwrap();
            assert!(path.ends_with("big-Q4_0-00001-of-00003.gguf"), "{name}");
            assert_eq!(files(&path).len(), 3);
        }
    }

    #[test]
    fn a_model_may_have_a_folder_to_itself() {
        let dir = TempDir::new("folders");
        for folder in ["sees", "parts", "many", "none", ".hidden"] {
            std::fs::create_dir(dir.0.join(folder)).unwrap();
        }
        for (name, bytes) in [
            ("top.gguf", 1),
            ("sees/gemma-Q4_0.gguf", 10),
            ("sees/mmproj-F16.gguf", 3),
            ("parts/x-00001-of-00002.gguf", 1),
            ("parts/x-00002-of-00002.gguf", 2),
            ("many/a.gguf", 1),
            ("many/b.gguf", 1),
            ("none/notes.txt", 1),
            (".hidden/c.gguf", 1),
        ] {
            dir.add(name, bytes);
        }
        let names =
            || -> Vec<String> { list(&dir.0).into_iter().map(|model| model.name).collect() };
        assert_eq!(names(), ["a", "b", "parts", "sees", "top"]);
        assert_eq!(list(&dir.0)[2].bytes, 3);
        let find = |name: &str| resolve_in(&dir.0, name).unwrap();
        let sees = find("sees");
        assert_eq!(all_files(&dir.0, &sees).len(), 2);

        // Its copy sees as well, since it has a folder too. Others become files.
        let copied = copy(&dir.0, &sees, "looks").unwrap();
        assert_eq!(copied, dir.0.join("looks/gemma-Q4_0.gguf"));
        assert_eq!(all_files(&dir.0, &copied).len(), 2);
        assert!(
            copy(&dir.0, &sees, "looks")
                .unwrap_err()
                .contains("already")
        );
        assert_eq!(copy(&dir.0, &find("a"), "c").unwrap(), dir.0.join("c.gguf"));
        assert_eq!(names(), ["a", "b", "c", "looks", "parts", "sees", "top"]);

        // The folder goes with its model, unless there is more in it.
        delete(&dir.0, &sees).unwrap();
        assert!(!dir.0.join("sees").exists());
        delete(&dir.0, &find("a")).unwrap();
        dir.add("parts/notes.txt", 1);
        delete(&dir.0, &find("parts")).unwrap();
        assert!(dir.0.join("parts/notes.txt").exists());
        // The other one in there has it to itself now.
        assert_eq!(names(), ["c", "looks", "many", "top"]);
    }

    #[test]
    fn names_resolve_exactly_then_by_part() {
        let dir = TempDir::new("resolve");
        dir.add("SmolLM2-135M-Instruct-Q4_K_M.gguf", 1);
        dir.add("SmolLM2-360M-Instruct-Q4_K_M.gguf", 1);
        dir.add("qwen.gguf", 1);
        let file =
            |name: &str| resolve_in(&dir.0, name).map(|path| path.file_name().unwrap().to_owned());
        assert_eq!(file("qwen").unwrap(), "qwen.gguf");
        assert_eq!(file("qwen.gguf").unwrap(), "qwen.gguf");
        assert_eq!(file("135m").unwrap(), "SmolLM2-135M-Instruct-Q4_K_M.gguf");
        assert!(file("smollm2").unwrap_err().contains("several"));
        assert!(file("llama").unwrap_err().contains("smallm pull"));
    }

    #[test]
    fn a_model_of_a_repository_is_found_by_its_name() {
        let dir = TempDir::new("repository");
        dir.add("smollm2-135m-instruct-q4_k_m.gguf", 1);
        dir.add("SmolLM2-135M-Instruct-Q8_0.gguf", 1);
        dir.add("gemma-3-1b-it-qat-Q4_0.gguf", 1);
        let file = |repo: &str, tags: &[&str]| {
            let path = of_repository(&dir.0, repo, tags)?;
            Some(path.file_name()?.to_str()?.to_string())
        };
        let smol = "bartowski/SmolLM2-135M-Instruct-GGUF";
        let q8 = "SmolLM2-135M-Instruct-Q8_0.gguf";
        assert_eq!(file(smol, &["q8_0"]).as_deref(), Some(q8));
        assert_eq!(file(smol, &["q6_k", "Q8_0", "q4_k_m"]).as_deref(), Some(q8));
        assert_eq!(file(smol, &["q6_k"]), None);
        // Another model whose name goes on differently.
        assert_eq!(file("ggml-org/gemma-3-1b-it-GGUF", &["q4_0"]), None);
        assert!(file("ggml-org/gemma-3-1b-it-qat-GGUF", &["q4_0"]).is_some());
    }

    #[test]
    fn an_existing_path_wins() {
        let dir = TempDir::new("path");
        dir.add("direct.gguf", 1);
        let path = dir.0.join("direct.gguf");
        assert_eq!(resolve(path.to_str().unwrap()).unwrap(), path);
    }

    #[test]
    fn byte_counts_are_readable() {
        assert_eq!(human_bytes(0), "0 B");
        assert_eq!(human_bytes(999), "999 B");
        assert_eq!(human_bytes(1500), "1.5 KB");
        assert_eq!(human_bytes(105_454_432), "105.5 MB");
        assert_eq!(human_bytes(4_700_000_000), "4.7 GB");
    }
}
