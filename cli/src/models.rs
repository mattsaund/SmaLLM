//! Where downloaded models live, and how a model name becomes a file.
//!
//! A name may also stand for a Modelfile (`modelfile.rs`), which makes a model of another
//! one. [`find`] follows it to the files that are used and has what it says about them.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::SystemTime;

use smallm::convert::Conversion;
use smallm::gguf::{Gguf, Part, parts};

use crate::args::Args;
use crate::commands::pull;
use crate::modelfile::{self, Modelfile};

/// How many Modelfiles may be made of each other.
const DEEPEST: usize = 8;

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

/// One downloaded model, or one that is made of another.
pub struct Entry {
    /// The file name without its `.gguf` extension, and without the number
    /// of a part when the model is in several files. A model that has a folder
    /// to itself is called like that.
    pub name: String,
    /// The file, or the first of several. It is a Modelfile if there is one with this name.
    pub path: PathBuf,
    /// Its size, that of all the files with its weights.
    pub bytes: u64,
    /// When its file was changed last.
    pub changed: Option<SystemTime>,
}

/// A model to use.
#[derive(Debug)]
pub struct Found {
    /// The file with its weights, or the first of several.
    pub path: PathBuf,
    /// What a Modelfile says about it.
    pub made: Option<Modelfile>,
    /// The options that name the other files of a Modelfile.
    files: Vec<(&'static str, String)>,
    /// The files that led here: Modelfiles, each made of the next one, and at the end the
    /// weights.
    through: Vec<PathBuf>,
}

impl Found {
    /// The options of a command with what the Modelfile says, where they do not say it.
    pub fn settle(&self, args: &Args) -> Args {
        if self
            .made
            .as_ref()
            .is_some_and(Modelfile::has_foreign_template)
        {
            eprintln!(
                "smallm: the model's TEMPLATE is in a language that only Ollama has. The chat \
                 format of the model it is made of is used"
            );
        }
        let made = self.made.iter().flat_map(Modelfile::options);
        args.with(made.chain(self.files.iter().cloned()).collect())
    }
}

/// The time at which the file at `path` was changed last.
pub fn changed(path: &Path) -> Option<SystemTime> {
    path.metadata().ok()?.modified().ok()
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

/// The end of the name of a LoRA adapter that belongs to the Modelfile next to it. Before it
/// come the name of that and a number.
const ADAPTER_SUFFIX: &str = ".adapter.gguf";

/// Where adapter `number` of the model `name` in `dir` goes, from 1.
pub fn adapter_of(dir: &Path, name: &str, number: usize) -> PathBuf {
    dir.join(format!("{name}.{number}{ADAPTER_SUFFIX}"))
}

/// Whether a file name is that of something that belongs to a model, and is none itself.
pub fn is_beside(name: &str) -> bool {
    is_encoder_file(name) || name.to_lowercase().ends_with(ADAPTER_SUFFIX)
}

/// The encoders of the model in `dir` whose weights are at `path`.
pub fn encoders_of(dir: &Path, path: &Path) -> Vec<PathBuf> {
    let weights = files(path);
    let all = all_files(dir, path).into_iter();
    all.filter(|file| !weights.contains(file)).collect()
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
/// folder in `dir` to itself has all encoders that are in there. A Modelfile goes with what
/// has its name, and not with the files of another model that it is made of.
pub fn all_files(dir: &Path, path: &Path) -> Vec<PathBuf> {
    if is_modelfile(path) {
        let own = own_weights(dir, path);
        let own = own.iter().flat_map(|own| all_files(dir, own));
        let mut all: Vec<PathBuf> = [path.to_path_buf()].into_iter().chain(own).collect();
        for file in beside_made(dir, path) {
            if !all.contains(&file) {
                all.push(file);
            }
        }
        return all;
    }
    let mut all = files(path);
    match own_folder(dir, path) {
        Some(folder) => all.extend(encoder_files(&folder)),
        None => all.extend(Some(encoders_beside(path)).filter(|file| file.is_file())),
    }
    all
}

/// The encoders and adapters in `dir` that have the name of the Modelfile at `path`, and so
/// belong to it. Encoders may be those of a model that has the same name and nothing to do
/// with it.
fn beside_made(dir: &Path, path: &Path) -> Vec<PathBuf> {
    let name = name_of_made(path);
    let is_taken = with_weights(dir).iter().any(|model| model.name == name)
        && own_weights(dir, path).is_none();
    let encoders = Some(dir.join(format!("{name}{ENCODER_SUFFIX}")));
    let encoders = encoders.filter(|file| !is_taken && file.is_file());
    let adapters = (1..).map(|number| adapter_of(dir, &name, number));
    let adapters = adapters.take_while(|file| file.is_file());
    encoders.into_iter().chain(adapters).collect()
}

/// Has `made` name what belongs to the Modelfile at `path` by names for the model `name`.
/// Returns the files that need those, as pairs of the new name and the old one.
pub fn rename_beside(
    dir: &Path,
    path: &Path,
    made: &mut Modelfile,
    name: &str,
) -> Vec<(PathBuf, PathBuf)> {
    let old = name_of_made(path);
    let mut pairs = Vec::new();
    let mut adapters = 0;
    let own = beside_made(dir, path);
    for text in made.from.iter_mut().chain(&mut made.adapters) {
        let file = dir.join(&*text);
        if !own.contains(&file) {
            continue;
        }
        let new = match is_encoder_file(text) {
            true => dir.join(format!("{name}{ENCODER_SUFFIX}")),
            false => {
                adapters += 1;
                adapter_of(dir, name, adapters)
            }
        };
        *text = new
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        // A model that is made anew of itself has them already.
        if old != name {
            pairs.push((new, file));
        }
    }
    pairs
}

/// The folder in `dir` that the model at `path` has to itself, if it has one.
fn own_folder(dir: &Path, path: &Path) -> Option<PathBuf> {
    let folder = path.parent().filter(|folder| *folder != dir)?;
    (in_folder(folder).len() == 1).then(|| folder.to_path_buf())
}

/// Everything that the model at `path` is made of: the files with its weights, and before
/// them the Modelfile if it is one.
pub fn sources(path: &Path) -> Vec<PathBuf> {
    if !is_modelfile(path) {
        return files(path);
    }
    let of = follow(path, 0, false).map(|of| files(&of.path));
    let of = of.unwrap_or_default().into_iter();
    [path.to_path_buf()].into_iter().chain(of).collect()
}

/// Whether `path` is that of a Modelfile, by its name.
pub fn is_modelfile(path: &Path) -> bool {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    modelfile::is_named(&name)
}

/// The name that the Modelfile at `path` gives its model: its own, or that of its folder
/// if it is only called Modelfile.
fn name_of_made(path: &Path) -> String {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let of_folder = || {
        let folder = path.canonicalize().ok()?;
        let folder = folder.parent()?.file_name()?.to_string_lossy();
        Some(folder.into_owned())
    };
    match name.len().checked_sub(modelfile::SUFFIX.len()) {
        Some(end) if end > 0 => name[..end].to_string(),
        _ => of_folder().unwrap_or_else(|| name.into_owned()),
    }
}

/// The name of the model at `path`, as people call it.
pub fn name_of(path: &Path) -> String {
    if is_modelfile(path) {
        return name_of_made(path);
    }
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    match Part::parse(&file) {
        Some(part) => part.name.to_string(),
        None => file.trim_end_matches(".gguf").to_string(),
    }
}

/// The model in `dir` that has the name of the Modelfile at `path`, if that is about it.
fn own_weights(dir: &Path, path: &Path) -> Option<PathBuf> {
    let name = name_of_made(path);
    let mut models = with_weights(dir).into_iter();
    let own = models.find(|model| model.name == name)?.path;
    let of = follow(path, 0, false).ok()?;
    same(&of.path, &own).then_some(own)
}

/// The names of the models in `dir` that a Modelfile makes of the one at `path`, which is a
/// model or a Modelfile. That with its own settings is not among them, as it has its name.
fn made_of(dir: &Path, path: &Path) -> Vec<String> {
    let made = modelfiles(dir).into_iter().filter(|model| {
        let own = own_weights(dir, &model.path);
        let is_itself = same(&model.path, path) || own.is_some_and(|own| same(&own, path));
        let of = follow(&model.path, 0, false);
        !is_itself && of.is_ok_and(|of| of.through.iter().any(|one| same(one, path)))
    });
    made.map(|model| model.name).collect()
}

/// What the model at `path` is made of, if a Modelfile makes it of another one.
pub fn parent(dir: &Path, path: &Path) -> Option<String> {
    let made = is_modelfile(path).then(|| read(path).ok())??;
    let is_other = own_weights(dir, path).is_none();
    is_other.then(|| made.from.join(" and "))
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

/// The file with the weights that go when the model at `path` is deleted. A Modelfile only
/// has some if there is a model of its name.
pub fn weights_of(dir: &Path, path: &Path) -> Option<PathBuf> {
    match is_modelfile(path) {
        true => own_weights(dir, path),
        false => Some(path.to_path_buf()),
    }
}

/// Whether the model at `path` may be deleted, or which others in `dir` need it.
pub fn is_free(dir: &Path, path: &Path) -> Result<(), String> {
    let weights = weights_of(dir, path).filter(|weights| weights != path);
    let mut others = made_of(dir, path);
    others.extend(weights.iter().flat_map(|weights| made_of(dir, weights)));
    others.sort();
    others.dedup();
    others.retain(|name| *name != name_of(path));
    match &others[..] {
        [] => Ok(()),
        [one] => Err(format!("{one} is made of it. Delete that first")),
        several => {
            let several = several.join(" and ");
            Err(format!("{several} are made of it. Delete those first"))
        }
    }
}

/// Deletes the model at `path` with its encoders, and the folder in `dir` that it had to
/// itself unless something else is in there. One that others are made of stays.
pub fn delete(dir: &Path, path: &Path) -> Result<(), String> {
    is_free(dir, path)?;
    let folder = weights_of(dir, path).and_then(|weights| own_folder(dir, &weights));
    let files = all_files(dir, path);
    remove(&files)?;
    // A download that broke off may have left pieces of them.
    let is_gguf = |file: &&PathBuf| file.extension().is_some_and(|end| end == "gguf");
    let pieces = files.iter().filter(is_gguf);
    remove(&pieces.map(|file| pull::piece_of(file)).collect::<Vec<_>>())?;
    // This only deletes one that is empty.
    let _ = folder.map(std::fs::remove_dir);
    Ok(())
}

fn remove(files: &[PathBuf]) -> Result<(), String> {
    for file in files {
        match std::fs::remove_file(file) {
            // A download that was cut off has fewer.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            result => {
                result.map_err(|error| format!("could not remove {}: {error}", file.display()))?;
            }
        }
    }
    Ok(())
}

/// Deletes those of the `old` files of a model that it has no use for now that it was made
/// anew. It is the one at `path`, and has these `new` files.
pub fn delete_rest(
    dir: &Path,
    mut old: Vec<PathBuf>,
    new: &[PathBuf],
    path: &Path,
) -> Result<(), String> {
    let mut kept = [new, &[path.to_path_buf()]].concat();
    // Weights that stayed keep their encoders. Those of others are of no use to new ones.
    let weights = weights_of(dir, path).filter(|weights| !new.contains(weights));
    kept.extend(weights.iter().flat_map(|own| all_files(dir, own)));
    let others = follow(path, 0, false)?.files.into_iter();
    kept.extend(others.map(|(_, file)| PathBuf::from(file)));
    old.retain(|file| !kept.contains(file));
    remove(&old)?;
    // A folder that it had to itself goes if it is empty now.
    let folders = old.iter().filter_map(|file| file.parent());
    for folder in folders.filter(|folder| *folder != dir) {
        let _ = std::fs::remove_dir(folder);
    }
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
    if is_modelfile(path) {
        let mut made = read(path)?;
        if let Some(own) = own_weights(dir, path) {
            let old = files(&own);
            let is_of_weights = |from: &String| {
                let named = named_by(from, dir, path, false).unwrap_or_default();
                named.iter().any(|file| old.contains(file))
            };
            copy(dir, &own, name)?;
            made.from.retain(|from| !is_of_weights(from));
            made.from.insert(0, name.to_string());
            // The encoders went with the weights.
            let encoders = format!("{}{ENCODER_SUFFIX}", name_of_made(path));
            made.from.retain(|from| *from != encoders);
        }
        share(&rename_beside(dir, path, &mut made, name))?;
        return write(dir, name, &made);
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
pub fn share(pairs: &[(PathBuf, PathBuf)]) -> Result<(), String> {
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

/// Writes what makes the model `name` in `dir`, over what made it before. Returns the file.
pub fn write(dir: &Path, name: &str, made: &Modelfile) -> Result<PathBuf, String> {
    let path = dir.join(format!("{name}{}", modelfile::SUFFIX));
    let text = made.to_text();
    let written = smallm::files::replace(&path, &mut |out| Ok(out.write_all(text.as_bytes())?));
    written.map_err(|error| format!("could not write {}: {error}", path.display()))?;
    Ok(path)
}

/// What the Modelfile at `path` says.
pub fn read(path: &Path) -> Result<Modelfile, String> {
    let text = std::fs::read_to_string(path).map_err(|error| error.to_string());
    let made = text.and_then(|text| Modelfile::parse(&text));
    made.map_err(|error| format!("{}: {error}", path.display()))
}

/// The models in `dir`, sorted by name: those with weights, and those that a Modelfile makes
/// of others. A Modelfile with the name of a model stands for that one.
pub fn list(dir: &Path) -> Vec<Entry> {
    let mut models = with_weights(dir);
    for mut made in modelfiles(dir) {
        let size = |path: &PathBuf| path.metadata().map_or(0, |meta| meta.len());
        // One whose model is gone is shown too, so that it can be deleted.
        let of = follow(&made.path, 0, false);
        let of = of
            .map(|of| (files(&of.path), of.through))
            .unwrap_or_default();
        made.bytes = of.0.iter().map(size).sum();
        // It is another one when what it is made of has changed.
        made.changed = of.1.iter().filter_map(|path| changed(path)).max();
        models.retain(|model| model.name != made.name);
        models.push(made);
    }
    models.sort_by(|a, b| a.name.cmp(&b.name));
    models
}

/// The models in `dir` that a Modelfile makes, without the size of what they are made of.
fn modelfiles(dir: &Path) -> Vec<Entry> {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    let is_one = |path: &PathBuf| {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let has_name = name.len() > modelfile::SUFFIX.len() && !name.starts_with('.');
        has_name && is_modelfile(path) && path.is_file()
    };
    let made = entries.map(|entry| entry.path()).filter(is_one);
    let mut made: Vec<Entry> = made
        .map(|path| Entry {
            name: name_of_made(&path),
            bytes: 0,
            changed: changed(&path),
            path,
        })
        .collect();
    made.sort_by(|a, b| a.name.cmp(&b.name));
    made
}

/// The models in `dir` and in the folders in it that have weights, sorted by name.
///
/// llama.cpp's server wants a model with encoders or in several files in a folder of its
/// own there, and calls it like that. Where a folder has several models, each is called
/// like its file.
pub fn with_weights(dir: &Path) -> Vec<Entry> {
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
            // What belongs to a model goes with it.
            if is_beside(file) {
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
            let changed = changed(&path);
            Some(Entry {
                name,
                path,
                bytes,
                changed,
            })
        })
        .collect();
    models.sort_by(|a, b| a.name.cmp(&b.name));
    models
}

/// Turns what the user typed into the file with a model's weights. See [`find`].
pub fn resolve(name: &str) -> Result<PathBuf, String> {
    find(name).map(|found| found.path)
}

/// The model that the user means, with what a Modelfile says about it.
pub fn find(name: &str) -> Result<Found, String> {
    follow(&locate(name)?, 0, true)
}

/// The files that the one at `path` stands for, which is a model or a Modelfile. The latter
/// is one of which `depth` others are made. With `fetch` a model that is named by where it
/// comes from is downloaded.
fn follow(path: &Path, depth: usize, fetch: bool) -> Result<Found, String> {
    if !is_modelfile(path) {
        return Ok(Found {
            path: path.to_path_buf(),
            made: None,
            files: Vec::new(),
            through: vec![path.to_path_buf()],
        });
    }
    let wrong = |error: String| format!("{}: {error}", path.display());
    if depth == DEEPEST {
        return Err(wrong("the models are made of each other".to_string()));
    }
    let made = read(path)?;
    let folder = path
        .parent()
        .filter(|folder| !folder.as_os_str().is_empty());
    let folder = folder.unwrap_or(Path::new("."));
    let mut named = Vec::new();
    for from in &made.from {
        named.extend(named_by(from, folder, path, fetch).map_err(wrong)?);
    }
    // What is beside the weights is an encoder, if it is not another part of them.
    let is_encoder = |path: &Path| {
        let file = Gguf::open(path);
        file.is_ok_and(|file| file.get_str("general.architecture") == Some("clip"))
    };
    let (mut encoders, mut weights) = (Vec::new(), Vec::new());
    let is_alone = named.len() == 1;
    for one in named {
        match !is_alone && !is_modelfile(&one) && is_encoder(&one) {
            true => encoders.push(one),
            false => weights.push(one),
        }
    }
    let first = weights
        .first()
        .ok_or_else(|| wrong("it names no model".to_string()))?;
    let first = files(first).swap_remove(0);
    let own = files(&first);
    if let Some(other) = weights
        .iter()
        .find(|one| **one != first && !own.contains(one))
    {
        let other = other.display();
        return Err(wrong(format!(
            "it is made of two models, one of them {other}"
        )));
    }
    let base = follow(&first, depth + 1, fetch)?;
    let mut others = base.files;
    let text = |path: PathBuf| path.to_string_lossy().into_owned();
    others.extend(encoders.into_iter().map(|path| ("mmproj", text(path))));
    for adapter in &made.adapters {
        let adapter = folder.join(adapter);
        if !adapter.is_file() && !Conversion::is_adapter(&adapter) {
            let what = match adapter.is_dir() {
                true => "a folder without an adapter_config.json",
                false => "not there",
            };
            return Err(wrong(format!(
                "its adapter {} is {what}",
                adapter.display()
            )));
        }
        others.push(("lora", text(adapter)));
    }
    Ok(Found {
        path: base.path,
        made: Some(match base.made {
            Some(base) => made.over(base),
            None => made,
        }),
        files: others,
        through: [path.to_path_buf()]
            .into_iter()
            .chain(base.through)
            .collect(),
    })
}

/// The files that `from` stands for in the Modelfile at `path`, which is in `folder`: files
/// next to it, what is downloaded from somewhere, or a model by its name.
fn named_by(from: &str, folder: &Path, path: &Path, fetch: bool) -> Result<Vec<PathBuf>, String> {
    if from.contains('*') {
        let pattern = folder.join(from);
        let name = pattern.file_name().unwrap_or_default().to_string_lossy();
        let entries = std::fs::read_dir(pattern.parent().unwrap_or(folder));
        let entries = entries.into_iter().flatten().flatten();
        let fits = |file: &PathBuf| {
            let file = file.file_name().unwrap_or_default().to_string_lossy();
            matches_pattern(&name, &file)
        };
        let mut all: Vec<PathBuf> = entries.map(|entry| entry.path()).filter(fits).collect();
        all.sort();
        return match all.is_empty() {
            true => Err(format!("there is no file {from}")),
            false => Ok(all),
        };
    }
    let file = folder.join(from);
    if file.is_file() {
        return Ok(vec![file]);
    }
    if pull::is_place(from) {
        let here = || pull::find(&models_dir(), from).ok_or(format!("{from} is not here"));
        let file = if fetch {
            pull::find_or_fetch(from)
        } else {
            here()
        };
        return file.map(|path| vec![path]);
    }
    // A model with weights goes first, since the Modelfile may have its name.
    let choose_in = |dir: &Path| {
        let mut models = with_weights(dir);
        let made = modelfiles(dir).into_iter();
        models.extend(made.filter(|model| !same(&model.path, path)));
        choose(&models, from).map(|path| vec![path])
    };
    choose_in(folder).or_else(|_| choose_in(&models_dir()))
}

/// Whether two paths lead to the same file.
fn same(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// Whether `name` is like `pattern`, in which a star stands for anything.
fn matches_pattern(pattern: &str, name: &str) -> bool {
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or_default();
    let Some(mut rest) = name.strip_prefix(first) else {
        return false;
    };
    let mut parts: Vec<&str> = parts.collect();
    let Some(last) = parts.pop() else {
        return rest.is_empty();
    };
    for part in parts {
        match rest.find(part) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    rest.ends_with(last)
}

/// Turns what the user typed into the file of a model, or a Modelfile.
///
/// A path to an existing file is used as it is. Anything else is looked up
/// among the downloaded models: first by exact name, then as a part of a
/// name, ignoring case, when that singles out one model. One that is named by
/// where it comes from is downloaded the first time.
pub fn locate(name: &str) -> Result<PathBuf, String> {
    let path = Path::new(name);
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    let dir = models_dir();
    if pull::is_place(name) {
        let path = pull::find_or_fetch(name)?;
        // There may be a Modelfile with its settings.
        let own = modelfiles(&dir).into_iter().map(|made| made.path);
        let mut own = own.filter(|made| own_weights(&dir, made).is_some_and(|of| same(&of, &path)));
        return Ok(own.next().unwrap_or(path));
    }
    resolve_in(&dir, name)
}

/// The same for one that is here. Nothing is downloaded for it.
pub fn locate_here(name: &str) -> Option<PathBuf> {
    match pull::is_place(name) {
        true => pull::find(&models_dir(), name),
        false => locate(name).ok(),
    }
}

/// The model in `dir` that comes from the repository `repo` on Hugging Face, as
/// far as names tell: its files are called like the repository, and then after
/// the quantization, for which `tags` has some in the order to look for them.
pub fn of_repository(dir: &Path, repo: &str, tags: &[&str]) -> Option<PathBuf> {
    let base = repo.rsplit('/').next().unwrap_or(repo).to_lowercase();
    let base = base.trim_end_matches("-gguf");
    let models = with_weights(dir);
    let is_called = |model: &&Entry, tag: &str| {
        let name = model.name.to_lowercase();
        let rest = name.strip_prefix(base);
        rest.is_some_and(|rest| rest.trim_start_matches(['-', '.', '_']) == tag.to_lowercase())
    };
    let find = |tag: &&str| models.iter().find(|model| is_called(model, tag));
    tags.iter().find_map(find).map(|model| model.path.clone())
}

/// The lookup half of [`locate`], in a given folder.
pub fn resolve_in(dir: &Path, name: &str) -> Result<PathBuf, String> {
    choose(&list(dir), name)
}

/// A name as it is compared with others. Programs made for Ollama add a tag to names
/// without one, and a file has a hyphen where the name of a copy has a colon.
pub fn plain(name: &str) -> String {
    let name = name.trim_end_matches(":latest").trim_end_matches(".gguf");
    name.replace(':', "-").to_lowercase()
}

/// The file of the one of the `models` that `name` means.
fn choose(models: &[Entry], name: &str) -> Result<PathBuf, String> {
    let wanted = match Part::parse(name) {
        Some(part) => part.name,
        None => name.strip_suffix(".gguf").unwrap_or(name),
    };
    let lower = plain(wanted);
    let exact = models.iter().find(|model| model.name == wanted);
    let exact = exact.or_else(|| models.iter().find(|model| plain(&model.name) == lower));
    if let Some(exact) = exact {
        return Ok(exact.path.clone());
    }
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

    /// What a Modelfile in `dir` leads to, by the name of its model.
    fn found(dir: &TempDir, name: &str) -> Result<Found, String> {
        follow(&resolve_in(&dir.0, name)?, 0, false)
    }

    #[test]
    fn a_modelfile_makes_a_model_of_another() {
        let dir = TempDir::new("made");
        dir.add("smol-Q4_0.gguf", 10);
        dir.add("smol-Q4_0.mmproj.gguf", 3);
        let write = |name: &str, text: &str| std::fs::write(dir.0.join(name), text).unwrap();
        write(
            "mario.modelfile",
            "FROM smol-Q4_0\nSYSTEM Mario.\nPARAMETER num_ctx 64",
        );
        write(
            "luigi.Modelfile",
            "FROM mario\nSYSTEM Luigi.\nADAPTER tuned.lora",
        );
        write("lost.modelfile", "FROM ./gone.gguf");
        write(".modelfile", "FROM smol-Q4_0");
        let listed = list(&dir.0);
        let listed: Vec<_> = listed
            .iter()
            .map(|one| (&one.name[..], one.bytes))
            .collect();
        assert_eq!(
            listed,
            [("lost", 0), ("luigi", 0), ("mario", 10), ("smol-Q4_0", 10)]
        );
        assert!(found(&dir, "luigi").unwrap_err().contains("is not there"));
        write("tuned.lora", "");
        let luigi = found(&dir, "LUIGI:latest").unwrap();
        let weights = dir.0.join("smol-Q4_0.gguf");
        assert_eq!(luigi.path, weights);
        let args = luigi.settle(&Args::default());
        assert_eq!(
            (args.get("system"), args.get("ctx")),
            (Some("Luigi."), Some("64"))
        );
        assert!(args.get("lora").unwrap().ends_with("tuned.lora"));
        // One may be a folder, as Hugging Face's PEFT makes it.
        let peft = dir.0.join("peft");
        std::fs::create_dir(&peft).unwrap();
        write("peach.modelfile", "FROM mario\nADAPTER ./peft");
        let error = found(&dir, "peach").unwrap_err();
        assert!(error.contains("without an adapter_config.json"), "{error}");
        std::fs::write(peft.join("adapter_config.json"), "{}").unwrap();
        let peach = found(&dir, "peach").unwrap().settle(&Args::default());
        assert!(peach.get("lora").unwrap().ends_with("peft"));
        std::fs::remove_file(dir.0.join("peach.modelfile")).unwrap();
        assert_eq!(
            parent(&dir.0, &dir.0.join("luigi.Modelfile")).as_deref(),
            Some("mario")
        );
        assert_eq!(parent(&dir.0, &weights), None);

        // What others are made of stays, and they take nothing along.
        let delete = |file: &str| delete(&dir.0, &dir.0.join(file));
        let error = delete("smol-Q4_0.gguf").unwrap_err();
        assert!(
            error.starts_with("luigi and mario are made of it"),
            "{error}"
        );
        let error = delete("mario.modelfile").unwrap_err();
        assert!(error.starts_with("luigi is made of it"), "{error}");
        delete("luigi.Modelfile").unwrap();
        delete("mario.modelfile").unwrap();
        assert!(weights.is_file() && dir.0.join("tuned.lora").is_file());
        delete("smol-Q4_0.gguf").unwrap();
        assert!(!dir.0.join("smol-Q4_0.mmproj.gguf").exists());

        write("a.modelfile", "FROM b");
        write("b.modelfile", "FROM a");
        assert!(found(&dir, "a").unwrap_err().contains("of each other"));
        write("zzqq.modelfile", "FROM zzqq");
        assert!(found(&dir, "zzqq").unwrap_err().contains("no model named"));
    }

    #[test]
    fn a_modelfile_may_be_about_the_model_with_its_name() {
        let dir = TempDir::new("settings");
        dir.add("smol.gguf", 10);
        dir.add("smol.mmproj.gguf", 3);
        std::fs::write(dir.0.join("smol.modelfile"), "FROM smol\nSYSTEM Hi").unwrap();
        let names =
            || -> Vec<String> { list(&dir.0).into_iter().map(|model| model.name).collect() };
        assert_eq!(names(), ["smol"]);
        let smol = resolve_in(&dir.0, "smol").unwrap();
        assert_eq!(smol, dir.0.join("smol.modelfile"));
        assert_eq!(found(&dir, "smol").unwrap().path, dir.0.join("smol.gguf"));
        assert_eq!(all_files(&dir.0, &smol).len(), 3);
        assert_eq!(parent(&dir.0, &smol), None);

        // A copy has the weights as well, and settings that are about it.
        let copied = copy(&dir.0, &smol, "other").unwrap();
        assert_eq!(read(&copied).unwrap().to_text(), "FROM other\nSYSTEM Hi\n");
        assert_eq!(all_files(&dir.0, &copied).len(), 3);
        delete(&dir.0, &smol).unwrap();
        assert_eq!(names(), ["other"]);
        assert_eq!(found(&dir, "other").unwrap().path, dir.0.join("other.gguf"));

        // One that is about another model hides that of its name, and goes without it.
        dir.add("base.gguf", 1);
        dir.add("shy.gguf", 1);
        std::fs::write(dir.0.join("shy.modelfile"), "FROM base").unwrap();
        let shy = resolve_in(&dir.0, "shy").unwrap();
        assert_eq!(all_files(&dir.0, &shy), std::slice::from_ref(&shy));
        delete(&dir.0, &shy).unwrap();
        assert_eq!(names(), ["base", "other", "shy"]);
    }

    #[test]
    fn a_modelfile_may_have_files_of_its_own() {
        let dir = TempDir::new("own");
        for file in ["x-00001-of-00002.gguf", "x-00002-of-00002.gguf"] {
            dir.add(file, 5);
        }
        for file in [
            "tuned.1.adapter.gguf",
            "tuned.2.adapter.gguf",
            "elsewhere.lora",
        ] {
            dir.add(file, 1);
        }
        let text = "FROM ./x-*.gguf\nADAPTER tuned.1.adapter.gguf\nADAPTER elsewhere.lora\n\
                    ADAPTER tuned.2.adapter.gguf\n";
        std::fs::write(dir.0.join("tuned.modelfile"), text).unwrap();
        let listed = list(&dir.0);
        let listed: Vec<_> = listed
            .iter()
            .map(|one| (&one.name[..], one.bytes))
            .collect();
        assert_eq!(listed, [("tuned", 10), ("x", 10)]);
        let tuned = resolve_in(&dir.0, "tuned").unwrap();
        assert_eq!(all_files(&dir.0, &tuned).len(), 3);
        let copied = copy(&dir.0, &tuned, "copy").unwrap();
        let made = read(&copied).unwrap();
        let expected = [
            "copy.1.adapter.gguf",
            "elsewhere.lora",
            "copy.2.adapter.gguf",
        ];
        assert_eq!(made.adapters, expected);
        delete(&dir.0, &tuned).unwrap();
        assert!(!dir.0.join("tuned.1.adapter.gguf").exists());
        assert!(dir.0.join("elsewhere.lora").exists());
        let copied = found(&dir, "copy").unwrap();
        assert_eq!(copied.settle(&Args::default()).all("lora").len(), 3);

        // What was made anew loses the files that it had before.
        let path = dir.0.join("copy.modelfile");
        let old = all_files(&dir.0, &path);
        let adapters = vec!["copy.2.adapter.gguf".to_string()];
        write(&dir.0, "copy", &Modelfile { adapters, ..made }).unwrap();
        delete_rest(&dir.0, old, &[], &path).unwrap();
        assert!(!dir.0.join("copy.1.adapter.gguf").exists());
        assert!(dir.0.join("copy.2.adapter.gguf").exists() && path.exists());

        dir.add("y.gguf", 1);
        std::fs::write(dir.0.join("two.modelfile"), "FROM x\nFROM y").unwrap();
        assert!(found(&dir, "two").unwrap_err().contains("two models"));
    }

    #[test]
    fn a_star_stands_for_anything() {
        for (pattern, name, fits) in [
            ("a-*.gguf", "a-00001-of-00002.gguf", true),
            ("a-*.gguf", "b-a-1.gguf", false),
            ("*", "x", true),
            ("a*b*c", "a-b-b-c", true),
            ("a*b*c", "a-c-b", false),
            ("a*a", "a", false),
            ("a.gguf", "a.gguf", true),
            ("a.gguf", "a.gguf.part", false),
        ] {
            assert_eq!(matches_pattern(pattern, name), fits, "{pattern} {name}");
        }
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
