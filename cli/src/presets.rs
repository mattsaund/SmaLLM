//! llama.cpp's file of presets, which has options for each model of a server.
//!
//! ```ini
//! ; for all models
//! [*]
//! ctx-size = 8192
//!
//! ; for one that is here, by its name or by where it comes from
//! [Qwen/Qwen3-0.6B-GGUF:Q8_0]
//! temp = 0.6
//!
//! ; a name for another one
//! [coder]
//! model = /models/Qwen3-Coder-30B-Q4_K_M.gguf
//! alias = fast, small
//! ```
//!
//! What is before the `=` is an option of the command line without its dashes, by our name
//! for it or llama.cpp's, or one of the variables that its server reads. Some have to do
//! with the list of models and are for such a file only, see [`Preset`].
//!
//! The command line goes before a model's own section, and that before the one for all.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use crate::args::{Args, Spec};
use crate::commands::pull;
use crate::models;
use crate::server::idle::Stay;

/// The name of the section for all models.
const ALL: &str = "*";

/// The options that are for a server as a whole. A section may have them, as llama.cpp
/// takes them there too, but they do nothing in it.
const OF_A_SERVER: [&str; 12] = [
    "host",
    "port",
    "api-key",
    "api-key-file",
    "manage",
    "models-dir",
    "models-max",
    "models-memory-margin",
    "models-preset",
    "no-models-autoload",
    "stall-limit",
    "check-weights",
];

/// What a section says of a model, with what the one for all adds to it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Preset {
    /// What the section is called.
    pub name: String,
    /// The model that it gives this name to, by its file, its name here or where it comes
    /// from. Without one, the section is on the model that its own name means.
    pub model: Option<String>,
    /// Other names for it, from `alias`.
    pub aliases: Vec<String>,
    /// How long it stays loaded when nobody uses it.
    pub stay: Option<Stay>,
    /// Whether it is loaded when the server starts, from `load-on-startup`.
    pub is_first: bool,
    /// Whether lists leave the model out that this one is, from `dedup-cache-models`.
    pub hides: bool,
    options: Vec<(&'static str, Option<String>)>,
}

impl Preset {
    /// The options of a server with these, where they do not say it themselves.
    pub fn settle(&self, args: &Args) -> Args {
        args.over(&self.options)
    }
}

/// What a file of presets says.
#[derive(Debug, PartialEq, Eq)]
struct Sections {
    all: Arc<Preset>,
    each: Vec<Arc<Preset>>,
}

/// A file of presets, which is read again when somebody asks for that.
pub struct Presets {
    path: PathBuf,
    specs: Vec<Spec>,
    sections: Mutex<Arc<Sections>>,
}

impl Presets {
    /// Reads the file at `path` for a command with the options `specs`.
    pub fn read(path: &Path, specs: Vec<Spec>) -> Result<Presets, String> {
        let sections = Mutex::new(Arc::new(read(path, &specs)?));
        Ok(Presets {
            path: path.to_path_buf(),
            specs,
            sections,
        })
    }

    /// Reads it again. When something is wrong with it, all stays as it was.
    pub fn read_again(&self) -> Result<(), String> {
        let new = Arc::new(read(&self.path, &self.specs)?);
        *self.sections.lock().unwrap_or_else(PoisonError::into_inner) = new;
        Ok(())
    }

    fn sections(&self) -> Arc<Sections> {
        let sections = self.sections.lock().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(&sections)
    }

    /// Finds the section on a model by its name and its file. A section may also be called
    /// like the place that a model in `folder` was downloaded from.
    pub fn finder(&self, folder: &Path) -> impl Fn(&str, &Path) -> Arc<Preset> {
        let sections = self.sections();
        let place = |preset: &Preset| {
            let is_place = preset.name.contains('/');
            is_place.then(|| pull::find(folder, &preset.name)).flatten()
        };
        let own = sections.each.iter().filter(|preset| preset.model.is_none());
        let own: Vec<(Arc<Preset>, Option<PathBuf>)> = own
            .map(|preset| (Arc::clone(preset), place(preset)))
            .collect();
        move |id, path| {
            let id = models::plain(id);
            let is_it = |(preset, place): &&(Arc<Preset>, Option<PathBuf>)| {
                models::plain(&preset.name) == id || place.as_deref() == Some(path)
            };
            let own = own.iter().find(is_it).map(|(preset, _)| preset);
            Arc::clone(own.unwrap_or(&sections.all))
        }
    }

    /// The names that it gives to models.
    pub fn names(&self) -> Vec<Arc<Preset>> {
        let sections = self.sections();
        let named = sections.each.iter().filter(|preset| preset.model.is_some());
        named.cloned().collect()
    }
}

fn read(path: &Path, specs: &[Spec]) -> Result<Sections, String> {
    let wrong = |error: String| format!("{}: {error}", path.display());
    let text = std::fs::read_to_string(path).map_err(|error| wrong(error.to_string()))?;
    parse(&text, specs).map_err(wrong)
}

/// Reads the text of such a file. Errors begin with the number of the line.
fn parse(text: &str, specs: &[Spec]) -> Result<Sections, String> {
    let mut sections: Vec<Preset> = Vec::new();
    let mut idle = Vec::new();
    for (number, line) in (1..).zip(text.lines()) {
        // A comment may be behind something, too.
        let line = line.split([';', '#']).next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let wrong = |error: String| format!("line {number}: {error}");
        if let Some(name) = line.strip_prefix('[') {
            let name = name.strip_suffix(']').map(str::trim);
            let name = name.filter(|name| !name.is_empty());
            let name = name.ok_or_else(|| wrong("a section begins like [name]".to_string()))?;
            // The last one of a name counts, as in llama.cpp.
            sections.retain(|other| other.name != name);
            sections.push(Preset {
                name: name.to_string(),
                ..Preset::default()
            });
            continue;
        }
        let (key, value) = line
            .split_once('=')
            .map(|(key, value)| (key.trim(), value.trim()))
            .ok_or_else(|| wrong(format!("'{line}' is no section and no 'option = value'")))?;
        if key == "version" {
            continue;
        }
        let Some(own) = sections.last_mut() else {
            let message = format!("{key} is in no section. [*] is the one for all models");
            return Err(wrong(message));
        };
        own.add(key, value, specs, &mut idle).map_err(wrong)?;
    }
    if !idle.is_empty() {
        idle.dedup();
        let idle = idle.join(", ");
        eprintln!("smallm: options in the file of presets that do nothing there: {idle}");
    }
    let is_all = |preset: &Preset| preset.name == ALL;
    let all = sections.iter().find(|preset| is_all(preset)).cloned();
    let all = all.unwrap_or_default();
    if all.model.is_some() || !all.aliases.is_empty() {
        return Err("a model and its names need a section of their own, not [*]".to_string());
    }
    sections.retain(|preset| !is_all(preset));
    let each = sections.into_iter().map(|own| Arc::new(own.over(&all)));
    Ok(Sections {
        each: each.collect(),
        all: Arc::new(all),
    })
}

/// Whether a value stands for yes, as llama.cpp reads it.
fn is_yes(value: &str) -> Result<bool, String> {
    match value {
        "1" | "on" | "true" | "enabled" => Ok(true),
        "0" | "off" | "false" | "disabled" => Ok(false),
        _ => Err(format!("this is true or false, not '{value}'")),
    }
}

impl Preset {
    /// Takes a line of the section.
    fn add(
        &mut self,
        key: &str,
        value: &str,
        specs: &[Spec],
        idle: &mut Vec<String>,
    ) -> Result<(), String> {
        let of_key = |error: String| format!("{key}: {error}");
        match key {
            "load-on-startup" => self.is_first = is_yes(value).map_err(of_key)?,
            "dedup-cache-models" => self.hides = is_yes(value).map_err(of_key)?,
            // Nothing that answers is ever broken off here.
            "stop-timeout" => {}
            _ => {
                let said = Args::of_setting(key, value, specs, idle).map_err(of_key)?;
                if let Some(model) = said.positional(0) {
                    self.model = Some(model.to_string());
                }
                for (long, value) in said.options() {
                    match (*long, value) {
                        ("alias", Some(names)) => {
                            let names = names.split(',').map(str::trim);
                            let names = names.filter(|name| !name.is_empty());
                            self.aliases = names.map(str::to_string).collect();
                        }
                        ("unload-after", Some(time)) => {
                            let stay = Stay::parse(time);
                            let message = || of_key(format!("'{time}' is no time, such as 10m"));
                            self.stay = Some(stay.ok_or_else(message)?);
                        }
                        (long, _) if OF_A_SERVER.contains(&long) => idle.push(key.to_string()),
                        (long, value) => {
                            // Later ones go before earlier ones, but for those that add up.
                            self.options.push((long, value.clone()));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The same with what the section for all has and this one does not.
    fn over(mut self, all: &Preset) -> Preset {
        let has = |options: &[(&'static str, Option<String>)], long: &str| {
            options.iter().any(|(own, _)| *own == long)
        };
        let new = all.options.iter();
        let new = new.filter(|(long, _)| !has(&self.options, long));
        let new: Vec<(&'static str, Option<String>)> = new.cloned().collect();
        self.options.extend(new);
        self.stay = self.stay.or(all.stay);
        self.is_first |= all.is_first;
        self.hides |= all.hides;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::{switch, value};

    fn specs() -> Vec<Spec> {
        vec![
            value("ctx", Some('c'), ""),
            value("gpu-layers", None, ""),
            value("temp", None, ""),
            value("stop", None, ""),
            value("alias", Some('a'), ""),
            value("unload-after", None, ""),
            value("port", Some('p'), ""),
            value("max-tokens", Some('n'), ""),
            value("mmproj", None, ""),
            switch("no-mmproj", None, ""),
            switch("ignore-eos", None, ""),
        ]
    }

    /// The options of a section, as text.
    fn options(preset: &Preset) -> String {
        let options = preset.options.iter();
        let options = options.map(|(long, value)| match value {
            Some(value) => format!("{long}={value}"),
            None => long.to_string(),
        });
        options.collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn a_file_of_llama_cpp_is_read() {
        // The example of its README, and more that its parser takes.
        let text = "version = 1\r\n\
            \n\
            ; global\n\
            [*]\n\
            c = 8192\n\
            n-gpu-layers = 8   ; behind a value\n\
            jinja = true\n\
            sleep-idle-seconds = 600\n\
            [ggml-org/MY-MODEL-GGUF:Q8_0]  # another one\n\
            n-gpu-layers = 123\n\
            c=4096\n\
            ignore-eos = on\n\
            no-mmproj = false\n\
            LLAMA_ARG_CACHE_RAM = 0\n\
            port = 1234\n\
            load-on-startup = true\n\
            stop-timeout = 5\n\
            [ custom_model ]\n\
            hf = Qwen/Qwen3-0.6B-GGUF:Q8_0\n\
            alias = fast, small ,\n\
            unload-after = 0\n\
            ngl = all\n\
            dedup-cache-models = 1\n\
            chat-template-kwargs = {}";
        let text = text.replace("chat-template-kwargs = {}", "stop = a b");
        let sections = parse(&text, &specs()).unwrap();
        assert_eq!(options(&sections.all), "ctx=8192 gpu-layers=8");
        let [model, custom] = &sections.each[..] else {
            panic!("{sections:?}");
        };
        assert_eq!(model.name, "ggml-org/MY-MODEL-GGUF:Q8_0");
        assert_eq!(options(model), "gpu-layers=123 ctx=4096 ignore-eos");
        assert!(model.is_first && !model.hides && model.model.is_none());
        assert_eq!(model.stay, Stay::parse("600"));
        assert_eq!(custom.name, "custom_model");
        assert_eq!(
            custom.model.as_deref(),
            Some("hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0")
        );
        assert_eq!(custom.aliases, ["fast", "small"]);
        assert_eq!(
            options(custom),
            format!("gpu-layers={} stop=a b ctx=8192", usize::MAX)
        );
        assert_eq!(custom.stay, Some(Stay::NOT));
        assert!(custom.hides && !custom.is_first);
    }

    #[test]
    fn mistakes_have_their_line() {
        for (text, line, what) in [
            ("c = 1", 1, "in no section"),
            ("[a]\n\nfoo = 1", 3, "foo: there is no such option"),
            ("[a]\nc", 2, "'c' is no section"),
            ("[a\nc = 1", 1, "a section begins like"),
            ("[]", 1, "a section begins like"),
            ("[a]\nignore-eos = maybe", 2, "1 or 0"),
            ("[a]\nload-on-startup = maybe", 2, "true or false"),
            ("[a]\nunload-after = soon", 2, "no time"),
            // These are options of llama.cpp that have no counterpart.
            ("[a]\noverride-tensor = x", 2, "no such option"),
        ] {
            let error = parse(text, &specs()).unwrap_err();
            assert!(
                error.starts_with(&format!("line {line}: ")),
                "{text}: {error}"
            );
            assert!(error.contains(what), "{text}: {error}");
        }
        assert!(parse("[*]\nmodel = a.gguf", &specs()).is_err());
        assert!(parse("; nothing\n", &specs()).unwrap().each.is_empty());
    }

    #[test]
    fn the_command_line_goes_before_a_section_and_that_before_the_one_for_all() {
        let text = "[*]\ntemp = 1\nc = 1\nn = 1\nstop = x\n[a]\nc = 2\nn = 2\nno-mmproj = 1";
        let sections = parse(text, &specs()).unwrap();
        let words = ["m", "--stop", "y", "--stop", "z", "-n", "3"].map(str::to_string);
        let args = Args::parse(words.into_iter(), &specs()).unwrap();
        // What a Modelfile or the settings file says comes last.
        let args = args.with(vec![("temp", "0".to_string()), ("mmproj", "e".to_string())]);
        let own = sections.each[0].settle(&args);
        assert_eq!(
            (own.get("max-tokens"), own.get("ctx")),
            (Some("3"), Some("2"))
        );
        assert_eq!((own.get("temp"), own.get("mmproj")), (Some("1"), Some("e")));
        assert_eq!(own.all("stop"), ["y", "z"]);
        assert!(own.has("no-mmproj") && own.given("ctx") && !own.given("mmproj"));
        assert_eq!(sections.all.settle(&args).get("ctx"), Some("1"));
    }

    #[test]
    fn a_section_is_found_by_a_name_or_a_place() {
        let files = ["Qwen3-0.6B-Q4_K_M.gguf", "b.gguf", "c.gguf"];
        let folder = crate::server::testing::folder("presets", &files);
        std::fs::write(folder.join("places.txt"), "hf.co/some/one:Q4_0\tb.gguf\n").unwrap();
        let path = folder.join("presets.ini");
        let text = "[qwen/qwen3-0.6b-gguf:q4_k_m]\n[some/one:Q4_0]\n[C]\n[d]\nm = c\n[none]\n";
        std::fs::write(&path, text).unwrap();
        let presets = Presets::read(&path, specs()).unwrap();
        let name_of = |id: &str| {
            let find = presets.finder(&folder);
            find(id, &folder.join(format!("{id}.gguf"))).name.clone()
        };
        assert_eq!(name_of("Qwen3-0.6B-Q4_K_M"), "qwen/qwen3-0.6b-gguf:q4_k_m");
        assert_eq!(
            (name_of("b"), name_of("c"), name_of("e")),
            ("some/one:Q4_0".into(), "C".into(), "".into())
        );
        let names = presets.names();
        assert_eq!((names.len(), &names[0].name[..]), (1, "d"));
        // A file with a mistake changes nothing.
        std::fs::write(&path, "[b]\nfoo = 1").unwrap();
        let error = presets.read_again().unwrap_err();
        assert!(error.contains("presets.ini: line 2: foo"), "{error}");
        assert_eq!(presets.names().len(), 1);
        std::fs::write(&path, "[b]").unwrap();
        assert_eq!(presets.read_again(), Ok(()));
        assert_eq!((name_of("b"), presets.names().len()), ("b".into(), 0));
        std::fs::remove_dir_all(&folder).unwrap();
        assert!(Presets::read(&path, specs()).is_err());
    }
}
