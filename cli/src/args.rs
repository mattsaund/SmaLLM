//! Command line argument parsing.
//!
//! Each command declares the options it accepts as a list of [`Spec`]s.
//! Anything else on the command line is an error, so a mistyped option is
//! reported instead of ignored.

use std::str::FromStr;

use crate::names::{self, Here, Variable};

/// One option a command accepts.
pub struct Spec {
    /// The long name, used as `--name`.
    pub long: &'static str,
    /// An optional one-letter name, used as `-n`.
    pub short: Option<char>,
    /// True when the option is followed by a value.
    pub takes_value: bool,
    /// One line for the help text.
    pub help: &'static str,
}

impl Spec {
    /// Whether `name` means this option, as it is typed, with its dashes.
    fn is_called(&self, name: &str) -> bool {
        match name.strip_prefix("--") {
            Some(long) => self.long == long,
            None => {
                let mut letters = name[1..].chars();
                letters.next() == self.short && letters.next().is_none()
            }
        }
    }
}

/// What `name` means to a command with the options `specs`: one of them, or what llama.cpp
/// has by that name.
fn find(name: &str, specs: &[Spec]) -> Option<Here> {
    let is_ours = |long: &str| specs.iter().any(|spec| spec.long == long);
    match specs.iter().find(|spec| spec.is_called(name)) {
        Some(spec) if spec.takes_value => Some(Here::Value(spec.long, names::same)),
        Some(spec) => Some(Here::Switch(spec.long)),
        None => names::here(name).filter(|here| here.option().is_none_or(is_ours)),
    }
}

/// Shorthand for an option that takes a value.
pub const fn value(long: &'static str, short: Option<char>, help: &'static str) -> Spec {
    Spec {
        long,
        short,
        takes_value: true,
        help,
    }
}

/// Shorthand for an on/off option.
pub const fn switch(long: &'static str, short: Option<char>, help: &'static str) -> Spec {
    Spec {
        long,
        short,
        takes_value: false,
        help,
    }
}

/// The parsed arguments of one command.
#[derive(Clone, Debug, Default)]
pub struct Args {
    positional: Vec<String>,
    options: Vec<(&'static str, Option<String>)>,
    /// The options that the settings file or a Modelfile filled in.
    from_settings: Vec<&'static str>,
}

impl Args {
    /// Parses `raw` against the options in `specs`, which may also have the names that
    /// llama.cpp has for them.
    pub fn parse(raw: impl Iterator<Item = String>, specs: &[Spec]) -> Result<Args, String> {
        Args::parse_with(raw, specs, Vec::new())
    }

    /// The same with the variables of the environment that llama.cpp's server reads. The
    /// command line goes before them, and they go before the settings file.
    pub fn parse_with(
        raw: impl Iterator<Item = String>,
        specs: &[Spec],
        variables: Vec<Variable>,
    ) -> Result<Args, String> {
        let mut args = Args::default();
        let mut idle = Vec::new();
        for Variable {
            name,
            option,
            value,
        } in variables
        {
            let said = Args::set(option, value, specs, &mut idle);
            let said = said.map_err(|error| format!("{name}: {error}"))?;
            args.options.extend(said.options);
            if args.positional.is_empty() {
                args.positional = said.positional;
            }
        }
        let given = Args::read(raw, specs, &mut idle)?;
        args.options.extend(given.options);
        if !given.positional.is_empty() {
            args.positional = given.positional;
        }
        if !idle.is_empty() {
            eprintln!(
                "smallm: options of llama.cpp that do nothing here: {}",
                idle.join(", ")
            );
        }
        // Settings from the settings file fill in options not given here.
        if let Some(settings) = crate::config::get() {
            for spec in specs.iter().filter(|spec| spec.takes_value) {
                if let (false, Some(value)) = (args.has(spec.long), settings.value(spec.long)) {
                    args.options.push((spec.long, Some(value.to_string())));
                    args.from_settings.push(spec.long);
                }
            }
        }
        Ok(args)
    }

    /// What `option` is with this value, where the value also says whether an on/off option
    /// is on.
    fn set(
        option: String,
        value: String,
        specs: &[Spec],
        idle: &mut Vec<String>,
    ) -> Result<Args, String> {
        let words = match find(&option, specs) {
            Some(here) if here.takes_value(Some(&value)) => vec![option, value],
            found => names::switched(&option, &value, found.is_some())?,
        };
        Args::read(words.into_iter(), specs, idle)
    }

    /// Reads a line of a file, which has an option without its dashes or one of llama.cpp's
    /// variables, and its value.
    pub fn of_setting(
        key: &str,
        value: &str,
        specs: &[Spec],
        idle: &mut Vec<String>,
    ) -> Result<Args, String> {
        let variable = [(key.to_string(), value.to_string())].into_iter();
        if let Some(Variable { option, value, .. }) = names::variables(variable).pop() {
            return Args::set(option, value, specs, idle);
        }
        let mut names = [format!("--{key}"), format!("-{key}")].into_iter();
        let option = names.find(|name| find(name, specs).is_some());
        let option = option.ok_or("there is no such option here")?;
        let value = value.to_string();
        // What is not off is on, if that is an option too. Otherwise all is as usual.
        if let (true, Some(rest)) = (names::is_no(&value), option.strip_prefix("--no-")) {
            let (opposite, on) = (format!("--{rest}"), "1".to_string());
            return match find(&opposite, specs) {
                Some(here) if !here.takes_value(Some(&on)) => Args::set(opposite, on, specs, idle),
                _ => Ok(Args::default()),
            };
        }
        Args::set(option, value, specs, idle)
    }

    /// Reads the words of a command line, or of a part of one. The options that do nothing
    /// here go to `idle`.
    fn read(
        raw: impl Iterator<Item = String>,
        specs: &[Spec],
        idle: &mut Vec<String>,
    ) -> Result<Args, String> {
        let mut args = Args::default();
        let mut raw = raw.peekable();
        let mut options_ended = false;
        // What `-ub` says goes before what `-b` says, whichever comes first.
        let mut together = None;
        while let Some(arg) = raw.next() {
            if options_ended || arg == "-" || !arg.starts_with('-') {
                args.positional.push(arg);
                continue;
            }
            if arg == "--" {
                options_ended = true;
                continue;
            }
            // `--name=value` carries its value inline.
            let (name, inline) = match arg.split_once('=') {
                Some((name, value)) if arg.starts_with("--") => (name, Some(value.to_string())),
                _ => (arg.as_str(), None),
            };
            let here = find(name, specs).ok_or_else(|| format!("unknown option '{name}'"))?;
            let value = match (here.takes_value(raw.peek().map(String::as_str)), inline) {
                (true, Some(value)) => value,
                (true, None) => raw
                    .next()
                    .ok_or_else(|| format!("option '{name}' needs a value"))?,
                (false, None) => String::new(),
                (false, Some(value)) if here.is_nothing() => value,
                (false, Some(_)) => return Err(format!("option '{name}' does not take a value")),
            };
            match here {
                Here::Value(long, read) => {
                    let value = read(&value);
                    if names::is_micro_batch(name) {
                        together.clone_from(&value);
                    }
                    args.options.push((long, value));
                }
                Here::Switch(long) => args.options.push((long, None)),
                Here::Set(long, value) => args.options.push((long, Some(value.to_string()))),
                Here::Model(read) => {
                    if let Some(model) = read(&value) {
                        args.positional.insert(0, model);
                    }
                }
                Here::Only(values) if !values.contains(&&value[..]) => {
                    let values = values.join(" or ");
                    return Err(format!("option '{name}' is {values} here, not '{value}'"));
                }
                Here::Usual(_) | Here::Only(_) => {}
                Here::Idle(_) => idle.push(name.to_string()),
            }
        }
        if let Some(value) = together {
            args.options.push(("batch", Some(value)));
        }
        Ok(args)
    }

    /// The same with more `options`, each where the command line does not have it. They go
    /// before what the settings file says.
    pub fn with(&self, options: Vec<(&'static str, String)>) -> Args {
        let mut args = self.clone();
        let new = options.into_iter().filter(|(long, _)| !self.given(long));
        let new: Vec<(&'static str, String)> = new.collect();
        args.options
            .retain(|(long, _)| new.iter().all(|(other, _)| other != long));
        for (long, value) in new {
            args.options.push((long, Some(value)));
            args.from_settings.push(long);
        }
        args
    }

    /// The same with `options` of a file that is about this alone. They count as given, but
    /// what the command line has goes before them.
    pub fn over(&self, options: &[(&'static str, Option<String>)]) -> Args {
        let mut args = self.clone();
        let new = options.iter().filter(|(long, _)| !self.given(long));
        let new: Vec<(&'static str, Option<String>)> = new.cloned().collect();
        let is_new = |long: &&'static str| new.iter().any(|(other, _)| other == long);
        args.options.retain(|(long, _)| !is_new(long));
        args.from_settings.retain(|long| !is_new(long));
        args.options.extend(new);
        args
    }

    /// Every option in the order they were given.
    pub fn options(&self) -> &[(&'static str, Option<String>)] {
        &self.options
    }

    /// True when `long` was given on the command line, rather than filled
    /// in from the settings file or by a Modelfile.
    pub fn given(&self, long: &str) -> bool {
        self.has(long) && !self.from_settings.contains(&long)
    }

    /// The positional argument at `index`.
    pub fn positional(&self, index: usize) -> Option<&str> {
        self.positional.get(index).map(String::as_str)
    }

    /// Every positional argument from `index` on.
    pub fn rest(&self, index: usize) -> &[String] {
        self.positional.get(index..).unwrap_or_default()
    }

    /// True when the on/off option `long` was given.
    pub fn has(&self, long: &str) -> bool {
        self.options.iter().any(|(name, _)| *name == long)
    }

    /// The value of option `long`. The last one wins when it is repeated.
    pub fn get(&self, long: &str) -> Option<&str> {
        self.options
            .iter()
            .rev()
            .find(|(name, _)| *name == long)
            .and_then(|(_, value)| value.as_deref())
    }

    /// Every value of a repeatable option, in order.
    pub fn all(&self, long: &str) -> Vec<String> {
        self.options
            .iter()
            .filter(|(name, _)| *name == long)
            .filter_map(|(_, value)| value.clone())
            .collect()
    }

    /// The name and the value of every option that is set, in the order of their
    /// names. Those in `except` are left out, and so is one with the value that it
    /// has anyway: a settings file may say that of many.
    pub fn settings(&self, except: &[&str]) -> Vec<(&'static str, &str)> {
        let all = self.options.iter();
        let all = all.map(|(name, value)| (*name, value.as_deref().unwrap_or("")));
        let counts = |&(name, value): &(&'static str, &str)| {
            !except.contains(&name) && !crate::config::is_default(name, value)
        };
        let mut settings: Vec<(&'static str, &str)> = all.filter(counts).collect();
        // One that is there twice keeps its order.
        settings.sort_by_key(|&(name, _)| name);
        settings
    }

    /// Those of them that are not from the command line.
    pub fn settings_of_files(&self, except: &[&str]) -> Vec<(&'static str, &str)> {
        let mut settings = self.settings(except);
        settings.retain(|(name, _)| self.from_settings.contains(name));
        settings
    }

    /// The value of option `long`, a number of something. Below zero stands for none, as in
    /// llama.cpp, where that is no limit, a random number or what the program finds best.
    pub fn count<T: FromStr>(&self, long: &str) -> Result<Option<T>, String> {
        let is_none = |text: &str| text.parse::<i64>().is_ok_and(|number| number < 0);
        match self.get(long) {
            Some(text) if is_none(text) => Ok(None),
            _ => self.number(long),
        }
    }

    /// The value of option `long`, parsed as a number.
    pub fn number<T: FromStr>(&self, long: &str) -> Result<Option<T>, String> {
        match self.get(long) {
            None => Ok(None),
            Some(text) => text
                .parse()
                .map(Some)
                .map_err(|_| format!("option '--{long}': '{text}' is not a valid number")),
        }
    }
}

/// Formats the options of a command for its help text.
pub fn describe(specs: &[Spec]) -> String {
    let mut out = String::new();
    for spec in specs {
        let short = spec
            .short
            .map_or("    ".to_string(), |letter| format!("-{letter}, "));
        let name = if spec.takes_value {
            format!("--{} <value>", spec.long)
        } else {
            format!("--{}", spec.long)
        };
        out.push_str(&format!("  {short}{name:<26} {}\n", spec.help));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPECS: [Spec; 3] = [
        value("threads", Some('t'), "threads"),
        value("stop", None, "stop string"),
        switch("verbose", Some('v'), "more output"),
    ];

    fn parse(words: &[&str]) -> Result<Args, String> {
        Args::parse(words.iter().map(|word| word.to_string()), &SPECS)
    }

    #[test]
    fn settings_are_what_was_set_to_something_else() {
        let args = parse(&[
            "model",
            "--stop",
            "b",
            "-v",
            "--threads",
            "3",
            "--stop",
            "a",
        ])
        .unwrap();
        let more = [("typical", "1.0"), ("temp", "0.3"), ("cache-type", "f16")];
        let more = more.map(|(long, value)| (long, value.to_string())).to_vec();
        let args = args.with(more);
        let all = [
            ("stop", "b"),
            ("stop", "a"),
            ("temp", "0.3"),
            ("verbose", ""),
        ];
        assert_eq!(args.settings(&["threads"]), all);
        assert_eq!(args.settings_of_files(&["threads"]), all[2..3]);
    }

    #[test]
    fn a_modelfile_fills_in_what_is_not_given() {
        let args = parse(&["model", "--stop", "END"]).unwrap();
        let more = [("stop", "a"), ("threads", "2"), ("system", "Be brief.")];
        let more = more.map(|(long, value)| (long, value.to_string())).to_vec();
        let both = args.with(more.clone());
        assert_eq!(both.all("stop"), ["END"]);
        assert_eq!(
            (both.get("threads"), both.given("threads")),
            (Some("2"), false)
        );
        assert_eq!(both.get("system"), Some("Be brief."));
        // Another one goes before that.
        let both = both.with(vec![("threads", "3".to_string())]);
        assert_eq!(both.all("threads"), ["3"]);
        let both = parse(&["model"]).unwrap().with(more);
        assert_eq!(
            (both.all("stop").len(), both.positional(0)),
            (1, Some("model"))
        );
    }

    #[test]
    fn options_and_positionals_mix_freely() {
        let args = parse(&[
            "model.gguf",
            "-t",
            "4",
            "hello world",
            "--verbose",
            "--stop=END",
        ])
        .unwrap();
        assert_eq!(args.positional(0), Some("model.gguf"));
        assert_eq!(args.positional(1), Some("hello world"));
        assert_eq!(args.positional(2), None);
        assert_eq!(args.number::<usize>("threads"), Ok(Some(4)));
        assert!(args.has("verbose"));
        assert_eq!(args.get("stop"), Some("END"));
        assert_eq!(args.rest(1), ["hello world"]);
        assert!(args.rest(5).is_empty());
    }

    #[test]
    fn repeated_options_keep_every_value() {
        let args = parse(&["--stop", "a", "--stop", "b", "-t", "1", "-t", "2"]).unwrap();
        assert_eq!(args.all("stop"), ["a", "b"]);
        assert_eq!(args.get("threads"), Some("2"));
    }

    #[test]
    fn a_double_dash_ends_the_options() {
        let args = parse(&["--", "-t", "--verbose"]).unwrap();
        assert_eq!(args.rest(0), ["-t", "--verbose"]);
        assert!(!args.has("verbose"));
        // A lone dash is a positional, by convention standard input.
        assert_eq!(parse(&["-"]).unwrap().positional(0), Some("-"));
    }

    #[test]
    fn mistakes_are_reported() {
        assert!(parse(&["--nope"]).unwrap_err().contains("--nope"));
        assert!(parse(&["-x"]).is_err());
        assert!(parse(&["-tv"]).is_err());
        assert!(parse(&["--threads"]).unwrap_err().contains("needs a value"));
        assert!(parse(&["--verbose=yes"]).is_err());
        assert!(
            parse(&["-t", "many"])
                .unwrap()
                .number::<usize>("threads")
                .is_err()
        );
        assert_eq!(parse(&[]).unwrap().number::<usize>("threads"), Ok(None));
    }

    /// The options of a server, as far as the test below needs them.
    const SERVE: [Spec; 8] = [
        value("ctx", Some('c'), ""),
        value("batch", Some('b'), ""),
        value("gpu-layers", None, ""),
        value("cache-type", None, ""),
        value("parallel", None, ""),
        value("port", Some('p'), ""),
        value("overflow", None, ""),
        value("threads", Some('t'), ""),
    ];

    #[test]
    fn a_command_of_llama_server_works_as_it_is() {
        let serve = |command: &str| {
            let words = command.split_whitespace().map(str::to_string);
            Args::parse(words, &SERVE)
        };
        let args = serve(
            "-m models/a.gguf --ctx-size 8192 -ub 256 -b 2048 -ngl all -ctk q8_0 -np 2 -fa --port \
             80 --jinja --metrics --no-mmap --cache-reuse 256 --no-context-shift -fa on -t -1",
        )
        .unwrap();
        assert_eq!(args.rest(0), ["models/a.gguf"]);
        assert_eq!(args.number::<usize>("ctx"), Ok(Some(8192)));
        assert_eq!(args.number::<usize>("batch"), Ok(Some(256)));
        assert_eq!(args.number::<usize>("gpu-layers"), Ok(Some(usize::MAX)));
        assert_eq!(args.get("cache-type"), Some("q8"));
        assert_eq!(args.count::<usize>("parallel"), Ok(Some(2)));
        assert_eq!(args.number::<u16>("port"), Ok(Some(80)));
        assert_eq!(args.get("overflow"), Some("stop"));
        assert_eq!(args.count::<usize>("threads"), Ok(None));
        // One that is as it would be without the option goes before the settings file.
        let args = serve("-ngl auto").unwrap();
        assert!(args.has("gpu-layers") && args.get("gpu-layers").is_none());
        // What this command has no option for, and what nothing here does.
        assert!(serve("--temperature 0.5").is_err());
        assert!(serve("--rope-scaling yarn").is_err());
        assert!(serve("--reasoning-format auto").is_ok());
        assert!(serve("--reasoning-format none").is_err());
        // The model comes first, wherever it is named.
        let run = Args::parse(["hello", "-m", "a"].map(str::to_string).into_iter(), &[]).unwrap();
        assert_eq!(run.rest(0), ["a", "hello"]);
    }

    #[test]
    fn variables_of_llama_server_go_behind_the_command_line() {
        let serve = |command: &str, variables: &[(&str, &str)]| {
            let words = command.split_whitespace().map(str::to_string);
            let variables = variables
                .iter()
                .map(|(name, value)| (name.to_string(), value.to_string()));
            Args::parse_with(words, &SERVE, names::variables(variables))
        };
        // The example of llama.cpp's own documentation, and a few more.
        let variables = [
            ("PATH", "/bin"),
            ("LLAMA_ARG_MODEL", "/models/a.gguf"),
            ("LLAMA_ARG_CTX_SIZE", "4096"),
            ("LLAMA_ARG_N_PARALLEL", "2"),
            ("LLAMA_ARG_ENDPOINT_METRICS", "1"),
            ("LLAMA_ARG_PORT", "8000"),
            ("LLAMA_ARG_UBATCH", "128"),
            ("LLAMA_ARG_BATCH", "2048"),
            ("LLAMA_ARG_CONTEXT_SHIFT", "off"),
            ("LLAMA_ARG_NO_MMAP", "1"),
            ("LLAMA_ARG_FLASH_ATTN", "auto"),
        ];
        let args = serve("", &variables).unwrap();
        assert_eq!(args.rest(0), ["/models/a.gguf"]);
        assert_eq!(args.get("ctx"), Some("4096"));
        assert_eq!(args.get("parallel"), Some("2"));
        assert_eq!(args.get("port"), Some("8000"));
        assert_eq!(args.get("batch"), Some("128"));
        assert_eq!(args.get("overflow"), Some("stop"));
        let args = serve("b.gguf -c 512", &variables).unwrap();
        assert_eq!(args.rest(0), ["b.gguf"]);
        assert_eq!(args.get("ctx"), Some("512"));
        let place = [("LLAMA_ARG_MODEL", "/a.gguf"), ("LLAMA_ARG_HF_REPO", "a/b")];
        assert_eq!(serve("", &place).unwrap().rest(0), ["hf.co/a/b"]);
        // A switch that is off, and mistakes, which name the variable.
        let one = |name: &str, value: &str| serve("a.gguf", &[(name, value)]);
        assert!(one("LLAMA_ARG_ENDPOINT_METRICS", "0").is_ok());
        assert!(one("LLAMA_ARG_ENDPOINT_METRICS", "maybe").is_err());
        assert!(one("LLAMA_ARG_CONTEXT_SHIFT", "2").is_err());
        assert!(!one("LLAMA_ARG_CONTEXT_SHIFT", "").unwrap().has("overflow"));
        let error = one("LLAMA_ARG_ROPE_SCALING_TYPE", "yarn").unwrap_err();
        assert!(error.contains("LLAMA_ARG_ROPE_SCALING_TYPE"), "{error}");
        // These would change what the server does.
        assert!(one("LLAMA_ARG_CACHE_PROMPT", "0").is_err());
        assert!(one("LLAMA_ARG_CACHE_PROMPT", "1").is_ok());
        assert!(one("LLAMA_ARG_SSL_KEY_FILE", "key.pem").is_err());
    }

    #[test]
    fn help_lists_every_option() {
        let text = describe(&SPECS);
        assert!(text.contains("-t, --threads <value>"));
        assert!(text.contains("    --stop <value>"));
        assert!(text.contains("-v, --verbose"));
    }
}
