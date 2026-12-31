//! `smallm quantize`: writes a model with fewer bits for each weight.
//!
//! It takes what llama.cpp's `llama-quantize` takes, in the same order, so that a
//! script needs another name and nothing else.

use std::path::{Path, PathBuf};
use std::time::Instant;

use smallm::files;
use smallm::gguf::{Gguf, Part};
use smallm::quantize::{Change, Importance, Mix, NamePattern, Options, Plan, Setting};
use smallm::tensor::{TensorType, type_name};
use smallm::threads::{self, ThreadPool};

use crate::args::{self, Args, Spec, switch, value};
use crate::models::{self, human_bytes};
use crate::screen::Screen;
use crate::term;

const USAGE: &str = "smallm quantize [options] <model> [new.gguf] <type> [threads]";

const SPECS: [Spec; 18] = [
    value(
        "threads",
        Some('t'),
        "Threads to work with (default: every core)",
    ),
    value(
        "cpus",
        None,
        "Run on these CPUs only, such as 6-7 or 0,2,4-5. Linux and Android (default: all)",
    ),
    switch(
        "dry-run",
        None,
        "Show what every tensor would get and how large the file would be, and write nothing",
    ),
    switch(
        "verbose",
        Some('v'),
        "Show every tensor, and how far its new weights are from the old ones",
    ),
    value(
        "imatrix",
        None,
        "An importance matrix, a file of 'smallm imatrix' or llama-imatrix that says which \
         weights matter most",
    ),
    value(
        "include-weights",
        None,
        "Use it for tensors with this in their names, and for no others. May be given again",
    ),
    value(
        "exclude-weights",
        None,
        "Do not use it for tensors with this in their names. May be given again",
    ),
    switch(
        "allow-requantize",
        None,
        "Round weights a second time that have few bits already. That costs more than doing it once",
    ),
    switch(
        "keep-split",
        None,
        "Write a model that comes in several files as several files again. Otherwise it becomes one",
    ),
    switch(
        "pure",
        None,
        "Give all matrices the same type, also those that matter more than others",
    ),
    switch(
        "leave-output-tensor",
        None,
        "Leave the matrix that scores the tokens as it is",
    ),
    value(
        "output-tensor-type",
        None,
        "The type of the matrix that scores the tokens",
    ),
    value(
        "token-embedding-type",
        None,
        "The type of the table of tokens",
    ),
    value(
        "tensor-type",
        None,
        "The type of tensors by their names, as name=type. The name is a regular expression, \
         and the first one that fits counts. May be given again",
    ),
    value(
        "tensor-type-file",
        None,
        "A file with more of these, between blanks or in lines",
    ),
    value(
        "prune-layers",
        None,
        "Layers to leave out, by their numbers, such as 10,11",
    ),
    value(
        "override-kv",
        None,
        "Metadata for the new file: key=int:1, key=float:0.5, key=bool:true or key=str:text. \
         May be given again",
    ),
    value(
        "max-buffer-size",
        None,
        "Without effect. llama-quantize has it, and this keeps 24 MB in memory at most",
    ),
];

/// The types in the help, and what they are good for.
const TYPES: [(&str, &str); 9] = [
    ("F32, F16, BF16", "32 or 16 bits, as models are trained"),
    ("Q8_0", "8.5 bits. Next to nothing is lost"),
    ("Q6_K", "6.6 bits"),
    ("Q5_K_M, Q5_K_S, Q5_1, Q5_0", "5.5 to 6 bits"),
    (
        "Q4_K_M, Q4_K_S, Q4_1, Q4_0, IQ4_NL, IQ4_XS",
        "4.3 to 5 bits. Q4_K_M is the usual choice",
    ),
    (
        "Q3_K_L, Q3_K_M, Q3_K_S, IQ3_M, IQ3_S, IQ3_XS, IQ3_XXS",
        "3.1 to 3.4 bits. The last two need an importance matrix",
    ),
    (
        "Q2_K, Q2_K_S, IQ2_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S",
        "1.6 to 2.6 bits. All but Q2_K need an importance matrix",
    ),
    (
        "Q2_0, Q1_0, TQ2_0, TQ1_0, PTQ1_0, MXFP4_MOE",
        "For models that were trained with these",
    ),
    (
        "COPY",
        "Every tensor as it is. A model in several files becomes one",
    ),
];

pub fn help() -> String {
    let rows = TYPES.iter().map(|(names, what)| {
        // Long lists have what they are good for on a line of its own.
        let gap = match names.len() {
            0..=28 => format!("{names:<28}  "),
            _ => format!("{names}\n  {:<28}  ", ""),
        };
        format!("  {gap}{what}\n")
    });
    format!(
        "Usage: {USAGE}\n\n\
         Writes a model with fewer bits for each weight, which makes it smaller and\n\
         faster. It should have 16 or 32 bits before. Without a name for it the new\n\
         file goes beside the old one, with the type in its name.\n\n\
         Types, with the bits that most weights get:\n{}\n\
         Options:\n{}",
        rows.collect::<String>(),
        args::describe(&SPECS)
    )
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &SPECS)?;
    let name = args
        .positional(0)
        .ok_or(format!("which model? Usage: {USAGE}"))?;
    let wanted = Wanted::read(args.rest(1))?;
    let options = options(&args, wanted.mix)?;
    if let Some(list) = args.get("cpus") {
        threads::run_on_cpus(list).map_err(|error| format!("--cpus: {error}"))?;
    }
    let path = models::resolve(name)?;
    let failed = |error| format!("{}: {error}", path.display());
    let file = Gguf::open(&path).map_err(failed)?;
    let plan = Plan::new(&file, &options).map_err(failed)?;
    if args.has("dry-run") {
        show(&plan);
        return Ok(());
    }
    let target = target(&path, &wanted, &plan)?;
    // The one in the settings file is for answers, and those take fewer.
    let threads = match args.given("threads") {
        true => args.number("threads")?,
        false => wanted.threads,
    };
    let threads = threads.filter(|count| *count > 0);
    let pool = ThreadPool::new(threads.unwrap_or_else(threads::default_batch_threads));
    write(&plan, &target, &pool, args.has("verbose"))
}

/// What is said after the model.
#[derive(Debug, PartialEq)]
struct Wanted<'a> {
    output: Option<&'a str>,
    /// The mix of types, or `None` for `COPY`.
    mix: Option<Mix>,
    threads: Option<usize>,
}

impl<'a> Wanted<'a> {
    fn read(words: &'a [String]) -> Result<Wanted<'a>, String> {
        let known = |word: &str| match word.eq_ignore_ascii_case("COPY") {
            true => Some(None),
            false => Mix::from_name(word).map(Some),
        };
        let unknown = |word: &str| {
            let names: Vec<&str> = Mix::all().map(Mix::name).collect();
            format!(
                "'{word}' is no type. There are {} and COPY",
                names.join(", ")
            )
        };
        let (output, mix, rest) = match words {
            [] => return Err(format!("which type? Usage: {USAGE}")),
            [first, rest @ ..] => match (known(first), rest) {
                (Some(mix), rest) => (None, mix, rest),
                (None, [ty, rest @ ..]) => {
                    let mix = known(ty).ok_or_else(|| unknown(ty))?;
                    (Some(&first[..]), mix, rest)
                }
                (None, []) => return Err(unknown(first)),
            },
        };
        let threads = match rest {
            [] => None,
            [count] => Some(
                count
                    .parse()
                    .map_err(|_| format!("'{count}' is no number of threads"))?,
            ),
            [_, more, ..] => return Err(format!("'{more}' is too much. Usage: {USAGE}")),
        };
        Ok(Wanted {
            output,
            mix,
            threads,
        })
    }
}

/// How the model is to be written, from the options.
fn options(args: &Args, mix: Option<Mix>) -> Result<Options, String> {
    let ty = |option: &str| args.get(option).map(type_of).transpose();
    Ok(Options {
        copy: mix.is_none(),
        keep_parts: args.has("keep-split"),
        pure: args.has("pure"),
        again: args.has("allow-requantize"),
        keep_output: args.has("leave-output-tensor"),
        output: ty("output-tensor-type")?,
        tokens: ty("token-embedding-type")?,
        named: types_by_name(args)?,
        importance: importance(args)?,
        without: match args.get("prune-layers") {
            Some(list) => layers(list)?,
            None => Vec::new(),
        },
        metadata: args
            .all("override-kv")
            .iter()
            .map(|rule| metadata(rule))
            .collect::<Result<_, _>>()?,
        ..Options::new(mix.unwrap_or(Mix::F32))
    })
}

/// The type of a tensor that is called `name`.
fn type_of(name: &str) -> Result<TensorType, String> {
    TensorType::from_name(name)
        .ok_or_else(|| format!("'{name}' is no type of a tensor. They are like Q4_K, Q8_0 or F16"))
}

/// The types for tensors by their names: those of the command line, then those of
/// a file.
fn types_by_name(args: &Args) -> Result<Vec<(NamePattern, TensorType)>, String> {
    let mut rules = args.all("tensor-type");
    if let Some(path) = args.get("tensor-type-file") {
        let text = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
        rules.extend(text.split_whitespace().map(str::to_string));
    }
    let read = |rule: &String| {
        // A pattern may have such a sign, and a type has none.
        let (name, ty) = rule
            .rsplit_once('=')
            .filter(|(name, _)| !name.is_empty())
            .ok_or_else(|| format!("'{rule}' is not a name, a = and a type"))?;
        let pattern = NamePattern::new(name).map_err(|error| error.to_string())?;
        Ok((pattern, type_of(ty)?))
    };
    rules.iter().map(read).collect()
}

/// The importance matrix, for the tensors that are to have it.
fn importance(args: &Args) -> Result<Option<Importance>, String> {
    let (with, without) = (args.all("include-weights"), args.all("exclude-weights"));
    let Some(path) = args.get("imatrix") else {
        return match with.is_empty() && without.is_empty() {
            true => Ok(None),
            false => Err("--include-weights and --exclude-weights need an --imatrix".to_string()),
        };
    };
    if !with.is_empty() && !without.is_empty() {
        return Err("either --include-weights or --exclude-weights, not both".to_string());
    }
    let read = Importance::read(path).map_err(|error| format!("{path}: {error}"))?;
    let is_in = |parts: &[String], name: &str| parts.iter().any(|part| name.contains(&part[..]));
    Ok(read.only(|name| (with.is_empty() || is_in(&with, name)) && !is_in(&without, name)))
}

/// The numbers of layers in a list like `10,11`.
fn layers(list: &str) -> Result<Vec<usize>, String> {
    let numbers = list.split(',').map(|number| number.trim().parse());
    numbers
        .collect::<Result<_, _>>()
        .map_err(|_| format!("--prune-layers: '{list}' is not a list of numbers like 10,11"))
}

/// Metadata for the new file, from `key=type:value`.
fn metadata(rule: &str) -> Result<(String, Setting), String> {
    let read = || {
        let (key, value) = rule.split_once('=').filter(|(key, _)| !key.is_empty())?;
        let (kind, value) = value.split_once(':')?;
        let setting = match kind {
            "int" => Setting::Int(value.parse().ok()?),
            "float" => Setting::Float(value.parse().ok()?),
            "bool" => Setting::Bool(value.parse().ok()?),
            "str" => Setting::Text(value.to_string()),
            _ => return None,
        };
        Some((key.to_string(), setting))
    };
    read().ok_or_else(|| {
        format!(
            "--override-kv: '{rule}' is not like key=int:1, key=float:0.5, key=bool:true or \
             key=str:text. Whole numbers are 0 to {}",
            u32::MAX
        )
    })
}

/// Where the new file goes. That is never one of the old ones, and one that is there
/// already is only written over when it was named.
fn target(path: &Path, wanted: &Wanted<'_>, plan: &Plan<'_>) -> Result<PathBuf, String> {
    let target = match wanted.output {
        Some(output) => PathBuf::from(output),
        None => beside(path, wanted.mix),
    };
    let whole = |path: &Path| path.canonicalize().ok();
    let old: Vec<PathBuf> = models::files(path)
        .iter()
        .filter_map(|old| whole(old))
        .collect();
    for new in plan.paths(&target) {
        if whole(&new).is_some_and(|new| old.contains(&new)) {
            return Err(format!(
                "{} is the model itself, which stays",
                new.display()
            ));
        }
        if new.is_dir() {
            return Err(format!("{} is a folder", new.display()));
        }
        if wanted.output.is_none() && new.exists() {
            return Err(format!(
                "{} is there already. Name it before the type to write over it, or name \
                 another file",
                new.display()
            ));
        }
    }
    Ok(target)
}

/// The name of the new file when nobody gave one: that of the model with the new type
/// in place of the old one.
fn beside(path: &Path, mix: Option<Mix>) -> PathBuf {
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    let name = match Part::parse(&file) {
        Some(part) => part.name.to_string(),
        None => file.trim_end_matches(".gguf").to_string(),
    };
    let Some(mix) = mix else {
        return path.with_file_name(format!("{name}.gguf"));
    };
    // A mix has a number too, and a name may end with one that means the model.
    let is_type = |end: &str| {
        let end = end.to_ascii_uppercase();
        end.starts_with(|first: char| first.is_ascii_alphabetic())
            && (matches!(&end[..], "FP16" | "FP32")
                || Mix::from_name(&end).is_some()
                || TensorType::from_name(&end).is_some())
    };
    let name = match name.rsplit_once(['-', '.']) {
        Some((name, end)) if is_type(end) => name,
        _ => &name,
    };
    path.with_file_name(format!("{name}-{}.gguf", mix.name()))
}

/// Shows what would become of the model.
pub(super) fn show(plan: &Plan<'_>) {
    for change in plan.changes() {
        println!("{}", row(change));
    }
    println!("{}", outcome(plan));
    if let Some(change) = plan.lacks_importance() {
        println!(
            "This needs an importance matrix (--imatrix), as {} would be of no use without",
            change.name
        );
    }
}

/// One line on a tensor: its name and shape, the type it had and the one it gets.
fn row(change: &Change) -> String {
    let shape: Vec<String> = change.dims.iter().map(usize::to_string).collect();
    let (old, new) = (type_name(change.from), type_name(change.to));
    let types = match change.from == change.to {
        true => format!("stays {old}"),
        false => format!("{old} to {new}"),
    };
    let size = human_bytes(change.new_size as u64);
    let shape = format!("[{}]", shape.join(", "));
    format!("{:<36} {shape:<20} {types:<16} {size:>9}", change.name)
}

/// One line on the whole: the size before and after, and the bits for a weight.
fn outcome(plan: &Plan<'_>) -> String {
    let changes = plan.changes();
    let old: usize = changes.iter().map(|change| change.old_size).sum();
    let weights: usize = changes
        .iter()
        .map(|change| change.dims.iter().product::<usize>())
        .sum();
    let changed = changes.iter().filter(|change| change.from != change.to);
    let bits = 8.0 * plan.file_size() as f64 / weights.max(1) as f64;
    format!(
        "{} instead of {}, {bits:.2} bits per weight, {} of {} tensors changed",
        human_bytes(plan.file_size()),
        human_bytes(old as u64),
        changed.count(),
        changes.len()
    )
}

/// Sees to it that a new file that is broken off leaves nothing behind. What was there
/// before stays.
pub(super) fn leave_nothing_of(targets: &[PathBuf]) {
    let partial: Vec<PathBuf> = targets.iter().map(|path| files::partial(path)).collect();
    term::before_the_end(move |status| {
        for partial in &partial {
            let _ = std::fs::remove_file(partial);
        }
        term::leave(status)
    });
}

/// Writes the new file, with a progress bar.
pub(super) fn write(
    plan: &Plan<'_>,
    target: &Path,
    pool: &ThreadPool,
    verbose: bool,
) -> Result<(), String> {
    let targets = plan.paths(target);
    leave_nothing_of(&targets);
    let started = Instant::now();
    let mut screen = Screen::new();
    let all = plan.changes().iter().map(|change| change.old_size as u64);
    screen.begin(all.sum(), 0);
    let written = plan.write(target, pool, &mut |change| {
        if verbose {
            let off = match change.from == change.to {
                true => String::new(),
                false => format!("  {:.2}% off", 100.0 * change.error),
            };
            screen.log("Written", &format!("{}{off}", row(change)));
        }
        screen.advance(change.old_size as u64);
    });
    screen.finish();
    written.map_err(|error| format!("{}: {error}", target.display()))?;
    println!("{}", outcome(plan));
    let more = match targets.len() {
        1 => String::new(),
        count => format!(" and {} more", count - 1),
    };
    println!(
        "{}{more} written in {:.1} s",
        targets[0].display(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(line: &str) -> Vec<String> {
        line.split_whitespace().map(str::to_string).collect()
    }

    #[test]
    fn the_order_is_that_of_llama_quantize() {
        let read = |line: &str| {
            let words = words(line);
            let wanted = Wanted::read(&words)?;
            let output = wanted.output.map(str::to_string);
            Ok::<_, String>((output, wanted.mix, wanted.threads))
        };
        let new = Some("new.gguf".to_string());
        assert_eq!(read("q4_k_m"), Ok((None, Some(Mix::Q4KM), None)));
        assert_eq!(read("Q4_K 8"), Ok((None, Some(Mix::Q4KM), Some(8))));
        assert_eq!(read("new.gguf 7"), Ok((new.clone(), Some(Mix::Q8_0), None)));
        assert_eq!(read("new.gguf COPY 2"), Ok((new, None, Some(2))));
        assert!(read("").unwrap_err().contains("which type"));
        assert!(read("Q4KM").unwrap_err().contains("Q4_K_M, "));
        assert!(read("new.gguf Q9_K").unwrap_err().contains("Q9_K"));
        assert!(read("Q8_0 many").unwrap_err().contains("many"));
        assert!(read("new.gguf Q8_0 4 more").unwrap_err().contains("more"));
    }

    #[test]
    fn the_new_type_takes_the_place_of_the_old_one_in_the_name() {
        // As paths, since Windows has another separator.
        let is_named = |path: &str, mix, name| {
            assert_eq!(beside(Path::new(path), mix), Path::new(name));
        };
        let q4 = Some(Mix::Q4KM);
        is_named("m/Qwen3-0.6B-F16.gguf", q4, "m/Qwen3-0.6B-Q4_K_M.gguf");
        is_named("qwen-fp16.gguf", q4, "qwen-Q4_K_M.gguf");
        is_named("Kimi.bf16.gguf", q4, "Kimi-Q4_K_M.gguf");
        is_named("Kimi-Q8_0.gguf", Some(Mix::Q6K), "Kimi-Q6_K.gguf");
        // The number is that of the model, although 1 is also F16.
        is_named("Llama-3.1.gguf", q4, "Llama-3.1-Q4_K_M.gguf");
        let part = "Big-F16-00001-of-00003.gguf";
        is_named(part, q4, "Big-Q4_K_M.gguf");
        is_named(part, None, "Big-F16.gguf");
    }

    #[test]
    fn options_are_read_as_llama_quantize_has_them() {
        assert_eq!(
            metadata("general.name=str:a=b:c"),
            Ok(("general.name".to_string(), Setting::Text("a=b:c".into())))
        );
        assert_eq!(metadata("a.b=int:7").unwrap().1, Setting::Int(7));
        assert_eq!(metadata("a.b=float:0.5").unwrap().1, Setting::Float(0.5));
        assert_eq!(metadata("a.b=bool:false").unwrap().1, Setting::Bool(false));
        for wrong in [
            "a.b",
            "a.b=7",
            "a.b=int:-7",
            "a.b=bool:1",
            "=int:7",
            "a=u8:7",
        ] {
            assert!(metadata(wrong).unwrap_err().contains(wrong), "{wrong}");
        }
        assert_eq!(layers("3, 7"), Ok(vec![3, 7]));
        assert!(layers("3-7").is_err());

        let parse = |line: &str| {
            let args = Args::parse(words(line).into_iter(), &SPECS)?;
            options(&args, Some(Mix::Q4KM))
        };
        let read = parse(
            "--pure --allow-requantize --leave-output-tensor --token-embedding-type q8_0 \
             --tensor-type blk\\.[02]\\.=q6_k --tensor-type=ffn_[d=]own=F16 --prune-layers 1",
        )
        .unwrap();
        assert!(read.pure && read.again && read.keep_output && !read.copy);
        assert_eq!((read.tokens, read.output), (Some(TensorType::Q8_0), None));
        let types: Vec<TensorType> = read.named.iter().map(|(_, ty)| *ty).collect();
        assert_eq!(types, [TensorType::Q6K, TensorType::F16]);
        assert_eq!(read.without, [1]);
        for wrong in [
            "--tensor-type Q4_K",
            "--tensor-type blk=Q4_K_M",
            "--tensor-type ffn_(?=down)=Q4_K",
            "--output-tensor-type best",
            "--include-weights ffn",
        ] {
            assert!(parse(wrong).is_err(), "{wrong}");
        }
    }

    /// The help is written by hand, and has every type.
    #[test]
    fn the_help_has_every_type() {
        let listed: Vec<&str> = TYPES
            .iter()
            .flat_map(|(names, _)| names.split(", "))
            .collect();
        for mix in Mix::all() {
            assert!(listed.contains(&mix.name()), "{}", mix.name());
        }
        assert_eq!(listed.len(), Mix::all().count() + 1);
    }

    /// A model of one matrix, as a file of the older kind has it.
    fn tiny_model(weights: &[f32]) -> Vec<u8> {
        let text = |text: &str| [&(text.len() as u64).to_le_bytes()[..], text.as_bytes()].concat();
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend([1u64, 1].map(u64::to_le_bytes).concat());
        file.extend(text("general.architecture"));
        file.extend(8u32.to_le_bytes());
        file.extend(text("llama"));
        file.extend(text("blk.0.ffn_up.weight"));
        file.extend(2u32.to_le_bytes());
        file.extend(
            [32, weights.len() as u64 / 32]
                .map(u64::to_le_bytes)
                .concat(),
        );
        file.extend(0u32.to_le_bytes());
        file.extend(0u64.to_le_bytes());
        file.resize(file.len().next_multiple_of(32), 0);
        file.extend(weights.iter().flat_map(|weight| weight.to_le_bytes()));
        file
    }

    #[test]
    fn a_model_is_written_beside_the_old_one() {
        let folder = std::env::temp_dir().join(format!("smallm-quantize-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let old = folder.join("tiny-F32.gguf");
        let weights: Vec<f32> = (0..64).map(|at| (at as f32 * 0.7).sin()).collect();
        std::fs::write(&old, tiny_model(&weights)).unwrap();
        let old = old.to_str().unwrap();
        let run = |more: &[&str]| {
            let line = [&[old], more].concat();
            main(line.iter().map(|word| word.to_string()))
        };

        run(&["--dry-run", "Q8_0"]).unwrap();
        assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
        run(&["Q8_0", "2"]).unwrap();
        let new = folder.join("tiny-Q8_0.gguf");
        let file = Gguf::open(&new).unwrap();
        assert_eq!(file.get_u64("general.file_type"), Some(7));
        assert_eq!(file.tensors()[0].ty, Some(TensorType::Q8_0));
        // Neither the new file nor the model is written over by mistake.
        assert!(run(&["Q8_0"]).unwrap_err().contains("already"));
        assert!(run(&[old, "Q8_0"]).unwrap_err().contains("model itself"));
        assert!(run(&[folder.to_str().unwrap(), "Q8_0"]).is_err());
        run(&[new.to_str().unwrap(), "Q4_0"]).unwrap();
        let file = Gguf::open(&new).unwrap();
        assert_eq!(file.tensors()[0].ty, Some(TensorType::Q4_0));
        drop(file);
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
