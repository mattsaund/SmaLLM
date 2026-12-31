//! `smallm convert`: makes a GGUF file of a model in the form of Hugging Face's library.
//!
//! It takes the place of llama.cpp's `convert_hf_to_gguf.py`, and has the same names for
//! its options.

use std::path::{Path, PathBuf};
use std::time::Instant;

use smallm::convert::{Conversion, Options};
use smallm::quantize::{self, Importance, Mix};
use smallm::threads::{self, ThreadPool};

use super::quantize as packing;
use crate::args::{self, Args, Spec, switch, value};
use crate::models::human_bytes;
use crate::screen::Screen;

const USAGE: &str = "smallm convert [options] <folder> [new.gguf] [type]";

const SPECS: [Spec; 11] = [
    value(
        "outfile",
        None,
        "The new file, as may be said after the folder",
    ),
    value(
        "outtype",
        None,
        "The type of the weights, as may be said after the file (default: the one they have, \
         F16 or BF16)",
    ),
    value(
        "imatrix",
        None,
        "An importance matrix, a file of 'smallm imatrix' or llama-imatrix, for types with few \
         bits",
    ),
    switch(
        "allow-requantize",
        None,
        "Round weights again that have few bits already, as in gpt-oss. MXFP4_MOE keeps those",
    ),
    value(
        "base",
        None,
        "For a LoRA adapter, the model that it was trained for: its GGUF file, or a folder with \
         its config.json",
    ),
    value(
        "model-name",
        None,
        "What the model is called (default: what its files say, or the folder)",
    ),
    value(
        "pre",
        None,
        "How its vocabulary splits text into words, by the name that llama.cpp has for it, such \
         as llama-bpe or qwen2. Only a new vocabulary needs that",
    ),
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
        "Show every tensor of the new file and how large it would be, and write nothing",
    ),
    switch("verbose", Some('v'), "Show every tensor"),
];

pub fn help() -> String {
    format!(
        "Usage: {USAGE}\n\n\
         Makes a GGUF file of a model as Hugging Face has them: a folder with\n\
         config.json, the vocabulary and .safetensors files. It is the file that\n\
         llama.cpp's convert_hf_to_gguf.py writes. Without a name for it it goes into\n\
         the folder.\n\n\
         With a type such as Q4_K_M the model is quantized in the same step.\n\
         'smallm quantize' has all types and more options for that.\n\n\
         A folder with a LoRA adapter (adapter_config.json) becomes a file for\n\
         --lora, as convert_lora_to_gguf.py makes it.\n\n\
         Options:\n{}",
        args::describe(&SPECS)
    )
}

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), String> {
    let args = Args::parse(raw, &SPECS)?;
    let folder = args
        .positional(0)
        .ok_or(format!("which folder? Usage: {USAGE}"))?;
    let folder = Path::new(folder);
    let (output, mix) = wanted(&args)?;
    if let Some(list) = args.get("cpus") {
        threads::run_on_cpus(list).map_err(|error| format!("--cpus: {error}"))?;
    }
    let is_adapter = Conversion::is_adapter(folder);
    if !is_adapter && args.has("base") {
        return Err(format!(
            "--base is for a LoRA adapter, and {} has none",
            folder.display()
        ));
    }
    if !is_adapter && !folder.join("config.json").is_file() {
        return Err(format!(
            "{} is no folder with a model. It would have a config.json",
            folder.display()
        ));
    }
    let options = Options {
        mix,
        name: args.get("model-name").map(str::to_string),
        splits_like: args.get("pre").map(str::to_string),
        base: args.get("base").map(PathBuf::from),
    };
    let failed = |error| format!("{}: {error}", folder.display());
    let model = Conversion::new(folder, &options).map_err(failed)?;
    let threads = args.number("threads")?.filter(|count| *count > 0);
    let pool = ThreadPool::new(threads.unwrap_or_else(threads::default_batch_threads));
    let target = || target(folder, &model, output);

    if model.is_whole() {
        return match args.has("dry-run") {
            true => {
                show(&model);
                Ok(())
            }
            false => write(&model, &target()?, &pool, args.has("verbose")),
        };
    }
    let mut packing = quantize::Options::new(model.mix());
    packing.again = args.has("allow-requantize");
    if let Some(path) = args.get("imatrix") {
        let read = Importance::read(path).map_err(|error| format!("{path}: {error}"))?;
        packing.importance = Some(read);
    }
    let file = model.file().map_err(failed)?;
    let plan = model.plan(&file, &packing).map_err(failed)?;
    if args.has("dry-run") {
        packing::show(&plan);
        return Ok(());
    }
    packing::write(&plan, &target()?, &pool, args.has("verbose"))
}

/// The new file and its type, which have options and may also follow the folder.
fn wanted(args: &Args) -> Result<(Option<&str>, Option<Mix>), String> {
    let (mut output, mut ty) = (args.get("outfile"), args.get("outtype"));
    for word in args.rest(1) {
        let is_type = Mix::from_name(word).is_some() || word == "auto";
        let slot = if is_type { &mut ty } else { &mut output };
        if let Some(other) = slot.replace(word) {
            return Err(format!(
                "either '{other}' or '{word}', not both. Usage: {USAGE}"
            ));
        }
    }
    let mix = match ty {
        None | Some("auto") => None,
        Some(name) => Some(Mix::from_name(name).ok_or_else(|| {
            let names: Vec<&str> = Mix::all().map(Mix::name).collect();
            format!("'{name}' is no type. There are {}", names.join(", "))
        })?),
    };
    Ok((output, mix))
}

/// Where the new file goes. One that is there already is only written over when it was
/// named.
fn target(folder: &Path, model: &Conversion, output: Option<&str>) -> Result<PathBuf, String> {
    let target = match output {
        Some(output) => PathBuf::from(output),
        None => folder.join(model.file_name()),
    };
    if target.is_dir() {
        return Ok(target.join(model.file_name()));
    }
    if output.is_none() && target.exists() {
        return Err(format!(
            "{} is there already. Name it after the folder to write over it, or name another file",
            target.display()
        ));
    }
    Ok(target)
}

/// Shows the tensors of the new file.
fn show(model: &Conversion) {
    for part in model.parts() {
        println!("{}", part.describe());
    }
    println!("{}", outcome(model));
}

fn outcome(model: &Conversion) -> String {
    format!(
        "{}: {} tensors, {} as {}",
        model.name(),
        model.parts().len(),
        human_bytes(model.file_size()),
        model.mix().name()
    )
}

/// Writes the new file, with a progress bar.
fn write(
    model: &Conversion,
    target: &Path,
    pool: &ThreadPool,
    verbose: bool,
) -> Result<(), String> {
    packing::leave_nothing_of(&[target.to_path_buf()]);
    let started = Instant::now();
    let mut screen = Screen::new();
    screen.begin(model.file_size(), 0);
    let written = model.write(target, pool, &mut |part| {
        if verbose {
            screen.log("Written", &part.describe());
        }
        screen.advance(part.size() as u64);
    });
    screen.finish();
    written.map_err(|error| format!("{}: {error}", target.display()))?;
    println!("{}", outcome(model));
    println!(
        "{} written in {:.1} s",
        target.display(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_and_its_type_are_told_apart() {
        let read = |line: &str| {
            let words = line.split_whitespace().map(str::to_string);
            let args = Args::parse(words, &SPECS)?;
            let (output, mix) = wanted(&args)?;
            Ok::<_, String>((output.map(str::to_string), mix))
        };
        let new = Some("new.gguf".to_string());
        assert_eq!(read("folder"), Ok((None, None)));
        assert_eq!(read("folder q8_0"), Ok((None, Some(Mix::Q8_0))));
        assert_eq!(read("folder new.gguf"), Ok((new.clone(), None)));
        assert_eq!(
            read("folder new.gguf bf16"),
            Ok((new.clone(), Some(Mix::Bf16)))
        );
        let options = "folder --outfile new.gguf --outtype f16";
        assert_eq!(read(options), Ok((new.clone(), Some(Mix::F16))));
        assert_eq!(read("folder new.gguf --outtype auto"), Ok((new, None)));
        assert!(read("folder a.gguf b.gguf").unwrap_err().contains("b.gguf"));
        assert!(read("folder --outtype q9").unwrap_err().contains("Q4_K_M"));
    }
}
