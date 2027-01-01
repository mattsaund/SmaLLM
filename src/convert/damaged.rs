//! Damaged models.
//!
//! A server converts what its clients send (`/api/create`), and a release ends with the first
//! panic. So a model is converted or refused with a reason, whatever is in its files. The
//! models here are those of `samples.rs`, with something in one of their files changed by
//! chance, or with one number after the other that cannot be.

use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use super::samples::MODELS;
use super::*;
use crate::model::plain::damaged_by;
use crate::testing::Rng;

/// How long one model may take. They have a few hundred kilobytes.
const LONG: Duration = Duration::from_secs(20);

/// A number below `end`.
fn below(rng: &mut Rng, end: usize) -> usize {
    (rng.next() % end as u64) as usize
}

/// A value that nobody expects.
fn another(rng: &mut Rng) -> Json {
    match below(rng, 18) {
        0 => Json::Null,
        1 => Json::Bool(true),
        2 => Json::Bool(false),
        3 => Json::whole(0),
        4 => Json::whole(1),
        5 => Json::whole(-1),
        6 => Json::whole(7),
        7 => Json::whole(u32::MAX.into()),
        8 => Json::whole(i64::MAX.into()),
        9 => Json::whole(i128::MAX),
        10 => Json::Real(0.5),
        11 => Json::Real(-1e300),
        12 => Json::string(""),
        13 => Json::string("x"),
        14 => Json::string("../x"),
        15 => Json::string("\u{20ac}\u{1f600}\0"),
        16 => Json::Array(Vec::new()),
        _ => Json::Object(Vec::new()),
    }
}

/// Changes something in `json`: a value becomes another one, is gone, or is there twice.
fn change(json: &mut Json, rng: &mut Rng) {
    let goes_deeper = below(rng, 6) > 0;
    match json {
        Json::Array(items) if goes_deeper && !items.is_empty() => {
            let at = below(rng, items.len());
            match below(rng, 8) {
                0 => drop(items.remove(at)),
                1 => items.push(items[at].clone()),
                _ => change(&mut items[at], rng),
            }
        }
        Json::Object(members) if goes_deeper && !members.is_empty() => {
            let at = below(rng, members.len());
            match below(rng, 8) {
                0 => drop(members.remove(at)),
                1 => members.push(members[at].clone()),
                _ => change(&mut members[at].1, rng),
            }
        }
        // One that is only a little wrong gets further.
        Json::Whole(whole) if goes_deeper => {
            let number = whole.get();
            let other = match below(rng, 5) {
                0 => number.saturating_add(1),
                1 => number.saturating_sub(1),
                2 => number.saturating_mul(2),
                3 => number / 2,
                _ => number.saturating_mul(100_000),
            };
            *whole = other.into();
        }
        _ => *json = another(rng),
    }
}

/// Changes some bytes, or cuts the end off.
fn spoil(bytes: &mut Vec<u8>, rng: &mut Rng) {
    if bytes.is_empty() || below(rng, 4) == 0 {
        let len = below(rng, bytes.len() + 1);
        return bytes.truncate(len);
    }
    for _ in 0..1 + below(rng, 4) {
        let at = below(rng, bytes.len());
        bytes[at] = match below(rng, 3) {
            0 => bytes[at] ^ 1 << below(rng, 8),
            1 => [0, 255, b'"', b':', b'-', b'\n', b' '][below(rng, 7)],
            _ => rng.next() as u8,
        };
    }
}

/// Changes something in the file at `path`, in a way that fits to what it is.
fn damage(path: &Path, rng: &mut Rng) {
    let mut bytes = std::fs::read(path).unwrap();
    let is = |end: &str| path.extension().is_some_and(|own| own == end);
    let spoils = below(rng, 6) == 0;
    // The weights begin with the length of a table in JSON.
    let start = if is("safetensors") { 8 } else { 0 };
    let table = match start {
        0 => bytes.len(),
        _ => u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize,
    };
    let text = std::str::from_utf8(&bytes[start..][..table]).ok();
    let json = text.and_then(|text| Json::parse(&without_infinities(text)).ok());
    match json {
        Some(mut json) if !spoils => {
            change(&mut json, rng);
            let text = json.to_text();
            let mut new = match start {
                0 => Vec::new(),
                _ => (text.len() as u64).to_le_bytes().to_vec(),
            };
            new.extend(text.as_bytes());
            new.extend(&bytes[start + table..]);
            bytes = new;
        }
        // Of the weights only the table is of interest.
        _ if start > 0 => {
            let mut head = bytes[..start + table].to_vec();
            spoil(&mut head, rng);
            head.extend(&bytes[start + table..]);
            bytes = head;
        }
        _ => spoil(&mut bytes, rng),
    }
    std::fs::write(path, bytes).unwrap();
}

/// Converts the model in `folder`, or the adapter if there is a `base` for it.
fn convert(folder: &Path, base: Option<PathBuf>, mix: Option<Mix>) -> Result<()> {
    let options = Options {
        mix,
        base,
        ..Options::default()
    };
    let model = Conversion::new(folder, &options)?;
    if !model.is_whole() {
        let file = model.file()?;
        let options = quantize::Options::new(model.mix());
        return model.plan(&file, &options).map(drop);
    }
    let pool = ThreadPool::new(1);
    model.write_to(&mut io::sink(), &pool, &mut |_| {})
}

/// Converts like `convert`. Says what happened to `what` if that is not as it should be.
fn check(
    what: &str,
    folder: &Path,
    base: Option<PathBuf>,
    mix: Option<Mix>,
) -> std::result::Result<(), String> {
    let began = Instant::now();
    let done = catch_unwind(AssertUnwindSafe(|| convert(folder, base, mix)));
    match done {
        Err(_) => Err(format!("{what}: it panicked")),
        Ok(_) if began.elapsed() > LONG => Err(format!("{what}: it took {:?}", began.elapsed())),
        Ok(_) => Ok(()),
    }
}

/// Damages a model by the number `seed` and converts it.
fn attempt(seed: u64) -> std::result::Result<(), String> {
    let mut rng = Rng(0x5eed + 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(seed + 1));
    let model = &MODELS[below(&mut rng, MODELS.len())];
    let name = format!("smallm-damaged-{}-{seed}", std::process::id());
    let folder = std::env::temp_dir().join(name);
    let (own, adapter) = (folder.join(model.name), folder.join("adapter"));
    std::fs::create_dir_all(&own).unwrap();
    model.write(&own);
    let is_adapter = below(&mut rng, 4) == 0;
    if is_adapter {
        model.write_adapter(&adapter, &[], false);
    }
    let damaged = if is_adapter { &adapter } else { &own };
    let files = std::fs::read_dir(damaged).unwrap();
    let mut files: Vec<PathBuf> = files.map(|file| file.unwrap().path()).collect();
    files.sort();
    let mut names = Vec::new();
    for _ in 0..1 + below(&mut rng, 2) {
        let file = &files[below(&mut rng, files.len())];
        damage(file, &mut rng);
        names.push(file.file_name().unwrap().to_string_lossy().into_owned());
    }
    let mix = [None, Some(Mix::Q8_0), Some(Mix::Q4KM)][below(&mut rng, 3)];
    let what = format!(
        "seed {seed}, {} with another {}",
        model.name,
        names.join(", ")
    );
    let done = check(&what, damaged, is_adapter.then(|| own.clone()), mix);
    std::fs::remove_dir_all(&folder).unwrap();
    done
}

/// Puts `wrong` in the place of the number in `json` that comes after `left` others.
/// Returns whether there is one.
fn put_number(json: &mut Json, left: &mut usize, wrong: &Json) -> bool {
    match json {
        Json::Array(items) => items.iter_mut().any(|item| put_number(item, left, wrong)),
        Json::Object(members) => {
            let mut values = members.iter_mut().map(|(_, value)| value);
            values.any(|value| put_number(value, left, wrong))
        }
        Json::Whole(_) | Json::Real(_) if *left == 0 => {
            *json = wrong.clone();
            true
        }
        Json::Whole(_) | Json::Real(_) => {
            *left -= 1;
            false
        }
        _ => false,
    }
}

/// The member `key` of an object.
fn member<'a>(json: &'a mut Json, key: &str) -> Option<&'a mut Json> {
    let Json::Object(members) = json else {
        return None;
    };
    let mut members = members.iter_mut();
    members
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}

/// Converts each of the models with a number that cannot be in the place of one of theirs:
/// in `config.json`, and among the added tokens of `tokenizer.json`. Only one of `step` such
/// conversions is done. Says what is not as it should be.
fn with_wrong_numbers(step: usize) -> Vec<String> {
    let wrong = [
        Json::whole(u32::MAX.into()),
        Json::whole(i64::MAX.into()),
        Json::whole(1 << 20),
        Json::whole(0),
        Json::whole(-1),
        Json::Real(1e300),
        Json::Real(0.5),
    ];
    let folder = std::env::temp_dir().join(format!("smallm-wrong-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let (mut count, mut found) = (0, Vec::new());
    for model in &MODELS {
        std::fs::remove_dir_all(&folder).unwrap();
        std::fs::create_dir_all(&folder).unwrap();
        model.write(&folder);
        for (file, part) in [
            ("config.json", None),
            ("tokenizer.json", Some("added_tokens")),
        ] {
            let path = folder.join(file);
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let old = Json::parse(&without_infinities(&text)).unwrap();
            let replace = |at: usize, wrong: &Json| -> Option<Json> {
                let mut new = old.clone();
                let place = match part {
                    Some(part) => member(&mut new, part)?,
                    None => &mut new,
                };
                put_number(place, &mut { at }, wrong).then_some(new)
            };
            for at in (0..).take_while(|at| replace(*at, &Json::Null).is_some()) {
                for wrong in &wrong {
                    count += 1;
                    if count % step == 0 {
                        let new = replace(at, wrong).unwrap().to_text();
                        std::fs::write(&path, new).unwrap();
                        let wrong = wrong.to_text();
                        let what = format!("{}, number {at} of {file} is {wrong}", model.name);
                        found.extend(check(&what, &folder, None, None).err());
                    }
                }
            }
            std::fs::write(&path, text).unwrap();
        }
    }
    std::fs::remove_dir_all(&folder).unwrap();
    found
}

#[test]
fn a_damaged_model_is_converted_or_refused() {
    for seed in 0..300 {
        attempt(seed).unwrap();
    }
}

/// The GGUF file of a model may be what an adapter is made for.
#[test]
fn an_adapter_for_a_damaged_file_is_made_or_refused() {
    // More than a few numbers are read of these.
    adapt_to_damaged(&["Qwen3.5-tiny", "Nemotron-3-tiny-A1B"]);
}

#[test]
#[ignore = "takes minutes"]
fn an_adapter_for_any_damaged_file_is_made_or_refused() {
    // The files of the Falcon say too little, damaged or not.
    let all = MODELS.iter().map(|model| model.name);
    let all: Vec<&str> = all.filter(|name| !name.starts_with("Falcon-H1")).collect();
    adapt_to_damaged(&all);
}

/// Makes adapters for the GGUF files of these models, with one fault after the other in each.
fn adapt_to_damaged(names: &[&str]) {
    let folder = format!("smallm-for-damaged-{}-{}", names.len(), std::process::id());
    let folder = std::env::temp_dir().join(folder);
    for name in names {
        let model = MODELS.iter().find(|model| model.name == *name);
        let model = model.unwrap_or_else(|| panic!("there is no {name}"));
        let (own, adapter) = (folder.join(name), folder.join("adapter"));
        std::fs::create_dir_all(&own).unwrap();
        model.write(&own);
        // A GGUF file joins the matrices of Qwen's recurrent layers.
        model.write_adapter(&adapter, &["in_proj_"], false);
        let pool = ThreadPool::new(1);
        let mut file = Vec::new();
        let whole = Conversion::new(&own, &Options::default()).unwrap();
        whole.write_to(&mut file, &pool, &mut |_| {}).unwrap();
        let made = |file: Vec<u8>| Conversion::adapter_for(&adapter, &Gguf::from_bytes(file)?);
        damaged_by(&file, &|file| drop(made(file)));
        // It is none of the faults that made it fail.
        if let Err(error) = made(file) {
            panic!("{name}: {error}");
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }
}

/// Nothing is made by a number that nobody has compared with anything. One that takes all
/// memory ends the program.
#[test]
fn numbers_that_cannot_be_do_no_harm() {
    assert_eq!(with_wrong_numbers(29), Vec::<String>::new());
}

#[test]
#[ignore = "takes minutes"]
fn no_number_that_cannot_be_does_harm() {
    assert_eq!(with_wrong_numbers(1), Vec::<String>::new());
}

/// The same with as many as `SMALLM_SEEDS` says, such as `1000-9000`.
#[test]
#[ignore = "takes minutes"]
fn many_damaged_models_are_converted_or_refused() {
    let seeds = std::env::var("SMALLM_SEEDS").unwrap_or("300-20000".to_string());
    let (first, end) = seeds.split_once('-').unwrap();
    let seeds = first.parse::<u64>().unwrap()..end.parse().unwrap();
    let wrong: Vec<String> = seeds.filter_map(|seed| attempt(seed).err()).collect();
    assert!(
        wrong.is_empty(),
        "{} are wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
