//! `smallm batch`: answers a file of requests into a file of results, however
//! often that is broken off. The work is in `batch/`.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use smallm::convert::Conversion;
use smallm::gguf::open_files;
use smallm::pulse::{self, Pulse};
use smallm::sha256::Sha256;

use super::embed::POOLING;
use super::sound::{MMPROJ, MMPROJ_DEVICE, NO_MMPROJ_OFFLOAD};
use super::{
    CONTEXT_SPECS, DRAFT_SPECS, SAMPLER_SPECS, SESSION_SPECS, TEMPLATE_SPECS, load_to_run, serve,
};
use crate::args::{self, Args, Spec, value};
use crate::batch::request::{Line, Wanted};
use crate::batch::settings::{FILES, MODEL, Settings, shown};
use crate::batch::{self, Job, Plan, reply};
use crate::failure::{AGAIN, Failure};
use crate::server::http::{InJob, Request};
use crate::watch::{Kind, STALL_LIMIT, WATCH, stall_limit};
use crate::weights::{CHECK_WEIGHTS, Weights};
use crate::{config, models, term};

/// Seconds between two saves when the command line does not say.
const SAVE_EVERY: f64 = 5.0;

/// How long the last save may take once something hangs.
const LAST_SAVE: Duration = Duration::from_secs(2);

/// How many times a request may get nowhere when the command line does not say.
const TRIES: usize = 3;

const SPECS: [Spec; 11] = [
    value(
        "parallel",
        None,
        "Requests answered at once, each in a context of its own (default: 4)",
    ),
    value(
        "save-every",
        None,
        "Seconds between two saves, which is the most that a break can take back (default: 5)",
    ),
    value(
        "tries",
        None,
        "How many times in a row the program may end in the middle of a request, with nothing \
         more of its answer than before, until the request gets an error (default: 3)",
    ),
    value(
        "context-space",
        None,
        "Megabytes of the drive for what the model has come to in requests that an earlier run \
         had begun. The next run goes on from there and does not read their prompts again, which \
         may take longer than the power lasts (default: what it takes, 0 for none)",
    ),
    value(
        "sum",
        None,
        "A file that says what the results have to be, once every request has its own: their \
         CRC-32 and size as they were made, not as they are read back. 'cksum -a crc32b' prints \
         the same line for results that are whole",
    ),
    CHECK_WEIGHTS,
    STALL_LIMIT,
    POOLING,
    MMPROJ,
    MMPROJ_DEVICE,
    NO_MMPROJ_OFFLOAD,
];

/// Options that change how fast the answers come and not what they are. The
/// others belong to the job.
const HARMLESS: [&str; 17] = [
    "threads",
    "threads-batch",
    "cpus",
    "mlock",
    "device",
    "gpu-layers",
    "mmproj-device",
    "no-mmproj-offload",
    "parallel",
    "draft-max",
    "model-draft",
    "save-every",
    "tries",
    "context-space",
    "sum",
    "check-weights",
    "stall-limit",
];

fn specs() -> Vec<Spec> {
    SPECS
        .into_iter()
        .chain(SESSION_SPECS)
        .chain(CONTEXT_SPECS)
        .chain(TEMPLATE_SPECS)
        .chain(SAMPLER_SPECS)
        .chain(DRAFT_SPECS)
        .collect()
}

pub fn help() -> String {
    format!(
        "Usage: smallm batch <model> <requests> <results> [options]\n\n\
         Answers a file of requests, a JSON object a line, into a file of\n\
         results, in the same order. A line is one of OpenAI's batch files, with\n\
         a custom_id, a url and a body, or the body alone, such as\n\n\
         \x20 {{\"messages\": [{{\"role\": \"user\", \"content\": \"Hello\"}}]}}\n\n\
         The urls are /v1/chat/completions, /v1/completions, /v1/responses,\n\
         /v1/embeddings, /v1/rerank and /v1/systemone. A request that cannot be\n\
         answered gets an error for its result, and the job goes on.\n\n\
         The job may be stopped, killed or lose its power at any time. The same\n\
         command then goes on where it was, in the middle of an answer too, and\n\
         the results are those of a job that was never broken off, to the byte.\n\
         The number of threads may be another one each time. Until the job is\n\
         done, <results>.journal keeps what is not in the results yet, and a\n\
         checksum of each result that is. One that was damaged is made again.\n\
         For requests that were broken off <results>.context-N keeps what the\n\
         model has come to, so their prompts need not be read again.\n\n\
         The answers depend on the requests, the model and the options, and a run\n\
         with others does not go on with the job but says what differs. Options\n\
         come from the settings file too ('smallm config'), which a service without\n\
         a home folder does not have. SMALLM_CONFIG names it, or an empty file.\n\n\
         The program ends with one of these, or by a crash, after which the same\n\
         command goes on too:\n\n\
         \x20 0    every request has its result\n\
         \x20 1    it cannot work: a wrong option, a missing file, another job's results\n\
         \x20 75   it failed and may work the next time: a full drive, for example, a\n\
         \x20      bit that has flipped, or nothing that moved for as long as\n\
         \x20      --stall-limit says\n\
         \x20 129  stopped by SIGHUP, with all there is saved, as with the next two\n\
         \x20 130  stopped by Ctrl+C\n\
         \x20 143  stopped by SIGTERM\n\n\
         Once a second it tells systemd, or whatever else has the socket in\n\
         NOTIFY_SOCKET, how far it is and whether anything moves.\n\n\
         Options:\n{}",
        args::describe(&specs())
    )
}

/// The job, once there is something to save before the program ends.
static JOB: OnceLock<Arc<Job>> = OnceLock::new();

pub fn main(raw: impl Iterator<Item = String>) -> Result<(), Failure> {
    let args = Args::parse(raw, &specs()).map_err(Failure::never)?;
    let names = (args.positional(0), args.positional(1), args.positional(2));
    let (Some(name), Some(requests), Some(results)) = names else {
        let usage = "Usage: smallm batch <model> <requests> <results>";
        return Err(Failure::never(usage.to_string()));
    };
    if let Some(extra) = args.positional(3) {
        return Err(Failure::never(format!("unexpected argument '{extra}'")));
    }
    WATCH.start(stall_limit(&args).map_err(Failure::never)?, || {
        // Something hangs. What there is can be saved unless that is it.
        if let Some(job) = JOB.get() {
            std::thread::spawn(|| job.end(AGAIN));
            std::thread::sleep(LAST_SAVE);
        }
        term::leave(AGAIN)
    });
    let save_every: f64 = number(&args, "save-every")?.unwrap_or(SAVE_EVERY);
    if !(0.01..=86400.0).contains(&save_every) {
        let message = "--save-every is 0.01 to 86400 seconds";
        return Err(Failure::never(message.to_string()));
    }
    let model = models::locate(name).map_err(Failure::never)?;
    let id = models::name_of(&model);
    let found = models::find(name).map_err(Failure::never)?;
    // A service may have no such file, and then the same command is another job.
    let of_file = args.settings_of_files(&not_by_value());
    if !of_file.is_empty() {
        let one = |(name, value): &(&str, &str)| format!("{name} {}", shown(&[value]));
        let all: Vec<String> = of_file.iter().map(one).collect();
        eprintln!(
            "settings of {}: {}",
            config::path().display(),
            all.join(", ")
        );
    }
    let args = found.settle(&args);
    let model = found.path;
    let name = &*model.to_string_lossy();
    let loading = WATCH.begin(Kind::Loading, format!("loading {id}"));
    // This comes before anything is read from the model.
    let weights = match args.get("check-weights") {
        Some(path) => Some(Weights::verify(Path::new(path))?),
        None => None,
    };
    let settings = settings_of(&model, &id, &args)?;
    let plan = Plan {
        requests: PathBuf::from(requests),
        results: PathBuf::from(results),
        job: settings.name(),
        settings,
        time: now(),
        parallel: serve::parallel(&args)
            .map_err(Failure::never)?
            .unwrap_or(serve::PARALLEL),
        save_every: Duration::from_secs_f64(save_every),
        tries: number(&args, "tries")?.unwrap_or(TRIES).max(1),
        sum: args.get("sum").map(PathBuf::from),
        checks: weights.is_some(),
        contexts: number::<u64>(&args, "context-space")?
            .map_or(u64::MAX, |megabytes| megabytes.saturating_mul(1 << 20)),
    };
    term::before_the_end(|status| {
        WATCH.stopping();
        match JOB.get() {
            Some(job) => job.stop(status),
            None => term::leave(status),
        }
    });

    // Whether there is anything to do shows before the model is loaded.
    let Some(mut opened) = batch::open(&plan)? else {
        eprintln!("all requests have their results");
        return Ok(());
    };
    let (count, have) = opened.progress();
    match have {
        0 => eprintln!("{count} requests"),
        _ => eprintln!("{count} requests, {have} of them have their results"),
    }
    let time = opened.time();
    smallm::jinja::stop_clock_at(time as i64);
    let loaded = load_to_run(name, &args)?;
    let mut server = serve::open_model(&loaded.model, name, &args, true)?;
    server.made = found.made;
    server.model_id = id;
    if let Some(weights) = weights {
        let integrity = weights.watch(open_files())?;
        opened.guard(Arc::new(move || integrity.holds()));
    }
    drop(loading);
    WATCH.ready();
    let embeds = server.embedder.is_some();

    let answer = |line: &Line, job: &Arc<InJob>| {
        let wanted = match Wanted::read(line, embeds) {
            Ok(wanted) => wanted,
            Err(refused) => {
                let (code, message) = (refused.code, &refused.message);
                let result = reply::failed(&line.name, &refused.custom_id, code, message);
                return (result, false);
            }
        };
        let body = wanted.body.to_text().into_bytes();
        let request = Request::of_job(&wanted.path, body, Arc::clone(job));
        let mut response = Vec::new();
        // Writing to memory does not fail.
        let _ = server.route(&request, &mut response);
        reply::answered(line, &wanted.custom_id, &response, time)
    };
    let begun = |job: &Arc<Job>| {
        let _ = JOB.set(Arc::clone(job));
    };
    let done = opened.run(&plan, begun, &answer)?;
    let errors = match done.errors {
        0 => String::new(),
        errors => format!(", {errors} of them errors"),
    };
    eprintln!(
        "done: {count} requests, {} answered now{errors}",
        done.answered
    );
    Ok(())
}

/// A number that an option gives.
fn number<T: std::str::FromStr>(args: &Args, option: &str) -> Result<Option<T>, Failure> {
    args.number(option).map_err(Failure::never)
}

/// The time, in seconds since 1970. `SOURCE_DATE_EPOCH` stands for it if it is
/// set, as it does for programs whose output is to be the same every time.
fn now() -> u64 {
    let given = std::env::var("SOURCE_DATE_EPOCH");
    let given = given.ok().and_then(|given| given.parse().ok());
    given.unwrap_or_else(|| {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        now.map_or(0, |now| now.as_secs())
    })
}

/// The options that say how a job runs, or name a file whose contents count.
fn not_by_value() -> Vec<&'static str> {
    HARMLESS.into_iter().chain(FILES).collect()
}

/// All that the answers of this model with these options may depend on.
fn settings_of(model: &Path, id: &str, args: &Args) -> Result<Settings, Failure> {
    let contents = |path: &Path| {
        fingerprint(path).map_err(|error| Failure::of_system(&path.display().to_string(), &error))
    };
    let mut settings = Settings::default();
    let mut named = id.to_string();
    for file in models::files(model) {
        named = format!("{named} {}", contents(&file)?);
    }
    settings.add(MODEL, named);
    for (name, value) in args.settings(&not_by_value()) {
        settings.add(name, value.to_string());
    }
    for option in FILES {
        for given in args.all(option) {
            // Adapters come in lists, with how much of each is added.
            let is_list = matches!(option, "lora" | "control-vector");
            for entry in given.split(|c| is_list && c == ',') {
                let (path, scale) = match entry.rsplit_once(':') {
                    Some((path, scale)) if is_list && scale.parse::<f32>().is_ok() => (path, scale),
                    _ => (entry, ""),
                };
                let files = match option {
                    "mmproj" => vec![models::resolve(path).map_err(Failure::never)?],
                    "lora" if Conversion::is_adapter(Path::new(path)) => {
                        Conversion::files_of_adapter(Path::new(path)).to_vec()
                    }
                    _ => vec![PathBuf::from(path)],
                };
                for file in files {
                    settings.add(option, format!("{} {scale}", contents(&file)?));
                }
            }
        }
    }
    Ok(settings)
}

/// What tells a file from others: its size and what is in it. Of a large one
/// this reads the start, where a model says what it is, and pieces from all
/// over it, some of which another version of the same model has other weights
/// in. Several of those are read at a time, since each takes a drive or a
/// network a moment.
fn fingerprint(path: &Path) -> io::Result<String> {
    /// A file of this size is read whole.
    const SMALL: u64 = 4 << 20;
    const PIECE: usize = 4096;
    const PIECES: u64 = 256;
    /// Threads that read them.
    const READERS: usize = 8;
    let read = |file: &mut File, from: u64, bytes: &mut [u8]| -> io::Result<()> {
        file.seek(SeekFrom::Start(from))?;
        file.read_exact(bytes)?;
        pulse::beat();
        Ok(())
    };
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut hash = Sha256::new();
    hash.update(&len.to_le_bytes());
    let mut start = vec![0; len.min(SMALL) as usize];
    read(&mut file, 0, &mut start)?;
    hash.update(&start);
    if len > SMALL + PIECE as u64 {
        let step = (len - SMALL - PIECE as u64) / (PIECES - 1);
        let mut pieces = vec![0; PIECES as usize * PIECE];
        let mut places = (0..PIECES).map(|piece| SMALL + piece * step);
        let work = Pulse::current();
        std::thread::scope(|scope| {
            let mut readers = Vec::with_capacity(READERS);
            for share in pieces.chunks_mut(PIECES as usize * PIECE / READERS) {
                let places: Vec<u64> = places.by_ref().take(share.len() / PIECE).collect();
                let work = work.clone();
                let read = move || {
                    let _carries = Pulse::carry(work);
                    let mut file = File::open(path)?;
                    let mut pieces = places.into_iter().zip(share.chunks_exact_mut(PIECE));
                    pieces.try_for_each(|(from, bytes)| read(&mut file, from, bytes))
                };
                let thread = std::thread::Builder::new().name("smallm-name".to_string());
                readers.push(thread.spawn_scoped(scope, read)?);
            }
            let mut results = readers.into_iter().map(|reader| reader.join());
            results.try_for_each(|result| result.expect("reading does not panic"))
        })?;
        hash.update(&pieces);
    }
    Ok(hash.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A change shows wherever a piece is read, in what is read by one thread and
    /// by several, and the size counts.
    #[test]
    fn a_file_has_a_name_of_its_own() {
        let name = format!("smallm-fingerprint-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let mut bytes: Vec<u8> = (0..6_000_000u32).map(|n| (n / 1000) as u8).collect();
        let named = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            let pulse = Pulse::new();
            let _carries = Pulse::carry(Some(Arc::clone(&pulse)));
            let name = fingerprint(&path).unwrap();
            let reads = if bytes.len() > 5 << 20 { 257 } else { 1 };
            assert_eq!(pulse.beats(), reads);
            name
        };
        let first = named(&bytes);
        assert_eq!(first, named(&bytes));
        let small = 4 << 20;
        let step = (bytes.len() - small - 4096) / 255;
        let last = small + 255 * step + 4095;
        for place in [0, small - 1, small, small + 100 * step, last] {
            bytes[place] ^= 1;
            assert_ne!(first, named(&bytes), "{place}");
            bytes[place] ^= 1;
        }
        assert_eq!(first, named(&bytes));
        assert_ne!(first, named(&bytes[..bytes.len() - 1]));
        assert_ne!(named(&bytes[..1000]), named(&bytes[..1001]));
        std::fs::remove_file(&path).unwrap();
        assert!(fingerprint(&path).is_err());
    }
}
