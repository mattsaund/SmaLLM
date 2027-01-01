//! Jobs whose answers are made up, broken off at every kind of moment.

use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use super::book::{Book, journal_of};
use super::request::{Line, Lines};
use super::settings::Settings;
use super::{Done, Job, Plan, open, reply};
use crate::crc32::Sum;
use crate::failure::Failure;
use crate::server::http::InJob;
use smallm::json::Json;

/// A folder of its own for a test, which goes away with it.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let folder = format!("smallm-batch-{name}-{}", std::process::id());
        let folder = std::env::temp_dir().join(folder);
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        Folder(folder)
    }

    /// A job of `count` requests here, with other settings for each `job`.
    fn plan(&self, count: usize, job: &str) -> Plan {
        let requests = self.0.join("requests.jsonl");
        let line = |i: usize| match i % 5 {
            // Some lines are no requests, and some are empty.
            3 => format!("{{\"custom_id\": {i}}}\n\n"),
            _ => format!("{{\"custom_id\": \"r{i}\", \"prompt\": \"{i}\"}}\n"),
        };
        let text: String = (0..count).map(line).collect();
        std::fs::write(&requests, text).unwrap();
        let mut settings = Settings::default();
        settings.add("system", job.to_string());
        Plan {
            requests,
            results: self.0.join("results.jsonl"),
            job: job.to_string(),
            settings,
            time: 1_798_000_000,
            parallel: 3,
            save_every: Duration::from_millis(3),
            tries: 3,
            sum: None,
            checks: false,
            contexts: u64::MAX,
        }
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Token `place` of the answer to `line`, and how many there are.
fn token(line: &Line, place: usize) -> u32 {
    let seed = u64::from_str_radix(&line.name[..8], 16).unwrap() as usize;
    ((seed ^ (place * 40503)) % 1000) as u32
}

fn length(line: &Line) -> usize {
    line.number * 7 % 60
}

/// Writes an answer as a model would, a token at a time. `writes` is told
/// before each one.
fn answer(line: &Line, job: &Arc<InJob>, writes: &(dyn Fn(&Line) + Sync)) -> (String, bool) {
    answer_by(&|| true, line, job, writes)
}

/// The same with a model that writes other tokens while it is not `whole`.
fn answer_by(
    whole: &(dyn Fn() -> bool + Sync),
    line: &Line,
    job: &Arc<InJob>,
    writes: &(dyn Fn(&Line) + Sync),
) -> (String, bool) {
    let id = Json::string(line.number.to_string());
    if line.number % 5 == 3 {
        return (
            reply::failed(&line.name, &id, "invalid", "it asks for nothing"),
            false,
        );
    }
    let record = job.record(0);
    let mut text = String::new();
    for place in 0..length(line) {
        writes(line);
        let token = token(line, place) + u32::from(!whole());
        if let Some(&before) = record.after(place, 1).first() {
            assert!(before == token || !whole(), "a token of another answer");
        }
        record.wrote(place, token);
        text.push_str(&format!("{token} "));
    }
    let body = format!(
        "{{\"id\":\"cmpl-{}\",\"seed\":{},\"text\":\"{text}\"}}",
        9, job.seed
    );
    let response = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{body}");
    reply::answered(line, &id, response.as_bytes(), 1_798_000_000)
}

/// Runs a job to its end.
fn run(plan: &Plan, writes: &(dyn Fn(&Line) + Sync)) -> Result<Option<Done>, Failure> {
    let Some(opened) = open(plan)? else {
        return Ok(None);
    };
    let answer = |line: &Line, job: &Arc<InJob>| answer(line, job, writes);
    opened.run(plan, |_| {}, &answer).map(Some)
}

fn slowly(_: &Line) {
    std::thread::sleep(Duration::from_micros(40));
}

fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_default()
}

#[test]
fn a_job_gives_a_result_for_each_request() {
    let folder = Folder::new("whole");
    let plan = folder.plan(40, "a");
    let done = run(&plan, &slowly).unwrap().unwrap();
    let expected = Done {
        requests: 40,
        answered: 40,
        errors: 8,
    };
    assert_eq!(done, expected);
    let results = String::from_utf8(read(&plan.results)).unwrap();
    assert_eq!(results.lines().count(), 40);
    for (number, line) in results.lines().enumerate() {
        let result = Json::parse(line).unwrap();
        let id = result.get("custom_id").and_then(Json::as_str);
        assert_eq!(id, Some(&number.to_string()[..]));
    }
    assert!(!journal_of(&plan.results).exists());

    // There is nothing left to do, until there are more requests.
    assert_eq!(run(&plan, &slowly).unwrap(), None);
    let more = folder.plan(50, "a");
    let done = run(&more, &slowly).unwrap().unwrap();
    assert_eq!((done.requests, done.answered), (50, 10));
    let longer = String::from_utf8(read(&plan.results)).unwrap();
    assert!(longer.starts_with(&results));

    // Other settings are another job, and other requests are too.
    let other = run(&folder.plan(50, "b"), &slowly).unwrap_err();
    assert!(
        !other.again && other.message.contains("other settings"),
        "{other:?}"
    );
    let fewer = run(&folder.plan(30, "a"), &slowly).unwrap_err();
    assert!(
        !fewer.again && fewer.message.contains("more results"),
        "{fewer:?}"
    );
    // A file that is no file of results is left alone.
    for text in ["my notes\n", "my notes"] {
        std::fs::write(&plan.results, text).unwrap();
        let notes = run(&plan, &slowly).unwrap_err();
        assert!(!notes.again && notes.message.contains("no file of results"));
        assert_eq!(read(&plan.results), text.as_bytes());
    }
}

/// What the drive had at some moment of a job: its results and its journal.
type Moment = (Vec<u8>, Option<Vec<u8>>);

#[test]
fn a_job_goes_on_from_any_moment() {
    let folder = Folder::new("broken");
    let plan = folder.plan(60, "a");
    let journal = journal_of(&plan.results);
    let moments: Mutex<Vec<Moment>> = Mutex::new(Vec::new());
    // Each few tokens someone looks at the drive. What a program had written
    // when it was killed is there.
    let count = AtomicUsize::new(0);
    let look = |_: &Line| {
        std::thread::sleep(Duration::from_micros(40));
        if count.fetch_add(1, Ordering::Relaxed) % 37 == 0 {
            // The journal first: what is in the results by then is what lies
            // ahead of it.
            let journal = std::fs::read(&journal).ok();
            let moment = (read(&plan.results), journal);
            moments.lock().unwrap().push(moment);
        }
    };
    run(&plan, &look).unwrap();
    let whole = read(&plan.results);
    let moments = moments.into_inner().unwrap();
    assert!(moments.len() > 20, "{} moments", moments.len());

    let mut went_on = 0;
    for (number, (results, kept)) in moments.iter().enumerate() {
        // A power cut takes the ends of the files, each its own part.
        for cut in 0..4 {
            let shorter = |bytes: &[u8], by: usize| {
                let gone = bytes.len() * by * (number % 7 + 1) / 97;
                bytes[..bytes.len() - gone.min(bytes.len())].to_vec()
            };
            std::fs::write(&plan.results, shorter(results, cut % 2)).unwrap();
            match kept {
                Some(kept) => std::fs::write(&journal, shorter(kept, cut / 2)).unwrap(),
                None => drop(std::fs::remove_file(&journal)),
            }
            let done = run(&plan, &|_| {}).unwrap().unwrap();
            assert_eq!(read(&plan.results), whole, "moment {number}, cut {cut}");
            assert!(!journal.exists());
            went_on += usize::from(done.answered < 60);
        }
    }
    assert!(went_on > moments.len(), "{went_on}");

    // A job with other settings says so, and leaves all of it as it is.
    let (results, kept) = moments.iter().find(|(_, kept)| kept.is_some()).unwrap();
    std::fs::write(&plan.results, results).unwrap();
    std::fs::write(&journal, kept.as_ref().unwrap()).unwrap();
    let other = run(&folder.plan(60, "b"), &|_| {}).unwrap_err();
    let says = "other settings: --system was a and is b.";
    assert!(!other.again && other.message.contains(says), "{other:?}");
    assert_eq!(read(&plan.results), *results);
    assert_eq!(read(&journal), *kept.as_ref().unwrap());

    // Zeros where the drive kept a block from being written, and a bit that
    // was flipped.
    let middle = whole.len() / 2;
    for damage in [&[0; 100][..], b"\"", b"\n"] {
        let mut results = whole.clone();
        results[middle..middle + damage.len()].copy_from_slice(damage);
        std::fs::write(&plan.results, &results).unwrap();
        run(&plan, &|_| {}).unwrap();
        assert_eq!(read(&plan.results), whole);
    }
}

/// Flips the lowest bit of the first digit after `from`, so that a line of JSON
/// goes on being one.
fn flip_digit(bytes: &mut [u8], from: usize) {
    let digit = bytes[from..].iter().position(u8::is_ascii_digit).unwrap();
    bytes[from + digit] ^= 1;
}

/// Where each line of `bytes` begins.
fn starts(bytes: &[u8]) -> Vec<usize> {
    let lines = bytes.split_inclusive(|&byte| byte == b'\n');
    lines
        .scan(0, |at, line| {
            *at += line.len();
            Some(*at - line.len())
        })
        .collect()
}

#[test]
fn a_damaged_result_is_made_again_and_no_other() {
    let folder = Folder::new("flipped");
    let plan = folder.plan(60, "a");
    let journal = journal_of(&plan.results);
    // What the drive has in the middle of the job.
    let middle: Mutex<Option<Moment>> = Mutex::new(None);
    let look = |line: &Line| {
        slowly(line);
        let mut middle = middle.lock().unwrap();
        if line.number >= 40 && middle.is_none() {
            // The results are in the order of the requests, so a slow one may hold up many
            // others. Each is in its file a moment before the journal says so.
            let (results, kept) = (read(&plan.results), read(&journal));
            let noted = String::from_utf8_lossy(&kept).matches("{\"done\":").count();
            if starts(&results).len() > 25 && noted >= starts(&results).len() {
                *middle = Some((results, Some(kept)));
            }
        }
    };
    run(&plan, &look).unwrap();
    let whole = read(&plan.results);
    let (results, kept) = middle.into_inner().unwrap().unwrap();
    let kept = kept.unwrap();
    let lines = starts(&results);
    assert!(lines.len() > 25, "{} results", lines.len());

    // Which requests are answered when the job goes on from there.
    let answered = |results: &[u8], kept: &[u8]| {
        std::fs::write(&plan.results, results).unwrap();
        std::fs::write(&journal, kept).unwrap();
        let numbers = Mutex::new(Vec::new());
        let answer = |line: &Line, job: &Arc<InJob>| {
            numbers.lock().unwrap().push(line.number);
            answer(line, job, &|_| {})
        };
        let opened = open(&plan).unwrap().unwrap();
        opened.run(&plan, |_| {}, &answer).unwrap();
        assert!(read(&plan.results) == whole && !journal.exists());
        let mut numbers = numbers.into_inner().unwrap();
        numbers.sort();
        numbers
    };
    let left = answered(&results, &kept);
    assert!(left.iter().all(|&number| number >= lines.len()), "{left:?}");

    // One letter of an answer is another one, or the name of its request, how
    // the line begins, or its end. One that had waited for others may be in the
    // journal still.
    let mut computed = 0;
    for (number, &from) in lines.iter().enumerate() {
        let end = lines.get(number + 1).map_or(results.len(), |&next| next) - 1;
        let places = [(end - 40, 1), (from + 18, 1), (from, 32), (end, 4)];
        let (at, bit) = places[number % 4];
        let mut damaged = results.clone();
        damaged[at] ^= bit;
        let numbers = answered(&damaged, &kept);
        let others: Vec<usize> = numbers.iter().copied().filter(|&n| n != number).collect();
        assert_eq!(others, left, "request {number}");
        computed += numbers.len() - others.len();
    }
    // How many depends on how the threads took turns.
    assert!(computed > 0);
    // Two of them, one right after the other, and the last ones are gone.
    let mut damaged = results.clone();
    flip_digit(&mut damaged, lines[4] + 60);
    flip_digit(&mut damaged, lines[5] + 60);
    damaged.truncate(lines[20] + 9);
    let numbers = answered(&damaged, &kept);
    let gone = |&number: &usize| number == 4 || number == 5 || number >= 20;
    assert!(numbers.iter().all(gone), "{numbers:?}");

    // A flipped bit in the journal costs one result at most.
    for (number, from) in starts(&kept).into_iter().enumerate() {
        let mut damaged = kept.clone();
        damaged[from + 25] ^= 2;
        let numbers = answered(&results, &damaged);
        assert!(
            numbers.len() <= left.len() + 1,
            "line {number}: {numbers:?}"
        );
    }
}

#[test]
fn a_result_that_is_damaged_during_the_job_does_not_stay() {
    let folder = Folder::new("meanwhile");
    let plan = folder.plan(40, "a");
    let damage = |line: &Line| {
        slowly(line);
        if line.number == 30 {
            let mut results = std::fs::OpenOptions::new()
                .write(true)
                .open(&plan.results)
                .unwrap();
            // In the time of the first result, which was made long before.
            let at = String::from_utf8(read(&plan.results)).unwrap();
            let at = at.find("\"seed\":").unwrap() + 7;
            results.seek(SeekFrom::Start(at as u64)).unwrap();
            results.write_all(b"0").unwrap();
        }
    };
    let failure = run(&plan, &damage).unwrap_err();
    assert!(
        failure.again && failure.message.contains("request 1 was damaged"),
        "{failure:?}"
    );
    let done = run(&plan, &slowly).unwrap().unwrap();
    assert_eq!(done.answered, 1);
    let results = read(&plan.results);
    std::fs::remove_file(&plan.results).unwrap();
    run(&plan, &slowly).unwrap();
    assert!(results == read(&plan.results));
}

#[test]
fn the_checksum_is_that_of_what_was_made() {
    let folder = Folder::new("sum");
    let sum = folder.0.join("results.sum");
    let with = |plan: Plan| Plan {
        sum: Some(sum.clone()),
        ..plan
    };
    let plan = with(folder.plan(20, "a"));
    let line = |results: &[u8]| {
        let Sum { crc, bytes } = Sum::of(results);
        format!("{crc} {bytes} {}\n", plan.results.display())
    };
    run(&plan, &slowly).unwrap();
    let whole = read(&plan.results);
    let said = || std::fs::read_to_string(&sum).unwrap();
    assert_eq!(said(), line(&whole));
    assert_eq!(run(&plan, &slowly).unwrap(), None);
    assert_eq!(said(), line(&whole));

    // It is not there while there is something left to do.
    let more = with(folder.plan(30, "a"));
    let gone = |_: &Line| assert!(!sum.exists());
    let done = run(&more, &gone).unwrap().unwrap();
    assert_eq!(done.answered, 10);
    let longer = read(&plan.results);
    assert!(longer.starts_with(&whole) && said() == line(&longer));

    // Results that are not what it says are made again, all of them, since
    // nobody knows which ones are good.
    for place in [80, longer.len() / 2] {
        let mut damaged = longer.clone();
        flip_digit(&mut damaged, place);
        std::fs::write(&plan.results, &damaged).unwrap();
        let done = run(&more, &slowly).unwrap().unwrap();
        assert_eq!(done.answered, 30);
        assert!(read(&plan.results) == longer && said() == line(&longer));
    }
    // If it is damaged itself, or about other results, it says nothing.
    let of_others = line(&whole).replace("results.jsonl", "others.jsonl");
    for damaged in [line(&longer).replacen(' ', "x ", 1), of_others] {
        std::fs::write(&sum, damaged).unwrap();
        assert_eq!(run(&more, &slowly).unwrap(), None);
        assert_eq!(said(), line(&longer));
    }

    // A file that is something else is left alone.
    std::fs::write(&sum, "my notes\n").unwrap();
    let notes = run(&more, &slowly).unwrap_err();
    assert!(!notes.again && notes.message.contains("no checksum"));
    assert_eq!(said(), "my notes\n");
    // So are the files of the job itself, whatever they are called.
    let folder_again = folder.0.join("..").join(folder.0.file_name().unwrap());
    for name in ["results.jsonl", "requests.jsonl", "results.jsonl.journal"] {
        for results in [Some(&longer), None] {
            match results {
                Some(results) => std::fs::write(&plan.results, results).unwrap(),
                None => std::fs::remove_file(&plan.results).unwrap(),
            }
            let same = Plan {
                sum: Some(folder_again.join(name)),
                ..folder.plan(31, "a")
            };
            let requests = read(&same.requests);
            let failure = run(&same, &slowly).unwrap_err();
            assert!(!failure.again, "{name}: {failure:?}");
            assert!(read(&plan.results) == *results.unwrap_or(&Vec::new()));
            assert!(read(&same.requests) == requests);
        }
    }
}

#[test]
fn a_request_that_ends_the_program_is_given_up() {
    let folder = Folder::new("poison");
    let plan = folder.plan(12, "a");
    run(&plan, &|_| {}).unwrap();
    let whole = String::from_utf8(read(&plan.results)).unwrap();
    std::fs::remove_file(&plan.results).unwrap();

    // Request 6 ends the program as soon as it is begun: what is on the drive
    // then is all that the next run has.
    let journal = journal_of(&plan.results);
    let ends = |line: &Line| assert_ne!(line.number, 6, "the end of the program");
    let mut runs = 0;
    let done = loop {
        runs += 1;
        assert!(runs < 20);
        let result = std::panic::catch_unwind(|| run(&plan, &ends));
        if let Ok(done) = result {
            break done.unwrap().unwrap();
        }
        assert!(journal.exists());
    };
    assert_eq!(runs, 4);
    assert_eq!(done.errors, 1);
    let results = String::from_utf8(read(&plan.results)).unwrap();
    for (number, (line, before)) in results.lines().zip(whole.lines()).enumerate() {
        match number {
            6 => assert!(
                line.contains("\"gave_up\"") && line.contains("\"r6\""),
                "{line}"
            ),
            _ => assert_eq!(line, before),
        }
    }
    assert_eq!(results.lines().count(), 12);
}

/// A run that ends as soon as it has saved a context cannot say so any more. The
/// request got on all the same, which the next run sees on the drive.
#[test]
fn a_saved_context_counts_without_a_note() {
    let folder = Folder::new("unsaid");
    let plan = folder.plan(12, "a");
    let context = PathBuf::from(format!("{}.context-6", plan.results.display()));
    let ends = |line: &Line| assert_ne!(line.number, 6, "the end of the program");
    let mut runs: usize = 0;
    let done = loop {
        runs += 1;
        assert!(runs < 20);
        if let Ok(done) = std::panic::catch_unwind(|| run(&plan, &ends)) {
            break done.unwrap().unwrap();
        }
        // Each of the first five leaves one more part, which is its length and as many
        // bytes. Those after them break off before they write a length.
        let parts = runs.min(5);
        let mut file = vec![0; 16];
        file.extend([4u8, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4].repeat(parts));
        file.extend([0; 8].repeat(runs - parts));
        std::fs::write(&context, file).unwrap();
    };
    assert_eq!((runs, done.errors), (5 + 3 + 1, 1));
    assert!(!context.exists());
}

/// A context is kept for a request that was broken off, and for no other. It goes
/// with the result, and not before that is safe.
#[test]
fn contexts_are_kept_for_what_broke_off() {
    let folder = Folder::new("contexts");
    let plan = Plan {
        parallel: 2,
        // Nothing is saved but where a test says so.
        save_every: Duration::from_secs(3600),
        ..folder.plan(12, "a")
    };
    let results = plan.results.display().to_string();
    let of = |number: usize| PathBuf::from(format!("{results}.context-{number}"));
    let left = || -> Vec<usize> { (0..40).filter(|&number| of(number).exists()).collect() };
    let mut lines = Lines::open(&plan.requests, &plan.job).unwrap();
    let lines: Vec<Line> = std::iter::from_fn(|| lines.read().unwrap()).collect();
    let result = |number: usize, job: &Arc<InJob>| answer(&lines[number], job, &|_| {}).0;

    // The first run begins four, of which one gets its result.
    let mut book = open(&plan).unwrap().unwrap().book;
    for number in [0, 1, 4, 5] {
        let job = book.begin(number, 100 + number as u64).unwrap();
        assert!(job.context.is_none(), "request {number}");
        if number == 0 {
            book.finish(0, result(0, &job)).unwrap();
        }
    }
    book.sync().unwrap();
    drop(book);
    // Two were saved, and one of a request that the journal knows nothing of.
    // The others are of no use.
    for number in [0, 1, 4, 7] {
        std::fs::write(of(number), "a context").unwrap();
    }
    let partial = PathBuf::from(format!("{}.part", of(1).display()));
    let notes = PathBuf::from(format!("{results}.context-of-mine"));
    for file in [&partial, &notes] {
        std::fs::write(file, "a part").unwrap();
    }

    let mut book = open(&plan).unwrap().unwrap().book;
    assert_eq!((book.count(), left()), (1, vec![1, 4, 7]));
    assert!(!partial.exists() && notes.exists());
    let context = |book: &mut Book, number: usize| {
        let job = book.begin(number, 100 + number as u64).unwrap();
        let path = job.context.as_ref().map(|kept| kept.path().to_path_buf());
        (path, job)
    };
    let mut jobs = Vec::new();
    for (number, has) in [(1, true), (4, true), (5, true), (7, true), (9, false)] {
        let (path, job) = context(&mut book, number);
        assert_eq!(path, has.then(|| of(number)));
        jobs.push((number, job));
    }
    // They stay until the results are on the drive.
    for (number, job) in jobs.iter().filter(|(number, _)| [1, 7].contains(number)) {
        book.finish(*number, result(*number, job)).unwrap();
        assert_eq!(left(), [1, 4, 7]);
    }
    book.keep().unwrap();
    assert_eq!(left(), [4]);
    drop(book);

    // Without room for them there are none, nor any that were there before.
    let without = Plan {
        contexts: 0,
        ..plan
    };
    let mut book = open(&without).unwrap().unwrap().book;
    assert_eq!(left(), []);
    assert_eq!(context(&mut book, 4).0, None);
    drop(book);
    std::fs::write(of(4), "a context").unwrap();
    std::fs::remove_file(&without.results).unwrap();
    std::fs::remove_file(journal_of(&without.results)).unwrap();
    run(&folder.plan(12, "a"), &slowly).unwrap();
    assert_eq!(left(), []);
}

/// With checks of the model, a result is safe once one went well after it.
#[test]
fn contexts_wait_for_the_check_of_the_model() {
    let folder = Folder::new("doubt");
    let plan = Plan {
        checks: true,
        save_every: Duration::from_secs(3600),
        ..folder.plan(6, "a")
    };
    let path = PathBuf::from(format!("{}.context-1", plan.results.display()));
    let mut opened = open(&plan).unwrap().unwrap();
    opened.guard(Arc::new(|| {
        std::thread::sleep(Duration::from_millis(20));
        true
    }));
    std::fs::write(&path, "a context").unwrap();
    let mut book = opened.book;
    assert!(book.begin(1, 5).unwrap().context.is_some());
    book.finish(1, "{}".to_string()).unwrap();
    // The first check comes at once. It leaves a rest of fifty times as long.
    book.keep().unwrap();
    assert!(!path.exists());
    std::fs::write(&path, "a context").unwrap();
    assert!(book.begin(1, 5).unwrap().context.is_some());
    book.finish(1, "{}".to_string()).unwrap();
    book.keep().unwrap();
    assert!(path.exists());
    book.stop(143).unwrap();
    assert!(!path.exists());
}

#[test]
fn two_programs_do_not_work_on_one_job() {
    let folder = Folder::new("two");
    let plan = folder.plan(5, "a");
    let first = open(&plan).unwrap().unwrap();
    let second = match open(&plan) {
        Err(failure) => failure,
        // Not every system has such locks.
        Ok(_) if cfg!(not(any(unix, windows))) || cfg!(target_os = "solaris") => return,
        Ok(_) => panic!("both have it"),
    };
    assert!(
        second.again && second.message.contains("in use"),
        "{second:?}"
    );
    drop(first);
    assert!(open(&plan).unwrap().is_some());
}

#[test]
fn what_a_damaged_model_made_does_not_count() {
    let folder = Folder::new("model");
    let plan = Plan {
        checks: true,
        // The thread that saves would end the program.
        save_every: Duration::from_secs(3600),
        ..folder.plan(60, "a")
    };
    let tokens = AtomicUsize::new(0);
    let count = |_: &Line| {
        tokens.fetch_add(1, Ordering::Relaxed);
    };
    run(&plan, &count).unwrap();
    let (whole, tokens) = (read(&plan.results), tokens.into_inner());

    let mut kept = 0;
    for flips_at in (0..tokens).step_by(83) {
        std::fs::remove_file(&plan.results).unwrap();
        // From this token on the model is another one.
        let written = Arc::new(AtomicUsize::new(0));
        let is_whole = {
            let written = Arc::clone(&written);
            move || written.load(Ordering::Relaxed) <= flips_at
        };
        let job: OnceLock<Arc<Job>> = OnceLock::new();
        let writes = |_: &Line| {
            if written.fetch_add(1, Ordering::Relaxed) % 40 == 39 {
                // This fails once the model is damaged.
                let job = job.get().unwrap();
                let saved = job.state().book.keep();
                assert!(saved.is_ok() || !is_whole());
            }
        };
        let mut opened = open(&plan).unwrap().unwrap();
        opened.guard(Arc::new(is_whole.clone()));
        let answer = |line: &Line, job: &Arc<InJob>| answer_by(&is_whole, line, job, &writes);
        let begun = |begun: &Arc<Job>| drop(job.set(Arc::clone(begun)));
        let failure = opened.run(&plan, begun, &answer).unwrap_err();
        assert!(failure.again && failure.message.contains("flipped"));
        drop(job);

        // Started again, the program has a model that is whole.
        let done = run(&plan, &slowly).unwrap().unwrap();
        assert!(read(&plan.results) == whole, "{flips_at} of {tokens}");
        kept += plan_len(&whole) - done.answered;
    }
    assert!(kept > 60, "{kept}");
}

/// How many results there are.
fn plan_len(results: &[u8]) -> usize {
    results.iter().filter(|&&byte| byte == b'\n').count()
}
