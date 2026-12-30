//! Jobs whose answers are made up, broken off at every kind of moment.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::book::journal_of;
use super::request::Line;
use super::{Done, Failure, Plan, open, reply};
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
        Plan {
            requests,
            results: self.0.join("results.jsonl"),
            job: job.to_string(),
            time: 1_798_000_000,
            parallel: 3,
            save_every: Duration::from_millis(3),
            tries: 3,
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
        let token = token(line, place);
        if let Some(&before) = record.after(place, 1).first() {
            assert_eq!(before, token, "a token of another answer");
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
    std::fs::write(&plan.results, "my notes\n").unwrap();
    let notes = run(&plan, &slowly).unwrap_err();
    assert!(!notes.again && notes.message.contains("no file of results"));
    assert_eq!(read(&plan.results), b"my notes\n");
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
fn an_error_says_whether_to_try_again() {
    let missing = std::fs::read("/there/is/no/such/file").unwrap_err();
    let failure = Failure::from(format!("model.gguf: {missing}"));
    assert!(!failure.again, "{failure:?}");
    let message = "--device: there is no GPU '9'".to_string();
    assert!(!Failure::from(message).again);
    // A full drive, on systems that number their errors like Linux.
    if cfg!(target_os = "linux") {
        let full = std::io::Error::from_raw_os_error(28);
        assert!(Failure::from(format!("results: {full}")).again);
        assert!(Failure::of_system("results", &full).again);
    }
}
