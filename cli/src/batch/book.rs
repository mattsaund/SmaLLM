//! The results of a job and its journal, kept in step.
//!
//! The file of results holds those of the first requests, in the order of the
//! requests, and whole lines only. So at any time it is the beginning of what it
//! will be in the end. A result that is ready before others that come before it
//! waits in the journal, where the tokens of unfinished answers are as well.
//!
//! What is written reaches the drive with [`Book::keep`], the results first. So
//! a power cut takes back what came after the last time, and what is left fits
//! together.
//!
//! A bit may flip in memory or on the drive, and an answer with another letter in
//! it looks as good as before. So each result has a checksum from the moment it
//! is made, which the journal keeps until the job is done. Each is held against
//! its own when a job goes on, and once more before it ends. A result that is
//! damaged is made again. Good ones after it wait in the journal until then.
//!
//! The model is much larger, and with a flipped bit it goes on to write fluent
//! text. So it may be checked as well ([`Book::guard`]), before what was made is
//! saved. The journal says up to where that went well. What comes after that is
//! made again when the program ends for whatever reason.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use smallm::model::IsWhole;
use smallm::{files, pulse};

use super::contexts::Contexts;
use super::journal::{Head, Journal, Notes, Past};
use super::lock::Locked;
use super::request::{Line, Lines};
use super::{Plan, reply, sum};
use crate::crc32::Sum;
use crate::failure::Failure;
use crate::server::http::InJob;

/// A request that someone works on.
struct AtWork {
    number: usize,
    job: Arc<InJob>,
    /// How many times in a row it had got nowhere before.
    tries: usize,
    /// How large its context was when it was begun.
    kept: u64,
}

/// A result as a line of the file, its end included, and the checksum that it
/// had when it was made.
struct Made {
    line: String,
    sum: Sum,
}

impl Made {
    fn new(mut result: String) -> Made {
        result.push('\n');
        let sum = Sum::of(result.as_bytes());
        Made { line: result, sum }
    }

    /// The result without the end of the line, as the journal has it.
    fn result(&self) -> &str {
        &self.line[..self.line.len() - 1]
    }
}

pub struct Book {
    results: Locked,
    /// The name of that file, as it was given.
    name: String,
    /// The checksums of the results in the file, those of the first requests.
    done: Vec<Sum>,
    /// Whether all of the file is on the drive.
    synced: bool,
    /// The file that says in the end what the results have to be.
    sum: Option<PathBuf>,
    journal: Journal,
    journal_path: PathBuf,
    head: Head,
    /// Results that wait for those of requests before them.
    waiting: BTreeMap<usize, Made>,
    at_work: Vec<AtWork>,
    /// What earlier runs left of requests that are still to be begun.
    pasts: BTreeMap<usize, Past>,
    /// Where the contexts of requests are kept that were begun before.
    contexts: Contexts,
    /// Requests whose contexts go once their results are safe.
    spent: Vec<usize>,
    /// How to check the model, if what is made counts only after that.
    guard: Option<Guard>,
}

struct Guard {
    is_whole: IsWhole,
    /// When the last check ended, and how long it took.
    checked: Instant,
    took: Duration,
}

/// How long a program that was just killed may take to let go of the job.
const ENDING: Duration = Duration::from_secs(3);

/// A check takes as long as a token of a large model. The next one waits for this
/// many times as long, so that they take 2 percent of the time at most.
const REST: u32 = 50;

/// Where the journal of the job with these results is.
pub fn journal_of(results: &Path) -> PathBuf {
    let mut name = results.as_os_str().to_os_string();
    name.push(".journal");
    PathBuf::from(name)
}

impl Book {
    /// Opens the results of the job that `plan` is, or begins them. `lines` are
    /// its requests. They are read as far as there are results of them.
    pub fn open(plan: &Plan, lines: &mut Lines) -> Result<Book, Failure> {
        let name = plan.results.display().to_string();
        let system = |error: io::Error| Failure::of_system(&name, &error);
        // What the last run said that the results are, if there was one that
        // got to its end.
        let said = match &plan.sum {
            Some(path) => sum::read(path, &name)?,
            None => None,
        };
        let results = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&plan.results)
            .map_err(system)?;
        let Some(mut results) = Locked::new(results, ENDING) else {
            return Err(Failure::later(format!(
                "{name} is in use: another program works on this job"
            )));
        };

        let journal_path = journal_of(&plan.results);
        let journal_error =
            |error: io::Error| Failure::of_system(&journal_path.display().to_string(), &error);
        let notes = Journal::past(&journal_path).map_err(journal_error)?;
        if let Some(notes) = notes.as_ref().filter(|notes| notes.head.job != plan.job) {
            let differences = match &notes.head.settings.differences(&plan.settings)[..] {
                [] => "another model or other settings".to_string(),
                differences => format!("other settings: {}", differences.join(", ")),
            };
            return Err(Failure::never(format!(
                "{} is from a job with {differences}. Use the same again, name another file for \
                 the results, or delete it",
                journal_path.display()
            )));
        }
        let Found { done, later } = match &notes {
            Some(notes) => check(&results, lines, notes, &name)?,
            None => look_over(&results, lines, said, &name)?,
        };
        let Notes {
            mut head,
            mut pasts,
            ..
        } = notes.unwrap_or_else(|| Notes {
            head: Head {
                job: plan.job.clone(),
                settings: plan.settings.clone(),
                time: plan.time,
                checks: plan.checks,
            },
            ..Notes::default()
        });
        // What the last run left counts, whichever way it was kept.
        head.checks = plan.checks;
        for (number, result) in later {
            pasts.entry(number).or_default().result = Some(result);
        }
        pasts.retain(|&number, _| number >= done.len());
        let contexts = Contexts::of(plan);
        for (&number, past) in &mut pasts {
            // The last run may have ended between saving a context and saying so.
            if past.tries > 0 && past.kept != contexts.size(number) {
                past.tries = 0;
            }
        }
        // Results that come after a damaged one are in the journal before they
        // go from the file. What a break left torn goes as well.
        let journal = Journal::write(&journal_path, &head, &done, &pasts).map_err(journal_error)?;
        // All of them are there by now, whatever they are called.
        let ours = [&plan.results, &plan.requests, &journal_path];
        let sum_is_ours = |path: &PathBuf| ours.iter().any(|ours| is_same(path, ours));
        if plan.sum.as_ref().is_some_and(sum_is_ours) {
            let message = "--sum needs a file of its own";
            return Err(Failure::never(message.to_string()));
        }
        let len = done.iter().map(|sum| sum.bytes).sum();
        if results.metadata().map_err(system)?.len() != len {
            results.set_len(len).map_err(system)?;
        }
        results.seek(SeekFrom::Start(len)).map_err(system)?;
        let mut waiting = BTreeMap::new();
        for (&number, past) in &mut pasts {
            waiting.extend(past.result.take().map(|result| (number, Made::new(result))));
        }
        let mut book = Book {
            results,
            name: name.clone(),
            done,
            synced: false,
            sum: plan.sum.clone(),
            journal,
            journal_path: journal_path.clone(),
            head,
            waiting,
            at_work: Vec::new(),
            pasts,
            contexts,
            spent: Vec::new(),
            guard: None,
        };
        book.catch_up().map_err(system)?;
        book.contexts.clean(|number| !book.has(number));
        Ok(book)
    }

    /// Has `is_whole` check the model from now on. It is whole at this time.
    pub fn guard(&mut self, is_whole: IsWhole) {
        self.contexts.guard(&is_whole);
        self.guard = Some(Guard {
            is_whole,
            checked: Instant::now(),
            took: Duration::ZERO,
        });
    }

    /// Checks the model. All that the journal says counts from then on.
    fn check_model(&mut self) -> io::Result<()> {
        let Some(guard) = &mut self.guard else {
            return Ok(());
        };
        let begun = Instant::now();
        if !(guard.is_whole)() {
            return Err(io::Error::other(
                "a bit of the model has flipped in memory. What was made since the last check \
                 does not count",
            ));
        }
        (guard.checked, guard.took) = (Instant::now(), begun.elapsed());
        self.journal.whole()
    }

    /// When the job began, in seconds since 1970.
    pub fn time(&self) -> u64 {
        self.head.time
    }

    /// How many requests have their results in the file, which are the first.
    pub fn written(&self) -> usize {
        self.done.len()
    }

    /// How many have a result, in the file or waiting for others before it.
    pub fn count(&self) -> usize {
        self.done.len() + self.waiting.len()
    }

    /// Whether request `number` has its result.
    pub fn has(&self, number: usize) -> bool {
        number < self.written() || self.waiting.contains_key(&number)
    }

    /// How many times in a row work on request `number` was begun by runs that
    /// ended before they got anywhere.
    pub fn tries(&self, number: usize) -> usize {
        self.pasts.get(&number).map_or(0, |past| past.tries)
    }

    /// The requests of which there are any.
    pub fn doubtful(&self) -> Vec<usize> {
        let doubtful = self.pasts.iter().filter(|(_, past)| past.tries > 0);
        doubtful.map(|(&number, _)| number).collect()
    }

    /// Takes note that work on request `number` begins. `seed` is for its
    /// answers, and no other request has it. Gives where their tokens go, with
    /// those that are there already.
    pub fn begin(&mut self, number: usize, seed: u64) -> io::Result<Arc<InJob>> {
        let past = self.pasts.remove(&number);
        let context = self.contexts.of_request(number, seed, past.is_some());
        let kept = self.contexts.size(number);
        let past = past.unwrap_or_default();
        let label = format!("request {}", number + 1);
        let job = Arc::new(InJob::new(label, seed, past.answers, context));
        self.journal.begun(number, kept)?;
        self.at_work.push(AtWork {
            number,
            job: Arc::clone(&job),
            tries: past.tries,
            kept,
        });
        Ok(job)
    }

    /// Takes the result of request `number`, a line without its end.
    pub fn finish(&mut self, number: usize, result: String) -> io::Result<()> {
        let made = Made::new(result);
        let done = self.at_work.iter().position(|work| work.number == number);
        let done = done.map(|at| self.at_work.swap_remove(at));
        if done.is_some_and(|work| work.job.context.is_some()) {
            self.spent.push(number);
        }
        self.pasts.remove(&number);
        if number != self.written() {
            self.journal.result(number, made.result())?;
        }
        self.waiting.insert(number, made);
        self.catch_up()?;
        match self.journal.is_long() {
            true => self.shorten(),
            false => Ok(()),
        }
    }

    /// Writes the results that wait for no other.
    fn catch_up(&mut self) -> io::Result<()> {
        while let Some(made) = self.waiting.remove(&self.written()) {
            self.results.write_all(made.line.as_bytes())?;
            self.synced = false;
            // A program that ends right here makes this result again, from the
            // tokens that it has of it.
            self.journal.done(self.written(), made.sum)?;
            self.done.push(made.sum);
        }
        Ok(())
    }

    /// Brings all there is to the drive: the results, and the tokens of the
    /// answers that are being written.
    pub fn sync(&mut self) -> io::Result<()> {
        self.sync_results()?;
        self.note_news()?;
        self.journal.sync()?;
        self.let_go();
        Ok(())
    }

    /// Deletes the contexts of requests whose results are safe.
    fn let_go(&mut self) {
        // With a guard, results count once the model was checked.
        if self.guard.is_none() || !self.journal.is_doubtful() {
            let spent = self.spent.drain(..);
            spent.for_each(|number| self.contexts.delete(number));
        }
    }

    /// The same, and has all of it count, for which the model may have to be
    /// checked. Where it was not long ago, that is left to the next time.
    pub fn keep(&mut self) -> io::Result<()> {
        self.sync_results()?;
        self.note_news()?;
        let is_time = |guard: &Guard| guard.checked.elapsed() >= guard.took * REST;
        if self.journal.is_doubtful() && self.guard.as_ref().is_some_and(is_time) {
            self.check_model()?;
        }
        self.journal.sync()?;
        self.let_go();
        Ok(())
    }

    /// The same, before the program ends with `status`, as it was asked to.
    pub fn stop(&mut self, status: u8) -> io::Result<()> {
        self.sync_results()?;
        self.note_news()?;
        if self.journal.is_doubtful() {
            self.check_model()?;
        }
        self.journal.stopped(status)?;
        self.journal.sync()?;
        self.let_go();
        Ok(())
    }

    /// Writes the tokens that came since the last time into the journal, and
    /// which contexts were saved.
    fn note_news(&mut self) -> io::Result<()> {
        for work in &mut self.at_work {
            for (answer, record) in work.job.records().iter().enumerate() {
                if let Some((from, tokens)) = record.take() {
                    self.journal.wrote(work.number, answer, from, &tokens)?;
                    work.tries = 0;
                }
            }
            let Some(context) = &work.job.context else {
                continue;
            };
            if context.take_news() {
                self.journal.kept(work.number)?;
                work.tries = 0;
            }
            if let Some(trouble) = context.take_trouble() {
                let label = &work.job.label;
                eprintln!("{label}: its context is not kept from here on: {trouble}");
            }
        }
        Ok(())
    }

    /// Whether anyone works on a request that got nowhere in earlier runs, and
    /// if so, whether it has got somewhere now. That is worth saving at once,
    /// as this run may end like those.
    pub fn in_doubt(&self) -> Option<bool> {
        let doubtful = self.at_work.iter().filter(|work| work.tries > 0);
        let news = |work: &AtWork| {
            let context = work.job.context.as_ref();
            context.is_some_and(|context| context.has_news())
                || work.job.records().iter().any(|record| record.has_news())
        };
        doubtful.map(news).reduce(|any, news| any || news)
    }

    fn sync_results(&mut self) -> io::Result<()> {
        if !self.synced {
            self.results.sync_data()?;
            self.synced = true;
        }
        Ok(())
    }

    /// Writes the journal anew with what still counts.
    fn shorten(&mut self) -> io::Result<()> {
        // It lets go of requests whose results must be safe before that.
        self.sync_results()?;
        let mut pasts = self.pasts.clone();
        for (&number, made) in &self.waiting {
            let result = made.result().to_string();
            pasts.entry(number).or_default().result = Some(result);
        }
        for work in &self.at_work {
            let records = work.job.records();
            let answers = records.iter().map(|record| {
                // They are all written here. One that comes in between is
                // written twice, at the same place.
                record.take();
                record.tokens()
            });
            let past = Past {
                tries: work.tries,
                kept: work.kept,
                answers: answers.collect(),
                result: None,
            };
            pasts.insert(work.number, past);
        }
        self.check_model()?;
        self.journal = Journal::write(&self.journal_path, &self.head, &self.done, &pasts)?;
        for work in &self.at_work {
            self.journal.begun(work.number, work.kept)?;
        }
        Ok(())
    }

    /// Takes back what the last run said that the results are, before they
    /// change.
    pub fn reopen(&self) -> Result<(), Failure> {
        self.sum.as_deref().map_or(Ok(()), sum::withdraw)
    }

    /// Ends the job, whose requests all have their results.
    pub fn close(&mut self) -> Result<(), Failure> {
        let system = |what: &str, error: io::Error| Failure::of_system(what, &error);
        let synced = self.sync_results().and_then(|()| self.check_model());
        synced.map_err(|error| system(&self.name, error))?;
        let damaged = self.read_back();
        if let Some(number) = damaged.map_err(|error| system(&self.name, error))? {
            // The journal knows what the results have to be, and stays.
            self.sync().map_err(|error| system(&self.name, error))?;
            return Err(Failure::later(format!(
                "{}: the result of request {} was damaged after it was made. The same command \
                 makes it again",
                self.name,
                number + 1
            )));
        }
        self.contexts.clean(|_| false);
        if let Some(path) = &self.sum {
            let all = self.done.iter().copied().fold(Sum::default(), Sum::then);
            sum::write(path, &self.name, all)?;
        }
        std::fs::remove_file(&self.journal_path)
            .and_then(|()| files::sync_folder_of(&self.journal_path))
            .map_err(|error| system(&self.journal_path.display().to_string(), error))
    }

    /// Holds the results in the file against their checksums. Gives the first
    /// request whose result is not what it was, if there is one.
    fn read_back(&mut self) -> io::Result<Option<usize>> {
        self.results.seek(SeekFrom::Start(0))?;
        let mut input = BufReader::new(&*self.results);
        let mut line = Vec::new();
        for (number, sum) in self.done.iter().enumerate() {
            pulse::beat();
            line.clear();
            (&mut input).take(sum.bytes).read_to_end(&mut line)?;
            if Sum::of(&line) != *sum {
                return Ok(Some(number));
            }
        }
        Ok(None)
    }
}

/// The results in a file that count.
#[derive(Default)]
struct Found {
    /// The checksums of the first ones.
    done: Vec<Sum>,
    /// Others, after one that does not count, by their requests.
    later: Vec<(usize, String)>,
}

/// Goes through the results in `file`, which `name` is the name of, along with
/// the requests they are for. `notes` are those of the job, which is not done.
/// A result counts if it has the checksum that they say. The notes of the last
/// ones may not have got to the drive, and those are made again as well.
fn check(file: &File, lines: &mut Lines, notes: &Notes, name: &str) -> Result<Found, Failure> {
    let system = |error: io::Error| Failure::of_system(name, &error);
    let mut input = BufReader::new(file);
    let mut found = Found::default();
    // Whether this is the line of this request for certain. After one that is
    // damaged and whose length is not known it may be another one.
    let mut in_step = true;
    for number in 0.. {
        pulse::beat();
        let known = notes.done.get(&number);
        let mut line = Vec::new();
        let read = match known {
            // What was damaged may be the end of the line.
            Some(sum) => (&mut input).take(sum.bytes).read_to_end(&mut line),
            None => input.read_until(b'\n', &mut line),
        };
        read.map_err(system)?;
        if line.is_empty() {
            break;
        }
        let counts = known.is_some_and(|sum| *sum == Sum::of(&line));
        let Some(request) = next_of(lines)? else {
            // Something that got there after the last result is cut off.
            match counts {
                true => return Err(too_many(name)),
                false => break,
            }
        };
        let text = String::from_utf8(line).unwrap_or_default();
        let result = text.strip_suffix('\n').unwrap_or_default();
        let is_of = match known {
            _ if counts => Some(reply::starts_as(result, &request.name)),
            // Its name may be what was damaged.
            Some(_) => None,
            None => reply::is_of(result, &request.name).filter(|_| in_step),
        };
        if is_of == Some(false) {
            return Err(of_others(name, number));
        }
        match counts {
            true if found.done.len() == number => found.done.extend(known),
            true => found.later.push((number, result.to_string())),
            false => {
                let torn = known.is_none_or(|sum| sum.bytes != text.len() as u64);
                if in_step && !torn {
                    eprintln!("request {}: its result was damaged", number + 1);
                }
                in_step &= !torn || is_of.is_some();
            }
        }
    }
    Ok(found)
}

/// The same for a job without notes: one that was done, and may have more
/// requests now. Its results count up to one that is damaged so that it shows.
/// `said` is what the last run said that all of them are.
fn look_over(
    file: &File,
    lines: &mut Lines,
    said: Option<Sum>,
    name: &str,
) -> Result<Found, Failure> {
    let system = |error: io::Error| Failure::of_system(name, &error);
    let mut input = BufReader::new(file);
    let mut found = Found::default();
    let mut all = Sum::default();
    let mut line = Vec::new();
    // A line of another job is no reason to stop before the end shows whether
    // that is damage.
    let mut wrong = None;
    loop {
        pulse::beat();
        line.clear();
        input.read_until(b'\n', &mut line).map_err(system)?;
        if line.is_empty() {
            break;
        }
        let number = found.done.len();
        // The first line tells a file of results from any other.
        if all.bytes == 0 && !reply::is_result(&line) {
            return Err(Failure::never(format!(
                "{name} is there already, and is no file of results"
            )));
        }
        let sum = Sum::of(&line);
        all = all.then(sum);
        if wrong.is_some() {
            continue;
        }
        let whole = line.strip_suffix(b"\n");
        let whole = whole.and_then(|line| std::str::from_utf8(line).ok());
        let Some(request) = next_of(lines)? else {
            wrong = Some(Err(too_many(name)));
            continue;
        };
        match whole.and_then(|line| reply::is_of(line, &request.name)) {
            Some(true) => found.done.push(sum),
            Some(false) => wrong = Some(Err(of_others(name, number))),
            // It is damaged, and what comes after it is made again as well.
            None => wrong = Some(Ok(())),
        }
    }
    if said.is_some_and(|said| said != all) {
        eprintln!("{name} is not what it was when the job was done, and is made again");
        return Ok(Found::default());
    }
    wrong.unwrap_or(Ok(())).map(|()| found)
}

/// Whether two paths lead to the same file.
fn is_same(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// The next request.
fn next_of(lines: &mut Lines) -> Result<Option<Line>, Failure> {
    let line = lines.read();
    line.map_err(|error| Failure::of_system("the requests", &error))
}

fn too_many(name: &str) -> Failure {
    Failure::never(format!("{name} has more results than there are requests"))
}

fn of_others(name: &str, number: usize) -> Failure {
    Failure::never(format!(
        "line {line} of {name} is not the result of request {line}: it is from other requests, \
         another model or other settings. Use those again, name another file, or delete it",
        line = number + 1
    ))
}
