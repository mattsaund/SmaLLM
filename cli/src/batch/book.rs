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

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use smallm::files;

use super::journal::{Head, Journal, Past};
use super::lock;
use super::reply;
use super::request::Lines;
use crate::failure::Failure;
use crate::server::http::InJob;

/// A request that someone works on.
struct AtWork {
    number: usize,
    job: Arc<InJob>,
    /// How many times in a row it had got nowhere before.
    tries: usize,
}

pub struct Book {
    results: File,
    /// How many requests have their results in the file.
    written: usize,
    /// Whether all of the file is on the drive.
    synced: bool,
    journal: Journal,
    journal_path: PathBuf,
    head: Head,
    /// Results that wait for those of requests before them.
    waiting: BTreeMap<usize, String>,
    at_work: Vec<AtWork>,
    /// What earlier runs left of requests that are still to be begun.
    pasts: BTreeMap<usize, Past>,
}

/// Where the journal of the job with these results is.
pub fn journal_of(results: &Path) -> PathBuf {
    let mut name = results.as_os_str().to_os_string();
    name.push(".journal");
    PathBuf::from(name)
}

impl Book {
    /// Opens the results at `path`, or begins them. `lines` are the requests of
    /// the job named `job`. They are read as far as there are results of them.
    /// A new job began at `time`.
    pub fn open(path: &Path, lines: &mut Lines, job: &str, time: u64) -> Result<Book, Failure> {
        let shown = path.display();
        let system = |error: io::Error| Failure::of_system(&format!("{shown}"), &error);
        let mut results = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(system)?;
        if !lock::take(&results) {
            return Err(Failure::later(format!(
                "{shown} is in use: another program works on this job"
            )));
        }
        let (written, len) = check(&results, lines, &shown.to_string())?;
        // A line that a break left torn is written again.
        if results.metadata().map_err(system)?.len() != len {
            results.set_len(len).map_err(system)?;
        }
        results.seek(SeekFrom::Start(len)).map_err(system)?;

        let journal_path = journal_of(path);
        let journal_error =
            |error: io::Error| Failure::of_system(&journal_path.display().to_string(), &error);
        let (head, mut pasts) = match Journal::past(&journal_path).map_err(journal_error)? {
            Some((head, _)) if head.job != job => {
                return Err(Failure::never(format!(
                    "{} is from a job with another model or other settings. Use those again, name \
                     another file for the results, or delete it",
                    journal_path.display()
                )));
            }
            Some(past) => past,
            None => {
                let job = job.to_string();
                (Head { job, time }, BTreeMap::new())
            }
        };
        pasts.retain(|&number, _| number >= written);
        let journal = Journal::write(&journal_path, &head, &pasts).map_err(journal_error)?;
        let mut waiting = BTreeMap::new();
        for (&number, past) in &mut pasts {
            waiting.extend(past.result.take().map(|result| (number, result)));
        }
        let mut book = Book {
            results,
            written,
            synced: false,
            journal,
            journal_path: journal_path.clone(),
            head,
            waiting,
            at_work: Vec::new(),
            pasts,
        };
        book.catch_up().map_err(system)?;
        Ok(book)
    }

    /// When the job began, in seconds since 1970.
    pub fn time(&self) -> u64 {
        self.head.time
    }

    /// How many requests have their results in the file.
    pub fn written(&self) -> usize {
        self.written
    }

    /// Whether request `number` has its result.
    pub fn has(&self, number: usize) -> bool {
        number < self.written || self.waiting.contains_key(&number)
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
    /// answers. Gives where their tokens go, with those that are there already.
    pub fn begin(&mut self, number: usize, seed: u64) -> io::Result<Arc<InJob>> {
        let past = self.pasts.remove(&number).unwrap_or_default();
        let label = format!("request {}", number + 1);
        let job = Arc::new(InJob::new(label, seed, past.answers));
        self.journal.begun(number)?;
        self.at_work.push(AtWork {
            number,
            job: Arc::clone(&job),
            tries: past.tries,
        });
        Ok(job)
    }

    /// Takes the result of request `number`, a line without its end.
    pub fn finish(&mut self, number: usize, result: String) -> io::Result<()> {
        self.at_work.retain(|work| work.number != number);
        self.pasts.remove(&number);
        if number != self.written {
            self.journal.result(number, &result)?;
        }
        self.waiting.insert(number, result);
        self.catch_up()?;
        match self.journal.is_long() {
            true => self.shorten(),
            false => Ok(()),
        }
    }

    /// Writes the results that wait for no other.
    fn catch_up(&mut self) -> io::Result<()> {
        while let Some(mut result) = self.waiting.remove(&self.written) {
            result.push('\n');
            self.results.write_all(result.as_bytes())?;
            self.written += 1;
            self.synced = false;
        }
        Ok(())
    }

    /// Brings all there is to the drive: the results, and the tokens of the
    /// answers that are being written.
    pub fn keep(&mut self) -> io::Result<()> {
        self.sync_results()?;
        self.note_news()?;
        self.journal.sync()
    }

    /// The same, before the program ends with `status`, as it was asked to.
    pub fn stop(&mut self, status: u8) -> io::Result<()> {
        self.sync_results()?;
        self.note_news()?;
        self.journal.stopped(status)?;
        self.journal.sync()
    }

    /// Writes the tokens that came since the last time into the journal.
    fn note_news(&mut self) -> io::Result<()> {
        for work in &mut self.at_work {
            for (answer, record) in work.job.records().iter().enumerate() {
                if let Some((from, tokens)) = record.take() {
                    self.journal.wrote(work.number, answer, from, &tokens)?;
                    work.tries = 0;
                }
            }
        }
        Ok(())
    }

    /// Whether anyone works on a request that got nowhere in earlier runs, and
    /// if so, whether it has got somewhere now. That is worth saving at once,
    /// as this run may end like those.
    pub fn in_doubt(&self) -> Option<bool> {
        let doubtful = self.at_work.iter().filter(|work| work.tries > 0);
        let news = |work: &AtWork| work.job.records().iter().any(|record| record.has_news());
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
        for (&number, result) in &self.waiting {
            pasts.entry(number).or_default().result = Some(result.clone());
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
                answers: answers.collect(),
                result: None,
            };
            pasts.insert(work.number, past);
        }
        self.journal = Journal::write(&self.journal_path, &self.head, &pasts)?;
        for work in &self.at_work {
            self.journal.begun(work.number)?;
        }
        Ok(())
    }

    /// Ends the job, whose requests all have their results.
    pub fn close(&mut self) -> io::Result<()> {
        self.sync_results()?;
        std::fs::remove_file(&self.journal_path)?;
        files::sync_folder_of(&self.journal_path)
    }
}

/// Goes through the results in `file`, which `shown` names, along with the
/// requests they are for. Returns how many there are, and how long the file is
/// with them. What comes after the last whole one does not count.
fn check(file: &File, lines: &mut Lines, shown: &str) -> Result<(usize, u64), Failure> {
    let mut input = BufReader::new(file);
    let (mut written, mut len) = (0, 0);
    loop {
        let mut result = Vec::new();
        let read = input.read_until(b'\n', &mut result);
        read.map_err(|error| Failure::of_system(shown, &error))?;
        let whole = result.strip_suffix(b"\n");
        let Some(whole) = whole.and_then(|line| std::str::from_utf8(line).ok()) else {
            break;
        };
        // The first line tells a file of results from any other.
        let is_result = whole.starts_with("{\"id\":\"batch_req_");
        if written == 0 && !is_result {
            return Err(Failure::never(format!(
                "{shown} is there already, and is no file of results"
            )));
        }
        let line = lines
            .read()
            .map_err(|error| Failure::of_system("the requests", &error))?;
        let Some(line) = line else {
            return Err(Failure::never(format!(
                "{shown} has more results than there are requests"
            )));
        };
        match reply::is_of(whole, &line.name) {
            Some(true) => {}
            Some(false) => {
                return Err(Failure::never(format!(
                    "line {} of {shown} is not the result of request {}: it is from other \
                     requests, another model or other settings. Use those again, name another \
                     file, or delete it",
                    written + 1,
                    line.number + 1
                )));
            }
            // It is damaged, and what comes after it is made again as well.
            None => {
                lines.put_back(line);
                break;
            }
        }
        written += 1;
        len += result.len() as u64;
    }
    Ok((written, len))
}
