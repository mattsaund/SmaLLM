//! A file of requests answered into a file of results, for `smallm batch`.
//!
//! | File         | Role                                                    |
//! |--------------|---------------------------------------------------------|
//! | `request.rs` | The requests, a line each.                              |
//! | `reply.rs`   | A response of the server as a line of results.          |
//! | `journal.rs` | What is kept beside the results while the job runs.     |
//! | `book.rs`    | The results and the journal, kept in step.              |
//! | `lock.rs`    | Keeps two programs from working on the same job.        |
//!
//! A job may take hours or days, and what it runs on may freeze, be stopped or
//! lose its power meanwhile. The same command then goes on where it was, in the
//! middle of an answer if need be. The results are what they would have been
//! without the break, to the byte. That rests on three things:
//!
//! - **An answer depends on its request, the model and the settings alone.** Its
//!   seed comes from the request. The prompt is read in the same batches each
//!   time ([`Options::exact`]), and tokens that are written along with those of
//!   other requests come out as they would alone.
//! - **The tokens of an unfinished answer are kept**, every few seconds. The
//!   next run takes them as guesses, up to 15 at a time, and checks them
//!   (`generate/record.rs`). So one that broke off elsewhere, such as on a GPU,
//!   may be gone on with too.
//! - **What is kept is in order.** See `book.rs`.
//!
//! A request that ends the program each time it is begun, such as one that needs
//! more memory than there is, would keep a job from ever being done. So
//! requests that got nowhere are begun again one at a time, before the others,
//! and after a few tries one gets an error for its result.
//!
//! [`Options::exact`]: smallm::generate::Options::exact

pub mod book;
mod journal;
mod lock;
pub mod reply;
pub mod request;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::io;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use smallm::json::Json;

use crate::server::http::InJob;
use crate::term;
use book::Book;
use request::{Line, Lines, digest};

/// The status of a program that failed and may do better the next time:
/// `EX_TEMPFAIL` of `sysexits.h`.
pub const AGAIN: u8 = 75;

/// How many requests may be done before one that others wait for.
const AHEAD: usize = 256;

/// How often a request that got nowhere before is looked at.
const DOUBT: Duration = Duration::from_millis(100);

/// How often the terminal is told how far the job is, at most.
const TOLD_EVERY: Duration = Duration::from_secs(10);

/// Why a job is not done.
#[derive(Debug)]
pub struct Failure {
    pub message: String,
    /// Whether it may work the next time without any change.
    pub again: bool,
}

impl Failure {
    /// One that stays until someone changes something.
    pub fn never(message: String) -> Failure {
        Failure {
            message,
            again: false,
        }
    }

    pub fn later(message: String) -> Failure {
        Failure {
            message,
            again: true,
        }
    }

    /// What the system said about `what`.
    pub fn of_system(what: &str, error: &io::Error) -> Failure {
        use io::ErrorKind::{
            InvalidInput, IsADirectory, NotADirectory, NotFound, PermissionDenied,
        };
        let stays = [
            InvalidInput,
            IsADirectory,
            NotADirectory,
            NotFound,
            PermissionDenied,
        ];
        Failure {
            message: format!("{what}: {error}"),
            again: !stays.contains(&error.kind()),
        }
    }
}

impl From<String> for Failure {
    /// Errors that come as text name what the system said, if it did, and end
    /// with its number.
    fn from(message: String) -> Failure {
        let number = message.rsplit_once("(os error ").and_then(|(_, rest)| {
            let digits = rest.split(')').next()?;
            digits.parse().ok()
        });
        let again = number.is_some_and(|number| {
            let error = io::Error::from_raw_os_error(number);
            Failure::of_system("", &error).again
        });
        Failure { message, again }
    }
}

/// What a job is and how it runs.
pub struct Plan {
    /// The files of requests and of results.
    pub requests: PathBuf,
    pub results: PathBuf,
    /// A name that only this model with these settings has.
    pub job: String,
    /// When it begins, unless it did before.
    pub time: u64,
    /// Requests that are worked on at once.
    pub parallel: usize,
    /// How often what is done is brought to the drive.
    pub save_every: Duration,
    /// How many times in a row a request may get nowhere.
    pub tries: usize,
}

/// Answers a request. Gives its line of results, and whether that is an answer
/// rather than an error.
pub type Answer<'a> = dyn Fn(&Line, &Arc<InJob>) -> (String, bool) + Sync + 'a;

/// What a job did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Done {
    /// How many requests there are, and how many of them this run answered.
    pub requests: usize,
    pub answered: usize,
    /// How many of those got an error.
    pub errors: usize,
}

/// A job that runs.
struct State {
    book: Book,
    lines: Lines,
    /// Lines that were read and wait for their turn.
    next: VecDeque<Line>,
    /// How many requests were begun.
    begun: usize,
    done: Done,
    told: Instant,
    /// Nobody works on it any more.
    over: bool,
}

/// A job, shared by those who work on it.
pub struct Job {
    state: Mutex<State>,
    changed: Condvar,
}

impl Job {
    /// Saves all there is, before the program ends with `status` as it was asked
    /// to. Nothing can be written after that.
    pub fn stop(&self, status: u8) -> ! {
        let saved = self.state().book.stop(status);
        if let Err(error) = saved {
            give_up("the job could not be saved", &error);
        }
        eprintln!("smallm: stopped. The same command goes on from here");
        term::leave(status)
    }

    fn state(&self) -> MutexGuard<'_, State> {
        let state = self.state.lock();
        state.unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn wait<'s>(&self, state: MutexGuard<'s, State>, most: Duration) -> MutexGuard<'s, State> {
        let waited = self.changed.wait_timeout(state, most);
        waited.unwrap_or_else(|poisoned| poisoned.into_inner()).0
    }
}

/// Ends the program since nothing can be saved, or read, any more. What was
/// saved before is there, and the next run goes on from it.
fn give_up(what: &str, error: &io::Error) -> ! {
    eprintln!("smallm: {what}: {error}. The same command goes on from what was saved");
    term::leave(AGAIN)
}

/// Opens the job of `plan`, or goes on with it. `None` if all of it is done
/// already.
pub fn open(plan: &Plan) -> Result<Option<Opened>, Failure> {
    let count = {
        let mut lines = Lines::open(&plan.requests, &plan.job)
            .map_err(|error| Failure::of_system(&plan.requests.display().to_string(), &error))?;
        lines
            .count()
            .map_err(|error| Failure::of_system("the requests", &error))?
    };
    let mut lines = Lines::open(&plan.requests, &plan.job)
        .map_err(|error| Failure::of_system(&plan.requests.display().to_string(), &error))?;
    let mut book = Book::open(&plan.results, &mut lines, &plan.job, plan.time)?;
    if book.written() == count {
        let closed = book.close();
        closed.map_err(|error| Failure::of_system("the journal", &error))?;
        return Ok(None);
    }
    Ok(Some(Opened { book, lines, count }))
}

/// A job with something left to do.
pub struct Opened {
    book: Book,
    lines: Lines,
    count: usize,
}

impl Opened {
    /// When the job began, in seconds since 1970.
    pub fn time(&self) -> u64 {
        self.book.time()
    }

    /// How many requests there are, and how many of them have their results.
    pub fn progress(&self) -> (usize, usize) {
        (self.count, self.book.written())
    }

    /// Has `answer` answer what is left. `begun` is given the job first, for
    /// those who may have to stop it.
    pub fn run(
        self,
        plan: &Plan,
        begun: impl FnOnce(&Arc<Job>),
        answer: &Answer<'_>,
    ) -> Result<Done, Failure> {
        let doubtful = self.book.doubtful();
        let job = Arc::new(Job {
            state: Mutex::new(State {
                book: self.book,
                lines: self.lines,
                next: VecDeque::new(),
                begun: 0,
                done: Done {
                    requests: self.count,
                    answered: 0,
                    errors: 0,
                },
                told: Instant::now(),
                over: false,
            }),
            changed: Condvar::new(),
        });
        begun(&job);
        std::thread::scope(|scope| {
            scope.spawn(|| save(&job, plan.save_every));
            let _over = Over(&job);
            // Those that got nowhere, each alone.
            for number in doubtful {
                // The state is let go of before the work begins.
                let line = job.state().fetch(number);
                if let Some(line) = line {
                    work_on(&job, plan, line, answer);
                }
            }
            std::thread::scope(|scope| {
                for _ in 0..plan.parallel.max(1) {
                    scope.spawn(|| {
                        while let Some(line) = next(&job) {
                            work_on(&job, plan, line, answer);
                        }
                    });
                }
            });
        });
        let mut state = job.state();
        let closed = state.book.close();
        closed.map_err(|error| Failure::of_system("the results", &error))?;
        Ok(state.done)
    }
}

/// Says that a job is over when it goes away, so that nobody waits for more.
struct Over<'j>(&'j Job);

impl Drop for Over<'_> {
    fn drop(&mut self) {
        self.0.state().over = true;
        self.0.changed.notify_all();
    }
}

/// Saves what is done every `save_every`, until the job is over.
fn save(job: &Job, save_every: Duration) {
    let mut state = job.state();
    let mut saved = Instant::now();
    while !state.over {
        let left = save_every.saturating_sub(saved.elapsed());
        let (now, look) = match state.book.in_doubt() {
            Some(news) => (news, left.min(DOUBT)),
            None => (false, left),
        };
        if !now && !left.is_zero() {
            state = job.wait(state, look);
            continue;
        }
        if let Err(error) = state.book.keep() {
            give_up("the job could not be saved", &error);
        }
        saved = Instant::now();
    }
}

/// The next request that needs a result, once it is not too far ahead of the
/// first that has none.
fn next(job: &Job) -> Option<Line> {
    let mut state = job.state();
    loop {
        let line = match state.read() {
            Ok(line) => line?,
            Err(error) => give_up("the requests could not be read", &error),
        };
        // One that was added meanwhile may not be whole yet.
        if line.number >= state.done.requests {
            return None;
        }
        if state.book.has(line.number) {
            continue;
        }
        if line.number < state.book.written() + AHEAD {
            return Some(line);
        }
        state.next.push_front(line);
        state = job.wait(state, Duration::from_secs(1));
    }
}

impl State {
    /// The next line of requests.
    fn read(&mut self) -> io::Result<Option<Line>> {
        match self.next.pop_front() {
            Some(line) => Ok(Some(line)),
            None => self.lines.read(),
        }
    }

    /// The line of request `number`, ahead of its turn.
    fn fetch(&mut self, number: usize) -> Option<Line> {
        while self.next.back().is_none_or(|last| last.number < number) {
            match self.lines.read() {
                Ok(line) => self.next.push_back(line?),
                Err(error) => give_up("the requests could not be read", &error),
            }
        }
        let at = self.next.iter().position(|line| line.number == number)?;
        self.next.remove(at)
    }
}

/// Has `answer` answer the request in `line`, and takes its result.
fn work_on(job: &Job, plan: &Plan, line: Line, answer: &Answer<'_>) {
    let number = line.number;
    let begin = || -> io::Result<Option<Arc<InJob>>> {
        let mut state = job.state();
        if state.book.tries(number) >= plan.tries.max(1) {
            return Ok(None);
        }
        let begun = state.book.begin(number, seed_of(&line))?;
        state.begun += 1;
        // The load of the first ones is what a weak supply may give in to. The
        // next run is to know what was begun.
        if state.begun <= plan.parallel {
            state.book.keep()?;
        }
        Ok(Some(begun))
    };
    let (result, fine) = match begin() {
        Err(error) => give_up("the job could not be saved", &error),
        Ok(Some(begun)) => answer(&line, &begun),
        Ok(None) => {
            let message = format!(
                "the program ended {} times in a row while it worked on this request, and got \
                 nowhere",
                plan.tries.max(1)
            );
            let id = custom_id(&line);
            (reply::failed(&line.name, &id, "gave_up", &message), false)
        }
    };
    let mut state = job.state();
    if let Err(error) = state.book.finish(number, result) {
        give_up("the results could not be written", &error);
    }
    state.done.answered += 1;
    if !fine {
        state.done.errors += 1;
        eprintln!("request {}: an error, see its result", number + 1);
    }
    if state.told.elapsed() >= TOLD_EVERY {
        state.told = Instant::now();
        eprintln!("{} of {} done", state.book.written(), state.done.requests);
    }
    drop(state);
    job.changed.notify_all();
}

/// The name that the result of a request has, whatever else is wrong with it.
fn custom_id(line: &Line) -> Json {
    match request::Wanted::read(line, false) {
        Ok(wanted) => wanted.custom_id,
        Err(unreadable) => unreadable.custom_id,
    }
}

/// The seed of the answers to a request, unless it has one. It is the same in
/// every run, and another for each request. JSON has numbers of 53 bits.
fn seed_of(line: &Line) -> u64 {
    let digest = digest(&[line.name.as_bytes(), b"seed"]);
    u64::from_str_radix(&digest, 16).unwrap_or(0) >> 11
}
