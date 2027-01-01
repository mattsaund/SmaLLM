//! What is kept of a job while it runs, beside its results.
//!
//! A journal is a text file that only grows. Each line is a checksum, a space
//! and an object in JSON:
//!
//! | Entry                                            | What it says                             |
//! |--------------------------------------------------|------------------------------------------|
//! | `{"job": J, "time": T, "settings": [[NAME, VALUE], ...]}` | The first two lines, both the same: which job this is, when it began, and what its answers depend on. With `"checks": true` only what was checked counts. |
//! | `{"begun": N, "kept": B}`                        | Work on request N begins, with B bytes of its context. Without them there is none. |
//! | `{"request": N, "answer": A, "from": F, "tokens": [...]}` | The tokens of answer A from place F on. |
//! | `{"context": N}`                                 | More of the context of request N was saved (`contexts.rs`). |
//! | `{"result": N, "line": L}`                       | The result of request N, which waits for those before it. |
//! | `{"done": N, "crc": C, "bytes": B}`              | The result of request N went into the file. This is the checksum of its line there. |
//! | `{"whole": true}`                                | The model was whole in memory after all that stands above was made. |
//! | `{"stopped": S}`                                 | The program ended as it was asked to, with status S. |
//! | `{"tried": N, "times": K, "kept": B}`            | Request N was begun K times in a row and got nowhere, the last time with B bytes. |
//!
//! Requests are counted from zero. A break leaves the last lines torn or
//! missing, and a bit may flip in any of them. A line that is not whole says
//! nothing. The others go on counting, as each of them stands for itself. That
//! is why the first line is there twice.
//!
//! The journal is written anew each time the program starts, and when it has
//! grown too long, with what still counts.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

use smallm::files;
use smallm::json::Json;

use super::request::digest;
use super::settings::Settings;
use crate::crc32::Sum;

/// The longest journal, unless what counts in it is longer.
const LONGEST: u64 = 4 << 20;

/// What a journal says about a request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Past {
    /// How many times in a row it was begun, and the program ended before it
    /// got any further.
    pub tries: usize,
    /// How large its context was when it was last begun. A run may end before it can
    /// say that it has saved more, and then the drive has another size.
    pub kept: u64,
    /// The tokens of each of its answers.
    pub answers: Vec<Vec<u32>>,
    /// Its result, if it has one.
    pub result: Option<String>,
}

/// What a journal says about the job.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Head {
    /// Which job this is, and the settings that this name is made of.
    pub job: String,
    pub settings: Settings,
    /// When it began, in seconds since 1970.
    pub time: u64,
    /// Whether the model is checked. What was made since the last check does not
    /// count then, as it may have been made with a damaged one.
    pub checks: bool,
}

/// All that a journal says.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Notes {
    pub head: Head,
    /// The checksums of the results that went into the file.
    pub done: BTreeMap<usize, Sum>,
    /// What there is of other requests, and of some of those as well.
    pub pasts: BTreeMap<usize, Past>,
}

pub struct Journal {
    file: File,
    /// Its size, and the size from which on it is written anew.
    size: u64,
    limit: u64,
    /// Whether all of it is on the drive.
    synced: bool,
    /// Whether something was made since the model was last checked.
    doubtful: bool,
}

/// An entry as a line of the file.
fn line(entry: &Json) -> String {
    let text = entry.to_text();
    format!("{} {text}\n", digest(&[text.as_bytes()]))
}

/// The entry that a journal begins with.
fn first_of(head: &Head) -> Json {
    let job = ("job", Json::string(&head.job));
    let time = ("time", Json::Number(head.time as f64));
    let checks = head.checks.then_some(("checks", Json::Bool(true)));
    let settings = ("settings", head.settings.to_json());
    Json::object([job, time].into_iter().chain(checks).chain([settings]))
}

/// What stands below everything that was checked.
fn whole() -> Json {
    Json::object([("whole", Json::Bool(true))])
}

fn number(value: usize) -> Json {
    Json::Number(value as f64)
}

/// The tokens of `answer` to `request` from place `from` on.
fn tokens(request: usize, answer: usize, from: usize, tokens: &[u32]) -> Json {
    let tokens = tokens.iter().map(|&token| Json::Number(f64::from(token)));
    Json::object([
        ("request", number(request)),
        ("answer", number(answer)),
        ("from", number(from)),
        ("tokens", Json::Array(tokens.collect())),
    ])
}

/// What the lines of the journal in `text` say that are whole. `None` if none
/// of them says which job it is.
fn read(text: &[u8]) -> Option<Notes> {
    let entries: Vec<Json> = text
        .split_inclusive(|&byte| byte == b'\n')
        .filter_map(|line| {
            let line = std::str::from_utf8(line).ok()?.strip_suffix('\n')?;
            let (sum, text) = line.split_once(' ')?;
            (sum == digest(&[text.as_bytes()])).then(|| Json::parse(text).ok())?
        })
        .collect();
    let head = entries.iter().find_map(|entry| {
        Some(Head {
            job: entry.get("job")?.as_str()?.to_string(),
            settings: entry
                .get("settings")
                .and_then(Settings::read)
                .unwrap_or_default(),
            time: entry.get("time")?.as_usize()? as u64,
            checks: entry.get("checks").is_some(),
        })
    })?;
    // Of what stands below the last check only this counts: which requests got
    // nowhere, and which did.
    let checked = entries
        .iter()
        .rposition(|entry| entry.get("whole").is_some());
    let mut done = BTreeMap::new();
    let mut pasts: BTreeMap<usize, Past> = BTreeMap::new();
    // Those that were begun by a run of the program.
    let mut begun: Vec<usize> = Vec::new();
    for (place, entry) in entries.iter().enumerate() {
        let counts = !head.checks || checked.is_some_and(|checked| place < checked);
        let of = |name: &str| entry.get(name).and_then(Json::as_usize);
        if let (Some(request), Some(crc), Some(bytes)) = (of("done"), of("crc"), of("bytes")) {
            let (crc, bytes) = (crc as u32, bytes as u64);
            if counts {
                done.insert(request, Sum { crc, bytes });
            }
        } else if let Some(request) = of("begun") {
            let past = pasts.entry(request).or_default();
            past.tries += 1;
            past.kept = of("kept").unwrap_or(0) as u64;
            begun.push(request);
        } else if let Some(request) = of("context") {
            pasts.entry(request).or_default().tries = 0;
        } else if let (Some(request), Some(times)) = (of("tried"), of("times")) {
            let past = pasts.entry(request).or_default();
            past.tries = times;
            past.kept = of("kept").unwrap_or(0) as u64;
        } else if let (Some(request), Some(answer), Some(from)) =
            (of("request"), of("answer"), of("from"))
        {
            let past = pasts.entry(request).or_default();
            past.tries = 0;
            if !counts {
                continue;
            }
            if past.answers.len() <= answer {
                past.answers.resize(answer + 1, Vec::new());
            }
            let tokens = entry.get("tokens").and_then(Json::as_array);
            let tokens = tokens.into_iter().flatten().filter_map(Json::as_usize);
            let written = &mut past.answers[answer];
            // Where the tokens before these were lost, the answer goes on from
            // what there is of it.
            if from <= written.len() {
                written.truncate(from);
                written.extend(tokens.map(|token| token as u32));
            }
        } else if let (Some(request), Some(Json::String(line))) = (of("result"), entry.get("line"))
        {
            let past = pasts.entry(request).or_default();
            past.tries = 0;
            if counts {
                past.result = Some(line.clone());
            }
        } else if entry.get("stopped").is_some() {
            // Whoever stopped it is why these got nowhere.
            for request in begun.drain(..) {
                let past = pasts.entry(request).or_default();
                past.tries = past.tries.saturating_sub(1);
            }
        }
    }
    Some(Notes { head, done, pasts })
}

impl Journal {
    /// What the journal at `path` says. `None` when there is none.
    pub fn past(path: &Path) -> io::Result<Option<Notes>> {
        match std::fs::read(path) {
            Ok(text) => Ok(read(&text)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Writes a new journal at `path` which says `head`, that the first requests
    /// are `done`, and `pasts`, in the place of one that may be there. Where the
    /// model is checked, all of this has to be.
    pub fn write(
        path: &Path,
        head: &Head,
        done: &[Sum],
        pasts: &BTreeMap<usize, Past>,
    ) -> io::Result<Journal> {
        let size = files::replace(path, &mut |out| {
            out.write_all(line(&first_of(head)).repeat(2).as_bytes())?;
            for (request, &sum) in done.iter().enumerate() {
                out.write_all(line(&in_file(request, sum)).as_bytes())?;
            }
            for (&request, past) in pasts {
                if let Some(result) = &past.result {
                    out.write_all(line(&waiting(request, result)).as_bytes())?;
                    continue;
                }
                for (answer, written) in past.answers.iter().enumerate() {
                    let entry = tokens(request, answer, 0, written);
                    out.write_all(line(&entry).as_bytes())?;
                }
                if past.tries > 0 {
                    let tried = [("tried", number(request)), ("times", number(past.tries))];
                    let entry = Json::object(tried.into_iter().chain(kept(past.kept)));
                    out.write_all(line(&entry).as_bytes())?;
                }
            }
            if head.checks {
                // Twice as well, since a lot stands above it.
                out.write_all(line(&whole()).repeat(2).as_bytes())?;
            }
            Ok(())
        });
        let size = size.map_err(|error| match error {
            smallm::Error::Io(error) => error,
            other => io::Error::other(other.to_string()),
        })?;
        Ok(Journal {
            file: OpenOptions::new().append(true).open(path)?,
            size,
            limit: (2 * size).max(LONGEST),
            synced: true,
            doubtful: false,
        })
    }

    /// Whether it is time to write it anew.
    pub fn is_long(&self) -> bool {
        self.size > self.limit
    }

    fn add(&mut self, entry: &Json) -> io::Result<()> {
        let line = line(entry);
        // In one call, so that a program which ends leaves whole lines.
        self.file.write_all(line.as_bytes())?;
        self.size += line.len() as u64;
        self.synced = false;
        Ok(())
    }

    /// Says that work on `request` begins, whose context has `bytes`.
    pub fn begun(&mut self, request: usize, bytes: u64) -> io::Result<()> {
        let begun = [("begun", number(request))];
        self.add(&Json::object(begun.into_iter().chain(kept(bytes))))
    }

    /// Says that `written` are the tokens of `answer` to `request` from place
    /// `from` on.
    pub fn wrote(
        &mut self,
        request: usize,
        answer: usize,
        from: usize,
        written: &[u32],
    ) -> io::Result<()> {
        self.doubtful = true;
        self.add(&tokens(request, answer, from, written))
    }

    /// Says that more of the context of `request` was saved.
    pub fn kept(&mut self, request: usize) -> io::Result<()> {
        self.add(&Json::object([("context", number(request))]))
    }

    /// Keeps the result of `request` until those before it are there.
    pub fn result(&mut self, request: usize, result: &str) -> io::Result<()> {
        self.doubtful = true;
        self.add(&waiting(request, result))
    }

    /// Says that the result of `request` is in the file, as a line with this
    /// checksum.
    pub fn done(&mut self, request: usize, sum: Sum) -> io::Result<()> {
        self.doubtful = true;
        self.add(&in_file(request, sum))
    }

    /// Whether something was made since the model was last known to be whole.
    pub fn is_doubtful(&self) -> bool {
        self.doubtful
    }

    /// Says that the model was whole after all that is there was made.
    pub fn whole(&mut self) -> io::Result<()> {
        self.doubtful = false;
        self.add(&whole())
    }

    /// Says that the program ends as it was asked to.
    pub fn stopped(&mut self, status: u8) -> io::Result<()> {
        self.add(&Json::object([("stopped", number(usize::from(status)))]))
    }

    /// Brings all of it to the drive.
    pub fn sync(&mut self) -> io::Result<()> {
        if !self.synced {
            self.file.sync_data()?;
            self.synced = true;
        }
        Ok(())
    }
}

fn in_file(request: usize, sum: Sum) -> Json {
    Json::object([
        ("done", number(request)),
        ("crc", Json::Number(f64::from(sum.crc))),
        ("bytes", Json::Number(sum.bytes as f64)),
    ])
}

/// The size of a context in an entry, if there is one.
fn kept(bytes: u64) -> Option<(&'static str, Json)> {
    (bytes > 0).then_some(("kept", Json::Number(bytes as f64)))
}

fn waiting(request: usize, result: &str) -> Json {
    Json::object([("result", number(request)), ("line", Json::string(result))])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lines_of_a_journal_that_are_whole_count() {
        let folder = std::env::temp_dir().join(format!("smallm-journal-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("job");
        let mut settings = Settings::default();
        settings.add("temp", "0.3".to_string());
        let mut head = Head {
            job: "abc".to_string(),
            settings,
            time: 1_798_000_000,
            checks: false,
        };
        assert_eq!(Journal::past(&path).unwrap(), None);
        let sums = [Sum::of(b"one\n"), Sum::of(b"another\n")];
        let mut journal = Journal::write(&path, &head, &sums[..1], &BTreeMap::new()).unwrap();
        journal.done(1, sums[1]).unwrap();
        journal.begun(3, 0).unwrap();
        journal.begun(4, 700).unwrap();
        journal.wrote(3, 1, 0, &[7, 8, 9]).unwrap();
        journal.wrote(3, 1, 2, &[5]).unwrap();
        journal.result(5, "{\"id\":\"\u{e9}\\n\"}").unwrap();
        journal.sync().unwrap();
        let notes = Journal::past(&path).unwrap().unwrap();
        assert_eq!(notes.head, head);
        assert_eq!(notes.done, BTreeMap::from([(0, sums[0]), (1, sums[1])]));
        let pasts = notes.pasts;
        let answers = vec![Vec::new(), vec![7, 8, 5]];
        assert_eq!(pasts[&3].answers, answers);
        assert_eq!((pasts[&3].tries, pasts[&4].tries), (0, 1));
        assert_eq!((pasts[&3].kept, pasts[&4].kept), (0, 700));
        let result = pasts[&5].result.as_deref();
        assert_eq!(result, Some("{\"id\":\"\u{e9}\\n\"}"));

        // Written anew, it says the same. A run that is stopped before a
        // request got anywhere does not count against it.
        let mut journal = Journal::write(&path, &head, &sums, &pasts).unwrap();
        let read_pasts = || Journal::past(&path).unwrap().unwrap().pasts;
        assert_eq!(read_pasts(), pasts);
        journal.begun(4, 700).unwrap();
        assert_eq!(read_pasts()[&4].tries, 2);
        journal.stopped(143).unwrap();
        assert_eq!(read_pasts(), pasts);
        // Nor does one that has saved its context.
        journal.begun(4, 700).unwrap();
        journal.begun(6, 0).unwrap();
        journal.kept(4).unwrap();
        assert_eq!([4, 6].map(|request| read_pasts()[&request].tries), [0, 1]);
        let mut journal = Journal::write(&path, &head, &sums, &pasts).unwrap();
        journal.begun(4, 700).unwrap();
        journal.stopped(143).unwrap();
        assert_eq!(read_pasts(), pasts);

        // Wherever it breaks off, what is before that counts.
        let whole = std::fs::read(&path).unwrap();
        let mut ends: Vec<usize> = Vec::new();
        ends.extend(
            (0..whole.len())
                .filter(|&at| whole[at] == b'\n')
                .map(|at| at + 1),
        );
        for len in 0..whole.len() {
            let lines = ends.iter().filter(|&&end| end <= len).count();
            let read_so_far = read(&whole[..len]);
            assert_eq!(read_so_far.is_some(), lines > 0, "{len}");
            let kept = lines.checked_sub(1).map(|last| ends[last]).unwrap_or(0);
            assert_eq!(read_so_far, read(&whole[..kept]));
        }
        // A flipped bit costs the line that it is in, and no other. Which job
        // it is stands there twice.
        let lines: Vec<&[u8]> = whole.split_inclusive(|&byte| byte == b'\n').collect();
        for (number, line) in lines.iter().enumerate() {
            let mut flipped = lines.concat();
            let from: usize = lines[..number].iter().map(|line| line.len()).sum();
            flipped[from + line.len() / 2] ^= 4;
            let others = [&lines[..number], &lines[number + 1..]].concat().concat();
            assert_eq!(read(&flipped), read(&others), "line {number}");
            assert_eq!(read(&flipped).unwrap().head, head);
        }
        // Tokens that come after some that were lost are of no use.
        let tokens_from = |from| line(&tokens(7, 0, from, &[from as u32; 2]));
        let text = [
            &line(&first_of(&head))[..],
            &tokens_from(0),
            &tokens_from(4),
        ]
        .concat();
        let notes = read(text.as_bytes()).unwrap();
        assert_eq!(notes.pasts[&7].answers, [vec![0, 0]]);

        // Where the model is checked, only what was made before that counts. A
        // request that got somewhere has done so all the same.
        head.checks = true;
        let mut journal = Journal::write(&path, &head, &sums, &pasts).unwrap();
        assert_eq!(read_pasts(), pasts);
        assert!(!journal.is_doubtful());
        journal.begun(4, 700).unwrap();
        assert!(!journal.is_doubtful());
        assert_eq!(read_pasts()[&4].tries, 2);
        journal.wrote(4, 0, 0, &[1, 2]).unwrap();
        journal.result(9, "{}").unwrap();
        journal.done(2, sums[0]).unwrap();
        assert!(journal.is_doubtful());
        let notes = Journal::past(&path).unwrap().unwrap();
        assert_eq!((notes.done.len(), notes.pasts[&4].tries), (2, 0));
        assert!(notes.pasts[&4].answers.is_empty() && notes.pasts[&9].result.is_none());
        journal.whole().unwrap();
        assert!(!journal.is_doubtful());
        journal.wrote(4, 0, 2, &[3]).unwrap();
        let notes = Journal::past(&path).unwrap().unwrap();
        assert_eq!(notes.done.len(), 3);
        assert_eq!(notes.pasts[&4].answers, [vec![1, 2]]);
        assert_eq!(notes.pasts[&9].result.as_deref(), Some("{}"));
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
