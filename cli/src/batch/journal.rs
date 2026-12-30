//! What is kept of a job while it runs, beside its results.
//!
//! A journal is a text file that only grows. Each line is a checksum, a space
//! and an object in JSON:
//!
//! | Entry                                            | What it says                             |
//! |--------------------------------------------------|------------------------------------------|
//! | `{"job": J, "time": T}`                          | The first line: which job this is, and when it began. |
//! | `{"begun": N}`                                   | Work on request N begins.                |
//! | `{"request": N, "answer": A, "from": F, "tokens": [...]}` | The tokens of answer A from place F on. |
//! | `{"result": N, "line": L}`                       | The result of request N, which waits for those before it. |
//! | `{"stopped": S}`                                 | The program ended as it was asked to, with status S. |
//! | `{"tried": N, "times": K}`                       | Request N was begun K times in a row and got nowhere. |
//!
//! Requests are counted from zero. A break leaves the last lines torn or
//! missing. What comes after a line that is not whole says nothing, and is cut
//! off.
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

/// The longest journal, unless what counts in it is longer.
const LONGEST: u64 = 4 << 20;

/// What a journal says about a request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Past {
    /// How many times in a row it was begun, and the program ended before a
    /// token was written.
    pub tries: usize,
    /// The tokens of each of its answers.
    pub answers: Vec<Vec<u32>>,
    /// Its result, if it has one.
    pub result: Option<String>,
}

/// What a journal says about the job.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Head {
    /// Which job this is.
    pub job: String,
    /// When it began, in seconds since 1970.
    pub time: u64,
}

pub struct Journal {
    file: File,
    /// Its size, and the size from which on it is written anew.
    size: u64,
    limit: u64,
    /// Whether all of it is on the drive.
    synced: bool,
}

/// An entry as a line of the file.
fn line(entry: &Json) -> String {
    let text = entry.to_text();
    format!("{} {text}\n", digest(&[text.as_bytes()]))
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

/// What the journal in `text` says, as far as it is whole. `None` if not even
/// its first line is.
fn read(text: &[u8]) -> Option<(Head, BTreeMap<usize, Past>)> {
    let mut entries = text
        .split_inclusive(|&byte| byte == b'\n')
        .map_while(|line| {
            let line = std::str::from_utf8(line).ok()?.strip_suffix('\n')?;
            let (sum, text) = line.split_once(' ')?;
            (sum == digest(&[text.as_bytes()])).then(|| Json::parse(text).ok())?
        });
    let first = entries.next()?;
    let head = Head {
        job: first.get("job")?.as_str()?.to_string(),
        time: first.get("time")?.as_usize()? as u64,
    };
    let mut pasts: BTreeMap<usize, Past> = BTreeMap::new();
    // Those that were begun by a run of the program.
    let mut begun: Vec<usize> = Vec::new();
    for entry in entries {
        let of = |name: &str| entry.get(name).and_then(Json::as_usize);
        if let Some(request) = of("begun") {
            pasts.entry(request).or_default().tries += 1;
            begun.push(request);
        } else if let (Some(request), Some(times)) = (of("tried"), of("times")) {
            pasts.entry(request).or_default().tries = times;
        } else if let (Some(request), Some(answer), Some(from)) =
            (of("request"), of("answer"), of("from"))
        {
            let past = pasts.entry(request).or_default();
            if past.answers.len() <= answer {
                past.answers.resize(answer + 1, Vec::new());
            }
            let tokens = entry.get("tokens").and_then(Json::as_array)?;
            let tokens = tokens.iter().filter_map(Json::as_usize);
            let written = &mut past.answers[answer];
            written.truncate(from);
            written.extend(tokens.map(|token| token as u32));
            past.tries = 0;
        } else if let (Some(request), Some(Json::String(line))) = (of("result"), entry.get("line"))
        {
            let past = pasts.entry(request).or_default();
            past.result = Some(line.clone());
            past.tries = 0;
        } else if entry.get("stopped").is_some() {
            // Whoever stopped it is why these got nowhere.
            for request in begun.drain(..) {
                let past = pasts.entry(request).or_default();
                past.tries = past.tries.saturating_sub(1);
            }
        }
    }
    Some((head, pasts))
}

impl Journal {
    /// What the journal at `path` says. `None` when there is none.
    pub fn past(path: &Path) -> io::Result<Option<(Head, BTreeMap<usize, Past>)>> {
        match std::fs::read(path) {
            Ok(text) => Ok(read(&text)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Writes a new journal at `path` which says `head` and `pasts`, in the
    /// place of one that may be there.
    pub fn write(path: &Path, head: &Head, pasts: &BTreeMap<usize, Past>) -> io::Result<Journal> {
        let size = files::replace(path, &mut |out| {
            let first = Json::object([
                ("job", Json::string(&head.job)),
                ("time", Json::Number(head.time as f64)),
            ]);
            out.write_all(line(&first).as_bytes())?;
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
                    out.write_all(line(&Json::object(tried)).as_bytes())?;
                }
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

    /// Says that work on `request` begins.
    pub fn begun(&mut self, request: usize) -> io::Result<()> {
        self.add(&Json::object([("begun", number(request))]))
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
        self.add(&tokens(request, answer, from, written))
    }

    /// Keeps the result of `request` until those before it are there.
    pub fn result(&mut self, request: usize, result: &str) -> io::Result<()> {
        self.add(&waiting(request, result))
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

fn waiting(request: usize, result: &str) -> Json {
    Json::object([("result", number(request)), ("line", Json::string(result))])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_journal_is_read_as_far_as_it_is_whole() {
        let folder = std::env::temp_dir().join(format!("smallm-journal-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("job");
        let head = Head {
            job: "abc".to_string(),
            time: 1_798_000_000,
        };
        assert_eq!(Journal::past(&path).unwrap(), None);
        let mut journal = Journal::write(&path, &head, &BTreeMap::new()).unwrap();
        journal.begun(3).unwrap();
        journal.begun(4).unwrap();
        journal.wrote(3, 1, 0, &[7, 8, 9]).unwrap();
        journal.wrote(3, 1, 2, &[5]).unwrap();
        journal.result(5, "{\"id\":\"\u{e9}\\n\"}").unwrap();
        journal.sync().unwrap();
        let (again, pasts) = Journal::past(&path).unwrap().unwrap();
        assert_eq!(again, head);
        let answers = vec![Vec::new(), vec![7, 8, 5]];
        assert_eq!(pasts[&3].answers, answers);
        assert_eq!((pasts[&3].tries, pasts[&4].tries), (0, 1));
        let result = pasts[&5].result.as_deref();
        assert_eq!(result, Some("{\"id\":\"\u{e9}\\n\"}"));

        // Written anew, it says the same. A run that is stopped before a
        // request got anywhere does not count against it.
        let mut journal = Journal::write(&path, &head, &pasts).unwrap();
        assert_eq!(Journal::past(&path).unwrap().unwrap().1, pasts);
        journal.begun(4).unwrap();
        assert_eq!(Journal::past(&path).unwrap().unwrap().1[&4].tries, 2);
        journal.stopped(143).unwrap();
        assert_eq!(Journal::past(&path).unwrap().unwrap().1, pasts);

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
        // One flipped bit ends it as well.
        let mut flipped = whole.clone();
        flipped[ends[1] + 30] ^= 4;
        assert_eq!(read(&flipped), read(&whole[..ends[1]]));
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
