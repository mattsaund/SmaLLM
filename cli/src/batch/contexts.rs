//! What the model has come to in requests that an earlier run had begun.
//!
//! The tokens of an unfinished answer are in the journal, and are enough to go
//! on with it. But first its prompt is read again. Where that takes longer than
//! the power lasts, a job would never get past that request. So once a request
//! was broken off, the context of its answer is kept on the drive as it grows
//! (`model/kept.rs`). The others cost the drive nothing.
//!
//! There is a file for each, `<results>.context-N` for request N, counted from
//! zero as the journal does. It goes once the result is safe.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use smallm::model::{IsWhole, Keeping, Kept};

use super::Plan;

/// Saves wait for this many times as long as the last one took. They take 5
/// percent of the time at most, however slow the drive is.
const REST: u32 = 20;

pub struct Contexts {
    results: PathBuf,
    /// How they are kept. `None` if they are not.
    keeping: Option<Keeping>,
}

impl Contexts {
    pub fn of(plan: &Plan) -> Contexts {
        let keeping = Keeping {
            every: plan.save_every,
            rest: REST,
            limit: plan.contexts / plan.parallel.max(1) as u64,
            is_whole: None,
        };
        Contexts {
            results: plan.results.clone(),
            keeping: (plan.contexts > 0).then_some(keeping),
        }
    }

    /// Has `is_whole` check the model after each save.
    pub fn guard(&mut self, is_whole: &IsWhole) {
        if let Some(keeping) = &mut self.keeping {
            keeping.is_whole = Some(Arc::clone(is_whole));
        }
    }

    fn path(&self, number: usize) -> PathBuf {
        let mut name = self.results.as_os_str().to_os_string();
        name.push(format!(".context-{number}"));
        PathBuf::from(name)
    }

    /// Where the context of request `number` is kept. `again` says that an
    /// earlier run had begun it. There is no need for one otherwise, unless that
    /// run could not say so any more. `key` tells its answer from any other.
    pub fn of_request(&self, number: usize, key: u64, again: bool) -> Option<Arc<Kept>> {
        let keeping = self.keeping.as_ref()?;
        let path = self.path(number);
        let is_needed = again || path.exists();
        is_needed.then(|| Kept::new(path, key, keeping.clone()))
    }

    /// How much of the context of request `number` is on the drive. See
    /// [`Kept::whole_bytes`].
    pub fn size(&self, number: usize) -> u64 {
        match &self.keeping {
            Some(_) => Kept::whole_bytes(&self.path(number)),
            None => 0,
        }
    }

    /// Deletes that of request `number`, if there is one.
    pub fn delete(&self, number: usize) {
        let _ = std::fs::remove_file(self.path(number));
    }

    /// Deletes what an earlier run left, but for the contexts of requests that
    /// are `open`.
    pub fn clean(&self, open: impl Fn(usize) -> bool) {
        let Some(name) = self.results.file_name().and_then(|name| name.to_str()) else {
            return;
        };
        let folder = self
            .results
            .parent()
            .filter(|folder| *folder != Path::new(""));
        let entries = std::fs::read_dir(folder.unwrap_or(Path::new(".")));
        for entry in entries.into_iter().flatten().flatten() {
            let found = entry.file_name();
            let Some((number, is_whole)) = found.to_str().and_then(|found| read(found, name))
            else {
                continue;
            };
            if self.keeping.is_none() || !is_whole || !open(number) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
}

/// The request whose context a file called `found` is, in the job with results
/// called `results`. One that was being written anew is not whole.
fn read(found: &str, results: &str) -> Option<(usize, bool)> {
    let number = found.strip_prefix(results)?.strip_prefix(".context-")?;
    let (number, is_whole) = match number.strip_suffix(".part") {
        Some(number) => (number, false),
        None => (number, true),
    };
    Some((number.parse().ok()?, is_whole))
}
