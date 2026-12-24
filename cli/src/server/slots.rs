//! The server's contexts as things clients can see, save and load, in the
//! shape llama.cpp's server gave them.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::time::Instant;

use smallm::Session;
use smallm::json::Json;

use super::api::{Server, send_error, send_json};
use super::http::{Client, Request};

impl Server {
    /// Handles `GET /slots`: what each slot holds, and whether it is busy.
    pub(super) fn slots(&self, out: &mut impl Client) -> std::io::Result<()> {
        let Some(pool) = &self.pool else {
            return send_json(out, 200, &Json::Array(Vec::new()));
        };
        let count = |n: usize| Json::Number(n as f64);
        let mut slots = pool.each(|session| {
            let mut slot = vec![("n_ctx".to_string(), count(pool.n_ctx()))];
            if let Some(session) = session {
                slot.push(("n_tokens".to_string(), count(session.tokens().len())));
                slot.push(("n_bytes".to_string(), count(session.cache_bytes())));
            }
            let busy = Json::Bool(session.is_none());
            slot.push(("is_processing".to_string(), busy));
            slot
        });
        for (index, slot) in slots.iter_mut().enumerate() {
            slot.insert(0, ("id".to_string(), count(index)));
        }
        let slots = slots.into_iter().map(Json::Object).collect();
        send_json(out, 200, &Json::Array(slots))
    }

    /// Handles `POST /slots/N?action=...`: `save` and `restore` a context,
    /// to and from the file `{"filename": name}` in the folder the server
    /// was given, and `erase` it. A busy slot is waited for.
    pub(super) fn slot(&self, request: &Request, out: &mut impl Client) -> std::io::Result<()> {
        let Some(pool) = &self.pool else {
            return send_error(out, 400, "this model keeps no context");
        };
        let number = request.path.strip_prefix("/slots/");
        let number = number.and_then(|number| number.parse::<usize>().ok());
        let Some(number) = number.filter(|&number| number < pool.len()) else {
            let message = format!("there are {} slots, from number 0", pool.len());
            return send_error(out, 400, &message);
        };
        let action = request.query_value("action").unwrap_or_default();
        if action == "erase" {
            let Some(mut session) = pool.take_slot(number, None) else {
                return send_error(out, 400, "there is no such slot");
            };
            let erased = session.tokens().len();
            session.clear();
            return send_json(
                out,
                200,
                &Json::object([
                    ("id_slot", Json::Number(number as f64)),
                    ("n_erased", Json::Number(erased as f64)),
                ]),
            );
        }
        if action != "save" && action != "restore" {
            return send_error(out, 400, "'action' is save, restore or erase");
        }
        let body = std::str::from_utf8(&request.body).unwrap_or_default();
        let body = match Json::parse(body) {
            Ok(body) => body,
            Err(message) => return send_error(out, 400, &message),
        };
        let name = body.get("filename").and_then(Json::as_str);
        let path = match (name, &self.slot_folder) {
            (_, None) => {
                return send_error(out, 400, "the server was started without --slot-save-path");
            }
            (Some(name), Some(folder)) if is_plain(name) => folder.join(name),
            _ => return send_error(out, 400, "'filename' must be a plain file name"),
        };
        let Some(mut session) = pool.take_slot(number, None) else {
            return send_error(out, 400, "there is no such slot");
        };
        let start = Instant::now();
        let result = match action {
            "save" => save(&session, &path),
            _ => restore(&mut session, &path),
        };
        let bytes = match result {
            Ok(bytes) => Json::Number(bytes as f64),
            Err(error) => return send_error(out, 400, &error.to_string()),
        };
        let time = Json::Number(start.elapsed().as_secs_f64() * 1e3);
        let tokens = Json::Number(session.tokens().len() as f64);
        let name = Json::string(name.unwrap_or_default());
        let (count, size, timing) = match action {
            "save" => ("n_saved", "n_written", "save_ms"),
            _ => ("n_restored", "n_read", "restore_ms"),
        };
        send_json(
            out,
            200,
            &Json::object([
                ("id_slot", Json::Number(number as f64)),
                ("filename", name),
                (count, tokens),
                (size, bytes),
                ("timings", Json::object([(timing, time)])),
            ]),
        )
    }
}

/// Whether `name` names a file and not a way out of its folder.
fn is_plain(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
}

/// Saves the context, and returns the size of the file. It takes the old
/// one's place once it is whole.
fn save(session: &Session, path: &Path) -> smallm::Result<u64> {
    let partial = PathBuf::from(format!("{}.part", path.display()));
    let write = || -> smallm::Result<u64> {
        let mut out = BufWriter::new(File::create(&partial)?);
        session.save(&mut out, b"")?;
        let file = out.into_inner().map_err(|error| error.into_error())?;
        let size = file.metadata()?.len();
        std::fs::rename(&partial, path)?;
        Ok(size)
    };
    write().inspect_err(|_| {
        let _ = std::fs::remove_file(&partial);
    })
}

/// Loads a context, and returns the size of the file.
fn restore(session: &mut Session, path: &Path) -> smallm::Result<u64> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    session.restore(&mut BufReader::new(file))?;
    Ok(size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_names_stay_in_their_folder() {
        for name in ["a", "chat-1.bin", "A_b.c"] {
            assert!(is_plain(name), "{name}");
        }
        for name in ["", ".", "..", ".hidden", "a/b", "a\\b", "C:x", "a b", "é"] {
            assert!(!is_plain(name), "{name}");
        }
    }
}
