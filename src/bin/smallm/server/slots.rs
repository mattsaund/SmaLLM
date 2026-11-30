//! The server's context as a thing clients can see, save and load, in the
//! shape llama.cpp's server gave it. There is one slot, number 0.

use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use smallm::Session;
use smallm::json::Json;

use super::api::{Server, send_error, send_json};
use super::http::Request;

impl Server {
    /// Handles `GET /slots`: what the slot holds, and whether it is busy.
    pub(super) fn slots(&self, out: &mut impl Write) -> std::io::Result<()> {
        let Some(session) = &self.session else {
            return send_json(out, 200, &Json::Array(Vec::new()));
        };
        // A busy slot is not waited for.
        let mut slot = vec![("id".to_string(), Json::Number(0.0))];
        let busy = match session.try_lock() {
            Ok(session) => {
                let count = |n: usize| Json::Number(n as f64);
                slot.push(("n_ctx".to_string(), count(session.n_ctx())));
                slot.push(("n_tokens".to_string(), count(session.tokens().len())));
                slot.push(("n_bytes".to_string(), count(session.cache_bytes())));
                false
            }
            Err(_) => true,
        };
        slot.push(("is_processing".to_string(), Json::Bool(busy)));
        send_json(out, 200, &Json::Array(vec![Json::Object(slot)]))
    }

    /// Handles `POST /slots/0?action=...`: `save` and `restore` the context,
    /// to and from the file `{"filename": name}` in the folder the server
    /// was given, and `erase` it.
    pub(super) fn slot(&self, request: &Request, out: &mut impl Write) -> std::io::Result<()> {
        let Some(session) = &self.session else {
            return send_error(out, 400, "this model keeps no context");
        };
        if request.path != "/slots/0" {
            return send_error(out, 400, "there is one slot, number 0");
        }
        let action = request.query_value("action").unwrap_or_default();
        if action == "erase" {
            let mut session = session.lock().unwrap_or_else(|poison| poison.into_inner());
            let erased = session.tokens().len();
            session.clear();
            return send_json(
                out,
                200,
                &Json::object([
                    ("id_slot", Json::Number(0.0)),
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
        let mut session = session.lock().unwrap_or_else(|poison| poison.into_inner());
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
                ("id_slot", Json::Number(0.0)),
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
