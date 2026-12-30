//! The server's contexts as things clients can see, save and load, in the
//! shape llama.cpp's server gave them.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;

use smallm::Session;
use smallm::files;
use smallm::json::Json;

use super::api::{Server, send_error, send_json};
use super::http::{Client, Request};

impl Server {
    /// Handles `GET /slots`: what each slot holds, or how far the request is
    /// that it is busy with.
    pub(super) fn slots(&self, out: &mut impl Client) -> std::io::Result<()> {
        let Some(pool) = &self.pool else {
            return send_json(out, 200, &Json::Array(Vec::new()));
        };
        let count = |n: usize| Json::Number(n as f64);
        let mut slots = pool.each(|slot| {
            let mut members = vec![("n_ctx", count(pool.n_ctx()))];
            let busy = Json::Bool(slot.is_err());
            match slot {
                Ok(session) => members.extend([
                    ("n_tokens", count(session.tokens().len())),
                    ("n_bytes", count(session.cache_bytes())),
                ]),
                Err(tokens) => {
                    let next = Json::object([
                        ("has_next_token", Json::Bool(true)),
                        ("n_decoded", count(tokens.written)),
                    ]);
                    members.extend([
                        ("n_prompt_tokens", count(tokens.prompt)),
                        ("n_prompt_tokens_processed", count(tokens.read)),
                        ("n_prompt_tokens_cache", count(tokens.held)),
                        ("next_token", Json::Array(vec![next])),
                    ]);
                }
            }
            members.push(("is_processing", busy));
            let members = members.into_iter();
            members
                .map(|(name, value)| (name.to_string(), value))
                .collect::<Vec<_>>()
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
/// one's place once all of it is on the drive.
fn save(session: &Session, path: &Path) -> smallm::Result<u64> {
    files::replace(path, &mut |mut out| session.save(&mut out, b""))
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
