//! What the tests of the server's endpoints share: requests, and servers of
//! real models from the folder in `SMALLM_TEST_MODELS`. Tests of those are
//! skipped without them, as the golden tests are.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use smallm::{Model, Session, SessionConfig};

use super::api::Server;
use super::http::Request;
use super::pool::Pool;

/// A request that sends `body` of the type `kind` to `path`.
pub fn post(path: &str, kind: &str, body: &[u8]) -> Request {
    let head = format!(
        "POST {path} HTTP/1.1\r\ncontent-type: {kind}\r\ncontent-length: {}\r\n\r\n",
        body.len()
    );
    let mut bytes = head.into_bytes();
    bytes.extend_from_slice(body);
    Request::read(&mut &bytes[..]).unwrap().unwrap()
}

/// A model file from `SMALLM_TEST_MODELS`, if it is there.
pub fn test_model(file: &str) -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("SMALLM_TEST_MODELS")?).join(file);
    if !path.is_file() {
        eprintln!("skipped: {file} is not in SMALLM_TEST_MODELS");
        return None;
    }
    Some(path)
}

/// A server of `model` with one context of `n_ctx` tokens.
pub fn server(model: &Path, n_ctx: usize) -> Server {
    let model = Arc::new(Model::load(model).unwrap());
    let config = SessionConfig {
        n_ctx,
        threads: 4,
        ..Default::default()
    };
    let session = Session::new(model.clone(), config).unwrap();
    let template = model.chat_format();
    Server::new(model, Pool::new(session, 1, false), template)
}

/// Sends `body` of the type `kind` to `path`: the status, the type and the
/// body of the response.
pub fn ask(server: &Server, path: &str, kind: &str, body: &[u8]) -> (u16, String, Vec<u8>) {
    let mut out = Vec::new();
    server.route(&post(path, kind, body), &mut out).unwrap();
    let split = out.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head = String::from_utf8_lossy(&out[..split]).into_owned();
    let kind = head.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.eq_ignore_ascii_case("content-type")
            .then(|| value.trim().to_string())
    });
    (
        head[9..12].parse().unwrap(),
        kind.unwrap_or_default(),
        out[split + 4..].to_vec(),
    )
}
