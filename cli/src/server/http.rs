//! Just enough HTTP/1.1 for a local API: one request per connection.
//!
//! Every response says `Connection: close`, which keeps the server free of
//! keep-alive and chunked encoding. A streamed response simply ends when the
//! connection does.

use std::io::{self, BufRead, Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};

use smallm::generate::Record;
use smallm::model::Kept;

/// The largest request head, in bytes.
const MAX_HEAD: usize = 64 * 1024;

/// The largest request body, in bytes.
pub const MAX_BODY: usize = 32 * 1024 * 1024;

/// A parsed request.
#[derive(Debug)]
pub struct Request {
    pub method: String,
    /// The path without its query string.
    pub path: String,
    /// What follows the question mark, if there is one.
    query: String,
    headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    /// What a job says about it, if it is one of a job's.
    pub job: Option<Arc<InJob>>,
}

/// What a job (`batch/`) says about a request of its own. Its answers do not
/// depend on when they are written, and go on where an earlier run broke off.
#[derive(Debug, Default)]
pub struct InJob {
    /// What people call it, for the terminal.
    pub label: String,
    /// The seed of its answers, unless the request has one.
    pub seed: u64,
    /// The tokens of each answer, as far as they are written.
    answers: Mutex<Vec<Arc<Record>>>,
    /// Where the context is kept, for a request that gets a single answer.
    pub context: Option<Arc<Kept>>,
}

impl InJob {
    /// A request of which `written` are the tokens that an earlier run wrote
    /// of each answer.
    pub fn new(
        label: String,
        seed: u64,
        written: Vec<Vec<u32>>,
        context: Option<Arc<Kept>>,
    ) -> InJob {
        InJob {
            label,
            seed,
            answers: Mutex::new(written.into_iter().map(Record::new).collect()),
            context,
        }
    }

    /// Where the tokens of answer `index` are kept.
    pub fn record(&self, index: usize) -> Arc<Record> {
        let answers = self.answers.lock();
        let mut answers = answers.unwrap_or_else(|poisoned| poisoned.into_inner());
        while answers.len() <= index {
            answers.push(Record::new(Vec::new()));
        }
        Arc::clone(&answers[index])
    }

    /// Those of every answer that was begun.
    pub fn records(&self) -> Vec<Arc<Record>> {
        let answers = self.answers.lock();
        answers
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

/// Why a request could not be read. Carries the status to answer with.
#[derive(Debug, PartialEq, Eq)]
pub struct Rejection {
    pub status: u16,
    pub message: &'static str,
}

fn reject(status: u16, message: &'static str) -> Rejection {
    Rejection { status, message }
}

impl Request {
    /// A request with a body in JSON that the program makes itself, for a job.
    pub fn of_job(path: &str, body: Vec<u8>, job: Arc<InJob>) -> Request {
        let json = ("content-type".to_string(), "application/json".to_string());
        Request {
            method: "POST".to_string(),
            path: path.to_string(),
            query: String::new(),
            headers: vec![json],
            body,
            job: Some(job),
        }
    }

    /// Reads one request. `Ok(None)` means the peer closed the connection
    /// without sending anything.
    pub fn read(stream: &mut impl BufRead) -> Result<Option<Request>, Rejection> {
        let mut head = Vec::new();
        loop {
            let mut line = Vec::new();
            let read = Read::take(&mut *stream, (MAX_HEAD - head.len()) as u64 + 1)
                .read_until(b'\n', &mut line)
                .map_err(|_| reject(400, "could not read the request"))?;
            if read == 0 {
                return if head.is_empty() {
                    Ok(None)
                } else {
                    Err(reject(400, "incomplete request"))
                };
            }
            head.extend_from_slice(&line);
            if head.len() > MAX_HEAD {
                return Err(reject(431, "request headers are too large"));
            }
            if line == b"\r\n" || line == b"\n" {
                break;
            }
        }
        let head =
            std::str::from_utf8(&head).map_err(|_| reject(400, "request headers are not text"))?;
        let mut lines = head.lines();
        let mut request_line = lines.next().unwrap_or_default().split(' ');
        let (Some(method), Some(target), Some(version)) = (
            request_line.next(),
            request_line.next(),
            request_line.next(),
        ) else {
            return Err(reject(400, "malformed request line"));
        };
        if !version.starts_with("HTTP/1.") {
            return Err(reject(505, "only HTTP/1.x is supported"));
        }
        let headers: Vec<(String, String)> = lines
            .filter_map(|line| line.split_once(':'))
            .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_string()))
            .collect();
        let target = target.split('#').next().unwrap_or_default();
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let mut request = Request {
            method: method.to_string(),
            path: path.to_string(),
            query: query.to_string(),
            headers,
            body: Vec::new(),
            job: None,
        };

        if request.header("transfer-encoding").is_some() {
            return Err(reject(411, "send the body with a Content-Length"));
        }
        if let Some(length) = request.header("content-length") {
            let length: usize = length
                .parse()
                .map_err(|_| reject(400, "invalid Content-Length"))?;
            if length > MAX_BODY {
                return Err(reject(413, "request body is too large"));
            }
            request.body = vec![0; length];
            stream
                .read_exact(&mut request.body)
                .map_err(|_| reject(400, "incomplete request body"))?;
        }
        Ok(Some(request))
    }

    /// The value of a parameter in the query string.
    pub fn query_value(&self, name: &str) -> Option<&str> {
        self.query
            .split('&')
            .filter_map(|pair| pair.split_once('='))
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value)
    }

    /// The value of a header, by lowercase name.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(header, _)| header == name)
            .map(|(_, value)| value.as_str())
    }

    /// The values of a header that is a list, by lowercase name. They may come
    /// between commas and in several headers of the name.
    pub fn list<'r>(&'r self, name: &'r str) -> impl Iterator<Item = &'r str> {
        self.headers
            .iter()
            .filter(move |(header, _)| header == name)
            .flat_map(|(_, value)| value.split(','))
            .map(str::trim)
    }
}

/// The standard phrase for the status codes this server sends.
fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Content Too Large",
        426 => "Upgrade Required",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Internal Server Error",
    }
}

/// Where a response goes.
pub trait Client: Write + Send {
    /// Whether nobody waits for it any more.
    fn gone(&self) -> bool;

    /// Whether it is a program on this machine that waits for it.
    fn is_here(&self) -> bool {
        false
    }
}

impl Client for TcpStream {
    fn gone(&self) -> bool {
        // A client that closed its side reads as the end of the stream. One
        // that waits has nothing to read, which must not block.
        if self.set_nonblocking(true).is_err() {
            return false;
        }
        let gone = match self.peek(&mut [0]) {
            Ok(read) => read == 0,
            Err(error) => !matches!(
                error.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
            ),
        };
        let _ = self.set_nonblocking(false);
        gone
    }

    fn is_here(&self) -> bool {
        // An address of version 4 may come as one of version 6.
        self.peer_addr()
            .is_ok_and(|address| address.ip().to_canonical().is_loopback())
    }
}

/// What a job reads its answers from.
impl Client for Vec<u8> {
    fn gone(&self) -> bool {
        false
    }
}

/// The status, the type and the body of a response that was written whole.
pub fn parts(response: &[u8]) -> Option<(u16, &str, &[u8])> {
    let end = response.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = std::str::from_utf8(&response[..end]).ok()?;
    let kind = head.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("content-type")
            .then_some(value.trim())
    });
    let status = head.get(9..12)?.parse().ok()?;
    Some((status, kind.unwrap_or_default(), &response[end + 4..]))
}

/// Sends a complete response.
pub fn respond(
    stream: &mut impl Write,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        reason(status),
        body.len()
    )?;
    stream.write_all(body)?;
    stream.flush()
}

/// Starts a response that is written as it is made, and ends when the
/// connection is closed.
pub fn start_stream(stream: &mut impl Write, content_type: &str) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
    )?;
    stream.flush()
}

/// Starts a stream of server-sent events, which follow with [`send_event`].
pub fn start_events(stream: &mut impl Write) -> io::Result<()> {
    start_stream(stream, "text/event-stream")
}

/// Sends a line of a stream.
pub fn send_line(stream: &mut impl Write, line: &str) -> io::Result<()> {
    writeln!(stream, "{line}")?;
    stream.flush()
}

/// Sends one event with a name of its own.
pub fn send_named_event(stream: &mut impl Write, name: &str, data: &str) -> io::Result<()> {
    writeln!(stream, "event: {name}")?;
    send_event(stream, data)
}

/// Sends one event of a stream started with [`start_events`].
pub fn send_event(stream: &mut impl Write, data: &str) -> io::Result<()> {
    write!(stream, "data: {data}\n\n")?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Result<Option<Request>, Rejection> {
        Request::read(&mut text.as_bytes())
    }

    #[test]
    fn a_request_with_a_body_is_parsed() {
        let request =
            read("POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: a\r\nContent-Length: 4\r\nX-Key:  v \r\n\r\nbodyEXTRA")
                .unwrap()
                .unwrap();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/v1/chat/completions");
        assert_eq!(request.body, b"body");
        assert_eq!(request.header("x-key"), Some("v"));
        assert_eq!(request.header("missing"), None);
        assert_eq!(request.list("missing").count(), 0);
        let request = read("GET / HTTP/1.1\r\nA: b, c\r\nX: y\r\na: d\r\n\r\n");
        let request = request.unwrap().unwrap();
        assert_eq!(request.list("a").collect::<Vec<_>>(), ["b", "c", "d"]);
    }

    #[test]
    fn a_request_without_a_body_is_parsed() {
        let request = read("GET /health HTTP/1.1\r\n\r\n").unwrap().unwrap();
        assert_eq!(
            (request.method.as_str(), request.path.as_str()),
            ("GET", "/health")
        );
        assert!(request.body.is_empty());
        // Bare line feeds are tolerated.
        assert!(read("GET / HTTP/1.0\n\n").unwrap().is_some());
    }

    #[test]
    fn a_silent_peer_is_not_an_error() {
        assert!(read("").unwrap().is_none());
    }

    #[test]
    fn bad_requests_are_rejected_with_a_status() {
        let status = |text: &str| read(text).unwrap_err().status;
        assert_eq!(status("GET /\r\n\r\n"), 400);
        assert_eq!(status("GET / HTTP/2\r\n\r\n"), 505);
        assert_eq!(status("GET / HTTP/1.1\r\nHost: a"), 400);
        assert_eq!(
            status("POST / HTTP/1.1\r\nContent-Length: ten\r\n\r\n"),
            400
        );
        assert_eq!(
            status("POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\nshort"),
            400
        );
        assert_eq!(
            status("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"),
            411
        );
        assert_eq!(
            status(&format!(
                "POST / HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
                MAX_BODY + 1
            )),
            413
        );
        let huge = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(MAX_HEAD));
        assert_eq!(status(&huge), 431);
    }

    #[test]
    fn responses_are_well_formed() {
        let mut out = Vec::new();
        respond(&mut out, 404, "application/json", b"{}").unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("HTTP/1.1 404 Not Found\r\n"));
        assert!(text.contains("Content-Length: 2\r\n"));
        assert!(text.ends_with("\r\n\r\n{}"));

        let mut out = Vec::new();
        start_events(&mut out).unwrap();
        send_event(&mut out, "{\"a\":1}").unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("text/event-stream"));
        assert!(text.ends_with("data: {\"a\":1}\n\n"));
    }
}
