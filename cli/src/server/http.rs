//! Just enough HTTP/1.1 for a local API: one request per connection.
//!
//! Every response says `Connection: close`, which keeps the server free of
//! keep-alive. A streamed response simply ends when the connection does. A
//! request may come in chunks, as programs send what they do not know the
//! length of.

use std::io::{self, BufRead, Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use smallm::generate::Record;
use smallm::model::Kept;

/// The largest request head, in bytes.
const MAX_HEAD: usize = 64 * 1024;

/// The most headers that may follow a body in chunks.
const MAX_TRAILERS: usize = 100;

/// The largest request body, in bytes.
pub const MAX_BODY: usize = 32 * 1024 * 1024;

/// A parsed request.
#[derive(Debug)]
pub struct Request {
    pub method: String,
    /// The path without its query string.
    pub path: String,
    /// What follows the question mark, if there is one.
    query: Vec<(String, String)>,
    headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    /// What a job says about it, if it is one of a job's.
    pub job: Option<Arc<InJob>>,
    /// How long it waited for its model, which may have had to be loaded.
    pub waited: OnceLock<Duration>,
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
            query: Vec::new(),
            headers: vec![json],
            body,
            job: Some(job),
            waited: OnceLock::new(),
        }
    }

    /// Reads one request. `Ok(None)` means the peer closed the connection
    /// without sending anything.
    #[cfg(test)]
    pub fn read(stream: &mut impl BufRead) -> Result<Option<Request>, Rejection> {
        let Some(mut request) = Request::read_head(stream)? else {
            return Ok(None);
        };
        request.read_body(stream, &mut io::sink())?;
        Ok(Some(request))
    }

    /// Reads a request up to its body, which [`read_body`](Self::read_body) or
    /// [`body_from`](Self::body_from) read then. `Ok(None)` is as for [`read`](Self::read).
    pub fn read_head(stream: &mut impl BufRead) -> Result<Option<Request>, Rejection> {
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
        Ok(Some(Request {
            method: method.to_string(),
            path: path.to_string(),
            query: parameters(query),
            headers,
            body: Vec::new(),
            job: None,
            waited: OnceLock::new(),
        }))
    }

    /// Tells the client to send the body, if it waits for that. curl does so for a second
    /// when the body is long.
    pub fn go_on(&self, out: &mut impl Write) -> io::Result<()> {
        let waits = self.header("expect");
        if waits.is_some_and(|value| value.eq_ignore_ascii_case("100-continue")) {
            out.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
            out.flush()?;
        }
        Ok(())
    }

    /// Reads the body into memory. The client is told to send it on `out`.
    pub fn read_body(
        &mut self,
        stream: &mut impl BufRead,
        out: &mut impl Write,
    ) -> Result<(), Rejection> {
        let mut from = self.body_from(stream)?;
        let too_large = reject(413, "request body is too large");
        if from.left > MAX_BODY as u64 {
            return Err(too_large);
        }
        // A client that left is noticed by what is read next.
        let _ = self.go_on(out);
        let mut body = Vec::with_capacity(from.left as usize);
        let read = Read::take(&mut from, MAX_BODY as u64 + 1).read_to_end(&mut body);
        read.map_err(|_| reject(400, "incomplete request body"))?;
        if body.len() > MAX_BODY {
            return Err(too_large);
        }
        self.body = body;
        Ok(())
    }

    /// The body, as it comes from `stream`. An error means that it broke off.
    pub fn body_from<'s, R: BufRead>(&self, stream: &'s mut R) -> Result<Body<'s, R>, Rejection> {
        let in_chunks = match self.header("transfer-encoding") {
            Some(coding) if coding.eq_ignore_ascii_case("chunked") => true,
            Some(_) => return Err(reject(501, "a body may be sent in chunks, but not packed")),
            None => false,
        };
        let length = match self.header("content-length") {
            Some(length) if !in_chunks => length
                .parse()
                .map_err(|_| reject(400, "invalid Content-Length"))?,
            _ => 0,
        };
        Ok(Body {
            stream,
            left: length,
            next: in_chunks.then_some(Next::First),
        })
    }

    /// The value of a parameter in the query string.
    pub fn query_value(&self, name: &str) -> Option<&str> {
        let mut own = self.query.iter().filter(|(key, _)| key == name);
        own.next().map(|(_, value)| &value[..])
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

/// The parameters of a query string.
fn parameters(query: &str) -> Vec<(String, String)> {
    // A space may be written as a plus in here.
    let read = |text: &str| decoded(&text.replace('+', " "));
    let pairs = query.split('&').filter_map(|pair| pair.split_once('='));
    pairs
        .map(|(name, value)| (read(name), read(value)))
        .collect()
}

/// A part of an address in which some bytes are written as `%` and two hexadecimal digits,
/// as those are that would end it.
pub fn decoded(text: &str) -> String {
    let mut bytes = Vec::with_capacity(text.len());
    let mut rest = text.as_bytes();
    while let [first, others @ ..] = rest {
        let digits = others.get(..2).filter(|_| *first == b'%');
        let digits = digits.and_then(|digits| std::str::from_utf8(digits).ok());
        match digits.and_then(|digits| u8::from_str_radix(digits, 16).ok()) {
            Some(byte) => {
                bytes.push(byte);
                rest = &others[2..];
            }
            None => {
                bytes.push(*first);
                rest = others;
            }
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The body of a request, as it comes in.
pub struct Body<'s, R> {
    stream: &'s mut R,
    /// The bytes that are still to come of it, or of the chunk that is read.
    left: u64,
    /// What follows those, for a body in chunks that has not ended.
    next: Option<Next>,
}

/// The chunk that comes next. Each has its length in a line ahead of it, and a line end
/// after it. The last one has no bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Next {
    First,
    Another,
}

impl<R: BufRead> Body<'_, R> {
    /// A line of the frame around the chunks, without its end.
    fn line(&mut self) -> io::Result<String> {
        let mut line = Vec::new();
        Read::take(&mut *self.stream, MAX_HEAD as u64).read_until(b'\n', &mut line)?;
        match line.pop() {
            Some(b'\n') => {}
            _ => return Err(io::ErrorKind::UnexpectedEof.into()),
        }
        let line = String::from_utf8(line).map_err(|_| io::ErrorKind::InvalidData)?;
        Ok(line.trim().to_string())
    }

    /// Reads up to the bytes of the next chunk, or to the end of the body.
    fn begin_chunk(&mut self, next: Next) -> io::Result<()> {
        if next == Next::Another && !self.line()?.is_empty() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let line = self.line()?;
        // Something about the chunk may follow its length.
        let length = line.split(';').next().unwrap_or_default().trim();
        self.left = u64::from_str_radix(length, 16).map_err(|_| io::ErrorKind::InvalidData)?;
        self.next = Some(Next::Another);
        if self.left == 0 {
            self.next = None;
            // More headers may end the body. Nothing here needs them.
            for _ in 0..MAX_TRAILERS {
                if self.line()?.is_empty() {
                    return Ok(());
                }
            }
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(())
    }
}

impl<R: BufRead> Read for Body<'_, R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if let (0, Some(next)) = (self.left, self.next) {
            self.begin_chunk(next)?;
        }
        if self.left == 0 || out.is_empty() {
            return Ok(0);
        }
        let count = Read::take(&mut *self.stream, self.left).read(out)?;
        if count == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.left -= count as u64;
        Ok(count)
    }
}

/// The standard phrase for the status codes this server sends.
fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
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

/// A client that asks with `HEAD`, as programs do that only want to know whether the
/// server answers. It gets what `GET` would give, without the body.
pub struct HeadOnly<'o, C> {
    out: &'o mut C,
    /// How much of the end of the headers has gone out.
    ended: usize,
}

/// What the headers of a response end with.
const HEAD_END: [u8; 4] = *b"\r\n\r\n";

impl<'o, C: Client> HeadOnly<'o, C> {
    pub fn new(out: &'o mut C) -> HeadOnly<'o, C> {
        HeadOnly { out, ended: 0 }
    }
}

impl<C: Client> Write for HeadOnly<'_, C> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut head = 0;
        for &byte in bytes {
            let Some(&next) = HEAD_END.get(self.ended) else {
                break;
            };
            self.ended = match byte == next {
                true => self.ended + 1,
                false => usize::from(byte == HEAD_END[0]),
            };
            head += 1;
        }
        self.out.write_all(&bytes[..head])?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

impl<C: Client> Client for HeadOnly<'_, C> {
    fn gone(&self) -> bool {
        self.out.gone()
    }

    fn is_here(&self) -> bool {
        self.out.is_here()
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

    #[test]
    fn parameters_are_decoded() {
        let line = "DELETE /models?model=hf.co%2Fa%2Fb%3AQ4_0&x=1+2&bad=%zz%4&y HTTP/1.1\r\n\r\n";
        let request = Request::read(&mut line.as_bytes()).unwrap().unwrap();
        assert_eq!(request.path, "/models");
        for (name, value) in [
            ("model", Some("hf.co/a/b:Q4_0")),
            ("x", Some("1 2")),
            ("bad", Some("%zz%4")),
            ("y", None),
        ] {
            assert_eq!(request.query_value(name), value, "{name}");
        }
        assert_eq!(decoded("caf%C3%A9+%"), "caf\u{e9}+%");
    }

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
    fn a_body_may_come_in_chunks() {
        let head = "POST /a HTTP/1.1\r\nTransfer-Encoding: Chunked\r\n\r\n";
        for (body, expected) in [
            ("0\r\n\r\n", ""),
            (
                "5\r\nfirst\r\nb;x=1\r\n and second\r\n0\r\n\r\nEXTRA",
                "first and second",
            ),
            ("2\r\n\r\n\r\n1\r\na\r\n0\r\nX-Sum: 1\r\n\r\n", "\r\na"),
        ] {
            let request = read(&format!("{head}{body}")).unwrap().unwrap();
            assert_eq!(request.body, expected.as_bytes(), "{body:?}");
        }
        // A long one without a length is noticed as well.
        let chunk = format!("{MAX_BODY:x}\r\n{}\r\n", "a".repeat(MAX_BODY));
        let long = format!("{head}{chunk}1\r\na\r\n0\r\n\r\n");
        assert_eq!(read(&long).unwrap_err().status, 413);
    }

    #[test]
    fn a_client_that_waits_is_told_to_send_the_body() {
        let told = |expect: &str, length: usize| {
            let text = format!("POST / HTTP/1.1\r\n{expect}Content-Length: {length}\r\n\r\nabc");
            let mut stream = text.as_bytes();
            let mut request = Request::read_head(&mut stream).unwrap().unwrap();
            let mut out = Vec::new();
            let read = request.read_body(&mut stream, &mut out);
            (read.is_ok(), String::from_utf8(out).unwrap())
        };
        let go_on = "HTTP/1.1 100 Continue\r\n\r\n".to_string();
        assert_eq!(told("Expect: 100-continue\r\n", 3), (true, go_on));
        assert_eq!(told("", 3), (true, String::new()));
        // It need not send what is not taken.
        let too_long = told("Expect: 100-continue\r\n", MAX_BODY + 1);
        assert_eq!(too_long, (false, String::new()));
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
        for body in [
            "",
            "x\r\nhi\r\n0\r\n\r\n",
            "2\r\nhi\r\n",
            "2\r\nhi0\r\n\r\n",
            "9\r\nhi",
        ] {
            let request = format!("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n{body}");
            assert_eq!(status(&request), 400, "{body:?}");
        }
        assert_eq!(
            status("POST / HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n"),
            501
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
