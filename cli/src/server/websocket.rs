//! WebSockets (RFC 6455), which carry the realtime API: messages both ways on
//! the connection of one request.
//!
//! A connection begins as a request for an upgrade, which [`accept`] answers.
//! After that a [`Receiver`] reads what the client sends and a [`Sender`]
//! writes to it, each from a thread of its own. The bytes of a frame are kept
//! as they come, so a read that times out loses nothing. A client that has been
//! silent for as long as the read timeout is asked whether it is still there
//! (a ping), and is taken for gone after another such silence.
//!
//! Compression and other extensions are not offered.

use std::io::{self, BufRead, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use smallm::request::from_base64;

use super::http::{self, Rejection, Request};
use super::response::to_base64;

/// The most bytes of a message, which may come in pieces.
const MAX_MESSAGE: usize = http::MAX_BODY;

/// What the key of a handshake is hashed with, by the standard.
const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// The kinds of frames.
const CONTINUED: u8 = 0;
const TEXT: u8 = 1;
const BINARY: u8 = 2;
const CLOSE: u8 = 8;
const PING: u8 = 9;
const PONG: u8 = 10;

/// Why a connection ends: a code of the standard, and words for a person.
type Fault = (u16, &'static str);

/// Whether `request` asks for a WebSocket.
pub fn is_wanted(request: &Request) -> bool {
    let mut protocols = request.list("upgrade");
    protocols.any(|name| name.eq_ignore_ascii_case("websocket"))
}

/// Whether a web page of another site sent `request`. Browsers let a page
/// connect to any address and read what comes back, so a page could use the
/// model of whoever looks at it. They say which site the page is from. `local`
/// is for a connection within this machine: a site can have its own name lead
/// there, so the request has to call the machine by a local name then.
pub fn is_from_elsewhere(request: &Request, local: bool) -> bool {
    // Programs other than browsers send none.
    let Some(origin) = request.header("origin") else {
        return false;
    };
    let host = request.header("host").unwrap_or_default();
    let site = origin.split_once("://").map_or("", |(_, site)| site);
    let same = !host.is_empty() && site.eq_ignore_ascii_case(host);
    !same || (local && !is_local(host))
}

/// Whether the value of a `Host` header names this machine.
fn is_local(host: &str) -> bool {
    let name = match host.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or_default(),
        None => host.split(':').next().unwrap_or_default(),
    };
    let address: Result<std::net::IpAddr, _> = name.parse();
    name.eq_ignore_ascii_case("localhost") || address.is_ok_and(|a| a.is_loopback())
}

/// The response that turns the connection of `request` into a WebSocket, which
/// speaks `protocol` if that is one of those the client offers.
pub fn accept(request: &Request, protocol: &str) -> Result<String, Rejection> {
    let reject = |status, message| Err(Rejection { status, message });
    if request.method != "GET" {
        return reject(405, "a WebSocket starts with a GET request");
    }
    if request.header("sec-websocket-version") != Some("13") {
        return reject(426, "only version 13 of WebSocket is supported");
    }
    let key = request.header("sec-websocket-key").unwrap_or_default();
    if from_base64(key).is_none_or(|bytes| bytes.len() != 16) {
        return reject(400, "the Sec-WebSocket-Key is missing or malformed");
    }
    let accepted = to_base64(&sha1(format!("{key}{GUID}").as_bytes()));
    // A browser gives up when none of the protocols it offers is chosen.
    let mut offered = request.list("sec-websocket-protocol");
    let chosen = match offered.any(|name| name == protocol) {
        true => format!("Sec-WebSocket-Protocol: {protocol}\r\n"),
        false => String::new(),
    };
    Ok(format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\
         Sec-WebSocket-Accept: {accepted}\r\n{chosen}\r\n"
    ))
}

/// The SHA-1 hash of `data`. The handshake wants it, to show that the server
/// knows WebSockets, and not to keep anything safe.
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut state = [
        0x6745_2301u32,
        0xefcd_ab89,
        0x98ba_dcfe,
        0x1032_5476,
        0xc3d2_e1f0,
    ];
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&(8 * data.len() as u64).to_be_bytes());
    for block in padded.chunks_exact(64) {
        let mut words = [0u32; 80];
        for (word, bytes) in words.iter_mut().zip(block.chunks_exact(4)) {
            *word = u32::from_be_bytes(bytes.try_into().expect("four bytes"));
        }
        for at in 16..80 {
            let mixed = words[at - 3] ^ words[at - 8] ^ words[at - 14] ^ words[at - 16];
            words[at] = mixed.rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = state;
        for (at, word) in words.into_iter().enumerate() {
            let (mixed, constant) = match at / 20 {
                0 => ((b & c) | (!b & d), 0x5a82_7999),
                1 => (b ^ c ^ d, 0x6ed9_eba1),
                2 => ((b & c) | (b & d) | (c & d), 0x8f1b_bcdc),
                _ => (b ^ c ^ d, 0xca62_c1d6),
            };
            let terms = [mixed, e, constant, word].into_iter();
            let next = terms.fold(a.rotate_left(5), u32::wrapping_add);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, next);
        }
        for (sum, value) in state.iter_mut().zip([a, b, c, d, e]) {
            *sum = sum.wrapping_add(value);
        }
    }
    let mut hash = [0; 20];
    for (bytes, word) in hash.chunks_exact_mut(4).zip(state) {
        bytes.copy_from_slice(&word.to_be_bytes());
    }
    hash
}

/// Writes messages to the client, from any thread.
pub struct Sender<W> {
    out: Mutex<W>,
    open: AtomicBool,
}

impl<W: Write> Sender<W> {
    pub fn new(out: W) -> Sender<W> {
        Sender {
            out: Mutex::new(out),
            open: AtomicBool::new(true),
        }
    }

    /// Whether messages still go out: neither side has ended the connection,
    /// and no write has failed.
    pub fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    /// Sends a text. False once nobody is there to read it.
    pub fn text(&self, text: &str) -> bool {
        self.frame(TEXT, text.as_bytes())
    }

    /// Ends the connection, for the reason that `code` stands for: 1000 when
    /// all is said.
    pub fn close(&self, code: u16, reason: &str) {
        let mut payload = code.to_be_bytes().to_vec();
        payload.extend_from_slice(reason.as_bytes());
        self.frame(CLOSE, &payload);
    }

    /// Sends one frame, a whole message. Frames of a server are not masked.
    fn frame(&self, kind: u8, payload: &[u8]) -> bool {
        let mut bytes = Vec::with_capacity(payload.len() + 10);
        bytes.push(0x80 | kind);
        match payload.len() {
            len @ 0..=125 => bytes.push(len as u8),
            len @ 126..=0xffff => {
                bytes.push(126);
                bytes.extend_from_slice(&(len as u16).to_be_bytes());
            }
            len => {
                bytes.push(127);
                bytes.extend_from_slice(&(len as u64).to_be_bytes());
            }
        }
        bytes.extend_from_slice(payload);
        let mut out = self
            .out
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !self.is_open() {
            return false;
        }
        let sent = out.write_all(&bytes).and_then(|()| out.flush()).is_ok();
        // A write that failed may have left half of a frame behind.
        if !sent || kind == CLOSE {
            self.open.store(false, Ordering::Release);
        }
        sent
    }
}

/// Reads the messages of the client.
pub struct Receiver<R> {
    reader: R,
    decoder: Decoder,
    /// Whether the client was asked if it is still there, and has sent nothing
    /// since.
    asked: bool,
}

impl<R: BufRead> Receiver<R> {
    pub fn new(reader: R) -> Receiver<R> {
        Receiver {
            reader,
            decoder: Decoder::default(),
            asked: false,
        }
    }

    /// Waits for the next message. `None` once there are no more: the client
    /// said goodbye, is gone, or broke the rules. Pings are answered on the
    /// way.
    pub fn next<W: Write>(&mut self, sender: &Sender<W>) -> Option<Message> {
        loop {
            let bytes = match self.reader.fill_buf() {
                Ok([]) => return None,
                Ok(bytes) => bytes,
                Err(error) => match error.kind() {
                    io::ErrorKind::Interrupted => continue,
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut if !self.asked => {
                        self.asked = true;
                        match sender.frame(PING, b"") {
                            true => continue,
                            false => return None,
                        }
                    }
                    _ => return None,
                },
            };
            self.asked = false;
            let (used, event) = match self.decoder.feed(bytes) {
                Ok(fed) => fed,
                Err((code, reason)) => {
                    sender.close(code, reason);
                    return None;
                }
            };
            self.reader.consume(used);
            match event {
                None => {}
                Some(Event::Message(message)) => return Some(message),
                Some(Event::Ping(data)) => {
                    sender.frame(PONG, &data);
                }
                Some(Event::Close(code)) => {
                    sender.close(code, "");
                    return None;
                }
            }
        }
    }
}

/// What a client sent.
#[derive(Debug, PartialEq, Eq)]
pub enum Message {
    Text(String),
    Binary(Vec<u8>),
}

/// What the end of a frame brings.
#[derive(Debug, PartialEq, Eq)]
enum Event {
    Message(Message),
    Ping(Vec<u8>),
    /// A goodbye, with the code to answer it with.
    Close(u16),
}

/// Makes messages of frames, whose bytes come in any pieces.
#[derive(Default)]
struct Decoder {
    /// The start of the frame that is being read, until it is whole.
    head: Vec<u8>,
    frame: Option<Frame>,
    /// The message that is being read, and its kind while it is not whole.
    message: Vec<u8>,
    kind: Option<u8>,
    /// The content of a ping or a goodbye, which may come between the frames
    /// of a message.
    control: Vec<u8>,
}

/// The rest of a frame whose head was read.
struct Frame {
    kind: u8,
    /// Whether it is the last one of its message.
    last: bool,
    mask: [u8; 4],
    /// The bytes read of it, and those to come.
    read: usize,
    left: usize,
}

/// The length of the head of a frame that begins with `start`, as far as that
/// tells.
fn head_len(start: &[u8]) -> usize {
    let Some(second) = start.get(1) else { return 2 };
    let long = match second & 0x7f {
        126 => 2,
        127 => 8,
        _ => 0,
    };
    let mask = if second & 0x80 != 0 { 4 } else { 0 };
    2 + long + mask
}

impl Decoder {
    /// Takes some of `bytes`, up to the end of a frame. Returns how many, and
    /// what the frame brought if it is whole.
    fn feed(&mut self, bytes: &[u8]) -> Result<(usize, Option<Event>), Fault> {
        let mut used = 0;
        let mut frame = match self.frame.take() {
            Some(frame) => frame,
            None => {
                while self.head.len() < head_len(&self.head) {
                    let Some(&byte) = bytes.get(used) else {
                        return Ok((used, None));
                    };
                    self.head.push(byte);
                    used += 1;
                }
                self.begin()?
            }
        };
        let rest = &bytes[used..];
        let part = &rest[..rest.len().min(frame.left)];
        let mask = frame.mask.iter().cycle().skip(frame.read % 4);
        let plain = part.iter().zip(mask).map(|(byte, mask)| byte ^ mask);
        match frame.kind {
            CLOSE | PING | PONG => self.control.extend(plain),
            _ => self.message.extend(plain),
        }
        frame.read += part.len();
        frame.left -= part.len();
        used += part.len();
        if frame.left > 0 {
            self.frame = Some(frame);
            return Ok((used, None));
        }
        Ok((used, self.end(&frame)?))
    }

    /// The frame whose head was read, if it may come here.
    fn begin(&mut self) -> Result<Frame, Fault> {
        let head = std::mem::take(&mut self.head);
        let (kind, last) = (head[0] & 0x0f, head[0] & 0x80 != 0);
        if head[0] & 0x70 != 0 {
            return Err((1002, "a reserved bit is set"));
        }
        if head[1] & 0x80 == 0 {
            return Err((1002, "a client has to mask its frames"));
        }
        let (long, mask) = head[2..].split_at(head.len() - 6);
        let left = match long {
            [] => u64::from(head[1] & 0x7f),
            long => long.iter().fold(0, |len, &b| (len << 8) | u64::from(b)),
        };
        match kind {
            CLOSE | PING | PONG if !last || left > 125 => {
                return Err((1002, "a control frame is short and whole"));
            }
            CLOSE | PING | PONG => {}
            CONTINUED if self.kind.is_none() => {
                return Err((1002, "nothing is there to go on with"));
            }
            TEXT | BINARY if self.kind.is_some() => {
                return Err((1002, "a message starts within another"));
            }
            CONTINUED => {}
            TEXT | BINARY => self.kind = Some(kind),
            _ => return Err((1002, "an unknown kind of frame")),
        }
        if left > (MAX_MESSAGE - self.message.len()) as u64 {
            return Err((1009, "a message is too large"));
        }
        Ok(Frame {
            kind,
            last,
            mask: mask.try_into().expect("four bytes"),
            read: 0,
            left: left as usize,
        })
    }

    /// What `frame`, which was read to its end, brings.
    fn end(&mut self, frame: &Frame) -> Result<Option<Event>, Fault> {
        let not_text = (1007, "a text is not valid UTF-8");
        Ok(match frame.kind {
            PING => Some(Event::Ping(std::mem::take(&mut self.control))),
            PONG => {
                self.control.clear();
                None
            }
            CLOSE => {
                let payload = std::mem::take(&mut self.control);
                let code = match payload[..] {
                    [] => 1000,
                    [first, second, ..] => u16::from_be_bytes([first, second]),
                    [_] => return Err((1002, "half a code to close with")),
                };
                // Those that the standard has, and those for everyone.
                if !matches!(code, 1000..=1003 | 1007..=1014 | 3000..=4999) {
                    return Err((1002, "an unknown code to close with"));
                }
                if std::str::from_utf8(payload.get(2..).unwrap_or_default()).is_err() {
                    return Err(not_text);
                }
                Some(Event::Close(code))
            }
            _ if !frame.last => None,
            _ => {
                let message = std::mem::take(&mut self.message);
                Some(Event::Message(match self.kind.take() {
                    Some(TEXT) => Message::Text(String::from_utf8(message).map_err(|_| not_text)?),
                    _ => Message::Binary(message),
                }))
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Read};

    fn request(head: &str) -> Request {
        let text = format!("{head}\r\n\r\n");
        Request::read(&mut text.as_bytes()).unwrap().unwrap()
    }

    /// A frame as a client sends it, masked.
    fn frame(first: u8, payload: &[u8]) -> Vec<u8> {
        let mask = [0x37, 0xfa, 0x21, 0x3d];
        let mut bytes = vec![first];
        match payload.len() {
            len @ 0..=125 => bytes.push(0x80 | len as u8),
            len @ 126..=0xffff => {
                bytes.push(0x80 | 126);
                bytes.extend((len as u16).to_be_bytes());
            }
            len => {
                bytes.push(0x80 | 127);
                bytes.extend((len as u64).to_be_bytes());
            }
        }
        bytes.extend(mask);
        bytes.extend(payload.iter().zip(mask.iter().cycle()).map(|(b, m)| b ^ m));
        bytes
    }

    /// The messages in `bytes`, and what the server wrote.
    fn received(bytes: &[u8]) -> (Vec<Message>, Vec<u8>) {
        let sender = Sender::new(Vec::new());
        let mut receiver = Receiver::new(bytes);
        let messages = std::iter::from_fn(|| receiver.next(&sender)).collect();
        (messages, sender.out.into_inner().unwrap())
    }

    #[test]
    fn hashes_are_those_of_the_standard() {
        let hex = |data: &[u8]| -> String {
            let hash = sha1(data);
            hash.iter().map(|byte| format!("{byte:02x}")).collect()
        };
        assert_eq!(hex(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(hex(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
        // 56 bytes, whose length goes into a second block.
        let long = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(hex(long), "84983e441c3bd26ebaae4aa1f95129e5e54670f1");
    }

    #[test]
    fn a_handshake_is_answered() {
        let head = "GET /v1/realtime HTTP/1.1\r\nHost: a\r\nUpgrade: WebSocket\r\n\
                    Connection: keep-alive, Upgrade\r\nSec-WebSocket-Version: 13\r\n\
                    Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==";
        // The example of the standard.
        let answer = accept(&request(head), "realtime").unwrap();
        assert!(answer.starts_with("HTTP/1.1 101 Switching Protocols\r\n"));
        assert!(answer.contains("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n"));
        assert!(!answer.contains("Protocol:") && answer.ends_with("\r\n\r\n"));
        assert!(is_wanted(&request(head)));
        assert!(!is_wanted(&request("GET / HTTP/1.1\r\nUpgrade: h2c")));
        // One of the protocols on offer.
        let offers = format!("{head}\r\nSec-WebSocket-Protocol: x, realtime");
        let answer = accept(&request(&offers), "realtime").unwrap();
        assert!(answer.contains("\r\nSec-WebSocket-Protocol: realtime\r\n"));
        let status = |head: &str| accept(&request(head), "realtime").unwrap_err().status;
        assert_eq!(status(&head.replace("GET", "POST")), 405);
        assert_eq!(status(&head.replace(": 13", ": 8")), 426);
        assert_eq!(status(&head.replace("dGhl", "")), 400);
        assert_eq!(status(&head.replace("dGhl", "....")), 400);
    }

    #[test]
    fn pages_of_other_sites_are_told_apart() {
        let from = |host: &str, origin: &str, local: bool| {
            let head = format!("GET / HTTP/1.1\r\nHost: {host}\r\nOrigin: {origin}");
            is_from_elsewhere(&request(&head), local)
        };
        assert!(!is_from_elsewhere(
            &request("GET / HTTP/1.1\r\nHost: a"),
            true
        ));
        assert!(!from("localhost:8080", "http://localhost:8080", true));
        assert!(!from("[::1]:8080", "http://[::1]:8080", true));
        assert!(!from("127.0.0.1:8080", "http://127.0.0.1:8080", true));
        assert!(from("localhost:8080", "https://example.com", true));
        assert!(from("localhost:8080", "http://localhost:3000", true));
        assert!(from("localhost:8080", "null", true));
        // A name of another site that leads to this machine.
        assert!(from("example.com:8080", "http://example.com:8080", true));
        assert!(!from("pi.local:8080", "http://pi.local:8080", false));
        assert!(from("pi.local:8080", "http://example.com", false));
    }

    #[test]
    fn messages_come_whole() {
        // The example of the standard, and its length in two and in eight bytes.
        let hello = [
            0x81, 0x85, 0x37, 0xfa, 0x21, 0x3d, 0x7f, 0x9f, 0x4d, 0x51, 0x58,
        ];
        assert_eq!(frame(0x81, b"Hello"), hello);
        let (middle, long) = ("a".repeat(300), "b".repeat(70_000));
        let mut bytes = hello.to_vec();
        bytes.extend(frame(0x81, middle.as_bytes()));
        bytes.extend(frame(0x82, long.as_bytes()));
        // One in three pieces, which part a letter, with a ping in between.
        bytes.extend(frame(0x01, b"caf\xc3"));
        bytes.extend(frame(0x89, b"there?"));
        bytes.extend(frame(0x00, b"\xa9"));
        bytes.extend(frame(0x80, b"!"));
        bytes.extend(frame(0x88, &1001u16.to_be_bytes()));
        // Nothing is read after a goodbye.
        bytes.extend(frame(0x81, b"more"));
        let expected = [
            Message::Text("Hello".into()),
            Message::Text(middle),
            Message::Binary(long.into_bytes()),
            Message::Text("caf\u{e9}!".into()),
        ];
        let (messages, written) = received(&bytes);
        assert_eq!(messages, expected);
        assert_eq!(written, *b"\x8a\x06there?\x88\x02\x03\xe9");
        // The same a byte at a time.
        struct Slow<'a>(&'a [u8]);
        impl Read for Slow<'_> {
            fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
                let len = out.len().min(1);
                self.0.read(&mut out[..len])
            }
        }
        let sender = Sender::new(Vec::new());
        let mut receiver = Receiver::new(BufReader::new(Slow(&bytes)));
        for message in expected {
            assert_eq!(receiver.next(&sender), Some(message));
        }
        assert_eq!(receiver.next(&sender), None);
        assert!(!sender.is_open() && !sender.text("late"));
    }

    #[test]
    fn a_client_that_breaks_the_rules_is_let_go() {
        let code = |bytes: &[u8]| {
            let (messages, written) = received(bytes);
            assert!(messages.is_empty(), "{messages:?}");
            assert_eq!(written[0], 0x88);
            assert_eq!(usize::from(written[1]), written.len() - 2);
            u16::from_be_bytes([written[2], written[3]])
        };
        // Not masked, a reserved bit, and a kind that there is not.
        assert_eq!(code(b"\x81\x05Hello"), 1002);
        assert_eq!(code(&frame(0xc1, b"a")), 1002);
        assert_eq!(code(&frame(0x83, b"a")), 1002);
        // A ping in pieces, and a long one.
        assert_eq!(code(&frame(0x09, b"a")), 1002);
        assert_eq!(code(&frame(0x89, &[0; 126])), 1002);
        // The rest of nothing, and a message within another.
        assert_eq!(code(&frame(0x80, b"a")), 1002);
        assert_eq!(code(&[frame(0x01, b"a"), frame(0x81, b"b")].concat()), 1002);
        assert_eq!(code(&frame(0x81, b"\xff")), 1007);
        assert_eq!(code(&frame(0x88, b"\x03")), 1002);
        assert_eq!(code(&frame(0x88, &1005u16.to_be_bytes())), 1002);
        assert_eq!(code(&frame(0x88, b"\x03\xe8\xff")), 1007);
        // A length that nobody should make room for.
        let mut huge = vec![0x82, 0xff];
        huge.extend(u64::MAX.to_be_bytes());
        huge.extend([0; 4]);
        assert_eq!(code(&huge), 1009);
        // A goodbye without a code is answered with the usual one.
        assert_eq!(code(&frame(0x88, b"")), 1000);
    }

    #[test]
    fn a_silent_client_is_asked_once() {
        /// What each read brings, nothing for a time-out.
        struct Quiet(std::vec::IntoIter<Vec<u8>>);
        impl Read for Quiet {
            fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
                let bytes = self.0.next().expect("it stops reading");
                out[..bytes.len()].copy_from_slice(&bytes);
                match bytes.len() {
                    0 => Err(io::ErrorKind::WouldBlock.into()),
                    len => Ok(len),
                }
            }
        }
        let pong = frame(0x8a, b"");
        let (silence, half) = (Vec::new(), pong[..3].to_vec());
        for (reads, pings) in [
            (vec![silence.clone(); 2], 1),
            // One that answers is asked again after the next silence, and a
            // part of a frame is an answer.
            (vec![vec![], pong.clone(), vec![], vec![]], 2),
            (
                vec![vec![], half, vec![], pong[3..].to_vec(), vec![], vec![]],
                3,
            ),
        ] {
            let sender = Sender::new(Vec::new());
            let mut receiver = Receiver::new(BufReader::new(Quiet(reads.into_iter())));
            assert_eq!(receiver.next(&sender), None);
            let written = sender.out.into_inner().unwrap();
            assert_eq!(written, b"\x89\x00".repeat(pings));
        }
    }

    #[test]
    fn long_messages_say_so() {
        let sent = |len: usize| {
            let sender = Sender::new(Vec::new());
            assert!(sender.text(&"a".repeat(len)));
            let bytes = sender.out.into_inner().unwrap();
            let head = bytes.len() - len;
            (bytes[..head].to_vec(), bytes.len())
        };
        assert_eq!(sent(125), (vec![0x81, 125], 127));
        assert_eq!(sent(126), (vec![0x81, 126, 0, 126], 130));
        assert_eq!(
            sent(65_536),
            (vec![0x81, 127, 0, 0, 0, 0, 0, 1, 0, 0], 65_546)
        );
    }
}
