//! The program as whoever starts and watches it sees it: its files after it
//! was killed, its statuses, and what it tells through a socket.
//!
//! These tests run the program itself, with the smallest model there is. It
//! comes from `SMALLM_TEST_MODELS`, as in `tests/golden.rs`.

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

const MODEL: &str = "stories260K.gguf";

/// The model, if it is there. One that `SMALLM_TEST_REQUIRE` names has to be.
fn model() -> Option<PathBuf> {
    let folder = std::env::var_os("SMALLM_TEST_MODELS");
    let path = folder.map(|folder| Path::new(&folder).join(MODEL));
    let path = path.filter(|path| path.exists());
    if path.is_none() {
        let required = std::env::var("SMALLM_TEST_REQUIRE").unwrap_or_default();
        let name = MODEL.trim_end_matches(".gguf");
        assert!(!required.split(',').any(|one| one == name), "no {MODEL}");
        eprintln!("skipped: {MODEL} is not in SMALLM_TEST_MODELS");
    }
    path
}

/// The program, which says nothing.
fn smallm(args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_smallm"));
    command.args(args).env("SOURCE_DATE_EPOCH", "1798000000");
    command.stdin(Stdio::null()).stdout(Stdio::null());
    command.stderr(Stdio::null());
    command
}

/// Whether the program can be started from here. An emulator that runs this test
/// may not be there for another program.
fn starts() -> bool {
    let started = smallm(&["version"]).status();
    if let Err(error) = &started {
        eprintln!("skipped: the program does not start: {error}");
    }
    started.is_ok()
}

/// A folder of its own for a test, which goes away with it.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let folder = format!("smallm-watched-{name}-{}", std::process::id());
        let folder = std::env::temp_dir().join(folder);
        std::fs::create_dir_all(&folder).unwrap();
        Folder(folder)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A program that ends with the test, however that ends.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn a_job_that_is_killed_again_and_again_has_the_same_results() {
    let Some(model) = model().filter(|_| starts()) else {
        return;
    };
    let model = model.to_str().unwrap();
    let folder = Folder::new("job");
    let (requests, whole, broken) = (
        folder.path("requests.jsonl"),
        folder.path("whole.jsonl"),
        folder.path("broken.jsonl"),
    );
    let mut lines = String::new();
    for (number, start) in ["Once upon a time", "The dog", "Lily had"]
        .iter()
        .enumerate()
    {
        let sampling = format!("\"max_tokens\":150,\"temperature\":{number}");
        lines += &format!("{{\"prompt\":\"{start}\",{sampling}}}\n");
    }
    // One that gets an error for its result.
    lines += "{\"custom_id\":\"x\",\"method\":\"POST\",\"url\":\"/v1/nothing\",\"body\":{}}\n";
    std::fs::write(&requests, lines).unwrap();
    let run = |results: &str, threads: &str| {
        let often = ["--save-every", "0.01", "--tries", "1000000"];
        let how = ["--device", "cpu", "--parallel", "2", "--threads", threads];
        let mut command = smallm(&["batch", model, &requests, results]);
        command.args(often).args(how);
        command
    };
    assert_eq!(run(&whole, "2").status().unwrap().code(), Some(0));
    let results = std::fs::read_to_string(&whole).unwrap();
    assert_eq!(results.lines().count(), 4);
    assert_eq!(results.matches("\"status_code\":200").count(), 3);

    // It gets a little more time in each run, so that it gets somewhere on the
    // slowest machine too.
    let (mut kills, mut time) = (0, Duration::from_millis(5));
    loop {
        let threads = ["1", "2", "3"][kills % 3];
        let mut job = Running(run(&broken, threads).spawn().unwrap());
        std::thread::sleep(time);
        if let Some(status) = job.0.try_wait().unwrap() {
            assert_eq!(status.code(), Some(0));
            break;
        }
        drop(job);
        kills += 1;
        time += time / 8;
        // What is there is the beginning of what it will be, but for a line
        // that is not whole.
        let so_far = std::fs::read_to_string(&broken).unwrap_or_default();
        let end = so_far.rfind('\n').map_or(0, |end| end + 1);
        assert!(results.starts_with(&so_far[..end]), "after {kills} kills");
    }
    assert!(kills > 0);
    assert_eq!(std::fs::read_to_string(&broken).unwrap(), results);
    assert!(!Path::new(&format!("{broken}.journal")).exists());
}

/// Where the power never lasts until a prompt is read, a job gets to its end all
/// the same: what the model has come to is on the drive.
#[test]
fn a_job_gets_on_within_a_prompt() {
    let Some(model) = model().filter(|_| starts()) else {
        return;
    };
    let model = model.to_str().unwrap();
    // A fast computer may be done before its work is seen here. Then it gets more to do.
    for count in [2, 8, 32, 128] {
        let (kills, most) = stopped_within_prompts(model, count);
        println!("{count} requests, {kills} kills, contexts of up to {most} bytes");
        if kills > 2 && most > 0 {
            return;
        }
    }
    panic!("it was never seen at work");
}

/// Stops a job of `count` requests whenever it has saved something, and checks that its
/// results are those of a job that nobody stops. Returns how often it was stopped, and the
/// size of the largest context that it left.
fn stopped_within_prompts(model: &str, count: usize) -> (usize, usize) {
    let folder = Folder::new(&format!("prompt-{count}"));
    let (requests, whole, broken) = (
        folder.path("requests.jsonl"),
        folder.path("whole.jsonl"),
        folder.path("broken.jsonl"),
    );
    let story = "Once upon a time, there was a little girl named Lily. She had a red ball. ";
    let mut lines = String::new();
    for number in 0..count {
        let prompt = format!("Story {number}. {}", story.repeat(9));
        // On a slow computer each token takes a run of its own.
        let sampling = format!("\"max_tokens\":12,\"temperature\":{}", number % 2);
        lines += &format!("{{\"prompt\":\"{prompt}\",{sampling}}}\n");
    }
    std::fs::write(&requests, lines).unwrap();
    let run = |results: &str| {
        // It reads slowly, in small batches, and saves as often as it may.
        let often = ["--save-every", "0.01", "--tries", "3", "--batch", "8"];
        let how = ["--device", "cpu", "--parallel", "1", "--threads", "1"];
        let mut command = smallm(&["batch", model, &requests, results]);
        command.args(often).args(how);
        command
    };
    assert_eq!(run(&whole).status().unwrap().code(), Some(0));
    let results = std::fs::read_to_string(&whole).unwrap();
    assert_eq!(results.matches("\"status_code\":200").count(), count);

    // Each run ends as soon as it has saved something. A request that gets
    // nowhere is given up after three of them, so each has to get on.
    //
    // Only what is whole of a context is something to go on from. A save writes the
    // length of its part last, which stands before the part.
    let size = |name: &str| {
        let bytes = std::fs::read(folder.path(name)).unwrap_or_default();
        let mut end = 16;
        while let Some(length) = bytes.get(end..end + 8) {
            match u64::from_le_bytes(length.try_into().unwrap()) {
                0 => break,
                length => end += 8 + length as usize,
            }
        }
        if end > 16 { end } else { 0 }
    };
    let sizes = || -> Vec<usize> {
        let names = (0..count).map(|number| format!("broken.jsonl.context-{number}"));
        names.map(|name| size(&name)).collect()
    };
    let (mut kills, mut most) = (0, 0);
    // Requests that were begun. The first run of each saves only that.
    let mut begun = Vec::new();
    loop {
        let before = sizes();
        let mut job = Running(run(&broken).spawn().unwrap());
        let ended = loop {
            if let Some(status) = job.0.try_wait().unwrap() {
                break Some(status);
            }
            let journal = std::fs::read_to_string(folder.path("broken.jsonl.journal"));
            let journal = journal.unwrap_or_default();
            let is_new = |number: &usize| {
                !begun.contains(number) && journal.contains(&format!("{{\"begun\":{number}}}"))
            };
            if let Some(number) = (0..count).find(is_new) {
                begun.push(number);
                break None;
            }
            if sizes()
                .iter()
                .zip(&before)
                .any(|(now, before)| now > before)
            {
                break None;
            }
            // Some systems sleep for ten milliseconds at least, and a fast computer
            // has done all of it by then.
            std::thread::yield_now();
        };
        most = most.max(sizes().into_iter().max().unwrap_or(0));
        if let Some(status) = ended {
            assert_eq!(status.code(), Some(0));
            break;
        }
        kills += 1;
        assert!(kills < 5000, "it gets nowhere");
    }
    assert_eq!(std::fs::read_to_string(&broken).unwrap(), results);
    assert_eq!(sizes_left(&folder), 0);
    (kills, most)
}

/// How many contexts a job has left behind.
fn sizes_left(folder: &Folder) -> usize {
    let files = std::fs::read_dir(&folder.0).unwrap().flatten();
    let names = files.map(|file| file.file_name().to_string_lossy().into_owned());
    names.filter(|name| name.contains("context")).count()
}

#[test]
fn the_status_says_whether_to_try_again() {
    if !starts() {
        return;
    }
    let status = |args: &[&str]| smallm(args).status().unwrap().code();
    let missing = "/there/is/no/such.gguf";
    assert_eq!(status(&["serve", missing, "--port", "0"]), Some(1));
    assert_eq!(status(&["serve", "--stall-limit", "soon"]), Some(1));
    assert_eq!(status(&["batch", missing, "a", "b"]), Some(1));
    let Some(model) = model() else {
        return;
    };
    let taken = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    let model = model.to_str().unwrap();
    // The other program may be gone the next time.
    assert_eq!(status(&["serve", model, "--port", &port]), Some(75));
}

/// Sends a request to a server, and returns all of its response.
#[cfg(unix)]
fn ask(port: u16, method: &str, path: &str, body: &str) -> String {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let length = body.len();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\ncontent-length: {length}\r\n\r\n{body}"
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    response
}

#[cfg(unix)]
#[test]
fn a_server_tells_how_it_goes() {
    use std::collections::HashMap;
    use std::os::unix::net::UnixDatagram;
    use std::os::unix::process::ExitStatusExt;

    let Some(model) = model().filter(|_| starts()) else {
        return;
    };
    let folder = Folder::new("notify");
    let socket = folder.path("notify");
    let watcher = UnixDatagram::bind(&socket).unwrap();
    watcher
        .set_read_timeout(Some(Duration::from_secs(60)))
        .unwrap();
    let next = || -> HashMap<String, String> {
        let mut message = [0; 1024];
        let len = watcher.recv(&mut message).expect("a message in a minute");
        let text = std::str::from_utf8(&message[..len]).unwrap();
        let fields = text.lines().filter_map(|line| line.split_once('='));
        fields
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    };
    let port = {
        let free = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        free.local_addr().unwrap().port()
    };
    let model = model.to_str().unwrap();
    let mut command = smallm(&["serve", model, "--port", &port.to_string()]);
    // It is to be heard ten times a second.
    command.args(["--device", "cpu", "--stall-limit", "30"]);
    command.env("NOTIFY_SOCKET", &socket);
    command.env("WATCHDOG_USEC", "400000");
    let mut server = Running(command.spawn().unwrap());
    while !next().contains_key("READY") {}

    // Nothing is asked, and all is well.
    let idle = next();
    assert_eq!(idle["X_PHASE"], "idle");
    assert_eq!(idle["WATCHDOG"], "1");
    let count: u64 = idle["X_COUNT"].parse().unwrap();
    let health = ask(port, "GET", "/health", "");
    assert!(health.starts_with("HTTP/1.1 200"), "{health}");
    assert!(health.contains("\"status\":\"ok\""), "{health}");

    // A request moves the count, and is a step.
    let body = "{\"prompt\":\"Once upon a time\",\"max_tokens\":200,\"temperature\":0}";
    let answer = ask(port, "POST", "/v1/completions", body);
    assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
    let mut last = next();
    while last["X_STEP"] != "1" {
        last = next();
    }
    // One that is over between two looks is not seen.
    assert!(last["X_COUNT"].parse::<u64>().unwrap() >= count);
    let metrics = ask(port, "GET", "/metrics", "");
    assert!(
        metrics.contains("smallm_requests_processing 0"),
        "{metrics}"
    );

    // It ends when it is asked to.
    let id = server.0.id().to_string();
    assert!(Command::new("kill").arg(&id).status().unwrap().success());
    assert_eq!(server.0.wait().unwrap().signal(), Some(15));
}
