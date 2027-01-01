//! Knows what the program works on, and whether it gets anywhere.
//!
//! A program that hangs looks like one that takes long: it is there, and no
//! answer comes. So each piece of work, a request or the loading of a model, is
//! noted here with its pulse ([`smallm::pulse`]) for as long as it takes. A
//! thread looks at all of them once a second. It tells how it goes to
//!
//! - whoever has the socket in `NOTIFY_SOCKET`, such as systemd (`notify.rs`),
//! - clients that ask for `/health` or `/metrics`,
//! - the program itself, which with `--stall-limit` ends when nothing moves.
//!
//! That thread does none of the work, so it could go on saying that all is well
//! while everything else hangs. It only does so after it saw things move.
//!
//! All is well once each piece of work has gone on since the last time that all
//! was. Each one has to, so that one that hangs does not hide behind the
//! others. Two kinds are left out:
//!
//! - Work that waits for a client. Nothing here can make it go on.
//! - Work that waits for its turn while other work goes on. When all of it
//!   waits, each for the others, it never will.
//!
//! Time is counted in looks and not with a clock. A program that was stopped
//! for an hour, and then goes on, has not been stuck for an hour.

mod notify;

use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use smallm::json::Json;
use smallm::pulse::{self, Carried, Pulse};

use crate::args::{Args, Spec, value};
use notify::Notifier;

/// What the program works on.
pub static WATCH: Watch = Watch::new();

/// The option for how long nothing may move.
pub const STALL_LIMIT: Spec = value(
    "stall-limit",
    None,
    "End the program with status 75 once nothing has moved for this many seconds, so that \
     whatever started it can start it again (default: never)",
);

/// The value of that option.
pub fn stall_limit(args: &Args) -> Result<Option<Duration>, String> {
    let seconds: Option<f64> = args.number("stall-limit")?;
    match seconds {
        None => Ok(None),
        Some(seconds) if (0.1..=86400.0).contains(&seconds) => {
            Ok(Some(Duration::from_secs_f64(seconds)))
        }
        Some(_) => Err("--stall-limit is 0.1 to 86400 seconds".into()),
    }
}

/// How often the thread looks, unless someone wants to hear more often.
const EVERY: Duration = Duration::from_secs(1);

/// Without a limit of its own, `/health` calls the program stuck after this
/// time. Work gives a sign within a second or so, even on slow boards.
const STUCK: Duration = Duration::from_secs(60);

/// How much longer a start may take with each sign that loading goes on.
const LONGER: Duration = Duration::from_secs(15);

/// The kinds of work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Loads a model.
    Loading,
    /// Answers a request.
    Request,
}

/// What the program does at the moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Loading,
    /// It reads what it was given, or prepares that.
    Prompt,
    Writing,
    /// All that is left waits for clients.
    Waiting,
    Idle,
}

impl Phase {
    /// The name that programs see.
    pub fn name(self) -> &'static str {
        match self {
            Phase::Loading => "loading",
            Phase::Prompt => "prompt",
            Phase::Writing => "writing",
            Phase::Waiting => "waiting",
            Phase::Idle => "idle",
        }
    }
}

/// What a piece of work waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Waits {
    Nothing,
    /// Its turn, which other work has.
    Turn,
    /// Someone outside of the program.
    Client,
}

/// A piece of work.
struct Work {
    number: u64,
    kind: Kind,
    name: String,
    pulse: Arc<Pulse>,
    /// Its count at the last look, if there was one since it began.
    last: Option<u64>,
    /// Its count when all was well for the last time, if it was there then.
    well: Option<u64>,
    /// For how long it has not moved although it was its turn.
    still: Duration,
}

impl Work {
    fn waits(&self) -> Waits {
        if self.pulse.is_outside() {
            Waits::Client
        } else if self.pulse.is_waiting() {
            Waits::Turn
        } else {
            Waits::Nothing
        }
    }

    fn phase(&self) -> Phase {
        let tokens = self.pulse.tokens();
        match self.kind {
            Kind::Loading => Phase::Loading,
            Kind::Request if tokens.is_reading() || tokens.written == 0 => Phase::Prompt,
            Kind::Request => Phase::Writing,
        }
    }
}

struct State {
    works: Vec<Work>,
    /// How many there were, which numbers them.
    begun: u64,
    /// Requests that are done.
    step: u64,
    /// Grows whenever all is well and something is worked on.
    count: u64,
    well: bool,
    /// Whether the program has loaded what it needs.
    ready: bool,
    /// The limit of `--stall-limit`.
    limit: Option<Duration>,
}

/// How things are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seen {
    pub well: bool,
    pub phase: Phase,
    pub count: u64,
    pub step: u64,
    /// Requests that are worked on.
    pub requests: usize,
    /// How many of them wait for their turn.
    pub waiting: usize,
    /// For how long the work that has stood still the longest has done so.
    pub still: Duration,
    /// The name of that work.
    pub stuck: Option<String>,
    /// Whether something is lost that the work needs.
    pub broken: bool,
}

impl State {
    /// How things were at the last look, and what goes on now.
    fn seen(&self, broken: bool) -> Seen {
        // The one that has stood still the longest, or the first of those that
        // go on.
        let works = self.works.iter().rev();
        let works = works.filter(|work| work.waits() == Waits::Nothing || !work.still.is_zero());
        let work = works.max_by_key(|work| work.still);
        let requests = || self.works.iter().filter(|work| work.kind == Kind::Request);
        let waiting = requests().filter(|work| work.waits() == Waits::Turn);
        Seen {
            well: self.well && !broken,
            phase: match work {
                Some(work) => work.phase(),
                None if self.works.is_empty() => Phase::Idle,
                None => Phase::Waiting,
            },
            count: self.count,
            step: self.step,
            requests: requests().count(),
            waiting: waiting.count(),
            still: work.map_or(Duration::ZERO, |work| work.still),
            stuck: work
                .filter(|work| !work.still.is_zero())
                .map(|work| work.name.clone()),
            broken,
        }
    }
}

impl Seen {
    /// What is wrong, for people. `None` while it may still be that something
    /// takes long.
    fn fault(&self, limit: Duration) -> Option<String> {
        if self.broken {
            let what = "a thread of the engine or the GPU was lost, and nothing works without it";
            return Some(what.to_string());
        }
        let name = self.stuck.as_ref().filter(|_| self.still >= limit)?;
        let still = self.still.as_secs_f64();
        Some(format!(
            "nothing has moved for {still:.0} seconds in {name}"
        ))
    }

    /// The same as lines of a message to whoever watches.
    fn lines(&self) -> String {
        let well = if self.well { "WATCHDOG=1\n" } else { "" };
        format!(
            "{well}X_COUNT={}\nX_PHASE={}\nX_STEP={}",
            self.count,
            self.phase.name(),
            self.step
        )
    }

    /// A line for people. It changes with what is worked on, and not with
    /// every look.
    fn status(&self) -> String {
        if let Some(fault) = self.fault(5 * EVERY) {
            return fault;
        }
        let plural = |count| if count == 1 { "" } else { "s" };
        let step = self.step;
        match self.phase {
            Phase::Loading => "loading a model".to_string(),
            Phase::Idle => format!("idle, {step} request{} done", plural(step as usize)),
            _ => {
                let requests = self.requests;
                format!("at {requests} request{}, {step} done", plural(requests))
            }
        }
    }
}

/// The work of a program, and how it goes.
pub struct Watch {
    state: Mutex<State>,
    /// Work began or ended.
    changed: Condvar,
    notifier: OnceLock<Notifier>,
    /// Held from a look until the notifier has heard of it. Without that, an older look
    /// could be told after a newer one, and a program that is ready would say that it loads.
    telling: Mutex<()>,
}

impl Watch {
    const fn new() -> Watch {
        Watch {
            state: Mutex::new(State {
                works: Vec::new(),
                begun: 0,
                step: 0,
                count: 0,
                well: true,
                ready: false,
                limit: None,
            }),
            changed: Condvar::new(),
            notifier: OnceLock::new(),
            telling: Mutex::new(()),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn telling(&self) -> MutexGuard<'_, ()> {
        self.telling
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Notes a piece of work for as long as the result lives. The thread
    /// carries its pulse meanwhile.
    pub fn begin(&self, kind: Kind, name: String) -> Working<'_> {
        let pulse = Pulse::new();
        let mut state = self.state();
        state.begun += 1;
        let number = state.begun;
        state.works.push(Work {
            number,
            kind,
            name,
            pulse: Arc::clone(&pulse),
            last: None,
            well: None,
            still: Duration::ZERO,
        });
        drop(state);
        self.changed.notify_all();
        Working {
            watch: self,
            number,
            _carried: Pulse::carry(Some(pulse)),
        }
    }

    /// The work of this thread, for threads that it starts to help with it.
    /// Each of them is watched by itself.
    pub fn helper(&self) -> Helper<'_> {
        let same = Pulse::current().and_then(|pulse| {
            let state = self.state();
            let mut works = state.works.iter();
            let work = works.rfind(|work| Arc::ptr_eq(&work.pulse, &pulse))?;
            Some((work.kind, work.name.clone()))
        });
        Helper { watch: self, same }
    }

    /// Says that one more request is done.
    pub fn done(&self) {
        self.state().step += 1;
    }

    /// Says how many requests are done.
    pub fn has_done(&self, step: u64) {
        self.state().step = step;
    }

    /// Looks at all work, `passed` after the last look.
    fn look(&self, passed: Duration, broken: bool) -> Seen {
        let mut state = self.state();
        // What each waits for is asked before its count, which grows before a
        // wait ends.
        let waits: Vec<Waits> = state.works.iter().map(Work::waits).collect();
        let others = waits.iter().any(|waits| *waits != Waits::Turn);
        let (mut well, mut moved) = (!broken, 0);
        for (work, waits) in state.works.iter_mut().zip(waits) {
            let due = match waits {
                Waits::Nothing => true,
                Waits::Turn => !others,
                Waits::Client => false,
            };
            let beats = work.pulse.beats();
            work.still = match due && work.last == Some(beats) {
                true => work.still + passed,
                false => Duration::ZERO,
            };
            well &= !due || work.well != Some(beats);
            moved += beats - work.well.unwrap_or(0);
            work.last = Some(beats);
        }
        // Otherwise what moved counts once the rest has moved as well.
        if well {
            state.count += moved;
            for work in &mut state.works {
                work.well = work.last;
            }
        }
        state.well = well;
        state.seen(broken)
    }

    /// Looks after the program from now on, in a thread of its own. `end` is
    /// called when nothing moves for as long as `limit`.
    pub fn start(&'static self, limit: Option<Duration>, end: impl Fn() + Send + 'static) {
        if let Some(notifier) = Notifier::from_environment() {
            let _ = self.notifier.set(notifier);
        }
        let asked = notify::interval().map(|interval| interval / 4);
        let often = limit.map(|limit| limit / 4);
        let every = asked.into_iter().chain(often).fold(EVERY, Duration::min);
        let every = every.max(Duration::from_millis(10));
        let thread = std::thread::Builder::new().name("smallm-watch".to_string());
        if let Err(error) = thread.spawn(move || self.run(every, limit, end)) {
            eprintln!("smallm: warning: nobody looks after the program: {error}");
        }
    }

    fn run(&self, every: Duration, limit: Option<Duration>, end: impl Fn()) {
        self.state().limit = limit;
        let mut told = String::new();
        loop {
            self.rest(every);
            let telling = self.telling();
            let seen = self.look(every, pulse::is_broken());
            if let Some(notifier) = self.notifier.get() {
                let mut message = seen.lines();
                let status = seen.status();
                if status != told {
                    message = format!("{message}\nSTATUS={status}");
                    told = status;
                }
                if seen.well && !self.state().ready {
                    let longer = LONGER.as_micros();
                    message = format!("{message}\nEXTEND_TIMEOUT_USEC={longer}");
                }
                notifier.send(&message);
            }
            drop(telling);
            if let Some(fault) = limit.and_then(|limit| seen.fault(limit)) {
                eprintln!("smallm: {fault}");
                end();
            }
        }
    }

    /// Waits until the next look. That is when work begins, if there is none
    /// and nobody wants to hear so.
    fn rest(&self, every: Duration) {
        let mut state = self.state();
        while self.notifier.get().is_none() && state.works.is_empty() && !pulse::is_broken() {
            let changed = self.changed.wait(state);
            state = changed.unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        drop(state);
        std::thread::sleep(every);
    }

    /// Says that the program has loaded what it needs.
    pub fn ready(&self) {
        let _telling = self.telling();
        let seen = {
            let mut state = self.state();
            state.ready = true;
            state.seen(pulse::is_broken())
        };
        if let Some(notifier) = self.notifier.get() {
            notifier.send(&format!("READY=1\n{}", seen.lines()));
        }
    }

    /// Says that the program ends, as it was asked to.
    pub fn stopping(&self) {
        if let Some(notifier) = self.notifier.get() {
            notifier.send("STOPPING=1\nSTATUS=saving");
        }
    }

    /// What `/health` answers: a status, and how things are.
    pub fn health(&self) -> (u16, Json) {
        self.health_of(pulse::is_broken())
    }

    fn health_of(&self, broken: bool) -> (u16, Json) {
        let (seen, limit) = {
            let state = self.state();
            (state.seen(broken), state.limit.unwrap_or(STUCK))
        };
        let fault = seen.fault(limit);
        let word = if fault.is_some() { "stuck" } else { "ok" };
        let mut health = Json::object([
            ("status", Json::string(word)),
            ("phase", Json::string(seen.phase.name())),
            ("count", Json::Number(seen.count as f64)),
            ("step", Json::Number(seen.step as f64)),
            ("still", Json::Number(seen.still.as_secs_f64())),
        ]);
        let (Some(message), Json::Object(members)) = (fault, &mut health) else {
            return (200, health);
        };
        // The shape of an error of llama.cpp's server.
        let error = Json::object([
            ("code", Json::Number(503.0)),
            ("message", Json::string(&message)),
            ("type", Json::string("unavailable_error")),
        ]);
        members.push(("error".to_string(), error));
        (503, health)
    }

    /// What `/metrics` says of it, as Prometheus reads it.
    pub fn metrics(&self, out: &mut String) {
        let seen = self.state().seen(pulse::is_broken());
        for (name, value) in [
            ("progress_total", seen.count as f64),
            ("requests_processing", (seen.requests - seen.waiting) as f64),
            ("requests_waiting", seen.waiting as f64),
            ("still_seconds", seen.still.as_secs_f64()),
        ] {
            out.push_str(&format!("smallm_{name} {value}\n"));
        }
    }
}

/// A piece of work that is watched for as long as this lives.
pub struct Working<'w> {
    watch: &'w Watch,
    number: u64,
    _carried: Carried,
}

impl Working<'_> {
    /// Gives it the name of what comes next in it.
    pub fn goes_on_with(&self, name: String) {
        let mut state = self.watch.state();
        let mut works = state.works.iter_mut();
        if let Some(work) = works.find(|work| work.number == self.number) {
            work.name = name;
        }
    }
}

impl Drop for Working<'_> {
    fn drop(&mut self) {
        self.watch
            .state()
            .works
            .retain(|work| work.number != self.number);
        self.watch.changed.notify_all();
    }
}

/// Begins the same work in other threads.
pub struct Helper<'w> {
    watch: &'w Watch,
    /// What it is. `None` for work that nobody watches.
    same: Option<(Kind, String)>,
}

impl<'w> Helper<'w> {
    /// Notes what this thread does to help.
    pub fn begin(&self) -> Option<Working<'w>> {
        let (kind, name) = self.same.as_ref()?;
        Some(self.watch.begin(*kind, name.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECOND: Duration = Duration::from_secs(1);

    /// Moves the work of this thread by one.
    fn moves() {
        drop(pulse::wait());
    }

    #[test]
    fn all_is_well_while_nothing_is_asked() {
        let watch = Watch::new();
        for _ in 0..100 {
            let seen = watch.look(SECOND, false);
            assert!(seen.well);
            assert_eq!((seen.phase, seen.count, seen.requests), (Phase::Idle, 0, 0));
        }
        assert_eq!(watch.health_of(false).0, 200);
    }

    #[test]
    fn work_that_moves_is_told_from_work_that_hangs() {
        let watch = Watch::new();
        let work = watch.begin(Kind::Request, "request 1".to_string());
        // It has just begun.
        let mut seen = watch.look(SECOND, false);
        assert!(seen.well && seen.still.is_zero());
        assert_eq!(seen.phase, Phase::Prompt);
        for _ in 0..3 {
            moves();
            let next = watch.look(SECOND, false);
            assert!(next.well && next.count > seen.count, "{next:?}");
            seen = next;
        }
        pulse::has_written(1);
        for still in 1..=90 {
            let next = watch.look(SECOND, false);
            assert!(!next.well);
            assert_eq!((next.count, next.phase), (seen.count, Phase::Writing));
            assert_eq!(next.still, still * SECOND);
            assert_eq!(watch.health_of(false).0, if still < 60 { 200 } else { 503 });
        }
        let (_, health) = watch.health_of(false);
        let message = health.get("error").and_then(|error| error.get("message"));
        let expected = "nothing has moved for 90 seconds in request 1";
        assert_eq!(message.and_then(Json::as_str), Some(expected));
        // It was slow after all.
        moves();
        assert!(watch.look(SECOND, false).well);
        assert_eq!(watch.health_of(false).0, 200);
        drop(work);
        watch.done();
        let seen = watch.look(SECOND, false);
        assert_eq!((seen.phase, seen.step, seen.well), (Phase::Idle, 1, true));
    }

    #[test]
    fn one_that_hangs_does_not_hide_behind_others() {
        let watch = Watch::new();
        let _hangs = watch.begin(Kind::Request, "request 1".to_string());
        watch.look(SECOND, false);
        let _goes_on = watch.begin(Kind::Request, "request 2".to_string());
        watch.look(SECOND, false);
        let count = watch.look(SECOND, false).count;
        for still in 3..10 {
            moves();
            let seen = watch.look(SECOND, false);
            assert!(!seen.well);
            assert_eq!((seen.count, seen.still), (count, still * SECOND));
            assert_eq!(seen.stuck.as_deref(), Some("request 1"));
        }
    }

    #[test]
    fn slow_work_that_moves_in_turns_is_well() {
        let watch = Watch::new();
        let first = watch.begin(Kind::Request, "request 1".to_string());
        let second = Pulse::new();
        let (_first, _second) = (first, {
            let work = watch.begin(Kind::Request, "request 2".to_string());
            watch.state().works[1].pulse = Arc::clone(&second);
            work
        });
        let first = Arc::clone(&watch.state().works[0].pulse);
        watch.look(SECOND, false);
        let mut well = 0;
        for look in 0..20 {
            let one = if look % 2 == 0 { &first } else { &second };
            let _carried = Pulse::carry(Some(Arc::clone(one)));
            moves();
            let seen = watch.look(SECOND, false);
            well += u32::from(seen.well);
            assert!(seen.still <= SECOND);
        }
        assert_eq!(well, 10);
    }

    #[test]
    fn who_waits_for_a_turn_is_stuck_only_when_all_do() {
        let watch = Watch::new();
        let _waits = watch.begin(Kind::Request, "request 1".to_string());
        let _turn = pulse::wait();
        watch.look(SECOND, false);
        let other = watch.begin(Kind::Request, "request 2".to_string());
        for _ in 0..5 {
            moves();
            let seen = watch.look(SECOND, false);
            assert!(seen.well && seen.still.is_zero());
            assert_eq!((seen.requests, seen.waiting), (2, 1));
        }
        // Each waits for the other now.
        let turn = pulse::wait();
        for still in 1..5 {
            let seen = watch.look(SECOND, false);
            assert!(!seen.well);
            assert_eq!(seen.still, still * SECOND);
        }
        drop(turn);
        assert!(watch.look(SECOND, false).well);
        // One that waits for a client may let the others go on.
        let client = pulse::outside();
        for _ in 0..5 {
            let seen = watch.look(SECOND, false);
            assert!(seen.well && seen.still.is_zero());
            assert_eq!(seen.phase, Phase::Waiting);
        }
        drop(client);
        drop(other);
    }

    #[test]
    fn threads_that_help_are_watched_by_themselves() {
        let watch = Watch::new();
        // Nobody watches this.
        assert!(watch.helper().begin().is_none());
        let _work = watch.begin(Kind::Request, "request 1".to_string());
        let helper = watch.helper();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let _helps = helper.begin();
                assert_eq!(watch.look(SECOND, false).requests, 2);
                moves();
                watch.look(SECOND, false);
                let seen = watch.look(SECOND, false);
                assert_eq!(seen.stuck.as_deref(), Some("request 1"));
            });
        });
        assert_eq!(watch.look(SECOND, false).requests, 1);
    }

    #[test]
    fn what_is_lost_for_good_shows_at_once() {
        let watch = Watch::new();
        let seen = watch.look(SECOND, true);
        assert!(!seen.well);
        assert!(!seen.lines().contains("WATCHDOG"));
        let (status, health) = watch.health_of(true);
        assert_eq!(status, 503);
        assert_eq!(health.get("status").and_then(Json::as_str), Some("stuck"));
    }

    #[test]
    fn a_message_is_lines_that_systemd_reads() {
        let watch = Watch::new();
        watch.has_done(17);
        let work = watch.begin(Kind::Loading, "loading a model".to_string());
        let seen = watch.look(SECOND, false);
        assert_eq!(
            seen.lines(),
            "WATCHDOG=1\nX_COUNT=0\nX_PHASE=loading\nX_STEP=17"
        );
        assert_eq!(seen.status(), "loading a model");
        drop(work);
        assert_eq!(watch.look(SECOND, false).status(), "idle, 17 requests done");
        let _work = watch.begin(Kind::Request, "request 18".to_string());
        assert_eq!(watch.look(SECOND, false).status(), "at 1 request, 17 done");
        for _ in 0..6 {
            watch.look(SECOND, false);
        }
        let seen = watch.look(SECOND, false);
        assert_eq!(seen.lines(), "X_COUNT=0\nX_PHASE=prompt\nX_STEP=17");
        assert_eq!(
            seen.status(),
            "nothing has moved for 7 seconds in request 18"
        );
    }
}
