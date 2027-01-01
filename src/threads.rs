//! A thread pool for parallel loops.
//!
//! A forward pass runs a few hundred short parallel loops per token, so the
//! cost of starting one matters more than anything else here. Workers spin
//! for a moment after each loop, which lets the next one start within
//! nanoseconds, and go to sleep only when no work arrives.
//!
//! Work is handed out in chunks claimed from a shared counter. A fast core
//! simply claims more chunks than a slow one, which suits CPUs that mix
//! performance and efficiency cores.
//!
//! A pool never runs on more threads than there are cores for it. Cores may be
//! taken away while a program runs: a board switches some off to save power, or a
//! container gets fewer. Threads that share a core then wait for each other in
//! every loop, which is many times slower than having fewer threads. So the pool
//! looks now and then at the cores that its threads may use, and leaves out the
//! threads that are too many. [`limit`] does the same by hand, and
//! [`ThreadPool::share`] for one pool. How a loop is split does not follow from
//! that, so the results stay the same to the bit.

use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::pulse;

/// How long an idle worker spins before it goes to sleep.
const SPIN_TIME: Duration = Duration::from_micros(200);

/// Loops between two looks at the cores there are. A token of a small model takes
/// about as many.
const LOOK_EVERY: u32 = 256;

/// The value of [`Shared::change`] that ends the workers.
const STOP: usize = usize::MAX;

/// Threads that any loop may run on.
static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Has every loop of this process run on `threads` threads at most from now on, or
/// on as many as its pool has if that is zero.
///
/// It is for less heat, or for a supply that gets weak. Any thread may call it at
/// any time, and the loop that begins next follows it, in the middle of a token
/// too. What is computed stays the same to the bit.
pub fn limit(threads: usize) {
    let limit = if threads == 0 { usize::MAX } else { threads };
    LIMIT.store(limit, Ordering::Relaxed);
}

/// A loop body: called with a chunk index and the slot of the thread that
/// runs it.
type Body<'a> = dyn Fn(usize, usize) + Sync + 'a;

/// The loop body of the job in progress, with its lifetime erased.
#[derive(Clone, Copy)]
struct Job {
    body: *const Body<'static>,
    chunks: usize,
}

/// State shared between the pool and its workers.
struct Shared {
    /// The current job. Written by the caller before `epoch` advances and
    /// read by workers after they observe the new epoch.
    job: UnsafeCell<Job>,
    /// Advances by one for every job.
    epoch: AtomicUsize,
    /// The next chunk index to claim.
    next: AtomicUsize,
    /// Workers that have not finished the current job, or have not seen the
    /// current change.
    pending: AtomicUsize,
    /// Threads that take part in jobs, the caller among them. It only changes
    /// together with `change`.
    active: AtomicUsize,
    /// Advances by one when `active` changes, which every worker takes note of
    /// before the next job. [`STOP`] when the pool is dropped.
    change: AtomicUsize,
    /// Set when a worker panicked. The pool refuses further jobs.
    poisoned: AtomicBool,
}

// SAFETY: `job` is only written while no worker is running a job, and the
// pointer inside it is only dereferenced while the caller of `run` keeps the
// body alive. Everything else is atomic.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// A fixed set of threads that run loop chunks in parallel.
pub struct ThreadPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// Threads that its loops may run on, and whether those that read much of
    /// memory are to be split into small pieces.
    allowed: AtomicUsize,
    pieces: AtomicBool,
    /// Serializes `run`, so the pool can be shared between sessions.
    busy: Mutex<Crew>,
}

/// Who works, which only the thread that runs a loop knows.
struct Crew {
    /// Loops until the next look at the cores.
    until_look: u32,
    /// How many cores there were at the last one.
    cores: usize,
    /// Threads that take part, as the workers know it.
    active: usize,
}

impl ThreadPool {
    /// Creates a pool that runs loops on `threads` threads in total. The
    /// calling thread is one of them, so `threads - 1` workers are started.
    pub fn new(threads: usize) -> ThreadPool {
        fn idle(_: usize, _: usize) {}
        let idle: &'static Body<'static> = &idle;
        let shared = Arc::new(Shared {
            job: UnsafeCell::new(Job {
                body: idle,
                chunks: 0,
            }),
            epoch: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            pending: AtomicUsize::new(0),
            active: AtomicUsize::new(usize::MAX),
            change: AtomicUsize::new(0),
            poisoned: AtomicBool::new(false),
        });
        // One that the system refuses is the last, as the slots have no gaps.
        let workers: Vec<_> = (1..threads.max(1))
            .map_while(|index| {
                let shared = Arc::clone(&shared);
                thread::Builder::new()
                    .name(format!("smallm-{index}"))
                    .spawn(move || worker(&shared, index))
                    .ok()
            })
            .collect();
        let active = workers.len() + 1;
        ThreadPool {
            shared,
            workers,
            allowed: AtomicUsize::new(usize::MAX),
            pieces: AtomicBool::new(false),
            busy: Mutex::new(Crew {
                until_look: 0,
                cores: usize::MAX,
                active,
            }),
        }
    }

    /// Number of threads a loop runs on at most, counting the caller.
    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Has the loops of this pool run on `threads` threads at most from now on.
    /// The others sleep. With `pieces`, loops that read much of memory are to be
    /// split into small pieces, which those that run them have to see to
    /// ([`pieces`](Self::pieces)).
    pub fn share(&self, threads: usize, pieces: bool) {
        self.allowed.store(threads, Ordering::Relaxed);
        self.pieces.store(pieces, Ordering::Relaxed);
    }

    /// Whether loops that read much of memory are to be split into small
    /// pieces.
    pub fn pieces(&self) -> bool {
        self.pieces.load(Ordering::Relaxed)
    }

    /// The threads for the next loop.
    fn wanted(&self, crew: &mut Crew) -> usize {
        match crew.until_look {
            0 => {
                crew.until_look = LOOK_EVERY;
                crew.cores = cores_for(&self.workers).unwrap_or(usize::MAX);
            }
            _ => crew.until_look -= 1,
        }
        let limit = LIMIT.load(Ordering::Relaxed);
        let limit = limit.min(self.allowed.load(Ordering::Relaxed));
        self.threads().min(limit).min(crew.cores).max(1)
    }

    /// Has `active` threads take part from the next job on. Every worker takes
    /// note before this returns, so that those left out look at jobs no more.
    fn change(&self, crew: &mut Crew, active: usize) {
        let shared = &*self.shared;
        shared.active.store(active, Ordering::Relaxed);
        shared.pending.store(self.workers.len(), Ordering::Relaxed);
        shared.change.fetch_add(1, Ordering::Release);
        for worker in &self.workers {
            worker.thread().unpark();
        }
        shared.wait();
        crew.active = active;
    }

    /// Calls `body(i)` once for every `i` in `0..chunks`, spread over the
    /// pool, and returns when all calls have finished.
    pub fn run(&self, chunks: usize, body: &(dyn Fn(usize) + Sync)) {
        self.run_slotted(chunks, &|index, _slot| body(index));
    }

    /// Like [`run`](Self::run), and also passes the slot of the thread that
    /// makes each call: a number below [`threads`](Self::threads) that no
    /// two threads share. The caller's own thread is slot 0.
    pub fn run_slotted(&self, chunks: usize, body: &Body<'_>) {
        pulse::beat();
        if chunks <= 1 || self.workers.is_empty() {
            for index in 0..chunks {
                body(index, 0);
                pulse::beat_within();
            }
            return;
        }
        let mut crew = pulse::lock(&self.busy);
        let shared = &*self.shared;
        assert!(
            !shared.poisoned.load(Ordering::Relaxed),
            "a worker thread panicked"
        );
        let active = self.wanted(&mut crew);
        if active == 1 {
            for index in 0..chunks {
                body(index, 0);
                pulse::beat_within();
            }
            return;
        }
        if active != crew.active {
            self.change(&mut crew, active);
        }

        // SAFETY: no worker is inside a job: the previous `run` waited for
        // all of them. The lifetime of `body` is erased here and restored by
        // the wait below, which keeps this frame alive until every worker is
        // done with the pointer.
        unsafe {
            let body = std::mem::transmute::<&Body<'_>, *const Body<'static>>(body);
            *shared.job.get() = Job { body, chunks };
        }
        let workers = &self.workers[..active - 1];
        shared.next.store(0, Ordering::Relaxed);
        shared.pending.store(workers.len(), Ordering::Relaxed);
        shared.epoch.fetch_add(1, Ordering::Release);
        for worker in workers {
            worker.thread().unpark();
        }

        // Waits for the workers even if `body` panics on this thread.
        struct WaitForWorkers<'a>(&'a Shared);
        impl Drop for WaitForWorkers<'_> {
            fn drop(&mut self) {
                self.0.wait();
            }
        }
        let wait = WaitForWorkers(shared);
        claim_chunks(shared, chunks, body, 0);
        drop(wait);
        assert!(
            !shared.poisoned.load(Ordering::Relaxed),
            "a worker thread panicked"
        );
    }

    /// Splits `0..n` into ranges of about `grain` items and calls `body` on
    /// each range in parallel. Runs on the calling thread when one range
    /// covers everything.
    pub fn ranges(&self, n: usize, grain: usize, body: &(dyn Fn(Range<usize>) + Sync)) {
        let grain = grain.max(1);
        self.run(n.div_ceil(grain), &|index| {
            body(index * grain..((index + 1) * grain).min(n))
        });
    }

    /// Calls `each` in parallel with the pieces of `out`, `len` values long but for the
    /// last, and the number of each.
    pub fn fill<T: Send>(
        &self,
        out: &mut [T],
        len: usize,
        each: &(dyn Fn(usize, &mut [T]) + Sync),
    ) {
        let (total, len) = (out.len(), len.max(1));
        let at = SharedOut(out.as_mut_ptr());
        self.ranges(total, len, &|range: Range<usize>| {
            // SAFETY: the ranges are disjoint and lie inside `out`.
            let piece = unsafe { at.slice(range.start, range.len()) };
            each(range.start / len, piece);
        });
    }
}

/// Where the threads of a parallel loop write, each its own part.
pub(crate) struct SharedOut<T = f32>(pub *mut T);

// SAFETY: every unit of work writes a slice of its own.
unsafe impl<T: Send> Sync for SharedOut<T> {}

impl<T> SharedOut<T> {
    /// The `len` values from `start` on.
    ///
    /// # Safety
    ///
    /// The range must lie inside the output, and no other thread may use it
    /// at the same time.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice(&self, start: usize, len: usize) -> &mut [T] {
        // SAFETY: guaranteed by the caller.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

impl Shared {
    /// Waits until every worker that takes part is done.
    fn wait(&self) {
        let mut spins = 0u32;
        while self.pending.load(Ordering::Acquire) != 0 {
            spins += 1;
            if spins % 1024 == 0 {
                thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.change.store(STOP, Ordering::Release);
        for worker in self.workers.drain(..) {
            worker.thread().unpark();
            let _ = worker.join();
        }
    }
}

/// Claims chunks from the shared counter until none are left.
fn claim_chunks(shared: &Shared, chunks: usize, body: &Body<'_>, slot: usize) {
    loop {
        let index = shared.next.fetch_add(1, Ordering::Relaxed);
        if index >= chunks {
            break;
        }
        body(index, slot);
        // The thread that called is the one that carries a pulse.
        if slot == 0 {
            pulse::beat_within();
        }
    }
}

/// The loop of one worker thread: wait for a job, help with it, repeat.
fn worker(shared: &Shared, slot: usize) {
    let (mut seen, mut changes) = (0, 0);
    // Whether it takes part in jobs. If not, it sleeps until that changes.
    let mut active = true;
    loop {
        // Wait for the epoch to advance. Spin first, then sleep.
        let mut idle_since: Option<Instant> = None;
        let mut spins = 0u32;
        loop {
            let epoch = shared.epoch.load(Ordering::Acquire);
            if active && epoch != seen {
                seen = epoch;
                break;
            }
            let change = shared.change.load(Ordering::Acquire);
            if change != changes {
                if change == STOP {
                    return;
                }
                // Whoever made the change waits for this, so no job begins
                // meanwhile, and the last one is over.
                changes = change;
                active = slot < shared.active.load(Ordering::Relaxed);
                seen = shared.epoch.load(Ordering::Relaxed);
                shared.pending.fetch_sub(1, Ordering::Release);
                continue;
            }
            spins += 1;
            if spins % 64 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let now = Instant::now();
            match idle_since {
                None => idle_since = Some(now),
                // `unpark` before `park` makes `park` return at once, so a
                // job posted between the check above and here is not missed.
                Some(start) if now.duration_since(start) >= SPIN_TIME => thread::park(),
                Some(_) => {}
            }
        }

        // Marks this worker done with the job, also when the body panics.
        struct Finish<'a>(&'a Shared);
        impl Drop for Finish<'_> {
            fn drop(&mut self) {
                if thread::panicking() {
                    self.0.poisoned.store(true, Ordering::Relaxed);
                    pulse::breaks();
                }
                self.0.pending.fetch_sub(1, Ordering::Release);
            }
        }
        let finish = Finish(shared);
        // SAFETY: the epoch advanced, so `job` holds the current job, and the
        // caller of `run` keeps its body alive until `pending` reaches zero.
        let job = unsafe { *shared.job.get() };
        let body = unsafe { &*job.body };
        claim_chunks(shared, job.chunks, body, slot);
        drop(finish);
    }
}

/// A sensible default thread count for generating: one thread per
/// performance core.
///
/// Generation reads every weight once per token, so it waits on memory, and
/// slow cores only add threads that the fast ones then wait for. Matrix
/// kernels also gain nothing from two hardware threads sharing a core, so
/// logical CPUs are not counted twice.
pub fn default_threads() -> usize {
    let logical = logical_cpus();
    core_counts().map_or(logical, |cores| cores.fast.clamp(1, logical))
}

/// A sensible default thread count for reading prompts: one thread per
/// physical core, fast and slow alike.
///
/// A prompt is read in batches, where every weight serves many tokens, so
/// the work is arithmetic and every core adds to it. On an Intel Core
/// i7-14700K, 20 threads read a prompt 25 percent faster than its 8
/// performance cores alone. Hardware threads of a shared core made it
/// slower again.
pub fn default_batch_threads() -> usize {
    let logical = logical_cpus();
    core_counts().map_or(logical, |cores| cores.all.clamp(1, logical))
}

/// Threads for work beside the loops, such as making shaders: one for each CPU
/// that this process may use, but no more than `most`, nor than [`limit`] allows.
#[cfg_attr(
    any(target_os = "macos", target_env = "musl", not(any(unix, windows))),
    allow(dead_code)
)]
pub(crate) fn helpers(most: usize) -> usize {
    let allowed = LIMIT.load(Ordering::Relaxed);
    logical_cpus().min(most).min(allowed).max(1)
}

fn logical_cpus() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Physical cores: the fast ones, and all of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cores {
    fast: usize,
    all: usize,
}

/// Counts the cores in the fast group of a CPU, given one speed rating per
/// core. `None` when the ratings do not show two groups.
///
/// The CPU counts as mixed when its slowest core rates under 85 percent of
/// its fastest. Smaller gaps are the per-core turbo limits of an ordinary
/// CPU. The fast group is every core rated above the midpoint.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "android", test)),
    allow(dead_code)
)]
fn fast_cores(ratings: &[u64]) -> Option<usize> {
    let fastest = *ratings.iter().max()?;
    let slowest = *ratings.iter().min()?;
    if slowest == 0 || slowest.saturating_mul(100) >= fastest.saturating_mul(85) {
        return None;
    }
    let midpoint = slowest + (fastest - slowest) / 2;
    Some(ratings.iter().filter(|&&rating| rating > midpoint).count())
}

/// One logical CPU as the Linux kernel describes it in sysfs.
#[derive(Clone, Debug, Default)]
#[cfg_attr(
    not(any(target_os = "linux", target_os = "android", test)),
    allow(dead_code)
)]
struct LogicalCpu {
    /// The N of `cpuN`.
    id: usize,
    /// The logical CPUs that share this CPU's physical core, this one
    /// included: `topology/core_cpus_list`, or `thread_siblings_list` on
    /// older kernels. Empty when the kernel gives neither.
    siblings: Vec<usize>,
    /// Package, cluster and core ids, for kernels without a sibling list.
    package: String,
    cluster: String,
    core: String,
    /// `cpu_capacity`, which ARM kernels report. Zero when absent.
    capacity: u64,
    /// `cpufreq/cpuinfo_max_freq`. Zero when absent.
    max_freq: u64,
}

/// Counts physical cores among the logical CPUs a process may run on.
///
/// A physical core is named by the CPUs that share it, from the sibling
/// list, so that it is told apart from cores in other clusters. Core ids
/// alone are not enough: on some ARM boards each cluster numbers its cores
/// from zero again (the Allwinner A733's two A76 cores are cores 0 and 1 of
/// cluster 1), and those cores would be taken for hardware threads of the
/// first cluster's. Package, cluster and core id together serve when the
/// kernel gives no sibling list.
///
/// `allowed` is the process's CPU affinity. CPUs outside it are not
/// counted, so that a program confined to one cluster (`taskset -c 0-5`)
/// sizes its threads for that cluster. Each core is rated by its capacity,
/// or else by its top frequency, which tells the core types of an x86 CPU
/// apart.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "android", test)),
    allow(dead_code)
)]
fn count_cores(cpus: &[LogicalCpu], allowed: Option<&[usize]>) -> Option<Cores> {
    use std::collections::HashMap;

    // Capacity and top frequency of each physical core, by its name.
    let mut cores: HashMap<String, (u64, u64)> = HashMap::new();
    for cpu in cpus {
        if allowed.is_some_and(|allowed| !allowed.contains(&cpu.id)) {
            continue;
        }
        let name = match cpu.siblings.iter().min() {
            Some(first) => format!("cpu {first}"),
            None => format!("{} {} {}", cpu.package, cpu.cluster, cpu.core),
        };
        let rating = cores.entry(name).or_default();
        rating.0 = rating.0.max(cpu.capacity);
        rating.1 = rating.1.max(cpu.max_freq);
    }
    if cores.is_empty() {
        return None;
    }
    let capacities: Vec<u64> = cores.values().map(|rating| rating.0).collect();
    let frequencies: Vec<u64> = cores.values().map(|rating| rating.1).collect();
    let fast = fast_cores(&capacities)
        .or_else(|| fast_cores(&frequencies))
        .unwrap_or(cores.len());
    Some(Cores {
        fast,
        all: cores.len(),
    })
}

/// Parses a kernel CPU list such as `0-5,8,10-11`. `None` when the text is
/// not one.
#[cfg_attr(
    not(any(target_os = "linux", target_os = "android", test)),
    allow(dead_code)
)]
fn parse_cpu_list(text: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',').filter(|part| !part.is_empty()) {
        match part.split_once('-') {
            Some((first, last)) => {
                let (first, last): (usize, usize) = (first.parse().ok()?, last.parse().ok()?);
                // A bound keeps a malformed range from allocating without end.
                if last < first || last - first > 1 << 16 {
                    return None;
                }
                cpus.extend(first..=last);
            }
            None => cpus.push(part.parse().ok()?),
        }
    }
    Some(cpus)
}

/// A bit for each CPU. The kernel reads it as words of the C `unsigned long`,
/// which is `usize` on every Linux target. 1024 CPUs is the C library's size.
#[cfg(any(target_os = "linux", target_os = "android"))]
type CpuMask = [usize; 1024 / WORD];

#[cfg(any(target_os = "linux", target_os = "android"))]
const WORD: usize = usize::BITS as usize;

/// How many CPUs there are for this thread and `workers` together. One that is
/// switched off does not count, nor one that they were all kept from. `None` if
/// the system does not say.
///
/// All of the threads are asked, since a program may keep the one that calls on a
/// CPU of its own and leave the rest to the others.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn cores_for(workers: &[JoinHandle<()>]) -> Option<usize> {
    use std::os::unix::thread::{JoinHandleExt, RawPthread};
    unsafe extern "C" {
        fn sched_getaffinity(pid: i32, size: usize, mask: *mut usize) -> i32;
        #[cfg(target_os = "linux")]
        fn pthread_getaffinity_np(thread: RawPthread, size: usize, mask: *mut usize) -> i32;
        // The other one is new there.
        #[cfg(target_os = "android")]
        fn pthread_gettid_np(thread: RawPthread) -> i32;
    }
    let (mut all, mut mask) = (CpuMask::default(), CpuMask::default());
    let size = std::mem::size_of::<CpuMask>();
    let mut add = |ask: &dyn Fn(*mut usize) -> i32| {
        mask.fill(0);
        let failed = ask(mask.as_mut_ptr()) < 0;
        all.iter_mut().zip(&mask).for_each(|(all, one)| *all |= one);
        !failed
    };
    // SAFETY: the mask is a writable buffer of the size given, and process id 0
    // names the calling thread.
    let mut known = add(&|mask| unsafe { sched_getaffinity(0, size, mask) });
    for worker in workers {
        let thread = worker.as_pthread_t();
        // SAFETY: the same, and a thread that was not joined yet has its handle.
        #[cfg(target_os = "linux")]
        let ask = |mask| -unsafe { pthread_getaffinity_np(thread, size, mask) };
        #[cfg(target_os = "android")]
        let ask = |mask| unsafe { sched_getaffinity(pthread_gettid_np(thread), size, mask) };
        known &= add(&ask);
    }
    let cores = all.iter().map(|word| word.count_ones() as usize).sum();
    (known && cores > 0).then_some(cores)
}

/// Other systems are not asked.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn cores_for(_workers: &[JoinHandle<()>]) -> Option<usize> {
    None
}

/// Keeps this thread, and the threads it starts from now on, on the CPUs in
/// `list`, written as the kernel writes CPU lists: `6-7` or `0,2,4-5`. Call
/// it before a session is made, and the default thread counts follow those
/// CPUs. On a board with fast and slow clusters, this picks one.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn run_on_cpus(list: &str) -> crate::Result<()> {
    let mut mask = CpuMask::default();
    let cpus = parse_cpu_list(list)
        .filter(|cpus| !cpus.is_empty())
        .ok_or_else(|| {
            crate::Error::invalid(format!(
                "'{list}' is not a list of CPUs, such as 6-7 or 0,2,4-5"
            ))
        })?;
    for cpu in cpus {
        let word = mask.get_mut(cpu / WORD).ok_or_else(|| {
            crate::Error::invalid(format!("CPU {cpu} is beyond the 1024 that can be chosen"))
        })?;
        *word |= 1 << (cpu % WORD);
    }
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const usize) -> i32;
    }
    // SAFETY: the mask is a readable buffer of the size given, and process
    // id 0 names the calling thread.
    if unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

/// Choosing CPUs needs an affinity call that only Linux and Android have.
/// macOS has none, and Windows is not supported yet.
#[cfg(not(any(target_os = "linux", target_os = "android")))]
pub fn run_on_cpus(_list: &str) -> crate::Result<()> {
    Err(crate::Error::invalid(
        "choosing CPUs works on Linux and Android only",
    ))
}

/// Counts cores from the kernel's CPU topology, among the CPUs this process
/// may run on.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn core_counts() -> Option<Cores> {
    use std::fs;

    let mut cpus = Vec::new();
    for entry in fs::read_dir("/sys/devices/system/cpu").ok()? {
        let path = entry.ok()?.path();
        let name = path.file_name()?.to_str()?;
        let Some(id) = name
            .strip_prefix("cpu")
            .and_then(|rest| rest.parse::<usize>().ok())
        else {
            continue;
        };
        let read = |file: &str| {
            fs::read_to_string(path.join(file))
                .ok()
                .map(|text| text.trim().to_string())
        };
        // A CPU that is offline has no topology directory.
        let (Some(package), Some(core)) = (
            read("topology/physical_package_id"),
            read("topology/core_id"),
        ) else {
            continue;
        };
        let number = |file: &str| read(file).and_then(|text| text.parse().ok()).unwrap_or(0);
        let siblings = read("topology/core_cpus_list")
            .or_else(|| read("topology/thread_siblings_list"))
            .and_then(|text| parse_cpu_list(&text))
            .unwrap_or_default();
        cpus.push(LogicalCpu {
            id,
            siblings,
            package,
            cluster: read("topology/cluster_id").unwrap_or_default(),
            core,
            capacity: number("cpu_capacity"),
            max_freq: number("cpufreq/cpuinfo_max_freq"),
        });
    }
    // The CPUs this process may run on, from its affinity mask.
    let allowed = fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
                .and_then(parse_cpu_list)
        });
    count_cores(&cpus, allowed.as_deref())
}

/// Counts performance cores on Apple silicon, and all physical cores.
#[cfg(target_os = "macos")]
fn core_counts() -> Option<Cores> {
    use std::ffi::{CStr, c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
    }
    let read = |name: &CStr| {
        let mut value: c_int = 0;
        let mut size = std::mem::size_of::<c_int>();
        // SAFETY: `value` and `size` describe a writable integer, and the
        // name is a NUL-terminated string.
        let status = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&raw mut value).cast(),
                &raw mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        (status == 0 && value > 0).then_some(value as usize)
    };
    let all = read(c"hw.physicalcpu")?;
    // Intel Macs have one kind of core and no performance levels.
    let fast = read(c"hw.perflevel0.physicalcpu").unwrap_or(all);
    Some(Cores { fast, all })
}

/// Counts the physical cores, and those in the highest efficiency class,
/// which is how Windows names the fastest core type.
#[cfg(windows)]
fn core_counts() -> Option<Cores> {
    /// Asks for one record per physical core.
    const RELATION_PROCESSOR_CORE: u32 = 0;
    /// Byte offsets inside a record: its size, and the class of its core.
    const SIZE_AT: usize = 4;
    const CLASS_AT: usize = 9;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship: u32,
            buffer: *mut u64,
            length: *mut u32,
        ) -> i32;
    }

    // The first call fails on purpose and reports the size the records need.
    let mut length = 0u32;
    // SAFETY: a null buffer of length zero is the documented size query.
    unsafe {
        GetLogicalProcessorInformationEx(
            RELATION_PROCESSOR_CORE,
            std::ptr::null_mut(),
            &raw mut length,
        )
    };
    if length == 0 {
        return None;
    }
    // 64-bit words keep the records aligned the way the system writes them.
    let mut words = vec![0u64; (length as usize).div_ceil(8)];
    // SAFETY: the buffer holds at least `length` writable bytes.
    let filled = unsafe {
        GetLogicalProcessorInformationEx(
            RELATION_PROCESSOR_CORE,
            words.as_mut_ptr(),
            &raw mut length,
        )
    };
    if filled == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_ne_bytes()).collect();
    let bytes = bytes.get(..length as usize)?;

    // Records vary in size and each one says how long it is.
    let mut classes = Vec::new();
    let mut offset = 0;
    while let Some(record) = bytes.get(offset..).filter(|rest| rest.len() > CLASS_AT) {
        let size = u32::from_ne_bytes(record[SIZE_AT..SIZE_AT + 4].try_into().ok()?) as usize;
        if size <= CLASS_AT {
            break;
        }
        classes.push(record[CLASS_AT]);
        offset += size;
    }
    let fastest = *classes.iter().max()?;
    Some(Cores {
        fast: classes.iter().filter(|&&class| class == fastest).count(),
        all: classes.len(),
    })
}

/// Elsewhere the system is asked where it counts cores, and the CPU how many
/// hardware threads share one where it does not. Fast and slow cores are not
/// told apart.
#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    windows
)))]
fn core_counts() -> Option<Cores> {
    let logical = logical_cpus();
    let shared = || logical.div_ceil(threads_per_core());
    let physical = counted_by_system().unwrap_or_else(shared);
    Some(Cores {
        fast: physical,
        all: physical,
    })
}

/// FreeBSD counts the cores that are running.
#[cfg(target_os = "freebsd")]
fn counted_by_system() -> Option<usize> {
    use std::ffi::{c_char, c_int, c_void};
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *const c_void,
            new_len: usize,
        ) -> c_int;
    }
    let (mut cores, mut len) = (0 as c_int, size_of::<c_int>());
    // SAFETY: the name ends in a zero, and the value is an `int`, which
    // `len` says there is room for.
    let status = unsafe {
        sysctlbyname(
            c"kern.smp.cores".as_ptr(),
            (&raw mut cores).cast(),
            &mut len,
            std::ptr::null(),
            0,
        )
    };
    (status == 0 && cores > 0).then_some(cores as usize)
}

/// OpenBSD leaves the second hardware thread of a core switched off, unless
/// `hw.smt` is set. Then what is running are cores.
#[cfg(target_os = "openbsd")]
fn counted_by_system() -> Option<usize> {
    use std::ffi::{c_int, c_uint, c_void};
    unsafe extern "C" {
        fn sysctl(
            name: *const c_int,
            name_len: c_uint,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
    }
    const CTL_HW: c_int = 6;
    const HW_SMT: c_int = 24;
    let (mut smt, mut len) = (0 as c_int, size_of::<c_int>());
    // SAFETY: a name of two parts, and an `int`, which `len` says there is
    // room for.
    let status = unsafe {
        sysctl(
            [CTL_HW, HW_SMT].as_ptr(),
            2,
            (&raw mut smt).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (status == 0 && smt == 0).then(logical_cpus)
}

/// The others are not asked.
#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    windows
)))]
fn counted_by_system() -> Option<usize> {
    None
}

/// The hardware threads that share a core, as an x86 CPU describes itself.
/// The other kinds that these systems run on have one, but for some POWER
/// and SPARC machines, whose threads are then all used.
#[cfg_attr(
    any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        windows
    ),
    allow(dead_code)
)]
fn threads_per_core() -> usize {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{__cpuid, __cpuid_count};
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{__cpuid, __cpuid_count};

    // The question that lists the levels of a CPU, whose first is a core's
    // threads (kind 1), and AMD's own from before it had that one.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[allow(unused_unsafe)] // Not unsafe any more in newer Rust.
    // SAFETY: every x86 CPU this runs on answers `cpuid`, and the first
    // answers say which others there are.
    unsafe {
        const LEVELS: u32 = 0xb;
        const AMD_CORE: u32 = 0x8000_001e;
        if __cpuid(0).eax >= LEVELS {
            let level = __cpuid_count(LEVELS, 0);
            let (kind, threads) = (level.ecx >> 8 & 0xff, level.ebx & 0xffff);
            if kind == 1 && threads > 0 {
                return threads as usize;
            }
        }
        if __cpuid(0x8000_0000).eax >= AMD_CORE {
            return (__cpuid(AMD_CORE).ebx >> 8 & 0xff) as usize + 1;
        }
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn every_chunk_runs_exactly_once() {
        let pool = ThreadPool::new(4);
        assert_eq!(pool.threads(), 4);
        for chunks in [0, 1, 2, 3, 17, 1000] {
            let counts: Vec<AtomicUsize> = (0..chunks).map(|_| AtomicUsize::new(0)).collect();
            pool.run(chunks, &|index| {
                counts[index].fetch_add(1, Ordering::Relaxed);
            });
            assert!(
                counts
                    .iter()
                    .all(|count| count.load(Ordering::Relaxed) == 1),
                "{chunks} chunks"
            );
        }
    }

    #[test]
    fn a_core_has_a_few_threads() {
        assert!((1..=8).contains(&threads_per_core()));
    }

    #[test]
    fn ranges_cover_everything_without_overlap() {
        let pool = ThreadPool::new(3);
        for (n, grain) in [
            (0, 4),
            (1, 4),
            (10, 3),
            (64, 64),
            (65, 64),
            (1000, 7),
            (5, 0),
        ] {
            let sum = AtomicU64::new(0);
            let calls = AtomicUsize::new(0);
            pool.ranges(n, grain, &|range| {
                calls.fetch_add(1, Ordering::Relaxed);
                sum.fetch_add(range.map(|i| i as u64).sum(), Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), (0..n as u64).sum::<u64>());
            assert_eq!(calls.load(Ordering::Relaxed), n.div_ceil(grain.max(1)));
        }
    }

    #[test]
    fn a_single_thread_pool_runs_inline() {
        let pool = ThreadPool::new(1);
        let caller = thread::current().id();
        pool.run(8, &|_| assert_eq!(thread::current().id(), caller));
        let pool = ThreadPool::new(0);
        assert_eq!(pool.threads(), 1);
    }

    #[test]
    fn many_short_jobs_and_sleeping_workers_stay_correct() {
        let pool = ThreadPool::new(4);
        let total = AtomicU64::new(0);
        for round in 0..20_000u64 {
            pool.run(4, &|index| {
                total.fetch_add(round + index as u64, Ordering::Relaxed);
            });
            // Let the workers fall asleep now and then.
            if round % 5_000 == 0 {
                thread::sleep(Duration::from_millis(2));
            }
        }
        let expected: u64 = (0..20_000u64).map(|round| 4 * round + 6).sum();
        assert_eq!(total.load(Ordering::Relaxed), expected);
    }

    #[test]
    fn a_pool_can_be_shared_between_threads() {
        let pool = Arc::new(ThreadPool::new(3));
        let total = Arc::new(AtomicU64::new(0));
        let callers: Vec<_> = (0..4)
            .map(|_| {
                let (pool, total) = (Arc::clone(&pool), Arc::clone(&total));
                thread::spawn(move || {
                    for _ in 0..500 {
                        pool.run(6, &|index| {
                            total.fetch_add(index as u64, Ordering::Relaxed);
                        });
                    }
                })
            })
            .collect();
        for caller in callers {
            caller.join().unwrap();
        }
        assert_eq!(total.load(Ordering::Relaxed), 4 * 500 * 15);
    }

    /// How many threads of `pool` a loop gets that waits for `wanted` of them to
    /// come, as long as `patience` lasts. One that comes later finds no work left
    /// on a busy machine, so the last one that came tells how many there are.
    fn come(pool: &ThreadPool, wanted: usize, patience: Duration) -> usize {
        let here = AtomicUsize::new(0);
        let slots: Vec<AtomicBool> = (0..pool.threads())
            .map(|_| AtomicBool::new(false))
            .collect();
        pool.run_slotted(wanted, &|_, slot| {
            slots[slot].store(true, Ordering::Relaxed);
            here.fetch_add(1, Ordering::Relaxed);
            let began = Instant::now();
            while here.load(Ordering::Relaxed) < wanted && began.elapsed() < patience {
                thread::yield_now();
            }
        });
        let used = |slot: &AtomicBool| slot.load(Ordering::Relaxed);
        let last = slots.iter().rposition(used).map_or(0, |slot| slot + 1);
        // When they all come, the slots have no gaps.
        assert!(patience == SHORT || slots[..last].iter().all(used));
        last
    }

    /// Long enough for threads that come, on a busy machine too, and for those
    /// that do not.
    const LONG: Duration = Duration::from_secs(20);
    const SHORT: Duration = Duration::from_millis(5);

    /// Held by the tests that count threads, as the limit is for all of them.
    static COUNTING: Mutex<()> = Mutex::new(());

    #[test]
    fn fewer_threads_take_part_when_a_limit_says_so() {
        let _alone = COUNTING.lock().unwrap_or_else(|e| e.into_inner());
        let pool = ThreadPool::new(4);
        // The machine may have fewer cores than that.
        let all = cores_for(&pool.workers).map_or(4, |cores| cores.min(4));
        for limit in [3, 1, 2, 0, 1, 4, 100, 2, 3] {
            super::limit(limit);
            let wanted = if limit == 0 { all } else { limit.min(all) };
            assert_eq!(come(&pool, wanted, LONG), wanted, "limit {limit}");
            assert!(come(&pool, wanted + 1, SHORT) <= wanted, "limit {limit}");
            // Loops go on as before.
            let sum = AtomicUsize::new(0);
            for _ in 0..300 {
                pool.run(9, &|index| {
                    sum.fetch_add(index, Ordering::Relaxed);
                });
            }
            assert_eq!(sum.load(Ordering::Relaxed), 300 * 36);
            assert_eq!(pool.threads(), 4);
        }
        // Workers that were left out end with the pool.
        super::limit(2);
        pool.run(8, &|_| {});
        drop(pool);
        super::limit(0);
    }

    #[test]
    fn a_pool_may_have_a_limit_of_its_own() {
        let _alone = COUNTING.lock().unwrap_or_else(|e| e.into_inner());
        let (pool, other) = (ThreadPool::new(3), ThreadPool::new(3));
        let all = cores_for(&pool.workers).map_or(3, |cores| cores.min(3));
        for allowed in [2, 1, 3, 0, 2, usize::MAX] {
            pool.share(allowed, false);
            let wanted = allowed.clamp(1, all);
            assert_eq!(come(&pool, wanted, LONG), wanted, "{allowed} allowed");
            assert!(come(&pool, wanted + 1, SHORT) <= wanted);
            assert_eq!(come(&other, all, LONG), all);
        }
        // The smaller limit counts.
        pool.share(2, false);
        super::limit(1);
        assert_eq!(come(&pool, 2, SHORT), 1);
        super::limit(0);
    }

    #[test]
    fn limits_that_change_all_the_time_lose_no_loop() {
        let _alone = COUNTING.lock().unwrap_or_else(|e| e.into_inner());
        let pool = &ThreadPool::new(4);
        let (done, total) = (&AtomicBool::new(false), &AtomicU64::new(0));
        thread::scope(|scope| {
            scope.spawn(|| {
                for threads in (0..5).cycle() {
                    limit(threads);
                    thread::yield_now();
                    if done.load(Ordering::Relaxed) {
                        break;
                    }
                }
            });
            for round in 0..2_000u64 {
                pool.run(5, &|index| {
                    total.fetch_add(round + index as u64, Ordering::Relaxed);
                });
                // Those that are left out fall asleep now and then.
                if round % 400 == 0 {
                    thread::sleep(Duration::from_millis(2));
                }
            }
            done.store(true, Ordering::Relaxed);
        });
        limit(0);
        let expected: u64 = (0..2_000u64).map(|round| 5 * round + 10).sum();
        assert_eq!(total.load(Ordering::Relaxed), expected);
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn a_pool_has_no_more_threads_than_cores() {
        let _alone = COUNTING.lock().unwrap_or_else(|e| e.into_inner());
        // Two of the CPUs that there are, which are not always the first ones.
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let mut lines = status.lines();
        let list = lines.find_map(|line| line.strip_prefix("Cpus_allowed_list:"));
        let cpus = parse_cpu_list(list.unwrap()).unwrap();
        let [first, second, ..] = cpus[..] else {
            return;
        };
        thread::spawn(move || {
            let free = ThreadPool::new(4);
            run_on_cpus(&format!("{first},{second}")).unwrap();
            // The threads that it starts from now on stay there as well.
            let held = ThreadPool::new(4);
            assert_eq!(cores_for(&held.workers), Some(2));
            assert_eq!(come(&held, 2, LONG), 2);
            assert!(come(&held, 4, SHORT) <= 2);
            // The workers of the other pool may still go everywhere.
            assert_eq!(cores_for(&free.workers), Some(cpus.len()));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn the_body_may_borrow_from_the_caller() {
        let pool = ThreadPool::new(4);
        let input: Vec<u64> = (0..10_000).collect();
        let mut output = vec![0u64; input.len()];
        let out = output.as_mut_ptr() as usize;
        pool.ranges(input.len(), 100, &|range| {
            for i in range {
                // SAFETY: ranges do not overlap, so each element is written
                // by one thread.
                unsafe { *(out as *mut u64).add(i) = input[i] * 2 };
            }
        });
        assert!(
            output
                .iter()
                .enumerate()
                .all(|(i, value)| *value == 2 * i as u64)
        );
    }

    #[test]
    fn slots_are_unique_per_thread() {
        let pool = ThreadPool::new(4);
        let owners: Vec<Mutex<Option<thread::ThreadId>>> =
            (0..4).map(|_| Mutex::new(None)).collect();
        for _ in 0..200 {
            pool.run_slotted(64, &|_, slot| {
                let mut owner = owners[slot].lock().unwrap();
                let me = thread::current().id();
                assert_eq!(*owner.get_or_insert(me), me, "slot {slot} is shared");
            });
        }
        // Slot 0 is the caller's. The workers can take every chunk before
        // the caller gets to one, so the slot may also have gone unused.
        let first = *owners[0].lock().unwrap();
        assert!(first.is_none() || first == Some(thread::current().id()));
    }

    #[test]
    fn fast_cores_are_told_from_slow_ones() {
        // An Intel CPU with 8 fast and 12 slow cores, by top frequency.
        let mut intel = vec![5_600_000; 2];
        intel.extend([5_500_000; 6]);
        intel.extend([4_300_000; 12]);
        assert_eq!(fast_cores(&intel), Some(8));
        // An ARM board with 4 big and 4 little cores, by capacity.
        assert_eq!(
            fast_cores(&[1024, 1024, 1024, 1024, 414, 414, 414, 414]),
            Some(4)
        );
        // Three kinds of core: the middle kind counts as fast.
        assert_eq!(
            fast_cores(&[1024, 870, 870, 870, 870, 350, 350, 350]),
            Some(5)
        );
        // Equal cores, and cores that differ only by their turbo limits.
        assert_eq!(fast_cores(&[1024; 8]), None);
        assert_eq!(
            fast_cores(&[5_900_000, 5_750_000, 5_600_000, 5_450_000]),
            None
        );
        // No ratings, or a core without one.
        assert_eq!(fast_cores(&[]), None);
        assert_eq!(fast_cores(&[0, 0, 0, 0]), None);
        assert_eq!(fast_cores(&[5_500_000, 0]), None);
    }

    /// A logical CPU of a test topology.
    fn cpu(id: usize, siblings: &[usize], cluster: &str, core: &str, capacity: u64) -> LogicalCpu {
        LogicalCpu {
            id,
            siblings: siblings.to_vec(),
            package: "0".into(),
            cluster: cluster.into(),
            core: core.into(),
            capacity,
            max_freq: 0,
        }
    }

    #[test]
    fn clusters_that_number_their_cores_from_zero_are_told_apart() {
        // The Allwinner A733: six A55s are cores 0 to 5 of cluster 0, and
        // two A76s are cores 0 and 1 of cluster 1.
        let mut a733: Vec<LogicalCpu> = (0..6)
            .map(|i| cpu(i, &[i], "0", &i.to_string(), 446))
            .collect();
        a733.push(cpu(6, &[6], "1", "0", 1024));
        a733.push(cpu(7, &[7], "1", "1", 1024));
        assert_eq!(count_cores(&a733, None), Some(Cores { fast: 2, all: 8 }));
        // Without sibling lists, the cluster id tells them apart.
        let mut old_kernel = a733.clone();
        old_kernel.iter_mut().for_each(|cpu| cpu.siblings.clear());
        assert_eq!(
            count_cores(&old_kernel, None),
            Some(Cores { fast: 2, all: 8 })
        );
        // Confined to the A55s, a process sees six equal cores.
        let little = [0, 1, 2, 3, 4, 5];
        assert_eq!(
            count_cores(&a733, Some(&little)),
            Some(Cores { fast: 6, all: 6 })
        );
        assert_eq!(
            count_cores(&a733, Some(&[6, 7])),
            Some(Cores { fast: 2, all: 2 })
        );
        assert_eq!(count_cores(&a733, Some(&[])), None);
    }

    #[test]
    fn hardware_threads_of_one_core_count_once() {
        // Two cores with two hardware threads each, numbered as Intel does:
        // CPUs 0 and 2 share core 0, CPUs 1 and 3 share core 1.
        let cpus = [
            cpu(0, &[0, 2], "", "0", 0),
            cpu(1, &[1, 3], "", "1", 0),
            cpu(2, &[0, 2], "", "0", 0),
            cpu(3, &[1, 3], "", "1", 0),
        ];
        assert_eq!(count_cores(&cpus, None), Some(Cores { fast: 2, all: 2 }));
        // One thread of a core is enough for the core to count.
        assert_eq!(
            count_cores(&cpus, Some(&[2, 3])),
            Some(Cores { fast: 2, all: 2 })
        );
    }

    #[test]
    fn cpu_lists_parse() {
        assert_eq!(
            parse_cpu_list("0-5,8,10-11\n"),
            Some(vec![0, 1, 2, 3, 4, 5, 8, 10, 11])
        );
        assert_eq!(parse_cpu_list("7"), Some(vec![7]));
        assert_eq!(parse_cpu_list(""), Some(vec![]));
        assert_eq!(parse_cpu_list("3-1"), None);
        assert_eq!(parse_cpu_list("a"), None);
        assert_eq!(parse_cpu_list("0-999999999"), None);
    }

    #[test]
    fn default_thread_count_is_usable() {
        let threads = default_threads();
        assert!(threads >= 1);
        assert!(
            threads
                <= thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
        );
    }
}
