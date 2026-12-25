//! Opt-in `LARP_SUBMIT_AHEAD=1`: offloads the title's queue submissions and
//! subsequent queue `Signal`/`Wait` calls onto a dedicated layer thread
//! (`larp-submit-ahead`), preserving strict call order while letting the
//! title's `ExecuteCommandLists` return as soon as host-side command lists are
//! detached.
//!
//! Ported from `RicerBoy/DropItLikeItsHot` (`1.3 RC4`, GPL-3.0-or-later).
//!
//! What runs where:
//! - On the title's thread, at `ExecuteCommandLists`: what touches the title's
//!   lists (`crate::list::detach`, `detach_parts` from the first list cut at a
//!   memory-value wait, and frame-generation's note of an upscaler dispatch).
//!   The title may reset its lists immediately once the call returns.
//! - On `larp-submit-ahead`, in the order of the title's calls across all
//!   queues: submission preparation and host `ExecuteCommandLists`
//!   (`crate::queue::Ahead::run`), plus any queue `Signal` or `Wait` made while
//!   queued calls are still pending.
//!
//! Drain points ([`drain`]) where the title thread waits until every call
//! queued so far has executed: `PresentX`, final queue `Release`, queue
//! `Suspend`, blocking `SetEventOnCompletion` with no event handle, and a
//! null-queue `ExecuteCommandLists`. Fences still signal when their flights
//! land after the worker submits them, so title fence waits remain ordered.
//!
//! Disabled automatically when `LARP_GPU_TIMING` is enabled (no late flights).
//! Logs a periodic summary line alongside the frame line ([`line`]).

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
#[cfg(feature = "perf-instrumentation")]
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Condvar, Mutex, OnceLock};
#[cfg(feature = "perf-instrumentation")]
use std::time::Instant;

/// Maximum queued calls before the title thread waits for room (counted).
const MOST_QUEUED: usize = 64;

/// Whether an opt-in switch value enables the feature (`1`, `on`, `true`).
fn opted_value(v: &str) -> bool {
    let v = v.trim();
    v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
}

/// Whether `LARP_SUBMIT_AHEAD=1` is active (opt-in, default off).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !std::env::var("LARP_SUBMIT_AHEAD").is_ok_and(|v| opted_value(&v)) {
            return false;
        }
        if !crate::host::late() {
            tracing::warn!("submit ahead (LARP_SUBMIT_AHEAD): requires late submission, and LARP_GPU_TIMING is set; off");
            return false;
        }
        tracing::info!(
            "submit ahead (LARP_SUBMIT_AHEAD=1): title queue calls run in order on larp-submit-ahead; \
             ExecuteCommandLists returns once host lists are detached"
        );
        true
    })
}

/// Whether `LARP_ASYNC_PRESENT` is active (default on when `LARP_SUBMIT_AHEAD=1`,
/// opt-out via `LARP_ASYNC_PRESENT=0|off|false`).
pub(crate) fn async_present_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !on() {
            return false;
        }
        let enabled = match std::env::var("LARP_ASYNC_PRESENT") {
            Ok(v) => {
                let v = v.trim();
                !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false"))
            }
            Err(_) => true,
        };
        if enabled {
            tracing::info!(
                "submit ahead (LARP_ASYNC_PRESENT=1): steady presents run in FIFO order on \
                 larp-submit-ahead (max 1 in flight) without blocking the title thread"
            );
        }
        enabled
    })
}

/// A call queued for `larp-submit-ahead`.
enum Work {
    /// A detached title submission.
    Lists(crate::queue::Ahead),
    /// A queue `Signal` or `Wait`.
    Call(Box<dyn FnOnce() + Send>),
    /// A frame `PresentX` body run in FIFO order behind that frame's submissions.
    Present(Box<dyn FnOnce() + Send>),
}

struct Queued {
    work: Work,
    #[cfg(feature = "perf-instrumentation")]
    at: Instant,
}

impl Queued {
    fn new(work: Work) -> Self {
        Self {
            work,
            #[cfg(feature = "perf-instrumentation")]
            at: Instant::now(),
        }
    }
}

/// Pending calls in FIFO order, plus monotonic pushed/done counters.
struct Line {
    queue: VecDeque<Queued>,
    pushed: u64,
    done: u64,
    presents_pushed: u64,
    presents_done: u64,
}

static LINE: Mutex<Line> = Mutex::new(Line {
    queue: VecDeque::new(),
    pushed: 0,
    done: 0,
    presents_pushed: 0,
    presents_done: 0,
});
/// Signalled when work is pushed to [`LINE`].
static GIVEN: Condvar = Condvar::new();
/// Signalled when the worker completes work (wakes drains and full-queue waiters).
static RAN: Condvar = Condvar::new();
/// Lock-free mirror of [`Line::pushed`] and [`Line::done`] for [`busy`] (updated under [`LINE`]).
static PUSHED: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// True on the `larp-submit-ahead` worker thread.
    static WORKER: Cell<bool> = const { Cell::new(false) };
}

fn lock() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether any queued calls have not yet finished running. False when off.
pub(crate) fn busy() -> bool {
    on() && PUSHED.load(SeqCst) != DONE.load(SeqCst)
}

/// Reason the title thread drained the worker ([`drain`]).
#[derive(Clone, Copy)]
pub(crate) enum Drain {
    Present = 0,
    Fence = 1,
    Release = 2,
    Other = 3,
}

// Per-interval telemetry counters.
#[cfg(feature = "perf-instrumentation")]
const CALLS: usize = 0;
#[cfg(feature = "perf-instrumentation")]
const LISTS: usize = 1;
#[cfg(feature = "perf-instrumentation")]
const OTHER: usize = 2;
#[cfg(feature = "perf-instrumentation")]
const TAKE_US: usize = 3;
#[cfg(feature = "perf-instrumentation")]
const RUN_US: usize = 4;
#[cfg(feature = "perf-instrumentation")]
const DELAY_US: usize = 5;
#[cfg(feature = "perf-instrumentation")]
const DELAY_MOST_US: usize = 6;
#[cfg(feature = "perf-instrumentation")]
const QUEUED_MOST: usize = 7;
#[cfg(feature = "perf-instrumentation")]
const FULL: usize = 8;
#[cfg(feature = "perf-instrumentation")]
const FULL_US: usize = 9;
#[cfg(feature = "perf-instrumentation")]
const RUNS: usize = 10;
/// Drains that waited, and their microseconds, by [`Drain`] (2 slots each).
#[cfg(feature = "perf-instrumentation")]
const DRAINS: usize = 11;
/// Runs begun more than [`LATE_US`] after enqueue.
#[cfg(feature = "perf-instrumentation")]
const LATE: usize = DRAINS + 8;
#[cfg(feature = "perf-instrumentation")]
const N: usize = LATE + 1;

/// Threshold (8 ms, half a 60 FPS frame) past which a queued run is counted late ([`LATE`]).
#[cfg(feature = "perf-instrumentation")]
const LATE_US: u64 = 8_000;

#[cfg(feature = "perf-instrumentation")]
static STATS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

#[cfg(feature = "perf-instrumentation")]
fn add(i: usize, n: u64) {
    STATS[i].fetch_add(n, Relaxed);
}

/// Spawns `larp-submit-ahead` once; returns false if spawning failed (calls run inline).
fn started() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| match std::thread::Builder::new().name("larp-submit-ahead".into()).spawn(worker) {
        Ok(_) => true,
        Err(e) => {
            tracing::warn!(error = %e, "submit ahead (LARP_SUBMIT_AHEAD): failed to spawn worker thread; running inline");
            false
        }
    })
}

/// Enqueues `work` in FIFO order behind previously queued calls.
fn push(work: Work) {
    if !started() {
        run(work);
        return;
    }
    let mut line = lock();
    if line.queue.len() >= MOST_QUEUED {
        #[cfg(feature = "perf-instrumentation")]
        let began = Instant::now();
        while line.queue.len() >= MOST_QUEUED {
            line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        #[cfg(feature = "perf-instrumentation")]
        {
            add(FULL, 1);
            add(FULL_US, began.elapsed().as_micros() as u64);
        }
    }
    line.queue.push_back(Queued::new(work));
    line.pushed += 1;
    PUSHED.store(line.pushed, SeqCst);
    #[cfg(feature = "perf-instrumentation")]
    STATS[QUEUED_MOST].fetch_max(line.queue.len() as u64, Relaxed);
    drop(line);
    GIVEN.notify_one();
}

/// Enqueues a detached title submission (taken starting at `began`).
pub(crate) fn push_lists(ahead: crate::queue::Ahead, #[cfg(feature = "perf-instrumentation")] began: Instant) {
    #[cfg(feature = "perf-instrumentation")]
    {
        add(CALLS, 1);
        add(LISTS, ahead.lists() as u64);
    }
    push(Work::Lists(ahead));
    #[cfg(feature = "perf-instrumentation")]
    add(TAKE_US, began.elapsed().as_micros() as u64);
}

/// Enqueues a queue `Signal` or `Wait` behind pending calls ([`busy`]).
pub(crate) fn push_call(call: impl FnOnce() + Send + 'static) {
    #[cfg(feature = "perf-instrumentation")]
    add(OTHER, 1);
    push(Work::Call(Box::new(call)));
}

/// Enqueues a frame `PresentX` behind pending submissions on `larp-submit-ahead`.
/// Caps in-flight async presents at 1 so the title never runs more than one frame ahead.
pub(crate) fn push_present(call: impl FnOnce() + Send + 'static) {
    if !started() {
        call();
        return;
    }
    let mut line = lock();
    if line.presents_pushed > line.presents_done {
        #[cfg(feature = "perf-instrumentation")]
        let began = Instant::now();
        while line.presents_pushed > line.presents_done {
            line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        #[cfg(feature = "perf-instrumentation")]
        {
            add(DRAINS + 2 * Drain::Present as usize, 1);
            add(DRAINS + 2 * Drain::Present as usize + 1, began.elapsed().as_micros() as u64);
        }
    }
    if line.queue.len() >= MOST_QUEUED {
        #[cfg(feature = "perf-instrumentation")]
        let began = Instant::now();
        while line.queue.len() >= MOST_QUEUED {
            line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        #[cfg(feature = "perf-instrumentation")]
        {
            add(FULL, 1);
            add(FULL_US, began.elapsed().as_micros() as u64);
        }
    }
    line.queue.push_back(Queued::new(Work::Present(Box::new(call))));
    line.pushed += 1;
    line.presents_pushed += 1;
    PUSHED.store(line.pushed, SeqCst);
    #[cfg(feature = "perf-instrumentation")]
    STATS[QUEUED_MOST].fetch_max(line.queue.len() as u64, Relaxed);
    drop(line);
    GIVEN.notify_one();
}

/// Waits until every call enqueued before this point has run.
/// No-op on the worker thread itself or when the switch is off.
pub(crate) fn drain(why: Drain) {
    if !busy() || WORKER.get() {
        return;
    }
    wait_all(why);
}

fn wait_all(_why: Drain) {
    #[cfg(feature = "perf-instrumentation")]
    let began = Instant::now();
    let mut line = lock();
    let target = line.pushed;
    if line.done >= target {
        return;
    }
    while line.done < target {
        line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    #[cfg(feature = "perf-instrumentation")]
    {
        add(DRAINS + 2 * _why as usize, 1);
        add(DRAINS + 2 * _why as usize + 1, began.elapsed().as_micros() as u64);
    }
}

fn run(work: Work) -> bool {
    match work {
        Work::Lists(ahead) => {
            ahead.run();
            false
        }
        Work::Call(call) => {
            call();
            false
        }
        Work::Present(call) => {
            call();
            true
        }
    }
}

/// Worker loop for `larp-submit-ahead`: executes queued calls in strict FIFO order.
fn worker() {
    WORKER.set(true);
    crate::host::frame_thread();
    // Match the title's submit thread priority so queued submissions are not delayed behind bulk workers.
    // SAFETY: GetCurrentThread returns a valid pseudo-handle for this thread.
    unsafe {
        use windows::Win32::System::Threading::*;
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
    loop {
        let queued = {
            let mut line = lock();
            while line.queue.is_empty() {
                line = GIVEN.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            let Some(queued) = line.queue.pop_front() else { continue };
            queued
        };
        #[cfg(feature = "perf-instrumentation")]
        {
            let delay = queued.at.elapsed().as_micros() as u64;
            add(RUNS, 1);
            add(DELAY_US, delay);
            STATS[DELAY_MOST_US].fetch_max(delay, Relaxed);
            if delay > LATE_US {
                add(LATE, 1);
            }
        }
        #[cfg(feature = "perf-instrumentation")]
        let began = Instant::now();
        let is_present = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(queued.work))) {
            Ok(p) => p,
            Err(_) => {
                // Mirror the title-thread FFI boundary where unwinding is impossible.
                tracing::error!("submit ahead (LARP_SUBMIT_AHEAD): a queued title call panicked on larp-submit-ahead; aborting");
                std::process::abort();
            }
        };
        #[cfg(feature = "perf-instrumentation")]
        add(RUN_US, began.elapsed().as_micros() as u64);
        {
            let mut line = lock();
            line.done += 1;
            if is_present {
                line.presents_done += 1;
            }
            DONE.store(line.done, SeqCst);
        }
        RAN.notify_all();
    }
}

/// Logs per-frame `LARP_SUBMIT_AHEAD` telemetry alongside the periodic frame line.
#[cfg(feature = "perf-instrumentation")]
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let s: [u64; N] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    let per = |v: u64| v as f64 / frames;
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let runs = s[RUNS].max(1);
    let drain = |d: Drain| (per(s[DRAINS + 2 * d as usize]), ms(s[DRAINS + 2 * d as usize + 1]));
    let (present, fence, release, other) =
        (drain(Drain::Present), drain(Drain::Fence), drain(Drain::Release), drain(Drain::Other));
    tracing::info!(
        "submit ahead (LARP_SUBMIT_AHEAD), a frame over {frames:.0} frames: {:.1} title submissions ({:.1} lists) \
         and {:.1} signals and waits behind them; on the title's threads {:.3} ms taking the lists, {:.3} ms waiting \
         at present ({:.1}), {:.3} at a fence ({:.1}), {:.3} at queue release ({:.1}), {:.3} elsewhere ({:.1}), \
         {:.3} for room in a full line ({:.1}); on larp-submit-ahead {:.3} ms running them, begun {:.3} ms after \
         enqueue on average and {:.3} at most, {} runs over 8 ms late; at most {} calls waiting",
        per(s[CALLS]),
        per(s[LISTS]),
        per(s[OTHER]),
        ms(s[TAKE_US]),
        present.1,
        present.0,
        fence.1,
        fence.0,
        release.1,
        release.0,
        other.1,
        other.0,
        ms(s[FULL_US]),
        per(s[FULL]),
        ms(s[RUN_US]),
        s[DELAY_US] as f64 / 1e3 / runs as f64,
        s[DELAY_MOST_US] as f64 / 1e3,
        s[LATE],
        s[QUEUED_MOST],
    );
}

#[cfg(test)]
mod tests {
    use super::{Drain, Work, opted_value, push, wait_all};
    use std::sync::{Arc, Mutex};

    #[test]
    fn opt_in_parsing_accepts_expected_values() {
        assert!(opted_value("1"));
        assert!(opted_value(" 1 "));
        assert!(opted_value("on"));
        assert!(opted_value("ON"));
        assert!(opted_value("true"));
        assert!(!opted_value("0"));
        assert!(!opted_value("off"));
        assert!(!opted_value("false"));
        assert!(!opted_value(""));
        assert!(!opted_value("2"));
    }

    /// Calls run in strict FIFO order even past a full line, and `wait_all` waits for completion.
    #[test]
    fn calls_run_in_order_and_a_drain_waits_for_them() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        for i in 0..200u32 {
            let seen = Arc::clone(&seen);
            push(Work::Call(Box::new(move || {
                if i % 50 == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                seen.lock().unwrap().push(i);
            })));
        }
        wait_all(Drain::Other);
        assert_eq!(*seen.lock().unwrap(), (0..200).collect::<Vec<_>>());
    }

    /// Async presents preserve strict FIFO order with surrounding calls and cap in-flight presents at 1.
    #[test]
    fn async_present_preserves_fifo_and_caps_inflight_at_one() {
        use super::push_present;
        use std::sync::atomic::{AtomicBool, Ordering};
        let log = Arc::new(Mutex::new(Vec::new()));
        let p1_done = Arc::new(AtomicBool::new(false));
        {
            let log = Arc::clone(&log);
            push(Work::Call(Box::new(move || {
                std::thread::sleep(std::time::Duration::from_millis(8));
                log.lock().unwrap().push("c1");
            })));
        }
        {
            let log = Arc::clone(&log);
            let p1_done = Arc::clone(&p1_done);
            push_present(move || {
                std::thread::sleep(std::time::Duration::from_millis(12));
                log.lock().unwrap().push("p1");
                p1_done.store(true, Ordering::SeqCst);
            });
        }
        {
            let log = Arc::clone(&log);
            push(Work::Call(Box::new(move || {
                log.lock().unwrap().push("c2");
            })));
        }
        // Second present must wait until p1 has completed before enqueuing p2.
        {
            let log = Arc::clone(&log);
            push_present(move || {
                log.lock().unwrap().push("p2");
            });
        }
        assert!(p1_done.load(Ordering::SeqCst), "second push_present must wait for first present");
        wait_all(Drain::Present);
        assert_eq!(*log.lock().unwrap(), vec!["c1", "p1", "c2", "p2"]);
    }
}
