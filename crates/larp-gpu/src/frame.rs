//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

/// Displayed FPS cap when frame generation is active (`0` = off / untouched).
static FG_FPS_CAP: AtomicU32 = AtomicU32::new(0);

/// Sets the displayed FPS cap used while frame generation is active (`0` = off).
/// Paces native title frames to `multiplier / cap_fps` so the FG pacer spaces
/// real + generated frames evenly without dropping generated pictures.
pub fn ask_fg_fps_cap(fps: u32) {
    let clamped = if fps == 0 { 0 } else { fps.clamp(10, 1000) };
    let prev = FG_FPS_CAP.swap(clamped, Ordering::Relaxed);
    if prev != clamped {
        if clamped == 0 {
            tracing::info!("fg_fps_cap: off");
        } else {
            tracing::info!(fps = clamped, "fg_fps_cap: displayed FPS cap set");
        }
    }
}

/// Active displayed FPS cap for frame generation (`0` = off).
pub fn fg_fps_cap() -> u32 {
    FG_FPS_CAP.load(Ordering::Relaxed)
}

/// Effective displayed multiplier from either NGX/FSR/MVFG/Ditto FG or Streamline DLSS-G.
fn active_fg_multiplier() -> u32 {
    let dlssfg_mult = crate::dlssfg::generated_each().saturating_add(1);
    let slfg_mult = crate::slfg::shown_per_frame().max(1);
    dlssfg_mult.max(slfg_mult)
}

/// Computes the paced native frame interval from the title's requested interval,
/// the optional FG displayed-FPS cap (`0` = off), and the active FG multiplier (`1` = FG off).
fn effective_interval(title_interval: Duration, cap_fps: u32, multiplier: u32) -> Duration {
    if cap_fps == 0 || multiplier <= 1 {
        return title_interval;
    }
    let fg_ns = (1_000_000_000u128 * u128::from(multiplier)) / u128::from(cap_fps);
    title_interval.max(Duration::from_nanos(fg_ns as u64))
}

/// Status line for the F10 menu.
pub fn fg_fps_cap_status() -> String {
    let cap = fg_fps_cap();
    if cap == 0 {
        return String::new();
    }
    let mult = active_fg_multiplier();
    if mult <= 1 {
        format!("{cap} FPS (inactive while frame generation is off)")
    } else {
        let native = f64::from(cap) / f64::from(mult);
        format!("capped at {cap} FPS ({native:.1} native x {mult}x)")
    }
}

struct Clock {
    start: Instant,
    title_interval: Duration,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let interval = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    tracing::info!(?interval, "frame interval: asked by the title");
    let effective = effective_interval(interval, fg_fps_cap(), active_fg_multiplier());
    // A new interval starts from now, after the last tick handed out.
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        title_interval: interval,
        interval: effective,
        first,
    });
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), and how long until it.
fn next_tick(kind: u32) -> (u64, Duration, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        title_interval: SIXTIETH,
        interval: effective_interval(SIXTIETH, fg_fps_cap(), active_fg_multiplier()),
        first: 0,
    });
    let wanted = effective_interval(c.title_interval, fg_fps_cap(), active_fg_multiplier());
    if wanted != c.interval {
        c.first = LAST
            .iter()
            .map(|t| t.load(Ordering::Relaxed))
            .max()
            .unwrap_or(0);
        c.start = Instant::now();
        c.interval = wanted;
    }
    let elapsed = c.start.elapsed().as_nanos();
    let interval = c.interval;
    let interval_ns = interval.as_nanos().max(1);
    let tick =
        (c.first + (elapsed / interval_ns + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval_ns;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
        interval,
    )
}
/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    larp_tracy::title_thread_name("title: waits for frame events");
    #[cfg(feature = "perf-instrumentation")]
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let origin = kind == ORIGIN;
    let (mut tick, mut wait, _interval) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A poll: its time is up before the clock's next tick can come.
    #[cfg(feature = "perf-instrumentation")]
    let _timed = crate::framewaits::call(if limit < _interval {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost 17 ms of every
    // 730 ms frame (one run: "2.0 frame waits sleeping 16.8 ms"). Polls (a
    // time-out shorter than a tick) answer as before.
    if limit >= wait && tick > last(kind).load(Ordering::Relaxed) + 1 {
        tick -= 1;
        wait = Duration::ZERO;
    }
    #[cfg(feature = "perf-instrumentation")]
    crate::framewaits::slept(wait.min(limit).as_micros() as u64);
    let hr = if wait > limit {
        std::thread::sleep(limit);
        TIMEOUT
    } else {
        std::thread::sleep(wait);
        last(kind).fetch_max(tick, Ordering::Relaxed);
        S_OK
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // The title's frame as it begins one: the origin event's new token.
        larp_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::stall::start();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fg_fps_cap_preserves_title_interval_when_off_or_fg_disabled() {
        let sixty = Duration::from_micros(16_667);
        assert_eq!(effective_interval(sixty, 0, 1), sixty);
        assert_eq!(effective_interval(sixty, 0, 2), sixty);
        assert_eq!(effective_interval(sixty, 0, 4), sixty);
        assert_eq!(effective_interval(sixty, 60, 1), sixty);
        assert_eq!(effective_interval(sixty, 40, 0), sixty);
    }

    #[test]
    fn fg_fps_cap_scales_native_interval_by_fg_multiplier() {
        let sixty = Duration::from_micros(16_667);
        // 60 displayed at 2x => 30 native (33.333 ms)
        assert_eq!(
            effective_interval(sixty, 60, 2),
            Duration::from_nanos(33_333_333)
        );
        // 60 displayed at 3x => 20 native (50.0 ms)
        assert_eq!(effective_interval(sixty, 60, 3), Duration::from_millis(50));
        // 90 displayed at 2x => 45 native (22.222 ms)
        assert_eq!(
            effective_interval(sixty, 90, 2),
            Duration::from_nanos(22_222_222)
        );
        // 120 displayed at 3x => 40 native (25.0 ms)
        assert_eq!(effective_interval(sixty, 120, 3), Duration::from_millis(25));
        // 144 displayed at 2x => 72 native (13.888 ms) -> never faster than title's 60 Hz cap
        assert_eq!(effective_interval(sixty, 144, 2), sixty);
        // 120 displayed at 2x => 60 native (16.666 ms) -> clamped to title's 30 Hz cap when title asks 30
        let thirty = Duration::from_micros(33_333);
        assert_eq!(effective_interval(thirty, 120, 2), thirty);
    }
}
