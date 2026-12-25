//! The submit path's zones in the profiler (builds that are its client,
//! `larp_tracy::ON`; nothing otherwise): the title's queue calls and
//! present, the frame event wait, the layer's places around a submission
//! ([`enter`]), the stages of a submission one after another inside it
//! ([`submission`], [`to`]), and the waits and host calls inside those
//! ([`within`], [`host`]).
//!
//! A place entered is a zone until its guard goes; a stage is a zone from
//! its [`to`] until the next one or the end of the place it is in. A place
//! entered inside a stage is a zone inside the stage's, its own stages end
//! with it, and the stage goes on after it: zones end in the order they
//! began.
//! A reader of the trace finds the frames by "the title's present".

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use larp_tracy::Zone;

/// A place or stage that has a zone.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Place {
    // `Host::submit`, stage by stage.
    /// Waiting for the submission lock.
    Lock,
    /// `plan_card_order`.
    Plan,
    /// `late_blocked` and the settle or wait it asks for.
    Blocked,
    /// The sweep, with the settle made for it.
    Sweep,
    /// `make_waiting`, `shadow::preparing`.
    Begin,
    /// The one write-watch asking, its rechecks and the settles they ask for.
    AskOnce,
    /// `run_deferred` of each list (with its planned fills' wait).
    Steps,
    /// `prelude` of each list.
    Preludes,
    /// `Batch::flush`.
    Flush,
    /// `ask_once_end`, `take_snapshots`, the settle for card results.
    Snapshots,
    PiecesSend,
    TextureSend,
    SmallSend,
    CardBefore,
    /// The host's `ExecuteCommandLists` of the lists, its `Signal`, the
    /// card clock's signal.
    Execute,
    /// After the send: the ranges the flight declares, until the return.
    After,
    /// `Host::submit` sub-stages for `texture_send` and `small_send` dissection.
    MipsTrim,
    MipsOps,
    TexDrain,
    TexMirror,
    OpenUses,
    CopySendRefs,
    SparseSend,
    PoolHeapSend,
    /// A submission that is waited for: from its execute to the return.
    Sync,
    // Outside `Host::submit`.
    /// The title's `ExecuteCommandLists`, outside what is below.
    Queue,
    /// `execute_late` around its submission: joining the line of flights.
    Join,
    /// `execute_late` after the join: the settle or wait it asks for
    /// (fewer than 256 lists in the air; bottom-of-pipe writes).
    Most,
    /// `land`: landed flights' lists reset and kept.
    Land,
    /// `queue::release_held`, outside the submissions it makes.
    Release,
    /// The title's present, outside the above.
    Present,
    /// The title's queue `Signal`.
    Signal,
    /// The title's queue `Wait`.
    Wait,
    /// The frame event wait (`frame::wait`, sleeping to the tick).
    FrameWait,
}

/// A wait or host call inside a place ([`within`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Waiting for flights to land, or for the card.
    Landings,
    /// Waiting for the submission lock outside a submission.
    Lock,
    /// A host call of the layer's own: list resets and closes,
    /// `ExecuteCommandLists`, `UpdateTileMappings`, signals.
    Host,
}

pub(crate) const N_PLACES: usize = 34;
pub(crate) const PLACE_NAMES: [&str; N_PLACES] = [
    "lock", "plan", "blocked", "sweep", "begin", "ask_once", "steps", "preludes", "flush", "snapshots",
    "pieces_send", "texture_send", "small_send", "card_before", "execute", "after",
    "mips_trim", "mips_ops", "tex_drain", "tex_mirror", "open_uses", "copy_send_refs", "sparse_send", "poolheap_send",
    "sync",
    "queue", "join", "most", "land", "release", "present", "signal", "wait", "frame_wait",
];

/// Maximum non-overlapping stage spans captured per submission in `LARP_CARD_TIMES` mode.
pub(crate) const MAX_SUB_SPANS: usize = 64;

/// One contiguous, non-overlapping CPU stage interval in QPC ticks.
#[derive(Clone, Copy, Default)]
pub(crate) struct StageSpan {
    pub place: u8,
    pub start_qpc: u64,
    pub end_qpc: u64,
}

struct SubTrace {
    active: bool,
    logical_sub_id: u64,
    prep_floor_qpc: u64,
    spans: [StageSpan; MAX_SUB_SPANS],
    len: usize,
    overflowed: u16,
}

impl SubTrace {
    const EMPTY: Self = Self {
        active: false,
        logical_sub_id: 0,
        prep_floor_qpc: 0,
        spans: [StageSpan { place: 0, start_qpc: 0, end_qpc: 0 }; MAX_SUB_SPANS],
        len: 0,
        overflowed: 0,
    };

    #[inline(always)]
    fn push(&mut self, place: Place, start_qpc: u64, end_qpc: u64) {
        if !self.active || end_qpc <= start_qpc {
            return;
        }
        let s_eff = start_qpc.max(self.prep_floor_qpc);
        if end_qpc <= s_eff {
            return;
        }
        if self.len < MAX_SUB_SPANS {
            self.spans[self.len] = StageSpan { place: place as u8, start_qpc: s_eff, end_qpc };
            self.len += 1;
        } else {
            self.overflowed = self.overflowed.saturating_add(1);
        }
    }
}

static STAGE_NS: [AtomicU64; N_PLACES] = [const { AtomicU64::new(0) }; N_PLACES];

thread_local! {
    /// The zone of the stage this thread is in.
    static STAGE: RefCell<Option<Zone>> = const { RefCell::new(None) };
    /// Active `(place, start_instant, start_qpc)` when `LARP_CARD_TIMES` stage timing is on.
    static TIMED: RefCell<Option<(Place, Instant, u64)>> = const { RefCell::new(None) };
    /// Per-submission QPC stage trace on the calling thread (`LARP_CARD_TIMES` only).
    static SUB_TRACE: RefCell<SubTrace> = const { RefCell::new(SubTrace::EMPTY) };
}

/// Begin capturing per-submission QPC stage intervals on this thread (`LARP_CARD_TIMES` only).
pub(crate) fn begin_sub_trace(logical_sub_id: u64, t1_qpc: u64) {
    SUB_TRACE.with(|st| {
        let mut s = st.borrow_mut();
        s.active = true;
        s.logical_sub_id = logical_sub_id;
        s.prep_floor_qpc = t1_qpc;
        s.len = 0;
        s.overflowed = 0;
    });
}

/// Advance the preparation floor after a physical send's `T2` or `T3` so preceding
/// preparation and preceding `ExecuteCommandLists` time cannot be attributed to a later
/// physical send in the same logical submission.
pub(crate) fn advance_prep_floor(qpc: u64) {
    if qpc == 0 {
        return;
    }
    SUB_TRACE.with(|st| {
        let mut s = st.borrow_mut();
        if s.active && qpc > s.prep_floor_qpc {
            s.prep_floor_qpc = qpc;
        }
    });
}

/// Suspend both the completed spans and the open stage. Leaving TIMED live would
/// inject the outer Release/Queue stage into the held run's first snapshot.
pub(crate) struct SavedSubTrace(SubTrace, Option<Place>);

pub(crate) fn save_and_swap_sub_trace(logical_sub_id: u64) -> SavedSubTrace {
    let now = Instant::now();
    let prep_floor_qpc = crate::hitch::qpc_now();
    let outer = finish_timed(TIMED.take(), now, prep_floor_qpc);
    let saved = SUB_TRACE.replace(SubTrace { active: true, logical_sub_id, prep_floor_qpc, ..SubTrace::EMPTY });
    SavedSubTrace(saved, outer)
}

pub(crate) fn restore_sub_trace(saved: &mut SavedSubTrace) {
    let now = Instant::now();
    let qpc = crate::hitch::qpc_now();
    finish_timed(TIMED.replace(saved.1.map(|p| (p, now, qpc))), now, qpc);
    SUB_TRACE.with_borrow_mut(|st| std::mem::swap(st, &mut saved.0));
}

/// Stop capturing per-submission QPC stage intervals on this thread.
pub(crate) fn end_sub_trace() {
    SUB_TRACE.with(|st| {
        let mut s = st.borrow_mut();
        s.active = false;
        s.logical_sub_id = 0;
        s.prep_floor_qpc = 0;
        s.len = 0;
        s.overflowed = 0;
    });
}

/// Snapshot the incremental QPC stage intervals since the previous physical send (or `T1`)
/// up to `t2_qpc`, advancing the preparation floor to `t2_qpc` so subsequent physical sends
/// cannot double-count already-snapshotted stages.
/// Returns `Some((logical_sub_id, prep_start_qpc, spans, overflowed))` if active.
pub(crate) fn snapshot_sub_trace(t2_qpc: u64) -> Option<(u64, u64, Box<[StageSpan]>, u16)> {
    SUB_TRACE.with(|st| {
        let mut s = st.borrow_mut();
        if !s.active {
            return None;
        }
        let logical_sub_id = s.logical_sub_id;
        let prep_start = s.prep_floor_qpc;
        let mut overflowed = s.overflowed;
        let mut out = Vec::with_capacity(s.len + 1);
        for sp in &s.spans[..s.len] {
            let s_eff = sp.start_qpc.max(prep_start);
            let e_eff = sp.end_qpc.min(t2_qpc);
            if e_eff > s_eff {
                out.push(StageSpan { place: sp.place, start_qpc: s_eff, end_qpc: e_eff });
            }
        }
        TIMED.with(|t| {
            if let Some((place, _, start_qpc)) = *t.borrow() {
                let s_eff = start_qpc.max(prep_start);
                if t2_qpc > s_eff {
                    if out.len() < MAX_SUB_SPANS {
                        out.push(StageSpan { place: place as u8, start_qpc: s_eff, end_qpc: t2_qpc });
                    } else {
                        overflowed = overflowed.saturating_add(1);
                    }
                }
            }
        });
        if t2_qpc > s.prep_floor_qpc {
            s.prep_floor_qpc = t2_qpc;
        }
        s.len = 0;
        s.overflowed = 0;
        Some((logical_sub_id, prep_start, out.into_boxed_slice(), overflowed))
    })
}

/// Test helper to feed deterministic QPC stage transitions directly into the real
/// thread-local `SUB_TRACE` state machine without requiring `LARP_CARD_TIMES=1`.
#[cfg(test)]
pub(crate) fn push_sub_trace_qpc_for_test(place: Place, start_qpc: u64, end_qpc: u64) {
    SUB_TRACE.with(|st| st.borrow_mut().push(place, start_qpc, end_qpc));
}

#[inline(always)]
fn finish_timed(entry: Option<(Place, Instant, u64)>, now: Instant, now_qpc: u64) -> Option<Place> {
    if let Some((place, start, start_qpc)) = entry {
        STAGE_NS[place as usize].fetch_add(now.saturating_duration_since(start).as_nanos() as u64, Relaxed);
        SUB_TRACE.with(|st| st.borrow_mut().push(place, start_qpc, now_qpc));
        Some(place)
    } else {
        None
    }
}

/// Logs per-frame `Host::submit` stage timings when `LARP_CARD_TIMES` is set.
pub(crate) fn report(frames: f64) {
    if !crate::cardzones::times() || frames <= 0.0 {
        return;
    }
    let f = frames;
    let mut items: Vec<(&str, f64)> = Vec::with_capacity(N_PLACES);
    let mut submit_total = 0.0;
    for i in 0..N_PLACES {
        let ns = STAGE_NS[i].swap(0, Relaxed);
        if ns == 0 {
            continue;
        }
        let ms = ns as f64 / 1e6 / f;
        if i <= Place::Sync as usize {
            submit_total += ms;
        }
        if ms >= 0.01 {
            items.push((PLACE_NAMES[i], ms));
        }
    }
    if items.is_empty() {
        return;
    }
    items.sort_by(|a, b| b.1.total_cmp(&a.1));
    let list: String = items.iter().map(|(n, ms)| format!("{n}={ms:.2}")).collect::<Vec<_>>().join(" ");
    tracing::info!(
        "submit stages (LARP_CARD_TIMES), ms/frame over {frames} frames: submit_total={submit_total:.2}; {list}"
    );
}

fn of(place: Place) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match place {
        Place::Lock => at!("submit: the submission lock"),
        Place::Plan => at!("submit: plan_card_order"),
        Place::Blocked => at!("submit: late_blocked"),
        Place::Sweep => at!("submit: sweep"),
        Place::Begin => at!("submit: make_waiting"),
        Place::AskOnce => at!("submit: the write-watch asking"),
        Place::Steps => at!("submit: steps (copies, refreshes, fills)"),
        Place::Preludes => at!("submit: preludes"),
        Place::Flush => at!("submit: flushes"),
        Place::Snapshots => at!("submit: snapshots"),
        Place::PiecesSend => at!("submit: pieces_send"),
        Place::TextureSend => at!("submit: texture_send"),
        Place::SmallSend => at!("submit: small_send"),
        Place::CardBefore => at!("submit: card_before"),
        Place::Execute => at!("submit: execute and signal"),
        Place::After => at!("submit: after the send"),
        Place::MipsTrim => at!("submit: mips_trim"),
        Place::MipsOps => at!("submit: mips_ops"),
        Place::TexDrain => at!("submit: tex_drain"),
        Place::TexMirror => at!("submit: tex_mirror"),
        Place::OpenUses => at!("submit: open_uses"),
        Place::CopySendRefs => at!("submit: copy_send_refs"),
        Place::SparseSend => at!("submit: sparse_send"),
        Place::PoolHeapSend => at!("submit: poolheap_send"),
        Place::Sync => at!("submit: waited-for submission"),
        Place::Queue => at!("the title's ExecuteCommandLists"),
        Place::Join => at!("execute_late: join the line"),
        Place::Most => at!("execute_late: the wait under 256 lists"),
        Place::Land => at!("land: lists reset"),
        Place::Release => at!("release_held"),
        Place::Present => at!("the title's present"),
        Place::Signal => at!("the title's queue Signal"),
        Place::Wait => at!("the title's queue Wait"),
        Place::FrameWait => at!("frame event wait"),
    })
}

/// A place's zone and the stage it interrupts, until the guard goes.
#[must_use]
pub(crate) struct Opened {
    zone: Option<Zone>,
    outer: Option<Zone>,
    outer_timed: Option<Place>,
    timed: bool,
}

/// In `place` until the guard goes.
pub(crate) fn enter(place: Place) -> Opened {
    let timed = crate::cardzones::times();
    let outer_timed = if timed {
        let now = Instant::now();
        let now_qpc = crate::hitch::qpc_now();
        TIMED.with(|t| {
            let prev = t.replace(Some((place, now, now_qpc)));
            finish_timed(prev, now, now_qpc)
        })
    } else {
        None
    };
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, outer_timed, timed };
    }
    let zone = of(place);
    let outer = STAGE.with(|s| s.take());
    Opened { zone: Some(zone), outer, outer_timed, timed }
}

/// `Host::submit` until the guard goes: its first stage is the lock.
pub(crate) fn submission() -> Opened {
    let timed = crate::cardzones::times();
    let outer_timed = if timed {
        let now = Instant::now();
        let now_qpc = crate::hitch::qpc_now();
        TIMED.with(|t| {
            let prev = t.replace(Some((Place::Lock, now, now_qpc)));
            finish_timed(prev, now, now_qpc)
        })
    } else {
        None
    };
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, outer_timed, timed };
    }
    let zone = larp_tracy::zone!("submission");
    let outer = STAGE.with(|s| s.replace(Some(of(Place::Lock))));
    Opened { zone: Some(zone), outer, outer_timed, timed }
}

impl Drop for Opened {
    fn drop(&mut self) {
        if self.timed {
            let outer = self.outer_timed.take();
            let now = Instant::now();
            let now_qpc = crate::hitch::qpc_now();
            TIMED.with(|t| {
                let prev = t.replace(outer.map(|p| (p, now, now_qpc)));
                finish_timed(prev, now, now_qpc);
            });
        }
        if !larp_tracy::ON {
            return;
        }
        // Its last stage, then itself, then the stage it interrupted
        // goes on: zones end in the order they began.
        drop(STAGE.with(|s| s.take()));
        drop(self.zone.take());
        let outer = self.outer.take();
        STAGE.with(|s| *s.borrow_mut() = outer);
    }
}

/// The next stage of a submission (or the next part of a place).
pub(crate) fn to(place: Place) {
    if crate::cardzones::times() {
        let now = Instant::now();
        let now_qpc = crate::hitch::qpc_now();
        TIMED.with(|t| {
            let prev = t.replace(Some((place, now, now_qpc)));
            finish_timed(prev, now, now_qpc);
        });
    }
    if !larp_tracy::ON {
        return;
    }
    drop(STAGE.with(|s| s.take()));
    let next = of(place);
    STAGE.with(|s| *s.borrow_mut() = Some(next));
}

/// A wait or host call, a zone until it goes.
pub(crate) fn within(kind: Kind) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match kind {
        Kind::Landings => at!("wait: landings or the card"),
        Kind::Lock => at!("wait: the submission lock"),
        Kind::Host => at!("host call"),
    })
}

/// `f`, a host call of the layer's own ([`Kind::Host`]).
pub(crate) fn host<R>(f: impl FnOnce() -> R) -> R {
    let _host = within(Kind::Host);
    f()
}
