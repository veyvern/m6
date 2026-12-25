//! Correlated CPU/GQ/PQ hitch recorder for gaps >= 100 ms (`LARP_CARD_TIMES`).
//!
//! Fixed-size rings (zero hot-path allocations, zero locks unless an individual
//! event exceeds `SLOW_EVENT_MS` or a frame presents on PQ). Emits one
//! calibrated, clipped causal breakdown per >= 100 ms GPU idle gap during
//! `cardzones::report()`.

use std::sync::{Mutex, OnceLock};

/// Minimum GPU idle gap (ms) to emit a correlated hitch record.
pub(crate) const HITCH_GAP_MS: f64 = 100.0;

/// Minimum single CPU event duration (ms) to retain in the slow-event ring.
pub(crate) const SLOW_EVENT_MS: u64 = 20;

/// Minimum title fence completion wait (ms) to retain in the slow-event ring.
pub(crate) const SLOW_FENCE_MS: u64 = 50;

const EVENT_RING_LEN: usize = 256;
const PQ_RING_LEN: usize = 64;

// Deterministic, thread-local active profiling without changing the environment or OnceLock.
#[cfg(test)]
thread_local! {
    pub(crate) static TEST_QPC: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Current CPU QPC ticks.
#[inline]
pub(crate) fn qpc_now() -> u64 {
    #[cfg(test)]
    if let Some(qpc) = TEST_QPC.get() {
        return qpc;
    }
    let mut count: i64 = 0;
    // SAFETY: valid out-pointer to stack i64.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
    count.max(0) as u64
}

/// Cached CPU QPC frequency (ticks/sec).
#[inline]
pub(crate) fn qpc_hz() -> u64 {
    static HZ: OnceLock<u64> = OnceLock::new();
    *HZ.get_or_init(|| {
        let mut freq: i64 = 0;
        // SAFETY: valid out-pointer to stack i64.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut freq) };
        freq.max(0) as u64
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum EventKind {
    None,
    Sleep,
    Call,
    Fence,
    Early,
    WorkerSub,
    BeginSub,
}

#[derive(Clone, Copy)]
struct SlowEvent {
    qpc_start: u64,
    qpc_end: u64,
    kind: EventKind,
    detail0: u64,
    detail1: u64,
}

impl SlowEvent {
    const EMPTY: Self = Self {
        qpc_start: 0,
        qpc_end: 0,
        kind: EventKind::None,
        detail0: 0,
        detail1: 0,
    };
}

struct EventRing {
    slots: [SlowEvent; EVENT_RING_LEN],
    head: usize,
}

static EVENTS: Mutex<EventRing> = Mutex::new(EventRing {
    slots: [SlowEvent::EMPTY; EVENT_RING_LEN],
    head: 0,
});

/// Record a slow CPU event (`>= SLOW_EVENT_MS`). Only called on rare slow paths.
pub(crate) fn push_event(kind: EventKind, qpc_start: u64, qpc_end: u64, detail0: u64, detail1: u64) {
    let mut ring = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    let idx = ring.head % EVENT_RING_LEN;
    ring.slots[idx] = SlowEvent { qpc_start, qpc_end, kind, detail0, detail1 };
    ring.head = ring.head.wrapping_add(1);
}

#[derive(Clone, Copy)]
pub(crate) struct PqHandoff {
    pub qpc_start: u64,
    pub qpc_end: u64,
    pub pq_ecl_qpc: u64,
    pub ready_val: u64,
    pub done_val: u64,
    pub ready_done_before: u64,
    pub done_completed_before: u64,
    pub gq_fence: u64,
}

impl PqHandoff {
    const EMPTY: Self = Self {
        qpc_start: 0,
        qpc_end: 0,
        pq_ecl_qpc: 0,
        ready_val: 0,
        done_val: 0,
        ready_done_before: 0,
        done_completed_before: 0,
        gq_fence: 0,
    };
}

struct PqRing {
    slots: [PqHandoff; PQ_RING_LEN],
    head: usize,
}

static PQ_EVENTS: Mutex<PqRing> = Mutex::new(PqRing {
    slots: [PqHandoff::EMPTY; PQ_RING_LEN],
    head: 0,
});

/// Record a dedicated Present Queue handoff (~1/frame when `LARP_CARD_TIMES` is on).
pub(crate) fn push_pq(entry: PqHandoff) {
    let mut ring = PQ_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    let idx = ring.head % PQ_RING_LEN;
    ring.slots[idx] = entry;
    ring.head = ring.head.wrapping_add(1);
}

#[inline]
fn delta_qpc_to_gpu(delta_qpc: u64, gpu_hz: u64, qpc_hz: u64) -> u64 {
    ((u128::from(delta_qpc) * u128::from(gpu_hz) + u128::from(qpc_hz / 2)) / u128::from(qpc_hz)) as u64
}

#[inline]
fn delta_gpu_to_qpc(delta_gpu: u64, gpu_hz: u64, qpc_hz: u64) -> u64 {
    ((u128::from(delta_gpu) * u128::from(qpc_hz) + u128::from(gpu_hz / 2)) / u128::from(gpu_hz)) as u64
}

/// Calibrated, clipped causal decomposition of a GPU idle gap `[t0, t4]`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GapBreakdown {
    pub cal_ok: bool,
    pub ecl_known: bool,
    pub gap_ms: f64,
    pub t0_t1_ms: f64,
    pub t1_t2_ms: f64,
    pub t2_t3_ms: f64,
    pub t3_t4_ms: f64,
    pub prep_raw_ms: f64,
    pub ecl_raw_ms: f64,
    pub t0_qpc: u64,
    pub t4_qpc: u64,
}

/// Decompose GPU idle interval `[t0, t4]` into additive, clipped causal buckets:
/// - `T0 -> T1`: upstream title / recording exposure
/// - `T1 -> T2`: layer preparation + submission-lock exposure
/// - `T2 -> T3`: CPU driver `ExecuteCommandLists` duration
/// - `T3 -> T4`: outstanding dependencies / GPU scheduling
pub(crate) fn classify_gap(
    t0: u64,
    t4: u64,
    t2_gpu: u64,
    t1_qpc: u64,
    t2_qpc: u64,
    t3_qpc: u64,
    gpu_hz: u64,
    qpc_hz: u64,
) -> GapBreakdown {
    let gap = t4.saturating_sub(t0);
    let ms_gpu = |ticks: u64| if gpu_hz > 0 { ticks as f64 * 1e3 / gpu_hz as f64 } else { 0.0 };
    let ms_qpc = |ticks: u64| if qpc_hz > 0 { ticks as f64 * 1e3 / qpc_hz as f64 } else { 0.0 };
    let cal_ok = gpu_hz > 0 && qpc_hz > 0 && t2_gpu != 0 && t2_qpc != 0;
    if !cal_ok {
        return GapBreakdown {
            cal_ok: false,
            ecl_known: false,
            gap_ms: ms_gpu(gap),
            t0_t1_ms: 0.0,
            t1_t2_ms: 0.0,
            t2_t3_ms: 0.0,
            t3_t4_ms: 0.0,
            prep_raw_ms: 0.0,
            ecl_raw_ms: 0.0,
            t0_qpc: 0,
            t4_qpc: 0,
        };
    }
    let prep_qpc = if t1_qpc != 0 && t1_qpc <= t2_qpc { t2_qpc - t1_qpc } else { 0 };
    let ecl_known = t3_qpc != 0 && t3_qpc >= t2_qpc;
    let ecl_qpc = if ecl_known { t3_qpc - t2_qpc } else { 0 };
    let t1_gpu = t2_gpu.saturating_sub(delta_qpc_to_gpu(prep_qpc, gpu_hz, qpc_hz));
    let t3_gpu = t2_gpu.saturating_add(delta_qpc_to_gpu(ecl_qpc, gpu_hz, qpc_hz));
    let t1_c = t1_gpu.clamp(t0, t4);
    let t2_c = t2_gpu.clamp(t1_c, t4);
    let t3_c = t3_gpu.clamp(t2_c, t4);
    let t0_qpc = if t2_gpu >= t0 {
        t2_qpc.saturating_sub(delta_gpu_to_qpc(t2_gpu - t0, gpu_hz, qpc_hz))
    } else {
        t2_qpc.saturating_add(delta_gpu_to_qpc(t0 - t2_gpu, gpu_hz, qpc_hz))
    };
    let t4_qpc = if t4 >= t2_gpu {
        t2_qpc.saturating_add(delta_gpu_to_qpc(t4 - t2_gpu, gpu_hz, qpc_hz))
    } else {
        t2_qpc.saturating_sub(delta_gpu_to_qpc(t2_gpu - t4, gpu_hz, qpc_hz))
    };
    GapBreakdown {
        cal_ok: true,
        ecl_known,
        gap_ms: ms_gpu(gap),
        t0_t1_ms: ms_gpu(t1_c - t0),
        t1_t2_ms: ms_gpu(t2_c - t1_c),
        t2_t3_ms: ms_gpu(t3_c - t2_c),
        t3_t4_ms: ms_gpu(t4 - t3_c),
        prep_raw_ms: ms_qpc(prep_qpc),
        ecl_raw_ms: ms_qpc(ecl_qpc),
        t0_qpc,
        t4_qpc,
    }
}

/// Emit a correlated log line for a GPU idle gap >= `HITCH_GAP_MS`.
/// Called from `cardzones::between()` during the 5-second report (never hot path).
#[allow(clippy::too_many_arguments)]
pub(crate) fn log_gap(
    queue: usize,
    prev_sub: u64,
    sub: u64,
    same_sub: bool,
    behind_label: &str,
    last_mark: &str,
    t0: u64,
    t4: u64,
    t2_gpu: u64,
    t1_qpc: u64,
    t2_qpc: u64,
    t3_qpc: u64,
    gpu_hz: u64,
) {
    let qhz = qpc_hz();
    let bd = classify_gap(t0, t4, t2_gpu, t1_qpc, t2_qpc, t3_qpc, gpu_hz, qhz);
    let qname = if queue == crate::queues::GRAPHICS { "GQ" } else { "CQ" };
    let mut corr: Vec<String> = Vec::new();
    if bd.cal_ok {
        let pad_ev = qhz / 50; // 20 ms window padding
        let win_lo = bd.t0_qpc.saturating_sub(pad_ev);
        let win_hi = bd.t4_qpc.saturating_add(pad_ev);
        let q_ms = |ticks: u64| ticks as f64 * 1e3 / qhz as f64;
        {
            let ring = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
            for ev in ring.slots.iter() {
                if ev.kind == EventKind::None || ev.qpc_end < win_lo || ev.qpc_start > win_hi {
                    continue;
                }
                let dur = q_ms(ev.qpc_end.saturating_sub(ev.qpc_start));
                let tag = match ev.kind {
                    EventKind::Sleep => format!("sleep(+{:#x},req={}ms)={dur:.1}ms", ev.detail0, ev.detail1),
                    EventKind::Call => format!("call({})={dur:.1}ms", ev.detail0),
                    EventKind::Fence => format!("fence({:#x},v={})={dur:.1}ms", ev.detail0, ev.detail1),
                    EventKind::Early => format!("early(n={},b={})={dur:.1}ms", ev.detail0, ev.detail1),
                    EventKind::WorkerSub => format!("worker_sub(seq={},n={})={dur:.1}ms", ev.detail0, ev.detail1),
                    EventKind::BeginSub => {
                        let name = match ev.detail0 {
                            0 => "make_waiting",
                            1 => "slotfree",
                            2 => "ordering",
                            3 => "object_send",
                            4 => "shadow_prep",
                            _ => "other",
                        };
                        format!("begin:{name}={dur:.1}ms")
                    }
                    EventKind::None => continue,
                };
                corr.push(tag);
                if corr.len() >= 8 {
                    break;
                }
            }
        }
        let pad_pq = qhz / 20; // 50 ms window padding
        let pq_lo = bd.t0_qpc.saturating_sub(pad_pq);
        let pq_hi = bd.t4_qpc.saturating_add(pad_pq);
        {
            let ring = PQ_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
            for pq in ring.slots.iter() {
                if pq.qpc_end == 0 || pq.qpc_end < pq_lo || pq.qpc_start > pq_hi {
                    continue;
                }
                let tot = q_ms(pq.qpc_end.saturating_sub(pq.qpc_start));
                let ecl = q_ms(pq.pq_ecl_qpc);
                let r_lag = pq.ready_val.saturating_sub(1).saturating_sub(pq.ready_done_before);
                let d_lag = pq.done_val.saturating_sub(1).saturating_sub(pq.done_completed_before);
                corr.push(format!(
                    "pq(r={},d={},gq={},tot={tot:.1}ms,ecl={ecl:.1}ms,rlag={r_lag},dlag={d_lag})",
                    pq.ready_val, pq.done_val, pq.gq_fence
                ));
                if corr.len() >= 12 {
                    break;
                }
            }
        }
    }
    let corr_str = if corr.is_empty() { "none".to_owned() } else { corr.join(", ") };
    let ecl_clip = if bd.ecl_known { format!("{:.2}ms", bd.t2_t3_ms) } else { "unknown".to_owned() };
    let ecl_raw = if bd.ecl_known { format!("{:.2}ms", bd.ecl_raw_ms) } else { "unknown".to_owned() };
    tracing::info!(
        "hitch (>100ms, LARP_CARD_TIMES): {qname} gap={:.2}ms sub={prev_sub}->{sub} same_sub={same_sub} cal={} \
         [T0->T1(up)={:.2}ms T1->T2(prep)={:.2}ms T2->T3(ecl)={ecl_clip} T3->T4(gpu)={:.2}ms] \
         raw(prep={:.2}ms ecl={ecl_raw}) behind=\"{behind_label}\" after=\"{last_mark}\" corr=[{corr_str}]",
        bd.gap_ms,
        if bd.cal_ok { "ok" } else { "invalid" },
        bd.t0_t1_ms,
        bd.t1_t2_ms,
        bd.t3_t4_ms,
        bd.prep_raw_ms,
    );
}

// ----- Astra v14.0 causal telemetry (zero hot allocs, LARP_CARD_TIMES) -----

use std::sync::atomic::{AtomicU64, Ordering};

static UNSENT_COUNT: AtomicU64 = AtomicU64::new(0);
static UNSENT_US: AtomicU64 = AtomicU64::new(0);
static UNSENT_MAX_US: AtomicU64 = AtomicU64::new(0);
static UNSENT_UP_US: AtomicU64 = AtomicU64::new(0);
static UNSENT_PREP_US: AtomicU64 = AtomicU64::new(0);

static RELAY_FB_CALLS: AtomicU64 = AtomicU64::new(0);
static RELAY_FB_NS: AtomicU64 = AtomicU64::new(0);

static UNMAP_CALLS: AtomicU64 = AtomicU64::new(0);
static UNMAP_TOTAL_NS: AtomicU64 = AtomicU64::new(0);
static UNMAP_QUEUE_NS: AtomicU64 = AtomicU64::new(0);
static UNMAP_SCANNED: AtomicU64 = AtomicU64::new(0);
static UNMAP_MATCHED: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn note_relay_fallback(ns: u64) {
    RELAY_FB_CALLS.fetch_add(1, Ordering::Relaxed);
    RELAY_FB_NS.fetch_add(ns, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_unmap(total_ns: u64, queue_ns: u64, scanned: u64, matched: u64) {
    UNMAP_CALLS.fetch_add(1, Ordering::Relaxed);
    UNMAP_TOTAL_NS.fetch_add(total_ns, Ordering::Relaxed);
    UNMAP_QUEUE_NS.fetch_add(queue_ns, Ordering::Relaxed);
    UNMAP_SCANNED.fetch_add(scanned, Ordering::Relaxed);
    UNMAP_MATCHED.fetch_add(matched, Ordering::Relaxed);
}

/// Splits each positive GRAPHICS unsent stretch into upstream (`T0 -> T1`) vs
/// prepare (`T1 -> T3`/`T2`).
pub(crate) fn note_unsent_gap(unsent_ticks: u64, hz: u64, t1_qpc: u64, t2_qpc: u64, t3_qpc: u64) {
    if hz == 0 || unsent_ticks == 0 {
        return;
    }
    let unsent_us = ((unsent_ticks as u128 * 1_000_000) / hz as u128) as u64;
    UNSENT_COUNT.fetch_add(1, Ordering::Relaxed);
    UNSENT_US.fetch_add(unsent_us, Ordering::Relaxed);
    UNSENT_MAX_US.fetch_max(unsent_us, Ordering::Relaxed);

    let qhz = qpc_hz();
    // Unsent GPU gap ends at T2 (pre-ECL); T3 includes ExecuteCommandLists after the gap.
    let end_qpc = if t2_qpc >= t1_qpc && t2_qpc != 0 { t2_qpc } else { t3_qpc };
    let prep_us = if qhz > 0 && t1_qpc != 0 && end_qpc > t1_qpc {
        (((end_qpc - t1_qpc) as u128 * 1_000_000) / qhz as u128) as u64
    } else {
        0
    }
    .min(unsent_us);
    UNSENT_PREP_US.fetch_add(prep_us, Ordering::Relaxed);
    UNSENT_UP_US.fetch_add(unsent_us.saturating_sub(prep_us), Ordering::Relaxed);
}

pub(crate) fn report_v14(frames: f64) {
    let uc = UNSENT_COUNT.swap(0, Ordering::Relaxed);
    let uus = UNSENT_US.swap(0, Ordering::Relaxed);
    let umax = UNSENT_MAX_US.swap(0, Ordering::Relaxed);
    let uup = UNSENT_UP_US.swap(0, Ordering::Relaxed);
    let uprep = UNSENT_PREP_US.swap(0, Ordering::Relaxed);

    let fb_c = RELAY_FB_CALLS.swap(0, Ordering::Relaxed);
    let fb_ns = RELAY_FB_NS.swap(0, Ordering::Relaxed);

    let um_c = UNMAP_CALLS.swap(0, Ordering::Relaxed);
    let um_tot = UNMAP_TOTAL_NS.swap(0, Ordering::Relaxed);
    let um_q = UNMAP_QUEUE_NS.swap(0, Ordering::Relaxed);
    let um_scan = UNMAP_SCANNED.swap(0, Ordering::Relaxed);
    let um_match = UNMAP_MATCHED.swap(0, Ordering::Relaxed);

    if uc == 0 && fb_c == 0 && um_c == 0 {
        return;
    }
    tracing::info!(
        "v14 causal (LARP_CARD_TIMES), per frame over {frames:.0} frames: \
         unsent {:.2}/f ({:.2} ms, max {:.2} ms; up {:.2} ms, prep {:.2} ms) | \
         relay_fb {} ({:.3} ms/f) | \
         unmap {:.1}/f (tot {:.3} ms, q {:.3} ms, scan {:.1}/call, match {})",
        uc as f64 / frames,
        uus as f64 / 1000.0 / frames,
        umax as f64 / 1000.0,
        uup as f64 / 1000.0 / frames,
        uprep as f64 / 1000.0 / frames,
        fb_c,
        fb_ns as f64 / 1e6 / frames,
        um_c as f64 / frames,
        um_tot as f64 / 1e6 / frames,
        um_q as f64 / 1e6 / frames,
        if um_c > 0 { um_scan as f64 / um_c as f64 } else { 0.0 },
        um_match,
    );
}

// ----- Sprint 33B / 33B.1: Per-submission GPU starvation & critical-path attribution (LARP_CARD_TIMES) -----

use std::sync::atomic::AtomicBool;
use crate::submitzones::{MAX_SUB_SPANS, N_PLACES, PLACE_NAMES, Place, StageSpan};

const ORD_BUCKETS: usize = 5; // sub1, sub2, sub3, sub4, sub5+

/// Explicit provenance of a graphics-queue `Sending` record.
/// Never treats arbitrary `trace = None` as intentional exclusion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum SendOrigin {
    /// Unclassified / unexpected origin (invalidates measurement).
    #[default]
    Unknown,
    /// Title queue submission (`queue::execute` -> `enter_submit` -> `Host::submit`).
    Title,
    /// Known presentation work (`Host::execute_own` graphics fallback, `Host::execute_own_present`
    /// dedicated PQ, and present-triggered `object_send`).
    Present,
    /// Known frame-generation / owner-landed list (`cardzones::OwnerLanded`).
    OwnerLanded,
}

/// Sprint 33D.1: Upstream list-readiness snapshot captured at original `queue::execute` `T1`
/// before command-list detachment (exact distinct references, zero locks).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct UpstreamReadiness {
    pub valid_count: u32,
    pub invalid_count: u32,
    pub dup_refs: u32,
    pub empty_sub: bool,
    pub coalesced: bool,
    pub held_no_meta: bool,
    pub secondary_physical_send: bool,
    /// Latest close timestamp `C1` across distinct valid submitted recordings.
    pub c1_close_qpc: u64,
    /// Second-latest close timestamp `C2` (`0` when `valid_count <= 1`).
    pub c2_close_qpc: u64,
    /// Latest-closing recording's open/reset timestamp `R1`.
    pub r1_open_qpc: u64,
    /// Latest-closing recording's title `Close()` duration.
    pub c1_close_dur_qpc: u64,
    /// Latest-closing recording's OS thread ID.
    pub c1_tid: u32,
}

impl UpstreamReadiness {
    pub(crate) const fn empty() -> Self {
        Self {
            valid_count: 0,
            invalid_count: 0,
            dup_refs: 0,
            empty_sub: true,
            coalesced: false,
            held_no_meta: false,
            secondary_physical_send: false,
            c1_close_qpc: 0,
            c2_close_qpc: 0,
            r1_open_qpc: 0,
            c1_close_dur_qpc: 0,
            c1_tid: 0,
        }
    }

    pub(crate) const fn coalesced_held() -> Self {
        Self { coalesced: true, ..Self::empty_flags() }
    }

    pub(crate) const fn held_without_meta() -> Self {
        Self { held_no_meta: true, ..Self::empty_flags() }
    }

    pub(crate) const fn secondary_send() -> Self {
        Self { secondary_physical_send: true, ..Self::empty_flags() }
    }

    const fn empty_flags() -> Self {
        Self {
            valid_count: 0,
            invalid_count: 0,
            dup_refs: 0,
            empty_sub: false,
            coalesced: false,
            held_no_meta: false,
            secondary_physical_send: false,
            c1_close_qpc: 0,
            c2_close_qpc: 0,
            r1_open_qpc: 0,
            c1_close_dur_qpc: 0,
            c1_tid: 0,
        }
    }

    /// True iff this snapshot can partition `[u0, min(gap_end, T1))` cleanly.
    #[inline]
    pub(crate) fn is_usable(&self, t1_qpc: u64) -> bool {
        !self.empty_sub
            && !self.coalesced
            && !self.held_no_meta
            && !self.secondary_physical_send
            && self.valid_count > 0
            && self.invalid_count == 0
            && self.c1_close_qpc != 0
            && self.c1_close_qpc <= t1_qpc
            && (self.valid_count == 1 || self.c2_close_qpc <= self.c1_close_qpc)
    }
}

/// Per-submission incremental CPU stage trace attached directly to `cardzones::Sending` (`LARP_CARD_TIMES` only).
/// Lifetime matches the owning `Flight`/`Layer`/`Span`: zero global locks, zero ring overwrites.
pub(crate) struct SubTraceRecord {
    pub logical_sub_id: u64,
    pub submission: u64,
    pub queue: u8,
    pub frame_id: u64,
    pub ordinal: u32,
    pub is_ahead: bool,
    pub t1_qpc: u64,
    pub prep_start_qpc: u64,
    pub t2_qpc: u64,
    pub spans: Box<[StageSpan]>,
    pub overflowed: u16,
    pub upstream: Option<UpstreamReadiness>,
    attributed: AtomicBool,
}

impl SubTraceRecord {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        logical_sub_id: u64,
        submission: u64,
        queue: u8,
        frame_id: u64,
        ordinal: u32,
        is_ahead: bool,
        t1_qpc: u64,
        prep_start_qpc: u64,
        t2_qpc: u64,
        spans: Box<[StageSpan]>,
        overflowed: u16,
    ) -> Self {
        Self::new_with_upstream(
            logical_sub_id,
            submission,
            queue,
            frame_id,
            ordinal,
            is_ahead,
            t1_qpc,
            prep_start_qpc,
            t2_qpc,
            spans,
            overflowed,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_upstream(
        logical_sub_id: u64,
        submission: u64,
        queue: u8,
        frame_id: u64,
        ordinal: u32,
        is_ahead: bool,
        t1_qpc: u64,
        prep_start_qpc: u64,
        t2_qpc: u64,
        spans: Box<[StageSpan]>,
        overflowed: u16,
        upstream: Option<UpstreamReadiness>,
    ) -> Self {
        Self {
            logical_sub_id,
            submission,
            queue,
            frame_id,
            ordinal,
            is_ahead,
            t1_qpc,
            prep_start_qpc,
            t2_qpc,
            spans,
            overflowed,
            upstream,
            attributed: AtomicBool::new(false),
        }
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct UpstreamOrdinalStats {
    pub up_qpc: u64,
    pub multi_pending_qpc: u64,
    pub single_pending_qpc: u64,
    pub single_pre_open_qpc: u64,
    pub single_open_qpc: u64,
    pub all_closed_qpc: u64,
    pub unmatched_qpc: u64,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct UpstreamReasonCounts {
    pub missing_meta: u64,
    pub empty_sub: u64,
    pub invalid_list: u64,
    pub coalesced_held: u64,
    pub held_no_meta: u64,
    pub secondary_send: u64,
    pub dup_refs_total: u64,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct OrdinalStats {
    pub count: u64,
    pub exposed_count: u64,
    pub unsent_qpc: u64,
    pub upstream_qpc: u64,
    pub prior_send_qpc: u64,
    pub tex_exposed_qpc: u64,
    pub copy_exposed_qpc: u64,
    pub other_exposed_qpc: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CorrelateOutcome {
    Hidden,
    HiddenMissingRecord,
    Attributed,
    NonTitle,
    UnknownOrigin,
    InvalidCalibration,
    MissingRecord,
    MissingTimestamps,
    Duplicate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowValidity {
    Valid,
    ValidZeroUnsent,
    Inconclusive,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ReferenceReconcile {
    pub title_attributed_us: u64,
    pub non_title_us: u64,
    pub unaccounted_us: u64,
    pub ref_unsent_us: u64,
    pub delta_us: i64,
    pub rounding_tol_us: u64,
    pub within_tolerance: bool,
    pub ref_cov_pct: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AttributionSummary {
    pub stage_total_qpc: [u64; N_PLACES],
    pub stage_exposed_qpc: [u64; N_PLACES],
    pub ecl_total_qpc: u64,
    pub total_unsent_qpc: u64,
    pub upstream_exposed_qpc: u64,
    pub prior_send_exposed_qpc: u64,
    pub unattributed_prep_qpc: u64,
    pub reconcile_err_qpc: u64,
    pub attributed_count: u64,
    pub hidden_count: u64,
    pub duplicate_skipped: u64,
    pub invalid_cal_count: u64,
    pub missing_record_count: u64,
    pub missing_hidden_count: u64,
    pub missing_t1_count: u64,
    pub unknown_origin_count: u64,
    pub non_title_present_count: u64,
    pub non_title_owner_count: u64,
    pub non_title_exposed_count: u64,
    pub non_title_uncalibrated_count: u64,
    pub non_title_unsent_qpc: u64,
    pub missing_unsent_qpc: u64,
    pub invalid_unsent_qpc: u64,
    pub invalid_gap_us: u64,
    pub span_overflow_count: u64,
    pub ordinals: [OrdinalStats; ORD_BUCKETS],
    // Sprint 33D.1: upstream readiness partition (independent of 33B StageSpan overflow).
    pub up_multi_pending_qpc: u64,
    pub up_single_pending_qpc: u64,
    pub up_single_pre_open_qpc: u64,
    pub up_single_open_qpc: u64,
    pub up_all_closed_qpc: u64,
    pub up_unmatched_qpc: u64,
    pub up_reconcile_err_qpc: u64,
    pub up_c1_close_dur_qpc: u64,
    pub up_matched_subs: u64,
    pub up_unmatched_subs: u64,
    pub up_reasons: UpstreamReasonCounts,
    pub up_ordinals: [UpstreamOrdinalStats; ORD_BUCKETS],
}

impl Default for AttributionSummary {
    fn default() -> Self {
        Self {
            stage_total_qpc: [0; N_PLACES],
            stage_exposed_qpc: [0; N_PLACES],
            ecl_total_qpc: 0,
            total_unsent_qpc: 0,
            upstream_exposed_qpc: 0,
            prior_send_exposed_qpc: 0,
            unattributed_prep_qpc: 0,
            reconcile_err_qpc: 0,
            attributed_count: 0,
            hidden_count: 0,
            duplicate_skipped: 0,
            invalid_cal_count: 0,
            missing_record_count: 0,
            missing_hidden_count: 0,
            missing_t1_count: 0,
            unknown_origin_count: 0,
            non_title_present_count: 0,
            non_title_owner_count: 0,
            non_title_exposed_count: 0,
            non_title_uncalibrated_count: 0,
            non_title_unsent_qpc: 0,
            missing_unsent_qpc: 0,
            invalid_unsent_qpc: 0,
            invalid_gap_us: 0,
            span_overflow_count: 0,
            ordinals: [OrdinalStats::default(); ORD_BUCKETS],
            up_multi_pending_qpc: 0,
            up_single_pending_qpc: 0,
            up_single_pre_open_qpc: 0,
            up_single_open_qpc: 0,
            up_all_closed_qpc: 0,
            up_unmatched_qpc: 0,
            up_reconcile_err_qpc: 0,
            up_c1_close_dur_qpc: 0,
            up_matched_subs: 0,
            up_unmatched_subs: 0,
            up_reasons: UpstreamReasonCounts::default(),
            up_ordinals: [UpstreamOrdinalStats::default(); ORD_BUCKETS],
        }
    }
}

#[inline]
fn interval_overlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> u64 {
    let lo = a_start.max(b_start);
    let hi = a_end.min(b_end);
    hi.saturating_sub(lo)
}

#[inline]
fn is_tex_stage(place: usize) -> bool {
    matches!(
        place,
        x if x == Place::MipsTrim as usize
            || x == Place::MipsOps as usize
            || x == Place::TexDrain as usize
            || x == Place::TexMirror as usize
            || x == Place::TextureSend as usize
    )
}

#[inline]
fn is_copy_stage(place: usize) -> bool {
    matches!(
        place,
        x if x == Place::CopySendRefs as usize
            || x == Place::SmallSend as usize
            || x == Place::PiecesSend as usize
    )
}

#[inline]
fn fmt_pct(pct: Option<f64>) -> String {
    match pct {
        Some(v) => format!("{v:.1}%"),
        None => "N/A".to_owned(),
    }
}

impl AttributionSummary {
    /// Title submission-count coverage: `(attributed + hidden) / total_title_and_unknown_seen`.
    /// Known non-title work (`Present`, `OwnerLanded`) is tracked separately and does not
    /// contaminate title coverage. Returns `None` when denominator is 0.
    pub(crate) fn sub_coverage_pct(&self) -> Option<f64> {
        let covered = self.attributed_count + self.hidden_count;
        let total = covered
            + self.missing_record_count
            + self.missing_hidden_count
            + self.invalid_cal_count
            + self.missing_t1_count
            + self.unknown_origin_count;
        if total == 0 { None } else { Some(covered as f64 * 100.0 / total as f64) }
    }

    /// Title unsent-time coverage: `title_attributed / (title_attributed + missing + invalid_cal_unsent)`.
    /// Returns `None` when denominator is zero (never fabricates 100%).
    pub(crate) fn unsent_time_coverage_pct(&self) -> Option<f64> {
        let denom = self.total_unsent_qpc + self.missing_unsent_qpc + self.invalid_unsent_qpc;
        if denom == 0 { None } else { Some(self.total_unsent_qpc as f64 * 100.0 / denom as f64) }
    }

    /// Reconcile attributed title + known non-title + missing unsent time against independently
    /// accumulated `cardzones` `gaps.unsent` (`ref_unsent_us`).
    ///
    /// Rounding tolerance: each positive unsent sample undergoes integer GPU->QPC and QPC->us
    /// conversion (at most 1 us rounding/truncation per sample), plus 2 us for aggregate sum
    /// truncation vs rounding. No arbitrary percentage tolerance is used.
    pub(crate) fn reconcile_against_reference(&self, qpc_hz: u64, ref_unsent_us: u64) -> ReferenceReconcile {
        let to_us = |qpc: u64| {
            if qpc_hz == 0 {
                0
            } else {
                ((u128::from(qpc) * 1_000_000 + u128::from(qpc_hz / 2)) / u128::from(qpc_hz)) as u64
            }
        };
        let title_attributed_us = to_us(self.total_unsent_qpc);
        let non_title_us = to_us(self.non_title_unsent_qpc);
        let unaccounted_us = to_us(self.missing_unsent_qpc).saturating_add(self.invalid_gap_us);
        let accounted_total = title_attributed_us
            .saturating_add(non_title_us)
            .saturating_add(unaccounted_us);
        let delta_us = accounted_total as i64 - ref_unsent_us as i64;
        let positive_samples = self
            .attributed_count
            .saturating_add(self.non_title_exposed_count)
            .saturating_add(self.missing_record_count)
            .saturating_add(self.missing_t1_count)
            .saturating_add(self.unknown_origin_count);
        let rounding_tol_us = positive_samples.saturating_add(2);
        let within_tolerance = delta_us.unsigned_abs() <= rounding_tol_us;
        let ref_cov_pct = if ref_unsent_us == 0 {
            None
        } else {
            Some((title_attributed_us + non_title_us) as f64 * 100.0 / ref_unsent_us as f64)
        };
        ReferenceReconcile {
            title_attributed_us,
            non_title_us,
            unaccounted_us,
            ref_unsent_us,
            delta_us,
            rounding_tol_us,
            within_tolerance,
            ref_cov_pct,
        }
    }

    /// Final measurement validity decision enforcing internal invariants AND independent
    /// reference reconciliation. Distinguishes a valid zero-unsent workload from missing data.
    pub(crate) fn validate(&self, qpc_hz: u64, ref_unsent_us: u64) -> WindowValidity {
        let title_covered = self.attributed_count + self.hidden_count;
        let structural_ok = title_covered > 0
            && self.invalid_cal_count == 0
            && self.missing_record_count == 0
            && self.missing_hidden_count == 0
            && self.missing_t1_count == 0
            && self.unknown_origin_count == 0
            && self.span_overflow_count == 0
            && self.reconcile_err_qpc == 0;
        if !structural_ok {
            return WindowValidity::Inconclusive;
        }
        let recon = self.reconcile_against_reference(qpc_hz, ref_unsent_us);
        if !recon.within_tolerance {
            return WindowValidity::Inconclusive;
        }
        if self.total_unsent_qpc == 0 && self.non_title_unsent_qpc == 0 && ref_unsent_us == 0 {
            WindowValidity::ValidZeroUnsent
        } else {
            WindowValidity::Valid
        }
    }

    /// Upstream readiness coverage: `(multi + single + all_closed) / upstream_exposed_qpc`.
    /// Returns `None` when `upstream_exposed_qpc == 0` (never fabricates 100%).
    pub(crate) fn upstream_coverage_pct(&self) -> Option<f64> {
        if self.upstream_exposed_qpc == 0 {
            None
        } else {
            let matched = self.up_multi_pending_qpc + self.up_single_pending_qpc + self.up_all_closed_qpc;
            Some(matched as f64 * 100.0 / self.upstream_exposed_qpc as f64)
        }
    }

    /// Sprint 33D.1: Independent upstream readiness validity decision.
    /// Does NOT depend on 33B `span_overflow_count` (since `U = [u0, min(gap_end, T1))` and
    /// `UpstreamReadiness` never read `StageSpan`s), while enforcing full timestamp, provenance,
    /// unmatched-upstream, internal QPC reconciliation, and independent reference reconciliation.
    pub(crate) fn validate_upstream(&self, qpc_hz: u64, ref_unsent_us: u64) -> WindowValidity {
        let title_covered = self.attributed_count + self.hidden_count;
        let up_sum = self
            .up_multi_pending_qpc
            .saturating_add(self.up_single_pending_qpc)
            .saturating_add(self.up_all_closed_qpc)
            .saturating_add(self.up_unmatched_qpc);
        let structural_ok = title_covered > 0
            && self.invalid_cal_count == 0
            && self.missing_record_count == 0
            && self.missing_hidden_count == 0
            && self.missing_t1_count == 0
            && self.unknown_origin_count == 0
            && self.up_reconcile_err_qpc == 0
            && self.up_unmatched_qpc == 0
            && up_sum == self.upstream_exposed_qpc;
        if !structural_ok {
            return WindowValidity::Inconclusive;
        }
        let recon = self.reconcile_against_reference(qpc_hz, ref_unsent_us);
        if !recon.within_tolerance {
            return WindowValidity::Inconclusive;
        }
        if self.upstream_exposed_qpc == 0 {
            WindowValidity::ValidZeroUnsent
        } else {
            WindowValidity::Valid
        }
    }

    // A mixed or metadata-less drain has no single T1. Never borrow a fallback
    // or let zero overlap hide this provenance failure in either validity gate.
    fn ambiguous_held(&mut self, rec: &SubTraceRecord) -> bool {
        match rec.upstream {
            Some(up) if up.coalesced => self.up_reasons.coalesced_held += 1,
            Some(up) if up.held_no_meta => self.up_reasons.held_no_meta += 1,
            _ => return false,
        }
        self.missing_t1_count += 1;
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn correlate_gap(
        &mut self,
        submission: u64,
        origin: SendOrigin,
        trace: Option<&SubTraceRecord>,
        reach_gpu: u64,
        start_gpu: u64,
        t2_gpu: u64,
        t1_qpc_fallback: u64,
        t2_qpc: u64,
        t3_qpc_fallback: u64,
        gpu_hz: u64,
        qpc_hz: u64,
    ) -> CorrelateOutcome {
        let has_gap = reach_gpu != 0 && start_gpu > reach_gpu;

        // 1. Known non-title provenance (`Present`, `OwnerLanded`): keep separate from title
        //    stages & ordinals, but preserve calibrated unsent time for reference reconciliation.
        if matches!(origin, SendOrigin::Present | SendOrigin::OwnerLanded) {
            if origin == SendOrigin::Present {
                self.non_title_present_count += 1;
            } else {
                self.non_title_owner_count += 1;
            }
            if has_gap {
                if t2_gpu != 0 && gpu_hz > 0 && qpc_hz > 0 {
                    let cut = t2_gpu.clamp(reach_gpu, start_gpu);
                    let unsent_ticks = cut - reach_gpu;
                    if unsent_ticks > 0 {
                        self.non_title_exposed_count += 1;
                        self.non_title_unsent_qpc += delta_gpu_to_qpc(unsent_ticks, gpu_hz, qpc_hz);
                    }
                } else if t2_gpu == 0 {
                    // Dedicated present_queue (`execute_own_present`): cardzones puts this in
                    // `gaps.unknown` rather than `gaps.unsent`; count explicitly without
                    // contaminating title calibration or reference reconciliation.
                    self.non_title_uncalibrated_count += 1;
                }
            }
            return CorrelateOutcome::NonTitle;
        }

        // 2. Unknown provenance: never silently exclude; always invalidates measurement.
        if origin == SendOrigin::Unknown {
            self.unknown_origin_count += 1;
            if has_gap && t2_gpu != 0 && gpu_hz > 0 && qpc_hz > 0 {
                let cut = t2_gpu.clamp(reach_gpu, start_gpu);
                let unsent_ticks = cut - reach_gpu;
                if unsent_ticks > 0 {
                    self.missing_unsent_qpc += delta_gpu_to_qpc(unsent_ticks, gpu_hz, qpc_hz);
                }
            }
            return CorrelateOutcome::UnknownOrigin;
        }

        // 3. Title submission (`SendOrigin::Title`).
        if !has_gap {
            return self.mark_hidden(submission, trace, t3_qpc_fallback);
        }

        if gpu_hz == 0 || qpc_hz == 0 || t2_gpu == 0 || t2_qpc == 0 {
            self.invalid_cal_count += 1;
            if gpu_hz > 0 {
                let gap_ticks = start_gpu - reach_gpu;
                let gap_us = ((u128::from(gap_ticks) * 1_000_000) / u128::from(gpu_hz)) as u64;
                self.invalid_gap_us += gap_us;
                if qpc_hz > 0 {
                    self.invalid_unsent_qpc += delta_gpu_to_qpc(gap_ticks, gpu_hz, qpc_hz);
                }
            }
            return CorrelateOutcome::InvalidCalibration;
        }

        let cut = t2_gpu.clamp(reach_gpu, start_gpu);
        let unsent_ticks = cut - reach_gpu;
        if unsent_ticks == 0 {
            return self.mark_hidden(submission, trace, t3_qpc_fallback);
        }

        let gap_len_qpc = delta_gpu_to_qpc(unsent_ticks, gpu_hz, qpc_hz);
        let skew_qpc = if t2_gpu > start_gpu {
            delta_gpu_to_qpc(t2_gpu - start_gpu, gpu_hz, qpc_hz)
        } else {
            0
        };
        let gap_end_qpc = t2_qpc.saturating_sub(skew_qpc);
        let gap_start_qpc = gap_end_qpc.saturating_sub(gap_len_qpc);
        let eff_gap_qpc = gap_end_qpc.saturating_sub(gap_start_qpc);

        let Some(rec) = trace.filter(|r| submission != 0 && r.submission == submission) else {
            self.missing_record_count += 1;
            self.missing_unsent_qpc += eff_gap_qpc;
            return CorrelateOutcome::MissingRecord;
        };
        if rec.attributed.swap(true, Ordering::Relaxed) {
            self.duplicate_skipped += 1;
            return CorrelateOutcome::Duplicate;
        }

        if self.ambiguous_held(rec) {
            self.missing_unsent_qpc += eff_gap_qpc;
            return CorrelateOutcome::MissingTimestamps;
        }
        let t1 = if rec.t1_qpc != 0 { rec.t1_qpc } else { t1_qpc_fallback };
        let t2 = if rec.t2_qpc != 0 { rec.t2_qpc } else { t2_qpc };
        let t3 = t3_qpc_fallback;
        if t1 == 0 || t2 == 0 || t1 > t2 {
            self.missing_t1_count += 1;
            self.missing_unsent_qpc += eff_gap_qpc;
            return CorrelateOutcome::MissingTimestamps;
        }

        if t3 >= t2 {
            self.ecl_total_qpc += t3 - t2;
        }
        if rec.overflowed > 0 {
            self.span_overflow_count += u64::from(rec.overflowed);
        }

        // Strict pre-T2 clipping: T2-T3 ExecuteCommandLists is never attributed to unsent gap.
        let clip_end = gap_end_qpc.min(t2);
        let clip_start = gap_start_qpc.min(clip_end);
        let gap_qpc = clip_end.saturating_sub(clip_start);

        // Incremental prep floor: for a second physical send in the same logical submission,
        // `prep_start` is >= prior physical send's T3, so neither prior stages nor prior ECL
        // can be attributed as preparation for this send.
        let prep_start = rec.prep_start_qpc.clamp(t1, t2);
        let upstream_qpc = interval_overlap(clip_start, clip_end, 0, t1);
        let prior_send_qpc = interval_overlap(clip_start, clip_end, t1, prep_start);
        let prep_window_qpc = interval_overlap(clip_start, clip_end, prep_start, t2);

        let mut sum_stage_exposed_qpc = 0u64;
        let mut tex_exposed_qpc = 0u64;
        let mut copy_exposed_qpc = 0u64;
        let mut other_exposed_qpc = 0u64;
        let mut prev_end = prep_start;
        for &sp in rec.spans.iter().take(MAX_SUB_SPANS) {
            let p = sp.place as usize;
            if p >= N_PLACES {
                continue;
            }
            let s_eff = sp.start_qpc.max(prev_end).max(prep_start);
            let e_eff = sp.end_qpc.min(t2);
            if e_eff <= s_eff {
                continue;
            }
            prev_end = e_eff;
            self.stage_total_qpc[p] += e_eff - s_eff;
            let ov = interval_overlap(clip_start, clip_end, s_eff, e_eff);
            if ov > 0 {
                self.stage_exposed_qpc[p] += ov;
                sum_stage_exposed_qpc += ov;
                if is_tex_stage(p) {
                    tex_exposed_qpc += ov;
                } else if is_copy_stage(p) {
                    copy_exposed_qpc += ov;
                } else {
                    other_exposed_qpc += ov;
                }
            }
        }

        let unattributed_prep_qpc = prep_window_qpc.saturating_sub(sum_stage_exposed_qpc);
        let reconciled_qpc = upstream_qpc
            .saturating_add(prior_send_qpc)
            .saturating_add(sum_stage_exposed_qpc)
            .saturating_add(unattributed_prep_qpc);
        self.reconcile_err_qpc += gap_qpc.abs_diff(reconciled_qpc);
        self.total_unsent_qpc += gap_qpc;
        self.upstream_exposed_qpc += upstream_qpc;
        self.prior_send_exposed_qpc += prior_send_qpc;
        self.unattributed_prep_qpc += unattributed_prep_qpc;
        self.attributed_count += 1;

        let ord_idx = (rec.ordinal.saturating_sub(1) as usize).min(ORD_BUCKETS - 1);
        let o = &mut self.ordinals[ord_idx];
        o.count += 1;
        o.exposed_count += 1;
        o.unsent_qpc += gap_qpc;
        o.upstream_qpc += upstream_qpc;
        o.prior_send_qpc += prior_send_qpc;
        o.tex_exposed_qpc += tex_exposed_qpc;
        o.copy_exposed_qpc += copy_exposed_qpc;
        o.other_exposed_qpc += other_exposed_qpc + unattributed_prep_qpc;

        // Sprint 33D.1: Partition `U = [u0, u1)` (`u1 = min(clip_end, t1)`) into exact
        // readiness states (`multi_pending`, `single_pending`, `all_closed`) or `unmatched`.
        if upstream_qpc > 0 {
            let u0 = clip_start.min(t1);
            let u1 = clip_end.min(t1);
            let uo = &mut self.up_ordinals[ord_idx];
            uo.up_qpc += upstream_qpc;
            match rec.upstream {
                Some(up) if up.is_usable(t1) => {
                    let c1 = up.c1_close_qpc;
                    let c2 = if up.valid_count >= 2 { up.c2_close_qpc } else { 0 };
                    let r1 = up.r1_open_qpc.clamp(c2, c1);
                    let multi = interval_overlap(u0, u1, 0, c2);
                    if multi != 0 && matches!(rec.ordinal, 2 | 3)
                        && let Some(ring) = crate::cardzones::lifecycle::active()
                    {
                        // Emit precisely the 33D clip, with its original calibration pair.
                        ring.push([9, submission, rec.logical_sub_id, u0, u1.min(c2), c2, up.valid_count as u64, t3]);
                        ring.push([10, submission, reach_gpu, start_gpu, t2_gpu, gpu_hz, t2_qpc, t1]);
                    }
                    let single = interval_overlap(u0, u1, c2, c1);
                    let single_pre = interval_overlap(u0, u1, c2, r1);
                    let single_open = interval_overlap(u0, u1, r1, c1);
                    let all_closed = interval_overlap(u0, u1, c1, t1);
                    let part_sum = multi.saturating_add(single).saturating_add(all_closed);
                    self.up_reconcile_err_qpc += upstream_qpc.abs_diff(part_sum);
                    self.up_multi_pending_qpc += multi;
                    self.up_single_pending_qpc += single;
                    self.up_single_pre_open_qpc += single_pre;
                    self.up_single_open_qpc += single_open;
                    self.up_all_closed_qpc += all_closed;
                    self.up_c1_close_dur_qpc += up.c1_close_dur_qpc;
                    self.up_matched_subs += 1;
                    self.up_reasons.dup_refs_total += u64::from(up.dup_refs);
                    uo.multi_pending_qpc += multi;
                    uo.single_pending_qpc += single;
                    uo.single_pre_open_qpc += single_pre;
                    uo.single_open_qpc += single_open;
                    uo.all_closed_qpc += all_closed;
                }
                Some(up) => {
                    self.up_unmatched_qpc += upstream_qpc;
                    self.up_unmatched_subs += 1;
                    uo.unmatched_qpc += upstream_qpc;
                    self.up_reasons.dup_refs_total += u64::from(up.dup_refs);
                    if up.empty_sub {
                        self.up_reasons.empty_sub += 1;
                    } else if up.secondary_physical_send {
                        self.up_reasons.secondary_send += 1;
                    } else {
                        self.up_reasons.invalid_list += 1;
                    }
                }
                None => {
                    self.up_unmatched_qpc += upstream_qpc;
                    self.up_unmatched_subs += 1;
                    uo.unmatched_qpc += upstream_qpc;
                    self.up_reasons.missing_meta += 1;
                }
            }
        }

        CorrelateOutcome::Attributed
    }

    fn mark_hidden(
        &mut self,
        submission: u64,
        trace: Option<&SubTraceRecord>,
        t3_qpc_fallback: u64,
    ) -> CorrelateOutcome {
        let Some(rec) = trace.filter(|r| submission != 0 && r.submission == submission) else {
            self.missing_hidden_count += 1;
            return CorrelateOutcome::HiddenMissingRecord;
        };
        if rec.attributed.swap(true, Ordering::Relaxed) {
            self.duplicate_skipped += 1;
            return CorrelateOutcome::Duplicate;
        }
        if self.ambiguous_held(rec) {
            return CorrelateOutcome::MissingTimestamps;
        }
        self.hidden_count += 1;
        if rec.overflowed > 0 {
            self.span_overflow_count += u64::from(rec.overflowed);
        }
        let t1 = rec.t1_qpc;
        let t2 = rec.t2_qpc;
        if t2 != 0 && t3_qpc_fallback >= t2 {
            self.ecl_total_qpc += t3_qpc_fallback - t2;
        }
        if t1 != 0 && t2 >= t1 {
            let prep_start = rec.prep_start_qpc.clamp(t1, t2);
            let mut prev_end = prep_start;
            for &sp in rec.spans.iter().take(MAX_SUB_SPANS) {
                let p = sp.place as usize;
                if p >= N_PLACES {
                    continue;
                }
                let s_eff = sp.start_qpc.max(prev_end).max(prep_start);
                let e_eff = sp.end_qpc.min(t2);
                if e_eff > s_eff {
                    prev_end = e_eff;
                    self.stage_total_qpc[p] += e_eff - s_eff;
                }
            }
        }
        let ord_idx = (rec.ordinal.saturating_sub(1) as usize).min(ORD_BUCKETS - 1);
        self.ordinals[ord_idx].count += 1;
        CorrelateOutcome::Hidden
    }
}

pub(crate) fn report_33b(frames: f64, s: &AttributionSummary, ref_unsent_us: u64) {
    let (tex_reused, tex_created_ok, tex_created_fail, tex_concurrent_init) =
        crate::texevents::take_drain_tex_stats();
    if s.attributed_count == 0
        && s.hidden_count == 0
        && s.non_title_present_count == 0
        && s.non_title_owner_count == 0
        && s.unknown_origin_count == 0
        && s.invalid_cal_count == 0
        && s.missing_record_count == 0
        && s.missing_hidden_count == 0
        && s.missing_t1_count == 0
    {
        return;
    }
    let qhz_u64 = qpc_hz();
    let qhz = qhz_u64.max(1) as f64;
    let to_ms_f = |qpc: u64| qpc as f64 * 1e3 / qhz / frames;

    let tracked_places = [
        Place::Lock,
        Place::Begin,
        Place::Steps,
        Place::Preludes,
        Place::OpenUses,
        Place::MipsTrim,
        Place::MipsOps,
        Place::TexDrain,
        Place::TexMirror,
        Place::CopySendRefs,
        Place::SmallSend,
        Place::SparseSend,
        Place::PoolHeapSend,
        Place::CardBefore,
        Place::Execute,
    ];
    let mut stage_parts: Vec<String> = Vec::with_capacity(tracked_places.len() + 4);
    let mut tex_exp_tot = 0u64;
    let mut copy_exp_tot = 0u64;
    for p in 0..N_PLACES {
        if is_tex_stage(p) {
            tex_exp_tot += s.stage_exposed_qpc[p];
        } else if is_copy_stage(p) {
            copy_exp_tot += s.stage_exposed_qpc[p];
        }
    }
    for &p in &tracked_places {
        let i = p as usize;
        let tot = to_ms_f(s.stage_total_qpc[i]);
        let exp = to_ms_f(s.stage_exposed_qpc[i]);
        if tot >= 0.005 || exp >= 0.005 {
            stage_parts.push(format!("{}={exp:.3}/{tot:.3}", PLACE_NAMES[i]));
        }
    }

    let sub_cov = fmt_pct(s.sub_coverage_pct());
    let time_cov = fmt_pct(s.unsent_time_coverage_pct());
    let ref_rec = s.reconcile_against_reference(qhz_u64, ref_unsent_us);
    let ref_cov = fmt_pct(ref_rec.ref_cov_pct);
    let valid_tag = match s.validate(qhz_u64, ref_unsent_us) {
        WindowValidity::Valid => "VALID",
        WindowValidity::ValidZeroUnsent => "VALID(zero_unsent)",
        WindowValidity::Inconclusive => "INCONCLUSIVE",
    };

    let ord_labels = ["sub1", "sub2", "sub3", "sub4", "sub5+"];
    let ord_parts: Vec<String> = (0..ORD_BUCKETS)
        .map(|i| {
            let o = s.ordinals[i];
            format!(
                "{}={:.3}ms(up={:.3},tex={:.3},cpy={:.3},oth={:.3},n={}/{})",
                ord_labels[i],
                to_ms_f(o.unsent_qpc),
                to_ms_f(o.upstream_qpc),
                to_ms_f(o.tex_exposed_qpc),
                to_ms_f(o.copy_exposed_qpc),
                to_ms_f(o.other_exposed_qpc),
                o.exposed_count,
                o.count,
            )
        })
        .collect();

    tracing::info!(
        "33b starvation (LARP_CARD_TIMES), ms/f over {frames:.0} frames [{valid_tag}]: \
         unsent={:.3} (up={:.3}, prior_send={:.3}, tex_exp={:.3}, copy_exp={:.3}, unattr_prep={:.3}, ecl_excl={:.3}, rec_err={:.4}) \
         non_title(pres={},owner={},uncal={},unsent={:.3}ms) \
         ref_unsent={:.3} (delta={:+.3}ms, tol={:.3}ms, ref_cov={ref_cov}) cov(sub={sub_cov},time={time_cov}) \
         [attr={} hid={} dup={} unk={} inv_cal={}({:.2}ms) miss_exp={} miss_hid={} miss_t1={} ovf={}] \
         drain_tex(reuse={tex_reused},create_ok={tex_created_ok},create_fail={tex_created_fail},concurrent_init={tex_concurrent_init}) | \
         stages(exp/tot): {}",
        to_ms_f(s.total_unsent_qpc),
        to_ms_f(s.upstream_exposed_qpc),
        to_ms_f(s.prior_send_exposed_qpc),
        to_ms_f(tex_exp_tot),
        to_ms_f(copy_exp_tot),
        to_ms_f(s.unattributed_prep_qpc),
        to_ms_f(s.ecl_total_qpc),
        to_ms_f(s.reconcile_err_qpc),
        s.non_title_present_count,
        s.non_title_owner_count,
        s.non_title_uncalibrated_count,
        to_ms_f(s.non_title_unsent_qpc),
        ref_unsent_us as f64 / 1000.0 / frames,
        ref_rec.delta_us as f64 / 1000.0 / frames,
        ref_rec.rounding_tol_us as f64 / 1000.0 / frames,
        s.attributed_count,
        s.hidden_count,
        s.duplicate_skipped,
        s.unknown_origin_count,
        s.invalid_cal_count,
        s.invalid_gap_us as f64 / 1000.0 / frames,
        s.missing_record_count,
        s.missing_hidden_count,
        s.missing_t1_count,
        s.span_overflow_count,
        if stage_parts.is_empty() { "none".to_owned() } else { stage_parts.join(" ") },
    );
    tracing::info!(
        "33b ordinals (LARP_CARD_TIMES), ms/f over {frames:.0} frames: {}",
        ord_parts.join(" | "),
    );

    let up_valid_tag = match s.validate_upstream(qhz_u64, ref_unsent_us) {
        WindowValidity::Valid => "VALID",
        WindowValidity::ValidZeroUnsent => "VALID(zero_up)",
        WindowValidity::Inconclusive => "INCONCLUSIVE",
    };
    let up_cov = fmt_pct(s.upstream_coverage_pct());
    let up_ord_parts: Vec<String> = (0..ORD_BUCKETS)
        .map(|i| {
            let u = s.up_ordinals[i];
            format!(
                "{}={:.3}ms(multi={:.3},single={:.3}[pre={:.3},open={:.3}],closed={:.3},unm={:.3})",
                ord_labels[i],
                to_ms_f(u.up_qpc),
                to_ms_f(u.multi_pending_qpc),
                to_ms_f(u.single_pending_qpc),
                to_ms_f(u.single_pre_open_qpc),
                to_ms_f(u.single_open_qpc),
                to_ms_f(u.all_closed_qpc),
                to_ms_f(u.unmatched_qpc),
            )
        })
        .collect();
    tracing::info!(
        "33d upstream (LARP_CARD_TIMES), ms/f over {frames:.0} frames [{up_valid_tag}]: \
         up={:.3} (multi_pending={:.3}, single_pending={:.3} [pre_open={:.3}, open={:.3}], all_closed={:.3}, unmatched={:.3}, rec_err={:.4}, c1_close={:.3}) \
         cov={up_cov} [matched={} unm={} reasons(miss_meta={},empty={},inv_list={},coal={},held_nometa={},sec_send={},dups={})]",
        to_ms_f(s.upstream_exposed_qpc),
        to_ms_f(s.up_multi_pending_qpc),
        to_ms_f(s.up_single_pending_qpc),
        to_ms_f(s.up_single_pre_open_qpc),
        to_ms_f(s.up_single_open_qpc),
        to_ms_f(s.up_all_closed_qpc),
        to_ms_f(s.up_unmatched_qpc),
        to_ms_f(s.up_reconcile_err_qpc),
        to_ms_f(s.up_c1_close_dur_qpc),
        s.up_matched_subs,
        s.up_unmatched_subs,
        s.up_reasons.missing_meta,
        s.up_reasons.empty_sub,
        s.up_reasons.invalid_list,
        s.up_reasons.coalesced_held,
        s.up_reasons.held_no_meta,
        s.up_reasons.secondary_send,
        s.up_reasons.dup_refs_total,
    );
    tracing::info!(
        "33d ordinals (LARP_CARD_TIMES), ms/f over {frames:.0} frames: {}",
        up_ord_parts.join(" | "),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_gap_clips_and_sums_exactly() {
        let gpu_hz = 1_000_000_000u64; // 1 tick = 1 ns
        let qpc_hz = 10_000_000u64; // 1 tick = 100 ns
        // GPU idle gap: [1000 ms, 1200 ms] = 200 ms.
        let t0 = 1_000_000_000u64;
        let t4 = 1_200_000_000u64;
        // Submission T2 at 1120 ms GPU, T1 30 ms earlier (1090 ms), T3 15 ms later (1135 ms).
        let t2_gpu = 1_120_000_000u64;
        let t2_qpc = 50_000_000u64;
        let t1_qpc = t2_qpc - 300_000; // 30 ms
        let t3_qpc = t2_qpc + 150_000; // 15 ms
        let bd = classify_gap(t0, t4, t2_gpu, t1_qpc, t2_qpc, t3_qpc, gpu_hz, qpc_hz);
        assert!(bd.cal_ok);
        assert!((bd.gap_ms - 200.0).abs() < 1e-6);
        assert!((bd.t0_t1_ms - 90.0).abs() < 1e-3);
        assert!((bd.t1_t2_ms - 30.0).abs() < 1e-3);
        assert!((bd.t2_t3_ms - 15.0).abs() < 1e-3);
        assert!((bd.t3_t4_ms - 65.0).abs() < 1e-3);
        let sum = bd.t0_t1_ms + bd.t1_t2_ms + bd.t2_t3_ms + bd.t3_t4_ms;
        assert!((sum - bd.gap_ms).abs() < 1e-6);
    }

    #[test]
    fn classify_gap_clips_overlapped_prep_before_t0() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let t0 = 1_000_000_000u64;
        let t4 = 1_150_000_000u64;
        // Submission started prep 50 ms before T0, called ECL 10 ms after T0, ECL took 5 ms.
        let t2_gpu = 1_010_000_000u64;
        let t2_qpc = 50_000_000u64;
        let t1_qpc = t2_qpc - 600_000; // 60 ms raw prep (50 ms overlapped, 10 ms exposed)
        let t3_qpc = t2_qpc + 50_000; // 5 ms ECL
        let bd = classify_gap(t0, t4, t2_gpu, t1_qpc, t2_qpc, t3_qpc, gpu_hz, qpc_hz);
        assert!(bd.cal_ok);
        assert!((bd.t0_t1_ms - 0.0).abs() < 1e-6);
        assert!((bd.t1_t2_ms - 10.0).abs() < 1e-3);
        assert!((bd.t2_t3_ms - 5.0).abs() < 1e-3);
        assert!((bd.t3_t4_ms - 135.0).abs() < 1e-3);
        assert!((bd.prep_raw_ms - 60.0).abs() < 1e-3);
        assert!(bd.ecl_known);
    }

    #[test]
    fn classify_gap_marks_missing_t3_as_unknown() {
        let bd = classify_gap(1_000_000_000, 1_150_000_000, 1_010_000_000, 49_000_000, 50_000_000, 0, 1_000_000_000, 10_000_000);
        assert!(bd.cal_ok);
        assert!(!bd.ecl_known);
    }

    fn make_trace(
        submission: u64,
        ordinal: u32,
        t1_qpc: u64,
        t2_qpc: u64,
        stages: &[(Place, u64, u64)],
    ) -> SubTraceRecord {
        make_trace_full(submission, submission, ordinal, false, t1_qpc, t1_qpc, t2_qpc, stages, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_trace_full(
        logical_sub_id: u64,
        submission: u64,
        ordinal: u32,
        is_ahead: bool,
        t1_qpc: u64,
        prep_start_qpc: u64,
        t2_qpc: u64,
        stages: &[(Place, u64, u64)],
        overflowed: u16,
    ) -> SubTraceRecord {
        let spans: Box<[StageSpan]> = stages
            .iter()
            .map(|&(place, s, e)| StageSpan { place: place as u8, start_qpc: s, end_qpc: e })
            .collect();
        SubTraceRecord::new(
            logical_sub_id,
            submission,
            0,
            1,
            ordinal,
            is_ahead,
            t1_qpc,
            prep_start_qpc,
            t2_qpc,
            spans,
            overflowed,
        )
    }

    #[test]
    fn starvation_33b_fully_gpu_hidden_prep() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        let rec = make_trace(
            1,
            1,
            100_000,
            130_000,
            &[(Place::TexDrain, 100_000, 120_000), (Place::CopySendRefs, 120_000, 130_000)],
        );
        let out = s.correlate_gap(1, SendOrigin::Title, Some(&rec), 1_000_000_000, 1_002_000_000, 900_000_000, 100_000, 130_000, 135_000, gpu_hz, qpc_hz);
        assert_eq!(out, CorrelateOutcome::Hidden);
        assert_eq!(s.hidden_count, 1);
        assert_eq!(s.attributed_count, 0);
        assert_eq!(s.total_unsent_qpc, 0);
        assert_eq!(s.stage_exposed_qpc[Place::TexDrain as usize], 0);
        assert_eq!(s.stage_total_qpc[Place::TexDrain as usize], 20_000);
        assert_eq!(s.stage_total_qpc[Place::CopySendRefs as usize], 10_000);
        assert_eq!(s.ordinals[0].count, 1);
        assert_eq!(s.ordinals[0].exposed_count, 0);
        assert_eq!(s.validate(qpc_hz, 0), WindowValidity::ValidZeroUnsent);
    }

    #[test]
    fn starvation_33b_fully_exposed_prep() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        let rec = make_trace(
            2,
            1,
            100_000,
            130_000,
            &[(Place::TexDrain, 100_000, 115_000), (Place::SmallSend, 115_000, 130_000)],
        );
        let out = s.correlate_gap(2, SendOrigin::Title, Some(&rec), 1_000_000_000, 1_006_000_000, 1_005_000_000, 100_000, 130_000, 135_000, gpu_hz, qpc_hz);
        assert_eq!(out, CorrelateOutcome::Attributed);
        assert_eq!(s.total_unsent_qpc, 50_000);
        assert_eq!(s.upstream_exposed_qpc, 20_000);
        assert_eq!(s.stage_exposed_qpc[Place::TexDrain as usize], 15_000);
        assert_eq!(s.stage_exposed_qpc[Place::SmallSend as usize], 15_000);
        assert_eq!(s.unattributed_prep_qpc, 0);
        assert_eq!(s.reconcile_err_qpc, 0);
        assert_eq!(s.ecl_total_qpc, 5_000);
        assert_eq!(s.validate(qpc_hz, 5_000), WindowValidity::Valid);
    }

    #[test]
    fn starvation_33b_partial_interval_overlap() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        let rec = make_trace(
            3,
            2,
            100_000,
            140_000,
            &[
                (Place::Lock, 100_000, 110_000),
                (Place::TexDrain, 110_000, 130_000),
                (Place::CardBefore, 130_000, 140_000),
            ],
        );
        let out = s.correlate_gap(3, SendOrigin::Title, Some(&rec), 1_000_000_000, 1_003_000_000, 1_002_000_000, 100_000, 140_000, 145_000, gpu_hz, qpc_hz);
        assert_eq!(out, CorrelateOutcome::Attributed);
        assert_eq!(s.upstream_exposed_qpc, 0);
        assert_eq!(s.stage_exposed_qpc[Place::Lock as usize], 0);
        assert_eq!(s.stage_exposed_qpc[Place::TexDrain as usize], 10_000);
        assert_eq!(s.stage_exposed_qpc[Place::CardBefore as usize], 10_000);
        assert_eq!(s.stage_total_qpc[Place::TexDrain as usize], 20_000);
        assert_eq!(s.reconcile_err_qpc, 0);
    }

    #[test]
    fn starvation_33b_early_sub_zero_exposure_and_later_sub_exposed() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        let r1 = make_trace(10, 1, 100_000, 110_000, &[(Place::TexDrain, 100_000, 110_000)]);
        assert_eq!(
            s.correlate_gap(10, SendOrigin::Title, Some(&r1), 1_000_000_000, 1_001_000_000, 999_000_000, 100_000, 110_000, 112_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Hidden
        );
        let r2 = make_trace(11, 6, 200_000, 215_000, &[(Place::CopySendRefs, 200_000, 215_000)]);
        assert_eq!(
            s.correlate_gap(11, SendOrigin::Title, Some(&r2), 2_000_000_000, 2_002_000_000, 2_001_500_000, 200_000, 215_000, 217_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Attributed
        );
        assert_eq!(s.ordinals[0].count, 1);
        assert_eq!(s.ordinals[0].exposed_count, 0);
        assert_eq!(s.ordinals[0].unsent_qpc, 0);
        assert_eq!(s.ordinals[4].count, 1);
        assert_eq!(s.ordinals[4].exposed_count, 1);
        assert_eq!(s.ordinals[4].copy_exposed_qpc, 15_000);
    }

    #[test]
    fn starvation_33b_invalid_calibration_and_missing_timestamps() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        assert_eq!(
            s.correlate_gap(20, SendOrigin::Title, None, 1_000_000_000, 1_005_000_000, 1_003_000_000, 100_000, 110_000, 112_000, 0, qpc_hz),
            CorrelateOutcome::InvalidCalibration
        );
        assert_eq!(
            s.correlate_gap(21, SendOrigin::Title, None, 1_000_000_000, 1_005_000_000, 0, 100_000, 110_000, 112_000, gpu_hz, qpc_hz),
            CorrelateOutcome::InvalidCalibration
        );
        assert_eq!(
            s.correlate_gap(99, SendOrigin::Title, None, 1_000_000_000, 1_005_000_000, 1_003_000_000, 100_000, 110_000, 112_000, gpu_hz, qpc_hz),
            CorrelateOutcome::MissingRecord
        );
        let r_no_t1 = make_trace(22, 1, 0, 110_000, &[]);
        assert_eq!(
            s.correlate_gap(22, SendOrigin::Title, Some(&r_no_t1), 1_000_000_000, 1_005_000_000, 1_003_000_000, 0, 110_000, 112_000, gpu_hz, qpc_hz),
            CorrelateOutcome::MissingTimestamps
        );
        assert_eq!(s.invalid_cal_count, 2);
        assert_eq!(s.missing_record_count, 1);
        assert_eq!(s.missing_t1_count, 1);
        assert_eq!(s.attributed_count, 0);
        assert_eq!(s.total_unsent_qpc, 0);
        assert_eq!(s.validate(qpc_hz, 0), WindowValidity::Inconclusive);
    }

    #[test]
    fn starvation_33b_duplicate_attribution_prevented() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        let rec = make_trace(30, 1, 100_000, 120_000, &[(Place::MipsOps, 100_000, 120_000)]);
        assert_eq!(
            s.correlate_gap(30, SendOrigin::Title, Some(&rec), 1_000_000_000, 1_003_000_000, 1_002_000_000, 100_000, 120_000, 125_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Attributed
        );
        assert_eq!(
            s.correlate_gap(30, SendOrigin::Title, Some(&rec), 1_003_000_000, 1_006_000_000, 1_005_000_000, 100_000, 120_000, 125_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Duplicate
        );
        assert_eq!(s.attributed_count, 1);
        assert_eq!(s.duplicate_skipped, 1);
        assert_eq!(s.stage_exposed_qpc[Place::MipsOps as usize], 20_000);
        assert_eq!(s.ordinals[0].count, 1);
    }

    #[test]
    fn starvation_33b_nonnegative_reconciliation_and_ecl_exclusion() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        let rec = make_trace(
            40,
            3,
            100_000,
            130_000,
            &[(Place::TexMirror, 105_000, 120_000), (Place::Execute, 115_000, 145_000)],
        );
        let out = s.correlate_gap(40, SendOrigin::Title, Some(&rec), 1_000_000_000, 1_005_000_000, 1_004_000_000, 100_000, 130_000, 145_000, gpu_hz, qpc_hz);
        assert_eq!(out, CorrelateOutcome::Attributed);
        assert_eq!(s.total_unsent_qpc, 40_000);
        assert_eq!(s.upstream_exposed_qpc, 10_000);
        assert_eq!(s.unattributed_prep_qpc, 5_000);
        assert_eq!(s.stage_exposed_qpc[Place::TexMirror as usize], 15_000);
        assert_eq!(s.stage_exposed_qpc[Place::Execute as usize], 10_000);
        assert_eq!(s.ecl_total_qpc, 15_000);
        let sum_stages: u64 = s.stage_exposed_qpc.iter().sum();
        assert_eq!(s.upstream_exposed_qpc + sum_stages + s.unattributed_prep_qpc, s.total_unsent_qpc);
        assert_eq!(s.reconcile_err_qpc, 0);
    }

    // ----- Sprint 33B.1 required offline tests (1..10) -----

    #[test]
    fn starvation_33b1_more_than_512_records_before_one_drain() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let n = 600u64;
        let records: Vec<SubTraceRecord> = (1..=n)
            .map(|id| make_trace(id, ((id - 1) % 8 + 1) as u32, id * 100_000, id * 100_000 + 10_000, &[(Place::TexDrain, id * 100_000, id * 100_000 + 10_000)]))
            .collect();
        let mut s = AttributionSummary::default();
        for rec in &records {
            let base = rec.submission * 10_000_000;
            let out = s.correlate_gap(
                rec.submission,
                SendOrigin::Title,
                Some(rec),
                base,
                base + 2_000_000,
                base + 1_000_000,
                rec.t1_qpc,
                rec.t2_qpc,
                rec.t2_qpc + 1_000,
                gpu_hz,
                qpc_hz,
            );
            assert_eq!(out, CorrelateOutcome::Attributed);
        }
        assert_eq!(s.attributed_count, n);
        assert_eq!(s.missing_record_count, 0);
        assert_eq!(s.total_unsent_qpc, n * 10_000);
        assert_eq!(s.validate(qpc_hz, n * 1_000), WindowValidity::Valid);
    }

    #[test]
    fn starvation_33b1_synthetic_1200_submission_window() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let frames = 150u64;
        let subs_per_frame = 8u64;
        let total = frames * subs_per_frame; // 1,200 submissions
        let mut s = AttributionSummary::default();
        let mut ref_unsent_us = 0u64;
        for i in 0..total {
            let sub = i + 1;
            let ord = (i % subs_per_frame + 1) as u32;
            let t1 = sub * 100_000;
            let t2 = t1 + 12_000; // 1.2 ms prep
            let rec = make_trace(sub, ord, t1, t2, &[(Place::TexDrain, t1, t1 + 7_000), (Place::CopySendRefs, t1 + 7_000, t2)]);
            let base = sub * 10_000_000;
            let exposed = ord <= 2;
            let t2_gpu = if exposed { base + 2_000_000 } else { base - 500_000 };
            if exposed {
                ref_unsent_us += 2_000;
            }
            let out = s.correlate_gap(sub, SendOrigin::Title, Some(&rec), base, base + 2_500_000, t2_gpu, t1, t2, t2 + 1_000, gpu_hz, qpc_hz);
            assert_eq!(out, if exposed { CorrelateOutcome::Attributed } else { CorrelateOutcome::Hidden });
        }
        assert_eq!(s.attributed_count, 300);
        assert_eq!(s.hidden_count, 900);
        assert_eq!(s.sub_coverage_pct(), Some(100.0));
        assert_eq!(s.unsent_time_coverage_pct(), Some(100.0));
        let recon = s.reconcile_against_reference(qpc_hz, ref_unsent_us);
        assert_eq!(recon.delta_us, 0);
        assert_eq!(recon.ref_cov_pct, Some(100.0));
        assert_eq!(s.validate(qpc_hz, ref_unsent_us), WindowValidity::Valid);
    }

    #[test]
    fn starvation_33b1_interleaved_untracked_submission_ids() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let records: Vec<SubTraceRecord> = (0..100u64)
            .map(|k| {
                let id = 1 + k * 17;
                make_trace(id, 1, id * 50_000, id * 50_000 + 10_000, &[(Place::SmallSend, id * 50_000, id * 50_000 + 10_000)])
            })
            .collect();
        let mut s = AttributionSummary::default();
        for rec in &records {
            let base = rec.submission * 10_000_000;
            let out = s.correlate_gap(rec.submission, SendOrigin::Title, Some(rec), base, base + 2_000_000, base + 1_000_000, rec.t1_qpc, rec.t2_qpc, rec.t2_qpc + 500, gpu_hz, qpc_hz);
            assert_eq!(out, CorrelateOutcome::Attributed);
        }
        assert_eq!(s.attributed_count, 100);
        assert_eq!(s.missing_record_count, 0);
        assert_eq!(s.validate(qpc_hz, 100 * 1_000), WindowValidity::Valid);
    }

    #[test]
    fn starvation_33b1_delayed_landing_across_reporting_boundaries() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let delayed = std::sync::Arc::new(make_trace(
            1,
            1,
            100_000,
            120_000,
            &[(Place::TexDrain, 100_000, 120_000)],
        ));
        let mut w1 = AttributionSummary::default();
        for id in 2..=601u64 {
            let r = make_trace(id, 1, id * 50_000, id * 50_000 + 5_000, &[(Place::Lock, id * 50_000, id * 50_000 + 5_000)]);
            let _ = w1.correlate_gap(id, SendOrigin::Title, Some(&r), id * 10_000_000, id * 10_000_000 + 1_000_000, id * 10_000_000 + 500_000, r.t1_qpc, r.t2_qpc, r.t2_qpc + 200, gpu_hz, qpc_hz);
        }
        assert_eq!(w1.attributed_count, 600);
        let mut w2 = AttributionSummary::default();
        let out = w2.correlate_gap(1, SendOrigin::Title, Some(delayed.as_ref()), 1_000_000_000, 1_003_000_000, 1_002_000_000, 100_000, 120_000, 125_000, gpu_hz, qpc_hz);
        assert_eq!(out, CorrelateOutcome::Attributed);
        assert_eq!(w2.stage_exposed_qpc[Place::TexDrain as usize], 20_000);
        assert_eq!(w2.validate(qpc_hz, 2_000), WindowValidity::Valid);
    }

    #[test]
    fn starvation_33b1_standalone_ahead_plus_main_no_double_count_or_ecl_leak() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let ahead = make_trace_full(
            77,
            100,
            1,
            true,
            100_000,
            100_000,
            120_000,
            &[(Place::TexDrain, 100_000, 120_000)],
            0,
        );
        let main = make_trace_full(
            77,
            101,
            1,
            false,
            100_000,
            125_000,
            135_000,
            &[
                (Place::TexDrain, 100_000, 120_000),
                (Place::Execute, 120_000, 125_000),
                (Place::SmallSend, 125_000, 135_000),
            ],
            0,
        );
        let mut s = AttributionSummary::default();
        assert_eq!(
            s.correlate_gap(100, SendOrigin::Title, Some(&ahead), 1_000_000_000, 1_003_000_000, 1_002_000_000, 100_000, 120_000, 125_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Attributed
        );
        assert_eq!(
            s.correlate_gap(101, SendOrigin::Title, Some(&main), 1_003_000_000, 1_005_000_000, 1_004_500_000, 100_000, 135_000, 138_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Attributed
        );
        assert_eq!(s.stage_total_qpc[Place::TexDrain as usize], 20_000);
        assert_eq!(s.stage_total_qpc[Place::SmallSend as usize], 10_000);
        assert_eq!(s.stage_total_qpc[Place::Execute as usize], 0);
        assert_eq!(s.stage_exposed_qpc[Place::Execute as usize], 0);
        assert_eq!(s.prior_send_exposed_qpc, 5_000);
        assert_eq!(s.unattributed_prep_qpc, 0);
        assert_eq!(s.reconcile_err_qpc, 0);
        assert_eq!(s.ecl_total_qpc, 8_000);
        assert_eq!(s.validate(qpc_hz, 3_500), WindowValidity::Valid);
    }

    #[test]
    fn starvation_33b1_merged_prelists_no_double_accounting() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let shared = std::sync::Arc::new(make_trace(
            50,
            2,
            100_000,
            125_000,
            &[(Place::TexDrain, 100_000, 115_000), (Place::CardBefore, 115_000, 125_000)],
        ));
        let mut s = AttributionSummary::default();
        assert_eq!(
            s.correlate_gap(50, SendOrigin::Title, Some(shared.as_ref()), 1_000_000_000, 1_003_000_000, 1_002_500_000, 100_000, 125_000, 127_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Attributed
        );
        assert_eq!(
            s.correlate_gap(50, SendOrigin::Title, Some(shared.as_ref()), 1_003_000_000, 1_004_000_000, 1_003_500_000, 100_000, 125_000, 127_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Duplicate
        );
        assert_eq!(s.stage_total_qpc[Place::TexDrain as usize], 15_000);
        assert_eq!(s.stage_total_qpc[Place::CardBefore as usize], 10_000);
        assert_eq!(s.attributed_count, 1);
        assert_eq!(s.duplicate_skipped, 1);
    }

    #[test]
    fn starvation_33b1_hidden_missing_record_and_explicit_overflow() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        assert_eq!(
            s.correlate_gap(60, SendOrigin::Title, None, 1_000_000_000, 1_001_000_000, 999_000_000, 0, 100_000, 101_000, gpu_hz, qpc_hz),
            CorrelateOutcome::HiddenMissingRecord
        );
        assert_eq!(s.missing_hidden_count, 1);
        assert_eq!(s.hidden_count, 0);
        assert_eq!(s.sub_coverage_pct(), Some(0.0));
        assert_eq!(s.validate(qpc_hz, 0), WindowValidity::Inconclusive);

        let mut s2 = AttributionSummary::default();
        let rec_ovf = make_trace_full(61, 61, 1, false, 100_000, 100_000, 110_000, &[(Place::Lock, 100_000, 110_000)], 3);
        assert_eq!(
            s2.correlate_gap(61, SendOrigin::Title, Some(&rec_ovf), 1_000_000_000, 1_002_000_000, 1_001_000_000, 100_000, 110_000, 111_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Attributed
        );
        assert_eq!(s2.span_overflow_count, 3);
        assert_eq!(s2.validate(qpc_hz, 1_000), WindowValidity::Inconclusive);
    }

    #[test]
    fn starvation_33b1_zero_denominator_coverage_is_na() {
        let empty = AttributionSummary::default();
        assert_eq!(empty.sub_coverage_pct(), None);
        assert_eq!(empty.unsent_time_coverage_pct(), None);
        assert_eq!(fmt_pct(empty.sub_coverage_pct()), "N/A");
        assert_eq!(fmt_pct(empty.unsent_time_coverage_pct()), "N/A");
        let rec = empty.reconcile_against_reference(10_000_000, 0);
        assert_eq!(rec.ref_cov_pct, None);
        assert_eq!(fmt_pct(rec.ref_cov_pct), "N/A");
        // Empty window with zero title observations is INCONCLUSIVE (not ValidZeroUnsent).
        assert_eq!(empty.validate(10_000_000, 0), WindowValidity::Inconclusive);
    }

    #[test]
    fn starvation_33b1_independent_reconciliation_against_reference_unsent() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        let r1 = make_trace(70, 1, 100_000, 120_000, &[(Place::TexDrain, 100_000, 120_000)]);
        assert_eq!(
            s.correlate_gap(70, SendOrigin::Title, Some(&r1), 1_000_000_000, 1_003_000_000, 1_002_000_000, 100_000, 120_000, 122_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Attributed
        );
        assert_eq!(
            s.correlate_gap(71, SendOrigin::Title, None, 2_000_000_000, 2_002_000_000, 2_001_500_000, 200_000, 215_000, 217_000, gpu_hz, qpc_hz),
            CorrelateOutcome::MissingRecord
        );
        let recon = s.reconcile_against_reference(qpc_hz, 3_500);
        assert_eq!(recon.title_attributed_us, 2_000);
        assert_eq!(recon.unaccounted_us, 1_500);
        assert_eq!(recon.delta_us, 0);
        let cov = recon.ref_cov_pct.unwrap();
        assert!((cov - (2000.0 * 100.0 / 3500.0)).abs() < 1e-6);
        let recon_mismatch = s.reconcile_against_reference(qpc_hz, 4_000);
        assert_eq!(recon_mismatch.delta_us, -500);
        assert!(!recon_mismatch.within_tolerance);
    }

    #[test]
    fn starvation_33b1_profiling_disabled_no_trace_activation() {
        assert!(!crate::cardzones::times());
        let _entry = crate::cardzones::enter_submit();
        let _sub = crate::submitzones::submission();
        crate::submitzones::to(Place::TexDrain);
        crate::submitzones::to(Place::CopySendRefs);
        assert!(crate::submitzones::snapshot_sub_trace(100_000).is_none());
    }

    // ----- Sprint 33B.2 required offline tests -----

    #[test]
    fn starvation_33b2_real_thread_local_trace_lifecycle_ahead_and_main() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        // Exercise the real thread-local SUB_TRACE state machine end-to-end:
        // begin_sub_trace -> stage transitions -> snapshot(T2_a) -> advance_prep_floor(T3_a)
        // -> subsequent stages -> snapshot(T2_b) -> end_sub_trace.
        crate::submitzones::begin_sub_trace(42, 100_000);
        crate::submitzones::push_sub_trace_qpc_for_test(Place::Lock, 100_000, 105_000);
        crate::submitzones::push_sub_trace_qpc_for_test(Place::TexDrain, 105_000, 120_000);
        let (lid_a, prep_a, spans_a, ovf_a) = crate::submitzones::snapshot_sub_trace(120_000).expect("ahead snapshot");
        assert_eq!(lid_a, 42);
        assert_eq!(prep_a, 100_000);
        assert_eq!(ovf_a, 0);
        assert_eq!(spans_a.len(), 2);

        // Preceding ahead ECL executes during [120_000, 126_000]; advance_prep_floor(T3_a = 126_000).
        crate::submitzones::push_sub_trace_qpc_for_test(Place::TexMirror, 120_000, 126_000);
        crate::submitzones::advance_prep_floor(126_000);
        // Subsequent main-send stages occur after T3_a:
        crate::submitzones::push_sub_trace_qpc_for_test(Place::SmallSend, 126_000, 134_000);
        crate::submitzones::push_sub_trace_qpc_for_test(Place::CardBefore, 134_000, 138_000);
        let (lid_b, prep_b, spans_b, ovf_b) = crate::submitzones::snapshot_sub_trace(138_000).expect("main snapshot");
        crate::submitzones::end_sub_trace();
        assert!(crate::submitzones::snapshot_sub_trace(140_000).is_none());

        assert_eq!(lid_b, 42);
        assert_eq!(prep_b, 126_000);
        assert_eq!(ovf_b, 0);
        // Preceding [120_000, 126_000] ECL window MUST NOT appear in spans_b!
        assert_eq!(spans_b.len(), 2);
        assert_eq!(spans_b[0].place, Place::SmallSend as u8);
        assert_eq!(spans_b[0].start_qpc, 126_000);
        assert_eq!(spans_b[1].place, Place::CardBefore as u8);

        let rec_a = SubTraceRecord::new(lid_a, 200, 0, 1, 1, true, 100_000, prep_a, 120_000, spans_a, ovf_a);
        let rec_b = SubTraceRecord::new(lid_b, 201, 0, 1, 1, false, 100_000, prep_b, 138_000, spans_b, ovf_b);
        let mut s = AttributionSummary::default();
        assert_eq!(
            s.correlate_gap(200, SendOrigin::Title, Some(&rec_a), 1_000_000_000, 1_003_000_000, 1_002_000_000, 100_000, 120_000, 126_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Attributed
        );
        assert_eq!(
            s.correlate_gap(201, SendOrigin::Title, Some(&rec_b), 1_003_000_000, 1_005_500_000, 1_004_800_000, 100_000, 138_000, 140_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Attributed
        );
        assert_eq!(s.stage_total_qpc[Place::Lock as usize], 5_000);
        assert_eq!(s.stage_total_qpc[Place::TexDrain as usize], 15_000);
        assert_eq!(s.stage_total_qpc[Place::TexMirror as usize], 0); // prior ECL never leaked!
        assert_eq!(s.stage_total_qpc[Place::SmallSend as usize], 8_000);
        assert_eq!(s.stage_total_qpc[Place::CardBefore as usize], 4_000);
        assert_eq!(s.prior_send_exposed_qpc, 6_000); // [120_000, 126_000] segregated cleanly
        assert_eq!(s.reconcile_err_qpc, 0);
        assert_eq!(s.validate(qpc_hz, 3_800), WindowValidity::Valid);
    }

    #[test]
    fn starvation_33b2_present_pq_fallback_owner_landed_and_mixed_window() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        // 1. Title submission (sub1): 2.0 ms exposed unsent gap.
        let t1 = make_trace(300, 1, 100_000, 120_000, &[(Place::TexDrain, 100_000, 120_000)]);
        assert_eq!(
            s.correlate_gap(300, SendOrigin::Title, Some(&t1), 1_000_000_000, 1_003_000_000, 1_002_000_000, 100_000, 120_000, 122_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Attributed
        );
        // 2. Ordinary dedicated presentation queue (`execute_own_present`, FG off): clock=0, submission=0.
        //    Does NOT add to `ref_unsent_us` (cardzones puts clock==0 into `gaps.unknown`),
        //    does NOT contaminate title ordinals, does NOT invalidate window.
        assert_eq!(
            s.correlate_gap(0, SendOrigin::Present, None, 1_005_000_000, 1_006_000_000, 0, 0, 0, 0, gpu_hz, qpc_hz),
            CorrelateOutcome::NonTitle
        );
        // 3. Graphics-queue presentation fallback (`execute_own`, FG off): calibrated clock != 0, 0.5 ms unsent.
        assert_eq!(
            s.correlate_gap(301, SendOrigin::Present, None, 1_010_000_000, 1_011_000_000, 1_010_500_000, 0, 200_000, 201_000, gpu_hz, qpc_hz),
            CorrelateOutcome::NonTitle
        );
        // 4. Intentionally excluded `OwnerLanded` (DLSS-FG): calibrated 0.3 ms unsent.
        assert_eq!(
            s.correlate_gap(302, SendOrigin::OwnerLanded, None, 1_020_000_000, 1_021_000_000, 1_020_300_000, 0, 300_000, 301_000, gpu_hz, qpc_hz),
            CorrelateOutcome::NonTitle
        );

        assert_eq!(s.attributed_count, 1);
        assert_eq!(s.ordinals[0].count, 1);
        assert_eq!(s.non_title_present_count, 2);
        assert_eq!(s.non_title_owner_count, 1);
        assert_eq!(s.non_title_uncalibrated_count, 1);
        assert_eq!(s.non_title_exposed_count, 2);
        assert_eq!(s.non_title_unsent_qpc, 8_000); // 500 us + 300 us
        assert_eq!(s.sub_coverage_pct(), Some(100.0));
        // Full graphics reference unsent = 2,000 us (title) + 800 us (calibrated non-title) = 2,800 us.
        let recon = s.reconcile_against_reference(qpc_hz, 2_800);
        assert_eq!(recon.title_attributed_us, 2_000);
        assert_eq!(recon.non_title_us, 800);
        assert_eq!(recon.delta_us, 0);
        assert_eq!(recon.ref_cov_pct, Some(100.0));
        assert_eq!(s.validate(qpc_hz, 2_800), WindowValidity::Valid);
    }

    #[test]
    fn starvation_33b2_unknown_origin_and_missing_title_invalidate() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        let t1 = make_trace(400, 1, 100_000, 120_000, &[(Place::Lock, 100_000, 120_000)]);
        assert_eq!(
            s.correlate_gap(400, SendOrigin::Title, Some(&t1), 1_000_000_000, 1_003_000_000, 1_002_000_000, 100_000, 120_000, 121_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Attributed
        );
        // Arbitrary unknown origin (`trace=None`) MUST NOT be silently excluded.
        assert_eq!(
            s.correlate_gap(401, SendOrigin::Unknown, None, 1_005_000_000, 1_006_000_000, 1_005_400_000, 0, 200_000, 201_000, gpu_hz, qpc_hz),
            CorrelateOutcome::UnknownOrigin
        );
        assert_eq!(s.unknown_origin_count, 1);
        assert_eq!(s.sub_coverage_pct(), Some(50.0));
        assert_eq!(s.validate(qpc_hz, 2_400), WindowValidity::Inconclusive);
    }

    #[test]
    fn starvation_33b2_reference_reconciliation_rounding_vs_material_mismatch() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        let t1 = make_trace(500, 1, 100_000, 120_000, &[(Place::TexDrain, 100_000, 120_000)]);
        assert_eq!(
            s.correlate_gap(500, SendOrigin::Title, Some(&t1), 1_000_000_000, 1_003_000_000, 1_002_000_000, 100_000, 120_000, 121_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Attributed
        );
        // 1 positive sample -> rounding_tol_us = 1 + 2 = 3 us.
        // 2 us conversion rounding delta is VALID.
        assert_eq!(s.validate(qpc_hz, 2_002), WindowValidity::Valid);
        // 50 us material mismatch (even though only 2.5% of 2,000 us) MUST be INCONCLUSIVE!
        assert_eq!(s.validate(qpc_hz, 2_050), WindowValidity::Inconclusive);
    }

    // ----- Sprint 33D.1 required offline tests -----

    fn make_trace_with_up(
        submission: u64,
        ordinal: u32,
        t1_qpc: u64,
        t2_qpc: u64,
        overflowed: u16,
        upstream: Option<UpstreamReadiness>,
    ) -> SubTraceRecord {
        SubTraceRecord::new_with_upstream(
            submission,
            submission,
            0,
            1,
            ordinal,
            false,
            t1_qpc,
            t1_qpc,
            t2_qpc,
            vec![StageSpan { place: Place::TexDrain as u8, start_qpc: t1_qpc, end_qpc: t2_qpc }].into_boxed_slice(),
            overflowed,
            upstream,
        )
    }

    #[test]
    fn upstream_33d1_single_list_multiple_lists_and_tied_closes() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64; // 10,000 ticks = 1 ms

        // 1) Single list: R1=50_000, C1=80_000, T1=100_000, T2=110_000.
        //    Unsent gap = 7 ms [40_000, 110_000] => U = [40_000, 100_000) = 60_000.
        //    Single valid list => multi_pending=0, single_pending=[40_000,80_000)=40_000 (pre=10_000, open=30_000), all_closed=[80_000,100_000)=20_000.
        let mut s1 = AttributionSummary::default();
        let up1 = UpstreamReadiness {
            valid_count: 1,
            c1_close_qpc: 80_000,
            c2_close_qpc: 0,
            r1_open_qpc: 50_000,
            c1_close_dur_qpc: 500,
            ..Default::default()
        };
        let r1 = make_trace_with_up(1, 2, 100_000, 110_000, 0, Some(up1));
        assert_eq!(
            s1.correlate_gap(1, SendOrigin::Title, Some(&r1), 1_000_000_000, 1_008_000_000, 1_007_000_000, 100_000, 110_000, 111_000, gpu_hz, qpc_hz),
            CorrelateOutcome::Attributed
        );
        assert_eq!(s1.up_multi_pending_qpc, 0);
        assert_eq!(s1.up_single_pending_qpc, 40_000);
        assert_eq!(s1.up_single_pre_open_qpc, 10_000);
        assert_eq!(s1.up_single_open_qpc, 30_000);
        assert_eq!(s1.up_all_closed_qpc, 20_000);
        assert_eq!(s1.up_reconcile_err_qpc, 0);
        assert_eq!(s1.validate_upstream(qpc_hz, 7_000), WindowValidity::Valid);

        // 2) Multiple lists (C2=60_000, R1=70_000, C1=90_000, T1=100_000):
        //    U = [40_000, 100_000) => multi=20_000, single=30_000 (pre=10_000, open=20_000), closed=10_000.
        let mut s2 = AttributionSummary::default();
        let up2 = UpstreamReadiness {
            valid_count: 4,
            c1_close_qpc: 90_000,
            c2_close_qpc: 60_000,
            r1_open_qpc: 70_000,
            ..Default::default()
        };
        let r2 = make_trace_with_up(2, 2, 100_000, 110_000, 0, Some(up2));
        s2.correlate_gap(2, SendOrigin::Title, Some(&r2), 1_000_000_000, 1_008_000_000, 1_007_000_000, 100_000, 110_000, 111_000, gpu_hz, qpc_hz);
        assert_eq!(s2.up_multi_pending_qpc, 20_000);
        assert_eq!(s2.up_single_pending_qpc, 30_000);
        assert_eq!(s2.up_single_pre_open_qpc, 10_000);
        assert_eq!(s2.up_single_open_qpc, 20_000);
        assert_eq!(s2.up_all_closed_qpc, 10_000);
        assert_eq!(s2.up_reconcile_err_qpc, 0);

        // 3) Tied closes (C2 == C1 == 80_000): single_pending MUST be 0, multi_pending = [40_000, 80_000) = 40_000.
        let mut s3 = AttributionSummary::default();
        let up3 = UpstreamReadiness {
            valid_count: 2,
            c1_close_qpc: 80_000,
            c2_close_qpc: 80_000,
            r1_open_qpc: 50_000,
            ..Default::default()
        };
        let r3 = make_trace_with_up(3, 3, 100_000, 110_000, 0, Some(up3));
        s3.correlate_gap(3, SendOrigin::Title, Some(&r3), 1_000_000_000, 1_008_000_000, 1_007_000_000, 100_000, 110_000, 111_000, gpu_hz, qpc_hz);
        assert_eq!(s3.up_multi_pending_qpc, 40_000);
        assert_eq!(s3.up_single_pending_qpc, 0);
        assert_eq!(s3.up_all_closed_qpc, 20_000);
        assert_eq!(s3.up_reconcile_err_qpc, 0);
    }

    #[test]
    fn upstream_33d1_gap_before_inside_and_after_recording() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let up = UpstreamReadiness { valid_count: 2, c1_close_qpc: 90_000, c2_close_qpc: 70_000, r1_open_qpc: 75_000, ..Default::default() };

        // Gap entirely after all lists closed: U = [92_000, 100_000) = 8_000.
        let mut s_after = AttributionSummary::default();
        let r_a = make_trace_with_up(10, 2, 100_000, 110_000, 0, Some(up));
        s_after.correlate_gap(10, SendOrigin::Title, Some(&r_a), 1_000_000_000, 1_002_000_000, 1_001_800_000, 100_000, 110_000, 111_000, gpu_hz, qpc_hz);
        assert_eq!(s_after.up_multi_pending_qpc, 0);
        assert_eq!(s_after.up_single_pending_qpc, 0);
        assert_eq!(s_after.up_all_closed_qpc, 8_000);

        // Gap entirely inside single_pending + all_closed: U = [80_000, 100_000) = 20_000.
        let mut s_mid = AttributionSummary::default();
        let r_m = make_trace_with_up(11, 2, 100_000, 110_000, 0, Some(up));
        s_mid.correlate_gap(11, SendOrigin::Title, Some(&r_m), 1_000_000_000, 1_003_500_000, 1_003_000_000, 100_000, 110_000, 111_000, gpu_hz, qpc_hz);
        assert_eq!(s_mid.up_multi_pending_qpc, 0);
        assert_eq!(s_mid.up_single_pending_qpc, 10_000);
        assert_eq!(s_mid.up_all_closed_qpc, 10_000);

        // Gap spanning before C2 through T1: U = [50_000, 100_000) = 50_000.
        let mut s_all = AttributionSummary::default();
        let r_all = make_trace_with_up(12, 2, 100_000, 110_000, 0, Some(up));
        s_all.correlate_gap(12, SendOrigin::Title, Some(&r_all), 1_000_000_000, 1_006_500_000, 1_006_000_000, 100_000, 110_000, 111_000, gpu_hz, qpc_hz);
        assert_eq!(s_all.up_multi_pending_qpc, 20_000);
        assert_eq!(s_all.up_single_pending_qpc, 20_000);
        assert_eq!(s_all.up_all_closed_qpc, 10_000);
        assert_eq!(s_all.up_reconcile_err_qpc, 0);
    }

    #[test]
    fn upstream_33d1_concurrent_recordings_no_double_counting_and_ordinal_reconciliation() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        // 8 concurrent lists closing at 60k, 62k, 65k, 68k, 70k, 72k, 75k (C2), 85k (C1).
        // Even with 8 overlapping workers, total attributed upstream time MUST equal U = 50_000 (never 8x).
        let up_sub2 = UpstreamReadiness { valid_count: 8, c2_close_qpc: 75_000, c1_close_qpc: 85_000, r1_open_qpc: 55_000, ..Default::default() };
        let up_sub3 = UpstreamReadiness { valid_count: 6, c2_close_qpc: 260_000, c1_close_qpc: 280_000, r1_open_qpc: 250_000, ..Default::default() };
        let r2 = make_trace_with_up(20, 2, 100_000, 110_000, 0, Some(up_sub2));
        let r3 = make_trace_with_up(21, 3, 300_000, 310_000, 0, Some(up_sub3));
        let mut s = AttributionSummary::default();
        s.correlate_gap(20, SendOrigin::Title, Some(&r2), 1_000_000_000, 1_006_500_000, 1_006_000_000, 100_000, 110_000, 111_000, gpu_hz, qpc_hz);
        s.correlate_gap(21, SendOrigin::Title, Some(&r3), 2_000_000_000, 2_006_500_000, 2_006_000_000, 300_000, 310_000, 311_000, gpu_hz, qpc_hz);
        assert_eq!(s.upstream_exposed_qpc, 100_000);
        // Ordinal sums must reconcile identically with window totals.
        let sum_multi: u64 = s.up_ordinals.iter().map(|o| o.multi_pending_qpc).sum();
        let sum_single: u64 = s.up_ordinals.iter().map(|o| o.single_pending_qpc).sum();
        let sum_closed: u64 = s.up_ordinals.iter().map(|o| o.all_closed_qpc).sum();
        let sum_unm: u64 = s.up_ordinals.iter().map(|o| o.unmatched_qpc).sum();
        assert_eq!(sum_multi, s.up_multi_pending_qpc);
        assert_eq!(sum_single, s.up_single_pending_qpc);
        assert_eq!(sum_closed, s.up_all_closed_qpc);
        assert_eq!(sum_unm, s.up_unmatched_qpc);
        assert_eq!(sum_multi + sum_single + sum_closed + sum_unm, s.upstream_exposed_qpc);
        assert_eq!(s.validate_upstream(qpc_hz, 12_000), WindowValidity::Valid);
    }

    #[test]
    fn upstream_33d1_empty_invalid_missing_coalesced_and_secondary_send_reasons() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        let cases = [
            (30, Some(UpstreamReadiness::empty())),
            (31, Some(UpstreamReadiness { valid_count: 1, invalid_count: 1, c1_close_qpc: 80_000, ..Default::default() })),
            (32, Some(UpstreamReadiness::coalesced_held())),
            (33, Some(UpstreamReadiness::held_without_meta())),
            (34, Some(UpstreamReadiness::secondary_send())),
            (35, None),
        ];
        for (id, up) in cases {
            let r = make_trace_with_up(id, 2, 100_000, 110_000, 0, up);
            s.correlate_gap(id, SendOrigin::Title, Some(&r), id * 10_000_000, id * 10_000_000 + 3_000_000, id * 10_000_000 + 2_000_000, 100_000, 110_000, 111_000, gpu_hz, qpc_hz);
        }
        // Mixed/missing held timing cannot define U. Keep their entire gaps in
        // missing time even when a plausible fallback timestamp was supplied.
        assert_eq!(s.missing_t1_count, 2);
        assert_eq!(s.missing_unsent_qpc, 40_000);
        assert_eq!(s.up_unmatched_subs, 4);
        assert_eq!(s.up_unmatched_qpc, 40_000);
        assert_eq!(s.reconcile_against_reference(qpc_hz, 12_000).delta_us, 0);
        assert_eq!(s.validate(qpc_hz, 12_000), WindowValidity::Inconclusive);
        assert_eq!(s.up_reasons.empty_sub, 1);
        assert_eq!(s.up_reasons.invalid_list, 1);
        assert_eq!(s.up_reasons.coalesced_held, 1);
        assert_eq!(s.up_reasons.held_no_meta, 1);
        assert_eq!(s.up_reasons.secondary_send, 1);
        assert_eq!(s.up_reasons.missing_meta, 1);
        assert_eq!(s.validate_upstream(qpc_hz, 12_000), WindowValidity::Inconclusive);
    }

    #[test]
    fn upstream_33d1_stage_overflow_keeps_33b_inconclusive_but_33d_valid() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let mut s = AttributionSummary::default();
        let up = UpstreamReadiness { valid_count: 3, c2_close_qpc: 70_000, c1_close_qpc: 85_000, r1_open_qpc: 60_000, ..Default::default() };
        // overflowed = 42 triggers 33B INCONCLUSIVE, but 33D upstream readiness is completely
        // independent of StageSpan truncation and MUST remain VALID.
        let r = make_trace_with_up(40, 2, 100_000, 110_000, 42, Some(up));
        s.correlate_gap(40, SendOrigin::Title, Some(&r), 1_000_000_000, 1_006_000_000, 1_005_000_000, 100_000, 110_000, 111_000, gpu_hz, qpc_hz);
        assert_eq!(s.span_overflow_count, 42);
        assert_eq!(s.validate(qpc_hz, 5_000), WindowValidity::Inconclusive);
        assert_eq!(s.validate_upstream(qpc_hz, 5_000), WindowValidity::Valid);
        assert_eq!(s.upstream_coverage_pct(), Some(100.0));
    }

    #[test]
    fn upstream_33d1_ahead_plus_main_no_double_upstream_attribution() {
        let gpu_hz = 1_000_000_000u64;
        let qpc_hz = 10_000_000u64;
        let up = UpstreamReadiness { valid_count: 2, c2_close_qpc: 70_000, c1_close_qpc: 90_000, r1_open_qpc: 60_000, ..Default::default() };
        // Ahead send claims `up` and attributes U = [60_000, 100_000) = 40_000.
        let ahead = SubTraceRecord::new_with_upstream(
            99, 50, 0, 1, 2, true, 100_000, 100_000, 110_000,
            vec![StageSpan { place: Place::TexDrain as u8, start_qpc: 100_000, end_qpc: 110_000 }].into_boxed_slice(),
            0, Some(up),
        );
        // Main send runs later in the same logical submission (`prep_start = 115_000`, `secondary_send`):
        // its gap [112_000, 125_000] starts after T1=100_000 => upstream_qpc = 0, zero double attribution!
        let main = SubTraceRecord::new_with_upstream(
            99, 51, 0, 1, 2, false, 100_000, 115_000, 125_000,
            vec![StageSpan { place: Place::SmallSend as u8, start_qpc: 115_000, end_qpc: 125_000 }].into_boxed_slice(),
            0, Some(UpstreamReadiness::secondary_send()),
        );
        let mut s = AttributionSummary::default();
        s.correlate_gap(50, SendOrigin::Title, Some(&ahead), 1_000_000_000, 1_006_000_000, 1_005_000_000, 100_000, 110_000, 115_000, gpu_hz, qpc_hz);
        s.correlate_gap(51, SendOrigin::Title, Some(&main), 1_006_000_000, 1_008_000_000, 1_007_300_000, 100_000, 125_000, 127_000, gpu_hz, qpc_hz);
        assert_eq!(s.up_matched_subs, 1);
        assert_eq!(s.up_unmatched_subs, 0);
        assert_eq!(s.upstream_exposed_qpc, 40_000);
        assert_eq!(s.validate_upstream(qpc_hz, 6_300), WindowValidity::Valid);
    }

    #[test]
    fn upstream_33d1_held_submit_disabled_noop() {
        assert!(!crate::cardzones::times());
        assert!(crate::cardzones::capture_held_meta().is_none());
        crate::cardzones::with_held_submit(None, false, || {
            assert_eq!(crate::cardzones::current_entry_qpc(), 0);
            assert!(crate::submitzones::snapshot_sub_trace(100_000).is_none());
        });
        assert_eq!(crate::cardzones::current_entry_qpc(), 0);
        let empty = crate::list::capture_upstream_readiness(&[], 100_000, 1, None);
        assert!(empty.empty_sub);
        assert_eq!(empty.valid_count, 0);
    }
}
