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

/// Current CPU QPC ticks.
#[inline]
pub(crate) fn qpc_now() -> u64 {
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
}
