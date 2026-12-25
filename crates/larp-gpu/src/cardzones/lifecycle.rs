//! Optional 34B sidecar. One record = eight little-endian u64s. No producer
//! waits for another producer or for disk. Only report() drains the ring.
use crate::hitch::{AttributionSummary, WindowValidity, qpc_hz, qpc_now};
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};
use std::{fs::File, io::Write};

type Event = [u64; 8];
const CAPACITY: usize = 131072;
const MAX_BYTES: u64 = 512 << 20;
static TRACE: OnceLock<Option<Trace>> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static TEST_RING: std::cell::Cell<Option<&'static Ring>> = const { std::cell::Cell::new(None) };
}

pub(crate) struct Ring {
    slots: Box<[[AtomicU64; 8]]>,
    head: AtomicU64,
    tail: AtomicU64,
    lost: AtomicU64,
}

impl Ring {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            slots: (0..cap).map(|_| Default::default()).collect(),
            head: AtomicU64::new(0),
            tail: AtomicU64::new(0),
            lost: AtomicU64::new(0),
        }
    }

    pub(crate) fn push(&self, event: Event) {
        let cap = self.slots.len() as u64;
        let Ok(i) = self.head.fetch_update(Relaxed, Relaxed, |h| {
            (h.wrapping_sub(self.tail.load(Acquire)) < cap).then_some(h + 1)
        }) else {
            self.lost.fetch_add(1, Relaxed);
            return;
        };
        let slot = &self.slots[(i % cap) as usize];
        for k in 1..8 {
            slot[k].store(event[k], Relaxed);
        }
        slot[0].store(event[0], Release);
    }

    // Single consumer. Stop at a reservation still being written. The report
    // marks the cut incomplete rather than reordering a gap past its footer.
    pub(crate) fn drain(&self, mut consume: impl FnMut(Event)) -> bool {
        let end = self.head.load(Relaxed);
        let mut i = self.tail.load(Relaxed);
        while i != end {
            let slot = &self.slots[i as usize % self.slots.len()];
            if slot[0].load(Acquire) == 0 {
                break;
            }
            consume(std::array::from_fn(|k| slot[k].load(Relaxed)));
            slot[0].store(0, Relaxed);
            i += 1;
        }
        self.tail.store(i, Release);
        i == end
    }
}

struct Trace {
    ring: Ring,
    output: Mutex<Option<(File, u64, Vec<u8>)>>,
}

fn append(data: &mut Vec<u8>, event: Event) {
    for word in event {
        data.extend_from_slice(&word.to_le_bytes());
    }
}

/// Called once at hook installation, before title work. Never replace evidence.
pub fn start() -> bool {
    TRACE.get_or_init(|| {
        if !super::times() {
            return None;
        }
        let path = std::env::var_os("LARP_REC_TRACE").filter(|p| !p.is_empty())?;
        let file = match File::create_new(path) {
            Ok(file) => file,
            Err(e) => {
                tracing::warn!("34B recording trace unavailable ({e})");
                return None;
            }
        };
        let ring = Ring::new(CAPACITY);
        ring.push([1, 34, std::process::id() as u64, qpc_hz(), qpc_now(), CAPACITY as u64, MAX_BYTES, 0]);
        Some(Trace { ring, output: Mutex::new(Some((file, 0, Vec::new()))) })
    }).is_some()
}

#[inline]
pub(crate) fn active() -> Option<&'static Ring> {
    #[cfg(test)]
    if let Some(ring) = TEST_RING.get() {
        return Some(ring);
    }
    TRACE.get()?.as_ref().map(|t| &t.ring)
}

// A scope stores its own start, even on nested invocations. None denotes
// frame_run_render_phases on the coordinator, never a guessed task enqueue.
pub struct Scope {
    ring: &'static Ring,
    kind: u64,
    id: u64,
    start: u64,
}

pub fn phase(id: Option<u32>) -> Option<Scope> {
    Some(Scope { ring: active()?, kind: if id.is_some() { 4 } else { 5 },
        id: id.unwrap_or(0) as u64, start: qpc_now() })
}

pub(crate) fn heap(host: u64) -> Option<Scope> {
    Some(Scope { ring: active()?, kind: 6, id: host, start: qpc_now() })
}

impl Drop for Scope {
    fn drop(&mut self) {
        let end = qpc_now();
        self.ring.push([self.kind, self.id, self.start, end, crate::host::thread_id() as u64, 0, 0, 0]);
    }
}

pub(crate) fn delivered(s: &super::Sending, batch: u64) {
    if let Some(ring) = active() && let Some(t) = &s.trace {
        let flags = u64::from(t.is_ahead) | (u64::from(t.upstream.is_some_and(|u| u.is_usable(t.t1_qpc))) << 1);
        ring.push([8, t.submission, t.logical_sub_id, t.frame_id, t.ordinal as u64, batch, t.t1_qpc, flags]);
    }
}

pub(super) fn report(s: &AttributionSummary, reference: u64, frames: u64, draws: u64) {
    let Some(Some(t)) = TRACE.get() else { return };
    let writer_begin = qpc_now();
    let mut guard = t.output.lock().unwrap_or_else(|e| e.into_inner());
    let Some((file, bytes, data)) = guard.as_mut() else { return };
    data.clear();
    let complete = t.ring.drain(|event| append(data, event));
    let lost = t.ring.lost.load(Relaxed);
    let valid = s.validate_upstream(qpc_hz(), reference) != WindowValidity::Inconclusive;
    let target = [s.up_ordinals[1].multi_pending_qpc, s.up_ordinals[2].multi_pending_qpc];
    let flags = u64::from(valid) | (u64::from(complete) << 1);
    let cut = qpc_now();
    append(data, [11, cut, frames, draws, target[0], target[1], lost, flags]);
    *bytes += data.len() as u64;
    if *bytes > MAX_BYTES || file.write_all(data).is_err() {
        tracing::warn!("34B trace stopped at size limit or write failure, incomplete capture");
        *guard = None;
    } else {
        tracing::info!("34B trace bytes={} lost={lost} complete={complete}", *bytes);
        // Carried by the next drain. Cover packing, synchronous I/O and logging
        // without adding a second write or changing the measured 33D window.
        t.ring.push([13, cut, writer_begin, qpc_now(), crate::host::thread_id() as u64, 0, 0, 0]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hitch::TEST_QPC;

    #[test]
    fn lifecycle_34b_nested_phases_and_winning_host() {
        static RING: std::sync::LazyLock<Ring> = std::sync::LazyLock::new(|| Ring::new(4));
        TEST_RING.set(Some(&RING));
        TEST_QPC.set(Some(10));
        let coordinator = phase(None);
        TEST_QPC.set(Some(20));
        let outer = phase(Some(7));
        TEST_QPC.set(Some(30));
        let inner = phase(Some(9));
        TEST_QPC.set(Some(40));
        let winner = heap(42);
        TEST_QPC.set(Some(50));
        drop(winner);
        TEST_QPC.set(Some(60));
        drop(inner);
        TEST_QPC.set(Some(70));
        drop(outer);
        TEST_QPC.set(Some(80));
        drop(coordinator);
        TEST_RING.set(None);
        TEST_QPC.set(None);
        let mut rows = Vec::new();
        assert!(RING.drain(|e| {
            assert_eq!(e[4], crate::host::thread_id() as u64);
            rows.push([e[0], e[1], e[2], e[3]]);
        }));
        assert_eq!(rows, [[6,42,40,50], [4,9,30,60], [4,7,20,70], [5,0,10,80]]);
    }

    #[test]
    fn lifecycle_34b_held_sends_and_clipped_gap() {
        use super::super::{self as zones, upstream_tests};
        use std::sync::atomic::AtomicU32;
        static RING: std::sync::LazyLock<Ring> = std::sync::LazyLock::new(|| Ring::new(8));
        TEST_RING.set(Some(&RING));
        let ord = AtomicU32::new(1);
        let held = upstream_tests::deferred(100);
        let id = held.logical_sub_id;
        let mut summary = AttributionSummary::default();
        for i in 0..2 {
            zones::with_held_submit(Some(held.clone()), false, || {
                let trace = upstream_tests::send(&ord, 65 + i, 120 + i, false);
                if i == 0 {
                    upstream_tests::correlate(&mut summary, &trace, 50);
                }
                delivered(&zones::Sending { trace: Some(trace), ..Default::default() }, 20 + i);
            });
        }
        TEST_RING.set(None);
        TEST_QPC.set(None);
        let mut rows = Vec::new();
        assert!(RING.drain(|e| rows.push(e)));
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0], [9, 65, id, 50, 70, 70, 2, 120]);
        assert_eq!(rows[1], [10, 65, 50, 120, 120, 1_000_000, 120, 100]);
        assert_eq!(&rows[2][4..], &[2, 20, 100, 2]);
        assert_eq!(&rows[3][4..], &[3, 21, 100, 0]);
        assert_eq!(rows[2][2], rows[3][2]);
    }

    #[test]
    #[ignore = "offline producer and report packing timings"]
    fn lifecycle_34b_scope_probe() {
        static RING: std::sync::LazyLock<Ring> = std::sync::LazyLock::new(|| Ring::new(32768));
        TEST_RING.set(Some(&RING));
        let mut bytes = Vec::with_capacity(32768 * 64);
        for label in ["phase", "member"] {
            let mut cost = Vec::new();
            let mut pack = Vec::new();
            for _ in 0..11 {
                let t = std::time::Instant::now();
                for i in 0..32768 {
                    if label == "phase" {
                        drop(phase(Some(i)));
                    } else {
                        RING.push([7, 100, i as u64, 0, 0, 0, 0, 0]);
                    }
                }
                cost.push(t.elapsed().as_nanos() / 32768);
                bytes.clear();
                let t = std::time::Instant::now();
                assert!(RING.drain(|e| append(&mut bytes, e)));
                pack.push(t.elapsed().as_micros());
                assert_eq!(std::hint::black_box(&bytes).len(), 32768 * 64);
            }
            cost.sort_unstable();
            pack.sort_unstable();
            eprintln!("34B {label} median_ns={} pack_32768_us={}", cost[5], pack[5]);
        }
        TEST_RING.set(None);
    }

    #[test]
    fn lifecycle_34b_bounded_concurrent_loss_and_reuse() {
        let ring = Ring::new(64);
        std::thread::scope(|scope| {
            for i in 1..=4 {
                let ring = &ring;
                scope.spawn(move || {
                    for j in 0..100 {
                        ring.push([i, j, i, j, i, j, i, j]);
                    }
                });
            }
        });
        let mut seen = std::collections::HashSet::new();
        assert!(ring.drain(|e| {
            assert!(seen.insert((e[0], e[1])));
            for k in 2..8 { assert_eq!(e[k], e[k % 2]); }
        }));
        assert_eq!((seen.len(), ring.lost.load(Relaxed)), (64, 336));
        ring.push([5; 8]);
        let mut bytes = Vec::new();
        assert!(ring.drain(|e| append(&mut bytes, e)));
        assert_eq!(bytes, 5u64.to_le_bytes().repeat(8));
    }
}
