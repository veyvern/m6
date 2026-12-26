//! Stream a single run directly when the input already proves its order and disjointness,
//! or coalesce overlapping upload-to-card buffer copies into a single barrier-free run by
//! clipping overwritten sub-ranges under exact last-writer-wins byte semantics.

use std::collections::BTreeMap;

/// Destination and source identity, byte offsets, length and accounting class.
pub(super) type Info = (usize, usize, u64, u64, u64, usize);

/// A trimmed/merged disjoint copy ready for direct barrier-free emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Coalesced {
    pub(super) orig: usize,
    pub(super) at: u64,
    pub(super) offset: u64,
    pub(super) len: u64,
}

pub(super) enum Runs {
    Direct(usize),
    Coalesced(Vec<Coalesced>),
    Indexed(Vec<Vec<usize>>),
}

// If already in emission order and disjoint, the input itself is the sole run.
// The destination offset must still increase across source changes.
fn linear(n: usize, info: &impl Fn(usize) -> Info) -> bool {
    let mut prev = None;
    for i in 0..n {
        let (dst, src, at, _, len, _) = info(i);
        let Some(end) = at.checked_add(len) else {
            return false;
        };
        if len == 0 || prev.is_some_and(|(d, s, e)| dst < d || (dst == d && (src < s || at < e))) {
            return false;
        }
        prev = Some((dst, src, end));
    }
    n != 0
}

/// Collapses an arbitrary batch of upload-to-card buffer copies into a single
/// pairwise-disjoint, barrier-free sequence with identical final destination
/// bytes (exact last-writer-wins), then merges strictly contiguous `(dst, src,
/// class, at, offset)` spans. Returns `None` on empty/overflowing spans,
/// `src == dst` aliasing, or excessive Swiss-cheese fragmentation so the caller
/// falls back cleanly to `copy_runs`.
pub(super) fn coalesce_disjoint(n: usize, info: &impl Fn(usize) -> Info) -> Option<Vec<Coalesced>> {
    if n < 2 {
        return None;
    }
    let mut dst_ids = crate::host::FastSet::default();
    for i in 0..n {
        let (dst, _, at, off, len, _) = info(i);
        if len == 0 || at.checked_add(len).is_none() || off.checked_add(len).is_none() {
            return None;
        }
        dst_ids.insert(dst);
    }
    for i in 0..n {
        let (_, src, _, _, _, _) = info(i);
        if dst_ids.contains(&src) {
            return None;
        }
    }

    let max_pieces = n.saturating_mul(2).saturating_add(64);
    let mut covered: crate::host::FastMap<usize, BTreeMap<u64, u64>> = Default::default();
    let mut pieces: Vec<(usize, usize, usize, u64, u64, u64, usize)> = Vec::with_capacity(n);
    let mut remove_keys: Vec<u64> = Vec::new();

    for i in (0..n).rev() {
        let (dst, src, at, off, len, class) = info(i);
        let end = at + len;
        let spans = covered.entry(dst).or_default();

        // Subtract already-covered intervals overlapping `[at, end)` in O(log K + overlaps).
        let mut cur = at;
        let mut merge_lo = at;
        let mut merge_hi = end;
        remove_keys.clear();

        if let Some((&ps, &pe)) = spans.range(..=at).next_back()
            && pe >= at
        {
            merge_lo = merge_lo.min(ps);
            if pe > at {
                if pe >= end {
                    // Completely overwritten by an already-emitted later copy.
                    continue;
                }
                cur = pe;
            }
            merge_hi = merge_hi.max(pe);
            remove_keys.push(ps);
        }
        for (&s, &e) in spans.range(at..=end) {
            if s > end {
                break;
            }
            if s > cur && cur < end {
                let piece_end = s.min(end);
                pieces.push((dst, src, class, cur, off + (cur - at), piece_end - cur, i));
                if pieces.len() > max_pieces {
                    return None;
                }
            }
            cur = cur.max(e);
            merge_hi = merge_hi.max(e);
            remove_keys.push(s);
        }
        if cur < end {
            pieces.push((dst, src, class, cur, off + (cur - at), end - cur, i));
            if pieces.len() > max_pieces {
                return None;
            }
        }
        for k in remove_keys.drain(..) {
            spans.remove(&k);
        }
        spans.insert(merge_lo, merge_hi);
    }

    if pieces.is_empty() {
        return Some(Vec::new());
    }

    // All surviving pieces are pairwise disjoint across every destination buffer,
    // so sorting by `(dst, src, class, at)` preserves exact semantics and exposes
    // every strictly contiguous `(src, dst)` merge opportunity across prior runs.
    pieces.sort_unstable_by_key(|&(dst, src, class, at, _, _, _)| (dst, src, class, at));
    let mut out = Vec::with_capacity(pieces.len());
    let mut prev = pieces[0];
    for cur in pieces.into_iter().skip(1) {
        if (prev.0, prev.1, prev.2) == (cur.0, cur.1, cur.2)
            && prev.3.checked_add(prev.5) == Some(cur.3)
            && prev.4.checked_add(prev.5) == Some(cur.4)
            && let Some(total) = prev.5.checked_add(cur.5)
        {
            prev.5 = total;
        } else {
            out.push(Coalesced { orig: prev.6, at: prev.3, offset: prev.4, len: prev.5 });
            prev = cur;
        }
    }
    out.push(Coalesced { orig: prev.6, at: prev.3, offset: prev.4, len: prev.5 });
    Some(out)
}

pub(super) fn prepare(
    n: usize,
    info: impl Fn(usize) -> Info,
    coalesce: bool,
    fallback: impl FnOnce() -> Vec<Vec<usize>>,
) -> Runs {
    if linear(n, &info) {
        Runs::Direct(n)
    } else if coalesce && let Some(merged) = coalesce_disjoint(n, &info) {
        Runs::Coalesced(merged)
    } else {
        Runs::Indexed(fallback())
    }
}

impl Runs {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Direct(_) => 1,
            Self::Coalesced(c) => usize::from(!c.is_empty()),
            Self::Indexed(r) => r.len(),
        }
    }
    pub(super) fn emit(
        &mut self,
        k: usize,
        info: impl Fn(usize) -> Info,
        batch: bool,
        copy: impl FnMut(usize, u64, u64, u64),
    ) {
        let _ = self.emit_timed(k, info, batch, false, copy);
    }

    /// Emits run `k`; when `timed` is true, returns nanoseconds spent in the
    /// indexed-run `sort_unstable_by_key` step.
    pub(super) fn emit_timed(
        &mut self,
        k: usize,
        info: impl Fn(usize) -> Info,
        batch: bool,
        timed: bool,
        mut copy: impl FnMut(usize, u64, u64, u64),
    ) -> u64 {
        match self {
            Self::Direct(n) => {
                send(0..*n, info, batch, copy);
                0
            }
            Self::Coalesced(merged) => {
                for c in merged.iter() {
                    copy(c.orig, c.at, c.offset, c.len);
                }
                0
            }
            Self::Indexed(r) => emit_timed_slice(&mut r[k], info, batch, timed, copy),
        }
    }
}

fn emit_timed_slice(
    run: &mut [usize],
    info: impl Fn(usize) -> Info,
    batch: bool,
    _timed: bool,
    copy: impl FnMut(usize, u64, u64, u64),
) -> u64 {
    #[cfg(feature = "perf-instrumentation")]
    let mut sort_ns = 0u64;
    #[cfg(not(feature = "perf-instrumentation"))]
    let sort_ns = 0;
    if batch && run.len() > 2 {
        #[cfg(feature = "perf-instrumentation")]
        let t = _timed.then(std::time::Instant::now);
        run.sort_unstable_by_key(|&i| {
            let c = info(i);
            (c.0, c.1, c.2)
        });
        #[cfg(feature = "perf-instrumentation")]
        if let Some(t) = t {
            sort_ns = t.elapsed().as_nanos() as u64;
        }
    }
    send(run.iter().copied(), info, batch, copy);
    sort_ns
}

// Fold adjacent source and destination spans only within the same barrier
// interval and accounting class. Never read the next descriptor twice.
fn send(
    indices: impl Iterator<Item = usize>,
    info: impl Fn(usize) -> Info,
    batch: bool,
    mut copy: impl FnMut(usize, u64, u64, u64),
) {
    if !batch {
        for i in indices {
            let c = info(i);
            copy(i, c.2, c.3, c.4);
        }
        return;
    }
    let mut it = indices;
    let Some(mut first) = it.next() else { return };
    let mut current = info(first);
    for i in it {
        let next = info(i);
        let (dst, src, at, off, len, class) = current;
        if (dst, src, class) == (next.0, next.1, next.5)
            && at.checked_add(len) == Some(next.2)
            && off.checked_add(len) == Some(next.3)
            && let Some(total) = len.checked_add(next.4)
        {
            current.4 = total;
        } else {
            copy(first, at, off, len);
            first = i;
            current = next;
        }
    }
    copy(first, current.2, current.3, current.4);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sequence(v: &[Info], fast: bool, batch: bool) -> Vec<Vec<(usize, u64)>> {
        let fallback = || super::super::copy_runs_core(v.len(), |i| (v[i].0, v[i].2, v[i].4));
        let mut p = if fast {
            prepare(v.len(), |i| v[i], false, fallback)
        } else {
            Runs::Indexed(fallback())
        };
        (0..p.len())
            .map(|k| {
                let mut ops = vec![];
                p.emit(k, |i| v[i], batch, |i, _, _, n| ops.push((i, n)));
                ops
            })
            .collect()
    }

    #[test]
    fn direct_only_for_disjoint_writes_in_emission_order() {
        let mut v = vec![
            (1, 1, 0, 0, 4, 0),
            (1, 1, 4, 4, 4, 0),
            (1, 1, 8, 8, 4, 1),
            (2, 1, 0, 0, 4, 0),
        ];
        assert!(linear(v.len(), &|i| v[i]));
        assert_eq!(sequence(&v, true, true), [vec![(0, 8), (2, 4), (3, 4)]]);
        assert_eq!(sequence(&v, true, false), sequence(&v, false, false));
        for bad in [
            (1, 1, 3, 4, 4, 0),
            (1, 0, 4, 4, 4, 0),
            (0, 1, 4, 4, 4, 0),
            (1, 1, 4, 4, 0, 0),
            (1, 1, u64::MAX, 4, 4, 0),
        ] {
            v[1] = bad;
            assert!(!linear(v.len(), &|i| v[i]));
        }
        assert_eq!(prepare(0, |_| unreachable!(), true, Vec::new).len(), 0);
    }

    #[test]
    fn direct_and_indexed_emission_agree() {
        let mut seed = 391u64;
        for trial in 0..1200 {
            let mut v = vec![];
            for i in 0..trial % 97 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let d = (seed >> 60) as usize % 3;
                let pos = match trial % 4 {
                    0 => i * 8,
                    1 => ((seed >> 30) % 4) * 7,
                    2 => 0,
                    _ => (seed >> 31) % 48,
                };
                let len = if trial % 4 == 3 { 1 + seed % 20 } else { 7 };
                v.push((d, 2, pos, i * 32, len, i as usize % 2));
            }
            for batch in [false, true] {
                assert_eq!(sequence(&v, true, batch), sequence(&v, false, batch));
            }
        }
    }

    #[test]
    fn direct_emission_preserves_order_and_source_gaps() {
        let mut v = Vec::new();
        for i in 0..512u64 {
            v.push((
                (i / 128) as usize,
                (i / 32) as usize,
                i * 4,
                i * 4 + i / 7,
                4,
                (i / 9) as usize % 2,
            ));
        }
        assert!(linear(v.len(), &|i| v[i]));
        for batch in [false, true] {
            assert_eq!(sequence(&v, true, batch), sequence(&v, false, batch));
        }
        // A source change does not allow overlap in the same destination.
        v[32].2 = v[31].2;
        assert!(!linear(v.len(), &|i| v[i]));
    }

    #[test]
    fn coalesce_disjoint_is_byte_exact_and_eliminates_overlap_barriers() {
        // Distinct dsts {1, 2}, distinct srcs {10, 11}, each 128 bytes.
        let srcs: [Vec<u8>; 2] = [
            (0u8..128).map(|b| b.wrapping_mul(3).wrapping_add(1)).collect(),
            (0u8..128).map(|b| b.wrapping_mul(7).wrapping_add(19)).collect(),
        ];
        let verify = |ops: &[Info], expect_max_out: Option<usize>| {
            let mut ref_dsts = [vec![0xA5u8; 128], vec![0x5Au8; 128]];
            for &(dst, src, at, off, len, _) in ops {
                let s = &srcs[src - 10][off as usize..(off + len) as usize];
                ref_dsts[dst - 1][at as usize..(at + len) as usize].copy_from_slice(s);
            }
            let merged = coalesce_disjoint(ops.len(), &|i| ops[i]).expect("expected Some");
            if let Some(cap) = expect_max_out {
                assert!(merged.len() <= cap, "expected <= {cap} merged copies, got {}", merged.len());
            }
            // Verify pairwise disjointness per destination.
            let mut by_dst: [Vec<(u64, u64)>; 2] = [Vec::new(), Vec::new()];
            for m in &merged {
                let dst = ops[m.orig].0;
                by_dst[dst - 1].push((m.at, m.at + m.len));
            }
            for spans in &mut by_dst {
                spans.sort_unstable();
                for w in spans.windows(2) {
                    assert!(w[0].1 <= w[1].0, "overlapping output spans: {w:?}");
                }
            }
            // Apply in BOTH forward and reverse order (must be identical because disjoint).
            for rev in [false, true] {
                let mut got = [vec![0xA5u8; 128], vec![0x5Au8; 128]];
                let iter: Box<dyn Iterator<Item = &Coalesced>> =
                    if rev { Box::new(merged.iter().rev()) } else { Box::new(merged.iter()) };
                for m in iter {
                    let (dst, src, _, _, _, _) = ops[m.orig];
                    let s = &srcs[src - 10][m.offset as usize..(m.offset + m.len) as usize];
                    got[dst - 1][m.at as usize..(m.at + m.len) as usize].copy_from_slice(s);
                }
                assert_eq!(got, ref_dsts, "byte mismatch (rev={rev}) for ops={ops:?}");
            }
        };

        // 1. Full overwrite + contiguous merge into 1 copy.
        verify(
            &[
                (1, 10, 0, 0, 16, 0),
                (1, 11, 0, 0, 8, 0),
                (1, 11, 8, 8, 8, 0),
            ],
            Some(1),
        );
        // 2. Partial head/tail/middle hole splits.
        verify(
            &[
                (1, 10, 0, 0, 64, 0),
                (1, 11, 16, 20, 16, 0),
                (1, 11, 48, 50, 24, 0),
            ],
            Some(4),
        );
        // 3. Out-of-order contiguous writes collapse to 1 copy.
        verify(
            &[
                (1, 10, 16, 16, 16, 0),
                (1, 10, 0, 0, 16, 0),
                (1, 10, 32, 32, 16, 0),
            ],
            Some(1),
        );
        // 4. Source-destination aliasing must return None (safe fallback).
        assert!(coalesce_disjoint(2, &|i| [(1, 1, 0, 0, 8, 0), (1, 10, 0, 0, 8, 0)][i]).is_none());

        // 5. 2,000-trial randomized fuzz test across overlapping/out-of-order/multi-buffer runs.
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..2000 {
            let n = 2 + (next() as usize % 24);
            let mut ops = Vec::with_capacity(n);
            for _ in 0..n {
                let dst = 1 + (next() as usize % 2);
                let src = 10 + (next() as usize % 2);
                let at = next() % 96;
                let len = 1 + (next() % 32);
                let off = next() % (128 - len + 1);
                let class = (next() % 2) as usize;
                ops.push((dst, src, at, off, len, class));
            }
            verify(&ops, None);
        }
    }
}
