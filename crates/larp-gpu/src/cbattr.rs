//! Bounded command-buffer, effective-PSO and barrier-provenance attribution
//! (`M6_CB_ATTR=1` / `LARP_CB_ATTR=1`, `Cache: NONE`, zero overhead when off).

use std::sync::{Mutex, OnceLock};

use crate::host::HostList;
use crate::pipeline::host::HostPipeline;

/// Hard caps to keep memory and log output bounded (`<< 2 MiB`).
const MAX_PSOS_PER_LIST: usize = 512;
const MAX_BIND_RANGES: usize = 48;
const MAX_CBS_PER_FRAME: usize = 512;
const MAX_DUMPS: u32 = 5;
const WARMUP_FRAMES: u64 = 240;
const DUMP_INTERVAL_FRAMES: u64 = 180;
const HEAVY_ACTION_FLOOR: u32 = 4_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Action {
    IndirectDraw = 0,
    IndirectIndexed = 1,
    IndirectMesh = 2,
    IndirectDispatch = 3,
    DispatchMesh = 4,
    Draw = 5,
    DrawIndexed = 6,
    Dispatch = 7,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum BarrierKind {
    TitleGlobal = 0,
    TitleTex = 1,
    WidenedIndirect = 2,
    OursWait = 3,
    SyncWait = 4,
}

#[derive(Clone, Debug, Default)]
struct PsoRec {
    pso_raw: usize,
    tier1: bool,
    tag: &'static str,
    name: String,
    counts: [u32; 8],
}

impl PsoRec {
    fn total(&self) -> u32 {
        self.counts.iter().copied().sum()
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct BindRange {
    pso_idx: u16,
    ei_disp: u16,
    disp: u16,
    ei_mesh: u16,
    dm: u16,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ListAttr {
    psos: Vec<PsoRec>,
    current: Option<usize>,
    overflow_psos: u32,
    bind_seq: Vec<BindRange>,
    barriers: [u32; 5],
}

impl ListAttr {
    pub(crate) fn clear(&mut self) {
        self.psos.clear();
        self.current = None;
        self.overflow_psos = 0;
        self.bind_seq.clear();
        self.barriers = [0; 5];
    }

    pub(crate) fn bind(&mut self, pso_raw: usize, tier1: bool, tag: &'static str, name: &str) {
        let idx = if let Some(i) = self.psos.iter().position(|r| r.pso_raw == pso_raw && r.tier1 == tier1) {
            i
        } else if self.psos.len() >= MAX_PSOS_PER_LIST {
            self.overflow_psos = self.overflow_psos.saturating_add(1);
            self.current = None;
            return;
        } else {
            let i = self.psos.len();
            self.psos.push(PsoRec {
                pso_raw,
                tier1,
                tag,
                name: name.to_owned(),
                counts: [0; 8],
            });
            i
        };
        if self.current != Some(idx) {
            self.current = Some(idx);
            if self.bind_seq.len() < MAX_BIND_RANGES {
                self.bind_seq.push(BindRange {
                    pso_idx: idx as u16,
                    ..Default::default()
                });
            }
        }
    }

    pub(crate) fn action(&mut self, kind: Action) {
        if let Some(idx) = self.current
            && let Some(rec) = self.psos.get_mut(idx)
        {
            rec.counts[kind as usize] = rec.counts[kind as usize].saturating_add(1);
            if let Some(br) = self.bind_seq.last_mut()
                && br.pso_idx as usize == idx
            {
                match kind {
                    Action::IndirectDispatch => br.ei_disp = br.ei_disp.saturating_add(1),
                    Action::Dispatch => br.disp = br.disp.saturating_add(1),
                    Action::IndirectMesh => br.ei_mesh = br.ei_mesh.saturating_add(1),
                    Action::DispatchMesh => br.dm = br.dm.saturating_add(1),
                    _ => {}
                }
            }
        }
    }

    pub(crate) fn barrier(&mut self, kind: BarrierKind, count: u32) {
        let slot = &mut self.barriers[kind as usize];
        *slot = slot.saturating_add(count);
    }

    fn totals(&self) -> [u32; 8] {
        let mut out = [0u32; 8];
        for r in &self.psos {
            for (dst, &src) in out.iter_mut().zip(&r.counts) {
                *dst = dst.saturating_add(src);
            }
        }
        out
    }

    fn is_empty(&self) -> bool {
        self.psos.is_empty() && self.barriers == [0; 5]
    }
}

#[derive(Clone, Debug)]
struct CbSummary {
    cb_index: u32,
    totals: [u32; 8],
    barriers: [u32; 5],
    overflow_psos: u32,
    bind_seq: Vec<BindRange>,
    psos: Vec<PsoRec>,
}

impl CbSummary {
    fn ei_total(&self) -> u32 {
        self.totals[0] + self.totals[1] + self.totals[2] + self.totals[3]
    }

    fn dm(&self) -> u32 {
        self.totals[4]
    }

    fn cs_total(&self) -> u32 {
        self.totals[3] + self.totals[7]
    }

    fn total_actions(&self) -> u32 {
        self.totals.iter().copied().sum()
    }
}

#[derive(Default)]
struct FrameState {
    frame: u64,
    last_dump_frame: u64,
    dumps: u32,
    cb_next: u32,
    cbs: Vec<CbSummary>,
}

static FRAME: Mutex<FrameState> = Mutex::new(FrameState {
    frame: 0,
    last_dump_frame: 0,
    dumps: 0,
    cb_next: 0,
    cbs: Vec::new(),
});

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_CB_ATTR"))
}

pub(crate) fn pipeline_tag(p: &HostPipeline) -> &'static str {
    if p.compute {
        "cs"
    } else if p.mesh {
        "mesh"
    } else if p.rects {
        "rect"
    } else {
        "gfx"
    }
}

pub(crate) fn on_submit_graphics(runs: &[&HostList]) {
    if !enabled() || runs.is_empty() {
        return;
    }
    let mut state = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    if state.dumps >= MAX_DUMPS {
        return;
    }
    for list in runs {
        let cb_index = state.cb_next;
        state.cb_next = state.cb_next.saturating_add(1);
        if state.cbs.len() >= MAX_CBS_PER_FRAME {
            continue;
        }
        let attr = list.snapshot_cb_attr();
        if attr.is_empty() {
            continue;
        }
        let totals = attr.totals();
        state.cbs.push(CbSummary {
            cb_index,
            totals,
            barriers: attr.barriers,
            overflow_psos: attr.overflow_psos,
            bind_seq: attr.bind_seq,
            psos: attr.psos,
        });
    }
}

pub(crate) fn on_present() {
    if !enabled() {
        return;
    }
    let dump = {
        let mut state = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        state.frame = state.frame.saturating_add(1);
        let cbs = std::mem::take(&mut state.cbs);
        let cb_count = state.cb_next;
        state.cb_next = 0;
        if state.dumps >= MAX_DUMPS || state.frame < WARMUP_FRAMES {
            return;
        }
        if state.dumps > 0 && state.frame.saturating_sub(state.last_dump_frame) < DUMP_INTERVAL_FRAMES {
            return;
        }
        let total_actions: u32 = cbs.iter().map(CbSummary::total_actions).sum();
        if total_actions < HEAVY_ACTION_FLOOR {
            return;
        }
        state.dumps += 1;
        state.last_dump_frame = state.frame;
        Some((state.frame, state.dumps, cb_count, cbs))
    };
    if let Some((frame, dump_id, cb_count, cbs)) = dump {
        emit_dump(frame, dump_id, cb_count, cbs);
    }
}

fn emit_dump(frame: u64, dump_id: u32, cb_count: u32, mut cbs: Vec<CbSummary>) {
    let mut tot = [0u32; 8];
    let mut bar = [0u32; 5];
    for cb in &cbs {
        for (d, &s) in tot.iter_mut().zip(&cb.totals) {
            *d = d.saturating_add(s);
        }
        for (d, &s) in bar.iter_mut().zip(&cb.barriers) {
            *d = d.saturating_add(s);
        }
    }
    tracing::info!(
        frame,
        dump = dump_id,
        q0_cbs = cb_count,
        active_cbs = cbs.len(),
        ei_draw = tot[0],
        ei_idx = tot[1],
        ei_mesh = tot[2],
        ei_disp = tot[3],
        dm = tot[4],
        draw = tot[5],
        draw_idx = tot[6],
        disp = tot[7],
        bar_tg = bar[0],
        bar_tt = bar[1],
        bar_wi = bar[2],
        bar_ow = bar[3],
        bar_sw = bar[4],
        "cb_attr: frame summary"
    );

    if dump_id == 1 || dump_id == 3 {
        crate::pipeline::log_translation_census(dump_id);
    }

    // Rank CBs by (ExecuteIndirect + DispatchMesh) descending to isolate CB42-class lists.
    cbs.sort_by(|a, b| {
        (b.ei_total() + b.dm())
            .cmp(&(a.ei_total() + a.dm()))
            .then_with(|| b.total_actions().cmp(&a.total_actions()))
    });

    for cb in cbs.iter().take(12) {
        tracing::info!(
            dump = dump_id,
            cb = cb.cb_index,
            ei = cb.ei_total(),
            ei_draw = cb.totals[0],
            ei_idx = cb.totals[1],
            ei_mesh = cb.totals[2],
            ei_disp = cb.totals[3],
            dm = cb.dm(),
            draw = cb.totals[5] + cb.totals[6],
            disp = cb.totals[7],
            unique_psos = cb.psos.len(),
            ovf = cb.overflow_psos,
            bar = format_args!(
                "tg={} tt={} wi={} ow={} sw={}",
                cb.barriers[0], cb.barriers[1], cb.barriers[2], cb.barriers[3], cb.barriers[4]
            ),
            "cb_attr: top cb"
        );
        if cb.ei_total() + cb.dm() >= 200 {
            let mut psos = cb.psos.clone();
            psos.sort_by(|a, b| b.total().cmp(&a.total()));
            for (rank, p) in psos.iter().take(12).enumerate() {
                if p.total() == 0 {
                    continue;
                }
                tracing::info!(
                    dump = dump_id,
                    cb = cb.cb_index,
                    rank = rank + 1,
                    tag = p.tag,
                    t1 = p.tier1,
                    ei_draw = p.counts[0],
                    ei_idx = p.counts[1],
                    ei_mesh = p.counts[2],
                    ei_disp = p.counts[3],
                    dm = p.counts[4],
                    draw = p.counts[5] + p.counts[6],
                    disp = p.counts[7],
                    pso = %p.name,
                    "cb_attr: cb pso"
                );
            }
        }
    }

    // Rank compute-dominant CBs (CB110/111 class) and emit exact binding-order ranges (captures bindings #3 & #19).
    cbs.sort_by(|a, b| {
        b.cs_total()
            .cmp(&a.cs_total())
            .then_with(|| b.psos.len().cmp(&a.psos.len()))
    });
    for cb in cbs.iter().filter(|c| c.cs_total() >= 50 || c.psos.len() >= 100).take(6) {
        tracing::info!(
            dump = dump_id,
            cb = cb.cb_index,
            ei_disp = cb.totals[3],
            disp = cb.totals[7],
            ei_mesh = cb.totals[2],
            dm = cb.dm(),
            unique_psos = cb.psos.len(),
            ovf = cb.overflow_psos,
            binds = cb.bind_seq.len(),
            bar = format_args!(
                "tg={} tt={} wi={} ow={} sw={}",
                cb.barriers[0], cb.barriers[1], cb.barriers[2], cb.barriers[3], cb.barriers[4]
            ),
            "cb_attr: top compute cb"
        );
        for (ord, br) in cb.bind_seq.iter().take(32).enumerate() {
            let Some(p) = cb.psos.get(br.pso_idx as usize) else { continue };
            tracing::info!(
                dump = dump_id,
                cb = cb.cb_index,
                bind = ord + 1,
                tag = p.tag,
                t1 = p.tier1,
                ei_disp = br.ei_disp,
                disp = br.disp,
                ei_mesh = br.ei_mesh,
                dm = br.dm,
                pso = %p.name,
                "cb_attr: bind order"
            );
        }
    }

    // Also report top barrier-widening CBs for Sprint 15A indirect-barrier gate.
    cbs.sort_by(|a, b| {
        b.barriers[2]
            .cmp(&a.barriers[2])
            .then_with(|| b.barriers[0].cmp(&a.barriers[0]))
    });
    for cb in cbs.iter().filter(|c| c.barriers[2] > 0 || c.barriers[0] >= 10).take(8) {
        tracing::info!(
            dump = dump_id,
            cb = cb.cb_index,
            wi = cb.barriers[2],
            tg = cb.barriers[0],
            tt = cb.barriers[1],
            ow = cb.barriers[3],
            sw = cb.barriers[4],
            ei = cb.ei_total(),
            dm = cb.dm(),
            disp = cb.totals[7],
            "cb_attr: barrier cb"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregates_indirect_kinds_and_tier1_separately() {
        let mut attr = ListAttr::default();
        attr.bind(0x1000, false, "mesh", "[0a2ea81c, 19acd330]");
        attr.action(Action::IndirectMesh);
        attr.action(Action::IndirectMesh);
        attr.action(Action::DispatchMesh);
        attr.bind(0x2000, true, "mesh", "[0a2ea81c, 19acd330]");
        attr.action(Action::IndirectMesh);
        attr.bind(0x3000, false, "gfx", "[11111111, 22222222]");
        attr.action(Action::IndirectIndexed);
        attr.barrier(BarrierKind::TitleGlobal, 2);
        attr.barrier(BarrierKind::WidenedIndirect, 1);

        let totals = attr.totals();
        assert_eq!(totals[Action::IndirectIndexed as usize], 1);
        assert_eq!(totals[Action::IndirectMesh as usize], 3);
        assert_eq!(totals[Action::DispatchMesh as usize], 1);
        assert_eq!(attr.psos.len(), 3);
        assert_eq!(attr.psos[0].tier1, false);
        assert_eq!(attr.psos[1].tier1, true);
        assert_eq!(attr.barriers[BarrierKind::TitleGlobal as usize], 2);
        assert_eq!(attr.barriers[BarrierKind::WidenedIndirect as usize], 1);
        assert_eq!(attr.bind_seq.len(), 3);
        assert_eq!(attr.bind_seq[0].ei_mesh, 2);
        assert_eq!(attr.bind_seq[0].dm, 1);
        assert_eq!(attr.bind_seq[1].ei_mesh, 1);
    }

    #[test]
    fn caps_unique_psos_per_list() {
        let mut attr = ListAttr::default();
        for i in 0..(MAX_PSOS_PER_LIST + 16) {
            attr.bind(0x1000 + i, false, "gfx", "p");
            attr.action(Action::Draw);
        }
        assert_eq!(attr.psos.len(), MAX_PSOS_PER_LIST);
        assert_eq!(attr.overflow_psos, 16);
        assert_eq!(attr.bind_seq.len(), MAX_BIND_RANGES);
        assert_eq!(attr.totals()[Action::Draw as usize], MAX_PSOS_PER_LIST as u32);
    }
}
