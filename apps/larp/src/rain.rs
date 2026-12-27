//! Opt-in free-roam rain fix on verified build 1.0.2.1 (`b99f876b`).
//!
//! Adapted from @kGierek's rebase (#2326, originally #1652) of Enlil's rain fix
//! (GPL-3.0-or-later), based on KetcappDev's Larp Universal Rain Fix.
//!
//! **Bit-exact default invariant:** When `rain_fix` is unset / `default` / `off`
//! at startup, [`install`] returns immediately with ZERO detours installed and
//! ZERO title memory touched. When opted in, verifies the exact build hash,
//! mapped image bounds, and `update_dynamic` entry prologue (`56 48 83 EC 50`),
//! failing closed with a single warning on any mismatch.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_game::hooks::{RainFix, RainGlobals};

/// Executable BLAKE3 for the verified 1.0.2.1 layout.
const IMAGE: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const WEATHER_TYPE_COUNT: usize = 0x0AB4_5E80;
const WEATHER_TYPES_PTR: usize = 0x0AB4_5EB8;
const PREV_TYPE_IDX: usize = 0x0AB4_6190;
const NEXT_TYPE_IDX: usize = 0x0AB4_6194;
const INTERP: usize = 0x0AB4_6198;
/// Negative values let the game sample the weather at the camera.
const RAIN_FX_OVERRIDE: usize = 0x09E6_FFD0;

const TYPE_STRIDE: usize = 0x38;
const TYPE_PRESET: usize = 0x28;
const TYPE_KIND: usize = 0x30;
const PRESET_RAIN: usize = 0x18;
const FIRST_CYCLE_TYPE: usize = 17;
const MAX_TYPES: u32 = 512;

const RAINY_BASE_TYPES: [usize; 5] = [7, 8, 10, 11, 12];

fn rainy_base(kind: u32) -> Option<usize> {
    Some(match kind {
        0x54A6_9840 => 8,  // rain -> rain
        0x7D71_0BF6 => 10, // heavyrain -> thunderstorm
        0xE726_79D5 => 12, // shower -> shower
        0x031E_5073 => 12, // showers -> shower
        0xE7CB_5783 => 10, // heavyshower -> thunderstorm
        0x995C_7F44 => 7,  // drizzle -> drizzle
        0x7C1C_4A13 => 10, // thunderstorm -> thunderstorm
        0x6515_D1FA => 11, // tropicalstorm -> hurricane
        0x320D_0951 => 11, // hurricane -> hurricane
        0xB677_829F => 8,  // thunder -> rain
        0x606D_FA69 => 10, // thunderlightning -> thunderstorm
        _ => return None,
    })
}

fn sanitize_interp(interp: f32) -> f32 {
    if interp.is_finite() {
        interp.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn blend_rain(prev: f32, next_idx: i32, next: f32, interp: f32) -> f32 {
    if next_idx < 0 {
        prev
    } else {
        prev * (1.0 - interp) + next * interp
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MappedRegion {
    base: usize,
    end: usize,
    writable: bool,
}

impl MappedRegion {
    const EMPTY: Self = Self {
        base: 0,
        end: 0,
        writable: false,
    };
}

struct MappedCache {
    entries: [MappedRegion; 16],
    len: usize,
    next: usize,
}

impl MappedCache {
    const fn new() -> Self {
        Self {
            entries: [MappedRegion::EMPTY; 16],
            len: 0,
            next: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.next = 0;
    }

    fn record(&mut self, region: MappedRegion) {
        for slot in &mut self.entries[..self.len] {
            if slot.base == region.base && slot.end == region.end {
                slot.writable |= region.writable;
                return;
            }
        }
        if self.len < self.entries.len() {
            self.entries[self.len] = region;
            self.len += 1;
        } else {
            self.entries[self.next] = region;
            self.next = (self.next + 1) % self.entries.len();
        }
    }

    fn check(&mut self, addr: usize, len: usize, write: bool) -> bool {
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        if addr < 0x10000 || len == 0 {
            return false;
        }
        for entry in &self.entries[..self.len] {
            if entry.base <= addr && end <= entry.end && (!write || entry.writable) {
                return true;
            }
        }
        let Some(region) = query_mapped_region(addr, len, write) else {
            return false;
        };
        self.record(region);
        true
    }
}

impl Default for MappedCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
thread_local! {
    static REGION_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn query_mapped_region(addr: usize, len: usize, write: bool) -> Option<MappedRegion> {
    #[repr(C)]
    struct MemoryBasicInformation {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        kind: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualQuery(
            address: *const core::ffi::c_void,
            buffer: *mut MemoryBasicInformation,
            length: usize,
        ) -> usize;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_GUARD: u32 = 0x100;
    const READ: u32 = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80;
    const WRITE: u32 = 0x04 | 0x08 | 0x40 | 0x80;
    let end = addr.checked_add(len)?;
    if addr < 0x10000 || len == 0 {
        return None;
    }
    let mut info = std::mem::MaybeUninit::<MemoryBasicInformation>::uninit();
    let size = size_of::<MemoryBasicInformation>();
    #[cfg(test)]
    REGION_PROBES.set(REGION_PROBES.get() + 1);
    // SAFETY: VirtualQuery only probes the address.
    if unsafe { VirtualQuery(addr as *const _, info.as_mut_ptr(), size) } != size {
        return None;
    }
    // SAFETY: the complete structure was returned.
    let info = unsafe { info.assume_init() };
    let limit = info.base_address.checked_add(info.region_size)?;
    let writable = info.protect & WRITE != 0;
    let readable = info.protect & READ != 0;
    (info.state == MEM_COMMIT
        && info.protect & PAGE_GUARD == 0
        && if write { writable } else { readable }
        && info.base_address <= addr
        && end <= limit)
        .then_some(MappedRegion {
            base: info.base_address,
            end: limit,
            writable,
        })
}

fn mapped(addr: usize, len: usize, write: bool) -> bool {
    query_mapped_region(addr, len, write).is_some()
}

unsafe fn word(addr: usize) -> u32 {
    unsafe { (addr as *const u32).read_volatile() }
}

unsafe fn pointer(addr: usize) -> usize {
    unsafe { (addr as *const usize).read_volatile() }
}

unsafe fn byte(addr: usize) -> u8 {
    unsafe { (addr as *const u8).read_volatile() }
}

fn preset_rain_with(preset: usize, cache: &mut MappedCache) -> Option<f32> {
    if preset == 0 {
        return Some(0.0);
    }
    if !preset.is_multiple_of(4) || !cache.check(preset, PRESET_RAIN + 4, false) {
        return None;
    }
    // SAFETY: weather update holds this preset live, checked through the rain field.
    let value = f32::from_bits(unsafe { word(preset + PRESET_RAIN) });
    value.is_finite().then(|| value.max(0.0))
}

#[cfg(test)]
fn preset_rain(preset: usize) -> Option<f32> {
    let mut cache = MappedCache::new();
    preset_rain_with(preset, &mut cache)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Types {
    table: usize,
    count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Patch {
    index: usize,
    kind: u32,
    original: usize,
    replacement: usize,
}

impl Types {
    fn checked_with(table: usize, count: u32, cache: &mut MappedCache) -> Option<Self> {
        let count = count as usize;
        if count <= FIRST_CYCLE_TYPE || count > MAX_TYPES as usize {
            return None;
        }
        (table.is_multiple_of(align_of::<AtomicUsize>())
            && cache.check(table, count * TYPE_STRIDE, true))
        .then_some(Self { table, count })
    }

    #[cfg(test)]
    fn checked(table: usize, count: u32) -> Option<Self> {
        let mut cache = MappedCache::new();
        Self::checked_with(table, count, &mut cache)
    }

    fn record(&self, index: usize) -> Option<usize> {
        (index < self.count).then(|| self.table + index * TYPE_STRIDE)
    }

    fn kind(&self, index: usize, cache: &mut MappedCache) -> Option<u32> {
        let record = self.record(index)?;
        // SAFETY: checked, aligned record within the current table.
        let named = unsafe { pointer(record + TYPE_KIND) };
        if named == 0 {
            return Some(if index < FIRST_CYCLE_TYPE {
                unsafe { word(record) }
            } else {
                0
            });
        }
        if !named.is_multiple_of(4) || !cache.check(named, 4, false) {
            return None;
        }
        // SAFETY: the kind's name hash is live and readable.
        Some(unsafe { word(named) })
    }

    fn slot(&self, index: usize) -> Option<&AtomicUsize> {
        let record = self.record(index)?;
        // SAFETY: checked for read/write, aligned, and never retained beyond this tick.
        Some(unsafe { AtomicUsize::from_ptr((record + TYPE_PRESET) as *mut usize) })
    }

    fn preset(&self, index: usize) -> Option<usize> {
        Some(self.slot(index)?.load(Ordering::Relaxed))
    }

    fn sample(
        &self,
        index: usize,
        old: &[Option<Patch>; 2],
        cache: &mut MappedCache,
    ) -> Option<(f32, Option<Patch>)> {
        let current = self.preset(index)?;
        let kind = self.kind(index, cache)?;
        let rain = preset_rain_with(current, cache)?;
        let Some(base) = rainy_base(kind) else {
            return Some((rain, None));
        };
        let ours = old
            .iter()
            .flatten()
            .find(|p| p.index == index && p.kind == kind && p.replacement == current);
        if rain > 0.0 && ours.is_none() {
            return Some((rain, None));
        }
        let original = ours.map_or(current, |p| p.original);
        let replacement = self.preset(base)?;
        let amount = if replacement == current {
            rain
        } else {
            preset_rain_with(replacement, cache)?
        };
        if amount <= 0.0 || (ours.is_some() && preset_rain_with(original, cache)? > 0.0) {
            return None;
        }
        Some((
            amount,
            Some(Patch {
                index,
                kind,
                original,
                replacement,
            }),
        ))
    }

    fn plan(
        &self,
        blend: Blend,
        old: &[Option<Patch>; 2],
        cache: &mut MappedCache,
    ) -> Option<Plan> {
        let (prev, a) = self.sample(usize::try_from(blend.prev).ok()?, old, cache)?;
        let (next, b) = if blend.next == -1 || blend.next == blend.prev {
            (prev, None)
        } else {
            self.sample(usize::try_from(blend.next).ok()?, old, cache)?
        };
        let amount = blend_rain(prev, blend.next, next, sanitize_interp(blend.interp));
        if amount <= 0.0 {
            return None;
        }
        let patches = [a, b];
        if patches != *old && patches.iter().any(Option::is_some) {
            for base in RAINY_BASE_TYPES {
                if preset_rain_with(self.preset(base)?, cache)? <= 0.0 {
                    return None;
                }
            }
        }
        Some(Plan {
            patches,
            intensity: amount.min(1.0),
        })
    }

    fn restore(&self, patch: Patch, cache: &mut MappedCache) {
        if self.kind(patch.index, cache) == Some(patch.kind)
            && let Some(slot) = self.slot(patch.index)
            && slot.load(Ordering::Relaxed) == patch.replacement
            && preset_rain_with(patch.original, cache).is_some()
        {
            let _ = slot.compare_exchange(
                patch.replacement,
                patch.original,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Blend {
    prev: i32,
    next: i32,
    interp: f32,
}

struct Plan {
    patches: [Option<Patch>; 2],
    intensity: f32,
}

#[derive(Default)]
struct State {
    table: Option<Types>,
    patches: [Option<Patch>; 2],
    fx: Option<(u32, u32)>,
    logged_active: Option<(i32, i32, u8)>,
    last_roots: (usize, usize),
    mapped_cache: MappedCache,
}

impl State {
    fn release_fx(&mut self, fx: &AtomicU32) {
        if let Some((original, mine)) = self.fx.take() {
            let _ = fx.compare_exchange(mine, original, Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    fn update(&mut self, types: Option<Types>, blend: Option<Blend>, fx: &AtomicU32) {
        let Some(types) = types else {
            self.release_fx(fx);
            return;
        };
        if self.table.is_some_and(|old| old.table != types.table) {
            self.release_fx(fx);
            self.patches = [None; 2];
        }
        self.table = Some(types);
        let plan = blend.and_then(|b| types.plan(b, &self.patches, &mut self.mapped_cache));
        let wanted = plan.as_ref().map_or([None; 2], |p| p.patches);
        let mut kept_unresolved = [None; 2];
        let mut unresolved_n = 0usize;
        for &patch in self.patches.iter().flatten() {
            if !wanted.contains(&Some(patch)) {
                if patch.index < types.count {
                    types.restore(patch, &mut self.mapped_cache);
                } else if unresolved_n < kept_unresolved.len() {
                    kept_unresolved[unresolved_n] = Some(patch);
                    unresolved_n += 1;
                }
            }
        }
        if unresolved_n != 0 {
            for &patch in self.patches.iter().flatten() {
                if wanted.contains(&Some(patch)) && patch.index < types.count {
                    types.restore(patch, &mut self.mapped_cache);
                }
            }
            self.patches = kept_unresolved;
            self.release_fx(fx);
            return;
        }
        for (i, change) in wanted.iter().enumerate() {
            let Some(patch) = *change else { continue };
            let Some(slot) = types.slot(patch.index) else {
                continue;
            };
            if self.patches.contains(&Some(patch))
                && slot.load(Ordering::Relaxed) == patch.replacement
            {
                continue;
            }
            if slot
                .compare_exchange(
                    patch.original,
                    patch.replacement,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_err()
            {
                for &p in wanted[..i].iter().chain(&self.patches).flatten() {
                    types.restore(p, &mut self.mapped_cache);
                }
                self.patches = [None; 2];
                self.release_fx(fx);
                return;
            }
        }
        self.patches = wanted;
        let Some(plan) = plan else {
            self.release_fx(fx);
            return;
        };
        let now = fx.load(Ordering::Relaxed);
        let owned = self.fx.filter(|&(_, mine)| mine == now);
        if owned.is_none() {
            self.fx = None;
            let current = f32::from_bits(now);
            if !(current.is_finite() && current < 0.0) {
                return;
            }
        }
        let original = owned.map_or(now, |(saved, _)| saved);
        let mine = plan.intensity.to_bits();
        if self.fx == Some((original, mine)) && now == mine {
            return;
        }
        if fx
            .compare_exchange(now, mine, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            self.fx = Some((original, mine));
        }
    }
}

struct Site {
    base: usize,
    globals: RainGlobals,
}

static SITE: OnceLock<Site> = OnceLock::new();
static STATE: Mutex<State> = Mutex::new(State {
    table: None,
    patches: [None; 2],
    fx: None,
    logged_active: None,
    last_roots: (0, 0),
    mapped_cache: MappedCache::new(),
});
static ORIG_UPDATE_DYNAMIC: AtomicUsize = AtomicUsize::new(0);

fn supported(hash: &str) -> Option<RainFix> {
    if !hash.eq_ignore_ascii_case(IMAGE) {
        return None;
    }
    larp_game::hooks::hooks(hash)?.rain_fix
}

fn valid_image(base: usize, size: usize, w: &RainFix) -> bool {
    let g = &w.globals;
    let fields = [
        (WEATHER_TYPES_PTR, 8),
        (WEATHER_TYPE_COUNT, 4),
        (PREV_TYPE_IDX, 4),
        (NEXT_TYPE_IDX, 4),
        (INTERP, 4),
        (RAIN_FX_OVERRIDE, 4),
        (g.on_mission_flag, 1),
        (g.atmos_preset_mgr_ptr, 8),
        (g.force_type_idx, 4),
        (g.override_type_idx, 4),
    ];
    let f = w.update_dynamic;
    base >= 0x10000
        && base.checked_add(size).is_some()
        && f.rva
            .checked_add(f.entry.len())
            .is_some_and(|end| end <= size)
        && mapped(base + f.rva, f.entry.len(), false)
        && fields.into_iter().all(|(rva, len)| {
            rva.checked_add(len).is_some_and(|end| end <= size)
                && (base + rva).is_multiple_of(len)
                && mapped(base + rva, len, rva == RAIN_FX_OVERRIDE)
        })
}

impl Site {
    fn mission_or_cutscene_with(&self, cache: &mut MappedCache) -> bool {
        let g = &self.globals;
        // SAFETY: valid_image checked each fixed global before installation.
        unsafe {
            if byte(self.base + g.on_mission_flag) != 0 {
                return true;
            }
            let mgr = pointer(self.base + g.atmos_preset_mgr_ptr);
            mgr != 0
                && (!mgr.is_multiple_of(4) || !cache.check(mgr, 8, false) || word(mgr + 4) != 0)
        }
    }

    #[cfg(test)]
    fn mission_or_cutscene(&self) -> bool {
        let mut cache = MappedCache::new();
        self.mission_or_cutscene_with(&mut cache)
    }

    fn active_blend(&self) -> Blend {
        let g = &self.globals;
        // SAFETY: valid_image checked each fixed global before installation.
        unsafe {
            let override_idx = word(self.base + g.override_type_idx) as i32;
            if override_idx >= 0 {
                return Blend {
                    prev: override_idx,
                    next: -1,
                    interp: 0.0,
                };
            }
            let force_idx = word(self.base + g.force_type_idx) as i32;
            if force_idx >= 0 {
                return Blend {
                    prev: force_idx,
                    next: -1,
                    interp: 0.0,
                };
            }
            Blend {
                prev: word(self.base + PREV_TYPE_IDX) as i32,
                next: word(self.base + NEXT_TYPE_IDX) as i32,
                interp: f32::from_bits(word(self.base + INTERP)),
            }
        }
    }
}

unsafe fn tick() {
    let Some(site) = SITE.get() else { return };
    let enabled = larp_hle::settings::rain_fix_enabled();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: SITE was validated at install and caller owns active weather records.
    unsafe { tick_at(site, &mut state, enabled) }
}

unsafe fn tick_at(site: &Site, state: &mut State, enabled: bool) {
    if !enabled && state.fx.is_none() && state.patches == [None; 2] {
        return;
    }
    // SAFETY: on weather thread immediately after update_dynamic; globals verified at install.
    unsafe {
        let base = site.base;
        let raw_table = pointer(base + WEATHER_TYPES_PTR);
        let raw_mgr = pointer(base + site.globals.atmos_preset_mgr_ptr);
        if raw_table == 0 || (raw_table, raw_mgr) != state.last_roots {
            state.mapped_cache.clear();
            state.last_roots = (raw_table, raw_mgr);
        }
        let types = Types::checked_with(
            raw_table,
            word(base + WEATHER_TYPE_COUNT),
            &mut state.mapped_cache,
        );
        let mission = site.mission_or_cutscene_with(&mut state.mapped_cache);
        let blend = (enabled && !mission).then(|| site.active_blend());
        let fx = AtomicU32::from_ptr((base + RAIN_FX_OVERRIDE) as *mut u32);
        state.update(types, blend, fx);
        let active_key = state.fx.map(|(_, mine)| {
            let b = blend.unwrap_or(Blend {
                prev: -1,
                next: -1,
                interp: 0.0,
            });
            let patched = state.patches.iter().flatten().count() as u8;
            (b.prev, b.next, patched, f32::from_bits(mine))
        });
        let compact = active_key.map(|(p, n, c, _)| (p, n, c));
        if compact != state.logged_active {
            state.logged_active = compact;
            if let Some((prev, next, patched, intensity)) = active_key {
                tracing::info!(
                    prev,
                    next,
                    patched,
                    intensity,
                    "rain fix: driving falling rain"
                );
            } else {
                let reason = if !enabled {
                    "disabled"
                } else if mission {
                    "mission_or_cutscene"
                } else {
                    "dry_or_external"
                };
                tracing::info!(reason, "rain fix: released");
            }
        }
    }
}

extern "system" fn hook_update_dynamic() {
    // SAFETY: detour publishes the trampoline before any title thread runs.
    let orig: extern "system" fn() =
        unsafe { std::mem::transmute(ORIG_UPDATE_DYNAMIC.load(Ordering::Acquire)) };
    orig();
    // SAFETY: weather thread immediately after the original update_dynamic.
    unsafe { tick() };
}

/// Opt-in installation before the title starts.
///
/// **Bit-exact default invariant:** Returns immediately with ZERO detours
/// installed when `rain_fix` is unset / `default` / `off`.
pub(crate) fn install(hash: &str, base: usize, size: usize) {
    if !larp_hle::settings::rain_fix_enabled() {
        return;
    }
    let Some(w) = supported(hash) else {
        tracing::warn!(hash, "rain fix: unsupported build hash; hook left uninstalled");
        return;
    };
    if !valid_image(base, size, &w) {
        tracing::warn!("rain fix: invalid weather image ranges; hook left uninstalled");
        return;
    }
    let f = w.update_dynamic;
    // SAFETY: exact build, mapped bounds verified above; `larp_loader::detour` verifies
    // every displaced prologue byte before writing.
    if let Err(e) = unsafe {
        larp_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            hook_update_dynamic as *const () as usize,
            &ORIG_UPDATE_DYNAMIC,
        )
    } {
        tracing::warn!("rain fix: weather update hook unavailable: {e}");
        return;
    }
    let _ = SITE.set(Site {
        base,
        globals: w.globals,
    });
    larp_hle::settings::set_rain_hook_available();
    tracing::info!("rain fix: weather-thread hook installed");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_default_install_is_strict_noop() {
        // When `rain_fix` is unset / off, install returns before checking image or detouring.
        assert!(!larp_hle::settings::rain_fix_enabled());
        install(IMAGE, 0, 0);
        assert!(SITE.get().is_none());
        assert_eq!(ORIG_UPDATE_DYNAMIC.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn interp_and_missing_next_type_preserve_rain() {
        assert_eq!(sanitize_interp(f32::NAN), 0.0);
        assert_eq!(sanitize_interp(1.5), 1.0);
        assert_eq!(sanitize_interp(-0.2), 0.0);
        assert_eq!(blend_rain(0.75, -1, 0.0, 1.0), 0.75);
        assert_eq!(blend_rain(0.75, 8, 0.25, 0.5), 0.5);
    }

    #[test]
    fn every_wet_kind_has_a_rainy_base_type() {
        for kind in [
            0x54A6_9840,
            0x7D71_0BF6,
            0xE726_79D5,
            0x995C_7F44,
            0x7C1C_4A13,
            0x6515_D1FA,
            0xB677_829F,
            0x606D_FA69,
        ] {
            assert!(
                rainy_base(kind).is_some_and(|b| (7..=12).contains(&b) && b != 9),
                "{kind:#x}"
            );
        }
        assert_eq!(rainy_base(0x614A_1F91), None);
    }

    const WET: Blend = Blend {
        prev: 17,
        next: -1,
        interp: 1.0,
    };
    const DRY: Blend = Blend {
        prev: 0,
        next: -1,
        interp: 0.0,
    };

    struct World {
        records: [AtomicUsize; 19 * TYPE_STRIDE / 8],
        wet: [AtomicU32; 7],
        dry: [AtomicU32; 7],
        kind: AtomicU32,
        fx: AtomicU32,
    }

    impl World {
        fn new() -> Self {
            Self {
                records: std::array::from_fn(|_| AtomicUsize::new(0)),
                wet: std::array::from_fn(|_| AtomicU32::new(0.75f32.to_bits())),
                dry: std::array::from_fn(|_| AtomicU32::new(0)),
                kind: AtomicU32::new(0x54A6_9840),
                fx: AtomicU32::new((-1.0f32).to_bits()),
            }
        }

        fn init(&self) -> Types {
            let table = self.records.as_ptr() as usize;
            let types = Types::checked(table, 19).unwrap();
            for i in RAINY_BASE_TYPES {
                types
                    .slot(i)
                    .unwrap()
                    .store(self.wet.as_ptr() as usize, Ordering::Relaxed);
            }
            for i in [17, 18] {
                self.records[(i * TYPE_STRIDE + TYPE_KIND) / 8]
                    .store(self.kind.as_ptr() as usize, Ordering::Relaxed);
                types
                    .slot(i)
                    .unwrap()
                    .store(self.dry.as_ptr() as usize, Ordering::Relaxed);
            }
            types
        }

        fn intensity(&self) -> f32 {
            f32::from_bits(self.fx.load(Ordering::Relaxed))
        }
    }

    #[test]
    fn exact_build_and_checked_addresses_only() {
        let w = supported(IMAGE).unwrap();
        assert!(supported(&IMAGE[1..]).is_none());
        assert!(!valid_image(usize::MAX - 1, usize::MAX, &w));
        assert!(!valid_image(0x10000, 32, &w));
        for addr in [0, 1, 0x10000 - 8, usize::MAX - 7, usize::MAX] {
            assert!(Types::checked(addr, 19).is_none());
        }
        let world = World::new();
        let types = world.init();
        assert!(Types::checked(types.table, MAX_TYPES + 1).is_none());
        assert!(Types::checked(types.table, 17).is_none());
        assert!(Types::checked(types.table + 1, 19).is_none());
        assert!(types.record(usize::MAX).is_none());
        assert!(types.record(19).is_none());
        assert!(preset_rain(usize::MAX - 3).is_none());
    }

    #[test]
    fn wet_blend_releases_both_presets_and_fx_on_dry_or_disable() {
        let world = World::new();
        let types = world.init();
        let mut state = State::default();
        for stop in [Some(DRY), None] {
            state.update(
                Some(types),
                Some(Blend {
                    next: 0,
                    interp: 0.5,
                    ..WET
                }),
                &world.fx,
            );
            assert_eq!(world.intensity(), 0.375);
            assert_eq!(types.preset(17), types.preset(8));
            assert_eq!(types.preset(18), Some(world.dry.as_ptr() as usize));
            state.update(Some(types), Some(Blend { next: 18, ..WET }), &world.fx);
            assert_eq!(types.preset(18), types.preset(8));
            assert_eq!(world.intensity(), 0.75);
            state.update(Some(types), stop, &world.fx);
            for index in [17, 18] {
                assert_eq!(types.preset(index), Some(world.dry.as_ptr() as usize));
            }
            assert_eq!(world.intensity(), -1.0);
        }
    }

    #[test]
    fn mission_and_cutscene_own_weather_while_forced_freeroam_stays_active() {
        use std::sync::atomic::AtomicU8;
        let mission = AtomicU8::new(0);
        let manager = [AtomicU32::new(0), AtomicU32::new(0)];
        let mgr = AtomicUsize::new(manager.as_ptr() as usize);
        let force = AtomicU32::new(17);
        let override_type = AtomicU32::new(u32::MAX);
        let globals = RainGlobals {
            on_mission_flag: mission.as_ptr() as usize,
            atmos_preset_mgr_ptr: mgr.as_ptr() as usize,
            force_type_idx: force.as_ptr() as usize,
            override_type_idx: override_type.as_ptr() as usize,
        };
        let site = Site { base: 0, globals };
        assert!(!site.mission_or_cutscene());
        assert_eq!(
            site.active_blend(),
            Blend {
                prev: 17,
                next: -1,
                interp: 0.0,
            }
        );
        override_type.store(18, Ordering::Relaxed);
        assert_eq!(
            site.active_blend(),
            Blend {
                prev: 18,
                next: -1,
                interp: 0.0,
            }
        );
        mission.store(1, Ordering::Relaxed);
        assert!(site.mission_or_cutscene());
        mission.store(0, Ordering::Relaxed);
        manager[1].store(1, Ordering::Relaxed);
        assert!(site.mission_or_cutscene());
        manager[1].store(0, Ordering::Relaxed);
        assert!(!site.mission_or_cutscene());
    }

    #[test]
    fn mapped_cache_rechecks_permissions_and_cleared_regions() {
        let world = World::new();
        let types = world.init();
        REGION_PROBES.set(0);
        let mut cache = MappedCache::new();
        cache.record(MappedRegion {
            base: types.table,
            end: types.table + 0x1000,
            writable: false,
        });
        assert!(cache.check(types.table, 8, false));
        assert_eq!(REGION_PROBES.get(), 0);
        assert!(cache.check(types.table, 8, true));
        assert_eq!(REGION_PROBES.get(), 1);
        cache.clear();
        assert!(cache.check(types.table, 8, true));
        assert_eq!(REGION_PROBES.get(), 2);
    }
}
