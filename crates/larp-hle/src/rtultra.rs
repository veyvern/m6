//! Opt-in ray-tracing denoiser presets (`rt_preset`: `default|auto|crisp|max|raw|rr|off`;
//! `LARP_RT_ULTRA` / `M6_RT_ULTRA` / `LARP_RT_PRESET` / `M6_RT_PRESET`),
//! verified against retail build `b99f876b`.
//!
//! Strict bit-exact default invariant: when `rt_preset` is unset, `default`, or `off`,
//! [`install`] is an immediate no-op — ZERO hooks are installed, ZERO title globals are
//! mutated, and [`frame`] returns after a single atomic load.
//! When explicitly opted in, [`install`] verifies the title build hash, stock data globals,
//! and `SR_RESET` / `SR_DESTROY` entry byte signatures before touching anything, failing
//! closed with a single warning on any mismatch.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};

const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

// Retail build ray-tracing quality table (stride 0x100): High (Q2) and Ultra (Q3) rows.
const Q2: usize = 0x06B4_D960;
const Q3: usize = 0x06B4_DA60;
const Q3_ROUGH: [usize; 2] = [Q3 + 0x60, Q3 + 0x70];
const Q3_REMAP: [usize; 3] = [Q3 + 0x80, Q3 + 0x90, Q3 + 0xA0];
const LIVE_ROUGH: [usize; 3] = [0x06B4_DF70, 0x06B4_DF80, 0x06B4_DF90];
const LIVE_REMAP: [usize; 3] = [0x0876_E160, 0x0876_E170, 0x0876_E180];
const GI_TIER: usize = 0x06B4_DEF4;
const SR_UPSCALE: usize = 0x06B4_DF58;
const TILE_BUF_A: usize = 0x0876_E640;
const TILE_VIEW_A: usize = 0x0876_E660;
const TILE_BUF_B: usize = 0x0876_E680;
const TILE_VIEW_B: usize = 0x0876_E6A0;
const SR_RESET: usize = 0x01EE_A9E0;
const SR_RESET_ENTRY: [u8; 7] = [0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const SR_DESTROY: usize = 0x0358_D170;
const SR_DESTROY_ENTRY: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28,
];
// Stochastic reflections.
const SR_MIN_ALPHA2: usize = 0x06B4_DF00;
const SR_CAP1: usize = 0x06B4_DF18;
const SR_CAP2: usize = 0x06B4_DF1C;
const SR_DENOISE: usize = 0x06B4_DF28;
const SR_MIN_BLEND: usize = 0x06B4_DF40;
const SR_RAMP: usize = 0x06B4_DF48;
const SR_TRACE4: usize = 0x06B4_E010;
const SR_SPATIAL: usize = 0x06B4_E030;
// RT global illumination.
const GI_SCREEN_WEIGHT: usize = 0x06B4_DC94;
const GI_SCREEN_HYST: usize = 0x06B4_DC98;
const GI_HYST1: usize = 0x06B4_DD94;
const GI_HYST2: usize = 0x06B4_DD9C;
const GI_ITERS: usize = 0x06B4_DE20;
const GI_BATCH: usize = 0x06B4_DE24;
const GI_HYST3: usize = 0x06B4_DE28;
// RT local shadows.
const LS_BLEND: usize = 0x06B5_31DC;
const LS_BASE1: usize = 0x06B5_321C;
const LS_BASE2: usize = 0x06B5_3224;

const STOCK_MIN_ALPHA2: [f32; 2] = [0.025, 0.05];
const STOCK_TRACE4: [f32; 4] = [75.0, 150.0, 75.0, 75.0];
const STOCK_LS: [f32; 3] = [1.0, 0.25, 0.75];
const SAFE_ROUGH: [f32; 4] = [1.0, 2.0, 1.0, 1.0];
const SAFE_REMAP: [f32; 4] = [0.0, 0.25, 0.0, 0.0];

#[derive(Clone, Copy, Debug, PartialEq)]
struct Tune {
    denoise: bool,
    spatial: i32,
    cap: i32,
    ramp: f32,
    min_blend: f32,
    min_alpha_scale: f32,
    trace_scale: f32,
    screen_hyst: f32,
    screen_weight: f32,
    hyst: [f32; 3],
    iters: i32,
    batch: u32,
    ls: [f32; 3],
}

/// Balanced default preset: 2-pass reflection denoiser, 1.5x trace distance, faster GI response.
const CRISP: Tune = Tune {
    denoise: true,
    spatial: 2,
    cap: 2,
    ramp: 3.0,
    min_blend: 0.15,
    min_alpha_scale: 2.0,
    trace_scale: 1.5,
    screen_hyst: 0.94,
    screen_weight: 5.0,
    hyst: [0.94, 0.90, 0.90],
    iters: 1,
    batch: 12,
    ls: STOCK_LS,
};

/// Aggressive tuning preset.
const MAX: Tune = Tune {
    denoise: true,
    spatial: 1,
    cap: 1,
    ramp: 2.0,
    min_blend: 0.25,
    min_alpha_scale: 3.0,
    trace_scale: 3.0,
    screen_hyst: 0.86,
    screen_weight: 3.5,
    hyst: [0.90, 0.82, 0.85],
    iters: 3,
    batch: 24,
    ls: [0.88, 0.35, 0.82],
};

/// Raw bypass preset (`raw` / `rr`): reflection denoisers disabled, 1 sample straight to upscaler.
const RAW: Tune = Tune {
    denoise: false,
    spatial: 0,
    cap: 1,
    ramp: 1.5,
    min_blend: 0.30,
    min_alpha_scale: 4.0,
    trace_scale: 1.5,
    screen_hyst: 0.94,
    screen_weight: 5.0,
    hyst: [0.94, 0.90, 0.90],
    iters: 1,
    batch: 12,
    ls: STOCK_LS,
};

const NAMES: [&str; 6] = ["off", "crisp", "max", "raw", "auto", "rr"];

/// Mode codes: `0` = off/default, `1` = crisp, `2` = max, `3` = raw, `4` = auto (Crisp), `5` = rr (Raw).
static MODE: AtomicU32 = AtomicU32::new(0);
static UPSCALE_OK: AtomicBool = AtomicBool::new(false);
static BASE: AtomicUsize = AtomicUsize::new(0);
static TUNING: AtomicBool = AtomicBool::new(false);
static WROTE: AtomicU32 = AtomicU32::new(0);
static LIVE_FIXES: AtomicU32 = AtomicU32::new(0);
static DOUBLE_FREES: AtomicU32 = AtomicU32::new(0);

/// Parses `rt_preset` / `LARP_RT_ULTRA` / `M6_RT_ULTRA`:
/// `0` off/default, `1` crisp, `2` max, `3` raw, `4` auto (Crisp), `5` rr (Raw).
pub fn parse_mode(value: Option<&str>) -> Option<u32> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("default" | "off" | "0" | "false") => Some(0),
        Some("crisp") => Some(1),
        Some("max") => Some(2),
        Some("raw") => Some(3),
        Some("auto") => Some(4),
        Some("rr") => Some(5),
        Some(_) => None,
    }
}

/// Sets the requested RT denoiser preset (`0` = off/default, `1..=5` = opted-in presets).
pub fn set_mode(mode: u32) {
    let clamped = if mode <= 5 { mode } else { 0 };
    MODE.store(clamped, Relaxed);
}

/// Returns the currently requested RT preset mode (`0` when unset/default/off).
pub fn active_mode() -> u32 {
    MODE.load(Relaxed)
}

/// Whether the RT preset hooks were installed for this run.
pub fn installed() -> bool {
    BASE.load(Relaxed) != 0
}

/// Status string for F10 `rt_preset` diagnostics.
pub fn status() -> String {
    let m = active_mode();
    if m == 0 || installed() {
        String::new()
    } else {
        "RT preset takes effect on restart (or is unavailable for this build).".to_owned()
    }
}

fn at<T: Copy>(base: usize, rva: usize) -> *mut T {
    (base + rva) as *mut T
}

/// # Safety
/// `base` is the mapped title image and `rva` points to readable data of type `T`.
unsafe fn read<T: Copy>(base: usize, rva: usize) -> T {
    unsafe { at::<T>(base, rva).read_volatile() }
}

/// # Safety
/// As [`read`], and writable.
unsafe fn write<T: Copy + PartialEq>(base: usize, rva: usize, v: T) {
    unsafe {
        if at::<T>(base, rva).read_volatile() != v {
            at::<T>(base, rva).write_volatile(v);
        }
    }
}

fn degenerate(v: [f32; 4]) -> bool {
    (v[1] - v[0]).abs() < 1e-4 && v[0] > 0.5
}

unsafe fn stock_mismatches(base: usize) -> Vec<&'static str> {
    let mut bad = Vec::new();
    let f = |rva| unsafe { read::<f32>(base, rva) };
    let i = |rva| unsafe { read::<i32>(base, rva) };
    let near = |a: f32, b: f32| (a - b).abs() < 1e-4;
    if i(Q2 + 0x40) != 24 { bad.push("Q2 SSR steps") }
    if i(Q2 + 0xF0) != 16 { bad.push("Q2 probe atlas") }
    if !near(f(Q2 + 0x70), 0.5) || !near(f(Q2 + 0x74), 0.75) { bad.push("Q2 roughness") }
    if !near(f(SR_RAMP), 8.0) { bad.push("SR ramp") }
    if !near(f(SR_MIN_BLEND), 0.05) { bad.push("SR min blend") }
    if !near(f(SR_MIN_ALPHA2), 0.025) || !near(f(SR_MIN_ALPHA2 + 4), 0.05) { bad.push("SR min alpha") }
    if !near(f(SR_TRACE4), 75.0) || !near(f(SR_TRACE4 + 4), 150.0) { bad.push("SR trace distance") }
    if !near(f(GI_SCREEN_HYST), 0.995) || !near(f(GI_SCREEN_WEIGHT), 8.0) { bad.push("screen probes") }
    if !near(f(GI_HYST1), 0.995) || !near(f(GI_HYST2), 0.95) || !near(f(GI_HYST3), 0.95) { bad.push("radiance cache") }
    if i(GI_ITERS) != 1 || i(GI_BATCH) != 8 { bad.push("radiance cache rate") }
    if !near(f(LS_BLEND), 1.0) || !near(f(LS_BASE1), 0.25) || !near(f(LS_BASE2), 0.75) { bad.push("local shadows") }
    bad
}

unsafe fn prologue_matches(base: usize, rva: usize, expected: &[u8]) -> bool {
    // SAFETY: `base` is the hash-verified mapped retail image; `rva..rva+expected.len()` lies in `.text`.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) == expected }
}

unsafe fn guard_q3(base: usize) -> u32 {
    let mut n = 0;
    unsafe {
        for (rvas, safe) in [
            (&Q3_ROUGH[..], SAFE_ROUGH),
            (&Q3_REMAP[..], SAFE_REMAP),
            (&LIVE_ROUGH[..], SAFE_ROUGH),
            (&LIVE_REMAP[..], SAFE_REMAP),
        ] {
            for &rva in rvas {
                if degenerate(read(base, rva)) {
                    write(base, rva, safe);
                    n += 1;
                }
            }
        }
    }
    n
}

unsafe fn sync_upscale(base: usize) {
    if UPSCALE_OK.load(Relaxed) {
        unsafe {
            let tier: i32 = read(base, GI_TIER);
            write(base, SR_UPSCALE, u8::from(tier != 3));
        }
    }
}

unsafe extern "C" fn on_sr_reset(_regs: *mut larp_loader::callhook::Regs) {
    let base = BASE.load(Relaxed);
    if base == 0 {
        return;
    }
    unsafe {
        guard_q3(base);
        sync_upscale(base);
    }
}

unsafe extern "C" fn on_sr_destroy(_regs: *mut larp_loader::callhook::Regs) {
    let base = BASE.load(Relaxed);
    if base == 0 {
        return;
    }
    let mut cleared = 0;
    unsafe {
        for (a, b) in [(TILE_BUF_A, TILE_BUF_B), (TILE_VIEW_A, TILE_VIEW_B)] {
            for k in 0..3 {
                let x: u64 = read(base, a + k * 8);
                if x != 0 && x == read::<u64>(base, b + k * 8) {
                    at::<u64>(base, a + k * 8).write_volatile(0);
                    cleared += 1;
                }
            }
        }
    }
    if cleared > 0 && DOUBLE_FREES.fetch_add(1, Relaxed) < 4 {
        tracing::info!(
            cleared,
            "RT Ultra: cleared aliased reflection tile pointers before SR_DESTROY to prevent double-free"
        );
    }
}

/// Installs opt-in RT denoiser preset hooks and Q3 guards when `rt_preset` is explicitly enabled.
/// Strictly a no-op (zero hooks, zero memory writes) when `rt_preset` is unset / `default` / `off`.
/// Verifies build hash, stock data globals, and function entry prologues before mutating anything;
/// fails closed with a single warning on mismatch.
///
/// # Safety
/// `base` is the mapped title image identified by `blake3_hex`, idle before title execution.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    let m = active_mode();
    if m == 0 {
        return;
    }
    if base == 0 || !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        tracing::warn!(
            preset = NAMES[m as usize],
            "RT Ultra disabled: unsupported build hash (fail-closed)"
        );
        return;
    }
    // Verify code prologues and stock data globals before placing any hook or writing any byte.
    let reset_ok = unsafe { prologue_matches(base, SR_RESET, &SR_RESET_ENTRY) };
    let destroy_ok = unsafe { prologue_matches(base, SR_DESTROY, &SR_DESTROY_ENTRY) };
    if !reset_ok || !destroy_ok {
        tracing::warn!(
            reset_ok,
            destroy_ok,
            "RT Ultra disabled: SR_RESET/SR_DESTROY entry signature mismatch (fail-closed)"
        );
        return;
    }
    let bad = unsafe { stock_mismatches(base) };
    if !bad.is_empty() {
        tracing::warn!(
            "RT Ultra disabled: stock globals mismatch ({}); leaving tuning off",
            bad.join(", ")
        );
        return;
    }

    let guarded = unsafe { guard_q3(base) };
    let upscale = unsafe { read::<u8>(base, SR_UPSCALE) };
    UPSCALE_OK.store(upscale == 1, Relaxed);
    BASE.store(base, Relaxed);
    if let Err(e) = unsafe { larp_loader::callhook::hook_entry(base + SR_RESET, &SR_RESET_ENTRY, on_sr_reset) } {
        tracing::warn!("RT Ultra: SR_RESET hook not placed ({e}); guards apply per-frame only");
    }
    if let Err(e) = unsafe { larp_loader::callhook::hook_entry(base + SR_DESTROY, &SR_DESTROY_ENTRY, on_sr_destroy) } {
        tracing::warn!("RT Ultra: SR_DESTROY hook not placed ({e})");
    }
    TUNING.store(true, Relaxed);
    tracing::info!(
        preset = NAMES[m as usize],
        guarded,
        "RT Ultra: live denoiser preset enabled"
    );
}

fn tune_for_mode(m: u32) -> (u32, Tune) {
    match m {
        2 => (2, MAX),
        3 | 5 => (3, RAW),
        _ => (1, CRISP),
    }
}

/// Per-frame RT guard and live denoiser update (invoked from `settings::asking`).
/// Single atomic-load no-op when `rt_preset` was not opted in at startup.
pub fn frame() {
    let base = BASE.load(Relaxed);
    if base == 0 {
        return;
    }
    unsafe {
        let n = guard_q3(base);
        if n > 0 && LIVE_FIXES.fetch_add(1, Relaxed) < 4 {
            tracing::info!(n, "RT Ultra: patched degenerate ultra reflection vector to finite range");
        }
        sync_upscale(base);
    }
    let m = active_mode();
    if m == 0 || !TUNING.load(Relaxed) {
        return;
    }
    let (which, t) = tune_for_mode(m);
    unsafe {
        write(base, SR_DENOISE, u8::from(t.denoise));
        write(base, SR_SPATIAL, if t.denoise { t.spatial } else { 0 });
        write(base, SR_CAP1, t.cap);
        write(base, SR_CAP2, t.cap);
        write(base, SR_RAMP, t.ramp);
        write(base, SR_MIN_BLEND, t.min_blend);
        let alpha = STOCK_MIN_ALPHA2.map(|a| (a * t.min_alpha_scale).clamp(0.005, 0.5));
        write(base, SR_MIN_ALPHA2, alpha);
        write(base, SR_TRACE4, STOCK_TRACE4.map(|d| (d * t.trace_scale).clamp(50.0, 600.0)));
        write(base, GI_SCREEN_HYST, t.screen_hyst);
        write(base, GI_SCREEN_WEIGHT, t.screen_weight);
        write(base, GI_HYST1, t.hyst[0]);
        write(base, GI_HYST2, t.hyst[1]);
        write(base, GI_HYST3, t.hyst[2]);
        write(base, GI_ITERS, t.iters);
        write(base, GI_BATCH, t.batch);
        write(base, LS_BLEND, t.ls[0]);
        write(base, LS_BASE1, t.ls[1]);
        write(base, LS_BASE2, t.ls[2]);
    }
    if WROTE.swap(which, Relaxed) != which {
        tracing::info!(
            preset = ["", "crisp", "max", "raw (reflection denoisers off)"][which as usize],
            "RT Ultra: live denoiser preset applied"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_keep_values_in_range() {
        for t in [CRISP, MAX, RAW] {
            assert!(t.ramp >= 1.0 && t.min_blend <= 0.5 && t.trace_scale <= 3.0);
            assert!(t.hyst.iter().all(|h| (0.5..1.0).contains(h)));
        }
        assert!(!RAW.denoise && RAW.spatial == 0);
        assert_eq!(CRISP.spatial, 2);
        assert_eq!(CRISP.trace_scale, 1.5);
        assert_eq!(CRISP.screen_hyst, 0.94);
    }

    #[test]
    fn safe_vectors_are_finite_and_stock_one_is_not() {
        assert!(degenerate([1.0; 4]));
        for v in [SAFE_ROUGH, SAFE_REMAP] {
            assert!(!degenerate(v));
            assert!((1.0 / (v[1] - v[0])).is_finite());
        }
    }

    #[test]
    fn mode_selection_defaults_off_and_supports_all_launcher_values() {
        assert_eq!(parse_mode(None), Some(0));
        assert_eq!(parse_mode(Some("")), Some(0));
        assert_eq!(parse_mode(Some("default")), Some(0));
        assert_eq!(parse_mode(Some("off")), Some(0));
        assert_eq!(parse_mode(Some("0")), Some(0));
        assert_eq!(parse_mode(Some("crisp")), Some(1));
        assert_eq!(parse_mode(Some("max")), Some(2));
        assert_eq!(parse_mode(Some("raw")), Some(3));
        assert_eq!(parse_mode(Some("auto")), Some(4));
        assert_eq!(parse_mode(Some("rr")), Some(5));
        assert_eq!(parse_mode(Some("unknown")), None);

        assert_eq!(tune_for_mode(1), (1, CRISP));
        assert_eq!(tune_for_mode(4), (1, CRISP));
        assert_eq!(tune_for_mode(2), (2, MAX));
        assert_eq!(tune_for_mode(3), (3, RAW));
        assert_eq!(tune_for_mode(5), (3, RAW));
    }

    #[test]
    fn default_or_mismatched_build_fails_closed_with_zero_install() {
        set_mode(0);
        // SAFETY: mode is 0 so install returns before touching `base`.
        unsafe { install(RETAIL_BUILD, 0x1000) };
        assert!(!installed());

        // Non-zero mode with wrong build hash fails closed before dereferencing `base`.
        set_mode(1);
        // SAFETY: build hash mismatches so install returns before touching `base`.
        unsafe { install("00000000", 0x1000) };
        assert!(!installed());
        set_mode(0);
    }
}
