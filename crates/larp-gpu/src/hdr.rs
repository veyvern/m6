//! HDR10 presentation (`LARP_HDR=1`): queries the host display's HDR luminance
//! via `IDXGIOutput6::GetDesc1` for `XDisplayTryEnableHdrMode` and configures
//! the swap chain color space (`DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`).
//!
//! Ported from Darner (`host/hdr.rs`, GPL-3.0-or-later).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
    DXGI_FORMAT, DXGI_FORMAT_R10G10B10A2_UNORM,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_OUTPUT_DESC1, IDXGIFactory1, IDXGIOutput6, IDXGISwapChain3,
};
use windows::core::Interface;

static HDR_ACTIVE: AtomicBool = AtomicBool::new(false);
/// `0` = unset (default off), `1` = off, `2` = on (set via `settings.ini` / menu).
static ASKED_HDR: AtomicU8 = AtomicU8::new(0);
/// `0` = unset (use DXGI output max), else f32 bits of peak nits (`200..=10000`).
static ASKED_PEAK_NITS: AtomicU32 = AtomicU32::new(0);
/// `0` = unset (default `150.0`), else f32 bits of paper white nits (`80..=500`).
static ASKED_PAPER_WHITE: AtomicU32 = AtomicU32::new(0);
/// `u32::MAX` = unset (use DXGI output min), else f32 bits of black floor nits (`0.0..=0.010`).
static ASKED_BLACK_FLOOR: AtomicU32 = AtomicU32::new(u32::MAX);

pub fn ask_hdr(on: Option<bool>) {
    ASKED_HDR.store(
        match on {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

pub fn ask_peak_nits(nits: Option<f32>) {
    let bits = nits
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0, |v| v.clamp(200.0, 10_000.0).to_bits());
    ASKED_PEAK_NITS.store(bits, Ordering::Relaxed);
}

pub fn ask_paper_white(nits: Option<f32>) {
    let bits = nits
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0, |v| v.clamp(80.0, 500.0).to_bits());
    ASKED_PAPER_WHITE.store(bits, Ordering::Relaxed);
}

pub fn ask_black_floor(nits: Option<f32>) {
    let bits = nits
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map_or(u32::MAX, |v| v.clamp(0.0, 0.010).to_bits());
    ASKED_BLACK_FLOOR.store(bits, Ordering::Relaxed);
}

pub fn status() -> String {
    if hdr_enabled() && !hdr_active() {
        "HDR10 takes effect on next start (requires Windows HDR enabled).".to_owned()
    } else {
        String::new()
    }
}

/// Whether HDR10 output was opted in via `LARP_HDR=1` / `M6_HDR=1` or `settings.ini` (`hdr = on`).
pub fn hdr_enabled() -> bool {
    if let Ok(v) = std::env::var("LARP_HDR")
        .or_else(|_| std::env::var("M6_HDR"))
        .or_else(|_| std::env::var("DARNER_HDR"))
    {
        return asked_on(&v);
    }
    ASKED_HDR.load(Ordering::Relaxed) == 2
}

/// Whether a `LARP_HDR` value asks for HDR10: `1`, the spaces around it
/// left out (a cmd line's `set LARP_HDR=1 && ...` leaves `1 `, which kept
/// HDR off with nothing said), as `LARP_HDR_PAPER_WHITE` is read.
fn asked_on(value: &str) -> bool {
    value.trim() == "1"
}

#[cfg(test)]
mod tests {
    use super::asked_on;

    #[test]
    fn hdr_is_asked_for_by_1_with_spaces_around_it() {
        // `set LARP_HDR=1 && larp.exe ...` in cmd leaves `1 `.
        for v in ["1", "1 ", " 1", "\t1\r\n"] {
            assert!(asked_on(v), "{v:?} asks for HDR");
        }
        for v in ["", "0", " 0 ", "10", "on"] {
            assert!(!asked_on(v), "{v:?} does not");
        }
    }

    #[test]
    fn hdr_settings_atomics_clamp_and_reset_cleanly() {
        super::ask_hdr(Some(true));
        assert!(super::hdr_enabled());
        super::ask_hdr(Some(false));
        assert!(!super::hdr_enabled());
        super::ask_hdr(None);
        assert!(!super::hdr_enabled());

        super::ask_paper_white(Some(250.0));
        assert!((super::paper_white() - 250.0).abs() < 1e-3);
        super::ask_paper_white(Some(999.0));
        assert!((super::paper_white() - 500.0).abs() < 1e-3);
        super::ask_paper_white(None);
        assert!((super::paper_white() - 150.0).abs() < 1e-3);
    }
}

/// Whether the swap chain is currently presenting in HDR10 (PQ / BT.2020).
pub fn hdr_active() -> bool {
    HDR_ACTIVE.load(Ordering::Relaxed)
}

/// SDR UI paper white brightness in nits on an HDR10 output (`LARP_HDR_PAPER_WHITE`, 80..=500, default 150).
pub fn paper_white() -> f32 {
    if let Some(v) = std::env::var("LARP_HDR_PAPER_WHITE")
        .or_else(|_| std::env::var("M6_HDR_PAPER_WHITE"))
        .or_else(|_| std::env::var("DARNER_HDR_PAPER_WHITE"))
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
    {
        return v.clamp(80.0, 500.0);
    }
    let bits = ASKED_PAPER_WHITE.load(Ordering::Relaxed);
    if bits != 0 {
        return f32::from_bits(bits).clamp(80.0, 500.0);
    }
    150.0
}

fn output_desc() -> Option<DXGI_OUTPUT_DESC1> {
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let adapter = factory.EnumAdapters1(0).ok()?;
        let output = adapter.EnumOutputs(0).ok()?;
        let output6: IDXGIOutput6 = output.cast().ok()?;
        output6.GetDesc1().ok()
    }
}

/// Host display HDR luminance `[min, max, max_full_frame]` in nits when
/// `LARP_HDR=1` / `hdr = on` and the Windows display is in HDR mode.
pub fn display_info() -> Option<[f32; 3]> {
    if !hdr_enabled() {
        return None;
    }
    static DESC: OnceLock<Option<(i32, f32, f32, f32)>> = OnceLock::new();
    let (color_space, d_min, d_max, d_max_full) = (*DESC.get_or_init(|| {
        let desc = output_desc();
        match desc {
            Some(d) => {
                tracing::info!(
                    color_space = d.ColorSpace.0,
                    min_nits = d.MinLuminance,
                    max_nits = d.MaxLuminance,
                    max_full_nits = d.MaxFullFrameLuminance,
                    "HDR display output queried via DXGI"
                );
                if d.ColorSpace != DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 {
                    tracing::warn!(
                        color_space = d.ColorSpace.0,
                        "HDR: Windows display is not in HDR mode; falling back to SDR"
                    );
                }
                Some((
                    d.ColorSpace.0,
                    d.MinLuminance,
                    d.MaxLuminance,
                    d.MaxFullFrameLuminance,
                ))
            }
            None => {
                tracing::warn!("HDR: could not query DXGI output; falling back to SDR");
                None
            }
        }
    }))?;
    if color_space != DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020.0 {
        return None;
    }
    let override_max = std::env::var("LARP_HDR_MAX_NITS")
        .or_else(|_| std::env::var("M6_HDR_PEAK_NITS"))
        .or_else(|_| std::env::var("M6_HDR_MAX_NITS"))
        .or_else(|_| std::env::var("DARNER_HDR_MAX_NITS"))
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|n| n.clamp(200.0, 10_000.0))
        .or_else(|| {
            let bits = ASKED_PEAK_NITS.load(Ordering::Relaxed);
            (bits != 0).then(|| f32::from_bits(bits).clamp(200.0, 10_000.0))
        });
    let override_min = std::env::var("LARP_HDR_BLACK_FLOOR")
        .or_else(|_| std::env::var("M6_HDR_BLACK_FLOOR"))
        .or_else(|_| std::env::var("DARNER_HDR_BLACK_FLOOR"))
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|n| n.clamp(0.0, 0.010))
        .or_else(|| {
            let bits = ASKED_BLACK_FLOOR.load(Ordering::Relaxed);
            (bits != u32::MAX).then(|| f32::from_bits(bits).clamp(0.0, 0.010))
        });
    let min = override_min.unwrap_or_else(|| {
        if d_min > 0.0 && d_min.is_finite() {
            d_min
        } else {
            0.001
        }
    });
    let mut max = if d_max > 100.0 && d_max.is_finite() {
        d_max
    } else {
        1000.0
    };
    let mut max_full = if d_max_full > 100.0 && d_max_full.is_finite() {
        d_max_full
    } else {
        max
    };
    if let Some(m) = override_max {
        max = m;
        max_full = max_full.min(m);
    }
    Some([min, max, max_full])
}

/// Configures the swap chain color space for HDR10 when `LARP_HDR=1` is active
/// and the back buffer is 10-bit (`DXGI_FORMAT_R10G10B10A2_UNORM`).
pub(crate) fn apply_swap_chain(swap_chain: &IDXGISwapChain3, format: DXGI_FORMAT) {
    let want_hdr = display_info().is_some() && format == DXGI_FORMAT_R10G10B10A2_UNORM;
    let cs = if want_hdr {
        DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
    } else {
        DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
    };
    let ok = unsafe { swap_chain.SetColorSpace1(cs) }.is_ok();
    HDR_ACTIVE.store(want_hdr && ok, Ordering::Relaxed);
    if want_hdr {
        if ok {
            tracing::info!("swap chain: HDR10 (DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) active");
        } else {
            tracing::warn!("swap chain: SetColorSpace1(HDR10) failed; presenting SDR");
        }
    }
}
