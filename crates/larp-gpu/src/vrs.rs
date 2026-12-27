//! Opt-in per-draw Variable Rate Shading (`vrs_mode`: `off|2x1|2x2`).
//!
//! Strict `Cache: NONE`: uses `ID3D12GraphicsCommandList5::RSSetShadingRate`
//! (inherited by `HostList::list7`) on graphics draw lists only, after checking
//! `D3D12_FEATURE_D3D12_OPTIONS6.VariableShadingRateTier >= TIER_1`.
//! When `vrs_mode` is `off` (default), zero D3D12 calls are issued.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_SHADING_RATE, D3D12_SHADING_RATE_1X1, D3D12_SHADING_RATE_2X1, D3D12_SHADING_RATE_2X2,
    D3D12_VARIABLE_SHADING_RATE_TIER_1, D3D12_VARIABLE_SHADING_RATE_TIER_NOT_SUPPORTED,
};

/// Requested per-draw Variable Rate Shading mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VrsMode {
    Off = 0,
    Rate2x1 = 1,
    Rate2x2 = 2,
}

impl VrsMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Rate2x1,
            2 => Self::Rate2x2,
            _ => Self::Off,
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "default" | "1x1" => Some(Self::Off),
            "2x1" | "1" => Some(Self::Rate2x1),
            "2x2" | "2" => Some(Self::Rate2x2),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Rate2x1 => "2x1",
            Self::Rate2x2 => "2x2",
        }
    }
}

static MODE: AtomicU8 = AtomicU8::new(VrsMode::Off as u8);
static HARDWARE_TIER: AtomicI32 = AtomicI32::new(D3D12_VARIABLE_SHADING_RATE_TIER_NOT_SUPPORTED.0);
static WARNED_UNSUPPORTED: AtomicBool = AtomicBool::new(false);

/// Sets the requested Variable Rate Shading mode (`off` by default).
pub fn ask(mode: VrsMode) {
    let prev = MODE.swap(mode as u8, Ordering::Relaxed);
    if prev != mode as u8 {
        tracing::info!(mode = mode.as_str(), "vrs: Variable Rate Shading mode set");
    }
}

/// Returns the currently requested Variable Rate Shading mode.
pub fn mode() -> VrsMode {
    VrsMode::from_u8(MODE.load(Ordering::Relaxed))
}

/// Records the host device's `D3D12_OPTIONS6.VariableShadingRateTier` once at startup.
pub(crate) fn set_hardware_tier(tier: i32) {
    HARDWARE_TIER.store(tier, Ordering::Release);
}

/// Returns the recorded hardware VRS tier (`0` = unsupported, `1` = Tier 1, `2` = Tier 2).
pub fn hardware_tier() -> i32 {
    HARDWARE_TIER.load(Ordering::Acquire)
}

/// Resolves the D3D12 shading rate to apply for `mode` on hardware reporting `tier`.
/// Returns `None` when `mode == VrsMode::Off` or when `tier < D3D12_VARIABLE_SHADING_RATE_TIER_1`.
pub fn effective_shading_rate(mode: VrsMode, tier: i32) -> Option<D3D12_SHADING_RATE> {
    if mode == VrsMode::Off || tier < D3D12_VARIABLE_SHADING_RATE_TIER_1.0 {
        return None;
    }
    match mode {
        VrsMode::Off => None,
        VrsMode::Rate2x1 => Some(D3D12_SHADING_RATE_2X1),
        VrsMode::Rate2x2 => Some(D3D12_SHADING_RATE_2X2),
    }
}

/// Applies the requested VRS rate to a graphics `HostList` before a draw.
/// Strictly a no-op (zero D3D12 API calls) when `vrs_mode == off` and no prior rate was set,
/// or on compute command lists, or on hardware below VRS Tier 1.
pub(crate) fn apply(list: &crate::host::HostList) {
    if list.compute {
        return;
    }
    let requested = mode();
    if requested == VrsMode::Off {
        if list.vrs_rate_raw() != 0 {
            // SAFETY: open graphics list on a device that previously passed the Tier 1+ check.
            unsafe { list.list7.RSSetShadingRate(D3D12_SHADING_RATE_1X1, None) };
            list.set_vrs_rate_raw(0);
        }
        return;
    }
    let tier = hardware_tier();
    let Some(rate) = effective_shading_rate(requested, tier) else {
        if !WARNED_UNSUPPORTED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                tier,
                requested = requested.as_str(),
                "vrs: GPU does not report D3D12_VARIABLE_SHADING_RATE_TIER_1+; leaving VRS off"
            );
        }
        return;
    };
    if list.vrs_rate_raw() == rate.0 {
        return;
    }
    // SAFETY: open graphics list (`!list.compute`), `tier >= TIER_1`, and `combiners = None`
    // is valid for both Tier 1 and Tier 2 VRS.
    unsafe { list.list7.RSSetShadingRate(rate, None) };
    list.set_vrs_rate_raw(rate.0);
}

/// Status string for the in-game menu when VRS is requested on unsupported hardware.
pub fn status() -> String {
    let m = mode();
    if m == VrsMode::Off {
        return String::new();
    }
    let tier = hardware_tier();
    if tier < D3D12_VARIABLE_SHADING_RATE_TIER_1.0 {
        "VRS unavailable: GPU does not report D3D12 VRS Tier 1+".to_owned()
    } else {
        format!("VRS Tier {tier} active ({})", m.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::D3D12_VARIABLE_SHADING_RATE_TIER_2;

    #[test]
    fn vrs_mode_parses_valid_and_rejects_invalid_values() {
        assert_eq!(VrsMode::parse("off"), Some(VrsMode::Off));
        assert_eq!(VrsMode::parse("default"), Some(VrsMode::Off));
        assert_eq!(VrsMode::parse("0"), Some(VrsMode::Off));
        assert_eq!(VrsMode::parse("1x1"), Some(VrsMode::Off));
        assert_eq!(VrsMode::parse("2x1"), Some(VrsMode::Rate2x1));
        assert_eq!(VrsMode::parse("2X1"), Some(VrsMode::Rate2x1));
        assert_eq!(VrsMode::parse("2x2"), Some(VrsMode::Rate2x2));
        assert_eq!(VrsMode::parse("4x4"), None);
        assert_eq!(VrsMode::parse("invalid"), None);
    }

    #[test]
    fn vrs_tier_gating_and_enum_mapping() {
        let unsupported = D3D12_VARIABLE_SHADING_RATE_TIER_NOT_SUPPORTED.0;
        let tier1 = D3D12_VARIABLE_SHADING_RATE_TIER_1.0;
        let tier2 = D3D12_VARIABLE_SHADING_RATE_TIER_2.0;

        // Off is always a no-op regardless of hardware tier.
        assert_eq!(effective_shading_rate(VrsMode::Off, unsupported), None);
        assert_eq!(effective_shading_rate(VrsMode::Off, tier1), None);
        assert_eq!(effective_shading_rate(VrsMode::Off, tier2), None);

        // Unsupported tier gates off every non-off mode.
        assert_eq!(effective_shading_rate(VrsMode::Rate2x1, unsupported), None);
        assert_eq!(effective_shading_rate(VrsMode::Rate2x2, unsupported), None);

        // Tier 1 and Tier 2 map 2x1 and 2x2 to the exact D3D12 shading rates.
        assert_eq!(
            effective_shading_rate(VrsMode::Rate2x1, tier1),
            Some(D3D12_SHADING_RATE_2X1)
        );
        assert_eq!(
            effective_shading_rate(VrsMode::Rate2x2, tier1),
            Some(D3D12_SHADING_RATE_2X2)
        );
        assert_eq!(
            effective_shading_rate(VrsMode::Rate2x1, tier2),
            Some(D3D12_SHADING_RATE_2X1)
        );
        assert_eq!(
            effective_shading_rate(VrsMode::Rate2x2, tier2),
            Some(D3D12_SHADING_RATE_2X2)
        );
    }
}
