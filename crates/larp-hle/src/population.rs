//! Opt-in live crowd/traffic population scaling (`larp_game::hooks::Population`)
//! for reducing dense-scene CPU and draw overhead.
//!
//! Population density getters in the title return an `f32` multiplier in `xmm0`.
//! When both `crowd_density` and `traffic_density` are left at default / `100%`,
//! `crowd_active()` and `traffic_active()` stay `false` so zero detours are
//! installed and Series S Canonical runs bit-exact.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const MAX_DENSITY_SCALE: f32 = 1.5;

struct HookTargets {
    crowd_cap: &'static AtomicU32,
    crowd: &'static AtomicU32,
    traffic: &'static AtomicU32,
}

struct PopulationState {
    crowd_scale_bits: AtomicU32,
    crowd_cap_scale_bits: AtomicU32,
    traffic_scale_bits: AtomicU32,
    crowd_hooked: AtomicBool,
    traffic_hooked: AtomicBool,
    targets: OnceLock<HookTargets>,
}

static STATE: PopulationState = PopulationState::new();

fn clamp_scale(scale: Option<f32>) -> f32 {
    match scale {
        Some(v) if v.is_finite() => v.clamp(0.0, MAX_DENSITY_SCALE),
        _ => 1.0,
    }
}

fn is_non_default_scale(v: f32) -> bool {
    (v - 1.0).abs() >= 1e-4
}

impl PopulationState {
    const fn new() -> Self {
        Self {
            crowd_scale_bits: AtomicU32::new(1.0_f32.to_bits()),
            crowd_cap_scale_bits: AtomicU32::new(1.0_f32.to_bits()),
            traffic_scale_bits: AtomicU32::new(1.0_f32.to_bits()),
            crowd_hooked: AtomicBool::new(false),
            traffic_hooked: AtomicBool::new(false),
            targets: OnceLock::new(),
        }
    }

    fn set_hook_targets(
        &self,
        crowd_cap: &'static AtomicU32,
        crowd: &'static AtomicU32,
        traffic: &'static AtomicU32,
    ) {
        let _ = self.targets.set(HookTargets {
            crowd_cap,
            crowd,
            traffic,
        });
        self.sync_targets();
    }

    fn mark_hooked(&self, crowd: bool, traffic: bool) {
        self.crowd_hooked.store(crowd, Ordering::Release);
        self.traffic_hooked.store(traffic, Ordering::Release);
        self.sync_targets();
    }

    fn sync_targets(&self) {
        if let Some(t) = self.targets.get() {
            t.crowd_cap.store(self.effective_crowd_cap().to_bits(), Ordering::Release);
            t.crowd.store(self.effective_crowd().to_bits(), Ordering::Release);
            t.traffic.store(self.effective_traffic().to_bits(), Ordering::Release);
        }
    }

    fn set_crowd(&self, scale: Option<f32>) {
        let s = clamp_scale(scale);
        let cap = s.min(1.0).to_bits();
        let dens = s.to_bits();
        self.crowd_cap_scale_bits.store(cap, Ordering::Release);
        self.crowd_scale_bits.store(dens, Ordering::Release);
        self.sync_targets();
    }

    fn crowd(&self) -> f32 {
        f32::from_bits(self.crowd_scale_bits.load(Ordering::Acquire))
    }

    fn crowd_cap(&self) -> f32 {
        f32::from_bits(self.crowd_cap_scale_bits.load(Ordering::Acquire))
    }

    fn is_crowd_hooked(&self) -> bool {
        self.crowd_hooked.load(Ordering::Acquire)
    }

    fn effective_crowd(&self) -> f32 {
        if self.is_crowd_hooked() {
            self.crowd()
        } else {
            1.0
        }
    }

    fn effective_crowd_cap(&self) -> f32 {
        if self.is_crowd_hooked() {
            self.crowd_cap()
        } else {
            1.0
        }
    }

    fn set_traffic(&self, scale: Option<f32>) {
        let dens = clamp_scale(scale).to_bits();
        self.traffic_scale_bits.store(dens, Ordering::Release);
        self.sync_targets();
    }

    fn traffic(&self) -> f32 {
        f32::from_bits(self.traffic_scale_bits.load(Ordering::Acquire))
    }

    fn is_traffic_hooked(&self) -> bool {
        self.traffic_hooked.load(Ordering::Acquire)
    }

    fn effective_traffic(&self) -> f32 {
        if self.is_traffic_hooked() {
            self.traffic()
        } else {
            1.0
        }
    }

    fn crowd_status(&self) -> String {
        if self.is_crowd_hooked() || !is_non_default_scale(self.crowd()) {
            String::new()
        } else {
            "Crowd density hooks take effect on restart (or are unavailable for this build).".to_owned()
        }
    }

    fn traffic_status(&self) -> String {
        if self.is_traffic_hooked() || !is_non_default_scale(self.traffic()) {
            String::new()
        } else {
            "Traffic density hooks take effect on restart (or are unavailable for this build).".to_owned()
        }
    }
}

/// Registers local hook atomics in the binary crate so naked detours can
/// load scale factors with a single local RIP-relative `vmulss`.
pub fn set_hook_targets(
    crowd_cap: &'static AtomicU32,
    crowd: &'static AtomicU32,
    traffic: &'static AtomicU32,
) {
    STATE.set_hook_targets(crowd_cap, crowd, traffic);
}

/// Marks whether crowd and traffic hook groups were placed cleanly for this
/// executable build. Incomplete or unrequested groups stay locked at `1.0`.
pub fn mark_hooked(crowd: bool, traffic: bool) {
    STATE.mark_hooked(crowd, traffic);
}

/// Whether `crowd_density` was explicitly set to a non-default (`!= 100%`) scale.
pub fn crowd_active() -> bool {
    is_non_default_scale(STATE.crowd())
}

/// Whether `traffic_density` was explicitly set to a non-default (`!= 100%`) scale.
pub fn traffic_active() -> bool {
    is_non_default_scale(STATE.traffic())
}

/// Sets the live ambient pedestrian & scenario crowd density multiplier (`0.0..=1.5`, `None` -> `1.0`).
/// Desired active-pool cap scale is clamped to `<= 1.0` so pool capacity is never exceeded.
pub fn set_crowd(scale: Option<f32>) {
    STATE.set_crowd(scale);
}

/// Current requested pedestrian crowd density multiplier.
pub fn crowd() -> f32 {
    STATE.crowd()
}

/// Current requested pedestrian desired-cap multiplier (clamped to `<= 1.0`).
pub fn crowd_cap() -> f32 {
    STATE.crowd_cap()
}

/// Sets the live road & parked traffic density multiplier (`0.0..=1.5`, `None` -> `1.0`).
pub fn set_traffic(scale: Option<f32>) {
    STATE.set_traffic(scale);
}

/// Current requested vehicle traffic density multiplier.
pub fn traffic() -> f32 {
    STATE.traffic()
}

/// Status string for F10 `crowd_density` diagnostics.
pub fn crowd_status() -> String {
    STATE.crowd_status()
}

/// Status string for F10 `traffic_density` diagnostics.
pub fn traffic_status() -> String {
    STATE.traffic_status()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crowd_and_traffic_scales_clamp_safely_and_default_inactive() {
        let state = PopulationState::new();
        assert!(!is_non_default_scale(state.crowd()));
        assert!(!is_non_default_scale(state.traffic()));

        state.set_crowd(None);
        assert_eq!(state.crowd(), 1.0);
        assert_eq!(state.crowd_cap(), 1.0);
        assert!(!is_non_default_scale(state.crowd()));

        state.set_crowd(Some(1.0));
        assert!(!is_non_default_scale(state.crowd()));

        state.set_crowd(Some(-0.5));
        assert_eq!(state.crowd(), 0.0);
        assert_eq!(state.crowd_cap(), 0.0);
        assert!(is_non_default_scale(state.crowd()));

        state.set_crowd(Some(2.5));
        assert_eq!(state.crowd(), 1.5);
        assert_eq!(state.crowd_cap(), 1.0);
        state.set_crowd(Some(f32::NAN));
        assert_eq!(state.crowd(), 1.0);

        state.set_traffic(None);
        assert_eq!(state.traffic(), 1.0);
        state.set_traffic(Some(-1.0));
        assert_eq!(state.traffic(), 0.0);
        state.set_traffic(Some(3.0));
        assert_eq!(state.traffic(), 1.5);
        state.set_traffic(Some(f32::INFINITY));
        assert_eq!(state.traffic(), 1.0);
    }

    #[test]
    fn partial_hook_readiness_locks_failed_group_scales() {
        static TEST_CROWD_CAP: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
        static TEST_CROWD: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
        static TEST_TRAFFIC: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());

        let state = PopulationState::new();
        let bits = |a: &AtomicU32| f32::from_bits(a.load(Ordering::Acquire));

        state.set_crowd(Some(0.4));
        state.set_traffic(Some(0.6));
        state.set_hook_targets(&TEST_CROWD_CAP, &TEST_CROWD, &TEST_TRAFFIC);
        assert_eq!(bits(&TEST_CROWD_CAP), 1.0);
        assert_eq!(bits(&TEST_CROWD), 1.0);
        assert_eq!(bits(&TEST_TRAFFIC), 1.0);

        state.mark_hooked(false, true);
        assert_eq!(bits(&TEST_CROWD_CAP), 1.0);
        assert_eq!(bits(&TEST_CROWD), 1.0);
        assert!((bits(&TEST_TRAFFIC) - 0.6).abs() < 1e-6);

        state.mark_hooked(true, true);
        assert!((bits(&TEST_CROWD_CAP) - 0.4).abs() < 1e-6);
        assert!((bits(&TEST_CROWD) - 0.4).abs() < 1e-6);
        assert!((bits(&TEST_TRAFFIC) - 0.6).abs() < 1e-6);
    }
}
