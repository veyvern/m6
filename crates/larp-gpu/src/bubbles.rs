//! Indirect budget zeroing policy (`LARP_BUDGET_ZERO_AT_CLOSE`).
//!
//! When enabled (default ON; opt out via `LARP_BUDGET_ZERO_AT_CLOSE=0`),
//! each host list zeros its device-local `card_budget` buffer at list close
//! right after copying telemetry out, leaving it in `COMMON` so the next
//! recording skips the mid-list `WriteBufferImmediate` + 2 barriers.

use std::sync::OnceLock;

pub(super) fn budget_zero_at_close() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_BUDGET_ZERO_AT_CLOSE")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "off" | "false" | "no" | "OFF" | "FALSE" | "NO")
        );
        if on {
            tracing::info!("bubbles (LARP_BUDGET_ZERO_AT_CLOSE=1): indirect budget zeroed at list close");
        }
        on
    })
}

pub(super) fn zero_at_begin(zero_at_close: bool, previously_primed: bool) -> bool {
    !zero_at_close || !previously_primed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_use_zeros_even_when_zeroing_at_close_is_enabled() {
        assert!(zero_at_begin(true, false));
    }

    #[test]
    fn only_a_primed_close_skips_begin_zeroing() {
        assert!(!zero_at_begin(true, true));
        assert!(zero_at_begin(false, true));
    }
}
