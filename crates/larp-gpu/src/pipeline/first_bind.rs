//! The first `SetPipelineState` of each host pipeline, one thread at a time.
//!
//! Ported from `ka1qux/clancy-larp@a5e7b7c` (GPL-3.0-or-later).
//! Multiple recording threads binding a brand-new PSO simultaneously can race
//! inside NVIDIA's `nvwgf2umx.dll` first-bind lazy init (`+0x444` null deref).
//! Serializing the first bind per 64-way address stripe costs one `Acquire` load
//! on every subsequent bind. `LARP_PSO_FIRST_BIND_LOCK=0` / `M6_PSO_FIRST_BIND_LOCK=0`
//! turns it off.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

#[derive(Default)]
pub(crate) struct FirstBind(AtomicBool);

const STRIPES: usize = 64;
static LOCKS: [Mutex<()>; STRIPES] = [const { Mutex::new(()) }; STRIPES];

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let val = std::env::var("LARP_PSO_FIRST_BIND_LOCK")
            .or_else(|_| std::env::var("M6_PSO_FIRST_BIND_LOCK"))
            .ok();
        let on = asked(val.as_deref());
        if !on {
            tracing::info!("pipelines: first binds are not serialized (LARP_PSO_FIRST_BIND_LOCK=0)");
        }
        on
    })
}

fn asked(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        ["0", "off", "false", "no"]
            .iter()
            .any(|off| v.trim().eq_ignore_ascii_case(off))
    })
}

fn stripe(key: usize) -> usize {
    let mixed = (key as u64 >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (mixed >> 58) as usize & (STRIPES - 1)
}

impl FirstBind {
    pub(crate) fn run<R>(&self, key: usize, bind: impl FnOnce() -> R) -> R {
        if self.0.load(Ordering::Acquire) || !enabled() {
            return bind();
        }
        self.run_locked(key, bind)
    }

    #[cold]
    #[inline(never)]
    fn run_locked<R>(&self, key: usize, bind: impl FnOnce() -> R) -> R {
        let _held = LOCKS[stripe(key)].lock().unwrap_or_else(|e| e.into_inner());
        let out = bind();
        self.0.store(true, Ordering::Release);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_bind_lock_flag_and_stripe_spread() {
        for on in [None, Some(""), Some("1"), Some("on"), Some(" yes ")] {
            assert!(asked(on), "{on:?}");
        }
        for off in [Some("0"), Some(" off\r"), Some("FALSE"), Some("No")] {
            assert!(!asked(off), "{off:?}");
        }
        let used: std::collections::HashSet<usize> = (0..256usize)
            .map(|i| stripe(0x1_2340_0000 + i * 0x100))
            .collect();
        assert!(used.iter().all(|&s| s < STRIPES));
        assert!(used.len() > STRIPES / 2);

        let fb = FirstBind::default();
        assert_eq!(fb.run(0x1000, || 42), 42);
        assert!(fb.0.load(Ordering::Acquire));
    }
}
