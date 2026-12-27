//! Opt-in first-person base FOV at the title's final camera handoff, build 1.0.2.1.
//!
//! References (MIT, no code imported): ChuangHoward902/gta6-fov-wheel,
//! 83a740dc, README (nominal vertical FOV and lens scaling), and
//! erfet/VI-FirstPerson, 03f6642e, src/main.cpp (final frame vs feedback).
//! The director selection and stack call site below come from the local build.
//! See also larpcity/larp#490 for the horizontal 16:9 convention.
//!
//! Strict bit-exact default invariant: when `first_person_fov` is unset / `default`,
//! [`install`] returns immediately without placing any callhook.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_loader::callhook::{self, Regs};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const PUBLISH_CALL: usize = 0x00c6_cb20;
const PUBLISH: usize = 0x00f5_1cb0;
const STACK_FRAME: usize = 0x1d0;
const FOV: usize = 0x50;
const VIEW_STATE: usize = 0x0507_3c20;
const VIEW_VTABLE: usize = 0x065b_7d70;
const VIEW_MODE: usize = 0x98;
const GAMEPLAY_VTABLE: usize = 0x065b_6020;
const GAMEPLAY: usize = 0x099f_ece8;
const DIRECTOR: usize = 0x098c_14e8;
const DIRECTORS: usize = 0x098c_14f4;
const CAMERA: usize = 0x098c_1580;
const CAMERA_CLASS: usize = 0x098c_1590;
const CAMERAS: usize = 0x098c_15b4;
static BASE: AtomicUsize = AtomicUsize::new(0);

fn trace_lens() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| {
        std::env::var("LARP_TRACE_FOV")
            .or_else(|_| std::env::var("M6_TRACE_FOV"))
            .as_deref()
            == Ok("1")
    })
}

/// Apply a constant magnification change to the actual lens so a zoom,
/// including its easing, keeps the same ratio. Supports launcher choices
/// `55..=100` (and up to `120` horizontal 16:9 degrees); the title's frame
/// copy at `0x53afaa0` accepts `1..=130` vertical degrees.
fn adjusted(native: f32, horizontal: f32) -> Option<f32> {
    if !(50.0..=120.0).contains(&horizontal) || !(1.0..=130.0).contains(&native) {
        return None;
    }
    let half_tan = |degrees: f32| (f64::from(degrees).to_radians() * 0.5).tan();
    let scale = half_tan(horizontal) * (9.0 / 16.0) / half_tan(54.0);
    let vertical = (2.0 * (half_tan(native) * scale).atan()).to_degrees() as f32;
    (1.0..=130.0).contains(&vertical).then_some(vertical)
}

#[derive(Clone, Copy)]
struct Selection {
    gameplay: usize,
    director: usize,
    directors: u32,
    camera: usize,
    cameras: u32,
    class: u32,
}

impl Selection {
    fn gameplay_only(self) -> bool {
        self.directors == 1
            && self.gameplay != 0
            && self.director == self.gameplay
            && self.cameras == 1
            && self.camera != 0
            && matches!(self.class, 0x1f13_c983 | 0xa2e9_2989)
    }

    /// # Safety
    /// A live gameplay selection with its director and a live or null view.
    unsafe fn lens(self, base: usize, view: usize) -> Option<f32> {
        let director = self.director;
        // SAFETY: the live gameplay director's vtable, render state, contributing camera, and child.
        unsafe {
            if (director as *const usize).read() != base + GAMEPLAY_VTABLE
                || ((director + 0x258) as *const u32).read() != 1
                || ((director + 0x25e) as *const u8).read() != 0
                || ((director + 0x238) as *const usize).read() != self.camera
                || ((director + 0x910) as *const usize).read() != self.camera
            {
                return None;
            }
        }
        // Require actual mode 2, never the requested mode or its fallback.
        // SAFETY: the accessor returns a live view component or null.
        unsafe {
            if view == 0
                || (view as *const usize).read() != base + VIEW_VTABLE
                || ((view + VIEW_MODE) as *const u32).read() != 2
            {
                return None;
            }
            Some(((director + 0x180 + FOV) as *const f32).read())
        }
    }
}

// SAFETY: called synchronously by the camera thread between selection
// and publication, with the verified image mapped.
unsafe fn gameplay_lens(base: usize) -> Option<f32> {
    let selected = unsafe {
        Selection {
            gameplay: ((base + GAMEPLAY) as *const usize).read(),
            director: ((base + DIRECTOR) as *const usize).read(),
            directors: ((base + DIRECTORS) as *const u32).read(),
            camera: ((base + CAMERA) as *const usize).read(),
            cameras: ((base + CAMERAS) as *const u32).read(),
            class: ((base + CAMERA_CLASS) as *const u32).read(),
        }
    };
    if trace_lens() {
        static PREVIOUS: AtomicUsize = AtomicUsize::new(0);
        let state = ((selected.directors as usize) << 48)
            | ((selected.cameras as usize) << 32)
            | selected.class as usize;
        if PREVIOUS.swap(state, Ordering::Relaxed) != state {
            tracing::info!(
                "first-person FOV: directors={} cameras={} class={:08x} gameplay={}",
                selected.directors,
                selected.cameras,
                selected.class,
                selected.gameplay_only()
            );
        }
    }
    if !selected.gameplay_only() {
        return None;
    }

    // SAFETY: same zero-argument accessor as the F7 selector.
    let view_state =
        unsafe { std::mem::transmute::<usize, extern "C" fn() -> usize>(base + VIEW_STATE) };
    unsafe { selected.lens(base, view_state()) }
}

fn apply(lens: &mut f32, native: f32, horizontal: f32) {
    if lens.to_bits() == native.to_bits()
        && let Some(value) = adjusted(native, horizontal)
    {
        *lens = value;
    }
}

unsafe extern "C" fn before_publish(regs: *mut Regs) {
    let Some(horizontal) = larp_hle::settings::first_person_fov() else {
        return;
    };
    if !larp_hle::firstperson::on() {
        return;
    }
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: callhook stores the original return slot at the end of Regs.
    let regs = unsafe { &*regs };
    let caller_sp = std::ptr::addr_of!(regs.ret) as usize + size_of::<u64>();
    if base == 0
        || regs.ret as usize != base + PUBLISH_CALL + 5
        || regs.rcx as usize != caller_sp + STACK_FRAME
    {
        return;
    }
    if let Some(native) = unsafe { gameplay_lens(base) } {
        let lens = unsafe { &mut *((regs.rcx as usize + FOV) as *mut f32) };
        let before = *lens;
        apply(lens, native, horizontal);
        if trace_lens() {
            static FRAMES: AtomicUsize = AtomicUsize::new(0);
            let n = FRAMES.fetch_add(1, Ordering::Relaxed);
            if n < 3 || n.is_multiple_of(30) {
                tracing::info!(
                    "first-person FOV: frame={n} requested={horizontal} native={native:.3} input={before:.3} output={lens:.3}"
                );
            }
        }
    }
}

fn supported(hash: &str) -> bool {
    hash.eq_ignore_ascii_case(BUILD)
}

/// Called after the selector hook succeeds, before title startup.
/// Strict no-op when `first_person_fov` is unset / `default` (zero callhooks placed).
/// Verifies build hash and all 4 byte signatures before placing `redirect_call`;
/// fails closed with a single warning on mismatch.
///
/// # Safety
/// `base` is the mapped title image identified by `hash`, still idle.
pub(super) unsafe fn install(hash: &str, base: usize) {
    if larp_hle::settings::first_person_fov().is_none() {
        return;
    }
    if base == 0 || !supported(hash) {
        tracing::warn!("first-person FOV disabled: unsupported build hash (fail-closed)");
        return;
    }
    const CHECKS: &[(usize, &[u8])] = &[
        (PUBLISH_CALL - 8, &[0x48, 0x8d, 0x8c, 0x24, 0xd0, 1, 0, 0]),
        (0x00f5_202a, &[0xe8, 0x81, 0xd8, 0x45, 0x04]),
        (0x053a_fac5, &[0xc5, 0xfa, 0x11, 0x41, 0x50]),
        (VIEW_STATE, &[0x48, 0x83, 0xec, 0x28, 0xe8, 0xa7, 0, 0, 0]),
    ];
    for &(rva, expected) in CHECKS {
        // SAFETY: the hash pins all four ranges to mapped title code.
        if unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) }
            != expected
        {
            tracing::warn!("first-person FOV disabled: unexpected code at title+{rva:#x}");
            return;
        }
    }

    // SAFETY: verified idle image. redirect_call also checks the original
    // call target and preserves the publisher's ABI and registers.
    match unsafe { callhook::redirect_call(base + PUBLISH_CALL, base + PUBLISH, before_publish) } {
        Ok(()) => {
            BASE.store(base, Ordering::Release);
            tracing::debug!("first-person FOV: camera handoff at title+{PUBLISH_CALL:#x}");
        }
        Err(e) => tracing::warn!("first-person FOV disabled: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GAME: Selection = Selection {
        gameplay: 1,
        director: 1,
        directors: 1,
        camera: 2,
        cameras: 1,
        class: 0x1f13_c983,
    };

    #[test]
    fn launcher_fov_choices_adjust_cleanly() {
        for deg in [55.0, 65.0, 75.0, 85.0, 95.0, 100.0] {
            let v = adjusted(54.0, deg).expect("valid launcher FOV");
            assert!((1.0..=130.0).contains(&v), "deg={deg} -> {v}");
        }
        assert_eq!(adjusted(54.0, 49.0), None);
        assert_eq!(adjusted(54.0, 121.0), None);
    }

    #[test]
    fn only_the_single_gameplay_camera_qualifies() {
        assert!(GAME.gameplay_only());
        assert!(Selection { class: 0xa2e9_2989, ..GAME }.gameplay_only());
        for other in [
            Selection { director: 3, ..GAME },
            Selection { gameplay: 0, director: 0, ..GAME },
            Selection { directors: 2, ..GAME },
            Selection { camera: 0, ..GAME },
            Selection { cameras: 2, ..GAME },
            Selection { class: 0, ..GAME },
        ] {
            assert!(!other.gameplay_only());
        }
    }

    #[test]
    fn requires_a_current_first_person_view_and_matching_child() {
        let mut director = [0usize; 0x918 / 8];
        let mut view = [0usize; 0x100 / 8];
        director[0] = GAMEPLAY_VTABLE;
        director[0x258 / 8] = 1;
        director[0x238 / 8] = GAME.camera;
        director[0x910 / 8] = GAME.camera;
        director[(0x180 + FOV) / 8] = 54.0f32.to_bits() as usize;
        view[0] = VIEW_VTABLE;
        let read = |director: &[usize], view: &[usize]| {
            let address = director.as_ptr() as usize;
            let selected = Selection {
                director: address,
                gameplay: address,
                ..GAME
            };
            unsafe { selected.lens(0, view.as_ptr() as usize) }
        };
        for mode in [0, 1, 3] {
            view[VIEW_MODE / 8] = mode;
            assert_eq!(read(&director, &view), None);
        }
        view[VIEW_MODE / 8] = 2;
        assert_eq!(read(&director, &view), Some(54.0));
    }
}
