//! Publish finished graphics command lists before waiting on the next recording job.
//! Adapted from Tequila / LarpSandwich Native (`engine/hand_over.rs`, GPL-3.0-or-later)
//! for M6's hook architecture (compatible with `heap_events::enqueueing_lists` detours).
//!
//! When the render thread walks recording jobs in frame order (`+0x43C3D41`), it appends
//! each finished job's graphics lists (`+0x43C3D69 -> +0x51706A0 -> +0x2A42D0`) and only
//! flushes to the GPU queue once 32 lists accumulate (`+0x2A451D`). If the next job in
//! order is not done yet (`*(r14 + 0x28) == 0`), the render thread blocks on that job's
//! event while holding 8..31 finished lists that the GPU could already execute.
//!
//! Instead of inspecting raw stack offsets inside `+0x2A42D0` (which breaks when
//! `heap_events::enqueueing_lists` detours `+0x2A42D0`), we wrap the ordered call site
//! (`+0x43C3D69`) to record the render thread's Win64 ThreadId (`gs:[0x48]`) in
//! `ORDERED_WAIT_TID` iff `r12 > 1 && *(r14 + 0x28) == 0`, call `+0x51706A0`, and clear
//! `ORDERED_WAIT_TID` on return. At `+0x2A451D`, `threshold()` lowers the flush limit
//! from 32 to 8 iff `gs:[0x48] == ORDERED_WAIT_TID` (never affecting worker kicks).
//!
//! Kill-switch: `M6_HAND_OVER=0` disables. Fails closed on any byte mismatch.

use std::sync::atomic::{AtomicU32, AtomicU64};

struct Site {
    at: usize,
    bytes: &'static [u8],
}

// Retail build `b99f876b74d4a77f` verified sites.
const ORDERED: Site = Site {
    at: 0x43C_3D41,
    bytes: &[
        0x4C, 0x8D, 0x35, 0x40, 0x81, 0x87, 0x05, 0x4C, 0x89, 0xF1, 0x49, 0x8D, 0x6E, 0xD8, 0xE8,
        0xBC, 0x91, 0x1E, 0x01, 0x49, 0x8B, 0x4E, 0xF0, 0xE8, 0x73, 0x47, 0xDB, 0xFB, 0x49, 0x8B,
        0x4E, 0xE8, 0x4C, 0x89, 0x79, 0x18, 0x48, 0x89, 0x69, 0x20, 0xE8, 0x32, 0xC9, 0xDA, 0x00,
        0x49, 0x83, 0xC6, 0x30, 0x49, 0xFF, 0xCC, 0x75, 0xD1,
    ],
};
/// `call +0x51706A0` inside `ORDERED`.
const ORDERED_CALL: Site = Site {
    at: 0x43C_3D69,
    bytes: &[0xE8, 0x32, 0xC9, 0xDA, 0x00],
};
const CLEARED: Site = Site { at: 0x55C_C04D, bytes: &[0xC6, 0x41, 0x20, 0x00] };
const DONE: Site = Site { at: 0x4DE_B5B6, bytes: &[0xC6, 0x46, 0x20, 0x01] };
const APPEND: Site = Site { at: 0x517_06A0, bytes: &[0xE9, 0x2B, 0x3C, 0x13, 0xFB] };
const ENTRY: Site = Site {
    at: 0x2A_42D0,
    bytes: &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC,
        0x48,
    ],
};
const COUNT: Site = Site {
    at: 0x2A_4500,
    bytes: &[
        0xB0, 0x01, 0xF6, 0xC1, 0x01, 0x75, 0x1C, 0x8B, 0x05, 0xC7, 0x19, 0x34, 0x07, 0x31, 0xC9,
        0x2B, 0x05, 0xBB, 0x19, 0x34, 0x07, 0x0F, 0x92, 0xC1, 0xC1, 0xE1, 0x08, 0x01, 0xC8,
    ],
};
const LIMIT: Site = Site { at: 0x2A_451D, bytes: &[0x83, 0xF8, 0x20, 0x0F, 0x93, 0xC0] };
const CALLBACK: Site = Site {
    at: 0x2A_4523,
    bytes: &[0x48, 0x8B, 0x73, 0x18, 0x48, 0x85, 0xF6, 0x74, 0x4A],
};
const POST: Site = Site {
    at: 0x2A_4576,
    bytes: &[
        0x84, 0xC0, 0x74, 0x11, 0x48, 0x8D, 0x0D, 0x17, 0xC9, 0x33, 0x07, 0x48, 0x8D, 0x54, 0x24,
        0x30, 0xE8, 0xF5, 0x6C, 0xE1, 0x04,
    ],
};

const SITES: &[&Site] = &[&ORDERED, &CLEARED, &DONE, &APPEND, &ENTRY, &COUNT, &LIMIT, &CALLBACK, &POST];

const EARLY: u32 = 8;
const NORMAL: u32 = 32;

/// Non-zero Win64 ThreadId (`gs:[0x48]`) while the render thread is inside the
/// ordered append call and the next recording job in the wave is not done yet.
static ORDERED_WAIT_TID: AtomicU32 = AtomicU32::new(0);
/// Diagnostic count of early flushes triggered (`8..32` lists).
static EARLY_FLUSHES: AtomicU64 = AtomicU64::new(0);

fn enabled() -> bool {
    !std::env::var("M6_HAND_OVER").is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// Replaces `call APPEND` at `+0x43C3D69`.
/// Inputs from the stub: `r10 = &ORDERED_WAIT_TID`, `r11 = base + APPEND.at`.
/// Preserves all Win64 argument registers (`rcx`, `rdx`, `r8`, `r9`) and callee-saved
/// `r12` (jobs left) / `r14` (`&job.turn`).
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "system" fn ordered_append_trampoline() {
    core::arch::naked_asm!(
        "sub rsp, 0x28",
        "cmp r12d, 1",
        "jbe 2f",
        "cmp byte ptr [r14 + 0x28], 0",
        "jne 2f",
        "mov eax, dword ptr gs:[0x48]",
        "mov dword ptr [r10], eax",
        "call r11",
        "lea r10, [rip + {tid}]",
        "mov dword ptr [r10], 0",
        "add rsp, 0x28",
        "ret",
        "2:",
        "call r11",
        "add rsp, 0x28",
        "ret",
        tid = sym ORDERED_WAIT_TID,
    )
}

/// Replaces `cmp eax, 0x20; setae al` at `+0x2A451D`.
/// Inputs from the stub: `r10 = &ORDERED_WAIT_TID`, `r11 = &EARLY_FLUSHES`.
/// Only `al` and scratch `rcx` are touched (exact contract of `LIMIT`..`CALLBACK`).
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "system" fn threshold_trampoline() {
    core::arch::naked_asm!(
        "cmp eax, {normal}",
        "jae 2f",
        "cmp eax, {early}",
        "jb 2f",
        "mov ecx, dword ptr gs:[0x48]",
        "cmp ecx, dword ptr [r10]",
        "jne 2f",
        "inc qword ptr [r11]",
        "mov al, 1",
        "ret",
        "2:",
        "cmp eax, {normal}",
        "setae al",
        "ret",
        normal = const NORMAL,
        early = const EARLY,
    )
}

fn ordered_call_stub(append_addr: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(34);
    code.extend([0x49, 0xBA]); // mov r10, &ORDERED_WAIT_TID
    code.extend((&raw const ORDERED_WAIT_TID as usize).to_le_bytes());
    code.extend([0x49, 0xBB]); // mov r11, base + APPEND.at
    code.extend(append_addr.to_le_bytes());
    code.extend([0xFF, 0x25, 0, 0, 0, 0]); // jmp [rip]
    code.extend((ordered_append_trampoline as *const () as usize).to_le_bytes());
    code
}

fn limit_stub() -> Vec<u8> {
    let mut code = Vec::with_capacity(34);
    code.extend([0x49, 0xBA]); // mov r10, &ORDERED_WAIT_TID
    code.extend((&raw const ORDERED_WAIT_TID as usize).to_le_bytes());
    code.extend([0x49, 0xBB]); // mov r11, &EARLY_FLUSHES
    code.extend((&raw const EARLY_FLUSHES as usize).to_le_bytes());
    code.extend([0xFF, 0x25, 0, 0, 0, 0]); // jmp [rip]
    code.extend((threshold_trampoline as *const () as usize).to_le_bytes());
    code
}

unsafe fn verify_sites(base: usize) -> Result<(), String> {
    for site in SITES {
        // SAFETY: idle loaded image at `base`, caller guarantees valid code range.
        let actual = unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) };
        if actual != site.bytes {
            return Err(format!("byte mismatch at +{:#x}", site.at));
        }
    }
    Ok(())
}

/// Installs early finished-list handoff on the idle loaded image at `base`
/// (before `heap_events` detours `+0x2A42D0` and before title threads start).
pub fn install(blake3_hex: &str, base: usize) {
    if !enabled() {
        tracing::info!("graphics batches: keeping the engine's limit (M6_HAND_OVER=0)");
        return;
    }
    if larp_game::hooks::hooks(blake3_hex).is_none() {
        return;
    }
    // SAFETY: idle loaded image before title threads start; fail-closed on mismatch.
    if let Err(why) = unsafe { verify_sites(base) } {
        tracing::warn!("graphics batches: keeping the engine's limit ({why})");
        return;
    }
    let call_stub = ordered_call_stub(base + APPEND.at);
    let lim_stub = limit_stub();
    // SAFETY: verified idle image; both call sites match exact expected bytes.
    if let Err(e) = unsafe { larp_loader::call_stub(base + LIMIT.at, LIMIT.bytes, &lim_stub) } {
        tracing::warn!(error = %e, "graphics batches: limit patch failed; keeping engine limit");
        return;
    }
    if let Err(e) = unsafe { larp_loader::call_stub(base + ORDERED_CALL.at, ORDERED_CALL.bytes, &call_stub) } {
        // `ORDERED_WAIT_TID` stays 0, so `LIMIT` stays a pure no-op (`>= 32`).
        tracing::warn!(error = %e, "graphics batches: ordered-call patch failed; staying at normal limit");
        return;
    }
    tracing::info!("graphics batches: early handoff active ({EARLY}..{NORMAL} lists before recording wait, M6_HAND_OVER)");
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering::Relaxed;

    use super::*;

    #[test]
    fn teb_gs48_matches_get_current_thread_id() {
        let win_tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let teb_tid: u32;
        unsafe {
            core::arch::asm!("mov {:e}, dword ptr gs:[0x48]", out(reg) teb_tid, options(nostack, readonly, preserves_flags));
        }
        assert_eq!(teb_tid, win_tid);
    }

    #[test]
    fn threshold_only_lowers_for_matching_thread_id() {
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let eval = |count: u32| -> u8 {
            let mut eax = count;
            unsafe {
                core::arch::asm!(
                    "call {tramp}",
                    tramp = sym threshold_trampoline,
                    inout("eax") eax,
                    in("r10") &raw const ORDERED_WAIT_TID,
                    in("r11") &raw const EARLY_FLUSHES,
                    lateout("rcx") _,
                    clobber_abi("system"),
                );
            }
            (eax & 0xFF) as u8
        };

        // Inactive (TID = 0): normal 32 threshold.
        ORDERED_WAIT_TID.store(0, Relaxed);
        assert_eq!(eval(7), 0);
        assert_eq!(eval(8), 0);
        assert_eq!(eval(31), 0);
        assert_eq!(eval(32), 1);

        // Different thread ID (simulates concurrent worker kick): normal 32 threshold.
        ORDERED_WAIT_TID.store(tid.wrapping_add(1).max(1), Relaxed);
        assert_eq!(eval(8), 0);
        assert_eq!(eval(31), 0);
        assert_eq!(eval(32), 1);

        // Matching render thread ID: early 8 threshold.
        let before = EARLY_FLUSHES.load(Relaxed);
        ORDERED_WAIT_TID.store(tid, Relaxed);
        assert_eq!(eval(7), 0);
        assert_eq!(eval(8), 1);
        assert_eq!(eval(31), 1);
        assert_eq!(eval(32), 1);
        assert_eq!(EARLY_FLUSHES.load(Relaxed), before + 2);

        ORDERED_WAIT_TID.store(0, Relaxed);
    }
}
