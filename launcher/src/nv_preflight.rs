//! Strictly read-only NVIDIA DRS shader heap preflight (`0x001ABC0F`).
//!
//! Dynamically loads `nvapi64.dll` from System32 via `LoadLibraryExW`/`GetProcAddress`,
//! opens a read-only DRS session, loads settings, queries `0x001ABC0F` on the `m6.exe`
//! profile (falling back to the `"M6 (shader heap)"` profile and global base profile),
//! and immediately destroys the session. NEVER calls any write/save DRS API.

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ShaderHeapStatus {
    #[default]
    Unchecked,
    Configured {
        mib: u32,
        profile: String,
    },
    Unset,
    Unavailable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeapSeverity {
    Good,
    Warn,
    Muted,
}

impl ShaderHeapStatus {
    pub fn classify(&self) -> (String, HeapSeverity) {
        match self {
            Self::Unchecked => ("Unchecked".into(), HeapSeverity::Warn),
            Self::Configured { mib, .. } if *mib >= 1024 => {
                (format!("{mib} MiB"), HeapSeverity::Good)
            }
            Self::Configured { mib, .. } => {
                (format!("{mib} MiB (< 1024)"), HeapSeverity::Warn)
            }
            Self::Unset => ("Default (512 MiB)".into(), HeapSeverity::Warn),
            Self::Unavailable => ("Unavailable".into(), HeapSeverity::Muted),
        }
    }

    pub fn summary_line(&self) -> String {
        match self {
            Self::Unchecked => "NVIDIA Shader Heap (0x001ABC0F): Unchecked".into(),
            Self::Configured { mib, profile } => {
                format!("NVIDIA Shader Heap (0x001ABC0F): {mib} MiB (profile: {profile})")
            }
            Self::Unset => {
                "NVIDIA Shader Heap (0x001ABC0F): Unset (driver default 512 MiB)".into()
            }
            Self::Unavailable => {
                "NVIDIA Shader Heap (0x001ABC0F): Unavailable (no NVIDIA DRS)".into()
            }
        }
    }
}

#[cfg(windows)]
pub fn query_shader_heap(exe_name: &str) -> ShaderHeapStatus {
    use std::ffi::c_void;
    use windows::core::{s, w};
    use windows::Win32::Foundation::FreeLibrary;
    use windows::Win32::System::LibraryLoader::{
        GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32,
    };

    const SHADER_HEAP_SETTING: u32 = 0x001A_BC0F;
    const M6_PROFILE_NAME: &str = "M6 (shader heap)";
    const UNICODE_LEN: usize = 2048;
    const OK: i32 = 0;
    const SETTING_NOT_FOUND: i32 = -160;
    const PROFILE_NOT_FOUND: i32 = -163;
    const EXECUTABLE_NOT_FOUND: i32 = -166;

    type Unicode = [u16; UNICODE_LEN];
    type Session = *mut c_void;
    type Handle = *mut c_void;

    #[repr(C)]
    struct DrsProfile {
        version: u32,
        name: Unicode,
        gpu_support: u32,
        is_predefined: u32,
        num_apps: u32,
        num_settings: u32,
    }

    #[repr(C)]
    struct DrsApplication {
        version: u32,
        is_predefined: u32,
        app_name: Unicode,
        friendly_name: Unicode,
        launcher: Unicode,
    }

    #[repr(C)]
    struct DrsSetting {
        version: u32,
        name: Unicode,
        id: u32,
        kind: u32,
        location: u32,
        is_current_predefined: u32,
        is_predefined_valid: u32,
        predefined: [u8; 4100],
        current: [u8; 4100],
    }

    const fn make_version<T>(v: u32) -> u32 {
        size_of::<T>() as u32 | (v << 16)
    }

    fn to_unicode(s: &str) -> Box<Unicode> {
        let mut out = Box::new([0u16; UNICODE_LEN]);
        for (slot, unit) in out.iter_mut().take(UNICODE_LEN - 1).zip(s.encode_utf16()) {
            *slot = unit;
        }
        out
    }

    fn from_unicode(s: &Unicode) -> String {
        let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
        String::from_utf16_lossy(&s[..end])
    }

    fn zeroed<T>() -> Box<T> {
        // SAFETY: all DRS structs are POD integers/arrays; zero is valid.
        unsafe { Box::new(std::mem::zeroed()) }
    }

    // SAFETY: Loads system nvapi64.dll read-only; frees on drop.
    let Ok(module) = (unsafe { LoadLibraryExW(w!("nvapi64.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32) })
    else {
        return ShaderHeapStatus::Unavailable;
    };
    struct LibGuard(windows::Win32::Foundation::HMODULE);
    impl Drop for LibGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = FreeLibrary(self.0);
            }
        }
    }
    let _lib = LibGuard(module);

    let Some(raw_query) = (unsafe { GetProcAddress(module, s!("nvapi_QueryInterface")) }) else {
        return ShaderHeapStatus::Unavailable;
    };
    let query: unsafe extern "C" fn(u32) -> *mut c_void =
        unsafe { std::mem::transmute(raw_query) };

    let fetch = |id: u32| -> Option<*mut c_void> {
        let p = unsafe { query(id) };
        (!p.is_null()).then_some(p)
    };

    let (
        Some(init_p),
        Some(create_p),
        Some(destroy_p),
        Some(load_p),
        Some(find_app_p),
        Some(find_prof_p),
        Some(base_prof_p),
        Some(get_set_p),
        Some(get_info_p),
    ) = (
        fetch(0x0150_E828), // NvAPI_Initialize
        fetch(0x0694_D52E), // NvAPI_DRS_CreateSession
        fetch(0xDAD9_CFF8), // NvAPI_DRS_DestroySession
        fetch(0x375D_BD6B), // NvAPI_DRS_LoadSettings
        fetch(0xEEE5_66B2), // NvAPI_DRS_FindApplicationByName
        fetch(0x7E4A_9A0B), // NvAPI_DRS_FindProfileByName
        fetch(0xDA84_66A0), // NvAPI_DRS_GetBaseProfile
        fetch(0x73BF_8338), // NvAPI_DRS_GetSetting
        fetch(0x61CD_6FD6), // NvAPI_DRS_GetProfileInfo
    )
    else {
        return ShaderHeapStatus::Unavailable;
    };

    let init: unsafe extern "C" fn() -> i32 = unsafe { std::mem::transmute(init_p) };
    if unsafe { init() } != OK {
        return ShaderHeapStatus::Unavailable;
    }

    let create_session: unsafe extern "C" fn(*mut Session) -> i32 =
        unsafe { std::mem::transmute(create_p) };
    let destroy_session: unsafe extern "C" fn(Session) -> i32 =
        unsafe { std::mem::transmute(destroy_p) };
    let load_settings: unsafe extern "C" fn(Session) -> i32 =
        unsafe { std::mem::transmute(load_p) };
    let find_app: unsafe extern "C" fn(Session, *const u16, *mut Handle, *mut DrsApplication) -> i32 =
        unsafe { std::mem::transmute(find_app_p) };
    let find_profile: unsafe extern "C" fn(Session, *const u16, *mut Handle) -> i32 =
        unsafe { std::mem::transmute(find_prof_p) };
    let get_base_profile: unsafe extern "C" fn(Session, *mut Handle) -> i32 =
        unsafe { std::mem::transmute(base_prof_p) };
    let get_setting: unsafe extern "C" fn(Session, Handle, u32, *mut DrsSetting) -> i32 =
        unsafe { std::mem::transmute(get_set_p) };
    let get_profile_info: unsafe extern "C" fn(Session, Handle, *mut DrsProfile) -> i32 =
        unsafe { std::mem::transmute(get_info_p) };

    let mut session: Session = std::ptr::null_mut();
    if unsafe { create_session(&mut session) } != OK || session.is_null() {
        return ShaderHeapStatus::Unavailable;
    }
    struct SessionGuard {
        session: Session,
        destroy: unsafe extern "C" fn(Session) -> i32,
    }
    impl Drop for SessionGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.destroy)(self.session);
            }
        }
    }
    let _guard = SessionGuard {
        session,
        destroy: destroy_session,
    };

    if unsafe { load_settings(session) } != OK {
        return ShaderHeapStatus::Unavailable;
    }

    let read_heap = |handle: Handle| -> Option<u32> {
        let mut setting = zeroed::<DrsSetting>();
        setting.version = make_version::<DrsSetting>(1);
        match unsafe { get_setting(session, handle, SHADER_HEAP_SETTING, &mut *setting) } {
            OK => {
                let bytes = u32::from_le_bytes(setting.current[..4].try_into().ok()?);
                (bytes > 0).then_some(bytes >> 20)
            }
            SETTING_NOT_FOUND => None,
            _ => None,
        }
    };

    let read_name = |handle: Handle, fallback: &str| -> String {
        let mut info = zeroed::<DrsProfile>();
        info.version = make_version::<DrsProfile>(1);
        if unsafe { get_profile_info(session, handle, &mut *info) } == OK {
            let name = from_unicode(&info.name);
            if !name.is_empty() {
                return name;
            }
        }
        fallback.into()
    };

    // 1. Check exe-bound profile (e.g. m6.exe).
    let exe = exe_name.trim();
    if !exe.is_empty() {
        let u_exe = to_unicode(exe);
        let mut handle: Handle = std::ptr::null_mut();
        let mut app = zeroed::<DrsApplication>();
        app.version = make_version::<DrsApplication>(1);
        let st = unsafe { find_app(session, u_exe.as_ptr(), &mut handle, &mut *app) };
        if st == OK && !handle.is_null() {
            if let Some(mib) = read_heap(handle) {
                return ShaderHeapStatus::Configured {
                    mib,
                    profile: read_name(handle, exe),
                };
            }
        } else if st != EXECUTABLE_NOT_FOUND {
            // Non-fatal lookup miss; fall through to named/global profile.
        }
    }

    // 2. Check explicit M6 profile by name.
    {
        let u_prof = to_unicode(M6_PROFILE_NAME);
        let mut handle: Handle = std::ptr::null_mut();
        let st = unsafe { find_profile(session, u_prof.as_ptr(), &mut handle) };
        if st == OK && !handle.is_null() {
            if let Some(mib) = read_heap(handle) {
                return ShaderHeapStatus::Configured {
                    mib,
                    profile: read_name(handle, M6_PROFILE_NAME),
                };
            }
        } else if st != PROFILE_NOT_FOUND {
            // Fall through to base profile.
        }
    }

    // 3. Check global base profile.
    {
        let mut handle: Handle = std::ptr::null_mut();
        if unsafe { get_base_profile(session, &mut handle) } == OK && !handle.is_null() {
            if let Some(mib) = read_heap(handle) {
                return ShaderHeapStatus::Configured {
                    mib,
                    profile: "Global".into(),
                };
            }
        }
    }

    ShaderHeapStatus::Unset
}

#[cfg(not(windows))]
pub fn query_shader_heap(_exe_name: &str) -> ShaderHeapStatus {
    ShaderHeapStatus::Unavailable
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeapApplyOutcome {
    Applied(u32),
    Canceled,
    Failed(String),
}

pub struct HeapApplyJob {
    rx: std::sync::mpsc::Receiver<HeapApplyOutcome>,
    target_mib: u32,
}

impl HeapApplyJob {
    pub fn target_mib(&self) -> u32 {
        self.target_mib
    }

    pub fn poll(&self) -> Option<HeapApplyOutcome> {
        match self.rx.try_recv() {
            Ok(outcome) => Some(outcome),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                Some(HeapApplyOutcome::Failed("Elevation helper stopped unexpectedly.".into()))
            }
        }
    }
}

/// Validates and builds `m6.exe` arguments for setting the NVIDIA shader heap (`1024` or `2048` MiB).
pub fn nv_profile_args(mb: u32) -> Result<Vec<String>, String> {
    if mb != 1024 && mb != 2048 {
        return Err(format!("Unsupported shader heap size: {mb} MiB (use 1024 or 2048)."));
    }
    Ok(vec!["nv-profile".into(), "--mb".into(), mb.to_string()])
}

#[cfg(windows)]
fn apply_shader_heap_blocking(m6_exe: &std::path::Path, mb: u32) -> HeapApplyOutcome {
    use std::os::windows::process::CommandExt;
    use std::process::Command;
    use crate::shortcuts::ps_single_quote;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    if !m6_exe.is_file() {
        return HeapApplyOutcome::Failed(format!("m6.exe not found: {}", m6_exe.display()));
    }
    let args = match nv_profile_args(mb) {
        Ok(a) => a,
        Err(e) => return HeapApplyOutcome::Failed(e),
    };
    let ps_args = args
        .iter()
        .map(|a| ps_single_quote(a))
        .collect::<Vec<_>>()
        .join(",");
    let script = format!(
        "try {{ \
           $p = Start-Process -FilePath {} -ArgumentList @({ps_args}) -Verb RunAs -Wait -PassThru -ErrorAction Stop; \
           exit $p.ExitCode \
         }} catch {{ \
           $m = $_.Exception.Message; \
           if ($m -match 'canceled|cancelled|1223') {{ exit 1223 }} \
           [Console]::Error.WriteLine($m); \
           exit 1 \
         }}",
        ps_single_quote(&m6_exe.to_string_lossy())
    );
    match Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            &script,
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
    {
        Ok(out) => match out.status.code() {
            Some(0) => HeapApplyOutcome::Applied(mb),
            Some(1223) => HeapApplyOutcome::Canceled,
            code => {
                let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
                if err.is_empty() {
                    HeapApplyOutcome::Failed(format!(
                        "m6.exe nv-profile exited with code {}",
                        code.map_or_else(|| "unknown".into(), |c| c.to_string())
                    ))
                } else {
                    HeapApplyOutcome::Failed(err)
                }
            }
        },
        Err(e) => HeapApplyOutcome::Failed(format!("Failed to start elevation helper: {e}")),
    }
}

#[cfg(not(windows))]
fn apply_shader_heap_blocking(_m6_exe: &std::path::Path, _mb: u32) -> HeapApplyOutcome {
    HeapApplyOutcome::Failed("NVIDIA DRS shader heap configuration is Windows-only.".into())
}

/// Spawns an elevated `m6.exe nv-profile --mb <mb>` on a background thread (prompts UAC once).
pub fn start_apply_shader_heap(m6_exe: std::path::PathBuf, mb: u32) -> HeapApplyJob {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let outcome = apply_shader_heap_blocking(&m6_exe, mb);
        let _ = tx.send(outcome);
    });
    HeapApplyJob { rx, target_mib: mb }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nv_profile_args_validates_allowed_sizes() {
        assert_eq!(
            nv_profile_args(1024).unwrap(),
            vec!["nv-profile", "--mb", "1024"]
        );
        assert_eq!(
            nv_profile_args(2048).unwrap(),
            vec!["nv-profile", "--mb", "2048"]
        );
        assert!(nv_profile_args(512).is_err());
        assert!(nv_profile_args(0).is_err());
    }

    #[test]
    fn shader_heap_classification_covers_all_states() {
        assert_eq!(
            ShaderHeapStatus::Configured {
                mib: 2048,
                profile: "M6".into()
            }
            .classify(),
            ("2048 MiB".into(), HeapSeverity::Good)
        );
        assert_eq!(
            ShaderHeapStatus::Configured {
                mib: 1024,
                profile: "M6".into()
            }
            .classify(),
            ("1024 MiB".into(), HeapSeverity::Good)
        );
        assert_eq!(
            ShaderHeapStatus::Configured {
                mib: 512,
                profile: "Global".into()
            }
            .classify(),
            ("512 MiB (< 1024)".into(), HeapSeverity::Warn)
        );
        assert_eq!(
            ShaderHeapStatus::Unset.classify(),
            ("Default (512 MiB)".into(), HeapSeverity::Warn)
        );
        assert_eq!(
            ShaderHeapStatus::Unavailable.classify(),
            ("Unavailable".into(), HeapSeverity::Muted)
        );
    }
}
