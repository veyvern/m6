use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use crate::controls_io::ControlsConfig;
use crate::overlays_io::{isolated_cache_dir, VisualTweaks};
use crate::profile::{validate_profile, Profile, FIELDS, PENDING};
use crate::profiles_io::LauncherConfig;
use crate::saves::sha256_file;

#[derive(Clone, Debug)]
pub struct RuntimePaths {
    pub m6_exe: PathBuf,
    pub game_dir: PathBuf,
    pub data_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub title_id: String,
}

impl RuntimePaths {
    pub fn from_config(cfg: &LauncherConfig) -> Self {
        let data_dir = PathBuf::from(&cfg.data_dir);
        let title_id = detect_title_id(&data_dir).unwrap_or_else(|| "7952987A".into());
        Self {
            m6_exe: PathBuf::from(&cfg.m6_exe),
            game_dir: PathBuf::from(&cfg.game_dir),
            data_dir,
            cache_dir: PathBuf::from(&cfg.cache_dir),
            logs_dir: PathBuf::from(&cfg.logs_dir),
            title_id,
        }
    }

    pub fn settings_ini_path(&self) -> PathBuf {
        self.data_dir.join(&self.title_id).join("settings.ini")
    }

    pub fn saves_dir(&self) -> PathBuf {
        self.data_dir.join(&self.title_id).join("saves")
    }

    pub fn bin_dir(&self) -> PathBuf {
        self.m6_exe
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    }

    pub fn larp_root(&self) -> PathBuf {
        self.bin_dir()
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.bin_dir())
    }
}

fn detect_title_id(data_dir: &Path) -> Option<String> {
    let entries = fs::read_dir(data_dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if entry.file_type().is_ok_and(|ft| ft.is_dir())
            && (p.join("settings.ini").is_file() || p.join("saves").is_dir())
        {
            return Some(entry.file_name().to_string_lossy().to_string());
        }
    }
    None
}

#[derive(Clone, Debug, Default)]
pub struct RuntimeStatus {
    pub exe_exists: bool,
    pub exe_sha256: String,
    pub exe_sha256_short: String,
    pub game_ok: bool,
    pub tier0_shaders: usize,
    pub tier0_pipelines: usize,
    pub tier1_psos: usize,
    pub playlog_path: Option<PathBuf>,
    pub playlog_tail: Vec<String>,
}

fn count_files_rec(dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut n = 0usize;
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_file() {
            n += 1;
        } else if ft.is_dir() {
            n += count_files_rec(&entry.path());
        }
    }
    n
}

fn count_top_files(dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|ft| ft.is_file()))
        .count()
}

fn count_tier0_pipelines(pipelines_root: &Path) -> usize {
    let Ok(entries) = fs::read_dir(pipelines_root) else {
        return 0;
    };
    let mut blob_count = 0usize;
    let mut saw_blob_dir = false;
    let mut fallback = 0usize;
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if ft.is_dir() {
            if name.starts_with("blobs-") {
                saw_blob_dir = true;
                blob_count += count_files_rec(&entry.path());
            } else if !name.starts_with("m6-tier1-") {
                fallback += count_files_rec(&entry.path());
            }
        } else if ft.is_file() {
            fallback += 1;
        }
    }
    if saw_blob_dir {
        blob_count
    } else {
        fallback
    }
}

fn read_tail_lines(path: &Path, max_lines: usize) -> Vec<String> {
    let Ok(content) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut lines: Vec<String> = content.lines().map(crate::logs::strip_ansi).collect();
    if lines.len() > max_lines {
        lines.drain(0..lines.len() - max_lines);
    }
    lines
}

pub fn inspect_runtime(paths: &RuntimePaths) -> RuntimeStatus {
    let exe_exists = paths.m6_exe.is_file();
    let (exe_sha256, exe_sha256_short) = if exe_exists {
        match sha256_file(&paths.m6_exe) {
            Ok(h) if h.len() >= 16 => {
                let short = format!("{}…{}", &h[..8], &h[h.len() - 8..]);
                (h, short)
            }
            Ok(h) => (h.clone(), h),
            Err(_) => ("Unreadable".into(), "Unreadable".into()),
        }
    } else {
        ("Missing".into(), "Missing".into())
    };

    let game_ok = paths.game_dir.join("game_scarlett_master.exe").is_file();
    let tier0_shaders = count_files_rec(&paths.cache_dir.join("shaders"));
    let pipelines_root = paths.cache_dir.join("pipelines");
    let tier1_dir = pipelines_root.join("m6-tier1-v7");
    let tier1_psos = if tier1_dir.is_dir() {
        count_top_files(&tier1_dir)
    } else {
        0
    };
    let tier0_pipelines = count_tier0_pipelines(&pipelines_root);

    let playlog_candidate = paths.logs_dir.join("play.log");
    let (playlog_path, playlog_tail) = if playlog_candidate.is_file() {
        (
            Some(playlog_candidate.clone()),
            read_tail_lines(&playlog_candidate, 20),
        )
    } else {
        (None, Vec::new())
    };

    RuntimeStatus {
        exe_exists,
        exe_sha256,
        exe_sha256_short,
        game_ok,
        tier0_shaders,
        tier0_pipelines,
        tier1_psos,
        playlog_path,
        playlog_tail,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchPlan {
    pub exe: PathBuf,
    pub workdir: PathBuf,
    pub playlog_path: PathBuf,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub isolated_cache: Option<PathBuf>,
    pub staged_dlss_dir: Option<PathBuf>,
    pub staged_dlss_sources: Vec<(String, PathBuf)>,
}

#[cfg(test)]
pub fn build_launch_plan(paths: &RuntimePaths, profile: &Profile) -> Result<LaunchPlan, String> {
    build_launch_plan_with_tweaks(paths, profile, &VisualTweaks::default())
}

#[cfg(test)]
pub fn build_launch_plan_with_tweaks(
    paths: &RuntimePaths,
    profile: &Profile,
    tweaks: &VisualTweaks,
) -> Result<LaunchPlan, String> {
    build_launch_plan_full(paths, profile, tweaks, &ControlsConfig::default())
}

pub fn build_launch_plan_full(
    paths: &RuntimePaths,
    profile: &Profile,
    tweaks: &VisualTweaks,
    controls: &ControlsConfig,
) -> Result<LaunchPlan, String> {
    validate_profile(profile).map_err(|e| e.to_string())?;

    let title_exe = paths.game_dir.join("game_scarlett_master.exe");
    let mut args = vec![
        "run".to_string(),
        title_exe.to_string_lossy().to_string(),
        "--execute".to_string(),
        "--console".to_string(),
        profile["console"].clone(),
        "--stream-budget".to_string(),
        profile["stream_budget"].clone(),
    ];
    if profile["card_budget"] != "auto" {
        args.push("--card-budget".into());
        args.push(profile["card_budget"].clone());
    }
    args.push("--".into());
    args.push("-skipToIIS".into());

    let bin_dir = paths.bin_dir();
    let detected_dlls = crate::mods_io::detect_runtime_dll_dirs(&bin_dir, &paths.game_dir);
    let mut env = BTreeMap::new();
    let isolated_cache = if tweaks.needs_isolated_cache() {
        let iso = isolated_cache_dir(&paths.cache_dir);
        let iso_str = iso.to_string_lossy().to_string();
        env.insert("LARP_CACHE_DIR".into(), iso_str.clone());
        env.insert("M6_CACHE_DIR".into(), iso_str);
        Some(iso)
    } else {
        env.insert(
            "M6_CACHE_DIR".into(),
            paths.cache_dir.to_string_lossy().to_string(),
        );
        None
    };
    env.insert(
        "M6_DATA_DIR".into(),
        paths.data_dir.to_string_lossy().to_string(),
    );
    let staged_dlss_sources = detected_dlls.dlss_stage_sources();
    let (dlss_path, staged_dlss_dir) = if !staged_dlss_sources.is_empty() {
        let stage = crate::profiles_io::app_data_dir().join("runtime").join("dlss");
        (stage.clone(), Some(stage))
    } else {
        (
            detected_dlls
                .dlss_dir
                .unwrap_or_else(|| bin_dir.join("dlss")),
            None,
        )
    };
    let fsr_path = detected_dlls
        .fsr_dir
        .unwrap_or_else(|| bin_dir.join("fsr"));
    env.insert("M6_DLSS_PATH".into(), dlss_path.to_string_lossy().to_string());
    env.insert("M6_FSR_PATH".into(), fsr_path.to_string_lossy().to_string());
    if let Some(sl_dir) = detected_dlls.streamline_dir {
        env.insert(
            "M6_STREAMLINE_DIR".into(),
            sl_dir.to_string_lossy().to_string(),
        );
    }
    if let Some(lw_dir) = detected_dlls.latewarp_dir {
        env.insert(
            "M6_LATEWARP_PATH".into(),
            lw_dir.to_string_lossy().to_string(),
        );
    }
    let resolved_sr = crate::mods_io::resolve_shader_replace_dir(&bin_dir);
    let default_sr = bin_dir.join("shader-replace");
    if resolved_sr != default_sr && resolved_sr.is_dir() {
        env.insert(
            "M6_SHADER_REPLACE".into(),
            resolved_sr.to_string_lossy().to_string(),
        );
    }
    env.insert("M6_DS_TRIGGERS".into(), "1".into());
    env.insert("M6_PROMPTS".into(), controls.prompt_env_value().into());
    env.insert("M6_TRAINER".into(), "1".into());
    env.insert("M6_EARLY_DEPTH".into(), "2".into());

    for f in FIELDS.iter().filter(|f| f.0.starts_with("M6_")) {
        let value = match profile[f.0].as_str() {
            "on" => "1",
            "off" => "0",
            v => v,
        };
        env.insert(f.0.into(), value.into());
    }
    // Opt-in Cache: NONE free-roam rain fix (never triggers isolated_cache).
    if tweaks.rain_fix {
        env.insert("M6_RAIN_FIX".into(), "on".into());
    }

    // Safety check: any remaining pending key is never exported in env.
    for f in PENDING {
        debug_assert!(!env.contains_key(f.0));
    }

    Ok(LaunchPlan {
        exe: paths.m6_exe.clone(),
        workdir: paths.larp_root(),
        playlog_path: paths.logs_dir.join("play.log"),
        args,
        env,
        isolated_cache,
        staged_dlss_dir,
        staged_dlss_sources,
    })
}

pub fn format_powershell_command(plan: &LaunchPlan) -> String {
    let mut parts = Vec::new();
    for (k, v) in &plan.env {
        parts.push(format!("$env:{k}='{}'", v.replace('\'', "''")));
    }
    let quoted_args: Vec<String> = plan
        .args
        .iter()
        .map(|a| {
            if a.contains(' ') {
                format!("'{}'", a.replace('\'', "''"))
            } else {
                a.clone()
            }
        })
        .collect();
    parts.push(format!(
        "& '{}' {}",
        plan.exe.to_string_lossy().replace('\'', "''"),
        quoted_args.join(" ")
    ));
    parts.join("; ")
}

pub fn spawn_game(plan: &LaunchPlan) -> Result<Child, String> {
    if !plan.exe.is_file() {
        return Err(format!("m6.exe not found at {}", plan.exe.display()));
    }
    if let Some(ref stage_dir) = plan.staged_dlss_dir {
        crate::mods_io::stage_dlss_dlls_into(stage_dir, &plan.staged_dlss_sources)?;
    }
    let mut cmd = Command::new(&plan.exe);
    cmd.current_dir(&plan.workdir);
    cmd.args(&plan.args);
    cmd.stdin(Stdio::null());
    // Redirect stdout + stderr into `<logs_dir>\play.log` and hide the console window
    // so `Last run` / `Files & logs` capture every launcher run cleanly.
    if let Some(parent) = plan.playlog_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(log_out) = File::create(&plan.playlog_path) {
        if let Ok(log_err) = log_out.try_clone() {
            cmd.stdout(Stdio::from(log_out));
            cmd.stderr(Stdio::from(log_err));
        } else {
            cmd.stdout(Stdio::from(log_out));
            cmd.stderr(Stdio::null());
        }
    } else {
        cmd.stdout(Stdio::null());
        cmd.stderr(Stdio::null());
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    // Clear inherited LARP_* like launch.ps1 so M6_* owns the launch.
    for (k, _) in std::env::vars() {
        if k.starts_with("LARP_") {
            cmd.env_remove(k);
        }
    }
    for (k, v) in &plan.env {
        cmd.env(k, v);
    }
    let child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start {}: {e}", plan.exe.display()))?;
    allow_foreground_for_pid(child.id());
    Ok(child)
}

/// Duration of the brief "Window ready" handoff state before minimizing the launcher.
pub const WINDOW_READY_HANDOFF_SECS: f64 = 0.40;

#[derive(Clone, Debug, PartialEq)]
pub enum LaunchPhase {
    Active {
        stage: String,
        log_tail: Vec<String>,
    },
    WindowReady {
        ready_at: f64,
        hwnd: Option<isize>,
    },
    Failed {
        failed_at: f64,
        exit_code: i32,
        headline: String,
        hint: String,
        log_tail: Vec<String>,
    },
}

#[derive(Clone, Debug)]
pub struct LaunchProgress {
    pub profile_name: String,
    pub cache_label: String,
    pub dll_label: String,
    pub playlog_path: PathBuf,
    pub started_at: f64,
    pub last_poll_at: f64,
    pub phase: LaunchPhase,
}

impl LaunchProgress {
    pub fn start(profile_name: impl Into<String>, plan: &LaunchPlan, now: f64) -> Self {
        let cache_label = if plan.isolated_cache.is_some() {
            "settings.ini  ·  Isolated cache".into()
        } else {
            "settings.ini  ·  Cache: NONE".into()
        };
        Self {
            profile_name: profile_name.into(),
            cache_label,
            dll_label: dll_summary(plan),
            playlog_path: plan.playlog_path.clone(),
            started_at: now,
            last_poll_at: now,
            phase: LaunchPhase::Active {
                stage: "Starting m6.exe…".into(),
                log_tail: Vec::new(),
            },
        }
    }

    pub fn elapsed_secs(&self, now: f64) -> f64 {
        match self.phase {
            LaunchPhase::Failed { failed_at, .. } => (failed_at - self.started_at).max(0.0),
            _ => (now - self.started_at).max(0.0),
        }
    }

    pub fn mark_window_ready(&mut self, now: f64, hwnd: Option<isize>) {
        self.phase = LaunchPhase::WindowReady {
            ready_at: now,
            hwnd,
        };
    }

    pub fn mark_failed(&mut self, now: f64, exit_code: i32, log_tail: Vec<String>) {
        let (headline, hint) = classify_launch_error(exit_code, &log_tail);
        self.phase = LaunchPhase::Failed {
            failed_at: now,
            exit_code,
            headline,
            hint,
            log_tail,
        };
    }

    pub fn ready_to_minimize(&self, now: f64) -> bool {
        matches!(
            self.phase,
            LaunchPhase::WindowReady { ready_at, .. }
                if (now - ready_at) >= WINDOW_READY_HANDOFF_SECS
        )
    }

    pub fn poll_log_tail(&mut self, now: f64) {
        self.last_poll_at = now;
        let tail = read_launch_tail(&self.playlog_path, 4);
        if let LaunchPhase::Active { stage, log_tail } = &mut self.phase {
            *stage = classify_launch_stage(&tail).into();
            *log_tail = tail;
        }
    }
}

pub fn format_elapsed(secs: f64) -> String {
    let total = secs.max(0.0).floor() as u64;
    format!("{:02}:{:02}", total / 60, total % 60)
}

pub fn dll_summary(plan: &LaunchPlan) -> String {
    let mut parts = Vec::new();
    if plan.env.contains_key("M6_DLSS_PATH") {
        parts.push("DLSS");
    }
    if plan.env.contains_key("M6_FSR_PATH") {
        parts.push("FSR");
    }
    if plan.env.contains_key("M6_STREAMLINE_DIR") {
        parts.push("SL");
    }
    parts.push("D3D12Core");
    parts.join("  ·  ")
}

pub fn read_launch_tail(path: &Path, max_lines: usize) -> Vec<String> {
    let Ok(content) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut lines: Vec<String> = content
        .lines()
        .map(crate::logs::strip_ansi)
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() > max_lines {
        lines.drain(0..lines.len() - max_lines);
    }
    lines
}

pub fn classify_launch_stage(lines: &[String]) -> &'static str {
    for line in lines.iter().rev() {
        let lower = line.to_ascii_lowercase();
        if lower.contains("draws/frame") || lower.contains("ms/frame") {
            return "Rendering active…";
        }
        if lower.contains("subrender")
            || lower.contains("ray-tracing structure")
            || lower.contains("title's output size")
            || lower.contains("hook: installed")
        {
            return "Launching title runtime…";
        }
        if lower.contains("tier-0")
            || lower.contains("tier-1")
            || lower.contains("pipeline")
            || lower.contains("shader")
            || lower.contains("blob")
        {
            return "Loading shader & pipeline cache…";
        }
        if lower.contains("d3d12") || lower.contains("adapter") || lower.contains("card memory") {
            return "Initializing D3D12 device…";
        }
    }
    "Starting m6.exe…"
}

pub fn classify_launch_error(exit_code: i32, lines: &[String]) -> (String, String) {
    for line in lines.iter().rev() {
        let lower = line.to_ascii_lowercase();
        if lower.contains("dxgi_error_device_removed")
            || lower.contains("0x887a0005")
            || lower.contains("0x887a0006")
        {
            return (
                "M6 lost access to the graphics device.".into(),
                "Check your graphics driver before retrying.".into(),
            );
        }
        if lower.contains("0x8007000e") || lower.contains("out of memory") {
            return (
                "M6 ran out of system or GPU memory.".into(),
                "Lower Texture detail or Stream budget before retrying.".into(),
            );
        }
        if lower.contains("panicked at") {
            return (
                "M6 hit an unexpected runtime panic.".into(),
                "Copy the log and check recent settings before retrying.".into(),
            );
        }
        if lower.contains("not found")
            || lower.contains("missing")
            || (lower.contains(".dll") && lower.contains("fail"))
        {
            return (
                "A required runtime file or DLL could not be loaded.".into(),
                "Verify paths in Files & logs and Mods & DLLs.".into(),
            );
        }
    }
    (
        format!("M6 exited before the game window opened (code {exit_code})."),
        "Review play.log or copy the log before retrying.".into(),
    )
}

/// Grants Windows foreground-window activation rights to the newly spawned M6 process.
#[cfg(windows)]
pub fn allow_foreground_for_pid(pid: u32) {
    use windows::Win32::UI::WindowsAndMessaging::AllowSetForegroundWindow;
    // SAFETY: standard Win32 call granting foreground activation permission to our child PID.
    unsafe {
        let _ = AllowSetForegroundWindow(pid);
    }
}

#[cfg(not(windows))]
pub fn allow_foreground_for_pid(_pid: u32) {}

/// Finds the first visible top-level unowned game window belonging to `pid`
/// (skipping tiny hidden/helper/message-only windows).
#[cfg(windows)]
pub fn find_visible_window_for_pid(pid: u32) -> Option<isize> {
    use windows::core::BOOL;
    use windows::Win32::Foundation::{HWND, LPARAM, RECT};
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindow, GetWindowRect, GetWindowThreadProcessId, IsWindowVisible, GW_OWNER,
    };

    struct Search {
        pid: u32,
        found: Option<isize>,
    }

    unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let state = unsafe { &mut *(lparam.0 as *mut Search) };
        let mut win_pid = 0u32;
        unsafe {
            let _ = GetWindowThreadProcessId(hwnd, Some(&mut win_pid));
        }
        if win_pid != state.pid {
            return BOOL(1);
        }
        if !unsafe { IsWindowVisible(hwnd).as_bool() } {
            return BOOL(1);
        }
        // Prefer unowned top-level application windows (skip transient helper popups).
        if unsafe { GetWindow(hwnd, GW_OWNER) }.is_ok_and(|owner| !owner.0.is_null()) {
            return BOOL(1);
        }
        let mut rect = RECT::default();
        if unsafe { GetWindowRect(hwnd, &mut rect) }.is_ok() {
            let w = rect.right - rect.left;
            let h = rect.bottom - rect.top;
            if w >= 200 && h >= 120 {
                state.found = Some(hwnd.0 as isize);
                return BOOL(0);
            }
        }
        BOOL(1)
    }

    let mut search = Search { pid, found: None };
    // SAFETY: `search` lives for the full synchronous duration of `EnumWindows`.
    unsafe {
        let _ = EnumWindows(Some(enum_cb), LPARAM(&mut search as *mut Search as isize));
    }
    search.found
}

#[cfg(not(windows))]
pub fn find_visible_window_for_pid(_pid: u32) -> Option<isize> {
    None
}

/// Returns `true` when `hwnd_raw` is currently Windows' active foreground window.
#[cfg(windows)]
pub fn is_window_foreground(hwnd_raw: isize) -> bool {
    use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
    if hwnd_raw == 0 {
        return false;
    }
    // SAFETY: read-only Win32 query.
    unsafe { GetForegroundWindow().0 as isize == hwnd_raw }
}

#[cfg(not(windows))]
pub fn is_window_foreground(_hwnd_raw: isize) -> bool {
    false
}

/// Hands foreground focus reliably to the spawned M6 game window on Windows 11.
/// Uses `AllowSetForegroundWindow` + temporary `AttachThreadInput` across the current
/// foreground thread and target window thread + `SetWindowPos` Z-order bump + `SetForegroundWindow`.
#[cfg(windows)]
pub fn foreground_process_window(hwnd_raw: isize, pid: u32) -> bool {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::System::Threading::{AttachThreadInput, GetCurrentThreadId};
    use windows::Win32::UI::WindowsAndMessaging::{
        AllowSetForegroundWindow, BringWindowToTop, GetForegroundWindow, GetWindowThreadProcessId,
        IsIconic, SetForegroundWindow, SetWindowPos, ShowWindow, HWND_NOTOPMOST, HWND_TOPMOST,
        SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW, SW_RESTORE, SW_SHOW,
    };
    if hwnd_raw == 0 {
        return false;
    }
    let hwnd = HWND(hwnd_raw as *mut core::ffi::c_void);
    // SAFETY: `hwnd` belongs to our spawned child process; thread-input attachments are always detached before returning.
    unsafe {
        let _ = AllowSetForegroundWindow(pid);
        let fg_hwnd = GetForegroundWindow();
        let fg_tid = if !fg_hwnd.0.is_null() {
            GetWindowThreadProcessId(fg_hwnd, None)
        } else {
            0
        };
        let target_tid = GetWindowThreadProcessId(hwnd, None);
        let cur_tid = GetCurrentThreadId();

        let attach_fg = fg_tid != 0
            && fg_tid != cur_tid
            && AttachThreadInput(cur_tid, fg_tid, true).as_bool();
        let attach_target = target_tid != 0
            && target_tid != cur_tid
            && target_tid != fg_tid
            && AttachThreadInput(cur_tid, target_tid, true).as_bool();

        if IsIconic(hwnd).as_bool() {
            let _ = ShowWindow(hwnd, SW_RESTORE);
        } else {
            let _ = ShowWindow(hwnd, SW_SHOW);
        }
        // Temporary topmost -> notopmost nudge guarantees Z-order elevation above other apps without staying pinned.
        let flags = SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW;
        let _ = SetWindowPos(hwnd, Some(HWND_TOPMOST), 0, 0, 0, 0, flags);
        let _ = SetWindowPos(hwnd, Some(HWND_NOTOPMOST), 0, 0, 0, 0, flags);
        let _ = BringWindowToTop(hwnd);
        let ok = SetForegroundWindow(hwnd).as_bool();

        if attach_target {
            let _ = AttachThreadInput(cur_tid, target_tid, false);
        }
        if attach_fg {
            let _ = AttachThreadInput(cur_tid, fg_tid, false);
        }
        ok || GetForegroundWindow() == hwnd
    }
}

#[cfg(not(windows))]
pub fn foreground_process_window(_hwnd_raw: isize, _pid: u32) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{preset, NAMES};

    #[test]
    fn launch_plan_matches_all_four_presets() {
        let cfg = LauncherConfig::default();
        let paths = RuntimePaths::from_config(&cfg);
        let expected_stream = ["2400", "2400", "3200", "2000"];
        let expected_mips = ["360", "360", "480", "240"];
        for i in 0..NAMES.len() {
            let p = preset(i);
            let plan = build_launch_plan(&paths, &p).unwrap();
            assert_eq!(plan.args[0], "run");
            assert!(plan.args[1].ends_with("game_scarlett_master.exe"));
            assert_eq!(plan.args[2], "--execute");
            assert_eq!(plan.args[3], "--console");
            assert_eq!(plan.args[4], if i == 2 { "series-x" } else { "series-s" });
            assert_eq!(plan.args[5], "--stream-budget");
            assert_eq!(plan.args[6], expected_stream[i]);
            assert!(!plan.args.contains(&"--card-budget".to_string()));
            assert_eq!(plan.args[7], "--");
            assert_eq!(plan.args[8], "-skipToIIS");
            assert_eq!(plan.env["M6_EARLY_DEPTH"], "2");
            assert_eq!(plan.env["M6_KEPT_MIPS_MB"], expected_mips[i]);
            assert_eq!(plan.env["M6_CARD_TIMES"], "0");
            assert_eq!(plan.env["M6_TIER1_ISBE_PACK"], "1");
            let ps = format_powershell_command(&plan);
            assert!(ps.contains("m6.exe"));
            assert!(ps.contains(&format!("--stream-budget {}", expected_stream[i])));
        }

        let mut custom = preset(0);
        custom.insert("card_budget".into(), "4608".into());
        custom.insert("M6_CARD_TIMES".into(), "on".into());
        let plan = build_launch_plan(&paths, &custom).unwrap();
        assert!(plan.args.windows(2).any(|w| w == ["--card-budget", "4608"]));
        assert_eq!(plan.env["M6_CARD_TIMES"], "1");
    }

    #[test]
    fn launch_plan_protects_canonical_cache_and_isolates_shader_tweaks() {
        let cfg = LauncherConfig::default();
        let paths = RuntimePaths::from_config(&cfg);
        let p = preset(0);

        // Default / Series S Canonical: LARP_CACHE_DIR untouched, M6_RAIN_FIX unset, canonical M6_CACHE_DIR kept.
        let clean = build_launch_plan_with_tweaks(&paths, &p, &VisualTweaks::default()).unwrap();
        assert_eq!(clean.isolated_cache, None);
        assert!(!clean.env.contains_key("LARP_CACHE_DIR"));
        assert!(!clean.env.contains_key("M6_RAIN_FIX"));
        assert_eq!(clean.env["M6_CACHE_DIR"], cfg.cache_dir);

        // Rain fix is Cache: NONE -> exports M6_RAIN_FIX=on while canonical cache stays untouched.
        let rain = VisualTweaks {
            rain_fix: true,
            ..Default::default()
        };
        let rain_plan = build_launch_plan_with_tweaks(&paths, &p, &rain).unwrap();
        assert_eq!(rain_plan.isolated_cache, None);
        assert!(!rain_plan.env.contains_key("LARP_CACHE_DIR"));
        assert_eq!(rain_plan.env["M6_RAIN_FIX"], "on");

        // Any shader-mutating tweak -> redirects LARP_CACHE_DIR & M6_CACHE_DIR to sibling isolated cache.
        for tweak in [
            VisualTweaks {
                depth_of_field: true,
                ..Default::default()
            },
            VisualTweaks {
                vignette: true,
                ..Default::default()
            },
            VisualTweaks {
                heat_haze: true,
                ..Default::default()
            },
        ] {
            let plan = build_launch_plan_with_tweaks(&paths, &p, &tweak).unwrap();
            let iso = plan.isolated_cache.expect("isolated cache set");
            assert!(iso.ends_with("cache-visual-tweaks"));
            assert_eq!(plan.env["LARP_CACHE_DIR"], iso.to_string_lossy());
            assert_eq!(plan.env["M6_CACHE_DIR"], iso.to_string_lossy());
            assert_ne!(plan.env["LARP_CACHE_DIR"], cfg.cache_dir);
        }
    }

    #[test]
    fn pipeline_counts_separate_tier0_blobs_from_tier1_v7_and_old_versions() {
        let root = std::env::temp_dir().join(format!("m6_pipe_counts_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("blobs-windows-v1-test/00")).unwrap();
        fs::create_dir_all(root.join("m6-tier1-v6")).unwrap();
        fs::create_dir_all(root.join("m6-tier1-v7/isbe-dxil-v1")).unwrap();
        fs::write(root.join("blobs-windows-v1-test/00/a.bin"), b"1").unwrap();
        fs::write(root.join("blobs-windows-v1-test/00/b.bin"), b"2").unwrap();
        fs::write(root.join("m6-tier1-v6/old.pso"), b"x").unwrap();
        fs::write(root.join("m6-tier1-v7/warm1.pso"), b"y").unwrap();
        fs::write(root.join("m6-tier1-v7/isbe-dxil-v1/cache.dxil"), b"z").unwrap();

        assert_eq!(count_tier0_pipelines(&root), 2);
        assert_eq!(count_top_files(&root.join("m6-tier1-v7")), 1);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn launch_plan_auto_detects_and_exports_runtime_dll_dirs() {
        let root = std::env::temp_dir().join(format!("m6_launch_dlls_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let larp = root.join("Larp");
        let bin = larp.join("bin");
        let sl = bin.join("streamline");
        let fsr = larp.join("fsr");
        for d in [&bin, &sl, &fsr] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(bin.join("nvngx_dlss.dll"), b"MZ").unwrap();
        fs::write(bin.join("nvngx_dlssg.dll"), b"MZ").unwrap();
        fs::write(bin.join("nvngx_dlssd.dll"), b"MZ").unwrap();
        fs::write(bin.join("nvngx_latewarp.dll"), b"MZ").unwrap();
        fs::write(sl.join("sl.interposer.dll"), b"MZ").unwrap();
        fs::write(fsr.join("amd_fidelityfx_loader_dx12.dll"), b"MZ").unwrap();

        let paths = RuntimePaths {
            m6_exe: bin.join("m6.exe"),
            game_dir: root.join("Game"),
            data_dir: larp.join("data"),
            cache_dir: larp.join("cache"),
            logs_dir: larp.join("logs"),
            title_id: "7952987A".into(),
        };
        let plan = build_launch_plan(&paths, &preset(0)).unwrap();
        assert_eq!(plan.env["M6_DLSS_PATH"], bin.to_string_lossy());
        assert_eq!(plan.env["M6_FSR_PATH"], fsr.to_string_lossy());
        assert_eq!(plan.env["M6_STREAMLINE_DIR"], sl.to_string_lossy());
        assert_eq!(plan.env["M6_LATEWARP_PATH"], bin.to_string_lossy());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn launch_plan_wires_prompt_style_from_controls() {
        let cfg = LauncherConfig::default();
        let paths = RuntimePaths::from_config(&cfg);
        let p = preset(0);
        for (style, expected) in [(0, "auto"), (1, "xbox"), (2, "playstation"), (3, "keys")] {
            let ctrl = ControlsConfig {
                prompt_style: style,
                ..Default::default()
            };
            let plan = build_launch_plan_full(&paths, &p, &VisualTweaks::default(), &ctrl).unwrap();
            assert_eq!(plan.env["M6_PROMPTS"], expected);
        }
    }

    #[test]
    fn launch_progress_tracks_stages_handoff_and_error_classification() {
        let cfg = LauncherConfig::default();
        let paths = RuntimePaths::from_config(&cfg);
        let plan = build_launch_plan(&paths, &preset(0)).unwrap();

        let mut progress = LaunchProgress::start("Series S Canonical", &plan, 10.0);
        assert_eq!(format_elapsed(progress.elapsed_secs(14.7)), "00:04");
        assert!(progress.cache_label.contains("Cache: NONE"));
        assert!(progress.dll_label.contains("D3D12Core"));
        assert!(!progress.ready_to_minimize(14.0));

        assert_eq!(
            classify_launch_stage(&["INFO larp_gpu::host: D3D12 device ready".into()]),
            "Initializing D3D12 device…"
        );
        assert_eq!(
            classify_launch_stage(&["INFO larp_gpu::pipeline: Loading Tier-0 cache...".into()]),
            "Loading shader & pipeline cache…"
        );
        assert_eq!(
            classify_launch_stage(&["INFO m6::subrender: recording threads: 8".into()]),
            "Launching title runtime…"
        );

        let (headline, hint) =
            classify_launch_error(1, &["00:04.182 ERROR DXGI_ERROR_DEVICE_REMOVED".into()]);
        assert!(headline.contains("graphics device"));
        assert!(hint.contains("graphics driver"));

        progress.mark_window_ready(15.0, Some(0x1234));
        assert!(!progress.ready_to_minimize(15.20));
        assert!(progress.ready_to_minimize(15.45));

        progress.mark_failed(
            16.0,
            1,
            vec!["00:04.182 ERROR 0x8007000E out of memory".into()],
        );
        assert_eq!(format_elapsed(progress.elapsed_secs(25.0)), "00:06");
        match &progress.phase {
            LaunchPhase::Failed {
                exit_code,
                headline,
                ..
            } => {
                assert_eq!(*exit_code, 1);
                assert!(headline.contains("memory"));
            }
            other => panic!("expected Failed phase, got {other:?}"),
        }
    }
}
