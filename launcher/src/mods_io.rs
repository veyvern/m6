//! Real non-destructive mod / shader-replace toggles and local upscaler DLL swapper
//! with SHA-256 backups and rollback (`Cache: NONE`, zero internet downloads, zero deletions).

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::saves::{format_utc_timestamp, sha256_file};

pub const UPSCALER_DLLS: [&str; 3] = ["nvngx_dlss.dll", "nvngx_dlssg.dll", "nvngx_dlssd.dll"];
const DISABLED_DIR: &str = "_disabled";
const DLL_MANIFEST_NAME: &str = "sha256-manifest.json";

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DetectedDllDirs {
    pub dlss_dir: Option<PathBuf>,
    pub dlss_resolved: [Option<(PathBuf, &'static str)>; 3],
    pub fsr_dir: Option<PathBuf>,
    pub streamline_dir: Option<PathBuf>,
    pub latewarp_dir: Option<PathBuf>,
    pub agility_dll: Option<PathBuf>,
    pub agility_bundled: bool,
    pub vc_runtime_ok: bool,
}

impl DetectedDllDirs {
    /// Returns true if all found `nvngx_dlss*.dll` live inside one local `dlss_dir`
    /// without needing to merge system-detected DLLs from NVIDIA DriverStore / SDK.
    pub fn needs_dlss_staging(&self) -> bool {
        let any_found = self.dlss_resolved.iter().any(Option::is_some);
        if !any_found {
            return false;
        }
        let Some(ref local) = self.dlss_dir else {
            return true;
        };
        self.dlss_resolved.iter().flatten().any(|(p, _)| {
            p.parent().is_none_or(|parent| !parent.eq(local))
        })
    }

    /// Lists `(dll_name, source_path)` entries to stage into a unified `M6_DLSS_PATH` folder
    /// when DLLs span multiple folders (e.g. NVIDIA DriverStore + `ngx-builtins` + SDK).
    pub fn dlss_stage_sources(&self) -> Vec<(String, PathBuf)> {
        if !self.needs_dlss_staging() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (idx, name) in UPSCALER_DLLS.iter().enumerate() {
            if let Some((ref src, _)) = self.dlss_resolved[idx] {
                out.push(((*name).to_string(), src.clone()));
            }
        }
        if let Some(ref lw_dir) = self.latewarp_dir {
            let lw = lw_dir.join("nvngx_latewarp.dll");
            if lw.is_file() {
                out.push(("nvngx_latewarp.dll".into(), lw));
            }
        }
        out
    }
}

/// Read-only registry lookup of `HKLM\SOFTWARE\NVIDIA Corporation\Global\NGXCore\FullPath`,
/// matching `m6.exe`'s own NGX core driver lookup (`crates/larp-gpu/src/dlss.rs`).
#[cfg(windows)]
pub fn query_nvidia_ngx_driver_dir() -> Option<PathBuf> {
    use windows::core::w;
    use windows::Win32::System::Registry::{
        RegCloseKey, RegOpenKeyExW, RegQueryValueExW, HKEY, HKEY_LOCAL_MACHINE, KEY_READ, REG_SZ,
        REG_VALUE_TYPE,
    };

    let mut key = HKEY::default();
    let opened = unsafe {
        RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            w!(r"SOFTWARE\NVIDIA Corporation\Global\NGXCore"),
            Some(0),
            KEY_READ,
            &mut key,
        )
    };
    if opened.is_err() {
        return None;
    }
    let mut ty = REG_VALUE_TYPE::default();
    let mut len = 0u32;
    let size_ok = unsafe {
        RegQueryValueExW(key, w!("FullPath"), None, Some(&mut ty), None, Some(&mut len))
    }
    .is_ok();
    let result = if size_ok && ty == REG_SZ && len >= 2 {
        let mut buf = vec![0u16; (len as usize).div_ceil(2)];
        let read_ok = unsafe {
            RegQueryValueExW(
                key,
                w!("FullPath"),
                None,
                Some(&mut ty),
                Some(buf.as_mut_ptr().cast()),
                Some(&mut len),
            )
        }
        .is_ok();
        if read_ok {
            let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            let s = String::from_utf16_lossy(&buf[..end]).trim().to_string();
            let p = PathBuf::from(s);
            p.is_dir().then_some(p)
        } else {
            None
        }
    } else {
        None
    };
    unsafe {
        let _ = RegCloseKey(key);
    }
    result
}

#[cfg(not(windows))]
pub fn query_nvidia_ngx_driver_dir() -> Option<PathBuf> {
    None
}

fn find_file_recursive(dir: &Path, target: &str, max_depth: usize) -> Option<PathBuf> {
    if max_depth == 0 || !dir.is_dir() {
        return None;
    }
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.file_name()
                .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(target))
        {
            return Some(p);
        }
        if p.is_dir() {
            if let Some(hit) = find_file_recursive(&p, target, max_depth - 1) {
                return Some(hit);
            }
        }
    }
    None
}

fn larp_root_from_bin(bin_dir: &Path) -> PathBuf {
    bin_dir
        .file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
        .then(|| bin_dir.parent().map(Path::to_path_buf))
        .flatten()
        .unwrap_or_else(|| bin_dir.to_path_buf())
}

fn dir_has_any_file(dir: &Path, names: &[&str]) -> bool {
    names.iter().any(|n| dir.join(n).is_file())
}

fn find_upscaler_dll_in_sources(
    bin_dir: &Path,
    game_dir: &Path,
    dll_name: &str,
    ngx_driver_dir: Option<&Path>,
    nv_program_files: Option<&Path>,
) -> Option<(PathBuf, &'static str)> {
    let root = larp_root_from_bin(bin_dir);
    let mut local_candidates: Vec<(PathBuf, &'static str)> = vec![
        (bin_dir.join("dlss"), "bin/dlss"),
        (bin_dir.to_path_buf(), "bin"),
        (root.join("dlss"), "Larp/dlss"),
        (bin_dir.join("streamline"), "bin/streamline"),
    ];
    if !game_dir.as_os_str().is_empty() && game_dir.is_dir() {
        local_candidates.push((game_dir.to_path_buf(), "game"));
        local_candidates.push((game_dir.join("dlss"), "game/dlss"));
    }
    for (dir, label) in local_candidates {
        let p = dir.join(dll_name);
        if p.is_file() {
            return Some((p, label));
        }
    }
    if let Some(drv) = ngx_driver_dir {
        for sub in [drv.to_path_buf(), drv.join("ngx-builtins")] {
            let p = sub.join(dll_name);
            if p.is_file() {
                return Some((p, "NVIDIA Driver"));
            }
        }
    }
    if let Some(nv_pf) = nv_program_files {
        if let Some(hit) = find_file_recursive(nv_pf, dll_name, 4) {
            return Some((hit, "NVIDIA SDK"));
        }
    }
    None
}

/// Auto-detects the actual directories holding M6's runtime DLLs (DLSS, FSR, Streamline,
/// Reflex 2 Latewarp, D3D12 Agility SDK, and VC++ runtime) across standard `Larp` folders,
/// `game_dir`, NVIDIA DriverStore (`NGXCore\FullPath`), NVIDIA SDK / NGX OTA store, and `System32`.
pub fn detect_runtime_dll_dirs_with_system(
    bin_dir: &Path,
    game_dir: &Path,
    ngx_driver_dir: Option<&Path>,
    nv_program_files: Option<&Path>,
    ngx_latewarp_root: Option<&Path>,
    system32_dir: Option<&Path>,
) -> DetectedDllDirs {
    let root = larp_root_from_bin(bin_dir);
    let mut dlss_candidates = vec![
        bin_dir.join("dlss"),
        bin_dir.to_path_buf(),
        root.join("dlss"),
        bin_dir.join("streamline"),
    ];
    if !game_dir.as_os_str().is_empty() && game_dir.is_dir() {
        dlss_candidates.push(game_dir.to_path_buf());
        dlss_candidates.push(game_dir.join("dlss"));
    }
    let dlss_dir = dlss_candidates
        .into_iter()
        .find(|d| dir_has_any_file(d, &UPSCALER_DLLS));

    let dlss_resolved = UPSCALER_DLLS.map(|name| {
        find_upscaler_dll_in_sources(bin_dir, game_dir, name, ngx_driver_dir, nv_program_files)
    });

    let mut fsr_candidates = vec![bin_dir.join("fsr"), bin_dir.to_path_buf(), root.join("fsr")];
    if !game_dir.as_os_str().is_empty() && game_dir.is_dir() {
        fsr_candidates.push(game_dir.join("fsr"));
        fsr_candidates.push(game_dir.to_path_buf());
    }
    let fsr_dir = fsr_candidates.into_iter().find(|d| {
        dir_has_any_file(
            d,
            &[
                "amd_fidelityfx_loader_dx12.dll",
                "amd_fidelityfx_upscaler_dx12.dll",
                "amd_fidelityfx_dx12.dll",
            ],
        )
    });

    let sl_candidates = [
        bin_dir.join("streamline"),
        bin_dir.join("dlss"),
        bin_dir.to_path_buf(),
    ];
    let streamline_dir = sl_candidates
        .into_iter()
        .find(|d| d.join("sl.interposer.dll").is_file());

    let mut lw_candidates = vec![
        bin_dir.join("dlss"),
        bin_dir.to_path_buf(),
        bin_dir.join("streamline"),
    ];
    if let Some(drv) = ngx_driver_dir {
        lw_candidates.push(drv.to_path_buf());
        lw_candidates.push(drv.join("ngx-builtins"));
    }
    let latewarp_dir = lw_candidates
        .into_iter()
        .find(|d| d.join("nvngx_latewarp.dll").is_file())
        .or_else(|| {
            ngx_latewarp_root
                .and_then(|r| find_file_recursive(r, "nvngx_latewarp.dll", 4))
                .and_then(|p| p.parent().map(Path::to_path_buf))
        });

    let bundled_agility = bin_dir.join("D3D12").join("D3D12Core.dll");
    let (agility_dll, agility_bundled) = if bundled_agility.is_file() {
        (Some(bundled_agility), true)
    } else if let Some(sys_dll) = system32_dir
        .map(|s| s.join("D3D12Core.dll"))
        .filter(|p| p.is_file())
    {
        (Some(sys_dll), false)
    } else {
        (None, false)
    };

    let vc_runtime_ok = bin_dir.join("vcruntime140.dll").is_file()
        || system32_dir.is_some_and(|s| s.join("vcruntime140.dll").is_file());

    DetectedDllDirs {
        dlss_dir,
        dlss_resolved,
        fsr_dir,
        streamline_dir,
        latewarp_dir,
        agility_dll,
        agility_bundled,
        vc_runtime_ok,
    }
}

pub fn detect_runtime_dll_dirs(bin_dir: &Path, game_dir: &Path) -> DetectedDllDirs {
    let sys32 = std::env::var_os("SystemRoot")
        .map(|r| PathBuf::from(r).join("System32"))
        .or_else(|| Some(PathBuf::from(r"C:\Windows\System32")));
    let ngx_driver = query_nvidia_ngx_driver_dir();
    let nv_pf = std::env::var_os("ProgramFiles")
        .map(|p| PathBuf::from(p).join("NVIDIA Corporation"))
        .or_else(|| Some(PathBuf::from(r"C:\Program Files\NVIDIA Corporation")));
    let ngx = std::env::var_os("ProgramData")
        .map(|p| {
            PathBuf::from(p)
                .join("NVIDIA")
                .join("NGX")
                .join("models")
                .join("latewarp")
        })
        .or_else(|| Some(PathBuf::from(r"C:\ProgramData\NVIDIA\NGX\models\latewarp")));
    detect_runtime_dll_dirs_with_system(
        bin_dir,
        game_dir,
        ngx_driver.as_deref(),
        nv_pf.as_deref(),
        ngx.as_deref(),
        sys32.as_deref(),
    )
}

/// Copies auto-detected DLSS DLLs into `stage_dir` (only when missing or size-mismatched)
/// so `m6.exe` receives every detected `nvngx_dlss*.dll` in one unified `M6_DLSS_PATH` folder.
pub fn stage_dlss_dlls_into(stage_dir: &Path, sources: &[(String, PathBuf)]) -> Result<(), String> {
    if sources.is_empty() {
        return Ok(());
    }
    fs::create_dir_all(stage_dir)
        .map_err(|e| format!("create staged DLSS dir {}: {e}", stage_dir.display()))?;
    for (name, src) in sources {
        if !src.is_file() {
            continue;
        }
        let dst = stage_dir.join(name);
        let same_size = dst
            .metadata()
            .ok()
            .zip(src.metadata().ok())
            .is_some_and(|(a, b)| a.len() == b.len() && a.len() > 0);
        if !same_size {
            fs::copy(src, &dst)
                .map_err(|e| format!("stage {} -> {}: {e}", src.display(), dst.display()))?;
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToggleInventory {
    pub active: usize,
    pub disabled: usize,
}

impl ToggleInventory {
    pub fn enabled(&self) -> bool {
        self.active > 0
    }

    pub fn total(&self) -> usize {
        self.active + self.disabled
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DllBackupInfo {
    pub timestamp: String,
    pub dir: PathBuf,
    pub sha256: String,
    pub version: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DllBackupManifest {
    dll_name: String,
    timestamp: String,
    sha256: String,
    version: Option<String>,
    size_bytes: u64,
}

/// Core runtime executables and DLLs that mod management must NEVER move, rename, or delete.
pub fn is_protected_core_binary(file_name: &str) -> bool {
    let lower = file_name.trim().to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "m6.exe"
            | "larp.exe"
            | "m6-launcher.exe"
            | "game_scarlett_master.exe"
            | "d3d12.dll"
            | "d3d12core.dll"
            | "d3d12sdklayers.dll"
            | "dxil.dll"
            | "dxcompiler.dll"
            | "dxgi.dll"
            | "sdl3.dll"
            | "nvngx_dlss.dll"
            | "nvngx_dlssg.dll"
            | "nvngx_dlssd.dll"
            | "nvngx_latewarp.dll"
    ) {
        return true;
    }
    lower.ends_with(".exe")
        || lower.starts_with("amd_fidelityfx")
        || lower.starts_with("sl.")
        || lower.starts_with("vcruntime")
        || lower.starts_with("msvcp")
}

/// Opens a local folder in Windows Explorer (creating no files if missing).
pub fn open_folder_in_explorer(dir: &Path) -> Result<(), String> {
    let target = if dir.is_dir() {
        dir
    } else if let Some(parent) = dir.parent().filter(|p| p.is_dir()) {
        parent
    } else {
        return Err(format!("Folder does not exist: {}", dir.display()));
    };
    #[cfg(windows)]
    {
        Command::new("explorer.exe")
            .arg(target)
            .spawn()
            .map_err(|e| format!("Failed to open Explorer: {e}"))?;
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = target;
        Err("Explorer is only available on Windows.".into())
    }
}

fn is_shader_replace_item(path: &Path, is_dir: bool) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    if name.eq_ignore_ascii_case(DISABLED_DIR) || is_protected_core_binary(name) {
        return false;
    }
    if is_dir {
        name.eq_ignore_ascii_case("heap-2097152") || name.eq_ignore_ascii_case("nvidia-od")
    } else {
        name.to_ascii_lowercase().ends_with(".dxil")
    }
}

fn is_loose_asi_item(path: &Path, is_dir: bool) -> bool {
    if is_dir {
        return false;
    }
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    if is_protected_core_binary(name) {
        return false;
    }
    name.to_ascii_lowercase().ends_with(".asi")
}

/// Matches `.asi` and `.dll` mods inside dedicated `mods\` folders (matching `apps/larp/src/mods.rs`),
/// while still protecting core runtime binaries.
fn is_mods_folder_item(path: &Path, is_dir: bool) -> bool {
    if is_dir {
        return false;
    }
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    if is_protected_core_binary(name) {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".asi") || lower.ends_with(".dll")
}

fn dir_has_shader_replace_items(dir: &Path) -> bool {
    !list_matching_items(dir, is_shader_replace_item).is_empty()
        || !list_matching_items(&dir.join(DISABLED_DIR), is_shader_replace_item).is_empty()
}

/// Auto-detects the active `shader-replace` directory matching `m6.exe` (`shader_replace.rs`):
/// `M6_SHADER_REPLACE`/`LARP_SHADER_REPLACE` env, `bin\shader-replace`, `<Larp>\shader-replace`,
/// `<parent>\shader-replace` (`target\shader-replace`), or `<storage>\runtime\shader-replace`.
pub fn resolve_shader_replace_dir(bin_dir: &Path) -> PathBuf {
    for key in ["M6_SHADER_REPLACE", "LARP_SHADER_REPLACE"] {
        if let Ok(raw) = std::env::var(key) {
            let trimmed = raw.trim();
            if !trimmed.is_empty()
                && !matches!(trimmed.to_ascii_lowercase().as_str(), "0" | "off" | "none")
            {
                let p = PathBuf::from(trimmed);
                if p.is_dir() {
                    return p;
                }
            }
        }
    }
    let root = larp_root_from_bin(bin_dir);
    let mut candidates = vec![bin_dir.join("shader-replace"), root.join("shader-replace")];
    if let Some(parent) = bin_dir.parent() {
        let sibling = parent.join("shader-replace");
        if !candidates.contains(&sibling) {
            candidates.push(sibling);
        }
    }
    #[cfg(not(test))]
    {
        let staged = crate::profiles_io::app_data_dir()
            .join("runtime")
            .join("shader-replace");
        if !candidates.contains(&staged) {
            candidates.push(staged);
        }
    }
    if let Some(found) = candidates.iter().find(|d| dir_has_shader_replace_items(d)) {
        return found.clone();
    }
    if let Some(existing) = candidates.iter().find(|d| d.is_dir()) {
        return existing.clone();
    }
    bin_dir.join("shader-replace")
}

/// Returns dedicated `mods\` directories scanned by `m6.exe` (`apps/larp/src/mods.rs`):
/// `<larp-root>\mods`, `<bin-dir>\mods`, and `<localappdata>\larp\mods`.
pub fn mod_search_dirs_with_local(bin_dir: &Path, local_appdata: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let root = larp_root_from_bin(bin_dir);
    let root_mods = root.join("mods");
    dirs.push(root_mods);
    let bin_mods = bin_dir.join("mods");
    if !dirs.contains(&bin_mods) {
        dirs.push(bin_mods);
    }
    if let Some(local) = local_appdata {
        let local_mods = local.join("larp").join("mods");
        if !dirs.contains(&local_mods) {
            dirs.push(local_mods);
        }
    }
    dirs
}

fn default_local_appdata() -> Option<PathBuf> {
    #[cfg(test)]
    {
        None
    }
    #[cfg(not(test))]
    {
        std::env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
}

/// Picks the best existing mods folder to open in Explorer (`<larp-root>\mods`, `<bin>\mods`,
/// `%LOCALAPPDATA%\larp\mods`, falling back to `bin_dir`).
pub fn resolve_primary_mods_dir(bin_dir: &Path) -> PathBuf {
    let local = default_local_appdata();
    let dirs = mod_search_dirs_with_local(bin_dir, local.as_deref());
    if let Some(d) = dirs.iter().find(|d| {
        !list_matching_items(d, is_mods_folder_item).is_empty()
            || !list_matching_items(&d.join(DISABLED_DIR), is_mods_folder_item).is_empty()
    }) {
        return d.clone();
    }
    if let Some(d) = dirs.into_iter().find(|d| d.is_dir()) {
        return d;
    }
    bin_dir.to_path_buf()
}

fn list_matching_items(dir: &Path, pred: fn(&Path, bool) -> bool) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if pred(&p, meta.is_dir()) {
            out.push(p);
        }
    }
    out.sort();
    out
}

pub fn scan_shader_replace(bin_dir: &Path) -> ToggleInventory {
    let sr = resolve_shader_replace_dir(bin_dir);
    let active = list_matching_items(&sr, is_shader_replace_item).len();
    let disabled = list_matching_items(&sr.join(DISABLED_DIR), is_shader_replace_item).len();
    ToggleInventory { active, disabled }
}

pub fn scan_loose_mods_with_local(
    bin_dir: &Path,
    local_appdata: Option<&Path>,
) -> ToggleInventory {
    let mut active = list_matching_items(bin_dir, is_loose_asi_item).len();
    let mut disabled = list_matching_items(&bin_dir.join(DISABLED_DIR), is_loose_asi_item).len();
    for dir in mod_search_dirs_with_local(bin_dir, local_appdata) {
        active += list_matching_items(&dir, is_mods_folder_item).len();
        disabled += list_matching_items(&dir.join(DISABLED_DIR), is_mods_folder_item).len();
    }
    ToggleInventory { active, disabled }
}

pub fn scan_loose_asi(bin_dir: &Path) -> ToggleInventory {
    let local = default_local_appdata();
    scan_loose_mods_with_local(bin_dir, local.as_deref())
}

fn move_non_destructive(src: &Path, dst_dir: &Path) -> Result<(), String> {
    let name = src
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("Invalid item name: {}", src.display()))?;
    if is_protected_core_binary(name) {
        return Err(format!("Refusing to move protected core binary: {name}"));
    }
    fs::create_dir_all(dst_dir)
        .map_err(|e| format!("create {}: {e}", dst_dir.display()))?;
    let dst = dst_dir.join(name);
    if dst.exists() {
        return Err(format!(
            "Target already exists (refusing to overwrite): {}",
            dst.display()
        ));
    }
    fs::rename(src, &dst)
        .map_err(|e| format!("move {} -> {}: {e}", src.display(), dst.display()))
}

/// Non-destructively enables or disables all `.dxil` + `heap-2097152/` items in the resolved
/// `shader-replace/` directory by moving them to/from `_disabled/`. Never deletes files.
pub fn set_shader_replace_enabled(bin_dir: &Path, enable: bool) -> Result<usize, String> {
    let sr = resolve_shader_replace_dir(bin_dir);
    let dis = sr.join(DISABLED_DIR);
    let (from_dir, to_dir) = if enable { (&dis, &sr) } else { (&sr, &dis) };
    let items = list_matching_items(from_dir, is_shader_replace_item);
    for item in &items {
        move_non_destructive(item, to_dir)?;
    }
    Ok(items.len())
}

/// Non-destructively enables or disables loose mods across `bin/*.asi` and `m6.exe`'s
/// `mods\` directories (`<larp-root>\mods`, `<bin>\mods`, `<localappdata>\larp\mods` `.asi`/`.dll`)
/// by moving them to/from each folder's sibling `_disabled/` subfolder. Never deletes files or
/// touches protected core binaries.
pub fn set_loose_mods_enabled_with_local(
    bin_dir: &Path,
    enable: bool,
    local_appdata: Option<&Path>,
) -> Result<usize, String> {
    let mut moved = 0usize;
    let dis = bin_dir.join(DISABLED_DIR);
    let (from_dir, to_dir): (&Path, &Path) = if enable { (&dis, bin_dir) } else { (bin_dir, &dis) };
    let bin_items = list_matching_items(from_dir, is_loose_asi_item);
    for item in &bin_items {
        move_non_destructive(item, to_dir)?;
        moved += 1;
    }
    for dir in mod_search_dirs_with_local(bin_dir, local_appdata) {
        let mod_dis = dir.join(DISABLED_DIR);
        let (src_dir, dst_dir): (&Path, &Path) =
            if enable { (&mod_dis, &dir) } else { (&dir, &mod_dis) };
        let items = list_matching_items(src_dir, is_mods_folder_item);
        for item in &items {
            move_non_destructive(item, dst_dir)?;
            moved += 1;
        }
    }
    Ok(moved)
}

pub fn set_loose_asi_enabled(bin_dir: &Path, enable: bool) -> Result<usize, String> {
    let local = default_local_appdata();
    set_loose_mods_enabled_with_local(bin_dir, enable, local.as_deref())
}

/// Reads PE `VS_FIXEDFILEINFO` file version without loading the DLL into the process.
#[cfg(windows)]
pub fn read_pe_version(path: &Path) -> Option<String> {
    use windows::core::{w, HSTRING};
    use windows::Win32::Storage::FileSystem::{
        GetFileVersionInfoSizeW, GetFileVersionInfoW, VerQueryValueW, VS_FIXEDFILEINFO,
    };
    let name = HSTRING::from(path.as_os_str());
    unsafe {
        let size = GetFileVersionInfoSizeW(&name, None);
        if size == 0 {
            return None;
        }
        let mut bytes = vec![0u8; size as usize];
        GetFileVersionInfoW(&name, None, size, bytes.as_mut_ptr().cast()).ok()?;
        let mut ptr = std::ptr::null_mut();
        let mut len = 0;
        if !VerQueryValueW(bytes.as_ptr().cast(), w!("\\"), &mut ptr, &mut len).as_bool()
            || ptr.is_null()
            || (len as usize) < size_of::<VS_FIXEDFILEINFO>()
        {
            return None;
        }
        let info = ptr.cast::<VS_FIXEDFILEINFO>().read_unaligned();
        let (a, b) = (info.dwFileVersionMS, info.dwFileVersionLS);
        Some(format!(
            "{}.{}.{}.{}",
            a >> 16,
            a & 65535,
            b >> 16,
            b & 65535
        ))
    }
}

#[cfg(not(windows))]
pub fn read_pe_version(_: &Path) -> Option<String> {
    None
}

/// Resolves the live path of an upscaler DLL across `bin/dlss/`, `bin/`, `Larp/dlss/`,
/// and `bin/streamline/`, defaulting to `bin/dlss/<name>` when absent.
pub fn resolve_upscaler_dll_path(bin_dir: &Path, dll_name: &str) -> PathBuf {
    let root = larp_root_from_bin(bin_dir);
    for dir in [
        bin_dir.join("dlss"),
        bin_dir.to_path_buf(),
        root.join("dlss"),
        bin_dir.join("streamline"),
    ] {
        let candidate = dir.join(dll_name);
        if candidate.is_file() {
            return candidate;
        }
    }
    bin_dir.join("dlss").join(dll_name)
}

pub fn list_dll_backups(storage_dir: &Path, dll_name: &str) -> Vec<DllBackupInfo> {
    let root = storage_dir.join("dll-backups").join(dll_name);
    let Ok(entries) = fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        if !entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            continue;
        }
        let manifest_path = dir.join(DLL_MANIFEST_NAME);
        let Ok(bytes) = fs::read(&manifest_path) else {
            continue;
        };
        let Ok(m) = serde_json::from_slice::<DllBackupManifest>(&bytes) else {
            continue;
        };
        if dir.join(&m.dll_name).is_file() {
            out.push(DllBackupInfo {
                timestamp: m.timestamp,
                dir,
                sha256: m.sha256,
                version: m.version,
            });
        }
    }
    out.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
    out
}

fn atomic_replace_file(src: &Path, dst: &Path) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let tmp = dst.with_extension(format!("dll.tmp.{}", std::process::id()));
    let copy_res = (|| -> std::io::Result<()> {
        let mut reader = File::open(src)?;
        let mut writer = File::create(&tmp)?;
        std::io::copy(&mut reader, &mut writer)?;
        writer.sync_all()?;
        Ok(())
    })();
    if let Err(e) = copy_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("stage replacement: {e}"));
    }
    if let Err(e) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("atomic replace {}: {e}", dst.display()));
    }
    Ok(())
}

/// Swaps an allow-listed upscaler DLL with a user-supplied local `.dll` file.
/// 1. Validates `dll_name` is in `UPSCALER_DLLS` and `replacement` is a local `.dll` with PE `MZ` header.
/// 2. Copies the existing original DLL (if present) into `<storage_dir>/dll-backups/<dll>/<timestamp>/`
///    with a SHA-256 manifest.
/// 3. Atomically replaces the target DLL and verifies the installed SHA-256 matches `replacement`.
pub fn swap_local_dll(
    bin_dir: &Path,
    storage_dir: &Path,
    dll_name: &str,
    replacement: &Path,
) -> Result<(Option<DllBackupInfo>, String), String> {
    if !UPSCALER_DLLS
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(dll_name))
    {
        return Err(format!("Refusing to swap non-upscaler DLL: {dll_name}"));
    }
    if !replacement.is_file() {
        return Err(format!(
            "Replacement DLL not found: {}",
            replacement.display()
        ));
    }
    if !replacement
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("dll"))
    {
        return Err("Replacement file must have a .dll extension.".into());
    }
    let meta = fs::metadata(replacement).map_err(|e| format!("stat replacement: {e}"))?;
    if meta.len() < 2 {
        return Err("Replacement DLL is empty or truncated.".into());
    }
    {
        use std::io::Read as _;
        let mut magic = [0u8; 2];
        let mut f = File::open(replacement).map_err(|e| format!("open replacement: {e}"))?;
        f.read_exact(&mut magic)
            .map_err(|e| format!("read header: {e}"))?;
        if &magic != b"MZ" {
            return Err("Replacement file is not a valid Windows PE DLL (missing MZ header).".into());
        }
    }

    let target = resolve_upscaler_dll_path(bin_dir, dll_name);
    if target == replacement {
        return Err("Replacement path is already the active DLL.".into());
    }

    let backup = if target.is_file() {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let base_ts = format_utc_timestamp(secs);
        let root = storage_dir.join("dll-backups").join(dll_name);
        fs::create_dir_all(&root).map_err(|e| format!("create backup root: {e}"))?;
        let mut ts = base_ts.clone();
        let mut suffix = 1u32;
        while root.join(&ts).exists() {
            ts = format!("{base_ts}-{suffix}");
            suffix += 1;
        }
        let backup_dir = root.join(&ts);
        fs::create_dir_all(&backup_dir).map_err(|e| format!("create backup dir: {e}"))?;
        let backup_dll = backup_dir.join(dll_name);
        let size_bytes = fs::copy(&target, &backup_dll)
            .map_err(|e| format!("backup original DLL: {e}"))?;
        let orig_sha = sha256_file(&target)?;
        let copy_sha = sha256_file(&backup_dll)?;
        if orig_sha != copy_sha {
            return Err("Backup SHA-256 verification failed; aborting swap.".into());
        }
        let version = read_pe_version(&backup_dll);
        let manifest = DllBackupManifest {
            dll_name: dll_name.into(),
            timestamp: ts.clone(),
            sha256: copy_sha.clone(),
            version: version.clone(),
            size_bytes,
        };
        let manifest_bytes =
            serde_json::to_vec_pretty(&manifest).map_err(|e| format!("encode manifest: {e}"))?;
        let m_tmp = backup_dir.join(format!("{DLL_MANIFEST_NAME}.tmp"));
        let mut f = File::create(&m_tmp).map_err(|e| format!("create manifest: {e}"))?;
        f.write_all(&manifest_bytes)
            .and_then(|_| f.sync_all())
            .map_err(|e| format!("write manifest: {e}"))?;
        drop(f);
        fs::rename(&m_tmp, backup_dir.join(DLL_MANIFEST_NAME))
            .map_err(|e| format!("commit manifest: {e}"))?;
        Some(DllBackupInfo {
            timestamp: ts,
            dir: backup_dir,
            sha256: copy_sha,
            version,
        })
    } else {
        None
    };

    let want_sha = sha256_file(replacement)?;
    atomic_replace_file(replacement, &target)?;
    let got_sha = sha256_file(&target)?;
    if got_sha != want_sha {
        return Err("Installed DLL SHA-256 mismatch after copy.".into());
    }
    Ok((backup, got_sha))
}

/// Restores the latest backed-up original DLL, verifying SHA-256 before and after copy.
pub fn rollback_local_dll(
    bin_dir: &Path,
    storage_dir: &Path,
    dll_name: &str,
) -> Result<DllBackupInfo, String> {
    if !UPSCALER_DLLS
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(dll_name))
    {
        return Err(format!("Refusing to rollback non-upscaler DLL: {dll_name}"));
    }
    let backups = list_dll_backups(storage_dir, dll_name);
    let latest = backups
        .into_iter()
        .next()
        .ok_or_else(|| format!("No backup available for {dll_name}."))?;

    let src = latest.dir.join(dll_name);
    let src_sha = sha256_file(&src)?;
    if src_sha != latest.sha256 {
        return Err(format!(
            "Backup SHA-256 mismatch for {dll_name} ({}); refusing to restore.",
            latest.timestamp
        ));
    }

    let target = resolve_upscaler_dll_path(bin_dir, dll_name);
    atomic_replace_file(&src, &target)?;
    let restored_sha = sha256_file(&target)?;
    if restored_sha != latest.sha256 {
        return Err("Restored DLL SHA-256 verification failed.".into());
    }
    Ok(latest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_destructive_mod_and_shader_replace_toggles_protect_core_binaries() {
        let root = std::env::temp_dir().join(format!("m6_mods_io_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let bin = root.join("bin");
        let sr = bin.join("shader-replace");
        let heap = sr.join("heap-2097152");
        fs::create_dir_all(&heap).unwrap();
        fs::write(bin.join("m6.exe"), b"MZ-core").unwrap();
        fs::write(bin.join("d3d12core.dll"), b"MZ-d3d").unwrap();
        fs::write(bin.join("custom_mod.asi"), b"asi-payload").unwrap();
        fs::write(sr.join("mesh_fix.dxil"), b"dxil-payload").unwrap();
        fs::write(heap.join("nested.dxil"), b"nested-dxil").unwrap();

        assert!(is_protected_core_binary("m6.exe"));
        assert!(is_protected_core_binary("D3D12Core.dll"));
        assert!(is_protected_core_binary("nvngx_dlss.dll"));
        assert!(!is_protected_core_binary("custom_mod.asi"));

        // Initial scan sees active items.
        assert_eq!(scan_shader_replace(&bin), ToggleInventory { active: 2, disabled: 0 });
        assert_eq!(scan_loose_asi(&bin), ToggleInventory { active: 1, disabled: 0 });

        // Disable moves cleanly into _disabled without touching core binaries.
        assert_eq!(set_shader_replace_enabled(&bin, false).unwrap(), 2);
        assert_eq!(set_loose_asi_enabled(&bin, false).unwrap(), 1);
        assert_eq!(scan_shader_replace(&bin), ToggleInventory { active: 0, disabled: 2 });
        assert_eq!(scan_loose_asi(&bin), ToggleInventory { active: 0, disabled: 1 });
        assert!(bin.join("m6.exe").is_file());
        assert!(bin.join("d3d12core.dll").is_file());
        assert!(bin.join("_disabled").join("custom_mod.asi").is_file());
        assert!(sr.join("_disabled").join("mesh_fix.dxil").is_file());
        assert!(sr.join("_disabled").join("heap-2097152").join("nested.dxil").is_file());

        // Re-enable moves everything back intact.
        assert_eq!(set_shader_replace_enabled(&bin, true).unwrap(), 2);
        assert_eq!(set_loose_asi_enabled(&bin, true).unwrap(), 1);
        assert_eq!(scan_shader_replace(&bin), ToggleInventory { active: 2, disabled: 0 });
        assert_eq!(scan_loose_asi(&bin), ToggleInventory { active: 1, disabled: 0 });
        assert_eq!(fs::read(bin.join("custom_mod.asi")).unwrap(), b"asi-payload");
        assert_eq!(fs::read(heap.join("nested.dxil")).unwrap(), b"nested-dxil");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn local_dll_swap_backs_up_with_sha256_and_rolls_back_cleanly() {
        let root = std::env::temp_dir().join(format!("m6_dll_swap_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let bin = root.join("bin");
        let dlss = bin.join("dlss");
        let storage = root.join("storage");
        fs::create_dir_all(&dlss).unwrap();

        let live_dll = dlss.join("nvngx_dlss.dll");
        let orig_bytes = b"MZ-original-dlss-3.7-payload";
        let new_bytes = b"MZ-new-dlss-4.0-payload";
        fs::write(&live_dll, orig_bytes).unwrap();
        let orig_sha = sha256_file(&live_dll).unwrap();

        let incoming = root.join("incoming.dll");
        fs::write(&incoming, new_bytes).unwrap();
        let new_sha = sha256_file(&incoming).unwrap();

        // Reject non-PE and non-allowlisted names.
        let bad_file = root.join("not_pe.dll");
        fs::write(&bad_file, b"NOT_A_PE").unwrap();
        assert!(swap_local_dll(&bin, &storage, "nvngx_dlss.dll", &bad_file).is_err());
        assert!(swap_local_dll(&bin, &storage, "m6.exe", &incoming).is_err());
        assert_eq!(fs::read(&live_dll).unwrap(), orig_bytes);

        // Perform real local swap.
        let (backup, installed_sha) =
            swap_local_dll(&bin, &storage, "nvngx_dlss.dll", &incoming).unwrap();
        let backup = backup.expect("original backup created");
        assert_eq!(backup.sha256, orig_sha);
        assert_eq!(installed_sha, new_sha);
        assert_eq!(fs::read(&live_dll).unwrap(), new_bytes);
        assert_eq!(list_dll_backups(&storage, "nvngx_dlss.dll").len(), 1);

        // Rollback restores exact original bytes and verifies SHA-256.
        let restored = rollback_local_dll(&bin, &storage, "nvngx_dlss.dll").unwrap();
        assert_eq!(restored.sha256, orig_sha);
        assert_eq!(fs::read(&live_dll).unwrap(), orig_bytes);
        assert_eq!(sha256_file(&live_dll).unwrap(), orig_sha);

        // Corrupted backup is rejected before touching live DLL.
        fs::write(backup.dir.join("nvngx_dlss.dll"), b"MZ-tampered").unwrap();
        assert!(rollback_local_dll(&bin, &storage, "nvngx_dlss.dll").is_err());
        assert_eq!(fs::read(&live_dll).unwrap(), orig_bytes);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn runtime_dll_auto_detection_finds_all_required_dll_folders() {
        let root = std::env::temp_dir().join(format!("m6_dll_detect_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let bin = root.join("Larp").join("bin");
        let fsr = root.join("Larp").join("fsr");
        let sl = bin.join("streamline");
        let d3d = bin.join("D3D12");
        let ota = root.join("ngx").join("latewarp").join("1.0");
        let sys32 = root.join("System32");
        for d in [&bin, &fsr, &sl, &d3d, &ota, &sys32] {
            fs::create_dir_all(d).unwrap();
        }
        // DLSS placed directly beside m6.exe (not in bin/dlss), FSR in Larp/fsr, Streamline in bin/streamline,
        // Latewarp in NGX OTA store, D3D12Core bundled, vcruntime in System32.
        fs::write(bin.join("nvngx_dlss.dll"), b"MZ").unwrap();
        fs::write(fsr.join("amd_fidelityfx_loader_dx12.dll"), b"MZ").unwrap();
        fs::write(sl.join("sl.interposer.dll"), b"MZ").unwrap();
        fs::write(ota.join("nvngx_latewarp.dll"), b"MZ").unwrap();
        fs::write(d3d.join("D3D12Core.dll"), b"MZ").unwrap();
        fs::write(sys32.join("vcruntime140.dll"), b"MZ").unwrap();

        let drv = root.join("DriverStore");
        let builtins = drv.join("ngx-builtins");
        let nv_sdk = root.join("ProgramFilesNV").join("Tool");
        for d in [&drv, &builtins, &nv_sdk] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(drv.join("nvngx_dlssg.dll"), b"MZ-dlssg").unwrap();
        fs::write(builtins.join("nvngx_dlssd.dll"), b"MZ-dlssd").unwrap();
        fs::write(nv_sdk.join("nvngx_dlss.dll"), b"MZ-dlss-sdk").unwrap();

        let detected = detect_runtime_dll_dirs_with_system(
            &bin,
            Path::new(""),
            Some(&drv),
            Some(&nv_sdk),
            Some(&ota),
            Some(&sys32),
        );
        assert_eq!(detected.dlss_dir.as_deref(), Some(bin.as_path()));
        // Local bin/nvngx_dlss.dll wins over SDK; missing dlssg & dlssd auto-detect from DriverStore!
        assert_eq!(detected.dlss_resolved[0].as_ref().unwrap().1, "bin");
        assert_eq!(
            detected.dlss_resolved[1].as_ref().unwrap().1,
            "NVIDIA Driver"
        );
        assert_eq!(
            detected.dlss_resolved[2].as_ref().unwrap().1,
            "NVIDIA Driver"
        );
        assert!(detected.needs_dlss_staging());
        let stage = root.join("staged_dlss");
        stage_dlss_dlls_into(&stage, &detected.dlss_stage_sources()).unwrap();
        assert!(stage.join("nvngx_dlss.dll").is_file());
        assert!(stage.join("nvngx_dlssg.dll").is_file());
        assert!(stage.join("nvngx_dlssd.dll").is_file());
        assert!(stage.join("nvngx_latewarp.dll").is_file());

        assert_eq!(detected.fsr_dir.as_deref(), Some(fsr.as_path()));
        assert_eq!(detected.streamline_dir.as_deref(), Some(sl.as_path()));
        assert_eq!(detected.latewarp_dir.as_deref(), Some(ota.as_path()));
        assert_eq!(
            detected.agility_dll.as_deref(),
            Some(d3d.join("D3D12Core.dll").as_path())
        );
        assert!(detected.agility_bundled);
        assert!(detected.vc_runtime_ok);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn shader_replace_and_mods_auto_detect_across_m6_folders() {
        let root = std::env::temp_dir().join(format!("m6_mods_autodetect_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let larp = root.join("Larp");
        let bin = larp.join("bin");
        let larp_sr = larp.join("shader-replace");
        let larp_mods = larp.join("mods");
        let local_appdata = root.join("LocalAppData");
        let local_mods = local_appdata.join("larp").join("mods");
        for d in [&bin, &larp_sr, &larp_mods, &local_mods] {
            fs::create_dir_all(d).unwrap();
        }
        // Shader replacements placed in <Larp>\shader-replace (not bin\shader-replace).
        fs::write(larp_sr.join("abcd1234.compute.dxil"), b"DXBC").unwrap();
        // Mods across <Larp>\mods (.dll), %LOCALAPPDATA%\larp\mods (.asi), and bin\ (.asi).
        fs::write(larp_mods.join("camera_fix.dll"), b"MZ").unwrap();
        fs::write(local_mods.join("hud_tweak.asi"), b"MZ").unwrap();
        fs::write(bin.join("loose.asi"), b"MZ").unwrap();
        // Protected DLL inside mods\ must never be counted or moved.
        fs::write(larp_mods.join("d3d12core.dll"), b"MZ").unwrap();

        assert_eq!(resolve_shader_replace_dir(&bin), larp_sr);
        assert_eq!(scan_shader_replace(&bin).active, 1);

        let inv = scan_loose_mods_with_local(&bin, Some(&local_appdata));
        assert_eq!(inv.active, 3);
        assert_eq!(inv.disabled, 0);

        assert_eq!(
            set_loose_mods_enabled_with_local(&bin, false, Some(&local_appdata)).unwrap(),
            3
        );
        assert_eq!(scan_loose_mods_with_local(&bin, Some(&local_appdata)).disabled, 3);
        assert!(larp_mods.join("d3d12core.dll").is_file());

        assert_eq!(
            set_loose_mods_enabled_with_local(&bin, true, Some(&local_appdata)).unwrap(),
            3
        );
        assert_eq!(scan_loose_mods_with_local(&bin, Some(&local_appdata)).active, 3);

        let _ = fs::remove_dir_all(&root);
    }
}
