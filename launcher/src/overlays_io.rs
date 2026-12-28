//! Local Ultrawide (`uw-options.ini`), local ReShade (`ReShade.ini` + `_disabled/` DLL toggle),
//! and `%LOCALAPPDATA%\m6-launcher\visual-tweaks.json` atomic persistence + isolated cache helper.
//!
//! Zero internet downloads; preserves comments and unknown keys; never touches canonical Tier-0.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

const VISUAL_TWEAKS_FILE: &str = "visual-tweaks.json";
const MAX_TWEAKS_BYTES: usize = 32 * 1024;
const DISABLED_DIR: &str = "_disabled";

/// Persisted visual tweak toggles under `%LOCALAPPDATA%\m6-launcher\visual-tweaks.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisualTweaks {
    pub depth_of_field: bool,
    pub vignette: bool,
    pub heat_haze: bool,
    pub rain_fix: bool,
    pub ultrawide: bool,
    pub reshade_preset: bool,
}

impl VisualTweaks {
    /// True when any shader-mutating tweak (`depth_of_field`, `vignette`, `heat_haze`) is enabled.
    /// `rain_fix` is `Cache: NONE` and does NOT trigger isolated cache redirection.
    pub fn needs_isolated_cache(&self) -> bool {
        self.depth_of_field || self.vignette || self.heat_haze
    }
}

/// Returns the isolated sibling shader/pipeline cache folder (`cache-visual-tweaks`)
/// so canonical Tier-0 (`cache\`) is never modified or invalidated.
pub fn isolated_cache_dir(canonical_cache_dir: &Path) -> PathBuf {
    match canonical_cache_dir.parent() {
        Some(parent) => parent.join("cache-visual-tweaks"),
        None => canonical_cache_dir.with_file_name("cache-visual-tweaks"),
    }
}

fn atomic_write_text(dest: &Path, text: &str) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let tmp = dest.with_extension(format!("tmp.{}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write temp {}: {e}", tmp.display()));
    }
    if let Err(e) = fs::rename(&tmp, dest) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("commit {}: {e}", dest.display()));
    }
    Ok(())
}

pub fn load_visual_tweaks(storage_dir: &Path) -> VisualTweaks {
    let path = storage_dir.join(VISUAL_TWEAKS_FILE);
    let Ok(bytes) = fs::read(&path) else {
        return VisualTweaks::default();
    };
    if bytes.len() > MAX_TWEAKS_BYTES {
        return VisualTweaks::default();
    }
    serde_json::from_slice(&bytes).unwrap_or_default()
}

pub fn save_visual_tweaks(storage_dir: &Path, tweaks: &VisualTweaks) -> Result<(), String> {
    let text = serde_json::to_string_pretty(tweaks)
        .map_err(|e| format!("encode visual-tweaks.json: {e}"))?;
    if text.len() > MAX_TWEAKS_BYTES {
        return Err("visual-tweaks.json exceeds 32 KiB.".into());
    }
    atomic_write_text(&storage_dir.join(VISUAL_TWEAKS_FILE), &text)
}

// ---------------------------------------------------------------------------
// Ultrawide (`uw-options.ini`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UwOptions {
    pub enabled: bool,
    pub auto_res: bool,
    pub res_x: String,
    pub res_y: String,
    pub fov_scale: String,
    pub hud_scale: String,
}

impl Default for UwOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            auto_res: true,
            res_x: String::new(),
            res_y: String::new(),
            fov_scale: String::new(),
            hud_scale: String::new(),
        }
    }
}

fn strip_uw_comment(line: &str) -> &str {
    let no_slash = line.split("//").next().unwrap_or(line);
    no_slash.split([';', '#']).next().unwrap_or(no_slash)
}

fn parse_uw_value(text: &str, key: &str) -> Option<String> {
    text.lines().find_map(|l| {
        let clean = strip_uw_comment(l);
        let (k, v) = clean.split_once('=')?;
        let v = v.trim();
        (k.trim().eq_ignore_ascii_case(key) && !v.is_empty()).then(|| v.to_string())
    })
}

pub fn parse_uw_options(text: &str) -> UwOptions {
    let auto_res = parse_uw_value(text, "auto_res")
        .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "true" | "1" | "yes" | "on"));
    let res_x = parse_uw_value(text, "res_x").unwrap_or_default();
    let res_y = parse_uw_value(text, "res_y").unwrap_or_default();
    let fov_scale = parse_uw_value(text, "fov_scale").unwrap_or_default();
    let hud_scale = parse_uw_value(text, "hud_scale").unwrap_or_default();
    let enabled = auto_res
        || (!res_x.is_empty() && !res_y.is_empty())
        || !fov_scale.is_empty()
        || !hud_scale.is_empty();
    UwOptions {
        enabled,
        auto_res,
        res_x,
        res_y,
        fov_scale,
        hud_scale,
    }
}

pub fn load_uw_options(path: &Path) -> UwOptions {
    fs::read_to_string(path)
        .map(|s| parse_uw_options(&s))
        .unwrap_or_default()
}

/// Merges `opts` into `existing` `uw-options.ini` text, preserving all `//`, `;`, `#`
/// comments, unknown keys, and original CRLF/LF line endings.
pub fn merge_uw_options(existing: &str, opts: &UwOptions) -> String {
    let newline = if existing.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let had_trailing_nl = existing.ends_with('\n');
    let mut lines: Vec<String> = if existing.is_empty() {
        vec![
            "// M6 ultrawide options (uw-options.ini). Empty values mean unchanged.".into(),
        ]
    } else {
        existing
            .split('\n')
            .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
            .collect()
    };
    if had_trailing_nl && lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }

    let desired: [(&str, String); 5] = if opts.enabled {
        [
            ("auto_res", if opts.auto_res { "true".into() } else { "false".into() }),
            ("res_x", opts.res_x.trim().to_string()),
            ("res_y", opts.res_y.trim().to_string()),
            ("fov_scale", opts.fov_scale.trim().to_string()),
            ("hud_scale", opts.hud_scale.trim().to_string()),
        ]
    } else {
        [
            ("auto_res", "false".into()),
            ("res_x", String::new()),
            ("res_y", String::new()),
            ("fov_scale", String::new()),
            ("hud_scale", String::new()),
        ]
    };

    let mut seen = [false; 5];
    for line in &mut lines {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with(';')
            || trimmed.starts_with('#')
            || trimmed.starts_with('[')
        {
            continue;
        }
        let matched = strip_uw_comment(line)
            .split_once('=')
            .and_then(|(raw_k, _)| {
                let key = raw_k.trim();
                desired
                    .iter()
                    .position(|(want_k, _)| key.eq_ignore_ascii_case(want_k))
            });
        if let Some(idx) = matched {
            seen[idx] = true;
            let (want_k, want_v) = &desired[idx];
            *line = if want_v.is_empty() {
                format!("{want_k} =")
            } else {
                format!("{want_k} = {want_v}")
            };
        }
    }

    for (idx, (want_k, want_v)) in desired.iter().enumerate() {
        if !seen[idx] {
            if want_v.is_empty() {
                lines.push(format!("{want_k} ="));
            } else {
                lines.push(format!("{want_k} = {want_v}"));
            }
        }
    }

    let mut out = lines.join(newline);
    if !out.is_empty() && (had_trailing_nl || existing.is_empty()) {
        out.push_str(newline);
    }
    out
}

pub fn write_uw_options_atomic(path: &Path, opts: &UwOptions) -> Result<(), String> {
    let existing = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(format!("read {}: {e}", path.display())),
    };
    let merged = merge_uw_options(&existing, opts);
    atomic_write_text(path, &merged)
}

// ---------------------------------------------------------------------------
// Local ReShade Manager (`ReShade.ini` + local `ReShade64.dll` / `dxgi.dll`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReShadeStatus {
    pub ini_path: Option<PathBuf>,
    pub preset_path: String,
    pub active_dll: Option<String>,
    pub disabled_dll: Option<String>,
}

impl ReShadeStatus {
    pub fn installed(&self) -> bool {
        self.ini_path.is_some() || self.active_dll.is_some() || self.disabled_dll.is_some()
    }

    pub fn dll_enabled(&self) -> bool {
        self.active_dll.is_some()
    }
}

/// Detects local ReShade files beside `m6.exe` (`ReShade.ini`, `ReShade64.dll`, or `dxgi.dll`
/// when `ReShade.ini` is present). Never downloads or creates files.
pub fn detect_reshade(bin_dir: &Path) -> ReShadeStatus {
    let ini = bin_dir.join("ReShade.ini");
    let has_ini = ini.is_file();
    let ini_path = has_ini.then_some(ini.clone());
    let preset_path = ini_path
        .as_ref()
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|s| parse_reshade_preset_path(&s))
        .unwrap_or_default();

    let active_dll = if bin_dir.join("ReShade64.dll").is_file() {
        Some("ReShade64.dll".into())
    } else if has_ini && bin_dir.join("dxgi.dll").is_file() {
        Some("dxgi.dll".into())
    } else {
        None
    };

    let dis = bin_dir.join(DISABLED_DIR);
    let disabled_dll = if dis.join("ReShade64.dll").is_file() {
        Some("ReShade64.dll".into())
    } else if dis.join("dxgi.dll").is_file() {
        Some("dxgi.dll".into())
    } else {
        None
    };

    ReShadeStatus {
        ini_path,
        preset_path,
        active_dll,
        disabled_dll,
    }
}

pub fn parse_reshade_preset_path(text: &str) -> Option<String> {
    let mut in_general = false;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('[') && t.ends_with(']') {
            in_general = t.eq_ignore_ascii_case("[GENERAL]");
            continue;
        }
        if t.is_empty() || t.starts_with(';') || t.starts_with('#') {
            continue;
        }
        if in_general {
            if let Some((k, v)) = t.split_once('=') {
                if k.trim().eq_ignore_ascii_case("PresetPath") {
                    return Some(v.trim().to_string());
                }
            }
        }
    }
    None
}

/// Atomically merges `PresetPath=<preset_path>` into `[GENERAL]` of `ReShade.ini`,
/// preserving all other sections, comments, unknown keys, and line endings.
pub fn merge_reshade_ini(existing: &str, preset_path: &str) -> String {
    let newline = if existing.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let had_trailing_nl = existing.ends_with('\n');
    let mut lines: Vec<String> = if existing.is_empty() {
        Vec::new()
    } else {
        existing
            .split('\n')
            .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
            .collect()
    };
    if had_trailing_nl && lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }

    let mut in_general = false;
    let mut general_end: Option<usize> = None;
    let mut replaced = false;

    for (idx, line) in lines.iter_mut().enumerate() {
        let t = line.trim();
        if t.starts_with('[') && t.ends_with(']') {
            if in_general {
                general_end = Some(idx);
                in_general = false;
            }
            if t.eq_ignore_ascii_case("[GENERAL]") {
                in_general = true;
            }
            continue;
        }
        if in_general && !t.is_empty() && !t.starts_with(';') && !t.starts_with('#') {
            if let Some((k, _)) = line.split_once('=') {
                if k.trim().eq_ignore_ascii_case("PresetPath") {
                    *line = format!("PresetPath={preset_path}");
                    replaced = true;
                }
            }
        }
    }
    if in_general {
        general_end = Some(lines.len());
    }

    if !replaced {
        match general_end {
            Some(pos) => {
                let mut insert_at = pos;
                while insert_at > 0 && lines[insert_at - 1].trim().is_empty() {
                    insert_at -= 1;
                }
                lines.insert(insert_at, format!("PresetPath={preset_path}"));
            }
            None => {
                if !lines.is_empty() && !lines.last().unwrap().trim().is_empty() {
                    lines.push(String::new());
                }
                lines.push("[GENERAL]".into());
                lines.push(format!("PresetPath={preset_path}"));
            }
        }
    }

    let mut out = lines.join(newline);
    if !out.is_empty() && (had_trailing_nl || existing.is_empty()) {
        out.push_str(newline);
    }
    out
}

pub fn write_reshade_preset_atomic(ini_path: &Path, preset_path: &Path) -> Result<(), String> {
    if !preset_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("ini"))
    {
        return Err("ReShade preset must be a local .ini file.".into());
    }
    let existing = match fs::read_to_string(ini_path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(format!("read {}: {e}", ini_path.display())),
    };
    let merged = merge_reshade_ini(&existing, &preset_path.to_string_lossy());
    atomic_write_text(ini_path, &merged)
}

/// Non-destructively toggles a local ReShade DLL (`ReShade64.dll` or `dxgi.dll`) between
/// `bin/` and `bin/_disabled/`. Never deletes files; returns `Ok(None)` if not installed locally.
pub fn set_reshade_dll_enabled(bin_dir: &Path, enable: bool) -> Result<Option<String>, String> {
    let st = detect_reshade(bin_dir);
    let dis = bin_dir.join(DISABLED_DIR);
    if enable {
        let Some(dll) = st.disabled_dll else {
            return Ok(st.active_dll);
        };
        let src = dis.join(&dll);
        let dst = bin_dir.join(&dll);
        if dst.exists() {
            return Err(format!("{} already exists in bin/; refusing to overwrite.", dll));
        }
        fs::rename(&src, &dst)
            .map_err(|e| format!("enable {}: {e}", dll))?;
        Ok(Some(dll))
    } else {
        let Some(dll) = st.active_dll else {
            return Ok(None);
        };
        fs::create_dir_all(&dis).map_err(|e| format!("create {}: {e}", dis.display()))?;
        let src = bin_dir.join(&dll);
        let dst = dis.join(&dll);
        if dst.exists() {
            return Err(format!("{} already exists in _disabled/; refusing to overwrite.", dll));
        }
        fs::rename(&src, &dst)
            .map_err(|e| format!("disable {}: {e}", dll))?;
        Ok(Some(dll))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uw_options_and_reshade_ini_preserve_comments_and_unknown_keys() {
        let root = std::env::temp_dir().join(format!("m6_overlays_io_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let bin = root.join("bin");
        fs::create_dir_all(&bin).unwrap();

        // 1. uw-options.ini merge preserves comments, unknown keys, and CRLF.
        let uw_path = bin.join("uw-options.ini");
        let uw_seed = "// User ultrawide note\r\nauto_res = false\r\ncustom_unknown = keep_me\r\nfov_scale =\r\n";
        fs::write(&uw_path, uw_seed).unwrap();

        let opts = UwOptions {
            enabled: true,
            auto_res: false,
            res_x: "3440".into(),
            res_y: "1440".into(),
            fov_scale: "1.15".into(),
            hud_scale: "1.0".into(),
        };
        write_uw_options_atomic(&uw_path, &opts).unwrap();
        let uw_out = fs::read_to_string(&uw_path).unwrap();
        assert!(uw_out.contains("// User ultrawide note\r\n"));
        assert!(uw_out.contains("custom_unknown = keep_me\r\n"));
        assert!(uw_out.contains("res_x = 3440\r\n"));
        assert!(uw_out.contains("res_y = 1440\r\n"));
        assert!(uw_out.contains("fov_scale = 1.15\r\n"));
        assert!(uw_out.contains("hud_scale = 1.0\r\n"));
        assert_eq!(load_uw_options(&uw_path), opts);

        // 2. ReShade.ini merge preserves sections, comments, unknown keys, and toggles local DLL safely.
        let rs_ini = bin.join("ReShade.ini");
        let rs_seed = "; ReShade config\r\n[GENERAL]\r\nPerformanceMode=1\r\nPresetPath=Old.ini\r\n\r\n[OVERLAY]\r\nShowFPS=1\r\n";
        fs::write(&rs_ini, rs_seed).unwrap();
        fs::write(bin.join("ReShade64.dll"), b"MZ-reshade").unwrap();

        let preset = root.join("CleanFilm.ini");
        fs::write(&preset, b"[FX]\n").unwrap();
        write_reshade_preset_atomic(&rs_ini, &preset).unwrap();
        let rs_out = fs::read_to_string(&rs_ini).unwrap();
        assert!(rs_out.contains("; ReShade config\r\n"));
        assert!(rs_out.contains("PerformanceMode=1\r\n"));
        assert!(rs_out.contains("[OVERLAY]\r\nShowFPS=1\r\n"));
        assert!(rs_out.contains(&format!("PresetPath={}\r\n", preset.display())));

        let st1 = detect_reshade(&bin);
        assert!(st1.installed() && st1.dll_enabled());
        assert_eq!(st1.active_dll.as_deref(), Some("ReShade64.dll"));

        assert_eq!(set_reshade_dll_enabled(&bin, false).unwrap().as_deref(), Some("ReShade64.dll"));
        assert!(bin.join("_disabled").join("ReShade64.dll").is_file());
        assert!(!detect_reshade(&bin).dll_enabled());

        assert_eq!(set_reshade_dll_enabled(&bin, true).unwrap().as_deref(), Some("ReShade64.dll"));
        assert!(detect_reshade(&bin).dll_enabled());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn visual_tweaks_persistence_and_isolated_cache_rules() {
        let root = std::env::temp_dir().join(format!("m6_vtweaks_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let def = load_visual_tweaks(&root);
        assert_eq!(def, VisualTweaks::default());
        assert!(!def.needs_isolated_cache());

        // Rain fix is Cache: NONE and never triggers isolated cache.
        let rain_only = VisualTweaks {
            rain_fix: true,
            ..Default::default()
        };
        assert!(!rain_only.needs_isolated_cache());

        // Any shader-mutating tweak triggers isolated cache sibling folder.
        let shader_on = VisualTweaks {
            vignette: true,
            ultrawide: true,
            ..Default::default()
        };
        assert!(shader_on.needs_isolated_cache());
        save_visual_tweaks(&root, &shader_on).unwrap();
        assert_eq!(load_visual_tweaks(&root), shader_on);

        let iso = isolated_cache_dir(Path::new(r"D:\Larp\cache"));
        assert_eq!(iso, PathBuf::from(r"D:\Larp\cache-visual-tweaks"));

        let _ = fs::remove_dir_all(&root);
    }
}
