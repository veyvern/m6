use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::profile::{migrate_profile, validate_profile, Profile, NAMES};

pub const MAX_PROFILE_BYTES: usize = 256 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LauncherConfig {
    pub active_profile: String,
    pub base_preset: usize,
    pub m6_exe: String,
    pub game_dir: String,
    pub data_dir: String,
    pub cache_dir: String,
    pub logs_dir: String,
}

fn non_empty_env(keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|k| {
        std::env::var(k)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    })
}

/// Reads the first non-empty trimmed line of `<larp_root>\game-dir.txt` (same format as `launch.ps1`).
pub fn read_game_dir_txt(larp_root: &Path) -> Option<PathBuf> {
    let text = fs::read_to_string(larp_root.join("game-dir.txt")).ok()?;
    let line = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with(';'))?;
    let clean = line.trim_matches('"');
    (!clean.is_empty()).then(|| PathBuf::from(clean))
}

/// Searches for a valid `Larp` root directory containing `bin\m6.exe` (or `m6.exe` directly)
/// relative to `seeds` (e.g. launcher exe directory, current working directory) and their ancestors.
pub fn discover_larp_root(seeds: &[PathBuf]) -> Option<(PathBuf, PathBuf)> {
    if let Some(env_exe) = non_empty_env(&["M6_EXE", "LARP_EXE"]) {
        let p = PathBuf::from(env_exe);
        if p.is_file() {
            let exe_dir = p.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
            let root = exe_dir
                .file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
                .then(|| exe_dir.parent().map(Path::to_path_buf))
                .flatten()
                .unwrap_or(exe_dir);
            return Some((root, p));
        }
    }

    for seed in seeds {
        // Case 1: launcher sits directly in `<Larp>\m6-launcher.exe`
        let bin_m6 = seed.join("bin").join("m6.exe");
        if bin_m6.is_file() {
            return Some((seed.clone(), bin_m6));
        }
        // Case 2: launcher sits beside a `Larp` folder (`<dir>\Larp\bin\m6.exe`)
        let sub_larp = seed.join("Larp").join("bin").join("m6.exe");
        if sub_larp.is_file() {
            return Some((seed.join("Larp"), sub_larp));
        }
        // Case 3: launcher sits inside `<Larp>\bin\m6-launcher.exe`
        let flat_m6 = seed.join("m6.exe");
        if flat_m6.is_file() {
            let root = seed
                .file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
                .then(|| seed.parent().map(Path::to_path_buf))
                .flatten()
                .unwrap_or_else(|| seed.clone());
            return Some((root, flat_m6));
        }
    }

    // Case 4: walk up ancestors (covers dev checkouts like `apps/m6-launcher/target/release`)
    for seed in seeds {
        for anc in seed.ancestors().skip(1).take(6) {
            let direct = anc.join("bin").join("m6.exe");
            if direct.is_file() {
                return Some((anc.to_path_buf(), direct));
            }
            let downloads = anc.join("downloads");
            if let Ok(entries) = fs::read_dir(&downloads) {
                let mut dirs: Vec<PathBuf> = entries
                    .flatten()
                    .filter(|e| e.file_type().is_ok_and(|ft| ft.is_dir()))
                    .map(|e| e.path())
                    .collect();
                dirs.sort();
                for sub in dirs {
                    let cand_root = sub.join("extracted").join("Larp");
                    let cand_exe = cand_root.join("bin").join("m6.exe");
                    if cand_exe.is_file() {
                        return Some((cand_root, cand_exe));
                    }
                }
            }
        }
    }

    // Case 5: runtime previously downloaded by M6 Launcher under `%LOCALAPPDATA%\m6-launcher\runtime`
    let downloaded_root = app_data_dir().join("runtime");
    let downloaded_exe = downloaded_root.join("bin").join("m6.exe");
    if downloaded_exe.is_file() {
        return Some((downloaded_root, downloaded_exe));
    }
    None
}

/// Locates a sibling source-built `target/release/m6.exe` dynamically without baked build paths.
pub fn find_sibling_release_m6(larp_root: &Path) -> Option<PathBuf> {
    for anc in larp_root.ancestors().take(6) {
        let direct = anc.join("target").join("release").join("m6.exe");
        if direct.is_file() {
            return Some(direct);
        }
        let repos = anc.join("repos");
        if let Ok(entries) = fs::read_dir(&repos) {
            for entry in entries.flatten() {
                let cand = entry
                    .path()
                    .join("target")
                    .join("release")
                    .join("m6.exe");
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

/// Re-derives `data_dir`, `cache_dir`, `logs_dir` (and fills `game_dir` from `game-dir.txt`
/// if unset or invalid) from a newly selected or downloaded `m6.exe`.
pub fn derive_paths_for_m6_exe(cfg: &mut LauncherConfig, m6_exe: &Path) {
    cfg.m6_exe = m6_exe.to_string_lossy().into_owned();
    let exe_dir = m6_exe
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let larp_root = exe_dir
        .file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
        .then(|| exe_dir.parent().map(Path::to_path_buf))
        .flatten()
        .unwrap_or(exe_dir);

    cfg.data_dir = larp_root.join("data").to_string_lossy().into_owned();
    cfg.cache_dir = larp_root.join("cache").to_string_lossy().into_owned();
    cfg.logs_dir = larp_root.join("logs").to_string_lossy().into_owned();

    let game_valid = !cfg.game_dir.trim().is_empty()
        && Path::new(&cfg.game_dir)
            .join("game_scarlett_master.exe")
            .is_file();
    if !game_valid {
        if let Some(g) = read_game_dir_txt(&larp_root) {
            cfg.game_dir = g.to_string_lossy().into_owned();
        }
    }
}

/// Auto-detects all runtime and game paths relative to `seeds` (`exe_dir`, `cwd`) and `game-dir.txt`.
pub fn detect_config_from(seeds: &[PathBuf]) -> LauncherConfig {
    let fallback_root = seeds
        .first()
        .cloned()
        .unwrap_or_else(|| PathBuf::from("."));
    let (larp_root, m6_exe) = discover_larp_root(seeds)
        .unwrap_or_else(|| (fallback_root.clone(), fallback_root.join("bin").join("m6.exe")));

    let game_dir = non_empty_env(&["M6_GAME_DIR", "LARP_GAME_DIR"])
        .or_else(|| {
            read_game_dir_txt(&larp_root).map(|p| p.to_string_lossy().into_owned())
        })
        .or_else(|| {
            let local_game = larp_root.join("game");
            local_game
                .join("game_scarlett_master.exe")
                .is_file()
                .then(|| local_game.to_string_lossy().into_owned())
        })
        .unwrap_or_default();

    let data_dir = non_empty_env(&["M6_DATA_DIR", "LARP_DATA_DIR"])
        .unwrap_or_else(|| larp_root.join("data").to_string_lossy().into_owned());
    let cache_dir = non_empty_env(&["M6_CACHE_DIR", "LARP_CACHE_DIR"])
        .unwrap_or_else(|| larp_root.join("cache").to_string_lossy().into_owned());
    let logs_dir = larp_root.join("logs").to_string_lossy().into_owned();

    LauncherConfig {
        active_profile: NAMES[0].into(),
        base_preset: 0,
        m6_exe: m6_exe.to_string_lossy().into_owned(),
        game_dir,
        data_dir,
        cache_dir,
        logs_dir,
    }
}

pub fn detect_config() -> LauncherConfig {
    let mut seeds = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            seeds.push(dir.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if !seeds.iter().any(|p| p == &cwd) {
            seeds.push(cwd);
        }
    }
    detect_config_from(&seeds)
}

impl Default for LauncherConfig {
    fn default() -> Self {
        detect_config()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct StoredCustomProfile {
    base_preset: usize,
    profile: Profile,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedProfile {
    pub name: String,
    pub base_preset: usize,
    pub profile: Profile,
}

pub fn app_data_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            return PathBuf::from(local).join("m6-launcher");
        }
    }
    std::env::temp_dir().join("m6-launcher")
}

fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write temp {}: {e}", tmp.display()));
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("commit {}: {e}", path.display()));
    }
    Ok(())
}

pub fn load_config(dir: &Path) -> LauncherConfig {
    let path = dir.join("launcher-config.json");
    let Ok(bytes) = fs::read(&path) else {
        return LauncherConfig::default();
    };
    if bytes.len() > MAX_PROFILE_BYTES {
        return LauncherConfig::default();
    }
    let mut cfg: LauncherConfig = serde_json::from_slice(&bytes).unwrap_or_default();
    let detected = detect_config();
    if cfg.m6_exe.trim().is_empty() {
        cfg.m6_exe = detected.m6_exe;
    }
    if cfg.game_dir.trim().is_empty() {
        cfg.game_dir = detected.game_dir;
    }
    if cfg.data_dir.trim().is_empty() {
        cfg.data_dir = detected.data_dir;
    }
    if cfg.cache_dir.trim().is_empty() {
        cfg.cache_dir = detected.cache_dir;
    }
    if cfg.logs_dir.trim().is_empty() {
        cfg.logs_dir = detected.logs_dir;
    }
    cfg
}

pub fn save_config(dir: &Path, cfg: &LauncherConfig) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(cfg).map_err(|e| format!("encode config: {e}"))?;
    if bytes.len() > MAX_PROFILE_BYTES {
        return Err("Config exceeds 256 KiB.".into());
    }
    atomic_write_bytes(&dir.join("launcher-config.json"), &bytes)
}

pub fn load_custom_profile(dir: &Path) -> Option<(usize, Profile)> {
    let path = dir.join("profiles").join("custom.json");
    let bytes = fs::read(&path).ok()?;
    if bytes.len() > MAX_PROFILE_BYTES {
        return None;
    }
    let mut stored: StoredCustomProfile = serde_json::from_slice(&bytes).ok()?;
    if stored.base_preset >= NAMES.len() {
        return None;
    }
    migrate_profile(stored.base_preset, &mut stored.profile);
    validate_profile(&stored.profile).ok()?;
    Some((stored.base_preset, stored.profile))
}

pub fn save_custom_profile(dir: &Path, base_preset: usize, profile: &Profile) -> Result<(), String> {
    if base_preset >= NAMES.len() {
        return Err("Invalid base preset index.".into());
    }
    validate_profile(profile).map_err(|e| e.to_string())?;
    let stored = StoredCustomProfile {
        base_preset,
        profile: profile.clone(),
    };
    let bytes = serde_json::to_vec_pretty(&stored).map_err(|e| format!("encode profile: {e}"))?;
    if bytes.len() > MAX_PROFILE_BYTES {
        return Err("Profile exceeds 256 KiB.".into());
    }
    atomic_write_bytes(&dir.join("profiles").join("custom.json"), &bytes)
}

fn named_profile_slug(name: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = false;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !slug.is_empty() {
            slug.push('-');
            last_dash = true;
        }
        if slug.len() >= 48 {
            break;
        }
    }
    slug.trim_matches('-').to_string()
}

pub fn load_named_profiles(dir: &Path) -> Vec<NamedProfile> {
    let root = dir.join("profiles").join("named");
    let Ok(entries) = fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        if bytes.len() > MAX_PROFILE_BYTES {
            continue;
        }
        let Ok(mut stored) = serde_json::from_slice::<NamedProfile>(&bytes) else {
            continue;
        };
        if stored.name.trim().is_empty() || stored.base_preset >= NAMES.len() {
            continue;
        }
        migrate_profile(stored.base_preset, &mut stored.profile);
        if validate_profile(&stored.profile).is_err() {
            continue;
        }
        out.push(stored);
    }
    out.sort_by_key(|a| a.name.to_ascii_lowercase());
    out
}

fn save_named_profile_inner(
    dir: &Path,
    name: &str,
    base_preset: usize,
    profile: &Profile,
    allow_overwrite: bool,
) -> Result<NamedProfile, String> {
    let clean: String = name.trim().chars().take(40).collect();
    if clean.is_empty() {
        return Err("Enter a preset name first.".into());
    }
    if clean.eq_ignore_ascii_case("Custom")
        || NAMES.iter().any(|n| n.eq_ignore_ascii_case(&clean))
    {
        return Err(format!("\"{clean}\" is reserved for a built-in preset."));
    }
    let slug = named_profile_slug(&clean);
    if slug.is_empty() {
        return Err("Preset name must include letters or digits.".into());
    }
    if base_preset >= NAMES.len() {
        return Err("Invalid base preset index.".into());
    }
    validate_profile(profile).map_err(|e| e.to_string())?;
    let path = dir.join("profiles").join("named").join(format!("{slug}.json"));
    if !allow_overwrite && path.is_file() {
        return Err(format!(
            "Preset \"{clean}\" already exists — click Update on it or pick a new name."
        ));
    }
    let stored = NamedProfile {
        name: clean,
        base_preset,
        profile: profile.clone(),
    };
    let bytes = serde_json::to_vec_pretty(&stored).map_err(|e| format!("encode preset: {e}"))?;
    if bytes.len() > MAX_PROFILE_BYTES {
        return Err("Preset exceeds 256 KiB.".into());
    }
    atomic_write_bytes(&path, &bytes)?;
    Ok(stored)
}

/// Creates a brand-new named preset, refusing to silently overwrite an existing preset or slug.
pub fn create_named_profile(
    dir: &Path,
    name: &str,
    base_preset: usize,
    profile: &Profile,
) -> Result<NamedProfile, String> {
    save_named_profile_inner(dir, name, base_preset, profile, false)
}

/// Creates or updates an existing named preset atomically.
pub fn save_named_profile(
    dir: &Path,
    name: &str,
    base_preset: usize,
    profile: &Profile,
) -> Result<NamedProfile, String> {
    save_named_profile_inner(dir, name, base_preset, profile, true)
}

pub fn delete_named_profile(dir: &Path, name: &str) -> Result<bool, String> {
    let slug = named_profile_slug(name);
    if slug.is_empty() {
        return Ok(false);
    }
    let path = dir.join("profiles").join("named").join(format!("{slug}.json"));
    if !path.is_file() {
        return Ok(false);
    }
    fs::remove_file(&path).map_err(|e| format!("delete {}: {e}", path.display()))?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::preset;

    #[test]
    fn config_and_custom_profile_persist_and_rollback_on_invalid() {
        let dir = std::env::temp_dir().join(format!("m6_profiles_io_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let cfg = LauncherConfig {
            active_profile: "Custom".into(),
            base_preset: 1,
            ..LauncherConfig::default()
        };
        save_config(&dir, &cfg).unwrap();
        assert_eq!(load_config(&dir), cfg);

        let mut p = preset(1);
        p.insert("draw_scale".into(), "80%".into());
        save_custom_profile(&dir, 1, &p).unwrap();
        assert_eq!(load_custom_profile(&dir), Some((1, p.clone())));

        // Invalid write must fail and leave previously persisted custom.json intact.
        let mut invalid = p.clone();
        invalid.insert("vrs_mode".into(), "4x4".into());
        assert!(save_custom_profile(&dir, 1, &invalid).is_err());
        assert_eq!(load_custom_profile(&dir), Some((1, p.clone())));

        let path = dir.join("profiles").join("custom.json");
        let mut legacy: StoredCustomProfile =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        legacy.profile.insert("language".into(), "en".into());
        fs::write(path, serde_json::to_vec(&legacy).unwrap()).unwrap();
        assert_eq!(load_custom_profile(&dir), Some((1, p)));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn portable_auto_detection_uses_sibling_m6_and_game_dir_txt() {
        let root = std::env::temp_dir().join(format!("m6_portable_detect_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let larp = root.join("Larp");
        let bin = larp.join("bin");
        let game = root.join("MyGamePayload");
        fs::create_dir_all(&bin).unwrap();
        fs::create_dir_all(&game).unwrap();
        fs::write(bin.join("m6.exe"), b"MZ").unwrap();
        fs::write(game.join("game_scarlett_master.exe"), b"MZ").unwrap();
        fs::write(
            larp.join("game-dir.txt"),
            format!("# comment\n{}\n", game.display()),
        )
        .unwrap();

        // Launcher sitting in Larp/ finds bin/m6.exe + game-dir.txt + data/cache/logs cleanly.
        let cfg = detect_config_from(std::slice::from_ref(&larp));
        assert_eq!(PathBuf::from(&cfg.m6_exe), bin.join("m6.exe"));
        assert_eq!(PathBuf::from(&cfg.game_dir), game);
        assert_eq!(PathBuf::from(&cfg.data_dir), larp.join("data"));
        assert_eq!(PathBuf::from(&cfg.cache_dir), larp.join("cache"));
        assert_eq!(PathBuf::from(&cfg.logs_dir), larp.join("logs"));

        // Launcher sitting inside Larp/bin/ resolves the same parent Larp root.
        let cfg_bin = detect_config_from(std::slice::from_ref(&bin));
        assert_eq!(PathBuf::from(&cfg_bin.m6_exe), bin.join("m6.exe"));
        assert_eq!(PathBuf::from(&cfg_bin.game_dir), game);
        assert_eq!(PathBuf::from(&cfg_bin.cache_dir), larp.join("cache"));

        // Empty folder without game-dir.txt yields empty game_dir (never a hardcoded drive path).
        let bare = root.join("Bare");
        fs::create_dir_all(&bare).unwrap();
        let cfg_bare = detect_config_from(std::slice::from_ref(&bare));
        assert!(cfg_bare.game_dir.is_empty());
        assert_eq!(PathBuf::from(&cfg_bare.m6_exe), bare.join("bin").join("m6.exe"));

        // Selecting a new m6.exe auto-derives data/cache/logs and reads game-dir.txt.
        let mut derived = cfg_bare;
        derive_paths_for_m6_exe(&mut derived, &bin.join("m6.exe"));
        assert_eq!(PathBuf::from(&derived.data_dir), larp.join("data"));
        assert_eq!(PathBuf::from(&derived.cache_dir), larp.join("cache"));
        assert_eq!(PathBuf::from(&derived.logs_dir), larp.join("logs"));
        assert_eq!(PathBuf::from(&derived.game_dir), game);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn named_presets_create_list_update_and_delete_atomically() {
        let root = std::env::temp_dir().join(format!("m6_named_presets_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);

        let mut p = preset(1);
        p.insert("resolution".into(), "2560x1440".into());
        p.insert("anisotropic_filtering".into(), "16".into());

        // Built-in / empty names are rejected cleanly.
        assert!(save_named_profile(&root, "", 1, &p).is_err());
        assert!(save_named_profile(&root, "Series S Canonical", 1, &p).is_err());
        assert!(save_named_profile(&root, "Custom", 1, &p).is_err());

        // Valid custom named preset persists and reloads.
        let saved = save_named_profile(&root, "1440p Sharp", 1, &p).unwrap();
        assert_eq!(saved.name, "1440p Sharp");
        let list = load_named_profiles(&root);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].profile["resolution"], "2560x1440");

        // Deleting removes it cleanly.
        assert!(delete_named_profile(&root, "1440p Sharp").unwrap());
        assert!(load_named_profiles(&root).is_empty());

        let _ = fs::remove_dir_all(&root);
    }
}
