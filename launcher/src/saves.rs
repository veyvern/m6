use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const MANIFEST_NAME: &str = "sha256-manifest.json";
const PLAYTHROUGHS_DIR: &str = "_playthroughs";

#[derive(Clone, Debug)]
pub struct SaveSetEntry {
    pub id: String,
    pub label: String,
    pub timestamp: String,
    pub path: PathBuf,
    pub file_count: usize,
    pub size_bytes: u64,
    pub verified: bool,
}

#[derive(Clone, Debug)]
pub struct SaveSlot {
    pub id: String,
    pub display_name: String,
    pub path: PathBuf,
    pub modified_unix: u64,
    pub modified_label: String,
    pub size_bytes: u64,
    pub file_count: usize,
}

#[derive(Clone, Debug)]
pub struct BackupEntry {
    pub timestamp: String,
    pub path: PathBuf,
    pub file_count: usize,
    pub size_bytes: u64,
    pub verified: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct BackupManifest {
    slot_id: String,
    timestamp: String,
    files: BTreeMap<String, String>,
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02X}");
    }
    Ok(hex)
}

fn unix_secs(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

// Civil calendar conversion (Howard Hinnant algorithm) — zero extra chrono crate needed.
pub fn format_utc_timestamp(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let h = rem / 3600;
    let m = (rem % 3600) / 60;
    let s = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if mo <= 2 { y + 1 } else { y };
    format!("{yr:04}{mo:02}{d:02}-{h:02}{m:02}{s:02}")
}

pub fn format_human_time(secs: u64) -> String {
    if secs == 0 {
        return "Unknown".into();
    }
    let ts = format_utc_timestamp(secs);
    // YYYYMMDD-HHMMSS -> YYYY-MM-DD  HH:MM UTC
    format!("{}-{}-{}  {}:{} UTC", &ts[0..4], &ts[4..6], &ts[6..8], &ts[9..11], &ts[11..13])
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn collect_files(root: &Path, cur: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(cur).map_err(|e| format!("read_dir {}: {e}", cur.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            collect_files(root, &p, out)?;
        } else if ft.is_file() {
            if let Ok(rel) = p.strip_prefix(root) {
                out.push(rel.to_path_buf());
            }
        }
    }
    Ok(())
}

fn summarize_dir(dir: &Path) -> (usize, u64, u64) {
    let mut files = Vec::new();
    let _ = collect_files(dir, dir, &mut files);
    let mut total = 0u64;
    let mut latest = dir
        .metadata()
        .and_then(|m| m.modified())
        .map(unix_secs)
        .unwrap_or(0);
    for rel in &files {
        if let Ok(meta) = dir.join(rel).metadata() {
            total += meta.len();
            if let Ok(m) = meta.modified() {
                latest = latest.max(unix_secs(m));
            }
        }
    }
    (files.len(), total, latest)
}

fn is_slot_container(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    let mut has_files = false;
    let mut has_version_dir = false;
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_file() {
            has_files = true;
        } else if ft.is_dir() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('v') && name[1..].chars().all(|c| c.is_ascii_digit()) {
                has_version_dir = true;
            }
        }
    }
    has_files || has_version_dir
}

fn scan_containers_rec(cur: &Path, depth: usize, out: &mut Vec<SaveSlot>) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = fs::read_dir(cur) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if !entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            continue;
        }
        if is_slot_container(&p) {
            let id = entry.file_name().to_string_lossy().to_string();
            let display_name = id.split('~').next().unwrap_or(&id).to_string();
            let (file_count, size_bytes, modified_unix) = summarize_dir(&p);
            out.push(SaveSlot {
                id,
                display_name,
                path: p,
                modified_unix,
                modified_label: format_human_time(modified_unix),
                size_bytes,
                file_count,
            });
        } else {
            scan_containers_rec(&p, depth + 1, out);
        }
    }
}

pub fn scan_slots(saves_root: &Path) -> Vec<SaveSlot> {
    if !saves_root.is_dir() {
        return Vec::new();
    }
    let mut slots = Vec::new();
    scan_containers_rec(saves_root, 0, &mut slots);
    slots.sort_by(|a, b| {
        b.modified_unix
            .cmp(&a.modified_unix)
            .then_with(|| a.display_name.cmp(&b.display_name))
    });
    slots
}

pub fn list_backups(backups_root: &Path, slot_id: &str) -> Vec<BackupEntry> {
    let slot_dir = backups_root.join(slot_id);
    let Ok(entries) = fs::read_dir(&slot_dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            continue;
        }
        let timestamp = entry.file_name().to_string_lossy().to_string();
        let (raw_count, size_bytes, _) = summarize_dir(&p);
        let manifest_path = p.join(MANIFEST_NAME);
        let verified = manifest_path.is_file();
        let file_count = raw_count.saturating_sub(usize::from(verified));
        out.push(BackupEntry {
            timestamp,
            path: p,
            file_count,
            size_bytes,
            verified,
        });
    }
    out.sort_by(|a, b| b.timestamp.cmp(&a.timestamp));
    out
}

pub fn backup_slot(
    slot: &SaveSlot,
    backups_root: &Path,
    tag: Option<&str>,
) -> Result<BackupEntry, String> {
    if !slot.path.is_dir() {
        return Err(format!("Save slot missing: {}", slot.path.display()));
    }
    let now = unix_secs(SystemTime::now());
    let base_ts = match tag {
        Some(t) if !t.is_empty() => format!("{}-{t}", format_utc_timestamp(now)),
        _ => format_utc_timestamp(now),
    };
    let slot_backup_root = backups_root.join(&slot.id);
    fs::create_dir_all(&slot_backup_root)
        .map_err(|e| format!("create backup dir {}: {e}", slot_backup_root.display()))?;

    let mut ts = base_ts.clone();
    let mut suffix = 1u32;
    while slot_backup_root.join(&ts).exists() {
        ts = format!("{base_ts}-{suffix}");
        suffix += 1;
    }
    let dest = slot_backup_root.join(&ts);
    fs::create_dir_all(&dest).map_err(|e| format!("create {}: {e}", dest.display()))?;

    let mut rels = Vec::new();
    collect_files(&slot.path, &slot.path, &mut rels)?;
    rels.sort();

    let mut manifest_files = BTreeMap::new();
    let mut total_bytes = 0u64;
    for rel in &rels {
        let src = slot.path.join(rel);
        let dst = dest.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let copied = fs::copy(&src, &dst)
            .map_err(|e| format!("copy {} -> {}: {e}", src.display(), dst.display()))?;
        total_bytes += copied;
        let hash = sha256_file(&dst)?;
        let key = rel.to_string_lossy().replace('\\', "/");
        manifest_files.insert(key, hash);
    }

    let manifest = BackupManifest {
        slot_id: slot.id.clone(),
        timestamp: ts.clone(),
        files: manifest_files,
    };
    let bytes =
        serde_json::to_vec_pretty(&manifest).map_err(|e| format!("encode manifest: {e}"))?;
    let manifest_path = dest.join(MANIFEST_NAME);
    let tmp = dest.join(format!("{MANIFEST_NAME}.tmp"));
    let mut f = File::create(&tmp).map_err(|e| format!("create manifest: {e}"))?;
    f.write_all(&bytes)
        .and_then(|_| f.sync_all())
        .map_err(|e| format!("write manifest: {e}"))?;
    drop(f);
    fs::rename(&tmp, &manifest_path).map_err(|e| format!("commit manifest: {e}"))?;

    Ok(BackupEntry {
        timestamp: ts,
        path: dest,
        file_count: rels.len(),
        size_bytes: total_bytes,
        verified: true,
    })
}

pub fn verify_backup(backup_dir: &Path) -> Result<usize, String> {
    let manifest_path = backup_dir.join(MANIFEST_NAME);
    let bytes =
        fs::read(&manifest_path).map_err(|e| format!("missing manifest {}: {e}", manifest_path.display()))?;
    let manifest: BackupManifest =
        serde_json::from_slice(&bytes).map_err(|e| format!("corrupt manifest: {e}"))?;
    for (rel, expected_sha) in &manifest.files {
        if rel.contains("..") || Path::new(rel).is_absolute() {
            return Err(format!("unsafe manifest path: {rel}"));
        }
        let target = backup_dir.join(rel);
        let actual = sha256_file(&target)?;
        if actual != *expected_sha {
            return Err(format!("SHA-256 mismatch on {rel}"));
        }
    }
    Ok(manifest.files.len())
}

pub fn restore_slot(
    slot: &SaveSlot,
    backup_dir: &Path,
    backups_root: &Path,
) -> Result<BackupEntry, String> {
    // 1. Verify backup SHA-256 manifest before touching anything.
    verify_backup(backup_dir)?;

    // 2. Always take an automatic timestamped pre-restore safety backup first.
    let safety = backup_slot(slot, backups_root, Some("pre-restore"))?;

    // 3. Copy verified files back into the slot directory.
    let manifest_bytes = fs::read(backup_dir.join(MANIFEST_NAME))
        .map_err(|e| format!("read manifest: {e}"))?;
    let manifest: BackupManifest =
        serde_json::from_slice(&manifest_bytes).map_err(|e| format!("parse manifest: {e}"))?;
    for rel in manifest.files.keys() {
        let src = backup_dir.join(rel);
        let dst = slot.path.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        fs::copy(&src, &dst)
            .map_err(|e| format!("restore {} -> {}: {e}", src.display(), dst.display()))?;
    }
    Ok(safety)
}

fn is_settings_container(name: &str) -> bool {
    name.to_ascii_lowercase()
        .starts_with("settingsprofilesettings")
}

/// Returns `true` if `slots` contains at least one story/player save container
/// (anything other than `SettingsProfileSettings`).
pub fn has_active_story_saves(slots: &[SaveSlot]) -> bool {
    slots.iter().any(|s| !is_settings_container(&s.id))
}

fn sanitize_label_slug(label: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = false;
    for ch in label.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash && !slug.is_empty() {
            slug.push('-');
            last_dash = true;
        }
        if slug.len() >= 32 {
            break;
        }
    }
    let slug = slug.trim_matches('-').to_string();
    if slug.is_empty() {
        "playthrough".into()
    } else {
        slug
    }
}

fn archive_full_saves(
    saves_root: &Path,
    backups_root: &Path,
    label: &str,
) -> Result<SaveSetEntry, String> {
    if !saves_root.is_dir() {
        return Err(format!("Saves folder missing: {}", saves_root.display()));
    }
    let mut rels = Vec::new();
    collect_files(saves_root, saves_root, &mut rels)?;
    if rels.is_empty() {
        return Err("No active save files to archive.".into());
    }
    rels.sort();

    let clean_label = {
        let trimmed = label.trim();
        if trimmed.is_empty() {
            "Playthrough".to_string()
        } else {
            trimmed.chars().take(48).collect()
        }
    };
    let now = unix_secs(SystemTime::now());
    let ts_human = format_human_time(now);
    let base_id = format!(
        "{}-{}",
        format_utc_timestamp(now),
        sanitize_label_slug(&clean_label)
    );
    let sets_root = backups_root.join(PLAYTHROUGHS_DIR);
    fs::create_dir_all(&sets_root)
        .map_err(|e| format!("create playthrough archive dir {}: {e}", sets_root.display()))?;

    let mut id = base_id.clone();
    let mut suffix = 1u32;
    while sets_root.join(&id).exists() {
        id = format!("{base_id}-{suffix}");
        suffix += 1;
    }
    let dest = sets_root.join(&id);
    fs::create_dir_all(&dest).map_err(|e| format!("create {}: {e}", dest.display()))?;

    let mut manifest_files = BTreeMap::new();
    let mut total_bytes = 0u64;
    for rel in &rels {
        let src = saves_root.join(rel);
        let dst = dest.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let copied = fs::copy(&src, &dst)
            .map_err(|e| format!("copy {} -> {}: {e}", src.display(), dst.display()))?;
        total_bytes += copied;
        let hash = sha256_file(&dst)?;
        let key = rel.to_string_lossy().replace('\\', "/");
        manifest_files.insert(key, hash);
    }

    let manifest = BackupManifest {
        slot_id: clean_label.clone(),
        timestamp: ts_human.clone(),
        files: manifest_files,
    };
    let bytes =
        serde_json::to_vec_pretty(&manifest).map_err(|e| format!("encode manifest: {e}"))?;
    let manifest_path = dest.join(MANIFEST_NAME);
    let tmp = dest.join(format!("{MANIFEST_NAME}.tmp"));
    let mut f = File::create(&tmp).map_err(|e| format!("create manifest: {e}"))?;
    f.write_all(&bytes)
        .and_then(|_| f.sync_all())
        .map_err(|e| format!("write manifest: {e}"))?;
    drop(f);
    fs::rename(&tmp, &manifest_path).map_err(|e| format!("commit manifest: {e}"))?;

    // Verify every written file BEFORE returning success so callers never clear live saves on bad I/O.
    verify_backup(&dest)?;

    Ok(SaveSetEntry {
        id,
        label: clean_label,
        timestamp: ts_human,
        path: dest,
        file_count: rels.len(),
        size_bytes: total_bytes,
        verified: true,
    })
}

/// Lists all archived full playthrough sets in `backups_root/_playthroughs/`, newest first.
pub fn list_playthroughs(backups_root: &Path) -> Vec<SaveSetEntry> {
    let sets_root = backups_root.join(PLAYTHROUGHS_DIR);
    let Ok(entries) = fs::read_dir(&sets_root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            continue;
        }
        let id = entry.file_name().to_string_lossy().to_string();
        let (raw_count, size_bytes, _) = summarize_dir(&p);
        let manifest_path = p.join(MANIFEST_NAME);
        let manifest = fs::read(&manifest_path)
            .ok()
            .and_then(|b| serde_json::from_slice::<BackupManifest>(&b).ok());
        let verified = manifest.is_some();
        let file_count = raw_count.saturating_sub(usize::from(verified));
        let (label, timestamp) = match manifest {
            Some(m) => (m.slot_id, m.timestamp),
            None => (id.clone(), id.clone()),
        };
        out.push(SaveSetEntry {
            id,
            label,
            timestamp,
            path: p,
            file_count,
            size_bytes,
            verified,
        });
    }
    out.sort_by(|a, b| b.id.cmp(&a.id));
    out
}

/// Archives the current live saves with full SHA-256 verification, then clears active story/player
/// save containers so the next launch starts a brand-new playthrough from the beginning.
/// When `keep_game_settings` is `true`, `SettingsProfileSettings*` containers are preserved.
pub fn start_fresh_save(
    saves_root: &Path,
    backups_root: &Path,
    label: &str,
    keep_game_settings: bool,
) -> Result<SaveSetEntry, String> {
    let slots = scan_slots(saves_root);
    if !has_active_story_saves(&slots) {
        return Err("No active story saves found — already ready for a fresh playthrough.".into());
    }

    // 1. Archive & SHA-256 verify ALL live save files BEFORE modifying anything in saves_root.
    let archived = archive_full_saves(saves_root, backups_root, label)?;

    // 2. Clear live containers (preserving SettingsProfileSettings when requested).
    for slot in &slots {
        if keep_game_settings && is_settings_container(&slot.id) {
            continue;
        }
        if slot.path.is_dir() {
            fs::remove_dir_all(&slot.path)
                .map_err(|e| format!("clear {}: {e}", slot.path.display()))?;
        }
    }

    Ok(archived)
}

/// Restores an archived playthrough set back into `saves_root`.
/// Verifies SHA-256 first, automatically archives any live saves (`pre-switch`) before clearing,
/// and copies every verified file back into `saves_root`.
pub fn restore_playthrough(
    saves_root: &Path,
    archive_dir: &Path,
    backups_root: &Path,
) -> Result<Option<SaveSetEntry>, String> {
    // 1. Verify archive integrity before touching live saves.
    verify_backup(archive_dir)?;

    // 2. Automatically archive any existing live saves before switching.
    let existing_slots = scan_slots(saves_root);
    let safety = if !existing_slots.is_empty() {
        Some(archive_full_saves(saves_root, backups_root, "pre-switch")?)
    } else {
        None
    };

    // 3. Clear current live slot containers so stale story files never mix across playthroughs.
    for slot in &existing_slots {
        if slot.path.is_dir() {
            fs::remove_dir_all(&slot.path)
                .map_err(|e| format!("clear {}: {e}", slot.path.display()))?;
        }
    }

    // 4. Copy verified archive files back into saves_root.
    let manifest_bytes = fs::read(archive_dir.join(MANIFEST_NAME))
        .map_err(|e| format!("read manifest: {e}"))?;
    let manifest: BackupManifest =
        serde_json::from_slice(&manifest_bytes).map_err(|e| format!("parse manifest: {e}"))?;
    fs::create_dir_all(saves_root)
        .map_err(|e| format!("create {}: {e}", saves_root.display()))?;
    for rel in manifest.files.keys() {
        if rel.contains("..") || Path::new(rel).is_absolute() {
            return Err(format!("unsafe manifest path: {rel}"));
        }
        let src = archive_dir.join(rel);
        let dst = saves_root.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        fs::copy(&src, &dst)
            .map_err(|e| format!("restore {} -> {}: {e}", src.display(), dst.display()))?;
    }

    Ok(safety)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backup_verify_and_restore_with_pre_restore_safety_backup() {
        let root = std::env::temp_dir().join(format!("m6_saves_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let live_slot_dir = root
            .join("saves")
            .join("0009000000000001")
            .join("00000000-0000-0000-0000-00007952987a")
            .join("SARC0015~f3ad35e1a05a7da0");
        let v1 = live_slot_dir.join("v601");
        fs::create_dir_all(&v1).unwrap();
        fs::write(v1.join("0"), b"original-save-payload").unwrap();
        fs::write(v1.join("manifest"), b"v601-manifest").unwrap();

        let backups_root = root.join("save-backups");
        let slots = scan_slots(&root.join("saves"));
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].display_name, "SARC0015");
        assert_eq!(slots[0].file_count, 2);

        // Backup original
        let b1 = backup_slot(&slots[0], &backups_root, None).unwrap();
        assert_eq!(b1.file_count, 2);
        assert_eq!(verify_backup(&b1.path), Ok(2));

        // Simulate newer live save progress
        fs::write(v1.join("0"), b"newer-progress-payload").unwrap();

        // Restore b1 -> must create automatic pre-restore safety backup of newer progress
        let safety = restore_slot(&slots[0], &b1.path, &backups_root).unwrap();
        assert!(safety.timestamp.contains("pre-restore"));
        assert_eq!(fs::read(v1.join("0")).unwrap(), b"original-save-payload");
        assert_eq!(
            fs::read(safety.path.join("v601").join("0")).unwrap(),
            b"newer-progress-payload"
        );
        assert_eq!(verify_backup(&safety.path), Ok(2));

        // Tampered backup must be rejected before touching live save
        fs::write(b1.path.join("v601").join("0"), b"corrupted").unwrap();
        assert!(restore_slot(&slots[0], &b1.path, &backups_root).is_err());
        assert_eq!(fs::read(v1.join("0")).unwrap(), b"original-save-payload");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn start_fresh_save_archives_preserves_settings_and_switches_back() {
        let root = std::env::temp_dir().join(format!("m6_new_save_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let scid = root
            .join("saves")
            .join("0009000000000001")
            .join("00000000-0000-0000-0000-00007952987a");
        let player = scid.join("Player~333dc56ddffd8ea0").join("v335");
        let story = scid.join("SARC0015~f3ad35e1a05a7da0").join("v628");
        let settings = scid
            .join("SettingsProfileSettings~0b4e25fca06268d0")
            .join("v1");
        fs::create_dir_all(&player).unwrap();
        fs::create_dir_all(&story).unwrap();
        fs::create_dir_all(&settings).unwrap();
        fs::write(player.join("0"), b"player-run-1").unwrap();
        fs::write(story.join("0"), b"story-run-1").unwrap();
        fs::write(settings.join("0"), b"settings-keep").unwrap();

        let saves_root = root.join("saves");
        let backups_root = root.join("save-backups");

        // 1. Start fresh while keeping in-game settings.
        let archived =
            start_fresh_save(&saves_root, &backups_root, "Playthrough 1", true).unwrap();
        assert!(archived.verified);
        assert_eq!(archived.label, "Playthrough 1");
        assert_eq!(archived.file_count, 3);
        assert!(!scid.join("Player~333dc56ddffd8ea0").exists());
        assert!(!scid.join("SARC0015~f3ad35e1a05a7da0").exists());
        assert!(settings.join("0").is_file(), "in-game settings preserved");
        assert!(!has_active_story_saves(&scan_slots(&saves_root)));
        assert!(
            start_fresh_save(&saves_root, &backups_root, "Duplicate", true).is_err(),
            "refuses when already fresh"
        );

        // 2. Simulate new playthrough files created by game.
        let new_story = scid.join("SARC0001~aaaa1111bbbb2222").join("v1");
        fs::create_dir_all(&new_story).unwrap();
        fs::write(new_story.join("0"), b"fresh-run-2").unwrap();

        // 3. Switch back to Playthrough 1 -> auto-archives fresh run as pre-switch and restores run 1.
        let sets = list_playthroughs(&backups_root);
        assert_eq!(sets.len(), 1);
        let safety = restore_playthrough(&saves_root, &sets[0].path, &backups_root)
            .unwrap()
            .expect("pre-switch safety archive");
        assert!(safety.verified);
        assert_eq!(fs::read(story.join("0")).unwrap(), b"story-run-1");
        assert_eq!(fs::read(player.join("0")).unwrap(), b"player-run-1");
        assert!(!scid.join("SARC0001~aaaa1111bbbb2222").exists());
        assert_eq!(list_playthroughs(&backups_root).len(), 2);

        let _ = fs::remove_dir_all(&root);
    }
}
