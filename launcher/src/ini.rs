use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use crate::profile::{is_ini_key, validate_profile, Profile};

pub fn merge_ini_with_rain_fix(
    existing: &str,
    profile: &Profile,
    rain_fix: bool,
) -> Result<String, String> {
    validate_profile(profile).map_err(|e| e.to_string())?;

    let mut desired: BTreeMap<&str, &str> = profile
        .iter()
        .filter(|(k, _)| is_ini_key(k))
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    desired.insert("rain_fix", if rain_fix { "on" } else { "off" });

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

    let mut seen = BTreeSet::new();
    let mut picture_section_end: Option<usize> = None;
    let mut in_picture = false;

    for (idx, line) in lines.iter_mut().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if in_picture {
                picture_section_end = Some(idx);
                in_picture = false;
            }
            if trimmed.eq_ignore_ascii_case("[picture]") {
                in_picture = true;
            }
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with(';') || trimmed.starts_with('#') {
            continue;
        }
        if let Some((raw_k, raw_v)) = line.split_once('=') {
            let key = raw_k.trim();
            if let Some(&want) = desired.get(key) {
                seen.insert(key.to_string());
                let current = raw_v.trim();
                if current != want {
                    *line = format!("{key} = {want}");
                }
            }
        }
    }
    if in_picture {
        picture_section_end = Some(lines.len());
    }

    let to_append: Vec<String> = desired
        .iter()
        .filter(|(&k, &v)| {
            if seen.contains(k) || v == "default" {
                return false;
            }
            // Omit untouched opt-in keys when off so Series S Canonical stays bit-exact.
            if matches!(
                k,
                "ray_reconstruction" | "frame_warp" | "rain_fix" | "fg_fps_cap"
            ) && v == "off"
            {
                return false;
            }
            true
        })
        .map(|(&k, &v)| format!("{k} = {v}"))
        .collect();

    if !to_append.is_empty() {
        match picture_section_end {
            Some(pos) => {
                let mut insert_at = pos;
                while insert_at > 0 && lines[insert_at - 1].trim().is_empty() {
                    insert_at -= 1;
                }
                for (offset, entry) in to_append.into_iter().enumerate() {
                    lines.insert(insert_at + offset, entry);
                }
            }
            None => {
                if !lines.is_empty() && !lines.last().unwrap().trim().is_empty() {
                    lines.push(String::new());
                }
                lines.push("[picture]".into());
                lines.extend(to_append);
            }
        }
    }

    let mut out = lines.join(newline);
    if !out.is_empty() && (had_trailing_nl || existing.is_empty()) {
        out.push_str(newline);
    }
    Ok(out)
}

#[cfg(test)]
pub fn write_ini_atomic(path: &Path, profile: &Profile) -> Result<(), String> {
    write_ini_atomic_with_rain_fix(path, profile, false)
}

pub fn write_ini_atomic_with_rain_fix(
    path: &Path,
    profile: &Profile,
    rain_fix: bool,
) -> Result<(), String> {
    let existing = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(format!("read settings.ini: {e}")),
    };
    let merged = merge_ini_with_rain_fix(&existing, profile, rain_fix)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create settings dir: {e}"))?;
    }
    let tmp = path.with_extension(format!("ini.tmp.{}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(merged.as_bytes())?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write temp settings.ini: {e}"));
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("rename settings.ini: {e}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{preset, PENDING};

    #[test]
    fn ini_roundtrip_writes_live_sprint_46c_keys_and_omits_untouched_defaults() {
        let dir = std::env::temp_dir().join(format!("m6_ini_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ini_path = dir.join("settings.ini");

        let seed = "; Header comment\r\n\r\n[picture]\r\n; Keep me\r\nresolution = 1920x1080\r\nframe_generation = off\r\ncustom_unknown_key = keep_exact\r\n\r\n[untested]\r\nwater_quality = default\r\n";
        fs::write(&ini_path, seed).unwrap();

        // Series S Canonical default: ray_reconstruction, frame_warp, rain_fix are all omitted.
        let canonical = preset(0);
        write_ini_atomic_with_rain_fix(&ini_path, &canonical, false).unwrap();
        let clean = fs::read_to_string(&ini_path).unwrap();
        assert!(!clean.contains("ray_reconstruction ="));
        assert!(!clean.contains("frame_warp ="));
        assert!(!clean.contains("rain_fix ="));

        // Opting in writes all 3 Sprint 46C keys + HDR10 + Sprint 46B keys cleanly.
        let mut p = preset(0);
        p.insert("ray_reconstruction".into(), "on".into());
        p.insert("frame_warp".into(), "on".into());
        p.insert("hdr".into(), "on".into());
        p.insert("hdr_peak_nits".into(), "800".into());
        p.insert("hdr_paper_white".into(), "200".into());
        p.insert("hdr_black_floor".into(), "0.002".into());
        p.insert("draw_scale".into(), "80%".into());
        p.insert("anisotropic_filtering".into(), "16".into());

        write_ini_atomic_with_rain_fix(&ini_path, &p, true).unwrap();
        let out = fs::read_to_string(&ini_path).unwrap();

        assert!(out.contains("; Header comment\r\n"));
        assert!(out.contains("; Keep me\r\n"));
        assert!(out.contains("custom_unknown_key = keep_exact\r\n"));
        assert!(out.contains("[untested]\r\nwater_quality = default\r\n"));
        assert!(out.contains("ray_reconstruction = on\r\n"));
        assert!(out.contains("frame_warp = on\r\n"));
        assert!(out.contains("rain_fix = on\r\n"));
        assert!(out.contains("hdr = on\r\n"));
        assert!(out.contains("hdr_peak_nits = 800\r\n"));
        assert!(out.contains("hdr_paper_white = 200\r\n"));
        assert!(out.contains("hdr_black_floor = 0.002\r\n"));
        assert!(out.contains("draw_scale = 80%\r\n"));
        assert!(out.contains("anisotropic_filtering = 16\r\n"));
        // Untouched "default" Sprint 46B keys omitted when absent:
        assert!(!out.contains("crowd_density ="));
        assert!(!out.contains("vrs_mode ="));
        assert!(!out.contains("dlss_preset ="));
        assert!(PENDING.is_empty());
        // CLI/env keys NEVER written:
        assert!(!out.contains("stream_budget ="));
        assert!(!out.contains("M6_KEPT_MIPS_MB ="));

        // Turning rain_fix back off updates existing key in place.
        write_ini_atomic_with_rain_fix(&ini_path, &canonical, false).unwrap();
        let reverted = fs::read_to_string(&ini_path).unwrap();
        assert!(reverted.contains("ray_reconstruction = off\r\n"));
        assert!(reverted.contains("frame_warp = off\r\n"));
        assert!(reverted.contains("rain_fix = off\r\n"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ini_rejects_invalid_profile_without_touching_disk() {
        let dir = std::env::temp_dir().join(format!("m6_ini_reject_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ini_path = dir.join("settings.ini");
        fs::write(&ini_path, "[picture]\nresolution = 1920x1080\n").unwrap();

        let mut bad = preset(0);
        bad.insert("anisotropic_filtering".into(), "16x".into()); // invalid: must be "16"
        assert!(write_ini_atomic(&ini_path, &bad).is_err());
        assert_eq!(
            fs::read_to_string(&ini_path).unwrap(),
            "[picture]\nresolution = 1920x1080\n"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
