//! Opt-in `m6.exe` release downloader from `github.com/veyvern/m6` Releases.
//!
//! Supports both standalone `m6.exe` assets and `M6-*.zip` release bundles.
//! Strictly pins downloads to GitHub HTTPS hosts, verifies PE (`MZ`) header and
//! optional SHA-256 checksum assets, backs up any existing `m6.exe` before atomic
//! replacement, and runs on a background thread so the UI never freezes.
//! Never touches saves, game files, or shader/pipeline caches.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;

use crate::saves::{format_utc_timestamp, sha256_file};
use crate::shortcuts::ps_single_quote;

pub const REPO_DISPLAY: &str = "github.com/veyvern/m6";
pub const RELEASES_API_URL: &str = "https://api.github.com/repos/veyvern/m6/releases/latest";

const ALLOWED_HOSTS: [&str; 5] = [
    "api.github.com",
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "github-releases.githubusercontent.com",
];

#[derive(Clone, Debug, Deserialize)]
pub struct ReleaseAsset {
    pub name: String,
    pub browser_download_url: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ReleaseInfo {
    pub tag_name: String,
    #[serde(default)]
    pub assets: Vec<ReleaseAsset>,
}

#[derive(Clone, Debug)]
pub struct DownloadReceipt {
    pub tag_name: String,
    pub asset_name: String,
    pub installed_exe: PathBuf,
    pub sha256: String,
    pub checksum_verified: bool,
    pub backup_path: Option<PathBuf>,
}

pub struct DownloadJob {
    rx: Receiver<Result<DownloadReceipt, String>>,
    started_at: f64,
}

impl DownloadJob {
    pub fn started_at(&self) -> f64 {
        self.started_at
    }

    pub fn poll(&self) -> Option<Result<DownloadReceipt, String>> {
        match self.rx.try_recv() {
            Ok(res) => Some(res),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                Some(Err("Download worker stopped unexpectedly.".into()))
            }
        }
    }
}

/// Strictly validates that `url` uses HTTPS and points to an allowlisted GitHub host.
pub fn is_allowed_github_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let host = rest
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if host.is_empty() || host.contains('@') || host.contains(':') {
        return false;
    }
    ALLOWED_HOSTS.iter().any(|allowed| host == *allowed)
}

/// Parses a GitHub `/releases/latest` JSON payload.
pub fn parse_release_json(json: &str) -> Result<ReleaseInfo, String> {
    if json.trim().is_empty() {
        return Err(format!(
            "Empty response from {REPO_DISPLAY} — select m6.exe manually with Browse…."
        ));
    }
    let info: ReleaseInfo =
        serde_json::from_str(json).map_err(|e| format!("parse GitHub release JSON: {e}"))?;
    if info.tag_name.trim().is_empty() {
        return Err("GitHub release metadata missing tag_name.".into());
    }
    Ok(info)
}

/// Maps raw PowerShell / HTTP errors from GitHub release queries into concise user-facing text.
pub fn classify_github_fetch_error(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("404")
        || lower.contains("not found")
        || lower.contains("401")
        || lower.contains("403")
        || lower.contains("unauthorized")
        || lower.contains("forbidden")
    {
        format!(
            "No public release found on {REPO_DISPLAY} yet (repository may be private) — select m6.exe manually with Browse…."
        )
    } else if lower.contains("could not be resolved")
        || lower.contains("timed out")
        || lower.contains("timeout")
        || lower.contains("unable to connect")
    {
        format!(
            "Could not reach {REPO_DISPLAY} (check network) — select m6.exe manually with Browse…."
        )
    } else {
        let first_line = raw
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("request failed");
        format!("GitHub request failed: {first_line}")
    }
}

/// Picks the best `m6.exe` (standalone) or `M6-*.zip` bundle asset, always ignoring
/// launcher/setup binaries such as `M6-Launcher-Setup.exe` or `m6-launcher.exe`.
pub fn pick_m6_asset(release: &ReleaseInfo) -> Option<&ReleaseAsset> {
    let valid_url = |a: &&ReleaseAsset| is_allowed_github_url(&a.browser_download_url);
    let not_launcher = |name: &str| {
        !name.contains("launcher") && !name.contains("setup") && !name.contains("installer")
    };

    // 1. Exact `m6.exe`
    if let Some(a) = release
        .assets
        .iter()
        .filter(valid_url)
        .find(|a| a.name.eq_ignore_ascii_case("m6.exe"))
    {
        return Some(a);
    }
    // 2. Standalone `*m6*.exe` (excluding launcher/setup)
    if let Some(a) = release.assets.iter().filter(valid_url).find(|a| {
        let lower = a.name.to_ascii_lowercase();
        lower.ends_with(".exe") && lower.contains("m6") && not_launcher(&lower)
    }) {
        return Some(a);
    }
    // 3. Bundled `*m6*.zip` (excluding launcher)
    release.assets.iter().filter(valid_url).find(|a| {
        let lower = a.name.to_ascii_lowercase();
        lower.ends_with(".zip") && lower.contains("m6") && not_launcher(&lower)
    })
}

/// Picks an optional SHA-256 checksum asset (`<asset>.sha256`, `m6.exe.sha256`, `SHA256SUMS.txt`).
pub fn pick_checksum_asset<'a>(
    release: &'a ReleaseInfo,
    target_asset_name: &str,
) -> Option<&'a ReleaseAsset> {
    let target_lower = target_asset_name.to_ascii_lowercase();
    let exact = format!("{target_lower}.sha256");
    let valid_url = |a: &&ReleaseAsset| is_allowed_github_url(&a.browser_download_url);
    release
        .assets
        .iter()
        .filter(valid_url)
        .find(|a| a.name.to_ascii_lowercase() == exact)
        .or_else(|| {
            release.assets.iter().filter(valid_url).find(|a| {
                let lower = a.name.to_ascii_lowercase();
                lower == "sha256sums.txt"
                    || lower == "sha256sums"
                    || lower == "checksums.txt"
                    || lower == "m6.exe.sha256"
            })
        })
}

fn is_hex_64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Extracts an expected 64-hex SHA-256 digest for `asset_name` from a bare checksum file or
/// multi-line `sha256sum` listing (`<hash>  m6.exe` / `<hash> *m6.exe`).
pub fn parse_expected_sha256(text: &str, asset_name: &str) -> Option<String> {
    let target_lower = asset_name.to_ascii_lowercase();
    let mut bare_candidate: Option<String> = None;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(first) = parts.next() else {
            continue;
        };
        if !is_hex_64(first) {
            continue;
        }
        if let Some(rest) = parts.next() {
            let file_token = rest.trim_start_matches('*').replace('\\', "/");
            let base = file_token
                .rsplit('/')
                .next()
                .unwrap_or(&file_token)
                .to_ascii_lowercase();
            if base == target_lower {
                return Some(first.to_ascii_uppercase());
            }
        } else if bare_candidate.is_none() {
            bare_candidate = Some(first.to_ascii_uppercase());
        }
    }
    bare_candidate
}

/// Computes the target `m6.exe` install path (uses configured path if non-empty, else
/// `<storage_dir>/runtime/bin/m6.exe`).
pub fn resolved_download_target(current_m6_exe: &Path, storage_dir: &Path) -> PathBuf {
    if !current_m6_exe.as_os_str().is_empty() && current_m6_exe.is_absolute() {
        current_m6_exe.to_path_buf()
    } else {
        storage_dir.join("runtime").join("bin").join("m6.exe")
    }
}

fn verify_pe_header(path: &Path) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 64 || &bytes[..2] != b"MZ" {
        return Err("Downloaded file is not a valid Windows PE executable (missing MZ header).".into());
    }
    Ok(())
}

/// Verifies a staged `m6.exe` (PE header + optional SHA-256), backs up any existing `dest_exe`
/// under `<storage_dir>/bin-backups/<timestamp>/`, and installs atomically via temp + rename.
pub fn install_downloaded_m6(
    staged_exe: &Path,
    dest_exe: &Path,
    storage_dir: &Path,
    expected_sha256: Option<&str>,
) -> Result<(String, bool, Option<PathBuf>), String> {
    verify_pe_header(staged_exe)?;
    let actual_sha = sha256_file(staged_exe)?;
    let checksum_verified = if let Some(expected) = expected_sha256 {
        if !actual_sha.eq_ignore_ascii_case(expected.trim()) {
            return Err(format!(
                "SHA-256 mismatch: expected {}, got {actual_sha}. Existing m6.exe untouched.",
                expected.trim()
            ));
        }
        true
    } else {
        false
    };

    let parent = dest_exe
        .parent()
        .ok_or_else(|| format!("Invalid destination path: {}", dest_exe.display()))?;
    fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;

    let mut backup_path = None;
    if dest_exe.is_file() {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let ts = format_utc_timestamp(now);
        let bak_dir = storage_dir.join("bin-backups").join(ts);
        fs::create_dir_all(&bak_dir)
            .map_err(|e| format!("create backup dir {}: {e}", bak_dir.display()))?;
        let bak_exe = bak_dir.join("m6.exe");
        fs::copy(dest_exe, &bak_exe)
            .map_err(|e| format!("backup existing m6.exe: {e}"))?;
        if let Ok(old_sha) = sha256_file(&bak_exe) {
            let _ = fs::write(bak_dir.join("sha256.txt"), format!("{old_sha}  m6.exe\n"));
        }
        backup_path = Some(bak_exe);
    }

    let tmp = parent.join(format!("m6.exe.download.tmp.{}", std::process::id()));
    fs::copy(staged_exe, &tmp)
        .map_err(|e| format!("stage {}: {e}", tmp.display()))?;
    if dest_exe.exists() {
        if let Err(e) = fs::remove_file(dest_exe) {
            let _ = fs::remove_file(&tmp);
            return Err(format!(
                "Cannot replace {} ({e}). Close m6.exe first if running.",
                dest_exe.display()
            ));
        }
    }
    if let Err(e) = fs::rename(&tmp, dest_exe) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("commit {}: {e}", dest_exe.display()));
    }

    Ok((actual_sha, checksum_verified, backup_path))
}

fn find_m6_exe_rec(dir: &Path, depth: usize) -> Option<PathBuf> {
    if depth == 0 || !dir.is_dir() {
        return None;
    }
    let entries = fs::read_dir(dir).ok()?;
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.file_name()
                .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case("m6.exe"))
        {
            return Some(p);
        }
        if p.is_dir() {
            subdirs.push(p);
        }
    }
    for sub in subdirs {
        if let Some(found) = find_m6_exe_rec(&sub, depth - 1) {
            return Some(found);
        }
    }
    None
}

#[cfg(windows)]
fn run_ps(script: &str) -> Result<String, String> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let wrapped = format!(
        "$ErrorActionPreference='Stop'; \
         try {{ {script} }} catch {{ \
           $code=''; \
           try {{ $code=[int]$_.Exception.Response.StatusCode }} catch {{}}; \
           if ($code) {{ [Console]::Error.WriteLine(\"HTTP $code $($_.Exception.Message)\") }} \
           else {{ [Console]::Error.WriteLine($_.Exception.Message) }}; \
           exit 1 \
         }}"
    );
    let out = Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            &wrapped,
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| format!("spawn powershell.exe: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if err.is_empty() {
            format!("PowerShell exited with {}", out.status)
        } else {
            err
        });
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[cfg(windows)]
fn fetch_text_https(url: &str) -> Result<String, String> {
    if !is_allowed_github_url(url) {
        return Err(format!("Blocked non-GitHub URL: {url}"));
    }
    let script = format!(
        "$ProgressPreference='SilentlyContinue'; \
         [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; \
         $r=Invoke-WebRequest -Uri {} -Headers @{{'User-Agent'='M6-Launcher';'Accept'='application/vnd.github+json'}} -UseBasicParsing -TimeoutSec 20; \
         [Console]::Out.Write($r.Content); [Console]::Out.Flush()",
        ps_single_quote(url)
    );
    let body = run_ps(&script).map_err(|e| classify_github_fetch_error(&e))?;
    if body.trim().is_empty() {
        return Err(classify_github_fetch_error("404 empty response"));
    }
    Ok(body)
}

#[cfg(windows)]
fn download_file_https(url: &str, dest: &Path) -> Result<(), String> {
    if !is_allowed_github_url(url) {
        return Err(format!("Blocked non-GitHub download URL: {url}"));
    }
    let script = format!(
        "$ProgressPreference='SilentlyContinue'; \
         [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; \
         Invoke-WebRequest -Uri {} -OutFile {} -Headers @{{'User-Agent'='M6-Launcher'}} -UseBasicParsing -TimeoutSec 120",
        ps_single_quote(url),
        ps_single_quote(&dest.to_string_lossy())
    );
    run_ps(&script).map(|_| ())
}

#[cfg(windows)]
fn expand_zip_archive(zip_path: &Path, extract_dir: &Path) -> Result<(), String> {
    let script = format!(
        "$ProgressPreference='SilentlyContinue'; \
         Expand-Archive -LiteralPath {} -DestinationPath {} -Force",
        ps_single_quote(&zip_path.to_string_lossy()),
        ps_single_quote(&extract_dir.to_string_lossy())
    );
    run_ps(&script).map(|_| ())
}

#[cfg(windows)]
fn download_latest_blocking(dest_exe: PathBuf, storage_dir: PathBuf) -> Result<DownloadReceipt, String> {
    let json = fetch_text_https(RELEASES_API_URL)?;
    let release = parse_release_json(&json)?;
    let asset = pick_m6_asset(&release).ok_or_else(|| {
        format!(
            "Release {} on {REPO_DISPLAY} has no m6.exe or M6-*.zip asset — select m6.exe manually with Browse….",
            release.tag_name
        )
    })?;

    let expected_sha = if let Some(sum_asset) = pick_checksum_asset(&release, &asset.name) {
        fetch_text_https(&sum_asset.browser_download_url)
            .ok()
            .and_then(|txt| parse_expected_sha256(&txt, &asset.name))
    } else {
        None
    };

    let stage_root = std::env::temp_dir().join(format!(
        "m6_download_{}_{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    ));
    fs::create_dir_all(&stage_root)
        .map_err(|e| format!("create temp dir {}: {e}", stage_root.display()))?;

    let result = (|| -> Result<DownloadReceipt, String> {
        let downloaded = stage_root.join(&asset.name);
        download_file_https(&asset.browser_download_url, &downloaded)?;

        let is_zip = asset.name.to_ascii_lowercase().ends_with(".zip");
        let (staged_exe, verify_sha_on_exe) = if is_zip {
            // If checksum was published for the .zip archive itself, verify the zip first.
            let mut zip_verified = false;
            if let Some(ref exp) = expected_sha {
                let actual = sha256_file(&downloaded)?;
                if !actual.eq_ignore_ascii_case(exp) {
                    return Err(format!(
                        "SHA-256 mismatch on {}: expected {exp}, got {actual}.",
                        asset.name
                    ));
                }
                zip_verified = true;
            }
            let extracted = stage_root.join("extracted");
            expand_zip_archive(&downloaded, &extracted)?;
            let found = find_m6_exe_rec(&extracted, 4).ok_or_else(|| {
                format!("Archive {} did not contain m6.exe.", asset.name)
            })?;
            // Copy companion runtime DLLs (top-level + D3D12/dlss/fsr/streamline subfolders)
            // beside m6.exe if present in the zip's bin dir, without overwriting existing files.
            if let (Some(src_bin), Some(dst_bin)) = (found.parent(), dest_exe.parent()) {
                let copy_dlls = |src_dir: &Path, dst_dir: &Path| {
                    if let Ok(entries) = fs::read_dir(src_dir) {
                        let _ = fs::create_dir_all(dst_dir);
                        for entry in entries.flatten() {
                            let p = entry.path();
                            let is_dll = p
                                .extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("dll"));
                            if p.is_file() && is_dll {
                                if let Some(fname) = p.file_name() {
                                    let target_dll = dst_dir.join(fname);
                                    if !target_dll.exists() {
                                        let _ = fs::copy(&p, &target_dll);
                                    }
                                }
                            }
                        }
                    }
                };
                copy_dlls(src_bin, dst_bin);
                for sub in ["D3D12", "dlss", "fsr", "streamline"] {
                    let s = src_bin.join(sub);
                    if s.is_dir() {
                        copy_dlls(&s, &dst_bin.join(sub));
                    }
                }
            }
            (found, if zip_verified { None } else { expected_sha.as_deref() })
        } else {
            (downloaded, expected_sha.as_deref())
        };

        let (sha256, exe_verified, backup_path) =
            install_downloaded_m6(&staged_exe, &dest_exe, &storage_dir, verify_sha_on_exe)?;
        Ok(DownloadReceipt {
            tag_name: release.tag_name.clone(),
            asset_name: asset.name.clone(),
            installed_exe: dest_exe,
            sha256,
            checksum_verified: exe_verified || (is_zip && expected_sha.is_some()),
            backup_path,
        })
    })();

    let _ = fs::remove_dir_all(&stage_root);
    result
}

#[cfg(not(windows))]
fn download_latest_blocking(
    _dest_exe: PathBuf,
    _storage_dir: PathBuf,
) -> Result<DownloadReceipt, String> {
    Err("Automatic m6.exe download is only available on Windows.".into())
}

/// Starts an opt-in background download of the latest `m6.exe` release from `github.com/veyvern/m6`.
pub fn start_download_latest(
    dest_exe: PathBuf,
    storage_dir: PathBuf,
    started_at: f64,
) -> DownloadJob {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let res = download_latest_blocking(dest_exe, storage_dir);
        let _ = tx.send(res);
    });
    DownloadJob { rx, started_at }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn github_url_allowlist_blocks_non_https_and_spoofed_hosts() {
        assert!(is_allowed_github_url(RELEASES_API_URL));
        assert!(is_allowed_github_url(
            "https://github.com/veyvern/m6/releases/download/v0.1.0/m6.exe"
        ));
        assert!(is_allowed_github_url(
            "https://objects.githubusercontent.com/github-production-release-asset/m6.exe"
        ));
        assert!(!is_allowed_github_url("http://github.com/veyvern/m6/m6.exe"));
        assert!(!is_allowed_github_url("https://evil-github.com/m6.exe"));
        assert!(!is_allowed_github_url("https://github.com.evil.org/m6.exe"));
        assert!(!is_allowed_github_url("https://github.com@evil.org/m6.exe"));
    }

    #[test]
    fn release_json_picks_m6_exe_and_ignores_launcher_setup() {
        let json_exe = r#"{
            "tag_name": "v0.2.0",
            "assets": [
                {"name": "M6-Launcher-Setup.exe", "browser_download_url": "https://github.com/veyvern/m6/releases/download/v0.2.0/M6-Launcher-Setup.exe", "size": 4400000},
                {"name": "m6.exe", "browser_download_url": "https://github.com/veyvern/m6/releases/download/v0.2.0/m6.exe", "size": 12000000},
                {"name": "SHA256SUMS.txt", "browser_download_url": "https://github.com/veyvern/m6/releases/download/v0.2.0/SHA256SUMS.txt", "size": 128}
            ]
        }"#;
        let rel = parse_release_json(json_exe).unwrap();
        let asset = pick_m6_asset(&rel).unwrap();
        assert_eq!(asset.name, "m6.exe");
        assert_eq!(pick_checksum_asset(&rel, &asset.name).unwrap().name, "SHA256SUMS.txt");

        let json_zip = r#"{
            "tag_name": "v0.2.1",
            "assets": [
                {"name": "M6-Launcher-Setup.exe", "browser_download_url": "https://github.com/veyvern/m6/releases/download/v0.2.1/M6-Launcher-Setup.exe"},
                {"name": "M6-v0.2.1-windows-x64.zip", "browser_download_url": "https://github.com/veyvern/m6/releases/download/v0.2.1/M6-v0.2.1-windows-x64.zip"}
            ]
        }"#;
        let rel_zip = parse_release_json(json_zip).unwrap();
        assert_eq!(pick_m6_asset(&rel_zip).unwrap().name, "M6-v0.2.1-windows-x64.zip");
    }

    #[test]
    fn sha256_parser_handles_bare_and_multi_line_checksums() {
        let h1 = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
        let h2 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        assert_eq!(parse_expected_sha256(&format!("{h1}\n"), "m6.exe").as_deref(), Some(h1));
        let multi = format!("{h1}  M6-Launcher-Setup.exe\n{h2} *bin/m6.exe\n");
        assert_eq!(
            parse_expected_sha256(&multi, "m6.exe").as_deref(),
            Some("BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB")
        );
    }

    #[test]
    fn install_downloaded_m6_verifies_pe_and_sha256_and_backs_up_existing() {
        let root = std::env::temp_dir().join(format!("m6_updater_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let storage = root.join("storage");
        let bin = root.join("Larp").join("bin");
        fs::create_dir_all(&bin).unwrap();

        let existing = bin.join("m6.exe");
        let mut old_bytes = b"MZ".to_vec();
        old_bytes.extend_from_slice(&[0x11; 128]);
        fs::write(&existing, &old_bytes).unwrap();

        // Non-PE file is rejected without touching existing m6.exe.
        let bad = root.join("bad.exe");
        fs::write(&bad, b"NOT_A_PE_BINARY_AT_ALL_000000000000000000000000000000000000000000").unwrap();
        assert!(install_downloaded_m6(&bad, &existing, &storage, None).is_err());
        assert_eq!(fs::read(&existing).unwrap(), old_bytes);

        // Valid PE with mismatched SHA-256 is rejected without touching existing m6.exe.
        let staged = root.join("new_m6.exe");
        let mut new_bytes = b"MZ".to_vec();
        new_bytes.extend_from_slice(&[0x22; 128]);
        fs::write(&staged, &new_bytes).unwrap();
        let good_sha = sha256_file(&staged).unwrap();
        assert!(
            install_downloaded_m6(
                &staged,
                &existing,
                &storage,
                Some("0000000000000000000000000000000000000000000000000000000000000000")
            )
            .is_err()
        );
        assert_eq!(fs::read(&existing).unwrap(), old_bytes);

        // Valid PE with matching SHA-256 backs up old binary and replaces atomically.
        let (sha, verified, backup) =
            install_downloaded_m6(&staged, &existing, &storage, Some(&good_sha)).unwrap();
        assert_eq!(sha, good_sha);
        assert!(verified);
        assert_eq!(fs::read(&existing).unwrap(), new_bytes);
        let bak_path = backup.expect("existing m6.exe must be backed up");
        assert_eq!(fs::read(&bak_path).unwrap(), old_bytes);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn github_error_classification_and_empty_json_guard() {
        assert!(parse_release_json("").unwrap_err().contains("Browse"));
        assert!(
            classify_github_fetch_error("HTTP 404 The remote server returned an error: (404) Not Found.")
                .contains("No public release found")
        );
        assert!(
            classify_github_fetch_error("HTTP 403 rate limit exceeded")
                .contains("No public release found")
        );
        assert!(
            classify_github_fetch_error("The remote name could not be resolved: 'api.github.com'")
                .contains("Could not reach")
        );
    }
}
