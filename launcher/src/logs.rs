//! Playlog metrics parser, A/B comparison, PII/path redactor, native file picker,
//! and pure-std PKZIP diagnostic bundle exporter (`Cache: NONE`, never includes saves).

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::launch::{RuntimePaths, RuntimeStatus};
use crate::nv_preflight::ShaderHeapStatus;
use crate::profile::{export, Profile};
use crate::saves::format_utc_timestamp;
use crate::vram::GpuInfo;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlaylogSummary {
    pub samples: usize,
    pub avg_fps: Option<f32>,
    pub avg_prep_ms: Option<f32>,
    pub p99_ms: Option<f32>,
    pub max_frame_ms: Option<f32>,
    pub peak_vram_gib: Option<f32>,
    pub error_count: usize,
    pub crash_header: Option<String>,
}

impl PlaylogSummary {
    pub fn has_data(&self) -> bool {
        self.samples > 0
            || self.error_count > 0
            || self.crash_header.is_some()
            || self.peak_vram_gib.is_some()
            || self.p99_ms.is_some()
            || self.max_frame_ms.is_some()
    }

    pub fn metric_values(&self) -> [Option<f32>; 5] {
        [
            self.avg_fps,
            self.avg_prep_ms,
            self.p99_ms,
            self.max_frame_ms,
            self.peak_vram_gib,
        ]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompareRow {
    pub label: &'static str,
    pub a: Option<f32>,
    pub b: Option<f32>,
    pub delta: Option<f32>,
}

pub fn compare_summaries(a: &PlaylogSummary, b: &PlaylogSummary) -> [CompareRow; 5] {
    const LABELS: [&str; 5] = [
        "FPS",
        "Prep (ms)",
        "p99 (ms)",
        "Max frame time (ms)",
        "VRAM (GiB)",
    ];
    let va = a.metric_values();
    let vb = b.metric_values();
    std::array::from_fn(|i| CompareRow {
        label: LABELS[i],
        a: va[i],
        b: vb[i],
        delta: match (va[i], vb[i]) {
            (Some(x), Some(y)) => Some(y - x),
            _ => None,
        },
    })
}

fn parse_number_before(line: &str, suffix: &str) -> Option<f32> {
    let idx = line.find(suffix)?;
    let prefix = line[..idx].trim_end();
    let token = prefix
        .rsplit(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
        .next()?;
    if token.is_empty() {
        return None;
    }
    token.parse::<f32>().ok().filter(|v| v.is_finite())
}

fn parse_number_after_any(line: &str, needles: &[&str]) -> Option<f32> {
    let lower = line.to_ascii_lowercase();
    for needle in needles {
        if let Some(pos) = lower.find(&needle.to_ascii_lowercase()) {
            let rest = &line[pos + needle.len()..];
            let trimmed = rest.trim_start_matches(|c: char| {
                c.is_ascii_whitespace() || c == '=' || c == ':'
            });
            let end = trimmed
                .find(|c: char| !(c.is_ascii_digit() || c == '.'))
                .unwrap_or(trimmed.len());
            if end > 0 {
                if let Ok(v) = trimmed[..end].parse::<f32>() {
                    if v.is_finite() {
                        return Some(v);
                    }
                }
            }
        }
    }
    None
}

fn is_crash_line(line: &str) -> bool {
    let l = line.to_ascii_lowercase();
    l.contains("panicked at")
        || l.contains("fatal")
        || l.contains("0x8007000e")
        || l.contains("0x887a0005")
        || l.contains("0x887a0006")
        || l.contains("0x887a0007")
        || l.contains("unhandled exception")
        || l.contains("host gpu failure:")
        || l.contains("windows commit limit reached")
        || l.contains("device lost")
}

fn median_f32(vals: &mut [f32]) -> Option<f32> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some((vals[mid - 1] + vals[mid]) * 0.5)
    }
}

fn percentile_f32(vals: &mut [f32], pct: f32) -> Option<f32> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((vals.len() - 1) as f32 * pct).ceil() as usize;
    Some(vals[idx.min(vals.len() - 1)])
}

/// Strips ANSI CSI escape sequences (e.g. `\x1b[2m`, `\x1b[32m`, `\x1b[0m`) emitted by
/// `tracing_subscriber` into `play.log`, plus stray control chars other than `\t`.
pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                let _ = chars.next();
                for next in chars.by_ref() {
                    if ('@'..='~').contains(&next) {
                        break;
                    }
                }
            }
            continue;
        }
        if !c.is_control() || c == '\t' {
            out.push(c);
        }
    }
    out
}

pub fn parse_playlog_text(text: &str) -> PlaylogSummary {
    let mut fps_vals = Vec::new();
    let mut frame_ms_vals = Vec::new();
    let mut prep_vals = Vec::new();
    let mut explicit_p99 = Vec::new();
    let mut explicit_max_fr = None::<f32>;
    let mut peak_vram_gib = None::<f32>;
    let mut error_count = 0usize;
    let mut crash_header = None::<String>;

    for raw in text.lines() {
        let cleaned = strip_ansi(raw);
        let line = cleaned.trim();
        if line.is_empty() {
            continue;
        }
        if is_crash_line(line) {
            error_count += 1;
            if crash_header.is_none() {
                let capped = if line.len() > 140 {
                    format!("{}…", &line[..140])
                } else {
                    line.to_string()
                };
                crash_header = Some(capped);
            }
        } else if line.contains(" ERROR ") || line.starts_with("ERROR ") || line.starts_with("error:") {
            error_count += 1;
        }

        // Standard M6 headline telemetry:
        // "20.2 fps, 49.6 ms/frame (6.0 ms preparing: ...)"
        if let Some(fps) = parse_number_before(line, " fps") {
            if (0.0..=1000.0).contains(&fps) {
                fps_vals.push(fps);
            }
        }
        if let Some(ms) = parse_number_before(line, " ms/frame") {
            if (0.0..=60_000.0).contains(&ms) {
                frame_ms_vals.push(ms);
            }
        }
        if let Some(prep) = parse_number_before(line, " ms preparing") {
            if (0.0..=60_000.0).contains(&prep) {
                prep_vals.push(prep);
            }
        } else if let Some(prep) = parse_number_after_any(line, &["prep=", "prep "]) {
            if (0.0..=60_000.0).contains(&prep) {
                prep_vals.push(prep);
            }
        }

        // Explicit p99 / maxFr fields (M6 `times between presents` + watcher/profiling logs)
        if line.contains("times between presents") {
            if let Some(p99) = parse_number_after_any(line, &["99th "]) {
                if (0.0..=60_000.0).contains(&p99) {
                    explicit_p99.push(p99);
                }
            }
            if let Some(mf) = parse_number_after_any(line, &["longest "]) {
                if (0.0..=60_000.0).contains(&mf) {
                    explicit_max_fr = Some(explicit_max_fr.map_or(mf, |cur| cur.max(mf)));
                }
            }
        } else {
            if let Some(p99) = parse_number_after_any(line, &["p99=", "p99 "]) {
                if (0.0..=60_000.0).contains(&p99) {
                    explicit_p99.push(p99);
                }
            }
            if let Some(mf) =
                parse_number_after_any(line, &["maxfr=", "maxfr ", "max_frame=", "max frame "])
            {
                if (0.0..=60_000.0).contains(&mf) {
                    explicit_max_fr = Some(explicit_max_fr.map_or(mf, |cur| cur.max(mf)));
                }
            }
        }

        // Card VRAM usage lines:
        // "the card's own in use 4730 MB of a budget of 4970 MB"
        // "the card's own memory in use 4730 MB of a budget of 4970 MB"
        // "Peak VRAM: 4.62 GiB" / "VRAM 4730 MB"
        if let Some(mb) = parse_number_after_any(
            line,
            &[
                "the card's own in use ",
                "the card's own memory in use ",
                "vram_mb=",
            ],
        ) {
            let gib = mb / 1024.0;
            if gib > 0.0 && gib < 256.0 {
                peak_vram_gib = Some(peak_vram_gib.map_or(gib, |cur| cur.max(gib)));
            }
        } else if let Some(gib) = parse_number_after_any(line, &["peak vram:", "peak vram=", "vram_gib="]) {
            if gib > 0.0 && gib < 256.0 {
                peak_vram_gib = Some(peak_vram_gib.map_or(gib, |cur| cur.max(gib)));
            }
        }
    }

    let avg = |vals: &[f32]| -> Option<f32> {
        (!vals.is_empty()).then(|| vals.iter().sum::<f32>() / vals.len() as f32)
    };
    let avg_fps = avg(&fps_vals);
    let avg_prep_ms = avg(&prep_vals);
    let p99_ms = if !explicit_p99.is_empty() {
        median_f32(&mut explicit_p99)
    } else {
        percentile_f32(&mut frame_ms_vals, 0.99)
    };
    let max_frame_ms = explicit_max_fr.or_else(|| {
        frame_ms_vals
            .iter()
            .copied()
            .max_by(|a, b| a.total_cmp(b))
    });

    PlaylogSummary {
        samples: fps_vals.len().max(frame_ms_vals.len()),
        avg_fps,
        avg_prep_ms,
        p99_ms,
        max_frame_ms,
        peak_vram_gib,
        error_count,
        crash_header,
    }
}

pub fn parse_playlog_file(path: &Path) -> Result<PlaylogSummary, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok(parse_playlog_text(&text))
}

/// PII and absolute path scrubber for diagnostic exports (zero regex dependency).
pub struct Redactor {
    roots: Vec<(String, &'static str)>,
    names: Vec<String>,
}

impl Redactor {
    pub fn for_runtime(paths: &RuntimePaths, storage_dir: &Path) -> Self {
        let mut roots = vec![
            (paths.cache_dir.to_string_lossy().into_owned(), "<CACHE>"),
            (paths.data_dir.to_string_lossy().into_owned(), "<DATA>"),
            (paths.game_dir.to_string_lossy().into_owned(), "<GAME>"),
            (paths.logs_dir.to_string_lossy().into_owned(), "<LOGS>"),
            (paths.bin_dir().to_string_lossy().into_owned(), "<RUNTIME>"),
            (storage_dir.to_string_lossy().into_owned(), "<LAUNCHER>"),
        ];
        let mut names = Vec::new();
        for key in ["USERNAME", "USER", "COMPUTERNAME", "HOSTNAME", "USERDOMAIN"] {
            if let Ok(v) = std::env::var(key) {
                let t = v.trim();
                if !t.is_empty() {
                    names.push(t.to_string());
                }
            }
        }
        for key in ["USERPROFILE", "HOME"] {
            if let Ok(v) = std::env::var(key) {
                let p = Path::new(&v);
                if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
                    if !n.is_empty() {
                        names.push(n.to_string());
                    }
                }
                roots.push((v, "<HOME>"));
            }
        }
        Self::from_parts(roots, names)
    }

    pub fn from_parts(roots: Vec<(String, &'static str)>, names: Vec<String>) -> Self {
        let mut norm_roots: Vec<(String, &'static str)> = roots
            .into_iter()
            .map(|(p, tok)| (normalize_slashes(&p).trim_end_matches('/').to_string(), tok))
            .filter(|(p, _)| !p.is_empty())
            .collect();
        norm_roots.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut clean_names: Vec<String> = names
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| s.len() >= 2)
            .collect();
        clean_names.sort_by_key(|a| std::cmp::Reverse(a.len()));
        clean_names.dedup_by(|a, b| a.eq_ignore_ascii_case(b));

        Self {
            roots: norm_roots,
            names: clean_names,
        }
    }

    pub fn redact_text(&self, text: &str) -> String {
        text.lines()
            .map(|line| self.redact_line(line))
            .collect::<Vec<_>>()
            .join("\n")
    }

    pub fn redact_line(&self, raw: &str) -> String {
        let stripped = strip_ansi(raw);
        let lower = stripped.to_ascii_lowercase();
        for sensitive in [
            "authorization:",
            "authorization=",
            "bearer ",
            "access_token=",
            "api_key=",
            "password=",
            "passwd=",
            "secret=",
            "cookie:",
            "userprofile=",
            "username=",
            "computername=",
        ] {
            if lower.contains(sensitive) {
                return "<PRIVATE>".into();
            }
        }

        let mut line = normalize_slashes(&stripped);
        for (root, token) in &self.roots {
            line = replace_ci(&line, root, token);
        }
        line = scrub_users_segments(&line);
        line = scrub_drive_prefixes(&line);
        for name in &self.names {
            line = replace_ci(&line, name, "<USER>");
        }
        line.retain(|c| !c.is_control() || c == '\t');
        line
    }
}

fn normalize_slashes(s: &str) -> String {
    let s = s.replace('\\', "/");
    // Strip Windows extended-length prefixes (//?/UNC/ -> //, //?/ -> empty).
    let s = replace_ci(&s, "//?/unc/", "//");
    let s = replace_ci(&s, "//?/", "");
    let mut out = String::with_capacity(s.len());
    let mut prev_slash = false;
    for (i, ch) in s.chars().enumerate() {
        if ch == '/' {
            if !prev_slash || i == 1 {
                out.push('/');
            }
            prev_slash = true;
        } else {
            prev_slash = false;
            out.push(ch);
        }
    }
    out
}

fn replace_ci(haystack: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() || haystack.len() < needle.len() {
        return haystack.to_string();
    }
    let hay_l = haystack.to_ascii_lowercase();
    let ned_l = needle.to_ascii_lowercase();
    if hay_l.len() != haystack.len() || ned_l.len() != needle.len() {
        // Fallback for non-ASCII case length mismatch: exact match.
        return haystack.replace(needle, replacement);
    }
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0usize;
    while let Some(pos) = hay_l[cursor..].find(&ned_l) {
        let abs = cursor + pos;
        out.push_str(&haystack[cursor..abs]);
        out.push_str(replacement);
        cursor = abs + needle.len();
    }
    out.push_str(&haystack[cursor..]);
    out
}

fn scrub_users_segments(input: &str) -> String {
    let mut s = input.to_string();
    for marker in ["Users/", "users/", "USERS/", "home/", "Home/"] {
        let mut cursor = 0usize;
        while let Some(rel) = s[cursor..].find(marker) {
            let start = cursor + rel;
            let after = start + marker.len();
            let seg_end = s[after..]
                .find(|c: char| c == '/' || c.is_ascii_whitespace() || c == '"' || c == '\'')
                .map_or(s.len(), |d| after + d);
            if seg_end > after && &s[after..seg_end] != "<USER>" {
                s.replace_range(after..seg_end, "<USER>");
                cursor = after + "<USER>".len();
            } else {
                cursor = after;
            }
        }
    }
    s
}

fn scrub_drive_prefixes(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 2 < bytes.len()
            && bytes[i].is_ascii_alphabetic()
            && bytes[i + 1] == b':'
            && bytes[i + 2] == b'/'
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
        {
            out.push_str("<DRIVE>/");
            i += 3;
            continue;
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Standard IEEE 802.3 CRC-32 (PKZIP / Steam shortcut AppID compatible).
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Minimal pure-std PKZIP writer (STORE method 0 + IEEE CRC-32).
pub fn build_zip_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();

    for &(name, data) in entries {
        let name_bytes = name.as_bytes();
        let offset = out.len() as u32;
        let checksum = crc32(data);
        let size = data.len() as u32;

        // Local file header (30 bytes + filename)
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed: 2.0
        out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 filename flag
        out.extend_from_slice(&0u16.to_le_bytes()); // method 0 = STORE
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory file header (46 bytes + filename)
        central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 flag
        central.extend_from_slice(&0u16.to_le_bytes()); // method 0 = STORE
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&checksum.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra
        central.extend_from_slice(&0u16.to_le_bytes()); // comment
        central.extend_from_slice(&0u16.to_le_bytes()); // disk
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);

    // End of central directory record (22 bytes)
    let count = entries.len() as u16;
    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    out
}

pub struct PreflightSnapshot<'a> {
    pub profile_name: &'a str,
    pub gpu: &'a GpuInfo,
    pub runtime: &'a RuntimeStatus,
    pub nv_heap: &'a ShaderHeapStatus,
    pub commit_gib: Option<f32>,
    pub free_ram_gib: Option<f32>,
    pub ac_power: Option<bool>,
    pub summary: &'a PlaylogSummary,
}

/// Writes a redacted diagnostic ZIP into `<storage_dir>/reports/` atomically.
/// Contains ONLY redacted playlog tail, active profile JSON, settings.ini snapshot,
/// and preflight summary. NEVER includes saves, game files, or shader caches.
pub fn export_diagnostic_zip(
    storage_dir: &Path,
    paths: &RuntimePaths,
    profile: &Profile,
    snap: &PreflightSnapshot<'_>,
) -> Result<PathBuf, String> {
    let redactor = Redactor::for_runtime(paths, storage_dir);

    // 1. Playlog tail (up to last 200 lines), redacted.
    let raw_tail = paths
        .logs_dir
        .join("play.log")
        .is_file()
        .then(|| fs::read_to_string(paths.logs_dir.join("play.log")).ok())
        .flatten()
        .map(|s| {
            let lines: Vec<&str> = s.lines().collect();
            let start = lines.len().saturating_sub(200);
            lines[start..].join("\n")
        })
        .unwrap_or_else(|| {
            if snap.runtime.playlog_tail.is_empty() {
                "No play.log found.".into()
            } else {
                snap.runtime.playlog_tail.join("\n")
            }
        });
    let redacted_log = redactor.redact_text(&raw_tail);

    // 2. Active profile JSON (contains only validated settings key/value strings).
    let profile_json = export(profile);

    // 3. settings.ini snapshot (redacted).
    let raw_ini = fs::read_to_string(paths.settings_ini_path())
        .unwrap_or_else(|_| "; settings.ini not present\n".into());
    let redacted_ini = redactor.redact_text(&raw_ini);

    // 4. Preflight summary (redacted).
    let preflight_raw = format!(
        "M6 Diagnostic Summary\n\
         Profile: {}\n\
         Executable SHA-256: {}\n\
         Game Verified: {}\n\
         Tier-0 Shaders: {}\n\
         Tier-0 Pipelines: {}\n\
         Tier-1 PSOs: {}\n\
         GPU: {} ({:.2} GiB dedicated, {:.2} GiB DXGI budget, live={})\n\
         {}\n\
         Commit Headroom (GiB): {}\n\
         Free RAM (GiB): {}\n\
         AC Power: {}\n\
         Playlog Samples: {}\n\
         Avg FPS: {}\n\
         Avg Prep (ms): {}\n\
         p99 (ms): {}\n\
         maxFr (ms): {}\n\
         Peak VRAM (GiB): {}\n\
         Log Errors: {}\n\
         Crash Header: {}\n",
        snap.profile_name,
        snap.runtime.exe_sha256,
        snap.runtime.game_ok,
        snap.runtime.tier0_shaders,
        snap.runtime.tier0_pipelines,
        snap.runtime.tier1_psos,
        snap.gpu.name,
        snap.gpu.dedicated_gib,
        snap.gpu.budget_gib,
        snap.gpu.live,
        snap.nv_heap.summary_line(),
        snap.commit_gib
            .map_or_else(|| "Unavailable".into(), |v| format!("{v:.2}")),
        snap.free_ram_gib
            .map_or_else(|| "Unavailable".into(), |v| format!("{v:.2}")),
        match snap.ac_power {
            Some(true) => "Connected",
            Some(false) => "Battery",
            None => "Unknown",
        },
        snap.summary.samples,
        snap.summary
            .avg_fps
            .map_or_else(|| "—".into(), |v| format!("{v:.2}")),
        snap.summary
            .avg_prep_ms
            .map_or_else(|| "—".into(), |v| format!("{v:.2}")),
        snap.summary
            .p99_ms
            .map_or_else(|| "—".into(), |v| format!("{v:.2}")),
        snap.summary
            .max_frame_ms
            .map_or_else(|| "—".into(), |v| format!("{v:.2}")),
        snap.summary
            .peak_vram_gib
            .map_or_else(|| "—".into(), |v| format!("{v:.2}")),
        snap.summary.error_count,
        snap.summary
            .crash_header
            .as_deref()
            .unwrap_or("None"),
    );
    let redacted_preflight = redactor.redact_text(&preflight_raw);

    let zip_bytes = build_zip_bytes(&[
        ("play.log.tail.txt", redacted_log.as_bytes()),
        ("profile.json", profile_json.as_bytes()),
        ("settings.ini.txt", redacted_ini.as_bytes()),
        ("preflight.txt", redacted_preflight.as_bytes()),
    ]);

    let reports_dir = storage_dir.join("reports");
    fs::create_dir_all(&reports_dir)
        .map_err(|e| format!("create {}: {e}", reports_dir.display()))?;
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let base_name = format!("M6-diagnostics-{}", format_utc_timestamp(secs));
    let mut dest = reports_dir.join(format!("{base_name}.zip"));
    let mut suffix = 1u32;
    while dest.exists() {
        dest = reports_dir.join(format!("{base_name}-{suffix}.zip"));
        suffix += 1;
    }

    let tmp = dest.with_extension(format!("zip.tmp.{}", std::process::id()));
    let res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(&zip_bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write diagnostic zip: {e}"));
    }
    if let Err(e) = fs::rename(&tmp, &dest) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("commit diagnostic zip: {e}"));
    }
    Ok(dest)
}

/// Native Windows Open File dialog (`IFileOpenDialog`), returning a single local path.
#[cfg(windows)]
pub fn pick_local_file(title: &str, filter_label: &str, filter_spec: &str) -> Option<PathBuf> {
    use windows::core::HSTRING;
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_APARTMENTTHREADED,
    };
    use windows::Win32::UI::Shell::Common::COMDLG_FILTERSPEC;
    use windows::Win32::UI::Shell::{
        FileOpenDialog, IFileOpenDialog, FOS_FILEMUSTEXIST, FOS_NOCHANGEDIR, FOS_PATHMUSTEXIST,
        SIGDN_FILESYSPATH,
    };

    struct ComGuard(bool);
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    let init = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
    let _com = ComGuard(init.is_ok());

    let dialog: IFileOpenDialog =
        unsafe { CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER).ok()? };
    let title_w = HSTRING::from(title);
    let label_w = HSTRING::from(filter_label);
    let spec_w = HSTRING::from(filter_spec);
    let filter = [COMDLG_FILTERSPEC {
        pszName: windows::core::PCWSTR(label_w.as_ptr()),
        pszSpec: windows::core::PCWSTR(spec_w.as_ptr()),
    }];

    unsafe {
        let _ = dialog.SetTitle(&title_w);
        let _ = dialog.SetFileTypes(&filter);
        let opts = dialog.GetOptions().unwrap_or_default();
        let _ = dialog.SetOptions(opts | FOS_FILEMUSTEXIST | FOS_PATHMUSTEXIST | FOS_NOCHANGEDIR);
        dialog.Show(None).ok()?;
        let item = dialog.GetResult().ok()?;
        let pwstr = item.GetDisplayName(SIGDN_FILESYSPATH).ok()?;
        let path_str = pwstr.to_string().ok();
        CoTaskMemFree(Some(pwstr.0.cast()));
        path_str.map(PathBuf::from)
    }
}

#[cfg(not(windows))]
pub fn pick_local_file(_title: &str, _filter_label: &str, _filter_spec: &str) -> Option<PathBuf> {
    None
}

/// Native Windows Folder Picker dialog (`IFileOpenDialog` with `FOS_PICKFOLDERS`).
#[cfg(windows)]
pub fn pick_local_folder(title: &str) -> Option<PathBuf> {
    use windows::core::HSTRING;
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_APARTMENTTHREADED,
    };
    use windows::Win32::UI::Shell::{
        FileOpenDialog, IFileOpenDialog, FOS_NOCHANGEDIR, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS,
        SIGDN_FILESYSPATH,
    };

    struct ComGuard(bool);
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    let init = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
    let _com = ComGuard(init.is_ok());

    let dialog: IFileOpenDialog =
        unsafe { CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER).ok()? };
    let title_w = HSTRING::from(title);

    unsafe {
        let _ = dialog.SetTitle(&title_w);
        let opts = dialog.GetOptions().unwrap_or_default();
        let _ = dialog.SetOptions(opts | FOS_PICKFOLDERS | FOS_PATHMUSTEXIST | FOS_NOCHANGEDIR);
        dialog.Show(None).ok()?;
        let item = dialog.GetResult().ok()?;
        let pwstr = item.GetDisplayName(SIGDN_FILESYSPATH).ok()?;
        let path_str = pwstr.to_string().ok();
        CoTaskMemFree(Some(pwstr.0.cast()));
        path_str.map(PathBuf::from)
    }
}

#[cfg(not(windows))]
pub fn pick_local_folder(_title: &str) -> Option<PathBuf> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::preset;
    use crate::profiles_io::LauncherConfig;

    /// Minimal ZIP reader used in unit tests to verify local headers, central directory,
    /// EOCD signature, CRC-32 integrity, and exact file entries.
    fn parse_zip_entries(bytes: &[u8]) -> Vec<(String, Vec<u8>)> {
        let mut entries = Vec::new();
        let mut pos = 0usize;
        while pos + 30 <= bytes.len()
            && u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) == 0x0403_4B50
        {
            let expected_crc = u32::from_le_bytes(bytes[pos + 14..pos + 18].try_into().unwrap());
            let size = u32::from_le_bytes(bytes[pos + 18..pos + 22].try_into().unwrap()) as usize;
            let name_len = u16::from_le_bytes(bytes[pos + 26..pos + 28].try_into().unwrap()) as usize;
            let extra_len = u16::from_le_bytes(bytes[pos + 28..pos + 30].try_into().unwrap()) as usize;
            let name_start = pos + 30;
            let data_start = name_start + name_len + extra_len;
            let name = String::from_utf8(bytes[name_start..name_start + name_len].to_vec()).unwrap();
            let data = bytes[data_start..data_start + size].to_vec();
            assert_eq!(crc32(&data), expected_crc, "CRC mismatch on {name}");
            entries.push((name, data));
            pos = data_start + size;
        }
        // Verify EOCD record exists at the end of the archive.
        assert!(bytes.len() >= 22);
        let eocd = bytes.len() - 22;
        assert_eq!(
            u32::from_le_bytes(bytes[eocd..eocd + 4].try_into().unwrap()),
            0x0605_4B50
        );
        let count = u16::from_le_bytes(bytes[eocd + 10..eocd + 12].try_into().unwrap()) as usize;
        assert_eq!(count, entries.len());
        entries
    }

    #[test]
    fn playlog_parser_extracts_m6_present_percentiles() {
        let log = "\
2026-12-27T13:10:21Z  INFO larp_gpu::host: times between presents over 108 frames: shortest 41.4 ms, median 46.7, 95th percentile 53.7, 99th 59.3, longest 62.3; change from one to the next: median 2.5 ms, 95th percentile 8.3, largest 18.8\n\
2026-12-27T13:10:21Z  INFO larp_gpu::host: 21.2 fps, 47.1 ms/frame (3.7 ms preparing: copies 0.1 ms 0.3 MB; 0.0 ms on the GPU; 0.1 ms copying back 0.0 MB), 10279 draws/frame\n\
2026-12-27T13:10:21Z  INFO larp_gpu::host:   card memory, the system's count: the card's own in use 5091 MB of a budget of 5068 MB\n";
        let s = parse_playlog_text(log);
        assert_eq!(s.samples, 1);
        assert!((s.avg_fps.unwrap() - 21.2).abs() < 0.05);
        assert!((s.avg_prep_ms.unwrap() - 3.7).abs() < 0.05);
        assert!((s.p99_ms.unwrap() - 59.3).abs() < 0.05);
        assert!((s.max_frame_ms.unwrap() - 62.3).abs() < 0.05);
        assert!((s.peak_vram_gib.unwrap() - (5091.0 / 1024.0)).abs() < 0.01);
        assert_eq!(s.error_count, 0);
    }

    #[test]
    fn playlog_parser_extracts_metrics_crash_and_ab_deltas() {
        let log_a = "\
2026-12-27T06:40:43Z  INFO larp_gpu::host: 22.0 fps, 45.5 ms/frame (5.0 ms preparing: copies 0.1 ms 0.2 MB), 6000 draws/frame
2026-12-27T06:40:48Z  INFO larp_gpu::host: 24.0 fps, 41.7 ms/frame (4.0 ms preparing: copies 0.1 ms 0.2 MB), 6100 draws/frame
2026-12-27T06:40:49Z  INFO larp_gpu::host: card memory, the system's count: the card's own in use 4608 MB of a budget of 5120 MB
2026-12-27T06:40:50Z  INFO pacing: p99=54.2 ms maxFr=91.8 ms
";
        let log_b = "\
2026-12-27T06:45:00Z  INFO larp_gpu::host: 26.0 fps, 38.5 ms/frame (3.0 ms preparing: copies 0.1 ms 0.2 MB), 5800 draws/frame
2026-12-27T06:45:05Z  INFO larp_gpu::host: card memory, the system's count: the card's own in use 4864 MB of a budget of 5120 MB
2026-12-27T06:45:06Z  INFO pacing: p99=48.0 ms maxFr=78.4 ms
2026-12-27T06:45:07Z  ERROR larp_gpu::host: host gpu failure: 0x887A0005 device lost
";
        let a = parse_playlog_text(log_a);
        assert_eq!(a.samples, 2);
        assert!((a.avg_fps.unwrap() - 23.0).abs() < 0.01);
        assert!((a.avg_prep_ms.unwrap() - 4.5).abs() < 0.01);
        assert!((a.p99_ms.unwrap() - 54.2).abs() < 0.01);
        assert!((a.max_frame_ms.unwrap() - 91.8).abs() < 0.01);
        assert!((a.peak_vram_gib.unwrap() - 4.5).abs() < 0.01);
        assert_eq!(a.error_count, 0);
        assert_eq!(a.crash_header, None);

        let b = parse_playlog_text(log_b);
        assert_eq!(b.error_count, 1);
        assert!(b.crash_header.as_deref().unwrap().contains("0x887A0005"));

        let rows = compare_summaries(&a, &b);
        assert!((rows[0].delta.unwrap() - 3.0).abs() < 0.01); // FPS +3.0
        assert!((rows[1].delta.unwrap() - (-1.5)).abs() < 0.01); // Prep -1.5
        assert!((rows[2].delta.unwrap() - (-6.2)).abs() < 0.01); // p99 -6.2
        assert!((rows[3].delta.unwrap() - (-13.4)).abs() < 0.01); // maxFr -13.4
        assert!((rows[4].delta.unwrap() - 0.25).abs() < 0.01); // VRAM +0.25 GiB

        let empty = parse_playlog_text("");
        assert!(!empty.has_data());
    }

    #[test]
    fn diagnostic_zip_redacts_pii_paths_and_excludes_saves() {
        let root = std::env::temp_dir().join(format!("m6_diag_zip_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let logs = root.join("logs");
        let data = root.join("data");
        let saves = data.join("7952987A").join("saves").join("SLOT001");
        fs::create_dir_all(&logs).unwrap();
        fs::create_dir_all(&saves).unwrap();
        fs::write(saves.join("secret_save.bin"), b"SUPER_SECRET_SAVE_DATA").unwrap();
        fs::write(
            data.join("7952987A").join("settings.ini"),
            "[picture]\nresolution = 1920x1080\n; C:\\Users\\AliceSecret\\Desktop\\notes.txt\n",
        )
        .unwrap();
        fs::write(
            logs.join("play.log"),
            "INFO loading C:\\Users\\AliceSecret\\AppData\\Local\\m6.log\n\
             INFO 25.0 fps, 40.0 ms/frame (3.2 ms preparing: ok)\n\
             Authorization: Bearer topsecret123\n\
             INFO reading D:\\SecretDrive\\private\\file.bin\n",
        )
        .unwrap();

        let cfg = LauncherConfig {
            m6_exe: root.join("bin").join("m6.exe").to_string_lossy().into(),
            game_dir: root.join("game").to_string_lossy().into(),
            data_dir: data.to_string_lossy().into(),
            cache_dir: root.join("cache").to_string_lossy().into(),
            logs_dir: logs.to_string_lossy().into(),
            ..LauncherConfig::default()
        };
        let paths = RuntimePaths::from_config(&cfg);
        let storage = root.join("storage");
        let summary = parse_playlog_file(&logs.join("play.log")).unwrap();
        let snap = PreflightSnapshot {
            profile_name: "Series S Canonical",
            gpu: &GpuInfo::default(),
            runtime: &RuntimeStatus::default(),
            nv_heap: &ShaderHeapStatus::Configured {
                mib: 2048,
                profile: "M6 (shader heap)".into(),
            },
            commit_gib: Some(12.5),
            free_ram_gib: Some(10.2),
            ac_power: Some(true),
            summary: &summary,
        };

        let zip_path = export_diagnostic_zip(&storage, &paths, &preset(0), &snap).unwrap();
        assert!(zip_path.is_file());
        let raw = fs::read(&zip_path).unwrap();
        let entries = parse_zip_entries(&raw);
        let names: Vec<&str> = entries.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            [
                "play.log.tail.txt",
                "profile.json",
                "settings.ini.txt",
                "preflight.txt"
            ]
        );
        // Zero saves included and all PII/drive prefixes scrubbed.
        for (name, data) in &entries {
            let txt = String::from_utf8_lossy(data);
            assert!(!txt.contains("SUPER_SECRET_SAVE_DATA"), "save leaked in {name}");
            assert!(!txt.contains("AliceSecret"), "username leaked in {name}: {txt}");
            assert!(!txt.contains("topsecret123"), "token leaked in {name}: {txt}");
            assert!(!txt.contains("D:/SecretDrive"), "drive leaked in {name}: {txt}");
            assert!(!txt.contains("C:/Users/AliceSecret"), "user path leaked in {name}: {txt}");
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn strip_ansi_removes_tracing_escape_sequences() {
        let raw = "\x1b[2m2026-12-27T14:02:41Z\x1b[0m \x1b[32m INFO\x1b[0m \x1b[2mlarp_gpu::shadows\x1b[0m: ready";
        assert_eq!(
            strip_ansi(raw),
            "2026-12-27T14:02:41Z  INFO larp_gpu::shadows: ready"
        );
    }
}
