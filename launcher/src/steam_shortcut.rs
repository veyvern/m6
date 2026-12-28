//! Safe binary VDF (`shortcuts.vdf`) parser/encoder and Steam account discovery.
//!
//! Safety invariants:
//! - Refuses to write if `steam.exe` is running (never force-kills Steam).
//! - Always writes a timestamped `shortcuts.vdf.<timestamp>.bak` before modifying an existing file.
//! - Uses atomic temp-file + `sync_all()` + `fs::rename()` commit.
//! - Preserves all existing non-Steam shortcuts byte-accurately.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::logs::crc32;
use crate::saves::format_utc_timestamp;
use crate::shortcuts::quick_launch_args;

const MAX_VDF_BYTES: usize = 16 << 20;
const EMPTY_SHORTCUTS_VDF: &[u8] = b"\0shortcuts\0\x08\x08";
pub const STEAM_APP_NAME: &str = "Mission 6 (M6)";

#[derive(Clone, Debug, PartialEq, Eq)]
enum Data {
    Object(Vec<Node>),
    Raw(u8, Vec<u8>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Node {
    key: Vec<u8>,
    value: Data,
}

fn take<'a>(s: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
    if s.len() < n {
        return Err("Truncated binary VDF".into());
    }
    let (a, b) = s.split_at(n);
    *s = b;
    Ok(a)
}

fn cstr<'a>(s: &mut &'a [u8]) -> Result<&'a [u8], String> {
    let n = s
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| "Missing NUL terminator in binary VDF".to_string())?;
    Ok(&take(s, n + 1)?[..n])
}

fn parse_object(s: &mut &[u8], depth: u8, count: &mut usize) -> Result<Vec<Node>, String> {
    if depth > 32 {
        return Err("Binary VDF nesting depth exceeded".into());
    }
    let mut out = Vec::new();
    loop {
        let t = take(s, 1)?[0];
        if t == 8 {
            return Ok(out);
        }
        *count += 1;
        if *count > 200_000 {
            return Err("Binary VDF node limit exceeded".into());
        }
        let key = cstr(s)?.to_owned();
        let value = match t {
            0 => Data::Object(parse_object(s, depth + 1, count)?),
            1 => Data::Raw(t, cstr(s)?.to_owned()),
            2..=4 | 6 => Data::Raw(t, take(s, 4)?.to_owned()),
            7 => Data::Raw(t, take(s, 8)?.to_owned()),
            _ => return Err(format!("Unsupported binary VDF type {t}")),
        };
        out.push(Node { key, value });
    }
}

fn write_object(nodes: &[Node], out: &mut Vec<u8>) {
    for n in nodes {
        out.push(match &n.value {
            Data::Object(_) => 0,
            Data::Raw(t, _) => *t,
        });
        out.extend_from_slice(&n.key);
        out.push(0);
        match &n.value {
            Data::Object(children) => write_object(children, out),
            Data::Raw(t, raw) => {
                out.extend_from_slice(raw);
                if *t == 1 {
                    out.push(0);
                }
            }
        }
    }
    out.push(8);
}

fn str_val(v: &str) -> Data {
    Data::Raw(1, v.as_bytes().to_vec())
}

fn int_val(v: u32) -> Data {
    Data::Raw(2, v.to_le_bytes().to_vec())
}

fn get_field<'a>(nodes: &'a [Node], key: &str) -> Result<Option<&'a Data>, String> {
    let mut matches = nodes
        .iter()
        .filter(|n| n.key.eq_ignore_ascii_case(key.as_bytes()));
    let first = matches.next();
    if matches.next().is_some() {
        return Err(format!("Ambiguous VDF key: {key}"));
    }
    Ok(first.map(|n| &n.value))
}

fn put_field(nodes: &mut Vec<Node>, key: &str, value: Data) {
    if let Some(existing) = nodes
        .iter_mut()
        .find(|n| n.key.eq_ignore_ascii_case(key.as_bytes()))
    {
        existing.value = value;
    } else {
        nodes.push(Node {
            key: key.as_bytes().to_vec(),
            value,
        });
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VdfDoc {
    nodes: Vec<Node>,
}

impl VdfDoc {
    pub fn parse(mut data: &[u8]) -> Result<Self, String> {
        if data.len() > MAX_VDF_BYTES {
            return Err("shortcuts.vdf exceeds 16 MiB safety limit".into());
        }
        let nodes = parse_object(&mut data, 1, &mut 0)?;
        if !data.is_empty()
            || nodes.len() != 1
            || !nodes[0].key.eq_ignore_ascii_case(b"shortcuts")
        {
            return Err("Invalid shortcuts.vdf root structure".into());
        }
        let Data::Object(entries) = &nodes[0].value else {
            return Err("shortcuts.vdf root is not an object".into());
        };
        let mut seen = BTreeSet::new();
        for e in entries {
            let key_str =
                std::str::from_utf8(&e.key).map_err(|_| "Non-UTF8 shortcut index".to_string())?;
            let idx = key_str
                .parse::<u32>()
                .map_err(|_| format!("Non-numeric shortcut index: {key_str}"))?;
            if !matches!(e.value, Data::Object(_)) || !seen.insert(idx) {
                return Err(format!("Duplicate or invalid shortcut entry {idx}"));
            }
        }
        Ok(Self { nodes })
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        write_object(&self.nodes, &mut out);
        out
    }

    /// Adds or updates the M6 Launcher shortcut entry pointing to `launcher_exe`
    /// with `--play --profile "<profile_name>"` and `icon_path`.
    pub fn upsert_m6(
        &mut self,
        launcher_exe: &Path,
        profile_name: &str,
        icon_path: &Path,
    ) -> Result<u32, String> {
        if !launcher_exe.is_absolute() {
            return Err("Launcher executable path must be absolute.".into());
        }
        let exe_str = launcher_exe
            .to_str()
            .ok_or_else(|| "Launcher path is not valid UTF-8.".to_string())?;
        if exe_str.contains(['"', '\0', '\n', '\r']) {
            return Err("Launcher path contains unsupported characters.".into());
        }
        let start_dir = launcher_exe
            .parent()
            .ok_or_else(|| "Launcher path has no parent directory.".to_string())?;
        let quoted_exe = format!("\"{exe_str}\"");
        let quoted_start = format!("\"{}\"", start_dir.display());
        let launch_opts = quick_launch_args(profile_name);
        let icon_str = icon_path.to_string_lossy().into_owned();

        let mut app_id =
            crc32(format!("{quoted_exe}{STEAM_APP_NAME}").as_bytes()) | 0x8000_0000;

        let Data::Object(entries) = &mut self.nodes[0].value else {
            unreachable!()
        };

        let mut found: Option<(usize, Option<u32>)> = None;
        let mut ids = BTreeSet::new();
        let mut keys = BTreeSet::new();
        for (i, e) in entries.iter().enumerate() {
            let idx: u32 = std::str::from_utf8(&e.key)
                .map_err(|_| "Bad shortcut key".to_string())?
                .parse()
                .map_err(|_| "Bad shortcut index".to_string())?;
            keys.insert(idx);
            let Data::Object(fields) = &e.value else {
                unreachable!()
            };
            let existing_id = match get_field(fields, "appid")? {
                Some(Data::Raw(2, b)) if b.len() == 4 => {
                    Some(u32::from_le_bytes(b.as_slice().try_into().unwrap()))
                }
                None => None,
                _ => return Err("Invalid appid field type in shortcuts.vdf".into()),
            };
            if let Some(id) = existing_id {
                ids.insert(id);
            }
            let same_exe = matches!(
                get_field(fields, "Exe")?,
                Some(Data::Raw(1, b)) if b.eq_ignore_ascii_case(quoted_exe.as_bytes())
            );
            let same_name = matches!(
                get_field(fields, "AppName")?,
                Some(Data::Raw(1, b)) if b.eq_ignore_ascii_case(STEAM_APP_NAME.as_bytes())
            );
            if same_exe || same_name {
                found = Some((i, existing_id));
            }
        }

        let target_fields = match found {
            Some((idx, existing_id)) => {
                if let Some(id) = existing_id {
                    app_id = id;
                }
                let Data::Object(fields) = &mut entries[idx].value else {
                    unreachable!()
                };
                fields
            }
            None => {
                while ids.contains(&app_id) {
                    app_id = app_id.wrapping_add(1) | 0x8000_0000;
                }
                let next_key = (0u32..).find(|k| !keys.contains(k)).unwrap();
                entries.push(Node {
                    key: next_key.to_string().into_bytes(),
                    value: Data::Object(Vec::new()),
                });
                let Data::Object(fields) = &mut entries.last_mut().unwrap().value else {
                    unreachable!()
                };
                fields
            }
        };

        for (k, v) in [
            ("appid", int_val(app_id)),
            ("AppName", str_val(STEAM_APP_NAME)),
            ("Exe", str_val(&quoted_exe)),
            ("StartDir", str_val(&quoted_start)),
            ("LaunchOptions", str_val(&launch_opts)),
            ("icon", str_val(&icon_str)),
            ("ShortcutPath", str_val("")),
            ("IsHidden", int_val(0)),
            ("AllowDesktopConfig", int_val(1)),
            ("AllowOverlay", int_val(1)),
            ("OpenVR", int_val(0)),
            ("Devkit", int_val(0)),
            ("DevkitGameID", str_val("")),
            ("DevkitOverrideAppID", int_val(0)),
            ("LastPlayTime", int_val(0)),
            ("FlatpakAppID", str_val("")),
            ("tags", Data::Object(Vec::new())),
        ] {
            if get_field(target_fields, k)?.is_none()
                || matches!(k, "AppName" | "Exe" | "StartDir" | "LaunchOptions" | "icon")
            {
                put_field(target_fields, k, v);
            }
        }

        Ok(app_id)
    }

    #[cfg(test)]
    fn entry_count(&self) -> usize {
        match &self.nodes[0].value {
            Data::Object(entries) => entries.len(),
            _ => 0,
        }
    }

    #[cfg(test)]
    fn find_launch_options(&self, app_name: &str) -> Option<String> {
        let Data::Object(entries) = &self.nodes[0].value else {
            return None;
        };
        for e in entries {
            if let Data::Object(fields) = &e.value {
                let matched = matches!(
                    get_field(fields, "AppName").ok().flatten(),
                    Some(Data::Raw(1, b)) if b.eq_ignore_ascii_case(app_name.as_bytes())
                );
                if matched {
                    if let Some(Data::Raw(1, b)) =
                        get_field(fields, "LaunchOptions").ok().flatten()
                    {
                        return Some(String::from_utf8_lossy(b).into_owned());
                    }
                }
            }
        }
        None
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SteamInstall {
    pub root: PathBuf,
    pub accounts: Vec<u32>,
}

/// Discovers numeric Steam `userdata/<account_id>` accounts under `steam_root`.
pub fn discover_steam_accounts(steam_root: &Path) -> Vec<u32> {
    let userdata = steam_root.join("userdata");
    let Ok(entries) = fs::read_dir(&userdata) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            if let Ok(id) = entry.file_name().to_string_lossy().parse::<u32>() {
                if id > 0 {
                    out.push(id);
                }
            }
        }
    }
    out.sort_unstable();
    out
}

/// Discovers the local Steam installation path (HKCU registry + standard Windows fallback dirs).
pub fn discover_steam_install() -> Option<SteamInstall> {
    let mut candidates = Vec::new();
    #[cfg(windows)]
    {
        if let Some(reg_path) = query_steam_registry_path() {
            candidates.push(reg_path);
        }
    }
    candidates.push(PathBuf::from(r"C:\Program Files (x86)\Steam"));
    candidates.push(PathBuf::from(r"C:\Program Files\Steam"));

    for root in candidates {
        if root.join("userdata").is_dir() {
            let accounts = discover_steam_accounts(&root);
            if !accounts.is_empty() {
                return Some(SteamInstall { root, accounts });
            }
        }
    }
    None
}

#[cfg(windows)]
fn query_steam_registry_path() -> Option<PathBuf> {
    use windows::core::w;
    use windows::Win32::System::Registry::{
        RegCloseKey, RegOpenKeyExW, RegQueryValueExW, HKEY, HKEY_CURRENT_USER, KEY_READ, REG_SZ,
        REG_VALUE_TYPE,
    };

    let mut key = HKEY::default();
    let opened = unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            w!(r"Software\Valve\Steam"),
            Some(0),
            KEY_READ,
            &mut key,
        )
    };
    if opened.is_err() {
        return None;
    }
    struct KeyGuard(HKEY);
    impl Drop for KeyGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = RegCloseKey(self.0);
            }
        }
    }
    let _guard = KeyGuard(key);

    let mut kind = REG_VALUE_TYPE::default();
    let mut byte_len = 0u32;
    let first = unsafe {
        RegQueryValueExW(
            key,
            w!("SteamPath"),
            None,
            Some(&mut kind),
            None,
            Some(&mut byte_len),
        )
    };
    if first.is_err() || kind != REG_SZ || !(2..=8192).contains(&byte_len) {
        return None;
    }
    let mut buf = vec![0u16; (byte_len as usize).div_ceil(2)];
    let second = unsafe {
        RegQueryValueExW(
            key,
            w!("SteamPath"),
            None,
            Some(&mut kind),
            Some(buf.as_mut_ptr().cast()),
            Some(&mut byte_len),
        )
    };
    if second.is_err() {
        return None;
    }
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let path_str = String::from_utf16_lossy(&buf[..end]).trim().to_string();
    (!path_str.is_empty()).then(|| PathBuf::from(path_str.replace('/', "\\")))
}

/// Checks whether `steam.exe` is currently running via Win32 ToolHelp process snapshot.
#[cfg(windows)]
pub fn is_steam_running() -> bool {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
        TH32CS_SNAPPROCESS,
    };

    let Ok(snap) = (unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) }) else {
        return false;
    };
    struct SnapGuard(windows::Win32::Foundation::HANDLE);
    impl Drop for SnapGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
    let _guard = SnapGuard(snap);

    let mut entry = PROCESSENTRY32W {
        dwSize: size_of::<PROCESSENTRY32W>() as u32,
        ..Default::default()
    };
    if unsafe { Process32FirstW(snap, &mut entry) }.is_err() {
        return false;
    }
    loop {
        let len = entry
            .szExeFile
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(entry.szExeFile.len());
        let name = String::from_utf16_lossy(&entry.szExeFile[..len]);
        if name.eq_ignore_ascii_case("steam.exe") {
            return true;
        }
        if unsafe { Process32NextW(snap, &mut entry) }.is_err() {
            break;
        }
    }
    false
}

#[cfg(not(windows))]
pub fn is_steam_running() -> bool {
    false
}

fn write_atomic_bytes(dest: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let tmp = dest.with_extension(format!("vdf.tmp.{}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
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

/// Ensures embedded `design/M6.ico` is extracted into `<storage_dir>\M6.ico` for Steam icon use.
pub fn ensure_m6_icon(storage_dir: &Path) -> Result<PathBuf, String> {
    let icon_path = storage_dir.join("M6.ico");
    let icon_bytes: &[u8] = include_bytes!("../design/M6.ico");
    if icon_path.is_file() {
        if let Ok(cur) = fs::read(&icon_path) {
            if cur == icon_bytes {
                return Ok(icon_path);
            }
        }
    }
    write_atomic_bytes(&icon_path, icon_bytes)?;
    Ok(icon_path)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SteamShortcutReceipt {
    pub app_id: u32,
    pub vdf_path: PathBuf,
    pub backup_path: Option<PathBuf>,
}

/// Core testable Steam shortcut writer.
/// Refuses immediately if `steam_running == true`. Always creates a timestamped `.bak`
/// before atomic replacement of an existing `shortcuts.vdf`.
pub fn apply_steam_shortcut_with_check(
    steam_root: &Path,
    account_id: u32,
    launcher_exe: &Path,
    profile_name: &str,
    icon_path: &Path,
    steam_running: bool,
) -> Result<SteamShortcutReceipt, String> {
    if steam_running {
        return Err(
            "Close Steam first before updating shortcuts.vdf (M6 Launcher never force-kills Steam)."
                .into(),
        );
    }
    let config_dir = steam_root
        .join("userdata")
        .join(account_id.to_string())
        .join("config");
    fs::create_dir_all(&config_dir)
        .map_err(|e| format!("create {}: {e}", config_dir.display()))?;
    let vdf_path = config_dir.join("shortcuts.vdf");

    let (original_bytes, existed) = if vdf_path.is_file() {
        let b = fs::read(&vdf_path)
            .map_err(|e| format!("read {}: {e}", vdf_path.display()))?;
        (b, true)
    } else {
        (EMPTY_SHORTCUTS_VDF.to_vec(), false)
    };

    let mut doc = VdfDoc::parse(&original_bytes)?;
    let app_id = doc.upsert_m6(launcher_exe, profile_name, icon_path)?;
    let updated_bytes = doc.encode();

    // Verify round-trip parse before touching disk.
    let _verify = VdfDoc::parse(&updated_bytes)?;

    let backup_path = if existed {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let ts = format_utc_timestamp(secs);
        let mut bak = config_dir.join(format!("shortcuts.vdf.{ts}.bak"));
        let mut suffix = 1u32;
        while bak.exists() {
            bak = config_dir.join(format!("shortcuts.vdf.{ts}-{suffix}.bak"));
            suffix += 1;
        }
        write_atomic_bytes(&bak, &original_bytes)?;
        Some(bak)
    } else {
        None
    };

    write_atomic_bytes(&vdf_path, &updated_bytes)?;

    Ok(SteamShortcutReceipt {
        app_id,
        vdf_path,
        backup_path,
    })
}

/// Live entry point called by the Create Shortcut modal after explicit user confirmation.
pub fn apply_steam_shortcut(
    steam_root: &Path,
    account_id: u32,
    storage_dir: &Path,
    profile_name: &str,
) -> Result<SteamShortcutReceipt, String> {
    let exe = std::env::current_exe().map_err(|e| format!("locate current exe: {e}"))?;
    let icon = ensure_m6_icon(storage_dir)?;
    apply_steam_shortcut_with_check(
        steam_root,
        account_id,
        &exe,
        profile_name,
        &icon,
        is_steam_running(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_existing_vdf() -> Vec<u8> {
        let other = Node {
            key: b"0".to_vec(),
            value: Data::Object(vec![
                Node {
                    key: b"appid".to_vec(),
                    value: int_val(0x8123_4567),
                },
                Node {
                    key: b"AppName".to_vec(),
                    value: str_val("Other Non-Steam App"),
                },
                Node {
                    key: b"Exe".to_vec(),
                    value: str_val(r#""C:\Games\Other\game.exe""#),
                },
                Node {
                    key: b"LaunchOptions".to_vec(),
                    value: str_val("-windowed"),
                },
            ]),
        };
        let doc = VdfDoc {
            nodes: vec![Node {
                key: b"shortcuts".to_vec(),
                value: Data::Object(vec![other]),
            }],
        };
        doc.encode()
    }

    #[test]
    fn steam_vdf_roundtrip_creates_bak_and_refuses_when_steam_running() {
        let root = std::env::temp_dir().join(format!("m6_steam_vdf_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let config_dir = root.join("userdata").join("12345678").join("config");
        fs::create_dir_all(&config_dir).unwrap();
        let vdf_path = config_dir.join("shortcuts.vdf");
        let seed = sample_existing_vdf();
        fs::write(&vdf_path, &seed).unwrap();

        let fake_exe = root.join("m6-launcher.exe");
        let fake_icon = root.join("M6.ico");

        // 1. Refuses write cleanly when steam_running == true; leaves vdf untouched.
        let err = apply_steam_shortcut_with_check(
            &root,
            12345678,
            &fake_exe,
            "Series S Canonical",
            &fake_icon,
            true,
        )
        .unwrap_err();
        assert!(err.contains("Close Steam first"), "{err}");
        assert_eq!(fs::read(&vdf_path).unwrap(), seed);

        // 2. When Steam is closed: writes timestamped .bak and adds entry preserving existing app.
        let r1 = apply_steam_shortcut_with_check(
            &root,
            12345678,
            &fake_exe,
            "Series S Canonical",
            &fake_icon,
            false,
        )
        .unwrap();
        let bak1 = r1.backup_path.expect("backup created for existing vdf");
        assert!(bak1.is_file());
        assert_eq!(fs::read(&bak1).unwrap(), seed);

        let parsed1 = VdfDoc::parse(&fs::read(&vdf_path).unwrap()).unwrap();
        assert_eq!(parsed1.entry_count(), 2);
        assert_eq!(
            parsed1.find_launch_options("Other Non-Steam App").as_deref(),
            Some("-windowed")
        );
        assert_eq!(
            parsed1.find_launch_options(STEAM_APP_NAME).as_deref(),
            Some("--play --profile \"Series S Canonical\"")
        );

        // 3. Second update modifies the same entry in-place (count stays 2) and updates profile arg.
        let r2 = apply_steam_shortcut_with_check(
            &root,
            12345678,
            &fake_exe,
            "Balanced",
            &fake_icon,
            false,
        )
        .unwrap();
        assert_eq!(r2.app_id, r1.app_id);
        let parsed2 = VdfDoc::parse(&fs::read(&vdf_path).unwrap()).unwrap();
        assert_eq!(parsed2.entry_count(), 2);
        assert_eq!(
            parsed2.find_launch_options(STEAM_APP_NAME).as_deref(),
            Some("--play --profile \"Balanced\"")
        );

        assert_eq!(discover_steam_accounts(&root), vec![12345678]);
        let _ = fs::remove_dir_all(&root);
    }
}
