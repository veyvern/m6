//! Atomic persistence for controller preferences and key bindings
//! (`%LOCALAPPDATA%\m6-launcher\controls.json`), plus duplicate-key conflict detection.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use eframe::egui::Key;
use serde::{Deserialize, Serialize};

const CONTROLS_FILE: &str = "controls.json";
const MAX_CONTROLS_BYTES: usize = 64 * 1024;

pub const PROMPT_STYLES: [&str; 4] = ["Auto", "Xbox", "PlayStation", "KB + M"];

pub const GROUPS: [&str; 6] = [
    "All",
    "Movement",
    "Camera",
    "Combat",
    "Vehicle",
    "UI / Overlay",
];

pub const BINDINGS: [(usize, &str, Key); 12] = [
    (1, "Move forward", Key::W),
    (1, "Move back", Key::S),
    (1, "Move left", Key::A),
    (1, "Move right", Key::D),
    (2, "Change camera", Key::V),
    (2, "Look behind", Key::C),
    (3, "Reload", Key::R),
    (3, "Take cover", Key::Q),
    (4, "Enter / exit", Key::F),
    (4, "Handbrake", Key::Space),
    (5, "Map", Key::M),
    (5, "Toggle overlay", Key::F10),
];

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlsConfig {
    /// 0 = Auto, 1 = Xbox, 2 = PlayStation, 3 = KB + M
    pub prompt_style: usize,
    /// Offsets relative to defaults: [left_sens (-100..=100), right_sens (-100..=100),
    /// left_curve (-50..=50), right_curve (-50..=50)].
    pub sticks: [i32; 4],
    pub menu_mouse: bool,
    /// Action label -> egui `Key::name()` string for non-default overrides only.
    pub overrides: BTreeMap<String, String>,
}

impl ControlsConfig {
    pub fn sanitize(&mut self) {
        if self.prompt_style >= PROMPT_STYLES.len() {
            self.prompt_style = 0;
        }
        self.sticks[0] = self.sticks[0].clamp(-100, 100);
        self.sticks[1] = self.sticks[1].clamp(-100, 100);
        self.sticks[2] = self.sticks[2].clamp(-50, 50);
        self.sticks[3] = self.sticks[3].clamp(-50, 50);
        self.overrides.retain(|action, key_name| {
            BINDINGS.iter().any(|(_, a, _)| *a == action) && Key::from_name(key_name).is_some()
        });
    }

    /// Exact value for `m6.exe`'s `M6_PROMPTS` (`LARP_PROMPTS`) environment variable.
    pub fn prompt_env_value(&self) -> &'static str {
        match self.prompt_style {
            1 => "xbox",
            2 => "playstation",
            3 => "keys",
            _ => "auto",
        }
    }

    /// True when any keybind override or look-sensitivity offset should be synced to `Larp\controls.ini`.
    pub fn has_controls_ini_overrides(&self) -> bool {
        self.sticks[1] != 0
            || self
                .overrides
                .keys()
                .any(|action| controls_ini_key(action).is_some())
    }

    pub fn to_override_array(&self) -> [Option<Key>; BINDINGS.len()] {
        std::array::from_fn(|i| {
            self.overrides
                .get(BINDINGS[i].1)
                .and_then(|name| Key::from_name(name))
        })
    }

    pub fn from_ui(
        prompt_style: usize,
        sticks: [i32; 4],
        menu_mouse: bool,
        overrides: &[Option<Key>; BINDINGS.len()],
    ) -> Self {
        let mut map = BTreeMap::new();
        for (i, ov) in overrides.iter().enumerate() {
            if let Some(key) = ov {
                if *key != BINDINGS[i].2 {
                    map.insert(BINDINGS[i].1.to_string(), key.name().to_string());
                }
            }
        }
        let mut cfg = Self {
            prompt_style,
            sticks,
            menu_mouse,
            overrides: map,
        };
        cfg.sanitize();
        cfg
    }
}

pub fn effective_key(overrides: &[Option<Key>; BINDINGS.len()], index: usize) -> Key {
    overrides[index].unwrap_or(BINDINGS[index].2)
}

pub fn has_duplicate_binding(overrides: &[Option<Key>; BINDINGS.len()], index: usize) -> bool {
    let target = effective_key(overrides, index);
    (0..BINDINGS.len()).any(|j| j != index && effective_key(overrides, j) == target)
}

#[cfg(test)]
pub fn duplicate_indices(overrides: &[Option<Key>; BINDINGS.len()]) -> Vec<usize> {
    (0..BINDINGS.len())
        .filter(|&i| has_duplicate_binding(overrides, i))
        .collect()
}

pub fn load_controls(storage_dir: &Path) -> ControlsConfig {
    let path = storage_dir.join(CONTROLS_FILE);
    let Ok(bytes) = fs::read(&path) else {
        return ControlsConfig::default();
    };
    if bytes.len() > MAX_CONTROLS_BYTES {
        return ControlsConfig::default();
    }
    let mut cfg: ControlsConfig = serde_json::from_slice(&bytes).unwrap_or_default();
    cfg.sanitize();
    cfg
}

pub fn save_controls(storage_dir: &Path, cfg: &ControlsConfig) -> Result<(), String> {
    let mut clean = cfg.clone();
    clean.sanitize();
    let bytes =
        serde_json::to_vec_pretty(&clean).map_err(|e| format!("encode controls.json: {e}"))?;
    if bytes.len() > MAX_CONTROLS_BYTES {
        return Err("controls.json exceeds 64 KiB.".into());
    }
    fs::create_dir_all(storage_dir)
        .map_err(|e| format!("create {}: {e}", storage_dir.display()))?;
    let dest = storage_dir.join(CONTROLS_FILE);
    let tmp = dest.with_extension(format!("json.tmp.{}", std::process::id()));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write temp controls.json: {e}"));
    }
    if let Err(e) = fs::rename(&tmp, &dest) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("commit controls.json: {e}"));
    }
    Ok(())
}

/// Maps launcher binding labels to exact `m6.exe` `controls.ini` keys.
pub fn controls_ini_key(action: &str) -> Option<&'static str> {
    match action {
        "Move forward" => Some("move_up"),
        "Move back" => Some("move_down"),
        "Move left" => Some("move_left"),
        "Move right" => Some("move_right"),
        "Change camera" => Some("view"),
        "Look behind" => Some("look_behind"),
        "Reload" => Some("reload"),
        "Take cover" => Some("cover"),
        "Enter / exit" => Some("enter_vehicle"),
        "Handbrake" => Some("handbrake"),
        "Map" => Some("map"),
        _ => None,
    }
}

/// Converts an `egui::Key` to the token syntax accepted by `m6.exe`'s `controls.ini` parser.
pub fn egui_key_to_controls_ini(key: Key) -> String {
    match key {
        Key::Space => "SPACE".into(),
        Key::Enter => "ENTER".into(),
        Key::Escape => "ESC".into(),
        Key::Tab => "TAB".into(),
        Key::Backspace => "BACKSPACE".into(),
        Key::ArrowUp => "UP".into(),
        Key::ArrowDown => "DOWN".into(),
        Key::ArrowLeft => "LEFT".into(),
        Key::ArrowRight => "RIGHT".into(),
        Key::Insert => "INSERT".into(),
        Key::Delete => "DELETE".into(),
        Key::Home => "HOME".into(),
        Key::End => "END".into(),
        Key::PageUp => "PAGEUP".into(),
        Key::PageDown => "PAGEDOWN".into(),
        other => other.name().to_ascii_uppercase(),
    }
}

/// Non-destructively merges overridden keybinds and look sensitivity into `controls.ini` text,
/// preserving all comments, blank lines, and untouched bindings.
pub fn merge_controls_ini(existing: &str, cfg: &ControlsConfig) -> String {
    let mut updates: BTreeMap<&'static str, String> = BTreeMap::new();
    if cfg.sticks[1] != 0 {
        let sens = ((100 + cfg.sticks[1]) as f32 / 100.0).clamp(0.10, 2.00);
        updates.insert("sensitivity", format!("{sens:.2}"));
    }
    for (action, key_name) in &cfg.overrides {
        if let (Some(ini_key), Some(key)) = (controls_ini_key(action), Key::from_name(key_name)) {
            updates.insert(ini_key, egui_key_to_controls_ini(key));
        }
    }
    if updates.is_empty() {
        return existing.to_string();
    }

    let eol = if existing.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let had_trailing = existing.ends_with('\n');
    let mut lines: Vec<String> = if existing.is_empty() {
        Vec::new()
    } else {
        existing
            .split('\n')
            .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
            .collect()
    };
    if had_trailing && lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }

    let mut seen = std::collections::BTreeSet::new();
    for line in &mut lines {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        if let Some((k, _)) = line.split_once('=') {
            let key = k.trim();
            if let Some((&ini_k, val)) = updates
                .iter()
                .find(|(uk, _)| uk.eq_ignore_ascii_case(key))
            {
                *line = format!("{ini_k} = {val}");
                seen.insert(ini_k);
            }
        }
    }
    for (ini_k, val) in updates {
        if !seen.contains(ini_k) {
            lines.push(format!("{ini_k} = {val}"));
        }
    }

    let mut out = lines.join(eol);
    if !out.is_empty() && (had_trailing || existing.is_empty()) {
        out.push_str(eol);
    }
    out
}

/// Atomically merges launcher control overrides into `Larp\controls.ini` (no-op when untouched).
pub fn write_controls_ini_atomic(path: &Path, cfg: &ControlsConfig) -> Result<(), String> {
    if !cfg.has_controls_ini_overrides() {
        return Ok(());
    }
    let existing = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(format!("read controls.ini: {e}")),
    };
    let merged = merge_controls_ini(&existing, cfg);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("ini.tmp.{}", std::process::id()));
    let res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(merged.as_bytes())?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write temp controls.ini: {e}"));
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("commit controls.ini: {e}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controls_json_atomic_roundtrip_and_duplicate_detection() {
        let root = std::env::temp_dir().join(format!("m6_controls_io_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        // Missing file loads clean defaults with zero duplicates.
        let def = load_controls(&root);
        assert_eq!(def, ControlsConfig::default());
        assert!(duplicate_indices(&def.to_override_array()).is_empty());

        // Set custom prompt, sticks, mouse, and duplicate binding (Move forward -> S).
        let mut ov = [None; BINDINGS.len()];
        ov[0] = Some(Key::S);
        ov[6] = Some(Key::E);
        assert_eq!(duplicate_indices(&ov), vec![0, 1]);

        let cfg = ControlsConfig::from_ui(2, [25, -20, 10, -15], true, &ov);
        save_controls(&root, &cfg).unwrap();
        let loaded = load_controls(&root);
        assert_eq!(loaded, cfg);
        assert_eq!(loaded.prompt_style, 2);
        assert_eq!(loaded.sticks, [25, -20, 10, -15]);
        assert!(loaded.menu_mouse);
        let loaded_ov = loaded.to_override_array();
        assert_eq!(effective_key(&loaded_ov, 0), Key::S);
        assert_eq!(effective_key(&loaded_ov, 6), Key::E);
        assert_eq!(duplicate_indices(&loaded_ov), vec![0, 1]);

        // Reset defaults clears overrides and persists cleanly.
        let reset = ControlsConfig::default();
        save_controls(&root, &reset).unwrap();
        let after = load_controls(&root);
        assert_eq!(after, ControlsConfig::default());
        assert!(duplicate_indices(&after.to_override_array()).is_empty());

        // Prompt style env values match m6.exe LARP_PROMPTS contract.
        for (idx, want) in [(0, "auto"), (1, "xbox"), (2, "playstation"), (3, "keys")] {
            let c = ControlsConfig {
                prompt_style: idx,
                ..Default::default()
            };
            assert_eq!(c.prompt_env_value(), want);
        }

        // Atomic controls.ini merge preserves comments/unknown keys and writes overrides cleanly.
        let ini_path = root.join("controls.ini");
        fs::write(
            &ini_path,
            "# Keep comment\nmove_up = W\nreload = CTRL\nweapon_wheel = TAB\n",
        )
        .unwrap();
        // Default config does not touch controls.ini.
        write_controls_ini_atomic(&ini_path, &ControlsConfig::default()).unwrap();
        assert_eq!(
            fs::read_to_string(&ini_path).unwrap(),
            "# Keep comment\nmove_up = W\nreload = CTRL\nweapon_wheel = TAB\n"
        );
        // Non-default overrides update in place and append missing keys.
        let mut ov2 = [None; BINDINGS.len()];
        ov2[0] = Some(Key::ArrowUp);
        ov2[6] = Some(Key::E);
        ov2[10] = Some(Key::Tab);
        let cfg2 = ControlsConfig::from_ui(2, [0, 25, 0, 0], false, &ov2);
        write_controls_ini_atomic(&ini_path, &cfg2).unwrap();
        let merged = fs::read_to_string(&ini_path).unwrap();
        assert!(merged.contains("# Keep comment\n"));
        assert!(merged.contains("move_up = UP\n"));
        assert!(merged.contains("reload = E\n"));
        assert!(merged.contains("map = TAB\n"));
        assert!(merged.contains("sensitivity = 1.25\n"));
        assert!(merged.contains("weapon_wheel = TAB\n"));

        let _ = fs::remove_dir_all(&root);
    }
}
