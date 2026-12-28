use std::path::{Path, PathBuf};

use super::*;
use crate::controls_io::{
    effective_key, has_duplicate_binding, load_controls, save_controls, write_controls_ini_atomic,
    ControlsConfig, BINDINGS, GROUPS, PROMPT_STYLES,
};
use crate::logs::{
    compare_summaries, export_diagnostic_zip, parse_playlog_file, parse_playlog_text,
    pick_local_file, PlaylogSummary, PreflightSnapshot,
};
use crate::mods_io::{
    detect_runtime_dll_dirs, list_dll_backups, open_folder_in_explorer, read_pe_version,
    resolve_primary_mods_dir, resolve_shader_replace_dir, rollback_local_dll, scan_loose_asi,
    scan_shader_replace, set_loose_asi_enabled, set_shader_replace_enabled, swap_local_dll,
    DetectedDllDirs, DllBackupInfo, ToggleInventory, UPSCALER_DLLS,
};
use crate::nv_preflight::{
    query_shader_heap, start_apply_shader_heap, HeapApplyJob, HeapApplyOutcome, HeapSeverity,
    ShaderHeapStatus,
};
use crate::overlays_io::{
    detect_reshade, load_uw_options, load_visual_tweaks, save_visual_tweaks,
    set_reshade_dll_enabled, write_reshade_preset_atomic, write_uw_options_atomic, ReShadeStatus,
    UwOptions, VisualTweaks,
};
use crate::profiles_io::find_sibling_release_m6;
use crate::shortcuts::{
    create_desktop_shortcut, create_start_menu_shortcut, format_quick_launch_command,
    quick_launch_args, remove_start_menu_shortcut, start_menu_shortcut_path,
};
use crate::steam_shortcut::{apply_steam_shortcut, is_steam_running, SteamInstall};

const GREEN: Color32 = rgb(0x87d6b1);
const AMBER: Color32 = rgb(0xf3bf76);
const RED: Color32 = rgb(0xff777e);
const DLLS: [&str; 3] = UPSCALER_DLLS;
const BINARIES: [&str; 3] = ["Installed m6.exe", "Local release build", "Custom path…"];

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Preview {
    Shortcut,
    Compare,
    Export,
    Folder,
    Swap(usize),
    Rollback(usize),
    Log,
    Ultrawide,
    ReShade,
}

impl Preview {
    pub(super) fn title(self) -> &'static str {
        match self {
            Self::Shortcut => "Create shortcut",
            Self::Compare => "Compare two playlogs",
            Self::Export => "Export diagnostic ZIP",
            Self::Folder => "Open folder",
            Self::Swap(_) => "Swap local DLL",
            Self::Rollback(_) => "Rollback DLL",
            Self::Log => "Last run log",
            Self::Ultrawide => "Ultrawide (uw-options.ini)",
            Self::ReShade => "Local ReShade preset",
        }
    }
}

#[derive(Default)]
pub(super) struct Binary {
    pub(super) hash: String,
    pub(super) detail: String,
}

pub(super) fn modified(path: &Path) -> String {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or_else(
            || "Unavailable".into(),
            |d| saves::format_human_time(d.as_secs()),
        )
}

#[derive(Default)]
pub(super) struct System {
    nv_heap: ShaderHeapStatus,
    commit: Option<f32>,
    free: Option<f32>,
    ac: Option<bool>,
}

#[derive(Default)]
pub(super) struct Tools {
    system: System,
    pub(super) installed_date: String,
    pub(super) last_run: PlaylogSummary,
    dlls: [Binary; 3],
    dll_backups: [Vec<DllBackupInfo>; 3],
    shader_inv: ToggleInventory,
    asi_inv: ToggleInventory,
    pub(super) binary: usize,
    inspected: Binary,
    custom_path: String,
    shortcut: usize,
    mods: [bool; 8],
    prompt: usize,
    sticks: [i32; 4],
    mouse: bool,
    group: usize,
    overrides: [Option<Key>; BINDINGS.len()],
    pub(super) listening: Option<usize>,
    pub(super) compare: [usize; 2],
    compare_paths: [String; 2],
    compare_summaries: [Option<PlaylogSummary>; 2],
    last_export_path: Option<PathBuf>,
    steam_install: Option<SteamInstall>,
    steam_account_idx: usize,
    pub(super) steam_confirm: bool,
    steam_running: bool,
    pub(super) detected_dlls: DetectedDllDirs,
    uw_options: UwOptions,
    reshade: ReShadeStatus,
    reshade_preset_input: String,
    heap_apply_job: Option<HeapApplyJob>,
    heap_apply_note: Option<(String, Color32)>,
}

pub(super) struct ModsSnapshot {
    pub shader_inv: ToggleInventory,
    pub asi_inv: ToggleInventory,
    pub detected_dlls: DetectedDllDirs,
    pub dlls: [Binary; 3],
    pub dll_backups: [Vec<DllBackupInfo>; 3],
    pub uw_options: UwOptions,
    pub reshade: ReShadeStatus,
}

impl Tools {
    pub(super) fn query_system_snapshot(m6_exe: &Path) -> System {
        let exe_name = m6_exe
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("m6.exe");
        let mut sys = System {
            nv_heap: query_shader_heap(exe_name),
            ..Default::default()
        };
        #[cfg(windows)]
        {
            use windows::Win32::System::{
                Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS},
                ProcessStatus::{GetPerformanceInfo, PERFORMANCE_INFORMATION},
            };
            let mut m = PERFORMANCE_INFORMATION::default();
            let mut power = SYSTEM_POWER_STATUS::default();
            // Both APIs write only the provided stack buffers.
            let mem =
                unsafe { GetPerformanceInfo(&mut m, size_of::<PERFORMANCE_INFORMATION>() as u32) }
                    .is_ok();
            let gib = |pages: usize| pages as f32 * m.PageSize as f32 / 1073741824.;
            sys.commit = mem.then(|| gib(m.CommitLimit.saturating_sub(m.CommitTotal)));
            sys.free = mem.then(|| gib(m.PhysicalAvailable));
            sys.ac = (unsafe { GetSystemPowerStatus(&mut power) }.is_ok()
                && power.ACLineStatus <= 1)
                .then_some(power.ACLineStatus == 1);
        }
        sys
    }

    pub(super) fn apply_system_snapshot(&mut self, sys: System) {
        self.system = sys;
    }

    pub(super) fn read_system(&mut self, m6_exe: &Path) {
        self.system = Self::query_system_snapshot(m6_exe);
    }

    pub(super) fn read_last_run(&mut self, playlog_path: Option<&Path>) {
        self.last_run = match playlog_path {
            Some(p) if p.is_file() => parse_playlog_file(p).unwrap_or_default(),
            _ => PlaylogSummary::default(),
        };
    }

    pub(super) fn query_mods_snapshot(
        bin: &Path,
        game_dir: &Path,
        storage_dir: &Path,
    ) -> ModsSnapshot {
        let shader_inv = scan_shader_replace(bin);
        let asi_inv = scan_loose_asi(bin);
        let detected_dlls = detect_runtime_dll_dirs(bin, game_dir);
        let dlls = std::array::from_fn(|i| {
            let Some((ref path, src)) = detected_dlls.dlss_resolved[i] else {
                return Binary::default();
            };
            let ver = read_pe_version(path).unwrap_or_else(|| "Unknown version".into());
            Binary {
                detail: if src == "bin/dlss" {
                    ver
                } else {
                    format!("{ver} · {src}")
                },
                hash: saves::sha256_file(path).unwrap_or_else(|_| "Unreadable".into()),
            }
        });
        let dll_backups = DLLS.map(|name| list_dll_backups(storage_dir, name));
        let uw_options = load_uw_options(&bin.join("uw-options.ini"));
        let reshade = detect_reshade(bin);
        ModsSnapshot {
            shader_inv,
            asi_inv,
            detected_dlls,
            dlls,
            dll_backups,
            uw_options,
            reshade,
        }
    }

    pub(super) fn apply_mods_snapshot(&mut self, snap: ModsSnapshot) {
        self.shader_inv = snap.shader_inv;
        self.asi_inv = snap.asi_inv;
        self.mods[0] = self.shader_inv.enabled();
        self.mods[1] = self.asi_inv.enabled();
        self.detected_dlls = snap.detected_dlls;
        self.dlls = snap.dlls;
        self.dll_backups = snap.dll_backups;
        self.uw_options = snap.uw_options;
        self.reshade = snap.reshade;
        self.reshade_preset_input = self.reshade.preset_path.clone();
    }

    #[cfg(test)]
    pub(super) fn read_dlls(&mut self, bin: &Path, game_dir: &Path) {
        self.detected_dlls = detect_runtime_dll_dirs(bin, game_dir);
        self.dlls = std::array::from_fn(|i| {
            let Some((ref path, src)) = self.detected_dlls.dlss_resolved[i] else {
                return Binary::default();
            };
            let ver = read_pe_version(path).unwrap_or_else(|| "Unknown version".into());
            Binary {
                detail: if src == "bin/dlss" {
                    ver
                } else {
                    format!("{ver} · {src}")
                },
                hash: saves::sha256_file(path).unwrap_or_else(|_| "Unreadable".into()),
            }
        });
    }

    /// Returns a short UI pill label when a live M6 feature needs a local DLL that is currently absent.
    pub(super) fn missing_dll_notice(&self, live_io: bool, key: &str) -> Option<&'static str> {
        if !live_io {
            return None;
        }
        match key {
            "ray_reconstruction" if self.dlls[2].hash.is_empty() => Some("Needs nvngx_dlssd.dll"),
            "frame_warp" if self.detected_dlls.latewarp_dir.is_none() => {
                Some("Needs nvngx_latewarp.dll")
            }
            _ => None,
        }
    }

    pub(super) fn refresh_mods(&mut self, bin: &Path, game_dir: &Path, storage_dir: &Path) {
        let snap = Self::query_mods_snapshot(bin, game_dir, storage_dir);
        self.apply_mods_snapshot(snap);
    }

    pub(super) fn apply_steam_snapshot(
        &mut self,
        steam_install: Option<SteamInstall>,
        steam_running: bool,
    ) {
        self.steam_install = steam_install;
        self.steam_running = steam_running;
        self.steam_account_idx = 0;
        self.steam_confirm = false;
    }

    pub(super) fn load_visual_tweaks_from(&mut self, storage_dir: &Path) {
        let vt = load_visual_tweaks(storage_dir);
        self.mods[2] = vt.depth_of_field;
        self.mods[3] = vt.vignette;
        self.mods[4] = vt.heat_haze;
        self.mods[5] = vt.rain_fix;
        self.mods[6] = vt.ultrawide;
        self.mods[7] = vt.reshade_preset;
    }

    pub(super) fn visual_tweaks(&self) -> VisualTweaks {
        VisualTweaks {
            depth_of_field: self.mods[2],
            vignette: self.mods[3],
            heat_haze: self.mods[4],
            rain_fix: self.mods[5],
            ultrawide: self.mods[6],
            reshade_preset: self.mods[7],
        }
    }

    pub(super) fn load_controls_from(&mut self, storage_dir: &Path) {
        let cfg = load_controls(storage_dir);
        self.prompt = cfg.prompt_style;
        self.sticks = cfg.sticks;
        self.mouse = cfg.menu_mouse;
        self.overrides = cfg.to_override_array();
    }

    pub(super) fn controls_config(&self) -> ControlsConfig {
        ControlsConfig::from_ui(self.prompt, self.sticks, self.mouse, &self.overrides)
    }

    pub(super) fn persist_controls(&self, storage_dir: &Path, larp_root: &Path) -> Result<bool, String> {
        let cfg = self.controls_config();
        save_controls(storage_dir, &cfg)?;
        if cfg.has_controls_ini_overrides() {
            write_controls_ini_atomic(&larp_root.join("controls.ini"), &cfg)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn key(&self, i: usize) -> Key {
        effective_key(&self.overrides, i)
    }

    fn duplicate(&self, i: usize) -> bool {
        has_duplicate_binding(&self.overrides, i)
    }

    pub(super) fn seed_compare_log_a(&mut self, playlog_path: Option<&Path>) {
        if self.compare_paths[0].is_empty() {
            if let Some(p) = playlog_path.filter(|p| p.is_file()) {
                self.compare_paths[0] = p.to_string_lossy().into_owned();
                self.compare_summaries[0] = parse_playlog_file(p).ok();
            }
        }
    }
}

fn conflicts(p: &Profile, gpu: &GpuInfo) -> Vec<&'static str> {
    let mut warnings = Vec::new();
    if p["frame_generator"] == "dlss" && p["frame_generation"] != "off" && p["reflex"] == "off" {
        warnings.push("DLSS frame generation is active with Reflex off.");
    }
    if gpu.live && pools(p) > gpu.budget_gib {
        warnings.push("Stream budget and kept mips exceed the DXGI budget.");
    }
    if gpu.live
        && p["console"] == "series-x"
        && p["texture_detail"] == "full"
        && gpu.dedicated_gib > 0.
        && gpu.dedicated_gib <= 6.
    {
        warnings.push("Series X with full textures may exceed 6 GiB of VRAM.");
    }
    warnings
}

fn pill(p: &Painter, r: Rect, s: &str, c: Color32) {
    p.rect_filled(
        r,
        11,
        if c == GREEN {
            rgb(0x1d302a)
        } else if c == AMBER {
            rgb(0x372d23)
        } else if c == RED {
            rgb(0x42252c)
        } else {
            rgb(0x2b2b34)
        },
    );
    p.text(
        r.center(),
        Align2::CENTER_CENTER,
        s,
        FontId::proportional(12.),
        c,
    );
}

fn toggle(ui: &Ui, r: Rect, title: &str, on: &mut bool) -> bool {
    let resp = hit(ui, r, title);
    let mut changed = false;
    if resp.clicked() {
        *on = !*on;
        changed = true;
    }
    let hov_t = anim_bool(ui, resp.id.with("lbl_hov"), resp.hovered(), 0.14);
    let p = ui.painter();
    let cy = r.center().y;
    label(
        p,
        r.left(),
        cy,
        15.,
        true,
        lerp_color(FG, ACCENT, hov_t),
        title,
    );
    let track = rect(r.right() - 38., cy - 11., 38., 22.);
    draw_toggle_switch(ui, p, resp.id, track, *on, resp.hovered());
    changed
}

fn select(ui: &mut Ui, r: Rect, id: &str, choices: &[&str], index: &mut usize) -> bool {
    let resp = hit(ui, r, id);
    let open = ui.memory(|m| m.is_popup_open(resp.id.with("menu")));
    let p = ui.painter().clone();
    let truncated =
        draw_dropdown_trigger(ui, &p, resp.id, r, choices[*index], resp.hovered(), open, 7);
    let resp = if truncated {
        resp.on_hover_text(choices[*index])
    } else {
        resp
    };
    let menu_w = dropdown_menu_width(ui, r.width(), choices.iter().copied());
    let old = *index;
    menu(ui, &resp, choices.len(), menu_w, false, |ui, w| {
        for (i, c) in choices.iter().enumerate() {
            if dropdown_item(ui, w, *index == i, c).clicked() {
                *index = i;
                ui.memory_mut(|m| m.close_popup());
            }
        }
    });
    old != *index
}

fn fmt_opt(v: Option<f32>, suffix: &str, decimals: usize) -> String {
    match v {
        Some(n) if suffix.is_empty() => format!("{n:.decimals$}"),
        Some(n) => format!("{n:.decimals$} {suffix}"),
        None => "—".into(),
    }
}

impl Launcher {
    fn checks(&self) -> [(&'static str, String, Color32); 5] {
        let mem = |name, free: Option<f32>, min: f32| match free {
            Some(n) => (
                name,
                format!("{n:.2} GiB free"),
                if n < min { RED } else { GREEN },
            ),
            None => (name, "Unavailable".into(), AMBER),
        };
        let s = &self.tools.system;
        let gpu = &self.gpu;
        let (heap_text, heap_sev) = s.nv_heap.classify();
        let heap_color = match heap_sev {
            HeapSeverity::Good => GREEN,
            HeapSeverity::Warn => AMBER,
            HeapSeverity::Muted => MUTED,
        };
        [
            ("NVIDIA Shader Heap   /   0x001ABC0F", heap_text, heap_color),
            mem("Commit / pagefile headroom   ≥ 4 GiB", s.commit, 4.),
            mem("Free RAM   ≥ 1 GiB", s.free, 1.),
            (
                "AC power",
                match s.ac {
                    Some(true) => "Connected",
                    Some(false) => "On battery",
                    None => "Unknown",
                }
                .into(),
                if s.ac == Some(true) { GREEN } else { AMBER },
            ),
            (
                "DXGI VRAM budget",
                if gpu.live {
                    format!("{:.2} / {:.2} GiB", pools(&self.profile), gpu.budget_gib)
                } else {
                    "Unavailable".into()
                },
                if !gpu.live {
                    AMBER
                } else if pools(&self.profile) > gpu.budget_gib {
                    RED
                } else {
                    GREEN
                },
            ),
        ]
    }

    pub(super) fn advisor(&mut self, ui: &Ui, x: f32, y: f32, w: f32) -> f32 {
        let p = ui.painter();
        let warnings = conflicts(&self.profile, &self.gpu);
        let checks = self.checks();
        let critical = checks.iter().any(|r| r.2 == RED);
        let all_green = checks.iter().all(|r| r.2 == GREEN) && warnings.is_empty();
        let heap_warn = matches!(
            self.tools.system.nv_heap,
            ShaderHeapStatus::Unset | ShaderHeapStatus::Configured { mib: 0..1024, .. }
        );
        let warning = critical
            || self.tools.system.ac == Some(false)
            || heap_warn
            || !warnings.is_empty();
        let c = if critical {
            RED
        } else if warning {
            AMBER
        } else if all_green {
            GREEN
        } else {
            MUTED
        };
        let height = 34. + 24. * warnings.len() as f32;
        let r = rect(x, y, w, height);
        let response = hit(ui, r, "System preflight");
        if warning {
            p.rect_filled(r, 8, rgb(0x292421));
        }
        p.circle_filled(pos2(x + 13., y + 17.), 4., c);
        let state = if critical {
            "Check memory limits"
        } else if warning {
            "Warning"
        } else if all_green {
            "Ready"
        } else {
            "Partial checks"
        };
        label(
            p,
            x + 27.,
            y + 17.,
            13.,
            true,
            c,
            format!("System preflight   /   {state}"),
        );
        for (i, msg) in warnings.iter().enumerate() {
            label(p, x + 27., y + 38. + 24. * i as f32, 13., false, FG, msg);
        }
        label(
            p,
            r.right() - 97.,
            y + 17.,
            13.,
            true,
            if response.hovered() { FG } else { ACCENT },
            "Hardware  ›",
        );
        if response.clicked() {
            self.switch_tab(4, ui.input(|i| i.time));
            if self.live_io {
                self.tools.read_system(&self.paths.m6_exe);
                self.gpu = query_gpu_info();
            }
        }
        r.bottom()
    }

    pub(super) fn preflight(&mut self, ui: &Ui, x: f32, y: f32, w: f32) -> f32 {
        if let Some(outcome) = self.tools.heap_apply_job.as_ref().and_then(HeapApplyJob::poll) {
            self.tools.heap_apply_job = None;
            match outcome {
                HeapApplyOutcome::Applied(mb) => {
                    if self.live_io {
                        self.tools.read_system(&self.paths.m6_exe);
                    }
                    self.tools.heap_apply_note =
                        Some((format!("Applied {mb} MiB shader heap."), GREEN));
                }
                HeapApplyOutcome::Canceled => {
                    self.tools.heap_apply_note = Some((
                        "UAC prompt canceled — NVIDIA shader heap unchanged.".into(),
                        AMBER,
                    ));
                }
                HeapApplyOutcome::Failed(err) => {
                    self.tools.heap_apply_note = Some((format!("Shader heap failed: {err}"), RED));
                }
            }
        }
        if self.tools.heap_apply_job.is_some() {
            ui.ctx().request_repaint();
        }

        let waiting_mib = self
            .tools
            .heap_apply_job
            .as_ref()
            .map(HeapApplyJob::target_mib);
        let note_line: Option<(String, Color32)> = if let Some(mb) = waiting_mib {
            Some((
                format!("Waiting for Administrator confirmation (UAC) to set {mb} MiB…"),
                AMBER,
            ))
        } else {
            self.tools.heap_apply_note.clone()
        };
        let card_h = if note_line.is_some() { 206. } else { 184. };

        let p = ui.painter();
        p.rect_filled(rect(x, y, w, card_h), 12, PANEL);
        p.rect_stroke(
            rect(x, y, w, card_h),
            12,
            Stroke::new(1.0_f32, rgb(0x2b2b34)),
            StrokeKind::Inside,
        );
        label(p, x + 20., y + 26., 16., true, FG, "System preflight");
        pill(p, rect(x + 178., y + 15., 82., 22.), "Read-only", MUTED);
        let (ac_text, ac_col) = match self.tools.system.ac {
            Some(true) => ("AC power", GREEN),
            Some(false) => ("On battery", AMBER),
            None => ("Power ?", MUTED),
        };
        pill(p, rect(x + 268., y + 15., 82., 22.), ac_text, ac_col);
        if link(ui, rect(x + w - 104., y + 10., 84., 32.), "Refresh") && self.live_io {
            self.tools.read_system(&self.paths.m6_exe);
            self.gpu = query_gpu_info();
        }

        // 4-column hardware metrics strip matching OpenPencil 24/24 Hardware.png.
        let s = &self.tools.system;
        let gpu = &self.gpu;
        let local_mem = if gpu.dedicated_gib > 0. {
            format!("{:.1} GiB", gpu.dedicated_gib)
        } else {
            "Unavailable".into()
        };
        let dxgi_val = if gpu.live && gpu.budget_gib > 0. {
            format!("{:.2} GiB", gpu.budget_gib)
        } else {
            "Unavailable".into()
        };
        let ram_val = match (s.commit, s.free) {
            (Some(c), Some(f)) => format!("{c:.1} / {f:.1} GiB"),
            (Some(c), None) => format!("{c:.1} GiB commit"),
            _ => "Unavailable".into(),
        };
        let ram_col = match (s.commit, s.free) {
            (Some(c), _) if c < 4. => RED,
            (_, Some(f)) if f < 1. => RED,
            (Some(_), Some(_)) => FG,
            _ => AMBER,
        };
        let gpu_col = if gpu.live { FG } else { MUTED };
        let dxgi_col = if !gpu.live {
            AMBER
        } else if pools(&self.profile) > gpu.budget_gib {
            RED
        } else {
            FG
        };
        let metrics = [
            ("GPU", gpu.name.clone(), gpu_col, 0.36_f32),
            ("Local memory", local_mem, gpu_col, 0.18),
            ("DXGI VRAM budget", dxgi_val, dxgi_col, 0.22),
            ("Commit / Free RAM", ram_val, ram_col, 0.24),
        ];
        let mut mx = x + 20.;
        let inner_w = w - 40.;
        for (title, val, col, frac) in metrics {
            label(p, mx, y + 60., 12., false, MUTED, title);
            label(p, mx, y + 81., 14., true, col, val);
            mx += inner_w * frac;
        }

        // NVIDIA Shader Heap row matching OpenPencil 24/24 Hardware.png.
        let div_y = y + 104.;
        p.rect_filled(rect(x + 20., div_y, inner_w, 1.), 0, LINE);
        let (heap_text, heap_sev) = s.nv_heap.classify();
        let heap_col = match heap_sev {
            HeapSeverity::Good => GREEN,
            HeapSeverity::Warn => AMBER,
            HeapSeverity::Muted => MUTED,
        };
        let heap_warn = matches!(
            self.tools.system.nv_heap,
            ShaderHeapStatus::Unset | ShaderHeapStatus::Configured { mib: 0..1024, .. }
        );
        let show_heap_actions =
            !matches!(self.tools.system.nv_heap, ShaderHeapStatus::Unavailable)
                && self.runtime.exe_exists;
        let busy = waiting_mib.is_some();

        label(p, x + 20., div_y + 24., 14., true, FG, "NVIDIA Shader Heap");
        label(p, x + 168., div_y + 24., 13., false, MUTED, "/   0x001ABC0F");
        label(p, x + 296., div_y + 24., 13.5, false, heap_col, &heap_text);
        label(
            p,
            x + 20.,
            div_y + 52.,
            12.,
            false,
            MUTED,
            "Runs m6.exe nv-profile as Administrator (Windows UAC prompt), then refreshes.",
        );

        if show_heap_actions {
            let mut start_mb: Option<u32> = None;
            let btn_w = 104.;
            let btn_h = 30.;
            let r2048 = rect(x + w - 20. - btn_w, div_y + 12., btn_w, btn_h);
            let r1024 = rect(r2048.left() - 10. - btn_w, div_y + 12., btn_w, btn_h);
            for (mb, r, txt, cap, primary) in [
                (1024u32, r1024, "Set 1024 MiB", "6–8 GiB GPUs", heap_warn),
                (2048u32, r2048, "Set 2048 MiB", "12+ GiB GPUs", false),
            ] {
                let resp = hit(ui, r, txt).on_hover_text(
                    "Runs m6.exe nv-profile as Administrator (Windows UAC prompt), then refreshes.",
                );
                let p = ui.painter();
                let bg = if busy {
                    rgb(0x23232c)
                } else if primary {
                    if resp.hovered() {
                        rgb(0xff9996)
                    } else {
                        ACCENT
                    }
                } else if resp.hovered() {
                    LINE
                } else {
                    rgb(0x282832)
                };
                p.rect_filled(r, 7, bg);
                if !primary {
                    p.rect_stroke(
                        r,
                        7,
                        Stroke::new(1.0_f32, rgb(0x707080)),
                        StrokeKind::Inside,
                    );
                }
                p.text(
                    r.center(),
                    Align2::CENTER_CENTER,
                    txt,
                    bold(12.5),
                    if busy {
                        MUTED
                    } else if primary {
                        INK
                    } else {
                        FG
                    },
                );
                p.text(
                    pos2(r.center().x, r.bottom() + 13.),
                    Align2::CENTER_CENTER,
                    cap,
                    FontId::proportional(11.5),
                    MUTED,
                );
                if resp.clicked() && self.live_io && !busy {
                    start_mb = Some(mb);
                }
            }
            if let Some(mb) = start_mb {
                self.tools.heap_apply_note = None;
                self.tools.heap_apply_job =
                    Some(start_apply_shader_heap(self.paths.m6_exe.clone(), mb));
            }
        }
        if let Some((text, col)) = note_line {
            label(ui.painter(), x + 20., div_y + 82., 12.5, false, col, text);
        }
        y + card_h + 18.
    }

    fn effective_last_run(&self) -> PlaylogSummary {
        if self.tools.last_run.has_data() {
            self.tools.last_run.clone()
        } else if !self.runtime.playlog_tail.is_empty() {
            parse_playlog_text(&self.runtime.playlog_tail.join("\n"))
        } else {
            PlaylogSummary::default()
        }
    }

    pub(super) fn last_run(&mut self, ui: &Ui, x: f32, y: f32, w: f32) -> f32 {
        let p = ui.painter();
        let summary = self.effective_last_run();
        let has_data = summary.has_data();
        let crash = summary.crash_header.is_some();
        let errors = summary.error_count;

        let card = rect(x, y, w, 126.);
        p.rect_filled(card, 12, PANEL);
        p.rect_stroke(
            card,
            12,
            Stroke::new(1.0_f32, rgb(0x2b2b34)),
            StrokeKind::Inside,
        );
        label(p, x + 20., y + 29., 17., true, FG, "Last run");
        let (badge_text, badge_color) = if crash {
            ("Crash in log", RED)
        } else if errors > 0 {
            ("Log error", AMBER)
        } else if has_data {
            ("Live log", GREEN)
        } else {
            ("No run log yet", MUTED)
        };
        pill(p, rect(x + 104., y + 18., 108., 22.), badge_text, badge_color);
        if let Some(ref header) = summary.crash_header {
            let r = rect(x + 104., y + 18., 108., 22.);
            ui.interact(r, ui.id().with("crash-hdr"), Sense::hover())
                .on_hover_text(header);
        }

        let vals = [
            fmt_opt(summary.avg_fps, "", 1),
            fmt_opt(summary.p99_ms, "ms", 1),
            fmt_opt(summary.max_frame_ms, "ms", 1),
            fmt_opt(summary.peak_vram_gib, "GiB", 2),
            if has_data {
                errors.to_string()
            } else {
                "—".into()
            },
        ];
        for (i, (name, value)) in ["Avg FPS", "p99", "Max frame time", "Peak VRAM", "Errors"]
            .into_iter()
            .zip(vals.iter())
            .enumerate()
        {
            let left = x + 20. + (w - 24.) * i as f32 / 5.;
            label(p, left, y + 71., 13., false, MUTED, name);
            label(p, left, y + 98., 18., true, FG, value);
        }
        if button(ui, rect(x + w - 326., y + 11., 96., 36.), "View log", false) {
            self.open(Dialog::Preview(Preview::Log), ui.input(|i| i.time));
        }
        if button(
            ui,
            rect(x + w - 220., y + 11., 200., 36.),
            "Export diagnostic ZIP",
            false,
        ) {
            self.tools.last_export_path = None;
            self.open(Dialog::Preview(Preview::Export), ui.input(|i| i.time));
        }
        y + 126.
    }

    pub(super) fn mods(&mut self, ui: &mut Ui, x: f32, mut y: f32, w: f32) -> f32 {
        let right = x + w;
        let p = ui.painter().clone();
        if self.live_io && !self.runtime.exe_exists {
            let banner = rect(x, y, w, 40.);
            p.rect_filled(banner, 8, rgb(0x28211b));
            p.rect_stroke(
                banner,
                8,
                Stroke::new(1.0_f32, rgb(0x55422c)),
                StrokeKind::Inside,
            );
            label(
                &p,
                x + 14.,
                y + 20.,
                12.5,
                false,
                AMBER,
                "M6 executable not set — pick m6.exe to scan bin\\ (system DLLs still auto-detected).",
            );
            if link(ui, rect(right - 146., y + 4., 136., 32.), "Files & logs") {
                self.switch_tab(5, ui.input(|i| i.time));
            }
            y += 52.;
        }
        // Top two rows start immediately without an extra heading, matching OpenPencil Mods & DLLs.png.
        let sr_folder_label = if !self.live_io {
            "bin/shader-replace/*.dxil".to_string()
        } else {
            let sr = resolve_shader_replace_dir(&self.paths.bin_dir());
            if sr == self.paths.bin_dir().join("shader-replace") {
                "bin/shader-replace/*.dxil".to_string()
            } else {
                let parent = sr
                    .parent()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if parent.is_empty() {
                    "shader-replace/*.dxil".into()
                } else {
                    format!("{parent}/shader-replace/*.dxil")
                }
            }
        };
        let rows = [
            (
                "Shader replacements / DXC + WaveMatch",
                sr_folder_label.as_str(),
                self.tools.shader_inv.clone(),
            ),
            (
                "Loose mods",
                "mods/*.asi, *.dll · bin/*.asi",
                self.tools.asi_inv.clone(),
            ),
        ];
        for (i, (name, folder, inv)) in rows.into_iter().enumerate() {
            p.rect_filled(rect(x, y, w, 1.), 0, LINE);
            let toggled = toggle(ui, rect(x, y, w, 48.), name, &mut self.tools.mods[i]);
            if toggled && self.live_io {
                let want = self.tools.mods[i];
                let res = if i == 0 {
                    set_shader_replace_enabled(&self.paths.bin_dir(), want)
                } else {
                    set_loose_asi_enabled(&self.paths.bin_dir(), want)
                };
                match res {
                    Ok(moved) => {
                        self.tools.refresh_mods(
                            &self.paths.bin_dir(),
                            &self.paths.game_dir,
                            &self.storage_dir,
                        );
                        self.status = if moved == 0 {
                            format!("No files to move for {name}.")
                        } else if want {
                            format!("Enabled {moved} item(s) for {name}.")
                        } else {
                            format!("Disabled {moved} item(s) to _disabled/.")
                        };
                    }
                    Err(e) => {
                        self.tools.mods[i] = !want;
                        self.status = e;
                    }
                }
            }
            p.text(
                pos2(x + 360., y + 24.),
                Align2::LEFT_CENTER,
                folder,
                FontId::monospace(12.),
                MUTED,
            );
            let on = self.tools.mods[i];
            let (badge, col) = if self.live_io && inv.total() == 0 {
                ("Empty".to_string(), MUTED)
            } else if on {
                let txt = if self.live_io && inv.active > 0 {
                    format!("Enabled ({})", inv.active)
                } else {
                    "Enabled".to_string()
                };
                (txt, GREEN)
            } else {
                let txt = if self.live_io && inv.disabled > 0 {
                    format!("Disabled ({})", inv.disabled)
                } else {
                    "Disabled".to_string()
                };
                (txt, MUTED)
            };
            if i == 0 {
                pill(&p, rect(right - 160., y + 13., 96., 22.), &badge, col);
            } else {
                if self.live_io && inv.total() > 0 {
                    pill(&p, rect(right - 264., y + 13., 96., 22.), &badge, col);
                }
                if link(ui, rect(right - 166., y + 8., 112., 32.), "Open folder") {
                    if self.live_io {
                        let target = resolve_primary_mods_dir(&self.paths.bin_dir());
                        match open_folder_in_explorer(&target) {
                            Ok(()) => {
                                self.status =
                                    format!("Opened {} in Explorer.", target.display());
                            }
                            Err(e) => self.status = e,
                        }
                    } else {
                        self.open(Dialog::Preview(Preview::Folder), ui.input(|i| i.time));
                    }
                }
            }
            y += 48.;
        }
        y += 12.;
        label(&p, x, y + 20., 16., true, FG, "Upscaler DLLs");
        pill(&p, rect(x + 126., y + 9., 88., 22.), "Local only", MUTED);
        let dlss_folder_label = if !self.live_io {
            "bin/dlss".to_string()
        } else if self.tools.detected_dlls.needs_dlss_staging() {
            "auto: local + NVIDIA driver".into()
        } else if let Some(ref d) = self.tools.detected_dlls.dlss_dir {
            d.file_name()
                .map(|n| format!("auto: {}", n.to_string_lossy()))
                .unwrap_or_else(|| "auto".into())
        } else {
            "bin/dlss (not found)".into()
        };
        p.text(
            pos2(right, y + 20.),
            Align2::RIGHT_CENTER,
            dlss_folder_label,
            FontId::monospace(12.5),
            MUTED,
        );
        y += 42.;
        for (i, name) in DLLS.iter().enumerate() {
            p.rect_filled(rect(x, y, w, 1.), 0, LINE);
            let dll = &self.tools.dlls[i];
            label(&p, x, y + 24., 14.5, true, FG, name);
            label(
                &p,
                x + 178.,
                y + 24.,
                12.5,
                false,
                if dll.hash.is_empty() { MUTED } else { FG },
                if !self.live_io {
                    "Offline"
                } else if dll.detail.is_empty() {
                    "Missing"
                } else {
                    &dll.detail
                },
            );
            let sha = dll.hash.get(..10).map_or_else(
                || {
                    if dll.hash.is_empty() {
                        "—".into()
                    } else {
                        dll.hash.clone()
                    }
                },
                |v| format!("{v}…"),
            );
            p.text(
                pos2(x + 412., y + 24.),
                Align2::LEFT_CENTER,
                format!("SHA-256  {sha}"),
                FontId::monospace(12.),
                MUTED,
            );
            ui.interact(
                rect(x + 408., y + 10., 180., 28.),
                ui.id().with(("sha", i)),
                Sense::hover(),
            )
            .on_hover_text(&dll.hash);
            let now = ui.input(|inp| inp.time);
            let row_ui = ui.new_child(
                UiBuilder::new()
                    .max_rect(rect(right - 252., y + 8., 252., 32.))
                    .id_salt(name),
            );
            if button(
                &row_ui,
                rect(right - 252., y + 8., 146., 32.),
                "Swap local DLL…",
                false,
            ) {
                self.input.clear();
                self.open(Dialog::Preview(Preview::Swap(i)), now);
            }
            if button(
                &row_ui,
                rect(right - 96., y + 8., 96., 32.),
                "Rollback",
                false,
            ) {
                self.open(Dialog::Preview(Preview::Rollback(i)), now);
            }
            y += 48.;
        }
        // Auto-detected runtime DLLs strip (D3D12 Agility SDK, FSR, Streamline, Latewarp, VC++).
        p.rect_filled(rect(x, y, w, 1.), 0, LINE);
        label(&p, x, y + 23., 13.5, true, FG, "Auto-loaded DLLs");
        let dd = &self.tools.detected_dlls;
        let items = [
            (
                if !self.live_io {
                    "D3D12Core"
                } else if dd.agility_bundled {
                    "D3D12Core · Agility"
                } else if dd.agility_dll.is_some() {
                    "D3D12Core · System32"
                } else {
                    "D3D12Core · Missing"
                },
                if !self.live_io {
                    MUTED
                } else if dd.agility_dll.is_some() {
                    GREEN
                } else {
                    AMBER
                },
                148.,
            ),
            (
                if !self.live_io {
                    "FSR"
                } else if dd.fsr_dir.is_some() {
                    "FSR · Ready"
                } else {
                    "FSR · Absent"
                },
                if !self.live_io {
                    MUTED
                } else if dd.fsr_dir.is_some() {
                    GREEN
                } else {
                    MUTED
                },
                96.,
            ),
            (
                if !self.live_io {
                    "Latewarp"
                } else if dd.latewarp_dir.is_some() {
                    "Latewarp · Ready"
                } else {
                    "Latewarp · Absent"
                },
                if !self.live_io {
                    MUTED
                } else if dd.latewarp_dir.is_some() {
                    GREEN
                } else {
                    MUTED
                },
                122.,
            ),
            (
                if !self.live_io {
                    "Streamline"
                } else if dd.streamline_dir.is_some() {
                    "Streamline · Ready"
                } else {
                    "Streamline · Absent"
                },
                if !self.live_io {
                    MUTED
                } else if dd.streamline_dir.is_some() {
                    GREEN
                } else {
                    MUTED
                },
                130.,
            ),
            (
                if !self.live_io {
                    "VC++"
                } else if dd.vc_runtime_ok {
                    "VC++ · OK"
                } else {
                    "VC++ · Missing"
                },
                if !self.live_io {
                    MUTED
                } else if dd.vc_runtime_ok {
                    GREEN
                } else {
                    AMBER
                },
                86.,
            ),
        ];
        let mut px = x + 150.;
        for (txt, col, pw) in items {
            if px + pw <= right {
                pill(&p, rect(px, y + 12., pw, 22.), txt, col);
                px += pw + 8.;
            }
        }
        y += 46.;
        y += 12.;
        label(&p, x, y + 18., 16., true, FG, "Visual tweaks & overlays");
        label(
            &p,
            x,
            y + 42.,
            13.,
            false,
            MUTED,
            "Shader tweaks & ultrawide are not in m6.exe yet. Enabling shader tweaks isolates LARP_CACHE_DIR from Tier-0.",
        );
        y += 62.;
        let now = ui.input(|inp| inp.time);
        let mut tweaks_dirty = false;
        for (i, name) in [
            "Depth of field",
            "Vignette",
            "Heat haze",
            "Rain fix",
            "Ultrawide / uw-options.ini",
            "ReShade preset",
        ]
        .into_iter()
        .enumerate()
        {
            p.rect_filled(rect(x, y, w, 1.), 0, LINE);
            if i <= 3 {
                if toggle(ui, rect(x, y, w, 46.), name, &mut self.tools.mods[i + 2]) {
                    tweaks_dirty = true;
                }
                if i <= 2 {
                    pill(
                        &p,
                        rect(right - 304., y + 12., 114., 22.),
                        "Not in m6.exe",
                        MUTED,
                    );
                    pill(
                        &p,
                        rect(right - 182., y + 12., 126., 22.),
                        "Isolated cache",
                        AMBER,
                    );
                } else {
                    pill(
                        &p,
                        rect(right - 166., y + 12., 108., 22.),
                        "Cache: NONE",
                        GREEN,
                    );
                }
            } else if i == 4 {
                label(&p, x, y + 23., 14.5, true, FG, name);
                pill(
                    &p,
                    rect(right - 244., y + 12., 114., 22.),
                    "Not in m6.exe",
                    MUTED,
                );
                if button(ui, rect(right - 118., y + 7., 118., 32.), "Configure", false) {
                    if self.live_io {
                        self.tools.uw_options =
                            load_uw_options(&self.paths.bin_dir().join("uw-options.ini"));
                    }
                    self.open(Dialog::Preview(Preview::Ultrawide), now);
                }
            } else {
                label(&p, x, y + 23., 14.5, true, FG, name);
                let (rs_label, rs_col) = if !self.live_io {
                    ("Local only", MUTED)
                } else if self.tools.reshade.dll_enabled() {
                    ("Installed", GREEN)
                } else if self.tools.reshade.installed() {
                    ("Disabled", AMBER)
                } else {
                    ("Not installed locally", MUTED)
                };
                pill(&p, rect(right - 276., y + 12., 146., 22.), rs_label, rs_col);
                if button(ui, rect(right - 118., y + 7., 118., 32.), "Preset…", false) {
                    if self.live_io {
                        self.tools.reshade = detect_reshade(&self.paths.bin_dir());
                        self.tools.reshade_preset_input = self.tools.reshade.preset_path.clone();
                    }
                    self.open(Dialog::Preview(Preview::ReShade), now);
                }
            }
            y += 46.;
        }
        if tweaks_dirty && self.live_io {
            let vt = self.tools.visual_tweaks();
            if let Err(e) = save_visual_tweaks(&self.storage_dir, &vt) {
                self.status = format!("visual-tweaks.json save failed: {e}");
            }
        }
        if !self.status.is_empty() {
            y += 12.;
            label(&p, x, y + 10., 13.5, false, ACCENT, &self.status);
            y += 24.;
        }
        y
    }

    pub(super) fn controls(&mut self, ui: &mut Ui, x: f32, mut y: f32, w: f32) -> f32 {
        let p = ui.painter().clone();
        let right = x + w;
        let mut dirty = false;

        // Two-column top layout matching OpenPencil 24/24 Controls.png.
        let gap = 36.;
        let cw = (w - gap) / 2.;
        let lx = x;
        let rx = x + cw + gap;
        label(&p, lx, y + 18., 16., true, FG, "Controller & prompts");
        label(&p, rx, y + 18., 16., true, FG, "Response");
        y += 42.;

        // Row 0: Button prompts (left) | Menu mouse toggle (right)
        p.rect_filled(rect(lx, y, cw, 1.), 0, LINE);
        let ctrl_w = (cw * 0.45).clamp(168., 196.);
        label(
            &p.with_clip_rect(rect(lx, y, (cw - ctrl_w - 10.).max(0.), 48.)),
            lx,
            y + 24.,
            14.5,
            true,
            FG,
            "Button prompts",
        );
        if select(
            ui,
            rect(lx + cw - ctrl_w, y + 7., ctrl_w, 34.),
            "Button prompts",
            &PROMPT_STYLES,
            &mut self.tools.prompt,
        ) {
            dirty = true;
        }
        p.rect_filled(rect(rx, y, cw, 1.), 0, LINE);
        if toggle(ui, rect(rx, y, cw, 48.), "Menu mouse", &mut self.tools.mouse) {
            dirty = true;
        }
        y += 48.;

        // Rows 1..=2: Left/Right stick sensitivity (left) | Left/Right response curve (right)
        let pairs = [
            (0usize, "Left stick sensitivity", 100, 100, 2usize, "Left response curve", 50, 50),
            (1usize, "Right stick sensitivity", 100, 100, 3usize, "Right response curve", 50, 50),
        ];
        for (li, ltitle, loff, lspan, ri, rtitle, roff, rspan) in pairs {
            for (cx, idx, title, offset, span) in [
                (lx, li, ltitle, loff, lspan),
                (rx, ri, rtitle, roff, rspan),
            ] {
                let cright = cx + cw;
                p.rect_filled(rect(cx, y, cw, 1.), 0, LINE);
                label(&p, cx, y + 24., 14.5, true, FG, title);
                let v = &mut self.tools.sticks[idx];
                let sw = 148.;
                let sx = cright - sw - 48.;
                let slider_rect = rect(sx, y + 15., sw, 18.);
                let mut child = ui.new_child(UiBuilder::new().max_rect(slider_rect).id_salt(title));
                child.spacing_mut().slider_width = sw;
                child.spacing_mut().slider_rail_height = 4.;
                child.visuals_mut().selection.bg_fill = ACCENT;
                child.visuals_mut().widgets.inactive.bg_fill = rgb(0x41414c);
                child.spacing_mut().interact_size.y = 18.;
                let resp = child.put(
                    slider_rect,
                    Slider::new(v, -span..=span)
                        .show_value(false)
                        .trailing_fill(true),
                );
                if resp.changed() {
                    dirty = true;
                }
                p.circle_filled(
                    pos2(
                        sx + 7. + (sw - 14.) * (*v + span) as f32 / (2. * span as f32),
                        y + 24.,
                    ),
                    7.,
                    FG,
                );
                p.text(
                    pos2(cright, y + 24.),
                    Align2::RIGHT_CENTER,
                    format!("{}%", *v + offset),
                    FontId::proportional(13.),
                    FG,
                );
            }
            y += 48.;
        }

        y += 22.;
        label(&p, x, y + 20., 16., true, FG, "Key bindings");
        pill(
            &p,
            rect(x + 124., y + 9., 196., 22.),
            "Synced with Larp\\controls.ini",
            MUTED,
        );
        if button(
            ui,
            rect(right - 136., y + 4., 136., 32.),
            "Reset defaults",
            false,
        ) {
            self.tools.overrides.fill(None);
            self.tools.listening = None;
            dirty = true;
        }
        y += 48.;

        // 5 full-width horizontal category tabs matching OpenPencil 24/24 Controls.png (defaults to Movement).
        let active_group = if self.tools.group == 0 {
            1
        } else {
            self.tools.group
        };
        let tab_gap = 14.;
        let tab_w = (w - 4. * tab_gap) / 5.;
        for (g, &group_name) in GROUPS.iter().enumerate().skip(1) {
            let tx = x + (g - 1) as f32 * (tab_w + tab_gap);
            let tr = rect(tx, y, tab_w, 34.);
            let resp = hit(ui, tr, group_name);
            let active = active_group == g;
            let act_t = anim_bool(ui, resp.id.with("act"), active, 0.18);
            let hov_t = anim_bool(ui, resp.id.with("hov"), resp.hovered() && !active, 0.14);
            let fill = lerp_color(lerp_color(PANEL, LINE, hov_t), rgb(0x36262a), act_t);
            let border = lerp_color(
                lerp_color(rgb(0x2b2b34), rgb(0x454554), hov_t),
                rgb(0xb76162),
                act_t,
            );
            p.rect_filled(tr, 8, fill);
            p.rect_stroke(tr, 8, Stroke::new(1.0_f32, border), StrokeKind::Inside);
            p.text(
                tr.center(),
                Align2::CENTER_CENTER,
                group_name,
                FontId::proportional(13.5),
                lerp_color(FG, ACCENT, act_t),
            );
            if resp.clicked() {
                self.tools.group = g;
                self.tools.listening = None;
            }
        }
        y += 48.;

        if let Some(i) = self.tools.listening {
            if self.modal.is_none() {
                if let Some(key) = ui.input(|inp| {
                    inp.events.iter().find_map(|e| match e {
                        Event::Key {
                            key,
                            pressed: true,
                            repeat: false,
                            ..
                        } => Some(*key),
                        _ => None,
                    })
                }) {
                    if key != Key::Escape {
                        self.tools.overrides[i] = Some(key);
                        dirty = true;
                    }
                    self.tools.listening = None;
                }
            }
        }
        for (i, (group, action, _)) in BINDINGS.iter().copied().enumerate() {
            if active_group != group {
                continue;
            }
            let row = rect(x, y, w, 44.);
            let resp = hit(ui, row, action);
            if resp.clicked() {
                self.tools.listening = if self.tools.listening == Some(i) {
                    None
                } else {
                    Some(i)
                };
            }
            let listening = self.tools.listening == Some(i);
            p.rect_filled(rect(x, y, w, 1.), 0, LINE);
            label(
                &p,
                x,
                y + 22.,
                14.5,
                false,
                if resp.hovered() { ACCENT } else { FG },
                action,
            );
            if self.tools.duplicate(i) {
                pill(&p, rect(right - 296., y + 11., 96., 22.), "Duplicate", RED);
            }
            let kr = rect(right - 186., y + 6., 186., 32.);
            p.rect_filled(kr, 7, if listening { rgb(0x43272c) } else { PANEL });
            p.rect_stroke(
                kr,
                7,
                Stroke::new(1.0_f32, rgb(0x2d2d37)),
                StrokeKind::Inside,
            );
            let key = if listening {
                "Press key · Esc cancels"
            } else {
                self.tools.key(i).name()
            };
            p.text(
                pos2(right - 93., y + 22.),
                Align2::CENTER_CENTER,
                key,
                FontId::proportional(13.5),
                if listening { ACCENT } else { FG },
            );
            y += 44.;
        }
        if dirty && self.live_io {
            if ui.input(|i| i.pointer.any_down()) {
                self.dirty_controls = true;
            } else {
                self.dirty_controls = false;
                match self
                    .tools
                    .persist_controls(&self.storage_dir, &self.paths.larp_root())
                {
                    Ok(true) => {
                        self.status = "Controls saved (controls.json + Larp\\controls.ini).".into();
                    }
                    Ok(false) => {
                        self.status = "Controls saved (M6_PROMPTS synced for launch).".into();
                    }
                    Err(e) => self.status = format!("Controls save failed: {e}"),
                }
            }
        }
        if !self.status.is_empty() {
            y += 12.;
            label(&p, x, y + 10., 13.5, false, ACCENT, &self.status);
            y += 24.;
        }
        y
    }

    pub(super) fn binary_selector(&mut self, ui: &mut Ui, x: f32, y: f32, w: f32) -> f32 {
        let p = ui.painter().clone();
        let right = x + w;
        label(&p, x + 20., y + 20., 14.5, true, FG, "Inspect binary");
        if select(
            ui,
            rect(x + 150., y + 3., 250., 34.),
            "Binary",
            &BINARIES,
            &mut self.tools.binary,
        ) {
            self.tools.inspected = Binary::default();
            if self.tools.binary == 1 && self.live_io {
                if let Some(release) = find_sibling_release_m6(&self.paths.larp_root()) {
                    self.tools.inspected = inspect_binary(&release);
                } else {
                    self.tools.inspected = Binary {
                        hash: "Missing".into(),
                        detail: "No sibling target/release/m6.exe found".into(),
                    };
                }
            }
        }
        if button(
            ui,
            rect(right - 210., y + 3., 190., 34.),
            "Compare two playlogs",
            false,
        ) {
            let playlog = self.runtime.playlog_path.clone();
            self.tools.seed_compare_log_a(playlog.as_deref());
            self.open(Dialog::Preview(Preview::Compare), ui.input(|i| i.time));
        }
        let t = &mut self.tools;
        let (hash, date, short) = if t.binary == 0 {
            (
                &self.runtime.exe_sha256,
                &t.installed_date,
                self.runtime.exe_sha256_short.clone(),
            )
        } else {
            let hash = &t.inspected.hash;
            (
                hash,
                &t.inspected.detail,
                if hash.len() == 64 {
                    format!("{}…{}", &hash[..8], &hash[56..])
                } else {
                    hash.clone()
                },
            )
        };
        label(&p, x + 20., y + 58., 12., false, MUTED, "Installed SHA-256");
        label(
            &p,
            x + 20.,
            y + 80.,
            13.5,
            true,
            FG,
            if short.is_empty() { "—" } else { &short },
        );
        ui.interact(
            rect(x + 15., y + 46., 230., 46.),
            ui.id().with("binary-sha"),
            Sense::hover(),
        )
        .on_hover_text(hash);
        label(&p, x + 276., y + 58., 12., false, MUTED, "Modified");
        label(
            &p,
            x + 276.,
            y + 80.,
            13.5,
            false,
            FG,
            if date.is_empty() { "—" } else { date },
        );
        label(
            &p,
            x + 516.,
            y + 58.,
            12.,
            false,
            MUTED,
            "Caches (Tier-0 / Tier-1)",
        );
        label(
            &p,
            x + 516.,
            y + 80.,
            13.5,
            false,
            FG,
            format!(
                "{} shaders · {} pipes · {} T1",
                self.runtime.tier0_shaders,
                self.runtime.tier0_pipelines,
                self.runtime.tier1_psos
            ),
        );
        pill(
            &p,
            rect(right - 104., y + 66., 84., 22.),
            "Read-only",
            MUTED,
        );
        let mut top = y + 100.;
        if t.binary == 2 {
            if ui
                .put(
                    rect(x + 20., top, w - 160., 34.),
                    TextEdit::singleline(&mut t.custom_path)
                        .hint_text("Local path to m6.exe")
                        .vertical_align(Align::Center)
                        .margin(eframe::egui::Margin::symmetric(10, 7)),
                )
                .changed()
            {
                t.inspected = Binary::default();
            }
            if button(ui, rect(right - 130., top, 110., 34.), "Inspect", false) && self.live_io {
                let path = Path::new(t.custom_path.trim());
                t.inspected = if path.is_absolute()
                    && path
                        .file_name()
                        .is_some_and(|s| s.eq_ignore_ascii_case("m6.exe"))
                    && !t.custom_path.trim().starts_with(['\\', '/'])
                {
                    inspect_binary(path)
                } else {
                    Binary {
                        hash: "Use a local path to m6.exe".into(),
                        detail: String::new(),
                    }
                };
            }
            top += 46.;
        }
        top
    }

    pub(super) fn preview(&mut self, ui: &mut Ui, action: Preview) -> bool {
        let mut close = false;
        match action {
            Preview::Log => {
                let summary = self.effective_last_run();
                ui.colored_label(MUTED, "Read-only   /   Last 20 lines of play.log");
                ui.separator();
                if let Some(ref header) = summary.crash_header {
                    amber_box(ui, &format!("Crash / Error: {header}"));
                }
                inset_box(ui, |ui| {
                    if self.runtime.playlog_tail.is_empty() {
                        ui.label(
                            RichText::new("No play.log entries found.")
                                .monospace()
                                .size(12.)
                                .color(MUTED),
                        );
                    } else {
                        ScrollArea::vertical()
                            .max_height(255.)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                            for line in &self.runtime.playlog_tail {
                                ui.label(
                                    RichText::new(line)
                                        .monospace()
                                        .size(12.)
                                        .color(rgb(0xd8d7e3)),
                                );
                            }
                        });
                    }
                });
            }
            Preview::Shortcut => {
                let profile_name = self.name().to_string();
                let launcher_exe = std::env::current_exe()
                    .unwrap_or_else(|_| PathBuf::from("m6-launcher.exe"));
                ui.colored_label(MUTED, format!("Active profile   /   {profile_name}"));
                ui.separator();
                for (i, title) in [
                    "Desktop shortcut",
                    "Start Menu (App list)",
                    "Steam non-Steam shortcut",
                    "Headless launch (--play)",
                ]
                .iter()
                .enumerate()
                {
                    ui.radio_value(&mut self.tools.shortcut, i, *title);
                }
                inset_box(ui, |ui| {
                    if self.tools.shortcut == 1 {
                        ui.label(
                            RichText::new(launcher_exe.to_string_lossy().as_ref())
                                .monospace()
                                .size(12.)
                                .color(rgb(0xd8d7e3)),
                        );
                    } else {
                        ui.label(
                            RichText::new(format!(
                                "m6-launcher.exe {}",
                                quick_launch_args(&profile_name)
                            ))
                            .monospace()
                            .size(12.)
                            .color(rgb(0xd8d7e3)),
                        );
                    }
                });
                match self.tools.shortcut {
                    0 => {
                        ui.colored_label(
                            MUTED,
                            "Creates Desktop\\M6 Launcher.lnk with embedded M6.ico.",
                        );
                        if primary_button(
                            ui,
                            [ui.available_width(), 38.],
                            "Create Desktop shortcut",
                            self.live_io,
                        )
                        .clicked()
                        {
                            match create_desktop_shortcut(&profile_name) {
                                Ok(dest) => {
                                    self.status = format!("Shortcut saved: {}", dest.display());
                                }
                                Err(e) => self.status = format!("Shortcut failed: {e}"),
                            }
                        }
                    }
                    1 => {
                        let installed_sm = self.live_io
                            && start_menu_shortcut_path()
                                .map(|p| p.is_file())
                                .unwrap_or(false);
                        ui.colored_label(
                            MUTED,
                            if installed_sm {
                                "Installed in %APPDATA%\\Microsoft\\Windows\\Start Menu\\Programs\\M6 Launcher.lnk"
                            } else {
                                "Adds M6 Launcher (with M6.ico) to Start Menu & Windows Search — zero admin rights."
                            },
                        );
                        ui.horizontal(|ui| {
                            if primary_button(
                                ui,
                                [220., 38.],
                                if installed_sm {
                                    "Update Start Menu entry"
                                } else {
                                    "Add to Start Menu"
                                },
                                self.live_io,
                            )
                            .clicked()
                            {
                                match create_start_menu_shortcut() {
                                    Ok(dest) => {
                                        self.status =
                                            format!("Added to Start Menu: {}", dest.display());
                                    }
                                    Err(e) => self.status = format!("Start Menu failed: {e}"),
                                }
                            }
                            if installed_sm
                                && ui
                                    .add_sized([96., 38.], Button::new("Remove").corner_radius(7))
                                    .clicked()
                            {
                                match remove_start_menu_shortcut() {
                                    Ok(true) => {
                                        self.status = "Removed M6 Launcher from Start Menu.".into();
                                    }
                                    Ok(false) => {
                                        self.status = "Start Menu entry already absent.".into();
                                    }
                                    Err(e) => self.status = format!("Remove failed: {e}"),
                                }
                            }
                        });
                    }
                    2 => {
                        if let Some(steam) = self.tools.steam_install.clone() {
                            ui.label(format!("Steam folder: {}", steam.root.display()));
                            if steam.accounts.len() > 1 {
                                let cur = steam
                                    .accounts
                                    .get(self.tools.steam_account_idx)
                                    .copied()
                                    .unwrap_or(steam.accounts[0]);
                                ComboBox::from_id_salt("steam_account")
                                    .selected_text(format!("Account {cur}"))
                                    .show_ui(ui, |ui| {
                                        for (idx, id) in steam.accounts.iter().enumerate() {
                                            ui.selectable_value(
                                                &mut self.tools.steam_account_idx,
                                                idx,
                                                format!("Account {id}"),
                                            );
                                        }
                                    });
                            } else if let Some(&id) = steam.accounts.first() {
                                ui.colored_label(MUTED, format!("Steam userdata account: {id}"));
                            }
                            if self.live_io && self.tools.steam_running {
                                amber_box(
                                    ui,
                                    "Steam is currently running — close Steam before editing shortcuts.vdf. An automatic timestamped .bak backup is created before any write.",
                                );
                                if ui
                                    .add_sized(
                                        [140., 34.],
                                        Button::new("Recheck Steam").corner_radius(7),
                                    )
                                    .clicked()
                                {
                                    self.tools.steam_running = is_steam_running();
                                    self.status = if self.tools.steam_running {
                                        "Steam is still running.".into()
                                    } else {
                                        "Steam is closed — ready to update shortcuts.vdf.".into()
                                    };
                                }
                            } else {
                                ui.checkbox(
                                    &mut self.tools.steam_confirm,
                                    "I confirm Steam is closed and want to update shortcuts.vdf (.bak backup created first)",
                                );
                            }
                            let can_write = self.live_io
                                && !self.tools.steam_running
                                && self.tools.steam_confirm
                                && !steam.accounts.is_empty();
                            if primary_button(
                                ui,
                                [ui.available_width(), 38.],
                                "Add / update Steam shortcut",
                                can_write,
                            )
                            .clicked()
                            {
                                let acct = steam
                                    .accounts
                                    .get(self.tools.steam_account_idx)
                                    .copied()
                                    .unwrap_or(steam.accounts[0]);
                                match apply_steam_shortcut(
                                    &steam.root,
                                    acct,
                                    &self.storage_dir,
                                    &profile_name,
                                ) {
                                    Ok(receipt) => {
                                        let bak_note = receipt.backup_path.map_or_else(
                                            || "new shortcuts.vdf created".into(),
                                            |b| {
                                                format!(
                                                    "backup {}",
                                                    b.file_name()
                                                        .unwrap_or_default()
                                                        .to_string_lossy()
                                                )
                                            },
                                        );
                                        self.status = format!(
                                            "Steam shortcut updated (AppID {}, {bak_note}).",
                                            receipt.app_id
                                        );
                                    }
                                    Err(e) => self.status = e,
                                }
                            }
                        } else {
                            ui.colored_label(
                                MUTED,
                                if self.live_io {
                                    "Steam installation or userdata account not found on this PC."
                                } else {
                                    "Offline preview: Steam discovery runs in live mode."
                                },
                            );
                        }
                    }
                    _ => {
                        ui.colored_label(
                            MUTED,
                            "Validates profile + preflight, writes settings.ini atomically, and spawns m6.exe with no window.",
                        );
                    }
                }
                if ui
                    .add_sized(
                        [ui.available_width(), 34.],
                        Button::new("Copy quick-launch command").corner_radius(7),
                    )
                    .clicked()
                {
                    ui.ctx()
                        .copy_text(format_quick_launch_command(&launcher_exe, &profile_name));
                    self.status = "Quick-launch PowerShell command copied.".into();
                }
            }
            Preview::Compare => {
                ui.colored_label(MUTED, "Select two local play.log files   /   Delta = B minus A");
                ui.separator();
                for (idx, tag) in [(0, "Log A"), (1, "Log B")] {
                    ui.label(RichText::new(tag).font(bold(13.)));
                    let (changed, browse) = path_browse_row(
                        ui,
                        &mut self.tools.compare_paths[idx],
                        "Path to play.log",
                        self.live_io,
                    );
                    if changed {
                        let p = Path::new(self.tools.compare_paths[idx].trim());
                        self.tools.compare_summaries[idx] =
                            if p.is_file() { parse_playlog_file(p).ok() } else { None };
                    }
                    if browse {
                        if let Some(chosen) =
                            pick_local_file(&format!("Select {tag}"), "Log files", "*.log;*.txt")
                        {
                            self.tools.compare_paths[idx] = chosen.to_string_lossy().into_owned();
                            self.tools.compare_summaries[idx] = parse_playlog_file(&chosen).ok();
                        }
                    }
                }
                ui.separator();
                let empty = PlaylogSummary::default();
                let sum_a = self.tools.compare_summaries[0].as_ref().unwrap_or(&empty);
                let sum_b = self.tools.compare_summaries[1].as_ref().unwrap_or(&empty);
                let rows = compare_summaries(sum_a, sum_b);
                inset_box(ui, |ui| {
                    Grid::new("compare")
                        .min_col_width(110.)
                        .spacing([14., 8.])
                        .show(ui, |ui| {
                            ui.label(RichText::new("Metric").color(MUTED));
                            ui.label(RichText::new("Log A").color(MUTED));
                            ui.label(RichText::new("Log B").color(MUTED));
                            ui.label(RichText::new("Delta").color(MUTED));
                            ui.end_row();
                            for row in rows {
                                ui.label(row.label);
                                ui.label(fmt_opt(row.a, "", 2));
                                ui.label(fmt_opt(row.b, "", 2));
                                let delta_text = row
                                    .delta
                                    .map_or_else(|| "—".into(), |d| format!("{d:+.2}"));
                                ui.label(RichText::new(delta_text).strong());
                                ui.end_row();
                            }
                        });
                });
                ui.colored_label(
                    MUTED,
                    format!(
                        "Samples: A={}   ·   B={}   |   Errors: A={}   ·   B={}",
                        sum_a.samples, sum_b.samples, sum_a.error_count, sum_b.error_count
                    ),
                );
            }
            Preview::Export => {
                ui.colored_label(MUTED, "M6-diagnostics.zip   /   %LOCALAPPDATA%\\m6-launcher\\reports");
                ui.separator();
                ui.label(
                    "Bundles play.log tail, active profile JSON, settings.ini snapshot, and preflight summary.",
                );
                inset_box(ui, |ui| {
                    ui.colored_label(
                        GREEN,
                        "Scrubs %USERPROFILE%, Windows username, and absolute drive paths. Saves, game files, and caches are NEVER included.",
                    );
                });
                if primary_button(
                    ui,
                    [ui.available_width(), 38.],
                    "Create diagnostic ZIP",
                    self.live_io,
                )
                .clicked()
                {
                    let summary = self.effective_last_run();
                    let snap = PreflightSnapshot {
                        profile_name: self.name(),
                        gpu: &self.gpu,
                        runtime: &self.runtime,
                        nv_heap: &self.tools.system.nv_heap,
                        commit_gib: self.tools.system.commit,
                        free_ram_gib: self.tools.system.free,
                        ac_power: self.tools.system.ac,
                        summary: &summary,
                    };
                    match export_diagnostic_zip(
                        &self.storage_dir,
                        &self.paths,
                        &self.profile,
                        &snap,
                    ) {
                        Ok(dest) => {
                            self.status = format!("Saved: {}", dest.display());
                            self.tools.last_export_path = Some(dest);
                        }
                        Err(e) => self.status = format!("Export failed: {e}"),
                    }
                }
                if let Some(ref saved) = self.tools.last_export_path {
                    if ui
                        .add_sized(
                            [ui.available_width(), 34.],
                            Button::new("Open reports folder").corner_radius(7),
                        )
                        .clicked()
                    {
                        if let Some(parent) = saved.parent() {
                            if let Err(e) = open_folder_in_explorer(parent) {
                                self.status = e;
                            }
                        }
                    }
                }
            }
            Preview::Folder => {
                ui.colored_label(MUTED, "Shader replacements and loose mods");
                ui.separator();
                inset_box(ui, |ui| {
                    ui.label(
                        RichText::new(
                            resolve_shader_replace_dir(&self.paths.bin_dir())
                                .display()
                                .to_string(),
                        )
                        .monospace()
                        .size(12.)
                        .color(rgb(0xd8d7e3)),
                    );
                    ui.label(
                        RichText::new(
                            resolve_primary_mods_dir(&self.paths.bin_dir())
                                .display()
                                .to_string(),
                        )
                        .monospace()
                        .size(12.)
                        .color(rgb(0xd8d7e3)),
                    );
                });
            }
            Preview::Swap(i) => {
                let dll_name = DLLS[i];
                let subtitle = match i {
                    0 => "DLSS Super Resolution",
                    1 => "DLSS Frame Generation",
                    _ => "DLSS Ray Reconstruction",
                };
                ui.colored_label(MUTED, format!("{dll_name}   /   {subtitle}"));
                ui.separator();
                let ver = if self.tools.dlls[i].detail.is_empty() {
                    "Missing"
                } else {
                    &self.tools.dlls[i].detail
                };
                ui.label(RichText::new(format!("Installed   ·   {ver}")).font(bold(13.5)));
                ui.label(RichText::new("SHA-256").size(12.).color(MUTED));
                let hash = &self.tools.dlls[i].hash;
                inset_box(ui, |ui| {
                    ui.label(
                        RichText::new(if hash.is_empty() { "Missing" } else { hash })
                            .monospace()
                            .size(11.5)
                            .color(rgb(0xd8d7e3)),
                    );
                });
                ui.label(RichText::new("Replacement file").font(bold(13.5)));
                let (_, browse) = path_browse_row(ui, &mut self.input, dll_name, self.live_io);
                if browse {
                    if let Some(chosen) =
                        pick_local_file(&format!("Select local {dll_name}"), "DLL files", "*.dll")
                    {
                        self.input = chosen.to_string_lossy().into_owned();
                    }
                }
                amber_box(
                    ui,
                    "Local files only (zero downloads). A SHA-256 verified backup of the current DLL is created under %LOCALAPPDATA%\\m6-launcher\\dll-backups before the swap.",
                );
                let can_swap = self.live_io && !self.input.trim().is_empty();
                ui.add_space(4.);
                ui.horizontal(|ui| {
                    if ui
                        .add_sized([100., 38.], Button::new(RichText::new("Done").color(MUTED)).frame(false))
                        .clicked()
                    {
                        close = true;
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if primary_button(
                            ui,
                            [220., 38.],
                            "Backup original & swap DLL",
                            can_swap,
                        )
                        .clicked()
                        {
                            let replacement = PathBuf::from(self.input.trim());
                            match swap_local_dll(
                                &self.paths.bin_dir(),
                                &self.storage_dir,
                                dll_name,
                                &replacement,
                            ) {
                                Ok((backup, new_sha)) => {
                                    self.tools.refresh_mods(
                                        &self.paths.bin_dir(),
                                        &self.paths.game_dir,
                                        &self.storage_dir,
                                    );
                                    self.status = match backup {
                                        Some(b) => format!(
                                            "Swapped {dll_name} (backup {}, new SHA {}…).",
                                            b.timestamp,
                                            &new_sha[..12]
                                        ),
                                        None => {
                                            format!("Installed {dll_name} (SHA {}…).", &new_sha[..12])
                                        }
                                    };
                                }
                                Err(e) => self.status = format!("Swap failed: {e}"),
                            }
                        }
                    });
                });
            }
            Preview::Rollback(i) => {
                let dll_name = DLLS[i];
                let subtitle = match i {
                    0 => "DLSS Super Resolution",
                    1 => "DLSS Frame Generation",
                    _ => "DLSS Ray Reconstruction",
                };
                ui.colored_label(MUTED, format!("{dll_name}   /   {subtitle}"));
                ui.separator();
                let ver = if self.tools.dlls[i].detail.is_empty() {
                    "Missing"
                } else {
                    &self.tools.dlls[i].detail
                };
                ui.label(RichText::new(format!("Installed   ·   {ver}")).font(bold(13.5)));
                ui.label(RichText::new("SHA-256").size(12.).color(MUTED));
                let hash = &self.tools.dlls[i].hash;
                inset_box(ui, |ui| {
                    ui.label(
                        RichText::new(if hash.is_empty() { "Missing" } else { hash })
                            .monospace()
                            .size(11.5)
                            .color(rgb(0xd8d7e3)),
                    );
                });
                let backups = &self.tools.dll_backups[i];
                if let Some(latest) = backups.first() {
                    ui.label(RichText::new("Latest backup").font(bold(13.5)));
                    ui.colored_label(
                        MUTED,
                        format!(
                            "{}   /   Version {}",
                            latest.timestamp,
                            latest.version.as_deref().unwrap_or("Unknown")
                        ),
                    );
                    inset_box(ui, |ui| {
                        ui.label(
                            RichText::new(&latest.sha256)
                                .monospace()
                                .size(11.5)
                                .color(rgb(0xd8d7e3)),
                        );
                    });
                    ui.add_space(4.);
                    ui.horizontal(|ui| {
                        if ui
                            .add_sized(
                                [100., 38.],
                                Button::new(RichText::new("Done").color(MUTED)).frame(false),
                            )
                            .clicked()
                        {
                            close = true;
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if primary_button(
                                ui,
                                [270., 38.],
                                "Restore latest backup (SHA-256 verified)",
                                self.live_io,
                            )
                            .clicked()
                            {
                                match rollback_local_dll(
                                    &self.paths.bin_dir(),
                                    &self.storage_dir,
                                    dll_name,
                                ) {
                                    Ok(restored) => {
                                        self.tools.refresh_mods(
                                            &self.paths.bin_dir(),
                                            &self.paths.game_dir,
                                            &self.storage_dir,
                                        );
                                        self.status = format!(
                                            "Restored {dll_name} from {} (SHA-256 verified).",
                                            restored.timestamp
                                        );
                                    }
                                    Err(e) => self.status = format!("Rollback failed: {e}"),
                                }
                            }
                        });
                    });
                } else {
                    inset_box(ui, |ui| {
                        ui.colored_label(
                            MUTED,
                            "No local backup found yet in %LOCALAPPDATA%\\m6-launcher\\dll-backups.",
                        );
                    });
                    ui.add_space(4.);
                    ui.horizontal(|ui| {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if primary_button(ui, [112., 38.], "Done", true).clicked() {
                                close = true;
                            }
                        });
                    });
                }
            }
            Preview::Ultrawide => {
                let path = self.paths.bin_dir().join("uw-options.ini");
                ui.colored_label(MUTED, "uw-options.ini");
                ui.separator();
                amber_box(
                    ui,
                    "Unavailable in current m6.exe — larp-ultrawide is not ported yet. Edits uw-options.ini on disk only.",
                );
                ui.label(RichText::new("File path").font(bold(13.)));
                inset_box(ui, |ui| {
                    ui.label(
                        RichText::new(path.display().to_string())
                            .monospace()
                            .size(12.)
                            .color(rgb(0xd8d7e3)),
                    );
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.tools.uw_options.enabled, "enabled");
                    ui.add_space(24.);
                    ui.checkbox(&mut self.tools.uw_options.auto_res, "auto_res");
                });
                let half = (ui.available_width() - 14.) / 2.;
                Grid::new("uw_grid").spacing([14., 8.]).show(ui, |ui| {
                    ui.label(RichText::new("res_x").font(bold(12.5)));
                    ui.label(RichText::new("res_y").font(bold(12.5)));
                    ui.end_row();
                    ui.add_sized(
                        [half, 34.],
                        TextEdit::singleline(&mut self.tools.uw_options.res_x)
                            .hint_text("e.g. 3440")
                            .vertical_align(Align::Center),
                    );
                    ui.add_sized(
                        [half, 34.],
                        TextEdit::singleline(&mut self.tools.uw_options.res_y)
                            .hint_text("e.g. 1440")
                            .vertical_align(Align::Center),
                    );
                    ui.end_row();
                    ui.label(RichText::new("fov_scale (0.5 – 2.0)").font(bold(12.5)));
                    ui.label(RichText::new("hud_scale (0.8 – 2.0)").font(bold(12.5)));
                    ui.end_row();
                    ui.add_sized(
                        [half, 34.],
                        TextEdit::singleline(&mut self.tools.uw_options.fov_scale)
                            .hint_text("empty = default")
                            .vertical_align(Align::Center),
                    );
                    ui.add_sized(
                        [half, 34.],
                        TextEdit::singleline(&mut self.tools.uw_options.hud_scale)
                            .hint_text("empty = default")
                            .vertical_align(Align::Center),
                    );
                    ui.end_row();
                });
                ui.add_space(4.);
                ui.horizontal(|ui| {
                    if ui
                        .add_sized(
                            [100., 38.],
                            Button::new(RichText::new("Done").color(MUTED)).frame(false),
                        )
                        .clicked()
                    {
                        close = true;
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if primary_button(ui, [186., 38.], "Save uw-options.ini", self.live_io)
                            .clicked()
                        {
                            match write_uw_options_atomic(&path, &self.tools.uw_options) {
                                Ok(()) => {
                                    self.tools.mods[6] = self.tools.uw_options.enabled;
                                    let _ = save_visual_tweaks(
                                        &self.storage_dir,
                                        &self.tools.visual_tweaks(),
                                    );
                                    self.status = "uw-options.ini saved atomically.".into();
                                }
                                Err(e) => self.status = format!("Save failed: {e}"),
                            }
                        }
                    });
                });
            }
            Preview::ReShade => {
                let bin = self.paths.bin_dir();
                let ini_path = bin.join("ReShade.ini");
                let status_line = if let Some(ref dll) = self.tools.reshade.active_dll {
                    format!("Local ReShade active ({dll})")
                } else if let Some(ref dll) = self.tools.reshade.disabled_dll {
                    format!("Local ReShade disabled in _disabled/ ({dll})")
                } else if self.tools.reshade.ini_path.is_some() {
                    "ReShade.ini found (no local ReShade DLL detected)".into()
                } else {
                    "Not installed locally beside m6.exe (M6 Launcher never downloads ReShade)."
                        .into()
                };
                ui.colored_label(MUTED, "ReShade.ini");
                ui.separator();
                inset_box(ui, |ui| {
                    ui.label(status_line);
                });
                if self.tools.reshade.active_dll.is_some()
                    || self.tools.reshade.disabled_dll.is_some()
                {
                    let mut enabled = self.tools.reshade.active_dll.is_some();
                    if ui
                        .checkbox(&mut enabled, "Enable local ReShade DLL (moves to/from _disabled/)")
                        .changed()
                        && self.live_io
                    {
                        match set_reshade_dll_enabled(&bin, enabled) {
                            Ok(Some(dll)) => {
                                self.tools.reshade = detect_reshade(&bin);
                                self.tools.mods[7] = enabled;
                                self.status = if enabled {
                                    format!("ReShade DLL enabled ({dll}).")
                                } else {
                                    format!("ReShade DLL moved to _disabled/ ({dll}).")
                                };
                            }
                            Ok(None) => {}
                            Err(e) => self.status = e,
                        }
                    }
                }
                ui.label(RichText::new("Local preset .ini path (PresetPath=)").font(bold(13.)));
                let (_, browse) = path_browse_row(
                    ui,
                    &mut self.tools.reshade_preset_input,
                    "Local ReShade preset .ini",
                    self.live_io,
                );
                if browse {
                    if let Some(chosen) =
                        pick_local_file("Select ReShade preset", "Preset files", "*.ini")
                    {
                        self.tools.reshade_preset_input = chosen.to_string_lossy().into_owned();
                    }
                }
                let can_save = self.live_io && !self.tools.reshade_preset_input.trim().is_empty();
                ui.add_space(4.);
                ui.horizontal(|ui| {
                    if ui
                        .add_sized(
                            [100., 38.],
                            Button::new(RichText::new("Done").color(MUTED)).frame(false),
                        )
                        .clicked()
                    {
                        close = true;
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if primary_button(
                            ui,
                            [240., 38.],
                            "Update PresetPath in ReShade.ini",
                            can_save,
                        )
                        .clicked()
                        {
                            let chosen = PathBuf::from(self.tools.reshade_preset_input.trim());
                            match write_reshade_preset_atomic(&ini_path, &chosen) {
                                Ok(()) => {
                                    self.tools.reshade = detect_reshade(&bin);
                                    self.status = "ReShade.ini PresetPath updated atomically.".into();
                                }
                                Err(e) => self.status = format!("ReShade.ini error: {e}"),
                            }
                        }
                    });
                });
            }
        }
        close
    }
}

fn inspect_binary(path: &Path) -> Binary {
    Binary {
        hash: if path.is_file() {
            saves::sha256_file(path).unwrap_or_else(|_| "Unreadable".into())
        } else {
            "Missing".into()
        },
        detail: modified(path),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{click, frame};

    #[test]
    fn advisor_respects_boundaries_and_unknown_budgets() {
        let mut gpu = GpuInfo {
            live: true,
            dedicated_gib: 6.0,
            ..Default::default()
        };
        let mut profile = preset(0);
        gpu.budget_gib = pools(&profile);
        assert!(conflicts(&profile, &gpu).is_empty());
        profile.insert("reflex".into(), "off".into());
        assert!(conflicts(&profile, &gpu).is_empty());
        profile.insert("frame_generation".into(), "2x".into());
        assert!(conflicts(&profile, &gpu)[0].contains("Reflex"));
        gpu.budget_gib -= 0.01;
        profile.insert("console".into(), "series-x".into());
        assert_eq!(conflicts(&profile, &gpu).len(), 3);
        profile.insert("frame_generator".into(), "fsr".into());
        gpu.dedicated_gib = 8.;
        assert!(matches!(conflicts(&profile, &gpu).as_slice(), [s] if s.contains("DXGI")));
        gpu.live = false;
        assert!(conflicts(&profile, &gpu).is_empty());
        gpu.dedicated_gib = 6.;
        gpu.live = true;
        profile.insert("texture_detail".into(), "1 level down".into());
        assert_eq!(conflicts(&profile, &gpu).len(), 1);
    }

    #[test]
    fn binary_and_dll_inspection_preserves_local_files() {
        let dir = std::env::temp_dir().join(format!("m6-inspect-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let dlss = dir.join("dlss");
        std::fs::create_dir(&dlss).unwrap();
        let dll = dlss.join(DLLS[0]);
        let fixture = b"launcher inspection fixture";
        std::fs::write(&dll, fixture).unwrap();
        let mut tools = Tools::default();
        tools.read_dlls(&dir, Path::new(""));
        let inspected = inspect_binary(&dll);
        assert_eq!(inspected.hash.len(), 64);
        assert_eq!(inspected.hash, tools.dlls[0].hash);
        assert!(inspected.detail.ends_with("UTC"));
        // Local bin/dlss wins over system sources; missing DLLs may auto-detect from NVIDIA Driver/SDK.
        assert!(
            tools.dlls[1].hash.is_empty()
                || tools.dlls[1].detail.contains("NVIDIA Driver")
                || tools.dlls[1].detail.contains("NVIDIA SDK")
        );
        assert_eq!(std::fs::read(&dll).unwrap(), fixture);
        std::fs::remove_file(dll).unwrap();
        std::fs::remove_dir(dlss).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn navigate_nine_tabs_and_preview_without_writing() {
        let ctx = Context::default();
        setup(&ctx);
        let mut app = Launcher::default();
        let initial = app.config.clone();
        let temp = std::env::temp_dir().join(format!("m6-preview-{}", std::process::id()));
        app.storage_dir = temp.clone();
        assert!(!temp.exists());
        for (i, caption) in SIDEBAR.into_iter().zip([
            "Home",
            "Display",
            "Graphics",
            "Interface",
            "Controls",
            "Hardware",
            "Files & logs",
            "Save manager",
            "Mods & DLLs",
        ]) {
            click(&ctx, &mut app, caption);
            assert_eq!(app.tab, i);
            let visible = frame(&ctx, &mut app, vec![]);
            assert!(visible
                .iter()
                .any(|(s, p)| p.x > 210. && s == if i == 0 { "Mission 6" } else { caption }));
        }
        click(&ctx, &mut app, "Loose mods");
        assert!(app.tools.mods[1]);
        click(&ctx, &mut app, "Swap local DLL…");
        assert_eq!(app.modal, Some(Dialog::Preview(Preview::Swap(0))));
        click(&ctx, &mut app, "Done");
        click(&ctx, &mut app, "Files & logs");
        click(&ctx, &mut app, "Compare two playlogs");
        assert_eq!(app.tools.compare, [0, 1]);
        click(&ctx, &mut app, "Done");
        click(&ctx, &mut app, "Home");
        click(&ctx, &mut app, "Create shortcut…");
        assert_eq!(app.modal, Some(Dialog::Preview(Preview::Shortcut)));
        click(&ctx, &mut app, "Start Menu (App list)");
        assert_eq!(app.tools.shortcut, 1);
        click(&ctx, &mut app, "Headless launch (--play)");
        assert_eq!(app.tools.shortcut, 3);
        click(&ctx, &mut app, "Done");
        click(&ctx, &mut app, "Hardware  ›");
        assert_eq!(app.tab, 4);
        assert_eq!(app.config, initial);
        assert_eq!(app.profile, preset(0));
        assert!(app.running_child.is_none());
        assert!(!temp.exists());
    }

    #[test]
    fn rebind_detects_duplicates_and_reset_restores_defaults() {
        let ctx = Context::default();
        setup(&ctx);
        let mut app = Launcher::default();
        click(&ctx, &mut app, "Controls");
        click(&ctx, &mut app, "Menu mouse");
        assert!(app.tools.mouse);
        click(&ctx, &mut app, "Move forward");
        let press = |key| Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        let labels = frame(&ctx, &mut app, vec![press(Key::S)]);
        assert!(app.tools.duplicate(0) && app.tools.duplicate(1));
        assert!(labels.iter().any(|(s, _)| s == "Duplicate"));
        click(&ctx, &mut app, "Reset defaults");
        assert!(!app.tools.duplicate(1));
        assert_eq!(app.tools.key(0), Key::W);
        click(&ctx, &mut app, "Combat");
        let labels = frame(&ctx, &mut app, vec![]);
        assert!(labels.iter().any(|(s, _)| s == "Reload"));
        assert!(!labels.iter().any(|(s, _)| s == "Move forward"));
        assert_eq!(app.profile, preset(0));
    }

    #[test]
    fn preview_modals_and_preflight_do_not_change_launch_inputs() {
        let ctx = Context::default();
        setup(&ctx);
        let mut app = Launcher::default();
        let path = app.paths.m6_exe.clone();
        app.tools.system = System {
            nv_heap: ShaderHeapStatus::Unchecked,
            commit: Some(4.),
            free: Some(0.99),
            ac: Some(false),
        };
        assert_eq!(
            app.checks().map(|row| row.2),
            [AMBER, GREEN, RED, AMBER, AMBER]
        );
        app.runtime.playlog_tail.push("FATAL crash".into());
        assert!(frame(&ctx, &mut app, vec![])
            .iter()
            .any(|(s, _)| s.contains("Check memory limits")));
        for action in [
            Preview::Export,
            Preview::Log,
            Preview::Rollback(2),
            Preview::Folder,
        ] {
            app.open(Dialog::Preview(action), 0.0);
            click(&ctx, &mut app, "Done");
            assert_eq!(app.modal, None);
        }
        assert_eq!(app.paths.m6_exe, path);
        assert_eq!(app.profile, preset(0));
    }
}
