#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod art;
mod controls_io;
mod ini;
mod launch;
mod logs;
mod mods_io;
mod nv_preflight;
mod overlays_io;
mod phase2;
mod profile;
mod profiles_io;
mod saves;
mod shortcuts;
mod steam_shortcut;
mod updater;
mod vram;

use std::path::PathBuf;
use std::process::Child;
use std::sync::mpsc;
use std::time::Duration;

use art::*;
use eframe::egui::*;
use controls_io::write_controls_ini_atomic;
use ini::write_ini_atomic_with_rain_fix;
use launch::{
    build_launch_plan_full, find_visible_window_for_pid, foreground_process_window, format_elapsed,
    format_powershell_command, inspect_runtime, is_window_foreground, read_launch_tail, spawn_game,
    LaunchPhase, LaunchPlan, LaunchProgress, RuntimePaths, RuntimeStatus,
};
use logs::{pick_local_file, pick_local_folder};
use profile::*;
use profiles_io::{
    app_data_dir, create_named_profile, delete_named_profile, derive_paths_for_m6_exe,
    detect_config, load_config, load_custom_profile, load_named_profiles, save_config,
    save_custom_profile, save_named_profile, LauncherConfig, NamedProfile,
};
use saves::{
    backup_slot, format_bytes, has_active_story_saves, list_backups, list_playthroughs,
    restore_playthrough, restore_slot, scan_slots, start_fresh_save, BackupEntry, SaveSetEntry,
    SaveSlot,
};
use updater::{
    resolved_download_target, start_download_latest, DownloadJob, REPO_DISPLAY,
};
use vram::{query_gpu_info, GpuInfo};

const TABS: [&str; 9] = [
    "Home",
    "Display",
    "Graphics",
    "Interface",
    "Hardware",
    "Files & logs",
    "Save manager",
    "Controls",
    "Mods & DLLs",
];
// Keep existing settings section IDs stable.
const SIDEBAR: [usize; 9] = [0, 1, 2, 3, 7, 4, 5, 6, 8];
const PRESET_CARDS: [(&str, &str); 4] = [
    (
        "Series S defaults   ·   Full textures",
        "Frame generation off   ·   2400 MiB stream",
    ),
    (
        "DLSS Balanced (K)   ·   2× FG   ·   8× AF",
        "Density 80%   ·   Blur off",
    ),
    (
        "Series X   ·   DLSS Quality (K)   ·   2× FG   ·   16× AF",
        "Draw 125%   ·   RT Crisp   ·   3200 MiB",
    ),
    (
        "DLSS Performance (K)   ·   2× FG   ·   Reflex Boost",
        "Textures −1   ·   Draw 80%   ·   Density 65%   ·   2000 MiB",
    ),
];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Dialog {
    Play,
    Launching,
    Profiles,
    Import,
    Backup,
    Restore(usize),
    NewSave,
    RestoreSet(usize),
    DownloadM6,
    Preview(phase2::Preview),
    Error,
}

struct RuntimeSnapshot {
    system: phase2::System,
    installed_date: String,
    gpu: GpuInfo,
    runtime: RuntimeStatus,
    last_run: logs::PlaylogSummary,
}

enum BgResult {
    Hardware {
        system: phase2::System,
        gpu: GpuInfo,
    },
    Runtime(Box<RuntimeSnapshot>),
    Saves {
        slots: Vec<SaveSlot>,
        playthroughs: Vec<SaveSetEntry>,
    },
    Mods(Box<phase2::ModsSnapshot>),
    Steam {
        install: Option<steam_shortcut::SteamInstall>,
        running: bool,
    },
}

struct Launcher {
    tab: usize,
    profile: Profile,
    base: usize,
    custom: bool,
    saved: Option<(usize, Profile)>,
    named_profiles: Vec<NamedProfile>,
    active_named: Option<String>,
    new_preset_name: String,
    modal: Option<Dialog>,
    input: String,
    status: String,
    startup_error: Option<String>,
    slot: usize,
    advanced: bool,
    dry_run: bool,
    live_io: bool,
    storage_dir: PathBuf,
    config: LauncherConfig,
    paths: RuntimePaths,
    gpu: GpuInfo,
    runtime: RuntimeStatus,
    slots: Vec<SaveSlot>,
    backups: Vec<BackupEntry>,
    playthroughs: Vec<SaveSetEntry>,
    new_save_name: String,
    new_save_keep_settings: bool,
    download_job: Option<DownloadJob>,
    download_error: Option<String>,
    download_done: Option<String>,
    running_child: Option<Child>,
    launch_state: Option<LaunchProgress>,
    pending_foreground: Option<(isize, u32, u8, f64)>,
    foregrounded_pid: Option<u32>,
    cached_play_plan: Option<Result<LaunchPlan, String>>,
    dirty_persist: bool,
    dirty_controls: bool,
    bg_rx: Vec<mpsc::Receiver<BgResult>>,
    tools: phase2::Tools,
    tab_anim: Transition,
    modal_anim: Transition,
    close_popup_next: bool,
}

impl Default for Launcher {
    // Pure in-memory default used by unit tests (zero real disk/DXGI/cache access).
    fn default() -> Self {
        let config = LauncherConfig::default();
        let paths = RuntimePaths::from_config(&config);
        Self {
            tab: 0,
            profile: preset(0),
            base: 0,
            custom: false,
            saved: None,
            named_profiles: Vec::new(),
            active_named: None,
            new_preset_name: String::new(),
            modal: None,
            input: String::new(),
            status: String::new(),
            startup_error: None,
            slot: 0,
            advanced: false,
            dry_run: false,
            live_io: false,
            storage_dir: std::env::temp_dir().join("m6-launcher-offline"),
            config,
            paths,
            gpu: GpuInfo::default(),
            runtime: RuntimeStatus::default(),
            slots: Vec::new(),
            backups: Vec::new(),
            playthroughs: Vec::new(),
            new_save_name: "Playthrough 1".into(),
            new_save_keep_settings: true,
            download_job: None,
            download_error: None,
            download_done: None,
            running_child: None,
            launch_state: None,
            pending_foreground: None,
            foregrounded_pid: None,
            cached_play_plan: None,
            dirty_persist: false,
            dirty_controls: false,
            bg_rx: Vec::new(),
            tools: phase2::Tools::default(),
            tab_anim: Transition::instant(),
            modal_anim: Transition::instant(),
            close_popup_next: false,
        }
    }
}

impl Launcher {
    fn new_live(startup_error: Option<String>) -> Self {
        let storage_dir = app_data_dir();
        let config = load_config(&storage_dir);
        let paths = RuntimePaths::from_config(&config);
        let saved = load_custom_profile(&storage_dir);
        let named_profiles = load_named_profiles(&storage_dir);
        let base = config.base_preset.min(NAMES.len() - 1);
        let (profile, custom, active_named) = if config.active_profile == "Custom" {
            if let Some((_, ref p)) = saved {
                (p.clone(), true, None)
            } else {
                (preset(base), false, None)
            }
        } else if let Some(named) = named_profiles
            .iter()
            .find(|n| n.name.eq_ignore_ascii_case(&config.active_profile))
        {
            (named.profile.clone(), true, Some(named.name.clone()))
        } else {
            (preset(base), false, None)
        };
        let gpu = query_gpu_info();
        let runtime = inspect_runtime(&paths);
        let reduced = reduced_motion_enabled();
        let initial_modal = startup_error.as_ref().map(|_| Dialog::Error);
        let mut app = Self {
            tab: 0,
            profile,
            base,
            custom,
            saved,
            named_profiles,
            active_named,
            new_preset_name: String::new(),
            modal: initial_modal,
            input: String::new(),
            status: String::new(),
            startup_error,
            slot: 0,
            advanced: false,
            dry_run: false,
            live_io: true,
            storage_dir,
            config,
            paths,
            gpu,
            runtime,
            slots: Vec::new(),
            backups: Vec::new(),
            playthroughs: Vec::new(),
            new_save_name: "Playthrough 1".into(),
            new_save_keep_settings: true,
            download_job: None,
            download_error: None,
            download_done: None,
            running_child: None,
            launch_state: None,
            pending_foreground: None,
            foregrounded_pid: None,
            cached_play_plan: None,
            dirty_persist: false,
            dirty_controls: false,
            bg_rx: Vec::new(),
            tools: phase2::Tools::default(),
            tab_anim: Transition::live(reduced),
            modal_anim: Transition::live(reduced),
            close_popup_next: false,
        };
        app.tools.read_system(&app.paths.m6_exe);
        app.tools.installed_date = phase2::modified(&app.paths.m6_exe);
        app.tools.read_last_run(app.runtime.playlog_path.as_deref());
        app.tools.load_controls_from(&app.storage_dir);
        app.tools.load_visual_tweaks_from(&app.storage_dir);
        app.tools
            .refresh_mods(&app.paths.bin_dir(), &app.paths.game_dir, &app.storage_dir);
        app.refresh_saves();
        app
    }

    fn backups_root(&self) -> PathBuf {
        self.storage_dir.join("save-backups")
    }

    fn refresh_saves(&mut self) {
        self.slots = scan_slots(&self.paths.saves_dir());
        if self.slot >= self.slots.len() {
            self.slot = 0;
        }
        self.refresh_slot_backups();
        self.playthroughs = list_playthroughs(&self.backups_root());
    }

    fn refresh_slot_backups(&mut self) {
        self.backups = self
            .slots
            .get(self.slot)
            .map(|s| list_backups(&self.backups_root(), &s.id))
            .unwrap_or_default();
    }

    fn poll_bg(&mut self) {
        let mut finished = Vec::new();
        self.bg_rx.retain(|rx| match rx.try_recv() {
            Ok(res) => {
                finished.push(res);
                false
            }
            Err(mpsc::TryRecvError::Empty) => true,
            Err(mpsc::TryRecvError::Disconnected) => false,
        });
        for res in finished {
            match res {
                BgResult::Hardware { system, gpu } => {
                    self.tools.apply_system_snapshot(system);
                    self.gpu = gpu;
                }
                BgResult::Runtime(snap) => {
                    let RuntimeSnapshot {
                        system,
                        installed_date,
                        gpu,
                        runtime,
                        last_run,
                    } = *snap;
                    self.tools.apply_system_snapshot(system);
                    self.tools.installed_date = installed_date;
                    self.gpu = gpu;
                    self.runtime = runtime;
                    self.tools.last_run = last_run;
                }
                BgResult::Saves {
                    slots,
                    playthroughs,
                } => {
                    self.slots = slots;
                    if self.slot >= self.slots.len() {
                        self.slot = 0;
                    }
                    self.refresh_slot_backups();
                    self.playthroughs = playthroughs;
                }
                BgResult::Mods(snap) => {
                    self.tools.apply_mods_snapshot(*snap);
                }
                BgResult::Steam { install, running } => {
                    self.tools.apply_steam_snapshot(install, running);
                }
            }
        }
    }

    fn spawn_bg_hardware(&mut self, ctx: Context) {
        if !self.live_io {
            return;
        }
        let m6_exe = self.paths.m6_exe.clone();
        let (tx, rx) = mpsc::channel();
        self.bg_rx.push(rx);
        std::thread::spawn(move || {
            let system = phase2::Tools::query_system_snapshot(&m6_exe);
            let gpu = query_gpu_info();
            let _ = tx.send(BgResult::Hardware { system, gpu });
            ctx.request_repaint();
        });
    }

    fn spawn_bg_runtime(&mut self, ctx: Context) {
        if !self.live_io {
            return;
        }
        let paths = self.paths.clone();
        let (tx, rx) = mpsc::channel();
        self.bg_rx.push(rx);
        std::thread::spawn(move || {
            let system = phase2::Tools::query_system_snapshot(&paths.m6_exe);
            let installed_date = phase2::modified(&paths.m6_exe);
            let gpu = query_gpu_info();
            let runtime = inspect_runtime(&paths);
            let last_run = runtime
                .playlog_path
                .as_deref()
                .filter(|p| p.is_file())
                .and_then(|p| logs::parse_playlog_file(p).ok())
                .unwrap_or_default();
            let _ = tx.send(BgResult::Runtime(Box::new(RuntimeSnapshot {
                system,
                installed_date,
                gpu,
                runtime,
                last_run,
            })));
            ctx.request_repaint();
        });
    }

    fn spawn_bg_saves(&mut self, ctx: Context) {
        if !self.live_io {
            return;
        }
        let saves_dir = self.paths.saves_dir();
        let backups_root = self.backups_root();
        let (tx, rx) = mpsc::channel();
        self.bg_rx.push(rx);
        std::thread::spawn(move || {
            let slots = scan_slots(&saves_dir);
            let playthroughs = list_playthroughs(&backups_root);
            let _ = tx.send(BgResult::Saves {
                slots,
                playthroughs,
            });
            ctx.request_repaint();
        });
    }

    fn spawn_bg_mods(&mut self, ctx: Context) {
        if !self.live_io {
            return;
        }
        let bin = self.paths.bin_dir();
        let game_dir = self.paths.game_dir.clone();
        let storage_dir = self.storage_dir.clone();
        let (tx, rx) = mpsc::channel();
        self.bg_rx.push(rx);
        std::thread::spawn(move || {
            let snap = phase2::Tools::query_mods_snapshot(&bin, &game_dir, &storage_dir);
            let _ = tx.send(BgResult::Mods(Box::new(snap)));
            ctx.request_repaint();
        });
    }

    fn spawn_bg_steam(&mut self, ctx: Context) {
        if !self.live_io {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.bg_rx.push(rx);
        std::thread::spawn(move || {
            let install = steam_shortcut::discover_steam_install();
            let running = steam_shortcut::is_steam_running();
            let _ = tx.send(BgResult::Steam { install, running });
            ctx.request_repaint();
        });
    }

    fn refresh_runtime(&mut self) {
        if self.live_io {
            self.tools.read_system(&self.paths.m6_exe);
            self.tools.installed_date = phase2::modified(&self.paths.m6_exe);
            self.gpu = query_gpu_info();
            self.runtime = inspect_runtime(&self.paths);
            self.tools.read_last_run(self.runtime.playlog_path.as_deref());
        }
    }

    fn persist_config(&mut self) {
        if !self.live_io {
            return;
        }
        if self.custom && self.active_named.is_none() {
            if let Err(e) = save_custom_profile(&self.storage_dir, self.base, &self.profile) {
                self.status = format!("Custom profile save failed: {e}");
                return;
            }
            self.saved = Some((self.base, self.profile.clone()));
        }
        self.config.active_profile = self.name().into();
        self.config.base_preset = self.base;
        if let Err(e) = save_config(&self.storage_dir, &self.config) {
            self.status = format!("Config save failed: {e}");
        }
    }

    fn note(&self, tab: usize) -> String {
        match tab {
            1 => "Output, upscaling and frame generation".into(),
            2 => "Texture quality, world detail and lighting".into(),
            3 => "HUD and camera".into(),
            4 => format!(
                "{}    /    {:.1} GiB    /    DXGI budget {:.2} GiB",
                self.gpu.name, self.gpu.dedicated_gib, self.gpu.budget_gib
            ),
            5 => format!(
                "Read-only status   /   Title {}",
                self.paths.title_id
            ),
            6 => format!(
                "{} slot(s)   /   Copy-only backups with SHA-256 manifests",
                self.slots.len()
            ),
            7 => "Controller preferences and key bindings   /   Persists to controls.json".into(),
            8 => "Local files only   /   Non-destructive toggles & SHA-256 backups".into(),
            _ => String::new(),
        }
    }

    fn name(&self) -> &str {
        if let Some(ref named) = self.active_named {
            named.as_str()
        } else if self.custom {
            "Custom"
        } else {
            NAMES[self.base]
        }
    }

    fn choose(&mut self, i: usize) {
        self.base = i;
        self.profile = preset(i);
        self.custom = false;
        self.active_named = None;
        self.status.clear();
        self.persist_config();
    }

    fn choose_named(&mut self, named: &NamedProfile) {
        self.base = named.base_preset.min(NAMES.len() - 1);
        self.profile = named.profile.clone();
        self.custom = true;
        self.active_named = Some(named.name.clone());
        self.status.clear();
        self.persist_config();
    }

    fn switch_tab(&mut self, tab: usize, now: f64) {
        if self.tab != tab {
            self.tab = tab;
            self.tab_anim.trigger(now);
            self.close_popup_next = true;
        }
        self.tools.listening = None;
        self.status.clear();
    }

    fn open(&mut self, d: Dialog, now: f64) {
        self.status.clear();
        if d == Dialog::Play {
            let tweaks = self.tools.visual_tweaks();
            let controls = self.tools.controls_config();
            self.cached_play_plan = Some(build_launch_plan_full(
                &self.paths,
                &self.profile,
                &tweaks,
                &controls,
            ));
        } else {
            self.cached_play_plan = None;
        }
        if d == Dialog::Preview(phase2::Preview::Compare) {
            self.tools.compare = [0, 1];
        }
        self.tools.listening = None;
        self.modal = Some(d);
        self.modal_anim.trigger(now);
        self.close_popup_next = true;
    }

    fn chrome(&mut self, ui: &mut Ui, w: f32, h: f32) {
        let p = &ui.painter().clone();
        p.rect_filled(rect(0., 0., 204., h), 0, RAIL);
        logo(p);
        let spacing = ((h - 268.) / 8.).clamp(45., 53.);
        let active_idx = SIDEBAR
            .iter()
            .position(|&tab_id| tab_id == self.tab)
            .unwrap_or(0);
        let active_target_y = 102. + spacing * active_idx as f32;
        let active_y = anim_f32(ui, Id::new("sidebar_active_y"), active_target_y, 0.22);
        // Smooth gliding active sidebar pill + left coral indicator bar.
        p.rect_filled(rect(14., active_y, 176., 44.), 8, rgb(0x302126));
        p.rect_filled(rect(14., active_y + 12., 3., 20.), 1.5, ACCENT);

        for (index, i) in SIDEBAR.into_iter().enumerate() {
            let name = TABS[i];
            let y = 102. + spacing * index as f32;
            let r = rect(14., y, 176., 44.);
            let resp = hit(ui, r, name);
            if resp.clicked() {
                self.switch_tab(i, ui.input(|inp| inp.time));
                let ctx = ui.ctx().clone();
                if i == 5 {
                    self.spawn_bg_runtime(ctx);
                } else if i == 6 {
                    self.spawn_bg_saves(ctx);
                } else if i == 8 {
                    self.spawn_bg_mods(ctx);
                } else if i == 4 {
                    self.spawn_bg_hardware(ctx);
                }
            }
            let is_active = i == self.tab;
            let hov_t = anim_bool(ui, resp.id.with("hov"), resp.hovered() && !is_active, 0.14);
            let act_t = anim_bool(ui, resp.id.with("act"), is_active, 0.18);
            if hov_t > 0.01 {
                p.rect_filled(r, 8, lerp_color(Color32::TRANSPARENT, PANEL, hov_t));
            }
            let base_c = lerp_color(MUTED, FG, hov_t);
            let c = lerp_color(base_c, rgb(0xff928d), act_t);
            let symbol = [0, 1, 2, 3, 4, 5, 9, 11, 12][i];
            icon(p, symbol, pos2(29., y + 10.), c);
            label(p, 66., y + 22., 15., is_active, c, name);
        }
        if h > 620. {
            p.rect_filled(rect(28., h - 105., 148., 1.), 0, LINE);
            label(p, 28., h - 68., 15., true, FG, "M6 Launcher");
        }
        let footer = if self.running_child.is_some() {
            "Running M6…"
        } else if self.live_io {
            if self.profile["console"] == "series-x" {
                "Series X   /   Windows"
            } else {
                "Series S   /   Windows"
            }
        } else {
            "Offline   /   Test"
        };
        let footer_y = h - if h > 620. { 44. } else { 23. };
        label(p, 28., footer_y, 12., false, MUTED, footer);

        let lbl_hit = hit(ui, rect(240., 18., 104., 18.), "Active profile label");
        label(p, 240., 26., 12., false, MUTED, "Active profile");
        let box_r = rect(240., 38., 240., 36.);
        let active = hit(ui, box_r, "Active profile");
        let menu_id = active.id.with("menu");
        if lbl_hit.clicked() {
            ui.memory_mut(|m| m.toggle_popup(menu_id));
        }
        let open = ui.memory(|m| m.is_popup_open(menu_id));
        let truncated =
            draw_dropdown_trigger(ui, p, active.id, box_r, self.name(), active.hovered(), open, 8);
        let active = if truncated {
            active.on_hover_text(self.name())
        } else {
            active
        };
        let named_list = self.named_profiles.clone();
        let has_saved = self.saved.is_some();
        let item_count = NAMES.len() + named_list.len() + usize::from(has_saved) + 2;
        let mut all_labels: Vec<&str> = NAMES.to_vec();
        for np in &named_list {
            all_labels.push(np.name.as_str());
        }
        if has_saved {
            all_labels.push("Custom");
        }
        all_labels.push("Manage profiles / New preset…");
        let menu_w = dropdown_menu_width(ui, box_r.width(), all_labels);
        menu(ui, &active, item_count, menu_w, lbl_hit.clicked(), |ui, w| {
            for (i, name) in NAMES.iter().enumerate() {
                if dropdown_item(ui, w, !self.custom && self.base == i, name).clicked() {
                    self.choose(i);
                    ui.memory_mut(|m| m.close_popup());
                }
            }
            if !named_list.is_empty() {
                ui.separator();
                for np in &named_list {
                    let selected = self.active_named.as_deref() == Some(np.name.as_str());
                    if dropdown_item(ui, w, selected, &np.name).clicked() {
                        self.choose_named(np);
                        ui.memory_mut(|m| m.close_popup());
                    }
                }
            }
            if let Some((i, saved)) = self.saved.clone() {
                if dropdown_item(ui, w, self.custom && self.active_named.is_none(), "Custom")
                    .clicked()
                {
                    self.profile = saved;
                    self.base = i;
                    self.custom = true;
                    self.active_named = None;
                    self.persist_config();
                    ui.memory_mut(|m| m.close_popup());
                }
            }
            ui.separator();
            if dropdown_action(ui, w, "Manage profiles / New preset…").clicked() {
                self.open(Dialog::Profiles, ui.input(|inp| inp.time));
                ui.memory_mut(|m| m.close_popup());
            }
        });
        let used = pools(&self.profile);
        let x = w - 430.;
        let budget = self.gpu.budget_gib;
        label(p, x, 34., 13., false, MUTED, "VRAM pools");
        let budget_label = if budget > 0. {
            format!("{used:.2} / {budget:.2} GiB")
        } else {
            format!("{used:.2} GiB")
        };
        p.text(
            pos2(x + 228., 34.),
            Align2::RIGHT_CENTER,
            budget_label,
            FontId::proportional(13.),
            FG,
        );
        p.rect_filled(rect(x, 56., 228., 5.), 3, rgb(0x38383f));
        let fill = if budget > 0. {
            (used / budget).clamp(0., 1.)
        } else {
            0.
        };
        let smooth_fill = anim_f32(ui, Id::new("vram_pool_fill"), fill, 0.24).clamp(0., 1.);
        if smooth_fill > 0.001 {
            p.rect_filled(rect(x, 56., 228. * smooth_fill, 5.), 3, ACCENT);
        }
        let vram_tip = if self.gpu.live && budget > 0. {
            format!(
                "Streaming + kept mips vs live DXGI budget ({:.2} GiB) on {}.\nCurrent local VRAM usage: {:.2} GiB / {:.1} GiB dedicated.",
                self.gpu.budget_gib, self.gpu.name, self.gpu.usage_gib, self.gpu.dedicated_gib
            )
        } else {
            "Streaming + kept mips pool estimate.\nDXGI live VRAM budget unavailable.".into()
        };
        ui.interact(rect(x, 18., 228., 54.), ui.id().with("pools"), Sense::hover())
            .on_hover_text(vram_tip);

        let play = rect(w - 168., 23., 132., 48.);
        let running = self.running_child.is_some();
        let resp = hit(ui, play, "Play").on_hover_text(if running {
            "M6 is currently running."
        } else {
            "Review command, write settings.ini, and launch M6."
        });
        let play_hov = anim_bool(ui, resp.id.with("hov"), resp.hovered() && !running, 0.14);
        p.rect_filled(
            play,
            9,
            if running {
                rgb(0x282832)
            } else {
                lerp_color(ACCENT, rgb(0xff9996), play_hov)
            },
        );
        if running {
            p.rect_stroke(
                play,
                9,
                Stroke::new(1.0_f32, rgb(0x363642)),
                StrokeKind::Inside,
            );
            p.text(play.center(), Align2::CENTER_CENTER, "Running…", bold(15.), MUTED);
        } else {
            path(
                p,
                play.min + vec2(35., 16.),
                &[[1, 1], [14, 8], [1, 15]],
                INK,
                0.,
            );
            label(p, play.left() + 60., 47., 17., true, INK, "Play");
            if resp.clicked() {
                self.open(Dialog::Play, ui.input(|inp| inp.time));
            }
        }
        p.rect_filled(rect(240., 93., w - 276., 1.), 0, LINE);
    }

    fn home(&mut self, ui: &Ui, r: Rect) -> f32 {
        let p = ui.painter();
        let x = r.left();
        let y = r.top();
        let hero = rect(x, y, r.width(), 160.);
        p.rect_filled(hero, 14, rgb(0x1c1b21));
        signal(p, hero);
        let val = |k: &str| display(k, &self.profile[k]);
        label(
            p,
            x + 32.,
            y + 34.,
            15.,
            true,
            rgb(0xff928d),
            format!("Xbox {}", val("console")),
        );
        label(p, x + 30., y + 77., 48., true, FG, "Mission 6");
        label(
            p,
            x + 32.,
            y + 126.,
            15.,
            false,
            rgb(0xc2c1cd),
            format!(
                "{}    /    {}    /    {} FPS cap",
                val("resolution"),
                val("upscaler"),
                val("frame_rate")
            ),
        );
        let y = self.advisor(ui, x, y + 170., r.width()) - 170.;
        label(p, x, y + 198., 19., true, FG, "Presets");
        if link(
            ui,
            rect(r.right() - 320., y + 183., 152., 30.),
            "Create shortcut…",
        ) {
            self.open(
                Dialog::Preview(phase2::Preview::Shortcut),
                ui.input(|inp| inp.time),
            );
            self.spawn_bg_steam(ui.ctx().clone());
        }
        if link(
            ui,
            rect(r.right() - 146., y + 183., 146., 30.),
            "Manage profiles",
        ) {
            self.open(Dialog::Profiles, ui.input(|inp| inp.time));
        }
        let gap = 16.;
        let card_w = (r.width() - gap) / 2.;
        let card_h = 88.;
        let grid_top = y + 222.;
        for i in 0..4 {
            let col = (i % 2) as f32;
            let row_i = (i / 2) as f32;
            let cx = x + col * (card_w + gap);
            let cy = grid_top + row_i * (card_h + 14.);
            let card = rect(cx, cy, card_w, card_h);
            let resp = hit(ui, card, NAMES[i]);
            if resp.clicked() {
                self.choose(i);
            }
            let selected = !self.custom && i == self.base;
            let sel_t = anim_bool(ui, resp.id.with("sel"), selected, 0.20);
            let hov_t = anim_bool(ui, resp.id.with("hov"), resp.hovered() && !selected, 0.14);
            let base_bg = lerp_color(PANEL, rgb(0x24242d), hov_t);
            let card_bg = lerp_color(base_bg, rgb(0x281e23), sel_t);
            let base_border = lerp_color(rgb(0x2b2b34), rgb(0x3f3f4e), hov_t);
            let card_border = lerp_color(base_border, rgb(0xb76162), sel_t);
            p.rect_filled(card, 10, card_bg);
            p.rect_stroke(
                card,
                10,
                Stroke::new(1.0_f32, card_border),
                StrokeKind::Inside,
            );
            label(p, cx + 18., cy + 24., 15.5, true, FG, NAMES[i]);
            let (line1, line2) = PRESET_CARDS[i];
            label(p, cx + 18., cy + 48., 12.5, false, MUTED, line1);
            label(p, cx + 18., cy + 66., 12.5, false, MUTED, line2);
            let center = pos2(card.right() - 26., card.center().y);
            p.circle_stroke(
                center,
                9.,
                Stroke::new(1.5_f32, lerp_color(rgb(0x656570), ACCENT, sel_t)),
            );
            if sel_t > 0.02 {
                p.circle_filled(center, 4.5 * sel_t, ACCENT);
            }
        }
        let note_y = grid_top + 2. * card_h + 28.;
        let foot = if self.active_named.is_some() {
            format!("Custom saved preset: {}.", self.name())
        } else if self.custom {
            format!("Modified draft based on {}.", NAMES[self.base])
        } else if self.base == 0 {
            "Series S defaults. No profile overrides.".into()
        } else {
            format!("Active preset: {}.", NAMES[self.base])
        };
        label(p, x, note_y, 12.5, false, MUTED, foot);
        self.last_run(ui, x, note_y + 20., r.width())
    }

    fn render_setting_group(
        &mut self,
        ui: &mut Ui,
        origin: Pos2,
        w: f32,
        heading: &str,
        keys: &str,
        compact: bool,
    ) -> f32 {
        let x = origin.x;
        let mut top = origin.y;
        if !heading.is_empty() {
            label(ui.painter(), x, top + 18., 16., true, FG, heading);
            top += 42.;
        }
        for key in keys.split_whitespace() {
            let hdr = hdr_range(key).is_some();
            if hdr && self.profile["hdr"] == "off" {
                continue;
            }
            let f = fields().find(|f| f.0 == key).unwrap();
            let height = 48.;
            let row = rect(x, top, w, height);
            top += height;
            if !ui.is_rect_visible(row) {
                continue;
            }
            let notice = self.tools.missing_dll_notice(self.live_io, key);
            let value = self.profile.get_mut(key).unwrap();
            if setting(ui, row, f, value, notice, compact) {
                self.custom = true;
                self.active_named = None;
                if ui.input(|i| i.pointer.any_down()) {
                    self.dirty_persist = true;
                } else {
                    self.dirty_persist = false;
                    self.persist_config();
                }
            }
        }
        top
    }

    fn settings(&mut self, ui: &mut Ui, x: f32, mut top: f32, w: f32) -> f32 {
        if self.tab == 4 {
            top = self.preflight(ui, x, top, w);
        }
        let right = x + w;
        if self.tab == 1 {
            // Two-column Display layout matching OpenPencil 24/24 design.
            let gap = 36.;
            let cw = (w - gap) / 2.;
            let left_y = self.render_setting_group(
                ui,
                pos2(x, top),
                cw,
                "Output & HDR",
                "display_mode resolution frame_rate sync_interval scaling_mode hdr hdr_peak_nits hdr_paper_white hdr_black_floor",
                true,
            );
            let right_y = self.render_setting_group(
                ui,
                pos2(x + cw + gap, top),
                cw,
                "Reconstruction & latency",
                "upscaler upscaler_mode dlss_preset upscaler_sharpening frame_generator frame_generation fg_fps_cap reflex ray_reconstruction frame_warp",
                true,
            );
            top = left_y.max(right_y);
        } else if self.tab == 2 {
            // Two-column Graphics layout matching OpenPencil 24/24 design.
            let gap = 36.;
            let cw = (w - gap) / 2.;
            let mut left_y = self.render_setting_group(
                ui,
                pos2(x, top),
                cw,
                "Textures & Filtering",
                "texture_detail texture_bias anisotropic_filtering vrs_mode",
                true,
            );
            left_y += 18.;
            left_y = self.render_setting_group(
                ui,
                pos2(x, left_y),
                cw,
                "World & Density",
                "draw_scale crowd_density traffic_density",
                true,
            );
            let right_y = self.render_setting_group(
                ui,
                pos2(x + cw + gap, top),
                cw,
                "Ray Tracing & Post-FX",
                "motion_blur taa rt_preset motion_blur_limit motion_blur_scale exposure gamma",
                true,
            );
            top = left_y.max(right_y);
        } else {
            for section in sections(self.tab, self.advanced) {
                top = self.render_setting_group(ui, pos2(x, top), w, section.0, section.1, false);
            }
        }
        top += 20.;
        match self.tab {
            3 => {
                let card = rect(x, top, w, 80.);
                ui.painter().rect_filled(card, 10, PANEL);
                ui.painter().rect_stroke(
                    card,
                    10,
                    Stroke::new(1.0_f32, rgb(0x2b2b34)),
                    StrokeKind::Inside,
                );
                label(
                    ui.painter(),
                    x + 20.,
                    top + 26.,
                    15.,
                    true,
                    FG,
                    "HUD preview",
                );
                label(
                    ui.painter(),
                    x + 20.,
                    top + 52.,
                    14.,
                    false,
                    MUTED,
                    format!(
                        "{}   /   {}",
                        display("hud_placement", &self.profile["hud_placement"]),
                        self.profile["hud_scale"]
                    ),
                );
                let left = right - 166.;
                let inset = if self.profile["hud_placement"] == "centered" {
                    27.
                } else {
                    7.
                };
                let scale = self.profile["hud_scale"]
                    .trim_end_matches('%')
                    .parse::<f32>()
                    .unwrap()
                    / 100.;
                ui.painter()
                    .rect_filled(rect(left, 10. + top, 130., 60.), 5, RAIL);
                for a in [left + inset, left + 130. - inset - 18. * scale] {
                    ui.painter().rect_filled(
                        rect(a, top + 63. - 5. * scale, 18. * scale, 5. * scale),
                        2,
                        ACCENT,
                    );
                }
                top += 80.;
            }
            4 => {
                let r = rect(x, top, w, 68.);
                let resp = hit(ui, r, "Advanced options");
                ui.painter()
                    .rect_filled(r, 10, if resp.hovered() { LINE } else { PANEL });
                ui.painter().rect_stroke(
                    r,
                    10,
                    Stroke::new(1.0_f32, rgb(0x2b2b34)),
                    StrokeKind::Inside,
                );
                label(
                    ui.painter(),
                    x + 20.,
                    top + 22.,
                    15.,
                    true,
                    FG,
                    "Advanced options",
                );
                label(
                    ui.painter(),
                    x + 20.,
                    top + 46.,
                    14.,
                    false,
                    MUTED,
                    "Runtime switches and profiling",
                );
                label(
                    ui.painter(),
                    right - 75.,
                    top + 34.,
                    14.,
                    true,
                    ACCENT,
                    if self.advanced { "Hide" } else { "Show" },
                );
                if resp.clicked() {
                    self.advanced = !self.advanced;
                }
                top += 68.;
            }
            _ => {}
        }
        top
    }

    fn apply_updated_paths(&mut self, status: String) {
        self.paths = RuntimePaths::from_config(&self.config);
        self.persist_config();
        self.refresh_runtime();
        if self.live_io {
            self.tools.refresh_mods(
                &self.paths.bin_dir(),
                &self.paths.game_dir,
                &self.storage_dir,
            );
            self.refresh_saves();
        }
        self.status = status;
    }

    fn files(&mut self, ui: &mut Ui, x: f32, mut top: f32, w: f32) -> f32 {
        let right = x + w;
        label(ui.painter(), x, top + 14., 16., true, FG, "Locations");
        top += 36.;

        let exe_text = self.paths.m6_exe.to_string_lossy().into_owned();
        let game_text = if self.paths.game_dir.as_os_str().is_empty() {
            "Not set — click Browse…".into()
        } else {
            self.paths.game_dir.to_string_lossy().into_owned()
        };
        let data_text = self.paths.data_dir.to_string_lossy().into_owned();
        let cache_text = self.paths.cache_dir.to_string_lossy().into_owned();

        let path_rows = [
            (
                "M6 executable",
                exe_text,
                Some(if self.runtime.exe_exists {
                    ("Verified", rgb(0x87d6b1))
                } else {
                    ("Missing", rgb(0xf3bf76))
                }),
            ),
            (
                "Game folder",
                game_text,
                Some(if self.runtime.game_ok {
                    ("Verified", rgb(0x87d6b1))
                } else {
                    ("Missing", rgb(0xf3bf76))
                }),
            ),
            ("Data folder", data_text, None),
            ("Cache folder", cache_text, None),
        ];

        for (i, (k, path_val, badge)) in path_rows.iter().enumerate() {
            let y = top + 48. * i as f32;
            let p = ui.painter();
            p.rect_filled(rect(x, y, w, 1.), 0, LINE);
            label(p, x, y + 24., 14.5, true, FG, k);

            if let Some((btxt, bcol)) = badge {
                let br = rect(x + 150., y + 13., 78., 22.);
                let bg = if *bcol == rgb(0x87d6b1) {
                    rgb(0x1d302a)
                } else {
                    rgb(0x372d23)
                };
                p.rect_filled(br, 11, bg);
                p.text(
                    br.center(),
                    Align2::CENTER_CENTER,
                    btxt,
                    FontId::proportional(11.5),
                    *bcol,
                );
            }

            let field_left = x + 242.;
            let field_right = if i == 0 { right - 216. } else { right - 104. };
            let field_r = rect(field_left, y + 8., (field_right - field_left).max(120.), 32.);
            p.rect_filled(field_r, 6, BG);
            p.rect_stroke(
                field_r,
                6,
                Stroke::new(1.0_f32, rgb(0x2d2d37)),
                StrokeKind::Inside,
            );
            let shown_path = if path_val.len() > 54 {
                format!("…{}", &path_val[path_val.len() - 52..])
            } else {
                path_val.clone()
            };
            p.with_clip_rect(field_r.shrink2(vec2(10., 0.))).text(
                pos2(field_r.left() + 10., field_r.center().y),
                Align2::LEFT_CENTER,
                shown_path,
                FontId::monospace(12.),
                if i <= 1 && badge.as_ref().is_some_and(|(_, c)| *c != rgb(0x87d6b1)) {
                    rgb(0xf3bf76)
                } else {
                    rgb(0xc2c1cd)
                },
            );

            if i == 0 {
                let dl_r = rect(right - 206., y + 8., 104., 32.);
                let dl_resp = hit(ui, dl_r, "Download m6.exe");
                let p = ui.painter();
                let highlight = !self.runtime.exe_exists;
                p.rect_filled(
                    dl_r,
                    7,
                    if highlight {
                        if dl_resp.hovered() {
                            rgb(0xff9996)
                        } else {
                            ACCENT
                        }
                    } else if dl_resp.hovered() {
                        LINE
                    } else {
                        PANEL
                    },
                );
                if !highlight {
                    p.rect_stroke(
                        dl_r,
                        7,
                        Stroke::new(1.0_f32, rgb(0x2d2d37)),
                        StrokeKind::Inside,
                    );
                }
                p.text(
                    dl_r.center(),
                    Align2::CENTER_CENTER,
                    "Download…",
                    FontId::proportional(13.),
                    if highlight { INK } else { FG },
                );
                if dl_resp.clicked() {
                    self.download_error = None;
                    self.download_done = None;
                    self.open(Dialog::DownloadM6, ui.input(|inp| inp.time));
                }
            }
            let btn_id = format!("Browse {k}");
            let r = rect(right - 94., y + 8., 94., 32.);
            let resp = hit(ui, r, &btn_id);
            let p = ui.painter();
            p.rect_filled(r, 7, if resp.hovered() { LINE } else { PANEL });
            p.rect_stroke(
                r,
                7,
                Stroke::new(1.0_f32, rgb(0x2d2d37)),
                StrokeKind::Inside,
            );
            p.text(
                r.center(),
                Align2::CENTER_CENTER,
                "Browse…",
                FontId::proportional(13.),
                FG,
            );
            if resp.clicked() && self.live_io {
                match i {
                    0 => {
                        if let Some(file) = pick_local_file(
                            "Select m6.exe",
                            "M6 executable (*.exe)",
                            "*.exe",
                        ) {
                            derive_paths_for_m6_exe(&mut self.config, &file);
                            self.apply_updated_paths(format!(
                                "M6 executable set (data/cache auto-derived): {}",
                                file.display()
                            ));
                        }
                    }
                    1 => {
                        if let Some(dir) = pick_local_folder(
                            "Select Xbox game folder (contains game_scarlett_master.exe)",
                        ) {
                            let s = dir.to_string_lossy().into_owned();
                            self.config.game_dir = s.clone();
                            self.apply_updated_paths(format!("Game folder set: {s}"));
                        }
                    }
                    2 => {
                        if let Some(dir) = pick_local_folder("Select M6 data folder") {
                            let s = dir.to_string_lossy().into_owned();
                            self.config.data_dir = s.clone();
                            self.apply_updated_paths(format!("Data folder set: {s}"));
                        }
                    }
                    3 => {
                        if let Some(dir) = pick_local_folder("Select M6 cache folder") {
                            let s = dir.to_string_lossy().into_owned();
                            self.config.cache_dir = s.clone();
                            self.apply_updated_paths(format!("Cache folder set: {s}"));
                        }
                    }
                    _ => {}
                }
            }
        }

        // Unified Diagnostics & log tail card matching OpenPencil 24/24 Files & logs.png.
        let diag_top = top + 48. * path_rows.len() as f32 + 16.;
        let log_h = 116.;
        let extra_custom = if self.tools.binary == 2 { 46. } else { 0. };
        let card_h = 294. + extra_custom;
        let card_r = rect(x, diag_top, w, card_h);
        let p = ui.painter();
        p.rect_filled(card_r, 12, PANEL);
        p.rect_stroke(
            card_r,
            12,
            Stroke::new(1.0_f32, rgb(0x2b2b34)),
            StrokeKind::Inside,
        );
        label(
            p,
            x + 20.,
            diag_top + 28.,
            16.,
            true,
            FG,
            "Diagnostics & log tail",
        );
        if button(
            ui,
            rect(x + w - 384., diag_top + 11., 106., 34.),
            "Auto-detect",
            false,
        ) && self.live_io
        {
            let detected = detect_config();
            self.config.m6_exe = detected.m6_exe;
            self.config.game_dir = detected.game_dir;
            self.config.data_dir = detected.data_dir;
            self.config.cache_dir = detected.cache_dir;
            self.config.logs_dir = detected.logs_dir;
            self.apply_updated_paths(
                "Paths auto-detected from launcher location & game-dir.txt.".into(),
            );
        }
        if button(
            ui,
            rect(x + w - 268., diag_top + 11., 96., 34.),
            "Refresh",
            false,
        ) {
            self.refresh_runtime();
            self.status = "Runtime status refreshed.".into();
        }
        if button(
            ui,
            rect(x + w - 162., diag_top + 11., 142., 34.),
            "Copy summary",
            false,
        ) {
            let summary = format!(
                "M6 Launcher summary\nExecutable: {}\nSHA-256: {}\nGame OK: {}\nTier-0 shaders: {}\nTier-0 pipelines: {}\nTier-1 PSOs: {}",
                self.paths.m6_exe.display(),
                self.runtime.exe_sha256,
                self.runtime.game_ok,
                self.runtime.tier0_shaders,
                self.runtime.tier0_pipelines,
                self.runtime.tier1_psos
            );
            ui.ctx().copy_text(summary);
            self.status = "Summary copied.".into();
        }

        let log_top = self.binary_selector(ui, x, diag_top + 56., w) + 4.;
        let log_rect = rect(x + 20., log_top, w - 40., log_h);
        ui.painter().rect_filled(log_rect, 8, BG);
        ui.painter().rect_stroke(
            log_rect,
            8,
            Stroke::new(1.0_f32, rgb(0x2b2b34)),
            StrokeKind::Inside,
        );
        let inner = log_rect.shrink(10.);
        let outer_clip = ui.clip_rect();
        if inner.height() > 4. && inner.intersects(outer_clip) {
            let mut child = ui.new_child(UiBuilder::new().max_rect(inner).id_salt("playlog_box"));
            child.set_clip_rect(inner.intersect(outer_clip));
            ScrollArea::vertical()
                .id_salt("playlog_tail")
                .max_height(inner.height())
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show(&mut child, |ui| {
                    if self.runtime.playlog_tail.is_empty() {
                        ui.label(
                            RichText::new("No play.log entries found.")
                                .font(FontId::monospace(12.))
                                .color(MUTED),
                        );
                    } else {
                        for line in &self.runtime.playlog_tail {
                            ui.label(
                                RichText::new(line)
                                    .font(FontId::monospace(11.5))
                                    .color(rgb(0xc2c1cd)),
                            );
                        }
                    }
                });
        }

        let status_y = diag_top + card_h + 14.;
        if !self.status.is_empty() {
            label(ui.painter(), x, status_y, 13.5, false, ACCENT, &self.status);
            status_y + 18.
        } else {
            diag_top + card_h
        }
    }

    fn saves(&mut self, ui: &Ui, x: f32, top: f32, w: f32) -> f32 {
        let p = ui.painter();
        let has_slot = !self.slots.is_empty();
        let has_story = has_active_story_saves(&self.slots);
        if has_story
            && button(
                ui,
                rect(x + w - 315., top + 6., 148., 40.),
                "New save…",
                false,
            )
        {
            self.new_save_name = format!("Playthrough {}", self.playthroughs.len() + 1);
            self.open(Dialog::NewSave, ui.input(|inp| inp.time));
        }
        if has_slot
            && button(
                ui,
                rect(x + w - 155., top + 6., 155., 40.),
                "Backup slot",
                true,
            )
        {
            self.open(Dialog::Backup, ui.input(|inp| inp.time));
        }
        let y = top + 92.;
        let side = 276.;
        label(p, x, y + 14., 16., true, FG, "Save slots");
        if self.slots.is_empty() {
            let empty_r = rect(x, y + 40., side, 94.);
            p.rect_filled(empty_r, 10, PANEL);
            label(p, x + 18., y + 68., 14., true, FG, "No active save slots");
            label(
                p,
                x + 18.,
                y + 94.,
                12.5,
                false,
                MUTED,
                "Launch M6 to start from the beginning.",
            );
        } else {
            let mut new_slot = None;
            for (i, s) in self.slots.iter().enumerate() {
                let row = rect(x, y + 40. + 78. * i as f32, side, 68.);
                let resp = hit(ui, row, &s.id);
                if resp.clicked() {
                    new_slot = Some(i);
                }
                let active = self.slot == i;
                p.rect_filled(
                    row,
                    10,
                    if active {
                        rgb(0x302126)
                    } else if resp.hovered() {
                        rgb(0x25252f)
                    } else {
                        PANEL
                    },
                );
                if active {
                    p.rect_stroke(
                        row,
                        10,
                        Stroke::new(1.0_f32, rgb(0xb76162)),
                        StrokeKind::Inside,
                    );
                }
                label(
                    p,
                    x + 18.,
                    row.top() + 24.,
                    15.,
                    true,
                    if active { ACCENT } else { FG },
                    &s.display_name,
                );
                label(
                    p,
                    x + 18.,
                    row.top() + 47.,
                    12.5,
                    false,
                    MUTED,
                    format!("{}  ·  {}", format_bytes(s.size_bytes), s.modified_label),
                );
            }
            if let Some(i) = new_slot {
                self.slot = i;
                self.refresh_slot_backups();
            }
        }

        let l = x + side + 34.;
        let next_y = if let Some(slot) = self.slots.get(self.slot) {
            label(p, l, y + 18., 22., true, FG, &slot.display_name);
            label(
                p,
                l,
                y + 50.,
                13.5,
                false,
                MUTED,
                format!(
                    "Last saved   /   {}   ({} · {} files)",
                    slot.modified_label,
                    format_bytes(slot.size_bytes),
                    slot.file_count
                ),
            );
            label(p, l, y + 98., 16., true, FG, "Backup history");
            if self.backups.is_empty() {
                label(
                    p,
                    l,
                    y + 134.,
                    14.,
                    false,
                    MUTED,
                    "No backups yet for this slot.",
                );
                y + 174.
            } else {
                let mut open_restore = None;
                let shown = self.backups.len().min(3);
                for (i, b) in self.backups.iter().take(shown).enumerate() {
                    let a = y + 122. + 48. * i as f32;
                    p.rect_filled(rect(l, a, x + w - l, 1.), 0, LINE);
                    label(
                        p,
                        l,
                        a + 24.,
                        13.5,
                        false,
                        FG,
                        format!(
                            "{}   ·   {} ({} files)",
                            b.timestamp,
                            format_bytes(b.size_bytes),
                            b.file_count
                        ),
                    );
                    let pill_r = rect(x + w - 246., a + 13., 118., 22.);
                    let (ptxt, pbg, pfg) = if b.verified {
                        ("SHA-256 verified", rgb(0x1d302a), rgb(0x87d6b1))
                    } else {
                        ("Unverified", rgb(0x372d23), rgb(0xf3bf76))
                    };
                    p.rect_filled(pill_r, 11, pbg);
                    p.text(
                        pill_r.center(),
                        Align2::CENTER_CENTER,
                        ptxt,
                        FontId::proportional(11.5),
                        pfg,
                    );
                    let action = rect(x + w - 112., a + 8., 112., 32.);
                    let resp = hit(ui, action, &format!("restore_{i}"));
                    p.rect_filled(action, 7, if resp.hovered() { LINE } else { PANEL });
                    p.rect_stroke(
                        action,
                        7,
                        Stroke::new(1.0_f32, rgb(0x2d2d37)),
                        StrokeKind::Inside,
                    );
                    p.text(
                        action.center(),
                        Align2::CENTER_CENTER,
                        "Restore",
                        FontId::proportional(13.),
                        FG,
                    );
                    if resp.clicked() {
                        open_restore = Some(i);
                    }
                }
                if let Some(i) = open_restore {
                    self.open(Dialog::Restore(i), ui.input(|inp| inp.time));
                }
                y + 136. + 48. * shown as f32
            }
        } else {
            label(p, l, y + 18., 22., true, FG, "Fresh save ready");
            label(
                p,
                l,
                y + 50.,
                13.5,
                false,
                MUTED,
                "Active story saves are clear. Launch M6 to begin a new playthrough, or load an archive below.",
            );
            y + 98.
        };

        label(
            p,
            l,
            next_y + 2.,
            12.5,
            false,
            MUTED,
            "Each restore creates a safety backup of the current slot.",
        );
        let sets_top = next_y + 34.;
        label(p, l, sets_top, 16., true, FG, "Saved playthroughs");
        if self.playthroughs.is_empty() {
            label(
                p,
                l,
                sets_top + 32.,
                13.,
                false,
                MUTED,
                "Use New save… to archive your current run and start fresh.",
            );
        } else {
            let mut open_set = None;
            for (i, s) in self.playthroughs.iter().take(3).enumerate() {
                let a = sets_top + 22. + 54. * i as f32;
                p.rect_filled(rect(l, a, x + w - l, 1.), 0, LINE);
                label(p, l, a + 18., 14.5, true, FG, &s.label);
                let tag = if s.verified { "SHA-256" } else { "Unverified" };
                label(
                    p,
                    l,
                    a + 38.,
                    12.5,
                    false,
                    MUTED,
                    format!(
                        "{}   ·   {}   ·   {} files   ·   {tag}",
                        s.timestamp,
                        format_bytes(s.size_bytes),
                        s.file_count
                    ),
                );
                let action = rect(x + w - 92., a + 11., 92., 32.);
                let resp = hit(ui, action, &format!("load_set_{i}"));
                p.rect_filled(
                    action,
                    7,
                    if resp.hovered() {
                        rgb(0xff9996)
                    } else {
                        ACCENT
                    },
                );
                p.text(
                    action.center(),
                    Align2::CENTER_CENTER,
                    "Load ›",
                    bold(13.),
                    INK,
                );
                if resp.clicked() {
                    open_set = Some(i);
                }
            }
            if let Some(i) = open_set {
                self.open(Dialog::RestoreSet(i), ui.input(|inp| inp.time));
            }
        }
        let slots_bottom = y + 40. + (self.slots.len().max(1) as f32) * 78.;
        let sets_bottom = sets_top + 22. + (self.playthroughs.len().clamp(1, 3) as f32) * 54.;
        let mut bottom = slots_bottom.max(sets_bottom);
        if !self.status.is_empty() {
            let foot_y = bottom + 14.;
            label(p, l, foot_y, 13.5, false, ACCENT, &self.status);
            bottom = foot_y + 18.;
        }
        bottom
    }

    fn show(&mut self, ctx: &Context) {
        self.poll_bg();
        if !ctx.input(|i| i.pointer.any_down()) {
            if std::mem::take(&mut self.dirty_persist) {
                self.persist_config();
            }
            if std::mem::take(&mut self.dirty_controls) && self.live_io {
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
        if std::mem::take(&mut self.close_popup_next) {
            ctx.memory_mut(|m| m.close_popup());
        }
        let now = ctx.input(|i| i.time);
        if let Some(res) = self.download_job.as_ref().and_then(DownloadJob::poll) {
            self.download_job = None;
            match res {
                Ok(receipt) => {
                    derive_paths_for_m6_exe(&mut self.config, &receipt.installed_exe);
                    let short_sha = if receipt.sha256.len() >= 12 {
                        &receipt.sha256[..12]
                    } else {
                        &receipt.sha256
                    };
                    let sum_tag = if receipt.checksum_verified {
                        "SHA-256 verified"
                    } else {
                        "PE verified"
                    };
                    let bak_note = receipt
                        .backup_path
                        .as_ref()
                        .map_or("", |_| " · previous m6.exe backed up");
                    let msg = format!(
                        "Installed {} ({}, {short_sha}…, {sum_tag}{bak_note}).",
                        receipt.asset_name, receipt.tag_name
                    );
                    self.download_error = None;
                    self.download_done = Some(msg.clone());
                    self.apply_updated_paths(msg);
                }
                Err(err) => {
                    self.download_done = None;
                    self.download_error = Some(err);
                }
            }
        }
        let (tab_t, tab_active) = self.tab_anim.sample(now);
        let (modal_t, modal_active) = if self.modal.is_some() {
            self.modal_anim.sample(now)
        } else {
            (1.0, false)
        };
        if tab_active || modal_active || self.download_job.is_some() {
            ctx.request_repaint();
        }
        let slide = slide_offset_px(tab_t);

        CentralPanel::default()
            .frame(Frame::NONE.fill(BG))
            .show(ctx, |ui| {
                let size = ui.max_rect().size();
                self.chrome(ui, size.x, size.y);
                let area = rect(216., 94., size.x - 216., size.y - 94.);
                ui.scope_builder(UiBuilder::new().max_rect(area), |ui| {
                    ui.visuals_mut().clip_rect_margin = 0.;
                    ui.multiply_opacity(tab_t);
                    ScrollArea::vertical()
                        .id_salt(self.tab)
                        .drag_to_scroll(false)
                        .auto_shrink([false, false])
                        .scroll_bar_visibility(
                            eframe::egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded,
                        )
                        .show(ui, |ui| {
                            let x = 240.;
                            let top_origin = ui.cursor().top();
                            let y = top_origin + 24. + slide;
                            let w = size.x - 276.;
                            if self.tab > 0 {
                                label(ui.painter(), x, y + 15., 30., true, FG, TABS[self.tab]);
                                label(
                                    ui.painter(),
                                    x,
                                    y + 49.,
                                    14.,
                                    false,
                                    MUTED,
                                    self.note(self.tab),
                                );
                            }
                            let bottom = match self.tab {
                                0 => self.home(ui, rect(x, y, w, 551.)),
                                5 => self.files(ui, x, y + 80., w),
                                6 => self.saves(ui, x, y, w),
                                7 => self.controls(ui, x, y + 80., w),
                                8 => self.mods(ui, x, y + 80., w),
                                _ => self.settings(ui, x, y + 80., w),
                            };
                            ui.expand_to_include_rect(Rect::from_min_max(
                                pos2(x, top_origin),
                                pos2(x + w, (bottom + 20.).max(top_origin)),
                            ));
                        });
                });
            });
        if let Some(d) = self.modal {
            self.dialog(ctx, d, modal_t);
        }
    }

    fn start_game_launch(&mut self, now: f64) {
        let tweaks = self.tools.visual_tweaks();
        let controls = self.tools.controls_config();
        let plan = match build_launch_plan_full(&self.paths, &self.profile, &tweaks, &controls) {
            Ok(plan) => plan,
            Err(e) => {
                self.status = format!("Invalid profile: {e}");
                return;
            }
        };
        if let Err(e) = write_ini_atomic_with_rain_fix(
            &self.paths.settings_ini_path(),
            &self.profile,
            tweaks.rain_fix,
        ) {
            self.status = format!("settings.ini error: {e}");
            return;
        }
        if let Err(e) =
            write_controls_ini_atomic(&self.paths.larp_root().join("controls.ini"), &controls)
        {
            self.status = format!("controls.ini error: {e}");
            return;
        }
        self.persist_config();
        match spawn_game(&plan) {
            Ok(child) => {
                self.running_child = Some(child);
                self.pending_foreground = None;
                self.foregrounded_pid = None;
                self.launch_state = Some(LaunchProgress::start(self.name(), &plan, now));
                self.open(Dialog::Launching, now);
            }
            Err(e) => {
                let mut failed = LaunchProgress::start(self.name(), &plan, now);
                failed.mark_failed(now, -1, vec![e.clone()]);
                self.launch_state = Some(failed);
                self.status = e;
                self.open(Dialog::Launching, now);
            }
        }
    }

    fn dialog(&mut self, ctx: &Context, d: Dialog, modal_t: f32) {
        let mut close_modal = false;
        let backdrop_alpha = (184.0 * modal_t).round() as u8;
        let modal_slide = slide_offset_px(modal_t);
        let m = Modal::new(Id::new("review"))
            .area(
                Modal::default_area(Id::new("review"))
                    .anchor(Align2::CENTER_CENTER, vec2(0., modal_slide)),
            )
            .frame(
                Frame::window(&ctx.style())
                    .inner_margin(24)
                    .corner_radius(14)
                    .fill(PANEL)
                    .stroke(Stroke::new(1.0_f32, rgb(0x2b2b34))),
            )
            .backdrop_color(Color32::from_black_alpha(backdrop_alpha))
            .show(ctx, |ui| {
                ui.multiply_opacity(modal_t);
                let width = match d {
                    Dialog::Play | Dialog::Preview(_) => 540.,
                    Dialog::DownloadM6 => 480.,
                    Dialog::Launching => 472.,
                    _ => 460.,
                };
                ui.set_width(width);
                ui.spacing_mut().item_spacing.y = 10.;
                if d != Dialog::Launching {
                    let title = match d {
                        Dialog::Play => "Launch Mission 6",
                        Dialog::Launching => "",
                        Dialog::Profiles => "Manage profiles",
                        Dialog::Import => "Import profile",
                        Dialog::Backup => "Backup save slot",
                        Dialog::Restore(_) => "Confirm save restore",
                        Dialog::NewSave => "Start new save",
                        Dialog::RestoreSet(_) => "Load saved playthrough",
                        Dialog::DownloadM6 => "Download M6 runtime",
                        Dialog::Preview(action) => action.title(),
                        Dialog::Error => "Quick-launch failed",
                    };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(title).font(bold(22.)));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add(
                                    Button::new(RichText::new("Esc").size(12.).color(MUTED))
                                        .fill(rgb(0x25252f))
                                        .stroke(Stroke::new(1.0_f32, rgb(0x32323e)))
                                        .min_size(vec2(38., 24.)),
                                )
                                .clicked()
                            {
                                close_modal = true;
                            }
                        });
                    });
                }
                match d {
                    Dialog::Error => {
                        let msg = self
                            .startup_error
                            .as_deref()
                            .unwrap_or("Headless launch failed.");
                        amber_box(ui, msg);
                        ui.colored_label(
                            MUTED,
                            "Verify runtime paths, active profile, and memory preflight before retrying.",
                        );
                        if primary_button(ui, [ui.available_width(), 38.], "Open Files & logs", true)
                            .clicked()
                        {
                            self.switch_tab(5, ui.input(|i| i.time));
                            close_modal = true;
                        }
                    }
                    Dialog::Preview(action) => {
                        if self.preview(ui, action) {
                            close_modal = true;
                        }
                    }
                    Dialog::Play => {
                        let p = &self.profile;
                        ui.label(format!(
                            "{}   /   {}   /   {} FPS cap   /   FG {}",
                            self.name(),
                            display("resolution", &p["resolution"]),
                            p["frame_rate"],
                            display("frame_generation", &p["frame_generation"])
                        ));
                        ui.checkbox(&mut self.dry_run, "Dry-run only (inspect / copy without launching)");
                        ui.separator();
                        if self.cached_play_plan.is_none() {
                            let tweaks = self.tools.visual_tweaks();
                            let controls = self.tools.controls_config();
                            self.cached_play_plan = Some(build_launch_plan_full(
                                &self.paths,
                                p,
                                &tweaks,
                                &controls,
                            ));
                        }
                        let plan = self.cached_play_plan.clone().unwrap();
                        match plan {
                            Ok(ref plan) => {
                                if let Some(ref iso) = plan.isolated_cache {
                                    amber_box(
                                        ui,
                                        &format!(
                                            "Isolated cache active (canonical Tier-0 untouched): LARP_CACHE_DIR = {}",
                                            iso.display()
                                        ),
                                    );
                                }
                                ui.label(RichText::new("Command").font(bold(13.5)));
                                inset_box(ui, |ui| {
                                    ui.label(
                                        RichText::new(command(p))
                                            .font(FontId::monospace(12.))
                                            .color(rgb(0xd8d7e3)),
                                    );
                                });
                                ui.label(RichText::new("Environment").font(bold(13.5)));
                                inset_box(ui, |ui| {
                                    ui.label(
                                        RichText::new(environment(p))
                                            .font(FontId::monospace(12.))
                                            .color(rgb(0xd8d7e3)),
                                    );
                                });
                                ui.label(
                                    RichText::new("All profile settings + Rain fix are live (untouched defaults omitted from settings.ini).")
                                        .size(12.5)
                                        .color(MUTED),
                                );
                                let rain_fix = self.tools.visual_tweaks().rain_fix;
                                let half = (ui.available_width() - 10.) / 2.;
                                ui.horizontal(|ui| {
                                    if ui
                                        .add_sized(
                                            [half, 36.],
                                            Button::new("Copy PowerShell command").corner_radius(7),
                                        )
                                        .clicked()
                                    {
                                        ctx.copy_text(format_powershell_command(plan));
                                        self.status = "PowerShell command copied.".into();
                                    }
                                    if ui
                                        .add_sized(
                                            [half, 36.],
                                            Button::new("Write settings.ini only").corner_radius(7),
                                        )
                                        .clicked()
                                    {
                                        match write_ini_atomic_with_rain_fix(
                                            &self.paths.settings_ini_path(),
                                            p,
                                            rain_fix,
                                        ) {
                                            Ok(()) => self.status = "settings.ini updated atomically.".into(),
                                            Err(e) => self.status = format!("settings.ini error: {e}"),
                                        }
                                    }
                                });
                                let can_launch = !self.dry_run
                                    && self.running_child.is_none()
                                    && self.runtime.exe_exists
                                    && self.runtime.game_ok;
                                if primary_button(
                                    ui,
                                    [ui.available_width(), 40.],
                                    "Launch M6",
                                    can_launch,
                                )
                                .clicked()
                                {
                                    let now = ui.input(|inp| inp.time);
                                    self.start_game_launch(now);
                                }
                            }
                            Err(e) => {
                                ui.colored_label(ACCENT, format!("Invalid profile: {e}"));
                            }
                        }
                    }
                    Dialog::Launching => {
                        let now = ui.input(|inp| inp.time);
                        let state = self.launch_state.clone();
                        let Some(st) = state else {
                            close_modal = true;
                            return;
                        };
                        let green = rgb(0x87d6b1);
                        let amber = rgb(0xf3bf76);
                        let elapsed = format_elapsed(st.elapsed_secs(now));
                        let (is_failed, exit_code) = match &st.phase {
                            LaunchPhase::Failed { exit_code, .. } => (true, *exit_code),
                            _ => (false, 0),
                        };

                        // Header: M6 mini emblem + title + profile/exit pill + elapsed timer.
                        let (hdr_rect, _) =
                            ui.allocate_exact_size(vec2(ui.available_width(), 28.), Sense::hover());
                        let hp = ui.painter();
                        logo_scaled(hp, pos2(hdr_rect.left(), hdr_rect.top() + 5.), 0.48);
                        let title_x = hdr_rect.left() + 48.;
                        let title_txt = if is_failed {
                            "Launch failed"
                        } else {
                            "Launching M6"
                        };
                        let title_galley =
                            hp.layout_no_wrap(title_txt.into(), bold(20.), FG);
                        let title_w = title_galley.size().x;
                        hp.text(
                            pos2(title_x, hdr_rect.center().y),
                            Align2::LEFT_CENTER,
                            title_txt,
                            bold(20.),
                            FG,
                        );
                        let (pill_txt, pill_bg, pill_fg) = if is_failed {
                            (
                                format!("Exit code {exit_code}"),
                                rgb(0x372125),
                                ACCENT,
                            )
                        } else {
                            (st.profile_name.clone(), rgb(0x2b2b34), FG)
                        };
                        let pill_galley = hp.layout_no_wrap(
                            pill_txt.clone(),
                            bold(12.),
                            pill_fg,
                        );
                        let pill_w = (pill_galley.size().x + 22.).min(180.);
                        let pill_rect = rect(
                            title_x + title_w + 14.,
                            hdr_rect.center().y - 11.,
                            pill_w,
                            22.,
                        );
                        hp.rect_filled(pill_rect, 11, pill_bg);
                        hp.with_clip_rect(pill_rect.shrink2(vec2(8., 0.))).text(
                            pill_rect.center(),
                            Align2::CENTER_CENTER,
                            pill_txt,
                            bold(12.),
                            pill_fg,
                        );
                        hp.text(
                            pos2(hdr_rect.right(), hdr_rect.center().y),
                            Align2::RIGHT_CENTER,
                            elapsed,
                            FontId::proportional(13.5),
                            MUTED,
                        );

                        match &st.phase {
                            LaunchPhase::Active { stage, log_tail } => {
                                ui.label(
                                    RichText::new(
                                        "The first launch can take longer while M6 compiles graphics pipelines.",
                                    )
                                    .size(13.)
                                    .color(MUTED),
                                );
                                // Smooth 1.6 s cubic-eased coral progress bar.
                                let (bar_rect, _) = ui.allocate_exact_size(
                                    vec2(ui.available_width(), 6.),
                                    Sense::hover(),
                                );
                                let bp = ui.painter();
                                let track = rect(bar_rect.left(), bar_rect.center().y - 2., bar_rect.width(), 4.);
                                bp.rect_filled(track, 2, rgb(0x2b2b34));
                                let raw_phase = ((st.elapsed_secs(now) % 1.6) / 1.6) as f32;
                                let eased_phase = ease_in_out_cubic(raw_phase);
                                let seg_w = track.width() * 0.36;
                                let start_x = track.left() + (track.width() + seg_w) * eased_phase - seg_w;
                                let fill = Rect::from_min_max(
                                    pos2(start_x.max(track.left()), track.top()),
                                    pos2((start_x + seg_w).min(track.right()), track.bottom()),
                                );
                                if fill.width() > 1. {
                                    bp.rect_filled(fill, 2, ACCENT);
                                }

                                ui.add_space(2.);
                                let rows: [(&str, &str, u8); 4] = [
                                    ("Settings written", &st.cache_label, 2),
                                    ("Runtime DLLs ready", &st.dll_label, 2),
                                    ("Starting M6 runtime & shaders", stage.as_str(), 1),
                                    (
                                        "Handing focus to game window",
                                        "Minimizes launcher automatically",
                                        0,
                                    ),
                                ];
                                for (left_lbl, right_lbl, kind) in rows {
                                    let (rr, _) = ui.allocate_exact_size(
                                        vec2(ui.available_width(), 28.),
                                        Sense::hover(),
                                    );
                                    let rp = ui.painter();
                                    let cy = rr.center().y;
                                    match kind {
                                        2 => path(
                                            rp,
                                            pos2(rr.left() + 1., cy - 6.),
                                            &[[1, 6], [5, 10], [12, 2]],
                                            green,
                                            1.8,
                                        ),
                                        1 => {
                                            let pulse = 0.5
                                                + 0.5
                                                    * ((st.elapsed_secs(now) * 4.2).sin() as f32);
                                            rp.circle_filled(
                                                pos2(rr.left() + 6., cy),
                                                6.2 + 1.2 * pulse,
                                                Color32::from_rgba_unmultiplied(
                                                    ACCENT.r(),
                                                    ACCENT.g(),
                                                    ACCENT.b(),
                                                    (32.0 + 36.0 * pulse) as u8,
                                                ),
                                            );
                                            rp.circle_filled(pos2(rr.left() + 6., cy), 4.2, ACCENT);
                                        }
                                        _ => {
                                            rp.circle_filled(pos2(rr.left() + 6., cy), 4.0, MUTED);
                                        }
                                    }
                                    let left_col = if kind == 0 { MUTED } else { FG };
                                    let right_col = if kind == 1 { ACCENT } else { MUTED };
                                    label(rp, rr.left() + 24., cy, 13.5, kind != 0, left_col, left_lbl);
                                    rp.text(
                                        pos2(rr.right(), cy),
                                        Align2::RIGHT_CENTER,
                                        right_lbl,
                                        FontId::proportional(12.5),
                                        right_col,
                                    );
                                }

                                // Live play.log tail box (last 3 lines).
                                inset_box(ui, |ui| {
                                    ui.set_min_height(64.);
                                    if log_tail.is_empty() {
                                        ui.label(
                                            RichText::new("Waiting for m6.exe output…")
                                                .font(FontId::monospace(12.))
                                                .color(MUTED),
                                        );
                                    } else {
                                        let start = log_tail.len().saturating_sub(3);
                                        let slice = &log_tail[start..];
                                        for (idx, line) in slice.iter().enumerate() {
                                            let is_last = idx + 1 == slice.len();
                                            ui.label(
                                                RichText::new(line)
                                                    .font(FontId::monospace(11.5))
                                                    .color(if is_last { FG } else { rgb(0xb4b3c0) }),
                                            );
                                        }
                                    }
                                });

                                ui.add_space(2.);
                                let avail = ui.available_width();
                                let stop_w = 132.;
                                let min_w = (avail - stop_w - 8.).max(180.);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 8.;
                                    if ui
                                        .add_sized(
                                            [min_w, 38.],
                                            Button::new(
                                                RichText::new("Minimize now")
                                                    .font(bold(13.5))
                                                    .color(FG),
                                            )
                                            .fill(rgb(0x282832))
                                            .stroke(Stroke::new(1.0_f32, rgb(0x363642)))
                                            .corner_radius(8),
                                        )
                                        .clicked()
                                    {
                                        ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
                                        self.launch_state = None;
                                        close_modal = true;
                                    }
                                    if ui
                                        .add_sized(
                                            [stop_w, 38.],
                                            Button::new(
                                                RichText::new("Stop launch")
                                                    .font(bold(13.5))
                                                    .color(rgb(0xff777e)),
                                            )
                                            .fill(rgb(0x2b2226))
                                            .stroke(Stroke::new(1.0_f32, rgb(0x523338)))
                                            .corner_radius(8),
                                        )
                                        .clicked()
                                    {
                                        if let Some(mut child) = self.running_child.take() {
                                            let _ = child.kill();
                                            let _ = child.wait();
                                        }
                                        self.launch_state = None;
                                        self.status = "Launch stopped.".into();
                                        close_modal = true;
                                    }
                                });
                            }
                            LaunchPhase::WindowReady { hwnd, .. } => {
                                ui.label(
                                    RichText::new(
                                        "M6 Launcher will minimize automatically while the game runs.",
                                    )
                                    .size(13.)
                                    .color(MUTED),
                                );
                                let (bar_rect, _) = ui.allocate_exact_size(
                                    vec2(ui.available_width(), 6.),
                                    Sense::hover(),
                                );
                                let track = rect(
                                    bar_rect.left(),
                                    bar_rect.center().y - 2.,
                                    bar_rect.width(),
                                    4.,
                                );
                                ui.painter().rect_filled(track, 2, green);

                                ui.add_space(4.);
                                for (left_lbl, right_lbl) in [
                                    ("Settings written", st.cache_label.as_str()),
                                    ("Runtime DLLs ready", st.dll_label.as_str()),
                                    ("Starting M6 runtime & shaders", "Runtime ready"),
                                    ("Game window active — switching to game", ""),
                                ] {
                                    let (rr, _) = ui.allocate_exact_size(
                                        vec2(ui.available_width(), 32.),
                                        Sense::hover(),
                                    );
                                    let rp = ui.painter();
                                    let cy = rr.center().y;
                                    path(
                                        rp,
                                        pos2(rr.left() + 1., cy - 6.),
                                        &[[1, 6], [5, 10], [12, 2]],
                                        green,
                                        1.8,
                                    );
                                    label(rp, rr.left() + 24., cy, 13.5, true, green, left_lbl);
                                    if !right_lbl.is_empty() {
                                        rp.text(
                                            pos2(rr.right(), cy),
                                            Align2::RIGHT_CENTER,
                                            right_lbl,
                                            FontId::proportional(12.5),
                                            MUTED,
                                        );
                                    }
                                }

                                ui.add_space(6.);
                                if ui
                                    .add_sized(
                                        [ui.available_width(), 38.],
                                        Button::new(
                                            RichText::new("Minimize now")
                                                .font(bold(13.5))
                                                .color(FG),
                                        )
                                        .fill(rgb(0x282832))
                                        .stroke(Stroke::new(1.0_f32, rgb(0x363642)))
                                        .corner_radius(8),
                                    )
                                    .clicked()
                                {
                                    if let (Some(h), Some(child)) = (*hwnd, self.running_child.as_ref()) {
                                        let pid = child.id();
                                        let _ = foreground_process_window(h, pid);
                                        self.pending_foreground = Some((h, pid, 4, now + 0.08));
                                        self.foregrounded_pid = Some(pid);
                                    }
                                    ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
                                    self.launch_state = None;
                                    close_modal = true;
                                }
                            }
                            LaunchPhase::Failed {
                                headline,
                                hint,
                                log_tail,
                                ..
                            } => {
                                ui.label(
                                    RichText::new("M6 exited before the game window opened.")
                                        .size(13.)
                                        .color(MUTED),
                                );
                                Frame::NONE
                                    .fill(rgb(0x28211b))
                                    .corner_radius(8)
                                    .stroke(Stroke::new(1.0_f32, rgb(0x55422c)))
                                    .inner_margin(Margin::symmetric(14, 12))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.spacing_mut().item_spacing.y = 6.;
                                        ui.label(
                                            RichText::new(format!("!  {headline}"))
                                                .font(bold(13.5))
                                                .color(amber),
                                        );
                                        let (div, _) = ui.allocate_exact_size(
                                            vec2(ui.available_width(), 1.),
                                            Sense::hover(),
                                        );
                                        ui.painter().rect_filled(div, 0, rgb(0x463626));
                                        ui.add_space(2.);
                                        if log_tail.is_empty() {
                                            ui.label(
                                                RichText::new("No play.log lines recorded.")
                                                    .font(FontId::monospace(11.5))
                                                    .color(MUTED),
                                            );
                                        } else {
                                            for line in log_tail.iter().take(4) {
                                                let lower = line.to_ascii_lowercase();
                                                let is_err = lower.contains("error")
                                                    || lower.contains("fatal")
                                                    || lower.contains("panic")
                                                    || lower.contains("dxgi_error");
                                                ui.label(
                                                    RichText::new(line)
                                                        .font(FontId::monospace(11.5))
                                                        .color(if is_err { amber } else { FG }),
                                                );
                                            }
                                        }
                                    });
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("play.log   /   Last 4 lines")
                                            .size(12.)
                                            .color(MUTED),
                                    );
                                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                        ui.label(RichText::new(hint).size(12.).color(MUTED));
                                    });
                                });
                                ui.add_space(4.);
                                let avail = ui.available_width();
                                let retry_w = 152.;
                                let copy_w = 108.;
                                let back_w = (avail - retry_w - copy_w - 16.).max(140.);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 8.;
                                    if primary_button(
                                        ui,
                                        [retry_w, 38.],
                                        "Retry launch",
                                        self.live_io && self.running_child.is_none(),
                                    )
                                    .clicked()
                                    {
                                        self.start_game_launch(now);
                                    }
                                    if ui
                                        .add_sized(
                                            [copy_w, 38.],
                                            Button::new(
                                                RichText::new("Copy log")
                                                    .font(bold(13.5))
                                                    .color(FG),
                                            )
                                            .fill(rgb(0x282832))
                                            .stroke(Stroke::new(1.0_f32, rgb(0x363642)))
                                            .corner_radius(8),
                                        )
                                        .clicked()
                                    {
                                        let clip_text = if log_tail.is_empty() {
                                            headline.clone()
                                        } else {
                                            format!("{headline}\n{}", log_tail.join("\n"))
                                        };
                                        ctx.copy_text(clip_text);
                                        self.status = "Launch log copied.".into();
                                    }
                                    if ui
                                        .add_sized(
                                            [back_w, 38.],
                                            Button::new(
                                                RichText::new("Back to launcher")
                                                    .font(bold(13.5))
                                                    .color(FG),
                                            )
                                            .fill(rgb(0x282832))
                                            .stroke(Stroke::new(1.0_f32, rgb(0x363642)))
                                            .corner_radius(8),
                                        )
                                        .clicked()
                                    {
                                        self.launch_state = None;
                                        close_modal = true;
                                    }
                                });
                            }
                        }
                    }
                    Dialog::Profiles => {
                        ui.label(format!("Active profile    /    {}", self.name()));
                        ui.label(
                            RichText::new(
                                "Series S Canonical stays read-only. Create named presets or save a custom slot under %LOCALAPPDATA%\\m6-launcher.",
                            )
                            .color(MUTED),
                        );
                        ui.separator();
                        ui.label(RichText::new("Create new preset from current settings").font(bold(14.)));
                        let edit_w = (ui.available_width() - 128.).max(200.);
                        ui.horizontal(|ui| {
                            let edit_resp = ui.add_sized(
                                [edit_w, 34.],
                                TextEdit::singleline(&mut self.new_preset_name)
                                    .hint_text("Preset name (e.g. 1440p Sharp)")
                                    .vertical_align(Align::Center)
                                    .char_limit(40),
                            );
                            let enter_pressed = edit_resp.lost_focus()
                                && ui.input(|i| i.key_pressed(Key::Enter));
                            if primary_button(ui, [120., 34.], "Create preset", true).clicked()
                                || enter_pressed
                            {
                                let name = self.new_preset_name.trim().to_string();
                                let res = if self.live_io {
                                    create_named_profile(
                                        &self.storage_dir,
                                        &name,
                                        self.base,
                                        &self.profile,
                                    )
                                } else if name.is_empty() {
                                    Err("Enter a preset name first.".into())
                                } else if name.eq_ignore_ascii_case("Custom")
                                    || NAMES.iter().any(|n| n.eq_ignore_ascii_case(&name))
                                {
                                    Err(format!("\"{name}\" is reserved for a built-in preset."))
                                } else if self
                                    .named_profiles
                                    .iter()
                                    .any(|p| p.name.eq_ignore_ascii_case(&name))
                                {
                                    Err(format!(
                                        "Preset \"{name}\" already exists — click Update on it or pick a new name."
                                    ))
                                } else {
                                    Ok(NamedProfile {
                                        name: name.clone(),
                                        base_preset: self.base,
                                        profile: self.profile.clone(),
                                    })
                                };
                                match res {
                                    Ok(saved_np) => {
                                        if self.live_io {
                                            self.named_profiles =
                                                load_named_profiles(&self.storage_dir);
                                        } else {
                                            self.named_profiles.push(saved_np.clone());
                                            self.named_profiles
                                                .sort_by_key(|a| a.name.to_ascii_lowercase());
                                        }
                                        self.custom = true;
                                        self.active_named = Some(saved_np.name.clone());
                                        self.new_preset_name.clear();
                                        self.persist_config();
                                        self.status =
                                            format!("Preset \"{}\" created.", saved_np.name);
                                    }
                                    Err(e) => self.status = e,
                                }
                            }
                        });
                        let named_snapshot = self.named_profiles.clone();
                        if !named_snapshot.is_empty() {
                            ui.separator();
                            ui.label(RichText::new("Saved presets").font(bold(14.)));
                            ScrollArea::vertical()
                                .id_salt("saved_presets_scroll")
                                .max_height(180.)
                                .show(ui, |ui| {
                            for np in &named_snapshot {
                                let is_active =
                                    self.active_named.as_deref() == Some(np.name.as_str());
                                Frame::NONE
                                    .fill(if is_active { rgb(0x2b1e23) } else { BG })
                                    .corner_radius(8)
                                    .stroke(Stroke::new(
                                        1.0_f32,
                                        if is_active {
                                            rgb(0xb76162)
                                        } else {
                                            rgb(0x2b2b34)
                                        },
                                    ))
                                    .inner_margin(eframe::egui::Margin::symmetric(10, 6))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            let title = if is_active {
                                                RichText::new(&np.name).strong().color(ACCENT)
                                            } else {
                                                RichText::new(&np.name).strong().color(FG)
                                            };
                                            ui.label(title);
                                            if is_active {
                                                ui.label(
                                                    RichText::new("Active")
                                                        .size(11.5)
                                                        .color(MUTED),
                                                );
                                            }
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if ui.button("Delete").clicked() {
                                                        let res = if self.live_io {
                                                            delete_named_profile(
                                                                &self.storage_dir,
                                                                &np.name,
                                                            )
                                                        } else {
                                                            Ok(true)
                                                        };
                                                        match res {
                                                            Ok(_) => {
                                                                self.named_profiles
                                                                    .retain(|p| p.name != np.name);
                                                                if self.active_named.as_deref()
                                                                    == Some(np.name.as_str())
                                                                {
                                                                    self.active_named = None;
                                                                }
                                                                self.persist_config();
                                                                self.status = format!(
                                                                    "Deleted preset \"{}\".",
                                                                    np.name
                                                                );
                                                            }
                                                            Err(e) => self.status = e,
                                                        }
                                                    }
                                                    if ui.button("Update").clicked() {
                                                        let res = if self.live_io {
                                                            save_named_profile(
                                                                &self.storage_dir,
                                                                &np.name,
                                                                self.base,
                                                                &self.profile,
                                                            )
                                                        } else {
                                                            Ok(NamedProfile {
                                                                name: np.name.clone(),
                                                                base_preset: self.base,
                                                                profile: self.profile.clone(),
                                                            })
                                                        };
                                                        match res {
                                                            Ok(updated) => {
                                                                if self.live_io {
                                                                    self.named_profiles =
                                                                        load_named_profiles(
                                                                            &self.storage_dir,
                                                                        );
                                                                } else if let Some(slot) = self
                                                                    .named_profiles
                                                                    .iter_mut()
                                                                    .find(|p| p.name == updated.name)
                                                                {
                                                                    *slot = updated.clone();
                                                                }
                                                                self.active_named =
                                                                    Some(updated.name.clone());
                                                                self.custom = true;
                                                                self.persist_config();
                                                                self.status = format!(
                                                                    "Preset \"{}\" updated.",
                                                                    updated.name
                                                                );
                                                            }
                                                            Err(e) => self.status = e,
                                                        }
                                                    }
                                                    if ui.button("Load").clicked() {
                                                        self.choose_named(np);
                                                        self.status = format!(
                                                            "Loaded preset \"{}\".",
                                                            np.name
                                                        );
                                                    }
                                                },
                                            );
                                        });
                                    });
                            }
                                });
                        }
                        ui.separator();
                        let half = (ui.available_width() - 10.) / 2.;
                        ui.horizontal(|ui| {
                            if ui
                                .add_sized(
                                    [half, 36.],
                                    Button::new("Clone as custom").corner_radius(7),
                                )
                                .clicked()
                            {
                                self.custom = true;
                                self.active_named = None;
                                self.status = "Editing custom copy. Save to persist.".into();
                            }
                            if ui
                                .add_enabled_ui(self.custom, |ui| {
                                    ui.add_sized(
                                        [half, 36.],
                                        Button::new("Save to custom slot").corner_radius(7),
                                    )
                                })
                                .inner
                                .clicked()
                            {
                                let mut ok = true;
                                if self.live_io {
                                    if let Err(e) = save_custom_profile(
                                        &self.storage_dir,
                                        self.base,
                                        &self.profile,
                                    ) {
                                        self.status = format!("Save failed (rolled back): {e}");
                                        ok = false;
                                    }
                                }
                                if ok {
                                    self.saved = Some((self.base, self.profile.clone()));
                                    self.active_named = None;
                                    self.persist_config();
                                    self.status = "Custom profile saved.".into();
                                }
                            }
                        });
                        ui.horizontal(|ui| {
                            if ui
                                .add_sized(
                                    [half, 36.],
                                    Button::new("Import from JSON").corner_radius(7),
                                )
                                .clicked()
                            {
                                self.input.clear();
                                self.open(Dialog::Import, ui.input(|inp| inp.time));
                            }
                            if ui
                                .add_sized(
                                    [half, 36.],
                                    Button::new("Export JSON to clipboard").corner_radius(7),
                                )
                                .clicked()
                            {
                                ctx.copy_text(export(&self.profile));
                                self.status = "Profile copied.".into();
                            }
                        });
                        ui.vertical_centered(|ui| {
                            if ui
                                .add(
                                    Button::new(
                                        RichText::new(format!("Reset to {}", NAMES[self.base]))
                                            .color(MUTED),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                            {
                                self.choose(self.base);
                            }
                        });
                    }
                    Dialog::Import => {
                        ui.colored_label(MUTED, "Paste an exported profile JSON, up to 256 KiB.");
                        ui.separator();
                        ui.add(
                            TextEdit::multiline(&mut self.input)
                                .desired_rows(9)
                                .desired_width(f32::INFINITY)
                                .code_editor()
                                .margin(eframe::egui::Margin::same(10))
                                .char_limit(262145),
                        );
                        if primary_button(ui, [ui.available_width(), 38.], "Apply as custom", true)
                            .clicked()
                        {
                            match import(&self.input) {
                                Ok(p) => {
                                    self.profile = p;
                                    self.custom = true;
                                    self.active_named = None;
                                    self.persist_config();
                                    self.input.clear();
                                    self.open(Dialog::Profiles, ui.input(|inp| inp.time));
                                    self.status = "Imported into custom draft.".into();
                                }
                                Err(message) => self.status = message.into(),
                            }
                        }
                    }
                    Dialog::Backup => {
                        if let Some(slot) = self.slots.get(self.slot).cloned() {
                            inset_box(ui, |ui| {
                                ui.label(RichText::new(&slot.display_name).font(bold(14.)));
                                ui.colored_label(
                                    MUTED,
                                    format!(
                                        "{}   ·   {} files   ·   {}",
                                        format_bytes(slot.size_bytes),
                                        slot.file_count,
                                        slot.modified_label
                                    ),
                                );
                            });
                            ui.colored_label(
                                MUTED,
                                "Copy-only backup with SHA-256 manifest. Originals stay untouched.",
                            );
                            if primary_button(
                                ui,
                                [ui.available_width(), 38.],
                                "Create backup",
                                true,
                            )
                            .clicked()
                            {
                                match backup_slot(&slot, &self.backups_root(), None) {
                                    Ok(entry) => {
                                        self.refresh_slot_backups();
                                        self.status = format!("Backup created: {}", entry.timestamp);
                                        close_modal = true;
                                    }
                                    Err(e) => self.status = format!("Backup failed: {e}"),
                                }
                            }
                        }
                    }
                    Dialog::Restore(i) => {
                        if let (Some(slot), Some(backup)) = (
                            self.slots.get(self.slot).cloned(),
                            self.backups.get(i).cloned(),
                        ) {
                            inset_box(ui, |ui| {
                                ui.label(RichText::new(&slot.display_name).font(bold(14.)));
                                ui.colored_label(
                                    MUTED,
                                    format!("Restore backup   /   {}", backup.timestamp),
                                );
                            });
                            amber_box(
                                ui,
                                "Verifies SHA-256 first, then creates an automatic timestamped pre-restore safety backup of the current live save before copying back.",
                            );
                            if primary_button(
                                ui,
                                [ui.available_width(), 38.],
                                "Confirm restore",
                                true,
                            )
                            .clicked()
                            {
                                match restore_slot(&slot, &backup.path, &self.backups_root()) {
                                    Ok(safety) => {
                                        self.refresh_saves();
                                        self.status = format!(
                                            "Restored. Safety backup: {}",
                                            safety.timestamp
                                        );
                                        close_modal = true;
                                    }
                                    Err(e) => self.status = format!("Restore failed: {e}"),
                                }
                            }
                        }
                    }
                    Dialog::NewSave => {
                        ui.label(
                            RichText::new(
                                "Archives your current save with SHA-256 verification, then clears active story saves so M6 boots into a fresh game from the beginning. You can switch back anytime.",
                            )
                            .color(MUTED),
                        );
                        ui.label(RichText::new("Archive name").font(bold(13.5)));
                        ui.add_sized(
                            [ui.available_width(), 34.],
                            TextEdit::singleline(&mut self.new_save_name)
                                .vertical_align(Align::Center)
                                .margin(eframe::egui::Margin::symmetric(10, 7))
                                .char_limit(48),
                        );
                        ui.checkbox(
                            &mut self.new_save_keep_settings,
                            RichText::new("Keep in-game settings").font(bold(13.5)),
                        );
                        ui.label(
                            RichText::new(
                                "Preserves SettingsProfileSettings (controller, audio, and display options).",
                            )
                            .size(12.5)
                            .color(MUTED),
                        );
                        ui.add_space(4.);
                        if primary_button(
                            ui,
                            [ui.available_width(), 40.],
                            "Archive & start fresh",
                            self.live_io && has_active_story_saves(&self.slots),
                        )
                        .clicked()
                        {
                            match start_fresh_save(
                                &self.paths.saves_dir(),
                                &self.backups_root(),
                                &self.new_save_name,
                                self.new_save_keep_settings,
                            ) {
                                Ok(archived) => {
                                    self.refresh_saves();
                                    self.status = format!(
                                        "Archived '{}' ({} files, SHA-256 verified). Ready for a fresh save.",
                                        archived.label, archived.file_count
                                    );
                                    close_modal = true;
                                }
                                Err(e) => self.status = format!("New save failed: {e}"),
                            }
                        }
                        ui.vertical_centered(|ui| {
                            if ui
                                .add(Button::new(RichText::new("Cancel").color(MUTED)).frame(false))
                                .clicked()
                            {
                                close_modal = true;
                            }
                        });
                    }
                    Dialog::RestoreSet(i) => {
                        if let Some(entry) = self.playthroughs.get(i).cloned() {
                            ui.label(format!(
                                "Archive: {}   ·   {}   ·   {} files",
                                entry.label, entry.timestamp, entry.file_count
                            ));
                            ui.label(
                                RichText::new(
                                    "Verifies SHA-256 first, then automatically archives your current live save (pre-switch backup) before restoring this playthrough.",
                                )
                                .color(MUTED),
                            );
                            if primary_button(
                                ui,
                                [ui.available_width(), 38.],
                                "Confirm switch",
                                self.live_io,
                            )
                            .clicked()
                            {
                                match restore_playthrough(
                                    &self.paths.saves_dir(),
                                    &entry.path,
                                    &self.backups_root(),
                                ) {
                                    Ok(safety) => {
                                        self.refresh_saves();
                                        self.status = match safety {
                                            Some(s) => format!(
                                                "Loaded '{}'. Previous save archived as {}.",
                                                entry.label, s.id
                                            ),
                                            None => format!("Loaded '{}'.", entry.label),
                                        };
                                        close_modal = true;
                                    }
                                    Err(e) => self.status = format!("Switch failed: {e}"),
                                }
                            }
                        }
                    }
                    Dialog::DownloadM6 => {
                        let target_exe =
                            resolved_download_target(&self.paths.m6_exe, &self.storage_dir);
                        for (k, v) in [
                            ("Source", format!("{REPO_DISPLAY} (latest release)")),
                            ("Formats", "Standalone m6.exe or M6-*.zip bundle".into()),
                            ("Destination", target_exe.display().to_string()),
                        ] {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new(k).color(MUTED));
                                ui.label(RichText::new("/").color(MUTED));
                                ui.label(RichText::new(v).color(FG));
                            });
                        }

                        if let Some(ref job) = self.download_job {
                            ui.label(
                                RichText::new(format!(
                                    "Downloading m6.exe from {REPO_DISPLAY}..."
                                ))
                                .color(FG),
                            );
                            let elapsed = (ui.input(|i| i.time) - job.started_at()).max(0.0);
                            // Smooth 1.6 s cubic-eased travelling progress bar matching OpenPencil state 45.
                            let phase = ((elapsed % 1.6) / 1.6) as f32;
                            let ping = if phase < 0.5 {
                                phase * 2.0
                            } else {
                                (1.0 - phase) * 2.0
                            };
                            let pos = ease_in_out_cubic(ping);
                            let (bar_rect, _) = ui.allocate_exact_size(
                                vec2(ui.available_width(), 5.),
                                Sense::hover(),
                            );
                            let p = ui.painter();
                            p.rect_filled(bar_rect, 3, rgb(0x2b2b34));
                            let thumb_w = (bar_rect.width() * 0.28).max(48.);
                            let thumb_x = bar_rect.left() + (bar_rect.width() - thumb_w) * pos;
                            p.rect_filled(
                                rect(thumb_x, bar_rect.top(), thumb_w, bar_rect.height()),
                                3,
                                ACCENT,
                            );
                        } else if self.download_error.is_none() && self.download_done.is_none() {
                            Frame::NONE
                                .fill(BG)
                                .corner_radius(8)
                                .stroke(Stroke::new(1.0_f32, rgb(0x2b2b34)))
                                .inner_margin(12)
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(
                                        RichText::new(
                                            "Verifies PE header and SHA-256 checksum (when published). Backs up any existing m6.exe into %LOCALAPPDATA%\\m6-launcher\\bin-backups before replacing. Never touches saves, game files, or shader caches.",
                                        )
                                        .size(12.5)
                                        .color(MUTED),
                                    );
                                });
                        }
                        if let Some(ref ok) = self.download_done {
                            Frame::NONE
                                .fill(BG)
                                .corner_radius(8)
                                .stroke(Stroke::new(1.0_f32, rgb(0x2a453b)))
                                .inner_margin(12)
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.colored_label(rgb(0x87d6b1), ok);
                                });
                        }
                        if let Some(ref err) = self.download_error {
                            Frame::NONE
                                .fill(BG)
                                .corner_radius(8)
                                .stroke(Stroke::new(1.0_f32, rgb(0x4b3b28)))
                                .inner_margin(12)
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.colored_label(rgb(0xf3bf76), err);
                                });
                        }

                        let busy = self.download_job.is_some();
                        ui.add_space(4.);
                        let avail = ui.available_width();
                        let cancel_w = 88.;
                        let browse_w = 152.;
                        let dl_w = (avail - cancel_w - browse_w - 16.).max(180.);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 8.;
                            let btn_label = if busy {
                                "Downloading…"
                            } else {
                                "Download latest m6.exe"
                            };
                            if primary_button(ui, [dl_w, 38.], btn_label, self.live_io && !busy)
                                .clicked()
                            {
                                self.download_error = None;
                                self.download_done = None;
                                let now = ui.input(|i| i.time);
                                self.download_job = Some(start_download_latest(
                                    target_exe.clone(),
                                    self.storage_dir.clone(),
                                    now,
                                ));
                            }
                            if ui
                                .add_enabled_ui(self.live_io && !busy, |ui| {
                                    ui.add_sized(
                                        [browse_w, 38.],
                                        Button::new("Browse manually…").corner_radius(7),
                                    )
                                })
                                .inner
                                .clicked()
                            {
                                if let Some(file) = pick_local_file(
                                    "Select m6.exe",
                                    "M6 executable (*.exe)",
                                    "*.exe",
                                ) {
                                    derive_paths_for_m6_exe(&mut self.config, &file);
                                    self.apply_updated_paths(format!(
                                        "M6 executable set (data/cache auto-derived): {}",
                                        file.display()
                                    ));
                                    close_modal = true;
                                }
                            }
                            if ui
                                .add_sized([cancel_w, 38.], Button::new("Cancel").corner_radius(7))
                                .clicked()
                            {
                                close_modal = true;
                            }
                        });
                    }
                }
                if !self.status.is_empty() && d != Dialog::DownloadM6 {
                    ui.colored_label(ACCENT, &self.status);
                }
                let has_own_footer = matches!(
                    d,
                    Dialog::Launching
                        | Dialog::DownloadM6
                        | Dialog::NewSave
                        | Dialog::Preview(
                            phase2::Preview::Swap(_)
                                | phase2::Preview::Rollback(_)
                                | phase2::Preview::Ultrawide
                                | phase2::Preview::ReShade
                        )
                );
                if !has_own_footer {
                    ui.add_space(6.);
                    let text = if d == Dialog::Play {
                        "Back to launcher"
                    } else {
                        "Done"
                    };
                    if ui
                        .add_sized(
                            [ui.available_width(), 38.],
                            Button::new(RichText::new(text).font(bold(14.)).color(FG))
                                .fill(LINE)
                                .corner_radius(8),
                        )
                        .clicked()
                    {
                        close_modal = true;
                    }
                }
            });
        let allow_modal_dismiss = d != Dialog::Launching
            || matches!(
                self.launch_state.as_ref().map(|s| &s.phase),
                Some(LaunchPhase::Failed { .. }) | None
            );
        if (allow_modal_dismiss && m.should_close()) || close_modal {
            if d == Dialog::Launching {
                self.launch_state = None;
            }
            self.modal = None;
        }
        if self.modal.is_none() {
            self.input.clear();
            self.cached_play_plan = None;
        }
    }
}

impl eframe::App for Launcher {
    fn update(&mut self, ctx: &Context, _: &mut eframe::Frame) {
        let now = ctx.input(|i| i.time);
        if let Some((hwnd, pid, remaining, next_at)) = self.pending_foreground {
            if is_window_foreground(hwnd) {
                self.pending_foreground = None;
            } else if now >= next_at {
                let ok = foreground_process_window(hwnd, pid);
                if ok || remaining <= 1 {
                    self.pending_foreground = None;
                } else {
                    self.pending_foreground = Some((hwnd, pid, remaining - 1, now + 0.09));
                    ctx.request_repaint_after(Duration::from_millis(90));
                }
            } else {
                ctx.request_repaint_after(Duration::from_millis(40));
            }
        }
        if let Some(child) = self.running_child.as_mut() {
            let pid = child.id();
            match child.try_wait() {
                Ok(Some(status)) => {
                    self.running_child = None;
                    self.pending_foreground = None;
                    self.foregrounded_pid = None;
                    let code = status.code().unwrap_or(-1);
                    let exited_during_boot = matches!(
                        self.launch_state.as_ref().map(|s| &s.phase),
                        Some(LaunchPhase::Active { .. })
                    ) || (self.modal == Some(Dialog::Launching) && !status.success());
                    ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
                    self.refresh_runtime();
                    if self.live_io {
                        self.refresh_saves();
                    }
                    if exited_during_boot {
                        if let Some(st) = self.launch_state.as_mut() {
                            let tail = read_launch_tail(&st.playlog_path, 4);
                            st.mark_failed(now, code, tail);
                        }
                        self.modal = Some(Dialog::Launching);
                    } else {
                        self.launch_state = None;
                        if self.modal == Some(Dialog::Launching) {
                            self.modal = None;
                        }
                        self.status = format!("M6 exited ({status}).");
                    }
                }
                Ok(None) => {
                    if let Some(st) = self.launch_state.as_mut() {
                        match st.phase {
                            LaunchPhase::Active { .. } => {
                                if (now - st.last_poll_at) >= 0.15 {
                                    st.poll_log_tail(now);
                                    if let Some(hwnd) = find_visible_window_for_pid(pid) {
                                        let _ = foreground_process_window(hwnd, pid);
                                        self.foregrounded_pid = Some(pid);
                                        st.mark_window_ready(now, Some(hwnd));
                                    }
                                }
                                // Full vsync smoothness for the progress bar and active step pulse.
                                ctx.request_repaint();
                            }
                            LaunchPhase::WindowReady { hwnd, .. } => {
                                if st.ready_to_minimize(now) {
                                    ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
                                    if let Some(h) = hwnd {
                                        let _ = foreground_process_window(h, pid);
                                        self.pending_foreground = Some((h, pid, 4, now + 0.08));
                                        self.foregrounded_pid = Some(pid);
                                    }
                                    self.launch_state = None;
                                    if self.modal == Some(Dialog::Launching) {
                                        self.modal = None;
                                    }
                                    ctx.request_repaint_after(Duration::from_millis(80));
                                } else {
                                    ctx.request_repaint();
                                }
                            }
                            LaunchPhase::Failed { .. } => {
                                ctx.request_repaint_after(Duration::from_secs(1));
                            }
                        }
                    } else {
                        // Even if the user clicked "Minimize now" early, foreground the game window once it spawns.
                        if self.foregrounded_pid != Some(pid) {
                            if let Some(hwnd) = find_visible_window_for_pid(pid) {
                                let _ = foreground_process_window(hwnd, pid);
                                self.pending_foreground = Some((hwnd, pid, 4, now + 0.08));
                                self.foregrounded_pid = Some(pid);
                                ctx.request_repaint_after(Duration::from_millis(80));
                            } else {
                                ctx.request_repaint_after(Duration::from_millis(250));
                            }
                        } else {
                            // Poll child exit once per second without skipping UI draw (prevents black window if restored).
                            ctx.request_repaint_after(Duration::from_secs(1));
                        }
                    }
                }
                Err(_) => {
                    self.running_child = None;
                    self.pending_foreground = None;
                    self.foregrounded_pid = None;
                    self.launch_state = None;
                    if self.modal == Some(Dialog::Launching) {
                        self.modal = None;
                    }
                    ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
                }
            }
        }
        self.show(ctx);
    }
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let startup_error = match shortcuts::parse_cli_args(&args) {
        Ok(shortcuts::CliMode::Gui) => None,
        Ok(shortcuts::CliMode::Play { profile }) => {
            match shortcuts::run_headless_play(&app_data_dir(), profile.as_deref()) {
                Ok(()) => return Ok(()),
                Err(e) => Some(e),
            }
        }
        Err(e) => Some(e),
    };
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_icon(
                eframe::icon_data::from_png_bytes(include_bytes!("../design/M6.png"))
                    .expect("embedded M6 icon"),
            )
            .with_inner_size([1200., 760.])
            .with_min_inner_size([1020., 600.]),
        ..Default::default()
    };
    eframe::run_native(
        "M6 Launcher",
        options,
        Box::new(move |cc| {
            setup(&cc.egui_ctx);
            Ok(Box::new(Launcher::new_live(startup_error.clone())))
        }),
    )
}

fn hit(ui: &Ui, r: Rect, id: &str) -> Response {
    let resp = ui
        .interact(r, ui.make_persistent_id(id), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    resp.widget_info(|| WidgetInfo::labeled(WidgetType::Button, true, id));
    if resp.has_focus() {
        ui.painter().rect_stroke(
            r.expand(2.),
            8,
            Stroke::new(1.5_f32, ACCENT),
            StrokeKind::Outside,
        );
    }
    resp
}

fn button(ui: &Ui, r: Rect, text: &str, primary: bool) -> bool {
    let resp = hit(ui, r, text);
    let hov_t = anim_bool(ui, resp.id.with("hov"), resp.hovered(), 0.14);
    let bg = if primary {
        lerp_color(ACCENT, rgb(0xff9996), hov_t)
    } else {
        lerp_color(rgb(0x25252f), rgb(0x31313d), hov_t)
    };
    let p = ui.painter();
    p.rect_filled(r, 8, bg);
    if !primary {
        p.rect_stroke(
            r,
            8,
            Stroke::new(1.0_f32, lerp_color(rgb(0x32323e), rgb(0x4a4a58), hov_t)),
            StrokeKind::Inside,
        );
    }
    p.text(
        r.center(),
        Align2::CENTER_CENTER,
        text,
        bold(13.5),
        if primary { INK } else { FG },
    );
    resp.clicked()
}

fn link(ui: &Ui, r: Rect, text: &str) -> bool {
    let resp = hit(ui, r, text);
    let hov_t = anim_bool(ui, resp.id.with("hov"), resp.hovered(), 0.14);
    label(
        ui.painter(),
        r.left(),
        r.center().y,
        14.,
        true,
        lerp_color(rgb(0xff928d), FG, hov_t),
        text,
    );
    path(
        ui.painter(),
        r.right_center() - vec2(18. - 2.0 * hov_t, 9.),
        &[[5, 4], [10, 9], [5, 14]],
        lerp_color(ACCENT, FG, hov_t * 0.4),
        1.6,
    );
    resp.clicked()
}

fn menu(
    ui: &mut Ui,
    resp: &Response,
    item_count: usize,
    menu_w: f32,
    ignore_outside: bool,
    draw: impl FnOnce(&mut Ui, f32),
) {
    let id = resp.id.with("menu");
    if resp.clicked() {
        ui.memory_mut(|m| m.toggle_popup(id));
    }
    if ui.memory(|m| m.is_popup_open(id)) && !ui.clip_rect().intersects(resp.rect) {
        ui.memory_mut(|m| m.close_popup());
        return;
    }
    let screen = ui.ctx().screen_rect();
    let space_below = (screen.bottom() - resp.rect.bottom() - 14.).max(0.);
    let space_above = (resp.rect.top() - 88.).max(0.);
    let needed = (item_count as f32 * 32. + 18.).min(264.);
    let above = space_below < needed && space_above > space_below;
    let side = if above {
        AboveOrBelow::Above
    } else {
        AboveOrBelow::Below
    };
    let max_h = (if above { space_above } else { space_below }).clamp(96., 264.);
    let close_behavior = if ignore_outside {
        PopupCloseBehavior::IgnoreClicks
    } else {
        PopupCloseBehavior::CloseOnClickOutside
    };
    let mut anchor = resp.clone();
    anchor.rect = resp.rect.expand2(vec2(0., 3.));

    let prev_fill = ui.visuals().window_fill;
    let prev_stroke = ui.visuals().window_stroke;
    let prev_radius = ui.visuals().window_corner_radius;
    {
        let vis = ui.visuals_mut();
        vis.window_fill = rgb(0x18181f);
        vis.window_stroke = Stroke::new(1.0_f32, rgb(0x3a3a48));
        vis.window_corner_radius = CornerRadius::same(8);
    }
    let is_open = ui.memory(|m| m.is_popup_open(id));
    let open_t = anim_bool(ui, id.with("fade"), is_open, 0.14);
    popup_above_or_below_widget(ui, id, &anchor, side, close_behavior, |ui| {
        ui.multiply_opacity(open_t.max(0.15));
        ui.set_min_width(menu_w);
        ui.spacing_mut().item_spacing.y = 2.;
        ScrollArea::vertical()
            .max_height(max_h)
            .auto_shrink([false, true])
            .scroll_bar_visibility(
                eframe::egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded,
            )
            .show(ui, |ui| draw(ui, menu_w));
    });
    let vis = ui.visuals_mut();
    vis.window_fill = prev_fill;
    vis.window_stroke = prev_stroke;
    vis.window_corner_radius = prev_radius;
}

fn sections(tab: usize, advanced: bool) -> &'static [(&'static str, &'static str)] {
    match tab {
        1 => &[(
            "",
            "display_mode resolution frame_rate sync_interval scaling_mode upscaler upscaler_mode dlss_preset ray_reconstruction upscaler_sharpening frame_generator frame_generation fg_fps_cap reflex frame_warp hdr hdr_peak_nits hdr_paper_white hdr_black_floor",
        )],
        2 => &[
            (
                "Textures & Filtering",
                "texture_detail texture_bias anisotropic_filtering vrs_mode",
            ),
            ("World & Density", "draw_scale crowd_density traffic_density"),
            (
                "Ray Tracing & Post-FX",
                "rt_preset taa motion_blur motion_blur_limit motion_blur_scale exposure gamma",
            ),
        ],
        3 => &[("", "hud_placement hud_scale first_person first_person_fov")],
        4 if advanced => &[
            ("", "console stream_budget card_budget vram_limit M6_KEPT_MIPS_MB nvapi_cvv"),
            (
                "Advanced options",
                "M6_TIER1_ISBE_PACK M6_OPT_GPU_UPLOAD_WCSLOTS M6_OPT_GPU_UPLOAD_HEAPFEED M6_OPT_SUBMIT_HOUSEKEEPING M6_OPT_ASYNC_TIER1_PSO M6_CARD_TIMES",
            ),
        ],
        _ => &[("", "console stream_budget card_budget vram_limit M6_KEPT_MIPS_MB nvapi_cvv")],
    }
}

fn setting(
    ui: &mut Ui,
    row: Rect,
    f: &Field,
    v: &mut String,
    notice: Option<&str>,
    compact: bool,
) -> bool {
    let key = f.0;
    let y = row.center().y;
    let ctrl_w = if compact {
        (row.width() * 0.45).clamp(168., 196.)
    } else {
        242.
    };
    let x = row.right() - ctrl_w;
    let p = ui.painter().clone();
    let sub = hdr_range(key).is_some();
    let is_toggle = matches!(f.2, "off|on" | "on|off");
    p.rect_filled(rect(row.left(), row.top(), row.width(), 1.), 0, LINE);
    let badge_text = if is_pending(key) {
        Some(("Backend pending", rgb(0x292930), rgb(0xb6b6c2), 122.))
    } else {
        notice.map(|txt| (txt, rgb(0x372d23), rgb(0xf3bf76), 156.))
    };
    let badge_anchor_right = if is_toggle { row.right() - 52. } else { x - 14. };
    let title_x = row.left() + if sub && !compact { 16. } else { 0. };
    let title_right = if let Some((_, _, _, bw)) = badge_text {
        badge_anchor_right - bw - 8.
    } else if !compact && !f.3.is_empty() && !is_toggle {
        x - 68.
    } else if is_toggle {
        row.right() - 48.
    } else {
        x - 10.
    };
    label(
        &p.with_clip_rect(rect(
            title_x,
            row.top(),
            (title_right - title_x).max(0.),
            row.height(),
        )),
        title_x,
        y,
        if sub { 13.5 } else { 14.5 },
        !sub,
        if sub { rgb(0xd4d3df) } else { FG },
        f.1,
    );
    if let Some((txt, bg, fg, bw)) = badge_text {
        let badge = rect(badge_anchor_right - bw, y - 11., bw, 22.);
        p.rect_filled(badge, 11, bg);
        p.text(
            badge.center(),
            Align2::CENTER_CENTER,
            txt,
            FontId::proportional(11.5),
            fg,
        );
    }
    if !compact && !f.3.is_empty() && !is_toggle {
        let tag_right = x - badge_text.map_or(18., |(_, _, _, bw)| bw + 32.);
        p.text(
            pos2(tag_right, y),
            Align2::RIGHT_CENTER,
            f.3,
            FontId::proportional(12.5),
            MUTED,
        );
    }
    let bounds = rect(x, y - 17., ctrl_w, 34.);
    let mut change = None;
    if is_toggle {
        let track = rect(row.right() - 38., y - 11., 38., 22.);
        let resp = hit(ui, track.expand2(vec2(6., 8.)), f.1);
        let on = v == "on";
        draw_toggle_switch(ui, &p, resp.id, track, on, resp.hovered());
        if resp.clicked() {
            change = Some(if on { "off" } else { "on" }.into());
        }
    } else if key == "hud_placement" {
        let seg_bounds = rect(row.right() - 242., y - 17., 242., 34.);
        p.rect_filled(seg_bounds, 7, PANEL);
        p.rect_stroke(
            seg_bounds,
            7,
            Stroke::new(1.0_f32, rgb(0x2d2d37)),
            StrokeKind::Inside,
        );
        let opts = [("centered", "Centered"), ("screen edges", "Screen edges")];
        let active_i = opts.iter().position(|(raw, _)| v == raw).unwrap_or(0);
        let pill_x = anim_f32(
            ui,
            Id::new("hud_placement_seg_x"),
            seg_bounds.left() + 3. + 118. * active_i as f32,
            0.20,
        );
        p.rect_filled(rect(pill_x, y - 14., 118., 28.), 5, rgb(0x41414c));
        for (i, (raw, lbl)) in opts.iter().enumerate() {
            let r = rect(seg_bounds.left() + 3. + 118. * i as f32, y - 14., 118., 28.);
            let resp = hit(ui, r, lbl);
            let active = v == raw;
            let hov_t = anim_bool(ui, resp.id.with("hov"), resp.hovered() && !active, 0.12);
            if hov_t > 0.01 {
                p.rect_filled(r, 5, lerp_color(Color32::TRANSPARENT, LINE, hov_t));
            }
            let act_t = anim_bool(ui, resp.id.with("act"), active, 0.16);
            p.text(
                r.center(),
                Align2::CENTER_CENTER,
                *lbl,
                FontId::proportional(13.),
                lerp_color(MUTED, FG, act_t.max(hov_t * 0.5)),
            );
            if resp.clicked() {
                change = Some((*raw).into());
            }
        }
    } else if key == "hud_scale" {
        let seg_bounds = rect(row.right() - 242., y - 17., 242., 34.);
        p.rect_filled(seg_bounds, 7, PANEL);
        p.rect_stroke(
            seg_bounds,
            7,
            Stroke::new(1.0_f32, rgb(0x2d2d37)),
            StrokeKind::Inside,
        );
        let scales = ["50%", "75%", "100%", "125%", "150%"];
        let seg_w = (242. - 6.) / scales.len() as f32;
        let active_i = scales.iter().position(|sc| v == sc).unwrap_or(2);
        let pill_x = anim_f32(
            ui,
            Id::new("hud_scale_seg_x"),
            seg_bounds.left() + 3. + seg_w * active_i as f32,
            0.20,
        );
        p.rect_filled(rect(pill_x, y - 14., seg_w - 1., 28.), 5, rgb(0x41414c));
        for (i, sc) in scales.iter().enumerate() {
            let r = rect(seg_bounds.left() + 3. + seg_w * i as f32, y - 14., seg_w - 1., 28.);
            let resp = hit(ui, r, sc);
            let active = v == sc;
            let hov_t = anim_bool(ui, resp.id.with("hov"), resp.hovered() && !active, 0.12);
            if hov_t > 0.01 {
                p.rect_filled(r, 5, lerp_color(Color32::TRANSPARENT, LINE, hov_t));
            }
            let act_t = anim_bool(ui, resp.id.with("act"), active, 0.16);
            p.text(
                r.center(),
                Align2::CENTER_CENTER,
                *sc,
                FontId::proportional(12.),
                lerp_color(MUTED, FG, act_t.max(hov_t * 0.5)),
            );
            if resp.clicked() {
                change = Some((*sc).into());
            }
        }
    } else if sub || key == "gamma" || key == "exposure" || key == "upscaler_sharpening" {
        let hdr = hdr_range(key);
        let mut values: Vec<_> = f.2.split('|').collect();
        let (range, mut n) = if let Some(range) = hdr {
            let idx = range
                .clone()
                .find(|i| hdr_value(key, *i) == *v)
                .unwrap_or(*range.start());
            let low = *range.start();
            (
                0..=range.end() - low + 1,
                if v == "default" { 0 } else { idx - low + 1 },
            )
        } else if key == "upscaler_sharpening" {
            let pos = values.iter().position(|a| *a == v).unwrap_or(0) as u16;
            (0..=values.len() as u16 - 1, pos)
        } else {
            values.sort_by(|a, b| a.parse::<f32>().unwrap().total_cmp(&b.parse::<f32>().unwrap()));
            (
                0..=values.len() as u16 - 1,
                values.iter().position(|a| *a == v).unwrap() as u16,
            )
        };
        let sw = if compact { 126. } else if sub { 142. } else { 168. };
        let last = *range.end();
        let slider_rect = rect(x, y - 9., sw, 18.);
        let mut child = ui.new_child(UiBuilder::new().max_rect(slider_rect).id_salt(key));
        child.spacing_mut().slider_width = sw;
        child.spacing_mut().slider_rail_height = 4.;
        child.spacing_mut().interact_size.y = 18.;
        child.visuals_mut().selection.bg_fill = ACCENT;
        child.visuals_mut().widgets.inactive.bg_fill = rgb(0x40404a);
        let response = child.put(
            slider_rect,
            Slider::new(&mut n, range)
                .show_value(false)
                .trailing_fill(true),
        );
        let center = x + 7.2 + (sw - 14.4) * f32::from(n) / f32::from(last);
        p.circle_filled(
            pos2(center, y),
            7.,
            if response.has_focus() || response.hovered() {
                ACCENT
            } else {
                FG
            },
        );
        if response.changed() {
            change = Some(match hdr_range(key) {
                Some(_) if n == 0 => "default".into(),
                Some(r) => hdr_value(key, r.start() + n - 1),
                None => values[n as usize].into(),
            });
        }
        let text = if key == "exposure" {
            format!("{v} EV")
        } else {
            display(key, v)
        };
        p.text(
            row.right_center(),
            Align2::RIGHT_CENTER,
            text,
            FontId::proportional(13.),
            FG,
        );
    } else {
        let resp = hit(ui, bounds, f.1);
        let open = ui.memory(|m| m.is_popup_open(resp.id.with("menu")));
        let current_label = display(key, v);
        let truncated =
            draw_dropdown_trigger(ui, &p, resp.id, bounds, &current_label, resp.hovered(), open, 7);
        let resp = if truncated {
            resp.on_hover_text(&current_label)
        } else {
            resp
        };
        let options: Vec<(&str, String)> = f.2.split('|').map(|s| (s, display(key, s))).collect();
        let menu_w = dropdown_menu_width(
            ui,
            bounds.width(),
            options.iter().map(|(_, lbl)| lbl.as_str()),
        );
        menu(ui, &resp, options.len(), menu_w, false, |ui, w| {
            for (raw, lbl) in &options {
                if dropdown_item(ui, w, *raw == v.as_str(), lbl).clicked() {
                    change = Some((*raw).into());
                    ui.memory_mut(|m| m.close_popup());
                }
            }
        });
    }
    if let Some(new) = change.filter(|s| s != v) {
        *v = new;
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn frame(ctx: &Context, app: &mut Launcher, events: Vec<Event>) -> Vec<(String, Pos2)> {
        let output = ctx.run(
            RawInput {
                screen_rect: Some(rect(0., 0., 1200., 760.)),
                events,
                ..Default::default()
            },
            |ctx| app.show(ctx),
        );
        output
            .shapes
            .into_iter()
            .filter_map(|s| {
                if let Shape::Text(t) = s.shape {
                    let p = t.pos + 0.5 * t.galley.size();
                    if s.clip_rect.contains(p) {
                        return Some((t.galley.text().to_owned(), p));
                    }
                }
                None
            })
            .collect()
    }

    pub(super) fn click(ctx: &Context, app: &mut Launcher, caption: &str) {
        let _ = frame(ctx, app, vec![]);
        let labels = frame(ctx, app, vec![]);
        let mut targets = labels.iter().filter(|(s, _)| s == caption);
        let target = if ctx.memory(|m| m.any_popup_open()) {
            targets.next_back()
        } else {
            targets.next()
        };
        let pos = target
            .unwrap_or_else(|| panic!("Missing {caption}: {labels:?}"))
            .1;
        for pressed in [true, false] {
            frame(
                ctx,
                app,
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
        }
    }

    #[test]
    fn ui_interaction_and_pending_pills() {
        let ctx = Context::default();
        setup(&ctx);
        let mut app = Launcher::default();
        click(&ctx, &mut app, "Max FPS");
        assert_eq!(app.profile, preset(3));
        click(&ctx, &mut app, "Display");
        assert_eq!(app.tab, 1);
        click(&ctx, &mut app, "60");
        click(&ctx, &mut app, "30");
        assert!(app.custom);
        assert_eq!(app.profile["frame_rate"], "30");

        // Display tab is 2-column: HDR10 switch is immediately visible with zero scrolling.
        let visible = frame(&ctx, &mut app, vec![]);
        let hdr_pos = visible.iter().find(|(s, _)| s == "HDR10").unwrap().1;
        assert!(!visible.iter().any(|(s, _)| s == "Peak brightness"));
        // Left column right edge = 240 + (924 - 36)/2 = 684 -> switch center at x ~ 665.
        let switch_pos = pos2(665., hdr_pos.y);
        for pressed in [true, false] {
            frame(
                &ctx,
                &mut app,
                vec![
                    Event::PointerMoved(switch_pos),
                    Event::PointerButton {
                        pos: switch_pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
        }
        assert_eq!(app.profile["hdr"], "on");
        let visible = frame(&ctx, &mut app, vec![]);
        for label in ["Peak brightness", "Paper white", "Black floor"] {
            assert!(visible.iter().any(|(s, _)| s == label));
        }

        // Display tab: all settings wired -> zero "Backend pending" pills!
        assert!(!visible.iter().any(|(s, _)| s == "Backend pending"));

        // Graphics tab: all 11 Sprint 46B keys wired -> zero "Backend pending" pills!
        click(&ctx, &mut app, "Graphics");
        let gfx_labels = frame(&ctx, &mut app, vec![]);
        assert!(!gfx_labels.iter().any(|(s, _)| s == "Backend pending"));

        // Mods & DLLs tab: Rain fix is live (Cache: NONE) -> zero "Backend pending" pills!
        click(&ctx, &mut app, "Mods & DLLs");
        let scroll = vec![
            Event::PointerMoved(pos2(500., 500.)),
            Event::MouseWheel {
                unit: MouseWheelUnit::Point,
                delta: vec2(0., -900.),
                modifiers: Modifiers::NONE,
            },
        ];
        frame(&ctx, &mut app, scroll);
        for _ in 0..25 {
            frame(&ctx, &mut app, vec![]);
        }
        let mods_labels = frame(&ctx, &mut app, vec![]);
        assert!(!mods_labels.iter().any(|(s, _)| s == "Backend pending"));
        assert!(mods_labels.iter().any(|(s, _)| s == "Cache: NONE"));
        assert!(mods_labels.iter().any(|(s, _)| s == "Isolated cache"));
        assert!(mods_labels.iter().any(|(s, _)| s == "Not in m6.exe"));
        // Verify missing-DLL notices fire when live_io is active and DLLs are absent.
        assert_eq!(
            app.tools.missing_dll_notice(true, "frame_warp"),
            Some("Needs nvngx_latewarp.dll")
        );
        assert_eq!(
            app.tools.missing_dll_notice(true, "ray_reconstruction"),
            Some("Needs nvngx_dlssd.dll")
        );
        assert_eq!(app.tools.missing_dll_notice(true, "reflex"), None);

        click(&ctx, &mut app, "Play");
        assert_eq!(app.modal, Some(Dialog::Play));
        click(&ctx, &mut app, "Back to launcher");
        assert_eq!(app.modal, None);
    }

    #[test]
    fn manage_custom_profile() {
        let ctx = Context::default();
        setup(&ctx);
        let mut app = Launcher::default();
        click(&ctx, &mut app, "Manage profiles");
        click(&ctx, &mut app, "Clone as custom");
        assert!(app.custom);
        click(&ctx, &mut app, "Import from JSON");
        app.input = "{}".into();
        click(&ctx, &mut app, "Apply as custom");
        assert_eq!(app.profile, preset(0));
        assert_eq!(app.modal, Some(Dialog::Import));
        app.input = export(&preset(3));
        click(&ctx, &mut app, "Apply as custom");
        click(&ctx, &mut app, "Save to custom slot");
        click(&ctx, &mut app, "Done");
        click(&ctx, &mut app, "Series S Canonical");
        assert!(!app.custom);
        click(&ctx, &mut app, "Active profile");
        click(&ctx, &mut app, "Custom");
        assert_eq!(app.profile, preset(3));
        assert!(app.custom);
    }

    #[test]
    fn every_field_has_one_row() {
        let mut keys: Vec<_> = (1..=4)
            .flat_map(|tab| sections(tab, true))
            .flat_map(|s| s.1.split_whitespace())
            .collect();
        keys.sort_unstable();
        let mut expected: Vec<_> = fields().map(|f| f.0).collect();
        expected.sort_unstable();
        assert_eq!(keys, expected);
    }

    #[test]
    fn renders_every_screen() {
        let ctx = Context::default();
        setup(&ctx);
        let mut app = Launcher::default();
        app.profile.insert("hdr".into(), "on".into());
        app.advanced = true;
        for tab in 0..TABS.len() {
            app.tab = tab;
            let _ = ctx.run(
                RawInput {
                    screen_rect: Some(rect(0., 0., 1120., 720.)),
                    ..Default::default()
                },
                |ctx| app.show(ctx),
            );
        }
        for d in [
            Dialog::Play,
            Dialog::Profiles,
            Dialog::Import,
            Dialog::Backup,
            Dialog::Restore(0),
        ] {
            app.open(d, 0.0);
            let _ = ctx.run(
                RawInput {
                    screen_rect: Some(rect(0., 0., 1120., 720.)),
                    ..Default::default()
                },
                |ctx| app.show(ctx),
            );
            assert_eq!(app.modal, Some(d));
        }
    }

    #[test]
    fn preset_workflow_persists_and_syncs_across_all_sections() {
        let root = std::env::temp_dir().join(format!("m6_preset_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let mut app = Launcher {
            live_io: true,
            storage_dir: root.clone(),
            ..Default::default()
        };

        // Edit across Display, Graphics, Interface, and Hardware.
        app.profile.insert("resolution".into(), "2560x1440".into());
        app.profile.insert("dlss_preset".into(), "K".into());
        app.profile.insert("anisotropic_filtering".into(), "16".into());
        app.profile.insert("draw_scale".into(), "125%".into());
        app.profile.insert("hud_placement".into(), "screen edges".into());
        app.profile.insert("first_person_fov".into(), "85".into());
        app.profile.insert("console".into(), "series-x".into());
        app.profile.insert("stream_budget".into(), "3200".into());
        app.profile.insert("M6_KEPT_MIPS_MB".into(), "480".into());
        app.custom = true;
        app.active_named = None;
        app.persist_config();

        // Custom draft must survive restart (saved to profiles/custom.json + launcher-config.json).
        let cfg = load_config(&root);
        assert_eq!(cfg.active_profile, "Custom");
        let (_, reloaded_custom) = load_custom_profile(&root).expect("custom.json persisted");
        assert_eq!(reloaded_custom["resolution"], "2560x1440");
        assert_eq!(reloaded_custom["hud_placement"], "screen edges");
        assert_eq!(reloaded_custom["stream_budget"], "3200");

        // Create named preset; duplicate name and colliding slug must be rejected.
        let created = create_named_profile(&root, "1440p Sharp", app.base, &app.profile).unwrap();
        assert!(create_named_profile(&root, "1440p Sharp", app.base, &preset(0)).is_err());
        assert!(create_named_profile(&root, "1440p-Sharp!", app.base, &preset(0)).is_err());

        // Switching to Series S Canonical reverts every section cleanly.
        app.choose(0);
        assert_eq!(app.profile["resolution"], "1920x1080");
        assert_eq!(app.profile["anisotropic_filtering"], "default");
        assert_eq!(app.profile["hud_placement"], "centered");
        assert_eq!(app.profile["console"], "series-s");
        assert_eq!(app.profile["stream_budget"], "2400");

        // Loading named preset restores all 4 sections and resolves for headless `--play --profile`.
        app.choose_named(&created);
        assert_eq!(app.name(), "1440p Sharp");
        assert_eq!(app.profile["resolution"], "2560x1440");
        assert_eq!(app.profile["anisotropic_filtering"], "16");
        assert_eq!(app.profile["first_person_fov"], "85");
        assert_eq!(app.profile["M6_KEPT_MIPS_MB"], "480");
        let (resolved_name, resolved_p) =
            shortcuts::resolve_profile_for_play(&root, Some("1440p Sharp")).unwrap();
        assert_eq!(resolved_name, "1440p Sharp");
        assert_eq!(resolved_p, app.profile);

        // Forward-migration: removing a key from a saved preset on disk still loads cleanly.
        let named_file = root.join("profiles").join("named").join("1440p-sharp.json");
        let mut raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&named_file).unwrap()).unwrap();
        raw["profile"].as_object_mut().unwrap().remove("vrs_mode");
        std::fs::write(&named_file, serde_json::to_vec_pretty(&raw).unwrap()).unwrap();
        let migrated = load_named_profiles(&root);
        assert_eq!(migrated.len(), 1);
        assert_eq!(migrated[0].profile["vrs_mode"], "default");
        assert_eq!(migrated[0].profile["resolution"], "2560x1440");

        // Deleting active named preset persists current settings as Custom instead of losing them.
        assert!(delete_named_profile(&root, "1440p Sharp").unwrap());
        app.active_named = None;
        app.persist_config();
        assert_eq!(load_config(&root).active_profile, "Custom");
        assert_eq!(
            load_custom_profile(&root).unwrap().1["first_person_fov"],
            "85"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn dropdown_selectors_open_select_and_autoclose() {
        let ctx = Context::default();
        setup(&ctx);
        let mut app = Launcher::default();

        // Open a Display dropdown, select option -> closes immediately; re-open & switch tab -> auto-closes.
        click(&ctx, &mut app, "Display");
        click(&ctx, &mut app, "60");
        assert!(ctx.memory(|m| m.any_popup_open()));
        click(&ctx, &mut app, "40");
        assert_eq!(app.profile["frame_rate"], "40");
        assert!(!ctx.memory(|m| m.any_popup_open()));
        click(&ctx, &mut app, "40");
        assert!(ctx.memory(|m| m.any_popup_open()));
        click(&ctx, &mut app, "Graphics");
        frame(&ctx, &mut app, vec![]);
        assert!(!ctx.memory(|m| m.any_popup_open()));

        // Active profile dropdown opens from header box (now "Custom") and routes "Manage profiles / New preset…".
        click(&ctx, &mut app, "Custom");
        assert!(ctx.memory(|m| m.any_popup_open()));
        click(&ctx, &mut app, "Manage profiles / New preset…");
        frame(&ctx, &mut app, vec![]);
        assert_eq!(app.modal, Some(Dialog::Profiles));
        assert!(!ctx.memory(|m| m.any_popup_open()));
        click(&ctx, &mut app, "Done");

        // Controls tab select() dropdown updates prompt style cleanly.
        click(&ctx, &mut app, "Controls");
        click(&ctx, &mut app, "Auto");
        assert!(ctx.memory(|m| m.any_popup_open()));
        click(&ctx, &mut app, "PlayStation");
        assert!(!ctx.memory(|m| m.any_popup_open()));
        let ctrl_labels = frame(&ctx, &mut app, vec![]);
        assert!(ctrl_labels.iter().any(|(s, _)| s == "PlayStation"));
    }

    #[test]
    fn scroll_height_has_no_extra_blank_overscroll_on_any_tab() {
        let ctx = Context::default();
        setup(&ctx);
        let mut app = Launcher::default();
        // Verify Display (with & without HDR sliders), Graphics (2 sliders), Controls (4 sliders),
        // and Files & logs (nested play.log ScrollArea) never overscroll into blank void.
        for &(tab, hdr_on, last_label) in &[
            (1usize, false, "Reflex 2 Frame Warp"),
            (1usize, true, "Reflex 2 Frame Warp"),
            (2usize, false, "Gamma"),
            (5usize, false, "No play.log entries found."),
        ] {
            app.tab = tab;
            app.profile
                .insert("hdr".into(), if hdr_on { "on" } else { "off" }.into());
            frame(&ctx, &mut app, vec![]);
            for _ in 0..8 {
                frame(
                    &ctx,
                    &mut app,
                    vec![
                        Event::PointerMoved(pos2(600., 400.)),
                        Event::MouseWheel {
                            unit: MouseWheelUnit::Point,
                            delta: vec2(0., -600.),
                            modifiers: Modifiers::NONE,
                        },
                    ],
                );
            }
            let labels = frame(&ctx, &mut app, vec![]);
            let last_y = labels
                .iter()
                .find(|(s, _)| s == last_label)
                .unwrap_or_else(|| panic!("Missing {last_label} on tab {tab} (hdr={hdr_on})"))
                .1
                .y;
            assert!(
                last_y >= 540.,
                "tab {tab} (hdr={hdr_on}) overscrolled '{last_label}' up to y={last_y:.1} (expected >= 540)"
            );
        }
    }

    #[test]
    fn launching_dialog_renders_active_ready_and_failed_states() {
        let ctx = Context::default();
        setup(&ctx);
        let mut app = Launcher::default();
        let plan = build_launch_plan_full(
            &app.paths,
            &app.profile,
            &app.tools.visual_tweaks(),
            &app.tools.controls_config(),
        )
        .unwrap();

        // 1. Active loading state.
        let mut st = LaunchProgress::start("Series S Canonical", &plan, 0.0);
        st.phase = LaunchPhase::Active {
            stage: "Loading shader & pipeline cache…".into(),
            log_tail: vec!["INFO D3D12 device ready".into()],
        };
        app.launch_state = Some(st);
        app.modal = Some(Dialog::Launching);
        let _ = frame(&ctx, &mut app, vec![]);
        let active_labels = frame(&ctx, &mut app, vec![]);
        for expected in [
            "Launching M6",
            "Settings written",
            "Runtime DLLs ready",
            "Starting M6 runtime & shaders",
            "Handing focus to game window",
            "Minimize now",
            "Stop launch",
        ] {
            assert!(
                active_labels.iter().any(|(s, _)| s == expected),
                "missing '{expected}' in active launch modal"
            );
        }

        // 2. Window ready handoff state.
        app.launch_state
            .as_mut()
            .unwrap()
            .mark_window_ready(4.0, Some(0x1));
        let ready_labels = frame(&ctx, &mut app, vec![]);
        assert!(ready_labels
            .iter()
            .any(|(s, _)| s == "Game window active — switching to game"));
        assert!(ready_labels.iter().any(|(s, _)| s == "Runtime ready"));

        // 3. Failed state + Copy log + Back to launcher.
        app.launch_state.as_mut().unwrap().mark_failed(
            4.5,
            1,
            vec!["00:04.182 ERROR DXGI_ERROR_DEVICE_REMOVED".into()],
        );
        let failed_labels = frame(&ctx, &mut app, vec![]);
        for expected in ["Launch failed", "Exit code 1", "Retry launch", "Copy log", "Back to launcher"] {
            assert!(
                failed_labels.iter().any(|(s, _)| s == expected),
                "missing '{expected}' in failed launch modal"
            );
        }
        click(&ctx, &mut app, "Copy log");
        assert_eq!(app.status, "Launch log copied.");
        click(&ctx, &mut app, "Back to launcher");
        assert_eq!(app.modal, None);
        assert!(app.launch_state.is_none());
    }
}
