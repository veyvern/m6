//! Headless `--play [--profile "<name>"]` CLI parsing/execution and native
//! Windows Desktop `.lnk` shortcut creation via Shell COM `IShellLinkW`.

use std::path::{Path, PathBuf};

use crate::controls_io::{load_controls, write_controls_ini_atomic, ControlsConfig};
use crate::ini::write_ini_atomic_with_rain_fix;
use crate::launch::{
    build_launch_plan_full, inspect_runtime, spawn_game, LaunchPlan, RuntimePaths,
};
use crate::overlays_io::load_visual_tweaks;
use crate::profile::{preset, validate_profile, Profile, NAMES};
use crate::profiles_io::{load_config, load_custom_profile, load_named_profiles};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliMode {
    Gui,
    Play { profile: Option<String> },
}

/// Parses command-line arguments (excluding argv[0]).
/// Supports `--play`, `--play --profile "<name>"`, and `--play --profile=<name>`.
pub fn parse_cli_args(args: &[String]) -> Result<CliMode, String> {
    let mut play = false;
    let mut profile: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--play" {
            play = true;
            i += 1;
        } else if a == "--profile" {
            let Some(val) = args.get(i + 1) else {
                return Err("--profile requires a profile name.".into());
            };
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err("--profile name cannot be empty.".into());
            }
            profile = Some(trimmed.to_string());
            i += 2;
        } else if let Some(rest) = a.strip_prefix("--profile=") {
            let trimmed = rest.trim();
            if trimmed.is_empty() {
                return Err("--profile name cannot be empty.".into());
            }
            profile = Some(trimmed.to_string());
            i += 1;
        } else {
            return Err(format!("Unknown launcher argument: {a}"));
        }
    }
    if !play && profile.is_some() {
        return Err("--profile requires --play.".into());
    }
    if play {
        Ok(CliMode::Play { profile })
    } else {
        Ok(CliMode::Gui)
    }
}

/// Safe PowerShell single-quoted string literal escaping (`'` -> `''`), matching Vodka.
pub fn ps_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

/// Formats the Windows CLI arguments string for a quick-launch shortcut targeting `profile_name`.
pub fn quick_launch_args(profile_name: &str) -> String {
    let clean = profile_name.replace('"', "");
    format!("--play --profile \"{clean}\"")
}

/// Formats the copyable PowerShell quick-launch command for `launcher_exe` + `profile_name`.
pub fn format_quick_launch_command(launcher_exe: &Path, profile_name: &str) -> String {
    format!(
        "& {} --play --profile {}",
        ps_single_quote(&launcher_exe.to_string_lossy()),
        ps_single_quote(profile_name)
    )
}

/// Resolves a profile by name (`Series S Canonical`, `Balanced`, `Series X Quality`,
/// `Max FPS`, or `Custom`), falling back to the saved config active profile when `None`.
pub fn resolve_profile_for_play(
    storage_dir: &Path,
    requested: Option<&str>,
) -> Result<(String, Profile), String> {
    let cfg = load_config(storage_dir);
    let wanted = requested
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(cfg.active_profile.as_str());

    if wanted.eq_ignore_ascii_case("Custom") {
        let (_, p) = load_custom_profile(storage_dir)
            .ok_or_else(|| "Custom profile not found or invalid in storage.".to_string())?;
        validate_profile(&p).map_err(|e| e.to_string())?;
        return Ok(("Custom".into(), p));
    }

    if let Some(idx) = NAMES.iter().position(|n| n.eq_ignore_ascii_case(wanted)) {
        let p = preset(idx);
        validate_profile(&p).map_err(|e| e.to_string())?;
        return Ok((NAMES[idx].into(), p));
    }

    if let Some(named) = load_named_profiles(storage_dir)
        .into_iter()
        .find(|n| n.name.eq_ignore_ascii_case(wanted))
    {
        validate_profile(&named.profile).map_err(|e| e.to_string())?;
        return Ok((named.name, named.profile));
    }

    Err(format!("Unknown profile \"{wanted}\"."))
}

#[derive(Clone, Debug)]
pub struct PreparedPlay {
    #[cfg_attr(not(test), allow(dead_code))]
    pub profile_name: String,
    pub profile: Profile,
    pub rain_fix: bool,
    pub controls: ControlsConfig,
    pub paths: RuntimePaths,
    pub plan: LaunchPlan,
}

/// Validates profile, checks runtime files and memory preflight (commit >= 4 GiB, free RAM >= 1 GiB),
/// and constructs the exact launch plan without spawning `m6.exe` (testable offline).
pub fn prepare_headless_play(
    storage_dir: &Path,
    requested: Option<&str>,
    commit_gib: Option<f32>,
    free_ram_gib: Option<f32>,
) -> Result<PreparedPlay, String> {
    let (profile_name, profile) = resolve_profile_for_play(storage_dir, requested)?;
    let cfg = load_config(storage_dir);
    let paths = RuntimePaths::from_config(&cfg);
    let status = inspect_runtime(&paths);
    if !status.exe_exists {
        return Err(format!("m6.exe not found at {}", paths.m6_exe.display()));
    }
    if !status.game_ok {
        return Err(format!(
            "game_scarlett_master.exe not found in {}",
            paths.game_dir.display()
        ));
    }
    if let Some(c) = commit_gib {
        if c < 4.0 {
            return Err(format!(
                "System commit headroom ({c:.2} GiB) is below the 4.0 GiB floor."
            ));
        }
    }
    if let Some(f) = free_ram_gib {
        if f < 1.0 {
            return Err(format!(
                "Available physical RAM ({f:.2} GiB) is below the 1.0 GiB floor."
            ));
        }
    }
    let tweaks = load_visual_tweaks(storage_dir);
    let controls = load_controls(storage_dir);
    let plan = build_launch_plan_full(&paths, &profile, &tweaks, &controls)?;
    Ok(PreparedPlay {
        profile_name,
        profile,
        rain_fix: tweaks.rain_fix,
        controls,
        paths,
        plan,
    })
}

/// Executes headless `--play`: validates, checks memory preflight, writes atomic `settings.ini`,
/// syncs `controls.ini` when overridden, and spawns `m6.exe` with zero GUI window.
pub fn run_headless_play(storage_dir: &Path, requested: Option<&str>) -> Result<(), String> {
    let (commit_gib, free_ram_gib) = query_memory_headroom();
    let prepared = prepare_headless_play(storage_dir, requested, commit_gib, free_ram_gib)?;
    write_ini_atomic_with_rain_fix(
        &prepared.paths.settings_ini_path(),
        &prepared.profile,
        prepared.rain_fix,
    )?;
    write_controls_ini_atomic(
        &prepared.paths.larp_root().join("controls.ini"),
        &prepared.controls,
    )?;
    let _child = spawn_game(&prepared.plan)?;
    Ok(())
}

fn query_memory_headroom() -> (Option<f32>, Option<f32>) {
    #[cfg(windows)]
    {
        use windows::Win32::System::ProcessStatus::{GetPerformanceInfo, PERFORMANCE_INFORMATION};
        let mut m = PERFORMANCE_INFORMATION::default();
        let ok = unsafe { GetPerformanceInfo(&mut m, size_of::<PERFORMANCE_INFORMATION>() as u32) }
            .is_ok();
        if !ok {
            return (None, None);
        }
        let gib = |pages: usize| pages as f32 * m.PageSize as f32 / 1073741824.;
        (
            Some(gib(m.CommitLimit.saturating_sub(m.CommitTotal))),
            Some(gib(m.PhysicalAvailable)),
        )
    }
    #[cfg(not(windows))]
    {
        (None, None)
    }
}

#[cfg(windows)]
fn known_folder(id: &windows::core::GUID, label: &str) -> Result<PathBuf, String> {
    use windows::Win32::System::Com::CoTaskMemFree;
    use windows::Win32::UI::Shell::{SHGetKnownFolderPath, KF_FLAG_DEFAULT};
    unsafe {
        let pwstr = SHGetKnownFolderPath(id, KF_FLAG_DEFAULT, None)
            .map_err(|e| format!("locate {label} folder: {e}"))?;
        let s = pwstr
            .to_string()
            .map_err(|e| format!("decode {label} path: {e}"))?;
        CoTaskMemFree(Some(pwstr.0.cast()));
        Ok(PathBuf::from(s))
    }
}

/// Locates the current user's Windows Desktop directory via `SHGetKnownFolderPath(FOLDERID_Desktop)`.
#[cfg(windows)]
pub fn desktop_dir() -> Result<PathBuf, String> {
    known_folder(&windows::Win32::UI::Shell::FOLDERID_Desktop, "Desktop")
}

/// Locates the current user's Start Menu Programs folder (`%APPDATA%\Microsoft\Windows\Start Menu\Programs`).
#[cfg(windows)]
pub fn start_menu_programs_dir() -> Result<PathBuf, String> {
    known_folder(
        &windows::Win32::UI::Shell::FOLDERID_Programs,
        "Start Menu Programs",
    )
}

#[cfg(not(windows))]
pub fn desktop_dir() -> Result<PathBuf, String> {
    Err("Desktop folder lookup is only available on Windows.".into())
}

#[cfg(not(windows))]
pub fn start_menu_programs_dir() -> Result<PathBuf, String> {
    Err("Start Menu folder lookup is only available on Windows.".into())
}

/// Creates a Windows `.lnk` shortcut at `dest_lnk` using Shell COM `IShellLinkW` with embedded `M6.ico` (index 0).
#[cfg(windows)]
pub fn create_lnk_shortcut_with_args(
    dest_lnk: &Path,
    launcher_exe: &Path,
    args: &str,
    description: &str,
) -> Result<(), String> {
    use windows::core::{HSTRING, Interface};
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, IPersistFile, CLSCTX_INPROC_SERVER,
        COINIT_APARTMENTTHREADED,
    };
    use windows::Win32::UI::Shell::{IShellLinkW, ShellLink};
    use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    if !launcher_exe.is_absolute() {
        return Err("Launcher executable path must be absolute.".into());
    }
    if let Some(parent) = dest_lnk.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create {}: {e}", parent.display()))?;
    }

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

    let link: IShellLinkW = unsafe { CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER) }
        .map_err(|e| format!("CoCreateInstance(ShellLink): {e}"))?;
    let persist: IPersistFile = link
        .cast()
        .map_err(|e| format!("QueryInterface(IPersistFile): {e}"))?;

    let target_w = HSTRING::from(launcher_exe.as_os_str());
    let args_w = HSTRING::from(args);
    let workdir_w = HSTRING::from(
        launcher_exe
            .parent()
            .unwrap_or(Path::new("."))
            .as_os_str(),
    );
    let desc_w = HSTRING::from(description);
    let dest_w = HSTRING::from(dest_lnk.as_os_str());

    unsafe {
        link.SetPath(&target_w)
            .map_err(|e| format!("IShellLinkW::SetPath: {e}"))?;
        link.SetArguments(&args_w)
            .map_err(|e| format!("IShellLinkW::SetArguments: {e}"))?;
        link.SetWorkingDirectory(&workdir_w)
            .map_err(|e| format!("IShellLinkW::SetWorkingDirectory: {e}"))?;
        link.SetDescription(&desc_w)
            .map_err(|e| format!("IShellLinkW::SetDescription: {e}"))?;
        // m6-launcher.exe embeds design/M6.ico as icon resource index 0 via build.rs.
        link.SetIconLocation(&target_w, 0)
            .map_err(|e| format!("IShellLinkW::SetIconLocation: {e}"))?;
        link.SetShowCmd(SW_SHOWNORMAL)
            .map_err(|e| format!("IShellLinkW::SetShowCmd: {e}"))?;
        persist
            .Save(&dest_w, true)
            .map_err(|e| format!("IPersistFile::Save: {e}"))?;
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn create_lnk_shortcut_with_args(
    _dest_lnk: &Path,
    _launcher_exe: &Path,
    _args: &str,
    _description: &str,
) -> Result<(), String> {
    Err("Windows .lnk shortcuts are only available on Windows.".into())
}

/// Creates a Windows `.lnk` shortcut targeting `launcher_exe --play --profile "<profile_name>"`.
pub fn create_lnk_shortcut(
    dest_lnk: &Path,
    launcher_exe: &Path,
    profile_name: &str,
) -> Result<(), String> {
    create_lnk_shortcut_with_args(
        dest_lnk,
        launcher_exe,
        &quick_launch_args(profile_name),
        &format!("Launch Mission 6 ({profile_name})"),
    )
}

/// Creates `M6 Launcher.lnk` on the user's Windows Desktop targeting the current executable.
pub fn create_desktop_shortcut(profile_name: &str) -> Result<PathBuf, String> {
    let desktop = desktop_dir()?;
    let exe = std::env::current_exe().map_err(|e| format!("locate current exe: {e}"))?;
    let dest = desktop.join("M6 Launcher.lnk");
    create_lnk_shortcut(&dest, &exe, profile_name)?;
    Ok(dest)
}

/// Returns the Start Menu shortcut path (`%APPDATA%\Microsoft\Windows\Start Menu\Programs\M6 Launcher.lnk`).
pub fn start_menu_shortcut_path() -> Result<PathBuf, String> {
    Ok(start_menu_programs_dir()?.join("M6 Launcher.lnk"))
}

/// Registers `M6 Launcher` in the Windows Start Menu / Search app list (opens launcher GUI).
pub fn create_start_menu_shortcut() -> Result<PathBuf, String> {
    let dest = start_menu_shortcut_path()?;
    let exe = std::env::current_exe().map_err(|e| format!("locate current exe: {e}"))?;
    create_lnk_shortcut_with_args(&dest, &exe, "", "M6 Launcher — Mission 6 on Windows")?;
    Ok(dest)
}

/// Removes `M6 Launcher.lnk` from the Windows Start Menu if present.
pub fn remove_start_menu_shortcut() -> Result<bool, String> {
    let dest = start_menu_shortcut_path()?;
    if dest.is_file() {
        std::fs::remove_file(&dest)
            .map_err(|e| format!("remove {}: {e}", dest.display()))?;
        Ok(true)
    } else {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profiles_io::{save_config, LauncherConfig};

    #[test]
    fn cli_arg_parsing_and_shortcut_quoting() {
        assert_eq!(parse_cli_args(&[]), Ok(CliMode::Gui));
        assert_eq!(
            parse_cli_args(&["--play".into()]),
            Ok(CliMode::Play { profile: None })
        );
        assert_eq!(
            parse_cli_args(&["--play".into(), "--profile".into(), "Balanced".into()]),
            Ok(CliMode::Play {
                profile: Some("Balanced".into())
            })
        );
        assert_eq!(
            parse_cli_args(&["--play".into(), "--profile=Custom".into()]),
            Ok(CliMode::Play {
                profile: Some("Custom".into())
            })
        );
        assert!(parse_cli_args(&["--play".into(), "--profile".into()]).is_err());
        assert!(parse_cli_args(&["--profile".into(), "Custom".into()]).is_err());
        assert!(parse_cli_args(&["--unknown".into()]).is_err());

        // Safe PowerShell single-quote escaping
        assert_eq!(ps_single_quote("O'Brien's Profile"), "'O''Brien''s Profile'");
        let cmd = format_quick_launch_command(
            Path::new(r"C:\Games\O'Neil\m6-launcher.exe"),
            "Balanced",
        );
        assert_eq!(
            cmd,
            "& 'C:\\Games\\O''Neil\\m6-launcher.exe' --play --profile 'Balanced'"
        );
        assert_eq!(
            quick_launch_args("Series S Canonical"),
            "--play --profile \"Series S Canonical\""
        );
    }

    #[test]
    fn headless_play_preflight_validates_and_creates_temp_lnk() {
        let root = std::env::temp_dir().join(format!("m6_shortcuts_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let bin = root.join("bin");
        let game = root.join("game");
        let storage = root.join("storage");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&game).unwrap();
        std::fs::write(bin.join("m6.exe"), b"MZ-stub").unwrap();
        std::fs::write(game.join("game_scarlett_master.exe"), b"MZ-game").unwrap();

        let cfg = LauncherConfig {
            active_profile: "Series S Canonical".into(),
            base_preset: 0,
            m6_exe: bin.join("m6.exe").to_string_lossy().into(),
            game_dir: game.to_string_lossy().into(),
            data_dir: root.join("data").to_string_lossy().into(),
            cache_dir: root.join("cache").to_string_lossy().into(),
            logs_dir: root.join("logs").to_string_lossy().into(),
        };
        save_config(&storage, &cfg).unwrap();

        // Passes preflight with healthy memory
        let prep =
            prepare_headless_play(&storage, Some("Balanced"), Some(10.0), Some(8.0))
                .unwrap();
        assert_eq!(prep.profile_name, "Balanced");
        assert_eq!(prep.plan.args[4], "series-s");

        // Fails closed below 4 GiB commit or 1 GiB free RAM
        assert!(prepare_headless_play(&storage, None, Some(3.5), Some(8.0)).is_err());
        assert!(prepare_headless_play(&storage, None, Some(10.0), Some(0.5)).is_err());

        // Real Windows COM .lnk creation inside isolated temp dir
        #[cfg(windows)]
        {
            let fake_launcher = bin.join("m6-launcher.exe");
            std::fs::write(&fake_launcher, b"MZ-launcher").unwrap();
            let lnk = root.join("M6 Launcher.lnk");
            create_lnk_shortcut(&lnk, &fake_launcher, "Series S Canonical").unwrap();
            assert!(lnk.is_file());
            assert!(std::fs::metadata(&lnk).unwrap().len() > 64);

            // Start Menu GUI .lnk (empty args) in isolated temp dir
            let sm_lnk = root.join("StartMenu_M6 Launcher.lnk");
            create_lnk_shortcut_with_args(&sm_lnk, &fake_launcher, "", "M6 Launcher").unwrap();
            assert!(sm_lnk.is_file());
            assert!(std::fs::metadata(&sm_lnk).unwrap().len() > 64);
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
