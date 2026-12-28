use std::collections::BTreeMap;

pub type Profile = BTreeMap<String, String>;
pub const NAMES: [&str; 4] = [
    "Series S Canonical",
    "Balanced",
    "Series X Quality",
    "Max FPS",
];

// First option is the Series S Canonical default.
// 48 wired controls synced with M6 d303b37 (21 base settings.rs + 10 CLI/M6_* runtime switches + 11 Sprint 46B + 4 HDR10 + 2 Sprint 46C).
pub struct Field(
    pub &'static str,
    pub &'static str,
    pub &'static str,
    pub &'static str,
);
pub const FIELDS: &[Field] = &[
    Field(
        "display_mode",
        "Display mode",
        "default|borderless|fullscreen|windowed",
        "Restart",
    ),
    Field(
        "resolution",
        "Resolution",
        "1920x1080|1280x720|1664x936|2560x1440|3440x1440|5120x1440|3840x2160",
        "Restart",
    ),
    Field("frame_rate", "Frame rate cap", "60|30|40", ""),
    Field("sync_interval", "Sync interval", "1|2|3|4", "Reset"),
    Field(
        "scaling_mode",
        "Render scale",
        "1/1|29/30|14/15|11/12|9/10|7/8|5/6|4/5|3/4|2/3|1/2",
        "Reset",
    ),
    Field("upscaler", "Upscaler", "dlss|off|fsr|dittosr", "Reset"),
    Field(
        "upscaler_mode",
        "Upscaler mode",
        "default|native|ultra quality|quality|balanced|performance|ultra performance",
        "Reset",
    ),
    Field("dlss_preset", "DLSS preset", "default|E|J|K", "Reset"),
    Field(
        "ray_reconstruction",
        "Ray Reconstruction",
        "off|on",
        "Reset",
    ),
    Field(
        "upscaler_sharpening",
        "Sharpening",
        "default|off|0.1|0.2|0.3|0.4|0.5|0.6|0.7|0.8|0.9|1",
        "",
    ),
    Field(
        "frame_generator",
        "Frame generator",
        "dlss|fsr|mvfg|ditto",
        "",
    ),
    Field(
        "frame_generation",
        "Frame generation",
        "off|2x|3x|4x|5x|6x",
        "",
    ),
    Field(
        "fg_fps_cap",
        "FG FPS cap",
        "off|40|48|60|72|80|90|100|120|144|165|240",
        "",
    ),
    Field("reflex", "NVIDIA Reflex", "default|off|on|boost", ""),
    Field("frame_warp", "Reflex 2 Frame Warp", "off|on", ""),
    Field("hdr", "HDR10", "off|on", "Restart"),
    Field("hdr_peak_nits", "Peak brightness", "default", "Restart"),
    Field("hdr_paper_white", "Paper white", "default", ""),
    Field("hdr_black_floor", "Black floor", "default", "Restart"),
    Field(
        "texture_detail",
        "Texture detail",
        "full|1 level down|2 levels down",
        "",
    ),
    Field(
        "texture_bias",
        "Texture sharpness bias",
        "default|-2.0|-1.5|-1.0|-0.5|0.0|+0.5|+1.0|+1.5|+2.0",
        "",
    ),
    Field(
        "anisotropic_filtering",
        "Anisotropic filtering",
        "default|4|8|16",
        "Reset",
    ),
    Field(
        "vrs_mode",
        "Variable Rate Shading",
        "default|off|2x1|2x2",
        "",
    ),
    Field(
        "draw_scale",
        "Draw distance scale",
        "default|20%|40%|60%|80%|100%|125%|150%",
        "",
    ),
    Field(
        "crowd_density",
        "Crowd density",
        "default|0%|25%|50%|65%|80%|100%|125%|150%",
        "",
    ),
    Field(
        "traffic_density",
        "Traffic density",
        "default|0%|25%|50%|65%|80%|100%|125%|150%",
        "",
    ),
    Field(
        "rt_preset",
        "RT quality & denoiser",
        "default|auto|crisp|max|raw|rr|off",
        "",
    ),
    Field("taa", "Temporal anti-aliasing", "default|0|1|2", "Reset"),
    Field("motion_blur", "Motion blur", "default|off|on", "Reset"),
    Field(
        "motion_blur_limit",
        "Motion blur limit",
        "default|4|8|12|16|24|32",
        "",
    ),
    Field(
        "motion_blur_scale",
        "Motion blur scale",
        "default|0.25|0.5|0.75|1|1.5|2",
        "",
    ),
    Field(
        "exposure",
        "Exposure",
        "0.0|-2.0|-1.5|-1.0|-0.75|-0.5|-0.25|+0.25|+0.5|+0.75|+1.0|+1.5|+2.0",
        "",
    ),
    Field(
        "gamma",
        "Gamma",
        "15|0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30",
        "",
    ),
    Field(
        "hud_placement",
        "HUD placement",
        "centered|screen edges",
        "",
    ),
    Field("hud_scale", "HUD scale", "100%|50%|75%|125%|150%", ""),
    Field("first_person", "First-person view", "off|on", ""),
    Field(
        "first_person_fov",
        "First-person FOV",
        "default|55|65|75|85|95|100",
        "",
    ),
    Field("console", "Console", "series-s|series-x", ""),
    Field(
        "stream_budget",
        "Stream budget",
        "2400|1800|2000|2200|2600|2800|3200|3600|4000",
        "",
    ),
    Field(
        "card_budget",
        "Card budget",
        "auto|3584|4096|4608|5120|5632|6144|8192|10240|12288|16384",
        "",
    ),
    Field(
        "vram_limit",
        "Video memory limit",
        "default|auto|4096|4608|5120|5632|6144|8192|10240|12288|16384",
        "",
    ),
    Field(
        "M6_KEPT_MIPS_MB",
        "Kept mips",
        "360|0|120|240|480|600|720",
        "",
    ),
    Field("nvapi_cvv", "NVAPI CPU-visible VRAM", "off|on", ""),
    Field("M6_TIER1_ISBE_PACK", "Tier-1 packing", "on|off", ""),
    Field("M6_OPT_GPU_UPLOAD_WCSLOTS", "Upload slots", "on|off", ""),
    Field(
        "M6_OPT_GPU_UPLOAD_HEAPFEED",
        "Upload heap feed",
        "on|off",
        "",
    ),
    Field(
        "M6_OPT_SUBMIT_HOUSEKEEPING",
        "Submit housekeeping",
        "on|off",
        "",
    ),
    Field(
        "M6_OPT_ASYNC_TIER1_PSO",
        "Async Tier-1 pipelines",
        "on|off",
        "",
    ),
    Field("M6_CARD_TIMES", "GPU profiling", "off|on", ""),
];

// All Display/Graphics/Interface/Hardware controls are wired live.
pub const PENDING: &[Field] = &[];

pub fn fields() -> impl Iterator<Item = &'static Field> {
    FIELDS.iter().chain(PENDING)
}

pub fn is_pending(key: &str) -> bool {
    PENDING.iter().any(|f| f.0 == key)
}

pub fn is_ini_key(key: &str) -> bool {
    !is_pending(key)
        && !key.starts_with("M6_")
        && !matches!(key, "console" | "stream_budget" | "card_budget")
        && FIELDS.iter().any(|f| f.0 == key)
}

pub fn hdr_range(key: &str) -> Option<std::ops::RangeInclusive<u16>> {
    match key {
        "hdr_peak_nits" => Some(400..=1000),
        "hdr_paper_white" => Some(80..=400),
        "hdr_black_floor" => Some(0..=10),
        _ => None,
    }
}

pub fn hdr_value(key: &str, n: u16) -> String {
    if key == "hdr_black_floor" {
        format!("0.{n:03}")
    } else {
        n.to_string()
    }
}

impl Field {
    pub fn accepts(&self, s: &str) -> bool {
        self.2.split('|').any(|v| v == s)
            || hdr_range(self.0).is_some_and(|mut range| range.any(|v| hdr_value(self.0, v) == s))
    }
}

pub fn validate_profile(p: &Profile) -> Result<(), &'static str> {
    if p.len() != fields().count() || !fields().all(|f| p.get(f.0).is_some_and(|v| f.accepts(v))) {
        return Err("Check for missing, unknown or invalid options.");
    }
    Ok(())
}

/// Migrates a stored/imported profile forward: drops retired keys (e.g. `language`) and
/// fills any newly added fields from `preset(base_preset)` without clobbering user values.
pub fn migrate_profile(base_preset: usize, p: &mut Profile) {
    p.remove("language");
    let defaults = preset(base_preset.min(NAMES.len() - 1));
    for (k, v) in defaults {
        p.entry(k).or_insert(v);
    }
}

pub fn preset(index: usize) -> Profile {
    let mut p: Profile = fields()
        .map(|f| (f.0.into(), f.2.split('|').next().unwrap().into()))
        .collect();
    match index {
        // 0 = Series S Canonical: 100% bit-exact defaults across Display, Graphics, Interface, Hardware.
        0 => {}
        // 1 = Balanced: Series S + DLSS Balanced (K) + 2x FG + Reflex + 8x AF + 80% density + blur off.
        1 => {
            for (k, v) in [
                ("upscaler_mode", "balanced"),
                ("dlss_preset", "K"),
                ("frame_generation", "2x"),
                ("reflex", "on"),
                ("anisotropic_filtering", "8"),
                ("crowd_density", "80%"),
                ("traffic_density", "80%"),
                ("motion_blur", "off"),
            ] {
                p.insert(k.into(), v.into());
            }
        }
        // 2 = Series X Quality: Series X + DLSS Quality (K) + 2x FG + 16x AF + 125% draw/density + RT Crisp + 3200/480 MiB.
        2 => {
            for (k, v) in [
                ("upscaler_mode", "quality"),
                ("dlss_preset", "K"),
                ("frame_generation", "2x"),
                ("reflex", "on"),
                ("anisotropic_filtering", "16"),
                ("draw_scale", "125%"),
                ("crowd_density", "125%"),
                ("traffic_density", "125%"),
                ("rt_preset", "crisp"),
                ("console", "series-x"),
                ("stream_budget", "3200"),
                ("M6_KEPT_MIPS_MB", "480"),
            ] {
                p.insert(k.into(), v.into());
            }
        }
        // 3 = Max FPS: Series S + DLSS Performance (K) + 2x FG + Reflex Boost + Textures -1 + 80% draw + 65% density + RT off + 2000/240 MiB.
        3 => {
            for (k, v) in [
                ("upscaler_mode", "performance"),
                ("dlss_preset", "K"),
                ("frame_generation", "2x"),
                ("reflex", "boost"),
                ("texture_detail", "1 level down"),
                ("draw_scale", "80%"),
                ("crowd_density", "65%"),
                ("traffic_density", "65%"),
                ("rt_preset", "off"),
                ("motion_blur", "off"),
                ("stream_budget", "2000"),
                ("M6_KEPT_MIPS_MB", "240"),
            ] {
                p.insert(k.into(), v.into());
            }
        }
        _ => {}
    }
    p
}

pub fn import(s: &str) -> Result<Profile, &'static str> {
    if s.len() > 256 * 1024 {
        return Err("Profile exceeds 256 KiB.");
    }
    let mut p: Profile = serde_json::from_str(s).map_err(|_| "Paste the JSON copied from Export.")?;
    if p.is_empty() {
        return Err("Check for missing, unknown or invalid options.");
    }
    migrate_profile(0, &mut p);
    validate_profile(&p)?;
    Ok(p)
}

pub fn export(p: &Profile) -> String {
    serde_json::to_string_pretty(p).expect("profile contains only strings")
}

// Text preview for Play modal / copy.
pub fn command(p: &Profile) -> String {
    let mut cmd = format!(
        r#"m6.exe run "<game>\game_scarlett_master.exe" --execute --console {} --stream-budget {}"#,
        p["console"], p["stream_budget"]
    );
    if p["card_budget"] != "auto" {
        cmd.push_str(&format!(" --card-budget {}", p["card_budget"]));
    }
    cmd.push_str(" -- -skipToIIS");
    cmd
}

pub fn environment(p: &Profile) -> String {
    FIELDS
        .iter()
        .filter(|f| f.0.starts_with("M6_"))
        .map(|f| {
            let value = match p[f.0].as_str() {
                "on" => "1",
                "off" => "0",
                v => v,
            };
            format!("{}={value}", f.0)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn pools(p: &Profile) -> f32 {
    (p["stream_budget"].parse::<f32>().unwrap() + p["M6_KEPT_MIPS_MB"].parse::<f32>().unwrap())
        / 1024.
}

pub fn display(key: &str, s: &str) -> String {
    match s {
        "dlss" => "DLSS",
        "fsr" => "FSR",
        "mvfg" => "MVFG",
        "dittosr" => "DittoSR",
        "series-s" => "Series S",
        "series-x" => "Series X",
        "auto" if key == "card_budget" => "Auto (DXGI)",
        "rr" => "RR",
        "default" => "Default",
        "auto" => "Auto",
        _ if key == "first_person_fov" => return format!("{s}°"),
        _ if key == "resolution" => return s.replace('x', " × "),
        _ if key == "anisotropic_filtering" => return format!("{s}×"),
        _ if key == "fg_fps_cap" && s != "off" => return format!("{s} FPS"),
        _ if matches!(key, "frame_generation" | "vrs_mode") && s != "off" => {
            return s.replace('x', "×")
        }
        _ if matches!(
            key,
            "card_budget" | "stream_budget" | "M6_KEPT_MIPS_MB" | "vram_limit"
        ) =>
        {
            return format!("{s} MiB")
        }
        _ if matches!(key, "hdr_peak_nits" | "hdr_paper_white") => return format!("{s} nits"),
        _ => return s[..1].to_uppercase() + &s[1..],
    }
    .into()
}

#[test]
fn profiles_are_isolated_and_validated() {
    assert_eq!(FIELDS.len(), 49);
    assert_eq!(PENDING.len(), 0);
    for i in 0..NAMES.len() {
        let p = preset(i);
        assert_eq!(p.len(), 49);
        assert!(!p.contains_key("language"));
        assert_eq!(import(&export(&p)).as_ref(), Ok(&p));
        let mut legacy = p.clone();
        legacy.insert("language".into(), "fr".into());
        assert_eq!(import(&export(&legacy)), Ok(p));
    }
    let mut p = preset(2);
    assert_eq!(p["console"], "series-x");
    assert_eq!(preset(1)["console"], "series-s");
    assert_eq!(preset(0)["frame_generation"], "off");
    assert_eq!(format!("{:.2}", pools(&preset(0))), "2.70");
    assert_eq!(format!("{:.2}", pools(&preset(1))), "2.70");
    assert_eq!(format!("{:.2}", pools(&p)), "3.59");
    assert_eq!(format!("{:.2}", pools(&preset(3))), "2.19");
    p.insert("resolution".into(), "1x1".into());
    assert!(import(&serde_json::to_string(&p).unwrap()).is_err());
    assert!(import("{}").is_err());
    assert!(import(&" ".repeat(262145)).is_err());
}

#[test]
fn sprint_46c_and_hdr_settings_are_live_and_validated() {
    let base = preset(0);
    let mut p = base.clone();
    assert!(PENDING.is_empty());
    for key in ["ray_reconstruction", "frame_warp"] {
        assert!(!is_pending(key), "{key} must be live");
        assert!(is_ini_key(key), "{key} must be an ini key");
        assert_eq!(p[key], "off", "{key} default");
        for v in ["off", "on"] {
            p.insert(key.into(), v.into());
            assert_eq!(import(&export(&p)).as_ref(), Ok(&p));
        }
        p.insert(key.into(), "invalid".into());
        assert!(import(&export(&p)).is_err(), "{key}");
        p.insert(key.into(), "on".into());
    }
    for (key, lo, hi, bad) in [
        ("hdr_peak_nits", "400", "1000", ["399", "1001"]),
        ("hdr_paper_white", "80", "400", ["79", "401"]),
        ("hdr_black_floor", "0.000", "0.010", ["-0.001", "0.011"]),
    ] {
        for v in bad {
            p.insert(key.into(), v.into());
            assert!(import(&export(&p)).is_err());
        }
        for v in [lo, hi] {
            p.insert(key.into(), v.into());
            assert!(import(&export(&p)).is_ok());
        }
    }
    assert_eq!(command(&p), command(&base));
    assert_eq!(environment(&p), environment(&base));
    p.insert("heat_haze".into(), "on".into());
    assert!(import(&export(&p)).is_err());
    assert!(import("[]").is_err());
    assert!(import("{").is_err());
}

#[test]
fn max_fps_is_optional() {
    let p = preset(3);
    for (k, v) in [
        ("console", "series-s"),
        ("upscaler", "dlss"),
        ("upscaler_mode", "performance"),
        ("dlss_preset", "K"),
        ("frame_generation", "2x"),
        ("reflex", "boost"),
        ("texture_detail", "1 level down"),
        ("vrs_mode", "default"),
        ("draw_scale", "80%"),
        ("crowd_density", "65%"),
        ("traffic_density", "65%"),
        ("rt_preset", "off"),
        ("motion_blur", "off"),
        ("stream_budget", "2000"),
        ("M6_KEPT_MIPS_MB", "240"),
    ] {
        assert_eq!(p[k], v);
    }
    assert_eq!(preset(0)["texture_detail"], "full");
    assert_eq!(preset(0)["anisotropic_filtering"], "default");
    assert_eq!(preset(0)["stream_budget"], "2400");
    assert_eq!(preset(1)["upscaler_mode"], "balanced");
    assert_eq!(preset(1)["anisotropic_filtering"], "8");
    assert_eq!(preset(1)["crowd_density"], "80%");
    assert_eq!(preset(1)["motion_blur"], "off");
    assert_eq!(preset(2)["upscaler_mode"], "quality");
    assert_eq!(preset(2)["anisotropic_filtering"], "16");
    assert_eq!(preset(2)["draw_scale"], "125%");
    assert_eq!(preset(2)["rt_preset"], "crisp");
    assert_eq!(preset(2)["stream_budget"], "3200");
    assert_eq!(preset(2)["M6_KEPT_MIPS_MB"], "480");
    assert!(!command(&p).contains("--card-budget"));
    assert!(environment(&p).contains("M6_CARD_TIMES=0"));
}
