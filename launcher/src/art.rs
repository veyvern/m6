use eframe::egui::*;

pub const BG: Color32 = rgb(0x141419);
pub const RAIL: Color32 = rgb(0x101014);
pub const FG: Color32 = rgb(0xf3f3f6);
pub const MUTED: Color32 = rgb(0xa3a4b1);
pub const ACCENT: Color32 = rgb(0xff817e);
pub const INK: Color32 = rgb(0x190e12);
pub const PANEL: Color32 = rgb(0x202026);
pub const LINE: Color32 = rgb(0x303037);
pub const TRANSITION_SECS: f64 = 0.21;
pub const SLIDE_PX: f32 = 10.0;

/// Cubic ease-out clamped strictly to `[0.0, 1.0]`.
pub fn ease_out_cubic(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    1.0 - (1.0 - x).powi(3)
}

/// Smooth cubic ease-in-out clamped strictly to `[0.0, 1.0]` for progress sweeps and motion.
pub fn ease_in_out_cubic(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    if x < 0.5 {
        4.0 * x * x * x
    } else {
        1.0 - (-2.0 * x + 2.0).powi(3) / 2.0
    }
}

/// Linearly interpolates RGBA channels between two colors.
pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let k = t.clamp(0.0, 1.0);
    let mix = |u: u8, v: u8| -> u8 {
        (f32::from(u) + (f32::from(v) - f32::from(u)) * k)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    Color32::from_rgba_unmultiplied(
        mix(a.r(), b.r()),
        mix(a.g(), b.g()),
        mix(a.b(), b.b()),
        mix(a.a(), b.a()),
    )
}

/// Smooth frame-rate-independent exponential glide honoring reduced-motion and zero-idle-CPU.
/// Reaches ~99% of `target` in `secs`, clamps `dt` against frame hiccups, and snaps cleanly at `eps`.
pub fn anim_f32(ui: &Ui, id: Id, target: f32, secs: f32) -> f32 {
    if ui.style().animation_time <= 0.0 || ui.input(|i| i.time) <= 0.0 || secs <= 0.0 {
        ui.ctx().data_mut(|d| d.insert_temp(id, target));
        return target;
    }
    let current = ui.ctx().data(|d| d.get_temp::<f32>(id)).unwrap_or(target);
    let diff = target - current;
    let eps = (target.abs().max(1.0) * 0.0015).clamp(0.002, 0.25);
    if diff.abs() <= eps {
        ui.ctx().data_mut(|d| d.insert_temp(id, target));
        return target;
    }
    let dt = ui.input(|i| i.unstable_dt).clamp(1.0 / 240.0, 1.0 / 30.0);
    let alpha = 1.0 - (-dt * (4.605 / secs)).exp();
    let next = current + diff * alpha;
    ui.ctx().data_mut(|d| d.insert_temp(id, next));
    ui.ctx().request_repaint();
    next
}

/// Smooth exponential boolean animation honoring reduced-motion and zero-idle-CPU.
pub fn anim_bool(ui: &Ui, id: Id, on: bool, secs: f32) -> f32 {
    anim_f32(ui, id, if on { 1.0 } else { 0.0 }, secs).clamp(0.0, 1.0)
}

/// Shared smoothly gliding pill toggle switch used across Display, Graphics, Controls, and Mods.
pub fn draw_toggle_switch(ui: &Ui, p: &Painter, id: Id, track: Rect, on: bool, hovered: bool) {
    let on_t = anim_bool(ui, id.with("on"), on, 0.18);
    let hov_t = anim_bool(ui, id.with("hov"), hovered, 0.14);
    let off_fill = lerp_color(rgb(0x23232c), rgb(0x2d2d39), hov_t);
    let on_fill = lerp_color(ACCENT, rgb(0xff9693), hov_t);
    let fill = lerp_color(off_fill, on_fill, on_t);
    let radius = track.height() * 0.5;
    p.rect_filled(track, radius, fill);
    if on_t < 0.99 {
        let stroke_col = lerp_color(
            lerp_color(rgb(0x707080), rgb(0x8c8c9e), hov_t),
            Color32::TRANSPARENT,
            on_t,
        );
        p.rect_stroke(track, radius, Stroke::new(1.0_f32, stroke_col), StrokeKind::Inside);
    }
    let knob_x = (track.left() + 11.0) + (track.width() - 22.0) * on_t;
    let knob_col = lerp_color(FG, INK, on_t);
    p.circle_filled(pos2(knob_x, track.center().y), 8.0, knob_col);
}

/// Vertical entry slide offset in pixels (8 px -> 0 px as `eased` reaches `1.0`).
pub fn slide_offset_px(eased: f32) -> f32 {
    SLIDE_PX * (1.0 - eased.clamp(0.0, 1.0))
}

/// Checks Windows `SPI_GETCLIENTAREAANIMATION` so animations honor reduced-motion settings.
#[cfg(windows)]
pub fn reduced_motion_enabled() -> bool {
    use windows::Win32::UI::WindowsAndMessaging::{
        SystemParametersInfoW, SPI_GETCLIENTAREAANIMATION, SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS,
    };
    let mut enabled: i32 = 1;
    let ok = unsafe {
        SystemParametersInfoW(
            SPI_GETCLIENTAREAANIMATION,
            0,
            Some((&raw mut enabled).cast()),
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
        )
    }
    .is_ok();
    ok && enabled == 0
}

#[cfg(not(windows))]
pub fn reduced_motion_enabled() -> bool {
    false
}

/// Zero-idle-CPU transition timer: anchors on first rendered frame so frame 1 always starts at 0.0,
/// requests repaint only during `TRANSITION_SECS`, then settles cleanly to `1.0` (`active = false`).
#[derive(Clone, Copy, Debug)]
pub struct Transition {
    start_time: Option<f64>,
    pending: bool,
    instant: bool,
}

impl Transition {
    pub const fn instant() -> Self {
        Self {
            start_time: None,
            pending: false,
            instant: true,
        }
    }

    pub fn live(reduced_motion: bool) -> Self {
        Self {
            start_time: None,
            pending: false,
            instant: reduced_motion,
        }
    }

    pub fn trigger(&mut self, _now: f64) {
        if !self.instant {
            self.start_time = None;
            self.pending = true;
        }
    }

    /// Returns `(eased_progress_0_to_1, still_animating)`.
    pub fn sample(&mut self, now: f64) -> (f32, bool) {
        if self.instant {
            self.start_time = None;
            self.pending = false;
            return (1.0, false);
        }
        if self.pending {
            self.pending = false;
            self.start_time = Some(now);
            return (0.0, true);
        }
        let Some(start) = self.start_time else {
            return (1.0, false);
        };
        let elapsed = (now - start).max(0.0);
        if elapsed >= TRANSITION_SECS {
            self.start_time = None;
            return (1.0, false);
        }
        let linear = (elapsed / TRANSITION_SECS) as f32;
        (ease_out_cubic(linear), true)
    }
}

pub const fn rgb(x: u32) -> Color32 {
    Color32::from_rgb((x >> 16) as u8, (x >> 8) as u8, x as u8)
}
pub fn rect(x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::from_min_size(pos2(x, y), vec2(w, h))
}
pub fn bold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("semibold".into()))
}

pub fn setup(ctx: &Context) {
    let mut fonts = FontDefinitions::default();
    for (name, bytes, family) in [
        (
            "Inter",
            include_bytes!("../fonts/InterVariable.ttf").as_slice(),
            FontFamily::Proportional,
        ),
        (
            "Inter SemiBold",
            include_bytes!("../fonts/Inter-SemiBold.ttf").as_slice(),
            bold(16.).family,
        ),
    ] {
        fonts
            .font_data
            .insert(name.into(), FontData::from_static(bytes).into());
        fonts
            .families
            .entry(family)
            .or_default()
            .insert(0, name.into());
    }
    ctx.set_fonts(fonts);
    let mut style = Style::default();
    let v = &mut style.visuals;
    v.override_text_color = Some(FG);
    v.panel_fill = BG;
    v.window_fill = PANEL;
    v.window_stroke = Stroke::new(1.0_f32, rgb(0x2b2b34));
    v.extreme_bg_color = BG;
    v.faint_bg_color = rgb(0x18181f);
    v.selection.bg_fill = rgb(0x36262a);
    v.selection.stroke = Stroke::new(1.0_f32, rgb(0xb76162));
    v.widgets.noninteractive.bg_fill = PANEL;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, rgb(0x2b2b34));
    v.widgets.inactive.weak_bg_fill = rgb(0x25252f);
    v.widgets.inactive.bg_fill = rgb(0x25252f);
    v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, rgb(0x32323e));
    v.widgets.inactive.corner_radius = CornerRadius::same(7);
    v.widgets.hovered.weak_bg_fill = rgb(0x31313d);
    v.widgets.hovered.bg_fill = rgb(0x31313d);
    v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    v.widgets.hovered.corner_radius = CornerRadius::same(7);
    v.widgets.active.bg_fill = rgb(0x3b262a);
    v.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    v.widgets.active.corner_radius = CornerRadius::same(7);
    style.animation_time = if reduced_motion_enabled() { 0.0 } else { 0.18 };
    style.spacing.interact_size.y = 32.;
    style.spacing.button_padding = vec2(12., 6.);
    style
        .text_styles
        .insert(TextStyle::Button, FontId::proportional(13.5));
    style
        .text_styles
        .insert(TextStyle::Body, FontId::proportional(13.5));
    ctx.set_style(style);
}

/// Centered primary modal button with crisp disabled styling (avoids dull dimmed coral).
pub fn primary_button(ui: &mut Ui, size: [f32; 2], text: &str, enabled: bool) -> Response {
    let btn = if enabled {
        Button::new(RichText::new(text).font(bold(14.)).color(INK))
            .fill(ACCENT)
            .stroke(Stroke::NONE)
            .corner_radius(8)
    } else {
        Button::new(RichText::new(text).font(bold(14.)).color(MUTED))
            .fill(rgb(0x282832))
            .stroke(Stroke::new(1.0_f32, rgb(0x363642)))
            .corner_radius(8)
    };
    ui.add_enabled_ui(enabled, |ui| ui.add_sized(size, btn)).inner
}

/// Dark `#141419` rounded inset frame for SHA-256 hashes, paths, commands, and log tails.
pub fn inset_box(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui)) {
    Frame::NONE
        .fill(BG)
        .corner_radius(8)
        .stroke(Stroke::new(1.0_f32, rgb(0x2b2b34)))
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add_contents(ui);
        });
}

/// Warm amber rounded notice box matching OpenPencil modal warnings.
pub fn amber_box(ui: &mut Ui, text: &str) {
    Frame::NONE
        .fill(rgb(0x28211b))
        .corner_radius(8)
        .stroke(Stroke::new(1.0_f32, rgb(0x55422c)))
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(text).size(12.5).color(rgb(0xf3bf76)));
        });
}

/// Edge-to-edge vertically aligned path `TextEdit` + `Browse…` button row (`34 px` tall).
pub fn path_browse_row(
    ui: &mut Ui,
    value: &mut String,
    hint: &str,
    can_browse: bool,
) -> (bool, bool) {
    let mut changed = false;
    let mut browse = false;
    let total_w = ui.available_width();
    let btn_w = 92.;
    let gap = 8.;
    let edit_w = (total_w - btn_w - gap).max(160.);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        changed = ui
            .add_sized(
                [edit_w, 34.],
                TextEdit::singleline(value)
                    .hint_text(hint)
                    .vertical_align(Align::Center)
                    .margin(Margin::symmetric(10, 7)),
            )
            .changed();
        if ui
            .add_sized([btn_w, 34.], Button::new("Browse…").corner_radius(7))
            .clicked()
            && can_browse
        {
            browse = true;
        }
    });
    (changed, browse)
}

/// Renders a unified dropdown trigger box with clipped label, smooth hover/open transitions, and animated chevron.
/// Returns `true` when the text exceeded the available trigger width and was clipped.
#[allow(clippy::too_many_arguments)]
pub fn draw_dropdown_trigger(
    ui: &Ui,
    p: &Painter,
    id: Id,
    r: Rect,
    text: &str,
    hovered: bool,
    open: bool,
    radius: u8,
) -> bool {
    let hov_t = anim_bool(ui, id.with("dd_hov"), hovered, 0.14);
    let open_t = anim_bool(ui, id.with("dd_open"), open, 0.18);
    let base_fill = lerp_color(PANEL, LINE, hov_t);
    let fill = lerp_color(base_fill, rgb(0x25252f), open_t);
    let base_border = lerp_color(rgb(0x2d2d37), rgb(0x4a4a5a), hov_t);
    let border = lerp_color(base_border, ACCENT, open_t);
    p.rect_filled(r, radius, fill);
    p.rect_stroke(r, radius, Stroke::new(1.0_f32, border), StrokeKind::Inside);

    let max_text_w = (r.width() - 38.).max(0.);
    let font = FontId::proportional(13.5);
    let galley = p.layout_no_wrap(text.to_owned(), font.clone(), FG);
    let truncated = galley.size().x > max_text_w;
    let clip = rect(r.left() + 8., r.top(), max_text_w + 4., r.height());
    p.with_clip_rect(clip).text(
        pos2(r.left() + 12., r.center().y),
        Align2::LEFT_CENTER,
        text,
        font,
        FG,
    );
    // Smoothly flip chevron from v (open_t = 0) to ^ (open_t = 1).
    let origin = pos2(r.right() - 26., r.center().y - 8.);
    let y_outer = 6.0 + 5.0 * open_t;
    let y_mid = 11.0 - 5.0 * open_t;
    let chevron_color = lerp_color(lerp_color(MUTED, FG, hov_t), ACCENT, open_t);
    p.add(Shape::line(
        vec![
            origin + vec2(3.0, y_outer),
            origin + vec2(8.0, y_mid),
            origin + vec2(13.0, y_outer),
        ],
        Stroke::new(1.6_f32, chevron_color),
    ));
    truncated
}

/// Computes a consistent full-row popup width that never shrinks below the trigger box.
pub fn dropdown_menu_width(
    ui: &Ui,
    anchor_width: f32,
    labels: impl IntoIterator<Item = impl AsRef<str>>,
) -> f32 {
    let mut max_w = (anchor_width - 12.).max(164.);
    ui.fonts(|fonts| {
        for item in labels {
            let w = fonts
                .layout_no_wrap(item.as_ref().to_owned(), bold(13.5), FG)
                .size()
                .x
                + 42.;
            if w > max_w {
                max_w = w;
            }
        }
    });
    max_w.min(340.)
}

/// Full-width dark-matte dropdown option row with readable active tint, smooth hover, and checkmark.
pub fn dropdown_item(ui: &mut Ui, width: f32, selected: bool, text: &str) -> Response {
    let (r, resp) = ui.allocate_exact_size(vec2(width, 30.), Sense::click());
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);
    resp.widget_info(|| WidgetInfo::selected(WidgetType::SelectableLabel, true, selected, text));
    let hov_t = anim_bool(ui, resp.id.with("hov"), resp.hovered(), 0.12);
    let p = ui.painter();
    if selected {
        p.rect_filled(r, 6, lerp_color(rgb(0x36262a), rgb(0x412c31), hov_t));
        p.rect_stroke(
            r,
            6,
            Stroke::new(1.0_f32, lerp_color(rgb(0xb76162), ACCENT, hov_t)),
            StrokeKind::Inside,
        );
    } else if hov_t > 0.01 {
        p.rect_filled(
            r,
            6,
            lerp_color(Color32::TRANSPARENT, rgb(0x2b2b36), hov_t),
        );
    }
    let right_pad = if selected { 28. } else { 12. };
    let clip = rect(
        r.left() + 6.,
        r.top(),
        (r.width() - right_pad - 4.).max(0.),
        r.height(),
    );
    let font = if selected {
        bold(13.5)
    } else {
        FontId::proportional(13.5)
    };
    let color = if selected { rgb(0xff928d) } else { FG };
    p.with_clip_rect(clip).text(
        pos2(r.left() + 10., r.center().y),
        Align2::LEFT_CENTER,
        text,
        font,
        color,
    );
    if selected {
        path(
            p,
            pos2(r.right() - 22., r.center().y - 7.),
            &[[2, 7], [5, 10], [12, 3]],
            ACCENT,
            1.7,
        );
    }
    resp
}

/// Full-width coral action row inside a dropdown menu (e.g. "Manage profiles / New preset…").
pub fn dropdown_action(ui: &mut Ui, width: f32, text: &str) -> Response {
    let (r, resp) = ui.allocate_exact_size(vec2(width, 30.), Sense::click());
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);
    resp.widget_info(|| WidgetInfo::labeled(WidgetType::Button, true, text));
    let hov_t = anim_bool(ui, resp.id.with("hov"), resp.hovered(), 0.12);
    let p = ui.painter();
    if hov_t > 0.01 {
        p.rect_filled(
            r,
            6,
            lerp_color(Color32::TRANSPARENT, rgb(0x2b2b36), hov_t),
        );
    }
    let clip = rect(r.left() + 6., r.top(), (r.width() - 12.).max(0.), r.height());
    p.with_clip_rect(clip).text(
        pos2(r.left() + 10., r.center().y),
        Align2::LEFT_CENTER,
        text,
        bold(13.5),
        lerp_color(rgb(0xff928d), ACCENT, hov_t),
    );
    resp
}

pub fn label(p: &Painter, x: f32, y: f32, size: f32, weight: bool, c: Color32, s: impl ToString) {
    let font = if weight {
        bold(size)
    } else {
        FontId::proportional(size)
    };
    p.text(pos2(x, y), Align2::LEFT_CENTER, s, font, c);
}

pub fn path(p: &Painter, xy: Pos2, points: &[[u8; 2]], c: Color32, w: f32) {
    let pts: Vec<_> = points
        .iter()
        .map(|[x, y]| xy + vec2(*x as f32, *y as f32))
        .collect();
    p.add(if w == 0. {
        Shape::convex_polygon(pts, c, Stroke::NONE)
    } else {
        Shape::line(pts, Stroke::new(w, c))
    });
}
pub fn logo_scaled(p: &Painter, xy: Pos2, scale: f32) {
    let draw_poly = |poly: &[[u8; 2]], color: Color32| {
        let pts: Vec<_> = poly
            .iter()
            .map(|[x, y]| xy + vec2(*x as f32 * scale, *y as f32 * scale))
            .collect();
        p.add(Shape::convex_polygon(pts, color, Stroke::NONE));
    };
    for poly in [
        &[[0, 31], [7, 1], [18, 1], [10, 31]][..],
        &[[7, 1], [18, 1], [21, 14], [17, 29]],
        &[[17, 29], [21, 14], [30, 1], [41, 1]],
        &[[24, 31], [31, 1], [41, 1], [34, 31]],
    ] {
        draw_poly(poly, FG);
    }
    for poly in [
        &[[41, 9], [42, 6], [48, 1], [76, 1], [74, 8], [52, 9]][..],
        &[[37, 26], [42, 6], [54, 6], [49, 26]],
        &[[46, 19], [49, 12], [68, 12], [73, 17], [72, 19]],
        &[[60, 26], [63, 17], [73, 17], [71, 26]],
        &[[37, 26], [38, 24], [71, 24], [71, 26], [65, 31], [42, 31]],
    ] {
        draw_poly(poly, ACCENT);
    }
}

pub fn logo(p: &Painter) {
    logo_scaled(p, pos2(30., 32.), 1.0);
}

pub fn icon(p: &Painter, i: usize, xy: Pos2, c: Color32) {
    let line = |points: &[[u8; 2]]| path(p, xy, points, c, 1.7);
    let ring = |x, y, r| {
        p.circle_stroke(xy + vec2(x, y), r, Stroke::new(1.7_f32, c));
    };
    let outline = |x, y, w, h| {
        p.rect_stroke(
            Rect::from_min_size(xy + vec2(x, y), vec2(w, h)),
            2,
            Stroke::new(1.7_f32, c),
            StrokeKind::Middle,
        );
    };
    match i {
        0 => line(&[
            [3, 10],
            [12, 3],
            [21, 10],
            [21, 21],
            [15, 21],
            [15, 14],
            [9, 14],
            [9, 21],
            [3, 21],
            [3, 10],
        ]),
        1 => {
            outline(2., 4., 20., 12.);
            line(&[[12, 16], [12, 20]]);
            line(&[[8, 20], [16, 20]])
        }
        2 => {
            line(&[[2, 7], [12, 2], [22, 7], [12, 12], [2, 7]]);
            for y in [12, 17] {
                line(&[[2, y], [12, y + 5], [22, y]])
            }
        }
        3 => {
            outline(3., 5., 18., 14.);
            line(&[[10, 5], [10, 19]]);
            line(&[[3, 10], [10, 10]])
        }
        4 => {
            outline(5., 5., 14., 14.);
            outline(9., 9., 6., 6.);
            for a in [9, 15] {
                for b in [2, 19] {
                    line(&[[a, b], [a, b + 3]]);
                    line(&[[b, a], [b + 3, a]])
                }
            }
        }
        5 => line(&[[2, 20], [2, 4], [9, 4], [12, 7], [22, 7], [22, 20], [2, 20]]),
        6 => {
            outline(6., 2., 20., 28.);
            ring(16., 12., 6.);
            line(&[[10, 26], [11, 26]])
        }
        7 => {
            outline(2., 7., 28., 17.);
            ring(10., 15.5, 4.5);
            ring(22., 15.5, 4.5);
            line(&[[9, 27], [23, 27]])
        }
        8 => {
            line(&[
                [6, 5],
                [17, 2],
                [26, 5],
                [26, 27],
                [15, 30],
                [6, 27],
                [6, 5],
                [15, 8],
                [26, 5],
            ]);
            line(&[[15, 8], [15, 30]]);
            line(&[[19, 12], [19, 20]])
        }
        9 => {
            line(&[[3, 4], [17, 4], [21, 8], [21, 20], [3, 20], [3, 4]]);
            line(&[[7, 4], [7, 10], [16, 10], [16, 4]]);
            line(&[[8, 20], [8, 14], [16, 14], [16, 20]])
        }
        11 => {
            line(&[
                [2, 17],
                [4, 8],
                [7, 5],
                [17, 5],
                [20, 8],
                [22, 17],
                [21, 19],
                [19, 19],
                [15, 15],
                [9, 15],
                [5, 19],
                [3, 19],
                [2, 17],
            ]);
            line(&[[6, 10], [10, 10]]);
            line(&[[8, 8], [8, 12]]);
            ring(15., 11., 0.5);
            ring(18., 9., 0.5)
        }
        12 => {
            line(&[
                [3, 7],
                [12, 2],
                [21, 7],
                [21, 17],
                [12, 22],
                [3, 17],
                [3, 7],
                [12, 12],
                [21, 7],
            ]);
            line(&[[12, 12], [12, 22]]);
            line(&[[8, 5], [16, 9]])
        }
        _ => {
            line(&[
                [3, 25],
                [2, 18],
                [6, 10],
                [12, 6],
                [20, 6],
                [26, 10],
                [30, 18],
                [29, 25],
                [3, 25],
            ]);
            line(&[[16, 21], [23, 12]]);
            ring(16., 21., 2.)
        }
    }
}

// Two connected cubic Béziers, with a reflected control point at the join.
pub fn signal(p: &Painter, r: Rect) {
    let p = p.with_clip_rect(r);
    for i in 0..54 {
        let t = i as f32 / 53.;
        let c = Color32::from_rgb(
            (90. + 164. * (t * 2.608).sin()) as u8,
            (39. + 108. * t.powf(1.3)) as u8,
            (64. + 74. * t) as u8,
        );
        let pt = |x, y| r.left_top() + vec2(r.width() - 579. + x, y);
        let a = pt(180. + 36. * t, 6. + 331. * t);
        let b = pt(315., 56. + 104. * t);
        for points in [
            [pt(0., 244. + 65. * t), pt(125., 217. - 91. * t), a, b],
            [
                b,
                b + (b - a),
                pt(470., -8. + 265. * t),
                pt(600., 46. - 95. * t),
            ],
        ] {
            p.add(epaint::CubicBezierShape::from_points_stroke(
                points,
                false,
                Color32::TRANSPARENT,
                Stroke::new(1.35_f32, c),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transition_easing_is_bounded_monotonic_and_settles_cleanly() {
        assert_eq!(ease_out_cubic(-0.5), 0.0);
        assert_eq!(ease_out_cubic(0.0), 0.0);
        assert_eq!(ease_out_cubic(1.0), 1.0);
        assert_eq!(ease_out_cubic(2.5), 1.0);

        let mut prev = 0.0f32;
        for step in 0..=20 {
            let t = step as f32 / 20.0;
            let v = ease_out_cubic(t);
            assert!((0.0..=1.0).contains(&v));
            assert!(v >= prev);
            prev = v;
        }
        assert_eq!(slide_offset_px(0.0), SLIDE_PX);
        assert_eq!(slide_offset_px(1.0), 0.0);

        // Live transition anchors on first frame (0.0), animates only during TRANSITION_SECS, then settles.
        let mut tr = Transition::live(false);
        assert_eq!(tr.sample(0.0), (1.0, false));
        tr.trigger(9.9);
        assert_eq!(tr.sample(10.0), (0.0, true));
        let (mid, active_mid) = tr.sample(10.0 + TRANSITION_SECS * 0.5);
        assert!(active_mid);
        assert!(mid > 0.5 && mid < 1.0);
        let (done, active_done) = tr.sample(10.0 + TRANSITION_SECS + 0.001);
        assert_eq!(done, 1.0);
        assert!(!active_done);
        // Subsequent idle polls stay settled (0% CPU idle).
        assert_eq!(tr.sample(20.0), (1.0, false));

        // Reduced-motion / instant mode settles immediately.
        let mut inst = Transition::instant();
        inst.trigger(5.0);
        assert_eq!(inst.sample(5.0), (1.0, false));

        // Ease-in-out cubic & color interpolation remain bounded and monotonic.
        assert_eq!(ease_in_out_cubic(0.0), 0.0);
        assert_eq!(ease_in_out_cubic(0.5), 0.5);
        assert_eq!(ease_in_out_cubic(1.0), 1.0);
        assert_eq!(lerp_color(BG, ACCENT, 0.0), BG);
        assert_eq!(lerp_color(BG, ACCENT, 1.0), ACCENT);
    }
}
