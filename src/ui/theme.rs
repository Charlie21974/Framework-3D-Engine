//! Editor look and feel: one charcoal palette, one restrained accent, a small type scale
//! and a 4-point spacing grid. Every editor panel reads its colors and sizes from here.

use eframe::egui::{
    self, Color32, CornerRadius, FontFamily, FontId, Margin, Stroke, TextStyle, Visuals, vec2,
};

// Surfaces, darkest to lightest.
/// Window chrome: menu bar, status bar, gaps between docked panels.
pub const CHROME: Color32 = Color32::from_rgb(19, 20, 23);
/// Panel bodies.
pub const PANEL: Color32 = Color32::from_rgb(26, 27, 31);
/// Inputs, cards and inactive buttons.
pub const FIELD: Color32 = Color32::from_rgb(34, 36, 41);
pub const HOVER: Color32 = Color32::from_rgb(43, 45, 51);
/// Selected rows and pressed buttons.
pub const SELECTED: Color32 = Color32::from_rgb(38, 52, 70);

// Lines.
pub const LINE: Color32 = Color32::from_rgb(45, 47, 53);
pub const LINE_STRONG: Color32 = Color32::from_rgb(62, 65, 73);

// Text.
pub const TEXT: Color32 = Color32::from_rgb(221, 222, 226);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(156, 159, 168);
pub const TEXT_FAINT: Color32 = Color32::from_rgb(108, 111, 120);

/// The one accent: a desaturated steel blue for selection, focus and live values.
pub const ACCENT: Color32 = Color32::from_rgb(126, 172, 224);

// Status colors, kept muted so they read as information rather than decoration.
pub const WARNING: Color32 = Color32::from_rgb(214, 172, 96);
pub const ERROR: Color32 = Color32::from_rgb(238, 130, 118);

// Type scale, in points.
pub const SIZE_TITLE: f32 = 13.5;
pub const SIZE_BODY: f32 = 12.5;
pub const SIZE_SMALL: f32 = 11.5;
pub const SIZE_MONO: f32 = 11.5;

// Spacing grid, in points.
pub const SPACE_XS: f32 = 4.0;
pub const SPACE_S: f32 = 8.0;
pub const SPACE_M: f32 = 12.0;
pub const SPACE_L: f32 = 16.0;

pub const ROW_HEIGHT: f32 = 24.0;
pub const RADIUS: u8 = 4;

pub fn body() -> FontId {
    FontId::proportional(SIZE_BODY)
}

pub fn small() -> FontId {
    FontId::proportional(SIZE_SMALL)
}

pub fn mono() -> FontId {
    FontId::monospace(SIZE_MONO)
}

/// Install the editor style on the context.
pub fn apply(ctx: &egui::Context) {
    ctx.set_style(style());
}

pub fn style() -> egui::Style {
    let mut style = egui::Style {
        visuals: Visuals::dark(),
        ..Default::default()
    };
    style.text_styles = [
        (
            TextStyle::Heading,
            FontId::new(15.0, FontFamily::Proportional),
        ),
        (TextStyle::Body, body()),
        (TextStyle::Button, body()),
        (
            TextStyle::Small,
            FontId::new(10.5, FontFamily::Proportional),
        ),
        (TextStyle::Monospace, mono()),
    ]
    .into();

    let visuals = &mut style.visuals;
    visuals.panel_fill = PANEL;
    visuals.window_fill = PANEL;
    visuals.window_stroke = Stroke::new(1.0_f32, LINE_STRONG);
    visuals.window_corner_radius = CornerRadius::same(6);
    visuals.menu_corner_radius = CornerRadius::same(5);
    visuals.extreme_bg_color = CHROME;
    visuals.faint_bg_color = FIELD;
    visuals.code_bg_color = FIELD;
    visuals.text_edit_bg_color = Some(FIELD);
    visuals.weak_text_color = Some(TEXT_MUTED);
    visuals.override_text_color = Some(TEXT);
    visuals.hyperlink_color = ACCENT;
    visuals.warn_fg_color = WARNING;
    visuals.error_fg_color = ERROR;
    visuals.slider_trailing_fill = true;
    visuals.striped = false;
    visuals.selection.bg_fill = SELECTED;
    visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT);

    let radius = CornerRadius::same(RADIUS);
    let widgets = &mut visuals.widgets;
    widgets.noninteractive.bg_fill = PANEL;
    widgets.noninteractive.weak_bg_fill = PANEL;
    widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, LINE);
    widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_MUTED);
    widgets.noninteractive.corner_radius = radius;
    for (state, fill, stroke) in [
        (&mut widgets.inactive, FIELD, LINE),
        (&mut widgets.hovered, HOVER, LINE_STRONG),
        (&mut widgets.active, SELECTED, ACCENT),
        (&mut widgets.open, FIELD, LINE_STRONG),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.bg_stroke = Stroke::new(1.0_f32, stroke);
        state.corner_radius = radius;
        state.expansion = 0.0;
    }
    widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT);
    widgets.hovered.fg_stroke = Stroke::new(1.0_f32, TEXT);
    widgets.active.fg_stroke = Stroke::new(1.0_f32, TEXT);
    widgets.open.fg_stroke = Stroke::new(1.0_f32, TEXT);

    let spacing = &mut style.spacing;
    spacing.item_spacing = vec2(SPACE_S, 6.0);
    spacing.button_padding = vec2(SPACE_S, 3.0);
    spacing.interact_size = vec2(36.0, 22.0);
    spacing.slider_width = 110.0;
    spacing.menu_margin = Margin::same(6);
    spacing.window_margin = Margin::same(10);
    spacing.indent = 14.0;
    spacing.combo_width = 120.0;
    style
}

/// Docking style that matches the editor palette.
pub fn dock_style(style: &egui::Style) -> egui_dock::Style {
    let mut dock = egui_dock::Style::from_egui(style);
    dock.dock_area_padding = Some(Margin::ZERO);
    dock.main_surface_border_stroke = Stroke::NONE;
    dock.main_surface_border_rounding = CornerRadius::ZERO;

    dock.separator.width = 3.0;
    dock.separator.extra_interact_width = 3.0;
    dock.separator.color_idle = CHROME;
    dock.separator.color_hovered = LINE_STRONG;
    dock.separator.color_dragged = ACCENT;

    dock.tab_bar.bg_fill = CHROME;
    dock.tab_bar.height = 28.0;
    dock.tab_bar.hline_color = PANEL;
    dock.tab_bar.corner_radius = CornerRadius::ZERO;
    dock.tab_bar.fill_tab_bar = false;

    let tab = |bg_fill, text_color, outline_color| egui_dock::TabInteractionStyle {
        outline_color,
        corner_radius: CornerRadius {
            nw: 4,
            ne: 4,
            sw: 0,
            se: 0,
        },
        bg_fill,
        text_color,
    };
    dock.tab.active = tab(PANEL, TEXT, PANEL);
    dock.tab.focused = tab(PANEL, TEXT, PANEL);
    dock.tab.hovered = tab(HOVER, TEXT, HOVER);
    dock.tab.inactive = tab(CHROME, TEXT_MUTED, CHROME);
    dock.tab.active_with_kb_focus = tab(PANEL, TEXT, ACCENT);
    dock.tab.focused_with_kb_focus = tab(PANEL, TEXT, ACCENT);
    dock.tab.inactive_with_kb_focus = tab(CHROME, TEXT_MUTED, ACCENT);
    dock.tab.hline_below_active_tab_name = true;
    dock.tab.minimum_width = Some(72.0);
    dock.tab.tab_body.bg_fill = PANEL;
    dock.tab.tab_body.stroke = Stroke::NONE;
    dock.tab.tab_body.corner_radius = CornerRadius::ZERO;
    dock.tab.tab_body.inner_margin = Margin::symmetric(10, 8);

    dock.buttons.close_tab_color = TEXT_FAINT;
    dock.buttons.close_tab_active_color = TEXT;
    dock.buttons.close_tab_bg_fill = HOVER;

    dock.overlay.selection_color = ACCENT.gamma_multiply(0.35);
    dock.overlay.button_color = FIELD;
    dock.overlay.button_border_stroke = Stroke::new(1.0_f32, LINE_STRONG);
    dock.overlay.hovered_leaf_highlight.color = ACCENT.gamma_multiply(0.08);
    dock.overlay.hovered_leaf_highlight.stroke = Stroke::new(1.0_f32, ACCENT.gamma_multiply(0.6));
    dock
}

/// WCAG relative-luminance contrast ratio between two opaque colors.
#[cfg(test)]
pub fn contrast(a: Color32, b: Color32) -> f32 {
    fn luminance(color: Color32) -> f32 {
        let channel = |value: u8| {
            let c = f32::from(value) / 255.0;
            if c <= 0.039_28 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * channel(color.r()) + 0.7152 * channel(color.g()) + 0.0722 * channel(color.b())
    }
    let (la, lb) = (luminance(a), luminance(b));
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_tokens_meet_contrast_targets_on_every_surface() {
        for surface in [CHROME, PANEL, FIELD, HOVER, SELECTED] {
            assert!(contrast(TEXT, surface) >= 7.0, "body text on {surface:?}");
            assert!(
                contrast(TEXT_MUTED, surface) >= 4.5,
                "muted text on {surface:?}"
            );
            assert!(contrast(ACCENT, surface) >= 4.5, "accent on {surface:?}");
            assert!(contrast(ERROR, surface) >= 4.5, "error on {surface:?}");
            assert!(contrast(WARNING, surface) >= 4.5, "warning on {surface:?}");
        }
        // Faint text is only used for hints and disabled items.
        assert!(contrast(TEXT_FAINT, PANEL) >= 3.0);
    }

    #[test]
    fn the_accent_is_restrained() {
        // Saturation of the accent stays well below a neon value.
        let [r, g, b] = [ACCENT.r(), ACCENT.g(), ACCENT.b()].map(f32::from);
        let (max, min) = (r.max(g).max(b), r.min(g).min(b));
        assert!((max - min) / max < 0.5);
    }
}
