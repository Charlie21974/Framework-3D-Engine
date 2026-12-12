//! The Sky panel.

use eframe::egui::{self, Ui};

use super::{CloudQuality, SkyMode, SkySettings, hdri};

/// Edit sky settings. Returns true when anything changed.
pub fn sky_ui(ui: &mut Ui, settings: &mut SkySettings) -> bool {
    let before = settings.clone();
    ui.horizontal(|ui| {
        ui.label("Sky");
        ui.selectable_value(&mut settings.mode, SkyMode::Procedural, "Physical sky");
        ui.selectable_value(&mut settings.mode, SkyMode::Hdri, "HDRI");
    });
    match settings.mode {
        SkyMode::Procedural => procedural(ui, settings),
        SkyMode::Hdri => panorama(ui, settings),
    }
    ui.separator();
    ui.label(egui::RichText::new("Fog and exposure").strong());
    ui.add(
        egui::Slider::new(&mut settings.fog_density, 0.0..=0.1)
            .text("Fog density")
            .logarithmic(true)
            .smallest_positive(0.0005),
    );
    ui.add(egui::Slider::new(&mut settings.fog_falloff, 0.0..=1.0).text("Fog height falloff"));
    ui.add(
        egui::Slider::new(&mut settings.exposure, -4.0..=4.0)
            .text("Exposure")
            .suffix(" EV"),
    );
    *settings != before
}

fn procedural(ui: &mut Ui, settings: &mut SkySettings) {
    let time = &mut settings.time_of_day;
    ui.horizontal(|ui| {
        let label = if time.playing { "⏸ Pause" } else { "▶ Play" };
        if ui
            .button(label)
            .on_hover_text("Run the day/night cycle")
            .clicked()
        {
            time.playing = !time.playing;
        }
        let total = (time.hour * 60.0).round() as u32 % (24 * 60);
        ui.monospace(format!("{:02}:{:02}", total / 60, total % 60));
    });
    ui.add(
        egui::Slider::new(&mut time.hour, 0.0..=24.0)
            .text("Time of day")
            .suffix(" h")
            .step_by(1.0 / 60.0),
    );
    ui.add(
        egui::Slider::new(&mut time.speed, 0.0..=2.0)
            .text("Cycle speed")
            .suffix(" h/s"),
    );
    ui.add(egui::Slider::new(&mut time.day_of_year, 1..=365).text("Day of year"));
    ui.add(
        egui::Slider::new(&mut time.latitude, -89.0..=89.0)
            .text("Latitude")
            .suffix("°"),
    );
    ui.add(
        egui::Slider::new(&mut time.north, -180.0..=180.0)
            .text("North")
            .suffix("°"),
    );
    match time.sunrise_sunset() {
        Some((rise, set)) => ui.weak(format!(
            "Sunrise {} · Sunset {}",
            clock(rise),
            clock(set)
        )),
        None if time.declination() * time.latitude >= 0.0 => ui.weak("Midnight sun"),
        None => ui.weak("Polar night"),
    };
    ui.add(egui::Slider::new(&mut settings.haze, 0.0..=8.0).text("Haze"));
    ui.add(egui::Slider::new(&mut settings.night_sky, 0.0..=4.0).text("Stars"));

    ui.separator();
    let clouds = &mut settings.clouds;
    ui.checkbox(&mut clouds.enabled, egui::RichText::new("Volumetric clouds").strong());
    ui.add_enabled_ui(clouds.enabled, |ui| {
        ui.add(egui::Slider::new(&mut clouds.coverage, 0.0..=1.0).text("Coverage"));
        ui.add(egui::Slider::new(&mut clouds.density, 0.0..=3.0).text("Density"));
        ui.add(
            egui::Slider::new(&mut clouds.altitude, 300.0..=6000.0)
                .text("Altitude")
                .suffix(" m"),
        );
        ui.add(
            egui::Slider::new(&mut clouds.thickness, 300.0..=5000.0)
                .text("Thickness")
                .suffix(" m"),
        );
        ui.add(
            egui::Slider::new(&mut clouds.wind_direction, 0.0..=360.0)
                .text("Wind toward")
                .suffix("°"),
        );
        ui.add(
            egui::Slider::new(&mut clouds.wind_speed, 0.0..=60.0)
                .text("Wind speed")
                .suffix(" m/s"),
        );
        ui.checkbox(&mut clouds.shadows, "Cloud shadows");
        ui.horizontal(|ui| {
            ui.label("Quality");
            ui.selectable_value(&mut clouds.quality, CloudQuality::Performance, "Fast");
            ui.selectable_value(&mut clouds.quality, CloudQuality::Quality, "High");
        });
    });
}

fn panorama(ui: &mut Ui, settings: &mut SkySettings) {
    let catalog = hdri::catalog();
    let selected = settings.hdri.clone().unwrap_or_else(|| "None".into());
    egui::ComboBox::from_label("Panorama")
        .selected_text(selected)
        .show_ui(ui, |ui| {
            for entry in &catalog {
                ui.selectable_value(&mut settings.hdri, Some(entry.name.clone()), &entry.name);
            }
        });
    if catalog.is_empty() {
        ui.weak("No .hdr files found under assets/.");
    }
    ui.add(
        egui::Slider::new(&mut settings.hdri_rotation, -180.0..=180.0)
            .text("Rotation")
            .suffix("°"),
    );
    ui.add(egui::Slider::new(&mut settings.hdri_intensity, 0.0..=4.0).text("Intensity"));
    ui.add(egui::Slider::new(&mut settings.hdri_sun, 0.0..=4.0).text("Sun light"))
        .on_hover_text("Directional light from the panorama's brightest spot (0 turns it off)");
    ui.weak("Clouds and time of day come from the photo.");
}

fn clock(hours: f32) -> String {
    let minutes = (hours * 60.0).round() as u32 % (24 * 60);
    format!("{:02}:{:02}", minutes / 60, minutes % 60)
}
