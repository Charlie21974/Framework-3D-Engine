//! The Sky panel.

use eframe::egui::{self, Ui};

use super::{CloudQuality, SkySettings};

/// Edit sky settings. Returns true when anything changed.
pub fn sky_ui(ui: &mut Ui, settings: &mut SkySettings) -> bool {
    let before = *settings;
    ui.checkbox(&mut settings.enabled, "Physical sky");
    if !settings.enabled {
        ui.weak("Using scene lighting. Choose a panorama in the Atmosphere inspector.");
        return *settings != before;
    }
    procedural(ui, settings);
    ui.separator();
    ui.label(egui::RichText::new("Height fog").strong());
    ui.add(
        egui::Slider::new(&mut settings.fog_density, 0.0..=0.2)
            .text("Fog density")
            .logarithmic(true)
            .smallest_positive(0.0005),
    );
    ui.add(egui::Slider::new(&mut settings.fog_falloff, 0.0..=2.0).text("Fog height falloff"));

    *settings != before
}

fn procedural(ui: &mut Ui, settings: &mut SkySettings) {
    let time = &mut settings.time_of_day;
    ui.horizontal(|ui| {
        let label = if time.playing {
            "⏸ Pause"
        } else {
            "▶ Play"
        };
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
        egui::Slider::new(&mut time.speed, -24.0..=24.0)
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
        Some((rise, set)) => ui.weak(format!("Sunrise {} · Sunset {}", clock(rise), clock(set))),
        None if time.declination() * time.latitude >= 0.0 => ui.weak("Midnight sun"),
        None => ui.weak("Polar night"),
    };
    ui.add(egui::Slider::new(&mut settings.haze, 0.0..=10.0).text("Haze"));
    ui.add(egui::Slider::new(&mut settings.night_sky, 0.0..=10.0).text("Stars"));

    ui.separator();
    let clouds = &mut settings.clouds;
    ui.checkbox(
        &mut clouds.enabled,
        egui::RichText::new("Volumetric clouds").strong(),
    );
    ui.add_enabled_ui(clouds.enabled, |ui| {
        ui.add(egui::Slider::new(&mut clouds.coverage, 0.0..=1.0).text("Coverage"));
        ui.add(egui::Slider::new(&mut clouds.density, 0.0..=4.0).text("Density"));
        ui.add(
            egui::Slider::new(&mut clouds.altitude, 200.0..=8000.0)
                .text("Altitude")
                .suffix(" m"),
        );
        ui.add(
            egui::Slider::new(&mut clouds.thickness, 200.0..=6000.0)
                .text("Thickness")
                .suffix(" m"),
        );
        ui.add(
            egui::Slider::new(&mut clouds.wind_direction, 0.0..=360.0)
                .text("Wind toward")
                .suffix("°"),
        );
        ui.add(
            egui::Slider::new(&mut clouds.wind_speed, 0.0..=200.0)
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

fn clock(hours: f32) -> String {
    let minutes = (hours * 60.0).round() as u32 % (24 * 60);
    format!("{:02}:{:02}", minutes / 60, minutes % 60)
}
