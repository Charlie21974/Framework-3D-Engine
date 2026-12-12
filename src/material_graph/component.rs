//! Project-relative graph assignment shared by the Inspector and renderer.
use std::path::{Component, Path, PathBuf};

use eframe::egui;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::components::ComponentInfo;

pub const KEY: &str = "graph_material";

#[derive(Default, Serialize, Deserialize, Debug, PartialEq)]
pub struct GraphMaterial {
    pub path: String,
}

pub static COMPONENTS: &[ComponentInfo] = &[ComponentInfo {
    key: KEY,
    label: "Graph material",
    description: "Override a mesh with a saved material graph such as materials/stone.fwmat. Leave the path empty to use its normal material.",
    default: || serde_json::json!({"path": ""}),
    validate: |value| {
        let data = GraphMaterial::deserialize(value).map_err(|e| e.to_string())?;
        if data.path.is_empty() || graph_name(&data.path).is_ok() {
            Ok(())
        } else {
            Err("Use a project path like materials/stone.fwmat without '..'".into())
        }
    },
    inspector: Some(inspector),
}];

fn relative(path: &str) -> bool {
    !path.is_empty()
        && !path.contains([':', '\\'])
        && Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

pub fn graph_name(path: &str) -> Result<&str, String> {
    let name = path
        .strip_prefix("materials/")
        .ok_or("Expected materials/name.fwmat")?;
    if !relative(name) {
        return Err("Invalid material path".into());
    }
    super::editor::check_relative(name)?;
    Ok(name)
}

pub fn materials_dir(root: &Path) -> Result<PathBuf, String> {
    let base = root.canonicalize().map_err(|e| e.to_string())?;
    let dir = base
        .join("materials")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !dir.starts_with(base) {
        return Err("materials folder outside project".into());
    }
    Ok(dir)
}
pub fn confined_texture(root: &Path, path: &str) -> Result<PathBuf, String> {
    if !relative(path) {
        return Err(format!("invalid project path {path:?}"));
    }
    let base = root.canonicalize().map_err(|e| e.to_string())?;
    let real = base
        .join(path)
        .canonicalize()
        .map_err(|e| format!("{path}: {e}"))?;
    if !real.starts_with(base) || !real.is_file() {
        return Err(format!("{path} is not a file inside the project"));
    }
    Ok(real)
}

pub fn set_project(ctx: &egui::Context, root: PathBuf) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::new(KEY), root));
}

fn inspector(ui: &mut egui::Ui, value: &mut Value) -> bool {
    let mut data = GraphMaterial::deserialize(&*value).unwrap_or_default();
    let mut changed = ui
        .add(egui::TextEdit::singleline(&mut data.path).hint_text("materials/stone.fwmat"))
        .changed();
    ui.menu_button("Pick from materials/", |ui| {
        let root = ui.data(|d| d.get_temp::<PathBuf>(egui::Id::new(KEY)))?;
        let files = materials_dir(&root)
            .map(|dir| super::editor::list_materials(&dir))
            .unwrap_or_default();
        if files.is_empty() {
            ui.label("No .fwmat files found");
        }
        egui::ScrollArea::vertical()
            .max_height(240.0)
            .show(ui, |ui| {
                for name in files {
                    let path = format!("materials/{name}");
                    if ui.selectable_label(data.path == path, &path).clicked() {
                        data.path = path;
                        changed = true;
                        ui.close();
                    }
                }
            });
        Some(())
    });
    if !data.path.is_empty() && graph_name(&data.path).is_err() {
        ui.colored_label(ui.visuals().warn_fg_color, "Use materials/name.fwmat");
    }
    if changed {
        *value = serde_json::json!(data);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        geometry::MeshKind,
        history::History,
        scene::{Entity, Scene},
        storage,
    };

    #[test]
    fn assignment_round_trips_through_serde_history_and_storage() {
        let data = GraphMaterial {
            path: "materials/stone.fwmat".into(),
        };
        let mut scene = Scene::empty();
        scene.entities.push(Entity {
            id: 1,
            name: "Sphere".into(),
            mesh: Some(MeshKind::Sphere),
            ..Default::default()
        });
        let mut history = History::default();
        history.record(
            "Assign graph",
            None,
            scene.clone(),
            std::time::Instant::now(),
        );
        scene.entities[0].set_component(KEY, &data).unwrap();
        assert_eq!(
            scene.entities[0].components[KEY],
            serde_json::json!({"path":"materials/stone.fwmat"})
        );
        history.undo(&mut scene).unwrap();
        assert!(!scene.entities[0].has_component(KEY));
        history.redo(&mut scene).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("graph.fw3d");
        storage::save(&file, &scene, &[]).unwrap();
        let (loaded, _) = storage::load(&file).unwrap();
        assert_eq!(
            loaded.entities[0]
                .component::<GraphMaterial>(KEY)
                .unwrap()
                .unwrap(),
            data
        );
    }

    #[test]
    fn paths_stay_under_materials() {
        for path in [
            "../bad.fwmat",
            "materials/../bad.fwmat",
            "materials/C:/bad.fwmat",
            "materials/bad.txt",
            "/materials/bad.fwmat",
            "materials//bad.fwmat",
        ] {
            assert!((COMPONENTS[0].validate)(&serde_json::json!({"path":path})).is_err());
        }
        assert!(graph_name("materials/wood/oak.fwmat").is_ok());
    }
}
