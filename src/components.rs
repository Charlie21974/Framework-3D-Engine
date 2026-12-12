//! Entity components. Each entity keeps its components as a map from a registered key
//! (for example "rigidbody") to JSON data. Systems convert the data to typed structs with
//! [`Entity::component`]. Unknown keys are preserved, so scenes survive engine versions
//! and the AI tool layer can read and write any component generically.

use std::collections::BTreeMap;

use eframe::egui::Ui;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;

use crate::scene::Entity;

pub type Components = BTreeMap<String, Value>;

/// Describes one component type to the editor, the validator and AI tools.
pub struct ComponentInfo {
    pub key: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    /// The data a newly added component starts with.
    pub default: fn() -> Value,
    /// Reject data the owning system cannot use.
    pub validate: fn(&Value) -> Result<(), String>,
    /// Inspector UI. Returns true when the data changed.
    pub inspector: Option<fn(&mut Ui, &mut Value) -> bool>,
}

/// Component types grouped by the subsystem that owns them. A subsystem exports a
/// `pub const COMPONENTS: &[ComponentInfo]` from its own module and adds one line here.
static GROUPS: &[&[ComponentInfo]] = &[
    crate::behaviours::COMPONENTS,
    crate::animation::system::COMPONENTS,
    crate::physics::COMPONENTS,
    crate::material_graph::component::COMPONENTS,
    crate::audio::COMPONENTS,
    crate::scripting::COMPONENTS,
];

/// Every component type the engine knows.
pub fn registry() -> impl Iterator<Item = &'static ComponentInfo> {
    GROUPS.iter().flat_map(|group| group.iter())
}

pub fn info(key: &str) -> Option<&'static ComponentInfo> {
    registry().find(|info| info.key == key)
}

/// Validate every registered component on an entity. Unknown keys are left alone.
pub fn validate(entity: &Entity) -> Result<(), String> {
    for (key, value) in &entity.components {
        if let Some(info) = info(key) {
            (info.validate)(value)
                .map_err(|error| format!("{} on entity {}: {error}", info.label, entity.id))?;
        }
    }
    Ok(())
}

impl Entity {
    /// Typed component data, or None if the entity doesn't have the component.
    pub fn component<T: DeserializeOwned>(&self, key: &str) -> Option<Result<T, String>> {
        self.components
            .get(key)
            .map(|value| T::deserialize(value).map_err(|error| error.to_string()))
    }

    #[allow(
        dead_code,
        reason = "for systems that write state back to components, such as scripting"
    )]
    pub fn set_component<T: Serialize>(&mut self, key: &str, data: &T) -> Result<(), String> {
        let value = serde_json::to_value(data).map_err(|error| error.to_string())?;
        self.components.insert(key.to_owned(), value);
        Ok(())
    }

    pub fn has_component(&self, key: &str) -> bool {
        self.components.contains_key(key)
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;
    use crate::scene::Scene;

    #[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
    #[serde(default)]
    struct Spin {
        speed: f32,
        axis: [f32; 3],
    }

    #[test]
    fn typed_access_round_trips_and_keeps_unknown_components() {
        let mut scene = Scene::demo();
        let entity = &mut scene.entities[0];
        assert!(entity.component::<Spin>("spin").is_none());
        let spin = Spin {
            speed: 2.5,
            axis: [0.0, 1.0, 0.0],
        };
        entity.set_component("spin", &spin).unwrap();
        entity
            .components
            .insert("future_feature".into(), serde_json::json!({"x": 1}));
        assert_eq!(entity.component::<Spin>("spin").unwrap().unwrap(), spin);
        assert!(validate(entity).is_ok());

        let json = serde_json::to_string(&scene).unwrap();
        let loaded: Scene = serde_json::from_str(&json).unwrap();
        assert_eq!(loaded.entities[0].components.len(), 2);
        // Entities without components don't write an empty map.
        assert!(
            !serde_json::to_string(&loaded.entities[1])
                .unwrap()
                .contains("components")
        );
    }

    #[test]
    fn registered_components_have_unique_keys_and_valid_defaults() {
        let mut keys = std::collections::HashSet::new();
        for info in registry() {
            assert!(keys.insert(info.key), "{} is registered twice", info.key);
            assert!(!info.label.is_empty() && !info.description.is_empty());
            (info.validate)(&(info.default)())
                .unwrap_or_else(|error| panic!("default {} is invalid: {error}", info.key));
        }
        assert!(info("rotator").is_some());
    }
}
