//! Structural scene edits shared by the editor UI and the AI tool layer.

use std::{
    collections::{HashMap, HashSet},
    fmt,
};

use glam::{EulerRot, Mat4};

use crate::{
    geometry::MeshKind,
    scene::{Entity, Material, Scene, Transform},
};

#[derive(Clone, Debug, PartialEq)]
pub enum EditError {
    MissingEntity(u32),
    Cycle { entity: u32, parent: u32 },
    IdsExhausted,
    InvalidTransform,
}

impl fmt::Display for EditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingEntity(id) => write!(f, "Entity {id} does not exist"),
            Self::Cycle { entity, parent } => write!(
                f,
                "Entity {parent} is inside entity {entity}, so it cannot become its parent"
            ),
            Self::IdsExhausted => write!(f, "No more object IDs are available in this scene"),
            Self::InvalidTransform => write!(
                f,
                "Transforms need finite values and a scale above zero on every axis"
            ),
        }
    }
}

impl std::error::Error for EditError {}

/// Everything needed to add one object to a scene.
pub struct NewEntity {
    pub parent: Option<u32>,
    pub name: String,
    pub transform: Transform,
    pub mesh: Option<MeshKind>,
    pub material: Material,
}

impl Transform {
    pub fn is_valid(&self) -> bool {
        self.position.is_finite()
            && self.rotation.is_finite()
            && self.scale.is_finite()
            && self.scale.min_element() > 0.0
    }

    /// Decompose an affine matrix into translation, XYZ Euler degrees and positive scale.
    /// Returns None for mirrored, degenerate or non-finite matrices.
    pub fn from_matrix(matrix: Mat4) -> Option<Self> {
        if !matrix.is_finite() || matrix.determinant() <= 1e-12 {
            return None;
        }
        let (scale, rotation, position) = matrix.to_scale_rotation_translation();
        let (x, y, z) = rotation.to_euler(EulerRot::XYZ);
        let transform = Self {
            position,
            rotation: glam::Vec3::new(x, y, z) * (180.0 / std::f32::consts::PI),
            scale,
        };
        transform.is_valid().then_some(transform)
    }
}

impl Scene {
    pub fn entity_mut(&mut self, id: u32) -> Option<&mut Entity> {
        let index = id
            .checked_sub(1)
            .map(|index| index as usize)
            .filter(|&index| self.entities.get(index).is_some_and(|e| e.id == id))
            .or_else(|| self.entities.iter().position(|entity| entity.id == id))?;
        self.entities.get_mut(index)
    }

    pub fn next_id(&self) -> Result<u32, EditError> {
        self.entities
            .iter()
            .map(|entity| entity.id)
            .max()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or(EditError::IdsExhausted)
    }

    /// The entity and all of its descendants, in scene order.
    pub fn subtree(&self, root: u32) -> Vec<u32> {
        if self.entity(root).is_none() {
            return Vec::new();
        }
        let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
        for entity in &self.entities {
            if let Some(parent) = entity.parent {
                children.entry(parent).or_default().push(entity.id);
            }
        }
        let mut members = HashSet::from([root]);
        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            for &child in children.get(&id).into_iter().flatten() {
                if members.insert(child) {
                    pending.push(child);
                }
            }
        }
        self.entities
            .iter()
            .map(|entity| entity.id)
            .filter(|id| members.contains(id))
            .collect()
    }

    pub fn add_entity(&mut self, new: NewEntity) -> Result<u32, EditError> {
        if let Some(parent) = new.parent
            && self.entity(parent).is_none()
        {
            return Err(EditError::MissingEntity(parent));
        }
        if !new.transform.is_valid() {
            return Err(EditError::InvalidTransform);
        }
        let id = self.next_id()?;
        self.entities.push(Entity {
            id,
            parent: new.parent,
            name: new.name,
            transform: new.transform,
            mesh: new.mesh,
            material: new.material,
            ..Default::default()
        });
        Ok(id)
    }

    /// Remove an entity and its descendants, returning them in scene order.
    pub fn remove_subtree(&mut self, id: u32) -> Result<Vec<Entity>, EditError> {
        let doomed: HashSet<u32> = self.subtree(id).into_iter().collect();
        if doomed.is_empty() {
            return Err(EditError::MissingEntity(id));
        }
        Ok(self
            .entities
            .extract_if(.., |entity| doomed.contains(&entity.id))
            .collect())
    }

    /// Copy an entity and its descendants next to the original. Returns the copy's root ID.
    pub fn duplicate_subtree(&mut self, id: u32) -> Result<u32, EditError> {
        let members = self.subtree(id);
        if members.is_empty() {
            return Err(EditError::MissingEntity(id));
        }
        let first = self.next_id()?;
        let count = u32::try_from(members.len()).map_err(|_| EditError::IdsExhausted)?;
        first
            .checked_add(count - 1)
            .ok_or(EditError::IdsExhausted)?;
        let mapping: HashMap<u32, u32> = members.iter().copied().zip(first..).collect();
        let copies: Vec<Entity> = self
            .entities
            .iter()
            .filter(|entity| mapping.contains_key(&entity.id))
            .map(|source| Entity {
                id: mapping[&source.id],
                parent: source
                    .parent
                    .map(|parent| mapping.get(&parent).copied().unwrap_or(parent)),
                name: if source.id == id {
                    copy_name(&source.name)
                } else {
                    source.name.clone()
                },
                ..source.clone()
            })
            .collect();
        let insert_at = self
            .entities
            .iter()
            .rposition(|entity| mapping.contains_key(&entity.id))
            .map_or(self.entities.len(), |index| index + 1);
        self.entities.splice(insert_at..insert_at, copies);
        Ok(mapping[&id])
    }

    /// Move an entity under a new parent (or to the root). With `keep_world`, its local
    /// transform is recomputed so it stays where it is in the world.
    pub fn reparent(
        &mut self,
        id: u32,
        parent: Option<u32>,
        keep_world: bool,
    ) -> Result<(), EditError> {
        if self.entity(id).is_none() {
            return Err(EditError::MissingEntity(id));
        }
        if let Some(parent) = parent {
            if self.entity(parent).is_none() {
                return Err(EditError::MissingEntity(parent));
            }
            if self.subtree(id).contains(&parent) {
                return Err(EditError::Cycle { entity: id, parent });
            }
        }
        let local = keep_world.then(|| {
            let parent_world = parent.map_or(Mat4::IDENTITY, |parent| self.world_matrix(parent));
            parent_world.inverse() * self.world_matrix(id)
        });
        let entity = self.entity_mut(id).ok_or(EditError::MissingEntity(id))?;
        entity.parent = parent;
        if let Some(transform) = local.and_then(Transform::from_matrix) {
            entity.transform = transform;
        }
        Ok(())
    }
}

/// "Rock" → "Rock (1)", "Rock (1)" → "Rock (2)".
fn copy_name(name: &str) -> String {
    let numbered = name
        .strip_suffix(')')
        .and_then(|rest| rest.rsplit_once(" ("))
        .and_then(|(stem, number)| Some((stem, number.parse::<u32>().ok()?)));
    match numbered {
        Some((stem, number)) => format!("{stem} ({})", number.saturating_add(1)),
        None => format!("{name} (1)"),
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;

    fn object(parent: Option<u32>, name: &str, position: [f32; 3]) -> NewEntity {
        NewEntity {
            parent,
            name: name.into(),
            transform: Transform {
                position: position.into(),
                ..Transform::default()
            },
            mesh: Some(MeshKind::Cube),
            material: Material::default(),
        }
    }

    #[test]
    fn adds_validates_and_removes_whole_subtrees() {
        let mut scene = Scene::empty();
        let root = scene.add_entity(object(None, "Root", [0.0; 3])).unwrap();
        let child = scene
            .add_entity(object(Some(root), "Child", [1.0, 0.0, 0.0]))
            .unwrap();
        let grandchild = scene
            .add_entity(object(Some(child), "Leaf", [0.0, 1.0, 0.0]))
            .unwrap();
        let other = scene.add_entity(object(None, "Other", [5.0; 3])).unwrap();
        assert_eq!(
            scene.add_entity(object(Some(99), "Orphan", [0.0; 3])),
            Err(EditError::MissingEntity(99))
        );
        let mut bad = object(None, "Flat", [0.0; 3]);
        bad.transform.scale.y = 0.0;
        assert_eq!(scene.add_entity(bad), Err(EditError::InvalidTransform));

        assert_eq!(scene.subtree(root), [root, child, grandchild]);
        let removed = scene.remove_subtree(child).unwrap();
        assert_eq!(removed.len(), 2);
        assert_eq!(
            scene.entities.iter().map(|e| e.id).collect::<Vec<_>>(),
            [root, other]
        );
        assert_eq!(
            scene.remove_subtree(child),
            Err(EditError::MissingEntity(child))
        );
        // IDs are never reused while higher IDs exist.
        assert_eq!(scene.next_id(), Ok(other + 1));
    }

    #[test]
    fn duplicates_keep_structure_with_fresh_ids() {
        let mut scene = Scene::demo();
        let count = scene.entities.len();
        let grove = scene
            .entities
            .iter()
            .find(|entity| entity.name == "Pine Grove")
            .unwrap()
            .id;
        let original = scene.subtree(grove);
        let copy = scene.duplicate_subtree(grove).unwrap();
        let copied = scene.subtree(copy);
        assert_eq!(copied.len(), original.len());
        assert_eq!(scene.entities.len(), count + original.len());
        assert_eq!(scene.entity(copy).unwrap().name, "Pine Grove (1)");
        assert!(copied.iter().all(|id| !original.contains(id)));
        let ids: HashSet<u32> = scene.entities.iter().map(|e| e.id).collect();
        assert_eq!(ids.len(), scene.entities.len());
        for &id in &copied[1..] {
            let parent = scene.entity(id).unwrap().parent.unwrap();
            assert!(copied.contains(&parent));
        }
        assert_eq!(copy_name("Pine Grove (1)"), "Pine Grove (2)");
        assert_eq!(copy_name("Rock (x)"), "Rock (x) (1)");
    }

    #[test]
    fn reparenting_keeps_world_placement_and_rejects_cycles() {
        let mut scene = Scene::empty();
        let a = scene
            .add_entity(object(None, "A", [2.0, 0.0, 0.0]))
            .unwrap();
        scene.entity_mut(a).unwrap().transform.rotation.y = 90.0;
        scene.entity_mut(a).unwrap().transform.scale = Vec3::splat(2.0);
        let b = scene
            .add_entity(object(None, "B", [1.0, 2.0, 3.0]))
            .unwrap();
        let before = scene.world_matrix(b).transform_point3(Vec3::ZERO);
        scene.reparent(b, Some(a), true).unwrap();
        let after = scene.world_matrix(b).transform_point3(Vec3::ZERO);
        assert!(before.abs_diff_eq(after, 1e-4));
        assert_eq!(scene.entity(b).unwrap().parent, Some(a));
        assert_eq!(
            scene.reparent(a, Some(b), true),
            Err(EditError::Cycle {
                entity: a,
                parent: b
            })
        );
        scene.reparent(b, None, true).unwrap();
        let back = scene.world_matrix(b).transform_point3(Vec3::ZERO);
        assert!(before.abs_diff_eq(back, 1e-4));
    }
}
