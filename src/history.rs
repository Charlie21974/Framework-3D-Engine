//! Snapshot-based undo and redo for scene edits made by the editor or AI tools.

use std::{
    hash::{DefaultHasher, Hash, Hasher},
    time::{Duration, Instant},
};

use crate::scene::Scene;

const LIMIT: usize = 256;
/// Edits with the same key inside this window merge into one step (drags, slider scrubs).
const COALESCE: Duration = Duration::from_millis(800);

struct Entry {
    label: String,
    scene: Scene,
}

#[derive(Default)]
pub struct History {
    undo: Vec<Entry>,
    redo: Vec<Entry>,
    last: Option<(u64, Instant)>,
}

/// A merge key for continuous edits of one kind on one target.
pub fn edit_key(kind: &str, target: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    kind.hash(&mut hasher);
    target.hash(&mut hasher);
    hasher.finish()
}

impl History {
    /// Record the scene state from before an edit.
    pub fn record(
        &mut self,
        label: impl Into<String>,
        key: Option<u64>,
        before: Scene,
        now: Instant,
    ) {
        let merges = key.zip(self.last).is_some_and(|(key, (last_key, time))| {
            key == last_key && now.saturating_duration_since(time) < COALESCE
        });
        self.last = key.map(|key| (key, now));
        if merges {
            return;
        }
        self.undo.push(Entry {
            label: label.into(),
            scene: before,
        });
        if self.undo.len() > LIMIT {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    pub fn undo(&mut self, scene: &mut Scene) -> Option<String> {
        Self::step(&mut self.undo, &mut self.redo, scene).inspect(|_| self.last = None)
    }

    pub fn redo(&mut self, scene: &mut Scene) -> Option<String> {
        Self::step(&mut self.redo, &mut self.undo, scene).inspect(|_| self.last = None)
    }

    fn step(from: &mut Vec<Entry>, to: &mut Vec<Entry>, scene: &mut Scene) -> Option<String> {
        let entry = from.pop()?;
        let current = std::mem::replace(scene, entry.scene);
        to.push(Entry {
            label: entry.label.clone(),
            scene: current,
        });
        Some(entry.label)
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn undo_label(&self) -> Option<&str> {
        self.undo.last().map(|entry| entry.label.as_str())
    }

    pub fn redo_label(&self) -> Option<&str> {
        self.redo.last().map(|entry| entry.label.as_str())
    }

    /// Undo labels, most recent first.
    pub fn labels(&self) -> impl Iterator<Item = &str> {
        self.undo.iter().rev().map(|entry| entry.label.as_str())
    }

    /// Redo labels, the next redo first.
    pub fn redo_labels(&self) -> impl Iterator<Item = &str> {
        self.redo.iter().rev().map(|entry| entry.label.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(name: &str) -> Scene {
        Scene {
            name: name.into(),
            ..Scene::empty()
        }
    }

    #[test]
    fn undo_and_redo_restore_snapshots_in_order() {
        let start = Instant::now();
        let mut history = History::default();
        let mut scene = named("v2");
        history.record("First", None, named("v1"), start);
        history.record("Second", None, named("v2"), start);
        scene.name = "v3".into();
        assert_eq!(history.undo(&mut scene).as_deref(), Some("Second"));
        assert_eq!(scene.name, "v2");
        assert_eq!(history.undo(&mut scene).as_deref(), Some("First"));
        assert_eq!(scene.name, "v1");
        assert!(history.undo(&mut scene).is_none());
        assert_eq!(history.redo(&mut scene).as_deref(), Some("First"));
        assert_eq!(history.redo(&mut scene).as_deref(), Some("Second"));
        assert_eq!(scene.name, "v3");
        // A new edit discards the redo branch.
        history.undo(&mut scene);
        history.record("Branch", None, named("v2"), start);
        assert!(history.redo_label().is_none());
    }

    #[test]
    fn continuous_edits_with_one_key_merge_until_they_pause() {
        let start = Instant::now();
        let mut history = History::default();
        let key = Some(edit_key("move", 7_u32));
        for frame in 0..30 {
            let now = start + Duration::from_millis(16 * frame);
            history.record("Move", key, named(&format!("f{frame}")), now);
        }
        assert_eq!(history.labels().count(), 1);
        history.record("Move", key, named("later"), start + Duration::from_secs(5));
        history.record(
            "Rotate",
            Some(edit_key("rotate", 7_u32)),
            named("r"),
            start + Duration::from_secs(5),
        );
        assert_eq!(
            history.labels().collect::<Vec<_>>(),
            ["Rotate", "Move", "Move"]
        );
        let mut scene = named("now");
        history.undo(&mut scene);
        history.undo(&mut scene);
        history.undo(&mut scene);
        // The merged step restores the state from before the first frame of the drag.
        assert_eq!(scene.name, "f0");
    }
}
