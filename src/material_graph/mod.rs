//! Node-based materials: a typed graph saved as `.fwmat` JSON, compiled to a WGSL
//! `material_surface` function, edited in an egui node editor with a live wgpu preview.
//!
//! The Material Editor panel (Window > Material Editor) edits and previews graphs. Rendering
//! compiled graphs on scene objects is the next step.

// The graph API is ahead of its users: the renderer integration (compiled materials on scene
// objects) is still to come, and it will use MaterialEditor::compiled and current_path.
#![allow(
    dead_code,
    reason = "MaterialEditor::compiled/current_path and graph helpers are the engine API; their users arrive when compiled graphs render on scene objects"
)]

pub mod canvas;
pub mod compile;
pub mod editor;
pub mod graph;
pub mod preview;
pub mod samples;

pub use editor::MaterialEditor;

#[cfg(test)]
mod editor_tests;
#[cfg(test)]
mod tests;
