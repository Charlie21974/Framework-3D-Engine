//! Node-based materials: a typed graph saved as `.fwmat` JSON, compiled to a WGSL
//! `material_surface` function, edited in an egui node editor with a live wgpu preview.
//!
//! Saved graphs can override the surface of any mesh entity.

pub mod canvas;
pub mod compile;
pub mod component;
#[allow(
    dead_code,
    reason = "Editor integration API includes headless and test-only operations"
)]
pub mod editor;
#[allow(
    dead_code,
    reason = "Standalone graph file helpers complement the bounded editor loader"
)]
pub mod graph;
pub mod preview;
pub mod samples;

pub use editor::MaterialEditor;

#[cfg(test)]
mod editor_tests;
#[cfg(test)]
mod tests;
