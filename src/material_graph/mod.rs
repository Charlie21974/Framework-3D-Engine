//! Node-based materials: a typed graph saved as `.fwmat` JSON, compiled to a WGSL
//! `material_surface` function, edited in an egui node editor with a live wgpu preview.
//!
//! Self-contained for now; see TEAM_NOTES.md for the renderer integration plan.

pub mod compile;
pub mod graph;
pub mod samples;

#[cfg(test)]
mod tests;
