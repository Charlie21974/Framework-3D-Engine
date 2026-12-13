//! Skeletal animation: skinned glTF loading, clip sampling, blending, blend spaces, layered
//! state machines, root motion and CPU skinning during Play.

pub mod blend_space;
pub mod clip;
pub mod controller;
pub mod gltf;
pub mod locomotion;
pub mod pose;
mod retarget;
pub mod skinning;
pub mod system;
