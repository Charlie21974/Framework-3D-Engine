use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AntiAliasing {
    Off,
    Fxaa,
    Msaa,
    Hybrid,
}

impl AntiAliasing {
    pub fn msaa(self) -> bool {
        matches!(self, Self::Msaa | Self::Hybrid)
    }

    pub fn fxaa(self) -> bool {
        matches!(self, Self::Fxaa | Self::Hybrid)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Fxaa => "FXAA",
            Self::Msaa => "4× MSAA",
            Self::Hybrid => "4× MSAA + FXAA",
        }
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub aa: AntiAliasing,
    pub shadows: bool,
    pub shadow_size: u32,
    pub shadow_softness: f32,
    pub culling: bool,
    pub lod: bool,
    pub adaptive: bool,
    pub resolution: f32,
    pub target_fps: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            aa: AntiAliasing::Hybrid,
            shadows: true,
            shadow_size: 2048,
            shadow_softness: 1.65,
            culling: true,
            lod: true,
            adaptive: false,
            resolution: 1.0,
            target_fps: 60.0,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct RenderStats {
    pub size: [u32; 2],
    pub native_size: [u32; 2],
    pub msaa: u32,
    pub draws: usize,
    pub visible: usize,
    pub culled: usize,
    pub lod: usize,
    pub triangles: u64,
}
