//! Offscreen live preview: a lit sphere drawn with the generated material, shown as an
//! egui texture. Self-contained: its own pipelines, mesh, textures and render target.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use eframe::egui;
use eframe::egui_wgpu::RenderState;
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt as _;

use super::compile::{CompiledMaterial, validate_wgsl};

/// Edge length of the square preview image, in pixels.
pub const PREVIEW_SIZE: u32 = 384;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const SAMPLES: u32 = 4;
/// The preview binds the material at group 1; group 0 holds the preview frame.
pub const PREVIEW_MATERIAL_GROUP: u32 = 1;

/// Appended to the generated material WGSL.
const PREVIEW_WGSL: &str = "
struct PreviewFrame {
    view_projection: mat4x4<f32>,
    eye: vec4<f32>,
    /// Direction towards the light (xyz) and its intensity (w).
    light: vec4<f32>,
    /// x: time in seconds, y: ambient strength, z: exposure.
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> preview: PreviewFrame;

struct PreviewVertex {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec3<f32>,
    @location(3) uv: vec2<f32>,
};

struct PreviewVarying {
    @builtin(position) clip: vec4<f32>,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec3<f32>,
    @location(3) uv: vec2<f32>,
};

@vertex
fn preview_vs(vertex: PreviewVertex) -> PreviewVarying {
    return PreviewVarying(
        preview.view_projection * vec4<f32>(vertex.position, 1.0),
        vertex.position,
        vertex.normal,
        vertex.tangent,
        vertex.uv,
    );
}

const PREVIEW_PI: f32 = 3.14159265;

fn preview_tonemap(color: vec3<f32>) -> vec3<f32> {
    // Narkowicz's ACES filmic fit.
    let a = color * (2.51 * color + 0.03);
    let b = color * (2.43 * color + 0.59) + 0.14;
    return clamp(a / b, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn preview_hemisphere(direction: vec3<f32>) -> vec3<f32> {
    let sky = vec3<f32>(0.42, 0.50, 0.62);
    let ground = vec3<f32>(0.16, 0.13, 0.10);
    return mix(ground, sky, direction.y * 0.5 + 0.5);
}

@fragment
fn preview_fs(frag: PreviewVarying) -> @location(0) vec4<f32> {
    let normal = normalize(frag.normal);
    let tangent = normalize(frag.tangent - normal * dot(frag.tangent, normal));
    var input: MaterialInput;
    input.world_position = frag.position;
    input.world_normal = normal;
    input.world_tangent = tangent;
    input.world_bitangent = cross(normal, tangent);
    input.view_direction = normalize(preview.eye.xyz - frag.position);
    input.uv = frag.uv;
    input.time = preview.params.x;
    let surface = material_surface(input);

    let n = surface.normal;
    let view = input.view_direction;
    let light = preview.light.xyz;
    let halfway = normalize(view + light);
    let n_l = max(dot(n, light), 0.0);
    let n_v = max(dot(n, view), 1.0e-4);
    let n_h = max(dot(n, halfway), 0.0);
    let v_h = max(dot(view, halfway), 0.0);
    let roughness = max(surface.roughness, 0.045);
    let alpha = roughness * roughness;
    let alpha_squared = alpha * alpha;
    let f0 = mix(vec3<f32>(0.04), surface.base_color, surface.metallic);
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - v_h, 5.0);
    let d_term = n_h * n_h * (alpha_squared - 1.0) + 1.0;
    let distribution = alpha_squared / (PREVIEW_PI * d_term * d_term);
    let k = alpha * 0.5;
    let geometry = n_l / (n_l * (1.0 - k) + k) * n_v / (n_v * (1.0 - k) + k);
    let specular = distribution * fresnel * geometry / max(4.0 * n_l * n_v, 1.0e-4);
    let diffuse_color = (1.0 - surface.metallic) * surface.base_color;
    let diffuse = (1.0 - fresnel) * diffuse_color / PREVIEW_PI;
    let light_color = vec3<f32>(1.0, 0.96, 0.9) * preview.light.w;
    let direct = (diffuse + specular) * n_l * light_color;

    // Ambient: hemisphere light with Karis' analytic split-sum approximation.
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * n_v)) * r.x + r.y;
    let env = vec2<f32>(-1.04, 1.04) * a004 + r.zw;
    let ambient_specular = (f0 * env.x + env.y) * preview_hemisphere(reflect(-view, n));
    let ambient = (diffuse_color * preview_hemisphere(n) + ambient_specular)
        * surface.occlusion * preview.params.y;

    let color = preview_tonemap((direct + ambient + surface.emissive) * preview.params.z);
    return vec4<f32>(color * surface.opacity, surface.opacity);
}
";

const BACKGROUND_WGSL: &str = "
struct BackgroundVarying {
    @builtin(position) clip: vec4<f32>,
    @location(0) screen: vec2<f32>,
};

@vertex
fn background_vs(@builtin(vertex_index) index: u32) -> BackgroundVarying {
    let corners = array(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return BackgroundVarying(vec4<f32>(corners[index], 0.0, 1.0), corners[index]);
}

@fragment
fn background_fs(frag: BackgroundVarying) -> @location(0) vec4<f32> {
    // A dim checkerboard so opacity is visible, with a soft vignette.
    let cell = floor((frag.screen * 0.5 + 0.5) * 12.0);
    let checker = (cell.x + cell.y) - 2.0 * floor((cell.x + cell.y) * 0.5);
    let vignette = 1.0 - 0.35 * dot(frag.screen, frag.screen);
    let base = mix(0.018, 0.03, checker) * vignette;
    return vec4<f32>(vec3<f32>(base), 1.0);
}
";

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    tangent: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Frame {
    view_projection: [[f32; 4]; 4],
    eye: [f32; 4],
    light: [f32; 4],
    params: [f32; 4],
}

/// A UV sphere of radius 1 with tangents along increasing U.
fn sphere(segments: u32, rings: u32) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    for ring in 0..=rings {
        let v = ring as f32 / rings as f32;
        let theta = v * std::f32::consts::PI;
        for segment in 0..=segments {
            let u = segment as f32 / segments as f32;
            let phi = u * std::f32::consts::TAU;
            let normal = [
                theta.sin() * phi.cos(),
                theta.cos(),
                theta.sin() * phi.sin(),
            ];
            vertices.push(Vertex {
                position: normal,
                normal,
                tangent: [-phi.sin(), 0.0, phi.cos()],
                uv: [u, v],
            });
        }
    }
    let mut indices = Vec::new();
    let stride = segments + 1;
    for ring in 0..rings {
        for segment in 0..segments {
            let a = ring * stride + segment;
            let below = a + stride;
            // Counter-clockwise seen from outside.
            indices.extend_from_slice(&[a, a + 1, below, a + 1, below + 1, below]);
        }
    }
    (vertices, indices)
}

struct MaterialPipeline {
    pipeline: wgpu::RenderPipeline,
    group: Option<wgpu::BindGroup>,
}

pub struct MaterialPreview {
    state: RenderState,
    frame_buffer: wgpu::Buffer,
    frame_layout: wgpu::BindGroupLayout,
    frame_group: wgpu::BindGroup,
    background: wgpu::RenderPipeline,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    sampler: wgpu::Sampler,
    textures: HashMap<PathBuf, Arc<wgpu::TextureView>>,
    fallback: Arc<wgpu::TextureView>,
    multisampled: wgpu::TextureView,
    target: wgpu::Texture,
    texture_id: egui::TextureId,
    material: Option<MaterialPipeline>,
}

/// Poll a future that wgpu resolves synchronously on native backends.
fn ready<F: std::future::Future>(future: F) -> Option<F::Output> {
    let mut future = std::pin::pin!(future);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match future.as_mut().poll(&mut context) {
        std::task::Poll::Ready(output) => Some(output),
        std::task::Poll::Pending => None,
    }
}

fn mip_chain(image: image::RgbaImage) -> Vec<image::RgbaImage> {
    let mut levels = vec![image];
    loop {
        let last = levels.last().expect("at least one level");
        let (width, height) = last.dimensions();
        if width == 1 && height == 1 {
            break;
        }
        let next = image::imageops::resize(
            last,
            (width / 2).max(1),
            (height / 2).max(1),
            image::imageops::FilterType::Triangle,
        );
        levels.push(next);
    }
    levels
}

fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    image: image::RgbaImage,
) -> wgpu::TextureView {
    let levels = mip_chain(image);
    let (width, height) = levels[0].dimensions();
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        // Raw data; Texture Sample decodes sRGB in the shader when asked to.
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, pixels) in levels.iter().enumerate() {
        let (width, height) = pixels.dimensions();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            pixels.as_raw(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn checker() -> image::RgbaImage {
    image::RgbaImage::from_fn(64, 64, |x, y| {
        if ((x / 8) + (y / 8)) % 2 == 0 {
            image::Rgba([200, 200, 200, 255])
        } else {
            image::Rgba([90, 90, 90, 255])
        }
    })
}

/// Largest texture file the preview will open.
const MAX_TEXTURE_BYTES: u64 = 64 * 1024 * 1024;

/// Resolve a texture path inside `base`: relative, no `..`, no links out of the folder.
fn confined_texture(base: &Path, path: &str) -> Result<PathBuf, String> {
    let relative = Path::new(path);
    if path.contains(':')
        || !relative
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)))
    {
        return Err(format!(
            "'{path}' must be a path inside the project folder (no absolute paths or '..')"
        ));
    }
    let real_base = base
        .canonicalize()
        .map_err(|_| format!("the project folder {} was not found", base.display()))?;
    let real = base
        .join(relative)
        .canonicalize()
        .map_err(|_| format!("'{path}' was not found in the project folder"))?;
    if !real.starts_with(&real_base) {
        return Err(format!("'{path}' is outside the project folder"));
    }
    let metadata = std::fs::metadata(&real).map_err(|error| format!("'{path}': {error}"))?;
    if !metadata.is_file() || metadata.len() > MAX_TEXTURE_BYTES {
        return Err(format!("'{path}' is not a usable image file"));
    }
    Ok(real)
}

fn load_image(path: &Path) -> Result<image::RgbaImage, String> {
    let mut reader = image::ImageReader::open(path)
        .map_err(|error| error.to_string())?
        .with_guessed_format()
        .map_err(|error| error.to_string())?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    reader.limits(limits);
    Ok(reader
        .decode()
        .map_err(|error| error.to_string())?
        .into_rgba8())
}

impl MaterialPreview {
    pub fn new(state: &RenderState) -> Self {
        let device = &state.device;
        let frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Material preview frame"),
            size: std::mem::size_of::<Frame>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Material preview frame"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Material preview frame"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buffer.as_entire_binding(),
            }],
        });
        let background_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Material preview background"),
            source: wgpu::ShaderSource::Wgsl(BACKGROUND_WGSL.into()),
        });
        let background_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Material preview background"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });
        let background = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Material preview background"),
            layout: Some(&background_layout),
            vertex: wgpu::VertexState {
                module: &background_module,
                entry_point: Some("background_vs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: SAMPLES,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &background_module,
                entry_point: Some("background_fs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        let (mesh_vertices, mesh_indices) = sphere(96, 48);
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Material preview sphere"),
            contents: bytemuck::cast_slice(&mesh_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Material preview sphere indices"),
            contents: bytemuck::cast_slice(&mesh_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Material preview sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let fallback = Arc::new(upload(
            device,
            &state.queue,
            "Material preview checker",
            checker(),
        ));
        let extent = wgpu::Extent3d {
            width: PREVIEW_SIZE,
            height: PREVIEW_SIZE,
            depth_or_array_layers: 1,
        };
        let multisampled = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Material preview multisampled"),
                size: extent,
                mip_level_count: 1,
                sample_count: SAMPLES,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Material preview"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let texture_id = state.renderer.write().register_native_texture(
            device,
            &target.create_view(&wgpu::TextureViewDescriptor::default()),
            wgpu::FilterMode::Linear,
        );
        Self {
            state: state.clone(),
            frame_buffer,
            frame_layout,
            frame_group,
            background,
            vertices,
            indices,
            index_count: mesh_indices.len() as u32,
            sampler,
            textures: HashMap::new(),
            fallback,
            multisampled,
            target,
            texture_id,
            material: None,
        }
    }

    pub fn texture_id(&self) -> egui::TextureId {
        self.texture_id
    }

    /// Load (or reuse) a texture; falls back to a checkerboard with a warning.
    fn texture(
        &mut self,
        path: &str,
        base: Option<&Path>,
        warnings: &mut Vec<String>,
    ) -> Arc<wgpu::TextureView> {
        if path.trim().is_empty() {
            warnings
                .push("A Texture node has no file; the preview uses a checkerboard.".to_string());
            return self.fallback.clone();
        }
        let full = match base {
            // With a project folder, textures must live inside it.
            Some(base) => match confined_texture(base, path) {
                Ok(full) => full,
                Err(error) => {
                    warnings.push(format!("{error}; using a checkerboard."));
                    return self.fallback.clone();
                }
            },
            None => PathBuf::from(path),
        };
        if let Some(view) = self.textures.get(&full) {
            return view.clone();
        }
        match load_image(&full) {
            Ok(image) => {
                let view = Arc::new(upload(&self.state.device, &self.state.queue, path, image));
                self.textures.insert(full, view.clone());
                view
            }
            Err(error) => {
                warnings.push(format!(
                    "Could not load '{path}' ({error}); using a checkerboard."
                ));
                self.fallback.clone()
            }
        }
    }

    /// Build the pipeline for a compiled material. Returns warnings (missing textures).
    /// `base` resolves relative texture paths (for example the .fwmat file's folder).
    pub fn set_material(
        &mut self,
        compiled: &CompiledMaterial,
        base: Option<&Path>,
    ) -> Result<Vec<String>, String> {
        if compiled.bind_group != PREVIEW_MATERIAL_GROUP {
            return Err(format!(
                "The preview needs the material compiled for bind group {PREVIEW_MATERIAL_GROUP}."
            ));
        }
        let source = format!("{}{PREVIEW_WGSL}", compiled.wgsl);
        validate_wgsl(&source)?;
        let mut warnings = Vec::new();
        let views: Vec<Arc<wgpu::TextureView>> = compiled
            .textures
            .iter()
            .map(|binding| self.texture(&binding.path, base, &mut warnings))
            .collect();
        let device = self.state.device.clone();
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Material preview"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let material_layout =
            (!views.is_empty()).then(|| {
                let mut entries = vec![wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                }];
                entries.extend(compiled.textures.iter().map(|texture| {
                    wgpu::BindGroupLayoutEntry {
                        binding: texture.binding,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    }
                }));
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("Material preview textures"),
                    entries: &entries,
                })
            });
        let group = material_layout.as_ref().map(|layout| {
            let mut entries = vec![wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Sampler(&self.sampler),
            }];
            entries.extend(compiled.textures.iter().zip(&views).map(|(texture, view)| {
                wgpu::BindGroupEntry {
                    binding: texture.binding,
                    resource: wgpu::BindingResource::TextureView(view),
                }
            }));
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Material preview textures"),
                layout,
                entries: &entries,
            })
        });
        let mut layouts = vec![&self.frame_layout];
        layouts.extend(material_layout.as_ref());
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Material preview"),
            bind_group_layouts: &layouts,
            push_constant_ranges: &[],
        });
        let attributes = wgpu::vertex_attr_array![
            0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x2
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Material preview"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("preview_vs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attributes,
                }],
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: SAMPLES,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("preview_fs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: FORMAT,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        if let Some(Some(error)) = ready(device.pop_error_scope()) {
            return Err(format!("The GPU rejected the preview shader: {error}"));
        }
        self.material = Some(MaterialPipeline { pipeline, group });
        Ok(warnings)
    }

    /// Draw the sphere at `time` seconds into the preview texture.
    pub fn render(&mut self, time: f32) -> wgpu::SubmissionIndex {
        let eye = Vec3::new(0.0, 0.4, 3.6);
        let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let projection = Mat4::perspective_rh(36f32.to_radians(), 1.0, 0.1, 10.0);
        let light = Vec3::new(-0.55, 0.65, 0.55).normalize();
        let frame = Frame {
            view_projection: (projection * view).to_cols_array_2d(),
            eye: eye.extend(1.0).to_array(),
            light: light.extend(3.0).to_array(),
            params: [time, 1.0, 1.0, 0.0],
        };
        let queue = &self.state.queue;
        queue.write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&frame));
        let target = self
            .target
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder =
            self.state
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Material preview"),
                });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Material preview"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.multisampled,
                    depth_slice: None,
                    resolve_target: Some(&target),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.background);
            pass.draw(0..3, 0..1);
            if let Some(material) = &self.material {
                pass.set_pipeline(&material.pipeline);
                pass.set_bind_group(0, &self.frame_group, &[]);
                if let Some(group) = &material.group {
                    pass.set_bind_group(1, group, &[]);
                }
                pass.set_vertex_buffer(0, self.vertices.slice(..));
                pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.index_count, 0, 0..1);
            }
        }
        queue.submit([encoder.finish()])
    }

    /// Copy the preview image back to the CPU (tests and screenshots).
    #[cfg(test)]
    pub fn read_pixels(&self) -> image::RgbaImage {
        let device = &self.state.device;
        let row = PREVIEW_SIZE * 4;
        let padded =
            row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Material preview readback"),
            size: u64::from(padded * PREVIEW_SIZE),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            self.target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(PREVIEW_SIZE),
                },
            },
            wgpu::Extent3d {
                width: PREVIEW_SIZE,
                height: PREVIEW_SIZE,
                depth_or_array_layers: 1,
            },
        );
        let submission = self.state.queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |result| {
            result.expect("map preview readback");
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(10)),
            })
            .expect("GPU finished the readback");
        let mapped = buffer.slice(..).get_mapped_range();
        let mut pixels = Vec::with_capacity((row * PREVIEW_SIZE) as usize);
        for line in mapped.chunks_exact(padded as usize) {
            pixels.extend_from_slice(&line[..row as usize]);
        }
        drop(mapped);
        buffer.unmap();
        image::RgbaImage::from_raw(PREVIEW_SIZE, PREVIEW_SIZE, pixels).expect("preview size")
    }
}

impl Drop for MaterialPreview {
    fn drop(&mut self) {
        self.state.renderer.write().free_texture(&self.texture_id);
    }
}
