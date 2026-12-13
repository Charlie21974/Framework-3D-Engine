//! Temporal FSR 3.1 and FSR 4 through the signed FSR SDK Vulkan loader.
//!
//! Temporal FSR replaces TAA: the scene renders jittered at the render size, and FSR resolves colour,
//! depth, motion vectors and exposure into an anti-aliased image at the output size. It runs on
//! the Vulkan device from `gpu.rs` only. When the library is missing, the device is not Vulkan or
//! context creation fails, [`status`] says why and the renderer uses FSR 1 instead.
//!
//! wgpu 27 records commands lazily and encodes them in `CommandEncoder::finish`, while
//! `as_hal_mut` writes into the raw command buffer immediately. FFX therefore records into an
//! encoder of its own that holds no wgpu commands, submitted between the scene encoder and the
//! display encoder. Before it, the scene encoder moves every input into a layout FFX can name
//! (colour, motion, exposure and output to shader-read, depth to transfer-source). FFX restores
//! those states when it finishes, so wgpu's tracking stays correct, and a final barrier makes the
//! output visible to the fragment and compute passes that follow.

use super::HDR_FORMAT;
use crate::gpu_timer::FrameTimestamps;
use eframe::egui_wgpu::wgpu;
use glam::Vec2;
use std::{path::PathBuf, sync::Mutex, time::Instant};

/// File name of the signed FidelityFX API library (FSR SDK 2.4.0).
pub const LIBRARY: &str = "amd_fidelityfx_loader_vk.dll";
pub const LIBRARIES: [&str; 3] = [
    LIBRARY,
    "amd_fidelityfx_upscaler_vk.dll",
    "amd_fidelityfx_framegeneration_vk.dll",
];

/// Whether a temporal FSR family can run, for the settings menu.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// The renderer has not checked yet.
    Unchecked,
    /// Ready; holds the upscaler version reported by the library.
    Ready(String),
    /// Not usable; holds the reason. FSR 1 runs instead.
    Unavailable(String),
}

static STATUS: Mutex<[Status; 2]> = Mutex::new([Status::Unchecked, Status::Unchecked]);
static GENERATION: Mutex<Option<[bool; 2]>> = Mutex::new(Some([false; 2]));

pub fn generation_modes() -> Option<[bool; 2]> {
    GENERATION.lock().map_or(Some([false; 2]), |s| *s)
}
pub fn status(ml: bool) -> Status {
    STATUS
        .lock()
        .map_or(Status::Unchecked, |s| s[ml as usize].clone())
}

fn set_status(ml: bool, status: Status) {
    if let Ok(mut current) = STATUS.lock() {
        current[ml as usize] = status;
    }
}

/// FSR's jitter sequence length for a scaling ratio: 8 × (display ÷ render)², truncated.
pub fn jitter_phases(render_width: u32, display_width: u32) -> u32 {
    let ratio = display_width.max(1) as f32 / render_width.max(1) as f32;
    ((8.0 * ratio * ratio) as u32).max(1)
}

/// The FidelityFX library beside the executable, or in the source tree for development builds.
pub fn library_path() -> Option<PathBuf> {
    let beside = std::env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.join(LIBRARY)));
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("third_party")
        .join("ffx")
        .join(LIBRARY);
    [beside, Some(source)]
        .into_iter()
        .flatten()
        .find(|path| path.is_file())
}

/// Copies the adapted exposure into the 1×1 texture FSR reads. Before the first metering the
/// state is invalid, so FSR gets a neutral 1.
const EXPOSURE_SHADER: &str = r"
struct Exposure { ev100: f32, exposure: f32, target_ev100: f32, valid: f32 }
@group(0) @binding(0) var<storage, read> state: Exposure;
@group(0) @binding(1) var output: texture_storage_2d<r32float, write>;

@compute @workgroup_size(1)
fn copy_exposure() {
    let e = state.exposure;
    let usable = state.valid > 0.5 && e > 0.0 && e < 1.0e30;
    textureStore(output, vec2i(0), vec4f(select(1.0, e, usable), 0.0, 0.0, 1.0));
}
";

/// Per-frame inputs. Textures are at the render size; motion is previous minus current position
/// in render pixels (+Y down) without jitter, the convention of `taa.rs`.
pub struct Inputs<'a> {
    pub color: &'a wgpu::Texture,
    pub depth: &'a wgpu::Texture,
    pub velocity: &'a wgpu::Texture,
    /// `postfx` exposure state (16 bytes; the linear multiplier at offset 4).
    pub exposure: &'a wgpu::Buffer,
    /// Subpixel jitter in render pixels, as applied to the projection.
    pub jitter: Vec2,
    /// The camera history is continuous with the previous frame.
    pub history: bool,
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
    pub sharpness: f32,
}

struct Output {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// One renderer's FSR 3.1 state: the loaded library, its context and the output image.
pub struct Fsr3 {
    device: wgpu::Device,
    api: ffi::Api,
    context: Option<ffi::Context>,
    active_ml: bool,
    providers: [Option<u64>; 2],
    exposure_pipeline: wgpu::ComputePipeline,
    exposure: wgpu::Texture,
    exposure_group: Option<wgpu::BindGroup>,
    output: Option<Output>,
    render_size: [u32; 2],
    last_dispatch: Option<Instant>,
}

// Names are SDK display strings. Only the matching query result supplies the opaque ID.
fn provider(list: &[(u64, String)], ml: bool) -> Result<(u64, String), String> {
    let prefix = if ml { "4." } else { "3.1." };
    list.iter()
        .find(|(_, name)| {
            name.split(|c: char| !c.is_ascii_digit() && c != '.')
                .any(|part| part.starts_with(prefix))
        })
        .cloned()
        .ok_or_else(|| format!("SDK did not report a {prefix}x provider for this device"))
}

impl Fsr3 {
    /// Loads the library and checks the device. Records the outcome in [`status`].
    pub fn new(device: &wgpu::Device) -> Option<Self> {
        match ffi::Api::load(device) {
            Ok(api) => {
                let mut renderer = Self::with_api(device, api);
                let versions = renderer.api.providers(device, 0x10000);
                for ml in [false, true] {
                    let result = versions.as_ref().map_err(Clone::clone).and_then(|list| {
                        let (id, name) = provider(list, ml)?;
                        let probe =
                            ffi::Context::create(&renderer.api, device, [1280, 720], false, id)?;
                        probe.destroy(&renderer.api);
                        renderer.providers[ml as usize] = Some(id);
                        Ok(name)
                    });
                    let status = match result {
                        Ok(name) => Status::Ready(name),
                        Err(e) => Status::Unavailable(e),
                    };
                    eprintln!("FSR {}: {status:?}", if ml { "4" } else { "3.1" });
                    set_status(ml, status);
                }
                #[cfg(windows)]
                if crate::gpu::capabilities().probe_generation {
                    // FG shader compilation can take seconds. The worker owns its
                    // library handle and device clone and never submits queue work.
                    let device = device.clone();
                    if let Ok(mut modes) = GENERATION.lock() {
                        *modes = None;
                    }
                    std::thread::spawn(move || {
                        let result = ffi::Api::load(&device)
                            .and_then(|api| ffi::generation::probe(&api, &device));
                        let available = result.unwrap_or_else(|e| {
                            eprintln!("FG query failed: {e}");
                            [false; 2]
                        });
                        if let Ok(mut modes) = GENERATION.lock() {
                            *modes = Some(available);
                        }
                    });
                }
                Some(renderer)
            }
            Err(reason) => {
                eprintln!("FSR unavailable: {reason}");
                for ml in [false, true] {
                    set_status(ml, Status::Unavailable(reason.clone()));
                }
                None
            }
        }
    }

    fn with_api(device: &wgpu::Device, api: ffi::Api) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("FSR exposure"),
            source: wgpu::ShaderSource::Wgsl(EXPOSURE_SHADER.into()),
        });
        let exposure_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("FSR exposure"),
            layout: None,
            module: &shader,
            entry_point: Some("copy_exposure"),
            compilation_options: Default::default(),
            cache: None,
        });
        let exposure = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("FSR exposure"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            device: device.clone(),
            api,
            context: None,
            active_ml: false,
            providers: [None; 2],
            exposure_pipeline,
            exposure,
            exposure_group: None,
            output: None,
            render_size: [0, 0],
            last_dispatch: None,
        }
    }

    /// Makes sure a context exists for this output size. Returns false, after recording the
    /// reason, when FSR 3.1 cannot run; the caller then uses FSR 1.
    pub fn ensure(&mut self, device: &wgpu::Device, output: [u32; 2], ml: bool) -> bool {
        self.try_provider(device, output, ml) || (ml && self.try_provider(device, output, false))
    }

    fn try_provider(&mut self, device: &wgpu::Device, output: [u32; 2], ml: bool) -> bool {
        let Some(id) = self.providers[ml as usize] else {
            return false;
        };
        if self.active_ml == ml && self.context.as_ref().is_some_and(|c| c.display == output) {
            return true;
        }
        if let Some(old) = self.context.take() {
            // The previous context may still be referenced by submitted work.
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            old.destroy(&self.api);
        }
        let debug = std::env::var_os("FRAMEWORK_FSR3_DEBUG").is_some();
        match ffi::Context::create(&self.api, device, output, debug, id) {
            Ok(context) => {
                self.active_ml = ml;
                self.context = Some(context);
                self.last_dispatch = None;
                true
            }
            Err(reason) => {
                eprintln!("FSR context creation failed: {reason}");
                set_status(
                    ml,
                    Status::Unavailable(format!("Context creation failed: {reason}")),
                );
                self.providers[ml as usize] = None;
                false
            }
        }
    }

    /// The upscaled HDR image at the output size, reallocated when the size changes.
    /// Returns the view and whether it is new.
    pub fn output(&mut self, device: &wgpu::Device, size: [u32; 2]) -> (&wgpu::TextureView, bool) {
        let stale = self
            .output
            .as_ref()
            .is_none_or(|o| o.texture.width() != size[0] || o.texture.height() != size[1]);
        if stale {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("FSR output"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            self.output = Some(Output { texture, view });
        }
        (&self.output.as_ref().unwrap().view, stale)
    }

    pub fn release_output(&mut self) {
        self.output = None;
    }

    /// Records FSR 3.1. Finishes `encoder` (scene work up to motion vectors), records FFX into
    /// a separate encoder, and leaves a fresh encoder in `encoder` for display work. Returns the
    /// finished command buffers, to be submitted before `encoder`.
    pub fn encode<'a>(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        stamps: &mut Option<FrameTimestamps<'a>>,
        inputs: &Inputs<'_>,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(output) = &self.output else {
            return Vec::new();
        };
        let Some(context) = &mut self.context else {
            return Vec::new();
        };
        let group = self.exposure_group.get_or_insert_with(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("FSR exposure"),
                layout: &self.exposure_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: inputs.exposure.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            &self.exposure.create_view(&Default::default()),
                        ),
                    },
                ],
            })
        });
        let timing = stamps
            .as_mut()
            .and_then(|s| s.span(if self.active_ml { "FSR 4" } else { "FSR 3.1" }));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("FSR exposure"),
                timestamp_writes: timing.map(|(query_set, begin, _)| {
                    wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(begin),
                        end_of_pass_write_index: None,
                    }
                }),
            });
            pass.set_pipeline(&self.exposure_pipeline);
            pass.set_bind_group(0, &*group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        // Layouts FFX is told about below; it returns every input to these states.
        let read = wgpu::TextureUses::RESOURCE;
        let transitions = [
            (inputs.color, read),
            (inputs.velocity, read),
            (&self.exposure, read),
            (&output.texture, read),
            (inputs.depth, wgpu::TextureUses::COPY_SRC),
        ];
        encoder.transition_resources(
            std::iter::empty(),
            transitions
                .iter()
                .map(|&(texture, state)| wgpu::TextureTransition {
                    texture,
                    selector: None,
                    state,
                }),
        );
        let new_encoder = |label| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        };
        let scene = std::mem::replace(encoder, new_encoder("FSR")).finish();

        let render_size = [inputs.color.width(), inputs.color.height()];
        let now = Instant::now();
        let frame_ms = self.last_dispatch.map_or(1000.0 / 60.0, |last| {
            (now - last).as_secs_f32().clamp(0.0, 0.25) * 1000.0
        });
        let reset =
            !inputs.history || self.last_dispatch.is_none() || render_size != self.render_size;
        self.last_dispatch = Some(now);
        self.render_size = render_size;
        let display = [output.texture.width(), output.texture.height()];
        let result = context.dispatch(
            &self.api,
            encoder,
            &ffi::Dispatch {
                color: inputs.color,
                depth: inputs.depth,
                velocity: inputs.velocity,
                exposure: &self.exposure,
                output: &output.texture,
                render_size,
                display,
                jitter: inputs.jitter,
                frame_ms,
                reset,
                near: inputs.near,
                far: inputs.far,
                fov_y: inputs.fov_y,
                sharpness: inputs.sharpness,
            },
        );
        if let Err(reason) = result {
            eprintln!("FSR dispatch failed: {reason}");
            self.providers[self.active_ml as usize] = None;
            set_status(self.active_ml, Status::Unavailable(reason));
        }
        if let Some((query_set, _, end)) = timing {
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("FSR end"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(end),
                }),
            });
        }
        let upscale = std::mem::replace(encoder, new_encoder("Framework display")).finish();
        vec![scene, upscale]
    }
}

impl Drop for Fsr3 {
    fn drop(&mut self) {
        if let Some(context) = self.context.take() {
            // FFX frees resources that submitted frames may still use.
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            context.destroy(&self.api);
        }
    }
}

#[cfg(windows)]
pub(crate) struct GenerationInputs {
    pub depth: wgpu::Texture,
    pub velocity: wgpu::Texture,
    pub camera: Option<crate::shadow::CameraFrustum>,
    pub jitter: Vec2,
    pub reset: bool,
}

#[cfg(windows)]
pub(crate) use ffi::generation::Generation;

#[cfg(windows)]
mod ffi {
    //! Hand-written bindings for the parts of `ffx_api.h`, `ffx_api_types.h`, `ffx_upscale.h`
    //! and `vk/ffx_api_vk.h` (FSR SDK 2.4.0, `third_party/ffx/`) used here.
    use super::{LIBRARY, library_path};
    use ash::vk::{self, Handle};
    use eframe::egui_wgpu::wgpu;
    use glam::Vec2;
    use std::ffi::{CStr, c_char, c_void};
    use std::ptr::{null, null_mut};
    use wgpu::hal::api::Vulkan;

    pub(crate) mod generation;
    type ReturnCode = u32;
    type RawContext = *mut c_void;
    type Message = unsafe extern "C" fn(u32, *const u16);
    type CreateContextFn =
        unsafe extern "C" fn(*mut RawContext, *mut Header, *const c_void) -> ReturnCode;
    type DestroyContextFn = unsafe extern "C" fn(*mut RawContext, *const c_void) -> ReturnCode;
    type QueryFn = unsafe extern "C" fn(*mut RawContext, *mut Header) -> ReturnCode;
    type DispatchFn = unsafe extern "C" fn(*mut RawContext, *const Header) -> ReturnCode;

    const RETURN_OK: ReturnCode = 0;
    const CREATE_CONTEXT_DESC_TYPE_BACKEND_VK: u64 = 0x0100_0003;
    const QUERY_DESC_TYPE_GET_VERSIONS: u64 = 4;
    const CREATE_CONTEXT_DESC_TYPE_UPSCALE: u64 = 0x0001_0000;
    const DISPATCH_DESC_TYPE_UPSCALE: u64 = 0x0001_0001;

    const UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE: u32 = 1 << 0;
    const UPSCALE_ENABLE_DEBUG_CHECKING: u32 = 1 << 7;

    const RESOURCE_TYPE_TEXTURE2D: u32 = 2;
    const SURFACE_FORMAT_R16G16B16A16_FLOAT: u32 = 4;
    const SURFACE_FORMAT_R16G16_FLOAT: u32 = 18;
    const SURFACE_FORMAT_R32_FLOAT: u32 = 28;
    const RESOURCE_USAGE_READ_ONLY: u32 = 0;
    const RESOURCE_USAGE_UAV: u32 = 1 << 1;
    const RESOURCE_USAGE_DEPTHTARGET: u32 = 1 << 2;
    /// `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`, wgpu's `TextureUses::RESOURCE` for colour.
    const RESOURCE_STATE_PIXEL_COMPUTE_READ: u32 = (1 << 2) | (1 << 3);
    /// `VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL`, wgpu's `TextureUses::COPY_SRC`.
    const RESOURCE_STATE_COPY_SRC: u32 = 1 << 4;

    const RETURN_CODES: [&str; 7] = [
        "ok",
        "unspecified error",
        "unknown descriptor type",
        "Vulkan or effect runtime error",
        "no provider for this descriptor",
        "out of memory",
        "invalid parameter",
    ];

    fn describe(code: ReturnCode) -> String {
        let text = RETURN_CODES
            .get(code as usize)
            .copied()
            .unwrap_or("unknown");
        format!("{text} (FFX code {code})")
    }

    #[repr(C)]
    struct Header {
        ty: u64,
        next: *mut Header,
    }

    impl Header {
        fn new(ty: u64) -> Self {
            Self {
                ty,
                next: null_mut(),
            }
        }
    }

    #[repr(C)]
    struct CreateBackendVk {
        header: Header,
        device: vk::Device,
        physical_device: vk::PhysicalDevice,
        get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Dimensions {
        width: u32,
        height: u32,
    }

    impl From<[u32; 2]> for Dimensions {
        fn from([width, height]: [u32; 2]) -> Self {
            Self { width, height }
        }
    }

    #[repr(C)]
    struct CreateUpscale {
        header: Header,
        flags: u32,
        max_render_size: Dimensions,
        max_upscale_size: Dimensions,
        message: Option<Message>,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct ResourceDescription {
        ty: u32,
        format: u32,
        width: u32,
        height: u32,
        depth: u32,
        mip_count: u32,
        flags: u32,
        usage: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Resource {
        resource: *mut c_void,
        description: ResourceDescription,
        state: u32,
    }

    impl Resource {
        const NULL: Self = Self {
            resource: null_mut(),
            description: ResourceDescription {
                ty: 0,
                format: 0,
                width: 0,
                height: 0,
                depth: 0,
                mip_count: 0,
                flags: 0,
                usage: 0,
            },
            state: 0,
        };

        /// A wgpu texture's Vulkan image. The texture must outlive the recorded commands.
        fn image(texture: &wgpu::Texture, format: u32, usage: u32, state: u32) -> Option<Self> {
            // SAFETY: the handle is only recorded into a command buffer submitted together with
            // wgpu work that keeps the texture alive.
            let image = unsafe { texture.as_hal::<Vulkan>() }.map(|t| unsafe { t.raw_handle() })?;
            Some(Self {
                resource: image.as_raw() as *mut c_void,
                description: ResourceDescription {
                    ty: RESOURCE_TYPE_TEXTURE2D,
                    format,
                    width: texture.width(),
                    height: texture.height(),
                    depth: 1,
                    mip_count: 1,
                    flags: 0,
                    usage,
                },
                state,
            })
        }
    }

    #[repr(C)]
    struct DispatchUpscale {
        header: Header,
        command_list: *mut c_void,
        color: Resource,
        depth: Resource,
        motion_vectors: Resource,
        exposure: Resource,
        reactive: Resource,
        transparency_and_composition: Resource,
        output: Resource,
        jitter_offset: [f32; 2],
        motion_vector_scale: [f32; 2],
        render_size: Dimensions,
        upscale_size: Dimensions,
        enable_sharpening: bool,
        sharpness: f32,
        frame_time_delta: f32,
        pre_exposure: f32,
        reset: bool,
        camera_near: f32,
        camera_far: f32,
        camera_fov_angle_vertical: f32,
        view_space_to_meters_factor: f32,
        flags: u32,
    }

    #[repr(C)]
    struct QueryVersions {
        header: Header,
        create_desc_type: u64,
        device: *mut c_void,
        output_count: *mut u64,
        version_ids: *mut u64,
        version_names: *mut *const c_char,
    }

    /// Prints FFX runtime messages (UTF-16, `wchar_t` on Windows).
    unsafe extern "C" fn message(kind: u32, text: *const u16) {
        if text.is_null() {
            return;
        }
        // SAFETY: FFX passes a NUL-terminated wide string valid for this call.
        let text = unsafe {
            let len = (0..).take_while(|&i| *text.add(i) != 0).count();
            String::from_utf16_lossy(std::slice::from_raw_parts(text, len))
        };
        let kind = if kind == 0 { "error" } else { "warning" };
        eprintln!("FSR {kind}: {}", text.trim_end());
    }

    static DEVICE_PROC_ADDR: std::sync::OnceLock<vk::PFN_vkGetDeviceProcAddr> =
        std::sync::OnceLock::new();

    /// The `vkGetDeviceProcAddr` handed to FFX. FFX looks up some Vulkan 1.1 core functions by
    /// their KHR extension names (`vkGetBufferMemoryRequirements2KHR`), which resolve to null
    /// when wgpu did not enable the extension, and then calls them unchecked. Those names fall
    /// back to the core function, which has the same signature.
    unsafe extern "system" fn device_proc_addr(
        device: vk::Device,
        name: *const c_char,
    ) -> vk::PFN_vkVoidFunction {
        let real = *DEVICE_PROC_ADDR.get()?;
        // SAFETY: forwarded unchanged to the loader.
        let found = unsafe { real(device, name) };
        if found.is_some() || name.is_null() {
            return found;
        }
        // SAFETY: FFX passes NUL-terminated names.
        let name = unsafe { CStr::from_ptr(name) }.to_bytes();
        let core = std::ffi::CString::new(name.strip_suffix(b"KHR")?).ok()?;
        // SAFETY: a valid device and a NUL-terminated name.
        unsafe { real(device, core.as_ptr()) }
    }

    pub struct Api {
        create: CreateContextFn,
        destroy: DestroyContextFn,
        query: QueryFn,
        dispatch: DispatchFn,
        // Declared last so the entry points above are never used after unloading.
        _library: libloading::Library,
    }

    impl Api {
        /// Checks the device and loads the SDK entry points.
        pub fn load(device: &wgpu::Device) -> Result<Self, String> {
            if !crate::gpu::capabilities().vulkan {
                return Err("Needs the Vulkan renderer; this device runs on another API".into());
            }
            check_device(device)?;
            let path = library_path()
                .ok_or_else(|| format!("{LIBRARY} was not found beside the executable"))?;
            // SAFETY: the signed AMD FidelityFX API library; its initialisers have no
            // preconditions.
            let library = unsafe { libloading::Library::new(&path) }
                .map_err(|e| format!("Could not load {LIBRARY}: {e}"))?;
            let entry = |name: &str| format!("{LIBRARY} lacks the {name} entry point");
            // SAFETY: the symbol types match the declarations in ffx_api.h; the copied entry
            // points live in the same struct as the library.
            let (create, destroy, query, dispatch) = unsafe {
                (
                    *library
                        .get::<CreateContextFn>(b"ffxCreateContext\0")
                        .map_err(|_| entry("ffxCreateContext"))?,
                    *library
                        .get::<DestroyContextFn>(b"ffxDestroyContext\0")
                        .map_err(|_| entry("ffxDestroyContext"))?,
                    *library
                        .get::<QueryFn>(b"ffxQuery\0")
                        .map_err(|_| entry("ffxQuery"))?,
                    *library
                        .get::<DispatchFn>(b"ffxDispatch\0")
                        .map_err(|_| entry("ffxDispatch"))?,
                )
            };
            let api = Self {
                create,
                destroy,
                query,
                dispatch,
                _library: library,
            };
            Ok(api)
        }

        pub fn providers(
            &self,
            device: &wgpu::Device,
            ty: u64,
        ) -> Result<Vec<(u64, String)>, String> {
            let mut backend = CreateBackendVk::new(device)?;
            let mut count = 0u64;
            let mut query = QueryVersions {
                header: Header::new(QUERY_DESC_TYPE_GET_VERSIONS),
                create_desc_type: ty,
                device: std::ptr::addr_of_mut!(backend.device).cast(),
                output_count: &mut count,
                version_ids: null_mut(),
                version_names: null_mut(),
            };
            query.header.next = &mut backend.header;
            // SAFETY: a valid versions query without a context, as documented in ffx_api.h.
            let code = unsafe { (self.query)(null_mut(), &mut query.header) };
            if code != RETURN_OK {
                return Err(describe(code));
            }
            if count == 0 || count > 1024 {
                return Err(format!("Unexpected provider count {count}"));
            }
            let mut ids = vec![0u64; count as usize];
            let mut names = vec![null::<c_char>(); count as usize];
            query.output_count = &mut count;
            query.version_ids = ids.as_mut_ptr();
            query.version_names = names.as_mut_ptr();
            // SAFETY: both arrays hold `count` entries.
            let code = unsafe { (self.query)(null_mut(), &mut query.header) };
            if code != RETURN_OK {
                return Err(describe(code));
            }
            let list: Vec<_> = ids
                .into_iter()
                .zip(names)
                .take(count as usize)
                .filter_map(|(id, name)| {
                    if name.is_null() {
                        return None;
                    }
                    // SAFETY: copy the SDK-owned NUL-terminated string before unloading.
                    Some((
                        id,
                        unsafe { CStr::from_ptr(name) }
                            .to_string_lossy()
                            .into_owned(),
                    ))
                })
                .collect();
            eprintln!("FFX {ty:#x} providers: {list:?}");
            Ok(list)
        }
    }

    #[repr(C)]
    struct Override {
        header: Header,
        id: u64,
    }
    #[repr(C)]
    struct ApiVersion {
        header: Header,
        version: u32,
    }
    impl ApiVersion {
        fn chain(ty: u64, version: u32, pin: &mut Override) -> Self {
            Self {
                header: Header {
                    ty,
                    next: &mut pin.header,
                },
                version,
            }
        }
    }
    impl Override {
        fn new(id: u64, backend: &mut CreateBackendVk) -> Self {
            Self {
                header: Header {
                    ty: 5,
                    next: &mut backend.header,
                },
                id,
            }
        }
    }
    impl CreateBackendVk {
        fn new(device: &wgpu::Device) -> Result<Self, String> {
            let hal = unsafe { device.as_hal::<Vulkan>() }.ok_or("Not a Vulkan device")?;
            DEVICE_PROC_ADDR.get_or_init(|| {
                hal.shared_instance()
                    .raw_instance()
                    .fp_v1_0()
                    .get_device_proc_addr
            });
            Ok(Self {
                header: Header::new(CREATE_CONTEXT_DESC_TYPE_BACKEND_VK),
                device: hal.raw_device().handle(),
                physical_device: hal.raw_physical_device(),
                get_device_proc_addr: device_proc_addr,
            })
        }
    }

    /// FFX enables 16-bit shader variants whenever the physical device supports them, so the
    /// device must have been created with them enabled.
    fn check_device(device: &wgpu::Device) -> Result<(), String> {
        // SAFETY: read-only queries on handles owned by wgpu.
        let hal = unsafe { device.as_hal::<Vulkan>() }
            .ok_or("Needs the Vulkan renderer; this device runs on another API")?;
        let instance = hal.shared_instance().raw_instance();
        let mut float16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut float16);
        unsafe { instance.get_physical_device_features2(hal.raw_physical_device(), &mut features) };
        if float16.shader_float16 == vk::TRUE
            && !device.features().contains(wgpu::Features::SHADER_F16)
        {
            return Err(
                "The GPU device was opened without 16-bit shader support, which FSR 3.1 \
                        uses on this GPU"
                    .into(),
            );
        }
        Ok(())
    }

    pub struct Context {
        raw: RawContext,
        device: ash::Device,
        pub display: [u32; 2],
    }

    pub struct Dispatch<'a> {
        pub color: &'a wgpu::Texture,
        pub depth: &'a wgpu::Texture,
        pub velocity: &'a wgpu::Texture,
        pub exposure: &'a wgpu::Texture,
        pub output: &'a wgpu::Texture,
        pub render_size: [u32; 2],
        pub display: [u32; 2],
        pub jitter: Vec2,
        pub frame_ms: f32,
        pub reset: bool,
        pub near: f32,
        pub far: f32,
        pub fov_y: f32,
        pub sharpness: f32,
    }

    impl Context {
        /// A context for render sizes up to `display` (Native AA) and output at `display`.
        pub fn create(
            api: &Api,
            device: &wgpu::Device,
            display: [u32; 2],
            debug: bool,
            id: u64,
        ) -> Result<Self, String> {
            let mut backend = CreateBackendVk::new(device)?;
            let hal = unsafe { device.as_hal::<Vulkan>() }.ok_or("Not a Vulkan device")?;
            let mut pin = Override::new(id, &mut backend);
            // Header ABI version, independent of the runtime provider ID.
            let mut version = ApiVersion::chain(0x1000b, (4 << 22) | (1 << 12) | 2, &mut pin);
            let mut flags = UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE;
            if debug {
                flags |= UPSCALE_ENABLE_DEBUG_CHECKING;
            }
            let mut create = CreateUpscale {
                header: Header::new(CREATE_CONTEXT_DESC_TYPE_UPSCALE),
                flags,
                max_render_size: display.into(),
                max_upscale_size: display.into(),
                message: Some(message),
            };
            create.header.next = &mut version.header;
            let mut raw: RawContext = null_mut();
            // SAFETY: the descriptor chain matches ffx_upscale.h and vk/ffx_api_vk.h and
            // outlives the call.
            let code = unsafe { (api.create)(&mut raw, &mut create.header, null()) };
            if code != RETURN_OK || raw.is_null() {
                return Err(describe(code));
            }
            Ok(Self {
                raw,
                device: hal.raw_device().clone(),
                display,
            })
        }

        /// Records the upscale into `encoder`, which must hold no wgpu commands yet, then a
        /// barrier that publishes the output to later passes.
        pub fn dispatch(
            &mut self,
            api: &Api,
            encoder: &mut wgpu::CommandEncoder,
            frame: &Dispatch<'_>,
        ) -> Result<(), String> {
            let read = RESOURCE_STATE_PIXEL_COMPUTE_READ;
            let image = |texture, format, usage, state| {
                Resource::image(texture, format, usage, state).ok_or("Not a Vulkan texture")
            };
            let mut desc = DispatchUpscale {
                header: Header::new(DISPATCH_DESC_TYPE_UPSCALE),
                command_list: null_mut(),
                color: image(
                    frame.color,
                    SURFACE_FORMAT_R16G16B16A16_FLOAT,
                    RESOURCE_USAGE_READ_ONLY,
                    read,
                )?,
                depth: image(
                    frame.depth,
                    SURFACE_FORMAT_R32_FLOAT,
                    RESOURCE_USAGE_DEPTHTARGET,
                    RESOURCE_STATE_COPY_SRC,
                )?,
                motion_vectors: image(
                    frame.velocity,
                    SURFACE_FORMAT_R16G16_FLOAT,
                    RESOURCE_USAGE_READ_ONLY,
                    read,
                )?,
                exposure: image(
                    frame.exposure,
                    SURFACE_FORMAT_R32_FLOAT,
                    RESOURCE_USAGE_READ_ONLY,
                    read,
                )?,
                reactive: Resource::NULL,
                transparency_and_composition: Resource::NULL,
                output: image(
                    frame.output,
                    SURFACE_FORMAT_R16G16B16A16_FLOAT,
                    RESOURCE_USAGE_UAV,
                    read,
                )?,
                jitter_offset: frame.jitter.to_array(),
                // Motion is already in render pixels; FFX divides by the render size.
                motion_vector_scale: [1.0, 1.0],
                render_size: frame.render_size.into(),
                upscale_size: frame.display.into(),
                enable_sharpening: frame.sharpness > 0.0,
                sharpness: frame.sharpness.clamp(0.0, 1.0),
                frame_time_delta: frame.frame_ms,
                pre_exposure: 1.0,
                reset: frame.reset,
                camera_near: frame.near,
                camera_far: frame.far,
                camera_fov_angle_vertical: frame.fov_y,
                view_space_to_meters_factor: 1.0,
                flags: 0,
            };
            let device = &self.device;
            let context = &mut self.raw;
            // SAFETY: the encoder holds no wgpu commands, so the raw command buffer is recorded
            // in order. FFX only records commands; the buffer stays open for wgpu to end.
            let code = unsafe {
                encoder.as_hal_mut::<Vulkan, _, _>(|hal| {
                    let hal = hal?;
                    let buffer = hal.raw_handle();
                    desc.command_list = buffer.as_raw() as *mut c_void;
                    let code = (api.dispatch)(context, &desc.header);
                    if code == RETURN_OK {
                        let barrier = vk::MemoryBarrier::default()
                            .src_access_mask(
                                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                            )
                            .dst_access_mask(
                                vk::AccessFlags::SHADER_READ
                                    | vk::AccessFlags::TRANSFER_READ
                                    | vk::AccessFlags::COLOR_ATTACHMENT_READ,
                            );
                        device.cmd_pipeline_barrier(
                            buffer,
                            vk::PipelineStageFlags::COMPUTE_SHADER
                                | vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::ALL_COMMANDS,
                            vk::DependencyFlags::empty(),
                            &[barrier],
                            &[],
                            &[],
                        );
                    }
                    Some(code)
                })
            };
            match code {
                Some(RETURN_OK) => Ok(()),
                Some(code) => Err(describe(code)),
                None => Err("The command encoder is not a Vulkan encoder".into()),
            }
        }

        pub fn destroy(mut self, api: &Api) {
            // SAFETY: the caller waited for the GPU or is shutting the renderer down after its
            // last submission; FFX releases the context's resources.
            unsafe { (api.destroy)(&mut self.raw, null()) };
        }
    }
}

#[cfg(not(windows))]
mod ffi {
    //! The FidelityFX library is only bundled for Windows.
    use eframe::egui_wgpu::wgpu;
    use glam::Vec2;

    pub enum Api {}

    impl Api {
        pub fn load(_: &wgpu::Device) -> Result<Self, String> {
            Err("FSR is only bundled for Windows".into())
        }
        pub fn providers(&self, _: &wgpu::Device, _: u64) -> Result<Vec<(u64, String)>, String> {
            match *self {}
        }
    }

    pub struct Context {
        pub display: [u32; 2],
        never: Api,
    }

    #[allow(dead_code)]
    pub struct Dispatch<'a> {
        pub color: &'a wgpu::Texture,
        pub depth: &'a wgpu::Texture,
        pub velocity: &'a wgpu::Texture,
        pub exposure: &'a wgpu::Texture,
        pub output: &'a wgpu::Texture,
        pub render_size: [u32; 2],
        pub display: [u32; 2],
        pub jitter: Vec2,
        pub frame_ms: f32,
        pub reset: bool,
        pub near: f32,
        pub far: f32,
        pub fov_y: f32,
        pub sharpness: f32,
    }

    impl Context {
        pub fn create(
            api: &Api,
            _: &wgpu::Device,
            _: [u32; 2],
            _: bool,
            _: u64,
        ) -> Result<Self, String> {
            match *api {}
        }

        pub fn dispatch(
            &mut self,
            _: &Api,
            _: &mut wgpu::CommandEncoder,
            _: &Dispatch<'_>,
        ) -> Result<(), String> {
            match self.never {}
        }

        pub fn destroy(self, _: &Api) {
            match self.never {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitter_phases_follow_the_fsr_formula() {
        assert_eq!(jitter_phases(1920, 1920), 8);
        assert_eq!(jitter_phases(1280, 1920), 18);
        assert_eq!(jitter_phases(960, 1920), 32);
        assert_eq!(jitter_phases(640, 1920), 72);
        assert_eq!(jitter_phases(0, 0), 8);
    }

    #[test]
    fn exposure_shader_validates() {
        use wgpu::naga::{front::wgsl, valid};
        let module = wgsl::parse_str(EXPOSURE_SHADER)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(EXPOSURE_SHADER)));
        valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
    }

    #[test]
    fn provider_selection_preserves_the_opaque_query_id() {
        let list = vec![
            (73, "FSR 2.3.4".into()),
            (39, "4.1.2".into()),
            (12, "FSR 3.1.6".into()),
        ];
        assert_eq!(provider(&list, true).unwrap().0, 39);
        assert_eq!(provider(&list, false).unwrap().0, 12);
        assert!(provider(&list[..1], true).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn bundled_library_is_found() {
        let path = library_path().expect("third_party/ffx holds the FidelityFX library");
        for name in LIBRARIES {
            assert!(path.with_file_name(name).is_file());
        }
    }
}
