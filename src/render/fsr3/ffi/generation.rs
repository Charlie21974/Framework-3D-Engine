//! SDK 2.4.0 ffx_api/ffx_framegeneration.h and vk/ffx_api_vk.h.
//! The swapchain is an opaque SDK handle, never passed to Vulkan WSI.
use super::super::GenerationInputs;
use super::*;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

type Configure = unsafe extern "C" fn(*mut RawContext, *const Header) -> ReturnCode;
type Count = unsafe extern "C" fn(vk::SwapchainKHR) -> u64;

#[repr(C)]
struct QueueInfo {
    queue: vk::Queue,
    family: u32,
    submit: *const c_void,
}
#[repr(C)]
struct CreateChain<'a> {
    header: Header,
    physical: vk::PhysicalDevice,
    device: vk::Device,
    chain: *mut vk::SwapchainKHR,
    allocator: *const c_void,
    info: vk::SwapchainCreateInfoKHR<'a>,
    game: QueueInfo,
    compute: QueueInfo,
    present: QueueInfo,
    acquire: QueueInfo,
}
#[repr(C)]
struct Functions {
    header: Header,
    create: *const c_void,
    destroy: *const c_void,
    images: Option<vk::PFN_vkGetSwapchainImagesKHR>,
    acquire: Option<vk::PFN_vkAcquireNextImageKHR>,
    present: Option<vk::PFN_vkQueuePresentKHR>,
    hdr: *const c_void,
    count: Option<Count>,
}
#[repr(C)]
struct CreateEffect {
    header: Header,
    flags: u32,
    display: Dimensions,
    max_render: Dimensions,
    format: u32,
}
#[repr(C)]
struct ConfigureFrame {
    header: Header,
    swapchain: vk::SwapchainKHR,
    present: *const c_void,
    present_user: *mut c_void,
    generate: unsafe extern "C" fn(*mut Generate, *mut Callback) -> ReturnCode,
    user: *mut Callback,
    enabled: bool,
    asynchronous: bool,
    hudless: Resource,
    flags: u32,
    only_generated: bool,
    rect: [i32; 4],
    id: u64,
}
#[repr(C)]
struct RegisterUi {
    header: Header,
    ui: Resource,
    flags: u32,
}
#[repr(C)]
struct Prepare {
    header: Header,
    id: u64,
    flags: u32,
    command: vk::CommandBuffer,
    size: Dimensions,
    jitter: [f32; 2],
    scale: [f32; 2],
    ms: f32,
    reset: bool,
    near: f32,
    far: f32,
    fov: f32,
    meters: f32,
    depth: Resource,
    motion: Resource,
    position: [f32; 3],
    up: [f32; 3],
    right: [f32; 3],
    forward: [f32; 3],
}
#[repr(C)]
struct Generate {
    header: Header,
    command: vk::CommandBuffer,
    color: Resource,
    outputs: [Resource; 4],
    count: u32,
    reset: bool,
    transfer: u32,
    luminance: [f32; 2],
    rect: [i32; 4],
    id: u64,
}

// Stable until the SDK swapchain (including its present thread) is destroyed.
// The SDK invokes interpolation synchronously on the calling game thread.
struct Callback {
    dispatch: DispatchFn,
    effect: RawContext,
    reset: AtomicBool,
    error: AtomicU32,
}
unsafe extern "C" fn generate(desc: *mut Generate, user: *mut Callback) -> ReturnCode {
    // SAFETY: FFX supplies a mutable dispatch description and the registered user pointer.
    unsafe {
        let cb = &*user;
        (*desc).reset |= cb.reset.load(Ordering::Relaxed);
        let mut context = cb.effect;
        let result = (cb.dispatch)(&mut context, &(*desc).header);
        if result != RETURN_OK {
            cb.error.store(result, Ordering::Relaxed);
        }
        result
    }
}

fn check(code: u32, stage: &str) -> Result<(), String> {
    if code == RETURN_OK {
        Ok(())
    } else {
        Err(format!("{stage}: {}", describe(code)))
    }
}

pub(crate) struct Generation {
    api: Api,
    configure: Configure,
    chain: RawContext,
    callback: Box<Callback>,
    handle: vk::SwapchainKHR,
    functions: Functions,
    device: ash::Device,
    format: u32,
    id: u64,
    previous: Option<(Instant, [u32; 2])>,
    // Raw prepare work is invisible to wgpu. Retain the textures even if the
    // renderer resizes before the copy fence signals.
    retained: Option<(wgpu::Texture, wgpu::Texture)>,
    pub(crate) ui: wgpu::Texture,
}

fn create_effect(
    api: &Api,
    backend: &mut CreateBackendVk,
    id: u64,
    size: [u32; 2],
    format: u32,
) -> Result<RawContext, String> {
    let mut pin = Override::new(id, backend);
    let mut version = ApiVersion::chain(0x2000e, (4 << 22) | 2, &mut pin);
    let mut effect = CreateEffect {
        header: Header::new(0x20001),
        flags: 0,
        display: size.into(),
        max_render: size.into(),
        format,
    };
    effect.header.next = &mut version.header;
    let mut raw = null_mut();
    // SAFETY: all chained descriptors live through the synchronous create.
    check(
        unsafe { (api.create)(&mut raw, &mut effect.header, null()) },
        "create effect",
    )?;
    if raw.is_null() {
        return Err("Null FFX effect".into());
    }
    Ok(raw)
}

// The editor has no replacement swapchain. Verify the effect context and
// require a corresponding swapchain provider before offering a game mode.
pub(crate) fn probe(api: &Api, device: &wgpu::Device) -> Result<[bool; 2], String> {
    let effects = api.providers(device, 0x20001)?;
    let chains = api.providers(device, 0x40001)?;
    let mut backend = CreateBackendVk::new(device)?;
    let mut available = [false; 2];
    for ml in [false, true] {
        if let (Ok((id, name)), Ok(_)) = (
            super::super::provider(&effects, ml),
            super::super::provider(&chains, ml),
        ) {
            match create_effect(api, &mut backend, id, [1280, 720], 14) {
                Ok(mut effect) => {
                    // SAFETY: the probe has never been submitted.
                    unsafe {
                        (api.destroy)(&mut effect, null());
                    }
                    eprintln!("FG available: {name}");
                    available[ml as usize] = true;
                }
                Err(e) => eprintln!("{name} unavailable: {e}"),
            }
        }
    }
    Ok(available)
}

impl Generation {
    pub(crate) fn new(
        owner: &wgpu::Device,
        info: &vk::SwapchainCreateInfoKHR<'_>,
        ui: wgpu::Texture,
    ) -> Result<Self, String> {
        if !crate::gpu::capabilities().frame_generation {
            return Err("FFX queues were not reserved".into());
        }
        let api = Api::load(owner)?;
        let effects = api.providers(owner, 0x20001)?;
        let chains = api.providers(owner, 0x40001)?;
        // SAFETY: matching SDK export, kept loaded by api.
        let configure = *unsafe { api._library.get::<Configure>(b"ffxConfigure\0") }
            .map_err(|e| e.to_string())?;
        let hal = unsafe { owner.as_hal::<Vulkan>() }.ok_or("Expected Vulkan")?;
        let device = hal.raw_device();
        let physical = hal.raw_physical_device();
        let instance = hal.shared_instance().raw_instance();
        DEVICE_PROC_ADDR.get_or_init(|| instance.fp_v1_0().get_device_proc_addr);
        let format = match info.image_format {
            vk::Format::R8G8B8A8_UNORM => 10,
            vk::Format::B8G8R8A8_UNORM => 14,
            _ => return Err("Unsupported frame generation format".into()),
        };
        // FFX creates storage images for both the replacement buffers and interpolation.
        let props =
            unsafe { instance.get_physical_device_format_properties(physical, info.image_format) };
        if !props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
            || info.min_image_count > 3
        {
            return Err("Unsupported swapchain storage format or image count".into());
        }
        let callback = Box::new(Callback {
            dispatch: api.dispatch,
            effect: null_mut(),
            reset: AtomicBool::new(true),
            error: AtomicU32::new(0),
        });
        if hal.queue_family_index() != 0 || hal.queue_index() != 0 {
            return Err("Unexpected wgpu queue assignment".into());
        }
        let mut fg = Self {
            api,
            configure,
            chain: null_mut(),
            callback,
            handle: vk::SwapchainKHR::null(),
            functions: Functions {
                header: Header::new(0x40005),
                create: null(),
                destroy: null(),
                images: None,
                acquire: None,
                present: None,
                hdr: null(),
                count: None,
            },
            device: device.clone(),
            format,
            id: 0,
            previous: None,
            retained: None,
            ui,
        };
        let size = [info.image_extent.width, info.image_extent.height];
        let mut backend = CreateBackendVk {
            header: Header::new(CREATE_CONTEXT_DESC_TYPE_BACKEND_VK),
            device: device.handle(),
            physical_device: physical,
            get_device_proc_addr: device_proc_addr,
        };
        let ml = crate::gpu::capabilities().generation_mode == crate::export::FrameGeneration::Fsr4;
        let mut select = |ml| {
            let (id, name) = super::super::provider(&effects, ml)?;
            let (chain, chain_name) = super::super::provider(&chains, ml)?;
            fg.callback.effect = create_effect(&fg.api, &mut backend, id, size, format)?;
            eprintln!("FFX frame generation {name}, swapchain {chain_name}");
            Ok::<_, String>(chain)
        };
        let chain_id = match select(ml) {
            Err(e) if ml => {
                eprintln!("FSR 4 FG unavailable: {e}. Trying FSR 3.1");
                select(false)?
            }
            result => result?,
        };
        let mut pin = Override::new(chain_id, &mut backend);
        let mut version = ApiVersion::chain(0x4000a, 4 << 22, &mut pin);
        // SAFETY: all descriptors live through creation. gpu::setup reserved queues 1..3.
        unsafe {
            let family = hal.queue_family_index();
            let queue = |index| QueueInfo {
                queue: device.get_device_queue(family, index),
                family,
                submit: null(),
            };
            let mut create = CreateChain {
                header: Header::new(0x40001),
                physical,
                device: device.handle(),
                chain: &mut fg.handle,
                allocator: null(),
                info: *info,
                game: queue(0),
                compute: queue(1),
                present: queue(2),
                acquire: queue(3),
            };
            create.header.next = &mut version.header;
            check(
                (fg.api.create)(&mut fg.chain, &mut create.header, null()),
                "create replacement swapchain",
            )?;
            if fg.chain.is_null() || fg.handle == vk::SwapchainKHR::null() {
                return Err("Null FFX swapchain".into());
            }
            check(
                (fg.api.query)(&mut fg.chain, &mut fg.functions.header),
                "query replacement functions",
            )?;
        }
        if fg.functions.images.is_none()
            || fg.functions.acquire.is_none()
            || fg.functions.present.is_none()
            || fg.functions.count.is_none()
        {
            return Err("Incomplete FFX Vulkan replacement functions".into());
        }
        Ok(fg)
    }

    pub(crate) fn images(&self) -> Result<Vec<vk::Image>, vk::Result> {
        let get = self.functions.images.unwrap();
        let mut n = 0;
        // SAFETY: Vulkan enumeration convention, no recreation during this call.
        unsafe {
            get(self.device.handle(), self.handle, &mut n, null_mut()).result()?;
            if !(1..=3).contains(&n) {
                return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
            }
            let mut images = vec![vk::Image::null(); n as usize];
            get(
                self.device.handle(),
                self.handle,
                &mut n,
                images.as_mut_ptr(),
            )
            .result()?;
            Ok(images)
        }
    }

    pub(crate) fn acquire(&self, semaphore: vk::Semaphore) -> Result<(u32, bool), vk::Result> {
        let mut index = 0;
        // SAFETY: the previous acquire wait completed; semaphore is unsignaled.
        let result = unsafe {
            self.functions.acquire.unwrap()(
                self.device.handle(),
                self.handle,
                u64::MAX,
                semaphore,
                vk::Fence::null(),
                &mut index,
            )
        };
        match result {
            vk::Result::SUCCESS | vk::Result::SUBOPTIMAL_KHR => {
                Ok((index, result == vk::Result::SUBOPTIMAL_KHR))
            }
            e => Err(e),
        }
    }

    pub(crate) fn prepare(
        &mut self,
        command: vk::CommandBuffer,
        inputs: &GenerationInputs,
    ) -> Result<(), String> {
        let size = [inputs.depth.width(), inputs.depth.height()];
        let (w, h) = (self.ui.width(), self.ui.height());
        if size[0] > w || size[1] > h {
            return Err("Render size exceeds FG context".into());
        }
        let now = Instant::now();
        let ms = self.previous.map_or(1000. / 60., |(last, _)| {
            (now - last).as_secs_f32().min(0.25) * 1000.
        });
        let reset = inputs.reset || self.previous.is_none_or(|(_, old)| old != size);
        self.previous = Some((now, size));
        self.id += 1;
        self.callback.reset.store(reset, Ordering::Relaxed);
        let config = ConfigureFrame {
            header: Header::new(0x20002),
            swapchain: self.handle,
            present: null(),
            present_user: null_mut(),
            generate,
            user: std::ptr::from_ref(&*self.callback).cast_mut(),
            enabled: true,
            asynchronous: false,
            hudless: Resource::NULL,
            flags: 0,
            only_generated: false,
            rect: [0, 0, w as i32, h as i32],
            id: self.id,
        };
        let ui = RegisterUi {
            header: Header::new(0x40002),
            ui: Resource::image(
                &self.ui,
                self.format,
                RESOURCE_USAGE_READ_ONLY,
                RESOURCE_STATE_COPY_SRC,
            )
            .ok_or("Missing Vulkan UI")?,
            flags: 1 | 2, // premultiplied alpha, internal UI double buffering
        };
        let c = inputs.camera.ok_or("Invalid perspective camera")?;
        self.retained = Some((inputs.depth.clone(), inputs.velocity.clone()));
        let prep = Prepare {
            header: Header::new(0x2000c),
            position: c.eye.to_array(),
            up: c.up.normalize().to_array(),
            right: c.forward.cross(c.up).normalize().to_array(),
            forward: c.forward.normalize().to_array(),
            id: self.id,
            flags: 0,
            command,
            size: size.into(),
            jitter: inputs.jitter.to_array(),
            scale: [1., 1.],
            ms,
            reset,
            near: c.near,
            far: c.far,
            fov: 2. * c.tan_half.y.atan(),
            meters: 1.,
            depth: Resource::image(
                &inputs.depth,
                SURFACE_FORMAT_R32_FLOAT,
                RESOURCE_USAGE_DEPTHTARGET,
                RESOURCE_STATE_COPY_SRC,
            )
            .ok_or("Missing Vulkan depth")?,
            motion: Resource::image(
                &inputs.velocity,
                SURFACE_FORMAT_R16G16_FLOAT,
                RESOURCE_USAGE_READ_ONLY,
                RESOURCE_STATE_PIXEL_COMPUTE_READ,
            )
            .ok_or("Missing Vulkan velocity")?,
        };
        let mut effect = self.callback.effect;
        // SAFETY: record in the raw game-queue copy buffer after render.rs has submitted
        // the tracked layout transitions. FFX restores both input states.
        unsafe {
            check(
                (self.configure)(&mut effect, &config.header),
                "configure FG",
            )?;
            check((self.configure)(&mut self.chain, &ui.header), "register UI")?;
            check((self.api.dispatch)(&mut effect, &prep.header), "prepare FG")?;
        }
        Ok(())
    }

    pub(crate) fn present(
        &self,
        queue: vk::Queue,
        wait: &[vk::Semaphore],
        index: u32,
        pacing: &crate::latency::FramePacing,
    ) -> Result<bool, vk::Result> {
        let chains = [self.handle];
        let indices = [index];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(wait)
            .swapchains(&chains)
            .image_indices(&indices);
        pacing.before_present();
        // SAFETY: this is the SDK handle exclusively used with the queried functions.
        let result = unsafe { self.functions.present.unwrap()(queue, &info) };
        let code = self.callback.error.load(Ordering::Relaxed);
        if code != 0 {
            eprintln!("FG dispatch failed: {}", describe(code));
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        // Diagnostic only. The present thread can still be processing the last pair.
        if self.id == 120 {
            let count = unsafe { self.functions.count.unwrap()(self.handle) };
            if count <= self.id {
                eprintln!("FFX reported only {count} presents for {} frames", self.id);
                return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
            }
            eprintln!("FFX: {count} presents after {} rendered frames", self.id);
        }
        match result {
            vk::Result::SUCCESS | vk::Result::SUBOPTIMAL_KHR => {
                Ok(result == vk::Result::SUBOPTIMAL_KHR)
            }
            e => Err(e),
        }
    }
}

impl Drop for Generation {
    fn drop(&mut self) {
        // SAFETY: the game queue has drained. Join the SDK presenter before freeing
        // its callback, effect, UI texture or DLL. Destruction owns the fake handle.
        unsafe {
            if !self.chain.is_null() {
                let wait = Header::new(0x40007);
                let result = (self.api.dispatch)(&mut self.chain, &wait);
                if result != 0 {
                    eprintln!("FFX wait: {}", describe(result));
                }
                (self.api.destroy)(&mut self.chain, null());
            }
            if !self.callback.effect.is_null() {
                (self.api.destroy)(&mut self.callback.effect, null());
            }
        }
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn sdk_2_4_0_descriptor_layouts() {
    use std::mem::{offset_of, size_of};
    assert_eq!(size_of::<CreateChain>(), 248);
    assert_eq!(size_of::<Functions>(), 72);
    assert_eq!(size_of::<CreateEffect>(), 40);
    assert_eq!(size_of::<ConfigureFrame>(), 144);
    assert_eq!(offset_of!(ConfigureFrame, id), 136);
    assert_eq!(size_of::<RegisterUi>(), 72);
    assert_eq!(size_of::<Prepare>(), 232);
    assert_eq!(offset_of!(Prepare, depth), 88);
    assert_eq!(offset_of!(Prepare, position), 184);
    assert_eq!(size_of::<Generate>(), 312);
    assert_eq!(offset_of!(Generate, reset), 268);
}
