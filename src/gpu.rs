//! GPU device creation.
//!
//! On Vulkan the device is opened through wgpu-hal instead of eframe's default path, so optional
//! device extensions that wgpu does not know about can be switched on. Today that is
//! `VK_AMD_anti_lag` (Anti-Lag 2); the FidelityFX integration uses the same hook. Other backends,
//! and any failure here, fall back to eframe's own device creation unchanged.

use eframe::egui_wgpu::{WgpuSetup, WgpuSetupCreateNew, WgpuSetupExisting};
use std::sync::OnceLock;

/// Optional GPU capabilities enabled when the device was created.
// `vulkan` is read by the FidelityFX integration (Wave 3, in progress).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Capabilities {
    /// The device was opened through the Vulkan path in this module.
    pub vulkan: bool,
    /// `VK_AMD_anti_lag` is enabled on the device.
    pub anti_lag: bool,
    /// Queue indices 1..=3 are reserved for the FFX swapchain.
    pub frame_generation: bool,
    pub generation_mode: crate::export::FrameGeneration,
    /// Editor can probe FG contexts without reserving presentation queues.
    pub probe_generation: bool,
}

static CAPABILITIES: OnceLock<Capabilities> = OnceLock::new();

/// What the running device supports; all false before [`setup`] or when it fell back.
pub fn capabilities() -> Capabilities {
    CAPABILITIES.get().copied().unwrap_or_default()
}

/// Builds the wgpu setup for eframe. Returns `None` to keep eframe's default path.
pub fn setup(
    create: &WgpuSetupCreateNew,
    frame_generation: crate::export::FrameGeneration,
    editor: bool,
) -> Option<WgpuSetup> {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        let existing = vulkan::open(create, frame_generation, editor)?;
        Some(WgpuSetup::Existing(existing))
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = (create, frame_generation, editor);
        None
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vulkan {
    use super::{CAPABILITIES, Capabilities, WgpuSetupCreateNew, WgpuSetupExisting};
    use ash::vk;
    use std::ffi::{CStr, c_void};
    use wgpu::hal::api::Vulkan;

    pub(super) const ANTI_LAG: &CStr = c"VK_AMD_anti_lag";
    /// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ANTI_LAG_FEATURES_AMD` (extension 477; not in ash 0.38).
    const ANTI_LAG_FEATURES: vk::StructureType = vk::StructureType::from_raw(1_000_476_000);

    /// `VkPhysicalDeviceAntiLagFeaturesAMD`.
    #[repr(C)]
    struct AntiLagFeatures {
        s_type: vk::StructureType,
        p_next: *mut c_void,
        anti_lag: vk::Bool32,
    }

    pub(super) fn open(
        create: &WgpuSetupCreateNew,
        generation_mode: crate::export::FrameGeneration,
        editor: bool,
    ) -> Option<WgpuSetupExisting> {
        let requested = generation_mode != crate::export::FrameGeneration::Off;
        let instance = wgpu::Instance::new(&create.instance_descriptor);
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: create.power_preference,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok()?;
        if adapter.get_info().backend != wgpu::Backend::Vulkan {
            return None;
        }
        let descriptor = (create.device_descriptor)(&adapter);
        let (hal_device, anti_lag, frame_generation, can_generate) = {
            // SAFETY: the backend was checked above; the guard is dropped before wgpu uses the
            // adapter again.
            let hal = unsafe { adapter.as_hal::<Vulkan>() }?;
            let anti_lag = supports_anti_lag(&hal);
            let optional = fsr_features(&hal);
            // SDK 1.1.4 rejects any duplicate queue handles. wgpu-hal 27 opens
            // family 0, index 0. Request three additional queues only for FG games.
            let instance = hal.shared_instance().raw_instance();
            let physical = hal.raw_physical_device();
            let can_generate = cfg!(windows)
                && crate::render::fsr3::library_path().is_some()
                && unsafe {
                    let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
                    let mut features =
                        vk::PhysicalDeviceFeatures2::default().push_next(&mut timeline);
                    instance.get_physical_device_features2(physical, &mut features);
                    timeline.timeline_semaphore != 0
                        && instance
                            .get_physical_device_properties(physical)
                            .api_version
                            >= vk::API_VERSION_1_2
                        && instance
                            .get_physical_device_queue_family_properties(physical)
                            .first()
                            .is_some_and(|family| {
                                family.queue_count >= 4
                                    && family.queue_flags.contains(
                                        vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
                                    )
                            })
                };
            let frame_generation = requested && can_generate;
            if requested && !frame_generation {
                eprintln!(
                    "Frame generation disabled: requires Windows, the FFX DLL and Vulkan 1.2 with timeline semaphores and four graphics/compute queues"
                );
            }
            let callback = Box::new(move |args: wgpu::hal::vulkan::CreateDeviceCallbackArgs| {
                if frame_generation {
                    let queue = &mut args.queue_create_infos[0];
                    *queue = queue.queue_priorities(&[1.0; 4]);
                }
                for &(name, ty, bits) in &optional {
                    if args.extensions.contains(&name) {
                        continue;
                    }
                    args.extensions.push(name);
                    // Same lifetime as the Anti-Lag node below.
                    let node = Box::leak(Box::new(OptionalFeatures {
                        ty,
                        next: args.create_info.p_next.cast_mut(),
                        bits,
                    }));
                    args.create_info.p_next = std::ptr::from_mut(node).cast();
                }
                if anti_lag {
                    args.extensions.push(ANTI_LAG);
                    // Lives for the program: one small allocation per device creation.
                    let features = Box::leak(Box::new(AntiLagFeatures {
                        s_type: ANTI_LAG_FEATURES,
                        p_next: args.create_info.p_next.cast_mut(),
                        anti_lag: vk::TRUE,
                    }));
                    args.create_info.p_next = std::ptr::from_mut(features).cast();
                }
            });
            // SAFETY: the callback only adds an extension and feature the adapter reported.
            let device = unsafe {
                hal.open_with_callback(
                    descriptor.required_features,
                    &descriptor.memory_hints,
                    Some(callback),
                )
            };
            match device {
                Ok(device) => (device, anti_lag, frame_generation, can_generate),
                Err(error) => {
                    eprintln!(
                        "Vulkan device with optional extensions failed ({error}); using the default path"
                    );
                    return None;
                }
            }
        };
        // SAFETY: the hal device was opened from this adapter with the requested features.
        let (device, queue) =
            match unsafe { adapter.create_device_from_hal(hal_device, &descriptor) } {
                Ok(pair) => pair,
                Err(error) => {
                    eprintln!("wgpu device from Vulkan failed ({error}); using the default path");
                    return None;
                }
            };
        let _ = CAPABILITIES.set(Capabilities {
            vulkan: true,
            frame_generation,
            generation_mode,
            probe_generation: editor && can_generate,
            anti_lag,
        });
        eprintln!(
            "Vulkan device created; Anti-Lag 2 extension {}",
            if anti_lag { "enabled" } else { "not available" }
        );
        Some(WgpuSetupExisting {
            instance,
            adapter,
            device,
            queue,
        })
    }

    // Each queried Vulkan feature struct has a standard header and one or two
    // VkBool32 fields. ash 0.38 predates EXT_shader_float8 and the KHR
    // promotion of compute shader derivatives.
    #[repr(C)]
    struct OptionalFeatures {
        ty: vk::StructureType,
        next: *mut c_void,
        bits: [u32; 2],
    }

    fn fsr_features(
        hal: &wgpu::hal::vulkan::Adapter,
    ) -> Vec<(&'static CStr, vk::StructureType, [u32; 2])> {
        let raw = hal.shared_instance().raw_instance();
        let physical = hal.raw_physical_device();
        // SAFETY: handles are borrowed from the same adapter.
        let extensions =
            unsafe { raw.enumerate_device_extension_properties(physical) }.unwrap_or_default();
        let mut enabled = Vec::new();
        for (name, ty, bits) in [
            (
                c"VK_KHR_shader_integer_dot_product",
                vk::StructureType::PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
                [1, 0],
            ),
            (
                c"VK_KHR_compute_shader_derivatives",
                vk::StructureType::from_raw(1_000_201_000),
                [0, 1],
            ),
            (
                c"VK_KHR_cooperative_matrix",
                vk::StructureType::PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
                [1, 0],
            ),
            (
                c"VK_EXT_shader_float8",
                vk::StructureType::from_raw(1_000_567_000),
                [1, 1],
            ),
        ] {
            if !extensions
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(name))
                || (name == c"VK_EXT_shader_float8"
                    && !enabled
                        .iter()
                        .any(|&(n, _, _)| n == c"VK_KHR_cooperative_matrix"))
            {
                continue;
            }
            let mut node = OptionalFeatures {
                ty,
                next: std::ptr::null_mut(),
                bits: [0; 2],
            };
            let mut features = vk::PhysicalDeviceFeatures2 {
                p_next: std::ptr::from_mut(&mut node).cast(),
                ..Default::default()
            };
            // SAFETY: each listed type fits node, which lives through this query.
            unsafe { raw.get_physical_device_features2(physical, &mut features) };
            if (0..2).all(|i| node.bits[i] >= bits[i]) {
                enabled.push((name, ty, bits));
            }
        }
        enabled
    }

    /// Whether the adapter has `VK_AMD_anti_lag` with its `antiLag` feature.
    fn supports_anti_lag(hal: &wgpu::hal::vulkan::Adapter) -> bool {
        let raw = hal.shared_instance().raw_instance();
        let physical = hal.raw_physical_device();
        // SAFETY: valid instance and physical device handles owned by wgpu.
        let extensions =
            unsafe { raw.enumerate_device_extension_properties(physical) }.unwrap_or_default();
        if !extensions
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ANTI_LAG))
        {
            return false;
        }
        let mut anti_lag = AntiLagFeatures {
            s_type: ANTI_LAG_FEATURES,
            p_next: std::ptr::null_mut(),
            anti_lag: vk::FALSE,
        };
        let mut features = vk::PhysicalDeviceFeatures2 {
            p_next: std::ptr::from_mut(&mut anti_lag).cast(),
            ..Default::default()
        };
        // SAFETY: the chain holds one correctly typed struct that outlives the call; Vulkan 1.1
        // is required by wgpu's Vulkan backend.
        unsafe { raw.get_physical_device_features2(physical, &mut features) };
        anti_lag.anti_lag == vk::TRUE
    }

    /// Runs a future that wgpu resolves immediately on native backends.
    fn block_on<T>(future: impl Future<Output = T>) -> T {
        use std::sync::Arc;
        use std::task::{Context, Poll, Wake, Waker};
        struct Thread(std::thread::Thread);
        impl Wake for Thread {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
        }
        let mut future = std::pin::pin!(future);
        let waker = Waker::from(Arc::new(Thread(std::thread::current())));
        let mut context = Context::from_waker(&waker);
        loop {
            match future.as_mut().poll(&mut context) {
                Poll::Ready(value) => return value,
                Poll::Pending => std::thread::park(),
            }
        }
    }
}
