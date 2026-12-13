//! Vulkan WSI. The wgpu surface is never configured and owns only the VkSurfaceKHR.
use super::Result;
use crate::latency::FramePacing;
use ash::{khr, vk};
use wgpu::hal::api::Vulkan;

struct Context {
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    wsi: khr::surface::Instance,
    swap: khr::swapchain::Device,
    // Keep the borrowed Vulkan handles and window alive until after cleanup.
    _surface: wgpu::Surface<'static>,
    owner: wgpu::Device,
}

pub(super) struct Presenter {
    chain: Option<Chain>,
    gpu: std::rc::Rc<Context>,
    format: vk::SurfaceFormatKHR,
    mode: vk::PresentModeKHR,
    dirty: bool,
    pub(super) generate: bool,
}

impl Presenter {
    pub(super) fn new(
        surface: wgpu::Surface<'static>,
        device: &wgpu::Device,
        vsync: bool,
    ) -> Result<Self> {
        // SAFETY: retain the surface and device, never destroy their raw handles.
        let (gpu, formats, modes) = unsafe {
            let hal = device.as_hal::<Vulkan>().ok_or("expected Vulkan device")?;
            let shared = hal.shared_instance();
            let instance = shared.raw_instance();
            let wsi = khr::surface::Instance::new(shared.entry(), instance);
            let raw = surface
                .as_hal::<Vulkan>()
                .ok_or("expected Vulkan surface")?
                .raw_handle();
            let physical = hal.raw_physical_device();
            let family = hal.queue_family_index();
            if !wsi.get_physical_device_surface_support(physical, family, raw)? {
                return Err("wgpu graphics queue cannot present to this window".into());
            }
            let formats = wsi.get_physical_device_surface_formats(physical, raw)?;
            let modes = wsi.get_physical_device_surface_present_modes(physical, raw)?;
            let gpu = Context {
                device: hal.raw_device().clone(),
                queue: hal.raw_queue(),
                family,
                physical,
                surface: raw,
                wsi,
                swap: khr::swapchain::Device::new(instance, hal.raw_device()),
                _surface: surface,
                owner: device.clone(),
            };
            (gpu, formats, modes)
        };
        let format = formats
            .into_iter()
            .find(|f| {
                f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
                    && matches!(
                        f.format,
                        vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
                    )
            })
            .ok_or("native presentation needs an 8-bit RGBA or BGRA UNORM surface")?;
        let mode = present_mode(vsync, &modes);
        eprintln!("Native Vulkan presentation: {:?}, {mode:?}", format.format);
        Ok(Self {
            chain: None,
            gpu: std::rc::Rc::new(gpu),
            format,
            mode,
            dirty: true,
            generate: crate::gpu::capabilities().frame_generation,
        })
    }

    pub(super) fn format(&self) -> wgpu::TextureFormat {
        if self.format.format == vk::Format::B8G8R8A8_UNORM {
            wgpu::TextureFormat::Bgra8Unorm
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        }
    }

    pub(super) fn target(
        &mut self,
        size: [u32; 2],
        ready: bool,
    ) -> Result<Option<(&wgpu::Texture, Option<&wgpu::Texture>)>> {
        let generate = self.generate && ready;
        if self
            .chain
            .as_ref()
            .is_some_and(|c| c.ui().is_some() != generate)
        {
            self.dirty = true;
        }
        if self.dirty || self.chain.as_ref().is_none_or(|c| c.size != size) {
            let g = &self.gpu;
            // SAFETY: physical device and surface belong to the same live instance.
            let caps = unsafe {
                g.wsi
                    .get_physical_device_surface_capabilities(g.physical, g.surface)?
            };
            if !caps
                .supported_usage_flags
                .contains(vk::ImageUsageFlags::TRANSFER_DST)
            {
                return Err("swapchain images cannot be transfer destinations".into());
            }
            let extent = if caps.current_extent.width == u32::MAX {
                vk::Extent2D {
                    width: size[0].clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                    height: size[1]
                        .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
                }
            } else {
                caps.current_extent
            };
            if extent.width == 0 || extent.height == 0 {
                return Ok(None);
            }
            let mut count = caps.min_image_count.max(3);
            if caps.max_image_count != 0 {
                count = count.min(caps.max_image_count);
            }
            let alpha = [
                vk::CompositeAlphaFlagsKHR::OPAQUE,
                vk::CompositeAlphaFlagsKHR::INHERIT,
                vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
                vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            ]
            .into_iter()
            .find(|a| caps.supported_composite_alpha.contains(*a))
            .ok_or("missing composite alpha mode")?;
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(g.surface)
                .min_image_count(count)
                .image_format(self.format.format)
                .image_color_space(self.format.color_space)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(alpha)
                .present_mode(self.mode)
                .clipped(true);
            self.chain = None;
            self.chain = Some(
                match Chain::new(g.clone(), size, self.format(), &info, generate) {
                    Err(error) if generate => {
                        eprintln!("Frame generation disabled: {error}");
                        self.generate = false;
                        Chain::new(g.clone(), size, self.format(), &info, false)?
                    }
                    result => result?,
                },
            );
            self.dirty = false;
        }
        Ok(self.chain.as_ref().map(|c| (&c.target, c.ui())))
    }

    pub(super) fn present(
        &mut self,
        pacing: &FramePacing,
        #[cfg(windows)] inputs: Option<&crate::render::fsr3::GenerationInputs>,
    ) -> Result<()> {
        let chain = self.chain.as_mut().expect("target prepared before present");
        self.dirty = match chain.copy_present(
            pacing,
            #[cfg(windows)]
            inputs,
        ) {
            Ok(suboptimal) => suboptimal,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => true,
            Err(e) if chain.ui().is_some() => {
                eprintln!("Frame generation disabled after presentation error: {e}");
                self.generate = false;
                true
            }
            Err(e) => return Err(e.into()),
        };
        Ok(())
    }
}

fn present_mode(vsync: bool, modes: &[vk::PresentModeKHR]) -> vk::PresentModeKHR {
    use vk::PresentModeKHR as Mode;
    if vsync {
        return Mode::FIFO;
    }
    [Mode::IMMEDIATE, Mode::MAILBOX]
        .into_iter()
        .find(|m| modes.contains(m))
        .unwrap_or(Mode::FIFO)
}

// One outstanding copy. wgpu can submit the next frame before the CPU waits
// to recycle the copy command buffer. Queue order and wgpu's COPY_SRC -> render
// barrier protect the source against overwrites.
struct Chain {
    gpu: std::rc::Rc<Context>,
    size: [u32; 2],
    target: wgpu::Texture,
    #[cfg(windows)]
    generation: Option<crate::render::fsr3::Generation>,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    done: Vec<vk::Semaphore>,
    acquired: vk::Semaphore,
    fence: vk::Fence,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
}

impl Chain {
    fn ui(&self) -> Option<&wgpu::Texture> {
        #[cfg(windows)]
        {
            self.generation.as_ref().map(|fg| &fg.ui)
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    fn new(
        gpu: std::rc::Rc<Context>,
        size: [u32; 2],
        format: wgpu::TextureFormat,
        info: &vk::SwapchainCreateInfoKHR<'_>,
        generate: bool,
    ) -> Result<Self> {
        let desc = wgpu::TextureDescriptor {
            label: Some("Native game composite"),
            size: wgpu::Extent3d {
                width: info.image_extent.width,
                height: info.image_extent.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        };
        let target = gpu.owner.create_texture(&desc);
        #[cfg(windows)]
        let generation = if generate {
            Some(crate::render::fsr3::Generation::new(
                &gpu.owner,
                info,
                gpu.owner.create_texture(&desc),
            )?)
        } else {
            None
        };
        let mut c = Self {
            #[cfg(windows)]
            generation,
            gpu,
            size,
            target,
            swapchain: vk::SwapchainKHR::null(),
            images: vec![],
            done: vec![],
            acquired: vk::Semaphore::null(),
            fence: vk::Fence::null(),
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
        };
        let g = &c.gpu;
        let d = &g.device;
        // SAFETY: same device and queue family throughout. Drop also handles partial initialization.
        unsafe {
            if generate {
                #[cfg(windows)]
                {
                    c.images = c.generation.as_ref().unwrap().images()?;
                }
            } else {
                c.swapchain = g.swap.create_swapchain(info, None)?;
                c.images = g.swap.get_swapchain_images(c.swapchain)?;
            }
            for _ in &c.images {
                c.done.push(d.create_semaphore(&Default::default(), None)?);
            }
            c.acquired = d.create_semaphore(&Default::default(), None)?;
            c.fence = d.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )?;
            c.pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(g.family),
                None,
            )?;
            c.cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(c.pool)
                    .command_buffer_count(1),
            )?[0];
        }
        Ok(c)
    }

    fn copy_present(
        &mut self,
        pacing: &FramePacing,
        #[cfg(windows)] inputs: Option<&crate::render::fsr3::GenerationInputs>,
    ) -> std::result::Result<bool, vk::Result> {
        let g = &self.gpu;
        let d = &g.device;
        // SAFETY: only the event loop submits to this queue. The fence covers the previous
        // acquire wait and pool use. Each present wait is consumed before that image returns.
        unsafe {
            d.wait_for_fences(&[self.fence], true, u64::MAX)?;

            d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
            d.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            let ordinary = || {
                g.swap.acquire_next_image(
                    self.swapchain,
                    u64::MAX,
                    self.acquired,
                    vk::Fence::null(),
                )
            };
            #[cfg(windows)]
            let (index, suboptimal) = if let Some(fg) = &mut self.generation {
                fg.prepare(self.cmd, inputs.ok_or(vk::Result::ERROR_UNKNOWN)?)
                    .map_err(|why| {
                        eprintln!("FFX: {why}");
                        vk::Result::ERROR_UNKNOWN
                    })?;
                fg.acquire(self.acquired)?
            } else {
                ordinary()?
            };
            #[cfg(not(windows))]
            let (index, suboptimal) = ordinary()?;
            self.record_copy(
                *self
                    .images
                    .get(index as usize)
                    .ok_or(vk::Result::ERROR_UNKNOWN)?,
            );
            d.end_command_buffer(self.cmd)?;
            let done = [self.done[index as usize]];
            let acquire = [self.acquired];
            let cmds = [self.cmd];
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&acquire)
                .wait_dst_stage_mask(&[vk::PipelineStageFlags::TRANSFER])
                .command_buffers(&cmds)
                .signal_semaphores(&done);
            d.reset_fences(&[self.fence])?;
            d.queue_submit(g.queue, &[submit], self.fence)?;
            #[cfg(windows)]
            if let Some(fg) = &self.generation {
                return fg
                    .present(g.queue, &done, index, pacing)
                    .map(|resized| resized || suboptimal);
            }
            let chains = [self.swapchain];
            let indices = [index];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&done)
                .swapchains(&chains)
                .image_indices(&indices);
            pacing.before_present();
            let resized = g.swap.queue_present(g.queue, &present)?;
            Ok(resized || suboptimal)
        }
    }

    fn record_copy(&self, image: vk::Image) {
        use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};
        let d = &self.gpu.device;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let barrier = vk::ImageMemoryBarrier::default()
            .image(image)
            .subresource_range(range)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        let layer = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let copy = vk::ImageCopy::default()
            .src_subresource(layer)
            .dst_subresource(layer)
            .extent(vk::Extent3D {
                width: self.target.width(),
                height: self.target.height(),
                depth: 1,
            });
        // SAFETY: target is kept alive through queue idle and transitioned by paint.
        // The acquired image is fully overwritten and matches target format and extent.
        unsafe {
            let source = self
                .target
                .as_hal::<Vulkan>()
                .expect("Vulkan target")
                .raw_handle();
            d.cmd_pipeline_barrier(
                self.cmd,
                Stage::TRANSFER,
                Stage::TRANSFER,
                Default::default(),
                &[],
                &[],
                &[barrier
                    .old_layout(Layout::UNDEFINED)
                    .new_layout(Layout::TRANSFER_DST_OPTIMAL)
                    .dst_access_mask(Access::TRANSFER_WRITE)],
            );
            d.cmd_copy_image(
                self.cmd,
                source,
                Layout::TRANSFER_SRC_OPTIMAL,
                image,
                Layout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
            d.cmd_pipeline_barrier(
                self.cmd,
                Stage::TRANSFER,
                if self.ui().is_some() {
                    Stage::ALL_COMMANDS
                } else {
                    Stage::BOTTOM_OF_PIPE
                },
                Default::default(),
                &[],
                &[],
                &[barrier
                    .old_layout(Layout::TRANSFER_DST_OPTIMAL)
                    // FFX consumes the replacement buffer as a shader input.
                    .new_layout(if self.ui().is_some() {
                        Layout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        Layout::PRESENT_SRC_KHR
                    })
                    .dst_access_mask(if self.ui().is_some() {
                        Access::SHADER_READ
                    } else {
                        Access::empty()
                    })
                    .src_access_mask(Access::TRANSFER_WRITE)],
            );
        }
    }
}

impl Drop for Chain {
    fn drop(&mut self) {
        let g = &self.gpu;
        // SAFETY: stop all uses before destroying owned objects. Vulkan destroy
        // calls accept null handles on partial initialization.
        unsafe {
            let _ = g.device.queue_wait_idle(g.queue);
            #[cfg(windows)]
            drop(self.generation.take());
            g.device.destroy_command_pool(self.pool, None);
            g.device.destroy_fence(self.fence, None);
            g.device.destroy_semaphore(self.acquired, None);
            for &sem in &self.done {
                g.device.destroy_semaphore(sem, None);
            }
            g.swap.destroy_swapchain(self.swapchain, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vsync_and_fallback_order() {
        use vk::PresentModeKHR as Mode;
        let modes = [Mode::FIFO, Mode::MAILBOX, Mode::IMMEDIATE];
        assert_eq!(present_mode(true, &modes), Mode::FIFO);
        assert_eq!(present_mode(false, &modes), Mode::IMMEDIATE);
        assert_eq!(present_mode(false, &modes[..2]), Mode::MAILBOX);
        assert_eq!(present_mode(false, &modes[..1]), Mode::FIFO);
    }
}
