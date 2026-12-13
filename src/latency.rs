//! Frame pacing and the Vulkan Anti-Lag 2 markers.

use serde::{Deserialize, Serialize};
use std::{
    sync::OnceLock,
    time::{Duration, Instant},
};

static RUNNING: OnceLock<Settings> = OnceLock::new();

/// Records the settings this process started with (the editor shows "Applies on next start"
/// when the saved preferences differ). Call once before creating [`FramePacing`].
pub fn set_running(settings: Settings) {
    let _ = RUNNING.set(settings);
}

pub fn running() -> Option<Settings> {
    RUNNING.get().copied()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FpsCap {
    #[default]
    Off,
    Fps30,
    Fps60,
    Fps120,
    Fps144,
    Custom(u32),
}

impl FpsCap {
    pub fn fps(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Fps30 => 30,
            Self::Fps60 => 60,
            Self::Fps120 => 120,
            Self::Fps144 => 144,
            Self::Custom(fps) => fps.max(1),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub fps_cap: FpsCap,
    pub anti_lag: bool,
}

fn remaining(fps: u32, elapsed: Duration) -> Duration {
    if fps == 0 {
        Duration::ZERO
    } else {
        Duration::from_secs_f64(1.0 / f64::from(fps)).saturating_sub(elapsed)
    }
}

#[derive(Default)]
struct Limiter {
    last_start: Option<Instant>,
}

impl Limiter {
    fn wait(&mut self, fps: u32) {
        if let Some(last) = self.last_start {
            const SPIN_WINDOW: Duration = Duration::from_micros(500);
            let delay = remaining(fps, last.elapsed());
            if !delay.is_zero() {
                let deadline = Instant::now() + delay;
                let sleep = deadline
                    .saturating_duration_since(Instant::now())
                    .saturating_sub(SPIN_WINDOW);
                if !sleep.is_zero() {
                    std::thread::sleep(sleep);
                }
                while Instant::now() < deadline {
                    std::hint::spin_loop();
                }
            }
        }
        // Rebase after stalls so late frames never trigger a burst of catch-up frames.
        self.last_start = Some(Instant::now());
    }
}

/// One instance per device and root window. Call the hooks on the render thread.
pub struct FramePacing {
    fps: u32,
    limiter: Limiter,
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    driver: Option<vulkan::AntiLag>,
}

impl FramePacing {
    /// Uses the settings recorded with [`set_running`] (Off when none were recorded).
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_settings(device, running().unwrap_or_default())
    }

    pub fn with_settings(device: &wgpu::Device, settings: Settings) -> Self {
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = device;
        Self {
            fps: settings.fps_cap.fps(),
            limiter: Limiter::default(),
            #[cfg(any(target_os = "windows", target_os = "linux"))]
            driver: if crate::gpu::capabilities().anti_lag {
                vulkan::AntiLag::load(device, settings.anti_lag)
            } else {
                None
            },
        }
    }

    pub fn before_input(&mut self) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        if let Some(driver) = &mut self.driver
            && driver.before_input(self.fps)
        {
            return;
        }
        self.limiter.wait(self.fps);
    }

    /// Marks the PRESENT stage. Takes `&self` so it can run from `App::clear_color`.
    pub fn before_present(&self) {
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        if let Some(driver) = &self.driver {
            driver.before_present(self.fps);
        }
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod vulkan {
    use ash::vk;
    use std::{cell::Cell, ffi::c_void, ptr};
    use wgpu::hal::api::Vulkan;

    #[repr(i32)]
    enum Mode {
        On = 1,
        Off = 2,
    }

    #[repr(i32)]
    enum Stage {
        Input = 0,
        Present = 1,
    }

    #[repr(C)]
    struct VkAntiLagPresentationInfoAMD {
        s_type: vk::StructureType,
        p_next: *mut c_void,
        stage: Stage,
        frame_index: u64,
    }

    #[repr(C)]
    struct VkAntiLagDataAMD {
        s_type: vk::StructureType,
        p_next: *const c_void,
        mode: Mode,
        max_fps: u32,
        presentation: *const VkAntiLagPresentationInfoAMD,
    }

    type Update = unsafe extern "system" fn(vk::Device, *const VkAntiLagDataAMD);

    pub(super) struct AntiLag {
        device: wgpu::Device,
        update: Update,
        enabled: bool,
        frame_index: u64,
        pending_present: Cell<bool>,
    }

    impl AntiLag {
        pub(super) fn load(device: &wgpu::Device, enabled: bool) -> Option<Self> {
            // SAFETY: the guard keeps the Vulkan device alive for the symbol lookup.
            let hal = unsafe { device.as_hal::<Vulkan>() }?;
            let update = unsafe {
                hal.shared_instance()
                    .raw_instance()
                    .get_device_proc_addr(hal.raw_device().handle(), c"vkAntiLagUpdateAMD".as_ptr())
            }?;
            // SAFETY: this entry point has the signature and ABI defined by VK_AMD_anti_lag.
            let update =
                unsafe { std::mem::transmute::<unsafe extern "system" fn(), Update>(update) };
            Some(Self {
                device: device.clone(),
                update,
                enabled,
                frame_index: 0,
                pending_present: Cell::new(false),
            })
        }

        pub(super) fn before_input(&mut self, fps: u32) -> bool {
            if !self.enabled {
                if self.frame_index == 0 {
                    self.frame_index = 1;
                    self.mark(Mode::Off, 0, None);
                }
                return false;
            }
            self.frame_index += 1;
            let marked = self.mark(Mode::On, fps, Some(Stage::Input));
            self.pending_present.set(marked);
            marked
        }

        pub(super) fn before_present(&self, fps: u32) {
            if self.pending_present.take() {
                self.mark(Mode::On, fps, Some(Stage::Present));
            }
        }

        fn mark(&self, mode: Mode, fps: u32, stage: Option<Stage>) -> bool {
            let presentation = stage.map(|stage| VkAntiLagPresentationInfoAMD {
                s_type: vk::StructureType::from_raw(1_000_476_002),
                p_next: ptr::null_mut(),
                stage,
                frame_index: self.frame_index,
            });
            let data = VkAntiLagDataAMD {
                s_type: vk::StructureType::from_raw(1_000_476_001),
                p_next: ptr::null(),
                mode,
                max_fps: fps,
                presentation: presentation.as_ref().map_or(ptr::null(), ptr::from_ref),
            };
            // SAFETY: borrow the enabled Vulkan device for the call. Both ABI structs
            // are initialized and remain alive for its duration.
            let Some(hal) = (unsafe { self.device.as_hal::<Vulkan>() }) else {
                return false;
            };
            unsafe { (self.update)(hal.raw_device().handle(), &data) };
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_remaining_time_and_skips_overruns() {
        let target = Duration::from_nanos(16_666_667);
        assert_eq!(remaining(60, Duration::ZERO), target);
        assert_eq!(
            remaining(60, Duration::from_millis(5)),
            target - Duration::from_millis(5)
        );
        assert_eq!(remaining(60, Duration::from_millis(17)), Duration::ZERO);
        assert_eq!(remaining(0, Duration::ZERO), Duration::ZERO);
        assert_eq!(FpsCap::Custom(0).fps(), 1);
    }

    #[test]
    fn limiter_holds_the_target_interval() {
        let mut limiter = Limiter::default();
        limiter.wait(200);
        let start = Instant::now();
        for _ in 0..10 {
            limiter.wait(200);
        }
        // 10 intervals of 5 ms; sleeping and spinning never undershoot.
        assert!(start.elapsed() >= Duration::from_millis(49));
        // Uncapped never waits.
        let start = Instant::now();
        limiter.wait(0);
        assert!(start.elapsed() < Duration::from_millis(5));
    }

    #[test]
    #[ignore = "wall-clock benchmark"]
    fn benchmark_60_fps() {
        let mut limiter = Limiter::default();
        limiter.wait(60);
        let start = Instant::now();
        for _ in 0..120 {
            std::thread::sleep(Duration::from_millis(2));
            limiter.wait(60);
        }
        let mean_ms = start.elapsed().as_secs_f64() * 1000.0 / 120.0;
        println!("60 FPS cap over 120 frame intervals: {mean_ms:.3} ms mean");
    }
}
