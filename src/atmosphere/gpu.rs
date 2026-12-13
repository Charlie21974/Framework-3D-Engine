//! The atmosphere's GPU resources: sky LUTs, cloud noise and targets, the sky draw and the
//! bind group scene shading samples.

use crate::render::{DEPTH_FORMAT, HDR_FORMAT, HookFrame, SkyLighting, ViewportHook};

use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu::wgpu;
use glam::{Mat4, Vec3};

use super::model::{Model, luminance};

const LUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const NOISE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const TRANSMITTANCE_SIZE: [u32; 2] = [256, 64];
const MULTISCATTER_SIZE: [u32; 2] = [32, 32];
const SKY_VIEW_SIZE: [u32; 2] = [256, 128];
const BASE_NOISE_SIZE: u32 = 128;
const DETAIL_NOISE_SIZE: u32 = 32;
const WEATHER_SIZE: u32 = 256;
const SHADOW_SIZE: u32 = 256;
/// World extent of the cloud shadow map in metres, centred on the camera.
const SHADOW_EXTENT: f32 = 4000.0;
/// Wind offsets wrap at the weather tile, a multiple of every noise tile in clouds.wgsl.
const WIND_WRAP: f32 = 70_000.0;
const SUN_ANGULAR_RADIUS: f32 = 0.004_675;
const MOON_ANGULAR_RADIUS: f32 = 0.0045;
/// Full moon illuminance relative to the sun. The real ratio is about 2.5e-6; this is
/// raised so moonlit scenes read under the limited night exposure.
const MOON_ILLUMINANCE: f32 = 0.004;
const MOON_TINT: Vec3 = Vec3::new(0.82, 0.9, 1.0);
/// Smallest sun movement (radians) that recomputes the sky-view LUT.
const SKY_EPSILON: f32 = 0.000_9;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct FrameUniform {
    inverse_view_projection: [[f32; 4]; 4],
    previous_view_projection: [[f32; 4]; 4],
    celestial: [[f32; 4]; 4],
    eye: [f32; 4],
    sun: [f32; 4],
    sun_illuminance: [f32; 4],
    moon: [f32; 4],
    moon_illuminance: [f32; 4],
    light: [f32; 4],
    light_top: [f32; 4],
    rayleigh: [f32; 4],
    mie: [f32; 4],
    ozone: [f32; 4],
    planet: [f32; 4],
    ground_albedo: [f32; 4],
    clouds: [f32; 4],
    cloud_motion: [f32; 4],
    cloud_shadow_map: [f32; 4],
    fog: [f32; 4],
    size: [f32; 4],
}

struct CloudTargets {
    size: [u32; 2],
    march: wgpu::BindGroup,
    resolve: [wgpu::BindGroup; 2],
}

struct Layouts {
    transmittance: wgpu::BindGroupLayout,
    multiscatter: wgpu::BindGroupLayout,
    sky_view: wgpu::BindGroupLayout,
    lighting: wgpu::BindGroupLayout,
    noise: wgpu::BindGroupLayout,
    march: wgpu::BindGroupLayout,
    resolve: wgpu::BindGroupLayout,
    shadow: wgpu::BindGroupLayout,
    scene: wgpu::BindGroupLayout,
}

struct Pipelines {
    transmittance: wgpu::ComputePipeline,
    multiscatter: wgpu::ComputePipeline,
    sky_view: wgpu::ComputePipeline,
    lighting: wgpu::ComputePipeline,
    base_noise: wgpu::ComputePipeline,
    detail_noise: wgpu::ComputePipeline,
    weather: wgpu::ComputePipeline,
    march: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    shadow: wgpu::ComputePipeline,
    sky: Vec<(u32, wgpu::RenderPipeline)>,
}

struct Samplers {
    clamp: wgpu::Sampler,
    wrap: wgpu::Sampler,
    noise: wgpu::Sampler,
}

struct Views {
    transmittance: wgpu::TextureView,
    multiscatter: wgpu::TextureView,
    sky_view: wgpu::TextureView,
    base: wgpu::TextureView,
    detail: wgpu::TextureView,
    weather: wgpu::TextureView,
    shadow: wgpu::TextureView,
}

struct Groups {
    transmittance: wgpu::BindGroup,
    multiscatter: wgpu::BindGroup,
    sky_view: wgpu::BindGroup,
    lighting: wgpu::BindGroup,
    noise: wgpu::BindGroup,
    shadow: wgpu::BindGroup,
}

pub struct Atmosphere {
    frame: wgpu::Buffer,
    lighting: wgpu::Buffer,
    samplers: Samplers,
    views: Views,
    layouts: Layouts,
    pipelines: Pipelines,
    groups: Groups,
    clouds: Option<CloudTargets>,
    scene_groups: [wgpu::BindGroup; 2],
    parity: usize,
    noise_ready: bool,
    model_key: Option<[f32; 4]>,
    sky_key: Option<[f32; 11]>,
    history_valid: bool,
    previous_view_projection: Mat4,
    wind_offset: [f32; 2],
    frame_index: u32,
    forward: wgpu::BindGroup,
    shadow_map: [f32; 4],
    readback: wgpu::Buffer,
    output: SkyLighting,
    samples: u32,
    last_time: f32,
}

impl Atmosphere {
    pub fn new(
        device: &wgpu::Device,
        frame_layout: &wgpu::BindGroupLayout,
        environment_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Atmosphere frame"),
            size: std::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lighting = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Atmosphere sky lighting"),
            size: 9 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let sampler = |label, repeat_u: bool, repeat_vw: bool| {
            let mode = |repeat: bool| {
                if repeat {
                    wgpu::AddressMode::Repeat
                } else {
                    wgpu::AddressMode::ClampToEdge
                }
            };
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: mode(repeat_u),
                address_mode_v: mode(repeat_vw),
                address_mode_w: mode(repeat_vw),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            })
        };
        let samplers = Samplers {
            clamp: sampler("Atmosphere clamp", false, false),
            wrap: sampler("Atmosphere azimuth wrap", true, false),
            noise: sampler("Cloud noise", true, true),
        };
        let storage_2d = |label, [width, height]: [u32; 2], format| {
            texture(
                device,
                label,
                [width, height, 1],
                wgpu::TextureDimension::D2,
                format,
                1,
            )
        };
        let views = Views {
            transmittance: storage_2d("Transmittance LUT", TRANSMITTANCE_SIZE, LUT_FORMAT),
            multiscatter: storage_2d("Multiple scattering LUT", MULTISCATTER_SIZE, LUT_FORMAT),
            sky_view: storage_2d("Sky-view LUT", SKY_VIEW_SIZE, LUT_FORMAT),
            base: texture(
                device,
                "Cloud base noise",
                [BASE_NOISE_SIZE; 3],
                wgpu::TextureDimension::D3,
                NOISE_FORMAT,
                1,
            ),
            detail: texture(
                device,
                "Cloud detail noise",
                [DETAIL_NOISE_SIZE; 3],
                wgpu::TextureDimension::D3,
                NOISE_FORMAT,
                1,
            ),
            weather: storage_2d("Cloud weather map", [WEATHER_SIZE; 2], NOISE_FORMAT),
            shadow: storage_2d("Cloud shadow map", [SHADOW_SIZE; 2], NOISE_FORMAT),
        };
        let layouts = Layouts::new(device);
        let pipelines = Pipelines::new(
            device,
            &layouts,
            frame_layout,
            HDR_FORMAT,
            DEPTH_FORMAT,
            &[1, 4],
        );
        // Group 2 has the same two filterable views and sampler as the HDRI path.
        let forward = bind_group(
            device,
            "Sky view and cloud shadow",
            environment_layout,
            &[
                (0, view(&views.sky_view)),
                (1, wgpu::BindingResource::Sampler(&samplers.wrap)),
                (2, view(&views.shadow)),
            ],
        );
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sky SH readback"),
            size: lighting.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let groups = Groups::new(device, &layouts, &views, &samplers, &frame, &lighting);
        let scene_groups = std::array::from_fn(|_| {
            scene_group(
                device,
                &layouts.scene,
                &views,
                &views.shadow,
                &samplers,
                &frame,
                &lighting,
            )
        });
        Self {
            frame,
            lighting,
            samplers,
            views,
            layouts,
            pipelines,
            groups,
            clouds: None,
            scene_groups,
            parity: 0,
            noise_ready: false,
            model_key: None,
            sky_key: None,
            history_valid: false,
            previous_view_projection: Mat4::IDENTITY,
            wind_offset: [0.0; 2],
            frame_index: 0,
            forward,
            shadow_map: [0.; 4],
            readback,
            output: SkyLighting {
                sun_transmittance: Vec3::ONE,
                ambient_sh: [Vec3::ZERO; 9],
            },
            samples: 1,
            last_time: 0.,
        }
    }

    fn update(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera: &HookFrame) {
        let settings = camera.sky;
        let dt = camera.time - self.last_time;
        self.last_time = camera.time;
        self.samples = camera.sample_count;
        let clouds_on = settings.clouds.enabled && settings.clouds.coverage > 0.0;

        let model = Model::earth(settings.haze, Vec3::splat(0.3));
        let time = settings.time_of_day;
        let altitude = (camera.eye.y.max(0.0) + 2.0) * 0.001;
        let sun = camera.sun_direction;
        let moon = time.moon_direction();
        let sun_top = camera.sun_color * camera.sun_intensity;
        let moon_top = MOON_TINT * MOON_ILLUMINANCE * time.moon_illumination();
        self.output.sun_transmittance =
            model.light_transmittance(altitude, sun, SUN_ANGULAR_RADIUS);
        let sun_ground = sun_top * self.output.sun_transmittance;
        let moon_ground = moon_top * model.light_transmittance(altitude, moon, MOON_ANGULAR_RADIUS);
        let (light, light_top, visible) = if luminance(sun_ground) >= luminance(moon_ground) {
            (sun, sun_top, luminance(sun_ground) > 1e-5)
        } else {
            (moon, moon_top, luminance(moon_ground) > 1e-7)
        };

        // Wind blows toward `wind_direction`, measured clockwise from north (-Z).
        let heading = (settings.clouds.wind_direction + time.north).to_radians();
        let wind = glam::Vec2::new(heading.sin(), -heading.cos())
            * settings.clouds.wind_speed
            * dt.clamp(0.0, 0.25);
        self.wind_offset = [
            (self.wind_offset[0] + wind.x).rem_euclid(WIND_WRAP),
            (self.wind_offset[1] + wind.y).rem_euclid(WIND_WRAP),
        ];

        if clouds_on {
            self.ensure_cloud_targets(device, camera.size, settings.clouds.quality.divisor());
        }
        let cloud_size = self.clouds.as_ref().map_or([1, 1], |targets| targets.size);

        let shadow_center = (glam::Vec2::new(camera.eye.x, camera.eye.z)
            / (SHADOW_EXTENT / SHADOW_SIZE as f32))
            .round()
            * (SHADOW_EXTENT / SHADOW_SIZE as f32);
        let uniform = FrameUniform {
            inverse_view_projection: camera.view_projection.inverse().to_cols_array_2d(),
            previous_view_projection: self.previous_view_projection.to_cols_array_2d(),
            celestial: Mat4::from_mat3(time.celestial_frame()).to_cols_array_2d(),
            eye: camera.eye.extend(altitude).to_array(),
            sun: sun.extend(SUN_ANGULAR_RADIUS.cos()).to_array(),
            sun_illuminance: sun_top.extend(1.0).to_array(),
            moon: moon.extend(time.moon_illumination()).to_array(),
            moon_illuminance: moon_top.extend(MOON_ANGULAR_RADIUS.cos()).to_array(),
            light: light.extend(f32::from(visible)).to_array(),
            light_top: light_top.extend(0.0).to_array(),
            rayleigh: model
                .rayleigh_scattering
                .extend(model.rayleigh_scale_height)
                .to_array(),
            mie: [
                model.mie_scattering,
                model.mie_absorption,
                model.mie_scale_height,
                model.mie_g,
            ],
            ozone: model.ozone_absorption.extend(model.ozone_center).to_array(),
            planet: [
                model.bottom_radius,
                model.top_radius,
                model.ozone_half_width,
                settings.night_sky,
            ],
            ground_albedo: model.ground_albedo.extend(0.0).to_array(),
            clouds: [
                settings.clouds.coverage,
                settings.clouds.density,
                settings.clouds.altitude,
                settings.clouds.thickness,
            ],
            cloud_motion: [self.wind_offset[0], self.wind_offset[1], wind.x, wind.y],
            cloud_shadow_map: [
                shadow_center.x,
                shadow_center.y,
                SHADOW_EXTENT,
                f32::from(clouds_on && settings.clouds.shadows),
            ],
            fog: [
                settings.fog_density,
                settings.fog_falloff,
                if self.history_valid { 0.9 } else { 0.0 },
                (self.frame_index % 1024) as f32,
            ],
            size: [
                cloud_size[0] as f32,
                cloud_size[1] as f32,
                f32::from(clouds_on),
                0.0,
            ],
        };
        self.shadow_map = uniform.cloud_shadow_map;
        queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&uniform));
        let model_key = [
            settings.haze,
            model.ground_albedo.x,
            model.bottom_radius,
            model.top_radius,
        ];
        let model_changed = self.model_key != Some(model_key);
        let sky_key = [
            sun.x,
            sun.y,
            sun.z,
            moon.x,
            moon.y,
            moon.z,
            moon_top.x,
            sun_top.x,
            sun_top.y,
            sun_top.z,
            (altitude * 1000.0).round(),
        ];
        let sky_changed = model_changed
            || self.sky_key.as_ref().is_none_or(|previous| {
                previous
                    .iter()
                    .zip(&sky_key)
                    .any(|(a, b)| (a - b).abs() > SKY_EPSILON)
            });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Atmosphere"),
        });
        if clouds_on && !self.noise_ready {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Cloud noise generation"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.groups.noise, &[]);
            pass.set_pipeline(&self.pipelines.base_noise);
            pass.dispatch_workgroups(
                BASE_NOISE_SIZE / 4,
                BASE_NOISE_SIZE / 4,
                BASE_NOISE_SIZE / 4,
            );
            pass.set_pipeline(&self.pipelines.detail_noise);
            pass.dispatch_workgroups(
                DETAIL_NOISE_SIZE / 4,
                DETAIL_NOISE_SIZE / 4,
                DETAIL_NOISE_SIZE / 4,
            );
            pass.set_pipeline(&self.pipelines.weather);
            pass.dispatch_workgroups(WEATHER_SIZE / 8, WEATHER_SIZE / 8, 1);
            self.noise_ready = true;
        }
        if sky_changed {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Sky LUTs"),
                timestamp_writes: None,
            });
            if model_changed {
                pass.set_pipeline(&self.pipelines.transmittance);
                pass.set_bind_group(0, &self.groups.transmittance, &[]);
                dispatch_2d(&mut pass, TRANSMITTANCE_SIZE);
                pass.set_pipeline(&self.pipelines.multiscatter);
                pass.set_bind_group(0, &self.groups.multiscatter, &[]);
                dispatch_2d(&mut pass, MULTISCATTER_SIZE);
            }
            {
                pass.set_pipeline(&self.pipelines.sky_view);
                pass.set_bind_group(0, &self.groups.sky_view, &[]);
                dispatch_2d(&mut pass, SKY_VIEW_SIZE);
            }
            pass.set_pipeline(&self.pipelines.lighting);
            pass.set_bind_group(0, &self.groups.lighting, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            self.model_key = Some(model_key);
            self.sky_key = Some(sky_key);
            drop(pass);
            encoder.copy_buffer_to_buffer(
                &self.lighting,
                0,
                &self.readback,
                0,
                self.lighting.size(),
            );
            queue.submit([encoder.finish()]);
            self.read_sh(device);
            if !clouds_on {
                self.history_valid = false;
                return;
            }
            encoder = device.create_command_encoder(&Default::default());
        }
        if clouds_on && let Some(targets) = &self.clouds {
            let next = 1 - self.parity;
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Volumetric clouds"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.march);
            pass.set_bind_group(0, &targets.march, &[]);
            dispatch_2d(&mut pass, targets.size);
            pass.set_pipeline(&self.pipelines.resolve);
            pass.set_bind_group(0, &targets.resolve[next], &[]);
            dispatch_2d(&mut pass, targets.size);
            if settings.clouds.shadows {
                pass.set_pipeline(&self.pipelines.shadow);
                pass.set_bind_group(0, &self.groups.shadow, &[]);
                dispatch_2d(&mut pass, [SHADOW_SIZE; 2]);
            }
            drop(pass);
            self.parity = next;
            self.history_valid = true;
        } else {
            self.history_valid = false;
        }
        if clouds_on {
            queue.submit([encoder.finish()]);
        }
        self.previous_view_projection = camera.view_projection;
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    // The renderer consumes this frame's coefficients synchronously. Only map on LUT changes.
    fn read_sh(&mut self, device: &wgpu::Device) {
        let slice = self.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("sky projection");
        rx.recv().expect("sky readback").expect("sky mapping");
        {
            let data = slice.get_mapped_range();
            for (coefficient, value) in self
                .output
                .ambient_sh
                .iter_mut()
                .zip(bytemuck::cast_slice::<u8, [f32; 4]>(&data))
            {
                *coefficient = Vec3::from_slice(value);
            }
        }
        self.readback.unmap();
    }

    fn ensure_cloud_targets(&mut self, device: &wgpu::Device, size: [u32; 2], divisor: u32) {
        let size = size.map(|side| side.div_ceil(divisor).max(1));
        if self
            .clouds
            .as_ref()
            .is_some_and(|targets| targets.size == size)
        {
            return;
        }
        let target = |label, format| {
            texture(
                device,
                label,
                [size[0], size[1], 1],
                wgpu::TextureDimension::D2,
                format,
                1,
            )
        };
        let current = target("Cloud raymarch", LUT_FORMAT);
        let depth = target("Cloud distance", wgpu::TextureFormat::R32Float);
        let resolved: [wgpu::TextureView; 2] =
            std::array::from_fn(|_| target("Cloud history", LUT_FORMAT));
        let common = |binding| -> (u32, wgpu::BindingResource<'_>) {
            match binding {
                0 => (0, self.frame.as_entire_binding()),
                1 => (1, self.lighting.as_entire_binding()),
                2 => (2, view(&self.views.transmittance)),
                3 => (3, view(&self.views.sky_view)),
                4 => (4, view(&self.views.base)),
                5 => (5, view(&self.views.detail)),
                6 => (6, view(&self.views.weather)),
                7 => (7, sampler(&self.samplers.noise)),
                8 => (8, sampler(&self.samplers.clamp)),
                _ => (9, sampler(&self.samplers.wrap)),
            }
        };
        let mut march_entries: Vec<_> = (0..=9).map(common).collect();
        march_entries.push((16, view(&current)));
        march_entries.push((17, view(&depth)));
        let march = bind_group(device, "Cloud march", &self.layouts.march, &march_entries);
        let resolve = std::array::from_fn(|index| {
            bind_group(
                device,
                "Cloud temporal resolve",
                &self.layouts.resolve,
                &[
                    common(0),
                    common(8),
                    (10, view(&current)),
                    (11, view(&depth)),
                    (12, view(&resolved[1 - index])),
                    (18, view(&resolved[index])),
                ],
            )
        });
        self.scene_groups = std::array::from_fn(|index| {
            scene_group(
                device,
                &self.layouts.scene,
                &self.views,
                &resolved[index],
                &self.samplers,
                &self.frame,
                &self.lighting,
            )
        });
        self.clouds = Some(CloudTargets {
            size,
            march,
            resolve,
        });
        self.history_valid = false;
    }
}

impl ViewportHook for Atmosphere {
    fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &HookFrame) {
        self.update(device, queue, frame);
    }
    fn lighting(&self) -> Option<SkyLighting> {
        Some(self.output)
    }
    fn sky_environment(&self) -> Option<(&wgpu::BindGroup, [f32; 4])> {
        Some((&self.forward, self.shadow_map))
    }
    fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        let (_, pipeline) = self
            .pipelines
            .sky
            .iter()
            .find(|(count, _)| *count == self.samples)
            .expect("supported viewport samples");
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, &self.scene_groups[self.parity], &[]);
        pass.draw(0..3, 0..1);
    }
}
impl Layouts {
    fn new(device: &wgpu::Device) -> Self {
        let compute = wgpu::ShaderStages::COMPUTE;
        let uniform = |binding| {
            entry(
                binding,
                compute,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            )
        };
        let storage_buffer = |binding, read_only, visibility| {
            entry(
                binding,
                visibility,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            )
        };
        let sampled = |binding, dimension, visibility| {
            entry(
                binding,
                visibility,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: dimension,
                    multisampled: false,
                },
            )
        };
        let tex = |binding| sampled(binding, wgpu::TextureViewDimension::D2, compute);
        let samp = |binding| {
            entry(
                binding,
                compute,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            )
        };
        let store = |binding, format, dimension| {
            entry(
                binding,
                compute,
                wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format,
                    view_dimension: dimension,
                },
            )
        };
        let d2 = wgpu::TextureViewDimension::D2;
        let d3 = wgpu::TextureViewDimension::D3;
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let scene_texture = |binding| sampled(binding, d2, fragment);
        let scene_sampler = |binding| {
            entry(
                binding,
                fragment,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            )
        };
        Self {
            transmittance: layout(
                "Transmittance LUT pass",
                &[uniform(0), store(7, LUT_FORMAT, d2)],
            ),
            multiscatter: layout(
                "Multiple scattering LUT pass",
                &[
                    uniform(0),
                    tex(1),
                    tex(2),
                    samp(5),
                    store(8, LUT_FORMAT, d2),
                ],
            ),
            sky_view: layout(
                "Sky-view LUT pass",
                &[
                    uniform(0),
                    tex(1),
                    tex(2),
                    samp(5),
                    store(9, LUT_FORMAT, d2),
                ],
            ),
            lighting: layout(
                "Sky lighting pass",
                &[
                    uniform(0),
                    tex(3),
                    samp(6),
                    storage_buffer(10, false, compute),
                ],
            ),
            noise: layout(
                "Cloud noise generation",
                &[
                    store(13, NOISE_FORMAT, d3),
                    store(14, NOISE_FORMAT, d3),
                    store(15, NOISE_FORMAT, d2),
                ],
            ),
            march: layout(
                "Cloud march",
                &[
                    uniform(0),
                    storage_buffer(1, true, compute),
                    tex(2),
                    tex(3),
                    sampled(4, d3, compute),
                    sampled(5, d3, compute),
                    tex(6),
                    samp(7),
                    samp(8),
                    samp(9),
                    store(16, LUT_FORMAT, d2),
                    store(17, wgpu::TextureFormat::R32Float, d2),
                ],
            ),
            resolve: layout(
                "Cloud temporal resolve",
                &[
                    uniform(0),
                    samp(8),
                    tex(10),
                    entry(
                        11,
                        compute,
                        wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: d2,
                            multisampled: false,
                        },
                    ),
                    tex(12),
                    store(18, LUT_FORMAT, d2),
                ],
            ),
            shadow: layout(
                "Cloud shadow map",
                &[
                    uniform(0),
                    sampled(4, d3, compute),
                    sampled(5, d3, compute),
                    tex(6),
                    samp(7),
                    store(19, NOISE_FORMAT, d2),
                ],
            ),
            scene: layout(
                "Atmosphere scene shading",
                &[
                    entry(
                        0,
                        fragment,
                        wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                    ),
                    storage_buffer(1, true, fragment),
                    scene_texture(2),
                    scene_texture(3),
                    scene_texture(4),
                    scene_texture(5),
                    scene_sampler(7),
                    scene_sampler(8),
                ],
            ),
        }
    }
}

impl Pipelines {
    fn new(
        device: &wgpu::Device,
        layouts: &Layouts,
        frame_layout: &wgpu::BindGroupLayout,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        sample_counts: &[u32],
    ) -> Self {
        let module = |label, source: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let lut = module("Atmosphere LUTs", super::lut_wgsl());
        let clouds = module("Volumetric clouds", super::clouds_wgsl());
        let sky = module("Sky", super::sky_wgsl());
        let compute = |module: &wgpu::ShaderModule, layout: &wgpu::BindGroupLayout, entry: &str| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[layout],
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Sky draw"),
            bind_group_layouts: &[frame_layout, &layouts.scene],
            push_constant_ranges: &[],
        });
        let sky_pipelines = sample_counts
            .iter()
            .map(|&samples| {
                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("Sky draw"),
                    layout: Some(&sky_layout),
                    vertex: wgpu::VertexState {
                        module: &sky,
                        entry_point: Some("sky_vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: depth_format,
                        depth_write_enabled: false,
                        depth_compare: wgpu::CompareFunction::LessEqual,
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState {
                        count: samples,
                        ..Default::default()
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &sky,
                        entry_point: Some("sky_fs"),
                        compilation_options: Default::default(),
                        // The sky has no object motion; leave the velocity target alone.
                        targets: &{
                            let mut targets = crate::render::forward_targets(samples, false);
                            targets[0].as_mut().unwrap().format = color_format;
                            targets
                        },
                    }),
                    multiview: None,
                    cache: None,
                });
                (samples, pipeline)
            })
            .collect();
        Self {
            transmittance: compute(&lut, &layouts.transmittance, "transmittance_main"),
            multiscatter: compute(&lut, &layouts.multiscatter, "multiscatter_main"),
            sky_view: compute(&lut, &layouts.sky_view, "sky_view_main"),
            lighting: compute(&lut, &layouts.lighting, "lighting_main"),
            base_noise: compute(&clouds, &layouts.noise, "base_noise_main"),
            detail_noise: compute(&clouds, &layouts.noise, "detail_noise_main"),
            weather: compute(&clouds, &layouts.noise, "weather_main"),
            march: compute(&clouds, &layouts.march, "march_main"),
            resolve: compute(&clouds, &layouts.resolve, "resolve_main"),
            shadow: compute(&clouds, &layouts.shadow, "shadow_main"),
            sky: sky_pipelines,
        }
    }
}

impl Groups {
    fn new(
        device: &wgpu::Device,
        layouts: &Layouts,
        views: &Views,
        samplers: &Samplers,
        frame: &wgpu::Buffer,
        lighting: &wgpu::Buffer,
    ) -> Self {
        let uniform = || (0, frame.as_entire_binding());
        Self {
            transmittance: bind_group(
                device,
                "Transmittance LUT pass",
                &layouts.transmittance,
                &[uniform(), (7, view(&views.transmittance))],
            ),
            multiscatter: bind_group(
                device,
                "Multiple scattering LUT pass",
                &layouts.multiscatter,
                &[
                    uniform(),
                    (1, view(&views.transmittance)),
                    // WGSL requires the shared integrate() read slot even in the isotropic
                    // branch. Bind a distinct view so the output is never sampled.
                    (2, view(&views.transmittance)),
                    (5, sampler(&samplers.clamp)),
                    (8, view(&views.multiscatter)),
                ],
            ),
            sky_view: bind_group(
                device,
                "Sky-view LUT pass",
                &layouts.sky_view,
                &[
                    uniform(),
                    (1, view(&views.transmittance)),
                    (2, view(&views.multiscatter)),
                    (5, sampler(&samplers.clamp)),
                    (9, view(&views.sky_view)),
                ],
            ),
            lighting: bind_group(
                device,
                "Sky lighting pass",
                &layouts.lighting,
                &[
                    uniform(),
                    (3, view(&views.sky_view)),
                    (6, sampler(&samplers.wrap)),
                    (10, lighting.as_entire_binding()),
                ],
            ),
            noise: bind_group(
                device,
                "Cloud noise generation",
                &layouts.noise,
                &[
                    (13, view(&views.base)),
                    (14, view(&views.detail)),
                    (15, view(&views.weather)),
                ],
            ),
            shadow: bind_group(
                device,
                "Cloud shadow map",
                &layouts.shadow,
                &[
                    uniform(),
                    (4, view(&views.base)),
                    (5, view(&views.detail)),
                    (6, view(&views.weather)),
                    (7, sampler(&samplers.noise)),
                    (19, view(&views.shadow)),
                ],
            ),
        }
    }
}

fn scene_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    views: &Views,
    clouds: &wgpu::TextureView,
    samplers: &Samplers,
    frame: &wgpu::Buffer,
    lighting: &wgpu::Buffer,
) -> wgpu::BindGroup {
    bind_group(
        device,
        "Atmosphere scene shading",
        layout,
        &[
            (0, frame.as_entire_binding()),
            (1, lighting.as_entire_binding()),
            (2, view(&views.sky_view)),
            (3, view(&views.transmittance)),
            (4, view(clouds)),
            (5, view(&views.shadow)),
            (7, sampler(&samplers.wrap)),
            (8, sampler(&samplers.clamp)),
        ],
    )
}

fn entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

fn view(view: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(view)
}

fn sampler(sampler: &wgpu::Sampler) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Sampler(sampler)
}

fn bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    entries: &[(u32, wgpu::BindingResource<'_>)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = entries
        .iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: resource.clone(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

fn texture(
    device: &wgpu::Device,
    label: &str,
    [width, height, depth]: [u32; 3],
    dimension: wgpu::TextureDimension,
    format: wgpu::TextureFormat,
    mips: u32,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: depth,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension,
            format,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn dispatch_2d(pass: &mut wgpu::ComputePass<'_>, [width, height]: [u32; 2]) {
    pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
}
