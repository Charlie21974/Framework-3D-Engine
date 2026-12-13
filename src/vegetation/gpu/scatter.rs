//! One indirect draw per active (variant, LOD, pass). Candidates keep the
//! original packed tile/index until compute resolves presence and motion.
use super::{cache::Cache, *};
use crate::vegetation::{VegetationSettings, noise::hash};
use std::collections::HashMap;

const MODEL: &str = include_str!("../model.wgsl");
pub(super) const INSTANCE_STRIDE: u64 = 80;
pub(super) fn forward_source() -> String {
    format!(
        "{WIND_WGSL}\n{TERRAIN_WGSL}\n{COMMON_WGSL}\n{}\n{MODEL}\n{}",
        include_str!("../grass.wgsl"),
        include_str!("../model_forward.wgsl")
    )
}
pub(super) fn shadow_source() -> String {
    format!(
        "{}\n{}",
        MODEL.replace("@group(3)", "@group(1)"),
        include_str!("../model_shadow.wgsl")
    )
}
pub(super) fn compact_source() -> String {
    format!(
        "{WIND_WGSL}\n{TERRAIN_WGSL}\n{COMMON_WGSL}\n{}",
        include_str!("../compact.wgsl")
    )
}

pub(super) struct Tile {
    pub layer: usize,
    pub base: u32,
    pub count: u32,
    pub distance: f32,
    pub visible: bool,
    pub cascades: u32,
}

struct Candidate {
    instance: u32,
    layer: u32,
    variant: usize,
    visible: bool,
    cascades: u32,
    lod: usize,
}

pub(super) struct Culling<'a> {
    pub frustum: &'a Frustum,
    pub terrain: &'a Terrain,
    pub settings: VegetationSettings,
}

#[derive(Default)]
struct Batches {
    pending: Vec<Candidate>,
    candidates: Vec<[u32; 4]>,
    buckets: Vec<Bucket>,
    lookup: HashMap<(usize, usize, bool), usize>,
    args: Vec<[u32; 8]>,
}

struct Bucket {
    variant: usize,
    lod: usize,
    cascades: u32,
    capacity: u32,
}

impl Batches {
    fn bucket(&mut self, variant: usize, lod: usize, cascades: u32) -> u32 {
        let key = (variant, lod, cascades != 0);
        let index = *self.lookup.entry(key).or_insert_with(|| {
            let i = self.buckets.len();
            self.buckets.push(Bucket {
                variant,
                lod,
                cascades,
                capacity: 0,
            });
            i
        });
        self.buckets[index].capacity += 1;
        self.buckets[index].cascades |= cascades;
        index as u32
    }

    fn build(
        &mut self,
        tiles: &mut [Tile],
        sets: &[Vec<usize>],
        cache: &Cache,
        uniform: &Uniform,
        view: Culling<'_>,
    ) -> u32 {
        self.candidates.clear();
        self.lookup.clear();
        self.buckets.clear();
        self.args.clear();
        tiles.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        // Reserve LOD2 first so a dense foreground cannot consume all
        // detail before we reach the horizon. Only upgrade entire tiles.
        let settings = view.settings;
        let mut budget = settings.plant_triangles;
        self.pending.clear();
        let mut count = 0;
        let mut examined = 0;
        let mut ranges = Vec::with_capacity(tiles.len());
        for tile in tiles {
            let first = self.pending.len();
            let set = &sets[tile.layer];
            let layer = &uniform.scatter[tile.layer];
            let seed = layer.color[3] as u32;
            let grid = tile.base >> 16;
            let width = layer.tile[3] as u32;
            let cell = Vec2::new((grid % width) as f32, (grid / width) as f32);
            let mut costs = [0u64; 3];
            for i in 0..tile.count.min(65536 - examined) {
                examined += 1;
                let variant = set[hash((tile.base | i) ^ hash(seed)) as usize % set.len()];
                let mesh = &cache.variants[variant];
                // Mirror the first two next_unit calls for conservative bounds
                // only. Compute still owns final placement, masks and fade.
                let state = hash(grid.wrapping_mul(0x9e3779b1) ^ hash(i ^ seed));
                let x = hash(state.wrapping_add(0x9e3779b9));
                let z = hash(x.wrapping_add(0x9e3779b9));
                let jitter = Vec2::new(
                    crate::vegetation::noise::unit(x),
                    crate::vegetation::noise::unit(z),
                );
                let field = &view.terrain.field;
                let p = field.origin + (cell + jitter) * SCATTER_TILE;
                let root = Vec3::new(p.x, field.height(p.x, p.y) - 0.02, p.y);
                let reach = Vec3::splat(mesh.reach * layer.shape[1] + 0.01);
                let visible = tile.visible
                    && view.frustum.intersects(Bounds {
                        min: root - reach,
                        max: root + reach,
                    });
                let distance = root.distance(Vec3::from_slice(&uniform.eye));
                let cascades = if distance <= settings.plant_shadow_distance + 0.01 {
                    tile.cascades
                } else {
                    0
                };
                if !visible && cascades == 0 {
                    continue;
                }
                let floor = mesh.levels[2].len() as u32 / 3;
                if floor > budget {
                    continue;
                }
                budget -= floor;
                if visible {
                    count += 1;
                    for (cost, range) in costs.iter_mut().zip(&mesh.levels) {
                        *cost += range.len() as u64 / 3;
                    }
                }
                self.pending.push(Candidate {
                    instance: tile.base | i,
                    layer: tile.layer as u32,
                    variant,
                    visible,
                    cascades,
                    lod: 2,
                });
            }
            ranges.push((first..self.pending.len(), costs, tile.distance));
            if examined == 65536 || budget == 0 {
                break;
            }
        }
        for (range, costs, distance) in ranges {
            let best = if distance < settings.near {
                0
            } else if distance < settings.scatter_distance * 0.4 {
                1
            } else {
                2
            };
            let lod = (best..=2)
                .find(|&level| costs[level] - costs[2] <= u64::from(budget))
                .unwrap();
            budget -= (costs[lod] - costs[2]) as u32;
            for item in &mut self.pending[range] {
                item.lod = lod;
            }
        }
        for i in 0..self.pending.len() {
            let Candidate {
                instance,
                layer,
                variant,
                visible,
                cascades,
                lod,
            } = self.pending[i];
            let forward = if visible {
                self.bucket(variant, lod, 0)
            } else {
                u32::MAX
            };
            let shadow = if cascades != 0 {
                self.bucket(variant, if visible && lod == 0 { 1 } else { 2 }, cascades)
            } else {
                u32::MAX
            };
            self.candidates.push([instance, layer, forward, shadow]);
        }
        let mut offset = 0;
        for bucket in &self.buckets {
            let mesh = &cache.variants[bucket.variant];
            let range = &mesh.levels[bucket.lod];
            self.args.push([
                range.len() as u32,
                0,
                range.start,
                0,
                0,
                offset,
                mesh.height.to_bits(),
                bucket.cascades,
            ]);
            offset += bucket.capacity;
        }
        count
    }
}

pub(super) struct Models {
    pub cache: Cache,
    pub tiles: Vec<Tile>,
    batches: Batches,
    compact: wgpu::ComputePipeline,
    shadow: wgpu::RenderPipeline,
    forward: wgpu::RenderPipeline,
    msaa: Option<wgpu::RenderPipeline>,
    candidates: wgpu::Buffer,
    args: wgpu::Buffer,
    instances: wgpu::Buffer,
    trace: bool,
    frames: u32,
}

impl Models {
    pub fn new(
        device: &wgpu::Device,
        groups: [&wgpu::BindGroupLayout; 4],
        caster: &wgpu::BindGroupLayout,
        msaa: bool,
        shader: &wgpu::ShaderModule,
    ) -> Self {
        use wgpu::{
            BindingType as Ty, BufferBindingType as Buffer, BufferUsages as Usage,
            ShaderStages as Stage,
        };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Plant resources"),
                entries,
            })
        };
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let buffer = |ty| Ty::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let texture = |i| {
            entry(
                i,
                Stage::FRAGMENT,
                Ty::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            )
        };
        let material = layout(&[
            texture(5),
            texture(6),
            texture(7),
            entry(
                8,
                Stage::FRAGMENT,
                Ty::Sampler(wgpu::SamplerBindingType::Filtering),
            ),
            entry(9, Stage::FRAGMENT, buffer(Buffer::Uniform)),
        ]);
        let storage = |binding, read_only| {
            entry(
                binding,
                Stage::COMPUTE,
                buffer(Buffer::Storage { read_only }),
            )
        };
        let lists = layout(&[storage(0, true), storage(1, false), storage(2, false)]);
        let pipeline = |bind_group_layouts: &[&wgpu::BindGroupLayout]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Plant pipeline"),
                bind_group_layouts,
                push_constant_ranges: &[],
            })
        };
        let module = |source: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Scatter models"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let compact = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Compact plant instances"),
            layout: Some(&pipeline(&[groups[3], &lists])),
            module: &module(compact_source()),
            entry_point: Some("compact"),
            compilation_options: Default::default(),
            cache: None,
        });
        let forward_layout = pipeline(&[groups[0], groups[1], groups[2], &material]);
        let forward = |n| {
            plant_pipeline(
                device,
                shader,
                &forward_layout,
                "model_vs",
                wgpu::PrimitiveTopology::TriangleList,
                n,
            )
        };
        let shadow = plant_pipeline(
            device,
            &module(shadow_source()),
            &pipeline(&[caster, &material]),
            "shadow_vs",
            wgpu::PrimitiveTopology::TriangleList,
            1,
        );
        let storage = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Plant instance lists"),
                size,
                usage: Usage::STORAGE | usage,
                mapped_at_creation: false,
            })
        };
        Self {
            cache: Cache::new(device, material),
            tiles: Vec::new(),
            batches: Batches::default(),
            compact,
            shadow,
            forward: forward(1),
            msaa: msaa.then(|| forward(4)),
            candidates: storage(65536 * 16, Usage::COPY_DST),
            args: storage(
                65536 * 2 * 32,
                Usage::COPY_DST | Usage::COPY_SRC | Usage::INDIRECT,
            ),
            instances: storage(65536 * 2 * INSTANCE_STRIDE, Usage::VERTEX),
            trace: std::env::var_os("FRAMEWORK_PLANT_STATS").is_some(),
            frames: 0,
        }
    }

    pub fn reset(&mut self, queue: &wgpu::Queue) {
        self.tiles.clear();
        self.batches.buckets.clear();
        self.cache.update(queue);
    }

    pub fn build(
        &mut self,
        sets: &[Vec<usize>],
        uniform: &Uniform,
        view: Culling<'_>,
        stats: &mut VegetationStats,
    ) {
        stats.plants +=
            u64::from(
                self.batches
                    .build(&mut self.tiles, sets, &self.cache, uniform, view),
            );
        stats.draws += self
            .batches
            .buckets
            .iter()
            .filter(|b| b.cascades == 0)
            .count() as u32;
        self.frames += 1;
        if self.trace && self.frames.is_multiple_of(30) {
            eprintln!(
                "Plant frame {}: {} variants, {} forward candidates, {} procedural triangles",
                self.frames,
                self.cache.variants.len(),
                stats.plants,
                stats.procedural_triangles
            );
        }
    }

    pub fn dispatch(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        terrain: &wgpu::BindGroup,
    ) {
        if self.batches.buckets.is_empty() {
            return;
        }
        let candidates = bytemuck::cast_slice(&self.batches.candidates);
        queue.write_buffer(&self.candidates, 0, candidates);
        queue.write_buffer(&self.args, 0, bytemuck::cast_slice(&self.batches.args));
        let lists = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Plant compaction"),
            layout: &self.compact.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.candidates,
                        offset: 0,
                        size: wgpu::BufferSize::new(candidates.len() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.args.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.instances.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Plant compaction"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.compact);
        pass.set_bind_group(0, terrain, &[]);
        pass.set_bind_group(1, &lists, &[]);
        pass.dispatch_workgroups((self.batches.candidates.len() as u32).div_ceil(64), 1, 1);
        drop(pass);
        if self.trace && self.frames.is_multiple_of(30) {
            let size = self.batches.args.len() as u64 * 32;
            let result = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Plant stats"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(&self.args, 0, &result, 0, size);
            let read = result.clone();
            encoder.map_buffer_on_submit(&result,wgpu::MapMode::Read,..,move |r|{
                if r.is_err(){return}
                let data=read.slice(..).get_mapped_range();
                let mut counts=[0u64;4];
                for row in bytemuck::cast_slice::<u8,[u32;8]>(&data){
                    let i=if row[7]==0{0}else{2};
                    counts[i]+=u64::from(row[1]);
                    counts[i+1]+=u64::from(row[1])*u64::from(row[0]/3);
                }
                eprintln!("Compacted plants and triangles (forward, shadow before cascade repeats): {counts:?}");
            });
        }
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, samples: u32, cascade: Option<usize>) {
        if self.batches.buckets.is_empty() {
            return;
        }
        let pipeline = if cascade.is_some() {
            &self.shadow
        } else {
            self.msaa
                .as_ref()
                .filter(|_| samples > 1)
                .unwrap_or(&self.forward)
        };
        pass.set_pipeline(pipeline);
        for (i, bucket) in self.batches.buckets.iter().enumerate() {
            if !cascade.map_or(bucket.cascades == 0, |c| bucket.cascades & (1 << c) != 0) {
                continue;
            }
            let variant = &self.cache.variants[bucket.variant];
            pass.set_bind_group(
                if cascade.is_some() { 1 } else { 3 },
                &variant.material,
                &[],
            );
            pass.set_vertex_buffer(0, variant.vertices.slice(..));
            pass.set_vertex_buffer(
                1,
                self.instances
                    .slice(u64::from(self.batches.args[i][5]) * INSTANCE_STRIDE..),
            );
            pass.set_index_buffer(variant.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed_indirect(&self.args, i as u64 * 32);
        }
    }
}
