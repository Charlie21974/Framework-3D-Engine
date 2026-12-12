//! Draw predicted survivors into current depth. Recheck all candidates
//! against that depth, compact the forward list and fill any disocclusions
//! in a second depth pass. History never authorizes rejecting an object.
use super::*;
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};
use wgpu::BufferUsages as U;

#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
#[repr(C)]
pub(super) struct Input {
    center: [f32; 3],
    batch: u32,
    extent: [f32; 3],
    id: u32,
    thresholds: [f32; 3],
    levels: u32,
    data: Instance,
    selected: u32,
}

impl Input {
    pub(super) fn new(c: &Candidate, mesh: &GpuMesh, id: u32) -> Self {
        let mut thresholds = [0.; 3];
        if let Some(lods) = &mesh.reduced {
            thresholds[..lods.chain.thresholds.len()].copy_from_slice(&lods.chain.thresholds);
        }
        Self {
            center: c.bounds.center().to_array(),
            batch: (c.mesh * MAX_LEVELS) as u32,
            extent: c.bounds.extent().to_array(),
            id,
            thresholds,
            levels: mesh.levels() as u32,
            data: c.instance,
            selected: c.instance.roughness_selected[1] as u32,
        }
    }
}
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Params {
    vp: [[f32; 4]; 4],
    light: [[f32; 4]; 4],
    planes: [[f32; 4]; 6],
    lower: [[f32; 4]; 4],
    upper: [[f32; 4]; 4],
    eye_scale: [f32; 4],
    info: [u32; 4],
    screen: [u32; 4],
}

fn pipeline(d: &wgpu::Device, source: &str, name: &str) -> wgpu::ComputePipeline {
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: None,
        module: &module,
        entry_point: Some(name),
        compilation_options: Default::default(),
        cache: None,
    })
}
fn buffer(d: &wgpu::Device, size: u64, usage: U) -> wgpu::Buffer {
    d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Visibility"),
        size,
        usage,
        mapped_at_creation: false,
    })
}
fn entry(binding: u32, b: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: b.as_entire_binding(),
    }
}
fn dispatch(
    enc: &mut wgpu::CommandEncoder,
    stamps: &mut Option<crate::gpu_timer::FrameTimestamps<'_>>,
    pipe: &wgpu::ComputePipeline,
    group: &wgpu::BindGroup,
    x: u32,
    y: u32,
) {
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("Visibility"),
        timestamp_writes: crate::gpu_timer::compute_stamp(stamps, "Visibility"),
    });
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(x, y, 1);
}
struct Pyramid {
    depth: wgpu::TextureView,
    data: wgpu::Buffer,
    steps: Vec<(wgpu::BindGroup, u32, u32)>,
}
impl Pyramid {
    fn new(
        d: &wgpu::Device,
        t: &Targets,
        resolve: &wgpu::ComputePipeline,
        reduce: &wgpu::ComputePipeline,
    ) -> Self {
        let [w, h] = t.size;
        let mut width = w.div_ceil(4);
        let mut height = h.div_ceil(4);
        let mut offset = 0;
        let mut steps = vec![([w, h, 0, t.samples], width, height)];
        while width > 4 || height > 4 {
            let src = [width, height, offset, 0];
            offset += width * height;
            width = width.div_ceil(2);
            height = height.div_ceil(2);
            steps.push((src, width, height));
        }
        let data = buffer(d, u64::from(offset + width * height) * 4, U::STORAGE);
        let steps = steps
            .into_iter()
            .enumerate()
            .map(|(i, (params, x, y))| {
                let uniform = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Depth reduction"),
                    contents: bytemuck::bytes_of(&params),
                    usage: U::UNIFORM,
                });
                let entries = [
                    entry(0, &uniform),
                    entry(1, &data),
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&t.depth),
                    },
                ];
                let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Depth reduction"),
                    layout: &if i == 0 { resolve } else { reduce }.get_bind_group_layout(0),
                    entries: &entries[..if i == 0 { 3 } else { 2 }],
                });
                (bind, x.div_ceil(8), y.div_ceil(8))
            })
            .collect();
        Self {
            data,
            steps,
            depth: t.depth.clone(),
        }
    }
}
struct Work {
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    args: wgpu::Buffer,
    reset: wgpu::Buffer,
    params: wgpu::Buffer,
    groups: [wgpu::BindGroup; 2],
    local: Option<wgpu::BindGroup>,
    read: wgpu::Buffer,
    status: Arc<AtomicU8>,
    sample_count: usize,
    sample_stride: usize,
    sample_bytes: u64,
}
impl Work {
    fn new(
        d: &wgpu::Device,
        n: u64,
        slots: u64,
        bytes: u64,
        z: &wgpu::Buffer,
        pipes: &[wgpu::ComputePipeline; 2],
        local: Option<&wgpu::ComputePipeline>,
    ) -> Self {
        let input = buffer(d, n * size_of::<Input>() as u64, U::STORAGE | U::COPY_DST);
        let output = buffer(
            d,
            slots * size_of::<Instance>() as u64,
            U::STORAGE | U::VERTEX,
        );
        let args = buffer(
            d,
            bytes,
            U::STORAGE | U::INDIRECT | U::COPY_SRC | U::COPY_DST,
        );
        let reset = buffer(d, bytes, U::COPY_SRC | U::COPY_DST);
        let read = buffer(d, bytes, U::MAP_READ | U::COPY_DST);
        let params = buffer(d, size_of::<Params>() as u64, U::UNIFORM | U::COPY_DST);
        let history = buffer(d, n * 8, U::STORAGE);
        let groups = pipes.each_ref().map(|pipe| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Scene visibility"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    entry(0, &params),
                    entry(1, &input),
                    entry(2, &history),
                    entry(3, &args),
                    entry(4, &output),
                    entry(5, z),
                ],
            })
        });
        let local = local.map(|pipe| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Local instance ranges"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[entry(3, &args)],
            })
        });
        Self {
            input,
            output,
            args,
            reset,
            params,
            groups,
            local,
            read,
            status: Arc::default(),
            sample_count: 0,
            sample_stride: 0,
            sample_bytes: 0,
        }
    }
    fn sample(&mut self, enc: &mut wgpu::CommandEncoder, count: usize, stride: usize, bytes: u64) {
        if self.status.load(Ordering::Acquire) != 0 {
            return;
        }
        self.sample_count = count;
        self.sample_stride = stride;
        self.sample_bytes = bytes;
        enc.copy_buffer_to_buffer(&self.args, 0, &self.read, 0, bytes);
        let status = self.status.clone();
        status.store(1, Ordering::Release);
        enc.map_buffer_on_submit(&self.read, wgpu::MapMode::Read, 0..bytes, move |r| {
            status.store(if r.is_ok() { 2 } else { 0 }, Ordering::Release)
        });
    }
    fn collect(&self, stats: &mut RenderStats) {
        if self.status.load(Ordering::Acquire) != 2 {
            return;
        }
        *stats = RenderStats {
            culled: self.sample_count,
            ..Default::default()
        };
        {
            let data = self.read.slice(..self.sample_bytes).get_mapped_range();
            for (i, a) in bytemuck::cast_slice::<u8, [u32; 5]>(&data)
                .iter()
                .enumerate()
            {
                let n = a[1] as usize;
                if i >= self.sample_stride {
                    stats.shadow_instances += n;
                } else if n != 0 {
                    stats.visible += n;
                    stats.culled -= n;
                    stats.draws += 1;
                    stats.triangles += u64::from(a[0] / 3) * n as u64;
                    if !i.is_multiple_of(MAX_LEVELS) {
                        stats.lod += n;
                    }
                }
            }
        }
        self.read.unmap();
        self.status.store(0, Ordering::Release);
    }
}

pub(super) struct Culling {
    pipes: [wgpu::ComputePipeline; 2],
    resolve: [wgpu::ComputePipeline; 2],
    reduce: wgpu::ComputePipeline,
    pyramid: Option<Pyramid>,
    work: Option<Work>,
    multi: bool,
    local: Option<wgpu::ComputePipeline>,
    dirty: bool,
    slots: u32,
    pub inputs: Vec<Input>,
    previous: Vec<Input>,
    counts: Vec<u32>,
    template: Vec<[u32; 5]>,
    stats: RenderStats,
}
impl Culling {
    pub fn new(state: &RenderState) -> Option<Self> {
        let d = &state.device;
        let flags = state.adapter.get_downlevel_capabilities().flags;
        if !flags.contains(
            wgpu::DownlevelFlags::COMPUTE_SHADERS | wgpu::DownlevelFlags::INDIRECT_EXECUTION,
        ) || d.limits().max_storage_buffers_per_shader_stage < 5
        {
            return None;
        }
        let hiz = include_str!("hiz.wgsl");
        Some(Self {
            pipes: ["early", "late_pass"].map(|name| pipeline(d, include_str!("cull.wgsl"), name)),
            resolve: [
                pipeline(d, &hiz.replace("depth_multisampled", "depth"), "resolve"),
                pipeline(d, hiz, "resolve"),
            ],
            reduce: pipeline(d, hiz, "reduce"),
            local: (!d
                .features()
                .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE))
            .then(|| pipeline(d, include_str!("cull.wgsl"), "local_instances")),
            multi: d.features().contains(
                wgpu::Features::MULTI_DRAW_INDIRECT_COUNT | wgpu::Features::INDIRECT_FIRST_INSTANCE,
            ),
            pyramid: None,
            work: None,
            dirty: true,
            slots: 0,
            inputs: vec![],
            previous: vec![],
            counts: vec![],
            template: vec![],
            stats: Default::default(),
        })
    }
    pub fn begin(&mut self, n: usize, meshes: usize, d: &wgpu::Device, enabled: bool) -> bool {
        self.dirty = true;
        self.inputs.clear();
        self.counts.clear();
        self.counts.resize(meshes, 0);
        let limit = d.limits().max_storage_buffer_binding_size as usize;
        enabled
            && n <= limit / (size_of::<Instance>() * MAX_LEVELS * (2 + MAX_CASCADES))
            && meshes <= limit / (20 * MAX_LEVELS * (2 + MAX_CASCADES))
    }
    pub fn active(&self) -> bool {
        !self.inputs.is_empty()
    }
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        state: &RenderState,
        t: &Targets,
        meshes: &[GpuMesh],
        view: &View<'_>,
        light: Mat4,
        cascades: &[Cascade],
        stats: &mut RenderStats,
    ) {
        if !self.active() {
            return;
        }
        let d = &state.device;
        let q = &state.queue;
        if self.dirty {
            for input in &self.inputs {
                self.counts[input.batch as usize / MAX_LEVELS] += 1;
            }
        }
        let stride = meshes.len() * MAX_LEVELS;
        let rebuild = self.dirty || self.template.len() != stride * (cascades.len() + 2);
        if rebuild {
            self.template.clear();
            let mut slots = 0;
            // Camera, independent cascades, then a depth-only list for
            // survivors that were absent from the first camera pass.
            for _ in 0..cascades.len() + 2 {
                for (mesh, &count) in meshes.iter().zip(&self.counts) {
                    for level in 0..MAX_LEVELS {
                        let mut a = [0; 5];
                        if count > 0 && level < mesh.levels() {
                            let range = mesh.range(level);
                            a = [range.len() as u32, 0, range.start, 0, slots];
                            slots += count;
                        }
                        self.template.push(a);
                    }
                }
            }
            self.slots = slots;
        }
        let slots = self.slots;
        let n = self.inputs.len();
        let bytes = self.template.len() as u64 * 20;
        if self.pyramid.as_ref().is_none_or(|p| p.depth != t.depth) {
            self.pyramid = Some(Pyramid::new(
                d,
                t,
                &self.resolve[usize::from(t.samples > 1)],
                &self.reduce,
            ));
            self.work = None;
        }
        if self.work.as_ref().is_none_or(|w| {
            w.args.size() < bytes
                || w.output.size() < u64::from(slots) * size_of::<Instance>() as u64
                || w.input.size() < (n * size_of::<Input>()) as u64
        }) {
            self.work = Some(Work::new(
                d,
                n as u64,
                u64::from(slots),
                bytes,
                &self.pyramid.as_ref().unwrap().data,
                &self.pipes,
                self.local.as_ref(),
            ));
            self.previous.clear();
            self.dirty = true;
        }
        let w = self.work.as_mut().unwrap();
        w.collect(&mut self.stats);
        stats.visible += self.stats.visible;
        stats.culled += self.stats.culled;
        stats.lod += self.stats.lod;
        stats.draws += self.stats.draws;
        stats.triangles += self.stats.triangles;
        stats.shadow_instances += self.stats.shadow_instances;
        let mut params = Params {
            vp: view.view_projection.to_cols_array_2d(),
            light: light.to_cols_array_2d(),
            planes: Frustum::from_matrix(view.view_projection)
                .planes
                .map(|p| p.to_array()),
            eye_scale: view
                .eye
                .extend(
                    view.view_projection.row(1).truncate().length() * view.native_size[1] as f32,
                )
                .to_array(),
            info: [
                n as u32,
                stride as u32,
                cascades.len() as u32,
                u32::from(view.settings.culling) + 2 * u32::from(view.settings.lod),
            ],
            screen: [t.size[0], t.size[1], 0, 0],
            ..Params::zeroed()
        };
        for (i, c) in cascades.iter().enumerate() {
            params.lower[i] = c.light_bounds.min.extend(c.texel_size * 0.5).to_array();
            let margin = shadow_margin(c, view.settings.shadow_softness);
            params.upper[i] = c.light_bounds.max.extend(margin).to_array();
        }
        q.write_buffer(&w.params, 0, bytemuck::bytes_of(&params));
        if self.dirty || rebuild {
            q.write_buffer(&w.reset, 0, bytemuck::cast_slice(&self.template));
        }
        if !self.dirty {
            return;
        }
        self.dirty = false;
        let mut i = 0;
        while i < n {
            if self.previous.get(i) == Some(&self.inputs[i]) {
                i += 1;
                continue;
            }
            let start = i;
            while i < n && self.previous.get(i) != Some(&self.inputs[i]) {
                i += 1;
            }
            q.write_buffer(
                &w.input,
                (start * size_of::<Input>()) as u64,
                bytemuck::cast_slice(&self.inputs[start..i]),
            );
        }
        self.previous.clone_from(&self.inputs);
    }
    pub fn encode(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        t: &Targets,
        late: bool,
        stamps: &mut Option<crate::gpu_timer::FrameTimestamps<'_>>,
    ) {
        if !self.active() {
            return;
        }
        let w = self.work.as_mut().unwrap();
        let stride = self.counts.len() * MAX_LEVELS;
        let bytes = self.template.len() as u64 * 20;
        if late {
            for (i, (group, x, y)) in self.pyramid.as_ref().unwrap().steps.iter().enumerate() {
                dispatch(
                    enc,
                    stamps,
                    if i == 0 {
                        &self.resolve[usize::from(t.samples > 1)]
                    } else {
                        &self.reduce
                    },
                    group,
                    *x,
                    *y,
                );
            }
        }
        enc.copy_buffer_to_buffer(
            &w.reset,
            0,
            &w.args,
            0,
            if late { stride as u64 * 20 } else { bytes },
        );
        if late && self.local.is_some() {
            // The local-instance fixup cleared every offset after phase one.
            let size = stride as u64 * 20;
            enc.copy_buffer_to_buffer(&w.reset, bytes - size, &w.args, bytes - size, size);
        }
        let i = usize::from(late);
        dispatch(
            enc,
            stamps,
            &self.pipes[i],
            &w.groups[i],
            (self.inputs.len() as u32).div_ceil(64),
            1,
        );
        if let Some((pipe, group)) = self.local.as_ref().zip(w.local.as_ref()) {
            dispatch(
                enc,
                stamps,
                pipe,
                group,
                (self.template.len() as u32).div_ceil(64),
                1,
            );
        }
        if late {
            w.sample(enc, self.inputs.len(), stride, bytes - stride as u64 * 20);
        }
    }
    pub fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        meshes: &[GpuMesh],
        stage: usize,
        material: u32,
        pipelines: Option<[&wgpu::RenderPipeline; 2]>,
    ) {
        if !self.active() {
            return;
        }
        let w = self.work.as_ref().unwrap();
        let mut bound = None;
        pass.set_vertex_buffer(1, w.output.slice(..));
        for (i, (mesh, &count)) in meshes.iter().zip(&self.counts).enumerate() {
            if count == 0 {
                continue;
            }
            if let Some(p) = pipelines
                && bound != Some(mesh.alpha_tested)
            {
                bound = Some(mesh.alpha_tested);
                pass.set_pipeline(p[usize::from(mesh.alpha_tested)]);
            }
            pass.set_bind_group(material, &mesh.material, &[]);
            mesh.bind(pass);
            let offset = ((stage * meshes.len() + i) * MAX_LEVELS * 20) as u64;
            if self.multi && mesh.levels() > 1 {
                pass.multi_draw_indexed_indirect(&w.args, offset, mesh.levels() as u32);
            } else {
                for l in 0..mesh.levels() {
                    let batch = offset + 20 * l as u64;
                    if self.local.is_some() {
                        let first = self.template[batch as usize / 20][4];
                        pass.set_vertex_buffer(
                            1,
                            w.output
                                .slice(u64::from(first) * size_of::<Instance>() as u64..),
                        );
                    }
                    pass.draw_indexed_indirect(&w.args, batch);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn visibility_buffers_and_shaders() {
        assert_eq!(size_of::<Input>(), 176);
        assert_eq!(size_of::<Params>(), 400);
        assert_eq!(size_of::<Instance>(), 124);
        let hiz = include_str!("hiz.wgsl");
        for source in [
            include_str!("cull.wgsl"),
            hiz,
            &hiz.replace("depth_multisampled", "depth"),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap();
        }
    }
}
