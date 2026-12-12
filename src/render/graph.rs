//! Saved graph surface variants. The ordinary mesh batches and lighting stay shared.
use std::{
    collections::{BTreeMap, HashMap},
    hash::{DefaultHasher, Hash, Hasher},
    ops::Range,
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime},
};

use super::{
    Batches, CASTER_STRIDE, Instance, MESH_BUFFERS, Pipelines, RenderState, Renderer,
    color_pipeline, depth_pipeline, wgpu,
};
use crate::material_graph::{
    compile::{self, CompileOptions, CompiledMaterial},
    component::{confined_texture, graph_name, materials_dir},
    editor,
};

const GRAPH_FETCH: &str = r#"
fn graph_surface(input: Surface, n: vec3<f32>) -> MaterialSurface {
    // Built-in primitives have no UVs. Project in object space so the pattern follows them.
    let p = input.local_position;
    let a = abs(input.local_normal);
    let box_uv = select(select(p.xy, p.zy, a.x > a.z), p.xz, a.y > max(a.x, a.z));
    let uv = select(input.uv, box_uv + 0.5, all(fwidth(input.uv) == vec2<f32>(0.0)));
    let dx = dpdx(input.position);
    let dy = dpdy(input.position);
    let ux = dpdx(uv);
    let uy = dpdy(uv);
    let sign_uv = select(-1.0, 1.0, ux.x * uy.y >= ux.y * uy.x);
    let t = (dx * uy.y - dy * ux.y) * sign_uv;
    let b = (dy * ux.x - dx * uy.x) * sign_uv;
    let axis = select(vec3<f32>(0,1,0), vec3<f32>(1,0,0), abs(n.y) > 0.99);
    let tangent = mg_safe_normalize(t - n * dot(t,n), normalize(cross(axis,n)));
    let bitangent = cross(n,tangent);
    let view = mg_safe_normalize(frame.eye.xyz - input.position, n);
    return material_surface(MaterialInput(input.position, n, tangent,
        select(bitangent, -bitangent, dot(bitangent,b) < 0.0), view, uv, frame.effects.z));
}

@fragment
fn graph_alpha_fs(input: Surface) {
    if graph_surface(input, normalize(input.normal)).opacity < 0.5 { discard; }
}
"#;

const FETCH: &str = r#"
fn fetch_surface(input: Surface, geometry_normal: vec3<f32>) -> ShadingSurface {
    let s = graph_surface(input, geometry_normal);
    return ShadingSurface(vec4<f32>(s.normal, 0.0), s.base_color, s.metallic,
        max(s.roughness, 0.052), s.occlusion, s.emissive, s.opacity, 0.5);
}
"#;

/// Replace only the material bindings and fetch. Caster variants use the same vertex
/// transform and graph inputs but omit lighting resources (the shadow map is writable).
fn shader(compiled: &CompiledMaterial, caster: bool) -> String {
    let mut source = include_str!("../scene.wgsl")
        .replace(
            "// Graph local varyings",
            "@location(5) local_position: vec3<f32>, @location(6) local_normal: vec3<f32>,",
        )
        .replace("// Graph local values", "input.position, input.normal,");
    if caster {
        source.truncate(source.find("// Depth prepass.").unwrap());
        replace_section(
            &mut source,
            "@group(1)",
            "const PI:",
            "@group(1) @binding(0) var<uniform> cascade: mat4x4<f32>;\n",
        );
        source = source.replace("frame.view_projection * world", "cascade * world");
        source.push_str(&compiled.wgsl.replace("@group(3)", "@group(2)"));
    } else {
        replace_section(&mut source, "@group(3)", "const PI:", &compiled.wgsl);
        replace_section(&mut source, "// Depth prepass.", "fn interleaved_noise", "");
        replace_section(
            &mut source,
            "fn surface_normal",
            "struct ShadingSurface",
            "",
        );
        replace_section(
            &mut source,
            "fn fetch_surface",
            "// End material fetch",
            FETCH,
        );
    }
    source.push_str(GRAPH_FETCH);
    source
}

// The delimiters are part of the built-in shader, covered by sample_shaders_validate.
fn replace_section(source: &mut String, start: &str, end: &str, replacement: &str) {
    let first = source.find(start).unwrap();
    let last = first + source[first..].find(end).unwrap();
    source.replace_range(first..last, replacement);
}

pub(super) type Key = u64;
fn key(material: &CompiledMaterial) -> Key {
    let mut hash = DefaultHasher::new();
    material.wgsl.hash(&mut hash);
    for texture in &material.textures {
        texture.path.hash(&mut hash);
    }
    hash.finish()
}

struct File {
    seen: bool,
    checked: Instant,
    stamp: Option<(SystemTime, u64)>,
    key: Option<Key>,
}

#[derive(Default)]
pub(super) struct Cache {
    root: PathBuf,
    files: HashMap<String, File>,
    variants: HashMap<Key, Variant>,
}

impl Cache {
    pub(super) fn begin_frame(&mut self) {
        for file in self.files.values_mut() {
            file.seen = false;
        }
    }

    pub(super) fn resolve(&mut self, path: &str, host: &Host<'_>) -> Option<Key> {
        self.resolve_with(path, |material, root| host.build(material, root))
    }

    fn resolve_with(
        &mut self,
        path: &str,
        build: impl FnOnce(&CompiledMaterial, &Path) -> Result<Variant, String>,
    ) -> Option<Key> {
        let now = Instant::now();
        if let Some(file) = self.files.get_mut(path) {
            if file.seen {
                return file.key;
            }
            file.seen = true;
            if now.duration_since(file.checked) < Duration::from_millis(250) {
                return file.key;
            }
        }
        let resolved = graph_name(path).and_then(|name| {
            let dir = materials_dir(&self.root)?;
            let real = editor::resolve_inside(&dir, name)?;
            Ok((dir, name, real))
        });
        let stamp = resolved.as_ref().ok().and_then(|(_, _, p)| {
            let m = p.metadata().ok()?;
            Some((m.modified().ok()?, m.len()))
        });
        if let Some(file) = self.files.get_mut(path)
            && file.stamp == stamp
        {
            file.checked = now;
            file.seen = true;
            return file.key;
        }
        let result = resolved
            .and_then(|(dir, name, _)| editor::read_material(&dir, name))
            .and_then(|graph| {
                compile::compile(&graph, &CompileOptions::default())
                    .map_err(|errors| errors[0].to_string())
            })
            .and_then(|material| {
                let key = key(&material);
                if let std::collections::hash_map::Entry::Vacant(slot) = self.variants.entry(key) {
                    slot.insert(build(&material, &self.root)?);
                }
                Ok(key)
            });
        if let Err(error) = &result {
            eprintln!("Warning: graph material {path}: {error}. Using the mesh material.");
        }
        let key = result.ok();
        self.files.insert(
            path.to_owned(),
            File {
                seen: true,
                checked: now,
                stamp,
                key,
            },
        );
        key
    }

    pub(super) fn end_frame(&mut self) {
        self.files.retain(|_, f| f.seen);
        for key in self.files.values().filter_map(|file| file.key) {
            self.variants.get_mut(&key).unwrap().used = true;
        }
        self.variants.retain(|_, v| std::mem::take(&mut v.used));
    }
}

pub(super) struct Host<'a> {
    pub state: &'a RenderState,
    pub frame: &'a wgpu::BindGroupLayout,
    pub lighting: &'a wgpu::BindGroupLayout,
    pub environment: &'a wgpu::BindGroupLayout,
    pub caster: &'a wgpu::BindGroupLayout,
    pub sampler: &'a wgpu::Sampler,
    pub msaa: bool,
}

struct Variant {
    used: bool,
    group: wgpu::BindGroup,
    single: Forward,
    multi: Option<Forward>,
    caster: Option<wgpu::RenderPipeline>,
}

struct Forward {
    color: wgpu::RenderPipeline,
    depth: Option<wgpu::RenderPipeline>,
}

impl Host<'_> {
    fn build(&self, material: &CompiledMaterial, root: &Path) -> Result<Variant, String> {
        let device = &self.state.device;
        let limits = device.limits();
        // Two shadow/screen textures and two environment textures share the fragment stage.
        if material.textures.len() + 4 > limits.max_sampled_textures_per_shader_stage as usize {
            return Err("Too many graph textures for forward lighting".into());
        }
        let source = shader(material, false);
        compile::validate_wgsl(&source)?;
        let caster = material.uses_opacity.then(|| shader(material, true));
        if let Some(source) = &caster {
            compile::validate_wgsl(source)?;
        }
        let mut views = Vec::new();
        for texture in &material.textures {
            let path = confined_texture(root, &texture.path)?;
            if path.metadata().map_err(|e| e.to_string())?.len() > 64 * 1024 * 1024 {
                return Err(format!("{} exceeds 64 MiB", texture.path));
            }
            let mut reader = image::ImageReader::open(path)
                .and_then(|r| r.with_guessed_format())
                .map_err(|e| e.to_string())?;
            let mut cap = image::Limits::default();
            let dimension = Some(8192.min(limits.max_texture_dimension_2d));
            cap.max_image_width = dimension;
            cap.max_image_height = dimension;
            reader.limits(cap);
            let image = reader.decode().map_err(|e| e.to_string())?.into_rgba8();
            // The graph handles sRGB conversion per sample, including mixed data/color maps.
            views.push(crate::surface::material_texture(
                device,
                &self.state.queue,
                image,
                false,
            ));
        }
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let mut bindings = Vec::new();
        let mut resources = Vec::new();
        if !views.is_empty() {
            bindings.push(entry(
                0,
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            ));
            resources.push(wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Sampler(self.sampler),
            });
        }
        for (tex, view) in material.textures.iter().zip(&views) {
            bindings.push(entry(
                tex.binding,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
            ));
            resources.push(wgpu::BindGroupEntry {
                binding: tex.binding,
                resource: wgpu::BindingResource::TextureView(view),
            });
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Graph textures"),
            entries: &bindings,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Graph textures"),
            layout: &layout,
            entries: &resources,
        });
        let module = |source: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Graph material"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let pipeline = |layouts: &[&wgpu::BindGroupLayout]| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Graph pipeline"),
                bind_group_layouts: layouts,
                push_constant_ranges: &[],
            })
        };
        let shader = module(source);
        let forward = pipeline(&[self.frame, self.lighting, self.environment, &layout]);
        let make = |samples| Forward {
            color: color_pipeline(
                device,
                &shader,
                &forward,
                ["mesh_vs", "mesh_fs"],
                &MESH_BUFFERS,
                samples,
            ),
            depth: material.uses_opacity.then(|| {
                depth_pipeline(
                    device,
                    &shader,
                    &forward,
                    "mesh_vs",
                    Some("graph_alpha_fs"),
                    samples,
                )
            }),
        };
        let variant = Variant {
            used: false,
            group,
            single: make(1),
            multi: self.msaa.then(|| make(4)),
            caster: caster.map(|source| {
                depth_pipeline(
                    device,
                    &module(source),
                    &pipeline(&[self.frame, self.caster, &layout]),
                    "mesh_vs",
                    Some("graph_alpha_fs"),
                    1,
                )
            }),
        };
        let mut scope = std::pin::pin!(device.pop_error_scope());
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        match std::future::Future::poll(scope.as_mut(), &mut cx) {
            std::task::Poll::Ready(None) => Ok(variant),
            std::task::Poll::Ready(Some(e)) => Err(e.to_string()),
            std::task::Poll::Pending => Err("Graph pipeline validation pending".into()),
        }
    }
}

#[derive(Default)]
pub(super) struct Draws(BTreeMap<(Key, usize), (Vec<Instance>, Range<u32>)>);

impl Draws {
    pub(super) fn clear(&mut self) {
        for (instances, _) in self.0.values_mut() {
            instances.clear();
        }
    }
    pub(super) fn push(&mut self, key: Key, batch: usize, instance: Instance) {
        self.0.entry((key, batch)).or_default().0.push(instance);
    }
    pub(super) fn flatten(&mut self, output: &mut Vec<Instance>) {
        self.0.retain(|_, (instances, range)| {
            let start = output.len() as u32;
            output.extend_from_slice(instances);
            *range = start..output.len() as u32;
            !instances.is_empty()
        });
    }
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }
}

pub(super) enum Pass<'a> {
    Forward,
    Depth(&'a Pipelines),
    Caster(usize),
}

impl Renderer {
    pub fn set_material_project(&mut self, root: PathBuf) {
        if self.graphs.root != root {
            self.graphs = Cache {
                root,
                ..Default::default()
            };
        }
    }

    pub(super) fn draw_graphs(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        batches: &Batches,
        stage: Pass<'_>,
    ) {
        let mut bound = None;
        for (&(key, batch), (_, range)) in &batches.graphs.0 {
            let graph = &self.graphs.variants[&key];
            let asset = &self.meshes[batch / 2];
            let forward = graph
                .multi
                .as_ref()
                .filter(|_| self.stats.msaa == 4)
                .unwrap_or(&graph.single);
            if bound != Some(key) {
                match stage {
                    Pass::Forward => {
                        pass.set_pipeline(&forward.color);
                        pass.set_bind_group(3, &graph.group, &[]);
                    }
                    Pass::Depth(pipelines) => {
                        if let Some(depth) = &forward.depth {
                            pass.set_pipeline(depth);
                            pass.set_bind_group(3, &graph.group, &[]);
                        } else {
                            pass.set_pipeline(&pipelines.depth);
                            pass.set_bind_group(3, &asset.material, &[]);
                        }
                    }
                    Pass::Caster(index) => {
                        let offset = [(index as u64 * CASTER_STRIDE) as u32];
                        if let Some(caster) = &graph.caster {
                            pass.set_pipeline(caster);
                            pass.set_bind_group(0, &self.frame_group, &[]);
                            pass.set_bind_group(1, &self.caster_group, &offset);
                            pass.set_bind_group(2, &graph.group, &[]);
                        } else {
                            pass.set_pipeline(&self.caster_pipeline);
                            pass.set_bind_group(0, &self.caster_group, &offset);
                            pass.set_bind_group(1, &asset.material, &[]);
                        }
                    }
                }
                bound = Some(key);
            }
            let mesh = asset.buffers(batch % 2 == 1);
            pass.set_vertex_buffer(0, mesh.vertices.slice(..));
            pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, range.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material_graph::{graph::MaterialGraph, samples};

    fn compiled(graph: &MaterialGraph) -> CompiledMaterial {
        compile::compile(graph, &CompileOptions::default()).unwrap()
    }

    #[test]
    fn sample_shaders_validate() {
        for mut graph in [
            samples::starter(),
            samples::layered_ground(),
            samples::animated_rim(),
        ] {
            let material = compiled(&graph);
            assert!(!material.uses_opacity);
            compile::validate_wgsl(&shader(&material, false)).unwrap();
            let id = graph.output_node().unwrap();
            graph
                .node_mut(id)
                .unwrap()
                .values
                .insert("opacity".into(), [0.4; 4]);
            let cutout = compiled(&graph);
            assert!(cutout.uses_opacity);
            for caster in [false, true] {
                compile::validate_wgsl(&shader(&cutout, caster)).unwrap();
            }
        }
    }

    #[test]
    fn variant_key_ignores_canvas_but_tracks_shader_and_texture_paths() {
        let mut graph = samples::layered_ground();
        let original = key(&compiled(&graph));
        graph.nodes[0].position = [1000.0, 400.0];
        let mut material = compiled(&graph);
        assert_eq!(original, key(&material));
        material.textures[0].path.push_str(".png");
        assert_ne!(original, key(&material));
        assert_ne!(original, key(&compiled(&samples::animated_rim())));
    }

    #[test]
    fn missing_invalid_and_repaired_files_are_rechecked() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("materials");
        std::fs::create_dir(&dir).unwrap();
        let path = "materials/test.fwmat";
        let mut cache = Cache {
            root: root.path().to_owned(),
            ..Default::default()
        };
        let mut editor = editor::MaterialEditor::new(None);
        let ctx = eframe::egui::Context::default();
        let mut scene = crate::scene::Scene::empty();
        let _ = ctx.run(Default::default(), |ctx| {
            eframe::egui::CentralPanel::default()
                .show(ctx, |ui| editor.ui(ui, root.path(), &mut scene, None));
        });
        let mut builds = Vec::new();
        for step in 0..4 {
            match step {
                0 => (), // missing
                1 => std::fs::write(root.path().join(path), "bad").unwrap(),
                2 => {
                    std::fs::remove_file(root.path().join(path)).unwrap();
                    editor.save_as("test").unwrap();
                }
                _ => {
                    editor.edit(|graph| *graph = samples::animated_rim());
                    editor.save().unwrap();
                }
            }
            if let Some(file) = cache.files.get_mut(path) {
                file.checked -= Duration::from_secs(1);
            }
            cache.begin_frame();
            assert!(
                cache
                    .resolve_with(path, |material, _| {
                        builds.push(key(material));
                        Err("simulated device rejection".into())
                    })
                    .is_none()
            );
            assert!(cache.resolve_with(path, |_, _| unreachable!()).is_none());
            cache.end_frame();
        }
        assert_eq!(
            builds,
            [
                key(&compiled(&samples::starter())),
                key(&compiled(&samples::animated_rim()))
            ]
        );
    }
}
