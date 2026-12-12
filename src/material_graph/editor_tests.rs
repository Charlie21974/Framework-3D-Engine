//! Tests for the Material Editor: file confinement, saving, undo and a headless draw.

use std::{
    future::Future,
    path::Path,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
};

use eframe::{
    egui::{self, Rect, vec2},
    egui_wgpu::{self, RenderState, RendererOptions, WgpuConfiguration},
};

use super::{
    component,
    editor::{
        MATERIALS_DIR, MAX_FILE_BYTES, MaterialEditor, Sample, check_relative, list_materials,
        normalize_name, read_material, resolve_inside, write_material,
    },
    graph::{EXTENSION, Endpoint, NodeKind},
    samples,
};
use crate::{
    geometry::MeshKind,
    scene::{Entity, Scene},
};

// -- Helpers -------------------------------------------------------------------------------

fn block_on<T>(future: impl Future<Output = T>) -> T {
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

/// A GPU context without a window, or `None` on machines without a usable adapter.
fn render_state() -> Option<RenderState> {
    let configuration = WgpuConfiguration::default();
    let instance = block_on(configuration.wgpu_setup.new_instance());
    block_on(RenderState::create(
        &configuration,
        &instance,
        None,
        RendererOptions::default(),
    ))
    .ok()
}

fn project() -> tempfile::TempDir {
    tempfile::tempdir().expect("temp dir")
}

fn editor_in(project: &tempfile::TempDir) -> MaterialEditor {
    let mut editor = MaterialEditor::new(None);
    // One headless frame points the editor at the project folder.
    draw(&mut editor, project.path());
    editor
}

fn draw(editor: &mut MaterialEditor, project: &Path) -> egui::FullOutput {
    let context = egui::Context::default();
    crate::ui::theme::apply(&context);
    frame(&context, editor, project, vec2(1100.0, 700.0))
}

fn frame(
    context: &egui::Context,
    editor: &mut MaterialEditor,
    project: &Path,
    size: egui::Vec2,
) -> egui::FullOutput {
    frame_with(context, editor, project, size, &mut Scene::empty(), None).0
}

fn frame_with(
    context: &egui::Context,
    editor: &mut MaterialEditor,
    project: &Path,
    size: egui::Vec2,
    scene: &mut Scene,
    selected: Option<u32>,
) -> (egui::FullOutput, bool) {
    let input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, size)),
        ..Default::default()
    };
    let mut changed = false;
    let output = context.run(input, |context| {
        egui::CentralPanel::default().show(context, |ui| {
            changed |= editor.ui(ui, project, scene, selected);
        });
    });
    (output, changed)
}

/// A scene with a mesh (id 1), a locked mesh (2), a mesh under a locked parent (4 under 3)
/// and an entity without a mesh (5).
fn assign_scene() -> Scene {
    let mut scene = Scene::empty();
    let mut add = |id: u32, mesh: bool, locked: bool, parent: Option<u32>| {
        scene.entities.push(Entity {
            id,
            name: format!("E{id}"),
            mesh: mesh.then_some(MeshKind::Sphere),
            locked,
            parent,
            ..Default::default()
        });
    };
    add(1, true, false, None);
    add(2, true, true, None);
    add(3, false, true, None);
    add(4, true, false, Some(3));
    add(5, false, false, None);
    scene
}

fn materials(project: &tempfile::TempDir) -> std::path::PathBuf {
    project.path().join(MATERIALS_DIR)
}

// -- File confinement ----------------------------------------------------------------------

#[test]
fn names_are_normalized_and_confined() {
    assert_eq!(normalize_name("rock").unwrap(), "rock.fwmat");
    assert_eq!(
        normalize_name(" materials\\a/b.fwmat ").unwrap(),
        "a/b.fwmat"
    );
    for bad in [
        "",
        "../escape",
        "a/../../escape",
        "/etc/passwd",
        "C:/Windows/x",
        "C:\\x",
        "a//b",
        ".hidden",
        "a/.hidden/b",
        "bad*name",
    ] {
        assert!(normalize_name(bad).is_err(), "{bad:?} should be refused");
    }
    assert!(check_relative("x.txt").is_err());
    assert!(check_relative("../x.fwmat").is_err());
    assert!(check_relative("/x.fwmat").is_err());
    assert!(check_relative("sub/x.fwmat").is_ok());
}

#[test]
fn writes_and_reads_stay_inside_the_folder() {
    let root = project();
    let dir = materials(&root);
    let graph = samples::starter();
    write_material(&dir, "ok.fwmat", &graph, true).unwrap();
    write_material(&dir, "sub/deep.fwmat", &graph, true).unwrap();
    assert!(write_material(&dir, "ok.fwmat", &graph, true).is_err());
    write_material(&dir, "ok.fwmat", &graph, false).unwrap();

    for bad in [
        "../escape.fwmat",
        "sub/../../escape.fwmat",
        "/abs.fwmat",
        "C:/abs.fwmat",
    ] {
        assert!(write_material(&dir, bad, &graph, false).is_err(), "{bad}");
        assert!(read_material(&dir, bad).is_err(), "{bad}");
        assert!(resolve_inside(&dir, bad).is_err(), "{bad}");
    }
    assert!(!root.path().join("escape.fwmat").exists());
    assert_eq!(list_materials(&dir), ["ok.fwmat", "sub/deep.fwmat"]);
}

#[test]
fn oversized_and_broken_files_are_refused() {
    let root = project();
    let dir = materials(&root);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("big.fwmat"), vec![b' '; MAX_FILE_BYTES + 10]).unwrap();
    std::fs::write(dir.join("junk.fwmat"), "not json").unwrap();
    assert!(
        read_material(&dir, "big.fwmat")
            .unwrap_err()
            .contains("over")
    );
    assert!(read_material(&dir, "junk.fwmat").is_err());
    assert!(read_material(&dir, "missing.fwmat").is_err());
}

// -- Saving, dirty flag and undo -------------------------------------------------------------

#[test]
fn save_and_open_round_trip() {
    let root = project();
    let mut editor = editor_in(&root);
    assert!(editor.current_path().is_none());
    editor.new_from(Sample::LayeredGround);
    let graph = editor.graph().clone();
    editor.save_as("ground").unwrap();
    assert_eq!(editor.file_name(), Some("ground.fwmat"));
    assert_eq!(
        editor.current_path(),
        Some(materials(&root).join("ground.fwmat").as_path())
    );
    assert!(materials(&root).join("ground.fwmat").is_file());

    editor.new_from(Sample::Starter);
    assert!(editor.current_path().is_none());
    editor.open("ground.fwmat").unwrap();
    assert_eq!(editor.graph(), &graph);
    assert!(!editor.is_dirty());
    assert!(
        editor.save_as("ground").is_err(),
        "Save As never overwrites"
    );
    assert!(editor.save_as("../outside").is_err());
}

#[test]
fn dirty_flag_follows_edits_saves_and_undo() {
    let root = project();
    let mut editor = editor_in(&root);
    assert!(!editor.is_dirty());
    editor.save_as("m").unwrap();
    assert!(!editor.is_dirty());

    let id = editor.add_node(NodeKind::Time, [0.0, 0.0]);
    assert!(editor.is_dirty());
    editor.save().unwrap();
    assert!(!editor.is_dirty());
    assert!(
        read_material(&materials(&root), "m.fwmat")
            .unwrap()
            .node(id)
            .is_some()
    );

    assert!(editor.undo());
    assert!(editor.is_dirty(), "undo moves away from the saved graph");
    assert!(editor.redo());
    assert!(!editor.is_dirty());

    editor.add_node(NodeKind::Time, [10.0, 10.0]);
    assert!(editor.is_dirty());
    editor.revert().unwrap();
    assert!(!editor.is_dirty());
    assert!(!editor.can_undo());
}

#[test]
fn undo_and_redo_restore_graphs() {
    let mut editor = MaterialEditor::new(None);
    let original = editor.graph().clone();
    let a = editor.add_node(NodeKind::Time, [0.0, 0.0]);
    let b = editor.add_node(NodeKind::Fresnel, [10.0, 0.0]);
    assert!(editor.graph().node(a).is_some() && editor.graph().node(b).is_some());
    assert!(editor.undo());
    assert!(editor.graph().node(b).is_none() && editor.graph().node(a).is_some());
    assert!(editor.can_redo());
    assert!(editor.undo());
    assert_eq!(editor.graph(), &original);
    assert!(!editor.undo());
    assert!(editor.redo() && editor.redo());
    assert!(editor.graph().node(b).is_some());
    assert!(!editor.redo());
    // A new edit clears the redo stack.
    editor.undo();
    editor.add_node(NodeKind::Time, [0.0, 50.0]);
    assert!(!editor.can_redo());
}

#[test]
fn undo_history_is_capped() {
    let mut editor = MaterialEditor::new(None);
    for step in 0..200 {
        editor.add_node(NodeKind::Time, [step as f32, 0.0]);
    }
    let mut steps = 0;
    while editor.undo() {
        steps += 1;
    }
    assert_eq!(steps, 64, "undo history is capped at 64 steps");
}

#[test]
fn connect_and_disconnect_through_the_editor() {
    let mut editor = MaterialEditor::new(None);
    let output = editor.graph().output_node().unwrap();
    let fresnel = editor.add_node(NodeKind::Fresnel, [0.0, 0.0]);
    let to = Endpoint::new(output, "roughness");
    let from = Endpoint::new(fresnel, "value");
    editor.connect(from.clone(), to.clone()).unwrap();
    assert!(editor.graph().link_into(&to).is_some());
    assert!(editor.compiled().is_some());

    // A float splats into a color input.
    let color = Endpoint::new(output, "base_color");
    editor.connect(from.clone(), color).unwrap();
    // A wire from an output back into itself is refused, with the graph unchanged.
    let before = editor.graph().clone();
    let normal = editor.add_node(NodeKind::WorldNormal, [0.0, 80.0]);
    let refused = editor.connect(
        Endpoint::new(normal, "value"),
        Endpoint::new(output, "roughness"),
    );
    assert!(refused.is_err(), "a vec3 does not fit a float input");
    assert_eq!(editor.graph().links, before.links);

    assert!(editor.disconnect(&to));
    assert!(editor.graph().link_into(&to).is_none());
    assert!(!editor.disconnect(&to));
    assert!(editor.undo());
    assert!(editor.graph().link_into(&to).is_some());
}

#[test]
fn compile_errors_are_reported_and_clear() {
    let mut editor = MaterialEditor::new(None);
    assert!(editor.compiled().is_some() && editor.errors().is_empty());
    let output = editor.graph().output_node().unwrap();
    assert!(
        !editor.remove_node(output),
        "the output node cannot be removed"
    );
    editor.edit(|graph| {
        graph.nodes.retain(|node| node.kind != NodeKind::Output);
        graph.links.clear();
    });
    assert!(editor.compiled().is_none());
    assert!(!editor.errors().is_empty());
    assert!(editor.undo());
    assert!(editor.compiled().is_some() && editor.errors().is_empty());
}

#[test]
fn moving_a_node_does_not_recompile() {
    let mut editor = MaterialEditor::new(None);
    let id = editor.add_node(NodeKind::Time, [0.0, 0.0]);
    let compiled = editor.compiled().cloned();
    editor.edit(|graph| graph.node_mut(id).unwrap().position = [50.0, 50.0]);
    assert_eq!(editor.compiled().cloned(), compiled);
    assert!(editor.can_undo());
}

#[test]
fn preview_draws_a_lit_sphere() {
    use super::{
        compile::{CompileOptions, compile},
        preview::{MaterialPreview, PREVIEW_MATERIAL_GROUP},
    };
    let Some(state) = render_state() else {
        eprintln!("no GPU adapter; skipping the preview pixel test");
        return;
    };
    let mut preview = MaterialPreview::new(&state);
    for sample in Sample::ALL {
        let compiled = compile(&sample.graph(), &CompileOptions::default()).unwrap();
        let compiled = compile(
            &sample.graph(),
            &CompileOptions {
                bind_group: PREVIEW_MATERIAL_GROUP,
            },
        )
        .unwrap_or(compiled);
        let warnings = preview.set_material(&compiled, None).unwrap();
        eprintln!("{}: {warnings:?}", sample.label());
        preview.render(1.0);
        let image = preview.read_pixels();
        let center = image.get_pixel(image.width() / 2, image.height() / 2).0;
        let corner = image.get_pixel(2, 2).0;
        eprintln!("{}: center {center:?} corner {corner:?}", sample.label());
        let _ = image.save(
            std::env::temp_dir().join(format!("preview_{}.png", sample.label().replace(' ', "_"))),
        );
        assert_ne!(center, corner, "{} draws a sphere", sample.label());
    }
}
// -- Assign to selection -------------------------------------------------------------------

#[test]
fn assign_is_refused_until_the_graph_is_saved() {
    let root = project();
    let mut editor = editor_in(&root);
    let mut scene = assign_scene();
    // Unsaved graph.
    assert_eq!(
        editor.assign_to_selection(&mut scene, Some(1)),
        Err("Save the graph first")
    );
    editor.save_as("stone").unwrap();
    // Dirty graph.
    editor.add_node(NodeKind::Time, [0.0, 0.0]);
    assert_eq!(
        editor.assign_to_selection(&mut scene, Some(1)),
        Err("Save the graph first")
    );
    assert!(!scene.entities[0].has_component(component::KEY));
    editor.save().unwrap();
    assert!(editor.assign_to_selection(&mut scene, Some(1)).is_ok());
}

#[test]
fn assign_refuses_bad_selections() {
    let root = project();
    let mut editor = editor_in(&root);
    editor.save_as("stone").unwrap();
    let mut scene = assign_scene();
    assert_eq!(
        editor.assign_to_selection(&mut scene, None),
        Err("Select a mesh")
    );
    assert_eq!(
        editor.assign_to_selection(&mut scene, Some(99)),
        Err("Select a mesh")
    );
    assert_eq!(
        editor.assign_to_selection(&mut scene, Some(5)),
        Err("Select a mesh"),
        "no mesh"
    );
    assert_eq!(
        editor.assign_to_selection(&mut scene, Some(2)),
        Err("Selection is locked")
    );
    assert_eq!(
        editor.assign_to_selection(&mut scene, Some(4)),
        Err("Selection is locked"),
        "a locked ancestor counts"
    );
    assert!(scene.entities.iter().all(|e| e.components.is_empty()));
}

#[test]
fn assign_stores_a_project_relative_path_and_clear_removes_it() {
    let root = project();
    let mut editor = editor_in(&root);
    editor.save_as("rocks/stone").unwrap();
    let mut scene = assign_scene();
    editor.assign_to_selection(&mut scene, Some(1)).unwrap();
    assert_eq!(
        scene.entities[0].components[component::KEY],
        serde_json::json!({"path": "materials/rocks/stone.fwmat"})
    );
    assert!(component::graph_name("materials/rocks/stone.fwmat").is_ok());
    assert_eq!(
        MaterialEditor::selection_graph(&scene, Some(1)).as_deref(),
        Some("materials/rocks/stone.fwmat")
    );
    assert_eq!(MaterialEditor::selection_graph(&scene, Some(2)), None);

    assert!(MaterialEditor::clear_selection(&mut scene, Some(1)));
    assert!(!scene.entities[0].has_component(component::KEY));
    assert!(!MaterialEditor::clear_selection(&mut scene, Some(1)));

    // A locked mesh keeps its component.
    scene.entities[1].components.insert(
        component::KEY.to_owned(),
        serde_json::json!({"path": "materials/x.fwmat"}),
    );
    assert!(!MaterialEditor::clear_selection(&mut scene, Some(2)));
    assert!(scene.entities[1].has_component(component::KEY));
}

#[test]
fn assign_row_draws_and_reports_no_change_when_idle() {
    let root = project();
    let mut editor = editor_in(&root);
    editor.save_as("stone").unwrap();
    let mut scene = assign_scene();
    let context = egui::Context::default();
    crate::ui::theme::apply(&context);
    let size = vec2(1000.0, 640.0);
    for selected in [None, Some(1), Some(2), Some(5)] {
        let (_, changed) = frame_with(
            &context,
            &mut editor,
            root.path(),
            size,
            &mut scene,
            selected,
        );
        assert!(!changed);
    }
    editor.assign_to_selection(&mut scene, Some(1)).unwrap();
    let (output, changed) = frame_with(
        &context,
        &mut editor,
        root.path(),
        size,
        &mut scene,
        Some(1),
    );
    assert!(!changed && !output.shapes.is_empty());
}

// -- Headless drawing --------------------------------------------------------------------------

#[test]
fn draws_headless_without_a_preview() {
    let root = project();
    let mut editor = MaterialEditor::new(None);
    assert!(!editor.has_preview());
    let context = egui::Context::default();
    crate::ui::theme::apply(&context);
    for sample in Sample::ALL {
        editor.new_from(sample);
        for _ in 0..3 {
            let output = frame(&context, &mut editor, root.path(), vec2(1000.0, 640.0));
            assert!(!output.shapes.is_empty());
        }
    }
    // Narrow and tiny panels must not panic either.
    for size in [vec2(300.0, 200.0), vec2(80.0, 60.0)] {
        frame(&context, &mut editor, root.path(), size);
    }
    editor.save_as("drawn").unwrap();
    frame(&context, &mut editor, root.path(), vec2(1000.0, 640.0));
}

#[test]
fn draws_headless_with_a_preview() {
    let Some(state) = render_state() else {
        eprintln!("no GPU adapter; skipping the preview draw test");
        return;
    };
    let root = project();
    let mut editor = MaterialEditor::new(Some(&state));
    assert!(editor.has_preview());
    let context = egui::Context::default();
    crate::ui::theme::apply(&context);
    for sample in Sample::ALL {
        editor.new_from(sample);
        for _ in 0..3 {
            frame(&context, &mut editor, root.path(), vec2(1000.0, 640.0));
        }
        assert!(editor.compiled().is_some());
        assert_eq!(editor.preview_error(), None);
        assert!(
            editor.status().is_none_or(|(error, _)| !error),
            "{:?}",
            editor.status()
        );
    }
    // A graph the preview cannot build keeps the editor alive and reports the problem.
    editor.edit(|graph| {
        let _ = graph.add_node(
            NodeKind::Texture {
                path: "../../secret.png".into(),
            },
            [0.0, 300.0],
        );
    });
    frame(&context, &mut editor, root.path(), vec2(1000.0, 640.0));
    // Switching project folders keeps working.
    let other = project();
    frame(&context, &mut editor, other.path(), vec2(1000.0, 640.0));
}

/// Renders the panel with its live preview into a PNG. Run with
/// `MATERIAL_EDITOR_SHOT=path.png cargo test --locked material_editor_screenshot -- --nocapture`.
#[test]
fn material_editor_screenshot() {
    let Some(path) = std::env::var_os("MATERIAL_EDITOR_SHOT") else {
        return;
    };
    let state = render_state().expect("a GPU adapter for the screenshot");
    let root = project();
    let dir = materials(&root);
    for (name, sample) in [
        ("starter", Sample::Starter),
        ("layered_ground", Sample::LayeredGround),
        ("animated_rim", Sample::AnimatedRim),
    ] {
        write_material(&dir, &format!("{name}.{EXTENSION}"), &sample.graph(), true).unwrap();
    }
    let mut editor = MaterialEditor::new(Some(&state));
    let context = egui::Context::default();
    crate::ui::theme::apply(&context);
    let size = vec2(1180.0, 720.0);
    let textures = std::cell::RefCell::new(Vec::new());
    // A selected mesh already using the layered ground graph shows the assign row.
    let scene = std::cell::RefCell::new(assign_scene());
    scene.borrow_mut().entities[0].components.insert(
        component::KEY.to_owned(),
        serde_json::json!({"path": "materials/layered_ground.fwmat"}),
    );
    let run = |editor: &mut MaterialEditor| {
        // The preview rebuilds at most every 60 ms.
        std::thread::sleep(std::time::Duration::from_millis(70));
        let (mut output, _) = frame_with(
            &context,
            editor,
            root.path(),
            size,
            &mut scene.borrow_mut(),
            Some(1),
        );
        textures.borrow_mut().append(&mut output.textures_delta.set);
        output
    };
    run(&mut editor);
    for (file, suffix) in [
        ("animated_rim.fwmat", ""),
        ("layered_ground.fwmat", "_ground"),
    ] {
        editor.open(file).unwrap();
        let mut output = None;
        for _ in 0..6 {
            output = Some(run(&mut editor));
        }
        let image = paint(
            &state,
            &context,
            output.unwrap(),
            textures.borrow().clone(),
            size,
        );
        let target = Path::new(&path);
        let stem = target.file_stem().unwrap().to_string_lossy();
        image
            .save(target.with_file_name(format!("{stem}{suffix}.png")))
            .expect("write the screenshot");
    }
}
/// Rasterize one egui frame with the render state's renderer.
fn paint(
    state: &RenderState,
    context: &egui::Context,
    output: egui::FullOutput,
    textures: Vec<(egui::TextureId, egui::epaint::ImageDelta)>,
    size: egui::Vec2,
) -> image::RgbaImage {
    let (width, height) = (size.x as u32, size.y as u32);
    let device = &state.device;
    let jobs = context.tessellate(output.shapes, output.pixels_per_point);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("screenshot"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: state.target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let screen = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [width, height],
        pixels_per_point: output.pixels_per_point,
    };
    {
        let mut renderer = state.renderer.write();
        for (id, delta) in &textures {
            renderer.update_texture(device, &state.queue, *id, delta);
        }
        let extra = renderer.update_buffers(device, &state.queue, &mut encoder, &jobs, &screen);
        state.queue.submit(extra);
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("screenshot"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        renderer.render(&mut pass.forget_lifetime(), &jobs, &screen);
    }
    let row = width * 4;
    let padded =
        row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("screenshot readback"),
        size: u64::from(padded * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let submission = state.queue.submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |result| {
        result.expect("map screenshot readback");
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(std::time::Duration::from_secs(10)),
        })
        .expect("GPU finished the readback");
    let mapped = buffer.slice(..).get_mapped_range();
    let mut pixels = Vec::with_capacity((row * height) as usize);
    for line in mapped.chunks_exact(padded as usize) {
        pixels.extend_from_slice(&line[..row as usize]);
    }
    drop(mapped);
    buffer.unmap();
    if matches!(
        state.target_format,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    ) {
        pixels
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .for_each(|pixel| pixel.swap(0, 2));
    }
    image::RgbaImage::from_raw(width, height, pixels).expect("screenshot size")
}
