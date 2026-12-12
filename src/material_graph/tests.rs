use super::compile::{CompileOptions, compile, validate, validate_wgsl};
use super::graph::{
    Endpoint, Link, MaterialGraph, NodeId, NodeKind, NoiseKind, PinType, SampleMode, TEMPLATES,
};
use super::samples;

/// A fragment entry point that calls the material, so naga checks it in fragment context
/// (texture sampling needs implicit derivatives and uniform control flow).
const TEST_HOST: &str = "
@fragment
fn test_fs(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
) -> @location(0) vec4<f32> {
    var input: MaterialInput;
    input.world_position = position;
    input.world_normal = normalize(normal);
    input.world_tangent = vec3<f32>(1.0, 0.0, 0.0);
    input.world_bitangent = vec3<f32>(0.0, 1.0, 0.0);
    input.view_direction = vec3<f32>(0.0, 0.0, 1.0);
    input.uv = uv;
    input.time = 0.0;
    let surface = material_surface(input);
    return vec4<f32>(surface.base_color * surface.occlusion + surface.emissive, surface.opacity);
}
";

fn assert_compiles(graph: &MaterialGraph) -> super::compile::CompiledMaterial {
    let compiled = compile(graph, &CompileOptions::default())
        .unwrap_or_else(|errors| panic!("{} failed: {errors:#?}", graph.name));
    let host = format!("{}{TEST_HOST}", compiled.wgsl);
    validate_wgsl(&host)
        .unwrap_or_else(|error| panic!("{} host failed:\n{error}\n{host}", graph.name));
    compiled
}

fn link(graph: &mut MaterialGraph, from: NodeId, from_pin: &str, to: NodeId, to_pin: &str) {
    graph
        .connect(Endpoint::new(from, from_pin), Endpoint::new(to, to_pin))
        .unwrap_or_else(|error| panic!("{from}.{from_pin} -> {to}.{to_pin}: {error}"));
}

fn output(graph: &MaterialGraph) -> NodeId {
    graph.output_node().expect("output exists")
}

#[test]
fn default_graph_compiles() {
    let compiled = assert_compiles(&MaterialGraph::default());
    assert!(
        compiled
            .wgsl
            .contains("fn material_surface(input: MaterialInput) -> MaterialSurface")
    );
    assert!(compiled.textures.is_empty());
    assert!(!compiled.uses_time);
}

#[test]
fn sample_graphs_pass_naga_validation() {
    for graph in [
        samples::starter(),
        samples::layered_ground(),
        samples::animated_rim(),
    ] {
        assert_compiles(&graph);
    }
}

#[test]
fn every_node_kind_generates_valid_wgsl() {
    // Feed each template into a Multiply (or straight into the output) so every node is
    // reachable, with all its inputs left at defaults or fed from a texture.
    for template in TEMPLATES {
        let mut graph = MaterialGraph::default();
        let out = output(&graph);
        let kind = (template.make)();
        let id = graph.add_node(kind.clone(), [0.0, 0.0]);
        let texture = graph.add_node(
            NodeKind::Texture {
                path: String::new(),
            },
            [0.0, 0.0],
        );
        for spec in kind.inputs() {
            if spec.kind == super::graph::PinKind::Fixed(PinType::Texture) {
                link(&mut graph, texture, "texture", id, spec.id);
            }
        }
        let outputs = kind.outputs();
        if let Some(first) = outputs.first() {
            if first.kind == super::graph::PinKind::Fixed(PinType::Texture) {
                let sample = graph.add_node(
                    NodeKind::TextureSample {
                        mode: SampleMode::Linear,
                    },
                    [0.0; 2],
                );
                link(&mut graph, id, first.id, sample, "texture");
                link(&mut graph, sample, "rgb", out, "base_color");
            } else {
                // Every output pin goes somewhere, through a Dot that accepts any numeric type.
                for spec in outputs {
                    let dot = graph.add_node(NodeKind::Dot, [0.0; 2]);
                    link(&mut graph, id, spec.id, dot, "a");
                    let add = graph.add_node(NodeKind::Add, [0.0; 2]);
                    link(&mut graph, dot, "result", add, "a");
                    if let Some(previous) =
                        graph.link_into(&Endpoint::new(out, "roughness")).cloned()
                    {
                        link(&mut graph, previous.from.node, &previous.from.pin, add, "b");
                    }
                    link(&mut graph, add, "result", out, "roughness");
                }
            }
        }
        graph.name = template.name.to_string();
        let compiled = assert_compiles(&graph);
        if matches!(kind, NodeKind::Time) {
            assert!(compiled.uses_time);
        }
    }
}

#[test]
fn float_splats_into_vectors() {
    let mut graph = MaterialGraph::default();
    let out = output(&graph);
    let value = graph.add_node(NodeKind::Float { value: 0.25 }, [0.0; 2]);
    link(&mut graph, value, "value", out, "base_color");
    let compiled = assert_compiles(&graph);
    assert!(compiled.wgsl.contains("vec3<f32>(n"), "{}", compiled.wgsl);
}

#[test]
fn generic_nodes_take_the_widest_input() {
    let mut graph = MaterialGraph::default();
    let out = output(&graph);
    let color = graph.add_node(
        NodeKind::Color {
            value: [1.0, 0.5, 0.25, 1.0],
        },
        [0.0; 2],
    );
    let noise = graph.add_node(
        NodeKind::Noise {
            noise: NoiseKind::Gradient,
        },
        [0.0; 2],
    );
    let multiply = graph.add_node(NodeKind::Multiply, [0.0; 2]);
    link(&mut graph, noise, "value", multiply, "a");
    link(&mut graph, color, "rgb", multiply, "b");
    link(&mut graph, multiply, "result", out, "base_color");
    let compiled = assert_compiles(&graph);
    assert!(
        compiled
            .wgsl
            .contains(&format!("let n{multiply}_result: vec3<f32>"))
    );
    assert_eq!(
        super::compile::output_type(&graph, &Endpoint::new(multiply, "result")),
        Some(PinType::Vec3)
    );
}

#[test]
fn type_errors_are_reported() {
    // vec2 into a vec3 input: no implicit truncation or padding.
    let mut graph = MaterialGraph::default();
    let out = output(&graph);
    let uv = graph.add_node(
        NodeKind::Uv {
            tiling: [1.0; 2],
            offset: [0.0; 2],
        },
        [0.0; 2],
    );
    assert!(
        graph
            .connect(Endpoint::new(uv, "value"), Endpoint::new(out, "base_color"))
            .unwrap_err()
            .contains("expects vec3")
    );
    // Bypass the editor check to make sure validation catches it too.
    graph.links.push(Link {
        from: Endpoint::new(uv, "value"),
        to: Endpoint::new(out, "base_color"),
    });
    let errors = validate(&graph);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].node, Some(out));
    assert!(
        errors[0]
            .message
            .contains("Base Color expects vec3 but receives vec2")
    );

    // Two different vector widths into one generic node.
    let mut graph = MaterialGraph::default();
    let out = output(&graph);
    let a = graph.add_node(NodeKind::Vector2 { value: [1.0; 2] }, [0.0; 2]);
    let b = graph.add_node(NodeKind::Vector3 { value: [1.0; 3] }, [0.0; 2]);
    let add = graph.add_node(NodeKind::Add, [0.0; 2]);
    link(&mut graph, a, "value", add, "a");
    link(&mut graph, b, "value", add, "b");
    graph.links.push(Link {
        from: Endpoint::new(add, "result"),
        to: Endpoint::new(out, "base_color"),
    });
    let errors = validate(&graph);
    assert!(
        errors
            .iter()
            .any(|error| error.node == Some(add)
                && error.message.contains("A is vec2 but B is vec3")),
        "{errors:?}"
    );
    // The broken node does not cascade into an error on the output.
    assert!(
        errors.iter().all(|error| error.node != Some(out)),
        "{errors:?}"
    );

    // A texture into a math node, and a sampler with no texture.
    let mut graph = MaterialGraph::default();
    let out = output(&graph);
    let texture = graph.add_node(
        NodeKind::Texture {
            path: String::new(),
        },
        [0.0; 2],
    );
    let multiply = graph.add_node(NodeKind::Multiply, [0.0; 2]);
    assert!(
        graph
            .connect(
                Endpoint::new(texture, "texture"),
                Endpoint::new(multiply, "a")
            )
            .is_err()
    );
    graph.links.push(Link {
        from: Endpoint::new(texture, "texture"),
        to: Endpoint::new(multiply, "a"),
    });
    link(&mut graph, multiply, "result", out, "roughness");
    let sample = graph.add_node(
        NodeKind::TextureSample {
            mode: SampleMode::Color,
        },
        [0.0; 2],
    );
    link(&mut graph, sample, "rgb", out, "base_color");
    let messages: Vec<String> = validate(&graph)
        .into_iter()
        .map(|error| error.message)
        .collect();
    assert!(
        messages.iter().any(|m| m.contains("can't take a texture")),
        "{messages:?}"
    );
    assert!(
        messages
            .iter()
            .any(|m| m.contains("Texture is not connected")),
        "{messages:?}"
    );
}

#[test]
fn stray_nodes_do_not_block_compilation() {
    let mut graph = MaterialGraph::default();
    graph.add_node(
        NodeKind::TextureSample {
            mode: SampleMode::Color,
        },
        [0.0; 2],
    );
    assert_compiles(&graph);
}

#[test]
fn cycles_are_rejected() {
    let mut graph = MaterialGraph::default();
    let out = output(&graph);
    let a = graph.add_node(NodeKind::Add, [0.0; 2]);
    let b = graph.add_node(NodeKind::Multiply, [0.0; 2]);
    link(&mut graph, a, "result", b, "a");
    link(&mut graph, b, "result", out, "roughness");
    let error = graph
        .connect(Endpoint::new(b, "result"), Endpoint::new(a, "a"))
        .unwrap_err();
    assert!(error.contains("cycle"));
    assert!(
        graph
            .connect(Endpoint::new(a, "result"), Endpoint::new(a, "b"))
            .unwrap_err()
            .contains("cycle")
    );

    // A file could still contain one; validation must reject it.
    graph.links.push(Link {
        from: Endpoint::new(b, "result"),
        to: Endpoint::new(a, "a"),
    });
    let errors = validate(&graph);
    assert!(
        errors
            .iter()
            .any(|error| error.node.is_none() && error.message.contains("cycle through nodes")),
        "{errors:?}"
    );
    // Even when the cycle doesn't feed the output.
    let mut graph = MaterialGraph::default();
    let a = graph.add_node(NodeKind::Add, [0.0; 2]);
    let b = graph.add_node(NodeKind::Add, [0.0; 2]);
    graph.links.push(Link {
        from: Endpoint::new(a, "result"),
        to: Endpoint::new(b, "a"),
    });
    graph.links.push(Link {
        from: Endpoint::new(b, "result"),
        to: Endpoint::new(a, "a"),
    });
    assert!(compile(&graph, &CompileOptions::default()).is_err());
}

#[test]
fn output_node_is_required_and_unique() {
    let mut graph = MaterialGraph::default();
    graph.add_node(NodeKind::Output, [0.0; 2]);
    assert!(validate(&graph)[0].message.contains("more than one"));
    graph.nodes.clear();
    assert!(validate(&graph)[0].message.contains("no Material Output"));
}

#[test]
fn texture_bindings_follow_the_bind_group() {
    let graph = samples::layered_ground();
    let compiled = compile(&graph, &CompileOptions { bind_group: 1 }).expect("compiles");
    assert_eq!(compiled.textures.len(), 2);
    assert_eq!(compiled.textures[0].binding, 1);
    assert!(
        compiled
            .wgsl
            .contains("@group(1) @binding(0) var mg_sampler: sampler;")
    );
    assert!(
        compiled
            .wgsl
            .contains("@group(1) @binding(2) var mg_texture_2: texture_2d<f32>;")
    );
}

#[test]
fn save_and_load_round_trip() {
    let mut graph = samples::layered_ground();
    let out = output(&graph);
    graph
        .node_mut(out)
        .expect("output")
        .values
        .insert("metallic".to_string(), [0.75, 0.0, 0.0, 0.0]);
    for template in TEMPLATES {
        graph.add_node((template.make)(), [12.5, -3.0]);
    }
    let directory = tempfile::tempdir().expect("temp dir");
    let path = directory.path().join("ground.fwmat");
    graph.save(&path).expect("save");
    let loaded = MaterialGraph::load(&path).expect("load");
    assert_eq!(loaded, graph);
    let text = std::fs::read_to_string(&path).expect("read");
    assert!(text.contains("\"type\": \"height_blend\""), "{text}");
    assert!(MaterialGraph::from_json("{\"format\": 99, \"nodes\": []}").is_err());
    assert!(MaterialGraph::from_json("not json").is_err());
}
