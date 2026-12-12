//! Example graphs: the editor's starting material and test fixtures.

use super::graph::{Endpoint, MaterialGraph, NodeId, NodeKind, NoiseKind, SampleMode};

fn wire(graph: &mut MaterialGraph, from: NodeId, from_pin: &str, to: NodeId, to_pin: &str) {
    graph
        .connect(Endpoint::new(from, from_pin), Endpoint::new(to, to_pin))
        .expect("sample graphs are valid");
}

/// A tinted, noise-roughened surface: the editor's default material.
pub fn starter() -> MaterialGraph {
    let mut graph = MaterialGraph {
        name: "Starter".to_string(),
        ..MaterialGraph::default()
    };
    let out = graph.output_node().expect("default graph has an output");
    let color = graph.add_node(
        NodeKind::Color {
            value: [0.62, 0.18, 0.08, 1.0],
        },
        [-120.0, -40.0],
    );
    let noise = graph.add_node(
        NodeKind::Noise {
            noise: NoiseKind::Gradient,
        },
        [-120.0, 120.0],
    );
    graph
        .node_mut(noise)
        .expect("noise")
        .values
        .insert("scale".to_string(), [14.0, 0.0, 0.0, 0.0]);
    let lerp = graph.add_node(NodeKind::Lerp, [120.0, 140.0]);
    graph.node_mut(lerp).expect("lerp").values.extend([
        ("a".to_string(), [0.25, 0.0, 0.0, 0.0]),
        ("b".to_string(), [0.7, 0.0, 0.0, 0.0]),
    ]);
    wire(&mut graph, color, "rgb", out, "base_color");
    wire(&mut graph, noise, "value", lerp, "t");
    wire(&mut graph, lerp, "result", out, "roughness");
    graph
}

/// Two ground textures height-blended by a noise mask, with tiled UVs.
pub fn layered_ground() -> MaterialGraph {
    let mut graph = MaterialGraph {
        name: "Layered Ground".to_string(),
        ..MaterialGraph::default()
    };
    let out = graph.output_node().expect("default graph has an output");
    graph.node_mut(out).expect("output").position = [620.0, 0.0];
    let uv = graph.add_node(
        NodeKind::Uv {
            tiling: [3.0, 1.5],
            offset: [0.0, 0.0],
        },
        [-420.0, 40.0],
    );
    let soil = graph.add_node(
        NodeKind::Texture {
            path: "assets/woodland/Ground037/Ground037_1K-JPG_Color.jpg".to_string(),
        },
        [-420.0, -160.0],
    );
    let moss = graph.add_node(
        NodeKind::Texture {
            path: "assets/woodland/Ground085/Ground085_1K-JPG_Color.jpg".to_string(),
        },
        [-420.0, 200.0],
    );
    let soil_sample = graph.add_node(
        NodeKind::TextureSample {
            mode: SampleMode::Color,
        },
        [-180.0, -160.0],
    );
    let moss_sample = graph.add_node(
        NodeKind::TextureSample {
            mode: SampleMode::Color,
        },
        [-180.0, 160.0],
    );
    let noise = graph.add_node(
        NodeKind::Noise {
            noise: NoiseKind::Value,
        },
        [-180.0, 420.0],
    );
    graph
        .node_mut(noise)
        .expect("noise")
        .values
        .insert("scale".to_string(), [4.0, 0.0, 0.0, 0.0]);
    let blend = graph.add_node(NodeKind::HeightBlend, [120.0, 0.0]);
    let rough = graph.add_node(NodeKind::OneMinus, [380.0, 200.0]);
    wire(&mut graph, soil, "texture", soil_sample, "texture");
    wire(&mut graph, moss, "texture", moss_sample, "texture");
    wire(&mut graph, uv, "value", soil_sample, "uv");
    wire(&mut graph, uv, "value", moss_sample, "uv");
    wire(&mut graph, soil_sample, "rgb", blend, "a");
    wire(&mut graph, moss_sample, "rgb", blend, "b");
    wire(&mut graph, soil_sample, "g", blend, "height_a");
    wire(&mut graph, moss_sample, "g", blend, "height_b");
    wire(&mut graph, noise, "value", blend, "mask");
    wire(&mut graph, blend, "result", out, "base_color");
    wire(&mut graph, moss_sample, "g", rough, "x");
    wire(&mut graph, rough, "result", out, "roughness");
    graph
}

/// A metal ball with an animated, noise-broken fresnel glow.
pub fn animated_rim() -> MaterialGraph {
    let mut graph = MaterialGraph {
        name: "Animated Rim".to_string(),
        ..MaterialGraph::default()
    };
    let out = graph.output_node().expect("default graph has an output");
    graph.node_mut(out).expect("output").values.extend([
        ("metallic".to_string(), [1.0, 0.0, 0.0, 0.0]),
        ("roughness".to_string(), [0.3, 0.0, 0.0, 0.0]),
        ("base_color".to_string(), [0.9, 0.7, 0.35, 1.0]),
    ]);
    let fresnel = graph.add_node(NodeKind::Fresnel, [-300.0, 0.0]);
    let time = graph.add_node(NodeKind::Time, [-560.0, 160.0]);
    let uv = graph.add_node(
        NodeKind::Uv {
            tiling: [6.0, 3.0],
            offset: [0.0, 0.0],
        },
        [-560.0, 260.0],
    );
    let split = graph.add_node(NodeKind::Split, [-560.0, 360.0]);
    let combine = graph.add_node(NodeKind::Combine, [-300.0, 300.0]);
    let add = graph.add_node(NodeKind::Add, [-120.0, 300.0]);
    let noise = graph.add_node(
        NodeKind::Noise {
            noise: NoiseKind::Gradient,
        },
        [60.0, 300.0],
    );
    let multiply = graph.add_node(NodeKind::Multiply, [60.0, 60.0]);
    let tint = graph.add_node(
        NodeKind::Color {
            value: [0.2, 0.8, 1.6, 1.0],
        },
        [60.0, -120.0],
    );
    let glow = graph.add_node(NodeKind::Multiply, [300.0, 0.0]);
    let world = graph.add_node(NodeKind::WorldPosition, [-800.0, 360.0]);
    let up = graph.add_node(
        NodeKind::Vector3 {
            value: [0.0, 1.0, 0.0],
        },
        [-800.0, 460.0],
    );
    let dot = graph.add_node(NodeKind::Dot, [-560.0, 480.0]);
    let clamp = graph.add_node(NodeKind::Clamp, [-300.0, 480.0]);
    graph
        .node_mut(clamp)
        .expect("clamp")
        .values
        .insert("min".to_string(), [0.35, 0.0, 0.0, 0.0]);
    let power = graph.add_node(NodeKind::Power, [-120.0, 480.0]);
    wire(&mut graph, uv, "value", add, "a");
    wire(&mut graph, time, "value", split, "x");
    wire(&mut graph, split, "x", combine, "y");
    wire(&mut graph, combine, "xy", add, "b");
    wire(&mut graph, add, "result", noise, "uv");
    wire(&mut graph, fresnel, "value", multiply, "a");
    wire(&mut graph, noise, "value", multiply, "b");
    wire(&mut graph, tint, "rgb", glow, "a");
    wire(&mut graph, multiply, "result", glow, "b");
    wire(&mut graph, glow, "result", out, "emissive");
    wire(&mut graph, world, "value", dot, "a");
    wire(&mut graph, up, "value", dot, "b");
    wire(&mut graph, dot, "result", clamp, "x");
    wire(&mut graph, clamp, "result", power, "base");
    wire(&mut graph, power, "result", out, "ao");
    graph
}
