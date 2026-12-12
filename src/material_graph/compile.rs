//! Validation (type checking with implicit float splat, cycle detection) and WGSL codegen.
//!
//! The generated module defines `MaterialInput`, `MaterialSurface`, the material's texture
//! bindings and `fn material_surface(input: MaterialInput) -> MaterialSurface`. A host shader
//! appends its own entry points and calls `material_surface` from a fragment shader.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;

use super::graph::{
    Endpoint, InputDefault, MaterialGraph, Node, NodeId, NodeKind, NoiseKind, PinKind, PinType,
    SampleMode,
};

/// The interface between a host shader and a generated material.
pub const MATERIAL_TYPES: &str = "\
struct MaterialInput {
    /// World-space position of the shaded point.
    world_position: vec3<f32>,
    /// Normalized, interpolated world-space geometry normal.
    world_normal: vec3<f32>,
    /// World-space direction of increasing UV.x, orthogonal to the normal.
    world_tangent: vec3<f32>,
    /// World-space direction of increasing UV.y, orthogonal to the normal.
    world_bitangent: vec3<f32>,
    /// Normalized direction from the surface towards the eye.
    view_direction: vec3<f32>,
    uv: vec2<f32>,
    /// Seconds, for animated materials.
    time: f32,
};

struct MaterialSurface {
    /// Linear RGB.
    base_color: vec3<f32>,
    metallic: f32,
    /// Perceptual roughness in [0, 1].
    roughness: f32,
    /// World-space shading normal, normalized.
    normal: vec3<f32>,
    occlusion: f32,
    /// Linear RGB radiance added after lighting.
    emissive: vec3<f32>,
    opacity: f32,
};
";

const HELPERS: &str = "\
fn mg_srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(c / 12.92, pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c > vec3<f32>(0.04045));
}

fn mg_safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let length_squared = dot(v, v);
    return select(fallback, v * inverseSqrt(max(length_squared, 1.0e-12)), length_squared > 1.0e-12);
}

fn mg_hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn mg_value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mg_hash12(i);
    let b = mg_hash12(i + vec2<f32>(1.0, 0.0));
    let c = mg_hash12(i + vec2<f32>(0.0, 1.0));
    let d = mg_hash12(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn mg_gradient(i: vec2<f32>) -> vec2<f32> {
    let angle = mg_hash12(i) * 6.2831853;
    return vec2<f32>(cos(angle), sin(angle));
}

fn mg_gradient_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = dot(mg_gradient(i), f);
    let b = dot(mg_gradient(i + vec2<f32>(1.0, 0.0)), f - vec2<f32>(1.0, 0.0));
    let c = dot(mg_gradient(i + vec2<f32>(0.0, 1.0)), f - vec2<f32>(0.0, 1.0));
    let d = dot(mg_gradient(i + vec2<f32>(1.0, 1.0)), f - vec2<f32>(1.0, 1.0));
    // 2D gradient noise stays within about +-0.71; remap to [0, 1].
    return clamp(mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 0.7071 + 0.5, 0.0, 1.0);
}

/// Reoriented normal mapping of two tangent-space normals in [-1, 1].
fn mg_normal_blend(base: vec3<f32>, detail: vec3<f32>) -> vec3<f32> {
    let t = base + vec3<f32>(0.0, 0.0, 1.0);
    let u = detail * vec3<f32>(-1.0, -1.0, 1.0);
    return mg_safe_normalize(t * dot(t, u) / max(t.z, 1.0e-4) - u, vec3<f32>(0.0, 0.0, 1.0));
}

fn mg_fresnel(normal: vec3<f32>, view: vec3<f32>, power: f32) -> f32 {
    let facing = clamp(dot(mg_safe_normalize(normal, view), view), 0.0, 1.0);
    return pow(clamp(1.0 - facing, 1.0e-6, 1.0), max(power, 1.0e-4));
}

fn mg_triplanar(
    map: texture_2d<f32>,
    map_sampler: sampler,
    position: vec3<f32>,
    normal: vec3<f32>,
    scale: f32,
    sharpness: f32,
) -> vec4<f32> {
    var weights = pow(max(abs(normal), vec3<f32>(1.0e-5)), vec3<f32>(max(sharpness, 1.0)));
    weights = weights / max(weights.x + weights.y + weights.z, 1.0e-5);
    let p = position * scale;
    let x = textureSample(map, map_sampler, p.zy);
    let y = textureSample(map, map_sampler, p.xz);
    let z = textureSample(map, map_sampler, p.xy);
    return x * weights.x + y * weights.y + z * weights.z;
}
";

/// A validation or codegen problem, optionally attached to a node.
#[derive(Clone, Debug, PartialEq)]
pub struct CompileError {
    pub node: Option<NodeId>,
    pub message: String,
}

impl CompileError {
    fn graph(message: impl Into<String>) -> Self {
        Self {
            node: None,
            message: message.into(),
        }
    }

    fn node(node: NodeId, message: impl Into<String>) -> Self {
        Self {
            node: Some(node),
            message: message.into(),
        }
    }
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.node {
            Some(node) => write!(f, "Node {node}: {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

/// A texture the material samples: bind a `texture_2d<f32>` at `binding`.
#[derive(Clone, Debug, PartialEq)]
pub struct TextureBinding {
    pub binding: u32,
    pub node: NodeId,
    pub path: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileOptions {
    /// The bind group holding the material sampler (binding 0) and textures (1..).
    pub bind_group: u32,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self { bind_group: 3 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompiledMaterial {
    /// WGSL defining the material types, bindings and `material_surface`.
    pub wgsl: String,
    pub bind_group: u32,
    /// Sampler at binding 0 of `bind_group` when this is not empty.
    pub textures: Vec<TextureBinding>,
    /// The material reads `input.time` and changes every frame.
    pub uses_time: bool,
    /// A wired or non-opaque Output opacity needs cutout passes.
    pub uses_opacity: bool,
}

/// Inferred pin types for the whole graph.
#[derive(Default)]
struct Typing {
    /// Nodes outside cycles, in dependency order.
    order: Vec<NodeId>,
    outputs: HashMap<(NodeId, usize), PinType>,
    generic: HashMap<NodeId, PinType>,
    /// Per-node type errors.
    node_errors: Vec<CompileError>,
    /// Structural errors: dangling links, cycles.
    graph_errors: Vec<CompileError>,
}

/// Index of the link feeding each (node, input index).
fn input_links(
    graph: &MaterialGraph,
    errors: &mut Vec<CompileError>,
) -> HashMap<(NodeId, usize), (NodeId, usize)> {
    let mut map = HashMap::new();
    for link in &graph.links {
        let (Some(source), Some(target)) = (graph.node(link.from.node), graph.node(link.to.node))
        else {
            errors.push(CompileError::graph(format!(
                "A wire refers to a missing node ({} -> {}).",
                link.from.node, link.to.node
            )));
            continue;
        };
        let Some(output) = source.kind.output_index(&link.from.pin) else {
            errors.push(CompileError::node(
                source.id,
                format!("{} has no output '{}'.", source.kind.title(), link.from.pin),
            ));
            continue;
        };
        let Some(input) = target.kind.input_index(&link.to.pin) else {
            errors.push(CompileError::node(
                target.id,
                format!("{} has no input '{}'.", target.kind.title(), link.to.pin),
            ));
            continue;
        };
        if map
            .insert((target.id, input), (source.id, output))
            .is_some()
        {
            errors.push(CompileError::node(
                target.id,
                format!("Input '{}' has more than one wire.", link.to.pin),
            ));
        }
    }
    map
}

fn default_type(kind: PinKind, default: InputDefault) -> Option<PinType> {
    match default {
        InputDefault::Value(_) => Some(match kind {
            PinKind::Fixed(ty) => ty,
            PinKind::Generic => PinType::Float,
        }),
        InputDefault::Uv => Some(PinType::Vec2),
        InputDefault::WorldNormal | InputDefault::FlatNormal => Some(PinType::Vec3),
        InputDefault::Required => None,
    }
}

fn analyze(graph: &MaterialGraph) -> Typing {
    let mut typing = Typing::default();
    let links = input_links(graph, &mut typing.graph_errors);

    // Kahn's algorithm; whatever is left over sits on a cycle.
    let mut indegree: HashMap<NodeId, usize> =
        graph.nodes.iter().map(|node| (node.id, 0)).collect();
    let mut downstream: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for (&(target, _), &(source, _)) in &links {
        *indegree.entry(target).or_default() += 1;
        downstream.entry(source).or_default().push(target);
    }
    // HashMap iteration order must not change shader source or texture binding order.
    for children in downstream.values_mut() {
        children.sort_unstable();
    }
    let mut ready: VecDeque<NodeId> = graph
        .nodes
        .iter()
        .filter(|node| indegree[&node.id] == 0)
        .map(|node| node.id)
        .collect();
    while let Some(id) = ready.pop_front() {
        typing.order.push(id);
        for &next in downstream.get(&id).into_iter().flatten() {
            let count = indegree.get_mut(&next).expect("node exists");
            *count -= 1;
            if *count == 0 {
                ready.push_back(next);
            }
        }
    }
    if typing.order.len() < graph.nodes.len() {
        let placed: HashSet<NodeId> = typing.order.iter().copied().collect();
        let mut cyclic: Vec<NodeId> = graph
            .nodes
            .iter()
            .map(|node| node.id)
            .filter(|id| !placed.contains(id))
            .collect();
        cyclic.sort_unstable();
        let names: Vec<String> = cyclic.iter().map(|id| id.to_string()).collect();
        typing.graph_errors.push(CompileError::graph(format!(
            "The graph has a cycle through nodes {}.",
            names.join(", ")
        )));
        for id in cyclic {
            typing
                .node_errors
                .push(CompileError::node(id, "This node is part of a cycle."));
        }
    }

    for &id in &typing.order {
        let node = graph.node(id).expect("ordered nodes exist");
        let specs = node.kind.inputs();
        let mut clean = true;
        let mut widest: Option<(usize, &str, PinType)> = None;
        for (index, spec) in specs.iter().enumerate() {
            let source_type = match links.get(&(id, index)) {
                Some(source) => match typing.outputs.get(source) {
                    Some(&ty) => ty,
                    None => {
                        // The source is broken; it reports its own error.
                        clean = false;
                        continue;
                    }
                },
                None => match default_type(spec.kind, spec.default) {
                    Some(ty) => ty,
                    None => {
                        typing.node_errors.push(CompileError::node(
                            id,
                            format!("{}: {} is not connected.", node.kind.title(), spec.label),
                        ));
                        clean = false;
                        continue;
                    }
                },
            };
            match spec.kind {
                PinKind::Fixed(expected) => {
                    if !source_type.converts_to(expected) {
                        typing.node_errors.push(CompileError::node(
                            id,
                            format!(
                                "{}: {} expects {} but receives {}.",
                                node.kind.title(),
                                spec.label,
                                expected.label(),
                                source_type.label()
                            ),
                        ));
                        clean = false;
                    }
                }
                PinKind::Generic => {
                    let Some(count) = source_type.components() else {
                        typing.node_errors.push(CompileError::node(
                            id,
                            format!(
                                "{}: {} can't take a texture.",
                                node.kind.title(),
                                spec.label
                            ),
                        ));
                        clean = false;
                        continue;
                    };
                    match widest {
                        Some((widest_count, label, ty))
                            if widest_count > 1 && count > 1 && count != widest_count =>
                        {
                            typing.node_errors.push(CompileError::node(
                                id,
                                format!(
                                    "{}: {} is {} but {} is {}; only floats convert implicitly.",
                                    node.kind.title(),
                                    label,
                                    ty.label(),
                                    spec.label,
                                    source_type.label()
                                ),
                            ));
                            clean = false;
                        }
                        Some((widest_count, ..)) if widest_count >= count => {}
                        _ => widest = Some((count, spec.label, source_type)),
                    }
                }
            }
        }
        let generic = widest.map_or(PinType::Float, |(.., ty)| ty);
        if clean {
            typing.generic.insert(id, generic);
        }
        for (index, spec) in node.kind.outputs().iter().enumerate() {
            match spec.kind {
                PinKind::Fixed(ty) => {
                    typing.outputs.insert((id, index), ty);
                }
                PinKind::Generic if clean => {
                    typing.outputs.insert((id, index), generic);
                }
                PinKind::Generic => {}
            }
        }
        if !clean {
            // Downstream nodes see an unknown type and stay quiet; fixed outputs are kept
            // so the editor can still check wire compatibility.
            typing.generic.remove(&id);
        }
    }
    typing
}

/// The type currently flowing out of an output pin, if it can be inferred.
pub fn output_type(graph: &MaterialGraph, from: &Endpoint) -> Option<PinType> {
    let node = graph.node(from.node)?;
    let index = node.kind.output_index(&from.pin)?;
    if let PinKind::Fixed(ty) = node.kind.outputs()[index].kind {
        return Some(ty);
    }
    analyze(graph).outputs.get(&(from.node, index)).copied()
}

/// Inferred types of every output pin that has one, keyed by (node, output index).
pub fn output_types(graph: &MaterialGraph) -> HashMap<(NodeId, usize), PinType> {
    analyze(graph).outputs
}

/// Every problem in the graph, without generating code.
#[cfg(test)]
pub fn validate(graph: &MaterialGraph) -> Vec<CompileError> {
    match compile(graph, &CompileOptions::default()) {
        Ok(_) => Vec::new(),
        Err(errors) => errors,
    }
}

fn lit(value: f32) -> String {
    let value = if value.is_finite() { value } else { 0.0 };
    // Concrete `f32` literals: naga rejects all-abstract builtin calls such as `mix(0.0, 1.0, 0.5)`
    // outside constant expressions.
    format!("{value:?}f")
}

fn constant(ty: PinType, value: [f32; 4]) -> String {
    match ty {
        PinType::Float => lit(value[0]),
        PinType::Vec2 => format!("vec2<f32>({}, {})", lit(value[0]), lit(value[1])),
        PinType::Vec3 => format!(
            "vec3<f32>({}, {}, {})",
            lit(value[0]),
            lit(value[1]),
            lit(value[2])
        ),
        PinType::Vec4 | PinType::Texture => format!(
            "vec4<f32>({}, {}, {}, {})",
            lit(value[0]),
            lit(value[1]),
            lit(value[2]),
            lit(value[3])
        ),
    }
}

fn convert(expression: String, from: PinType, to: PinType) -> String {
    if from == to || from == PinType::Texture {
        expression
    } else {
        format!("{}({expression})", to.wgsl())
    }
}

struct Generator<'a> {
    graph: &'a MaterialGraph,
    typing: &'a Typing,
    links: HashMap<(NodeId, usize), (NodeId, usize)>,
    /// Expression (variable or texture name) for each output pin.
    values: HashMap<(NodeId, usize), String>,
    body: String,
    textures: Vec<TextureBinding>,
    uses_time: bool,
}

impl Generator<'_> {
    /// The expression for an input, converted to `target`.
    fn input(&mut self, node: &Node, index: usize, target: PinType) -> String {
        let spec = node.kind.inputs()[index];
        if let Some(source) = self.links.get(&(node.id, index)) {
            let from = self.typing.outputs[source];
            return convert(self.values[source].clone(), from, target);
        }
        match spec.default {
            InputDefault::Value(_) => {
                let value = node.input_value(index).unwrap_or_default();
                match spec.kind {
                    PinKind::Fixed(ty) => convert(constant(ty, value), ty, target),
                    PinKind::Generic => {
                        convert(constant(PinType::Float, value), PinType::Float, target)
                    }
                }
            }
            InputDefault::Uv => "input.uv".to_string(),
            InputDefault::WorldNormal => "input.world_normal".to_string(),
            InputDefault::FlatNormal => "vec3<f32>(0.0, 0.0, 1.0)".to_string(),
            InputDefault::Required => "0.0".to_string(),
        }
    }

    /// The input at `index` converted to its declared type (generic inputs to `generic`).
    fn typed_input(&mut self, node: &Node, index: usize, generic: PinType) -> String {
        let target = match node.kind.inputs()[index].kind {
            PinKind::Fixed(ty) => ty,
            PinKind::Generic => generic,
        };
        self.input(node, index, target)
    }

    fn line(&mut self, text: &str) {
        let _ = writeln!(self.body, "    {text}");
    }

    fn decode(mode: SampleMode, raw: &str) -> String {
        match mode {
            SampleMode::Color => format!("vec4<f32>(mg_srgb_to_linear({raw}.rgb), {raw}.a)"),
            SampleMode::Linear => raw.to_string(),
            SampleMode::Normal => format!("vec4<f32>({raw}.rgb * 2.0 - 1.0, {raw}.a)"),
        }
    }

    /// Emit a node, returning one expression per output.
    fn emit(&mut self, node: &Node) -> Vec<String> {
        let id = node.id;
        let generic = self
            .typing
            .generic
            .get(&id)
            .copied()
            .unwrap_or(PinType::Float);
        let mut inputs = Vec::new();
        for index in 0..node.kind.inputs().len() {
            if node.kind.inputs()[index].kind != PinKind::Fixed(PinType::Texture) {
                let expression = self.typed_input(node, index, generic);
                inputs.push(expression);
            } else {
                let expression = self.input(node, index, PinType::Texture);
                inputs.push(expression);
            }
        }
        let zero = constant(generic, [0.0; 4]);
        let one = constant(generic, [1.0; 4]);
        match &node.kind {
            NodeKind::Float { value } => vec![lit(*value)],
            NodeKind::Vector2 { value } => {
                vec![constant(PinType::Vec2, [value[0], value[1], 0.0, 0.0])]
            }
            NodeKind::Vector3 { value } => {
                vec![constant(PinType::Vec3, [value[0], value[1], value[2], 0.0])]
            }
            NodeKind::Vector4 { value } => vec![constant(PinType::Vec4, *value)],
            NodeKind::Color { value } => vec![
                constant(PinType::Vec3, *value),
                lit(value[3]),
                constant(PinType::Vec4, *value),
            ],
            NodeKind::Texture { path } => {
                let binding = self.textures.len() as u32 + 1;
                self.textures.push(TextureBinding {
                    binding,
                    node: id,
                    path: path.clone(),
                });
                vec![format!("mg_texture_{binding}")]
            }
            NodeKind::TextureSample { mode } => {
                self.line(&format!(
                    "let n{id}_raw = textureSample({}, mg_sampler, {});",
                    inputs[0], inputs[1]
                ));
                let decoded = Self::decode(*mode, &format!("n{id}_raw"));
                self.line(&format!("let n{id}_sample = {decoded};"));
                ["rgb", "r", "g", "b", "a"]
                    .iter()
                    .map(|swizzle| format!("n{id}_sample.{swizzle}"))
                    .chain([format!("n{id}_sample")])
                    .collect()
            }
            NodeKind::Uv { tiling, offset } => vec![format!(
                "({} * {} + {})",
                inputs[0],
                constant(PinType::Vec2, [tiling[0], tiling[1], 0.0, 0.0]),
                constant(PinType::Vec2, [offset[0], offset[1], 0.0, 0.0])
            )],
            NodeKind::Time => {
                self.uses_time = true;
                vec!["input.time".to_string()]
            }
            NodeKind::WorldPosition => vec!["input.world_position".to_string()],
            NodeKind::WorldNormal => vec!["input.world_normal".to_string()],
            NodeKind::ViewDirection => vec!["input.view_direction".to_string()],
            NodeKind::Add => vec![format!("({} + {})", inputs[0], inputs[1])],
            NodeKind::Subtract => vec![format!("({} - {})", inputs[0], inputs[1])],
            NodeKind::Multiply => vec![format!("({} * {})", inputs[0], inputs[1])],
            NodeKind::Lerp => vec![format!("mix({}, {}, {})", inputs[0], inputs[1], inputs[2])],
            NodeKind::Clamp => vec![format!(
                "clamp({}, {}, {})",
                inputs[0], inputs[1], inputs[2]
            )],
            NodeKind::Power => vec![format!("pow(max({}, {zero}), {})", inputs[0], inputs[1])],
            NodeKind::OneMinus => vec![format!("({one} - {})", inputs[0])],
            NodeKind::Dot => vec![if generic == PinType::Float {
                format!("({} * {})", inputs[0], inputs[1])
            } else {
                format!("dot({}, {})", inputs[0], inputs[1])
            }],
            NodeKind::Split => {
                let count = generic.components().unwrap_or(1);
                ["x", "y", "z", "w"]
                    .iter()
                    .enumerate()
                    .map(|(index, component)| {
                        if count == 1 {
                            inputs[0].clone()
                        } else if index < count {
                            format!("{}.{component}", inputs[0])
                        } else {
                            "0.0".to_string()
                        }
                    })
                    .collect()
            }
            NodeKind::Combine => {
                let [x, y, z, w] = [&inputs[0], &inputs[1], &inputs[2], &inputs[3]];
                vec![
                    format!("vec4<f32>({x}, {y}, {z}, {w})"),
                    format!("vec3<f32>({x}, {y}, {z})"),
                    format!("vec2<f32>({x}, {y})"),
                ]
            }
            NodeKind::NormalBlend => {
                vec![format!("mg_normal_blend({}, {})", inputs[0], inputs[1])]
            }
            NodeKind::Fresnel => vec![format!(
                "mg_fresnel({}, input.view_direction, {})",
                inputs[0], inputs[1]
            )],
            NodeKind::Triplanar { mode } => {
                self.line(&format!(
                    "let n{id}_raw = mg_triplanar({}, mg_sampler, input.world_position, input.world_normal, {}, {});",
                    inputs[0], inputs[1], inputs[2]
                ));
                let decoded = Self::decode(*mode, &format!("n{id}_raw"));
                self.line(&format!("let n{id}_sample = {decoded};"));
                vec![format!("n{id}_sample.rgb"), format!("n{id}_sample")]
            }
            NodeKind::Noise { noise } => {
                let function = match noise {
                    NoiseKind::Value => "mg_value_noise",
                    NoiseKind::Gradient => "mg_gradient_noise",
                };
                vec![format!("{function}({} * {})", inputs[0], inputs[1])]
            }
            NodeKind::HeightBlend => {
                let [a, b, height_a, height_b, mask, contrast] = [
                    &inputs[0], &inputs[1], &inputs[2], &inputs[3], &inputs[4], &inputs[5],
                ];
                self.line(&format!("let n{id}_ha = {height_a} + (1.0 - {mask});"));
                self.line(&format!("let n{id}_hb = {height_b} + {mask};"));
                self.line(&format!(
                    "let n{id}_top = max(n{id}_ha, n{id}_hb) - max({contrast}, 0.0001);"
                ));
                self.line(&format!("let n{id}_wa = max(n{id}_ha - n{id}_top, 0.0);"));
                self.line(&format!("let n{id}_wb = max(n{id}_hb - n{id}_top, 0.0);"));
                vec![format!(
                    "(({a} * n{id}_wa + {b} * n{id}_wb) / (n{id}_wa + n{id}_wb))"
                )]
            }
            NodeKind::Output => {
                let names = [
                    "base_color",
                    "metallic",
                    "roughness",
                    "normal",
                    "ao",
                    "emissive",
                    "opacity",
                ];
                for (name, expression) in names.iter().zip(&inputs) {
                    self.line(&format!("let out_{name} = {expression};"));
                }
                Vec::new()
            }
        }
    }
}

/// Nodes the output depends on.
fn reachable(graph: &MaterialGraph, output: NodeId) -> HashSet<NodeId> {
    let mut seen = HashSet::new();
    let mut stack = vec![output];
    while let Some(id) = stack.pop() {
        if seen.insert(id) {
            stack.extend(
                graph
                    .links
                    .iter()
                    .filter(|link| link.to.node == id)
                    .map(|link| link.from.node),
            );
        }
    }
    seen
}

/// Validate the graph and generate its WGSL.
///
/// Cycles and broken wires anywhere are errors; type errors are reported for the nodes
/// that feed the output (stray nodes being edited don't block the material).
pub fn compile(
    graph: &MaterialGraph,
    options: &CompileOptions,
) -> Result<CompiledMaterial, Vec<CompileError>> {
    let typing = analyze(graph);
    let mut errors = typing.graph_errors.clone();
    let outputs: Vec<NodeId> = graph
        .nodes
        .iter()
        .filter(|node| node.kind == NodeKind::Output)
        .map(|node| node.id)
        .collect();
    let output = match outputs.as_slice() {
        [output] => Some(*output),
        [] => {
            errors.push(CompileError::graph(
                "The graph has no Material Output node.",
            ));
            None
        }
        _ => {
            errors.push(CompileError::graph(
                "The graph has more than one Material Output node.",
            ));
            None
        }
    };
    let used = output
        .map(|output| reachable(graph, output))
        .unwrap_or_default();
    errors.extend(
        typing
            .node_errors
            .iter()
            .filter(|error| error.node.is_some_and(|id| used.contains(&id)))
            .cloned(),
    );
    let Some(output) = output else {
        return Err(errors);
    };
    if !errors.is_empty() {
        return Err(errors);
    }

    let mut generator = Generator {
        graph,
        typing: &typing,
        links: input_links(graph, &mut Vec::new()),
        values: HashMap::new(),
        body: String::new(),
        textures: Vec::new(),
        uses_time: false,
    };
    for &id in typing.order.iter().filter(|id| used.contains(id)) {
        let node = generator.graph.node(id).expect("ordered nodes exist");
        let expressions = generator.emit(node);
        for (index, (spec, expression)) in node.kind.outputs().iter().zip(expressions).enumerate() {
            let ty = typing.outputs[&(id, index)];
            let value = if ty == PinType::Texture {
                expression
            } else {
                let name = format!("n{id}_{}", spec.id);
                generator.line(&format!("let {name}: {} = {expression};", ty.wgsl()));
                name
            };
            generator.values.insert((id, index), value);
        }
        if id == output {
            break;
        }
    }

    let group = options.bind_group;
    let mut wgsl = String::from("// Generated from a Framework 3D material graph.\n\n");
    wgsl.push_str(MATERIAL_TYPES);
    wgsl.push('\n');
    if !generator.textures.is_empty() {
        let _ = writeln!(wgsl, "@group({group}) @binding(0) var mg_sampler: sampler;");
        for texture in &generator.textures {
            let _ = writeln!(
                wgsl,
                "@group({group}) @binding({0}) var mg_texture_{0}: texture_2d<f32>;",
                texture.binding
            );
        }
        wgsl.push('\n');
    }
    wgsl.push_str(HELPERS);
    wgsl.push_str("\nfn material_surface(input: MaterialInput) -> MaterialSurface {\n");
    wgsl.push_str(&generator.body);
    wgsl.push_str(
        "    let tangent_normal = mg_safe_normalize(out_normal, vec3<f32>(0.0, 0.0, 1.0));
    var surface: MaterialSurface;
    surface.base_color = max(out_base_color, vec3<f32>(0.0));
    surface.metallic = clamp(out_metallic, 0.0, 1.0);
    surface.roughness = clamp(out_roughness, 0.0, 1.0);
    surface.normal = mg_safe_normalize(
        input.world_tangent * tangent_normal.x
            + input.world_bitangent * tangent_normal.y
            + input.world_normal * tangent_normal.z,
        input.world_normal,
    );
    surface.occlusion = clamp(out_ao, 0.0, 1.0);
    surface.emissive = max(out_emissive, vec3<f32>(0.0));
    surface.opacity = clamp(out_opacity, 0.0, 1.0);
    return surface;
}
",
    );
    if let Err(message) = validate_wgsl(&wgsl) {
        return Err(vec![CompileError::graph(format!(
            "Generated WGSL failed validation (this is a codegen bug):\n{message}"
        ))]);
    }
    let node = graph.node(output).expect("validated output");
    let opacity = node
        .kind
        .input_index("opacity")
        .expect("output has opacity");
    Ok(CompiledMaterial {
        wgsl,
        bind_group: group,
        textures: generator.textures,
        uses_time: generator.uses_time,
        uses_opacity: generator.links.contains_key(&(output, opacity))
            || node.input_value(opacity).is_some_and(|v| v[0] < 1.0),
    })
}

/// Parse and validate WGSL with naga, the same front end wgpu uses.
pub fn validate_wgsl(source: &str) -> Result<(), String> {
    use wgpu::naga;
    let module =
        naga::front::wgsl::parse_str(source).map_err(|error| error.emit_to_string(source))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .map_err(|error| error.emit_to_string(source))?;
    Ok(())
}
