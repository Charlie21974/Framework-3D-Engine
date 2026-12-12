//! The material graph data model: typed pins, node kinds and links, saved as `.fwmat` JSON.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Current `.fwmat` format version.
pub const FORMAT_VERSION: u32 = 1;
/// File extension for saved material graphs.
pub const EXTENSION: &str = "fwmat";

pub type NodeId = u32;

/// The value type carried by a pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinType {
    Float,
    Vec2,
    Vec3,
    Vec4,
    Texture,
}

impl PinType {
    /// Component count for numeric types.
    pub fn components(self) -> Option<usize> {
        match self {
            PinType::Float => Some(1),
            PinType::Vec2 => Some(2),
            PinType::Vec3 => Some(3),
            PinType::Vec4 => Some(4),
            PinType::Texture => None,
        }
    }

    pub fn from_components(count: usize) -> PinType {
        match count {
            0 | 1 => PinType::Float,
            2 => PinType::Vec2,
            3 => PinType::Vec3,
            _ => PinType::Vec4,
        }
    }

    pub fn wgsl(self) -> &'static str {
        match self {
            PinType::Float => "f32",
            PinType::Vec2 => "vec2<f32>",
            PinType::Vec3 => "vec3<f32>",
            PinType::Vec4 => "vec4<f32>",
            PinType::Texture => "texture_2d<f32>",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PinType::Float => "float",
            PinType::Vec2 => "vec2",
            PinType::Vec3 => "vec3",
            PinType::Vec4 => "vec4",
            PinType::Texture => "texture",
        }
    }

    /// Whether a value of type `self` can feed an input of type `target`.
    /// The only implicit conversion is splatting a float into a vector.
    pub fn converts_to(self, target: PinType) -> bool {
        self == target || (self == PinType::Float && target.components().is_some())
    }
}

/// The declared type of a pin. Generic pins take the widest numeric type among a node's
/// connected generic inputs; floats splat to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinKind {
    Fixed(PinType),
    Generic,
}

/// What an unconnected input reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InputDefault {
    /// An editable constant (see [`Node::values`]).
    Value([f32; 4]),
    /// The mesh UV.
    Uv,
    /// The interpolated world-space geometry normal.
    WorldNormal,
    /// A flat tangent-space normal, (0, 0, 1).
    FlatNormal,
    /// The input has to be connected.
    Required,
}

/// How the editor shows an editable unconnected input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueEditor {
    None,
    Number,
    /// A linear RGB color.
    Color,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InputSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub kind: PinKind,
    pub default: InputDefault,
    pub editor: ValueEditor,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutputSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub kind: PinKind,
}

const fn value(
    id: &'static str,
    label: &'static str,
    kind: PinKind,
    default: [f32; 4],
) -> InputSpec {
    InputSpec {
        id,
        label,
        kind,
        default: InputDefault::Value(default),
        editor: ValueEditor::Number,
    }
}

const fn color(id: &'static str, label: &'static str, default: [f32; 4]) -> InputSpec {
    InputSpec {
        id,
        label,
        kind: PinKind::Fixed(PinType::Vec3),
        default: InputDefault::Value(default),
        editor: ValueEditor::Color,
    }
}

const fn special(
    id: &'static str,
    label: &'static str,
    kind: PinKind,
    default: InputDefault,
) -> InputSpec {
    InputSpec {
        id,
        label,
        kind,
        default,
        editor: ValueEditor::None,
    }
}

const fn out(id: &'static str, label: &'static str, kind: PinKind) -> OutputSpec {
    OutputSpec { id, label, kind }
}

const FLOAT: PinKind = PinKind::Fixed(PinType::Float);
const VEC2: PinKind = PinKind::Fixed(PinType::Vec2);
const VEC3: PinKind = PinKind::Fixed(PinType::Vec3);
const VEC4: PinKind = PinKind::Fixed(PinType::Vec4);
const TEXTURE: PinKind = PinKind::Fixed(PinType::Texture);
const GENERIC: PinKind = PinKind::Generic;

const fn splat(x: f32) -> [f32; 4] {
    [x, x, x, x]
}

/// How a sampled texture is decoded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleMode {
    /// sRGB-encoded color, decoded to linear.
    #[default]
    Color,
    /// Raw data such as masks, roughness or height.
    Linear,
    /// A tangent-space normal map, unpacked from [0, 1] to [-1, 1].
    Normal,
}

impl SampleMode {
    pub const ALL: [SampleMode; 3] = [SampleMode::Color, SampleMode::Linear, SampleMode::Normal];

    pub fn label(self) -> &'static str {
        match self {
            SampleMode::Color => "Color (sRGB)",
            SampleMode::Linear => "Linear data",
            SampleMode::Normal => "Normal map",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoiseKind {
    #[default]
    Value,
    Gradient,
}

/// Every node type, with its own parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum NodeKind {
    Float {
        value: f32,
    },
    Vector2 {
        value: [f32; 2],
    },
    Vector3 {
        value: [f32; 3],
    },
    Vector4 {
        value: [f32; 4],
    },
    /// A linear RGBA color.
    Color {
        value: [f32; 4],
    },
    /// A texture asset; `path` is a PNG/JPEG file.
    Texture {
        path: String,
    },
    TextureSample {
        #[serde(default)]
        mode: SampleMode,
    },
    Uv {
        tiling: [f32; 2],
        offset: [f32; 2],
    },
    Time,
    WorldPosition,
    WorldNormal,
    ViewDirection,
    Add,
    Subtract,
    Multiply,
    Lerp,
    Clamp,
    Power,
    OneMinus,
    Dot,
    Split,
    Combine,
    NormalBlend,
    Fresnel,
    Triplanar {
        #[serde(default)]
        mode: SampleMode,
    },
    Noise {
        #[serde(default)]
        noise: NoiseKind,
    },
    HeightBlend,
    Output,
}

/// An entry in the add-node menu.
pub struct Template {
    pub name: &'static str,
    pub category: &'static str,
    pub keywords: &'static str,
    pub make: fn() -> NodeKind,
}

pub const TEMPLATES: &[Template] = &[
    Template {
        name: "Float",
        category: "Constants",
        keywords: "scalar number constant",
        make: || NodeKind::Float { value: 1.0 },
    },
    Template {
        name: "Vector 2",
        category: "Constants",
        keywords: "vec2 constant",
        make: || NodeKind::Vector2 { value: [0.0; 2] },
    },
    Template {
        name: "Vector 3",
        category: "Constants",
        keywords: "vec3 constant",
        make: || NodeKind::Vector3 { value: [0.0; 3] },
    },
    Template {
        name: "Vector 4",
        category: "Constants",
        keywords: "vec4 constant",
        make: || NodeKind::Vector4 { value: [0.0; 4] },
    },
    Template {
        name: "Color",
        category: "Constants",
        keywords: "rgb rgba albedo tint",
        make: || NodeKind::Color {
            value: [0.8, 0.8, 0.8, 1.0],
        },
    },
    Template {
        name: "Texture",
        category: "Texture",
        keywords: "image map asset file",
        make: || NodeKind::Texture {
            path: String::new(),
        },
    },
    Template {
        name: "Texture Sample",
        category: "Texture",
        keywords: "sample lookup image map",
        make: || NodeKind::TextureSample {
            mode: SampleMode::Color,
        },
    },
    Template {
        name: "Triplanar",
        category: "Texture",
        keywords: "world projection box mapping",
        make: || NodeKind::Triplanar {
            mode: SampleMode::Color,
        },
    },
    Template {
        name: "UV",
        category: "Input",
        keywords: "texcoord tiling offset coordinates",
        make: || NodeKind::Uv {
            tiling: [1.0, 1.0],
            offset: [0.0, 0.0],
        },
    },
    Template {
        name: "Time",
        category: "Input",
        keywords: "seconds animate",
        make: || NodeKind::Time,
    },
    Template {
        name: "World Position",
        category: "Input",
        keywords: "position worldpos",
        make: || NodeKind::WorldPosition,
    },
    Template {
        name: "World Normal",
        category: "Input",
        keywords: "normal geometry",
        make: || NodeKind::WorldNormal,
    },
    Template {
        name: "View Direction",
        category: "Input",
        keywords: "camera eye vector",
        make: || NodeKind::ViewDirection,
    },
    Template {
        name: "Add",
        category: "Math",
        keywords: "plus sum +",
        make: || NodeKind::Add,
    },
    Template {
        name: "Subtract",
        category: "Math",
        keywords: "minus difference -",
        make: || NodeKind::Subtract,
    },
    Template {
        name: "Multiply",
        category: "Math",
        keywords: "times product scale *",
        make: || NodeKind::Multiply,
    },
    Template {
        name: "Lerp",
        category: "Math",
        keywords: "mix interpolate blend",
        make: || NodeKind::Lerp,
    },
    Template {
        name: "Clamp",
        category: "Math",
        keywords: "saturate limit min max",
        make: || NodeKind::Clamp,
    },
    Template {
        name: "Power",
        category: "Math",
        keywords: "pow exponent",
        make: || NodeKind::Power,
    },
    Template {
        name: "One Minus",
        category: "Math",
        keywords: "invert 1-x",
        make: || NodeKind::OneMinus,
    },
    Template {
        name: "Dot",
        category: "Math",
        keywords: "dot product",
        make: || NodeKind::Dot,
    },
    Template {
        name: "Split",
        category: "Vector",
        keywords: "components break xyzw rgba",
        make: || NodeKind::Split,
    },
    Template {
        name: "Combine",
        category: "Vector",
        keywords: "append make vector xyzw",
        make: || NodeKind::Combine,
    },
    Template {
        name: "Normal Blend",
        category: "Surface",
        keywords: "detail normal reoriented rnm",
        make: || NodeKind::NormalBlend,
    },
    Template {
        name: "Fresnel",
        category: "Surface",
        keywords: "rim edge facing",
        make: || NodeKind::Fresnel,
    },
    Template {
        name: "Height Blend",
        category: "Surface",
        keywords: "height lerp layer mask",
        make: || NodeKind::HeightBlend,
    },
    Template {
        name: "Value Noise",
        category: "Procedural",
        keywords: "noise random procedural",
        make: || NodeKind::Noise {
            noise: NoiseKind::Value,
        },
    },
    Template {
        name: "Gradient Noise",
        category: "Procedural",
        keywords: "noise perlin procedural",
        make: || NodeKind::Noise {
            noise: NoiseKind::Gradient,
        },
    },
];

impl NodeKind {
    pub fn title(&self) -> &'static str {
        match self {
            NodeKind::Float { .. } => "Float",
            NodeKind::Vector2 { .. } => "Vector 2",
            NodeKind::Vector3 { .. } => "Vector 3",
            NodeKind::Vector4 { .. } => "Vector 4",
            NodeKind::Color { .. } => "Color",
            NodeKind::Texture { .. } => "Texture",
            NodeKind::TextureSample { .. } => "Texture Sample",
            NodeKind::Uv { .. } => "UV",
            NodeKind::Time => "Time",
            NodeKind::WorldPosition => "World Position",
            NodeKind::WorldNormal => "World Normal",
            NodeKind::ViewDirection => "View Direction",
            NodeKind::Add => "Add",
            NodeKind::Subtract => "Subtract",
            NodeKind::Multiply => "Multiply",
            NodeKind::Lerp => "Lerp",
            NodeKind::Clamp => "Clamp",
            NodeKind::Power => "Power",
            NodeKind::OneMinus => "One Minus",
            NodeKind::Dot => "Dot",
            NodeKind::Split => "Split",
            NodeKind::Combine => "Combine",
            NodeKind::NormalBlend => "Normal Blend",
            NodeKind::Fresnel => "Fresnel",
            NodeKind::Triplanar { .. } => "Triplanar",
            NodeKind::Noise {
                noise: NoiseKind::Value,
            } => "Value Noise",
            NodeKind::Noise {
                noise: NoiseKind::Gradient,
            } => "Gradient Noise",
            NodeKind::HeightBlend => "Height Blend",
            NodeKind::Output => "Material Output",
        }
    }

    pub fn inputs(&self) -> &'static [InputSpec] {
        const SAMPLE: &[InputSpec] = &[
            special("texture", "Texture", TEXTURE, InputDefault::Required),
            special("uv", "UV", VEC2, InputDefault::Uv),
        ];
        const UV: &[InputSpec] = &[special("uv", "UV", VEC2, InputDefault::Uv)];
        const BINARY_ZERO: &[InputSpec] = &[
            value("a", "A", GENERIC, splat(0.0)),
            value("b", "B", GENERIC, splat(0.0)),
        ];
        const MULTIPLY: &[InputSpec] = &[
            value("a", "A", GENERIC, splat(1.0)),
            value("b", "B", GENERIC, splat(1.0)),
        ];
        const LERP: &[InputSpec] = &[
            value("a", "A", GENERIC, splat(0.0)),
            value("b", "B", GENERIC, splat(1.0)),
            value("t", "T", GENERIC, splat(0.5)),
        ];
        const CLAMP: &[InputSpec] = &[
            value("x", "X", GENERIC, splat(0.0)),
            value("min", "Min", GENERIC, splat(0.0)),
            value("max", "Max", GENERIC, splat(1.0)),
        ];
        const POWER: &[InputSpec] = &[
            value("base", "Base", GENERIC, splat(0.5)),
            value("exponent", "Exp", GENERIC, splat(2.0)),
        ];
        const UNARY: &[InputSpec] = &[value("x", "X", GENERIC, splat(0.0))];
        const COMBINE: &[InputSpec] = &[
            value("x", "X", FLOAT, splat(0.0)),
            value("y", "Y", FLOAT, splat(0.0)),
            value("z", "Z", FLOAT, splat(0.0)),
            value("w", "W", FLOAT, splat(1.0)),
        ];
        const NORMAL_BLEND: &[InputSpec] = &[
            special("base", "Base", VEC3, InputDefault::FlatNormal),
            special("detail", "Detail", VEC3, InputDefault::FlatNormal),
        ];
        const FRESNEL: &[InputSpec] = &[
            special("normal", "Normal", VEC3, InputDefault::WorldNormal),
            value("power", "Power", FLOAT, splat(5.0)),
        ];
        const TRIPLANAR: &[InputSpec] = &[
            special("texture", "Texture", TEXTURE, InputDefault::Required),
            value("scale", "Scale", FLOAT, splat(1.0)),
            value("sharpness", "Sharpness", FLOAT, splat(4.0)),
        ];
        const NOISE: &[InputSpec] = &[
            special("uv", "UV", VEC2, InputDefault::Uv),
            value("scale", "Scale", FLOAT, splat(8.0)),
        ];
        const HEIGHT_BLEND: &[InputSpec] = &[
            value("a", "A", GENERIC, splat(0.0)),
            value("b", "B", GENERIC, splat(1.0)),
            value("height_a", "Height A", FLOAT, splat(0.5)),
            value("height_b", "Height B", FLOAT, splat(0.5)),
            value("mask", "Mask", FLOAT, splat(0.5)),
            value("contrast", "Contrast", FLOAT, splat(0.2)),
        ];
        const OUTPUT: &[InputSpec] = &[
            color("base_color", "Base Color", [0.8, 0.8, 0.8, 1.0]),
            value("metallic", "Metallic", FLOAT, splat(0.0)),
            value("roughness", "Roughness", FLOAT, splat(0.5)),
            special("normal", "Normal", VEC3, InputDefault::FlatNormal),
            value("ao", "AO", FLOAT, splat(1.0)),
            color("emissive", "Emissive", [0.0, 0.0, 0.0, 1.0]),
            value("opacity", "Opacity", FLOAT, splat(1.0)),
        ];
        match self {
            NodeKind::TextureSample { .. } => SAMPLE,
            NodeKind::Uv { .. } => UV,
            NodeKind::Add | NodeKind::Subtract | NodeKind::Dot => BINARY_ZERO,
            NodeKind::Multiply => MULTIPLY,
            NodeKind::Lerp => LERP,
            NodeKind::Clamp => CLAMP,
            NodeKind::Power => POWER,
            NodeKind::OneMinus | NodeKind::Split => UNARY,
            NodeKind::Combine => COMBINE,
            NodeKind::NormalBlend => NORMAL_BLEND,
            NodeKind::Fresnel => FRESNEL,
            NodeKind::Triplanar { .. } => TRIPLANAR,
            NodeKind::Noise { .. } => NOISE,
            NodeKind::HeightBlend => HEIGHT_BLEND,
            NodeKind::Output => OUTPUT,
            NodeKind::Float { .. }
            | NodeKind::Vector2 { .. }
            | NodeKind::Vector3 { .. }
            | NodeKind::Vector4 { .. }
            | NodeKind::Color { .. }
            | NodeKind::Texture { .. }
            | NodeKind::Time
            | NodeKind::WorldPosition
            | NodeKind::WorldNormal
            | NodeKind::ViewDirection => &[],
        }
    }

    pub fn outputs(&self) -> &'static [OutputSpec] {
        const FLOAT_OUT: &[OutputSpec] = &[out("value", "Value", FLOAT)];
        const VEC2_OUT: &[OutputSpec] = &[out("value", "Value", VEC2)];
        const VEC3_OUT: &[OutputSpec] = &[out("value", "Value", VEC3)];
        const VEC4_OUT: &[OutputSpec] = &[out("value", "Value", VEC4)];
        const COLOR: &[OutputSpec] = &[
            out("rgb", "RGB", VEC3),
            out("a", "A", FLOAT),
            out("rgba", "RGBA", VEC4),
        ];
        const TEXTURE_OUT: &[OutputSpec] = &[out("texture", "Texture", TEXTURE)];
        const SAMPLE: &[OutputSpec] = &[
            out("rgb", "RGB", VEC3),
            out("r", "R", FLOAT),
            out("g", "G", FLOAT),
            out("b", "B", FLOAT),
            out("a", "A", FLOAT),
            out("rgba", "RGBA", VEC4),
        ];
        const GENERIC_OUT: &[OutputSpec] = &[out("result", "Result", GENERIC)];
        const DOT: &[OutputSpec] = &[out("result", "Result", FLOAT)];
        const SPLIT: &[OutputSpec] = &[
            out("x", "X", FLOAT),
            out("y", "Y", FLOAT),
            out("z", "Z", FLOAT),
            out("w", "W", FLOAT),
        ];
        const COMBINE: &[OutputSpec] = &[
            out("xyzw", "XYZW", VEC4),
            out("xyz", "XYZ", VEC3),
            out("xy", "XY", VEC2),
        ];
        const TRIPLANAR: &[OutputSpec] = &[out("rgb", "RGB", VEC3), out("rgba", "RGBA", VEC4)];
        match self {
            NodeKind::Float { .. }
            | NodeKind::Time
            | NodeKind::Fresnel
            | NodeKind::Noise { .. } => FLOAT_OUT,
            NodeKind::Vector2 { .. } | NodeKind::Uv { .. } => VEC2_OUT,
            NodeKind::Vector3 { .. }
            | NodeKind::WorldPosition
            | NodeKind::WorldNormal
            | NodeKind::ViewDirection
            | NodeKind::NormalBlend => VEC3_OUT,
            NodeKind::Vector4 { .. } => VEC4_OUT,
            NodeKind::Color { .. } => COLOR,
            NodeKind::Texture { .. } => TEXTURE_OUT,
            NodeKind::TextureSample { .. } => SAMPLE,
            NodeKind::Add
            | NodeKind::Subtract
            | NodeKind::Multiply
            | NodeKind::Lerp
            | NodeKind::Clamp
            | NodeKind::Power
            | NodeKind::OneMinus
            | NodeKind::HeightBlend => GENERIC_OUT,
            NodeKind::Dot => DOT,
            NodeKind::Split => SPLIT,
            NodeKind::Combine => COMBINE,
            NodeKind::Triplanar { .. } => TRIPLANAR,
            NodeKind::Output => &[],
        }
    }

    pub fn input_index(&self, pin: &str) -> Option<usize> {
        self.inputs().iter().position(|spec| spec.id == pin)
    }

    pub fn output_index(&self, pin: &str) -> Option<usize> {
        self.outputs().iter().position(|spec| spec.id == pin)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub id: NodeId,
    #[serde(flatten)]
    pub kind: NodeKind,
    /// Canvas position of the node's top-left corner.
    pub position: [f32; 2],
    /// Edited constants for unconnected inputs, keyed by input id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, [f32; 4]>,
}

impl Node {
    /// The constant an unconnected input reads, if it has one.
    pub fn input_value(&self, index: usize) -> Option<[f32; 4]> {
        let spec = self.kind.inputs().get(index)?;
        match spec.default {
            InputDefault::Value(default) => {
                Some(self.values.get(spec.id).copied().unwrap_or(default))
            }
            _ => None,
        }
    }
}

/// One end of a link: a node and a pin id.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Endpoint {
    pub node: NodeId,
    pub pin: String,
}

impl Endpoint {
    pub fn new(node: NodeId, pin: &str) -> Self {
        Self {
            node,
            pin: pin.to_string(),
        }
    }
}

/// A wire from an output pin to an input pin.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Link {
    pub from: Endpoint,
    pub to: Endpoint,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialGraph {
    pub format: u32,
    #[serde(default)]
    pub name: String,
    pub nodes: Vec<Node>,
    #[serde(default)]
    pub links: Vec<Link>,
}

impl Default for MaterialGraph {
    /// A graph with only an output node.
    fn default() -> Self {
        let mut graph = Self {
            format: FORMAT_VERSION,
            name: "New Material".to_string(),
            nodes: Vec::new(),
            links: Vec::new(),
        };
        graph.add_node(NodeKind::Output, [360.0, 0.0]);
        graph
    }
}

impl MaterialGraph {
    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.iter().find(|node| node.id == id)
    }

    pub fn node_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        self.nodes.iter_mut().find(|node| node.id == id)
    }

    pub fn output_node(&self) -> Option<NodeId> {
        self.nodes
            .iter()
            .find(|node| node.kind == NodeKind::Output)
            .map(|node| node.id)
    }

    pub fn add_node(&mut self, kind: NodeKind, position: [f32; 2]) -> NodeId {
        let id = self.nodes.iter().map(|node| node.id + 1).max().unwrap_or(1);
        self.nodes.push(Node {
            id,
            kind,
            position,
            values: BTreeMap::new(),
        });
        id
    }

    /// Remove a node and every link touching it.
    pub fn remove_node(&mut self, id: NodeId) -> bool {
        let before = self.nodes.len();
        self.nodes.retain(|node| node.id != id);
        self.links
            .retain(|link| link.from.node != id && link.to.node != id);
        self.nodes.len() != before
    }

    /// The link feeding an input, if any.
    pub fn link_into(&self, to: &Endpoint) -> Option<&Link> {
        self.links.iter().find(|link| &link.to == to)
    }

    pub fn disconnect(&mut self, to: &Endpoint) -> bool {
        let before = self.links.len();
        self.links.retain(|link| &link.to != to);
        self.links.len() != before
    }

    /// Whether `target` is reachable by following links downstream from `start`.
    pub fn feeds(&self, start: NodeId, target: NodeId) -> bool {
        let mut stack = vec![start];
        let mut seen = std::collections::HashSet::new();
        while let Some(id) = stack.pop() {
            if id == target {
                return true;
            }
            if seen.insert(id) {
                stack.extend(
                    self.links
                        .iter()
                        .filter(|link| link.from.node == id)
                        .map(|link| link.to.node),
                );
            }
        }
        false
    }

    /// Check that a wire may be drawn: the pins exist, the types are compatible with
    /// what currently flows out of `from`, and it would not close a cycle.
    pub fn can_connect(&self, from: &Endpoint, to: &Endpoint) -> Result<(), String> {
        let source = self
            .node(from.node)
            .ok_or("The source node does not exist.")?;
        let target = self
            .node(to.node)
            .ok_or("The target node does not exist.")?;
        source
            .kind
            .output_index(&from.pin)
            .ok_or_else(|| format!("{} has no output '{}'.", source.kind.title(), from.pin))?;
        let input = target
            .kind
            .input_index(&to.pin)
            .ok_or_else(|| format!("{} has no input '{}'.", target.kind.title(), to.pin))?;
        if from.node == to.node || self.feeds(to.node, from.node) {
            return Err("That wire would create a cycle.".to_string());
        }
        if let Some(source_type) = super::compile::output_type(self, from) {
            let spec = target.kind.inputs()[input];
            match spec.kind {
                PinKind::Fixed(expected) if !source_type.converts_to(expected) => {
                    return Err(format!(
                        "{} expects {}, but {} gives {}.",
                        spec.label,
                        expected.label(),
                        source.kind.title(),
                        source_type.label()
                    ));
                }
                PinKind::Generic if source_type == PinType::Texture => {
                    return Err(format!("{} can't take a texture.", spec.label));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Connect two pins, replacing any wire already feeding the input.
    pub fn connect(&mut self, from: Endpoint, to: Endpoint) -> Result<(), String> {
        self.can_connect(&from, &to)?;
        self.disconnect(&to);
        self.links.push(Link { from, to });
        Ok(())
    }

    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|error| error.to_string())
    }

    pub fn from_json(text: &str) -> Result<Self, String> {
        let graph: Self = serde_json::from_str(text)
            .map_err(|error| format!("Not a valid material graph: {error}"))?;
        if graph.format > FORMAT_VERSION {
            return Err(format!(
                "This material was saved by a newer version (format {}).",
                graph.format
            ));
        }
        let mut ids = std::collections::HashSet::new();
        if let Some(node) = graph.nodes.iter().find(|node| !ids.insert(node.id)) {
            return Err(format!("Node id {} is used twice.", node.id));
        }
        Ok(graph)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let text = self.to_json()?;
        std::fs::write(path, text)
            .map_err(|error| format!("Could not save {}: {error}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("Could not read {}: {error}", path.display()))?;
        Self::from_json(&text)
    }
}
