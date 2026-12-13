//! Automatic inspector: builds an editing UI from a `serde_json::Value`, optionally guided by a
//! [`Schema`] (labels, tooltips, ranges, units, enum options, colour hints).
//!
//! Without a schema every field still gets a typed widget chosen from its JSON type, so a new
//! component or settings struct is editable the moment it exists. A schema only refines the
//! result. Schemas are registered by name with [`register_schema`], so component descriptors
//! need no extra field.
//!
//! ```ignore
//! inspect::register_schema(
//!     "fog",
//!     Schema::new()
//!         .field("density", Field::new().label("Density").range(0.0, 1.0))
//!         .field("tint", Field::new().colour()),
//! );
//! let changed = inspect::value_editor(ui, &mut value, &inspect::schema_for("fog"));
//! ```
//!
//! Every editor returns true when the user changed something; the caller records one undo step
//! per such frame (the history merges continuous drags). Untouched fields are never rewritten.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Mutex, OnceLock},
};

use eframe::egui::{self, Align, Layout, RichText, Ui};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Map, Number, Value};

use super::theme;

/// Fields beyond this many at the top level get a search box.
const FILTER_THRESHOLD: usize = 8;
const LABEL_WIDTH: f32 = 112.0;

/// Presentation hints for one field. Every setting is optional.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Field {
    pub label: Option<String>,
    pub tooltip: Option<String>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub step: Option<f64>,
    pub unit: Option<String>,
    /// Allowed values for a string field, shown as a combo box.
    pub options: Vec<String>,
    /// Treat a 3 or 4 element number array as a colour.
    pub colour: bool,
    /// Value used by the reset button; overrides the default document passed to the editor.
    pub default: Option<Value>,
    pub hidden: bool,
    pub read_only: bool,
    /// Hints for the entries of an object field.
    pub children: Schema,
    /// Hints applied to every item of an array field.
    pub item: Option<Box<Field>>,
    /// Appended by the array "Add" button when the array is empty.
    pub item_default: Option<Value>,
}

#[allow(
    dead_code,
    reason = "builder methods for subsystems adopting the inspector"
)]
impl Field {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn label(mut self, label: &str) -> Self {
        self.label = Some(label.to_owned());
        self
    }
    pub fn tooltip(mut self, tooltip: &str) -> Self {
        self.tooltip = Some(tooltip.to_owned());
        self
    }
    /// A numeric range. The widget becomes a slider and edits are clamped into it.
    pub fn range(mut self, min: f64, max: f64) -> Self {
        self.min = Some(min);
        self.max = Some(max);
        self
    }
    pub fn min(mut self, min: f64) -> Self {
        self.min = Some(min);
        self
    }
    pub fn step(mut self, step: f64) -> Self {
        self.step = Some(step);
        self
    }
    pub fn unit(mut self, unit: &str) -> Self {
        self.unit = Some(unit.to_owned());
        self
    }
    pub fn options(mut self, options: &[&str]) -> Self {
        self.options = options.iter().map(|option| (*option).to_owned()).collect();
        self
    }
    pub fn colour(mut self) -> Self {
        self.colour = true;
        self
    }
    pub fn default_value(mut self, value: Value) -> Self {
        self.default = Some(value);
        self
    }
    pub fn hidden(mut self) -> Self {
        self.hidden = true;
        self
    }
    pub fn read_only(mut self) -> Self {
        self.read_only = true;
        self
    }
    pub fn children(mut self, children: Schema) -> Self {
        self.children = children;
        self
    }
    pub fn item(mut self, item: Field) -> Self {
        self.item = Some(Box::new(item));
        self
    }
    pub fn item_default(mut self, value: Value) -> Self {
        self.item_default = Some(value);
        self
    }
}

/// Per-field hints for an object, keyed by field name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Schema {
    fields: BTreeMap<String, Field>,
}

impl Schema {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn field(mut self, key: &str, field: Field) -> Self {
        self.fields.insert(key.to_owned(), field);
        self
    }
    fn get(&self, key: &str) -> Option<&Field> {
        self.fields.get(key)
    }
}

fn registry() -> &'static Mutex<HashMap<String, Schema>> {
    static REGISTRY: OnceLock<Mutex<HashMap<String, Schema>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(builtin_schemas()))
}

/// Register (or replace) the schema used for the component or settings type `name`.
#[allow(
    dead_code,
    reason = "subsystems register schemas as they adopt the inspector"
)]
pub fn register_schema(name: &str, schema: Schema) {
    registry()
        .lock()
        .expect("schema registry")
        .insert(name.to_owned(), schema);
}

/// The schema registered for `name`, or an empty one.
pub fn schema_for(name: &str) -> Schema {
    registry()
        .lock()
        .expect("schema registry")
        .get(name)
        .cloned()
        .unwrap_or_default()
}

fn builtin_schemas() -> HashMap<String, Schema> {
    let mut schemas = HashMap::new();
    schemas.insert(
        "wind".to_owned(),
        Schema::new()
            .field(
                "direction_deg",
                Field::new()
                    .label("Direction")
                    .tooltip("Direction the air moves toward, in degrees from +X toward +Z.")
                    .range(-180.0, 180.0)
                    .unit("°"),
            )
            .field(
                "speed",
                Field::new()
                    .label("Speed")
                    .tooltip("Mean wind speed.")
                    .range(0.0, 20.0)
                    .unit(" m/s"),
            )
            .field(
                "gustiness",
                Field::new()
                    .label("Gustiness")
                    .tooltip("Strength of traveling gusts.")
                    .range(0.0, 1.0),
            )
            .field(
                "turbulence",
                Field::new()
                    .label("Turbulence")
                    .tooltip("Small-scale direction wobble and flutter.")
                    .range(0.0, 1.0),
            ),
    );
    schemas
}

/// Edit a serde value in place with a UI built from its shape. Returns true when it changed.
/// `defaults`, when given, is the reference document the per-field reset buttons restore from.
pub fn value_editor(ui: &mut Ui, value: &mut Value, schema: &Schema) -> bool {
    value_editor_with_defaults(ui, value, schema, None)
}

pub fn value_editor_with_defaults(
    ui: &mut Ui,
    value: &mut Value,
    schema: &Schema,
    defaults: Option<&Value>,
) -> bool {
    let Value::Object(map) = value else {
        // A bare scalar or array: edit it as one anonymous field.
        return field_editor(ui, "value", value, &Field::default(), defaults, 0, "");
    };
    let filter_id = ui.make_persistent_id("inspect_filter");
    let mut filter: String = ui.data_mut(|data| data.get_temp(filter_id).unwrap_or_default());
    if map.len() >= FILTER_THRESHOLD {
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut filter)
                    .hint_text("Filter fields")
                    .desired_width(ui.available_width() - 28.0),
            );
            if ui
                .add_enabled(!filter.is_empty(), egui::Button::new("x").small())
                .on_hover_text("Clear the filter")
                .clicked()
            {
                filter.clear();
            }
        });
        ui.data_mut(|data| data.insert_temp(filter_id, filter.clone()));
    } else {
        filter.clear();
    }
    object_fields(ui, map, schema, defaults, 0, &filter.to_lowercase())
}

/// Round-trip a serde type through [`value_editor`]. The type's `Default` feeds the reset
/// buttons. If an edit would not deserialize back into `T` it is discarded.
pub fn serde_editor<T: Serialize + DeserializeOwned + Default>(
    ui: &mut Ui,
    data: &mut T,
    schema: &Schema,
) -> bool {
    let Ok(mut value) = serde_json::to_value(&*data) else {
        return false;
    };
    let defaults = serde_json::to_value(T::default()).ok();
    if !value_editor_with_defaults(ui, &mut value, schema, defaults.as_ref()) {
        return false;
    }
    commit_value(data, value)
}

/// Replace `data` with the edited document, unless it no longer deserializes into `T`.
fn commit_value<T: DeserializeOwned>(data: &mut T, value: Value) -> bool {
    match serde_json::from_value::<T>(value) {
        Ok(edited) => {
            *data = edited;
            true
        }
        Err(_) => false,
    }
}

fn object_fields(
    ui: &mut Ui,
    map: &mut Map<String, Value>,
    schema: &Schema,
    defaults: Option<&Value>,
    depth: usize,
    filter: &str,
) -> bool {
    let mut changed = false;
    for (key, value) in map.iter_mut() {
        let field = schema.get(key).cloned().unwrap_or_default();
        if field.hidden || !passes_filter(key, &field, value, filter) {
            continue;
        }
        let default = defaults.and_then(|defaults| defaults.get(key));
        changed |= field_editor(ui, key, value, &field, default, depth, filter);
    }
    changed
}

fn display_name(key: &str, field: &Field) -> String {
    field.label.clone().unwrap_or_else(|| prettify(key))
}

/// `direction_deg` becomes "Direction deg".
pub fn prettify(key: &str) -> String {
    let mut text = String::with_capacity(key.len());
    for (index, word) in key.split(['_', '-']).filter(|w| !w.is_empty()).enumerate() {
        if index > 0 {
            text.push(' ');
        }
        let mut chars = word.chars();
        if let Some(first) = chars.next() {
            if index == 0 {
                text.extend(first.to_uppercase());
            } else {
                text.push(first);
            }
            text.push_str(chars.as_str());
        }
    }
    if text.is_empty() {
        key.to_owned()
    } else {
        text
    }
}

fn passes_filter(key: &str, field: &Field, value: &Value, filter: &str) -> bool {
    if filter.is_empty() {
        return true;
    }
    if key.to_lowercase().contains(filter)
        || display_name(key, field).to_lowercase().contains(filter)
    {
        return true;
    }
    match value {
        Value::Object(map) => map.iter().any(|(child, value)| {
            let field = field.children.get(child).cloned().unwrap_or_default();
            passes_filter(child, &field, value, filter)
        }),
        _ => false,
    }
}

/// What widget a value gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Bool,
    Integer,
    Float,
    Text,
    Choice,
    Vector(usize),
    Colour(usize),
    Object,
    List,
    Null,
}

fn is_vector(value: &Value) -> Option<usize> {
    let items = value.as_array()?;
    ((items.len() == 3 || items.len() == 4)
        && items.iter().all(|item| item.is_f64() || item.is_number()))
    .then_some(items.len())
}

fn looks_like_colour(key: &str) -> bool {
    let key = key.to_lowercase();
    key.contains("colour") || key.contains("color") || key == "tint" || key.ends_with("_tint")
}

fn classify(key: &str, value: &Value, field: &Field) -> Kind {
    match value {
        Value::Bool(_) => Kind::Bool,
        Value::Number(number) if number.is_f64() => Kind::Float,
        Value::Number(_) => Kind::Integer,
        Value::String(_) if !field.options.is_empty() => Kind::Choice,
        Value::String(_) => Kind::Text,
        Value::Object(_) => Kind::Object,
        Value::Array(_) => match is_vector(value) {
            Some(len) if field.colour || looks_like_colour(key) => Kind::Colour(len),
            Some(len) => Kind::Vector(len),
            None => Kind::List,
        },
        Value::Null => Kind::Null,
    }
}

fn clamp_number(value: f64, field: &Field) -> f64 {
    let mut value = value;
    if let Some(min) = field.min {
        value = value.max(min);
    }
    if let Some(max) = field.max {
        value = value.min(max);
    }
    value
}

fn float_value(value: f64) -> Option<Value> {
    Number::from_f64(value).map(Value::Number)
}

fn json_is_default(value: &Value, default: &Value) -> bool {
    match (value.as_f64(), default.as_f64()) {
        (Some(a), Some(b)) => (a - b).abs() <= f64::EPSILON * a.abs().max(1.0),
        _ => value == default,
    }
}

fn field_editor(
    ui: &mut Ui,
    key: &str,
    value: &mut Value,
    field: &Field,
    default: Option<&Value>,
    depth: usize,
    filter: &str,
) -> bool {
    let default = field.default.as_ref().or(default);
    let kind = classify(key, value, field);
    let name = display_name(key, field);
    let mut changed = false;
    ui.push_id(key, |ui| match kind {
        Kind::Object => {
            let Value::Object(map) = value else { return };
            let mut section = egui::CollapsingHeader::new(RichText::new(&name).strong())
                .id_salt(key)
                .default_open(depth == 0);
            if !filter.is_empty() {
                section = section.open(Some(true));
            }
            let response = section.show(ui, |ui| {
                object_fields(ui, map, &field.children, default, depth + 1, filter)
            });
            if let Some(tooltip) = &field.tooltip {
                response.header_response.on_hover_text(tooltip);
            }
            changed |= response.body_returned.unwrap_or(false);
        }
        Kind::List => {
            let mut section = egui::CollapsingHeader::new(RichText::new(&name).strong())
                .id_salt(key)
                .default_open(depth == 0);
            if !filter.is_empty() {
                section = section.open(Some(true));
            }
            let response = section.show(ui, |ui| list_editor(ui, value, field, default, depth));
            if let Some(tooltip) = &field.tooltip {
                response.header_response.on_hover_text(tooltip);
            }
            changed |= response.body_returned.unwrap_or(false);
        }
        _ => {
            ui.horizontal(|ui| {
                let label = ui.add_sized(
                    [LABEL_WIDTH, theme::ROW_HEIGHT],
                    egui::Label::new(RichText::new(&name).color(theme::TEXT_MUTED)).truncate(),
                );
                if let Some(tooltip) = &field.tooltip {
                    label.on_hover_text(tooltip);
                }
                ui.add_enabled_ui(!field.read_only, |ui| {
                    changed |= scalar_editor(ui, kind, value, field);
                });
                changed |= reset_button(ui, value, default, field.read_only);
            });
        }
    });
    changed
}

fn reset_button(ui: &mut Ui, value: &mut Value, default: Option<&Value>, read_only: bool) -> bool {
    let Some(default) = default else {
        return false;
    };
    if read_only || json_is_default(value, default) {
        return false;
    }
    if ui
        .small_button("Reset")
        .on_hover_text(format!("Restore the default ({default})"))
        .clicked()
    {
        *value = default.clone();
        return true;
    }
    false
}

fn scalar_editor(ui: &mut Ui, kind: Kind, value: &mut Value, field: &Field) -> bool {
    match kind {
        Kind::Bool => {
            let Value::Bool(flag) = value else {
                return false;
            };
            ui.checkbox(flag, "").changed()
        }
        Kind::Integer => number_editor(ui, value, field, true),
        Kind::Float => number_editor(ui, value, field, false),
        Kind::Text => {
            let Value::String(text) = value else {
                return false;
            };
            let width = ui.available_width().max(60.0) - 52.0;
            if text.contains('\n') {
                ui.add(egui::TextEdit::multiline(text).desired_width(width))
                    .changed()
            } else {
                ui.add(egui::TextEdit::singleline(text).desired_width(width))
                    .changed()
            }
        }
        Kind::Choice => {
            let Value::String(current) = value else {
                return false;
            };
            let mut changed = false;
            egui::ComboBox::from_id_salt("choice")
                .selected_text(current.clone())
                .show_ui(ui, |ui| {
                    for option in &field.options {
                        if ui.selectable_label(current == option, option).clicked()
                            && current != option
                        {
                            current.clone_from(option);
                            changed = true;
                        }
                    }
                });
            changed
        }
        Kind::Vector(len) => vector_editor(ui, value, field, len),
        Kind::Colour(len) => colour_editor(ui, value, len),
        Kind::Null => {
            ui.label(RichText::new("none").color(theme::TEXT_FAINT));
            false
        }
        Kind::Object | Kind::List => false,
    }
}

fn number_editor(ui: &mut Ui, value: &mut Value, field: &Field, integer: bool) -> bool {
    let suffix = field.unit.clone().unwrap_or_default();
    if integer {
        let Some(mut number) = value.as_i64().or_else(|| value.as_u64().map(|n| n as i64)) else {
            return false;
        };
        let before = number;
        let range = (
            field.min.map_or(i64::MIN, |min| min.ceil() as i64),
            field.max.map_or(i64::MAX, |max| max.floor() as i64),
        );
        let widget = if field.min.is_some() && field.max.is_some() {
            ui.add(egui::Slider::new(&mut number, range.0..=range.1).suffix(suffix))
        } else {
            ui.add(
                egui::DragValue::new(&mut number)
                    .speed(field.step.unwrap_or(1.0))
                    .range(range.0..=range.1)
                    .suffix(suffix),
            )
        };
        if widget.changed() && number != before {
            *value = Value::from(number);
            return true;
        }
        false
    } else {
        let Some(mut number) = value.as_f64() else {
            return false;
        };
        let before = number;
        let widget = if let (Some(min), Some(max)) = (field.min, field.max) {
            ui.add(egui::Slider::new(&mut number, min..=max).suffix(suffix))
        } else {
            ui.add(
                egui::DragValue::new(&mut number)
                    .speed(field.step.unwrap_or(0.05))
                    .max_decimals(4)
                    .suffix(suffix),
            )
        };
        if !widget.changed() || !number.is_finite() {
            return false;
        }
        number = clamp_number(number, field);
        if number == before {
            return false;
        }
        match float_value(number) {
            Some(new) => {
                *value = new;
                true
            }
            None => false,
        }
    }
}

fn vector_editor(ui: &mut Ui, value: &mut Value, field: &Field, len: usize) -> bool {
    let Value::Array(items) = value else {
        return false;
    };
    let mut changed = false;
    let width = ((ui.available_width() - 60.0) / len as f32).clamp(36.0, 80.0);
    let names = ["X", "Y", "Z", "W"];
    for (index, item) in items.iter_mut().enumerate().take(len) {
        let Some(mut number) = item.as_f64() else {
            continue;
        };
        let before = number;
        let response = ui
            .add_sized(
                [width, theme::ROW_HEIGHT],
                egui::DragValue::new(&mut number)
                    .speed(field.step.unwrap_or(0.05))
                    .max_decimals(4)
                    .prefix(format!("{} ", names[index]))
                    .suffix(field.unit.clone().unwrap_or_default()),
            )
            .on_hover_text(names[index]);
        if response.changed() && number.is_finite() {
            let number = clamp_number(number, field);
            if number != before
                && let Some(new) = float_value(number)
            {
                *item = new;
                changed = true;
            }
        }
    }
    changed
}

fn colour_editor(ui: &mut Ui, value: &mut Value, len: usize) -> bool {
    let Value::Array(items) = value else {
        return false;
    };
    let mut channels = [0.0_f32; 4];
    for (slot, item) in channels.iter_mut().zip(items.iter()) {
        *slot = item.as_f64().unwrap_or(0.0) as f32;
    }
    let response = if len == 3 {
        let mut rgb = [channels[0], channels[1], channels[2]];
        let response = ui.color_edit_button_rgb(&mut rgb);
        channels[..3].copy_from_slice(&rgb);
        response
    } else {
        ui.color_edit_button_rgba_unmultiplied(&mut channels)
    };
    if !response.changed() {
        return false;
    }
    for (item, channel) in items.iter_mut().zip(channels) {
        if let Some(new) = float_value(f64::from(channel)) {
            *item = new;
        }
    }
    true
}

/// Move `index` one slot toward the front (-1) or back (+1). Returns whether it moved.
pub fn move_item<T>(items: &mut [T], index: usize, direction: i32) -> bool {
    let Some(target) = index.checked_add_signed(direction as isize) else {
        return false;
    };
    if index >= items.len() || target >= items.len() {
        return false;
    }
    items.swap(index, target);
    true
}

fn list_editor(
    ui: &mut Ui,
    value: &mut Value,
    field: &Field,
    default: Option<&Value>,
    depth: usize,
) -> bool {
    let Value::Array(items) = value else {
        return false;
    };
    let item_field = field.item.as_deref().cloned().unwrap_or_default();
    let mut changed = false;
    let mut remove = None;
    let mut shift = None;
    let count = items.len();
    for (index, item) in items.iter_mut().enumerate() {
        let item_default = default.and_then(|default| default.get(index));
        ui.push_id(index, |ui| {
            let key = format!("[{index}]");
            let row_kind = classify(&key, item, &item_field);
            ui.horizontal(|ui| {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button("x").on_hover_text("Remove item").clicked() {
                        remove = Some(index);
                    }
                    if ui
                        .add_enabled(index + 1 < count, egui::Button::new("v").small())
                        .on_hover_text("Move down")
                        .clicked()
                    {
                        shift = Some((index, 1));
                    }
                    if ui
                        .add_enabled(index > 0, egui::Button::new("^").small())
                        .on_hover_text("Move up")
                        .clicked()
                    {
                        shift = Some((index, -1));
                    }
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        if matches!(row_kind, Kind::Object | Kind::List) {
                            // Containers draw their own header below the row.
                        } else {
                            changed |= field_editor(
                                ui,
                                &key,
                                item,
                                &item_field,
                                item_default,
                                depth + 1,
                                "",
                            );
                        }
                    });
                });
            });
            if matches!(row_kind, Kind::Object | Kind::List) {
                changed |= field_editor(ui, &key, item, &item_field, item_default, depth + 1, "");
            }
        });
    }
    if let Some(index) = remove {
        items.remove(index);
        changed = true;
    }
    if let Some((index, direction)) = shift {
        changed |= move_item(items, index, direction);
    }
    let template = field
        .item_default
        .clone()
        .or_else(|| items.last().cloned())
        .or_else(|| default.and_then(|default| default.get(0)).cloned());
    if ui
        .add_enabled(template.is_some(), egui::Button::new("Add item").small())
        .on_hover_text("Append a new item")
        .clicked()
        && let Some(template) = template
    {
        items.push(template);
        changed = true;
    }
    changed
}

/// A multiline JSON text editor for power users. Edits that do not parse are kept as text and
/// flagged, and only valid JSON replaces the value.
pub fn raw_json_editor(ui: &mut Ui, value: &mut Value) -> bool {
    let id = ui.make_persistent_id("raw_json");
    let stored: Option<String> = ui.data_mut(|data| data.get_temp(id));
    let mut text = stored
        .clone()
        .unwrap_or_else(|| serde_json::to_string_pretty(value).unwrap_or_default());
    let response = ui.add(
        egui::TextEdit::multiline(&mut text)
            .font(theme::mono())
            .code_editor()
            .desired_width(f32::INFINITY),
    );
    let mut changed = false;
    if response.changed() {
        match serde_json::from_str::<Value>(&text) {
            Ok(parsed) => {
                if parsed != *value {
                    *value = parsed;
                    changed = true;
                }
            }
            Err(error) => {
                ui.colored_label(theme::ERROR, error.to_string());
            }
        }
    }
    if response.has_focus() {
        ui.data_mut(|data| data.insert_temp(id, text));
    } else {
        ui.data_mut(|data| data.remove::<String>(id));
    }
    changed
}

#[cfg(test)]
mod tests {
    use eframe::egui::{Event, PointerButton, Pos2, RawInput, Rect, vec2};
    use serde::Deserialize;
    use serde_json::json;

    use super::*;
    use crate::wind::Wind;

    fn run_frame(ctx: &egui::Context, events: Vec<Event>, mut body: impl FnMut(&mut Ui)) {
        let _ = ctx.run(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(600.0, 800.0))),
                events,
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| body(ui));
            },
        );
    }

    #[test]
    fn untouched_values_round_trip_unchanged() {
        let ctx = egui::Context::default();
        let original = json!({
            "speed": 2.5, "count": 3, "name": "pad", "on": true, "mode": "fast",
            "offset": [1.0, 2.0, 3.0], "tint": [0.1, 0.2, 0.3, 1.0],
            "nested": {"depth": {"x": 1}, "list": [1, 2, 3, 4, 5]},
            "gone": null
        });
        let mut value = original.clone();
        let mut changed = true;
        run_frame(&ctx, Vec::new(), |ui| {
            changed = value_editor(ui, &mut value, &Schema::new());
        });
        assert!(!changed);
        assert_eq!(value, original);
    }

    #[test]
    fn widget_kinds_follow_json_shape_and_hints() {
        let plain = Field::default();
        assert_eq!(classify("a", &json!(true), &plain), Kind::Bool);
        assert_eq!(classify("a", &json!(3), &plain), Kind::Integer);
        assert_eq!(classify("a", &json!(3.5), &plain), Kind::Float);
        assert_eq!(classify("a", &json!("x"), &plain), Kind::Text);
        assert_eq!(
            classify("a", &json!([1.0, 2.0, 3.0]), &plain),
            Kind::Vector(3)
        );
        assert_eq!(
            classify("a", &json!([1.0, 2.0, 3.0, 4.0]), &plain),
            Kind::Vector(4)
        );
        assert_eq!(classify("a", &json!([1.0, 2.0]), &plain), Kind::List);
        assert_eq!(classify("a", &json!({"b": 1}), &plain), Kind::Object);
        assert_eq!(classify("a", &json!(null), &plain), Kind::Null);
        assert_eq!(
            classify("sky_colour", &json!([0.1, 0.2, 0.3]), &plain),
            Kind::Colour(3)
        );
        assert_eq!(
            classify("a", &json!([0.1, 0.2, 0.3, 1.0]), &Field::new().colour()),
            Kind::Colour(4)
        );
        assert_eq!(
            classify(
                "a",
                &json!("fast"),
                &Field::new().options(&["fast", "slow"])
            ),
            Kind::Choice
        );
    }

    #[test]
    fn schema_ranges_clamp() {
        let field = Field::new().range(0.0, 1.0);
        assert_eq!(clamp_number(1.7, &field), 1.0);
        assert_eq!(clamp_number(-3.0, &field), 0.0);
        assert_eq!(clamp_number(0.4, &field), 0.4);
        let floor = Field::new().min(2.0);
        assert_eq!(clamp_number(-1.0, &floor), 2.0);
        assert_eq!(clamp_number(50.0, &floor), 50.0);
        assert_eq!(clamp_number(9.0, &Field::default()), 9.0);
    }

    #[test]
    fn array_items_move_and_stop_at_the_ends() {
        let mut items = vec![1, 2, 3];
        assert!(move_item(&mut items, 0, 1));
        assert_eq!(items, [2, 1, 3]);
        assert!(move_item(&mut items, 2, -1));
        assert_eq!(items, [2, 3, 1]);
        assert!(!move_item(&mut items, 0, -1));
        assert!(!move_item(&mut items, 2, 1));
        assert_eq!(items, [2, 3, 1]);
    }

    #[test]
    fn labels_come_from_keys_unless_the_schema_names_them() {
        assert_eq!(prettify("direction_deg"), "Direction deg");
        assert_eq!(
            display_name("speed", &Field::new().label("Wind speed")),
            "Wind speed"
        );
    }

    #[test]
    fn filter_matches_keys_labels_and_nested_children() {
        let value = json!({"outer": {"needle": 1}});
        let field = Field::default();
        assert!(passes_filter("outer", &field, &value["outer"], "needle"));
        assert!(!passes_filter("outer", &field, &value["outer"], "absent"));
        let labelled = Field::new().label("Strength");
        assert!(passes_filter("k", &labelled, &json!(1), "stren"));
        assert!(passes_filter("anything", &field, &json!(1), ""));
    }

    #[test]
    fn default_comparison_tolerates_float_noise_and_ints() {
        assert!(json_is_default(&json!(0.3), &json!(0.3)));
        assert!(json_is_default(&json!(2), &json!(2.0)));
        assert!(!json_is_default(&json!(2.1), &json!(2.0)));
        assert!(json_is_default(&json!("a"), &json!("a")));
    }

    #[test]
    fn schemas_register_by_name() {
        register_schema(
            "inspect_test_component",
            Schema::new().field("level", Field::new().range(0.0, 5.0)),
        );
        let schema = schema_for("inspect_test_component");
        assert_eq!(schema.get("level").and_then(|f| f.max), Some(5.0));
        assert!(schema_for("never_registered").fields.is_empty());
    }

    #[test]
    fn serde_editor_round_trips_wind_without_changes() {
        let ctx = egui::Context::default();
        let mut wind = Wind {
            direction_deg: -42.0,
            speed: 7.5,
            gustiness: 0.2,
            turbulence: 0.9,
        };
        let expected = wind;
        let mut changed = true;
        run_frame(&ctx, Vec::new(), |ui| {
            changed = serde_editor(ui, &mut wind, &schema_for("wind"));
        });
        assert!(!changed);
        assert_eq!(wind, expected);
    }

    #[test]
    fn serde_editor_rejects_edits_that_do_not_deserialize() {
        #[derive(Serialize, Deserialize, Default, PartialEq, Debug)]
        struct Strict {
            n: u8,
        }
        // An edit producing 300 for a u8 must be dropped, not corrupt the struct.
        let mut data = Strict { n: 7 };
        assert!(!commit_value(&mut data, json!({"n": 300})));
        assert_eq!(data, Strict { n: 7 });
        assert!(commit_value(&mut data, json!({"n": 9})));
        assert_eq!(data, Strict { n: 9 });
    }

    #[test]
    fn clicking_a_checkbox_reports_a_change_and_only_that_field_changes() {
        let ctx = egui::Context::default();
        let mut value = json!({"enabled": false, "keep": 4.25});
        let schema = Schema::new();
        let draw = |ui: &mut Ui, value: &mut Value| value_editor(ui, value, &schema);
        // Find the checkbox: first row, after the label column.
        let mut position = Pos2::ZERO;
        let mut warm = value.clone();
        run_frame(&ctx, Vec::new(), |ui| {
            draw(ui, &mut warm);
            position = ui.min_rect().min + vec2(LABEL_WIDTH + 18.0, 12.0);
        });
        let mut changed = false;
        let click = |down| Event::PointerButton {
            pos: position,
            button: PointerButton::Primary,
            pressed: down,
            modifiers: Default::default(),
        };
        for events in [
            vec![Event::PointerMoved(position)],
            vec![click(true)],
            vec![click(false)],
        ] {
            run_frame(&ctx, events, |ui| {
                changed |= draw(ui, &mut value);
            });
        }
        assert!(changed, "the click should register as an edit");
        assert_eq!(value, json!({"enabled": true, "keep": 4.25}));
    }
}

#[cfg(test)]
mod undo_tests {
    use std::time::Instant;

    use eframe::egui::{Event, PointerButton, Pos2, RawInput, Rect, vec2};
    use serde_json::json;

    use super::*;
    use crate::{history::History, scene::Scene};

    #[test]
    fn editing_an_unregistered_component_creates_one_undo_step() {
        let ctx = egui::Context::default();
        let mut scene = Scene::demo();
        let id = scene.entities[0].id;
        scene.entities[0]
            .components
            .insert("unlisted".into(), json!({"enabled": false}));
        let mut history = History::default();
        let schema = schema_for("unlisted");
        let mut frame = |scene: &mut Scene, events: Vec<Event>| {
            let before = scene.clone();
            let mut changed = false;
            let _ = ctx.run(
                RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(600.0, 800.0))),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        let value = scene.entities[0].components.get_mut("unlisted").unwrap();
                        changed = value_editor(ui, value, &schema);
                    });
                },
            );
            if changed {
                history.record("Edit properties", None, before, Instant::now());
            }
            changed
        };
        frame(&mut scene, Vec::new());
        let position = Pos2::new(8.0 + LABEL_WIDTH + 18.0, 8.0 + 12.0);
        let click = |down| Event::PointerButton {
            pos: position,
            button: PointerButton::Primary,
            pressed: down,
            modifiers: Default::default(),
        };
        frame(&mut scene, vec![Event::PointerMoved(position)]);
        frame(&mut scene, vec![click(true)]);
        let changed = frame(&mut scene, vec![click(false)]);
        let component = &scene
            .entities
            .iter()
            .find(|e| e.id == id)
            .unwrap()
            .components;
        assert!(changed, "release over the checkbox is an edit");
        assert_eq!(component["unlisted"], json!({"enabled": true}));
        assert!(history.undo(&mut scene).is_some());
        let component = &scene
            .entities
            .iter()
            .find(|e| e.id == id)
            .unwrap()
            .components;
        assert_eq!(component["unlisted"], json!({"enabled": false}));
    }
}
