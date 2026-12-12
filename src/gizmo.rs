use std::f32::consts::TAU;

use eframe::egui::{
    Color32, CursorIcon, Event, Key, Painter, PointerButton, Pos2, Rect, Response, Shape, Stroke,
    Vec2 as ScreenVec, vec2,
};
use glam::{EulerRot, Mat4, Quat, Vec2, Vec3, Vec4};

use crate::{
    camera::Camera,
    scene::{Scene, Transform},
};

const AXES: [Vec3; 3] = [Vec3::X, Vec3::Y, Vec3::Z];
const COLORS: [Color32; 3] = [
    Color32::from_rgb(251, 111, 111),
    Color32::from_rgb(120, 236, 145),
    Color32::from_rgb(113, 172, 255),
];
const HANDLE_POINTS: f32 = 76.0;
const HIT_POINTS: f32 = 8.0;
const RING_STEPS: usize = 48;
const RING_STEP: f32 = TAU / RING_STEPS as f32;
const OUTLINE: Color32 = Color32::from_black_alpha(170);

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Translate,
    Rotate,
    Scale,
}

#[derive(Default)]
pub struct Gizmo {
    drag: Option<Drag>,
    primary_captured: bool,
}

impl Gizmo {
    pub fn cancel(&mut self) {
        self.drag = None;
    }

    /// Returns whether the current primary gesture belongs to the gizmo, including release.
    pub fn interact(
        &mut self,
        response: &Response,
        camera: &Camera,
        scene: &mut Scene,
        selected: Option<u32>,
        mode: Mode,
    ) -> bool {
        let ctx = &response.ctx;
        // Locked objects (or children of locked groups) can't be manipulated.
        let selected = selected.filter(|id| !scene.is_locked(*id));
        let (press, down, release, pointer, escape) = ctx.input(|input| {
            let pointer = &input.pointer;
            let press = input.events.iter().find_map(|event| match event {
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed: true,
                    ..
                } => Some(*pos),
                _ => None,
            });
            (
                press,
                pointer.button_down(PointerButton::Primary),
                pointer.button_released(PointerButton::Primary),
                pointer.interact_pos(),
                input.key_pressed(Key::Escape),
            )
        });
        let rect = response.rect;
        if let Some(drag) = &mut self.drag {
            if selected != Some(drag.entity) || mode != drag.mode {
                self.cancel();
            } else if let Some(entity) = scene.entities.iter_mut().find(|e| e.id == drag.entity) {
                if escape {
                    entity.transform = drag.original;
                    self.cancel();
                } else if let Some(pointer) = pointer {
                    entity.transform = drag.transform(pointer, camera, rect);
                }
            }
        }

        let mut started = false;
        if let Some(entity) = selected.and_then(|id| scene.entities.iter().find(|e| e.id == id))
            && let Some(view) = View::new(camera, rect)
        {
            let parent = entity
                .parent
                .map_or(Mat4::IDENTITY, |id| scene.world_matrix(id));
            let center = parent.transform_point3(entity.transform.position);
            if let Some(handles) = view.handles(center, parent, entity.transform, mode) {
                let hit = pointer
                    .filter(|_| response.contains_pointer())
                    .and_then(|pointer| closest_hit(pointer, &handles.items));
                if !self.primary_captured
                    && let Some(pointer) = press.filter(|pos| {
                        rect.contains(*pos) && ctx.layer_id_at(*pos) == Some(response.layer_id)
                    })
                    && let Some(hit) = closest_hit(pointer, &handles.items)
                {
                    let start = Start {
                        center,
                        extent: handles.extent,
                        parent,
                        pointer,
                    };
                    self.drag = Some(Drag::new(
                        entity.id,
                        entity.transform,
                        mode,
                        hit,
                        start,
                        camera,
                        rect,
                    ));
                    self.primary_captured = true;
                    started = true;
                }
                let active = self.drag.as_ref().map(|drag| drag.axis);
                let hover = hit.map(|hit| hit.axis);
                let painter = ctx.layer_painter(response.layer_id).with_clip_rect(rect);
                handles.paint(&painter, mode, active.or(hover), active.is_some());
                if active.is_some() {
                    ctx.set_cursor_icon(CursorIcon::Grabbing);
                } else if hover.is_some() {
                    ctx.set_cursor_icon(CursorIcon::Grab);
                }
            }
        }
        if started
            && let Some(drag) = &mut self.drag
            && let Some(pointer) = pointer.filter(|pos| Some(*pos) != press)
            && let Some(entity) = scene.entities.iter_mut().find(|e| e.id == drag.entity)
        {
            entity.transform = drag.transform(pointer, camera, rect);
        }

        let consumed = self.primary_captured;
        if release || !down {
            self.cancel();
            self.primary_captured = false;
        }
        consumed
    }
}

struct View {
    view_projection: Mat4,
    rect: Rect,
}

impl View {
    fn new(camera: &Camera, rect: Rect) -> Option<Self> {
        (rect.width() > 0.0 && rect.height() > 0.0).then(|| Self {
            view_projection: camera.view_projection(rect.aspect_ratio()),
            rect,
        })
    }

    fn project(&self, point: Vec3) -> Option<Pos2> {
        let clip = self.view_projection * point.extend(1.0);
        if !clip.is_finite() || clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w {
            return None;
        }
        let screen = clip.truncate() / clip.w;
        Some(self.rect.min + self.rect.size() * vec2(screen.x * 0.5 + 0.5, 0.5 - screen.y * 0.5))
    }

    fn handles(
        &self,
        center: Vec3,
        parent: Mat4,
        transform: Transform,
        mode: Mode,
    ) -> Option<Handles> {
        let origin = self.project(center)?;
        if !self.rect.expand(HANDLE_POINTS).contains(origin) {
            return None;
        }
        let clip = self.view_projection * center.extend(1.0);
        let shifted = clip + Vec4::X * (2.0 * HANDLE_POINTS * clip.w / self.rect.width());
        let world = self.view_projection.inverse() * shifted;
        let extent = (world.truncate() / world.w - center).length();

        let basis = if mode == Mode::Translate {
            AXES
        } else {
            let rotation = orientation(transform.rotation);
            AXES.map(|axis| {
                parent
                    .transform_vector3(rotation * axis)
                    .normalize_or_zero()
            })
        };
        let items = std::array::from_fn(|axis| {
            if mode == Mode::Rotate {
                let u = basis[(axis + 1) % 3];
                let v = basis[(axis + 2) % 3];
                let normal = u.cross(v).normalize_or_zero();
                if normal == Vec3::ZERO {
                    return None;
                }
                let screen = (0..=RING_STEPS)
                    .map(|step| {
                        let (sin, cos) = (RING_STEP * step as f32).sin_cos();
                        self.project(center + (u * cos + v * sin) * extent * 0.82)
                    })
                    .collect::<Option<Vec<_>>>()?;
                Some(Handle::Ring {
                    screen,
                    plane: RingPlane {
                        center,
                        u,
                        v,
                        normal,
                    },
                })
            } else {
                let direction = basis[axis];
                let start = self.project(center + direction * extent * 0.22)?;
                let end = self.project(center + direction * extent)?;
                (start.distance(end) > 10.0).then_some(Handle::Linear {
                    start,
                    end,
                    direction,
                })
            }
        });
        Some(Handles {
            origin,
            extent,
            items,
        })
    }
}

enum Handle {
    Linear {
        start: Pos2,
        end: Pos2,
        direction: Vec3,
    },
    Ring {
        screen: Vec<Pos2>,
        plane: RingPlane,
    },
}

struct Handles {
    origin: Pos2,
    extent: f32,
    items: [Option<Handle>; 3],
}

impl Handles {
    fn paint(&self, painter: &Painter, mode: Mode, highlight: Option<usize>, dragging: bool) {
        for (index, item) in self.items.iter().enumerate() {
            let color = match highlight {
                Some(axis) if axis == index => Color32::from_rgb(255, 227, 155),
                _ if dragging => COLORS[index].gamma_multiply(0.45),
                _ => COLORS[index],
            };
            let stroke = Stroke { width: 2.5, color };
            let shadow = Stroke {
                width: 5.0,
                color: OUTLINE,
            };
            match item {
                Some(Handle::Linear { start, end, .. }) => {
                    painter.line_segment([*start, *end], shadow);
                    painter.line_segment([*start, *end], stroke);
                    if mode == Mode::Translate {
                        let direction = (*end - *start).normalized();
                        let perpendicular = vec2(-direction.y, direction.x);
                        painter.add(Shape::convex_polygon(
                            vec![
                                *end + direction * 4.0,
                                *end - direction * 9.0 + perpendicular * 4.5,
                                *end - direction * 9.0 - perpendicular * 4.5,
                            ],
                            color,
                            Stroke {
                                width: 1.0,
                                color: OUTLINE,
                            },
                        ));
                    } else {
                        painter.rect_filled(
                            Rect::from_center_size(*end, ScreenVec::splat(11.0)),
                            1.0,
                            OUTLINE,
                        );
                        painter.rect_filled(
                            Rect::from_center_size(*end, ScreenVec::splat(8.0)),
                            1.0,
                            color,
                        );
                    }
                }
                Some(Handle::Ring { screen, .. }) => {
                    painter.add(Shape::line(screen.clone(), shadow));
                    painter.add(Shape::line(screen.clone(), stroke));
                }
                None => {}
            }
        }
        painter.circle_filled(self.origin, 3.5, OUTLINE);
        painter.circle_filled(self.origin, 2.0, Color32::WHITE);
    }
}

#[derive(Clone, Copy)]
struct Hit<'a> {
    axis: usize,
    tangent: ScreenVec,
    handle: &'a Handle,
}

fn closest_hit(pointer: Pos2, handles: &[Option<Handle>; 3]) -> Option<Hit<'_>> {
    let mut best = HIT_POINTS * HIT_POINTS;
    let mut hit = None;
    for (axis, handle) in handles.iter().enumerate() {
        let Some(handle) = handle else { continue };
        let mut segment = |start: Pos2, end: Pos2| {
            let tangent = end - start;
            let length = tangent.length_sq();
            if length < 0.001 {
                return;
            }
            let progress = ((pointer - start).dot(tangent) / length).clamp(0.0, 1.0);
            let distance = pointer.distance_sq(start + tangent * progress);
            if distance < best {
                best = distance;
                hit = Some(Hit {
                    axis,
                    tangent,
                    handle,
                });
            }
        };
        match handle {
            Handle::Linear { start, end, .. } => segment(*start, *end),
            Handle::Ring { screen, .. } => {
                for points in screen.windows(2) {
                    segment(points[0], points[1]);
                }
            }
        }
    }
    hit
}

struct Start {
    center: Vec3,
    extent: f32,
    parent: Mat4,
    pointer: Pos2,
}

struct Drag {
    entity: u32,
    original: Transform,
    mode: Mode,
    axis: usize,
    start: Start,
    control: Control,
}

enum Control {
    Linear {
        direction: Vec3,
        parameter: Option<f32>,
        pixels_per_unit: ScreenVec,
    },
    Arc {
        plane: RingPlane,
        previous: f32,
        accumulated: f32,
    },
    Tangent(ScreenVec),
}

impl Drag {
    fn new(
        entity: u32,
        original: Transform,
        mode: Mode,
        hit: Hit<'_>,
        start: Start,
        camera: &Camera,
        rect: Rect,
    ) -> Self {
        let ray = pointer_ray(camera, rect, start.pointer);
        let control = match hit.handle {
            Handle::Linear { direction, .. } => Control::Linear {
                direction: *direction,
                parameter: axis_parameter(start.center, *direction, ray),
                pixels_per_unit: hit.tangent / (start.extent * 0.78),
            },
            Handle::Ring { plane, .. } => {
                if plane.normal.dot(ray.1).abs() >= 0.28
                    && let Some(previous) = plane.angle(ray)
                {
                    Control::Arc {
                        plane: *plane,
                        previous,
                        accumulated: 0.0,
                    }
                } else {
                    let pixels_per_radian = (hit.tangent.length() / RING_STEP).max(28.0);
                    Control::Tangent(hit.tangent.normalized() * pixels_per_radian)
                }
            }
        };
        Self {
            entity,
            original,
            mode,
            axis: hit.axis,
            start,
            control,
        }
    }

    fn transform(&mut self, pointer: Pos2, camera: &Camera, rect: Rect) -> Transform {
        let mut transform = self.original;
        let delta = pointer - self.start.pointer;
        let ray = pointer_ray(camera, rect, pointer);
        match &mut self.control {
            Control::Linear {
                direction,
                parameter,
                pixels_per_unit,
            } => {
                let amount = parameter
                    .zip(axis_parameter(self.start.center, *direction, ray))
                    .map_or_else(
                        || delta.dot(*pixels_per_unit) / pixels_per_unit.length_sq(),
                        |(start, current)| current - start,
                    );
                if self.mode == Mode::Translate {
                    let inverse = self.start.parent.inverse();
                    let local =
                        self.original.position + inverse.transform_vector3(*direction * amount);
                    if local.is_finite() {
                        transform.position =
                            local.clamp(Vec3::splat(-1_000.0), Vec3::splat(1_000.0));
                    }
                } else {
                    let factor = (amount / self.start.extent).clamp(-12.0, 12.0).exp();
                    transform.scale[self.axis] =
                        (self.original.scale[self.axis] * factor).clamp(0.005, 100.0);
                }
            }
            Control::Arc {
                plane,
                previous,
                accumulated,
            } => {
                if let Some(angle) = plane.angle(ray) {
                    *accumulated += shortest_angle(angle - *previous);
                    *previous = angle;
                }
                transform.rotation = rotated(self.original.rotation, self.axis, *accumulated);
            }
            Control::Tangent(pixels_per_radian) => {
                let angle = delta.dot(*pixels_per_radian) / pixels_per_radian.length_sq();
                transform.rotation = rotated(self.original.rotation, self.axis, angle);
            }
        }
        transform
    }
}

#[derive(Clone, Copy)]
struct RingPlane {
    center: Vec3,
    u: Vec3,
    v: Vec3,
    normal: Vec3,
}

impl RingPlane {
    fn angle(self, (ray_origin, ray): (Vec3, Vec3)) -> Option<f32> {
        let incidence = self.normal.dot(ray);
        if incidence.abs() < 0.05 {
            return None;
        }
        let distance = self.normal.dot(self.center - ray_origin) / incidence;
        if distance <= 0.0 {
            return None;
        }
        let position = ray_origin + ray * distance - self.center;
        let coupling = self.u.dot(self.v);
        let cosine = position.dot(self.u) - coupling * position.dot(self.v);
        let sine = position.dot(self.v) - coupling * position.dot(self.u);
        (cosine.hypot(sine) > 0.0001).then(|| sine.atan2(cosine))
    }
}

fn pointer_ray(camera: &Camera, rect: Rect, pointer: Pos2) -> (Vec3, Vec3) {
    let position = (pointer - rect.min) / rect.size();
    camera.ray(Vec2::new(position.x, position.y), rect.aspect_ratio())
}

fn axis_parameter(origin: Vec3, axis: Vec3, (ray_origin, ray): (Vec3, Vec3)) -> Option<f32> {
    let alignment = axis.dot(ray);
    let denominator = 1.0 - alignment * alignment;
    let offset = origin - ray_origin;
    (denominator > 0.075).then(|| (alignment * ray.dot(offset) - axis.dot(offset)) / denominator)
}

fn shortest_angle(angle: f32) -> f32 {
    let pi = std::f32::consts::PI;
    (angle + pi).rem_euclid(TAU) - pi
}

fn orientation(rotation: Vec3) -> Quat {
    let radians = rotation * (TAU / 360.0);
    Quat::from_euler(EulerRot::XYZ, radians.x, radians.y, radians.z)
}

fn rotated(rotation: Vec3, axis: usize, angle: f32) -> Vec3 {
    if angle.abs() <= f32::EPSILON {
        return rotation;
    }
    let orientation = orientation(rotation) * Quat::from_axis_angle(AXES[axis], angle);
    let (x, y, z) = orientation.to_euler(EulerRot::XYZ);
    Vec3::new(x, y, z) * (360.0 / TAU)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{CentralPanel, Context, Event, Frame, Modifiers, RawInput, Sense};

    fn viewport() -> Rect {
        Rect::from_min_size(Pos2::ZERO, vec2(860.0, 620.0))
    }

    fn world_x_handle(camera: &Camera, scene: &Scene, id: u32) -> (Pos2, Pos2) {
        let view = View::new(camera, viewport()).unwrap();
        let center = scene.world_matrix(id).transform_point3(Vec3::ZERO);
        let handles = view
            .handles(
                center,
                Mat4::IDENTITY,
                Transform::default(),
                Mode::Translate,
            )
            .unwrap();
        let Some(Handle::Linear { start, end, .. }) = handles.items[0] else {
            panic!("world X should be visible");
        };
        (start.lerp(end, 0.75), end + (end - start) * 0.4)
    }

    #[test]
    fn translation_drag_consumes_release_and_changes_only_the_world_axis() {
        assert_viewport_drag(false);
        assert_viewport_drag(true);
    }

    fn assert_viewport_drag(coalesced: bool) {
        let mut scene = Scene::demo();
        let id = scene.entities[0].id;
        let camera = Camera::default();
        let original = scene.entities[0].transform;
        let ctx = Context::default();
        let mut gizmo = Gizmo::default();
        let (start, end) = world_x_handle(&camera, &scene, id);
        let mut run_frame = |events: Vec<Event>, consume| {
            let _ = ctx.run(
                RawInput {
                    screen_rect: Some(viewport()),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    CentralPanel::default().frame(Frame::NONE).show(ctx, |ui| {
                        let (_, response) =
                            ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
                        assert_eq!(
                            gizmo.interact(
                                &response,
                                &camera,
                                &mut scene,
                                Some(id),
                                Mode::Translate
                            ),
                            consume
                        );
                    });
                },
            );
        };
        let button = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        run_frame(vec![], false);
        let press = vec![Event::PointerMoved(start), button(start, true)];
        let release = vec![Event::PointerMoved(end), button(end, false)];
        if coalesced {
            run_frame([press, release].concat(), true);
        } else {
            run_frame(press, true);
            run_frame(vec![Event::PointerMoved(end)], true);
            run_frame(vec![button(end, false)], true);
        }
        run_frame(vec![], false);
        let moved = scene.entities[0].transform.position - original.position;
        assert!(moved.x > 0.1);
        assert!(moved.y.abs() < 0.0001 && moved.z.abs() < 0.0001);
    }

    #[test]
    fn translation_maps_a_world_axis_through_a_scaled_and_rotated_parent() {
        let camera = Camera::default();
        let view = View::new(&camera, viewport()).unwrap();
        let parent = Mat4::from_scale_rotation_translation(
            Vec3::new(1.7, 0.8, 2.4),
            Quat::from_rotation_y(0.7),
            Vec3::new(1.0, -0.5, 0.0),
        );
        let original = Transform::default();
        let center = parent.transform_point3(original.position);
        let handles = view
            .handles(center, parent, original, Mode::Translate)
            .unwrap();
        let Some(Handle::Linear { end, .. }) = handles.items[0] else {
            panic!("world X should be visible");
        };
        let hit = closest_hit(end, &handles.items).unwrap();
        let start = Start {
            center,
            extent: handles.extent,
            parent,
            pointer: end,
        };
        let mut drag = Drag::new(
            1,
            original,
            Mode::Translate,
            hit,
            start,
            &camera,
            viewport(),
        );
        let pointer = view
            .project(center + Vec3::X * handles.extent * 1.5)
            .unwrap();
        let moved = drag.transform(pointer, &camera, viewport());
        let displacement = parent.transform_point3(moved.position) - center;
        assert!(displacement.abs_diff_eq(Vec3::X * handles.extent * 0.5, 0.001));
    }

    #[test]
    fn ring_angle_and_local_rotation_follow_the_right_hand_rule() {
        let plane = RingPlane {
            center: Vec3::ZERO,
            u: Vec3::X,
            v: Vec3::Y,
            normal: Vec3::Z,
        };
        let from = plane
            .angle((Vec3::new(1.0, 0.0, 2.0), Vec3::NEG_Z))
            .unwrap();
        let to = plane
            .angle((Vec3::new(0.0, 1.0, 2.0), Vec3::NEG_Z))
            .unwrap();
        let angle = shortest_angle(to - from);
        let start = Vec3::new(23.0, -12.0, 0.0);
        let moved = orientation(rotated(start, 2, angle)) * Vec3::X;
        assert!(moved.abs_diff_eq(orientation(start) * Vec3::Y, 0.0001));
        assert!((shortest_angle(-6.0) - (TAU - 6.0)).abs() < 0.0001);
    }

    #[test]
    fn scale_preserves_positive_values_and_changes_only_the_dragged_component() {
        let camera = Camera::default();
        let view = View::new(&camera, viewport()).unwrap();
        let original = Transform {
            scale: Vec3::new(1.0, 2.0, 3.0),
            ..Default::default()
        };
        let handles = view
            .handles(Vec3::ZERO, Mat4::IDENTITY, original, Mode::Scale)
            .unwrap();
        let Some(Handle::Linear { end, .. }) = handles.items[1] else {
            panic!("local Y should be visible");
        };
        let hit = closest_hit(end, &handles.items).unwrap();
        let start = Start {
            center: Vec3::ZERO,
            extent: handles.extent,
            parent: Mat4::IDENTITY,
            pointer: end,
        };
        let mut drag = Drag::new(1, original, Mode::Scale, hit, start, &camera, viewport());
        let pointer = view.project(Vec3::Y * handles.extent * 0.5).unwrap();
        let changed = drag.transform(pointer, &camera, viewport());
        assert_eq!(changed.scale.x, original.scale.x);
        assert_eq!(changed.scale.z, original.scale.z);
        assert!((0.005..original.scale.y).contains(&changed.scale.y));
    }
}
