//! Small line icons painted with the egui painter, so the editor needs no icon font.

use eframe::egui::{Color32, Painter, Pos2, Rect, Sense, Stroke, Ui, Vec2, vec2};

#[derive(Clone, Copy)]
pub enum Icon {
    Folder,
    Mesh,
    Scene,
    Sun,
}

/// Allocate a 16-point square in the layout and paint the icon in it.
pub fn paint(ui: &mut Ui, icon: Icon, tint: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
    draw(ui.painter(), rect.center(), icon, tint);
}

fn polyline(painter: &Painter, center: Pos2, points: &[[f32; 2]], stroke: Stroke) {
    painter.line(
        points.iter().map(|[x, y]| center + vec2(*x, *y)).collect(),
        stroke,
    );
}

pub fn draw(painter: &Painter, center: Pos2, kind: Icon, tint: Color32) {
    let stroke = Stroke::new(1.15_f32, tint);
    match kind {
        Icon::Folder => polyline(
            painter,
            center,
            &[
                [-5.5, 4.0],
                [-5.5, -4.0],
                [-1.4, -4.0],
                [0.0, -2.5],
                [5.5, -2.5],
                [5.5, 4.0],
                [-5.5, 4.0],
            ],
            stroke,
        ),
        Icon::Mesh => {
            polyline(
                painter,
                center,
                &[
                    [0.0, -6.0],
                    [5.0, -3.0],
                    [5.0, 3.0],
                    [0.0, 6.0],
                    [-5.0, 3.0],
                    [-5.0, -3.0],
                    [0.0, -6.0],
                ],
                stroke,
            );
            polyline(
                painter,
                center,
                &[[-5.0, -3.0], [0.0, 0.0], [5.0, -3.0]],
                stroke,
            );
            polyline(painter, center, &[[0.0, 0.0], [0.0, 6.0]], stroke);
        }
        Icon::Scene => polyline(
            painter,
            center,
            &[
                [-7.0, 4.0],
                [-1.8, -4.8],
                [1.1, 0.0],
                [3.4, -2.3],
                [7.0, 4.0],
                [-7.0, 4.0],
            ],
            stroke,
        ),
        Icon::Sun => {
            painter.circle_stroke(center, 3.3, stroke);
            for axis in [Vec2::X, Vec2::Y, vec2(0.707, 0.707), vec2(0.707, -0.707)] {
                painter.line_segment([center + axis * 5.0, center + axis * 6.8], stroke);
                painter.line_segment([center - axis * 5.0, center - axis * 6.8], stroke);
            }
        }
    }
}

/// Disclosure triangle: pointing right when closed, down when open.
pub fn caret(painter: &Painter, center: Pos2, open: bool, color: Color32) {
    let points = if open {
        [vec2(-3.0, -1.5), vec2(0.0, 1.5), vec2(3.0, -1.5)]
    } else {
        [vec2(-1.5, -3.0), vec2(1.5, 0.0), vec2(-1.5, 3.0)]
    };
    painter.line(
        points.map(|offset| center + offset).to_vec(),
        Stroke::new(1.2_f32, color),
    );
}

/// An eye; struck through when `open` is false.
pub fn eye(painter: &Painter, center: Pos2, open: bool, color: Color32) {
    let stroke = Stroke::new(1.1_f32, color);
    let arc = |sign: f32| -> Vec<Pos2> {
        (0..=10)
            .map(|step| {
                let t = step as f32 / 10.0 * 2.0 - 1.0;
                center + vec2(t * 6.0, sign * 3.4 * (1.0 - t * t))
            })
            .collect()
    };
    painter.line(arc(-1.0), stroke);
    painter.line(arc(1.0), stroke);
    if open {
        painter.circle_filled(center, 1.7, color);
    } else {
        painter.line_segment([center + vec2(-5.0, 4.5), center + vec2(5.0, -4.5)], stroke);
    }
}

/// A padlock; the shackle lifts when unlocked.
pub fn lock(painter: &Painter, center: Pos2, locked: bool, color: Color32) {
    let stroke = Stroke::new(1.1_f32, color);
    let body = Rect::from_center_size(center + vec2(0.0, 2.0), vec2(9.0, 6.5));
    painter.rect_stroke(body, 1.0, stroke, eframe::egui::StrokeKind::Middle);
    let lift = if locked { 0.0 } else { -2.0 };
    let shackle: Vec<Pos2> = (0..=10)
        .map(|step| {
            let angle = std::f32::consts::PI * step as f32 / 10.0;
            center + vec2(-2.6 * angle.cos(), -1.2 + lift - 2.8 * angle.sin())
        })
        .collect();
    let left = shackle[0];
    let right = shackle[shackle.len() - 1];
    painter.line(shackle, stroke);
    painter.line_segment([left, pos(left.x, body.top())], stroke);
    if locked {
        painter.line_segment([right, pos(right.x, body.top())], stroke);
    }
}

fn pos(x: f32, y: f32) -> Pos2 {
    Pos2::new(x, y)
}

/// The Framework mark: two stacked chevrons.
pub fn mark(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.7_f32, color);
    for points in [
        [vec2(-7.0, 1.5), vec2(0.0, -7.0), vec2(7.0, 1.5)],
        [vec2(-7.0, 6.5), vec2(0.0, -2.0), vec2(7.0, 6.5)],
    ] {
        painter.line(points.map(|offset| center + offset).to_vec(), stroke);
    }
}
