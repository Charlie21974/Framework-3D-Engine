use glam::{Mat4, Vec2, Vec3, Vec4};

const FIELD_OF_VIEW: f32 = 42.0_f32.to_radians();

#[derive(Clone, Copy)]
pub struct Camera {
    target: Vec3,
    yaw: f32,
    pitch: f32,
    distance: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            target: Vec3::new(0.0, 0.3, 0.0),
            yaw: 0.66,
            pitch: 0.40,
            distance: 18.5,
        }
    }
}

impl Camera {
    pub fn look_at(eye: Vec3, target: Vec3) -> Self {
        let offset = eye - target;
        let distance = offset.length();
        let unit = offset / distance;
        Self {
            target,
            distance,
            yaw: unit.x.atan2(unit.z),
            pitch: unit.y.asin(),
        }
    }

    pub fn eye(&self) -> Vec3 {
        let axis = Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.cos() * self.pitch.cos(),
        );
        self.target + self.distance * axis
    }

    pub fn focus_distance(&self) -> f32 {
        self.distance
    }

    /// The orbit pivot: where the camera looks and where new objects are created.
    pub fn target(&self) -> Vec3 {
        self.target
    }

    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        let view = Mat4::look_at_rh(self.eye(), self.target, Vec3::Y);
        let near = (self.distance * 0.001).clamp(0.002, 40.0);
        let far = (self.distance * 16.0).max(250.0);
        Mat4::perspective_rh(FIELD_OF_VIEW, aspect, near, far) * view
    }

    pub fn orbit(&mut self, delta: Vec2) {
        self.yaw = (self.yaw - delta.x * 0.006).rem_euclid(std::f32::consts::TAU);
        self.pitch = (self.pitch + delta.y * 0.006).clamp(-1.48, 1.48);
    }

    /// Fly-mode mouse look: turn around the eye instead of the pivot, keeping the pivot at the
    /// same distance in front of the camera.
    pub fn look(&mut self, delta: Vec2) {
        let eye = self.eye();
        self.orbit(delta);
        self.target = eye - (self.eye() - self.target);
    }

    /// Fly-mode movement: `local` is (right, up, forward) in metres. Moves eye and pivot
    /// together; up is world up so Q/E rise and sink regardless of pitch.
    pub fn fly(&mut self, local: Vec3) {
        let forward = (self.target - self.eye()).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        self.target += right * local.x + Vec3::Y * local.y + forward * local.z;
    }

    pub fn pan(&mut self, delta: Vec2, height: f32) {
        let forward = (self.target - self.eye()).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let units_per_point = 2.0 * self.distance * (FIELD_OF_VIEW * 0.5).tan() / height;
        self.target += (up * delta.y - right * delta.x) * units_per_point;
    }

    pub fn zoom(&mut self, scroll: f32) {
        self.distance = (self.distance * (-scroll * 0.002).exp()).clamp(0.06, 200_000.0);
    }

    pub fn frame(&mut self, center: Vec3, radius: f32, aspect: f32) {
        self.target = center;
        let vertical_half_angle = FIELD_OF_VIEW * 0.5;
        let horizontal_half_angle = (vertical_half_angle.tan() * aspect).atan();
        let limiting_angle = vertical_half_angle.min(horizontal_half_angle);
        self.distance = (radius * 1.28 / limiting_angle.sin()).clamp(0.12, 200_000.0);
    }

    pub fn ray(&self, position: Vec2, aspect: f32) -> (Vec3, Vec3) {
        let clip = Vec4::new(2.0 * position.x - 1.0, 1.0 - 2.0 * position.y, 0.0, 1.0);
        let point = self.view_projection(aspect).inverse() * clip;
        let eye = self.eye();
        let near = point.truncate() / point.w;
        (near, (near - eye).normalize())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn center_ray_points_at_the_target_after_navigation() {
        let mut camera = Camera::default();
        camera.orbit(Vec2::new(42.0, -30.0));
        camera.pan(Vec2::new(15.0, 21.0), 540.0);
        camera.zoom(150.0);
        let (origin, direction) = camera.ray(Vec2::splat(0.5), 1.63);
        assert!(direction.dot((camera.target - origin).normalize()) > 0.99999);
    }

    #[test]
    fn fly_look_keeps_the_eye_and_fly_moves_along_the_view() {
        let mut camera = Camera::default();
        let eye = camera.eye();
        camera.look(Vec2::new(80.0, -25.0));
        assert!(camera.eye().distance(eye) < 1e-4);
        let forward = (camera.target - camera.eye()).normalize();
        camera.fly(Vec3::new(0.0, 0.0, 2.0));
        assert!((camera.eye() - (eye + forward * 2.0)).length() < 1e-4);
        camera.fly(Vec3::new(0.0, 1.5, 0.0));
        assert!((camera.eye().y - (eye + forward * 2.0).y - 1.5).abs() < 1e-4);
    }

    #[test]
    fn framing_uses_the_narrower_dimension() {
        let mut camera = Camera::default();
        camera.frame(Vec3::ONE, 2.0, 1.5);
        let landscape_distance = camera.distance;
        camera.frame(Vec3::ONE, 2.0, 0.6);
        assert!(camera.distance > landscape_distance);
        assert_eq!(camera.target, Vec3::ONE);
    }
}
