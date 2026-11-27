mod analytic;
mod clipping;
mod gjk_epa;
mod queries;

use crate::manifold::ContactPoint;
use crate::shape::Shape;
use baryon_core::Pose;
use glam::Vec3;

/// Result of a narrowphase collision query.
///
/// Convention:
/// - For `test_sphere_sphere` and `test_sphere_box`, `normal` points **`B -> A`**.
/// - For `epa`, `normal` points **`A -> B`** (matching C++ `NarrowPhase::EPA`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollisionInfo {
    pub has_collision: bool,
    pub normal: Vec3,
    pub penetration: f32,
    pub contact_point: Vec3,
}

impl Default for CollisionInfo {
    fn default() -> Self {
        Self {
            has_collision: false,
            normal: Vec3::ZERO,
            penetration: 0.0,
            contact_point: Vec3::ZERO,
        }
    }
}

/// GJK Minkowski simplex with witness points on shapes A and B.
#[derive(Debug, Clone)]
pub struct Simplex {
    pub(super) points: [Vec3; 4],
    pub(super) support_a: [Vec3; 4],
    pub(super) support_b: [Vec3; 4],
    pub(super) has_witness: [bool; 4],
    pub(super) size: usize,
}

impl Default for Simplex {
    fn default() -> Self {
        Self::new()
    }
}

impl Simplex {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            points: [Vec3::ZERO; 4],
            support_a: [Vec3::ZERO; 4],
            support_b: [Vec3::ZERO; 4],
            has_witness: [false; 4],
            size: 0,
        }
    }

    pub fn push_front(&mut self, point: Vec3) {
        self.points = [point, self.points[0], self.points[1], self.points[2]];
        self.support_a = [Vec3::ZERO, self.support_a[0], self.support_a[1], self.support_a[2]];
        self.support_b = [Vec3::ZERO, self.support_b[0], self.support_b[1], self.support_b[2]];
        self.has_witness = [
            false,
            self.has_witness[0],
            self.has_witness[1],
            self.has_witness[2],
        ];
        self.size = (self.size + 1).min(4);
    }

    pub fn push_front_witness(&mut self, point: Vec3, sup_a: Vec3, sup_b: Vec3) {
        self.points = [point, self.points[0], self.points[1], self.points[2]];
        self.support_a = [sup_a, self.support_a[0], self.support_a[1], self.support_a[2]];
        self.support_b = [sup_b, self.support_b[0], self.support_b[1], self.support_b[2]];
        self.has_witness = [
            true,
            self.has_witness[0],
            self.has_witness[1],
            self.has_witness[2],
        ];
        self.size = (self.size + 1).min(4);
    }

    pub fn assign_points(&mut self, list: &[Vec3]) {
        self.size = list.len().min(4);
        for (i, &v) in list.iter().take(4).enumerate() {
            self.points[i] = v;
            self.support_a[i] = Vec3::ZERO;
            self.support_b[i] = Vec3::ZERO;
            self.has_witness[i] = false;
        }
    }

    pub fn keep_indices(&mut self, indices: &[usize]) {
        let mut new_pts = [Vec3::ZERO; 4];
        let mut new_sa = [Vec3::ZERO; 4];
        let mut new_sb = [Vec3::ZERO; 4];
        let mut new_wit = [false; 4];
        let mut new_size = 0usize;
        for &src in indices.iter().take(4) {
            new_pts[new_size] = self.points[src];
            new_sa[new_size] = self.support_a[src];
            new_sb[new_size] = self.support_b[src];
            new_wit[new_size] = self.has_witness[src];
            new_size += 1;
        }
        self.points = new_pts;
        self.support_a = new_sa;
        self.support_b = new_sb;
        self.has_witness = new_wit;
        self.size = new_size;
    }

    #[inline]
    #[must_use]
    pub fn size(&self) -> usize {
        self.size
    }

    #[inline]
    #[must_use]
    pub fn point(&self, i: usize) -> Vec3 {
        self.points[i]
    }
}

/// Constructs a `ContactPoint` whose `local_point_a` and `local_point_b` lie on the true
/// contacting surfaces of A and B separated by `-penetration * normal_b_to_a`.
#[inline]
#[must_use]
pub fn make_surface_contact(
    world_mid: Vec3,
    normal_b_to_a: Vec3,
    penetration: f32,
    pose_a: &Pose,
    pose_b: &Pose,
    feature_id: u64,
) -> ContactPoint {
    let half_pen = penetration * 0.5;
    let w_a = world_mid - normal_b_to_a * half_pen;
    let w_b = world_mid + normal_b_to_a * half_pen;
    ContactPoint {
        world_position: world_mid,
        local_point_a: pose_a.inverse_transform_point(w_a),
        local_point_b: pose_b.inverse_transform_point(w_b),
        penetration,
        feature_id,
        ..Default::default()
    }
}

pub struct NarrowPhase;

impl NarrowPhase {
    #[inline]
    #[must_use]
    pub fn support_point(shape: &Shape, pose: &Pose, dir: Vec3) -> Vec3 {
        shape.support_point(pose, dir)
    }
}

#[inline]
pub(super) fn closest_point_on_segment(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-12 {
        return a;
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a + ab * t
}

pub(super) fn closest_points_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    let (s, t) = if a <= 1e-10 && e <= 1e-10 {
        (0.0, 0.0)
    } else if a <= 1e-10 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-10 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-10 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}
