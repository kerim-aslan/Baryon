use crate::aabb::Aabb;
use crate::manifold::{ContactManifold, ContactPoint};
use crate::ray::{Ray, RaycastHit};
use crate::shape::{
    Shape, SupportingFace, Triangle, ACTIVE_EDGE_01, ACTIVE_EDGE_12, ACTIVE_EDGE_20,
    MAX_SUPPORTING_FACE_VERTS,
};
use crate::sweep::SweepHit;
use baryon_core::{try_normalize_vec3, Pose};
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
    points: [Vec3; 4],
    support_a: [Vec3; 4],
    support_b: [Vec3; 4],
    has_witness: [bool; 4],
    size: usize,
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

pub struct NarrowPhase;

impl NarrowPhase {
    #[inline]
    #[must_use]
    pub fn support_point(shape: &Shape, pose: &Pose, dir: Vec3) -> Vec3 {
        shape.support_point(pose, dir)
    }

    #[must_use]
    pub fn test_sphere_sphere(
        r_a: f32,
        pose_a: &Pose,
        r_b: f32,
        pose_b: &Pose,
    ) -> Option<CollisionInfo> {
        let delta = pose_a.position - pose_b.position;
        let dist_sq = delta.length_squared();
        let total_radius = r_a + r_b;
        if dist_sq >= total_radius * total_radius {
            return None;
        }
        let dist = dist_sq.sqrt();
        if dist > 1e-6 {
            let normal = delta / dist; // B -> A
            let penetration = total_radius - dist;
            let contact_point = pose_b.position + normal * (r_b - penetration * 0.5);
            Some(CollisionInfo {
                has_collision: true,
                normal,
                penetration,
                contact_point,
            })
        } else {
            Some(CollisionInfo {
                has_collision: true,
                normal: Vec3::Y,
                penetration: total_radius,
                contact_point: pose_b.position,
            })
        }
    }

    #[must_use]
    pub fn test_sphere_box(
        r_a: f32,
        pose_a: &Pose,
        half_extents_b: Vec3,
        pose_b: &Pose,
    ) -> Option<CollisionInfo> {
        let local_sphere_pos = pose_b.inverse_transform_point(pose_a.position);
        let closest_local = local_sphere_pos.clamp(-half_extents_b, half_extents_b);
        let local_delta = local_sphere_pos - closest_local;
        let dist_sq = local_delta.length_squared();

        if dist_sq > r_a * r_a {
            return None;
        }

        if dist_sq > 1e-8 {
            let dist = dist_sq.sqrt();
            let local_normal = local_delta / dist;
            let normal = pose_b.orientation * local_normal; // B -> A
            let penetration = r_a - dist;
            let contact_point = pose_b.transform_point(closest_local);
            Some(CollisionInfo {
                has_collision: true,
                normal,
                penetration,
                contact_point,
            })
        } else {
            let d = half_extents_b - local_sphere_pos.abs();
            let mut local_normal = Vec3::Y;
            let mut min_d = d.y;
            if d.x < min_d {
                min_d = d.x;
                local_normal = Vec3::new(if local_sphere_pos.x >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0);
            }
            if d.y < min_d {
                min_d = d.y;
                local_normal = Vec3::new(0.0, if local_sphere_pos.y >= 0.0 { 1.0 } else { -1.0 }, 0.0);
            }
            if d.z < min_d {
                min_d = d.z;
                local_normal = Vec3::new(0.0, 0.0, if local_sphere_pos.z >= 0.0 { 1.0 } else { -1.0 });
            }
            let normal = pose_b.orientation * local_normal;
            let penetration = r_a + min_d;
            let contact_point = pose_a.position - normal * r_a;
            Some(CollisionInfo {
                has_collision: true,
                normal,
                penetration,
                contact_point,
            })
        }
    }

    pub fn test_box_box(
        ext_a: Vec3,
        pose_a: &Pose,
        ext_b: Vec3,
        pose_b: &Pose,
        out_manifold: &mut ContactManifold,
    ) -> bool {
        let axes_a = [
            pose_a.orientation * Vec3::X,
            pose_a.orientation * Vec3::Y,
            pose_a.orientation * Vec3::Z,
        ];
        let axes_b = [
            pose_b.orientation * Vec3::X,
            pose_b.orientation * Vec3::Y,
            pose_b.orientation * Vec3::Z,
        ];
        let d_vec = pose_a.position - pose_b.position; // Points B -> A

        let mut min_penetration = 1e30_f32;
        let mut min_weighted_pen = 1e30_f32;
        let mut best_axis = Vec3::ZERO;
        let mut best_axis_index: isize = -1;

        let mut test_axis = |raw_axis: Vec3, axis_id: isize, bias: f32| -> bool {
            let len_sq = raw_axis.length_squared();
            if len_sq < 1e-6 {
                return true;
            }
            let mut l = raw_axis * len_sq.sqrt().recip();
            if l.dot(d_vec) < 0.0 {
                l = -l;
            }
            let r_a = ext_a.x * axes_a[0].dot(l).abs()
                + ext_a.y * axes_a[1].dot(l).abs()
                + ext_a.z * axes_a[2].dot(l).abs();
            let r_b = ext_b.x * axes_b[0].dot(l).abs()
                + ext_b.y * axes_b[1].dot(l).abs()
                + ext_b.z * axes_b[2].dot(l).abs();
            let s = d_vec.dot(l).abs();
            let pen = (r_a + r_b) - s;
            if pen <= 0.0 {
                return false;
            }
            let weighted_pen = pen * bias;
            if weighted_pen < min_weighted_pen {
                min_weighted_pen = weighted_pen;
                min_penetration = pen;
                best_axis = l;
                best_axis_index = axis_id;
            }
            true
        };

        for (i, &ax) in axes_a.iter().enumerate() {
            if !test_axis(ax, i as isize, 1.0) {
                return false;
            }
        }
        for (i, &ax) in axes_b.iter().enumerate() {
            if !test_axis(ax, (3 + i) as isize, 1.0) {
                return false;
            }
        }
        let mut edge_idx = 6_isize;
        for &ax_a in &axes_a {
            for &ax_b in &axes_b {
                let edge_axis = ax_a.cross(ax_b);
                if !test_axis(edge_axis, edge_idx, 1.05) {
                    return false;
                }
                edge_idx += 1;
            }
        }

        if best_axis_index < 0 {
            return false;
        }

        out_manifold.normal = best_axis;
        out_manifold.penetration = min_penetration;

        if best_axis_index < 6 {
            clip_box_box_faces(
                ext_a,
                pose_a,
                ext_b,
                pose_b,
                &axes_a,
                &axes_b,
                best_axis,
                best_axis_index as usize,
                out_manifold,
            );
        } else {
            let rel_idx = (best_axis_index - 6) as usize;
            let e_a = rel_idx / 3;
            let e_b = rel_idx % 3;
            let mut pt_edge_a = pose_a.position;
            let mut pt_edge_b = pose_b.position;
            let ext_arr_a = [ext_a.x, ext_a.y, ext_a.z];
            let ext_arr_b = [ext_b.x, ext_b.y, ext_b.z];
            for k in 0..3 {
                if k != e_a {
                    let sign = if best_axis.dot(axes_a[k]) > 0.0 {
                        -1.0
                    } else {
                        1.0
                    };
                    pt_edge_a += axes_a[k] * (sign * ext_arr_a[k]);
                }
                if k != e_b {
                    let sign = if best_axis.dot(axes_b[k]) > 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    pt_edge_b += axes_b[k] * (sign * ext_arr_b[k]);
                }
            }
            let d1 = axes_a[e_a];
            let d2 = axes_b[e_b];
            let r = pt_edge_a - pt_edge_b;
            let b = d1.dot(d2);
            let c = d1.dot(r);
            let f = d2.dot(r);
            let denom = 1.0 - b * b;
            let mut s_a = 0.0_f32;
            let mut s_b = 0.0_f32;
            if denom > 1e-6 {
                s_a = ((b * f - c) / denom).clamp(-ext_arr_a[e_a], ext_arr_a[e_a]);
                s_b = (b * s_a + f).clamp(-ext_arr_b[e_b], ext_arr_b[e_b]);
                s_a = (b * s_b - c).clamp(-ext_arr_a[e_a], ext_arr_a[e_a]);
            }
            let world_pos = ((pt_edge_a + d1 * s_a) + (pt_edge_b + d2 * s_b)) * 0.5;
            out_manifold.add_contact(ContactPoint {
                world_position: world_pos,
                local_point_a: pose_a.inverse_transform_point(world_pos),
                local_point_b: pose_b.inverse_transform_point(world_pos),
                penetration: min_penetration,
                ..Default::default()
            });
        }

        if out_manifold.contact_count == 0 {
            let box_a = Shape::Box {
                half_extents: ext_a,
            };
            let box_b = Shape::Box {
                half_extents: ext_b,
            };
            let p_a = box_a.support_point(pose_a, -best_axis);
            let p_b = box_b.support_point(pose_b, best_axis);
            let world_pos = (p_a + p_b) * 0.5;
            out_manifold.add_contact(ContactPoint {
                world_position: world_pos,
                local_point_a: pose_a.inverse_transform_point(world_pos),
                local_point_b: pose_b.inverse_transform_point(world_pos),
                penetration: min_penetration,
                ..Default::default()
            });
        }

        out_manifold.compute_tangents();
        true
    }

    #[must_use]
    pub fn test_capsule_sphere(
        cap_radius: f32,
        cap_height: f32,
        pose_cap: &Pose,
        sphere_radius: f32,
        pose_sphere: &Pose,
    ) -> Option<CollisionInfo> {
        let axis = pose_cap.orientation * Vec3::Y;
        let half_h = cap_height * 0.5;
        let a0 = pose_cap.position - axis * half_h;
        let a1 = pose_cap.position + axis * half_h;
        let closest_on_cap = closest_point_on_segment(a0, a1, pose_sphere.position);
        let delta = closest_on_cap - pose_sphere.position; // B -> A (sphere -> cap)
        let dist_sq = delta.length_squared();
        let total_r = cap_radius + sphere_radius;
        if dist_sq >= total_r * total_r {
            return None;
        }
        let dist = dist_sq.sqrt();
        let normal = if dist > 1e-6 {
            delta / dist
        } else {
            Vec3::Y
        };
        let penetration = total_r - dist;
        let contact_point = pose_sphere.position + normal * (sphere_radius - penetration * 0.5);
        Some(CollisionInfo {
            has_collision: true,
            normal,
            penetration,
            contact_point,
        })
    }

    #[must_use]
    pub fn test_capsule_capsule(
        r_a: f32,
        h_a: f32,
        pose_a: &Pose,
        r_b: f32,
        h_b: f32,
        pose_b: &Pose,
    ) -> Option<CollisionInfo> {
        let axis_a = pose_a.orientation * Vec3::Y;
        let axis_b = pose_b.orientation * Vec3::Y;
        let a0 = pose_a.position - axis_a * (h_a * 0.5);
        let a1 = pose_a.position + axis_a * (h_a * 0.5);
        let b0 = pose_b.position - axis_b * (h_b * 0.5);
        let b1 = pose_b.position + axis_b * (h_b * 0.5);

        let (pa, pb) = closest_points_segments(a0, a1, b0, b1);
        let delta = pa - pb; // B -> A
        let dist_sq = delta.length_squared();
        let total_r = r_a + r_b;
        if dist_sq >= total_r * total_r {
            return None;
        }
        let dist = dist_sq.sqrt();
        let normal = if dist > 1e-6 {
            delta / dist
        } else {
            try_normalize_vec3(axis_a.cross(axis_b)).unwrap_or(Vec3::Y)
        };
        let penetration = total_r - dist;
        let contact_point = pb + normal * (r_b - penetration * 0.5);
        Some(CollisionInfo {
            has_collision: true,
            normal,
            penetration,
            contact_point,
        })
    }

    /// Analytic Capsule vs Box narrowphase. Normal points **`B -> A`** (Box -> Capsule).
    #[must_use]
    pub fn test_capsule_box(
        cap_radius: f32,
        cap_height: f32,
        pose_cap: &Pose,
        half_extents: Vec3,
        pose_box: &Pose,
    ) -> Option<CollisionInfo> {
        let axis_world = pose_cap.orientation * Vec3::Y;
        let half_h = cap_height * 0.5;
        let p0_local = pose_box.inverse_transform_point(pose_cap.position - axis_world * half_h);
        let p1_local = pose_box.inverse_transform_point(pose_cap.position + axis_world * half_h);

        // Find the closest point between the capsule's local segment [p0_local, p1_local] and the AABB [-he, +he].
        let seg = p1_local - p0_local;
        let seg_len_sq = seg.length_squared();
        let mut best_t = 0.0_f32;
        let mut best_dist_sq = f32::INFINITY;

        // Golden-section / ternary refinement on convex distance-squared function f(t) = dist^2(p(t), Box).
        let eval = |t: f32| -> (f32, Vec3, Vec3) {
            let p = p0_local + seg * t;
            let c = p.clamp(-half_extents, half_extents);
            ((p - c).length_squared(), p, c)
        };

        if seg_len_sq <= 1e-10 {
            let (d2, _, _) = eval(0.0);
            best_dist_sq = d2;
            best_t = 0.0;
        } else {
            // Coarse sample + exact unimodal golden-section minimization (guaranteed global minimum
            // because distance-squared between a line segment and a convex AABB is convex!).
            let mut lo = 0.0_f32;
            let mut hi = 1.0_f32;
            const PHI: f32 = 0.618_034;
            let mut m1 = hi - PHI * (hi - lo);
            let mut m2 = lo + PHI * (hi - lo);
            let mut f1 = eval(m1).0;
            let mut f2 = eval(m2).0;
            for _ in 0..16 {
                if f1 < f2 {
                    hi = m2;
                    m2 = m1;
                    f2 = f1;
                    m1 = hi - PHI * (hi - lo);
                    f1 = eval(m1).0;
                } else {
                    lo = m1;
                    m1 = m2;
                    f1 = f2;
                    m2 = lo + PHI * (hi - lo);
                    f2 = eval(m2).0;
                }
            }
            for cand_t in [0.0, 1.0, 0.5 * (lo + hi)] {
                let d2 = eval(cand_t).0;
                if d2 < best_dist_sq {
                    best_dist_sq = d2;
                    best_t = cand_t;
                }
            }
        }

        if best_dist_sq >= cap_radius * cap_radius {
            return None;
        }

        let (_, local_seg_pt, local_box_pt) = eval(best_t);
        let local_delta = local_seg_pt - local_box_pt;
        if best_dist_sq > 1e-8 {
            let dist = best_dist_sq.sqrt();
            let local_n = local_delta / dist;
            let normal = pose_box.orientation * local_n; // B -> A
            let penetration = cap_radius - dist;
            let contact_point = pose_box.transform_point(local_box_pt);
            Some(CollisionInfo {
                has_collision: true,
                normal,
                penetration,
                contact_point,
            })
        } else {
            // Segment center penetrates inside box; push out along minimum-depth face.
            let d = half_extents - local_seg_pt.abs();
            let (min_d, local_n) = if d.x <= d.y && d.x <= d.z {
                (
                    d.x,
                    Vec3::new(if local_seg_pt.x >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0),
                )
            } else if d.y <= d.z {
                (
                    d.y,
                    Vec3::new(0.0, if local_seg_pt.y >= 0.0 { 1.0 } else { -1.0 }, 0.0),
                )
            } else {
                (
                    d.z,
                    Vec3::new(0.0, 0.0, if local_seg_pt.z >= 0.0 { 1.0 } else { -1.0 }),
                )
            };
            let normal = pose_box.orientation * local_n;
            let penetration = cap_radius + min_d;
            let contact_point = pose_box.transform_point(local_seg_pt) - normal * cap_radius;
            Some(CollisionInfo {
                has_collision: true,
                normal,
                penetration,
                contact_point,
            })
        }
    }

    /// Builds a physically accurate multi-point contact manifold by extracting supporting faces
    /// from both convex shapes along `normal_b_to_a` and clipping them with Sutherland-Hodgman.
    ///
    /// Every resulting contact point carries its own exact individual penetration depth and a
    /// persistent `feature_id` for warm-starting.
    #[allow(clippy::too_many_arguments)]
    pub fn build_clipped_manifold(
        shape_a: &Shape,
        pose_a: &Pose,
        shape_b: &Shape,
        pose_b: &Pose,
        normal_b_to_a: Vec3,
        fallback_point: Vec3,
        fallback_penetration: f32,
        out_manifold: &mut ContactManifold,
    ) {
        let Some(normal) = try_normalize_vec3(normal_b_to_a) else {
            return;
        };
        let face_a = shape_a.supporting_face(pose_a, -normal);
        let face_b = shape_b.supporting_face(pose_b, normal);

        // Single-point contact (e.g. Sphere, Cone apex, Capsule pole).
        if face_a.count < 2 || face_b.count < 2 {
            let fid = ((face_a.face_id as u64) << 32) | ((face_b.face_id as u64) << 16);
            out_manifold.add_contact(ContactPoint {
                world_position: fallback_point,
                local_point_a: pose_a.inverse_transform_point(fallback_point),
                local_point_b: pose_b.inverse_transform_point(fallback_point),
                penetration: fallback_penetration,
                feature_id: fid,
                ..Default::default()
            });
            return;
        }

        // Segment-Segment (edge-edge, e.g., Capsule-Capsule or Cylinder-Cylinder side).
        if face_a.count == 2 && face_b.count == 2 {
            let a0 = face_a.vertices[0];
            let a1 = face_a.vertices[1];
            let b0 = face_b.vertices[0];
            let b1 = face_b.vertices[1];
            let dir_a = a1 - a0;
            let dir_b = b1 - b0;
            let len_a_sq = dir_a.length_squared();
            let len_b_sq = dir_b.length_squared();

            if len_a_sq > 1e-8 && len_b_sq > 1e-8 {
                let ua = dir_a * len_a_sq.sqrt().recip();
                let ub = dir_b * len_b_sq.sqrt().recip();
                if ua.dot(ub).abs() > 0.96 {
                    // Nearly parallel segments: clip B onto A's interval to emit up to 2 contacts.
                    let t_b0 = (b0 - a0).dot(ua);
                    let t_b1 = (b1 - a0).dot(ua);
                    let len_a = len_a_sq.sqrt();
                    let t_min = t_b0.min(t_b1).max(0.0);
                    let t_max = t_b0.max(t_b1).min(len_a);
                    if t_max > t_min + 1e-4 {
                        let base_fid =
                            ((face_a.face_id as u64) << 32) | ((face_b.face_id as u64) << 16);
                        for (idx, t) in [t_min, t_max].into_iter().enumerate() {
                            let pa = a0 + ua * t;
                            let pb = closest_point_on_segment(b0, b1, pa);
                            let pen = (pb - pa).dot(normal).max(0.0);
                            let wp = (pa + pb) * 0.5;
                            out_manifold.add_contact(ContactPoint {
                                world_position: wp,
                                local_point_a: pose_a.inverse_transform_point(wp),
                                local_point_b: pose_b.inverse_transform_point(wp),
                                penetration: pen,
                                feature_id: base_fid | (idx as u64 + 1),
                                ..Default::default()
                            });
                        }
                        return;
                    }
                }
            }

            let (pa, pb) = closest_points_segments(a0, a1, b0, b1);
            let pen = (pb - pa).dot(normal).max(fallback_penetration);
            let wp = (pa + pb) * 0.5;
            let fid = ((face_a.face_id as u64) << 32) | ((face_b.face_id as u64) << 16) | 1;
            out_manifold.add_contact(ContactPoint {
                world_position: wp,
                local_point_a: pose_a.inverse_transform_point(wp),
                local_point_b: pose_b.inverse_transform_point(wp),
                penetration: pen,
                feature_id: fid,
                ..Default::default()
            });
            return;
        }

        // At least one face has >= 3 vertices: choose reference face (most aligned with normal).
        let face_normal_a = compute_polygon_normal(&face_a);
        let face_normal_b = compute_polygon_normal(&face_b);

        let a_is_ref = if face_a.count >= 3 && face_b.count >= 3 {
            let align_a = face_normal_a.map_or(0.0, |n| n.dot(-normal).abs());
            let align_b = face_normal_b.map_or(0.0, |n| n.dot(normal).abs());
            align_a >= align_b
        } else {
            face_a.count >= 3
        };

        let (ref_face, inc_face, ref_n_raw) = if a_is_ref {
            (&face_a, &face_b, face_normal_a.unwrap_or(-normal))
        } else {
            (&face_b, &face_a, face_normal_b.unwrap_or(normal))
        };

        // Ensure ref_n points outward from the reference shape toward the incident shape.
        let desired_ref_dir = if a_is_ref { -normal } else { normal };
        let ref_n = if ref_n_raw.dot(desired_ref_dir) >= 0.0 {
            ref_n_raw
        } else {
            -ref_n_raw
        };

        // Clip incident polygon/segment against the side planes of the reference face.
        let mut clipped = [Vec3::ZERO; MAX_SUPPORTING_FACE_VERTS * 2];
        let mut clipped_ids = [0u16; MAX_SUPPORTING_FACE_VERTS * 2];
        let mut clipped_count = inc_face.count.min(clipped.len());
        for i in 0..clipped_count {
            clipped[i] = inc_face.vertices[i];
            clipped_ids[i] = (i as u16) + 1;
        }

        let mut next_buf = [Vec3::ZERO; MAX_SUPPORTING_FACE_VERTS * 2];
        let mut next_ids = [0u16; MAX_SUPPORTING_FACE_VERTS * 2];

        for e in 0..ref_face.count {
            if clipped_count == 0 {
                break;
            }
            let v0 = ref_face.vertices[e];
            let v1 = ref_face.vertices[(e + 1) % ref_face.count];
            let edge = v1 - v0;
            // Side plane normal pointing INWARD into the reference polygon.
            let Some(side_inward) = try_normalize_vec3(ref_n.cross(edge)) else {
                continue;
            };
            // Verify inward orientation against reference face centroid.
            let mut centroid = Vec3::ZERO;
            for &rv in ref_face.as_slice() {
                centroid += rv;
            }
            centroid /= ref_face.count as f32;
            let plane_n = if (centroid - v0).dot(side_inward) >= 0.0 {
                side_inward
            } else {
                -side_inward
            };
            let plane_d = v0.dot(plane_n);

            let mut out_n = 0usize;
            for i in 0..clipped_count {
                let cur = clipped[i];
                let prev = clipped[(i + clipped_count - 1) % clipped_count];
                let cur_id = clipped_ids[i];
                let d_cur = cur.dot(plane_n) - plane_d;
                let d_prev = prev.dot(plane_n) - plane_d;
                let cur_in = d_cur >= -1e-4;
                let prev_in = d_prev >= -1e-4;

                if cur_in != prev_in {
                    let denom = d_prev - d_cur;
                    let t = if denom.abs() > 1e-8 {
                        (d_prev / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    if out_n < next_buf.len() {
                        next_buf[out_n] = prev + (cur - prev) * t;
                        next_ids[out_n] = ((e as u16 + 1) << 8) | cur_id;
                        out_n += 1;
                    }
                }
                if cur_in && out_n < next_buf.len() {
                    next_buf[out_n] = cur;
                    next_ids[out_n] = cur_id;
                    out_n += 1;
                }
            }
            clipped_count = out_n;
            clipped[..clipped_count].copy_from_slice(&next_buf[..clipped_count]);
            clipped_ids[..clipped_count].copy_from_slice(&next_ids[..clipped_count]);
        }

        let ref_v0 = ref_face.vertices[0];
        let base_fid = ((face_a.face_id as u64) << 32) | ((face_b.face_id as u64) << 16);
        let mut candidates: Vec<ContactPoint> = Vec::with_capacity(clipped_count);

        for i in 0..clipped_count {
            let v = clipped[i];
            // Exact signed penetration depth of this specific clipped vertex into the reference plane.
            let pen = (ref_v0 - v).dot(ref_n);
            if pen >= -2e-3 {
                let clamped_pen = pen.max(0.0);
                // Project onto midpoint between incident point and reference plane along ref_n.
                let wp = v + ref_n * (clamped_pen * 0.5);
                candidates.push(ContactPoint {
                    world_position: wp,
                    local_point_a: pose_a.inverse_transform_point(wp),
                    local_point_b: pose_b.inverse_transform_point(wp),
                    penetration: clamped_pen,
                    feature_id: base_fid | (clipped_ids[i] as u64),
                    ..Default::default()
                });
            }
        }

        if candidates.is_empty() {
            out_manifold.add_contact(ContactPoint {
                world_position: fallback_point,
                local_point_a: pose_a.inverse_transform_point(fallback_point),
                local_point_b: pose_b.inverse_transform_point(fallback_point),
                penetration: fallback_penetration,
                feature_id: base_fid,
                ..Default::default()
            });
        } else if out_manifold.contact_count == 0 && candidates.len() > 4 {
            out_manifold.reduce_contacts(&candidates);
        } else {
            for cp in candidates {
                out_manifold.add_contact(cp);
            }
        }
    }

    /// Filters a triangle contact normal using the triangle's precomputed `active_edges` bitmask
    /// (Voronoi-region internal edge filtering) to eliminate ghost collisions on flat or concave
    /// mesh/heightfield seams.
    ///
    /// `raw_normal_tri_to_body` is the unit contact normal pointing from triangle (`B`) to body (`A`).
    #[must_use]
    pub fn filter_triangle_contact_normal(
        tri: &Triangle,
        pose_tri: &Pose,
        active_edges: u8,
        contact_world_pt: Vec3,
        raw_normal_tri_to_body: Vec3,
    ) -> Vec3 {
        let v0 = pose_tri.transform_point(tri.v0);
        let v1 = pose_tri.transform_point(tri.v1);
        let v2 = pose_tri.transform_point(tri.v2);
        let Some(mut face_n) = try_normalize_vec3((v1 - v0).cross(v2 - v0)) else {
            return raw_normal_tri_to_body;
        };
        if face_n.dot(raw_normal_tri_to_body) < 0.0 {
            face_n = -face_n;
        }
        // If already aligned with the triangle face normal, no filtering needed.
        if raw_normal_tri_to_body.dot(face_n) >= 0.999 {
            return face_n;
        }

        // Determine Voronoi region of `contact_world_pt` in the triangle plane.
        let p = contact_world_pt;
        let e01 = v1 - v0;
        let e12 = v2 - v1;
        let e20 = v0 - v2;

        // Outward edge normals in the triangle plane (pointing away from triangle interior).
        let n01 = e01.cross(face_n);
        let n12 = e12.cross(face_n);
        let n20 = e20.cross(face_n);

        let d01 = (p - v0).dot(n01);
        let d12 = (p - v1).dot(n12);
        let d20 = (p - v2).dot(n20);

        const EDGE_EPS: f32 = -1e-3;
        let near_01 = d01 >= EDGE_EPS;
        let near_12 = d12 >= EDGE_EPS;
        let near_20 = d20 >= EDGE_EPS;

        // Interior contact: always snap to face normal.
        if !near_01 && !near_12 && !near_20 {
            return face_n;
        }

        // Check whether any Voronoi region boundary the contact lies on is an ACTIVE edge.
        let hits_active = (near_01 && (active_edges & ACTIVE_EDGE_01) != 0)
            || (near_12 && (active_edges & ACTIVE_EDGE_12) != 0)
            || (near_20 && (active_edges & ACTIVE_EDGE_20) != 0);

        if hits_active {
            // Genuine convex ridge or boundary edge: preserve EPA/GJK edge normal.
            raw_normal_tri_to_body
        } else {
            // Flat or concave internal mesh seam: suppress ghost edge normal.
            face_n
        }
    }

    pub fn gjk(
        shape_a: &Shape,
        pose_a: &Pose,
        shape_b: &Shape,
        pose_b: &Pose,
    ) -> Option<Simplex> {
        let mut direction = pose_b.position - pose_a.position;
        if direction.length_squared() < 1e-4 {
            direction = Vec3::X;
        }
        let mut simplex = Simplex::new();
        let sup_a = shape_a.support_point(pose_a, direction);
        let sup_b = shape_b.support_point(pose_b, -direction);
        let support = sup_a - sup_b;

        simplex.push_front_witness(support, sup_a, sup_b);
        direction = -support;

        for _ in 0..64 {
            let sa = shape_a.support_point(pose_a, direction);
            let sb = shape_b.support_point(pose_b, -direction);
            let sup = sa - sb;
            if sup.dot(direction) < -1e-5 {
                return None;
            }
            simplex.push_front_witness(sup, sa, sb);
            if handle_simplex(&mut simplex, &mut direction) {
                return Some(simplex);
            }
        }
        None
    }

    #[must_use]
    pub fn gjk_distance(
        shape_a: &Shape,
        pose_a: &Pose,
        shape_b: &Shape,
        pose_b: &Pose,
    ) -> (f32, Vec3, Vec3) {
        gjk_distance_impl(shape_a, pose_a, shape_b, pose_b)
    }

    /// Expanding Polytope Algorithm returning collision normal pointing **`A -> B`**.
    #[must_use]
    pub fn epa(
        simplex: &Simplex,
        shape_a: &Shape,
        pose_a: &Pose,
        shape_b: &Shape,
        pose_b: &Pose,
    ) -> CollisionInfo {
        let mut vertices = Vec::with_capacity(64);
        build_initial_epa_vertices(simplex, shape_a, pose_a, shape_b, pose_b, &mut vertices);

        let mut faces = Vec::with_capacity(128);
        faces.push(make_epa_face(&vertices, 0, 1, 2));
        faces.push(make_epa_face(&vertices, 0, 2, 3));
        faces.push(make_epa_face(&vertices, 0, 3, 1));
        faces.push(make_epa_face(&vertices, 1, 3, 2));

        let closest_face =
            expand_epa_polytope(shape_a, pose_a, shape_b, pose_b, &mut vertices, &mut faces);
        compute_epa_contact_info(&closest_face, &vertices, shape_a, pose_a, shape_b, pose_b)
    }

    #[must_use]
    pub fn raycast(shape: &Shape, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
        match shape {
            Shape::Sphere { radius } => raycast_sphere(*radius, pose, ray),
            Shape::Box { half_extents } => raycast_box(*half_extents, pose, ray),
            Shape::Capsule { radius, height } => raycast_capsule(*radius, *height, pose, ray),
            Shape::Cylinder {
                radius,
                half_height,
            } => raycast_cylinder(*radius, *half_height, pose, ray),
            Shape::Cone { radius, height } => raycast_cone(*radius, *height, pose, ray),
            Shape::Triangle(tri) => raycast_triangle(tri, pose, ray),
            Shape::ConvexHull { .. } => raycast_convex_hull(shape, pose, ray),
            Shape::StaticMesh(mesh) => raycast_static_mesh(mesh, pose, ray),
            Shape::Heightfield(hf) => raycast_heightfield(hf, pose, ray),
            Shape::Compound(children) => {
                let mut best: Option<RaycastHit> = None;
                for child in children {
                    let child_pose = pose.compose(&child.local_pose);
                    if let Some(hit) = Self::raycast(&child.shape, &child_pose, ray) {
                        if best.is_none_or(|b| hit.distance < b.distance) {
                            best = Some(hit);
                        }
                    }
                }
                best
            }
        }
    }

    #[must_use]
    pub fn test_overlap(shape_a: &Shape, pose_a: &Pose, shape_b: &Shape, pose_b: &Pose) -> bool {
        if let Shape::Compound(children_a) = shape_a {
            for child in children_a {
                let child_pose = pose_a.compose(&child.local_pose);
                if Self::test_overlap(&child.shape, &child_pose, shape_b, pose_b) {
                    return true;
                }
            }
            return false;
        }
        if let Shape::Compound(children_b) = shape_b {
            for child in children_b {
                let child_pose = pose_b.compose(&child.local_pose);
                if Self::test_overlap(shape_a, pose_a, &child.shape, &child_pose) {
                    return true;
                }
            }
            return false;
        }

        let aabb_a = shape_a.compute_local_aabb().transform_by_pose(pose_a);
        let aabb_b = shape_b.compute_local_aabb().transform_by_pose(pose_b);
        if !aabb_a.intersects(&aabb_b) {
            return false;
        }

        if let Shape::Heightfield(hf_a) = shape_a {
            let inv_rot = pose_a.orientation.conjugate();
            let local_pose = Pose::new(
                inv_rot * (pose_b.position - pose_a.position),
                inv_rot * pose_b.orientation,
            );
            let query_aabb = shape_b.compute_local_aabb().transform_by_pose(&local_pose);
            let mut found = false;
            hf_a.query_triangles(&query_aabb, |tri| {
                if !found && Self::gjk(&Shape::Triangle(*tri), pose_a, shape_b, pose_b).is_some() {
                    found = true;
                }
            });
            return found;
        }
        if let Shape::Heightfield(hf_b) = shape_b {
            let inv_rot = pose_b.orientation.conjugate();
            let local_pose = Pose::new(
                inv_rot * (pose_a.position - pose_b.position),
                inv_rot * pose_a.orientation,
            );
            let query_aabb = shape_a.compute_local_aabb().transform_by_pose(&local_pose);
            let mut found = false;
            hf_b.query_triangles(&query_aabb, |tri| {
                if !found && Self::gjk(shape_a, pose_a, &Shape::Triangle(*tri), pose_b).is_some() {
                    found = true;
                }
            });
            return found;
        }
        if let Shape::StaticMesh(sm_a) = shape_a {
            let inv_rot = pose_a.orientation.conjugate();
            let local_pose = Pose::new(
                inv_rot * (pose_b.position - pose_a.position),
                inv_rot * pose_b.orientation,
            );
            let query_aabb = shape_b.compute_local_aabb().transform_by_pose(&local_pose);
            let mut found = false;
            sm_a.query_triangles(&query_aabb, |tri| {
                if !found && Self::gjk(&Shape::Triangle(*tri), pose_a, shape_b, pose_b).is_some() {
                    found = true;
                }
            });
            return found;
        }
        if let Shape::StaticMesh(sm_b) = shape_b {
            let inv_rot = pose_b.orientation.conjugate();
            let local_pose = Pose::new(
                inv_rot * (pose_a.position - pose_b.position),
                inv_rot * pose_a.orientation,
            );
            let query_aabb = shape_a.compute_local_aabb().transform_by_pose(&local_pose);
            let mut found = false;
            sm_b.query_triangles(&query_aabb, |tri| {
                if !found && Self::gjk(shape_a, pose_a, &Shape::Triangle(*tri), pose_b).is_some() {
                    found = true;
                }
            });
            return found;
        }

        match (shape_a, shape_b) {
            (Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) => {
                let r_sum = ra + rb;
                (pose_a.position - pose_b.position).length_squared() <= r_sum * r_sum
            }
            (Shape::Sphere { radius }, Shape::Box { half_extents }) => {
                Self::test_sphere_box(*radius, pose_a, *half_extents, pose_b).is_some()
            }
            (Shape::Box { half_extents }, Shape::Sphere { radius }) => {
                Self::test_sphere_box(*radius, pose_b, *half_extents, pose_a).is_some()
            }
            (
                Shape::Box {
                    half_extents: ea,
                },
                Shape::Box {
                    half_extents: eb,
                },
            ) => {
                let mut m = ContactManifold::new(
                    baryon_core::BodyHandle::default(),
                    baryon_core::BodyHandle::default(),
                );
                Self::test_box_box(*ea, pose_a, *eb, pose_b, &mut m)
            }
            _ => Self::gjk(shape_a, pose_a, shape_b, pose_b).is_some(),
        }
    }

    #[must_use]
    pub fn sweep_shape(
        shape_a: &Shape,
        start_pose_a: &Pose,
        direction: Vec3,
        max_distance: f32,
        shape_b: &Shape,
        pose_b: &Pose,
    ) -> Option<SweepHit> {
        if !max_distance.is_finite() || max_distance <= 0.0 {
            return None;
        }
        let dir = try_normalize_vec3(direction)?;

        if let Shape::Compound(children_a) = shape_a {
            let mut best: Option<SweepHit> = None;
            for child in children_a {
                let child_pose = start_pose_a.compose(&child.local_pose);
                if let Some(hit) =
                    Self::sweep_shape(&child.shape, &child_pose, dir, max_distance, shape_b, pose_b)
                {
                    if best.is_none_or(|b| hit.distance < b.distance) {
                        best = Some(hit);
                    }
                }
            }
            return best;
        }

        if let Shape::Compound(children_b) = shape_b {
            let mut best: Option<SweepHit> = None;
            for child in children_b {
                let child_pose = pose_b.compose(&child.local_pose);
                if let Some(hit) =
                    Self::sweep_shape(shape_a, start_pose_a, dir, max_distance, &child.shape, &child_pose)
                {
                    if best.is_none_or(|b| hit.distance < b.distance) {
                        best = Some(hit);
                    }
                }
            }
            return best;
        }

        if let Shape::StaticMesh(mesh_b) = shape_b {
            return sweep_against_triangles(
                shape_a,
                start_pose_a,
                dir,
                max_distance,
                pose_b,
                |qaabb, cb| mesh_b.query_triangles(qaabb, cb),
            );
        }
        if let Shape::Heightfield(hf_b) = shape_b {
            return sweep_against_triangles(
                shape_a,
                start_pose_a,
                dir,
                max_distance,
                pose_b,
                |qaabb, cb| hf_b.query_triangles(qaabb, cb),
            );
        }

        let aabb_b = shape_b.compute_local_aabb().transform_by_pose(pose_b);
        let aabb_a_start = shape_a.compute_local_aabb().transform_by_pose(start_pose_a);
        let end_pose_a = Pose::new(start_pose_a.position + dir * max_distance, start_pose_a.orientation);
        let aabb_a_end = shape_a.compute_local_aabb().transform_by_pose(&end_pose_a);
        let swept_aabb_a = aabb_a_start.merged(&aabb_a_end).expanded(Vec3::splat(0.05));
        if !swept_aabb_a.intersects(&aabb_b) {
            return None;
        }

        if Self::test_overlap(shape_a, start_pose_a, shape_b, pose_b) {
            return Some(SweepHit {
                point: start_pose_a.position,
                normal: -dir,
                distance: 0.0,
                fraction: 0.0,
                body: None,
            });
        }

        const HIT_TOLERANCE: f32 = 2e-3;
        const MAX_ITER: usize = 32;
        let mut t = 0.0_f32;
        let mut last_valid_pt_b = pose_b.position;
        let mut last_valid_norm = -dir;

        for _ in 0..MAX_ITER {
            let cur_pose_a = Pose::new(start_pose_a.position + dir * t, start_pose_a.orientation);
            let (dist, pt_a, pt_b) = Self::gjk_distance(shape_a, &cur_pose_a, shape_b, pose_b);

            if dist > 1e-4 {
                last_valid_pt_b = pt_b;
                if let Some(n) = try_normalize_vec3(pt_a - pt_b) {
                    last_valid_norm = n;
                }
            }

            if dist <= HIT_TOLERANCE {
                let fraction = (t / max_distance).clamp(0.0, 1.0);
                let (point, normal) = if dist < 1e-4 {
                    (last_valid_pt_b, last_valid_norm)
                } else {
                    (pt_b, try_normalize_vec3(pt_a - pt_b).unwrap_or(-dir))
                };
                return Some(SweepHit {
                    point,
                    normal,
                    distance: t,
                    fraction,
                    body: None,
                });
            }

            let to_b = pt_b - pt_a;
            let closing_speed = if dist > 1e-6 {
                dir.dot(to_b) / dist
            } else {
                0.0
            };
            let step = if closing_speed <= 0.0 {
                dist.max(0.01)
            } else {
                dist
            };
            t += step;
            if t >= max_distance {
                break;
            }
        }
        None
    }
}

fn sweep_against_triangles(
    shape_a: &Shape,
    start_pose_a: &Pose,
    dir: Vec3,
    max_distance: f32,
    pose_b: &Pose,
    query_fn: impl FnOnce(&Aabb, &mut dyn FnMut(&Triangle)),
) -> Option<SweepHit> {
    let inv_rot = pose_b.orientation.conjugate();
    let local_start = Pose::new(
        inv_rot * (start_pose_a.position - pose_b.position),
        inv_rot * start_pose_a.orientation,
    );
    let local_end = Pose::new(
        inv_rot * (start_pose_a.position + dir * max_distance - pose_b.position),
        inv_rot * start_pose_a.orientation,
    );
    let local_aabb = shape_a.compute_local_aabb();
    let qaabb = local_aabb
        .transform_by_pose(&local_start)
        .merged(&local_aabb.transform_by_pose(&local_end))
        .expanded(Vec3::splat(0.1));

    let mut best: Option<SweepHit> = None;
    let mut cb = |tri: &Triangle| {
        let tri_shape = Shape::Triangle(*tri);
        let limit = best.map_or(max_distance, |b| b.distance);
        if let Some(hit) = NarrowPhase::sweep_shape(shape_a, start_pose_a, dir, limit, &tri_shape, pose_b) {
            if best.is_none_or(|b| hit.distance < b.distance) {
                best = Some(SweepHit {
                    fraction: (hit.distance / max_distance).clamp(0.0, 1.0),
                    ..hit
                });
            }
        }
    };
    query_fn(&qaabb, &mut cb);
    best
}

// ==================== GJK / EPA Internals ====================

#[derive(Debug, Clone, Copy)]
struct GjkWitness {
    w: Vec3,
    sup_a: Vec3,
    sup_b: Vec3,
}

fn compute_support(
    shape_a: &Shape,
    pose_a: &Pose,
    shape_b: &Shape,
    pose_b: &Pose,
    dir: Vec3,
) -> GjkWitness {
    let sup_a = shape_a.support_point(pose_a, dir);
    let sup_b = shape_b.support_point(pose_b, -dir);
    GjkWitness {
        w: sup_a - sup_b,
        sup_a,
        sup_b,
    }
}

fn closest_point_on_segment_to_origin(a: Vec3, b: Vec3) -> (Vec3, f32, f32) {
    let ab = b - a;
    let denom = ab.length_squared();
    if denom < 1e-20 {
        return (a, 1.0, 0.0);
    }
    let t = (-a.dot(ab) / denom).clamp(0.0, 1.0);
    (a + ab * t, 1.0 - t, t)
}

fn closest_point_on_triangle_to_origin(a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f32, f32, f32) {
    let ab = b - a;
    let ac = c - a;
    let ap = -a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 1.0, 0.0, 0.0);
    }

    let bp = -b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 0.0, 1.0, 0.0);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let t = if denom > 1e-20 { d1 / denom } else { 0.0 };
        return (a + ab * t, 1.0 - t, t, 0.0);
    }

    let cp = -c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 0.0, 0.0, 1.0);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let t = if denom > 1e-20 { d2 / denom } else { 0.0 };
        return (a + ac * t, 1.0 - t, 0.0, t);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let t = if denom > 1e-20 { (d4 - d3) / denom } else { 0.0 };
        return (b + (c - b) * t, 0.0, 1.0 - t, t);
    }

    let denom = va + vb + vc;
    if denom.abs() < 1e-20 {
        let third = 1.0 / 3.0;
        return ((a + b + c) * third, third, third, third);
    }
    let rv = vb / denom;
    let rw = vc / denom;
    let ru = 1.0 - rv - rw;
    (a + ab * rv + ac * rw, ru, rv, rw)
}

fn origin_inside_tetrahedron(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> bool {
    let mut n0 = (b - a).cross(c - a);
    if n0.dot(d - a) > 0.0 {
        n0 = -n0;
    }
    if n0.dot(-a) > 0.0 {
        return false;
    }
    let mut n1 = (c - a).cross(d - a);
    if n1.dot(b - a) > 0.0 {
        n1 = -n1;
    }
    if n1.dot(-a) > 0.0 {
        return false;
    }
    let mut n2 = (d - a).cross(b - a);
    if n2.dot(c - a) > 0.0 {
        n2 = -n2;
    }
    if n2.dot(-a) > 0.0 {
        return false;
    }
    let mut n3 = (d - b).cross(c - b);
    if n3.dot(a - b) > 0.0 {
        n3 = -n3;
    }
    n3.dot(-b) <= 0.0
}

fn closest_point_on_tetrahedron_to_origin(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    d: Vec3,
) -> (Vec3, f32, f32, f32, f32) {
    if origin_inside_tetrahedron(a, b, c, d) {
        return (Vec3::ZERO, 0.25, 0.25, 0.25, 0.25);
    }
    let mut best_dist_sq = 1e30_f32;
    let mut best = Vec3::ZERO;
    let (mut u, mut v, mut w, mut x) = (1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);

    let triangles = [
        (a, b, c, [true, true, true, false]),
        (a, b, d, [true, true, false, true]),
        (a, c, d, [true, false, true, true]),
        (b, c, d, [false, true, true, true]),
    ];
    for (p0, p1, p2, mask) in triangles {
        let (p, bu, bv, bw) = closest_point_on_triangle_to_origin(p0, p1, p2);
        let dsq = p.length_squared();
        if dsq < best_dist_sq {
            best_dist_sq = dsq;
            best = p;
            let vals = [bu, bv, bw];
            let mut vi = 0;
            let mut res = [0.0_f32; 4];
            for idx in 0..4 {
                if mask[idx] {
                    res[idx] = vals[vi];
                    vi += 1;
                }
            }
            u = res[0];
            v = res[1];
            w = res[2];
            x = res[3];
        }
    }

    let edges = [
        (a, b, 0, 1),
        (a, c, 0, 2),
        (a, d, 0, 3),
        (b, c, 1, 2),
        (b, d, 1, 3),
        (c, d, 2, 3),
    ];
    for (p0, p1, i0, i1) in edges {
        let (pe, eu, ev) = closest_point_on_segment_to_origin(p0, p1);
        let dsq = pe.length_squared();
        if dsq < best_dist_sq {
            best_dist_sq = dsq;
            best = pe;
            let mut res = [0.0_f32; 4];
            res[i0] = eu;
            res[i1] = ev;
            u = res[0];
            v = res[1];
            w = res[2];
            x = res[3];
        }
    }

    (best, u, v, w, x)
}

fn gjk_distance_impl(
    shape_a: &Shape,
    pose_a: &Pose,
    shape_b: &Shape,
    pose_b: &Pose,
) -> (f32, Vec3, Vec3) {
    let mut simplex = [GjkWitness {
        w: Vec3::ZERO,
        sup_a: Vec3::ZERO,
        sup_b: Vec3::ZERO,
    }; 4];

    let init_dir = try_normalize_vec3(pose_a.position - pose_b.position).unwrap_or(Vec3::X);
    simplex[0] = compute_support(shape_a, pose_a, shape_b, pose_b, init_dir);
    let mut n = 1usize;

    const MAX_ITER: usize = 64;
    const CONVERGENCE: f32 = 1e-5;
    const EPSILON: f32 = 1e-8;
    const EPS_R: f32 = 1e-6;

    let mut closest = Vec3::ZERO;
    let (mut bu, mut bv, mut bw, mut bx) = (1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);

    let witness_from_bary = |s: &[GjkWitness; 4], u: f32, v: f32, w: f32, x: f32| -> (Vec3, Vec3) {
        (
            s[0].sup_a * u + s[1].sup_a * v + s[2].sup_a * w + s[3].sup_a * x,
            s[0].sup_b * u + s[1].sup_b * v + s[2].sup_b * w + s[3].sup_b * x,
        )
    };

    for _ in 0..MAX_ITER {
        bu = 1.0;
        bv = 0.0;
        bw = 0.0;
        bx = 0.0;

        match n {
            1 => {
                closest = simplex[0].w;
            }
            2 => {
                let (c, u, v) = closest_point_on_segment_to_origin(simplex[0].w, simplex[1].w);
                closest = c;
                bu = u;
                bv = v;
            }
            3 => {
                let (c, u, v, w) = closest_point_on_triangle_to_origin(
                    simplex[0].w,
                    simplex[1].w,
                    simplex[2].w,
                );
                closest = c;
                bu = u;
                bv = v;
                bw = w;
            }
            _ => {
                if origin_inside_tetrahedron(
                    simplex[0].w,
                    simplex[1].w,
                    simplex[2].w,
                    simplex[3].w,
                ) {
                    return (0.0, simplex[0].sup_a, simplex[0].sup_b);
                }
                let (c, u, v, w, x) = closest_point_on_tetrahedron_to_origin(
                    simplex[0].w,
                    simplex[1].w,
                    simplex[2].w,
                    simplex[3].w,
                );
                closest = c;
                bu = u;
                bv = v;
                bw = w;
                bx = x;
            }
        }

        let dist_sq = closest.length_squared();
        if dist_sq < EPSILON * EPSILON {
            let (pa, pb) = witness_from_bary(&simplex, bu, bv, bw, bx);
            return (0.0, pa, pb);
        }

        let dir = try_normalize_vec3(-closest).unwrap_or(Vec3::X);
        let wnew = compute_support(shape_a, pose_a, shape_b, pose_b, dir);
        let delta = wnew.w.dot(dir) - closest.dot(dir);
        if delta < CONVERGENCE {
            let (pa, pb) = witness_from_bary(&simplex, bu, bv, bw, bx);
            return (dist_sq.sqrt(), pa, pb);
        }

        if simplex[..n]
            .iter()
            .any(|s| (wnew.w - s.w).length_squared() < 1e-10)
        {
            let (pa, pb) = witness_from_bary(&simplex, bu, bv, bw, bx);
            return (dist_sq.sqrt(), pa, pb);
        }

        simplex[n] = wnew;
        n += 1;

        match n {
            4 => {
                if origin_inside_tetrahedron(
                    simplex[0].w,
                    simplex[1].w,
                    simplex[2].w,
                    simplex[3].w,
                ) {
                    return (0.0, simplex[0].sup_a, simplex[0].sup_b);
                }
                let (c, u, v, w, x) = closest_point_on_tetrahedron_to_origin(
                    simplex[0].w,
                    simplex[1].w,
                    simplex[2].w,
                    simplex[3].w,
                );
                closest = c;
                bu = u;
                bv = v;
                bw = w;
                bx = x;
            }
            3 => {
                let (c, u, v, w) = closest_point_on_triangle_to_origin(
                    simplex[0].w,
                    simplex[1].w,
                    simplex[2].w,
                );
                closest = c;
                bu = u;
                bv = v;
                bw = w;
                bx = 0.0;
            }
            2 => {
                let (c, u, v) = closest_point_on_segment_to_origin(simplex[0].w, simplex[1].w);
                closest = c;
                bu = u;
                bv = v;
                bw = 0.0;
                bx = 0.0;
            }
            _ => {}
        }

        let mut new_s = [wnew; 4];
        let mut k = 0usize;
        if bu > EPS_R {
            new_s[k] = simplex[0];
            k += 1;
        }
        if n >= 2 && bv > EPS_R {
            new_s[k] = simplex[1];
            k += 1;
        }
        if n >= 3 && bw > EPS_R {
            new_s[k] = simplex[2];
            k += 1;
        }
        if n >= 4 && bx > EPS_R {
            new_s[k] = simplex[3];
            k += 1;
        }
        if k == 0 {
            new_s[0] = wnew;
            k = 1;
        }
        simplex[..k].copy_from_slice(&new_s[..k]);
        n = k;
    }

    let (pa, pb) = witness_from_bary(&simplex, bu, bv, bw, bx);
    (closest.length(), pa, pb)
}

fn handle_simplex(simplex: &mut Simplex, direction: &mut Vec3) -> bool {
    match simplex.size {
        2 => {
            let a = simplex.points[0];
            let b = simplex.points[1];
            let ab = b - a;
            let ao = -a;
            let cross = ab.cross(ao);
            if cross.length_squared() < 1e-8 {
                let perp = if ab.x.abs() < 0.85 * ab.length() {
                    Vec3::X
                } else {
                    Vec3::Y
                };
                *direction = ab.cross(perp);
                if direction.length_squared() < 1e-8 {
                    *direction = Vec3::Z;
                }
            } else {
                *direction = cross.cross(ab);
            }
            false
        }
        3 => {
            let a = simplex.points[0];
            let b = simplex.points[1];
            let c = simplex.points[2];
            let ab = b - a;
            let ac = c - a;
            let ao = -a;
            let abc = ab.cross(ac);
            if abc.cross(ac).dot(ao) > 0.0 {
                if ac.dot(ao) > 0.0 {
                    simplex.keep_indices(&[0, 2]);
                    *direction = ac.cross(ao).cross(ac);
                } else if ab.dot(ao) > 0.0 {
                    simplex.keep_indices(&[0, 1]);
                    *direction = ab.cross(ao).cross(ab);
                } else {
                    simplex.keep_indices(&[0]);
                    *direction = ao;
                }
            } else if ab.cross(abc).dot(ao) > 0.0 {
                if ab.dot(ao) > 0.0 {
                    simplex.keep_indices(&[0, 1]);
                    *direction = ab.cross(ao).cross(ab);
                } else {
                    simplex.keep_indices(&[0]);
                    *direction = ao;
                }
            } else if abc.dot(ao) > 0.0 {
                *direction = abc;
            } else {
                simplex.keep_indices(&[0, 2, 1]);
                *direction = -abc;
            }
            false
        }
        _ => {
            let a = simplex.points[0];
            let b = simplex.points[1];
            let c = simplex.points[2];
            let d = simplex.points[3];
            let ab = b - a;
            let ac = c - a;
            let ad = d - a;
            let ao = -a;
            let abc = ab.cross(ac);
            let acd = ac.cross(ad);
            let adb = ad.cross(ab);
            if abc.dot(ao) > 0.0 {
                simplex.keep_indices(&[0, 1, 2]);
                return handle_simplex(simplex, direction);
            }
            if acd.dot(ao) > 0.0 {
                simplex.keep_indices(&[0, 2, 3]);
                return handle_simplex(simplex, direction);
            }
            if adb.dot(ao) > 0.0 {
                simplex.keep_indices(&[0, 3, 1]);
                return handle_simplex(simplex, direction);
            }
            true
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct EpaVertex {
    minkowski: Vec3,
    support_a: Vec3,
    support_b: Vec3,
}

#[derive(Debug, Clone, Copy)]
struct EpaFace {
    v1: usize,
    v2: usize,
    v3: usize,
    normal: Vec3,
    distance: f32,
}

fn build_initial_epa_vertices(
    simplex: &Simplex,
    shape_a: &Shape,
    pose_a: &Pose,
    shape_b: &Shape,
    pose_b: &Pose,
    vertices: &mut Vec<EpaVertex>,
) {
    const FALLBACK_AXES: [Vec3; 6] = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];

    for i in 0..simplex.size {
        if simplex.has_witness[i] {
            vertices.push(EpaVertex {
                minkowski: simplex.points[i],
                support_a: simplex.support_a[i],
                support_b: simplex.support_b[i],
            });
        } else {
            let p = simplex.points[i];
            let dir = try_normalize_vec3(p).unwrap_or(FALLBACK_AXES[i % 6]);
            vertices.push(EpaVertex {
                minkowski: p,
                support_a: shape_a.support_point(pose_a, dir),
                support_b: shape_b.support_point(pose_b, -dir),
            });
        }
    }

    if vertices.len() < 4 {
        for &axis in &FALLBACK_AXES {
            if vertices.len() >= 4 {
                break;
            }
            let p_a = shape_a.support_point(pose_a, axis);
            let p_b = shape_b.support_point(pose_b, -axis);
            let p = p_a - p_b;
            if vertices
                .iter()
                .all(|v| (v.minkowski - p).length_squared() >= 1e-6)
            {
                vertices.push(EpaVertex {
                    minkowski: p,
                    support_a: p_a,
                    support_b: p_b,
                });
            }
        }
        while vertices.len() < 4 {
            let base = vertices.first().map_or(Vec3::ZERO, |v| v.minkowski);
            let p = base + FALLBACK_AXES[vertices.len()] * 0.01;
            vertices.push(EpaVertex {
                minkowski: p,
                support_a: p,
                support_b: Vec3::ZERO,
            });
        }
    }
}

fn make_epa_face(vertices: &[EpaVertex], mut i1: usize, mut i2: usize, i3: usize) -> EpaFace {
    let v1 = vertices[i1].minkowski;
    let v2 = vertices[i2].minkowski;
    let v3 = vertices[i3].minkowski;
    let cross = (v2 - v1).cross(v3 - v1);
    let mut n = if let Some(norm) = try_normalize_vec3(cross) {
        norm
    } else {
        let edge = v2 - v1;
        if edge.length_squared() > 1e-12 {
            let perp = if edge.x.abs() < 0.85 * edge.length() {
                Vec3::X
            } else {
                Vec3::Y
            };
            try_normalize_vec3(edge.cross(perp)).unwrap_or(Vec3::Y)
        } else {
            Vec3::Y
        }
    };
    let mut d = n.dot(v1);
    if d < 0.0 {
        n = -n;
        d = -d;
        core::mem::swap(&mut i1, &mut i2);
    }
    EpaFace {
        v1: i1,
        v2: i2,
        v3: i3,
        normal: n,
        distance: d,
    }
}

fn expand_epa_polytope(
    shape_a: &Shape,
    pose_a: &Pose,
    shape_b: &Shape,
    pose_b: &Pose,
    vertices: &mut Vec<EpaVertex>,
    faces: &mut Vec<EpaFace>,
) -> EpaFace {
    let mut closest_face = EpaFace {
        v1: 0,
        v2: 1,
        v3: 2,
        normal: Vec3::Y,
        distance: 0.0,
    };
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(64);

    for _ in 0..48 {
        if faces.is_empty() {
            break;
        }
        let mut min_dist = 1e10_f32;
        let mut closest_idx = 0usize;
        for (i, f) in faces.iter().enumerate() {
            if f.distance < min_dist {
                min_dist = f.distance;
                closest_idx = i;
            }
        }
        closest_face = faces[closest_idx];
        let search_dir = if closest_face.normal.length_squared() >= 1e-8 {
            closest_face.normal
        } else {
            Vec3::Y
        };

        let p_a = shape_a.support_point(pose_a, search_dir);
        let p_b = shape_b.support_point(pose_b, -search_dir);
        let p = p_a - p_b;

        if p.dot(search_dir) - closest_face.distance < 1e-5 {
            break;
        }
        if vertices
            .iter()
            .any(|v| (v.minkowski - p).length_squared() < 1e-10)
        {
            break;
        }

        vertices.push(EpaVertex {
            minkowski: p,
            support_a: p_a,
            support_b: p_b,
        });
        let new_v_idx = vertices.len() - 1;
        edges.clear();

        let add_edge = |edges: &mut Vec<(usize, usize)>, a: usize, b: usize| {
            if let Some(pos) = edges.iter().position(|&(ea, eb)| ea == b && eb == a) {
                edges.swap_remove(pos);
            } else {
                edges.push((a, b));
            }
        };

        let mut i = 0;
        while i < faces.len() {
            if faces[i].normal.dot(p - vertices[faces[i].v1].minkowski) > 0.0 {
                add_edge(&mut edges, faces[i].v1, faces[i].v2);
                add_edge(&mut edges, faces[i].v2, faces[i].v3);
                add_edge(&mut edges, faces[i].v3, faces[i].v1);
                faces.swap_remove(i);
            } else {
                i += 1;
            }
        }

        if edges.is_empty() {
            break;
        }
        for &(ea, eb) in &edges {
            faces.push(make_epa_face(vertices, ea, eb, new_v_idx));
        }
        if faces.len() > 256 || vertices.len() > 256 {
            break;
        }
    }
    closest_face
}

fn compute_epa_contact_info(
    closest_face: &EpaFace,
    vertices: &[EpaVertex],
    shape_a: &Shape,
    pose_a: &Pose,
    shape_b: &Shape,
    pose_b: &Pose,
) -> CollisionInfo {
    let normal = try_normalize_vec3(closest_face.normal)
        .unwrap_or_else(|| try_normalize_vec3(pose_b.position - pose_a.position).unwrap_or(Vec3::X));

    let penetration = if closest_face.distance.is_finite() && closest_face.distance >= 0.0 {
        closest_face.distance
    } else {
        0.0
    };

    let (p_a, p_b) = if closest_face.v1 < vertices.len()
        && closest_face.v2 < vertices.len()
        && closest_face.v3 < vertices.len()
    {
        let v1 = vertices[closest_face.v1];
        let v2 = vertices[closest_face.v2];
        let v3 = vertices[closest_face.v3];
        let (_, bu, bv, bw) =
            closest_point_on_triangle_to_origin(v1.minkowski, v2.minkowski, v3.minkowski);
        (
            v1.support_a * bu + v2.support_a * bv + v3.support_a * bw,
            v1.support_b * bu + v2.support_b * bv + v3.support_b * bw,
        )
    } else {
        (
            shape_a.support_point(pose_a, normal),
            shape_b.support_point(pose_b, -normal),
        )
    };

    let is_box_a = matches!(shape_a, Shape::Box { .. });
    let is_box_b = matches!(shape_b, Shape::Box { .. });
    let is_tri_a = matches!(shape_a, Shape::Triangle(_));
    let is_tri_b = matches!(shape_b, Shape::Triangle(_));

    let mut contact_point = if is_tri_b || (!is_box_a && is_box_b && !is_tri_a) {
        p_a
    } else if is_tri_a || (is_box_a && !is_box_b) {
        p_b
    } else {
        (p_a + p_b) * 0.5
    };

    if !contact_point.is_finite() {
        contact_point = (pose_a.position + pose_b.position) * 0.5;
    }

    CollisionInfo {
        has_collision: true,
        normal,
        penetration,
        contact_point,
    }
}

// ==================== Box-Box Face Clipping ====================

#[derive(Debug, Clone, Copy)]
struct ClipVertex {
    point: Vec3,
}

fn clip_polygon_with_plane(
    in_verts: &[ClipVertex],
    plane_origin: Vec3,
    plane_normal: Vec3,
    out_verts: &mut [ClipVertex; 8],
) -> usize {
    let mut out_count = 0usize;
    let n = in_verts.len();
    if n == 0 {
        return 0;
    }
    for i in 0..n {
        let v1 = in_verts[i];
        let v2 = in_verts[(i + 1) % n];
        let d1 = (v1.point - plane_origin).dot(plane_normal);
        let d2 = (v2.point - plane_origin).dot(plane_normal);

        if d1 <= 0.0 && out_count < 8 {
            out_verts[out_count] = v1;
            out_count += 1;
        }
        if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) && out_count < 8 {
            let t = d1 / (d1 - d2);
            out_verts[out_count] = ClipVertex {
                point: v1.point + (v2.point - v1.point) * t,
            };
            out_count += 1;
        }
    }
    out_count
}

#[derive(Debug, Clone, Copy)]
struct BoxCandidate {
    point: Vec3,
    depth: f32,
    u: f32,
    v: f32,
}

fn select_quadrant_contacts(
    candidates: &[BoxCandidate],
    pose_a: &Pose,
    pose_b: &Pose,
    out_manifold: &mut ContactManifold,
) {
    if candidates.len() <= 4 {
        for cand in candidates {
            out_manifold.add_contact(ContactPoint {
                world_position: cand.point,
                local_point_a: pose_a.inverse_transform_point(cand.point),
                local_point_b: pose_b.inverse_transform_point(cand.point),
                penetration: cand.depth,
                ..Default::default()
            });
        }
        return;
    }

    let mut chosen = [usize::MAX; 4];
    let mut chosen_count = 0usize;
    for q in 0..4 {
        let mut max_val = -1e30_f32;
        let mut best_cand: Option<usize> = None;
        for (i, c) in candidates.iter().enumerate() {
            let val = match q {
                0 => c.u + c.v,
                1 => -c.u + c.v,
                2 => -c.u - c.v,
                _ => c.u - c.v,
            };
            if val > max_val {
                max_val = val;
                best_cand = Some(i);
            }
        }
        if let Some(bc) = best_cand {
            if !chosen[..chosen_count].contains(&bc) {
                chosen[chosen_count] = bc;
                chosen_count += 1;
            }
        }
    }

    for i in 0..candidates.len() {
        if chosen_count >= 4 {
            break;
        }
        if !chosen[..chosen_count].contains(&i) {
            chosen[chosen_count] = i;
            chosen_count += 1;
        }
    }

    for &idx in &chosen[..chosen_count] {
        let cand = candidates[idx];
        out_manifold.add_contact(ContactPoint {
            world_position: cand.point,
            local_point_a: pose_a.inverse_transform_point(cand.point),
            local_point_b: pose_b.inverse_transform_point(cand.point),
            penetration: cand.depth,
            ..Default::default()
        });
    }
}

fn get_box_face_tangents(axis_idx: usize, axes: &[Vec3; 3], ext: Vec3) -> (Vec3, Vec3, f32, f32) {
    match axis_idx {
        0 => (axes[1], axes[2], ext.y, ext.z),
        1 => (axes[0], axes[2], ext.x, ext.z),
        _ => (axes[0], axes[1], ext.x, ext.y),
    }
}

#[allow(clippy::too_many_arguments)]
fn clip_box_box_faces(
    ext_a: Vec3,
    pose_a: &Pose,
    ext_b: Vec3,
    pose_b: &Pose,
    axes_a: &[Vec3; 3],
    axes_b: &[Vec3; 3],
    best_axis: Vec3,
    best_axis_index: usize,
    out_manifold: &mut ContactManifold,
) {
    let ref_is_a = best_axis_index < 3;
    let (ref_pose, inc_pose, ref_ext, inc_ext, ref_axes, inc_axes) = if ref_is_a {
        (pose_a, pose_b, ext_a, ext_b, axes_a, axes_b)
    } else {
        (pose_b, pose_a, ext_b, ext_a, axes_b, axes_a)
    };

    let mut ref_face_normal = if ref_is_a { -best_axis } else { best_axis };
    let ref_face_axis_idx = if ref_is_a {
        best_axis_index
    } else {
        best_axis_index - 3
    };
    let mut ref_axis = ref_axes[ref_face_axis_idx];
    if ref_axis.dot(ref_face_normal) < 0.0 {
        ref_axis = -ref_axis;
    }
    ref_face_normal = ref_axis;

    let mut inc_face_axis_idx = 0usize;
    let mut min_dot = 1e30_f32;
    for (i, &ax) in inc_axes.iter().enumerate() {
        let d1 = ax.dot(ref_face_normal);
        let d2 = (-ax).dot(ref_face_normal);
        if d1 < min_dot {
            min_dot = d1;
            inc_face_axis_idx = i;
        }
        if d2 < min_dot {
            min_dot = d2;
            inc_face_axis_idx = i;
        }
    }
    let mut inc_face_normal = inc_axes[inc_face_axis_idx];
    if inc_face_normal.dot(ref_face_normal) > 0.0 {
        inc_face_normal = -inc_face_normal;
    }

    let (inc_u_axis, inc_v_axis, inc_half_u, inc_half_v) =
        get_box_face_tangents(inc_face_axis_idx, inc_axes, inc_ext);
    let inc_u = inc_u_axis * inc_half_u;
    let inc_v = inc_v_axis * inc_half_v;
    let inc_dist = inc_ext[inc_face_axis_idx];
    let inc_face_center = inc_pose.position + inc_face_normal * inc_dist;

    let mut poly1 = [ClipVertex { point: Vec3::ZERO }; 8];
    let mut poly2 = [ClipVertex { point: Vec3::ZERO }; 8];
    poly1[0].point = inc_face_center + inc_u + inc_v;
    poly1[1].point = inc_face_center - inc_u + inc_v;
    poly1[2].point = inc_face_center - inc_u - inc_v;
    poly1[3].point = inc_face_center + inc_u - inc_v;
    let mut poly_count = 4usize;

    let (ref_u, ref_v, ref_half_u, ref_half_v) =
        get_box_face_tangents(ref_face_axis_idx, ref_axes, ref_ext);

    let side_planes = [
        (ref_pose.position + ref_u * ref_half_u, ref_u),
        (ref_pose.position - ref_u * ref_half_u, -ref_u),
        (ref_pose.position + ref_v * ref_half_v, ref_v),
        (ref_pose.position - ref_v * ref_half_v, -ref_v),
    ];

    for &(origin, normal) in &side_planes {
        poly_count = clip_polygon_with_plane(&poly1[..poly_count], origin, normal, &mut poly2);
        poly1[..poly_count].copy_from_slice(&poly2[..poly_count]);
    }

    let ref_dist = ref_ext[ref_face_axis_idx];
    let ref_face_center = ref_pose.position + ref_face_normal * ref_dist;

    let mut candidates = [BoxCandidate {
        point: Vec3::ZERO,
        depth: 0.0,
        u: 0.0,
        v: 0.0,
    }; 8];
    let mut cand_count = 0usize;
    for vert in &poly1[..poly_count] {
        let depth = (ref_face_center - vert.point).dot(ref_face_normal);
        if depth >= -0.005 {
            let delta = vert.point - ref_face_center;
            candidates[cand_count] = BoxCandidate {
                point: vert.point,
                depth: depth.max(0.0),
                u: delta.dot(ref_u),
                v: delta.dot(ref_v),
            };
            cand_count += 1;
        }
    }

    select_quadrant_contacts(&candidates[..cand_count], pose_a, pose_b, out_manifold);
}

// ==================== Raycasts ====================

fn raycast_sphere(radius: f32, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    let m = ray.origin - pose.position;
    let b = m.dot(ray.direction);
    let c = m.dot(m) - radius * radius;
    if c > 0.0 && b > 0.0 {
        return None;
    }
    let discr = b * b - c;
    if discr < 0.0 {
        return None;
    }
    let t = (-b - discr.sqrt()).max(0.0);
    if t > ray.max_distance {
        return None;
    }
    let pos = ray.origin + ray.direction * t;
    let norm = try_normalize_vec3(pos - pose.position).unwrap_or(Vec3::Y);
    Some(RaycastHit {
        position: pos,
        normal: norm,
        distance: t,
        body: None,
    })
}

fn raycast_box(half_extents: Vec3, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    let p = pose.inverse_transform_point(ray.origin);
    let d = pose.orientation.conjugate() * ray.direction;
    let mut tmin = 0.0_f32;
    let mut tmax = ray.max_distance;
    let mut normal = Vec3::ZERO;

    for i in 0..3 {
        let di = if d[i].abs() > 1e-6 {
            d[i]
        } else if d[i] < 0.0 {
            -1e-6
        } else {
            1e-6
        };
        let inv_d = 1.0 / di;
        let mut t0 = (-half_extents[i] - p[i]) * inv_d;
        let mut t1 = (half_extents[i] - p[i]) * inv_d;
        let mut sign_normal = Vec3::ZERO;
        sign_normal[i] = -1.0;
        if inv_d < 0.0 {
            core::mem::swap(&mut t0, &mut t1);
            sign_normal[i] = 1.0;
        }
        if t0 > tmin {
            tmin = t0;
            normal = sign_normal;
        }
        tmax = tmax.min(t1);
        if tmax < tmin {
            return None;
        }
    }
    if tmin > ray.max_distance {
        return None;
    }
    Some(RaycastHit {
        position: ray.origin + ray.direction * tmin,
        normal: try_normalize_vec3(pose.orientation * normal).unwrap_or(Vec3::Y),
        distance: tmin,
        body: None,
    })
}

fn raycast_capsule(radius: f32, height: f32, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    let p = pose.inverse_transform_point(ray.origin);
    let d = pose.orientation.conjugate() * ray.direction;
    let half_h = height * 0.5;
    let mut closest_t = ray.max_distance + 1.0;
    let mut local_norm = Vec3::Y;
    let mut hit_any = false;

    let a = d.x * d.x + d.z * d.z;
    let b = p.x * d.x + p.z * d.z;
    let c = p.x * p.x + p.z * p.z - radius * radius;
    if a > 1e-7 {
        let discr = b * b - a * c;
        if discr >= 0.0 {
            let sqrt_d = discr.sqrt();
            for t_cand in [(-b - sqrt_d) / a, (-b + sqrt_d) / a] {
                if t_cand > 0.0 && t_cand <= ray.max_distance {
                    let y_at_hit = p.y + d.y * t_cand;
                    if y_at_hit >= -half_h && y_at_hit <= half_h && t_cand < closest_t {
                        closest_t = t_cand;
                        local_norm = try_normalize_vec3(Vec3::new(
                            p.x + d.x * t_cand,
                            0.0,
                            p.z + d.z * t_cand,
                        ))
                        .unwrap_or(Vec3::X);
                        hit_any = true;
                    }
                }
            }
        }
    }

    for cap_y in [half_h, -half_h] {
        let center = Vec3::new(0.0, cap_y, 0.0);
        let m = p - center;
        let b_s = m.dot(d);
        let c_s = m.dot(m) - radius * radius;
        let discr_s = b_s * b_s - c_s;
        if discr_s >= 0.0 {
            let t_s = -b_s - discr_s.sqrt();
            if t_s > 0.0 && t_s <= ray.max_distance {
                let hit_p = p + d * t_s;
                if ((cap_y > 0.0 && hit_p.y >= half_h) || (cap_y < 0.0 && hit_p.y <= -half_h))
                    && t_s < closest_t
                {
                    closest_t = t_s;
                    local_norm = try_normalize_vec3(hit_p - center).unwrap_or(Vec3::Y);
                    hit_any = true;
                }
            }
        }
    }

    if hit_any && closest_t <= ray.max_distance {
        Some(RaycastHit {
            position: ray.origin + ray.direction * closest_t,
            normal: try_normalize_vec3(pose.orientation * local_norm).unwrap_or(Vec3::Y),
            distance: closest_t,
            body: None,
        })
    } else {
        None
    }
}

fn raycast_cylinder(radius: f32, half_h: f32, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    let p = pose.inverse_transform_point(ray.origin);
    let d = pose.orientation.conjugate() * ray.direction;
    let mut closest_t = ray.max_distance + 1.0;
    let mut local_norm = Vec3::Y;
    let mut hit_any = false;

    let a = d.x * d.x + d.z * d.z;
    let b = p.x * d.x + p.z * d.z;
    let c = p.x * p.x + p.z * p.z - radius * radius;
    if a > 1e-7 {
        let discr = b * b - a * c;
        if discr >= 0.0 {
            let sqrt_d = discr.sqrt();
            for t_cand in [(-b - sqrt_d) / a, (-b + sqrt_d) / a] {
                if t_cand > 0.0 && t_cand <= ray.max_distance {
                    let y_at_hit = p.y + d.y * t_cand;
                    if y_at_hit >= -half_h && y_at_hit <= half_h && t_cand < closest_t {
                        closest_t = t_cand;
                        local_norm = try_normalize_vec3(Vec3::new(
                            p.x + d.x * t_cand,
                            0.0,
                            p.z + d.z * t_cand,
                        ))
                        .unwrap_or(Vec3::X);
                        hit_any = true;
                    }
                }
            }
        }
    }

    if d.y.abs() > 1e-7 {
        for cap_y in [half_h, -half_h] {
            let t_cap = (cap_y - p.y) / d.y;
            if t_cap > 0.0 && t_cap <= ray.max_distance && t_cap < closest_t {
                let x_hit = p.x + d.x * t_cap;
                let z_hit = p.z + d.z * t_cap;
                if x_hit * x_hit + z_hit * z_hit <= radius * radius {
                    closest_t = t_cap;
                    local_norm = Vec3::new(0.0, if cap_y > 0.0 { 1.0 } else { -1.0 }, 0.0);
                    hit_any = true;
                }
            }
        }
    }

    if hit_any && closest_t <= ray.max_distance {
        Some(RaycastHit {
            position: ray.origin + ray.direction * closest_t,
            normal: try_normalize_vec3(pose.orientation * local_norm).unwrap_or(Vec3::Y),
            distance: closest_t,
            body: None,
        })
    } else {
        None
    }
}

fn raycast_cone(radius: f32, height: f32, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    if radius <= 0.0 || height <= 0.0 {
        return None;
    }
    let p = pose.inverse_transform_point(ray.origin);
    let d = pose.orientation.conjugate() * ray.direction;
    let y_base = Shape::cone_base_y(height);
    let y_apex = Shape::cone_apex_y(height);
    let k = radius / height;
    let k2 = k * k;

    let mut closest_t = ray.max_distance + 1.0;
    let mut local_norm = Vec3::Y;
    let mut hit_any = false;

    if d.y.abs() > 1e-7 {
        let t_base = (y_base - p.y) / d.y;
        if t_base > 0.0 && t_base <= ray.max_distance && t_base < closest_t {
            let x_hit = p.x + d.x * t_base;
            let z_hit = p.z + d.z * t_base;
            if x_hit * x_hit + z_hit * z_hit <= radius * radius {
                closest_t = t_base;
                local_norm = Vec3::NEG_Y;
                hit_any = true;
            }
        }
    }

    let delta_y = y_apex - p.y;
    let a = (d.x * d.x + d.z * d.z) - k2 * (d.y * d.y);
    let b = (p.x * d.x + p.z * d.z) + k2 * delta_y * d.y;
    let c = (p.x * p.x + p.z * p.z) - k2 * (delta_y * delta_y);

    let mut check_t = |t_cand: f32| {
        if t_cand > 0.0 && t_cand <= ray.max_distance && t_cand < closest_t {
            let y_hit = p.y + d.y * t_cand;
            if y_hit >= y_base && y_hit <= y_apex {
                closest_t = t_cand;
                let x_hit = p.x + d.x * t_cand;
                let z_hit = p.z + d.z * t_cand;
                let r_xz = (x_hit * x_hit + z_hit * z_hit).sqrt();
                local_norm = if r_xz > 1e-6 {
                    try_normalize_vec3(Vec3::new(x_hit, k * r_xz, z_hit)).unwrap_or(Vec3::Y)
                } else {
                    Vec3::Y
                };
                hit_any = true;
            }
        }
    };

    if a.abs() > 1e-7 {
        let discr = b * b - a * c;
        if discr >= 0.0 {
            let sqrt_d = discr.sqrt();
            check_t((-b - sqrt_d) / a);
            check_t((-b + sqrt_d) / a);
        }
    } else if b.abs() > 1e-7 {
        check_t(-c / (2.0 * b));
    }

    if hit_any && closest_t <= ray.max_distance {
        Some(RaycastHit {
            position: ray.origin + ray.direction * closest_t,
            normal: try_normalize_vec3(pose.orientation * local_norm).unwrap_or(Vec3::Y),
            distance: closest_t,
            body: None,
        })
    } else {
        None
    }
}

fn raycast_triangle_local(tri: &Triangle, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<(f32, Vec3)> {
    let edge1 = tri.v1 - tri.v0;
    let edge2 = tri.v2 - tri.v0;
    let h = dir.cross(edge2);
    let a = edge1.dot(h);
    if a.abs() < 1e-7 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - tri.v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(edge1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * edge2.dot(q);
    if t > 1e-4 && t <= max_dist {
        let mut n = try_normalize_vec3(edge1.cross(edge2)).unwrap_or(Vec3::Y);
        if n.dot(dir) > 0.0 {
            n = -n;
        }
        Some((t, n))
    } else {
        None
    }
}

fn raycast_triangle(tri: &Triangle, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    let world_tri = Triangle::new(
        pose.transform_point(tri.v0),
        pose.transform_point(tri.v1),
        pose.transform_point(tri.v2),
    );
    let (t, n) = raycast_triangle_local(&world_tri, ray.origin, ray.direction, ray.max_distance)?;
    Some(RaycastHit {
        position: ray.origin + ray.direction * t,
        normal: n,
        distance: t,
        body: None,
    })
}

fn raycast_convex_hull(hull: &Shape, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
    // Sphere{0} conservative ray-march using GJK distance.
    let probe = Shape::Sphere { radius: 0.0 };
    let hull_aabb = hull.compute_local_aabb().transform_by_pose(pose);
    let t_start = hull_aabb.test_ray(ray)?.max(0.0);
    let mut t = t_start;
    let mut last_norm = -ray.direction;

    for _ in 0..32 {
        let p = ray.origin + ray.direction * t;
        let (dist, _, pt_hull) =
            NarrowPhase::gjk_distance(&probe, &Pose::from_position(p), hull, pose);
        if dist > 1e-5 {
            if let Some(n) = try_normalize_vec3(p - pt_hull) {
                last_norm = n;
            }
        }
        if dist <= 1e-3 {
            return Some(RaycastHit {
                position: p,
                normal: last_norm,
                distance: t,
                body: None,
            });
        }
        t += dist;
        if t > ray.max_distance {
            break;
        }
    }
    None
}

fn raycast_static_mesh(
    mesh: &crate::shape::StaticMeshData,
    pose: &Pose,
    ray: &Ray,
) -> Option<RaycastHit> {
    let local_origin = pose.inverse_transform_point(ray.origin);
    let local_dir = pose.orientation.conjugate() * ray.direction;
    let local_ray = Ray::try_new(local_origin, local_dir, ray.max_distance)?;
    let local_aabb = local_ray.compute_aabb();
    if !mesh.bounds().intersects(&local_aabb) {
        return None;
    }

    let mut closest_t = ray.max_distance;
    let mut best_norm = Vec3::Y;
    let mut hit_any = false;
    mesh.query_triangles(&local_aabb, |tri| {
        if let Some((t, n)) = raycast_triangle_local(tri, local_origin, local_dir, closest_t) {
            if t < closest_t {
                closest_t = t;
                best_norm = n;
                hit_any = true;
            }
        }
    });

    hit_any.then(|| RaycastHit {
        position: ray.origin + ray.direction * closest_t,
        normal: try_normalize_vec3(pose.orientation * best_norm).unwrap_or(Vec3::Y),
        distance: closest_t,
        body: None,
    })
}

fn raycast_heightfield(
    hf: &crate::shape::HeightfieldData,
    pose: &Pose,
    ray: &Ray,
) -> Option<RaycastHit> {
    let local_origin = pose.inverse_transform_point(ray.origin);
    let local_dir = pose.orientation.conjugate() * ray.direction;
    let local_ray = Ray::try_new(local_origin, local_dir, ray.max_distance)?;
    let local_aabb = local_ray.compute_aabb();
    if !hf.bounds().intersects(&local_aabb) {
        return None;
    }

    let mut closest_t = ray.max_distance;
    let mut best_norm = Vec3::Y;
    let mut hit_any = false;
    hf.query_triangles(&local_aabb, |tri| {
        if let Some((t, n)) = raycast_triangle_local(tri, local_origin, local_dir, closest_t) {
            if t < closest_t {
                closest_t = t;
                best_norm = n;
                hit_any = true;
            }
        }
    });

    hit_any.then(|| RaycastHit {
        position: ray.origin + ray.direction * closest_t,
        normal: try_normalize_vec3(pose.orientation * best_norm).unwrap_or(Vec3::Y),
        distance: closest_t,
        body: None,
    })
}

#[inline]
fn closest_point_on_segment(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-12 {
        return a;
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a + ab * t
}

fn closest_points_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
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

fn compute_polygon_normal(face: &SupportingFace) -> Option<Vec3> {
    if face.count < 3 {
        return None;
    }
    // Newell's method for robust polygon normal.
    let mut n = Vec3::ZERO;
    for i in 0..face.count {
        let cur = face.vertices[i];
        let next = face.vertices[(i + 1) % face.count];
        n.x += (cur.y - next.y) * (cur.z + next.z);
        n.y += (cur.z - next.z) * (cur.x + next.x);
        n.z += (cur.x - next.x) * (cur.y + next.y);
    }
    try_normalize_vec3(n)
}
