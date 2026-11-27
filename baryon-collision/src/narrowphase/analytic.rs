use super::clipping::clip_box_box_faces;
use super::{
    closest_point_on_segment, closest_points_segments, make_surface_contact, CollisionInfo,
    NarrowPhase,
};
use crate::manifold::ContactManifold;
use crate::shape::Shape;
use baryon_core::{try_normalize_vec3, Pose};
use glam::Vec3;

impl NarrowPhase {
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
            let w_b = pose_b.transform_point(closest_local);
            let contact_point = w_b - normal * (penetration * 0.5);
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
            let w_a = pose_a.position - normal * r_a;
            let contact_point = w_a + normal * (penetration * 0.5);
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
            let fid = (1u64 << 48) | ((best_axis_index as u64) << 16) | 1;
            out_manifold.add_contact(make_surface_contact(
                world_pos,
                best_axis,
                min_penetration,
                pose_a,
                pose_b,
                fid,
            ));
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
            let fid = (2u64 << 48) | ((best_axis_index.max(0) as u64) << 16);
            out_manifold.add_contact(make_surface_contact(
                world_pos,
                best_axis,
                min_penetration,
                pose_a,
                pose_b,
                fid,
            ));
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
            let w_b = pose_box.transform_point(local_box_pt);
            let contact_point = w_b - normal * (penetration * 0.5);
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
            let w_a = pose_box.transform_point(local_seg_pt) - normal * cap_radius;
            let contact_point = w_a + normal * (penetration * 0.5);
            Some(CollisionInfo {
                has_collision: true,
                normal,
                penetration,
                contact_point,
            })
        }
    }
}
