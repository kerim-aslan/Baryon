use super::{
    closest_point_on_segment, closest_points_segments, make_surface_contact, NarrowPhase,
};
use crate::manifold::{ContactManifold, ContactPoint};
use crate::shape::{
    Shape, SupportingFace, Triangle, ACTIVE_EDGE_01, ACTIVE_EDGE_12, ACTIVE_EDGE_20,
    MAX_SUPPORTING_FACE_VERTS,
};
use baryon_core::{try_normalize_vec3, Pose};
use glam::Vec3;

impl NarrowPhase {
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
            out_manifold.add_contact(make_surface_contact(
                fallback_point,
                normal,
                fallback_penetration,
                pose_a,
                pose_b,
                fid,
            ));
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
                            out_manifold.add_contact(make_surface_contact(
                                wp,
                                normal,
                                pen,
                                pose_a,
                                pose_b,
                                base_fid | (idx as u64 + 1),
                            ));
                        }
                        return;
                    }
                }
            }

            let (pa, pb) = closest_points_segments(a0, a1, b0, b1);
            let pen = (pb - pa).dot(normal).max(fallback_penetration);
            let wp = (pa + pb) * 0.5;
            let fid = ((face_a.face_id as u64) << 32) | ((face_b.face_id as u64) << 16) | 1;
            out_manifold.add_contact(make_surface_contact(
                wp,
                normal,
                pen,
                pose_a,
                pose_b,
                fid,
            ));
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
                // Project onto midpoint between incident vertex and reference plane along ref_n.
                let wp = v + ref_n * (clamped_pen * 0.5);
                candidates.push(make_surface_contact(
                    wp,
                    normal,
                    clamped_pen,
                    pose_a,
                    pose_b,
                    base_fid | (clipped_ids[i] as u64),
                ));
            }
        }

        if candidates.is_empty() {
            out_manifold.add_contact(make_surface_contact(
                fallback_point,
                normal,
                fallback_penetration,
                pose_a,
                pose_b,
                base_fid,
            ));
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
    feature_id: u64,
}

fn select_quadrant_contacts(
    candidates: &[BoxCandidate],
    pose_a: &Pose,
    pose_b: &Pose,
    normal_b_to_a: Vec3,
    out_manifold: &mut ContactManifold,
) {
    if candidates.len() <= 4 {
        for cand in candidates {
            out_manifold.add_contact(make_surface_contact(
                cand.point,
                normal_b_to_a,
                cand.depth,
                pose_a,
                pose_b,
                cand.feature_id,
            ));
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
        out_manifold.add_contact(make_surface_contact(
            cand.point,
            normal_b_to_a,
            cand.depth,
            pose_a,
            pose_b,
            cand.feature_id,
        ));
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
pub(super) fn clip_box_box_faces(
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
        feature_id: 0,
    }; 8];
    let mut cand_count = 0usize;
    let base_fid = ((best_axis_index as u64) << 32) | ((inc_face_axis_idx as u64) << 16);
    for (idx, vert) in poly1[..poly_count].iter().enumerate() {
        let depth = (ref_face_center - vert.point).dot(ref_face_normal);
        if depth >= -0.005 {
            let clamped_depth = depth.max(0.0);
            let world_mid = vert.point + ref_face_normal * (clamped_depth * 0.5);
            let delta = vert.point - ref_face_center;
            candidates[cand_count] = BoxCandidate {
                point: world_mid,
                depth: clamped_depth,
                u: delta.dot(ref_u),
                v: delta.dot(ref_v),
                feature_id: base_fid | ((idx as u64) + 1),
            };
            cand_count += 1;
        }
    }

    select_quadrant_contacts(
        &candidates[..cand_count],
        pose_a,
        pose_b,
        best_axis,
        out_manifold,
    );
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
