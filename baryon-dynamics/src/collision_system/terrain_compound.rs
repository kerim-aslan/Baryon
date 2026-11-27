use super::PairContactSlot;
use crate::body::BodyRef;
use baryon_collision::{
    make_surface_contact, Aabb, ContactManifold, ContactPoint, NarrowPhase, Shape,
};
use baryon_core::{BodyPairKey, PhysicsConstants, Pose};
use glam::Vec3;
use std::collections::BTreeMap;

fn compute_tight_local_query_aabb(
    shape_conv: &Shape,
    pose_conv: &Pose,
    pose_target: &Pose,
    margin: f32,
) -> Aabb {
    let local_conv = shape_conv.compute_local_aabb();
    let inv_rot = pose_target.orientation.conjugate();
    let rel_pose = Pose::new(
        inv_rot * (pose_conv.position - pose_target.position),
        inv_rot * pose_conv.orientation,
    );
    local_conv
        .transform_by_pose(&rel_pose)
        .expanded(Vec3::splat(margin))
}

pub(super) fn process_mesh_collision(
    pair: BodyPairKey,
    body_a: BodyRef<'_>,
    body_b: BodyRef<'_>,
    is_mesh_b: bool,
    old_manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    slot: &mut PairContactSlot,
) {
    let (h_conv, h_mesh, body_conv, body_mesh) = if is_mesh_b {
        (pair.0, pair.1, body_a, body_b)
    } else {
        (pair.1, pair.0, body_b, body_a)
    };
    let Shape::StaticMesh(mesh) = &body_mesh.collider.shape else {
        return;
    };
    let query_aabb =
        compute_tight_local_query_aabb(&body_conv.collider.shape, body_conv.pose, body_mesh.pose, 0.05);
    let is_trigger = body_conv.collider.is_trigger || body_mesh.collider.is_trigger;

    mesh.query_triangles_with_edges(&query_aabb, |tri, active_edges| {
        let tri_shape = Shape::Triangle(*tri);
        let Some(simplex) = NarrowPhase::gjk(
            &body_conv.collider.shape,
            body_conv.pose,
            &tri_shape,
            body_mesh.pose,
        ) else {
            return;
        };
        let info = NarrowPhase::epa(
            &simplex,
            &body_conv.collider.shape,
            body_conv.pose,
            &tri_shape,
            body_mesh.pose,
        );
        if !info.has_collision {
            return;
        }

        if info.penetration > PhysicsConstants::LINEAR_SLOP * 5.0 {
            slot.mark_wake(h_conv, h_mesh);
        }

        let inserted = slot.manifold.is_none();
        let manifold = slot
            .manifold
            .get_or_insert_with(|| ContactManifold::new(h_conv, h_mesh));
        manifold.is_trigger_pair = is_trigger;

        // Voronoi-region + Active-Edge internal-edge normal filtering (eliminates ghost collisions).
        let raw_normal = -info.normal; // B -> A (mesh -> conv)
        let current_normal = NarrowPhase::filter_triangle_contact_normal(
            tri,
            body_mesh.pose,
            active_edges,
            info.contact_point,
            raw_normal,
        );

        let v0_w = body_mesh.pose.transform_point(tri.v0);
        let v1_w = body_mesh.pose.transform_point(tri.v1);
        let v2_w = body_mesh.pose.transform_point(tri.v2);
        let tri_cross = (v1_w - v0_w).cross(v2_w - v0_w);
        let tri_cross_len_sq = tri_cross.length_squared();

        if !inserted
            && manifold.contact_count > 0
            && manifold.normal.dot(current_normal)
                < PhysicsConstants::MANIFOLD_NORMAL_ALIGNMENT_THRESHOLD
        {
            manifold.contact_count = 0;
        }

        let mut contact_world_pt = info.contact_point;
        let mut contact_pen = info.penetration;
        if tri_cross_len_sq > 1e-12 {
            let pole = body_conv
                .collider
                .shape
                .support_point(body_conv.pose, -current_normal);
            let plane_pen = (v0_w - pole).dot(current_normal);
            if plane_pen > 0.0 && current_normal.dot(raw_normal) < 0.999 {
                contact_world_pt = pole + current_normal * (plane_pen * 0.5);
                contact_pen = plane_pen;
            }
        }

        if contact_pen > manifold.penetration || manifold.contact_count == 0 {
            manifold.normal = current_normal;
            manifold.penetration = contact_pen;
            manifold.compute_tangents();
        }

        NarrowPhase::build_clipped_manifold(
            &body_conv.collider.shape,
            body_conv.pose,
            &tri_shape,
            body_mesh.pose,
            current_normal,
            contact_world_pt,
            contact_pen,
            manifold,
        );
    });

    if let Some(manifold) = &mut slot.manifold {
        if let Some(old) = old_manifolds.get(&pair) {
            manifold.inherit_impulses(old, PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ);
        }
    }
}

pub(super) fn process_heightfield_collision(
    pair: BodyPairKey,
    body_a: BodyRef<'_>,
    body_b: BodyRef<'_>,
    is_hf_b: bool,
    old_manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    slot: &mut PairContactSlot,
) {
    let (h_conv, h_hf, body_conv, body_hf) = if is_hf_b {
        (pair.0, pair.1, body_a, body_b)
    } else {
        (pair.1, pair.0, body_b, body_a)
    };
    let Shape::Heightfield(hf) = &body_hf.collider.shape else {
        return;
    };
    let query_aabb =
        compute_tight_local_query_aabb(&body_conv.collider.shape, body_conv.pose, body_hf.pose, 0.05);
    let is_trigger = body_conv.collider.is_trigger || body_hf.collider.is_trigger;

    hf.query_triangles_with_edges(&query_aabb, |tri, active_edges| {
        let tri_shape = Shape::Triangle(*tri);
        let Some(simplex) = NarrowPhase::gjk(
            &body_conv.collider.shape,
            body_conv.pose,
            &tri_shape,
            body_hf.pose,
        ) else {
            return;
        };
        let info = NarrowPhase::epa(
            &simplex,
            &body_conv.collider.shape,
            body_conv.pose,
            &tri_shape,
            body_hf.pose,
        );
        if !info.has_collision {
            return;
        }

        if info.penetration > PhysicsConstants::LINEAR_SLOP * 5.0 {
            slot.mark_wake(h_conv, h_hf);
        }

        let inserted = slot.manifold.is_none();
        let manifold = slot
            .manifold
            .get_or_insert_with(|| ContactManifold::new(h_conv, h_hf));
        manifold.is_trigger_pair = is_trigger;

        let raw_normal = -info.normal;
        let current_normal = NarrowPhase::filter_triangle_contact_normal(
            tri,
            body_hf.pose,
            active_edges,
            info.contact_point,
            raw_normal,
        );

        let v0_w = body_hf.pose.transform_point(tri.v0);
        if !inserted
            && manifold.contact_count > 0
            && manifold.normal.dot(current_normal)
                < PhysicsConstants::MANIFOLD_NORMAL_ALIGNMENT_THRESHOLD
        {
            manifold.contact_count = 0;
        }

        let mut contact_world_pt = info.contact_point;
        let mut contact_pen = info.penetration;
        if current_normal.dot(raw_normal) < 0.999 {
            let pole = body_conv
                .collider
                .shape
                .support_point(body_conv.pose, -current_normal);
            let plane_pen = (v0_w - pole).dot(current_normal);
            if plane_pen > 0.0 {
                contact_world_pt = pole + current_normal * (plane_pen * 0.5);
                contact_pen = plane_pen;
            }
        }

        if contact_pen > manifold.penetration || manifold.contact_count == 0 {
            manifold.normal = current_normal;
            manifold.penetration = contact_pen;
            manifold.compute_tangents();
        }

        NarrowPhase::build_clipped_manifold(
            &body_conv.collider.shape,
            body_conv.pose,
            &tri_shape,
            body_hf.pose,
            current_normal,
            contact_world_pt,
            contact_pen,
            manifold,
        );
    });

    if let Some(manifold) = &mut slot.manifold {
        if let Some(old) = old_manifolds.get(&pair) {
            manifold.inherit_impulses(old, PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ);
        }
    }
}

fn flatten_compound<'a>(shape: &'a Shape, pose: Pose, out: &mut Vec<(&'a Shape, Pose)>) {
    if let Shape::Compound(children) = shape {
        for c in children {
            flatten_compound(&c.shape, pose.compose(&c.local_pose), out);
        }
    } else {
        out.push((shape, pose));
    }
}

pub(super) fn process_compound_collision(
    pair: BodyPairKey,
    body_a: BodyRef<'_>,
    body_b: BodyRef<'_>,
    old_manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    slot: &mut PairContactSlot,
) {
    let mut sub_a: Vec<(&Shape, Pose)> = Vec::new();
    flatten_compound(&body_a.collider.shape, *body_a.pose, &mut sub_a);

    let mut sub_b: Vec<(&Shape, Pose)> = Vec::new();
    flatten_compound(&body_b.collider.shape, *body_b.pose, &mut sub_b);

    if sub_a.is_empty() || sub_b.is_empty() {
        return;
    }

    let mut accumulated: Vec<ContactPoint> = Vec::new();
    let mut best_normal = Vec3::ZERO;
    let mut max_pen = 0.0_f32;
    let mut has_any = false;

    for (idx_a, &(sa, ref pa)) in sub_a.iter().enumerate() {
        let aabb_a = sa.compute_local_aabb().transform_by_pose(pa);
        for (idx_b, &(sb, ref pb)) in sub_b.iter().enumerate() {
            let aabb_b = sb.compute_local_aabb().transform_by_pose(pb);
            if !aabb_a.intersects(&aabb_b) {
                continue;
            }
            let sub_fid_base = ((idx_a as u64 + 1) << 40) | ((idx_b as u64 + 1) << 24);
            match (sa, sb) {
                (
                    Shape::Box { half_extents: ea },
                    Shape::Box { half_extents: eb },
                ) => {
                    let mut m = ContactManifold::new(pair.0, pair.1);
                    if NarrowPhase::test_box_box(*ea, pa, *eb, pb, &mut m) {
                        has_any = true;
                        if m.penetration > max_pen {
                            max_pen = m.penetration;
                            best_normal = m.normal;
                        }
                        for cp in &m.contacts[..m.contact_count] {
                            accumulated.push(make_surface_contact(
                                cp.world_position,
                                m.normal,
                                cp.penetration,
                                body_a.pose,
                                body_b.pose,
                                sub_fid_base | (cp.feature_id & 0xFF_FFFF),
                            ));
                        }
                    }
                }
                (Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) => {
                    if let Some(info) = NarrowPhase::test_sphere_sphere(*ra, pa, *rb, pb) {
                        has_any = true;
                        if info.penetration > max_pen {
                            max_pen = info.penetration;
                            best_normal = info.normal;
                        }
                        accumulated.push(make_surface_contact(
                            info.contact_point,
                            info.normal,
                            info.penetration,
                            body_a.pose,
                            body_b.pose,
                            sub_fid_base | 1,
                        ));
                    }
                }
                (Shape::Sphere { radius }, Shape::Box { half_extents }) => {
                    if let Some(info) = NarrowPhase::test_sphere_box(*radius, pa, *half_extents, pb)
                    {
                        has_any = true;
                        if info.penetration > max_pen {
                            max_pen = info.penetration;
                            best_normal = info.normal;
                        }
                        accumulated.push(make_surface_contact(
                            info.contact_point,
                            info.normal,
                            info.penetration,
                            body_a.pose,
                            body_b.pose,
                            sub_fid_base | 1,
                        ));
                    }
                }
                (Shape::Box { half_extents }, Shape::Sphere { radius }) => {
                    if let Some(info) = NarrowPhase::test_sphere_box(*radius, pb, *half_extents, pa)
                    {
                        has_any = true;
                        let n = -info.normal;
                        if info.penetration > max_pen {
                            max_pen = info.penetration;
                            best_normal = n;
                        }
                        accumulated.push(make_surface_contact(
                            info.contact_point,
                            n,
                            info.penetration,
                            body_a.pose,
                            body_b.pose,
                            sub_fid_base | 1,
                        ));
                    }
                }
                _ => {
                    if let Some(simplex) = NarrowPhase::gjk(sa, pa, sb, pb) {
                        let info = NarrowPhase::epa(&simplex, sa, pa, sb, pb);
                        if info.has_collision {
                            has_any = true;
                            let n = -info.normal;
                            if info.penetration > max_pen {
                                max_pen = info.penetration;
                                best_normal = n;
                            }
                            let mut sub_m = ContactManifold::new(pair.0, pair.1);
                            sub_m.normal = n;
                            NarrowPhase::build_clipped_manifold(
                                sa,
                                pa,
                                sb,
                                pb,
                                n,
                                info.contact_point,
                                info.penetration,
                                &mut sub_m,
                            );
                            for cp in &sub_m.contacts[..sub_m.contact_count] {
                                accumulated.push(make_surface_contact(
                                    cp.world_position,
                                    n,
                                    cp.penetration,
                                    body_a.pose,
                                    body_b.pose,
                                    sub_fid_base | (cp.feature_id & 0xFF_FFFF),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    if has_any && !accumulated.is_empty() {
        if max_pen > PhysicsConstants::LINEAR_SLOP * 5.0 {
            slot.mark_wake(pair.0, pair.1);
        }
        let mut manifold = ContactManifold::new(pair.0, pair.1);
        manifold.is_trigger_pair = body_a.collider.is_trigger || body_b.collider.is_trigger;
        manifold.normal = best_normal;
        manifold.penetration = max_pen;
        manifold.compute_tangents();
        manifold.reduce_contacts(&accumulated);
        if let Some(old) = old_manifolds.get(&pair) {
            manifold.inherit_impulses(old, PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ);
        }
        slot.manifold = Some(manifold);
    }
}
