use crate::body::BodyRecord;
use baryon_collision::{
    Aabb, CollisionEvent, ContactManifold, ContactPoint, DynamicBvh, NarrowPhase, Shape,
};
use baryon_core::{BodyHandle, BodyPairKey, BodyType, PhysicsConstants, Pose};
use glam::Vec3;
use rayon::prelude::*;
use slotmap::SlotMap;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct PairContactSlot {
    pub key: BodyPairKey,
    pub manifold: Option<ContactManifold>,
    pub wake_a: Option<BodyHandle>,
    pub wake_b: Option<BodyHandle>,
}

impl PairContactSlot {
    fn new(key: BodyPairKey) -> Self {
        Self {
            key,
            manifold: None,
            wake_a: None,
            wake_b: None,
        }
    }

    fn mark_wake(&mut self, a: BodyHandle, b: BodyHandle) {
        self.wake_a = Some(a);
        self.wake_b = Some(b);
    }
}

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

pub fn sync_dirty_entities(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    ordered_handles: &[BodyHandle],
    bvh: &mut DynamicBvh<BodyHandle>,
) {
    let mut to_wake: Vec<BodyHandle> = Vec::new();
    for &h in ordered_handles {
        let Some(body) = bodies.get(h) else {
            continue;
        };
        if !body.collider.aabb_dirty {
            continue;
        }
        if let Some(node_idx) = body.collider.tree_node {
            if let Some(old_aabb) = bvh.node_aabb(node_idx) {
                let query = old_aabb.expanded(Vec3::splat(0.05));
                bvh.query_aabb(&query, |other| {
                    if other != h {
                        to_wake.push(other);
                    }
                });
            }
        }
    }
    for wh in to_wake {
        if let Some(b) = bodies.get_mut(wh) {
            b.wake();
        }
    }

    for &h in ordered_handles {
        let Some(body) = bodies.get_mut(h) else {
            continue;
        };
        if !body.collider.aabb_dirty {
            continue;
        }
        body.collider.aabb_dirty = false;
        let world_aabb = body.collider.world_aabb(&body.pose);
        if let Some(node_idx) = body.collider.tree_node {
            body.collider.tree_node = Some(bvh.update_leaf(node_idx, &world_aabb));
        } else {
            body.collider.tree_node = Some(bvh.insert_leaf(h, &world_aabb));
        }
    }
}

pub fn update_broadphase(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    ordered_handles: &[BodyHandle],
    bvh: &mut DynamicBvh<BodyHandle>,
    velocity_expansion: f32,
) -> Vec<BodyPairKey> {
    let mut active_moving: Vec<BodyHandle> = Vec::new();
    for &h in ordered_handles {
        let Some(body) = bodies.get_mut(h) else {
            continue;
        };
        if body.state.body_type == BodyType::Static || body.state.is_sleeping {
            continue;
        }
        let mut world_aabb = body.collider.world_aabb(&body.pose);
        let disp = body.motion.linear_velocity * velocity_expansion;
        if disp.x > 0.0 {
            world_aabb.max.x += disp.x;
        } else {
            world_aabb.min.x += disp.x;
        }
        if disp.y > 0.0 {
            world_aabb.max.y += disp.y;
        } else {
            world_aabb.min.y += disp.y;
        }
        if disp.z > 0.0 {
            world_aabb.max.z += disp.z;
        } else {
            world_aabb.min.z += disp.z;
        }
        if let Some(node_idx) = body.collider.tree_node {
            body.collider.tree_node = Some(bvh.update_leaf(node_idx, &world_aabb));
        } else {
            body.collider.tree_node = Some(bvh.insert_leaf(h, &world_aabb));
        }
        active_moving.push(h);
    }

    let mut pairs: Vec<BodyPairKey> = Vec::with_capacity(active_moving.len() * 4);
    for &h in &active_moving {
        let Some(body_a) = bodies.get(h) else {
            continue;
        };
        let Some(node_idx) = body_a.collider.tree_node else {
            continue;
        };
        let Some(query_aabb) = bvh.node_aabb(node_idx) else {
            continue;
        };
        bvh.query_aabb(&query_aabb, |other| {
            if other == h {
                return;
            }
            let Some(body_b) = bodies.get(other) else {
                return;
            };
            if body_a.state.body_type == BodyType::Static
                && body_b.state.body_type == BodyType::Static
            {
                return;
            }
            if !body_a.collider.filter.collides_with(body_b.collider.filter) {
                return;
            }
            pairs.push(BodyPairKey::new(h, other));
        });
    }

    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

#[allow(clippy::too_many_arguments)]
pub fn step_collision_detection(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    pairs: &[BodyPairKey],
    old_manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    delta_time: f32,
    enable_speculative: bool,
    max_speculative_distance: f32,
    thread_count: usize,
) -> (BTreeMap<BodyPairKey, ContactManifold>, Vec<CollisionEvent>) {
    let slots: Vec<PairContactSlot> = if thread_count > 1 && pairs.len() >= 64 {
        pairs
            .par_iter()
            .map(|&pair| {
                process_single_pair(
                    pair,
                    bodies,
                    old_manifolds,
                    delta_time,
                    enable_speculative,
                    max_speculative_distance,
                )
            })
            .collect()
    } else {
        pairs
            .iter()
            .map(|&pair| {
                process_single_pair(
                    pair,
                    bodies,
                    old_manifolds,
                    delta_time,
                    enable_speculative,
                    max_speculative_distance,
                )
            })
            .collect()
    };

    let mut new_manifolds: BTreeMap<BodyPairKey, ContactManifold> = BTreeMap::new();
    for slot in slots {
        if let Some(wa) = slot.wake_a {
            if let Some(b) = bodies.get_mut(wa) {
                b.wake();
            }
        }
        if let Some(wb) = slot.wake_b {
            if let Some(b) = bodies.get_mut(wb) {
                b.wake();
            }
        }
        if let Some(manifold) = slot.manifold {
            new_manifolds.insert(slot.key, manifold);
        }
    }

    // Preserve persistent manifolds for sleeping/static pairs skipped by broadphase:
    // avoids bogus CollisionExit/TriggerExit events on sleep and retains warm-start impulses.
    for (key, old_m) in old_manifolds {
        if new_manifolds.contains_key(key) {
            continue;
        }
        let (Some(ba), Some(bb)) = (bodies.get(old_m.body_a), bodies.get(old_m.body_b)) else {
            continue;
        };
        let a_inactive = ba.state.body_type == BodyType::Static || ba.state.is_sleeping;
        let b_inactive = bb.state.body_type == BodyType::Static || bb.state.is_sleeping;
        if a_inactive && b_inactive {
            new_manifolds.insert(*key, old_m.clone());
        }
    }

    let mut events = Vec::new();
    for (key, manifold) in &new_manifolds {
        if !old_manifolds.contains_key(key) {
            if manifold.is_trigger_pair {
                events.push(CollisionEvent::TriggerEnter {
                    body_a: manifold.body_a,
                    body_b: manifold.body_b,
                });
            } else {
                events.push(CollisionEvent::CollisionEnter {
                    body_a: manifold.body_a,
                    body_b: manifold.body_b,
                    manifold: Box::new(manifold.clone()),
                });
            }
        }
    }
    for (key, old_m) in old_manifolds {
        if !new_manifolds.contains_key(key) {
            if old_m.is_trigger_pair {
                events.push(CollisionEvent::TriggerExit {
                    body_a: old_m.body_a,
                    body_b: old_m.body_b,
                });
            } else {
                events.push(CollisionEvent::CollisionExit {
                    body_a: old_m.body_a,
                    body_b: old_m.body_b,
                });
            }
        }
    }

    (new_manifolds, events)
}

fn process_single_pair(
    pair: BodyPairKey,
    bodies: &SlotMap<BodyHandle, BodyRecord>,
    old_manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    delta_time: f32,
    enable_speculative: bool,
    max_speculative_distance: f32,
) -> PairContactSlot {
    let mut slot = PairContactSlot::new(pair);
    let (Some(body_a), Some(body_b)) = (bodies.get(pair.0), bodies.get(pair.1)) else {
        return slot;
    };
    if body_a.state.body_type == BodyType::Static && body_b.state.body_type == BodyType::Static {
        return slot;
    }
    if !body_a.collider.filter.collides_with(body_b.collider.filter) {
        return slot;
    }

    let is_mesh_a = matches!(body_a.collider.shape, Shape::StaticMesh(_));
    let is_mesh_b = matches!(body_b.collider.shape, Shape::StaticMesh(_));
    let is_hf_a = matches!(body_a.collider.shape, Shape::Heightfield(_));
    let is_hf_b = matches!(body_b.collider.shape, Shape::Heightfield(_));

    if (is_mesh_a || is_hf_a) && (is_mesh_b || is_hf_b) {
        return slot;
    }

    let is_comp_a = matches!(body_a.collider.shape, Shape::Compound(_));
    let is_comp_b = matches!(body_b.collider.shape, Shape::Compound(_));

    if is_comp_a || is_comp_b {
        process_compound_collision(pair, body_a, body_b, old_manifolds, &mut slot);
    } else if is_mesh_a || is_mesh_b {
        process_mesh_collision(pair, body_a, body_b, is_mesh_b, old_manifolds, &mut slot);
    } else if is_hf_a || is_hf_b {
        process_heightfield_collision(pair, body_a, body_b, is_hf_b, old_manifolds, &mut slot);
    } else if matches!(
        (&body_a.collider.shape, &body_b.collider.shape),
        (Shape::Box { .. }, Shape::Box { .. })
    ) {
        process_box_box_collision(pair, body_a, body_b, old_manifolds, &mut slot);
    } else {
        process_convex_collision(pair, body_a, body_b, old_manifolds, &mut slot);
    }

    if slot.manifold.is_none()
        && (enable_speculative
            || body_a.state.use_speculative_contacts
            || body_b.state.use_speculative_contacts)
    {
        try_generate_speculative_contact(
            pair,
            body_a,
            body_b,
            delta_time,
            max_speculative_distance,
            &mut slot,
        );
    }

    slot
}

fn process_box_box_collision(
    pair: BodyPairKey,
    body_a: &BodyRecord,
    body_b: &BodyRecord,
    old_manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    slot: &mut PairContactSlot,
) {
    let (Shape::Box { half_extents: ext_a }, Shape::Box { half_extents: ext_b }) =
        (&body_a.collider.shape, &body_b.collider.shape)
    else {
        return;
    };
    let is_trigger = body_a.collider.is_trigger || body_b.collider.is_trigger;
    let mut manifold = ContactManifold::new(pair.0, pair.1);
    if NarrowPhase::test_box_box(*ext_a, &body_a.pose, *ext_b, &body_b.pose, &mut manifold) {
        if manifold.penetration > PhysicsConstants::LINEAR_SLOP * 5.0 {
            slot.mark_wake(pair.0, pair.1);
        }
        if let Some(old) = old_manifolds.get(&pair) {
            manifold.inherit_impulses(old, PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ);
        }
        manifold.is_trigger_pair = is_trigger;
        manifold.compute_tangents();
        slot.manifold = Some(manifold);
    } else if let Some(old) = old_manifolds.get(&pair) {
        if old.contact_count > 0 {
            let mut min_sep = PhysicsConstants::INFINITY;
            let mut max_tan_sq = 0.0_f32;
            for old_cp in &old.contacts[..old.contact_count] {
                let r_a = body_a.pose.orientation * old_cp.local_point_a;
                let r_b = body_b.pose.orientation * old_cp.local_point_b;
                let diff = (body_a.pose.position + r_a) - (body_b.pose.position + r_b);
                let sep = diff.dot(old.normal);
                let tan = diff - old.normal * sep;
                min_sep = min_sep.min(sep);
                max_tan_sq = max_tan_sq.max(tan.length_squared());
            }
            if (-PhysicsConstants::LINEAR_SLOP..PhysicsConstants::LINEAR_SLOP).contains(&min_sep)
                && max_tan_sq <= PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ
            {
                let mut reused = old.clone();
                reused.penetration = (-min_sep).max(0.0);
                for cp in &mut reused.contacts[..reused.contact_count] {
                    cp.penetration = reused.penetration;
                    cp.world_position = body_b.pose.transform_point(cp.local_point_b);
                }
                slot.manifold = Some(reused);
            }
        }
    }
}

fn process_convex_collision(
    pair: BodyPairKey,
    body_a: &BodyRecord,
    body_b: &BodyRecord,
    old_manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    slot: &mut PairContactSlot,
) {
    let is_trigger = body_a.collider.is_trigger || body_b.collider.is_trigger;
    let info_opt = match (&body_a.collider.shape, &body_b.collider.shape) {
        (Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) => {
            NarrowPhase::test_sphere_sphere(*ra, &body_a.pose, *rb, &body_b.pose)
        }
        (Shape::Sphere { radius }, Shape::Box { half_extents }) => {
            NarrowPhase::test_sphere_box(*radius, &body_a.pose, *half_extents, &body_b.pose)
        }
        (Shape::Box { half_extents }, Shape::Sphere { radius }) => {
            NarrowPhase::test_sphere_box(*radius, &body_b.pose, *half_extents, &body_a.pose).map(
                |mut info| {
                    info.normal = -info.normal;
                    info
                },
            )
        }
        (Shape::Capsule { radius: rc, height }, Shape::Sphere { radius: rs }) => {
            NarrowPhase::test_capsule_sphere(*rc, *height, &body_a.pose, *rs, &body_b.pose)
        }
        (Shape::Sphere { radius: rs }, Shape::Capsule { radius: rc, height }) => {
            NarrowPhase::test_capsule_sphere(*rc, *height, &body_b.pose, *rs, &body_a.pose).map(
                |mut info| {
                    info.normal = -info.normal;
                    info
                },
            )
        }
        (
            Shape::Capsule {
                radius: ra,
                height: ha,
            },
            Shape::Capsule {
                radius: rb,
                height: hb,
            },
        ) => NarrowPhase::test_capsule_capsule(*ra, *ha, &body_a.pose, *rb, *hb, &body_b.pose),
        (Shape::Capsule { radius, height }, Shape::Box { half_extents }) => {
            NarrowPhase::test_capsule_box(*radius, *height, &body_a.pose, *half_extents, &body_b.pose)
        }
        (Shape::Box { half_extents }, Shape::Capsule { radius, height }) => {
            NarrowPhase::test_capsule_box(*radius, *height, &body_b.pose, *half_extents, &body_a.pose)
                .map(|mut info| {
                    info.normal = -info.normal;
                    info
                })
        }
        _ => {
            if let Some(simplex) = NarrowPhase::gjk(
                &body_a.collider.shape,
                &body_a.pose,
                &body_b.collider.shape,
                &body_b.pose,
            ) {
                let mut info = NarrowPhase::epa(
                    &simplex,
                    &body_a.collider.shape,
                    &body_a.pose,
                    &body_b.collider.shape,
                    &body_b.pose,
                );
                // EPA normal points A -> B; ContactManifold requires B -> A.
                info.normal = -info.normal;
                Some(info)
            } else if let Some(old) = old_manifolds.get(&pair) {
                if old.contact_count > 0 {
                    let old_cp = old.contacts[0];
                    let r_a = body_a.pose.orientation * old_cp.local_point_a;
                    let r_b = body_b.pose.orientation * old_cp.local_point_b;
                    let diff = (body_a.pose.position + r_a) - (body_b.pose.position + r_b);
                    let sep = diff.dot(old.normal);
                    let tan_sq = (diff - old.normal * sep).length_squared();
                    if (-PhysicsConstants::LINEAR_SLOP..PhysicsConstants::LINEAR_SLOP).contains(&sep)
                        && tan_sq <= PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ
                    {
                        Some(baryon_collision::CollisionInfo {
                            has_collision: true,
                            normal: old.normal,
                            penetration: (-sep).max(0.0),
                            contact_point: body_b.pose.position + r_b,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        }
    };

    if let Some(info) = info_opt {
        let awake_a = !body_a.state.is_sleeping;
        let awake_b = !body_b.state.is_sleeping;
        if awake_a != awake_b || info.penetration > PhysicsConstants::LINEAR_SLOP * 2.0 {
            slot.mark_wake(pair.0, pair.1);
        }
        let mut manifold = ContactManifold::new(pair.0, pair.1);
        manifold.is_trigger_pair = is_trigger;
        manifold.normal = info.normal;
        manifold.penetration = info.penetration;
        manifold.compute_tangents();

        // Build physically exact clipped manifold using supporting faces (no flat penetration stamping).
        NarrowPhase::build_clipped_manifold(
            &body_a.collider.shape,
            &body_a.pose,
            &body_b.collider.shape,
            &body_b.pose,
            info.normal,
            info.contact_point,
            info.penetration,
            &mut manifold,
        );

        if let Some(old) = old_manifolds.get(&pair) {
            manifold.inherit_impulses(old, PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ);
        }
        slot.manifold = Some(manifold);
    }
}

fn process_mesh_collision(
    pair: BodyPairKey,
    body_a: &BodyRecord,
    body_b: &BodyRecord,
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
        compute_tight_local_query_aabb(&body_conv.collider.shape, &body_conv.pose, &body_mesh.pose, 0.05);
    let is_trigger = body_conv.collider.is_trigger || body_mesh.collider.is_trigger;

    mesh.query_triangles_with_edges(&query_aabb, |tri, active_edges| {
        let tri_shape = Shape::Triangle(*tri);
        let Some(simplex) = NarrowPhase::gjk(
            &body_conv.collider.shape,
            &body_conv.pose,
            &tri_shape,
            &body_mesh.pose,
        ) else {
            return;
        };
        let info = NarrowPhase::epa(
            &simplex,
            &body_conv.collider.shape,
            &body_conv.pose,
            &tri_shape,
            &body_mesh.pose,
        );
        if !info.has_collision {
            return;
        }

        let awake_conv = !body_conv.state.is_sleeping;
        let awake_mesh = !body_mesh.state.is_sleeping;
        if awake_conv != awake_mesh || info.penetration > PhysicsConstants::LINEAR_SLOP * 2.0 {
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
            &body_mesh.pose,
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
                .support_point(&body_conv.pose, -current_normal);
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
            &body_conv.pose,
            &tri_shape,
            &body_mesh.pose,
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

fn process_heightfield_collision(
    pair: BodyPairKey,
    body_a: &BodyRecord,
    body_b: &BodyRecord,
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
        compute_tight_local_query_aabb(&body_conv.collider.shape, &body_conv.pose, &body_hf.pose, 0.05);
    let is_trigger = body_conv.collider.is_trigger || body_hf.collider.is_trigger;

    hf.query_triangles_with_edges(&query_aabb, |tri, active_edges| {
        let tri_shape = Shape::Triangle(*tri);
        let Some(simplex) = NarrowPhase::gjk(
            &body_conv.collider.shape,
            &body_conv.pose,
            &tri_shape,
            &body_hf.pose,
        ) else {
            return;
        };
        let info = NarrowPhase::epa(
            &simplex,
            &body_conv.collider.shape,
            &body_conv.pose,
            &tri_shape,
            &body_hf.pose,
        );
        if !info.has_collision || info.penetration <= 1e-4 {
            return;
        }

        let awake_conv = !body_conv.state.is_sleeping;
        let awake_hf = !body_hf.state.is_sleeping;
        if awake_conv != awake_hf || info.penetration > PhysicsConstants::LINEAR_SLOP * 2.0 {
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
            &body_hf.pose,
            active_edges,
            info.contact_point,
            raw_normal,
        );

        let v0_w = body_hf.pose.transform_point(tri.v0);
        let mut contact_world_pt = info.contact_point;
        let mut contact_pen = info.penetration;
        if current_normal.dot(raw_normal) < 0.999 {
            let pole = body_conv
                .collider
                .shape
                .support_point(&body_conv.pose, -current_normal);
            let plane_pen = (v0_w - pole).dot(current_normal);
            if plane_pen > 0.0 {
                contact_world_pt = pole + current_normal * (plane_pen * 0.5);
                contact_pen = plane_pen;
            }
        }

        if inserted || contact_pen > manifold.penetration + 1e-4 || manifold.contact_count == 0 {
            manifold.contact_count = 0;
            manifold.normal = current_normal;
            manifold.penetration = contact_pen;
            manifold.compute_tangents();
        } else if manifold.normal.dot(current_normal)
            < PhysicsConstants::MANIFOLD_NORMAL_ALIGNMENT_THRESHOLD
        {
            return;
        }

        NarrowPhase::build_clipped_manifold(
            &body_conv.collider.shape,
            &body_conv.pose,
            &tri_shape,
            &body_hf.pose,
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

fn process_compound_collision(
    pair: BodyPairKey,
    body_a: &BodyRecord,
    body_b: &BodyRecord,
    old_manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    slot: &mut PairContactSlot,
) {
    let mut sub_a: Vec<(&Shape, Pose)> = Vec::new();
    if let Shape::Compound(children) = &body_a.collider.shape {
        for c in children {
            sub_a.push((&c.shape, body_a.pose.compose(&c.local_pose)));
        }
    } else {
        sub_a.push((&body_a.collider.shape, body_a.pose));
    }

    let mut sub_b: Vec<(&Shape, Pose)> = Vec::new();
    if let Shape::Compound(children) = &body_b.collider.shape {
        for c in children {
            sub_b.push((&c.shape, body_b.pose.compose(&c.local_pose)));
        }
    } else {
        sub_b.push((&body_b.collider.shape, body_b.pose));
    }

    if sub_a.is_empty() || sub_b.is_empty() {
        return;
    }

    let mut accumulated: Vec<ContactPoint> = Vec::new();
    let mut best_normal = Vec3::ZERO;
    let mut max_pen = 0.0_f32;
    let mut has_any = false;

    for &(sa, ref pa) in &sub_a {
        let aabb_a = sa.compute_local_aabb().transform_by_pose(pa);
        for &(sb, ref pb) in &sub_b {
            let aabb_b = sb.compute_local_aabb().transform_by_pose(pb);
            if !aabb_a.intersects(&aabb_b) {
                continue;
            }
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
                            accumulated.push(ContactPoint {
                                world_position: cp.world_position,
                                local_point_a: body_a.pose.inverse_transform_point(cp.world_position),
                                local_point_b: body_b.pose.inverse_transform_point(cp.world_position),
                                penetration: cp.penetration,
                                ..Default::default()
                            });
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
                        accumulated.push(ContactPoint {
                            world_position: info.contact_point,
                            local_point_a: body_a.pose.inverse_transform_point(info.contact_point),
                            local_point_b: body_b.pose.inverse_transform_point(info.contact_point),
                            penetration: info.penetration,
                            ..Default::default()
                        });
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
                        accumulated.push(ContactPoint {
                            world_position: info.contact_point,
                            local_point_a: body_a.pose.inverse_transform_point(info.contact_point),
                            local_point_b: body_b.pose.inverse_transform_point(info.contact_point),
                            penetration: info.penetration,
                            ..Default::default()
                        });
                    }
                }
                (Shape::Box { half_extents }, Shape::Sphere { radius }) => {
                    if let Some(info) = NarrowPhase::test_sphere_box(*radius, pb, *half_extents, pa)
                    {
                        has_any = true;
                        if info.penetration > max_pen {
                            max_pen = info.penetration;
                            best_normal = -info.normal;
                        }
                        accumulated.push(ContactPoint {
                            world_position: info.contact_point,
                            local_point_a: body_a.pose.inverse_transform_point(info.contact_point),
                            local_point_b: body_b.pose.inverse_transform_point(info.contact_point),
                            penetration: info.penetration,
                            ..Default::default()
                        });
                    }
                }
                _ => {
                    if let Some(simplex) = NarrowPhase::gjk(sa, pa, sb, pb) {
                        let info = NarrowPhase::epa(&simplex, sa, pa, sb, pb);
                        if info.has_collision {
                            has_any = true;
                            if info.penetration > max_pen {
                                max_pen = info.penetration;
                                best_normal = -info.normal;
                            }
                            accumulated.push(ContactPoint {
                                world_position: info.contact_point,
                                local_point_a: body_a
                                    .pose
                                    .inverse_transform_point(info.contact_point),
                                local_point_b: body_b
                                    .pose
                                    .inverse_transform_point(info.contact_point),
                                penetration: info.penetration,
                                ..Default::default()
                            });
                        }
                    }
                }
            }
        }
    }

    if has_any && !accumulated.is_empty() {
        if body_a.state.is_sleeping != body_b.state.is_sleeping
            || max_pen > PhysicsConstants::LINEAR_SLOP * 2.0
        {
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

fn try_generate_speculative_contact(
    pair: BodyPairKey,
    body_a: &BodyRecord,
    body_b: &BodyRecord,
    delta_time: f32,
    max_speculative_distance: f32,
    slot: &mut PairContactSlot,
) {
    if body_a.collider.is_trigger || body_b.collider.is_trigger {
        return;
    }
    if body_a.state.body_type != BodyType::Dynamic && body_b.state.body_type != BodyType::Dynamic
    {
        return;
    }
    let rel_vel = body_a.motion.linear_velocity - body_b.motion.linear_velocity;
    if rel_vel.length_squared() < 1e-4 {
        return;
    }

    let (mut closest_dist, mut best_pa, mut best_pb, mut found) =
        (1e9_f32, Vec3::ZERO, Vec3::ZERO, false);

    match (&body_a.collider.shape, &body_b.collider.shape) {
        (Shape::StaticMesh(mesh_a), _) => {
            let local_b = body_b.collider.shape.compute_local_aabb();
            let radius_b = (local_b.max - local_b.min).length() * 0.5;
            let delta_pos = body_b.motion.linear_velocity * delta_time;
            let ls = body_a.pose.inverse_transform_point(body_b.pose.position);
            let le = body_a
                .pose
                .inverse_transform_point(body_b.pose.position + delta_pos);
            let qaabb = Aabb::new(ls.min(le), ls.max(le)).expanded(Vec3::splat(radius_b + 1.0));
            mesh_a.query_triangles(&qaabb, |tri| {
                let ts = Shape::Triangle(*tri);
                let (d, pa, pb) = NarrowPhase::gjk_distance(
                    &ts,
                    &body_a.pose,
                    &body_b.collider.shape,
                    &body_b.pose,
                );
                if d < closest_dist {
                    closest_dist = d;
                    best_pa = pa;
                    best_pb = pb;
                    found = true;
                }
            });
        }
        (_, Shape::StaticMesh(mesh_b)) => {
            let local_a = body_a.collider.shape.compute_local_aabb();
            let radius_a = (local_a.max - local_a.min).length() * 0.5;
            let delta_pos = body_a.motion.linear_velocity * delta_time;
            let ls = body_b.pose.inverse_transform_point(body_a.pose.position);
            let le = body_b
                .pose
                .inverse_transform_point(body_a.pose.position + delta_pos);
            let qaabb = Aabb::new(ls.min(le), ls.max(le)).expanded(Vec3::splat(radius_a + 1.0));
            mesh_b.query_triangles(&qaabb, |tri| {
                let ts = Shape::Triangle(*tri);
                let (d, pa, pb) = NarrowPhase::gjk_distance(
                    &body_a.collider.shape,
                    &body_a.pose,
                    &ts,
                    &body_b.pose,
                );
                if d < closest_dist {
                    closest_dist = d;
                    best_pa = pa;
                    best_pb = pb;
                    found = true;
                }
            });
        }
        (Shape::Heightfield(hf_a), _) => {
            let local_b = body_b.collider.shape.compute_local_aabb();
            let radius_b = (local_b.max - local_b.min).length() * 0.5;
            let delta_pos = body_b.motion.linear_velocity * delta_time;
            let ls = body_a.pose.inverse_transform_point(body_b.pose.position);
            let le = body_a
                .pose
                .inverse_transform_point(body_b.pose.position + delta_pos);
            let qaabb = Aabb::new(ls.min(le), ls.max(le)).expanded(Vec3::splat(radius_b + 1.0));
            hf_a.query_triangles(&qaabb, |tri| {
                let ts = Shape::Triangle(*tri);
                let (d, pa, pb) = NarrowPhase::gjk_distance(
                    &ts,
                    &body_a.pose,
                    &body_b.collider.shape,
                    &body_b.pose,
                );
                if d < closest_dist {
                    closest_dist = d;
                    best_pa = pa;
                    best_pb = pb;
                    found = true;
                }
            });
        }
        (_, Shape::Heightfield(hf_b)) => {
            let local_a = body_a.collider.shape.compute_local_aabb();
            let radius_a = (local_a.max - local_a.min).length() * 0.5;
            let delta_pos = body_a.motion.linear_velocity * delta_time;
            let ls = body_b.pose.inverse_transform_point(body_a.pose.position);
            let le = body_b
                .pose
                .inverse_transform_point(body_a.pose.position + delta_pos);
            let qaabb = Aabb::new(ls.min(le), ls.max(le)).expanded(Vec3::splat(radius_a + 1.0));
            hf_b.query_triangles(&qaabb, |tri| {
                let ts = Shape::Triangle(*tri);
                let (d, pa, pb) = NarrowPhase::gjk_distance(
                    &body_a.collider.shape,
                    &body_a.pose,
                    &ts,
                    &body_b.pose,
                );
                if d < closest_dist {
                    closest_dist = d;
                    best_pa = pa;
                    best_pb = pb;
                    found = true;
                }
            });
        }
        _ => {
            let (d, pa, pb) = NarrowPhase::gjk_distance(
                &body_a.collider.shape,
                &body_a.pose,
                &body_b.collider.shape,
                &body_b.pose,
            );
            closest_dist = d;
            best_pa = pa;
            best_pb = pb;
            found = true;
        }
    }

    if !found || closest_dist <= 1e-4 || closest_dist > max_speculative_distance {
        return;
    }

    let normal = baryon_core::try_normalize_vec3(best_pa - best_pb)
        .or_else(|| baryon_core::try_normalize_vec3(body_a.pose.position - body_b.pose.position))
        .unwrap_or(Vec3::Y);
    let normal_vel = rel_vel.dot(normal);
    if normal_vel >= -1e-4 {
        return;
    }
    let approach_dist = -normal_vel * delta_time;
    if approach_dist < closest_dist - 1e-4 {
        return;
    }

    let mut manifold = ContactManifold::new(pair.0, pair.1);
    manifold.normal = normal;
    manifold.penetration = -closest_dist;
    manifold.compute_tangents();
    manifold.add_contact(ContactPoint {
        world_position: (best_pa + best_pb) * 0.5,
        local_point_a: body_a.pose.inverse_transform_point(best_pa),
        local_point_b: body_b.pose.inverse_transform_point(best_pb),
        penetration: -closest_dist,
        velocity_bias: if delta_time > 1e-6 {
            -closest_dist / delta_time
        } else {
            0.0
        },
        ..Default::default()
    });
    slot.mark_wake(pair.0, pair.1);
    slot.manifold = Some(manifold);
}

/// Runs conservative-advancement CCD deterministically across all active dynamic CCD bodies.
pub fn apply_ccd_pass(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    ordered_handles: &[BodyHandle],
    bvh: &DynamicBvh<BodyHandle>,
    acceleration_field: Vec3,
    delta_time: f32,
) {
    struct CcdUpdate {
        handle: BodyHandle,
        new_pos: Vec3,
        new_vel: Vec3,
    }

    let mut updates: Vec<CcdUpdate> = Vec::new();
    for &h in ordered_handles {
        let Some(body) = bodies.get(h) else {
            continue;
        };
        if body.state.body_type != BodyType::Dynamic
            || !body.state.use_ccd
            || body.state.is_sleeping
            || body.collider.is_trigger
        {
            continue;
        }
        let speed_sq = body.motion.linear_velocity.length_squared();
        if speed_sq < 1e-8 {
            continue;
        }
        let speed = speed_sq.sqrt();
        let motion_dist = speed * delta_time;
        if body.state.ccd_motion_threshold > 0.0 && motion_dist < body.state.ccd_motion_threshold
        {
            continue;
        }

        let current_aabb = body.collider.world_aabb(&body.pose);
        let radius_a = current_aabb.half_extents().length();
        let min_motion = if body.state.ccd_motion_threshold > 0.0 {
            body.state.ccd_motion_threshold
        } else {
            (radius_a * 0.25).min(0.05)
        };
        if motion_dist < min_motion {
            continue;
        }

        let delta_pos = body.motion.linear_velocity * delta_time;
        let mut sweep_aabb = current_aabb;
        if delta_pos.x > 0.0 {
            sweep_aabb.max.x += delta_pos.x;
        } else {
            sweep_aabb.min.x += delta_pos.x;
        }
        if delta_pos.y > 0.0 {
            sweep_aabb.max.y += delta_pos.y;
        } else {
            sweep_aabb.min.y += delta_pos.y;
        }
        if delta_pos.z > 0.0 {
            sweep_aabb.max.z += delta_pos.z;
        } else {
            sweep_aabb.min.z += delta_pos.z;
        }

        let mut time_of_impact = delta_time;
        let mut has_collision = false;

        bvh.query_aabb(&sweep_aabb, |obstacle| {
            if obstacle == h {
                return;
            }
            let Some(obs) = bodies.get(obstacle) else {
                return;
            };
            if obs.collider.is_trigger || !body.collider.filter.collides_with(obs.collider.filter)
            {
                return;
            }

            let mut check_shape_toi = |shape_b: &Shape| {
                let mut current_time = 0.0_f32;
                let rel_vel = body.motion.linear_velocity - obs.motion.linear_velocity;
                let rel_speed = rel_vel.length();
                if rel_speed < 0.001 {
                    return;
                }
                for iter in 0..16 {
                    let cur_pose_a = Pose::new(
                        body.pose.position + body.motion.linear_velocity * current_time,
                        body.pose.orientation,
                    );
                    let obs_pose = Pose::new(
                        obs.pose.position + obs.motion.linear_velocity * current_time,
                        obs.pose.orientation,
                    );
                    let (dist, p_a, p_b) = NarrowPhase::gjk_distance(
                        &body.collider.shape,
                        &cur_pose_a,
                        shape_b,
                        &obs_pose,
                    );
                    let target_slop = 0.5 * PhysicsConstants::LINEAR_SLOP;
                    if dist <= target_slop {
                        if iter == 0 {
                            // Already touching/overlapping at t=0 (e.g. sliding on a floor): let
                            // discrete narrowphase + solver handle it without freezing sliding.
                            break;
                        }
                        // Started separated at t=0 and conservatively advanced to contact.
                        let touch_time = (current_time
                            + (dist + PhysicsConstants::LINEAR_SLOP) / rel_speed)
                            .min(delta_time);
                        if touch_time < time_of_impact {
                            time_of_impact = touch_time;
                            has_collision = true;
                        }
                        break;
                    }
                    let normal = baryon_core::try_normalize_vec3(p_a - p_b)
                        .unwrap_or_else(|| -rel_vel / rel_speed);
                    let approach_speed = -rel_vel.dot(normal);
                    if approach_speed <= 1e-4 {
                        break;
                    }
                    current_time += dist / rel_speed;
                    if current_time >= time_of_impact {
                        break;
                    }
                }
            };

            match &obs.collider.shape {
                Shape::StaticMesh(mesh) => {
                    let ls = obs.pose.inverse_transform_point(body.pose.position);
                    let le = obs
                        .pose
                        .inverse_transform_point(body.pose.position + delta_pos);
                    let qaabb =
                        Aabb::new(ls.min(le), ls.max(le)).expanded(Vec3::splat(radius_a));
                    mesh.query_triangles(&qaabb, |tri| {
                        check_shape_toi(&Shape::Triangle(*tri));
                    });
                }
                Shape::Heightfield(hf) => {
                    let ls = obs.pose.inverse_transform_point(body.pose.position);
                    let le = obs
                        .pose
                        .inverse_transform_point(body.pose.position + delta_pos);
                    let qaabb =
                        Aabb::new(ls.min(le), ls.max(le)).expanded(Vec3::splat(radius_a));
                    hf.query_triangles(&qaabb, |tri| {
                        check_shape_toi(&Shape::Triangle(*tri));
                    });
                }
                other => check_shape_toi(other),
            }
        });

        if has_collision && time_of_impact < delta_time {
            let safe_time = time_of_impact.max(0.0);
            let remaining = delta_time - safe_time;
            let new_vel = body.motion.linear_velocity - acceleration_field * remaining;
            let new_pos = body.pose.position + new_vel * safe_time;
            updates.push(CcdUpdate {
                handle: h,
                new_pos,
                new_vel,
            });
        }
    }

    for up in updates {
        if let Some(body) = bodies.get_mut(up.handle) {
            body.pose.position = up.new_pos;
            body.motion.linear_velocity = up.new_vel;
            body.state.ccd_integrated = true;
            body.collider.aabb_dirty = true;
        }
    }
}
