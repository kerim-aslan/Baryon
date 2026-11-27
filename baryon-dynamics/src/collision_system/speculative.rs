use super::PairContactSlot;
use crate::body::BodyRef;
use baryon_collision::{Aabb, ContactManifold, ContactPoint, NarrowPhase, Shape};
use baryon_core::{BodyPairKey, BodyType};
use glam::Vec3;

pub(super) fn try_generate_speculative_contact(
    pair: BodyPairKey,
    body_a: BodyRef<'_>,
    body_b: BodyRef<'_>,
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
    if rel_vel.length_squared() < 0.01 {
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
                    body_a.pose,
                    &body_b.collider.shape,
                    body_b.pose,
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
                    body_a.pose,
                    &ts,
                    body_b.pose,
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
                    body_a.pose,
                    &body_b.collider.shape,
                    body_b.pose,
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
                    body_a.pose,
                    &ts,
                    body_b.pose,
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
                body_a.pose,
                &body_b.collider.shape,
                body_b.pose,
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
    if normal_vel < -0.35 {
        slot.mark_wake(pair.0, pair.1);
    }
    slot.manifold = Some(manifold);
}
