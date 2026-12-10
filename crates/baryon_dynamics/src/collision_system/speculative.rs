// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::PairContactSlot;
use crate::body::BodyView;
use baryon_collision::{ContactManifold, ContactPoint, NarrowPhase, Shape};
use baryon_core::{BodyPairKey, BodyType};
use baryon_math::{Aabb, Pose, Vec3, try_normalize_vec3};

fn flatten_compound<'a>(shape: &'a Shape, pose: Pose, out: &mut Vec<(&'a Shape, Pose)>) {
	if let Shape::Compound(children) = shape {
		for c in children.iter() {
			flatten_compound(&c.shape, pose.compose(&c.local_pose), out);
		}
	} else {
		out.push((shape, pose));
	}
}

pub(super) fn try_generate_speculative_contact(
	pair: BodyPairKey,
	body_a: BodyView<'_>,
	body_b: BodyView<'_>,
	delta_time: f32,
	max_speculative_distance: f32,
	slot: &mut PairContactSlot,
) {
	if body_a.collider.is_trigger || body_b.collider.is_trigger {
		return;
	}
	if body_a.state.body_type != BodyType::Dynamic && body_b.state.body_type != BodyType::Dynamic {
		return;
	}
	let rel_vel = body_a.motion.linear_velocity - body_b.motion.linear_velocity;
	if rel_vel.length_squared() < 0.01 {
		return;
	}

	let mut comp_a_buf = Vec::with_capacity(8);
	let single_a = [(&body_a.collider.shape, *body_a.pose)];
	let sub_a: &[(&Shape, Pose)] = if matches!(body_a.collider.shape, Shape::Compound(_)) {
		flatten_compound(&body_a.collider.shape, *body_a.pose, &mut comp_a_buf);
		&comp_a_buf
	} else {
		&single_a
	};

	let mut comp_b_buf = Vec::with_capacity(8);
	let single_b = [(&body_b.collider.shape, *body_b.pose)];
	let sub_b: &[(&Shape, Pose)] = if matches!(body_b.collider.shape, Shape::Compound(_)) {
		flatten_compound(&body_b.collider.shape, *body_b.pose, &mut comp_b_buf);
		&comp_b_buf
	} else {
		&single_b
	};

	let mut closest = (1e9_f32, Vec3::ZERO, Vec3::ZERO, false);

	for &(sa, ref pa) in sub_a {
		for &(sb, ref pb) in sub_b {
			let is_terrain_a = matches!(sa, Shape::StaticMesh(_) | Shape::Heightfield(_));
			let is_terrain_b = matches!(sb, Shape::StaticMesh(_) | Shape::Heightfield(_));
			if is_terrain_a && is_terrain_b {
				continue;
			}
			match (sa, sb) {
				(Shape::StaticMesh(mesh_a), other) => {
					let radius_b = other.compute_local_aabb().size().length() * 0.5;
					let delta_pos = body_b.motion.linear_velocity * delta_time;
					let ls = pa.inverse_transform_point(pb.position);
					let le = pa.inverse_transform_point(pb.position + delta_pos);
					let qaabb = Aabb::new(ls.min(le), ls.max(le)).expanded(Vec3::splat(radius_b + 1.0));
					mesh_a.query_triangles(&qaabb, |tri| {
						let ts = Shape::Triangle(*tri);
						let (d, p_a, p_b) = NarrowPhase::gjk_distance(&ts, pa, other, pb);
						if d < closest.0 {
							closest = (d, p_a, p_b, true);
						}
					});
				}
				(other, Shape::StaticMesh(mesh_b)) => {
					let radius_a = other.compute_local_aabb().size().length() * 0.5;
					let delta_pos = body_a.motion.linear_velocity * delta_time;
					let ls = pb.inverse_transform_point(pa.position);
					let le = pb.inverse_transform_point(pa.position + delta_pos);
					let qaabb = Aabb::new(ls.min(le), ls.max(le)).expanded(Vec3::splat(radius_a + 1.0));
					mesh_b.query_triangles(&qaabb, |tri| {
						let ts = Shape::Triangle(*tri);
						let (d, p_a, p_b) = NarrowPhase::gjk_distance(other, pa, &ts, pb);
						if d < closest.0 {
							closest = (d, p_a, p_b, true);
						}
					});
				}
				(Shape::Heightfield(hf_a), other) => {
					let radius_b = other.compute_local_aabb().size().length() * 0.5;
					let delta_pos = body_b.motion.linear_velocity * delta_time;
					let ls = pa.inverse_transform_point(pb.position);
					let le = pa.inverse_transform_point(pb.position + delta_pos);
					let qaabb = Aabb::new(ls.min(le), ls.max(le)).expanded(Vec3::splat(radius_b + 1.0));
					hf_a.query_triangles(&qaabb, |tri| {
						let ts = Shape::Triangle(*tri);
						let (d, p_a, p_b) = NarrowPhase::gjk_distance(&ts, pa, other, pb);
						if d < closest.0 {
							closest = (d, p_a, p_b, true);
						}
					});
				}
				(other, Shape::Heightfield(hf_b)) => {
					let radius_a = other.compute_local_aabb().size().length() * 0.5;
					let delta_pos = body_a.motion.linear_velocity * delta_time;
					let ls = pb.inverse_transform_point(pa.position);
					let le = pb.inverse_transform_point(pa.position + delta_pos);
					let qaabb = Aabb::new(ls.min(le), ls.max(le)).expanded(Vec3::splat(radius_a + 1.0));
					hf_b.query_triangles(&qaabb, |tri| {
						let ts = Shape::Triangle(*tri);
						let (d, p_a, p_b) = NarrowPhase::gjk_distance(other, pa, &ts, pb);
						if d < closest.0 {
							closest = (d, p_a, p_b, true);
						}
					});
				}
				_ => {
					let (d, p_a, p_b) = NarrowPhase::gjk_distance(sa, pa, sb, pb);
					if d < closest.0 {
						closest = (d, p_a, p_b, true);
					}
				}
			}
			if closest.3 && closest.0 <= 1e-4 {
				return;
			}
		}
	}

	let (closest_dist, best_pa, best_pb, found) = closest;
	if !found || closest_dist <= 1e-4 || closest_dist > max_speculative_distance {
		return;
	}

	let normal = try_normalize_vec3(best_pa - best_pb)
		.or_else(|| try_normalize_vec3(body_a.pose.position - body_b.pose.position))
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
