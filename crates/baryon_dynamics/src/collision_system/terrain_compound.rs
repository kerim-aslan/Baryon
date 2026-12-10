// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{ManifoldLookup, PairContactSlot};
use crate::body::BodyView;
use baryon_collision::{
	ClippedManifoldQuery, ContactManifold, ContactPoint, NarrowPhase, Shape, Triangle, make_surface_contact,
};
use baryon_core::{BodyHandle, BodyPairKey, PhysicsConstants};
use baryon_math::{Aabb, Pose, Vec3};

fn compute_tight_local_query_aabb(local_conv: &Aabb, pose_conv: &Pose, pose_target: &Pose, margin: f32) -> Aabb {
	let inv_rot = pose_target.orientation.conjugate();
	let rel_pose = Pose::new(
		inv_rot * (pose_conv.position - pose_target.position),
		inv_rot * pose_conv.orientation,
	);
	local_conv.transform_by_pose(&rel_pose).expanded(Vec3::splat(margin))
}

#[allow(clippy::too_many_arguments)]
fn accumulate_triangle_contact(
	h_conv: BodyHandle,
	h_tri_owner: BodyHandle,
	body_conv: BodyView<'_>,
	pose_tri_owner: &Pose,
	is_trigger: bool,
	tri: &Triangle,
	active_edges: u8,
	use_tri_cross_guard: bool,
	slot: &mut PairContactSlot,
) {
	let tri_shape = Shape::Triangle(*tri);
	let Some(simplex) = NarrowPhase::gjk(&body_conv.collider.shape, body_conv.pose, &tri_shape, pose_tri_owner) else {
		return;
	};
	let info = NarrowPhase::epa(
		&simplex,
		&body_conv.collider.shape,
		body_conv.pose,
		&tri_shape,
		pose_tri_owner,
	);
	if !info.has_collision {
		return;
	}

	if info.penetration > PhysicsConstants::WAKE_PENETRATION_THRESHOLD {
		slot.mark_wake(h_conv, h_tri_owner);
	}

	let inserted = slot.manifold.is_none();
	let manifold = slot
		.manifold
		.get_or_insert_with(|| ContactManifold::new(h_conv, h_tri_owner));
	manifold.is_trigger_pair = is_trigger;

	// Voronoi-region + Active-Edge internal-edge normal filtering (eliminates ghost collisions).
	let raw_normal = -info.normal;
	let current_normal =
		NarrowPhase::filter_triangle_contact_normal(tri, pose_tri_owner, active_edges, info.contact_point, raw_normal);

	let v0_w = pose_tri_owner.transform_point(tri.v0);
	if !inserted
		&& manifold.contact_count > 0
		&& manifold.normal.dot(current_normal) < PhysicsConstants::MANIFOLD_NORMAL_ALIGNMENT_THRESHOLD
	{
		manifold.contact_count = 0;
	}

	let mut contact_world_pt = info.contact_point;
	let mut contact_pen = info.penetration;
	let compute_plane_guard = if use_tri_cross_guard {
		let v1_w = pose_tri_owner.transform_point(tri.v1);
		let v2_w = pose_tri_owner.transform_point(tri.v2);
		(v1_w - v0_w).cross(v2_w - v0_w).length_squared() > 1e-12
	} else {
		true
	};
	if compute_plane_guard && current_normal.dot(raw_normal) < 0.999 {
		let pole = body_conv.collider.shape.support_point(body_conv.pose, -current_normal);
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
		ClippedManifoldQuery {
			shape_a: &body_conv.collider.shape,
			pose_a: body_conv.pose,
			shape_b: &tri_shape,
			pose_b: pose_tri_owner,
			normal_b_to_a: current_normal,
			fallback_point: contact_world_pt,
			fallback_penetration: contact_pen,
		},
		manifold,
	);
}

pub(super) fn process_mesh_collision<M: ManifoldLookup>(
	pair: BodyPairKey,
	body_a: BodyView<'_>,
	body_b: BodyView<'_>,
	is_mesh_b: bool,
	old_manifolds: &M,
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
		compute_tight_local_query_aabb(&body_conv.collider.local_aabb, body_conv.pose, body_mesh.pose, 0.05);
	let is_trigger = body_conv.collider.is_trigger || body_mesh.collider.is_trigger;

	mesh.query_triangles_with_edges(&query_aabb, |tri, active_edges| {
		accumulate_triangle_contact(
			h_conv,
			h_mesh,
			body_conv,
			body_mesh.pose,
			is_trigger,
			tri,
			active_edges,
			true,
			slot,
		);
	});

	if let (Some(manifold), Some(old)) = (&mut slot.manifold, old_manifolds.get_manifold(&pair)) {
		manifold.inherit_impulses(old, PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ);
	}
}

pub(super) fn process_heightfield_collision<M: ManifoldLookup>(
	pair: BodyPairKey,
	body_a: BodyView<'_>,
	body_b: BodyView<'_>,
	is_hf_b: bool,
	old_manifolds: &M,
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
	let query_aabb = compute_tight_local_query_aabb(&body_conv.collider.local_aabb, body_conv.pose, body_hf.pose, 0.05);
	let is_trigger = body_conv.collider.is_trigger || body_hf.collider.is_trigger;

	hf.query_triangles_with_edges(&query_aabb, |tri, active_edges| {
		accumulate_triangle_contact(
			h_conv,
			h_hf,
			body_conv,
			body_hf.pose,
			is_trigger,
			tri,
			active_edges,
			false,
			slot,
		);
	});

	if let (Some(manifold), Some(old)) = (&mut slot.manifold, old_manifolds.get_manifold(&pair)) {
		manifold.inherit_impulses(old, PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ);
	}
}

fn flatten_compound<'a>(shape: &'a Shape, pose: Pose, out: &mut Vec<(&'a Shape, Pose)>) {
	if let Shape::Compound(children) = shape {
		for c in children.iter() {
			flatten_compound(&c.shape, pose.compose(&c.local_pose), out);
		}
	} else {
		out.push((shape, pose));
	}
}

pub(super) fn process_compound_collision<M: ManifoldLookup>(
	pair: BodyPairKey,
	body_a: BodyView<'_>,
	body_b: BodyView<'_>,
	old_manifolds: &M,
	slot: &mut PairContactSlot,
) {
	let mut sub_a: Vec<(&Shape, Pose)> = Vec::with_capacity(8);
	flatten_compound(&body_a.collider.shape, *body_a.pose, &mut sub_a);

	let mut sub_b: Vec<(&Shape, Pose)> = Vec::with_capacity(8);
	flatten_compound(&body_b.collider.shape, *body_b.pose, &mut sub_b);

	if sub_a.is_empty() || sub_b.is_empty() {
		return;
	}

	let mut accumulated: Vec<ContactPoint> = Vec::with_capacity(16);
	let mut best_normal = Vec3::ZERO;
	let mut max_pen = -1.0_f32;
	let mut has_any = false;

	for (idx_a, &(sa, ref pa)) in sub_a.iter().enumerate() {
		let aabb_a = sa.compute_local_aabb().transform_by_pose(pa);
		for (idx_b, &(sb, ref pb)) in sub_b.iter().enumerate() {
			let aabb_b = sb.compute_local_aabb().transform_by_pose(pb);
			if !aabb_a.intersects(&aabb_b) {
				continue;
			}
			let sub_fid_base = (((idx_a as u64) + 1) << 40) | (((idx_b as u64) + 1) << 24);
			match (sa, sb) {
				(Shape::Box { half_extents: ea }, Shape::Box { half_extents: eb }) => {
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
					if let Some(info) = NarrowPhase::test_sphere_box(*radius, pa, *half_extents, pb) {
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
					if let Some(info) = NarrowPhase::test_sphere_box(*radius, pb, *half_extents, pa) {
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
				(Shape::StaticMesh(_) | Shape::Heightfield(_), Shape::StaticMesh(_) | Shape::Heightfield(_)) => {}
				(Shape::StaticMesh(mesh), other) | (other, Shape::StaticMesh(mesh)) => {
					let terrain_is_b = matches!(sb, Shape::StaticMesh(_));
					let (conv_pose, terrain_pose) = if terrain_is_b { (pa, pb) } else { (pb, pa) };
					let conv_local = other.compute_local_aabb();
					let query_aabb = compute_tight_local_query_aabb(&conv_local, conv_pose, terrain_pose, 0.05);
					mesh.query_triangles_with_edges(&query_aabb, |tri, active_edges| {
						let tri_shape = Shape::Triangle(*tri);
						let Some(simplex) = NarrowPhase::gjk(other, conv_pose, &tri_shape, terrain_pose) else {
							return;
						};
						let info = NarrowPhase::epa(&simplex, other, conv_pose, &tri_shape, terrain_pose);
						if !info.has_collision {
							return;
						}
						let raw_normal = -info.normal;
						let current_normal = NarrowPhase::filter_triangle_contact_normal(
							tri,
							terrain_pose,
							active_edges,
							info.contact_point,
							raw_normal,
						);
						let n_b_to_a = if terrain_is_b { current_normal } else { -current_normal };
						let mut contact_world_pt = info.contact_point;
						let mut contact_pen = info.penetration;
						let v0_w = terrain_pose.transform_point(tri.v0);
						let v1_w = terrain_pose.transform_point(tri.v1);
						let v2_w = terrain_pose.transform_point(tri.v2);
						if (v1_w - v0_w).cross(v2_w - v0_w).length_squared() > 1e-12
							&& current_normal.dot(raw_normal) < 0.999
						{
							let pole = other.support_point(conv_pose, -current_normal);
							let plane_pen = (v0_w - pole).dot(current_normal);
							if plane_pen > 0.0 {
								contact_world_pt = pole + current_normal * (plane_pen * 0.5);
								contact_pen = plane_pen;
							}
						}
						has_any = true;
						if contact_pen > max_pen {
							max_pen = contact_pen;
							best_normal = n_b_to_a;
						}
						let mut sub_m = ContactManifold::new(pair.0, pair.1);
						sub_m.normal = current_normal;
						NarrowPhase::build_clipped_manifold(
							ClippedManifoldQuery {
								shape_a: other,
								pose_a: conv_pose,
								shape_b: &tri_shape,
								pose_b: terrain_pose,
								normal_b_to_a: current_normal,
								fallback_point: contact_world_pt,
								fallback_penetration: contact_pen,
							},
							&mut sub_m,
						);
						for cp in &sub_m.contacts[..sub_m.contact_count] {
							accumulated.push(make_surface_contact(
								cp.world_position,
								n_b_to_a,
								cp.penetration,
								body_a.pose,
								body_b.pose,
								sub_fid_base | (cp.feature_id & 0xFF_FFFF),
							));
						}
					});
				}
				(Shape::Heightfield(hf), other) | (other, Shape::Heightfield(hf)) => {
					let terrain_is_b = matches!(sb, Shape::Heightfield(_));
					let (conv_pose, terrain_pose) = if terrain_is_b { (pa, pb) } else { (pb, pa) };
					let conv_local = other.compute_local_aabb();
					let query_aabb = compute_tight_local_query_aabb(&conv_local, conv_pose, terrain_pose, 0.05);
					hf.query_triangles_with_edges(&query_aabb, |tri, active_edges| {
						let tri_shape = Shape::Triangle(*tri);
						let Some(simplex) = NarrowPhase::gjk(other, conv_pose, &tri_shape, terrain_pose) else {
							return;
						};
						let info = NarrowPhase::epa(&simplex, other, conv_pose, &tri_shape, terrain_pose);
						if !info.has_collision {
							return;
						}
						let raw_normal = -info.normal;
						let current_normal = NarrowPhase::filter_triangle_contact_normal(
							tri,
							terrain_pose,
							active_edges,
							info.contact_point,
							raw_normal,
						);
						let n_b_to_a = if terrain_is_b { current_normal } else { -current_normal };
						let mut contact_world_pt = info.contact_point;
						let mut contact_pen = info.penetration;
						let v0_w = terrain_pose.transform_point(tri.v0);
						if current_normal.dot(raw_normal) < 0.999 {
							let pole = other.support_point(conv_pose, -current_normal);
							let plane_pen = (v0_w - pole).dot(current_normal);
							if plane_pen > 0.0 {
								contact_world_pt = pole + current_normal * (plane_pen * 0.5);
								contact_pen = plane_pen;
							}
						}
						has_any = true;
						if contact_pen > max_pen {
							max_pen = contact_pen;
							best_normal = n_b_to_a;
						}
						let mut sub_m = ContactManifold::new(pair.0, pair.1);
						sub_m.normal = current_normal;
						NarrowPhase::build_clipped_manifold(
							ClippedManifoldQuery {
								shape_a: other,
								pose_a: conv_pose,
								shape_b: &tri_shape,
								pose_b: terrain_pose,
								normal_b_to_a: current_normal,
								fallback_point: contact_world_pt,
								fallback_penetration: contact_pen,
							},
							&mut sub_m,
						);
						for cp in &sub_m.contacts[..sub_m.contact_count] {
							accumulated.push(make_surface_contact(
								cp.world_position,
								n_b_to_a,
								cp.penetration,
								body_a.pose,
								body_b.pose,
								sub_fid_base | (cp.feature_id & 0xFF_FFFF),
							));
						}
					});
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
								ClippedManifoldQuery {
									shape_a: sa,
									pose_a: pa,
									shape_b: sb,
									pose_b: pb,
									normal_b_to_a: n,
									fallback_point: info.contact_point,
									fallback_penetration: info.penetration,
								},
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
		if max_pen > PhysicsConstants::WAKE_PENETRATION_THRESHOLD {
			slot.mark_wake(pair.0, pair.1);
		}
		let mut manifold = ContactManifold::new(pair.0, pair.1);
		manifold.is_trigger_pair = body_a.collider.is_trigger || body_b.collider.is_trigger;
		manifold.normal = best_normal;
		manifold.penetration = max_pen;
		manifold.compute_tangents();
		manifold.reduce_contacts(&accumulated);
		if let Some(old) = old_manifolds.get_manifold(&pair) {
			manifold.inherit_impulses(old, PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ);
		}
		slot.manifold = Some(manifold);
	}
}
