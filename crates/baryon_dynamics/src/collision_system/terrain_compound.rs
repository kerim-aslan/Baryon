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

#[inline]
fn compute_local_bounding_sphere(shape: &Shape, local_aabb: &Aabb, pose_conv: &Pose, pose_target: &Pose) -> (Vec3, f32) {
	let inv_rot = pose_target.orientation.conjugate();
	match shape {
		Shape::Sphere { radius } => (inv_rot * (pose_conv.position - pose_target.position), *radius),
		_ => {
			let center_world = pose_conv.transform_point(local_aabb.center());
			(
				inv_rot * (center_world - pose_target.position),
				local_aabb.half_extents().length(),
			)
		}
	}
}

/// Ericson branch-minimal closest point on triangle `(a, b, c)` to query point `p`.
#[inline]
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
	let ab = b - a;
	let ac = c - a;
	let ap = p - a;
	let d1 = ab.dot(ap);
	let d2 = ac.dot(ap);
	if d1 <= 0.0 && d2 <= 0.0 {
		return a;
	}

	let bp = p - b;
	let d3 = ab.dot(bp);
	let d4 = ac.dot(bp);
	if d3 >= 0.0 && d4 <= d3 {
		return b;
	}

	let vc = d1 * d4 - d3 * d2;
	if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
		let v = d1 / (d1 - d3);
		return a + ab * v;
	}

	let cp = p - c;
	let d5 = ab.dot(cp);
	let d6 = ac.dot(cp);
	if d6 >= 0.0 && d5 <= d6 {
		return c;
	}

	let vb = d5 * d2 - d1 * d6;
	if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
		let w = d2 / (d2 - d6);
		return a + ac * w;
	}

	let va = d3 * d6 - d5 * d4;
	if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
		let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
		return b + (c - b) * w;
	}

	let denom = 1.0 / (va + vb + vc);
	let v = vb * denom;
	let w = vc * denom;
	a + ab * v + ac * w
}

/// Ericson closest points between segments `(p1, q1)` and `(p2, q2)`.
#[inline]
fn closest_points_segment_segment(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
	let d1 = q1 - p1;
	let d2 = q2 - p2;
	let r = p1 - p2;
	let a = d1.length_squared();
	let e = d2.length_squared();
	let f = d2.dot(r);

	let (s, t) = if a <= 1e-12 && e <= 1e-12 {
		(0.0, 0.0)
	} else if a <= 1e-12 {
		(0.0, (f / e).clamp(0.0, 1.0))
	} else {
		let c = d1.dot(r);
		if e <= 1e-12 {
			((-c / a).clamp(0.0, 1.0), 0.0)
		} else {
			let b = d1.dot(d2);
			let denom = a * e - b * b;
			let mut s = if denom != 0.0 {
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

/// Closest points between segment `(p0, p1)` and triangle `(a, b, c)`, plus whether the segment pierces the interior.
#[inline]
fn closest_point_segment_triangle(p0: Vec3, p1: Vec3, a: Vec3, b: Vec3, c: Vec3, tri_n: Vec3) -> (Vec3, Vec3, bool) {
	let d0 = (p0 - a).dot(tri_n);
	let d1 = (p1 - a).dot(tri_n);
	if ((d0 <= 0.0 && d1 >= 0.0) || (d0 >= 0.0 && d1 <= 0.0)) && (d0 - d1).abs() > 1e-12 {
		let t = (d0 / (d0 - d1)).clamp(0.0, 1.0);
		let hit = p0 + (p1 - p0) * t;
		let q = closest_point_on_triangle(hit, a, b, c);
		if (hit - q).length_squared() <= 1e-10 {
			return (hit, q, true);
		}
	}

	let q0 = closest_point_on_triangle(p0, a, b, c);
	let mut best_seg = p0;
	let mut best_tri = q0;
	let mut best_d2 = (p0 - q0).length_squared();

	let q1 = closest_point_on_triangle(p1, a, b, c);
	let d2_1 = (p1 - q1).length_squared();
	if d2_1 < best_d2 {
		best_d2 = d2_1;
		best_seg = p1;
		best_tri = q1;
	}

	for (ea, eb) in [(a, b), (b, c), (c, a)] {
		let (sp, tp) = closest_points_segment_segment(p0, p1, ea, eb);
		let d2 = (sp - tp).length_squared();
		if d2 < best_d2 {
			best_d2 = d2;
			best_seg = sp;
			best_tri = tp;
		}
	}

	(best_seg, best_tri, false)
}

#[inline]
fn prepare_triangle_manifold(
	h_conv: BodyHandle,
	h_tri_owner: BodyHandle,
	is_trigger: bool,
	current_normal: Vec3,
	penetration: f32,
	slot: &mut PairContactSlot,
) -> &mut ContactManifold {
	if penetration > PhysicsConstants::WAKE_PENETRATION_THRESHOLD {
		slot.mark_wake(h_conv, h_tri_owner);
	}
	let inserted = slot.manifold.is_none();
	let manifold = slot
		.manifold
		.get_or_insert_with(|| ContactManifold::new(h_conv, h_tri_owner));
	manifold.is_trigger_pair = is_trigger;
	if !inserted
		&& manifold.contact_count > 0
		&& manifold.normal.dot(current_normal) < PhysicsConstants::MANIFOLD_NORMAL_ALIGNMENT_THRESHOLD
	{
		manifold.contact_count = 0;
	}
	manifold
}

#[allow(clippy::too_many_arguments)]
fn accumulate_sphere_triangle_contact(
	h_conv: BodyHandle,
	h_tri_owner: BodyHandle,
	pose_conv: &Pose,
	pose_tri_owner: &Pose,
	is_trigger: bool,
	sphere_center_local: Vec3,
	radius: f32,
	tri: &Triangle,
	active_edges: u8,
	slot: &mut PairContactSlot,
) {
	let e1 = tri.v1 - tri.v0;
	let e2 = tri.v2 - tri.v0;
	let n = e1.cross(e2);
	let n_len_sq = n.length_squared();
	if n_len_sq <= 1e-12 {
		return;
	}
	let plane_d = (sphere_center_local - tri.v0).dot(n);
	let radius_sq = radius * radius;
	if plane_d * plane_d > radius_sq * n_len_sq {
		return;
	}

	let q_local = closest_point_on_triangle(sphere_center_local, tri.v0, tri.v1, tri.v2);
	let diff_local = sphere_center_local - q_local;
	let dist_sq = diff_local.length_squared();
	if dist_sq >= radius_sq {
		return;
	}

	let dist = dist_sq.sqrt();
	let raw_penetration = radius - dist;
	let raw_normal_local = if dist > 1e-6 {
		diff_local / dist
	} else {
		n / n_len_sq.sqrt()
	};
	let raw_normal = pose_tri_owner.orientation * raw_normal_local;
	let raw_world_pt = pose_tri_owner.transform_point(q_local);
	let current_normal =
		NarrowPhase::filter_triangle_contact_normal(tri, pose_tri_owner, active_edges, raw_world_pt, raw_normal);

	let mut contact_world_pt = raw_world_pt;
	let mut contact_pen = raw_penetration;
	if current_normal.dot(raw_normal) < 0.999 {
		let v0_w = pose_tri_owner.transform_point(tri.v0);
		let pole = pose_conv.position - current_normal * radius;
		let plane_pen = (v0_w - pole).dot(current_normal);
		if plane_pen > 0.0 {
			contact_world_pt = pole + current_normal * (plane_pen * 0.5);
			contact_pen = plane_pen;
		}
	}

	let manifold = prepare_triangle_manifold(h_conv, h_tri_owner, is_trigger, current_normal, contact_pen, slot);
	if contact_pen > manifold.penetration || manifold.contact_count == 0 {
		manifold.normal = current_normal;
		manifold.penetration = contact_pen;
		manifold.compute_tangents();
	}
	manifold.add_contact(make_surface_contact(
		contact_world_pt,
		current_normal,
		contact_pen,
		pose_conv,
		pose_tri_owner,
		1,
	));
}

#[allow(clippy::too_many_arguments)]
fn accumulate_triangle_contact(
	h_conv: BodyHandle,
	h_tri_owner: BodyHandle,
	shape_conv: &Shape,
	pose_conv: &Pose,
	pose_tri_owner: &Pose,
	is_trigger: bool,
	center_local: Vec3,
	radius_sq: f32,
	tri: &Triangle,
	active_edges: u8,
	slot: &mut PairContactSlot,
) {
	let e1 = tri.v1 - tri.v0;
	let e2 = tri.v2 - tri.v0;
	let n = e1.cross(e2);
	let n_len_sq = n.length_squared();
	if n_len_sq <= 1e-12 {
		return;
	}
	let plane_d = (center_local - tri.v0).dot(n);
	if plane_d * plane_d > radius_sq * n_len_sq {
		return;
	}

	let tri_shape = Shape::Triangle(*tri);
	let Some(simplex) = NarrowPhase::gjk(shape_conv, pose_conv, &tri_shape, pose_tri_owner) else {
		return;
	};
	let info = NarrowPhase::epa(&simplex, shape_conv, pose_conv, &tri_shape, pose_tri_owner);
	if !info.has_collision {
		return;
	}

	// Voronoi-region + Active-Edge internal-edge normal filtering (eliminates ghost collisions).
	let raw_normal = -info.normal;
	let current_normal =
		NarrowPhase::filter_triangle_contact_normal(tri, pose_tri_owner, active_edges, info.contact_point, raw_normal);

	let mut contact_world_pt = info.contact_point;
	let mut contact_pen = info.penetration;
	if current_normal.dot(raw_normal) < 0.999 {
		let v0_w = pose_tri_owner.transform_point(tri.v0);
		let pole = shape_conv.support_point(pose_conv, -current_normal);
		let plane_pen = (v0_w - pole).dot(current_normal);
		if plane_pen > 0.0 {
			contact_world_pt = pole + current_normal * (plane_pen * 0.5);
			contact_pen = plane_pen;
		}
	}

	let manifold = prepare_triangle_manifold(h_conv, h_tri_owner, is_trigger, current_normal, info.penetration, slot);
	if contact_pen > manifold.penetration || manifold.contact_count == 0 {
		manifold.normal = current_normal;
		manifold.penetration = contact_pen;
		manifold.compute_tangents();
	}

	NarrowPhase::build_clipped_manifold(
		ClippedManifoldQuery {
			shape_a: shape_conv,
			pose_a: pose_conv,
			shape_b: &tri_shape,
			pose_b: pose_tri_owner,
			normal_b_to_a: current_normal,
			fallback_point: contact_world_pt,
			fallback_penetration: contact_pen,
		},
		manifold,
	);
}

#[allow(clippy::too_many_arguments)]
fn accumulate_capsule_triangle_contact(
	h_conv: BodyHandle,
	h_tri_owner: BodyHandle,
	shape_conv: &Shape,
	pose_conv: &Pose,
	pose_tri_owner: &Pose,
	is_trigger: bool,
	p0_local: Vec3,
	p1_local: Vec3,
	center_local: Vec3,
	bound_radius_sq: f32,
	radius: f32,
	tri: &Triangle,
	active_edges: u8,
	slot: &mut PairContactSlot,
) {
	let e1 = tri.v1 - tri.v0;
	let e2 = tri.v2 - tri.v0;
	let n = e1.cross(e2);
	let n_len_sq = n.length_squared();
	if n_len_sq <= 1e-12 {
		return;
	}
	let d0 = (p0_local - tri.v0).dot(n);
	let d1 = (p1_local - tri.v0).dot(n);
	let radius_sq = radius * radius;
	if d0 > 0.0 && d1 > 0.0 {
		let min_d = d0.min(d1);
		if min_d * min_d > radius_sq * n_len_sq {
			return;
		}
	} else if d0 < 0.0 && d1 < 0.0 {
		let min_d = (-d0).min(-d1);
		if min_d * min_d > radius_sq * n_len_sq {
			return;
		}
	}

	let (seg_pt, tri_pt, intersects_interior) =
		closest_point_segment_triangle(p0_local, p1_local, tri.v0, tri.v1, tri.v2, n);
	if intersects_interior {
		accumulate_triangle_contact(
			h_conv,
			h_tri_owner,
			shape_conv,
			pose_conv,
			pose_tri_owner,
			is_trigger,
			center_local,
			bound_radius_sq,
			tri,
			active_edges,
			slot,
		);
		return;
	}

	let diff_local = seg_pt - tri_pt;
	let dist_sq = diff_local.length_squared();
	let radius_tol = radius + 1e-5;
	if dist_sq > radius_tol * radius_tol {
		return;
	}

	let dist = dist_sq.sqrt();
	let raw_penetration = (radius - dist).max(0.0);
	let raw_normal_local = if dist > 1e-6 {
		diff_local / dist
	} else {
		let n_unit = n / n_len_sq.sqrt();
		if (d0 + d1) < 0.0 { -n_unit } else { n_unit }
	};
	let raw_normal = pose_tri_owner.orientation * raw_normal_local;
	let raw_world_pt = pose_tri_owner.transform_point(tri_pt);
	let current_normal =
		NarrowPhase::filter_triangle_contact_normal(tri, pose_tri_owner, active_edges, raw_world_pt, raw_normal);

	let mut contact_world_pt = raw_world_pt;
	let mut contact_pen = raw_penetration;
	let seg_dir = p1_local - p0_local;
	let seg_len = seg_dir.length();
	if current_normal.dot(raw_normal) < 0.999 {
		let v0_w = pose_tri_owner.transform_point(tri.v0);
		let half_h = seg_len * 0.5;
		let axis_world = pose_conv.orientation * Vec3::Y;
		let pole = pose_conv.position
			+ axis_world * (if axis_world.dot(-current_normal) >= 0.0 { half_h } else { -half_h })
			- current_normal * radius;
		let plane_pen = (v0_w - pole).dot(current_normal);
		if plane_pen > 0.0 {
			contact_world_pt = pole + current_normal * (plane_pen * 0.5);
			contact_pen = plane_pen;
		}
	}

	let manifold = prepare_triangle_manifold(h_conv, h_tri_owner, is_trigger, current_normal, contact_pen, slot);
	if contact_pen > manifold.penetration || manifold.contact_count == 0 {
		manifold.normal = current_normal;
		manifold.penetration = contact_pen;
		manifold.compute_tangents();
	}
	manifold.add_contact(make_surface_contact(
		contact_world_pt,
		current_normal,
		contact_pen,
		pose_conv,
		pose_tri_owner,
		1,
	));

	// When the capsule spine is roughly parallel to the triangle face, emit endpoint contacts as well
	// so resting capsules retain a stable multi-point support footprint.
	if seg_len > 1e-6 && (seg_dir.dot(raw_normal_local) / seg_len).abs() < 0.25 {
		for (ep_idx, &ep_local) in [p0_local, p1_local].iter().enumerate() {
			let q_ep = closest_point_on_triangle(ep_local, tri.v0, tri.v1, tri.v2);
			let d_ep = ep_local - q_ep;
			let d2_ep = d_ep.length_squared();
			if d2_ep < radius_sq {
				let pen_ep = radius - d2_ep.sqrt();
				let wpt_ep = pose_tri_owner.transform_point(q_ep);
				let n_ep = NarrowPhase::filter_triangle_contact_normal(
					tri,
					pose_tri_owner,
					active_edges,
					wpt_ep,
					raw_normal,
				);
				manifold.add_contact(make_surface_contact(
					wpt_ep,
					n_ep,
					pen_ep,
					pose_conv,
					pose_tri_owner,
					(ep_idx as u64) + 2,
				));
			}
		}
	}
}

#[inline]
fn deferred_edge_test(
	raw_pen: f32,
	len_sq: f32,
	center_sum: f32,
	best_pen: &mut f32,
	best_is_face: &mut bool,
	best_axis_local: &mut Vec3,
	axis_raw: Vec3,
) -> bool {
	const TOUCH_EPS: f32 = 1e-5;
	if raw_pen < 0.0 && raw_pen * raw_pen > (TOUCH_EPS * TOUCH_EPS) * len_sq {
		return false;
	}
	if raw_pen >= 0.0 {
		let target = if *best_is_face {
			(*best_pen - 1e-4) / 1.005
		} else {
			*best_pen - 1e-5
		};
		if target <= 0.0 || raw_pen * raw_pen >= (target * target) * len_sq {
			return true;
		}
	}
	let inv_len = len_sq.sqrt().recip();
	let pen = raw_pen * inv_len;
	let thresh = if *best_is_face { pen * 1.005 + 1e-4 } else { pen + 1e-5 };
	if thresh < *best_pen {
		*best_pen = pen;
		*best_is_face = false;
		let u = axis_raw * inv_len;
		*best_axis_local = if center_sum > 0.0 { -u } else { u };
	}
	true
}

#[allow(clippy::too_many_arguments)]
fn accumulate_box_triangle_contact(
	h_conv: BodyHandle,
	h_tri_owner: BodyHandle,
	shape_conv: &Shape,
	pose_conv: &Pose,
	pose_tri_owner: &Pose,
	is_trigger: bool,
	center_local: Vec3,
	radius_sq: f32,
	half_extents: Vec3,
	mesh_to_box_rot: baryon_math::Quat,
	mesh_to_box_pos: Vec3,
	tri: &Triangle,
	active_edges: u8,
	slot: &mut PairContactSlot,
) {
	let e1 = tri.v1 - tri.v0;
	let e2 = tri.v2 - tri.v0;
	let n = e1.cross(e2);
	let n_len_sq = n.length_squared();
	if n_len_sq <= 1e-12 {
		return;
	}
	let plane_d = (center_local - tri.v0).dot(n);
	if plane_d * plane_d > radius_sq * n_len_sq {
		return;
	}

	let a = mesh_to_box_rot * tri.v0 + mesh_to_box_pos;
	let b = mesh_to_box_rot * tri.v1 + mesh_to_box_pos;
	let c = mesh_to_box_rot * tri.v2 + mesh_to_box_pos;

	const TOUCH_EPS: f32 = 1e-5;
	let min_x = a.x.min(b.x).min(c.x);
	let max_x = a.x.max(b.x).max(c.x);
	if min_x > half_extents.x + TOUCH_EPS || max_x < -half_extents.x - TOUCH_EPS {
		return;
	}
	let min_y = a.y.min(b.y).min(c.y);
	let max_y = a.y.max(b.y).max(c.y);
	if min_y > half_extents.y + TOUCH_EPS || max_y < -half_extents.y - TOUCH_EPS {
		return;
	}
	let min_z = a.z.min(b.z).min(c.z);
	let max_z = a.z.max(b.z).max(c.z);
	if min_z > half_extents.z + TOUCH_EPS || max_z < -half_extents.z - TOUCH_EPS {
		return;
	}

	// 1. Triangle face normal in box-local space.
	let tri_n_loc = (b - a).cross(c - a);
	let tri_n_len_sq = tri_n_loc.length_squared();
	if tri_n_len_sq <= 1e-12 {
		return;
	}
	let tri_n = tri_n_loc / tri_n_len_sq.sqrt();
	let tri_d = tri_n.dot(a);
	let box_r_tri = half_extents.x * tri_n.x.abs()
		+ half_extents.y * tri_n.y.abs()
		+ half_extents.z * tri_n.z.abs();
	let mut best_pen = box_r_tri - tri_d.abs();
	if best_pen < -TOUCH_EPS {
		return;
	}
	let mut best_axis_local = if tri_d > 0.0 { -tri_n } else { tri_n };
	let mut best_is_face = true;

	// 2. Box face axes (X, Y, Z).
	let box_axes = [
		(min_x, max_x, half_extents.x, Vec3::X),
		(min_y, max_y, half_extents.y, Vec3::Y),
		(min_z, max_z, half_extents.z, Vec3::Z),
	];
	for (tmin, tmax, h_i, axis) in box_axes {
		let pen = (h_i - tmin).min(tmax + h_i);
		if pen < -TOUCH_EPS {
			return;
		}
		if pen + 1e-5 < best_pen {
			best_pen = pen;
			best_axis_local = if (tmin + tmax) > 0.0 { -axis } else { axis };
		}
	}

	// 3. Nine edge cross-product axes: tri_edge x box_axis (sqrt deferred until surviving bound check).
	let edges = [b - a, c - b, a - c];
	for e in edges {
		// e x X = (0, e.z, -e.y)
		let len_sq_x = e.z * e.z + e.y * e.y;
		if len_sq_x > 1e-10 {
			let pa = a.y * e.z - a.z * e.y;
			let pb = b.y * e.z - b.z * e.y;
			let pc = c.y * e.z - c.z * e.y;
			let tmin = pa.min(pb).min(pc);
			let tmax = pa.max(pb).max(pc);
			let r = half_extents.y * e.z.abs() + half_extents.z * e.y.abs();
			let raw_pen = (r - tmin).min(tmax + r);
			if !deferred_edge_test(
				raw_pen,
				len_sq_x,
				tmin + tmax,
				&mut best_pen,
				&mut best_is_face,
				&mut best_axis_local,
				Vec3::new(0.0, e.z, -e.y),
			) {
				return;
			}
		}

		// e x Y = (-e.z, 0, e.x)
		let len_sq_y = e.z * e.z + e.x * e.x;
		if len_sq_y > 1e-10 {
			let pa = -a.x * e.z + a.z * e.x;
			let pb = -b.x * e.z + b.z * e.x;
			let pc = -c.x * e.z + c.z * e.x;
			let tmin = pa.min(pb).min(pc);
			let tmax = pa.max(pb).max(pc);
			let r = half_extents.x * e.z.abs() + half_extents.z * e.x.abs();
			let raw_pen = (r - tmin).min(tmax + r);
			if !deferred_edge_test(
				raw_pen,
				len_sq_y,
				tmin + tmax,
				&mut best_pen,
				&mut best_is_face,
				&mut best_axis_local,
				Vec3::new(-e.z, 0.0, e.x),
			) {
				return;
			}
		}

		// e x Z = (e.y, -e.x, 0)
		let len_sq_z = e.y * e.y + e.x * e.x;
		if len_sq_z > 1e-10 {
			let pa = a.x * e.y - a.y * e.x;
			let pb = b.x * e.y - b.y * e.x;
			let pc = c.x * e.y - c.y * e.x;
			let tmin = pa.min(pb).min(pc);
			let tmax = pa.max(pb).max(pc);
			let r = half_extents.x * e.y.abs() + half_extents.y * e.x.abs();
			let raw_pen = (r - tmin).min(tmax + r);
			if !deferred_edge_test(
				raw_pen,
				len_sq_z,
				tmin + tmax,
				&mut best_pen,
				&mut best_is_face,
				&mut best_axis_local,
				Vec3::new(e.y, -e.x, 0.0),
			) {
				return;
			}
		}
	}
	best_pen = best_pen.max(0.0);

	let raw_normal = pose_conv.orientation * best_axis_local;
	let support_local = Vec3::new(
		if best_axis_local.x > 0.0 { -half_extents.x } else { half_extents.x },
		if best_axis_local.y > 0.0 { -half_extents.y } else { half_extents.y },
		if best_axis_local.z > 0.0 { -half_extents.z } else { half_extents.z },
	);
	let raw_pole = pose_conv.transform_point(support_local);
	let mut contact_world_pt = raw_pole + raw_normal * (best_pen * 0.5);
	let mut contact_pen = best_pen;

	let current_normal =
		NarrowPhase::filter_triangle_contact_normal(tri, pose_tri_owner, active_edges, contact_world_pt, raw_normal);
	if current_normal.dot(raw_normal) < 0.999 {
		let v0_w = pose_tri_owner.transform_point(tri.v0);
		let pole = shape_conv.support_point(pose_conv, -current_normal);
		let plane_pen = (v0_w - pole).dot(current_normal);
		if plane_pen > 0.0 {
			contact_world_pt = pole + current_normal * (plane_pen * 0.5);
			contact_pen = plane_pen;
		}
	}

	let manifold = prepare_triangle_manifold(h_conv, h_tri_owner, is_trigger, current_normal, best_pen, slot);
	if contact_pen > manifold.penetration || manifold.contact_count == 0 {
		manifold.normal = current_normal;
		manifold.penetration = contact_pen;
		manifold.compute_tangents();
	}

	let tri_shape = Shape::Triangle(*tri);
	NarrowPhase::build_clipped_manifold(
		ClippedManifoldQuery {
			shape_a: shape_conv,
			pose_a: pose_conv,
			shape_b: &tri_shape,
			pose_b: pose_tri_owner,
			normal_b_to_a: current_normal,
			fallback_point: contact_world_pt,
			fallback_penetration: contact_pen,
		},
		manifold,
	);
}

#[allow(clippy::too_many_arguments)]
fn dispatch_convex_vs_terrain_query(
	h_conv: BodyHandle,
	h_tri_owner: BodyHandle,
	shape_conv: &Shape,
	local_aabb_conv: &Aabb,
	pose_conv: &Pose,
	pose_tri_owner: &Pose,
	is_trigger: bool,
	query_aabb: &Aabb,
	query_fn: impl FnOnce(&Aabb, &mut dyn FnMut(&Triangle, u8)),
	slot: &mut PairContactSlot,
) {
	let (center_local, bound_radius) = compute_local_bounding_sphere(shape_conv, local_aabb_conv, pose_conv, pose_tri_owner);
	match *shape_conv {
		Shape::Sphere { radius } => {
			let mut cb = |tri: &Triangle, active_edges: u8| {
				accumulate_sphere_triangle_contact(
					h_conv,
					h_tri_owner,
					pose_conv,
					pose_tri_owner,
					is_trigger,
					center_local,
					radius,
					tri,
					active_edges,
					slot,
				);
			};
			query_fn(query_aabb, &mut cb);
		}
		Shape::Capsule { radius, height } => {
			let inv_t_rot = pose_tri_owner.orientation.conjugate();
			let axis_world = pose_conv.orientation * Vec3::Y;
			let half_axis = axis_world * (height * 0.5);
			let p0_local = inv_t_rot * ((pose_conv.position - half_axis) - pose_tri_owner.position);
			let p1_local = inv_t_rot * ((pose_conv.position + half_axis) - pose_tri_owner.position);
			let radius_sq = bound_radius * bound_radius;
			let mut cb = |tri: &Triangle, active_edges: u8| {
				accumulate_capsule_triangle_contact(
					h_conv,
					h_tri_owner,
					shape_conv,
					pose_conv,
					pose_tri_owner,
					is_trigger,
					p0_local,
					p1_local,
					center_local,
					radius_sq,
					radius,
					tri,
					active_edges,
					slot,
				);
			};
			query_fn(query_aabb, &mut cb);
		}
		Shape::Box { half_extents } => {
			let inv_box_rot = pose_conv.orientation.conjugate();
			let t_to_box_rot = inv_box_rot * pose_tri_owner.orientation;
			let t_to_box_pos = inv_box_rot * (pose_tri_owner.position - pose_conv.position);
			let radius_sq = bound_radius * bound_radius;
			let mut cb = |tri: &Triangle, active_edges: u8| {
				accumulate_box_triangle_contact(
					h_conv,
					h_tri_owner,
					shape_conv,
					pose_conv,
					pose_tri_owner,
					is_trigger,
					center_local,
					radius_sq,
					half_extents,
					t_to_box_rot,
					t_to_box_pos,
					tri,
					active_edges,
					slot,
				);
			};
			query_fn(query_aabb, &mut cb);
		}
		_ => {
			let radius_sq = bound_radius * bound_radius;
			let mut cb = |tri: &Triangle, active_edges: u8| {
				accumulate_triangle_contact(
					h_conv,
					h_tri_owner,
					shape_conv,
					pose_conv,
					pose_tri_owner,
					is_trigger,
					center_local,
					radius_sq,
					tri,
					active_edges,
					slot,
				);
			};
			query_fn(query_aabb, &mut cb);
		}
	}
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
		compute_tight_local_query_aabb(&body_conv.collider.local_aabb, body_conv.pose, body_mesh.pose, 0.01);
	let is_trigger = body_conv.collider.is_trigger || body_mesh.collider.is_trigger;
	dispatch_convex_vs_terrain_query(
		h_conv,
		h_mesh,
		&body_conv.collider.shape,
		&body_conv.collider.local_aabb,
		body_conv.pose,
		body_mesh.pose,
		is_trigger,
		&query_aabb,
		|q, cb| mesh.query_triangles_with_edges(q, cb),
		slot,
	);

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
	let query_aabb = compute_tight_local_query_aabb(&body_conv.collider.local_aabb, body_conv.pose, body_hf.pose, 0.01);
	let is_trigger = body_conv.collider.is_trigger || body_hf.collider.is_trigger;
	dispatch_convex_vs_terrain_query(
		h_conv,
		h_hf,
		&body_conv.collider.shape,
		&body_conv.collider.local_aabb,
		body_conv.pose,
		body_hf.pose,
		is_trigger,
		&query_aabb,
		|q, cb| hf.query_triangles_with_edges(q, cb),
		slot,
	);

	if let (Some(manifold), Some(old)) = (&mut slot.manifold, old_manifolds.get_manifold(&pair)) {
		manifold.inherit_impulses(old, PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ);
	}
}

const COMPOUND_SUB_STACK_CAP: usize = 32;
const COMPOUND_CONTACT_STACK_CAP: usize = 32;

struct CompoundSubList<'a> {
	stack: [(&'a Shape, Pose, Aabb, Aabb); COMPOUND_SUB_STACK_CAP],
	len: usize,
	overflow: Option<Vec<(&'a Shape, Pose, Aabb, Aabb)>>,
}

impl<'a> CompoundSubList<'a> {
	fn new(dummy_shape: &'a Shape) -> Self {
		Self {
			stack: [(dummy_shape, Pose::IDENTITY, Aabb::ZERO, Aabb::ZERO); COMPOUND_SUB_STACK_CAP],
			len: 0,
			overflow: None,
		}
	}

	fn push(&mut self, item: (&'a Shape, Pose, Aabb, Aabb)) {
		if let Some(ref mut v) = self.overflow {
			v.push(item);
		} else if self.len < COMPOUND_SUB_STACK_CAP {
			self.stack[self.len] = item;
			self.len += 1;
		} else {
			let mut v = Vec::with_capacity(COMPOUND_SUB_STACK_CAP * 2);
			v.extend_from_slice(&self.stack);
			v.push(item);
			self.overflow = Some(v);
		}
	}

	fn as_slice(&self) -> &[(&'a Shape, Pose, Aabb, Aabb)] {
		if let Some(ref v) = self.overflow {
			v.as_slice()
		} else {
			&self.stack[..self.len]
		}
	}
}

struct CompoundContactList {
	stack: [ContactPoint; COMPOUND_CONTACT_STACK_CAP],
	len: usize,
	overflow: Option<Vec<ContactPoint>>,
}

impl CompoundContactList {
	fn new() -> Self {
		Self {
			stack: [ContactPoint::default(); COMPOUND_CONTACT_STACK_CAP],
			len: 0,
			overflow: None,
		}
	}

	fn push(&mut self, cp: ContactPoint) {
		if let Some(ref mut v) = self.overflow {
			v.push(cp);
		} else if self.len < COMPOUND_CONTACT_STACK_CAP {
			self.stack[self.len] = cp;
			self.len += 1;
		} else {
			let mut v = Vec::with_capacity(COMPOUND_CONTACT_STACK_CAP * 2);
			v.extend_from_slice(&self.stack);
			v.push(cp);
			self.overflow = Some(v);
		}
	}

	fn is_empty(&self) -> bool {
		self.len == 0 && self.overflow.as_ref().is_none_or(Vec::is_empty)
	}

	fn as_slice(&self) -> &[ContactPoint] {
		if let Some(ref v) = self.overflow {
			v.as_slice()
		} else {
			&self.stack[..self.len]
		}
	}
}

fn flatten_compound<'a>(shape: &'a Shape, pose: Pose, out: &mut CompoundSubList<'a>) {
	if let Shape::Compound(children) = shape {
		for c in children.iter() {
			flatten_compound(&c.shape, pose.compose(&c.local_pose), out);
		}
	} else {
		let local_aabb = shape.compute_local_aabb();
		let world_aabb = local_aabb.transform_by_pose(&pose);
		out.push((shape, pose, local_aabb, world_aabb));
	}
}

#[allow(clippy::too_many_lines)]
pub(super) fn process_compound_collision<M: ManifoldLookup>(
	pair: BodyPairKey,
	body_a: BodyView<'_>,
	body_b: BodyView<'_>,
	old_manifolds: &M,
	slot: &mut PairContactSlot,
) {
	let mut list_a = CompoundSubList::new(&body_a.collider.shape);
	flatten_compound(&body_a.collider.shape, *body_a.pose, &mut list_a);

	let mut list_b = CompoundSubList::new(&body_b.collider.shape);
	flatten_compound(&body_b.collider.shape, *body_b.pose, &mut list_b);

	let sub_a = list_a.as_slice();
	let sub_b = list_b.as_slice();
	if sub_a.is_empty() || sub_b.is_empty() {
		return;
	}

	let mut accumulated = CompoundContactList::new();
	let mut best_normal = Vec3::ZERO;
	let mut max_pen = -1.0_f32;
	let mut has_any = false;
	let is_trigger = body_a.collider.is_trigger || body_b.collider.is_trigger;

	for (idx_a, &(sa, ref pa, ref local_aabb_a, ref aabb_a)) in sub_a.iter().enumerate() {
		for (idx_b, &(sb, ref pb, ref local_aabb_b, ref aabb_b)) in sub_b.iter().enumerate() {
			if !aabb_a.intersects(aabb_b) {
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
						for cp in &m.contacts[..m.contact_count as usize] {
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
				(Shape::Capsule { radius: rc, height }, Shape::Sphere { radius: rs }) => {
					if let Some(info) = NarrowPhase::test_capsule_sphere(*rc, *height, pa, *rs, pb) {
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
				(Shape::Sphere { radius: rs }, Shape::Capsule { radius: rc, height }) => {
					if let Some(info) = NarrowPhase::test_capsule_sphere(*rc, *height, pb, *rs, pa) {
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
				(Shape::Capsule { radius: ra, height: ha }, Shape::Capsule { radius: rb, height: hb }) => {
					if let Some(info) = NarrowPhase::test_capsule_capsule(*ra, *ha, pa, *rb, *hb, pb) {
						has_any = true;
						let mut sub_m = ContactManifold::new(pair.0, pair.1);
						sub_m.normal = info.normal;
						NarrowPhase::build_clipped_manifold(
							ClippedManifoldQuery {
								shape_a: sa,
								pose_a: pa,
								shape_b: sb,
								pose_b: pb,
								normal_b_to_a: info.normal,
								fallback_point: info.contact_point,
								fallback_penetration: info.penetration,
							},
							&mut sub_m,
						);
						if info.penetration > max_pen {
							max_pen = info.penetration;
							best_normal = info.normal;
						}
						for cp in &sub_m.contacts[..sub_m.contact_count as usize] {
							accumulated.push(make_surface_contact(
								cp.world_position,
								info.normal,
								cp.penetration,
								body_a.pose,
								body_b.pose,
								sub_fid_base | (cp.feature_id & 0xFF_FFFF),
							));
						}
					}
				}
				(Shape::Capsule { radius, height }, Shape::Box { half_extents }) => {
					if let Some(info) = NarrowPhase::test_capsule_box(*radius, *height, pa, *half_extents, pb) {
						has_any = true;
						let mut sub_m = ContactManifold::new(pair.0, pair.1);
						sub_m.normal = info.normal;
						NarrowPhase::build_clipped_manifold(
							ClippedManifoldQuery {
								shape_a: sa,
								pose_a: pa,
								shape_b: sb,
								pose_b: pb,
								normal_b_to_a: info.normal,
								fallback_point: info.contact_point,
								fallback_penetration: info.penetration,
							},
							&mut sub_m,
						);
						if info.penetration > max_pen {
							max_pen = info.penetration;
							best_normal = info.normal;
						}
						for cp in &sub_m.contacts[..sub_m.contact_count as usize] {
							accumulated.push(make_surface_contact(
								cp.world_position,
								info.normal,
								cp.penetration,
								body_a.pose,
								body_b.pose,
								sub_fid_base | (cp.feature_id & 0xFF_FFFF),
							));
						}
					}
				}
				(Shape::Box { half_extents }, Shape::Capsule { radius, height }) => {
					if let Some(mut info) = NarrowPhase::test_capsule_box(*radius, *height, pb, *half_extents, pa) {
						info.normal = -info.normal;
						has_any = true;
						let mut sub_m = ContactManifold::new(pair.0, pair.1);
						sub_m.normal = info.normal;
						NarrowPhase::build_clipped_manifold(
							ClippedManifoldQuery {
								shape_a: sa,
								pose_a: pa,
								shape_b: sb,
								pose_b: pb,
								normal_b_to_a: info.normal,
								fallback_point: info.contact_point,
								fallback_penetration: info.penetration,
							},
							&mut sub_m,
						);
						if info.penetration > max_pen {
							max_pen = info.penetration;
							best_normal = info.normal;
						}
						for cp in &sub_m.contacts[..sub_m.contact_count as usize] {
							accumulated.push(make_surface_contact(
								cp.world_position,
								info.normal,
								cp.penetration,
								body_a.pose,
								body_b.pose,
								sub_fid_base | (cp.feature_id & 0xFF_FFFF),
							));
						}
					}
				}
				(Shape::StaticMesh(_) | Shape::Heightfield(_), Shape::StaticMesh(_) | Shape::Heightfield(_)) => {}
				(Shape::StaticMesh(mesh), other) | (other, Shape::StaticMesh(mesh)) => {
					let terrain_is_b = matches!(sb, Shape::StaticMesh(_));
					let (conv_pose, conv_local, terrain_pose) = if terrain_is_b {
						(pa, local_aabb_a, pb)
					} else {
						(pb, local_aabb_b, pa)
					};
					let query_aabb = compute_tight_local_query_aabb(conv_local, conv_pose, terrain_pose, 0.01);
					let mut sub_slot = PairContactSlot::new(pair);
					dispatch_convex_vs_terrain_query(
						pair.0,
						pair.1,
						other,
						conv_local,
						conv_pose,
						terrain_pose,
						is_trigger,
						&query_aabb,
						|q, cb| mesh.query_triangles_with_edges(q, cb),
						&mut sub_slot,
					);
					if let Some(sub_m) = sub_slot.manifold {
						has_any = true;
						let n_b_to_a = if terrain_is_b { sub_m.normal } else { -sub_m.normal };
						if sub_m.penetration > max_pen {
							max_pen = sub_m.penetration;
							best_normal = n_b_to_a;
						}
						for cp in &sub_m.contacts[..sub_m.contact_count as usize] {
							accumulated.push(make_surface_contact(
								cp.world_position,
								n_b_to_a,
								cp.penetration,
								body_a.pose,
								body_b.pose,
								sub_fid_base | (cp.feature_id & 0xFF_FFFF),
							));
						}
					}
				}
				(Shape::Heightfield(hf), other) | (other, Shape::Heightfield(hf)) => {
					let terrain_is_b = matches!(sb, Shape::Heightfield(_));
					let (conv_pose, conv_local, terrain_pose) = if terrain_is_b {
						(pa, local_aabb_a, pb)
					} else {
						(pb, local_aabb_b, pa)
					};
					let query_aabb = compute_tight_local_query_aabb(conv_local, conv_pose, terrain_pose, 0.01);
					let mut sub_slot = PairContactSlot::new(pair);
					dispatch_convex_vs_terrain_query(
						pair.0,
						pair.1,
						other,
						conv_local,
						conv_pose,
						terrain_pose,
						is_trigger,
						&query_aabb,
						|q, cb| hf.query_triangles_with_edges(q, cb),
						&mut sub_slot,
					);
					if let Some(sub_m) = sub_slot.manifold {
						has_any = true;
						let n_b_to_a = if terrain_is_b { sub_m.normal } else { -sub_m.normal };
						if sub_m.penetration > max_pen {
							max_pen = sub_m.penetration;
							best_normal = n_b_to_a;
						}
						for cp in &sub_m.contacts[..sub_m.contact_count as usize] {
							accumulated.push(make_surface_contact(
								cp.world_position,
								n_b_to_a,
								cp.penetration,
								body_a.pose,
								body_b.pose,
								sub_fid_base | (cp.feature_id & 0xFF_FFFF),
							));
						}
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
							for cp in &sub_m.contacts[..sub_m.contact_count as usize] {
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
		manifold.is_trigger_pair = is_trigger;
		manifold.normal = best_normal;
		manifold.penetration = max_pen;
		manifold.compute_tangents();
		manifold.reduce_contacts(accumulated.as_slice());
		if let Some(old) = old_manifolds.get_manifold(&pair) {
			manifold.inherit_impulses(old, PhysicsConstants::CONTACT_POINT_MATCH_RADIUS_SQ);
		}
		slot.manifold = Some(manifold);
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::body::{BodyDesc, BodyRecord};
	use crate::collision_system::ManifoldStore;
	use baryon_math::Quat;

	fn make_view(handle: BodyHandle, record: &BodyRecord) -> BodyView<'_> {
		BodyView {
			handle,
			pose: &record.pose,
			motion: record.motion,
			mass_props: record.mass_props,
			material: &record.material,
			collider: &record.collider,
			state: &record.state,
			linkage: None,
		}
	}

	#[test]
	fn analytic_box_and_capsule_triangle_match_gjk_epa() {
		let tri = Triangle::new(
			Vec3::new(-2.0, 0.0, -2.0),
			Vec3::new(0.0, 0.0, 2.0),
			Vec3::new(2.0, 0.0, -2.0),
		);
		let tri_pose = Pose::IDENTITY;
		let tri_rec = BodyRecord::from_desc(BodyDesc {
			pose: tri_pose,
			shape: Shape::Triangle(tri),
			body_type: baryon_core::BodyType::Static,
			..Default::default()
		})
		.unwrap();

		// Box face-on penetration
		let box_pose = Pose::new(
			Vec3::new(0.0, 0.42, -0.2),
			Quat::from_axis_angle(Vec3::Y, 0.35),
		);
		let box_rec = BodyRecord::from_desc(BodyDesc {
			pose: box_pose,
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
		let h_a = BodyHandle::default();
		let h_b = BodyHandle::default();
		let pair = BodyPairKey::new(h_a, h_b);
		let mut slot_analytic = PairContactSlot::new(pair);
		let mut slot_gjk = PairContactSlot::new(pair);
		let inv_box = box_pose.orientation.conjugate();
		accumulate_box_triangle_contact(
			h_a,
			h_b,
			&box_rec.collider.shape,
			&box_rec.pose,
			&tri_pose,
			false,
			box_pose.position,
			4.0,
			Vec3::splat(0.5),
			inv_box,
			inv_box * (-box_pose.position),
			&tri,
			0b111,
			&mut slot_analytic,
		);
		accumulate_triangle_contact(
			h_a,
			h_b,
			&box_rec.collider.shape,
			&box_rec.pose,
			&tri_pose,
			false,
			box_pose.position,
			4.0,
			&tri,
			0b111,
			&mut slot_gjk,
		);
		let ma = slot_analytic.manifold.expect("analytic box contact");
		let mg = slot_gjk.manifold.expect("gjk box contact");
		assert!((ma.normal.y - mg.normal.y).abs() < 1e-3);
		assert!((ma.penetration - mg.penetration).abs() < 1e-3);
		assert!(ma.contact_count >= 1);

		// Capsule edge/face penetration
		let cap_pose = Pose::new(
			Vec3::new(0.1, 0.72, -0.2),
			Quat::from_axis_angle(Vec3::Z, 0.4),
		);
		let cap_rec = BodyRecord::from_desc(BodyDesc {
			pose: cap_pose,
			shape: Shape::Capsule {
				radius: 0.35,
				height: 1.0,
			},
			mass: 1.0,
			..Default::default()
		})
		.unwrap();
		let axis = cap_pose.orientation * Vec3::Y * 0.5;
		let mut cap_analytic = PairContactSlot::new(pair);
		let mut cap_gjk = PairContactSlot::new(pair);
		accumulate_capsule_triangle_contact(
			h_a,
			h_b,
			&cap_rec.collider.shape,
			&cap_rec.pose,
			&tri_pose,
			false,
			cap_pose.position - axis,
			cap_pose.position + axis,
			cap_pose.position,
			4.0,
			0.35,
			&tri,
			0b111,
			&mut cap_analytic,
		);
		accumulate_triangle_contact(
			h_a,
			h_b,
			&cap_rec.collider.shape,
			&cap_rec.pose,
			&tri_pose,
			false,
			cap_pose.position,
			4.0,
			&tri,
			0b111,
			&mut cap_gjk,
		);
		let ca = cap_analytic.manifold.expect("analytic capsule contact");
		let cg = cap_gjk.manifold.expect("gjk capsule contact");
		assert!((ca.normal.dot(cg.normal) - 1.0).abs() < 1e-2);
		assert!((ca.penetration - cg.penetration).abs() < 1e-2);
		let _ = ManifoldStore::new();
		let _ = make_view(h_b, &tri_rec);
	}
}
