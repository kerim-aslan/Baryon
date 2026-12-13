// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::body::{BodyView, ColliderState};
use crate::joint::Joint;
use crate::storage::BodyStorage;
use crate::world::{ContactFilter, ContactFilterContext};
use baryon_collision::{DynamicBvh, NarrowPhase, Shape, Triangle};
use baryon_core::{BodyHandle, BodyPairKey, BodyState, BodyType, JointHandle, LockAxis, Motion, PhysicsConstants};
use baryon_math::{Aabb, Pose, Quat, Vec3, integrate_quat_delta, try_normalize_vec3};
use core::f32::consts::FRAC_PI_2;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use slotmap::{SecondaryMap, SlotMap};

#[cfg(feature = "parallel")]
const CCD_PAR_THRESHOLD: usize = 16;

#[inline]
fn passes_ccd_motion_threshold(st: &BodyState, mot: &Motion, collider: &ColliderState, delta_time: f32) -> bool {
	if !st.uses_ccd()
		|| st.is_sleeping()
		|| st.body_type != BodyType::Dynamic
		|| collider.is_trigger
		|| matches!(collider.shape, Shape::StaticMesh(_) | Shape::Heightfield(_))
	{
		return false;
	}
	let eff_lin = effective_linear_velocity(mot, st.locked_axes);
	let eff_ang = effective_angular_velocity(mot, st.locked_axes);
	let lin_sq = eff_lin.length_squared();
	let ang_sq = eff_ang.length_squared();
	if lin_sq < 1e-8 && ang_sq < 1e-8 {
		return false;
	}
	let local_aabb = collider.local_aabb;
	let min_half = local_aabb.half_extents().min_element().max(1e-3);
	let eff_rot_radius = if matches!(collider.shape, Shape::Sphere { .. }) {
		0.0
	} else {
		let rot_radius = local_aabb.min.abs().max(local_aabb.max.abs()).length();
		(rot_radius - min_half).max(0.0)
	};
	let motion_dist = (ang_sq.sqrt() * eff_rot_radius + lin_sq.sqrt()) * delta_time;
	let min_motion = if st.ccd_motion_threshold > 0.0 {
		st.ccd_motion_threshold
	} else {
		min_half * 0.75
	};
	motion_dist >= min_motion
}

#[derive(Debug)]
pub(crate) struct CcdUpdate {
	dense: usize,
	new_pos: Vec3,
	new_orientation: Quat,
	new_vel: Vec3,
}

#[inline]
fn effective_linear_velocity(motion: &Motion, locked: LockAxis) -> Vec3 {
	let mut v = motion.linear_velocity;
	if locked.contains(LockAxis::LINEAR_X) {
		v.x = 0.0;
	}
	if locked.contains(LockAxis::LINEAR_Y) {
		v.y = 0.0;
	}
	if locked.contains(LockAxis::LINEAR_Z) {
		v.z = 0.0;
	}
	v
}

#[inline]
fn effective_angular_velocity(motion: &Motion, locked: LockAxis) -> Vec3 {
	let mut w = motion.angular_velocity;
	if locked.contains(LockAxis::ANGULAR_X) {
		w.x = 0.0;
	}
	if locked.contains(LockAxis::ANGULAR_Y) {
		w.y = 0.0;
	}
	if locked.contains(LockAxis::ANGULAR_Z) {
		w.z = 0.0;
	}
	w
}

#[inline]
fn rotational_max_radius(shape: &Shape, local_pose: &Pose) -> f32 {
	if matches!(shape, Shape::Sphere { .. }) && local_pose.position.length_squared() < 1e-12 {
		return 0.0;
	}
	let aabb = shape.compute_local_aabb().transform_by_pose(local_pose);
	aabb.min.abs().max(aabb.max.abs()).length()
}

#[inline]
fn is_identity_pose(p: &Pose) -> bool {
	p.position.length_squared() < 1e-12 && p.orientation.abs_diff_eq(Quat::IDENTITY, 1e-6)
}

fn flatten_compound_local<'a>(shape: &'a Shape, local_pose: Pose, out: &mut Vec<(&'a Shape, Pose)>) {
	if let Shape::Compound(children) = shape {
		for c in children.iter() {
			flatten_compound_local(&c.shape, local_pose.compose(&c.local_pose), out);
		}
	} else {
		out.push((shape, local_pose));
	}
}

/// Smallest half-thickness of a convex shape, used as a tunneling-safe penetration budget.
#[inline]
fn min_half_thickness(shape: &Shape) -> f32 {
	shape.compute_local_aabb().half_extents().min_element().max(0.0)
}

/// Contact normal (A to B) from GJK witness points. When the witnesses coincide (exact
/// face-to-face touch), A is backed off along its incoming motion and the distance query is
/// repeated; if that still does not separate the pair (e.g. pure tangential sliding), the
/// normal is unknown and `None` is returned so the discrete solver keeps ownership.
#[inline]
fn touch_normal(sa: &Shape, pose_a: &Pose, sb: &Shape, pose_b: &Pose, p_a: Vec3, p_b: Vec3, rel_lin: Vec3) -> Option<Vec3> {
	if let Some(n) = try_normalize_vec3(p_b - p_a) {
		return Some(n);
	}
	let back = try_normalize_vec3(rel_lin)? * (-4.0 * PhysicsConstants::LINEAR_SLOP);
	let probe = Pose::new(pose_a.position + back, pose_a.orientation);
	let (_, qa, qb) = NarrowPhase::gjk_distance(sa, &probe, sb, pose_b);
	try_normalize_vec3(qb - qa)
}

/// For a pair already touching at `t = 0`, returns a clamped time of impact when the
/// closing motion along the contact normal over the remaining step would exceed a
/// penetration budget (half the thinner shape's thickness, floored at `LINEAR_SLOP`).
/// Returns `None` when the discrete solver can safely handle the contact.
#[inline]
fn initial_touch_limit(
	(sa, pose_a, r_max_a, ang_a): (&Shape, &Pose, f32, Vec3),
	(sb, pose_b, r_max_b, ang_b): (&Shape, &Pose, f32, Vec3),
	rel_lin: Vec3,
	(dist, p_a, p_b): (f32, Vec3, Vec3),
	max_closing: f32,
	time_of_impact: f32,
) -> Option<f32> {
	let budget = (0.5 * min_half_thickness(sa).min(min_half_thickness(sb))).max(PhysicsConstants::LINEAR_SLOP);
	// Cheap upper bound first: resting or slowly moving bodies never pay for EPA.
	if max_closing * time_of_impact <= budget {
		return None;
	}
	// Normal pointing from A to B, plus current penetration depth.
	let (normal_ab, pen0) = match NarrowPhase::gjk(sa, pose_a, sb, pose_b) {
		Some(simplex) => {
			let info = NarrowPhase::epa(&simplex, sa, pose_a, sb, pose_b);
			if info.has_collision && info.normal.is_finite() {
				(info.normal, info.penetration.max(0.0))
			} else {
				(touch_normal(sa, pose_a, sb, pose_b, p_a, p_b, rel_lin)?, 0.0)
			}
		}
		None => (touch_normal(sa, pose_a, sb, pose_b, p_a, p_b, rel_lin)?, -dist),
	};
	let lin_closing = rel_lin.dot(normal_ab);
	let rot_closing = ang_a.cross(normal_ab).length() * r_max_a + ang_b.cross(normal_ab).length() * r_max_b;
	let closing = lin_closing + rot_closing;
	if closing <= 1e-4 || lin_closing <= 0.0 {
		return None;
	}
	let room = (budget - pen0).max(0.0);
	if closing * time_of_impact <= room {
		return None;
	}
	Some((room / closing).min(time_of_impact))
}

#[inline]
fn shape_bounding_radius(shape: &Shape) -> f32 {
	match shape {
		Shape::Sphere { radius } => *radius,
		Shape::Box { half_extents } => half_extents.length(),
		Shape::Capsule { radius, height } => 0.5 * height + radius,
		Shape::Cylinder { radius, half_height } => radius.hypot(*half_height),
		Shape::Cone { radius, height } => (0.75 * height).max(radius.hypot(0.25 * height)),
		Shape::Triangle(t) => t.v0.length().max(t.v1.length()).max(t.v2.length()),
		Shape::ConvexHull { vertices } => vertices.iter().fold(0.0_f32, |acc, v| acc.max(v.length_squared())).sqrt(),
		_ => {
			let aabb = shape.compute_local_aabb();
			aabb.min.abs().max(aabb.max.abs()).length()
		}
	}
}

struct TriSlabHit {
	e0: Vec3,
	e1: Vec3,
	n_raw: Vec3,
	n_len_sq: f32,
	n_len: f32,
	d0_raw: f32,
	u_enter: f32,
	u_exit: f32,
}

#[inline]
fn swept_sphere_tri_slab(p0: Vec3, dp: Vec3, r_pad: f32, tri: &Triangle) -> Option<TriSlabHit> {
	let e0 = tri.v1 - tri.v0;
	let e1 = tri.v2 - tri.v0;
	let n_raw = e0.cross(e1);
	let n_len_sq = n_raw.length_squared();

	let (n_len, d0_raw, u_enter, u_exit) = if n_len_sq > 1e-20 {
		let n_len = n_len_sq.sqrt();
		let d0_raw = (p0 - tri.v0).dot(n_raw);
		let dd_raw = dp.dot(n_raw);
		let r_scaled = r_pad * n_len;
		if dd_raw.abs() > 1e-12 {
			let d1_raw = d0_raw + dd_raw;
			if (d0_raw > r_scaled && d1_raw > r_scaled) || (d0_raw < -r_scaled && d1_raw < -r_scaled) {
				return None;
			}
			let inv_dd = 1.0 / dd_raw;
			let u0 = (-r_scaled - d0_raw) * inv_dd;
			let u1 = (r_scaled - d0_raw) * inv_dd;
			let u_enter = u0.min(u1).max(0.0);
			let u_exit = u0.max(u1).min(1.0);
			if u_enter > u_exit {
				return None;
			}
			(n_len, d0_raw, u_enter, u_exit)
		} else {
			if d0_raw.abs() > r_scaled {
				return None;
			}
			(n_len, d0_raw, 0.0, 1.0)
		}
	} else {
		(0.0, 0.0, 0.0, 1.0)
	};

	let q0 = p0 + dp * u_enter;
	let q1 = p0 + dp * u_exit;
	let pad = Vec3::splat(r_pad);
	let seg_min = q0.min(q1) - pad;
	let seg_max = q0.max(q1) + pad;
	let tri_min = tri.v0.min(tri.v1).min(tri.v2);
	let tri_max = tri.v0.max(tri.v1).max(tri.v2);
	if seg_max.x < tri_min.x
		|| seg_min.x > tri_max.x
		|| seg_max.y < tri_min.y
		|| seg_min.y > tri_max.y
		|| seg_max.z < tri_min.z
		|| seg_min.z > tri_max.z
	{
		return None;
	}

	Some(TriSlabHit {
		e0,
		e1,
		n_raw,
		n_len_sq,
		n_len,
		d0_raw,
		u_enter,
		u_exit,
	})
}

struct SphereSweep {
	p0: Vec3,
	v: Vec3,
	v_len_sq: f32,
	v_speed: f32,
	radius: f32,
	delta_time: f32,
}

#[inline]
fn sphere_triangle_toi(sweep: &SphereSweep, tri: &Triangle, slab: &TriSlabHit, time_of_impact: f32) -> Option<f32> {
	let target_slop = 0.5 * PhysicsConstants::LINEAR_SLOP;
	let r_touch = sweep.radius + target_slop;

	if slab.n_len_sq <= 1e-20 || slab.d0_raw.abs() <= r_touch * slab.n_len {
		let q0 = tri.closest_point(sweep.p0);
		let delta0 = q0 - sweep.p0;
		let d0_sq = delta0.length_squared();
		if d0_sq <= r_touch * r_touch {
			let tri_min_half = tri.bounds().half_extents().min_element().max(0.0);
			let budget = (0.5 * sweep.radius.min(tri_min_half)).max(PhysicsConstants::LINEAR_SLOP);
			if sweep.v_speed * time_of_impact <= budget {
				return None;
			}
			let d_center = d0_sq.sqrt();
			let pen0 = (sweep.radius - d_center).max(0.0);
			let normal_ab = if d_center > 1e-6 {
				delta0 / d_center
			} else if slab.n_len_sq > 1e-20 {
				let n = slab.n_raw * slab.n_len.recip();
				let vn = sweep.v.dot(n);
				if vn.abs() <= 1e-6 {
					return None;
				}
				if vn > 0.0 { n } else { -n }
			} else {
				return None;
			};
			let lin_closing = sweep.v.dot(normal_ab);
			if lin_closing <= 1e-4 {
				return None;
			}
			let room = (budget - pen0).max(0.0);
			if lin_closing * time_of_impact <= room {
				return None;
			}
			return Some((room / lin_closing).min(time_of_impact));
		}
	}

	if slab.n_len_sq > 1e-20 {
		let inv_n_len = slab.n_len.recip();
		let d0 = slab.d0_raw * inv_n_len;
		if d0.abs() > sweep.radius {
			let vn = sweep.v.dot(slab.n_raw) * inv_n_len;
			if (d0 > sweep.radius && vn >= 0.0) || (d0 < -sweep.radius && vn <= 0.0) {
				return None;
			}
			let t_plane = if d0 > sweep.radius {
				(sweep.radius - d0) / vn
			} else {
				(-sweep.radius - d0) / vn
			};
			if t_plane >= time_of_impact {
				return None;
			}
			let ap = (sweep.p0 + sweep.v * t_plane) - tri.v0;
			let d00 = slab.e0.dot(slab.e0);
			let d01 = slab.e0.dot(slab.e1);
			let d11 = slab.e1.dot(slab.e1);
			let denom = d00 * d11 - d01 * d01;
			if denom > 1e-20 {
				let d20 = ap.dot(slab.e0);
				let d21 = ap.dot(slab.e1);
				let inv_denom = denom.recip();
				let u = (d11 * d20 - d01 * d21) * inv_denom;
				let w = (d00 * d21 - d01 * d20) * inv_denom;
				if u >= -1e-6 && w >= -1e-6 && (u + w) <= 1.0 + 1e-6 {
					let closing = vn.abs();
					if closing <= 1e-4 {
						return None;
					}
					let touch_time = (t_plane + PhysicsConstants::LINEAR_SLOP / closing.max(1e-3)).min(sweep.delta_time);
					return (touch_time < time_of_impact).then_some(touch_time);
				}
			}
		}
	}

	let r_sq = sweep.radius * sweep.radius;
	let mut best_t = time_of_impact;
	let mut best_closing = 0.0_f32;
	let mut found = false;

	let edges = [(tri.v0, slab.e0), (tri.v1, tri.v2 - tri.v1), (tri.v2, -slab.e1)];
	for (s0, e) in edges {
		let e_len_sq = e.length_squared();
		if e_len_sq <= 1e-20 {
			continue;
		}
		let m = sweep.p0 - s0;
		let m_perp = m.cross(e);
		let c_q = m_perp.length_squared() - r_sq * e_len_sq;
		if c_q <= 0.0 {
			continue;
		}
		let v_perp = sweep.v.cross(e);
		let a_q = v_perp.length_squared();
		if a_q <= 1e-20 * e_len_sq {
			continue;
		}
		let b_q = m_perp.dot(v_perp);
		if b_q >= 0.0 {
			continue;
		}
		let disc = b_q * b_q - a_q * c_q;
		if disc < 0.0 {
			continue;
		}
		let sqrt_disc = disc.sqrt();
		let t = c_q / (-b_q + sqrt_disc);
		if t >= best_t {
			continue;
		}
		let s = m.dot(e) + sweep.v.dot(e) * t;
		if (0.0..=e_len_sq).contains(&s) {
			let closing = sqrt_disc / (sweep.radius * e_len_sq);
			if closing > 1e-4 {
				best_t = t;
				best_closing = closing;
				found = true;
			}
		}
	}

	for vert in [tri.v0, tri.v1, tri.v2] {
		let m = sweep.p0 - vert;
		let b_q = m.dot(sweep.v);
		if b_q >= 0.0 {
			continue;
		}
		let c_q = m.length_squared() - r_sq;
		if c_q <= 0.0 {
			continue;
		}
		let disc = b_q * b_q - sweep.v_len_sq * c_q;
		if disc < 0.0 {
			continue;
		}
		let sqrt_disc = disc.sqrt();
		let t = c_q / (-b_q + sqrt_disc);
		if t >= best_t {
			continue;
		}
		let closing = sqrt_disc / sweep.radius;
		if closing > 1e-4 {
			best_t = t;
			best_closing = closing;
			found = true;
		}
	}

	if found {
		let touch_time = (best_t + PhysicsConstants::LINEAR_SLOP / best_closing.max(1e-3)).min(sweep.delta_time);
		(touch_time < time_of_impact).then_some(touch_time)
	} else {
		None
	}
}

#[allow(clippy::too_many_arguments)]
fn compute_ccd_update(
	h: BodyHandle,
	dense: usize,
	storage: &BodyStorage,
	static_bvh: &DynamicBvh<BodyHandle>,
	dynamic_bvh: &DynamicBvh<BodyHandle>,
	joints: &SlotMap<JointHandle, Joint>,
	body_to_joints: &SecondaryMap<BodyHandle, Vec<JointHandle>>,
	acceleration_field: Vec3,
	delta_time: f32,
	contact_filter: Option<&dyn ContactFilter>,
) -> Option<CcdUpdate> {
	let body: BodyView<'_> = storage.view_dense(dense);
	if body.state.body_type != BodyType::Dynamic
		|| !body.state.uses_ccd()
		|| body.state.is_sleeping()
		|| body.collider.is_trigger
		|| matches!(body.collider.shape, Shape::StaticMesh(_) | Shape::Heightfield(_))
	{
		return None;
	}

	let eff_lin_a = effective_linear_velocity(body.motion, body.state.locked_axes);
	let eff_ang_a = effective_angular_velocity(body.motion, body.state.locked_axes);
	let lin_sq = eff_lin_a.length_squared();
	let ang_sq = eff_ang_a.length_squared();
	if lin_sq < 1e-8 && ang_sq < 1e-8 {
		return None;
	}

	let lin_speed_a = lin_sq.sqrt();
	let ang_speed_a = ang_sq.sqrt();
	let local_aabb = body.collider.local_aabb;
	let min_half = local_aabb.half_extents().min_element().max(1e-3);
	let rot_radius_a = if matches!(body.collider.shape, Shape::Sphere { .. }) {
		0.0
	} else {
		local_aabb.min.abs().max(local_aabb.max.abs()).length()
	};
	let eff_rot_radius_a = (rot_radius_a - min_half).max(0.0);
	let motion_dist = (ang_speed_a * eff_rot_radius_a + lin_speed_a) * delta_time;
	let min_motion = if body.state.ccd_motion_threshold > 0.0 {
		body.state.ccd_motion_threshold
	} else {
		min_half * 0.75
	};
	if motion_dist < min_motion {
		return None;
	}

	let current_aabb = local_aabb.transform_by_pose(body.pose);
	let end_pose_a = Pose::new(
		body.pose.position + eff_lin_a * delta_time,
		integrate_quat_delta(body.pose.orientation, eff_ang_a * delta_time),
	);
	let end_aabb = body.collider.world_aabb(&end_pose_a);
	let theta_a = ang_speed_a * delta_time;
	let sweep_aabb = if ang_speed_a > 1e-6 && rot_radius_a > 0.0 {
		if theta_a >= FRAC_PI_2 {
			let p_min = body.pose.position.min(end_pose_a.position);
			let p_max = body.pose.position.max(end_pose_a.position);
			Aabb::new(p_min - Vec3::splat(rot_radius_a), p_max + Vec3::splat(rot_radius_a))
				.merged(&current_aabb)
				.merged(&end_aabb)
		} else {
			let sagitta = rot_radius_a * (1.0 - (0.5 * theta_a).cos()) + 1e-4;
			current_aabb.merged(&end_aabb).expanded(Vec3::splat(sagitta))
		}
	} else {
		current_aabb.merged(&end_aabb)
	};

	let mut comp_a_buf = Vec::new();
	let single_a = [(&body.collider.shape, Pose::IDENTITY)];
	let sub_a: &[(&Shape, Pose)] = if matches!(body.collider.shape, Shape::Compound(_)) {
		comp_a_buf.reserve(8);
		flatten_compound_local(&body.collider.shape, Pose::IDENTITY, &mut comp_a_buf);
		&comp_a_buf
	} else {
		&single_a
	};
	let mut comp_b_buf = Vec::new();

	let mut time_of_impact = delta_time;
	let mut has_collision = false;

	let mut test_obstacle = |obstacle: BodyHandle| {
		if obstacle == h {
			return;
		}
		if let Some(jlist) = body_to_joints.get(h) {
			for &jh in jlist {
				if let Some(j) = joints.get(jh)
					&& j.common.is_enabled
					&& !j.common.is_broken
					&& !j.common.collide_connected
					&& ((j.common.body_a == h && j.common.body_b == obstacle)
						|| (j.common.body_a == obstacle && j.common.body_b == h))
				{
					return;
				}
			}
		}
		let Some(obs) = storage.view(obstacle) else {
			return;
		};
		if obs.collider.is_trigger || !body.collider.filter.collides_with(obs.collider.filter) {
			return;
		}
		if let Some(filter) = contact_filter {
			let pair = BodyPairKey::new(h, obstacle);
			let (ca, cb) = if pair.0 == h { (body, obs) } else { (obs, body) };
			let ctx = ContactFilterContext {
				body_a: pair.0,
				body_b: pair.1,
				pose_a: ca.pose,
				pose_b: cb.pose,
				motion_a: ca.motion,
				motion_b: cb.motion,
				material_a: ca.material,
				material_b: cb.material,
				collider_a: ca.collider,
				collider_b: cb.collider,
				state_a: ca.state,
				state_b: cb.state,
			};
			if !filter.should_collide(&ctx) {
				return;
			}
		}

		let (eff_lin_b, eff_ang_b) = if obs.state.body_type == BodyType::Static || obs.state.is_sleeping() {
			(Vec3::ZERO, Vec3::ZERO)
		} else {
			(
				effective_linear_velocity(obs.motion, obs.state.locked_axes),
				effective_angular_velocity(obs.motion, obs.state.locked_axes),
			)
		};
		let ang_speed_b = eff_ang_b.length();
		let rel_lin = eff_lin_a - eff_lin_b;
		let rel_lin_speed = rel_lin.length();

		let check_convex_toi = |sa: &Shape,
		                        lp_a: &Pose,
		                        id_a: bool,
		                        r_max_a: f32,
		                        sb: &Shape,
		                        lp_b: &Pose,
		                        r_max_b: f32,
		                        t_start: f32,
		                        t_end: f32,
		                        time_of_impact: f32|
		 -> Option<f32> {
			let t_limit = time_of_impact.min(t_end);
			if t_start >= t_limit {
				return None;
			}
			let max_closing = rel_lin_speed + ang_speed_a * r_max_a + ang_speed_b * r_max_b;
			if max_closing < 0.001 {
				return None;
			}
			let id_b = is_identity_pose(lp_b);
			let static_b = eff_lin_b.length_squared() == 0.0 && eff_ang_b.length_squared() == 0.0;
			let static_pose_b = if id_b { *obs.pose } else { obs.pose.compose(lp_b) };
			let no_ang_a = ang_speed_a == 0.0;
			let mut current_time = t_start;
			let mut last_total_closing = max_closing;
			const MAX_CCD_ITERS: usize = 64;
			for iter in 0..MAX_CCD_ITERS {
				let body_pose_a = Pose::new(
					body.pose.position + eff_lin_a * current_time,
					if no_ang_a {
						body.pose.orientation
					} else {
						integrate_quat_delta(body.pose.orientation, eff_ang_a * current_time)
					},
				);
				let cur_pose_a = if id_a { body_pose_a } else { body_pose_a.compose(lp_a) };
				let cur_pose_b = if static_b {
					static_pose_b
				} else {
					let body_pose_b = Pose::new(
						obs.pose.position + eff_lin_b * current_time,
						integrate_quat_delta(obs.pose.orientation, eff_ang_b * current_time),
					);
					if id_b { body_pose_b } else { body_pose_b.compose(lp_b) }
				};

				let (dist, p_a, p_b) = NarrowPhase::gjk_distance(sa, &cur_pose_a, sb, &cur_pose_b);
				let target_slop = 0.5 * PhysicsConstants::LINEAR_SLOP;
				if dist <= target_slop {
					if iter == 0 && t_start == 0.0 {
						// Already touching at the start of the step. The discrete solver
						// handles normal contact, but once a hit leaves large residual
						// closing motion (e.g. an off-center corner impact that spins the
						// body), the post-solve integration would carry the body straight
						// through a thin obstacle. Bound that motion by a penetration budget.
						return initial_touch_limit(
							(sa, &cur_pose_a, r_max_a, eff_ang_a),
							(sb, &cur_pose_b, r_max_b, eff_ang_b),
							rel_lin,
							(dist, p_a, p_b),
							max_closing,
							time_of_impact,
						);
					}
					let touch_speed = last_total_closing.max(1e-3);
					let touch_time =
						(current_time + (dist + PhysicsConstants::LINEAR_SLOP) / touch_speed).min(delta_time);
					return (touch_time < time_of_impact).then_some(touch_time);
				}

				let normal = try_normalize_vec3(p_a - p_b)
					.unwrap_or_else(|| try_normalize_vec3(-rel_lin).unwrap_or(Vec3::Y));
				let lin_closing = -rel_lin.dot(normal);
				let rot_closing =
					eff_ang_a.cross(normal).length() * r_max_a + eff_ang_b.cross(normal).length() * r_max_b;
				let total_closing = lin_closing + rot_closing;
				if total_closing <= 1e-4 {
					break;
				}
				last_total_closing = total_closing;
				let dt_step = (dist / total_closing).max(f32::EPSILON * current_time.max(1e-12));
				current_time += dt_step;
				if current_time >= t_limit {
					break;
				}
			}
			None
		};

		let single_b = [(&obs.collider.shape, Pose::IDENTITY)];
		let sub_b: &[(&Shape, Pose)] = if matches!(obs.collider.shape, Shape::Compound(_)) {
			comp_b_buf.clear();
			flatten_compound_local(&obs.collider.shape, Pose::IDENTITY, &mut comp_b_buf);
			&comp_b_buf
		} else {
			&single_b
		};

		for &(sa, ref lp_a) in sub_a {
			if matches!(sa, Shape::StaticMesh(_) | Shape::Heightfield(_)) {
				continue;
			}
			let r_max_a = rotational_max_radius(sa, lp_a);
			let id_a = is_identity_pose(lp_a);
			for &(sb, ref lp_b) in sub_b {
				match sb {
					Shape::StaticMesh(_) | Shape::Heightfield(_) => {
						let obs_no_rot = ang_speed_b <= 1e-6;
						if obs_no_rot && rel_lin_speed + ang_speed_a * r_max_a < 0.001 {
							continue;
						}
						let obs_sub_pose = obs.pose.compose(lp_b);
						let inv_obs_opt = obs_sub_pose.try_inverse();
						let inv_obs = inv_obs_opt.unwrap_or(Pose::IDENTITY);
						let mut qaabb = sweep_aabb.transform_by_pose(&inv_obs).expanded(Vec3::splat(1e-3));
						if eff_lin_b.length_squared() > 1e-8 || ang_speed_b > 1e-4 {
							let b_rad = rotational_max_radius(sb, lp_b);
							let margin = (ang_speed_b * b_rad + eff_lin_b.length()) * delta_time;
							qaabb = qaabb.expanded(Vec3::splat(margin));
						}

						let (center_world_0, r_bound, analytic_sphere_radius) = match sa {
							Shape::Sphere { radius } if *radius > 1e-6 && (id_a || ang_speed_a <= 1e-6) => {
								let c = if id_a {
									body.pose.position
								} else {
									body.pose.transform_point(lp_a.position)
								};
								(c, *radius, Some(*radius))
							}
							_ => {
								let r = if id_a {
									shape_bounding_radius(sa)
								} else {
									lp_a.position.length() + shape_bounding_radius(sa)
								};
								(body.pose.position, r, None)
							}
						};

						let use_slab = obs_no_rot && inv_obs_opt.is_some();
						let p0_local = inv_obs.transform_point(center_world_0);
						let v_local = inv_obs.transform_vector(rel_lin);
						let v_len_sq = v_local.length_squared();
						let r_pad = r_bound + 0.5 * PhysicsConstants::LINEAR_SLOP + 1e-5;

						let mut test_tri = |tri: &Triangle| {
							if use_slab {
								if time_of_impact <= 0.0 {
									return;
								}
								let dp = v_local * time_of_impact;
								let Some(slab) = swept_sphere_tri_slab(p0_local, dp, r_pad, tri) else {
									return;
								};
								if let Some(radius) = analytic_sphere_radius {
									let sweep = SphereSweep {
										p0: p0_local,
										v: v_local,
										v_len_sq,
										v_speed: rel_lin_speed,
										radius,
										delta_time,
									};
									if let Some(t) = sphere_triangle_toi(&sweep, tri, &slab, time_of_impact)
										&& t < time_of_impact
									{
										time_of_impact = t;
										has_collision = true;
									}
								} else {
									let t_start = slab.u_enter * time_of_impact;
									let t_end = (slab.u_exit * time_of_impact + 1e-6).min(time_of_impact);
									let tri_shape = Shape::Triangle(*tri);
									if let Some(t) = check_convex_toi(
										sa,
										lp_a,
										id_a,
										r_max_a,
										&tri_shape,
										lp_b,
										0.0,
										t_start,
										t_end,
										time_of_impact,
									) && t < time_of_impact
									{
										time_of_impact = t;
										has_collision = true;
									}
								}
							} else {
								let tri_shape = Shape::Triangle(*tri);
								let r_max_b = if ang_speed_b < 1e-4 {
									0.0
								} else {
									rotational_max_radius(&tri_shape, lp_b)
								};
								if let Some(t) = check_convex_toi(
									sa,
									lp_a,
									id_a,
									r_max_a,
									&tri_shape,
									lp_b,
									r_max_b,
									0.0,
									delta_time,
									time_of_impact,
								) && t < time_of_impact
								{
									time_of_impact = t;
									has_collision = true;
								}
							}
						};

						match sb {
							Shape::StaticMesh(mesh) => mesh.query_triangles(&qaabb, &mut test_tri),
							Shape::Heightfield(hf) => hf.query_triangles(&qaabb, &mut test_tri),
							_ => {}
						}
					}
					_ => {
						let r_max_b = rotational_max_radius(sb, lp_b);
						if let Some(t) =
							check_convex_toi(sa, lp_a, id_a, r_max_a, sb, lp_b, r_max_b, 0.0, delta_time, time_of_impact)
							&& t < time_of_impact
						{
							time_of_impact = t;
							has_collision = true;
						}
					}
				}
			}
		}
	};

	if !static_bvh.is_empty() {
		static_bvh.query_aabb_4wide(&sweep_aabb, &mut test_obstacle);
	}
	if !dynamic_bvh.is_empty() {
		dynamic_bvh.query_aabb_4wide(&sweep_aabb, &mut test_obstacle);
	}

	if has_collision && time_of_impact < delta_time {
		let safe_time = time_of_impact.max(0.0);
		let remaining = delta_time - safe_time;
		let mut new_vel = body.motion.linear_velocity - acceleration_field * (body.motion.gravity_scale * remaining);
		let locked = body.state.locked_axes;
		if locked.contains(LockAxis::LINEAR_X) {
			new_vel.x = 0.0;
		}
		if locked.contains(LockAxis::LINEAR_Y) {
			new_vel.y = 0.0;
		}
		if locked.contains(LockAxis::LINEAR_Z) {
			new_vel.z = 0.0;
		}
		let new_pos = body.pose.position + eff_lin_a * safe_time;
		let new_orientation = integrate_quat_delta(body.pose.orientation, eff_ang_a * safe_time);
		Some(CcdUpdate {
			dense,
			new_pos,
			new_orientation,
			new_vel,
		})
	} else {
		None
	}
}

pub(crate) fn collect_ccd_candidates(
	storage: &BodyStorage,
	dynamic_handles: &[BodyHandle],
	delta_time: f32,
	candidates: &mut Vec<(BodyHandle, usize)>,
) -> bool {
	candidates.clear();
	candidates.reserve(dynamic_handles.len());
	for &h in dynamic_handles {
		let Some(d) = storage.dense_index(h) else {
			continue;
		};
		if !passes_ccd_motion_threshold(&storage.states[d], &storage.motions[d], &storage.colliders[d], delta_time) {
			continue;
		}
		candidates.push((h, d));
	}
	!candidates.is_empty()
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(crate) fn apply_ccd_pass_candidates(
	storage: &mut BodyStorage,
	static_bvh: &DynamicBvh<BodyHandle>,
	dynamic_bvh: &DynamicBvh<BodyHandle>,
	joints: &SlotMap<JointHandle, Joint>,
	body_to_joints: &SecondaryMap<BodyHandle, Vec<JointHandle>>,
	acceleration_field: Vec3,
	delta_time: f32,
	contact_filter: Option<&dyn ContactFilter>,
	thread_count: usize,
	candidates: &[(BodyHandle, usize)],
	updates: &mut Vec<CcdUpdate>,
) -> bool {
	updates.clear();
	if candidates.is_empty() {
		return false;
	}

	updates.reserve(candidates.len());
	#[cfg(feature = "parallel")]
	if thread_count > 1 && candidates.len() >= CCD_PAR_THRESHOLD {
		let chunk = candidates.len().div_ceil(thread_count * 2).clamp(4, 32);
		let chunk_results: Vec<Vec<CcdUpdate>> = candidates
			.par_chunks(chunk)
			.map(|slice| {
				slice
					.iter()
					.filter_map(|&(h, d)| {
						compute_ccd_update(
							h,
							d,
							storage,
							static_bvh,
							dynamic_bvh,
							joints,
							body_to_joints,
							acceleration_field,
							delta_time,
							contact_filter,
						)
					})
					.collect()
			})
			.collect();
		for vec in chunk_results {
			updates.extend(vec);
		}
	} else {
		updates.extend(candidates.iter().filter_map(|&(h, d)| {
			compute_ccd_update(
				h,
				d,
				storage,
				static_bvh,
				dynamic_bvh,
				joints,
				body_to_joints,
				acceleration_field,
				delta_time,
				contact_filter,
			)
		}));
	}
	#[cfg(not(feature = "parallel"))]
	updates.extend(candidates.iter().filter_map(|&(h, d)| {
		compute_ccd_update(
			h,
			d,
			storage,
			static_bvh,
			dynamic_bvh,
			joints,
			body_to_joints,
			acceleration_field,
			delta_time,
			contact_filter,
		)
	}));

	if updates.is_empty() {
		return false;
	}

	for up in updates.drain(..) {
		let d = up.dense;
		storage.poses[d].position = up.new_pos;
		storage.poses[d].orientation = up.new_orientation;
		storage.motions[d].linear_velocity = up.new_vel;
		storage.states[d].set_ccd_integrated(true);
		storage.colliders[d].aabb_dirty = true;
		let st = storage.states[d];
		storage.masses[d].update_world_inertia(up.new_orientation, st.body_type, st.locked_axes);
	}
	true
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::{BodyDesc, PhysicsWorld};

	fn wall() -> Shape {
		Shape::Box {
			half_extents: Vec3::new(0.02, 5.0, 5.0),
		}
	}

	#[test]
	fn initial_touch_limit_ignores_slow_and_separating_motion() {
		let a = Shape::Box {
			half_extents: Vec3::splat(0.25),
		};
		let b = wall();
		let pose_a = Pose::from_position(Vec3::new(-0.27, 0.0, 0.0));
		let pose_b = Pose::IDENTITY;
		let (d, pa, pb) = NarrowPhase::gjk_distance(&a, &pose_a, &b, &pose_b);
		let dt = 1.0 / 60.0;

		// Slow approach stays within the penetration budget: the discrete solver owns it.
		let slow = Vec3::new(0.05, 0.0, 0.0);
		assert!(
			initial_touch_limit((&a, &pose_a, 0.0, Vec3::ZERO), (&b, &pose_b, 0.0, Vec3::ZERO), slow, (d, pa, pb), slow.length(), dt)
				.is_none()
		);
		// Separating motion never clamps, however fast.
		let away = Vec3::new(-300.0, 0.0, 0.0);
		assert!(
			initial_touch_limit((&a, &pose_a, 0.0, Vec3::ZERO), (&b, &pose_b, 0.0, Vec3::ZERO), away, (d, pa, pb), 300.0, dt)
				.is_none()
		);
		// Fast tangential sliding along the wall never clamps.
		let slide = Vec3::new(0.0, 0.0, 300.0);
		assert!(
			initial_touch_limit((&a, &pose_a, 0.0, Vec3::ZERO), (&b, &pose_b, 0.0, Vec3::ZERO), slide, (d, pa, pb), 300.0, dt)
				.is_none()
		);
	}

	#[test]
	fn initial_touch_limit_clamps_fast_approach_within_budget() {
		let a = Shape::Box {
			half_extents: Vec3::splat(0.25),
		};
		let b = wall();
		let pose_a = Pose::from_position(Vec3::new(-0.27, 0.0, 0.0));
		let pose_b = Pose::IDENTITY;
		let (d, pa, pb) = NarrowPhase::gjk_distance(&a, &pose_a, &b, &pose_b);
		let dt = 1.0 / 60.0;
		let fast = Vec3::new(200.0, 0.0, 0.0);
		let t = initial_touch_limit((&a, &pose_a, 0.0, Vec3::ZERO), (&b, &pose_b, 0.0, Vec3::ZERO), fast, (d, pa, pb), 200.0, dt)
			.expect("fast approach into a thin wall must be clamped");
		assert!((0.0..dt).contains(&t));
		// Travel along the normal must not exceed the budget (half of the wall's 0.02 half-thickness).
		let budget = 0.5 * 0.02_f32;
		assert!(200.0 * t <= budget + 1e-5, "advance {} exceeds budget {budget}", 200.0 * t);
	}

	/// Shoots a fast body at a thin wall at several yaw angles; it must never end up behind it.
	fn shoot_at_wall(shape: Shape, speed: f32, yaw: f32) -> f32 {
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::ZERO);
		w.create_body(BodyDesc {
			pose: Pose::new(Vec3::new(5.0, 0.0, 0.0), Quat::from_rotation_y(yaw)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.02, 50.0, 200.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(-5.0, 0.0, 0.0)),
				shape,
				mass: 1.0,
				use_ccd: true,
				linear_velocity: Vec3::new(speed, 0.0, 0.0),
				..Default::default()
			})
			.unwrap();
		let front = Quat::from_rotation_y(yaw) * Vec3::NEG_X;
		let mut min_sd = f32::MAX;
		for _ in 0..30 {
			w.step(1.0 / 60.0);
			let p = w.body(b).unwrap().pose.position;
			assert!(p.is_finite());
			min_sd = min_sd.min((p - Vec3::new(5.0, 0.0, 0.0)).dot(front));
		}
		min_sd
	}

	#[test]
	fn ccd_rotated_thin_wall_no_tunneling_regression() {
		let shapes = [
			Shape::Box {
				half_extents: Vec3::splat(0.25),
			},
			Shape::Capsule {
				radius: 0.18,
				height: 0.5,
			},
			Shape::Sphere { radius: 0.2 },
			Shape::Cylinder {
				radius: 0.2,
				half_height: 0.25,
			},
		];
		for shape in &shapes {
			for &yaw in &[-0.7_f32, -0.5, -0.2, 0.0, 0.3, 0.5, 0.7] {
				for &speed in &[150.0_f32, 500.0] {
					let sd = shoot_at_wall(shape.clone(), speed, yaw);
					assert!(sd > -0.08, "tunneled: shape={shape:?} yaw={yaw} speed={speed} min_signed_dist={sd}");
				}
			}
		}
	}

	#[test]
	fn ccd_does_not_freeze_fast_body_sliding_on_ground() {
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(500.0, 0.5, 500.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		let b = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.25, 0.0)),
				shape: Shape::Box {
					half_extents: Vec3::splat(0.25),
				},
				mass: 1.0,
				use_ccd: true,
				linear_velocity: Vec3::new(60.0, 0.0, 0.0),
				..Default::default()
			})
			.unwrap();
		for _ in 0..30 {
			w.step(1.0 / 60.0);
		}
		let p = w.body(b).unwrap().pose.position;
		assert!(p.x > 5.0, "sliding CCD body must keep moving across the ground, x={}", p.x);
		assert!(p.y > -0.05, "sliding CCD body fell through the ground, y={}", p.y);
	}

	fn run_sphere_tri_toi(p0: Vec3, v: Vec3, radius: f32, tri: &Triangle, dt: f32) -> Option<f32> {
		let r_pad = radius + 0.5 * PhysicsConstants::LINEAR_SLOP + 1e-5;
		let slab = swept_sphere_tri_slab(p0, v * dt, r_pad, tri)?;
		let sweep = SphereSweep {
			p0,
			v,
			v_len_sq: v.length_squared(),
			v_speed: v.length(),
			radius,
			delta_time: dt,
		};
		sphere_triangle_toi(&sweep, tri, &slab, dt)
	}

	#[test]
	fn sphere_triangle_toi_face_edge_vertex_and_miss() {
		let tri = Triangle::new(
			Vec3::new(0.0, 0.0, 0.0),
			Vec3::new(2.0, 0.0, 0.0),
			Vec3::new(0.0, 0.0, 2.0),
		);
		let dt = 1.0 / 60.0;
		let r = 0.2;

		// Face interior hit: moving down from y=1.0 at -120 m/s hits plane y=0.2 at t=0.8/120.
		let t_face = run_sphere_tri_toi(Vec3::new(0.4, 1.0, 0.4), Vec3::new(0.0, -120.0, 0.0), r, &tri, dt)
			.expect("sphere should hit triangle interior");
		assert!((t_face - 0.8 / 120.0).abs() < 2e-4, "unexpected face TOI {t_face}");

		// Edge hit: sphere approaches edge v0-v1 from outside (z=-0.5, y=0.0) at +100 m/s along +Z.
		let t_edge = run_sphere_tri_toi(Vec3::new(1.0, 0.0, -0.5), Vec3::new(0.0, 0.0, 100.0), r, &tri, dt)
			.expect("sphere should hit triangle edge");
		assert!((t_edge - 0.3 / 100.0).abs() < 2e-4, "unexpected edge TOI {t_edge}");

		// Vertex hit: sphere approaches v0 from (-0.5, 0.0, 0.0) along +X.
		let t_vert = run_sphere_tri_toi(Vec3::new(-0.5, 0.0, 0.0), Vec3::new(100.0, 0.0, 0.0), r, &tri, dt)
			.expect("sphere should hit triangle vertex");
		assert!((t_vert - 0.3 / 100.0).abs() < 2e-4, "unexpected vertex TOI {t_vert}");

		// Miss: moving parallel above the triangle or separating.
		assert!(run_sphere_tri_toi(Vec3::new(0.4, 1.0, 0.4), Vec3::new(0.0, 120.0, 0.0), r, &tri, dt).is_none());
		assert!(run_sphere_tri_toi(Vec3::new(5.0, 1.0, 5.0), Vec3::new(0.0, -120.0, 0.0), r, &tri, dt).is_none());

		// Initial touch at t=0: fast tangential slide does not clamp; fast approach clamps.
		assert!(run_sphere_tri_toi(Vec3::new(0.4, r, 0.4), Vec3::new(200.0, 0.0, 0.0), r, &tri, dt).is_none());
		let t_touch_fast = run_sphere_tri_toi(Vec3::new(0.4, r, 0.4), Vec3::new(0.0, -200.0, 0.0), r, &tri, dt)
			.expect("fast approach while touching triangle must clamp");
		assert!((0.0..dt).contains(&t_touch_fast));
	}

	fn make_quad_mesh(v0: Vec3, v1: Vec3, v2: Vec3, v3: Vec3) -> Shape {
		let data = baryon_collision::StaticMeshData::new(&[v0, v1, v2, v3], &[0, 1, 2, 0, 2, 3]).unwrap();
		Shape::StaticMesh(std::sync::Arc::new(data))
	}

	#[test]
	fn ccd_static_mesh_wall_and_floor_regression() {
		// Thin mesh wall at x = 5.0
		let wall_mesh = make_quad_mesh(
			Vec3::new(5.0, -50.0, -50.0),
			Vec3::new(5.0, 50.0, -50.0),
			Vec3::new(5.0, 50.0, 50.0),
			Vec3::new(5.0, -50.0, 50.0),
		);
		for shape in [
			Shape::Sphere { radius: 0.2 },
			Shape::Box {
				half_extents: Vec3::splat(0.25),
			},
		] {
			let mut w = PhysicsWorld::new();
			w.set_acceleration_field(Vec3::ZERO);
			w.create_body(BodyDesc {
				shape: wall_mesh.clone(),
				body_type: BodyType::Static,
				..Default::default()
			})
			.unwrap();
			let b = w
				.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(-5.0, 0.0, 0.0)),
					shape: shape.clone(),
					mass: 1.0,
					use_ccd: true,
					linear_velocity: Vec3::new(300.0, 0.0, 0.0),
					..Default::default()
				})
				.unwrap();
			for _ in 0..30 {
				w.step(1.0 / 60.0);
				let p = w.body(b).unwrap().pose.position;
				assert!(p.is_finite());
				assert!(p.x <= 5.05, "tunneled through mesh wall: shape={shape:?} x={}", p.x);
			}
		}

		// Fast sphere sliding tangentially across a StaticMesh floor must keep moving without freezing.
		let floor_mesh = make_quad_mesh(
			Vec3::new(-500.0, 0.0, -500.0),
			Vec3::new(-500.0, 0.0, 500.0),
			Vec3::new(500.0, 0.0, 500.0),
			Vec3::new(500.0, 0.0, -500.0),
		);
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::ZERO);
		w.create_body(BodyDesc {
			shape: floor_mesh.clone(),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		let s = w
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 0.2, 0.0)),
				shape: Shape::Sphere { radius: 0.2 },
				mass: 1.0,
				use_ccd: true,
				linear_velocity: Vec3::new(60.0, 0.0, 0.0),
				..Default::default()
			})
			.unwrap();
		for _ in 0..30 {
			w.step(1.0 / 60.0);
		}
		let p = w.body(s).unwrap().pose.position;
		assert!(p.x > 5.0, "sliding CCD sphere must keep moving across mesh floor, x={}", p.x);
		assert!(p.y > -0.05, "sliding CCD sphere fell through mesh floor, y={}", p.y);

		// Fast sphere falling diagonally onto a StaticMesh floor must not tunnel.
		let mut w2 = PhysicsWorld::new();
		w2.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		w2.create_body(BodyDesc {
			shape: floor_mesh,
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
		let s2 = w2
			.create_body(BodyDesc {
				pose: Pose::from_position(Vec3::new(0.0, 2.0, 0.0)),
				shape: Shape::Sphere { radius: 0.2 },
				mass: 1.0,
				use_ccd: true,
				linear_velocity: Vec3::new(60.0, -200.0, 0.0),
				..Default::default()
			})
			.unwrap();
		for _ in 0..30 {
			w2.step(1.0 / 60.0);
			let p2 = w2.body(s2).unwrap().pose.position;
			assert!(p2.is_finite());
			assert!(p2.y > 0.1, "falling CCD sphere tunneled through mesh floor, y={}", p2.y);
		}
	}
}
