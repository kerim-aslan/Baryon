// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::body::{BodyView, ColliderState, compute_shape_bounding_radius};
use crate::joint::Joint;
use crate::storage::BodyStorage;
use crate::world::{ContactFilter, ContactFilterContext};
use baryon_collision::{DynamicBvh, NarrowPhase, Shape, Triangle};
use baryon_core::{BodyHandle, BodyPairKey, BodyState, BodyType, JointHandle, LockAxis, MotionHot, PhysicsConstants};
use baryon_math::{Aabb, Pose, Quat, Vec3, integrate_quat_delta, try_normalize_vec3};
use core::f32::consts::FRAC_PI_2;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use slotmap::{SecondaryMap, SlotMap};

#[cfg(feature = "parallel")]
const CCD_PAR_THRESHOLD: usize = 16;

#[inline]
fn passes_ccd_motion_threshold(st: &BodyState, mot: &MotionHot, collider: &ColliderState, delta_time: f32) -> bool {
	if !st.uses_ccd()
		|| st.is_sleeping()
		|| st.body_type != BodyType::Dynamic
		|| collider.is_trigger
		|| matches!(collider.shape, Shape::StaticMesh(_) | Shape::Heightfield(_))
	{
		return false;
	}
	let eff_lin = effective_linear_velocity(mot.linear_velocity, st.locked_axes);
	let eff_ang = effective_angular_velocity(mot.angular_velocity, st.locked_axes);
	let lin_sq = eff_lin.length_squared();
	let ang_sq = eff_ang.length_squared();
	if lin_sq < 1e-8 && ang_sq < 1e-8 {
		return false;
	}
	let min_half = collider.local_aabb.half_extents().min_element().max(1e-3);
	let min_motion = if st.ccd_motion_threshold > 0.0 {
		st.ccd_motion_threshold
	} else {
		min_half * 0.75
	};
	if ang_sq < 1e-8 || matches!(collider.shape, Shape::Sphere { .. }) {
		return lin_sq * (delta_time * delta_time) >= min_motion * min_motion;
	}
	let eff_rot_radius = (collider.bounding_radius() - min_half).max(0.0);
	let motion_dist = (ang_sq.sqrt() * eff_rot_radius + lin_sq.sqrt()) * delta_time;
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
fn effective_linear_velocity(lin: Vec3, locked: LockAxis) -> Vec3 {
	let mut v = lin;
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
fn effective_angular_velocity(ang: Vec3, locked: LockAxis) -> Vec3 {
	let mut w = ang;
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

#[inline]
#[allow(clippy::too_many_arguments)]
fn sphere_sphere_toi(
	c_a0: Vec3,
	r_a: f32,
	c_b0: Vec3,
	r_b: f32,
	rel_lin: Vec3,
	t_start: f32,
	t_limit: f32,
	time_of_impact: f32,
	delta_time: f32,
) -> Option<f32> {
	let d0 = c_a0 - c_b0;
	let r_sum = r_a + r_b;
	let r_touch = r_sum + 0.5 * PhysicsConstants::LINEAR_SLOP;
	let d0_sq = d0.length_squared();
	if t_start == 0.0 && d0_sq <= r_touch * r_touch {
		let budget = (0.5 * r_a.min(r_b)).max(PhysicsConstants::LINEAR_SLOP);
		let v_sq = rel_lin.length_squared();
		if v_sq * (time_of_impact * time_of_impact) <= budget * budget {
			return None;
		}
		let d_len = d0_sq.sqrt();
		let normal_ab = if d_len > 1e-6 {
			-d0 / d_len
		} else {
			try_normalize_vec3(rel_lin)?
		};
		let lin_closing = rel_lin.dot(normal_ab);
		if lin_closing <= 1e-4 {
			return None;
		}
		let pen0 = (r_sum - d_len).max(0.0);
		let room = (budget - pen0).max(0.0);
		if lin_closing * time_of_impact <= room {
			return None;
		}
		return Some((room / lin_closing).min(time_of_impact));
	}
	let a_q = rel_lin.length_squared();
	if a_q <= 1e-12 {
		return None;
	}
	let b_q = d0.dot(rel_lin);
	if b_q >= 0.0 {
		return None;
	}
	let c_q = d0_sq - r_sum * r_sum;
	if c_q <= 0.0 {
		let t_enter = t_start;
		if t_enter >= t_limit {
			return None;
		}
		let touch_time = (t_enter + PhysicsConstants::LINEAR_SLOP / a_q.sqrt().max(1e-3)).min(delta_time);
		return (touch_time < time_of_impact).then_some(touch_time);
	}
	let disc = b_q * b_q - a_q * c_q;
	if disc < 0.0 {
		return None;
	}
	let sqrt_disc = disc.sqrt();
	let t = c_q / (-b_q + sqrt_disc);
	if t < t_start || t >= t_limit {
		return None;
	}
	let closing = sqrt_disc / r_sum.max(1e-6);
	if closing <= 1e-4 {
		return None;
	}
	let touch_time = (t + PhysicsConstants::LINEAR_SLOP / closing.max(1e-3)).min(delta_time);
	(touch_time < time_of_impact).then_some(touch_time)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn sphere_box_toi(
	c_s0: Vec3,
	r: f32,
	v_sphere: Vec3,
	box_pose: &Pose,
	half_extents: Vec3,
	v_box: Vec3,
	t_start: f32,
	t_limit: f32,
	time_of_impact: f32,
	delta_time: f32,
) -> Option<f32> {
	let inv_q = box_pose.orientation.conjugate();
	let p0 = inv_q * (c_s0 - box_pose.position);
	let v = inv_q * (v_sphere - v_box);
	let r_touch = r + 0.5 * PhysicsConstants::LINEAR_SLOP;

	let q0 = p0.clamp(-half_extents, half_extents);
	let delta0 = q0 - p0;
	let d0_sq = delta0.length_squared();
	if t_start == 0.0 && d0_sq <= r_touch * r_touch {
		let box_min_half = half_extents.min_element().max(0.0);
		let budget = (0.5 * r.min(box_min_half)).max(PhysicsConstants::LINEAR_SLOP);
		let v_sq = v.length_squared();
		if v_sq * (time_of_impact * time_of_impact) <= budget * budget {
			return None;
		}
		let (pen0, normal_sb) = if d0_sq > 1e-12 {
			let d = d0_sq.sqrt();
			((r - d).max(0.0), delta0 / d)
		} else {
			let px = half_extents.x - p0.x.abs();
			let py = half_extents.y - p0.y.abs();
			let pz = half_extents.z - p0.z.abs();
			let (min_d, n) = if px <= py && px <= pz {
				(px, Vec3::new(if p0.x >= 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0))
			} else if py <= pz {
				(py, Vec3::new(0.0, if p0.y >= 0.0 { -1.0 } else { 1.0 }, 0.0))
			} else {
				(pz, Vec3::new(0.0, 0.0, if p0.z >= 0.0 { -1.0 } else { 1.0 }))
			};
			(r + min_d, n)
		};
		let lin_closing = v.dot(normal_sb);
		if lin_closing <= 1e-4 {
			return None;
		}
		let room = (budget - pen0).max(0.0);
		if lin_closing * time_of_impact <= room {
			return None;
		}
		return Some((room / lin_closing).min(time_of_impact));
	}

	let exp = half_extents + Vec3::splat(r);
	let mut t_enter = t_start;
	let mut t_exit = t_limit;
	let mut hit_axis = 0usize;
	for axis in 0..3 {
		let p = p0[axis];
		let d = v[axis];
		let e = exp[axis];
		if d.abs() < 1e-12 {
			if p.abs() > e {
				return None;
			}
		} else {
			let inv_d = d.recip();
			let mut t0 = (-e - p) * inv_d;
			let mut t1 = (e - p) * inv_d;
			if t0 > t1 {
				core::mem::swap(&mut t0, &mut t1);
			}
			if t0 > t_enter {
				t_enter = t0;
				hit_axis = axis;
			}
			if t1 < t_exit {
				t_exit = t1;
			}
			if t_enter > t_exit {
				return None;
			}
		}
	}

	if t_enter > t_start {
		let p_hit = p0 + v * t_enter;
		let (a1, a2) = match hit_axis {
			0 => (1, 2),
			1 => (0, 2),
			_ => (0, 1),
		};
		if p_hit[a1].abs() <= half_extents[a1] && p_hit[a2].abs() <= half_extents[a2] {
			let closing = v[hit_axis].abs();
			if closing <= 1e-4 {
				return None;
			}
			let touch_time = (t_enter + PhysicsConstants::LINEAR_SLOP / closing.max(1e-3)).min(delta_time);
			return (touch_time < time_of_impact).then_some(touch_time);
		}
	}

	let r_sq = r * r;
	let mut best_t = t_limit;
	let mut best_closing = 0.0_f32;
	let mut found = false;

	// 12 box edges: 4 parallel to each axis `axis`, at fixed `(a1 = ±h[a1], a2 = ±h[a2])`.
	for axis in 0..3 {
		let (a1, a2) = match axis {
			0 => (1, 2),
			1 => (0, 2),
			_ => (0, 1),
		};
		let v1 = v[a1];
		let v2 = v[a2];
		let a_q = v1 * v1 + v2 * v2;
		if a_q <= 1e-12 {
			continue;
		}
		let ha = half_extents[axis];
		for s1 in [-half_extents[a1], half_extents[a1]] {
			let d1 = p0[a1] - s1;
			for s2 in [-half_extents[a2], half_extents[a2]] {
				let d2 = p0[a2] - s2;
				let b_q = d1 * v1 + d2 * v2;
				if b_q >= 0.0 {
					continue;
				}
				let c_q = d1 * d1 + d2 * d2 - r_sq;
				if c_q <= 0.0 {
					continue;
				}
				let disc = b_q * b_q - a_q * c_q;
				if disc < 0.0 {
					continue;
				}
				let sqrt_disc = disc.sqrt();
				let t = c_q / (-b_q + sqrt_disc);
				if t < t_enter || t >= best_t {
					continue;
				}
				let pa = p0[axis] + v[axis] * t;
				if pa.abs() <= ha {
					let closing = sqrt_disc / r.max(1e-6);
					if closing > 1e-4 {
						best_t = t;
						best_closing = closing;
						found = true;
					}
				}
			}
		}
	}

	// 8 box corners.
	let v_len_sq = v.length_squared();
	if v_len_sq > 1e-12 {
		for sx in [-half_extents.x, half_extents.x] {
			for sy in [-half_extents.y, half_extents.y] {
				for sz in [-half_extents.z, half_extents.z] {
					let corner = Vec3::new(sx, sy, sz);
					let m = p0 - corner;
					let b_q = m.dot(v);
					if b_q >= 0.0 {
						continue;
					}
					let c_q = m.length_squared() - r_sq;
					if c_q <= 0.0 {
						continue;
					}
					let disc = b_q * b_q - v_len_sq * c_q;
					if disc < 0.0 {
						continue;
					}
					let sqrt_disc = disc.sqrt();
					let t = c_q / (-b_q + sqrt_disc);
					if t < t_enter || t >= best_t {
						continue;
					}
					let closing = sqrt_disc / r.max(1e-6);
					if closing > 1e-4 {
						best_t = t;
						best_closing = closing;
						found = true;
					}
				}
			}
		}
	}

	if found {
		let touch_time = (best_t + PhysicsConstants::LINEAR_SLOP / best_closing.max(1e-3)).min(delta_time);
		(touch_time < time_of_impact).then_some(touch_time)
	} else {
		None
	}
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn sphere_capsule_toi(
	c_s0: Vec3,
	r_s: f32,
	v_sphere: Vec3,
	cap_pose: &Pose,
	r_cap: f32,
	cap_height: f32,
	v_cap: Vec3,
	t_start: f32,
	t_limit: f32,
	time_of_impact: f32,
	delta_time: f32,
) -> Option<f32> {
	let inv_q = cap_pose.orientation.conjugate();
	let p0 = inv_q * (c_s0 - cap_pose.position);
	let v = inv_q * (v_sphere - v_cap);
	let half_h = 0.5 * cap_height;
	let r_sum = r_s + r_cap;
	let r_touch = r_sum + 0.5 * PhysicsConstants::LINEAR_SLOP;

	let q0 = Vec3::new(0.0, p0.y.clamp(-half_h, half_h), 0.0);
	let delta0 = q0 - p0;
	let d0_sq = delta0.length_squared();
	if t_start == 0.0 && d0_sq <= r_touch * r_touch {
		let budget = (0.5 * r_s.min(r_cap)).max(PhysicsConstants::LINEAR_SLOP);
		let v_sq = v.length_squared();
		if v_sq * (time_of_impact * time_of_impact) <= budget * budget {
			return None;
		}
		let d_len = d0_sq.sqrt();
		let normal_sc = if d_len > 1e-6 {
			delta0 / d_len
		} else {
			try_normalize_vec3(v)?
		};
		let lin_closing = v.dot(normal_sc);
		if lin_closing <= 1e-4 {
			return None;
		}
		let pen0 = (r_sum - d_len).max(0.0);
		let room = (budget - pen0).max(0.0);
		if lin_closing * time_of_impact <= room {
			return None;
		}
		return Some((room / lin_closing).min(time_of_impact));
	}

	let r_sq = r_sum * r_sum;
	let mut best_t = t_limit;
	let mut best_closing = 0.0_f32;
	let mut found = false;

	// Finite Y-axis cylinder of radius r_sum.
	let a_xz = v.x * v.x + v.z * v.z;
	if a_xz > 1e-12 {
		let b_xz = p0.x * v.x + p0.z * v.z;
		let c_xz = p0.x * p0.x + p0.z * p0.z - r_sq;
		if b_xz < 0.0 && c_xz > 0.0 {
			let disc = b_xz * b_xz - a_xz * c_xz;
			if disc >= 0.0 {
				let sqrt_disc = disc.sqrt();
				let t = c_xz / (-b_xz + sqrt_disc);
				if t >= t_start && t < best_t && (p0.y + v.y * t).abs() <= half_h {
					let closing = sqrt_disc / r_sum.max(1e-6);
					if closing > 1e-4 {
						best_t = t;
						best_closing = closing;
						found = true;
					}
				}
			}
		}
	}

	// Endcap spheres at (0, ±half_h, 0).
	let v_len_sq = v.length_squared();
	if v_len_sq > 1e-12 {
		for ey in [-half_h, half_h] {
			let m = Vec3::new(p0.x, p0.y - ey, p0.z);
			let b_q = m.dot(v);
			if b_q >= 0.0 {
				continue;
			}
			let c_q = m.length_squared() - r_sq;
			if c_q <= 0.0 {
				continue;
			}
			let disc = b_q * b_q - v_len_sq * c_q;
			if disc < 0.0 {
				continue;
			}
			let sqrt_disc = disc.sqrt();
			let t = c_q / (-b_q + sqrt_disc);
			if t >= t_start && t < best_t {
				let closing = sqrt_disc / r_sum.max(1e-6);
				if closing > 1e-4 {
					best_t = t;
					best_closing = closing;
					found = true;
				}
			}
		}
	}

	if found {
		let touch_time = (best_t + PhysicsConstants::LINEAR_SLOP / best_closing.max(1e-3)).min(delta_time);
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

	let eff_lin_a = effective_linear_velocity(body.motion.linear_velocity, body.state.locked_axes);
	let eff_ang_a = effective_angular_velocity(body.motion.angular_velocity, body.state.locked_axes);
	let lin_sq = eff_lin_a.length_squared();
	let ang_sq = eff_ang_a.length_squared();
	if lin_sq < 1e-8 && ang_sq < 1e-8 {
		return None;
	}

	let lin_speed_a = if lin_sq > 0.0 { lin_sq.sqrt() } else { 0.0 };
	let ang_speed_a = if ang_sq > 0.0 { ang_sq.sqrt() } else { 0.0 };
	let bound_r_a = body.collider.bounding_radius();
	let rot_radius_a = if matches!(body.collider.shape, Shape::Sphere { .. }) {
		0.0
	} else {
		bound_r_a
	};

	let current_aabb = body.collider.world_aabb(body.pose);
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
	let is_single_a = !matches!(body.collider.shape, Shape::Compound(_));
	let mut comp_b_buf = Vec::new();

	let mut time_of_impact = delta_time;
	let mut has_collision = false;

	let mut test_obstacle = |obstacle: BodyHandle, cur_toi: f32| -> Option<f32> {
		if obstacle == h {
			return None;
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
					return None;
				}
			}
		}
		let obs = storage.view(obstacle)?;
		if obs.collider.is_trigger || !body.collider.filter.collides_with(obs.collider.filter) {
			return None;
		}
		if let Some(filter) = contact_filter {
			let pair = BodyPairKey::new(h, obstacle);
			let (ca, cb) = if pair.0 == h { (body, obs) } else { (obs, body) };
			let ctx = ContactFilterContext {
				body_a: pair.0,
				body_b: pair.1,
				pose_a: ca.pose,
				pose_b: cb.pose,
				motion_a: &ca.motion,
				motion_b: &cb.motion,
				material_a: ca.material,
				material_b: cb.material,
				collider_a: ca.collider,
				collider_b: cb.collider,
				state_a: ca.state,
				state_b: cb.state,
			};
			if !filter.should_collide(&ctx) {
				return None;
			}
		}

		let (eff_lin_b, eff_ang_b) = if obs.state.body_type == BodyType::Static || obs.state.is_sleeping() {
			(Vec3::ZERO, Vec3::ZERO)
		} else {
			(
				effective_linear_velocity(obs.motion.linear_velocity, obs.state.locked_axes),
				effective_angular_velocity(obs.motion.angular_velocity, obs.state.locked_axes),
			)
		};
		let ang_speed_b = eff_ang_b.length();
		let rel_lin = eff_lin_a - eff_lin_b;
		let rel_lin_speed = rel_lin.length();
		let is_single_b = !matches!(obs.collider.shape, Shape::Compound(_));

		let check_convex_toi = |sa: &Shape,
		                        lp_a: &Pose,
		                        id_a: bool,
		                        r_max_a: f32,
		                        shape_r_a: f32,
		                        sb: &Shape,
		                        lp_b: &Pose,
		                        r_max_b: f32,
		                        shape_r_b: f32,
		                        t_start: f32,
		                        t_end: f32,
		                        cur_toi: f32|
		 -> Option<f32> {
			let t_limit = cur_toi.min(t_end);
			if t_start >= t_limit {
				return None;
			}
			let max_closing = rel_lin_speed + ang_speed_a * r_max_a + ang_speed_b * r_max_b;
			if max_closing < 0.001 {
				return None;
			}

			let id_b = is_identity_pose(lp_b);
			let (c_a0, bs_r_a) = if id_a {
				(body.pose.position, shape_r_a)
			} else if ang_speed_a == 0.0 {
				(body.pose.transform_point(lp_a.position), shape_r_a)
			} else {
				(body.pose.position, r_max_a)
			};
			let (c_b0, bs_r_b) = if id_b {
				(obs.pose.position, shape_r_b)
			} else if ang_speed_b == 0.0 {
				(obs.pose.transform_point(lp_b.position), shape_r_b)
			} else {
				(obs.pose.position, r_max_b)
			};

			// Swept bounding-sphere pre-rejection (~12 flops) + sphere-entry start time advance.
			let d0 = c_a0 - c_b0;
			let r_sum_bound = bs_r_a + bs_r_b + 0.5 * PhysicsConstants::LINEAR_SLOP + 1e-4;
			let r_sum_sq = r_sum_bound * r_sum_bound;
			let dv_sq = rel_lin.length_squared();
			let t_closest = if dv_sq > 1e-12 {
				(-d0.dot(rel_lin) / dv_sq).clamp(t_start, t_limit)
			} else {
				t_start
			};
			if (d0 + rel_lin * t_closest).length_squared() > r_sum_sq {
				return None;
			}
			let mut eff_t_start = t_start;
			let d_at_start_sq = (d0 + rel_lin * t_start).length_squared();
			if d_at_start_sq > r_sum_sq && dv_sq > 1e-12 {
				let b_q = d0.dot(rel_lin);
				let c_q = d0.length_squared() - r_sum_sq;
				let disc = (b_q * b_q - dv_sq * c_q).max(0.0);
				let t_enter = (-b_q - disc.sqrt()) / dv_sq;
				if t_enter >= t_limit {
					return None;
				}
				if t_enter > eff_t_start {
					eff_t_start = t_enter;
				}
			}

			let linear_a = id_a || ang_speed_a == 0.0;
			let linear_b = id_b || ang_speed_b == 0.0;
			match (sa, sb) {
				(Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) if linear_a && linear_b => {
					return sphere_sphere_toi(c_a0, *ra, c_b0, *rb, rel_lin, eff_t_start, t_limit, cur_toi, delta_time);
				}
				(Shape::Sphere { radius: r }, Shape::Box { half_extents }) if linear_a && ang_speed_b == 0.0 => {
					let box_pose = if id_b { *obs.pose } else { obs.pose.compose(lp_b) };
					return sphere_box_toi(
						c_a0,
						*r,
						eff_lin_a,
						&box_pose,
						*half_extents,
						eff_lin_b,
						eff_t_start,
						t_limit,
						cur_toi,
						delta_time,
					);
				}
				(Shape::Box { half_extents }, Shape::Sphere { radius: r }) if ang_speed_a == 0.0 && linear_b => {
					let box_pose = if id_a { *body.pose } else { body.pose.compose(lp_a) };
					return sphere_box_toi(
						c_b0,
						*r,
						eff_lin_b,
						&box_pose,
						*half_extents,
						eff_lin_a,
						eff_t_start,
						t_limit,
						cur_toi,
						delta_time,
					);
				}
				(
					Shape::Sphere { radius: r_s },
					Shape::Capsule {
						radius: r_cap,
						height: cap_h,
					},
				) if linear_a && ang_speed_b == 0.0 => {
					let cap_pose = if id_b { *obs.pose } else { obs.pose.compose(lp_b) };
					return sphere_capsule_toi(
						c_a0,
						*r_s,
						eff_lin_a,
						&cap_pose,
						*r_cap,
						*cap_h,
						eff_lin_b,
						eff_t_start,
						t_limit,
						cur_toi,
						delta_time,
					);
				}
				(
					Shape::Capsule {
						radius: r_cap,
						height: cap_h,
					},
					Shape::Sphere { radius: r_s },
				) if ang_speed_a == 0.0 && linear_b => {
					let cap_pose = if id_a { *body.pose } else { body.pose.compose(lp_a) };
					return sphere_capsule_toi(
						c_b0,
						*r_s,
						eff_lin_b,
						&cap_pose,
						*r_cap,
						*cap_h,
						eff_lin_a,
						eff_t_start,
						t_limit,
						cur_toi,
						delta_time,
					);
				}
				_ => {}
			}

			let static_b = eff_lin_b.length_squared() == 0.0 && eff_ang_b.length_squared() == 0.0;
			let static_pose_b = if id_b { *obs.pose } else { obs.pose.compose(lp_b) };
			let no_ang_a = ang_speed_a == 0.0;
			let mut current_time = eff_t_start;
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
					if iter == 0 && current_time == 0.0 {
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
							cur_toi,
						);
					}
					let touch_speed = last_total_closing.max(1e-3);
					let touch_time =
						(current_time + (dist + PhysicsConstants::LINEAR_SLOP) / touch_speed).min(delta_time);
					return (touch_time < cur_toi).then_some(touch_time);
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

		let mut local_toi = cur_toi;
		let mut local_hit = false;

		for &(sa, ref lp_a) in sub_a {
			if matches!(sa, Shape::StaticMesh(_) | Shape::Heightfield(_)) {
				continue;
			}
			let id_a = is_identity_pose(lp_a);
			let shape_r_a = if is_single_a {
				bound_r_a
			} else {
				compute_shape_bounding_radius(sa)
			};
			let r_max_a = if is_single_a && id_a {
				rot_radius_a
			} else {
				rotational_max_radius(sa, lp_a)
			};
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
									shape_r_a
								} else {
									lp_a.position.length() + shape_r_a
								};
								(body.pose.position, r, None)
							}
						};

						let use_slab = obs_no_rot && inv_obs_opt.is_some();
						let p0_local = inv_obs.transform_point(center_world_0);
						let v_local = inv_obs.transform_vector(rel_lin);
						let v_len_sq = v_local.length_squared();
						let r_pad = r_bound + 0.5 * PhysicsConstants::LINEAR_SLOP + 1e-5;

						let eval_tri = |tri: &Triangle, best_toi: f32| -> Option<f32> {
							if use_slab {
								if best_toi <= 0.0 {
									return None;
								}
								let dp = v_local * best_toi;
								let slab = swept_sphere_tri_slab(p0_local, dp, r_pad, tri)?;
								if let Some(radius) = analytic_sphere_radius {
									let sweep = SphereSweep {
										p0: p0_local,
										v: v_local,
										v_len_sq,
										v_speed: rel_lin_speed,
										radius,
										delta_time,
									};
									sphere_triangle_toi(&sweep, tri, &slab, best_toi)
								} else {
									let t_start = slab.u_enter * best_toi;
									let t_end = (slab.u_exit * best_toi + 1e-6).min(best_toi);
									let tri_shape = Shape::Triangle(*tri);
									check_convex_toi(
										sa,
										lp_a,
										id_a,
										r_max_a,
										shape_r_a,
										&tri_shape,
										lp_b,
										0.0,
										compute_shape_bounding_radius(&tri_shape),
										t_start,
										t_end,
										best_toi,
									)
								}
							} else {
								let tri_shape = Shape::Triangle(*tri);
								let tri_r = compute_shape_bounding_radius(&tri_shape);
								let r_max_b = if ang_speed_b < 1e-4 {
									0.0
								} else {
									rotational_max_radius(&tri_shape, lp_b)
								};
								check_convex_toi(
									sa,
									lp_a,
									id_a,
									r_max_a,
									shape_r_a,
									&tri_shape,
									lp_b,
									r_max_b,
									tri_r,
									0.0,
									delta_time,
									best_toi,
								)
							}
						};

						let build_qaabb = || {
							let mut qaabb = sweep_aabb.transform_by_pose(&inv_obs).expanded(Vec3::splat(1e-3));
							if eff_lin_b.length_squared() > 1e-8 || ang_speed_b > 1e-4 {
								let b_rad = rotational_max_radius(sb, lp_b);
								let margin = (ang_speed_b * b_rad + eff_lin_b.length()) * delta_time;
								qaabb = qaabb.expanded(Vec3::splat(margin));
							}
							qaabb
						};

						match sb {
							Shape::StaticMesh(mesh) => {
								if use_slab && v_len_sq > 1e-12 {
									mesh.query_ray_swept(
										p0_local,
										v_local,
										Vec3::splat(r_pad),
										local_toi,
										|tri, best_t| {
											if let Some(t) = eval_tri(tri, local_toi)
												&& t < local_toi
											{
												local_toi = t;
												local_hit = true;
												*best_t = t;
											}
										},
									);
								} else {
									let qaabb = build_qaabb();
									mesh.query_triangles(&qaabb, |tri| {
										if let Some(t) = eval_tri(tri, local_toi)
											&& t < local_toi
										{
											local_toi = t;
											local_hit = true;
										}
									});
								}
							}
							Shape::Heightfield(hf) => {
								let qaabb = build_qaabb();
								hf.query_triangles(&qaabb, |tri| {
									if let Some(t) = eval_tri(tri, local_toi)
										&& t < local_toi
									{
										local_toi = t;
										local_hit = true;
									}
								});
							}
							_ => {}
						}
					}
					_ => {
						let shape_r_b = if is_single_b {
							obs.collider.bounding_radius()
						} else {
							compute_shape_bounding_radius(sb)
						};
						let id_b = is_identity_pose(lp_b);
						let r_max_b = if is_single_b && id_b {
							if matches!(sb, Shape::Sphere { .. }) { 0.0 } else { shape_r_b }
						} else {
							rotational_max_radius(sb, lp_b)
						};
						if let Some(t) = check_convex_toi(
							sa,
							lp_a,
							id_a,
							r_max_a,
							shape_r_a,
							sb,
							lp_b,
							r_max_b,
							shape_r_b,
							0.0,
							delta_time,
							local_toi,
						) && t < local_toi
						{
							local_toi = t;
							local_hit = true;
						}
					}
				}
			}
		}

		local_hit.then_some(local_toi)
	};

	if lin_speed_a > 1e-6 {
		let (sweep_origin, sweep_expand) = if ang_speed_a * delta_time * bound_r_a < 1e-5 {
			(current_aabb.center(), current_aabb.half_extents() + Vec3::splat(1e-4))
		} else {
			(body.pose.position, Vec3::splat(bound_r_a + 1e-4))
		};
		if !static_bvh.is_empty() {
			static_bvh.query_ray_swept(sweep_origin, eff_lin_a, sweep_expand, time_of_impact, |obs, best_t| {
				if let Some(t) = test_obstacle(obs, time_of_impact)
					&& t < time_of_impact
				{
					time_of_impact = t;
					has_collision = true;
					*best_t = t;
				}
			});
		}
		if !dynamic_bvh.is_empty() {
			dynamic_bvh.query_ray_swept(sweep_origin, eff_lin_a, sweep_expand, time_of_impact, |obs, best_t| {
				if let Some(t) = test_obstacle(obs, time_of_impact)
					&& t < time_of_impact
				{
					time_of_impact = t;
					has_collision = true;
					*best_t = t;
				}
			});
		}
	} else {
		if !static_bvh.is_empty() {
			static_bvh.query_aabb_4wide(&sweep_aabb, |obs| {
				if let Some(t) = test_obstacle(obs, time_of_impact)
					&& t < time_of_impact
				{
					time_of_impact = t;
					has_collision = true;
				}
			});
		}
		if !dynamic_bvh.is_empty() {
			dynamic_bvh.query_aabb_4wide(&sweep_aabb, |obs| {
				if let Some(t) = test_obstacle(obs, time_of_impact)
					&& t < time_of_impact
				{
					time_of_impact = t;
					has_collision = true;
				}
			});
		}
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
		if !passes_ccd_motion_threshold(&storage.states[d], &storage.motions_hot[d], &storage.colliders[d], delta_time) {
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
	update_chunks: &mut Vec<Vec<CcdUpdate>>,
) -> bool {
	updates.clear();
	if candidates.is_empty() {
		return false;
	}

	updates.reserve(candidates.len());
	#[cfg(feature = "parallel")]
	if thread_count > 1 && candidates.len() >= CCD_PAR_THRESHOLD {
		let chunk = candidates.len().div_ceil(thread_count * 2).clamp(4, 32);
		let num_chunks = candidates.len().div_ceil(chunk);
		if update_chunks.len() < num_chunks {
			update_chunks.resize_with(num_chunks, Vec::new);
		}
		candidates
			.par_chunks(chunk)
			.zip(update_chunks[..num_chunks].par_iter_mut())
			.for_each(|(slice, local)| {
				local.clear();
				local.extend(slice.iter().filter_map(|&(h, d)| {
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
			});
		for local in &mut update_chunks[..num_chunks] {
			updates.append(local);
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
		storage.motions_hot[d].linear_velocity = up.new_vel;
		storage.states[d].set_ccd_integrated(true);
		storage.colliders[d].aabb_dirty = true;
		storage.update_world_inertia(d);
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
