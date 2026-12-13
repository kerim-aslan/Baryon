// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::types::{
	Block2x2, PrecomputedManifold, PrecomputedPoint, SolverBody, WARM_START_CONTACT_FACTOR, WARM_START_TANGENT_FACTOR,
	apply_vel_raw, dir_inv_mass, pair_mut,
};
#[cfg(feature = "parallel")]
use super::types::AtomicSolverVel;
use baryon_collision::ContactManifold;
use baryon_core::PhysicsConstants;
use baryon_math::{Mat3, Pose, Vec3, integrate_quat_delta};

pub(super) fn prestep_contact(
	m: &ContactManifold,
	store_idx: usize,
	idx_a: usize,
	idx_b: usize,
	ba: &SolverBody,
	bb: &SolverBody,
	inv_dt: f32,
) -> PrecomputedManifold {
	let (tangent1, tangent2) = if m.tangent1.length_squared() > 0.5 && m.tangent2.length_squared() > 0.5 {
		(m.tangent1, m.tangent2)
	} else {
		let n = m.normal;
		let t1 = if n.x.abs() >= 0.57735 {
			Vec3::new(n.y, -n.x, 0.0).normalize_or_zero()
		} else {
			Vec3::new(0.0, n.z, -n.y).normalize_or_zero()
		};
		(t1, n.cross(t1))
	};

	let restitution = m
		.restitution_override
		.unwrap_or_else(|| ba.restitution.max(bb.restitution));
	let friction = m
		.friction_override
		.unwrap_or_else(|| (ba.friction * bb.friction).sqrt());
	let rolling_friction = m
		.rolling_friction_override
		.unwrap_or_else(|| ba.rolling_friction.max(bb.rolling_friction));

	let eff_inv_mass_n = dir_inv_mass(ba.inv_mass_vec, m.normal) + dir_inv_mass(bb.inv_mass_vec, m.normal);
	let eff_inv_mass_t1 = dir_inv_mass(ba.inv_mass_vec, tangent1) + dir_inv_mass(bb.inv_mass_vec, tangent1);
	let eff_inv_mass_t2 = dir_inv_mass(ba.inv_mass_vec, tangent2) + dir_inv_mass(bb.inv_mass_vec, tangent2);

	let mut points = [PrecomputedPoint::default(); 4];
	for (i, src) in m.contacts[..m.contact_count].iter().enumerate() {
		let (src_n, src_t1, src_t2) = if src.penetration < 0.0 {
			(0.0, 0.0, 0.0)
		} else {
			(src.normal_impulse, src.tangent_impulse1, src.tangent_impulse2)
		};
		let r_a = ba.pose.orientation * src.local_point_a;
		let r_b = bb.pose.orientation * src.local_point_b;

		let r_a_n = r_a.cross(m.normal);
		let r_b_n = r_b.cross(m.normal);
		let inv_n = eff_inv_mass_n + (ba.inv_inertia * r_a_n).dot(r_a_n) + (bb.inv_inertia * r_b_n).dot(r_b_n);
		let normal_mass = if inv_n > 1e-15 { inv_n.recip() } else { 0.0 };

		let r_a_t1 = r_a.cross(tangent1);
		let r_b_t1 = r_b.cross(tangent1);
		let inv_t1 = eff_inv_mass_t1 + (ba.inv_inertia * r_a_t1).dot(r_a_t1) + (bb.inv_inertia * r_b_t1).dot(r_b_t1);
		let tangent_mass1 = if inv_t1 > 1e-15 { inv_t1.recip() } else { 0.0 };

		let r_a_t2 = r_a.cross(tangent2);
		let r_b_t2 = r_b.cross(tangent2);
		let inv_t2 = eff_inv_mass_t2 + (ba.inv_inertia * r_a_t2).dot(r_a_t2) + (bb.inv_inertia * r_b_t2).dot(r_b_t2);
		let tangent_mass2 = if inv_t2 > 1e-15 { inv_t2.recip() } else { 0.0 };

		let v_a = ba.linear_velocity + ba.angular_velocity.cross(r_a);
		let v_b = bb.linear_velocity + bb.angular_velocity.cross(r_b);
		let normal_vel = (v_a - v_b).dot(m.normal);

		let mut velocity_bias = 0.0;
		if src.penetration < 0.0 {
			velocity_bias = src.penetration * inv_dt;
		} else if normal_vel < -PhysicsConstants::RESTITUTION_VELOCITY_THRESHOLD {
			velocity_bias = -restitution * normal_vel;
		}

		points[i] = PrecomputedPoint {
			r_a,
			r_b,
			normal_mass,
			tangent_mass1,
			tangent_mass2,
			velocity_bias,
			normal_impulse: src_n * WARM_START_CONTACT_FACTOR,
			tangent_impulse1: src_t1 * WARM_START_TANGENT_FACTOR,
			tangent_impulse2: src_t2 * WARM_START_TANGENT_FACTOR,
		};
	}

	let block_01 = if m.contact_count >= 2 {
		Block2x2::from_contact_pair(
			ba,
			bb,
			m.normal,
			eff_inv_mass_n,
			(points[0].r_a, points[0].r_b),
			(points[1].r_a, points[1].r_b),
		)
	} else {
		Block2x2::default()
	};
	let block_23 = if m.contact_count == 4 {
		Block2x2::from_contact_pair(
			ba,
			bb,
			m.normal,
			eff_inv_mass_n,
			(points[2].r_a, points[2].r_b),
			(points[3].r_a, points[3].r_b),
		)
	} else {
		Block2x2::default()
	};

	PrecomputedManifold {
		store_idx,
		idx_a,
		idx_b,
		normal: m.normal,
		tangent1,
		tangent2,
		friction,
		rolling_friction,
		tangent_velocity: m.tangent_velocity,
		rolling_impulse: Vec3::ZERO,
		contact_count: m.contact_count,
		points,
		block_01,
		block_23,
	}
}

#[inline]
pub(super) fn warm_start_contact_core(
	pm: &PrecomputedManifold,
	ba: &SolverBody,
	bb: &SolverBody,
	va: &mut Vec3,
	wa: &mut Vec3,
	vb: &mut Vec3,
	wb: &mut Vec3,
) {
	if pm.idx_a == pm.idx_b {
		return;
	}
	for pt in &pm.points[..pm.contact_count] {
		let total_imp =
			pm.normal * pt.normal_impulse + pm.tangent1 * pt.tangent_impulse1 + pm.tangent2 * pt.tangent_impulse2;
		apply_vel_raw(
			va,
			wa,
			ba.inv_mass_vec,
			ba.inv_inertia,
			ba.is_dynamic,
			total_imp,
			pt.r_a.cross(total_imp),
		);
		apply_vel_raw(
			vb,
			wb,
			bb.inv_mass_vec,
			bb.inv_inertia,
			bb.is_dynamic,
			-total_imp,
			-pt.r_b.cross(total_imp),
		);
	}
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_contact_normal_pair_block_core(
	va: &mut Vec3,
	wa: &mut Vec3,
	inv_mass_a: Vec3,
	inv_i_a: Mat3,
	dyn_a: bool,
	vb: &mut Vec3,
	wb: &mut Vec3,
	inv_mass_b: Vec3,
	inv_i_b: Mat3,
	dyn_b: bool,
	n: Vec3,
	block: &Block2x2,
	pts: &mut [PrecomputedPoint],
	indices: (usize, usize),
	use_bias: bool,
) {
	let (i0, i1) = indices;
	let p0 = pts[i0];
	let p1 = pts[i1];
	let bias0 = if use_bias || p0.velocity_bias != 0.0 {
		p0.velocity_bias
	} else {
		0.0
	};
	let bias1 = if use_bias || p1.velocity_bias != 0.0 {
		p1.velocity_bias
	} else {
		0.0
	};

	let vn0 = ((*va + wa.cross(p0.r_a)) - (*vb + wb.cross(p0.r_b))).dot(n);
	let vn1 = ((*va + wa.cross(p1.r_a)) - (*vb + wb.cross(p1.r_b))).dot(n);

	let a0 = p0.normal_impulse;
	let a1 = p1.normal_impulse;
	let b0 = (vn0 - bias0) - (block.k00 * a0 + block.k01 * a1);
	let b1 = (vn1 - bias1) - (block.k01 * a0 + block.k11 * a1);

	let (x0, x1) = block.solve_lcp(b0, b1);
	let d0 = x0 - a0;
	let d1 = x1 - a1;
	pts[i0].normal_impulse = x0;
	pts[i1].normal_impulse = x1;

	let imp0 = n * d0;
	let imp1 = n * d1;
	let total_imp = imp0 + imp1;
	apply_vel_raw(
		va,
		wa,
		inv_mass_a,
		inv_i_a,
		dyn_a,
		total_imp,
		p0.r_a.cross(imp0) + p1.r_a.cross(imp1),
	);
	apply_vel_raw(
		vb,
		wb,
		inv_mass_b,
		inv_i_b,
		dyn_b,
		-total_imp,
		-(p0.r_b.cross(imp0) + p1.r_b.cross(imp1)),
	);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_contact_velocity_core(
	pm: &mut PrecomputedManifold,
	va: &mut Vec3,
	wa: &mut Vec3,
	inv_mass_a: Vec3,
	inv_i_a: Mat3,
	dyn_a: bool,
	vb: &mut Vec3,
	wb: &mut Vec3,
	inv_mass_b: Vec3,
	inv_i_b: Mat3,
	dyn_b: bool,
	use_bias: bool,
) {
	let n = pm.normal;
	let t1 = pm.tangent1;
	let t2 = pm.tangent2;

	for pt in &mut pm.points[..pm.contact_count] {
		let max_friction = pm.friction * pt.normal_impulse;
		let rel_vel_tan = ((*va + wa.cross(pt.r_a)) - (*vb + wb.cross(pt.r_b))) - pm.tangent_velocity;
		let old_t1 = pt.tangent_impulse1;
		let old_t2 = pt.tangent_impulse2;
		let mut new_t1 = if pt.tangent_mass1 > 0.0 {
			old_t1 - rel_vel_tan.dot(t1) * pt.tangent_mass1
		} else {
			old_t1
		};
		let mut new_t2 = if pt.tangent_mass2 > 0.0 {
			old_t2 - rel_vel_tan.dot(t2) * pt.tangent_mass2
		} else {
			old_t2
		};

		let mag_sq = new_t1 * new_t1 + new_t2 * new_t2;
		let max_f_sq = max_friction * max_friction;
		if mag_sq > max_f_sq {
			if max_friction > 0.0 && mag_sq > 1e-12 {
				let scale = max_friction / mag_sq.sqrt();
				new_t1 *= scale;
				new_t2 *= scale;
			} else {
				new_t1 = 0.0;
				new_t2 = 0.0;
			}
		}

		pt.tangent_impulse1 = new_t1;
		pt.tangent_impulse2 = new_t2;
		let fric_imp = t1 * (new_t1 - old_t1) + t2 * (new_t2 - old_t2);
		apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, fric_imp, pt.r_a.cross(fric_imp));
		apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, -fric_imp, -pt.r_b.cross(fric_imp));
	}

	let mut solved_mask = [false; 4];
	if pm.contact_count >= 2 && pm.block_01.valid {
		solve_contact_normal_pair_block_core(
			va,
			wa,
			inv_mass_a,
			inv_i_a,
			dyn_a,
			vb,
			wb,
			inv_mass_b,
			inv_i_b,
			dyn_b,
			n,
			&pm.block_01,
			&mut pm.points,
			(0, 1),
			use_bias,
		);
		solved_mask[0] = true;
		solved_mask[1] = true;
	}
	if pm.contact_count == 4 && pm.block_23.valid {
		solve_contact_normal_pair_block_core(
			va,
			wa,
			inv_mass_a,
			inv_i_a,
			dyn_a,
			vb,
			wb,
			inv_mass_b,
			inv_i_b,
			dyn_b,
			n,
			&pm.block_23,
			&mut pm.points,
			(2, 3),
			use_bias,
		);
		solved_mask[2] = true;
		solved_mask[3] = true;
	}

	for (idx, pt) in pm.points[..pm.contact_count].iter_mut().enumerate() {
		if solved_mask[idx] || pt.normal_mass <= 0.0 {
			continue;
		}
		let bias = if use_bias || pt.velocity_bias != 0.0 {
			pt.velocity_bias
		} else {
			0.0
		};
		let rel_vel = (*va + wa.cross(pt.r_a)) - (*vb + wb.cross(pt.r_b));
		let jn_cand = (bias - rel_vel.dot(n)) * pt.normal_mass;
		let old_n = pt.normal_impulse;
		pt.normal_impulse = (old_n + jn_cand).max(0.0);
		let jn = pt.normal_impulse - old_n;

		let imp = n * jn;
		apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, imp, pt.r_a.cross(imp));
		apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, -imp, -pt.r_b.cross(imp));
	}

	if pm.rolling_friction > 0.0 {
		let total_normal: f32 = pm.points[..pm.contact_count].iter().map(|p| p.normal_impulse).sum();
		if total_normal > 0.0 {
			let max_roll = pm.rolling_friction * total_normal;
			let rel_ang = *wa - *wb;
			let rel_speed = rel_ang.length();
			let step_j = if rel_speed > PhysicsConstants::ROLLING_FRICTION_ANGULAR_VELOCITY_THRESHOLD {
				let dir = rel_ang / rel_speed;
				let inv_ang = (inv_i_a * dir).dot(dir) + (inv_i_b * dir).dot(dir);
				if inv_ang > 1e-15 {
					-dir * (rel_speed / inv_ang)
				} else {
					Vec3::ZERO
				}
			} else {
				Vec3::ZERO
			};
			let mut new_roll = pm.rolling_impulse + step_j;
			let len = new_roll.length();
			if len > max_roll {
				new_roll = if len > 1e-12 {
					new_roll * (max_roll / len)
				} else {
					Vec3::ZERO
				};
			}
			let d_roll = new_roll - pm.rolling_impulse;
			pm.rolling_impulse = new_roll;
			apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, Vec3::ZERO, d_roll);
			apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, Vec3::ZERO, -d_roll);
		}
	}
}

pub(super) fn solve_contact_velocity(pm: &mut PrecomputedManifold, bodies: &mut [SolverBody], use_bias: bool) {
	let Some((ba, bb)) = pair_mut(bodies, pm.idx_a, pm.idx_b) else {
		return;
	};
	solve_contact_velocity_core(
		pm,
		&mut ba.linear_velocity,
		&mut ba.angular_velocity,
		ba.inv_mass_vec,
		ba.inv_inertia,
		ba.is_dynamic,
		&mut bb.linear_velocity,
		&mut bb.angular_velocity,
		bb.inv_mass_vec,
		bb.inv_inertia,
		bb.is_dynamic,
		use_bias,
	);
}

#[cfg(feature = "parallel")]
#[inline]
pub(super) fn warm_start_contact_atomic(
	pm: &PrecomputedManifold,
	bodies: &[SolverBody],
	atomic_vels: &[AtomicSolverVel],
) {
	if pm.idx_a == pm.idx_b {
		return;
	}
	let ba = &bodies[pm.idx_a];
	let bb = &bodies[pm.idx_b];
	let (mut va, mut wa) = atomic_vels[pm.idx_a].load();
	let (mut vb, mut wb) = atomic_vels[pm.idx_b].load();
	warm_start_contact_core(pm, ba, bb, &mut va, &mut wa, &mut vb, &mut wb);
	if ba.is_dynamic {
		atomic_vels[pm.idx_a].store(va, wa);
	}
	if bb.is_dynamic {
		atomic_vels[pm.idx_b].store(vb, wb);
	}
}

#[cfg(feature = "parallel")]
#[inline]
pub(super) fn solve_contact_velocity_atomic(
	pm: &mut PrecomputedManifold,
	bodies: &[SolverBody],
	atomic_vels: &[AtomicSolverVel],
	use_bias: bool,
) {
	if pm.idx_a == pm.idx_b {
		return;
	}
	let ba = &bodies[pm.idx_a];
	let bb = &bodies[pm.idx_b];
	let (mut va, mut wa) = atomic_vels[pm.idx_a].load();
	let (mut vb, mut wb) = atomic_vels[pm.idx_b].load();
	solve_contact_velocity_core(
		pm,
		&mut va,
		&mut wa,
		ba.inv_mass_vec,
		ba.inv_inertia,
		ba.is_dynamic,
		&mut vb,
		&mut wb,
		bb.inv_mass_vec,
		bb.inv_inertia,
		bb.is_dynamic,
		use_bias,
	);
	if ba.is_dynamic {
		atomic_vels[pm.idx_a].store(va, wa);
	}
	if bb.is_dynamic {
		atomic_vels[pm.idx_b].store(vb, wb);
	}
}

#[derive(Clone, Copy)]
pub(super) struct NgsManifold {
	pub(super) idx_a: u32,
	pub(super) idx_b: u32,
	pub(super) normal: Vec3,
	pub(super) eff_inv_mass_n: f32,
	pub(super) inv_mass_a_n: Vec3,
	pub(super) inv_mass_b_n: Vec3,
	pub(super) local_a: [Vec3; 4],
	pub(super) local_b: [Vec3; 4],
	pub(super) count: u8,
	pub(super) valid_mask: u8,
	pub(super) dyn_a: bool,
	pub(super) dyn_b: bool,
}

impl NgsManifold {
	#[inline]
	pub(super) fn inactive(idx_a: usize, idx_b: usize) -> Self {
		Self {
			idx_a: idx_a as u32,
			idx_b: idx_b as u32,
			normal: Vec3::ZERO,
			eff_inv_mass_n: 0.0,
			inv_mass_a_n: Vec3::ZERO,
			inv_mass_b_n: Vec3::ZERO,
			local_a: [Vec3::ZERO; 4],
			local_b: [Vec3::ZERO; 4],
			count: 0,
			valid_mask: 0,
			dyn_a: false,
			dyn_b: false,
		}
	}
}

#[inline]
pub(super) fn build_ngs_manifold(
	m: &ContactManifold,
	ia: usize,
	ib: usize,
	ba: &SolverBody,
	bb: &SolverBody,
) -> Option<NgsManifold> {
	if m.is_trigger_pair || m.contact_count == 0 || ia == ib || (!ba.is_dynamic && !bb.is_dynamic) {
		return None;
	}
	let count = m.contact_count.min(4);
	let n = m.normal;
	let dyn_a = ba.is_dynamic;
	let dyn_b = bb.is_dynamic;
	let mut valid_mask = 0u8;
	let mut local_a = [Vec3::ZERO; 4];
	let mut local_b = [Vec3::ZERO; 4];

	for i in 0..count {
		let cp = &m.contacts[i];
		if cp.penetration < 0.0 {
			continue;
		}
		valid_mask |= 1 << i;
		local_a[i] = if dyn_a {
			cp.local_point_a
		} else {
			Vec3::new((ba.pose.position + ba.pose.orientation * cp.local_point_a).dot(n), 0.0, 0.0)
		};
		local_b[i] = if dyn_b {
			cp.local_point_b
		} else {
			Vec3::new((bb.pose.position + bb.pose.orientation * cp.local_point_b).dot(n), 0.0, 0.0)
		};
	}

	if valid_mask == 0 {
		return None;
	}

	let inv_mass_a_n = ba.inv_mass_vec * n;
	let inv_mass_b_n = bb.inv_mass_vec * n;
	let eff_inv_mass_n = inv_mass_a_n.dot(n) + inv_mass_b_n.dot(n);

	Some(NgsManifold {
		idx_a: ia as u32,
		idx_b: ib as u32,
		normal: n,
		eff_inv_mass_n,
		inv_mass_a_n,
		inv_mass_b_n,
		local_a,
		local_b,
		count: count as u8,
		valid_mask,
		dyn_a,
		dyn_b,
	})
}

#[inline]
fn apply_ngs_pose_delta(pose: &mut Pose, mut dp: Vec3, mut dtheta: Vec3) -> bool {
	let dp_len_sq = dp.length_squared();
	let max_lin = PhysicsConstants::MAX_LINEAR_CORRECTION;
	if dp_len_sq > max_lin * max_lin {
		dp *= max_lin / dp_len_sq.sqrt();
	}
	pose.position += dp;

	let dth_sq = dtheta.length_squared();
	let max_ang = PhysicsConstants::MAX_ANGULAR_CORRECTION;
	if dth_sq > max_ang * max_ang {
		dtheta *= max_ang / dth_sq.sqrt();
	}
	if dth_sq > 1e-24 {
		pose.orientation = integrate_quat_delta(pose.orientation, dtheta);
		true
	} else {
		false
	}
}

#[inline]
fn compute_p_base_n(nm: &NgsManifold, pose_a: &Pose, pose_b: &Pose) -> f32 {
	let n = nm.normal;
	match (nm.dyn_a, nm.dyn_b) {
		(true, true) => (pose_a.position - pose_b.position).dot(n),
		(true, false) => pose_a.position.dot(n),
		(false, true) => -pose_b.position.dot(n),
		(false, false) => 0.0,
	}
}

#[inline]
fn eval_contact_c(nm: &NgsManifold, i: usize, p_base_n: f32, n_la: Vec3, n_lb: Vec3) -> f32 {
	let term_a = if nm.dyn_a { nm.local_a[i].dot(n_la) } else { nm.local_a[i].x };
	let term_b = if nm.dyn_b { nm.local_b[i].dot(n_lb) } else { nm.local_b[i].x };
	let pen_live = -(p_base_n + term_a - term_b);
	if pen_live > PhysicsConstants::LINEAR_SLOP {
		((pen_live - PhysicsConstants::LINEAR_SLOP) * PhysicsConstants::POSITION_CORRECTION_FACTOR)
			.clamp(0.0, PhysicsConstants::MAX_LINEAR_CORRECTION)
	} else {
		0.0
	}
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_ngs_block_pair(
	nm: &NgsManifold,
	i0: usize,
	i1: usize,
	c0: f32,
	c1: f32,
	pose_a: &mut Pose,
	inv_i_a: &Mat3,
	pose_b: &mut Pose,
	inv_i_b: &Mat3,
) -> Option<(bool, bool, bool)> {
	let n = nm.normal;
	let mut k00 = nm.eff_inv_mass_n;
	let mut k11 = nm.eff_inv_mass_n;
	let mut k01 = nm.eff_inv_mass_n;

	let (ia_ra0, ia_ra1) = if nm.dyn_a {
		let ra0_n = (pose_a.orientation * nm.local_a[i0]).cross(n);
		let ra1_n = (pose_a.orientation * nm.local_a[i1]).cross(n);
		let ia0 = *inv_i_a * ra0_n;
		let ia1 = *inv_i_a * ra1_n;
		k00 += ia0.dot(ra0_n);
		k11 += ia1.dot(ra1_n);
		k01 += ia0.dot(ra1_n);
		(ia0, ia1)
	} else {
		(Vec3::ZERO, Vec3::ZERO)
	};

	let (ib_rb0, ib_rb1) = if nm.dyn_b {
		let rb0_n = (pose_b.orientation * nm.local_b[i0]).cross(n);
		let rb1_n = (pose_b.orientation * nm.local_b[i1]).cross(n);
		let ib0 = *inv_i_b * rb0_n;
		let ib1 = *inv_i_b * rb1_n;
		k00 += ib0.dot(rb0_n);
		k11 += ib1.dot(rb1_n);
		k01 += ib0.dot(rb1_n);
		(ib0, ib1)
	} else {
		(Vec3::ZERO, Vec3::ZERO)
	};

	let block = Block2x2::from_raw(k00, k11, k01);
	if !block.valid {
		return None;
	}
	let (dp0, dp1) = block.solve_lcp(-c0, -c1);
	let dp_tot = dp0 + dp1;
	if dp_tot > 0.0 {
		let rot_a = if nm.dyn_a {
			apply_ngs_pose_delta(pose_a, nm.inv_mass_a_n * dp_tot, ia_ra0 * dp0 + ia_ra1 * dp1)
		} else {
			false
		};
		let rot_b = if nm.dyn_b {
			apply_ngs_pose_delta(pose_b, -nm.inv_mass_b_n * dp_tot, -(ib_rb0 * dp0 + ib_rb1 * dp1))
		} else {
			false
		};
		Some((true, rot_a, rot_b))
	} else {
		Some((false, false, false))
	}
}

#[inline]
fn solve_ngs_manifold_core(
	nm: &NgsManifold,
	pose_a: &mut Pose,
	inv_i_a: &Mat3,
	pose_b: &mut Pose,
	inv_i_b: &Mat3,
) -> bool {
	if nm.valid_mask == 0 {
		return false;
	}

	let n = nm.normal;
	let count = nm.count as usize;
	let mut n_la = if nm.dyn_a {
		pose_a.orientation.conjugate() * n
	} else {
		Vec3::ZERO
	};
	let mut n_lb = if nm.dyn_b {
		pose_b.orientation.conjugate() * n
	} else {
		Vec3::ZERO
	};
	let mut p_base_n = compute_p_base_n(nm, pose_a, pose_b);

	let mut c_target = [0.0_f32; 4];
	let mut active_mask = 0u8;
	let mut bits = nm.valid_mask;
	while bits != 0 {
		let i = bits.trailing_zeros() as usize;
		bits &= bits - 1;
		let c = eval_contact_c(nm, i, p_base_n, n_la, n_lb);
		if c > 1e-6 {
			c_target[i] = c;
			active_mask |= 1 << i;
		}
	}

	if active_mask == 0 {
		return false;
	}

	let mut solved_mask = 0u8;
	let mut moved = false;
	let mut changed = false;

	if count >= 2
		&& (active_mask & 0b0011) == 0b0011
		&& let Some((pair_moved, rot_a, rot_b)) =
			solve_ngs_block_pair(nm, 0, 1, c_target[0], c_target[1], pose_a, inv_i_a, pose_b, inv_i_b)
	{
		solved_mask |= 0b0011;
		if pair_moved {
			moved = true;
			changed = true;
			if count > 2 {
				p_base_n = compute_p_base_n(nm, pose_a, pose_b);
				if rot_a {
					n_la = pose_a.orientation.conjugate() * n;
				}
				if rot_b {
					n_lb = pose_b.orientation.conjugate() * n;
				}
			}
		}
	}

	let mut c23_fresh = false;
	if count == 4 {
		let (c2, c3) = if moved {
			c23_fresh = true;
			let c2 = if (nm.valid_mask & (1 << 2)) != 0 {
				eval_contact_c(nm, 2, p_base_n, n_la, n_lb)
			} else {
				0.0
			};
			let c3 = if (nm.valid_mask & (1 << 3)) != 0 {
				eval_contact_c(nm, 3, p_base_n, n_la, n_lb)
			} else {
				0.0
			};
			c_target[2] = c2;
			c_target[3] = c3;
			(c2, c3)
		} else {
			(c_target[2], c_target[3])
		};

		if c2 > 1e-6 && c3 > 1e-6 {
			if let Some((pair_moved, rot_a, rot_b)) =
				solve_ngs_block_pair(nm, 2, 3, c2, c3, pose_a, inv_i_a, pose_b, inv_i_b)
			{
				solved_mask |= 0b1100;
				if pair_moved {
					moved = true;
					changed = true;
					c23_fresh = false;
					if (nm.valid_mask & !solved_mask) != 0 {
						p_base_n = compute_p_base_n(nm, pose_a, pose_b);
						if rot_a {
							n_la = pose_a.orientation.conjugate() * n;
						}
						if rot_b {
							n_lb = pose_b.orientation.conjugate() * n;
						}
					}
				}
			}
		} else {
			if (nm.valid_mask & (1 << 2)) != 0 && c2 <= 1e-6 {
				solved_mask |= 1 << 2;
			}
			if (nm.valid_mask & (1 << 3)) != 0 && c3 <= 1e-6 {
				solved_mask |= 1 << 3;
			}
		}
	}

	let mut remaining = nm.valid_mask & !solved_mask;
	while remaining != 0 {
		let i = remaining.trailing_zeros() as usize;
		remaining &= remaining - 1;
		let c = if !moved || (c23_fresh && i >= 2) {
			c_target[i]
		} else {
			eval_contact_c(nm, i, p_base_n, n_la, n_lb)
		};
		if c <= 1e-6 {
			continue;
		}
		let mut inv_n = nm.eff_inv_mass_n;
		let ia_ra = if nm.dyn_a {
			let ra_n = (pose_a.orientation * nm.local_a[i]).cross(n);
			let ia = *inv_i_a * ra_n;
			inv_n += ia.dot(ra_n);
			ia
		} else {
			Vec3::ZERO
		};
		let ib_rb = if nm.dyn_b {
			let rb_n = (pose_b.orientation * nm.local_b[i]).cross(n);
			let ib = *inv_i_b * rb_n;
			inv_n += ib.dot(rb_n);
			ib
		} else {
			Vec3::ZERO
		};
		if inv_n > 1e-15 {
			let dp = c / inv_n;
			let rot_a = if nm.dyn_a {
				apply_ngs_pose_delta(pose_a, nm.inv_mass_a_n * dp, ia_ra * dp)
			} else {
				false
			};
			let rot_b = if nm.dyn_b {
				apply_ngs_pose_delta(pose_b, -nm.inv_mass_b_n * dp, -ib_rb * dp)
			} else {
				false
			};
			moved = true;
			changed = true;
			if remaining != 0 {
				p_base_n = compute_p_base_n(nm, pose_a, pose_b);
				if rot_a {
					n_la = pose_a.orientation.conjugate() * n;
				}
				if rot_b {
					n_lb = pose_b.orientation.conjugate() * n;
				}
			}
		}
	}

	changed
}

#[inline]
pub(super) fn solve_ngs_manifold(nm: &NgsManifold, poses: &mut [Pose], inv_inertias: &[Mat3]) {
	if nm.valid_mask == 0 {
		return;
	}
	let ia = nm.idx_a as usize;
	let ib = nm.idx_b as usize;
	let mut pose_a = poses[ia];
	let mut pose_b = poses[ib];
	if solve_ngs_manifold_core(nm, &mut pose_a, &inv_inertias[ia], &mut pose_b, &inv_inertias[ib]) {
		if nm.dyn_a {
			poses[ia] = pose_a;
		}
		if nm.dyn_b {
			poses[ib] = pose_b;
		}
	}
}

#[cfg(feature = "parallel")]
#[inline]
pub(super) fn solve_ngs_manifold_split(
	nm: &NgsManifold,
	poses: &[Pose],
	inv_inertias: &[Mat3],
) -> (Pose, Pose, bool) {
	let ia = nm.idx_a as usize;
	let ib = nm.idx_b as usize;
	let mut pose_a = poses[ia];
	let mut pose_b = poses[ib];
	let changed = if nm.valid_mask != 0 {
		solve_ngs_manifold_core(nm, &mut pose_a, &inv_inertias[ia], &mut pose_b, &inv_inertias[ib])
	} else {
		false
	};
	(pose_a, pose_b, changed)
}

#[cfg(test)]
mod tests {
	use super::*;
	use baryon_collision::ContactPoint;
	use baryon_core::{BodyHandle, BodyState, BodyType, MassProps, Material, Motion};

	fn make_solver_body(pos: Vec3, vel: Vec3, is_dynamic: bool) -> SolverBody {
		let mass_props = MassProps::default();
		let mut state = BodyState {
			body_type: if is_dynamic {
				BodyType::Dynamic
			} else {
				BodyType::Static
			},
			..BodyState::default()
		};
		state.set_sleeping(false);
		let motion = Motion {
			linear_velocity: vel,
			..Motion::default()
		};
		let material = Material {
			friction: 0.5,
			restitution: 0.0,
			rolling_friction: 0.0,
		};
		SolverBody::from_components(
			BodyHandle::default(),
			&Pose::from_position(pos),
			&motion,
			&mass_props,
			&material,
			&state,
		)
	}

	#[test]
	fn prestep_contact_speculative_zeros_warm_start_and_computes_tangent_fallback() {
		let ba = make_solver_body(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, -5.0, 0.0), true);
		let bb = make_solver_body(Vec3::ZERO, Vec3::ZERO, false);

		let mut m = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		m.normal = Vec3::Y;
		m.penetration = -0.02;
		m.tangent1 = Vec3::ZERO;
		m.tangent2 = Vec3::ZERO;
		m.friction_override = Some(0.8);
		m.restitution_override = Some(0.25);
		m.add_contact(ContactPoint {
			world_position: Vec3::new(0.0, 0.5, 0.0),
			local_point_a: Vec3::new(0.0, -0.5, 0.0),
			local_point_b: Vec3::new(0.0, 0.5, 0.0),
			penetration: -0.02, // speculative gap
			normal_impulse: 9.0,
			tangent_impulse1: 2.0,
			tangent_impulse2: -1.0,
			..Default::default()
		});

		let pm = prestep_contact(&m, 0, 0, 1, &ba, &bb, 60.0);
		assert!((pm.friction - 0.8).abs() < 1e-6);
		assert!((pm.tangent1.length() - 1.0).abs() < 1e-4);
		assert!((pm.tangent2.length() - 1.0).abs() < 1e-4);
		assert!(pm.tangent1.dot(pm.normal).abs() < 1e-4);
		assert_eq!(pm.points[0].normal_impulse, 0.0, "speculative contact must not warm-start");
		assert_eq!(pm.points[0].tangent_impulse1, 0.0);
		assert!(pm.points[0].normal_mass > 0.0);
	}

	#[test]
	fn solve_contact_velocity_stops_approaching_body_and_clamps_friction() {
		let mut bodies = [
			make_solver_body(Vec3::new(0.0, 0.98, 0.0), Vec3::new(4.0, -6.0, 0.0), true),
			make_solver_body(Vec3::ZERO, Vec3::ZERO, false),
		];
		let mut m = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		m.normal = Vec3::Y;
		m.penetration = 0.02;
		m.compute_tangents();
		m.add_contact(ContactPoint {
			world_position: Vec3::new(0.0, 0.5, 0.0),
			local_point_a: Vec3::new(0.0, -0.48, 0.0),
			local_point_b: Vec3::new(0.0, 0.5, 0.0),
			penetration: 0.02,
			..Default::default()
		});

		let mut pm = prestep_contact(&m, 0, 0, 1, &bodies[0], &bodies[1], 60.0);
		for _ in 0..8 {
			solve_contact_velocity(&mut pm, &mut bodies, true);
		}
		assert!(bodies[0].linear_velocity.y >= -1e-3, "downward velocity must be arrested");
		assert!(bodies[0].linear_velocity.x < 4.0, "friction must decelerate sliding velocity");
		assert!(pm.points[0].normal_impulse > 0.0);
		let tang_mag = pm.points[0].tangent_impulse1.hypot(pm.points[0].tangent_impulse2);
		assert!(
			tang_mag <= pm.friction * pm.points[0].normal_impulse + 1e-3,
			"Coulomb friction cone violated: {tang_mag} > {} * {}",
			pm.friction,
			pm.points[0].normal_impulse
		);
	}
}
