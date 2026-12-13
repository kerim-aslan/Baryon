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
use baryon_math::{F32x4, Mask32x4, Mat3, Pose, Vec3, Vec3x4, integrate_quat_delta};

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

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PrecomputedPoint4 {
	r_a: Vec3x4,
	r_b: Vec3x4,
	normal_mass: F32x4,
	tangent_mass1: F32x4,
	tangent_mass2: F32x4,
	velocity_bias: F32x4,
	normal_impulse: F32x4,
	tangent_impulse1: F32x4,
	tangent_impulse2: F32x4,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Block2x2x4 {
	k00: F32x4,
	k11: F32x4,
	k01: F32x4,
	m00: F32x4,
	m11: F32x4,
	m01: F32x4,
}

impl Block2x2x4 {
	#[inline]
	fn from_blocks(b: [Block2x2; 4], valid: [bool; 4]) -> Self {
		let pack_or = |idx: usize, f: fn(&Block2x2) -> f32, fallback: f32| {
			if valid[idx] { f(&b[idx]) } else { fallback }
		};
		Self {
			k00: F32x4::new(
				pack_or(0, |x| x.k00, 1.0),
				pack_or(1, |x| x.k00, 1.0),
				pack_or(2, |x| x.k00, 1.0),
				pack_or(3, |x| x.k00, 1.0),
			),
			k11: F32x4::new(
				pack_or(0, |x| x.k11, 1.0),
				pack_or(1, |x| x.k11, 1.0),
				pack_or(2, |x| x.k11, 1.0),
				pack_or(3, |x| x.k11, 1.0),
			),
			k01: F32x4::new(
				pack_or(0, |x| x.k01, 0.0),
				pack_or(1, |x| x.k01, 0.0),
				pack_or(2, |x| x.k01, 0.0),
				pack_or(3, |x| x.k01, 0.0),
			),
			m00: F32x4::new(
				pack_or(0, |x| x.m00, 0.0),
				pack_or(1, |x| x.m00, 0.0),
				pack_or(2, |x| x.m00, 0.0),
				pack_or(3, |x| x.m00, 0.0),
			),
			m11: F32x4::new(
				pack_or(0, |x| x.m11, 0.0),
				pack_or(1, |x| x.m11, 0.0),
				pack_or(2, |x| x.m11, 0.0),
				pack_or(3, |x| x.m11, 0.0),
			),
			m01: F32x4::new(
				pack_or(0, |x| x.m01, 0.0),
				pack_or(1, |x| x.m01, 0.0),
				pack_or(2, |x| x.m01, 0.0),
				pack_or(3, |x| x.m01, 0.0),
			),
		}
	}

	#[inline]
	fn solve_lcp_4wide(&self, b0: F32x4, b1: F32x4) -> (F32x4, F32x4) {
		let x0_c1 = -(self.m00 * b0 + self.m01 * b1);
		let x1_c1 = -(self.m01 * b0 + self.m11 * b1);
		let c1 = x0_c1.cmp_ge_mask(F32x4::ZERO) & x1_c1.cmp_ge_mask(F32x4::ZERO);
		if c1.all() {
			return (x0_c1, x1_c1);
		}
		let x1_c2 = -b1 / self.k11;
		let c2 = !c1 & x1_c2.cmp_ge_mask(F32x4::ZERO) & (self.k01 * x1_c2 + b0).cmp_ge_mask(F32x4::ZERO);
		let x0_c3 = -b0 / self.k00;
		let c3 = !c1 & !c2 & x0_c3.cmp_ge_mask(F32x4::ZERO) & (self.k01 * x0_c3 + b1).cmp_ge_mask(F32x4::ZERO);
		let out0 = F32x4::select_mask(c1, x0_c1, F32x4::select_mask(c3, x0_c3, F32x4::ZERO));
		let out1 = F32x4::select_mask(c1, x1_c1, F32x4::select_mask(c2, x1_c2, F32x4::ZERO));
		(out0, out1)
	}
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Mat3x4 {
	x_axis: Vec3x4,
	y_axis: Vec3x4,
	z_axis: Vec3x4,
}

impl Mat3x4 {
	#[inline]
	fn from_mats(m: [Mat3; 4]) -> Self {
		Self {
			x_axis: Vec3x4::from_vecs([m[0].x_axis, m[1].x_axis, m[2].x_axis, m[3].x_axis]),
			y_axis: Vec3x4::from_vecs([m[0].y_axis, m[1].y_axis, m[2].y_axis, m[3].y_axis]),
			z_axis: Vec3x4::from_vecs([m[0].z_axis, m[1].z_axis, m[2].z_axis, m[3].z_axis]),
		}
	}

	#[inline]
	fn mul_vec3x4(&self, rhs: Vec3x4) -> Vec3x4 {
		(self.x_axis * rhs.x + self.y_axis * rhs.y) + self.z_axis * rhs.z
	}

	#[inline]
	fn as_mats(&self) -> [Mat3; 4] {
		let xs = self.x_axis.to_vecs();
		let ys = self.y_axis.to_vecs();
		let zs = self.z_axis.to_vecs();
		[
			Mat3::from_cols(xs[0], ys[0], zs[0]),
			Mat3::from_cols(xs[1], ys[1], zs[1]),
			Mat3::from_cols(xs[2], ys[2], zs[2]),
			Mat3::from_cols(xs[3], ys[3], zs[3]),
		]
	}
}

#[derive(Debug, Clone, Default)]
pub(super) struct ContactBatch4 {
	pub(super) cached_base: usize,
	idx_a: [usize; 4],
	idx_b: [usize; 4],
	dyn_a_mask: Mask32x4,
	dyn_b_mask: Mask32x4,
	dyn_a_bits: [bool; 4],
	dyn_b_bits: [bool; 4],
	inv_mass_a: Vec3x4,
	inv_mass_b: Vec3x4,
	inv_i_a: Mat3x4,
	inv_i_b: Mat3x4,
	normal: Vec3x4,
	tangent1: Vec3x4,
	tangent2: Vec3x4,
	tangent_velocity: Vec3x4,
	friction: F32x4,
	counts: [u8; 4],
	max_count: usize,
	active_pt_mask: [Mask32x4; 4],
	block_01_mask: Mask32x4,
	block_23_mask: Mask32x4,
	block_01: Block2x2x4,
	block_23: Block2x2x4,
	rem_pt_mask: [Mask32x4; 4],
	rem_pt_any: [bool; 4],
	points: [PrecomputedPoint4; 4],
	has_rolling: bool,
	rolling_friction: [f32; 4],
	rolling_impulse: [Vec3; 4],
}

impl ContactBatch4 {
	pub(super) fn pack(cached_base: usize, pms: &[PrecomputedManifold; 4], bodies: &[SolverBody]) -> Self {
		let lane_valid = [
			pms[0].idx_a != pms[0].idx_b,
			pms[1].idx_a != pms[1].idx_b,
			pms[2].idx_a != pms[2].idx_b,
			pms[3].idx_a != pms[3].idx_b,
		];
		let idx_a = [pms[0].idx_a, pms[1].idx_a, pms[2].idx_a, pms[3].idx_a];
		let idx_b = [pms[0].idx_b, pms[1].idx_b, pms[2].idx_b, pms[3].idx_b];
		let dyn_a_bits = [
			lane_valid[0] && bodies[idx_a[0]].is_dynamic,
			lane_valid[1] && bodies[idx_a[1]].is_dynamic,
			lane_valid[2] && bodies[idx_a[2]].is_dynamic,
			lane_valid[3] && bodies[idx_a[3]].is_dynamic,
		];
		let dyn_b_bits = [
			lane_valid[0] && bodies[idx_b[0]].is_dynamic,
			lane_valid[1] && bodies[idx_b[1]].is_dynamic,
			lane_valid[2] && bodies[idx_b[2]].is_dynamic,
			lane_valid[3] && bodies[idx_b[3]].is_dynamic,
		];
		let counts = [
			if lane_valid[0] { pms[0].contact_count.min(4) as u8 } else { 0 },
			if lane_valid[1] { pms[1].contact_count.min(4) as u8 } else { 0 },
			if lane_valid[2] { pms[2].contact_count.min(4) as u8 } else { 0 },
			if lane_valid[3] { pms[3].contact_count.min(4) as u8 } else { 0 },
		];
		let max_count = counts.iter().copied().max().unwrap_or(0) as usize;

		let b01_valid = [
			lane_valid[0] && pms[0].contact_count >= 2 && pms[0].block_01.valid,
			lane_valid[1] && pms[1].contact_count >= 2 && pms[1].block_01.valid,
			lane_valid[2] && pms[2].contact_count >= 2 && pms[2].block_01.valid,
			lane_valid[3] && pms[3].contact_count >= 2 && pms[3].block_01.valid,
		];
		let b23_valid = [
			lane_valid[0] && pms[0].contact_count == 4 && pms[0].block_23.valid,
			lane_valid[1] && pms[1].contact_count == 4 && pms[1].block_23.valid,
			lane_valid[2] && pms[2].contact_count == 4 && pms[2].block_23.valid,
			lane_valid[3] && pms[3].contact_count == 4 && pms[3].block_23.valid,
		];

		let mut active_pt_mask = [Mask32x4::FALSE; 4];
		let mut rem_pt_mask = [Mask32x4::FALSE; 4];
		let mut rem_pt_any = [false; 4];
		let mut points = [PrecomputedPoint4::default(); 4];
		for i in 0..max_count {
			let act = [
				i < counts[0] as usize,
				i < counts[1] as usize,
				i < counts[2] as usize,
				i < counts[3] as usize,
			];
			active_pt_mask[i] = Mask32x4::from_bools(act);
			let solved_in_block = match i {
				0 | 1 => b01_valid,
				2 | 3 => b23_valid,
				_ => [false; 4],
			};
			let rem = [
				act[0] && !solved_in_block[0] && pms[0].points[i].normal_mass > 0.0,
				act[1] && !solved_in_block[1] && pms[1].points[i].normal_mass > 0.0,
				act[2] && !solved_in_block[2] && pms[2].points[i].normal_mass > 0.0,
				act[3] && !solved_in_block[3] && pms[3].points[i].normal_mass > 0.0,
			];
			rem_pt_mask[i] = Mask32x4::from_bools(rem);
			rem_pt_any[i] = rem[0] || rem[1] || rem[2] || rem[3];

			let pt = |k: usize| {
				if act[k] {
					pms[k].points[i]
				} else {
					PrecomputedPoint::default()
				}
			};
			let (pt0, pt1, pt2, pt3) = (pt(0), pt(1), pt(2), pt(3));
			points[i] = PrecomputedPoint4 {
				r_a: Vec3x4::from_vecs([pt0.r_a, pt1.r_a, pt2.r_a, pt3.r_a]),
				r_b: Vec3x4::from_vecs([pt0.r_b, pt1.r_b, pt2.r_b, pt3.r_b]),
				normal_mass: F32x4::new(pt0.normal_mass, pt1.normal_mass, pt2.normal_mass, pt3.normal_mass),
				tangent_mass1: F32x4::new(
					pt0.tangent_mass1,
					pt1.tangent_mass1,
					pt2.tangent_mass1,
					pt3.tangent_mass1,
				),
				tangent_mass2: F32x4::new(
					pt0.tangent_mass2,
					pt1.tangent_mass2,
					pt2.tangent_mass2,
					pt3.tangent_mass2,
				),
				velocity_bias: F32x4::new(
					pt0.velocity_bias,
					pt1.velocity_bias,
					pt2.velocity_bias,
					pt3.velocity_bias,
				),
				normal_impulse: F32x4::new(
					pt0.normal_impulse,
					pt1.normal_impulse,
					pt2.normal_impulse,
					pt3.normal_impulse,
				),
				tangent_impulse1: F32x4::new(
					pt0.tangent_impulse1,
					pt1.tangent_impulse1,
					pt2.tangent_impulse1,
					pt3.tangent_impulse1,
				),
				tangent_impulse2: F32x4::new(
					pt0.tangent_impulse2,
					pt1.tangent_impulse2,
					pt2.tangent_impulse2,
					pt3.tangent_impulse2,
				),
			};
		}

		let rolling_friction = [
			if lane_valid[0] { pms[0].rolling_friction } else { 0.0 },
			if lane_valid[1] { pms[1].rolling_friction } else { 0.0 },
			if lane_valid[2] { pms[2].rolling_friction } else { 0.0 },
			if lane_valid[3] { pms[3].rolling_friction } else { 0.0 },
		];
		let has_rolling = rolling_friction.iter().any(|&rf| rf > 0.0);

		Self {
			cached_base,
			idx_a,
			idx_b,
			dyn_a_mask: Mask32x4::from_bools(dyn_a_bits),
			dyn_b_mask: Mask32x4::from_bools(dyn_b_bits),
			dyn_a_bits,
			dyn_b_bits,
			inv_mass_a: Vec3x4::from_vecs([
				bodies[idx_a[0]].inv_mass_vec,
				bodies[idx_a[1]].inv_mass_vec,
				bodies[idx_a[2]].inv_mass_vec,
				bodies[idx_a[3]].inv_mass_vec,
			]),
			inv_mass_b: Vec3x4::from_vecs([
				bodies[idx_b[0]].inv_mass_vec,
				bodies[idx_b[1]].inv_mass_vec,
				bodies[idx_b[2]].inv_mass_vec,
				bodies[idx_b[3]].inv_mass_vec,
			]),
			inv_i_a: Mat3x4::from_mats([
				bodies[idx_a[0]].inv_inertia,
				bodies[idx_a[1]].inv_inertia,
				bodies[idx_a[2]].inv_inertia,
				bodies[idx_a[3]].inv_inertia,
			]),
			inv_i_b: Mat3x4::from_mats([
				bodies[idx_b[0]].inv_inertia,
				bodies[idx_b[1]].inv_inertia,
				bodies[idx_b[2]].inv_inertia,
				bodies[idx_b[3]].inv_inertia,
			]),
			normal: Vec3x4::from_vecs([pms[0].normal, pms[1].normal, pms[2].normal, pms[3].normal]),
			tangent1: Vec3x4::from_vecs([pms[0].tangent1, pms[1].tangent1, pms[2].tangent1, pms[3].tangent1]),
			tangent2: Vec3x4::from_vecs([pms[0].tangent2, pms[1].tangent2, pms[2].tangent2, pms[3].tangent2]),
			tangent_velocity: Vec3x4::from_vecs([
				pms[0].tangent_velocity,
				pms[1].tangent_velocity,
				pms[2].tangent_velocity,
				pms[3].tangent_velocity,
			]),
			friction: F32x4::new(pms[0].friction, pms[1].friction, pms[2].friction, pms[3].friction),
			counts,
			max_count,
			active_pt_mask,
			block_01_mask: Mask32x4::from_bools(b01_valid),
			block_23_mask: Mask32x4::from_bools(b23_valid),
			block_01: Block2x2x4::from_blocks(
				[pms[0].block_01, pms[1].block_01, pms[2].block_01, pms[3].block_01],
				b01_valid,
			),
			block_23: Block2x2x4::from_blocks(
				[pms[0].block_23, pms[1].block_23, pms[2].block_23, pms[3].block_23],
				b23_valid,
			),
			rem_pt_mask,
			rem_pt_any,
			points,
			has_rolling,
			rolling_friction,
			rolling_impulse: [
				pms[0].rolling_impulse,
				pms[1].rolling_impulse,
				pms[2].rolling_impulse,
				pms[3].rolling_impulse,
			],
		}
	}
}

pub(super) fn unpack_contact_batches_impulses(batches: &[ContactBatch4], cached: &mut [PrecomputedManifold]) {
	for batch in batches {
		for i in 0..batch.max_count {
			let n_arr = batch.points[i].normal_impulse.to_array();
			let t1_arr = batch.points[i].tangent_impulse1.to_array();
			let t2_arr = batch.points[i].tangent_impulse2.to_array();
			for k in 0..4 {
				if i < batch.counts[k] as usize {
					let pt = &mut cached[batch.cached_base + k].points[i];
					pt.normal_impulse = n_arr[k];
					pt.tangent_impulse1 = t1_arr[k];
					pt.tangent_impulse2 = t2_arr[k];
				}
			}
		}
		if batch.has_rolling {
			for k in 0..4 {
				if batch.rolling_friction[k] > 0.0 {
					cached[batch.cached_base + k].rolling_impulse = batch.rolling_impulse[k];
				}
			}
		}
	}
}

#[inline]
fn apply_vel_4wide(
	lin_vel: &mut Vec3x4,
	ang_vel: &mut Vec3x4,
	inv_mass_vec: Vec3x4,
	inv_inertia: &Mat3x4,
	active_dyn_mask: Mask32x4,
	lin_imp: Vec3x4,
	ang_imp: Vec3x4,
) {
	let next_lin = *lin_vel + lin_imp.mul_components(inv_mass_vec);
	let next_ang = *ang_vel + inv_inertia.mul_vec3x4(ang_imp);
	*lin_vel = Vec3x4::select_mask(active_dyn_mask, next_lin, *lin_vel);
	*ang_vel = Vec3x4::select_mask(active_dyn_mask, next_ang, *ang_vel);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_contact_normal_pair_block_4wide(
	batch: &mut ContactBatch4,
	va: &mut Vec3x4,
	wa: &mut Vec3x4,
	vb: &mut Vec3x4,
	wb: &mut Vec3x4,
	block: Block2x2x4,
	block_mask: Mask32x4,
	indices: (usize, usize),
	use_bias: bool,
) {
	if !block_mask.any() {
		return;
	}
	let (i0, i1) = indices;
	let p0 = batch.points[i0];
	let p1 = batch.points[i1];
	let n = batch.normal;
	let bias0 = if use_bias {
		p0.velocity_bias
	} else {
		F32x4::select_mask(
			p0.velocity_bias.cmp_ne_mask(F32x4::ZERO),
			p0.velocity_bias,
			F32x4::ZERO,
		)
	};
	let bias1 = if use_bias {
		p1.velocity_bias
	} else {
		F32x4::select_mask(
			p1.velocity_bias.cmp_ne_mask(F32x4::ZERO),
			p1.velocity_bias,
			F32x4::ZERO,
		)
	};

	let vn0 = ((*va + wa.cross(p0.r_a)) - (*vb + wb.cross(p0.r_b))).dot(n);
	let vn1 = ((*va + wa.cross(p1.r_a)) - (*vb + wb.cross(p1.r_b))).dot(n);

	let a0 = p0.normal_impulse;
	let a1 = p1.normal_impulse;
	let b0 = (vn0 - bias0) - (block.k00 * a0 + block.k01 * a1);
	let b1 = (vn1 - bias1) - (block.k01 * a0 + block.k11 * a1);

	let (x0, x1) = block.solve_lcp_4wide(b0, b1);
	let d0 = x0 - a0;
	let d1 = x1 - a1;
	batch.points[i0].normal_impulse = F32x4::select_mask(block_mask, x0, a0);
	batch.points[i1].normal_impulse = F32x4::select_mask(block_mask, x1, a1);

	let imp0 = n * d0;
	let imp1 = n * d1;
	let total_imp = imp0 + imp1;
	apply_vel_4wide(
		va,
		wa,
		batch.inv_mass_a,
		&batch.inv_i_a,
		block_mask & batch.dyn_a_mask,
		total_imp,
		p0.r_a.cross(imp0) + p1.r_a.cross(imp1),
	);
	apply_vel_4wide(
		vb,
		wb,
		batch.inv_mass_b,
		&batch.inv_i_b,
		block_mask & batch.dyn_b_mask,
		-total_imp,
		-(p0.r_b.cross(imp0) + p1.r_b.cross(imp1)),
	);
}

#[inline]
fn solve_contact_velocity_4wide_core(
	batch: &mut ContactBatch4,
	va: &mut Vec3x4,
	wa: &mut Vec3x4,
	vb: &mut Vec3x4,
	wb: &mut Vec3x4,
	use_bias: bool,
) {
	let n = batch.normal;
	let t1 = batch.tangent1;
	let t2 = batch.tangent2;

	for i in 0..batch.max_count {
		let act = batch.active_pt_mask[i];
		let pt = &mut batch.points[i];
		let max_friction = batch.friction * pt.normal_impulse;
		let rel_vel_tan = ((*va + wa.cross(pt.r_a)) - (*vb + wb.cross(pt.r_b))) - batch.tangent_velocity;
		let old_t1 = pt.tangent_impulse1;
		let old_t2 = pt.tangent_impulse2;

		let cand_t1 = old_t1 - rel_vel_tan.dot(t1) * pt.tangent_mass1;
		let cand_t2 = old_t2 - rel_vel_tan.dot(t2) * pt.tangent_mass2;
		let mut new_t1 = F32x4::select_mask(pt.tangent_mass1.cmp_gt_mask(F32x4::ZERO), cand_t1, old_t1);
		let mut new_t2 = F32x4::select_mask(pt.tangent_mass2.cmp_gt_mask(F32x4::ZERO), cand_t2, old_t2);

		let mag_sq = new_t1 * new_t1 + new_t2 * new_t2;
		let max_f_sq = max_friction * max_friction;
		let exceeded = act & mag_sq.cmp_gt_mask(max_f_sq);
		if exceeded.any() {
			let can_scale = max_friction.cmp_gt_mask(F32x4::ZERO) & mag_sq.cmp_gt_mask(F32x4::splat(1e-12));
			let scale = max_friction / mag_sq.sqrt();
			let clamped_t1 = F32x4::select_mask(can_scale, new_t1 * scale, F32x4::ZERO);
			let clamped_t2 = F32x4::select_mask(can_scale, new_t2 * scale, F32x4::ZERO);
			new_t1 = F32x4::select_mask(exceeded, clamped_t1, new_t1);
			new_t2 = F32x4::select_mask(exceeded, clamped_t2, new_t2);
		}

		pt.tangent_impulse1 = F32x4::select_mask(act, new_t1, old_t1);
		pt.tangent_impulse2 = F32x4::select_mask(act, new_t2, old_t2);
		let fric_imp = t1 * (new_t1 - old_t1) + t2 * (new_t2 - old_t2);
		apply_vel_4wide(
			va,
			wa,
			batch.inv_mass_a,
			&batch.inv_i_a,
			act & batch.dyn_a_mask,
			fric_imp,
			pt.r_a.cross(fric_imp),
		);
		apply_vel_4wide(
			vb,
			wb,
			batch.inv_mass_b,
			&batch.inv_i_b,
			act & batch.dyn_b_mask,
			-fric_imp,
			-pt.r_b.cross(fric_imp),
		);
	}

	if batch.max_count >= 2 {
		let b01 = batch.block_01;
		let m01 = batch.block_01_mask;
		solve_contact_normal_pair_block_4wide(batch, va, wa, vb, wb, b01, m01, (0, 1), use_bias);
	}
	if batch.max_count == 4 {
		let b23 = batch.block_23;
		let m23 = batch.block_23_mask;
		solve_contact_normal_pair_block_4wide(batch, va, wa, vb, wb, b23, m23, (2, 3), use_bias);
	}

	for idx in 0..batch.max_count {
		if !batch.rem_pt_any[idx] {
			continue;
		}
		let rem_mask = batch.rem_pt_mask[idx];
		let pt = &mut batch.points[idx];
		let bias = if use_bias {
			pt.velocity_bias
		} else {
			F32x4::select_mask(
				pt.velocity_bias.cmp_ne_mask(F32x4::ZERO),
				pt.velocity_bias,
				F32x4::ZERO,
			)
		};
		let rel_vel = (*va + wa.cross(pt.r_a)) - (*vb + wb.cross(pt.r_b));
		let jn_cand = (bias - rel_vel.dot(n)) * pt.normal_mass;
		let old_n = pt.normal_impulse;
		let next_n = (old_n + jn_cand).max(F32x4::ZERO);
		pt.normal_impulse = F32x4::select_mask(rem_mask, next_n, old_n);
		let jn = pt.normal_impulse - old_n;

		let imp = n * jn;
		apply_vel_4wide(
			va,
			wa,
			batch.inv_mass_a,
			&batch.inv_i_a,
			rem_mask & batch.dyn_a_mask,
			imp,
			pt.r_a.cross(imp),
		);
		apply_vel_4wide(
			vb,
			wb,
			batch.inv_mass_b,
			&batch.inv_i_b,
			rem_mask & batch.dyn_b_mask,
			-imp,
			-pt.r_b.cross(imp),
		);
	}

	if batch.has_rolling {
		let mut wa_arr = wa.to_vecs();
		let mut wb_arr = wb.to_vecs();
		let inv_ia_arr = batch.inv_i_a.as_mats();
		let inv_ib_arr = batch.inv_i_b.as_mats();
		let n_imp = [
			batch.points[0].normal_impulse.to_array(),
			batch.points[1].normal_impulse.to_array(),
			batch.points[2].normal_impulse.to_array(),
			batch.points[3].normal_impulse.to_array(),
		];
		for k in 0..4 {
			let rf = batch.rolling_friction[k];
			if rf <= 0.0 {
				continue;
			}
			let mut total_normal = 0.0_f32;
			for col in n_imp.iter().take(batch.counts[k] as usize) {
				total_normal += col[k];
			}
			if total_normal > 0.0 {
				let max_roll = rf * total_normal;
				let rel_ang = wa_arr[k] - wb_arr[k];
				let rel_speed = rel_ang.length();
				let step_j = if rel_speed > PhysicsConstants::ROLLING_FRICTION_ANGULAR_VELOCITY_THRESHOLD {
					let dir = rel_ang / rel_speed;
					let inv_ang = (inv_ia_arr[k] * dir).dot(dir) + (inv_ib_arr[k] * dir).dot(dir);
					if inv_ang > 1e-15 {
						-dir * (rel_speed / inv_ang)
					} else {
						Vec3::ZERO
					}
				} else {
					Vec3::ZERO
				};
				let mut new_roll = batch.rolling_impulse[k] + step_j;
				let len = new_roll.length();
				if len > max_roll {
					new_roll = if len > 1e-12 {
						new_roll * (max_roll / len)
					} else {
						Vec3::ZERO
					};
				}
				let d_roll = new_roll - batch.rolling_impulse[k];
				batch.rolling_impulse[k] = new_roll;
				if batch.dyn_a_bits[k] {
					wa_arr[k] += inv_ia_arr[k] * d_roll;
				}
				if batch.dyn_b_bits[k] {
					wb_arr[k] += inv_ib_arr[k] * (-d_roll);
				}
			}
		}
		*wa = Vec3x4::from_vecs(wa_arr);
		*wb = Vec3x4::from_vecs(wb_arr);
	}
}

pub(super) fn solve_contact_velocity_4wide(batch: &mut ContactBatch4, bodies: &mut [SolverBody], use_bias: bool) {
	let ia = batch.idx_a;
	let ib = batch.idx_b;
	let mut va = Vec3x4::from_vecs([
		bodies[ia[0]].linear_velocity,
		bodies[ia[1]].linear_velocity,
		bodies[ia[2]].linear_velocity,
		bodies[ia[3]].linear_velocity,
	]);
	let mut wa = Vec3x4::from_vecs([
		bodies[ia[0]].angular_velocity,
		bodies[ia[1]].angular_velocity,
		bodies[ia[2]].angular_velocity,
		bodies[ia[3]].angular_velocity,
	]);
	let mut vb = Vec3x4::from_vecs([
		bodies[ib[0]].linear_velocity,
		bodies[ib[1]].linear_velocity,
		bodies[ib[2]].linear_velocity,
		bodies[ib[3]].linear_velocity,
	]);
	let mut wb = Vec3x4::from_vecs([
		bodies[ib[0]].angular_velocity,
		bodies[ib[1]].angular_velocity,
		bodies[ib[2]].angular_velocity,
		bodies[ib[3]].angular_velocity,
	]);

	solve_contact_velocity_4wide_core(batch, &mut va, &mut wa, &mut vb, &mut wb, use_bias);

	let va_arr = va.to_vecs();
	let wa_arr = wa.to_vecs();
	let vb_arr = vb.to_vecs();
	let wb_arr = wb.to_vecs();
	for k in 0..4 {
		if batch.dyn_a_bits[k] {
			bodies[ia[k]].linear_velocity = va_arr[k];
			bodies[ia[k]].angular_velocity = wa_arr[k];
		}
		if batch.dyn_b_bits[k] {
			bodies[ib[k]].linear_velocity = vb_arr[k];
			bodies[ib[k]].angular_velocity = wb_arr[k];
		}
	}
}

#[cfg(feature = "parallel")]
#[inline]
pub(super) fn solve_contact_velocity_4wide_atomic(
	batch: &mut ContactBatch4,
	atomic_vels: &[AtomicSolverVel],
	use_bias: bool,
) {
	let ia = batch.idx_a;
	let ib = batch.idx_b;
	let (va0, wa0) = atomic_vels[ia[0]].load();
	let (va1, wa1) = atomic_vels[ia[1]].load();
	let (va2, wa2) = atomic_vels[ia[2]].load();
	let (va3, wa3) = atomic_vels[ia[3]].load();
	let (vb0, wb0) = atomic_vels[ib[0]].load();
	let (vb1, wb1) = atomic_vels[ib[1]].load();
	let (vb2, wb2) = atomic_vels[ib[2]].load();
	let (vb3, wb3) = atomic_vels[ib[3]].load();

	let mut va = Vec3x4::from_vecs([va0, va1, va2, va3]);
	let mut wa = Vec3x4::from_vecs([wa0, wa1, wa2, wa3]);
	let mut vb = Vec3x4::from_vecs([vb0, vb1, vb2, vb3]);
	let mut wb = Vec3x4::from_vecs([wb0, wb1, wb2, wb3]);

	solve_contact_velocity_4wide_core(batch, &mut va, &mut wa, &mut vb, &mut wb, use_bias);

	let va_arr = va.to_vecs();
	let wa_arr = wa.to_vecs();
	let vb_arr = vb.to_vecs();
	let wb_arr = wb.to_vecs();
	for k in 0..4 {
		if batch.dyn_a_bits[k] {
			atomic_vels[ia[k]].store(va_arr[k], wa_arr[k]);
		}
		if batch.dyn_b_bits[k] {
			atomic_vels[ib[k]].store(vb_arr[k], wb_arr[k]);
		}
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

/// Returns `true` iff any active contact in `m` has live geometric penetration exceeding `LINEAR_SLOP`
/// and would therefore generate a nonzero NGS correction.
#[inline]
pub(super) fn manifold_exceeds_ngs_slop(m: &ContactManifold, ba: &SolverBody, bb: &SolverBody) -> bool {
	if m.is_trigger_pair || m.contact_count == 0 || (!ba.is_dynamic && !bb.is_dynamic) {
		return false;
	}
	let count = m.contact_count.min(4);
	let n = m.normal;
	let dyn_a = ba.is_dynamic;
	let dyn_b = bb.is_dynamic;
	let n_la = if dyn_a {
		ba.pose.orientation.conjugate() * n
	} else {
		Vec3::ZERO
	};
	let n_lb = if dyn_b {
		bb.pose.orientation.conjugate() * n
	} else {
		Vec3::ZERO
	};
	let p_base_n = match (dyn_a, dyn_b) {
		(true, true) => (ba.pose.position - bb.pose.position).dot(n),
		(true, false) => ba.pose.position.dot(n),
		(false, true) => -bb.pose.position.dot(n),
		(false, false) => 0.0,
	};
	for cp in &m.contacts[..count] {
		if cp.penetration < 0.0 {
			continue;
		}
		let term_a = if dyn_a {
			cp.local_point_a.dot(n_la)
		} else {
			(ba.pose.position + ba.pose.orientation * cp.local_point_a).dot(n)
		};
		let term_b = if dyn_b {
			cp.local_point_b.dot(n_lb)
		} else {
			(bb.pose.position + bb.pose.orientation * cp.local_point_b).dot(n)
		};
		let pen_live = -(p_base_n + term_a - term_b);
		if pen_live > PhysicsConstants::LINEAR_SLOP {
			return true;
		}
	}
	false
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
pub(super) fn solve_ngs_manifold(nm: &NgsManifold, poses: &mut [Pose], inv_inertias: &[Mat3]) -> bool {
	if nm.valid_mask == 0 {
		return false;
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
		true
	} else {
		false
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

	#[test]
	fn solve_contact_velocity_4wide_is_bit_identical_to_scalar() {
		let mut scalar_bodies = vec![
			make_solver_body(Vec3::new(0.0, 0.98, 0.0), Vec3::new(3.5, -5.0, -1.2), true),
			make_solver_body(Vec3::ZERO, Vec3::ZERO, false),
			make_solver_body(Vec3::new(5.0, 1.0, 0.0), Vec3::new(-2.0, -3.0, 4.0), true),
			make_solver_body(Vec3::new(5.0, 0.0, 0.0), Vec3::new(1.0, 2.0, -0.5), true),
			make_solver_body(Vec3::new(10.0, 1.0, 0.0), Vec3::new(0.5, -4.0, 0.2), true),
			make_solver_body(Vec3::new(10.0, 0.0, 0.0), Vec3::ZERO, false),
			make_solver_body(Vec3::new(15.0, 1.0, 0.0), Vec3::new(-1.0, -2.5, 1.5), true),
			make_solver_body(Vec3::new(15.0, 0.0, 0.0), Vec3::new(0.2, 0.1, -0.3), true),
		];
		scalar_bodies[6].rolling_friction = 0.05;
		scalar_bodies[7].rolling_friction = 0.05;
		scalar_bodies[6].angular_velocity = Vec3::new(2.0, -3.0, 1.0);
		let mut wide_bodies = scalar_bodies.clone();

		let make_manifold = |count: usize, pen: f32, rolling: Option<f32>| {
			let mut m = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
			m.normal = Vec3::new(0.1, 0.99, -0.05).normalize();
			m.penetration = pen;
			m.compute_tangents();
			m.rolling_friction_override = rolling;
			let pts = [
				(Vec3::new(-0.3, -0.5, -0.3), Vec3::new(-0.3, 0.5, -0.3)),
				(Vec3::new(0.3, -0.5, -0.3), Vec3::new(0.3, 0.5, -0.3)),
				(Vec3::new(0.3, -0.5, 0.3), Vec3::new(0.3, 0.5, 0.3)),
				(Vec3::new(-0.3, -0.5, 0.3), Vec3::new(-0.3, 0.5, 0.3)),
			];
			for &(la, lb) in &pts[..count] {
				m.add_contact(ContactPoint {
					world_position: la,
					local_point_a: la,
					local_point_b: lb,
					penetration: pen,
					normal_impulse: if pen >= 0.0 { 1.5 } else { 0.0 },
					tangent_impulse1: 0.4,
					tangent_impulse2: -0.2,
					..Default::default()
				});
			}
			m
		};

		let manifolds = [
			make_manifold(1, -0.01, None),
			make_manifold(2, 0.02, None),
			make_manifold(3, 0.01, None),
			make_manifold(4, 0.03, Some(0.05)),
		];
		let pairs = [(0usize, 1usize), (2, 3), (4, 5), (6, 7)];
		let mut scalar_pms: [PrecomputedManifold; 4] = core::array::from_fn(|k| {
			let (ia, ib) = pairs[k];
			prestep_contact(
				&manifolds[k],
				k,
				ia,
				ib,
				&scalar_bodies[ia],
				&scalar_bodies[ib],
				60.0,
			)
		});
		let mut wide_pms = scalar_pms.clone();

		for pm in &mut scalar_pms {
			if pm.idx_a != pm.idx_b {
				let (ba, bb) = (&scalar_bodies[pm.idx_a], &scalar_bodies[pm.idx_b]);
				let mut va = ba.linear_velocity;
				let mut wa = ba.angular_velocity;
				let mut vb = bb.linear_velocity;
				let mut wb = bb.angular_velocity;
				warm_start_contact_core(pm, ba, bb, &mut va, &mut wa, &mut vb, &mut wb);
				if scalar_bodies[pm.idx_a].is_dynamic {
					scalar_bodies[pm.idx_a].linear_velocity = va;
					scalar_bodies[pm.idx_a].angular_velocity = wa;
				}
				if scalar_bodies[pm.idx_b].is_dynamic {
					scalar_bodies[pm.idx_b].linear_velocity = vb;
					scalar_bodies[pm.idx_b].angular_velocity = wb;
				}
			}
		}
		for pm in &wide_pms {
			if pm.idx_a != pm.idx_b {
				let (ba, bb) = (&wide_bodies[pm.idx_a], &wide_bodies[pm.idx_b]);
				let mut va = ba.linear_velocity;
				let mut wa = ba.angular_velocity;
				let mut vb = bb.linear_velocity;
				let mut wb = bb.angular_velocity;
				warm_start_contact_core(pm, ba, bb, &mut va, &mut wa, &mut vb, &mut wb);
				if wide_bodies[pm.idx_a].is_dynamic {
					wide_bodies[pm.idx_a].linear_velocity = va;
					wide_bodies[pm.idx_a].angular_velocity = wa;
				}
				if wide_bodies[pm.idx_b].is_dynamic {
					wide_bodies[pm.idx_b].linear_velocity = vb;
					wide_bodies[pm.idx_b].angular_velocity = wb;
				}
			}
		}

		let mut batch = ContactBatch4::pack(0, &wide_pms, &wide_bodies);
		for iter in 0..8 {
			let use_bias = iter < 6;
			for pm in &mut scalar_pms {
				solve_contact_velocity(pm, &mut scalar_bodies, use_bias);
			}
			solve_contact_velocity_4wide(&mut batch, &mut wide_bodies, use_bias);
		}
		unpack_contact_batches_impulses(&[batch], &mut wide_pms);

		for (sb, wb) in scalar_bodies.iter().zip(wide_bodies.iter()) {
			assert_eq!(sb.linear_velocity.x.to_bits(), wb.linear_velocity.x.to_bits());
			assert_eq!(sb.linear_velocity.y.to_bits(), wb.linear_velocity.y.to_bits());
			assert_eq!(sb.linear_velocity.z.to_bits(), wb.linear_velocity.z.to_bits());
			assert_eq!(sb.angular_velocity.x.to_bits(), wb.angular_velocity.x.to_bits());
			assert_eq!(sb.angular_velocity.y.to_bits(), wb.angular_velocity.y.to_bits());
			assert_eq!(sb.angular_velocity.z.to_bits(), wb.angular_velocity.z.to_bits());
		}
		for (sp, wp) in scalar_pms.iter().zip(wide_pms.iter()) {
			for i in 0..sp.contact_count {
				assert_eq!(sp.points[i].normal_impulse.to_bits(), wp.points[i].normal_impulse.to_bits());
				assert_eq!(
					sp.points[i].tangent_impulse1.to_bits(),
					wp.points[i].tangent_impulse1.to_bits()
				);
				assert_eq!(
					sp.points[i].tangent_impulse2.to_bits(),
					wp.points[i].tangent_impulse2.to_bits()
				);
			}
		}
	}
}
