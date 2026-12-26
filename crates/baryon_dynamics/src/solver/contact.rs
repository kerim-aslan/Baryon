// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::types::{
	Block2x2, PrecomputedManifold, PrecomputedPoint, SolverBody, SolverVel, WARM_START_CONTACT_FACTOR,
	WARM_START_TANGENT_FACTOR, apply_vel_raw, dir_inv_mass, pair_mut,
};
#[cfg(feature = "parallel")]
use super::types::{AtomicSolverInvInertia, AtomicSolverPose, AtomicSolverVel};
use crate::collision_system::ManifoldStore;
use crate::events::ContactImpulseEvent;
use baryon_collision::ContactManifold;
use baryon_core::PhysicsConstants;
use baryon_math::{
	F32x4, F32x8, Mask32x4, Mask32x8, Pose, Quat, SymMat3, Vec3, Vec3x4, Vec3x8, integrate_quat_delta,
};
use baryon_math::hint::{likely, unlikely};

#[allow(clippy::too_many_arguments)]
pub(super) fn prestep_contact(
	m: &ContactManifold,
	store_idx: usize,
	idx_a: usize,
	idx_b: usize,
	ba: &SolverBody,
	bb: &SolverBody,
	va: &SolverVel,
	vb: &SolverVel,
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
		.restitution_override()
		.unwrap_or_else(|| ba.restitution.max(bb.restitution));
	let friction = m
		.friction_override()
		.unwrap_or_else(|| (ba.friction * bb.friction).sqrt());
	let rolling_friction = m
		.rolling_friction_override()
		.unwrap_or_else(|| ba.rolling_friction.max(bb.rolling_friction));

	let eff_inv_mass_n = dir_inv_mass(ba.inv_mass_vec, m.normal) + dir_inv_mass(bb.inv_mass_vec, m.normal);
	let eff_inv_mass_t1 = dir_inv_mass(ba.inv_mass_vec, tangent1) + dir_inv_mass(bb.inv_mass_vec, tangent1);
	let eff_inv_mass_t2 = dir_inv_mass(ba.inv_mass_vec, tangent2) + dir_inv_mass(bb.inv_mass_vec, tangent2);

	let mut points = [PrecomputedPoint::default(); 4];
	for (i, src) in m.contacts[..m.contact_count as usize].iter().enumerate() {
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

		let v_a = va.linear + va.angular.cross(r_a);
		let v_b = vb.linear + vb.angular.cross(r_b);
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
		contact_count: m.contact_count as usize,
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
	inv_i_a: SymMat3,
	dyn_a: bool,
	vb: &mut Vec3,
	wb: &mut Vec3,
	inv_mass_b: Vec3,
	inv_i_b: SymMat3,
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
	inv_i_a: SymMat3,
	dyn_a: bool,
	vb: &mut Vec3,
	wb: &mut Vec3,
	inv_mass_b: Vec3,
	inv_i_b: SymMat3,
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

	if unlikely(pm.rolling_friction > 0.0) {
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

pub(super) fn solve_contact_velocity(
	pm: &mut PrecomputedManifold,
	bodies: &[SolverBody],
	vels: &mut [SolverVel],
	use_bias: bool,
) {
	let Some((va, vb)) = pair_mut(vels, pm.idx_a, pm.idx_b) else {
		return;
	};
	let ba = &bodies[pm.idx_a];
	let bb = &bodies[pm.idx_b];
	solve_contact_velocity_core(
		pm,
		&mut va.linear,
		&mut va.angular,
		ba.inv_mass_vec,
		ba.inv_inertia,
		ba.is_dynamic,
		&mut vb.linear,
		&mut vb.angular,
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

// ============================================================================
// 4-wide & 8-wide Symmetric Matrix, Block2x2, and Pooled Contact Batches
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SymMat3x4 {
	xx: F32x4,
	yy: F32x4,
	zz: F32x4,
	xy: F32x4,
	xz: F32x4,
	yz: F32x4,
}

impl SymMat3x4 {
	#[inline]
	fn from_mats(m: [SymMat3; 4]) -> Self {
		Self {
			xx: F32x4::new(m[0].xx, m[1].xx, m[2].xx, m[3].xx),
			yy: F32x4::new(m[0].yy, m[1].yy, m[2].yy, m[3].yy),
			zz: F32x4::new(m[0].zz, m[1].zz, m[2].zz, m[3].zz),
			xy: F32x4::new(m[0].xy, m[1].xy, m[2].xy, m[3].xy),
			xz: F32x4::new(m[0].xz, m[1].xz, m[2].xz, m[3].xz),
			yz: F32x4::new(m[0].yz, m[1].yz, m[2].yz, m[3].yz),
		}
	}

	#[inline]
	fn mul_vec3x4(&self, v: Vec3x4) -> Vec3x4 {
		Vec3x4::new(
			F32x4::fma(self.xx, v.x, F32x4::fma(self.xy, v.y, self.xz * v.z)),
			F32x4::fma(self.xy, v.x, F32x4::fma(self.yy, v.y, self.yz * v.z)),
			F32x4::fma(self.xz, v.x, F32x4::fma(self.yz, v.y, self.zz * v.z)),
		)
	}

	#[inline]
	fn as_mats(&self) -> [SymMat3; 4] {
		let xx = self.xx.to_array();
		let yy = self.yy.to_array();
		let zz = self.zz.to_array();
		let xy = self.xy.to_array();
		let xz = self.xz.to_array();
		let yz = self.yz.to_array();
		core::array::from_fn(|k| SymMat3 {
			xx: xx[k],
			yy: yy[k],
			zz: zz[k],
			xy: xy[k],
			xz: xz[k],
			yz: yz[k],
		})
	}
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SymMat3x8 {
	xx: F32x8,
	yy: F32x8,
	zz: F32x8,
	xy: F32x8,
	xz: F32x8,
	yz: F32x8,
}

impl SymMat3x8 {
	#[inline]
	fn from_mats(m: [SymMat3; 8]) -> Self {
		Self {
			xx: F32x8::from_array(m.map(|s| s.xx)),
			yy: F32x8::from_array(m.map(|s| s.yy)),
			zz: F32x8::from_array(m.map(|s| s.zz)),
			xy: F32x8::from_array(m.map(|s| s.xy)),
			xz: F32x8::from_array(m.map(|s| s.xz)),
			yz: F32x8::from_array(m.map(|s| s.yz)),
		}
	}

	#[inline]
	fn mul_vec3x8(&self, v: Vec3x8) -> Vec3x8 {
		Vec3x8::new(
			F32x8::fma(self.xx, v.x, F32x8::fma(self.xy, v.y, self.xz * v.z)),
			F32x8::fma(self.xy, v.x, F32x8::fma(self.yy, v.y, self.yz * v.z)),
			F32x8::fma(self.xz, v.x, F32x8::fma(self.yz, v.y, self.zz * v.z)),
		)
	}

	#[inline]
	fn as_mats(&self) -> [SymMat3; 8] {
		let xx = self.xx.to_array();
		let yy = self.yy.to_array();
		let zz = self.zz.to_array();
		let xy = self.xy.to_array();
		let xz = self.xz.to_array();
		let yz = self.yz.to_array();
		core::array::from_fn(|k| SymMat3 {
			xx: xx[k],
			yy: yy[k],
			zz: zz[k],
			xy: xy[k],
			xz: xz[k],
			yz: yz[k],
		})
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
	active_mask: Mask32x4,
	rem_mask: Mask32x4,
	rem_any: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PrecomputedPoint8 {
	r_a: Vec3x8,
	r_b: Vec3x8,
	normal_mass: F32x8,
	tangent_mass1: F32x8,
	tangent_mass2: F32x8,
	velocity_bias: F32x8,
	normal_impulse: F32x8,
	tangent_impulse1: F32x8,
	tangent_impulse2: F32x8,
	active_mask: Mask32x8,
	rem_mask: Mask32x8,
	rem_any: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Block2x2x4 {
	k00: F32x4,
	k11: F32x4,
	k01: F32x4,
	m00: F32x4,
	m11: F32x4,
	m01: F32x4,
	mask: Mask32x4,
}

impl Block2x2x4 {
	#[inline]
	fn from_blocks(b: [Block2x2; 4], valid: [bool; 4]) -> Self {
		let pack = |f: fn(&Block2x2) -> f32, fallback: f32| {
			F32x4::new(
				if valid[0] { f(&b[0]) } else { fallback },
				if valid[1] { f(&b[1]) } else { fallback },
				if valid[2] { f(&b[2]) } else { fallback },
				if valid[3] { f(&b[3]) } else { fallback },
			)
		};
		Self {
			k00: pack(|x| x.k00, 1.0),
			k11: pack(|x| x.k11, 1.0),
			k01: pack(|x| x.k01, 0.0),
			m00: pack(|x| x.m00, 0.0),
			m11: pack(|x| x.m11, 0.0),
			m01: pack(|x| x.m01, 0.0),
			mask: Mask32x4::from_bools(valid),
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
pub(super) struct Block2x2x8 {
	k00: F32x8,
	k11: F32x8,
	k01: F32x8,
	m00: F32x8,
	m11: F32x8,
	m01: F32x8,
	mask: Mask32x8,
}

impl Block2x2x8 {
	#[inline]
	fn from_blocks(b: [Block2x2; 8], valid: [bool; 8]) -> Self {
		let pack = |f: fn(&Block2x2) -> f32, fallback: f32| {
			F32x8::from_array(core::array::from_fn(|k| if valid[k] { f(&b[k]) } else { fallback }))
		};
		Self {
			k00: pack(|x| x.k00, 1.0),
			k11: pack(|x| x.k11, 1.0),
			k01: pack(|x| x.k01, 0.0),
			m00: pack(|x| x.m00, 0.0),
			m11: pack(|x| x.m11, 0.0),
			m01: pack(|x| x.m01, 0.0),
			mask: Mask32x8::from_bools(valid),
		}
	}

	#[inline]
	fn solve_lcp_8wide(&self, b0: F32x8, b1: F32x8) -> (F32x8, F32x8) {
		let x0_c1 = -(self.m00 * b0 + self.m01 * b1);
		let x1_c1 = -(self.m01 * b0 + self.m11 * b1);
		let c1 = x0_c1.cmp_ge_mask(F32x8::ZERO) & x1_c1.cmp_ge_mask(F32x8::ZERO);
		if c1.all() {
			return (x0_c1, x1_c1);
		}
		let x1_c2 = -b1 / self.k11;
		let c2 = !c1 & x1_c2.cmp_ge_mask(F32x8::ZERO) & (self.k01 * x1_c2 + b0).cmp_ge_mask(F32x8::ZERO);
		let x0_c3 = -b0 / self.k00;
		let c3 = !c1 & !c2 & x0_c3.cmp_ge_mask(F32x8::ZERO) & (self.k01 * x0_c3 + b1).cmp_ge_mask(F32x8::ZERO);
		let out0 = F32x8::select_mask(c1, x0_c1, F32x8::select_mask(c3, x0_c3, F32x8::ZERO));
		let out1 = F32x8::select_mask(c1, x1_c1, F32x8::select_mask(c2, x1_c2, F32x8::ZERO));
		(out0, out1)
	}
}

/// Compact 4-wide contact batch storing `u32` indices and pointing into pooled points/blocks.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ContactBatch4 {
	pub(super) store_idx: [u32; 4],
	pub(super) idx_a: [u32; 4],
	pub(super) idx_b: [u32; 4],
	pub(super) pt_start: u32,
	pub(super) block_start: u32,
	pub(super) counts: [u8; 4],
	pub(super) max_count: u8,
	pub(super) valid_mask: u8,
	pub(super) dyn_a_bits: u8,
	pub(super) dyn_b_bits: u8,
	pub(super) block_count: u8,
	pub(super) has_rolling: bool,
	dyn_a_mask: Mask32x4,
	dyn_b_mask: Mask32x4,
	inv_mass_a: Vec3x4,
	inv_mass_b: Vec3x4,
	inv_i_a: SymMat3x4,
	inv_i_b: SymMat3x4,
	normal: Vec3x4,
	tangent1: Vec3x4,
	tangent2: Vec3x4,
	tangent_velocity: Vec3x4,
	friction: F32x4,
	rolling_friction: [f32; 4],
	rolling_impulse: [Vec3; 4],
}

/// Reusable SoA pool of 4-wide contact batches, points (1..=4 per batch), and 2x2 blocks (0..=2 per batch).
#[derive(Debug, Clone, Default)]
pub(super) struct ContactBatch4Pool {
	pub(super) batches: Vec<ContactBatch4>,
	pub(super) points: Vec<PrecomputedPoint4>,
	pub(super) blocks: Vec<Block2x2x4>,
}

impl ContactBatch4Pool {
	#[inline]
	pub(super) fn clear(&mut self) {
		self.batches.clear();
		self.points.clear();
		self.blocks.clear();
	}

	pub(super) fn push(&mut self, pms: [&PrecomputedManifold; 4], bodies: &[SolverBody]) -> usize {
		let mut lane_valid = [false; 4];
		let mut idx_a = [0u32; 4];
		let mut idx_b = [0u32; 4];
		let mut store_idx = [u32::MAX; 4];
		let mut dyn_a_bools = [false; 4];
		let mut dyn_b_bools = [false; 4];
		let mut counts = [0u8; 4];
		let mut valid_mask = 0u8;
		let mut dyn_a_bits = 0u8;
		let mut dyn_b_bits = 0u8;
		let mut max_count = 0usize;

		for k in 0..4 {
			let pm = pms[k];
			let valid = pm.idx_a != pm.idx_b && pm.contact_count > 0;
			lane_valid[k] = valid;
			idx_a[k] = pm.idx_a as u32;
			idx_b[k] = pm.idx_b as u32;
			if valid {
				valid_mask |= 1 << k;
				store_idx[k] = pm.store_idx as u32;
				let da = bodies[pm.idx_a].is_dynamic;
				let db = bodies[pm.idx_b].is_dynamic;
				dyn_a_bools[k] = da;
				dyn_b_bools[k] = db;
				if da {
					dyn_a_bits |= 1 << k;
				}
				if db {
					dyn_b_bits |= 1 << k;
				}
				let c = pm.contact_count.min(4);
				counts[k] = c as u8;
				max_count = max_count.max(c);
			}
		}

		let b01_valid: [bool; 4] = core::array::from_fn(|k| lane_valid[k] && counts[k] >= 2 && pms[k].block_01.valid);
		let b23_valid: [bool; 4] = core::array::from_fn(|k| lane_valid[k] && counts[k] == 4 && pms[k].block_23.valid);

		let pt_start = self.points.len() as u32;
		for i in 0..max_count {
			let act: [bool; 4] = core::array::from_fn(|k| i < counts[k] as usize);
			let solved_in_block = match i {
				0 | 1 => b01_valid,
				2 | 3 => b23_valid,
				_ => [false; 4],
			};
			let rem: [bool; 4] =
				core::array::from_fn(|k| act[k] && !solved_in_block[k] && pms[k].points[i].normal_mass > 0.0);
			let pts: [PrecomputedPoint; 4] =
				core::array::from_fn(|k| if act[k] { pms[k].points[i] } else { PrecomputedPoint::default() });
			self.points.push(PrecomputedPoint4 {
				r_a: Vec3x4::from_vecs(pts.map(|p| p.r_a)),
				r_b: Vec3x4::from_vecs(pts.map(|p| p.r_b)),
				normal_mass: F32x4::from_array(pts.map(|p| p.normal_mass)),
				tangent_mass1: F32x4::from_array(pts.map(|p| p.tangent_mass1)),
				tangent_mass2: F32x4::from_array(pts.map(|p| p.tangent_mass2)),
				velocity_bias: F32x4::from_array(pts.map(|p| p.velocity_bias)),
				normal_impulse: F32x4::from_array(pts.map(|p| p.normal_impulse)),
				tangent_impulse1: F32x4::from_array(pts.map(|p| p.tangent_impulse1)),
				tangent_impulse2: F32x4::from_array(pts.map(|p| p.tangent_impulse2)),
				active_mask: Mask32x4::from_bools(act),
				rem_mask: Mask32x4::from_bools(rem),
				rem_any: rem[0] || rem[1] || rem[2] || rem[3],
			});
		}

		let block_start = self.blocks.len() as u32;
		let mut block_count = 0u8;
		if max_count >= 2 {
			self.blocks.push(Block2x2x4::from_blocks(
				[pms[0].block_01, pms[1].block_01, pms[2].block_01, pms[3].block_01],
				b01_valid,
			));
			block_count = 1;
		}
		if max_count == 4 {
			self.blocks.push(Block2x2x4::from_blocks(
				[pms[0].block_23, pms[1].block_23, pms[2].block_23, pms[3].block_23],
				b23_valid,
			));
			block_count = 2;
		}

		let rolling_friction: [f32; 4] =
			core::array::from_fn(|k| if lane_valid[k] { pms[k].rolling_friction } else { 0.0 });
		let has_rolling = rolling_friction.iter().any(|&rf| rf > 0.0);

		let batch_idx = self.batches.len();
		self.batches.push(ContactBatch4 {
			store_idx,
			idx_a,
			idx_b,
			pt_start,
			block_start,
			counts,
			max_count: max_count as u8,
			valid_mask,
			dyn_a_bits,
			dyn_b_bits,
			block_count,
			has_rolling,
			dyn_a_mask: Mask32x4::from_bools(dyn_a_bools),
			dyn_b_mask: Mask32x4::from_bools(dyn_b_bools),
			inv_mass_a: Vec3x4::from_vecs(idx_a.map(|i| bodies[i as usize].inv_mass_vec)),
			inv_mass_b: Vec3x4::from_vecs(idx_b.map(|i| bodies[i as usize].inv_mass_vec)),
			inv_i_a: SymMat3x4::from_mats(idx_a.map(|i| bodies[i as usize].inv_inertia)),
			inv_i_b: SymMat3x4::from_mats(idx_b.map(|i| bodies[i as usize].inv_inertia)),
			normal: Vec3x4::from_vecs(pms.map(|p| p.normal)),
			tangent1: Vec3x4::from_vecs(pms.map(|p| p.tangent1)),
			tangent2: Vec3x4::from_vecs(pms.map(|p| p.tangent2)),
			tangent_velocity: Vec3x4::from_vecs(pms.map(|p| p.tangent_velocity)),
			friction: F32x4::from_array(pms.map(|p| p.friction)),
			rolling_friction,
			rolling_impulse: pms.map(|p| p.rolling_impulse),
		});
		batch_idx
	}
}

/// Compact 8-wide contact batch storing `u32` indices and pointing into pooled points/blocks.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ContactBatch8 {
	pub(super) store_idx: [u32; 8],
	pub(super) idx_a: [u32; 8],
	pub(super) idx_b: [u32; 8],
	pub(super) pt_start: u32,
	pub(super) block_start: u32,
	pub(super) counts: [u8; 8],
	pub(super) max_count: u8,
	pub(super) valid_mask: u8,
	pub(super) dyn_a_bits: u8,
	pub(super) dyn_b_bits: u8,
	pub(super) block_count: u8,
	pub(super) has_rolling: bool,
	dyn_a_mask: Mask32x8,
	dyn_b_mask: Mask32x8,
	inv_mass_a: Vec3x8,
	inv_mass_b: Vec3x8,
	inv_i_a: SymMat3x8,
	inv_i_b: SymMat3x8,
	normal: Vec3x8,
	tangent1: Vec3x8,
	tangent2: Vec3x8,
	tangent_velocity: Vec3x8,
	friction: F32x8,
	rolling_friction: [f32; 8],
	rolling_impulse: [Vec3; 8],
}

/// Reusable SoA pool of 8-wide contact batches, points (1..=4 per batch), and 2x2 blocks (0..=2 per batch).
#[derive(Debug, Clone, Default)]
pub(super) struct ContactBatch8Pool {
	pub(super) batches: Vec<ContactBatch8>,
	pub(super) points: Vec<PrecomputedPoint8>,
	pub(super) blocks: Vec<Block2x2x8>,
}

impl ContactBatch8Pool {
	#[inline]
	pub(super) fn clear(&mut self) {
		self.batches.clear();
		self.points.clear();
		self.blocks.clear();
	}

	pub(super) fn push(&mut self, pms: [&PrecomputedManifold; 8], bodies: &[SolverBody]) -> usize {
		let mut lane_valid = [false; 8];
		let mut idx_a = [0u32; 8];
		let mut idx_b = [0u32; 8];
		let mut store_idx = [u32::MAX; 8];
		let mut dyn_a_bools = [false; 8];
		let mut dyn_b_bools = [false; 8];
		let mut counts = [0u8; 8];
		let mut valid_mask = 0u8;
		let mut dyn_a_bits = 0u8;
		let mut dyn_b_bits = 0u8;
		let mut max_count = 0usize;

		for k in 0..8 {
			let pm = pms[k];
			let valid = pm.idx_a != pm.idx_b && pm.contact_count > 0;
			lane_valid[k] = valid;
			idx_a[k] = pm.idx_a as u32;
			idx_b[k] = pm.idx_b as u32;
			if valid {
				valid_mask |= 1 << k;
				store_idx[k] = pm.store_idx as u32;
				let da = bodies[pm.idx_a].is_dynamic;
				let db = bodies[pm.idx_b].is_dynamic;
				dyn_a_bools[k] = da;
				dyn_b_bools[k] = db;
				if da {
					dyn_a_bits |= 1 << k;
				}
				if db {
					dyn_b_bits |= 1 << k;
				}
				let c = pm.contact_count.min(4);
				counts[k] = c as u8;
				max_count = max_count.max(c);
			}
		}

		let b01_valid: [bool; 8] = core::array::from_fn(|k| lane_valid[k] && counts[k] >= 2 && pms[k].block_01.valid);
		let b23_valid: [bool; 8] = core::array::from_fn(|k| lane_valid[k] && counts[k] == 4 && pms[k].block_23.valid);

		let pt_start = self.points.len() as u32;
		for i in 0..max_count {
			let act: [bool; 8] = core::array::from_fn(|k| i < counts[k] as usize);
			let solved_in_block = match i {
				0 | 1 => b01_valid,
				2 | 3 => b23_valid,
				_ => [false; 8],
			};
			let rem: [bool; 8] =
				core::array::from_fn(|k| act[k] && !solved_in_block[k] && pms[k].points[i].normal_mass > 0.0);
			let pts: [PrecomputedPoint; 8] =
				core::array::from_fn(|k| if act[k] { pms[k].points[i] } else { PrecomputedPoint::default() });
			self.points.push(PrecomputedPoint8 {
				r_a: Vec3x8::from_vecs(pts.map(|p| p.r_a)),
				r_b: Vec3x8::from_vecs(pts.map(|p| p.r_b)),
				normal_mass: F32x8::from_array(pts.map(|p| p.normal_mass)),
				tangent_mass1: F32x8::from_array(pts.map(|p| p.tangent_mass1)),
				tangent_mass2: F32x8::from_array(pts.map(|p| p.tangent_mass2)),
				velocity_bias: F32x8::from_array(pts.map(|p| p.velocity_bias)),
				normal_impulse: F32x8::from_array(pts.map(|p| p.normal_impulse)),
				tangent_impulse1: F32x8::from_array(pts.map(|p| p.tangent_impulse1)),
				tangent_impulse2: F32x8::from_array(pts.map(|p| p.tangent_impulse2)),
				active_mask: Mask32x8::from_bools(act),
				rem_mask: Mask32x8::from_bools(rem),
				rem_any: rem.iter().any(|&r| r),
			});
		}

		let block_start = self.blocks.len() as u32;
		let mut block_count = 0u8;
		if max_count >= 2 {
			self.blocks.push(Block2x2x8::from_blocks(
				core::array::from_fn(|k| pms[k].block_01),
				b01_valid,
			));
			block_count = 1;
		}
		if max_count == 4 {
			self.blocks.push(Block2x2x8::from_blocks(
				core::array::from_fn(|k| pms[k].block_23),
				b23_valid,
			));
			block_count = 2;
		}

		let rolling_friction: [f32; 8] =
			core::array::from_fn(|k| if lane_valid[k] { pms[k].rolling_friction } else { 0.0 });
		let has_rolling = rolling_friction.iter().any(|&rf| rf > 0.0);

		let batch_idx = self.batches.len();
		self.batches.push(ContactBatch8 {
			store_idx,
			idx_a,
			idx_b,
			pt_start,
			block_start,
			counts,
			max_count: max_count as u8,
			valid_mask,
			dyn_a_bits,
			dyn_b_bits,
			block_count,
			has_rolling,
			dyn_a_mask: Mask32x8::from_bools(dyn_a_bools),
			dyn_b_mask: Mask32x8::from_bools(dyn_b_bools),
			inv_mass_a: Vec3x8::from_vecs(idx_a.map(|i| bodies[i as usize].inv_mass_vec)),
			inv_mass_b: Vec3x8::from_vecs(idx_b.map(|i| bodies[i as usize].inv_mass_vec)),
			inv_i_a: SymMat3x8::from_mats(idx_a.map(|i| bodies[i as usize].inv_inertia)),
			inv_i_b: SymMat3x8::from_mats(idx_b.map(|i| bodies[i as usize].inv_inertia)),
			normal: Vec3x8::from_vecs(pms.map(|p| p.normal)),
			tangent1: Vec3x8::from_vecs(pms.map(|p| p.tangent1)),
			tangent2: Vec3x8::from_vecs(pms.map(|p| p.tangent2)),
			tangent_velocity: Vec3x8::from_vecs(pms.map(|p| p.tangent_velocity)),
			friction: F32x8::from_array(pms.map(|p| p.friction)),
			rolling_friction,
			rolling_impulse: pms.map(|p| p.rolling_impulse),
		});
		batch_idx
	}
}

// ============================================================================
// Direct ManifoldStore Writeback (eliminates unpack double-copy)
// ============================================================================

#[inline]
#[allow(clippy::too_many_arguments)]
fn writeback_lane_to_store(
	store_idx: usize,
	count: usize,
	n_imp: [f32; 4],
	t1_imp: [f32; 4],
	t2_imp: [f32; 4],
	vel_bias: [f32; 4],
	manifolds: &mut ManifoldStore,
	out_impulse_events: &mut Option<&mut Vec<ContactImpulseEvent>>,
) {
	let dst = manifolds.manifold_at_mut(store_idx);
	let dst_count = (dst.contact_count as usize).min(count);
	if let Some(impulse_events) = out_impulse_events {
		let mut total_normal_impulse = 0.0_f32;
		let mut max_point_impulse = 0.0_f32;
		let mut impact_point = Vec3::ZERO;
		for (i, d) in dst.contacts[..dst_count].iter_mut().enumerate() {
			d.normal_impulse = n_imp[i];
			d.tangent_impulse1 = t1_imp[i];
			d.tangent_impulse2 = t2_imp[i];
			d.velocity_bias = vel_bias[i];
			total_normal_impulse += n_imp[i];
			if n_imp[i] > max_point_impulse {
				max_point_impulse = n_imp[i];
				impact_point = d.world_position;
			}
		}
		if total_normal_impulse > 0.0 {
			impulse_events.push(ContactImpulseEvent {
				body_a: dst.body_a,
				body_b: dst.body_b,
				total_normal_impulse,
				max_point_impulse,
				impact_point,
				normal: dst.normal,
			});
		}
	} else {
		for (i, d) in dst.contacts[..dst_count].iter_mut().enumerate() {
			d.normal_impulse = n_imp[i];
			d.tangent_impulse1 = t1_imp[i];
			d.tangent_impulse2 = t2_imp[i];
			d.velocity_bias = vel_bias[i];
		}
	}
}

pub(super) fn writeback_contact_manifold_to_store(
	pm: &PrecomputedManifold,
	manifolds: &mut ManifoldStore,
	out_impulse_events: &mut Option<&mut Vec<ContactImpulseEvent>>,
) {
	let n_imp = [
		pm.points[0].normal_impulse,
		pm.points[1].normal_impulse,
		pm.points[2].normal_impulse,
		pm.points[3].normal_impulse,
	];
	let t1_imp = [
		pm.points[0].tangent_impulse1,
		pm.points[1].tangent_impulse1,
		pm.points[2].tangent_impulse1,
		pm.points[3].tangent_impulse1,
	];
	let t2_imp = [
		pm.points[0].tangent_impulse2,
		pm.points[1].tangent_impulse2,
		pm.points[2].tangent_impulse2,
		pm.points[3].tangent_impulse2,
	];
	let vel_bias = [
		pm.points[0].velocity_bias,
		pm.points[1].velocity_bias,
		pm.points[2].velocity_bias,
		pm.points[3].velocity_bias,
	];
	writeback_lane_to_store(
		pm.store_idx,
		pm.contact_count,
		n_imp,
		t1_imp,
		t2_imp,
		vel_bias,
		manifolds,
		out_impulse_events,
	);
}

pub(super) fn writeback_contact_batches4_range(
	pool: &ContactBatch4Pool,
	range: core::ops::Range<usize>,
	manifolds: &mut ManifoldStore,
	out_impulse_events: &mut Option<&mut Vec<ContactImpulseEvent>>,
) {
	for batch in &pool.batches[range] {
		let max_c = batch.max_count as usize;
		let pts = &pool.points[batch.pt_start as usize..batch.pt_start as usize + max_c];
		let mut n_cols = [[0.0_f32; 4]; 4];
		let mut t1_cols = [[0.0_f32; 4]; 4];
		let mut t2_cols = [[0.0_f32; 4]; 4];
		let mut vb_cols = [[0.0_f32; 4]; 4];
		for i in 0..max_c {
			n_cols[i] = pts[i].normal_impulse.to_array();
			t1_cols[i] = pts[i].tangent_impulse1.to_array();
			t2_cols[i] = pts[i].tangent_impulse2.to_array();
			vb_cols[i] = pts[i].velocity_bias.to_array();
		}
		for k in 0..4 {
			if (batch.valid_mask & (1 << k)) == 0 {
				continue;
			}
			let n_imp = [n_cols[0][k], n_cols[1][k], n_cols[2][k], n_cols[3][k]];
			let t1_imp = [t1_cols[0][k], t1_cols[1][k], t1_cols[2][k], t1_cols[3][k]];
			let t2_imp = [t2_cols[0][k], t2_cols[1][k], t2_cols[2][k], t2_cols[3][k]];
			let vel_bias = [vb_cols[0][k], vb_cols[1][k], vb_cols[2][k], vb_cols[3][k]];
			writeback_lane_to_store(
				batch.store_idx[k] as usize,
				batch.counts[k] as usize,
				n_imp,
				t1_imp,
				t2_imp,
				vel_bias,
				manifolds,
				out_impulse_events,
			);
		}
	}
}

pub(super) fn writeback_contact_batches8_range(
	pool: &ContactBatch8Pool,
	range: core::ops::Range<usize>,
	manifolds: &mut ManifoldStore,
	out_impulse_events: &mut Option<&mut Vec<ContactImpulseEvent>>,
) {
	for batch in &pool.batches[range] {
		let max_c = batch.max_count as usize;
		let pts = &pool.points[batch.pt_start as usize..batch.pt_start as usize + max_c];
		let mut n_cols = [[0.0_f32; 8]; 4];
		let mut t1_cols = [[0.0_f32; 8]; 4];
		let mut t2_cols = [[0.0_f32; 8]; 4];
		let mut vb_cols = [[0.0_f32; 8]; 4];
		for i in 0..max_c {
			n_cols[i] = pts[i].normal_impulse.to_array();
			t1_cols[i] = pts[i].tangent_impulse1.to_array();
			t2_cols[i] = pts[i].tangent_impulse2.to_array();
			vb_cols[i] = pts[i].velocity_bias.to_array();
		}
		for k in 0..8 {
			if (batch.valid_mask & (1 << k)) == 0 {
				continue;
			}
			let n_imp = [n_cols[0][k], n_cols[1][k], n_cols[2][k], n_cols[3][k]];
			let t1_imp = [t1_cols[0][k], t1_cols[1][k], t1_cols[2][k], t1_cols[3][k]];
			let t2_imp = [t2_cols[0][k], t2_cols[1][k], t2_cols[2][k], t2_cols[3][k]];
			let vel_bias = [vb_cols[0][k], vb_cols[1][k], vb_cols[2][k], vb_cols[3][k]];
			writeback_lane_to_store(
				batch.store_idx[k] as usize,
				batch.counts[k] as usize,
				n_imp,
				t1_imp,
				t2_imp,
				vel_bias,
				manifolds,
				out_impulse_events,
			);
		}
	}
}

// ============================================================================
// 4-Wide Contact Velocity Solver
// ============================================================================

#[inline]
fn apply_vel_4wide(
	lin_vel: &mut Vec3x4,
	ang_vel: &mut Vec3x4,
	inv_mass_vec: Vec3x4,
	inv_inertia: &SymMat3x4,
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
fn solve_tangent_pt_4wide(
	batch: &ContactBatch4,
	pt: &mut PrecomputedPoint4,
	va: &mut Vec3x4,
	wa: &mut Vec3x4,
	vb: &mut Vec3x4,
	wb: &mut Vec3x4,
) {
	let act = pt.active_mask;
	let t1 = batch.tangent1;
	let t2 = batch.tangent2;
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

#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_normal_pt_4wide(
	batch: &ContactBatch4,
	pt: &mut PrecomputedPoint4,
	va: &mut Vec3x4,
	wa: &mut Vec3x4,
	vb: &mut Vec3x4,
	wb: &mut Vec3x4,
	mask: Mask32x4,
	use_bias: bool,
) {
	let n = batch.normal;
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
	pt.normal_impulse = F32x4::select_mask(mask, next_n, old_n);
	let jn = pt.normal_impulse - old_n;

	let imp = n * jn;
	apply_vel_4wide(
		va,
		wa,
		batch.inv_mass_a,
		&batch.inv_i_a,
		mask & batch.dyn_a_mask,
		imp,
		pt.r_a.cross(imp),
	);
	apply_vel_4wide(
		vb,
		wb,
		batch.inv_mass_b,
		&batch.inv_i_b,
		mask & batch.dyn_b_mask,
		-imp,
		-pt.r_b.cross(imp),
	);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_contact_normal_pair_block_4wide(
	batch: &ContactBatch4,
	pts: &mut [PrecomputedPoint4],
	va: &mut Vec3x4,
	wa: &mut Vec3x4,
	vb: &mut Vec3x4,
	wb: &mut Vec3x4,
	block: Block2x2x4,
	indices: (usize, usize),
	use_bias: bool,
) {
	let block_mask = block.mask;
	if !block_mask.any() {
		return;
	}
	let (i0, i1) = indices;
	let p0 = pts[i0];
	let p1 = pts[i1];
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
	pts[i0].normal_impulse = F32x4::select_mask(block_mask, x0, a0);
	pts[i1].normal_impulse = F32x4::select_mask(block_mask, x1, a1);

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
#[allow(clippy::too_many_arguments)]
fn solve_contact_velocity_4wide_core(
	batch: &mut ContactBatch4,
	points: &mut [PrecomputedPoint4],
	blocks: &[Block2x2x4],
	va: &mut Vec3x4,
	wa: &mut Vec3x4,
	vb: &mut Vec3x4,
	wb: &mut Vec3x4,
	use_bias: bool,
) {
	let max_c = batch.max_count as usize;
	let pt_s = batch.pt_start as usize;
	let blk_s = batch.block_start as usize;
	if unlikely(max_c == 0 || pt_s + max_c > points.len() || blk_s + batch.block_count as usize > blocks.len()) {
		return;
	}
	let pts = &mut points[pt_s..pt_s + max_c];
	let blks = &blocks[blk_s..blk_s + batch.block_count as usize];

	match max_c {
		1 => {
			solve_tangent_pt_4wide(batch, &mut pts[0], va, wa, vb, wb);
			if pts[0].rem_any {
				let m = pts[0].rem_mask;
				solve_normal_pt_4wide(batch, &mut pts[0], va, wa, vb, wb, m, use_bias);
			}
		}
		2 => {
			solve_tangent_pt_4wide(batch, &mut pts[0], va, wa, vb, wb);
			solve_tangent_pt_4wide(batch, &mut pts[1], va, wa, vb, wb);
			solve_contact_normal_pair_block_4wide(batch, pts, va, wa, vb, wb, blks[0], (0, 1), use_bias);
			if pts[0].rem_any {
				let m = pts[0].rem_mask;
				solve_normal_pt_4wide(batch, &mut pts[0], va, wa, vb, wb, m, use_bias);
			}
			if pts[1].rem_any {
				let m = pts[1].rem_mask;
				solve_normal_pt_4wide(batch, &mut pts[1], va, wa, vb, wb, m, use_bias);
			}
		}
		_ => {
			for pt in pts.iter_mut() {
				solve_tangent_pt_4wide(batch, pt, va, wa, vb, wb);
			}
			solve_contact_normal_pair_block_4wide(batch, pts, va, wa, vb, wb, blks[0], (0, 1), use_bias);
			if max_c == 4 {
				solve_contact_normal_pair_block_4wide(batch, pts, va, wa, vb, wb, blks[1], (2, 3), use_bias);
			}
			for pt in pts.iter_mut() {
				if pt.rem_any {
					let m = pt.rem_mask;
					solve_normal_pt_4wide(batch, pt, va, wa, vb, wb, m, use_bias);
				}
			}
		}
	}

	if unlikely(batch.has_rolling) {
		let mut wa_arr = wa.to_vecs();
		let mut wb_arr = wb.to_vecs();
		let inv_ia_arr = batch.inv_i_a.as_mats();
		let inv_ib_arr = batch.inv_i_b.as_mats();
		let mut n_imp = [[0.0_f32; 4]; 4];
		for (i, pt) in pts.iter().enumerate() {
			n_imp[i] = pt.normal_impulse.to_array();
		}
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
				if (batch.dyn_a_bits & (1 << k)) != 0 {
					wa_arr[k] += inv_ia_arr[k] * d_roll;
				}
				if (batch.dyn_b_bits & (1 << k)) != 0 {
					wb_arr[k] += inv_ib_arr[k] * (-d_roll);
				}
			}
		}
		*wa = Vec3x4::from_vecs(wa_arr);
		*wb = Vec3x4::from_vecs(wb_arr);
	}
}

pub(super) fn solve_contact_velocity_4wide(
	batch: &mut ContactBatch4,
	points: &mut [PrecomputedPoint4],
	blocks: &[Block2x2x4],
	vels: &mut [SolverVel],
	use_bias: bool,
) {
	let ia = batch.idx_a;
	let ib = batch.idx_b;
	let max_idx = ia[0]
		.max(ia[1])
		.max(ia[2])
		.max(ia[3])
		.max(ib[0])
		.max(ib[1])
		.max(ib[2])
		.max(ib[3]) as usize;
	if unlikely(max_idx >= vels.len()) {
		return;
	}
	let vels = &mut vels[..=max_idx];

	let mut va = Vec3x4::from_vecs([
		vels[ia[0] as usize].linear,
		vels[ia[1] as usize].linear,
		vels[ia[2] as usize].linear,
		vels[ia[3] as usize].linear,
	]);
	let mut wa = Vec3x4::from_vecs([
		vels[ia[0] as usize].angular,
		vels[ia[1] as usize].angular,
		vels[ia[2] as usize].angular,
		vels[ia[3] as usize].angular,
	]);
	let mut vb = Vec3x4::from_vecs([
		vels[ib[0] as usize].linear,
		vels[ib[1] as usize].linear,
		vels[ib[2] as usize].linear,
		vels[ib[3] as usize].linear,
	]);
	let mut wb = Vec3x4::from_vecs([
		vels[ib[0] as usize].angular,
		vels[ib[1] as usize].angular,
		vels[ib[2] as usize].angular,
		vels[ib[3] as usize].angular,
	]);

	solve_contact_velocity_4wide_core(batch, points, blocks, &mut va, &mut wa, &mut vb, &mut wb, use_bias);

	let va_arr = va.to_vecs();
	let wa_arr = wa.to_vecs();
	let vb_arr = vb.to_vecs();
	let wb_arr = wb.to_vecs();
	for k in 0..4 {
		if (batch.dyn_a_bits & (1 << k)) != 0 {
			let v = &mut vels[ia[k] as usize];
			v.linear = va_arr[k];
			v.angular = wa_arr[k];
		}
		if (batch.dyn_b_bits & (1 << k)) != 0 {
			let v = &mut vels[ib[k] as usize];
			v.linear = vb_arr[k];
			v.angular = wb_arr[k];
		}
	}
}

#[cfg(feature = "parallel")]
#[inline]
pub(super) fn solve_contact_velocity_4wide_atomic(
	batch: &mut ContactBatch4,
	points: &mut [PrecomputedPoint4],
	blocks: &[Block2x2x4],
	atomic_vels: &[AtomicSolverVel],
	use_bias: bool,
) {
	let ia = batch.idx_a;
	let ib = batch.idx_b;
	let max_idx = ia[0]
		.max(ia[1])
		.max(ia[2])
		.max(ia[3])
		.max(ib[0])
		.max(ib[1])
		.max(ib[2])
		.max(ib[3]) as usize;
	if unlikely(max_idx >= atomic_vels.len()) {
		return;
	}
	let atomic_vels = &atomic_vels[..=max_idx];

	let (va0, wa0) = atomic_vels[ia[0] as usize].load();
	let (va1, wa1) = atomic_vels[ia[1] as usize].load();
	let (va2, wa2) = atomic_vels[ia[2] as usize].load();
	let (va3, wa3) = atomic_vels[ia[3] as usize].load();
	let (vb0, wb0) = atomic_vels[ib[0] as usize].load();
	let (vb1, wb1) = atomic_vels[ib[1] as usize].load();
	let (vb2, wb2) = atomic_vels[ib[2] as usize].load();
	let (vb3, wb3) = atomic_vels[ib[3] as usize].load();

	let mut va = Vec3x4::from_vecs([va0, va1, va2, va3]);
	let mut wa = Vec3x4::from_vecs([wa0, wa1, wa2, wa3]);
	let mut vb = Vec3x4::from_vecs([vb0, vb1, vb2, vb3]);
	let mut wb = Vec3x4::from_vecs([wb0, wb1, wb2, wb3]);

	solve_contact_velocity_4wide_core(batch, points, blocks, &mut va, &mut wa, &mut vb, &mut wb, use_bias);

	let va_arr = va.to_vecs();
	let wa_arr = wa.to_vecs();
	let vb_arr = vb.to_vecs();
	let wb_arr = wb.to_vecs();
	let va_in = [va0, va1, va2, va3];
	let wa_in = [wa0, wa1, wa2, wa3];
	let vb_in = [vb0, vb1, vb2, vb3];
	let wb_in = [wb0, wb1, wb2, wb3];
	for k in 0..4 {
		if (batch.dyn_a_bits & (1 << k)) != 0 && (va_arr[k] != va_in[k] || wa_arr[k] != wa_in[k]) {
			atomic_vels[ia[k] as usize].store(va_arr[k], wa_arr[k]);
		}
		if (batch.dyn_b_bits & (1 << k)) != 0 && (vb_arr[k] != vb_in[k] || wb_arr[k] != wb_in[k]) {
			atomic_vels[ib[k] as usize].store(vb_arr[k], wb_arr[k]);
		}
	}
}

// ============================================================================
// 8-Wide Contact Velocity Solver
// ============================================================================

#[inline]
fn apply_vel_8wide(
	lin_vel: &mut Vec3x8,
	ang_vel: &mut Vec3x8,
	inv_mass_vec: Vec3x8,
	inv_inertia: &SymMat3x8,
	active_dyn_mask: Mask32x8,
	lin_imp: Vec3x8,
	ang_imp: Vec3x8,
) {
	let next_lin = *lin_vel + lin_imp.mul_components(inv_mass_vec);
	let next_ang = *ang_vel + inv_inertia.mul_vec3x8(ang_imp);
	*lin_vel = Vec3x8::select_mask(active_dyn_mask, next_lin, *lin_vel);
	*ang_vel = Vec3x8::select_mask(active_dyn_mask, next_ang, *ang_vel);
}

#[inline]
fn solve_tangent_pt_8wide(
	batch: &ContactBatch8,
	pt: &mut PrecomputedPoint8,
	va: &mut Vec3x8,
	wa: &mut Vec3x8,
	vb: &mut Vec3x8,
	wb: &mut Vec3x8,
) {
	let act = pt.active_mask;
	let t1 = batch.tangent1;
	let t2 = batch.tangent2;
	let max_friction = batch.friction * pt.normal_impulse;
	let rel_vel_tan = ((*va + wa.cross(pt.r_a)) - (*vb + wb.cross(pt.r_b))) - batch.tangent_velocity;
	let old_t1 = pt.tangent_impulse1;
	let old_t2 = pt.tangent_impulse2;

	let cand_t1 = old_t1 - rel_vel_tan.dot(t1) * pt.tangent_mass1;
	let cand_t2 = old_t2 - rel_vel_tan.dot(t2) * pt.tangent_mass2;
	let mut new_t1 = F32x8::select_mask(pt.tangent_mass1.cmp_gt_mask(F32x8::ZERO), cand_t1, old_t1);
	let mut new_t2 = F32x8::select_mask(pt.tangent_mass2.cmp_gt_mask(F32x8::ZERO), cand_t2, old_t2);

	let mag_sq = new_t1 * new_t1 + new_t2 * new_t2;
	let max_f_sq = max_friction * max_friction;
	let exceeded = act & mag_sq.cmp_gt_mask(max_f_sq);
	if exceeded.any() {
		let can_scale = max_friction.cmp_gt_mask(F32x8::ZERO) & mag_sq.cmp_gt_mask(F32x8::splat(1e-12));
		let scale = max_friction / mag_sq.sqrt();
		let clamped_t1 = F32x8::select_mask(can_scale, new_t1 * scale, F32x8::ZERO);
		let clamped_t2 = F32x8::select_mask(can_scale, new_t2 * scale, F32x8::ZERO);
		new_t1 = F32x8::select_mask(exceeded, clamped_t1, new_t1);
		new_t2 = F32x8::select_mask(exceeded, clamped_t2, new_t2);
	}

	pt.tangent_impulse1 = F32x8::select_mask(act, new_t1, old_t1);
	pt.tangent_impulse2 = F32x8::select_mask(act, new_t2, old_t2);
	let fric_imp = t1 * (new_t1 - old_t1) + t2 * (new_t2 - old_t2);
	apply_vel_8wide(
		va,
		wa,
		batch.inv_mass_a,
		&batch.inv_i_a,
		act & batch.dyn_a_mask,
		fric_imp,
		pt.r_a.cross(fric_imp),
	);
	apply_vel_8wide(
		vb,
		wb,
		batch.inv_mass_b,
		&batch.inv_i_b,
		act & batch.dyn_b_mask,
		-fric_imp,
		-pt.r_b.cross(fric_imp),
	);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_normal_pt_8wide(
	batch: &ContactBatch8,
	pt: &mut PrecomputedPoint8,
	va: &mut Vec3x8,
	wa: &mut Vec3x8,
	vb: &mut Vec3x8,
	wb: &mut Vec3x8,
	mask: Mask32x8,
	use_bias: bool,
) {
	let n = batch.normal;
	let bias = if use_bias {
		pt.velocity_bias
	} else {
		F32x8::select_mask(
			pt.velocity_bias.cmp_ne_mask(F32x8::ZERO),
			pt.velocity_bias,
			F32x8::ZERO,
		)
	};
	let rel_vel = (*va + wa.cross(pt.r_a)) - (*vb + wb.cross(pt.r_b));
	let jn_cand = (bias - rel_vel.dot(n)) * pt.normal_mass;
	let old_n = pt.normal_impulse;
	let next_n = (old_n + jn_cand).max(F32x8::ZERO);
	pt.normal_impulse = F32x8::select_mask(mask, next_n, old_n);
	let jn = pt.normal_impulse - old_n;

	let imp = n * jn;
	apply_vel_8wide(
		va,
		wa,
		batch.inv_mass_a,
		&batch.inv_i_a,
		mask & batch.dyn_a_mask,
		imp,
		pt.r_a.cross(imp),
	);
	apply_vel_8wide(
		vb,
		wb,
		batch.inv_mass_b,
		&batch.inv_i_b,
		mask & batch.dyn_b_mask,
		-imp,
		-pt.r_b.cross(imp),
	);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_contact_normal_pair_block_8wide(
	batch: &ContactBatch8,
	pts: &mut [PrecomputedPoint8],
	va: &mut Vec3x8,
	wa: &mut Vec3x8,
	vb: &mut Vec3x8,
	wb: &mut Vec3x8,
	block: Block2x2x8,
	indices: (usize, usize),
	use_bias: bool,
) {
	let block_mask = block.mask;
	if !block_mask.any() {
		return;
	}
	let (i0, i1) = indices;
	let p0 = pts[i0];
	let p1 = pts[i1];
	let n = batch.normal;
	let bias0 = if use_bias {
		p0.velocity_bias
	} else {
		F32x8::select_mask(
			p0.velocity_bias.cmp_ne_mask(F32x8::ZERO),
			p0.velocity_bias,
			F32x8::ZERO,
		)
	};
	let bias1 = if use_bias {
		p1.velocity_bias
	} else {
		F32x8::select_mask(
			p1.velocity_bias.cmp_ne_mask(F32x8::ZERO),
			p1.velocity_bias,
			F32x8::ZERO,
		)
	};

	let vn0 = ((*va + wa.cross(p0.r_a)) - (*vb + wb.cross(p0.r_b))).dot(n);
	let vn1 = ((*va + wa.cross(p1.r_a)) - (*vb + wb.cross(p1.r_b))).dot(n);

	let a0 = p0.normal_impulse;
	let a1 = p1.normal_impulse;
	let b0 = (vn0 - bias0) - (block.k00 * a0 + block.k01 * a1);
	let b1 = (vn1 - bias1) - (block.k01 * a0 + block.k11 * a1);

	let (x0, x1) = block.solve_lcp_8wide(b0, b1);
	let d0 = x0 - a0;
	let d1 = x1 - a1;
	pts[i0].normal_impulse = F32x8::select_mask(block_mask, x0, a0);
	pts[i1].normal_impulse = F32x8::select_mask(block_mask, x1, a1);

	let imp0 = n * d0;
	let imp1 = n * d1;
	let total_imp = imp0 + imp1;
	apply_vel_8wide(
		va,
		wa,
		batch.inv_mass_a,
		&batch.inv_i_a,
		block_mask & batch.dyn_a_mask,
		total_imp,
		p0.r_a.cross(imp0) + p1.r_a.cross(imp1),
	);
	apply_vel_8wide(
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
#[allow(clippy::too_many_arguments)]
fn solve_contact_velocity_8wide_core(
	batch: &mut ContactBatch8,
	points: &mut [PrecomputedPoint8],
	blocks: &[Block2x2x8],
	va: &mut Vec3x8,
	wa: &mut Vec3x8,
	vb: &mut Vec3x8,
	wb: &mut Vec3x8,
	use_bias: bool,
) {
	let max_c = batch.max_count as usize;
	let pt_s = batch.pt_start as usize;
	let blk_s = batch.block_start as usize;
	if unlikely(max_c == 0 || pt_s + max_c > points.len() || blk_s + batch.block_count as usize > blocks.len()) {
		return;
	}
	let pts = &mut points[pt_s..pt_s + max_c];
	let blks = &blocks[blk_s..blk_s + batch.block_count as usize];

	match max_c {
		1 => {
			solve_tangent_pt_8wide(batch, &mut pts[0], va, wa, vb, wb);
			if pts[0].rem_any {
				let m = pts[0].rem_mask;
				solve_normal_pt_8wide(batch, &mut pts[0], va, wa, vb, wb, m, use_bias);
			}
		}
		2 => {
			solve_tangent_pt_8wide(batch, &mut pts[0], va, wa, vb, wb);
			solve_tangent_pt_8wide(batch, &mut pts[1], va, wa, vb, wb);
			solve_contact_normal_pair_block_8wide(batch, pts, va, wa, vb, wb, blks[0], (0, 1), use_bias);
			if pts[0].rem_any {
				let m = pts[0].rem_mask;
				solve_normal_pt_8wide(batch, &mut pts[0], va, wa, vb, wb, m, use_bias);
			}
			if pts[1].rem_any {
				let m = pts[1].rem_mask;
				solve_normal_pt_8wide(batch, &mut pts[1], va, wa, vb, wb, m, use_bias);
			}
		}
		_ => {
			for pt in pts.iter_mut() {
				solve_tangent_pt_8wide(batch, pt, va, wa, vb, wb);
			}
			solve_contact_normal_pair_block_8wide(batch, pts, va, wa, vb, wb, blks[0], (0, 1), use_bias);
			if max_c == 4 {
				solve_contact_normal_pair_block_8wide(batch, pts, va, wa, vb, wb, blks[1], (2, 3), use_bias);
			}
			for pt in pts.iter_mut() {
				if pt.rem_any {
					let m = pt.rem_mask;
					solve_normal_pt_8wide(batch, pt, va, wa, vb, wb, m, use_bias);
				}
			}
		}
	}

	if unlikely(batch.has_rolling) {
		let mut wa_arr = wa.to_vecs();
		let mut wb_arr = wb.to_vecs();
		let inv_ia_arr = batch.inv_i_a.as_mats();
		let inv_ib_arr = batch.inv_i_b.as_mats();
		let mut n_imp = [[0.0_f32; 8]; 4];
		for (i, pt) in pts.iter().enumerate() {
			n_imp[i] = pt.normal_impulse.to_array();
		}
		for k in 0..8 {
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
				if (batch.dyn_a_bits & (1 << k)) != 0 {
					wa_arr[k] += inv_ia_arr[k] * d_roll;
				}
				if (batch.dyn_b_bits & (1 << k)) != 0 {
					wb_arr[k] += inv_ib_arr[k] * (-d_roll);
				}
			}
		}
		*wa = Vec3x8::from_vecs(wa_arr);
		*wb = Vec3x8::from_vecs(wb_arr);
	}
}

pub(super) fn solve_contact_velocity_8wide(
	batch: &mut ContactBatch8,
	points: &mut [PrecomputedPoint8],
	blocks: &[Block2x2x8],
	vels: &mut [SolverVel],
	use_bias: bool,
) {
	let ia = batch.idx_a;
	let ib = batch.idx_b;
	let max_idx = ia.iter().chain(ib.iter()).copied().max().unwrap_or(0) as usize;
	if unlikely(max_idx >= vels.len()) {
		return;
	}
	let vels = &mut vels[..=max_idx];

	let mut va = Vec3x8::from_vecs(ia.map(|i| vels[i as usize].linear));
	let mut wa = Vec3x8::from_vecs(ia.map(|i| vels[i as usize].angular));
	let mut vb = Vec3x8::from_vecs(ib.map(|i| vels[i as usize].linear));
	let mut wb = Vec3x8::from_vecs(ib.map(|i| vels[i as usize].angular));

	solve_contact_velocity_8wide_core(batch, points, blocks, &mut va, &mut wa, &mut vb, &mut wb, use_bias);

	let va_arr = va.to_vecs();
	let wa_arr = wa.to_vecs();
	let vb_arr = vb.to_vecs();
	let wb_arr = wb.to_vecs();
	for k in 0..8 {
		if (batch.dyn_a_bits & (1 << k)) != 0 {
			let v = &mut vels[ia[k] as usize];
			v.linear = va_arr[k];
			v.angular = wa_arr[k];
		}
		if (batch.dyn_b_bits & (1 << k)) != 0 {
			let v = &mut vels[ib[k] as usize];
			v.linear = vb_arr[k];
			v.angular = wb_arr[k];
		}
	}
}

#[cfg(feature = "parallel")]
#[inline]
pub(super) fn solve_contact_velocity_8wide_atomic(
	batch: &mut ContactBatch8,
	points: &mut [PrecomputedPoint8],
	blocks: &[Block2x2x8],
	atomic_vels: &[AtomicSolverVel],
	use_bias: bool,
) {
	let ia = batch.idx_a;
	let ib = batch.idx_b;
	let max_idx = ia.iter().chain(ib.iter()).copied().max().unwrap_or(0) as usize;
	if unlikely(max_idx >= atomic_vels.len()) {
		return;
	}
	let atomic_vels = &atomic_vels[..=max_idx];

	let mut va_arr = [Vec3::ZERO; 8];
	let mut wa_arr = [Vec3::ZERO; 8];
	let mut vb_arr = [Vec3::ZERO; 8];
	let mut wb_arr = [Vec3::ZERO; 8];
	for k in 0..8 {
		(va_arr[k], wa_arr[k]) = atomic_vels[ia[k] as usize].load();
		(vb_arr[k], wb_arr[k]) = atomic_vels[ib[k] as usize].load();
	}

	let mut va = Vec3x8::from_vecs(va_arr);
	let mut wa = Vec3x8::from_vecs(wa_arr);
	let mut vb = Vec3x8::from_vecs(vb_arr);
	let mut wb = Vec3x8::from_vecs(wb_arr);

	solve_contact_velocity_8wide_core(batch, points, blocks, &mut va, &mut wa, &mut vb, &mut wb, use_bias);

	let va_out = va.to_vecs();
	let wa_out = wa.to_vecs();
	let vb_out = vb.to_vecs();
	let wb_out = wb.to_vecs();
	for k in 0..8 {
		if (batch.dyn_a_bits & (1 << k)) != 0 && (va_out[k] != va_arr[k] || wa_out[k] != wa_arr[k]) {
			atomic_vels[ia[k] as usize].store(va_out[k], wa_out[k]);
		}
		if (batch.dyn_b_bits & (1 << k)) != 0 && (vb_out[k] != vb_arr[k] || wb_out[k] != wb_arr[k]) {
			atomic_vels[ib[k] as usize].store(vb_out[k], wb_out[k]);
		}
	}
}

// ============================================================================
// NGS (Scalar + 4-Wide + 8-Wide SIMD Position Solver)
// ============================================================================

#[derive(Debug, Clone, Copy)]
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
	let count = m.contact_count.min(4) as usize;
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

#[cfg(feature = "parallel")]
#[inline]
pub(super) fn build_ngs_manifold_atomic(
	m: &ContactManifold,
	ia: usize,
	ib: usize,
	ba: &SolverBody,
	bb: &SolverBody,
	atomic_poses: &[AtomicSolverPose],
) -> Option<NgsManifold> {
	if m.is_trigger_pair || m.contact_count == 0 || ia == ib || (!ba.is_dynamic && !bb.is_dynamic) {
		return None;
	}
	let count = m.contact_count.min(4) as usize;
	let n = m.normal;
	let dyn_a = ba.is_dynamic;
	let dyn_b = bb.is_dynamic;
	let pose_a = (!dyn_a).then(|| atomic_poses[ia].load());
	let pose_b = (!dyn_b).then(|| atomic_poses[ib].load());
	let mut valid_mask = 0u8;
	let mut local_a = [Vec3::ZERO; 4];
	let mut local_b = [Vec3::ZERO; 4];

	for i in 0..count {
		let cp = &m.contacts[i];
		if cp.penetration < 0.0 {
			continue;
		}
		valid_mask |= 1 << i;
		local_a[i] = if let Some(pa) = pose_a {
			Vec3::new((pa.position + pa.orientation * cp.local_point_a).dot(n), 0.0, 0.0)
		} else {
			cp.local_point_a
		};
		local_b[i] = if let Some(pb) = pose_b {
			Vec3::new((pb.position + pb.orientation * cp.local_point_b).dot(n), 0.0, 0.0)
		} else {
			cp.local_point_b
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
	let count = m.contact_count.min(4) as usize;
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
	if unlikely(dp_len_sq > max_lin * max_lin) {
		dp *= max_lin / dp_len_sq.sqrt();
	}
	pose.position += dp;

	let dth_sq = dtheta.length_squared();
	let max_ang = PhysicsConstants::MAX_ANGULAR_CORRECTION;
	if unlikely(dth_sq > max_ang * max_ang) {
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
	inv_i_a: &SymMat3,
	pose_b: &mut Pose,
	inv_i_b: &SymMat3,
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
	inv_i_a: &SymMat3,
	pose_b: &mut Pose,
	inv_i_b: &SymMat3,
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
pub(super) fn solve_ngs_manifold(nm: &NgsManifold, poses: &mut [Pose], inv_inertias: &[SymMat3]) -> bool {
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
pub(super) fn solve_ngs_manifold_atomic(
	nm: &NgsManifold,
	atomic_poses: &[AtomicSolverPose],
	inv_inertias: &[SymMat3],
) -> bool {
	if nm.valid_mask == 0 {
		return false;
	}
	let ia = nm.idx_a as usize;
	let ib = nm.idx_b as usize;
	let mut pose_a = atomic_poses[ia].load();
	let mut pose_b = atomic_poses[ib].load();
	if solve_ngs_manifold_core(nm, &mut pose_a, &inv_inertias[ia], &mut pose_b, &inv_inertias[ib]) {
		if nm.dyn_a {
			atomic_poses[ia].store(pose_a);
		}
		if nm.dyn_b {
			atomic_poses[ib].store(pose_b);
		}
		true
	} else {
		false
	}
}

#[cfg(feature = "parallel")]
#[inline]
pub(super) fn solve_ngs_manifold_atomic_inv_i(
	nm: &NgsManifold,
	atomic_poses: &[AtomicSolverPose],
	inv_inertias: &[AtomicSolverInvInertia],
) -> bool {
	if nm.valid_mask == 0 {
		return false;
	}
	let ia = nm.idx_a as usize;
	let ib = nm.idx_b as usize;
	let mut pose_a = atomic_poses[ia].load();
	let mut pose_b = atomic_poses[ib].load();
	let inv_i_a = inv_inertias[ia].load();
	let inv_i_b = inv_inertias[ib].load();
	if solve_ngs_manifold_core(nm, &mut pose_a, &inv_i_a, &mut pose_b, &inv_i_b) {
		if nm.dyn_a {
			atomic_poses[ia].store(pose_a);
		}
		if nm.dyn_b {
			atomic_poses[ib].store(pose_b);
		}
		true
	} else {
		false
	}
}

// ============================================================================
// 4-Wide & 8-Wide SIMD NGS Contact Batches
// ============================================================================

#[derive(Clone, Copy)]
struct Quatx4 {
	x: F32x4,
	y: F32x4,
	z: F32x4,
	w: F32x4,
}

impl Quatx4 {
	#[inline]
	fn from_quats(q: [Quat; 4]) -> Self {
		Self {
			x: F32x4::new(q[0].x, q[1].x, q[2].x, q[3].x),
			y: F32x4::new(q[0].y, q[1].y, q[2].y, q[3].y),
			z: F32x4::new(q[0].z, q[1].z, q[2].z, q[3].z),
			w: F32x4::new(q[0].w, q[1].w, q[2].w, q[3].w),
		}
	}

	#[inline]
	fn to_quats(self) -> [Quat; 4] {
		let x = self.x.to_array();
		let y = self.y.to_array();
		let z = self.z.to_array();
		let w = self.w.to_array();
		core::array::from_fn(|k| Quat::from_xyzw(x[k], y[k], z[k], w[k]))
	}

	#[inline]
	fn mul_vec3(self, v: Vec3x4) -> Vec3x4 {
		let qv = Vec3x4::new(self.x, self.y, self.z);
		let t = qv.cross(v) * F32x4::splat(2.0);
		v + t * self.w + qv.cross(t)
	}

	#[inline]
	fn conj_mul_vec3(self, v: Vec3x4) -> Vec3x4 {
		let qv = Vec3x4::new(-self.x, -self.y, -self.z);
		let t = qv.cross(v) * F32x4::splat(2.0);
		v + t * self.w + qv.cross(t)
	}

	#[inline]
	fn mul_quat(self, rhs: Self) -> Self {
		Self {
			x: self.w * rhs.x + (self.x * rhs.w + (self.y * rhs.z - self.z * rhs.y)),
			y: self.w * rhs.y + (self.y * rhs.w + (self.z * rhs.x - self.x * rhs.z)),
			z: self.w * rhs.z + (self.z * rhs.w + (self.x * rhs.y - self.y * rhs.x)),
			w: self.w * rhs.w - (self.x * rhs.x + (self.y * rhs.y + self.z * rhs.z)),
		}
	}

	#[inline]
	fn select_mask(mask: Mask32x4, a: Self, b: Self) -> Self {
		Self {
			x: F32x4::select_mask(mask, a.x, b.x),
			y: F32x4::select_mask(mask, a.y, b.y),
			z: F32x4::select_mask(mask, a.z, b.z),
			w: F32x4::select_mask(mask, a.w, b.w),
		}
	}

	#[inline]
	fn integrate_delta(self, dtheta: Vec3x4, active: Mask32x4) -> (Self, Mask32x4) {
		let angle_sq = dtheta.length_squared();
		let rot_mask = active & angle_sq.cmp_gt_mask(F32x4::splat(1e-24));
		if !rot_mask.any() {
			return (self, Mask32x4::FALSE);
		}
		let small = angle_sq.cmp_lt_mask(F32x4::splat(0.04));
		if likely((!rot_mask | small).all()) {
			let half_sq = F32x4::splat(0.25) * angle_sq;
			let half_sq2 = half_sq * half_sq;
			let s = F32x4::splat(0.5)
				* (F32x4::ONE - half_sq * F32x4::splat(1.0 / 6.0) + half_sq2 * F32x4::splat(1.0 / 120.0));
			let c = F32x4::ONE - half_sq * F32x4::splat(0.5) + half_sq2 * F32x4::splat(1.0 / 24.0);
			let dq = Self {
				x: dtheta.x * s,
				y: dtheta.y * s,
				z: dtheta.z * s,
				w: c,
			};
			let prod = dq.mul_quat(self);
			let len_sq = prod.x * prod.x + (prod.y * prod.y + (prod.z * prod.z + prod.w * prod.w));
			let ok = rot_mask & len_sq.cmp_gt_mask(F32x4::splat(1e-12));
			let inv = len_sq.sqrt().recip();
			let norm = Self {
				x: prod.x * inv,
				y: prod.y * inv,
				z: prod.z * inv,
				w: prod.w * inv,
			};
			(Self::select_mask(ok, norm, self), ok)
		} else {
			let q_arr = self.to_quats();
			let d_arr = dtheta.to_vecs();
			let mask_bits = rot_mask.bitmask();
			let mut out = q_arr;
			for k in 0..4 {
				if (mask_bits & (1 << k)) != 0 {
					out[k] = integrate_quat_delta(q_arr[k], d_arr[k]);
				}
			}
			(Self::from_quats(out), rot_mask)
		}
	}
}

#[derive(Clone, Copy)]
struct Quatx8 {
	x: F32x8,
	y: F32x8,
	z: F32x8,
	w: F32x8,
}

impl Quatx8 {
	#[inline]
	fn from_quats(q: [Quat; 8]) -> Self {
		Self {
			x: F32x8::from_array(q.map(|v| v.x)),
			y: F32x8::from_array(q.map(|v| v.y)),
			z: F32x8::from_array(q.map(|v| v.z)),
			w: F32x8::from_array(q.map(|v| v.w)),
		}
	}

	#[inline]
	fn to_quats(self) -> [Quat; 8] {
		let x = self.x.to_array();
		let y = self.y.to_array();
		let z = self.z.to_array();
		let w = self.w.to_array();
		core::array::from_fn(|k| Quat::from_xyzw(x[k], y[k], z[k], w[k]))
	}

	#[inline]
	fn mul_vec3(self, v: Vec3x8) -> Vec3x8 {
		let qv = Vec3x8::new(self.x, self.y, self.z);
		let t = qv.cross(v) * F32x8::splat(2.0);
		v + t * self.w + qv.cross(t)
	}

	#[inline]
	fn conj_mul_vec3(self, v: Vec3x8) -> Vec3x8 {
		let qv = Vec3x8::new(-self.x, -self.y, -self.z);
		let t = qv.cross(v) * F32x8::splat(2.0);
		v + t * self.w + qv.cross(t)
	}

	#[inline]
	fn mul_quat(self, rhs: Self) -> Self {
		Self {
			x: self.w * rhs.x + (self.x * rhs.w + (self.y * rhs.z - self.z * rhs.y)),
			y: self.w * rhs.y + (self.y * rhs.w + (self.z * rhs.x - self.x * rhs.z)),
			z: self.w * rhs.z + (self.z * rhs.w + (self.x * rhs.y - self.y * rhs.x)),
			w: self.w * rhs.w - (self.x * rhs.x + (self.y * rhs.y + self.z * rhs.z)),
		}
	}

	#[inline]
	fn select_mask(mask: Mask32x8, a: Self, b: Self) -> Self {
		Self {
			x: F32x8::select_mask(mask, a.x, b.x),
			y: F32x8::select_mask(mask, a.y, b.y),
			z: F32x8::select_mask(mask, a.z, b.z),
			w: F32x8::select_mask(mask, a.w, b.w),
		}
	}

	#[inline]
	fn integrate_delta(self, dtheta: Vec3x8, active: Mask32x8) -> (Self, Mask32x8) {
		let angle_sq = dtheta.length_squared();
		let rot_mask = active & angle_sq.cmp_gt_mask(F32x8::splat(1e-24));
		if !rot_mask.any() {
			return (self, Mask32x8::FALSE);
		}
		let small = angle_sq.cmp_lt_mask(F32x8::splat(0.04));
		if likely((!rot_mask | small).all()) {
			let half_sq = F32x8::splat(0.25) * angle_sq;
			let half_sq2 = half_sq * half_sq;
			let s = F32x8::splat(0.5)
				* (F32x8::ONE - half_sq * F32x8::splat(1.0 / 6.0) + half_sq2 * F32x8::splat(1.0 / 120.0));
			let c = F32x8::ONE - half_sq * F32x8::splat(0.5) + half_sq2 * F32x8::splat(1.0 / 24.0);
			let dq = Self {
				x: dtheta.x * s,
				y: dtheta.y * s,
				z: dtheta.z * s,
				w: c,
			};
			let prod = dq.mul_quat(self);
			let len_sq = prod.x * prod.x + (prod.y * prod.y + (prod.z * prod.z + prod.w * prod.w));
			let ok = rot_mask & len_sq.cmp_gt_mask(F32x8::splat(1e-12));
			let inv = len_sq.sqrt().recip();
			let norm = Self {
				x: prod.x * inv,
				y: prod.y * inv,
				z: prod.z * inv,
				w: prod.w * inv,
			};
			(Self::select_mask(ok, norm, self), ok)
		} else {
			let q_arr = self.to_quats();
			let d_arr = dtheta.to_vecs();
			let mask_bits = rot_mask.bitmask();
			let mut out = q_arr;
			for k in 0..8 {
				if (mask_bits & (1 << k)) != 0 {
					out[k] = integrate_quat_delta(q_arr[k], d_arr[k]);
				}
			}
			(Self::from_quats(out), rot_mask)
		}
	}
}

#[inline]
fn apply_ngs_pose_delta_4wide(
	pos: &mut Vec3x4,
	orient: &mut Quatx4,
	dp: Vec3x4,
	dtheta: Vec3x4,
	active: Mask32x4,
) -> Mask32x4 {
	let max_lin = F32x4::splat(PhysicsConstants::MAX_LINEAR_CORRECTION);
	let dp_len_sq = dp.length_squared();
	let clamp_lin = dp_len_sq.cmp_gt_mask(max_lin * max_lin);
	let dp_clamped = if unlikely(clamp_lin.any()) {
		let scale = max_lin / dp_len_sq.sqrt();
		Vec3x4::select_mask(clamp_lin, dp * scale, dp)
	} else {
		dp
	};
	*pos = Vec3x4::select_mask(active, *pos + dp_clamped, *pos);

	let max_ang = F32x4::splat(PhysicsConstants::MAX_ANGULAR_CORRECTION);
	let dth_sq = dtheta.length_squared();
	let clamp_ang = dth_sq.cmp_gt_mask(max_ang * max_ang);
	let dth_clamped = if unlikely(clamp_ang.any()) {
		let scale = max_ang / dth_sq.sqrt();
		Vec3x4::select_mask(clamp_ang, dtheta * scale, dtheta)
	} else {
		dtheta
	};
	let (next_q, rot_mask) = orient.integrate_delta(dth_clamped, active);
	*orient = next_q;
	rot_mask
}

#[inline]
fn apply_ngs_pose_delta_8wide(
	pos: &mut Vec3x8,
	orient: &mut Quatx8,
	dp: Vec3x8,
	dtheta: Vec3x8,
	active: Mask32x8,
) -> Mask32x8 {
	let max_lin = F32x8::splat(PhysicsConstants::MAX_LINEAR_CORRECTION);
	let dp_len_sq = dp.length_squared();
	let clamp_lin = dp_len_sq.cmp_gt_mask(max_lin * max_lin);
	let dp_clamped = if unlikely(clamp_lin.any()) {
		let scale = max_lin / dp_len_sq.sqrt();
		Vec3x8::select_mask(clamp_lin, dp * scale, dp)
	} else {
		dp
	};
	*pos = Vec3x8::select_mask(active, *pos + dp_clamped, *pos);

	let max_ang = F32x8::splat(PhysicsConstants::MAX_ANGULAR_CORRECTION);
	let dth_sq = dtheta.length_squared();
	let clamp_ang = dth_sq.cmp_gt_mask(max_ang * max_ang);
	let dth_clamped = if unlikely(clamp_ang.any()) {
		let scale = max_ang / dth_sq.sqrt();
		Vec3x8::select_mask(clamp_ang, dtheta * scale, dtheta)
	} else {
		dtheta
	};
	let (next_q, rot_mask) = orient.integrate_delta(dth_clamped, active);
	*orient = next_q;
	rot_mask
}

/// 4-wide SIMD NGS contact batch.
#[derive(Debug, Clone, Copy)]
pub(super) struct NgsBatch4 {
	pub(super) idx_a: [u32; 4],
	pub(super) idx_b: [u32; 4],
	dyn_a_bits: u8,
	dyn_b_bits: u8,
	max_count: u8,
	dyn_a_mask: Mask32x4,
	dyn_b_mask: Mask32x4,
	pt_valid_mask: [Mask32x4; 4],
	normal: Vec3x4,
	eff_inv_mass_n: F32x4,
	inv_mass_a_n: Vec3x4,
	inv_mass_b_n: Vec3x4,
	local_a: [Vec3x4; 4],
	local_b: [Vec3x4; 4],
	inv_i_a: SymMat3x4,
	inv_i_b: SymMat3x4,
}

impl NgsBatch4 {
	pub(super) fn pack(nms: [&NgsManifold; 4], inv_inertias: &[SymMat3]) -> Self {
		Self::pack_with(nms, |i| inv_inertias[i])
	}

	#[cfg(feature = "parallel")]
	pub(super) fn pack_atomic(nms: [&NgsManifold; 4], inv_inertias: &[AtomicSolverInvInertia]) -> Self {
		Self::pack_with(nms, |i| inv_inertias[i].load())
	}

	#[inline]
	fn pack_with(nms: [&NgsManifold; 4], inv_i: impl Fn(usize) -> SymMat3) -> Self {
		let idx_a = nms.map(|m| m.idx_a);
		let idx_b = nms.map(|m| m.idx_b);
		let mut dyn_a_bits = 0u8;
		let mut dyn_b_bits = 0u8;
		let mut dyn_a_bools = [false; 4];
		let mut dyn_b_bools = [false; 4];
		let mut max_count = 0u8;
		for k in 0..4 {
			let valid = nms[k].valid_mask != 0;
			if valid && nms[k].dyn_a {
				dyn_a_bits |= 1 << k;
				dyn_a_bools[k] = true;
			}
			if valid && nms[k].dyn_b {
				dyn_b_bits |= 1 << k;
				dyn_b_bools[k] = true;
			}
			if valid {
				max_count = max_count.max(nms[k].count);
			}
		}
		let pt_valid_mask = core::array::from_fn(|i| {
			Mask32x4::from_bools(core::array::from_fn(|k| (nms[k].valid_mask & (1 << i)) != 0))
		});
		let local_a = core::array::from_fn(|i| Vec3x4::from_vecs(nms.map(|m| m.local_a[i])));
		let local_b = core::array::from_fn(|i| Vec3x4::from_vecs(nms.map(|m| m.local_b[i])));
		Self {
			idx_a,
			idx_b,
			dyn_a_bits,
			dyn_b_bits,
			max_count,
			dyn_a_mask: Mask32x4::from_bools(dyn_a_bools),
			dyn_b_mask: Mask32x4::from_bools(dyn_b_bools),
			pt_valid_mask,
			normal: Vec3x4::from_vecs(nms.map(|m| m.normal)),
			eff_inv_mass_n: F32x4::from_array(nms.map(|m| m.eff_inv_mass_n)),
			inv_mass_a_n: Vec3x4::from_vecs(nms.map(|m| m.inv_mass_a_n)),
			inv_mass_b_n: Vec3x4::from_vecs(nms.map(|m| m.inv_mass_b_n)),
			local_a,
			local_b,
			inv_i_a: SymMat3x4::from_mats(idx_a.map(|i| inv_i(i as usize))),
			inv_i_b: SymMat3x4::from_mats(idx_b.map(|i| inv_i(i as usize))),
		}
	}
}

/// 8-wide SIMD NGS contact batch.
#[derive(Debug, Clone, Copy)]
pub(super) struct NgsBatch8 {
	pub(super) idx_a: [u32; 8],
	pub(super) idx_b: [u32; 8],
	dyn_a_bits: u8,
	dyn_b_bits: u8,
	max_count: u8,
	dyn_a_mask: Mask32x8,
	dyn_b_mask: Mask32x8,
	pt_valid_mask: [Mask32x8; 4],
	normal: Vec3x8,
	eff_inv_mass_n: F32x8,
	inv_mass_a_n: Vec3x8,
	inv_mass_b_n: Vec3x8,
	local_a: [Vec3x8; 4],
	local_b: [Vec3x8; 4],
	inv_i_a: SymMat3x8,
	inv_i_b: SymMat3x8,
}

impl NgsBatch8 {
	pub(super) fn pack(nms: [&NgsManifold; 8], inv_inertias: &[SymMat3]) -> Self {
		Self::pack_with(nms, |i| inv_inertias[i])
	}

	#[cfg(feature = "parallel")]
	pub(super) fn pack_atomic(nms: [&NgsManifold; 8], inv_inertias: &[AtomicSolverInvInertia]) -> Self {
		Self::pack_with(nms, |i| inv_inertias[i].load())
	}

	#[inline]
	fn pack_with(nms: [&NgsManifold; 8], inv_i: impl Fn(usize) -> SymMat3) -> Self {
		let idx_a = nms.map(|m| m.idx_a);
		let idx_b = nms.map(|m| m.idx_b);
		let mut dyn_a_bits = 0u8;
		let mut dyn_b_bits = 0u8;
		let mut dyn_a_bools = [false; 8];
		let mut dyn_b_bools = [false; 8];
		let mut max_count = 0u8;
		for k in 0..8 {
			let valid = nms[k].valid_mask != 0;
			if valid && nms[k].dyn_a {
				dyn_a_bits |= 1 << k;
				dyn_a_bools[k] = true;
			}
			if valid && nms[k].dyn_b {
				dyn_b_bits |= 1 << k;
				dyn_b_bools[k] = true;
			}
			if valid {
				max_count = max_count.max(nms[k].count);
			}
		}
		let pt_valid_mask = core::array::from_fn(|i| {
			Mask32x8::from_bools(core::array::from_fn(|k| (nms[k].valid_mask & (1 << i)) != 0))
		});
		let local_a = core::array::from_fn(|i| Vec3x8::from_vecs(nms.map(|m| m.local_a[i])));
		let local_b = core::array::from_fn(|i| Vec3x8::from_vecs(nms.map(|m| m.local_b[i])));
		Self {
			idx_a,
			idx_b,
			dyn_a_bits,
			dyn_b_bits,
			max_count,
			dyn_a_mask: Mask32x8::from_bools(dyn_a_bools),
			dyn_b_mask: Mask32x8::from_bools(dyn_b_bools),
			pt_valid_mask,
			normal: Vec3x8::from_vecs(nms.map(|m| m.normal)),
			eff_inv_mass_n: F32x8::from_array(nms.map(|m| m.eff_inv_mass_n)),
			inv_mass_a_n: Vec3x8::from_vecs(nms.map(|m| m.inv_mass_a_n)),
			inv_mass_b_n: Vec3x8::from_vecs(nms.map(|m| m.inv_mass_b_n)),
			local_a,
			local_b,
			inv_i_a: SymMat3x8::from_mats(idx_a.map(|i| inv_i(i as usize))),
			inv_i_b: SymMat3x8::from_mats(idx_b.map(|i| inv_i(i as usize))),
		}
	}
}

#[inline]
fn eval_contact_c_4wide(
	batch: &NgsBatch4,
	i: usize,
	p_base_n: F32x4,
	n_la: Vec3x4,
	n_lb: Vec3x4,
) -> F32x4 {
	let term_a = F32x4::select_mask(batch.dyn_a_mask, batch.local_a[i].dot(n_la), batch.local_a[i].x);
	let term_b = F32x4::select_mask(batch.dyn_b_mask, batch.local_b[i].dot(n_lb), batch.local_b[i].x);
	let pen_live = -(p_base_n + term_a - term_b);
	let slop = F32x4::splat(PhysicsConstants::LINEAR_SLOP);
	let factor = F32x4::splat(PhysicsConstants::POSITION_CORRECTION_FACTOR);
	let max_c = F32x4::splat(PhysicsConstants::MAX_LINEAR_CORRECTION);
	let raw = ((pen_live - slop) * factor).max(F32x4::ZERO).min(max_c);
	F32x4::select_mask(batch.pt_valid_mask[i] & pen_live.cmp_gt_mask(slop), raw, F32x4::ZERO)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_ngs_block_pair_4wide(
	batch: &NgsBatch4,
	i0: usize,
	i1: usize,
	c0: F32x4,
	c1: F32x4,
	pair_mask: Mask32x4,
	pos_a: &mut Vec3x4,
	q_a: &mut Quatx4,
	pos_b: &mut Vec3x4,
	q_b: &mut Quatx4,
) -> (Mask32x4, Mask32x4, Mask32x4) {
	if !pair_mask.any() {
		return (Mask32x4::FALSE, Mask32x4::FALSE, Mask32x4::FALSE);
	}
	let n = batch.normal;
	let mut k00 = batch.eff_inv_mass_n;
	let mut k11 = batch.eff_inv_mass_n;
	let mut k01 = batch.eff_inv_mass_n;

	let (ia_ra0, ia_ra1) = if batch.dyn_a_bits != 0 {
		let ra0_n = q_a.mul_vec3(batch.local_a[i0]).cross(n);
		let ra1_n = q_a.mul_vec3(batch.local_a[i1]).cross(n);
		let ia0 = batch.inv_i_a.mul_vec3x4(ra0_n);
		let ia1 = batch.inv_i_a.mul_vec3x4(ra1_n);
		k00 += F32x4::select_mask(batch.dyn_a_mask, ia0.dot(ra0_n), F32x4::ZERO);
		k11 += F32x4::select_mask(batch.dyn_a_mask, ia1.dot(ra1_n), F32x4::ZERO);
		k01 += F32x4::select_mask(batch.dyn_a_mask, ia0.dot(ra1_n), F32x4::ZERO);
		(ia0, ia1)
	} else {
		(Vec3x4::ZERO, Vec3x4::ZERO)
	};

	let (ib_rb0, ib_rb1) = if batch.dyn_b_bits != 0 {
		let rb0_n = q_b.mul_vec3(batch.local_b[i0]).cross(n);
		let rb1_n = q_b.mul_vec3(batch.local_b[i1]).cross(n);
		let ib0 = batch.inv_i_b.mul_vec3x4(rb0_n);
		let ib1 = batch.inv_i_b.mul_vec3x4(rb1_n);
		k00 += F32x4::select_mask(batch.dyn_b_mask, ib0.dot(rb0_n), F32x4::ZERO);
		k11 += F32x4::select_mask(batch.dyn_b_mask, ib1.dot(rb1_n), F32x4::ZERO);
		k01 += F32x4::select_mask(batch.dyn_b_mask, ib0.dot(rb1_n), F32x4::ZERO);
		(ib0, ib1)
	} else {
		(Vec3x4::ZERO, Vec3x4::ZERO)
	};

	let det = k00 * k11 - k01 * k01;
	let valid_blk = pair_mask
		& k00.cmp_gt_mask(F32x4::splat(1e-15))
		& k11.cmp_gt_mask(F32x4::splat(1e-15))
		& det.cmp_gt_mask(F32x4::splat(1e-30))
		& (k00 * k00).cmp_lt_mask(F32x4::splat(1000.0) * det);
	if !valid_blk.any() {
		return (Mask32x4::FALSE, Mask32x4::FALSE, Mask32x4::FALSE);
	}
	let inv_det = F32x4::select_mask(valid_blk, det.recip(), F32x4::ZERO);
	let blk = Block2x2x4 {
		k00: F32x4::select_mask(valid_blk, k00, F32x4::ONE),
		k11: F32x4::select_mask(valid_blk, k11, F32x4::ONE),
		k01: F32x4::select_mask(valid_blk, k01, F32x4::ZERO),
		m00: k11 * inv_det,
		m11: k00 * inv_det,
		m01: -k01 * inv_det,
		mask: valid_blk,
	};
	let (dp0, dp1) = blk.solve_lcp_4wide(-c0, -c1);
	let dp_tot = dp0 + dp1;
	let moved_mask = valid_blk & dp_tot.cmp_gt_mask(F32x4::ZERO);
	let rot_a = if moved_mask.any() {
		apply_ngs_pose_delta_4wide(
			pos_a,
			q_a,
			batch.inv_mass_a_n * dp_tot,
			ia_ra0 * dp0 + ia_ra1 * dp1,
			moved_mask & batch.dyn_a_mask,
		)
	} else {
		Mask32x4::FALSE
	};
	let rot_b = if moved_mask.any() {
		apply_ngs_pose_delta_4wide(
			pos_b,
			q_b,
			-batch.inv_mass_b_n * dp_tot,
			-(ib_rb0 * dp0 + ib_rb1 * dp1),
			moved_mask & batch.dyn_b_mask,
		)
	} else {
		Mask32x4::FALSE
	};
	(valid_blk, rot_a, rot_b)
}

#[inline]
fn solve_ngs_batch4_core(
	batch: &NgsBatch4,
	pos_a: &mut Vec3x4,
	q_a: &mut Quatx4,
	pos_b: &mut Vec3x4,
	q_b: &mut Quatx4,
) -> Mask32x4 {
	let max_c = batch.max_count as usize;
	if max_c == 0 {
		return Mask32x4::FALSE;
	}
	let n = batch.normal;
	let mut n_la = if batch.dyn_a_bits != 0 {
		q_a.conj_mul_vec3(n)
	} else {
		Vec3x4::ZERO
	};
	let mut n_lb = if batch.dyn_b_bits != 0 {
		q_b.conj_mul_vec3(n)
	} else {
		Vec3x4::ZERO
	};
	let mut p_base_n = (Vec3x4::select_mask(batch.dyn_a_mask, *pos_a, Vec3x4::ZERO)
		- Vec3x4::select_mask(batch.dyn_b_mask, *pos_b, Vec3x4::ZERO))
	.dot(n);

	let eps = F32x4::splat(1e-6);
	let mut c_target = [F32x4::ZERO; 4];
	let mut active_pts = [Mask32x4::FALSE; 4];
	let mut any_active = Mask32x4::FALSE;
	for i in 0..max_c {
		let c = eval_contact_c_4wide(batch, i, p_base_n, n_la, n_lb);
		let act = c.cmp_gt_mask(eps);
		c_target[i] = c;
		active_pts[i] = act;
		any_active = any_active | act;
	}
	if !any_active.any() {
		return Mask32x4::FALSE;
	}

	let mut solved = [Mask32x4::FALSE; 4];
	let mut moved = Mask32x4::FALSE;
	let mut changed = Mask32x4::FALSE;

	if max_c >= 2 {
		let pair01 = active_pts[0] & active_pts[1];
		let (valid01, rot_a, rot_b) = solve_ngs_block_pair_4wide(
			batch,
			0,
			1,
			c_target[0],
			c_target[1],
			pair01,
			pos_a,
			q_a,
			pos_b,
			q_b,
		);
		solved[0] = valid01;
		solved[1] = valid01;
		let pair_moved = valid01 & (rot_a | rot_b | any_active);
		// Wait: `solve_ngs_block_pair_4wide` moves when `dp_tot > 0`.
		// Recompute p_base_n / n_la / n_lb whenever `valid01` was active and `max_c > 2`.
		if pair_moved.any() {
			moved = moved | valid01;
			changed = changed | valid01;
			if max_c > 2 {
				p_base_n = (Vec3x4::select_mask(batch.dyn_a_mask, *pos_a, Vec3x4::ZERO)
					- Vec3x4::select_mask(batch.dyn_b_mask, *pos_b, Vec3x4::ZERO))
				.dot(n);
				if rot_a.any() {
					n_la = q_a.conj_mul_vec3(n);
				}
				if rot_b.any() {
					n_lb = q_b.conj_mul_vec3(n);
				}
			}
		}
	}

	if max_c == 4 {
		let c2 = if moved.any() {
			F32x4::select_mask(moved, eval_contact_c_4wide(batch, 2, p_base_n, n_la, n_lb), c_target[2])
		} else {
			c_target[2]
		};
		let c3 = if moved.any() {
			F32x4::select_mask(moved, eval_contact_c_4wide(batch, 3, p_base_n, n_la, n_lb), c_target[3])
		} else {
			c_target[3]
		};
		c_target[2] = c2;
		c_target[3] = c3;
		let pair23 = c2.cmp_gt_mask(eps) & c3.cmp_gt_mask(eps);
		if pair23.any() {
			let (valid23, rot_a, rot_b) =
				solve_ngs_block_pair_4wide(batch, 2, 3, c2, c3, pair23, pos_a, q_a, pos_b, q_b);
			solved[2] = solved[2] | valid23;
			solved[3] = solved[3] | valid23;
			if valid23.any() {
				moved = moved | valid23;
				changed = changed | valid23;
				p_base_n = (Vec3x4::select_mask(batch.dyn_a_mask, *pos_a, Vec3x4::ZERO)
					- Vec3x4::select_mask(batch.dyn_b_mask, *pos_b, Vec3x4::ZERO))
				.dot(n);
				if rot_a.any() {
					n_la = q_a.conj_mul_vec3(n);
				}
				if rot_b.any() {
					n_lb = q_b.conj_mul_vec3(n);
				}
			}
		}
	}

	for i in 0..max_c {
		let rem = batch.pt_valid_mask[i] & !solved[i];
		if !rem.any() {
			continue;
		}
		let c = if moved.any() {
			F32x4::select_mask(moved, eval_contact_c_4wide(batch, i, p_base_n, n_la, n_lb), c_target[i])
		} else {
			c_target[i]
		};
		let need = rem & c.cmp_gt_mask(eps);
		if !need.any() {
			continue;
		}
		let mut inv_n = batch.eff_inv_mass_n;
		let ia_ra = if batch.dyn_a_bits != 0 {
			let ra_n = q_a.mul_vec3(batch.local_a[i]).cross(n);
			let ia = batch.inv_i_a.mul_vec3x4(ra_n);
			inv_n += F32x4::select_mask(batch.dyn_a_mask, ia.dot(ra_n), F32x4::ZERO);
			ia
		} else {
			Vec3x4::ZERO
		};
		let ib_rb = if batch.dyn_b_bits != 0 {
			let rb_n = q_b.mul_vec3(batch.local_b[i]).cross(n);
			let ib = batch.inv_i_b.mul_vec3x4(rb_n);
			inv_n += F32x4::select_mask(batch.dyn_b_mask, ib.dot(rb_n), F32x4::ZERO);
			ib
		} else {
			Vec3x4::ZERO
		};
		let ok = need & inv_n.cmp_gt_mask(F32x4::splat(1e-15));
		if ok.any() {
			let dp = F32x4::select_mask(ok, c / inv_n, F32x4::ZERO);
			let rot_a = apply_ngs_pose_delta_4wide(
				pos_a,
				q_a,
				batch.inv_mass_a_n * dp,
				ia_ra * dp,
				ok & batch.dyn_a_mask,
			);
			let rot_b = apply_ngs_pose_delta_4wide(
				pos_b,
				q_b,
				-batch.inv_mass_b_n * dp,
				-(ib_rb * dp),
				ok & batch.dyn_b_mask,
			);
			moved = moved | ok;
			changed = changed | ok;
			if i + 1 < max_c {
				p_base_n = (Vec3x4::select_mask(batch.dyn_a_mask, *pos_a, Vec3x4::ZERO)
					- Vec3x4::select_mask(batch.dyn_b_mask, *pos_b, Vec3x4::ZERO))
				.dot(n);
				if rot_a.any() {
					n_la = q_a.conj_mul_vec3(n);
				}
				if rot_b.any() {
					n_lb = q_b.conj_mul_vec3(n);
				}
			}
		}
	}

	changed
}

pub(super) fn solve_ngs_batch4(batch: &NgsBatch4, poses: &mut [Pose]) -> bool {
	if batch.max_count == 0 {
		return false;
	}
	let ia = batch.idx_a;
	let ib = batch.idx_b;
	let max_idx = ia.iter().chain(ib.iter()).copied().max().unwrap_or(0) as usize;
	if unlikely(max_idx >= poses.len()) {
		return false;
	}
	let poses = &mut poses[..=max_idx];

	let mut pos_a = Vec3x4::from_vecs(ia.map(|i| poses[i as usize].position));
	let mut q_a = Quatx4::from_quats(ia.map(|i| poses[i as usize].orientation));
	let mut pos_b = Vec3x4::from_vecs(ib.map(|i| poses[i as usize].position));
	let mut q_b = Quatx4::from_quats(ib.map(|i| poses[i as usize].orientation));

	let changed = solve_ngs_batch4_core(batch, &mut pos_a, &mut q_a, &mut pos_b, &mut q_b);
	if !changed.any() {
		return false;
	}
	let ch_bits = changed.bitmask();
	let pa_out = pos_a.to_vecs();
	let qa_out = q_a.to_quats();
	let pb_out = pos_b.to_vecs();
	let qb_out = q_b.to_quats();
	for k in 0..4 {
		if (ch_bits & (1 << k)) != 0 {
			if (batch.dyn_a_bits & (1 << k)) != 0 {
				poses[ia[k] as usize] = Pose::new(pa_out[k], qa_out[k]);
			}
			if (batch.dyn_b_bits & (1 << k)) != 0 {
				poses[ib[k] as usize] = Pose::new(pb_out[k], qb_out[k]);
			}
		}
	}
	true
}

#[cfg(feature = "parallel")]
pub(super) fn solve_ngs_batch4_atomic(batch: &NgsBatch4, atomic_poses: &[AtomicSolverPose]) -> bool {
	if batch.max_count == 0 {
		return false;
	}
	let ia = batch.idx_a;
	let ib = batch.idx_b;
	let max_idx = ia.iter().chain(ib.iter()).copied().max().unwrap_or(0) as usize;
	if unlikely(max_idx >= atomic_poses.len()) {
		return false;
	}
	let atomic_poses = &atomic_poses[..=max_idx];

	let pa_in = ia.map(|i| atomic_poses[i as usize].load());
	let pb_in = ib.map(|i| atomic_poses[i as usize].load());
	let mut pos_a = Vec3x4::from_vecs(pa_in.map(|p| p.position));
	let mut q_a = Quatx4::from_quats(pa_in.map(|p| p.orientation));
	let mut pos_b = Vec3x4::from_vecs(pb_in.map(|p| p.position));
	let mut q_b = Quatx4::from_quats(pb_in.map(|p| p.orientation));

	let changed = solve_ngs_batch4_core(batch, &mut pos_a, &mut q_a, &mut pos_b, &mut q_b);
	if !changed.any() {
		return false;
	}
	let ch_bits = changed.bitmask();
	let pa_out = pos_a.to_vecs();
	let qa_out = q_a.to_quats();
	let pb_out = pos_b.to_vecs();
	let qb_out = q_b.to_quats();
	for k in 0..4 {
		if (ch_bits & (1 << k)) != 0 {
			if (batch.dyn_a_bits & (1 << k)) != 0 {
				atomic_poses[ia[k] as usize].store(Pose::new(pa_out[k], qa_out[k]));
			}
			if (batch.dyn_b_bits & (1 << k)) != 0 {
				atomic_poses[ib[k] as usize].store(Pose::new(pb_out[k], qb_out[k]));
			}
		}
	}
	true
}

#[inline]
fn eval_contact_c_8wide(
	batch: &NgsBatch8,
	i: usize,
	p_base_n: F32x8,
	n_la: Vec3x8,
	n_lb: Vec3x8,
) -> F32x8 {
	let term_a = F32x8::select_mask(batch.dyn_a_mask, batch.local_a[i].dot(n_la), batch.local_a[i].x);
	let term_b = F32x8::select_mask(batch.dyn_b_mask, batch.local_b[i].dot(n_lb), batch.local_b[i].x);
	let pen_live = -(p_base_n + term_a - term_b);
	let slop = F32x8::splat(PhysicsConstants::LINEAR_SLOP);
	let factor = F32x8::splat(PhysicsConstants::POSITION_CORRECTION_FACTOR);
	let max_c = F32x8::splat(PhysicsConstants::MAX_LINEAR_CORRECTION);
	let raw = ((pen_live - slop) * factor).max(F32x8::ZERO).min(max_c);
	F32x8::select_mask(batch.pt_valid_mask[i] & pen_live.cmp_gt_mask(slop), raw, F32x8::ZERO)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_ngs_block_pair_8wide(
	batch: &NgsBatch8,
	i0: usize,
	i1: usize,
	c0: F32x8,
	c1: F32x8,
	pair_mask: Mask32x8,
	pos_a: &mut Vec3x8,
	q_a: &mut Quatx8,
	pos_b: &mut Vec3x8,
	q_b: &mut Quatx8,
) -> (Mask32x8, Mask32x8, Mask32x8) {
	if !pair_mask.any() {
		return (Mask32x8::FALSE, Mask32x8::FALSE, Mask32x8::FALSE);
	}
	let n = batch.normal;
	let mut k00 = batch.eff_inv_mass_n;
	let mut k11 = batch.eff_inv_mass_n;
	let mut k01 = batch.eff_inv_mass_n;

	let (ia_ra0, ia_ra1) = if batch.dyn_a_bits != 0 {
		let ra0_n = q_a.mul_vec3(batch.local_a[i0]).cross(n);
		let ra1_n = q_a.mul_vec3(batch.local_a[i1]).cross(n);
		let ia0 = batch.inv_i_a.mul_vec3x8(ra0_n);
		let ia1 = batch.inv_i_a.mul_vec3x8(ra1_n);
		k00 += F32x8::select_mask(batch.dyn_a_mask, ia0.dot(ra0_n), F32x8::ZERO);
		k11 += F32x8::select_mask(batch.dyn_a_mask, ia1.dot(ra1_n), F32x8::ZERO);
		k01 += F32x8::select_mask(batch.dyn_a_mask, ia0.dot(ra1_n), F32x8::ZERO);
		(ia0, ia1)
	} else {
		(Vec3x8::ZERO, Vec3x8::ZERO)
	};

	let (ib_rb0, ib_rb1) = if batch.dyn_b_bits != 0 {
		let rb0_n = q_b.mul_vec3(batch.local_b[i0]).cross(n);
		let rb1_n = q_b.mul_vec3(batch.local_b[i1]).cross(n);
		let ib0 = batch.inv_i_b.mul_vec3x8(rb0_n);
		let ib1 = batch.inv_i_b.mul_vec3x8(rb1_n);
		k00 += F32x8::select_mask(batch.dyn_b_mask, ib0.dot(rb0_n), F32x8::ZERO);
		k11 += F32x8::select_mask(batch.dyn_b_mask, ib1.dot(rb1_n), F32x8::ZERO);
		k01 += F32x8::select_mask(batch.dyn_b_mask, ib0.dot(rb1_n), F32x8::ZERO);
		(ib0, ib1)
	} else {
		(Vec3x8::ZERO, Vec3x8::ZERO)
	};

	let det = k00 * k11 - k01 * k01;
	let valid_blk = pair_mask
		& k00.cmp_gt_mask(F32x8::splat(1e-15))
		& k11.cmp_gt_mask(F32x8::splat(1e-15))
		& det.cmp_gt_mask(F32x8::splat(1e-30))
		& (k00 * k00).cmp_lt_mask(F32x8::splat(1000.0) * det);
	if !valid_blk.any() {
		return (Mask32x8::FALSE, Mask32x8::FALSE, Mask32x8::FALSE);
	}
	let inv_det = F32x8::select_mask(valid_blk, det.recip(), F32x8::ZERO);
	let blk = Block2x2x8 {
		k00: F32x8::select_mask(valid_blk, k00, F32x8::ONE),
		k11: F32x8::select_mask(valid_blk, k11, F32x8::ONE),
		k01: F32x8::select_mask(valid_blk, k01, F32x8::ZERO),
		m00: k11 * inv_det,
		m11: k00 * inv_det,
		m01: -k01 * inv_det,
		mask: valid_blk,
	};
	let (dp0, dp1) = blk.solve_lcp_8wide(-c0, -c1);
	let dp_tot = dp0 + dp1;
	let moved_mask = valid_blk & dp_tot.cmp_gt_mask(F32x8::ZERO);
	let rot_a = if moved_mask.any() {
		apply_ngs_pose_delta_8wide(
			pos_a,
			q_a,
			batch.inv_mass_a_n * dp_tot,
			ia_ra0 * dp0 + ia_ra1 * dp1,
			moved_mask & batch.dyn_a_mask,
		)
	} else {
		Mask32x8::FALSE
	};
	let rot_b = if moved_mask.any() {
		apply_ngs_pose_delta_8wide(
			pos_b,
			q_b,
			-batch.inv_mass_b_n * dp_tot,
			-(ib_rb0 * dp0 + ib_rb1 * dp1),
			moved_mask & batch.dyn_b_mask,
		)
	} else {
		Mask32x8::FALSE
	};
	(valid_blk, rot_a, rot_b)
}

#[inline]
fn solve_ngs_batch8_core(
	batch: &NgsBatch8,
	pos_a: &mut Vec3x8,
	q_a: &mut Quatx8,
	pos_b: &mut Vec3x8,
	q_b: &mut Quatx8,
) -> Mask32x8 {
	let max_c = batch.max_count as usize;
	if max_c == 0 {
		return Mask32x8::FALSE;
	}
	let n = batch.normal;
	let mut n_la = if batch.dyn_a_bits != 0 {
		q_a.conj_mul_vec3(n)
	} else {
		Vec3x8::ZERO
	};
	let mut n_lb = if batch.dyn_b_bits != 0 {
		q_b.conj_mul_vec3(n)
	} else {
		Vec3x8::ZERO
	};
	let mut p_base_n = (Vec3x8::select_mask(batch.dyn_a_mask, *pos_a, Vec3x8::ZERO)
		- Vec3x8::select_mask(batch.dyn_b_mask, *pos_b, Vec3x8::ZERO))
	.dot(n);

	let eps = F32x8::splat(1e-6);
	let mut c_target = [F32x8::ZERO; 4];
	let mut active_pts = [Mask32x8::FALSE; 4];
	let mut any_active = Mask32x8::FALSE;
	for i in 0..max_c {
		let c = eval_contact_c_8wide(batch, i, p_base_n, n_la, n_lb);
		let act = c.cmp_gt_mask(eps);
		c_target[i] = c;
		active_pts[i] = act;
		any_active = any_active | act;
	}
	if !any_active.any() {
		return Mask32x8::FALSE;
	}

	let mut solved = [Mask32x8::FALSE; 4];
	let mut moved = Mask32x8::FALSE;
	let mut changed = Mask32x8::FALSE;

	if max_c >= 2 {
		let pair01 = active_pts[0] & active_pts[1];
		let (valid01, rot_a, rot_b) = solve_ngs_block_pair_8wide(
			batch,
			0,
			1,
			c_target[0],
			c_target[1],
			pair01,
			pos_a,
			q_a,
			pos_b,
			q_b,
		);
		solved[0] = valid01;
		solved[1] = valid01;
		if valid01.any() {
			moved = moved | valid01;
			changed = changed | valid01;
			if max_c > 2 {
				p_base_n = (Vec3x8::select_mask(batch.dyn_a_mask, *pos_a, Vec3x8::ZERO)
					- Vec3x8::select_mask(batch.dyn_b_mask, *pos_b, Vec3x8::ZERO))
				.dot(n);
				if rot_a.any() {
					n_la = q_a.conj_mul_vec3(n);
				}
				if rot_b.any() {
					n_lb = q_b.conj_mul_vec3(n);
				}
			}
		}
	}

	if max_c == 4 {
		let c2 = if moved.any() {
			F32x8::select_mask(moved, eval_contact_c_8wide(batch, 2, p_base_n, n_la, n_lb), c_target[2])
		} else {
			c_target[2]
		};
		let c3 = if moved.any() {
			F32x8::select_mask(moved, eval_contact_c_8wide(batch, 3, p_base_n, n_la, n_lb), c_target[3])
		} else {
			c_target[3]
		};
		c_target[2] = c2;
		c_target[3] = c3;
		let pair23 = c2.cmp_gt_mask(eps) & c3.cmp_gt_mask(eps);
		if pair23.any() {
			let (valid23, rot_a, rot_b) =
				solve_ngs_block_pair_8wide(batch, 2, 3, c2, c3, pair23, pos_a, q_a, pos_b, q_b);
			solved[2] = solved[2] | valid23;
			solved[3] = solved[3] | valid23;
			if valid23.any() {
				moved = moved | valid23;
				changed = changed | valid23;
				p_base_n = (Vec3x8::select_mask(batch.dyn_a_mask, *pos_a, Vec3x8::ZERO)
					- Vec3x8::select_mask(batch.dyn_b_mask, *pos_b, Vec3x8::ZERO))
				.dot(n);
				if rot_a.any() {
					n_la = q_a.conj_mul_vec3(n);
				}
				if rot_b.any() {
					n_lb = q_b.conj_mul_vec3(n);
				}
			}
		}
	}

	for i in 0..max_c {
		let rem = batch.pt_valid_mask[i] & !solved[i];
		if !rem.any() {
			continue;
		}
		let c = if moved.any() {
			F32x8::select_mask(moved, eval_contact_c_8wide(batch, i, p_base_n, n_la, n_lb), c_target[i])
		} else {
			c_target[i]
		};
		let need = rem & c.cmp_gt_mask(eps);
		if !need.any() {
			continue;
		}
		let mut inv_n = batch.eff_inv_mass_n;
		let ia_ra = if batch.dyn_a_bits != 0 {
			let ra_n = q_a.mul_vec3(batch.local_a[i]).cross(n);
			let ia = batch.inv_i_a.mul_vec3x8(ra_n);
			inv_n += F32x8::select_mask(batch.dyn_a_mask, ia.dot(ra_n), F32x8::ZERO);
			ia
		} else {
			Vec3x8::ZERO
		};
		let ib_rb = if batch.dyn_b_bits != 0 {
			let rb_n = q_b.mul_vec3(batch.local_b[i]).cross(n);
			let ib = batch.inv_i_b.mul_vec3x8(rb_n);
			inv_n += F32x8::select_mask(batch.dyn_b_mask, ib.dot(rb_n), F32x8::ZERO);
			ib
		} else {
			Vec3x8::ZERO
		};
		let ok = need & inv_n.cmp_gt_mask(F32x8::splat(1e-15));
		if ok.any() {
			let dp = F32x8::select_mask(ok, c / inv_n, F32x8::ZERO);
			let rot_a = apply_ngs_pose_delta_8wide(
				pos_a,
				q_a,
				batch.inv_mass_a_n * dp,
				ia_ra * dp,
				ok & batch.dyn_a_mask,
			);
			let rot_b = apply_ngs_pose_delta_8wide(
				pos_b,
				q_b,
				-batch.inv_mass_b_n * dp,
				-(ib_rb * dp),
				ok & batch.dyn_b_mask,
			);
			moved = moved | ok;
			changed = changed | ok;
			if i + 1 < max_c {
				p_base_n = (Vec3x8::select_mask(batch.dyn_a_mask, *pos_a, Vec3x8::ZERO)
					- Vec3x8::select_mask(batch.dyn_b_mask, *pos_b, Vec3x8::ZERO))
				.dot(n);
				if rot_a.any() {
					n_la = q_a.conj_mul_vec3(n);
				}
				if rot_b.any() {
					n_lb = q_b.conj_mul_vec3(n);
				}
			}
		}
	}

	changed
}

pub(super) fn solve_ngs_batch8(batch: &NgsBatch8, poses: &mut [Pose]) -> bool {
	if batch.max_count == 0 {
		return false;
	}
	let ia = batch.idx_a;
	let ib = batch.idx_b;
	let max_idx = ia.iter().chain(ib.iter()).copied().max().unwrap_or(0) as usize;
	if unlikely(max_idx >= poses.len()) {
		return false;
	}
	let poses = &mut poses[..=max_idx];

	let mut pos_a = Vec3x8::from_vecs(ia.map(|i| poses[i as usize].position));
	let mut q_a = Quatx8::from_quats(ia.map(|i| poses[i as usize].orientation));
	let mut pos_b = Vec3x8::from_vecs(ib.map(|i| poses[i as usize].position));
	let mut q_b = Quatx8::from_quats(ib.map(|i| poses[i as usize].orientation));

	let changed = solve_ngs_batch8_core(batch, &mut pos_a, &mut q_a, &mut pos_b, &mut q_b);
	if !changed.any() {
		return false;
	}
	let ch_bits = changed.bitmask();
	let pa_out = pos_a.to_vecs();
	let qa_out = q_a.to_quats();
	let pb_out = pos_b.to_vecs();
	let qb_out = q_b.to_quats();
	for k in 0..8 {
		if (ch_bits & (1 << k)) != 0 {
			if (batch.dyn_a_bits & (1 << k)) != 0 {
				poses[ia[k] as usize] = Pose::new(pa_out[k], qa_out[k]);
			}
			if (batch.dyn_b_bits & (1 << k)) != 0 {
				poses[ib[k] as usize] = Pose::new(pb_out[k], qb_out[k]);
			}
		}
	}
	true
}

#[cfg(feature = "parallel")]
pub(super) fn solve_ngs_batch8_atomic(batch: &NgsBatch8, atomic_poses: &[AtomicSolverPose]) -> bool {
	if batch.max_count == 0 {
		return false;
	}
	let ia = batch.idx_a;
	let ib = batch.idx_b;
	let max_idx = ia.iter().chain(ib.iter()).copied().max().unwrap_or(0) as usize;
	if unlikely(max_idx >= atomic_poses.len()) {
		return false;
	}
	let atomic_poses = &atomic_poses[..=max_idx];

	let pa_in = ia.map(|i| atomic_poses[i as usize].load());
	let pb_in = ib.map(|i| atomic_poses[i as usize].load());
	let mut pos_a = Vec3x8::from_vecs(pa_in.map(|p| p.position));
	let mut q_a = Quatx8::from_quats(pa_in.map(|p| p.orientation));
	let mut pos_b = Vec3x8::from_vecs(pb_in.map(|p| p.position));
	let mut q_b = Quatx8::from_quats(pb_in.map(|p| p.orientation));

	let changed = solve_ngs_batch8_core(batch, &mut pos_a, &mut q_a, &mut pos_b, &mut q_b);
	if !changed.any() {
		return false;
	}
	let ch_bits = changed.bitmask();
	let pa_out = pos_a.to_vecs();
	let qa_out = q_a.to_quats();
	let pb_out = pos_b.to_vecs();
	let qb_out = q_b.to_quats();
	for k in 0..8 {
		if (ch_bits & (1 << k)) != 0 {
			if (batch.dyn_a_bits & (1 << k)) != 0 {
				atomic_poses[ia[k] as usize].store(Pose::new(pa_out[k], qa_out[k]));
			}
			if (batch.dyn_b_bits & (1 << k)) != 0 {
				atomic_poses[ib[k] as usize].store(Pose::new(pb_out[k], qb_out[k]));
			}
		}
	}
	true
}

#[cfg(test)]
mod tests {
	use super::*;
	use baryon_collision::ContactPoint;
	use baryon_core::{BodyHandle, BodyState, BodyType, MassProps, Material, Motion};

	fn make_solver_body(pos: Vec3, vel: Vec3, is_dynamic: bool) -> (SolverBody, SolverVel) {
		let (mh, _) = MassProps::default().to_hot_cold();
		let mut state = BodyState {
			body_type: if is_dynamic {
				BodyType::Dynamic
			} else {
				BodyType::Static
			},
			..BodyState::default()
		};
		state.set_sleeping(false);
		let (mot_h, _) = Motion {
			linear_velocity: vel,
			..Motion::default()
		}
		.to_hot_cold();
		let material = Material {
			friction: 0.5,
			restitution: 0.0,
			rolling_friction: 0.0,
		};
		(
			SolverBody::from_hot(BodyHandle::default(), &Pose::from_position(pos), &mh, &material, &state),
			SolverVel::from_motion_hot(&mot_h),
		)
	}

	#[test]
	fn prestep_contact_speculative_zeros_warm_start_and_computes_tangent_fallback() {
		let (ba, va) = make_solver_body(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, -5.0, 0.0), true);
		let (bb, vb) = make_solver_body(Vec3::ZERO, Vec3::ZERO, false);

		let mut m = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
		m.normal = Vec3::Y;
		m.penetration = -0.02;
		m.tangent1 = Vec3::ZERO;
		m.tangent2 = Vec3::ZERO;
		m.set_friction_override(Some(0.8));
		m.set_restitution_override(Some(0.25));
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

		let pm = prestep_contact(&m, 0, 0, 1, &ba, &bb, &va, &vb, 60.0);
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
		let (bodies, mut vels): (Vec<_>, Vec<_>) = [
			make_solver_body(Vec3::new(0.0, 0.98, 0.0), Vec3::new(4.0, -6.0, 0.0), true),
			make_solver_body(Vec3::ZERO, Vec3::ZERO, false),
		]
		.into_iter()
		.unzip();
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

		let mut pm = prestep_contact(&m, 0, 0, 1, &bodies[0], &bodies[1], &vels[0], &vels[1], 60.0);
		for _ in 0..8 {
			solve_contact_velocity(&mut pm, &bodies, &mut vels, true);
		}
		assert!(vels[0].linear.y >= -1e-3, "downward velocity must be arrested");
		assert!(vels[0].linear.x < 4.0, "friction must decelerate sliding velocity");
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
	fn solve_contact_velocity_4wide_and_8wide_are_bit_identical_to_scalar() {
		let (mut scalar_bodies, mut scalar_vels): (Vec<_>, Vec<_>) = [
			make_solver_body(Vec3::new(0.0, 0.98, 0.0), Vec3::new(3.5, -5.0, -1.2), true),
			make_solver_body(Vec3::ZERO, Vec3::ZERO, false),
			make_solver_body(Vec3::new(5.0, 1.0, 0.0), Vec3::new(-2.0, -3.0, 4.0), true),
			make_solver_body(Vec3::new(5.0, 0.0, 0.0), Vec3::new(1.0, 2.0, -0.5), true),
			make_solver_body(Vec3::new(10.0, 1.0, 0.0), Vec3::new(0.5, -4.0, 0.2), true),
			make_solver_body(Vec3::new(10.0, 0.0, 0.0), Vec3::ZERO, false),
			make_solver_body(Vec3::new(15.0, 1.0, 0.0), Vec3::new(-1.0, -2.5, 1.5), true),
			make_solver_body(Vec3::new(15.0, 0.0, 0.0), Vec3::new(0.2, 0.1, -0.3), true),
			make_solver_body(Vec3::new(20.0, 0.98, 0.0), Vec3::new(1.5, -3.0, 0.7), true),
			make_solver_body(Vec3::new(20.0, 0.0, 0.0), Vec3::ZERO, false),
			make_solver_body(Vec3::new(25.0, 1.0, 0.0), Vec3::new(-1.0, -1.0, 2.0), true),
			make_solver_body(Vec3::new(25.0, 0.0, 0.0), Vec3::new(0.3, 0.4, -0.2), true),
			make_solver_body(Vec3::new(30.0, 1.0, 0.0), Vec3::new(2.5, -6.0, -0.5), true),
			make_solver_body(Vec3::new(30.0, 0.0, 0.0), Vec3::ZERO, false),
			make_solver_body(Vec3::new(35.0, 1.0, 0.0), Vec3::new(-0.5, -2.0, 0.5), true),
			make_solver_body(Vec3::new(35.0, 0.0, 0.0), Vec3::new(0.1, 0.2, -0.1), true),
		]
		.into_iter()
		.unzip();
		scalar_bodies[6].rolling_friction = 0.05;
		scalar_bodies[7].rolling_friction = 0.05;
		scalar_vels[6].angular = Vec3::new(2.0, -3.0, 1.0);
		let wide4_bodies = scalar_bodies.clone();
		let mut wide4_vels = scalar_vels.clone();
		let wide8_bodies = scalar_bodies.clone();
		let mut wide8_vels = scalar_vels.clone();

		let make_manifold = |count: usize, pen: f32, rolling: Option<f32>| {
			let mut m = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
			m.normal = Vec3::new(0.1, 0.99, -0.05).normalize();
			m.penetration = pen;
			m.compute_tangents();
			m.set_rolling_friction_override(rolling);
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
			make_manifold(1, 0.02, None),
			make_manifold(2, 0.01, None),
			make_manifold(3, -0.02, None),
			make_manifold(4, 0.04, None),
		];
		let pairs = [(0usize, 1usize), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15)];
		let mut scalar_pms: [PrecomputedManifold; 8] = core::array::from_fn(|k| {
			let (ia, ib) = pairs[k];
			prestep_contact(
				&manifolds[k],
				k,
				ia,
				ib,
				&scalar_bodies[ia],
				&scalar_bodies[ib],
				&scalar_vels[ia],
				&scalar_vels[ib],
				60.0,
			)
		});
		let wide_pms = scalar_pms.clone();

		for (bodies, vels, pms) in [
			(&scalar_bodies, &mut scalar_vels, &scalar_pms),
			(&wide4_bodies, &mut wide4_vels, &wide_pms),
			(&wide8_bodies, &mut wide8_vels, &wide_pms),
		] {
			for pm in pms {
				if pm.idx_a != pm.idx_b {
					let (ba, bb) = (&bodies[pm.idx_a], &bodies[pm.idx_b]);
					let mut va = vels[pm.idx_a].linear;
					let mut wa = vels[pm.idx_a].angular;
					let mut vb = vels[pm.idx_b].linear;
					let mut wb = vels[pm.idx_b].angular;
					warm_start_contact_core(pm, ba, bb, &mut va, &mut wa, &mut vb, &mut wb);
					if ba.is_dynamic {
						vels[pm.idx_a].linear = va;
						vels[pm.idx_a].angular = wa;
					}
					if bb.is_dynamic {
						vels[pm.idx_b].linear = vb;
						vels[pm.idx_b].angular = wb;
					}
				}
			}
		}

		let mut pool4 = ContactBatch4Pool::default();
		pool4.push([&wide_pms[0], &wide_pms[1], &wide_pms[2], &wide_pms[3]], &wide4_bodies);
		pool4.push([&wide_pms[4], &wide_pms[5], &wide_pms[6], &wide_pms[7]], &wide4_bodies);

		let mut pool8 = ContactBatch8Pool::default();
		pool8.push(
			[
				&wide_pms[0],
				&wide_pms[1],
				&wide_pms[2],
				&wide_pms[3],
				&wide_pms[4],
				&wide_pms[5],
				&wide_pms[6],
				&wide_pms[7],
			],
			&wide8_bodies,
		);

		for iter in 0..8 {
			let use_bias = iter < 6;
			for pm in &mut scalar_pms {
				solve_contact_velocity(pm, &scalar_bodies, &mut scalar_vels, use_bias);
			}
			for b in &mut pool4.batches {
				solve_contact_velocity_4wide(b, &mut pool4.points, &pool4.blocks, &mut wide4_vels, use_bias);
			}
			for b in &mut pool8.batches {
				solve_contact_velocity_8wide(b, &mut pool8.points, &pool8.blocks, &mut wide8_vels, use_bias);
			}
		}

		for ((sv, w4), w8) in scalar_vels.iter().zip(wide4_vels.iter()).zip(wide8_vels.iter()) {
			assert_eq!(sv.linear.x.to_bits(), w4.linear.x.to_bits());
			assert_eq!(sv.linear.y.to_bits(), w4.linear.y.to_bits());
			assert_eq!(sv.linear.z.to_bits(), w4.linear.z.to_bits());
			assert_eq!(sv.angular.x.to_bits(), w4.angular.x.to_bits());
			assert_eq!(sv.angular.y.to_bits(), w4.angular.y.to_bits());
			assert_eq!(sv.angular.z.to_bits(), w4.angular.z.to_bits());

			assert_eq!(sv.linear.x.to_bits(), w8.linear.x.to_bits());
			assert_eq!(sv.linear.y.to_bits(), w8.linear.y.to_bits());
			assert_eq!(sv.linear.z.to_bits(), w8.linear.z.to_bits());
			assert_eq!(sv.angular.x.to_bits(), w8.angular.x.to_bits());
			assert_eq!(sv.angular.y.to_bits(), w8.angular.y.to_bits());
			assert_eq!(sv.angular.z.to_bits(), w8.angular.z.to_bits());
		}
	}
}
