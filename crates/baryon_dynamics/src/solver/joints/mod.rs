// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

mod angular;
mod linear;
mod simd;

pub(crate) use simd::ConeTwistBatch4Pool;

use super::types::{Block2x2, SolverBody, SolverVel, apply_dir_impulse, pair_mut};
use crate::events::JointBreakEvent;
use crate::joint::{Joint, JointKind};
use baryon_core::{BodyHandle, JointHandle, LockAxis, MassPropsCold};
use baryon_math::{Mat3, Pose, Quat, SymMat3, Vec3, solve_sym3, try_inverse_mat3, try_normalize_vec3};
use baryon_math::hint::likely;

#[cfg(feature = "parallel")]
use super::types::{AtomicSolverVel, NgsPair};

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PrecomputedSym3 {
	inv_k: Mat3,
	fallback_k: Mat3,
	has_inv: bool,
}

impl PrecomputedSym3 {
	#[inline]
	pub(super) fn new(k: Mat3) -> Self {
		if k.is_finite()
			&& let Some(inv) = try_inverse_mat3(k)
		{
			Self {
				inv_k: inv,
				fallback_k: k,
				has_inv: true,
			}
		} else {
			Self {
				inv_k: Mat3::ZERO,
				fallback_k: k,
				has_inv: false,
			}
		}
	}

	#[inline]
	pub(super) const fn inv_k_mat(&self) -> Mat3 {
		self.inv_k
	}

	#[inline]
	pub(super) fn solve(&self, rhs: Vec3) -> Vec3 {
		if !rhs.is_finite() {
			return Vec3::ZERO;
		}
		if likely(self.has_inv) {
			let res = self.inv_k.mul_vec3(rhs);
			if likely(res.is_finite()) {
				return res;
			}
		}
		solve_sym3(self.fallback_k, rhs)
	}
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) enum PrecomputedJointKind {
	#[default]
	None,
	Distance {
		u: Vec3,
		inv_sum: f32,
		bias: f32,
		damp_scale: f32,
	},
	BallSocket {
		k_lin: PrecomputedSym3,
	},
	Fixed {
		k_lin: PrecomputedSym3,
		k_ang: PrecomputedSym3,
	},
	Spring {
		u: Vec3,
		eff_mass: f32,
		bias: f32,
	},
	Rope {
		u: Vec3,
		inv_sum: f32,
		eff_mass: f32,
		bias: f32,
	},
	Revolute {
		k_lin: PrecomputedSym3,
		axis_w: Vec3,
		u1: Vec3,
		u2: Vec3,
		block2: Block2x2,
		inv_ang_axis: f32,
		angle: f32,
		is_locked: bool,
	},
	Prismatic {
		r_a_eff: Vec3,
		u: Vec3,
		v: Vec3,
		w: Vec3,
		block2: Block2x2,
		k_ang: PrecomputedSym3,
		inv_mass_u: f32,
		s: f32,
		is_locked: bool,
	},
	ConeTwist {
		k_lin: PrecomputedSym3,
		swing_axis: Option<Vec3>,
		inv_ang_swing: f32,
		u_avg: Option<Vec3>,
		twist_angle: f32,
		inv_ang_twist: f32,
		twist_valid: bool,
		twist_is_locked: bool,
	},
}


/// Cached per-step joint geometry and inverted effective mass matrices built once before iteration loops.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PrecomputedJoint {
	pub(super) r_a: Vec3,
	pub(super) r_b: Vec3,
	pub(super) kind: PrecomputedJointKind,
}

pub(super) struct JointVelCtx<'a> {
	pub(super) pose_a: Pose,
	pub(super) va: &'a mut Vec3,
	pub(super) wa: &'a mut Vec3,
	pub(super) inv_mass_a: Vec3,
	pub(super) inv_i_a: SymMat3,
	pub(super) dyn_a: bool,
	pub(super) pose_b: Pose,
	pub(super) vb: &'a mut Vec3,
	pub(super) wb: &'a mut Vec3,
	pub(super) inv_mass_b: Vec3,
	pub(super) inv_i_b: SymMat3,
	pub(super) dyn_b: bool,
}

pub(super) struct JointNgsCtx<'a> {
	pub(super) pose_a: &'a mut Pose,
	pub(super) inv_i_a: &'a mut SymMat3,
	pub(super) inv_mass_a: Vec3,
	pub(super) mc_a: &'a MassPropsCold,
	pub(super) locked_a: LockAxis,
	pub(super) dyn_a: bool,
	pub(super) pose_b: &'a mut Pose,
	pub(super) inv_i_b: &'a mut SymMat3,
	pub(super) inv_mass_b: Vec3,
	pub(super) mc_b: &'a MassPropsCold,
	pub(super) locked_b: LockAxis,
	pub(super) dyn_b: bool,
}

pub(crate) fn build_point_effective_mass_k(
	inv_mass_a: Vec3,
	inv_ia: SymMat3,
	r_a: Vec3,
	inv_mass_b: Vec3,
	inv_ib: SymMat3,
	r_b: Vec3,
) -> Mat3 {
	let mut cols = [Vec3::ZERO; 3];
	let basis = [Vec3::X, Vec3::Y, Vec3::Z];
	for (col_idx, &e) in basis.iter().enumerate() {
		let lin_a = apply_dir_impulse(e, inv_mass_a);
		let lin_b = apply_dir_impulse(e, inv_mass_b);
		let ang_a = -r_a.cross(inv_ia * r_a.cross(e));
		let ang_b = -r_b.cross(inv_ib * r_b.cross(e));
		cols[col_idx] = lin_a + lin_b + ang_a + ang_b;
	}
	Mat3::from_cols(cols[0], cols[1], cols[2])
}

#[inline]
pub(super) fn ortho_basis(axis: Vec3) -> (Vec3, Vec3) {
	let raw_u1 = if axis.x.abs() >= 0.57735 {
		Vec3::new(axis.y, -axis.x, 0.0)
	} else {
		Vec3::new(0.0, axis.z, -axis.y)
	};
	let u1 = try_normalize_vec3(raw_u1).unwrap_or(Vec3::Y);
	let u2 = axis.cross(u1);
	(u1, u2)
}

#[inline]
pub(super) fn quat_rot_error_b_to_target(q_a: Quat, rel_init: Quat, q_b: Quat) -> Vec3 {
	let target_b = q_a * rel_init;
	let mut q_err = target_b * q_b.conjugate();
	if q_err.w < 0.0 {
		q_err = -q_err;
	}
	Vec3::new(q_err.x, q_err.y, q_err.z) * 2.0
}

pub(super) fn precompute_joint(joint: &Joint, ba: &SolverBody, bb: &SolverBody, dt: f32) -> PrecomputedJoint {
	if !joint.common.is_enabled || joint.common.is_broken || dt <= 0.0 {
		return PrecomputedJoint::default();
	}
	let r_a = ba.pose.orientation * joint.common.local_anchor_a;
	let r_b = bb.pose.orientation * joint.common.local_anchor_b;
	let kind = match &joint.kind {
		JointKind::Distance { .. }
		| JointKind::BallSocket { .. }
		| JointKind::Fixed { .. }
		| JointKind::Spring { .. }
		| JointKind::Rope { .. } => linear::precompute_linear(joint, ba, bb, r_a, r_b, dt),
		JointKind::Revolute { .. } | JointKind::Prismatic { .. } | JointKind::ConeTwist { .. } => {
			angular::precompute_angular(joint, ba, bb, r_a, r_b)
		}
	};
	PrecomputedJoint { r_a, r_b, kind }
}

fn prepare_and_warm_start_core(joint: &mut Joint, mut ctx: JointVelCtx<'_>, dt: f32) {
	joint.common.applied_impulse_linear = 0.0;
	joint.common.applied_impulse_angular = 0.0;
	let anchor_a = joint.common.local_anchor_a;
	let anchor_b = joint.common.local_anchor_b;
	match &joint.kind {
		JointKind::Distance { .. }
		| JointKind::BallSocket { .. }
		| JointKind::Fixed { .. }
		| JointKind::Spring { .. }
		| JointKind::Rope { .. } => {
			linear::warm_start_linear(&mut joint.kind, anchor_a, anchor_b, &mut ctx, dt);
		}
		JointKind::Revolute { .. } | JointKind::Prismatic { .. } | JointKind::ConeTwist { .. } => {
			angular::warm_start_angular(&mut joint.kind, anchor_a, anchor_b, &mut ctx);
		}
	}
}

pub(crate) fn prepare_and_warm_start_joint(
	joint: &mut Joint,
	bodies: &[SolverBody],
	vels: &mut [SolverVel],
	ia: usize,
	ib: usize,
	dt: f32,
) {
	let Some((va, vb)) = pair_mut(vels, ia, ib) else {
		return;
	};
	let ba = &bodies[ia];
	let bb = &bodies[ib];
	let ctx = JointVelCtx {
		pose_a: ba.pose,
		va: &mut va.linear,
		wa: &mut va.angular,
		inv_mass_a: ba.inv_mass_vec,
		inv_i_a: ba.inv_inertia,
		dyn_a: ba.is_dynamic,
		pose_b: bb.pose,
		vb: &mut vb.linear,
		wb: &mut vb.angular,
		inv_mass_b: bb.inv_mass_vec,
		inv_i_b: bb.inv_inertia,
		dyn_b: bb.is_dynamic,
	};
	prepare_and_warm_start_core(joint, ctx, dt);
}

#[cfg(feature = "parallel")]
#[inline]
pub(crate) fn prepare_and_warm_start_joint_atomic(
	joint: &mut Joint,
	ia: usize,
	ib: usize,
	bodies: &[SolverBody],
	atomic_vels: &[AtomicSolverVel],
	dt: f32,
) {
	if ia == ib {
		return;
	}
	let ba = &bodies[ia];
	let bb = &bodies[ib];
	let (mut va, mut wa) = atomic_vels[ia].load();
	let (mut vb, mut wb) = atomic_vels[ib].load();
	let ctx = JointVelCtx {
		pose_a: ba.pose,
		va: &mut va,
		wa: &mut wa,
		inv_mass_a: ba.inv_mass_vec,
		inv_i_a: ba.inv_inertia,
		dyn_a: ba.is_dynamic,
		pose_b: bb.pose,
		vb: &mut vb,
		wb: &mut wb,
		inv_mass_b: bb.inv_mass_vec,
		inv_i_b: bb.inv_inertia,
		dyn_b: bb.is_dynamic,
	};
	prepare_and_warm_start_core(joint, ctx, dt);
	if ba.is_dynamic {
		atomic_vels[ia].store(va, wa);
	}
	if bb.is_dynamic {
		atomic_vels[ib].store(vb, wb);
	}
}

fn solve_joint_velocity_core(joint: &mut Joint, pre: &PrecomputedJoint, mut ctx: JointVelCtx<'_>, dt: f32) {
	if dt <= 0.0 {
		return;
	}
	match &joint.kind {
		JointKind::Distance { .. }
		| JointKind::BallSocket { .. }
		| JointKind::Fixed { .. }
		| JointKind::Spring { .. }
		| JointKind::Rope { .. } => {
			linear::solve_velocity_linear(&mut joint.kind, pre, &mut ctx);
		}
		JointKind::Revolute { .. } | JointKind::Prismatic { .. } | JointKind::ConeTwist { .. } => {
			angular::solve_velocity_angular(&mut joint.kind, pre, &mut ctx, dt);
		}
	}
}

pub(crate) fn solve_joint_velocity(
	joint: &mut Joint,
	pre: &PrecomputedJoint,
	bodies: &[SolverBody],
	vels: &mut [SolverVel],
	ia: usize,
	ib: usize,
	dt: f32,
) {
	let Some((va, vb)) = pair_mut(vels, ia, ib) else {
		return;
	};
	let ba = &bodies[ia];
	let bb = &bodies[ib];
	let ctx = JointVelCtx {
		pose_a: ba.pose,
		va: &mut va.linear,
		wa: &mut va.angular,
		inv_mass_a: ba.inv_mass_vec,
		inv_i_a: ba.inv_inertia,
		dyn_a: ba.is_dynamic,
		pose_b: bb.pose,
		vb: &mut vb.linear,
		wb: &mut vb.angular,
		inv_mass_b: bb.inv_mass_vec,
		inv_i_b: bb.inv_inertia,
		dyn_b: bb.is_dynamic,
	};
	solve_joint_velocity_core(joint, pre, ctx, dt);
}

#[cfg(feature = "parallel")]
#[inline]
pub(crate) fn solve_joint_velocity_atomic(
	joint: &mut Joint,
	pre: &PrecomputedJoint,
	ia: usize,
	ib: usize,
	bodies: &[SolverBody],
	atomic_vels: &[AtomicSolverVel],
	dt: f32,
) {
	if ia == ib {
		return;
	}
	let ba = &bodies[ia];
	let bb = &bodies[ib];
	let (mut va, mut wa) = atomic_vels[ia].load();
	let (mut vb, mut wb) = atomic_vels[ib].load();
	let ctx = JointVelCtx {
		pose_a: ba.pose,
		va: &mut va,
		wa: &mut wa,
		inv_mass_a: ba.inv_mass_vec,
		inv_i_a: ba.inv_inertia,
		dyn_a: ba.is_dynamic,
		pose_b: bb.pose,
		vb: &mut vb,
		wb: &mut wb,
		inv_mass_b: bb.inv_mass_vec,
		inv_i_b: bb.inv_inertia,
		dyn_b: bb.is_dynamic,
	};
	solve_joint_velocity_core(joint, pre, ctx, dt);
	if ba.is_dynamic {
		atomic_vels[ia].store(va, wa);
	}
	if bb.is_dynamic {
		atomic_vels[ib].store(vb, wb);
	}
}

fn solve_joint_position_ngs_core(joint: &Joint, mut ctx: JointNgsCtx<'_>) {
	let anchor_a = joint.common.local_anchor_a;
	let anchor_b = joint.common.local_anchor_b;
	match &joint.kind {
		JointKind::Distance { .. }
		| JointKind::BallSocket { .. }
		| JointKind::Fixed { .. }
		| JointKind::Spring { .. }
		| JointKind::Rope { .. } => {
			linear::solve_position_ngs_linear(&joint.kind, anchor_a, anchor_b, &mut ctx);
		}
		JointKind::Revolute { .. } | JointKind::Prismatic { .. } | JointKind::ConeTwist { .. } => {
			angular::solve_position_ngs_angular(&joint.kind, anchor_a, anchor_b, &mut ctx);
		}
	}
}

pub(crate) fn solve_joint_position_ngs(
	joint: &Joint,
	bodies: &mut [SolverBody],
	body_sources: &[(BodyHandle, usize)],
	masses_cold: &[MassPropsCold],
	ia: usize,
	ib: usize,
) {
	let Some((ba, bb)) = pair_mut(bodies, ia, ib) else {
		return;
	};
	let ctx = JointNgsCtx {
		pose_a: &mut ba.pose,
		inv_i_a: &mut ba.inv_inertia,
		inv_mass_a: ba.inv_mass_vec,
		mc_a: &masses_cold[body_sources[ia].1],
		locked_a: ba.locked_axes,
		dyn_a: ba.is_dynamic,
		pose_b: &mut bb.pose,
		inv_i_b: &mut bb.inv_inertia,
		inv_mass_b: bb.inv_mass_vec,
		mc_b: &masses_cold[body_sources[ib].1],
		locked_b: bb.locked_axes,
		dyn_b: bb.is_dynamic,
	};
	solve_joint_position_ngs_core(joint, ctx);
}

#[cfg(feature = "parallel")]
#[inline]
pub(crate) fn solve_joint_position_ngs_split(
	joint: &Joint,
	ia: usize,
	ib: usize,
	bodies: &[SolverBody],
	mc_a: &MassPropsCold,
	mc_b: &MassPropsCold,
	np: &mut NgsPair,
) {
	if ia == ib {
		return;
	}
	let ba = &bodies[ia];
	let bb = &bodies[ib];
	let ctx = JointNgsCtx {
		pose_a: &mut np.pose_a,
		inv_i_a: &mut np.inv_i_a,
		inv_mass_a: ba.inv_mass_vec,
		mc_a,
		locked_a: ba.locked_axes,
		dyn_a: ba.is_dynamic,
		pose_b: &mut np.pose_b,
		inv_i_b: &mut np.inv_i_b,
		inv_mass_b: bb.inv_mass_vec,
		mc_b,
		locked_b: bb.locked_axes,
		dyn_b: bb.is_dynamic,
	};
	solve_joint_position_ngs_core(joint, ctx);
}

pub(crate) fn evaluate_joint_reactions_and_breakage(
	joints: &mut [(JointHandle, Joint)],
	joint_indices: &[(usize, usize)],
	bodies: &[SolverBody],
	delta_time: f32,
	broken_events: &mut Vec<JointBreakEvent>,
) {
	for (j_idx, (jh, joint)) in joints.iter_mut().enumerate() {
		if !joint.common.is_enabled || joint.common.is_broken {
			continue;
		}
		let (ia, _) = joint_indices[j_idx];
		let body_a_orient = bodies[ia].pose.orientation;
		match &joint.kind {
			JointKind::Distance {
				accumulated_impulse, ..
			}
			| JointKind::Spring {
				accumulated_impulse, ..
			}
			| JointKind::Rope {
				accumulated_impulse, ..
			} => {
				joint.common.applied_impulse_linear = accumulated_impulse.abs();
				joint.common.applied_impulse_angular = 0.0;
			}
			JointKind::BallSocket { acc_impulse_linear } => {
				joint.common.applied_impulse_linear = acc_impulse_linear.length();
				joint.common.applied_impulse_angular = 0.0;
			}
			JointKind::Fixed {
				acc_impulse_linear,
				acc_impulse_angular,
				..
			} => {
				joint.common.applied_impulse_linear = acc_impulse_linear.length();
				joint.common.applied_impulse_angular = acc_impulse_angular.length();
			}
			JointKind::Revolute {
				hinge_axis_local_a,
				acc_impulse_point,
				acc_impulse_hinge,
				acc_motor_impulse,
				acc_limit_impulse,
				..
			} => {
				let axis_w = try_normalize_vec3(body_a_orient * *hinge_axis_local_a).unwrap_or(Vec3::X);
				let total_ang = *acc_impulse_hinge + axis_w * (*acc_motor_impulse + *acc_limit_impulse);
				joint.common.applied_impulse_linear = acc_impulse_point.length();
				joint.common.applied_impulse_angular = total_ang.length();
			}
			JointKind::Prismatic {
				local_axis_a,
				acc_impulse_linear,
				acc_impulse_angular,
				motor_impulse,
				limit_impulse,
				..
			} => {
				let axis_w = try_normalize_vec3(body_a_orient * *local_axis_a).unwrap_or(Vec3::X);
				let total_lin = *acc_impulse_linear + axis_w * (*motor_impulse + *limit_impulse);
				joint.common.applied_impulse_linear = total_lin.length();
				joint.common.applied_impulse_angular = acc_impulse_angular.length();
			}
			JointKind::ConeTwist {
				acc_impulse_linear,
				acc_swing_impulse,
				acc_twist_impulse,
				..
			} => {
				joint.common.applied_impulse_linear = acc_impulse_linear.length();
				joint.common.applied_impulse_angular = acc_swing_impulse.abs() + acc_twist_impulse.abs();
			}
		}

		let mut broken = false;
		if joint.common.applied_impulse_linear > joint.common.break_impulse {
			broken = true;
		} else if delta_time > 0.0 {
			let rf = joint.common.applied_impulse_linear / delta_time;
			let rt = joint.common.applied_impulse_angular / delta_time;
			if rf > joint.common.break_force || rt > joint.common.break_torque {
				broken = true;
			}
		}
		if broken {
			joint.common.is_broken = true;
			joint.common.is_enabled = false;
			broken_events.push(JointBreakEvent {
				joint: *jh,
				body_a: joint.common.body_a,
				body_b: joint.common.body_b,
				break_impulse: joint.common.applied_impulse_linear,
			});
		}
	}
}
