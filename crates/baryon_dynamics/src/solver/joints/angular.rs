// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{
	JointNgsCtx, JointVelCtx, PrecomputedJoint, PrecomputedJointKind, PrecomputedSym3, build_point_effective_mass_k,
	ortho_basis, quat_rot_error_b_to_target,
};
use crate::joint::{Joint, JointKind};
use crate::solver::types::{Block2x2, SolverBody, WARM_START_JOINT_FACTOR, apply_ngs_raw, apply_vel_raw, dir_inv_mass};
use baryon_math::{Vec3, solve_sym3, try_normalize_vec3};
use core::f32::consts::PI;

pub(super) fn precompute_angular(
	joint: &Joint,
	ba: &SolverBody,
	bb: &SolverBody,
	r_a: Vec3,
	r_b: Vec3,
) -> PrecomputedJointKind {
	match &joint.kind {
		JointKind::Revolute {
			hinge_axis_local_a,
			initial_rel_orientation,
			enable_limit,
			lower_angle_limit,
			upper_angle_limit,
			..
		} => {
			let k_lin = PrecomputedSym3::new(build_point_effective_mass_k(
				ba.inv_mass_vec,
				ba.inv_inertia,
				r_a,
				bb.inv_mass_vec,
				bb.inv_inertia,
				r_b,
			));
			let axis_w = try_normalize_vec3(ba.pose.orientation * *hinge_axis_local_a).unwrap_or(Vec3::X);
			let (u1, u2) = ortho_basis(axis_w);
			let i_sum = ba.inv_inertia + bb.inv_inertia;
			let k00 = (i_sum * u1).dot(u1);
			let k11 = (i_sum * u2).dot(u2);
			let k01 = (i_sum * u1).dot(u2);
			let block2 = Block2x2::from_raw(k00, k11, k01);
			let inv_ang_axis = (i_sum * axis_w).dot(axis_w);
			let (angle, is_locked) = if *enable_limit && inv_ang_axis > 1e-12 {
				let a_a = try_normalize_vec3(*hinge_axis_local_a).unwrap_or(Vec3::X);
				let (u_la, v_la) = ortho_basis(a_a);
				let u_lb = initial_rel_orientation.conjugate() * u_la;
				let u_wa = ba.pose.orientation * u_la;
				let v_wa = ba.pose.orientation * v_la;
				let u_wb = bb.pose.orientation * u_lb;
				(
					u_wb.dot(v_wa).atan2(u_wb.dot(u_wa)),
					(*upper_angle_limit - *lower_angle_limit).abs() <= 1e-6,
				)
			} else {
				(0.0, false)
			};
			PrecomputedJointKind::Revolute {
				k_lin,
				axis_w,
				u1,
				u2,
				block2,
				inv_ang_axis,
				angle,
				is_locked,
			}
		}
		JointKind::Prismatic {
			local_axis_a,
			lower_limit,
			upper_limit,
			..
		} => {
			let u = try_normalize_vec3(ba.pose.orientation * *local_axis_a).unwrap_or(Vec3::X);
			let (v, w) = ortho_basis(u);
			let p_a = ba.pose.position + r_a;
			let p_b = bb.pose.position + r_b;
			let r_a_eff = p_b - ba.pose.position;
			let s = (p_b - p_a).dot(u);

			let r_av = r_a_eff.cross(v);
			let r_bv = r_b.cross(v);
			let r_aw = r_a_eff.cross(w);
			let r_bw = r_b.cross(w);
			let k00 = dir_inv_mass(ba.inv_mass_vec, v)
				+ dir_inv_mass(bb.inv_mass_vec, v)
				+ (ba.inv_inertia * r_av).dot(r_av)
				+ (bb.inv_inertia * r_bv).dot(r_bv);
			let k11 = dir_inv_mass(ba.inv_mass_vec, w)
				+ dir_inv_mass(bb.inv_mass_vec, w)
				+ (ba.inv_inertia * r_aw).dot(r_aw)
				+ (bb.inv_inertia * r_bw).dot(r_bw);
			let k01 = (ba.inv_inertia * r_av).dot(r_aw) + (bb.inv_inertia * r_bv).dot(r_bw);
			let block2 = Block2x2::from_raw(k00, k11, k01);
			let k_ang = PrecomputedSym3::new((ba.inv_inertia + bb.inv_inertia).to_mat3());

			let r_au = r_a_eff.cross(u);
			let r_bu = r_b.cross(u);
			let inv_mass_u = dir_inv_mass(ba.inv_mass_vec, u)
				+ dir_inv_mass(bb.inv_mass_vec, u)
				+ (ba.inv_inertia * r_au).dot(r_au)
				+ (bb.inv_inertia * r_bu).dot(r_bu);
			let is_locked = (*upper_limit - *lower_limit).abs() <= 1e-6;
			PrecomputedJointKind::Prismatic {
				r_a_eff,
				u,
				v,
				w,
				block2,
				k_ang,
				inv_mass_u,
				s,
				is_locked,
			}
		}
		JointKind::ConeTwist {
			twist_axis_local_a,
			twist_axis_local_b,
			initial_rel_orientation,
			enable_swing_limit,
			swing_limit_angle,
			enable_twist_limit,
			lower_twist_limit,
			upper_twist_limit,
			..
		} => {
			let k_lin = PrecomputedSym3::new(build_point_effective_mass_k(
				ba.inv_mass_vec,
				ba.inv_inertia,
				r_a,
				bb.inv_mass_vec,
				bb.inv_inertia,
				r_b,
			));
			let u_a = try_normalize_vec3(ba.pose.orientation * *twist_axis_local_a).unwrap_or(Vec3::X);
			let u_b = try_normalize_vec3(bb.pose.orientation * *twist_axis_local_b).unwrap_or(Vec3::X);

			let (swing_axis, inv_ang_swing) = if *enable_swing_limit {
				let swing_angle = u_a.dot(u_b).clamp(-1.0, 1.0).acos();
				if swing_angle > *swing_limit_angle
					&& let Some(sa) = try_normalize_vec3(u_a.cross(u_b))
				{
					let inv_ang = (ba.inv_inertia * sa).dot(sa) + (bb.inv_inertia * sa).dot(sa);
					(Some(sa), inv_ang)
				} else {
					(None, 0.0)
				}
			} else {
				(None, 0.0)
			};

			let mut u_avg_out = None;
			let mut twist_angle = 0.0;
			let mut inv_ang_twist = 0.0;
			let mut twist_valid = false;
			let twist_is_locked = (*upper_twist_limit - *lower_twist_limit).abs() <= 1e-6;
			if *enable_twist_limit
				&& let Some(u_avg) = try_normalize_vec3(u_a + u_b)
			{
				let a_a = try_normalize_vec3(*twist_axis_local_a).unwrap_or(Vec3::X);
				let (p_a1, _) = ortho_basis(a_a);
				let p_b1 = initial_rel_orientation.conjugate() * p_a1;
				let pw_a = ba.pose.orientation * p_a1;
				let pw_b = bb.pose.orientation * p_b1;
				if let (Some(pa_proj), Some(pb_proj)) = (
					try_normalize_vec3(pw_a - u_avg * pw_a.dot(u_avg)),
					try_normalize_vec3(pw_b - u_avg * pw_b.dot(u_avg)),
				) {
					twist_angle = pa_proj
						.cross(pb_proj)
						.dot(u_avg)
						.atan2(pa_proj.dot(pb_proj).clamp(-1.0, 1.0));
					inv_ang_twist = (ba.inv_inertia * u_avg).dot(u_avg) + (bb.inv_inertia * u_avg).dot(u_avg);
					u_avg_out = Some(u_avg);
					twist_valid = inv_ang_twist > 1e-12;
				}
			}

			PrecomputedJointKind::ConeTwist {
				k_lin,
				swing_axis,
				inv_ang_swing,
				u_avg: u_avg_out,
				twist_angle,
				inv_ang_twist,
				twist_valid,
				twist_is_locked,
			}
		}
		_ => PrecomputedJointKind::None,
	}
}

#[allow(clippy::too_many_lines)]
pub(super) fn warm_start_angular(kind: &mut JointKind, anchor_a: Vec3, anchor_b: Vec3, ctx: &mut JointVelCtx<'_>) {
	let r_a = ctx.pose_a.orientation * anchor_a;
	let r_b = ctx.pose_b.orientation * anchor_b;

	match kind {
		JointKind::Revolute {
			hinge_axis_local_a,
			initial_rel_orientation,
			enable_limit,
			lower_angle_limit,
			upper_angle_limit,
			enable_motor,
			acc_impulse_point,
			acc_impulse_hinge,
			acc_motor_impulse,
			acc_limit_impulse,
			..
		} => {
			*acc_impulse_point *= WARM_START_JOINT_FACTOR;
			*acc_impulse_hinge *= WARM_START_JOINT_FACTOR;
			*acc_motor_impulse = if *enable_motor {
				*acc_motor_impulse * WARM_START_JOINT_FACTOR
			} else {
				0.0
			};
			*acc_limit_impulse = if *enable_limit {
				let a_a = try_normalize_vec3(*hinge_axis_local_a).unwrap_or(Vec3::X);
				let (u_la, v_la) = ortho_basis(a_a);
				let u_lb = initial_rel_orientation.conjugate() * u_la;
				let u_wa = ctx.pose_a.orientation * u_la;
				let v_wa = ctx.pose_a.orientation * v_la;
				let u_wb = ctx.pose_b.orientation * u_lb;
				let angle = u_wb.dot(v_wa).atan2(u_wb.dot(u_wa));
				if (*upper_angle_limit - *lower_angle_limit).abs() <= 1e-6
					|| angle <= *lower_angle_limit
					|| angle >= *upper_angle_limit
				{
					*acc_limit_impulse * WARM_START_JOINT_FACTOR
				} else {
					0.0
				}
			} else {
				0.0
			};
			let axis_w = try_normalize_vec3(ctx.pose_a.orientation * *hinge_axis_local_a).unwrap_or(Vec3::X);
			*acc_impulse_hinge -= axis_w * acc_impulse_hinge.dot(axis_w);
			let lin = *acc_impulse_point;
			let ang_b = *acc_impulse_hinge + axis_w * (*acc_motor_impulse + *acc_limit_impulse);
			apply_vel_raw(
				ctx.va,
				ctx.wa,
				ctx.inv_mass_a,
				ctx.inv_i_a,
				ctx.dyn_a,
				lin,
				r_a.cross(lin) - ang_b,
			);
			apply_vel_raw(
				ctx.vb,
				ctx.wb,
				ctx.inv_mass_b,
				ctx.inv_i_b,
				ctx.dyn_b,
				-lin,
				-r_b.cross(lin) + ang_b,
			);
		}
		JointKind::Prismatic {
			local_axis_a,
			enable_limits,
			lower_limit,
			upper_limit,
			enable_motor,
			acc_impulse_linear,
			acc_impulse_angular,
			motor_impulse,
			limit_impulse,
			..
		} => {
			let u = try_normalize_vec3(ctx.pose_a.orientation * *local_axis_a).unwrap_or(Vec3::X);
			*acc_impulse_linear *= WARM_START_JOINT_FACTOR;
			*acc_impulse_angular *= WARM_START_JOINT_FACTOR;
			*motor_impulse = if *enable_motor {
				*motor_impulse * WARM_START_JOINT_FACTOR
			} else {
				0.0
			};
			let p_a = ctx.pose_a.position + r_a;
			let p_b = ctx.pose_b.position + r_b;
			let s = (p_b - p_a).dot(u);
			*limit_impulse = if *enable_limits
				&& ((*upper_limit - *lower_limit).abs() <= 1e-6 || s <= *lower_limit || s >= *upper_limit)
			{
				*limit_impulse * WARM_START_JOINT_FACTOR
			} else {
				0.0
			};
			*acc_impulse_linear -= u * acc_impulse_linear.dot(u);
			let r_a_eff = p_b - ctx.pose_a.position;
			let lin_b = *acc_impulse_linear + u * (*motor_impulse + *limit_impulse);
			let ang_b = *acc_impulse_angular;
			apply_vel_raw(
				ctx.vb,
				ctx.wb,
				ctx.inv_mass_b,
				ctx.inv_i_b,
				ctx.dyn_b,
				lin_b,
				r_b.cross(lin_b) + ang_b,
			);
			apply_vel_raw(
				ctx.va,
				ctx.wa,
				ctx.inv_mass_a,
				ctx.inv_i_a,
				ctx.dyn_a,
				-lin_b,
				-r_a_eff.cross(lin_b) - ang_b,
			);
		}
		JointKind::ConeTwist {
			twist_axis_local_a,
			twist_axis_local_b,
			initial_rel_orientation,
			enable_swing_limit,
			swing_limit_angle,
			enable_twist_limit,
			lower_twist_limit,
			upper_twist_limit,
			acc_impulse_linear,
			acc_swing_impulse,
			acc_twist_impulse,
		} => {
			let u_a = try_normalize_vec3(ctx.pose_a.orientation * *twist_axis_local_a).unwrap_or(Vec3::X);
			let u_b = try_normalize_vec3(ctx.pose_b.orientation * *twist_axis_local_b).unwrap_or(Vec3::X);
			*acc_impulse_linear *= WARM_START_JOINT_FACTOR;
			let swing_angle = u_a.dot(u_b).clamp(-1.0, 1.0).acos();
			*acc_swing_impulse = if *enable_swing_limit && swing_angle > *swing_limit_angle {
				*acc_swing_impulse * WARM_START_JOINT_FACTOR
			} else {
				0.0
			};
			let u_avg = try_normalize_vec3(u_a + u_b);
			*acc_twist_impulse = if *enable_twist_limit && let Some(u_avg_dir) = u_avg {
				let a_a = try_normalize_vec3(*twist_axis_local_a).unwrap_or(Vec3::X);
				let (p_a1, _) = ortho_basis(a_a);
				let p_b1 = initial_rel_orientation.conjugate() * p_a1;
				let pw_a = ctx.pose_a.orientation * p_a1;
				let pw_b = ctx.pose_b.orientation * p_b1;
				if let (Some(pa_proj), Some(pb_proj)) = (
					try_normalize_vec3(pw_a - u_avg_dir * pw_a.dot(u_avg_dir)),
					try_normalize_vec3(pw_b - u_avg_dir * pw_b.dot(u_avg_dir)),
				) {
					let twist_angle = pa_proj
						.cross(pb_proj)
						.dot(u_avg_dir)
						.atan2(pa_proj.dot(pb_proj).clamp(-1.0, 1.0));
					if (*upper_twist_limit - *lower_twist_limit).abs() <= 1e-6
						|| twist_angle <= *lower_twist_limit
						|| twist_angle >= *upper_twist_limit
					{
						*acc_twist_impulse * WARM_START_JOINT_FACTOR
					} else {
						0.0
					}
				} else {
					0.0
				}
			} else {
				0.0
			};
			let lin = *acc_impulse_linear;
			let mut ang_b = Vec3::ZERO;
			if *enable_swing_limit
				&& acc_swing_impulse.abs() > 1e-6
				&& let Some(swing_axis) = try_normalize_vec3(u_a.cross(u_b))
			{
				ang_b += swing_axis * *acc_swing_impulse;
			}
			if *enable_twist_limit
				&& acc_twist_impulse.abs() > 1e-6
				&& let Some(u_avg_dir) = u_avg
			{
				ang_b += u_avg_dir * *acc_twist_impulse;
			}
			apply_vel_raw(
				ctx.va,
				ctx.wa,
				ctx.inv_mass_a,
				ctx.inv_i_a,
				ctx.dyn_a,
				lin,
				r_a.cross(lin) - ang_b,
			);
			apply_vel_raw(
				ctx.vb,
				ctx.wb,
				ctx.inv_mass_b,
				ctx.inv_i_b,
				ctx.dyn_b,
				-lin,
				-r_b.cross(lin) + ang_b,
			);
		}
		_ => {}
	}
}

#[allow(clippy::too_many_lines)]
pub(super) fn solve_velocity_angular(
	kind: &mut JointKind,
	pre: &PrecomputedJoint,
	ctx: &mut JointVelCtx<'_>,
	dt: f32,
) {
	let r_a = pre.r_a;
	let r_b = pre.r_b;

	match (kind, pre.kind) {
		(
			JointKind::Revolute {
				enable_limit,
				lower_angle_limit,
				upper_angle_limit,
				enable_motor,
				motor_speed,
				max_motor_torque,
				acc_impulse_point,
				acc_impulse_hinge,
				acc_motor_impulse,
				acc_limit_impulse,
				..
			},
			PrecomputedJointKind::Revolute {
				k_lin,
				axis_w,
				u1,
				u2,
				block2,
				inv_ang_axis,
				angle,
				is_locked,
			},
		) => {
			let va_p = *ctx.va + ctx.wa.cross(r_a);
			let vb_p = *ctx.vb + ctx.wb.cross(r_b);
			let imp_lin = k_lin.solve(-(va_p - vb_p));
			*acc_impulse_point += imp_lin;
			apply_vel_raw(
				ctx.va,
				ctx.wa,
				ctx.inv_mass_a,
				ctx.inv_i_a,
				ctx.dyn_a,
				imp_lin,
				r_a.cross(imp_lin),
			);
			apply_vel_raw(
				ctx.vb,
				ctx.wb,
				ctx.inv_mass_b,
				ctx.inv_i_b,
				ctx.dyn_b,
				-imp_lin,
				-r_b.cross(imp_lin),
			);

			let rel_w = *ctx.wb - *ctx.wa;
			let (j1, j2) = block2.solve_linear(-rel_w.dot(u1), -rel_w.dot(u2));
			let imp_hinge = u1 * j1 + u2 * j2;
			*acc_impulse_hinge += imp_hinge;
			apply_vel_raw(
				ctx.va,
				ctx.wa,
				ctx.inv_mass_a,
				ctx.inv_i_a,
				ctx.dyn_a,
				Vec3::ZERO,
				-imp_hinge,
			);
			apply_vel_raw(
				ctx.vb,
				ctx.wb,
				ctx.inv_mass_b,
				ctx.inv_i_b,
				ctx.dyn_b,
				Vec3::ZERO,
				imp_hinge,
			);

			if *enable_motor && *max_motor_torque > 0.0 && inv_ang_axis > 1e-12 {
				let cur_rel = (*ctx.wb - *ctx.wa).dot(axis_w);
				let j_motor = (*motor_speed - cur_rel) / inv_ang_axis;
				let max_imp = *max_motor_torque * dt;
				let old_imp = *acc_motor_impulse;
				*acc_motor_impulse = (old_imp + j_motor).clamp(-max_imp, max_imp);
				let imp = axis_w * (*acc_motor_impulse - old_imp);
				apply_vel_raw(ctx.va, ctx.wa, ctx.inv_mass_a, ctx.inv_i_a, ctx.dyn_a, Vec3::ZERO, -imp);
				apply_vel_raw(ctx.vb, ctx.wb, ctx.inv_mass_b, ctx.inv_i_b, ctx.dyn_b, Vec3::ZERO, imp);
			}
			if *enable_limit && inv_ang_axis > 1e-12 {
				let cur_rel = (*ctx.wb - *ctx.wa).dot(axis_w);
				if is_locked || angle <= *lower_angle_limit || angle >= *upper_angle_limit {
					let j_lim = -cur_rel / inv_ang_axis;
					let old_imp = *acc_limit_impulse;
					*acc_limit_impulse = if is_locked {
						old_imp + j_lim
					} else if angle <= *lower_angle_limit {
						(old_imp + j_lim).max(0.0)
					} else {
						(old_imp + j_lim).min(0.0)
					};
					let imp = axis_w * (*acc_limit_impulse - old_imp);
					apply_vel_raw(ctx.va, ctx.wa, ctx.inv_mass_a, ctx.inv_i_a, ctx.dyn_a, Vec3::ZERO, -imp);
					apply_vel_raw(ctx.vb, ctx.wb, ctx.inv_mass_b, ctx.inv_i_b, ctx.dyn_b, Vec3::ZERO, imp);
				} else {
					*acc_limit_impulse = 0.0;
				}
			}
		}
		(
			JointKind::Prismatic {
				enable_limits,
				lower_limit,
				upper_limit,
				enable_motor,
				motor_speed,
				max_motor_force,
				acc_impulse_linear,
				acc_impulse_angular,
				motor_impulse,
				limit_impulse,
				..
			},
			PrecomputedJointKind::Prismatic {
				r_a_eff,
				u,
				v,
				w,
				block2,
				k_ang,
				inv_mass_u,
				s,
				is_locked,
			},
		) => {
			let va_eff = *ctx.va + ctx.wa.cross(r_a_eff);
			let vb_eff = *ctx.vb + ctx.wb.cross(r_b);
			let rel_v = vb_eff - va_eff;
			let (jv, jw) = block2.solve_linear(-rel_v.dot(v), -rel_v.dot(w));
			let imp_perp = v * jv + w * jw;
			*acc_impulse_linear += imp_perp;
			apply_vel_raw(
				ctx.vb,
				ctx.wb,
				ctx.inv_mass_b,
				ctx.inv_i_b,
				ctx.dyn_b,
				imp_perp,
				r_b.cross(imp_perp),
			);
			apply_vel_raw(
				ctx.va,
				ctx.wa,
				ctx.inv_mass_a,
				ctx.inv_i_a,
				ctx.dyn_a,
				-imp_perp,
				-r_a_eff.cross(imp_perp),
			);

			let rel_w = *ctx.wb - *ctx.wa;
			let imp_ang = k_ang.solve(-rel_w);
			*acc_impulse_angular += imp_ang;
			apply_vel_raw(
				ctx.vb,
				ctx.wb,
				ctx.inv_mass_b,
				ctx.inv_i_b,
				ctx.dyn_b,
				Vec3::ZERO,
				imp_ang,
			);
			apply_vel_raw(
				ctx.va,
				ctx.wa,
				ctx.inv_mass_a,
				ctx.inv_i_a,
				ctx.dyn_a,
				Vec3::ZERO,
				-imp_ang,
			);

			if *enable_motor && *max_motor_force > 0.0 && inv_mass_u > 1e-12 {
				let va_p = *ctx.va + ctx.wa.cross(r_a_eff);
				let vb_p = *ctx.vb + ctx.wb.cross(r_b);
				let j = (*motor_speed - (vb_p - va_p).dot(u)) / inv_mass_u;
				let max_imp = *max_motor_force * dt;
				let old_imp = *motor_impulse;
				*motor_impulse = (old_imp + j).clamp(-max_imp, max_imp);
				let imp = u * (*motor_impulse - old_imp);
				apply_vel_raw(
					ctx.vb,
					ctx.wb,
					ctx.inv_mass_b,
					ctx.inv_i_b,
					ctx.dyn_b,
					imp,
					r_b.cross(imp),
				);
				apply_vel_raw(
					ctx.va,
					ctx.wa,
					ctx.inv_mass_a,
					ctx.inv_i_a,
					ctx.dyn_a,
					-imp,
					-r_a_eff.cross(imp),
				);
			}
			if *enable_limits && inv_mass_u > 1e-12 {
				let va_p = *ctx.va + ctx.wa.cross(r_a_eff);
				let vb_p = *ctx.vb + ctx.wb.cross(r_b);
				let rel_u = (vb_p - va_p).dot(u);
				if is_locked || s <= *lower_limit || s >= *upper_limit {
					let j = -rel_u / inv_mass_u;
					let old_imp = *limit_impulse;
					*limit_impulse = if is_locked {
						old_imp + j
					} else if s <= *lower_limit {
						(old_imp + j).max(0.0)
					} else {
						(old_imp + j).min(0.0)
					};
					let imp = u * (*limit_impulse - old_imp);
					apply_vel_raw(
						ctx.vb,
						ctx.wb,
						ctx.inv_mass_b,
						ctx.inv_i_b,
						ctx.dyn_b,
						imp,
						r_b.cross(imp),
					);
					apply_vel_raw(
						ctx.va,
						ctx.wa,
						ctx.inv_mass_a,
						ctx.inv_i_a,
						ctx.dyn_a,
						-imp,
						-r_a_eff.cross(imp),
					);
				} else {
					*limit_impulse = 0.0;
				}
			}
		}
		(
			JointKind::ConeTwist {
				enable_swing_limit,
				enable_twist_limit,
				lower_twist_limit,
				upper_twist_limit,
				acc_impulse_linear,
				acc_swing_impulse,
				acc_twist_impulse,
				..
			},
			PrecomputedJointKind::ConeTwist {
				k_lin,
				swing_axis,
				inv_ang_swing,
				u_avg,
				twist_angle,
				inv_ang_twist,
				twist_valid,
				twist_is_locked,
			},
		) => {
			let va_p = *ctx.va + ctx.wa.cross(r_a);
			let vb_p = *ctx.vb + ctx.wb.cross(r_b);
			let imp = k_lin.solve(-(va_p - vb_p));
			*acc_impulse_linear += imp;
			apply_vel_raw(
				ctx.va,
				ctx.wa,
				ctx.inv_mass_a,
				ctx.inv_i_a,
				ctx.dyn_a,
				imp,
				r_a.cross(imp),
			);
			apply_vel_raw(
				ctx.vb,
				ctx.wb,
				ctx.inv_mass_b,
				ctx.inv_i_b,
				ctx.dyn_b,
				-imp,
				-r_b.cross(imp),
			);

			if *enable_swing_limit {
				if let Some(sa) = swing_axis {
					if inv_ang_swing > 1e-12 {
						let cur_vel = (*ctx.wb - *ctx.wa).dot(sa);
						let j = -cur_vel / inv_ang_swing;
						let old_imp = *acc_swing_impulse;
						*acc_swing_impulse = (old_imp + j).min(0.0);
						let imp_s = sa * (*acc_swing_impulse - old_imp);
						apply_vel_raw(
							ctx.vb,
							ctx.wb,
							ctx.inv_mass_b,
							ctx.inv_i_b,
							ctx.dyn_b,
							Vec3::ZERO,
							imp_s,
						);
						apply_vel_raw(
							ctx.va,
							ctx.wa,
							ctx.inv_mass_a,
							ctx.inv_i_a,
							ctx.dyn_a,
							Vec3::ZERO,
							-imp_s,
						);
					}
				} else {
					*acc_swing_impulse = 0.0;
				}
			}

			if *enable_twist_limit
				&& twist_valid
				&& let Some(ua) = u_avg
			{
				let cur_vel = (*ctx.wb - *ctx.wa).dot(ua);
				if twist_is_locked || twist_angle <= *lower_twist_limit || twist_angle >= *upper_twist_limit {
					let j = -cur_vel / inv_ang_twist;
					let old_imp = *acc_twist_impulse;
					*acc_twist_impulse = if twist_is_locked {
						old_imp + j
					} else if twist_angle <= *lower_twist_limit {
						(old_imp + j).max(0.0)
					} else {
						(old_imp + j).min(0.0)
					};
					let imp_t = ua * (*acc_twist_impulse - old_imp);
					apply_vel_raw(
						ctx.vb,
						ctx.wb,
						ctx.inv_mass_b,
						ctx.inv_i_b,
						ctx.dyn_b,
						Vec3::ZERO,
						imp_t,
					);
					apply_vel_raw(
						ctx.va,
						ctx.wa,
						ctx.inv_mass_a,
						ctx.inv_i_a,
						ctx.dyn_a,
						Vec3::ZERO,
						-imp_t,
					);
				} else {
					*acc_twist_impulse = 0.0;
				}
			}
		}
		_ => {}
	}
}

#[allow(clippy::too_many_lines)]
pub(super) fn solve_position_ngs_angular(kind: &JointKind, anchor_a: Vec3, anchor_b: Vec3, ctx: &mut JointNgsCtx<'_>) {
	let r_a = ctx.pose_a.orientation * anchor_a;
	let r_b = ctx.pose_b.orientation * anchor_b;

	match kind {
		JointKind::Revolute {
			hinge_axis_local_a,
			hinge_axis_local_b,
			initial_rel_orientation,
			enable_limit,
			lower_angle_limit,
			upper_angle_limit,
			..
		} => {
			let pos_err = (ctx.pose_a.position + r_a) - (ctx.pose_b.position + r_b);
			let k_lin =
				build_point_effective_mass_k(ctx.inv_mass_a, *ctx.inv_i_a, r_a, ctx.inv_mass_b, *ctx.inv_i_b, r_b);
			let imp_lin = solve_sym3(k_lin, -pos_err * 0.85);
			apply_ngs_raw(
				ctx.pose_a,
				ctx.inv_i_a,
				ctx.inv_mass_a,
				ctx.mc_a,
				ctx.locked_a,
				ctx.dyn_a,
				imp_lin,
				r_a.cross(imp_lin),
			);
			apply_ngs_raw(
				ctx.pose_b,
				ctx.inv_i_b,
				ctx.inv_mass_b,
				ctx.mc_b,
				ctx.locked_b,
				ctx.dyn_b,
				-imp_lin,
				-r_b.cross(imp_lin),
			);

			let a_w = try_normalize_vec3(ctx.pose_a.orientation * *hinge_axis_local_a).unwrap_or(Vec3::X);
			let b_w = try_normalize_vec3(ctx.pose_b.orientation * *hinge_axis_local_b).unwrap_or(Vec3::X);
			let mut tilt_err = b_w.cross(a_w);
			if a_w.dot(b_w) < 0.0 && tilt_err.length_squared() < 1e-6 {
				let (u1, _) = ortho_basis(a_w);
				tilt_err = u1 * PI;
			}
			if tilt_err.length_squared() > 1e-12 {
				let (u1, u2) = ortho_basis(a_w);
				let i_sum = *ctx.inv_i_a + *ctx.inv_i_b;
				let k00 = (i_sum * u1).dot(u1);
				let k11 = (i_sum * u2).dot(u2);
				let k01 = (i_sum * u1).dot(u2);
				let block2 = Block2x2::from_raw(k00, k11, k01);
				let (j1, j2) = block2.solve_linear(tilt_err.dot(u1) * 0.85, tilt_err.dot(u2) * 0.85);
				let imp_ang = u1 * j1 + u2 * j2;
				apply_ngs_raw(
					ctx.pose_a,
					ctx.inv_i_a,
					ctx.inv_mass_a,
					ctx.mc_a,
					ctx.locked_a,
					ctx.dyn_a,
					Vec3::ZERO,
					-imp_ang,
				);
				apply_ngs_raw(
					ctx.pose_b,
					ctx.inv_i_b,
					ctx.inv_mass_b,
					ctx.mc_b,
					ctx.locked_b,
					ctx.dyn_b,
					Vec3::ZERO,
					imp_ang,
				);
			}

			if *enable_limit {
				let a_w = try_normalize_vec3(ctx.pose_a.orientation * *hinge_axis_local_a).unwrap_or(Vec3::X);
				let a_a = try_normalize_vec3(*hinge_axis_local_a).unwrap_or(Vec3::X);
				let (u_la, v_la) = ortho_basis(a_a);
				let u_lb = initial_rel_orientation.conjugate() * u_la;
				let angle = (ctx.pose_b.orientation * u_lb)
					.dot(ctx.pose_a.orientation * v_la)
					.atan2((ctx.pose_b.orientation * u_lb).dot(ctx.pose_a.orientation * u_la));
				let inv_ang = (*ctx.inv_i_a * a_w).dot(a_w) + (*ctx.inv_i_b * a_w).dot(a_w);
				if inv_ang > 1e-7 {
					let c = if angle < *lower_angle_limit {
						(*lower_angle_limit - angle) * 0.85
					} else if angle > *upper_angle_limit {
						(*upper_angle_limit - angle) * 0.85
					} else {
						0.0
					};
					if c.abs() > 1e-6 {
						let imp = a_w * (c / inv_ang);
						apply_ngs_raw(
							ctx.pose_a,
							ctx.inv_i_a,
							ctx.inv_mass_a,
							ctx.mc_a,
							ctx.locked_a,
							ctx.dyn_a,
							Vec3::ZERO,
							-imp,
						);
						apply_ngs_raw(
							ctx.pose_b,
							ctx.inv_i_b,
							ctx.inv_mass_b,
							ctx.mc_b,
							ctx.locked_b,
							ctx.dyn_b,
							Vec3::ZERO,
							imp,
						);
					}
				}
			}
		}
		JointKind::Prismatic {
			local_axis_a,
			initial_rel_orientation,
			enable_limits,
			lower_limit,
			upper_limit,
			..
		} => {
			let u = try_normalize_vec3(ctx.pose_a.orientation * *local_axis_a).unwrap_or(Vec3::X);
			let (v, w) = ortho_basis(u);
			let p_a = ctx.pose_a.position + r_a;
			let p_b = ctx.pose_b.position + r_b;
			let d_pos = p_b - p_a;
			let r_a_eff = p_b - ctx.pose_a.position;

			let r_av = r_a_eff.cross(v);
			let r_bv = r_b.cross(v);
			let r_aw = r_a_eff.cross(w);
			let r_bw = r_b.cross(w);
			let k00 = dir_inv_mass(ctx.inv_mass_a, v)
				+ dir_inv_mass(ctx.inv_mass_b, v)
				+ (*ctx.inv_i_a * r_av).dot(r_av)
				+ (*ctx.inv_i_b * r_bv).dot(r_bv);
			let k11 = dir_inv_mass(ctx.inv_mass_a, w)
				+ dir_inv_mass(ctx.inv_mass_b, w)
				+ (*ctx.inv_i_a * r_aw).dot(r_aw)
				+ (*ctx.inv_i_b * r_bw).dot(r_bw);
			let k01 = (*ctx.inv_i_a * r_av).dot(r_aw) + (*ctx.inv_i_b * r_bv).dot(r_bw);
			let block2 = Block2x2::from_raw(k00, k11, k01);
			let (jv, jw) = block2.solve_linear(-d_pos.dot(v) * 0.85, -d_pos.dot(w) * 0.85);
			let imp_perp = v * jv + w * jw;
			apply_ngs_raw(
				ctx.pose_b,
				ctx.inv_i_b,
				ctx.inv_mass_b,
				ctx.mc_b,
				ctx.locked_b,
				ctx.dyn_b,
				imp_perp,
				r_b.cross(imp_perp),
			);
			apply_ngs_raw(
				ctx.pose_a,
				ctx.inv_i_a,
				ctx.inv_mass_a,
				ctx.mc_a,
				ctx.locked_a,
				ctx.dyn_a,
				-imp_perp,
				-r_a_eff.cross(imp_perp),
			);

			let rot_err =
				quat_rot_error_b_to_target(ctx.pose_a.orientation, *initial_rel_orientation, ctx.pose_b.orientation);
			let k_ang = (*ctx.inv_i_a + *ctx.inv_i_b).to_mat3();
			let imp_ang = solve_sym3(k_ang, rot_err * 0.85);
			apply_ngs_raw(
				ctx.pose_b,
				ctx.inv_i_b,
				ctx.inv_mass_b,
				ctx.mc_b,
				ctx.locked_b,
				ctx.dyn_b,
				Vec3::ZERO,
				imp_ang,
			);
			apply_ngs_raw(
				ctx.pose_a,
				ctx.inv_i_a,
				ctx.inv_mass_a,
				ctx.mc_a,
				ctx.locked_a,
				ctx.dyn_a,
				Vec3::ZERO,
				-imp_ang,
			);

			if *enable_limits {
				let r_a2 = ctx.pose_a.orientation * anchor_a;
				let r_b2 = ctx.pose_b.orientation * anchor_b;
				let u2 = try_normalize_vec3(ctx.pose_a.orientation * *local_axis_a).unwrap_or(Vec3::X);
				let p_b2 = ctx.pose_b.position + r_b2;
				let p_a2 = ctx.pose_a.position + r_a2;
				let r_a_eff2 = p_b2 - ctx.pose_a.position;
				let s_pos = (p_b2 - p_a2).dot(u2);
				let c = if s_pos < *lower_limit {
					(*lower_limit - s_pos) * 0.85
				} else if s_pos > *upper_limit {
					(*upper_limit - s_pos) * 0.85
				} else {
					0.0
				};
				if c.abs() > 1e-6 {
					let r_au = r_a_eff2.cross(u2);
					let r_bu = r_b2.cross(u2);
					let inv_u = dir_inv_mass(ctx.inv_mass_a, u2)
						+ dir_inv_mass(ctx.inv_mass_b, u2)
						+ (*ctx.inv_i_a * r_au).dot(r_au)
						+ (*ctx.inv_i_b * r_bu).dot(r_bu);
					if inv_u > 1e-7 {
						let imp = u2 * (c / inv_u);
						apply_ngs_raw(
							ctx.pose_b,
							ctx.inv_i_b,
							ctx.inv_mass_b,
							ctx.mc_b,
							ctx.locked_b,
							ctx.dyn_b,
							imp,
							r_b2.cross(imp),
						);
						apply_ngs_raw(
							ctx.pose_a,
							ctx.inv_i_a,
							ctx.inv_mass_a,
							ctx.mc_a,
							ctx.locked_a,
							ctx.dyn_a,
							-imp,
							-r_a_eff2.cross(imp),
						);
					}
				}
			}
		}
		JointKind::ConeTwist {
			twist_axis_local_a,
			twist_axis_local_b,
			initial_rel_orientation,
			enable_swing_limit,
			swing_limit_angle,
			enable_twist_limit,
			lower_twist_limit,
			upper_twist_limit,
			..
		} => {
			let pos_err = (ctx.pose_a.position + r_a) - (ctx.pose_b.position + r_b);
			let k = build_point_effective_mass_k(ctx.inv_mass_a, *ctx.inv_i_a, r_a, ctx.inv_mass_b, *ctx.inv_i_b, r_b);
			let imp = solve_sym3(k, -pos_err * 0.85);
			apply_ngs_raw(
				ctx.pose_a,
				ctx.inv_i_a,
				ctx.inv_mass_a,
				ctx.mc_a,
				ctx.locked_a,
				ctx.dyn_a,
				imp,
				r_a.cross(imp),
			);
			apply_ngs_raw(
				ctx.pose_b,
				ctx.inv_i_b,
				ctx.inv_mass_b,
				ctx.mc_b,
				ctx.locked_b,
				ctx.dyn_b,
				-imp,
				-r_b.cross(imp),
			);

			let u_a = try_normalize_vec3(ctx.pose_a.orientation * *twist_axis_local_a).unwrap_or(Vec3::X);
			let u_b = try_normalize_vec3(ctx.pose_b.orientation * *twist_axis_local_b).unwrap_or(Vec3::X);

			if *enable_swing_limit {
				let swing_angle = u_a.dot(u_b).clamp(-1.0, 1.0).acos();
				if swing_angle > *swing_limit_angle
					&& let Some(swing_axis) = try_normalize_vec3(u_a.cross(u_b))
				{
					let inv_ang =
						(*ctx.inv_i_a * swing_axis).dot(swing_axis) + (*ctx.inv_i_b * swing_axis).dot(swing_axis);
					if inv_ang > 1e-7 {
						let corr = (-(swing_angle - *swing_limit_angle) * 0.85) / inv_ang;
						let imp_s = swing_axis * corr;
						apply_ngs_raw(
							ctx.pose_b,
							ctx.inv_i_b,
							ctx.inv_mass_b,
							ctx.mc_b,
							ctx.locked_b,
							ctx.dyn_b,
							Vec3::ZERO,
							imp_s,
						);
						apply_ngs_raw(
							ctx.pose_a,
							ctx.inv_i_a,
							ctx.inv_mass_a,
							ctx.mc_a,
							ctx.locked_a,
							ctx.dyn_a,
							Vec3::ZERO,
							-imp_s,
						);
					}
				}
			}

			if *enable_twist_limit {
				let u_a2 = try_normalize_vec3(ctx.pose_a.orientation * *twist_axis_local_a).unwrap_or(Vec3::X);
				let u_b2 = try_normalize_vec3(ctx.pose_b.orientation * *twist_axis_local_b).unwrap_or(Vec3::X);
				if let Some(u_avg) = try_normalize_vec3(u_a2 + u_b2) {
					let a_a = try_normalize_vec3(*twist_axis_local_a).unwrap_or(Vec3::X);
					let (p_a1, _) = ortho_basis(a_a);
					let p_b1 = initial_rel_orientation.conjugate() * p_a1;
					let pw_a = ctx.pose_a.orientation * p_a1;
					let pw_b = ctx.pose_b.orientation * p_b1;
					if let (Some(pa_proj), Some(pb_proj)) = (
						try_normalize_vec3(pw_a - u_avg * pw_a.dot(u_avg)),
						try_normalize_vec3(pw_b - u_avg * pw_b.dot(u_avg)),
					) {
						let twist_angle = pa_proj
							.cross(pb_proj)
							.dot(u_avg)
							.atan2(pa_proj.dot(pb_proj).clamp(-1.0, 1.0));
						let inv_ang = (*ctx.inv_i_a * u_avg).dot(u_avg) + (*ctx.inv_i_b * u_avg).dot(u_avg);
						if inv_ang > 1e-7 {
							let c = if twist_angle < *lower_twist_limit {
								(*lower_twist_limit - twist_angle) * 0.85
							} else if twist_angle > *upper_twist_limit {
								(*upper_twist_limit - twist_angle) * 0.85
							} else {
								0.0
							};
							if c.abs() > 1e-6 {
								let imp_t = u_avg * (c / inv_ang);
								apply_ngs_raw(
									ctx.pose_b,
									ctx.inv_i_b,
									ctx.inv_mass_b,
									ctx.mc_b,
									ctx.locked_b,
									ctx.dyn_b,
									Vec3::ZERO,
									imp_t,
								);
								apply_ngs_raw(
									ctx.pose_a,
									ctx.inv_i_a,
									ctx.inv_mass_a,
									ctx.mc_a,
									ctx.locked_a,
									ctx.dyn_a,
									Vec3::ZERO,
									-imp_t,
								);
							}
						}
					}
				}
			}
		}
		_ => {}
	}
}
