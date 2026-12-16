// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{
	JointNgsCtx, JointVelCtx, PrecomputedJoint, PrecomputedJointKind, PrecomputedSym3, build_point_effective_mass_k,
	quat_rot_error_b_to_target,
};
use crate::joint::{Joint, JointKind};
use crate::solver::types::{SolverBody, WARM_START_JOINT_FACTOR, apply_ngs_raw, apply_vel_raw, dir_inv_mass};
use baryon_math::{Vec3, fma, solve_sym3, try_normalize_vec3};

pub(super) fn precompute_linear(
	joint: &Joint,
	ba: &SolverBody,
	bb: &SolverBody,
	r_a: Vec3,
	r_b: Vec3,
	dt: f32,
) -> PrecomputedJointKind {
	match &joint.kind {
		JointKind::Distance {
			target_distance,
			stiffness,
			damping,
			..
		} => {
			let delta = (ba.pose.position + r_a) - (bb.pose.position + r_b);
			let dist = delta.length();
			if dist < 1e-6 {
				return PrecomputedJointKind::None;
			}
			let u = delta / dist;
			let r_a_u = r_a.cross(u);
			let r_b_u = r_b.cross(u);
			let inv_sum = dir_inv_mass(ba.inv_mass_vec, u)
				+ dir_inv_mass(bb.inv_mass_vec, u)
				+ (ba.inv_inertia * r_a_u).dot(r_a_u)
				+ (bb.inv_inertia * r_b_u).dot(r_b_u);
			if inv_sum < 1e-12 {
				return PrecomputedJointKind::None;
			}
			let (bias, damp_scale) = if *stiffness >= 0.99 {
				(0.0, 1.0)
			} else {
				(
					(0.2 / dt) * (dist - *target_distance) * stiffness.clamp(0.0, 1.0),
					fma(damping.clamp(0.0, 1.0), -0.05, 1.0).max(0.5),
				)
			};
			PrecomputedJointKind::Distance {
				u,
				inv_sum,
				bias,
				damp_scale,
			}
		}
		JointKind::BallSocket { .. } => {
			let k = build_point_effective_mass_k(
				ba.inv_mass_vec,
				ba.inv_inertia,
				r_a,
				bb.inv_mass_vec,
				bb.inv_inertia,
				r_b,
			);
			PrecomputedJointKind::BallSocket {
				k_lin: PrecomputedSym3::new(k),
			}
		}
		JointKind::Fixed { .. } => {
			let k_lin = build_point_effective_mass_k(
				ba.inv_mass_vec,
				ba.inv_inertia,
				r_a,
				bb.inv_mass_vec,
				bb.inv_inertia,
				r_b,
			);
			let k_ang = (ba.inv_inertia + bb.inv_inertia).to_mat3();
			PrecomputedJointKind::Fixed {
				k_lin: PrecomputedSym3::new(k_lin),
				k_ang: PrecomputedSym3::new(k_ang),
			}
		}
		JointKind::Spring {
			rest_length,
			stiffness,
			damping,
			bias_factor,
			gamma,
			..
		} => {
			if *stiffness <= 0.0 && *damping <= 0.0 {
				return PrecomputedJointKind::None;
			}
			let delta = (bb.pose.position + r_b) - (ba.pose.position + r_a);
			let dist = delta.length();
			if dist < 1e-6 {
				return PrecomputedJointKind::None;
			}
			let u = delta / dist;
			let r_a_u = r_a.cross(u);
			let r_b_u = r_b.cross(u);
			let inv_sum = dir_inv_mass(ba.inv_mass_vec, u)
				+ dir_inv_mass(bb.inv_mass_vec, u)
				+ (ba.inv_inertia * r_a_u).dot(r_a_u)
				+ (bb.inv_inertia * r_b_u).dot(r_b_u);
			let eff_mass = inv_sum + *gamma;
			if eff_mass < 1e-12 {
				return PrecomputedJointKind::None;
			}
			let bias = (*bias_factor / dt) * (dist - *rest_length);
			PrecomputedJointKind::Spring { u, eff_mass, bias }
		}
		JointKind::Rope {
			max_length,
			stiffness,
			gamma,
			bias_factor,
			..
		} => {
			let delta = (bb.pose.position + r_b) - (ba.pose.position + r_a);
			let dist = delta.length();
			if dist < *max_length || dist < 1e-6 {
				return PrecomputedJointKind::None;
			}
			let u = delta / dist;
			let pos_err = dist - *max_length;
			let r_a_u = r_a.cross(u);
			let r_b_u = r_b.cross(u);
			let inv_sum = dir_inv_mass(ba.inv_mass_vec, u)
				+ dir_inv_mass(bb.inv_mass_vec, u)
				+ (ba.inv_inertia * r_a_u).dot(r_a_u)
				+ (bb.inv_inertia * r_b_u).dot(r_b_u);
			if *stiffness > 0.0 {
				let eff_mass = inv_sum + *gamma;
				if eff_mass < 1e-12 {
					return PrecomputedJointKind::None;
				}
				let bias = (*bias_factor / dt) * pos_err;
				PrecomputedJointKind::Rope {
					u,
					inv_sum,
					eff_mass,
					bias,
				}
			} else {
				if inv_sum < 1e-12 {
					return PrecomputedJointKind::None;
				}
				let bias = (0.2 / dt) * pos_err;
				PrecomputedJointKind::Rope {
					u,
					inv_sum,
					eff_mass: 0.0,
					bias,
				}
			}
		}
		_ => PrecomputedJointKind::None,
	}
}

pub(super) fn warm_start_linear(
	kind: &mut JointKind,
	anchor_a: Vec3,
	anchor_b: Vec3,
	ctx: &mut JointVelCtx<'_>,
	dt: f32,
) {
	let r_a = ctx.pose_a.orientation * anchor_a;
	let r_b = ctx.pose_b.orientation * anchor_b;

	match kind {
		JointKind::Distance {
			accumulated_impulse, ..
		} => {
			*accumulated_impulse *= WARM_START_JOINT_FACTOR;
			if accumulated_impulse.abs() < 1e-6 {
				return;
			}
			let Some(u) = try_normalize_vec3((ctx.pose_a.position + r_a) - (ctx.pose_b.position + r_b)) else {
				return;
			};
			let imp = u * *accumulated_impulse;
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
		}
		JointKind::BallSocket { acc_impulse_linear } => {
			*acc_impulse_linear *= WARM_START_JOINT_FACTOR;
			if acc_impulse_linear.length_squared() < 1e-12 {
				return;
			}
			let imp = *acc_impulse_linear;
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
		}
		JointKind::Fixed {
			acc_impulse_linear,
			acc_impulse_angular,
			..
		} => {
			*acc_impulse_linear *= WARM_START_JOINT_FACTOR;
			*acc_impulse_angular *= WARM_START_JOINT_FACTOR;
			let lin = *acc_impulse_linear;
			let ang = *acc_impulse_angular;
			apply_vel_raw(
				ctx.va,
				ctx.wa,
				ctx.inv_mass_a,
				ctx.inv_i_a,
				ctx.dyn_a,
				lin,
				r_a.cross(lin) - ang,
			);
			apply_vel_raw(
				ctx.vb,
				ctx.wb,
				ctx.inv_mass_b,
				ctx.inv_i_b,
				ctx.dyn_b,
				-lin,
				-r_b.cross(lin) + ang,
			);
		}
		JointKind::Spring {
			stiffness,
			damping,
			gamma,
			bias_factor,
			accumulated_impulse,
			..
		} => {
			if dt > 0.0 {
				let k = stiffness.max(0.0);
				let c = damping.max(0.0);
				let denom = dt * fma(dt, k, c);
				if denom > 1e-12 {
					*gamma = denom.recip();
					*bias_factor = (dt * k) / fma(dt, k, c);
				} else {
					*gamma = 0.0;
					*bias_factor = 0.0;
					*accumulated_impulse = 0.0;
					return;
				}
			}
			*accumulated_impulse *= WARM_START_JOINT_FACTOR;
			if accumulated_impulse.abs() < 1e-6 {
				return;
			}
			let Some(u) = try_normalize_vec3((ctx.pose_b.position + r_b) - (ctx.pose_a.position + r_a)) else {
				return;
			};
			let imp = u * *accumulated_impulse;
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
				-r_a.cross(imp),
			);
		}
		JointKind::Rope {
			max_length,
			stiffness,
			damping,
			gamma,
			bias_factor,
			accumulated_impulse,
		} => {
			if dt > 0.0 && *stiffness > 0.0 {
				let k = stiffness.max(0.0);
				let c = damping.max(0.0);
				let denom = dt * fma(dt, k, c);
				if denom > 1e-12 {
					*gamma = denom.recip();
					*bias_factor = (dt * k) / fma(dt, k, c);
				} else {
					*gamma = 0.0;
					*bias_factor = 0.0;
				}
			} else {
				*gamma = 0.0;
				*bias_factor = 0.0;
			}
			let delta = (ctx.pose_b.position + r_b) - (ctx.pose_a.position + r_a);
			let dist = delta.length();
			if dist < *max_length || dist < 1e-6 {
				*accumulated_impulse = 0.0;
				return;
			}
			*accumulated_impulse = (*accumulated_impulse * WARM_START_JOINT_FACTOR).min(0.0);
			if accumulated_impulse.abs() < 1e-6 {
				return;
			}
			let u = delta / dist;
			let imp = u * *accumulated_impulse;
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
				-r_a.cross(imp),
			);
		}
		_ => {}
	}
}

pub(super) fn solve_velocity_linear(kind: &mut JointKind, pre: &PrecomputedJoint, ctx: &mut JointVelCtx<'_>) {
	let r_a = pre.r_a;
	let r_b = pre.r_b;

	match (kind, pre.kind) {
		(
			JointKind::Distance {
				stiffness,
				accumulated_impulse,
				..
			},
			PrecomputedJointKind::Distance {
				u,
				inv_sum,
				bias,
				damp_scale,
			},
		) => {
			let va_p = *ctx.va + ctx.wa.cross(r_a);
			let vb_p = *ctx.vb + ctx.wb.cross(r_b);
			let rel_vel = (va_p - vb_p).dot(u);
			let j = if *stiffness >= 0.99 {
				-rel_vel / inv_sum
			} else {
				((-rel_vel - bias) / inv_sum) * damp_scale
			};
			*accumulated_impulse += j;
			let imp = u * j;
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
		}
		(JointKind::BallSocket { acc_impulse_linear }, PrecomputedJointKind::BallSocket { k_lin }) => {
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
		}
		(
			JointKind::Fixed {
				acc_impulse_linear,
				acc_impulse_angular,
				..
			},
			PrecomputedJointKind::Fixed { k_lin, k_ang },
		) => {
			let va_p = *ctx.va + ctx.wa.cross(r_a);
			let vb_p = *ctx.vb + ctx.wb.cross(r_b);
			let imp_lin = k_lin.solve(-(va_p - vb_p));
			*acc_impulse_linear += imp_lin;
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
			let imp_ang = k_ang.solve(-rel_w);
			*acc_impulse_angular += imp_ang;
			apply_vel_raw(
				ctx.va,
				ctx.wa,
				ctx.inv_mass_a,
				ctx.inv_i_a,
				ctx.dyn_a,
				Vec3::ZERO,
				-imp_ang,
			);
			apply_vel_raw(
				ctx.vb,
				ctx.wb,
				ctx.inv_mass_b,
				ctx.inv_i_b,
				ctx.dyn_b,
				Vec3::ZERO,
				imp_ang,
			);
		}
		(
			JointKind::Spring {
				stiffness,
				damping,
				gamma,
				accumulated_impulse,
				..
			},
			PrecomputedJointKind::Spring { u, eff_mass, bias },
		) => {
			if *stiffness <= 0.0 && *damping <= 0.0 {
				*accumulated_impulse = 0.0;
				return;
			}
			let va_p = *ctx.va + ctx.wa.cross(r_a);
			let vb_p = *ctx.vb + ctx.wb.cross(r_b);
			let rel_speed = (vb_p - va_p).dot(u);
			let d_lam = -fma(*gamma, *accumulated_impulse, rel_speed + bias) / eff_mass;
			*accumulated_impulse += d_lam;
			let imp = u * d_lam;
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
				-r_a.cross(imp),
			);
		}
		(
			JointKind::Spring {
				stiffness,
				damping,
				accumulated_impulse,
				..
			},
			PrecomputedJointKind::None,
		) => {
			if *stiffness <= 0.0 && *damping <= 0.0 {
				*accumulated_impulse = 0.0;
			}
		}
		(
			JointKind::Rope {
				stiffness,
				gamma,
				accumulated_impulse,
				..
			},
			PrecomputedJointKind::Rope {
				u,
				inv_sum,
				eff_mass,
				bias,
			},
		) => {
			let va_p = *ctx.va + ctx.wa.cross(r_a);
			let vb_p = *ctx.vb + ctx.wb.cross(r_b);
			let rel_speed = (vb_p - va_p).dot(u);
			let raw_d_lam = if *stiffness > 0.0 {
				-fma(*gamma, *accumulated_impulse, rel_speed + bias) / eff_mass
			} else {
				-(rel_speed + bias) / inv_sum
			};
			let old = *accumulated_impulse;
			let new = (old + raw_d_lam).min(0.0);
			let d_lam = new - old;
			*accumulated_impulse = new;
			if d_lam.abs() < 1e-9 {
				return;
			}
			let imp = u * d_lam;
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
				-r_a.cross(imp),
			);
		}
		_ => {}
	}
}

pub(super) fn solve_position_ngs_linear(kind: &JointKind, anchor_a: Vec3, anchor_b: Vec3, ctx: &mut JointNgsCtx<'_>) {
	let r_a = ctx.pose_a.orientation * anchor_a;
	let r_b = ctx.pose_b.orientation * anchor_b;

	match kind {
		JointKind::Distance {
			target_distance,
			stiffness,
			..
		} => {
			if *stiffness < 0.99 {
				return;
			}
			let delta = (ctx.pose_a.position + r_a) - (ctx.pose_b.position + r_b);
			let dist = delta.length();
			if dist < 1e-6 {
				return;
			}
			let pos_err = dist - *target_distance;
			if pos_err.abs() < 1e-6 {
				return;
			}
			let u = delta / dist;
			let r_a_u = r_a.cross(u);
			let r_b_u = r_b.cross(u);
			let inv_sum = dir_inv_mass(ctx.inv_mass_a, u)
				+ dir_inv_mass(ctx.inv_mass_b, u)
				+ (*ctx.inv_i_a * r_a_u).dot(r_a_u)
				+ (*ctx.inv_i_b * r_b_u).dot(r_b_u);
			if inv_sum < 1e-12 {
				return;
			}
			let imp = u * ((-pos_err * 0.85) / inv_sum);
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
		}
		JointKind::BallSocket { .. } => {
			let pos_err = (ctx.pose_a.position + r_a) - (ctx.pose_b.position + r_b);
			if pos_err.length_squared() < 1e-12 {
				return;
			}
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
		}
		JointKind::Fixed {
			initial_rel_orientation,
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

			let rot_err =
				quat_rot_error_b_to_target(ctx.pose_a.orientation, *initial_rel_orientation, ctx.pose_b.orientation);
			let k_ang = (*ctx.inv_i_a + *ctx.inv_i_b).to_mat3();
			let imp_ang = solve_sym3(k_ang, rot_err * 0.85);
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
		JointKind::Rope {
			max_length, stiffness, ..
		} => {
			if *stiffness > 0.0 {
				return;
			}
			let delta = (ctx.pose_b.position + r_b) - (ctx.pose_a.position + r_a);
			let dist = delta.length();
			if dist <= *max_length + 1e-5 || dist < 1e-6 {
				return;
			}
			let pos_err = dist - *max_length;
			let u = delta / dist;
			let r_a_u = r_a.cross(u);
			let r_b_u = r_b.cross(u);
			let inv_sum = dir_inv_mass(ctx.inv_mass_a, u)
				+ dir_inv_mass(ctx.inv_mass_b, u)
				+ (*ctx.inv_i_a * r_a_u).dot(r_a_u)
				+ (*ctx.inv_i_b * r_b_u).dot(r_b_u);
			if inv_sum < 1e-12 {
				return;
			}
			let imp = u * ((-pos_err * 0.85) / inv_sum);
			apply_ngs_raw(
				ctx.pose_b,
				ctx.inv_i_b,
				ctx.inv_mass_b,
				ctx.mc_b,
				ctx.locked_b,
				ctx.dyn_b,
				imp,
				r_b.cross(imp),
			);
			apply_ngs_raw(
				ctx.pose_a,
				ctx.inv_i_a,
				ctx.inv_mass_a,
				ctx.mc_a,
				ctx.locked_a,
				ctx.dyn_a,
				-imp,
				-r_a.cross(imp),
			);
		}
		_ => {}
	}
}
