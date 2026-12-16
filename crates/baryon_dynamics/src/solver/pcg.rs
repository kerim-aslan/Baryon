// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::joints::build_point_effective_mass_k;
use super::types::{
	PcgBsItem, PcgBsNgsItem, PcgDistItem, PcgDistNgsItem, PcgScratch, SolverBody, SolverVel, apply_dir_impulse,
	apply_vel_raw, dir_inv_mass,
};
use crate::joint::{Joint, JointKind};
use baryon_core::{BodyHandle, JointHandle, MassPropsCold};
use baryon_math::{Mat3, Vec3, try_inverse_mat3};

pub(super) fn prepare_ball_socket_velocity_pcg(
	joints: &[(JointHandle, Joint)],
	joint_indices: &[(usize, usize)],
	bodies: &[SolverBody],
	scratch: &mut PcgScratch,
) {
	scratch.bs_items.clear();
	for (j_idx, (_, j)) in joints.iter().enumerate() {
		if !j.common.is_enabled || j.common.is_broken {
			continue;
		}
		if !matches!(j.kind, JointKind::BallSocket { .. }) {
			continue;
		}
		let (ia, ib) = joint_indices[j_idx];
		let (ba, bb) = (&bodies[ia], &bodies[ib]);
		let r_a = ba.pose.orientation * j.common.local_anchor_a;
		let r_b = bb.pose.orientation * j.common.local_anchor_b;
		let k_mat = build_point_effective_mass_k(
			ba.inv_mass_vec,
			ba.inv_inertia,
			r_a,
			bb.inv_mass_vec,
			bb.inv_inertia,
			r_b,
		);
		let diag_scale = k_mat.x_axis.x.abs().max(k_mat.y_axis.y.abs()).max(k_mat.z_axis.z.abs());
		let reg = (diag_scale * 1e-6).max(1e-12);
		let k_reg = k_mat + Mat3::from_diagonal(Vec3::splat(reg));
		if let Some(inv_k) = try_inverse_mat3(k_reg) {
			scratch.bs_items.push(PcgBsItem {
				j_idx,
				ia,
				ib,
				r_a,
				r_b,
				k_mat,
				inv_k,
			});
		}
	}
}

pub(super) fn solve_ball_socket_velocity_pcg(
	joints: &mut [(JointHandle, Joint)],
	bodies: &[SolverBody],
	vels: &mut [SolverVel],
	scratch: &mut PcgScratch,
) {
	let m = scratch.bs_items.len();
	if m == 0 {
		return;
	}

	scratch.lam_vec.clear();
	scratch.lam_vec.resize(m, Vec3::ZERO);
	scratch.res_vec.clear();
	scratch.res_vec.resize(m, Vec3::ZERO);
	scratch.z_vec.clear();
	scratch.z_vec.resize(m, Vec3::ZERO);
	scratch.p_vec.clear();
	scratch.p_vec.resize(m, Vec3::ZERO);
	scratch.q_vec.clear();
	scratch.q_vec.resize(m, Vec3::ZERO);

	let mut res_sq0 = 0.0_f64;
	let mut rz_old = 0.0_f64;

	for (i, item) in scratch.bs_items.iter().enumerate() {
		let (va_s, vb_s) = (&vels[item.ia], &vels[item.ib]);
		let va = va_s.linear + va_s.angular.cross(item.r_a);
		let vb = vb_s.linear + vb_s.angular.cross(item.r_b);
		let rhs = -(va - vb);
		scratch.res_vec[i] = rhs;
		res_sq0 += rhs.as_dvec3().length_squared();
		scratch.z_vec[i] = item.inv_k * rhs;
		scratch.p_vec[i] = scratch.z_vec[i];
		rz_old += rhs.as_dvec3().dot(scratch.z_vec[i].as_dvec3());
	}

	if res_sq0 < 1e-12 || rz_old <= 1e-18 {
		return;
	}

	let n_bodies = bodies.len();
	scratch.f_acc.clear();
	scratch.f_acc.resize(n_bodies, Vec3::ZERO);
	scratch.tau_acc.clear();
	scratch.tau_acc.resize(n_bodies, Vec3::ZERO);
	scratch.dv.clear();
	scratch.dv.resize(n_bodies, Vec3::ZERO);
	scratch.dw.clear();
	scratch.dw.resize(n_bodies, Vec3::ZERO);

	let max_iter = 96.min(m * 4 + 8);
	for _ in 0..max_iter {
		scratch.f_acc.fill(Vec3::ZERO);
		scratch.tau_acc.fill(Vec3::ZERO);
		for (i, item) in scratch.bs_items.iter().enumerate() {
			let pi = scratch.p_vec[i];
			scratch.f_acc[item.ia] += pi;
			scratch.tau_acc[item.ia] += item.r_a.cross(pi);
			scratch.f_acc[item.ib] -= pi;
			scratch.tau_acc[item.ib] -= item.r_b.cross(pi);
		}
		for (bi, b) in bodies.iter().enumerate() {
			if b.is_dynamic {
				scratch.dv[bi] = apply_dir_impulse(scratch.f_acc[bi], b.inv_mass_vec);
				scratch.dw[bi] = b.inv_inertia * scratch.tau_acc[bi];
			} else {
				scratch.dv[bi] = Vec3::ZERO;
				scratch.dw[bi] = Vec3::ZERO;
			}
		}
		let mut p_ap = 0.0_f64;
		for (i, item) in scratch.bs_items.iter().enumerate() {
			let dva = scratch.dv[item.ia] + scratch.dw[item.ia].cross(item.r_a);
			let dvb = scratch.dv[item.ib] + scratch.dw[item.ib].cross(item.r_b);
			scratch.q_vec[i] = (dva - dvb) + (item.k_mat * scratch.p_vec[i]) * 1e-7;
			p_ap += scratch.p_vec[i].as_dvec3().dot(scratch.q_vec[i].as_dvec3());
		}
		if p_ap <= 1e-18 {
			break;
		}
		let alpha = (rz_old / p_ap) as f32;
		let mut res_sq = 0.0_f64;
		for i in 0..m {
			scratch.lam_vec[i] += scratch.p_vec[i] * alpha;
			scratch.res_vec[i] -= scratch.q_vec[i] * alpha;
			res_sq += scratch.res_vec[i].as_dvec3().length_squared();
		}
		if res_sq < 1e-12 {
			break;
		}
		let mut rz_new = 0.0_f64;
		for (i, item) in scratch.bs_items.iter().enumerate() {
			scratch.z_vec[i] = item.inv_k * scratch.res_vec[i];
			rz_new += scratch.res_vec[i].as_dvec3().dot(scratch.z_vec[i].as_dvec3());
		}
		if rz_new <= 1e-18 {
			break;
		}
		let beta = (rz_new / rz_old) as f32;
		for i in 0..m {
			scratch.p_vec[i] = scratch.z_vec[i] + scratch.p_vec[i] * beta;
		}
		rz_old = rz_new;
	}

	scratch.f_acc.fill(Vec3::ZERO);
	scratch.tau_acc.fill(Vec3::ZERO);
	for (i, item) in scratch.bs_items.iter().enumerate() {
		let li = scratch.lam_vec[i];
		scratch.f_acc[item.ia] += li;
		scratch.tau_acc[item.ia] += item.r_a.cross(li);
		scratch.f_acc[item.ib] -= li;
		scratch.tau_acc[item.ib] -= item.r_b.cross(li);
		if let JointKind::BallSocket { acc_impulse_linear } = &mut joints[item.j_idx].1.kind {
			*acc_impulse_linear += li;
		}
	}
	for (bi, (b, v)) in bodies.iter().zip(vels.iter_mut()).enumerate() {
		apply_vel_raw(
			&mut v.linear,
			&mut v.angular,
			b.inv_mass_vec,
			b.inv_inertia,
			b.is_dynamic,
			scratch.f_acc[bi],
			scratch.tau_acc[bi],
		);
	}
}

pub(super) fn prepare_distance_velocity_pcg(
	joints: &[(JointHandle, Joint)],
	joint_indices: &[(usize, usize)],
	bodies: &[SolverBody],
	scratch: &mut PcgScratch,
) {
	scratch.dist_items.clear();
	for (j_idx, (_, j)) in joints.iter().enumerate() {
		if !j.common.is_enabled || j.common.is_broken {
			continue;
		}
		let JointKind::Distance { stiffness, .. } = j.kind else {
			continue;
		};
		if stiffness < 0.99 {
			continue;
		}
		let (ia, ib) = joint_indices[j_idx];
		let (ba, bb) = (&bodies[ia], &bodies[ib]);
		let r_a = ba.pose.orientation * j.common.local_anchor_a;
		let r_b = bb.pose.orientation * j.common.local_anchor_b;
		let delta = (ba.pose.position + r_a) - (bb.pose.position + r_b);
		let dist = delta.length();
		if dist < 1e-6 {
			continue;
		}
		let u = delta / dist;
		let r_a_u = r_a.cross(u);
		let r_b_u = r_b.cross(u);
		let k_diag = dir_inv_mass(ba.inv_mass_vec, u)
			+ dir_inv_mass(bb.inv_mass_vec, u)
			+ (ba.inv_inertia * r_a_u).dot(r_a_u)
			+ (bb.inv_inertia * r_b_u).dot(r_b_u);
		if k_diag > 1e-12 {
			scratch.dist_items.push(PcgDistItem {
				j_idx,
				ia,
				ib,
				r_a,
				r_b,
				u,
				k_diag,
				inv_k_diag: (k_diag * (1.0 + 1e-7)).recip(),
			});
		}
	}
}

pub(super) fn solve_distance_velocity_pcg(
	joints: &mut [(JointHandle, Joint)],
	bodies: &[SolverBody],
	vels: &mut [SolverVel],
	scratch: &mut PcgScratch,
) {
	let m = scratch.dist_items.len();
	if m == 0 {
		return;
	}

	scratch.lam_s.clear();
	scratch.lam_s.resize(m, 0.0);
	scratch.res_s.clear();
	scratch.res_s.resize(m, 0.0);
	scratch.z_s.clear();
	scratch.z_s.resize(m, 0.0);
	scratch.p_s.clear();
	scratch.p_s.resize(m, 0.0);
	scratch.q_s.clear();
	scratch.q_s.resize(m, 0.0);

	let mut res_sq0 = 0.0_f64;
	let mut rz_old = 0.0_f64;

	for (i, item) in scratch.dist_items.iter().enumerate() {
		let (va_s, vb_s) = (&vels[item.ia], &vels[item.ib]);
		let va = va_s.linear + va_s.angular.cross(item.r_a);
		let vb = vb_s.linear + vb_s.angular.cross(item.r_b);
		let rhs = -(va - vb).dot(item.u);
		scratch.res_s[i] = rhs;
		res_sq0 += f64::from(rhs) * f64::from(rhs);
		scratch.z_s[i] = item.inv_k_diag * rhs;
		scratch.p_s[i] = scratch.z_s[i];
		rz_old += f64::from(rhs) * f64::from(scratch.z_s[i]);
	}

	if res_sq0 < 1e-12 || rz_old <= 1e-18 {
		return;
	}

	let n_bodies = bodies.len();
	scratch.f_acc.clear();
	scratch.f_acc.resize(n_bodies, Vec3::ZERO);
	scratch.tau_acc.clear();
	scratch.tau_acc.resize(n_bodies, Vec3::ZERO);
	scratch.dv.clear();
	scratch.dv.resize(n_bodies, Vec3::ZERO);
	scratch.dw.clear();
	scratch.dw.resize(n_bodies, Vec3::ZERO);

	let max_iter = 96.min(m * 3 + 8);
	for _ in 0..max_iter {
		scratch.f_acc.fill(Vec3::ZERO);
		scratch.tau_acc.fill(Vec3::ZERO);
		for (i, item) in scratch.dist_items.iter().enumerate() {
			let imp = item.u * scratch.p_s[i];
			scratch.f_acc[item.ia] += imp;
			scratch.tau_acc[item.ia] += item.r_a.cross(imp);
			scratch.f_acc[item.ib] -= imp;
			scratch.tau_acc[item.ib] -= item.r_b.cross(imp);
		}
		for (bi, b) in bodies.iter().enumerate() {
			if b.is_dynamic {
				scratch.dv[bi] = apply_dir_impulse(scratch.f_acc[bi], b.inv_mass_vec);
				scratch.dw[bi] = b.inv_inertia * scratch.tau_acc[bi];
			} else {
				scratch.dv[bi] = Vec3::ZERO;
				scratch.dw[bi] = Vec3::ZERO;
			}
		}
		let mut p_ap = 0.0_f64;
		for (i, item) in scratch.dist_items.iter().enumerate() {
			let dva = scratch.dv[item.ia] + scratch.dw[item.ia].cross(item.r_a);
			let dvb = scratch.dv[item.ib] + scratch.dw[item.ib].cross(item.r_b);
			scratch.q_s[i] = (item.k_diag * scratch.p_s[i]) * 1e-7 + (dva - dvb).dot(item.u);
			p_ap += f64::from(scratch.p_s[i]) * f64::from(scratch.q_s[i]);
		}
		if p_ap <= 1e-18 {
			break;
		}
		let alpha = (rz_old / p_ap) as f32;
		let mut res_sq = 0.0_f64;
		for i in 0..m {
			scratch.lam_s[i] += scratch.p_s[i] * alpha;
			scratch.res_s[i] -= scratch.q_s[i] * alpha;
			res_sq += f64::from(scratch.res_s[i]) * f64::from(scratch.res_s[i]);
		}
		if res_sq < 1e-12 {
			break;
		}
		let mut rz_new = 0.0_f64;
		for (i, item) in scratch.dist_items.iter().enumerate() {
			scratch.z_s[i] = item.inv_k_diag * scratch.res_s[i];
			rz_new += f64::from(scratch.res_s[i]) * f64::from(scratch.z_s[i]);
		}
		if rz_new <= 1e-18 {
			break;
		}
		let beta = (rz_new / rz_old) as f32;
		for i in 0..m {
			scratch.p_s[i] = scratch.p_s[i] * beta + scratch.z_s[i];
		}
		rz_old = rz_new;
	}

	scratch.f_acc.fill(Vec3::ZERO);
	scratch.tau_acc.fill(Vec3::ZERO);
	for (i, item) in scratch.dist_items.iter().enumerate() {
		let imp = item.u * scratch.lam_s[i];
		scratch.f_acc[item.ia] += imp;
		scratch.tau_acc[item.ia] += item.r_a.cross(imp);
		scratch.f_acc[item.ib] -= imp;
		scratch.tau_acc[item.ib] -= item.r_b.cross(imp);
		if let JointKind::Distance {
			accumulated_impulse, ..
		} = &mut joints[item.j_idx].1.kind
		{
			*accumulated_impulse += scratch.lam_s[i];
		}
	}
	for (bi, (b, v)) in bodies.iter().zip(vels.iter_mut()).enumerate() {
		apply_vel_raw(
			&mut v.linear,
			&mut v.angular,
			b.inv_mass_vec,
			b.inv_inertia,
			b.is_dynamic,
			scratch.f_acc[bi],
			scratch.tau_acc[bi],
		);
	}
}

pub(super) fn solve_ball_socket_position_pcg(
	joints: &[(JointHandle, Joint)],
	joint_indices: &[(usize, usize)],
	bodies: &mut [SolverBody],
	body_sources: &[(BodyHandle, usize)],
	masses_cold: &[MassPropsCold],
	scratch: &mut PcgScratch,
) {
	scratch.bs_ngs_items.clear();
	for (j_idx, (_, j)) in joints.iter().enumerate() {
		if !j.common.is_enabled || j.common.is_broken {
			continue;
		}
		if !matches!(j.kind, JointKind::BallSocket { .. }) {
			continue;
		}
		let (ia, ib) = joint_indices[j_idx];
		let (ba, bb) = (&bodies[ia], &bodies[ib]);
		let r_a = ba.pose.orientation * j.common.local_anchor_a;
		let r_b = bb.pose.orientation * j.common.local_anchor_b;
		let pos_error = (ba.pose.position + r_a) - (bb.pose.position + r_b);
		let k_mat = build_point_effective_mass_k(
			ba.inv_mass_vec,
			ba.inv_inertia,
			r_a,
			bb.inv_mass_vec,
			bb.inv_inertia,
			r_b,
		);
		let diag_scale = k_mat.x_axis.x.abs().max(k_mat.y_axis.y.abs()).max(k_mat.z_axis.z.abs());
		let reg = (diag_scale * 1e-6).max(1e-12);
		let k_reg = k_mat + Mat3::from_diagonal(Vec3::splat(reg));
		if let Some(inv_k) = try_inverse_mat3(k_reg) {
			scratch.bs_ngs_items.push(PcgBsNgsItem {
				ia,
				ib,
				r_a,
				r_b,
				pos_error,
				k_mat,
				inv_k,
			});
		}
	}
	let m = scratch.bs_ngs_items.len();
	if m == 0 {
		return;
	}

	scratch.lam_vec.clear();
	scratch.lam_vec.resize(m, Vec3::ZERO);
	scratch.res_vec.clear();
	scratch.res_vec.resize(m, Vec3::ZERO);
	scratch.z_vec.clear();
	scratch.z_vec.resize(m, Vec3::ZERO);
	scratch.p_vec.clear();
	scratch.p_vec.resize(m, Vec3::ZERO);
	scratch.q_vec.clear();
	scratch.q_vec.resize(m, Vec3::ZERO);

	let mut res_sq0 = 0.0_f64;
	let mut rz_old = 0.0_f64;
	for (i, item) in scratch.bs_ngs_items.iter().enumerate() {
		let rhs = -item.pos_error * 0.85;
		scratch.res_vec[i] = rhs;
		res_sq0 += rhs.as_dvec3().length_squared();
		scratch.z_vec[i] = item.inv_k * rhs;
		scratch.p_vec[i] = scratch.z_vec[i];
		rz_old += rhs.as_dvec3().dot(scratch.z_vec[i].as_dvec3());
	}
	if res_sq0 < 1e-12 || rz_old <= 1e-18 {
		return;
	}

	let n_bodies = bodies.len();
	scratch.f_acc.clear();
	scratch.f_acc.resize(n_bodies, Vec3::ZERO);
	scratch.tau_acc.clear();
	scratch.tau_acc.resize(n_bodies, Vec3::ZERO);
	scratch.dv.clear();
	scratch.dv.resize(n_bodies, Vec3::ZERO);
	scratch.dw.clear();
	scratch.dw.resize(n_bodies, Vec3::ZERO);

	let max_iter = 96.min(m * 4 + 8);
	for _ in 0..max_iter {
		scratch.f_acc.fill(Vec3::ZERO);
		scratch.tau_acc.fill(Vec3::ZERO);
		for (i, item) in scratch.bs_ngs_items.iter().enumerate() {
			let pi = scratch.p_vec[i];
			scratch.f_acc[item.ia] += pi;
			scratch.tau_acc[item.ia] += item.r_a.cross(pi);
			scratch.f_acc[item.ib] -= pi;
			scratch.tau_acc[item.ib] -= item.r_b.cross(pi);
		}
		for (bi, b) in bodies.iter().enumerate() {
			if b.is_dynamic {
				scratch.dv[bi] = apply_dir_impulse(scratch.f_acc[bi], b.inv_mass_vec);
				scratch.dw[bi] = b.inv_inertia * scratch.tau_acc[bi];
			} else {
				scratch.dv[bi] = Vec3::ZERO;
				scratch.dw[bi] = Vec3::ZERO;
			}
		}
		let mut p_ap = 0.0_f64;
		for (i, item) in scratch.bs_ngs_items.iter().enumerate() {
			let dva = scratch.dv[item.ia] + scratch.dw[item.ia].cross(item.r_a);
			let dvb = scratch.dv[item.ib] + scratch.dw[item.ib].cross(item.r_b);
			scratch.q_vec[i] = (dva - dvb) + (item.k_mat * scratch.p_vec[i]) * 1e-7;
			p_ap += scratch.p_vec[i].as_dvec3().dot(scratch.q_vec[i].as_dvec3());
		}
		if p_ap <= 1e-18 {
			break;
		}
		let alpha = (rz_old / p_ap) as f32;
		let mut res_sq = 0.0_f64;
		for i in 0..m {
			scratch.lam_vec[i] += scratch.p_vec[i] * alpha;
			scratch.res_vec[i] -= scratch.q_vec[i] * alpha;
			res_sq += scratch.res_vec[i].as_dvec3().length_squared();
		}
		if res_sq < 1e-12 {
			break;
		}
		let mut rz_new = 0.0_f64;
		for (i, item) in scratch.bs_ngs_items.iter().enumerate() {
			scratch.z_vec[i] = item.inv_k * scratch.res_vec[i];
			rz_new += scratch.res_vec[i].as_dvec3().dot(scratch.z_vec[i].as_dvec3());
		}
		if rz_new <= 1e-18 {
			break;
		}
		let beta = (rz_new / rz_old) as f32;
		for i in 0..m {
			scratch.p_vec[i] = scratch.z_vec[i] + scratch.p_vec[i] * beta;
		}
		rz_old = rz_new;
	}

	scratch.f_acc.fill(Vec3::ZERO);
	scratch.tau_acc.fill(Vec3::ZERO);
	for (i, item) in scratch.bs_ngs_items.iter().enumerate() {
		let li = scratch.lam_vec[i];
		scratch.f_acc[item.ia] += li;
		scratch.tau_acc[item.ia] += item.r_a.cross(li);
		scratch.f_acc[item.ib] -= li;
		scratch.tau_acc[item.ib] -= item.r_b.cross(li);
	}
	for (bi, b) in bodies.iter_mut().enumerate() {
		b.apply_ngs(&masses_cold[body_sources[bi].1], scratch.f_acc[bi], scratch.tau_acc[bi]);
	}
}

pub(super) fn solve_distance_position_pcg(
	joints: &[(JointHandle, Joint)],
	joint_indices: &[(usize, usize)],
	bodies: &mut [SolverBody],
	body_sources: &[(BodyHandle, usize)],
	masses_cold: &[MassPropsCold],
	scratch: &mut PcgScratch,
) {
	scratch.dist_ngs_items.clear();
	for (j_idx, (_, j)) in joints.iter().enumerate() {
		if !j.common.is_enabled || j.common.is_broken {
			continue;
		}
		let JointKind::Distance {
			target_distance,
			stiffness,
			..
		} = j.kind
		else {
			continue;
		};
		if stiffness < 0.99 {
			continue;
		}
		let (ia, ib) = joint_indices[j_idx];
		let (ba, bb) = (&bodies[ia], &bodies[ib]);
		let r_a = ba.pose.orientation * j.common.local_anchor_a;
		let r_b = bb.pose.orientation * j.common.local_anchor_b;
		let delta = (ba.pose.position + r_a) - (bb.pose.position + r_b);
		let dist = delta.length();
		if dist < 1e-6 {
			continue;
		}
		let u = delta / dist;
		let r_a_u = r_a.cross(u);
		let r_b_u = r_b.cross(u);
		let k_diag = dir_inv_mass(ba.inv_mass_vec, u)
			+ dir_inv_mass(bb.inv_mass_vec, u)
			+ (ba.inv_inertia * r_a_u).dot(r_a_u)
			+ (bb.inv_inertia * r_b_u).dot(r_b_u);
		if k_diag > 1e-12 {
			scratch.dist_ngs_items.push(PcgDistNgsItem {
				ia,
				ib,
				r_a,
				r_b,
				u,
				pos_error: dist - target_distance,
				k_diag,
				inv_k_diag: (k_diag * (1.0 + 1e-7)).recip(),
			});
		}
	}
	let m = scratch.dist_ngs_items.len();
	if m == 0 {
		return;
	}

	scratch.lam_s.clear();
	scratch.lam_s.resize(m, 0.0);
	scratch.res_s.clear();
	scratch.res_s.resize(m, 0.0);
	scratch.z_s.clear();
	scratch.z_s.resize(m, 0.0);
	scratch.p_s.clear();
	scratch.p_s.resize(m, 0.0);
	scratch.q_s.clear();
	scratch.q_s.resize(m, 0.0);

	let mut res_sq0 = 0.0_f64;
	let mut rz_old = 0.0_f64;
	for (i, item) in scratch.dist_ngs_items.iter().enumerate() {
		let rhs = -item.pos_error * 0.85;
		scratch.res_s[i] = rhs;
		res_sq0 += f64::from(rhs) * f64::from(rhs);
		scratch.z_s[i] = item.inv_k_diag * rhs;
		scratch.p_s[i] = scratch.z_s[i];
		rz_old += f64::from(rhs) * f64::from(scratch.z_s[i]);
	}
	if res_sq0 < 1e-12 || rz_old <= 1e-18 {
		return;
	}

	let n_bodies = bodies.len();
	scratch.f_acc.clear();
	scratch.f_acc.resize(n_bodies, Vec3::ZERO);
	scratch.tau_acc.clear();
	scratch.tau_acc.resize(n_bodies, Vec3::ZERO);
	scratch.dv.clear();
	scratch.dv.resize(n_bodies, Vec3::ZERO);
	scratch.dw.clear();
	scratch.dw.resize(n_bodies, Vec3::ZERO);

	let max_iter = 96.min(m * 3 + 8);
	for _ in 0..max_iter {
		scratch.f_acc.fill(Vec3::ZERO);
		scratch.tau_acc.fill(Vec3::ZERO);
		for (i, item) in scratch.dist_ngs_items.iter().enumerate() {
			let imp = item.u * scratch.p_s[i];
			scratch.f_acc[item.ia] += imp;
			scratch.tau_acc[item.ia] += item.r_a.cross(imp);
			scratch.f_acc[item.ib] -= imp;
			scratch.tau_acc[item.ib] -= item.r_b.cross(imp);
		}
		for (bi, b) in bodies.iter().enumerate() {
			if b.is_dynamic {
				scratch.dv[bi] = apply_dir_impulse(scratch.f_acc[bi], b.inv_mass_vec);
				scratch.dw[bi] = b.inv_inertia * scratch.tau_acc[bi];
			} else {
				scratch.dv[bi] = Vec3::ZERO;
				scratch.dw[bi] = Vec3::ZERO;
			}
		}
		let mut p_ap = 0.0_f64;
		for (i, item) in scratch.dist_ngs_items.iter().enumerate() {
			let dva = scratch.dv[item.ia] + scratch.dw[item.ia].cross(item.r_a);
			let dvb = scratch.dv[item.ib] + scratch.dw[item.ib].cross(item.r_b);
			scratch.q_s[i] = (item.k_diag * scratch.p_s[i]) * 1e-7 + (dva - dvb).dot(item.u);
			p_ap += f64::from(scratch.p_s[i]) * f64::from(scratch.q_s[i]);
		}
		if p_ap <= 1e-18 {
			break;
		}
		let alpha = (rz_old / p_ap) as f32;
		let mut res_sq = 0.0_f64;
		for i in 0..m {
			scratch.lam_s[i] += scratch.p_s[i] * alpha;
			scratch.res_s[i] -= scratch.q_s[i] * alpha;
			res_sq += f64::from(scratch.res_s[i]) * f64::from(scratch.res_s[i]);
		}
		if res_sq < 1e-12 {
			break;
		}
		let mut rz_new = 0.0_f64;
		for (i, item) in scratch.dist_ngs_items.iter().enumerate() {
			scratch.z_s[i] = item.inv_k_diag * scratch.res_s[i];
			rz_new += f64::from(scratch.res_s[i]) * f64::from(scratch.z_s[i]);
		}
		if rz_new <= 1e-18 {
			break;
		}
		let beta = (rz_new / rz_old) as f32;
		for i in 0..m {
			scratch.p_s[i] = scratch.p_s[i] * beta + scratch.z_s[i];
		}
		rz_old = rz_new;
	}

	scratch.f_acc.fill(Vec3::ZERO);
	scratch.tau_acc.fill(Vec3::ZERO);
	for (i, item) in scratch.dist_ngs_items.iter().enumerate() {
		let imp = item.u * scratch.lam_s[i];
		scratch.f_acc[item.ia] += imp;
		scratch.tau_acc[item.ia] += item.r_a.cross(imp);
		scratch.f_acc[item.ib] -= imp;
		scratch.tau_acc[item.ib] -= item.r_b.cross(imp);
	}
	for (bi, b) in bodies.iter_mut().enumerate() {
		b.apply_ngs(&masses_cold[body_sources[bi].1], scratch.f_acc[bi], scratch.tau_acc[bi]);
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::joint::JointCommon;
	use baryon_core::{BodyHandle, BodyState, BodyType, MassProps, Material, Motion};
	use baryon_math::Pose;

	fn make_body(pos: Vec3, vel: Vec3, is_dynamic: bool) -> (SolverBody, SolverVel) {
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
		(
			SolverBody::from_hot(
				BodyHandle::default(),
				&Pose::from_position(pos),
				&mh,
				&Material::default(),
				&state,
			),
			SolverVel::from_motion_hot(&mot_h),
		)
	}

	fn ball_socket_joint(anchor_a: Vec3, anchor_b: Vec3) -> (JointHandle, Joint) {
		(
			JointHandle::default(),
			Joint {
				common: JointCommon::new(BodyHandle::default(), BodyHandle::default(), anchor_a, anchor_b),
				kind: JointKind::BallSocket {
					acc_impulse_linear: Vec3::ZERO,
				},
			},
		)
	}

	fn distance_joint(anchor_a: Vec3, anchor_b: Vec3, target_distance: f32) -> (JointHandle, Joint) {
		(
			JointHandle::default(),
			Joint {
				common: JointCommon::new(BodyHandle::default(), BodyHandle::default(), anchor_a, anchor_b),
				kind: JointKind::Distance {
					target_distance,
					stiffness: 1.0,
					damping: 0.0,
					accumulated_impulse: 0.0,
				},
			},
		)
	}

	#[test]
	fn pcg_ball_socket_velocity_and_position_converge_on_chain() {
		let (mut bodies, mut vels): (Vec<_>, Vec<_>) = [
			make_body(Vec3::ZERO, Vec3::ZERO, false),
			make_body(Vec3::new(0.0, -1.2, 0.0), Vec3::new(3.0, -4.0, 0.0), true),
			make_body(Vec3::new(0.0, -2.5, 0.0), Vec3::new(-2.0, -5.0, 0.0), true),
		]
		.into_iter()
		.unzip();
		let mut joints = vec![
			ball_socket_joint(Vec3::ZERO, Vec3::new(0.0, 0.5, 0.0)),
			ball_socket_joint(Vec3::new(0.0, -0.5, 0.0), Vec3::new(0.0, 0.5, 0.0)),
		];
		let indices = [(0usize, 1usize), (1usize, 2usize)];
		let mut scratch = PcgScratch::default();

		prepare_ball_socket_velocity_pcg(&joints, &indices, &bodies, &mut scratch);
		solve_ball_socket_velocity_pcg(&mut joints, &bodies, &mut vels, &mut scratch);
		let r1 = bodies[1].pose.orientation * Vec3::new(0.0, 0.5, 0.0);
		let v_anchor1 = vels[1].linear + vels[1].angular.cross(r1);
		assert!(v_anchor1.length() < 1e-2, "anchor 0 velocity error too high: {:?}", v_anchor1);

		let body_sources = [
			(BodyHandle::default(), 0),
			(BodyHandle::default(), 1),
			(BodyHandle::default(), 2),
		];
		let masses = [MassPropsCold::default(); 3];
		let err0_before = (bodies[0].pose.position - (bodies[1].pose.position + r1)).length();
		solve_ball_socket_position_pcg(&joints, &indices, &mut bodies, &body_sources, &masses, &mut scratch);
		let r1_after = bodies[1].pose.orientation * Vec3::new(0.0, 0.5, 0.0);
		let err0_after = (bodies[0].pose.position - (bodies[1].pose.position + r1_after)).length();
		assert!(err0_after < err0_before, "PCG position error did not decrease: {err0_before} -> {err0_after}");
		assert!(bodies.iter().all(|b| b.pose.position.is_finite()));
	}

	#[test]
	fn pcg_distance_velocity_and_position_converge_and_skip_disabled() {
		let (mut bodies, mut vels): (Vec<_>, Vec<_>) = [
			make_body(Vec3::ZERO, Vec3::ZERO, false),
			make_body(Vec3::new(0.0, -2.5, 0.0), Vec3::new(0.0, -6.0, 0.0), true),
		]
		.into_iter()
		.unzip();
		let mut joints = vec![distance_joint(Vec3::ZERO, Vec3::ZERO, 2.0)];
		let indices = [(0usize, 1usize)];
		let mut scratch = PcgScratch::default();

		prepare_distance_velocity_pcg(&joints, &indices, &bodies, &mut scratch);
		solve_distance_velocity_pcg(&mut joints, &bodies, &mut vels, &mut scratch);
		assert!(
			vels[1].linear.y.abs() < 1e-2,
			"radial velocity along rod should be eliminated, got {:?}",
			vels[1].linear
		);

		let body_sources = [(BodyHandle::default(), 0), (BodyHandle::default(), 1)];
		let masses = [MassPropsCold::default(); 2];
		let dist_before = (bodies[1].pose.position - bodies[0].pose.position).length();
		solve_distance_position_pcg(&joints, &indices, &mut bodies, &body_sources, &masses, &mut scratch);
		let dist_after = (bodies[1].pose.position - bodies[0].pose.position).length();
		assert!((dist_after - 2.0).abs() < (dist_before - 2.0).abs());

		joints[0].1.common.is_enabled = false;
		vels[1].linear = Vec3::new(0.0, -3.0, 0.0);
		prepare_distance_velocity_pcg(&joints, &indices, &bodies, &mut scratch);
		solve_distance_velocity_pcg(&mut joints, &bodies, &mut vels, &mut scratch);
		assert_eq!(vels[1].linear, Vec3::new(0.0, -3.0, 0.0));
	}
}
