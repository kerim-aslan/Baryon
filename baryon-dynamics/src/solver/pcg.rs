use super::joint::build_point_effective_mass_k;
use super::types::{apply_dir_impulse, dir_inv_mass, PcgScratch, SolverBody};
use crate::joint::{Joint, JointKind};
use baryon_core::{try_inverse_mat3, JointHandle};
use glam::{Mat3, Vec3};

pub(super) fn solve_ball_socket_velocity_pcg(
    joints: &mut [(JointHandle, Joint)],
    joint_indices: &[(usize, usize)],
    bodies: &mut [SolverBody],
    scratch: &mut PcgScratch,
) {
    struct PcgBs {
        j_idx: usize,
        ia: usize,
        ib: usize,
        r_a: Vec3,
        r_b: Vec3,
        k_mat: Mat3,
        inv_k: Mat3,
    }
    let mut items = Vec::with_capacity(joints.len());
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
        let k_reg = k_mat + Mat3::from_diagonal(Vec3::splat(1e-7));
        if let Some(inv_k) = try_inverse_mat3(k_reg) {
            items.push(PcgBs {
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
    let m = items.len();
    if m == 0 {
        return;
    }

    scratch.lam_vec.resize(m, Vec3::ZERO);
    scratch.lam_vec.fill(Vec3::ZERO);
    scratch.res_vec.resize(m, Vec3::ZERO);
    scratch.z_vec.resize(m, Vec3::ZERO);
    scratch.p_vec.resize(m, Vec3::ZERO);
    scratch.q_vec.resize(m, Vec3::ZERO);

    let mut res_sq0 = 0.0_f64;
    let mut rz_old = 0.0_f64;

    for (i, item) in items.iter().enumerate() {
        let (ba, bb) = (&bodies[item.ia], &bodies[item.ib]);
        let va = ba.linear_velocity + ba.angular_velocity.cross(item.r_a);
        let vb = bb.linear_velocity + bb.angular_velocity.cross(item.r_b);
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
    scratch.f_acc.resize(n_bodies, Vec3::ZERO);
    scratch.tau_acc.resize(n_bodies, Vec3::ZERO);
    scratch.dv.resize(n_bodies, Vec3::ZERO);
    scratch.dw.resize(n_bodies, Vec3::ZERO);

    let max_iter = 96.min(m * 4 + 8);
    for _ in 0..max_iter {
        scratch.f_acc.fill(Vec3::ZERO);
        scratch.tau_acc.fill(Vec3::ZERO);
        for (i, item) in items.iter().enumerate() {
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
        for (i, item) in items.iter().enumerate() {
            let dva = scratch.dv[item.ia] + scratch.dw[item.ia].cross(item.r_a);
            let dvb = scratch.dv[item.ib] + scratch.dw[item.ib].cross(item.r_b);
            scratch.q_vec[i] = (dva - dvb) + (item.k_mat * scratch.p_vec[i]) * 1e-7;
            p_ap += scratch.p_vec[i]
                .as_dvec3()
                .dot(scratch.q_vec[i].as_dvec3());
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
        for (i, item) in items.iter().enumerate() {
            scratch.z_vec[i] = item.inv_k * scratch.res_vec[i];
            rz_new += scratch.res_vec[i]
                .as_dvec3()
                .dot(scratch.z_vec[i].as_dvec3());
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
    for (i, item) in items.iter().enumerate() {
        let li = scratch.lam_vec[i];
        scratch.f_acc[item.ia] += li;
        scratch.tau_acc[item.ia] += item.r_a.cross(li);
        scratch.f_acc[item.ib] -= li;
        scratch.tau_acc[item.ib] -= item.r_b.cross(li);
        if let JointKind::BallSocket { acc_impulse_linear } = &mut joints[item.j_idx].1.kind {
            *acc_impulse_linear += li;
        }
    }
    for (bi, b) in bodies.iter_mut().enumerate() {
        b.apply_vel(scratch.f_acc[bi], scratch.tau_acc[bi]);
    }
}

pub(super) fn solve_distance_velocity_pcg(
    joints: &mut [(JointHandle, Joint)],
    joint_indices: &[(usize, usize)],
    bodies: &mut [SolverBody],
    scratch: &mut PcgScratch,
) {
    struct PcgDist {
        j_idx: usize,
        ia: usize,
        ib: usize,
        r_a: Vec3,
        r_b: Vec3,
        u: Vec3,
        k_diag: f32,
        inv_k_diag: f32,
    }
    let mut items = Vec::with_capacity(joints.len());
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
        if k_diag > 1e-7 {
            items.push(PcgDist {
                j_idx,
                ia,
                ib,
                r_a,
                r_b,
                u,
                k_diag,
                inv_k_diag: 1.0 / (k_diag + 1e-7),
            });
        }
    }
    let m = items.len();
    if m == 0 {
        return;
    }

    scratch.lam_s.resize(m, 0.0);
    scratch.lam_s.fill(0.0);
    scratch.res_s.resize(m, 0.0);
    scratch.z_s.resize(m, 0.0);
    scratch.p_s.resize(m, 0.0);
    scratch.q_s.resize(m, 0.0);

    let mut res_sq0 = 0.0_f64;
    let mut rz_old = 0.0_f64;

    for (i, item) in items.iter().enumerate() {
        let (ba, bb) = (&bodies[item.ia], &bodies[item.ib]);
        let va = ba.linear_velocity + ba.angular_velocity.cross(item.r_a);
        let vb = bb.linear_velocity + bb.angular_velocity.cross(item.r_b);
        let rhs = -(va - vb).dot(item.u);
        scratch.res_s[i] = rhs;
        res_sq0 += (rhs as f64) * (rhs as f64);
        scratch.z_s[i] = item.inv_k_diag * rhs;
        scratch.p_s[i] = scratch.z_s[i];
        rz_old += (rhs as f64) * (scratch.z_s[i] as f64);
    }

    if res_sq0 < 1e-12 || rz_old <= 1e-18 {
        return;
    }

    let n_bodies = bodies.len();
    scratch.f_acc.resize(n_bodies, Vec3::ZERO);
    scratch.tau_acc.resize(n_bodies, Vec3::ZERO);
    scratch.dv.resize(n_bodies, Vec3::ZERO);
    scratch.dw.resize(n_bodies, Vec3::ZERO);

    let max_iter = 96.min(m * 3 + 8);
    for _ in 0..max_iter {
        scratch.f_acc.fill(Vec3::ZERO);
        scratch.tau_acc.fill(Vec3::ZERO);
        for (i, item) in items.iter().enumerate() {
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
        for (i, item) in items.iter().enumerate() {
            let dva = scratch.dv[item.ia] + scratch.dw[item.ia].cross(item.r_a);
            let dvb = scratch.dv[item.ib] + scratch.dw[item.ib].cross(item.r_b);
            scratch.q_s[i] = (dva - dvb).dot(item.u) + (item.k_diag * scratch.p_s[i]) * 1e-7;
            p_ap += (scratch.p_s[i] as f64) * (scratch.q_s[i] as f64);
        }
        if p_ap <= 1e-18 {
            break;
        }
        let alpha = (rz_old / p_ap) as f32;
        let mut res_sq = 0.0_f64;
        for i in 0..m {
            scratch.lam_s[i] += scratch.p_s[i] * alpha;
            scratch.res_s[i] -= scratch.q_s[i] * alpha;
            res_sq += (scratch.res_s[i] as f64) * (scratch.res_s[i] as f64);
        }
        if res_sq < 1e-12 {
            break;
        }
        let mut rz_new = 0.0_f64;
        for (i, item) in items.iter().enumerate() {
            scratch.z_s[i] = item.inv_k_diag * scratch.res_s[i];
            rz_new += (scratch.res_s[i] as f64) * (scratch.z_s[i] as f64);
        }
        if rz_new <= 1e-18 {
            break;
        }
        let beta = (rz_new / rz_old) as f32;
        for i in 0..m {
            scratch.p_s[i] = scratch.z_s[i] + scratch.p_s[i] * beta;
        }
        rz_old = rz_new;
    }

    scratch.f_acc.fill(Vec3::ZERO);
    scratch.tau_acc.fill(Vec3::ZERO);
    for (i, item) in items.iter().enumerate() {
        let imp = item.u * scratch.lam_s[i];
        scratch.f_acc[item.ia] += imp;
        scratch.tau_acc[item.ia] += item.r_a.cross(imp);
        scratch.f_acc[item.ib] -= imp;
        scratch.tau_acc[item.ib] -= item.r_b.cross(imp);
        if let JointKind::Distance {
            accumulated_impulse,
            ..
        } = &mut joints[item.j_idx].1.kind
        {
            *accumulated_impulse += scratch.lam_s[i];
        }
    }
    for (bi, b) in bodies.iter_mut().enumerate() {
        b.apply_vel(scratch.f_acc[bi], scratch.tau_acc[bi]);
    }
}

pub(super) fn solve_ball_socket_position_pcg(
    joints: &[(JointHandle, Joint)],
    joint_indices: &[(usize, usize)],
    bodies: &mut [SolverBody],
    scratch: &mut PcgScratch,
) {
    struct PcgBsNgs {
        ia: usize,
        ib: usize,
        r_a: Vec3,
        r_b: Vec3,
        pos_error: Vec3,
        k_mat: Mat3,
        inv_k: Mat3,
    }
    let mut items = Vec::with_capacity(joints.len());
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
        let k_reg = k_mat + Mat3::from_diagonal(Vec3::splat(1e-7));
        if let Some(inv_k) = try_inverse_mat3(k_reg) {
            items.push(PcgBsNgs {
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
    let m = items.len();
    if m == 0 {
        return;
    }

    scratch.lam_vec.resize(m, Vec3::ZERO);
    scratch.lam_vec.fill(Vec3::ZERO);
    scratch.res_vec.resize(m, Vec3::ZERO);
    scratch.z_vec.resize(m, Vec3::ZERO);
    scratch.p_vec.resize(m, Vec3::ZERO);
    scratch.q_vec.resize(m, Vec3::ZERO);

    let mut res_sq0 = 0.0_f64;
    let mut rz_old = 0.0_f64;
    for (i, item) in items.iter().enumerate() {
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
    scratch.f_acc.resize(n_bodies, Vec3::ZERO);
    scratch.tau_acc.resize(n_bodies, Vec3::ZERO);
    scratch.dv.resize(n_bodies, Vec3::ZERO);
    scratch.dw.resize(n_bodies, Vec3::ZERO);

    let max_iter = 96.min(m * 4 + 8);
    for _ in 0..max_iter {
        scratch.f_acc.fill(Vec3::ZERO);
        scratch.tau_acc.fill(Vec3::ZERO);
        for (i, item) in items.iter().enumerate() {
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
        for (i, item) in items.iter().enumerate() {
            let dva = scratch.dv[item.ia] + scratch.dw[item.ia].cross(item.r_a);
            let dvb = scratch.dv[item.ib] + scratch.dw[item.ib].cross(item.r_b);
            scratch.q_vec[i] = (dva - dvb) + (item.k_mat * scratch.p_vec[i]) * 1e-7;
            p_ap += scratch.p_vec[i]
                .as_dvec3()
                .dot(scratch.q_vec[i].as_dvec3());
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
        for (i, item) in items.iter().enumerate() {
            scratch.z_vec[i] = item.inv_k * scratch.res_vec[i];
            rz_new += scratch.res_vec[i]
                .as_dvec3()
                .dot(scratch.z_vec[i].as_dvec3());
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
    for (i, item) in items.iter().enumerate() {
        let li = scratch.lam_vec[i];
        scratch.f_acc[item.ia] += li;
        scratch.tau_acc[item.ia] += item.r_a.cross(li);
        scratch.f_acc[item.ib] -= li;
        scratch.tau_acc[item.ib] -= item.r_b.cross(li);
    }
    for (bi, b) in bodies.iter_mut().enumerate() {
        b.apply_ngs(scratch.f_acc[bi], scratch.tau_acc[bi]);
    }
}

pub(super) fn solve_distance_position_pcg(
    joints: &[(JointHandle, Joint)],
    joint_indices: &[(usize, usize)],
    bodies: &mut [SolverBody],
    scratch: &mut PcgScratch,
) {
    struct PcgDistNgs {
        ia: usize,
        ib: usize,
        r_a: Vec3,
        r_b: Vec3,
        u: Vec3,
        pos_error: f32,
        k_diag: f32,
        inv_k_diag: f32,
    }
    let mut items = Vec::with_capacity(joints.len());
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
        if k_diag > 1e-7 {
            items.push(PcgDistNgs {
                ia,
                ib,
                r_a,
                r_b,
                u,
                pos_error: dist - target_distance,
                k_diag,
                inv_k_diag: 1.0 / (k_diag + 1e-7),
            });
        }
    }
    let m = items.len();
    if m == 0 {
        return;
    }

    scratch.lam_s.resize(m, 0.0);
    scratch.lam_s.fill(0.0);
    scratch.res_s.resize(m, 0.0);
    scratch.z_s.resize(m, 0.0);
    scratch.p_s.resize(m, 0.0);
    scratch.q_s.resize(m, 0.0);

    let mut res_sq0 = 0.0_f64;
    let mut rz_old = 0.0_f64;
    for (i, item) in items.iter().enumerate() {
        let rhs = -item.pos_error * 0.85;
        scratch.res_s[i] = rhs;
        res_sq0 += (rhs as f64) * (rhs as f64);
        scratch.z_s[i] = item.inv_k_diag * rhs;
        scratch.p_s[i] = scratch.z_s[i];
        rz_old += (rhs as f64) * (scratch.z_s[i] as f64);
    }
    if res_sq0 < 1e-12 || rz_old <= 1e-18 {
        return;
    }

    let n_bodies = bodies.len();
    scratch.f_acc.resize(n_bodies, Vec3::ZERO);
    scratch.tau_acc.resize(n_bodies, Vec3::ZERO);
    scratch.dv.resize(n_bodies, Vec3::ZERO);
    scratch.dw.resize(n_bodies, Vec3::ZERO);

    let max_iter = 96.min(m * 3 + 8);
    for _ in 0..max_iter {
        scratch.f_acc.fill(Vec3::ZERO);
        scratch.tau_acc.fill(Vec3::ZERO);
        for (i, item) in items.iter().enumerate() {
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
        for (i, item) in items.iter().enumerate() {
            let dva = scratch.dv[item.ia] + scratch.dw[item.ia].cross(item.r_a);
            let dvb = scratch.dv[item.ib] + scratch.dw[item.ib].cross(item.r_b);
            scratch.q_s[i] = (dva - dvb).dot(item.u) + (item.k_diag * scratch.p_s[i]) * 1e-7;
            p_ap += (scratch.p_s[i] as f64) * (scratch.q_s[i] as f64);
        }
        if p_ap <= 1e-18 {
            break;
        }
        let alpha = (rz_old / p_ap) as f32;
        let mut res_sq = 0.0_f64;
        for i in 0..m {
            scratch.lam_s[i] += scratch.p_s[i] * alpha;
            scratch.res_s[i] -= scratch.q_s[i] * alpha;
            res_sq += (scratch.res_s[i] as f64) * (scratch.res_s[i] as f64);
        }
        if res_sq < 1e-12 {
            break;
        }
        let mut rz_new = 0.0_f64;
        for (i, item) in items.iter().enumerate() {
            scratch.z_s[i] = item.inv_k_diag * scratch.res_s[i];
            rz_new += (scratch.res_s[i] as f64) * (scratch.z_s[i] as f64);
        }
        if rz_new <= 1e-18 {
            break;
        }
        let beta = (rz_new / rz_old) as f32;
        for i in 0..m {
            scratch.p_s[i] = scratch.z_s[i] + scratch.p_s[i] * beta;
        }
        rz_old = rz_new;
    }

    scratch.f_acc.fill(Vec3::ZERO);
    scratch.tau_acc.fill(Vec3::ZERO);
    for (i, item) in items.iter().enumerate() {
        let imp = item.u * scratch.lam_s[i];
        scratch.f_acc[item.ia] += imp;
        scratch.tau_acc[item.ia] += item.r_a.cross(imp);
        scratch.f_acc[item.ib] -= imp;
        scratch.tau_acc[item.ib] -= item.r_b.cross(imp);
    }
    for (bi, b) in bodies.iter_mut().enumerate() {
        b.apply_ngs(scratch.f_acc[bi], scratch.tau_acc[bi]);
    }
}
