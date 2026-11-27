use super::types::{
    apply_dir_impulse, apply_ngs_raw, apply_vel_raw, dir_inv_mass, pair_mut, solve_sym3, Block2x2,
    NgsPair, SolverBody, VelPair, WARM_START_JOINT_FACTOR,
};
use crate::joint::{Joint, JointKind};
use baryon_core::{try_normalize_vec3, LockAxis, MassProps, Pose};
use glam::{Mat3, Quat, Vec3};

// ==================== Joint Velocity Warm-Start & Solvers ====================

pub(super) fn build_point_effective_mass_k(
    inv_mass_a: Vec3,
    inv_ia: Mat3,
    r_a: Vec3,
    inv_mass_b: Vec3,
    inv_ib: Mat3,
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

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn prepare_and_warm_start_joint_core(
    joint: &mut Joint,
    pose_a: Pose,
    va: &mut Vec3,
    wa: &mut Vec3,
    inv_mass_a: Vec3,
    inv_i_a: Mat3,
    dyn_a: bool,
    pose_b: Pose,
    vb: &mut Vec3,
    wb: &mut Vec3,
    inv_mass_b: Vec3,
    inv_i_b: Mat3,
    dyn_b: bool,
    dt: f32,
) {
    joint.common.applied_impulse_linear = 0.0;
    joint.common.applied_impulse_angular = 0.0;
    let anchor_a = joint.common.local_anchor_a;
    let anchor_b = joint.common.local_anchor_b;

    match &mut joint.kind {
        JointKind::Distance {
            accumulated_impulse,
            ..
        } => {
            *accumulated_impulse *= WARM_START_JOINT_FACTOR;
            if accumulated_impulse.abs() < 1e-6 {
                return;
            }
            let r_a = pose_a.orientation * anchor_a;
            let r_b = pose_b.orientation * anchor_b;
            let Some(u) = try_normalize_vec3((pose_a.position + r_a) - (pose_b.position + r_b))
            else {
                return;
            };
            let imp = u * *accumulated_impulse;
            apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, imp, r_a.cross(imp));
            apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, -imp, -r_b.cross(imp));
        }
        JointKind::BallSocket { acc_impulse_linear } => {
            *acc_impulse_linear *= WARM_START_JOINT_FACTOR;
            if acc_impulse_linear.length_squared() < 1e-12 {
                return;
            }
            let r_a = pose_a.orientation * anchor_a;
            let r_b = pose_b.orientation * anchor_b;
            let imp = *acc_impulse_linear;
            apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, imp, r_a.cross(imp));
            apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, -imp, -r_b.cross(imp));
        }
        JointKind::Fixed {
            acc_impulse_linear,
            acc_impulse_angular,
            ..
        } => {
            *acc_impulse_linear *= WARM_START_JOINT_FACTOR;
            *acc_impulse_angular *= WARM_START_JOINT_FACTOR;
            let r_a = pose_a.orientation * anchor_a;
            let r_b = pose_b.orientation * anchor_b;
            let lin = *acc_impulse_linear;
            let ang = *acc_impulse_angular;
            apply_vel_raw(
                va,
                wa,
                inv_mass_a,
                inv_i_a,
                dyn_a,
                lin,
                r_a.cross(lin) - ang,
            );
            apply_vel_raw(
                vb,
                wb,
                inv_mass_b,
                inv_i_b,
                dyn_b,
                -lin,
                -r_b.cross(lin) + ang,
            );
        }
        JointKind::Revolute {
            hinge_axis_local_a,
            enable_limit,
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
                *acc_limit_impulse * WARM_START_JOINT_FACTOR
            } else {
                0.0
            };
            let r_a = pose_a.orientation * anchor_a;
            let r_b = pose_b.orientation * anchor_b;
            let axis_w =
                try_normalize_vec3(pose_a.orientation * *hinge_axis_local_a).unwrap_or(Vec3::X);
            // Keep hinge bending impulse strictly perpendicular to the hinge axis.
            *acc_impulse_hinge -= axis_w * acc_impulse_hinge.dot(axis_w);
            let lin = *acc_impulse_point;
            let ang_b = *acc_impulse_hinge + axis_w * (*acc_motor_impulse + *acc_limit_impulse);
            apply_vel_raw(
                va,
                wa,
                inv_mass_a,
                inv_i_a,
                dyn_a,
                lin,
                r_a.cross(lin) - ang_b,
            );
            apply_vel_raw(
                vb,
                wb,
                inv_mass_b,
                inv_i_b,
                dyn_b,
                -lin,
                -r_b.cross(lin) + ang_b,
            );
        }
        JointKind::Prismatic {
            local_axis_a,
            enable_limits,
            enable_motor,
            acc_impulse_linear,
            acc_impulse_angular,
            motor_impulse,
            limit_impulse,
            ..
        } => {
            *acc_impulse_linear *= WARM_START_JOINT_FACTOR;
            *acc_impulse_angular *= WARM_START_JOINT_FACTOR;
            *motor_impulse = if *enable_motor {
                *motor_impulse * WARM_START_JOINT_FACTOR
            } else {
                0.0
            };
            *limit_impulse = if *enable_limits {
                *limit_impulse * WARM_START_JOINT_FACTOR
            } else {
                0.0
            };
            let u = try_normalize_vec3(pose_a.orientation * *local_axis_a).unwrap_or(Vec3::X);
            *acc_impulse_linear -= u * acc_impulse_linear.dot(u);
            let r_b = pose_b.orientation * anchor_b;
            let p_b = pose_b.position + r_b;
            let r_a_eff = p_b - pose_a.position;
            let lin_b = *acc_impulse_linear + u * (*motor_impulse + *limit_impulse);
            let ang_b = *acc_impulse_angular;
            apply_vel_raw(
                vb,
                wb,
                inv_mass_b,
                inv_i_b,
                dyn_b,
                lin_b,
                r_b.cross(lin_b) + ang_b,
            );
            apply_vel_raw(
                va,
                wa,
                inv_mass_a,
                inv_i_a,
                dyn_a,
                -lin_b,
                -r_a_eff.cross(lin_b) - ang_b,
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
                let denom = dt * (c + dt * k);
                if denom > 1e-7 {
                    *gamma = 1.0 / denom;
                    *bias_factor = (dt * k) / (c + dt * k);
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
            let r_a = pose_a.orientation * anchor_a;
            let r_b = pose_b.orientation * anchor_b;
            let Some(u) = try_normalize_vec3((pose_b.position + r_b) - (pose_a.position + r_a))
            else {
                return;
            };
            let imp = u * *accumulated_impulse;
            apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, imp, r_b.cross(imp));
            apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, -imp, -r_a.cross(imp));
        }
        JointKind::ConeTwist {
            twist_axis_local_a,
            twist_axis_local_b,
            enable_swing_limit,
            enable_twist_limit,
            acc_impulse_linear,
            acc_swing_impulse,
            acc_twist_impulse,
            ..
        } => {
            *acc_impulse_linear *= WARM_START_JOINT_FACTOR;
            *acc_swing_impulse = if *enable_swing_limit {
                *acc_swing_impulse * WARM_START_JOINT_FACTOR
            } else {
                0.0
            };
            *acc_twist_impulse = if *enable_twist_limit {
                *acc_twist_impulse * WARM_START_JOINT_FACTOR
            } else {
                0.0
            };
            let r_a = pose_a.orientation * anchor_a;
            let r_b = pose_b.orientation * anchor_b;
            let lin = *acc_impulse_linear;
            let mut ang_b = Vec3::ZERO;
            let u_a =
                try_normalize_vec3(pose_a.orientation * *twist_axis_local_a).unwrap_or(Vec3::X);
            let u_b =
                try_normalize_vec3(pose_b.orientation * *twist_axis_local_b).unwrap_or(Vec3::X);
            if *enable_swing_limit && acc_swing_impulse.abs() > 1e-6 {
                if let Some(swing_axis) = try_normalize_vec3(u_a.cross(u_b)) {
                    ang_b += swing_axis * *acc_swing_impulse;
                }
            }
            if *enable_twist_limit && acc_twist_impulse.abs() > 1e-6 {
                if let Some(u_avg) = try_normalize_vec3(u_a + u_b) {
                    ang_b += u_avg * *acc_twist_impulse;
                }
            }
            apply_vel_raw(
                va,
                wa,
                inv_mass_a,
                inv_i_a,
                dyn_a,
                lin,
                r_a.cross(lin) - ang_b,
            );
            apply_vel_raw(
                vb,
                wb,
                inv_mass_b,
                inv_i_b,
                dyn_b,
                -lin,
                -r_b.cross(lin) + ang_b,
            );
        }
    }
}

pub(super) fn prepare_and_warm_start_joint(
    joint: &mut Joint,
    bodies: &mut [SolverBody],
    ia: usize,
    ib: usize,
    dt: f32,
) {
    let Some((ba, bb)) = pair_mut(bodies, ia, ib) else {
        return;
    };
    prepare_and_warm_start_joint_core(
        joint,
        ba.pose,
        &mut ba.linear_velocity,
        &mut ba.angular_velocity,
        ba.inv_mass_vec,
        ba.inv_inertia,
        ba.is_dynamic,
        bb.pose,
        &mut bb.linear_velocity,
        &mut bb.angular_velocity,
        bb.inv_mass_vec,
        bb.inv_inertia,
        bb.is_dynamic,
        dt,
    );
}

#[inline]
pub(super) fn prepare_and_warm_start_joint_split(
    joint: &mut Joint,
    ia: usize,
    ib: usize,
    bodies: &[SolverBody],
    vp: &mut VelPair,
    dt: f32,
) {
    if ia == ib {
        return;
    }
    let ba = &bodies[ia];
    let bb = &bodies[ib];
    prepare_and_warm_start_joint_core(
        joint,
        ba.pose,
        &mut vp.va,
        &mut vp.wa,
        ba.inv_mass_vec,
        ba.inv_inertia,
        ba.is_dynamic,
        bb.pose,
        &mut vp.vb,
        &mut vp.wb,
        bb.inv_mass_vec,
        bb.inv_inertia,
        bb.is_dynamic,
        dt,
    );
}

fn ortho_basis(axis: Vec3) -> (Vec3, Vec3) {
    let raw_u1 = if axis.x.abs() >= 0.57735 {
        Vec3::new(axis.y, -axis.x, 0.0)
    } else {
        Vec3::new(0.0, axis.z, -axis.y)
    };
    let u1 = try_normalize_vec3(raw_u1).unwrap_or(Vec3::Y);
    let u2 = axis.cross(u1);
    (u1, u2)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn solve_joint_velocity_core(
    joint: &mut Joint,
    pose_a: Pose,
    va: &mut Vec3,
    wa: &mut Vec3,
    inv_mass_a: Vec3,
    inv_i_a: Mat3,
    dyn_a: bool,
    pose_b: Pose,
    vb: &mut Vec3,
    wb: &mut Vec3,
    inv_mass_b: Vec3,
    inv_i_b: Mat3,
    dyn_b: bool,
    dt: f32,
) {
    if dt <= 0.0 {
        return;
    }
    let r_a = pose_a.orientation * joint.common.local_anchor_a;
    let r_b = pose_b.orientation * joint.common.local_anchor_b;

    match &mut joint.kind {
        JointKind::Distance {
            target_distance,
            stiffness,
            damping,
            accumulated_impulse,
        } => {
            let delta = (pose_a.position + r_a) - (pose_b.position + r_b);
            let dist = delta.length();
            if dist < 1e-6 {
                return;
            }
            let u = delta / dist;
            let va_p = *va + wa.cross(r_a);
            let vb_p = *vb + wb.cross(r_b);
            let rel_vel = (va_p - vb_p).dot(u);
            let r_a_u = r_a.cross(u);
            let r_b_u = r_b.cross(u);
            let inv_sum = dir_inv_mass(inv_mass_a, u)
                + dir_inv_mass(inv_mass_b, u)
                + (inv_i_a * r_a_u).dot(r_a_u)
                + (inv_i_b * r_b_u).dot(r_b_u);
            if inv_sum < 1e-7 {
                return;
            }
            // Rigid Distance (stiffness >= 0.99) has zero velocity bias so pendulums conserve
            // energy while NGS handles length drift; soft Distance applies spring-like bias.
            let j = if *stiffness >= 0.99 {
                -rel_vel / inv_sum
            } else {
                let bias = (0.2 / dt) * (dist - *target_distance) * stiffness.clamp(0.0, 1.0);
                let damp_scale = (1.0 - damping.clamp(0.0, 1.0) * 0.05).max(0.5);
                ((-rel_vel - bias) / inv_sum) * damp_scale
            };
            *accumulated_impulse += j;
            let imp = u * j;
            apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, imp, r_a.cross(imp));
            apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, -imp, -r_b.cross(imp));
        }
        JointKind::BallSocket { acc_impulse_linear } => {
            let va_p = *va + wa.cross(r_a);
            let vb_p = *vb + wb.cross(r_b);
            let k = build_point_effective_mass_k(
                inv_mass_a, inv_i_a, r_a, inv_mass_b, inv_i_b, r_b,
            );
            let imp = solve_sym3(k, -(va_p - vb_p));
            *acc_impulse_linear += imp;
            apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, imp, r_a.cross(imp));
            apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, -imp, -r_b.cross(imp));
        }
        JointKind::Fixed {
            acc_impulse_linear,
            acc_impulse_angular,
            ..
        } => {
            // Coupled 3x3 point velocity constraint (zero Baumgarte velocity bias; NGS handles drift).
            let va_p = *va + wa.cross(r_a);
            let vb_p = *vb + wb.cross(r_b);
            let k_lin = build_point_effective_mass_k(
                inv_mass_a, inv_i_a, r_a, inv_mass_b, inv_i_b, r_b,
            );
            let imp_lin = solve_sym3(k_lin, -(va_p - vb_p));
            *acc_impulse_linear += imp_lin;
            apply_vel_raw(
                va,
                wa,
                inv_mass_a,
                inv_i_a,
                dyn_a,
                imp_lin,
                r_a.cross(imp_lin),
            );
            apply_vel_raw(
                vb,
                wb,
                inv_mass_b,
                inv_i_b,
                dyn_b,
                -imp_lin,
                -r_b.cross(imp_lin),
            );

            // Coupled 3x3 angular velocity lock: rel_w = w_b - w_a -> 0.
            let k_ang = inv_i_a + inv_i_b;
            let rel_w = *wb - *wa;
            let imp_ang = solve_sym3(k_ang, -rel_w);
            *acc_impulse_angular += imp_ang;
            apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, Vec3::ZERO, -imp_ang);
            apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, Vec3::ZERO, imp_ang);
        }
        JointKind::Revolute {
            hinge_axis_local_a,
            initial_rel_orientation,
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
        } => {
            // 1. Coupled 3x3 point constraint.
            let va_p = *va + wa.cross(r_a);
            let vb_p = *vb + wb.cross(r_b);
            let k_lin = build_point_effective_mass_k(
                inv_mass_a, inv_i_a, r_a, inv_mass_b, inv_i_b, r_b,
            );
            let imp_lin = solve_sym3(k_lin, -(va_p - vb_p));
            *acc_impulse_point += imp_lin;
            apply_vel_raw(
                va,
                wa,
                inv_mass_a,
                inv_i_a,
                dyn_a,
                imp_lin,
                r_a.cross(imp_lin),
            );
            apply_vel_raw(
                vb,
                wb,
                inv_mass_b,
                inv_i_b,
                dyn_b,
                -imp_lin,
                -r_b.cross(imp_lin),
            );

            // 2. Coupled 2x2 perpendicular hinge-axis angular lock in (u1, u2).
            let axis_world =
                try_normalize_vec3(pose_a.orientation * *hinge_axis_local_a).unwrap_or(Vec3::X);
            let (u1, u2) = ortho_basis(axis_world);
            let i_sum = inv_i_a + inv_i_b;
            let k00 = (i_sum * u1).dot(u1);
            let k11 = (i_sum * u2).dot(u2);
            let k01 = (i_sum * u1).dot(u2);
            let block2 = Block2x2::from_raw(k00, k11, k01);
            let rel_w = *wb - *wa;
            let (j1, j2) = block2.solve_linear(-rel_w.dot(u1), -rel_w.dot(u2));
            let imp_hinge = u1 * j1 + u2 * j2;
            *acc_impulse_hinge += imp_hinge;
            apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, Vec3::ZERO, -imp_hinge);
            apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, Vec3::ZERO, imp_hinge);

            // 3. Hinge motor and angle limits along `axis_world`.
            let inv_ang_axis = (i_sum * axis_world).dot(axis_world);
            if *enable_motor && *max_motor_torque > 0.0 && inv_ang_axis > 1e-7 {
                let cur_rel = (*wb - *wa).dot(axis_world);
                let j_motor = (*motor_speed - cur_rel) / inv_ang_axis;
                let max_imp = *max_motor_torque * dt;
                let old_imp = *acc_motor_impulse;
                *acc_motor_impulse = (old_imp + j_motor).clamp(-max_imp, max_imp);
                let d_imp = *acc_motor_impulse - old_imp;
                let imp = axis_world * d_imp;
                apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, Vec3::ZERO, -imp);
                apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, Vec3::ZERO, imp);
            }
            if *enable_limit && inv_ang_axis > 1e-7 {
                let a_a = try_normalize_vec3(*hinge_axis_local_a).unwrap_or(Vec3::X);
                let (u_la, v_la) = ortho_basis(a_a);
                let u_lb = initial_rel_orientation.conjugate() * u_la;
                let u_wa = pose_a.orientation * u_la;
                let v_wa = pose_a.orientation * v_la;
                let u_wb = pose_b.orientation * u_lb;
                let angle = u_wb.dot(v_wa).atan2(u_wb.dot(u_wa));
                let cur_rel = (*wb - *wa).dot(axis_world);
                if angle <= *lower_angle_limit {
                    let j_lim = -cur_rel / inv_ang_axis;
                    let old_imp = *acc_limit_impulse;
                    *acc_limit_impulse = (old_imp + j_lim).max(0.0);
                    let imp = axis_world * (*acc_limit_impulse - old_imp);
                    apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, Vec3::ZERO, -imp);
                    apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, Vec3::ZERO, imp);
                } else if angle >= *upper_angle_limit {
                    let j_lim = -cur_rel / inv_ang_axis;
                    let old_imp = *acc_limit_impulse;
                    *acc_limit_impulse = (old_imp + j_lim).min(0.0);
                    let imp = axis_world * (*acc_limit_impulse - old_imp);
                    apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, Vec3::ZERO, -imp);
                    apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, Vec3::ZERO, imp);
                } else {
                    *acc_limit_impulse = 0.0;
                }
            }
        }
        JointKind::Prismatic {
            local_axis_a,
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
        } => {
            // Exact sliding lever arm: reaction impulse acts on both bodies at B's anchor `p_b`,
            // so A's effective moment arm is `r_a_eff = p_b - pose_a.position = r_a + d`.
            let u = try_normalize_vec3(pose_a.orientation * *local_axis_a).unwrap_or(Vec3::X);
            let (v, w) = ortho_basis(u);
            let p_a = pose_a.position + r_a;
            let p_b = pose_b.position + r_b;
            let r_a_eff = p_b - pose_a.position;
            let s = (p_b - p_a).dot(u);

            // 1. Coupled 2x2 transverse velocity lock along (v, w).
            let va_eff = *va + wa.cross(r_a_eff);
            let vb_eff = *vb + wb.cross(r_b);
            let rel_v = vb_eff - va_eff;
            let r_av = r_a_eff.cross(v);
            let r_bv = r_b.cross(v);
            let r_aw = r_a_eff.cross(w);
            let r_bw = r_b.cross(w);
            let k00 = dir_inv_mass(inv_mass_a, v)
                + dir_inv_mass(inv_mass_b, v)
                + (inv_i_a * r_av).dot(r_av)
                + (inv_i_b * r_bv).dot(r_bv);
            let k11 = dir_inv_mass(inv_mass_a, w)
                + dir_inv_mass(inv_mass_b, w)
                + (inv_i_a * r_aw).dot(r_aw)
                + (inv_i_b * r_bw).dot(r_bw);
            let k01 = (inv_i_a * r_av).dot(r_aw) + (inv_i_b * r_bv).dot(r_bw);
            let block2 = Block2x2::from_raw(k00, k11, k01);
            let (jv, jw) = block2.solve_linear(-rel_v.dot(v), -rel_v.dot(w));
            let imp_perp = v * jv + w * jw;
            *acc_impulse_linear += imp_perp;
            apply_vel_raw(
                vb,
                wb,
                inv_mass_b,
                inv_i_b,
                dyn_b,
                imp_perp,
                r_b.cross(imp_perp),
            );
            apply_vel_raw(
                va,
                wa,
                inv_mass_a,
                inv_i_a,
                dyn_a,
                -imp_perp,
                -r_a_eff.cross(imp_perp),
            );

            // 2. Coupled 3x3 angular velocity lock.
            let k_ang = inv_i_a + inv_i_b;
            let rel_w = *wb - *wa;
            let imp_ang = solve_sym3(k_ang, -rel_w);
            *acc_impulse_angular += imp_ang;
            apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, Vec3::ZERO, imp_ang);
            apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, Vec3::ZERO, -imp_ang);

            // 3. Sliding motor and limits along `u`.
            let r_au = r_a_eff.cross(u);
            let r_bu = r_b.cross(u);
            let inv_mass_u = dir_inv_mass(inv_mass_a, u)
                + dir_inv_mass(inv_mass_b, u)
                + (inv_i_a * r_au).dot(r_au)
                + (inv_i_b * r_bu).dot(r_bu);
            if *enable_motor && *max_motor_force > 0.0 && inv_mass_u > 1e-7 {
                let va_p = *va + wa.cross(r_a_eff);
                let vb_p = *vb + wb.cross(r_b);
                let j = (*motor_speed - (vb_p - va_p).dot(u)) / inv_mass_u;
                let max_imp = *max_motor_force * dt;
                let old_imp = *motor_impulse;
                *motor_impulse = (old_imp + j).clamp(-max_imp, max_imp);
                let imp = u * (*motor_impulse - old_imp);
                apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, imp, r_b.cross(imp));
                apply_vel_raw(
                    va,
                    wa,
                    inv_mass_a,
                    inv_i_a,
                    dyn_a,
                    -imp,
                    -r_a_eff.cross(imp),
                );
            }
            if *enable_limits && inv_mass_u > 1e-7 {
                let va_p = *va + wa.cross(r_a_eff);
                let vb_p = *vb + wb.cross(r_b);
                let rel_u = (vb_p - va_p).dot(u);
                if s <= *lower_limit {
                    let j = -rel_u / inv_mass_u;
                    let old_imp = *limit_impulse;
                    *limit_impulse = (old_imp + j).max(0.0);
                    let imp = u * (*limit_impulse - old_imp);
                    apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, imp, r_b.cross(imp));
                    apply_vel_raw(
                        va,
                        wa,
                        inv_mass_a,
                        inv_i_a,
                        dyn_a,
                        -imp,
                        -r_a_eff.cross(imp),
                    );
                } else if s >= *upper_limit {
                    let j = -rel_u / inv_mass_u;
                    let old_imp = *limit_impulse;
                    *limit_impulse = (old_imp + j).min(0.0);
                    let imp = u * (*limit_impulse - old_imp);
                    apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, imp, r_b.cross(imp));
                    apply_vel_raw(
                        va,
                        wa,
                        inv_mass_a,
                        inv_i_a,
                        dyn_a,
                        -imp,
                        -r_a_eff.cross(imp),
                    );
                } else {
                    *limit_impulse = 0.0;
                }
            }
        }
        JointKind::Spring {
            rest_length,
            stiffness,
            damping,
            gamma,
            bias_factor,
            accumulated_impulse,
        } => {
            if *stiffness <= 0.0 && *damping <= 0.0 {
                *accumulated_impulse = 0.0;
                return;
            }
            let delta = (pose_b.position + r_b) - (pose_a.position + r_a);
            let dist = delta.length();
            if dist < 1e-6 {
                return;
            }
            let u = delta / dist;
            let va_p = *va + wa.cross(r_a);
            let vb_p = *vb + wb.cross(r_b);
            let rel_speed = (vb_p - va_p).dot(u);
            let bias = (*bias_factor / dt) * (dist - *rest_length);
            let r_a_u = r_a.cross(u);
            let r_b_u = r_b.cross(u);
            let inv_sum = dir_inv_mass(inv_mass_a, u)
                + dir_inv_mass(inv_mass_b, u)
                + (inv_i_a * r_a_u).dot(r_a_u)
                + (inv_i_b * r_b_u).dot(r_b_u);
            let eff_mass = inv_sum + *gamma;
            if eff_mass < 1e-7 {
                return;
            }
            let d_lam = -(rel_speed + bias + *gamma * *accumulated_impulse) / eff_mass;
            *accumulated_impulse += d_lam;
            let imp = u * d_lam;
            apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, imp, r_b.cross(imp));
            apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, -imp, -r_a.cross(imp));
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
            let va_p = *va + wa.cross(r_a);
            let vb_p = *vb + wb.cross(r_b);
            let k = build_point_effective_mass_k(
                inv_mass_a, inv_i_a, r_a, inv_mass_b, inv_i_b, r_b,
            );
            let imp = solve_sym3(k, -(va_p - vb_p));
            *acc_impulse_linear += imp;
            apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, imp, r_a.cross(imp));
            apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, -imp, -r_b.cross(imp));

            let u_a =
                try_normalize_vec3(pose_a.orientation * *twist_axis_local_a).unwrap_or(Vec3::X);
            let u_b =
                try_normalize_vec3(pose_b.orientation * *twist_axis_local_b).unwrap_or(Vec3::X);

            if *enable_swing_limit {
                let swing_angle = u_a.dot(u_b).clamp(-1.0, 1.0).acos();
                if swing_angle > *swing_limit_angle {
                    if let Some(swing_axis) = try_normalize_vec3(u_a.cross(u_b)) {
                        let cur_vel = (*wb - *wa).dot(swing_axis);
                        let inv_ang = (inv_i_a * swing_axis).dot(swing_axis)
                            + (inv_i_b * swing_axis).dot(swing_axis);
                        if inv_ang > 1e-7 {
                            let j = -cur_vel / inv_ang;
                            let old_imp = *acc_swing_impulse;
                            *acc_swing_impulse = (old_imp + j).min(0.0);
                            let imp_s = swing_axis * (*acc_swing_impulse - old_imp);
                            apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, Vec3::ZERO, imp_s);
                            apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, Vec3::ZERO, -imp_s);
                        }
                    }
                } else {
                    *acc_swing_impulse = 0.0;
                }
            }

            if *enable_twist_limit {
                if let Some(u_avg) = try_normalize_vec3(u_a + u_b) {
                    let a_a = try_normalize_vec3(*twist_axis_local_a).unwrap_or(Vec3::X);
                    let (p_a1, _) = ortho_basis(a_a);
                    let p_b1 = initial_rel_orientation.conjugate() * p_a1;
                    let pw_a = pose_a.orientation * p_a1;
                    let pw_b = pose_b.orientation * p_b1;
                    if let (Some(pa_proj), Some(pb_proj)) = (
                        try_normalize_vec3(pw_a - u_avg * pw_a.dot(u_avg)),
                        try_normalize_vec3(pw_b - u_avg * pw_b.dot(u_avg)),
                    ) {
                        let twist_angle = pa_proj
                            .cross(pb_proj)
                            .dot(u_avg)
                            .atan2(pa_proj.dot(pb_proj).clamp(-1.0, 1.0));
                        let cur_vel = (*wb - *wa).dot(u_avg);
                        let inv_ang =
                            (inv_i_a * u_avg).dot(u_avg) + (inv_i_b * u_avg).dot(u_avg);
                        if inv_ang > 1e-7 {
                            if twist_angle <= *lower_twist_limit {
                                let j = -cur_vel / inv_ang;
                                let old_imp = *acc_twist_impulse;
                                *acc_twist_impulse = (old_imp + j).max(0.0);
                                let imp_t = u_avg * (*acc_twist_impulse - old_imp);
                                apply_vel_raw(
                                    vb,
                                    wb,
                                    inv_mass_b,
                                    inv_i_b,
                                    dyn_b,
                                    Vec3::ZERO,
                                    imp_t,
                                );
                                apply_vel_raw(
                                    va,
                                    wa,
                                    inv_mass_a,
                                    inv_i_a,
                                    dyn_a,
                                    Vec3::ZERO,
                                    -imp_t,
                                );
                            } else if twist_angle >= *upper_twist_limit {
                                let j = -cur_vel / inv_ang;
                                let old_imp = *acc_twist_impulse;
                                *acc_twist_impulse = (old_imp + j).min(0.0);
                                let imp_t = u_avg * (*acc_twist_impulse - old_imp);
                                apply_vel_raw(
                                    vb,
                                    wb,
                                    inv_mass_b,
                                    inv_i_b,
                                    dyn_b,
                                    Vec3::ZERO,
                                    imp_t,
                                );
                                apply_vel_raw(
                                    va,
                                    wa,
                                    inv_mass_a,
                                    inv_i_a,
                                    dyn_a,
                                    Vec3::ZERO,
                                    -imp_t,
                                );
                            } else {
                                *acc_twist_impulse = 0.0;
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn solve_joint_velocity(
    joint: &mut Joint,
    bodies: &mut [SolverBody],
    ia: usize,
    ib: usize,
    dt: f32,
) {
    let Some((ba, bb)) = pair_mut(bodies, ia, ib) else {
        return;
    };
    solve_joint_velocity_core(
        joint,
        ba.pose,
        &mut ba.linear_velocity,
        &mut ba.angular_velocity,
        ba.inv_mass_vec,
        ba.inv_inertia,
        ba.is_dynamic,
        bb.pose,
        &mut bb.linear_velocity,
        &mut bb.angular_velocity,
        bb.inv_mass_vec,
        bb.inv_inertia,
        bb.is_dynamic,
        dt,
    );
}

#[inline]
pub(super) fn solve_joint_velocity_split(
    joint: &mut Joint,
    ia: usize,
    ib: usize,
    bodies: &[SolverBody],
    vp: &mut VelPair,
    dt: f32,
) {
    if ia == ib {
        return;
    }
    let ba = &bodies[ia];
    let bb = &bodies[ib];
    solve_joint_velocity_core(
        joint,
        ba.pose,
        &mut vp.va,
        &mut vp.wa,
        ba.inv_mass_vec,
        ba.inv_inertia,
        ba.is_dynamic,
        bb.pose,
        &mut vp.vb,
        &mut vp.wb,
        bb.inv_mass_vec,
        bb.inv_inertia,
        bb.is_dynamic,
        dt,
    );
}

#[inline]
fn quat_rot_error_b_to_target(q_a: Quat, rel_init: Quat, q_b: Quat) -> Vec3 {
    let target_b = q_a * rel_init;
    let mut q_err = target_b * q_b.conjugate();
    if q_err.w < 0.0 {
        q_err = -q_err;
    }
    Vec3::new(q_err.x, q_err.y, q_err.z) * 2.0
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn solve_joint_position_ngs_core(
    joint: &Joint,
    pose_a: &mut Pose,
    inv_i_a: &mut Mat3,
    inv_mass_a: Vec3,
    mp_a: &MassProps,
    locked_a: LockAxis,
    dyn_a: bool,
    pose_b: &mut Pose,
    inv_i_b: &mut Mat3,
    inv_mass_b: Vec3,
    mp_b: &MassProps,
    locked_b: LockAxis,
    dyn_b: bool,
) {
    let anchor_a = joint.common.local_anchor_a;
    let anchor_b = joint.common.local_anchor_b;

    match &joint.kind {
        JointKind::Distance {
            target_distance,
            stiffness,
            ..
        } => {
            if *stiffness < 0.99 {
                return;
            }
            let r_a = pose_a.orientation * anchor_a;
            let r_b = pose_b.orientation * anchor_b;
            let delta = (pose_a.position + r_a) - (pose_b.position + r_b);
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
            let inv_sum = dir_inv_mass(inv_mass_a, u)
                + dir_inv_mass(inv_mass_b, u)
                + (*inv_i_a * r_a_u).dot(r_a_u)
                + (*inv_i_b * r_b_u).dot(r_b_u);
            if inv_sum < 1e-7 {
                return;
            }
            let imp = u * ((-pos_err * 0.85) / inv_sum);
            apply_ngs_raw(
                pose_a,
                inv_i_a,
                inv_mass_a,
                mp_a,
                locked_a,
                dyn_a,
                imp,
                r_a.cross(imp),
            );
            apply_ngs_raw(
                pose_b,
                inv_i_b,
                inv_mass_b,
                mp_b,
                locked_b,
                dyn_b,
                -imp,
                -r_b.cross(imp),
            );
        }
        JointKind::BallSocket { .. } => {
            let r_a = pose_a.orientation * anchor_a;
            let r_b = pose_b.orientation * anchor_b;
            let pos_err = (pose_a.position + r_a) - (pose_b.position + r_b);
            if pos_err.length_squared() < 1e-12 {
                return;
            }
            let k = build_point_effective_mass_k(
                inv_mass_a, *inv_i_a, r_a, inv_mass_b, *inv_i_b, r_b,
            );
            let imp = solve_sym3(k, -pos_err * 0.85);
            apply_ngs_raw(
                pose_a,
                inv_i_a,
                inv_mass_a,
                mp_a,
                locked_a,
                dyn_a,
                imp,
                r_a.cross(imp),
            );
            apply_ngs_raw(
                pose_b,
                inv_i_b,
                inv_mass_b,
                mp_b,
                locked_b,
                dyn_b,
                -imp,
                -r_b.cross(imp),
            );
        }
        JointKind::Fixed {
            initial_rel_orientation,
            ..
        } => {
            let r_a = pose_a.orientation * anchor_a;
            let r_b = pose_b.orientation * anchor_b;
            let pos_err = (pose_a.position + r_a) - (pose_b.position + r_b);
            let k_lin = build_point_effective_mass_k(
                inv_mass_a, *inv_i_a, r_a, inv_mass_b, *inv_i_b, r_b,
            );
            let imp_lin = solve_sym3(k_lin, -pos_err * 0.85);
            apply_ngs_raw(
                pose_a,
                inv_i_a,
                inv_mass_a,
                mp_a,
                locked_a,
                dyn_a,
                imp_lin,
                r_a.cross(imp_lin),
            );
            apply_ngs_raw(
                pose_b,
                inv_i_b,
                inv_mass_b,
                mp_b,
                locked_b,
                dyn_b,
                -imp_lin,
                -r_b.cross(imp_lin),
            );

            let rot_err = quat_rot_error_b_to_target(
                pose_a.orientation,
                *initial_rel_orientation,
                pose_b.orientation,
            );
            let k_ang = *inv_i_a + *inv_i_b;
            let imp_ang = solve_sym3(k_ang, rot_err * 0.85);
            apply_ngs_raw(
                pose_a,
                inv_i_a,
                inv_mass_a,
                mp_a,
                locked_a,
                dyn_a,
                Vec3::ZERO,
                -imp_ang,
            );
            apply_ngs_raw(
                pose_b,
                inv_i_b,
                inv_mass_b,
                mp_b,
                locked_b,
                dyn_b,
                Vec3::ZERO,
                imp_ang,
            );
        }
        JointKind::Revolute {
            hinge_axis_local_a,
            hinge_axis_local_b,
            initial_rel_orientation,
            enable_limit,
            lower_angle_limit,
            upper_angle_limit,
            ..
        } => {
            // 1. Coupled 3x3 point NGS.
            let r_a = pose_a.orientation * anchor_a;
            let r_b = pose_b.orientation * anchor_b;
            let pos_err = (pose_a.position + r_a) - (pose_b.position + r_b);
            let k_lin = build_point_effective_mass_k(
                inv_mass_a, *inv_i_a, r_a, inv_mass_b, *inv_i_b, r_b,
            );
            let imp_lin = solve_sym3(k_lin, -pos_err * 0.85);
            apply_ngs_raw(
                pose_a,
                inv_i_a,
                inv_mass_a,
                mp_a,
                locked_a,
                dyn_a,
                imp_lin,
                r_a.cross(imp_lin),
            );
            apply_ngs_raw(
                pose_b,
                inv_i_b,
                inv_mass_b,
                mp_b,
                locked_b,
                dyn_b,
                -imp_lin,
                -r_b.cross(imp_lin),
            );

            // 2. Coupled 2x2 hinge-axis tilt alignment: `dtheta_b - dtheta_a = b_w x a_w`.
            let a_w =
                try_normalize_vec3(pose_a.orientation * *hinge_axis_local_a).unwrap_or(Vec3::X);
            let b_w =
                try_normalize_vec3(pose_b.orientation * *hinge_axis_local_b).unwrap_or(Vec3::X);
            let mut tilt_err = b_w.cross(a_w);
            if a_w.dot(b_w) < 0.0 && tilt_err.length_squared() < 1e-6 {
                let (u1, _) = ortho_basis(a_w);
                tilt_err = u1 * core::f32::consts::PI;
            }
            if tilt_err.length_squared() > 1e-12 {
                let (u1, u2) = ortho_basis(a_w);
                let i_sum = *inv_i_a + *inv_i_b;
                let k00 = (i_sum * u1).dot(u1);
                let k11 = (i_sum * u2).dot(u2);
                let k01 = (i_sum * u1).dot(u2);
                let block2 = Block2x2::from_raw(k00, k11, k01);
                let (j1, j2) = block2.solve_linear(tilt_err.dot(u1) * 0.85, tilt_err.dot(u2) * 0.85);
                let imp_ang = u1 * j1 + u2 * j2;
                apply_ngs_raw(
                    pose_a,
                    inv_i_a,
                    inv_mass_a,
                    mp_a,
                    locked_a,
                    dyn_a,
                    Vec3::ZERO,
                    -imp_ang,
                );
                apply_ngs_raw(
                    pose_b,
                    inv_i_b,
                    inv_mass_b,
                    mp_b,
                    locked_b,
                    dyn_b,
                    Vec3::ZERO,
                    imp_ang,
                );
            }

            // 3. Angle limit positional clamp.
            if *enable_limit {
                let a_w =
                    try_normalize_vec3(pose_a.orientation * *hinge_axis_local_a).unwrap_or(Vec3::X);
                let a_a = try_normalize_vec3(*hinge_axis_local_a).unwrap_or(Vec3::X);
                let (u_la, v_la) = ortho_basis(a_a);
                let u_lb = initial_rel_orientation.conjugate() * u_la;
                let angle = (pose_b.orientation * u_lb)
                    .dot(pose_a.orientation * v_la)
                    .atan2((pose_b.orientation * u_lb).dot(pose_a.orientation * u_la));
                let inv_ang = (*inv_i_a * a_w).dot(a_w) + (*inv_i_b * a_w).dot(a_w);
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
                            pose_a,
                            inv_i_a,
                            inv_mass_a,
                            mp_a,
                            locked_a,
                            dyn_a,
                            Vec3::ZERO,
                            -imp,
                        );
                        apply_ngs_raw(
                            pose_b,
                            inv_i_b,
                            inv_mass_b,
                            mp_b,
                            locked_b,
                            dyn_b,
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
            let r_a = pose_a.orientation * anchor_a;
            let r_b = pose_b.orientation * anchor_b;
            let u = try_normalize_vec3(pose_a.orientation * *local_axis_a).unwrap_or(Vec3::X);
            let (v, w) = ortho_basis(u);
            let p_a = pose_a.position + r_a;
            let p_b = pose_b.position + r_b;
            let d_pos = p_b - p_a;
            let r_a_eff = p_b - pose_a.position;

            // 1. Coupled 2x2 off-axis transverse positional projection.
            let r_av = r_a_eff.cross(v);
            let r_bv = r_b.cross(v);
            let r_aw = r_a_eff.cross(w);
            let r_bw = r_b.cross(w);
            let k00 = dir_inv_mass(inv_mass_a, v)
                + dir_inv_mass(inv_mass_b, v)
                + (*inv_i_a * r_av).dot(r_av)
                + (*inv_i_b * r_bv).dot(r_bv);
            let k11 = dir_inv_mass(inv_mass_a, w)
                + dir_inv_mass(inv_mass_b, w)
                + (*inv_i_a * r_aw).dot(r_aw)
                + (*inv_i_b * r_bw).dot(r_bw);
            let k01 = (*inv_i_a * r_av).dot(r_aw) + (*inv_i_b * r_bv).dot(r_bw);
            let block2 = Block2x2::from_raw(k00, k11, k01);
            let (jv, jw) = block2.solve_linear(-d_pos.dot(v) * 0.85, -d_pos.dot(w) * 0.85);
            let imp_perp = v * jv + w * jw;
            apply_ngs_raw(
                pose_b,
                inv_i_b,
                inv_mass_b,
                mp_b,
                locked_b,
                dyn_b,
                imp_perp,
                r_b.cross(imp_perp),
            );
            apply_ngs_raw(
                pose_a,
                inv_i_a,
                inv_mass_a,
                mp_a,
                locked_a,
                dyn_a,
                -imp_perp,
                -r_a_eff.cross(imp_perp),
            );

            // 2. Coupled 3x3 rotational lock.
            let rot_err = quat_rot_error_b_to_target(
                pose_a.orientation,
                *initial_rel_orientation,
                pose_b.orientation,
            );
            let k_ang = *inv_i_a + *inv_i_b;
            let imp_ang = solve_sym3(k_ang, rot_err * 0.85);
            apply_ngs_raw(
                pose_b,
                inv_i_b,
                inv_mass_b,
                mp_b,
                locked_b,
                dyn_b,
                Vec3::ZERO,
                imp_ang,
            );
            apply_ngs_raw(
                pose_a,
                inv_i_a,
                inv_mass_a,
                mp_a,
                locked_a,
                dyn_a,
                Vec3::ZERO,
                -imp_ang,
            );

            // 3. Sliding limit projection along `u`.
            if *enable_limits {
                let r_a2 = pose_a.orientation * anchor_a;
                let r_b2 = pose_b.orientation * anchor_b;
                let u2 = try_normalize_vec3(pose_a.orientation * *local_axis_a).unwrap_or(Vec3::X);
                let p_b2 = pose_b.position + r_b2;
                let p_a2 = pose_a.position + r_a2;
                let r_a_eff2 = p_b2 - pose_a.position;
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
                    let inv_u = dir_inv_mass(inv_mass_a, u2)
                        + dir_inv_mass(inv_mass_b, u2)
                        + (*inv_i_a * r_au).dot(r_au)
                        + (*inv_i_b * r_bu).dot(r_bu);
                    if inv_u > 1e-7 {
                        let imp = u2 * (c / inv_u);
                        apply_ngs_raw(
                            pose_b,
                            inv_i_b,
                            inv_mass_b,
                            mp_b,
                            locked_b,
                            dyn_b,
                            imp,
                            r_b2.cross(imp),
                        );
                        apply_ngs_raw(
                            pose_a,
                            inv_i_a,
                            inv_mass_a,
                            mp_a,
                            locked_a,
                            dyn_a,
                            -imp,
                            -r_a_eff2.cross(imp),
                        );
                    }
                }
            }
        }
        JointKind::Spring { .. } => {}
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
            let r_a = pose_a.orientation * anchor_a;
            let r_b = pose_b.orientation * anchor_b;
            let pos_err = (pose_a.position + r_a) - (pose_b.position + r_b);
            let k = build_point_effective_mass_k(
                inv_mass_a, *inv_i_a, r_a, inv_mass_b, *inv_i_b, r_b,
            );
            let imp = solve_sym3(k, -pos_err * 0.85);
            apply_ngs_raw(
                pose_a,
                inv_i_a,
                inv_mass_a,
                mp_a,
                locked_a,
                dyn_a,
                imp,
                r_a.cross(imp),
            );
            apply_ngs_raw(
                pose_b,
                inv_i_b,
                inv_mass_b,
                mp_b,
                locked_b,
                dyn_b,
                -imp,
                -r_b.cross(imp),
            );

            let u_a =
                try_normalize_vec3(pose_a.orientation * *twist_axis_local_a).unwrap_or(Vec3::X);
            let u_b =
                try_normalize_vec3(pose_b.orientation * *twist_axis_local_b).unwrap_or(Vec3::X);

            if *enable_swing_limit {
                let swing_angle = u_a.dot(u_b).clamp(-1.0, 1.0).acos();
                if swing_angle > *swing_limit_angle {
                    if let Some(swing_axis) = try_normalize_vec3(u_a.cross(u_b)) {
                        let inv_ang = (*inv_i_a * swing_axis).dot(swing_axis)
                            + (*inv_i_b * swing_axis).dot(swing_axis);
                        if inv_ang > 1e-7 {
                            let corr = (-(swing_angle - *swing_limit_angle) * 0.85) / inv_ang;
                            let imp_s = swing_axis * corr;
                            apply_ngs_raw(
                                pose_b,
                                inv_i_b,
                                inv_mass_b,
                                mp_b,
                                locked_b,
                                dyn_b,
                                Vec3::ZERO,
                                imp_s,
                            );
                            apply_ngs_raw(
                                pose_a,
                                inv_i_a,
                                inv_mass_a,
                                mp_a,
                                locked_a,
                                dyn_a,
                                Vec3::ZERO,
                                -imp_s,
                            );
                        }
                    }
                }
            }

            if *enable_twist_limit {
                let u_a2 =
                    try_normalize_vec3(pose_a.orientation * *twist_axis_local_a).unwrap_or(Vec3::X);
                let u_b2 =
                    try_normalize_vec3(pose_b.orientation * *twist_axis_local_b).unwrap_or(Vec3::X);
                if let Some(u_avg) = try_normalize_vec3(u_a2 + u_b2) {
                    let a_a = try_normalize_vec3(*twist_axis_local_a).unwrap_or(Vec3::X);
                    let (p_a1, _) = ortho_basis(a_a);
                    let p_b1 = initial_rel_orientation.conjugate() * p_a1;
                    let pw_a = pose_a.orientation * p_a1;
                    let pw_b = pose_b.orientation * p_b1;
                    if let (Some(pa_proj), Some(pb_proj)) = (
                        try_normalize_vec3(pw_a - u_avg * pw_a.dot(u_avg)),
                        try_normalize_vec3(pw_b - u_avg * pw_b.dot(u_avg)),
                    ) {
                        let twist_angle = pa_proj
                            .cross(pb_proj)
                            .dot(u_avg)
                            .atan2(pa_proj.dot(pb_proj).clamp(-1.0, 1.0));
                        let inv_ang =
                            (*inv_i_a * u_avg).dot(u_avg) + (*inv_i_b * u_avg).dot(u_avg);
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
                                    pose_b,
                                    inv_i_b,
                                    inv_mass_b,
                                    mp_b,
                                    locked_b,
                                    dyn_b,
                                    Vec3::ZERO,
                                    imp_t,
                                );
                                apply_ngs_raw(
                                    pose_a,
                                    inv_i_a,
                                    inv_mass_a,
                                    mp_a,
                                    locked_a,
                                    dyn_a,
                                    Vec3::ZERO,
                                    -imp_t,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn solve_joint_position_ngs(
    joint: &Joint,
    bodies: &mut [SolverBody],
    ia: usize,
    ib: usize,
) {
    let Some((ba, bb)) = pair_mut(bodies, ia, ib) else {
        return;
    };
    solve_joint_position_ngs_core(
        joint,
        &mut ba.pose,
        &mut ba.inv_inertia,
        ba.inv_mass_vec,
        &ba.mass_props,
        ba.locked_axes,
        ba.is_dynamic,
        &mut bb.pose,
        &mut bb.inv_inertia,
        bb.inv_mass_vec,
        &bb.mass_props,
        bb.locked_axes,
        bb.is_dynamic,
    );
    if ba.is_dynamic {
        ba.mass_props.inverse_inertia_tensor = ba.inv_inertia;
    }
    if bb.is_dynamic {
        bb.mass_props.inverse_inertia_tensor = bb.inv_inertia;
    }
}

#[inline]
pub(super) fn solve_joint_position_ngs_split(
    joint: &Joint,
    ia: usize,
    ib: usize,
    bodies: &[SolverBody],
    np: &mut NgsPair,
) {
    if ia == ib {
        return;
    }
    let ba = &bodies[ia];
    let bb = &bodies[ib];
    solve_joint_position_ngs_core(
        joint,
        &mut np.pose_a,
        &mut np.inv_i_a,
        ba.inv_mass_vec,
        &ba.mass_props,
        ba.locked_axes,
        ba.is_dynamic,
        &mut np.pose_b,
        &mut np.inv_i_b,
        bb.inv_mass_vec,
        &bb.mass_props,
        bb.locked_axes,
        bb.is_dynamic,
    );
}
