use super::types::{
    apply_ngs_raw, apply_vel_raw, dir_inv_mass, pair_mut, Block2x2, NgsPair, PrecomputedManifold,
    PrecomputedPoint, SolverBody, VelPair,
};
use baryon_collision::ContactManifold;
use baryon_core::{LockAxis, MassProps, PhysicsConstants, Pose};
use glam::{Mat3, Vec3};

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
    let bias0 = if use_bias || p0.velocity_bias > 0.0 {
        p0.velocity_bias
    } else {
        0.0
    };
    let bias1 = if use_bias || p1.velocity_bias > 0.0 {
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
        let rel_vel_tan = ((*va + wa.cross(pt.r_a)) - (*vb + wb.cross(pt.r_b)))
            - pm.tangent_velocity;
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
        apply_vel_raw(
            va,
            wa,
            inv_mass_a,
            inv_i_a,
            dyn_a,
            fric_imp,
            pt.r_a.cross(fric_imp),
        );
        apply_vel_raw(
            vb,
            wb,
            inv_mass_b,
            inv_i_b,
            dyn_b,
            -fric_imp,
            -pt.r_b.cross(fric_imp),
        );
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
        let bias = if use_bias || pt.velocity_bias > 0.0 {
            pt.velocity_bias
        } else {
            0.0
        };
        let rel_vel = (*va + wa.cross(pt.r_a)) - (*vb + wb.cross(pt.r_b));
        let jn_cand = (-rel_vel.dot(n) + bias) * pt.normal_mass;
        let old_n = pt.normal_impulse;
        pt.normal_impulse = (old_n + jn_cand).max(0.0);
        let jn = pt.normal_impulse - old_n;

        let imp = n * jn;
        apply_vel_raw(va, wa, inv_mass_a, inv_i_a, dyn_a, imp, pt.r_a.cross(imp));
        apply_vel_raw(vb, wb, inv_mass_b, inv_i_b, dyn_b, -imp, -pt.r_b.cross(imp));
    }

    if pm.rolling_friction > 0.0 {
        let total_normal: f32 = pm.points[..pm.contact_count]
            .iter()
            .map(|p| p.normal_impulse)
            .sum();
        if total_normal > 0.0 {
            let max_roll = pm.rolling_friction * total_normal;
            let rel_ang = *wa - *wb;
            let rel_speed = rel_ang.length();
            let step_j =
                if rel_speed > PhysicsConstants::ROLLING_FRICTION_ANGULAR_VELOCITY_THRESHOLD {
                    let dir = rel_ang / rel_speed;
                    let inv_ang = (inv_i_a * dir).dot(dir) + (inv_i_b * dir).dot(dir);
                    if inv_ang > 1e-7 {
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
    bodies: &mut [SolverBody],
    use_bias: bool,
) {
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

#[inline]
pub(super) fn solve_contact_velocity_split(
    pm: &mut PrecomputedManifold,
    bodies: &[SolverBody],
    vp: &mut VelPair,
    use_bias: bool,
) {
    if pm.idx_a == pm.idx_b {
        return;
    }
    let ba = &bodies[pm.idx_a];
    let bb = &bodies[pm.idx_b];
    solve_contact_velocity_core(
        pm,
        &mut vp.va,
        &mut vp.wa,
        ba.inv_mass_vec,
        ba.inv_inertia,
        ba.is_dynamic,
        &mut vp.vb,
        &mut vp.wb,
        bb.inv_mass_vec,
        bb.inv_inertia,
        bb.is_dynamic,
        use_bias,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_contact_position_ngs_core(
    m: &ContactManifold,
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
    let n = m.normal;
    let eff_inv_mass_n = dir_inv_mass(inv_mass_a, n) + dir_inv_mass(inv_mass_b, n);
    let count = m.contact_count;

    let mut r_a = [Vec3::ZERO; 4];
    let mut r_b = [Vec3::ZERO; 4];
    let mut c_target = [0.0_f32; 4];
    let mut active = [false; 4];

    for i in 0..count {
        let cp = &m.contacts[i];
        if cp.penetration < 0.0 {
            continue;
        }
        let ra = pose_a.orientation * cp.local_point_a;
        let rb = pose_b.orientation * cp.local_point_b;
        let sep = ((pose_a.position + ra) - (pose_b.position + rb)).dot(n);
        let pen_live = -sep;
        if pen_live > PhysicsConstants::LINEAR_SLOP {
            r_a[i] = ra;
            r_b[i] = rb;
            c_target[i] = ((pen_live - PhysicsConstants::LINEAR_SLOP)
                * PhysicsConstants::POSITION_CORRECTION_FACTOR)
                .clamp(0.0, PhysicsConstants::MAX_LINEAR_CORRECTION);
            active[i] = c_target[i] > 1e-6;
        }
    }

    let mut solved = [false; 4];
    if count >= 2 && active[0] && active[1] {
        let ra0 = pose_a.orientation * m.contacts[0].local_point_a;
        let rb0 = pose_b.orientation * m.contacts[0].local_point_b;
        let ra1 = pose_a.orientation * m.contacts[1].local_point_a;
        let rb1 = pose_b.orientation * m.contacts[1].local_point_b;
        let block = Block2x2::from_contact_pair_inertias(
            *inv_i_a,
            *inv_i_b,
            n,
            eff_inv_mass_n,
            (ra0, rb0),
            (ra1, rb1),
        );
        if block.valid {
            let (dp0, dp1) = block.solve_lcp(-c_target[0], -c_target[1]);
            let imp0 = n * dp0;
            let imp1 = n * dp1;
            let tot = imp0 + imp1;
            apply_ngs_raw(
                pose_a,
                inv_i_a,
                inv_mass_a,
                mp_a,
                locked_a,
                dyn_a,
                tot,
                ra0.cross(imp0) + ra1.cross(imp1),
            );
            apply_ngs_raw(
                pose_b,
                inv_i_b,
                inv_mass_b,
                mp_b,
                locked_b,
                dyn_b,
                -tot,
                -(rb0.cross(imp0) + rb1.cross(imp1)),
            );
            solved[0] = true;
            solved[1] = true;
        }
    }
    if count == 4 {
        let ra2 = pose_a.orientation * m.contacts[2].local_point_a;
        let rb2 = pose_b.orientation * m.contacts[2].local_point_b;
        let ra3 = pose_a.orientation * m.contacts[3].local_point_a;
        let rb3 = pose_b.orientation * m.contacts[3].local_point_b;
        let pen2 = -((pose_a.position + ra2) - (pose_b.position + rb2)).dot(n);
        let pen3 = -((pose_a.position + ra3) - (pose_b.position + rb3)).dot(n);
        let c2 = if m.contacts[2].penetration >= 0.0 && pen2 > PhysicsConstants::LINEAR_SLOP {
            ((pen2 - PhysicsConstants::LINEAR_SLOP) * PhysicsConstants::POSITION_CORRECTION_FACTOR)
                .clamp(0.0, PhysicsConstants::MAX_LINEAR_CORRECTION)
        } else {
            0.0
        };
        let c3 = if m.contacts[3].penetration >= 0.0 && pen3 > PhysicsConstants::LINEAR_SLOP {
            ((pen3 - PhysicsConstants::LINEAR_SLOP) * PhysicsConstants::POSITION_CORRECTION_FACTOR)
                .clamp(0.0, PhysicsConstants::MAX_LINEAR_CORRECTION)
        } else {
            0.0
        };
        if c2 > 1e-6 && c3 > 1e-6 {
            let eff_n = dir_inv_mass(inv_mass_a, n) + dir_inv_mass(inv_mass_b, n);
            let block = Block2x2::from_contact_pair_inertias(
                *inv_i_a,
                *inv_i_b,
                n,
                eff_n,
                (ra2, rb2),
                (ra3, rb3),
            );
            if block.valid {
                let (dp2, dp3) = block.solve_lcp(-c2, -c3);
                let imp2 = n * dp2;
                let imp3 = n * dp3;
                let tot = imp2 + imp3;
                apply_ngs_raw(
                    pose_a,
                    inv_i_a,
                    inv_mass_a,
                    mp_a,
                    locked_a,
                    dyn_a,
                    tot,
                    ra2.cross(imp2) + ra3.cross(imp3),
                );
                apply_ngs_raw(
                    pose_b,
                    inv_i_b,
                    inv_mass_b,
                    mp_b,
                    locked_b,
                    dyn_b,
                    -tot,
                    -(rb2.cross(imp2) + rb3.cross(imp3)),
                );
                solved[2] = true;
                solved[3] = true;
            }
        } else {
            if m.contacts[2].penetration >= 0.0 && c2 <= 1e-6 {
                solved[2] = true;
            }
            if m.contacts[3].penetration >= 0.0 && c3 <= 1e-6 {
                solved[3] = true;
            }
        }
    }

    for i in 0..count {
        if solved[i] {
            continue;
        }
        let cp = &m.contacts[i];
        if cp.penetration < 0.0 {
            continue;
        }
        let ra = pose_a.orientation * cp.local_point_a;
        let rb = pose_b.orientation * cp.local_point_b;
        let sep = ((pose_a.position + ra) - (pose_b.position + rb)).dot(n);
        let pen_live = -sep;
        if pen_live <= PhysicsConstants::LINEAR_SLOP {
            continue;
        }
        let c = ((pen_live - PhysicsConstants::LINEAR_SLOP)
            * PhysicsConstants::POSITION_CORRECTION_FACTOR)
            .clamp(0.0, PhysicsConstants::MAX_LINEAR_CORRECTION);
        let ra_n = ra.cross(n);
        let rb_n = rb.cross(n);
        let inv_n = dir_inv_mass(inv_mass_a, n)
            + dir_inv_mass(inv_mass_b, n)
            + (*inv_i_a * ra_n).dot(ra_n)
            + (*inv_i_b * rb_n).dot(rb_n);
        if inv_n > 1e-7 {
            let dp = c / inv_n;
            let imp = n * dp;
            apply_ngs_raw(
                pose_a,
                inv_i_a,
                inv_mass_a,
                mp_a,
                locked_a,
                dyn_a,
                imp,
                ra.cross(imp),
            );
            apply_ngs_raw(
                pose_b,
                inv_i_b,
                inv_mass_b,
                mp_b,
                locked_b,
                dyn_b,
                -imp,
                -rb.cross(imp),
            );
        }
    }
}

pub(super) fn solve_contact_position_ngs(
    m: &ContactManifold,
    bodies: &mut [SolverBody],
    ia: usize,
    ib: usize,
) {
    let Some((ba, bb)) = pair_mut(bodies, ia, ib) else {
        return;
    };
    solve_contact_position_ngs_core(
        m,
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
pub(super) fn solve_contact_position_ngs_split(
    m: &ContactManifold,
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
    solve_contact_position_ngs_core(
        m,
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
