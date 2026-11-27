use super::coloring::{
    apply_permutation_in_place, color_constraints, ColorBuckets, COLORING_THRESHOLD,
    MIN_RAYON_BUCKET_SIZE, MIN_RAYON_CHUNK_SIZE,
};
use super::contact::{
    solve_contact_position_ngs, solve_contact_position_ngs_split, solve_contact_velocity,
    solve_contact_velocity_split,
};
use super::joint::{
    prepare_and_warm_start_joint, prepare_and_warm_start_joint_split, solve_joint_position_ngs,
    solve_joint_position_ngs_split, solve_joint_velocity, solve_joint_velocity_split,
};
use super::pcg::{
    solve_ball_socket_position_pcg, solve_ball_socket_velocity_pcg,
    solve_distance_position_pcg, solve_distance_velocity_pcg,
};
use super::types::{
    apply_vel_raw, dir_inv_mass, Block2x2, IslandWork, NgsPair, PcgScratch, PrecomputedManifold,
    PrecomputedPoint, SolverBody, VelPair, WARM_START_CONTACT_FACTOR, WARM_START_TANGENT_FACTOR,
};
use crate::joint::{Joint, JointBreakEvent, JointKind};
use baryon_collision::ContactManifold;
use baryon_core::{try_normalize_vec3, LockAxis, PhysicsConstants};
use glam::Vec3;
use rayon::prelude::*;

#[derive(Clone)]
struct ColoredJoint {
    orig_j_idx: usize,
    ia: usize,
    ib: usize,
    joint: Joint,
}

#[derive(Clone, Copy)]
struct ColoredItem {
    idx: usize,
    ia: usize,
    ib: usize,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn prestep_contact_core(
    m: &mut ContactManifold,
    idx_a: usize,
    idx_b: usize,
    ba: &SolverBody,
    bb: &SolverBody,
    inv_dt: f32,
) -> PrecomputedManifold {
    m.compute_tangents();

    let restitution = m
        .restitution_override
        .unwrap_or_else(|| ba.restitution.max(bb.restitution));
    let friction = m
        .friction_override
        .unwrap_or_else(|| (ba.friction * bb.friction).sqrt());
    let rolling_friction = m
        .rolling_friction_override
        .unwrap_or_else(|| ba.rolling_friction.max(bb.rolling_friction));

    let eff_inv_mass_n =
        dir_inv_mass(ba.inv_mass_vec, m.normal) + dir_inv_mass(bb.inv_mass_vec, m.normal);
    let eff_inv_mass_t1 =
        dir_inv_mass(ba.inv_mass_vec, m.tangent1) + dir_inv_mass(bb.inv_mass_vec, m.tangent1);
    let eff_inv_mass_t2 =
        dir_inv_mass(ba.inv_mass_vec, m.tangent2) + dir_inv_mass(bb.inv_mass_vec, m.tangent2);

    let mut points = [PrecomputedPoint::default(); 4];
    for (i, src) in m.contacts[..m.contact_count].iter_mut().enumerate() {
        src.split_impulse = 0.0;
        if src.penetration < 0.0 {
            src.normal_impulse = 0.0;
            src.tangent_impulse1 = 0.0;
            src.tangent_impulse2 = 0.0;
        }
        let r_a = ba.pose.orientation * src.local_point_a;
        let r_b = bb.pose.orientation * src.local_point_b;

        let r_a_n = r_a.cross(m.normal);
        let r_b_n = r_b.cross(m.normal);
        let inv_n = eff_inv_mass_n
            + (ba.inv_inertia * r_a_n).dot(r_a_n)
            + (bb.inv_inertia * r_b_n).dot(r_b_n);
        let normal_mass = if inv_n > 1e-7 { 1.0 / inv_n } else { 0.0 };

        let r_a_t1 = r_a.cross(m.tangent1);
        let r_b_t1 = r_b.cross(m.tangent1);
        let inv_t1 = eff_inv_mass_t1
            + (ba.inv_inertia * r_a_t1).dot(r_a_t1)
            + (bb.inv_inertia * r_b_t1).dot(r_b_t1);
        let tangent_mass1 = if inv_t1 > 1e-7 { 1.0 / inv_t1 } else { 0.0 };

        let r_a_t2 = r_a.cross(m.tangent2);
        let r_b_t2 = r_b.cross(m.tangent2);
        let inv_t2 = eff_inv_mass_t2
            + (ba.inv_inertia * r_a_t2).dot(r_a_t2)
            + (bb.inv_inertia * r_b_t2).dot(r_b_t2);
        let tangent_mass2 = if inv_t2 > 1e-7 { 1.0 / inv_t2 } else { 0.0 };

        let v_a = ba.linear_velocity + ba.angular_velocity.cross(r_a);
        let v_b = bb.linear_velocity + bb.angular_velocity.cross(r_b);
        let normal_vel = (v_a - v_b).dot(m.normal);

        let mut velocity_bias = 0.0;
        if src.penetration < 0.0 {
            velocity_bias = src.penetration * inv_dt;
        } else if normal_vel < -PhysicsConstants::RESTITUTION_VELOCITY_THRESHOLD {
            velocity_bias = -restitution * normal_vel;
        }
        src.velocity_bias = velocity_bias;

        points[i] = PrecomputedPoint {
            r_a,
            r_b,
            normal_mass,
            tangent_mass1,
            tangent_mass2,
            velocity_bias,
            normal_impulse: src.normal_impulse * WARM_START_CONTACT_FACTOR,
            tangent_impulse1: src.tangent_impulse1 * WARM_START_TANGENT_FACTOR,
            tangent_impulse2: src.tangent_impulse2 * WARM_START_TANGENT_FACTOR,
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
        idx_a,
        idx_b,
        normal: m.normal,
        tangent1: m.tangent1,
        tangent2: m.tangent2,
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
#[allow(clippy::too_many_arguments)]
fn warm_start_contact_core(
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
        let total_imp = pm.normal * pt.normal_impulse
            + pm.tangent1 * pt.tangent_impulse1
            + pm.tangent2 * pt.tangent_impulse2;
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
fn scatter_vel_pairs_to_indices(
    bodies: &mut [SolverBody],
    indices: &[(usize, usize)],
    vel_pairs: &[VelPair],
) {
    for (vp, &(ia, ib)) in vel_pairs.iter().zip(indices.iter()) {
        if ia == ib {
            continue;
        }
        if bodies[ia].is_dynamic {
            bodies[ia].linear_velocity = vp.va;
            bodies[ia].angular_velocity = vp.wa;
        }
        if bodies[ib].is_dynamic {
            bodies[ib].linear_velocity = vp.vb;
            bodies[ib].angular_velocity = vp.wb;
        }
    }
}

#[inline]
fn apply_body_cleanup(sb: &mut SolverBody) {
    if sb.is_dynamic && !sb.locked_axes.is_empty() {
        if sb.locked_axes.contains(LockAxis::LINEAR_X) {
            sb.linear_velocity.x = 0.0;
        }
        if sb.locked_axes.contains(LockAxis::LINEAR_Y) {
            sb.linear_velocity.y = 0.0;
        }
        if sb.locked_axes.contains(LockAxis::LINEAR_Z) {
            sb.linear_velocity.z = 0.0;
        }
        if sb.locked_axes.contains(LockAxis::ANGULAR_X) {
            sb.angular_velocity.x = 0.0;
        }
        if sb.locked_axes.contains(LockAxis::ANGULAR_Y) {
            sb.angular_velocity.y = 0.0;
        }
        if sb.locked_axes.contains(LockAxis::ANGULAR_Z) {
            sb.angular_velocity.z = 0.0;
        }
    }
    if sb.is_dynamic {
        if sb.linear_velocity.length_squared() < PhysicsConstants::VELOCITY_DEAD_ZONE_SQ {
            sb.linear_velocity = Vec3::ZERO;
        }
        if sb.angular_velocity.length_squared() < PhysicsConstants::VELOCITY_DEAD_ZONE_SQ {
            sb.angular_velocity = Vec3::ZERO;
        }
    }
}

#[allow(clippy::too_many_lines)]
pub(super) fn solve_single_island_velocities(
    work: &mut IslandWork,
    delta_time: f32,
    velocity_iterations: usize,
    thread_count: usize,
) {
    let inv_dt = if delta_time > 1e-6 {
        1.0 / delta_time
    } else {
        0.0
    };

    // 1. Pre-step & warm-start contacts (NO Baumgarte velocity bias on discrete contacts!).
    let active_count = work
        .manifolds
        .iter()
        .filter(|(_, m)| !m.is_trigger_pair && m.contact_count > 0)
        .count();

    let mut vel_pairs: Vec<VelPair> = Vec::new();
    let (mut cached, contact_colors): (Vec<PrecomputedManifold>, Option<ColorBuckets>) =
        if active_count < COLORING_THRESHOLD {
            // Pass 1: Pre-step (work.bodies hızları HİÇ değişmiyor!)
            let mut out = Vec::with_capacity(active_count);
            for (m_idx, (_, m)) in work.manifolds.iter_mut().enumerate() {
                if m.is_trigger_pair || m.contact_count == 0 {
                    continue;
                }
                let (idx_a, idx_b) = work.manifold_indices[m_idx];
                let (ba, bb) = (&work.bodies[idx_a], &work.bodies[idx_b]);
                out.push(prestep_contact_core(m, idx_a, idx_b, ba, bb, inv_dt));
            }

            // Pass 2: Warm-start (tüm velocity_bias'lar hesaplandıktan SONRA hızları güncelle)
            for pm in &out {
                if pm.idx_a == pm.idx_b {
                    continue;
                }
                let (ba, bb) = (&work.bodies[pm.idx_a], &work.bodies[pm.idx_b]);
                let mut va = ba.linear_velocity;
                let mut wa = ba.angular_velocity;
                let mut vb = bb.linear_velocity;
                let mut wb = bb.angular_velocity;
                warm_start_contact_core(pm, ba, bb, &mut va, &mut wa, &mut vb, &mut wb);
                if work.bodies[pm.idx_a].is_dynamic {
                    work.bodies[pm.idx_a].linear_velocity = va;
                    work.bodies[pm.idx_a].angular_velocity = wa;
                }
                if work.bodies[pm.idx_b].is_dynamic {
                    work.bodies[pm.idx_b].linear_velocity = vb;
                    work.bodies[pm.idx_b].angular_velocity = wb;
                }
            }
            (out, None)
        } else {
            let colors = color_constraints(
                work.bodies.len(),
                |idx| work.bodies[idx].is_dynamic,
                work.manifold_indices
                    .iter()
                    .enumerate()
                    .filter(|&(m_idx, _)| {
                        let m = &work.manifolds[m_idx].1;
                        !m.is_trigger_pair && m.contact_count > 0
                    })
                    .map(|(m_idx, &pair)| (m_idx, pair)),
                active_count,
            );

            let total_ms = work.manifolds.len();
            let mut perm = Vec::with_capacity(total_ms);
            perm.extend_from_slice(&colors.order);
            if active_count < total_ms {
                for (m_idx, (_, m)) in work.manifolds.iter().enumerate() {
                    if m.is_trigger_pair || m.contact_count == 0 {
                        perm.push(m_idx);
                    }
                }
            }
            apply_permutation_in_place(&mut work.manifolds, &mut work.manifold_indices, &perm);

            let mut out = vec![PrecomputedManifold::default(); active_count];
            vel_pairs.resize(colors.max_bucket_len, VelPair::default());

            // Pass 1: Pre-step (read-only over work.bodies so restitution uses true pre-solver velocities).
            if thread_count > 1 && active_count >= MIN_RAYON_BUCKET_SIZE {
                let chunk = active_count
                    .div_ceil(thread_count.max(1))
                    .max(MIN_RAYON_CHUNK_SIZE);
                let bodies_ref = &work.bodies;
                work.manifolds[..active_count]
                    .par_chunks_mut(chunk)
                    .zip(work.manifold_indices[..active_count].par_chunks(chunk))
                    .zip(out[..active_count].par_chunks_mut(chunk))
                    .for_each(|((ms, idxs), pms)| {
                        for (((_, m), &(ia, ib)), pm) in
                            ms.iter_mut().zip(idxs.iter()).zip(pms.iter_mut())
                        {
                            *pm = prestep_contact_core(
                                m,
                                ia,
                                ib,
                                &bodies_ref[ia],
                                &bodies_ref[ib],
                                inv_dt,
                            );
                        }
                    });
            } else {
                for i in 0..active_count {
                    let (ia, ib) = work.manifold_indices[i];
                    out[i] = prestep_contact_core(
                        &mut work.manifolds[i].1,
                        ia,
                        ib,
                        &work.bodies[ia],
                        &work.bodies[ib],
                        inv_dt,
                    );
                }
            }

            // Pass 2: Warm-start (deterministic parallel/serial application across color buckets).
            for &(start, end) in &colors.ranges {
                let len = end - start;
                if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
                    let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
                    let bodies_ref = &work.bodies;
                    out[start..end]
                        .par_chunks(chunk)
                        .zip(vel_pairs[..len].par_chunks_mut(chunk))
                        .for_each(|(pms, vps)| {
                            for (pm, out_vp) in pms.iter().zip(vps.iter_mut()) {
                                let (ba, bb) = (&bodies_ref[pm.idx_a], &bodies_ref[pm.idx_b]);
                                let mut vp = VelPair {
                                    va: ba.linear_velocity,
                                    wa: ba.angular_velocity,
                                    vb: bb.linear_velocity,
                                    wb: bb.angular_velocity,
                                };
                                warm_start_contact_core(
                                    pm,
                                    ba,
                                    bb,
                                    &mut vp.va,
                                    &mut vp.wa,
                                    &mut vp.vb,
                                    &mut vp.wb,
                                );
                                *out_vp = vp;
                            }
                        });
                    scatter_vel_pairs_to_indices(
                        &mut work.bodies,
                        &work.manifold_indices[start..end],
                        &vel_pairs[..len],
                    );
                } else {
                    for pm in &out[start..end] {
                        if pm.idx_a == pm.idx_b {
                            continue;
                        }
                        let (ba, bb) = (&work.bodies[pm.idx_a], &work.bodies[pm.idx_b]);
                        let mut va = ba.linear_velocity;
                        let mut wa = ba.angular_velocity;
                        let mut vb = bb.linear_velocity;
                        let mut wb = bb.angular_velocity;
                        warm_start_contact_core(pm, ba, bb, &mut va, &mut wa, &mut vb, &mut wb);
                        if work.bodies[pm.idx_a].is_dynamic {
                            work.bodies[pm.idx_a].linear_velocity = va;
                            work.bodies[pm.idx_a].angular_velocity = wa;
                        }
                        if work.bodies[pm.idx_b].is_dynamic {
                            work.bodies[pm.idx_b].linear_velocity = vb;
                            work.bodies[pm.idx_b].angular_velocity = wb;
                        }
                    }
                }
            }
            (out, Some(colors))
        };

    // 2. Prepare & warm-start ALL 7 joint types.
    if work.joints.len() < COLORING_THRESHOLD {
        for (j_idx, (_, joint)) in work.joints.iter_mut().enumerate() {
            let (ia, ib) = work.joint_indices[j_idx];
            prepare_and_warm_start_joint(joint, &mut work.bodies, ia, ib, delta_time);
        }
    } else {
        let ws_colors = color_constraints(
            work.bodies.len(),
            |idx| work.bodies[idx].is_dynamic,
            work.joint_indices.iter().copied().enumerate(),
            work.joints.len(),
        );
        if vel_pairs.len() < ws_colors.max_bucket_len {
            vel_pairs.resize(ws_colors.max_bucket_len, VelPair::default());
        }
        let mut ws_joints: Vec<Joint> = Vec::new();
        let mut ws_indices: Vec<(usize, usize)> = Vec::new();
        for &(start, end) in &ws_colors.ranges {
            let len = end - start;
            if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
                ws_joints.clear();
                ws_indices.clear();
                ws_joints.reserve(len);
                ws_indices.reserve(len);
                for &orig_j_idx in &ws_colors.order[start..end] {
                    ws_joints.push(work.joints[orig_j_idx].1.clone());
                    ws_indices.push(work.joint_indices[orig_j_idx]);
                }
                let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
                let bodies_ref = &work.bodies;
                ws_joints
                    .par_chunks_mut(chunk)
                    .zip(ws_indices.par_chunks(chunk))
                    .zip(vel_pairs[..len].par_chunks_mut(chunk))
                    .for_each(|((js, idxs), vps)| {
                        for ((joint, &(ia, ib)), out_vp) in
                            js.iter_mut().zip(idxs.iter()).zip(vps.iter_mut())
                        {
                            let (ba, bb) = (&bodies_ref[ia], &bodies_ref[ib]);
                            let mut vp = VelPair {
                                va: ba.linear_velocity,
                                wa: ba.angular_velocity,
                                vb: bb.linear_velocity,
                                wb: bb.angular_velocity,
                            };
                            prepare_and_warm_start_joint_split(
                                joint, ia, ib, bodies_ref, &mut vp, delta_time,
                            );
                            *out_vp = vp;
                        }
                    });
                scatter_vel_pairs_to_indices(&mut work.bodies, &ws_indices, &vel_pairs[..len]);
                for (&orig_j_idx, j) in ws_colors.order[start..end].iter().zip(ws_joints.drain(..))
                {
                    work.joints[orig_j_idx].1 = j;
                }
            } else {
                for &orig_j_idx in &ws_colors.order[start..end] {
                    let (ia, ib) = work.joint_indices[orig_j_idx];
                    prepare_and_warm_start_joint(
                        &mut work.joints[orig_j_idx].1,
                        &mut work.bodies,
                        ia,
                        ib,
                        delta_time,
                    );
                }
            }
        }
    }

    let raw_bs_count = work
        .joints
        .iter()
        .filter(|(_, j)| {
            j.common.is_enabled
                && !j.common.is_broken
                && matches!(j.kind, JointKind::BallSocket { .. })
        })
        .count();
    let raw_dist_count = work
        .joints
        .iter()
        .filter(|(_, j)| {
            j.common.is_enabled
                && !j.common.is_broken
                && matches!(j.kind, JointKind::Distance { stiffness, .. } if stiffness >= 0.99)
        })
        .count();
    let use_bs_pcg = raw_bs_count >= 2;
    let use_dist_pcg = raw_dist_count >= 2;

    let mut non_pcg_orig_indices: Vec<usize> = Vec::new();
    for (j_idx, (_, joint)) in work.joints.iter().enumerate() {
        if !joint.common.is_enabled || joint.common.is_broken {
            continue;
        }
        if use_bs_pcg && matches!(joint.kind, JointKind::BallSocket { .. }) {
            continue;
        }
        if use_dist_pcg && j_kind_distance_stiff(joint) {
            continue;
        }
        non_pcg_orig_indices.push(j_idx);
    }

    let mut non_pcg_colored: Option<(ColorBuckets, Vec<ColoredJoint>)> =
        if non_pcg_orig_indices.len() >= COLORING_THRESHOLD {
            let colors = color_constraints(
                work.bodies.len(),
                |idx| work.bodies[idx].is_dynamic,
                non_pcg_orig_indices
                    .iter()
                    .map(|&j_idx| (j_idx, work.joint_indices[j_idx])),
                non_pcg_orig_indices.len(),
            );
            if vel_pairs.len() < colors.max_bucket_len {
                vel_pairs.resize(colors.max_bucket_len, VelPair::default());
            }
            let items: Vec<ColoredJoint> = colors
                .order
                .iter()
                .map(|&orig_j_idx| {
                    let (ia, ib) = work.joint_indices[orig_j_idx];
                    ColoredJoint {
                        orig_j_idx,
                        ia,
                        ib,
                        joint: work.joints[orig_j_idx].1.clone(),
                    }
                })
                .collect();
            Some((colors, items))
        } else {
            None
        };

    let mut scratch = PcgScratch::default();

    // 3. Velocity iterations.
    for _ in 0..velocity_iterations {
        if let Some(ref colors) = contact_colors {
            for &(start, end) in &colors.ranges {
                let len = end - start;
                if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
                    let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
                    let bodies_ref = &work.bodies;
                    cached[start..end]
                        .par_chunks_mut(chunk)
                        .zip(vel_pairs[..len].par_chunks_mut(chunk))
                        .for_each(|(pms, vps)| {
                            for (pm, out_vp) in pms.iter_mut().zip(vps.iter_mut()) {
                                let ba = &bodies_ref[pm.idx_a];
                                let bb = &bodies_ref[pm.idx_b];
                                let mut vp = VelPair {
                                    va: ba.linear_velocity,
                                    wa: ba.angular_velocity,
                                    vb: bb.linear_velocity,
                                    wb: bb.angular_velocity,
                                };
                                solve_contact_velocity_split(pm, bodies_ref, &mut vp, true);
                                *out_vp = vp;
                            }
                        });
                    for (vp, pm) in vel_pairs[..len].iter().zip(&cached[start..end]) {
                        if pm.idx_a == pm.idx_b {
                            continue;
                        }
                        if work.bodies[pm.idx_a].is_dynamic {
                            work.bodies[pm.idx_a].linear_velocity = vp.va;
                            work.bodies[pm.idx_a].angular_velocity = vp.wa;
                        }
                        if work.bodies[pm.idx_b].is_dynamic {
                            work.bodies[pm.idx_b].linear_velocity = vp.vb;
                            work.bodies[pm.idx_b].angular_velocity = vp.wb;
                        }
                    }
                } else {
                    for pm in &mut cached[start..end] {
                        solve_contact_velocity(pm, &mut work.bodies, true);
                    }
                }
            }
        } else {
            for pm in &mut cached {
                solve_contact_velocity(pm, &mut work.bodies, true);
            }
        }

        if use_bs_pcg {
            solve_ball_socket_velocity_pcg(
                &mut work.joints,
                &work.joint_indices,
                &mut work.bodies,
                &mut scratch,
            );
        }
        if use_dist_pcg {
            solve_distance_velocity_pcg(
                &mut work.joints,
                &work.joint_indices,
                &mut work.bodies,
                &mut scratch,
            );
        }

        if let Some((ref colors, ref mut items)) = non_pcg_colored {
            for &(start, end) in &colors.ranges {
                let len = end - start;
                if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
                    let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
                    let bodies_ref = &work.bodies;
                    items[start..end]
                        .par_chunks_mut(chunk)
                        .zip(vel_pairs[..len].par_chunks_mut(chunk))
                        .for_each(|(js, vps)| {
                            for (cj, out_vp) in js.iter_mut().zip(vps.iter_mut()) {
                                let ba = &bodies_ref[cj.ia];
                                let bb = &bodies_ref[cj.ib];
                                let mut vp = VelPair {
                                    va: ba.linear_velocity,
                                    wa: ba.angular_velocity,
                                    vb: bb.linear_velocity,
                                    wb: bb.angular_velocity,
                                };
                                solve_joint_velocity_split(
                                    &mut cj.joint,
                                    cj.ia,
                                    cj.ib,
                                    bodies_ref,
                                    &mut vp,
                                    delta_time,
                                );
                                *out_vp = vp;
                            }
                        });
                    for (vp, cj) in vel_pairs[..len].iter().zip(&items[start..end]) {
                        if cj.ia == cj.ib {
                            continue;
                        }
                        if work.bodies[cj.ia].is_dynamic {
                            work.bodies[cj.ia].linear_velocity = vp.va;
                            work.bodies[cj.ia].angular_velocity = vp.wa;
                        }
                        if work.bodies[cj.ib].is_dynamic {
                            work.bodies[cj.ib].linear_velocity = vp.vb;
                            work.bodies[cj.ib].angular_velocity = vp.wb;
                        }
                    }
                } else {
                    for cj in &mut items[start..end] {
                        solve_joint_velocity(
                            &mut cj.joint,
                            &mut work.bodies,
                            cj.ia,
                            cj.ib,
                            delta_time,
                        );
                    }
                }
            }
        } else {
            for &j_idx in &non_pcg_orig_indices {
                let (ia, ib) = work.joint_indices[j_idx];
                solve_joint_velocity(
                    &mut work.joints[j_idx].1,
                    &mut work.bodies,
                    ia,
                    ib,
                    delta_time,
                );
            }
        }
    }

    // Write back non-PCG joint accumulated impulses before relaxation & breakage.
    if let Some((_, items)) = non_pcg_colored {
        for cj in items {
            work.joints[cj.orig_j_idx].1 = cj.joint;
        }
    }

    // 3b. Velocity relaxation pass (bias=0 for speculative/resting, preserving bounce velocity_bias > 0).
    for _ in 0..2 {
        if let Some(ref colors) = contact_colors {
            for &(start, end) in &colors.ranges {
                let len = end - start;
                if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
                    let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
                    let bodies_ref = &work.bodies;
                    cached[start..end]
                        .par_chunks_mut(chunk)
                        .zip(vel_pairs[..len].par_chunks_mut(chunk))
                        .for_each(|(pms, vps)| {
                            for (pm, out_vp) in pms.iter_mut().zip(vps.iter_mut()) {
                                let ba = &bodies_ref[pm.idx_a];
                                let bb = &bodies_ref[pm.idx_b];
                                let mut vp = VelPair {
                                    va: ba.linear_velocity,
                                    wa: ba.angular_velocity,
                                    vb: bb.linear_velocity,
                                    wb: bb.angular_velocity,
                                };
                                solve_contact_velocity_split(pm, bodies_ref, &mut vp, false);
                                *out_vp = vp;
                            }
                        });
                    for (vp, pm) in vel_pairs[..len].iter().zip(&cached[start..end]) {
                        if pm.idx_a == pm.idx_b {
                            continue;
                        }
                        if work.bodies[pm.idx_a].is_dynamic {
                            work.bodies[pm.idx_a].linear_velocity = vp.va;
                            work.bodies[pm.idx_a].angular_velocity = vp.wa;
                        }
                        if work.bodies[pm.idx_b].is_dynamic {
                            work.bodies[pm.idx_b].linear_velocity = vp.vb;
                            work.bodies[pm.idx_b].angular_velocity = vp.wb;
                        }
                    }
                } else {
                    for pm in &mut cached[start..end] {
                        solve_contact_velocity(pm, &mut work.bodies, false);
                    }
                }
            }
        } else {
            for pm in &mut cached {
                solve_contact_velocity(pm, &mut work.bodies, false);
            }
        }
    }

    // 4. Accurate Euclidean reaction impulse & joint breakage evaluation.
    for (j_idx, (jh, joint)) in work.joints.iter_mut().enumerate() {
        if !joint.common.is_enabled || joint.common.is_broken {
            continue;
        }
        let (ia, _) = work.joint_indices[j_idx];
        let body_a_orient = work.bodies[ia].pose.orientation;
        match &joint.kind {
            JointKind::Distance {
                accumulated_impulse,
                ..
            }
            | JointKind::Spring {
                accumulated_impulse,
                ..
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
                let axis_w =
                    try_normalize_vec3(body_a_orient * *hinge_axis_local_a).unwrap_or(Vec3::X);
                let total_ang =
                    *acc_impulse_hinge + axis_w * (*acc_motor_impulse + *acc_limit_impulse);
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
                joint.common.applied_impulse_angular =
                    acc_swing_impulse.abs() + acc_twist_impulse.abs();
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
            work.broken_events.push(JointBreakEvent {
                joint: *jh,
                body_a: joint.common.body_a,
                body_b: joint.common.body_b,
                break_impulse: joint.common.applied_impulse_linear,
            });
        }
    }

    // 6. Write accumulated impulses back to manifolds and enforce locked axes on velocities.
    if contact_colors.is_some() {
        for ((_, m), pm) in work.manifolds[..active_count]
            .iter_mut()
            .zip(cached.iter())
        {
            for (dst, pt) in m.contacts[..m.contact_count]
                .iter_mut()
                .zip(pm.points[..pm.contact_count].iter())
            {
                dst.normal_impulse = pt.normal_impulse;
                dst.tangent_impulse1 = pt.tangent_impulse1;
                dst.tangent_impulse2 = pt.tangent_impulse2;
            }
        }
    } else {
        let mut cached_idx = 0usize;
        for (_, m) in &mut work.manifolds {
            if m.is_trigger_pair || m.contact_count == 0 {
                continue;
            }
            let pm = &cached[cached_idx];
            cached_idx += 1;
            for (dst, pt) in m.contacts[..m.contact_count]
                .iter_mut()
                .zip(pm.points[..pm.contact_count].iter())
            {
                dst.normal_impulse = pt.normal_impulse;
                dst.tangent_impulse1 = pt.tangent_impulse1;
                dst.tangent_impulse2 = pt.tangent_impulse2;
            }
        }
    }

    if thread_count > 1 && work.bodies.len() >= MIN_RAYON_BUCKET_SIZE {
        let chunk = work
            .bodies
            .len()
            .div_ceil(thread_count.max(1))
            .max(MIN_RAYON_CHUNK_SIZE);
        work.bodies.par_chunks_mut(chunk).for_each(|slice| {
            for sb in slice {
                apply_body_cleanup(sb);
            }
        });
    } else {
        for sb in &mut work.bodies {
            apply_body_cleanup(sb);
        }
    }
}

#[inline]
fn j_kind_distance_stiff(joint: &Joint) -> bool {
    matches!(joint.kind, JointKind::Distance { stiffness, .. } if stiffness >= 0.99)
}

// ==================== Post-Integration Non-Linear Gauss-Seidel (NGS) ====================

#[inline]
fn scatter_ngs_pairs(bodies: &mut [SolverBody], items: &[ColoredItem], ngs_pairs: &[NgsPair]) {
    for (np, item) in ngs_pairs.iter().zip(items.iter()) {
        if item.ia == item.ib {
            continue;
        }
        if bodies[item.ia].is_dynamic {
            bodies[item.ia].pose = np.pose_a;
            bodies[item.ia].inv_inertia = np.inv_i_a;
            bodies[item.ia].mass_props.inverse_inertia_tensor = np.inv_i_a;
        }
        if bodies[item.ib].is_dynamic {
            bodies[item.ib].pose = np.pose_b;
            bodies[item.ib].inv_inertia = np.inv_i_b;
            bodies[item.ib].mass_props.inverse_inertia_tensor = np.inv_i_b;
        }
    }
}

#[allow(clippy::too_many_lines)]
pub(super) fn solve_single_island_positions_ngs(
    work: &mut IslandWork,
    delta_time: f32,
    position_iterations: usize,
    thread_count: usize,
) {
    if delta_time <= 0.0 {
        return;
    }

    let active_contact_count = work
        .manifolds
        .iter()
        .filter(|(_, m)| !m.is_trigger_pair && m.contact_count > 0)
        .count();

    let contact_colored: Option<(ColorBuckets, Vec<ColoredItem>)> =
        if active_contact_count >= COLORING_THRESHOLD {
            let colors = color_constraints(
                work.bodies.len(),
                |idx| work.bodies[idx].is_dynamic,
                work.manifold_indices
                    .iter()
                    .enumerate()
                    .filter(|&(m_idx, _)| {
                        let m = &work.manifolds[m_idx].1;
                        !m.is_trigger_pair && m.contact_count > 0
                    })
                    .map(|(m_idx, &pair)| (m_idx, pair)),
                active_contact_count,
            );
            let items: Vec<ColoredItem> = colors
                .order
                .iter()
                .map(|&m_idx| {
                    let (ia, ib) = work.manifold_indices[m_idx];
                    ColoredItem {
                        idx: m_idx,
                        ia,
                        ib,
                    }
                })
                .collect();
            Some((colors, items))
        } else {
            None
        };

    let raw_bs_count = work
        .joints
        .iter()
        .filter(|(_, j)| {
            j.common.is_enabled
                && !j.common.is_broken
                && matches!(j.kind, JointKind::BallSocket { .. })
        })
        .count();
    let raw_dist_count = work
        .joints
        .iter()
        .filter(|(_, j)| {
            j.common.is_enabled
                && !j.common.is_broken
                && matches!(j.kind, JointKind::Distance { stiffness, .. } if stiffness >= 0.99)
        })
        .count();
    let use_bs_pcg = raw_bs_count >= 2;
    let use_dist_pcg = raw_dist_count >= 2;

    let mut non_pcg_indices: Vec<usize> = Vec::new();
    for (j_idx, (_, joint)) in work.joints.iter().enumerate() {
        if !joint.common.is_enabled || joint.common.is_broken {
            continue;
        }
        if use_bs_pcg && matches!(joint.kind, JointKind::BallSocket { .. }) {
            continue;
        }
        if use_dist_pcg && j_kind_distance_stiff(joint) {
            continue;
        }
        non_pcg_indices.push(j_idx);
    }

    let joint_colored: Option<(ColorBuckets, Vec<ColoredItem>)> =
        if non_pcg_indices.len() >= COLORING_THRESHOLD {
            let colors = color_constraints(
                work.bodies.len(),
                |idx| work.bodies[idx].is_dynamic,
                non_pcg_indices
                    .iter()
                    .map(|&j_idx| (j_idx, work.joint_indices[j_idx])),
                non_pcg_indices.len(),
            );
            let items: Vec<ColoredItem> = colors
                .order
                .iter()
                .map(|&j_idx| {
                    let (ia, ib) = work.joint_indices[j_idx];
                    ColoredItem {
                        idx: j_idx,
                        ia,
                        ib,
                    }
                })
                .collect();
            Some((colors, items))
        } else {
            None
        };

    let max_bucket = contact_colored
        .as_ref()
        .map_or(0, |(c, _)| c.max_bucket_len)
        .max(joint_colored.as_ref().map_or(0, |(c, _)| c.max_bucket_len));
    let mut ngs_pairs: Vec<NgsPair> = vec![NgsPair::default(); max_bucket];

    let mut scratch = PcgScratch::default();

    for _ in 0..position_iterations {
        if let Some((ref colors, ref items)) = contact_colored {
            for &(start, end) in &colors.ranges {
                let len = end - start;
                if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
                    let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
                    let bodies_ref = &work.bodies;
                    let manifolds_ref = &work.manifolds;
                    items[start..end]
                        .par_chunks(chunk)
                        .zip(ngs_pairs[..len].par_chunks_mut(chunk))
                        .for_each(|(cs, nps)| {
                            for (item, out_np) in cs.iter().zip(nps.iter_mut()) {
                                let ba = &bodies_ref[item.ia];
                                let bb = &bodies_ref[item.ib];
                                let mut np = NgsPair {
                                    pose_a: ba.pose,
                                    inv_i_a: ba.inv_inertia,
                                    pose_b: bb.pose,
                                    inv_i_b: bb.inv_inertia,
                                };
                                solve_contact_position_ngs_split(
                                    &manifolds_ref[item.idx].1,
                                    item.ia,
                                    item.ib,
                                    bodies_ref,
                                    &mut np,
                                );
                                *out_np = np;
                            }
                        });
                    scatter_ngs_pairs(&mut work.bodies, &items[start..end], &ngs_pairs[..len]);
                } else {
                    for item in &items[start..end] {
                        solve_contact_position_ngs(
                            &work.manifolds[item.idx].1,
                            &mut work.bodies,
                            item.ia,
                            item.ib,
                        );
                    }
                }
            }
        } else {
            for (m_idx, (_, m)) in work.manifolds.iter().enumerate() {
                if m.is_trigger_pair || m.contact_count == 0 {
                    continue;
                }
                let (ia, ib) = work.manifold_indices[m_idx];
                solve_contact_position_ngs(m, &mut work.bodies, ia, ib);
            }
        }

        if use_bs_pcg {
            solve_ball_socket_position_pcg(
                &work.joints,
                &work.joint_indices,
                &mut work.bodies,
                &mut scratch,
            );
        }
        if use_dist_pcg {
            solve_distance_position_pcg(
                &work.joints,
                &work.joint_indices,
                &mut work.bodies,
                &mut scratch,
            );
        }

        if let Some((ref colors, ref items)) = joint_colored {
            for &(start, end) in &colors.ranges {
                let len = end - start;
                if thread_count > 1 && len >= MIN_RAYON_BUCKET_SIZE {
                    let chunk = len.div_ceil(thread_count.max(1)).max(MIN_RAYON_CHUNK_SIZE);
                    let bodies_ref = &work.bodies;
                    let joints_ref = &work.joints;
                    items[start..end]
                        .par_chunks(chunk)
                        .zip(ngs_pairs[..len].par_chunks_mut(chunk))
                        .for_each(|(js, nps)| {
                            for (item, out_np) in js.iter().zip(nps.iter_mut()) {
                                let ba = &bodies_ref[item.ia];
                                let bb = &bodies_ref[item.ib];
                                let mut np = NgsPair {
                                    pose_a: ba.pose,
                                    inv_i_a: ba.inv_inertia,
                                    pose_b: bb.pose,
                                    inv_i_b: bb.inv_inertia,
                                };
                                solve_joint_position_ngs_split(
                                    &joints_ref[item.idx].1,
                                    item.ia,
                                    item.ib,
                                    bodies_ref,
                                    &mut np,
                                );
                                *out_np = np;
                            }
                        });
                    scatter_ngs_pairs(&mut work.bodies, &items[start..end], &ngs_pairs[..len]);
                } else {
                    for item in &items[start..end] {
                        solve_joint_position_ngs(
                            &work.joints[item.idx].1,
                            &mut work.bodies,
                            item.ia,
                            item.ib,
                        );
                    }
                }
            }
        } else {
            for &j_idx in &non_pcg_indices {
                let (ia, ib) = work.joint_indices[j_idx];
                solve_joint_position_ngs(&work.joints[j_idx].1, &mut work.bodies, ia, ib);
            }
        }
    }
}
