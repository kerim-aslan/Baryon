use crate::body::BodyRecord;
use crate::joint::{Joint, JointBreakEvent, JointKind};
use baryon_collision::ContactManifold;
use baryon_core::{
    try_inverse_mat3, try_normalize_vec3, BodyHandle, BodyPairKey, BodyType, JointHandle,
    LockAxis, PhysicsConstants, Pose,
};
use glam::{Mat3, Vec3};
use rayon::prelude::*;
use slotmap::SlotMap;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
struct SolverBody {
    handle: BodyHandle,
    pose: Pose,
    linear_velocity: Vec3,
    angular_velocity: Vec3,
    split_linear_velocity: Vec3,
    split_angular_velocity: Vec3,
    inv_mass_vec: Vec3,
    inv_mass_scalar: f32,
    inv_inertia: Mat3,
    friction: f32,
    restitution: f32,
    locked_axes: LockAxis,
    is_dynamic: bool,
}

impl SolverBody {
    fn from_record(handle: BodyHandle, rec: &BodyRecord) -> Self {
        let is_dynamic = rec.state.body_type == BodyType::Dynamic && !rec.state.is_sleeping;
        let inv_m = if is_dynamic {
            rec.mass_props.inverse_mass
        } else {
            0.0
        };
        let inv_mass_vec = compute_inv_mass_vec(inv_m, rec.state.locked_axes);
        let inv_inertia = if is_dynamic {
            rec.mass_props.inverse_inertia_tensor
        } else {
            Mat3::ZERO
        };
        Self {
            handle,
            pose: rec.pose,
            linear_velocity: rec.motion.linear_velocity,
            angular_velocity: rec.motion.angular_velocity,
            split_linear_velocity: rec.motion.split_linear_velocity,
            split_angular_velocity: rec.motion.split_angular_velocity,
            inv_mass_vec,
            inv_mass_scalar: inv_m,
            inv_inertia,
            friction: rec.material.friction,
            restitution: rec.material.restitution,
            locked_axes: rec.state.locked_axes,
            is_dynamic,
        }
    }
}

#[inline]
fn compute_inv_mass_vec(inv_mass: f32, locked: LockAxis) -> Vec3 {
    Vec3::new(
        if locked.contains(LockAxis::LINEAR_X) {
            0.0
        } else {
            inv_mass
        },
        if locked.contains(LockAxis::LINEAR_Y) {
            0.0
        } else {
            inv_mass
        },
        if locked.contains(LockAxis::LINEAR_Z) {
            0.0
        } else {
            inv_mass
        },
    )
}

#[inline]
fn dir_inv_mass(inv_mass_vec: Vec3, dir: Vec3) -> f32 {
    dir.x * dir.x * inv_mass_vec.x
        + dir.y * dir.y * inv_mass_vec.y
        + dir.z * dir.z * inv_mass_vec.z
}

#[inline]
fn apply_dir_impulse(impulse: Vec3, inv_mass_vec: Vec3) -> Vec3 {
    impulse * inv_mass_vec
}

#[inline]
fn pair_mut<T>(slice: &mut [T], a: usize, b: usize) -> Option<(&mut T, &mut T)> {
    if a == b || a >= slice.len() || b >= slice.len() {
        return None;
    }
    if a < b {
        let (left, right) = slice.split_at_mut(b);
        Some((&mut left[a], &mut right[0]))
    } else {
        let (left, right) = slice.split_at_mut(a);
        Some((&mut right[0], &mut left[b]))
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PrecomputedPoint {
    r_a: Vec3,
    r_b: Vec3,
    normal_mass: f32,
    tangent_mass1: f32,
    tangent_mass2: f32,
    velocity_bias: f32,
    split_bias: f32,
    normal_impulse: f32,
    tangent_impulse1: f32,
    tangent_impulse2: f32,
    split_impulse: f32,
}

#[derive(Debug, Clone, Copy, Default)]
struct Block2x2 {
    valid: bool,
    k00: f32,
    k11: f32,
    k01: f32,
    m00: f32,
    m11: f32,
    m01: f32,
}

impl Block2x2 {
    fn from_points(
        ba: &SolverBody,
        bb: &SolverBody,
        normal: Vec3,
        eff_inv_mass_n: f32,
        p0: &PrecomputedPoint,
        p1: &PrecomputedPoint,
    ) -> Self {
        let ra0_n = p0.r_a.cross(normal);
        let rb0_n = p0.r_b.cross(normal);
        let ra1_n = p1.r_a.cross(normal);
        let rb1_n = p1.r_b.cross(normal);

        let k00 = eff_inv_mass_n
            + (ba.inv_inertia * ra0_n).dot(ra0_n)
            + (bb.inv_inertia * rb0_n).dot(rb0_n);
        let k11 = eff_inv_mass_n
            + (ba.inv_inertia * ra1_n).dot(ra1_n)
            + (bb.inv_inertia * rb1_n).dot(rb1_n);
        let k01 = eff_inv_mass_n
            + (ba.inv_inertia * ra0_n).dot(ra1_n)
            + (bb.inv_inertia * rb0_n).dot(rb1_n);

        // Box2D condition number check: ensure 2x2 mass matrix is well-conditioned.
        const MAX_CONDITION: f32 = 1000.0;
        let det = k00 * k11 - k01 * k01;
        if k00 > 1e-6 && k11 > 1e-6 && det > 1e-8 && (k00 * k00) < MAX_CONDITION * det {
            let inv_det = 1.0 / det;
            Self {
                valid: true,
                k00,
                k11,
                k01,
                m00: k11 * inv_det,
                m11: k00 * inv_det,
                m01: -k01 * inv_det,
            }
        } else {
            Self::default()
        }
    }

    /// Exact 2x2 LCP solver: finds `x >= 0` minimizing `0.5 x^T K x + b^T x`
    /// where `K * x - b >= 0` and `x^T (K * x - b) = 0`.
    #[inline]
    fn solve_lcp(&self, b0: f32, b1: f32) -> (f32, f32) {
        // Case 1: both contacts active (x0 > 0, x1 > 0) -> x = -K^{-1} b
        let x0 = -(self.m00 * b0 + self.m01 * b1);
        let x1 = -(self.m01 * b0 + self.m11 * b1);
        if x0 >= 0.0 && x1 >= 0.0 {
            return (x0, x1);
        }

        // Case 2: x0 = 0, x1 >= 0
        let x1_c2 = -b1 / self.k11;
        if x1_c2 >= 0.0 && (self.k01 * x1_c2 + b0) >= 0.0 {
            return (0.0, x1_c2);
        }

        // Case 3: x0 >= 0, x1 = 0
        let x0_c3 = -b0 / self.k00;
        if x0_c3 >= 0.0 && (self.k01 * x0_c3 + b1) >= 0.0 {
            return (x0_c3, 0.0);
        }

        // Case 4: both inactive (x0 = 0, x1 = 0)
        (0.0, 0.0)
    }
}

#[derive(Debug, Clone)]
struct PrecomputedManifold {
    idx_a: usize,
    idx_b: usize,
    normal: Vec3,
    tangent1: Vec3,
    tangent2: Vec3,
    friction: f32,
    contact_count: usize,
    points: [PrecomputedPoint; 4],
    block_01: Block2x2,
    block_23: Block2x2,
}

#[derive(Debug, Clone)]
struct IslandWork {
    bodies: Vec<SolverBody>,
    manifolds: Vec<(BodyPairKey, ContactManifold)>,
    manifold_indices: Vec<(usize, usize)>,
    joints: Vec<(JointHandle, Joint)>,
    joint_indices: Vec<(usize, usize)>,
    broken_events: Vec<JointBreakEvent>,
}

/// Deterministic, zero-unsafe parallel island solver.
#[allow(clippy::too_many_arguments)]
pub fn solve_islands(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    islands: &[Vec<BodyHandle>],
    manifolds: &mut BTreeMap<BodyPairKey, ContactManifold>,
    joints: &mut SlotMap<JointHandle, Joint>,
    joint_handles: &[JointHandle],
    delta_time: f32,
    velocity_iterations: usize,
    position_iterations: usize,
    thread_count: usize,
) -> Vec<JointBreakEvent> {
    if islands.is_empty() {
        return Vec::new();
    }

    let mut body_to_island: BTreeMap<BodyHandle, usize> = BTreeMap::new();
    for (isl_idx, island) in islands.iter().enumerate() {
        for &h in island {
            body_to_island.insert(h, isl_idx);
        }
    }

    let mut island_manifolds: Vec<Vec<(BodyPairKey, ContactManifold)>> = vec![Vec::new(); islands.len()];
    for (key, manifold) in manifolds.iter() {
        if let Some(&isl) = body_to_island
            .get(&manifold.body_a)
            .or_else(|| body_to_island.get(&manifold.body_b))
        {
            island_manifolds[isl].push((*key, manifold.clone()));
        }
    }

    let mut island_joints: Vec<Vec<(JointHandle, Joint)>> = vec![Vec::new(); islands.len()];
    for &jh in joint_handles {
        let Some(joint) = joints.get(jh) else {
            continue;
        };
        if !joint.common.is_enabled || joint.common.is_broken {
            continue;
        }
        if let Some(&isl) = body_to_island
            .get(&joint.common.body_a)
            .or_else(|| body_to_island.get(&joint.common.body_b))
        {
            island_joints[isl].push((jh, joint.clone()));
        }
    }

    let mut works: Vec<IslandWork> = Vec::new();
    for isl_idx in 0..islands.len() {
        let mut ms = core::mem::take(&mut island_manifolds[isl_idx]);
        let js = core::mem::take(&mut island_joints[isl_idx]);
        if ms.is_empty() && js.is_empty() {
            continue;
        }

        // Bottom-up deterministic sorting for tall stack stability.
        if ms.len() > 1 {
            ms.sort_by(|(_, a), (_, b)| {
                let ya = bodies.get(a.body_a).map_or(1e9, |r| r.pose.position.y);
                let yb = bodies.get(a.body_b).map_or(1e9, |r| r.pose.position.y);
                let low_a = ya.min(yb);

                let ya2 = bodies.get(b.body_a).map_or(1e9, |r| r.pose.position.y);
                let yb2 = bodies.get(b.body_b).map_or(1e9, |r| r.pose.position.y);
                let low_b = ya2.min(yb2);

                low_a
                    .total_cmp(&low_b)
                    .then_with(|| a.body_a.cmp(&b.body_a))
                    .then_with(|| a.body_b.cmp(&b.body_b))
            });
        }

        let mut local_bodies: Vec<SolverBody> = Vec::new();
        let mut local_map: BTreeMap<BodyHandle, usize> = BTreeMap::new();
        let mut get_or_add = |h: BodyHandle| -> Option<usize> {
            if let Some(&idx) = local_map.get(&h) {
                return Some(idx);
            }
            let rec = bodies.get(h)?;
            let idx = local_bodies.len();
            local_bodies.push(SolverBody::from_record(h, rec));
            local_map.insert(h, idx);
            Some(idx)
        };

        let mut manifold_indices = Vec::with_capacity(ms.len());
        let mut valid_ms = Vec::with_capacity(ms.len());
        for (key, m) in ms {
            if let (Some(ia), Some(ib)) = (get_or_add(m.body_a), get_or_add(m.body_b)) {
                if ia != ib {
                    manifold_indices.push((ia, ib));
                    valid_ms.push((key, m));
                }
            }
        }

        let mut joint_indices = Vec::with_capacity(js.len());
        let mut valid_js = Vec::with_capacity(js.len());
        for (jh, j) in js {
            if let (Some(ia), Some(ib)) = (get_or_add(j.common.body_a), get_or_add(j.common.body_b))
            {
                if ia != ib {
                    joint_indices.push((ia, ib));
                    valid_js.push((jh, j));
                }
            }
        }

        works.push(IslandWork {
            bodies: local_bodies,
            manifolds: valid_ms,
            manifold_indices,
            joints: valid_js,
            joint_indices,
            broken_events: Vec::new(),
        });
    }

    if thread_count > 1 && works.len() > 1 {
        works.par_iter_mut().for_each(|work| {
            solve_single_island(work, delta_time, velocity_iterations, position_iterations);
        });
    } else {
        for work in &mut works {
            solve_single_island(work, delta_time, velocity_iterations, position_iterations);
        }
    }

    let mut all_break_events = Vec::new();
    for work in works {
        for sb in &work.bodies {
            if sb.is_dynamic {
                if let Some(dst) = bodies.get_mut(sb.handle) {
                    dst.motion.linear_velocity = sb.linear_velocity;
                    dst.motion.angular_velocity = sb.angular_velocity;
                    dst.motion.split_linear_velocity = sb.split_linear_velocity;
                    dst.motion.split_angular_velocity = sb.split_angular_velocity;
                }
            }
        }
        for (key, m) in work.manifolds {
            manifolds.insert(key, m);
        }
        for (jh, j) in work.joints {
            if let Some(dst) = joints.get_mut(jh) {
                *dst = j;
            }
        }
        for ev in work.broken_events {
            if let Some(b) = bodies.get_mut(ev.body_a) {
                b.wake();
            }
            if let Some(b) = bodies.get_mut(ev.body_b) {
                b.wake();
            }
            all_break_events.push(ev);
        }
    }

    all_break_events
}

fn solve_single_island(
    work: &mut IslandWork,
    delta_time: f32,
    velocity_iterations: usize,
    position_iterations: usize,
) {
    let inv_dt = if delta_time > 1e-6 {
        1.0 / delta_time
    } else {
        0.0
    };
    let pos_corr_inv_dt = PhysicsConstants::POSITION_CORRECTION_FACTOR * inv_dt;

    // 1. Pre-step & warm-start contacts.
    let mut cached: Vec<PrecomputedManifold> = Vec::with_capacity(work.manifolds.len());
    for (m_idx, (_, m)) in work.manifolds.iter_mut().enumerate() {
        if m.is_trigger_pair || m.contact_count == 0 {
            continue;
        }
        let (idx_a, idx_b) = work.manifold_indices[m_idx];
        m.compute_tangents();

        let (ba, bb) = (&work.bodies[idx_a], &work.bodies[idx_b]);
        let restitution = ba.restitution.max(bb.restitution);
        let friction = (ba.friction * bb.friction).sqrt();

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
            let normal_mass = if inv_n > 1e-6 { 1.0 / inv_n } else { 0.0 };

            let r_a_t1 = r_a.cross(m.tangent1);
            let r_b_t1 = r_b.cross(m.tangent1);
            let inv_t1 = eff_inv_mass_t1
                + (ba.inv_inertia * r_a_t1).dot(r_a_t1)
                + (bb.inv_inertia * r_b_t1).dot(r_b_t1);
            let tangent_mass1 = if inv_t1 > 1e-6 { 1.0 / inv_t1 } else { 0.0 };

            let r_a_t2 = r_a.cross(m.tangent2);
            let r_b_t2 = r_b.cross(m.tangent2);
            let inv_t2 = eff_inv_mass_t2
                + (ba.inv_inertia * r_a_t2).dot(r_a_t2)
                + (bb.inv_inertia * r_b_t2).dot(r_b_t2);
            let tangent_mass2 = if inv_t2 > 1e-6 { 1.0 / inv_t2 } else { 0.0 };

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

            let p_a = ba.pose.position + r_a;
            let p_b = bb.pose.position + r_b;
            let separation = (p_a - p_b).dot(m.normal);
            let current_pen = src.penetration - separation;
            let c_pen = (current_pen - PhysicsConstants::LINEAR_SLOP)
                .clamp(0.0, PhysicsConstants::MAX_LINEAR_CORRECTION);
            let split_bias = if c_pen > 0.0 {
                pos_corr_inv_dt * c_pen
            } else {
                0.0
            };

            points[i] = PrecomputedPoint {
                r_a,
                r_b,
                normal_mass,
                tangent_mass1,
                tangent_mass2,
                velocity_bias,
                split_bias,
                normal_impulse: src.normal_impulse,
                tangent_impulse1: src.tangent_impulse1,
                tangent_impulse2: src.tangent_impulse2,
                split_impulse: 0.0,
            };
        }

        let block_01 = if m.contact_count >= 2 {
            Block2x2::from_points(ba, bb, m.normal, eff_inv_mass_n, &points[0], &points[1])
        } else {
            Block2x2::default()
        };
        let block_23 = if m.contact_count == 4 {
            Block2x2::from_points(ba, bb, m.normal, eff_inv_mass_n, &points[2], &points[3])
        } else {
            Block2x2::default()
        };

        if let Some((ba_mut, bb_mut)) = pair_mut(&mut work.bodies, idx_a, idx_b) {
            for pt in &points[..m.contact_count] {
                let total_imp = m.normal * pt.normal_impulse
                    + m.tangent1 * pt.tangent_impulse1
                    + m.tangent2 * pt.tangent_impulse2;
                if ba_mut.is_dynamic {
                    ba_mut.linear_velocity += apply_dir_impulse(total_imp, ba_mut.inv_mass_vec);
                    ba_mut.angular_velocity += ba_mut.inv_inertia * pt.r_a.cross(total_imp);
                }
                if bb_mut.is_dynamic {
                    bb_mut.linear_velocity -= apply_dir_impulse(total_imp, bb_mut.inv_mass_vec);
                    bb_mut.angular_velocity -= bb_mut.inv_inertia * pt.r_b.cross(total_imp);
                }
            }
        }

        cached.push(PrecomputedManifold {
            idx_a,
            idx_b,
            normal: m.normal,
            tangent1: m.tangent1,
            tangent2: m.tangent2,
            friction,
            contact_count: m.contact_count,
            points,
            block_01,
            block_23,
        });
    }

    // 2. Prepare & warm-start joints.
    for (j_idx, (_, joint)) in work.joints.iter_mut().enumerate() {
        let (ia, ib) = work.joint_indices[j_idx];
        prepare_and_warm_start_joint(joint, &mut work.bodies, ia, ib, delta_time);
    }

    // Detect PCG chains (BallSocket >= 2 or rigid Distance >= 2).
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

    // 3. Velocity iterations.
    for _ in 0..velocity_iterations {
        for pm in &mut cached {
            solve_contact_velocity(pm, &mut work.bodies, true);
        }
        if use_bs_pcg {
            solve_ball_socket_pcg(&mut work.joints, &work.joint_indices, &mut work.bodies, delta_time, false);
        }
        if use_dist_pcg {
            solve_distance_pcg(&mut work.joints, &work.joint_indices, &mut work.bodies, delta_time, false);
        }
        for (j_idx, (_, joint)) in work.joints.iter_mut().enumerate() {
            if !joint.common.is_enabled || joint.common.is_broken {
                continue;
            }
            if use_bs_pcg && matches!(joint.kind, JointKind::BallSocket { .. }) {
                continue;
            }
            if use_dist_pcg
                && matches!(joint.kind, JointKind::Distance { stiffness, .. } if stiffness >= 0.99)
            {
                continue;
            }
            let (ia, ib) = work.joint_indices[j_idx];
            solve_joint_velocity(joint, &mut work.bodies, ia, ib, delta_time);
        }
    }

    // 3b. Relaxation iterations (Box2D v3 Soft-Step): settle resting contacts with bias=0
    // while preserving intentional restitution bounces (velocity_bias > 0).
    for _ in 0..2 {
        for pm in &mut cached {
            solve_contact_velocity(pm, &mut work.bodies, false);
        }
    }

    // 4. Rolling resistance (once per step).
    for pm in &cached {
        let total_normal: f32 = pm.points[..pm.contact_count]
            .iter()
            .map(|p| p.normal_impulse)
            .sum();
        if total_normal > 0.0 {
            let Some((ba, bb)) = pair_mut(&mut work.bodies, pm.idx_a, pm.idx_b) else {
                continue;
            };
            let rel_ang = ba.angular_velocity - bb.angular_velocity;
            let rel_speed = rel_ang.length();
            if rel_speed > PhysicsConstants::ROLLING_FRICTION_ANGULAR_VELOCITY_THRESHOLD {
                let roll_dir = rel_ang / rel_speed;
                let max_roll =
                    PhysicsConstants::ROLLING_FRICTION_COEFFICIENT * pm.friction * total_normal;
                let inv_ang_sum = (ba.inv_inertia * roll_dir).dot(roll_dir)
                    + (bb.inv_inertia * roll_dir).dot(roll_dir);
                if inv_ang_sum > 1e-6 {
                    let j_roll = (rel_speed / inv_ang_sum).min(max_roll);
                    let roll_imp = roll_dir * j_roll;
                    if ba.is_dynamic {
                        ba.angular_velocity -= ba.inv_inertia * roll_imp;
                    }
                    if bb.is_dynamic {
                        bb.angular_velocity += bb.inv_inertia * roll_imp;
                    }
                }
            }
        }
    }

    // 5. Joint breakage check.
    for (jh, joint) in &mut work.joints {
        if !joint.common.is_enabled || joint.common.is_broken {
            continue;
        }
        match &joint.kind {
            JointKind::BallSocket { acc_impulse_linear } => {
                joint.common.applied_impulse_linear = acc_impulse_linear.length();
            }
            JointKind::Distance {
                accumulated_impulse,
                ..
            } => {
                joint.common.applied_impulse_linear = accumulated_impulse.abs();
            }
            _ => {}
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

    // 6. Position iterations (split impulse).
    for _ in 0..position_iterations {
        for pm in &mut cached {
            solve_contact_position(pm, &mut work.bodies);
        }
        if use_bs_pcg {
            solve_ball_socket_pcg(&mut work.joints, &work.joint_indices, &mut work.bodies, delta_time, true);
        }
        if use_dist_pcg {
            solve_distance_pcg(&mut work.joints, &work.joint_indices, &mut work.bodies, delta_time, true);
        }
        for (j_idx, (_, joint)) in work.joints.iter_mut().enumerate() {
            if !joint.common.is_enabled || joint.common.is_broken {
                continue;
            }
            if use_bs_pcg && matches!(joint.kind, JointKind::BallSocket { .. }) {
                continue;
            }
            if use_dist_pcg
                && matches!(joint.kind, JointKind::Distance { stiffness, .. } if stiffness >= 0.99)
            {
                continue;
            }
            let (ia, ib) = work.joint_indices[j_idx];
            solve_joint_position(joint, &mut work.bodies, ia, ib, delta_time);
        }
    }

    // 7. Write accumulated impulses back to manifolds and enforce locked axes.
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
            dst.split_impulse = pt.split_impulse;
        }
    }

    for sb in &mut work.bodies {
        if sb.is_dynamic && !sb.locked_axes.is_empty() {
            if sb.locked_axes.contains(LockAxis::LINEAR_X) {
                sb.linear_velocity.x = 0.0;
                sb.split_linear_velocity.x = 0.0;
            }
            if sb.locked_axes.contains(LockAxis::LINEAR_Y) {
                sb.linear_velocity.y = 0.0;
                sb.split_linear_velocity.y = 0.0;
            }
            if sb.locked_axes.contains(LockAxis::LINEAR_Z) {
                sb.linear_velocity.z = 0.0;
                sb.split_linear_velocity.z = 0.0;
            }
            if sb.locked_axes.contains(LockAxis::ANGULAR_X) {
                sb.angular_velocity.x = 0.0;
                sb.split_angular_velocity.x = 0.0;
            }
            if sb.locked_axes.contains(LockAxis::ANGULAR_Y) {
                sb.angular_velocity.y = 0.0;
                sb.split_angular_velocity.y = 0.0;
            }
            if sb.locked_axes.contains(LockAxis::ANGULAR_Z) {
                sb.angular_velocity.z = 0.0;
                sb.split_angular_velocity.z = 0.0;
            }
        }
    }
}

#[inline]
fn solve_contact_normal_pair_block(
    ba: &mut SolverBody,
    bb: &mut SolverBody,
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

    let vn0 = ((ba.linear_velocity + ba.angular_velocity.cross(p0.r_a))
        - (bb.linear_velocity + bb.angular_velocity.cross(p0.r_b)))
    .dot(n);
    let vn1 = ((ba.linear_velocity + ba.angular_velocity.cross(p1.r_a))
        - (bb.linear_velocity + bb.angular_velocity.cross(p1.r_b)))
    .dot(n);

    // Solve K * x + b >= 0 where b = (vn - bias) - K * a_old.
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
    if ba.is_dynamic {
        ba.linear_velocity += apply_dir_impulse(total_imp, ba.inv_mass_vec);
        ba.angular_velocity += ba.inv_inertia * (p0.r_a.cross(imp0) + p1.r_a.cross(imp1));
    }
    if bb.is_dynamic {
        bb.linear_velocity -= apply_dir_impulse(total_imp, bb.inv_mass_vec);
        bb.angular_velocity -= bb.inv_inertia * (p0.r_b.cross(imp0) + p1.r_b.cross(imp1));
    }
}

fn solve_contact_velocity(pm: &mut PrecomputedManifold, bodies: &mut [SolverBody], use_bias: bool) {
    let Some((ba, bb)) = pair_mut(bodies, pm.idx_a, pm.idx_b) else {
        return;
    };
    let n = pm.normal;
    let t1 = pm.tangent1;
    let t2 = pm.tangent2;

    // 1. Friction pass first (Box2D standard: ensures normal impulses are satisfied last).
    for pt in &mut pm.points[..pm.contact_count] {
        let max_friction = pm.friction * pt.normal_impulse;
        let rel_vel = (ba.linear_velocity + ba.angular_velocity.cross(pt.r_a))
            - (bb.linear_velocity + bb.angular_velocity.cross(pt.r_b));
        let old_t1 = pt.tangent_impulse1;
        let old_t2 = pt.tangent_impulse2;
        let mut new_t1 = if pt.tangent_mass1 > 0.0 {
            old_t1 - rel_vel.dot(t1) * pt.tangent_mass1
        } else {
            old_t1
        };
        let mut new_t2 = if pt.tangent_mass2 > 0.0 {
            old_t2 - rel_vel.dot(t2) * pt.tangent_mass2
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
        if ba.is_dynamic {
            ba.linear_velocity += apply_dir_impulse(fric_imp, ba.inv_mass_vec);
            ba.angular_velocity += ba.inv_inertia * pt.r_a.cross(fric_imp);
        }
        if bb.is_dynamic {
            bb.linear_velocity -= apply_dir_impulse(fric_imp, bb.inv_mass_vec);
            bb.angular_velocity -= bb.inv_inertia * pt.r_b.cross(fric_imp);
        }
    }

    // 2. Normal pass using 2x2 Block LCP when well-conditioned (eliminates stack seesaw jitter).
    let mut solved_mask = [false; 4];
    if pm.contact_count >= 2 && pm.block_01.valid {
        solve_contact_normal_pair_block(
            ba,
            bb,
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
        solve_contact_normal_pair_block(
            ba,
            bb,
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
        let rel_vel = (ba.linear_velocity + ba.angular_velocity.cross(pt.r_a))
            - (bb.linear_velocity + bb.angular_velocity.cross(pt.r_b));
        let jn_cand = (-rel_vel.dot(n) + bias) * pt.normal_mass;
        let old_n = pt.normal_impulse;
        pt.normal_impulse = (old_n + jn_cand).max(0.0);
        let jn = pt.normal_impulse - old_n;

        let imp = n * jn;
        if ba.is_dynamic {
            ba.linear_velocity += apply_dir_impulse(imp, ba.inv_mass_vec);
            ba.angular_velocity += ba.inv_inertia * pt.r_a.cross(imp);
        }
        if bb.is_dynamic {
            bb.linear_velocity -= apply_dir_impulse(imp, bb.inv_mass_vec);
            bb.angular_velocity -= bb.inv_inertia * pt.r_b.cross(imp);
        }
    }
}

#[inline]
fn solve_contact_split_pair_block(
    ba: &mut SolverBody,
    bb: &mut SolverBody,
    n: Vec3,
    block: &Block2x2,
    pts: &mut [PrecomputedPoint],
    i0: usize,
    i1: usize,
) {
    let p0 = pts[i0];
    let p1 = pts[i1];
    if p0.split_bias <= 0.0 && p1.split_bias <= 0.0 {
        return;
    }
    let vn0 = ((ba.split_linear_velocity + ba.split_angular_velocity.cross(p0.r_a))
        - (bb.split_linear_velocity + bb.split_angular_velocity.cross(p0.r_b)))
    .dot(n);
    let vn1 = ((ba.split_linear_velocity + ba.split_angular_velocity.cross(p1.r_a))
        - (bb.split_linear_velocity + bb.split_angular_velocity.cross(p1.r_b)))
    .dot(n);

    let a0 = p0.split_impulse;
    let a1 = p1.split_impulse;
    let b0 = (vn0 - p0.split_bias) - (block.k00 * a0 + block.k01 * a1);
    let b1 = (vn1 - p1.split_bias) - (block.k01 * a0 + block.k11 * a1);

    let (x0, x1) = block.solve_lcp(b0, b1);
    let d0 = x0 - a0;
    let d1 = x1 - a1;
    pts[i0].split_impulse = x0;
    pts[i1].split_impulse = x1;

    let imp0 = n * d0;
    let imp1 = n * d1;
    let total_imp = imp0 + imp1;
    if ba.is_dynamic {
        ba.split_linear_velocity += apply_dir_impulse(total_imp, ba.inv_mass_vec);
        ba.split_angular_velocity += ba.inv_inertia * (p0.r_a.cross(imp0) + p1.r_a.cross(imp1));
    }
    if bb.is_dynamic {
        bb.split_linear_velocity -= apply_dir_impulse(total_imp, bb.inv_mass_vec);
        bb.split_angular_velocity -= bb.inv_inertia * (p0.r_b.cross(imp0) + p1.r_b.cross(imp1));
    }
}

fn solve_contact_position(pm: &mut PrecomputedManifold, bodies: &mut [SolverBody]) {
    let Some((ba, bb)) = pair_mut(bodies, pm.idx_a, pm.idx_b) else {
        return;
    };
    let n = pm.normal;
    let mut solved_mask = [false; 4];
    if pm.contact_count >= 2 && pm.block_01.valid {
        solve_contact_split_pair_block(ba, bb, n, &pm.block_01, &mut pm.points, 0, 1);
        solved_mask[0] = true;
        solved_mask[1] = true;
    }
    if pm.contact_count == 4 && pm.block_23.valid {
        solve_contact_split_pair_block(ba, bb, n, &pm.block_23, &mut pm.points, 2, 3);
        solved_mask[2] = true;
        solved_mask[3] = true;
    }
    for (idx, pt) in pm.points[..pm.contact_count].iter_mut().enumerate() {
        if solved_mask[idx] || pt.split_bias <= 0.0 || pt.normal_mass <= 0.0 {
            continue;
        }
        let v_sa = ba.split_linear_velocity + ba.split_angular_velocity.cross(pt.r_a);
        let v_sb = bb.split_linear_velocity + bb.split_angular_velocity.cross(pt.r_b);
        let split_vel = (v_sa - v_sb).dot(n);
        let delta_split_cand = (-split_vel + pt.split_bias) * pt.normal_mass;
        let old_split = pt.split_impulse;
        pt.split_impulse = (old_split + delta_split_cand).max(0.0);
        let delta_split = pt.split_impulse - old_split;

        let imp = n * delta_split;
        if ba.is_dynamic {
            ba.split_linear_velocity += apply_dir_impulse(imp, ba.inv_mass_vec);
            ba.split_angular_velocity += ba.inv_inertia * pt.r_a.cross(imp);
        }
        if bb.is_dynamic {
            bb.split_linear_velocity -= apply_dir_impulse(imp, bb.inv_mass_vec);
            bb.split_angular_velocity -= bb.inv_inertia * pt.r_b.cross(imp);
        }
    }
}

// ==================== Joint Solvers & PCG ====================

fn build_point_effective_mass_k(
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

fn prepare_and_warm_start_joint(
    joint: &mut Joint,
    bodies: &mut [SolverBody],
    ia: usize,
    ib: usize,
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
            if accumulated_impulse.abs() < 1e-6 {
                return;
            }
            let Some((ba, bb)) = pair_mut(bodies, ia, ib) else {
                return;
            };
            let r_a = ba.pose.orientation * anchor_a;
            let r_b = bb.pose.orientation * anchor_b;
            let Some(u) = try_normalize_vec3((ba.pose.position + r_a) - (bb.pose.position + r_b))
            else {
                return;
            };
            let imp = u * *accumulated_impulse;
            joint.common.applied_impulse_linear += accumulated_impulse.abs();
            if ba.is_dynamic {
                ba.linear_velocity += apply_dir_impulse(imp, ba.inv_mass_vec);
                ba.angular_velocity += ba.inv_inertia * r_a.cross(imp);
            }
            if bb.is_dynamic {
                bb.linear_velocity -= apply_dir_impulse(imp, bb.inv_mass_vec);
                bb.angular_velocity -= bb.inv_inertia * r_b.cross(imp);
            }
        }
        JointKind::BallSocket { acc_impulse_linear } => {
            if acc_impulse_linear.length_squared() < 1e-12 {
                return;
            }
            let Some((ba, bb)) = pair_mut(bodies, ia, ib) else {
                return;
            };
            let r_a = ba.pose.orientation * anchor_a;
            let r_b = bb.pose.orientation * anchor_b;
            let imp = *acc_impulse_linear;
            joint.common.applied_impulse_linear += imp.length();
            if ba.is_dynamic {
                ba.linear_velocity += apply_dir_impulse(imp, ba.inv_mass_vec);
                ba.angular_velocity += ba.inv_inertia * r_a.cross(imp);
            }
            if bb.is_dynamic {
                bb.linear_velocity -= apply_dir_impulse(imp, bb.inv_mass_vec);
                bb.angular_velocity -= bb.inv_inertia * r_b.cross(imp);
            }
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
                }
            }
            if accumulated_impulse.abs() < 1e-6 {
                return;
            }
            let Some((ba, bb)) = pair_mut(bodies, ia, ib) else {
                return;
            };
            let r_a = ba.pose.orientation * anchor_a;
            let r_b = bb.pose.orientation * anchor_b;
            let Some(u) = try_normalize_vec3((bb.pose.position + r_b) - (ba.pose.position + r_a))
            else {
                return;
            };
            let imp = u * *accumulated_impulse;
            if bb.is_dynamic {
                bb.linear_velocity += apply_dir_impulse(imp, bb.inv_mass_vec);
                bb.angular_velocity += bb.inv_inertia * r_b.cross(imp);
            }
            if ba.is_dynamic {
                ba.linear_velocity -= apply_dir_impulse(imp, ba.inv_mass_vec);
                ba.angular_velocity -= ba.inv_inertia * r_a.cross(imp);
            }
        }
        JointKind::Revolute {
            acc_impulse_point,
            acc_impulse_hinge,
            acc_motor_impulse,
            acc_limit_impulse,
            ..
        } => {
            *acc_impulse_point = Vec3::ZERO;
            *acc_impulse_hinge = Vec3::ZERO;
            *acc_motor_impulse = 0.0;
            *acc_limit_impulse = 0.0;
        }
        JointKind::Prismatic {
            acc_impulse_linear,
            acc_impulse_angular,
            motor_impulse,
            limit_impulse,
            ..
        } => {
            *acc_impulse_linear = Vec3::ZERO;
            *acc_impulse_angular = Vec3::ZERO;
            *motor_impulse = 0.0;
            *limit_impulse = 0.0;
        }
        JointKind::ConeTwist {
            acc_impulse_linear,
            acc_swing_impulse,
            acc_twist_impulse,
            ..
        } => {
            *acc_impulse_linear = Vec3::ZERO;
            *acc_swing_impulse = 0.0;
            *acc_twist_impulse = 0.0;
        }
        JointKind::Fixed { .. } => {}
    }
}

fn solve_ball_socket_pcg(
    joints: &mut [(JointHandle, Joint)],
    joint_indices: &[(usize, usize)],
    bodies: &mut [SolverBody],
    dt: f32,
    is_position: bool,
) {
    struct PcgBs {
        j_idx: usize,
        ia: usize,
        ib: usize,
        r_a: Vec3,
        r_b: Vec3,
        pos_error: Vec3,
        k_mat: Mat3,
        inv_k: Mat3,
    }
    let mut items = Vec::new();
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
        let k_reg = k_mat + Mat3::from_diagonal(Vec3::splat(1e-6));
        if let Some(inv_k) = try_inverse_mat3(k_reg) {
            items.push(PcgBs {
                j_idx,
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

    let mut lam = vec![Vec3::ZERO; m];
    let mut res = vec![Vec3::ZERO; m];
    let mut z = vec![Vec3::ZERO; m];
    let mut p = vec![Vec3::ZERO; m];
    let mut q = vec![Vec3::ZERO; m];

    let pos_bias_scale = if dt > 1e-6 { 0.8 / dt } else { 0.0 };
    let mut res_sq0 = 0.0_f64;
    let mut rz_old = 0.0_f64;

    for (i, item) in items.iter().enumerate() {
        let (ba, bb) = (&bodies[item.ia], &bodies[item.ib]);
        let rhs = if !is_position {
            let va = ba.linear_velocity + ba.angular_velocity.cross(item.r_a);
            let vb = bb.linear_velocity + bb.angular_velocity.cross(item.r_b);
            -(va - vb)
        } else {
            let va = ba.split_linear_velocity + ba.split_angular_velocity.cross(item.r_a);
            let vb = bb.split_linear_velocity + bb.split_angular_velocity.cross(item.r_b);
            -(va - vb) - item.pos_error * pos_bias_scale
        };
        res[i] = rhs;
        res_sq0 += rhs.as_dvec3().length_squared();
        z[i] = item.inv_k * rhs;
        p[i] = z[i];
        rz_old += rhs.as_dvec3().dot(z[i].as_dvec3());
    }

    if res_sq0 < 1e-12 || rz_old <= 1e-18 {
        return;
    }

    let n_bodies = bodies.len();
    let mut f_acc = vec![Vec3::ZERO; n_bodies];
    let mut tau_acc = vec![Vec3::ZERO; n_bodies];
    let mut dv = vec![Vec3::ZERO; n_bodies];
    let mut dw = vec![Vec3::ZERO; n_bodies];

    let max_iter = 96.min(m * 4 + 8);
    for _ in 0..max_iter {
        f_acc.fill(Vec3::ZERO);
        tau_acc.fill(Vec3::ZERO);
        for (i, item) in items.iter().enumerate() {
            let pi = p[i];
            f_acc[item.ia] += pi;
            tau_acc[item.ia] += item.r_a.cross(pi);
            f_acc[item.ib] -= pi;
            tau_acc[item.ib] -= item.r_b.cross(pi);
        }
        for (bi, b) in bodies.iter().enumerate() {
            if b.is_dynamic {
                dv[bi] = apply_dir_impulse(f_acc[bi], b.inv_mass_vec);
                dw[bi] = b.inv_inertia * tau_acc[bi];
            } else {
                dv[bi] = Vec3::ZERO;
                dw[bi] = Vec3::ZERO;
            }
        }
        let mut p_ap = 0.0_f64;
        for (i, item) in items.iter().enumerate() {
            let dva = dv[item.ia] + dw[item.ia].cross(item.r_a);
            let dvb = dv[item.ib] + dw[item.ib].cross(item.r_b);
            q[i] = (dva - dvb) + (item.k_mat * p[i]) * 1e-6;
            p_ap += p[i].as_dvec3().dot(q[i].as_dvec3());
        }
        if p_ap <= 1e-18 {
            break;
        }
        let alpha = (rz_old / p_ap) as f32;
        let mut res_sq = 0.0_f64;
        for i in 0..m {
            lam[i] += p[i] * alpha;
            res[i] -= q[i] * alpha;
            res_sq += res[i].as_dvec3().length_squared();
        }
        if res_sq < 1e-12 {
            break;
        }
        let mut rz_new = 0.0_f64;
        for (i, item) in items.iter().enumerate() {
            z[i] = item.inv_k * res[i];
            rz_new += res[i].as_dvec3().dot(z[i].as_dvec3());
        }
        if rz_new <= 1e-18 {
            break;
        }
        let beta = (rz_new / rz_old) as f32;
        for i in 0..m {
            p[i] = z[i] + p[i] * beta;
        }
        rz_old = rz_new;
    }

    f_acc.fill(Vec3::ZERO);
    tau_acc.fill(Vec3::ZERO);
    for (i, item) in items.iter().enumerate() {
        let li = lam[i];
        f_acc[item.ia] += li;
        tau_acc[item.ia] += item.r_a.cross(li);
        f_acc[item.ib] -= li;
        tau_acc[item.ib] -= item.r_b.cross(li);
        if !is_position {
            if let JointKind::BallSocket { acc_impulse_linear } = &mut joints[item.j_idx].1.kind {
                *acc_impulse_linear += li;
            }
        }
    }
    for (bi, b) in bodies.iter_mut().enumerate() {
        if !b.is_dynamic {
            continue;
        }
        if !is_position {
            b.linear_velocity += apply_dir_impulse(f_acc[bi], b.inv_mass_vec);
            b.angular_velocity += b.inv_inertia * tau_acc[bi];
        } else {
            b.split_linear_velocity += apply_dir_impulse(f_acc[bi], b.inv_mass_vec);
            b.split_angular_velocity += b.inv_inertia * tau_acc[bi];
        }
    }
}

fn solve_distance_pcg(
    joints: &mut [(JointHandle, Joint)],
    joint_indices: &[(usize, usize)],
    bodies: &mut [SolverBody],
    dt: f32,
    is_position: bool,
) {
    struct PcgDist {
        j_idx: usize,
        ia: usize,
        ib: usize,
        r_a: Vec3,
        r_b: Vec3,
        u: Vec3,
        pos_error: f32,
        k_diag: f32,
        inv_k_diag: f32,
    }
    let mut items = Vec::new();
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
            items.push(PcgDist {
                j_idx,
                ia,
                ib,
                r_a,
                r_b,
                u,
                pos_error: dist - target_distance,
                k_diag,
                inv_k_diag: 1.0 / (k_diag + 1e-6),
            });
        }
    }
    let m = items.len();
    if m == 0 {
        return;
    }

    let mut lam = vec![0.0_f32; m];
    let mut res = vec![0.0_f32; m];
    let mut z = vec![0.0_f32; m];
    let mut p = vec![0.0_f32; m];
    let mut q = vec![0.0_f32; m];

    let bias_scale = if dt > 1e-6 {
        (if is_position { 0.8 } else { 0.2 }) / dt
    } else {
        0.0
    };
    let mut res_sq0 = 0.0_f64;
    let mut rz_old = 0.0_f64;

    for (i, item) in items.iter().enumerate() {
        let (ba, bb) = (&bodies[item.ia], &bodies[item.ib]);
        let rel_v = if !is_position {
            let va = ba.linear_velocity + ba.angular_velocity.cross(item.r_a);
            let vb = bb.linear_velocity + bb.angular_velocity.cross(item.r_b);
            (va - vb).dot(item.u)
        } else {
            let va = ba.split_linear_velocity + ba.split_angular_velocity.cross(item.r_a);
            let vb = bb.split_linear_velocity + bb.split_angular_velocity.cross(item.r_b);
            (va - vb).dot(item.u)
        };
        let rhs = -rel_v - item.pos_error * bias_scale;
        res[i] = rhs;
        res_sq0 += (rhs as f64) * (rhs as f64);
        z[i] = item.inv_k_diag * rhs;
        p[i] = z[i];
        rz_old += (rhs as f64) * (z[i] as f64);
    }

    if res_sq0 < 1e-12 || rz_old <= 1e-18 {
        return;
    }

    let n_bodies = bodies.len();
    let mut f_acc = vec![Vec3::ZERO; n_bodies];
    let mut tau_acc = vec![Vec3::ZERO; n_bodies];
    let mut dv = vec![Vec3::ZERO; n_bodies];
    let mut dw = vec![Vec3::ZERO; n_bodies];

    let max_iter = 96.min(m * 3 + 8);
    for _ in 0..max_iter {
        f_acc.fill(Vec3::ZERO);
        tau_acc.fill(Vec3::ZERO);
        for (i, item) in items.iter().enumerate() {
            let imp = item.u * p[i];
            f_acc[item.ia] += imp;
            tau_acc[item.ia] += item.r_a.cross(imp);
            f_acc[item.ib] -= imp;
            tau_acc[item.ib] -= item.r_b.cross(imp);
        }
        for (bi, b) in bodies.iter().enumerate() {
            if b.is_dynamic {
                dv[bi] = apply_dir_impulse(f_acc[bi], b.inv_mass_vec);
                dw[bi] = b.inv_inertia * tau_acc[bi];
            } else {
                dv[bi] = Vec3::ZERO;
                dw[bi] = Vec3::ZERO;
            }
        }
        let mut p_ap = 0.0_f64;
        for (i, item) in items.iter().enumerate() {
            let dva = dv[item.ia] + dw[item.ia].cross(item.r_a);
            let dvb = dv[item.ib] + dw[item.ib].cross(item.r_b);
            q[i] = (dva - dvb).dot(item.u) + (item.k_diag * p[i]) * 1e-6;
            p_ap += (p[i] as f64) * (q[i] as f64);
        }
        if p_ap <= 1e-18 {
            break;
        }
        let alpha = (rz_old / p_ap) as f32;
        let mut res_sq = 0.0_f64;
        for i in 0..m {
            lam[i] += p[i] * alpha;
            res[i] -= q[i] * alpha;
            res_sq += (res[i] as f64) * (res[i] as f64);
        }
        if res_sq < 1e-12 {
            break;
        }
        let mut rz_new = 0.0_f64;
        for (i, item) in items.iter().enumerate() {
            z[i] = item.inv_k_diag * res[i];
            rz_new += (res[i] as f64) * (z[i] as f64);
        }
        if rz_new <= 1e-18 {
            break;
        }
        let beta = (rz_new / rz_old) as f32;
        for i in 0..m {
            p[i] = z[i] + p[i] * beta;
        }
        rz_old = rz_new;
    }

    f_acc.fill(Vec3::ZERO);
    tau_acc.fill(Vec3::ZERO);
    for (i, item) in items.iter().enumerate() {
        let imp = item.u * lam[i];
        f_acc[item.ia] += imp;
        tau_acc[item.ia] += item.r_a.cross(imp);
        f_acc[item.ib] -= imp;
        tau_acc[item.ib] -= item.r_b.cross(imp);
        if !is_position {
            if let JointKind::Distance {
                accumulated_impulse,
                ..
            } = &mut joints[item.j_idx].1.kind
            {
                *accumulated_impulse += lam[i];
            }
        }
    }
    for (bi, b) in bodies.iter_mut().enumerate() {
        if !b.is_dynamic {
            continue;
        }
        if !is_position {
            b.linear_velocity += apply_dir_impulse(f_acc[bi], b.inv_mass_vec);
            b.angular_velocity += b.inv_inertia * tau_acc[bi];
        } else {
            b.split_linear_velocity += apply_dir_impulse(f_acc[bi], b.inv_mass_vec);
            b.split_angular_velocity += b.inv_inertia * tau_acc[bi];
        }
    }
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

#[allow(clippy::too_many_lines)]
fn solve_joint_velocity(
    joint: &mut Joint,
    bodies: &mut [SolverBody],
    ia: usize,
    ib: usize,
    dt: f32,
) {
    if dt <= 0.0 {
        return;
    }
    let Some((ba, bb)) = pair_mut(bodies, ia, ib) else {
        return;
    };
    let r_a = ba.pose.orientation * joint.common.local_anchor_a;
    let r_b = bb.pose.orientation * joint.common.local_anchor_b;

    match &mut joint.kind {
        JointKind::Distance {
            target_distance,
            stiffness,
            accumulated_impulse,
            ..
        } => {
            let delta = (ba.pose.position + r_a) - (bb.pose.position + r_b);
            let dist = delta.length();
            if dist < 1e-6 {
                return;
            }
            let u = delta / dist;
            let va = ba.linear_velocity + ba.angular_velocity.cross(r_a);
            let vb = bb.linear_velocity + bb.angular_velocity.cross(r_b);
            let rel_vel = (va - vb).dot(u);
            let bias = (0.2 / dt) * (dist - *target_distance);
            let r_a_u = r_a.cross(u);
            let r_b_u = r_b.cross(u);
            let inv_sum = ba.inv_mass_scalar
                + bb.inv_mass_scalar
                + (ba.inv_inertia * r_a_u).dot(r_a_u)
                + (bb.inv_inertia * r_b_u).dot(r_b_u);
            if inv_sum < 1e-6 {
                return;
            }
            let j = ((-rel_vel - bias) / inv_sum) * stiffness.clamp(0.0, 1.0);
            *accumulated_impulse += j;
            joint.common.applied_impulse_linear += j.abs();
            let imp = u * j;
            ba.linear_velocity += imp * ba.inv_mass_scalar;
            ba.angular_velocity += ba.inv_inertia * r_a.cross(imp);
            bb.linear_velocity -= imp * bb.inv_mass_scalar;
            bb.angular_velocity -= bb.inv_inertia * r_b.cross(imp);
        }
        JointKind::BallSocket { acc_impulse_linear } => {
            let va = ba.linear_velocity + ba.angular_velocity.cross(r_a);
            let vb = bb.linear_velocity + bb.angular_velocity.cross(r_b);
            let rel_vel = va - vb;
            let k = build_point_effective_mass_k(
                ba.inv_mass_vec,
                ba.inv_inertia,
                r_a,
                bb.inv_mass_vec,
                bb.inv_inertia,
                r_b,
            );
            if let Some(inv_k) = try_inverse_mat3(k) {
                let imp = inv_k * (-rel_vel);
                *acc_impulse_linear += imp;
                joint.common.applied_impulse_linear += imp.length();
                if ba.is_dynamic {
                    ba.linear_velocity += apply_dir_impulse(imp, ba.inv_mass_vec);
                    ba.angular_velocity += ba.inv_inertia * r_a.cross(imp);
                }
                if bb.is_dynamic {
                    bb.linear_velocity -= apply_dir_impulse(imp, bb.inv_mass_vec);
                    bb.angular_velocity -= bb.inv_inertia * r_b.cross(imp);
                }
            }
        }
        JointKind::Fixed {
            initial_rel_orientation,
            ..
        } => {
            let p_a = ba.pose.position + r_a;
            let p_b = bb.pose.position + r_b;
            let linear_bias = (p_a - p_b) * (0.4 / dt);
            for n in [Vec3::X, Vec3::Y, Vec3::Z] {
                let va = ba.linear_velocity + ba.angular_velocity.cross(r_a);
                let vb = bb.linear_velocity + bb.angular_velocity.cross(r_b);
                let rel_vel = va - vb;
                let r_a_n = r_a.cross(n);
                let r_b_n = r_b.cross(n);
                let inv_sum = ba.inv_mass_scalar
                    + bb.inv_mass_scalar
                    + (ba.inv_inertia * r_a_n).dot(r_a_n)
                    + (bb.inv_inertia * r_b_n).dot(r_b_n);
                if inv_sum > 1e-6 {
                    let j = -(rel_vel.dot(n) + linear_bias.dot(n)) / inv_sum;
                    joint.common.applied_impulse_linear += j.abs();
                    let imp = n * j;
                    ba.linear_velocity += imp * ba.inv_mass_scalar;
                    ba.angular_velocity += ba.inv_inertia * r_a.cross(imp);
                    bb.linear_velocity -= imp * bb.inv_mass_scalar;
                    bb.angular_velocity -= bb.inv_inertia * r_b.cross(imp);
                }
            }
            let target_b = ba.pose.orientation * *initial_rel_orientation;
            let mut q_diff = bb.pose.orientation * target_b.conjugate();
            if q_diff.w < 0.0 {
                q_diff = -q_diff;
            }
            let ang_err = Vec3::new(q_diff.x, q_diff.y, q_diff.z) * 2.0;
            let ang_bias = ang_err * (0.4 / dt);
            for a in [Vec3::X, Vec3::Y, Vec3::Z] {
                let rel_w = ba.angular_velocity - bb.angular_velocity;
                let inv_ang = (ba.inv_inertia * a).dot(a) + (bb.inv_inertia * a).dot(a);
                if inv_ang > 1e-6 {
                    let j_ang = -(rel_w.dot(a) - ang_bias.dot(a)) / inv_ang;
                    joint.common.applied_impulse_angular += j_ang.abs();
                    let ang_imp = a * j_ang;
                    ba.angular_velocity += ba.inv_inertia * ang_imp;
                    bb.angular_velocity -= bb.inv_inertia * ang_imp;
                }
            }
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
            acc_motor_impulse,
            acc_limit_impulse,
            ..
        } => {
            for n in [Vec3::X, Vec3::Y, Vec3::Z] {
                let va = ba.linear_velocity + ba.angular_velocity.cross(r_a);
                let vb = bb.linear_velocity + bb.angular_velocity.cross(r_b);
                let rel_vel = va - vb;
                let r_a_n = r_a.cross(n);
                let r_b_n = r_b.cross(n);
                let inv_sum = ba.inv_mass_scalar
                    + bb.inv_mass_scalar
                    + (ba.inv_inertia * r_a_n).dot(r_a_n)
                    + (bb.inv_inertia * r_b_n).dot(r_b_n);
                if inv_sum > 1e-6 {
                    let j = -rel_vel.dot(n) / inv_sum;
                    joint.common.applied_impulse_linear += j.abs();
                    let imp = n * j;
                    ba.linear_velocity += imp * ba.inv_mass_scalar;
                    ba.angular_velocity += ba.inv_inertia * r_a.cross(imp);
                    bb.linear_velocity -= imp * bb.inv_mass_scalar;
                    bb.angular_velocity -= bb.inv_inertia * r_b.cross(imp);
                }
            }
            let axis_world = try_normalize_vec3(ba.pose.orientation * *hinge_axis_local_a)
                .unwrap_or(Vec3::X);
            let (u1, u2) = ortho_basis(axis_world);
            for u in [u1, u2] {
                let rel_w = ba.angular_velocity - bb.angular_velocity;
                let inv_sum = (ba.inv_inertia * u).dot(u) + (bb.inv_inertia * u).dot(u);
                if inv_sum > 1e-6 {
                    let j_ang = -rel_w.dot(u) / inv_sum;
                    joint.common.applied_impulse_angular += j_ang.abs();
                    let imp = u * j_ang;
                    ba.angular_velocity += ba.inv_inertia * imp;
                    bb.angular_velocity -= bb.inv_inertia * imp;
                }
            }
            let inv_ang_axis =
                (ba.inv_inertia * axis_world).dot(axis_world) + (bb.inv_inertia * axis_world).dot(axis_world);
            if *enable_motor && *max_motor_torque > 0.0 && inv_ang_axis > 1e-6 {
                let cur_rel = (bb.angular_velocity - ba.angular_velocity).dot(axis_world);
                let j_motor = (*motor_speed - cur_rel) / inv_ang_axis;
                let max_imp = *max_motor_torque * dt;
                let old_imp = *acc_motor_impulse;
                *acc_motor_impulse = (old_imp + j_motor).clamp(-max_imp, max_imp);
                let d_imp = *acc_motor_impulse - old_imp;
                joint.common.applied_impulse_angular += d_imp.abs();
                let imp = axis_world * d_imp;
                bb.angular_velocity += bb.inv_inertia * imp;
                ba.angular_velocity -= ba.inv_inertia * imp;
            }
            if *enable_limit && inv_ang_axis > 1e-6 {
                let a_a = try_normalize_vec3(*hinge_axis_local_a).unwrap_or(Vec3::X);
                let (u_la, v_la) = ortho_basis(a_a);
                let u_lb = initial_rel_orientation.conjugate() * u_la;
                let u_wa = ba.pose.orientation * u_la;
                let v_wa = ba.pose.orientation * v_la;
                let u_wb = bb.pose.orientation * u_lb;
                let angle = u_wb.dot(v_wa).atan2(u_wb.dot(u_wa));
                let cur_rel = (bb.angular_velocity - ba.angular_velocity).dot(axis_world);
                if angle <= *lower_angle_limit {
                    let j_lim = -cur_rel / inv_ang_axis;
                    let old_imp = *acc_limit_impulse;
                    *acc_limit_impulse = (old_imp + j_lim).max(0.0);
                    let d_imp = *acc_limit_impulse - old_imp;
                    joint.common.applied_impulse_angular += d_imp.abs();
                    let imp = axis_world * d_imp;
                    bb.angular_velocity += bb.inv_inertia * imp;
                    ba.angular_velocity -= ba.inv_inertia * imp;
                } else if angle >= *upper_angle_limit {
                    let j_lim = -cur_rel / inv_ang_axis;
                    let old_imp = *acc_limit_impulse;
                    *acc_limit_impulse = (old_imp + j_lim).min(0.0);
                    let d_imp = *acc_limit_impulse - old_imp;
                    joint.common.applied_impulse_angular += d_imp.abs();
                    let imp = axis_world * d_imp;
                    bb.angular_velocity += bb.inv_inertia * imp;
                    ba.angular_velocity -= ba.inv_inertia * imp;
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
            motor_impulse,
            limit_impulse,
            ..
        } => {
            let u = try_normalize_vec3(ba.pose.orientation * *local_axis_a).unwrap_or(Vec3::X);
            let (v, w) = ortho_basis(u);
            let p_a = ba.pose.position + r_a;
            let p_b = bb.pose.position + r_b;
            let s = (p_b - p_a).dot(u);

            for n in [v, w] {
                let va = ba.linear_velocity + ba.angular_velocity.cross(r_a);
                let vb = bb.linear_velocity + bb.angular_velocity.cross(r_b);
                let rel_vel = vb - va;
                let r_a_n = r_a.cross(n);
                let r_b_n = r_b.cross(n);
                let inv_sum = ba.inv_mass_scalar
                    + bb.inv_mass_scalar
                    + (ba.inv_inertia * r_a_n).dot(r_a_n)
                    + (bb.inv_inertia * r_b_n).dot(r_b_n);
                if inv_sum > 1e-6 {
                    let j = -rel_vel.dot(n) / inv_sum;
                    joint.common.applied_impulse_linear += j.abs();
                    let imp = n * j;
                    bb.linear_velocity += imp * bb.inv_mass_scalar;
                    bb.angular_velocity += bb.inv_inertia * r_b.cross(imp);
                    ba.linear_velocity -= imp * ba.inv_mass_scalar;
                    ba.angular_velocity -= ba.inv_inertia * r_a.cross(imp);
                }
            }
            for a in [Vec3::X, Vec3::Y, Vec3::Z] {
                let rel_w = bb.angular_velocity - ba.angular_velocity;
                let inv_ang = (ba.inv_inertia * a).dot(a) + (bb.inv_inertia * a).dot(a);
                if inv_ang > 1e-6 {
                    let j_ang = -rel_w.dot(a) / inv_ang;
                    joint.common.applied_impulse_angular += j_ang.abs();
                    let imp = a * j_ang;
                    bb.angular_velocity += bb.inv_inertia * imp;
                    ba.angular_velocity -= ba.inv_inertia * imp;
                }
            }
            let r_a_u = r_a.cross(u);
            let r_b_u = r_b.cross(u);
            let inv_mass_u = ba.inv_mass_scalar
                + bb.inv_mass_scalar
                + (ba.inv_inertia * r_a_u).dot(r_a_u)
                + (bb.inv_inertia * r_b_u).dot(r_b_u);
            if *enable_motor && *max_motor_force > 0.0 && inv_mass_u > 1e-6 {
                let va = ba.linear_velocity + ba.angular_velocity.cross(r_a);
                let vb = bb.linear_velocity + bb.angular_velocity.cross(r_b);
                let j = (*motor_speed - (vb - va).dot(u)) / inv_mass_u;
                let max_imp = *max_motor_force * dt;
                let old_imp = *motor_impulse;
                *motor_impulse = (old_imp + j).clamp(-max_imp, max_imp);
                let d_imp = *motor_impulse - old_imp;
                joint.common.applied_impulse_linear += d_imp.abs();
                let imp = u * d_imp;
                bb.linear_velocity += imp * bb.inv_mass_scalar;
                bb.angular_velocity += bb.inv_inertia * r_b.cross(imp);
                ba.linear_velocity -= imp * ba.inv_mass_scalar;
                ba.angular_velocity -= ba.inv_inertia * r_a.cross(imp);
            }
            if *enable_limits && inv_mass_u > 1e-6 {
                let va = ba.linear_velocity + ba.angular_velocity.cross(r_a);
                let vb = bb.linear_velocity + bb.angular_velocity.cross(r_b);
                let rel_u = (vb - va).dot(u);
                if s <= *lower_limit {
                    let j = -rel_u / inv_mass_u;
                    let old_imp = *limit_impulse;
                    *limit_impulse = (old_imp + j).max(0.0);
                    let d_imp = *limit_impulse - old_imp;
                    joint.common.applied_impulse_linear += d_imp.abs();
                    let imp = u * d_imp;
                    bb.linear_velocity += imp * bb.inv_mass_scalar;
                    bb.angular_velocity += bb.inv_inertia * r_b.cross(imp);
                    ba.linear_velocity -= imp * ba.inv_mass_scalar;
                    ba.angular_velocity -= ba.inv_inertia * r_a.cross(imp);
                } else if s >= *upper_limit {
                    let j = -rel_u / inv_mass_u;
                    let old_imp = *limit_impulse;
                    *limit_impulse = (old_imp + j).min(0.0);
                    let d_imp = *limit_impulse - old_imp;
                    joint.common.applied_impulse_linear += d_imp.abs();
                    let imp = u * d_imp;
                    bb.linear_velocity += imp * bb.inv_mass_scalar;
                    bb.angular_velocity += bb.inv_inertia * r_b.cross(imp);
                    ba.linear_velocity -= imp * ba.inv_mass_scalar;
                    ba.angular_velocity -= ba.inv_inertia * r_a.cross(imp);
                } else {
                    *limit_impulse = 0.0;
                }
            }
        }
        JointKind::Spring {
            rest_length,
            gamma,
            bias_factor,
            accumulated_impulse,
            ..
        } => {
            let delta = (bb.pose.position + r_b) - (ba.pose.position + r_a);
            let dist = delta.length();
            if dist < 1e-6 {
                return;
            }
            let u = delta / dist;
            let va = ba.linear_velocity + ba.angular_velocity.cross(r_a);
            let vb = bb.linear_velocity + bb.angular_velocity.cross(r_b);
            let rel_speed = (vb - va).dot(u);
            let bias = (*bias_factor / dt) * (dist - *rest_length);
            let r_a_u = r_a.cross(u);
            let r_b_u = r_b.cross(u);
            let inv_sum = ba.inv_mass_scalar
                + bb.inv_mass_scalar
                + (ba.inv_inertia * r_a_u).dot(r_a_u)
                + (bb.inv_inertia * r_b_u).dot(r_b_u);
            let eff_mass = inv_sum + *gamma;
            if eff_mass < 1e-6 {
                return;
            }
            let d_lam = -(rel_speed + bias + *gamma * *accumulated_impulse) / eff_mass;
            *accumulated_impulse += d_lam;
            joint.common.applied_impulse_linear += d_lam.abs();
            let imp = u * d_lam;
            bb.linear_velocity += imp * bb.inv_mass_scalar;
            bb.angular_velocity += bb.inv_inertia * r_b.cross(imp);
            ba.linear_velocity -= imp * ba.inv_mass_scalar;
            ba.angular_velocity -= ba.inv_inertia * r_a.cross(imp);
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
            acc_swing_impulse,
            acc_twist_impulse,
            ..
        } => {
            let va = ba.linear_velocity + ba.angular_velocity.cross(r_a);
            let vb = bb.linear_velocity + bb.angular_velocity.cross(r_b);
            let rel_vel = vb - va;
            let _ = rel_vel;
            let rel_v = va - vb;
            let k = build_point_effective_mass_k(
                Vec3::splat(ba.inv_mass_scalar),
                ba.inv_inertia,
                r_a,
                Vec3::splat(bb.inv_mass_scalar),
                bb.inv_inertia,
                r_b,
            );
            if let Some(inv_k) = try_inverse_mat3(k) {
                let pos_error = (ba.pose.position + r_a) - (bb.pose.position + r_b);
                let linear_bias = pos_error * (0.35 / dt);
                let imp = inv_k * (-(rel_v + linear_bias));
                joint.common.applied_impulse_linear += imp.length();
                ba.linear_velocity += imp * ba.inv_mass_scalar;
                ba.angular_velocity += ba.inv_inertia * r_a.cross(imp);
                bb.linear_velocity -= imp * bb.inv_mass_scalar;
                bb.angular_velocity -= bb.inv_inertia * r_b.cross(imp);
            }

            let u_a = try_normalize_vec3(ba.pose.orientation * *twist_axis_local_a).unwrap_or(Vec3::X);
            let u_b = try_normalize_vec3(bb.pose.orientation * *twist_axis_local_b).unwrap_or(Vec3::X);

            if *enable_swing_limit {
                let swing_angle = u_a.dot(u_b).clamp(-1.0, 1.0).acos();
                if swing_angle > *swing_limit_angle {
                    if let Some(swing_axis) = try_normalize_vec3(u_a.cross(u_b)) {
                        let cur_vel = (bb.angular_velocity - ba.angular_velocity).dot(swing_axis);
                        let violation = swing_angle - *swing_limit_angle;
                        let delta_w = -(cur_vel + violation * (0.2 / dt));
                        if delta_w < 0.0 {
                            let inv_ang = (ba.inv_inertia * swing_axis).dot(swing_axis)
                                + (bb.inv_inertia * swing_axis).dot(swing_axis);
                            if inv_ang > 1e-6 {
                                let j = delta_w / inv_ang;
                                let old_imp = *acc_swing_impulse;
                                *acc_swing_impulse = (old_imp + j).min(0.0);
                                let d_imp = *acc_swing_impulse - old_imp;
                                joint.common.applied_impulse_angular += d_imp.abs();
                                let imp = swing_axis * d_imp;
                                bb.angular_velocity += bb.inv_inertia * imp;
                                ba.angular_velocity -= ba.inv_inertia * imp;
                            }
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
                    let pw_a = ba.pose.orientation * p_a1;
                    let pw_b = bb.pose.orientation * p_b1;
                    if let (Some(pa_proj), Some(pb_proj)) = (
                        try_normalize_vec3(pw_a - u_avg * pw_a.dot(u_avg)),
                        try_normalize_vec3(pw_b - u_avg * pw_b.dot(u_avg)),
                    ) {
                        let twist_angle = pa_proj
                            .cross(pb_proj)
                            .dot(u_avg)
                            .atan2(pa_proj.dot(pb_proj).clamp(-1.0, 1.0));
                        let cur_vel = (bb.angular_velocity - ba.angular_velocity).dot(u_avg);
                        let inv_ang = (ba.inv_inertia * u_avg).dot(u_avg)
                            + (bb.inv_inertia * u_avg).dot(u_avg);
                        if inv_ang > 1e-6 {
                            if twist_angle <= *lower_twist_limit {
                                let violation = twist_angle - *lower_twist_limit;
                                let j = -(cur_vel + violation * (0.2 / dt)) / inv_ang;
                                let old_imp = *acc_twist_impulse;
                                *acc_twist_impulse = (old_imp + j).max(0.0);
                                let d_imp = *acc_twist_impulse - old_imp;
                                joint.common.applied_impulse_angular += d_imp.abs();
                                let imp = u_avg * d_imp;
                                bb.angular_velocity += bb.inv_inertia * imp;
                                ba.angular_velocity -= ba.inv_inertia * imp;
                            } else if twist_angle >= *upper_twist_limit {
                                let violation = twist_angle - *upper_twist_limit;
                                let j = -(cur_vel + violation * (0.2 / dt)) / inv_ang;
                                let old_imp = *acc_twist_impulse;
                                *acc_twist_impulse = (old_imp + j).min(0.0);
                                let d_imp = *acc_twist_impulse - old_imp;
                                joint.common.applied_impulse_angular += d_imp.abs();
                                let imp = u_avg * d_imp;
                                bb.angular_velocity += bb.inv_inertia * imp;
                                ba.angular_velocity -= ba.inv_inertia * imp;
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

#[allow(clippy::too_many_lines)]
fn solve_joint_position(
    joint: &mut Joint,
    bodies: &mut [SolverBody],
    ia: usize,
    ib: usize,
    dt: f32,
) {
    if dt <= 0.0 {
        return;
    }
    let Some((ba, bb)) = pair_mut(bodies, ia, ib) else {
        return;
    };
    let r_a = ba.pose.orientation * joint.common.local_anchor_a;
    let r_b = bb.pose.orientation * joint.common.local_anchor_b;

    match &joint.kind {
        JointKind::Distance {
            target_distance,
            stiffness,
            ..
        } => {
            let delta = (ba.pose.position + r_a) - (bb.pose.position + r_b);
            let dist = delta.length();
            if dist < 1e-6 {
                return;
            }
            let pos_err = dist - *target_distance;
            if pos_err.abs() < 1e-5 {
                return;
            }
            let u = delta / dist;
            let bias = (0.8 / dt) * pos_err;
            let va = ba.split_linear_velocity + ba.split_angular_velocity.cross(r_a);
            let vb = bb.split_linear_velocity + bb.split_angular_velocity.cross(r_b);
            let rel = (va - vb).dot(u);
            let r_a_u = r_a.cross(u);
            let r_b_u = r_b.cross(u);
            let inv_sum = dir_inv_mass(ba.inv_mass_vec, u)
                + dir_inv_mass(bb.inv_mass_vec, u)
                + (ba.inv_inertia * r_a_u).dot(r_a_u)
                + (bb.inv_inertia * r_b_u).dot(r_b_u);
            if inv_sum < 1e-6 {
                return;
            }
            let j = (-(rel + bias) / inv_sum) * stiffness.clamp(0.0, 1.0);
            let imp = u * j;
            ba.split_linear_velocity += apply_dir_impulse(imp, ba.inv_mass_vec);
            ba.split_angular_velocity += ba.inv_inertia * r_a.cross(imp);
            bb.split_linear_velocity -= apply_dir_impulse(imp, bb.inv_mass_vec);
            bb.split_angular_velocity -= bb.inv_inertia * r_b.cross(imp);
        }
        JointKind::BallSocket { .. } => {
            let linear_err = (ba.pose.position + r_a) - (bb.pose.position + r_b);
            let linear_bias = linear_err * (0.8 / dt);
            let va = ba.split_linear_velocity + ba.split_angular_velocity.cross(r_a);
            let vb = bb.split_linear_velocity + bb.split_angular_velocity.cross(r_b);
            let k = build_point_effective_mass_k(
                ba.inv_mass_vec,
                ba.inv_inertia,
                r_a,
                bb.inv_mass_vec,
                bb.inv_inertia,
                r_b,
            );
            if let Some(inv_k) = try_inverse_mat3(k) {
                let imp = inv_k * (-((va - vb) + linear_bias));
                if ba.is_dynamic {
                    ba.split_linear_velocity += apply_dir_impulse(imp, ba.inv_mass_vec);
                    ba.split_angular_velocity += ba.inv_inertia * r_a.cross(imp);
                }
                if bb.is_dynamic {
                    bb.split_linear_velocity -= apply_dir_impulse(imp, bb.inv_mass_vec);
                    bb.split_angular_velocity -= bb.inv_inertia * r_b.cross(imp);
                }
            }
        }
        JointKind::Fixed {
            initial_rel_orientation,
            ..
        } => {
            let linear_bias = ((ba.pose.position + r_a) - (bb.pose.position + r_b)) * (0.8 / dt);
            for n in [Vec3::X, Vec3::Y, Vec3::Z] {
                let va = ba.split_linear_velocity + ba.split_angular_velocity.cross(r_a);
                let vb = bb.split_linear_velocity + bb.split_angular_velocity.cross(r_b);
                let r_a_n = r_a.cross(n);
                let r_b_n = r_b.cross(n);
                let inv_sum = ba.inv_mass_scalar
                    + bb.inv_mass_scalar
                    + (ba.inv_inertia * r_a_n).dot(r_a_n)
                    + (bb.inv_inertia * r_b_n).dot(r_b_n);
                if inv_sum > 1e-6 {
                    let j = -((va - vb).dot(n) + linear_bias.dot(n)) / inv_sum;
                    let imp = n * j;
                    ba.split_linear_velocity += imp * ba.inv_mass_scalar;
                    ba.split_angular_velocity += ba.inv_inertia * r_a.cross(imp);
                    bb.split_linear_velocity -= imp * bb.inv_mass_scalar;
                    bb.split_angular_velocity -= bb.inv_inertia * r_b.cross(imp);
                }
            }
            let target_b = ba.pose.orientation * *initial_rel_orientation;
            let mut q_diff = bb.pose.orientation * target_b.conjugate();
            if q_diff.w < 0.0 {
                q_diff = -q_diff;
            }
            let ang_bias = Vec3::new(q_diff.x, q_diff.y, q_diff.z) * (2.0 * 0.25 / dt);
            for a in [Vec3::X, Vec3::Y, Vec3::Z] {
                let rel_w = ba.split_angular_velocity - bb.split_angular_velocity;
                let inv_ang = (ba.inv_inertia * a).dot(a) + (bb.inv_inertia * a).dot(a);
                if inv_ang > 1e-6 {
                    let j = -(rel_w.dot(a) - ang_bias.dot(a)) / inv_ang;
                    let imp = a * j;
                    ba.split_angular_velocity += ba.inv_inertia * imp;
                    bb.split_angular_velocity -= bb.inv_inertia * imp;
                }
            }
        }
        JointKind::Revolute {
            hinge_axis_local_a,
            initial_rel_orientation,
            enable_limit,
            lower_angle_limit,
            upper_angle_limit,
            ..
        } => {
            let d_pos = (bb.pose.position + r_b) - (ba.pose.position + r_a);
            for n in [Vec3::X, Vec3::Y, Vec3::Z] {
                let va = ba.split_linear_velocity + ba.split_angular_velocity.cross(r_a);
                let vb = bb.split_linear_velocity + bb.split_angular_velocity.cross(r_b);
                let r_a_n = r_a.cross(n);
                let r_b_n = r_b.cross(n);
                let inv_sum = ba.inv_mass_scalar
                    + bb.inv_mass_scalar
                    + (ba.inv_inertia * r_a_n).dot(r_a_n)
                    + (bb.inv_inertia * r_b_n).dot(r_b_n);
                if inv_sum > 1e-6 {
                    let bias = d_pos.dot(n) * (0.8 / dt);
                    let j = -((vb - va).dot(n) + bias) / inv_sum;
                    let imp = n * j;
                    bb.split_linear_velocity += imp * bb.inv_mass_scalar;
                    bb.split_angular_velocity += bb.inv_inertia * r_b.cross(imp);
                    ba.split_linear_velocity -= imp * ba.inv_mass_scalar;
                    ba.split_angular_velocity -= ba.inv_inertia * r_a.cross(imp);
                }
            }
            let axis_world = try_normalize_vec3(ba.pose.orientation * *hinge_axis_local_a)
                .unwrap_or(Vec3::X);
            let (u1, u2) = ortho_basis(axis_world);
            for u in [u1, u2] {
                let rel_w = bb.split_angular_velocity - ba.split_angular_velocity;
                let inv_sum = (ba.inv_inertia * u).dot(u) + (bb.inv_inertia * u).dot(u);
                if inv_sum > 1e-6 {
                    let imp = u * (-rel_w.dot(u) / inv_sum);
                    bb.split_angular_velocity += bb.inv_inertia * imp;
                    ba.split_angular_velocity -= ba.inv_inertia * imp;
                }
            }
            if *enable_limit {
                let a_a = try_normalize_vec3(*hinge_axis_local_a).unwrap_or(Vec3::X);
                let (u_la, v_la) = ortho_basis(a_a);
                let u_lb = initial_rel_orientation.conjugate() * u_la;
                let angle = (bb.pose.orientation * u_lb)
                    .dot(ba.pose.orientation * v_la)
                    .atan2((bb.pose.orientation * u_lb).dot(ba.pose.orientation * u_la));
                let inv_ang_axis = (ba.inv_inertia * axis_world).dot(axis_world)
                    + (bb.inv_inertia * axis_world).dot(axis_world);
                if inv_ang_axis > 1e-6 {
                    let rel_w = (bb.split_angular_velocity - ba.split_angular_velocity).dot(axis_world);
                    if angle < *lower_angle_limit {
                        let j = -(rel_w + (angle - *lower_angle_limit) * (0.8 / dt)) / inv_ang_axis;
                        if j > 0.0 {
                            let imp = axis_world * j;
                            bb.split_angular_velocity += bb.inv_inertia * imp;
                            ba.split_angular_velocity -= ba.inv_inertia * imp;
                        }
                    } else if angle > *upper_angle_limit {
                        let j = -(rel_w + (angle - *upper_angle_limit) * (0.8 / dt)) / inv_ang_axis;
                        if j < 0.0 {
                            let imp = axis_world * j;
                            bb.split_angular_velocity += bb.inv_inertia * imp;
                            ba.split_angular_velocity -= ba.inv_inertia * imp;
                        }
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
            let u = try_normalize_vec3(ba.pose.orientation * *local_axis_a).unwrap_or(Vec3::X);
            let (v, w) = ortho_basis(u);
            let d_pos = (bb.pose.position + r_b) - (ba.pose.position + r_a);
            for n in [v, w] {
                let va = ba.split_linear_velocity + ba.split_angular_velocity.cross(r_a);
                let vb = bb.split_linear_velocity + bb.split_angular_velocity.cross(r_b);
                let r_a_n = r_a.cross(n);
                let r_b_n = r_b.cross(n);
                let inv_sum = ba.inv_mass_scalar
                    + bb.inv_mass_scalar
                    + (ba.inv_inertia * r_a_n).dot(r_a_n)
                    + (bb.inv_inertia * r_b_n).dot(r_b_n);
                if inv_sum > 1e-6 {
                    let j = -((vb - va).dot(n) + d_pos.dot(n) * (0.8 / dt)) / inv_sum;
                    let imp = n * j;
                    bb.split_linear_velocity += imp * bb.inv_mass_scalar;
                    bb.split_angular_velocity += bb.inv_inertia * r_b.cross(imp);
                    ba.split_linear_velocity -= imp * ba.inv_mass_scalar;
                    ba.split_angular_velocity -= ba.inv_inertia * r_a.cross(imp);
                }
            }
            let target_b = ba.pose.orientation * *initial_rel_orientation;
            let mut q_diff = bb.pose.orientation * target_b.conjugate();
            if q_diff.w < 0.0 {
                q_diff = -q_diff;
            }
            let ang_bias = Vec3::new(q_diff.x, q_diff.y, q_diff.z) * (2.0 * 0.4 / dt);
            for a in [Vec3::X, Vec3::Y, Vec3::Z] {
                let rel_w = bb.split_angular_velocity - ba.split_angular_velocity;
                let inv_ang = (ba.inv_inertia * a).dot(a) + (bb.inv_inertia * a).dot(a);
                if inv_ang > 1e-6 {
                    let imp = a * (-(rel_w.dot(a) + ang_bias.dot(a)) / inv_ang);
                    bb.split_angular_velocity += bb.inv_inertia * imp;
                    ba.split_angular_velocity -= ba.inv_inertia * imp;
                }
            }
            if *enable_limits {
                let s_pos = d_pos.dot(u);
                let r_a_u = r_a.cross(u);
                let r_b_u = r_b.cross(u);
                let inv_u = ba.inv_mass_scalar
                    + bb.inv_mass_scalar
                    + (ba.inv_inertia * r_a_u).dot(r_a_u)
                    + (bb.inv_inertia * r_b_u).dot(r_b_u);
                if inv_u > 1e-6 {
                    let va = ba.split_linear_velocity + ba.split_angular_velocity.cross(r_a);
                    let vb = bb.split_linear_velocity + bb.split_angular_velocity.cross(r_b);
                    let rel_u = (vb - va).dot(u);
                    if s_pos < *lower_limit {
                        let j = -(rel_u + (s_pos - *lower_limit) * (0.8 / dt)) / inv_u;
                        if j > 0.0 {
                            let imp = u * j;
                            bb.split_linear_velocity += imp * bb.inv_mass_scalar;
                            bb.split_angular_velocity += bb.inv_inertia * r_b.cross(imp);
                            ba.split_linear_velocity -= imp * ba.inv_mass_scalar;
                            ba.split_angular_velocity -= ba.inv_inertia * r_a.cross(imp);
                        }
                    } else if s_pos > *upper_limit {
                        let j = -(rel_u + (s_pos - *upper_limit) * (0.8 / dt)) / inv_u;
                        if j < 0.0 {
                            let imp = u * j;
                            bb.split_linear_velocity += imp * bb.inv_mass_scalar;
                            bb.split_angular_velocity += bb.inv_inertia * r_b.cross(imp);
                            ba.split_linear_velocity -= imp * ba.inv_mass_scalar;
                            ba.split_angular_velocity -= ba.inv_inertia * r_a.cross(imp);
                        }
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
            let linear_bias = ((ba.pose.position + r_a) - (bb.pose.position + r_b)) * (0.8 / dt);
            let va = ba.split_linear_velocity + ba.split_angular_velocity.cross(r_a);
            let vb = bb.split_linear_velocity + bb.split_angular_velocity.cross(r_b);
            let k = build_point_effective_mass_k(
                Vec3::splat(ba.inv_mass_scalar),
                ba.inv_inertia,
                r_a,
                Vec3::splat(bb.inv_mass_scalar),
                bb.inv_inertia,
                r_b,
            );
            if let Some(inv_k) = try_inverse_mat3(k) {
                let imp = inv_k * (-((va - vb) + linear_bias));
                ba.split_linear_velocity += imp * ba.inv_mass_scalar;
                ba.split_angular_velocity += ba.inv_inertia * r_a.cross(imp);
                bb.split_linear_velocity -= imp * bb.inv_mass_scalar;
                bb.split_angular_velocity -= bb.inv_inertia * r_b.cross(imp);
            }
            let u_a = try_normalize_vec3(ba.pose.orientation * *twist_axis_local_a).unwrap_or(Vec3::X);
            let u_b = try_normalize_vec3(bb.pose.orientation * *twist_axis_local_b).unwrap_or(Vec3::X);
            if *enable_swing_limit {
                let swing_angle = u_a.dot(u_b).clamp(-1.0, 1.0).acos();
                if swing_angle > *swing_limit_angle {
                    if let Some(swing_axis) = try_normalize_vec3(u_a.cross(u_b)) {
                        let rel_w = (bb.split_angular_velocity - ba.split_angular_velocity).dot(swing_axis);
                        let inv_ang = (ba.inv_inertia * swing_axis).dot(swing_axis)
                            + (bb.inv_inertia * swing_axis).dot(swing_axis);
                        if inv_ang > 1e-6 {
                            let j = -(rel_w + (swing_angle - *swing_limit_angle) * (0.8 / dt)) / inv_ang;
                            if j < 0.0 {
                                let imp = swing_axis * j;
                                bb.split_angular_velocity += bb.inv_inertia * imp;
                                ba.split_angular_velocity -= ba.inv_inertia * imp;
                            }
                        }
                    }
                }
            }
            if *enable_twist_limit {
                if let Some(u_avg) = try_normalize_vec3(u_a + u_b) {
                    let a_a = try_normalize_vec3(*twist_axis_local_a).unwrap_or(Vec3::X);
                    let (p_a1, _) = ortho_basis(a_a);
                    let p_b1 = initial_rel_orientation.conjugate() * p_a1;
                    let pw_a = ba.pose.orientation * p_a1;
                    let pw_b = bb.pose.orientation * p_b1;
                    if let (Some(pa_proj), Some(pb_proj)) = (
                        try_normalize_vec3(pw_a - u_avg * pw_a.dot(u_avg)),
                        try_normalize_vec3(pw_b - u_avg * pw_b.dot(u_avg)),
                    ) {
                        let twist_angle = pa_proj
                            .cross(pb_proj)
                            .dot(u_avg)
                            .atan2(pa_proj.dot(pb_proj).clamp(-1.0, 1.0));
                        let inv_ang = (ba.inv_inertia * u_avg).dot(u_avg)
                            + (bb.inv_inertia * u_avg).dot(u_avg);
                        if inv_ang > 1e-6 {
                            let rel_w = (bb.split_angular_velocity - ba.split_angular_velocity).dot(u_avg);
                            if twist_angle < *lower_twist_limit {
                                let j = -(rel_w + (twist_angle - *lower_twist_limit) * (0.8 / dt))
                                    / inv_ang;
                                if j > 0.0 {
                                    let imp = u_avg * j;
                                    bb.split_angular_velocity += bb.inv_inertia * imp;
                                    ba.split_angular_velocity -= ba.inv_inertia * imp;
                                }
                            } else if twist_angle > *upper_twist_limit {
                                let j = -(rel_w + (twist_angle - *upper_twist_limit) * (0.8 / dt))
                                    / inv_ang;
                                if j < 0.0 {
                                    let imp = u_avg * j;
                                    bb.split_angular_velocity += bb.inv_inertia * imp;
                                    ba.split_angular_velocity -= ba.inv_inertia * imp;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
