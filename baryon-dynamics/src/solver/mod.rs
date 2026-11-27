mod coloring;
mod contact;
mod island_solve;
mod joint;
mod pcg;
mod types;

use crate::body::{wake_state, BodyRecord};
use crate::joint::{Joint, JointBreakEvent};
use baryon_collision::ContactManifold;
use baryon_core::{
    BodyHandle, BodyPairKey, BodyState, JointHandle, MassProps, Material, Motion, Pose,
};
use baryon_ecs::{Entity, World as EcsWorld};
use island_solve::{solve_single_island_positions_ngs, solve_single_island_velocities};
use rayon::prelude::*;
use slotmap::{SecondaryMap, SlotMap};
use std::collections::BTreeMap;
use types::{IslandWork, SolverBody};

fn build_island_works(
    bodies: &SlotMap<BodyHandle, BodyRecord>,
    islands: &[Vec<BodyHandle>],
    manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    joints: &SlotMap<JointHandle, Joint>,
    joint_handles: &[JointHandle],
) -> Vec<IslandWork> {
    if islands.is_empty() {
        return Vec::new();
    }

    let mut body_to_island: SecondaryMap<BodyHandle, usize> = SecondaryMap::new();
    for (isl_idx, island) in islands.iter().enumerate() {
        for &h in island {
            body_to_island.insert(h, isl_idx);
        }
    }

    let mut island_manifolds: Vec<Vec<(f32, BodyPairKey, ContactManifold)>> =
        vec![Vec::new(); islands.len()];
    for (key, manifold) in manifolds.iter() {
        if let Some(&isl) = body_to_island
            .get(manifold.body_a)
            .or_else(|| body_to_island.get(manifold.body_b))
        {
            let ya = bodies.get(manifold.body_a).map_or(1e9, |r| r.pose.position.y);
            let yb = bodies.get(manifold.body_b).map_or(1e9, |r| r.pose.position.y);
            island_manifolds[isl].push((ya.min(yb), *key, manifold.clone()));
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
            .get(joint.common.body_a)
            .or_else(|| body_to_island.get(joint.common.body_b))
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

        if ms.len() > 1 {
            ms.sort_by(|(low_a, _, a), (low_b, _, b)| {
                low_a
                    .total_cmp(low_b)
                    .then_with(|| a.body_a.cmp(&b.body_a))
                    .then_with(|| a.body_b.cmp(&b.body_b))
            });
        }

        let mut local_bodies: Vec<SolverBody> = Vec::new();
        let mut local_map: SecondaryMap<BodyHandle, usize> = SecondaryMap::new();
        let mut get_or_add = |h: BodyHandle| -> Option<usize> {
            if let Some(&idx) = local_map.get(h) {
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
        for (_, key, m) in ms {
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
    works
}

/// Phase 1 (before position integration): deterministic parallel velocity constraint solver
/// with warm-starting, 2x2 Block LCP contacts, velocity relaxation, coupled joint blocks,
/// PCG chains, and vector reaction impulse breakage detection.
#[allow(clippy::too_many_arguments)]
pub fn solve_island_velocities(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    islands: &[Vec<BodyHandle>],
    manifolds: &mut BTreeMap<BodyPairKey, ContactManifold>,
    joints: &mut SlotMap<JointHandle, Joint>,
    joint_handles: &[JointHandle],
    delta_time: f32,
    velocity_iterations: usize,
    thread_count: usize,
) -> Vec<JointBreakEvent> {
    let mut works = build_island_works(bodies, islands, manifolds, joints, joint_handles);
    if works.is_empty() {
        return Vec::new();
    }

    if thread_count > 1 && works.len() > 1 {
        works.par_iter_mut().for_each(|work| {
            solve_single_island_velocities(work, delta_time, velocity_iterations, thread_count);
        });
    } else {
        for work in &mut works {
            solve_single_island_velocities(work, delta_time, velocity_iterations, thread_count);
        }
    }

    let mut all_break_events = Vec::new();
    for work in works {
        for sb in &work.bodies {
            if sb.is_dynamic {
                if let Some(dst) = bodies.get_mut(sb.handle) {
                    dst.motion.linear_velocity = sb.linear_velocity;
                    dst.motion.angular_velocity = sb.angular_velocity;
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

/// Phase 2 (after position integration): deterministic parallel Post-Integration Non-Linear
/// Gauss-Seidel (NGS) and Newton-PCG position solver directly updating body poses and
/// world inertia tensors on the true curved constraint manifold.
#[allow(clippy::too_many_arguments)]
pub fn solve_island_positions_ngs(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    islands: &[Vec<BodyHandle>],
    manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    joints: &SlotMap<JointHandle, Joint>,
    joint_handles: &[JointHandle],
    delta_time: f32,
    position_iterations: usize,
    thread_count: usize,
) {
    if position_iterations == 0 {
        return;
    }
    let mut works = build_island_works(bodies, islands, manifolds, joints, joint_handles);
    if works.is_empty() {
        return;
    }

    if thread_count > 1 && works.len() > 1 {
        works.par_iter_mut().for_each(|work| {
            solve_single_island_positions_ngs(work, delta_time, position_iterations, thread_count);
        });
    } else {
        for work in &mut works {
            solve_single_island_positions_ngs(work, delta_time, position_iterations, thread_count);
        }
    }

    for work in works {
        for sb in &work.bodies {
            if sb.is_dynamic {
                if let Some(dst) = bodies.get_mut(sb.handle) {
                    dst.pose = sb.pose;
                    dst.mass_props.inverse_inertia_tensor = sb.inv_inertia;
                }
            }
        }
    }
}

fn build_island_works_ecs(
    ecs: &EcsWorld,
    handle_to_entity: &SlotMap<BodyHandle, Entity>,
    islands: &[Vec<BodyHandle>],
    manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    joints: &SlotMap<JointHandle, Joint>,
    joint_handles: &[JointHandle],
) -> Vec<IslandWork> {
    if islands.is_empty() {
        return Vec::new();
    }

    let (Some(poses), Some(motions), Some(masses), Some(materials), Some(states)) = (
        ecs.sparse_set::<Pose>(),
        ecs.sparse_set::<Motion>(),
        ecs.sparse_set::<MassProps>(),
        ecs.sparse_set::<Material>(),
        ecs.sparse_set::<BodyState>(),
    ) else {
        return Vec::new();
    };

    let mut body_to_island: SecondaryMap<BodyHandle, usize> = SecondaryMap::new();
    for (isl_idx, island) in islands.iter().enumerate() {
        for &h in island {
            body_to_island.insert(h, isl_idx);
        }
    }

    let mut island_manifolds: Vec<Vec<(f32, BodyPairKey, ContactManifold)>> =
        vec![Vec::new(); islands.len()];
    for (key, manifold) in manifolds.iter() {
        if let Some(&isl) = body_to_island
            .get(manifold.body_a)
            .or_else(|| body_to_island.get(manifold.body_b))
        {
            let ya = handle_to_entity
                .get(manifold.body_a)
                .and_then(|&e| poses.get(e))
                .map_or(1e9, |p| p.position.y);
            let yb = handle_to_entity
                .get(manifold.body_b)
                .and_then(|&e| poses.get(e))
                .map_or(1e9, |p| p.position.y);
            island_manifolds[isl].push((ya.min(yb), *key, manifold.clone()));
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
            .get(joint.common.body_a)
            .or_else(|| body_to_island.get(joint.common.body_b))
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

        if ms.len() > 1 {
            ms.sort_by(|(low_a, _, a), (low_b, _, b)| {
                low_a
                    .total_cmp(low_b)
                    .then_with(|| a.body_a.cmp(&b.body_a))
                    .then_with(|| a.body_b.cmp(&b.body_b))
            });
        }

        let mut local_bodies: Vec<SolverBody> = Vec::new();
        let mut local_map: SecondaryMap<BodyHandle, usize> = SecondaryMap::new();
        let mut get_or_add = |h: BodyHandle| -> Option<usize> {
            if let Some(&idx) = local_map.get(h) {
                return Some(idx);
            }
            let &entity = handle_to_entity.get(h)?;
            let idx = local_bodies.len();
            local_bodies.push(SolverBody::from_components(
                h,
                poses.get(entity)?,
                motions.get(entity)?,
                masses.get(entity)?,
                materials.get(entity)?,
                states.get(entity)?,
            ));
            local_map.insert(h, idx);
            Some(idx)
        };

        let mut manifold_indices = Vec::with_capacity(ms.len());
        let mut valid_ms = Vec::with_capacity(ms.len());
        for (_, key, m) in ms {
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
    works
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_island_velocities_ecs(
    ecs: &mut EcsWorld,
    handle_to_entity: &SlotMap<BodyHandle, Entity>,
    islands: &[Vec<BodyHandle>],
    manifolds: &mut BTreeMap<BodyPairKey, ContactManifold>,
    joints: &mut SlotMap<JointHandle, Joint>,
    joint_handles: &[JointHandle],
    delta_time: f32,
    velocity_iterations: usize,
    thread_count: usize,
) -> Vec<JointBreakEvent> {
    let mut works =
        build_island_works_ecs(ecs, handle_to_entity, islands, manifolds, joints, joint_handles);
    if works.is_empty() {
        return Vec::new();
    }

    if thread_count > 1 && works.len() > 1 {
        works.par_iter_mut().for_each(|work| {
            solve_single_island_velocities(work, delta_time, velocity_iterations, thread_count);
        });
    } else {
        for work in &mut works {
            solve_single_island_velocities(work, delta_time, velocity_iterations, thread_count);
        }
    }

    let mut all_break_events = Vec::new();
    if let Ok((Some(mut motions), Some(mut states))) =
        ecs.sparse_sets_mut::<(&mut Motion, &mut BodyState)>()
    {
        for work in works {
            for sb in &work.bodies {
                if sb.is_dynamic {
                    if let Some(&entity) = handle_to_entity.get(sb.handle) {
                        if let Some(motion) = motions.get_mut(entity) {
                            motion.linear_velocity = sb.linear_velocity;
                            motion.angular_velocity = sb.angular_velocity;
                        }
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
                if let Some(&entity) = handle_to_entity.get(ev.body_a) {
                    if let Some(st) = states.get_mut(entity) {
                        wake_state(st);
                    }
                }
                if let Some(&entity) = handle_to_entity.get(ev.body_b) {
                    if let Some(st) = states.get_mut(entity) {
                        wake_state(st);
                    }
                }
                all_break_events.push(ev);
            }
        }
    }
    all_break_events
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_island_positions_ngs_ecs(
    ecs: &mut EcsWorld,
    handle_to_entity: &SlotMap<BodyHandle, Entity>,
    islands: &[Vec<BodyHandle>],
    manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    joints: &SlotMap<JointHandle, Joint>,
    joint_handles: &[JointHandle],
    delta_time: f32,
    position_iterations: usize,
    thread_count: usize,
) {
    if position_iterations == 0 {
        return;
    }
    let mut works =
        build_island_works_ecs(ecs, handle_to_entity, islands, manifolds, joints, joint_handles);
    if works.is_empty() {
        return;
    }

    if thread_count > 1 && works.len() > 1 {
        works.par_iter_mut().for_each(|work| {
            solve_single_island_positions_ngs(work, delta_time, position_iterations, thread_count);
        });
    } else {
        for work in &mut works {
            solve_single_island_positions_ngs(work, delta_time, position_iterations, thread_count);
        }
    }

    if let Ok((Some(mut poses), Some(mut masses))) =
        ecs.sparse_sets_mut::<(&mut Pose, &mut MassProps)>()
    {
        for work in works {
            for sb in &work.bodies {
                if sb.is_dynamic {
                    if let Some(&entity) = handle_to_entity.get(sb.handle) {
                        if let Some(pose) = poses.get_mut(entity) {
                            *pose = sb.pose;
                        }
                        if let Some(mass) = masses.get_mut(entity) {
                            mass.inverse_inertia_tensor = sb.inv_inertia;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::BodyDesc;
    use baryon_collision::{ContactPoint, Shape};
    use baryon_core::{BodyType, Pose};
    use glam::Vec3;

    #[test]
    fn manifold_overrides_affect_restitution_friction_rolling_and_tangent_velocity() {
        let mut bodies: SlotMap<BodyHandle, BodyRecord> = SlotMap::with_key();
        let floor = bodies.insert(
            BodyRecord::from_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
                shape: Shape::Box {
                    half_extents: Vec3::splat(5.0),
                },
                body_type: BodyType::Static,
                friction: 0.0,
                restitution: 0.0,
                rolling_friction: 0.0,
                ..Default::default()
            })
            .unwrap(),
        );
        let box_h = bodies.insert(
            BodyRecord::from_desc(BodyDesc {
                pose: Pose::from_position(Vec3::new(0.0, 0.5, 0.0)),
                shape: Shape::Box {
                    half_extents: Vec3::splat(0.5),
                },
                body_type: BodyType::Dynamic,
                linear_velocity: Vec3::new(0.0, -5.0, 0.0),
                angular_velocity: Vec3::new(0.0, 0.0, 4.0),
                friction: 0.0,
                restitution: 0.0,
                rolling_friction: 0.0,
                ..Default::default()
            })
            .unwrap(),
        );

        let mut manifold = ContactManifold::new(box_h, floor);
        assert_eq!(manifold.friction_override, None);
        assert_eq!(manifold.restitution_override, None);
        assert_eq!(manifold.rolling_friction_override, None);
        assert_eq!(manifold.tangent_velocity, Vec3::ZERO);

        manifold.normal = Vec3::Y;
        manifold.penetration = 0.01;
        manifold.compute_tangents();
        manifold.add_contact(ContactPoint {
            world_position: Vec3::ZERO,
            local_point_a: Vec3::new(0.0, -0.5, 0.0),
            local_point_b: Vec3::new(0.0, 0.5, 0.0),
            penetration: 0.01,
            ..Default::default()
        });
        manifold.restitution_override = Some(0.8);
        manifold.friction_override = Some(0.9);
        manifold.rolling_friction_override = Some(0.5);
        manifold.tangent_velocity = Vec3::new(2.0, 0.0, 0.0);

        let mut manifolds = BTreeMap::new();
        manifolds.insert(BodyPairKey::new(box_h, floor), manifold);
        let mut joints: SlotMap<JointHandle, Joint> = SlotMap::with_key();
        let islands = vec![vec![box_h]];

        solve_island_velocities(
            &mut bodies,
            &islands,
            &mut manifolds,
            &mut joints,
            &[],
            1.0 / 60.0,
            12,
            1,
        );

        let b = bodies.get(box_h).unwrap();
        // Restitution override = 0.8 on -5.0 m/s impact produces strong upward bounce.
        assert!(b.motion.linear_velocity.y > 3.0, "vy={}", b.motion.linear_velocity.y);
        // Tangent velocity + friction override drives box toward +X conveyor velocity.
        assert!(b.motion.linear_velocity.x > 0.5, "vx={}", b.motion.linear_velocity.x);
        // Rolling friction override reduces z angular velocity compared to unopposed.
        assert!(b.motion.angular_velocity.z < 4.0, "wz={}", b.motion.angular_velocity.z);
    }

    fn assert_pose_motion_bits_eq(a_pose: &Pose, a_mot: &Motion, b_pose: &Pose, b_mot: &Motion) {
        assert_eq!(a_pose.position.x.to_bits(), b_pose.position.x.to_bits());
        assert_eq!(a_pose.position.y.to_bits(), b_pose.position.y.to_bits());
        assert_eq!(a_pose.position.z.to_bits(), b_pose.position.z.to_bits());
        assert_eq!(
            a_pose.orientation.x.to_bits(),
            b_pose.orientation.x.to_bits()
        );
        assert_eq!(
            a_pose.orientation.y.to_bits(),
            b_pose.orientation.y.to_bits()
        );
        assert_eq!(
            a_pose.orientation.z.to_bits(),
            b_pose.orientation.z.to_bits()
        );
        assert_eq!(
            a_pose.orientation.w.to_bits(),
            b_pose.orientation.w.to_bits()
        );
        assert_eq!(
            a_mot.linear_velocity.x.to_bits(),
            b_mot.linear_velocity.x.to_bits()
        );
        assert_eq!(
            a_mot.linear_velocity.y.to_bits(),
            b_mot.linear_velocity.y.to_bits()
        );
        assert_eq!(
            a_mot.linear_velocity.z.to_bits(),
            b_mot.linear_velocity.z.to_bits()
        );
        assert_eq!(
            a_mot.angular_velocity.x.to_bits(),
            b_mot.angular_velocity.x.to_bits()
        );
        assert_eq!(
            a_mot.angular_velocity.y.to_bits(),
            b_mot.angular_velocity.y.to_bits()
        );
        assert_eq!(
            a_mot.angular_velocity.z.to_bits(),
            b_mot.angular_velocity.z.to_bits()
        );
    }

    #[test]
    fn static_floor_clique_exclusion_and_overflow_coloring() {
        // 1 static floor (index 0) + 400 dynamic boxes (indices 1..=400) resting on it
        // plus horizontal grid neighbor edges between boxes.
        let num_bodies = 401;
        let is_dyn = |idx: usize| idx != 0;
        let mut pairs = Vec::new();
        for i in 1..=400 {
            pairs.push((pairs.len(), (i, 0)));
        }
        // Connect 20x20 grid neighbors so boxes also have dynamic-dynamic edges.
        for r in 0..20 {
            for c in 0..20 {
                let idx = 1 + r * 20 + c;
                if c + 1 < 20 {
                    pairs.push((pairs.len(), (idx, idx + 1)));
                }
                if r + 1 < 20 {
                    pairs.push((pairs.len(), (idx, idx + 20)));
                }
            }
        }
        let buckets = coloring::color_constraints(
            num_bodies,
            is_dyn,
            pairs.iter().copied(),
            pairs.len(),
        );
        // Bounded colors (<= 16), NOT O(N) clique on static floor.
        assert!(
            buckets.ranges.len() <= 16,
            "expected <= 16 colors, got {}",
            buckets.ranges.len()
        );

        // Verify no dynamic body appears twice in any color bucket.
        for &(start, end) in &buckets.ranges {
            let mut seen = vec![false; num_bodies];
            for &orig_idx in &buckets.order[start..end] {
                let (_, (ia, ib)) = pairs[orig_idx];
                if is_dyn(ia) {
                    assert!(!seen[ia], "duplicate dynamic body {ia} in color");
                    seen[ia] = true;
                }
                if is_dyn(ib) {
                    assert!(!seen[ib], "duplicate dynamic body {ib} in color");
                    seen[ib] = true;
                }
            }
        }

        // Degree >= 64 overflow fallback test: star graph around dynamic hub 0 with 80 leaves.
        let star_n = 81;
        let star_pairs: Vec<(usize, (usize, usize))> =
            (1..=80).map(|leaf| (leaf - 1, (0, leaf))).collect();
        let star_buckets = coloring::color_constraints(
            star_n,
            |_| true,
            star_pairs.iter().copied(),
            star_pairs.len(),
        );
        assert_eq!(star_buckets.ranges.len(), 80);
        for &(start, end) in &star_buckets.ranges {
            assert_eq!(end - start, 1);
        }
    }

    #[test]
    fn single_large_island_boxes_bit_identical_t1_vs_t4() {
        use crate::PhysicsWorld;
        use baryon_core::SimulationSettings;

        let build_world = |thread_count: usize| {
            let mut world = PhysicsWorld::new();
            world.set_settings(SimulationSettings {
                thread_count,
                enable_sleeping: false,
                ..Default::default()
            });
            world.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));

            // 1 static floor
            world
                .create_body_desc(BodyDesc {
                    pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
                    shape: Shape::Box {
                        half_extents: Vec3::new(50.0, 0.5, 50.0),
                    },
                    body_type: BodyType::Static,
                    ..Default::default()
                })
                .unwrap();

            // 10 x 4 x 8 = 320 boxes touching floor + neighbors in 1 connected island
            let mut handles = Vec::with_capacity(320);
            for iy in 0..4 {
                for iz in 0..8 {
                    for ix in 0..10 {
                        let h = world
                            .create_body_desc(BodyDesc {
                                pose: Pose::from_position(Vec3::new(
                                    (ix as f32 - 4.5) * 0.99,
                                    0.49 + iy as f32 * 0.98,
                                    (iz as f32 - 3.5) * 0.99,
                                )),
                                shape: Shape::Box {
                                    half_extents: Vec3::splat(0.5),
                                },
                                body_type: BodyType::Dynamic,
                                ..Default::default()
                            })
                            .unwrap();
                        handles.push(h);
                    }
                }
            }
            (world, handles)
        };

        let (mut w1, h1) = build_world(1);
        let (mut w4, h4) = build_world(4);

        for _ in 0..6 {
            w1.step(1.0 / 60.0);
            w4.step(1.0 / 60.0);
        }

        assert_eq!(w1.last_step_profile().island_count, 1);
        assert_eq!(w4.last_step_profile().island_count, 1);
        assert!(
            w1.last_step_profile().manifold_count >= coloring::COLORING_THRESHOLD,
            "expected >= {} manifolds to exercise colored path, got {}",
            coloring::COLORING_THRESHOLD,
            w1.last_step_profile().manifold_count
        );

        let motions1 = w1.ecs_world().sparse_set::<Motion>().unwrap();
        let motions4 = w4.ecs_world().sparse_set::<Motion>().unwrap();
        for (a, b) in h1.iter().zip(h4.iter()) {
            let p1 = w1.body_pose(*a).unwrap();
            let p4 = w4.body_pose(*b).unwrap();
            let m1 = motions1.get(w1.body_entity(*a).unwrap()).unwrap();
            let m4 = motions4.get(w4.body_entity(*b).unwrap()).unwrap();
            assert_pose_motion_bits_eq(&p1, m1, &p4, m4);
        }
    }

    #[test]
    fn mixed_kinematic_lock_axis_and_overrides_colored_bit_identical() {
        use baryon_core::LockAxis;

        let build_scene = || {
            let mut bodies: SlotMap<BodyHandle, BodyRecord> = SlotMap::with_key();
            let kin = bodies.insert(
                BodyRecord::from_desc(BodyDesc {
                    pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
                    shape: Shape::Box {
                        half_extents: Vec3::new(100.0, 0.5, 100.0),
                    },
                    body_type: BodyType::Kinematic,
                    linear_velocity: Vec3::new(1.5, 0.0, -0.5),
                    angular_velocity: Vec3::new(0.0, 0.25, 0.0),
                    ..Default::default()
                })
                .unwrap(),
            );

            let mut dyn_handles = Vec::new();
            let mut manifolds = BTreeMap::new();
            let count = coloring::COLORING_THRESHOLD + 64;
            for i in 0..count {
                let locked_axes = match i % 3 {
                    0 => LockAxis::ANGULAR_Y,
                    1 => LockAxis::LINEAR_Z,
                    _ => LockAxis::NONE,
                };
                let bh = bodies.insert(
                    BodyRecord::from_desc(BodyDesc {
                        pose: Pose::from_position(Vec3::new((i as f32) * 1.1, 0.48, 0.0)),
                        shape: Shape::Box {
                            half_extents: Vec3::splat(0.5),
                        },
                        body_type: BodyType::Dynamic,
                        linear_velocity: Vec3::new(0.1 * ((i % 5) as f32), -2.5, 0.2),
                        angular_velocity: Vec3::new(0.3, 1.0, -0.4),
                        locked_axes,
                        ..Default::default()
                    })
                    .unwrap(),
                );
                let mut m = ContactManifold::new(bh, kin);
                m.normal = Vec3::Y;
                m.penetration = 0.02;
                m.compute_tangents();
                m.add_contact(ContactPoint {
                    world_position: Vec3::new((i as f32) * 1.1, 0.0, 0.0),
                    local_point_a: Vec3::new(0.0, -0.5, 0.0),
                    local_point_b: Vec3::new((i as f32) * 1.1, 0.5, 0.0),
                    penetration: 0.02,
                    ..Default::default()
                });
                m.friction_override = Some(0.65);
                m.restitution_override = Some(0.3);
                m.rolling_friction_override = Some(0.2);
                m.tangent_velocity = Vec3::new(0.75, 0.0, 0.0);
                manifolds.insert(BodyPairKey::new(bh, kin), m);
                dyn_handles.push(bh);
            }
            // Add dynamic-dynamic neighbor manifolds so multiple color buckets form.
            for i in 0..(count - 1) {
                let a = dyn_handles[i];
                let b = dyn_handles[i + 1];
                let mut m = ContactManifold::new(a, b);
                m.normal = Vec3::X;
                m.penetration = 0.005;
                m.compute_tangents();
                m.add_contact(ContactPoint {
                    world_position: Vec3::new((i as f32) * 1.1 + 0.55, 0.48, 0.0),
                    local_point_a: Vec3::new(0.5, 0.0, 0.0),
                    local_point_b: Vec3::new(-0.5, 0.0, 0.0),
                    penetration: 0.005,
                    ..Default::default()
                });
                manifolds.insert(BodyPairKey::new(a, b), m);
            }
            let islands = vec![dyn_handles.clone()];
            (bodies, islands, manifolds, dyn_handles)
        };

        let (mut b1, isl1, mut m1, h1) = build_scene();
        let (mut b4, isl4, mut m4, h4) = build_scene();
        let mut j1: SlotMap<JointHandle, Joint> = SlotMap::with_key();
        let mut j4: SlotMap<JointHandle, Joint> = SlotMap::with_key();

        solve_island_velocities(&mut b1, &isl1, &mut m1, &mut j1, &[], 1.0 / 60.0, 12, 1);
        solve_island_positions_ngs(&mut b1, &isl1, &m1, &j1, &[], 1.0 / 60.0, 4, 1);

        solve_island_velocities(&mut b4, &isl4, &mut m4, &mut j4, &[], 1.0 / 60.0, 12, 4);
        solve_island_positions_ngs(&mut b4, &isl4, &m4, &j4, &[], 1.0 / 60.0, 4, 4);

        for (a, b) in h1.iter().zip(h4.iter()) {
            let ra = b1.get(*a).unwrap();
            let rb = b4.get(*b).unwrap();
            assert_pose_motion_bits_eq(&ra.pose, &ra.motion, &rb.pose, &rb.motion);
        }
    }

    #[test]
    fn mixed_pcg_and_large_non_pcg_breakable_joints_bit_identical() {
        use glam::Quat;

        let build_scene = || {
            let mut bodies: SlotMap<BodyHandle, BodyRecord> = SlotMap::with_key();
            let anchor = bodies.insert(
                BodyRecord::from_desc(BodyDesc {
                    pose: Pose::from_position(Vec3::ZERO),
                    shape: Shape::Sphere { radius: 0.25 },
                    body_type: BodyType::Static,
                    ..Default::default()
                })
                .unwrap(),
            );

            let mut dyn_handles = Vec::new();
            let mut joints: SlotMap<JointHandle, Joint> = SlotMap::with_key();
            let mut joint_handles = Vec::new();

            // 1. PCG BallSocket chain (6 links)
            let mut prev = anchor;
            for i in 0..6 {
                let bh = bodies.insert(
                    BodyRecord::from_desc(BodyDesc {
                        pose: Pose::from_position(Vec3::new((i + 1) as f32, -0.2, 0.0)),
                        shape: Shape::Sphere { radius: 0.25 },
                        body_type: BodyType::Dynamic,
                        linear_velocity: Vec3::new(0.0, -3.0, 0.5),
                        ..Default::default()
                    })
                    .unwrap(),
                );
                let jh = joints.insert(Joint::ball_socket(
                    prev,
                    bh,
                    Vec3::new(0.5, 0.0, 0.0),
                    Vec3::new(-0.5, 0.0, 0.0),
                ));
                joint_handles.push(jh);
                dyn_handles.push(bh);
                prev = bh;
            }

            // 2. PCG stiff Distance chain (6 links)
            let mut prev_d = anchor;
            for i in 0..6 {
                let bh = bodies.insert(
                    BodyRecord::from_desc(BodyDesc {
                        pose: Pose::from_position(Vec3::new(0.0, -((i + 1) as f32), 2.0)),
                        shape: Shape::Sphere { radius: 0.25 },
                        body_type: BodyType::Dynamic,
                        linear_velocity: Vec3::new(2.0, -1.0, 0.0),
                        ..Default::default()
                    })
                    .unwrap(),
                );
                let jh = joints.insert(Joint::distance(prev_d, bh, Vec3::ZERO, Vec3::ZERO, 1.0));
                joint_handles.push(jh);
                dyn_handles.push(bh);
                prev_d = bh;
            }

            // 3. Large non-PCG joint network (>= COLORING_THRESHOLD + 64) with breakable joints
            let non_pcg_count = coloring::COLORING_THRESHOLD + 64;
            for i in 0..non_pcg_count {
                let a = bodies.insert(
                    BodyRecord::from_desc(BodyDesc {
                        pose: Pose::from_position(Vec3::new(10.0 + i as f32 * 2.0, 0.0, 0.0)),
                        shape: Shape::Box {
                            half_extents: Vec3::splat(0.4),
                        },
                        body_type: BodyType::Dynamic,
                        linear_velocity: Vec3::new(0.0, 1.0 + (i % 7) as f32, 0.0),
                        ..Default::default()
                    })
                    .unwrap(),
                );
                let b = bodies.insert(
                    BodyRecord::from_desc(BodyDesc {
                        pose: Pose::from_position(Vec3::new(10.0 + i as f32 * 2.0, 1.0, 0.0)),
                        shape: Shape::Box {
                            half_extents: Vec3::splat(0.4),
                        },
                        body_type: BodyType::Dynamic,
                        linear_velocity: Vec3::new(0.0, -8.0, 0.0),
                        ..Default::default()
                    })
                    .unwrap(),
                );
                let mut j = match i % 3 {
                    0 => Joint::revolute(
                        a,
                        b,
                        Vec3::new(0.0, 0.5, 0.0),
                        Vec3::new(0.0, -0.5, 0.0),
                        Vec3::Z,
                        Vec3::Z,
                        Quat::IDENTITY,
                    ),
                    1 => Joint::fixed(
                        a,
                        b,
                        Vec3::new(0.0, 0.5, 0.0),
                        Vec3::new(0.0, -0.5, 0.0),
                        Quat::IDENTITY,
                    ),
                    _ => Joint::spring(a, b, Vec3::ZERO, Vec3::ZERO, 0.8, 200.0, 10.0),
                };
                if i % 10 == 0 {
                    j.common.break_impulse = 1.0;
                }
                let jh = joints.insert(j);
                joint_handles.push(jh);
                dyn_handles.push(a);
                dyn_handles.push(b);
            }

            let manifolds = BTreeMap::new();
            let islands = vec![dyn_handles.clone()];
            (bodies, islands, manifolds, joints, joint_handles, dyn_handles)
        };

        let (mut b1, isl1, mut m1, mut j1, jh1, h1) = build_scene();
        let (mut b4, isl4, mut m4, mut j4, jh4, h4) = build_scene();

        let ev1 = solve_island_velocities(&mut b1, &isl1, &mut m1, &mut j1, &jh1, 1.0 / 60.0, 12, 1);
        solve_island_positions_ngs(&mut b1, &isl1, &m1, &j1, &jh1, 1.0 / 60.0, 4, 1);

        let ev4 = solve_island_velocities(&mut b4, &isl4, &mut m4, &mut j4, &jh4, 1.0 / 60.0, 12, 4);
        solve_island_positions_ngs(&mut b4, &isl4, &m4, &j4, &jh4, 1.0 / 60.0, 4, 4);

        assert!(!ev1.is_empty(), "expected some breakable joints to break");
        assert_eq!(ev1.len(), ev4.len());
        for (e1, e4) in ev1.iter().zip(ev4.iter()) {
            assert_eq!(e1.joint, e4.joint);
            assert_eq!(e1.break_impulse.to_bits(), e4.break_impulse.to_bits());
        }
        for (a, b) in h1.iter().zip(h4.iter()) {
            let ra = b1.get(*a).unwrap();
            let rb = b4.get(*b).unwrap();
            assert_pose_motion_bits_eq(&ra.pose, &ra.motion, &rb.pose, &rb.motion);
        }
    }
}
