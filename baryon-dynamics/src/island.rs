use crate::body::BodyRecord;
use crate::joint::{Joint, JointKind};
use baryon_collision::ContactManifold;
use baryon_core::{BodyHandle, BodyPairKey, BodyState, BodyType, JointHandle, Motion, Pose};
use baryon_ecs::{Entity, World as EcsWorld};
use glam::Vec3;
use slotmap::SlotMap;
use std::collections::{BTreeMap, BTreeSet};

/// Deterministic Union-Find island builder and sleep state updater.
#[derive(Debug, Default, Clone)]
pub struct IslandBuilder {
    parent: Vec<usize>,
    is_awake: Vec<bool>,
}

impl IslandBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn find_root(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn unite(&mut self, a: usize, b: usize) {
        let mut ra = self.find_root(a);
        let mut rb = self.find_root(b);
        if ra == rb {
            return;
        }
        if ra > rb {
            core::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb] = ra;
        self.is_awake[ra] |= self.is_awake[rb];
    }

    pub fn build_islands(
        &mut self,
        bodies: &mut SlotMap<BodyHandle, BodyRecord>,
        dynamic_handles: &[BodyHandle],
        manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
        joints: &SlotMap<JointHandle, Joint>,
        joint_handles: &[JointHandle],
    ) -> Vec<Vec<BodyHandle>> {
        if dynamic_handles.is_empty() {
            return Vec::new();
        }

        let n = dynamic_handles.len();
        self.parent.resize(n, 0);
        self.is_awake.resize(n, false);

        let mut handle_to_dense: BTreeMap<BodyHandle, usize> = BTreeMap::new();
        let mut any_awake = false;
        for (i, &h) in dynamic_handles.iter().enumerate() {
            self.parent[i] = i;
            let awake = bodies.get(h).is_some_and(|b| !b.state.is_sleeping);
            self.is_awake[i] = awake;
            if awake {
                any_awake = true;
            }
            handle_to_dense.insert(h, i);
        }

        if !any_awake {
            return Vec::new();
        }

        const WAKE_SPEED_SQ: f32 = 0.12;
        for manifold in manifolds.values() {
            if manifold.is_trigger_pair {
                continue;
            }
            let (Some(&idx_a), Some(&idx_b)) = (
                handle_to_dense.get(&manifold.body_a),
                handle_to_dense.get(&manifold.body_b),
            ) else {
                continue;
            };
            let awake_a = self.is_awake[idx_a];
            let awake_b = self.is_awake[idx_b];
            if awake_a && awake_b {
                self.unite(idx_a, idx_b);
            } else if awake_a != awake_b {
                let awake_handle = if awake_a {
                    manifold.body_a
                } else {
                    manifold.body_b
                };
                let mut should_wake = manifold.penetration > 0.04;
                if !should_wake {
                    if let Some(b) = bodies.get(awake_handle) {
                        if b.motion.linear_velocity.length_squared() >= WAKE_SPEED_SQ
                            || b.motion.angular_velocity.length_squared() >= WAKE_SPEED_SQ
                        {
                            should_wake = true;
                        }
                    }
                }
                if should_wake {
                    self.unite(idx_a, idx_b);
                }
            }
        }

        for &jh in joint_handles {
            let Some(joint) = joints.get(jh) else {
                continue;
            };
            if !joint.common.is_enabled || joint.common.is_broken {
                continue;
            }
            let is_motor_driving = match &joint.kind {
                JointKind::Revolute {
                    enable_motor,
                    motor_speed,
                    ..
                }
                | JointKind::Prismatic {
                    enable_motor,
                    motor_speed,
                    ..
                } => *enable_motor && motor_speed.abs() > 1e-4,
                _ => false,
            };
            if is_motor_driving {
                if let Some(&idx_a) = handle_to_dense.get(&joint.common.body_a) {
                    self.is_awake[idx_a] = true;
                }
                if let Some(&idx_b) = handle_to_dense.get(&joint.common.body_b) {
                    self.is_awake[idx_b] = true;
                }
            }
            if let (Some(&idx_a), Some(&idx_b)) = (
                handle_to_dense.get(&joint.common.body_a),
                handle_to_dense.get(&joint.common.body_b),
            ) {
                self.unite(idx_a, idx_b);
            }
        }

        let mut root_to_island = vec![usize::MAX; n];
        let mut active_islands: Vec<Vec<BodyHandle>> = Vec::new();
        for (i, &h) in dynamic_handles.iter().enumerate() {
            let root = self.find_root(i);
            if self.is_awake[root] {
                let island_idx = if root_to_island[root] == usize::MAX {
                    let idx = active_islands.len();
                    root_to_island[root] = idx;
                    active_islands.push(Vec::new());
                    idx
                } else {
                    root_to_island[root]
                };
                if let Some(body) = bodies.get_mut(h) {
                    body.state.is_sleeping = false;
                }
                active_islands[island_idx].push(h);
            }
        }

        active_islands
    }

    pub(crate) fn build_islands_ecs(
        &mut self,
        ecs: &mut EcsWorld,
        handle_to_entity: &SlotMap<BodyHandle, Entity>,
        dynamic_handles: &[BodyHandle],
        manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
        joints: &SlotMap<JointHandle, Joint>,
        joint_handles: &[JointHandle],
    ) -> Vec<Vec<BodyHandle>> {
        if dynamic_handles.is_empty() {
            return Vec::new();
        }

        let n = dynamic_handles.len();
        self.parent.resize(n, 0);
        self.is_awake.resize(n, false);

        let mut handle_to_dense: BTreeMap<BodyHandle, usize> = BTreeMap::new();
        let mut any_awake = false;
        {
            let (Some(states), Some(motions)) =
                (ecs.sparse_set::<BodyState>(), ecs.sparse_set::<Motion>())
            else {
                return Vec::new();
            };

            for (i, &h) in dynamic_handles.iter().enumerate() {
                self.parent[i] = i;
                let awake = handle_to_entity
                    .get(h)
                    .and_then(|&e| states.get(e))
                    .is_some_and(|st| !st.is_sleeping);
                self.is_awake[i] = awake;
                if awake {
                    any_awake = true;
                }
                handle_to_dense.insert(h, i);
            }

            if !any_awake {
                return Vec::new();
            }

            const WAKE_SPEED_SQ: f32 = 0.12;
            for manifold in manifolds.values() {
                if manifold.is_trigger_pair {
                    continue;
                }
                let (Some(&idx_a), Some(&idx_b)) = (
                    handle_to_dense.get(&manifold.body_a),
                    handle_to_dense.get(&manifold.body_b),
                ) else {
                    continue;
                };
                let awake_a = self.is_awake[idx_a];
                let awake_b = self.is_awake[idx_b];
                if awake_a && awake_b {
                    self.unite(idx_a, idx_b);
                } else if awake_a != awake_b {
                    let awake_handle = if awake_a {
                        manifold.body_a
                    } else {
                        manifold.body_b
                    };
                    let mut should_wake = manifold.penetration > 0.04;
                    if !should_wake {
                        if let Some(m) = handle_to_entity
                            .get(awake_handle)
                            .and_then(|&e| motions.get(e))
                        {
                            if m.linear_velocity.length_squared() >= WAKE_SPEED_SQ
                                || m.angular_velocity.length_squared() >= WAKE_SPEED_SQ
                            {
                                should_wake = true;
                            }
                        }
                    }
                    if should_wake {
                        self.unite(idx_a, idx_b);
                    }
                }
            }
        }

        for &jh in joint_handles {
            let Some(joint) = joints.get(jh) else {
                continue;
            };
            if !joint.common.is_enabled || joint.common.is_broken {
                continue;
            }
            let is_motor_driving = match &joint.kind {
                JointKind::Revolute {
                    enable_motor,
                    motor_speed,
                    ..
                }
                | JointKind::Prismatic {
                    enable_motor,
                    motor_speed,
                    ..
                } => *enable_motor && motor_speed.abs() > 1e-4,
                _ => false,
            };
            if is_motor_driving {
                if let Some(&idx_a) = handle_to_dense.get(&joint.common.body_a) {
                    self.is_awake[idx_a] = true;
                }
                if let Some(&idx_b) = handle_to_dense.get(&joint.common.body_b) {
                    self.is_awake[idx_b] = true;
                }
            }
            if let (Some(&idx_a), Some(&idx_b)) = (
                handle_to_dense.get(&joint.common.body_a),
                handle_to_dense.get(&joint.common.body_b),
            ) {
                self.unite(idx_a, idx_b);
            }
        }

        let mut root_to_island = vec![usize::MAX; n];
        let mut active_islands: Vec<Vec<BodyHandle>> = Vec::new();
        if let Some(states) = ecs.sparse_set_mut::<BodyState>() {
            for (i, &h) in dynamic_handles.iter().enumerate() {
                let root = self.find_root(i);
                if self.is_awake[root] {
                    let island_idx = if root_to_island[root] == usize::MAX {
                        let idx = active_islands.len();
                        root_to_island[root] = idx;
                        active_islands.push(Vec::new());
                        idx
                    } else {
                        root_to_island[root]
                    };
                    if let Some(&entity) = handle_to_entity.get(h) {
                        if let Some(st) = states.get_mut(entity) {
                            st.is_sleeping = false;
                        }
                    }
                    active_islands[island_idx].push(h);
                }
            }
        }

        active_islands
    }
}

#[allow(clippy::too_many_arguments)]
pub fn update_sleep(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    islands: &[Vec<BodyHandle>],
    manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    joints: &SlotMap<JointHandle, Joint>,
    joint_handles: &[JointHandle],
    dt: f32,
    sleep_linear_threshold: f32,
    sleep_angular_threshold: f32,
    time_to_sleep: f32,
) {
    let lin_thresh_sq = sleep_linear_threshold * sleep_linear_threshold;
    let ang_thresh_sq = sleep_angular_threshold * sleep_angular_threshold;

    for island in islands {
        let mut all_ready_to_sleep = true;

        for &h in island {
            let Some(body) = bodies.get_mut(h) else {
                continue;
            };
            if body.state.body_type != BodyType::Dynamic {
                continue;
            }

            let v_sq = body.motion.linear_velocity.length_squared();
            let w_sq = body.motion.angular_velocity.length_squared();

            if v_sq < lin_thresh_sq && w_sq < ang_thresh_sq {
                body.state.sleep_timer = (body.state.sleep_timer + dt).min(time_to_sleep);
                if body.state.sleep_timer < time_to_sleep {
                    all_ready_to_sleep = false;
                }
            } else if v_sq < 4.0 * lin_thresh_sq && w_sq < 4.0 * ang_thresh_sq {
                body.state.sleep_timer = (body.state.sleep_timer - 2.0 * dt).max(0.0);
                body.state.is_sleeping = false;
                all_ready_to_sleep = false;
            } else {
                body.state.sleep_timer = 0.0;
                body.state.is_sleeping = false;
                all_ready_to_sleep = false;
            }
        }

        if all_ready_to_sleep {
            for &h in island {
                let Some(body) = bodies.get_mut(h) else {
                    continue;
                };
                if body.state.body_type != BodyType::Dynamic {
                    continue;
                }
                body.state.is_sleeping = true;
                body.motion.linear_velocity = Vec3::ZERO;
                body.motion.angular_velocity = Vec3::ZERO;
            }
        } else if island.len() > 16 {
            let mut unready = BTreeSet::new();
            for &h in island {
                if let Some(body) = bodies.get(h) {
                    if body.state.body_type == BodyType::Dynamic
                        && body.state.sleep_timer < time_to_sleep
                    {
                        unready.insert(h);
                    }
                }
            }

            let mut joint_blocked = BTreeSet::new();
            for &jh in joint_handles {
                let Some(joint) = joints.get(jh) else {
                    continue;
                };
                if !joint.common.is_enabled || joint.common.is_broken {
                    continue;
                }
                if unready.contains(&joint.common.body_a) || unready.contains(&joint.common.body_b)
                {
                    joint_blocked.insert(joint.common.body_a);
                    joint_blocked.insert(joint.common.body_b);
                }
            }

            let mut candidates: Vec<(f32, BodyHandle)> = Vec::new();
            let mut candidate_set = BTreeSet::new();
            for &h in island {
                if joint_blocked.contains(&h) {
                    continue;
                }
                if let Some(body) = bodies.get(h) {
                    if body.state.body_type == BodyType::Dynamic
                        && body.state.sleep_timer >= time_to_sleep
                    {
                        candidates.push((body.pose.position.y, h));
                        candidate_set.insert(h);
                    }
                }
            }

            if candidates.is_empty() {
                continue;
            }
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let mut contacts_by_body: BTreeMap<BodyHandle, Vec<(BodyHandle, Vec3)>> =
                BTreeMap::new();
            for m in manifolds.values() {
                if m.is_trigger_pair {
                    continue;
                }
                if candidate_set.contains(&m.body_a) {
                    contacts_by_body
                        .entry(m.body_a)
                        .or_default()
                        .push((m.body_b, m.normal));
                }
                if candidate_set.contains(&m.body_b) {
                    contacts_by_body
                        .entry(m.body_b)
                        .or_default()
                        .push((m.body_a, -m.normal));
                }
            }

            let mut grounded_sleep = BTreeSet::new();
            for (_, h) in candidates {
                let Some(adj) = contacts_by_body.get(&h) else {
                    continue;
                };
                let mut has_support = false;
                let mut all_supporters_settled = true;
                for &(other, push_normal) in adj {
                    if push_normal.y > 0.35 {
                        has_support = true;
                        let settled = bodies.get(other).is_some_and(|ob| {
                            ob.state.body_type != BodyType::Dynamic
                                || ob.state.is_sleeping
                                || grounded_sleep.contains(&other)
                        });
                        if !settled {
                            all_supporters_settled = false;
                            break;
                        }
                    }
                }
                if has_support && all_supporters_settled {
                    grounded_sleep.insert(h);
                }
            }

            for h in grounded_sleep {
                if let Some(body) = bodies.get_mut(h) {
                    body.state.is_sleeping = true;
                    body.motion.linear_velocity = Vec3::ZERO;
                    body.motion.angular_velocity = Vec3::ZERO;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn update_sleep_ecs(
    ecs: &mut EcsWorld,
    handle_to_entity: &SlotMap<BodyHandle, Entity>,
    islands: &[Vec<BodyHandle>],
    manifolds: &BTreeMap<BodyPairKey, ContactManifold>,
    joints: &SlotMap<JointHandle, Joint>,
    joint_handles: &[JointHandle],
    dt: f32,
    sleep_linear_threshold: f32,
    sleep_angular_threshold: f32,
    time_to_sleep: f32,
) {
    let Ok((Some(poses), Some(mut motions), Some(mut states))) =
        ecs.sparse_sets_mut::<(&Pose, &mut Motion, &mut BodyState)>()
    else {
        return;
    };
    let lin_thresh_sq = sleep_linear_threshold * sleep_linear_threshold;
    let ang_thresh_sq = sleep_angular_threshold * sleep_angular_threshold;

    for island in islands {
        let mut all_ready_to_sleep = true;

        for &h in island {
            let Some(&entity) = handle_to_entity.get(h) else {
                continue;
            };
            let (Some(motion), Some(state)) = (motions.get(entity), states.get_mut(entity)) else {
                continue;
            };
            if state.body_type != BodyType::Dynamic {
                continue;
            }

            let v_sq = motion.linear_velocity.length_squared();
            let w_sq = motion.angular_velocity.length_squared();

            if v_sq < lin_thresh_sq && w_sq < ang_thresh_sq {
                state.sleep_timer = (state.sleep_timer + dt).min(time_to_sleep);
                if state.sleep_timer < time_to_sleep {
                    all_ready_to_sleep = false;
                }
            } else if v_sq < 4.0 * lin_thresh_sq && w_sq < 4.0 * ang_thresh_sq {
                state.sleep_timer = (state.sleep_timer - 2.0 * dt).max(0.0);
                state.is_sleeping = false;
                all_ready_to_sleep = false;
            } else {
                state.sleep_timer = 0.0;
                state.is_sleeping = false;
                all_ready_to_sleep = false;
            }
        }

        if all_ready_to_sleep {
            for &h in island {
                let Some(&entity) = handle_to_entity.get(h) else {
                    continue;
                };
                let (Some(motion), Some(state)) = (motions.get_mut(entity), states.get_mut(entity))
                else {
                    continue;
                };
                if state.body_type != BodyType::Dynamic {
                    continue;
                }
                state.is_sleeping = true;
                motion.linear_velocity = Vec3::ZERO;
                motion.angular_velocity = Vec3::ZERO;
            }
        } else if island.len() > 16 {
            let mut unready = BTreeSet::new();
            for &h in island {
                if let Some(&entity) = handle_to_entity.get(h) {
                    if let Some(state) = states.get(entity) {
                        if state.body_type == BodyType::Dynamic && state.sleep_timer < time_to_sleep
                        {
                            unready.insert(h);
                        }
                    }
                }
            }

            let mut joint_blocked = BTreeSet::new();
            for &jh in joint_handles {
                let Some(joint) = joints.get(jh) else {
                    continue;
                };
                if !joint.common.is_enabled || joint.common.is_broken {
                    continue;
                }
                if unready.contains(&joint.common.body_a) || unready.contains(&joint.common.body_b)
                {
                    joint_blocked.insert(joint.common.body_a);
                    joint_blocked.insert(joint.common.body_b);
                }
            }

            let mut candidates: Vec<(f32, BodyHandle)> = Vec::new();
            let mut candidate_set = BTreeSet::new();
            for &h in island {
                if joint_blocked.contains(&h) {
                    continue;
                }
                if let Some(&entity) = handle_to_entity.get(h) {
                    if let (Some(pose), Some(state)) = (poses.get(entity), states.get(entity)) {
                        if state.body_type == BodyType::Dynamic
                            && state.sleep_timer >= time_to_sleep
                        {
                            candidates.push((pose.position.y, h));
                            candidate_set.insert(h);
                        }
                    }
                }
            }

            if candidates.is_empty() {
                continue;
            }
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let mut contacts_by_body: BTreeMap<BodyHandle, Vec<(BodyHandle, Vec3)>> =
                BTreeMap::new();
            for m in manifolds.values() {
                if m.is_trigger_pair {
                    continue;
                }
                if candidate_set.contains(&m.body_a) {
                    contacts_by_body
                        .entry(m.body_a)
                        .or_default()
                        .push((m.body_b, m.normal));
                }
                if candidate_set.contains(&m.body_b) {
                    contacts_by_body
                        .entry(m.body_b)
                        .or_default()
                        .push((m.body_a, -m.normal));
                }
            }

            let mut grounded_sleep = BTreeSet::new();
            for (_, h) in candidates {
                let Some(adj) = contacts_by_body.get(&h) else {
                    continue;
                };
                let mut has_support = false;
                let mut all_supporters_settled = true;
                for &(other, push_normal) in adj {
                    if push_normal.y > 0.35 {
                        has_support = true;
                        let settled = handle_to_entity
                            .get(other)
                            .and_then(|&e| states.get(e))
                            .is_some_and(|os| {
                                os.body_type != BodyType::Dynamic
                                    || os.is_sleeping
                                    || grounded_sleep.contains(&other)
                            });
                        if !settled {
                            all_supporters_settled = false;
                            break;
                        }
                    }
                }
                if has_support && all_supporters_settled {
                    grounded_sleep.insert(h);
                }
            }

            for h in grounded_sleep {
                if let Some(&entity) = handle_to_entity.get(h) {
                    if let (Some(motion), Some(state)) =
                        (motions.get_mut(entity), states.get_mut(entity))
                    {
                        state.is_sleeping = true;
                        motion.linear_velocity = Vec3::ZERO;
                        motion.angular_velocity = Vec3::ZERO;
                    }
                }
            }
        }
    }
}
