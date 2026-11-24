use crate::body::BodyRecord;
use crate::joint::{Joint, JointKind};
use baryon_collision::ContactManifold;
use baryon_core::{BodyHandle, BodyPairKey, BodyType, JointHandle};
use glam::Vec3;
use slotmap::SlotMap;
use std::collections::BTreeMap;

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
}

pub fn update_sleep(
    bodies: &mut SlotMap<BodyHandle, BodyRecord>,
    islands: &[Vec<BodyHandle>],
    dt: f32,
    sleep_linear_threshold: f32,
    sleep_angular_threshold: f32,
    time_to_sleep: f32,
) {
    let lin_thresh_sq = sleep_linear_threshold * sleep_linear_threshold;
    let ang_thresh_sq = sleep_angular_threshold * sleep_angular_threshold;

    for island in islands {
        let mut all_ready_to_sleep = true;
        let is_large_island = island.len() > 16;

        for &h in island {
            let Some(body) = bodies.get_mut(h) else {
                continue;
            };
            if body.state.body_type != BodyType::Dynamic {
                continue;
            }

            let below_threshold = if body.motion.linear_velocity.length_squared() >= lin_thresh_sq
                || body.motion.angular_velocity.length_squared() >= ang_thresh_sq
            {
                false
            } else {
                if is_large_island && body.state.sleep_timer >= 0.15 {
                    body.motion.linear_velocity *= 0.88;
                    body.motion.angular_velocity *= 0.88;
                }
                true
            };

            if below_threshold {
                body.state.sleep_timer = (body.state.sleep_timer + dt).min(time_to_sleep);
                if is_large_island && body.state.sleep_timer >= time_to_sleep {
                    body.state.is_sleeping = true;
                    body.motion.linear_velocity = Vec3::ZERO;
                    body.motion.angular_velocity = Vec3::ZERO;
                    body.motion.split_linear_velocity = Vec3::ZERO;
                    body.motion.split_angular_velocity = Vec3::ZERO;
                } else if body.state.sleep_timer < time_to_sleep {
                    all_ready_to_sleep = false;
                }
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
                body.motion.split_linear_velocity = Vec3::ZERO;
                body.motion.split_angular_velocity = Vec3::ZERO;
            }
        }
    }
}
