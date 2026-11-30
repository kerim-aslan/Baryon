// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::collision_system::ManifoldStore;
use crate::joint::{Joint, JointKind};
use crate::storage::BodyStorage;
use baryon_core::{BodyHandle, BodyType, JointHandle};
use baryon_math::Vec3;
use slotmap::{SecondaryMap, SlotMap};
use std::collections::{BTreeMap, BTreeSet};

/// Deterministic Union-Find island builder over active dynamic bodies.
#[derive(Debug, Default, Clone)]
pub(crate) struct IslandBuilder {
	parent: Vec<usize>,
	is_awake: Vec<bool>,
	handle_to_dense: SecondaryMap<BodyHandle, usize>,
	root_to_island: Vec<usize>,
}

impl IslandBuilder {
	#[must_use]
	pub(crate) fn new() -> Self {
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

	pub(crate) fn build_islands(
		&mut self,
		storage: &mut BodyStorage,
		dynamic_handles: &[BodyHandle],
		manifolds: &ManifoldStore,
		joints: &SlotMap<JointHandle, Joint>,
		joint_handles: &[JointHandle],
	) -> Vec<Vec<BodyHandle>> {
		if dynamic_handles.is_empty() {
			return Vec::new();
		}

		let n = dynamic_handles.len();
		self.parent.resize(n, 0);
		self.is_awake.resize(n, false);
		self.handle_to_dense.clear();

		let mut any_awake = false;
		for (i, &h) in dynamic_handles.iter().enumerate() {
			self.parent[i] = i;
			let awake = storage.dense_index(h).is_some_and(|d| !storage.states[d].is_sleeping());
			self.is_awake[i] = awake;
			if awake {
				any_awake = true;
			}
			self.handle_to_dense.insert(h, i);
		}

		if !any_awake {
			return Vec::new();
		}

		const WAKE_SPEED_SQ: f32 = 0.12;
		for (meta, manifold) in manifolds.meta.iter().zip(manifolds.manifolds.iter()) {
			if meta.is_trigger_pair {
				continue;
			}
			let (Some(&idx_a), Some(&idx_b)) = (
				self.handle_to_dense.get(meta.body_a),
				self.handle_to_dense.get(meta.body_b),
			) else {
				continue;
			};
			let awake_a = self.is_awake[idx_a];
			let awake_b = self.is_awake[idx_b];
			if awake_a && awake_b {
				self.unite(idx_a, idx_b);
			} else if awake_a != awake_b {
				let awake_handle = if awake_a { meta.body_a } else { meta.body_b };
				let mut should_wake = manifold.penetration > 0.04;
				if !should_wake && let Some(d) = storage.dense_index(awake_handle) {
					let mot = &storage.motions[d];
					if mot.linear_velocity.length_squared() >= WAKE_SPEED_SQ
						|| mot.angular_velocity.length_squared() >= WAKE_SPEED_SQ
					{
						should_wake = true;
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
				if let Some(&idx_a) = self.handle_to_dense.get(joint.common.body_a) {
					self.is_awake[idx_a] = true;
				}
				if let Some(&idx_b) = self.handle_to_dense.get(joint.common.body_b) {
					self.is_awake[idx_b] = true;
				}
			}
			if let (Some(&idx_a), Some(&idx_b)) = (
				self.handle_to_dense.get(joint.common.body_a),
				self.handle_to_dense.get(joint.common.body_b),
			) {
				self.unite(idx_a, idx_b);
			}
		}

		self.root_to_island.clear();
		self.root_to_island.resize(n, usize::MAX);
		let mut active_islands: Vec<Vec<BodyHandle>> = Vec::new();
		for (i, &h) in dynamic_handles.iter().enumerate() {
			let root = self.find_root(i);
			if self.is_awake[root] {
				let island_idx = if self.root_to_island[root] == usize::MAX {
					let idx = active_islands.len();
					self.root_to_island[root] = idx;
					active_islands.push(Vec::new());
					idx
				} else {
					self.root_to_island[root]
				};
				if let Some(d) = storage.dense_index(h) {
					storage.states[d].set_sleeping(false);
				}
				active_islands[island_idx].push(h);
			}
		}

		active_islands
	}
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn update_sleep(
	storage: &mut BodyStorage,
	islands: &[Vec<BodyHandle>],
	manifolds: &ManifoldStore,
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
			let Some(d) = storage.dense_index(h) else {
				continue;
			};
			let state = &mut storage.states[d];
			if state.body_type != BodyType::Dynamic {
				continue;
			}
			let motion = &storage.motions[d];
			let v_sq = motion.linear_velocity.length_squared();
			let w_sq = motion.angular_velocity.length_squared();

			if v_sq < lin_thresh_sq && w_sq < ang_thresh_sq {
				state.sleep_timer = (state.sleep_timer + dt).min(time_to_sleep);
				if state.sleep_timer < time_to_sleep {
					all_ready_to_sleep = false;
				}
			} else if v_sq < 4.0 * lin_thresh_sq && w_sq < 4.0 * ang_thresh_sq {
				state.sleep_timer = 2.0_f32.mul_add(-dt, state.sleep_timer).max(0.0);
				state.set_sleeping(false);
				all_ready_to_sleep = false;
			} else {
				state.sleep_timer = 0.0;
				state.set_sleeping(false);
				all_ready_to_sleep = false;
			}
		}

		if all_ready_to_sleep {
			for &h in island {
				let Some(d) = storage.dense_index(h) else {
					continue;
				};
				if storage.states[d].body_type != BodyType::Dynamic {
					continue;
				}
				storage.states[d].set_sleeping(true);
				storage.motions[d].linear_velocity = Vec3::ZERO;
				storage.motions[d].angular_velocity = Vec3::ZERO;
			}
		} else if island.len() > 16 {
			let mut unready = BTreeSet::new();
			for &h in island {
				if let Some(d) = storage.dense_index(h) {
					let st = &storage.states[d];
					if st.body_type == BodyType::Dynamic && st.sleep_timer < time_to_sleep {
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
				if unready.contains(&joint.common.body_a) || unready.contains(&joint.common.body_b) {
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
				if let Some(d) = storage.dense_index(h) {
					let st = &storage.states[d];
					if st.body_type == BodyType::Dynamic && st.sleep_timer >= time_to_sleep {
						candidates.push((storage.poses[d].position.y, h));
						candidate_set.insert(h);
					}
				}
			}

			if candidates.is_empty() {
				continue;
			}
			candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

			let mut contacts_by_body: BTreeMap<BodyHandle, Vec<(BodyHandle, Vec3)>> = BTreeMap::new();
			for m in manifolds.as_slice() {
				if m.is_trigger_pair {
					continue;
				}
				if candidate_set.contains(&m.body_a) {
					contacts_by_body.entry(m.body_a).or_default().push((m.body_b, m.normal));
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
						let settled = storage.dense_index(other).is_some_and(|od| {
							let os = &storage.states[od];
							os.body_type != BodyType::Dynamic || os.is_sleeping() || grounded_sleep.contains(&other)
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
				if let Some(d) = storage.dense_index(h) {
					storage.states[d].set_sleeping(true);
					storage.motions[d].linear_velocity = Vec3::ZERO;
					storage.motions[d].angular_velocity = Vec3::ZERO;
				}
			}
		}
	}
}
