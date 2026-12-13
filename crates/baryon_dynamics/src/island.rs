// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::collision_system::ManifoldStore;
use crate::joint::{Joint, JointKind};
use crate::storage::BodyStorage;
use baryon_core::{BodyHandle, BodyType, JointHandle};
use baryon_math::{Vec3, try_normalize_vec3};
use slotmap::{SecondaryMap, SlotMap};
use rustc_hash::{FxHashMap, FxHashSet};

#[inline]
fn is_moving_kinematic(storage: &BodyStorage, handle: BodyHandle) -> bool {
	storage.dense_index(handle).is_some_and(|d| {
		storage.states[d].body_type == BodyType::Kinematic
			&& (storage.motions[d].linear_velocity.length_squared() > 1e-8
				|| storage.motions[d].angular_velocity.length_squared() > 1e-8)
	})
}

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
		manifolds: &mut ManifoldStore,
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

		for (i, &h) in dynamic_handles.iter().enumerate() {
			self.parent[i] = i;
			let awake = storage.dense_index(h).is_some_and(|d| !storage.states[d].is_sleeping());
			self.is_awake[i] = awake;
			self.handle_to_dense.insert(h, i);
		}

		const WAKE_SPEED_SQ: f32 = 0.12;
		for (meta, manifold) in manifolds.active_meta().iter().zip(manifolds.active_manifolds().iter()) {
			if meta.is_trigger_pair {
				continue;
			}
			let idx_a = self.handle_to_dense.get(meta.body_a).copied();
			let idx_b = self.handle_to_dense.get(meta.body_b).copied();
			match (idx_a, idx_b) {
				(Some(ia), Some(ib)) => {
					let awake_a = self.is_awake[ia];
					let awake_b = self.is_awake[ib];
					if awake_a && awake_b {
						self.unite(ia, ib);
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
							self.unite(ia, ib);
						}
					}
				}
				(Some(dyn_idx), None) | (None, Some(dyn_idx)) => {
					let other = if idx_a.is_some() { meta.body_b } else { meta.body_a };
					if is_moving_kinematic(storage, other) {
						let root = self.find_root(dyn_idx);
						self.is_awake[dyn_idx] = true;
						self.is_awake[root] = true;
					}
				}
				(None, None) => {}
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
			let idx_a = self.handle_to_dense.get(joint.common.body_a).copied();
			let idx_b = self.handle_to_dense.get(joint.common.body_b).copied();
			if is_motor_driving {
				if let Some(ia) = idx_a {
					let root = self.find_root(ia);
					self.is_awake[ia] = true;
					self.is_awake[root] = true;
				}
				if let Some(ib) = idx_b {
					let root = self.find_root(ib);
					self.is_awake[ib] = true;
					self.is_awake[root] = true;
				}
			}
			match (idx_a, idx_b) {
				(Some(ia), Some(ib)) => self.unite(ia, ib),
				(Some(dyn_idx), None) if is_moving_kinematic(storage, joint.common.body_b) => {
					let root = self.find_root(dyn_idx);
					self.is_awake[dyn_idx] = true;
					self.is_awake[root] = true;
				}
				(None, Some(dyn_idx)) if is_moving_kinematic(storage, joint.common.body_a) => {
					let root = self.find_root(dyn_idx);
					self.is_awake[dyn_idx] = true;
					self.is_awake[root] = true;
				}
				_ => {}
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
				if let Some(d) = storage.dense_index(h)
					&& storage.states[d].is_sleeping()
				{
					storage.states[d].wake();
					manifolds.promote_sleeping_for_body(h);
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
	acceleration_field: Vec3,
	dt: f32,
	sleep_linear_threshold: f32,
	sleep_angular_threshold: f32,
	time_to_sleep: f32,
) {
	let lin_thresh_sq = sleep_linear_threshold * sleep_linear_threshold;
	let ang_thresh_sq = sleep_angular_threshold * sleep_angular_threshold;
	let up = try_normalize_vec3(-acceleration_field).unwrap_or(Vec3::Y);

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
				state.sleep_timer = (state.sleep_timer - 2.0 * dt).max(0.0);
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
			let mut unready = FxHashSet::default();
			for &h in island {
				if let Some(d) = storage.dense_index(h) {
					let st = &storage.states[d];
					if st.body_type == BodyType::Dynamic && st.sleep_timer < time_to_sleep {
						unready.insert(h);
					}
				}
			}

			let mut joint_blocked = FxHashSet::default();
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
			let mut candidate_set = FxHashSet::default();
			for &h in island {
				if joint_blocked.contains(&h) {
					continue;
				}
				if let Some(d) = storage.dense_index(h) {
					let st = &storage.states[d];
					if st.body_type == BodyType::Dynamic && st.sleep_timer >= time_to_sleep {
						candidates.push((storage.poses[d].position.dot(up), h));
						candidate_set.insert(h);
					}
				}
			}

			if candidates.is_empty() {
				continue;
			}
			candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

			let mut contacts_by_body: FxHashMap<BodyHandle, Vec<(BodyHandle, Vec3)>> = FxHashMap::default();
			for m in manifolds.active_manifolds() {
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

			let mut grounded_sleep = FxHashSet::default();
			let mut grounded_sleep_list = Vec::new();
			for (_, h) in candidates {
				let Some(adj) = contacts_by_body.get(&h) else {
					continue;
				};
				let mut has_support = false;
				let mut all_supporters_settled = true;
				for &(other, push_normal) in adj {
					if push_normal.dot(up) > 0.35 {
						has_support = true;
						let settled = storage.dense_index(other).is_some_and(|od| {
							let os = &storage.states[od];
							match os.body_type {
								BodyType::Static => true,
								BodyType::Kinematic => {
									let om = &storage.motions[od];
									om.linear_velocity.length_squared() <= 1e-8
										&& om.angular_velocity.length_squared() <= 1e-8
								}
								BodyType::Dynamic => os.is_sleeping() || grounded_sleep.contains(&other),
							}
						});
						if !settled {
							all_supporters_settled = false;
							break;
						}
					}
				}
				if has_support && all_supporters_settled && grounded_sleep.insert(h) {
					grounded_sleep_list.push(h);
				}
			}

			for h in grounded_sleep_list {
				if let Some(d) = storage.dense_index(h) {
					storage.states[d].set_sleeping(true);
					storage.motions[d].linear_velocity = Vec3::ZERO;
					storage.motions[d].angular_velocity = Vec3::ZERO;
				}
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use crate::{BodyDesc, JointDesc, PhysicsWorld};
	use baryon_collision::Shape;
	use baryon_core::{BodyHandle, BodyType};
	use baryon_math::{Pose, Vec3};

	fn ground(w: &mut PhysicsWorld) {
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(50.0, 0.5, 50.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	}

	fn stack(w: &mut PhysicsWorld, x: f32, n: usize) -> Vec<BodyHandle> {
		(0..n)
			.map(|i| {
				w.create_body(BodyDesc {
					pose: Pose::from_position(Vec3::new(x, 0.5 + i as f32 * 1.0, 0.0)),
					shape: Shape::Box {
						half_extents: Vec3::splat(0.5),
					},
					mass: 1.0,
					..Default::default()
				})
				.unwrap()
			})
			.collect()
	}

	fn islands(w: &mut PhysicsWorld) -> Vec<Vec<BodyHandle>> {
		w.island_builder
			.build_islands(&mut w.storage, &w.dynamic_handles, &mut w.manifolds, &w.joints, &w.joint_handles)
	}

	fn sorted(mut v: Vec<BodyHandle>) -> Vec<BodyHandle> {
		v.sort_unstable();
		v
	}

	#[test]
	fn static_ground_does_not_merge_separate_stacks() {
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		ground(&mut w);
		let s1 = stack(&mut w, -5.0, 3);
		let s2 = stack(&mut w, 5.0, 3);
		for _ in 0..10 {
			w.step(1.0 / 60.0);
		}
		let mut isl: Vec<_> = islands(&mut w).into_iter().map(sorted).collect();
		isl.sort();
		assert_eq!(isl.len(), 2, "two stacks touching only static ground must form 2 islands: {isl:?}");
		assert!(isl.contains(&sorted(s1)) && isl.contains(&sorted(s2)));
	}

	#[test]
	fn joint_merges_islands_and_disabled_joint_does_not() {
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::ZERO);
		let a = stack(&mut w, -5.0, 1)[0];
		let b = stack(&mut w, 5.0, 1)[0];
		w.body_mut(a).unwrap().set_linear_velocity(Vec3::X).unwrap();
		w.body_mut(b).unwrap().set_linear_velocity(Vec3::X).unwrap();
		w.step(1.0 / 60.0);
		assert_eq!(islands(&mut w).len(), 2);

		let j = w.create_joint(JointDesc::distance(a, b, 10.0)).unwrap();
		w.step(1.0 / 60.0);
		let isl = islands(&mut w);
		assert_eq!(isl.len(), 1);
		assert_eq!(sorted(isl[0].clone()), sorted(vec![a, b]));

		w.joint_mut(j).unwrap().set_enabled(false);
		w.step(1.0 / 60.0);
		assert_eq!(islands(&mut w).len(), 2, "disabled joint must not link islands");
	}

	#[test]
	fn resting_stack_sleeps_as_a_whole_and_wakes_on_impact() {
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::new(0.0, -9.81, 0.0));
		ground(&mut w);
		let s = stack(&mut w, 0.0, 3);
		for _ in 0..600 {
			w.step(1.0 / 60.0);
		}
		assert!(
			s.iter().all(|&h| w.body(h).unwrap().state.is_sleeping()),
			"a settled stack should fall asleep as one island"
		);
		assert!(islands(&mut w).is_empty(), "sleeping islands are not active");

		// A fast projectile hits the top box. Wake-up propagates only through contacts that are
		// actually disturbed (penetration > 0.04 or awake speed >= ~0.35 m/s), so the struck box
		// and the box beneath it wake while the undisturbed bottom box may keep sleeping.
		w.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-3.0, 2.5, 0.0)),
			shape: Shape::Sphere { radius: 0.3 },
			mass: 5.0,
			linear_velocity: Vec3::new(20.0, 0.0, 0.0),
			..Default::default()
		})
		.unwrap();
		for _ in 0..20 {
			w.step(1.0 / 60.0);
		}
		let top = w.body(s[2]).unwrap();
		assert!(!top.state.is_sleeping(), "struck box must wake");
		assert!(top.pose.position.x > 1.0, "struck box must be knocked away, x={}", top.pose.position.x);
		assert!(!w.body(s[1]).unwrap().state.is_sleeping(), "box under the impact must wake");
		// Remaining stack must stay put and not sink, whether asleep or awake.
		for &h in &s[..2] {
			let p = w.body(h).unwrap().pose.position;
			assert!(p.x.abs() < 0.05 && p.z.abs() < 0.05, "lower stack drifted: {p:?}");
		}
		assert!(w.body(s[0]).unwrap().pose.position.y > 0.45);
	}
}
