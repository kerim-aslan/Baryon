// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use std::sync::RwLock;

use super::{PhysicsWorld, StepProfile};
use crate::collision_system::ManifoldStore;
use crate::snapshot::WorldSnapshot;
use crate::storage::BodyStorage;

impl PhysicsWorld {
	/// Captures a complete deterministic snapshot of the simulation world.
	#[must_use]
	pub fn save_snapshot(&self) -> WorldSnapshot {
		WorldSnapshot {
			bodies: self.storage.to_records_slotmap(),
			joints: self.joints.clone(),
			body_to_joints: self.body_to_joints.clone(),
			static_bvh: self.static_bvh.clone(),
			bvh: self.dynamic_bvh_for_query().clone(),
			manifolds: self.manifolds.to_btree_map(),
			settings: self.settings,
			acceleration_field: self.acceleration_field,
			accumulator: self.accumulator,
			max_body_capacity: self.max_body_capacity,
		}
	}

	/// Restores the simulation world from a previously captured [`WorldSnapshot`].
	pub fn load_snapshot(&mut self, snapshot: &WorldSnapshot) {
		self.storage = BodyStorage::from_records_slotmap(&snapshot.bodies);
		self.joints = snapshot.joints.clone();
		self.body_to_joints = snapshot.body_to_joints.clone();
		self.static_bvh = snapshot.static_bvh.clone();
		self.dynamic_bvh = RwLock::new(snapshot.bvh.clone());
		*self.bvh_query_dirty.get_mut() = false;
		let has_static_bodies = self
			.storage
			.states
			.iter()
			.any(|s| s.body_type == baryon_core::BodyType::Static);
		let rebuild_legacy = has_static_bodies && self.static_bvh.is_empty();
		self.sleeping_bvh.clear();
		self.body_bvh_tree.clear();
		self.awake_non_static_handles.clear();
		let dyn_empty = {
			let dynamic_bvh = self
				.dynamic_bvh
				.get_mut()
				.unwrap_or_else(std::sync::PoisonError::into_inner);
			if rebuild_legacy {
				self.static_bvh.clear();
				dynamic_bvh.clear();
			}
			let mut sorted_entries: Vec<(baryon_core::BodyHandle, usize)> = self
				.storage
				.handles
				.iter()
				.enumerate()
				.map(|(dense, &h)| (h, dense))
				.collect();
			sorted_entries.sort_unstable_by_key(|&(h, _)| h);
			for (h, dense) in sorted_entries {
				let body_type = self.storage.states[dense].body_type;
				let is_sleeping = self.storage.states[dense].is_sleeping();
				if body_type == baryon_core::BodyType::Static {
					if rebuild_legacy || self.storage.colliders[dense].tree_node.is_none() {
						let world_aabb = self.storage.colliders[dense].world_aabb(&self.storage.poses[dense]);
						let node = self.static_bvh.insert_leaf_with_margin(
							h,
							&world_aabb,
							baryon_collision::DynamicBvh::<baryon_core::BodyHandle>::STATIC_FAT_MARGIN,
						);
						self.storage.colliders[dense].tree_node = Some(node);
					}
					self.body_bvh_tree.insert(h, super::BvhTree::Static);
				} else if body_type == baryon_core::BodyType::Dynamic && is_sleeping {
					if !rebuild_legacy
						&& let Some(old_node) = self.storage.colliders[dense].tree_node.take()
					{
						dynamic_bvh.remove_leaf(old_node);
					}
					self.storage.colliders[dense].tree_node = None;
					self.storage.colliders[dense].aabb_dirty = false;
					let world_aabb = self.storage.colliders[dense].world_aabb(&self.storage.poses[dense]);
					let sleep_node = self.sleeping_bvh.insert_leaf_with_margin(
						h,
						&world_aabb,
						baryon_collision::DynamicBvh::<baryon_core::BodyHandle>::STATIC_FAT_MARGIN,
					);
					self.body_bvh_tree.insert(h, super::BvhTree::Sleeping(sleep_node));
				} else {
					if rebuild_legacy || self.storage.colliders[dense].tree_node.is_none() {
						let world_aabb = self.storage.colliders[dense].world_aabb(&self.storage.poses[dense]);
						let node = dynamic_bvh.insert_leaf_with_margin(
							h,
							&world_aabb,
							baryon_collision::DynamicBvh::<baryon_core::BodyHandle>::DEFAULT_FAT_MARGIN,
						);
						self.storage.colliders[dense].tree_node = Some(node);
					}
					self.body_bvh_tree.insert(h, super::BvhTree::Dynamic);
				}
			}
			dynamic_bvh.is_empty()
		};
		*self.dynamic_bvh_empty.get_mut() = dyn_empty;
		*self.sleeping_bvh_empty.get_mut() = self.sleeping_bvh.is_empty();
		self.sleeping_bvh_dirty = !self.sleeping_bvh.is_empty();
		self.ensure_sleeping_bvh_flat();
		self.awake_non_static_dirty = true;
		self.manifolds = ManifoldStore::from_btree_map(&snapshot.manifolds);
		self.settings = snapshot.settings.sanitized();
		self.acceleration_field = snapshot.acceleration_field;
		self.accumulator = snapshot.accumulator;
		self.max_body_capacity = snapshot.max_body_capacity;
		self.solver_workspace.clear();
		self.broadphase_workspace.clear();
		self.scratch_arena.reset();
		self.ordered_handles.clear();
		self.dynamic_handles.clear();
		self.non_static_handles.clear();
		self.joint_handles.clear();
		self.ordered_handles_dirty = true;
		self.dynamic_handles_dirty = true;
		self.joint_handles_dirty = true;
		self.has_dirty_aabbs = true;
		self.last_collision_events.clear();
		self.last_joint_break_events.clear();
		self.last_contact_impulse_events.clear();
		self.last_step_profile = StepProfile::default();
	}
}
