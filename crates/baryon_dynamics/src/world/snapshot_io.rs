// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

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
			bvh: self.bvh.clone(),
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
		self.bvh = snapshot.bvh.clone();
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
