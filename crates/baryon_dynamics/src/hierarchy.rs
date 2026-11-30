// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::storage::BodyStorage;
use baryon_core::BodyHandle;
use baryon_math::Pose;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Deterministic, cycle-safe parent-to-child world pose propagation directly over [`BodyStorage`].
/// Returns `true` if any child body's pose was updated (marking its AABB dirty).
pub(crate) fn step_hierarchy(storage: &mut BodyStorage, ordered_handles: &[BodyHandle]) -> bool {
	if storage.linkages.iter().all(Option::is_none) {
		return false;
	}

	let mut children_map: BTreeMap<BodyHandle, Vec<BodyHandle>> = BTreeMap::new();
	let mut roots: Vec<BodyHandle> = Vec::new();
	let mut potential_roots: BTreeSet<BodyHandle> = BTreeSet::new();

	for &h in ordered_handles {
		let Some(dense) = storage.dense_index(h) else {
			continue;
		};
		let Some(linkage) = storage.linkages[dense] else {
			continue;
		};
		if let Some(parent) = linkage.parent {
			children_map.entry(parent).or_default().push(h);
			let parent_has_parent = storage
				.dense_index(parent)
				.and_then(|pd| storage.linkages[pd])
				.and_then(|l| l.parent)
				.is_some();
			if !parent_has_parent {
				potential_roots.insert(parent);
			}
		} else {
			roots.push(h);
		}
	}

	if children_map.is_empty() {
		return false;
	}
	roots.extend(potential_roots);

	let mut updated_any = false;
	let mut visited: BTreeSet<BodyHandle> = BTreeSet::new();
	let mut queue: VecDeque<BodyHandle> = VecDeque::new();
	for root in roots {
		if visited.insert(root) {
			queue.push_back(root);
		}
	}

	while let Some(current) = queue.pop_front() {
		let Some(cur_dense) = storage.dense_index(current) else {
			continue;
		};
		let parent_pose = storage.poses[cur_dense];
		let parent_lin_vel = storage.motions[cur_dense].linear_velocity;
		let parent_ang_vel = storage.motions[cur_dense].angular_velocity;

		let Some(children) = children_map.get(&current) else {
			continue;
		};
		for &child in children {
			if !visited.insert(child) {
				continue;
			}
			let Some(child_dense) = storage.dense_index(child) else {
				continue;
			};
			let Some(linkage) = storage.linkages[child_dense] else {
				continue;
			};
			let new_pos = parent_pose.transform_point(linkage.local_position);
			let world_offset = new_pos - parent_pose.position;
			let new_orient = parent_pose.orientation * linkage.local_orientation;
			storage.poses[child_dense] = Pose::new(new_pos, new_orient);
			storage.motions[child_dense].linear_velocity = parent_lin_vel + parent_ang_vel.cross(world_offset);
			storage.motions[child_dense].angular_velocity = parent_ang_vel;
			storage.colliders[child_dense].aabb_dirty = true;
			let state = storage.states[child_dense];
			storage.masses[child_dense].update_world_inertia(new_orient, state.body_type, state.locked_axes);
			updated_any = true;
			queue.push_back(child);
		}
	}

	updated_any
}
