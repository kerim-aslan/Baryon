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

#[cfg(test)]
mod tests {
	use super::*;
	use crate::{BodyDesc, PhysicsWorld};
	use baryon_collision::Shape;
	use baryon_core::{BodyType, PhysicsError};
	use baryon_math::{Quat, Vec3};

	fn body(w: &mut PhysicsWorld, pos: Vec3, bt: BodyType) -> BodyHandle {
		w.create_body(BodyDesc {
			pose: Pose::from_position(pos),
			shape: Shape::Sphere { radius: 0.1 },
			body_type: bt,
			mass: 1.0,
			..Default::default()
		})
		.unwrap()
	}

	fn world() -> PhysicsWorld {
		let mut w = PhysicsWorld::new();
		w.set_acceleration_field(Vec3::ZERO);
		w
	}

	#[test]
	fn three_level_chain_propagates_pose_and_rigid_velocity() {
		let mut w = world();
		let root = body(&mut w, Vec3::ZERO, BodyType::Kinematic);
		let mid = body(&mut w, Vec3::ZERO, BodyType::Kinematic);
		let leaf = body(&mut w, Vec3::ZERO, BodyType::Kinematic);
		w.body_mut(mid).unwrap().set_parent(Some(root), Vec3::new(1.0, 0.0, 0.0), Quat::from_rotation_y(0.5)).unwrap();
		w.body_mut(leaf).unwrap().set_parent(Some(mid), Vec3::new(0.0, 0.0, 2.0), Quat::IDENTITY).unwrap();
		w.step(1.0 / 60.0);

		// Move and spin the root directly, then propagate.
		let rd = w.storage.dense_index(root).unwrap();
		let root_pose = Pose::new(Vec3::new(3.0, 1.0, -2.0), Quat::from_rotation_y(1.0));
		w.storage.poses[rd] = root_pose;
		w.storage.motions[rd].linear_velocity = Vec3::new(1.0, 0.0, 0.0);
		w.storage.motions[rd].angular_velocity = Vec3::new(0.0, 2.0, 0.0);
		assert!(step_hierarchy(&mut w.storage, &w.ordered_handles));

		let mid_pose = root_pose.compose(&Pose::new(Vec3::new(1.0, 0.0, 0.0), Quat::from_rotation_y(0.5)));
		let leaf_pose = mid_pose.compose(&Pose::from_position(Vec3::new(0.0, 0.0, 2.0)));
		let m = w.body(mid).unwrap();
		let l = w.body(leaf).unwrap();
		assert!((m.pose.position - mid_pose.position).length() < 1e-5);
		assert!(m.pose.orientation.abs_diff_eq(mid_pose.orientation, 1e-5));
		assert!((l.pose.position - leaf_pose.position).length() < 1e-5, "{:?} vs {:?}", l.pose.position, leaf_pose.position);

		// Rigid-body velocity field: v_child = v_parent + w x (p_child - p_parent), w shared.
		let expected_leaf_v = m.motion.linear_velocity + Vec3::new(0.0, 2.0, 0.0).cross(l.pose.position - m.pose.position);
		assert!((l.motion.linear_velocity - expected_leaf_v).length() < 1e-4);
		assert_eq!(l.motion.angular_velocity, Vec3::new(0.0, 2.0, 0.0));
	}

	#[test]
	fn set_parent_rejects_cycles_self_missing_and_non_finite() {
		let mut w = world();
		let a = body(&mut w, Vec3::ZERO, BodyType::Kinematic);
		let b = body(&mut w, Vec3::X, BodyType::Kinematic);
		let c = body(&mut w, Vec3::Y, BodyType::Kinematic);
		w.body_mut(b).unwrap().set_parent(Some(a), Vec3::X, Quat::IDENTITY).unwrap();
		w.body_mut(c).unwrap().set_parent(Some(b), Vec3::X, Quat::IDENTITY).unwrap();

		assert_eq!(
			w.body_mut(a).unwrap().set_parent(Some(c), Vec3::X, Quat::IDENTITY),
			Err(PhysicsError::CycleDetected)
		);
		assert_eq!(
			w.body_mut(a).unwrap().set_parent(Some(a), Vec3::X, Quat::IDENTITY),
			Err(PhysicsError::CycleDetected)
		);
		assert!(w.body_mut(a).unwrap().set_parent(Some(b), Vec3::splat(f32::NAN), Quat::IDENTITY).is_err());

		// Removing the middle body detaches its child; the step must stay well-formed.
		w.destroy_body(b).unwrap();
		w.step(1.0 / 60.0);
		assert!(w.body(c).unwrap().pose.position.is_finite());
	}

	#[test]
	fn no_linkages_is_a_cheap_no_op() {
		let mut w = world();
		body(&mut w, Vec3::ZERO, BodyType::Dynamic);
		w.step(1.0 / 60.0);
		assert!(!step_hierarchy(&mut w.storage, &w.ordered_handles));
	}
}
