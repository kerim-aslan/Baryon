// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::NarrowPhase;
use crate::manifold::ContactManifold;
use crate::shape::{Shape, Triangle};
use baryon_core::BodyHandle;
use baryon_math::{Aabb, Pose};

impl NarrowPhase {
	/// Returns `true` if `shape_a` at `pose_a` overlaps `shape_b` at `pose_b`.
	#[must_use]
	pub fn test_overlap(shape_a: &Shape, pose_a: &Pose, shape_b: &Shape, pose_b: &Pose) -> bool {
		if let Shape::Compound(children_a) = shape_a {
			return children_a.iter().any(|child| {
				let child_pose = pose_a.compose(&child.local_pose);
				Self::test_overlap(&child.shape, &child_pose, shape_b, pose_b)
			});
		}
		if let Shape::Compound(children_b) = shape_b {
			return children_b.iter().any(|child| {
				let child_pose = pose_b.compose(&child.local_pose);
				Self::test_overlap(shape_a, pose_a, &child.shape, &child_pose)
			});
		}

		let aabb_a = shape_a.compute_local_aabb().transform_by_pose(pose_a);
		let aabb_b = shape_b.compute_local_aabb().transform_by_pose(pose_b);
		if !aabb_a.intersects(&aabb_b) {
			return false;
		}

		if matches!(shape_a, Shape::StaticMesh(_) | Shape::Heightfield(_))
			&& matches!(shape_b, Shape::StaticMesh(_) | Shape::Heightfield(_))
		{
			return false;
		}

		if let Shape::Heightfield(hf_a) = shape_a {
			return overlap_against_triangles(pose_a, shape_b, pose_b, false, |qaabb, cb| {
				hf_a.query_triangles(qaabb, cb)
			});
		}
		if let Shape::Heightfield(hf_b) = shape_b {
			return overlap_against_triangles(pose_b, shape_a, pose_a, true, |qaabb, cb| {
				hf_b.query_triangles(qaabb, cb)
			});
		}
		if let Shape::StaticMesh(sm_a) = shape_a {
			return overlap_against_triangles(pose_a, shape_b, pose_b, false, |qaabb, cb| {
				sm_a.query_triangles(qaabb, cb)
			});
		}
		if let Shape::StaticMesh(sm_b) = shape_b {
			return overlap_against_triangles(pose_b, shape_a, pose_a, true, |qaabb, cb| {
				sm_b.query_triangles(qaabb, cb)
			});
		}

		match (shape_a, shape_b) {
			(Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) => {
				let r_sum = ra + rb;
				(pose_a.position - pose_b.position).length_squared() <= r_sum * r_sum
			}
			(Shape::Sphere { radius }, Shape::Box { half_extents }) => {
				Self::test_sphere_box(*radius, pose_a, *half_extents, pose_b).is_some()
			}
			(Shape::Box { half_extents }, Shape::Sphere { radius }) => {
				Self::test_sphere_box(*radius, pose_b, *half_extents, pose_a).is_some()
			}
			(Shape::Box { half_extents: ea }, Shape::Box { half_extents: eb }) => {
				let mut m = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
				Self::test_box_box(*ea, pose_a, *eb, pose_b, &mut m)
			}
			_ => Self::gjk(shape_a, pose_a, shape_b, pose_b).is_some(),
		}
	}
}

fn overlap_against_triangles(
	mesh_pose: &Pose,
	other_shape: &Shape,
	other_pose: &Pose,
	other_is_first: bool,
	query_fn: impl FnOnce(&Aabb, &mut dyn FnMut(&Triangle)),
) -> bool {
	let inv_rot = mesh_pose.orientation.conjugate();
	let local_pose = Pose::new(
		inv_rot * (other_pose.position - mesh_pose.position),
		inv_rot * other_pose.orientation,
	);
	let query_aabb = other_shape.compute_local_aabb().transform_by_pose(&local_pose);
	let mut found = false;
	let mut cb = |tri: &Triangle| {
		if found {
			return;
		}
		let tri_shape = Shape::Triangle(*tri);
		let hit = if other_is_first {
			NarrowPhase::gjk(other_shape, other_pose, &tri_shape, mesh_pose).is_some()
		} else {
			NarrowPhase::gjk(&tri_shape, mesh_pose, other_shape, other_pose).is_some()
		};
		if hit {
			found = true;
		}
	};
	query_fn(&query_aabb, &mut cb);
	found
}
