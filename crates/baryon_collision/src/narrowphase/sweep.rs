// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::NarrowPhase;
use crate::query::SweepHit;
use crate::shape::{Shape, Triangle};
use baryon_math::{Aabb, Pose, Vec3, try_normalize_vec3};

impl NarrowPhase {
	/// Sweeps `shape_a` linearly from `start_pose_a` along `direction` up to `max_distance`
	/// against stationary `shape_b` at `pose_b` using conservative advancement.
	#[must_use]
	pub fn sweep_shape(
		shape_a: &Shape,
		start_pose_a: &Pose,
		direction: Vec3,
		max_distance: f32,
		shape_b: &Shape,
		pose_b: &Pose,
	) -> Option<SweepHit> {
		if !max_distance.is_finite() || max_distance <= 0.0 {
			return None;
		}
		let dir = try_normalize_vec3(direction)?;

		if let Shape::Compound(children_a) = shape_a {
			let mut best: Option<SweepHit> = None;
			for child in children_a.iter() {
				let child_pose = start_pose_a.compose(&child.local_pose);
				if let Some(hit) = Self::sweep_shape(&child.shape, &child_pose, dir, max_distance, shape_b, pose_b)
					&& best.is_none_or(|b| hit.distance < b.distance)
				{
					best = Some(hit);
				}
			}
			return best;
		}

		if let Shape::Compound(children_b) = shape_b {
			let mut best: Option<SweepHit> = None;
			for child in children_b.iter() {
				let child_pose = pose_b.compose(&child.local_pose);
				if let Some(hit) =
					Self::sweep_shape(shape_a, start_pose_a, dir, max_distance, &child.shape, &child_pose)
					&& best.is_none_or(|b| hit.distance < b.distance)
				{
					best = Some(hit);
				}
			}
			return best;
		}

		if matches!(shape_a, Shape::StaticMesh(_) | Shape::Heightfield(_)) {
			return None;
		}

		if let Shape::StaticMesh(mesh_b) = shape_b {
			return sweep_against_triangles(shape_a, start_pose_a, dir, max_distance, pose_b, |qaabb, cb| {
				mesh_b.query_triangles(qaabb, cb)
			});
		}
		if let Shape::Heightfield(hf_b) = shape_b {
			return sweep_against_triangles(shape_a, start_pose_a, dir, max_distance, pose_b, |qaabb, cb| {
				hf_b.query_triangles(qaabb, cb)
			});
		}

		let aabb_b = shape_b.compute_local_aabb().transform_by_pose(pose_b);
		let aabb_a_start = shape_a.compute_local_aabb().transform_by_pose(start_pose_a);
		let end_pose_a = Pose::new(start_pose_a.position + dir * max_distance, start_pose_a.orientation);
		let aabb_a_end = shape_a.compute_local_aabb().transform_by_pose(&end_pose_a);
		let swept_aabb_a = aabb_a_start.merged(&aabb_a_end).expanded(Vec3::splat(0.05));
		if !swept_aabb_a.intersects(&aabb_b) {
			return None;
		}

		if Self::test_overlap(shape_a, start_pose_a, shape_b, pose_b) {
			return Some(SweepHit {
				point: start_pose_a.position,
				normal: -dir,
				distance: 0.0,
				fraction: 0.0,
				body: None,
			});
		}

		const HIT_TOLERANCE: f32 = 5e-4;
		const MAX_ITER: usize = 48;
		let mut t = 0.0_f32;
		let mut last_valid_pt_b = pose_b.position;
		let mut last_valid_norm = -dir;

		for _ in 0..MAX_ITER {
			let cur_pose_a = Pose::new(start_pose_a.position + dir * t, start_pose_a.orientation);
			let (dist, pt_a, pt_b) = Self::gjk_distance(shape_a, &cur_pose_a, shape_b, pose_b);

			if dist > 1e-4 {
				last_valid_pt_b = pt_b;
				if let Some(n) = try_normalize_vec3(pt_a - pt_b) {
					last_valid_norm = n;
				}
			}

			if dist <= HIT_TOLERANCE {
				let fraction = (t / max_distance).clamp(0.0, 1.0);
				let (point, normal) = if dist < 1e-4 {
					(last_valid_pt_b, last_valid_norm)
				} else {
					(pt_b, try_normalize_vec3(pt_a - pt_b).unwrap_or(-dir))
				};
				return Some(SweepHit {
					point,
					normal,
					distance: t,
					fraction,
					body: None,
				});
			}

			let to_b = pt_b - pt_a;
			let approach = dir.dot(to_b);
			if approach <= 1e-5 * dist {
				break;
			}
			let closing_speed = approach / dist;
			t += (dist - 0.5 * HIT_TOLERANCE).max(1e-4) / closing_speed;
			if t >= max_distance {
				break;
			}
		}
		None
	}
}

fn sweep_against_triangles(
	shape_a: &Shape,
	start_pose_a: &Pose,
	dir: Vec3,
	max_distance: f32,
	pose_b: &Pose,
	query_fn: impl FnOnce(&Aabb, &mut dyn FnMut(&Triangle)),
) -> Option<SweepHit> {
	let inv_rot = pose_b.orientation.conjugate();
	let local_start = Pose::new(
		inv_rot * (start_pose_a.position - pose_b.position),
		inv_rot * start_pose_a.orientation,
	);
	let local_end = Pose::new(
		inv_rot * (start_pose_a.position + dir * max_distance - pose_b.position),
		inv_rot * start_pose_a.orientation,
	);
	let local_aabb = shape_a.compute_local_aabb();
	let qaabb = local_aabb
		.transform_by_pose(&local_start)
		.merged(&local_aabb.transform_by_pose(&local_end))
		.expanded(Vec3::splat(0.1));

	let mut best: Option<SweepHit> = None;
	let mut cb = |tri: &Triangle| {
		let tri_shape = Shape::Triangle(*tri);
		let limit = best.map_or(max_distance, |b| b.distance);
		if let Some(hit) = NarrowPhase::sweep_shape(shape_a, start_pose_a, dir, limit, &tri_shape, pose_b)
			&& best.is_none_or(|b| hit.distance < b.distance)
		{
			best = Some(SweepHit {
				fraction: (hit.distance / max_distance).clamp(0.0, 1.0),
				..hit
			});
		}
	};
	query_fn(&qaabb, &mut cb);
	best
}
