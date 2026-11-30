// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::PhysicsWorld;
use baryon_collision::{ContactManifold, NarrowPhase, RaycastHit, Shape, SweepHit};
use baryon_core::BodyHandle;
use baryon_math::{Pose, Quat, Ray, Vec3, try_normalize_vec3};

impl PhysicsWorld {
	/// Casts a ray through the world and returns the closest hit matching `layer_mask`.
	#[must_use]
	pub fn raycast(&self, origin: Vec3, direction: Vec3, max_dist: f32, layer_mask: u32) -> Option<RaycastHit> {
		if layer_mask == 0 {
			return None;
		}
		let ray = Ray::try_new(origin, direction, max_dist)?;
		let mut best: Option<RaycastHit> = None;
		self.bvh.query_ray_pruned(&ray, |handle, cur_t_max| {
			let Some(d) = self.storage.dense_index(handle) else {
				return cur_t_max;
			};
			let col = &self.storage.colliders[d];
			if (col.filter.layer & layer_mask) == 0 {
				return cur_t_max;
			}
			let cur_ray = Ray {
				origin: ray.origin,
				direction: ray.direction,
				max_distance: cur_t_max,
			};
			if let Some(mut hit) = NarrowPhase::raycast(&col.shape, &self.storage.poses[d], &cur_ray)
				&& best.is_none_or(|b| hit.distance < b.distance)
			{
				let next_t = hit.distance;
				hit.body = Some(handle);
				best = Some(hit);
				return next_t;
			}
			cur_t_max
		});
		best
	}

	/// Casts a ray and returns all hits up to `max_dist` sorted deterministically by distance.
	#[must_use]
	pub fn raycast_all(&self, origin: Vec3, direction: Vec3, max_dist: f32, layer_mask: u32) -> Vec<RaycastHit> {
		let mut hits = Vec::new();
		if layer_mask == 0 {
			return hits;
		}
		let Some(ray) = Ray::try_new(origin, direction, max_dist) else {
			return hits;
		};
		self.bvh.query_ray(&ray, |handle| {
			let Some(d) = self.storage.dense_index(handle) else {
				return;
			};
			let col = &self.storage.colliders[d];
			if (col.filter.layer & layer_mask) == 0 {
				return;
			}
			if let Some(mut hit) = NarrowPhase::raycast(&col.shape, &self.storage.poses[d], &ray)
				&& hit.distance <= max_dist
			{
				hit.body = Some(handle);
				hits.push(hit);
			}
		});
		hits.sort_by(|a, b| {
			if (a.distance - b.distance).abs() < 1e-6 {
				a.body.cmp(&b.body)
			} else {
				a.distance.total_cmp(&b.distance)
			}
		});
		hits
	}

	/// Returns sorted handles of all bodies overlapping `shape` placed at `pose`.
	#[must_use]
	pub fn overlap_shape(&self, shape: &Shape, pose: &Pose, layer_mask: u32) -> Vec<BodyHandle> {
		let mut out = Vec::new();
		if layer_mask == 0 {
			return out;
		}
		let query_aabb = shape.compute_local_aabb().transform_by_pose(pose);
		self.bvh.query_aabb(&query_aabb, |handle| {
			let Some(d) = self.storage.dense_index(handle) else {
				return;
			};
			let col = &self.storage.colliders[d];
			if (col.filter.layer & layer_mask) == 0 {
				return;
			}
			if NarrowPhase::test_overlap(shape, pose, &col.shape, &self.storage.poses[d]) {
				out.push(handle);
			}
		});
		out.sort_unstable();
		out
	}

	/// Returns sorted handles of all bodies overlapping a sphere.
	#[must_use]
	pub fn overlap_sphere(&self, center: Vec3, radius: f32, layer_mask: u32) -> Vec<BodyHandle> {
		if !radius.is_finite() || radius <= 0.0 {
			return Vec::new();
		}
		self.overlap_shape(&Shape::Sphere { radius }, &Pose::from_position(center), layer_mask)
	}

	/// Returns sorted handles of all bodies overlapping an oriented box.
	#[must_use]
	pub fn overlap_box(&self, center: Vec3, half_extents: Vec3, orientation: Quat, layer_mask: u32) -> Vec<BodyHandle> {
		if !half_extents.is_finite() || (half_extents.x <= 0.0 && half_extents.y <= 0.0 && half_extents.z <= 0.0) {
			return Vec::new();
		}
		self.overlap_shape(
			&Shape::Box { half_extents },
			&Pose::new(center, orientation),
			layer_mask,
		)
	}

	/// Sweeps `shape` linearly from `start_pose` along `direction` up to `max_distance`.
	#[must_use]
	pub fn sweep_shape(
		&self,
		shape: &Shape,
		start_pose: &Pose,
		direction: Vec3,
		max_distance: f32,
		layer_mask: u32,
	) -> Option<SweepHit> {
		if !max_distance.is_finite() || max_distance <= 0.0 || layer_mask == 0 {
			return None;
		}
		let dir = try_normalize_vec3(direction)?;
		let local_aabb = shape.compute_local_aabb();
		let start_aabb = local_aabb.transform_by_pose(start_pose);
		let end_pose = Pose::new(start_pose.position + dir * max_distance, start_pose.orientation);
		let end_aabb = local_aabb.transform_by_pose(&end_pose);
		let swept_aabb = start_aabb.merged(&end_aabb).expanded(Vec3::splat(0.05));

		let mut closest_dist = max_distance;
		let mut best: Option<SweepHit> = None;

		self.bvh.query_aabb(&swept_aabb, |handle| {
			let Some(d) = self.storage.dense_index(handle) else {
				return;
			};
			let col = &self.storage.colliders[d];
			if (col.filter.layer & layer_mask) == 0 {
				return;
			}
			if let Some(mut hit) =
				NarrowPhase::sweep_shape(shape, start_pose, dir, closest_dist, &col.shape, &self.storage.poses[d])
				&& hit.distance < closest_dist
			{
				closest_dist = hit.distance;
				hit.body = Some(handle);
				hit.fraction = (hit.distance / max_distance).clamp(0.0, 1.0);
				best = Some(hit);
			}
		});
		best
	}

	/// Sweeps a sphere from `center` along `direction`.
	#[must_use]
	pub fn sweep_sphere(
		&self,
		center: Vec3,
		radius: f32,
		direction: Vec3,
		max_distance: f32,
		layer_mask: u32,
	) -> Option<SweepHit> {
		if !radius.is_finite() || radius <= 0.0 {
			return None;
		}
		self.sweep_shape(
			&Shape::Sphere { radius },
			&Pose::from_position(center),
			direction,
			max_distance,
			layer_mask,
		)
	}

	/// Sweeps an oriented box from `center` along `direction`.
	#[must_use]
	pub fn sweep_box(
		&self,
		center: Vec3,
		half_extents: Vec3,
		orientation: Quat,
		direction: Vec3,
		max_distance: f32,
		layer_mask: u32,
	) -> Option<SweepHit> {
		if !half_extents.is_finite() || (half_extents.x <= 0.0 && half_extents.y <= 0.0 && half_extents.z <= 0.0) {
			return None;
		}
		self.sweep_shape(
			&Shape::Box { half_extents },
			&Pose::new(center, orientation),
			direction,
			max_distance,
			layer_mask,
		)
	}

	/// Sweeps an oriented capsule from `center` along `direction`.
	#[must_use]
	#[allow(clippy::too_many_arguments)]
	pub fn sweep_capsule(
		&self,
		center: Vec3,
		radius: f32,
		height: f32,
		orientation: Quat,
		direction: Vec3,
		max_distance: f32,
		layer_mask: u32,
	) -> Option<SweepHit> {
		if !radius.is_finite() || !height.is_finite() || radius <= 0.0 || height < 0.0 {
			return None;
		}
		self.sweep_shape(
			&Shape::Capsule { radius, height },
			&Pose::new(center, orientation),
			direction,
			max_distance,
			layer_mask,
		)
	}

	/// Returns references to all active contact manifolds involving `handle`.
	#[must_use]
	pub fn contacts_for_body(&self, handle: BodyHandle) -> Vec<&ContactManifold> {
		self.manifolds
			.as_slice()
			.iter()
			.filter(|m| m.body_a == handle || m.body_b == handle)
			.collect()
	}
}
