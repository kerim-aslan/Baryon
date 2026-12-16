// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::PhysicsWorld;
use baryon_collision::{
	ClosestPointHit, ContactManifold, DepenetrationHit, DepenetrationResult, DynamicBvh, NarrowPhase, PreparedRay,
	RaycastHit, Shape, SweepHit,
};
use baryon_core::{BodyHandle, BodyType};
use baryon_math::{Pose, Quat, Ray, Vec3, try_normalize_vec3};
use std::sync::atomic::Ordering;

/// Spatial query filter controlling layer mask, body exclusion, trigger visibility, and body types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QueryFilter {
	/// Bitmask matched against each body's collision `layer` (`(layer & layer_mask) != 0`).
	pub layer_mask: u32,
	/// Optional body handle ignored by the query (e.g., vehicle chassis or character body).
	pub exclude_body: Option<BodyHandle>,
	/// Whether trigger/sensor colliders are considered by the query.
	pub include_triggers: bool,
	/// Whether [`BodyType::Static`] bodies are considered by the query.
	pub include_static: bool,
	/// Whether [`BodyType::Dynamic`] bodies are considered by the query.
	pub include_dynamic: bool,
	/// Whether [`BodyType::Kinematic`] bodies are considered by the query.
	pub include_kinematic: bool,
}

impl QueryFilter {
	/// Matches all layers, all body types, and triggers, with no excluded body.
	pub const ALL: Self = Self {
		layer_mask: u32::MAX,
		exclude_body: None,
		include_triggers: true,
		include_static: true,
		include_dynamic: true,
		include_kinematic: true,
	};

	/// Creates a filter matching only `layer_mask`, including all body types and triggers.
	#[inline]
	#[must_use]
	pub const fn from_layer_mask(layer_mask: u32) -> Self {
		Self {
			layer_mask,
			..Self::ALL
		}
	}

	/// Creates a filter matching all layers and body types while ignoring triggers.
	#[inline]
	#[must_use]
	pub const fn solid_only() -> Self {
		Self {
			include_triggers: false,
			..Self::ALL
		}
	}

	/// Creates a filter matching all layers, body types, and triggers while excluding `body`.
	#[inline]
	#[must_use]
	pub const fn exclude(body: BodyHandle) -> Self {
		Self {
			exclude_body: Some(body),
			..Self::ALL
		}
	}

	/// Replaces `layer_mask` on this filter.
	#[inline]
	#[must_use]
	pub const fn with_layer_mask(mut self, layer_mask: u32) -> Self {
		self.layer_mask = layer_mask;
		self
	}

	/// Sets `exclude_body` on this filter.
	#[inline]
	#[must_use]
	pub const fn with_exclude_body(mut self, body: BodyHandle) -> Self {
		self.exclude_body = Some(body);
		self
	}

	/// Controls whether trigger colliders match this filter.
	#[inline]
	#[must_use]
	pub const fn with_triggers(mut self, include: bool) -> Self {
		self.include_triggers = include;
		self
	}

	/// Controls whether static bodies match this filter.
	#[inline]
	#[must_use]
	pub const fn with_static(mut self, include: bool) -> Self {
		self.include_static = include;
		self
	}

	/// Controls whether dynamic bodies match this filter.
	#[inline]
	#[must_use]
	pub const fn with_dynamic(mut self, include: bool) -> Self {
		self.include_dynamic = include;
		self
	}

	/// Controls whether kinematic bodies match this filter.
	#[inline]
	#[must_use]
	pub const fn with_kinematic(mut self, include: bool) -> Self {
		self.include_kinematic = include;
		self
	}

	/// Returns `true` if a body with the given attributes satisfies this filter.
	#[inline]
	#[must_use]
	pub fn matches_body(self, handle: BodyHandle, body_type: BodyType, layer: u32, is_trigger: bool) -> bool {
		if self.exclude_body == Some(handle) {
			return false;
		}
		if (layer & self.layer_mask) == 0 {
			return false;
		}
		if !self.include_triggers && is_trigger {
			return false;
		}
		match body_type {
			BodyType::Static => self.include_static,
			BodyType::Dynamic => self.include_dynamic,
			BodyType::Kinematic => self.include_kinematic,
		}
	}
}

impl Default for QueryFilter {
	#[inline]
	fn default() -> Self {
		Self::ALL
	}
}

impl PhysicsWorld {
	/// Casts a ray through the world and returns the closest hit matching `layer_mask`.
	#[must_use]
	pub fn raycast(&self, origin: Vec3, direction: Vec3, max_dist: f32, layer_mask: u32) -> Option<RaycastHit> {
		self.raycast_filtered(origin, direction, max_dist, QueryFilter::from_layer_mask(layer_mask))
	}

	/// Casts a ray through the world and returns the closest hit matching `filter`.
	#[must_use]
	pub fn raycast_filtered(
		&self,
		origin: Vec3,
		direction: Vec3,
		max_dist: f32,
		filter: QueryFilter,
	) -> Option<RaycastHit> {
		self.raycast_with_predicate(origin, direction, max_dist, filter, |_| true)
	}

	/// Casts a ray through the world and returns the closest hit matching `filter` and `predicate`.
	#[must_use]
	pub fn raycast_with_predicate(
		&self,
		origin: Vec3,
		direction: Vec3,
		max_dist: f32,
		filter: QueryFilter,
		mut predicate: impl FnMut(BodyHandle) -> bool,
	) -> Option<RaycastHit> {
		if filter.layer_mask == 0 {
			return None;
		}
		let ray = Ray::try_new(origin, direction, max_dist)?;
		let prepared = PreparedRay::new(ray);
		let dyn_guard = ((filter.include_dynamic || filter.include_kinematic)
			&& !self.dynamic_bvh_empty.load(Ordering::Acquire))
		.then(|| self.dynamic_bvh_for_query());
		let sleeping_bvh =
			(filter.include_dynamic && !self.sleeping_bvh_empty.load(Ordering::Acquire)).then_some(&self.sleeping_bvh);
		raycast_prepared_inner(
			&self.storage,
			&self.static_bvh,
			dyn_guard.as_deref(),
			sleeping_bvh,
			&prepared,
			filter,
			&mut predicate,
		)
	}

	/// Casts a batch of `(origin, direction, max_dist)` rays under a single dynamic-BVH read lock,
	/// writing each closest hit matching `filter` into `out` in input order.
	pub fn raycast_batch(&self, rays: &[(Vec3, Vec3, f32)], filter: QueryFilter, out: &mut Vec<Option<RaycastHit>>) {
		out.clear();
		out.reserve(rays.len());
		if filter.layer_mask == 0 {
			out.resize(rays.len(), None);
			return;
		}
		let dyn_guard = ((filter.include_dynamic || filter.include_kinematic)
			&& !self.dynamic_bvh_empty.load(Ordering::Acquire))
		.then(|| self.dynamic_bvh_for_query());
		let dynamic_bvh = dyn_guard.as_deref();
		let sleeping_bvh =
			(filter.include_dynamic && !self.sleeping_bvh_empty.load(Ordering::Acquire)).then_some(&self.sleeping_bvh);

		let (chunks, remainder) = rays.as_chunks::<4>();
		for chunk in chunks {
			if let (Some(r0), Some(r1), Some(r2), Some(r3)) = (
				Ray::try_new(chunk[0].0, chunk[0].1, chunk[0].2),
				Ray::try_new(chunk[1].0, chunk[1].1, chunk[1].2),
				Ray::try_new(chunk[2].0, chunk[2].1, chunk[2].2),
				Ray::try_new(chunk[3].0, chunk[3].1, chunk[3].2),
			) {
				let prepared = [
					PreparedRay::new(r0),
					PreparedRay::new(r1),
					PreparedRay::new(r2),
					PreparedRay::new(r3),
				];
				let hits = raycast_packet4_inner(
					&self.storage,
					&self.static_bvh,
					dynamic_bvh,
					sleeping_bvh,
					&prepared,
					filter,
				);
				out.extend_from_slice(&hits);
			} else {
				for &(origin, direction, max_dist) in chunk {
					let hit = Ray::try_new(origin, direction, max_dist).and_then(|ray| {
						let prepared = PreparedRay::new(ray);
						raycast_prepared_inner(
							&self.storage,
							&self.static_bvh,
							dynamic_bvh,
							sleeping_bvh,
							&prepared,
							filter,
							&mut |_| true,
						)
					});
					out.push(hit);
				}
			}
		}
		for &(origin, direction, max_dist) in remainder {
			let hit = Ray::try_new(origin, direction, max_dist).and_then(|ray| {
				let prepared = PreparedRay::new(ray);
				raycast_prepared_inner(
					&self.storage,
					&self.static_bvh,
					dynamic_bvh,
					sleeping_bvh,
					&prepared,
					filter,
					&mut |_| true,
				)
			});
			out.push(hit);
		}
	}

	/// Casts a ray and returns all hits up to `max_dist` sorted deterministically by distance.
	#[must_use]
	pub fn raycast_all(&self, origin: Vec3, direction: Vec3, max_dist: f32, layer_mask: u32) -> Vec<RaycastHit> {
		self.raycast_all_filtered(origin, direction, max_dist, QueryFilter::from_layer_mask(layer_mask))
	}

	/// Casts a ray and returns all hits matching `filter` up to `max_dist` sorted deterministically by distance.
	#[must_use]
	pub fn raycast_all_filtered(
		&self,
		origin: Vec3,
		direction: Vec3,
		max_dist: f32,
		filter: QueryFilter,
	) -> Vec<RaycastHit> {
		self.raycast_all_with_predicate(origin, direction, max_dist, filter, |_| true)
	}

	/// Casts a ray and returns all hits matching `filter` and `predicate` sorted deterministically by distance.
	#[must_use]
	pub fn raycast_all_with_predicate(
		&self,
		origin: Vec3,
		direction: Vec3,
		max_dist: f32,
		filter: QueryFilter,
		mut predicate: impl FnMut(BodyHandle) -> bool,
	) -> Vec<RaycastHit> {
		let mut hits = Vec::new();
		if filter.layer_mask == 0 {
			return hits;
		}
		let Some(ray) = Ray::try_new(origin, direction, max_dist) else {
			return hits;
		};
		let mut visit = |handle: BodyHandle| {
			let Some(d) = self.storage.dense_index(handle) else {
				return;
			};
			let col = &self.storage.colliders[d];
			let body_type = self.storage.states[d].body_type;
			if !filter.matches_body(handle, body_type, col.filter.layer, col.is_trigger) || !predicate(handle) {
				return;
			}
			if let Some(mut hit) = NarrowPhase::raycast(&col.shape, &self.storage.poses[d], &ray)
				&& hit.distance <= max_dist
			{
				hit.body = Some(handle);
				hits.push(hit);
			}
		};
		if filter.include_static && !self.static_bvh.is_empty() {
			self.static_bvh.query_ray(&ray, &mut visit);
		}
		if (filter.include_dynamic || filter.include_kinematic) && !self.dynamic_bvh_empty.load(Ordering::Acquire) {
			let dynamic_bvh = self.dynamic_bvh_for_query();
			dynamic_bvh.query_ray(&ray, &mut visit);
		}
		if filter.include_dynamic && !self.sleeping_bvh_empty.load(Ordering::Acquire) {
			self.sleeping_bvh.query_ray(&ray, &mut visit);
		}
		hits.sort_by(|a, b| a.distance.total_cmp(&b.distance).then_with(|| a.body.cmp(&b.body)));
		hits
	}

	/// Returns sorted handles of all bodies overlapping `shape` placed at `pose`.
	#[must_use]
	pub fn overlap_shape(&self, shape: &Shape, pose: &Pose, layer_mask: u32) -> Vec<BodyHandle> {
		self.overlap_shape_filtered(shape, pose, QueryFilter::from_layer_mask(layer_mask))
	}

	/// Returns sorted handles of all bodies matching `filter` that overlap `shape` placed at `pose`.
	#[must_use]
	pub fn overlap_shape_filtered(&self, shape: &Shape, pose: &Pose, filter: QueryFilter) -> Vec<BodyHandle> {
		self.overlap_shape_with_predicate(shape, pose, filter, |_| true)
	}

	/// Returns sorted handles of all bodies matching `filter` and `predicate` overlapping `shape` at `pose`.
	#[must_use]
	pub fn overlap_shape_with_predicate(
		&self,
		shape: &Shape,
		pose: &Pose,
		filter: QueryFilter,
		mut predicate: impl FnMut(BodyHandle) -> bool,
	) -> Vec<BodyHandle> {
		let mut out = Vec::new();
		if filter.layer_mask == 0 || !pose.is_finite() {
			return out;
		}
		let query_aabb = shape.compute_local_aabb().transform_by_pose(pose);
		let mut visit = |handle: BodyHandle| {
			let Some(d) = self.storage.dense_index(handle) else {
				return;
			};
			let col = &self.storage.colliders[d];
			let body_type = self.storage.states[d].body_type;
			if !filter.matches_body(handle, body_type, col.filter.layer, col.is_trigger) || !predicate(handle) {
				return;
			}
			if NarrowPhase::test_overlap(shape, pose, &col.shape, &self.storage.poses[d]) {
				out.push(handle);
			}
		};
		if filter.include_static && !self.static_bvh.is_empty() {
			self.static_bvh.query_aabb(&query_aabb, &mut visit);
		}
		if (filter.include_dynamic || filter.include_kinematic) && !self.dynamic_bvh_empty.load(Ordering::Acquire) {
			let dynamic_bvh = self.dynamic_bvh_for_query();
			dynamic_bvh.query_aabb(&query_aabb, &mut visit);
		}
		if filter.include_dynamic && !self.sleeping_bvh_empty.load(Ordering::Acquire) {
			self.sleeping_bvh.query_aabb(&query_aabb, &mut visit);
		}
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
		if !half_extents.is_finite() || (half_extents.x <= 0.0 || half_extents.y <= 0.0 || half_extents.z <= 0.0) {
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
		self.sweep_shape_filtered(
			shape,
			start_pose,
			direction,
			max_distance,
			QueryFilter::from_layer_mask(layer_mask),
		)
	}

	/// Sweeps `shape` linearly from `start_pose` along `direction`, returning the closest hit matching `filter`.
	#[must_use]
	pub fn sweep_shape_filtered(
		&self,
		shape: &Shape,
		start_pose: &Pose,
		direction: Vec3,
		max_distance: f32,
		filter: QueryFilter,
	) -> Option<SweepHit> {
		self.sweep_shape_with_predicate(shape, start_pose, direction, max_distance, filter, |_| true)
	}

	/// Sweeps `shape` linearly from `start_pose` along `direction`, returning the closest hit matching `filter` and `predicate`.
	#[must_use]
	pub fn sweep_shape_with_predicate(
		&self,
		shape: &Shape,
		start_pose: &Pose,
		direction: Vec3,
		max_distance: f32,
		filter: QueryFilter,
		mut predicate: impl FnMut(BodyHandle) -> bool,
	) -> Option<SweepHit> {
		if !max_distance.is_finite() || max_distance <= 0.0 || filter.layer_mask == 0 || !start_pose.is_finite() {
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

		if filter.include_static && !self.static_bvh.is_empty() {
			self.static_bvh.query_aabb(&swept_aabb, |handle| {
				eval_sweep_hit(
					&self.storage,
					shape,
					start_pose,
					dir,
					max_distance,
					filter,
					&mut predicate,
					handle,
					&mut closest_dist,
					&mut best,
				);
			});
		}
		if (filter.include_dynamic || filter.include_kinematic) && !self.dynamic_bvh_empty.load(Ordering::Acquire) {
			let dyn_swept = if best.is_some() {
				let dyn_end_pose = Pose::new(start_pose.position + dir * closest_dist, start_pose.orientation);
				let dyn_end_aabb = local_aabb.transform_by_pose(&dyn_end_pose);
				start_aabb.merged(&dyn_end_aabb).expanded(Vec3::splat(0.05))
			} else {
				swept_aabb
			};
			let dynamic_bvh = self.dynamic_bvh_for_query();
			dynamic_bvh.query_aabb(&dyn_swept, |handle| {
				eval_sweep_hit(
					&self.storage,
					shape,
					start_pose,
					dir,
					max_distance,
					filter,
					&mut predicate,
					handle,
					&mut closest_dist,
					&mut best,
				);
			});
		}
		if filter.include_dynamic && !self.sleeping_bvh_empty.load(Ordering::Acquire) {
			let sleep_swept = if best.is_some() {
				let slp_end_pose = Pose::new(start_pose.position + dir * closest_dist, start_pose.orientation);
				let slp_end_aabb = local_aabb.transform_by_pose(&slp_end_pose);
				start_aabb.merged(&slp_end_aabb).expanded(Vec3::splat(0.05))
			} else {
				swept_aabb
			};
			self.sleeping_bvh.query_aabb(&sleep_swept, |handle| {
				eval_sweep_hit(
					&self.storage,
					shape,
					start_pose,
					dir,
					max_distance,
					filter,
					&mut predicate,
					handle,
					&mut closest_dist,
					&mut best,
				);
			});
		}
		best
	}

	/// Sweeps `shape` linearly and returns all hits up to `max_distance`, sorted deterministically by distance.
	#[must_use]
	pub fn sweep_all(
		&self,
		shape: &Shape,
		start_pose: &Pose,
		direction: Vec3,
		max_distance: f32,
		layer_mask: u32,
	) -> Vec<SweepHit> {
		self.sweep_all_filtered(
			shape,
			start_pose,
			direction,
			max_distance,
			QueryFilter::from_layer_mask(layer_mask),
		)
	}

	/// Sweeps `shape` linearly and returns all hits matching `filter` up to `max_distance`, sorted deterministically.
	#[must_use]
	pub fn sweep_all_filtered(
		&self,
		shape: &Shape,
		start_pose: &Pose,
		direction: Vec3,
		max_distance: f32,
		filter: QueryFilter,
	) -> Vec<SweepHit> {
		self.sweep_all_with_predicate(shape, start_pose, direction, max_distance, filter, |_| true)
	}

	/// Sweeps `shape` linearly and returns all hits matching `filter` and `predicate`, sorted deterministically.
	#[must_use]
	pub fn sweep_all_with_predicate(
		&self,
		shape: &Shape,
		start_pose: &Pose,
		direction: Vec3,
		max_distance: f32,
		filter: QueryFilter,
		mut predicate: impl FnMut(BodyHandle) -> bool,
	) -> Vec<SweepHit> {
		let mut hits = Vec::new();
		if !max_distance.is_finite() || max_distance <= 0.0 || filter.layer_mask == 0 || !start_pose.is_finite() {
			return hits;
		}
		let Some(dir) = try_normalize_vec3(direction) else {
			return hits;
		};
		let local_aabb = shape.compute_local_aabb();
		let start_aabb = local_aabb.transform_by_pose(start_pose);
		let end_pose = Pose::new(start_pose.position + dir * max_distance, start_pose.orientation);
		let end_aabb = local_aabb.transform_by_pose(&end_pose);
		let swept_aabb = start_aabb.merged(&end_aabb).expanded(Vec3::splat(0.05));

		let mut visit = |handle: BodyHandle| {
			let Some(d) = self.storage.dense_index(handle) else {
				return;
			};
			let col = &self.storage.colliders[d];
			let body_type = self.storage.states[d].body_type;
			if !filter.matches_body(handle, body_type, col.filter.layer, col.is_trigger) || !predicate(handle) {
				return;
			}
			if let Some(mut hit) =
				NarrowPhase::sweep_shape(shape, start_pose, dir, max_distance, &col.shape, &self.storage.poses[d])
			{
				hit.body = Some(handle);
				hit.fraction = (hit.distance / max_distance).clamp(0.0, 1.0);
				hits.push(hit);
			}
		};
		if filter.include_static && !self.static_bvh.is_empty() {
			self.static_bvh.query_aabb(&swept_aabb, &mut visit);
		}
		if (filter.include_dynamic || filter.include_kinematic) && !self.dynamic_bvh_empty.load(Ordering::Acquire) {
			let dynamic_bvh = self.dynamic_bvh_for_query();
			dynamic_bvh.query_aabb(&swept_aabb, &mut visit);
		}
		if filter.include_dynamic && !self.sleeping_bvh_empty.load(Ordering::Acquire) {
			self.sleeping_bvh.query_aabb(&swept_aabb, &mut visit);
		}

		hits.sort_by(|a, b| a.distance.total_cmp(&b.distance).then_with(|| a.body.cmp(&b.body)));
		hits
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
		if !half_extents.is_finite() || (half_extents.x <= 0.0 || half_extents.y <= 0.0 || half_extents.z <= 0.0) {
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

	/// Computes an iterative minimum translation vector (MTD) to push `shape` at `pose`
	/// out of all overlapping bodies matching `filter`.
	#[must_use]
	pub fn depenetrate_shape(
		&self,
		shape: &Shape,
		pose: &Pose,
		filter: QueryFilter,
		max_iterations: usize,
	) -> DepenetrationResult {
		self.depenetrate_shape_with_predicate(shape, pose, filter, max_iterations, |_| true)
	}

	/// Computes an iterative minimum translation vector (MTD) to push `shape` at `pose`
	/// out of all overlapping bodies matching `filter` and `predicate`.
	#[must_use]
	pub fn depenetrate_shape_with_predicate(
		&self,
		shape: &Shape,
		pose: &Pose,
		filter: QueryFilter,
		max_iterations: usize,
		mut predicate: impl FnMut(BodyHandle) -> bool,
	) -> DepenetrationResult {
		if filter.layer_mask == 0 {
			return DepenetrationResult {
				translation: Vec3::ZERO,
				hits: Vec::new(),
				resolved: true,
			};
		}
		if !pose.is_finite() {
			return DepenetrationResult::default();
		}

		let iters = max_iterations.clamp(1, 32);
		let local_aabb = shape.compute_local_aabb();
		let mut cur_pose = *pose;
		let mut total_translation = Vec3::ZERO;
		let mut collected_hits: Vec<DepenetrationHit> = Vec::new();
		let mut resolved = false;
		let mut candidates: Vec<BodyHandle> = Vec::new();
		let mut iter_hits: Vec<DepenetrationHit> = Vec::new();
		let dyn_bvh_guard = ((filter.include_dynamic || filter.include_kinematic)
			&& !self.dynamic_bvh_empty.load(Ordering::Acquire))
		.then(|| self.dynamic_bvh_for_query());
		let query_static = filter.include_static && !self.static_bvh.is_empty();
		let query_sleeping = filter.include_dynamic && !self.sleeping_bvh_empty.load(Ordering::Acquire);

		for _ in 0..iters {
			let query_aabb = local_aabb.transform_by_pose(&cur_pose).expanded(Vec3::splat(0.01));
			candidates.clear();
			if query_static {
				self.static_bvh.query_aabb(&query_aabb, |handle| candidates.push(handle));
			}
			if let Some(dynamic_bvh) = dyn_bvh_guard.as_deref() {
				dynamic_bvh.query_aabb(&query_aabb, |handle| candidates.push(handle));
			}
			if query_sleeping {
				self.sleeping_bvh.query_aabb(&query_aabb, |handle| candidates.push(handle));
			}
			candidates.sort_unstable();
			candidates.dedup();

			iter_hits.clear();
			for &handle in &candidates {
				let Some(d) = self.storage.dense_index(handle) else {
					continue;
				};
				let col = &self.storage.colliders[d];
				let body_type = self.storage.states[d].body_type;
				if !filter.matches_body(handle, body_type, col.filter.layer, col.is_trigger) || !predicate(handle) {
					continue;
				}
				if let Some(mut hit) =
					NarrowPhase::compute_penetration(shape, &cur_pose, &col.shape, &self.storage.poses[d])
					&& hit.depth > 1e-5
				{
					hit.body = Some(handle);
					iter_hits.push(hit);
					if let Some(existing) = collected_hits.iter_mut().find(|h| h.body == Some(handle)) {
						if hit.depth > existing.depth {
							*existing = hit;
						}
					} else {
						collected_hits.push(hit);
					}
				}
			}

			if iter_hits.is_empty() {
				resolved = true;
				break;
			}

			iter_hits.sort_by(|a, b| b.depth.total_cmp(&a.depth).then_with(|| a.body.cmp(&b.body)));
			let mut step = Vec3::ZERO;
			for hit in &iter_hits {
				let rem = hit.depth - step.dot(hit.normal);
				if rem > 0.0 {
					step += hit.normal * rem;
				}
			}
			cur_pose.position += step;
			total_translation += step;
			if step.length_squared() <= 1e-10 {
				resolved = true;
				break;
			}
		}

		if !resolved {
			let query_aabb = local_aabb.transform_by_pose(&cur_pose).expanded(Vec3::splat(0.01));
			candidates.clear();
			if query_static {
				self.static_bvh.query_aabb(&query_aabb, |handle| candidates.push(handle));
			}
			if let Some(dynamic_bvh) = dyn_bvh_guard.as_deref() {
				dynamic_bvh.query_aabb(&query_aabb, |handle| candidates.push(handle));
			}
			if query_sleeping {
				self.sleeping_bvh.query_aabb(&query_aabb, |handle| candidates.push(handle));
			}
			candidates.sort_unstable();
			candidates.dedup();

			let mut any_remaining = false;
			for &handle in &candidates {
				let Some(d) = self.storage.dense_index(handle) else {
					continue;
				};
				let col = &self.storage.colliders[d];
				let body_type = self.storage.states[d].body_type;
				if !filter.matches_body(handle, body_type, col.filter.layer, col.is_trigger) || !predicate(handle) {
					continue;
				}
				if let Some(hit) =
					NarrowPhase::compute_penetration(shape, &cur_pose, &col.shape, &self.storage.poses[d])
					&& hit.depth > 1e-4
				{
					any_remaining = true;
					break;
				}
			}
			resolved = !any_remaining;
		}

		collected_hits.sort_by(|a, b| b.depth.total_cmp(&a.depth).then_with(|| a.body.cmp(&b.body)));
		DepenetrationResult {
			translation: total_translation,
			hits: collected_hits,
			resolved,
		}
	}

	/// Finds the closest surface point among all bodies matching `filter` within `max_distance`.
	#[must_use]
	pub fn closest_point(&self, point: Vec3, max_distance: f32, filter: QueryFilter) -> Option<ClosestPointHit> {
		self.closest_point_with_predicate(point, max_distance, filter, |_| true)
	}

	/// Finds the closest surface point among all bodies matching `filter` and `predicate` within `max_distance`.
	#[must_use]
	pub fn closest_point_with_predicate(
		&self,
		point: Vec3,
		max_distance: f32,
		filter: QueryFilter,
		mut predicate: impl FnMut(BodyHandle) -> bool,
	) -> Option<ClosestPointHit> {
		if !point.is_finite() || max_distance.is_nan() || max_distance < 0.0 || filter.layer_mask == 0 {
			return None;
		}
		let max_dist_sq = if max_distance.is_infinite() {
			f32::INFINITY
		} else {
			max_distance * max_distance
		};
		let mut best: Option<ClosestPointHit> = None;

		if filter.include_static && !self.static_bvh.is_empty() {
			self.static_bvh.query_point_pruned(point, max_dist_sq, |handle, cur_max_d2| {
				eval_closest_point_hit(
					&self.storage,
					point,
					filter,
					&mut predicate,
					handle,
					cur_max_d2,
					&mut best,
				)
			});
		}
		if (filter.include_dynamic || filter.include_kinematic) && !self.dynamic_bvh_empty.load(Ordering::Acquire) {
			let dyn_limit_sq = best.map_or(max_dist_sq, |b| {
				let bd2 = b.distance * b.distance;
				if bd2.is_finite() {
					(bd2 + 1e-11).min(max_dist_sq)
				} else {
					max_dist_sq
				}
			});
			let dynamic_bvh = self.dynamic_bvh_for_query();
			dynamic_bvh.query_point_pruned(point, dyn_limit_sq, |handle, cur_max_d2| {
				eval_closest_point_hit(
					&self.storage,
					point,
					filter,
					&mut predicate,
					handle,
					cur_max_d2,
					&mut best,
				)
			});
		}
		if filter.include_dynamic && !self.sleeping_bvh_empty.load(Ordering::Acquire) {
			let sleep_limit_sq = best.map_or(max_dist_sq, |b| {
				let bd2 = b.distance * b.distance;
				if bd2.is_finite() {
					(bd2 + 1e-11).min(max_dist_sq)
				} else {
					max_dist_sq
				}
			});
			self.sleeping_bvh
				.query_point_pruned(point, sleep_limit_sq, |handle, cur_max_d2| {
					eval_closest_point_hit(
						&self.storage,
						point,
						filter,
						&mut predicate,
						handle,
						cur_max_d2,
						&mut best,
					)
				});
		}
		best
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

#[inline]
fn raycast_prepared_inner(
	storage: &crate::storage::BodyStorage,
	static_bvh: &DynamicBvh<BodyHandle>,
	dynamic_bvh: Option<&DynamicBvh<BodyHandle>>,
	sleeping_bvh: Option<&DynamicBvh<BodyHandle>>,
	prepared: &PreparedRay,
	filter: QueryFilter,
	predicate: &mut impl FnMut(BodyHandle) -> bool,
) -> Option<RaycastHit> {
	let mut best: Option<RaycastHit> = None;
	let mut entries: [Option<(&DynamicBvh<BodyHandle>, f32)>; 3] = [None, None, None];
	let mut count = 0usize;

	if filter.include_static
		&& let Some(st_t) = static_bvh.root_aabb().and_then(|aabb| prepared.test_aabb(&aabb))
	{
		entries[count] = Some((static_bvh, st_t));
		count += 1;
	}
	if let Some(dyn_bvh) = dynamic_bvh
		&& let Some(dy_t) = dyn_bvh.root_aabb().and_then(|aabb| prepared.test_aabb(&aabb))
	{
		entries[count] = Some((dyn_bvh, dy_t));
		count += 1;
	}
	if let Some(slp_bvh) = sleeping_bvh
		&& let Some(sl_t) = slp_bvh.root_aabb().and_then(|aabb| prepared.test_aabb(&aabb))
	{
		entries[count] = Some((slp_bvh, sl_t));
		count += 1;
	}

	let active = &mut entries[..count];
	active.sort_by(|a, b| match (a, b) {
		(Some((_, ta)), Some((_, tb))) => ta.total_cmp(tb),
		_ => std::cmp::Ordering::Equal,
	});

	for entry in active {
		let Some((bvh, root_t)) = *entry else {
			continue;
		};
		let cur_max = best.map_or(prepared.ray.max_distance, |b| b.distance);
		if root_t <= cur_max {
			let sub_prepared = prepared.with_max_distance(cur_max);
			bvh.query_prepared_ray_pruned_with_root_t(&sub_prepared, root_t, |handle, cur_t_max| {
				eval_raycast_hit(storage, &prepared.ray, filter, predicate, handle, cur_t_max, &mut best)
			});
		}
	}
	best
}

#[inline]
fn raycast_packet4_inner(
	storage: &crate::storage::BodyStorage,
	static_bvh: &DynamicBvh<BodyHandle>,
	dynamic_bvh: Option<&DynamicBvh<BodyHandle>>,
	sleeping_bvh: Option<&DynamicBvh<BodyHandle>>,
	prepared: &[PreparedRay; 4],
	filter: QueryFilter,
) -> [Option<RaycastHit>; 4] {
	let mut best: [Option<RaycastHit>; 4] = [None, None, None, None];
	let mut candidate_bvhs: [Option<&DynamicBvh<BodyHandle>>; 3] = [None, None, None];
	let mut cand_count = 0usize;

	if filter.include_static {
		candidate_bvhs[cand_count] = Some(static_bvh);
		cand_count += 1;
	}
	if let Some(dyn_bvh) = dynamic_bvh {
		candidate_bvhs[cand_count] = Some(dyn_bvh);
		cand_count += 1;
	}
	if let Some(slp_bvh) = sleeping_bvh {
		candidate_bvhs[cand_count] = Some(slp_bvh);
		cand_count += 1;
	}

	#[derive(Clone, Copy)]
	struct PacketBvhEntry<'a> {
		bvh: &'a DynamicBvh<BodyHandle>,
		min_t: f32,
		root_t: [f32; 4],
	}

	let mut entries: [Option<PacketBvhEntry<'_>>; 3] = [None, None, None];
	let mut count = 0usize;
	for bvh in candidate_bvhs[..cand_count].iter().flatten() {
		let Some(aabb) = bvh.root_aabb() else {
			continue;
		};
		let mut root_t = [f32::INFINITY; 4];
		let mut min_t = f32::INFINITY;
		for lane in 0..4 {
			if let Some(t) = prepared[lane].test_aabb(&aabb) {
				root_t[lane] = t;
				if t < min_t {
					min_t = t;
				}
			}
		}
		if min_t.is_finite() {
			entries[count] = Some(PacketBvhEntry { bvh, min_t, root_t });
			count += 1;
		}
	}

	let active = &mut entries[..count];
	active.sort_by(|a, b| match (a, b) {
		(Some(ea), Some(eb)) => ea.min_t.total_cmp(&eb.min_t),
		_ => std::cmp::Ordering::Equal,
	});

	for entry in active {
		let Some(PacketBvhEntry { bvh, root_t, .. }) = *entry else {
			continue;
		};
		let mut any_active = false;
		let mut sub_prepared = *prepared;
		for lane in 0..4 {
			let cur_max = best[lane].map_or(prepared[lane].ray.max_distance, |b| b.distance);
			if root_t[lane] <= cur_max {
				any_active = true;
			}
			sub_prepared[lane] = prepared[lane].with_max_distance(cur_max);
		}
		if any_active {
			bvh.query_ray_packet4(&sub_prepared, |lane, handle, cur_t_max| {
				eval_raycast_hit(
					storage,
					&prepared[lane].ray,
					filter,
					&mut |_| true,
					handle,
					cur_t_max,
					&mut best[lane],
				)
			});
		}
	}
	best
}

#[inline]
fn eval_raycast_hit(
	storage: &crate::storage::BodyStorage,
	ray: &Ray,
	filter: QueryFilter,
	predicate: &mut impl FnMut(BodyHandle) -> bool,
	handle: BodyHandle,
	cur_t_max: f32,
	best: &mut Option<RaycastHit>,
) -> f32 {
	let Some(d) = storage.dense_index(handle) else {
		return cur_t_max;
	};
	let col = &storage.colliders[d];
	let body_type = storage.states[d].body_type;
	if !filter.matches_body(handle, body_type, col.filter.layer, col.is_trigger) || !predicate(handle) {
		return cur_t_max;
	}
	let cur_ray = Ray {
		origin: ray.origin,
		direction: ray.direction,
		max_distance: cur_t_max,
	};
	if let Some(mut hit) = NarrowPhase::raycast(&col.shape, &storage.poses[d], &cur_ray)
		&& best
			.is_none_or(|b| hit.distance < b.distance || (hit.distance == b.distance && Some(handle) < b.body))
	{
		let next_t = hit.distance;
		hit.body = Some(handle);
		*best = Some(hit);
		return next_t;
	}
	cur_t_max
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_sweep_hit(
	storage: &crate::storage::BodyStorage,
	shape: &Shape,
	start_pose: &Pose,
	dir: Vec3,
	max_distance: f32,
	filter: QueryFilter,
	predicate: &mut impl FnMut(BodyHandle) -> bool,
	handle: BodyHandle,
	closest_dist: &mut f32,
	best: &mut Option<SweepHit>,
) {
	let Some(d) = storage.dense_index(handle) else {
		return;
	};
	let col = &storage.colliders[d];
	let body_type = storage.states[d].body_type;
	if !filter.matches_body(handle, body_type, col.filter.layer, col.is_trigger) || !predicate(handle) {
		return;
	}
	if let Some(mut hit) =
		NarrowPhase::sweep_shape(shape, start_pose, dir, *closest_dist, &col.shape, &storage.poses[d])
		&& best
			.is_none_or(|b| hit.distance < b.distance || (hit.distance == b.distance && Some(handle) < b.body))
	{
		*closest_dist = hit.distance;
		hit.body = Some(handle);
		hit.fraction = (hit.distance / max_distance).clamp(0.0, 1.0);
		*best = Some(hit);
	}
}

#[inline]
fn eval_closest_point_hit(
	storage: &crate::storage::BodyStorage,
	point: Vec3,
	filter: QueryFilter,
	predicate: &mut impl FnMut(BodyHandle) -> bool,
	handle: BodyHandle,
	cur_max_d2: f32,
	best: &mut Option<ClosestPointHit>,
) -> f32 {
	let Some(d) = storage.dense_index(handle) else {
		return cur_max_d2;
	};
	let col = &storage.colliders[d];
	let body_type = storage.states[d].body_type;
	if !filter.matches_body(handle, body_type, col.filter.layer, col.is_trigger) || !predicate(handle) {
		return cur_max_d2;
	}
	if let Some(mut hit) =
		NarrowPhase::closest_point_within(&col.shape, &storage.poses[d], point, cur_max_d2)
	{
		let d2 = hit.distance * hit.distance;
		let is_better = match *best {
			None => true,
			Some(b) => {
				let bd2 = b.distance * b.distance;
				d2 + 1e-12 < bd2 || ((d2 - bd2).abs() <= 1e-12 && Some(handle) < b.body)
			}
		};
		if is_better {
			hit.body = Some(handle);
			*best = Some(hit);
			let next_limit = if d2.is_finite() { d2 + 1e-11 } else { cur_max_d2 };
			if next_limit < cur_max_d2 {
				return next_limit;
			}
		}
	}
	cur_max_d2
}
