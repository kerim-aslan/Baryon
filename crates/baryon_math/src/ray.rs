// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::{Aabb, Vec3, try_normalize_vec3};

/// Normalized ray with finite positive range for spatial queries.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Ray {
	/// Ray origin in world space.
	pub origin: Vec3,
	/// Unit ray direction.
	pub direction: Vec3,
	/// Maximum query distance along `direction`.
	pub max_distance: f32,
}

impl Ray {
	/// Creates a normalized ray, returning `None` if `origin` is non-finite, `direction` is zero/non-finite,
	/// or `max_distance <= 0`.
	#[inline]
	#[must_use]
	pub fn try_new(origin: Vec3, direction: Vec3, max_distance: f32) -> Option<Self> {
		if !origin.is_finite() || !max_distance.is_finite() || max_distance <= 0.0 {
			return None;
		}
		let direction = try_normalize_vec3(direction)?;
		Some(Self {
			origin,
			direction,
			max_distance,
		})
	}

	/// Evaluates the point at distance `t` along the ray (`origin + direction * t`).
	#[inline]
	#[must_use]
	pub fn point_at(&self, t: f32) -> Vec3 {
		self.origin + self.direction * t
	}

	/// Computes an `Aabb` enclosing the ray segment from `origin` to `origin + direction * max_distance`.
	#[inline]
	#[must_use]
	pub fn compute_aabb(&self) -> Aabb {
		let end = self.point_at(self.max_distance);
		Aabb::new(self.origin.min(end), self.origin.max(end))
	}
}
