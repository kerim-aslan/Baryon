// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::{Vec3, try_normalize_vec3};

/// Plane in 3D space defined by `normal · x + distance = 0`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Plane {
	/// Unit plane normal.
	pub normal: Vec3,
	/// Signed offset `-normal · point_on_plane`.
	pub distance: f32,
}

impl Plane {
	/// Constructs a plane from a point on the plane and a non-zero normal vector.
	#[inline]
	#[must_use]
	pub fn try_from_point_normal(point: Vec3, normal: Vec3) -> Option<Self> {
		if !point.is_finite() {
			return None;
		}
		let unit = try_normalize_vec3(normal)?;
		let distance = -unit.dot(point);
		distance.is_finite().then_some(Self { normal: unit, distance })
	}

	/// Constructs a plane from three counter-clockwise points `(a, b, c)`.
	#[inline]
	#[must_use]
	pub fn try_from_points(a: Vec3, b: Vec3, c: Vec3) -> Option<Self> {
		let normal = (b - a).cross(c - a);
		Self::try_from_point_normal(a, normal)
	}

	/// Signed distance from `point` to the plane (`> 0` on the normal side).
	#[inline]
	#[must_use]
	pub fn signed_distance(&self, point: Vec3) -> f32 {
		self.normal.dot(point) + self.distance
	}

	/// Projects `point` orthogonally onto the plane.
	#[inline]
	#[must_use]
	pub fn project_point(&self, point: Vec3) -> Vec3 {
		point - self.normal * self.signed_distance(point)
	}
}
