// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::{Pose, Ray, Vec3};

/// Axis-aligned bounding box in 3D space.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Aabb {
	/// Minimum corner coordinates.
	pub min: Vec3,
	/// Maximum corner coordinates.
	pub max: Vec3,
}

impl Aabb {
	/// Inverted empty sentinel AABB ready for incremental merging.
	pub const EMPTY: Self = Self {
		min: Vec3::splat(1e10),
		max: Vec3::splat(-1e10),
	};

	/// Zero-sized AABB at the origin.
	pub const ZERO: Self = Self {
		min: Vec3::ZERO,
		max: Vec3::ZERO,
	};

	/// Creates a new `Aabb` from `min` and `max` corners.
	#[inline]
	#[must_use]
	pub const fn new(min: Vec3, max: Vec3) -> Self {
		Self { min, max }
	}

	/// Creates an `Aabb` centered at `center` with `half_extents`.
	#[inline]
	#[must_use]
	pub fn from_center_half_extents(center: Vec3, half_extents: Vec3) -> Self {
		Self {
			min: center - half_extents,
			max: center + half_extents,
		}
	}

	/// Computes the bounding box enclosing `points` (or `ZERO` if empty).
	#[inline]
	#[must_use]
	pub fn from_points(points: &[Vec3]) -> Self {
		let Some((&first, rest)) = points.split_first() else {
			return Self::ZERO;
		};
		let mut min = first;
		let mut max = first;
		for &p in rest {
			min = min.min(p);
			max = max.max(p);
		}
		Self { min, max }
	}

	/// Returns `true` if `self` overlaps or touches `other`.
	#[inline]
	#[must_use]
	pub fn intersects(&self, other: &Self) -> bool {
		#[cfg(feature = "wide_simd")]
		{
			use wide::{CmpGe, CmpLe};
			let s_min = wide::f32x4::new([self.min.x, self.min.y, self.min.z, 0.0]);
			let s_max = wide::f32x4::new([self.max.x, self.max.y, self.max.z, 0.0]);
			let o_min = wide::f32x4::new([other.min.x, other.min.y, other.min.z, 0.0]);
			let o_max = wide::f32x4::new([other.max.x, other.max.y, other.max.z, 0.0]);
			let ok = s_max.cmp_ge(o_min) & s_min.cmp_le(o_max);
			(ok.move_mask() & 0b0111) == 0b0111
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			(self.max.x >= other.min.x)
				& (self.min.x <= other.max.x)
				& (self.max.y >= other.min.y)
				& (self.min.y <= other.max.y)
				& (self.max.z >= other.min.z)
				& (self.min.z <= other.max.z)
		}
	}

	/// Returns `true` if `self` completely encloses `other`.
	#[inline]
	#[must_use]
	pub fn contains(&self, other: &Self) -> bool {
		#[cfg(feature = "wide_simd")]
		{
			use wide::{CmpGe, CmpLe};
			let s_min = wide::f32x4::new([self.min.x, self.min.y, self.min.z, 0.0]);
			let s_max = wide::f32x4::new([self.max.x, self.max.y, self.max.z, 0.0]);
			let o_min = wide::f32x4::new([other.min.x, other.min.y, other.min.z, 0.0]);
			let o_max = wide::f32x4::new([other.max.x, other.max.y, other.max.z, 0.0]);
			let ok = s_min.cmp_le(o_min) & s_max.cmp_ge(o_max);
			(ok.move_mask() & 0b0111) == 0b0111
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			(self.min.x <= other.min.x)
				& (self.max.x >= other.max.x)
				& (self.min.y <= other.min.y)
				& (self.max.y >= other.max.y)
				& (self.min.z <= other.min.z)
				& (self.max.z >= other.max.z)
		}
	}

	/// Returns `true` if point `p` lies inside or on the boundary of `self`.
	#[inline]
	#[must_use]
	pub fn contains_point(&self, p: Vec3) -> bool {
		p.x >= self.min.x
			&& p.x <= self.max.x
			&& p.y >= self.min.y
			&& p.y <= self.max.y
			&& p.z >= self.min.z
			&& p.z <= self.max.z
	}

	/// Clamps `p` to the closest point inside or on the boundary of `self`.
	#[inline]
	#[must_use]
	pub fn closest_point(&self, p: Vec3) -> Vec3 {
		p.clamp(self.min, self.max)
	}

	/// Returns the squared Euclidean distance from `p` to `self` (`0.0` if inside).
	#[inline]
	#[must_use]
	pub fn distance_squared_to_point(&self, p: Vec3) -> f32 {
		(p - self.closest_point(p)).length_squared()
	}

	/// Expands `self` in-place to enclose `other`.
	#[inline]
	pub fn merge(&mut self, other: &Self) {
		*self = self.merged(other);
	}

	/// Returns a new `Aabb` enclosing both `self` and `other`.
	#[inline]
	#[must_use]
	pub fn merged(&self, other: &Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			let s_min = wide::f32x4::new([self.min.x, self.min.y, self.min.z, 0.0]);
			let s_max = wide::f32x4::new([self.max.x, self.max.y, self.max.z, 0.0]);
			let o_min = wide::f32x4::new([other.min.x, other.min.y, other.min.z, 0.0]);
			let o_max = wide::f32x4::new([other.max.x, other.max.y, other.max.z, 0.0]);
			let min_arr = s_min.min(o_min).to_array();
			let max_arr = s_max.max(o_max).to_array();
			Self {
				min: Vec3::new(min_arr[0], min_arr[1], min_arr[2]),
				max: Vec3::new(max_arr[0], max_arr[1], max_arr[2]),
			}
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self {
				min: self.min.min(other.min),
				max: self.max.max(other.max),
			}
		}
	}

	/// Expands `self` in-place to enclose point `p`.
	#[inline]
	pub fn expand_point(&mut self, p: Vec3) {
		self.min = self.min.min(p);
		self.max = self.max.max(p);
	}

	/// Returns a new `Aabb` grown symmetrically by `margin` on every side.
	#[inline]
	#[must_use]
	pub fn expanded(&self, margin: Vec3) -> Self {
		Self {
			min: self.min - margin,
			max: self.max + margin,
		}
	}

	/// Returns `true` if the AABB is empty (any `min` component exceeds `max`).
	#[inline]
	#[must_use]
	pub fn is_empty(&self) -> bool {
		self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z
	}

	/// Returns `true` if all corner coordinates are finite.
	#[inline]
	#[must_use]
	pub fn is_finite(&self) -> bool {
		self.min.is_finite() && self.max.is_finite()
	}

	/// Computes the surface area of the box (used by SAH/BVH cost heuristics).
	#[inline]
	#[must_use]
	pub fn surface_area(&self) -> f32 {
		if self.is_empty() {
			return 0.0;
		}
		let d = self.max - self.min;
		2.0 * crate::fma(d.x, d.y, crate::fma(d.y, d.z, d.x * d.z))
	}

	/// Computes the volume of the box.
	#[inline]
	#[must_use]
	pub fn volume(&self) -> f32 {
		if self.is_empty() {
			return 0.0;
		}
		let d = self.max - self.min;
		d.x * d.y * d.z
	}

	/// Returns the geometric center of the box.
	#[inline]
	#[must_use]
	pub fn center(&self) -> Vec3 {
		(self.min + self.max) * 0.5
	}

	/// Returns the full side extents `max - min`.
	#[inline]
	#[must_use]
	pub fn size(&self) -> Vec3 {
		self.max - self.min
	}

	/// Returns the half-extents `(max - min) * 0.5`.
	#[inline]
	#[must_use]
	pub fn half_extents(&self) -> Vec3 {
		(self.max - self.min) * 0.5
	}

	/// Computes a tight world-space `Aabb` enclosing this local `Aabb` transformed by `pose`.
	#[must_use]
	pub fn transform_by_pose(&self, pose: &Pose) -> Self {
		let center = self.center();
		let extents = self.half_extents();
		let x_axis = pose.orientation * Vec3::X;
		let y_axis = pose.orientation * Vec3::Y;
		let z_axis = pose.orientation * Vec3::Z;
		let rot_ext = Vec3::new(
			crate::fma(
				x_axis.x.abs(),
				extents.x,
				crate::fma(y_axis.x.abs(), extents.y, z_axis.x.abs() * extents.z),
			),
			crate::fma(
				x_axis.y.abs(),
				extents.x,
				crate::fma(y_axis.y.abs(), extents.y, z_axis.y.abs() * extents.z),
			),
			crate::fma(
				x_axis.z.abs(),
				extents.x,
				crate::fma(y_axis.z.abs(), extents.y, z_axis.z.abs() * extents.z),
			),
		);
		let world_center = pose.transform_point(center);
		Self::new(world_center - rot_ext, world_center + rot_ext)
	}

	/// Branchless fast slab ray intersection for non-parallel rays (`parallel_mask == 0`).
	#[inline]
	#[must_use]
	pub fn test_ray_inv_fast(&self, origin: Vec3, inv_dir: Vec3, max_dist: f32) -> Option<f32> {
		if self.is_empty()
			|| !self.is_finite()
			|| !origin.is_finite()
			|| !inv_dir.is_finite()
			|| !max_dist.is_finite()
			|| max_dist < 0.0
		{
			return None;
		}
		let t1 = (self.min - origin) * inv_dir;
		let t2 = (self.max - origin) * inv_dir;
		let tmin_v = t1.min(t2);
		let tmax_v = t1.max(t2);
		let tmin = tmin_v.x.max(tmin_v.y).max(tmin_v.z).max(0.0);
		let tmax = tmax_v.x.min(tmax_v.y).min(tmax_v.z).min(max_dist);
		(tmin <= tmax).then_some(tmin)
	}

	/// IEEE-safe slab ray intersection using precomputed `inv_dir` and `parallel_mask`.
	#[inline]
	#[must_use]
	pub fn test_ray_inv(&self, origin: Vec3, inv_dir: Vec3, parallel_mask: u8, max_dist: f32) -> Option<f32> {
		if parallel_mask == 0 {
			return self.test_ray_inv_fast(origin, inv_dir, max_dist);
		}
		if self.is_empty()
			|| !self.is_finite()
			|| !origin.is_finite()
			|| !inv_dir.is_finite()
			|| !max_dist.is_finite()
			|| max_dist < 0.0
		{
			return None;
		}
		let mut tmin = 0.0_f32;
		let mut tmax = max_dist;
		for axis in 0..3 {
			let orig = origin[axis];
			let bmin = self.min[axis];
			let bmax = self.max[axis];
			if (parallel_mask & (1 << axis)) != 0 {
				if orig < bmin || orig > bmax {
					return None;
				}
			} else {
				let inv = inv_dir[axis];
				let mut t1 = (bmin - orig) * inv;
				let mut t2 = (bmax - orig) * inv;
				if t1 > t2 {
					core::mem::swap(&mut t1, &mut t2);
				}
				tmin = tmin.max(t1);
				tmax = tmax.min(t2);
				if tmin > tmax {
					return None;
				}
			}
		}
		if tmax < 0.0 || tmin > max_dist {
			None
		} else {
			Some(tmin)
		}
	}

	/// IEEE-safe slab ray intersection test returning entry distance if hit within `ray.max_distance`.
	#[must_use]
	pub fn test_ray(&self, ray: &Ray) -> Option<f32> {
		let mut parallel_mask = 0u8;
		let mut inv_dir = Vec3::ZERO;
		for axis in 0..3 {
			let d = ray.direction[axis];
			if d.abs() < 1e-12 {
				parallel_mask |= 1 << axis;
			} else {
				inv_dir[axis] = 1.0 / d;
			}
		}
		self.test_ray_inv(ray.origin, inv_dir, parallel_mask, ray.max_distance)
	}
}
