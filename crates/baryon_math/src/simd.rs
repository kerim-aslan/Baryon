// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! 4-wide SIMD vector primitives (`F32x4` and `Vec3x4`) for SoA batch processing.
//!
//! By default, [`F32x4`] wraps an aligned `[f32; 4]` array written in branchless,
//! LLVM auto-vectorization-friendly form. Enabling the `wide_simd` feature switches the
//! backing representation to [`wide::f32x4`] for explicit portable SIMD instructions.

use crate::Vec3;
use core::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};
#[cfg(feature = "wide_simd")]
use wide::{CmpGe, CmpGt, CmpLe, CmpLt};

/// Four packed `f32` lanes supporting branchless arithmetic, comparisons, and selection.
#[derive(Copy, Clone, Debug)]
#[repr(C, align(16))]
pub struct F32x4(
	#[cfg(feature = "wide_simd")] wide::f32x4,
	#[cfg(not(feature = "wide_simd"))] [f32; 4],
);

impl PartialEq for F32x4 {
	#[inline]
	fn eq(&self, other: &Self) -> bool {
		self.to_array() == other.to_array()
	}
}

impl Default for F32x4 {
	#[inline]
	fn default() -> Self {
		Self::ZERO
	}
}

#[cfg(feature = "serde")]
impl serde::Serialize for F32x4 {
	#[inline]
	fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
		self.to_array().serialize(serializer)
	}
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for F32x4 {
	#[inline]
	fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
		let arr = <[f32; 4] as serde::Deserialize>::deserialize(deserializer)?;
		Ok(Self::from_array(arr))
	}
}

impl F32x4 {
	/// All lanes set to `0.0`.
	pub const ZERO: Self = Self::splat(0.0);

	/// All lanes set to `1.0`.
	pub const ONE: Self = Self::splat(1.0);

	/// Constructs a 4-lane vector from individual lane values.
	#[inline]
	#[must_use]
	pub const fn new(a: f32, b: f32, c: f32, d: f32) -> Self {
		Self::from_array([a, b, c, d])
	}

	/// Broadcasts a single scalar `f32` across all four lanes.
	#[inline]
	#[must_use]
	pub const fn splat(v: f32) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(wide::f32x4::new([v, v, v, v]))
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self([v, v, v, v])
		}
	}

	/// Constructs a 4-lane vector from a `[f32; 4]` array.
	#[inline]
	#[must_use]
	pub const fn from_array(arr: [f32; 4]) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(wide::f32x4::new(arr))
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self(arr)
		}
	}

	/// Extracts the four lanes into a `[f32; 4]` array.
	#[inline]
	#[must_use]
	pub fn to_array(self) -> [f32; 4] {
		#[cfg(feature = "wide_simd")]
		{
			self.0.to_array()
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			self.0
		}
	}

	/// Computes the exact IEEE reciprocal `1.0 / self` per lane.
	#[inline]
	#[must_use]
	pub fn recip(self) -> Self {
		Self::ONE / self
	}

	/// Computes the absolute value of each lane.
	#[inline]
	#[must_use]
	pub fn abs(self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0.abs())
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self([self.0[0].abs(), self.0[1].abs(), self.0[2].abs(), self.0[3].abs()])
		}
	}

	/// Computes the branchless lane-wise minimum of `self` and `rhs`.
	#[inline]
	#[must_use]
	pub fn min(self, rhs: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0.min(rhs.0))
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self([
				self.0[0].min(rhs.0[0]),
				self.0[1].min(rhs.0[1]),
				self.0[2].min(rhs.0[2]),
				self.0[3].min(rhs.0[3]),
			])
		}
	}

	/// Computes the branchless lane-wise maximum of `self` and `rhs`.
	#[inline]
	#[must_use]
	pub fn max(self, rhs: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0.max(rhs.0))
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self([
				self.0[0].max(rhs.0[0]),
				self.0[1].max(rhs.0[1]),
				self.0[2].max(rhs.0[2]),
				self.0[3].max(rhs.0[3]),
			])
		}
	}

	/// Lane-wise less-than comparison (`self < rhs`).
	#[inline]
	#[must_use]
	pub fn cmp_lt(self, rhs: Self) -> [bool; 4] {
		#[cfg(feature = "wide_simd")]
		{
			let m = self.0.cmp_lt(rhs.0).to_array();
			[
				m[0].to_bits() != 0,
				m[1].to_bits() != 0,
				m[2].to_bits() != 0,
				m[3].to_bits() != 0,
			]
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			[
				self.0[0] < rhs.0[0],
				self.0[1] < rhs.0[1],
				self.0[2] < rhs.0[2],
				self.0[3] < rhs.0[3],
			]
		}
	}

	/// Lane-wise less-than-or-equal comparison (`self <= rhs`).
	#[inline]
	#[must_use]
	pub fn cmp_le(self, rhs: Self) -> [bool; 4] {
		#[cfg(feature = "wide_simd")]
		{
			let m = self.0.cmp_le(rhs.0).to_array();
			[
				m[0].to_bits() != 0,
				m[1].to_bits() != 0,
				m[2].to_bits() != 0,
				m[3].to_bits() != 0,
			]
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			[
				self.0[0] <= rhs.0[0],
				self.0[1] <= rhs.0[1],
				self.0[2] <= rhs.0[2],
				self.0[3] <= rhs.0[3],
			]
		}
	}

	/// Lane-wise greater-than comparison (`self > rhs`).
	#[inline]
	#[must_use]
	pub fn cmp_gt(self, rhs: Self) -> [bool; 4] {
		#[cfg(feature = "wide_simd")]
		{
			let m = self.0.cmp_gt(rhs.0).to_array();
			[
				m[0].to_bits() != 0,
				m[1].to_bits() != 0,
				m[2].to_bits() != 0,
				m[3].to_bits() != 0,
			]
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			[
				self.0[0] > rhs.0[0],
				self.0[1] > rhs.0[1],
				self.0[2] > rhs.0[2],
				self.0[3] > rhs.0[3],
			]
		}
	}

	/// Lane-wise greater-than-or-equal comparison (`self >= rhs`).
	#[inline]
	#[must_use]
	pub fn cmp_ge(self, rhs: Self) -> [bool; 4] {
		#[cfg(feature = "wide_simd")]
		{
			let m = self.0.cmp_ge(rhs.0).to_array();
			[
				m[0].to_bits() != 0,
				m[1].to_bits() != 0,
				m[2].to_bits() != 0,
				m[3].to_bits() != 0,
			]
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			[
				self.0[0] >= rhs.0[0],
				self.0[1] >= rhs.0[1],
				self.0[2] >= rhs.0[2],
				self.0[3] >= rhs.0[3],
			]
		}
	}

	/// Selects lanes from `if_true` where `mask[i]` is `true`, otherwise from `if_false`.
	#[inline]
	#[must_use]
	pub fn select(mask: [bool; 4], if_true: Self, if_false: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			let raw_mask = wide::f32x4::new([
				f32::from_bits(u32::from(mask[0]).wrapping_neg()),
				f32::from_bits(u32::from(mask[1]).wrapping_neg()),
				f32::from_bits(u32::from(mask[2]).wrapping_neg()),
				f32::from_bits(u32::from(mask[3]).wrapping_neg()),
			]);
			Self(raw_mask.blend(if_true.0, if_false.0))
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			let a = if_true.0;
			let b = if_false.0;
			Self([
				if mask[0] { a[0] } else { b[0] },
				if mask[1] { a[1] } else { b[1] },
				if mask[2] { a[2] } else { b[2] },
				if mask[3] { a[3] } else { b[3] },
			])
		}
	}
}

impl Add for F32x4 {
	type Output = Self;

	#[inline]
	fn add(self, rhs: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0 + rhs.0)
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self([
				self.0[0] + rhs.0[0],
				self.0[1] + rhs.0[1],
				self.0[2] + rhs.0[2],
				self.0[3] + rhs.0[3],
			])
		}
	}
}

impl AddAssign for F32x4 {
	#[inline]
	fn add_assign(&mut self, rhs: Self) {
		*self = *self + rhs;
	}
}

impl Sub for F32x4 {
	type Output = Self;

	#[inline]
	fn sub(self, rhs: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0 - rhs.0)
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self([
				self.0[0] - rhs.0[0],
				self.0[1] - rhs.0[1],
				self.0[2] - rhs.0[2],
				self.0[3] - rhs.0[3],
			])
		}
	}
}

impl SubAssign for F32x4 {
	#[inline]
	fn sub_assign(&mut self, rhs: Self) {
		*self = *self - rhs;
	}
}

impl Mul for F32x4 {
	type Output = Self;

	#[inline]
	fn mul(self, rhs: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0 * rhs.0)
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self([
				self.0[0] * rhs.0[0],
				self.0[1] * rhs.0[1],
				self.0[2] * rhs.0[2],
				self.0[3] * rhs.0[3],
			])
		}
	}
}

impl MulAssign for F32x4 {
	#[inline]
	fn mul_assign(&mut self, rhs: Self) {
		*self = *self * rhs;
	}
}

impl Div for F32x4 {
	type Output = Self;

	#[inline]
	fn div(self, rhs: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0 / rhs.0)
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self([
				self.0[0] / rhs.0[0],
				self.0[1] / rhs.0[1],
				self.0[2] / rhs.0[2],
				self.0[3] / rhs.0[3],
			])
		}
	}
}

impl Neg for F32x4 {
	type Output = Self;

	#[inline]
	fn neg(self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(-self.0)
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
		}
	}
}

/// Structure-of-Arrays (SoA) batch of four 3D vectors.
#[derive(Copy, Clone, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vec3x4 {
	/// X components for the four packed vectors.
	pub x: F32x4,
	/// Y components for the four packed vectors.
	pub y: F32x4,
	/// Z components for the four packed vectors.
	pub z: F32x4,
}

impl Vec3x4 {
	/// All four vectors set to `Vec3::ZERO`.
	pub const ZERO: Self = Self {
		x: F32x4::ZERO,
		y: F32x4::ZERO,
		z: F32x4::ZERO,
	};

	/// Constructs a `Vec3x4` from three `F32x4` coordinate lanes.
	#[inline]
	#[must_use]
	pub const fn new(x: F32x4, y: F32x4, z: F32x4) -> Self {
		Self { x, y, z }
	}

	/// Broadcasts a single [`Vec3`] across all four lanes.
	#[inline]
	#[must_use]
	pub const fn splat(v: Vec3) -> Self {
		Self {
			x: F32x4::splat(v.x),
			y: F32x4::splat(v.y),
			z: F32x4::splat(v.z),
		}
	}

	/// Packs four AoS [`Vec3`] values into SoA [`Vec3x4`] lanes.
	#[inline]
	#[must_use]
	pub const fn from_vecs(v: [Vec3; 4]) -> Self {
		Self {
			x: F32x4::new(v[0].x, v[1].x, v[2].x, v[3].x),
			y: F32x4::new(v[0].y, v[1].y, v[2].y, v[3].y),
			z: F32x4::new(v[0].z, v[1].z, v[2].z, v[3].z),
		}
	}

	/// Unpacks SoA [`Vec3x4`] lanes back into four AoS [`Vec3`] values.
	#[inline]
	#[must_use]
	pub fn to_vecs(self) -> [Vec3; 4] {
		let xs = self.x.to_array();
		let ys = self.y.to_array();
		let zs = self.z.to_array();
		[
			Vec3::new(xs[0], ys[0], zs[0]),
			Vec3::new(xs[1], ys[1], zs[1]),
			Vec3::new(xs[2], ys[2], zs[2]),
			Vec3::new(xs[3], ys[3], zs[3]),
		]
	}

	/// Lane-wise dot product of `self` and `rhs`.
	#[inline]
	#[must_use]
	pub fn dot(self, rhs: Self) -> F32x4 {
		self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
	}

	/// Tests four packed AABBs `(min, max)` against a broadcast query AABB `(q_min, q_max)`.
	///
	/// Returns a 4-bit mask where bit `i` (`0..4`) is set if and only if lane `i` overlaps
	/// or touches the query AABB (matching [`crate::Aabb::intersects`] semantics, including `NaN` -> `false`).
	#[inline]
	#[must_use]
	pub fn aabb_overlap_mask(min: Self, max: Self, q_min: Self, q_max: Self) -> u8 {
		#[cfg(feature = "wide_simd")]
		{
			let hit = max.x.0.cmp_ge(q_min.x.0)
				& min.x.0.cmp_le(q_max.x.0)
				& max.y.0.cmp_ge(q_min.y.0)
				& min.y.0.cmp_le(q_max.y.0)
				& max.z.0.cmp_ge(q_min.z.0)
				& min.z.0.cmp_le(q_max.z.0);
			(hit.move_mask() & 0x0F) as u8
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			let mut mask = 0u8;
			for i in 0..4 {
				let hit = (max.x.0[i] >= q_min.x.0[i])
					& (min.x.0[i] <= q_max.x.0[i])
					& (max.y.0[i] >= q_min.y.0[i])
					& (min.y.0[i] <= q_max.y.0[i])
					& (max.z.0[i] >= q_min.z.0[i])
					& (min.z.0[i] <= q_max.z.0[i]);
				mask |= u8::from(hit) << i;
			}
			mask
		}
	}

	/// Lane-wise cross product of `self` and `rhs`.
	#[inline]
	#[must_use]
	pub fn cross(self, rhs: Self) -> Self {
		Self {
			x: self.y * rhs.z - self.z * rhs.y,
			y: self.z * rhs.x - self.x * rhs.z,
			z: self.x * rhs.y - self.y * rhs.x,
		}
	}

	/// Component- and lane-wise minimum of `self` and `rhs`.
	#[inline]
	#[must_use]
	pub fn min(self, rhs: Self) -> Self {
		Self {
			x: self.x.min(rhs.x),
			y: self.y.min(rhs.y),
			z: self.z.min(rhs.z),
		}
	}

	/// Component- and lane-wise maximum of `self` and `rhs`.
	#[inline]
	#[must_use]
	pub fn max(self, rhs: Self) -> Self {
		Self {
			x: self.x.max(rhs.x),
			y: self.y.max(rhs.y),
			z: self.z.max(rhs.z),
		}
	}
}

impl Add for Vec3x4 {
	type Output = Self;

	#[inline]
	fn add(self, rhs: Self) -> Self {
		Self {
			x: self.x + rhs.x,
			y: self.y + rhs.y,
			z: self.z + rhs.z,
		}
	}
}

impl AddAssign for Vec3x4 {
	#[inline]
	fn add_assign(&mut self, rhs: Self) {
		self.x += rhs.x;
		self.y += rhs.y;
		self.z += rhs.z;
	}
}

impl Sub for Vec3x4 {
	type Output = Self;

	#[inline]
	fn sub(self, rhs: Self) -> Self {
		Self {
			x: self.x - rhs.x,
			y: self.y - rhs.y,
			z: self.z - rhs.z,
		}
	}
}

impl SubAssign for Vec3x4 {
	#[inline]
	fn sub_assign(&mut self, rhs: Self) {
		self.x -= rhs.x;
		self.y -= rhs.y;
		self.z -= rhs.z;
	}
}

impl Mul<F32x4> for Vec3x4 {
	type Output = Self;

	#[inline]
	fn mul(self, rhs: F32x4) -> Self {
		Self {
			x: self.x * rhs,
			y: self.y * rhs,
			z: self.z * rhs,
		}
	}
}

impl MulAssign<F32x4> for Vec3x4 {
	#[inline]
	fn mul_assign(&mut self, rhs: F32x4) {
		self.x *= rhs;
		self.y *= rhs;
		self.z *= rhs;
	}
}

impl Neg for Vec3x4 {
	type Output = Self;

	#[inline]
	fn neg(self) -> Self {
		Self {
			x: -self.x,
			y: -self.y,
			z: -self.z,
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn f32x4_arithmetic_and_min_max() {
		let a = F32x4::new(1.0, -4.0, 3.5, 8.0);
		let b = F32x4::new(2.0, 5.0, -1.5, 4.0);
		assert_eq!((a + b).to_array(), [3.0, 1.0, 2.0, 12.0]);
		assert_eq!((a - b).to_array(), [-1.0, -9.0, 5.0, 4.0]);
		assert_eq!((a * b).to_array(), [2.0, -20.0, -5.25, 32.0]);
		assert_eq!((a / b).to_array(), [0.5, -0.8, 3.5 / -1.5, 2.0]);
		assert_eq!((-a).to_array(), [-1.0, 4.0, -3.5, -8.0]);
		assert_eq!(a.abs().to_array(), [1.0, 4.0, 3.5, 8.0]);
		assert_eq!(a.min(b).to_array(), [1.0, -4.0, -1.5, 4.0]);
		assert_eq!(a.max(b).to_array(), [2.0, 5.0, 3.5, 8.0]);
		assert_eq!(
			F32x4::new(2.0, 4.0, 8.0, 16.0).recip().to_array(),
			[0.5, 0.25, 0.125, 0.0625]
		);
	}

	#[test]
	fn f32x4_comparisons_and_select() {
		let a = F32x4::new(1.0, 2.0, 3.0, 4.0);
		let b = F32x4::new(2.0, 2.0, 1.0, 5.0);
		assert_eq!(a.cmp_lt(b), [true, false, false, true]);
		assert_eq!(a.cmp_le(b), [true, true, false, true]);
		assert_eq!(a.cmp_gt(b), [false, false, true, false]);
		assert_eq!(a.cmp_ge(b), [false, true, true, false]);
		let sel = F32x4::select([true, false, true, false], a, b);
		assert_eq!(sel.to_array(), [1.0, 2.0, 3.0, 5.0]);
	}

	#[test]
	fn vec3x4_round_trip_dot_and_cross() {
		let vs = [
			Vec3::new(1.0, 0.0, 0.0),
			Vec3::new(0.0, 2.0, 0.0),
			Vec3::new(0.0, 0.0, 3.0),
			Vec3::new(1.0, 2.0, 3.0),
		];
		let ws = [
			Vec3::new(0.0, 1.0, 0.0),
			Vec3::new(0.0, 0.0, 1.0),
			Vec3::new(1.0, 0.0, 0.0),
			Vec3::new(4.0, 5.0, 6.0),
		];
		let a = Vec3x4::from_vecs(vs);
		let b = Vec3x4::from_vecs(ws);
		assert_eq!(a.to_vecs(), vs);
		assert_eq!(a.dot(b).to_array(), [0.0, 0.0, 0.0, 32.0]);
		assert_eq!(
			a.cross(b).to_vecs(),
			[
				vs[0].cross(ws[0]),
				vs[1].cross(ws[1]),
				vs[2].cross(ws[2]),
				vs[3].cross(ws[3]),
			]
		);
	}

	#[test]
	fn vec3x4_aabb_overlap_mask_matches_scalar() {
		let mins = Vec3x4::from_vecs([
			Vec3::new(0.0, 0.0, 0.0),      // overlaps
			Vec3::new(1.0, 0.0, 0.0),      // touches boundary at x = 1.0
			Vec3::new(2.0, 0.0, 0.0),      // disjoint in x
			Vec3::new(f32::NAN, 0.0, 0.0), // NaN -> false
		]);
		let maxs = Vec3x4::from_vecs([
			Vec3::new(0.5, 0.5, 0.5),
			Vec3::new(2.0, 1.0, 1.0),
			Vec3::new(3.0, 1.0, 1.0),
			Vec3::new(1.0, 1.0, 1.0),
		]);
		let q_min = Vec3x4::splat(Vec3::new(-1.0, -1.0, -1.0));
		let q_max = Vec3x4::splat(Vec3::new(1.0, 1.0, 1.0));
		assert_eq!(Vec3x4::aabb_overlap_mask(mins, maxs, q_min, q_max), 0b0011);
	}
}
