// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! 4-wide and 8-wide SIMD vector primitives (`F32x4`, `Vec3x4`, `F32x8`, `Vec3x8`)
//! backed by nightly `core::simd` (`portable_simd`).

use crate::Vec3;
use core::ops::{Add, AddAssign, BitAnd, BitOr, Div, Mul, MulAssign, Neg, Not, Sub, SubAssign};
use core::simd::Select;
use core::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use core::simd::num::SimdFloat;
use core::simd::{f32x4, f32x8, mask32x4, mask32x8, simd_swizzle};
use std::simd::StdFloat;

/// Four-lane SIMD boolean mask produced by [`F32x4`] comparisons.
#[derive(Copy, Clone, Debug)]
#[repr(transparent)]
pub struct Mask32x4(pub(crate) mask32x4);

impl PartialEq for Mask32x4 {
	#[inline]
	fn eq(&self, other: &Self) -> bool {
		self.0 == other.0
	}
}

impl Eq for Mask32x4 {}

impl Default for Mask32x4 {
	#[inline]
	fn default() -> Self {
		Self::FALSE
	}
}

impl Mask32x4 {
	/// Mask with all four lanes `false`.
	pub const FALSE: Self = Self(mask32x4::splat(false));

	/// Mask with all four lanes `true`.
	pub const TRUE: Self = Self(mask32x4::splat(true));

	/// Constructs a mask from four booleans.
	#[inline]
	#[must_use]
	pub fn from_bools(b: [bool; 4]) -> Self {
		Self(mask32x4::from_array(b))
	}

	/// Extracts the 4-bit lane mask (`bit i` corresponds to lane `i`).
	#[inline]
	#[must_use]
	pub fn bitmask(self) -> u8 {
		self.0.to_bitmask() as u8
	}

	/// Returns `true` if any lane is `true`.
	#[inline]
	#[must_use]
	pub fn any(self) -> bool {
		self.0.any()
	}

	/// Returns `true` if all four lanes are `true`.
	#[inline]
	#[must_use]
	pub fn all(self) -> bool {
		self.0.all()
	}
}

impl BitAnd for Mask32x4 {
	type Output = Self;

	#[inline]
	fn bitand(self, rhs: Self) -> Self {
		Self(self.0 & rhs.0)
	}
}

impl BitOr for Mask32x4 {
	type Output = Self;

	#[inline]
	fn bitor(self, rhs: Self) -> Self {
		Self(self.0 | rhs.0)
	}
}

impl Not for Mask32x4 {
	type Output = Self;

	#[inline]
	fn not(self) -> Self {
		Self(!self.0)
	}
}

/// Four packed `f32` lanes supporting branchless arithmetic, comparisons, and selection.
#[derive(Copy, Clone, Debug)]
#[repr(transparent)]
pub struct F32x4(pub(crate) f32x4);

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
		Self(f32x4::from_array([a, b, c, d]))
	}

	/// Broadcasts a single scalar `f32` across all four lanes.
	#[inline]
	#[must_use]
	pub const fn splat(v: f32) -> Self {
		Self(f32x4::from_array([v, v, v, v]))
	}

	/// Constructs a 4-lane vector from a `[f32; 4]` array.
	#[inline]
	#[must_use]
	pub const fn from_array(arr: [f32; 4]) -> Self {
		Self(f32x4::from_array(arr))
	}

	/// Extracts the four lanes into a `[f32; 4]` array.
	#[inline]
	#[must_use]
	pub const fn to_array(self) -> [f32; 4] {
		self.0.to_array()
	}

	/// Computes `self * b + c` matching [`crate::fma`] semantics per lane.
	#[inline(always)]
	#[must_use]
	pub fn fma(self, b: Self, c: Self) -> Self {
		#[cfg(target_feature = "fma")]
		{
			Self(self.0.mul_add(b.0, c.0))
		}
		#[cfg(not(target_feature = "fma"))]
		{
			self * b + c
		}
	}

	/// Computes the lane-wise square root.
	#[inline]
	#[must_use]
	pub fn sqrt(self) -> Self {
		Self(self.0.sqrt())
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
		Self(self.0.abs())
	}

	/// Computes the branchless lane-wise minimum of `self` and `rhs`.
	#[inline]
	#[must_use]
	pub fn min(self, rhs: Self) -> Self {
		Self(self.0.simd_min(rhs.0))
	}

	/// Computes the branchless lane-wise maximum of `self` and `rhs`.
	#[inline]
	#[must_use]
	pub fn max(self, rhs: Self) -> Self {
		Self(self.0.simd_max(rhs.0))
	}

	/// Lane-wise less-than comparison (`self < rhs`).
	#[inline]
	#[must_use]
	pub fn cmp_lt(self, rhs: Self) -> [bool; 4] {
		self.0.simd_lt(rhs.0).to_array()
	}

	/// Lane-wise less-than-or-equal comparison (`self <= rhs`).
	#[inline]
	#[must_use]
	pub fn cmp_le(self, rhs: Self) -> [bool; 4] {
		self.0.simd_le(rhs.0).to_array()
	}

	/// Lane-wise greater-than comparison (`self > rhs`).
	#[inline]
	#[must_use]
	pub fn cmp_gt(self, rhs: Self) -> [bool; 4] {
		self.0.simd_gt(rhs.0).to_array()
	}

	/// Lane-wise greater-than-or-equal comparison (`self >= rhs`).
	#[inline]
	#[must_use]
	pub fn cmp_ge(self, rhs: Self) -> [bool; 4] {
		self.0.simd_ge(rhs.0).to_array()
	}

	/// Selects lanes from `if_true` where `mask[i]` is `true`, otherwise from `if_false`.
	#[inline]
	#[must_use]
	pub fn select(mask: [bool; 4], if_true: Self, if_false: Self) -> Self {
		Self(mask32x4::from_array(mask).select(if_true.0, if_false.0))
	}

	/// Lane-wise less-than comparison returning a [`Mask32x4`].
	#[inline]
	#[must_use]
	pub fn cmp_lt_mask(self, rhs: Self) -> Mask32x4 {
		Mask32x4(self.0.simd_lt(rhs.0))
	}

	/// Lane-wise less-than-or-equal comparison returning a [`Mask32x4`].
	#[inline]
	#[must_use]
	pub fn cmp_le_mask(self, rhs: Self) -> Mask32x4 {
		Mask32x4(self.0.simd_le(rhs.0))
	}

	/// Lane-wise greater-than comparison returning a [`Mask32x4`].
	#[inline]
	#[must_use]
	pub fn cmp_gt_mask(self, rhs: Self) -> Mask32x4 {
		Mask32x4(self.0.simd_gt(rhs.0))
	}

	/// Lane-wise greater-than-or-equal comparison returning a [`Mask32x4`].
	#[inline]
	#[must_use]
	pub fn cmp_ge_mask(self, rhs: Self) -> Mask32x4 {
		Mask32x4(self.0.simd_ge(rhs.0))
	}

	/// Lane-wise not-equal comparison returning a [`Mask32x4`].
	#[inline]
	#[must_use]
	pub fn cmp_ne_mask(self, rhs: Self) -> Mask32x4 {
		Mask32x4(self.0.simd_ne(rhs.0))
	}

	/// Selects lanes from `if_true` where `mask` is active, otherwise from `if_false`.
	#[inline]
	#[must_use]
	pub fn select_mask(mask: Mask32x4, if_true: Self, if_false: Self) -> Self {
		Self(mask.0.select(if_true.0, if_false.0))
	}
}

impl Add for F32x4 {
	type Output = Self;

	#[inline]
	fn add(self, rhs: Self) -> Self {
		Self(self.0 + rhs.0)
	}
}

impl AddAssign for F32x4 {
	#[inline]
	fn add_assign(&mut self, rhs: Self) {
		self.0 += rhs.0;
	}
}

impl Sub for F32x4 {
	type Output = Self;

	#[inline]
	fn sub(self, rhs: Self) -> Self {
		Self(self.0 - rhs.0)
	}
}

impl SubAssign for F32x4 {
	#[inline]
	fn sub_assign(&mut self, rhs: Self) {
		self.0 -= rhs.0;
	}
}

impl Mul for F32x4 {
	type Output = Self;

	#[inline]
	fn mul(self, rhs: Self) -> Self {
		Self(self.0 * rhs.0)
	}
}

impl MulAssign for F32x4 {
	#[inline]
	fn mul_assign(&mut self, rhs: Self) {
		self.0 *= rhs.0;
	}
}

impl Div for F32x4 {
	type Output = Self;

	#[inline]
	fn div(self, rhs: Self) -> Self {
		Self(self.0 / rhs.0)
	}
}

impl Neg for F32x4 {
	type Output = Self;

	#[inline]
	fn neg(self) -> Self {
		Self(-self.0)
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

	/// Packs four AoS [`Vec3`] values into SoA [`Vec3x4`] lanes using `simd_swizzle!`.
	#[inline]
	#[must_use]
	pub fn from_vecs(v: [Vec3; 4]) -> Self {
		let r0 = f32x4::from_array([v[0].x, v[0].y, v[0].z, 0.0]);
		let r1 = f32x4::from_array([v[1].x, v[1].y, v[1].z, 0.0]);
		let r2 = f32x4::from_array([v[2].x, v[2].y, v[2].z, 0.0]);
		let r3 = f32x4::from_array([v[3].x, v[3].y, v[3].z, 0.0]);
		let t0 = simd_swizzle!(r0, r1, [0, 1, 4, 5]);
		let t1 = simd_swizzle!(r2, r3, [0, 1, 4, 5]);
		let t2 = simd_swizzle!(r0, r1, [2, 3, 6, 7]);
		let t3 = simd_swizzle!(r2, r3, [2, 3, 6, 7]);
		Self {
			x: F32x4(simd_swizzle!(t0, t1, [0, 2, 4, 6])),
			y: F32x4(simd_swizzle!(t0, t1, [1, 3, 5, 7])),
			z: F32x4(simd_swizzle!(t2, t3, [0, 2, 4, 6])),
		}
	}

	/// Unpacks SoA [`Vec3x4`] lanes back into four AoS [`Vec3`] values using `simd_swizzle!`.
	#[inline]
	#[must_use]
	pub fn to_vecs(self) -> [Vec3; 4] {
		let x = self.x.0;
		let y = self.y.0;
		let z = self.z.0;
		let xy0 = simd_swizzle!(x, y, [0, 4, 1, 5]);
		let xy1 = simd_swizzle!(x, y, [2, 6, 3, 7]);
		let zz0 = simd_swizzle!(z, z, [0, 4, 1, 5]);
		let zz1 = simd_swizzle!(z, z, [2, 6, 3, 7]);
		let v0 = simd_swizzle!(xy0, zz0, [0, 1, 4, 0]);
		let v1 = simd_swizzle!(xy0, zz0, [2, 3, 6, 2]);
		let v2 = simd_swizzle!(xy1, zz1, [0, 1, 4, 0]);
		let v3 = simd_swizzle!(xy1, zz1, [2, 3, 6, 2]);
		[
			Vec3::new(v0[0], v0[1], v0[2]),
			Vec3::new(v1[0], v1[1], v1[2]),
			Vec3::new(v2[0], v2[1], v2[2]),
			Vec3::new(v3[0], v3[1], v3[2]),
		]
	}

	/// Lane-wise dot product of `self` and `rhs` (matching [`Vec3::dot`] associativity).
	#[inline]
	#[must_use]
	pub fn dot(self, rhs: Self) -> F32x4 {
		F32x4::fma(self.x, rhs.x, F32x4::fma(self.y, rhs.y, self.z * rhs.z))
	}

	/// Lane-wise squared Euclidean length.
	#[inline]
	#[must_use]
	pub fn length_squared(self) -> F32x4 {
		self.dot(self)
	}

	/// Component- and lane-wise product of `self` and `rhs`.
	#[inline]
	#[must_use]
	pub fn mul_components(self, rhs: Self) -> Self {
		Self {
			x: self.x * rhs.x,
			y: self.y * rhs.y,
			z: self.z * rhs.z,
		}
	}

	/// Selects vectors lane-wise from `if_true` where `mask` is active, otherwise from `if_false`.
	#[inline]
	#[must_use]
	pub fn select_mask(mask: Mask32x4, if_true: Self, if_false: Self) -> Self {
		Self {
			x: F32x4::select_mask(mask, if_true.x, if_false.x),
			y: F32x4::select_mask(mask, if_true.y, if_false.y),
			z: F32x4::select_mask(mask, if_true.z, if_false.z),
		}
	}

	/// Tests four packed AABBs `(min, max)` against a broadcast query AABB `(q_min, q_max)`.
	///
	/// Returns a 4-bit mask where bit `i` (`0..4`) is set if and only if lane `i` overlaps
	/// or touches the query AABB (matching [`crate::Aabb::intersects`] semantics, including `NaN` -> `false`).
	#[inline]
	#[must_use]
	pub fn aabb_overlap_mask(min: Self, max: Self, q_min: Self, q_max: Self) -> u8 {
		let hit = max.x.0.simd_ge(q_min.x.0)
			& min.x.0.simd_le(q_max.x.0)
			& max.y.0.simd_ge(q_min.y.0)
			& min.y.0.simd_le(q_max.y.0)
			& max.z.0.simd_ge(q_min.z.0)
			& min.z.0.simd_le(q_max.z.0);
		hit.to_bitmask() as u8
	}

	/// Tests four packed AABBs `(min, max)` against a ray `(origin, inv_dir, t_max)` using branchless 4-lane slab intervals.
	///
	/// Returns `(t_enter_lanes, hit_mask)` where bit `i` (`0..4`) of `hit_mask` is set when lane `i` intersects
	/// the ray within `[0.0, t_max]`. Callers should mask `hit_mask` with valid-lane bits before reading `t_enter_lanes`.
	#[inline]
	#[must_use]
	pub fn ray_slab_4wide(min: Self, max: Self, origin: Self, inv_dir: Self, t_max: f32) -> ([f32; 4], u8) {
		let t1 = (min - origin).mul_components(inv_dir);
		let t2 = (max - origin).mul_components(inv_dir);
		let tmin_v = t1.min(t2);
		let tmax_v = t1.max(t2);
		let t_enter = tmin_v.x.max(tmin_v.y).max(tmin_v.z).max(F32x4::ZERO);
		let t_exit = tmax_v.x.min(tmax_v.y).min(tmax_v.z).min(F32x4::splat(t_max));
		let mask = t_exit.cmp_ge_mask(t_enter).bitmask();
		if mask == 0 {
			return ([0.0; 4], 0);
		}
		(t_enter.to_array(), mask)
	}

	/// Tests four packed AABBs `(min, max)` against a precomputed ray `(neg_orig_inv_dir, inv_dir, t_max)` using FMA slabs.
	#[inline]
	#[must_use]
	pub fn ray_slab_4wide_fma(
		min: Self,
		max: Self,
		neg_orig_inv_dir: Self,
		inv_dir: Self,
		t_max: f32,
	) -> ([f32; 4], u8) {
		let t1x = min.x.fma(inv_dir.x, neg_orig_inv_dir.x);
		let t1y = min.y.fma(inv_dir.y, neg_orig_inv_dir.y);
		let t1z = min.z.fma(inv_dir.z, neg_orig_inv_dir.z);
		let t2x = max.x.fma(inv_dir.x, neg_orig_inv_dir.x);
		let t2y = max.y.fma(inv_dir.y, neg_orig_inv_dir.y);
		let t2z = max.z.fma(inv_dir.z, neg_orig_inv_dir.z);
		let tmin_x = t1x.min(t2x);
		let tmin_y = t1y.min(t2y);
		let tmin_z = t1z.min(t2z);
		let tmax_x = t1x.max(t2x);
		let tmax_y = t1y.max(t2y);
		let tmax_z = t1z.max(t2z);
		let t_enter = tmin_x.max(tmin_y).max(tmin_z).max(F32x4::ZERO);
		let t_exit = tmax_x.min(tmax_y).min(tmax_z).min(F32x4::splat(t_max));
		let mask = t_exit.cmp_ge_mask(t_enter).bitmask();
		if mask == 0 {
			return ([0.0; 4], 0);
		}
		(t_enter.to_array(), mask)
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

// ============================================================================
// 8-wide SIMD primitives (Mask32x8, F32x8, Vec3x8)
// ============================================================================

/// Eight-lane SIMD boolean mask produced by [`F32x8`] comparisons.
#[derive(Copy, Clone, Debug)]
#[repr(transparent)]
pub struct Mask32x8(pub(crate) mask32x8);

impl PartialEq for Mask32x8 {
	#[inline]
	fn eq(&self, other: &Self) -> bool {
		self.0 == other.0
	}
}

impl Eq for Mask32x8 {}

impl Default for Mask32x8 {
	#[inline]
	fn default() -> Self {
		Self::FALSE
	}
}

impl Mask32x8 {
	/// Mask with all eight lanes `false`.
	pub const FALSE: Self = Self(mask32x8::splat(false));

	/// Mask with all eight lanes `true`.
	pub const TRUE: Self = Self(mask32x8::splat(true));

	/// Constructs a mask from eight booleans.
	#[inline]
	#[must_use]
	pub fn from_bools(b: [bool; 8]) -> Self {
		Self(mask32x8::from_array(b))
	}

	/// Extracts the 8-bit lane mask (`bit i` corresponds to lane `i`).
	#[inline]
	#[must_use]
	pub fn bitmask(self) -> u8 {
		self.0.to_bitmask() as u8
	}

	/// Returns `true` if any lane is `true`.
	#[inline]
	#[must_use]
	pub fn any(self) -> bool {
		self.0.any()
	}

	/// Returns `true` if all eight lanes are `true`.
	#[inline]
	#[must_use]
	pub fn all(self) -> bool {
		self.0.all()
	}
}

impl BitAnd for Mask32x8 {
	type Output = Self;

	#[inline]
	fn bitand(self, rhs: Self) -> Self {
		Self(self.0 & rhs.0)
	}
}

impl BitOr for Mask32x8 {
	type Output = Self;

	#[inline]
	fn bitor(self, rhs: Self) -> Self {
		Self(self.0 | rhs.0)
	}
}

impl Not for Mask32x8 {
	type Output = Self;

	#[inline]
	fn not(self) -> Self {
		Self(!self.0)
	}
}

/// Eight packed `f32` lanes supporting branchless arithmetic, comparisons, and selection.
#[derive(Copy, Clone, Debug)]
#[repr(transparent)]
pub struct F32x8(pub(crate) f32x8);

impl PartialEq for F32x8 {
	#[inline]
	fn eq(&self, other: &Self) -> bool {
		self.to_array() == other.to_array()
	}
}

impl Default for F32x8 {
	#[inline]
	fn default() -> Self {
		Self::ZERO
	}
}

#[cfg(feature = "serde")]
impl serde::Serialize for F32x8 {
	#[inline]
	fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
		self.to_array().serialize(serializer)
	}
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for F32x8 {
	#[inline]
	fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
		let arr = <[f32; 8] as serde::Deserialize>::deserialize(deserializer)?;
		Ok(Self::from_array(arr))
	}
}

impl F32x8 {
	/// All lanes set to `0.0`.
	pub const ZERO: Self = Self::splat(0.0);

	/// All lanes set to `1.0`.
	pub const ONE: Self = Self::splat(1.0);

	/// Broadcasts a single scalar `f32` across all eight lanes.
	#[inline]
	#[must_use]
	pub const fn splat(v: f32) -> Self {
		Self(f32x8::from_array([v; 8]))
	}

	/// Constructs an 8-lane vector from a `[f32; 8]` array.
	#[inline]
	#[must_use]
	pub const fn from_array(arr: [f32; 8]) -> Self {
		Self(f32x8::from_array(arr))
	}

	/// Loads 8 `f32` values from `slice`.
	///
	/// # Panics
	///
	/// Panics if `slice.len() < 8`.
	#[inline]
	#[must_use]
	pub fn from_slice(slice: &[f32]) -> Self {
		Self(f32x8::from_slice(slice))
	}

	/// Extracts the eight lanes into a `[f32; 8]` array.
	#[inline]
	#[must_use]
	pub const fn to_array(self) -> [f32; 8] {
		self.0.to_array()
	}

	/// Combines two [`F32x4`] vectors into one [`F32x8`].
	#[inline]
	#[must_use]
	pub fn from_halves(lo: F32x4, hi: F32x4) -> Self {
		Self(simd_swizzle!(lo.0, hi.0, [0, 1, 2, 3, 4, 5, 6, 7]))
	}

	/// Splits this [`F32x8`] into low and high [`F32x4`] halves.
	#[inline]
	#[must_use]
	pub fn to_halves(self) -> (F32x4, F32x4) {
		let lo = simd_swizzle!(self.0, [0, 1, 2, 3]);
		let hi = simd_swizzle!(self.0, [4, 5, 6, 7]);
		(F32x4(lo), F32x4(hi))
	}

	/// Computes `self * b + c` matching [`crate::fma`] semantics per lane.
	#[inline(always)]
	#[must_use]
	pub fn fma(self, b: Self, c: Self) -> Self {
		#[cfg(target_feature = "fma")]
		{
			Self(self.0.mul_add(b.0, c.0))
		}
		#[cfg(not(target_feature = "fma"))]
		{
			self * b + c
		}
	}

	/// Computes the lane-wise square root.
	#[inline]
	#[must_use]
	pub fn sqrt(self) -> Self {
		Self(self.0.sqrt())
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
		Self(self.0.abs())
	}

	/// Computes the branchless lane-wise minimum of `self` and `rhs`.
	#[inline]
	#[must_use]
	pub fn min(self, rhs: Self) -> Self {
		Self(self.0.simd_min(rhs.0))
	}

	/// Computes the branchless lane-wise maximum of `self` and `rhs`.
	#[inline]
	#[must_use]
	pub fn max(self, rhs: Self) -> Self {
		Self(self.0.simd_max(rhs.0))
	}

	/// Lane-wise less-than comparison returning a [`Mask32x8`].
	#[inline]
	#[must_use]
	pub fn cmp_lt_mask(self, rhs: Self) -> Mask32x8 {
		Mask32x8(self.0.simd_lt(rhs.0))
	}

	/// Lane-wise less-than-or-equal comparison returning a [`Mask32x8`].
	#[inline]
	#[must_use]
	pub fn cmp_le_mask(self, rhs: Self) -> Mask32x8 {
		Mask32x8(self.0.simd_le(rhs.0))
	}

	/// Lane-wise greater-than comparison returning a [`Mask32x8`].
	#[inline]
	#[must_use]
	pub fn cmp_gt_mask(self, rhs: Self) -> Mask32x8 {
		Mask32x8(self.0.simd_gt(rhs.0))
	}

	/// Lane-wise greater-than-or-equal comparison returning a [`Mask32x8`].
	#[inline]
	#[must_use]
	pub fn cmp_ge_mask(self, rhs: Self) -> Mask32x8 {
		Mask32x8(self.0.simd_ge(rhs.0))
	}

	/// Lane-wise not-equal comparison returning a [`Mask32x8`].
	#[inline]
	#[must_use]
	pub fn cmp_ne_mask(self, rhs: Self) -> Mask32x8 {
		Mask32x8(self.0.simd_ne(rhs.0))
	}

	/// Selects lanes from `if_true` where `mask` is active, otherwise from `if_false`.
	#[inline]
	#[must_use]
	pub fn select_mask(mask: Mask32x8, if_true: Self, if_false: Self) -> Self {
		Self(mask.0.select(if_true.0, if_false.0))
	}
}

impl Add for F32x8 {
	type Output = Self;

	#[inline]
	fn add(self, rhs: Self) -> Self {
		Self(self.0 + rhs.0)
	}
}

impl AddAssign for F32x8 {
	#[inline]
	fn add_assign(&mut self, rhs: Self) {
		self.0 += rhs.0;
	}
}

impl Sub for F32x8 {
	type Output = Self;

	#[inline]
	fn sub(self, rhs: Self) -> Self {
		Self(self.0 - rhs.0)
	}
}

impl SubAssign for F32x8 {
	#[inline]
	fn sub_assign(&mut self, rhs: Self) {
		self.0 -= rhs.0;
	}
}

impl Mul for F32x8 {
	type Output = Self;

	#[inline]
	fn mul(self, rhs: Self) -> Self {
		Self(self.0 * rhs.0)
	}
}

impl MulAssign for F32x8 {
	#[inline]
	fn mul_assign(&mut self, rhs: Self) {
		self.0 *= rhs.0;
	}
}

impl Div for F32x8 {
	type Output = Self;

	#[inline]
	fn div(self, rhs: Self) -> Self {
		Self(self.0 / rhs.0)
	}
}

impl Neg for F32x8 {
	type Output = Self;

	#[inline]
	fn neg(self) -> Self {
		Self(-self.0)
	}
}

/// Structure-of-Arrays (SoA) batch of eight 3D vectors.
#[derive(Copy, Clone, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vec3x8 {
	/// X components for the eight packed vectors.
	pub x: F32x8,
	/// Y components for the eight packed vectors.
	pub y: F32x8,
	/// Z components for the eight packed vectors.
	pub z: F32x8,
}

impl Vec3x8 {
	/// All eight vectors set to `Vec3::ZERO`.
	pub const ZERO: Self = Self {
		x: F32x8::ZERO,
		y: F32x8::ZERO,
		z: F32x8::ZERO,
	};

	/// Constructs a `Vec3x8` from three `F32x8` coordinate lanes.
	#[inline]
	#[must_use]
	pub const fn new(x: F32x8, y: F32x8, z: F32x8) -> Self {
		Self { x, y, z }
	}

	/// Broadcasts a single [`Vec3`] across all eight lanes.
	#[inline]
	#[must_use]
	pub const fn splat(v: Vec3) -> Self {
		Self {
			x: F32x8::splat(v.x),
			y: F32x8::splat(v.y),
			z: F32x8::splat(v.z),
		}
	}

	/// Packs eight AoS [`Vec3`] values into SoA [`Vec3x8`] lanes using `simd_swizzle!`.
	#[inline]
	#[must_use]
	pub fn from_vecs(v: [Vec3; 8]) -> Self {
		let lo = Vec3x4::from_vecs([v[0], v[1], v[2], v[3]]);
		let hi = Vec3x4::from_vecs([v[4], v[5], v[6], v[7]]);
		Self {
			x: F32x8::from_halves(lo.x, hi.x),
			y: F32x8::from_halves(lo.y, hi.y),
			z: F32x8::from_halves(lo.z, hi.z),
		}
	}

	/// Unpacks SoA [`Vec3x8`] lanes back into eight AoS [`Vec3`] values using `simd_swizzle!`.
	#[inline]
	#[must_use]
	pub fn to_vecs(self) -> [Vec3; 8] {
		let (x0, x1) = self.x.to_halves();
		let (y0, y1) = self.y.to_halves();
		let (z0, z1) = self.z.to_halves();
		let lo = Vec3x4::new(x0, y0, z0).to_vecs();
		let hi = Vec3x4::new(x1, y1, z1).to_vecs();
		[lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
	}

	/// Lane-wise dot product of `self` and `rhs` (matching [`Vec3::dot`] associativity).
	#[inline]
	#[must_use]
	pub fn dot(self, rhs: Self) -> F32x8 {
		F32x8::fma(self.x, rhs.x, F32x8::fma(self.y, rhs.y, self.z * rhs.z))
	}

	/// Lane-wise squared Euclidean length.
	#[inline]
	#[must_use]
	pub fn length_squared(self) -> F32x8 {
		self.dot(self)
	}

	/// Component- and lane-wise product of `self` and `rhs`.
	#[inline]
	#[must_use]
	pub fn mul_components(self, rhs: Self) -> Self {
		Self {
			x: self.x * rhs.x,
			y: self.y * rhs.y,
			z: self.z * rhs.z,
		}
	}

	/// Selects vectors lane-wise from `if_true` where `mask` is active, otherwise from `if_false`.
	#[inline]
	#[must_use]
	pub fn select_mask(mask: Mask32x8, if_true: Self, if_false: Self) -> Self {
		Self {
			x: F32x8::select_mask(mask, if_true.x, if_false.x),
			y: F32x8::select_mask(mask, if_true.y, if_false.y),
			z: F32x8::select_mask(mask, if_true.z, if_false.z),
		}
	}

	/// Tests eight packed AABBs `(min, max)` against a broadcast query AABB `(q_min, q_max)`.
	///
	/// Returns an 8-bit mask where bit `i` (`0..8`) is set if and only if lane `i` overlaps
	/// or touches the query AABB (matching [`crate::Aabb::intersects`] semantics, including `NaN` -> `false`).
	#[inline]
	#[must_use]
	pub fn aabb_overlap_mask(min: Self, max: Self, q_min: Self, q_max: Self) -> u8 {
		let hit = max.x.0.simd_ge(q_min.x.0)
			& min.x.0.simd_le(q_max.x.0)
			& max.y.0.simd_ge(q_min.y.0)
			& min.y.0.simd_le(q_max.y.0)
			& max.z.0.simd_ge(q_min.z.0)
			& min.z.0.simd_le(q_max.z.0);
		hit.to_bitmask() as u8
	}

	/// Tests eight packed AABBs `(min, max)` against a ray `(origin, inv_dir, t_max)` using branchless 8-lane slab intervals.
	///
	/// Returns `(t_enter_lanes, hit_mask)` where bit `i` (`0..8`) of `hit_mask` is set when lane `i` intersects
	/// the ray within `[0.0, t_max]`. Callers should mask `hit_mask` with valid-lane bits before reading `t_enter_lanes`.
	#[inline]
	#[must_use]
	pub fn ray_slab_8wide(min: Self, max: Self, origin: Self, inv_dir: Self, t_max: f32) -> ([f32; 8], u8) {
		let t1 = (min - origin).mul_components(inv_dir);
		let t2 = (max - origin).mul_components(inv_dir);
		let tmin_v = t1.min(t2);
		let tmax_v = t1.max(t2);
		let t_enter = tmin_v.x.max(tmin_v.y).max(tmin_v.z).max(F32x8::ZERO);
		let t_exit = tmax_v.x.min(tmax_v.y).min(tmax_v.z).min(F32x8::splat(t_max));
		let mask = t_exit.cmp_ge_mask(t_enter).bitmask();
		if mask == 0 {
			return ([0.0; 8], 0);
		}
		(t_enter.to_array(), mask)
	}

	/// Tests eight packed AABBs `(min, max)` against a precomputed ray `(neg_orig_inv_dir, inv_dir, t_max)` using FMA slabs.
	#[inline]
	#[must_use]
	pub fn ray_slab_8wide_fma(
		min: Self,
		max: Self,
		neg_orig_inv_dir: Self,
		inv_dir: Self,
		t_max: f32,
	) -> ([f32; 8], u8) {
		let t1x = min.x.fma(inv_dir.x, neg_orig_inv_dir.x);
		let t1y = min.y.fma(inv_dir.y, neg_orig_inv_dir.y);
		let t1z = min.z.fma(inv_dir.z, neg_orig_inv_dir.z);
		let t2x = max.x.fma(inv_dir.x, neg_orig_inv_dir.x);
		let t2y = max.y.fma(inv_dir.y, neg_orig_inv_dir.y);
		let t2z = max.z.fma(inv_dir.z, neg_orig_inv_dir.z);
		let tmin_x = t1x.min(t2x);
		let tmin_y = t1y.min(t2y);
		let tmin_z = t1z.min(t2z);
		let tmax_x = t1x.max(t2x);
		let tmax_y = t1y.max(t2y);
		let tmax_z = t1z.max(t2z);
		let t_enter = tmin_x.max(tmin_y).max(tmin_z).max(F32x8::ZERO);
		let t_exit = tmax_x.min(tmax_y).min(tmax_z).min(F32x8::splat(t_max));
		let mask = t_exit.cmp_ge_mask(t_enter).bitmask();
		if mask == 0 {
			return ([0.0; 8], 0);
		}
		(t_enter.to_array(), mask)
	}

	/// Computes squared Euclidean distance from `point` to each of eight packed AABBs `(min, max)`.
	#[inline]
	#[must_use]
	pub fn aabb_distance_squared_8wide(min: Self, max: Self, point: Self) -> [f32; 8] {
		let d = (min - point).max(Self::ZERO).max(point - max);
		d.length_squared().to_array()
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

impl Add for Vec3x8 {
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

impl AddAssign for Vec3x8 {
	#[inline]
	fn add_assign(&mut self, rhs: Self) {
		self.x += rhs.x;
		self.y += rhs.y;
		self.z += rhs.z;
	}
}

impl Sub for Vec3x8 {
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

impl SubAssign for Vec3x8 {
	#[inline]
	fn sub_assign(&mut self, rhs: Self) {
		self.x -= rhs.x;
		self.y -= rhs.y;
		self.z -= rhs.z;
	}
}

impl Mul<F32x8> for Vec3x8 {
	type Output = Self;

	#[inline]
	fn mul(self, rhs: F32x8) -> Self {
		Self {
			x: self.x * rhs,
			y: self.y * rhs,
			z: self.z * rhs,
		}
	}
}

impl MulAssign<F32x8> for Vec3x8 {
	#[inline]
	fn mul_assign(&mut self, rhs: F32x8) {
		self.x *= rhs;
		self.y *= rhs;
		self.z *= rhs;
	}
}

impl Neg for Vec3x8 {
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
	fn vec3x8_round_trip_dot_and_cross() {
		let vs = core::array::from_fn(|i| Vec3::new(i as f32 + 1.0, (i as f32) * -0.5, 2.0 - i as f32));
		let ws = core::array::from_fn(|i| Vec3::new(-1.0 + i as f32, 3.0, (i as f32) * 0.25));
		let a = Vec3x8::from_vecs(vs);
		let b = Vec3x8::from_vecs(ws);
		assert_eq!(a.to_vecs(), vs);
		let dots = a.dot(b).to_array();
		let crosses = a.cross(b).to_vecs();
		for i in 0..8 {
			assert_eq!(dots[i].to_bits(), vs[i].dot(ws[i]).to_bits());
			assert_eq!(crosses[i], vs[i].cross(ws[i]));
		}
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

	#[test]
	fn mask32x4_and_f32x4_sqrt_fma_bit_identity() {
		let a = F32x4::new(4.0, 9.0, 16.0, 25.0);
		assert_eq!(a.sqrt().to_array(), [2.0, 3.0, 4.0, 5.0]);

		let b = F32x4::new(1.5, -2.25, 3.75, -0.125);
		let c = F32x4::new(-0.5, 4.0, 1.25, 2.0);
		let fma_res = a.fma(b, c).to_array();
		let a_arr = a.to_array();
		let b_arr = b.to_array();
		let c_arr = c.to_array();
		for i in 0..4 {
			assert_eq!(fma_res[i].to_bits(), crate::fma(a_arr[i], b_arr[i], c_arr[i]).to_bits());
		}

		let m_lt = a.cmp_lt_mask(F32x4::new(5.0, 9.0, 20.0, 10.0));
		assert_eq!(m_lt.bitmask(), 0b0101);
		assert!(m_lt.any() && !m_lt.all());
		assert_eq!((!m_lt).bitmask(), 0b1010);
		assert_eq!((m_lt & Mask32x4::from_bools([true, true, false, false])).bitmask(), 0b0001);
		assert_eq!((m_lt | Mask32x4::from_bools([false, true, false, false])).bitmask(), 0b0111);
		assert_eq!(F32x4::select_mask(m_lt, a, b).to_array(), [4.0, -2.25, 16.0, -0.125]);

		let vs = [
			Vec3::new(1.1, -2.3, 3.7),
			Vec3::new(-4.5, 5.25, 0.75),
			Vec3::new(0.125, 6.5, -7.25),
			Vec3::new(3.3, 4.4, 5.5),
		];
		let ws = [
			Vec3::new(2.2, 3.3, -4.4),
			Vec3::new(1.5, -2.5, 3.5),
			Vec3::new(8.0, 0.5, 1.25),
			Vec3::new(-1.1, 2.2, -3.3),
		];
		let dots = Vec3x4::from_vecs(vs).dot(Vec3x4::from_vecs(ws)).to_array();
		for i in 0..4 {
			assert_eq!(dots[i].to_bits(), vs[i].dot(ws[i]).to_bits());
		}
	}

	#[test]
	fn vec3x4_ray_slab_4wide_matches_scalar() {
		let aabbs = [
			crate::Aabb::new(Vec3::new(2.0, -1.0, -1.0), Vec3::new(4.0, 1.0, 1.0)),
			crate::Aabb::new(Vec3::new(-5.0, -1.0, -1.0), Vec3::new(-2.0, 1.0, 1.0)),
			crate::Aabb::new(Vec3::new(6.0, 2.0, 2.0), Vec3::new(8.0, 4.0, 4.0)),
			crate::Aabb::new(Vec3::new(-0.5, -0.5, -0.5), Vec3::new(0.5, 0.5, 0.5)),
		];
		let mins = Vec3x4::from_vecs(aabbs.map(|a| a.min));
		let maxs = Vec3x4::from_vecs(aabbs.map(|a| a.max));
		let origin = Vec3::new(0.0, 0.1, -0.2);
		let dir = Vec3::new(1.0, 0.15, 0.25).normalize();
		let inv_dir = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
		let t_max = 10.0_f32;
		let (t_enters, mask) =
			Vec3x4::ray_slab_4wide(mins, maxs, Vec3x4::splat(origin), Vec3x4::splat(inv_dir), t_max);

		let mut expected_mask = 0u8;
		for (i, aabb) in aabbs.iter().enumerate() {
			if let Some(expected_t) = aabb.test_ray_inv_fast(origin, inv_dir, t_max) {
				expected_mask |= 1 << i;
				assert_eq!(t_enters[i].to_bits(), expected_t.to_bits());
			}
		}
		assert_eq!(mask, expected_mask);
	}
}
