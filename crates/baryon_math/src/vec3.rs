// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::{Vec2, Vec4};
use core::ops::{Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign};

/// Three-dimensional `f32` vector.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vec3 {
	/// X component.
	pub x: f32,
	/// Y component.
	pub y: f32,
	/// Z component.
	pub z: f32,
}

impl Vec3 {
	/// Zero vector `(0.0, 0.0, 0.0)`.
	pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
	/// Unit vector `(1.0, 1.0, 1.0)`.
	pub const ONE: Self = Self::new(1.0, 1.0, 1.0);
	/// Unit X axis `(1.0, 0.0, 0.0)`.
	pub const X: Self = Self::new(1.0, 0.0, 0.0);
	/// Unit Y axis `(0.0, 1.0, 0.0)`.
	pub const Y: Self = Self::new(0.0, 1.0, 0.0);
	/// Unit Z axis `(0.0, 0.0, 1.0)`.
	pub const Z: Self = Self::new(0.0, 0.0, 1.0);
	/// Negative X axis `(-1.0, 0.0, 0.0)`.
	pub const NEG_X: Self = Self::new(-1.0, 0.0, 0.0);
	/// Negative Y axis `(0.0, -1.0, 0.0)`.
	pub const NEG_Y: Self = Self::new(0.0, -1.0, 0.0);
	/// Negative Z axis `(0.0, 0.0, -1.0)`.
	pub const NEG_Z: Self = Self::new(0.0, 0.0, -1.0);
	/// Vector with all components equal to `f32::MIN`.
	pub const MIN: Self = Self::splat(f32::MIN);
	/// Vector with all components equal to `f32::MAX`.
	pub const MAX: Self = Self::splat(f32::MAX);

	/// Creates a new `Vec3`.
	#[inline]
	#[must_use]
	pub const fn new(x: f32, y: f32, z: f32) -> Self {
		Self { x, y, z }
	}

	/// Creates a `Vec3` with all components set to `v`.
	#[inline]
	#[must_use]
	pub const fn splat(v: f32) -> Self {
		Self { x: v, y: v, z: v }
	}

	/// Creates a `Vec3` from a 3-element array.
	#[inline]
	#[must_use]
	pub const fn from_array(a: [f32; 3]) -> Self {
		Self {
			x: a[0],
			y: a[1],
			z: a[2],
		}
	}

	/// Converts this vector into a 3-element array `[x, y, z]`.
	#[inline]
	#[must_use]
	pub const fn to_array(self) -> [f32; 3] {
		[self.x, self.y, self.z]
	}

	/// Creates a `Vec3` from the first three elements of `slice`.
	///
	/// # Panics
	///
	/// Panics if `slice.len() < 3`.
	#[inline]
	#[must_use]
	pub const fn from_slice(slice: &[f32]) -> Self {
		Self {
			x: slice[0],
			y: slice[1],
			z: slice[2],
		}
	}

	/// Casts components to `f64` returning a [`DVec3`].
	#[inline]
	#[must_use]
	pub const fn as_dvec3(self) -> DVec3 {
		DVec3::new(self.x as f64, self.y as f64, self.z as f64)
	}

	/// Computes the dot product of `self` and `other`.
	#[inline]
	#[must_use]
	pub fn dot(self, other: Self) -> f32 {
		crate::fma(self.x, other.x, crate::fma(self.y, other.y, self.z * other.z))
	}
	/// Computes the cross product `self × other`.
	#[inline]
	#[must_use]
	pub fn cross(self, other: Self) -> Self {
		Self::new(
			self.y * other.z - self.z * other.y,
			self.z * other.x - self.x * other.z,
			self.x * other.y - self.y * other.x,
		)
	}

	/// Returns the squared Euclidean length.
	#[inline]
	#[must_use]
	pub fn length_squared(self) -> f32 {
		self.dot(self)
	}

	/// Returns the Euclidean length.
	#[inline]
	#[must_use]
	pub fn length(self) -> f32 {
		self.length_squared().sqrt()
	}

	/// Returns the squared distance between `self` and `other`.
	#[inline]
	#[must_use]
	pub fn distance_squared(self, other: Self) -> f32 {
		(self - other).length_squared()
	}

	/// Returns the Euclidean distance between `self` and `other`.
	#[inline]
	#[must_use]
	pub fn distance(self, other: Self) -> f32 {
		self.distance_squared(other).sqrt()
	}

	/// Normalizes `self` to unit length.
	#[inline]
	#[must_use]
	pub fn normalize(self) -> Self {
		let len = self.length();
		self / len
	}

	/// Normalizes `self`, returning `Vec3::ZERO` if the vector is near-zero or non-finite.
	#[inline]
	#[must_use]
	pub fn normalize_or_zero(self) -> Self {
		self.try_normalize().unwrap_or(Self::ZERO)
	}

	/// Normalizes `self`, returning `None` if zero-length or non-finite.
	#[inline]
	#[must_use]
	pub fn try_normalize(self) -> Option<Self> {
		if !self.is_finite() {
			return None;
		}
		let len_sq = self.length_squared();
		if len_sq > 1e-12 && len_sq.is_finite() {
			Some(self * len_sq.sqrt().recip())
		} else {
			None
		}
	}

	/// Returns `true` if `|length_squared - 1| <= 1e-4`.
	#[inline]
	#[must_use]
	pub fn is_normalized(self) -> bool {
		(self.length_squared() - 1.0).abs() <= 1e-4
	}

	/// Component-wise absolute value.
	#[inline]
	#[must_use]
	pub fn abs(self) -> Self {
		Self::new(self.x.abs(), self.y.abs(), self.z.abs())
	}

	/// Component-wise minimum.
	#[inline]
	#[must_use]
	pub fn min(self, other: Self) -> Self {
		Self::new(self.x.min(other.x), self.y.min(other.y), self.z.min(other.z))
	}

	/// Component-wise maximum.
	#[inline]
	#[must_use]
	pub fn max(self, other: Self) -> Self {
		Self::new(self.x.max(other.x), self.y.max(other.y), self.z.max(other.z))
	}

	/// Component-wise clamp between `min` and `max`.
	#[inline]
	#[must_use]
	pub fn clamp(self, min: Self, max: Self) -> Self {
		self.max(min).min(max)
	}

	/// Returns the smallest component of `self`.
	#[inline]
	#[must_use]
	pub fn min_element(self) -> f32 {
		self.x.min(self.y).min(self.z)
	}

	/// Returns the largest component of `self`.
	#[inline]
	#[must_use]
	pub fn max_element(self) -> f32 {
		self.x.max(self.y).max(self.z)
	}

	/// Returns the sum `x + y + z`.
	#[inline]
	#[must_use]
	pub fn element_sum(self) -> f32 {
		self.x + self.y + self.z
	}

	/// Returns `true` if all components are finite.
	#[inline]
	#[must_use]
	pub fn is_finite(self) -> bool {
		self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
	}

	/// Returns `true` if any component is `NaN`.
	#[inline]
	#[must_use]
	pub fn is_nan(self) -> bool {
		self.x.is_nan() || self.y.is_nan() || self.z.is_nan()
	}

	/// Returns `true` if all components are within `max_abs_diff` of `other`.
	#[inline]
	#[must_use]
	pub fn abs_diff_eq(self, other: Self, max_abs_diff: f32) -> bool {
		(self.x - other.x).abs() <= max_abs_diff
			&& (self.y - other.y).abs() <= max_abs_diff
			&& (self.z - other.z).abs() <= max_abs_diff
	}

	/// Linearly interpolates between `self` and `other` by `t`.
	#[inline]
	#[must_use]
	pub fn lerp(self, other: Self, t: f32) -> Self {
		Self::new(
			crate::fma(other.x - self.x, t, self.x),
			crate::fma(other.y - self.y, t, self.y),
			crate::fma(other.z - self.z, t, self.z),
		)
	}

	/// Extends this `Vec3` into a `Vec4` with the given `w` component.
	#[inline]
	#[must_use]
	pub const fn extend(self, w: f32) -> Vec4 {
		Vec4::new(self.x, self.y, self.z, w)
	}

	/// Truncates this `Vec3` to a `Vec2` dropping `z`.
	#[inline]
	#[must_use]
	pub const fn truncate(self) -> Vec2 {
		Vec2::new(self.x, self.y)
	}

	/// Promotes this `Vec3` into a 16-byte SIMD-aligned [`Vec3A`].
	#[inline]
	#[must_use]
	pub const fn into_vec3a(self) -> Vec3A {
		Vec3A::from_vec3(self)
	}

	/// Extracts a [`Vec3`] from a 16-byte SIMD-aligned [`Vec3A`].
	#[inline]
	#[must_use]
	pub fn from_vec3a(v: Vec3A) -> Self {
		v.to_vec3()
	}

	/// Computes a deterministic pair of unit vectors orthogonal to `self` (assuming `self` is unit length).
	#[inline]
	#[must_use]
	pub fn any_orthonormal_pair(self) -> (Self, Self) {
		let sign = if self.z >= 0.0 { 1.0 } else { -1.0 };
		let a = -1.0 / (sign + self.z);
		let b = self.x * self.y * a;
		let t1 = Self::new(crate::fma(self.x * self.x * a, sign, 1.0), sign * b, -sign * self.x);
		let t2 = Self::new(b, crate::fma(self.y, self.y * a, sign), -self.y);
		(t1, t2)
	}
}

impl Add for Vec3 {
	type Output = Self;
	#[inline]
	fn add(self, rhs: Self) -> Self {
		Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
	}
}

impl AddAssign for Vec3 {
	#[inline]
	fn add_assign(&mut self, rhs: Self) {
		self.x += rhs.x;
		self.y += rhs.y;
		self.z += rhs.z;
	}
}

impl Sub for Vec3 {
	type Output = Self;
	#[inline]
	fn sub(self, rhs: Self) -> Self {
		Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
	}
}

impl SubAssign for Vec3 {
	#[inline]
	fn sub_assign(&mut self, rhs: Self) {
		self.x -= rhs.x;
		self.y -= rhs.y;
		self.z -= rhs.z;
	}
}

impl Mul for Vec3 {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: Self) -> Self {
		Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
	}
}

impl MulAssign for Vec3 {
	#[inline]
	fn mul_assign(&mut self, rhs: Self) {
		self.x *= rhs.x;
		self.y *= rhs.y;
		self.z *= rhs.z;
	}
}

impl Mul<f32> for Vec3 {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: f32) -> Self {
		Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
	}
}

impl Mul<Vec3> for f32 {
	type Output = Vec3;
	#[inline]
	fn mul(self, rhs: Vec3) -> Vec3 {
		Vec3::new(self * rhs.x, self * rhs.y, self * rhs.z)
	}
}

impl MulAssign<f32> for Vec3 {
	#[inline]
	fn mul_assign(&mut self, rhs: f32) {
		self.x *= rhs;
		self.y *= rhs;
		self.z *= rhs;
	}
}

impl Div for Vec3 {
	type Output = Self;
	#[inline]
	fn div(self, rhs: Self) -> Self {
		Self::new(self.x / rhs.x, self.y / rhs.y, self.z / rhs.z)
	}
}

impl Div<f32> for Vec3 {
	type Output = Self;
	#[inline]
	fn div(self, rhs: f32) -> Self {
		Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
	}
}

impl DivAssign<f32> for Vec3 {
	#[inline]
	fn div_assign(&mut self, rhs: f32) {
		self.x /= rhs;
		self.y /= rhs;
		self.z /= rhs;
	}
}

impl Neg for Vec3 {
	type Output = Self;
	#[inline]
	fn neg(self) -> Self {
		Self::new(-self.x, -self.y, -self.z)
	}
}

impl Index<usize> for Vec3 {
	type Output = f32;
	#[inline]
	fn index(&self, index: usize) -> &f32 {
		match index {
			0 => &self.x,
			1 => &self.y,
			2 => &self.z,
			_ => panic!("Vec3 index out of bounds: {index}"),
		}
	}
}

impl IndexMut<usize> for Vec3 {
	#[inline]
	fn index_mut(&mut self, index: usize) -> &mut f32 {
		match index {
			0 => &mut self.x,
			1 => &mut self.y,
			2 => &mut self.z,
			_ => panic!("Vec3 index out of bounds: {index}"),
		}
	}
}

/// Three-dimensional `f64` vector for high-precision rotational and gyroscopic math.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DVec3 {
	/// X component.
	pub x: f64,
	/// Y component.
	pub y: f64,
	/// Z component.
	pub z: f64,
}

impl DVec3 {
	/// Zero vector `(0.0, 0.0, 0.0)`.
	pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
	/// Unit vector `(1.0, 1.0, 1.0)`.
	pub const ONE: Self = Self::new(1.0, 1.0, 1.0);
	/// Unit X axis.
	pub const X: Self = Self::new(1.0, 0.0, 0.0);
	/// Unit Y axis.
	pub const Y: Self = Self::new(0.0, 1.0, 0.0);
	/// Unit Z axis.
	pub const Z: Self = Self::new(0.0, 0.0, 1.0);

	/// Creates a new `DVec3`.
	#[inline]
	#[must_use]
	pub const fn new(x: f64, y: f64, z: f64) -> Self {
		Self { x, y, z }
	}

	/// Creates a `DVec3` with all components set to `v`.
	#[inline]
	#[must_use]
	pub const fn splat(v: f64) -> Self {
		Self { x: v, y: v, z: v }
	}

	/// Converts to single-precision [`Vec3`].
	#[inline]
	#[must_use]
	pub const fn as_vec3(self) -> Vec3 {
		Vec3::new(self.x as f32, self.y as f32, self.z as f32)
	}

	/// Computes the dot product of `self` and `other`.
	#[inline]
	#[must_use]
	pub fn dot(self, other: Self) -> f64 {
		crate::fma_f64(self.x, other.x, crate::fma_f64(self.y, other.y, self.z * other.z))
	}

	/// Computes the cross product `self × other`.
	#[inline]
	#[must_use]
	pub fn cross(self, other: Self) -> Self {
		Self::new(
			self.y * other.z - self.z * other.y,
			self.z * other.x - self.x * other.z,
			self.x * other.y - self.y * other.x,
		)
	}

	/// Returns the squared Euclidean length.
	#[inline]
	#[must_use]
	pub fn length_squared(self) -> f64 {
		self.dot(self)
	}

	/// Returns the Euclidean length.
	#[inline]
	#[must_use]
	pub fn length(self) -> f64 {
		self.length_squared().sqrt()
	}

	/// Normalizes `self` to unit length.
	#[inline]
	#[must_use]
	pub fn normalize(self) -> Self {
		let len = self.length();
		self / len
	}

	/// Normalizes `self`, returning `DVec3::ZERO` if near-zero or non-finite.
	#[inline]
	#[must_use]
	pub fn normalize_or_zero(self) -> Self {
		let len_sq = self.length_squared();
		if len_sq > 1e-24 && len_sq.is_finite() {
			self * len_sq.sqrt().recip()
		} else {
			Self::ZERO
		}
	}

	/// Returns `true` if all components are finite.
	#[inline]
	#[must_use]
	pub fn is_finite(self) -> bool {
		self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
	}
}

impl Add for DVec3 {
	type Output = Self;
	#[inline]
	fn add(self, rhs: Self) -> Self {
		Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
	}
}

impl AddAssign for DVec3 {
	#[inline]
	fn add_assign(&mut self, rhs: Self) {
		self.x += rhs.x;
		self.y += rhs.y;
		self.z += rhs.z;
	}
}

impl Sub for DVec3 {
	type Output = Self;
	#[inline]
	fn sub(self, rhs: Self) -> Self {
		Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
	}
}

impl SubAssign for DVec3 {
	#[inline]
	fn sub_assign(&mut self, rhs: Self) {
		self.x -= rhs.x;
		self.y -= rhs.y;
		self.z -= rhs.z;
	}
}

impl Mul for DVec3 {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: Self) -> Self {
		Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
	}
}

impl MulAssign for DVec3 {
	#[inline]
	fn mul_assign(&mut self, rhs: Self) {
		self.x *= rhs.x;
		self.y *= rhs.y;
		self.z *= rhs.z;
	}
}

impl Mul<f64> for DVec3 {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: f64) -> Self {
		Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
	}
}

impl Mul<DVec3> for f64 {
	type Output = DVec3;
	#[inline]
	fn mul(self, rhs: DVec3) -> DVec3 {
		DVec3::new(self * rhs.x, self * rhs.y, self * rhs.z)
	}
}

impl MulAssign<f64> for DVec3 {
	#[inline]
	fn mul_assign(&mut self, rhs: f64) {
		self.x *= rhs;
		self.y *= rhs;
		self.z *= rhs;
	}
}

impl Div<f64> for DVec3 {
	type Output = Self;
	#[inline]
	fn div(self, rhs: f64) -> Self {
		Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
	}
}

impl DivAssign<f64> for DVec3 {
	#[inline]
	fn div_assign(&mut self, rhs: f64) {
		self.x /= rhs;
		self.y /= rhs;
		self.z /= rhs;
	}
}

impl Neg for DVec3 {
	type Output = Self;
	#[inline]
	fn neg(self) -> Self {
		Self::new(-self.x, -self.y, -self.z)
	}
}

/// 16-byte aligned 3D `f32` vector for hot SIMD math (4th lane kept `0.0`).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct Vec3A(
	#[cfg(feature = "wide_simd")] wide::f32x4,
	#[cfg(not(feature = "wide_simd"))] [f32; 4],
);

impl Default for Vec3A {
	#[inline]
	fn default() -> Self {
		Self::ZERO
	}
}

impl PartialEq for Vec3A {
	#[inline]
	fn eq(&self, other: &Self) -> bool {
		self.to_array() == other.to_array()
	}
}

#[cfg(feature = "serde")]
impl serde::Serialize for Vec3A {
	#[inline]
	fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
		self.to_array().serialize(serializer)
	}
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Vec3A {
	#[inline]
	fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
		let arr = <[f32; 3] as serde::Deserialize>::deserialize(deserializer)?;
		Ok(Self::from_array(arr))
	}
}

impl From<Vec3> for Vec3A {
	#[inline]
	fn from(v: Vec3) -> Self {
		Self::from_vec3(v)
	}
}

impl From<Vec3A> for Vec3 {
	#[inline]
	fn from(v: Vec3A) -> Self {
		v.to_vec3()
	}
}

impl Vec3A {
	/// Zero vector `(0.0, 0.0, 0.0)`.
	pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
	/// Unit vector `(1.0, 1.0, 1.0)`.
	pub const ONE: Self = Self::new(1.0, 1.0, 1.0);
	/// Unit X axis `(1.0, 0.0, 0.0)`.
	pub const X: Self = Self::new(1.0, 0.0, 0.0);
	/// Unit Y axis `(0.0, 1.0, 0.0)`.
	pub const Y: Self = Self::new(0.0, 1.0, 0.0);
	/// Unit Z axis `(0.0, 0.0, 1.0)`.
	pub const Z: Self = Self::new(0.0, 0.0, 1.0);
	/// Negative X axis `(-1.0, 0.0, 0.0)`.
	pub const NEG_X: Self = Self::new(-1.0, 0.0, 0.0);
	/// Negative Y axis `(0.0, -1.0, 0.0)`.
	pub const NEG_Y: Self = Self::new(0.0, -1.0, 0.0);
	/// Negative Z axis `(0.0, 0.0, -1.0)`.
	pub const NEG_Z: Self = Self::new(0.0, 0.0, -1.0);

	/// Creates a new `Vec3A`.
	#[inline]
	#[must_use]
	pub const fn new(x: f32, y: f32, z: f32) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(wide::f32x4::new([x, y, z, 0.0]))
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self([x, y, z, 0.0])
		}
	}

	/// Creates a `Vec3A` with all three components set to `v`.
	#[inline]
	#[must_use]
	pub const fn splat(v: f32) -> Self {
		Self::new(v, v, v)
	}

	/// Constructs a `Vec3A` from a compact [`Vec3`].
	#[inline]
	#[must_use]
	pub const fn from_vec3(v: Vec3) -> Self {
		Self::new(v.x, v.y, v.z)
	}

	/// Extracts a compact [`Vec3`] from `self`.
	#[inline]
	#[must_use]
	pub fn to_vec3(self) -> Vec3 {
		let a = self.to_array();
		Vec3::new(a[0], a[1], a[2])
	}

	/// Creates a `Vec3A` from `[x, y, z]`.
	#[inline]
	#[must_use]
	pub const fn from_array(a: [f32; 3]) -> Self {
		Self::new(a[0], a[1], a[2])
	}

	/// Converts this vector into `[x, y, z]`.
	#[inline]
	#[must_use]
	pub fn to_array(self) -> [f32; 3] {
		#[cfg(feature = "wide_simd")]
		{
			let a = self.0.to_array();
			[a[0], a[1], a[2]]
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			[self.0[0], self.0[1], self.0[2]]
		}
	}

	/// Returns the X component.
	#[inline]
	#[must_use]
	pub fn x(self) -> f32 {
		self.to_array()[0]
	}

	/// Returns the Y component.
	#[inline]
	#[must_use]
	pub fn y(self) -> f32 {
		self.to_array()[1]
	}

	/// Returns the Z component.
	#[inline]
	#[must_use]
	pub fn z(self) -> f32 {
		self.to_array()[2]
	}

	/// Computes the dot product of `self` and `other`.
	#[inline]
	#[must_use]
	pub fn dot(self, other: Self) -> f32 {
		#[cfg(feature = "wide_simd")]
		{
			let p = (self.0 * other.0).to_array();
			crate::fma(p[0], 1.0, p[1] + p[2])
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			crate::fma(
				self.0[0],
				other.0[0],
				crate::fma(self.0[1], other.0[1], self.0[2] * other.0[2]),
			)
		}
	}

	/// Computes the cross product `self × other`.
	#[inline]
	#[must_use]
	pub fn cross(self, other: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			let a = self.0.to_array();
			let b = other.0.to_array();
			let lhs = wide::f32x4::new([a[1], a[2], a[0], 0.0]) * wide::f32x4::new([b[2], b[0], b[1], 0.0]);
			let rhs = wide::f32x4::new([a[2], a[0], a[1], 0.0]) * wide::f32x4::new([b[1], b[2], b[0], 0.0]);
			Self(lhs - rhs)
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self::new(
				self.0[1] * other.0[2] - self.0[2] * other.0[1],
				self.0[2] * other.0[0] - self.0[0] * other.0[2],
				self.0[0] * other.0[1] - self.0[1] * other.0[0],
			)
		}
	}

	/// Returns the squared Euclidean length.
	#[inline]
	#[must_use]
	pub fn length_squared(self) -> f32 {
		self.dot(self)
	}

	/// Returns the Euclidean length.
	#[inline]
	#[must_use]
	pub fn length(self) -> f32 {
		self.length_squared().sqrt()
	}

	/// Normalizes `self` to unit length.
	#[inline]
	#[must_use]
	pub fn normalize(self) -> Self {
		self / self.length()
	}

	/// Normalizes `self`, returning `Vec3A::ZERO` if near-zero or non-finite.
	#[inline]
	#[must_use]
	pub fn normalize_or_zero(self) -> Self {
		self.try_normalize().unwrap_or(Self::ZERO)
	}

	/// Normalizes `self`, returning `None` if zero-length or non-finite.
	#[inline]
	#[must_use]
	pub fn try_normalize(self) -> Option<Self> {
		if !self.is_finite() {
			return None;
		}
		let len_sq = self.length_squared();
		if len_sq > 1e-12 && len_sq.is_finite() {
			Some(self * len_sq.sqrt().recip())
		} else {
			None
		}
	}

	/// Component-wise absolute value.
	#[inline]
	#[must_use]
	pub fn abs(self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0.abs())
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self::new(self.0[0].abs(), self.0[1].abs(), self.0[2].abs())
		}
	}

	/// Component-wise minimum.
	#[inline]
	#[must_use]
	pub fn min(self, other: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0.min(other.0))
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self::new(
				self.0[0].min(other.0[0]),
				self.0[1].min(other.0[1]),
				self.0[2].min(other.0[2]),
			)
		}
	}

	/// Component-wise maximum.
	#[inline]
	#[must_use]
	pub fn max(self, other: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0.max(other.0))
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self::new(
				self.0[0].max(other.0[0]),
				self.0[1].max(other.0[1]),
				self.0[2].max(other.0[2]),
			)
		}
	}

	/// Component-wise clamp between `min` and `max`.
	#[inline]
	#[must_use]
	pub fn clamp(self, min: Self, max: Self) -> Self {
		self.max(min).min(max)
	}

	/// Returns `true` if all three components are finite.
	#[inline]
	#[must_use]
	pub fn is_finite(self) -> bool {
		let a = self.to_array();
		a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
	}
}

impl Add for Vec3A {
	type Output = Self;
	#[inline]
	fn add(self, rhs: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0 + rhs.0)
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self::new(self.0[0] + rhs.0[0], self.0[1] + rhs.0[1], self.0[2] + rhs.0[2])
		}
	}
}

impl AddAssign for Vec3A {
	#[inline]
	fn add_assign(&mut self, rhs: Self) {
		*self = *self + rhs;
	}
}

impl Sub for Vec3A {
	type Output = Self;
	#[inline]
	fn sub(self, rhs: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0 - rhs.0)
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self::new(self.0[0] - rhs.0[0], self.0[1] - rhs.0[1], self.0[2] - rhs.0[2])
		}
	}
}

impl SubAssign for Vec3A {
	#[inline]
	fn sub_assign(&mut self, rhs: Self) {
		*self = *self - rhs;
	}
}

impl Mul for Vec3A {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0 * rhs.0)
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self::new(self.0[0] * rhs.0[0], self.0[1] * rhs.0[1], self.0[2] * rhs.0[2])
		}
	}
}

impl MulAssign for Vec3A {
	#[inline]
	fn mul_assign(&mut self, rhs: Self) {
		*self = *self * rhs;
	}
}

impl Mul<f32> for Vec3A {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: f32) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(self.0 * wide::f32x4::splat(rhs))
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self::new(self.0[0] * rhs, self.0[1] * rhs, self.0[2] * rhs)
		}
	}
}

impl Mul<Vec3A> for f32 {
	type Output = Vec3A;
	#[inline]
	fn mul(self, rhs: Vec3A) -> Vec3A {
		rhs * self
	}
}

impl MulAssign<f32> for Vec3A {
	#[inline]
	fn mul_assign(&mut self, rhs: f32) {
		*self = *self * rhs;
	}
}

impl Div<f32> for Vec3A {
	type Output = Self;
	#[inline]
	fn div(self, rhs: f32) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			let s = wide::f32x4::new([rhs, rhs, rhs, 1.0]);
			Self(self.0 / s)
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self::new(self.0[0] / rhs, self.0[1] / rhs, self.0[2] / rhs)
		}
	}
}

impl Neg for Vec3A {
	type Output = Self;
	#[inline]
	fn neg(self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			Self(wide::f32x4::new([-0.0, -0.0, -0.0, 0.0]).flip_signs(self.0))
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self::new(-self.0[0], -self.0[1], -self.0[2])
		}
	}
}
