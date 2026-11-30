// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::Vec3;
use core::ops::{Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign};

/// Two-dimensional `f32` vector.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vec2 {
	/// X component.
	pub x: f32,
	/// Y component.
	pub y: f32,
}

impl Vec2 {
	/// Zero vector `(0.0, 0.0)`.
	pub const ZERO: Self = Self::new(0.0, 0.0);
	/// Unit vector `(1.0, 1.0)`.
	pub const ONE: Self = Self::new(1.0, 1.0);
	/// Unit X axis `(1.0, 0.0)`.
	pub const X: Self = Self::new(1.0, 0.0);
	/// Unit Y axis `(0.0, 1.0)`.
	pub const Y: Self = Self::new(0.0, 1.0);

	/// Creates a new `Vec2`.
	#[inline]
	#[must_use]
	pub const fn new(x: f32, y: f32) -> Self {
		Self { x, y }
	}

	/// Creates a `Vec2` with all components set to `v`.
	#[inline]
	#[must_use]
	pub const fn splat(v: f32) -> Self {
		Self { x: v, y: v }
	}

	/// Creates a `Vec2` from a 2-element array.
	#[inline]
	#[must_use]
	pub const fn from_array(a: [f32; 2]) -> Self {
		Self { x: a[0], y: a[1] }
	}

	/// Converts this vector into a 2-element array `[x, y]`.
	#[inline]
	#[must_use]
	pub const fn to_array(self) -> [f32; 2] {
		[self.x, self.y]
	}

	/// Computes the dot product of `self` and `other`.
	#[inline]
	#[must_use]
	pub fn dot(self, other: Self) -> f32 {
		crate::fma(self.x, other.x, self.y * other.y)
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

	/// Normalizes `self`, returning `Vec2::ZERO` if the vector is near-zero or non-finite.
	#[inline]
	#[must_use]
	pub fn normalize_or_zero(self) -> Self {
		let len_sq = self.length_squared();
		if len_sq > 1e-12 && len_sq.is_finite() {
			self * len_sq.sqrt().recip()
		} else {
			Self::ZERO
		}
	}

	/// Component-wise absolute value.
	#[inline]
	#[must_use]
	pub fn abs(self) -> Self {
		Self::new(self.x.abs(), self.y.abs())
	}

	/// Component-wise minimum.
	#[inline]
	#[must_use]
	pub fn min(self, other: Self) -> Self {
		Self::new(self.x.min(other.x), self.y.min(other.y))
	}

	/// Component-wise maximum.
	#[inline]
	#[must_use]
	pub fn max(self, other: Self) -> Self {
		Self::new(self.x.max(other.x), self.y.max(other.y))
	}

	/// Component-wise clamp between `min` and `max`.
	#[inline]
	#[must_use]
	pub fn clamp(self, min: Self, max: Self) -> Self {
		self.max(min).min(max)
	}

	/// Returns `true` if all components are finite.
	#[inline]
	#[must_use]
	pub fn is_finite(self) -> bool {
		self.x.is_finite() && self.y.is_finite()
	}

	/// Returns `true` if all components are within `max_abs_diff` of `other`.
	#[inline]
	#[must_use]
	pub fn abs_diff_eq(self, other: Self, max_abs_diff: f32) -> bool {
		(self.x - other.x).abs() <= max_abs_diff && (self.y - other.y).abs() <= max_abs_diff
	}

	/// Linearly interpolates between `self` and `other` by `t`.
	#[inline]
	#[must_use]
	pub fn lerp(self, other: Self, t: f32) -> Self {
		Self::new(
			crate::fma(other.x - self.x, t, self.x),
			crate::fma(other.y - self.y, t, self.y),
		)
	}

	/// Extends this `Vec2` into a `Vec3` with the given `z` component.
	#[inline]
	#[must_use]
	pub const fn extend(self, z: f32) -> Vec3 {
		Vec3::new(self.x, self.y, z)
	}
}

impl Add for Vec2 {
	type Output = Self;
	#[inline]
	fn add(self, rhs: Self) -> Self {
		Self::new(self.x + rhs.x, self.y + rhs.y)
	}
}

impl AddAssign for Vec2 {
	#[inline]
	fn add_assign(&mut self, rhs: Self) {
		self.x += rhs.x;
		self.y += rhs.y;
	}
}

impl Sub for Vec2 {
	type Output = Self;
	#[inline]
	fn sub(self, rhs: Self) -> Self {
		Self::new(self.x - rhs.x, self.y - rhs.y)
	}
}

impl SubAssign for Vec2 {
	#[inline]
	fn sub_assign(&mut self, rhs: Self) {
		self.x -= rhs.x;
		self.y -= rhs.y;
	}
}

impl Mul for Vec2 {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: Self) -> Self {
		Self::new(self.x * rhs.x, self.y * rhs.y)
	}
}

impl MulAssign for Vec2 {
	#[inline]
	fn mul_assign(&mut self, rhs: Self) {
		self.x *= rhs.x;
		self.y *= rhs.y;
	}
}

impl Mul<f32> for Vec2 {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: f32) -> Self {
		Self::new(self.x * rhs, self.y * rhs)
	}
}

impl Mul<Vec2> for f32 {
	type Output = Vec2;
	#[inline]
	fn mul(self, rhs: Vec2) -> Vec2 {
		Vec2::new(self * rhs.x, self * rhs.y)
	}
}

impl MulAssign<f32> for Vec2 {
	#[inline]
	fn mul_assign(&mut self, rhs: f32) {
		self.x *= rhs;
		self.y *= rhs;
	}
}

impl Div for Vec2 {
	type Output = Self;
	#[inline]
	fn div(self, rhs: Self) -> Self {
		Self::new(self.x / rhs.x, self.y / rhs.y)
	}
}

impl Div<f32> for Vec2 {
	type Output = Self;
	#[inline]
	fn div(self, rhs: f32) -> Self {
		Self::new(self.x / rhs, self.y / rhs)
	}
}

impl DivAssign<f32> for Vec2 {
	#[inline]
	fn div_assign(&mut self, rhs: f32) {
		self.x /= rhs;
		self.y /= rhs;
	}
}

impl Neg for Vec2 {
	type Output = Self;
	#[inline]
	fn neg(self) -> Self {
		Self::new(-self.x, -self.y)
	}
}

impl Index<usize> for Vec2 {
	type Output = f32;
	#[inline]
	fn index(&self, index: usize) -> &f32 {
		match index {
			0 => &self.x,
			1 => &self.y,
			_ => panic!("Vec2 index out of bounds: {index}"),
		}
	}
}

impl IndexMut<usize> for Vec2 {
	#[inline]
	fn index_mut(&mut self, index: usize) -> &mut f32 {
		match index {
			0 => &mut self.x,
			1 => &mut self.y,
			_ => panic!("Vec2 index out of bounds: {index}"),
		}
	}
}
