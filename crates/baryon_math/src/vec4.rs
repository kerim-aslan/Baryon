// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::Vec3;
use core::ops::{Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign};

/// Four-dimensional `f32` vector.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vec4 {
	/// X component.
	pub x: f32,
	/// Y component.
	pub y: f32,
	/// Z component.
	pub z: f32,
	/// W component.
	pub w: f32,
}

impl Vec4 {
	/// Zero vector `(0.0, 0.0, 0.0, 0.0)`.
	pub const ZERO: Self = Self::new(0.0, 0.0, 0.0, 0.0);
	/// Unit vector `(1.0, 1.0, 1.0, 1.0)`.
	pub const ONE: Self = Self::new(1.0, 1.0, 1.0, 1.0);
	/// Unit X axis.
	pub const X: Self = Self::new(1.0, 0.0, 0.0, 0.0);
	/// Unit Y axis.
	pub const Y: Self = Self::new(0.0, 1.0, 0.0, 0.0);
	/// Unit Z axis.
	pub const Z: Self = Self::new(0.0, 0.0, 1.0, 0.0);
	/// Unit W axis.
	pub const W: Self = Self::new(0.0, 0.0, 0.0, 1.0);

	/// Creates a new `Vec4`.
	#[inline]
	#[must_use]
	pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
		Self { x, y, z, w }
	}

	/// Creates a `Vec4` with all components set to `v`.
	#[inline]
	#[must_use]
	pub const fn splat(v: f32) -> Self {
		Self { x: v, y: v, z: v, w: v }
	}

	/// Creates a `Vec4` from a 4-element array.
	#[inline]
	#[must_use]
	pub const fn from_array(a: [f32; 4]) -> Self {
		Self {
			x: a[0],
			y: a[1],
			z: a[2],
			w: a[3],
		}
	}

	/// Converts this vector into a 4-element array `[x, y, z, w]`.
	#[inline]
	#[must_use]
	pub const fn to_array(self) -> [f32; 4] {
		[self.x, self.y, self.z, self.w]
	}

	/// Truncates this `Vec4` to a `Vec3` dropping `w`.
	#[inline]
	#[must_use]
	pub const fn truncate(self) -> Vec3 {
		Vec3::new(self.x, self.y, self.z)
	}

	/// Computes the dot product of `self` and `other`.
	#[inline]
	#[must_use]
	pub fn dot(self, other: Self) -> f32 {
		crate::fma(
			self.x,
			other.x,
			crate::fma(self.y, other.y, crate::fma(self.z, other.z, self.w * other.w)),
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

	/// Returns `true` if all components are finite.
	#[inline]
	#[must_use]
	pub fn is_finite(self) -> bool {
		self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
	}
}

impl Add for Vec4 {
	type Output = Self;
	#[inline]
	fn add(self, rhs: Self) -> Self {
		Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z, self.w + rhs.w)
	}
}

impl AddAssign for Vec4 {
	#[inline]
	fn add_assign(&mut self, rhs: Self) {
		self.x += rhs.x;
		self.y += rhs.y;
		self.z += rhs.z;
		self.w += rhs.w;
	}
}

impl Sub for Vec4 {
	type Output = Self;
	#[inline]
	fn sub(self, rhs: Self) -> Self {
		Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z, self.w - rhs.w)
	}
}

impl SubAssign for Vec4 {
	#[inline]
	fn sub_assign(&mut self, rhs: Self) {
		self.x -= rhs.x;
		self.y -= rhs.y;
		self.z -= rhs.z;
		self.w -= rhs.w;
	}
}

impl Mul for Vec4 {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: Self) -> Self {
		Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z, self.w * rhs.w)
	}
}

impl MulAssign for Vec4 {
	#[inline]
	fn mul_assign(&mut self, rhs: Self) {
		self.x *= rhs.x;
		self.y *= rhs.y;
		self.z *= rhs.z;
		self.w *= rhs.w;
	}
}

impl Mul<f32> for Vec4 {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: f32) -> Self {
		Self::new(self.x * rhs, self.y * rhs, self.z * rhs, self.w * rhs)
	}
}

impl Mul<Vec4> for f32 {
	type Output = Vec4;
	#[inline]
	fn mul(self, rhs: Vec4) -> Vec4 {
		Vec4::new(self * rhs.x, self * rhs.y, self * rhs.z, self * rhs.w)
	}
}

impl MulAssign<f32> for Vec4 {
	#[inline]
	fn mul_assign(&mut self, rhs: f32) {
		self.x *= rhs;
		self.y *= rhs;
		self.z *= rhs;
		self.w *= rhs;
	}
}

impl Div<f32> for Vec4 {
	type Output = Self;
	#[inline]
	fn div(self, rhs: f32) -> Self {
		Self::new(self.x / rhs, self.y / rhs, self.z / rhs, self.w / rhs)
	}
}

impl DivAssign<f32> for Vec4 {
	#[inline]
	fn div_assign(&mut self, rhs: f32) {
		self.x /= rhs;
		self.y /= rhs;
		self.z /= rhs;
		self.w /= rhs;
	}
}

impl Neg for Vec4 {
	type Output = Self;
	#[inline]
	fn neg(self) -> Self {
		Self::new(-self.x, -self.y, -self.z, -self.w)
	}
}

impl Index<usize> for Vec4 {
	type Output = f32;
	#[inline]
	fn index(&self, index: usize) -> &f32 {
		match index {
			0 => &self.x,
			1 => &self.y,
			2 => &self.z,
			3 => &self.w,
			_ => panic!("Vec4 index out of bounds: {index}"),
		}
	}
}

impl IndexMut<usize> for Vec4 {
	#[inline]
	fn index_mut(&mut self, index: usize) -> &mut f32 {
		match index {
			0 => &mut self.x,
			1 => &mut self.y,
			2 => &mut self.z,
			3 => &mut self.w,
			_ => panic!("Vec4 index out of bounds: {index}"),
		}
	}
}
