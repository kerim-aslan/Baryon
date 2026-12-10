// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::{DVec3, Quat, Vec3};
use core::ops::{Add, Mul, Sub};

/// Column-major 3x3 `f32` matrix.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Mat3 {
	/// First column.
	pub x_axis: Vec3,
	/// Second column.
	pub y_axis: Vec3,
	/// Third column.
	pub z_axis: Vec3,
}

impl Default for Mat3 {
	#[inline]
	fn default() -> Self {
		Self::IDENTITY
	}
}

impl Mat3 {
	/// Zero matrix.
	pub const ZERO: Self = Self {
		x_axis: Vec3::ZERO,
		y_axis: Vec3::ZERO,
		z_axis: Vec3::ZERO,
	};

	/// 3x3 identity matrix.
	pub const IDENTITY: Self = Self {
		x_axis: Vec3::X,
		y_axis: Vec3::Y,
		z_axis: Vec3::Z,
	};

	/// Constructs a `Mat3` from three column vectors.
	#[inline]
	#[must_use]
	pub const fn from_cols(x_axis: Vec3, y_axis: Vec3, z_axis: Vec3) -> Self {
		Self { x_axis, y_axis, z_axis }
	}

	/// Constructs a diagonal `Mat3`.
	#[inline]
	#[must_use]
	pub const fn from_diagonal(diag: Vec3) -> Self {
		Self {
			x_axis: Vec3::new(diag.x, 0.0, 0.0),
			y_axis: Vec3::new(0.0, diag.y, 0.0),
			z_axis: Vec3::new(0.0, 0.0, diag.z),
		}
	}

	/// Constructs a rotation matrix from a unit quaternion.
	#[inline]
	#[must_use]
	pub fn from_quat(q: Quat) -> Self {
		let x2 = q.x + q.x;
		let y2 = q.y + q.y;
		let z2 = q.z + q.z;
		let xx = q.x * x2;
		let xy = q.x * y2;
		let xz = q.x * z2;
		let yy = q.y * y2;
		let yz = q.y * z2;
		let zz = q.z * z2;
		let wx = q.w * x2;
		let wy = q.w * y2;
		let wz = q.w * z2;

		Self::from_cols(
			Vec3::new(1.0 - (yy + zz), xy + wz, xz - wy),
			Vec3::new(xy - wz, 1.0 - (xx + zz), yz + wx),
			Vec3::new(xz + wy, yz - wx, 1.0 - (xx + yy)),
		)
	}

	/// Constructs a `Mat3` from a column-major 9-element array.
	#[inline]
	#[must_use]
	pub const fn from_cols_array(m: [f32; 9]) -> Self {
		Self::from_cols(
			Vec3::new(m[0], m[1], m[2]),
			Vec3::new(m[3], m[4], m[5]),
			Vec3::new(m[6], m[7], m[8]),
		)
	}

	/// Constructs a `Mat3` from a 3x3 column-major 2D array.
	#[inline]
	#[must_use]
	pub const fn from_cols_array_2d(m: [[f32; 3]; 3]) -> Self {
		Self::from_cols(Vec3::from_array(m[0]), Vec3::from_array(m[1]), Vec3::from_array(m[2]))
	}

	/// Converts this matrix into a column-major 9-element array.
	#[inline]
	#[must_use]
	pub const fn to_cols_array(&self) -> [f32; 9] {
		[
			self.x_axis.x,
			self.x_axis.y,
			self.x_axis.z,
			self.y_axis.x,
			self.y_axis.y,
			self.y_axis.z,
			self.z_axis.x,
			self.z_axis.y,
			self.z_axis.z,
		]
	}

	/// Casts components to `f64` returning a [`DMat3`].
	#[inline]
	#[must_use]
	pub const fn as_dmat3(&self) -> DMat3 {
		DMat3::from_cols(self.x_axis.as_dvec3(), self.y_axis.as_dvec3(), self.z_axis.as_dvec3())
	}

	/// Returns the transpose of this matrix.
	#[inline]
	#[must_use]
	pub const fn transpose(&self) -> Self {
		Self::from_cols(
			Vec3::new(self.x_axis.x, self.y_axis.x, self.z_axis.x),
			Vec3::new(self.x_axis.y, self.y_axis.y, self.z_axis.y),
			Vec3::new(self.x_axis.z, self.y_axis.z, self.z_axis.z),
		)
	}

	/// Computes the determinant `det(M)`.
	#[inline]
	#[must_use]
	pub fn determinant(&self) -> f32 {
		self.x_axis.dot(self.y_axis.cross(self.z_axis))
	}

	/// Computes the matrix inverse `M^-1` (unchecked; prefer [`crate::try_inverse_mat3`] on untrusted inputs).
	#[inline]
	#[must_use]
	pub fn inverse(&self) -> Self {
		let tmp0 = self.y_axis.cross(self.z_axis);
		let tmp1 = self.z_axis.cross(self.x_axis);
		let tmp2 = self.x_axis.cross(self.y_axis);
		let det = self.z_axis.dot(tmp2);
		let inv_det = det.recip();
		Self::from_cols(tmp0 * inv_det, tmp1 * inv_det, tmp2 * inv_det).transpose()
	}

	/// Returns column `index` (`0`, `1`, or `2`).
	///
	/// # Panics
	///
	/// Panics if `index >= 3`.
	#[inline]
	#[must_use]
	pub const fn col(&self, index: usize) -> Vec3 {
		match index {
			0 => self.x_axis,
			1 => self.y_axis,
			2 => self.z_axis,
			_ => panic!("Mat3 column index out of bounds"),
		}
	}

	/// Returns a mutable reference to column `index` (`0`, `1`, or `2`).
	///
	/// # Panics
	///
	/// Panics if `index >= 3`.
	#[inline]
	pub const fn col_mut(&mut self, index: usize) -> &mut Vec3 {
		match index {
			0 => &mut self.x_axis,
			1 => &mut self.y_axis,
			2 => &mut self.z_axis,
			_ => panic!("Mat3 column index out of bounds"),
		}
	}

	/// Returns row `index` (`0`, `1`, or `2`).
	///
	/// # Panics
	///
	/// Panics if `index >= 3`.
	#[inline]
	#[must_use]
	pub const fn row(&self, index: usize) -> Vec3 {
		match index {
			0 => Vec3::new(self.x_axis.x, self.y_axis.x, self.z_axis.x),
			1 => Vec3::new(self.x_axis.y, self.y_axis.y, self.z_axis.y),
			2 => Vec3::new(self.x_axis.z, self.y_axis.z, self.z_axis.z),
			_ => panic!("Mat3 row index out of bounds"),
		}
	}

	/// Element-wise absolute value.
	#[inline]
	#[must_use]
	pub fn abs(&self) -> Self {
		Self::from_cols(self.x_axis.abs(), self.y_axis.abs(), self.z_axis.abs())
	}

	/// Returns `true` if all entries are finite.
	#[inline]
	#[must_use]
	pub fn is_finite(&self) -> bool {
		self.x_axis.is_finite() && self.y_axis.is_finite() && self.z_axis.is_finite()
	}

	/// Multiplies `self` by column vector `rhs`.
	#[inline]
	#[must_use]
	pub fn mul_vec3(&self, rhs: Vec3) -> Vec3 {
		self.x_axis * rhs.x + self.y_axis * rhs.y + self.z_axis * rhs.z
	}
}

impl Mul for Mat3 {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: Self) -> Self {
		Self::from_cols(
			self.mul_vec3(rhs.x_axis),
			self.mul_vec3(rhs.y_axis),
			self.mul_vec3(rhs.z_axis),
		)
	}
}

impl Mul<Vec3> for Mat3 {
	type Output = Vec3;
	#[inline]
	fn mul(self, rhs: Vec3) -> Vec3 {
		self.mul_vec3(rhs)
	}
}

impl Mul<f32> for Mat3 {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: f32) -> Self {
		Self::from_cols(self.x_axis * rhs, self.y_axis * rhs, self.z_axis * rhs)
	}
}

impl Add for Mat3 {
	type Output = Self;
	#[inline]
	fn add(self, rhs: Self) -> Self {
		Self::from_cols(
			self.x_axis + rhs.x_axis,
			self.y_axis + rhs.y_axis,
			self.z_axis + rhs.z_axis,
		)
	}
}

impl Sub for Mat3 {
	type Output = Self;
	#[inline]
	fn sub(self, rhs: Self) -> Self {
		Self::from_cols(
			self.x_axis - rhs.x_axis,
			self.y_axis - rhs.y_axis,
			self.z_axis - rhs.z_axis,
		)
	}
}

/// Column-major 3x3 `f64` matrix for high-precision inertia and gyroscopic calculations.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DMat3 {
	/// First column.
	pub x_axis: DVec3,
	/// Second column.
	pub y_axis: DVec3,
	/// Third column.
	pub z_axis: DVec3,
}

impl Default for DMat3 {
	#[inline]
	fn default() -> Self {
		Self::IDENTITY
	}
}

impl DMat3 {
	/// Zero matrix.
	pub const ZERO: Self = Self {
		x_axis: DVec3::ZERO,
		y_axis: DVec3::ZERO,
		z_axis: DVec3::ZERO,
	};

	/// 3x3 identity matrix.
	pub const IDENTITY: Self = Self {
		x_axis: DVec3::X,
		y_axis: DVec3::Y,
		z_axis: DVec3::Z,
	};

	/// Constructs a `DMat3` from three column vectors.
	#[inline]
	#[must_use]
	pub const fn from_cols(x_axis: DVec3, y_axis: DVec3, z_axis: DVec3) -> Self {
		Self { x_axis, y_axis, z_axis }
	}

	/// Constructs a diagonal `DMat3`.
	#[inline]
	#[must_use]
	pub const fn from_diagonal(diag: DVec3) -> Self {
		Self {
			x_axis: DVec3::new(diag.x, 0.0, 0.0),
			y_axis: DVec3::new(0.0, diag.y, 0.0),
			z_axis: DVec3::new(0.0, 0.0, diag.z),
		}
	}

	/// Converts to single-precision [`Mat3`].
	#[inline]
	#[must_use]
	pub const fn as_mat3(&self) -> Mat3 {
		Mat3::from_cols(self.x_axis.as_vec3(), self.y_axis.as_vec3(), self.z_axis.as_vec3())
	}

	/// Returns the transpose of this matrix.
	#[inline]
	#[must_use]
	pub const fn transpose(&self) -> Self {
		Self::from_cols(
			DVec3::new(self.x_axis.x, self.y_axis.x, self.z_axis.x),
			DVec3::new(self.x_axis.y, self.y_axis.y, self.z_axis.y),
			DVec3::new(self.x_axis.z, self.y_axis.z, self.z_axis.z),
		)
	}

	/// Computes the determinant `det(M)`.
	#[inline]
	#[must_use]
	pub fn determinant(&self) -> f64 {
		self.x_axis.dot(self.y_axis.cross(self.z_axis))
	}

	/// Computes the matrix inverse `M^-1`.
	#[inline]
	#[must_use]
	pub fn inverse(&self) -> Self {
		let tmp0 = self.y_axis.cross(self.z_axis);
		let tmp1 = self.z_axis.cross(self.x_axis);
		let tmp2 = self.x_axis.cross(self.y_axis);
		let det = self.z_axis.dot(tmp2);
		let inv_det = det.recip();
		Self::from_cols(tmp0 * inv_det, tmp1 * inv_det, tmp2 * inv_det).transpose()
	}

	/// Returns `true` if all entries are finite.
	#[inline]
	#[must_use]
	pub fn is_finite(&self) -> bool {
		self.x_axis.is_finite() && self.y_axis.is_finite() && self.z_axis.is_finite()
	}

	/// Multiplies `self` by column vector `rhs`.
	#[inline]
	#[must_use]
	pub fn mul_vec3(&self, rhs: DVec3) -> DVec3 {
		self.x_axis * rhs.x + self.y_axis * rhs.y + self.z_axis * rhs.z
	}
}

impl Mul for DMat3 {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: Self) -> Self {
		Self::from_cols(
			self.mul_vec3(rhs.x_axis),
			self.mul_vec3(rhs.y_axis),
			self.mul_vec3(rhs.z_axis),
		)
	}
}

impl Mul<DVec3> for DMat3 {
	type Output = DVec3;
	#[inline]
	fn mul(self, rhs: DVec3) -> DVec3 {
		self.mul_vec3(rhs)
	}
}

impl Mul<f64> for DMat3 {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: f64) -> Self {
		Self::from_cols(self.x_axis * rhs, self.y_axis * rhs, self.z_axis * rhs)
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::Quat;

	#[test]
	fn mat3_rotation_transpose_inverse_and_determinant() {
		let q = Quat::from_rotation_y(0.6) * Quat::from_rotation_x(-0.3);
		let r = Mat3::from_quat(q);
		assert!((r.determinant() - 1.0).abs() < 1e-5);
		let id = r * r.transpose();
		assert!((id.x_axis - Vec3::X).length() < 1e-5);
		assert!((id.y_axis - Vec3::Y).length() < 1e-5);
		assert!((id.z_axis - Vec3::Z).length() < 1e-5);

		let m = Mat3::from_cols(
			Vec3::new(2.0, 1.0, 0.0),
			Vec3::new(0.0, 3.0, 1.0),
			Vec3::new(1.0, 0.0, 4.0),
		);
		let inv = m.inverse();
		let prod = m * inv;
		assert!((prod.x_axis - Vec3::X).length() < 1e-5);
		assert!((prod.y_axis - Vec3::Y).length() < 1e-5);
		assert!((prod.z_axis - Vec3::Z).length() < 1e-5);
	}

	#[test]
	fn dmat3_mul_and_scalar_ops() {
		let dm = DMat3::from_diagonal(DVec3::new(2.0, 3.0, 4.0));
		let scaled = dm * 0.5;
		let v = scaled * DVec3::new(4.0, 6.0, 8.0);
		assert!((v - DVec3::new(4.0, 9.0, 16.0)).length() < 1e-12);
	}
}
