// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::{Mat3, Quat, Vec3, Vec4};
use core::ops::Mul;

/// Column-major 4x4 `f32` matrix.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Mat4 {
	/// First column.
	pub x_axis: Vec4,
	/// Second column.
	pub y_axis: Vec4,
	/// Third column.
	pub z_axis: Vec4,
	/// Fourth column.
	pub w_axis: Vec4,
}

impl Default for Mat4 {
	#[inline]
	fn default() -> Self {
		Self::IDENTITY
	}
}

impl Mat4 {
	/// Zero matrix.
	pub const ZERO: Self = Self {
		x_axis: Vec4::ZERO,
		y_axis: Vec4::ZERO,
		z_axis: Vec4::ZERO,
		w_axis: Vec4::ZERO,
	};

	/// 4x4 identity matrix.
	pub const IDENTITY: Self = Self {
		x_axis: Vec4::X,
		y_axis: Vec4::Y,
		z_axis: Vec4::Z,
		w_axis: Vec4::W,
	};

	/// Constructs a `Mat4` from four column vectors.
	#[inline]
	#[must_use]
	pub const fn from_cols(x_axis: Vec4, y_axis: Vec4, z_axis: Vec4, w_axis: Vec4) -> Self {
		Self {
			x_axis,
			y_axis,
			z_axis,
			w_axis,
		}
	}

	/// Constructs a pure translation matrix.
	#[inline]
	#[must_use]
	pub const fn from_translation(translation: Vec3) -> Self {
		Self::from_cols(
			Vec4::X,
			Vec4::Y,
			Vec4::Z,
			Vec4::new(translation.x, translation.y, translation.z, 1.0),
		)
	}

	/// Constructs a rigid transform matrix from `rotation` and `translation`.
	#[inline]
	#[must_use]
	pub fn from_rotation_translation(rotation: Quat, translation: Vec3) -> Self {
		let r = Mat3::from_quat(rotation);
		Self::from_cols(
			r.x_axis.extend(0.0),
			r.y_axis.extend(0.0),
			r.z_axis.extend(0.0),
			translation.extend(1.0),
		)
	}

	/// Constructs an affine matrix `T * R * S`.
	#[inline]
	#[must_use]
	pub fn from_scale_rotation_translation(scale: Vec3, rotation: Quat, translation: Vec3) -> Self {
		let r = Mat3::from_quat(rotation);
		Self::from_cols(
			(r.x_axis * scale.x).extend(0.0),
			(r.y_axis * scale.y).extend(0.0),
			(r.z_axis * scale.z).extend(0.0),
			translation.extend(1.0),
		)
	}

	/// Constructs a right-handed view matrix looking from `eye` toward `center` with `up`.
	#[must_use]
	pub fn look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Self {
		let f = (center - eye).normalize_or_zero();
		let s = f.cross(up).normalize_or_zero();
		let u = s.cross(f);

		Self::from_cols(
			Vec4::new(s.x, u.x, -f.x, 0.0),
			Vec4::new(s.y, u.y, -f.y, 0.0),
			Vec4::new(s.z, u.z, -f.z, 0.0),
			Vec4::new(-eye.dot(s), -eye.dot(u), eye.dot(f), 1.0),
		)
	}

	/// Constructs a right-handed perspective projection matrix with `[0, 1]` NDC depth.
	#[must_use]
	pub fn perspective_rh(fov_y_radians: f32, aspect_ratio: f32, z_near: f32, z_far: f32) -> Self {
		let (sin_fov, cos_fov) = (0.5 * fov_y_radians).sin_cos();
		let h = cos_fov / sin_fov;
		let w = h / aspect_ratio;
		let r = z_far / (z_near - z_far);
		Self::from_cols(
			Vec4::new(w, 0.0, 0.0, 0.0),
			Vec4::new(0.0, h, 0.0, 0.0),
			Vec4::new(0.0, 0.0, r, -1.0),
			Vec4::new(0.0, 0.0, r * z_near, 0.0),
		)
	}

	/// Returns the transpose of this matrix.
	#[inline]
	#[must_use]
	pub const fn transpose(&self) -> Self {
		Self::from_cols(
			Vec4::new(self.x_axis.x, self.y_axis.x, self.z_axis.x, self.w_axis.x),
			Vec4::new(self.x_axis.y, self.y_axis.y, self.z_axis.y, self.w_axis.y),
			Vec4::new(self.x_axis.z, self.y_axis.z, self.z_axis.z, self.w_axis.z),
			Vec4::new(self.x_axis.w, self.y_axis.w, self.z_axis.w, self.w_axis.w),
		)
	}

	/// Multiplies `self` by a `Vec4`.
	#[inline]
	#[must_use]
	pub fn mul_vec4(&self, rhs: Vec4) -> Vec4 {
		self.x_axis * rhs.x + self.y_axis * rhs.y + self.z_axis * rhs.z + self.w_axis * rhs.w
	}

	/// Transforms a 3D point `(x, y, z, 1.0)` assuming an affine matrix.
	#[inline]
	#[must_use]
	pub fn transform_point3(&self, p: Vec3) -> Vec3 {
		let mut res = self.x_axis.truncate() * p.x;
		res += self.y_axis.truncate() * p.y;
		res += self.z_axis.truncate() * p.z;
		res += self.w_axis.truncate();
		res
	}

	/// Transforms a 3D direction `(x, y, z, 0.0)` ignoring translation.
	#[inline]
	#[must_use]
	pub fn transform_vector3(&self, v: Vec3) -> Vec3 {
		let mut res = self.x_axis.truncate() * v.x;
		res += self.y_axis.truncate() * v.y;
		res += self.z_axis.truncate() * v.z;
		res
	}

	/// Projects a 3D point by multiplying with `(x, y, z, 1.0)` and dividing by `w`.
	#[inline]
	#[must_use]
	pub fn project_point3(&self, p: Vec3) -> Vec3 {
		let res = self.mul_vec4(p.extend(1.0));
		res.truncate() * res.w.recip()
	}

	/// Returns `true` if all entries are finite.
	#[inline]
	#[must_use]
	pub fn is_finite(&self) -> bool {
		self.x_axis.is_finite() && self.y_axis.is_finite() && self.z_axis.is_finite() && self.w_axis.is_finite()
	}
}

impl Mul for Mat4 {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: Self) -> Self {
		Self::from_cols(
			self.mul_vec4(rhs.x_axis),
			self.mul_vec4(rhs.y_axis),
			self.mul_vec4(rhs.z_axis),
			self.mul_vec4(rhs.w_axis),
		)
	}
}

impl Mul<Vec4> for Mat4 {
	type Output = Vec4;
	#[inline]
	fn mul(self, rhs: Vec4) -> Vec4 {
		self.mul_vec4(rhs)
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::{Quat, Vec3};

	#[test]
	fn mat4_trs_composition_point_and_vector_transforms() {
		let rot = Quat::from_rotation_y(core::f32::consts::FRAC_PI_2);
		let tr = Vec3::new(3.0, -2.0, 5.0);
		let m = Mat4::from_rotation_translation(rot, tr);
		assert!(m.is_finite());

		let p = m.transform_point3(Vec3::X);
		assert!((p - (Vec3::NEG_Z + tr)).length() < 1e-5);

		let v = m.transform_vector3(Vec3::X);
		assert!((v - Vec3::NEG_Z).length() < 1e-5);

		let composed = Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)) * Mat4::IDENTITY;
		assert!((composed.transform_point3(Vec3::ZERO) - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
		assert!(!Mat4::from_translation(Vec3::splat(f32::NAN)).is_finite());
	}
}
