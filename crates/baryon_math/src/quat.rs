// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::{DVec3, Mat3, Vec3};
use core::ops::{Mul, Neg};

/// Unit quaternion representing a 3D rotation in `f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Quat {
	/// X imaginary component.
	pub x: f32,
	/// Y imaginary component.
	pub y: f32,
	/// Z imaginary component.
	pub z: f32,
	/// W scalar component.
	pub w: f32,
}

impl Default for Quat {
	#[inline]
	fn default() -> Self {
		Self::IDENTITY
	}
}

impl Quat {
	/// Identity quaternion `(0.0, 0.0, 0.0, 1.0)`.
	pub const IDENTITY: Self = Self {
		x: 0.0,
		y: 0.0,
		z: 0.0,
		w: 1.0,
	};

	/// Creates a quaternion from raw `(x, y, z, w)` components.
	#[inline]
	#[must_use]
	pub const fn from_xyzw(x: f32, y: f32, z: f32, w: f32) -> Self {
		Self { x, y, z, w }
	}

	/// Returns `[x, y, z, w]` components as an array.
	#[inline]
	#[must_use]
	pub const fn to_array(self) -> [f32; 4] {
		[self.x, self.y, self.z, self.w]
	}

	/// Returns the shortest unsigned rotation angle in radians between `self` and `other`.
	#[inline]
	#[must_use]
	pub fn angle_between(self, other: Self) -> f32 {
		if !self.is_finite() || !other.is_finite() {
			return f32::NAN;
		}
		let rel = self.normalize().conjugate() * other.normalize();
		let v_len = Vec3::new(rel.x, rel.y, rel.z).length();
		2.0 * v_len.atan2(rel.w.abs())
	}

	/// Creates a rotation quaternion from a unit `axis` and `angle` in radians.
	#[inline]
	#[must_use]
	pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
		let (s, c) = (0.5 * angle).sin_cos();
		Self::from_xyzw(axis.x * s, axis.y * s, axis.z * s, c)
	}

	/// Creates a rotation quaternion around the X axis by `angle` radians.
	#[inline]
	#[must_use]
	pub fn from_rotation_x(angle: f32) -> Self {
		let (s, c) = (0.5 * angle).sin_cos();
		Self::from_xyzw(s, 0.0, 0.0, c)
	}

	/// Creates a rotation quaternion around the Y axis by `angle` radians.
	#[inline]
	#[must_use]
	pub fn from_rotation_y(angle: f32) -> Self {
		let (s, c) = (0.5 * angle).sin_cos();
		Self::from_xyzw(0.0, s, 0.0, c)
	}

	/// Creates a rotation quaternion around the Z axis by `angle` radians.
	#[inline]
	#[must_use]
	pub fn from_rotation_z(angle: f32) -> Self {
		let (s, c) = (0.5 * angle).sin_cos();
		Self::from_xyzw(0.0, 0.0, s, c)
	}

	/// Creates a minimal rotation quaternion mapping unit vector `from` to unit vector `to`.
	#[inline]
	#[must_use]
	pub fn from_rotation_arc(from: Vec3, to: Vec3) -> Self {
		let one_minus_eps = 1.0 - 1e-6_f32;
		let dot = from.dot(to);
		if dot > one_minus_eps {
			Self::IDENTITY
		} else if dot < -one_minus_eps {
			let (ortho, _) = from.normalize_or_zero().any_orthonormal_pair();
			Self::from_xyzw(ortho.x, ortho.y, ortho.z, 0.0).normalize()
		} else {
			let c = from.cross(to);
			Self::from_xyzw(c.x, c.y, c.z, 1.0 + dot).normalize()
		}
	}

	/// Extracts a rotation quaternion from an orthonormal 3x3 rotation matrix.
	#[must_use]
	pub fn from_mat3(m: &Mat3) -> Self {
		let (m00, m01, m02) = (m.x_axis.x, m.y_axis.x, m.z_axis.x);
		let (m10, m11, m12) = (m.x_axis.y, m.y_axis.y, m.z_axis.y);
		let (m20, m21, m22) = (m.x_axis.z, m.y_axis.z, m.z_axis.z);

		let trace = m00 + m11 + m22;
		if trace > 0.0 {
			let s = (trace + 1.0).sqrt() * 2.0;
			let inv_s = s.recip();
			Self::from_xyzw((m21 - m12) * inv_s, (m02 - m20) * inv_s, (m10 - m01) * inv_s, 0.25 * s).normalize()
		} else if m00 > m11 && m00 > m22 {
			let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
			let inv_s = s.recip();
			Self::from_xyzw(0.25 * s, (m01 + m10) * inv_s, (m02 + m20) * inv_s, (m21 - m12) * inv_s).normalize()
		} else if m11 > m22 {
			let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
			let inv_s = s.recip();
			Self::from_xyzw((m01 + m10) * inv_s, 0.25 * s, (m12 + m21) * inv_s, (m02 - m20) * inv_s).normalize()
		} else {
			let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
			let inv_s = s.recip();
			Self::from_xyzw((m02 + m20) * inv_s, (m12 + m21) * inv_s, 0.25 * s, (m10 - m01) * inv_s).normalize()
		}
	}

	/// Casts components to `f64` returning a [`DQuat`].
	#[inline]
	#[must_use]
	pub const fn as_dquat(self) -> DQuat {
		DQuat::from_xyzw(self.x as f64, self.y as f64, self.z as f64, self.w as f64)
	}

	/// Returns the conjugate `(-x, -y, -z, w)` (inverse for unit quaternions).
	#[inline]
	#[must_use]
	pub const fn conjugate(self) -> Self {
		Self::from_xyzw(-self.x, -self.y, -self.z, self.w)
	}

	/// Returns the multiplicative inverse of `self` (assuming unit length, equals conjugate).
	#[inline]
	#[must_use]
	pub fn inverse(self) -> Self {
		let len_sq = self.length_squared();
		if len_sq > 1e-12 && len_sq.is_finite() {
			let inv = len_sq.recip();
			Self::from_xyzw(-self.x * inv, -self.y * inv, -self.z * inv, self.w * inv)
		} else {
			Self::IDENTITY
		}
	}

	/// Computes the 4D dot product of `self` and `other`.
	#[inline]
	#[must_use]
	pub fn dot(self, other: Self) -> f32 {
		#[cfg(feature = "wide_simd")]
		{
			let a = wide::f32x4::new([self.x, self.y, self.z, self.w]);
			let b = wide::f32x4::new([other.x, other.y, other.z, other.w]);
			let p = (a * b).to_array();
			p[0] + (p[1] + (p[2] + p[3]))
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			crate::fma(
				self.x,
				other.x,
				crate::fma(self.y, other.y, crate::fma(self.z, other.z, self.w * other.w)),
			)
		}
	}

	/// Returns the squared norm of `self`.
	#[inline]
	#[must_use]
	pub fn length_squared(self) -> f32 {
		self.dot(self)
	}

	/// Returns the norm of `self`.
	#[inline]
	#[must_use]
	pub fn length(self) -> f32 {
		self.length_squared().sqrt()
	}

	/// Normalizes `self` to unit length, falling back to `IDENTITY` on degenerate input.
	#[inline]
	#[must_use]
	pub fn normalize(self) -> Self {
		self.try_normalize().unwrap_or(Self::IDENTITY)
	}

	/// Safely normalizes `self`, returning `None` if near-zero or non-finite.
	#[inline]
	#[must_use]
	pub fn try_normalize(self) -> Option<Self> {
		if !self.is_finite() {
			return None;
		}
		#[cfg(feature = "wide_simd")]
		{
			let q = wide::f32x4::new([self.x, self.y, self.z, self.w]);
			let q2 = (q * q).to_array();
			let len_sq = q2[0] + (q2[1] + (q2[2] + q2[3]));
			if len_sq > 1e-12 && len_sq.is_finite() {
				let inv = wide::f32x4::splat(len_sq.sqrt().recip());
				let res = (q * inv).to_array();
				Some(Self::from_xyzw(res[0], res[1], res[2], res[3]))
			} else {
				None
			}
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			let len_sq = self.length_squared();
			if len_sq > 1e-12 && len_sq.is_finite() {
				let inv = len_sq.sqrt().recip();
				Some(Self::from_xyzw(self.x * inv, self.y * inv, self.z * inv, self.w * inv))
			} else {
				None
			}
		}
	}

	/// Returns `true` if `|length_squared - 1| <= 1e-4`.
	#[inline]
	#[must_use]
	pub fn is_normalized(self) -> bool {
		(self.length_squared() - 1.0).abs() <= 1e-4
	}

	/// Returns `true` if all components are finite.
	#[inline]
	#[must_use]
	pub fn is_finite(self) -> bool {
		self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
	}

	/// Returns `true` if all components are within `max_abs_diff` of `other`.
	#[inline]
	#[must_use]
	pub fn abs_diff_eq(self, other: Self, max_abs_diff: f32) -> bool {
		#[cfg(feature = "wide_simd")]
		{
			use wide::CmpLe;
			let a = wide::f32x4::new([self.x, self.y, self.z, self.w]);
			let b = wide::f32x4::new([other.x, other.y, other.z, other.w]);
			let diff = (a - b).abs();
			let eps = wide::f32x4::splat(max_abs_diff);
			(diff.cmp_le(eps).move_mask() & 0x0F) == 0x0F
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			(self.x - other.x).abs() <= max_abs_diff
				&& (self.y - other.y).abs() <= max_abs_diff
				&& (self.z - other.z).abs() <= max_abs_diff
				&& (self.w - other.w).abs() <= max_abs_diff
		}
	}

	/// Extracts `(axis, angle)` in radians (shortest arc `[0, PI]`) from a unit quaternion.
	#[inline]
	#[must_use]
	pub fn to_axis_angle(self) -> (Vec3, f32) {
		let mut q = self.normalize();
		if q.w < 0.0 {
			q = -q;
		}
		let v = Vec3::new(q.x, q.y, q.z);
		let len = v.length();
		if len > 1e-6 {
			let angle = 2.0 * len.atan2(q.w);
			(v / len, angle)
		} else {
			(Vec3::X, 0.0)
		}
	}

	/// Rotates a 3D vector `v` by this unit quaternion.
	#[inline]
	#[must_use]
	pub fn mul_vec3(self, v: Vec3) -> Vec3 {
		#[cfg(feature = "wide_simd")]
		{
			let qv = crate::Vec3A::new(self.x, self.y, self.z);
			let vv = crate::Vec3A::from_vec3(v);
			let t = qv.cross(vv) * 2.0;
			(vv + t * self.w + qv.cross(t)).to_vec3()
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			let qv = Vec3::new(self.x, self.y, self.z);
			let t = qv.cross(v) * 2.0;
			v + t * self.w + qv.cross(t)
		}
	}

	/// Spherical linear interpolation between `self` and `other` taking the shortest arc.
	#[inline]
	#[must_use]
	pub fn slerp(self, mut other: Self, t: f32) -> Self {
		let mut dot = self.dot(other);
		if dot < 0.0 {
			other = -other;
			dot = -dot;
		}
		if dot > 0.9995 {
			return Self::from_xyzw(
				crate::fma(other.x - self.x, t, self.x),
				crate::fma(other.y - self.y, t, self.y),
				crate::fma(other.z - self.z, t, self.z),
				crate::fma(other.w - self.w, t, self.w),
			)
			.normalize();
		}
		let theta = dot.clamp(-1.0, 1.0).acos();
		let sin_theta = theta.sin();
		let s0 = ((1.0 - t) * theta).sin() / sin_theta;
		let s1 = (t * theta).sin() / sin_theta;
		Self::from_xyzw(
			crate::fma(self.x, s0, other.x * s1),
			crate::fma(self.y, s0, other.y * s1),
			crate::fma(self.z, s0, other.z * s1),
			crate::fma(self.w, s0, other.w * s1),
		)
	}
}

impl Mul for Quat {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: Self) -> Self {
		#[cfg(feature = "wide_simd")]
		{
			let t0 = wide::f32x4::splat(self.w) * wide::f32x4::new([rhs.x, rhs.y, rhs.z, rhs.w]);
			let t1 =
				wide::f32x4::new([self.x, self.y, self.z, -self.x]) * wide::f32x4::new([rhs.w, rhs.w, rhs.w, rhs.x]);
			let t2 =
				wide::f32x4::new([self.y, self.z, self.x, -self.y]) * wide::f32x4::new([rhs.z, rhs.x, rhs.y, rhs.y]);
			let t3 = wide::f32x4::new([-self.z, -self.x, -self.y, -self.z])
				* wide::f32x4::new([rhs.y, rhs.z, rhs.x, rhs.z]);
			let res = (t0 + (t1 + (t2 + t3))).to_array();
			Self::from_xyzw(res[0], res[1], res[2], res[3])
		}
		#[cfg(not(feature = "wide_simd"))]
		{
			Self::from_xyzw(
				crate::fma(
					self.w,
					rhs.x,
					crate::fma(self.x, rhs.w, crate::fma(self.y, rhs.z, -(self.z * rhs.y))),
				),
				crate::fma(
					self.w,
					rhs.y,
					crate::fma(self.y, rhs.w, crate::fma(self.z, rhs.x, -(self.x * rhs.z))),
				),
				crate::fma(
					self.w,
					rhs.z,
					crate::fma(self.z, rhs.w, crate::fma(self.x, rhs.y, -(self.y * rhs.x))),
				),
				crate::fma(
					self.w,
					rhs.w,
					-crate::fma(self.x, rhs.x, crate::fma(self.y, rhs.y, self.z * rhs.z)),
				),
			)
		}
	}
}

impl Mul<Vec3> for Quat {
	type Output = Vec3;
	#[inline]
	fn mul(self, rhs: Vec3) -> Vec3 {
		self.mul_vec3(rhs)
	}
}

impl Neg for Quat {
	type Output = Self;
	#[inline]
	fn neg(self) -> Self {
		Self::from_xyzw(-self.x, -self.y, -self.z, -self.w)
	}
}

/// Double-precision `f64` quaternion for minimal-drift SO(3) integration.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DQuat {
	/// X imaginary component.
	pub x: f64,
	/// Y imaginary component.
	pub y: f64,
	/// Z imaginary component.
	pub z: f64,
	/// W scalar component.
	pub w: f64,
}

impl Default for DQuat {
	#[inline]
	fn default() -> Self {
		Self::IDENTITY
	}
}

impl DQuat {
	/// Identity quaternion `(0.0, 0.0, 0.0, 1.0)`.
	pub const IDENTITY: Self = Self {
		x: 0.0,
		y: 0.0,
		z: 0.0,
		w: 1.0,
	};

	/// Creates a `DQuat` from raw `(x, y, z, w)` components.
	#[inline]
	#[must_use]
	pub const fn from_xyzw(x: f64, y: f64, z: f64, w: f64) -> Self {
		Self { x, y, z, w }
	}

	/// Converts to single-precision [`Quat`].
	#[inline]
	#[must_use]
	pub const fn as_quat(self) -> Quat {
		Quat::from_xyzw(self.x as f32, self.y as f32, self.z as f32, self.w as f32)
	}

	/// Returns the conjugate `(-x, -y, -z, w)`.
	#[inline]
	#[must_use]
	pub const fn conjugate(self) -> Self {
		Self::from_xyzw(-self.x, -self.y, -self.z, self.w)
	}

	/// Computes the 4D dot product of `self` and `other`.
	#[inline]
	#[must_use]
	pub fn dot(self, other: Self) -> f64 {
		crate::fma_f64(
			self.x,
			other.x,
			crate::fma_f64(self.y, other.y, crate::fma_f64(self.z, other.z, self.w * other.w)),
		)
	}

	/// Returns the squared norm.
	#[inline]
	#[must_use]
	pub fn length_squared(self) -> f64 {
		self.dot(self)
	}

	/// Returns the norm.
	#[inline]
	#[must_use]
	pub fn length(self) -> f64 {
		self.length_squared().sqrt()
	}

	/// Normalizes `self` to unit length, falling back to `IDENTITY` on degenerate input.
	#[inline]
	#[must_use]
	pub fn normalize(self) -> Self {
		if !self.is_finite() {
			return Self::IDENTITY;
		}
		let len_sq = self.length_squared();
		if len_sq > 1e-24 && len_sq.is_finite() {
			let inv = len_sq.sqrt().recip();
			Self::from_xyzw(self.x * inv, self.y * inv, self.z * inv, self.w * inv)
		} else {
			Self::IDENTITY
		}
	}

	/// Returns `true` if all components are finite.
	#[inline]
	#[must_use]
	pub fn is_finite(self) -> bool {
		self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
	}

	/// Rotates a `DVec3` by this unit quaternion.
	#[inline]
	#[must_use]
	pub fn mul_vec3(self, v: DVec3) -> DVec3 {
		let qv = DVec3::new(self.x, self.y, self.z);
		let t = qv.cross(v) * 2.0;
		v + t * self.w + qv.cross(t)
	}
}

impl Mul for DQuat {
	type Output = Self;
	#[inline]
	fn mul(self, rhs: Self) -> Self {
		Self::from_xyzw(
			crate::fma_f64(
				self.w,
				rhs.x,
				crate::fma_f64(self.x, rhs.w, crate::fma_f64(self.y, rhs.z, -(self.z * rhs.y))),
			),
			crate::fma_f64(
				self.w,
				rhs.y,
				crate::fma_f64(self.y, rhs.w, crate::fma_f64(self.z, rhs.x, -(self.x * rhs.z))),
			),
			crate::fma_f64(
				self.w,
				rhs.z,
				crate::fma_f64(self.z, rhs.w, crate::fma_f64(self.x, rhs.y, -(self.y * rhs.x))),
			),
			crate::fma_f64(
				self.w,
				rhs.w,
				-crate::fma_f64(self.x, rhs.x, crate::fma_f64(self.y, rhs.y, self.z * rhs.z)),
			),
		)
	}
}

impl Mul<DVec3> for DQuat {
	type Output = DVec3;
	#[inline]
	fn mul(self, rhs: DVec3) -> DVec3 {
		self.mul_vec3(rhs)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn quat_antiparallel_arc_and_slerp_shortest_path() {
		let q_flip = Quat::from_rotation_arc(Vec3::X, Vec3::NEG_X);
		assert!(q_flip.is_finite() && (q_flip.length() - 1.0).abs() < 1e-5);
		assert!((q_flip * Vec3::X - Vec3::NEG_X).length() < 1e-4);

		// Identical vectors yield identity rotation.
		let q_same = Quat::from_rotation_arc(Vec3::Y, Vec3::Y);
		assert!((q_same * Vec3::X - Vec3::X).length() < 1e-5);

		// Slerp with negated hemisphere (-q) still takes shortest path.
		let qa = Quat::IDENTITY;
		let qb = Quat::from_rotation_y(core::f32::consts::FRAC_PI_2);
		let qb_neg = Quat::from_xyzw(-qb.x, -qb.y, -qb.z, -qb.w);
		let mid = qa.slerp(qb_neg, 0.5);
		let expected = Quat::from_rotation_y(core::f32::consts::FRAC_PI_4);
		assert!((mid * Vec3::X - expected * Vec3::X).length() < 1e-4);
		assert!((qa.slerp(qb, 0.0) * Vec3::X - Vec3::X).length() < 1e-5);
		assert!((qa.slerp(qb, 1.0) * Vec3::X - qb * Vec3::X).length() < 1e-5);
	}

	#[test]
	fn quat_and_dquat_normalize_and_inverse_guards() {
		assert_eq!(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0).normalize(), Quat::IDENTITY);
		assert_eq!(Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0).normalize(), Quat::IDENTITY);
		assert_eq!(DQuat::from_xyzw(0.0, 0.0, 0.0, 0.0).normalize(), DQuat::IDENTITY);
		assert_eq!(DQuat::from_xyzw(f64::NAN, 0.0, 0.0, 1.0).normalize(), DQuat::IDENTITY);

		let q = Quat::from_rotation_x(0.7) * Quat::from_rotation_z(-0.4);
		let v = Vec3::new(1.5, -2.0, 0.5);
		assert!((q.inverse() * (q * v) - v).length() < 1e-5);
	}
}
