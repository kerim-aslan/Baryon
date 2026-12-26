// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::{DQuat, Mat3, Quat, Vec3};
use crate::hint::{likely, unlikely};

/// Normalizes a `Vec3` safely, returning `None` if zero-length or non-finite.
#[inline]
#[must_use]
pub fn try_normalize_vec3(v: Vec3) -> Option<Vec3> {
	v.try_normalize()
}

/// Normalizes a `Quat` safely, returning `None` if near-zero or non-finite.
#[inline]
#[must_use]
pub fn try_normalize_quat(q: Quat) -> Option<Quat> {
	q.try_normalize()
}

/// Divides a `Vec3` by a scalar safely, returning `None` on zero or non-finite input.
#[inline]
#[must_use]
pub fn safe_div_vec3(v: Vec3, s: f32) -> Option<Vec3> {
	if !v.is_finite() || !s.is_finite() || s.abs() <= 1e-12 {
		return None;
	}
	let res = v / s;
	res.is_finite().then_some(res)
}
/// Computes `a * b + c`, using hardware FMA when `+fma` is enabled and plain `a * b + c`
/// otherwise so portable `x86_64` builds never emit slow `libm::fmaf` calls.
#[inline(always)]
#[must_use]
pub fn fma(a: f32, b: f32, c: f32) -> f32 {
	#[cfg(target_feature = "fma")]
	{
		a.mul_add(b, c)
	}
	#[cfg(not(target_feature = "fma"))]
	{
		a * b + c
	}
}

/// `f64` counterpart of [`fma`].
#[inline(always)]
#[must_use]
pub fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
	#[cfg(target_feature = "fma")]
	{
		a.mul_add(b, c)
	}
	#[cfg(not(target_feature = "fma"))]
	{
		a * b + c
	}
}
/// Inverts a `Mat3` safely with a scale-invariant singularity check, returning `None`
/// if singular or non-finite.
#[inline]
#[must_use]
pub fn try_inverse_mat3(m: Mat3) -> Option<Mat3> {
	if unlikely(!m.is_finite()) {
		return None;
	}
	let col_norm_sq = m
		.x_axis
		.length_squared()
		.max(m.y_axis.length_squared())
		.max(m.z_axis.length_squared());
	if unlikely(!col_norm_sq.is_finite() || col_norm_sq <= 1e-30) {
		return None;
	}
	let scale_cubed = col_norm_sq * col_norm_sq.sqrt();
	let det = m.determinant();
	if unlikely(!det.is_finite() || det.abs() <= 1e-15 * scale_cubed) {
		return None;
	}
	let inv = m.inverse();
	inv.is_finite().then_some(inv)
}

/// Integrates a unit orientation quaternion `q` by an angular displacement vector `dtheta`
/// (in radians) using a fast `f32` Taylor exponential map for small angles and `f64` SO(3)
/// exponential map for larger angles.
#[inline]
#[must_use]
pub fn integrate_quat_delta(q: Quat, dtheta: Vec3) -> Quat {
	let angle_sq_f32 = dtheta.length_squared();
	if unlikely(!angle_sq_f32.is_finite() || angle_sq_f32 <= 1e-24) {
		return q;
	}
	if likely(angle_sq_f32 < 0.04) {
		let half_sq = 0.25 * angle_sq_f32;
		let half_sq2 = half_sq * half_sq;
		let s = 0.5 * (1.0 - half_sq * (1.0 / 6.0) + half_sq2 * (1.0 / 120.0));
		let c = 1.0 - half_sq * 0.5 + half_sq2 * (1.0 / 24.0);
		let dq = Quat::from_xyzw(dtheta.x * s, dtheta.y * s, dtheta.z * s, c);
		return try_normalize_quat(dq * q).unwrap_or(q);
	}
	let d = dtheta.as_dvec3();
	let angle_sq = d.length_squared();
	if !angle_sq.is_finite() || angle_sq <= 1e-24 {
		return q;
	}
	let angle = angle_sq.sqrt();
	let half = 0.5 * angle;
	let s = if half > 1e-4 {
		half.sin() / angle
	} else {
		0.5 * (1.0 - (half * half) / 6.0)
	};
	let c = half.cos();
	let dq = DQuat::from_xyzw(d.x * s, d.y * s, d.z * s, c);
	let qd = q.as_dquat();
	let out = (dq * qd).normalize();
	if out.is_finite() {
		try_normalize_quat(out.as_quat()).unwrap_or(q)
	} else {
		q
	}
}

/// Computes a right-handed orthonormal tangent pair `(t1, t2)` perpendicular to `normal`,
/// returning `None` if `normal` cannot be normalized.
#[inline]
#[must_use]
pub fn orthonormal_basis(normal: Vec3) -> Option<(Vec3, Vec3)> {
	let n = try_normalize_vec3(normal)?;
	Some(n.any_orthonormal_pair())
}

/// Solves symmetric 3x3 linear system `K * x = rhs`, gracefully handling rank-deficient
/// systems (e.g. `LockAxis::LOCK_2D`) on the stack with zero heap allocations.
#[inline]
#[must_use]
pub fn solve_sym3(k: Mat3, rhs: Vec3) -> Vec3 {
	if !k.is_finite() || !rhs.is_finite() {
		return Vec3::ZERO;
	}
	if let Some(inv_k) = try_inverse_mat3(k) {
		let res = inv_k.mul_vec3(rhs);
		if res.is_finite() {
			return res;
		}
	}
	let m = [
		[k.x_axis.x, k.y_axis.x, k.z_axis.x],
		[k.x_axis.y, k.y_axis.y, k.z_axis.y],
		[k.x_axis.z, k.y_axis.z, k.z_axis.z],
	];
	let mut active_idx = [0usize; 3];
	let mut active_len = 0usize;
	for (i, row) in m.iter().enumerate() {
		if row[i] > 1e-15 {
			active_idx[active_len] = i;
			active_len += 1;
		}
	}

	let mut out = [0.0_f32; 3];
	if active_len == 2 {
		let (i, j) = (active_idx[0], active_idx[1]);
		let a = m[i][i];
		let b = 0.5 * (m[i][j] + m[j][i]);
		let d = m[j][j];
		let det = a * d - b * b;
		if det > 1e-6 * a * d {
			let inv_det = 1.0 / det;
			out[i] = (d * rhs[i] - b * rhs[j]) * inv_det;
			out[j] = (-b * rhs[i] + a * rhs[j]) * inv_det;
			return Vec3::from_array(out);
		}
	}
	for &i in &active_idx[..active_len] {
		out[i] = rhs[i] / m[i][i];
	}
	Vec3::from_array(out)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn safe_normalize_and_div_reject_zero_and_non_finite() {
		assert!(try_normalize_vec3(Vec3::ZERO).is_none());
		assert!(try_normalize_vec3(Vec3::splat(f32::NAN)).is_none());
		assert!(try_normalize_vec3(Vec3::new(f32::INFINITY, 0.0, 0.0)).is_none());
		let u = try_normalize_vec3(Vec3::new(3.0, 4.0, 0.0)).unwrap();
		assert!((u.length() - 1.0).abs() < 1e-6);

		assert!(try_normalize_quat(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)).is_none());
		assert!(try_normalize_quat(Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0)).is_none());
		assert!(try_normalize_quat(Quat::from_xyzw(0.0, 0.0, 0.0, 2.0)).is_some());

		assert!(safe_div_vec3(Vec3::ONE, 0.0).is_none());
		assert!(safe_div_vec3(Vec3::ONE, 1e-13).is_none());
		assert!(safe_div_vec3(Vec3::ONE, f32::NAN).is_none());
		assert!(safe_div_vec3(Vec3::new(f32::INFINITY, 1.0, 0.0), 2.0).is_none());
		assert_eq!(safe_div_vec3(Vec3::new(2.0, 4.0, 6.0), 2.0), Some(Vec3::new(1.0, 2.0, 3.0)));
	}

	#[test]
	fn fma_and_try_inverse_mat3_edge_cases() {
		assert!((fma(2.0, 3.0, 4.0) - 10.0).abs() < 1e-6);
		assert!((fma_f64(2.0, 3.0, 4.0) - 10.0).abs() < 1e-12);

		// Singular, zero, and NaN matrices must return None.
		assert!(try_inverse_mat3(Mat3::ZERO).is_none());
		let rank1 = Mat3::from_cols(Vec3::X, Vec3::X * 2.0, Vec3::ZERO);
		assert!(try_inverse_mat3(rank1).is_none());
		assert!(try_inverse_mat3(Mat3::from_diagonal(Vec3::new(f32::NAN, 1.0, 1.0))).is_none());

		// Scale-invariant check: tiny and huge well-conditioned diagonal matrices invert accurately.
		let tiny = Mat3::from_diagonal(Vec3::splat(1e-5));
		let inv_tiny = try_inverse_mat3(tiny).expect("well-conditioned tiny matrix must invert");
		assert!((inv_tiny.x_axis.x - 1e5).abs() < 1e-1);

		let huge = Mat3::from_diagonal(Vec3::splat(1e5));
		let inv_huge = try_inverse_mat3(huge).expect("well-conditioned huge matrix must invert");
		assert!((inv_huge.x_axis.x - 1e-5).abs() < 1e-9);
	}

	#[test]
	fn solve_sym3_handles_full_rank_rank2_rank1_and_non_finite() {
		// Full rank
		let k_full = Mat3::from_diagonal(Vec3::new(2.0, 4.0, 8.0));
		let x = solve_sym3(k_full, Vec3::new(4.0, 8.0, 16.0));
		assert!((x - Vec3::splat(2.0)).length() < 1e-5);

		// Rank-2 (2D locked Z axis)
		let k_2d = Mat3::from_cols(
			Vec3::new(4.0, 1.0, 0.0),
			Vec3::new(1.0, 3.0, 0.0),
			Vec3::ZERO,
		);
		let rhs_2d = Vec3::new(5.0, 4.0, 99.0);
		let x_2d = solve_sym3(k_2d, rhs_2d);
		assert!((x_2d.x - 1.0).abs() < 1e-4 && (x_2d.y - 1.0).abs() < 1e-4 && x_2d.z == 0.0);

		// Rank-1 (only Y active)
		let k_1d = Mat3::from_diagonal(Vec3::new(0.0, 5.0, 0.0));
		let x_1d = solve_sym3(k_1d, Vec3::new(10.0, 15.0, 20.0));
		assert!((x_1d - Vec3::new(0.0, 3.0, 0.0)).length() < 1e-5);

		// Non-finite guard returns ZERO
		assert_eq!(solve_sym3(k_full, Vec3::new(f32::NAN, 1.0, 1.0)), Vec3::ZERO);
	}

	#[test]
	fn integrate_quat_delta_small_large_and_non_finite() {
		let q0 = Quat::IDENTITY;
		assert_eq!(integrate_quat_delta(q0, Vec3::ZERO), q0);
		assert_eq!(integrate_quat_delta(q0, Vec3::splat(f32::NAN)), q0);

		// Small-angle Taylor branch (half <= 1e-4)
		let q_tiny = integrate_quat_delta(q0, Vec3::new(0.0, 1e-5, 0.0));
		assert!((q_tiny.length() - 1.0).abs() < 1e-6);

		// Quarter turn around Y
		let q_90 = integrate_quat_delta(q0, Vec3::new(0.0, core::f32::consts::FRAC_PI_2, 0.0));
		let rotated = q_90 * Vec3::X;
		assert!((rotated - Vec3::NEG_Z).length() < 1e-5);

		// Orthonormal basis
		assert!(orthonormal_basis(Vec3::ZERO).is_none());
		let (t1, t2) = orthonormal_basis(Vec3::new(1.0, 2.0, 3.0)).unwrap();
		assert!(t1.dot(t2).abs() < 1e-5 && (t1.length() - 1.0).abs() < 1e-5 && (t2.length() - 1.0).abs() < 1e-5);
	}
}
