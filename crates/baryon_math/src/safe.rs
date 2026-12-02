// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use crate::{DQuat, Mat3, Quat, Vec3};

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
	if !m.is_finite() {
		return None;
	}
	let col_norm_sq = m
		.x_axis
		.length_squared()
		.max(m.y_axis.length_squared())
		.max(m.z_axis.length_squared());
	if !col_norm_sq.is_finite() || col_norm_sq <= 1e-30 {
		return None;
	}
	let scale_cubed = col_norm_sq * col_norm_sq.sqrt();
	let det = m.determinant();
	if !det.is_finite() || det.abs() <= 1e-15 * scale_cubed {
		return None;
	}
	let inv = m.inverse();
	inv.is_finite().then_some(inv)
}

/// Integrates a unit orientation quaternion `q` by an angular displacement vector `dtheta`
/// (in radians) using the exact SO(3) exponential map evaluated in `f64` for minimal drift.
#[inline]
#[must_use]
pub fn integrate_quat_delta(q: Quat, dtheta: Vec3) -> Quat {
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
