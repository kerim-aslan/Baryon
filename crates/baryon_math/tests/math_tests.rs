// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for `baryon_math`.

use baryon_math::{
	Aabb, DMat3, DQuat, DVec3, Mat3, Mat3A, Mat4, Plane, Pose, Quat, Ray, SymMat3, Vec2, Vec3, Vec3A, Vec4,
	integrate_quat_delta, orthonormal_basis, safe_div_vec3, solve_sym3, try_inverse_mat3, try_normalize_quat,
	try_normalize_vec3,
};
use core::f32::consts::{FRAC_PI_2, PI};

#[test]
fn vector_algebra_and_orthonormal_basis() {
	let v2 = Vec2::new(3.0, 4.0);
	assert!((v2.length() - 5.0).abs() < 1e-6);
	assert_eq!(v2.extend(5.0), Vec3::new(3.0, 4.0, 5.0));
	assert_eq!(v2.normalize().dot(Vec2::X), 0.6);

	let a = Vec3::new(1.0, 2.0, 3.0);
	let b = Vec3::new(4.0, -5.0, 6.0);
	assert!((a.dot(b) - 12.0).abs() < 1e-6);
	let c = a.cross(b);
	assert!(c.dot(a).abs() < 1e-5);
	assert!(c.dot(b).abs() < 1e-5);
	assert_eq!(a.extend(1.0).truncate(), a);
	assert_eq!(a.truncate(), Vec2::new(1.0, 2.0));

	let dv = DVec3::new(1.0, -2.0, 2.0);
	assert!((dv.length() - 3.0).abs() < 1e-12);
	assert_eq!(dv.as_vec3(), Vec3::new(1.0, -2.0, 2.0));

	let v4 = Vec4::new(1.0, 2.0, 3.0, 4.0);
	assert!((v4.length_squared() - 30.0).abs() < 1e-6);

	for axis in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::NEG_Z, Vec3::new(1.0, 2.0, 3.0)] {
		let (t1, t2) = orthonormal_basis(axis).expect("valid normal");
		let n = axis.normalize();
		assert!(n.dot(t1).abs() < 1e-6);
		assert!(n.dot(t2).abs() < 1e-6);
		assert!(t1.dot(t2).abs() < 1e-6);
		assert!((t1.cross(t2) - n).length() < 1e-5);
	}
	assert!(orthonormal_basis(Vec3::ZERO).is_none());
}

#[test]
fn quat_and_so3_integration_stability() {
	let qx = Quat::from_axis_angle(Vec3::X, FRAC_PI_2);
	let rotated = qx * Vec3::Y;
	assert!((rotated - Vec3::Z).length() < 1e-5);
	assert_eq!(Quat::IDENTITY.to_array(), [0.0, 0.0, 0.0, 1.0]);
	assert!((Quat::IDENTITY.angle_between(qx) - FRAC_PI_2).abs() < 1e-5);
	assert!((Quat::IDENTITY.angle_between(-qx) - FRAC_PI_2).abs() < 1e-5);

	let mat = Mat3::from_quat(qx);
	let q_from_mat = Quat::from_mat3(&mat);
	assert!(q_from_mat.abs_diff_eq(qx, 1e-5) || q_from_mat.abs_diff_eq(-qx, 1e-5));

	let arc = Quat::from_rotation_arc(Vec3::X, Vec3::NEG_X);
	assert!(((arc * Vec3::X) - Vec3::NEG_X).length() < 1e-5);

	let slerped = Quat::IDENTITY.slerp(qx, 0.5);
	let expected = Quat::from_rotation_x(FRAC_PI_2 * 0.5);
	assert!(slerped.abs_diff_eq(expected, 1e-5));

	// Tiny angle Taylor regime + multi-step norm stability.
	let mut q = Quat::IDENTITY;
	let tiny = Vec3::new(1e-5, -2e-5, 1.5e-5);
	for _ in 0..10_000 {
		q = integrate_quat_delta(q, tiny);
	}
	assert!((q.length() - 1.0).abs() < 1e-6);

	// Full 2*PI integration returns near identity.
	let steps = 120;
	let mut q_spin = Quat::IDENTITY;
	let delta = Vec3::new(0.0, (2.0 * PI) / (steps as f32), 0.0);
	for _ in 0..steps {
		q_spin = integrate_quat_delta(q_spin, delta);
	}
	assert!(((q_spin * Vec3::X) - Vec3::X).length() < 1e-5);

	let dq = DQuat::from_xyzw(0.0, 0.0, 0.0, 1.0);
	assert_eq!(dq.as_quat(), Quat::IDENTITY);
}

#[test]
fn mat3_safe_inverse_small_scale_and_singular() {
	// Small sphere inertia (m = 0.05 kg, r = 0.05 m => I = 2/5 * m * r^2 = 5e-5 * I3)
	let inertia = Mat3::from_diagonal(Vec3::splat(5e-5));
	let inv = try_inverse_mat3(inertia).expect("small inertia must remain invertible");
	let prod = inertia * inv;
	assert!((prod.x_axis - Vec3::X).length() < 1e-4);
	assert!((prod.y_axis - Vec3::Y).length() < 1e-4);
	assert!((prod.z_axis - Vec3::Z).length() < 1e-4);

	// Singular and non-finite checks.
	assert!(try_inverse_mat3(Mat3::ZERO).is_none());
	let singular = Mat3::from_cols(Vec3::X, Vec3::Y, Vec3::X + Vec3::Y);
	assert!(try_inverse_mat3(singular).is_none());
	let nan_mat = Mat3::from_diagonal(Vec3::new(1.0, f32::NAN, 1.0));
	assert!(try_inverse_mat3(nan_mat).is_none());

	let dmat = DMat3::from_diagonal(DVec3::new(2.0, 4.0, 8.0));
	let dinv = dmat.inverse();
	assert!((dinv.x_axis.x - 0.5).abs() < 1e-12);
	assert!((dinv.y_axis.y - 0.25).abs() < 1e-12);
	assert!((dinv.z_axis.z - 0.125).abs() < 1e-12);
}

#[test]
fn mat4_and_pose_transforms() {
	let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
	let proj = Mat4::perspective_rh(FRAC_PI_2, 16.0 / 9.0, 0.1, 100.0);
	let vp = proj * view;
	assert!(vp.is_finite());
	let ndc = vp.project_point3(Vec3::ZERO);
	assert!(ndc.x.abs() < 1e-5);
	assert!(ndc.y.abs() < 1e-5);
	assert!(ndc.z > 0.0 && ndc.z < 1.0);

	let p1 = Pose::new(Vec3::new(1.0, 2.0, 3.0), Quat::from_rotation_y(FRAC_PI_2));
	let p2 = Pose::new(Vec3::new(0.5, -1.0, 2.0), Quat::from_rotation_x(0.4));
	let composed = p1.compose(&p2);
	let local = Vec3::new(2.0, -3.0, 1.5);
	assert!((composed.transform_point(local) - p1.transform_point(p2.transform_point(local))).length() < 1e-4);

	let inv = p1.try_inverse().expect("pose invertible");
	let id = p1.compose(&inv);
	assert!(id.position.length() < 1e-5);
	assert!(id.orientation.abs_diff_eq(Quat::IDENTITY, 1e-5));
}

#[test]
fn aabb_ray_and_plane_queries() {
	let box_aabb = Aabb::from_center_half_extents(Vec3::ZERO, Vec3::ONE);
	assert!((box_aabb.surface_area() - 24.0).abs() < 1e-5);
	assert!((box_aabb.volume() - 8.0).abs() < 1e-5);

	let pose = Pose::new(
		Vec3::new(10.0, 0.0, 0.0),
		Quat::from_rotation_z(core::f32::consts::FRAC_PI_4),
	);
	let world_aabb = box_aabb.transform_by_pose(&pose);
	let sqrt2 = 2.0_f32.sqrt();
	assert!((world_aabb.center() - Vec3::new(10.0, 0.0, 0.0)).length() < 1e-5);
	assert!((world_aabb.half_extents().x - sqrt2).abs() < 1e-5);

	// Ray tests: diagonal hit, miss, parallel-axis hit/miss, inside-box hit
	let hit_diag = Ray::try_new(Vec3::new(-5.0, -5.0, -5.0), Vec3::ONE, 20.0).unwrap();
	assert!(box_aabb.test_ray(&hit_diag).is_some());

	let miss_ray = Ray::try_new(Vec3::new(-5.0, 5.0, 0.0), Vec3::X, 20.0).unwrap();
	assert!(box_aabb.test_ray(&miss_ray).is_none());

	let parallel_hit = Ray::try_new(Vec3::new(-5.0, 0.0, 0.0), Vec3::X, 20.0).unwrap();
	assert!((box_aabb.test_ray(&parallel_hit).unwrap() - 4.0).abs() < 1e-5);

	let parallel_miss = Ray::try_new(Vec3::new(-5.0, 2.0, 0.0), Vec3::X, 20.0).unwrap();
	assert!(box_aabb.test_ray(&parallel_miss).is_none());

	let inside_ray = Ray::try_new(Vec3::ZERO, Vec3::Y, 10.0).unwrap();
	assert_eq!(box_aabb.test_ray(&inside_ray), Some(0.0));

	assert!(Ray::try_new(Vec3::ZERO, Vec3::ZERO, 10.0).is_none());
	assert!(Ray::try_new(Vec3::ZERO, Vec3::X, 0.0).is_none());
	assert!(Ray::try_new(Vec3::new(f32::NAN, 0.0, 0.0), Vec3::X, 10.0).is_none());

	let plane = Plane::try_from_points(
		Vec3::new(0.0, 2.0, 0.0),
		Vec3::new(0.0, 2.0, 1.0),
		Vec3::new(1.0, 2.0, 0.0),
	)
	.unwrap();
	assert!((plane.signed_distance(Vec3::new(3.0, 5.0, -1.0)) - 3.0).abs() < 1e-5);
	assert!((plane.project_point(Vec3::new(3.0, 5.0, -1.0)) - Vec3::new(3.0, 2.0, -1.0)).length() < 1e-5);
}

#[test]
fn safe_helpers_and_solve_sym3() {
	assert!(try_normalize_vec3(Vec3::ZERO).is_none());
	assert!(try_normalize_quat(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)).is_none());
	assert!(safe_div_vec3(Vec3::ONE, 0.0).is_none());
	assert_eq!(
		safe_div_vec3(Vec3::new(2.0, 4.0, 6.0), 2.0),
		Some(Vec3::new(1.0, 2.0, 3.0))
	);

	// Full-rank symmetric 3x3
	let k_full = Mat3::from_cols(
		Vec3::new(4.0, 1.0, 0.0),
		Vec3::new(1.0, 3.0, 1.0),
		Vec3::new(0.0, 1.0, 2.0),
	);
	let rhs = Vec3::new(1.0, 2.0, 3.0);
	let x = solve_sym3(k_full, rhs);
	assert!(((k_full * x) - rhs).length() < 1e-5);

	// Rank-2 (e.g. Lock2D: Z locked)
	let k_2d = Mat3::from_cols(Vec3::new(4.0, 1.0, 0.0), Vec3::new(1.0, 3.0, 0.0), Vec3::ZERO);
	let x_2d = solve_sym3(k_2d, Vec3::new(5.0, 5.0, 99.0));
	assert!((x_2d.z).abs() < 1e-6);
	assert!(4.0f32.mul_add(x_2d.x, x_2d.y - 5.0).abs() < 1e-5);
	assert!(3.0f32.mul_add(x_2d.y, x_2d.x - 5.0).abs() < 1e-5);

	// Rank-1 and zero matrix
	let k_1d = Mat3::from_diagonal(Vec3::new(0.0, 5.0, 0.0));
	assert_eq!(solve_sym3(k_1d, Vec3::new(1.0, 10.0, 1.0)), Vec3::new(0.0, 2.0, 0.0));
	assert_eq!(solve_sym3(Mat3::ZERO, Vec3::ONE), Vec3::ZERO);

	// NaN inputs must return ZERO rather than propagating NaN
	assert_eq!(solve_sym3(k_1d, Vec3::new(f32::NAN, 1.0, 0.0)), Vec3::ZERO);
	assert_eq!(
		solve_sym3(Mat3::from_diagonal(Vec3::splat(f32::NAN)), Vec3::ONE),
		Vec3::ZERO
	);
}

#[test]
fn aabb_empty_and_nan_ray_safety() {
	assert!(Aabb::EMPTY.is_empty());
	assert_eq!(Aabb::EMPTY.surface_area(), 0.0);
	assert_eq!(Aabb::EMPTY.volume(), 0.0);
	let inv_dir = Vec3::new(1.0, 0.0, 0.0);
	let mask = 0b110;
	assert_eq!(Aabb::EMPTY.test_ray_inv(Vec3::ZERO, inv_dir, mask, 10.0), None);
	let unit = Aabb::from_center_half_extents(Vec3::ZERO, Vec3::ONE);
	assert_eq!(
		unit.test_ray_inv(Vec3::new(f32::NAN, 0.0, 0.0), inv_dir, mask, 10.0),
		None
	);
	assert_eq!(unit.test_ray_inv(Vec3::ZERO, inv_dir, mask, -1.0), None);
}

#[test]
fn quat_antiparallel_canonical_and_vec3_cross_self() {
	let a = Vec3::new(0.0, 1.0, 0.0);
	let b = Vec3::new(0.0, -0.999_999_8, 0.0);
	let q = Quat::from_rotation_arc(a, b);
	assert!(q.is_finite());
	assert!((q * a - Vec3::NEG_Y).length() < 1e-4);

	let (_, angle_neg_id) = (-Quat::IDENTITY).to_axis_angle();
	assert!(
		angle_neg_id.abs() < 1e-5,
		"expected canonical angle 0, got {angle_neg_id}"
	);

	assert!(
		Quat::IDENTITY
			.angle_between(Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0))
			.is_nan()
	);

	let v = Vec3::new(1.234_567, -2.345_678, 3.456_789);
	assert_eq!(v.cross(v), Vec3::ZERO);
	let dv = DVec3::new(1.234_567_89, -2.345_678_91, 3.456_789_12);
	assert_eq!(dv.cross(dv), DVec3::ZERO);
}

#[cfg(feature = "serde")]
#[test]
fn serde_roundtrip() {
	let pose = Pose::new(Vec3::new(1.0, 2.0, 3.0), Quat::from_rotation_y(0.5));
	let aabb = Aabb::from_center_half_extents(Vec3::ZERO, Vec3::ONE);
	let ray = Ray::try_new(Vec3::ZERO, Vec3::Z, 10.0).unwrap();
	let plane = Plane::try_from_point_normal(Vec3::Y, Vec3::Y).unwrap();
	let mat = Mat3::from_quat(pose.orientation);

	let j_pose = serde_json::to_string(&pose).unwrap();
	assert_eq!(serde_json::from_str::<Pose>(&j_pose).unwrap(), pose);

	let j_aabb = serde_json::to_string(&aabb).unwrap();
	assert_eq!(serde_json::from_str::<Aabb>(&j_aabb).unwrap(), aabb);

	let j_ray = serde_json::to_string(&ray).unwrap();
	assert_eq!(serde_json::from_str::<Ray>(&j_ray).unwrap(), ray);

	let j_plane = serde_json::to_string(&plane).unwrap();
	assert_eq!(serde_json::from_str::<Plane>(&j_plane).unwrap(), plane);

	let j_mat = serde_json::to_string(&mat).unwrap();
	assert_eq!(serde_json::from_str::<Mat3>(&j_mat).unwrap(), mat);
}

#[test]
fn vec3a_mat3a_sym_mat3_and_aabb_simd_parity() {
	let va = Vec3A::new(1.5, -2.5, 3.0);
	let vb = Vec3A::new(-0.5, 4.0, 2.0);
	assert_eq!(va.to_vec3(), Vec3::new(1.5, -2.5, 3.0));
	assert_eq!(Vec3::from_vec3a(va.cross(vb)), va.to_vec3().cross(vb.to_vec3()));
	assert!((va.dot(vb) - va.to_vec3().dot(vb.to_vec3())).abs() < 1e-6);
	assert!((va.normalize().length() - 1.0).abs() < 1e-6);

	let q = (Quat::from_rotation_y(0.7) * Quat::from_rotation_x(-0.4)).normalize();
	let rot = Mat3::from_quat(q);
	let diag = Vec3::new(2.0, 5.0, 8.0);
	let sym = SymMat3::rotate_diagonal(&rot, diag);
	let expected = rot * Mat3::from_diagonal(diag) * rot.transpose();
	let got = sym.to_mat3();
	assert!((got.x_axis - expected.x_axis).length() < 1e-5);
	assert!((got.y_axis - expected.y_axis).length() < 1e-5);
	assert!((got.z_axis - expected.z_axis).length() < 1e-5);
	let v = Vec3::new(1.2, -0.8, 2.3);
	assert!((sym * v - expected * v).length() < 1e-5);

	let ma = Mat3A::from_mat3(&expected);
	assert!((ma.mul_vec3(v) - expected * v).length() < 1e-5);
	assert!((ma.determinant() - expected.determinant()).abs() < 1e-4);

	let a = Aabb::new(Vec3::ZERO, Vec3::ONE);
	let b = Aabb::new(Vec3::splat(0.25), Vec3::splat(0.75));
	let c = Aabb::new(Vec3::new(1.0, 0.0, 0.0), Vec3::new(2.0, 1.0, 1.0));
	let nan_box = Aabb::new(Vec3::new(f32::NAN, 0.0, 0.0), Vec3::ONE);
	assert!(a.intersects(&c));
	assert!(a.contains(&b));
	assert!(!a.contains(&c));
	assert!(!a.intersects(&nan_box));
	assert!(!a.contains(&nan_box));
	assert_eq!(a.merged(&c), Aabb::new(Vec3::ZERO, Vec3::new(2.0, 1.0, 1.0)));

	// Fast f32 and f64 regimes of integrate_quat_delta
	let q_small = integrate_quat_delta(q, Vec3::new(0.01, -0.02, 0.015));
	assert!((q_small.length() - 1.0).abs() < 1e-6);
	let q_large = integrate_quat_delta(q, Vec3::new(0.3, -0.4, 0.25));
	assert!((q_large.length() - 1.0).abs() < 1e-6);
}
