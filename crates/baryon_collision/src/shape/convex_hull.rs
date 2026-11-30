// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{MAX_SUPPORTING_FACE_VERTS, SupportingFace};
use baryon_core::PhysicsError;
use baryon_math::{Aabb, Mat3, Pose, Vec3, try_inverse_mat3};

pub(super) fn validate(vertices: &[Vec3]) -> Result<(), PhysicsError> {
	if vertices.is_empty() || vertices.iter().any(|v| !v.is_finite()) {
		return Err(PhysicsError::DegenerateGeometry);
	}
	Ok(())
}

pub(super) fn local_aabb(vertices: &[Vec3]) -> Aabb {
	Aabb::from_points(vertices)
}

pub(super) fn compute_inertia(vertices: &[Vec3], mass: f32, min_i: f32) -> Option<Mat3> {
	if vertices.len() < 4 {
		return None;
	}
	let n = vertices.len() as f32;
	let mut sum = Vec3::ZERO;
	for &v in vertices {
		sum += v;
	}
	let centroid = sum / n;
	let m_v = mass / n;
	let mut i_xx = 0.0_f32;
	let mut i_yy = 0.0_f32;
	let mut i_zz = 0.0_f32;
	let mut i_xy = 0.0_f32;
	let mut i_xz = 0.0_f32;
	let mut i_yz = 0.0_f32;
	for &v in vertices {
		let d = v - centroid;
		i_xx = m_v.mul_add(d.y.mul_add(d.y, d.z * d.z), i_xx);
		i_yy = m_v.mul_add(d.x.mul_add(d.x, d.z * d.z), i_yy);
		i_zz = m_v.mul_add(d.x.mul_add(d.x, d.y * d.y), i_zz);
		i_xy = (-m_v * d.x).mul_add(d.y, i_xy);
		i_xz = (-m_v * d.x).mul_add(d.z, i_xz);
		i_yz = (-m_v * d.y).mul_add(d.z, i_yz);
	}
	let mat = Mat3::from_cols(
		Vec3::new(i_xx.max(min_i), i_xy, i_xz),
		Vec3::new(i_xy, i_yy.max(min_i), i_yz),
		Vec3::new(i_xz, i_yz, i_zz.max(min_i)),
	);
	try_inverse_mat3(mat).map(|_| mat)
}

pub(super) fn support_point(vertices: &[Vec3], pose: &Pose, world_dir: Vec3) -> Vec3 {
	if vertices.is_empty() {
		return pose.position;
	}
	let local_dir = pose.orientation.conjugate() * world_dir;
	let mut max_dot = -1e30_f32;
	let mut best = vertices[0];
	for &v in vertices {
		let d = v.dot(local_dir);
		if d > max_dot {
			max_dot = d;
			best = v;
		}
	}
	pose.transform_point(best)
}

pub(super) fn fill_supporting_face(
	vertices: &[Vec3],
	pose: &Pose,
	dir: Vec3,
	local_dir: Vec3,
	face: &mut SupportingFace,
) {
	if vertices.is_empty() {
		return;
	}
	let mut max_proj = -1e30_f32;
	let mut min_proj = 1e30_f32;
	for &v in vertices {
		let d = v.dot(local_dir);
		max_proj = max_proj.max(d);
		min_proj = min_proj.min(d);
	}
	let tol = ((max_proj - min_proj) * 0.01).clamp(1e-4, 0.015);
	let mut coplanar = Vec::new();
	for &v in vertices {
		if v.dot(local_dir) >= max_proj - tol {
			coplanar.push(pose.transform_point(v));
		}
	}

	let qx = (local_dir.x * 16.0).round() as i32;
	let qy = (local_dir.y * 16.0).round() as i32;
	let qz = (local_dir.z * 16.0).round() as i32;
	face.face_id = ((qx as u32).wrapping_mul(73_856_093)
		^ (qy as u32).wrapping_mul(19_349_663)
		^ (qz as u32).wrapping_mul(83_492_791))
	.max(1);

	if coplanar.len() <= 2 {
		for p in coplanar {
			face.push(p);
		}
		return;
	}

	let t1 = if dir.x.abs() >= 0.57735 {
		Vec3::new(dir.y, -dir.x, 0.0).normalize()
	} else {
		Vec3::new(0.0, dir.z, -dir.y).normalize()
	};
	let t2 = dir.cross(t1);
	let mut pts2: Vec<(f32, f32, Vec3)> = coplanar.into_iter().map(|p| (p.dot(t1), p.dot(t2), p)).collect();
	pts2.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

	let cross2 = |o: (f32, f32), a: (f32, f32), b: (f32, f32)| -> f32 {
		(a.0 - o.0).mul_add(b.1 - o.1, -((a.1 - o.1) * (b.0 - o.0)))
	};
	let mut hull: Vec<(f32, f32, Vec3)> = Vec::with_capacity(pts2.len() * 2);
	for &pt in &pts2 {
		while hull.len() >= 2 {
			let o = hull[hull.len() - 2];
			let a = hull[hull.len() - 1];
			if cross2((o.0, o.1), (a.0, a.1), (pt.0, pt.1)) <= 1e-6 {
				hull.pop();
			} else {
				break;
			}
		}
		hull.push(pt);
	}
	let lower_len = hull.len();
	for &pt in pts2.iter().rev().skip(1) {
		while hull.len() > lower_len {
			let o = hull[hull.len() - 2];
			let a = hull[hull.len() - 1];
			if cross2((o.0, o.1), (a.0, a.1), (pt.0, pt.1)) <= 1e-6 {
				hull.pop();
			} else {
				break;
			}
		}
		hull.push(pt);
	}
	if hull.len() > 1 {
		hull.pop();
	}
	for (_, _, wp) in hull.into_iter().take(MAX_SUPPORTING_FACE_VERTS) {
		face.push(wp);
	}
}
