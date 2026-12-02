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
		i_xx += m_v * (d.y * d.y + d.z * d.z);
		i_yy += m_v * (d.x * d.x + d.z * d.z);
		i_zz += m_v * (d.x * d.x + d.y * d.y);
		i_xy += -m_v * d.x * d.y;
		i_xz += -m_v * d.x * d.z;
		i_yz += -m_v * d.y * d.z;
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
	let mut v_max_idx = 0usize;
	for (i, &v) in vertices.iter().enumerate() {
		let d = v.dot(local_dir);
		if d > max_proj {
			max_proj = d;
			v_max_idx = i;
		}
		min_proj = min_proj.min(d);
	}
	let extent = (max_proj - min_proj).max(1e-3);
	let plane_tol = (extent * 2e-3).clamp(1e-4, 3e-3);
	let v_max = vertices[v_max_idx];

	// Collect up to 16 candidate vertices nearest to the extreme plane along `local_dir`
	// so we can identify the exact geometric face incident to `v_max` even when tilted.
	let mut cand: [(f32, usize); 16] = [(-1e30, 0); 16];
	let mut cand_len = 0usize;
	for (i, &v) in vertices.iter().enumerate() {
		if i == v_max_idx {
			continue;
		}
		let d = v.dot(local_dir);
		if cand_len < 16 {
			cand[cand_len] = (d, i);
			cand_len += 1;
		} else {
			let mut min_pos = 0usize;
			for k in 1..16 {
				if cand[k].0 < cand[min_pos].0 {
					min_pos = k;
				}
			}
			if d > cand[min_pos].0 {
				cand[min_pos] = (d, i);
			}
		}
	}

	// Search for the true supporting face plane through `v_max` most aligned with `local_dir`.
	let mut best_face_n = local_dir;
	let mut best_align = -1.0_f32;
	for a in 0..cand_len {
		let ea = vertices[cand[a].1] - v_max;
		if ea.length_squared() <= 1e-8 {
			continue;
		}
		for b in (a + 1)..cand_len {
			let eb = vertices[cand[b].1] - v_max;
			let cross = ea.cross(eb);
			let len_sq = cross.length_squared();
			if len_sq <= 1e-10 {
				continue;
			}
			let mut n = cross * len_sq.sqrt().recip();
			let mut align = n.dot(local_dir);
			if align < 0.0 {
				n = -n;
				align = -align;
			}
			// Only consider faces reasonably aligned with the contact direction (<= ~45 deg)
			// and better than what we have already found.
			if align <= 0.70 || align <= best_align {
				continue;
			}
			// Verify `n` is a true supporting plane of the hull (no vertex strictly outside).
			let mut is_supporting = true;
			for &v in vertices {
				if (v - v_max).dot(n) > plane_tol {
					is_supporting = false;
					break;
				}
			}
			if is_supporting {
				best_align = align;
				best_face_n = n;
			}
		}
	}

	let mut coplanar = Vec::new();
	if best_align > 0.70 {
		for &v in vertices {
			if (v - v_max).dot(best_face_n).abs() <= plane_tol {
				coplanar.push(pose.transform_point(v));
			}
		}
	} else {
		for &v in vertices {
			if v.dot(local_dir) >= max_proj - plane_tol {
				coplanar.push(pose.transform_point(v));
			}
		}
	}

	let qx = (best_face_n.x * 16.0).round() as i32;
	let qy = (best_face_n.y * 16.0).round() as i32;
	let qz = (best_face_n.z * 16.0).round() as i32;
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

	let world_face_n = (pose.orientation * best_face_n).normalize_or_zero();
	let proj_n = if world_face_n.length_squared() > 0.5 {
		world_face_n
	} else {
		dir
	};
	let t1 = if proj_n.x.abs() >= 0.57735 {
		Vec3::new(proj_n.y, -proj_n.x, 0.0).normalize()
	} else {
		Vec3::new(0.0, proj_n.z, -proj_n.y).normalize()
	};
	let t2 = proj_n.cross(t1);
	let mut pts2: Vec<(f32, f32, Vec3)> = coplanar.into_iter().map(|p| (p.dot(t1), p.dot(t2), p)).collect();
	pts2.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

	let cross2 =
		|o: (f32, f32), a: (f32, f32), b: (f32, f32)| -> f32 { (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0) };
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
