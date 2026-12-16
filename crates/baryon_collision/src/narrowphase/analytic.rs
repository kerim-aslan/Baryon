// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::clipping::{BoxFaceClipInput, clip_box_box_faces};
use super::{CollisionInfo, NarrowPhase, closest_point_on_segment, closest_points_segments, make_surface_contact};
use crate::manifold::ContactManifold;
use crate::shape::Shape;
use baryon_math::{Pose, Vec3, try_normalize_vec3};

impl NarrowPhase {
	/// Analytic Sphere vs Sphere narrowphase (`normal` points `B -> A`).
	#[must_use]
	pub fn test_sphere_sphere(r_a: f32, pose_a: &Pose, r_b: f32, pose_b: &Pose) -> Option<CollisionInfo> {
		let delta = pose_a.position - pose_b.position;
		let dist_sq = delta.length_squared();
		let total_radius = r_a + r_b;
		if dist_sq >= total_radius * total_radius {
			return None;
		}
		let dist = dist_sq.sqrt();
		if dist > 1e-6 {
			let normal = delta / dist;
			let penetration = total_radius - dist;
			let contact_point = pose_b.position + normal * (r_b - 0.5 * penetration);
			Some(CollisionInfo {
				has_collision: true,
				normal,
				penetration,
				contact_point,
			})
		} else {
			let normal = Vec3::Y;
			Some(CollisionInfo {
				has_collision: true,
				normal,
				penetration: total_radius,
				contact_point: pose_b.position + normal * (r_b - 0.5 * total_radius),
			})
		}
	}

	/// Analytic Sphere vs Box narrowphase (`normal` points `B -> A`).
	#[must_use]
	pub fn test_sphere_box(r_a: f32, pose_a: &Pose, half_extents_b: Vec3, pose_b: &Pose) -> Option<CollisionInfo> {
		let local_sphere_pos = pose_b.inverse_transform_point(pose_a.position);
		let closest_local = local_sphere_pos.clamp(-half_extents_b, half_extents_b);
		let local_delta = local_sphere_pos - closest_local;
		let dist_sq = local_delta.length_squared();

		if dist_sq > r_a * r_a {
			return None;
		}

		if dist_sq > 1e-8 {
			let dist = dist_sq.sqrt();
			let local_normal = local_delta / dist;
			let normal = pose_b.orientation * local_normal;
			let penetration = r_a - dist;
			let w_b = pose_b.transform_point(closest_local);
			let contact_point = w_b - normal * (penetration * 0.5);
			Some(CollisionInfo {
				has_collision: true,
				normal,
				penetration,
				contact_point,
			})
		} else {
			let d = half_extents_b - local_sphere_pos.abs();
			let (min_d, local_normal) = if d.x <= d.y && d.x <= d.z {
				(
					d.x,
					Vec3::new(if local_sphere_pos.x >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0),
				)
			} else if d.y <= d.z {
				(
					d.y,
					Vec3::new(0.0, if local_sphere_pos.y >= 0.0 { 1.0 } else { -1.0 }, 0.0),
				)
			} else {
				(
					d.z,
					Vec3::new(0.0, 0.0, if local_sphere_pos.z >= 0.0 { 1.0 } else { -1.0 }),
				)
			};
			let normal = pose_b.orientation * local_normal;
			let penetration = r_a + min_d;
			let w_a = pose_a.position - normal * r_a;
			let contact_point = w_a + normal * (penetration * 0.5);
			Some(CollisionInfo {
				has_collision: true,
				normal,
				penetration,
				contact_point,
			})
		}
	}

	/// SAT + Sutherland-Hodgman Box vs Box narrowphase writing up to 4 contacts into `out_manifold`.
	pub fn test_box_box(
		ext_a: Vec3,
		pose_a: &Pose,
		ext_b: Vec3,
		pose_b: &Pose,
		out_manifold: &mut ContactManifold,
	) -> bool {
		let axes_a = [
			pose_a.orientation * Vec3::X,
			pose_a.orientation * Vec3::Y,
			pose_a.orientation * Vec3::Z,
		];
		let axes_b = [
			pose_b.orientation * Vec3::X,
			pose_b.orientation * Vec3::Y,
			pose_b.orientation * Vec3::Z,
		];
		let d_vec = pose_a.position - pose_b.position;
		let t = [d_vec.dot(axes_a[0]), d_vec.dot(axes_a[1]), d_vec.dot(axes_a[2])];

		let r = [
			[axes_a[0].dot(axes_b[0]), axes_a[0].dot(axes_b[1]), axes_a[0].dot(axes_b[2])],
			[axes_a[1].dot(axes_b[0]), axes_a[1].dot(axes_b[1]), axes_a[1].dot(axes_b[2])],
			[axes_a[2].dot(axes_b[0]), axes_a[2].dot(axes_b[1]), axes_a[2].dot(axes_b[2])],
		];
		let abs_r = [
			[r[0][0].abs(), r[0][1].abs(), r[0][2].abs()],
			[r[1][0].abs(), r[1][1].abs(), r[1][2].abs()],
			[r[2][0].abs(), r[2][1].abs(), r[2][2].abs()],
		];

		let mut min_penetration = 1e30_f32;
		let mut min_weighted_pen = 1e30_f32;
		let mut best_axis_index: isize = -1;
		let mut best_sign = 1.0_f32;
		let mut best_edge_inv_len = 1.0_f32;

		// 1. A's face axes (0..3).
		for i in 0..3 {
			let ra = ext_a[i];
			let rb = ext_b.x * abs_r[i][0] + ext_b.y * abs_r[i][1] + ext_b.z * abs_r[i][2];
			let pen = (ra + rb) - t[i].abs();
			if pen <= 0.0 {
				return false;
			}
			if pen < min_weighted_pen {
				min_weighted_pen = pen;
				min_penetration = pen;
				best_axis_index = i as isize;
				best_sign = if t[i] < 0.0 { -1.0 } else { 1.0 };
			}
		}

		// 2. B's face axes (3..6).
		for j in 0..3 {
			let d_dot_b = t[0] * r[0][j] + t[1] * r[1][j] + t[2] * r[2][j];
			let ra = ext_a.x * abs_r[0][j] + ext_a.y * abs_r[1][j] + ext_a.z * abs_r[2][j];
			let rb = ext_b[j];
			let pen = (ra + rb) - d_dot_b.abs();
			if pen <= 0.0 {
				return false;
			}
			if pen < min_weighted_pen {
				min_weighted_pen = pen;
				min_penetration = pen;
				best_axis_index = (3 + j) as isize;
				best_sign = if d_dot_b < 0.0 { -1.0 } else { 1.0 };
			}
		}

		// 3. Edge cross axes a_i x b_j (6..15).
		for i in 0..3 {
			let i1 = (i + 1) % 3;
			let i2 = (i + 2) % 3;
			for j in 0..3 {
				let len_sq = r[i2][j] * r[i2][j] + r[i1][j] * r[i1][j];
				if len_sq < 1e-6 {
					continue;
				}
				let j1 = (j + 1) % 3;
				let j2 = (j + 2) % 3;
				let s_signed = t[i2] * r[i1][j] - t[i1] * r[i2][j];
				let ra_raw = ext_a[i1] * abs_r[i2][j] + ext_a[i2] * abs_r[i1][j];
				let rb_raw = ext_b[j1] * abs_r[i][j2] + ext_b[j2] * abs_r[i][j1];
				let raw_pen = (ra_raw + rb_raw) - s_signed.abs();
				if raw_pen <= 0.0 {
					return false;
				}
				// Since ||a_i x b_j|| <= 1.0, pen >= raw_pen; defer sqrt when raw_pen * 1.05 already cannot beat min_weighted_pen.
				if raw_pen * 1.05 >= min_weighted_pen {
					continue;
				}
				let inv_len = len_sq.sqrt().recip();
				let pen = raw_pen * inv_len;
				let weighted_pen = pen * 1.05;
				if weighted_pen < min_weighted_pen {
					min_weighted_pen = weighted_pen;
					min_penetration = pen;
					best_axis_index = (6 + i * 3 + j) as isize;
					best_sign = if s_signed < 0.0 { -1.0 } else { 1.0 };
					best_edge_inv_len = inv_len;
				}
			}
		}

		if best_axis_index < 0 {
			return false;
		}

		let best_axis = if best_axis_index < 3 {
			axes_a[best_axis_index as usize] * best_sign
		} else if best_axis_index < 6 {
			axes_b[(best_axis_index - 3) as usize] * best_sign
		} else {
			let rel = (best_axis_index - 6) as usize;
			let ea = rel / 3;
			let eb = rel % 3;
			axes_a[ea].cross(axes_b[eb]) * (best_edge_inv_len * best_sign)
		};

		out_manifold.normal = best_axis;
		out_manifold.penetration = min_penetration;

		if best_axis_index < 6 {
			clip_box_box_faces(
				&BoxFaceClipInput {
					ext_a,
					pose_a,
					ext_b,
					pose_b,
					axes_a: &axes_a,
					axes_b: &axes_b,
					best_axis,
					best_axis_index: best_axis_index as usize,
				},
				out_manifold,
			);
		} else {
			let rel_idx = (best_axis_index - 6) as usize;
			let e_a = rel_idx / 3;
			let e_b = rel_idx % 3;
			let mut pt_edge_a = pose_a.position;
			let mut pt_edge_b = pose_b.position;
			let ext_arr_a = [ext_a.x, ext_a.y, ext_a.z];
			let ext_arr_b = [ext_b.x, ext_b.y, ext_b.z];
			for k in 0..3 {
				if k != e_a {
					let sign = if best_axis.dot(axes_a[k]) > 0.0 { -1.0 } else { 1.0 };
					pt_edge_a += axes_a[k] * (sign * ext_arr_a[k]);
				}
				if k != e_b {
					let sign = if best_axis.dot(axes_b[k]) > 0.0 { 1.0 } else { -1.0 };
					pt_edge_b += axes_b[k] * (sign * ext_arr_b[k]);
				}
			}
			let d1 = axes_a[e_a];
			let d2 = axes_b[e_b];
			let r = pt_edge_a - pt_edge_b;
			let b = d1.dot(d2);
			let c = d1.dot(r);
			let f = d2.dot(r);
			let denom = 1.0 - b * b;
			let mut s_a = 0.0_f32;
			let mut s_b = 0.0_f32;
			if denom > 1e-6 {
				s_a = ((b * f - c) / denom).clamp(-ext_arr_a[e_a], ext_arr_a[e_a]);
				s_b = (b * s_a + f).clamp(-ext_arr_b[e_b], ext_arr_b[e_b]);
				s_a = (b * s_b - c).clamp(-ext_arr_a[e_a], ext_arr_a[e_a]);
			}
			let world_pos = ((pt_edge_a + d1 * s_a) + (pt_edge_b + d2 * s_b)) * 0.5;
			let fid = (1u64 << 48) | ((best_axis_index as u64) << 16) | 1;
			out_manifold.add_contact(make_surface_contact(
				world_pos,
				best_axis,
				min_penetration,
				pose_a,
				pose_b,
				fid,
			));
		}

		if out_manifold.contact_count == 0 {
			let box_a = Shape::Box { half_extents: ext_a };
			let box_b = Shape::Box { half_extents: ext_b };
			let p_a = box_a.support_point(pose_a, -best_axis);
			let p_b = box_b.support_point(pose_b, best_axis);
			let world_pos = (p_a + p_b) * 0.5;
			let fid = (2u64 << 48) | ((best_axis_index.max(0) as u64) << 16);
			out_manifold.add_contact(make_surface_contact(
				world_pos,
				best_axis,
				min_penetration,
				pose_a,
				pose_b,
				fid,
			));
		}

		out_manifold.compute_tangents();
		true
	}

	/// Analytic Capsule vs Sphere narrowphase (`normal` points `B -> A`).
	#[must_use]
	pub fn test_capsule_sphere(
		cap_radius: f32,
		cap_height: f32,
		pose_cap: &Pose,
		sphere_radius: f32,
		pose_sphere: &Pose,
	) -> Option<CollisionInfo> {
		let axis = pose_cap.orientation * Vec3::Y;
		let half_h = cap_height * 0.5;
		let a0 = pose_cap.position - axis * half_h;
		let a1 = pose_cap.position + axis * half_h;
		let closest_on_cap = closest_point_on_segment(a0, a1, pose_sphere.position);
		let delta = closest_on_cap - pose_sphere.position;
		let dist_sq = delta.length_squared();
		let total_r = cap_radius + sphere_radius;
		if dist_sq >= total_r * total_r {
			return None;
		}
		let dist = dist_sq.sqrt();
		let normal = if dist > 1e-6 { delta / dist } else { Vec3::Y };
		let penetration = total_r - dist;
		let contact_point = pose_sphere.position + normal * (sphere_radius - 0.5 * penetration);
		Some(CollisionInfo {
			has_collision: true,
			normal,
			penetration,
			contact_point,
		})
	}

	/// Analytic Capsule vs Capsule narrowphase (`normal` points `B -> A`).
	#[must_use]
	pub fn test_capsule_capsule(
		r_a: f32,
		h_a: f32,
		pose_a: &Pose,
		r_b: f32,
		h_b: f32,
		pose_b: &Pose,
	) -> Option<CollisionInfo> {
		let axis_a = pose_a.orientation * Vec3::Y;
		let axis_b = pose_b.orientation * Vec3::Y;
		let a0 = pose_a.position - axis_a * (h_a * 0.5);
		let a1 = pose_a.position + axis_a * (h_a * 0.5);
		let b0 = pose_b.position - axis_b * (h_b * 0.5);
		let b1 = pose_b.position + axis_b * (h_b * 0.5);

		let (pa, pb) = closest_points_segments(a0, a1, b0, b1);
		let delta = pa - pb;
		let dist_sq = delta.length_squared();
		let total_r = r_a + r_b;
		if dist_sq >= total_r * total_r {
			return None;
		}
		let dist = dist_sq.sqrt();
		let normal = if dist > 1e-6 {
			delta / dist
		} else {
			try_normalize_vec3(axis_a.cross(axis_b))
				.unwrap_or_else(|| axis_a.normalize_or_zero().any_orthonormal_pair().0)
		};
		let penetration = total_r - dist;
		let contact_point = pb + normal * (r_b - 0.5 * penetration);
		Some(CollisionInfo {
			has_collision: true,
			normal,
			penetration,
			contact_point,
		})
	}

	/// Analytic Capsule vs Box narrowphase (`normal` points `B -> A`, i.e. Box -> Capsule).
	#[must_use]
	pub fn test_capsule_box(
		cap_radius: f32,
		cap_height: f32,
		pose_cap: &Pose,
		half_extents: Vec3,
		pose_box: &Pose,
	) -> Option<CollisionInfo> {
		let axis_world = pose_cap.orientation * Vec3::Y;
		let half_h = cap_height * 0.5;
		let p0_local = pose_box.inverse_transform_point(pose_cap.position - axis_world * half_h);
		let p1_local = pose_box.inverse_transform_point(pose_cap.position + axis_world * half_h);

		let seg = p1_local - p0_local;
		let seg_len_sq = seg.length_squared();
		let mut best_t = 0.0_f32;
		let mut best_dist_sq = f32::INFINITY;

		let eval = |t: f32| -> (f32, Vec3, Vec3) {
			let p = p0_local + seg * t;
			let c = p.clamp(-half_extents, half_extents);
			((p - c).length_squared(), p, c)
		};

		if seg_len_sq <= 1e-10 {
			let (d2, _, _) = eval(0.0);
			best_dist_sq = d2;
		} else {
			// Exact piecewise-quadratic minimization across the sorted box slab plane crossings in [0, 1].
			let mut breakpoints = [0.0_f32; 8];
			breakpoints[0] = 0.0;
			breakpoints[1] = 1.0;
			let mut bp_len = 2usize;
			for axis in 0..3 {
				let s = seg[axis];
				if s.abs() > 1e-12 {
					let inv_s = 1.0 / s;
					for bound in [-half_extents[axis], half_extents[axis]] {
						let tc = (bound - p0_local[axis]) * inv_s;
						if tc > 0.0 && tc < 1.0 && bp_len < 8 {
							breakpoints[bp_len] = tc;
							bp_len += 1;
						}
					}
				}
			}
			for i in 1..bp_len {
				let key = breakpoints[i];
				let mut j = i;
				while j > 0 && breakpoints[j - 1] > key {
					breakpoints[j] = breakpoints[j - 1];
					j -= 1;
				}
				breakpoints[j] = key;
			}

			for &cand_t in &breakpoints[..bp_len] {
				let d2 = eval(cand_t).0;
				if d2 < best_dist_sq {
					best_dist_sq = d2;
					best_t = cand_t;
				}
			}

			for w in breakpoints[..bp_len].windows(2) {
				let (t_a, t_b) = (w[0], w[1]);
				if t_b - t_a <= 1e-7 {
					continue;
				}
				let t_mid = 0.5 * (t_a + t_b);
				let p_mid = p0_local + seg * t_mid;
				let mut quad_a = 0.0_f32;
				let mut quad_b = 0.0_f32;
				for axis in 0..3 {
					let s = seg[axis];
					if p_mid[axis] > half_extents[axis] {
						quad_a += s * s;
						quad_b += s * (p0_local[axis] - half_extents[axis]);
					} else if p_mid[axis] < -half_extents[axis] {
						quad_a += s * s;
						quad_b += s * (p0_local[axis] + half_extents[axis]);
					}
				}
				let cand_t = if quad_a > 1e-12 {
					(-quad_b / quad_a).clamp(t_a, t_b)
				} else {
					t_mid
				};
				let d2 = eval(cand_t).0;
				if d2 < best_dist_sq {
					best_dist_sq = d2;
					best_t = cand_t;
				}
			}
		}

		if best_dist_sq >= cap_radius * cap_radius {
			return None;
		}

		let (_, local_seg_pt, local_box_pt) = eval(best_t);
		let local_delta = local_seg_pt - local_box_pt;
		if best_dist_sq > 1e-8 {
			let dist = best_dist_sq.sqrt();
			let local_n = local_delta / dist;
			let normal = pose_box.orientation * local_n;
			let penetration = cap_radius - dist;
			let w_b = pose_box.transform_point(local_box_pt);
			let contact_point = w_b - normal * (penetration * 0.5);
			Some(CollisionInfo {
				has_collision: true,
				normal,
				penetration,
				contact_point,
			})
		} else {
			// Segment pierces the box interior: find the midpoint of the interior slab interval
			// so we don't sit on an exit face with zero depth.
			let mut t_enter = 0.0_f32;
			let mut t_exit = 1.0_f32;
			let mut slab_valid = seg_len_sq > 1e-10;
			if slab_valid {
				for axis in 0..3 {
					let o = p0_local[axis];
					let s = seg[axis];
					let he = half_extents[axis];
					if s.abs() < 1e-10 {
						if o < -he || o > he {
							slab_valid = false;
							break;
						}
					} else {
						let inv_s = 1.0 / s;
						let t0 = (-he - o) * inv_s;
						let t1 = (he - o) * inv_s;
						t_enter = t_enter.max(t0.min(t1));
						t_exit = t_exit.min(t0.max(t1));
						if t_enter > t_exit {
							slab_valid = false;
							break;
						}
					}
				}
			}
			let interior_pt = if slab_valid {
				p0_local + seg * (0.5 * (t_enter + t_exit))
			} else {
				local_seg_pt
			};
			let d = half_extents - interior_pt.abs();
			let (min_d, local_n) = if d.x <= d.y && d.x <= d.z {
				(d.x, Vec3::new(if interior_pt.x >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0))
			} else if d.y <= d.z {
				(d.y, Vec3::new(0.0, if interior_pt.y >= 0.0 { 1.0 } else { -1.0 }, 0.0))
			} else {
				(d.z, Vec3::new(0.0, 0.0, if interior_pt.z >= 0.0 { 1.0 } else { -1.0 }))
			};
			let normal = pose_box.orientation * local_n;
			let penetration = cap_radius + min_d.max(0.0);
			let w_a = pose_box.transform_point(interior_pt) - normal * cap_radius;
			let contact_point = w_a + normal * (penetration * 0.5);
			Some(CollisionInfo {
				has_collision: true,
				normal,
				penetration,
				contact_point,
			})
		}
	}
}
