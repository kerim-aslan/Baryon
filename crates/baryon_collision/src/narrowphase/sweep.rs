// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::NarrowPhase;
use crate::query::SweepHit;
use crate::shape::{Shape, StaticMeshData, Triangle};
use baryon_math::{Aabb, Pose, Vec3, try_normalize_vec3};

impl NarrowPhase {
	/// Sweeps `shape_a` linearly from `start_pose_a` along `direction` up to `max_distance`
	/// against stationary `shape_b` at `pose_b` using conservative advancement.
	#[must_use]
	pub fn sweep_shape(
		shape_a: &Shape,
		start_pose_a: &Pose,
		direction: Vec3,
		max_distance: f32,
		shape_b: &Shape,
		pose_b: &Pose,
	) -> Option<SweepHit> {
		if !max_distance.is_finite() || max_distance <= 0.0 {
			return None;
		}
		let dir = try_normalize_vec3(direction)?;

		if let Shape::Compound(children_a) = shape_a {
			let mut best: Option<SweepHit> = None;
			for child in children_a.iter() {
				let child_pose = start_pose_a.compose(&child.local_pose);
				if let Some(hit) = Self::sweep_shape(&child.shape, &child_pose, dir, max_distance, shape_b, pose_b)
					&& best.is_none_or(|b| hit.distance < b.distance)
				{
					best = Some(hit);
				}
			}
			return best;
		}

		if let Shape::Compound(children_b) = shape_b {
			let mut best: Option<SweepHit> = None;
			for child in children_b.iter() {
				let child_pose = pose_b.compose(&child.local_pose);
				if let Some(hit) =
					Self::sweep_shape(shape_a, start_pose_a, dir, max_distance, &child.shape, &child_pose)
					&& best.is_none_or(|b| hit.distance < b.distance)
				{
					best = Some(hit);
				}
			}
			return best;
		}

		if matches!(shape_a, Shape::StaticMesh(_) | Shape::Heightfield(_)) {
			return None;
		}

		if let Shape::StaticMesh(mesh_b) = shape_b {
			return sweep_against_static_mesh(shape_a, start_pose_a, dir, max_distance, mesh_b, pose_b);
		}
		if let Shape::Heightfield(hf_b) = shape_b {
			return sweep_against_triangles(shape_a, start_pose_a, dir, max_distance, pose_b, |qaabb, cb| {
				hf_b.query_triangles_with_edges(qaabb, cb);
			});
		}

		let aabb_b = shape_b.compute_local_aabb().transform_by_pose(pose_b);
		let aabb_a_start = shape_a.compute_local_aabb().transform_by_pose(start_pose_a);
		let end_pose_a = Pose::new(start_pose_a.position + dir * max_distance, start_pose_a.orientation);
		let aabb_a_end = shape_a.compute_local_aabb().transform_by_pose(&end_pose_a);
		let swept_aabb_a = aabb_a_start.merged(&aabb_a_end).expanded(Vec3::splat(0.05));
		if !swept_aabb_a.intersects(&aabb_b) {
			return None;
		}

		if let Shape::Sphere { radius } = shape_a {
			return sweep_sphere_against_shape(*radius, start_pose_a.position, dir, max_distance, shape_b, pose_b);
		}

		let mut skip_initial_overlap = false;
		let mut t = 0.0_f32;

		if let Shape::Triangle(tri) = shape_b {
			match analytic_triangle_preflight(shape_a, start_pose_a, dir, max_distance, tri, pose_b) {
				TriPreflight::Hit(hit) => return Some(hit),
				TriPreflight::Miss => return None,
				TriPreflight::StartAt(t_plane) => {
					skip_initial_overlap = true;
					t = t_plane;
				}
				TriPreflight::Unknown => {}
			}
		}

		if !skip_initial_overlap && Self::test_overlap(shape_a, start_pose_a, shape_b, pose_b) {
			let (point, normal) = Self::compute_penetration(shape_a, start_pose_a, shape_b, pose_b)
				.map_or((start_pose_a.position, -dir), |pen| (pen.point, pen.normal));
			return Some(SweepHit {
				point,
				normal,
				distance: 0.0,
				fraction: 0.0,
				body: None,
			});
		}

		const HIT_TOLERANCE: f32 = 5e-4;
		const MAX_ITER: usize = 48;
		let mut last_valid_pt_b = pose_b.position;
		let mut last_valid_norm = -dir;

		for _ in 0..MAX_ITER {
			let cur_pose_a = Pose::new(start_pose_a.position + dir * t, start_pose_a.orientation);
			let (dist, pt_a, pt_b) = Self::gjk_distance(shape_a, &cur_pose_a, shape_b, pose_b);

			if dist > 1e-4 {
				last_valid_pt_b = pt_b;
				if let Some(n) = try_normalize_vec3(pt_a - pt_b) {
					last_valid_norm = n;
				}
			}

			if dist <= HIT_TOLERANCE {
				let fraction = (t / max_distance).clamp(0.0, 1.0);
				let (point, normal) = if dist < 1e-4 {
					if t == 0.0 {
						Self::compute_penetration(shape_a, start_pose_a, shape_b, pose_b)
							.map_or((last_valid_pt_b, last_valid_norm), |pen| (pen.point, pen.normal))
					} else {
						(last_valid_pt_b, last_valid_norm)
					}
				} else {
					(pt_b, try_normalize_vec3(pt_a - pt_b).unwrap_or(-dir))
				};
				return Some(SweepHit {
					point,
					normal,
					distance: t,
					fraction,
					body: None,
				});
			}

			let to_b = pt_b - pt_a;
			let approach = dir.dot(to_b);
			if approach <= 1e-5 * dist {
				break;
			}
			let closing_speed = approach / dist;
			t += (dist - 0.5 * HIT_TOLERANCE).max(1e-4) / closing_speed;
			if t >= max_distance {
				break;
			}
		}
		None
	}
}

fn sweep_against_static_mesh(
	shape_a: &Shape,
	start_pose_a: &Pose,
	dir: Vec3,
	max_distance: f32,
	mesh_b: &StaticMeshData,
	pose_b: &Pose,
) -> Option<SweepHit> {
	let inv_rot = pose_b.orientation.conjugate();
	let local_start = Pose::new(
		inv_rot * (start_pose_a.position - pose_b.position),
		inv_rot * start_pose_a.orientation,
	);
	let local_dir = inv_rot * dir;
	let local_aabb = shape_a.compute_local_aabb().transform_by_pose(&local_start);
	let c0 = (local_aabb.min + local_aabb.max) * 0.5;
	let expand = (local_aabb.max - local_aabb.min) * 0.5 + Vec3::splat(1e-3);

	let mut best: Option<SweepHit> = None;
	mesh_b.query_ray_swept_with_edges(c0, local_dir, expand, max_distance, |tri, active_edges, best_t| {
		let tri_shape = Shape::Triangle(*tri);
		if let Some(mut hit) = NarrowPhase::sweep_shape(shape_a, start_pose_a, dir, *best_t, &tri_shape, pose_b) {
			let raw_normal = hit.normal;
			let filtered_normal =
				NarrowPhase::filter_triangle_contact_normal(tri, pose_b, active_edges, hit.point, raw_normal);
			if hit.distance > 0.0 && filtered_normal.dot(raw_normal) < 0.999 && dir.dot(filtered_normal) >= -1e-4 {
				return;
			}
			hit.normal = filtered_normal;
			if best.is_none_or(|b| hit.distance < b.distance) {
				*best_t = hit.distance;
				best = Some(SweepHit {
					fraction: (hit.distance / max_distance).clamp(0.0, 1.0),
					..hit
				});
			}
		}
	});
	best
}

enum TriPreflight {
	Hit(SweepHit),
	Miss,
	StartAt(f32),
	Unknown,
}

fn analytic_triangle_preflight(
	shape_a: &Shape,
	start_pose_a: &Pose,
	dir: Vec3,
	max_distance: f32,
	tri: &Triangle,
	pose_b: &Pose,
) -> TriPreflight {
	let v0 = pose_b.transform_point(tri.v0);
	let v1 = pose_b.transform_point(tri.v1);
	let v2 = pose_b.transform_point(tri.v2);
	let Some(tri_n) = try_normalize_vec3((v1 - v0).cross(v2 - v0)) else {
		return TriPreflight::Unknown;
	};

	match shape_a {
		Shape::Capsule { radius, height } => {
			let axis = start_pose_a.orientation * Vec3::Y;
			let half_h = 0.5 * *height;
			let p0 = start_pose_a.position - axis * half_h;
			let p1 = start_pose_a.position + axis * half_h;
			let d0 = (p0 - v0).dot(tri_n);
			let d1 = (p1 - v0).dot(tri_n);
			if !((d0 > *radius && d1 > *radius) || (d0 < -*radius && d1 < -*radius)) {
				return TriPreflight::Unknown;
			}
			let n = if d0 > 0.0 { tri_n } else { -tri_n };
			let denom = dir.dot(n);
			if denom >= -1e-6 {
				return TriPreflight::Miss;
			}
			let a0 = d0.abs();
			let a1 = d1.abs();
			let d_min = a0.min(a1);
			let t_plane = (*radius - d_min) / denom;
			if t_plane < 0.0 || t_plane > max_distance {
				return TriPreflight::Miss;
			}
			let hit_at = |endpoint: Vec3| -> Option<SweepHit> {
				let contact_pt = endpoint + dir * t_plane - n * *radius;
				point_in_triangle(contact_pt, v0, v1, v2, tri_n).then(|| SweepHit {
					point: contact_pt,
					normal: n,
					distance: t_plane,
					fraction: (t_plane / max_distance).clamp(0.0, 1.0),
					body: None,
				})
			};
			if (a0 - a1).abs() <= 1e-4 {
				let mid = (p0 + p1) * 0.5;
				if let Some(hit) = hit_at(mid).or_else(|| hit_at(p0)).or_else(|| hit_at(p1)) {
					return TriPreflight::Hit(hit);
				}
			} else {
				let p_near = if a0 < a1 { p0 } else { p1 };
				if let Some(hit) = hit_at(p_near) {
					return TriPreflight::Hit(hit);
				}
			}
			TriPreflight::StartAt(t_plane.max(0.0))
		}
		Shape::Box { half_extents } => {
			let ax = start_pose_a.orientation * Vec3::X;
			let ay = start_pose_a.orientation * Vec3::Y;
			let az = start_pose_a.orientation * Vec3::Z;
			let r_eff = ax.dot(tri_n).abs() * half_extents.x
				+ ay.dot(tri_n).abs() * half_extents.y
				+ az.dot(tri_n).abs() * half_extents.z;
			let d_center = (start_pose_a.position - v0).dot(tri_n);
			let d_abs = d_center.abs();
			if d_abs <= r_eff {
				return TriPreflight::Unknown;
			}
			let n = if d_center > 0.0 { tri_n } else { -tri_n };
			let denom = dir.dot(n);
			if denom >= -1e-6 {
				return TriPreflight::Miss;
			}
			let t_plane = (r_eff - d_abs) / denom;
			if t_plane < 0.0 || t_plane > max_distance {
				return TriPreflight::Miss;
			}
			TriPreflight::StartAt(t_plane.max(0.0))
		}
		_ => TriPreflight::Unknown,
	}
}

fn sweep_against_triangles(
	shape_a: &Shape,
	start_pose_a: &Pose,
	dir: Vec3,
	max_distance: f32,
	pose_b: &Pose,
	query_fn: impl FnOnce(&Aabb, &mut dyn FnMut(&Triangle, u8)),
) -> Option<SweepHit> {
	let inv_rot = pose_b.orientation.conjugate();
	let local_start = Pose::new(
		inv_rot * (start_pose_a.position - pose_b.position),
		inv_rot * start_pose_a.orientation,
	);
	let local_end = Pose::new(
		inv_rot * (start_pose_a.position + dir * max_distance - pose_b.position),
		inv_rot * start_pose_a.orientation,
	);
	let local_aabb = shape_a.compute_local_aabb();
	let qaabb = local_aabb
		.transform_by_pose(&local_start)
		.merged(&local_aabb.transform_by_pose(&local_end))
		.expanded(Vec3::splat(0.1));

	let mut best: Option<SweepHit> = None;
	let mut cb = |tri: &Triangle, active_edges: u8| {
		let tri_shape = Shape::Triangle(*tri);
		let limit = best.map_or(max_distance, |b| b.distance);
		if let Some(mut hit) = NarrowPhase::sweep_shape(shape_a, start_pose_a, dir, limit, &tri_shape, pose_b) {
			let raw_normal = hit.normal;
			let filtered_normal =
				NarrowPhase::filter_triangle_contact_normal(tri, pose_b, active_edges, hit.point, raw_normal);
			if hit.distance > 0.0 && filtered_normal.dot(raw_normal) < 0.999 && dir.dot(filtered_normal) >= -1e-4 {
				return;
			}
			hit.normal = filtered_normal;
			if best.is_none_or(|b| hit.distance < b.distance) {
				best = Some(SweepHit {
					fraction: (hit.distance / max_distance).clamp(0.0, 1.0),
					..hit
				});
			}
		}
	};
	query_fn(&qaabb, &mut cb);
	best
}

fn sweep_sphere_against_shape(
	radius: f32,
	start_center: Vec3,
	dir: Vec3,
	max_distance: f32,
	shape_b: &Shape,
	pose_b: &Pose,
) -> Option<SweepHit> {
	// 1. Check initial overlap analytically via closest_point.
	let cp0 = NarrowPhase::closest_point(shape_b, pose_b, start_center);
	if cp0.is_inside || cp0.distance <= radius {
		let normal = if cp0.is_inside {
			cp0.normal
		} else {
			try_normalize_vec3(start_center - cp0.point).unwrap_or(-dir)
		};
		return Some(SweepHit {
			point: cp0.point,
			normal,
			distance: 0.0,
			fraction: 0.0,
			body: None,
		});
	}

	// 2. Exact analytical fast-paths for common ground primitives (Box, Sphere, Triangle).
	match shape_b {
		Shape::Sphere { radius: rb } => {
			let sum_r = radius + *rb;
			let oc = start_center - pose_b.position;
			let b = oc.dot(dir);
			let c = oc.length_squared() - sum_r * sum_r;
			let disc = b * b - c;
			if disc < 0.0 {
				return None;
			}
			let t = -b - disc.sqrt();
			if t < 0.0 || t > max_distance {
				return None;
			}
			let hit_center = start_center + dir * t;
			let normal = try_normalize_vec3(hit_center - pose_b.position).unwrap_or(-dir);
			return Some(SweepHit {
				point: pose_b.position + normal * *rb,
				normal,
				distance: t,
				fraction: (t / max_distance).clamp(0.0, 1.0),
				body: None,
			});
		}
		Shape::Box { half_extents } => {
			let local_origin = pose_b.inverse_transform_point(start_center);
			let local_dir = pose_b.inverse_transform_vector(dir);
			let expanded = *half_extents + Vec3::splat(radius);
			if let Some((t_box, hit_axis, hit_sign)) = ray_aabb_entry(local_origin, local_dir, expanded, max_distance) {
				let local_hit_center = local_origin + local_dir * t_box;
				let mut on_flat_face = true;
				for axis in 0..3 {
					if axis != hit_axis && local_hit_center[axis].abs() > (*half_extents)[axis] {
						on_flat_face = false;
						break;
					}
				}
				if on_flat_face {
					let mut local_n = Vec3::ZERO;
					local_n[hit_axis] = hit_sign;
					let world_n = pose_b.orientation * local_n;
					let hit_center = start_center + dir * t_box;
					return Some(SweepHit {
						point: hit_center - world_n * radius,
						normal: world_n,
						distance: t_box,
						fraction: (t_box / max_distance).clamp(0.0, 1.0),
						body: None,
					});
				}
			} else {
				return None;
			}
		}
		Shape::Triangle(tri) => {
			let world_v0 = pose_b.transform_point(tri.v0);
			let world_v1 = pose_b.transform_point(tri.v1);
			let world_v2 = pose_b.transform_point(tri.v2);
			let e1 = world_v1 - world_v0;
			let e2 = world_v2 - world_v0;
			if let Some(tri_n) = try_normalize_vec3(e1.cross(e2)) {
				let signed_dist = (start_center - world_v0).dot(tri_n);
				let n = if signed_dist >= 0.0 { tri_n } else { -tri_n };
				let denom = dir.dot(n);
				if denom < -1e-6 {
					let t = (radius - signed_dist.abs()) / denom;
					if (0.0..=max_distance).contains(&t) {
						let contact_pt = start_center + dir * t - n * radius;
						if point_in_triangle(contact_pt, world_v0, world_v1, world_v2, tri_n) {
							return Some(SweepHit {
								point: contact_pt,
								normal: n,
								distance: t,
								fraction: (t / max_distance).clamp(0.0, 1.0),
								body: None,
							});
						}
					}
				}
			}
		}
		_ => {}
	}

	// 3. Analytical closest_point conservative advancement (jitter-free normals & tight tolerance).
	const SPHERE_HIT_TOLERANCE: f32 = 1e-5;
	const MAX_ITER: usize = 48;
	let mut t = 0.0_f32;
	for _ in 0..MAX_ITER {
		let cur_center = start_center + dir * t;
		let cp = NarrowPhase::closest_point(shape_b, pose_b, cur_center);
		let sep = cp.distance - radius;
		let normal = if cp.is_inside {
			cp.normal
		} else {
			try_normalize_vec3(cur_center - cp.point).unwrap_or(cp.normal)
		};

		if sep <= SPHERE_HIT_TOLERANCE {
			return Some(SweepHit {
				point: cp.point,
				normal,
				distance: t,
				fraction: (t / max_distance).clamp(0.0, 1.0),
				body: None,
			});
		}

		let approach = -dir.dot(normal);
		if approach <= 1e-5 {
			break;
		}
		t += (sep - 0.5 * SPHERE_HIT_TOLERANCE).max(1e-5) / approach;
		if t >= max_distance {
			break;
		}
	}
	None
}

fn ray_aabb_entry(origin: Vec3, dir: Vec3, half_extents: Vec3, max_dist: f32) -> Option<(f32, usize, f32)> {
	let mut t_min = 0.0_f32;
	let mut t_max = max_dist;
	let mut hit_axis = 0_usize;
	let mut hit_sign = 1.0_f32;

	for axis in 0..3 {
		let d = dir[axis];
		let o = origin[axis];
		let h = half_extents[axis];
		if d.abs() < 1e-8 {
			if o < -h || o > h {
				return None;
			}
		} else {
			let inv_d = d.recip();
			let mut t1 = (-h - o) * inv_d;
			let mut t2 = (h - o) * inv_d;
			let mut sign = -1.0_f32;
			if t1 > t2 {
				core::mem::swap(&mut t1, &mut t2);
				sign = 1.0;
			}
			if t1 > t_min {
				t_min = t1;
				hit_axis = axis;
				hit_sign = sign;
			}
			t_max = t_max.min(t2);
			if t_min > t_max {
				return None;
			}
		}
	}

	(t_min <= max_dist).then_some((t_min, hit_axis, hit_sign))
}

fn point_in_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3, n: Vec3) -> bool {
	let c0 = (b - a).cross(p - a).dot(n);
	let c1 = (c - b).cross(p - b).dot(n);
	let c2 = (a - c).cross(p - c).dot(n);
	c0 >= -1e-5 && c1 >= -1e-5 && c2 >= -1e-5
}

#[cfg(test)]
mod tests {
	use super::*;
	use baryon_math::Quat;
	use std::sync::Arc;

	fn flat_tri() -> Triangle {
		Triangle::new(
			Vec3::new(-4.0, 0.0, -4.0),
			Vec3::new(4.0, 0.0, -4.0),
			Vec3::new(0.0, 0.0, 4.0),
		)
	}

	fn make_terrain_mesh() -> Arc<StaticMeshData> {
		let g = 8usize;
		let mut verts = Vec::with_capacity((g + 1) * (g + 1));
		for iz in 0..=g {
			for ix in 0..=g {
				let x = (ix as f32 - g as f32 * 0.5) * 2.0;
				let z = (iz as f32 - g as f32 * 0.5) * 2.0;
				let y = (x * 0.3).sin() * 0.5 + (z * 0.25).cos() * 0.4;
				verts.push(Vec3::new(x, y, z));
			}
		}
		let mut inds = Vec::with_capacity(g * g * 6);
		for iz in 0..g {
			for ix in 0..g {
				let i00 = (iz * (g + 1) + ix) as u32;
				inds.extend_from_slice(&[
					i00,
					i00 + (g + 1) as u32,
					i00 + 1,
					i00 + 1,
					i00 + (g + 1) as u32,
					i00 + (g + 2) as u32,
				]);
			}
		}
		Arc::new(StaticMeshData::new(&verts, &inds).unwrap())
	}

	#[test]
	fn analytic_capsule_vs_triangle_face_miss_and_overlap() {
		let cap = Shape::Capsule {
			radius: 0.3,
			height: 1.0,
		};
		let tri_shape = Shape::Triangle(flat_tri());

		// Vertical capsule at y = 5.0 (bottom at y = 5.0 - 0.5 - 0.3 = 4.2) sweeping down.
		let hit = NarrowPhase::sweep_shape(
			&cap,
			&Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
			Vec3::NEG_Y,
			10.0,
			&tri_shape,
			&Pose::IDENTITY,
		)
		.expect("vertical capsule should hit triangle interior");
		assert!((hit.distance - 4.2).abs() < 1e-3, "expected 4.2, got {}", hit.distance);
		assert!(hit.normal.y > 0.99);

		// Moving away must miss.
		assert!(
			NarrowPhase::sweep_shape(
				&cap,
				&Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
				Vec3::Y,
				10.0,
				&tri_shape,
				&Pose::IDENTITY,
			)
			.is_none()
		);

		// Out of max_distance range must miss.
		assert!(
			NarrowPhase::sweep_shape(
				&cap,
				&Pose::from_position(Vec3::new(0.0, 5.0, 0.0)),
				Vec3::NEG_Y,
				3.0,
				&tri_shape,
				&Pose::IDENTITY,
			)
			.is_none()
		);

		// Horizontal (parallel to triangle) capsule at y = 3.0 -> bottom at y = 2.7.
		let horiz_pose = Pose::new(
			Vec3::new(0.0, 3.0, 0.0),
			Quat::from_rotation_z(core::f32::consts::FRAC_PI_2),
		);
		let hit_h = NarrowPhase::sweep_shape(&cap, &horiz_pose, Vec3::NEG_Y, 10.0, &tri_shape, &Pose::IDENTITY)
			.expect("horizontal capsule should hit triangle");
		assert!((hit_h.distance - 2.7).abs() < 1e-3, "expected 2.7, got {}", hit_h.distance);

		// Initial overlap returns distance 0.0.
		let hit0 = NarrowPhase::sweep_shape(
			&cap,
			&Pose::from_position(Vec3::new(0.0, 0.2, 0.0)),
			Vec3::NEG_Y,
			5.0,
			&tri_shape,
			&Pose::IDENTITY,
		)
		.expect("overlapping capsule should hit at t=0");
		assert_eq!(hit0.distance, 0.0);
	}

	#[test]
	fn box_vs_triangle_preflight_hit_and_miss() {
		let b = Shape::Box {
			half_extents: Vec3::splat(0.5),
		};
		let tri_shape = Shape::Triangle(flat_tri());
		let hit = NarrowPhase::sweep_shape(
			&b,
			&Pose::from_position(Vec3::new(0.0, 4.0, 0.0)),
			Vec3::NEG_Y,
			10.0,
			&tri_shape,
			&Pose::IDENTITY,
		)
		.expect("box should hit triangle");
		assert!((hit.distance - 3.5).abs() < 2e-3, "expected ~3.5, got {}", hit.distance);

		assert!(
			NarrowPhase::sweep_shape(
				&b,
				&Pose::from_position(Vec3::new(0.0, 4.0, 0.0)),
				Vec3::Y,
				10.0,
				&tri_shape,
				&Pose::IDENTITY,
			)
			.is_none()
		);
	}

	#[test]
	fn static_mesh_bvh_slab_sweep_matches_brute_force() {
		let mesh = make_terrain_mesh();
		let mesh_shape = Shape::StaticMesh(Arc::clone(&mesh));
		let mesh_pose = Pose::from_position(Vec3::new(0.5, -0.2, -0.3));
		let all_aabb = mesh.bounds().expanded(Vec3::splat(10.0));
		let mut all_tris = Vec::new();
		mesh.query_triangles(&all_aabb, |t| all_tris.push(*t));

		let shapes = [
			Shape::Sphere { radius: 0.4 },
			Shape::Capsule {
				radius: 0.3,
				height: 0.8,
			},
			Shape::Box {
				half_extents: Vec3::splat(0.35),
			},
			Shape::convex_hull(vec![
				Vec3::new(0.0, 0.4, 0.0),
				Vec3::new(-0.4, -0.4, 0.4),
				Vec3::new(0.4, -0.4, 0.4),
				Vec3::new(0.0, -0.4, -0.4),
			]),
		];

		for shape in &shapes {
			for &(x, z) in &[(-2.5_f32, -1.5_f32), (0.0, 0.0), (2.2, 1.8), (15.0, 15.0)] {
				let start = Pose::from_position(Vec3::new(x, 8.0, z));
				let bvh_hit = NarrowPhase::sweep_shape(shape, &start, Vec3::NEG_Y, 20.0, &mesh_shape, &mesh_pose);
				let mut brute_best: Option<SweepHit> = None;
				for tri in &all_tris {
					if let Some(h) =
						NarrowPhase::sweep_shape(shape, &start, Vec3::NEG_Y, 20.0, &Shape::Triangle(*tri), &mesh_pose)
						&& brute_best.is_none_or(|b| h.distance < b.distance)
					{
						brute_best = Some(h);
					}
				}
				match (bvh_hit, brute_best) {
					(Some(a), Some(b)) => {
						assert!(
							(a.distance - b.distance).abs() < 2e-3,
							"BVH vs brute mismatch: bvh={} brute={}",
							a.distance,
							b.distance
						);
					}
					(None, None) => {}
					(a, b) => panic!("BVH vs brute hit mismatch: bvh={a:?} brute={b:?}"),
				}
			}
		}
	}

	#[test]
	fn initial_overlap_capsule_and_box_return_true_contact_normal() {
		let wall = Shape::Box {
			half_extents: Vec3::new(1.0, 2.0, 5.0),
		};
		let wall_pose = Pose::from_position(Vec3::new(1.2, 0.0, 0.0));

		// Capsule overlaps wall on +X side (true B -> A normal is -X), while sweeping parallel along +Z.
		let cap = Shape::Capsule {
			radius: 0.35,
			height: 1.0,
		};
		let cap_pose = Pose::from_position(Vec3::new(0.0, 0.0, 0.0));
		let cap_hit = NarrowPhase::sweep_shape(&cap, &cap_pose, Vec3::Z, 5.0, &wall, &wall_pose)
			.expect("overlapping capsule should hit at t=0");
		assert_eq!(cap_hit.distance, 0.0);
		assert!(
			cap_hit.normal.x < -0.9 && cap_hit.normal.z.abs() < 0.1,
			"expected -X normal, got {:?}",
			cap_hit.normal
		);

		// Box overlaps wall on +X side while sweeping parallel along +Z.
		let box_a = Shape::Box {
			half_extents: Vec3::splat(0.35),
		};
		let box_hit = NarrowPhase::sweep_shape(&box_a, &cap_pose, Vec3::Z, 5.0, &wall, &wall_pose)
			.expect("overlapping box should hit at t=0");
		assert_eq!(box_hit.distance, 0.0);
		assert!(
			box_hit.normal.x < -0.9 && box_hit.normal.z.abs() < 0.1,
			"expected -X normal, got {:?}",
			box_hit.normal
		);
	}

	#[test]
	fn sweep_across_flat_mesh_and_heightfield_seams_suppresses_ghost_edges() {
		use crate::shape::HeightfieldData;

		let cap = Shape::Capsule {
			radius: 0.35,
			height: 1.0,
		};
		// Flat 4x4m quad split along diagonal at y = 0.
		let verts = [
			Vec3::new(-4.0, 0.0, -4.0),
			Vec3::new(4.0, 0.0, -4.0),
			Vec3::new(4.0, 0.0, 4.0),
			Vec3::new(-4.0, 0.0, 4.0),
		];
		let inds = [0u32, 2, 1, 0, 3, 2];
		let mesh = Shape::StaticMesh(Arc::new(StaticMeshData::new(&verts, &inds).unwrap()));

		// Horizontal sweep hovering slightly above floor across diagonal seam must not snag.
		let horiz_start = Pose::from_position(Vec3::new(-2.0, 0.855, 0.0));
		assert!(
			NarrowPhase::sweep_shape(&cap, &horiz_start, Vec3::X, 4.0, &mesh, &Pose::IDENTITY).is_none(),
			"capsule sweeping horizontally across flat mesh seam must not snag"
		);

		// Downward sweep directly onto internal seam returns +Y face normal.
		let down_hit = NarrowPhase::sweep_shape(
			&cap,
			&Pose::from_position(Vec3::new(0.0, 1.5, 0.0)),
			Vec3::NEG_Y,
			2.0,
			&mesh,
			&Pose::IDENTITY,
		)
		.expect("downward sweep onto mesh seam should hit");
		assert!(down_hit.normal.y > 0.99, "expected +Y normal, got {:?}", down_hit.normal);

		let hf = Shape::Heightfield(Arc::new(HeightfieldData::new(5, 5, 2.0, vec![0.0; 25], true)));
		assert!(
			NarrowPhase::sweep_shape(&cap, &horiz_start, Vec3::X, 4.0, &hf, &Pose::IDENTITY).is_none(),
			"capsule sweeping horizontally across flat heightfield seam must not snag"
		);
		let hf_down = NarrowPhase::sweep_shape(
			&cap,
			&Pose::from_position(Vec3::new(0.0, 1.5, 0.0)),
			Vec3::NEG_Y,
			2.0,
			&hf,
			&Pose::IDENTITY,
		)
		.expect("downward sweep onto heightfield seam should hit");
		assert!(hf_down.normal.y > 0.99, "expected +Y normal, got {:?}", hf_down.normal);
	}
}
