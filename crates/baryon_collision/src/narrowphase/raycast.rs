// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::NarrowPhase;
use crate::query::RaycastHit;
use crate::shape::{HeightfieldData, Shape, StaticMeshData, Triangle};
use baryon_math::{Pose, Ray, Vec3, try_normalize_vec3};

impl NarrowPhase {
	/// Casts `ray` against `shape` positioned at `pose`, returning the closest hit.
	#[must_use]
	pub fn raycast(shape: &Shape, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
		match shape {
			Shape::Sphere { radius } => raycast_sphere(*radius, pose, ray),
			Shape::Box { half_extents } => raycast_box(*half_extents, pose, ray),
			Shape::Capsule { radius, height } => raycast_capsule(*radius, *height, pose, ray),
			Shape::Cylinder { radius, half_height } => raycast_cylinder(*radius, *half_height, pose, ray),
			Shape::Cone { radius, height } => raycast_cone(*radius, *height, pose, ray),
			Shape::Triangle(tri) => raycast_triangle(tri, pose, ray),
			Shape::ConvexHull { .. } => raycast_convex_hull(shape, pose, ray),
			Shape::StaticMesh(mesh) => raycast_static_mesh(mesh, pose, ray),
			Shape::Heightfield(hf) => raycast_heightfield(hf, pose, ray),
			Shape::Compound(children) => {
				let mut best: Option<RaycastHit> = None;
				for child in children.iter() {
					let child_pose = pose.compose(&child.local_pose);
					if let Some(hit) = Self::raycast(&child.shape, &child_pose, ray)
						&& best.is_none_or(|b| hit.distance < b.distance)
					{
						best = Some(hit);
					}
				}
				best
			}
		}
	}
}

fn raycast_sphere(radius: f32, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
	let m = ray.origin - pose.position;
	let b = m.dot(ray.direction);
	let c = m.dot(m) - radius * radius;
	if c <= 0.0 {
		return Some(RaycastHit {
			position: ray.origin,
			normal: -ray.direction,
			distance: 0.0,
			body: None,
		});
	}
	if b > 0.0 {
		return None;
	}
	let discr = b * b - c;
	if discr < 0.0 {
		return None;
	}
	let t = (-b - discr.sqrt()).max(0.0);
	if t > ray.max_distance {
		return None;
	}
	let pos = ray.point_at(t);
	let norm = try_normalize_vec3(pos - pose.position).unwrap_or(Vec3::Y);
	Some(RaycastHit {
		position: pos,
		normal: norm,
		distance: t,
		body: None,
	})
}

#[inline]
fn raycast_box(half_extents: Vec3, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
	let inv_q = pose.orientation.conjugate();
	let p = inv_q * (ray.origin - pose.position);
	let d = inv_q * ray.direction;
	let mut tmin = 0.0_f32;
	let mut tmax = ray.max_distance;
	let mut hit_axis: i8 = -1;
	let mut hit_sign: f32 = 0.0;

	for i in 0..3 {
		let di = d[i];
		let pi = p[i];
		let he = half_extents[i];
		if di.abs() < 1e-12 {
			if pi < -he || pi > he {
				return None;
			}
			continue;
		}
		let inv_d = 1.0 / di;
		let (t0, t1, sign) = if inv_d >= 0.0 {
			((-he - pi) * inv_d, (he - pi) * inv_d, -1.0_f32)
		} else {
			((he - pi) * inv_d, (-he - pi) * inv_d, 1.0_f32)
		};
		if t0 > tmin {
			tmin = t0;
			hit_axis = i as i8;
			hit_sign = sign;
		}
		if t1 < tmax {
			tmax = t1;
		}
		if tmax < tmin {
			return None;
		}
	}
	if tmin > ray.max_distance {
		return None;
	}
	let world_normal = match hit_axis {
		0 => pose.orientation * Vec3::new(hit_sign, 0.0, 0.0),
		1 => pose.orientation * Vec3::new(0.0, hit_sign, 0.0),
		2 => pose.orientation * Vec3::new(0.0, 0.0, hit_sign),
		_ => -ray.direction,
	};
	Some(RaycastHit {
		position: ray.point_at(tmin),
		normal: world_normal,
		distance: tmin,
		body: None,
	})
}

fn raycast_capsule(radius: f32, height: f32, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
	if height <= 1e-6 {
		return raycast_sphere(radius, pose, ray);
	}
	let p = pose.inverse_transform_point(ray.origin);
	let d = pose.orientation.conjugate() * ray.direction;
	let half_h = height * 0.5;
	let clamped_y = p.y.clamp(-half_h, half_h);
	let inside_dx = p.x;
	let inside_dy = p.y - clamped_y;
	let inside_dz = p.z;
	if inside_dx * inside_dx + inside_dy * inside_dy + inside_dz * inside_dz <= radius * radius {
		return Some(RaycastHit {
			position: ray.origin,
			normal: -ray.direction,
			distance: 0.0,
			body: None,
		});
	}

	let mut closest_t = f32::INFINITY;
	let mut local_norm = Vec3::Y;
	let mut hit_any = false;

	let a = d.x * d.x + d.z * d.z;
	let b = p.x * d.x + p.z * d.z;
	let c = p.x * p.x + p.z * p.z - radius * radius;
	if a > 1e-7 {
		let discr = b * b - a * c;
		if discr >= 0.0 {
			let sqrt_d = discr.sqrt();
			for t_cand in [(-b - sqrt_d) / a, (-b + sqrt_d) / a] {
				if t_cand >= 0.0 && t_cand <= ray.max_distance {
					let y_at_hit = d.y * t_cand + p.y;
					if y_at_hit >= -half_h && y_at_hit <= half_h && t_cand < closest_t {
						closest_t = t_cand;
						local_norm = try_normalize_vec3(Vec3::new(d.x * t_cand + p.x, 0.0, d.z * t_cand + p.z))
							.unwrap_or(Vec3::X);
						hit_any = true;
					}
				}
			}
		}
	}

	for cap_y in [half_h, -half_h] {
		let center = Vec3::new(0.0, cap_y, 0.0);
		let m = p - center;
		let b_s = m.dot(d);
		let c_s = m.dot(m) - radius * radius;
		let discr_s = b_s * b_s - c_s;
		if discr_s >= 0.0 {
			let t_s = -b_s - discr_s.sqrt();
			if t_s >= 0.0 && t_s <= ray.max_distance {
				let hit_p = p + d * t_s;
				if ((cap_y > 0.0 && hit_p.y >= half_h) || (cap_y < 0.0 && hit_p.y <= -half_h)) && t_s < closest_t {
					closest_t = t_s;
					local_norm = try_normalize_vec3(hit_p - center).unwrap_or(Vec3::Y);
					hit_any = true;
				}
			}
		}
	}

	if hit_any && closest_t <= ray.max_distance {
		Some(RaycastHit {
			position: ray.point_at(closest_t),
			normal: try_normalize_vec3(pose.orientation * local_norm).unwrap_or(Vec3::Y),
			distance: closest_t,
			body: None,
		})
	} else {
		None
	}
}

fn raycast_cylinder(radius: f32, half_h: f32, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
	let p = pose.inverse_transform_point(ray.origin);
	let d = pose.orientation.conjugate() * ray.direction;
	if p.y >= -half_h && p.y <= half_h && (p.x * p.x + p.z * p.z) <= radius * radius {
		return Some(RaycastHit {
			position: ray.origin,
			normal: -ray.direction,
			distance: 0.0,
			body: None,
		});
	}

	let mut closest_t = f32::INFINITY;
	let mut local_norm = Vec3::Y;
	let mut hit_any = false;

	let a = d.x * d.x + d.z * d.z;
	let b = p.x * d.x + p.z * d.z;
	let c = p.x * p.x + p.z * p.z - radius * radius;
	if a > 1e-7 {
		let discr = b * b - a * c;
		if discr >= 0.0 {
			let sqrt_d = discr.sqrt();
			for t_cand in [(-b - sqrt_d) / a, (-b + sqrt_d) / a] {
				if t_cand >= 0.0 && t_cand <= ray.max_distance {
					let y_at_hit = d.y * t_cand + p.y;
					if y_at_hit >= -half_h && y_at_hit <= half_h && t_cand < closest_t {
						closest_t = t_cand;
						local_norm = try_normalize_vec3(Vec3::new(d.x * t_cand + p.x, 0.0, d.z * t_cand + p.z))
							.unwrap_or(Vec3::X);
						hit_any = true;
					}
				}
			}
		}
	}

	if d.y.abs() > 1e-7 {
		for cap_y in [half_h, -half_h] {
			let t_cap = (cap_y - p.y) / d.y;
			if t_cap >= 0.0 && t_cap <= ray.max_distance && t_cap < closest_t {
				let x_hit = d.x * t_cap + p.x;
				let z_hit = d.z * t_cap + p.z;
				if x_hit * x_hit + z_hit * z_hit <= radius * radius {
					closest_t = t_cap;
					local_norm = Vec3::new(0.0, if cap_y > 0.0 { 1.0 } else { -1.0 }, 0.0);
					hit_any = true;
				}
			}
		}
	}

	if hit_any && closest_t <= ray.max_distance {
		Some(RaycastHit {
			position: ray.point_at(closest_t),
			normal: try_normalize_vec3(pose.orientation * local_norm).unwrap_or(Vec3::Y),
			distance: closest_t,
			body: None,
		})
	} else {
		None
	}
}

fn raycast_cone(radius: f32, height: f32, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
	if radius <= 0.0 || height <= 0.0 {
		return None;
	}
	let p = pose.inverse_transform_point(ray.origin);
	let d = pose.orientation.conjugate() * ray.direction;
	let y_base = Shape::cone_base_y(height);
	let y_apex = Shape::cone_apex_y(height);
	let k = radius / height;
	let k2 = k * k;

	if p.y >= y_base && p.y <= y_apex {
		let r_at_y = k * (y_apex - p.y);
		if p.x * p.x + p.z * p.z <= r_at_y * r_at_y {
			return Some(RaycastHit {
				position: ray.origin,
				normal: -ray.direction,
				distance: 0.0,
				body: None,
			});
		}
	}

	let mut closest_t = f32::INFINITY;
	let mut local_norm = Vec3::Y;
	let mut hit_any = false;

	if d.y.abs() > 1e-7 {
		let t_base = (y_base - p.y) / d.y;
		if t_base >= 0.0 && t_base <= ray.max_distance && t_base < closest_t {
			let x_hit = d.x * t_base + p.x;
			let z_hit = d.z * t_base + p.z;
			if x_hit * x_hit + z_hit * z_hit <= radius * radius {
				closest_t = t_base;
				local_norm = Vec3::NEG_Y;
				hit_any = true;
			}
		}
	}

	let delta_y = y_apex - p.y;
	let a = d.x * d.x + d.z * d.z - k2 * d.y * d.y;
	let b = p.x * d.x + p.z * d.z + k2 * delta_y * d.y;
	let c = p.x * p.x + p.z * p.z - k2 * delta_y * delta_y;

	let mut check_t = |t_cand: f32| {
		if t_cand >= 0.0 && t_cand <= ray.max_distance && t_cand < closest_t {
			let y_hit = d.y * t_cand + p.y;
			if y_hit >= y_base && y_hit <= y_apex {
				closest_t = t_cand;
				let x_hit = d.x * t_cand + p.x;
				let z_hit = d.z * t_cand + p.z;
				let r_xz = (x_hit * x_hit + z_hit * z_hit).sqrt();
				local_norm = if r_xz > 1e-6 {
					try_normalize_vec3(Vec3::new(x_hit, k * r_xz, z_hit)).unwrap_or(Vec3::Y)
				} else {
					Vec3::Y
				};
				hit_any = true;
			}
		}
	};

	if a.abs() > 1e-7 {
		let discr = b * b - a * c;
		if discr >= 0.0 {
			let sqrt_d = discr.sqrt();
			check_t((-b - sqrt_d) / a);
			check_t((-b + sqrt_d) / a);
		}
	} else if b.abs() > 1e-7 {
		check_t(-c / (2.0 * b));
	}

	if hit_any && closest_t <= ray.max_distance {
		Some(RaycastHit {
			position: ray.point_at(closest_t),
			normal: try_normalize_vec3(pose.orientation * local_norm).unwrap_or(Vec3::Y),
			distance: closest_t,
			body: None,
		})
	} else {
		None
	}
}

fn raycast_triangle_local(tri: &Triangle, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<(f32, Vec3)> {
	let edge1 = tri.v1 - tri.v0;
	let edge2 = tri.v2 - tri.v0;
	let h = dir.cross(edge2);
	let a = edge1.dot(h);
	if a.abs() < 1e-7 {
		return None;
	}
	let f = 1.0 / a;
	let s = origin - tri.v0;
	let u = f * s.dot(h);
	if !(0.0..=1.0).contains(&u) {
		return None;
	}
	let q = s.cross(edge1);
	let v = f * dir.dot(q);
	if v < 0.0 || u + v > 1.0 {
		return None;
	}
	let t = f * edge2.dot(q);
	if t >= 0.0 && t <= max_dist {
		let mut n = try_normalize_vec3(edge1.cross(edge2)).unwrap_or(Vec3::Y);
		if n.dot(dir) > 0.0 {
			n = -n;
		}
		Some((t, n))
	} else {
		None
	}
}

fn raycast_triangle(tri: &Triangle, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
	let world_tri = Triangle::new(
		pose.transform_point(tri.v0),
		pose.transform_point(tri.v1),
		pose.transform_point(tri.v2),
	);
	let (t, n) = raycast_triangle_local(&world_tri, ray.origin, ray.direction, ray.max_distance)?;
	Some(RaycastHit {
		position: ray.point_at(t),
		normal: n,
		distance: t,
		body: None,
	})
}

fn raycast_convex_hull(hull: &Shape, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
	let probe = Shape::Sphere { radius: 0.0 };
	let hull_aabb = hull.compute_local_aabb().transform_by_pose(pose);
	let t_start = hull_aabb.test_ray(ray)?.max(0.0);
	let mut t = t_start;
	let mut last_norm = -ray.direction;

	for _ in 0..64 {
		let p = ray.point_at(t);
		let (dist, _, pt_hull) = NarrowPhase::gjk_distance(&probe, &Pose::from_position(p), hull, pose);
		if dist > 1e-5
			&& let Some(n) = try_normalize_vec3(p - pt_hull)
		{
			last_norm = n;
		}
		if dist <= 5e-4 {
			return Some(RaycastHit {
				position: p,
				normal: last_norm,
				distance: t,
				body: None,
			});
		}
		let closing = ray.direction.dot(pt_hull - p) / dist;
		if closing <= 1e-5 {
			break;
		}
		t += (dist - 2.5e-4).max(1e-4) / closing;
		if t > ray.max_distance {
			break;
		}
	}
	None
}

fn raycast_static_mesh(mesh: &StaticMeshData, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
	let local_origin = pose.inverse_transform_point(ray.origin);
	let local_dir = pose.orientation.conjugate() * ray.direction;
	let local_ray = Ray::try_new(local_origin, local_dir, ray.max_distance)?;

	let mut closest_t = ray.max_distance;
	let mut best_norm = Vec3::Y;
	let mut hit_any = false;
	mesh.query_ray_swept(local_origin, local_ray.direction, Vec3::ZERO, ray.max_distance, |tri, best_t| {
		if let Some((t, n)) = raycast_triangle_local(tri, local_origin, local_ray.direction, *best_t)
			&& (!hit_any || t < *best_t)
		{
			*best_t = t;
			closest_t = t;
			best_norm = n;
			hit_any = true;
		}
	});

	hit_any.then(|| RaycastHit {
		position: ray.point_at(closest_t),
		normal: try_normalize_vec3(pose.orientation * best_norm).unwrap_or(Vec3::Y),
		distance: closest_t,
		body: None,
	})
}

fn raycast_heightfield(hf: &HeightfieldData, pose: &Pose, ray: &Ray) -> Option<RaycastHit> {
	let local_origin = pose.inverse_transform_point(ray.origin);
	let local_dir = pose.orientation.conjugate() * ray.direction;
	let local_ray = Ray::try_new(local_origin, local_dir, ray.max_distance)?;
	let local_aabb = local_ray.compute_aabb();
	if !hf.bounds().intersects(&local_aabb) {
		return None;
	}

	let mut closest_t = ray.max_distance;
	let mut best_norm = Vec3::Y;
	let mut hit_any = false;
	hf.query_triangles(&local_aabb, |tri| {
		if let Some((t, n)) = raycast_triangle_local(tri, local_origin, local_dir, closest_t)
			&& (!hit_any || t < closest_t)
		{
			closest_t = t;
			best_norm = n;
			hit_any = true;
		}
	});

	hit_any.then(|| RaycastHit {
		position: ray.point_at(closest_t),
		normal: try_normalize_vec3(pose.orientation * best_norm).unwrap_or(Vec3::Y),
		distance: closest_t,
		body: None,
	})
}

#[cfg(test)]
mod tests {
	use super::*;
	use baryon_math::Quat;
	use std::sync::Arc;

	fn ray(o: Vec3, d: Vec3, max: f32) -> Ray {
		Ray::try_new(o, d, max).unwrap()
	}

	fn hit_dist(shape: &Shape, pose: &Pose, o: Vec3, d: Vec3) -> Option<f32> {
		NarrowPhase::raycast(shape, pose, &ray(o, d, 100.0)).map(|h| h.distance)
	}

	fn grid_mesh() -> Arc<StaticMeshData> {
		let g = 6usize;
		let mut v = Vec::new();
		for iz in 0..=g {
			for ix in 0..=g {
				let (x, z) = (ix as f32 - 3.0, iz as f32 - 3.0);
				v.push(Vec3::new(x, 0.3 * (x * 0.7).sin() * (z * 0.5).cos(), z));
			}
		}
		let mut idx = Vec::new();
		for iz in 0..g {
			for ix in 0..g {
				let i = (iz * (g + 1) + ix) as u32;
				let w = (g + 1) as u32;
				idx.extend_from_slice(&[i, i + w, i + 1, i + 1, i + w, i + w + 1]);
			}
		}
		Arc::new(StaticMeshData::new(&v, &idx).unwrap())
	}

	#[test]
	fn analytic_distances_for_every_primitive() {
		let o = Vec3::new(-10.0, 0.0, 0.0);
		let d = Vec3::X;
		let id = Pose::IDENTITY;
		let close = |a: Option<f32>, b: f32, name: &str| {
			let a = a.unwrap_or_else(|| panic!("{name}: expected hit at {b}"));
			assert!((a - b).abs() < 1e-3, "{name}: expected {b}, got {a}");
		};
		close(hit_dist(&Shape::Sphere { radius: 1.0 }, &id, o, d), 9.0, "sphere");
		close(hit_dist(&Shape::Box { half_extents: Vec3::new(2.0, 1.0, 1.0) }, &id, o, d), 8.0, "box");
		// Capsule axis is local Y: a side hit is at radius, a top hit at height/2 + radius.
		let cap = Shape::Capsule { radius: 0.5, height: 2.0 };
		close(hit_dist(&cap, &id, o, d), 9.5, "capsule side");
		close(hit_dist(&cap, &id, Vec3::new(0.0, 10.0, 0.0), Vec3::NEG_Y), 8.5, "capsule cap");
		let cyl = Shape::Cylinder { radius: 0.5, half_height: 1.0 };
		close(hit_dist(&cyl, &id, o, d), 9.5, "cylinder side");
		close(hit_dist(&cyl, &id, Vec3::new(0.2, 10.0, 0.0), Vec3::NEG_Y), 9.0, "cylinder cap");
		let tri = Shape::Triangle(Triangle::new(
			Vec3::new(-1.0, 0.0, -1.0),
			Vec3::new(1.0, 0.0, -1.0),
			Vec3::new(0.0, 0.0, 1.0),
		));
		close(hit_dist(&tri, &id, Vec3::new(0.0, 5.0, 0.0), Vec3::NEG_Y), 5.0, "triangle");
		let hull = Shape::convex_hull(vec![
			Vec3::new(-1.0, -1.0, -1.0),
			Vec3::new(1.0, -1.0, -1.0),
			Vec3::new(1.0, 1.0, -1.0),
			Vec3::new(-1.0, 1.0, -1.0),
			Vec3::new(-1.0, -1.0, 1.0),
			Vec3::new(1.0, -1.0, 1.0),
			Vec3::new(1.0, 1.0, 1.0),
			Vec3::new(-1.0, 1.0, 1.0),
		]);
		close(hit_dist(&hull, &id, o, d), 9.0, "hull cube");

		// Rotated + translated box: 90 deg yaw swaps X and Z extents.
		let rot = Pose::new(Vec3::new(3.0, 0.0, 0.0), Quat::from_rotation_y(core::f32::consts::FRAC_PI_2));
		close(hit_dist(&Shape::Box { half_extents: Vec3::new(2.0, 1.0, 0.5) }, &rot, o, d), 12.5, "rotated box");
	}

	#[test]
	fn misses_max_distance_inside_origin_and_normal_conventions() {
		let s = Shape::Sphere { radius: 1.0 };
		let id = Pose::IDENTITY;
		assert!(hit_dist(&s, &id, Vec3::new(-10.0, 2.0, 0.0), Vec3::X).is_none(), "parallel offset ray must miss");
		assert!(hit_dist(&s, &id, Vec3::new(-10.0, 0.0, 0.0), Vec3::NEG_X).is_none(), "ray pointing away must miss");
		assert!(NarrowPhase::raycast(&s, &id, &ray(Vec3::new(-10.0, 0.0, 0.0), Vec3::X, 8.5)).is_none(), "out of range");

		let inside = NarrowPhase::raycast(&s, &id, &ray(Vec3::new(0.2, 0.0, 0.0), Vec3::X, 10.0)).unwrap();
		assert_eq!(inside.distance, 0.0, "origin inside reports an immediate hit");

		let b = Shape::Box { half_extents: Vec3::splat(1.0) };
		for dir in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z] {
			let h = NarrowPhase::raycast(&b, &id, &ray(-dir * 5.0, dir, 10.0)).unwrap();
			assert!((h.normal - (-dir)).length() < 1e-5, "box normal for {dir:?} was {:?}", h.normal);
			assert!((h.position - (-dir)).length() < 1e-4, "box hit point for {dir:?}");
		}
	}

	/// Cross-validates every raycast implementation against the independent sweep code path:
	/// a ray equals a sweep of a vanishingly small sphere.
	#[test]
	fn raycast_agrees_with_tiny_sphere_sweep_on_random_rays() {
		let mesh = grid_mesh();
		let hf = Arc::new(HeightfieldData::new(
			5,
			5,
			1.5,
			(0..25).map(|i| ((i * 7) % 5) as f32 * 0.2).collect(),
			true,
		));
		let shapes: Vec<(&str, Shape)> = vec![
			("sphere", Shape::Sphere { radius: 0.8 }),
			("box", Shape::Box { half_extents: Vec3::new(0.6, 0.9, 0.4) }),
			("capsule", Shape::Capsule { radius: 0.4, height: 1.2 }),
			("cylinder", Shape::Cylinder { radius: 0.5, half_height: 0.7 }),
			("cone", Shape::Cone { radius: 0.6, height: 1.4 }),
			("hull", Shape::convex_hull(vec![
				Vec3::new(0.0, 1.0, 0.0),
				Vec3::new(-0.9, -0.6, 0.7),
				Vec3::new(0.9, -0.6, 0.7),
				Vec3::new(0.0, -0.6, -1.0),
			])),
			("mesh", Shape::StaticMesh(mesh)),
			("heightfield", Shape::Heightfield(hf)),
		];
		let pose = Pose::new(Vec3::new(0.3, -0.2, 0.1), Quat::from_rotation_y(0.4) * Quat::from_rotation_x(0.2));
		let probe = Shape::Sphere { radius: 1e-4 };
		let mut seed = 12345u32;
		let mut rnd = || {
			seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
			((seed >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
		};
		for (name, shape) in &shapes {
			let mut hits = 0;
			for _ in 0..200 {
				let origin = Vec3::new(rnd(), rnd(), rnd()).normalize_or_zero() * 6.0;
				let target = Vec3::new(rnd(), rnd(), rnd()) * 1.2;
				let Some(r) = Ray::try_new(origin, target - origin, 20.0) else { continue };
				let rc = NarrowPhase::raycast(shape, &pose, &r);
				let sw = NarrowPhase::sweep_shape(&probe, &Pose::from_position(origin), r.direction, 20.0, shape, &pose);
				match (rc, sw) {
					(Some(a), Some(b)) => {
						hits += 1;
						// Skip grazing hits where tiny geometric differences legitimately flip the result.
						if a.normal.dot(r.direction).abs() < 0.1 {
							continue;
						}
						assert!(
							(a.distance - b.distance).abs() < 5e-3,
							"{name}: raycast={} sweep={} origin={origin:?} dir={:?}",
							a.distance,
							b.distance,
							r.direction
						);
						assert!((a.normal.length() - 1.0).abs() < 1e-3, "{name}: non-unit normal");
						assert!((a.position - r.point_at(a.distance)).length() < 1e-3, "{name}: hit point off ray");
					}
					(None, None) => {}
					(a, b) => {
						// Allow disagreement only on near-grazing rays.
						let grazing = a.map(|h| h.normal).or(b.map(|h| h.normal)).is_some_and(|n| n.dot(r.direction).abs() < 0.1);
						assert!(grazing, "{name}: raycast={a:?} sweep={b:?} origin={origin:?} dir={:?}", r.direction);
					}
				}
			}
			assert!(hits > 20, "{name}: too few hits ({hits}) for a meaningful comparison");
		}
	}
}
