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
	let local_aabb = local_ray.compute_aabb();
	if !mesh.bounds().intersects(&local_aabb) {
		return None;
	}

	let mut closest_t = ray.max_distance;
	let mut best_norm = Vec3::Y;
	let mut hit_any = false;
	mesh.query_triangles(&local_aabb, |tri| {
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
