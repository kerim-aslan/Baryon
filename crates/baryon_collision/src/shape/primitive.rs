// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{Shape, SupportingFace, compound, convex_hull};
use baryon_core::PhysicsError;
use baryon_math::{Aabb, Mat3, Pose, Vec3, try_normalize_vec3};
use core::f32::consts::{FRAC_1_SQRT_2, PI, TAU};

pub(super) fn validate_shape(shape: &Shape) -> Result<(), PhysicsError> {
	match shape {
		Shape::Sphere { radius } => {
			if !radius.is_finite() || *radius <= 0.0 {
				return Err(PhysicsError::DegenerateGeometry);
			}
		}
		Shape::Box { half_extents } => {
			if !half_extents.is_finite() || half_extents.x <= 0.0 || half_extents.y <= 0.0 || half_extents.z <= 0.0 {
				return Err(PhysicsError::DegenerateGeometry);
			}
		}
		Shape::Capsule { radius, height } => {
			if !radius.is_finite() || !height.is_finite() || *radius <= 0.0 || *height < 0.0 {
				return Err(PhysicsError::DegenerateGeometry);
			}
		}
		Shape::Cylinder { radius, half_height } => {
			if !radius.is_finite() || !half_height.is_finite() || *radius <= 0.0 || *half_height <= 0.0 {
				return Err(PhysicsError::DegenerateGeometry);
			}
		}
		Shape::Cone { radius, height } => {
			if !radius.is_finite() || !height.is_finite() || *radius <= 0.0 || *height <= 0.0 {
				return Err(PhysicsError::DegenerateGeometry);
			}
		}
		Shape::ConvexHull { vertices } => convex_hull::validate(vertices)?,
		Shape::Triangle(t) => {
			if !t.v0.is_finite() || !t.v1.is_finite() || !t.v2.is_finite() {
				return Err(PhysicsError::DegenerateGeometry);
			}
		}
		Shape::StaticMesh(_) | Shape::Heightfield(_) => {}
		Shape::Compound(children) => compound::validate(children)?,
	}
	Ok(())
}

impl Shape {
	/// Local Y coordinate of the cone base (`-0.25 * height`).
	#[inline]
	#[must_use]
	pub const fn cone_base_y(height: f32) -> f32 {
		-0.25 * height
	}

	/// Local Y coordinate of the cone apex (`0.75 * height`).
	#[inline]
	#[must_use]
	pub const fn cone_apex_y(height: f32) -> f32 {
		0.75 * height
	}

	/// Computes the local-space AABB enclosing this shape.
	#[must_use]
	pub fn compute_local_aabb(&self) -> Aabb {
		match self {
			Self::Sphere { radius } => Aabb::new(Vec3::splat(-*radius), Vec3::splat(*radius)),
			Self::Box { half_extents } => Aabb::new(-*half_extents, *half_extents),
			Self::Capsule { radius, height } => {
				let r = Vec3::new(*radius, (*height).mul_add(0.5, *radius), *radius);
				Aabb::new(-r, r)
			}
			Self::Cylinder { radius, half_height } => Aabb::new(
				Vec3::new(-*radius, -*half_height, -*radius),
				Vec3::new(*radius, *half_height, *radius),
			),
			Self::Cone { radius, height } => Aabb::new(
				Vec3::new(-*radius, Self::cone_base_y(*height), -*radius),
				Vec3::new(*radius, Self::cone_apex_y(*height), *radius),
			),
			Self::ConvexHull { vertices } => convex_hull::local_aabb(vertices),
			Self::Triangle(tri) => tri.bounds(),
			Self::StaticMesh(mesh) => mesh.bounds(),
			Self::Heightfield(hf) => hf.bounds(),
			Self::Compound(children) => compound::local_aabb(children),
		}
	}

	/// Estimates shape volume in cubic meters (used for compound mass distribution).
	#[must_use]
	pub fn volume_estimate(&self) -> f32 {
		match self {
			Self::Sphere { radius } => (4.0 / 3.0) * PI * radius * radius * radius,
			Self::Box { half_extents } => {
				let size = *half_extents * 2.0;
				size.x * size.y * size.z
			}
			Self::Capsule { radius, height } => {
				(PI * radius * radius).mul_add(*height, (4.0 / 3.0) * PI * radius * radius * radius)
			}
			Self::Cylinder { radius, half_height } => PI * radius * radius * (half_height * 2.0),
			Self::Cone { radius, height } => (1.0 / 3.0) * PI * radius * radius * height,
			Self::Compound(children) => compound::volume_estimate(children),
			Self::Heightfield(_) | Self::StaticMesh(_) => 0.0,
			Self::ConvexHull { .. } | Self::Triangle(_) => 1.0,
		}
	}

	/// Computes the local-space 3x3 inertia tensor for `mass` (kg).
	#[must_use]
	pub fn compute_inertia_tensor(&self, mass: f32) -> Mat3 {
		if !mass.is_finite() || mass <= 0.0 {
			return Mat3::IDENTITY;
		}
		const MIN_I: f32 = 1e-7;
		match self {
			Self::Sphere { radius } => {
				let val = (0.4 * mass * radius * radius).max(MIN_I);
				Mat3::from_diagonal(Vec3::splat(val))
			}
			Self::Box { half_extents } => aabb_inertia(*half_extents * 2.0, mass, MIN_I),
			Self::Capsule { radius, height } => {
				let r = *radius;
				let h = *height;
				let cyl_mass = mass * (h / (4.0_f32 / 3.0).mul_add(r, h));
				let cap_mass = mass - cyl_mass;
				let ix = cyl_mass.mul_add(
					(1.0_f32 / 12.0).mul_add(h * h, 0.25 * r * r),
					cap_mass * (0.4 * r).mul_add(r, (3.0_f32 / 8.0).mul_add(h * r, 0.25 * h * h)),
				);
				let iy = (0.5 * cyl_mass * r).mul_add(r, 0.4 * cap_mass * r * r);
				Mat3::from_diagonal(Vec3::new(ix.max(MIN_I), iy.max(MIN_I), ix.max(MIN_I)))
			}
			Self::Cylinder { radius, half_height } => {
				let r = *radius;
				let h = half_height * 2.0;
				let ixz = ((1.0 / 12.0) * mass * (3.0 * r).mul_add(r, h * h)).max(MIN_I);
				let iy = (0.5 * mass * r * r).max(MIN_I);
				Mat3::from_diagonal(Vec3::new(ixz, iy, ixz))
			}
			Self::Cone { radius, height } => {
				let r = *radius;
				let h = *height;
				let ixz = ((3.0 / 20.0) * mass * (r * r).mul_add(1.0, 0.25 * h * h)).max(MIN_I);
				let iy = (0.3 * mass * r * r).max(MIN_I);
				Mat3::from_diagonal(Vec3::new(ixz, iy, ixz))
			}
			Self::ConvexHull { vertices } => convex_hull::compute_inertia(vertices, mass, MIN_I)
				.unwrap_or_else(|| aabb_inertia(self.compute_local_aabb().size(), mass, MIN_I)),
			Self::Heightfield(_) | Self::StaticMesh(_) => Mat3::IDENTITY,
			Self::Compound(children) => compound::compute_inertia(children, mass),
			Self::Triangle(_) => aabb_inertia(self.compute_local_aabb().size(), mass, MIN_I),
		}
	}

	/// Returns the furthest point on the shape in world space along `world_dir`.
	#[must_use]
	pub fn support_point(&self, pose: &Pose, world_dir: Vec3) -> Vec3 {
		match self {
			Self::Sphere { radius } => {
				let dir_norm = try_normalize_vec3(world_dir).unwrap_or(Vec3::X);
				pose.position + dir_norm * *radius
			}
			Self::Box { half_extents } => {
				let local_dir = pose.orientation.conjugate() * world_dir;
				let local_res = Vec3::new(
					if local_dir.x >= 0.0 {
						half_extents.x
					} else {
						-half_extents.x
					},
					if local_dir.y >= 0.0 {
						half_extents.y
					} else {
						-half_extents.y
					},
					if local_dir.z >= 0.0 {
						half_extents.z
					} else {
						-half_extents.z
					},
				);
				pose.transform_point(local_res)
			}
			Self::Capsule { radius, height } => {
				let local_dir = pose.orientation.conjugate() * world_dir;
				let half_h = *height * 0.5;
				let top = Vec3::new(0.0, half_h, 0.0);
				let bottom = Vec3::new(0.0, -half_h, 0.0);
				let cap_center = if local_dir.dot(top) > local_dir.dot(bottom) {
					top
				} else {
					bottom
				};
				let norm_dir = try_normalize_vec3(local_dir).unwrap_or(Vec3::X);
				pose.transform_point(cap_center + norm_dir * *radius)
			}
			Self::Cylinder { radius, half_height } => {
				let local_dir = pose.orientation.conjugate() * world_dir;
				let y = if local_dir.y >= 0.0 {
					*half_height
				} else {
					-*half_height
				};
				let r_xz = local_dir.x.mul_add(local_dir.x, local_dir.z * local_dir.z).sqrt();
				let (x, z) = if r_xz > 1e-12 {
					(*radius * (local_dir.x / r_xz), *radius * (local_dir.z / r_xz))
				} else {
					(0.0, 0.0)
				};
				pose.transform_point(Vec3::new(x, y, z))
			}
			Self::Cone { radius, height } => {
				let local_dir = pose.orientation.conjugate() * world_dir;
				let apex = Vec3::new(0.0, Self::cone_apex_y(*height), 0.0);
				let r_xz = local_dir.x.mul_add(local_dir.x, local_dir.z * local_dir.z).sqrt();
				let (bx, bz) = if r_xz > 1e-12 {
					(*radius * (local_dir.x / r_xz), *radius * (local_dir.z / r_xz))
				} else {
					(0.0, 0.0)
				};
				let base_pt = Vec3::new(bx, Self::cone_base_y(*height), bz);
				let local_res = if local_dir.dot(apex) >= local_dir.dot(base_pt) {
					apex
				} else {
					base_pt
				};
				pose.transform_point(local_res)
			}
			Self::ConvexHull { vertices } => convex_hull::support_point(vertices, pose, world_dir),
			Self::Triangle(tri) => {
				let local_dir = pose.orientation.conjugate() * world_dir;
				let d0 = tri.v0.dot(local_dir);
				let d1 = tri.v1.dot(local_dir);
				let d2 = tri.v2.dot(local_dir);
				let mut best = tri.v0;
				let mut max_d = d0;
				if d1 > max_d {
					max_d = d1;
					best = tri.v1;
				}
				if d2 > max_d {
					best = tri.v2;
				}
				pose.transform_point(best)
			}
			Self::Compound(children) => compound::support_point(children, pose, world_dir),
			Self::StaticMesh(_) | Self::Heightfield(_) => pose.position,
		}
	}

	/// Extracts the supporting face (1-point, 2-vertex segment, or convex CCW polygon)
	/// in world space for the outward direction `world_dir`.
	#[must_use]
	pub fn supporting_face(&self, pose: &Pose, world_dir: Vec3) -> SupportingFace {
		let mut face = SupportingFace::default();
		let Some(dir) = try_normalize_vec3(world_dir) else {
			return face;
		};
		let local_dir = pose.orientation.conjugate() * dir;

		match self {
			Self::Sphere { radius } => {
				face.face_id = 1;
				face.push(pose.position + dir * *radius);
			}
			Self::Box { half_extents: h } => {
				fill_box_face(pose, *h, local_dir, &mut face);
			}
			Self::Capsule { radius, height } => {
				let half_h = *height * 0.5;
				if local_dir.y.abs() < 0.25 && half_h > 1e-5 {
					let radial = try_normalize_vec3(Vec3::new(local_dir.x, 0.0, local_dir.z)).unwrap_or(Vec3::X);
					face.face_id = 1;
					face.push(pose.transform_point(Vec3::new(0.0, half_h, 0.0) + radial * *radius));
					face.push(pose.transform_point(Vec3::new(0.0, -half_h, 0.0) + radial * *radius));
				} else {
					face.face_id = if local_dir.y >= 0.0 { 2 } else { 3 };
					face.push(self.support_point(pose, dir));
				}
			}
			Self::Cylinder { radius, half_height } => {
				if local_dir.y.abs() > FRAC_1_SQRT_2 {
					let sign = if local_dir.y >= 0.0 { 1.0 } else { -1.0 };
					let cap_y = sign * *half_height;
					face.face_id = if sign > 0.0 { 1 } else { 2 };
					const RING: usize = 8;
					for k in 0..RING {
						let idx = if sign > 0.0 { RING - 1 - k } else { k };
						let ang = (idx as f32 / RING as f32) * TAU;
						face.push(pose.transform_point(Vec3::new(ang.cos() * *radius, cap_y, ang.sin() * *radius)));
					}
				} else {
					let radial = try_normalize_vec3(Vec3::new(local_dir.x, 0.0, local_dir.z)).unwrap_or(Vec3::X);
					face.face_id = 3;
					face.push(pose.transform_point(Vec3::new(radial.x * *radius, *half_height, radial.z * *radius)));
					face.push(pose.transform_point(Vec3::new(radial.x * *radius, -*half_height, radial.z * *radius)));
				}
			}
			Self::Cone { radius, height } => {
				if local_dir.y < -0.5 {
					let base_y = Self::cone_base_y(*height);
					face.face_id = 1;
					const RING: usize = 8;
					for k in 0..RING {
						let ang = (k as f32 / RING as f32) * TAU;
						face.push(pose.transform_point(Vec3::new(ang.cos() * *radius, base_y, ang.sin() * *radius)));
					}
				} else if local_dir.y > 0.75 {
					face.face_id = 2;
					face.push(pose.transform_point(Vec3::new(0.0, Self::cone_apex_y(*height), 0.0)));
				} else {
					let radial = try_normalize_vec3(Vec3::new(local_dir.x, 0.0, local_dir.z)).unwrap_or(Vec3::X);
					face.face_id = 3;
					face.push(pose.transform_point(Vec3::new(
						radial.x * *radius,
						Self::cone_base_y(*height),
						radial.z * *radius,
					)));
					face.push(pose.transform_point(Vec3::new(0.0, Self::cone_apex_y(*height), 0.0)));
				}
			}
			Self::Triangle(tri) => {
				let v0 = pose.transform_point(tri.v0);
				let v1 = pose.transform_point(tri.v1);
				let v2 = pose.transform_point(tri.v2);
				let tri_n = (v1 - v0).cross(v2 - v0);
				face.face_id = 1;
				if tri_n.dot(dir) >= 0.0 {
					face.push(v0);
					face.push(v1);
					face.push(v2);
				} else {
					face.push(v0);
					face.push(v2);
					face.push(v1);
				}
			}
			Self::ConvexHull { vertices } => {
				convex_hull::fill_supporting_face(vertices, pose, dir, local_dir, &mut face);
			}
			Self::Compound(_) | Self::StaticMesh(_) | Self::Heightfield(_) => {
				face.face_id = 1;
				face.push(self.support_point(pose, dir));
			}
		}
		face
	}
}

fn aabb_inertia(size: Vec3, mass: f32, min_i: f32) -> Mat3 {
	let ix = ((1.0 / 12.0) * mass * size.y.mul_add(size.y, size.z * size.z)).max(min_i);
	let iy = ((1.0 / 12.0) * mass * size.x.mul_add(size.x, size.z * size.z)).max(min_i);
	let iz = ((1.0 / 12.0) * mass * size.x.mul_add(size.x, size.y * size.y)).max(min_i);
	Mat3::from_diagonal(Vec3::new(ix, iy, iz))
}

fn fill_box_face(pose: &Pose, h: Vec3, local_dir: Vec3, face: &mut SupportingFace) {
	let ax = local_dir.x.abs();
	let ay = local_dir.y.abs();
	let az = local_dir.z.abs();
	let (verts, fid) = if ax >= ay && ax >= az {
		if local_dir.x >= 0.0 {
			(
				[
					Vec3::new(h.x, -h.y, -h.z),
					Vec3::new(h.x, h.y, -h.z),
					Vec3::new(h.x, h.y, h.z),
					Vec3::new(h.x, -h.y, h.z),
				],
				1u32,
			)
		} else {
			(
				[
					Vec3::new(-h.x, -h.y, h.z),
					Vec3::new(-h.x, h.y, h.z),
					Vec3::new(-h.x, h.y, -h.z),
					Vec3::new(-h.x, -h.y, -h.z),
				],
				2u32,
			)
		}
	} else if ay >= az {
		if local_dir.y >= 0.0 {
			(
				[
					Vec3::new(-h.x, h.y, h.z),
					Vec3::new(h.x, h.y, h.z),
					Vec3::new(h.x, h.y, -h.z),
					Vec3::new(-h.x, h.y, -h.z),
				],
				3u32,
			)
		} else {
			(
				[
					Vec3::new(-h.x, -h.y, -h.z),
					Vec3::new(h.x, -h.y, -h.z),
					Vec3::new(h.x, -h.y, h.z),
					Vec3::new(-h.x, -h.y, h.z),
				],
				4u32,
			)
		}
	} else if local_dir.z >= 0.0 {
		(
			[
				Vec3::new(-h.x, -h.y, h.z),
				Vec3::new(h.x, -h.y, h.z),
				Vec3::new(h.x, h.y, h.z),
				Vec3::new(-h.x, h.y, h.z),
			],
			5u32,
		)
	} else {
		(
			[
				Vec3::new(h.x, -h.y, -h.z),
				Vec3::new(-h.x, -h.y, -h.z),
				Vec3::new(-h.x, h.y, -h.z),
				Vec3::new(h.x, h.y, -h.z),
			],
			6u32,
		)
	};
	face.face_id = fid;
	for v in verts {
		face.push(pose.transform_point(v));
	}
}
