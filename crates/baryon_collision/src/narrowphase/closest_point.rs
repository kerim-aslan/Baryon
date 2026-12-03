// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{NarrowPhase, closest_point_on_segment};
use crate::query::ClosestPointHit;
use crate::shape::Shape;
use baryon_math::{Pose, Vec3, try_normalize_vec3};

impl NarrowPhase {
	/// Computes the closest point on `shape` at `pose` to world-space `point`.
	#[must_use]
	pub fn closest_point(shape: &Shape, pose: &Pose, point: Vec3) -> ClosestPointHit {
		Self::closest_point_within(shape, pose, point, f32::INFINITY).unwrap_or(ClosestPointHit {
			point,
			normal: Vec3::Y,
			distance: f32::INFINITY,
			is_inside: false,
			body: None,
		})
	}

	/// Computes the closest point on `shape` at `pose` to `point` if within `max_dist_sq`.
	#[must_use]
	pub fn closest_point_within(shape: &Shape, pose: &Pose, point: Vec3, max_dist_sq: f32) -> Option<ClosestPointHit> {
		if !point.is_finite() || max_dist_sq.is_nan() || max_dist_sq < 0.0 {
			return None;
		}

		match shape {
			Shape::Sphere { radius } => {
				let delta = point - pose.position;
				let dist_sq = delta.length_squared();
				let r_sq = radius * radius;
				if dist_sq > r_sq {
					let dist = dist_sq.sqrt();
					let d_surf = dist - radius;
					if d_surf * d_surf > max_dist_sq {
						return None;
					}
					let normal = delta / dist;
					Some(ClosestPointHit {
						point: pose.position + normal * *radius,
						normal,
						distance: d_surf,
						is_inside: false,
						body: None,
					})
				} else {
					let normal = try_normalize_vec3(delta).unwrap_or(Vec3::Y);
					Some(ClosestPointHit {
						point,
						normal,
						distance: 0.0,
						is_inside: true,
						body: None,
					})
				}
			}

			Shape::Box { half_extents } => {
				let local_p = pose.inverse_transform_point(point);
				let clamped = local_p.clamp(-*half_extents, *half_extents);
				let delta = local_p - clamped;
				let dist_sq = delta.length_squared();
				if dist_sq > 1e-12 {
					if dist_sq > max_dist_sq {
						return None;
					}
					let dist = dist_sq.sqrt();
					let local_n = delta / dist;
					Some(ClosestPointHit {
						point: pose.transform_point(clamped),
						normal: pose.orientation * local_n,
						distance: dist,
						is_inside: false,
						body: None,
					})
				} else {
					let d = *half_extents - local_p.abs();
					let local_n = if d.x <= d.y && d.x <= d.z {
						Vec3::new(if local_p.x >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0)
					} else if d.y <= d.z {
						Vec3::new(0.0, if local_p.y >= 0.0 { 1.0 } else { -1.0 }, 0.0)
					} else {
						Vec3::new(0.0, 0.0, if local_p.z >= 0.0 { 1.0 } else { -1.0 })
					};
					Some(ClosestPointHit {
						point,
						normal: pose.orientation * local_n,
						distance: 0.0,
						is_inside: true,
						body: None,
					})
				}
			}

			Shape::Capsule { radius, height } => {
				let axis = pose.orientation * Vec3::Y;
				let half_h = height * 0.5;
				let a = pose.position - axis * half_h;
				let b = pose.position + axis * half_h;
				let seg_pt = closest_point_on_segment(a, b, point);
				let delta = point - seg_pt;
				let dist_sq = delta.length_squared();
				let r_sq = radius * radius;
				if dist_sq > r_sq {
					let dist = dist_sq.sqrt();
					let d_surf = dist - radius;
					if d_surf * d_surf > max_dist_sq {
						return None;
					}
					let normal = delta / dist;
					Some(ClosestPointHit {
						point: seg_pt + normal * *radius,
						normal,
						distance: d_surf,
						is_inside: false,
						body: None,
					})
				} else {
					let normal = try_normalize_vec3(delta).unwrap_or_else(|| axis.any_orthonormal_pair().0);
					Some(ClosestPointHit {
						point,
						normal,
						distance: 0.0,
						is_inside: true,
						body: None,
					})
				}
			}

			Shape::Cylinder { radius, half_height } => {
				let local_p = pose.inverse_transform_point(point);
				let radial_sq = local_p.x * local_p.x + local_p.z * local_p.z;
				let radial = radial_sq.sqrt();
				if radial <= *radius && local_p.y.abs() <= *half_height {
					let d_rad = radius - radial;
					let d_y = half_height - local_p.y.abs();
					let local_n = if d_y <= d_rad {
						Vec3::new(0.0, if local_p.y >= 0.0 { 1.0 } else { -1.0 }, 0.0)
					} else if radial > 1e-6 {
						Vec3::new(local_p.x / radial, 0.0, local_p.z / radial)
					} else {
						Vec3::X
					};
					Some(ClosestPointHit {
						point,
						normal: pose.orientation * local_n,
						distance: 0.0,
						is_inside: true,
						body: None,
					})
				} else {
					let (cx, cz) = if radial > *radius && radial > 1e-12 {
						let s = radius / radial;
						(local_p.x * s, local_p.z * s)
					} else {
						(local_p.x, local_p.z)
					};
					let cy = local_p.y.clamp(-*half_height, *half_height);
					let closest_local = Vec3::new(cx, cy, cz);
					let delta = local_p - closest_local;
					let dist_sq = delta.length_squared();
					if dist_sq > max_dist_sq {
						return None;
					}
					let dist = dist_sq.sqrt();
					let local_n = try_normalize_vec3(delta).unwrap_or(Vec3::Y);
					Some(ClosestPointHit {
						point: pose.transform_point(closest_local),
						normal: pose.orientation * local_n,
						distance: dist,
						is_inside: false,
						body: None,
					})
				}
			}

			Shape::Triangle(tri) => {
				let local_p = pose.inverse_transform_point(point);
				let q_local = tri.closest_point(local_p);
				let delta = local_p - q_local;
				let dist_sq = delta.length_squared();
				let tri_n_local = try_normalize_vec3((tri.v1 - tri.v0).cross(tri.v2 - tri.v0)).unwrap_or(Vec3::Y);
				if dist_sq <= 1e-12 {
					Some(ClosestPointHit {
						point,
						normal: pose.orientation * tri_n_local,
						distance: 0.0,
						is_inside: true,
						body: None,
					})
				} else if dist_sq > max_dist_sq {
					None
				} else {
					let dist = dist_sq.sqrt();
					let local_n = delta / dist;
					Some(ClosestPointHit {
						point: pose.transform_point(q_local),
						normal: pose.orientation * local_n,
						distance: dist,
						is_inside: false,
						body: None,
					})
				}
			}

			Shape::Cone { .. } | Shape::ConvexHull { .. } => {
				let point_shape = Shape::Sphere { radius: 0.0 };
				let point_pose = Pose::from_position(point);
				let (dist, _, pt_b) = Self::gjk_distance(&point_shape, &point_pose, shape, pose);
				if dist > 1e-5 {
					if dist * dist > max_dist_sq {
						return None;
					}
					let normal = try_normalize_vec3(point - pt_b).unwrap_or(Vec3::Y);
					Some(ClosestPointHit {
						point: pt_b,
						normal,
						distance: dist,
						is_inside: false,
						body: None,
					})
				} else {
					let normal = try_normalize_vec3(point - pose.position).unwrap_or(Vec3::Y);
					Some(ClosestPointHit {
						point,
						normal,
						distance: 0.0,
						is_inside: true,
						body: None,
					})
				}
			}

			Shape::StaticMesh(mesh) => {
				let local_p = pose.inverse_transform_point(point);
				let (q_local, n_local, dist) = mesh.closest_point(local_p, max_dist_sq)?;
				let is_inside = dist <= 1e-6;
				Some(ClosestPointHit {
					point: if is_inside {
						point
					} else {
						pose.transform_point(q_local)
					},
					normal: pose.orientation * n_local,
					distance: if is_inside { 0.0 } else { dist },
					is_inside,
					body: None,
				})
			}

			Shape::Heightfield(hf) => {
				let local_p = pose.inverse_transform_point(point);
				let (q_local, n_local, dist) = hf.closest_point(local_p, max_dist_sq)?;
				let is_inside = dist <= 1e-6;
				Some(ClosestPointHit {
					point: if is_inside {
						point
					} else {
						pose.transform_point(q_local)
					},
					normal: pose.orientation * n_local,
					distance: if is_inside { 0.0 } else { dist },
					is_inside,
					body: None,
				})
			}

			Shape::Compound(children) => {
				let mut best_d2 = max_dist_sq;
				let mut best: Option<ClosestPointHit> = None;
				for child in children.iter() {
					let child_pose = pose.compose(&child.local_pose);
					if let Some(hit) = Self::closest_point_within(&child.shape, &child_pose, point, best_d2) {
						if hit.is_inside {
							return Some(hit);
						}
						let d2 = hit.distance * hit.distance;
						if best.is_none() || d2 < best_d2 {
							best_d2 = d2;
							best = Some(hit);
						}
					}
				}
				best
			}
		}
	}
}
