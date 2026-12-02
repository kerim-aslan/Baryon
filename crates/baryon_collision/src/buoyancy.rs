// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Exact submerged volume and center-of-buoyancy queries for convex and compound shapes.

use crate::shape::Shape;
use crate::slicing::{
	HalfspaceClipResult, clip_polyhedron_halfspace, compute_polyhedron_volume_and_com, shape_to_polyhedron,
};
use baryon_math::{DVec3, Plane, Pose, Vec3, try_normalize_vec3};
use core::f64::consts::PI;

/// Submerged geometric volume and centroid of a shape clipped against a fluid surface plane.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SubmergedVolume {
	/// Submerged volume in cubic meters (`> 0`).
	pub volume: f32,
	/// Fraction of total shape volume submerged, in `(0, 1]`.
	pub submerged_fraction: f32,
	/// Volumetric centroid (Center of Buoyancy) of the submerged portion.
	pub center_of_buoyancy: Vec3,
}

fn compute_shape_total_volume(shape: &Shape) -> Option<f32> {
	match shape {
		Shape::StaticMesh(_) | Shape::Heightfield(_) | Shape::Triangle(_) => None,
		Shape::ConvexHull { .. } => {
			let poly = shape_to_polyhedron(shape)?;
			let (vol, _) = compute_polyhedron_volume_and_com(&poly)?;
			Some(vol)
		}
		Shape::Compound(children) => {
			let mut total = 0.0_f64;
			for child in children.iter() {
				if let Some(v) = compute_shape_total_volume(&child.shape) {
					total += f64::from(v);
				}
			}
			(total.is_finite() && total > 1e-12).then_some(total as f32)
		}
		_ => {
			let vol = shape.volume_estimate();
			(vol.is_finite() && vol > 1e-12).then_some(vol)
		}
	}
}

/// Computes the submerged volume and center of buoyancy of `shape` in its local frame
/// against `local_surface` (points with `local_surface.signed_distance(p) <= 0` are submerged).
///
/// Returns `None` if `shape` is non-volumetric (`StaticMesh`, `Heightfield`, `Triangle`),
/// completely above the surface, or if `local_surface` is invalid.
#[must_use]
pub fn compute_submerged_volume_local(shape: &Shape, local_surface: Plane) -> Option<SubmergedVolume> {
	let normal = try_normalize_vec3(local_surface.normal)?;
	if !local_surface.distance.is_finite() {
		return None;
	}
	let plane = Plane {
		normal,
		distance: local_surface.distance,
	};

	match shape {
		Shape::StaticMesh(_) | Shape::Heightfield(_) | Shape::Triangle(_) => None,
		Shape::Sphere { radius } => {
			if !radius.is_finite() || *radius <= 0.0 {
				return None;
			}
			let r = f64::from(*radius);
			let d = f64::from(plane.distance);
			if d >= r {
				return None;
			}
			let full_vol = (4.0 / 3.0) * PI * r * r * r;
			if full_vol <= 1e-12 {
				return None;
			}
			if d <= -r {
				return Some(SubmergedVolume {
					volume: full_vol as f32,
					submerged_fraction: 1.0,
					center_of_buoyancy: Vec3::ZERO,
				});
			}
			let h = (r - d).clamp(0.0, 2.0 * r);
			let cap_vol = (PI * h * h / 3.0) * (3.0 * r - h);
			if !cap_vol.is_finite() || cap_vol <= 1e-12 {
				return None;
			}
			let z_bar = -3.0 * (2.0 * r - h).powi(2) / (4.0 * (3.0 * r - h));
			let cob = plane.normal * (z_bar as f32);
			let fraction = (cap_vol / full_vol).clamp(0.0, 1.0) as f32;
			Some(SubmergedVolume {
				volume: cap_vol as f32,
				submerged_fraction: fraction,
				center_of_buoyancy: cob,
			})
		}
		Shape::Compound(children) => {
			if children.is_empty() {
				return None;
			}
			let mut total_vol = 0.0_f64;
			let mut sub_vol = 0.0_f64;
			let mut weighted_cob = DVec3::ZERO;
			let p_parent = -plane.normal * plane.distance;

			for child in children.iter() {
				let Some(child_full_vol) = compute_shape_total_volume(&child.shape) else {
					continue;
				};
				total_vol += f64::from(child_full_vol);

				let inv_rot = child.local_pose.orientation.conjugate();
				let Some(n_child) = try_normalize_vec3(inv_rot * plane.normal) else {
					continue;
				};
				let p_child = inv_rot * (p_parent - child.local_pose.position);
				let Some(child_plane) = Plane::try_from_point_normal(p_child, n_child) else {
					continue;
				};
				if let Some(sub) = compute_submerged_volume_local(&child.shape, child_plane) {
					let v = f64::from(sub.volume);
					let cob_parent = child.local_pose.transform_point(sub.center_of_buoyancy);
					sub_vol += v;
					weighted_cob += cob_parent.as_dvec3() * v;
				}
			}

			if !sub_vol.is_finite() || sub_vol <= 1e-12 || !total_vol.is_finite() || total_vol <= 1e-12 {
				return None;
			}
			let cob = (weighted_cob / sub_vol).as_vec3();
			let fraction = (sub_vol / total_vol).clamp(0.0, 1.0) as f32;
			Some(SubmergedVolume {
				volume: sub_vol as f32,
				submerged_fraction: fraction,
				center_of_buoyancy: cob,
			})
		}
		Shape::Box { .. }
		| Shape::ConvexHull { .. }
		| Shape::Cylinder { .. }
		| Shape::Capsule { .. }
		| Shape::Cone { .. } => {
			let aabb = shape.compute_local_aabb();
			let center = aabb.center();
			let he = aabb.half_extents();
			let proj_r = plane.normal.abs().dot(he);
			let dist_c = plane.signed_distance(center);
			if dist_c - proj_r >= 0.0 {
				return None;
			}
			if dist_c + proj_r <= 0.0 {
				return match shape {
					Shape::ConvexHull { .. } => {
						let poly = shape_to_polyhedron(shape)?;
						let (vol, com) = compute_polyhedron_volume_and_com(&poly)?;
						Some(SubmergedVolume {
							volume: vol,
							submerged_fraction: 1.0,
							center_of_buoyancy: com,
						})
					}
					_ => {
						let vol = shape.volume_estimate();
						(vol.is_finite() && vol > 1e-12).then_some(SubmergedVolume {
							volume: vol,
							submerged_fraction: 1.0,
							center_of_buoyancy: Vec3::ZERO,
						})
					}
				};
			}

			let poly = shape_to_polyhedron(shape)?;
			let (poly_vol, poly_com) = compute_polyhedron_volume_and_com(&poly)?;
			let target_full_vol = match shape {
				Shape::Cylinder { .. } | Shape::Capsule { .. } | Shape::Cone { .. } => {
					let est = shape.volume_estimate();
					if est.is_finite() && est > 1e-12 {
						est
					} else {
						poly_vol
					}
				}
				_ => poly_vol,
			};

			match clip_polyhedron_halfspace(&poly, plane) {
				HalfspaceClipResult::Empty => None,
				HalfspaceClipResult::Unchanged => Some(SubmergedVolume {
					volume: target_full_vol,
					submerged_fraction: 1.0,
					center_of_buoyancy: poly_com,
				}),
				HalfspaceClipResult::Clipped(sub_poly) => {
					let (sub_vol, sub_com) = compute_polyhedron_volume_and_com(&sub_poly)?;
					let frac = (sub_vol / poly_vol).clamp(0.0, 1.0);
					let scaled_vol = target_full_vol * frac;
					(scaled_vol.is_finite() && scaled_vol > 1e-12).then_some(SubmergedVolume {
						volume: scaled_vol,
						submerged_fraction: frac,
						center_of_buoyancy: sub_com,
					})
				}
			}
		}
	}
}

/// Computes the world-space submerged volume and center of buoyancy of `shape` placed at `pose`
/// against `world_surface` (points with `world_surface.signed_distance(p) <= 0` are submerged).
///
/// Returns `None` if `shape` is non-volumetric, completely above the surface, or if inputs are invalid.
#[must_use]
pub fn compute_submerged_volume(shape: &Shape, pose: &Pose, world_surface: Plane) -> Option<SubmergedVolume> {
	if !pose.is_finite() || !world_surface.distance.is_finite() {
		return None;
	}
	let normal = try_normalize_vec3(world_surface.normal)?;
	let inv_rot = pose.orientation.conjugate();
	let local_normal = try_normalize_vec3(inv_rot * normal)?;
	let world_pt = -normal * world_surface.distance;
	let local_pt = inv_rot * (world_pt - pose.position);
	let local_plane = Plane::try_from_point_normal(local_pt, local_normal)?;

	let mut sub = compute_submerged_volume_local(shape, local_plane)?;
	sub.center_of_buoyancy = pose.transform_point(sub.center_of_buoyancy);
	Some(sub)
}
