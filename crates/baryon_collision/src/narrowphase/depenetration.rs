// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

use super::{CollisionInfo, NarrowPhase};
use crate::manifold::ContactManifold;
use crate::query::DepenetrationHit;
use crate::shape::{Shape, Triangle};
use baryon_core::BodyHandle;
use baryon_math::{Aabb, Pose, Vec3};
use baryon_math::hint::unlikely;

impl NarrowPhase {
	/// Computes the minimum translation vector (MTD) contact separating overlapping `shape_a`
	/// at `pose_a` from stationary `shape_b` at `pose_b`.
	///
	/// The returned `normal` always points **`B -> A`** (from `shape_b` toward `shape_a`),
	/// so translating `shape_a` by `normal * depth` resolves the overlap.
	#[must_use]
	pub fn compute_penetration(
		shape_a: &Shape,
		pose_a: &Pose,
		shape_b: &Shape,
		pose_b: &Pose,
	) -> Option<DepenetrationHit> {
		if let Shape::Compound(children_a) = shape_a {
			let mut deepest: Option<DepenetrationHit> = None;
			for child in children_a.iter() {
				let child_pose = pose_a.compose(&child.local_pose);
				if let Some(hit) = Self::compute_penetration(&child.shape, &child_pose, shape_b, pose_b)
					&& deepest.is_none_or(|d| hit.depth > d.depth)
				{
					deepest = Some(hit);
				}
			}
			return deepest;
		}

		if let Shape::Compound(children_b) = shape_b {
			let mut deepest: Option<DepenetrationHit> = None;
			for child in children_b.iter() {
				let child_pose = pose_b.compose(&child.local_pose);
				if let Some(hit) = Self::compute_penetration(shape_a, pose_a, &child.shape, &child_pose)
					&& deepest.is_none_or(|d| hit.depth > d.depth)
				{
					deepest = Some(hit);
				}
			}
			return deepest;
		}

		if unlikely(
			matches!(shape_a, Shape::StaticMesh(_) | Shape::Heightfield(_))
				&& matches!(shape_b, Shape::StaticMesh(_) | Shape::Heightfield(_)),
		) {
			return None;
		}

		if let Shape::StaticMesh(mesh_b) = shape_b {
			return penetration_against_triangles(shape_a, pose_a, pose_b, true, |qaabb, cb| {
				mesh_b.query_triangles_with_edges(qaabb, cb);
			});
		}
		if let Shape::Heightfield(hf_b) = shape_b {
			return penetration_against_triangles(shape_a, pose_a, pose_b, true, |qaabb, cb| {
				hf_b.query_triangles_with_edges(qaabb, cb);
			});
		}
		if let Shape::StaticMesh(mesh_a) = shape_a {
			return penetration_against_triangles(shape_b, pose_b, pose_a, false, |qaabb, cb| {
				mesh_a.query_triangles_with_edges(qaabb, cb);
			});
		}
		if let Shape::Heightfield(hf_a) = shape_a {
			return penetration_against_triangles(shape_b, pose_b, pose_a, false, |qaabb, cb| {
				hf_a.query_triangles_with_edges(qaabb, cb);
			});
		}

		let aabb_a = shape_a.compute_local_aabb().transform_by_pose(pose_a);
		let aabb_b = shape_b.compute_local_aabb().transform_by_pose(pose_b);
		if !aabb_a.intersects(&aabb_b) {
			return None;
		}

		let info: CollisionInfo = match (shape_a, shape_b) {
			(Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) => {
				Self::test_sphere_sphere(*ra, pose_a, *rb, pose_b)?
			}
			(Shape::Sphere { radius }, Shape::Box { half_extents }) => {
				Self::test_sphere_box(*radius, pose_a, *half_extents, pose_b)?
			}
			(Shape::Box { half_extents }, Shape::Sphere { radius }) => {
				let mut inv = Self::test_sphere_box(*radius, pose_b, *half_extents, pose_a)?;
				inv.normal = -inv.normal;
				inv
			}
			(Shape::Capsule { radius, height }, Shape::Sphere { radius: sr }) => {
				Self::test_capsule_sphere(*radius, *height, pose_a, *sr, pose_b)?
			}
			(Shape::Sphere { radius: sr }, Shape::Capsule { radius, height }) => {
				let mut inv = Self::test_capsule_sphere(*radius, *height, pose_b, *sr, pose_a)?;
				inv.normal = -inv.normal;
				inv
			}
			(Shape::Capsule { radius: ra, height: ha }, Shape::Capsule { radius: rb, height: hb }) => {
				Self::test_capsule_capsule(*ra, *ha, pose_a, *rb, *hb, pose_b)?
			}
			(Shape::Capsule { radius, height }, Shape::Box { half_extents }) => {
				Self::test_capsule_box(*radius, *height, pose_a, *half_extents, pose_b)?
			}
			(Shape::Box { half_extents }, Shape::Capsule { radius, height }) => {
				let mut inv = Self::test_capsule_box(*radius, *height, pose_b, *half_extents, pose_a)?;
				inv.normal = -inv.normal;
				inv
			}
			(Shape::Box { half_extents: ea }, Shape::Box { half_extents: eb }) => {
				let mut manifold = ContactManifold::new(BodyHandle::default(), BodyHandle::default());
				if !Self::test_box_box(*ea, pose_a, *eb, pose_b, &mut manifold) {
					return None;
				}
				let depth = manifold.penetration.max(0.0);
				if depth <= 0.0 {
					return None;
				}
				let deepest_pt_b = manifold.contacts[..manifold.contact_count as usize]
					.iter()
					.max_by(|c1, c2| c1.penetration.total_cmp(&c2.penetration))
					.map_or(pose_b.position, |cp| pose_b.transform_point(cp.local_point_b));
				return Some(DepenetrationHit {
					point: deepest_pt_b,
					normal: manifold.normal,
					depth,
					body: None,
				});
			}
			_ => {
				let simplex = Self::gjk(shape_a, pose_a, shape_b, pose_b)?;
				let mut epa = Self::epa(&simplex, shape_a, pose_a, shape_b, pose_b);
				if !epa.has_collision || epa.penetration <= 0.0 {
					return None;
				}
				// EPA returns normal pointing A -> B; flip to B -> A.
				epa.normal = -epa.normal;
				epa
			}
		};

		if !info.has_collision || info.penetration <= 0.0 {
			return None;
		}
		Some(DepenetrationHit {
			point: info.contact_point + info.normal * (info.penetration * 0.5),
			normal: info.normal,
			depth: info.penetration,
			body: None,
		})
	}
}

fn penetration_against_triangles(
	convex_shape: &Shape,
	convex_pose: &Pose,
	mesh_pose: &Pose,
	convex_is_a: bool,
	query_fn: impl FnOnce(&Aabb, &mut dyn FnMut(&Triangle, u8)),
) -> Option<DepenetrationHit> {
	let inv_rot = mesh_pose.orientation.conjugate();
	let rel_pose = Pose::new(
		inv_rot * (convex_pose.position - mesh_pose.position),
		inv_rot * convex_pose.orientation,
	);
	let query_aabb = convex_shape
		.compute_local_aabb()
		.transform_by_pose(&rel_pose)
		.expanded(Vec3::splat(0.02));

	let mut deepest: Option<DepenetrationHit> = None;
	let mut cb = |tri: &Triangle, active_edges: u8| {
		let tri_shape = Shape::Triangle(*tri);
		let Some(simplex) = NarrowPhase::gjk(convex_shape, convex_pose, &tri_shape, mesh_pose) else {
			return;
		};
		let info = NarrowPhase::epa(&simplex, convex_shape, convex_pose, &tri_shape, mesh_pose);
		if !info.has_collision {
			return;
		}

		// EPA returns A -> B (convex -> triangle), so negate for triangle -> convex.
		let raw_normal = -info.normal;
		let filtered_normal =
			NarrowPhase::filter_triangle_contact_normal(tri, mesh_pose, active_edges, info.contact_point, raw_normal);

		let mut contact_world_pt = info.contact_point;
		let mut depth = info.penetration;

		if filtered_normal.dot(raw_normal) < 0.999 {
			let v0_w = mesh_pose.transform_point(tri.v0);
			let v1_w = mesh_pose.transform_point(tri.v1);
			let v2_w = mesh_pose.transform_point(tri.v2);
			if (v1_w - v0_w).cross(v2_w - v0_w).length_squared() > 1e-12 {
				let pole = convex_shape.support_point(convex_pose, -filtered_normal);
				let plane_pen = (v0_w - pole).dot(filtered_normal);
				if plane_pen > 0.0 {
					contact_world_pt = pole + filtered_normal * (plane_pen * 0.5);
					depth = plane_pen;
				}
			}
		}

		if depth <= 0.0 {
			return;
		}

		let normal = if convex_is_a { filtered_normal } else { -filtered_normal };
		let point = contact_world_pt + normal * (depth * 0.5);
		let hit = DepenetrationHit {
			point,
			normal,
			depth,
			body: None,
		};
		if deepest.is_none_or(|d| hit.depth > d.depth) {
			deepest = Some(hit);
		}
	};

	query_fn(&query_aabb, &mut cb);
	deepest
}
