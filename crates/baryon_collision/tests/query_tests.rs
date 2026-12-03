// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for spatial query primitives in `baryon_collision`.

use baryon_collision::{CompoundChild, DynamicBvh, HeightfieldData, NarrowPhase, Shape, StaticMeshData, Triangle};
use baryon_math::{Aabb, Pose, Quat, Vec3};
use core::f32::consts::FRAC_PI_4;
use std::sync::Arc;

#[test]
fn aabb_closest_point_and_distance_squared() {
	let aabb = Aabb::new(Vec3::new(-1.0, -2.0, -3.0), Vec3::new(1.0, 2.0, 3.0));

	// Inside point
	let p_in = Vec3::new(0.25, -0.5, 1.0);
	assert_eq!(aabb.closest_point(p_in), p_in);
	assert_eq!(aabb.distance_squared_to_point(p_in), 0.0);

	// Outside face
	let p_face = Vec3::new(4.0, 0.0, 0.0);
	assert_eq!(aabb.closest_point(p_face), Vec3::new(1.0, 0.0, 0.0));
	assert!((aabb.distance_squared_to_point(p_face) - 9.0).abs() < 1e-6);

	// Outside corner
	let p_corner = Vec3::new(2.0, 4.0, -6.0);
	assert_eq!(aabb.closest_point(p_corner), Vec3::new(1.0, 2.0, -3.0));
	// (1)^2 + (2)^2 + (-3)^2 = 1 + 4 + 9 = 14
	assert!((aabb.distance_squared_to_point(p_corner) - 14.0).abs() < 1e-6);
}

#[test]
fn dynamic_bvh_query_point_pruned_matches_brute_force() {
	let mut bvh = DynamicBvh::new();
	let mut entries = Vec::new();
	for i in 0..150u32 {
		let x = ((i * 29) % 30) as f32 - 15.0;
		let y = ((i * 43) % 20) as f32 - 10.0;
		let z = ((i * 61) % 24) as f32 - 12.0;
		let aabb = Aabb::from_center_half_extents(Vec3::new(x, y, z), Vec3::splat(0.4));
		let leaf = bvh.insert_leaf(i, &aabb);
		entries.push((i, leaf, aabb));
	}

	let query_pt = Vec3::new(2.3, -1.7, 4.1);

	// Unbounded nearest AABB
	let mut best_bvh_id = None;
	let mut best_bvh_d2 = f32::INFINITY;
	bvh.query_point_pruned(query_pt, f32::INFINITY, |id, cur_max| {
		let d2 = entries[id as usize].2.distance_squared_to_point(query_pt);
		if d2 < best_bvh_d2 {
			best_bvh_d2 = d2;
			best_bvh_id = Some(id);
			return d2;
		}
		cur_max
	});

	let (expected_id, _, _) = entries
		.iter()
		.min_by(|a, b| {
			a.2.distance_squared_to_point(query_pt)
				.total_cmp(&b.2.distance_squared_to_point(query_pt))
		})
		.unwrap();
	assert!((best_bvh_d2 - entries[*expected_id as usize].2.distance_squared_to_point(query_pt)).abs() < 1e-6);
	assert!(best_bvh_id.is_some());

	// Tight bound excluding everything
	let mut visited_tight = 0usize;
	bvh.query_point_pruned(Vec3::new(1000.0, 1000.0, 1000.0), 1.0, |_, cur_max| {
		visited_tight += 1;
		cur_max
	});
	assert_eq!(visited_tight, 0);
}

#[test]
fn compute_penetration_separates_all_shape_pairs() {
	let box_b = Shape::Box {
		half_extents: Vec3::new(1.0, 1.0, 1.0),
	};
	let pose_b = Pose::from_position(Vec3::ZERO);

	let hull_verts = vec![
		Vec3::new(-0.5, -0.5, -0.5),
		Vec3::new(0.5, -0.5, -0.5),
		Vec3::new(0.5, -0.5, 0.5),
		Vec3::new(-0.5, -0.5, 0.5),
		Vec3::new(0.0, 0.7, 0.0),
	];

	let compound_a = Shape::compound(vec![
		CompoundChild::new(
			Shape::Sphere { radius: 0.4 },
			Pose::from_position(Vec3::new(-0.2, 0.0, 0.0)),
		),
		CompoundChild::new(
			Shape::Sphere { radius: 0.4 },
			Pose::from_position(Vec3::new(0.2, 0.0, 0.0)),
		),
	]);

	let pairs: Vec<(Shape, Pose, Shape, Pose)> = vec![
		(
			Shape::Sphere { radius: 0.5 },
			Pose::from_position(Vec3::new(0.6, 0.0, 0.0)),
			Shape::Sphere { radius: 0.5 },
			pose_b,
		),
		(
			Shape::Sphere { radius: 0.5 },
			Pose::from_position(Vec3::new(1.2, 0.1, 0.0)),
			box_b.clone(),
			pose_b,
		),
		(
			box_b.clone(),
			Pose::from_position(Vec3::new(-1.2, 0.0, 0.0)),
			Shape::Sphere { radius: 0.5 },
			pose_b,
		),
		(
			Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			Pose::new(Vec3::new(0.0, 1.3, 0.0), Quat::from_rotation_y(FRAC_PI_4)),
			box_b.clone(),
			pose_b,
		),
		(
			Shape::Capsule {
				radius: 0.4,
				height: 1.0,
			},
			Pose::from_position(Vec3::new(0.0, 1.5, 0.0)),
			box_b.clone(),
			pose_b,
		),
		(
			Shape::convex_hull(hull_verts),
			Pose::from_position(Vec3::new(0.0, 1.35, 0.0)),
			box_b,
			pose_b,
		),
		(
			compound_a,
			Pose::from_position(Vec3::new(0.0, 1.15, 0.0)),
			Shape::Box {
				half_extents: Vec3::new(2.0, 1.0, 2.0),
			},
			pose_b,
		),
	];

	for (idx, (sa, pa, sb, pb)) in pairs.iter().enumerate() {
		let hit =
			NarrowPhase::compute_penetration(sa, pa, sb, pb).unwrap_or_else(|| panic!("pair {idx} should overlap"));
		assert!(hit.depth > 0.0, "pair {idx} depth must be positive");
		assert!((hit.normal.length() - 1.0).abs() < 1e-4, "pair {idx} unit normal");
		let separated = Pose::new(pa.position + hit.normal * (hit.depth + 2e-3), pa.orientation);
		assert!(
			!NarrowPhase::test_overlap(sa, &separated, sb, pb),
			"pair {idx} remained overlapping after MTD separation"
		);
	}
}

#[test]
fn compute_penetration_mesh_and_heightfield_respect_active_edges() {
	// Flat 2-triangle quad on y = 0 with an internal seam along x = z.
	let verts = vec![
		Vec3::new(-2.0, 0.0, -2.0),
		Vec3::new(-2.0, 0.0, 2.0),
		Vec3::new(2.0, 0.0, 2.0),
		Vec3::new(2.0, 0.0, -2.0),
	];
	let indices = vec![0, 1, 2, 0, 2, 3];
	let mesh = Shape::StaticMesh(Arc::new(StaticMeshData::new(&verts, &indices).unwrap()));

	let sph = Shape::Sphere { radius: 0.5 };
	let sph_pose = Pose::from_position(Vec3::new(0.0, 0.3, 0.0));
	let mesh_hit = NarrowPhase::compute_penetration(&sph, &sph_pose, &mesh, &Pose::IDENTITY).unwrap();
	assert!(
		mesh_hit.normal.y > 0.99,
		"seam normal should point straight up: {:?}",
		mesh_hit.normal
	);
	assert!((mesh_hit.depth - 0.2).abs() < 1e-3);

	let hf = Shape::Heightfield(Arc::new(HeightfieldData::new(4, 4, 2.0, vec![0.0; 16], true)));
	let hf_hit = NarrowPhase::compute_penetration(&sph, &sph_pose, &hf, &Pose::IDENTITY).unwrap();
	assert!(hf_hit.normal.y > 0.99);
	assert!((hf_hit.depth - 0.2).abs() < 1e-3);
}

#[test]
fn closest_point_primitives_outside_and_inside() {
	// Sphere
	let sph = Shape::Sphere { radius: 1.0 };
	let out_sph = NarrowPhase::closest_point(&sph, &Pose::IDENTITY, Vec3::new(3.0, 0.0, 0.0));
	assert!(!out_sph.is_inside);
	assert!((out_sph.distance - 2.0).abs() < 1e-5);
	assert!((out_sph.point - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5);
	let in_sph = NarrowPhase::closest_point(&sph, &Pose::IDENTITY, Vec3::new(0.2, 0.0, 0.0));
	assert!(in_sph.is_inside);
	assert_eq!(in_sph.distance, 0.0);

	// Rotated Box
	let box_shape = Shape::Box {
		half_extents: Vec3::new(1.0, 2.0, 1.0),
	};
	let box_pose = Pose::new(Vec3::new(0.0, 1.0, 0.0), Quat::from_rotation_y(FRAC_PI_4));
	let out_box = NarrowPhase::closest_point(&box_shape, &box_pose, Vec3::new(0.0, 5.0, 0.0));
	assert!(!out_box.is_inside);
	assert!((out_box.distance - 2.0).abs() < 1e-5);
	assert!((out_box.normal - Vec3::Y).length() < 1e-5);
	let in_box = NarrowPhase::closest_point(&box_shape, &box_pose, Vec3::new(0.0, 1.5, 0.0));
	assert!(in_box.is_inside);
	assert_eq!(in_box.distance, 0.0);

	// Capsule
	let cap = Shape::Capsule {
		radius: 0.5,
		height: 2.0,
	};
	let out_cap = NarrowPhase::closest_point(&cap, &Pose::IDENTITY, Vec3::new(1.5, 0.5, 0.0));
	assert!(!out_cap.is_inside);
	assert!((out_cap.distance - 1.0).abs() < 1e-5);
	assert!((out_cap.normal - Vec3::X).length() < 1e-5);
	let in_cap = NarrowPhase::closest_point(&cap, &Pose::IDENTITY, Vec3::new(0.1, 0.0, 0.0));
	assert!(in_cap.is_inside);

	// Cylinder
	let cyl = Shape::Cylinder {
		radius: 1.0,
		half_height: 1.5,
	};
	let out_cyl = NarrowPhase::closest_point(&cyl, &Pose::IDENTITY, Vec3::new(2.0, 0.0, 0.0));
	assert!(!out_cyl.is_inside);
	assert!((out_cyl.distance - 1.0).abs() < 1e-5);
	let in_cyl = NarrowPhase::closest_point(&cyl, &Pose::IDENTITY, Vec3::new(0.0, 1.4, 0.0));
	assert!(in_cyl.is_inside);
	assert!((in_cyl.normal - Vec3::Y).length() < 1e-5);

	// Cone
	let cone = Shape::Cone {
		radius: 1.0,
		height: 2.0,
	};
	let out_cone = NarrowPhase::closest_point(&cone, &Pose::IDENTITY, Vec3::new(0.0, 2.5, 0.0));
	assert!(!out_cone.is_inside);
	// Apex is at 0.75 * 2.0 = 1.5, so distance to y=2.5 is 1.0
	assert!((out_cone.distance - 1.0).abs() < 1e-3);
	let in_cone = NarrowPhase::closest_point(&cone, &Pose::IDENTITY, Vec3::new(0.0, 0.0, 0.0));
	assert!(in_cone.is_inside);

	// ConvexHull (unit cube)
	let cube_verts = vec![
		Vec3::new(-1.0, -1.0, -1.0),
		Vec3::new(1.0, -1.0, -1.0),
		Vec3::new(1.0, 1.0, -1.0),
		Vec3::new(-1.0, 1.0, -1.0),
		Vec3::new(-1.0, -1.0, 1.0),
		Vec3::new(1.0, -1.0, 1.0),
		Vec3::new(1.0, 1.0, 1.0),
		Vec3::new(-1.0, 1.0, 1.0),
	];
	let hull = Shape::convex_hull(cube_verts);
	let out_hull = NarrowPhase::closest_point(&hull, &Pose::IDENTITY, Vec3::new(0.0, 3.0, 0.0));
	assert!(!out_hull.is_inside);
	assert!((out_hull.distance - 2.0).abs() < 1e-3);
	let in_hull = NarrowPhase::closest_point(&hull, &Pose::IDENTITY, Vec3::new(0.1, 0.2, 0.0));
	assert!(in_hull.is_inside);

	// Triangle
	let tri = Shape::Triangle(Triangle::new(
		Vec3::new(-1.0, 0.0, -1.0),
		Vec3::new(1.0, 0.0, -1.0),
		Vec3::new(0.0, 0.0, 1.0),
	));
	let out_tri = NarrowPhase::closest_point(&tri, &Pose::IDENTITY, Vec3::new(0.0, 2.5, 0.0));
	assert!(!out_tri.is_inside);
	assert!((out_tri.distance - 2.5).abs() < 1e-5);

	// Compound
	let comp = Shape::compound(vec![
		CompoundChild::new(
			Shape::Sphere { radius: 0.5 },
			Pose::from_position(Vec3::new(-3.0, 0.0, 0.0)),
		),
		CompoundChild::new(
			Shape::Sphere { radius: 0.5 },
			Pose::from_position(Vec3::new(3.0, 0.0, 0.0)),
		),
	]);
	let out_comp = NarrowPhase::closest_point(&comp, &Pose::IDENTITY, Vec3::new(5.0, 0.0, 0.0));
	assert!(!out_comp.is_inside);
	assert!((out_comp.distance - 1.5).abs() < 1e-5);

	// StaticMesh & Heightfield
	let verts = vec![
		Vec3::new(-2.0, 0.0, -2.0),
		Vec3::new(-2.0, 0.0, 2.0),
		Vec3::new(2.0, 0.0, 2.0),
		Vec3::new(2.0, 0.0, -2.0),
	];
	let mesh = Shape::StaticMesh(Arc::new(StaticMeshData::new(&verts, &[0, 1, 2, 0, 2, 3]).unwrap()));
	let out_mesh = NarrowPhase::closest_point(&mesh, &Pose::IDENTITY, Vec3::new(0.5, 1.25, -0.5));
	assert!(!out_mesh.is_inside);
	assert!((out_mesh.distance - 1.25).abs() < 1e-5);

	let hf = Shape::Heightfield(Arc::new(HeightfieldData::new(4, 4, 1.0, vec![0.0; 16], true)));
	let out_hf = NarrowPhase::closest_point(&hf, &Pose::IDENTITY, Vec3::new(0.2, 2.0, -0.3));
	assert!(!out_hf.is_inside);
	assert!((out_hf.distance - 2.0).abs() < 1e-5);
}
