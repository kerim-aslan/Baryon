// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Integration tests for extended spatial queries (`QueryFilter`, `sweep_all`, `depenetrate_shape`, `closest_point`).

use baryon_collision::{HeightfieldData, Shape, StaticMeshData};
use baryon_core::{BodyType, CollisionFilter};
use baryon_dynamics::{BodyDesc, PhysicsWorld, QueryFilter};
use baryon_math::{Pose, Vec3};
use std::sync::Arc;

#[test]
fn query_filter_handles_exclude_triggers_body_types_and_predicates() {
	let mut world = PhysicsWorld::new();

	let static_wall = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.0, -3.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let trigger_box = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.0, -5.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Static,
			is_trigger: true,
			..Default::default()
		})
		.unwrap();

	let dynamic_box = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.0, -7.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Dynamic,
			..Default::default()
		})
		.unwrap();

	let kinematic_box = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.0, -9.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Kinematic,
			filter: CollisionFilter {
				layer: 1 << 2,
				mask: u32::MAX,
			},
			..Default::default()
		})
		.unwrap();

	// Exclude static_wall, skip triggers -> hits dynamic_box
	let hit = world
		.raycast_filtered(
			Vec3::ZERO,
			-Vec3::Z,
			20.0,
			QueryFilter::solid_only().with_exclude_body(static_wall),
		)
		.unwrap();
	assert_eq!(hit.body, Some(dynamic_box));

	// Exclude static_wall, include triggers -> hits trigger_box
	let hit_trig = world
		.raycast_filtered(Vec3::ZERO, -Vec3::Z, 20.0, QueryFilter::exclude(static_wall))
		.unwrap();
	assert_eq!(hit_trig.body, Some(trigger_box));

	// Only kinematic bodies
	let kin_only = QueryFilter::ALL.with_static(false).with_dynamic(false);
	let hit_kin = world.raycast_filtered(Vec3::ZERO, -Vec3::Z, 20.0, kin_only).unwrap();
	assert_eq!(hit_kin.body, Some(kinematic_box));

	// Custom predicate excluding both static_wall and dynamic_box
	let all_pred = world.raycast_all_with_predicate(Vec3::ZERO, -Vec3::Z, 20.0, QueryFilter::ALL, |h| {
		h != static_wall && h != dynamic_box
	});
	let bodies: Vec<_> = all_pred.iter().filter_map(|h| h.body).collect();
	assert_eq!(bodies, vec![trigger_box, kinematic_box]);

	// Overlap filter ignoring triggers & excluding static_wall
	let big_box = Shape::Box {
		half_extents: Vec3::new(2.0, 2.0, 12.0),
	};
	let overlaps = world.overlap_shape_filtered(
		&big_box,
		&Pose::IDENTITY,
		QueryFilter::solid_only().with_exclude_body(static_wall),
	);
	assert_eq!(overlaps, vec![dynamic_box, kinematic_box]);
}

#[test]
fn sweep_all_returns_sorted_hits_and_supports_exclusion() {
	let mut world = PhysicsWorld::new();

	let chassis = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Dynamic,
			..Default::default()
		})
		.unwrap();

	let target_near = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(4.0, 0.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let target_far = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(8.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 0.5 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let probe = Shape::Sphere { radius: 0.5 };
	let start = Pose::from_position(Vec3::ZERO);

	// Sweep including chassis sees chassis at distance 0, then near, then far.
	let all_hits = world.sweep_all(&probe, &start, Vec3::X, 15.0, u32::MAX);
	let all_bodies: Vec<_> = all_hits.iter().filter_map(|h| h.body).collect();
	assert_eq!(all_bodies, vec![chassis, target_near, target_far]);
	assert!(all_hits[0].distance < all_hits[1].distance);
	assert!(all_hits[1].distance < all_hits[2].distance);

	// Exclude chassis -> clean sweep hits target_near first, then target_far.
	let filtered_hits = world.sweep_all_filtered(&probe, &start, Vec3::X, 15.0, QueryFilter::exclude(chassis));
	let filtered_bodies: Vec<_> = filtered_hits.iter().filter_map(|h| h.body).collect();
	assert_eq!(filtered_bodies, vec![target_near, target_far]);
	assert!((filtered_hits[0].distance - 3.0).abs() < 1e-2);
	assert!((filtered_hits[1].distance - 7.0).abs() < 1e-2);

	let single_hit = world
		.sweep_shape_filtered(&probe, &start, Vec3::X, 15.0, QueryFilter::exclude(chassis))
		.unwrap();
	assert_eq!(single_hit.body, Some(target_near));
}

#[test]
fn depenetrate_shape_resolves_single_corner_and_terrain_overlaps() {
	let mut world = PhysicsWorld::new();

	// Floor (y <= 0)
	let floor = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, -0.5, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(10.0, 0.5, 10.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	// Wall X (x <= 0)
	let wall_x = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-0.5, 2.0, 0.0)),
			shape: Shape::Box {
				half_extents: Vec3::new(0.5, 3.0, 10.0),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	// Wall Z (z <= 0)
	let wall_z = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.0, 2.0, -0.5)),
			shape: Shape::Box {
				half_extents: Vec3::new(10.0, 3.0, 0.5),
			},
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	// Character capsule itself inside the world (must be excluded!)
	let char_body = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(0.25, 0.7, 0.25)),
			shape: Shape::Capsule {
				radius: 0.4,
				height: 1.0,
			},
			body_type: BodyType::Kinematic,
			..Default::default()
		})
		.unwrap();

	let capsule = Shape::Capsule {
		radius: 0.4,
		height: 1.0,
	};
	let embedded_pose = Pose::from_position(Vec3::new(0.25, 0.7, 0.25));
	let filter = QueryFilter::solid_only().with_exclude_body(char_body);

	let res = world.depenetrate_shape(&capsule, &embedded_pose, filter, 8);
	assert!(res.resolved, "corner depenetration should resolve: {res:?}");
	assert_eq!(res.hits.len(), 3);
	let hit_bodies: Vec<_> = res.hits.iter().filter_map(|h| h.body).collect();
	assert!(hit_bodies.contains(&floor));
	assert!(hit_bodies.contains(&wall_x));
	assert!(hit_bodies.contains(&wall_z));

	let final_pose = Pose::from_position(embedded_pose.position + res.translation);
	assert!(final_pose.position.x >= 0.4 - 1e-3);
	assert!(final_pose.position.y >= 0.9 - 1e-3);
	assert!(final_pose.position.z >= 0.4 - 1e-3);
	assert!(
		world
			.depenetrate_shape(&capsule, &final_pose, filter, 1)
			.hits
			.is_empty()
	);
	let nudged_pose = Pose::from_position(final_pose.position + Vec3::splat(1e-3));
	assert!(world.overlap_shape_filtered(&capsule, &nudged_pose, filter).is_empty());

	// Terrain depenetration against StaticMesh and Heightfield
	let mut terrain_world = PhysicsWorld::new();
	let verts = vec![
		Vec3::new(-4.0, 0.0, -4.0),
		Vec3::new(-4.0, 0.0, 4.0),
		Vec3::new(4.0, 0.0, 4.0),
		Vec3::new(4.0, 0.0, -4.0),
	];
	terrain_world
		.create_body(BodyDesc {
			pose: Pose::IDENTITY,
			shape: Shape::StaticMesh(Arc::new(StaticMeshData::new(&verts, &[0, 1, 2, 0, 2, 3]).unwrap())),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();
	terrain_world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(20.0, 0.0, 0.0)),
			shape: Shape::Heightfield(Arc::new(HeightfieldData::new(4, 4, 2.0, vec![0.0; 16], true))),
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let mesh_res = terrain_world.depenetrate_shape(
		&Shape::Sphere { radius: 0.5 },
		&Pose::from_position(Vec3::new(0.0, 0.25, 0.0)),
		QueryFilter::ALL,
		4,
	);
	assert!(mesh_res.resolved);
	assert!((mesh_res.translation.y - 0.25).abs() < 1e-2);

	let hf_res = terrain_world.depenetrate_shape(
		&Shape::Sphere { radius: 0.5 },
		&Pose::from_position(Vec3::new(20.0, 0.3, 0.0)),
		QueryFilter::ALL,
		4,
	);
	assert!(hf_res.resolved);
	assert!((hf_res.translation.y - 0.2).abs() < 1e-2);
}

#[test]
fn world_closest_point_respects_bounds_filter_and_tie_breaking() {
	let mut world = PhysicsWorld::new();

	let left = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(-3.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 1.0 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	let right = world
		.create_body(BodyDesc {
			pose: Pose::from_position(Vec3::new(3.0, 0.0, 0.0)),
			shape: Shape::Sphere { radius: 1.0 },
			body_type: BodyType::Static,
			..Default::default()
		})
		.unwrap();

	// Symmetric equidistant point at origin -> deterministic tie-break selects smaller BodyHandle (left).
	let sym_hit = world.closest_point(Vec3::ZERO, 10.0, QueryFilter::ALL).unwrap();
	assert_eq!(sym_hit.body, Some(left.min(right)));
	assert!(!sym_hit.is_inside);
	assert!((sym_hit.distance - 2.0).abs() < 1e-5);

	// Excluding `left` returns `right`.
	let right_hit = world
		.closest_point(Vec3::ZERO, 10.0, QueryFilter::exclude(left))
		.unwrap();
	assert_eq!(right_hit.body, Some(right));
	assert!((right_hit.distance - 2.0).abs() < 1e-5);

	// Tight max_distance returns None.
	assert!(world.closest_point(Vec3::ZERO, 1.5, QueryFilter::ALL).is_none());

	// Point inside `right` returns is_inside = true, distance = 0.0.
	let inside_hit = world
		.closest_point(Vec3::new(3.2, 0.0, 0.0), 10.0, QueryFilter::ALL)
		.unwrap();
	assert_eq!(inside_hit.body, Some(right));
	assert!(inside_hit.is_inside);
	assert_eq!(inside_hit.distance, 0.0);
}
