// Copyright (C) 2025-2026 Kerim Aslan
// SPDX-License-Identifier: GPL-3.0-only

//! Unit and integration tests for exact submerged volume and center-of-buoyancy queries.

use baryon_collision::{
	CompoundChild, HeightfieldData, Shape, SliceGeometryLimits, StaticMeshData, Triangle, compute_submerged_volume,
	compute_submerged_volume_local, slice_shape,
};
use baryon_math::{Plane, Pose, Quat, Vec3};
use core::f32::consts::{FRAC_PI_4, PI};

#[test]
fn box_submerged_volume_half_full_above_and_tilted() {
	let box_shape = Shape::Box {
		half_extents: Vec3::new(1.0, 0.5, 2.0),
	};
	let full_vol = 8.0 * 1.0 * 0.5 * 2.0; // 8.0 m^3
	let water = Plane {
		normal: Vec3::Y,
		distance: 0.0,
	};

	// Half-submerged at origin.
	let sub_half = compute_submerged_volume(&box_shape, &Pose::IDENTITY, water).unwrap();
	assert!((sub_half.volume - full_vol * 0.5).abs() < 1e-4);
	assert!((sub_half.submerged_fraction - 0.5).abs() < 1e-4);
	assert!((sub_half.center_of_buoyancy - Vec3::new(0.0, -0.25, 0.0)).length() < 1e-4);

	// Completely submerged below y = 0.
	let sub_full = compute_submerged_volume(&box_shape, &Pose::from_position(Vec3::new(0.0, -2.0, 0.0)), water).unwrap();
	assert!((sub_full.volume - full_vol).abs() < 1e-4);
	assert!((sub_full.submerged_fraction - 1.0).abs() < 1e-4);
	assert!((sub_full.center_of_buoyancy - Vec3::new(0.0, -2.0, 0.0)).length() < 1e-4);

	// Completely above y = 0.
	assert!(compute_submerged_volume(&box_shape, &Pose::from_position(Vec3::new(0.0, 2.0, 0.0)), water).is_none());

	// Tilted 45 deg around Z at origin -> symmetric cut gives exact 50% volume,
	// and center of buoyancy must be shifted downward (-Y) and slightly along +X or -X?
	// Let's check: a 2x1 rectangle rotated 45 deg CCW around Z is symmetric across X = 0?
	// Wait: x -> x cos - y sin, y -> x sin + y cos. Rotating by 45 deg breaks X symmetry!
	// Specifically, for a wide flat box (width 2, height 1) tilted +45 deg around Z (right side goes up, left side goes down),
	// more of the left half is below y=0 -> CoB shifts to negative X and negative Y!
	let tilted_pose = Pose::new(Vec3::ZERO, Quat::from_rotation_z(FRAC_PI_4));
	let sub_tilted = compute_submerged_volume(&box_shape, &tilted_pose, water).unwrap();
	assert!((sub_tilted.volume - full_vol * 0.5).abs() < 1e-3);
	assert!(sub_tilted.center_of_buoyancy.y < -0.1);
	assert!(sub_tilted.center_of_buoyancy.x < -0.1);
}

#[test]
fn sphere_analytic_cap_volume_and_centroid() {
	let r = 1.5_f32;
	let sphere = Shape::Sphere { radius: r };
	let full_vol = (4.0 / 3.0) * PI * r * r * r;
	let water = Plane {
		normal: Vec3::Y,
		distance: 0.0,
	};

	// Hemisphere: V = (2/3) * pi * r^3, CoB = -3/8 * r along Y.
	let hemi = compute_submerged_volume(&sphere, &Pose::IDENTITY, water).unwrap();
	assert!((hemi.volume - full_vol * 0.5).abs() < 1e-4);
	assert!((hemi.submerged_fraction - 0.5).abs() < 1e-5);
	assert!((hemi.center_of_buoyancy - Vec3::new(0.0, -3.0 * r / 8.0, 0.0)).length() < 1e-4);

	// Arbitrary cap height h = 0.6 m (sphere center at y = r - h = 0.9 m).
	let h = 0.6_f32;
	let pose = Pose::from_position(Vec3::new(2.0, r - h, -1.0));
	let cap = compute_submerged_volume(&sphere, &pose, water).unwrap();
	let expected_v = (PI * h * h / 3.0) * (3.0 * r - h);
	let expected_z_local = -3.0 * (2.0 * r - h).powi(2) / (4.0 * (3.0 * r - h));
	assert!((cap.volume - expected_v).abs() < 1e-4);
	assert!((cap.center_of_buoyancy - (pose.position + Vec3::new(0.0, expected_z_local, 0.0))).length() < 1e-4);

	// Fully submerged and fully above.
	let full = compute_submerged_volume(&sphere, &Pose::from_position(Vec3::new(0.0, -3.0, 0.0)), water).unwrap();
	assert!((full.volume - full_vol).abs() < 1e-4);
	assert!((full.submerged_fraction - 1.0).abs() < 1e-5);
	assert!(compute_submerged_volume(&sphere, &Pose::from_position(Vec3::new(0.0, 1.51, 0.0)), water).is_none());
}

#[test]
fn cylinder_capsule_cone_sliced_hull_and_compound() {
	let water = Plane {
		normal: Vec3::Y,
		distance: 0.0,
	};

	let cyl = Shape::Cylinder {
		radius: 0.5,
		half_height: 1.0,
	};
	let cyl_sub = compute_submerged_volume(&cyl, &Pose::IDENTITY, water).unwrap();
	assert!((cyl_sub.submerged_fraction - 0.5).abs() < 1e-3);
	assert!((cyl_sub.volume - cyl.volume_estimate() * 0.5).abs() < 1e-3);
	assert!(cyl_sub.center_of_buoyancy.y < -0.4);

	let cap = Shape::Capsule {
		radius: 0.4,
		height: 1.2,
	};
	let cap_sub = compute_submerged_volume(&cap, &Pose::IDENTITY, water).unwrap();
	assert!((cap_sub.submerged_fraction - 0.5).abs() < 1e-3);
	assert!(cap_sub.center_of_buoyancy.y < -0.2);

	let cone = Shape::Cone {
		radius: 0.8,
		height: 1.6,
	};
	let cone_sub = compute_submerged_volume(&cone, &Pose::IDENTITY, water).unwrap();
	assert!(cone_sub.submerged_fraction > 0.55 && cone_sub.submerged_fraction < 0.75);
	assert!(cone_sub.center_of_buoyancy.y < -0.1);

	// Sliced ConvexHull piece at half submersion.
	let base_box = Shape::Box {
		half_extents: Vec3::splat(1.0),
	};
	let sliced = slice_shape(
		&base_box,
		Plane::try_from_point_normal(Vec3::ZERO, Vec3::new(1.0, 0.2, 0.0)).unwrap(),
		SliceGeometryLimits::default(),
	)
	.unwrap();
	let hull_full = compute_submerged_volume(
		&sliced.positive.shape,
		&Pose::from_position(Vec3::new(0.0, -5.0, 0.0)),
		water,
	)
	.unwrap();
	assert!((hull_full.volume - sliced.positive.volume).abs() < 1e-3);
	let hull_half = compute_submerged_volume(&sliced.positive.shape, &Pose::IDENTITY, water).unwrap();
	assert!(hull_half.volume > 0.1 && hull_half.volume < sliced.positive.volume);

	// Compound of two boxes at x = -2 and x = +2, with only left box submerged via tilted water plane.
	let compound = Shape::compound(vec![
		CompoundChild::new(
			Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			Pose::from_position(Vec3::new(-2.0, 0.0, 0.0)),
		),
		CompoundChild::new(
			Shape::Box {
				half_extents: Vec3::splat(0.5),
			},
			Pose::from_position(Vec3::new(2.0, 2.0, 0.0)),
		),
	]);
	let comp_sub = compute_submerged_volume(&compound, &Pose::IDENTITY, water).unwrap();
	assert!((comp_sub.volume - 0.5).abs() < 1e-4);
	assert!((comp_sub.submerged_fraction - 0.25).abs() < 1e-4);
	assert!((comp_sub.center_of_buoyancy - Vec3::new(-2.0, -0.25, 0.0)).length() < 1e-4);
}

#[test]
fn non_volumetric_shapes_return_none_and_queries_are_deterministic() {
	let water = Plane {
		normal: Vec3::Y,
		distance: 0.0,
	};
	let tri = Shape::Triangle(Triangle::new(Vec3::ZERO, Vec3::X, Vec3::Z));
	let mesh = Shape::StaticMesh(std::sync::Arc::new(
		StaticMeshData::new(&[Vec3::ZERO, Vec3::X, Vec3::Z], &[0, 1, 2]).unwrap(),
	));
	let hf = Shape::Heightfield(std::sync::Arc::new(HeightfieldData::new(
		2,
		2,
		1.0,
		vec![0.0; 4],
		true,
	)));

	assert!(compute_submerged_volume_local(&tri, water).is_none());
	assert!(compute_submerged_volume_local(&mesh, water).is_none());
	assert!(compute_submerged_volume_local(&hf, water).is_none());

	let box_shape = Shape::Box {
		half_extents: Vec3::new(0.8, 0.6, 1.1),
	};
	let pose = Pose::new(
		Vec3::new(0.3, -0.1, 0.5),
		Quat::from_axis_angle(Vec3::new(1.0, 2.0, -0.5).normalize(), 0.45),
	);
	let a = compute_submerged_volume(&box_shape, &pose, water).unwrap();
	let b = compute_submerged_volume(&box_shape, &pose, water).unwrap();
	assert_eq!(a.volume.to_bits(), b.volume.to_bits());
	assert_eq!(a.submerged_fraction.to_bits(), b.submerged_fraction.to_bits());
	assert_eq!(a.center_of_buoyancy.x.to_bits(), b.center_of_buoyancy.x.to_bits());
	assert_eq!(a.center_of_buoyancy.y.to_bits(), b.center_of_buoyancy.y.to_bits());
	assert_eq!(a.center_of_buoyancy.z.to_bits(), b.center_of_buoyancy.z.to_bits());
}
